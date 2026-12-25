/* SPDX-License-Identifier: Apache-2.0 */
/* q4_dsp_internal.h - Internal module interfaces for libq4_dsp_skel.so (Hexagon v81)
 * and portable host-ref parity library (libq4_host_ref.so / test_golden_host).
 * Bound directly to canonical C11 ABI headers include/q4_format.h & include/q4_ipc.h.
 */
#ifndef Q4_DSP_INTERNAL_H
#define Q4_DSP_INTERNAL_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>

#include "q4_format.h"
#include "q4_ipc.h"
#include "q4_agent_pool.h"
#include "q4_iq_tables.h"
#include "q4_dma_pace.h"
#include "q4_lmhead_w2.h"
#include "q4_dfly2.h"

#ifndef Q4_STEP_FLAG_EMBD_OVERRIDE
#define Q4_STEP_FLAG_EMBD_OVERRIDE  (1u << 18)
#endif
#ifndef Q4_STEP_FLAG_MROPE_3D
#define Q4_STEP_FLAG_MROPE_3D       (1u << 19)
#endif

/* =========================================================================
 * Wave-6 Zero-ABI-Break Extensions (docs/specs/WAVE6_P12_AND_LOOPED_SPEC.md)
 * Guarded by #ifndef so DSP builds cleanly both before and after include/ sync.
 * ========================================================================= */
#ifndef Q4_QT_HVX_P12_BF16
#define Q4_QT_HVX_P12_BF16          64u
#endif
#ifndef Q4_LAYOUT_HVX_P12
#define Q4_LAYOUT_HVX_P12           8u
#endif
#ifndef Q4_P12_MAT_MAGIC
#define Q4_P12_MAT_MAGIC            0x42323150u /* "P12B" */
#define Q4_P12_VERSION              1u
#define Q4_P12_FLAG_ZERO_SM_ON_15   (1u << 0)
#define Q4_P12_FLAG_GUARD_TAIL_128B (1u << 1)
#define Q4_P12_FLAG_EX_SPLIT256     (1u << 2)
#define Q4_P12_FLAG_HAS_CRC32       (1u << 3)
typedef struct q4_p12_mat_hdr_s {
    uint32_t magic;            /* @0   0x42323150u ("P12B") */
    uint16_t version;          /* @4   1 */
    uint16_t flags;            /* @6   Q4_P12_FLAG_* */
    uint32_t n_rows;           /* @8   */
    uint32_t k_cols;           /* @12  */
    uint32_t nnz_esc;          /* @16  */
    uint32_t sm_off;           /* @20  384 (after 128B hdr + 256B vlut) */
    uint32_t ex_off;           /* @24  */
    uint32_t rowptr_off;       /* @28  */
    uint32_t ecol_off;         /* @32  */
    uint32_t ev_off;           /* @36  */
    uint32_t total_bytes;      /* @40  includes >=128B zeroed guard tail */
    uint32_t crc32_payload;    /* @44  IEEE CRC32 over [128 .. total_bytes) */
    uint8_t  exp_lut[16];      /* @48  top-15 exponents; exp_lut[15] MUST be 0 */
    uint8_t  lut_hi_16[16];    /* @64  exp_lut[i] >> 1 */
    uint8_t  lut_lo_16[16];    /* @80  (exp_lut[i] & 1) << 7 */
    uint8_t  reserved[32];     /* @96..127 */
} q4_p12_mat_hdr_t;
_Static_assert(sizeof(q4_p12_mat_hdr_t) == 128, "q4_p12_mat_hdr_t must be 128 bytes");
#endif

#ifndef Q4_MAGIC_LOOP
#define Q4_MAGIC_LOOP               0x504C3451u /* "Q4LP" */
#define Q4_LOOP_VERSION             1u
#define Q4_LOOP_HDR_BYTES           256u
#define Q4_LOOP_MAX_PASSES          4u
#define Q4_LOOP_MAX_MIXERS          8u
#define Q4_LOOP_MAX_RANK            256u
#define Q4_LPFLAG_DELTA_RMS_MATCH   (1u << 0)
#define Q4_LPFLAG_S_HAT_MUL_REF     (1u << 1)
#define Q4_LPFLAG_COMMIT_P1         (1u << 2)
#define Q4_LPFLAG_SYNDROME_AUTO     (1u << 3)
#define Q4_LPFLAG_HARMONY_META      (1u << 4)
#define Q4_LPFLAG_HAS_CRC32         (1u << 5)
#define Q4_LOOP_OFF                 0u
#define Q4_LOOP_AUTO                1u
#define Q4_LOOP_T2                  2u
#define Q4_LOOP_T3                  3u
#define Q4_LOOP_CMD_PROMPT_LAST_ONLY (1u << 0)
#define Q4_LOOP_CMD_STRICT_LORA0     (1u << 1)
#define Q4_RGN_LOOP_SIDECAR         16u
typedef struct q4_loop_header_s {
    uint32_t magic;              /* @0   0x504C3451u ("Q4LP") */
    uint32_t version;            /* @4   1 */
    uint32_t core_start;         /* @8   12 */
    uint32_t core_end;           /* @12  28 */
    uint32_t hc_count;           /* @16  4 */
    uint32_t hidden_size;        /* @20  2048 */
    uint32_t rank;               /* @24  128 */
    uint32_t num_passes;         /* @28  3 */
    uint32_t n_mixers;           /* @32  4 */
    uint32_t flags;              /* @36  Q4_LPFLAG_* */
    int32_t  mixer_layers[8];    /* @40  {15,19,23,27,-1,-1,-1,-1} */
    float    tau_p1;             /* @72  2.536153f */
    float    tau_p2;             /* @76  2.607781f */
    float    loop_cd_omega;      /* @80  0.0f */
    uint32_t lora_b_param_count; /* @84  MUST BE 0 (fail-closed) */
    uint32_t payload_crc32;      /* @88  */
    uint32_t mat_qtype;          /* @92  Q4_QT_BF16(2) or Q4_QT_HVX_P12_BF16(64) */
    uint32_t header_crc32;       /* @96  */
    uint32_t reserved[39];       /* @100..255 */
} q4_loop_header_t;
_Static_assert(sizeof(q4_loop_header_t) == 256, "q4_loop_header_t must be 256 bytes");
#endif

#ifndef Q4_LOOP_BIND_MAGIC
#define Q4_LOOP_BIND_MAGIC          0x42504C34u /* "4LPB" */
typedef struct q4_loop_bind_desc_s {
    uint32_t magic;                     /* @0   0x42504C34u ("4LPB") */
    uint32_t version;                   /* @4   1 */
    uint64_t q4lp_dsp_vaddr;            /* @8   Mapped .q4lp file base (128B aligned) */
    uint64_t q4lp_bytes;                /* @16  Exact .q4lp payload length */
    uint64_t core_gdn_snap_s_vaddr;     /* @24  [12, 32, 128, 128] FP32 (24.00 MiB) */
    uint64_t core_gdn_snap_conv_vaddr;  /* @32  [12, 3, 8192] FP32 (1.125 MiB) */
    float    tau_p1_override;           /* @40  0.0f = use header tau_p1 */
    float    tau_p2_override;           /* @44  0.0f = use header tau_p2 */
    float    omega_override;            /* @48  <0.0f = use header loop_cd_omega */
    uint32_t flags;                     /* @52  Reserved (0) */
    uint8_t  reserved[72];              /* @56..127 */
} q4_loop_bind_desc_t;
_Static_assert(sizeof(q4_loop_bind_desc_t) == 128, "q4_loop_bind_desc_t must be 128 bytes");
#endif

_Static_assert(sizeof(q4_state_desc_t) == 256, "q4_state_desc_t must remain 256 bytes");
_Static_assert(sizeof(q4_cmd_t)        == 256, "q4_cmd_t must remain 256 bytes");
_Static_assert(sizeof(q4_prof_t)       == 256, "q4_prof_t must remain 256 bytes");

/* Strict-aliasing-safe byte-offset IPC accessors (zero include/ edits required!) */
static inline uint64_t q4_state_get_loop_bind_vaddr(const q4_state_desc_t *st) {
    if (!st) return 0ULL;
    uint64_t v = 0ULL;
    memcpy(&v, ((const uint8_t *)st) + 248u, sizeof(v));
    return v;
}
static inline void q4_state_set_loop_bind_vaddr(q4_state_desc_t *st, uint64_t v) {
    if (!st) return;
    memcpy(((uint8_t *)st) + 248u, &v, sizeof(v));
}
static inline uint8_t q4_cmd_get_loop_mode(const q4_cmd_t *cmd) {
    /* Offset 247 is mutually exclusive with Wave-10 prefill_gpu_pct via Q4_ACCEL_GPU_PREFILL_MOE. */
    if (!cmd || (cmd->accel_mask & Q4_ACCEL_GPU_PREFILL_MOE) != 0u) return Q4_LOOP_OFF;
    return *(((const uint8_t *)cmd) + 247u);
}
static inline uint8_t q4_cmd_get_loop_flags(const q4_cmd_t *cmd) {
    if (!cmd || (cmd->accel_mask & Q4_ACCEL_GPU_PREFILL_MOE) != 0u) return 0u;
    return *(((const uint8_t *)cmd) + 248u);
}
static inline void q4_cmd_set_loop_mode(q4_cmd_t *cmd, uint8_t mode, uint8_t flags) {
    if (!cmd) return;
    *(((uint8_t *)cmd) + 247u) = mode;
    *(((uint8_t *)cmd) + 248u) = flags;
}
static inline uint32_t q4_prof_get_loop_passes(const q4_prof_t *p) {
    if (!p) return 0u;
    uint32_t v = 0u;
    memcpy(&v, ((const uint8_t *)p) + 224u, sizeof(v));
    return v;
}
static inline uint32_t q4_prof_get_loop_exits_p1_p2(const q4_prof_t *p) {
    if (!p) return 0u;
    uint32_t v = 0u;
    memcpy(&v, ((const uint8_t *)p) + 228u, sizeof(v));
    return v;
}
static inline void q4_prof_add_loop_stats(q4_prof_t *p, uint32_t add_passes,
                                          uint32_t add_p1, uint32_t add_p2) {
    if (!p) return;
    uint32_t cur_p = q4_prof_get_loop_passes(p);
    uint32_t cur_e = q4_prof_get_loop_exits_p1_p2(p);
    cur_p += add_passes;
    uint32_t p1 = ((cur_e >> 16) & 0xFFFFu) + add_p1;
    uint32_t p2 = (cur_e & 0xFFFFu) + add_p2;
    if (p1 > 0xFFFFu) p1 = 0xFFFFu;
    if (p2 > 0xFFFFu) p2 = 0xFFFFu;
    cur_e = (p1 << 16) | p2;
    memcpy(((uint8_t *)p) + 224u, &cur_p, sizeof(cur_p));
    memcpy(((uint8_t *)p) + 228u, &cur_e, sizeof(cur_e));
}

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_DSP_MAX_WORKERS          12u
#define Q4_HVX_VEC_BYTES            Q4_ALIGN_HVX     /* 128 B */
#define Q4_HMX_CROUTON_BYTES        Q4_ALIGN_CROTON  /* 2048 B */
#define Q4_VTCM_PINNED_BYTES        (96u * 1024u)
#define Q4_VTCM_EXPERT_SLOT_FULL    (2176u * 1024u)  /* 2x2176 KiB ping-pong on 8MB VTCM */
#define Q4_DEFAULT_WATCHDOG_PCYCLES 2112000000ULL    /* ~1.0s @ 2,112 MHz SM8850 */
#define Q4_SHORTLIST_TOP_K          512u             /* Arm 10 (#246 Probe b: 100.0% R@1 @ K=512 on M=256!) */
#define Q4_MAX_LAYERS_TOTAL         41u              /* 40 trunk + 1 MTP blk.40 */

static inline uintptr_t q4_align_up_ptr(uintptr_t x, uintptr_t a) {
    return (x + (a - 1u)) & ~(a - 1u);
}

/* Exact IEEE-754 binary16 <-> binary32 & BF16 helpers (non-FTZ, preserve subnormals). */
static inline float q4_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f;
            memcpy(&scale_f, &scale_u, 4);
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t q4_f32_to_f16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t rb = 1u << (shift - 1u);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

static inline float q4_bf16_to_f32_bits(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t q4_f32_to_bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static inline uint64_t q4_read_pcycles(void) {
#ifdef __hexagon__
    uint64_t c;
    __asm__ volatile("%0 = c15:14" : "=r"(c));
    return c;
#else
    return 0ULL;
#endif
}

/* Exact Hexagon v68+/v81 uDMA Type 0 1D descriptor (MUST live in DDR on SM8850!). */
typedef struct __attribute__((aligned(32))) q4_udma_desc0_s {
    uint32_t next;
    uint32_t length    :24;
    uint32_t desctype  :2;
    uint32_t dstcomp   :1;
    uint32_t srccomp   :1;
    uint32_t dstbypass :1;
    uint32_t srcbypass :1;
    uint32_t order     :1;
    uint32_t dstate    :1;
    uint32_t src;
    uint32_t dst;
    uint32_t pad2d[4];
} q4_udma_desc0_t;

_Static_assert(sizeof(q4_udma_desc0_t) == 32, "q4_udma_desc0_t must be 32 bytes");

/* Exact Hexagon v68+/v79/v81 uDMA Type 1 2D descriptor (32-bit VA, 16-bit ROI/strides). */
typedef struct __attribute__((aligned(32))) q4_udma_desc1_s {
    uint32_t next;
    uint32_t length         : 24;
    uint32_t desctype       : 2;  /* 1 = TYPE1 2D */
    uint32_t dstcomp        : 1;
    uint32_t srccomp        : 1;
    uint32_t dstbypass      : 1;
    uint32_t srcbypass      : 1;
    uint32_t order          : 1;
    uint32_t dstate         : 1;
    uint32_t src;
    uint32_t dst;
    uint32_t allocation     : 28;
    uint32_t padding        : 4;
    uint32_t roiwidth       : 16;
    uint32_t roiheight      : 16;
    uint32_t srcstride      : 16;
    uint32_t dststride      : 16;
    uint32_t srcwidthoffset : 16;
    uint32_t dstwidthoffset : 16;
} q4_udma_desc1_t;

_Static_assert(sizeof(q4_udma_desc1_t) == 32, "q4_udma_desc1_t must be 32 bytes");

/* Hexagon v81 2D 40-bit extended-VA User-DMA descriptor (desc_type=10, verified 62.46 GB/s
 * on SM8850 across 7.50 GiB simultaneous sid=13 VA in #129/#131!). MUST live in DDR (64B stride). */
#define Q4_UDMA_DESC_TYPE_2D_VA40  10u
#define Q4_UDMA_VA40_MAX_BYTES     0x00F00000u /* 15 MiB safe contiguous row_size */

typedef struct __attribute__((aligned(32))) q4_udma_desc2d_v81_s {
    uint32_t next;             /* 32-bit DSP VA of next DDR descriptor (NULL if last) */
    uint32_t dst_stride : 24;
    uint32_t desc_size  : 2;   /* 1 = 2D (32 B descriptor) */
    uint32_t dst_comp   : 1;
    uint32_t src_comp   : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order      : 1;
    uint32_t done       : 1;
    uint32_t src;              /* bits [31:0] of source DSP VA */
    uint32_t dst;              /* bits [31:0] of dest DSP VA */
    uint32_t desc_type  : 8;   /* 10 = 2D 40-bit extended VA (v81+) */
    uint32_t src_upper  : 8;   /* bits [39:32] of source VA */
    uint32_t dst_upper  : 8;   /* bits [39:32] of dest VA */
    uint32_t allocation : 2;
    uint32_t reserved0  : 2;
    uint32_t transform  : 4;
    uint32_t row_size   : 24;  /* bytes per row (<= Q4_UDMA_VA40_MAX_BYTES) */
    uint32_t nrows_lo   : 8;   /* bits [7:0] of row count (1 for 1D contiguous) */
    uint32_t nrows_hi   : 8;   /* bits [15:8] of row count (0 for 1D contiguous) */
    uint32_t src_stride : 24;
    uint32_t offset     : 24;
    uint32_t reserved1  : 8;
} q4_udma_desc2d_v81_t;

_Static_assert(sizeof(q4_udma_desc2d_v81_t) == 32, "q4_udma_desc2d_v81_t must be 32 bytes");

/* Runtime-parameterized 8 MB VTCM overlays sharing [96 KiB .. usable_size). */
typedef struct {
    uint8_t *expert_buf[2];
    uint32_t expert_buf_bytes;
    int      whole_expert_mode;
    uint8_t *x_moe;
    uint32_t x_moe_bytes;
    uint8_t *y_moe;
    uint32_t y_moe_bytes;
    uint8_t *inter;
    uint32_t inter_bytes;
    uint8_t *hmx_act;
    uint8_t *hmx_wgt;
    uint8_t *hmx_out;
    uint8_t *worker_scratch;
    uint32_t worker_stride;
} q4_vtcm_mode_moe_t;

typedef struct {
    uint8_t *s_tile;
    uint32_t s_tile_bytes;
    uint32_t heads_per_tile;
    uint8_t *wy_scratch;
    uint32_t wy_bytes;
    uint8_t *wgt_buf[2];
    uint32_t wgt_buf_bytes;
    uint8_t *act_scratch;
    uint32_t act_bytes;
    uint8_t *hmx_crotons;
    uint8_t *conv_hist;
} q4_vtcm_mode_gdn_t;

typedef struct {
    uint8_t *kv_buf[2];
    uint32_t kv_buf_bytes;
    uint8_t *idx_scratch;
    uint32_t idx_bytes;
    uint8_t *wgt_buf[2];
    uint32_t wgt_buf_bytes;
    uint8_t *q_flash;
    uint32_t q_flash_bytes;
    uint8_t *hmx_crotons;
} q4_vtcm_mode_qsa_t;

/* Map 5.2A — Mode A2: INT8 Deep-HMX Prefill (exact 8,096 KiB overlay + 96 KiB pinned = 8 MiB).
 * wgt_raw[0..1] (+0..4,352 KiB) aliases moe.expert_buf[0..1], so [+4,352..8,096 KiB) stays
 * 100% disjoint even while MoE expert uDMA ping-pong is active! */
typedef struct {
    uint8_t *wgt_raw[2];        /* 2 x 2,176 KiB (+0, +2,176 KiB) */
    uint32_t wgt_raw_bytes;
    uint8_t *act_crot[2];       /* 2 x 512 KiB   (+4,352, +4,864 KiB) */
    uint32_t act_crot_bytes;
    uint8_t *wgt_crot[2];       /* 2 x 512 KiB   (+5,376, +5,888 KiB) */
    uint32_t wgt_crot_bytes;
    uint8_t *out_crot[2];       /* 2 x 256 KiB   (+6,400, +6,656 KiB) */
    uint32_t out_crot_bytes;
    uint8_t *bias_banks;        /* 64 KiB        (+6,912 KiB) */
    uint32_t bias_banks_bytes;
    uint8_t *epilogue_f32;      /* 512 KiB       (+6,976 KiB) */
    uint32_t epilogue_f32_bytes;
    uint8_t *worker_scratch;    /* 608 KiB = 8 x 76 KiB (+7,488 KiB) */
    uint32_t worker_stride;
    int      ready;             /* 1 iff full 8 MiB VTCM granted */
} q4_vtcm_mode_hmx_a2_t;

/* Map 5.2B — Mode D: 27L Q8_0 Vision ViT (exact 8,096 KiB overlay + 96 KiB pinned = 8 MiB). */
typedef struct {
    uint8_t *wgt_raw[2];        /* 2 x 1,536 KiB (+0, +1,536 KiB) */
    uint32_t wgt_raw_bytes;
    uint8_t *wgt_crot[2];       /* 2 x 512 KiB   (+3,072, +3,584 KiB) */
    uint32_t wgt_crot_bytes;
    uint8_t *act_crot;          /* 1,152 KiB     (+4,096 KiB) */
    uint32_t act_crot_bytes;
    uint8_t *out_f32;           /* 1,152 KiB     (+5,248 KiB) */
    uint32_t out_f32_bytes;
    uint8_t *attn_tile;         /* 1,088 KiB     (+6,400 KiB) */
    uint32_t attn_tile_bytes;
    uint8_t *misc;              /* 608 KiB       (+7,488 KiB) */
    uint32_t misc_bytes;
    int      ready;             /* 1 iff full 8 MiB VTCM granted */
} q4_vtcm_mode_vis_t;

typedef struct {
    void              *raw_ptr;
    uint32_t           raw_size;
    uint32_t           res_ctx_id;
    uint8_t           *base;
    uint32_t           usable_size;

    q4_vtcm_luts_t     luts;
    uint32_t          *hmx_bias_id;
    uint32_t          *hmx_bias_dyn;
    uint8_t           *benes_ctrls;
    q4_udma_desc0_t   *udma_descs;     /* Reserved slot; live uDMA descriptors live in DDR! */
    uint32_t           udma_max_descs;
    uint8_t           *pinned_scratch;
    uint32_t           pinned_stride;

    uint8_t           *overlay_base;
    uint32_t           overlay_bytes;
    uint8_t            is_v85_12mb;         /* 1 iff >= 12 MiB VTCM granted (v85 / SM8975) */
    uint8_t            vtcm_tier_pad[3];
    uint32_t           prefetch_ring_slots; /* 32 on 12 MiB v85 vs 16 on <= 8 MiB */
    uint32_t           hmx_overlap_min_k;   /* 2048 on 12 MiB v85 vs 4096 on <= 8 MiB */
    q4_vtcm_mode_moe_t    moe;
    q4_vtcm_mode_gdn_t    gdn;
    q4_vtcm_mode_qsa_t    qsa;
    q4_vtcm_mode_hmx_a2_t hmx_a2;
    q4_vtcm_mode_vis_t    vis;
} q4_vtcm_arena_t;

int  q4_vtcm_acquire(q4_vtcm_arena_t *a, uint32_t want_bytes, uint32_t min_bytes, int request_hmx);
void q4_vtcm_release(q4_vtcm_arena_t *a);
void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16);
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32);

/* DMA / prefetch engine (dma_engine.c) */
typedef enum {
    Q4_DMA_BACKEND_L2FETCH = 0,
    Q4_DMA_BACKEND_UDMA    = 1
} q4_dma_backend_t;

typedef struct {
    q4_dma_backend_t backend;
    int              udma_enabled;
    q4_udma_desc0_t *desc_ring; /* DDR-resident 64B aligned on SM8850! */
    uint32_t         max_descs;
    q4_dma_pace_t    pace;      /* Decode-only adaptive bus-master pacing (default OFF!) */
} q4_dma_ctx_t;

void     q4_dma_init(q4_dma_ctx_t *d, uint32_t max_descs, int enable_udma);
void     q4_dma_destroy(q4_dma_ctx_t *d);
int      q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              const void *src_ddr, uint32_t bytes, int bypass_l2);
int      q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                        void *dst_vtcm, const void *src_ddr, uint32_t bytes, int bypass_l2);
int      q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                                   uint64_t src_va64, uint32_t bytes, int bypass_l2);
int      q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                             void *dst_vtcm, uint64_t src_va64, uint32_t bytes, int bypass_l2);
int      q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, uint64_t dst_va64,
                                    const void *src_vtcm, uint32_t bytes, int bypass_l2);
int      q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                                   uint64_t src_va64, uint32_t row_size, uint32_t nrows,
                                   uint32_t src_stride, uint32_t dst_stride, int bypass_l2);
int      q4_dma_link_2d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                             void *dst_vtcm, uint64_t src_va64, uint32_t row_size,
                             uint32_t nrows, uint32_t src_stride, uint32_t dst_stride,
                             int bypass_l2);
uint32_t q4_dma_poll(const q4_dma_ctx_t *d);
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot);
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d);
void     q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes);
void     q4_dma_l2fetch_2d(const void *ptr, uint32_t width, uint32_t height, uint32_t stride);
#ifdef __hexagon__
void     q4_dcache_invalidate(const void *ptr, size_t bytes);
void     q4_dcache_clean(const void *ptr, size_t bytes);
void     q4_dcache_flush_inv(const void *ptr, size_t bytes);
#else
static inline void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
static inline void q4_dcache_clean(const void *ptr, size_t bytes)      { (void)ptr; (void)bytes; }
static inline void q4_dcache_flush_inv(const void *ptr, size_t bytes)  { (void)ptr; (void)bytes; }
#endif

/* Resolved runtime tensor view (O(1) lookup, zero strcmp at runtime!) */
typedef struct {
    const uint8_t  *data;
    const q4_tensor_desc_t *desc;
    uint32_t        plane_off[Q4_MAX_PLANES];
    uint32_t        k_cols;     /* dims[0] */
    uint32_t        n_rows;     /* dims[1] (1 for 1D tensors) */
    uint32_t        flags;
    uint32_t        fwht_seed;
    uint16_t        qtype;
    uint16_t        fwht_block_size;
    uint8_t         layout_mode;
    int8_t          scale_exp_bias;
} q4_tensor_view_t;

/* Optional host-ref on-demand expert read callback (used by test_golden_host). */
typedef const uint8_t *(*q4_host_expert_load_fn)(void *user, uint32_t layer_id,
                                                 uint32_t expert_id,
                                                 const q4_expert_desc_t *ed,
                                                 uint8_t *scratch_buf,
                                                 size_t scratch_cap);

/* Optional host-ref on-demand row read callback (token_embd / DFlash2 codebooks). */
typedef int (*q4_host_row_load_fn)(void *user, uint32_t tensor_id,
                                   uint32_t row_idx, float *out_f32, uint32_t n_cols);

/* Optional host-ref / 1M paged KV + UFS spill hooks (NULL = direct flat qsa_k/v_vaddr). */
typedef int (*q4_host_kv_store_fn)(void *user, uint32_t slot, uint32_t pos,
                                   const float *k_512, const float *v_512);
typedef int (*q4_host_kv_load_fn)(void *user, uint32_t slot, uint32_t pos,
                                  uint32_t kh, float *k_256_out, float *v_256_out);
/* Wave-9 Pillar 1: Optional synchronous KV mailbox handler for host-ref 1M paging tests. */
typedef int (*q4_host_kv_mb_fn)(void *user, q4_miss_mailbox_t *mb);

/* Per-layer QSA indexer runtime state (10 trunk + 1 MTP = 11 instances). */
typedef struct {
    float    *ix_pooled;          /* [(ix_cap_blocks) * 128] FP32 (lazily grown or external) */
    uint16_t *ix_pooled_bf16;     /* [(ix_bf16_cap_blocks) * 128] BF16, 128B-aligned (256 B/blk) */
    uint32_t  ix_cap_blocks;      /* Allocated FP32 block capacity (grows lazily up to 1M/4+1) */
    uint32_t  ix_bf16_cap_blocks; /* Allocated BF16 block capacity */
    float     ix_tail[3 * Q4_QSA_IDX_DIM];
    float     ix_dead[Q4_QSA_IDX_DIM];
    uint16_t  ix_dead_bf16[Q4_QSA_IDX_DIM];
    uint32_t  ix_len;             /* Number of cells committed to indexer */
    int32_t   ix_tail_pos3d[3];   /* Exact (pt, ph, pw) of token t0 = 4*blk */
    uint8_t   ix_tail_pos3d_valid;/* 1 once rem==0 recorded t0's pos_3d */
    uint8_t   ix_tail_pos3d_pad[3];
    /* Snapshot for non-mutating speculative verify */
    float     snap_tail[3 * Q4_QSA_IDX_DIM];
    float     snap_dead[Q4_QSA_IDX_DIM];
    uint16_t  snap_dead_bf16[Q4_QSA_IDX_DIM];
    uint32_t  snap_len;
    int32_t   snap_tail_pos3d[3];
    uint8_t   snap_tail_pos3d_valid;
    uint8_t   snap_tail_pos3d_pad[3];
    int       owns_pooled;
    int       pooled_is_fp16;     /* 1 if external qsa_k_idx_vaddr stores FP16 blocks */
    /* Wave-9 Pillar 1: 4-block recent BF16 mirror for EXT_VA40 causal tail scoring */
    uint32_t  ext40_rec_blk[4];
    uint16_t  ext40_rec_bf16[4][Q4_QSA_IDX_DIM];
} q4_qsa_idx_state_t;

/* Non-mutating verify replay record (saves ~60 MiB DDR checkpoint writes!). */
typedef struct {
    uint32_t batch_k;
    uint32_t pos_start;
    int      active;
    /* Per GDN layer (30): save qkv[K, 8192] + k[K, 2048] + v[K, 4096] + gate[K, 32] + beta[K, 32] */
    float   *gdn_qkv;      /* [30, max_k, 8192] (for conv_hist replay) */
    float   *gdn_kv_norm;  /* [30, max_k, 2048 + 4096] (L2-normed k + silu v) */
    float   *gdn_gb;       /* [30, max_k, 64] (g[32], beta[32]) */
    /* PLE layer-1 normd[K, 8192] for ple_hist commit */
    float   *ple_normd;    /* [max_k, 8192] */
    /* QSA indexer incoming raw keys (FP16-rounded) [10, max_k, 128] + 3D M-RoPE [max_k, 3] */
    float   *qsa_ki;       /* [10, max_k, 128] */
    int32_t *qsa_pos3d;    /* [max_k, 3] for MROPE_3D speculative commit replay */
    uint32_t max_k;
    /* Wave-14C-2: Verified DFS spine-tree topology + tap/residual capture flags */
    uint8_t  is_tree;
    uint8_t  captured_taps;
    uint8_t  saved_r_trunk;
    uint8_t  qsa_is_mr;
    uint8_t  tree_parent[8];
    uint8_t  tree_depth[8];
} q4_verify_shadow_t;

/* Wave-14C-2 + EG-B3: Active K<=8 ancestor-closed tree verify descriptor (+0 B heap). */
typedef struct {
    uint8_t active;
    uint8_t k;
    uint8_t n_forks;
    uint8_t pad0;
    uint8_t parent[8];    /* parent[0]=0xFF; parent[t] < t for t >= 1 */
    uint8_t depth[8];     /* depth[0]=0; depth[t] = depth[parent[t]] + 1 */
    uint8_t out_deg[8];   /* child count of node t */
    uint8_t attn_mask[8]; /* bit j set iff j is ancestor of t or j == t */
    uint8_t dfs_ord[8];   /* EG-B3: light-first DFS execution schedule (proven fork stack <= 2 for all K<=14) */
    int8_t  anc[8][9];    /* anc[t][d] = ancestor index at lag (d+1), or -(m) for hist[HIST_LEN - m] */
} q4_tree_verify_t;

/* Debug capture callback / single-slot dump state */
typedef struct {
    uint32_t point;
    uint32_t layer_id;
    uint8_t *buf;
    uint64_t cap;
    uint32_t written;
    int      captured;
    /* Optional hook for host-ref golden verification (captures any tensor on-the-fly) */
    void (*on_tensor)(void *user, const char *name, uint32_t layer_id,
                      const void *data, size_t bytes);
    void *user;
} q4_debug_hook_t;

/* Quantized activation buffer (group-64 INT8 + scales + group sums for zero-bias vrmpy). */
typedef struct {
    int8_t  *q;       /* [K] 128B aligned */
    float   *d;       /* [K/64] FP32 scale per group of 64 */
    int32_t *sum_q;   /* [K/64] sum_{j=0..63} q[g*64+j] */
    uint32_t k;
} q4_act_q8_g64_t;

/* Forward-declared worker dispatch */
typedef void (*q4_work_fn_t)(void *arg, uint32_t worker_id, uint32_t n_workers);
typedef struct q4_dsp_session q4_dsp_session_t;

/* Arm 21a (§0.2): Shared intra-sub-megakernel L2 sense-reversing barrier.
 * MUST reside in L2-cached DDR (ctx or caller stack — NEVER in VTCM!).
 * Bounded by 50M pause(#4) spins so NG-SYS-04 watchdog never triggers. */
typedef struct q4_submk_barrier_s {
    uint32_t done_cnt __attribute__((aligned(64))); /* Cacheline 0: workers 1..nw-1 fetch_add */
    uint32_t go_seq   __attribute__((aligned(64))); /* Cacheline 1: worker 0 release-store    */
    int32_t  err_code __attribute__((aligned(64))); /* Cacheline 2: sticky first error (0=OK) */
} q4_submk_barrier_t;

/* Wave-12 (Arm 30a, Harmony V5-A): Epilogue argument block shared by Hexagon .S & host-ref. */
typedef struct {
    const float *sx;        /* [32] per-token sx = amax * (256/32767) */
    const float *dc;        /* [32] per-token affine DC = (0.5/256) * sum_a16 */
    float       *dst_swz;   /* [32][16][32] swizzled FP32 output (stride = 2048 B/tok) */
    uint32_t     tile_r;    /* 0..15 */
} q4_fitq_epi_args_t;

static inline void q4_submk_barrier_init(q4_submk_barrier_t *b) {
    b->done_cnt = 0u;
    b->go_seq   = 0u;
    b->err_code = 0;
}

static inline void q4_submk_barrier_set_err(q4_submk_barrier_t *b, int32_t err) {
    if (err != 0) {
        int32_t zero = 0;
        (void)__atomic_compare_exchange_n(&b->err_code, &zero, err, 0,
                                          __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

static inline int q4_submk_barrier(q4_submk_barrier_t *b, uint32_t wid,
                                   uint32_t n_other, uint32_t *seq_io) {
    if (n_other == 0u) return __atomic_load_n(&b->err_code, __ATOMIC_ACQUIRE);
    const uint32_t s = ++(*seq_io);
    uint32_t spins = 0u;
#ifdef __hexagon__
    const uint32_t spin_limit = 50000000u;
#else
    const uint32_t spin_limit = 500000000u;
#endif
    if (wid == 0u) {
        const uint32_t need = s * n_other;
        while (__atomic_load_n(&b->done_cnt, __ATOMIC_ACQUIRE) < need) {
            if (++spins > spin_limit) {
                q4_submk_barrier_set_err(b, Q4_ERR_WATCHDOG);
                break;
            }
#ifdef __hexagon__
            __asm__ volatile("pause(#4)" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ volatile("pause" ::: "memory");
#else
            __asm__ volatile("" ::: "memory");
#endif
        }
        __atomic_store_n(&b->go_seq, s, __ATOMIC_RELEASE);
    } else {
        (void)__atomic_fetch_add(&b->done_cnt, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&b->go_seq, __ATOMIC_ACQUIRE) < s) {
            if (++spins > spin_limit) {
                q4_submk_barrier_set_err(b, Q4_ERR_WATCHDOG);
                break;
            }
#ifdef __hexagon__
            __asm__ volatile("pause(#4)" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __asm__ volatile("pause" ::: "memory");
#else
            __asm__ volatile("" ::: "memory");
#endif
        }
    }
    return __atomic_load_n(&b->err_code, __ATOMIC_ACQUIRE);
}

/* Arm 21a (§2.2): Cross-block VTCM uDMA preload handoff token (Zero IPC ABI change).
 * Consumers MUST match (inflight && src_ptr == want && vslot_idx == slot && bytes == want_b)
 * or drain via q4_vtcm_preload_drain(ctx) before reusing VTCM / uDMA! */
typedef struct q4_vtcm_preload_s {
    const void *src_ptr;       /* Expected 32b DDR weight base (NULL if none/40b) */
    uint64_t    src_va64;      /* Optional 40b VA for MoE routed expert[0]        */
    uint32_t    vslot_idx;     /* 0 or 1 (index into vtcm->moe.expert_buf[])      */
    uint32_t    bytes;         /* Queued transfer length                          */
    uint8_t     inflight;      /* 1 = uDMA kicked, consumer must q4_dma_wait_all  */
    uint8_t     pad[3];
} q4_vtcm_preload_t;

/* v1.3.0 Track A (#964 / #963): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch ABI
 * (Byte-locked with host-runtime #966 / #967; 0 edits to include/). */
#ifndef Q4_DSP_CAP_PREFETCH_D05
#define Q4_DSP_CAP_PREFETCH_D05      (1u << 15)
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK
#define Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK (1u << 18)
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK
#define Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK (1u << 19)
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D
#define Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D (1u << 25)
#endif
#ifndef Q4_DSP_CAP_V85_12MB_VTCM
#define Q4_DSP_CAP_V85_12MB_VTCM          (1u << 20)
#endif
#ifndef Q4_STEP_FLAG_PREFETCH_D05
#define Q4_STEP_FLAG_PREFETCH_D05    (1u << 27)
#endif
#ifndef Q4_D05_MB_MAGIC
#define Q4_D05_MB_MAGIC              0x35304434u /* "4D05" */
#define Q4_D05_MB_VERSION            1u
#define Q4_D05_MB_SIZE               49152u      /* 48 KiB @ 4096B-aligned tail of EXP_SLOT_TABLE */
#define Q4_D05_POOL_P                12u         /* Top P=12 uncached candidates */
#define Q4_D05_MAX_K                 8u          /* Decode / DFlash2 verify max K=8 */
#define Q4_D05_FLAG_SHORT_CIRCUITED  (1u << 0)
#define Q4_D05_FLAG_HAS_ACTUAL_PREV  (1u << 1)
#define Q4_D05_FLAG_AUTO_SKIP_PAUSED (1u << 2)
typedef struct q4_d05_cand_s {
    uint16_t eid;          /* Expert ID in [0..255] */
    int16_t  margin_q8_8;  /* clamp(round(best_margin * 256.0f), -32768, 32767) */
} q4_d05_cand_t;
typedef struct q4_d05_mailbox_s {
    /* CL0 (@0..127): DSP -> Host trigger & real-router feed */
    uint64_t      pf_seq;                  /* @0   monotonic release-store on D0.5 lookahead */
    uint64_t      actual_seq;              /* @8   monotonic release-store on real router */
    uint32_t      target_layer;            /* @16  [1..39] layer predicted by early_logits */
    uint32_t      batch_k;                 /* @20  [1..8] rows in early_logits & x_norm */
    uint32_t      flags;                   /* @24  Q4_D05_FLAG_* */
    uint32_t      n_cands;                 /* @28  [0..12] valid entries in cands[] */
    uint32_t      actual_layer;            /* @32  [0..39] layer for actual_logits_f16 */
    uint32_t      actual_batch_k;          /* @36  [1..8] rows in actual_logits_f16 */
    q4_d05_cand_t cands[Q4_D05_POOL_P];    /* @40..87  top-12 uncached sorted by best_margin desc */
    uint32_t      dsp_auto_skips;          /* @88  telemetry counter */
    uint32_t      dsp_short_circuits;      /* @92  telemetry counter */
    uint8_t       pad0[32];                /* @96..127 */
    /* CL1 (@128..255): Host -> DSP feedback (DSP NEVER blocks on CL1!) */
    uint64_t      pf_ack_seq;              /* @128 telemetry only */
    uint64_t      actual_ack_seq;          /* @136 telemetry only */
    uint64_t      host_ring_full_mask;     /* @144 bit target_layer(1..39) == 1 iff ring[l-1].n>=16 */
    uint8_t       pad1[104];               /* @152..255 */
    /* Uncached payload (@256..49151) */
    uint16_t      early_logits_f16[8][256];  /* @256   (4,096 B) */
    uint16_t      x_norm_f16[8][2048];       /* @4352  (32,768 B; omitted on SHORT_CIRCUITED) */
    uint16_t      actual_logits_f16[8][256]; /* @37120 (4,096 B) */
    uint8_t       pad_tail[49152u - 41216u]; /* @41216..49151 (7,936 B) */
} q4_d05_mailbox_t;
_Static_assert(sizeof(q4_d05_cand_t) == 4, "q4_d05_cand_t must be 4 bytes");
_Static_assert(sizeof(q4_d05_mailbox_t) == Q4_D05_MB_SIZE, "q4_d05_mailbox_t must be 49152 bytes");
_Static_assert(offsetof(q4_d05_mailbox_t, cands) == 40, "cands offset");
_Static_assert(offsetof(q4_d05_mailbox_t, dsp_auto_skips) == 88, "dsp_auto_skips offset");
_Static_assert(offsetof(q4_d05_mailbox_t, pf_ack_seq) == 128, "CL1 offset");
_Static_assert(offsetof(q4_d05_mailbox_t, host_ring_full_mask) == 144, "host_ring_full_mask offset");
_Static_assert(offsetof(q4_d05_mailbox_t, early_logits_f16) == 256, "early_logits_f16 offset");
_Static_assert(offsetof(q4_d05_mailbox_t, x_norm_f16) == 4352, "x_norm_f16 offset");
_Static_assert(offsetof(q4_d05_mailbox_t, actual_logits_f16) == 37120, "actual_logits_f16 offset");

static inline q4_d05_mailbox_t *q4_exp_cache_get_d05_mb(const q4_exp_cache_hdr_t *chdr) {
    if (!chdr || chdr->magic != 0x43584534u) return NULL;
    uint32_t magic = 0u, version = 0u;
    uint64_t off = 0ULL;
    memcpy(&magic,   chdr->reserved + 0u, sizeof(magic));
    memcpy(&version, chdr->reserved + 4u, sizeof(version));
    memcpy(&off,     chdr->reserved + 8u, sizeof(off));
    if (magic != Q4_D05_MB_MAGIC || version != Q4_D05_MB_VERSION) return NULL;
    if (off < sizeof(q4_exp_cache_hdr_t) || (off & 4095ULL) != 0ULL) return NULL;
    return (q4_d05_mailbox_t *)((uint8_t *)(uintptr_t)chdr + off);
}
#endif

/* Complete model runtime context bound during Q4_OP_INIT (shared by DSP & host-ref). */
typedef struct q4_engine_ctx_s {
    q4_dsp_session_t       *sess;
    const q4_rm_header_t   *rm_hdr;
    const q4_tensor_desc_t *tensor_dir;
    const q4_expert_desc_t *expert_dir;
    const q4_dflash2_header_t *df_hdr;
    const q4_tensor_desc_t *df_tensor_dir;
    q4_mem_region_t        *regions;
    q4_state_desc_t        *state;
    q4_miss_mailbox_t      *miss_mb;

    /* O(1) tensor dispatch tables */
    q4_tensor_view_t        global_t[Q4_TID_MAX + 1u];
    q4_tensor_view_t        layer_t[Q4_MAX_LAYERS_TOTAL][96]; /* covers IDs 0..95 */
    q4_tensor_view_t        df_global_t[32];                 /* IDs 100..131 -> idx - 100 */
    q4_tensor_view_t        df_layer_t[Q4_DF_LAYERS][32];

    /* Precomputed float64 RoPE inv_freq tables */
    double                  qsa_inv_freq[32];  /* N_ROT=64 -> 32 pairs */
    double                  df_inv_freq[64];   /* N_ROT=128 -> 64 pairs */

    /* Map trunk layer_id -> compact GDN (0..29) or QSA (0..9, MTP=10) slot index */
    int8_t                  gdn_slot[Q4_MAX_LAYERS_TOTAL];
    int8_t                  qsa_slot[Q4_MAX_LAYERS_TOTAL];
    q4_qsa_idx_state_t      qsa_idx[Q4_QSA_LAYERS + 1u];

    /* Reusable scratch buffers (allocated once at init, NEVER inside token loop!) */
    uint32_t                max_batch_k;
    float                  *buf_R;       /* [max_k, 8192] 4-stream residual */
    float                  *buf_hn;      /* [min(max_k,64), 8192] (hn_t32 capped at 2x64 -> -2.02 MiB!) */
    uint32_t                buf_hn_cap_k;
    float                  *buf_hc_lo;   /* [max_k, 260]  HC down+inject */
    float                  *buf_hc_u;    /* [min(max_k,16), 8192] HC up / QSA scr (capped 512 KiB!) */
    uint32_t                buf_hc_u_cap_k;
    float                  *buf_mixed;   /* [max_k, 2048] mixer / MoE input */
    float                  *buf_out;     /* [max_k, 2048] mixer / MoE output */
    float                  *buf_qkvz;    /* [max_k, 12288] GDN/QSA (contiguous pool w/ buf_tmp_a!) */
    float                  *buf_tmp_a;   /* [max_k, 8192] tail of buf_qkvz pool (DO NOT free separately!) */
    size_t                  buf_qkvz_pool_elems; /* max_k * 20480 contiguous f32 (y_slots alias!) */
    float                  *buf_tmp_b;   /* [max_k, 8192] general scratch */
    float                  *buf_tmp_c;   /* [max_k, 4096] general scratch */
    float                  *buf_moe_g;   /* [max_k, 512] MoE gate */
    float                  *buf_moe_u;   /* [max_k, 512] MoE up */
    float                  *buf_moe_y;   /* [max_k, 2048] slice of buf_tmp_b+K*2048 (DO NOT free separately!) */
    float                  *buf_r_mtp;   /* [8192] last MTP post-MoE 4-stream residual */
    float                  *buf_fwht_rot;/* max(min(K,16)*8192, K*4096) FWHT scratch (0 malloc @ K<=128!) */
    size_t                  buf_fwht_cap_elems;
    float                  *buf_gdn_gb;  /* [max_k, 160] reusable GDN gate/beta scratch */
    void                   *buf_moe_grp; /* reusable moe_group_t[256] (~85 KiB, 0 malloc/layer!) */
    size_t                  buf_moe_grp_bytes;
    float                  *buf_moe_y_slots;       /* reusable [K, top_k, 2048] (0 malloc/layer!) */
    size_t                  buf_moe_y_slots_bytes;
    void                   *buf_fitq_pipe_ws;      /* reusable FITQ layer sub-megakernel DDR ws   */
    size_t                  buf_fitq_pipe_ws_bytes;
    float                  *buf_gdn_wy_scalar;     /* Wave-8: persistent L1D/L2 DDR scalar WY ws  */
    size_t                  buf_gdn_wy_scalar_bytes;
    void                   *buf_gdn_wy_hmx;        /* v1.1.0 Upgrade B: persistent 2-grp HMX WY ws */
    size_t                  buf_gdn_wy_hmx_bytes;
    float                  *buf_df_arena;          /* Arm 21b: reusable DFlash2 block workspace   */
    size_t                  buf_df_arena_floats;
    void                   *buf_shortlist_ws;      /* Arm 21b: reusable W1 shortlist batch ws     */
    size_t                  buf_shortlist_ws_bytes;
    uint32_t               *qsa_sel_buf;           /* Arm 21b: pre-alloc QSA sel_buf[2052]        */
    void                   *qsa_heap_buf;          /* Arm 21b: pre-alloc QSA heap_buf[516]        */
    void                   *qsa_u8_buf;            /* Arm 22a: lazy 8-query union QSA workspace   */
    size_t                  qsa_u8_buf_bytes;
    const void             *exp_cache_pinned_chdr; /* one-time inval tracker for 100%-pinned RAM  */
    uint32_t                exp_cache_pinned_slots;
    q4_vtcm_preload_t       vtcm_preload;          /* Arm 21a §2.2 cross-block uDMA handoff token */
    uint64_t                hmx_pcycles_acc;       /* Arm 21a (#403) Mode A2 HMX pcycle telemetry */
    float                  *worker_dq;   /* [Q4_DSP_MAX_WORKERS, 12288] per-worker row dequant tmp */
    int8_t                 *act_q8_buf;  /* [act_q8_cap_k, 12288] quantized activation pool */
    float                  *act_d_buf;   /* [act_q8_cap_k, 384] group-32/64 scales */
    int32_t                *act_sum_buf; /* [act_q8_cap_k, 384] group-32/64 sums */
    uint32_t                act_q8_cap_k;/* >= max(max_batch_k, 8) (safe for DFlash2 B=8!) */
    uint32_t                scalar_fallbacks;        /* exported via q4_prof_t.reserved[0] */
    uint32_t                tile32_scalar_fallbacks; /* exported via q4_prof_t.reserved[1] */
    uint8_t                *host_exp_scratch[2]; /* Host-ref expert staging (2x2.2MB) */
    size_t                  host_exp_cap;

    q4_verify_shadow_t      shadow;
    q4_tree_verify_t        tree;
    q4_debug_hook_t         dbg;

    /* Optional host-ref I/O hooks (NULL on live cDSP) */
    q4_host_expert_load_fn  host_exp_fn;
    void                   *host_exp_user;
    q4_host_row_load_fn     host_row_fn;
    void                   *host_row_user;
    q4_host_kv_store_fn     host_kv_store_fn;
    q4_host_kv_load_fn      host_kv_load_fn;
    void                   *host_kv_user;
    q4_host_kv_mb_fn        host_kv_mb_fn;
    void                   *host_kv_mb_user;
    /* Wave-9 Pillar 1: Per-slot count of 64-tok pages evicted from hot ring (ring_min_pos = *64) */
    uint32_t                qsa_evicted_pages[Q4_QSA_LAYERS + 1u];
    /* Wave 2A-3 (EG-B9 GO_FP16_TAIL): Lazy 2.50 MiB rolling FP16 recent-token KV tail (W=128) */
    uint16_t               *qsa_fp16_tail;        /* [10][128][1024]: k_f16[512] | v_f16[512] */
    uint64_t               *qsa_fp16_tail_tags;   /* [10][128]: (epoch << 32) | pos */
    uint32_t                qsa_fp16_tail_epoch;  /* >= 1u; bumped on reset/sync/restore/slot-switch */
    uint32_t                qsa_fp16_tail_high_pos[Q4_QSA_LAYERS];
    uint8_t                 qsa_fp16_tail_alloc_failed;
    /* Wave-9 Pillar 2: Deferred FFN->next-Attn HC writeback fusion state + Arm 28a stack offload */
    float                   hc_pend_inj[Q4_MAX_BATCH_K * Q4_HC_STREAMS];
    float                   hc_inj_buf[Q4_MAX_BATCH_K * Q4_HC_STREAMS];
    uint16_t                moe_slot_mask[Q4_MAX_BATCH_K];
    uint8_t                 hc_pend_write;

    /* DFlash2 ring KV state pointer aliases (from state descriptor) */
    uint64_t               *df_ring_tags; /* [2064] (epoch << 32) | pos */
    int                     owns_df_tags;
    /* Wave-15A-2: Cached DSP-local DFlash2 mask_embd [2048] FP32 (populated once from io_ctrl). */
    float                  *df_mask_embd_f32;
    uint64_t                df_mask_embd_va;
    uint32_t                df_mask_embd_id;
    uint8_t                 df_mask_embd_valid; /* 0=none, 1=f32_va, 2=bf16_va, 3=embd_row */
    uint32_t                host_abort_req;     /* host-ref test hook for mid-op cancel */
    /* L2/DMA coherence & transparent FP16 DDR storage bitmasks across 30 GDN layers (bits 0..29). */
    uint32_t                gdn_s_l2_dirty;
    uint32_t                gdn_s_dma_written;
    uint32_t                gdn_s_f16_packed; /* Wave 3C-2 (D1a): bit g=1 => gslot g stored as FP16 in gdn_s_vaddr[0..1 MiB) */
    uint32_t                gdn_s_f16_banned; /* Wave 3C-2 (D1a): bit g=1 => gslot g tripped max_abs>32768, stay FP32 */
    /* Guard: 1 while moe_fused.c owns vtcm->moe.expert_buf[0/1] + hw uDMA channel. */
    int                     dma_busy_moe;
    /* Per-command test-time calibrated MoE top-k overrides (Watch Your Norms Eq. 4). */
    uint8_t                 moe_top_k_override;
    uint8_t                 moe_norm_cal;
    uint8_t                 moe_k_train_override;
    uint8_t                 moe_prefill_gpu_pct;   /* Wave-10 V5: 0=off, 1..80% T2 dma40 FITQ GPU peel */
    uint32_t                moe_accel_mask;        /* Wave-10 V5: cmd->accel_mask (Q4_ACCEL_GPU_PREFILL_MOE) */
    uint32_t                moe_hmx_experts_run;   /* Wave-13 Arm 31a: count of M>=5 HMX W8A16 experts run */
    uint8_t                 moe_disable_y_slots;   /* Wave-13: force y_slots=NULL deterministic y_routed path */
    uint8_t                 shadow_was_ref;
    uint8_t                 df2_mid_vocab_seen;    /* Arm 22a: 1 if any token in [131072, 248044) */
    uint8_t                 df2_hi32k_seen;        /* v2.0: 1 if any token in [32768, 248044) */
    /* EG-A5: Scoped on-DSP DFlash2 grammar bitmask (NULL when disabled; 0 B overhead). */
    const uint64_t         *active_grammar_mask;
    uint8_t                 active_grammar_mask_pos0_only;
    /* Wave 4A (W4A-3): FR-Spec Stratified + Prompt-Dynamic Draft LM-Head (60K + V_prompt).
     * Target verification (use_df2_vband == 0) ALWAYS remains 100% lossless full-248K! */
    struct {
        uint32_t *prompt_ids;        /* [Q4_FRSPEC_MAX_PROMPT] lazy dynamic OOV token IDs */
        uint32_t *prompt_seen_bits;  /* [Q4_FRSPEC_BITSET_WORDS] O(1) dedup bitset */
        uint32_t  static_prefix_end; /* e.g. 60000 (or 29984 lean), TILE32-aligned */
        uint32_t  tail_hi_start;     /* e.g. 248044 (Q4_DF2_VBAND_HI_START) */
        uint32_t  n_prompt;          /* active count in prompt_ids[0..n_prompt-1] */
        uint8_t   enabled;           /* 1 = active for draft-only LM-head */
        uint8_t   overflow;          /* 1 = >Q4_FRSPEC_MAX_PROMPT OOV => fail-closed full vocab */
    } df2_frspec;
    /* Wave-6 P1: Optional zero-LoRA Q4LP adaptive recurrent-depth runtime state (0 B when unbound). */
    struct {
        int              bound;
        uint64_t         bind_vaddr;
        q4_loop_header_t hdr;
        float            tau_p1;
        float            tau_p2;
        float            omega;
        uint16_t         mat_qtype;
        const float     *ws_scale_s;
        const float     *ws_scale_a;
        const float     *ws_gs[Q4_LOOP_MAX_PASSES - 1u];
        const float     *ws_gm[Q4_LOOP_MAX_PASSES - 1u];
        const float     *mix_scale[Q4_LOOP_MAX_MIXERS];
        const float     *mix_one_plus_dk[Q4_LOOP_MAX_PASSES - 1u][Q4_LOOP_MAX_MIXERS];
        const float     *mix_gamma[Q4_LOOP_MAX_PASSES - 1u][Q4_LOOP_MAX_MIXERS];
        const uint8_t   *ws_a;
        const uint8_t   *ws_b;
        const uint8_t   *mix_a[Q4_LOOP_MAX_MIXERS];
        const uint8_t   *mix_b[Q4_LOOP_MAX_MIXERS];
        uint32_t         n_core_gdn;
        uint32_t         core_gdn_layers[16];
        int8_t           core_gdn_idx[Q4_TRUNK_LAYERS]; /* -1 or 0..11 */
        float           *snap_s;     /* [12, 32, 128, 128] FP32 (24.00 MiB) */
        float           *snap_conv;  /* [12, 3, 8192] FP32 (1.125 MiB) */
        int              owns_snap;
        float           *ws_buf;     /* Heap scratch (~656 KiB; 0 B when unbound!) */
    } loop_rt;
    uint8_t                 loop_extra_pass;
    uint8_t                 tp_l1_ple_done;  /* Wave-13C: 1 if DENSE_PRE(l=1) already applied PLE */
    /* Wave 3A (H2): Zero-ULP deferred mHC writebacks across OP=26 -> OP=17 & OP=18 -> OP=25(l+1). */
    struct {
        float       *r_all;
        const float *x_moe;
        const float *hp_mlp;
        const float *y_shared;
        uint32_t     layer_id;
        uint32_t     s_tok;
        uint8_t      valid;
    } tp_sh;
    struct {
        float       *r_all;
        const float *y_routed;
        const float *y_gpu;
        const float *hp_mlp;
        uint32_t     layer_id;
        uint32_t     s_tok;
        uint8_t      valid;
    } tp_ep;
    struct {
        const float *r_all;
        uint32_t     layer_id;
        uint32_t     s_tok;
        uint8_t      valid;
    } tp_last_op26;
    /* Wave 3C-2 (W3C-3 G-IN & G-FUSE): Zero-ABI-change FP16 dense_qkv/aux & prepacked act_u8 handoff! */
    struct {
        const float *qkv_base;     /* original host dense_qkv float* base */
        const float *aux_base;     /* original host dense_aux float* base */
        uint32_t     layer_id;
        uint32_t     s_tok;
        uint32_t     qkv_stride_h; /* 8256 u16 (16,512 B, non-pow2!) */
        uint32_t     aux_stride_h; /* 4224 u16 (8,448 B: 4096 FP16 z + 64 FP32 ba!) */
        uint8_t      valid;
    } tp_gdn_f16;
    struct {
        const float   *o_gated_base;     /* original host o_gated float* base */
        const uint8_t *fitq_in_signs;    /* FITQ-t4 W->data + hdr.insign_off (NULL if !has_in_signs) */
        float          fitq_max_norm_a;  /* FITQ-t4 max L2 norm of quantized U8 activations */
        uint32_t       layer_id;
        uint32_t       s_tok;
        uint32_t       k_cols;
        uint32_t       k_acc;
        uint32_t       fwht_flags;
        uint32_t       fwht_seed;
        uint16_t       fwht_blk;
        uint16_t       fitq_rot_in;
        uint16_t       fitq_c256;
        uint8_t        fitq_has_in_signs;
        uint8_t        is_fitq;          /* 1 if FITQ-t4 W8A8 prepacked in buf_qkvz + buf_fwht_rot */
        uint8_t        valid;
        uint8_t        act_cleaned;      /* 1 if act_u8_ddr already dcache-cleaned for uDMA */
    } tp_gdn_u8;
    float                  *loop_core_s_override;
    float                  *loop_core_conv_override;
    const float            *loop_qsa_k_tmp;
    const float            *loop_qsa_v_tmp;
    uint32_t                loop_qsa_pos0;
    uint32_t                loop_qsa_batch_k;
#ifdef __hexagon__
    /* Lazy live-silicon Deep-HMX W8A16/U8xS8 parity gate: 0=untested, 1=ok, -1=fallback_fp16 */
    int                     hmx_i8_verified;
    /* Wave-11B (BS-S2): Lazy live-silicon QSA HMX FlashAttention gate: 0=untested, 1=ok, -1=hvx */
    int                     hmx_qsa_verified;
#endif
    /* v1.3.0 Track A (#964 / #963): D0.5 Adaptive UFS 4.1 MoE Prefetch state */
    float                   d05_ema;
    uint8_t                 d05_active;
    uint8_t                 d05_pending_early[Q4_MAX_LAYERS_TOTAL];
    uint64_t                d05_pf_seq;
    uint64_t                d05_actual_seq;
    uint32_t                d05_auto_skips;
    uint32_t                d05_short_circuits;
    const void             *d05_cached_chdr;
    q4_d05_mailbox_t       *d05_cached_mb;
    /* Wave 4E (W4E-3): Phase 3 Parallel Multi-Agent Core (0 B heap until first multi-slot op!). */
    struct {
        uint32_t              active_slot_id; /* 0..7 or Q4_AGENT_SLOT_NONE */
        uint32_t              mb_scratch_cap_k;
        q4_preempt_ctrl_t    *preempt_ctrl;
        q4_agent_slot_desc_t *slot_table;     /* optional bound slot_table[8] */
        q4_agent_slot_desc_t *active_slot;    /* currently bound slot descriptor */
        q4_qsa_idx_state_t  (*slot_qsa_idx)[Q4_QSA_LAYERS + 1u];
        uint32_t              slot_qsa_evicted[Q4_AGENT_MAX_SLOTS][Q4_QSA_LAYERS + 1u];
        uint32_t              slot_gdn_l2_dirty[Q4_AGENT_MAX_SLOTS];
        uint32_t              slot_gdn_dma_written[Q4_AGENT_MAX_SLOTS];
        uint32_t              slot_gdn_f16_packed[Q4_AGENT_MAX_SLOTS];
        uint32_t              slot_gdn_f16_banned[Q4_AGENT_MAX_SLOTS];
        uint8_t               slot_initialized[Q4_AGENT_MAX_SLOTS];
        uint8_t               saved_legacy_valid;
        uint32_t              last_layer;
        q4_qsa_idx_state_t    saved_legacy_idx[Q4_QSA_LAYERS + 1u];
        q4_verify_shadow_t    slot_shadow[Q4_AGENT_MAX_SLOTS];
        q4_verify_shadow_t    saved_legacy_shadow;
        float                *mb_scratch;     /* [cap_k * (8192 + 4160 + 4096)] lazy microbatch scratch */
    } agent_rt;
    /* EG-B5: Optional Q4DY DFly2 zero-KV QSA drafter runtime (0 B heap when unloaded!). */
    q4_dfly2_rt_t           dfly2;
    int                     ready;
} q4_engine_ctx_t;

#if defined(__cplusplus)
static_assert(offsetof(q4_cmd_t, grammar_mask_vaddr) == 248u,
              "q4_cmd_t.grammar_mask_vaddr must be at byte offset 248");
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(offsetof(q4_cmd_t, grammar_mask_vaddr) == 248u,
               "q4_cmd_t.grammar_mask_vaddr must be at byte offset 248");
#endif

/* EG-A5: Packed uint64_t valid-token bitmask helpers (0 overhead when mask == NULL). */
static inline int q4_gmask_allow(const uint64_t *mask, uint32_t vid) {
    return ((mask[vid >> 6] >> (vid & 63u)) & 1ULL) != 0ULL;
}
static inline int q4_gmask_row_allow(const uint64_t *mask, uint8_t pos0_only,
                                     uint32_t row, uint32_t vid) {
    if (!mask || (pos0_only && row != 0u)) return 1;
    return q4_gmask_allow(mask, vid);
}

/* EG-A4 (tvm-tirx#34): Explicit Hexagon syncht before/after HMX VTCM dispatch
 * so all prior HVX/scalar VTCM stores retire before HMX mxmem reads and HMX
 * mxmem=cvt outputs retire before HVX consumers read them. */
static inline void q4_hmx_syncht(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#endif
}

/* Session & worker helpers (q4_dsp_main.c on DSP, shim in q4_engine.c on host) */
typedef void (*q4_hmx_job_fn_t)(void *arg);
void             q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg);
uint32_t         q4_session_n_workers(const q4_dsp_session_t *sess);
uint32_t         q4_session_flags(const q4_dsp_session_t *sess);
uint64_t         q4_session_watchdog_limit(const q4_dsp_session_t *sess);
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess);
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *sess);
int              q4_session_lock_hmx(q4_dsp_session_t *sess);
void             q4_session_unlock_hmx(q4_dsp_session_t *sess);
int              q4_session_hmx_available(const q4_dsp_session_t *sess);
int              q4_session_hmx_submit(q4_dsp_session_t *sess, q4_hmx_job_fn_t fn, void *arg);
int              q4_session_hmx_wait(q4_dsp_session_t *sess);
int              q4_session_abort_requested(const q4_dsp_session_t *sess);
void             q4_session_set_diag_stage(q4_dsp_session_t *sess, uint32_t stage);

static inline void q4_vtcm_preload_drain(q4_engine_ctx_t *ctx) {
    if (ctx && ctx->vtcm_preload.inflight) {
#ifdef __hexagon__
        q4_dma_ctx_t *dma = ctx->sess ? q4_session_dma(ctx->sess) : NULL;
        if (dma) (void)q4_dma_wait_all(dma);
#endif
        ctx->vtcm_preload.inflight  = 0u;
        ctx->vtcm_preload.src_ptr   = NULL;
        ctx->vtcm_preload.src_va64  = 0ULL;
        ctx->vtcm_preload.bytes     = 0u;
    }
}

/* Vision ViT encoder (vision_vit.c — Mode D INT8 Deep-HMX on DSP + portable C11 host-ref) */
int              q4_vision_vit_encode(q4_dsp_session_t *sess, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int              q4_vision_vit_encode_ref(const void *q4v_base, size_t q4v_bytes,
                                          const float *patches_in, uint32_t n_patches,
                                          uint32_t pw, uint32_t ph, uint32_t enc_flags,
                                          uint32_t step_flags, float *emb_out,
                                          uint32_t *out_n_tokens);

/* Engine lifecycle & forward API (q4_engine.c) */
int  q4_engine_init(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                    q4_mem_region_t *regions, q4_state_desc_t *state,
                    q4_miss_mailbox_t *miss_mb, uint32_t max_batch_k);
void q4_engine_destroy(q4_engine_ctx_t *ctx);
int  q4_engine_reset_state(q4_engine_ctx_t *ctx);
int  q4_engine_sync_state(q4_engine_ctx_t *ctx, uint32_t dir,
                          void *aux_ptr, size_t aux_cap, uint32_t *out_written);
int  q4_engine_q4pc_slot_op(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
/* Wave 4E (W4E-3): Phase 3 Parallel Multi-Agent Core (opcodes 40, 41, 42 against q4_agent_pool.h). */
int  q4_engine_agent_slot_bind(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_agent_microbatch(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_agent_resume_layer(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_forward_trunk(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_two_pass_pass_a(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_two_pass_pass_b(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_two_pass_epilogue(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_two_pass_dense_pre(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_two_pass_dense_post(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
/* v1.3.0 Track A (#964): D0.5 Adaptive UFS 4.1 MoE Prefetch hooks (moe_fused.c -> q4_engine.c) */
void q4_d05_on_real_router(q4_engine_ctx_t *ctx, uint32_t layer_id,
                           const float *r_logits, uint32_t batch_k,
                           uint32_t n_exp, uint32_t step_flags);
void q4_d05_on_layer_misses(q4_engine_ctx_t *ctx, uint32_t layer_id,
                            uint32_t batch_k, uint32_t n_misses,
                            uint32_t step_flags);
int  q4_engine_commit_state(q4_engine_ctx_t *ctx, uint32_t n_keep);
int  q4_engine_commit_state_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path);
int  q4_tree_validate_win_path(const q4_engine_ctx_t *ctx, uint32_t n_keep,
                               uint64_t packed_win_path, uint8_t out_win_path[8]);
/* Arm 22a / v2.0 draft vocab-band: W1 uses [0, 131072) U [248044, V); SPLIT_W6_hi2 draft
 * starts at [0, 32768) U [248044, V) (-124 MiB, lossless since target verifies full 248K) and
 * auto-expands to 131K then full vocab whenever higher-band tokens appear. */
#define Q4_DF2_VBAND_32K_END     32768u
#define Q4_DF2_VBAND_LO_END      131072u
#define Q4_DF2_VBAND_HI_START    248044u
#define Q4_FRSPEC_MAX_PROMPT     5536u   /* Primary V_eff=65536: 60000 static + <=5536 V_prompt */
#define Q4_FRSPEC_DEFAULT_STATIC 60000u  /* TILE32-aligned (1875 * 32) stratified static prefix */
#define Q4_FRSPEC_BITSET_WORDS   8192u   /* Covers token IDs [0 .. 262143] */

void q4_engine_frspec_reset_prompt(q4_engine_ctx_t *ctx);
void q4_engine_frspec_observe_tokens(q4_engine_ctx_t *ctx, const uint32_t *toks, uint32_t n);
int  q4_engine_set_df2_frspec(q4_engine_ctx_t *ctx, int enabled,
                              uint32_t static_prefix_end, uint32_t tail_hi_start,
                              const uint32_t *extra_prompt_ids, uint32_t n_extra);

static inline int q4_tok_in_df2_mid_band(uint32_t tok) {
    return (tok >= Q4_DF2_VBAND_LO_END && tok < Q4_DF2_VBAND_HI_START);
}
static inline int q4_tok_in_df2_hi32k_band(uint32_t tok) {
    return (tok >= Q4_DF2_VBAND_32K_END && tok < Q4_DF2_VBAND_HI_START);
}
static inline int q4_df2_should_observe(const q4_engine_ctx_t *ctx) {
    return (!ctx->df2_mid_vocab_seen || (ctx->df2_frspec.enabled && !ctx->df2_frspec.overflow));
}
static inline void q4_df2_observe_tok(q4_engine_ctx_t *ctx, uint32_t tok) {
    if (q4_tok_in_df2_mid_band(tok)) {
        ctx->df2_mid_vocab_seen = 1u;
        ctx->df2_hi32k_seen     = 1u;
    } else if (q4_tok_in_df2_hi32k_band(tok)) {
        ctx->df2_hi32k_seen     = 1u;
    }
    if (ctx->df2_frspec.enabled && !ctx->df2_frspec.overflow) {
        q4_engine_frspec_observe_tokens(ctx, &tok, 1u);
    }
}

int  q4_engine_lm_head(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                       uint32_t flags, float *logits_out, uint32_t *argmax_out,
                       uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof);
int  q4_engine_lm_head_ex(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                          uint32_t flags, float *logits_out, uint32_t *argmax_out,
                          uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof,
                          int use_df2_vband);
int  q4_engine_lm_head_ex2(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                           uint32_t flags, float *logits_out, uint32_t *argmax_out,
                           float *argmax_val_out, uint32_t *top16_ids_out,
                           float *top16_vals_out, q4_prof_t *prof, int use_df2_vband);

/* Reusable math primitives (q4_engine.c) */
void q4_rms_norm_f32(float *out, const float *x, const float *w, uint32_t d,
                     float eps, int plus_one, int use_ref);
void q4_grouped_rms_norm_f32(float *out, const float *x, const float *w,
                             uint32_t groups, uint32_t d, float eps, int plus_one, int use_ref);
void q4_l2_norm_f32(float *out, const float *x, uint32_t d, float eps, int use_ref);
void q4_rope_neox_f32(float *x, uint32_t rot_dim, const double *inv_freq,
                      int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope);
void q4_rope_neox_sincos_f32(uint32_t rot_dim, const double *inv_freq,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope,
                             float *cos_out, float *sin_out, int use_ref);
void q4_rope_neox_apply_f32(float *heads, uint32_t n_heads, uint32_t head_stride_f32,
                            uint32_t rot_dim, const float *cos_tab, const float *sin_tab,
                            int use_ref);
void q4_hc_read(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                const q4_tensor_view_t *w_norm,
                const q4_tensor_view_t *w_down_inj,
                const q4_tensor_view_t *w_down,
                const q4_tensor_view_t *w_inj,
                const q4_tensor_view_t *w_up,
                uint32_t flags, float *mixed_out, float *inj_out);
void q4_hc_read_ex(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                   const q4_tensor_view_t *w_norm,
                   const q4_tensor_view_t *w_down_inj,
                   const q4_tensor_view_t *w_down,
                   const q4_tensor_view_t *w_inj,
                   const q4_tensor_view_t *w_up,
                   const q4_tensor_view_t *next_w, uint32_t next_rows,
                   uint32_t flags, float *mixed_out, float *inj_out);
/* Wave-9 Pillar 2: Fused interior hc_write + hc_norm + w_inj + hn_t32 + scaled-FP16 HMX! */
void q4_hc_write_read_fused_ex(q4_engine_ctx_t *ctx, float *R, uint32_t batch_k,
                               const float *prev_bo, const float *prev_inj,
                               const q4_tensor_view_t *w_norm,
                               const q4_tensor_view_t *w_down_inj,
                               const q4_tensor_view_t *w_down,
                               const q4_tensor_view_t *w_inj,
                               const q4_tensor_view_t *w_up,
                               const q4_tensor_view_t *next_w, uint32_t next_rows,
                               uint32_t flags, float *mixed_out, float *inj_out);
void q4_extract_topk_batch(q4_engine_ctx_t *ctx, const float *rows,
                           uint32_t n_rows, uint32_t vocab,
                           uint32_t *argmax_out, uint32_t *top16_ids_out,
                           float *top16_vals_out, int use_ref);
void q4_hc_write(float *R, const float *block_out, const float *inj, uint32_t batch_k,
                 int use_ref);
void q4_hc_write_ctx(q4_engine_ctx_t *ctx, float *R, const float *block_out,
                     const float *inj, uint32_t batch_k, int use_ref);
int  q4_tensor_load_f32(const q4_tensor_view_t *tv, float *dst, uint32_t max_elems);
void q4_dbg_emit(q4_engine_ctx_t *ctx, uint32_t point, uint32_t layer_id,
                 const char *name, const void *data, size_t bytes);

/* Exact scalar C11 dequantizer & FWHT reference (q4_dequant_ref.c) */
size_t q4_tile32_bytes(uint16_t qtype, uint32_t k_cols);
size_t q4_trellis32_tile_bytes(uint16_t qtype);
void   q4_quantize_q8_g512_pack(const float *x, uint32_t k, uint32_t *x_pack_out, float *d_out);
int    q4_dequant_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                          int8_t scale_exp_bias, const uint8_t *base,
                          const uint32_t *plane_off, uint32_t row_idx,
                          uint32_t n_cols, float *out_f32);
int    q4_p12_validate_blob(const uint8_t *base, uint32_t expected_rows,
                            uint32_t expected_cols, uint64_t avail_bytes,
                            q4_p12_mat_hdr_t *hdr_out);
float  q4_p12_dot_row_f32(const uint8_t *base, uint32_t row_idx,
                          uint32_t col_start, uint32_t col_count,
                          const float *x_f32, int8_t scale_exp_bias, int use_ref);
float  q4_dot_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                      int8_t scale_exp_bias, const uint8_t *base,
                      const uint32_t *plane_off, uint32_t row_idx,
                      uint32_t n_cols, const float *x_f32, float *tmp_row_f32);
int    q4_fwht_apply_ref(float *x, uint32_t n_elems, uint32_t block_size,
                         uint32_t flags, uint32_t fwht_seed);
void   q4_quantize_q8_g64_ref(const float *x, uint32_t k, int8_t *q_out,
                              float *d_out, int32_t *sum_out);
void   q4_quantize_q8_g32_ref(const float *x, uint32_t k, int8_t *q_out,
                              float *d_out, int32_t *sum_out);
void   q4_pack_w1_sign_f32(const float *x, uint32_t k, uint8_t *bits_out);
float  q4_fp8_e4m3_to_f32(uint8_t bits);

/* Unified parallel matrix multiply / matvec dispatcher (q4_matmul.c) */
void q4_linear_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                   const float *X, uint32_t batch_k,
                   uint32_t row_start, uint32_t row_count,
                   uint32_t flags, float *Y, uint32_t y_stride);
int  q4_linear_hc_up_mix4_hmx_i8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                 const float *lo, const float *hn, uint32_t batch_k,
                                 uint32_t flags, float *mixed_out);
/* Wave-9 Pillar 2: Chained Scaled-FP16 Deep-HMX for Q8_G64 HC w_down (K=2048) & w_up (K=256, sp=32). */
int  q4_linear_hc_down_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_down,
                                 const uint8_t *act_crot_all_4k0, const float *sx_all_4k0,
                                 const float *hn_flat_if_null, int down_already_in_vtcm,
                                 uint32_t batch_k, uint32_t step_flags, float *lo_out);
int  q4_linear_hc_up_mix4_hmx_hf_q8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_up,
                                    float *lo_inout, int do_lo_silu,
                                    const float *hn_buf, int hn_is_t32,
                                    int *up_in_vtcm_io,
                                    uint32_t batch_k, uint32_t step_flags, float *mixed_out);
/* #1037: Wave-13C True Weight-Stationary mHC (1x uDMA + 1x unpack across s_tok <= 2048,
 * 4 MiB TLB page-safe VTCM planner, optional fused prev_bo/prev_hp writeback into R!). */
typedef struct {
    size_t off_wgt;    /* 1,024 KiB HMX weight bank (4 MiB page-safe + 8 KiB guard) */
    size_t off_act[2]; /* 2 x 512 KiB HMX act banks (4 MiB page-safe + 8 KiB guard) */
    size_t off_out[2]; /* 2 x 256 KiB HMX out banks (4 MiB page-safe + 8 KiB guard) */
    size_t off_tmp_w;  /* 512 KiB HVX-only unpack scratch */
    size_t off_wraw;   /* 2,176 KiB uDMA+HVX raw weight buffer */
    size_t hmx_end;
    size_t total_bytes;
    int    valid;
} q4_hc_ws_vtcm_layout_t;
int  q4_hc_ws_plan_vtcm(q4_hc_ws_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes);
/* Drop 2C (G1): 4 MiB TLB page-safe VTCM layout planner for WS W8A8 64xK TILE32 slab (54.8 TOPS). */
typedef struct {
    size_t   off_act[2];      /* 2 x (k_tile * 64 B) HMX U8 act banks */
    size_t   off_out[2];      /* 2 x (b_out * n_kblk * 8 KiB) HMX hi+lo out banks */
    size_t   off_bias;        /* p_blk * n_kblk * 1 KiB HMX hi+lo bias bank */
    size_t   off_wgt;         /* p_blk * (k_tile * 64 B) HMX S8 weight bank */
    size_t   off_vbuf;        /* vbuf_p * pair_bytes raw uDMA weight buffer (HVX-only) */
    size_t   hmx_end;
    size_t   total_bytes;
    uint32_t p_blk;           /* 64-row pairs resident simultaneously in VTCM */
    uint32_t b_out;           /* pairs per HMX batch submission */
    uint32_t k_acc;           /* full-K accumulation block (2048, 512, 256, or 128) */
    uint32_t n_kblk;          /* k_tile / k_acc drains per pair */
    uint32_t vbuf_p;          /* raw uDMA weight chunk pairs (<= p_blk) */
    int      use_udma;
    int      valid;
} q4_t32_ws_u8_vtcm_layout_t;
int  q4_t32_ws_u8_plan_vtcm(q4_t32_ws_u8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes,
                            uint32_t k_tile, uint32_t n_pairs, size_t pair_bytes, int want_udma);
typedef struct {
    const float *x_ptr;
    uint32_t     s_tok;
    uint32_t     k_cols;
    uint32_t     k_acc;
    uint32_t     fwht_flags;
    uint32_t     fwht_seed;
    uint16_t     fwht_blk;
    uint8_t      valid;
    uint8_t      pad;
} q4_t32_ws_u8_act_t;
/* Wave 3A (R1+P1) + Wave 3C (R3+P3): 4 MiB TLB page-safe VTCM planner & WS Scaled-FP16 Deep-HMX. */
typedef struct {
    size_t   off_wgt;         /* p_wgt0 * (k_tile * 128 B) HMX FP16 weight bank 0 (<= 2 MiB) */
    size_t   off_wgt_hi;      /* (p_blk - p_wgt0) * (k_tile * 128 B) weight bank 1 (0 if p_wgt0==p_blk) */
    size_t   off_act[2];      /* 2 x (m_sl * k_tile * 64 B) HMX FP16 act ping-pong */
    size_t   off_out[2];      /* 2 x (p_blk * m_sl * 4096 B) HMX FP16 out ping-pong */
    size_t   off_tmp_w;       /* 64 * k_tile * 2 B HVX-only unpack scratch */
    size_t   off_p12_raw[2];  /* 2 x raw P12 (sm+ex) uDMA ping-pong banks (0 if unavailable) */
    uint32_t p12_raw_rows;    /* rows per raw P12 uDMA chunk (256 or 128, 0 if disabled) */
    size_t   hmx_end;
    size_t   total_bytes;
    uint32_t p_blk;           /* 64-row pairs resident simultaneously in VTCM (up to 16) */
    uint32_t p_wgt0;          /* pairs in off_wgt bank 0 (<= 8 for K=2048) */
    uint32_t m_sl;            /* 32-token blocks per slab (up to 16 -> 512 tok/slab for router) */
    int      valid;
} q4_p12_ws_hf_vtcm_layout_t;
int  q4_p12_ws_hf_plan_vtcm(q4_p12_ws_hf_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes,
                            uint32_t k_tile, uint32_t n_pairs,
                            uint32_t max_p_blk, uint32_t max_m_sl);
typedef struct {
    const float *x_ptr;
    uint32_t     s_tok;
    uint32_t     k_cols;
    uint8_t      valid;
    uint8_t      pad[3];
} q4_bf16_ws_act_t;
typedef struct {
    const uint16_t *q_eff_f16;/* [4][s_tok][2048] stream-major FP16 precomputed q_eff! */
    float          *ss_h;     /* [s_tok * 4 * 2] per-half-stream sum(k^2) (0 atomics!) */
    float          *dot_h;    /* [s_tok * 4 * 2] per-half-stream dot(k, q_eff) */
    uint32_t        s_tok;    /* stream stride = s_tok * 2048 u16 */
} q4_ple_gate_acc_t;
void q4_linear_ws_bf16_p12_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                              const float *X, uint32_t s_tok,
                              uint32_t row_start, uint32_t row_count,
                              uint32_t step_flags, float *Y, uint32_t y_stride,
                              q4_bf16_ws_act_t *ws_act);
int  q4_linear_ws_bf16_p12_ple_gate(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                    const float *X, uint32_t s_tok,
                                    uint32_t step_flags, q4_bf16_ws_act_t *ws_act,
                                    const q4_ple_gate_acc_t *ple_acc);
int  q4_moe_router_ws_p12_hmx(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_router,
                              const float *x_in, uint32_t s_tok,
                              uint32_t top_k, uint32_t k_train, uint32_t k_sel,
                              int use_eq4_cal, float r_scale, uint32_t step_flags,
                              uint16_t *router_idx_out, float *router_w_out);
/* Wave 3A (S2) + Wave 3C (S3): Full-K W8A8 Dual-VTCM Shared Expert (K_acc=2048/512, 2 submits/slab). */
typedef struct {
    size_t   off_wg;          /* 1,024 KiB w_gate S8 croton (8 pairs x K_acc=2048) */
    size_t   off_wu;          /* 1,024 KiB w_up S8 croton (8 pairs x K_acc=2048) */
    size_t   off_wd;          /* 1,024 KiB w_down S8 croton (32 pairs x K_acc=512) */
    size_t   off_out[2];      /* 2 x 256 KiB HMX hi+lo out ping-pong */
    size_t   off_bg;          /*   8 KiB w_gate hi+lo bias (8 pairs x 1 KiB) */
    size_t   off_bu;          /*   8 KiB w_up hi+lo bias (8 pairs x 1 KiB) */
    size_t   off_bd;          /*  32 KiB w_down hi+lo bias (32 pairs x 1 KiB) */
    size_t   off_act_gu;      /* 128 KiB 64x2048 U8 act bank 0 */
    size_t   off_act_gu_hi;   /* 128 KiB 64x2048 U8 act bank 1 (ping-pong!) */
    size_t   off_act_dn;      /*  32 KiB 64x512  U8 act bank */
    size_t   out_slot_bytes;  /* 256 KiB */
    size_t   bias_gu_bytes;   /*   8 KiB */
    size_t   bias_dn_bytes;   /*  32 KiB */
    uint32_t b_gu;            /*  8 pairs (ALL gate + ALL up in 1 submit!) */
    uint32_t b_dn;            /* 32 pairs (ALL down in 1 submit!) */
    size_t   total_bytes;
    int      valid;
} q4_sh_ws_w8a8_vtcm_layout_t;
int  q4_sh_ws_w8a8_plan_vtcm(q4_sh_ws_w8a8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes);
/* Wave 3C-1B (HC-W3C): Single-Pass Dual-VTCM Full-K W8A8 mHC (w_down K_acc=2048 + w_up K_acc=256)
 * with VTCM-resident FP16 hn_slab[0..1] (2 x 512 KiB HVX-only banks -> 0 DDR hn_slab thrash!). */
typedef struct {
    size_t   off_wdn[2];      /* 2 x 1,024 KiB w_down S8 crotons (pairs 0..1, 2..3) */
    size_t   off_wup[2];      /* 2 x 1,024 KiB w_up S8 crotons (channel-interleaved g_d 0..15, 16..31) */
    size_t   off_act_dn;      /*       512 KiB 64x8192 U8 act bank */
    size_t   off_out_dn;      /*       128 KiB 4 pairs x 4 K_acc=2048 blocks x 8 KiB */
    size_t   off_out_up[2];   /* 2 x   512 KiB 64 pairs x 8 KiB (also 1x weight uDMA ping-pong!) */
    size_t   off_bias_up;     /*       128 KiB 128 pairs x 1 KiB */
    size_t   off_bias_dn;     /*        16 KiB 4 pairs x 4 blocks x 1 KiB */
    size_t   off_act_up;      /*        16 KiB 64x256 U8 act */
    size_t   off_hn_f16[2];   /* Legacy alias: off_hn_tok[0][0], off_hn_tok[1][0] */
    size_t   off_hn_tok[2][64]; /* 2 x 64 x 16 KiB HVX-only VTCM FP16 hn slabs (ping-pong!) */
    size_t   total_bytes;
    int      valid;
} q4_hc_ws_w8a8_vtcm_layout_t;
int  q4_hc_ws_w8a8_plan_vtcm(q4_hc_ws_w8a8_vtcm_layout_t *L, uintptr_t base_va, size_t budget_bytes);
int  q4_moe_eval_shared_ws_fused_w8a8(q4_engine_ctx_t *ctx,
                                      const q4_tensor_view_t *w_sg,
                                      const q4_tensor_view_t *w_gate,
                                      const q4_tensor_view_t *w_up,
                                      const q4_tensor_view_t *w_down,
                                      const float *x_in, uint32_t s_tok,
                                      uint32_t step_flags, float *y_shared_out);

/* Wave 3A (R2): Exact shared softmax + Top-K + renormalization helper for 8T router paths. */
static inline void q4_moe_router_topk_from_probs(const float *probs, uint32_t n_exp,
                                                 uint32_t top_k, uint32_t k_train,
                                                 uint32_t k_sel, int use_eq4_cal,
                                                 float r_scale,
                                                 uint16_t *idx_dst, float *w_dst) {
    uint32_t best_id[Q4_MOE_MAX_TOP_K];
    float    best_p[Q4_MOE_MAX_TOP_K];
    for (uint32_t k = 0u; k < k_sel; ++k) { best_id[k] = 0xFFFFFFFFu; best_p[k] = -1.0f; }
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const float pe = probs[e];
        if (pe > best_p[k_sel - 1u] ||
            (pe == best_p[k_sel - 1u] && e < best_id[k_sel - 1u])) {
            uint32_t pos = k_sel - 1u;
            while (pos > 0u &&
                   (pe > best_p[pos - 1u] || (pe == best_p[pos - 1u] && e < best_id[pos - 1u]))) {
                best_p[pos]  = best_p[pos - 1u];
                best_id[pos] = best_id[pos - 1u];
                pos--;
            }
            best_p[pos]  = pe;
            best_id[pos] = e;
        }
    }
    float wsum = 0.0f;
    if (use_eq4_cal) {
        for (uint32_t k = 0u; k < k_train; ++k) wsum += best_p[k];
        if (wsum < 1.0e-8f) wsum = 1.0e-8f;
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) wsum += best_p[k];
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    }
    const float inv_w = r_scale / wsum;
    for (uint32_t k = 0u; k < top_k; ++k) {
        idx_dst[k] = (uint16_t)best_id[k];
        w_dst[k]   = best_p[k] * inv_w;
    }
}

/* Wave 3A (H2): Optional prev_bo2 (y_gpu) fused writeback into Weight-Stationary FP16 mHC! */
int  q4_hc_read_ws_q8_hmx_ex(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                             const float *prev_bo, const float *prev_bo2,
                             const float *prev_hp,
                             const q4_tensor_view_t *w_norm,
                             const q4_tensor_view_t *w_down,
                             const q4_tensor_view_t *w_inj,
                             const q4_tensor_view_t *w_up,
                             float eps, int plus_one, uint32_t step_flags,
                             float *mixed_out, float *hp_out);
int  q4_hc_read_ws_q8_hmx(q4_engine_ctx_t *ctx, float *R, uint32_t s_tok,
                          const float *prev_bo, const float *prev_hp,
                          const q4_tensor_view_t *w_norm,
                          const q4_tensor_view_t *w_down,
                          const q4_tensor_view_t *w_inj,
                          const q4_tensor_view_t *w_up,
                          float eps, int plus_one, uint32_t step_flags,
                          float *mixed_out, float *hp_out);
void q4_linear_vtcm_t32_prequant(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                 const uint8_t *vtcm_base, uint32_t row_count,
                                 const int8_t *xq, const float *xd, const int32_t *xsum,
                                 uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride);
#ifdef __hexagon__
void q4_fwht64_apply_hvx(float *x, uint32_t k_cols, uint32_t tflags, uint32_t fwht_seed);
#endif
void q4_linear_t32_prequant_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                uint32_t row_start, uint32_t row_count,
                                const int8_t *xq, const float *xd, const int32_t *xsum,
                                uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride);
void q4_prepare_act_t32_g64(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                            const float *X, uint32_t batch_k, uint32_t flags,
                            const int8_t **out_xq, const float **out_xd,
                            const int32_t **out_xsum, int stage_vtcm);
void q4_act_t32_g64_slice(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                          const float *X, uint32_t batch_k, uint32_t flags,
                          int8_t *xq_out, float *xd_out, int32_t *xsum_out,
                          uint32_t wid, uint32_t nw);
void q4_lin_t32_vtcm_slice(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                           const uint8_t *vtcm_base, uint32_t row_count,
                           const int8_t *xq, const float *xd, const int32_t *xsum,
                           uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride,
                           uint32_t wid, uint32_t nw);
uint32_t q4_udma_first_chunk_bytes(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                   uint32_t row_count, uint32_t batch_k, uint32_t flags);
void q4_prepare_act_fnti8_g512(q4_engine_ctx_t *ctx, const float *X, uint32_t batch_k,
                               uint32_t k_cols, uint16_t fwht_blk, uint32_t tflags,
                               uint32_t fwht_seed, uint32_t step_flags,
                               uint32_t *xp_out, float *xd_out);
void q4_linear_fnti8_gate_up_prequant(q4_engine_ctx_t *ctx, uint16_t q_gate, uint16_t q_up,
                                      int8_t scale_exp_bias,
                                      const uint8_t *base_gate, const uint8_t *base_up,
                                      uint32_t k_cols, uint32_t inter,
                                      const uint32_t *xp, const float *xd,
                                      uint32_t batch_k, float *y_gate, float *y_up);
void q4_linear_pair_shared_x(q4_engine_ctx_t *ctx,
                             const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
                             const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
                             const float *X, uint32_t batch_k, uint32_t flags);
/* Wave 2B-2 (MUL_MAT_NX_GLU): N-way shared-activation HMX/HVX prefill packing (q+k+v, gate+up)! */
void q4_linear_multi_shared_x(q4_engine_ctx_t *ctx, uint32_t n_dst,
                              const q4_tensor_view_t *const *W_arr,
                              const uint32_t *rows_arr,
                              float *const *Y_arr, const uint32_t *ys_arr,
                              const float *X, uint32_t batch_k, uint32_t flags);
/* Phase-2 (#895 / #867): DSP Two-Pass K_super=2048 capability bit & max s_tok */
#ifndef Q4_DSP_CAP_TWO_PASS_K2048
#define Q4_DSP_CAP_TWO_PASS_K2048   (1u << 11)
#endif
/* v1.2.0 Track A (#915 / #840): Two-Pass NPU || Adreno 840 Vulkan CoopMat FP16 hooks */
#ifndef Q4_DSP_CAP_TWO_PASS_GPU_FUSE
#define Q4_DSP_CAP_TWO_PASS_GPU_FUSE (1u << 12)
#endif
/* v1.3.0 Track A (#964 / #963): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch */
#ifndef Q4_TWO_PASS_MAX_STOK
#define Q4_TWO_PASS_MAX_STOK        2048u
#endif

/* Wave-13C: Weight-stationary FITQ-t4 W8A16 Deep-HMX linear API for s_tok <= 2048
 * (1x weight uDMA+unpack across all s_tok; cross-matrix activation cache in ctx->buf_qkvz). */
typedef struct {
    const float   *x_ptr;
    const uint8_t *in_signs_ptr;
    float          max_norm_a;
    uint32_t       s_tok;
    uint32_t       k_cols;
    uint16_t       rot_in;
    uint16_t       c256;
    uint8_t        has_in_signs;
    uint8_t        valid;
    uint8_t        pad[2];
} q4_fitq_ws_act_t;

void q4_linear_ws_f32_cached(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t s_tok,
                             uint32_t row_start, uint32_t row_count,
                             uint32_t flags, float *Y, uint32_t y_stride,
                             q4_fitq_ws_act_t *ws_act, q4_t32_ws_u8_act_t *t32_act);
void q4_linear_ws_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                         const float *X, uint32_t s_tok,
                         uint32_t row_start, uint32_t row_count,
                         uint32_t flags, float *Y, uint32_t y_stride,
                         q4_fitq_ws_act_t *ws_act);
void q4_linear_ws_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                      const float *X, uint32_t s_tok,
                      uint32_t row_start, uint32_t row_count,
                      uint32_t flags, float *Y, uint32_t y_stride);
void q4_linear_pair_ws_f32(q4_engine_ctx_t *ctx,
                           const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
                           const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
                           const float *X, uint32_t s_tok, uint32_t flags);
/* Wave 3C-2 (G-IN): Paired FITQ-t4 WS W8A8 emitting FP16 directly (0 B extra DDR bounce!). */
int  q4_linear_pair_ws_fitq_f16_ex(q4_engine_ctx_t *ctx,
                                   const q4_tensor_view_t *W0, uint32_t rows0,
                                   uint16_t *Y0_f16, uint32_t ys0_h,
                                   const q4_tensor_view_t *W1, uint32_t rows1,
                                   uint16_t *Y1_f16, uint32_t ys1_h,
                                   const float *X, uint32_t s_tok, uint32_t flags);
/* Wave 3C-2 (G-FUSE): Consume pre-packed act_u8+sx in ctx->buf_qkvz (skips act worker on SSM_OUT!). */
int  q4_linear_ws_tile32_prepacked_u8(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                      uint32_t s_tok, uint32_t row_start, uint32_t row_count,
                                      uint32_t step_flags, float *Y, uint32_t y_stride,
                                      int act_already_cleaned);
void q4_linear_col_slice_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t batch_k,
                             uint32_t col_start, uint32_t col_count,
                             uint32_t flags, float *Y, int accumulate);
void q4_linear_raw_f32(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                       uint32_t tflags, uint16_t fwht_blk, uint32_t fwht_seed,
                       int8_t scale_exp_bias, const uint8_t *base,
                       const uint32_t *plane_off, uint32_t k_cols, uint32_t n_rows,
                       const float *X, uint32_t batch_k, uint32_t step_flags,
                       float *Y, uint32_t y_stride);
int  q4_lm_head_shortlist_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                              const q4_tensor_view_t *W_1bit,
                              const q4_tensor_view_t *W_rnorm,
                              const float *x_row, uint32_t step_flags,
                              uint32_t top_m, float *logits_out,
                              uint32_t *top16_ids, float *top16_vals,
                              uint32_t *argmax_out);
int  q4_lm_head_shortlist_batch_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                    const q4_tensor_view_t *W_1bit,
                                    const q4_tensor_view_t *W_rnorm,
                                    const float *x_rows, uint32_t n_rows,
                                    uint32_t step_flags, uint32_t top_m,
                                    float *logits_out, uint32_t *top16_ids_out,
                                    float *top16_vals_out, uint32_t *argmax_out);
int  q4_lm_head_shortlist_batch_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                       const q4_tensor_view_t *W_1bit,
                                       const q4_tensor_view_t *W_rnorm,
                                       const float *x_rows, uint32_t n_rows,
                                       uint32_t step_flags, uint32_t top_m,
                                       float *logits_out, uint32_t *top16_ids_out,
                                       float *top16_vals_out, uint32_t *argmax_out,
                                       uint32_t band_lo_end, uint32_t band_hi_start);
int  q4_lm_head_shortlist_batch_f32_frspec(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                           const q4_tensor_view_t *W_1bit,
                                           const q4_tensor_view_t *W_rnorm,
                                           const float *x_rows, uint32_t n_rows,
                                           uint32_t step_flags, uint32_t top_m,
                                           float *logits_out, uint32_t *top16_ids_out,
                                           float *top16_vals_out, uint32_t *argmax_out,
                                           uint32_t band_lo_end, uint32_t band_hi_start,
                                           const uint32_t *scatter_ids, uint32_t n_scatter);
/* Wave v2.2 (#1533): 2-bit Gaussian Lloyd-Max FWHT-128 V6_vlutvvb LM-head shortlist (M=1..8). */
int  q4_lm_head_shortlist_w2_batch_f32_v(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                         const q4_tensor_view_t *W_2bit,
                                         const float *x_rows, uint32_t n_rows,
                                         uint32_t step_flags, uint32_t top_m,
                                         float *logits_out, uint32_t *top16_ids_out,
                                         float *top16_vals_out, uint32_t *argmax_out,
                                         float *argmax_val_out,
                                         uint32_t band_lo_end, uint32_t band_hi_start,
                                         const uint32_t *scatter_ids, uint32_t n_scatter);
int  q4_lm_head_shortlist_w2_batch_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                       const q4_tensor_view_t *W_2bit,
                                       const float *x_rows, uint32_t n_rows,
                                       uint32_t step_flags, uint32_t top_m,
                                       float *logits_out, uint32_t *top16_ids_out,
                                       float *top16_vals_out, uint32_t *argmax_out,
                                       uint32_t band_lo_end, uint32_t band_hi_start,
                                       const uint32_t *scatter_ids, uint32_t n_scatter);
int  q4_lm_head_shortlist_w2_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                 const q4_tensor_view_t *W_2bit,
                                 const float *x_row, uint32_t step_flags,
                                 uint32_t top_m, float *logits_out,
                                 uint32_t *top16_ids, float *top16_vals,
                                 uint32_t *argmax_out);
/* EG-B5 DFly2: Stage-B 1x batched C2A W2 top-M shortlist IDs only (M<=128) + Stage-C exact row rerank. */
int  q4_lm_head_w2_shortlist_ids_only(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_2bit,
                                      const float *x_rows, uint32_t n_rows,
                                      uint32_t step_flags, uint32_t top_m,
                                      uint32_t *cand_ids_out, float *cand_scores_out,
                                      uint32_t *cand_cnt_out);
int  q4_lm_head_rerank_rows_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                const float *x_row, const uint32_t *cand_ids,
                                uint32_t n_cands, uint32_t step_flags,
                                float *scores_out);
/* Wave-9 Pillar 3 / M1 + Wave 3A (P3) + Wave 4A (W4A-3): Zero-DDR-logits fused streaming W6_G64 / SPLIT_W6_hi2. */
int  q4_linear_t32_w6_topk_f32_frspec(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                      const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                      uint32_t *argmax_out, float *argmax_val_out,
                                      uint32_t *top16_ids_out, float *top16_vals_out,
                                      uint32_t band_lo_end, uint32_t band_hi_start,
                                      const uint32_t *scatter_ids, uint32_t n_scatter,
                                      uint32_t cand_cap_override);
int  q4_linear_t32_w6_topk_f32_ex2(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                   const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                   uint32_t *argmax_out, float *argmax_val_out,
                                   uint32_t *top16_ids_out, float *top16_vals_out,
                                   uint32_t band_lo_end, uint32_t band_hi_start,
                                   uint32_t cand_cap_override);
int  q4_linear_t32_w6_topk_f32_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                  const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                  uint32_t *argmax_out, float *argmax_val_out,
                                  uint32_t *top16_ids_out, float *top16_vals_out,
                                  uint32_t band_lo_end, uint32_t band_hi_start);
int  q4_linear_t32_w6_topk_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                               const float *x_final, uint32_t n_rows, uint32_t step_flags,
                               uint32_t *argmax_out, float *argmax_val_out,
                               uint32_t *top16_ids_out, float *top16_vals_out);
int  q4_linear_t32_w6_argmax_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                 const float *x_final, uint32_t n_rows, uint32_t step_flags,
                                 uint32_t *argmax_out, float *argmax_val_out);

/* Engine v1.1.0 Upgrade B: Runtime A/B toggle for 2-Group Ping-Pong HMX FP16 GDN (0 ABI change). */
#define Q4_STEP_FLAG_GDN_HMX_PP        (1u << 30)

/* Wave v2.2 (#1517): Opt-out of DCVS_v3 turbo sleep-latency vote (latency=2 us) for silicon A/B.
 * Bit 31 (0x80000000) avoids collision with Q4_STEP_FLAG_* (0..24), PREFETCH_D05 (27),
 * Q4_SESSION_FLAG_DMA_PACE_{AUTO,AGGR} (28/29), and default-ON Q4_STEP_FLAG_GDN_HMX_PP (30). */
#define Q4_DSP_SFLAG_NO_DCVS_LATENCY   (1u << 31)
#define Q4_DSP_DCVS_TURBO_LATENCY_US   2u /* Strictly > 1 us per Hexagon SDK 6.7.0.0 HAP_power.h */

static inline int q4_power_dcvs_want_latency(int turbo_active, uint32_t session_flags) {
    return (turbo_active && ((session_flags & Q4_DSP_SFLAG_NO_DCVS_LATENCY) == 0u)) ? 1 : 0;
}

/* Gated DeltaNet (deltanet_hmx.c) */
int      q4_deltanet_hmx_pp_run(q4_engine_ctx_t *ctx, float *layer_s_f32,
                                const float *h_norm, const float *gate_log,
                                const float *beta, float *o_out,
                                uint32_t batch_k, int grouped, int use_nop,
                                uint32_t gbit, int defer_wb,
                                int *wb_inflight_out, q4_dma_ctx_t **dma_wb_out);
int      q4_deltanet_hmx_pp_bench(q4_dsp_session_t *sess, uint32_t batch_k,
                                  uint32_t mode, uint64_t *pcycles_out,
                                  uint64_t *usec_out, float *cos_out);
int      q4_deltanet_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                   const float *x_in, uint32_t batch_k,
                                   uint32_t step_flags, float *y_out, q4_prof_t *prof);
int      q4_deltanet_layer_causal_batched(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                          const float *pre_qkv, const float *pre_aux_4160,
                                          uint32_t batch_k, uint32_t step_flags,
                                          float *o_gated_out, q4_prof_t *prof);
int      q4_deltanet_layer_causal_batched_ex(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                             const float *pre_qkv, const float *pre_aux_4160,
                                             uint32_t batch_k, uint32_t sub_off,
                                             uint32_t total_s_tok, uint32_t step_flags,
                                             float *o_gated_out, q4_prof_t *prof);
/* Wave 3C-2 (D1a): Materialize any Hexagon-local FP16-packed GDN S layers back to FP32 in-place. */
void     q4_deltanet_materialize_s_f32(q4_engine_ctx_t *ctx, uint32_t layer_mask);
int      q4_deltanet_proj_ba_ws_f16(q4_engine_ctx_t *ctx,
                                    const q4_tensor_view_t *w_beta,
                                    const q4_tensor_view_t *w_alp,
                                    const float *x_in, uint32_t s_tok,
                                    uint32_t step_flags,
                                    float *ba_out, uint32_t out_stride);
int      q4_deltanet_commit(q4_engine_ctx_t *ctx, uint32_t n_keep);
int      q4_deltanet_commit_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path);
int      q4_deltanet_state_save(const q4_state_desc_t *st, void *ckpt_dst);
int      q4_deltanet_state_restore(q4_state_desc_t *st, const void *ckpt_src);
uint64_t q4_deltanet_state_hash(const q4_state_desc_t *st);
void     q4_deltanet_advance_snap_1tok(q4_engine_ctx_t *ctx, uint32_t layer_id, uint32_t tok_idx,
                                       float *snap_s, float *snap_conv, int use_ref);
/* Arm 12 (GDN_FAST=1) + Arm 23a (C=64): Exact factored 8x8 block WY inverse (I+A)^-1. */
void     q4_gdn_wy_inv_factored8_f32(const float *A_32x32, float *T_32x32, uint32_t bt);
void     q4_gdn_wy_inv_factored8_64_f32(const float *A_64x64, float *T_64x64, uint32_t bt);

/* Qwen Sparse Attention (qsa_attn.c) */
int  q4_qsa_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                          const float *x_in, uint32_t batch_k,
                          uint32_t pos_start, const int32_t *pos_3d,
                          uint32_t step_flags, float *y_out, q4_prof_t *prof);
int  q4_qsa_layer_causal_batched(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                 const float *pre_q, const float *pre_aux_1664,
                                 uint32_t batch_k, uint32_t pos_start, const int32_t *pos_3d,
                                 uint32_t step_flags, float *o_gated_out, q4_prof_t *prof);
int  q4_qsa_commit(q4_engine_ctx_t *ctx, uint32_t n_keep);
int  q4_qsa_commit_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path);
/* BS-S1 / Wave-15B Q4PC prefix cache: pack/unpack qsa_idx[0..10] (+ r_mtp) Q4IX v1/v2 blob. */
#define Q4_SYNC_IDX_MAGIC     0x58493451u /* "Q4IX" */
#define Q4_SYNC_IDX_VER       1u          /* Legacy v1: FP32 ix_pooled (512 B/blk) */
#define Q4_SYNC_IDX_VER_BF16  2u          /* Wave-15B v2: IEEE-754 RNE BF16 ix_pooled (256 B/blk) */
#define Q4_SYNC_IDX_FLAG_RMTP (1u << 0)
#define Q4_SYNC_IDX_FLAG_BF16 (1u << 1)
size_t q4_qsa_idx_pack_state(q4_engine_ctx_t *ctx, uint8_t *dst, size_t cap);
int    q4_qsa_idx_unpack_state(q4_engine_ctx_t *ctx, const uint8_t *src, size_t len);
size_t q4_qsa_idx_pending_bytes(const q4_engine_ctx_t *ctx);
size_t q4_qsa_idx_pack_pending(const q4_engine_ctx_t *ctx, uint8_t *dst, size_t cap);
int    q4_qsa_idx_unpack_pending(q4_engine_ctx_t *ctx, const uint8_t *src, size_t len);

/* Fused MoE inside 8 MB VTCM (moe_fused.c) */
int  q4_moe_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                          const float *x_in, uint32_t batch_k,
                          uint32_t step_flags, float *y_out, q4_prof_t *prof);
int  q4_moe_eval_shared_and_router(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                   const float *x_in, uint32_t batch_k,
                                   uint32_t step_flags, float *y_shared_out,
                                   uint16_t *router_idx_out, float *router_w_out,
                                   q4_prof_t *prof);
int  q4_moe_eval_router_only(q4_engine_ctx_t *ctx, uint32_t layer_id,
                             const float *x_in, uint32_t s_tok,
                             uint32_t step_flags,
                             uint16_t *router_idx_out, float *router_w_out,
                             q4_prof_t *prof);
int  q4_moe_eval_shared_ws(q4_engine_ctx_t *ctx, uint32_t layer_id,
                           const float *x_in, uint32_t s_tok,
                           uint32_t step_flags, float *scratch_3072_per_tok,
                           float *y_shared_out, q4_prof_t *prof);
int  q4_moe_layer_pass_b_csr_ex(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                const float *x_moe, uint32_t s_tok,
                                const uint32_t *csr_off, const uint16_t *csr_tok_idx,
                                const float *csr_w, uint32_t step_flags,
                                const float *y_seed, float *y_routed, q4_prof_t *prof);
int  q4_moe_layer_pass_b_csr(q4_engine_ctx_t *ctx, uint32_t layer_id,
                             const float *x_moe, uint32_t s_tok,
                             const uint32_t *csr_off, const uint16_t *csr_tok_idx,
                             const float *csr_w, uint32_t step_flags,
                             float *y_routed, q4_prof_t *prof);

/* Speculative drafters: Dec 7 MTP blk.40 & RadixArk DFlash2 (spec_draft.c) */
int  q4_load_token_embd_f32(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                            uint32_t batch_k, float *emb_out);
int  q4_spec_mtp_step_ref(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                          uint32_t pos, uint32_t step_flags, float *R_out,
                          float *x_head_out, float *logits_out, q4_prof_t *prof);
int  q4_spec_mtp_catchup(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_mtp_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
typedef struct q4_df2_top2_out_s {
    uint32_t tok2[Q4_DF_MAX_DRAFT];
    float    p2[Q4_DF_MAX_DRAFT];
} q4_df2_top2_out_t;

/* EG-B3: On-DSP ancestor-closed K<=8 Astra-Tree output (0 B heap) */
typedef struct {
    uint32_t n_nodes;        /* 1..8 total nodes including root anchor 0 */
    uint32_t token_id[8];    /* [0]=anchor_tok, [1..n_nodes-1]=drafted nodes */
    uint8_t  parent[8];      /* [0]=0xFF, [i]<i for 1..n_nodes-1, 0xFF pad */
    uint8_t  depth[8];       /* [0]=0, [i]=depth[parent[i]]+1, 0 pad */
    float    reach_prob[8];  /* Cumulative reach prob from root ([0]=1.0f) */
    float    edge_prob[8];   /* Conditional edge prob given parent ([0]=1.0f) */
} q4_df2_astra_tree_t;

int  q4_spec_dflash2_context(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_dflash2_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_spec_commit_and_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_dflash2_ingest_ref(q4_engine_ctx_t *ctx, const float *taps_flat,
                                const uint32_t *positions, uint32_t n_toks,
                                uint32_t step_flags);
int  q4_spec_dflash2_block_ref(q4_engine_ctx_t *ctx, const float *blk_embd,
                               uint32_t anchor_pos, uint32_t anchor_tok,
                               uint32_t ndraft, uint32_t step_flags,
                               float *fn_out, uint32_t *draft_toks_out,
                               float *draft_probs_out, float *unary_logits_out);
int  q4_spec_dflash2_block_ref_ex(q4_engine_ctx_t *ctx, const float *blk_embd,
                                  uint32_t anchor_pos, uint32_t anchor_tok,
                                  uint32_t ndraft, uint32_t step_flags,
                                  float *fn_out, uint32_t *draft_toks_out,
                                  float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                  float *unary_logits_out);
int  q4_spec_dflash2_block_ref_ex2(q4_engine_ctx_t *ctx, const float *blk_embd,
                                   uint32_t anchor_pos, uint32_t anchor_tok,
                                   uint32_t ndraft, uint32_t step_flags,
                                   float *fn_out, uint32_t *draft_toks_out,
                                   float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                   q4_df2_astra_tree_t *astra_out,
                                   float *unary_logits_out);
/* Wave 1K/150 D4a: Exact backward Bellman DP over [ndraft][16][16] transition table. */
void q4_df2_bellman_dp_solve(const float *p_trans, uint32_t ndraft, float *v_dp);

/* Wave 2A-3 (EG-B9 + Bitonic Argsort + Zero-Dequant INT8 vrmpy K8 QSA + 4H Lockstep PV) */
#define Q4_QSA_FP16_TAIL_W     128u
#define Q4_QSA_FP16_TAIL_MASK  (Q4_QSA_FP16_TAIL_W - 1u)
void     q4_qsa_fp16_tail_invalidate_all(q4_engine_ctx_t *ctx);
void     q4_qsa_fp16_tail_invalidate_from(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos_from);
void     q4_qsa_fp16_tail_invalidate_all_from(q4_engine_ctx_t *ctx, uint32_t pos_from);
uint32_t q4_qsa_finalize_sel_512_test(float *scores_in, uint32_t *blks_in, uint32_t hsz,
                                      uint32_t n_bid, uint32_t tail, uint32_t width,
                                      uint32_t *sel_buf);
typedef struct {
    const int8_t *qq_8x256;    /* +0:  [8][256] 128B aligned INT8 quantized Q (g=64) */
    const float  *qd_sc_32;    /* +4:  [4][8]   128B aligned dq[g][h]*scale (g=0..3, h=0..7) */
    const int8_t *k_i8;        /* +8:  [256]    INT8 K8 cell (0 FP32 dequant!) */
    const float  *k_sc_4;      /* +12: [4]      FP32 K group scales sk[0..3] */
    const float  *v_256;       /* +16: [256]    128B aligned FP32 V cell */
    float        *ml_buf_256b; /* +20: [0..7]=m, [8..15]=l, [32..47]=ab scratch (128B) */
    float        *acc_8x256;   /* +24: [8][256] 128B aligned accumulators */
} q4_qsa_k8_step_arg_t;
typedef struct {
    const int8_t *qq_8x256;    /* +0:  [8][256] 128B aligned INT8 quantized Q (g=64) */
    const float  *qd_sc_32;    /* +4:  [4][8]   128B aligned dq[g][h]*scale */
    const int8_t *k4_i8[4];    /* +8..+20:  4 ptrs to [256] INT8 K cells */
    const float  *k4_sc_16;    /* +24: [4][4]   FP32 K group scales k_sc[c][g] */
    const float  *v4_256;      /* +28: [4][256] 128B aligned FP32 V cells */
    float        *ml_buf_512b; /* +32: [0..7]=m, [8..15]=l, [32..127]=scratch (128B) */
    float        *acc_8x256;   /* +36: [8][256] 128B aligned accumulators */
    uint32_t      cmask_4bit;  /* +40: bits [0..3] = valid cells (0x1..0xF) */
} q4_qsa_k8_blk4_arg_t;
void     q4_qsa_k8_vrmpy_step_ref(const q4_qsa_k8_step_arg_t *arg);
void     q4_qsa_quant_q8_g64_8h(const float *q_8x256, float scale, int8_t *qq_out, float *qd_sc_32);
/* EG-B5 DFly2: Shared target QSA KV reader + GQA-8:1 (16Q/2KV, D=256) cross-attention into target KV. */
void     q4_qsa_kv_load_head_pub(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                                 uint32_t kh, const float *v_center,
                                 float *k_out, float *v_out, int use_ref);
void     q4_qsa_cross_attn_gqa8(q4_engine_ctx_t *ctx, uint32_t slot,
                                const float *q_heads, uint32_t q_cnt,
                                const float *v_center,
                                const uint32_t *sel_ids, uint32_t n_ctx,
                                const float *k_local, const float *v_local, uint32_t n_local,
                                float scale, int use_ref, float *out_heads);

/* ---- Hand-scheduled Hexagon v81 VLIW assembly kernel prototypes ---- */
#ifdef __hexagon__
/* asm/hvx_dequant_iq.S */
uint32_t q4_hvx_stream_read_v81(const void *ptr, uint32_t n_bytes);
uint32_t q4_hvx_stream_read_nt_v81(const void *ptr, uint32_t n_bytes);
void     q4_hvx_vgather_u32_v81(uint32_t *dst_vtcm, const uint32_t *lut_vtcm,
                                uint32_t lut_mask_bytes, const uint32_t *byte_offsets,
                                uint32_t n_vecs);
int32_t  q4_hvx_dot_i8_i8_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
int32_t  q4_hvx_dot_u8_i8_v81(const uint8_t *a_u8, const int8_t *b_i8, uint32_t n_bytes);
void     q4_hvx_dot_i8_g64_pairs_v81(const int8_t *w, const int8_t *x,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *w_u8, const int8_t *x_i8,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_u8_g32_quads_v81(const uint8_t *w_u8, const int8_t *x_i8,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_i8_g16_octs_v81(const int8_t *w, const int8_t *x,
                                    uint32_t n_vecs, int32_t *out_dots);
float    q4_hvx_dot_f16_f16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
float    q4_hvx_dot_bf16_bf16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
float    q4_hvx_dot_bf16_f32_v81(const uint16_t *w_bf16, const float *x_f32, uint32_t n_elems);
float    q4_hvx_dot_p12_f32_v81(const uint8_t *sm_128b, const uint8_t *ex_128b,
                                const uint8_t *vlut_256b, const float *x_f32_128b,
                                uint32_t n_elems);
void     q4_hvx_p12_to_bf16_v81(uint16_t *dst_bf16_128b, const uint8_t *sm_128b,
                                const uint8_t *ex_128b, const uint8_t *vlut_256b,
                                uint32_t n_elems);
float    q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
void     q4_hvx_unpack_q4_0_i8_v81(int8_t *dst_i8, const uint8_t *src_qs, uint32_t n_bytes_in);
void     q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b, uint32_t n_blks);
void     q4_hvx_unpack_q4_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b, uint32_t n_blks);
void     q4_hvx_unpack_q5_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
                                   const uint8_t *qh_128b, uint32_t n_blks);
void     q4_hvx_unpack_q6_k_i8_v81(int8_t *dst_i8, const uint8_t *ql_128b,
                                   const uint8_t *qh_128b, uint32_t n_blks);
void     q4_hvx_unpack_iq4_xs_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
                                     const int8_t *lut_128b, uint32_t n_blks);
void     q4_hvx_unpack_iq3_s_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_vtcm,
                                    const uint8_t *qs_128b, uint32_t qs_byte_off,
                                    uint32_t qh_lo_u32, uint32_t qh_hi_u32);
void     q4_hvx_vgather_u64_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_lo_vtcm,
                                   const uint32_t *lut_hi_vtcm, uint32_t lut_mask,
                                   const uint32_t *off_32_u32, uint32_t *tmp_256_vtcm);
void     q4_hvx_apply_signs_256_v81(int8_t *dst_256i8, const uint8_t *signs_128b,
                                    uint32_t signs_byte_off);
int32_t  q4_hvx_xnor_popcnt_w1_v81(const uint8_t *w_bits, const uint8_t *x_bits, uint32_t n_bytes);
void     q4_hvx_xnor_popcnt_w1_k2048_b8_v81(const uint8_t *w1_rows_128b,
                                            const uint8_t *x_bits_8x256_128b,
                                            uint32_t n_vocab,
                                            int16_t *corr_out_nx8);
void     q4_hvx_unpack_tile32_w4_u8_v81(uint8_t *dst_256u8, const uint8_t *src_128b);
void     q4_hvx_unpack_tile32_w2_u8_v81(uint8_t *dst_512u8, const uint8_t *src_128b);
void     q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_128b,
                                        const uint8_t *src_hi_128b, uint32_t odd_row);
void     q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_256b,
                                        const uint8_t *src_hi_128b);
void     q4_hvx_dot_t32_w4_g64_v81(const uint8_t *qr_128b, const int8_t *xq_128b,
                                   uint32_t n_chunks256, int32_t *out_dots);
void     q4_hvx_dot_t32_w6_g64_v81(const uint8_t *l4_128b, const uint8_t *h2_128b,
                                   const int8_t *xq_128b, uint32_t n_chunks512,
                                   int32_t *out_dots);
float    q4_hvx_scale_dot_g64_32_v81(const int32_t *dots_128b, const int32_t *xsum_128b,
                                     const uint16_t *sr_128b, const float *xd_128b,
                                     int32_t bias_c, uint32_t n_vec32_and_hi);
void     q4_hvx_dot_t32_q8_2048_4rows_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_q8_k256_4rows_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, int32_t *out_32i32_128b);
void     q4_hvx_gemv_t32_q8_k256_32rows_v81(const int8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_256_128b,
                                            const float *xd_4,
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(const int8_t *tile_q0_128b,
                                               const uint16_t *tile_sr0_128b,
                                               const int8_t *xq_2x256_128b,
                                               const float *xd_2x4,
                                               float inv_sh,
                                               float *out_2x32,
                                               uint32_t out_stride_bytes);
void     q4_hvx_gemv_t32_q8_k256_32rows_k4_v81(const int8_t *tile_q0_128b,
                                               const uint16_t *tile_sr0_128b,
                                               const int8_t *xq_4x256_128b,
                                               const float *xd_4x4,
                                               float inv_sh,
                                               float *out_4x32,
                                               uint32_t out_stride_bytes);
void     q4_hvx_unpack_scatter_w6_s8_32x512_v81(int8_t *w_blk_8x2048_128b,
                                                const uint8_t *src_lo_base,
                                                const uint8_t *src_hi_base,
                                                uint32_t k_cols);
void     q4_hvx_unpack_scatter_w2_s8_32x512_v81(int8_t *w_blk_8x2048_128b,
                                                const uint8_t *src_base,
                                                uint32_t k_cols);
void     q4_hvx_unpack_scatter_w4_s8_32x256_v81(int8_t *w_blk_4x2048_128b,
                                                const uint8_t *src_base,
                                                uint32_t k_cols);
float    q4_hvx_dot_f16_f32_v81(const uint16_t *wh_128b, const float *xf_128b,
                                uint32_t k_mult64);
void     q4_hvx_dot4_f16_f32_v81(const uint16_t *w4_rows, const float *xf,
                                 uint32_t k_mult64, float *out4);
void     q4_hvx_dot_t32_w4_2048_4rows_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_w4_k256_4rows_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, int32_t *out_32i32_128b);
void     q4_hvx_dot_t32_w6_2048_4rows_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_w2_2048_4rows_v81(const uint8_t *qr0_128b, const int8_t *xq_128b,
                                          uint32_t n_blocks_2048, int32_t *out_4x_ng);
/* Wave 4C (W4C-L1): Fused Tile32 W2_G64 (K=2048) dot + scale + reduce (up to 32 rows/call, 0 dots4 L1D)! */
void     q4_hvx_dot_scale_t32_w2_2048_tile_v81(const uint8_t *tile_18432b, const int8_t *xq_2048,
                                               const int32_t *xsum_32, const float *xd_32,
                                               float *out_f32, uint32_t n_quads);
void     q4_hvx_dot_t32_w2_2048_2rows_k2_v81(const uint8_t *qr0_128b, const int8_t *xq0_128b,
                                             uint32_t xq_stride_b, uint32_t n_blocks_2048,
                                             int32_t *out_base);
void     q4_hvx_dot_t32_w2_2048_2rows_k4_v81(const uint8_t *qr0_128b, const int8_t *xq0_128b,
                                             uint32_t xq_stride_b, uint32_t n_blocks_2048,
                                             int32_t *out_base);
void     q4_hvx_dot_t32_w3_2048_4rows_v81(const uint8_t *lo0_128b, const uint8_t *hi_pair0_128b,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng);
/* C1: Lockstep K=2 & K=4 2-row TILE32 Q8/W4/W6 kernels (write token-major 4-row dots4). */
void     q4_hvx_dot_t32_q8_2048_2rows_k2_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_q8_2048_2rows_k4_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w4_2048_2rows_k2_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w4_2048_2rows_k4_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w4_2048_2rows_k8_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w6_2048_2rows_k2_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w6_2048_2rows_k4_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_scale_dot_g64_k2048_4rows_v81(const int32_t *dots_4x32_128b,
                                              const int32_t *xsum_32_128b,
                                              const uint16_t *sr0_256b_128b,
                                              const float *xd_32_128b,
                                              int32_t bias_c, float *out4);
void     q4_hvx_unpack_tile32_w4_f16_magic_v81(uint16_t *dst_256f16, const uint8_t *src_128b);
void     q4_hvx_unpack_iq4nl_i8_v81(int8_t *dst_256i8, const uint8_t *src_128b,
                                    const int8_t *lut_128b);
int32_t  q4_hvx_dot_i8_i8_nop_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);

/* asm/hvx_dequant_iq.S — Arm 7 Harmony v3 FNT-i8 TRELLIS32 */
void     q4_hvx_gemv_trellis32_fnti8_v81(const uint8_t *tile_ptr, uint32_t k,
                                         const uint32_t *x_pack_128,
                                         float dx_inv_sh, float *out_32f_acc,
                                         const uint16_t *bmask_64_128b);
void     q4_hvx_unpack_trellis32_fnti8_half_s8_v81(const uint8_t *half_ptr, uint32_t k,
                                                   int8_t *out_step_8k_128b,
                                                   const uint16_t *bmask_64_128b);
void     q4_hvx_dot_fnt_unpacked_tile_v81(const int8_t *unp_h0_8k_128b,
                                          const int8_t *unp_h1_8k_128b,
                                          const uint8_t *sc_ptr_64b,
                                          const uint32_t *x_pack_128,
                                          float dx_inv_sh,
                                          float *out_32f_acc);
void     q4_hvx_dot_fnt_unpacked_tile_m4_v81(const int8_t *unp_h0_8k_128b,
                                             const int8_t *unp_h1_8k_128b,
                                             const uint8_t *sc_ptr_64b,
                                             const uint32_t *const xp4[4],
                                             const float dx4[4],
                                             float *const y4[4]);
void     q4_hvx_gemv_t32_q8_k512_32rows_v81(const int8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const float *xd_8,
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w4_k256_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_256_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *y_out_32);
void     q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(const uint8_t *tile_q0_128b,
                                               const uint16_t *tile_sr0_128b,
                                               const int8_t *xq_2x256_128b,
                                               const void *const xds_2ptrs[2],
                                               float inv_sh,
                                               float *y_out_0,
                                               uint32_t out_stride_bytes);
void     q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(const uint8_t *tile_q0_128b,
                                               const uint16_t *tile_sr0_128b,
                                               const int8_t *xq_4x256_128b,
                                               const void *const xds_2ptrs[2],
                                               float inv_sh,
                                               float *y_out_0,
                                               uint32_t out_stride_bytes);
void     q4_hvx_gemv_t32_w4_k512_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *y_out_32);
void     q4_hvx_gemv_t32_w2_k512_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w3_k512_32rows_v81(const uint8_t *tile_lo0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const hi_xd_xs_3ptrs[3],
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w6_k512_32rows_v81(const uint8_t *tile_l4_0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const h2_xd_xs_3ptrs[3],
                                            float inv_sh,
                                            float *out_32f);
extern const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128)));

/* asm/hmx_gemm_v81.S */
void     q4_hmx_gemm_32x32_hf_v81(const void *act_vtcm, uint32_t act_ctrl,
                                  const void *wgt_vtcm, uint32_t wgt_ctrl,
                                  void *out_vtcm, uint32_t out_ctrl,
                                  const void *bias_vtcm);
void     q4_hmx_gemm_32xK_hf_v81(const void *act_vtcm, const void *wgt_vtcm,
                                 void *out_vtcm, const void *bias_vtcm,
                                 uint32_t k_dim);
void     q4_hmx_gemm_32xK_hf_nop_v81(const void *act_vtcm, const void *wgt_vtcm,
                                     void *out_vtcm, const void *bias_vtcm,
                                     uint32_t k_dim);
void     q4_hmx_gemm_grid_hf_v81(const void *row_tiles, const void *col_tiles,
                                 void *out_tiles, const void *scales_1,
                                 uint32_t dims_pack, uint32_t out_pack);
void     q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm, uint32_t k_dim);
void     q4_hmx_pack_col_Kx64_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                     uint32_t k_dim, uint32_t src_stride_elems);
void     q4_hmx_unpack_out_32x64_hf_v81(const void *src_vtcm_2crotons, uint16_t *dst_rowmajor,
                                        uint32_t dst_stride_elems);
void     q4_hmx_gemm_32xK_w8a16_v81(const void *act_vtcm, const void *wgt_vtcm,
                                    void *out_vtcm, const void *bias_256b, uint32_t k_dim);
void     q4_hmx_gemm_32x32_u8s8_deep_v81(const void *act_2k, const void *wgt_2k,
                                         void *out_2k, const void *bias_256b);
void     q4_hmx_gemm_32x64_g64_dual_v81(const void *act_ng4k, const void *wgt_ng4k,
                                        void *out_ng4k, const void *bias_ng512,
                                        uint32_t n_groups);
void     q4_hmx_gemm_32x64_g64_dual_nop_v81(const void *act_ng4k, const void *wgt_ng4k,
                                            void *out_ng4k, const void *bias_ng512,
                                            uint32_t n_groups);
void     q4_hvx_u8_to_sym_s8_v81(int8_t *dst_128b, const uint8_t *src_128b,
                                 int32_t bias_c, uint32_t n_vecs);
void     q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                      int32_t *sum_32_128b, uint32_t *l1_32_128b);
void     q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
                                              uint32_t row_stride_bytes_128b,
                                              void *dst_2k_128b,
                                              int32_t *sum_32_128b,
                                              uint32_t *l1_32_128b);
void     q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
                                         const float *sc_w_g0_64,
                                         const float *sx_a_ng,
                                         const float *sx_b_ng,
                                         uint32_t ng_and_acc_flag,
                                         float *y_a_64,
                                         float *y_b_64_or_null);
void     q4_hmx_epilogue_rowpair_bias_f32_v81(const uint16_t *out_rp_left,
                                              const float *sc_w_64,
                                              const float *sx_a_ptr,
                                              const float *sx_b_ptr,
                                              const float *bias_64_or_null,
                                              float *y_a_64,
                                              float *y_b_64_or_null);
void     q4_hmx_fill_i8_bias_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                 const uint32_t *l1_w, float *sc_eff_32,
                                 const uint32_t *h32_or_null, uint32_t inv_sh_bits);
void     q4_hvx_sr_transpose_32x4_u16_to_u32_v81(uint32_t *dst_4x32_128b,
                                                 const uint8_t *src_256b_128b);
void     q4_hvx_sr_transpose_32x8_u16_to_u32_v81(uint32_t *dst_8x32_128b,
                                                 const uint8_t *src_512b_128b);
void     q4_hvx_sr_transpose_32x32_u16_to_u32_v81(uint32_t *dst_32x32_128b,
                                                  const uint8_t *src_32x64b,
                                                  uint32_t row_stride_bytes);
void     q4_hmx_quant_act_i8_row_v81(const float *src_f32, uint32_t ng,
                                     uint16_t *dst_u16, float *sx_out);
void     q4_hmx_gemm_32xK_dual_w8a16_v81(const void *act_vtcm, const void *wgt_vtcm,
                                         void *out_vtcm, const void *bias_512b,
                                         uint32_t n_chunks, uint32_t k_chunk);
void     q4_hmx_gemm_32xK_dual_w8a16_nop_v81(const void *act_vtcm, const void *wgt_vtcm,
                                             void *out_vtcm, const void *bias_512b,
                                             uint32_t n_chunks, uint32_t k_chunk);
void     q4_hmx_quant_act_i8_chunk_v81(const float *src_f32, uint32_t k_chunk,
                                       uint32_t n_chunks, uint16_t *dst_u16, float *sx_out);
void     q4_hmx_pack_wgt_32x64_s8_acc_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                          int32_t *sum_32_inout, uint32_t *l1_32_inout);
void     q4_hmx_pack_fnt_512_s8_v81(const int8_t *h0_8k, const int8_t *h1_8k,
                                    void *dst_16k_crot, int32_t *sum_32, uint32_t *l1_32);
void     q4_hmx_fill_i8_bias_f32sc_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                       const uint32_t *l1_w, float *sc_eff_32,
                                       const float *sc_f32_32);
void     q4_hvx_q8_0_rescale_128_v81(const int8_t *src_128, const int16_t *r_q15_4,
                                     int8_t *dst_128);
void     q4_hvx_q8_0_prep_rowpair_v81(const uint8_t *rp_e, const uint8_t *rp_o,
                                      uint32_t nb_val_and_n64,
                                      int8_t *w_s8_pair, float *sc_pair_out,
                                      void *tmp_512b_128b);
void     q4_hvx_copy_vecs_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
int      q4_hmx_i8_selftest_vtcm(q4_vtcm_arena_t *vtcm, float *max_err_out, uint32_t *fmask_out);
int      q4_hmx_i8_selftest_sess(q4_dsp_session_t *sess, q4_vtcm_arena_t *vtcm,
                                 float *max_err_out, uint32_t *fmask_out);

/* asm/hvx_elem_v81.S */
float    q4_hvx_sum_sq_f32_v81(const float *x, uint32_t n_elems);
void     q4_hvx_rmsnorm_scale_f32_v81(float *out, const float *x, const float *w,
                                      float inv_rms, uint32_t n_elems);
void     q4_hvx_rmsnorm_scale_p1_f32_v81(float *out, const float *x, const float *w,
                                         float inv_rms, uint32_t n_elems);
void     q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
void     q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
void     q4_hvx_scale_copy_nt_f32_v81(float *dst_128b, const float *src_128b, float scale, uint32_t n_elems);
void     q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
void     q4_hvx_vec_scale_axpy_f32_v81(float *acc, const float *v, float alpha, float beta,
                                       uint32_t n_elems);
void     q4_hvx_dequant_i8_g64_256_v81(const int8_t *ks_256, const float *sk_4,
                                       float *out_256_128b);
void     q4_hvx_dequant_v4_g64_256_v81(const uint8_t *vs_128, const float *sv_half_4,
                                       const float *vc_256_or_null, float *v_out_256_128b);
void     q4_hvx_fwht64_f32_v81(float *x, uint32_t n_blocks);
void     q4_hvx_fwht64_sign_f32_v81(float *dst_128b, const float *src_f32,
                                    const uint32_t *sign_masks_64_or_null,
                                    uint32_t n_blocks64);
void     q4_hvx_hc_mix4_f32_v81(float *out, const float *hn, const float *u,
                                uint32_t stride_bytes, uint32_t n_elems);
void     q4_hvx_hc_mix4_tile32_batch_f32_v81(float *dst_t0, const float *hn_t0,
                                             const float *u_t0, uint32_t n_tok);
void     q4_hvx_sigmoid_f32_v81(float *out, const float *x, uint32_t n_elems);
void     q4_hvx_sigmoid_mul_f32_v81(float *out, const float *x, const float *gate,
                                    uint32_t n_elems);
void     q4_hvx_silu_f32_v81(float *out, const float *x, uint32_t n_elems);
void     q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems);
void     q4_hvx_gdn_kv_f32_v81(const float *S_128x128, const float *k_128, float *kv_128);
void     q4_hvx_gdn_state_step_f32_v81(float *S_128x128, const float *q_128,
                                       const float *k_128, const float *delta_128,
                                       float g, float *o_out_128);
void     q4_hvx_gdn_state_step_dual_f32_v81(float *S_128x128, const float *q_128,
                                            const float *k_128, const float *delta_128,
                                            float g, float *o_out_128,
                                            const float *k_next_128, float *kv_next_128);
float    q4_hvx_quant_f32_to_f16_scaled_v81(const float *src_f32, uint16_t *dst_f16,
                                            uint32_t n_elems);
void     q4_hvx_copy_64k_v81(void *dst_128b, const void *src_128b);
void     q4_hvx_gdn_gemm_8x64_f32_v81(const float *S_col_128b, const float *X_8x128_128b,
                                      float *Y_8x64_128b, uint32_t y_stride_bytes);
void     q4_hvx_gdn_gemm_8x64_tri64_f32_v81(const float *B_col_128b, const float *A_8x64_128b,
                                            float *C_8x64_128b, uint32_t c_stride_bytes,
                                            uint32_t k_len_and_acc);
void     q4_hvx_f32_to_f16_perrow_128_v81(const float *src_128b, uint16_t *dst_f16_128b,
                                          float *sc_row_out, uint32_t n_rows);
void     q4_hvx_f32_to_f16_percol_128_v81(const float *src_128b, uint16_t *dst_f16_128b,
                                          float *sc_col_128b, uint32_t n_rows);
typedef struct {
    float          *dst;
    const float    *src;
    const uint16_t *hmx_f16;
    const float    *row_sc;
    const float    *col_sc;
    uint32_t        dst_stride_bytes;
    uint32_t        n_rows;
    uint32_t        mode;
    float           decay_f32;
    float           const_row_sc_f32;
} q4_gdn_f16_epi_args_t;
void     q4_hvx_gdn_f16_epi_128_v81(const q4_gdn_f16_epi_args_t *args);
void     q4_hvx_pack_kt_32x64_crot_v81(const uint16_t *src_32x64, uint32_t src_stride_bytes,
                                       void *dst_crot0_2k, void *dst_crot1_2k,
                                       void *tmp_2k_128b);
void     q4_hvx_gdn_rank8_update_f32_v81(float *S_col_128b, const float *K_8x128_128b,
                                         const float *V_8x64_128b, float decay);
void     q4_hvx_rmsnorm_f32_v81(float *out, const float *x, const float *w,
                                uint32_t d, float inv_d, float eps);
void     q4_hvx_rmsnorm_p1_f32_v81(float *out, const float *x, const float *w,
                                   uint32_t d, float inv_d, float eps);
void     q4_hvx_l2_norm_f32_v81(float *out, const float *x, uint32_t d,
                                float inv_d, float eps);
void     q4_hvx_quant_q8_g64_v81(const float *x, uint32_t k_mult128,
                                 int8_t *q_out, float *d_out, int32_t *sum_out);
void     q4_hvx_quant_q8_g512_pack_v81(const float *x, uint32_t k_mult512,
                                       uint32_t *x_pack_out, float *d_out);
void     q4_hvx_hc_write4_f32_v81(float *R_4xD, const float *bo_D,
                                  float g0, float g1, float g2, float g3,
                                  uint32_t d_elems);
void     q4_hvx_hc_write4_strided_f32_v81(float *R_4xS, const float *bo_D,
                                          float g0, float g1, float g2, float g3,
                                          uint32_t d_elems, uint32_t stream_stride_bytes);
void     q4_hvx_hc_write4_add2_f32_v81(float *R_4xD, const float *bo_a_D,
                                       const float *bo_b_D,
                                       float g0, float g1, float g2, float g3,
                                       uint32_t d_elems);
void     q4_hvx_hc_write4_add2_strided_f32_v81(float *R_4xS, const float *bo_a_D,
                                               const float *bo_b_D,
                                               float g0, float g1, float g2, float g3,
                                               uint32_t d_elems,
                                               uint32_t stream_stride_bytes);
void     q4_hvx_qsa_gqa8_online_step_f32_v81(const float *q_8x256_128b,
                                             const float *k_256_128b,
                                             const float *v_256_128b,
                                             float scale,
                                             float *ml_buf_256b,
                                             float *acc_8x256_128b);
void     q4_hvx_qsa_gqa8_blk4_step_f32_v81(const float *q_8x256_128b,
                                           const float *k_4x256_128b,
                                           const float *v_4x256_128b,
                                           float scale,
                                           uint32_t cmask_4bit,
                                           float *ml_buf_512b,
                                           float *acc_8x256_128b);
void     q4_hvx_qsa_idx_score_4h_f32_v81(const float *qi_4x128, const float *kb_blocks,
                                         uint32_t n_blocks, float *scores_out);
void     q4_hvx_qsa_idx_score_4h_bf16_v81(const float *qi_4x128, const uint16_t *kb_bf16_blocks,
                                          uint32_t n_blocks, float *scores_out);
void     q4_hvx_qsa_idx_score_4h_q4_bf16_v81(const float *qi_4x4x128,
                                             const uint16_t *kb_bf16_blocks,
                                             uint32_t n_blocks, float *scores_4x_out,
                                             uint32_t score_stride_floats);
void     q4_hvx_qsa_gated_out_f32_v81(float *dst, const float *acc, const float *gate,
                                      float inv_l, uint32_t n_mult32);
void     q4_hvx_qsa_gated_out_f16g_v81(float *dst, const float *acc, const uint16_t *gate_f16,
                                       float inv_l, uint32_t n_mult64);
void     q4_hvx_softmax_f32_v81(const float *logits, float *probs_out, uint32_t n_mult32);
void     q4_hvx_kv_amax8_f32_v81(const float *x512, const float *vc_or_null,
                                 float *out_vc_or_null, float *amax8);
void     q4_hvx_kv_quant_k8_512_v81(const float *x512, const float *sk8, int8_t *kd512);
void     q4_hvx_kv_quant_v4_512_v81(const float *v512, const float *vc_or_null,
                                    const float *sv8, uint8_t *vd256);
void     q4_hvx_f32_to_bf16_512_v81(const float *src512, uint16_t *dst512);
void     q4_hvx_bf16_to_f32_256_v81(const uint16_t *src256, float *dst256);
void     q4_hvx_ple_conv4_silu_res_f32_v81(float *rt, const float *gt, const float *kw_4xN,
                                           const float *const taps[4], float *conv_out_or_null,
                                           uint32_t n_mult32);
uint32_t q4_hvx_argmax_f32_v81(const float *row, uint32_t n_mult32);
uint32_t q4_hvx_find_ge_f32_v81(const float *row, uint32_t n_mult32, float tau);
void     q4_hvx_rope_neox64_f32_v81(float *heads, uint32_t n_heads,
                                    uint32_t head_stride_bytes,
                                    const float *cos32_128b, const float *sin32_128b);
void     q4_hvx_rope_neox128_f32_v81(float *heads, uint32_t n_heads,
                                     uint32_t head_stride_bytes,
                                     const float *cos64_128b, const float *sin64_128b);
void     q4_hvx_sincos_f32_v81(const float *ang_128b, float *cos_128b,
                               float *sin_128b, uint32_t n_elems);
void     q4_hvx_gqa8_step_d128_f16kv_v81(const float *q_8x128,
                                         const uint16_t *k_f16_128, const uint16_t *v_f16_128,
                                         float scale, float *acc_8x128,
                                         float *m_max_32, float *l_sum_32);
void     q4_hvx_gqa8_step_d128_f32_v81(const float *q_8x128,
                                       const float *k_f32_128, const float *v_f32_128,
                                       float scale, float *acc_8x128,
                                       float *m_max_32, float *l_sum_32);
void     q4_hvx_conv1d4_silu_f32_v81(float *out,
                                     const float *t0, const float *t1,
                                     const float *t2, const float *t3,
                                     const float *cw_interleaved, uint32_t n_ch);
void     q4_hvx_conv1d4_silu_l2norm_f32_v81(float *out_128b,
                                            const float *const taps[4],
                                            const float *cw_128b,
                                            uint32_t n_heads_128,
                                            float eps);
void     q4_hvx_df_conv2_f32_v81(float *ob, const float *const ptrs[5],
                                 const float *d0, const float *d1);
void     q4_hvx_layernorm_f32_v81(float *out, const float *x, const float *w,
                                  const float *b, uint32_t d_mult32, float eps);
void     q4_hvx_layernorm_f32_4row_v81(float *out_4xD, const float *x_4xD,
                                       const float *w, const float *b,
                                       uint32_t d_mult32, float eps);
void     q4_hvx_gelu_tanh_f32_v81(float *x_inout, uint32_t n_mult32);
void     q4_hvx_vit_qk_8q_32k_hd72_v81(const float *qt_72x8_ddr, const float *kt_72x32_vtcm,
                                       float scale, float *scores_8x32_128b);
void     q4_hvx_vit_pv_4q_32k_hd72_v81(const float *pt_32x4_ddr, const float *v_32x96_vtcm,
                                       float *o_4x96_vtcm, const float *rescale_4_ddr);
void     q4_hvx_vit_exp_sub_max_32_v81(const float *scores_32_128b, float m_new,
                                       float *p_32_out_128b);
void     q4_hvx_vit_softmax_8q_32k_v81(const float *scores_8x32_128b,
                                       uint32_t qv_and_kv,
                                       float *m_arr_8,
                                       float *l_arr_8,
                                       float *rescale_8_128b,
                                       float *pt_2x32x4_128b);
void     q4_hvx_vit_rope_hd72_v81(float *q_base, float *k_base, uint32_t n_heads,
                                  const float *cos_36, const float *sin_36);
void     q4_hvx_rmsnorm_neox_rope_256_f32_v81(float *dst_256, const float *src_256,
                                              const float *w_256, const float *cos32_128b,
                                              const float *sin32_128b, float eps);
void     q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(float *dst_256, const float *src_256,
                                                 const float *w_256, const float *cos32_128b,
                                                 const float *sin32_128b, float eps);
/* Wave-9 Pillar 2: Fused scaled-FP16 Q8_G64/W4_G64 HMX + anti-aliased hn_t32 + 8T pack! */
float    q4_hvx_t32_q8_g64_to_f16_scaled_v81(const int8_t *q_row_128b, const uint16_t *sr_row_ddr,
                                             uint16_t *dst_f16_128b, uint32_t k_tile_mult128);
float    q4_hvx_t32_w4_g64_to_f16_scaled_v81(const uint8_t *q_row_128b, const uint16_t *sr_row_ddr,
                                             uint16_t *dst_f16_128b, uint32_t k_tile_mult256);
void     q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(const int32_t *dots_4xng_128b,
                                                 const int32_t *xsum_ng_128b,
                                                 const uint16_t *sr0_4xng_128b,
                                                 const float *xd_ng_128b,
                                                 uint32_t bias_and_nb2k, float *out4);
void     q4_hvx_hc_mix4_contig32_batch_f32_v81(float *dst_t0, const float *hn_contig_t0,
                                               const float *u_t0, uint32_t n_tok);
void     q4_hvx_hc_mix4_contig32_batch_f16hn_v81(float *dst_t0, const uint16_t *hn_f16_t0,
                                                 const float *u_t0, uint32_t n_tok);
void     q4_hvx_hc_mix4_strided_batch_f32_v81(float *dst_t0, const float *hn_t0,
                                              const float *u_t0, uint32_t n_tok,
                                              uint32_t hn_tok_stride_bytes);
void     q4_hvx_memcpy_128b_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
void     q4_hvx_memcpy_128b_nt_dst_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
void     q4_hvx_memcpy_128b_nt_src_v81(void *dst_128b, const void *src_128b, uint32_t n_vecs);
void     q4_hmx_pack_row_32xK_hf_pairs_v81(const uint16_t *src_rp0, void *dst_rp0,
                                           uint32_t k_dim, uint32_t n_row_pairs);
/* Arm 23b (#468): Pure-HVX zero-scalar-VTCM scaled FP16 packers & epilogue for BF16/P12 HMX. */
float    q4_hvx_f32_row_to_f16_scaled_v81(const float *src_128b, uint16_t *dst_f16_128b,
                                          uint32_t n_elems_mult64);
float    q4_hvx_bf16_row_to_f16_scaled_v81(const uint16_t *src_bf16_128b, uint16_t *dst_f16_128b,
                                           uint32_t n_elems_mult64);
void     q4_hvx_f16_unscale_64_v81(float *dst_f32, const uint16_t *src_f16_128b,
                                   const float *col_sc_128b, float row_sc, uint32_t acc_flag);
/* Wave-11B (BS-S2): 64-Row Hybrid U8xS8 + FP16 HMX QSA FlashAttention kernels. */
void     q4_hvx_f32_to_f16_64_v81(const float *src_64_128b, uint16_t *dst_64_128b);
void     q4_hvx_f32_to_f16_scale_256_v81(const float *src_256_128b, uint16_t *dst_256_128b,
                                         float inv_scale);
void     q4_hvx_f16_to_f32_scale_acc_256_v81(float *o_acc_256_128b,
                                             const uint16_t *o_f16_256_128b,
                                             float row_scale);
float    q4_hvx_amax_f32_v81(const float *src_128b, uint32_t n_mult32);
float    q4_hvx_max64_f32_v81(const float *src_64_128b);
float    q4_hvx_sum64_f32_v81(const float *src_64_128b);
float    q4_hvx_exp_sub_max_64_to_f16_sum_v81(const float *scores_64, float m_max,
                                              uint16_t *out_f16_64);
void     q4_hmx_quant_act_u8_row_v81(const float *src_f32, uint32_t ng,
                                     uint8_t *dst_u8, float *sx_out);
void     q4_hmx_pack_act_64xK_u8_v81(const uint8_t *src_64xK_128b, void *dst_vtcm_2k,
                                     uint32_t k_dim_mult128);
void     q4_hmx_fill_i8_bias_hilo_v81(uint32_t *dst_512b, const int32_t *sum_w_32,
                                      const uint32_t *l1_w_32, float *sc_eff_32_or_null,
                                      const uint32_t *h32_or_null, uint32_t inv_sh_bits);
void     q4_hmx_gemm_64x64_g64_u8s8_dual_v81(const void *act_ng4k, const void *wgt_ng4k,
                                             void *out_ng8k, const void *bias_ng1k,
                                             uint32_t n_groups);
void     q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81(const void *act_ng4k, const void *wgt_ng4k,
                                                 void *out_ng8k, const void *bias_ng1k,
                                                 uint32_t n_groups);
void     q4_hmx_epi_u8s8_quad_half_f32_v81(const uint8_t *out_hi_g0_q, const float *sc_w_g0_32,
                                           const float *const sx_4ptrs[4],
                                           float *const y_4ptrs[4], uint32_t ng_and_acc);
/* Wave 3B (Q3): Direct-VTCM QSA FlashAttention kernels (D=256 oacc + G=64 fused sm4_packp). */
typedef struct {
    const void     *s_out;      /* +0:  VTCM s_out + ti * 32768 (4 groups x 8 KiB) */
    void           *p_crot;     /* +4:  VTCM p_crot + ti * 8192 (4 or 8 KiB) */
    const float    *sc_w0;      /* +8:  &sc_w_eff[kh][0][0] (4 groups x 64 f32) */
    const float    *sx_q;       /* +12: &sx_q[gr0 * 4] (64 rows x 4 f32) */
    float          *m_state;    /* +16: &m_state[gr0] */
    float          *l_state;    /* +20: &l_state[gr0] */
    float          *alpha;      /* +24: &alpha[gr0] */
    float          *beta;       /* +28: &beta[gr0] */
    const uint64_t *q_mask64;   /* +32: [8] 64-bit valid col mask per query token */
    uint32_t        n_quads;    /* +36: total quads (8 if n_rows<=32, else 16) */
    uint32_t        qv;         /* +40: valid rows (8, 16, ..., 64) */
} q4_qsa_sm4_arg_t;
void     q4_hvx_qsa_oacc_slice_v81(const void *o_out_half, float *o_dst_base,
                                   const float *alpha_rows, const float *beta_rows,
                                   uint32_t n_pairs, float sc_v);
void     q4_hvx_qsa_sm4_packp_v81(const q4_qsa_sm4_arg_t *arg);
void     q4_hvx_qsa_sm4_packp_k256_v81(const q4_qsa_sm4_arg_t *arg);
/* Wave-12 (Arm 30a, Harmony V5-A): Native FITQ-t4 (Q3, 4.0 bpw) Dense + W8A16 Deep-HMX kernels. */
void     q4_hvx_fitq_t4_unpack_crot_sym_v81(const uint32_t *tiles, uint8_t *wgt_crot,
                                            uint32_t n_kt_packed, int32_t *sum_w_512,
                                            uint32_t *l2_w_512);
/* Wave-13 (Arm 31a, Harmony V5-B): Zero-Transpose FITQ SyAv (t2, t2p5, t3) W8A16 Croton Unpack. */
void     q4_hvx_fitq_t2_unpack_crot_s8_v81(const uint32_t *tiles, uint8_t *wgt_crot,
                                           uint32_t n_kt_packed, int32_t *sum_w_512,
                                           uint32_t *l2_w_512);
void     q4_hvx_fitq_t2p5_unpack_crot_s8_v81(const uint32_t *tiles, uint8_t *wgt_crot,
                                             uint32_t n_kt_packed, int32_t *sum_w_512,
                                             uint32_t *l2_w_512);
void     q4_hvx_fitq_t3_unpack_crot_s8_v81(const uint32_t *tiles, uint8_t *wgt_crot,
                                           uint32_t n_kt_packed, int32_t *sum_w_512,
                                           uint32_t *l2_w_512);
void     q4_hmx_quant_act_u16_full_v81(const float *src_f32, uint32_t k_mult128,
                                       uint16_t *dst_u16, float *sx_out,
                                       int32_t *sum_a16_out, float *l2_a_f32_out);
void     q4_hmx_build_fitq_bias_w8a16_v81(uint32_t *bias_256b, const int32_t *sum_w_32,
                                          const uint32_t *l2_w_32, const uint32_t *srow_h32,
                                          float *sc_dc_64, const float *params_2);
void     q4_hmx_epi_fitq_w8a16_tile_v81(const uint16_t *out_u16_2k, const float *sc_eff_32,
                                        const float *dc_eff_32, const q4_fitq_epi_args_t *args);
void     q4_hmx_epi_fitq_w8a16_rowpair_v81(const uint16_t *out_rp_tr0, const float *sc_dc_band,
                                           const float *sx_pair, const float *dc_pair,
                                           float *dst_swz_2);
/* Wave-v2.0 (C2/M2 + BS-S3): Full-K chained 64x64 W8A8 (U8xS8, 54.8 TOPS!) FITQ Deep-HMX. */
void     q4_hmx_gemm_64x64_k_u8s8_dual_v81(const void *act_64xK_u8_vtcm,
                                           const void *wgt_Kx64_s8_vtcm,
                                           void *out_8k_vtcm,
                                           const void *bias_1k_vtcm,
                                           uint32_t k_dim);
void     q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(const void *act_64xK_u8_vtcm,
                                               const void *wgt_Kx64_s8_vtcm,
                                               void *out_8k_vtcm,
                                               const void *bias_1k_vtcm,
                                               uint32_t k_dim);
void     q4_hmx_fill_i8_bias_hilo_f32sc_v81(uint32_t *dst_512b, const int32_t *sum_w_32,
                                            const uint32_t *l1_w_32, float *sc_eff_32,
                                            const float *sc_f32_32);
void     q4_hvx_sr_blk_ratios_q15_v81(const uint32_t *sr_h32_ng, uint32_t ng_acc_even,
                                      uint32_t scale_mul_bits, float *sc_f32_32,
                                      int16_t *r_q15_ng_x32, float *tmp_f32_ng_x32);
void     q4_hvx_t32_rescale_s8_32x64_v81(int8_t *w_32x64_inout, const int16_t *r_q15_32,
                                         uint32_t shift_left);
void     q4_hvx_t32_q8_rescale_32x128_strided_v81(const int8_t *src_r0, uint32_t stride_bytes,
                                                  const int16_t *r_q15_g0, const int16_t *r_q15_g1,
                                                  int8_t *dst_g0_2k, int8_t *dst_g1_2k);
void     q4_hmx_quant_act_u8_full_v81(const float *src_f32, uint32_t k_mult128,
                                      uint8_t *dst_u8, float *sx_out,
                                      int32_t *sum_a8_out, float *l2_a_f32_out);
void     q4_hmx_pack_act_quad_u8_v81(const uint8_t *src_4xK, void *dst_q,
                                     uint32_t k_dim_mult128);
void     q4_hmx_build_fitq_bias_w8a8_v81(uint32_t *bias_512b, const int32_t *sum_w_32,
                                         const uint32_t *l2_w_32, const uint32_t *srow_h32,
                                         float *sc_dc_64, const float *params_2);
void     q4_hmx_epi_fitq_w8a8_quad_v81(const uint8_t *out_q_tr0, const float *sc_dc_band,
                                       const float *sx_quad, const float *dc_quad,
                                       float *dst_swz_4);
void     q4_hvx_deswizzle_512_f32_v81(const float *src_swz_512, float *dst_512);
/* Wave 3C-1B: Lean U8 quantizer, 0-frame ng=1 epilogue, fused FP16-VTCM HC mix4, f32->f16, 256-expert top-k! */
void     q4_hmx_quant_act_u8_nosum_v81(const float *src_f32, uint32_t k_mult128,
                                       uint8_t *dst_u8, float *sx_out);
void     q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(const uint8_t *out_hi_q, const float *sc_w_32,
                                               const float *sx_q4, float *y_t0,
                                               uint32_t y_stride_b, uint32_t nt_and_acc);
void     q4_hmx_hc_epi_mix4_quad32_f16hn_v81(const uint8_t *out_c0_q, const float *sc_w_c0,
                                             const float *sx_q4, const uint16_t *hn_f16_q0,
                                             float *dst_t0, uint32_t cfg);
void     q4_hvx_f32_to_f16_v81(const float *src_f32, uint16_t *dst_f16, uint32_t n_mult64);
void     q4_hvx_f16_to_f32_v81(const uint16_t *src_f16, float *dst_f32, uint32_t n_mult64);
/* Wave 2A-3 HVX assembly prototypes (Bitonic Sort/Argsort + Zero-Dequant INT8 vrmpy K8 QSA) */
void     q4_hvx_bitonic_sort_u32_asc_v81(uint32_t *keys, uint32_t n_pow2);
void     q4_hvx_bitonic_argsort_s32_v81(int32_t *keys, int32_t *vals, uint32_t n_pow2);
void     q4_hvx_qsa_gqa8_k8_vrmpy_step_v81(const q4_qsa_k8_step_arg_t *arg);
void     q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(const q4_qsa_k8_blk4_arg_t *arg);
float    q4_hvx_f32_to_f16_clamp_maxabs_v81(const float *src_f32, uint16_t *dst_f16, uint32_t n_mult64);
void     q4_hvx_topk_f32_256_v81(const float *logits_256, uint32_t k_sel,
                                 uint16_t *idx_out, float *val_out);
/* Wave 3D (W3D-1b/1c): Fused 1-stream hc_write+RMSNorm & direct-to-mixed_out quad2048 epilogue! */
typedef struct {
    float       *out_hn;      /* +0:  [d] 128B-aligned (8 KiB L1D-hot) */
    float       *rt_c;        /* +4:  [d] 128B-aligned R stream c */
    const float *bo1;         /* +8:  [d] 128B-aligned prev_bo */
    const float *bo2;         /* +12: [d] 128B-aligned prev_bo2 (add2 variant) */
    const float *wn_c;        /* +16: [d] 128B-aligned wn_eff stream c */
    uint32_t     d;           /* +20: 2048 */
    float        g_c;         /* +24: prev_hp[t, c] */
    float        inv_d;       /* +28: 1.0f / d */
    float        eps;         /* +32: eps */
} q4_hc_w1_rms_arg_t;
typedef struct {
    const uint8_t  *out_up0;      /* +0:  v_out_up[0] + q*128 */
    const uint8_t  *out_up1;      /* +4:  v_out_up[1] + q*128 */
    const float    *sc_wup;       /* +8:  sc_wup (128 pairs x 64 f32) */
    const float    *sx_q4;        /* +12: sx_up + r0 (4 floats) */
    const uint16_t *hn_tok[4];    /* +16..+28: 4 valid 128B VTCM FP16 hn pointers */
    float          *dst_tok[4];   /* +32..+44: 4 valid 8 KiB output pointers */
} q4_hc_epi2048_arg_t;
void     q4_hvx_hc_write1_rmsnorm_f32_v81(const q4_hc_w1_rms_arg_t *arg);
void     q4_hvx_hc_write1_add2_rmsnorm_f32_v81(const q4_hc_w1_rms_arg_t *arg);
void     q4_hmx_hc_epi_mix4_quad2048_f16hn_v81(const q4_hc_epi2048_arg_t *arg);
/* Wave 3E (W3E-2): Fused 128-dim GDN phase4_5 RMSNorm + sigmoid(z) * o (FP32 & non-FTZ FP16 z). */
void     q4_hvx_gdn_norm_sigmul_f32_128_v81(float *dst, const float *o128, const float *z128,
                                            const float *nw_eff128, float eps);
void     q4_hvx_gdn_norm_sigmul_f16z_128_v81(float *dst, const float *o128, const uint16_t *z128_f16,
                                             const float *nw_eff128, float eps);
/* Wave 4A (W4A-1): Fused f16shuff mHC write+RMSNorm+maxabs, 64-lane FP16-sigmoid epilogue,
 * native f16shuff dot4, FWHT64+maxabs, and single-pass U8 quantizer! */
typedef struct {
    float       *out_hn;         /* +0:  [d] 128B-aligned FP32 (8 KiB L1D-hot) */
    uint16_t    *out_f16_shuff;  /* +4:  [d] 128B-aligned VTCM f16shuff archive */
    float       *rt_c;           /* +8:  [d] 128B-aligned R stream c */
    const float *bo1;            /* +12: [d] 128B-aligned prev_bo (NULL for pure rmsnorm) */
    const float *bo2;            /* +16: [d] 128B-aligned prev_bo2 (add2 variant) */
    const float *wn_c;           /* +20: [d] 128B-aligned wn_eff stream c */
    uint32_t     d;              /* +24: mult of 64, >= 128 (2048) */
    float        g_c;            /* +28: prev_hp[t, c] */
    float        inv_d;          /* +32: 1.0f / d */
    float        eps;            /* +36: rms_norm_eps */
} q4_hc_w1_rms_f16_arg_t;
float    q4_hvx_hc_write1_rmsnorm_f16shuff_v81(const q4_hc_w1_rms_f16_arg_t *arg);
float    q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(const q4_hc_w1_rms_f16_arg_t *arg);
float    q4_hvx_rmsnorm_f16shuff_v81(const q4_hc_w1_rms_f16_arg_t *arg);
void     q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81(const q4_hc_epi2048_arg_t *arg);
void     q4_hvx_dot4_f16_f16shuff_v81(const uint16_t *w4_rows_shuff, const uint16_t *x_shuff,
                                      uint32_t k_mult64, float *out4);
float    q4_hvx_fwht64_sign_maxabs_f32_v81(float *dst_128b, const float *src_f32,
                                           const uint32_t *sign_masks_64_or_null,
                                           uint32_t n_blocks64);
void     q4_hvx_fwht64_sign_f16shuff_to_u8_v81(uint8_t *dst_u8_128b,
                                               const uint16_t *src_f16shuff,
                                               const uint32_t *sign_masks_64_or_null,
                                               uint32_t n_blocks64,
                                               float *sx_out,
                                               uint16_t *tmp_f16_l1d);
/* Wave 2B-2 (MobiInfer#220 / Strata#10533): Single-pass fused w_inj 4-row dot + FWHT64 + U8 quant! */
typedef struct {
    uint8_t        *dst_u8_128b;    /* +0:  128B aligned output [n_blocks64 * 64] */
    const uint16_t *src_f16shuff;   /* +4:  128B aligned VTCM f16shuff (read ONCE!) */
    const uint16_t *w_inj_4rows;    /* +8:  128B aligned [4][n_blocks64 * 64] f16shuff */
    const uint32_t *sign_masks_64;  /* +12: NULL or 128B aligned [64] */
    uint32_t        n_blocks64;     /* +16: mult of 8, >= 8 (32 for 2048) */
    float          *sx_out;         /* +20: output scale = amax / 127.0f */
    uint16_t       *tmp_f16_l1d;    /* +24: 128B aligned L1D scratch [n_blocks64 * 64] */
    float          *inj4_acc;       /* +28: [4] float accumulator (inj4_acc += dot4) */
} q4_hc_fwht_inj4_arg_t;
void     q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81(const q4_hc_fwht_inj4_arg_t *arg);
void     q4_hmx_quant_act_u8_given_amax_v81(const float *src_f32, uint32_t k_mult128,
                                            uint8_t *dst_u8, float *sx_out, float amax);
/* Wave 4A (W4A-2): Single-call per-head GDN Conv1d+SiLU+L2Norm -> paired croton FP16 &
 * single-call per-head Phase-5 VTCM O_inter+O_intra + RMSNorm + FP16-sigmoid(z_f16)! */
typedef struct {
    uint16_t       *dst_f16_pairs; /* +0:  [32][4][64] = 16 KiB paired-row croton FP16 (128B) */
    const uint16_t *qkv_f16_h;     /* +4:  qkv_c_f16 + hb*128 */
    const float    *chist_h;       /* +8:  chist + hb*128 (3 rows, stride 32768 B) */
    const float    *cw_h;          /* +12: cw + hb*128*4 (512 floats) */
    float          *l1_tmp;        /* +16: 4 KiB 128B-aligned L1D scratch (W[4][4] + ring[4][4]) */
    uint32_t        qkv_stride_b;  /* +20: qkv_stride_h * 2 bytes */
    uint32_t        bt;            /* +24: 1..64 */
    uint32_t        do_l2norm;     /* +28: 1 for Q/K (hb < 32), 0 for V (hb >= 32) */
    float           eps;           /* +32: l2norm eps */
} q4_gdn_conv_f16_arg_t;
typedef struct {
    float          *o_dst;         /* +0:  o_out + o_t0*o_stride + vh*128 */
    const uint16_t *o_inter_tiles; /* +4:  h->o_inter_tiles (8 tiles x 2048 B) */
    const uint16_t *o_intra_tiles; /* +8:  h->o_intra_tiles (8 tiles x 2048 B) */
    const uint16_t *z_f16;         /* +12: z_aux_f16 + z_t0*z_stride + vh*128 */
    const float    *nw_eff128;     /* +16: 128B-aligned effective norm weight [128] */
    uint32_t        o_stride_b;    /* +20: o_stride * 4 bytes */
    uint32_t        z_stride_b;    /* +24: z_stride * 2 bytes */
    uint32_t        bt;            /* +28: 1..64 */
    float           eps;           /* +32: rms_norm_eps */
} q4_gdn_p5_f16z_arg_t;
void     q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81(const q4_gdn_conv_f16_arg_t *arg);
void     q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81(const q4_gdn_conv_f16_arg_t *arg);
void     q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81(const q4_gdn_p5_f16z_arg_t *arg);
/* Wave 4C (W4C-G2): 4-row interleaved exact FP32->FP16 lower-triangular 64x64 decay matrix (0 B frame!) */
void     q4_hvx_gdn_decay_a_64x64_v81(uint16_t *decay_a_128b, const float *gamma_f32_128b);
/* Wave 2B-1: Dual-halfword lockstep L00+L11 triangular inverse + strictly-FP32 Phase-6 state update! */
void     q4_hvx_gdn_invert_dual32x32_v81(uint16_t *dst0_tile, uint16_t *dst1_tile,
                                         uint16_t *neg1_tile, uint16_t *spad_4x1088);
void     q4_hvx_gdn_phase6_update_s_v81(float *s_state_vtcm, float *dst_f32,
                                        uint16_t *s_col_tiles_or_null,
                                        const uint16_t *s_update_tiles, float decay_end);

/* Wave 3C-1B (R3): Zero-ULP exact 256-expert HVX Top-K + k_sel-only expf renormalization
 * (partition function Z cancels identically whenever any logit is finite!). */
static inline void q4_moe_router_topk_from_logits_256_hvx(const float *logits,
                                                          uint32_t top_k, uint32_t k_train,
                                                          uint32_t k_sel, int use_eq4_cal,
                                                          float r_scale,
                                                          uint16_t *idx_dst, float *w_dst) {
    uint16_t top_i[Q4_MOE_MAX_TOP_K];
    float    top_v[Q4_MOE_MAX_TOP_K];
    q4_hvx_topk_f32_256_v81(logits, k_sel, top_i, top_v);
    if (top_v[0] <= -1.0e38f) {
        /* Degenerate all-NaN / all-Inf row: identical fallback to uniform 1/256 probs. */
        const float w_uni = use_eq4_cal
            ? (r_scale / (float)k_train)
            : (r_scale / (float)top_k);
        for (uint32_t k = 0u; k < top_k; ++k) {
            idx_dst[k] = (uint16_t)k;
            w_dst[k]   = w_uni;
        }
        return;
    }
    const float vmax = top_v[0];
    float p_top[Q4_MOE_MAX_TOP_K];
    for (uint32_t k = 0u; k < k_sel; ++k) {
        const float d = top_v[k] - vmax;
        p_top[k] = (d < -88.0f) ? 0.0f : expf(d);
    }
    float wsum = 0.0f;
    if (use_eq4_cal) {
        for (uint32_t k = 0u; k < k_train; ++k) wsum += p_top[k];
        if (wsum < 1.0e-8f) wsum = 1.0e-8f;
    } else {
        for (uint32_t k = 0u; k < top_k; ++k) wsum += p_top[k];
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    }
    const float inv_w = r_scale / wsum;
    for (uint32_t k = 0u; k < top_k; ++k) {
        idx_dst[k] = top_i[k];
        w_dst[k]   = p_top[k] * inv_w;
    }
}
#else
/* Host-ref verification hook exercising the exact 8T/6T/1T BS-S2 HMX FlashAttention pipeline. */
int      q4_qsa_bs_s2_host_verify(q4_engine_ctx_t *ctx, uint32_t slot,
                                  const float *q_heads, const float *q_full,
                                  const float *v_center, uint32_t pos_start,
                                  uint32_t batch_k, float scale,
                                  const uint32_t *sparse_cell_pos,
                                  const uint8_t  *sparse_cell_qmask,
                                  uint32_t n_sparse_cells,
                                  float *gated_all_out);
/* Wave 3B (Q1-Q3): 4 MiB VTCM TLB page-safe layout verifier & prepacked KV HMX verifier. */
int      q4_qsa_hmx_plan_vtcm_verify(uintptr_t base_va, size_t budget_bytes, uint32_t n_tiles_tot);
int      q4_qsa_hmx_plan_vtcm_verify_ex(uintptr_t base_va, size_t budget_bytes,
                                        uint32_t n_tiles_tot, int use_k256);
int      q4_qsa_bs_s2_host_verify_prepacked(q4_engine_ctx_t *ctx, uint32_t slot,
                                            const float *q_heads, const float *q_full,
                                            const float *v_center, uint32_t pos_start,
                                            uint32_t s_tok, float scale,
                                            float *gated_all_out);
int      q4_qsa_bs_s2_host_verify_k256(q4_engine_ctx_t *ctx, uint32_t slot,
                                       const float *q_heads, const float *q_full,
                                       const float *v_center, uint32_t pos_start,
                                       uint32_t s_tok, float scale,
                                       float *gated_all_out);
int      q4_qsa_w4e1_host_verify_sparse(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                        const float *pre_q, const float *pre_aux_1664,
                                        uint32_t pos_start, uint32_t s_tok,
                                        float *gated_all_out);
int      q4_qsa_w2b3_host_verify_union2(q4_engine_ctx_t *ctx, uint32_t slot,
                                        const float *q_heads_pair, const float *q_full_pair,
                                        const float *v_center, float scale,
                                        const uint32_t *sel0, uint32_t n0,
                                        const uint32_t *sel1, uint32_t n1,
                                        float *gated_pair_out, uint32_t *out_n_ublk);
#endif /* __hexagon__ */

static inline const uint32_t *q4_fwht64_fill_sign_mask(uint32_t tflags, uint32_t fwht_seed,
                                                       uint32_t sm_128b[64]) {
    if (tflags & Q4_TFLAG_FWHT_RUDIN_SHAPIRO) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            sm_128b[i] = (__builtin_popcount(i & (i >> 1)) & 1) ? 0x80000000u : 0u;
        }
        return sm_128b;
    }
    if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0u; i < 64u; ++i) {
            sm_128b[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? 0x80000000u : 0u;
        }
        return sm_128b;
    }
    if ((tflags & Q4_TFLAG_FWHT_SIGNS) && fwht_seed != 0u) {
        uint64_t st = (uint64_t)fwht_seed;
        for (uint32_t i = 0u; i < 64u; ++i) {
            uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            sm_128b[i] = ((z ^ (z >> 31)) & 1ULL) ? 0x80000000u : 0u;
        }
        return sm_128b;
    }
    return NULL;
}

/* SM8850 4 MiB VTCM TLB page-safe layout planner for FITQ W8A16 Deep-HMX
 * (shared by dense chunked, dense weight-stationary slab, and MoE FITQ HMX). */
typedef struct {
    size_t off_act[4];  /* [n_act_slots] 4 KiB-aligned, >=8 KiB tail guard before 4 MiB page end */
    size_t off_wgt[2];  /* [2] 4 KiB-aligned, each strictly within one 4 MiB page */
    size_t off_out[2];  /* [2] 2 KiB-aligned, >=8 KiB tail guard before 4 MiB page end */
    size_t off_bias[2]; /* [2] 2 KiB-aligned, >=8 KiB tail guard before 4 MiB page end */
    size_t off_vbuf[2]; /* [2] 128B-aligned raw uDMA ping-pong (valid iff use_udma != 0) */
    size_t hmx_end;     /* end offset of HMX buffers */
    size_t total_bytes; /* end offset of all placed buffers */
    int    use_udma;    /* 1 if vbuf[0..1] fit inside budget_bytes */
    int    valid;       /* 1 if all HMX buffers fit with 0 4 MiB page crossings */
} q4_fitq_hmx_vtcm_layout_t;

int      q4_fitq_hmx_plan_vtcm_ex(q4_fitq_hmx_vtcm_layout_t *L,
                                  uintptr_t base_va, size_t budget_bytes,
                                  uint32_t k_cols, uint32_t n_act_slots,
                                  uint32_t act_slot_bytes, uint32_t out_slot_bytes,
                                  uint32_t bias_band_bytes,
                                  uint32_t raw_band_bytes, int want_udma);
int      q4_fitq_hmx_plan_vtcm_1024(q4_fitq_hmx_vtcm_layout_t *L,
                                    uintptr_t base_va, size_t budget_bytes,
                                    uint32_t k_cols, uint32_t act_slot_bytes,
                                    uint32_t out_slot_bytes, uint32_t bias_band_bytes,
                                    uint32_t raw_band_bytes, int want_udma);
int      q4_fitq_hmx_plan_vtcm(q4_fitq_hmx_vtcm_layout_t *L,
                               uintptr_t base_va, size_t budget_bytes,
                               uint32_t k_cols, uint32_t n_act_slots,
                               uint32_t act_slot_bytes, uint32_t out_slot_bytes,
                               uint32_t raw_band_bytes, int want_udma);

extern const uint8_t q4_vrdelta_ctrl_in[128]  __attribute__((aligned(128)));
extern const uint8_t q4_vdelta_ctrl_in[128]   __attribute__((aligned(128)));
extern const uint8_t q4_vrdelta_ctrl_out[128] __attribute__((aligned(128)));
extern const uint8_t q4_vdelta_ctrl_out[128]  __attribute__((aligned(128)));

#ifdef __cplusplus
}
#endif
#endif /* Q4_DSP_INTERNAL_H */
