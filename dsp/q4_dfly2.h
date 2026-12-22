/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_dfly2.h — Clean-Room Binary ABI & Runtime State for EG-B5 `Q4DY` DFly2
 * Zero-KV QSA Speculative Drafters on Qualcomm Hexagon v79/v81/v85 & Host-Ref.
 *
 * Matches hw_quant/dflash2_v5/pack_dfly2_q4d.py verbatim (Q4DY v1.0):
 *   - Variant 1: AKTOR_DFLY2_QSA_5L      (5L flat, 73 tensors, QSA [23,27,31,35,39], ConfidenceHead)
 *   - Variant 2: SHISUIKI_DFLY2_R2_HC3_4L (4L HC3, 99 tensors, QSA [23,27,31,35] + L39 AttentiveCorrection)
 *
 * Zero drafter KV RAM (0 B/tok): cross-attends directly into the target's already-stored
 * upper-5 QSA KV caches + EG-B9 FP16 tail, using 1x batched Stage-B C2A W2 top-M shortlist
 * (M=64 default, 32..128) + 7x hoisted Stage-C exact top-M row rerank.
 */
#ifndef Q4_DFLY2_H
#define Q4_DFLY2_H

#include <stdint.h>
#include <stddef.h>
#include "q4_format.h"
#include "q4_ipc.h"

#ifdef __cplusplus
extern "C" {
#define Q4_DY_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_DY_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Exact Q4DY Container Binary ABI (matches pack_dfly2_q4d.py verbatim)
 * ========================================================================= */

#define Q4_MAGIC_DFLY2                   0x59443451u /* "Q4DY" little-endian */
#define Q4DY_FORMAT_VERSION              0x00010000u /* v1.0 */
#define Q4DY_HEADER_BYTES                4096u

#define Q4_DFLY2_VARIANT_AKTOR_5L        1u /* aktor-lab/DFly2-QSA-Qwen4-35B-A3B (73 tensors) */
#define Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L 2u /* shisuiki/Qwen4-35B-A3B-DFly2 v2   (99 tensors) */

#define Q4DY_FLAG_NORMS_PREFOLDED        (1u << 0)
#define Q4DY_FLAG_HAS_CRC32              (1u << 1)
#define Q4DY_FLAG_HAS_PAYLOAD_SHA256     (1u << 2)
#define Q4DY_FLAG_USE_OUTPUT_GATE        (1u << 3)
#define Q4DY_FLAG_HC3_NATIVE             (1u << 4)
#define Q4DY_FLAG_STAGE_C_HOISTED        (1u << 5)
#define Q4DY_FLAG_HAS_CONFIDENCE_HEAD    (1u << 6)

#define Q4_TFLAG_K_ZERO_PADDED_256       (1u << 11) /* Logical K % 256 != 0; padded to align_up(K, 256) */

#define Q4DY_HINT_QUANT_SLAB             0u
#define Q4DY_HINT_STAGE_C_SLAB           1u
#define Q4DY_HINT_CTRL_SLAB              2u

#define Q4_DFLY2_MAX_LAYERS              5u
#define Q4_DFLY2_MAX_BLOCK_SIZE          16u
#define Q4_DFLY2_BLOCK_SIZE              8u
#define Q4_DFLY2_MAX_DRAFT               7u
#define Q4_DFLY2_QSA_TAPS                5u /* upper-5 QSA slots [5..9] -> target layers [23,27,31,35,39] */
#define Q4_DFLY2_MAX_SEL_TOKS            2052u
#define Q4_DFLY2_TID_BASE                150u
#define Q4_DFLY2_TID_MAX                 220u
#define Q4_DFLY2_TID_SLOTS               72u /* covers IDs 150..221 */

/* Non-colliding DFly2 tensor IDs (150..219, disjoint from Q4_TID_DF_* 100..122) */
#define Q4_TID_DY_MTP_EH_PROJ            150u
#define Q4_TID_DY_MTP_ENORM              151u
#define Q4_TID_DY_MTP_HNORM              152u
#define Q4_TID_DY_MTP_GATE               153u
#define Q4_TID_DY_PRE_CORR_NORM          154u
#define Q4_TID_DY_CONF_WEIGHT            155u
#define Q4_TID_DY_CONF_BIAS              156u

#define Q4_TID_DY_STAGE_A_PRE_NORM_H     160u
#define Q4_TID_DY_STAGE_A_PRE_NORM_E     161u
#define Q4_TID_DY_STAGE_A_FC_HIDDEN      162u
#define Q4_TID_DY_STAGE_A_FC_EMBED       163u
#define Q4_TID_DY_STAGE_A_B3_DOWN        164u
#define Q4_TID_DY_STAGE_A_B3_UP          165u
#define Q4_TID_DY_STAGE_A_SLOT0_GATE     166u
#define Q4_TID_DY_STAGE_A_MASK_EMB       167u
#define Q4_TID_DY_STAGE_A_SLOT_GATE      168u

#define Q4_TID_DY_LAYER_IN_LN            170u
#define Q4_TID_DY_LAYER_POST_LN          171u
#define Q4_TID_DY_LAYER_Q_PROJ           172u
#define Q4_TID_DY_LAYER_K_PROJ           173u
#define Q4_TID_DY_LAYER_V_PROJ           174u
#define Q4_TID_DY_LAYER_O_PROJ           175u
#define Q4_TID_DY_LAYER_Q_NORM           176u
#define Q4_TID_DY_LAYER_K_NORM           177u
#define Q4_TID_DY_LAYER_MLP_GATE         178u
#define Q4_TID_DY_LAYER_MLP_UP           179u
#define Q4_TID_DY_LAYER_MLP_DOWN         180u
#define Q4_TID_DY_LAYER_ATTN_HC_NORM     181u
#define Q4_TID_DY_LAYER_ATTN_HC_DOWN     182u
#define Q4_TID_DY_LAYER_ATTN_HC_UP       183u
#define Q4_TID_DY_LAYER_ATTN_HC_INJECT   184u
#define Q4_TID_DY_LAYER_MLP_HC_NORM      185u
#define Q4_TID_DY_LAYER_MLP_HC_DOWN      186u
#define Q4_TID_DY_LAYER_MLP_HC_UP        187u
#define Q4_TID_DY_LAYER_MLP_HC_INJECT    188u

#define Q4_TID_DY_FINAL_HC_NORM          190u
#define Q4_TID_DY_FINAL_HC_DOWN          191u
#define Q4_TID_DY_FINAL_HC_UP            192u
#define Q4_TID_DY_FINAL_OUT_NORM         193u

#define Q4_TID_DY_CORR_EMBED_NORM        200u
#define Q4_TID_DY_CORR_HIDDEN_NORM       201u
#define Q4_TID_DY_CORR_HIDDEN_HC_NORM    202u
#define Q4_TID_DY_CORR_GATE_PROJ         203u
#define Q4_TID_DY_CORR_UP_PROJ           204u
#define Q4_TID_DY_CORR_GATE_PROJ_H       205u
#define Q4_TID_DY_CORR_UP_PROJ_H         206u
#define Q4_TID_DY_CORR_GATE_PROJ_E       207u
#define Q4_TID_DY_CORR_UP_PROJ_E         208u
#define Q4_TID_DY_CORR_DOWN_PROJ         209u
#define Q4_TID_DY_CORR_Q_IN              210u
#define Q4_TID_DY_CORR_K_IN              211u
#define Q4_TID_DY_CORR_V_IN              212u
#define Q4_TID_DY_CORR_O_PROJ            213u
#define Q4_TID_DY_CORR_Q_NORM            214u
#define Q4_TID_DY_CORR_K_NORM            215u
#define Q4_TID_DY_CORR_BLOCK_GATE        216u
#define Q4_TID_DY_CORR_BLOCK_GATE_BIAS   217u
#define Q4_TID_DY_CORR_BLOCK_REL_BIAS    218u
#define Q4_TID_DY_CORR_BLOCK_SINK        219u

/* Exact 4,096 B Q4DY binary header (matches _Q4DY_HDR_FMT in pack_dfly2_q4d.py) */
typedef struct q4_dfly2_header_s {
    /* [0..31] 32 B */
    uint32_t magic;                  /* @0   Q4_MAGIC_DFLY2 ("Q4DY") */
    uint32_t version;                /* @4   Q4DY_FORMAT_VERSION (0x00010000) */
    uint32_t header_bytes;           /* @8   4096 */
    uint32_t flags;                  /* @12  Q4DY_FLAG_* */
    uint64_t total_file_bytes;       /* @16  exact 4 KiB-aligned container bytes */
    uint32_t header_crc32;           /* @24  IEEE CRC32 over header with bytes [24..27]=0 */
    uint32_t default_layout_mode;    /* @28  Q4_LAYOUT_HVX_TILE32 */

    /* [32..191] 160 B: Geometry + QSA KV mapping + RoPE + FWHT metadata */
    uint32_t variant_id;             /* @32  1=AKTOR_5L, 2=SHISUIKI_HC3_4L */
    uint32_t n_layers;               /* @36  5 (Aktor) or 4 (Shisuiki) */
    uint32_t hidden_size;            /* @40  2048 (prod) */
    uint32_t intermediate_size;      /* @44  6144 (Aktor) or 8192 (Shisuiki) */
    uint32_t correction_inter_size;  /* @48  2048 (Aktor) or 4096 (Shisuiki) */
    uint32_t n_heads_q;              /* @52  16 */
    uint32_t n_heads_kv;             /* @56  2 */
    uint32_t head_dim;               /* @60  256 (prod) */
    uint32_t rotary_dim;             /* @64  64 (prod) */
    uint32_t hc_count;               /* @68  1 (Aktor) or 3 (Shisuiki) */
    uint32_t hc_lowrank;             /* @72  0 (Aktor) or 192 (Shisuiki) */
    uint32_t stage_a_rank;           /* @76  0 (Aktor) or 256 (Shisuiki) */
    uint32_t block_size;             /* @80  8 */
    uint32_t n_draft_tokens;         /* @84  7 */
    uint32_t vocab_size;             /* @88  248320 */
    uint32_t mask_token_id;          /* @92  248077 (Aktor) or 248319 (Shisuiki) */
    uint32_t n_qsa_kv_layers;        /* @96  5 (Aktor) or 4 (Shisuiki) */
    uint32_t correction_kv_layer;    /* @100 39 */
    uint32_t qsa_kv_layer_ids[8];    /* @104 [23,27,31,35,(39),0,...] */
    uint32_t mrope_sections[4];      /* @136 [11, 11, 10, 0] */
    double   rope_theta;             /* @152 10000000.0 */
    float    rms_norm_eps;           /* @160 1e-6f */
    float    attn_scale;             /* @164 1.0f / sqrtf(head_dim) */
    uint32_t has_confidence_head;    /* @168 1 (Aktor) or 0 (Shisuiki) */
    uint32_t norms_prefolded_plus_one; /* @172 1 */
    uint32_t fwht_block_size;        /* @176 64 */
    uint32_t fwht_seed;              /* @180 0x5134524Du or 0 */
    uint32_t rsv_geom[2];            /* @184..191 */

    /* [192..279] 88 B: 4 KiB-aligned directory & slab offsets */
    uint64_t tensor_dir_off;         /* @192 4096 */
    uint64_t tensor_count;           /* @200 73 or 99 */
    uint64_t quant_slab_off;         /* @208 */
    uint64_t quant_slab_bytes;       /* @216 */
    uint64_t ctrl_slab_off;          /* @224 */
    uint64_t ctrl_slab_bytes;        /* @232 */
    uint64_t stage_c_slab_off;       /* @240 */
    uint64_t stage_c_slab_bytes;     /* @248 */
    uint64_t meta_json_off;          /* @256 */
    uint64_t meta_json_bytes;        /* @264 */
    uint32_t payload_crc32;          /* @272 */
    uint32_t rsv_dir;                /* @276 */

    /* [280..535] 256 B: Provenance strings & hashes */
    char     model_name[128];        /* @280 */
    char     quant_profile[64];      /* @408 */
    uint8_t  source_sha256[32];      /* @472 */
    uint8_t  payload_sha256[32];     /* @504 */

    /* [536..567] 32 B: Non-FTZ ScaleAuditStats */
    uint32_t sa_nan;                 /* @536 */
    uint32_t sa_inf;                 /* @540 */
    uint32_t sa_overflow;            /* @544 */
    uint32_t sa_subnormal;           /* @548 */
    uint32_t sa_zero;                /* @552 */
    uint32_t sa_flags;               /* @556 */
    float    sa_min_abs_nonzero;     /* @560 */
    float    sa_max_abs_scale;       /* @564 */

    /* [568..4095] 3,528 B reserved zero-padded tail */
    uint8_t  reserved[3528];
} q4_dfly2_header_t;

Q4_DY_STATIC_ASSERT(sizeof(q4_dfly2_header_t) == Q4DY_HEADER_BYTES, "q4_dfly2_header_t must be 4096 bytes");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, variant_id) == 32u, "variant_id offset");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, rope_theta) == 152u, "rope_theta offset");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, tensor_dir_off) == 192u, "tensor_dir_off offset");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, model_name) == 280u, "model_name offset");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, sa_nan) == 536u, "sa_nan offset");
Q4_DY_STATIC_ASSERT(offsetof(q4_dfly2_header_t, reserved) == 568u, "reserved offset");

/* =========================================================================
 * 2. Runtime Context Embedded in q4_engine_ctx_t (0 B heap when unloaded!)
 * ========================================================================= */

typedef struct q4_dfly2_sel_cache_s {
    /* Committed upper-5 QSA selected token indices (slots 5..9 -> layers [23,27,31,35,39]). */
    uint32_t committed_ids[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_MAX_SEL_TOKS];
    uint32_t committed_n[Q4_DFLY2_QSA_TAPS];
    uint8_t  committed_valid[Q4_DFLY2_QSA_TAPS];

    /* Non-mutating verify pending selections (up to K=8 tokens), committed on COMMIT_STATE. */
    uint32_t pending_ids[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_BLOCK_SIZE][Q4_DFLY2_MAX_SEL_TOKS];
    uint32_t pending_n[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_BLOCK_SIZE];
    uint8_t  pending_valid[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_BLOCK_SIZE];

    /* Target last committed 4-stream post-layer-39 state (Shisuiki Stage A) & post-hc state (Aktor). */
    float    committed_r_trunk[4u * Q4_HIDDEN_SIZE];
    float    committed_post_h[Q4_HIDDEN_SIZE];
    float    pending_r_trunk[Q4_DFLY2_BLOCK_SIZE][4u * Q4_HIDDEN_SIZE];
    float    pending_post_h[Q4_DFLY2_BLOCK_SIZE][Q4_HIDDEN_SIZE];
    uint32_t pending_k;
    uint8_t  has_committed_r_trunk;
    uint8_t  has_committed_post_h;
} q4_dfly2_sel_cache_t;

typedef struct q4_dfly2_tensor_ref_s {
    const uint8_t *data;
    const float   *f32_ptr;     /* Direct FP32 pointer (zero-copy for F32; decoded pool for BF16/F16 ctrl) */
    uint32_t       n_rows;
    uint32_t       k_cols;      /* padded K for W4 TILE32 when K_ZERO_PADDED_256 set */
    uint32_t       k_orig;      /* logical K before zero padding */
    uint32_t       n_elems;     /* total elements for 1D/2D/3D control tensors */
    uint32_t       flags;
    uint32_t       fwht_seed;
    uint16_t       qtype;
    uint16_t       fwht_block_size;
    uint8_t        layout_mode;
    uint8_t        group_size;
    int8_t         scale_exp_bias;
    uint8_t        swizzle_id;
} q4_dfly2_tensor_ref_t;

typedef struct q4_dfly2_rt_s {
    int                     loaded;
    const uint8_t          *base;
    size_t                  total_bytes;
    q4_dfly2_header_t       hdr;
    double                  inv_freq[32]; /* rotary_dim <= 64 => <= 32 pairs */

    /* O(1) tensor lookup indexed by (tensor_id - Q4_DFLY2_TID_BASE) */
    q4_dfly2_tensor_ref_t   global_t[Q4_DFLY2_TID_SLOTS];
    q4_dfly2_tensor_ref_t   layer_t[Q4_DFLY2_MAX_LAYERS][Q4_DFLY2_TID_SLOTS];

    /* Lazy-allocated persistent workspaces (NULL / 0 B until Q4_OP_DFLY2_LOAD!) */
    q4_dfly2_sel_cache_t   *sel_cache;
    float                  *arena;
    size_t                  arena_floats;
    float                  *ctrl_f32_pool; /* decoded FP32 cache for small norms/control tensors */
    size_t                  ctrl_f32_floats;
    float                  *mask_emb_f32;  /* cached Aktor mask token embedding [H] */
    uint32_t                mask_emb_tok;
    uint8_t                 mask_emb_valid;
    uint8_t                 last_used_w2;
    uint8_t                 last_has_conf;
    uint8_t                 rsv_pad;
    float                   last_conf_probs[Q4_DFLY2_MAX_DRAFT]; /* Aktor ConfidenceHead sigmoid probs */
} q4_dfly2_rt_t;

/* Forward declarations (defined in dsp/spec_dfly2.c; q4_engine_ctx_t in q4_dsp_internal.h) */
struct q4_engine_ctx_s;
struct q4_df2_top2_out_s;

int  q4_dfly2_load(struct q4_engine_ctx_s *ctx, const void *q4dy_base,
                   size_t q4dy_bytes, uint64_t load_flags);
void q4_dfly2_unload(struct q4_engine_ctx_s *ctx);
void q4_dfly2_reset_state(struct q4_engine_ctx_s *ctx);
void q4_dfly2_record_qsa_sel(struct q4_engine_ctx_s *ctx, uint32_t layer_id,
                             uint32_t tok_idx, const uint32_t *sel_ids,
                             uint32_t n_sel, int is_nomut);
void q4_dfly2_commit_sel(struct q4_engine_ctx_s *ctx, uint32_t n_keep,
                         const uint8_t *win_path);
void q4_dfly2_record_r_trunk(struct q4_engine_ctx_s *ctx, const float *r_4x2048,
                             const float *post_h_2048, uint32_t batch_k, int is_nomut);
int  q4_dfly2_draft_cmd(struct q4_engine_ctx_s *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_dfly2_draft_block_ref(struct q4_engine_ctx_s *ctx,
                              uint32_t anchor_tok, uint32_t anchor_pos,
                              const float *anchor_emb_opt, const float *prev_h_opt,
                              uint32_t ndraft, uint32_t shortlist_m,
                              uint32_t step_flags, uint64_t draft_flags,
                              uint32_t *draft_toks_out, float *draft_probs_out,
                              struct q4_df2_top2_out_s *top2_out,
                              float *z_b_out, float *z_c_out, q4_prof_t *prof);

#undef Q4_DY_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* Q4_DFLY2_H */
