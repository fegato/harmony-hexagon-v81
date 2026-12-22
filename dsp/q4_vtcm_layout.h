/*
 * q4_vtcm_layout.h — Portable 4 MiB / 8 MiB (v79/v81) / 12 MiB (v85 SM8975)
 * VTCM Overlay Layout Planner
 *
 * Shared verbatim by dsp/vtcm_mgr.c (Hexagon cDSP) and host-ref unit tests
 * (dsp/tests_sim/test_golden_host.c) so every tier's alignment, non-overlap,
 * budget compliance, deeper prefetch ring, and lowered HMX overlap threshold
 * are deterministically verified on both host and DSP.
 *
 * Clean-room Apache-2.0, portable ISO C11.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_VTCM_LAYOUT_H
#define Q4_VTCM_LAYOUT_H

#include "q4_dsp_internal.h"
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_VTCM_TIER_12MB_OVERLAY_MIN (12000u * 1024u) /* >= 12 MiB VTCM (Hexagon v85 / SM8975) */
#define Q4_VTCM_TIER_8MB_OVERLAY_MIN  (8096u  * 1024u) /* >=  8 MiB VTCM (Mode A2/D exact 8,096 KiB) */
#define Q4_VTCM_EXPERT_SLOT_12MB      (3072u  * 1024u) /* 2 x 3,072 KiB ping-pong on 12 MiB     */

static inline void q4_vtcm_layout_overlays_impl(q4_vtcm_arena_t *a) {
    if (!a) return;
    uint8_t *ov = a->overlay_base;
    uint32_t sz = a->overlay_bytes;
    const int is_12mb = (sz >= Q4_VTCM_TIER_12MB_OVERLAY_MIN) ? 1 : 0;

    a->is_v85_12mb         = (uint8_t)is_12mb;
    a->prefetch_ring_slots = is_12mb ? 32u : 16u;
    a->hmx_overlap_min_k   = is_12mb ? 2048u : 4096u;

    /* ---- Mode A: Fused Routed MoE ---- */
    memset(&a->moe, 0, sizeof(a->moe));
    if (is_12mb) {
        /* Native 12 MiB VTCM (v85 / SM8975): 2 x 3,072 KiB whole-expert ping-pong + 2x act/scratch */
        const uint32_t slot = Q4_VTCM_EXPERT_SLOT_12MB; /* 3,072 KiB */
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = 1;
        uint8_t *p = ov + 2u * slot; /* +6,144 KiB */
        a->moe.x_moe             = p; p += 1024u * 1024u; a->moe.x_moe_bytes = 1024u * 1024u;
        a->moe.y_moe             = p; p += 1024u * 1024u; a->moe.y_moe_bytes = 1024u * 1024u;
        a->moe.inter             = p; p +=  768u * 1024u; a->moe.inter_bytes =  768u * 1024u;
        a->moe.hmx_act           = p; p +=  512u * 1024u;
        a->moe.hmx_wgt           = p; p += 1024u * 1024u;
        a->moe.hmx_out           = p; p +=   64u * 1024u;
        a->moe.worker_scratch    = p;                     /* +10,560 KiB */
        a->moe.worker_stride     = 64u   * 1024u;         /* 12 * 64 KiB = 768 KiB -> 11,328 KiB <= 12,000 KiB */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        /* Full 8 MB VTCM layout matching HEXAGON_V81_HMX_NOTES.md Sec. 7.2 */
        uint32_t slot = Q4_VTCM_EXPERT_SLOT_FULL; /* 2,176 KiB */
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = 1;
        uint8_t *p = ov + 2u * slot;
        a->moe.x_moe             = p; p += 512u * 1024u; a->moe.x_moe_bytes = 512u * 1024u;
        a->moe.y_moe             = p; p += 512u * 1024u; a->moe.y_moe_bytes = 512u * 1024u;
        a->moe.inter             = p; p += 384u * 1024u; a->moe.inter_bytes = 384u * 1024u;
        a->moe.hmx_act           = p; p += 256u * 1024u;
        a->moe.hmx_wgt           = p; p += 512u * 1024u;
        a->moe.hmx_out           = p; p += 16u  * 1024u;
        a->moe.worker_scratch    = p;
        a->moe.worker_stride     = 20u  * 1024u; /* 12 * 20 KiB = 240 KiB <= 256 KiB */
    } else {
        /* Graceful fallback for < 8 MB VTCM (e.g. 4 MB -> per-matrix ping-pong) */
        uint32_t slot = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->moe.expert_buf[0]     = ov;
        a->moe.expert_buf[1]     = ov + slot;
        a->moe.expert_buf_bytes  = slot;
        a->moe.whole_expert_mode = (slot >= 1728u * 1024u) ? 1 : 0;
        uint8_t *p = ov + 2u * slot;
        uint32_t rem = (sz > 2u * slot) ? (sz - 2u * slot) : 0u;
        uint32_t act_sz = (rem / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->moe.x_moe             = p; p += act_sz; a->moe.x_moe_bytes = act_sz;
        a->moe.y_moe             = p; p += act_sz; a->moe.y_moe_bytes = act_sz;
        a->moe.inter             = p; p += act_sz / 2u; a->moe.inter_bytes = act_sz / 2u;
        a->moe.worker_scratch    = a->pinned_scratch;
        a->moe.worker_stride     = a->pinned_stride;
    }

    /* ---- Mode B: Gated DeltaNet + Dense Projections ---- */
    memset(&a->gdn, 0, sizeof(a->gdn));
    if (is_12mb) {
        uint8_t *p = ov;
        a->gdn.s_tile         = p; p += 2048u * 1024u; a->gdn.s_tile_bytes  = 2048u * 1024u;
        a->gdn.heads_per_tile = 32u;
        a->gdn.wy_scratch     = p; p += 2048u * 1024u; a->gdn.wy_bytes      = 2048u * 1024u;
        a->gdn.wgt_buf[0]     = p; p += 2048u * 1024u;
        a->gdn.wgt_buf[1]     = p; p += 2048u * 1024u; a->gdn.wgt_buf_bytes = 2048u * 1024u;
        a->gdn.act_scratch    = p; p += 2048u * 1024u; a->gdn.act_bytes     = 2048u * 1024u;
        a->gdn.hmx_crotons    = p; p += 1536u * 1024u;
        a->gdn.conv_hist      = p;                     /* +11,776 KiB -> >= 224 KiB conv_hist */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->gdn.s_tile         = p; p += 2048u * 1024u; a->gdn.s_tile_bytes = 2048u * 1024u;
        a->gdn.heads_per_tile = 32u;
        a->gdn.wy_scratch     = p; p += 1024u * 1024u; a->gdn.wy_bytes = 1024u * 1024u;
        a->gdn.wgt_buf[0]     = p; p += 1024u * 1024u;
        a->gdn.wgt_buf[1]     = p; p += 1024u * 1024u; a->gdn.wgt_buf_bytes = 1024u * 1024u;
        a->gdn.act_scratch    = p; p += 1024u * 1024u; a->gdn.act_bytes = 1024u * 1024u;
        a->gdn.hmx_crotons    = p; p += 784u  * 1024u;
        a->gdn.conv_hist      = p;
    } else {
        uint32_t q = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->gdn.s_tile         = ov;
        a->gdn.s_tile_bytes   = (q >= 512u * 1024u) ? (512u * 1024u) : q;
        a->gdn.heads_per_tile = (a->gdn.s_tile_bytes >= 512u * 1024u) ? 4u : 2u;
        a->gdn.wgt_buf[0]     = ov + q;
        a->gdn.wgt_buf[1]     = ov + 2u * q;
        a->gdn.wgt_buf_bytes  = q;
        a->gdn.act_scratch    = ov + 3u * q;
        a->gdn.act_bytes      = sz - 3u * q;
    }

    /* ---- Mode C: QSA Sparse Attention ---- */
    memset(&a->qsa, 0, sizeof(a->qsa));
    if (is_12mb) {
        uint8_t *p = ov;
        a->qsa.kv_buf[0]     = p; p += 2048u * 1024u;
        a->qsa.kv_buf[1]     = p; p += 2048u * 1024u; a->qsa.kv_buf_bytes  = 2048u * 1024u;
        a->qsa.idx_scratch   = p; p += 1024u * 1024u; a->qsa.idx_bytes     = 1024u * 1024u;
        a->qsa.wgt_buf[0]    = p; p += 2048u * 1024u;
        a->qsa.wgt_buf[1]    = p; p += 2048u * 1024u; a->qsa.wgt_buf_bytes = 2048u * 1024u;
        a->qsa.q_flash       = p; p += 2048u * 1024u; a->qsa.q_flash_bytes = 2048u * 1024u;
        a->qsa.hmx_crotons   = p;                     /* +11,264 KiB -> >= 736 KiB crotons */
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->qsa.kv_buf[0]     = p; p += 1024u * 1024u;
        a->qsa.kv_buf[1]     = p; p += 1024u * 1024u; a->qsa.kv_buf_bytes = 1024u * 1024u;
        a->qsa.idx_scratch   = p; p += 512u  * 1024u; a->qsa.idx_bytes = 512u * 1024u;
        a->qsa.wgt_buf[0]    = p; p += 1024u * 1024u;
        a->qsa.wgt_buf[1]    = p; p += 1024u * 1024u; a->qsa.wgt_buf_bytes = 1024u * 1024u;
        a->qsa.q_flash       = p; p += 1024u * 1024u; a->qsa.q_flash_bytes = 1024u * 1024u;
        a->qsa.hmx_crotons   = p;
    } else {
        uint32_t q = (sz / 4u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        a->qsa.kv_buf[0]     = ov;
        a->qsa.kv_buf[1]     = ov + q; a->qsa.kv_buf_bytes = q;
        a->qsa.wgt_buf[0]    = ov + 2u * q;
        a->qsa.wgt_buf[1]    = ov + 3u * q; a->qsa.wgt_buf_bytes = q;
    }

    /* ---- Map 5.2A — Mode A2: INT8 Deep-HMX Prefill ---- */
    memset(&a->hmx_a2, 0, sizeof(a->hmx_a2));
    if (is_12mb) {
        /* 12 MiB v85 layout: 2x3,072 KiB wgt_raw (disjoint w/ moe.expert_buf!) + 2x1,024 KiB act/wgt crotons */
        uint8_t *p = ov;
        a->hmx_a2.wgt_raw[0]         = p; p += 3072u * 1024u;
        a->hmx_a2.wgt_raw[1]         = p; p += 3072u * 1024u; a->hmx_a2.wgt_raw_bytes      = 3072u * 1024u;
        a->hmx_a2.act_crot[0]        = p; p += 1024u * 1024u;
        a->hmx_a2.act_crot[1]        = p; p += 1024u * 1024u; a->hmx_a2.act_crot_bytes     = 1024u * 1024u;
        a->hmx_a2.wgt_crot[0]        = p; p += 1024u * 1024u;
        a->hmx_a2.wgt_crot[1]        = p; p += 1024u * 1024u; a->hmx_a2.wgt_crot_bytes     = 1024u * 1024u;
        a->hmx_a2.out_crot[0]        = p; p +=  256u * 1024u;
        a->hmx_a2.out_crot[1]        = p; p +=  256u * 1024u; a->hmx_a2.out_crot_bytes     =  256u * 1024u;
        a->hmx_a2.bias_banks         = p; p +=  128u * 1024u; a->hmx_a2.bias_banks_bytes   =  128u * 1024u;
        a->hmx_a2.epilogue_f32       = p; p +=  512u * 1024u; a->hmx_a2.epilogue_f32_bytes =  512u * 1024u;
        a->hmx_a2.worker_scratch     = p;                     a->hmx_a2.worker_stride      =   48u * 1024u;
        /* Total = 6144 + 2048 + 2048 + 512 + 128 + 512 + 12*48(576) = 11,968 KiB <= 12,000 KiB! */
        a->hmx_a2.ready              = 1;
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->hmx_a2.wgt_raw[0]         = p; p += 2176u * 1024u;
        a->hmx_a2.wgt_raw[1]         = p; p += 2176u * 1024u; a->hmx_a2.wgt_raw_bytes      = 2176u * 1024u;
        a->hmx_a2.act_crot[0]        = p; p +=  512u * 1024u;
        a->hmx_a2.act_crot[1]        = p; p +=  512u * 1024u; a->hmx_a2.act_crot_bytes     =  512u * 1024u;
        a->hmx_a2.wgt_crot[0]        = p; p +=  512u * 1024u;
        a->hmx_a2.wgt_crot[1]        = p; p +=  512u * 1024u; a->hmx_a2.wgt_crot_bytes     =  512u * 1024u;
        a->hmx_a2.out_crot[0]        = p; p +=  256u * 1024u;
        a->hmx_a2.out_crot[1]        = p; p +=  256u * 1024u; a->hmx_a2.out_crot_bytes     =  256u * 1024u;
        a->hmx_a2.bias_banks         = p; p +=   64u * 1024u; a->hmx_a2.bias_banks_bytes   =   64u * 1024u;
        a->hmx_a2.epilogue_f32       = p; p +=  512u * 1024u; a->hmx_a2.epilogue_f32_bytes =  512u * 1024u;
        a->hmx_a2.worker_scratch     = p;                     a->hmx_a2.worker_stride      =   76u * 1024u;
        a->hmx_a2.ready              = 1;
    }

    /* ---- Map 5.2B — Mode D: 27L Q8_0 Vision ViT ---- */
    memset(&a->vis, 0, sizeof(a->vis));
    if (is_12mb) {
        uint8_t *p = ov;
        a->vis.wgt_raw[0]            = p; p += 2048u * 1024u;
        a->vis.wgt_raw[1]            = p; p += 2048u * 1024u; a->vis.wgt_raw_bytes   = 2048u * 1024u;
        a->vis.wgt_crot[0]           = p; p += 1024u * 1024u;
        a->vis.wgt_crot[1]           = p; p += 1024u * 1024u; a->vis.wgt_crot_bytes  = 1024u * 1024u;
        a->vis.act_crot              = p; p += 2048u * 1024u; a->vis.act_crot_bytes  = 2048u * 1024u;
        a->vis.out_f32               = p; p += 2048u * 1024u; a->vis.out_f32_bytes   = 2048u * 1024u;
        a->vis.attn_tile             = p; p += 1088u * 1024u; a->vis.attn_tile_bytes = 1088u * 1024u;
        a->vis.misc                  = p;                     a->vis.misc_bytes      =  640u * 1024u;
        /* Total = 4096 + 2048 + 2048 + 2048 + 1088 + 640 = 11,968 KiB <= 12,000 KiB! */
        a->vis.ready                 = 1;
    } else if (sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        uint8_t *p = ov;
        a->vis.wgt_raw[0]            = p; p += 1536u * 1024u;
        a->vis.wgt_raw[1]            = p; p += 1536u * 1024u; a->vis.wgt_raw_bytes   = 1536u * 1024u;
        a->vis.wgt_crot[0]           = p; p +=  512u * 1024u;
        a->vis.wgt_crot[1]           = p; p +=  512u * 1024u; a->vis.wgt_crot_bytes  =  512u * 1024u;
        a->vis.act_crot              = p; p += 1152u * 1024u; a->vis.act_crot_bytes  = 1152u * 1024u;
        a->vis.out_f32               = p; p += 1152u * 1024u; a->vis.out_f32_bytes   = 1152u * 1024u;
        a->vis.attn_tile             = p; p += 1088u * 1024u; a->vis.attn_tile_bytes = 1088u * 1024u;
        a->vis.misc                  = p;                     a->vis.misc_bytes      =  608u * 1024u;
        a->vis.ready                 = 1;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_VTCM_LAYOUT_H */
