/* vtcm_mgr.c - Runtime-parameterized 8 MB VTCM arena manager (Hexagon v81).
 * Matches docs/HEXAGON_V81_HMX_NOTES.md Sec. 7:
 *   - 0..96 KiB permanent pinned section (IQ LUTs, HMX bias blocks, Benes tables, uDMA descs)
 *   - 96..8,192 KiB 3 non-overlapping overlay views (Mode A MoE, Mode B GDN, Mode C QSA)
 *   - Graceful fallback if unsigned-PD VTCM quota is < 8 MB (e.g. 4 MB).
 */
#include "q4_dsp_internal.h"

#include <string.h>
#include <math.h>
#include <HAP_vtcm_mgr.h>
#include <HAP_compute_res.h>

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

/* Verbatim Qualcomm qhl_hmx Benes permute controls for 32x32 FP16 crotons */
const uint8_t q4_vrdelta_ctrl_in[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,
    0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,0x3E,
    0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,
    0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E
};

const uint8_t q4_vdelta_ctrl_in[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x04,0x04,0x0A,0x0A,0x0E,0x0E,0x14,0x14,0x10,0x10,0x1E,0x1E,0x1A,0x1A,
    0x28,0x28,0x2C,0x2C,0x22,0x22,0x26,0x26,0x3C,0x3C,0x38,0x38,0x36,0x36,0x32,0x32,
    0x10,0x10,0x14,0x14,0x1A,0x1A,0x1E,0x1E,0x04,0x04,0x00,0x00,0x0E,0x0E,0x0A,0x0A,
    0x38,0x38,0x3C,0x3C,0x32,0x32,0x36,0x36,0x2C,0x2C,0x28,0x28,0x26,0x26,0x22,0x22,
    0x20,0x20,0x24,0x24,0x2A,0x2A,0x2E,0x2E,0x34,0x34,0x30,0x30,0x3E,0x3E,0x3A,0x3A,
    0x08,0x08,0x0C,0x0C,0x02,0x02,0x06,0x06,0x1C,0x1C,0x18,0x18,0x16,0x16,0x12,0x12,
    0x30,0x30,0x34,0x34,0x3A,0x3A,0x3E,0x3E,0x24,0x24,0x20,0x20,0x2E,0x2E,0x2A,0x2A,
    0x18,0x18,0x1C,0x1C,0x12,0x12,0x16,0x16,0x0C,0x0C,0x08,0x08,0x06,0x06,0x02,0x02
};

const uint8_t q4_vrdelta_ctrl_out[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x40,0x40,0x42,0x42,0x02,0x02,0x44,0x44,0x04,0x04,0x06,0x06,0x46,0x46,
    0x48,0x48,0x08,0x08,0x0A,0x0A,0x4A,0x4A,0x0C,0x0C,0x4C,0x4C,0x4E,0x4E,0x0E,0x0E,
    0x50,0x50,0x10,0x10,0x12,0x12,0x52,0x52,0x14,0x14,0x54,0x54,0x56,0x56,0x16,0x16,
    0x18,0x18,0x58,0x58,0x5A,0x5A,0x1A,0x1A,0x5C,0x5C,0x1C,0x1C,0x1E,0x1E,0x5E,0x5E,
    0x20,0x20,0x60,0x60,0x62,0x62,0x22,0x22,0x64,0x64,0x24,0x24,0x26,0x26,0x66,0x66,
    0x68,0x68,0x28,0x28,0x2A,0x2A,0x6A,0x6A,0x2C,0x2C,0x6C,0x6C,0x6E,0x6E,0x2E,0x2E,
    0x70,0x70,0x30,0x30,0x32,0x32,0x72,0x72,0x34,0x34,0x74,0x74,0x76,0x76,0x36,0x36,
    0x38,0x38,0x78,0x78,0x7A,0x7A,0x3A,0x3A,0x7C,0x7C,0x3C,0x3C,0x3E,0x3E,0x7E,0x7E
};

const uint8_t q4_vdelta_ctrl_out[128] __attribute__((aligned(128))) = {
    0x00,0x00,0x3C,0x3C,0x38,0x38,0x04,0x04,0x30,0x30,0x0C,0x0C,0x08,0x08,0x34,0x34,
    0x20,0x20,0x1C,0x1C,0x18,0x18,0x24,0x24,0x10,0x10,0x2C,0x2C,0x28,0x28,0x14,0x14,
    0x00,0x00,0x3C,0x3C,0x38,0x38,0x04,0x04,0x30,0x30,0x0C,0x0C,0x08,0x08,0x34,0x34,
    0x20,0x20,0x1C,0x1C,0x18,0x18,0x24,0x24,0x10,0x10,0x2C,0x2C,0x28,0x28,0x14,0x14,
    0x3E,0x3E,0x02,0x02,0x06,0x06,0x3A,0x3A,0x0E,0x0E,0x32,0x32,0x36,0x36,0x0A,0x0A,
    0x1E,0x1E,0x22,0x22,0x26,0x26,0x1A,0x1A,0x2E,0x2E,0x12,0x12,0x16,0x16,0x2A,0x2A,
    0x3E,0x3E,0x02,0x02,0x06,0x06,0x3A,0x3A,0x0E,0x0E,0x32,0x32,0x36,0x36,0x0A,0x0A,
    0x1E,0x1E,0x22,0x22,0x26,0x26,0x1A,0x1A,0x2E,0x2E,0x12,0x12,0x16,0x16,0x2A,0x2A
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}

void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}

/* Scalar f16/bf16 bit-exact conversion helpers live inline in q4_dsp_internal.h. */

static void q4_vtcm_layout_overlays(q4_vtcm_arena_t *a) {
    uint8_t *ov = a->overlay_base;
    uint32_t sz = a->overlay_bytes;

    /* ---- Mode A: Fused Routed MoE ---- */
    memset(&a->moe, 0, sizeof(a->moe));
    if (sz >= (8000u * 1024u)) {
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
    if (sz >= (8000u * 1024u)) {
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
    if (sz >= (8000u * 1024u)) {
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

    /* ---- Map 5.2A — Mode A2: INT8 Deep-HMX Prefill (exact 8,096 KiB overlay) ---- */
    memset(&a->hmx_a2, 0, sizeof(a->hmx_a2));
    if (sz >= (8000u * 1024u)) {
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

    /* ---- Map 5.2B — Mode D: 27L Q8_0 Vision ViT (exact 8,096 KiB overlay) ---- */
    memset(&a->vis, 0, sizeof(a->vis));
    if (sz >= (8000u * 1024u)) {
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

int q4_vtcm_acquire(q4_vtcm_arena_t *a, uint32_t want_bytes, uint32_t min_bytes, int request_hmx) {
    memset(a, 0, sizeof(*a));

    unsigned int avail = 0, max_page = 0, num_pages = 0;
    HAP_query_avail_VTCM(&avail, &max_page, &num_pages);
    if (want_bytes == 0u) {
        want_bytes = avail ? avail : (8u * 1024u * 1024u);
    }
    if (avail && want_bytes > avail) {
        want_bytes = avail;
    }
    if (min_bytes == 0u || min_bytes > want_bytes) {
        min_bytes = (want_bytes >= 1024u * 1024u) ? (1024u * 1024u) : want_bytes;
    }

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want_bytes, min_bytes, 0);
    if (request_hmx) {
        HAP_compute_res_attr_set_hmx_param(&attr, 1);
    }

    /* Always pass timeout = 0 (TVM/HexSDK quirk: non-zero timeout can hang on acquire contention). */
    uint32_t cid = HAP_compute_res_acquire(&attr, 0);
    if (!cid && request_hmx) {
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want_bytes, min_bytes, 0);
        cid = HAP_compute_res_acquire(&attr, 0);
    }
    if (!cid) return Q4_ERR_OOM_VTCM;

    void *ptr = NULL;
    unsigned int granted = 0;
    HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &granted);
    if (!ptr || granted < Q4_VTCM_PINNED_BYTES + 64u * 1024u) {
        HAP_compute_res_release(cid);
        return Q4_ERR_OOM_VTCM;
    }

    a->raw_ptr    = ptr;
    a->raw_size   = (uint32_t)granted;
    a->res_ctx_id = cid;

    uintptr_t aligned = q4_align_up_ptr((uintptr_t)ptr, Q4_HMX_CROUTON_BYTES);
    uint32_t  loss    = (uint32_t)(aligned - (uintptr_t)ptr);
    a->base           = (uint8_t *)aligned;
    a->usable_size    = (granted > loss) ? ((uint32_t)(granted - loss) & ~(Q4_HMX_CROUTON_BYTES - 1u)) : 0u;
    if (a->usable_size < Q4_VTCM_PINNED_BYTES + 64u * 1024u) {
        HAP_compute_res_release(cid);
        memset(a, 0, sizeof(*a));
        return Q4_ERR_OOM_VTCM;
    }

    /* Permanent pinned region [0 .. 96 KiB) */
    q4_iq_luts_init_vtcm(&a->luts, a->base);

    /* [36 KiB .. 38 KiB): HMX bias_id (scale=1.0, bias=0.0) + 7 dynamic 256B blocks */
    a->hmx_bias_id  = (uint32_t *)(a->base + 36u * 1024u);
    a->hmx_bias_dyn = (uint32_t *)(a->base + 36u * 1024u + 256u);
    q4_hmx_fill_bias_scale(a->hmx_bias_id, 0x3C00u, 0x0000u);
    memset(a->hmx_bias_dyn, 0, 7u * 256u);

    /* [38 KiB .. 40 KiB): Benes permute tables */
    a->benes_ctrls = a->base + 38u * 1024u;
    memcpy(a->benes_ctrls + 0u,   q4_vrdelta_ctrl_in,  128u);
    memcpy(a->benes_ctrls + 128u, q4_vdelta_ctrl_in,   128u);
    memcpy(a->benes_ctrls + 256u, q4_vrdelta_ctrl_out, 128u);
    memcpy(a->benes_ctrls + 384u, q4_vdelta_ctrl_out,  128u);

    /* [40 KiB .. 56 KiB): uDMA descriptor ring (512 x 32 B = 16 KiB) */
    a->udma_descs     = (q4_udma_desc0_t *)(a->base + 40u * 1024u);
    a->udma_max_descs = (16u * 1024u) / sizeof(q4_udma_desc0_t);
    memset(a->udma_descs, 0, 16u * 1024u);

    /* [56 KiB .. 96 KiB): Pinned per-thread scratch (12 x 2 KiB = 24 KiB + 16 KiB misc) */
    a->pinned_scratch = a->base + 56u * 1024u;
    a->pinned_stride  = 2048u;

    /* Overlay region [96 KiB .. usable_size) */
    a->overlay_base  = a->base + Q4_VTCM_PINNED_BYTES;
    a->overlay_bytes = a->usable_size - Q4_VTCM_PINNED_BYTES;
    q4_vtcm_layout_overlays(a);
    return Q4_OK;
}

void q4_vtcm_release(q4_vtcm_arena_t *a) {
    if (a && a->res_ctx_id) {
        HAP_compute_res_release(a->res_ctx_id);
        memset(a, 0, sizeof(*a));
    }
}
