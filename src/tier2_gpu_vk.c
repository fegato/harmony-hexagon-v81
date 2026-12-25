/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * tier2_gpu_vk.c - Wave-11A Vulkan 1.4 Zero-Copy Tri-Silicon MoE Backend
 *                  (Hexagon v81/v79 NPU || Adreno 840/830 Vulkan || Oryon CPU)
 *
 * 3-Domain Zero-Copy Memory Architecture (+0 B Weight Dup, 0 Sync Ioctls):
 *   Domain 1 (Weights): <= 16 x 512 MiB rpcmem DMA-BUF slabs imported zero-copy via
 *                       VK_EXT_external_memory_dma_buf (HW_IO_COHERENT, 64-bit BDA).
 *   Domain 2 (Host I/O): Persistent mapped type[6] UMA (DEV_LOCAL|HOST_VIS|HOST_COH|CACHED)
 *                        for d_fxin, d_fmeta, d_fyout (0 wx / 0 wm / 0 rb copies!).
 *   Domain 3 (HPM SRAM): Single-slab VK_QCOM_tile_memory_heap (<= 9.27 MiB, 178 GB/s,
 *                        Phase-A/B lifetime aliasing, bound via vkCmdBindTileMemoryQCOM
 *                        inside ONE single VkCommandBuffer; auto DEV_LOCAL fallback).
 *
 * Mandatory Stock Adreno 830/840 Driver Guardrails (#589):
 *   G1: Pre-compiled SPIR-V 1.6 modules audited for zero 8-bit vector pack/unpack.
 *   G2: Uniform Wave64 shuffle/rotate butterflies (zero subgroup reduction intrinsics).
 *   G3: RequiredSubgroupSize(64) + REQUIRE_FULL_SUBGROUPS_BIT on all 36 pipelines.
 *   G4: All 15 SPIR-V 1.6 modules validated via Khronos glslang 16.7.0 --spirv-val.
 *   G5: Pure-SSA NT=1..4 specialization constants + 1 KiB double-buffered halo (<=44 GPRs).
 *   G6: NEVER calls vkGetDeviceFaultInfoEXT (graceful device-lost disable + fallback).
 *
 * Zero link-time DT_NEEDED: loads libvulkan.so dynamically via dlopen/dlsym only.
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "tier2_gpu_internal.h"
#include "vk_spirv_blobs.h"
#include "vk_pb_coop_spv.h"
#include "vk_qsa_tile_spv.h"
#include "../hw_quant/v4/fitq_ref.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

/* ============================================================================
 * Shared ABI Structs (C11 <-> GLSL std430 BDA, compiled on ALL platforms)
 * ============================================================================ */
#define QVK_MAX_CHUNKS        16u /* 16 x 512 MiB = 8.0 GiB zero-copy Tier-2 coverage */
#define QVK_DIM               Q4_HIDDEN_SIZE /* 2048 */
#define QVK_FITQ_STRIP_MAX_T  4u
#define QVK_FITQ_CAP_PAIRS    512u  /* Fits in 9.266 MiB HPM single slab! */
#define QVK_FITQ_CAP_STRIPS   512u
#define QVK_FITQ_CAP_XSLOTS   512u
#define QVK_FITQ_XHT_SIZE     2048u
#define QVK_FITQ_EXP_CACHE_SZ 16384u
#define QVK_IO_META_BYTES     (1024u * 1024u) /* 1 MiB persistent mapped metadata arena (K=128 + top_k=16 safe) */
#define QVK_PROF_QUERY_SLOTS  32u            /* 14 logical timestamp pairs = 28 <= 32 */
#define QVK_PB_PROF_SLOTS     18u            /* Pass B: 6 sb0 pairs + 2 Half-1 pairs + 2 full-layer HW total [16..17] */
#define QVK_PB_CAP_STRIPS     16u            /* Legacy v1 Pass B CoopMat fixed layout cap */
#define QVK_PB_CAP_XSLOTS     24u            /* Legacy v1 Pass B CoopMat fixed layout cap */
#define QVK_PB_CAP_HALF_PAIRS 512u           /* Max pairs per Stage-4 reduce chunk (4.00 MiB y_pair) */
#define QVK_PB_CAP_PAIRS      1024u          /* Legacy v1 Pass B CoopMat pair cap */
#define QVK_PB_V2_MAX_STRIPS  64u            /* #1247 Pass B v2 dynamic packed sub-batch strip cap */
#define QVK_PB_V2_MAX_XSLOTS  64u            /* #1247 Pass B v2 dynamic packed sub-batch xslot cap */
#define QVK_PB_V2_MAX_RCHUNKS 8u             /* #1247 Pass B v2 Stage-4 multi-chunk reduce cap */
#define QVK_PB_V2_MAX_SB_PAIRS 2048u         /* #1247 Pass B v2 max pairs per sub-batch */
#define QVK_PB_V2_MAX_SORT_EX 512u           /* #1247 stack sort buffer (> Q4_NUM_EXPERTS=256) */
#define QVK_PB_V2_HPM_13_75M  (13u * 1024u * 1024u + 768u * 1024u) /* 13.75 MiB (Adreno 840v2 18 MiB HPM) */
#define QVK_PB_V2_HPM_12_00M  (12u * 1024u * 1024u)                /* 12.00 MiB fallback tier */
#define QVK_PB_STRIP_MAX_M    64u            /* Max tokens per Pass B CoopMat strip (M64_4W) */
#define QVK_PB_META_BYTES     (2u * 1024u * 1024u) /* 2 MiB lazy type[6] UMA meta arena (0 B when --gpu-pass-b OFF) */
#define QVK_PB_MAX_SUBMIT_CMDS 32u           /* #1413/#1419 (llama.cpp#35275): max <64 GFLOP cmdbufs per Pass-B layer */

typedef struct qvk_fitq_push_s {
    uint64_t meta_bda;   /* @0 */
    uint64_t buf0_bda;   /* @8 */
    uint64_t buf1_bda;   /* @16 */
    uint64_t aux0_bda;   /* @24 */
    uint64_t aux1_bda;   /* @32 */
    uint64_t aux2_bda;   /* @40 */
    uint64_t aux3_bda;   /* @48 */
    uint32_t param0;     /* @56 */
    uint32_t param1;     /* @60 */
} qvk_fitq_push_t;
_Static_assert(sizeof(qvk_fitq_push_t) == 64, "qvk_fitq_push_t must be 64 bytes");

typedef struct qvk_fitq_quant_x_desc_s {
    uint64_t insign_bda; /* @0 */
    uint32_t tok;        /* @8 */
    uint32_t rot_in;     /* @12 */
    uint32_t flags;      /* @16 */
    uint32_t pad[3];     /* @20..31 */
} qvk_fitq_quant_x_desc_t;
_Static_assert(sizeof(qvk_fitq_quant_x_desc_t) == 32, "qvk_fitq_quant_x_desc_t must be 32 bytes");

typedef struct qvk_fitq_gu_task_s {
    uint64_t tiles_bda;  /* @0 */
    uint32_t pair_base;  /* @8 */
    uint32_t meta;       /* @12 */
    uint32_t x_slot[4];  /* @16..31 */
} qvk_fitq_gu_task_t;
_Static_assert(sizeof(qvk_fitq_gu_task_t) == 32, "qvk_fitq_gu_task_t must be 32 bytes");

typedef struct qvk_fitq_down_task_s {
    uint64_t tiles_bda;  /* @0 */
    uint32_t pair_base;  /* @8 */
    uint32_t meta;       /* @12 */
} qvk_fitq_down_task_t;
_Static_assert(sizeof(qvk_fitq_down_task_t) == 16, "qvk_fitq_down_task_t must be 16 bytes");

typedef struct qvk_fitq_pair_meta_s {
    uint64_t g_srow_bda;   /* @0 */
    uint64_t g_os_bda;     /* @8 */
    uint64_t u_srow_bda;   /* @16 */
    uint64_t u_os_bda;     /* @24 */
    uint64_t d_insign_bda; /* @32 */
    uint64_t d_srow_bda;   /* @40 */
    uint64_t d_os_bda;     /* @48 */
    uint32_t g_xslot;      /* @56 */
    uint32_t u_xslot;      /* @60 */
    float    g_unit;       /* @64 */
    int32_t  g_c256_eff;   /* @68 */
    float    u_unit;       /* @72 */
    int32_t  u_c256_eff;   /* @76 */
    float    d_unit;       /* @80 */
    int32_t  d_c256_eff;   /* @84 */
    float    router_w;     /* @88 */
    uint32_t rot_packed0;  /* @92 */
    uint32_t rot_packed1;  /* @96 */
    uint32_t flags;        /* @100 */
    uint32_t pad[6];       /* @104..127 */
} qvk_fitq_pair_meta_t;
_Static_assert(sizeof(qvk_fitq_pair_meta_t) == 128, "qvk_fitq_pair_meta_t must be 128 bytes");

/* Engine v1.2.0 (#916): Pass B CoopMat FP16 ABI structs (C11 <-> src/shaders/vk_pb_common.glsl) */
typedef struct qvk_pb_push_s {
    uint64_t meta_bda;   /* @0  */
    uint64_t buf0_bda;   /* @8  */
    uint64_t buf1_bda;   /* @16 */
    uint64_t aux0_bda;   /* @24 */
    uint64_t aux1_bda;   /* @32 */
    uint32_t param0;     /* @40 */
    uint32_t param1;     /* @44 */
    uint32_t param2;     /* @48 */
    uint32_t param3;     /* @52 */
    uint32_t param4;     /* @56 */
    uint32_t param5;     /* @60 */
} qvk_pb_push_t;
_Static_assert(sizeof(qvk_pb_push_t) == 64, "qvk_pb_push_t must be 64 bytes");

typedef struct qvk_pb_xslot_desc_s {
    uint64_t insign_bda;  /* @0  */
    uint64_t tok_ids_bda; /* @8  */
    uint32_t m_cnt;       /* @16 */
    uint32_t rot_in;      /* @20 */
    uint32_t x_base_f16;  /* @24 */
    uint32_t x_meta_off;  /* @28 */
} qvk_pb_xslot_desc_t;
_Static_assert(sizeof(qvk_pb_xslot_desc_t) == 32, "qvk_pb_xslot_desc_t must be 32 bytes");

typedef struct qvk_pb_gemm_task_s {
    uint64_t tiles_bda;  /* @0  */
    uint32_t x_base_f16; /* @8  */
    uint32_t c_base_f16; /* @12 */
    uint32_t pad[4];     /* @16..31 */
} qvk_pb_gemm_task_t;
_Static_assert(sizeof(qvk_pb_gemm_task_t) == 32, "qvk_pb_gemm_task_t must be 32 bytes");

typedef struct qvk_pb_strip_meta_s {
    uint64_t g_srow_bda;   /* @0   */
    uint64_t g_os_bda;     /* @8   */
    uint64_t u_srow_bda;   /* @16  */
    uint64_t u_os_bda;     /* @24  */
    uint64_t d_insign_bda; /* @32  */
    uint64_t d_srow_bda;   /* @40  */
    uint64_t d_os_bda;     /* @48  */
    uint64_t router_w_bda; /* @56  */
    uint32_t g_cbase_f16;  /* @64  */
    uint32_t u_cbase_f16;  /* @68  */
    uint32_t h_base_f16;   /* @72  */
    uint32_t d_cbase_f16;  /* @76  */
    uint32_t g_xmeta_off;  /* @80  */
    uint32_t u_xmeta_off;  /* @84  */
    uint32_t h_meta_off;   /* @88  */
    uint32_t pair_base;    /* @92  */
    uint32_t m_cnt;        /* @96  */
    uint32_t rot_packed0;  /* @100 */
    uint32_t rot_packed1;  /* @104 */
    float    g_unit;       /* @108 */
    int32_t  g_c256_eff;   /* @112 */
    float    u_unit;       /* @116 */
    int32_t  u_c256_eff;   /* @120 */
    float    d_unit;       /* @124 */
    int32_t  d_c256_eff;   /* @128 */
    uint32_t strip_m;      /* @132 Packed strip column stride (16/32/48/64) */
    uint32_t pad[2];       /* @136..143 */
} qvk_pb_strip_meta_t;
_Static_assert(sizeof(qvk_pb_strip_meta_t) == 144, "qvk_pb_strip_meta_t must be 144 bytes");

/* #1718 EG-B11: 96-byte Push Constant ABI (std430 == src/shaders/vk_qsa_common.glsl) */
typedef struct qvk_qsa_push_s {
    uint64_t q_bda;       /* @0  */
    uint64_t k_bda;       /* @8  */
    uint64_t v_bda;       /* @16 */
    uint64_t s_bda;       /* @24 */
    uint64_t vc_bda;      /* @32 */
    uint64_t tile_bda;    /* @40 */
    uint64_t o_bda;       /* @48 */
    uint32_t m_tokens;    /* @56 */
    uint32_t n_kv;        /* @60 */
    uint32_t pos_start;   /* @64 */
    uint32_t kv_off;      /* @68 */
    uint32_t kv_cnt;      /* @72 */
    uint32_t kv_fmt;      /* @76 */
    uint32_t flags;       /* @80 */
    uint32_t aux_off_u32; /* @84 */
    float    attn_scale;  /* @88 */
    uint32_t tile_stride; /* @92 */
} qvk_qsa_push_t;
_Static_assert(sizeof(qvk_qsa_push_t) == 96, "qvk_qsa_push_t must be 96 bytes");

/* ============================================================================
 * Host-Testable Pure-C Helpers (compiled unconditionally on Linux & Android)
 * ============================================================================ */
const char *q4_tier2_gpu_parse_backend(const char *env_val) {
    if (!env_val || !env_val[0]) return "auto";
    if (strcmp(env_val, "vulkan") == 0 || strcmp(env_val, "vk") == 0) return "vulkan";
    if (strcmp(env_val, "opencl") == 0 || strcmp(env_val, "cl") == 0) return "opencl";
    if (strcmp(env_val, "off") == 0 || strcmp(env_val, "none") == 0 || strcmp(env_val, "0") == 0) {
        return "off";
    }
    return "auto";
}

static inline uint32_t qvk_align4k(uint32_t x) {
    return (x + 4095u) & ~4095u;
}

static inline uint32_t qvk_align64(uint32_t x) {
    return (x + 63u) & ~63u;
}

int q4_tier2_gpu_vk_plan_hpm_layout(uint32_t cap_xs, uint32_t cap_pairs,
                                    q4_vk_hpm_layout_t *out) {
    if (!out || cap_xs == 0u || cap_pairs == 0u || cap_xs > 2048u || cap_pairs > 2048u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->cap_xs    = cap_xs;
    out->cap_pairs = cap_pairs;

    uint32_t cur = 0u;
    out->off_fxq   = cur; out->sz_fxq   = qvk_align4k(cap_xs * QVK_DIM);               cur += out->sz_fxq;
    out->off_fxsc  = cur; out->sz_fxsc  = qvk_align4k(cap_xs * (uint32_t)sizeof(float)); cur += out->sz_fxsc;
    out->off_fxsum = cur; out->sz_fxsum = qvk_align4k(cap_xs * (uint32_t)sizeof(int32_t)); cur += out->sz_fxsum;
    out->off_fhq   = cur; out->sz_fhq   = qvk_align4k(cap_pairs * 512u);               cur += out->sz_fhq;
    out->off_fhsc  = cur; out->sz_fhsc  = qvk_align4k(cap_pairs * (uint32_t)sizeof(float)); cur += out->sz_fhsc;
    out->off_fhsum = cur; out->sz_fhsum = qvk_align4k(cap_pairs * (uint32_t)sizeof(int32_t)); cur += out->sz_fhsum;
    out->perm_end  = cur;

    /* Aliased Phase A (Stage 1 -> Stage 2): K_SPLIT=4 d_fgu_i32[cp, 2, 4, 512] (8.00 MiB = Phase B!) */
    out->off_fgu_i32 = cur;
    out->sz_fgu_i32  = qvk_align4k(cap_pairs * 2u * 4u * 512u * (uint32_t)sizeof(int32_t));

    /* Aliased Phase B (Stage 3 -> Stage 3f -> Stage 4): d_fdown_i32 + d_fypair */
    out->off_fdown_i32 = cur;
    out->sz_fdown_i32  = qvk_align4k(cap_pairs * 4u * 512u * (uint32_t)sizeof(int32_t));
    out->off_fypair    = out->off_fdown_i32 + out->sz_fdown_i32;
    out->sz_fypair     = qvk_align4k(cap_pairs * QVK_DIM * (uint32_t)sizeof(float));

    const uint32_t phase_a_sz = out->sz_fgu_i32;
    const uint32_t phase_b_sz = out->sz_fdown_i32 + out->sz_fypair;
    out->total_bytes = out->perm_end + ((phase_b_sz > phase_a_sz) ? phase_b_sz : phase_a_sz);
    return 0;
}

uint32_t q4_tier2_gpu_vk_max_chunks(void) {
    return QVK_MAX_CHUNKS;
}

uint32_t q4_tier2_gpu_vk_shader_count(void) {
    return Q4_VK_FITQ_SPIRV_COUNT;
}

int q4_tier2_gpu_vk_verify_embedded_spirv(uint32_t *out_total_bytes) {
    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < Q4_VK_FITQ_SPIRV_COUNT; i++) {
        const q4_vk_spv_entry_t *e = &q4_vk_fitq_spv_table[i];
        if (!e->name || !e->words || e->bytes < 20u || (e->bytes & 3u) != 0u) return -1;
        if (e->words[0] != 0x07230203u) return -2; /* SPIR-V magic */
        if (e->words[1] < 0x00010500u)  return -3; /* >= SPIR-V 1.5 (1.6 expected) */
        tot += (uint32_t)e->bytes;
    }
    if (out_total_bytes) *out_total_bytes = tot;
    return 0;
}

int q4_tier2_gpu_vk_audit_abi_sizes(void) {
    if (sizeof(qvk_fitq_push_t)         != 64u)  return -1;
    if (sizeof(qvk_fitq_quant_x_desc_t) != 32u)  return -2;
    if (sizeof(qvk_fitq_gu_task_t)      != 32u)  return -3;
    if (sizeof(qvk_fitq_down_task_t)    != 16u)  return -4;
    if (sizeof(qvk_fitq_pair_meta_t)    != 128u) return -5;
    if (offsetof(qvk_fitq_pair_meta_t, g_xslot)     != 56u)  return -6;
    if (offsetof(qvk_fitq_pair_meta_t, router_w)    != 88u)  return -7;
    if (offsetof(qvk_fitq_pair_meta_t, rot_packed0) != 92u)  return -8;
    if (offsetof(qvk_fitq_pair_meta_t, flags)       != 100u) return -9;
    if (offsetof(qvk_fitq_gu_task_t, x_slot)        != 16u)  return -10;
    return 0;
}

int q4_tier2_gpu_vk_audit_k128_arena(uint32_t *out_io_bytes,
                                     uint32_t *out_meta_bytes,
                                     uint32_t *out_hpm_bytes) {
    if (Q4_MAX_BATCH_K < 128u) return -1;
    const uint32_t fxin_sz  = qvk_align4k((uint32_t)(Q4_MAX_BATCH_K * QVK_DIM * sizeof(float)));
    const uint32_t fyout_sz = qvk_align4k((uint32_t)(Q4_MAX_BATCH_K * QVK_DIM * sizeof(float)));
    const uint32_t fmeta_sz = qvk_align4k(QVK_IO_META_BYTES);
    const uint32_t io_tot   = fxin_sz + fyout_sz + fmeta_sz;

    /* Worst-case single full 512-pair sub-batch metadata footprint at batch_k = Q4_MAX_BATCH_K:
     * qdesc[512] + gu_tasks[1024] + pmeta[512] + dn_tasks[512] + csr[2*K + 512] (~123 KiB).
     * At K=128, top_k=16 (2048 pairs) -> 4 full sub-batches (~492 KiB) or up to 8 half-batches
     * (~608 KiB) must fit inside fmeta_sz = 1 MiB with headroom and +0 B HPM expansion! */
    const uint32_t one_sb_meta =
        qvk_align64(QVK_FITQ_CAP_XSLOTS * (uint32_t)sizeof(qvk_fitq_quant_x_desc_t)) +
        qvk_align64(2u * QVK_FITQ_CAP_STRIPS * (uint32_t)sizeof(qvk_fitq_gu_task_t)) +
        qvk_align64(QVK_FITQ_CAP_PAIRS * (uint32_t)sizeof(qvk_fitq_pair_meta_t)) +
        qvk_align64(QVK_FITQ_CAP_STRIPS * (uint32_t)sizeof(qvk_fitq_down_task_t)) +
        qvk_align64((2u * Q4_MAX_BATCH_K + QVK_FITQ_CAP_PAIRS) * (uint32_t)sizeof(uint32_t));
    if (fmeta_sz < 1024u * 1024u || (uint64_t)one_sb_meta * 6ULL > (uint64_t)fmeta_sz) {
        return -2;
    }

    q4_vk_hpm_layout_t hl;
    if (q4_tier2_gpu_vk_plan_hpm_layout(QVK_FITQ_CAP_XSLOTS, QVK_FITQ_CAP_PAIRS, &hl) != 0) {
        return -3;
    }
    if (hl.total_bytes > 12u * 1024u * 1024u) {
        return -4;
    }
    if (out_io_bytes)   *out_io_bytes   = io_tot;
    if (out_meta_bytes) *out_meta_bytes = fmeta_sz;
    if (out_hpm_bytes)  *out_hpm_bytes  = hl.total_bytes;
    return 0;
}

int q4_tier2_gpu_vk_plan_pb_hpm_layout(uint32_t cap_strips, uint32_t cap_xslots,
                                       uint32_t cap_pairs, q4_vk_pb_hpm_layout_t *out) {
    if (!out || cap_strips == 0u || cap_xslots == 0u || cap_pairs == 0u ||
        cap_strips > 64u || cap_xslots > 64u || cap_pairs > 2048u) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    out->cap_strips = cap_strips;
    out->cap_xslots = cap_xslots;
    out->cap_pairs  = cap_pairs;

    /* Permanent sub-batch allocations: x_meta, h_meta, and H^T[cap_strips, 512, 64] FP16 */
    uint32_t cur = 0u;
    out->off_x_meta = cur; out->sz_x_meta = qvk_align4k(cap_xslots * 64u * 8u);        cur += out->sz_x_meta;
    out->off_h_meta = cur; out->sz_h_meta = qvk_align4k(cap_strips * 64u * 8u);        cur += out->sz_h_meta;
    out->off_h_t    = cur; out->sz_h_t    = qvk_align4k(cap_strips * 512u * 64u * 2u); cur += out->sz_h_t;
    out->perm_end   = cur;

    /* #944: Phase A (Stages 0..2): X^T followed by C_gu^T (strictly disjoint, 0 xpose scratch!) */
    out->off_x_t    = cur;
    out->sz_x_t     = qvk_align4k(cap_xslots * QVK_DIM * 64u * 2u);
    out->off_c_gu_t = out->off_x_t + out->sz_x_t;
    out->sz_c_gu_t  = qvk_align4k(2u * cap_strips * 512u * 64u * 2u);
    const uint32_t sz_phase_a = out->sz_x_t + out->sz_c_gu_t;

    /* #944: Phase B (Stages 3..4, aliases Phase A): C_down^T followed by y_pair (strictly disjoint!) */
    out->off_c_dn_t = cur;
    out->sz_c_dn_t  = qvk_align4k(cap_strips * QVK_DIM * 64u * 2u);
    out->off_y_pair = out->off_c_dn_t + out->sz_c_dn_t;
    out->sz_y_pair  = qvk_align4k(cap_pairs * QVK_DIM * (uint32_t)sizeof(float));
    const uint32_t sz_phase_b = out->sz_c_dn_t + out->sz_y_pair;

    out->total_bytes = out->perm_end + ((sz_phase_a > sz_phase_b) ? sz_phase_a : sz_phase_b);
    return 0;
}

bool q4_tier2_gpu_vk_parse_pb_int8_env(const char *env_val, bool default_enable) {
    if (!env_val || !env_val[0]) return default_enable;
    if (strcmp(env_val, "0") == 0 || strcmp(env_val, "off") == 0 ||
        strcmp(env_val, "false") == 0 || strcmp(env_val, "no") == 0 ||
        strcmp(env_val, "fp16") == 0) {
        return false;
    }
    if (strcmp(env_val, "1") == 0 || strcmp(env_val, "on") == 0 ||
        strcmp(env_val, "true") == 0 || strcmp(env_val, "yes") == 0 ||
        strcmp(env_val, "int8") == 0) {
        return true;
    }
    return default_enable;
}

int q4_tier2_gpu_vk_parse_pb_audit_env(const char *env_val) {
    if (!env_val || !env_val[0]) return 0;
    if (strcmp(env_val, "0") == 0 || strcmp(env_val, "off") == 0 ||
        strcmp(env_val, "false") == 0 || strcmp(env_val, "no") == 0) {
        return 0;
    }
    if (strcmp(env_val, "2") == 0 || strcmp(env_val, "all") == 0 ||
        strcmp(env_val, "full") == 0) {
        return 2;
    }
    if (strcmp(env_val, "1") == 0 || strcmp(env_val, "on") == 0 ||
        strcmp(env_val, "true") == 0 || strcmp(env_val, "yes") == 0) {
        return 1;
    }
    return 0;
}

static float qvk_ref_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    const uint32_t exp5 = (h >> 10u) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13u);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t su = 0x33800000u; /* 2^-24 exact */
            float sf = 0.0f;
            memcpy(&sf, &su, sizeof(sf));
            float mag = (float)man * sf;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23u) | (man << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void qvk_ref_apply_signs(float *v, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    for (uint32_t i = 0u; i < n; i++) {
        if (((bits[i >> 3u] >> (i & 7u)) & 1u) != 0u) {
            v[i] = -v[i];
        }
    }
}

static void qvk_ref_fwht_inplace(float *v, uint32_t n, uint32_t blk_sz) {
    if (blk_sz <= 1u || blk_sz > 512u || (blk_sz & (blk_sz - 1u)) != 0u || (n % blk_sz) != 0u) {
        return;
    }
    const float inv = (blk_sz == 512u) ? 0.04419417382415922f
                    : ((blk_sz == 128u) ? 0.08838834764831845f
                    : (1.0f / sqrtf((float)blk_sz)));
    for (uint32_t b0 = 0u; b0 < n; b0 += blk_sz) {
        float *p = v + b0;
        for (uint32_t h = 1u; h < blk_sz; h <<= 1u) {
            for (uint32_t i = 0u; i < blk_sz; i += (h << 1u)) {
                for (uint32_t j = 0u; j < h; j++) {
                    const float a = p[i + j];
                    const float b = p[i + j + h];
                    p[i + j]     = a + b;
                    p[i + j + h] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < blk_sz; i++) p[i] *= inv;
    }
}

static float qvk_ref_silu(float x) {
    if (x >= 0.0f) return x / (1.0f + expf(-x));
    const float e = expf(x);
    return x * (e / (1.0f + e));
}

static void qvk_ref_quant_i8(const float *x, uint32_t n, int8_t *q_out,
                             float *out_sc, int32_t *out_sum) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        memset(q_out, 0, n);
        *out_sc  = 0.0f;
        *out_sum = 0;
        return;
    }
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = 127.0f / amax;
    int32_t sum = 0;
    for (uint32_t i = 0u; i < n; i++) {
        float s = x[i] * inv;
        if (!isfinite(s)) s = 0.0f;
        if (s >  127.0f) s =  127.0f;
        if (s < -127.0f) s = -127.0f;
        int32_t q = (int32_t)nearbyintf(s);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        q_out[i] = (int8_t)q;
        sum += q;
    }
    *out_sc  = sc;
    *out_sum = sum;
}

static int qvk_ref_read_hdr(const uint8_t *base, uint32_t cap,
                            uint32_t exp_rows, uint32_t exp_cols,
                            q4_fitq_mat_hdr_t *hdr) {
    if (!base || cap < 128u || !hdr) return -1;
    memcpy(hdr, base, sizeof(*hdr));
    if (hdr->magic != Q4_FITQ_MAT_MAGIC) return -2;
    const uint32_t nw = fitq_tile_words((int)hdr->code_id);
    if (nw == 0u || hdr->n_rows != exp_rows || hdr->n_cols != exp_cols) return -3;
    const uint64_t r_bands    = hdr->n_rows >> 9u;
    const uint64_t n_kt       = hdr->n_cols >> 4u;
    const uint64_t tile_bytes = r_bands * n_kt * (uint64_t)nw * 128ULL;
    const uint64_t srow_bytes = (uint64_t)hdr->n_rows * 2ULL;
    if (hdr->tiles_off < 128u || (hdr->tiles_off & 127u) != 0u ||
        (uint64_t)hdr->tiles_off + tile_bytes > (uint64_t)cap) return -4;
    if (hdr->srow_off < 128u || (hdr->srow_off & 127u) != 0u ||
        (uint64_t)hdr->srow_off + srow_bytes > (uint64_t)cap) return -5;
    if ((hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) &&
        (hdr->insign_off < 128u || (uint64_t)hdr->insign_off + (hdr->n_cols >> 3u) > (uint64_t)cap)) {
        return -6;
    }
    if ((hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) &&
        (hdr->outsign_off < 128u || (uint64_t)hdr->outsign_off + (hdr->n_rows >> 3u) > (uint64_t)cap)) {
        return -7;
    }
    return 0;
}

static void qvk_ref_decode_mat_s8(const uint8_t *mat_base, const q4_fitq_mat_hdr_t *hdr, int8_t *w_s8) {
    const uint32_t nw      = fitq_tile_words((int)hdr->code_id);
    const uint32_t n_bands = hdr->n_rows >> 9u;
    const uint32_t n_kt    = hdr->n_cols >> 4u;
    const uint32_t *tiles  = (const uint32_t *)(const void *)(mat_base + hdr->tiles_off);
    uint8_t u8_tmp[256];
    int8_t  s8_tmp[256];
    for (uint32_t b = 0u; b < n_bands; b++) {
        for (uint32_t kt = 0u; kt < n_kt; kt++) {
            const uint32_t *t32 = tiles + ((size_t)b * n_kt + kt) * (size_t)nw * 32u;
            for (uint32_t lane = 0u; lane < 32u; lane++) {
                (void)fitq_decode_tile32_lane(t32, lane, (int)hdr->code_id, u8_tmp, s8_tmp);
                for (uint32_t r = 0u; r < 16u; r++) {
                    const uint32_t row = b * 512u + lane * 16u + r;
                    memcpy(w_s8 + (size_t)row * hdr->n_cols + kt * 16u, s8_tmp + r * 16u, 16u);
                }
            }
        }
    }
}

static void qvk_ref_matvec_i8(const int8_t *w_s8, uint32_t n_rows, uint32_t n_cols,
                              const int8_t *x_q, float x_sc, int32_t x_sum,
                              const q4_fitq_mat_hdr_t *hdr, const uint16_t *srow_f16,
                              const uint8_t *out_signs, float *y_out) {
    const int32_t c256_eff = (hdr->code_id == FITQ_CODE_T4) ? hdr->c256 : (hdr->c256 - 32768);
    const int64_t b256     = (int64_t)x_sum * (int64_t)c256_eff;
    const int32_t bri      = (int32_t)(b256 & 255LL);
    const int32_t bq       = (int32_t)((b256 - (int64_t)bri) >> 8);
    const float   br       = (float)bri * (1.0f / 256.0f);
    const float   sc       = x_sc * hdr->unit_f32;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const int8_t *wr = w_s8 + (size_t)r * n_cols;
        int32_t acc = 0;
        for (uint32_t k = 0u; k < n_cols; k++) {
            acc += (int32_t)wr[k] * (int32_t)x_q[k];
        }
        y_out[r] = (((float)(acc - bq) - br) * sc) * qvk_ref_f16_to_f32(srow_f16[r]);
    }
    qvk_ref_fwht_inplace(y_out, n_rows, hdr->rot_out);
    qvk_ref_apply_signs(y_out, out_signs, n_rows);
}

static void qvk_ref_matvec_fp32(const int8_t *w_s8, uint32_t n_rows, uint32_t n_cols,
                                const float *x_f32, const q4_fitq_mat_hdr_t *hdr,
                                const uint16_t *srow_f16, const uint8_t *out_signs,
                                float *y_out) {
    const int32_t c256_eff = (hdr->code_id == FITQ_CODE_T4) ? hdr->c256 : (hdr->c256 - 32768);
    const double  c_bias   = (double)c256_eff * (1.0 / 256.0);
    double x_sum = 0.0;
    for (uint32_t k = 0u; k < n_cols; k++) x_sum += (double)x_f32[k];
    const double row_bias = c_bias * x_sum;
    for (uint32_t r = 0u; r < n_rows; r++) {
        const int8_t *wr = w_s8 + (size_t)r * n_cols;
        double acc = 0.0;
        for (uint32_t k = 0u; k < n_cols; k++) {
            acc += (double)wr[k] * (double)x_f32[k];
        }
        y_out[r] = (float)((acc - row_bias) * (double)hdr->unit_f32 * (double)qvk_ref_f16_to_f32(srow_f16[r]));
    }
    qvk_ref_fwht_inplace(y_out, n_rows, hdr->rot_out);
    qvk_ref_apply_signs(y_out, out_signs, n_rows);
}

int q4_tier2_gpu_vk_cpu_ref_fitq_expert(const q4_expert_desc_t *ed,
                                        const uint8_t *weights_ptr,
                                        const float *x_moe_host,
                                        uint32_t s_tok,
                                        const uint16_t *tok_ids,
                                        const float *router_w,
                                        uint32_t m_cnt,
                                        float *accum_i8,
                                        float *accum_fp32,
                                        float *accum_hyb) {
    if (!ed || !weights_ptr || !x_moe_host || !tok_ids || !router_w || m_cnt == 0u ||
        ed->layout_mode != Q4_LAYOUT_HVX_FITQ32 ||
        ed->gate_off >= ed->total_bytes || ed->up_off >= ed->total_bytes || ed->down_off >= ed->total_bytes) {
        return -1;
    }
    const uint8_t *gb = weights_ptr + ed->gate_off;
    const uint8_t *ub = weights_ptr + ed->up_off;
    const uint8_t *db = weights_ptr + ed->down_off;
    q4_fitq_mat_hdr_t hg, hu, hd;
    if (qvk_ref_read_hdr(gb, ed->total_bytes - ed->gate_off, 512u, 2048u, &hg) != 0 ||
        qvk_ref_read_hdr(ub, ed->total_bytes - ed->up_off,   512u, 2048u, &hu) != 0 ||
        qvk_ref_read_hdr(db, ed->total_bytes - ed->down_off, 2048u, 512u, &hd) != 0) {
        return -2;
    }

    int8_t *wg = (int8_t *)malloc(512u * 2048u);
    int8_t *wu = (int8_t *)malloc(512u * 2048u);
    int8_t *wd = (int8_t *)malloc(2048u * 512u);
    if (!wg || !wu || !wd) {
        free(wg); free(wu); free(wd);
        return -3;
    }
    qvk_ref_decode_mat_s8(gb, &hg, wg);
    qvk_ref_decode_mat_s8(ub, &hu, wu);
    qvk_ref_decode_mat_s8(db, &hd, wd);

    const uint16_t *gsr = (const uint16_t *)(const void *)(gb + hg.srow_off);
    const uint16_t *usr = (const uint16_t *)(const void *)(ub + hu.srow_off);
    const uint16_t *dsr = (const uint16_t *)(const void *)(db + hd.srow_off);
    const uint8_t  *gis = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (gb + hg.insign_off)  : NULL;
    const uint8_t  *gos = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (gb + hg.outsign_off) : NULL;
    const uint8_t  *uis = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (ub + hu.insign_off)  : NULL;
    const uint8_t  *uos = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (ub + hu.outsign_off) : NULL;
    const uint8_t  *dis = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (db + hd.insign_off)  : NULL;
    const uint8_t  *dos = (hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (db + hd.outsign_off) : NULL;

    float  xg[2048], xu[2048], gv[512], uv[512], hv[512], yv[2048];
    int8_t qg[2048], qu[2048], qh[512];

    for (uint32_t m = 0u; m < m_cnt; m++) {
        const uint32_t tok = tok_ids[m];
        if (tok >= s_tok) continue;
        const float rw = router_w[m];
        const float *xin = x_moe_host + (size_t)tok * 2048u;

        memcpy(xg, xin, sizeof(xg));
        qvk_ref_apply_signs(xg, gis, 2048u);
        qvk_ref_fwht_inplace(xg, 2048u, hg.rot_in);

        memcpy(xu, xin, sizeof(xu));
        qvk_ref_apply_signs(xu, uis, 2048u);
        qvk_ref_fwht_inplace(xu, 2048u, hu.rot_in);

        if (accum_i8 || accum_hyb) {
            float scg = 0.0f, scu = 0.0f;
            int32_t sumg = 0, sumu = 0;
            qvk_ref_quant_i8(xg, 2048u, qg, &scg, &sumg);
            qvk_ref_quant_i8(xu, 2048u, qu, &scu, &sumu);
            qvk_ref_matvec_i8(wg, 512u, 2048u, qg, scg, sumg, &hg, gsr, gos, gv);
            qvk_ref_matvec_i8(wu, 512u, 2048u, qu, scu, sumu, &hu, usr, uos, uv);
            for (uint32_t i = 0u; i < 512u; i++) hv[i] = qvk_ref_silu(gv[i]) * uv[i];
            qvk_ref_apply_signs(hv, dis, 512u);
            qvk_ref_fwht_inplace(hv, 512u, hd.rot_in);

            if (accum_i8) {
                float sch = 0.0f;
                int32_t sumh = 0;
                qvk_ref_quant_i8(hv, 512u, qh, &sch, &sumh);
                qvk_ref_matvec_i8(wd, 2048u, 512u, qh, sch, sumh, &hd, dsr, dos, yv);
                float *dst = accum_i8 + (size_t)tok * 2048u;
                for (uint32_t i = 0u; i < 2048u; i++) dst[i] += yv[i] * rw;
            }
            if (accum_hyb) {
                qvk_ref_matvec_fp32(wd, 2048u, 512u, hv, &hd, dsr, dos, yv);
                float *dst = accum_hyb + (size_t)tok * 2048u;
                for (uint32_t i = 0u; i < 2048u; i++) dst[i] += yv[i] * rw;
            }
        }
        if (accum_fp32) {
            qvk_ref_matvec_fp32(wg, 512u, 2048u, xg, &hg, gsr, gos, gv);
            qvk_ref_matvec_fp32(wu, 512u, 2048u, xu, &hu, usr, uos, uv);
            for (uint32_t i = 0u; i < 512u; i++) hv[i] = qvk_ref_silu(gv[i]) * uv[i];
            qvk_ref_apply_signs(hv, dis, 512u);
            qvk_ref_fwht_inplace(hv, 512u, hd.rot_in);
            qvk_ref_matvec_fp32(wd, 2048u, 512u, hv, &hd, dsr, dos, yv);
            float *dst = accum_fp32 + (size_t)tok * 2048u;
            for (uint32_t i = 0u; i < 2048u; i++) dst[i] += yv[i] * rw;
        }
    }

    free(wg); free(wu); free(wd);
    return 0;
}

uint32_t q4_tier2_gpu_vk_pb_v2_pick_strip_m(uint32_t s_m, uint32_t *out_m_tier) {
    uint32_t tier, m_pad;
    if (s_m <= 16u)      { tier = 0u; m_pad = 16u; }
    else if (s_m <= 32u) { tier = 1u; m_pad = 32u; }
    else if (s_m <= 48u) { tier = 2u; m_pad = 48u; }
    else                 { tier = 3u; m_pad = 64u; }
    if (out_m_tier) *out_m_tier = tier;
    return m_pad;
}

uint32_t q4_tier2_gpu_vk_pb_v2_pick_split_m(uint32_t rem_m, bool prefer_balanced_k1024) {
    /* #1381 W4B-1: For K_super<=1024 (mean nt=32.0), avoid splitting 65..80 into 64 + slow
     * single-wave DBL_BUF=0 M16 tail; split 48 + (17..32) so both strips are DBL_BUF=1 multi-wave! */
    if (rem_m <= QVK_PB_STRIP_MAX_M) return rem_m;
    if (prefer_balanced_k1024 && rem_m <= (QVK_PB_STRIP_MAX_M + 16u)) return 48u;
    return QVK_PB_STRIP_MAX_M;
}

uint32_t q4_tier2_gpu_vk_pb_v2_target_hpm_bytes(uint64_t tile_heap_bytes, uint32_t min_bytes) {
    uint32_t target = min_bytes;
    if (tile_heap_bytes >= (uint64_t)(14u * 1024u * 1024u)) {
        target = QVK_PB_V2_HPM_13_75M;
    } else if (tile_heap_bytes >= (uint64_t)(12u * 1024u * 1024u + 256u * 1024u)) {
        target = QVK_PB_V2_HPM_12_00M;
    }
    if (target < min_bytes) target = min_bytes;
    return qvk_align4k(target);
}

int q4_tier2_gpu_vk_plan_pb_v2_slab(uint32_t slab_bytes, bool mode_int8,
                                    q4_vk_pb_v2_slab_plan_t *out) {
    if (!out) return -1;
    const uint32_t aligned_slab = slab_bytes & ~4095u;
    if (aligned_slab < 6u * 1024u * 1024u) return -1;

    memset(out, 0, sizeof(*out));
    out->slab_bytes   = aligned_slab;
    out->off_x_meta   = 0u;
    out->sz_x_meta    = 32768u; /* 4,096 vec2 entries (sum_xs_cols <= 4096) */
    out->off_h_meta   = 32768u;
    out->sz_h_meta    = 32768u; /* 4,096 vec2 entries (sum_strip_cols <= 4096) */
    out->meta_end     = 65536u;
    out->x_elem_bytes = mode_int8 ? 1u : 2u;
    out->c_elem_bytes = mode_int8 ? 4u : 2u;
    out->max_strips   = QVK_PB_V2_MAX_STRIPS;
    out->max_xslots   = QVK_PB_V2_MAX_XSLOTS;
    out->mode_int8    = mode_int8;

    /* Place y_pair at the TOP of the slab, aliasing H^T (100% disjoint: H^T dies after Stage 3,
     * y_pair is written only in Stage 4a!). Use 2 MiB (256 pairs) when INT8 runs on < 11 MiB slab. */
    out->y_pair_cap_pairs = (mode_int8 && aligned_slab < 11u * 1024u * 1024u) ? 256u : 512u;
    out->sz_y_pair        = out->y_pair_cap_pairs * QVK_DIM * (uint32_t)sizeof(float);
    if (out->meta_end + out->sz_y_pair + 1024u * 1024u > aligned_slab) return -2;
    out->off_y_pair = aligned_slab - out->sz_y_pair;
    return 0;
}

bool q4_tier2_gpu_vk_pb_v2_subbatch_fits(const q4_vk_pb_v2_slab_plan_t *plan,
                                         uint32_t sum_xs_cols,
                                         uint32_t sum_strip_cols,
                                         uint32_t *out_off_x_t,
                                         uint32_t *out_off_c_gu_t,
                                         uint32_t *out_off_h_t,
                                         uint32_t *out_off_c_dn_t) {
    if (!plan || plan->slab_bytes == 0u ||
        sum_xs_cols == 0u || sum_strip_cols == 0u ||
        (sum_xs_cols & 15u) != 0u || (sum_strip_cols & 15u) != 0u ||
        sum_xs_cols > 4096u || sum_strip_cols > 4096u) {
        return false;
    }
    const uint64_t sz_x_t    = (uint64_t)sum_xs_cols    * (uint64_t)QVK_DIM * (uint64_t)plan->x_elem_bytes;
    const uint64_t sz_c_gu_t = (uint64_t)sum_strip_cols * 1024ULL           * (uint64_t)plan->c_elem_bytes;
    const uint64_t sz_h_t    = (uint64_t)sum_strip_cols * 512ULL            * (uint64_t)plan->x_elem_bytes;
    const uint64_t sz_c_dn_t = (uint64_t)sum_strip_cols * (uint64_t)QVK_DIM * (uint64_t)plan->c_elem_bytes;

    const uint64_t phase_a_end = (uint64_t)plan->meta_end + sz_x_t + sz_c_gu_t;
    const uint64_t phase_b_end = (uint64_t)plan->meta_end + sz_c_dn_t;

    /* 3 strict disjointness invariants:
     *   1. Stage 0..2: [meta_end .. X^T .. C_gu^T) disjoint from top-anchored H^T
     *   2. Stage 3:    [meta_end .. C_down^T)      disjoint from top-anchored H^T
     *   3. Stage 4:    [meta_end .. C_down^T)      disjoint from top-anchored y_pair (H^T dead!) */
    if (phase_a_end + sz_h_t > (uint64_t)plan->slab_bytes) return false;
    if (phase_b_end + sz_h_t > (uint64_t)plan->slab_bytes) return false;
    if (phase_b_end > (uint64_t)plan->off_y_pair)          return false;

    if (out_off_x_t)    *out_off_x_t    = plan->meta_end;
    if (out_off_c_gu_t) *out_off_c_gu_t = plan->meta_end + (uint32_t)sz_x_t;
    if (out_off_h_t)    *out_off_h_t    = plan->slab_bytes - (uint32_t)sz_h_t;
    if (out_off_c_dn_t) *out_off_c_dn_t = plan->meta_end;
    return true;
}

bool q4_tier2_gpu_vk_pb_v2_dyn_ypair_plan(const q4_vk_pb_v2_slab_plan_t *plan,
                                          uint32_t sum_strip_cols,
                                          uint32_t sb_pairs,
                                          uint32_t *out_off_ypair,
                                          uint32_t *out_cap_pairs) {
    /* #1381 W4B-1: During Stage 4, H^T at slab top is dead, so ALL of [phase_b_end .. slab_bytes)
     * is free for y_pair! Expanding y_pair dynamically collapses multi-chunk Stage-4 reduces
     * into 1 single down_epi + 1 single reduce_y_active (2-3x fewer barriers & y_gpu DDR RMW!). */
    if (!plan) return false;
    if (out_off_ypair) *out_off_ypair = plan->off_y_pair;
    if (out_cap_pairs) *out_cap_pairs = plan->y_pair_cap_pairs;
    if (plan->slab_bytes == 0u || sum_strip_cols == 0u) return false;
    const uint64_t sz_c_dn_t   = (uint64_t)sum_strip_cols * (uint64_t)QVK_DIM * (uint64_t)plan->c_elem_bytes;
    const uint64_t phase_b_end = (uint64_t)plan->meta_end + sz_c_dn_t;
    if (phase_b_end >= (uint64_t)plan->slab_bytes) return false;
    const uint64_t pair_bytes  = (uint64_t)QVK_DIM * sizeof(float); /* 8192 B (4 KiB aligned) */
    const uint64_t free_bytes  = (uint64_t)plan->slab_bytes - phase_b_end;
    uint32_t cap = (uint32_t)(free_bytes / pair_bytes);
    if (cap > QVK_PB_V2_MAX_SB_PAIRS) cap = QVK_PB_V2_MAX_SB_PAIRS;
    if (cap < plan->y_pair_cap_pairs) return false;
    const uint32_t use_pairs = (sb_pairs > 0u && sb_pairs <= cap) ? sb_pairs : cap;
    const uint64_t sz_yp     = (uint64_t)use_pairs * pair_bytes;
    if (sz_yp > free_bytes) return false;
    const uint32_t off = (uint32_t)((uint64_t)plan->slab_bytes - sz_yp);
    if ((uint64_t)off < phase_b_end) return false;
    if (out_off_ypair) *out_off_ypair = off;
    if (out_cap_pairs) *out_cap_pairs = use_pairs;
    return true;
}

void q4_tier2_gpu_vk_sort_pb_jobs(q4_pass_b_gpu_expert_t *jobs, uint32_t n_jobs) {
    if (!jobs || n_jobs <= 1u) return;
    /* Deterministic insertion sort: descending csr_cnt (pure M64/M48/M32/M16 sub-batches!),
     * tie-break ascending expert_id. */
    for (uint32_t i = 1u; i < n_jobs; i++) {
        q4_pass_b_gpu_expert_t key = jobs[i];
        uint32_t j = i;
        while (j > 0u) {
            const q4_pass_b_gpu_expert_t *prev = &jobs[j - 1u];
            if (prev->csr_cnt > key.csr_cnt ||
                (prev->csr_cnt == key.csr_cnt && prev->expert_id <= key.expert_id)) {
                break;
            }
            jobs[j] = jobs[j - 1u];
            j--;
        }
        jobs[j] = key;
    }
}

uint32_t q4_tier2_gpu_vk_pb_shader_count(void) {
    return Q4_VK_PB_SPIRV_COUNT;
}

int q4_tier2_gpu_vk_verify_pb_spirv(uint32_t *out_total_bytes) {
    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < Q4_VK_PB_SPIRV_COUNT; i++) {
        const q4_vk_pb_spv_entry_t *e = &q4_vk_pb_spv_table[i];
        if (!e->name || !e->words || e->bytes < 20u || (e->bytes & 3u) != 0u) return -1;
        if (e->words[0] != 0x07230203u) return -2; /* SPIR-V magic */
        if (e->words[1] < 0x00010600u)  return -3; /* SPIR-V 1.6 required */
        tot += (uint32_t)e->bytes;
    }
    if (out_total_bytes) *out_total_bytes = tot;
    return 0;
}

int q4_tier2_gpu_vk_audit_pb_abi_sizes(void) {
    if (sizeof(qvk_pb_push_t)       != 64u)  return -1;
    if (sizeof(qvk_pb_xslot_desc_t) != 32u)  return -2;
    if (sizeof(qvk_pb_gemm_task_t)  != 32u)  return -3;
    if (sizeof(qvk_pb_strip_meta_t) != 144u) return -4;
    if (offsetof(qvk_pb_push_t, param0)            != 40u)  return -5;
    if (offsetof(qvk_pb_xslot_desc_t, x_base_f16)  != 24u)  return -6;
    if (offsetof(qvk_pb_gemm_task_t, c_base_f16)   != 12u)  return -7;
    if (offsetof(qvk_pb_strip_meta_t, g_cbase_f16) != 64u)  return -8;
    if (offsetof(qvk_pb_strip_meta_t, m_cnt)       != 96u)  return -9;
    if (offsetof(qvk_pb_strip_meta_t, d_c256_eff)  != 128u) return -10;
    if (offsetof(qvk_pb_strip_meta_t, strip_m)     != 132u) return -11;
    return 0;
}

/* #1413 (llama.cpp#35275): Exact Pass-B MoE GFLOPs for `strip_cols` padded token-expert columns
 * (gate + up + down = 3 * 2 * D * inter_dim FLOPs/col = 6.291456 MFLOP/col at D=2048, inter=512). */
double q4_tier2_gpu_vk_pb_gflop_for_cols(uint32_t strip_cols, uint32_t inter_dim) {
    const uint32_t idim = (inter_dim > 0u) ? inter_dim : 512u;
    return (double)strip_cols * 6.0 * (double)QVK_DIM * (double)idim * 1e-9;
}

/* #1413/#1419 (llama.cpp#35275): Max 16-aligned padded strip columns per vkQueueSubmit staying strictly
 * under Q4_VK_PB_TDR_MAX_SUBMIT_GFLOP (64.0 GFLOP) to prevent Adreno ~2s KGSL TDR DeviceLost on giant
 * batches while keeping normal K_super=1024/2048 layers at 1 submit/layer (~22 ms on Adreno 840). */
uint32_t q4_tier2_gpu_vk_pb_max_submit_cols(uint32_t inter_dim) {
    const uint32_t idim = (inter_dim > 0u) ? inter_dim : 512u;
    const double flops_per_col = 6.0 * (double)QVK_DIM * (double)idim;
    const double budget_flops  = (Q4_VK_PB_TDR_MAX_SUBMIT_GFLOP - 0.05) * 1e9;
    uint32_t cols = (flops_per_col > 0.0) ? (uint32_t)(budget_flops / flops_per_col) : 64u;
    cols &= ~15u;
    if (cols < QVK_PB_STRIP_MAX_M) cols = QVK_PB_STRIP_MAX_M;
    return cols;
}

/* ============================================================================
 * #1689 P3-PackedB (#34616): Packed-B [tile_n][K/32][32][16] Activation Layout
 *   - Bijective re-tiling of B[K, strip_m] (strip_m in {16, 32, 48, 64}, K % 32 == 0):
 *       tile_n = col >> 4, kt = row >> 5, r_in = row & 31, c_in = col & 15
 *       byte_off = ((tile_n * K + row) * 16) + c_in
 *   - Eliminates strip_m-strided bank conflicts across M32/M48/M64 CoopMat waves:
 *     every coopMatLoad(mB, ..., stride=16u) reads contiguous 512 B (32x16 INT8) blocks
 *     with 0 B HPM delta and bit-exact cos = 1.000000 across all M16/M32/M48/M64!
 * ============================================================================ */
size_t q4_tier2_gpu_vk_pb_packed_b_byte_off(uint32_t row, uint32_t col, uint32_t k_elems) {
    const size_t tile_n = (size_t)(col >> 4u);
    const size_t c_in   = (size_t)(col & 15u);
    return (tile_n * (size_t)k_elems + (size_t)row) * 16u + c_in;
}

int q4_tier2_gpu_vk_pb_packed_b_ref_gemm(const int8_t *a_64xk,
                                         const int8_t *b_packed,
                                         uint32_t m_rows,
                                         uint32_t strip_m,
                                         uint32_t k_elems,
                                         int32_t *out_c_mxn) {
    if (!a_64xk || !b_packed || !out_c_mxn) return -1;
    if (m_rows == 0u || strip_m == 0u || (strip_m & 15u) != 0u ||
        k_elems == 0u || (k_elems & 31u) != 0u) {
        return -1;
    }
    const uint32_t n_tiles  = strip_m >> 4u;
    const uint32_t n_ktiles = k_elems >> 5u;
    for (uint32_t r = 0u; r < m_rows; r++) {
        const int8_t *arow = a_64xk + (size_t)r * (size_t)k_elems;
        int32_t      *crow = out_c_mxn + (size_t)r * (size_t)strip_m;
        for (uint32_t sg = 0u; sg < n_tiles; sg++) {
            int32_t acc[16];
            memset(acc, 0, sizeof(acc));
            /* Mirror vk_pb_coop_gemm_i8.comp exact tile walk:
             *   x_off_u32 = sg * (n_ktiles << 7), +128 u32 (512 B) per kt, stride=16 B/row. */
            const int8_t *b_sg = b_packed + (size_t)sg * (size_t)n_ktiles * 512u;
            for (uint32_t kt = 0u; kt < n_ktiles; kt++) {
                const int8_t *a_blk = arow + (size_t)kt * 32u;
                const int8_t *b_blk = b_sg + (size_t)kt * 512u;
                for (uint32_t kk = 0u; kk < 32u; kk++) {
                    const int32_t av = (int32_t)a_blk[kk];
                    const int8_t *br = b_blk + (size_t)kk * 16u;
                    for (uint32_t c = 0u; c < 16u; c++) {
                        acc[c] += av * (int32_t)br[c];
                    }
                }
            }
            memcpy(crow + (size_t)sg * 16u, acc, sizeof(acc));
        }
    }
    return 0;
}

/* #1689 P3 (#33390): Pure C runtime extension-list probe for VK_QCOM_cooperative_matrix_conversion */
bool q4_tier2_gpu_vk_probe_coop_mat_conv_ext(const char *const *ext_names, uint32_t n_exts) {
    if (!ext_names || n_exts == 0u) return false;
    for (uint32_t i = 0u; i < n_exts; i++) {
        if (ext_names[i] && strcmp(ext_names[i], "VK_QCOM_cooperative_matrix_conversion") == 0) {
            return true;
        }
    }
    return false;
}

/* #1689 P3 (Anemll v0.2.1): Live Adaptive Thermal GPU-Ratio Shedding based on gpu_ms / npu_ms */
void q4_vk_thermal_gpu_ratio_init(q4_vk_thermal_gpu_ratio_t *st,
                                  uint32_t init_frac_pct,
                                  uint32_t max_frac_pct) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    if (max_frac_pct == 0u) max_frac_pct = 55u;
    if (max_frac_pct > 70u) max_frac_pct = 70u;
    if (init_frac_pct > max_frac_pct) init_frac_pct = max_frac_pct;
    st->cur_frac_pct        = init_frac_pct;
    st->max_frac_pct        = max_frac_pct;
    st->min_active_frac_pct = 8u;
    st->ema_ratio           = 1.0;
    st->target_ratio        = 1.05;
    st->recover_ratio       = 0.85;
}

uint32_t q4_vk_thermal_gpu_ratio_observe(q4_vk_thermal_gpu_ratio_t *st,
                                         double gpu_ms,
                                         double npu_ms,
                                         int thermal_status) {
    if (!st) return 0u;
    st->updates++;

    /* Critical thermal (>=3 = SEVERE/CRITICAL) -> immediate safe shed to 0% GPU share */
    if (thermal_status >= 3) {
        if (st->cur_frac_pct > 0u) st->shed_events++;
        st->cur_frac_pct = 0u;
        st->cool_streak  = 0u;
        return 0u;
    }

    double ratio = st->ema_ratio;
    if (npu_ms > 0.05 && gpu_ms >= 0.0) {
        double raw = gpu_ms / npu_ms;
        if (raw < 0.05) raw = 0.05;
        if (raw > 4.0)  raw = 4.0;
        ratio = (st->updates == 1u) ? raw : (0.50 * st->ema_ratio + 0.50 * raw);
        st->ema_ratio = ratio;
    }

    /* Shed when Adreno falls behind NPU (ratio > target_ratio) or MODERATE thermal throttle (status == 2) */
    if (thermal_status >= 2 || ratio > st->target_ratio) {
        st->cool_streak = 0u;
        if (st->cur_frac_pct > 0u) {
            double scale = (ratio > st->target_ratio) ? (st->target_ratio / ratio) : 0.75;
            if (thermal_status >= 2 && scale > 0.75) scale = 0.75;
            if (scale < 0.50) scale = 0.50;
            uint32_t next = (uint32_t)((double)st->cur_frac_pct * scale);
            if (next >= st->cur_frac_pct && st->cur_frac_pct > 0u) {
                next = (st->cur_frac_pct > 4u) ? (st->cur_frac_pct - 4u) : 0u;
            }
            if (next < st->min_active_frac_pct) next = 0u;
            st->cur_frac_pct = next;
            st->shed_events++;
        }
        return st->cur_frac_pct;
    }

    /* Gentle thermal recovery once Adreno runs comfortably faster than NPU & cool (thermal <= 1) */
    if (thermal_status <= 1 && ratio < st->recover_ratio && st->cur_frac_pct < st->max_frac_pct) {
        st->cool_streak++;
        if (st->cool_streak >= 2u) {
            uint32_t next = (st->cur_frac_pct == 0u)
                          ? st->min_active_frac_pct
                          : (st->cur_frac_pct + 4u);
            if (next > st->max_frac_pct) next = st->max_frac_pct;
            st->cur_frac_pct = next;
            st->recover_events++;
            st->cool_streak = 0u;
        }
    } else {
        st->cool_streak = 0u;
    }
    return st->cur_frac_pct;
}

/* #1413 (llama.cpp#30821): Audit a single SPIR-V binary for Adreno 840 miscompile hazards:
 *   - ZERO GLSL.std.450 PackSnorm4x8/PackUnorm4x8/UnpackSnorm4x8/UnpackUnorm4x8 (ops 54/55/63/64;
 *     note: 16-bit FP16 PackHalf2x16=58 and UnpackHalf2x16=62 are safe standard FP16 instructions)
 *   - ZERO OpTypeVector of 8-bit int (u8vec4/i8vec4) and ZERO OpBitcast targeting 8-bit types
 *   - ZERO 8-bit storage capabilities (StorageBuffer8BitAccess=4448, UniformAndStorageBuffer8BitAccess=4449,
 *     StoragePushConstant8=4450). Scalar Int8 is permitted solely for coopmat<int8_t> loaded from uint32[]. */
static int qvk_audit_spirv_module_no_8bit_pack(const uint32_t *words, size_t bytes, uint32_t *io_bad_ops) {
    if (!words || bytes < 20u || (bytes & 3u) != 0u) return -1;
    const size_t nwords = bytes >> 2;
    if (words[0] != 0x07230203u) return -2;

    uint32_t ext450_id = 0u;
    uint32_t i8_ids[32];
    uint32_t n_i8_ids = 0u;
    uint32_t bad = 0u;

    size_t i = 5u;
    while (i < nwords) {
        const uint32_t w  = words[i];
        const uint32_t op = w & 0xFFFFu;
        const uint32_t wc = w >> 16;
        if (wc == 0u || i + (size_t)wc > nwords) return -3;

        if (op == 11u && wc >= 5u) { /* OpExtInstImport "GLSL.std.450" */
            if (words[i + 2u] == 0x4c534c47u &&
                words[i + 3u] == 0x6474732eu &&
                words[i + 4u] == 0x3035342eu) {
                ext450_id = words[i + 1u];
            }
        } else if (op == 17u && wc >= 2u) { /* OpCapability */
            const uint32_t cap = words[i + 1u];
            if (cap == 4448u || cap == 4449u || cap == 4450u) bad++;
        } else if (op == 21u && wc >= 3u) { /* OpTypeInt */
            if (words[i + 2u] == 8u && n_i8_ids < 32u) {
                i8_ids[n_i8_ids++] = words[i + 1u];
            }
        } else if (op == 23u && wc >= 4u) { /* OpTypeVector */
            const uint32_t comp_ty = words[i + 2u];
            for (uint32_t k = 0u; k < n_i8_ids; k++) {
                if (i8_ids[k] == comp_ty) { bad++; break; }
            }
        } else if (op == 12u && wc >= 5u) { /* OpExtInst */
            if (ext450_id != 0u && words[i + 3u] == ext450_id) {
                const uint32_t ext_op = words[i + 4u];
                if (ext_op == 54u || ext_op == 55u || ext_op == 63u || ext_op == 64u) bad++;
            }
        } else if (op == 124u && wc >= 4u) { /* OpBitcast */
            const uint32_t dst_ty = words[i + 1u];
            for (uint32_t k = 0u; k < n_i8_ids; k++) {
                if (i8_ids[k] == dst_ty) { bad++; break; }
            }
        }
        i += (size_t)wc;
    }
    if (io_bad_ops) *io_bad_ops += bad;
    return (bad == 0u) ? 0 : -4;
}

int q4_tier2_gpu_vk_audit_spirv_module_no_8bit_pack(const uint32_t *words,
                                                    size_t bytes,
                                                    uint32_t *out_bad_ops) {
    uint32_t bad = 0u;
    int rc = qvk_audit_spirv_module_no_8bit_pack(words, bytes, &bad);
    if (out_bad_ops) *out_bad_ops = bad;
    return rc;
}

int q4_tier2_gpu_vk_audit_all_spirv_no_8bit_pack(uint32_t *out_modules_checked,
                                                 uint32_t *out_bad_ops) {
    uint32_t checked = 0u;
    uint32_t bad_ops = 0u;
    int first_err = 0;

    for (uint32_t i = 0u; i < Q4_VK_FITQ_SPIRV_COUNT; i++) {
        const q4_vk_spv_entry_t *e = &q4_vk_fitq_spv_table[i];
        int rc = qvk_audit_spirv_module_no_8bit_pack(e->words, e->bytes, &bad_ops);
        checked++;
        if (rc != 0 && first_err == 0) first_err = rc;
    }
    for (uint32_t i = 0u; i < Q4_VK_PB_SPIRV_COUNT; i++) {
        const q4_vk_pb_spv_entry_t *e = &q4_vk_pb_spv_table[i];
        int rc = qvk_audit_spirv_module_no_8bit_pack(e->words, e->bytes, &bad_ops);
        checked++;
        if (rc != 0 && first_err == 0) first_err = rc;
    }
    if (out_modules_checked) *out_modules_checked = checked;
    if (out_bad_ops)         *out_bad_ops         = bad_ops;
    return (first_err == 0 && bad_ops == 0u) ? 0 : (first_err ? first_err : -4);
}

/* #1316: Deterministic 1-strip M16 t2 (64x16x32) SINT8 CoopMat live silicon self-test helpers.
 * Guardrail G7 (#1283) uses Adreno 840v2's byte-stride convention on uint32[] CoopMat loads.
 * Running this <0.5 ms check once at Vulkan init catches any stride/layout change on future
 * Adreno 845/850+ drivers and fails closed cleanly to Khronos spec-exact v2-FP16! */
static inline uint32_t qvk_selftest_next_u32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    *st = x;
    return x;
}

void q4_tier2_gpu_vk_i8_selftest_build_inputs(float *x_16x2048,
                                              uint32_t *t2_tiles_2x512,
                                              int32_t *c_ref_64x16) {
    if (!x_16x2048 || !t2_tiles_2x512 || !c_ref_64x16) return;
    memset(x_16x2048, 0, 16u * QVK_DIM * sizeof(float));

    uint32_t rng = 0x51438450u;
    int8_t qx[16][32];
    for (uint32_t c = 0u; c < 16u; c++) {
        float *row = x_16x2048 + (size_t)c * QVK_DIM;
        for (uint32_t k = 0u; k < 32u; k++) {
            int32_t mag = (int32_t)(qvk_selftest_next_u32(&rng) % 109u) + 7; /* 7..115 */
            int32_t val = (qvk_selftest_next_u32(&rng) & 1u) ? -mag : mag;
            row[k] = (float)val;
        }
        /* Pin exact amax = 127.0f at k=32 -> inv=1.0f exact -> 0-ULP CPU==GPU int8 quantization! */
        row[32u] = (c & 1u) ? -127.0f : 127.0f;

        int8_t q_full[QVK_DIM];
        float sc = 0.0f;
        int32_t xsum = 0;
        qvk_ref_quant_i8(row, QVK_DIM, q_full, &sc, &xsum);
        memcpy(qx[c], q_full, 32u);
    }

    for (uint32_t i = 0u; i < 1024u; i++) {
        t2_tiles_2x512[i] = qvk_selftest_next_u32(&rng);
    }

    uint8_t u8_tmp[256];
    int8_t  s8_t0[256], s8_t1[256];
    for (uint32_t lane = 0u; lane < 32u; lane++) {
        (void)fitq_decode_tile32_lane(t2_tiles_2x512 + 0u,   lane, FITQ_CODE_T2, u8_tmp, s8_t0);
        (void)fitq_decode_tile32_lane(t2_tiles_2x512 + 512u, lane, FITQ_CODE_T2, u8_tmp, s8_t1);
        for (uint32_t r = 0u; r < 2u; r++) {
            const uint32_t sw = r * 32u + lane; /* exact vk_pb_coop_gemm_i8 M16 tile_x=0 row_loc */
            const int8_t *w0 = s8_t0 + r * 16u;
            const int8_t *w1 = s8_t1 + r * 16u;
            for (uint32_t c = 0u; c < 16u; c++) {
                int32_t acc = 0;
                for (uint32_t k = 0u; k < 16u; k++) acc += (int32_t)w0[k] * (int32_t)qx[c][k];
                for (uint32_t k = 0u; k < 16u; k++) acc += (int32_t)w1[k] * (int32_t)qx[c][16u + k];
                c_ref_64x16[sw * 16u + c] = acc;
            }
        }
    }
}

bool q4_tier2_gpu_vk_i8_selftest_eval(const int32_t *gpu_c,
                                      const int32_t *cpu_ref,
                                      uint32_t n,
                                      double *out_cos,
                                      int32_t *out_max_diff) {
    if (out_cos)      *out_cos      = 0.0;
    if (out_max_diff) *out_max_diff = 0;
    if (!gpu_c || !cpu_ref || n == 0u) return false;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int32_t max_d = 0;
    for (uint32_t i = 0u; i < n; i++) {
        const double a = (double)gpu_c[i];
        const double b = (double)cpu_ref[i];
        dot += a * b;
        na  += a * a;
        nb  += b * b;
        int64_t diff = (int64_t)gpu_c[i] - (int64_t)cpu_ref[i];
        if (diff < 0) diff = -diff;
        if (diff > (int64_t)INT32_MAX) diff = (int64_t)INT32_MAX;
        if ((int32_t)diff > max_d) max_d = (int32_t)diff;
    }
    const double cos_v = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    if (out_cos)      *out_cos      = cos_v;
    if (out_max_diff) *out_max_diff = max_d;
    return (na > 0.0 && nb > 0.0 && isfinite(cos_v) && cos_v >= 0.9999);
}

void q4_tier2_gpu_vk_i8_selftest_resolve(bool requested_i8,
                                         bool selftest_ok,
                                         bool has_fp16,
                                         bool *out_use_int8,
                                         bool *out_use_coop) {
    if (requested_i8 && selftest_ok) {
        if (out_use_int8) *out_use_int8 = true;
        if (out_use_coop) *out_use_coop = true;
    } else if (has_fp16) {
        if (out_use_int8) *out_use_int8 = false;
        if (out_use_coop) *out_use_coop = true;
    } else {
        if (out_use_int8) *out_use_int8 = false;
        if (out_use_coop) *out_use_coop = false;
    }
}

/* ============================================================================
 * #1693 (Strata#8193): Disk-Persisted VkPipelineCache Validation & Atomic I/O
 *   - Strict VkPipelineCacheHeaderVersionOne validation (headerSize, version=1,
 *     vendorID, deviceID, pipelineCacheUUID[16]). Corrupt/stale files cleanly
 *     rejected & overwritten without ever failing GPU initialization!
 *   - Atomic write-tmp + rename; non-fatal if directory is unwritable.
 * ============================================================================ */
static inline uint32_t qvk_read_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static bool qvk_str_eq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        unsigned char ca = (unsigned char)*a++;
        unsigned char cb = (unsigned char)*b++;
        if (ca >= 'A' && ca <= 'Z') ca = (unsigned char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = (unsigned char)(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return *a == '\0' && *b == '\0';
}

bool q4_vk_pipeline_cache_hdr_valid(const uint8_t *buf, size_t len,
                                    uint32_t expected_vendor_id,
                                    uint32_t expected_device_id,
                                    const uint8_t expected_uuid[16]) {
    if (!buf || len < (size_t)Q4_VK_PIPELINE_CACHE_HDR_MIN) return false;
    const uint32_t hdr_size = qvk_read_le32(buf + 0u);
    const uint32_t hdr_ver  = qvk_read_le32(buf + 4u);
    const uint32_t vendor   = qvk_read_le32(buf + 8u);
    const uint32_t device   = qvk_read_le32(buf + 12u);
    if (hdr_size < Q4_VK_PIPELINE_CACHE_HDR_MIN || (size_t)hdr_size > len) return false;
    if (hdr_ver != 1u) return false; /* VK_PIPELINE_CACHE_HEADER_VERSION_ONE */
    if (expected_vendor_id != 0u && vendor != expected_vendor_id) return false;
    if (expected_device_id != 0u && device != expected_device_id) return false;
    if (expected_uuid != NULL && memcmp(buf + 16u, expected_uuid, 16u) != 0) return false;
    return true;
}

static bool qvk_is_world_tmp_root(const char *dir) {
    if (!dir || !dir[0]) return true;
    return strcmp(dir, "/tmp") == 0 ||
           strcmp(dir, "/tmp/") == 0 ||
           strcmp(dir, "/data/local/tmp") == 0 ||
           strcmp(dir, "/data/local/tmp/") == 0;
}

bool q4_vk_pipeline_cache_resolve_path(const char *env_override,
                                       const char *tmpdir,
                                       char *out_path,
                                       size_t out_cap) {
    if (!out_path || out_cap < 16u) return false;
    out_path[0] = '\0';
    if (env_override && env_override[0] != '\0') {
        if (qvk_str_eq_ci(env_override, "0") ||
            qvk_str_eq_ci(env_override, "off") ||
            qvk_str_eq_ci(env_override, "none") ||
            qvk_str_eq_ci(env_override, "disable") ||
            qvk_str_eq_ci(env_override, "false")) {
            return false;
        }
        size_t n = strlen(env_override);
        int wr;
        if (env_override[n - 1u] == '/') {
            wr = snprintf(out_path, out_cap, "%svk_pipeline_cache.bin", env_override);
        } else {
            wr = snprintf(out_path, out_cap, "%s", env_override);
        }
        return (wr > 0 && (size_t)wr < out_cap);
    }
    /* #129: Never default to world-writable /tmp or /data/local/tmp; require an explicit
     * app-private tmpdir (not the bare shared /tmp or /data/local/tmp root). */
    if (!tmpdir || tmpdir[0] == '\0' || qvk_is_world_tmp_root(tmpdir)) {
        return false;
    }
    size_t dn = strlen(tmpdir);
    int wr;
    if (dn > 0u && tmpdir[dn - 1u] == '/') {
        wr = snprintf(out_path, out_cap, "%sq4_vk_pipeline_cache.bin", tmpdir);
    } else {
        wr = snprintf(out_path, out_cap, "%s/q4_vk_pipeline_cache.bin", tmpdir);
    }
    return (wr > 0 && (size_t)wr < out_cap);
}

int q4_vk_pipeline_cache_load_file(const char *path,
                                   uint32_t expected_vendor_id,
                                   uint32_t expected_device_id,
                                   const uint8_t expected_uuid[16],
                                   uint8_t **out_data,
                                   size_t *out_len) {
    if (out_data) *out_data = NULL;
    if (out_len)  *out_len  = 0u;
    if (!path || !path[0] || !out_data || !out_len) return -1;

    int oflags = O_RDONLY;
#ifdef O_NOFOLLOW
    oflags |= O_NOFOLLOW;
#endif
    int fd = open(path, oflags);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_uid != getuid() || (st.st_mode & 0022) != 0 ||
        st.st_size < (off_t)Q4_VK_PIPELINE_CACHE_HDR_MIN ||
        st.st_size > (off_t)(64u * 1024u * 1024u)) {
        close(fd);
        return -1;
    }
    const size_t n = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) {
        close(fd);
        return -1;
    }
    size_t got = 0u;
    while (got < n) {
        ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            close(fd);
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    close(fd);
    if (got != n || !q4_vk_pipeline_cache_hdr_valid(buf, n,
                                                    expected_vendor_id,
                                                    expected_device_id,
                                                    expected_uuid)) {
        free(buf);
        return -1;
    }
    *out_data = buf;
    *out_len  = n;
    return 0;
}

static _Atomic uint64_t g_vk_pcache_tmp_seq = 0ULL;

int q4_vk_pipeline_cache_save_file_atomic(const char *path,
                                          const uint8_t *data,
                                          size_t len) {
    if (!path || !path[0] || !data ||
        len < (size_t)Q4_VK_PIPELINE_CACHE_HDR_MIN ||
        len > (size_t)(64u * 1024u * 1024u)) {
        return -1;
    }
    /* #129: Reject symlink targets directly, and use O_CREAT|O_EXCL|O_NOFOLLOW + unique nonce
     * on the temp file so pre-planted symlinks can NEVER be clobbered. */
    struct stat dst_st;
    if (lstat(path, &dst_st) == 0 && !S_ISREG(dst_st.st_mode)) {
        return -1;
    }
    char tmp_path[1024];
    int fd = -1;
    for (int attempt = 0; attempt < 32; attempt++) {
        uint64_t seq = atomic_fetch_add_explicit(&g_vk_pcache_tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
        int wr = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%lu.%llu",
                          path, (unsigned long)getpid(), (unsigned long long)seq);
        if (wr <= 0 || (size_t)wr >= sizeof(tmp_path)) return -1;

        int oflags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
        oflags |= O_NOFOLLOW;
#endif
        fd = open(tmp_path, oflags, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) return -1;
    }
    if (fd < 0) return -1;

    size_t written = 0u;
    while (written < len) {
        ssize_t r = write(fd, data + written, len - written);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            (void)unlink(tmp_path);
            return -1;
        }
        if (r == 0) {
            close(fd);
            (void)unlink(tmp_path);
            return -1;
        }
        written += (size_t)r;
    }
    if (fsync(fd) != 0 || close(fd) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    return 0;
}

/* #1693 P3: Verify a 256-tok Adreno Vulkan prefill stripe fits inside 18 MiB HPM budget */
bool q4_tier2_gpu_vk_stripe_hpm_fits(uint32_t stripe_toks,
                                     uint32_t top_k,
                                     uint32_t gpu_frac_pct,
                                     uint32_t vk_hpm_bytes,
                                     bool mode_int8) {
    if (stripe_toks == 0u || stripe_toks > 512u || top_k == 0u || top_k > 16u) return false;
    const uint32_t eff_hpm = (vk_hpm_bytes > 0u) ? vk_hpm_bytes : (18u * 1024u * 1024u);
    const uint32_t target  = q4_tier2_gpu_vk_pb_v2_target_hpm_bytes((uint64_t)eff_hpm, 9u * 1024u * 1024u);
    if (target == 0u) return false;
    q4_vk_pb_v2_slab_plan_t plan;
    if (q4_tier2_gpu_vk_plan_pb_v2_slab(target, mode_int8, &plan) != 0) return false;
    if (plan.slab_bytes > eff_hpm || plan.y_pair_cap_pairs == 0u) return false;

    const uint32_t frac      = (gpu_frac_pct > 100u) ? 100u : gpu_frac_pct;
    const uint32_t gpu_pairs = (stripe_toks * top_k * frac + 99u) / 100u;
    uint32_t sb_cols = (gpu_pairs < 64u) ? 64u : ((gpu_pairs > 256u) ? 256u : ((gpu_pairs + 15u) & ~15u));
    uint32_t ox = 0u, ogu = 0u, oh = 0u, odn = 0u;
    return q4_tier2_gpu_vk_pb_v2_subbatch_fits(&plan, sb_cols, sb_cols, &ox, &ogu, &oh, &odn);
}

/* ============================================================================
 * #1718 EG-B11 (llama.cpp#34784): Adreno 840 VK_QCOM_tile_memory_heap On-Chip
 * GMEM QSA FlashAttention — Pure-C Planner, Packers, CPU Reference & SPIR-V Audit
 * (Compiled on ALL platforms: Linux CPU, host-ref, and Android API 35 ARM64)
 * ========================================================================== */
static uint16_t qvk_ref_f32_to_f16(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16u) & 0x8000u;
    const uint32_t exp  = (x >> 23u) & 0xFFu;
    const uint32_t man  = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (man != 0u) return (uint16_t)(sign | 0x7E00u | (man >> 13u));
        return (uint16_t)(sign | 0x7C00u);
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        uint32_t m = man | 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half_b = 1u << (shift - 1u);
        uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_b || (rem == half_b && (q & 1u) != 0u)) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t rem = man & 0x1FFFu;
    uint32_t q   = man >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q++;
        if (q == 0x0400u) {
            q = 0u;
            e++;
            if (e >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10u) | q);
}

static inline int32_t qvk_qsa_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

uint32_t q4_tier2_gpu_vk_qsa_shader_count(void) {
    return Q4_VK_QSA_SPIRV_COUNT;
}

int q4_tier2_gpu_vk_verify_qsa_spirv(uint32_t *out_total_bytes) {
    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < Q4_VK_QSA_SPIRV_COUNT; i++) {
        const q4_vk_qsa_spv_entry_t *e = &q4_vk_qsa_spv_table[i];
        if (!e->name || !e->words || e->bytes < 20u || (e->bytes & 3u) != 0u) return -1;
        if (e->words[0] != 0x07230203u) return -2;
        if (e->words[1] < 0x00010500u)  return -3;
        tot += (uint32_t)e->bytes;
    }
    if (out_total_bytes) *out_total_bytes = tot;
    return 0;
}

static int qvk_audit_qsa_spv_guardrails_one(const uint32_t *words, size_t bytes, uint32_t *io_bad) {
    if (!words || bytes < 20u || (bytes & 3u) != 0u) return -1;
    if (words[0] != 0x07230203u) return -2;
    const size_t nwords = bytes >> 2u;
    uint32_t ext450_id = 0u;
    uint32_t bad = 0u;
    size_t i = 5u;
    while (i < nwords) {
        const uint32_t w  = words[i];
        const uint32_t op = w & 0xFFFFu;
        const uint32_t wc = w >> 16u;
        if (wc == 0u || i + (size_t)wc > nwords) return -3;
        if (op == 11u && wc >= 5u) { /* OpExtInstImport "GLSL.std.450" */
            if (words[i + 2u] == 0x4c534c47u &&
                words[i + 3u] == 0x6474732eu &&
                words[i + 4u] == 0x3035342eu) {
                ext450_id = words[i + 1u];
            }
        } else if (op == 17u && wc >= 2u) { /* OpCapability */
            const uint32_t cap = words[i + 1u];
            /* Guardrail G1: Zero Int8 (39), StorageBuffer8BitAccess (4448), UniformAndStorageBuffer8BitAccess (4449), WorkgroupStorage8Bit (4450) */
            if (cap == 39u || cap == 4448u || cap == 4449u || cap == 4450u) bad++;
        } else if (op == 21u && wc >= 3u) { /* OpTypeInt */
            if (words[i + 2u] == 8u) bad++;
        } else if (op == 12u && wc >= 5u) { /* OpExtInst */
            if (ext450_id != 0u && words[i + 3u] == ext450_id) {
                const uint32_t ext_op = words[i + 4u];
                /* Guardrail G1: Zero 8-bit PackSnorm4x8 (54), PackUnorm4x8 (55), UnpackSnorm4x8 (63), UnpackUnorm4x8 (64)
                 * (16-bit FP16 PackHalf2x16=58 & UnpackHalf2x16=62 are safe standard FP16 instructions!) */
                if (ext_op == 54u || ext_op == 55u || ext_op == 63u || ext_op == 64u) bad++;
            }
        } else if (op >= 349u && op <= 358u) {
            /* Guardrail G2: Zero OpGroupNonUniform{IAdd,FAdd,IMul,FMul,SMin,UMin,FMin,SMax,UMax,FMax} */
            bad++;
        }
        i += (size_t)wc;
    }
    if (io_bad) *io_bad += bad;
    return (bad == 0u) ? 0 : -4;
}

int q4_tier2_gpu_vk_audit_qsa_spirv_guardrails(uint32_t *out_modules_checked,
                                               uint32_t *out_bad_ops) {
    uint32_t checked = 0u;
    uint32_t bad_ops = 0u;
    int first_err = 0;
    for (uint32_t i = 0u; i < Q4_VK_QSA_SPIRV_COUNT; i++) {
        const q4_vk_qsa_spv_entry_t *e = &q4_vk_qsa_spv_table[i];
        int rc = qvk_audit_qsa_spv_guardrails_one(e->words, e->bytes, &bad_ops);
        checked++;
        if (rc != 0 && first_err == 0) first_err = rc;
    }
    if (out_modules_checked) *out_modules_checked = checked;
    if (out_bad_ops)         *out_bad_ops         = bad_ops;
    return (first_err == 0 && bad_ops == 0u) ? 0 : (first_err ? first_err : -4);
}

int q4_tier2_gpu_vk_qsa_plan_tile(uint32_t m_tokens,
                                  uint32_t n_kv,
                                  uint32_t slab_bytes,
                                  q4_vk_qsa_tile_plan_t *out) {
    if (!out || m_tokens == 0u || n_kv == 0u) return -1;
    memset(out, 0, sizeof(*out));
    const uint32_t eff_slab = (slab_bytes > 0u) ? slab_bytes : Q4_VK_QSA_DEFAULT_HPM_B;

    if (m_tokens <= Q4_VK_QSA_SPLITKV_MAX_M) {
        /* Decode / low-M Split-KV: partials live 100% inside on-chip GMEM tile slab */
        uint32_t target_sp = (m_tokens == 1u)
                           ? ((n_kv >= 2048u) ? 32u : ((n_kv >= 512u) ? 16u : 8u))
                           : ((m_tokens <= 4u) ? 16u : 8u);
        uint32_t max_by_nkv = (n_kv + 63u) / 64u;
        if (max_by_nkv < 1u) max_by_nkv = 1u;
        if (target_sp > max_by_nkv) target_sp = max_by_nkv;
        if (target_sp > Q4_VK_QSA_MAX_SPLITS) target_sp = Q4_VK_QSA_MAX_SPLITS;

        const uint32_t per_split_o  = m_tokens * Q4_QSA_HEADS_Q * Q4_QSA_HEAD_DIM * (uint32_t)sizeof(float);
        const uint32_t per_split_ml = m_tokens * Q4_QSA_HEADS_Q * 2u * (uint32_t)sizeof(float);
        while (target_sp > 1u) {
            uint32_t ob = qvk_align64(target_sp * per_split_o);
            uint32_t mb = qvk_align64(target_sp * per_split_ml);
            if ((uint64_t)ob + (uint64_t)mb <= (uint64_t)eff_slab) break;
            target_sp--;
        }
        const uint32_t ob = qvk_align64(target_sp * per_split_o);
        const uint32_t mb = qvk_align64(target_sp * per_split_ml);
        if ((uint64_t)ob + (uint64_t)mb > (uint64_t)eff_slab) return -2;

        out->use_splitkv      = true;
        out->n_splits         = target_sp;
        out->tile_kv          = n_kv;
        out->n_chunks         = 1u;
        out->kv_tile_bytes    = ob;
        out->aux_off_bytes    = ob;
        out->aux_bytes        = mb;
        out->total_tile_bytes = ob + mb;
        return 0;
    }

    /* Prefill (M > 8): Stage packed FP16 K+V chunk ONCE into on-chip GMEM (2048 B/KV-tok),
     * plus running (m, l) state when multi-chunk (N_kv > tile_kv). */
    const uint32_t ml_bytes = qvk_align64(m_tokens * Q4_QSA_HEADS_Q * 2u * (uint32_t)sizeof(float));
    static const uint32_t kCands[6] = { 4096u, 2048u, 1024u, 512u, 256u, 128u };
    uint32_t chosen_tkv = 0u;
    for (uint32_t ci = 0u; ci < 6u; ci++) {
        uint32_t tkv = kCands[ci];
        if (tkv > n_kv) tkv = n_kv;
        if (tkv == 0u) continue;
        const uint32_t kv_b = qvk_align64(tkv * Q4_QSA_HEADS_KV * Q4_QSA_HEAD_DIM * 2u * 2u);
        const uint32_t nc   = (n_kv + tkv - 1u) / tkv;
        const uint64_t need = (uint64_t)kv_b + ((nc > 1u) ? (uint64_t)ml_bytes : 0ULL);
        if (need <= (uint64_t)eff_slab) {
            chosen_tkv = tkv;
            break;
        }
    }
    if (chosen_tkv == 0u) return -3;

    const uint32_t kv_b = qvk_align64(chosen_tkv * Q4_QSA_HEADS_KV * Q4_QSA_HEAD_DIM * 2u * 2u);
    const uint32_t nc   = (n_kv + chosen_tkv - 1u) / chosen_tkv;
    out->use_splitkv      = false;
    out->n_splits         = 1u;
    out->tile_kv          = chosen_tkv;
    out->n_chunks         = nc;
    out->kv_tile_bytes    = kv_b;
    out->aux_off_bytes    = kv_b;
    out->aux_bytes        = (nc > 1u) ? ml_bytes : 0u;
    out->total_tile_bytes = kv_b + out->aux_bytes;
    return 0;
}

int q4_qsa_kv_pack_fp16(const float *k_f32,
                        const float *v_f32,
                        uint32_t n_kv,
                        uint16_t *k_f16,
                        uint16_t *v_f16) {
    if (!k_f32 || !v_f32 || !k_f16 || !v_f16 || n_kv == 0u) return -1;
    const size_t total = (size_t)n_kv * (size_t)Q4_QSA_HEADS_KV * (size_t)Q4_QSA_HEAD_DIM;
    for (size_t i = 0u; i < total; i++) {
        k_f16[i] = qvk_ref_f32_to_f16(k_f32[i]);
        v_f16[i] = qvk_ref_f32_to_f16(v_f32[i]);
    }
    return 0;
}

int q4_qsa_kv_pack_k8v4_g64(const float *k_f32,
                            const float *v_f32,
                            const float *v_center,
                            uint32_t n_kv,
                            int8_t *k_i8,
                            uint8_t *v_i4,
                            uint16_t *scales_f16) {
    if (!k_f32 || !v_f32 || !k_i8 || !v_i4 || !scales_f16 || n_kv == 0u) return -1;
    /* Exact 1:1 match with dsp/qsa_attn.c:562-592 (K=INT8 g=64, V=INT4 mid-riser g=64) */
    for (uint32_t t = 0u; t < n_kv; t++) {
        const float *kt = k_f32 + (size_t)t * 512u;
        const float *vt = v_f32 + (size_t)t * 512u;
        int8_t      *kd = k_i8  + (size_t)t * 512u;
        uint8_t     *vd = v_i4  + (size_t)t * 256u;
        uint16_t    *sd = scales_f16 + (size_t)t * 16u;
        for (uint32_t g = 0u; g < 8u; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                const uint32_t idx = g * 64u + i;
                const float fk = fabsf(kt[idx]);
                const float vc = vt[idx] - (v_center ? v_center[idx] : 0.0f);
                const float fv = fabsf(vc);
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            const uint16_t sk16 = qvk_ref_f32_to_f16(ak / 127.0f);
            const uint16_t sv16 = qvk_ref_f32_to_f16(av / 7.5f);
            sd[g]      = sk16;
            sd[8u + g] = sv16;
            const float sk = qvk_ref_f16_to_f32(sk16);
            const float sv = qvk_ref_f16_to_f32(sv16);
            const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                kd[g * 64u + i] = (int8_t)qvk_qsa_clamp_i32((int32_t)lrintf(kt[g * 64u + i] * ik), -127, 127);
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                const uint32_t i0 = g * 64u + 2u * i;
                const uint32_t i1 = i0 + 1u;
                const float v0 = vt[i0] - (v_center ? v_center[i0] : 0.0f);
                const float v1 = vt[i1] - (v_center ? v_center[i1] : 0.0f);
                const uint8_t q0 = (uint8_t)qvk_qsa_clamp_i32((int32_t)lrintf(v0 * iv + 7.5f), 0, 15);
                const uint8_t q1 = (uint8_t)qvk_qsa_clamp_i32((int32_t)lrintf(v1 * iv + 7.5f), 0, 15);
                vd[g * 32u + i] = (uint8_t)(q0 | (q1 << 4u));
            }
        }
    }
    return 0;
}

static void qvk_qsa_dequant_kv_head_cpu(const void *k_raw,
                                        const void *v_raw,
                                        const uint16_t *scales_f16,
                                        const float *v_center,
                                        uint32_t tok_idx,
                                        uint32_t kh,
                                        uint32_t kv_fmt,
                                        float k_out[Q4_QSA_HEAD_DIM],
                                        float v_out[Q4_QSA_HEAD_DIM]) {
    const uint32_t hoff = kh * Q4_QSA_HEAD_DIM;
    if (kv_fmt == Q4_KV_FMT_FP16) {
        const uint16_t *ks = (const uint16_t *)k_raw + (size_t)tok_idx * 512u + hoff;
        const uint16_t *vs = (const uint16_t *)v_raw + (size_t)tok_idx * 512u + hoff;
        for (uint32_t d = 0u; d < Q4_QSA_HEAD_DIM; d++) {
            k_out[d] = qvk_ref_f16_to_f32(ks[d]);
            v_out[d] = qvk_ref_f16_to_f32(vs[d]);
        }
    } else {
        const int8_t   *ks = (const int8_t *)k_raw + (size_t)tok_idx * 512u + hoff;
        const uint8_t  *vs = (const uint8_t *)v_raw + (size_t)tok_idx * 256u + kh * 128u;
        const uint16_t *ss = scales_f16 + (size_t)tok_idx * 16u;
        const float    *vc = v_center ? (v_center + hoff) : NULL;
        for (uint32_t g = 0u; g < 4u; g++) {
            const float sk      = qvk_ref_f16_to_f32(ss[kh * 4u + g]);
            const float sv_half = 0.5f * qvk_ref_f16_to_f32(ss[8u + kh * 4u + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                k_out[g * 64u + i] = (float)ks[g * 64u + i] * sk;
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                const uint8_t b = vs[g * 32u + i];
                const int32_t q0 = (int32_t)(b & 0x0Fu);
                const int32_t q1 = (int32_t)(b >> 4u);
                const uint32_t i0 = g * 64u + 2u * i;
                v_out[i0]      = (float)(2 * q0 - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
                v_out[i0 + 1u] = (float)(2 * q1 - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
            }
        }
    }
}

static void qvk_qsa_attn_cpu_ref_row(const float *q_row,
                                     const void *k_raw,
                                     const void *v_raw,
                                     const uint16_t *scales_f16,
                                     const float *v_center,
                                     uint32_t n_kv,
                                     uint32_t q_pos,
                                     uint32_t kv_fmt,
                                     bool causal,
                                     float attn_scale,
                                     float *o_row) {
    const uint32_t eff_nkv = causal ? (((q_pos + 1u) < n_kv) ? (q_pos + 1u) : n_kv) : n_kv;
    const float scale = (attn_scale > 0.0f) ? attn_scale : Q4_VK_QSA_ATTN_SCALE;
    float kd[Q4_QSA_HEAD_DIM];
    float vd[Q4_QSA_HEAD_DIM];

    for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
        float rm[8], rl[8];
        float acc[8][Q4_QSA_HEAD_DIM];
        for (uint32_t g = 0u; g < 8u; g++) {
            rm[g] = -3.402823466e+38f;
            rl[g] = 0.0f;
            memset(acc[g], 0, sizeof(acc[g]));
        }
        for (uint32_t j = 0u; j < eff_nkv; j++) {
            qvk_qsa_dequant_kv_head_cpu(k_raw, v_raw, scales_f16, v_center, j, kh, kv_fmt, kd, vd);
            for (uint32_t g = 0u; g < 8u; g++) {
                const float *qh = q_row + (size_t)(kh * 8u + g) * Q4_QSA_HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0u; d < Q4_QSA_HEAD_DIM; d++) {
                    dot += (double)qh[d] * (double)kd[d];
                }
                const float s = (float)(dot * (double)scale);
                const float mn = (s > rm[g]) ? s : rm[g];
                const float a  = (rl[g] > 0.0f) ? expf(rm[g] - mn) : 0.0f;
                const float p  = expf(s - mn);
                rl[g] = rl[g] * a + p;
                for (uint32_t d = 0u; d < Q4_QSA_HEAD_DIM; d++) {
                    acc[g][d] = acc[g][d] * a + vd[d] * p;
                }
                rm[g] = mn;
            }
        }
        for (uint32_t g = 0u; g < 8u; g++) {
            float *oh = o_row + (size_t)(kh * 8u + g) * Q4_QSA_HEAD_DIM;
            const float inv = (rl[g] > 0.0f) ? (1.0f / rl[g]) : 0.0f;
            for (uint32_t d = 0u; d < Q4_QSA_HEAD_DIM; d++) {
                oh[d] = acc[g][d] * inv;
            }
        }
    }
}

int q4_qsa_attn_cpu_ref(const float *q_f32,
                        const void *k_raw,
                        const void *v_raw,
                        const uint16_t *scales_f16,
                        const float *v_center,
                        uint32_t m_tokens,
                        uint32_t n_kv,
                        uint32_t pos_start,
                        uint32_t kv_fmt,
                        bool causal,
                        float attn_scale,
                        float *o_f32) {
    if (!q_f32 || !k_raw || !v_raw || !o_f32 || m_tokens == 0u || n_kv == 0u) return -1;
    if (kv_fmt != Q4_KV_FMT_FP16 && kv_fmt != Q4_KV_FMT_K8V4_G64) return -2;
    if (kv_fmt == Q4_KV_FMT_K8V4_G64 && !scales_f16) return -3;

    const size_t q_stride = (size_t)Q4_QSA_HEADS_Q * (size_t)Q4_QSA_HEAD_DIM;
    for (uint32_t m = 0u; m < m_tokens; m++) {
        qvk_qsa_attn_cpu_ref_row(q_f32 + (size_t)m * q_stride,
                                 k_raw, v_raw, scales_f16, v_center,
                                 n_kv, pos_start + m, kv_fmt, causal, attn_scale,
                                 o_f32 + (size_t)m * q_stride);
    }
    return 0;
}

bool q4_parse_vk_qsa_tile_env(const char *env_val) {
    if (!env_val || !env_val[0]) return false;
    while (*env_val == ' ' || *env_val == '\t') env_val++;
    return (strcmp(env_val, "1") == 0 ||
            strcasecmp(env_val, "on") == 0 ||
            strcasecmp(env_val, "true") == 0 ||
            strcasecmp(env_val, "yes") == 0);
}

/* ============================================================================
 * Vulkan 1.4 Dynamic Implementation (compiled when <vulkan/vulkan.h> available,
 * i.e. Android NDK r29 sysroot & Linux hosts with Vulkan headers; zero DT_NEEDED)
 * ============================================================================ */
#if defined(__has_include)
#  if __has_include(<vulkan/vulkan.h>)
#    define Q4_HAVE_VULKAN_HEADERS 1
#  endif
#endif

#if defined(Q4_HAVE_VULKAN_HEADERS)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

/* Post-1.3.275 Official Khronos Extension Definitions (verified on SM8850 Gates V1..V5) */
#ifndef VK_QCOM_tile_memory_heap
#define VK_QCOM_tile_memory_heap 1
#define VK_QCOM_TILE_MEMORY_HEAP_EXTENSION_NAME "VK_QCOM_tile_memory_heap"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_FEATURES_QCOM   ((VkStructureType)1000547000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_PROPERTIES_QCOM ((VkStructureType)1000547001)
#define VK_STRUCTURE_TYPE_TILE_MEMORY_REQUIREMENTS_QCOM                    ((VkStructureType)1000547002)
#define VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM                       ((VkStructureType)1000547003)
#define VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM                                ((VkMemoryHeapFlags)0x00000008u)
#define VK_BUFFER_USAGE_TILE_MEMORY_BIT_QCOM                               ((VkBufferUsageFlags)0x08000000u)

typedef struct VkPhysicalDeviceTileMemoryHeapFeaturesQCOM {
    VkStructureType sType;
    void           *pNext;
    VkBool32        tileMemoryHeap;
} VkPhysicalDeviceTileMemoryHeapFeaturesQCOM;

typedef struct VkPhysicalDeviceTileMemoryHeapPropertiesQCOM {
    VkStructureType sType;
    void           *pNext;
    VkBool32        queueSubmitBoundary;
    VkBool32        tileBufferTransfers;
} VkPhysicalDeviceTileMemoryHeapPropertiesQCOM;

typedef struct VkTileMemoryRequirementsQCOM {
    VkStructureType sType;
    void           *pNext;
    VkDeviceSize    size;
    VkDeviceSize    alignment;
} VkTileMemoryRequirementsQCOM;

typedef struct VkTileMemoryBindInfoQCOM {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceMemory  memory;
} VkTileMemoryBindInfoQCOM;

typedef void (VKAPI_PTR *PFN_vkCmdBindTileMemoryQCOM)(
    VkCommandBuffer commandBuffer, const VkTileMemoryBindInfoQCOM *pTileMemoryBindInfo);
#endif

#ifndef VK_QCOM_queue_perf_hint
#define VK_QCOM_queue_perf_hint 1
#define VK_QCOM_QUEUE_PERF_HINT_EXTENSION_NAME "VK_QCOM_queue_perf_hint"
#define VK_STRUCTURE_TYPE_PERF_HINT_INFO_QCOM                              ((VkStructureType)1000302000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_FEATURES_QCOM    ((VkStructureType)1000302001)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_PROPERTIES_QCOM  ((VkStructureType)1000302002)

typedef enum VkPerfHintTypeQCOM {
    VK_PERF_HINT_TYPE_DEFAULT_QCOM          = 0,
    VK_PERF_HINT_TYPE_FREQUENCY_MIN_QCOM    = 1,
    VK_PERF_HINT_TYPE_FREQUENCY_MAX_QCOM    = 2,
    VK_PERF_HINT_TYPE_FREQUENCY_SCALED_QCOM = 3,
    VK_PERF_HINT_TYPE_MAX_ENUM_QCOM         = 0x7FFFFFFF
} VkPerfHintTypeQCOM;

typedef struct VkPerfHintInfoQCOM {
    VkStructureType    sType;
    void              *pNext;
    VkPerfHintTypeQCOM type;
    uint32_t           scale;
} VkPerfHintInfoQCOM;

typedef struct VkPhysicalDeviceQueuePerfHintFeaturesQCOM {
    VkStructureType sType;
    void           *pNext;
    VkBool32        queuePerfHint;
} VkPhysicalDeviceQueuePerfHintFeaturesQCOM;

typedef struct VkPhysicalDeviceQueuePerfHintPropertiesQCOM {
    VkStructureType sType;
    void           *pNext;
    VkQueueFlags    supportedQueues;
} VkPhysicalDeviceQueuePerfHintPropertiesQCOM;

typedef VkResult (VKAPI_PTR *PFN_vkQueueSetPerfHintQCOM)(
    VkQueue                   queue,
    const VkPerfHintInfoQCOM *pPerfHintInfo);
#endif

#ifndef VK_KHR_shader_subgroup_rotate
#define VK_KHR_shader_subgroup_rotate 1
#define VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME "VK_KHR_shader_subgroup_rotate"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR ((VkStructureType)1000416000)

typedef struct VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR {
    VkStructureType sType;
    void           *pNext;
    VkBool32        shaderSubgroupRotate;
    VkBool32        shaderSubgroupRotateClustered;
} VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR;
#endif

#ifndef VK_KHR_cooperative_matrix
#define VK_KHR_cooperative_matrix 1
#define VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME "VK_KHR_cooperative_matrix"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR ((VkStructureType)1000506000)
#define VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR               ((VkStructureType)1000506001)

typedef enum VkComponentTypeKHR {
    VK_COMPONENT_TYPE_FLOAT16_KHR  = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR  = 1,
    VK_COMPONENT_TYPE_SINT8_KHR    = 4,
    VK_COMPONENT_TYPE_SINT32_KHR   = 6,
    VK_COMPONENT_TYPE_MAX_ENUM_KHR = 0x7FFFFFFF
} VkComponentTypeKHR;

typedef enum VkScopeKHR {
    VK_SCOPE_DEVICE_KHR   = 1,
    VK_SCOPE_WORKGROUP_KHR = 2,
    VK_SCOPE_SUBGROUP_KHR = 3,
    VK_SCOPE_MAX_ENUM_KHR = 0x7FFFFFFF
} VkScopeKHR;

typedef struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    VkStructureType sType;
    void           *pNext;
    VkBool32        cooperativeMatrix;
    VkBool32        cooperativeMatrixRobustBufferAccess;
} VkPhysicalDeviceCooperativeMatrixFeaturesKHR;

typedef struct VkCooperativeMatrixPropertiesKHR {
    VkStructureType    sType;
    void              *pNext;
    uint32_t           MSize;
    uint32_t           NSize;
    uint32_t           KSize;
    VkComponentTypeKHR AType;
    VkComponentTypeKHR BType;
    VkComponentTypeKHR CType;
    VkComponentTypeKHR ResultType;
    VkBool32           saturatingAccumulation;
    VkScopeKHR         scope;
} VkCooperativeMatrixPropertiesKHR;

typedef VkResult (VKAPI_PTR *PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)(
    VkPhysicalDevice                  physicalDevice,
    uint32_t                         *pPropertyCount,
    VkCooperativeMatrixPropertiesKHR *pProperties);
#endif

static inline void qvk_load_sym(void *dst_fn_ptr, void *sym) {
    memcpy(dst_fn_ptr, &sym, sizeof(void *));
}

#define QVK_LOAD_INST(vk, name) do { \
    PFN_vkVoidFunction _p = (vk)->GetInstanceProcAddr((vk)->instance, "vk" #name); \
    qvk_load_sym(&(vk)->name, (void *)(uintptr_t)_p); \
} while (0)

#define QVK_LOAD_DEV(vk, name) do { \
    PFN_vkVoidFunction _p = (vk)->GetDeviceProcAddr((vk)->dev, "vk" #name); \
    qvk_load_sym(&(vk)->name, (void *)(uintptr_t)_p); \
} while (0)

static bool qvk_ext_listed(const VkExtensionProperties *exts, uint32_t count, const char *name) {
    for (uint32_t i = 0u; i < count; i++) {
        if (strcmp(exts[i].extensionName, name) == 0) return true;
    }
    return false;
}

static int qvk_find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                             uint32_t type_bits,
                             VkMemoryPropertyFlags req_flags,
                             VkMemoryPropertyFlags pref_flags,
                             bool avoid_tile_heap) {
    int best = -1;
    for (uint32_t i = 0u; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        uint32_t h = mp->memoryTypes[i].heapIndex;
        if (avoid_tile_heap && (mp->memoryHeaps[h].flags & VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM)) {
            continue;
        }
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req_flags) != req_flags) continue;
        if ((f & pref_flags) == pref_flags) return (int)i;
        if (best < 0) best = (int)i;
    }
    return best;
}

/* Direct-mapped eviction-safe expert metadata cache storing pre-resolved 64-bit BDAs! */
typedef struct qvk_fitq_exp_cache_entry {
    const q4_expert_desc_t *ed;
    const uint8_t          *weights_ptr;
    uint64_t                g_sh_lo, g_sh_hi;
    uint64_t                u_sh_lo, u_sh_hi;
    uint64_t                g_tiles_bda, g_srow_bda, g_ins_bda, g_os_bda;
    uint64_t                u_tiles_bda, u_srow_bda, u_ins_bda, u_os_bda;
    uint64_t                d_tiles_bda, d_srow_bda, d_ins_bda, d_os_bda;
    float                   g_unit, u_unit, d_unit;
    int32_t                 g_c256_eff, u_c256_eff, d_c256_eff;
    uint16_t                g_rot_in, g_rot_out;
    uint16_t                u_rot_in, u_rot_out;
    uint16_t                d_rot_in, d_rot_out;
    uint8_t                 g_code_id, u_code_id, d_code_id;
    uint8_t                 flags; /* bit0: g_ins, bit1: u_ins, bit2: gu_same_x */
} qvk_fitq_exp_cache_entry_t;

typedef struct qvk_xslot_key {
    uint32_t tok;
    uint16_t rot_in;
    uint8_t  has_signs;
    uint64_t sign_lo;
    uint64_t sign_hi;
} qvk_xslot_key_t;

typedef struct qvk_chunk_reg {
    const uint8_t *host_ptr;
    size_t         size_bytes;
    int32_t        dmabuf_fd;
    VkBuffer       buf;
    VkDeviceMemory mem;
    uint64_t       bda;
} qvk_chunk_reg_t;

/* Logical profiler slots -> mapped onto Q4_GPU_PROF_STAGES (17 stages) */
enum {
    QVK_TS_S0_QX  = 0,
    QVK_TS_S1_GU1 = 1,
    QVK_TS_S1_GU2 = 2,
    QVK_TS_S1_GU3 = 3,
    QVK_TS_S1_GU4 = 4,
    QVK_TS_S1_GUG = 5,
    QVK_TS_S2_SWG = 6,
    QVK_TS_S3_DN1 = 7,
    QVK_TS_S3_DN2 = 8,
    QVK_TS_S3_DN3 = 9,
    QVK_TS_S3_DN4 = 10,
    QVK_TS_S3_DNG = 11,
    QVK_TS_S3_EPI = 12,
    QVK_TS_S4_RED = 13,
    QVK_TS_COUNT  = 14
};

static const uint32_t k_qvk_ts_to_prof_stage[QVK_TS_COUNT] = {
    Q4_GPU_PROF_S0_QX,
    Q4_GPU_PROF_S1_GU1,
    Q4_GPU_PROF_S1_GU2,
    Q4_GPU_PROF_S1_GU3,
    Q4_GPU_PROF_S1_GU4,
    Q4_GPU_PROF_S1_GUG,
    Q4_GPU_PROF_S2_SWG,
    Q4_GPU_PROF_S3_DN1,
    Q4_GPU_PROF_S3_DN2,
    Q4_GPU_PROF_S3_DN3,
    Q4_GPU_PROF_S3_DN4,
    Q4_GPU_PROF_S3_DNG,
    Q4_GPU_PROF_S3_EPI,
    Q4_GPU_PROF_S4_RED
};

typedef struct q4_tier2_gpu_vk {
    void *dl_handle;

    /* Instance / device Vulkan function pointers (zero link-time DT_NEEDED) */
    PFN_vkGetInstanceProcAddr                  GetInstanceProcAddr;
    PFN_vkEnumerateInstanceVersion             EnumerateInstanceVersion;
    PFN_vkCreateInstance                       CreateInstance;
    PFN_vkDestroyInstance                      DestroyInstance;
    PFN_vkEnumeratePhysicalDevices             EnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties          GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2         GetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2           GetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceMemoryProperties    GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkEnumerateDeviceExtensionProperties   EnumerateDeviceExtensionProperties;
    PFN_vkCreateDevice                         CreateDevice;
    PFN_vkGetDeviceProcAddr                    GetDeviceProcAddr;

    PFN_vkDestroyDevice                        DestroyDevice;
    PFN_vkGetDeviceQueue                       GetDeviceQueue;
    PFN_vkDeviceWaitIdle                       DeviceWaitIdle;
    PFN_vkCreateBuffer                         CreateBuffer;
    PFN_vkDestroyBuffer                        DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements          GetBufferMemoryRequirements;
    PFN_vkGetBufferMemoryRequirements2         GetBufferMemoryRequirements2;
    PFN_vkAllocateMemory                       AllocateMemory;
    PFN_vkFreeMemory                           FreeMemory;
    PFN_vkBindBufferMemory                     BindBufferMemory;
    PFN_vkMapMemory                            MapMemory;
    PFN_vkUnmapMemory                          UnmapMemory;
    PFN_vkFlushMappedMemoryRanges              FlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges         InvalidateMappedMemoryRanges;
    PFN_vkGetBufferDeviceAddress               GetBufferDeviceAddress;
    PFN_vkGetMemoryFdPropertiesKHR             GetMemoryFdPropertiesKHR;
    PFN_vkCreateShaderModule                   CreateShaderModule;
    PFN_vkDestroyShaderModule                  DestroyShaderModule;
    PFN_vkCreatePipelineLayout                 CreatePipelineLayout;
    PFN_vkDestroyPipelineLayout                DestroyPipelineLayout;
    PFN_vkCreatePipelineCache                  CreatePipelineCache;
    PFN_vkDestroyPipelineCache                 DestroyPipelineCache;
    PFN_vkGetPipelineCacheData                 GetPipelineCacheData;
    PFN_vkCreateComputePipelines               CreateComputePipelines;
    PFN_vkDestroyPipeline                      DestroyPipeline;
    PFN_vkCreateCommandPool                    CreateCommandPool;
    PFN_vkDestroyCommandPool                   DestroyCommandPool;
    PFN_vkAllocateCommandBuffers               AllocateCommandBuffers;
    PFN_vkFreeCommandBuffers                   FreeCommandBuffers;
    PFN_vkBeginCommandBuffer                   BeginCommandBuffer;
    PFN_vkEndCommandBuffer                     EndCommandBuffer;
    PFN_vkResetCommandBuffer                   ResetCommandBuffer;
    PFN_vkCmdBindPipeline                      CmdBindPipeline;
    PFN_vkCmdPushConstants                     CmdPushConstants;
    PFN_vkCmdDispatch                          CmdDispatch;
    PFN_vkCmdPipelineBarrier                   CmdPipelineBarrier;
    PFN_vkCreateFence                          CreateFence;
    PFN_vkDestroyFence                         DestroyFence;
    PFN_vkResetFences                          ResetFences;
    PFN_vkWaitForFences                        WaitForFences;
    PFN_vkCreateSemaphore                      CreateSemaphore;
    PFN_vkDestroySemaphore                     DestroySemaphore;
    PFN_vkGetSemaphoreCounterValue             GetSemaphoreCounterValue;
    PFN_vkWaitSemaphores                       WaitSemaphores;
    PFN_vkQueueSubmit                          QueueSubmit;
    PFN_vkCreateQueryPool                      CreateQueryPool;
    PFN_vkDestroyQueryPool                     DestroyQueryPool;
    PFN_vkCmdResetQueryPool                    CmdResetQueryPool;
    PFN_vkCmdWriteTimestamp                    CmdWriteTimestamp;
    PFN_vkGetQueryPoolResults                  GetQueryPoolResults;
    PFN_vkCmdBindTileMemoryQCOM                CmdBindTileMemoryQCOM;
    PFN_vkQueueSetPerfHintQCOM                 QueueSetPerfHintQCOM;
    /* Engine v1.2.0 (#916): Cooperative Matrix & Descriptor Set PFNs */
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR GetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkCreateDescriptorSetLayout            CreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout           DestroyDescriptorSetLayout;
    PFN_vkCreateDescriptorPool                 CreateDescriptorPool;
    PFN_vkDestroyDescriptorPool                DestroyDescriptorPool;
    PFN_vkAllocateDescriptorSets               AllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets                 UpdateDescriptorSets;
    PFN_vkCmdBindDescriptorSets                CmdBindDescriptorSets;

    /* Core Vulkan objects */
    VkInstance                       instance;
    VkPhysicalDevice                 phys;
    VkDevice                         dev;
    VkQueue                          queue;
    uint32_t                         qfam;
    bool                             qfam_async_compute;
    VkCommandPool                    cmd_pool;
    VkCommandBuffer                  cmd;
    VkCommandBuffer                  pb_cmds[QVK_PB_MAX_SUBMIT_CMDS];
    uint32_t                         pb_n_cmds_alloc;
    VkFence                          fence;
    VkSemaphore                      tl_sem;
    uint64_t                         tl_val;
    VkQueryPool                      qpool;
    VkPipelineCache                  pipe_cache;
    VkPipelineLayout                 pipe_layout; /* Shared 64B push-constant, setLayoutCount=0 */

    /* All 36 compute pipelines */
    VkPipeline                       p_quant_x;
    VkPipeline                       p_gu[4][4];   /* [code_id: 0..3][nt-1: 0..3] */
    VkPipeline                       p_swiglu_quant;
    VkPipeline                       p_down[4][4]; /* [code_id: 0..3][nt-1: 0..3] */
    VkPipeline                       p_down_epi;
    VkPipeline                       p_reduce_y;

    /* Engine v1.2.0 / v2.0 (#916/#939/#1247): Pass B CoopMat FP16 + SINT8 pipelines, descriptor set & buffers */
    bool                             has_coop_pass_b;
    bool                             has_coop_pass_b_fp16;
    bool                             has_coop_pass_b_i8;
    bool                             pb_use_int8;
    int                              pb_audit_mode;
    bool                             pb_audit_l0_done;
    q4_vk_pb_hpm_layout_t            pb_hpm_layout;
    q4_vk_pb_v2_slab_plan_t          pb_v2_plan;
    q4_vk_pb_v2_slab_plan_t          pb_v2_plan_fp16;
    q4_vk_pb_v2_slab_plan_t          pb_v2_plan_i8;
    VkDescriptorSetLayout            pb_desc_layout;
    VkPipelineLayout                 pb_pipe_layout;
    VkDescriptorPool                 pb_desc_pool;
    VkDescriptorSet                  pb_desc_set;
    VkPipeline                       pb_p_prep_x;
    VkPipeline                       pb_p_zero_y;
    VkPipeline                       pb_p_reduce_y_act;
    VkPipeline                       pb_p_audit_copy;
    VkPipeline                       pb_p_coop[4][4];    /* FP16: [m_tier: 0=M16, 1=M32, 2=M48, 3=M64][code_id: 0..3] */
    VkPipeline                       pb_p_swiglu;
    VkPipeline                       pb_p_down_epi;
    VkPipeline                       pb_p_prep_x_i8;
    VkPipeline                       pb_p_coop_i8[4][4]; /* SINT8 64x16x32->SINT32: [m_tier: 0..3][code_id: 0..3] */
    VkPipeline                       pb_p_swiglu_i8;
    VkPipeline                       pb_p_down_epi_i8;
    VkQueryPool                      pb_qpool;
    VkBuffer                         pb_arena_buf;
    VkDeviceMemory                   pb_arena_mem;
    uint64_t                         pb_arena_bda;
    uint64_t                         pb_x_moe_bda;
    size_t                           pb_arena_size;
    VkBuffer                         pb_ygpu_buf;
    VkDeviceMemory                   pb_ygpu_mem;
    uint64_t                         pb_ygpu_bda;
    size_t                           pb_ygpu_size;
    VkBuffer                         pb_meta_buf;
    VkDeviceMemory                   pb_meta_mem;
    uint64_t                         pb_meta_bda;
    uint8_t                         *pb_meta_map;
    bool                             pb_meta_coherent;
    int32_t                         *h_pb_tok_slot; /* [2048] -1 sentinel for O(n_act) active CSR */
    bool                             pb_buffers_bound;
    bool                             pb_has_inflight;
    bool                             pb_inflight_hw_span;
    bool                             pb_inflight_hw_prof;
    bool                             pb_inflight_hw_h1;
    uint32_t                         pb_inflight_experts;
    uint32_t                         pb_inflight_pairs;
    uint32_t                         pb_inflight_subbatches;
    uint32_t                         pb_inflight_submits;
    uint32_t                         pb_inflight_strips;
    uint64_t                         pb_inflight_bytes;
    uint64_t                         pb_inflight_t0_ns;
    uint64_t                         pb_inflight_t_prep_ns;
    uint64_t                         pb_inflight_t_sub_ns;
    /* Pass B per-turn profiler counters (#939) */
    uint64_t                         pb_prof_calls;
    uint64_t                         pb_prof_subbatches;
    uint64_t                         pb_prof_submits;
    uint64_t                         pb_prof_strips;
    uint64_t                         pb_prof_prep_ns;
    uint64_t                         pb_prof_submit_ns;
    uint64_t                         pb_prof_wait_ns;
    uint64_t                         pb_prof_gpu_wall_ns;
    uint64_t                         pb_prof_hw_ns[6];
    uint64_t                         pb_prof_hw_total_ns;
    uint64_t                         pb_prof_total_pairs;
    uint32_t                         pb_prof_hw_samples;
    uint32_t                         pb_prof_mhz_start;
    uint32_t                         pb_prof_mhz_peak;

    /* Device properties & capabilities */
    VkPhysicalDeviceProperties       props;
    VkPhysicalDeviceMemoryProperties mem_props;
    bool                             has_tile_mem;
    bool                             has_perf_hint;
    bool                             has_sg_rotate;
    bool                             use_sg_rotate;
    bool                             has_timeline_sem;
    bool                             has_coop_mat_conv; /* #1689 P3 (#33390): VK_QCOM_cooperative_matrix_conversion probe */
    bool                             perf_hint_allowed;
    bool                             perf_max_active;
    bool                             perf_logged;
    bool                             verbose;
    bool                             prof_enabled;
    bool                             device_lost;
    VkQueueFlags                     perf_supported_queues;
    int                              tile_heap_idx;
    double                           timestamp_period_ns;
    uint32_t                         inter_dim;
    uint32_t                         max_strip;

    /* Domain 1: Imported 512 MiB rpcmem DMA-BUF slabs */
    qvk_chunk_reg_t                  chunks[QVK_MAX_CHUNKS];
    uint32_t                         n_chunks;
    bool                             zero_copy_active;
    bool                             iocoherent_active;

    /* Domain 2: Persistent mapped type[6] UMA host I/O buffer (d_fxin | d_fyout | d_fmeta) */
    VkBuffer                         io_buf;
    VkDeviceMemory                   io_mem;
    uint64_t                         io_bda;
    uint8_t                         *io_map;
    VkDeviceSize                     io_total_bytes;
    bool                             io_coherent;
    uint32_t                         io_off_fxin;
    uint32_t                         io_off_fyout;
    uint32_t                         io_off_fmeta;

    /* Domain 3: Single-slab HPM (VK_QCOM_tile_memory_heap) or DEV_LOCAL scratch */
    q4_vk_hpm_layout_t               hpm_layout;
    uint32_t                         scratch_bytes;
    VkBuffer                         scratch_buf;
    VkDeviceMemory                   scratch_mem;
    uint64_t                         scratch_bda;
    bool                             hpm_active;

    /* #1718 EG-B11: Adreno 840 VK_QCOM_tile_memory_heap QSA FlashAttention pipelines & lazy I/O */
    VkPipelineLayout                 qsa_pipe_layout;
    VkPipeline                       qsa_p_unpack_kv;
    VkPipeline                       qsa_p_prefill;
    VkPipeline                       qsa_p_splitkv;
    VkPipeline                       qsa_p_reduce;
    bool                             has_qsa_tile;
    VkBuffer                         qsa_io_buf;
    VkDeviceMemory                   qsa_io_mem;
    uint64_t                         qsa_io_bda;
    uint8_t                         *qsa_io_map;
    VkDeviceSize                     qsa_io_cap;

    /* Host prep scratch arrays (0 dynamic allocations during submit!) */
    qvk_fitq_exp_cache_entry_t      *h_exp_cache;
    int32_t                         *h_xht;
    qvk_xslot_key_t                 *h_xkeys;
    qvk_fitq_gu_task_t              *h_gu_raw;
    uint8_t                         *h_gu_bkt;
    qvk_fitq_pair_meta_t            *h_pmeta;
    qvk_fitq_down_task_t            *h_dn_raw;
    uint8_t                         *h_dn_bkt;
    uint16_t                        *h_pair_tok;

    /* In-flight state */
    bool                             has_inflight;
    uint32_t                         inflight_pairs;
    uint32_t                         inflight_experts;
    uint32_t                         inflight_batch_k;
    uint32_t                         inflight_xslots;
    uint32_t                         inflight_gu_total;
    uint32_t                         inflight_gu_t2;
    uint32_t                         inflight_prof_mask;
    uint64_t                         inflight_bytes;
    uint64_t                         inflight_t0_ns;
    uint64_t                         inflight_t_prep_ns;

    /* Telemetry counters */
    _Atomic uint64_t                 stat_calls;
    _Atomic uint64_t                 stat_experts;
    _Atomic uint64_t                 stat_bytes;
    _Atomic uint64_t                 stat_ns;
    _Atomic uint64_t                 stat_prep_ns;
    _Atomic uint64_t                 stat_gpu_ns;
    _Atomic uint64_t                 stat_rb_ns;
    _Atomic uint64_t                 stat_xslots_total;
    _Atomic uint64_t                 stat_gu_tasks_total;
    _Atomic uint64_t                 stat_gu_t2_tasks;
    _Atomic uint64_t                 stat_exp_cache_hits;
    _Atomic uint64_t                 stat_exp_cache_misses;
    _Atomic uint64_t                 stat_prof_ns[Q4_GPU_PROF_STAGES];
    _Atomic uint64_t                 stat_prof_submit_ns;
    _Atomic uint64_t                 stat_prof_gap_ns;
    _Atomic uint64_t                 stat_fallbacks;
} q4_tier2_gpu_vk_t;

static void qvk_set_perf_hint(q4_tier2_gpu_vk_t *vk, bool want_max) {
    if (!vk || !vk->has_perf_hint || !vk->QueueSetPerfHintQCOM || !vk->queue) return;
    if (want_max && !vk->perf_hint_allowed) return;
    if (want_max == vk->perf_max_active) return;

    VkPerfHintInfoQCOM phi;
    memset(&phi, 0, sizeof(phi));
    phi.sType = VK_STRUCTURE_TYPE_PERF_HINT_INFO_QCOM;
    if (want_max) {
        phi.type  = VK_PERF_HINT_TYPE_FREQUENCY_MAX_QCOM;
        phi.scale = 0u;
        VkResult r = vk->QueueSetPerfHintQCOM(vk->queue, &phi);
        if (r != VK_SUCCESS) {
            phi.type  = VK_PERF_HINT_TYPE_FREQUENCY_SCALED_QCOM;
            phi.scale = 100u;
            r = vk->QueueSetPerfHintQCOM(vk->queue, &phi);
        }
        if (vk->verbose && !vk->perf_logged) {
            vk->perf_logged = true;
            fprintf(stderr,
                    "[q4-npu] tier2_gpu: vkQueueSetPerfHintQCOM(type=%d, scale=%u) "
                    "perf_r=%d (qfam=%u, perf_q=0x%x)\n",
                    (int)phi.type, phi.scale, (int)r,
                    vk->qfam, (unsigned)vk->perf_supported_queues);
        }
        if (r == VK_SUCCESS) vk->perf_max_active = true;
    } else {
        phi.type  = VK_PERF_HINT_TYPE_DEFAULT_QCOM;
        phi.scale = 0u;
        (void)vk->QueueSetPerfHintQCOM(vk->queue, &phi);
        vk->perf_max_active = false;
    }
}

static int qvk_create_pipeline_with_layout(q4_tier2_gpu_vk_t *vk, VkShaderModule mod,
                                           VkPipelineLayout layout,
                                           bool has_spec_nt, uint32_t spec_nt_val,
                                           VkPipeline *out_pipe) {
    *out_pipe = VK_NULL_HANDLE;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg;
    memset(&rsg, 0, sizeof(rsg));
    rsg.sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    rsg.requiredSubgroupSize = 64u;

    VkSpecializationMapEntry sme;
    sme.constantID = 0u;
    sme.offset     = 0u;
    sme.size       = sizeof(uint32_t);
    uint32_t nt_data = spec_nt_val;

    VkSpecializationInfo si;
    memset(&si, 0, sizeof(si));
    si.mapEntryCount = 1u;
    si.pMapEntries   = &sme;
    si.dataSize      = sizeof(uint32_t);
    si.pData         = &nt_data;

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType                     = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.pNext               = &rsg;
    cpci.stage.flags               = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    cpci.stage.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module              = mod;
    cpci.stage.pName               = "main";
    cpci.stage.pSpecializationInfo = has_spec_nt ? &si : NULL;
    cpci.layout                    = layout;

    /* Guardrail G3 (iree#25248): requiredSubgroupSize=64 + REQUIRE_FULL_SUBGROUPS_BIT is mandatory! */
    VkResult r = vk->CreateComputePipelines(vk->dev, vk->pipe_cache, 1u, &cpci, NULL, out_pipe);
    return (r == VK_SUCCESS && *out_pipe != VK_NULL_HANDLE) ? 0 : -1;
}

static int qvk_build_module_pipelines_layout(q4_tier2_gpu_vk_t *vk,
                                             VkPipelineLayout layout,
                                             const uint32_t *spv, size_t spv_bytes,
                                             bool build_nt4,
                                             VkPipeline *out_pipes) {
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_bytes;
    smci.pCode    = spv;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vk->CreateShaderModule(vk->dev, &smci, NULL, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) {
        return -1;
    }

    int rc = 0;
    if (build_nt4) {
        for (uint32_t nt = 1u; nt <= 4u; nt++) {
            if (qvk_create_pipeline_with_layout(vk, mod, layout, true, nt, &out_pipes[nt - 1u]) != 0) {
                rc = -1;
                break;
            }
        }
    } else {
        rc = qvk_create_pipeline_with_layout(vk, mod, layout, false, 0u, &out_pipes[0]);
    }
    vk->DestroyShaderModule(vk->dev, mod, NULL);
    return rc;
}

static int qvk_build_module_pipelines(q4_tier2_gpu_vk_t *vk,
                                      const uint32_t *spv, size_t spv_bytes,
                                      bool build_nt4,
                                      VkPipeline *out_pipes) {
    return qvk_build_module_pipelines_layout(vk, vk->pipe_layout, spv, spv_bytes, build_nt4, out_pipes);
}

static int qvk_alloc_io_arena(q4_tier2_gpu_vk_t *vk) {
    const uint32_t fxin_sz  = qvk_align4k((uint32_t)(Q4_MAX_BATCH_K * QVK_DIM * sizeof(float)));
    const uint32_t fyout_sz = qvk_align4k((uint32_t)(Q4_MAX_BATCH_K * QVK_DIM * sizeof(float)));
    const uint32_t fmeta_sz = qvk_align4k(QVK_IO_META_BYTES);

    vk->io_off_fxin    = 0u;
    vk->io_off_fyout   = fxin_sz;
    vk->io_off_fmeta   = fxin_sz + fyout_sz;
    vk->io_total_bytes = (VkDeviceSize)(fxin_sz + fyout_sz + fmeta_sz);

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = vk->io_total_bytes;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, &vk->io_buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    vk->GetBufferMemoryRequirements(vk->dev, vk->io_buf, &req);

    /* Prefer Adreno type[6]: DEV_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED */
    int mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                true);
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    }
    if (mti < 0) return -2;

    vk->io_coherent = (vk->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &afi;
    mai.allocationSize  = (req.size > vk->io_total_bytes) ? req.size : vk->io_total_bytes;
    mai.memoryTypeIndex = (uint32_t)mti;

    if (vk->AllocateMemory(vk->dev, &mai, NULL, &vk->io_mem) != VK_SUCCESS) return -3;
    if (vk->BindBufferMemory(vk->dev, vk->io_buf, vk->io_mem, 0u) != VK_SUCCESS) return -4;

    void *mapped = NULL;
    if (vk->MapMemory(vk->dev, vk->io_mem, 0u, vk->io_total_bytes, 0u, &mapped) != VK_SUCCESS || !mapped) {
        return -5;
    }
    vk->io_map = (uint8_t *)mapped;
    memset(vk->io_map, 0, (size_t)vk->io_total_bytes);

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = vk->io_buf;
    vk->io_bda  = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    return (vk->io_bda != 0ULL) ? 0 : -6;
}

static int qvk_alloc_scratch_slab(q4_tier2_gpu_vk_t *vk, bool want_coop) {
    if (q4_tier2_gpu_vk_plan_hpm_layout(QVK_FITQ_CAP_XSLOTS, QVK_FITQ_CAP_PAIRS, &vk->hpm_layout) != 0) {
        return -1;
    }
    const uint32_t min_slab_sz = vk->hpm_layout.total_bytes;
    const char *force_dev_env  = getenv("Q4_VK_FORCE_DEV_LOCAL");
    const bool force_dev_local = (force_dev_env && strcmp(force_dev_env, "1") == 0);

    /* Attempt 1: On-chip VK_QCOM_tile_memory_heap (178 GB/s HPM SRAM, VUID-10764 allows BDA!).
     * #1247 Pass B v2: request up to 13.75 MiB on 18 MiB Adreno 840v2 HPM, stepping down
     * gracefully to 12.0 MiB -> min_slab_sz (9.27 MiB) if driver limits single tile alloc. */
    if (vk->has_tile_mem && vk->CmdBindTileMemoryQCOM && vk->tile_heap_idx >= 0 && !force_dev_local) {
        const VkDeviceSize heap_sz = vk->mem_props.memoryHeaps[vk->tile_heap_idx].size;
        uint32_t cands[3];
        uint32_t n_cands = 0u;
        if (want_coop) {
            uint32_t tgt = q4_tier2_gpu_vk_pb_v2_target_hpm_bytes((uint64_t)heap_sz, min_slab_sz);
            cands[n_cands++] = tgt;
            if (tgt > QVK_PB_V2_HPM_12_00M && QVK_PB_V2_HPM_12_00M > min_slab_sz) {
                cands[n_cands++] = QVK_PB_V2_HPM_12_00M;
            }
        }
        if (n_cands == 0u || cands[n_cands - 1u] != min_slab_sz) {
            cands[n_cands++] = min_slab_sz;
        }

        for (uint32_t ci = 0u; ci < n_cands; ci++) {
            const VkDeviceSize slab_sz = (VkDeviceSize)cands[ci];
            if (heap_sz < slab_sz) continue;

            VkBufferCreateInfo bci;
            memset(&bci, 0, sizeof(bci));
            bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size        = slab_sz;
            bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                              VK_BUFFER_USAGE_TILE_MEMORY_BIT_QCOM;
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VkBuffer tbuf = VK_NULL_HANDLE;
            if (vk->CreateBuffer(vk->dev, &bci, NULL, &tbuf) == VK_SUCCESS && tbuf != VK_NULL_HANDLE) {
                VkTileMemoryRequirementsQCOM tile_req;
                VkMemoryRequirements2 req2;
                memset(&tile_req, 0, sizeof(tile_req));
                memset(&req2, 0, sizeof(req2));
                tile_req.sType = VK_STRUCTURE_TYPE_TILE_MEMORY_REQUIREMENTS_QCOM;
                req2.sType     = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
                req2.pNext     = &tile_req;

                VkBufferMemoryRequirementsInfo2 bmri;
                memset(&bmri, 0, sizeof(bmri));
                bmri.sType  = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
                bmri.buffer = tbuf;
                if (vk->GetBufferMemoryRequirements2) {
                    vk->GetBufferMemoryRequirements2(vk->dev, &bmri, &req2);
                } else {
                    vk->GetBufferMemoryRequirements(vk->dev, tbuf, &req2.memoryRequirements);
                }

                int tile_mti = -1;
                for (uint32_t t = 0u; t < vk->mem_props.memoryTypeCount; t++) {
                    if ((req2.memoryRequirements.memoryTypeBits & (1u << t)) &&
                        (int)vk->mem_props.memoryTypes[t].heapIndex == vk->tile_heap_idx) {
                        tile_mti = (int)t;
                        break;
                    }
                }

                VkDeviceSize alloc_sz = req2.memoryRequirements.size;
                if (tile_req.size > alloc_sz) alloc_sz = tile_req.size;
                if (alloc_sz < slab_sz) alloc_sz = slab_sz;

                if (tile_mti >= 0 && tile_req.size > 0u && alloc_sz <= heap_sz) {
                    VkMemoryAllocateFlagsInfo afi;
                    memset(&afi, 0, sizeof(afi));
                    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

                    VkMemoryAllocateInfo mai;
                    memset(&mai, 0, sizeof(mai));
                    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    mai.pNext           = &afi;
                    mai.allocationSize  = alloc_sz;
                    mai.memoryTypeIndex = (uint32_t)tile_mti;

                    VkDeviceMemory tmem = VK_NULL_HANDLE;
                    if (vk->AllocateMemory(vk->dev, &mai, NULL, &tmem) == VK_SUCCESS && tmem != VK_NULL_HANDLE) {
                        if (vk->BindBufferMemory(vk->dev, tbuf, tmem, 0u) == VK_SUCCESS) {
                            VkBufferDeviceAddressInfo bdai;
                            memset(&bdai, 0, sizeof(bdai));
                            bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                            bdai.buffer = tbuf;
                            uint64_t bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
                            if (bda != 0ULL) {
                                vk->scratch_buf   = tbuf;
                                vk->scratch_mem   = tmem;
                                vk->scratch_bda   = bda;
                                vk->scratch_bytes = (uint32_t)slab_sz;
                                vk->hpm_active    = true;
                                return 0;
                            }
                        }
                        vk->FreeMemory(vk->dev, tmem, NULL);
                    }
                }
                vk->DestroyBuffer(vk->dev, tbuf, NULL);
            }
        }
    }

    /* Attempt 2: Automatic pure DEV_LOCAL fallback (0 shader changes!) */
    const VkDeviceSize slab_sz = (VkDeviceSize)(want_coop ? QVK_PB_V2_HPM_13_75M : min_slab_sz);
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = slab_sz;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, &vk->scratch_buf) != VK_SUCCESS) return -2;

    VkMemoryRequirements req;
    vk->GetBufferMemoryRequirements(vk->dev, vk->scratch_buf, &req);

    int mti = -1;
    for (uint32_t i = 0u; i < vk->mem_props.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        uint32_t h = vk->mem_props.memoryTypes[i].heapIndex;
        if (vk->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM) continue;
        if (vk->mem_props.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            mti = (int)i;
            break;
        }
    }
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits, 0u, 0u, true);
    }
    if (mti < 0) return -3;

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &afi;
    mai.allocationSize  = (req.size > slab_sz) ? req.size : slab_sz;
    mai.memoryTypeIndex = (uint32_t)mti;

    if (vk->AllocateMemory(vk->dev, &mai, NULL, &vk->scratch_mem) != VK_SUCCESS) return -4;
    if (vk->BindBufferMemory(vk->dev, vk->scratch_buf, vk->scratch_mem, 0u) != VK_SUCCESS) return -5;

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = vk->scratch_buf;
    vk->scratch_bda   = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    vk->scratch_bytes = (uint32_t)slab_sz;
    vk->hpm_active    = false;
    return (vk->scratch_bda != 0ULL) ? 0 : -6;
}

static void qvk_release_pass_b_buffers(q4_tier2_gpu_vk_t *vk) {
    if (!vk) return;
    if (vk->dev) {
        if (vk->pb_arena_mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->pb_arena_mem, NULL);
        if (vk->pb_arena_buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->pb_arena_buf, NULL);
        if (vk->pb_ygpu_mem  && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->pb_ygpu_mem, NULL);
        if (vk->pb_ygpu_buf  && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->pb_ygpu_buf, NULL);
        if (vk->pb_meta_map && vk->pb_meta_mem && vk->UnmapMemory) {
            vk->UnmapMemory(vk->dev, vk->pb_meta_mem);
        }
        if (vk->pb_meta_mem  && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->pb_meta_mem, NULL);
        if (vk->pb_meta_buf  && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->pb_meta_buf, NULL);
    }
    vk->pb_arena_buf     = VK_NULL_HANDLE;
    vk->pb_arena_mem     = VK_NULL_HANDLE;
    vk->pb_arena_bda     = 0ULL;
    vk->pb_x_moe_bda     = 0ULL;
    vk->pb_arena_size    = 0u;
    vk->pb_ygpu_buf      = VK_NULL_HANDLE;
    vk->pb_ygpu_mem      = VK_NULL_HANDLE;
    vk->pb_ygpu_bda      = 0ULL;
    vk->pb_ygpu_size     = 0u;
    vk->pb_meta_buf      = VK_NULL_HANDLE;
    vk->pb_meta_mem      = VK_NULL_HANDLE;
    vk->pb_meta_bda      = 0ULL;
    vk->pb_meta_map      = NULL;
    vk->pb_meta_coherent = false;
    vk->pb_buffers_bound = false;
    vk->pb_has_inflight  = false;
    free(vk->h_pb_tok_slot);
    vk->h_pb_tok_slot    = NULL;
}

static void qvk_destroy_pass_b_i8_pipelines(q4_tier2_gpu_vk_t *vk) {
    if (!vk || !vk->dev) return;
    if (vk->DestroyPipeline) {
        if (vk->pb_p_prep_x_i8)   vk->DestroyPipeline(vk->dev, vk->pb_p_prep_x_i8, NULL);
        if (vk->pb_p_swiglu_i8)   vk->DestroyPipeline(vk->dev, vk->pb_p_swiglu_i8, NULL);
        if (vk->pb_p_down_epi_i8) vk->DestroyPipeline(vk->dev, vk->pb_p_down_epi_i8, NULL);
        for (int mt = 0; mt < 4; mt++) {
            for (int c = 0; c < 4; c++) {
                if (vk->pb_p_coop_i8[mt][c]) vk->DestroyPipeline(vk->dev, vk->pb_p_coop_i8[mt][c], NULL);
                vk->pb_p_coop_i8[mt][c] = VK_NULL_HANDLE;
            }
        }
    }
    vk->pb_p_prep_x_i8     = VK_NULL_HANDLE;
    vk->pb_p_swiglu_i8     = VK_NULL_HANDLE;
    vk->pb_p_down_epi_i8   = VK_NULL_HANDLE;
    vk->has_coop_pass_b_i8 = false;
    vk->pb_use_int8        = false;
}

static void qvk_destroy_pass_b_pipelines(q4_tier2_gpu_vk_t *vk) {
    if (!vk || !vk->dev) return;
    qvk_destroy_pass_b_i8_pipelines(vk);
    if (vk->DestroyPipeline) {
        if (vk->pb_p_prep_x)       vk->DestroyPipeline(vk->dev, vk->pb_p_prep_x, NULL);
        if (vk->pb_p_zero_y)       vk->DestroyPipeline(vk->dev, vk->pb_p_zero_y, NULL);
        if (vk->pb_p_reduce_y_act) vk->DestroyPipeline(vk->dev, vk->pb_p_reduce_y_act, NULL);
        if (vk->pb_p_audit_copy)   vk->DestroyPipeline(vk->dev, vk->pb_p_audit_copy, NULL);
        if (vk->pb_p_swiglu)       vk->DestroyPipeline(vk->dev, vk->pb_p_swiglu, NULL);
        if (vk->pb_p_down_epi)     vk->DestroyPipeline(vk->dev, vk->pb_p_down_epi, NULL);
        for (int mt = 0; mt < 4; mt++) {
            for (int c = 0; c < 4; c++) {
                if (vk->pb_p_coop[mt][c]) vk->DestroyPipeline(vk->dev, vk->pb_p_coop[mt][c], NULL);
                vk->pb_p_coop[mt][c] = VK_NULL_HANDLE;
            }
        }
    }
    vk->pb_p_prep_x       = VK_NULL_HANDLE;
    vk->pb_p_zero_y       = VK_NULL_HANDLE;
    vk->pb_p_reduce_y_act = VK_NULL_HANDLE;
    vk->pb_p_audit_copy   = VK_NULL_HANDLE;
    vk->pb_p_swiglu       = VK_NULL_HANDLE;
    vk->pb_p_down_epi     = VK_NULL_HANDLE;
    if (vk->pb_desc_pool && vk->DestroyDescriptorPool) {
        vk->DestroyDescriptorPool(vk->dev, vk->pb_desc_pool, NULL);
    }
    vk->pb_desc_pool = VK_NULL_HANDLE;
    vk->pb_desc_set  = VK_NULL_HANDLE;
    if (vk->pb_pipe_layout && vk->DestroyPipelineLayout) {
        vk->DestroyPipelineLayout(vk->dev, vk->pb_pipe_layout, NULL);
    }
    vk->pb_pipe_layout = VK_NULL_HANDLE;
    if (vk->pb_desc_layout && vk->DestroyDescriptorSetLayout) {
        vk->DestroyDescriptorSetLayout(vk->dev, vk->pb_desc_layout, NULL);
    }
    vk->pb_desc_layout  = VK_NULL_HANDLE;
    vk->has_coop_pass_b = false;
}

static void qvk_release_chunks(q4_tier2_gpu_vk_t *vk) {
    if (!vk || !vk->dev) return;
    for (uint32_t i = 0u; i < vk->n_chunks; i++) {
        if (vk->chunks[i].mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->chunks[i].mem, NULL);
        if (vk->chunks[i].buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->chunks[i].buf, NULL);
    }
    memset(vk->chunks, 0, sizeof(vk->chunks));
    vk->n_chunks          = 0u;
    vk->zero_copy_active  = false;
    vk->iocoherent_active = false;
}

static void qvk_destroy_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk) return;

    if (vk->dev) {
        if (vk->DeviceWaitIdle && !vk->device_lost) {
            (void)vk->DeviceWaitIdle(vk->dev);
        }
        /* Power hygiene: ALWAYS reset GPU governor back to DEFAULT on shutdown! */
        qvk_set_perf_hint(vk, false);

        qvk_release_pass_b_buffers(vk);
        qvk_destroy_pass_b_pipelines(vk);
        qvk_release_chunks(vk);
        if (vk->qsa_io_map && vk->qsa_io_mem && vk->UnmapMemory) vk->UnmapMemory(vk->dev, vk->qsa_io_mem);
        if (vk->qsa_io_mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->qsa_io_mem, NULL);
        if (vk->qsa_io_buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL);
        if (vk->DestroyPipeline) {
            if (vk->qsa_p_unpack_kv) vk->DestroyPipeline(vk->dev, vk->qsa_p_unpack_kv, NULL);
            if (vk->qsa_p_prefill)   vk->DestroyPipeline(vk->dev, vk->qsa_p_prefill, NULL);
            if (vk->qsa_p_splitkv)   vk->DestroyPipeline(vk->dev, vk->qsa_p_splitkv, NULL);
            if (vk->qsa_p_reduce)    vk->DestroyPipeline(vk->dev, vk->qsa_p_reduce, NULL);
        }
        if (vk->qsa_pipe_layout && vk->DestroyPipelineLayout) {
            vk->DestroyPipelineLayout(vk->dev, vk->qsa_pipe_layout, NULL);
        }
        if (vk->scratch_mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->scratch_mem, NULL);
        if (vk->scratch_buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->scratch_buf, NULL);
        if (vk->io_map && vk->io_mem && vk->UnmapMemory) vk->UnmapMemory(vk->dev, vk->io_mem);
        if (vk->io_mem && vk->FreeMemory)         vk->FreeMemory(vk->dev, vk->io_mem, NULL);
        if (vk->io_buf && vk->DestroyBuffer)      vk->DestroyBuffer(vk->dev, vk->io_buf, NULL);

        if (vk->DestroyPipeline) {
            if (vk->p_quant_x)      vk->DestroyPipeline(vk->dev, vk->p_quant_x, NULL);
            if (vk->p_swiglu_quant) vk->DestroyPipeline(vk->dev, vk->p_swiglu_quant, NULL);
            if (vk->p_down_epi)     vk->DestroyPipeline(vk->dev, vk->p_down_epi, NULL);
            if (vk->p_reduce_y)     vk->DestroyPipeline(vk->dev, vk->p_reduce_y, NULL);
            for (int c = 0; c < 4; c++) {
                for (int n = 0; n < 4; n++) {
                    if (vk->p_gu[c][n])   vk->DestroyPipeline(vk->dev, vk->p_gu[c][n], NULL);
                    if (vk->p_down[c][n]) vk->DestroyPipeline(vk->dev, vk->p_down[c][n], NULL);
                }
            }
        }
        if (vk->pipe_layout && vk->DestroyPipelineLayout) vk->DestroyPipelineLayout(vk->dev, vk->pipe_layout, NULL);
        if (vk->pipe_cache  && vk->DestroyPipelineCache)  vk->DestroyPipelineCache(vk->dev, vk->pipe_cache, NULL);
        if (vk->qpool       && vk->DestroyQueryPool)      vk->DestroyQueryPool(vk->dev, vk->qpool, NULL);
        if (vk->pb_qpool    && vk->DestroyQueryPool)      vk->DestroyQueryPool(vk->dev, vk->pb_qpool, NULL);
        if (vk->tl_sem      && vk->DestroySemaphore)      vk->DestroySemaphore(vk->dev, vk->tl_sem, NULL);
        if (vk->fence       && vk->DestroyFence)          vk->DestroyFence(vk->dev, vk->fence, NULL);
        if (vk->pb_n_cmds_alloc > 0u && vk->cmd_pool && vk->FreeCommandBuffers) {
            vk->FreeCommandBuffers(vk->dev, vk->cmd_pool, vk->pb_n_cmds_alloc, vk->pb_cmds);
            vk->pb_n_cmds_alloc = 0u;
            vk->cmd = VK_NULL_HANDLE;
        } else if (vk->cmd && vk->cmd_pool && vk->FreeCommandBuffers) {
            vk->FreeCommandBuffers(vk->dev, vk->cmd_pool, 1u, &vk->cmd);
        }
        if (vk->cmd_pool && vk->DestroyCommandPool) vk->DestroyCommandPool(vk->dev, vk->cmd_pool, NULL);
        if (vk->DestroyDevice) vk->DestroyDevice(vk->dev, NULL);
    }
    if (vk->instance && vk->DestroyInstance) {
        vk->DestroyInstance(vk->instance, NULL);
    }
    free(vk->h_exp_cache);
    free(vk->h_xht);
    free(vk->h_xkeys);
    free(vk->h_gu_raw);
    free(vk->h_gu_bkt);
    free(vk->h_pmeta);
    free(vk->h_dn_raw);
    free(vk->h_dn_bkt);
    free(vk->h_pair_tok);
    if (vk->dl_handle) (void)dlclose(vk->dl_handle);
    free(vk);
}

static int qvk_find_chunk_for_ptr(const q4_tier2_gpu_vk_t *vk, const uint8_t *ptr,
                                  uint32_t total_bytes, uint64_t *out_bda) {
    if (!vk || !ptr) return -1;
    uintptr_t p = (uintptr_t)ptr;
    for (uint32_t i = 0u; i < vk->n_chunks; i++) {
        uintptr_t base = (uintptr_t)vk->chunks[i].host_ptr;
        if (p >= base && (size_t)(p - base) + (size_t)total_bytes <= vk->chunks[i].size_bytes) {
            if (out_bda) *out_bda = vk->chunks[i].bda + (uint64_t)(p - base);
            return (int)i;
        }
    }
    return -1;
}

static int qvk_import_dmabuf_bda(q4_tier2_gpu_vk_t *vk,
                                 int32_t dmabuf_fd,
                                 size_t size_bytes,
                                 VkBuffer *out_buf,
                                 VkDeviceMemory *out_mem,
                                 uint64_t *out_bda) {
    if (!vk || !vk->dev || dmabuf_fd < 0 || size_bytes == 0u ||
        !out_buf || !out_mem || !out_bda) {
        return -1;
    }
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_bda = 0ULL;

    VkMemoryFdPropertiesKHR fdp;
    memset(&fdp, 0, sizeof(fdp));
    fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (vk->GetMemoryFdPropertiesKHR(
            vk->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            dmabuf_fd, &fdp) != VK_SUCCESS) {
        return -1;
    }

    VkExternalMemoryBufferCreateInfo ext_bci;
    memset(&ext_bci, 0, sizeof(ext_bci));
    ext_bci.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext_bci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext       = &ext_bci;
    bci.size        = (VkDeviceSize)size_bytes;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer sbuf = VK_NULL_HANDLE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, &sbuf) != VK_SUCCESS || sbuf == VK_NULL_HANDLE) {
        return -2;
    }

    VkMemoryDedicatedRequirements ded_req;
    VkMemoryRequirements2 req2;
    memset(&ded_req, 0, sizeof(ded_req));
    memset(&req2, 0, sizeof(req2));
    ded_req.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    req2.sType    = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    req2.pNext    = &ded_req;

    VkBufferMemoryRequirementsInfo2 bmri;
    memset(&bmri, 0, sizeof(bmri));
    bmri.sType  = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    bmri.buffer = sbuf;
    if (vk->GetBufferMemoryRequirements2) {
        vk->GetBufferMemoryRequirements2(vk->dev, &bmri, &req2);
    } else {
        vk->GetBufferMemoryRequirements(vk->dev, sbuf, &req2.memoryRequirements);
    }
    VkMemoryRequirements req = req2.memoryRequirements;

    int mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits & fdp.memoryTypeBits,
                                0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    if (mti < 0) {
        vk->DestroyBuffer(vk->dev, sbuf, NULL);
        return -3;
    }

    VkDeviceMemory smem = VK_NULL_HANDLE;
    bool use_ded = (ded_req.requiresDedicatedAllocation || ded_req.prefersDedicatedAllocation);
    for (int attempt = 0; attempt < 2; attempt++) {
        bool try_ded = (attempt == 0) ? use_ded : !use_ded;
        int dup_fd = dup(dmabuf_fd);
        if (dup_fd < 0) break;

        VkMemoryAllocateFlagsInfo afi;
        memset(&afi, 0, sizeof(afi));
        afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkImportMemoryFdInfoKHR imp;
        memset(&imp, 0, sizeof(imp));
        imp.sType      = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
        imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        imp.fd         = dup_fd;

        VkMemoryDedicatedAllocateInfo dai;
        memset(&dai, 0, sizeof(dai));
        dai.sType  = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dai.buffer = sbuf;

        afi.pNext = &imp;
        imp.pNext = try_ded ? (void *)&dai : NULL;

        VkMemoryAllocateInfo mai;
        memset(&mai, 0, sizeof(mai));
        mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext           = &afi;
        mai.allocationSize  = (req.size > (VkDeviceSize)size_bytes) ? req.size : (VkDeviceSize)size_bytes;
        mai.memoryTypeIndex = (uint32_t)mti;

        if (vk->AllocateMemory(vk->dev, &mai, NULL, &smem) == VK_SUCCESS && smem != VK_NULL_HANDLE) {
            /* Vulkan now owns dup_fd on VK_SUCCESS! */
            break;
        }
        close(dup_fd);
        smem = VK_NULL_HANDLE;
    }
    if (smem == VK_NULL_HANDLE) {
        vk->DestroyBuffer(vk->dev, sbuf, NULL);
        return -4;
    }
    if (vk->BindBufferMemory(vk->dev, sbuf, smem, 0u) != VK_SUCCESS) {
        vk->FreeMemory(vk->dev, smem, NULL);
        vk->DestroyBuffer(vk->dev, sbuf, NULL);
        return -5;
    }

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = sbuf;
    uint64_t bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    if (bda == 0ULL) {
        vk->FreeMemory(vk->dev, smem, NULL);
        vk->DestroyBuffer(vk->dev, sbuf, NULL);
        return -6;
    }
    *out_buf = sbuf;
    *out_mem = smem;
    *out_bda = bda;
    return 0;
}

static uint32_t qvk_register_chunks_impl(void *impl,
                                         const q4_rpc_chunk_desc_t *chunks,
                                         uint32_t num_chunks,
                                         bool verbose) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || !chunks || num_chunks == 0u || vk->device_lost) return 0u;

    uint32_t valid_req = 0u;
    for (uint32_t i = 0u; i < num_chunks && valid_req < QVK_MAX_CHUNKS; i++) {
        if (chunks[i].host_ptr && chunks[i].size_bytes > 0u) valid_req++;
    }
    if (valid_req == 0u) return 0u;

    if (vk->DeviceWaitIdle) (void)vk->DeviceWaitIdle(vk->dev);
    qvk_release_chunks(vk);

    uint32_t added = 0u;
    for (uint32_t i = 0u; i < num_chunks && vk->n_chunks < QVK_MAX_CHUNKS; i++) {
        const q4_rpc_chunk_desc_t *cd = &chunks[i];
        if (!cd->host_ptr || cd->size_bytes == 0u) continue;
        if (cd->dmabuf_fd < 0) goto fail_all;

        VkBuffer sbuf = VK_NULL_HANDLE;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        uint64_t bda = 0ULL;
        if (qvk_import_dmabuf_bda(vk, cd->dmabuf_fd, cd->size_bytes, &sbuf, &smem, &bda) != 0) {
            goto fail_all;
        }

        qvk_chunk_reg_t *cr = &vk->chunks[vk->n_chunks++];
        cr->host_ptr   = cd->host_ptr;
        cr->size_bytes = cd->size_bytes;
        cr->dmabuf_fd  = cd->dmabuf_fd;
        cr->buf        = sbuf;
        cr->mem        = smem;
        cr->bda        = bda;
        added++;
    }

    if (vk->h_exp_cache) {
        memset(vk->h_exp_cache, 0, (size_t)QVK_FITQ_EXP_CACHE_SZ * sizeof(qvk_fitq_exp_cache_entry_t));
    }
    vk->zero_copy_active  = (added > 0u);
    vk->iocoherent_active = (added > 0u);

    if (verbose && added > 0u) {
        fprintf(stderr,
                "[q4-npu] tier2_gpu: backend=vulkan-1.4 registered %u/%u Tier-2 DMA-BUF slabs "
                "(zero_copy=yes, bda=yes, io_coh=yes, bda0=0x%016" PRIx64 ")\n",
                added, num_chunks, vk->chunks[0].bda);
    }
    return added;

fail_all:
    qvk_release_chunks(vk);
    if (verbose) {
        fprintf(stderr, "[q4-npu] tier2_gpu: backend=vulkan-1.4 DMA-BUF zero-copy import failed\n");
    }
    return 0u;
}

static bool qvk_is_iocoherent_impl(const void *impl) {
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    return vk && vk->iocoherent_active && !vk->device_lost;
}

static bool qvk_supports_expert_impl(const void *impl,
                                     const q4_expert_desc_t *ed,
                                     const uint8_t *weights_ptr,
                                     uint32_t inter_dim) {
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    if (!vk || vk->device_lost || !ed || !weights_ptr || vk->n_chunks == 0u) return false;
    if (ed->layout_mode != Q4_LAYOUT_HVX_FITQ32) return false;
    if (!q4_tier2_gpu_supports_desc(ed, inter_dim)) return false;
    return qvk_find_chunk_for_ptr(vk, weights_ptr, ed->total_bytes, NULL) >= 0;
}

static int qvk_read_validate_hdr(const uint8_t *mat_base, uint32_t mat_max_bytes,
                                 uint32_t exp_rows, uint32_t exp_cols,
                                 q4_fitq_mat_hdr_t *hdr) {
    if (!mat_base || mat_max_bytes < 128u || !hdr) return -1;
    memcpy(hdr, mat_base, sizeof(*hdr));
    if (hdr->magic != Q4_FITQ_MAT_MAGIC) return -1;
    const uint32_t nw = fitq_tile_words((int)hdr->code_id);
    if (nw == 0u) return -1;
    if (hdr->n_rows != exp_rows || hdr->n_cols != exp_cols) return -1;
    if (hdr->rot_in > 512u || hdr->rot_out > 512u) return -1;
    if (hdr->rot_in > 1u && ((hdr->rot_in & (hdr->rot_in - 1u)) != 0u || (exp_cols % hdr->rot_in) != 0u)) return -1;
    if (hdr->rot_out > 1u && ((hdr->rot_out & (hdr->rot_out - 1u)) != 0u || (512u % hdr->rot_out) != 0u)) return -1;
    const uint64_t tile_bytes = (uint64_t)(exp_rows >> 9) * (uint64_t)(exp_cols >> 4) * (uint64_t)nw * 128ULL;
    const uint64_t srow_bytes = (uint64_t)exp_rows * 2ULL;
    if (hdr->tiles_off < 128u || (hdr->tiles_off & 127u) != 0u ||
        (uint64_t)hdr->tiles_off + tile_bytes > (uint64_t)mat_max_bytes) return -1;
    if (hdr->srow_off < 128u || (hdr->srow_off & 127u) != 0u ||
        (uint64_t)hdr->srow_off + srow_bytes > (uint64_t)mat_max_bytes) return -1;
    if (hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) {
        if (hdr->insign_off < 128u || (hdr->insign_off & 127u) != 0u ||
            (uint64_t)hdr->insign_off + (exp_cols >> 3) > (uint64_t)mat_max_bytes) return -1;
    }
    if (hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        if (hdr->outsign_off < 128u || (hdr->outsign_off & 127u) != 0u ||
            (uint64_t)hdr->outsign_off + (exp_rows >> 3) > (uint64_t)mat_max_bytes) return -1;
    }
    return 0;
}

static uint32_t qvk_alloc_xslot_o1(int32_t *xht,
                                   qvk_xslot_key_t *keys,
                                   qvk_fitq_quant_x_desc_t *qdesc,
                                   uint32_t *io_nxs,
                                   uint32_t max_xs,
                                   uint32_t tok,
                                   uint16_t rot_in,
                                   uint8_t  has_signs,
                                   uint64_t sign_lo,
                                   uint64_t sign_hi,
                                   uint64_t insign_bda) {
    const uint64_t hk = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL) ^
                        ((uint64_t)rot_in << 32) ^ sign_lo ^ (sign_hi >> 1) ^ (uint64_t)has_signs;
    uint32_t idx = (uint32_t)(hk ^ (hk >> 32)) & (QVK_FITQ_XHT_SIZE - 1u);
    for (uint32_t probe = 0u; probe < QVK_FITQ_XHT_SIZE; probe++) {
        int32_t cur = xht[idx];
        if (cur < 0) {
            uint32_t n = *io_nxs;
            if (n >= max_xs) return UINT32_MAX;
            *io_nxs = n + 1u;
            xht[idx] = (int32_t)n;
            keys[n].tok       = tok;
            keys[n].rot_in    = rot_in;
            keys[n].has_signs = has_signs;
            keys[n].sign_lo   = sign_lo;
            keys[n].sign_hi   = sign_hi;
            qdesc[n].insign_bda = has_signs ? insign_bda : 0ULL;
            qdesc[n].tok        = tok;
            qdesc[n].rot_in     = rot_in;
            qdesc[n].flags      = has_signs ? 1u : 0u;
            qdesc[n].pad[0]     = 0u;
            qdesc[n].pad[1]     = 0u;
            qdesc[n].pad[2]     = 0u;
            return n;
        }
        const qvk_xslot_key_t *k = &keys[(uint32_t)cur];
        if (k->tok == tok && k->rot_in == rot_in &&
            k->has_signs == has_signs &&
            k->sign_lo == sign_lo && k->sign_hi == sign_hi) {
            return (uint32_t)cur;
        }
        idx = (idx + 1u) & (QVK_FITQ_XHT_SIZE - 1u);
    }
    return UINT32_MAX;
}

static inline void qvk_cmd_barrier(q4_tier2_gpu_vk_t *vk,
                                   VkAccessFlags src_acc, VkAccessFlags dst_acc) {
    VkMemoryBarrier mb;
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.pNext         = NULL;
    mb.srcAccessMask = src_acc;
    mb.dstAccessMask = dst_acc;
    vk->CmdPipelineBarrier(vk->cmd,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           0u, 1u, &mb, 0u, NULL, 0u, NULL);
}

static inline void qvk_prof_begin(q4_tier2_gpu_vk_t *vk, bool do_prof, uint32_t ts_id) {
    if (do_prof && vk->qpool && vk->CmdWriteTimestamp) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->qpool, ts_id * 2u);
    }
}

static inline void qvk_prof_end(q4_tier2_gpu_vk_t *vk, bool do_prof, uint32_t ts_id, uint32_t *mask) {
    if (do_prof && vk->qpool && vk->CmdWriteTimestamp) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk->qpool, ts_id * 2u + 1u);
        *mask |= (1u << ts_id);
    }
}

static int qvk_submit_async_impl(void *impl,
                                 const float *x_in,
                                 const float *weights_in,
                                 uint32_t batch_k,
                                 const q4_tier2_job_t *jobs,
                                 uint32_t n_jobs) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || vk->device_lost || vk->has_inflight || vk->pb_has_inflight ||
        !x_in || !weights_in || !jobs || n_jobs == 0u ||
        batch_k == 0u || batch_k > Q4_MAX_BATCH_K) {
        return -1;
    }

    uint64_t t0 = q4_now_ns();
    const uint32_t max_strip = (vk->max_strip >= 1u && vk->max_strip <= QVK_FITQ_STRIP_MAX_T)
                             ? vk->max_strip : QVK_FITQ_STRIP_MAX_T;

    /* Power hygiene: FREQUENCY_MAX strictly during K >= 16 prefill bursts, DEFAULT otherwise */
    qvk_set_perf_hint(vk, batch_k >= 16u);

    /* Validate all jobs are FITQ32 and count total pairs */
    uint32_t total_pairs_all = 0u;
    for (uint32_t ji = 0u; ji < n_jobs; ji++) {
        const q4_expert_desc_t *ed = jobs[ji].desc;
        if (!ed || ed->layout_mode != Q4_LAYOUT_HVX_FITQ32) {
            atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
            return -1;
        }
        const float *wr = weights_in + (size_t)jobs[ji].mb_entry_idx * batch_k;
        for (uint32_t t = 0u; t < batch_k; t++) {
            if (wr[t] != 0.0f) total_pairs_all++;
        }
    }
    if (total_pairs_all == 0u) {
        vk->inflight_pairs     = 0u;
        vk->inflight_experts   = 0u;
        vk->inflight_batch_k   = batch_k;
        vk->inflight_xslots    = 0u;
        vk->inflight_gu_total  = 0u;
        vk->inflight_gu_t2     = 0u;
        vk->inflight_prof_mask = 0u;
        vk->inflight_bytes     = 0ULL;
        vk->inflight_t0_ns     = t0;
        vk->inflight_t_prep_ns = q4_now_ns();
        vk->has_inflight       = true;
        return 0;
    }

    /* Direct write x_in -> persistent mapped type[6] d_fxin (0 copy command!) */
    const size_t fxin_bytes = (size_t)batch_k * QVK_DIM * sizeof(float);
    memcpy(vk->io_map + vk->io_off_fxin, x_in, fxin_bytes);

    /* Begin ONE single VkCommandBuffer covering ALL sub-batches + HPM bind! */
    if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS) {
        atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) {
        atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
        VkTileMemoryBindInfoQCOM bi;
        bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
        bi.pNext  = NULL;
        bi.memory = vk->scratch_mem;
        vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
    }

    const bool prof_req = (vk->prof_enabled && vk->qpool != VK_NULL_HANDLE && total_pairs_all <= QVK_FITQ_CAP_PAIRS);
    if (prof_req && vk->CmdResetQueryPool) {
        vk->CmdResetQueryPool(vk->cmd, vk->qpool, 0u, QVK_PROF_QUERY_SLOTS);
    }

    /* Constant BDA addresses across Domains 2 and 3 */
    const uint64_t bda_fxin      = vk->io_bda      + (uint64_t)vk->io_off_fxin;
    const uint64_t bda_fyout     = vk->io_bda      + (uint64_t)vk->io_off_fyout;
    const uint64_t bda_fmeta     = vk->io_bda      + (uint64_t)vk->io_off_fmeta;
    const uint64_t bda_fxq       = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fxq;
    const uint64_t bda_fxsc      = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fxsc;
    const uint64_t bda_fxsum     = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fxsum;
    const uint64_t bda_fhq       = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fhq;
    const uint64_t bda_fhsc      = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fhsc;
    const uint64_t bda_fhsum     = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fhsum;
    const uint64_t bda_fgu_i32   = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fgu_i32;
    const uint64_t bda_fdown_i32 = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fdown_i32;
    const uint64_t bda_fypair    = vk->scratch_bda + (uint64_t)vk->hpm_layout.off_fypair;

    uint32_t meta_cursor    = 0u;
    uint32_t subbatch_idx   = 0u;
    uint32_t ji_cursor      = 0u;
    uint32_t sum_pairs      = 0u;
    uint32_t sum_experts    = 0u;
    uint32_t sum_xslots     = 0u;
    uint32_t sum_gu_total   = 0u;
    uint32_t sum_gu_t2      = 0u;
    uint32_t prof_mask      = 0u;
    uint64_t sum_bytes      = 0ULL;
    uint64_t exp_hits       = 0ULL;
    uint64_t exp_misses     = 0ULL;

    while (ji_cursor < n_jobs) {
        /* 1. Determine sub-batch job slice fitting inside single-slab HPM (<= 512 pairs/strips) */
        uint32_t sb_pairs  = 0u;
        uint32_t sb_strips = 0u;
        uint32_t ji_end    = ji_cursor;
        while (ji_end < n_jobs) {
            const float *wr = weights_in + (size_t)jobs[ji_end].mb_entry_idx * batch_k;
            uint32_t nt = 0u;
            for (uint32_t t = 0u; t < batch_k; t++) {
                if (wr[t] != 0.0f) nt++;
            }
            if (nt == 0u) { ji_end++; continue; }
            const uint32_t st = (nt + max_strip - 1u) / max_strip;
            if (sb_pairs > 0u &&
                (sb_pairs + nt > QVK_FITQ_CAP_PAIRS || sb_strips + st > QVK_FITQ_CAP_STRIPS)) {
                break;
            }
            sb_pairs  += nt;
            sb_strips += st;
            ji_end++;
        }
        if (sb_pairs == 0u) break;

        /* 2. Build metadata directly inside persistent mapped type[6] d_fmeta[meta_cursor..] */
        int32_t             *xht     = vk->h_xht;
        qvk_xslot_key_t     *xkeys   = vk->h_xkeys;
        qvk_fitq_gu_task_t  *gu_raw  = vk->h_gu_raw;
        uint8_t             *gu_bkt  = vk->h_gu_bkt;
        qvk_fitq_down_task_t *dn_raw = vk->h_dn_raw;
        uint8_t             *dn_bkt  = vk->h_dn_bkt;
        memset(xht, -1, (size_t)QVK_FITQ_XHT_SIZE * sizeof(int32_t));

        const uint32_t off_qdesc = qvk_align64(meta_cursor);
        if (off_qdesc + QVK_FITQ_CAP_XSLOTS * (uint32_t)sizeof(qvk_fitq_quant_x_desc_t) > QVK_IO_META_BYTES) {
            goto fail_record;
        }
        qvk_fitq_quant_x_desc_t *qdesc0 = (qvk_fitq_quant_x_desc_t *)(void *)(vk->io_map + vk->io_off_fmeta + off_qdesc);

        /* 16 pure-INT32 buckets: bucket = (code_id << 2) | (nt - 1), ZERO float fallback! */
        uint32_t gu_cnt[16];
        uint32_t dn_cnt[16];
        memset(gu_cnt, 0, sizeof(gu_cnt));
        memset(dn_cnt, 0, sizeof(dn_cnt));
        uint32_t n_gu_raw = 0u, n_dn_raw = 0u;
        uint32_t n_xs = 0u;
        uint32_t pi   = 0u;

        uint32_t ji_done = ji_cursor;
        for (; ji_done < ji_end; ji_done++) {
            const q4_tier2_job_t *j = &jobs[ji_done];
            const q4_expert_desc_t *ed = j->desc;
            const float *wr = weights_in + (size_t)j->mb_entry_idx * batch_k;
            uint16_t act_tok[Q4_MAX_BATCH_K];
            float    act_w[Q4_MAX_BATCH_K];
            uint32_t nt_exp = 0u;
            for (uint32_t t = 0u; t < batch_k; t++) {
                if (wr[t] != 0.0f) {
                    act_tok[nt_exp] = (uint16_t)t;
                    act_w[nt_exp]   = wr[t];
                    nt_exp++;
                }
            }
            if (nt_exp == 0u) continue;

            /* If adding this expert's worst-case unique xslots could exceed cap_xs, split here! */
            if (pi > 0u && n_xs + 2u * nt_exp > QVK_FITQ_CAP_XSLOTS) {
                break;
            }

            /* O(1) eviction-safe metadata cache keyed by (ed, weights_ptr) with pre-resolved 64-bit BDAs */
            const uint32_t eidx = (uint32_t)((uintptr_t)ed / sizeof(q4_expert_desc_t)) &
                                  (QVK_FITQ_EXP_CACHE_SZ - 1u);
            qvk_fitq_exp_cache_entry_t *ce = &vk->h_exp_cache[eidx];
            if (ce->ed == ed && ce->weights_ptr == j->weights_ptr) {
                exp_hits++;
            } else {
                uint64_t base_bda = 0ULL;
                if (qvk_find_chunk_for_ptr(vk, j->weights_ptr, ed->total_bytes, &base_bda) < 0 ||
                    ed->gate_off >= ed->total_bytes ||
                    ed->up_off >= ed->total_bytes ||
                    ed->down_off >= ed->total_bytes) {
                    goto fail_record;
                }
                const uint8_t *gb = j->weights_ptr + ed->gate_off;
                const uint8_t *ub = j->weights_ptr + ed->up_off;
                const uint8_t *db = j->weights_ptr + ed->down_off;
                q4_fitq_mat_hdr_t hg, hu, hd;
                if (qvk_read_validate_hdr(gb, ed->total_bytes - ed->gate_off, 512u, 2048u, &hg) != 0 ||
                    qvk_read_validate_hdr(ub, ed->total_bytes - ed->up_off,   512u, 2048u, &hu) != 0 ||
                    qvk_read_validate_hdr(db, ed->total_bytes - ed->down_off, 2048u, 512u, &hd) != 0) {
                    goto fail_record;
                }
                const uint8_t *g_ins = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (gb + hg.insign_off) : NULL;
                const uint8_t *u_ins = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (ub + hu.insign_off) : NULL;
                uint64_t g_lo = 0ULL, g_hi = 0ULL, u_lo = 0ULL, u_hi = 0ULL;
                if (g_ins) q4_tier2_gpu_hash128(g_ins, 256u, &g_lo, &g_hi);
                const bool gu_same_sign = (g_ins == NULL && u_ins == NULL) ||
                                          (g_ins != NULL && u_ins != NULL &&
                                           (g_ins == u_ins || memcmp(g_ins, u_ins, 256u) == 0));
                if (gu_same_sign) {
                    u_lo = g_lo; u_hi = g_hi;
                } else if (u_ins) {
                    q4_tier2_gpu_hash128(u_ins, 256u, &u_lo, &u_hi);
                }
                const bool gu_same_x = gu_same_sign && (hg.rot_in == hu.rot_in);

                const uint64_t g_base = base_bda + (uint64_t)ed->gate_off;
                const uint64_t u_base = base_bda + (uint64_t)ed->up_off;
                const uint64_t d_base = base_bda + (uint64_t)ed->down_off;

                ce->ed          = ed;
                ce->weights_ptr = j->weights_ptr;
                ce->g_sh_lo     = g_lo;
                ce->g_sh_hi     = g_hi;
                ce->u_sh_lo     = u_lo;
                ce->u_sh_hi     = u_hi;
                ce->g_tiles_bda = g_base + (uint64_t)hg.tiles_off;
                ce->g_srow_bda  = g_base + (uint64_t)hg.srow_off;
                ce->g_ins_bda   = g_ins ? (g_base + (uint64_t)hg.insign_off) : 0ULL;
                ce->g_os_bda    = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (g_base + (uint64_t)hg.outsign_off) : 0ULL;
                ce->u_tiles_bda = u_base + (uint64_t)hu.tiles_off;
                ce->u_srow_bda  = u_base + (uint64_t)hu.srow_off;
                ce->u_ins_bda   = u_ins ? (u_base + (uint64_t)hu.insign_off) : 0ULL;
                ce->u_os_bda    = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (u_base + (uint64_t)hu.outsign_off) : 0ULL;
                ce->d_tiles_bda = d_base + (uint64_t)hd.tiles_off;
                ce->d_srow_bda  = d_base + (uint64_t)hd.srow_off;
                ce->d_ins_bda   = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (d_base + (uint64_t)hd.insign_off)  : 0ULL;
                ce->d_os_bda    = (hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (d_base + (uint64_t)hd.outsign_off) : 0ULL;
                ce->g_unit      = hg.unit_f32;
                ce->u_unit      = hu.unit_f32;
                ce->d_unit      = hd.unit_f32;
                ce->g_c256_eff  = (hg.code_id == FITQ_CODE_T4) ? hg.c256 : (hg.c256 - 32768);
                ce->u_c256_eff  = (hu.code_id == FITQ_CODE_T4) ? hu.c256 : (hu.c256 - 32768);
                ce->d_c256_eff  = (hd.code_id == FITQ_CODE_T4) ? hd.c256 : (hd.c256 - 32768);
                ce->g_rot_in    = hg.rot_in;
                ce->g_rot_out   = hg.rot_out;
                ce->u_rot_in    = hu.rot_in;
                ce->u_rot_out   = hu.rot_out;
                ce->d_rot_in    = hd.rot_in;
                ce->d_rot_out   = hd.rot_out;
                ce->g_code_id   = (uint8_t)hg.code_id;
                ce->u_code_id   = (uint8_t)hu.code_id;
                ce->d_code_id   = (uint8_t)hd.code_id;
                ce->flags       = (uint8_t)((g_ins ? 1u : 0u) | (u_ins ? 2u : 0u) | (gu_same_x ? 4u : 0u));
                exp_misses++;
            }

            const uint8_t  g_hs      = (ce->flags & 1u) ? 1u : 0u;
            const uint8_t  u_hs      = (ce->flags & 2u) ? 1u : 0u;
            const bool     gu_same_x = (ce->flags & 4u) != 0u;
            const uint32_t rot_pk0   = (uint32_t)ce->g_rot_out | ((uint32_t)ce->u_rot_out << 16);
            const uint32_t rot_pk1   = (uint32_t)ce->d_rot_in  | ((uint32_t)ce->d_rot_out << 16);
            const uint32_t pm_flags  = (uint32_t)(ce->g_code_id & 3u) |
                                       ((uint32_t)(ce->u_code_id & 3u) << 2) |
                                       ((uint32_t)(ce->d_code_id & 3u) << 4);

            for (uint32_t off = 0u; off < nt_exp; off += max_strip) {
                const uint32_t snt   = (nt_exp - off >= max_strip) ? max_strip : (nt_exp - off);
                const uint32_t pbase = pi;
                uint32_t gx[4], ux[4];
                for (uint32_t m = 0u; m < snt; m++) {
                    const uint32_t tok = act_tok[off + m];
                    uint32_t gxs = qvk_alloc_xslot_o1(xht, xkeys, qdesc0, &n_xs, QVK_FITQ_CAP_XSLOTS,
                                                      tok, ce->g_rot_in, g_hs,
                                                      ce->g_sh_lo, ce->g_sh_hi, ce->g_ins_bda);
                    uint32_t uxs = gu_same_x
                        ? gxs
                        : qvk_alloc_xslot_o1(xht, xkeys, qdesc0, &n_xs, QVK_FITQ_CAP_XSLOTS,
                                             tok, ce->u_rot_in, u_hs,
                                             ce->u_sh_lo, ce->u_sh_hi, ce->u_ins_bda);
                    if (gxs == UINT32_MAX || uxs == UINT32_MAX) goto fail_record;
                    gx[m] = gxs;
                    ux[m] = uxs;

                    qvk_fitq_pair_meta_t *pm = &vk->h_pmeta[pi];
                    pm->g_srow_bda   = ce->g_srow_bda;
                    pm->g_os_bda     = ce->g_os_bda;
                    pm->u_srow_bda   = ce->u_srow_bda;
                    pm->u_os_bda     = ce->u_os_bda;
                    pm->d_insign_bda = ce->d_ins_bda;
                    pm->d_srow_bda   = ce->d_srow_bda;
                    pm->d_os_bda     = ce->d_os_bda;
                    pm->g_xslot      = gxs;
                    pm->u_xslot      = uxs;
                    pm->g_unit       = ce->g_unit;
                    pm->g_c256_eff   = ce->g_c256_eff;
                    pm->u_unit       = ce->u_unit;
                    pm->u_c256_eff   = ce->u_c256_eff;
                    pm->d_unit       = ce->d_unit;
                    pm->d_c256_eff   = ce->d_c256_eff;
                    pm->router_w     = act_w[off + m];
                    pm->rot_packed0  = rot_pk0;
                    pm->rot_packed1  = rot_pk1;
                    pm->flags        = pm_flags;
                    memset(pm->pad, 0, sizeof(pm->pad));
                    vk->h_pair_tok[pi] = (uint16_t)tok;
                    pi++;
                }
                for (uint32_t m = snt; m < 4u; m++) {
                    gx[m] = gx[0];
                    ux[m] = ux[0];
                }

                /* Gate task -> pure-INT32 K_SPLIT=1 bucket (code_id << 2) | (snt - 1) */
                {
                    qvk_fitq_gu_task_t *gt = &gu_raw[n_gu_raw];
                    gt->tiles_bda = ce->g_tiles_bda;
                    gt->pair_base = pbase;
                    gt->meta      = (uint32_t)(ce->g_code_id & 3u) | ((snt - 1u) << 2) | (0u << 4);
                    memcpy(gt->x_slot, gx, sizeof(gx));
                    uint8_t bk = (uint8_t)(((ce->g_code_id & 3u) << 2) | (snt - 1u));
                    gu_bkt[n_gu_raw++] = bk;
                    gu_cnt[bk]++;
                }
                /* Up task -> pure-INT32 K_SPLIT=1 bucket */
                {
                    qvk_fitq_gu_task_t *ut = &gu_raw[n_gu_raw];
                    ut->tiles_bda = ce->u_tiles_bda;
                    ut->pair_base = pbase;
                    ut->meta      = (uint32_t)(ce->u_code_id & 3u) | ((snt - 1u) << 2) | (1u << 4);
                    memcpy(ut->x_slot, ux, sizeof(ux));
                    uint8_t bk = (uint8_t)(((ce->u_code_id & 3u) << 2) | (snt - 1u));
                    gu_bkt[n_gu_raw++] = bk;
                    gu_cnt[bk]++;
                }
                /* Down task -> pure-INT32 4-band bucket */
                {
                    qvk_fitq_down_task_t *dt = &dn_raw[n_dn_raw];
                    dt->tiles_bda = ce->d_tiles_bda;
                    dt->pair_base = pbase;
                    dt->meta      = (uint32_t)(ce->d_code_id & 3u) | ((snt - 1u) << 2);
                    uint8_t bk = (uint8_t)(((ce->d_code_id & 3u) << 2) | (snt - 1u));
                    dn_bkt[n_dn_raw++] = bk;
                    dn_cnt[bk]++;
                }
            }
            sum_experts++;
            sum_bytes += ed->total_bytes;
        }
        ji_cursor = ji_done;
        if (pi == 0u) continue;

        /* Pack remaining 4 metadata sections directly in persistent mapped d_fmeta (0 upload!) */
        const uint32_t off_gu    = qvk_align64(off_qdesc + n_xs     * (uint32_t)sizeof(qvk_fitq_quant_x_desc_t));
        const uint32_t off_pmeta = qvk_align64(off_gu    + n_gu_raw * (uint32_t)sizeof(qvk_fitq_gu_task_t));
        const uint32_t off_dn    = qvk_align64(off_pmeta + pi       * (uint32_t)sizeof(qvk_fitq_pair_meta_t));
        const uint32_t off_csr   = qvk_align64(off_dn    + n_dn_raw * (uint32_t)sizeof(qvk_fitq_down_task_t));
        const uint32_t csr_bytes = (2u * batch_k + pi) * (uint32_t)sizeof(uint32_t);
        const uint32_t end_meta  = qvk_align64(off_csr + csr_bytes);
        if (end_meta > QVK_IO_META_BYTES) goto fail_record;
        meta_cursor = end_meta;

        uint8_t *mbase = vk->io_map + vk->io_off_fmeta;
        qvk_fitq_gu_task_t *gu_dst = (qvk_fitq_gu_task_t *)(void *)(mbase + off_gu);
        uint32_t gu_off[16], gu_cur[16];
        uint32_t gacc = 0u;
        for (int bi = 0; bi < 16; bi++) { gu_off[bi] = gu_cur[bi] = gacc; gacc += gu_cnt[bi]; }
        for (uint32_t i = 0u; i < n_gu_raw; i++) {
            gu_dst[gu_cur[gu_bkt[i]]++] = gu_raw[i];
        }

        memcpy(mbase + off_pmeta, vk->h_pmeta, (size_t)pi * sizeof(qvk_fitq_pair_meta_t));

        qvk_fitq_down_task_t *dn_dst = (qvk_fitq_down_task_t *)(void *)(mbase + off_dn);
        uint32_t dn_off[16], dn_cur[16];
        uint32_t dacc = 0u;
        for (int bi = 0; bi < 16; bi++) { dn_off[bi] = dn_cur[bi] = dacc; dacc += dn_cnt[bi]; }
        for (uint32_t i = 0u; i < n_dn_raw; i++) {
            dn_dst[dn_cur[dn_bkt[i]]++] = dn_raw[i];
        }

        uint32_t *csr_base = (uint32_t *)(void *)(mbase + off_csr);
        uint32_t *csr_off  = csr_base;
        uint32_t *csr_cnt  = csr_base + batch_k;
        uint32_t *csr_pids = csr_base + 2u * batch_k;
        memset(csr_cnt, 0, (size_t)batch_k * sizeof(uint32_t));
        for (uint32_t p = 0u; p < pi; p++) {
            uint32_t tok = vk->h_pair_tok[p];
            if (tok < batch_k) csr_cnt[tok]++;
        }
        uint32_t csr_cur[Q4_MAX_BATCH_K];
        uint32_t acc_off = 0u;
        for (uint32_t t = 0u; t < batch_k; t++) {
            csr_off[t] = acc_off;
            csr_cur[t] = acc_off;
            acc_off += csr_cnt[t];
        }
        for (uint32_t p = 0u; p < pi; p++) {
            uint32_t tok = vk->h_pair_tok[p];
            if (tok < batch_k) csr_pids[csr_cur[tok]++] = p;
        }

        /* If starting a subsequent sub-batch inside the same cmdbuf, fence HPM reuse! */
        if (subbatch_idx > 0u) {
            qvk_cmd_barrier(vk,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }

        const bool do_prof = prof_req && (subbatch_idx == 0u);
        qvk_fitq_push_t push;
        memset(&push, 0, sizeof(push));

        /* ---- Stage 0: vk_fitq_quant_x (type[6] d_fxin -> HPM d_fxq/sc/sum) ---- */
        push.meta_bda = bda_fmeta + (uint64_t)off_qdesc;
        push.buf0_bda = bda_fxin;
        push.buf1_bda = bda_fxq;
        push.aux0_bda = bda_fxsc;
        push.aux1_bda = bda_fxsum;
        push.param0   = n_xs;
        push.param1   = 0u;
        qvk_prof_begin(vk, do_prof, QVK_TS_S0_QX);
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_quant_x);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, 1u, n_xs, 1u);
        qvk_prof_end(vk, do_prof, QVK_TS_S0_QX, &prof_mask);

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        /* ---- Stage 1: Up to 16 pure-INT32 K_SPLIT=4 GU buckets (all 4 codes, NT=1..4) ---- */
        push.buf0_bda = bda_fxq;
        push.buf1_bda = bda_fgu_i32;
        push.aux0_bda = 0ULL;
        push.aux1_bda = 0ULL;
        /* t2 buckets (code 0, nt=1..4) individually profiled */
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            if (gu_cnt[ni] == 0u) continue;
            push.meta_bda = bda_fmeta + (uint64_t)off_gu + (uint64_t)gu_off[ni] * sizeof(qvk_fitq_gu_task_t);
            push.param0   = gu_cnt[ni];
            qvk_prof_begin(vk, do_prof, QVK_TS_S1_GU1 + ni);
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_gu[0][ni]);
            vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, gu_cnt[ni], 1u, 4u);
            qvk_prof_end(vk, do_prof, QVK_TS_S1_GU1 + ni, &prof_mask);
        }
        /* t2p5, t3, t4 buckets (codes 1..3, nt=1..4) grouped under S1_GUG profiler counter */
        uint32_t gu_other_cnt = 0u;
        for (uint32_t bi = 4u; bi < 16u; bi++) gu_other_cnt += gu_cnt[bi];
        if (gu_other_cnt > 0u) {
            qvk_prof_begin(vk, do_prof, QVK_TS_S1_GUG);
            for (uint32_t ci = 1u; ci < 4u; ci++) {
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    uint32_t bi = (ci << 2) | ni;
                    if (gu_cnt[bi] == 0u) continue;
                    push.meta_bda = bda_fmeta + (uint64_t)off_gu + (uint64_t)gu_off[bi] * sizeof(qvk_fitq_gu_task_t);
                    push.param0   = gu_cnt[bi];
                    vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_gu[ci][ni]);
                    vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                    vk->CmdDispatch(vk->cmd, gu_cnt[bi], 1u, 4u);
                }
            }
            qvk_prof_end(vk, do_prof, QVK_TS_S1_GUG, &prof_mask);
        }

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        /* ---- Stage 2: Unified ALL-4-CODE SwiGLU + Down FWHT + Quant (HPM d_fgu_i32 -> HPM d_fhq/sc/sum) ---- */
        push.meta_bda = bda_fmeta + (uint64_t)off_pmeta;
        push.buf0_bda = bda_fgu_i32;
        push.buf1_bda = bda_fhq;
        push.aux0_bda = bda_fxsc;
        push.aux1_bda = bda_fxsum;
        push.aux2_bda = bda_fhsc;
        push.aux3_bda = bda_fhsum;
        push.param0   = pi;
        push.param1   = 0u;
        qvk_prof_begin(vk, do_prof, QVK_TS_S2_SWG);
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_swiglu_quant);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, 1u, pi, 1u);
        qvk_prof_end(vk, do_prof, QVK_TS_S2_SWG, &prof_mask);

        /* LIFETIME ALIAS BARRIER M2: Stage-2 reads on Phase-A d_fgu_i32 complete before Phase-B d_fdown_i32 writes! */
        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        /* ---- Stage 3: Up to 16 pure-INT32 4-band Down buckets (all 4 codes, NT=1..4) ---- */
        push.buf0_bda = bda_fhq;
        push.buf1_bda = bda_fdown_i32;
        push.aux0_bda = 0ULL;
        push.aux1_bda = 0ULL;
        push.aux2_bda = 0ULL;
        push.aux3_bda = 0ULL;
        for (uint32_t ni = 0u; ni < 4u; ni++) {
            if (dn_cnt[ni] == 0u) continue;
            push.meta_bda = bda_fmeta + (uint64_t)off_dn + (uint64_t)dn_off[ni] * sizeof(qvk_fitq_down_task_t);
            push.param0   = dn_cnt[ni];
            qvk_prof_begin(vk, do_prof, QVK_TS_S3_DN1 + ni);
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_down[0][ni]);
            vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, dn_cnt[ni], 1u, 4u);
            qvk_prof_end(vk, do_prof, QVK_TS_S3_DN1 + ni, &prof_mask);
        }
        uint32_t dn_other_cnt = 0u;
        for (uint32_t bi = 4u; bi < 16u; bi++) dn_other_cnt += dn_cnt[bi];
        if (dn_other_cnt > 0u) {
            qvk_prof_begin(vk, do_prof, QVK_TS_S3_DNG);
            for (uint32_t ci = 1u; ci < 4u; ci++) {
                for (uint32_t ni = 0u; ni < 4u; ni++) {
                    uint32_t bi = (ci << 2) | ni;
                    if (dn_cnt[bi] == 0u) continue;
                    push.meta_bda = bda_fmeta + (uint64_t)off_dn + (uint64_t)dn_off[bi] * sizeof(qvk_fitq_down_task_t);
                    push.param0   = dn_cnt[bi];
                    vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_down[ci][ni]);
                    vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                    vk->CmdDispatch(vk->cmd, dn_cnt[bi], 1u, 4u);
                }
            }
            qvk_prof_end(vk, do_prof, QVK_TS_S3_DNG, &prof_mask);
        }

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        /* ---- Stage 3f: Unified ALL-4-CODE Down epilogue (HPM d_fdown_i32 -> HPM d_fypair) ---- */
        push.meta_bda = bda_fmeta + (uint64_t)off_pmeta;
        push.buf0_bda = bda_fdown_i32;
        push.buf1_bda = bda_fypair;
        push.aux0_bda = bda_fhsc;
        push.aux1_bda = bda_fhsum;
        push.param0   = pi;
        push.param1   = 0u;
        qvk_prof_begin(vk, do_prof, QVK_TS_S3_EPI);
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_down_epi);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, 1u, pi, 4u);
        qvk_prof_end(vk, do_prof, QVK_TS_S3_EPI, &prof_mask);

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        /* ---- Stage 4: Deterministic ascending-expert CSR reduce (HPM d_fypair -> type[6] d_fyout) ---- */
        push.meta_bda = bda_fmeta + (uint64_t)off_csr;
        push.buf0_bda = bda_fypair;
        push.buf1_bda = bda_fyout;
        push.aux0_bda = 0ULL;
        push.aux1_bda = 0ULL;
        push.param0   = batch_k;
        push.param1   = (subbatch_idx > 0u) ? 1u : 0u;
        qvk_prof_begin(vk, do_prof, QVK_TS_S4_RED);
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->p_reduce_y);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, QVK_DIM / 64u, batch_k, 1u);
        qvk_prof_end(vk, do_prof, QVK_TS_S4_RED, &prof_mask);

        sum_pairs    += pi;
        sum_xslots   += n_xs;
        sum_gu_total += n_gu_raw;
        sum_gu_t2    += gu_cnt[0] + gu_cnt[1] + gu_cnt[2] + gu_cnt[3];
        subbatch_idx++;
    }

    if (exp_hits)   atomic_fetch_add_explicit(&vk->stat_exp_cache_hits,   exp_hits,   memory_order_relaxed);
    if (exp_misses) atomic_fetch_add_explicit(&vk->stat_exp_cache_misses, exp_misses, memory_order_relaxed);

    if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) goto fail_submit;

    /* Flush ONLY if non-coherent fallback memory type (0 overhead on Adreno type[6]!) */
    if (!vk->io_coherent && vk->FlushMappedMemoryRanges) {
        VkMappedMemoryRange rng;
        memset(&rng, 0, sizeof(rng));
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = vk->io_mem;
        rng.offset = 0u;
        rng.size   = VK_WHOLE_SIZE;
        (void)vk->FlushMappedMemoryRanges(vk->dev, 1u, &rng);
    }

    /* ONE single vkQueueSubmit (Timeline Semaphore preferred, VkFence fallback) */
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &vk->cmd;

    VkResult sr;
    if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
        uint64_t next_val = vk->tl_val + 1ULL;
        VkTimelineSemaphoreSubmitInfo tsi;
        memset(&tsi, 0, sizeof(tsi));
        tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1u;
        tsi.pSignalSemaphoreValues    = &next_val;
        si.pNext                      = &tsi;
        si.signalSemaphoreCount       = 1u;
        si.pSignalSemaphores          = &vk->tl_sem;
        sr = vk->QueueSubmit(vk->queue, 1u, &si, VK_NULL_HANDLE);
        if (sr == VK_SUCCESS) vk->tl_val = next_val;
    } else {
        (void)vk->ResetFences(vk->dev, 1u, &vk->fence);
        sr = vk->QueueSubmit(vk->queue, 1u, &si, vk->fence);
    }

    if (sr != VK_SUCCESS) {
        /* Guardrail G6 (llama.cpp#30649): NEVER call vkGetDeviceFaultInfoEXT! */
        if (sr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        goto fail_submit;
    }

    vk->inflight_pairs     = sum_pairs;
    vk->inflight_experts   = sum_experts;
    vk->inflight_batch_k   = batch_k;
    vk->inflight_xslots    = sum_xslots;
    vk->inflight_gu_total  = sum_gu_total;
    vk->inflight_gu_t2     = sum_gu_t2;
    vk->inflight_prof_mask = prof_mask;
    vk->inflight_bytes     = sum_bytes;
    vk->inflight_t0_ns     = t0;
    vk->inflight_t_prep_ns = q4_now_ns();
    vk->has_inflight       = true;
    return 0;

fail_record:
    (void)vk->EndCommandBuffer(vk->cmd);
fail_submit:
    atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
}

static void qvk_harvest_prof_timestamps(q4_tier2_gpu_vk_t *vk, uint64_t gpu_wall_ns) {
    if (!vk || !vk->qpool || !vk->GetQueryPoolResults || vk->inflight_prof_mask == 0u) return;

    const double period = vk->timestamp_period_ns;
    if (!(period > 0.0)) return;

    bool have_any = false;
    uint64_t min_ts = 0ULL, max_ts = 0ULL;
    uint64_t sum_stages_ns = 0ULL;

    for (uint32_t i = 0u; i < QVK_TS_COUNT; i++) {
        if ((vk->inflight_prof_mask & (1u << i)) == 0u) continue;
        uint64_t pair_ts[2] = { 0ULL, 0ULL };
        VkResult r = vk->GetQueryPoolResults(
            vk->dev, vk->qpool, i * 2u, 2u, sizeof(pair_ts), pair_ts,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        if (r != VK_SUCCESS) continue;
        if (pair_ts[1] >= pair_ts[0]) {
            uint64_t dur_ns = (uint64_t)((double)(pair_ts[1] - pair_ts[0]) * period);
            atomic_fetch_add_explicit(&vk->stat_prof_ns[k_qvk_ts_to_prof_stage[i]],
                                      dur_ns, memory_order_relaxed);
            sum_stages_ns += dur_ns;
            if (!have_any) {
                have_any = true;
                min_ts   = pair_ts[0];
                max_ts   = pair_ts[1];
            } else {
                if (pair_ts[0] < min_ts) min_ts = pair_ts[0];
                if (pair_ts[1] > max_ts) max_ts = pair_ts[1];
            }
        }
    }
    if (have_any && max_ts >= min_ts) {
        uint64_t span_ns = (uint64_t)((double)(max_ts - min_ts) * period);
        uint64_t gap_ns  = (span_ns > sum_stages_ns) ? (span_ns - sum_stages_ns) : 0ULL;
        uint64_t sub_ns  = (gpu_wall_ns > span_ns)   ? (gpu_wall_ns - span_ns)   : 0ULL;
        atomic_fetch_add_explicit(&vk->stat_prof_gap_ns,    gap_ns, memory_order_relaxed);
        atomic_fetch_add_explicit(&vk->stat_prof_submit_ns, sub_ns, memory_order_relaxed);
    }
}

static int qvk_wait_and_accum_impl(void *impl, float *y_out, uint32_t batch_k) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || !vk->has_inflight) return -1;
    vk->has_inflight = false;
    if (vk->inflight_pairs == 0u) return 0;
    if (!y_out) return -1;

    VkResult wr = VK_SUCCESS;
    if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
        uint64_t cur = 0ULL;
        wr = vk->GetSemaphoreCounterValue(vk->dev, vk->tl_sem, &cur);
        if (wr == VK_SUCCESS && cur < vk->tl_val) {
            VkSemaphoreWaitInfo swi;
            memset(&swi, 0, sizeof(swi));
            swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.semaphoreCount = 1u;
            swi.pSemaphores    = &vk->tl_sem;
            swi.pValues        = &vk->tl_val;
            wr = vk->WaitSemaphores(vk->dev, &swi, 10000000000ULL);
        }
    } else {
        wr = vk->WaitForFences(vk->dev, 1u, &vk->fence, VK_TRUE, 10000000000ULL);
    }

    if (wr != VK_SUCCESS) {
        /* Guardrail G6 (llama.cpp#30649): NEVER call vkGetDeviceFaultInfoEXT! */
        if (wr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    const uint64_t t_gpu_done = q4_now_ns();

    if (!vk->io_coherent && vk->InvalidateMappedMemoryRanges) {
        VkMappedMemoryRange rng;
        memset(&rng, 0, sizeof(rng));
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = vk->io_mem;
        rng.offset = 0u;
        rng.size   = VK_WHOLE_SIZE;
        (void)vk->InvalidateMappedMemoryRanges(vk->dev, 1u, &rng);
    }

    /* Direct NEON accumulate straight from persistent mapped type[6] d_fyout (0 readback copy!) */
    const uint32_t bk = (batch_k < vk->inflight_batch_k) ? batch_k : vk->inflight_batch_k;
    const size_t n_elems = (size_t)bk * QVK_DIM;
    const float *fyout = (const float *)(const void *)(vk->io_map + vk->io_off_fyout);
    size_t i = 0u;
#ifdef __aarch64__
    for (; i + 16u <= n_elems; i += 16u) {
        vst1q_f32(y_out + i +  0u, vaddq_f32(vld1q_f32(y_out + i +  0u), vld1q_f32(fyout + i +  0u)));
        vst1q_f32(y_out + i +  4u, vaddq_f32(vld1q_f32(y_out + i +  4u), vld1q_f32(fyout + i +  4u)));
        vst1q_f32(y_out + i +  8u, vaddq_f32(vld1q_f32(y_out + i +  8u), vld1q_f32(fyout + i +  8u)));
        vst1q_f32(y_out + i + 12u, vaddq_f32(vld1q_f32(y_out + i + 12u), vld1q_f32(fyout + i + 12u)));
    }
#endif
    for (; i < n_elems; i++) {
        y_out[i] += fyout[i];
    }

    const uint64_t t_rb_done = q4_now_ns();
    const uint64_t prep_ns   = (vk->inflight_t_prep_ns >= vk->inflight_t0_ns)
                             ? (vk->inflight_t_prep_ns - vk->inflight_t0_ns) : 0ULL;
    const uint64_t gpu_ns    = (t_gpu_done >= vk->inflight_t_prep_ns)
                             ? (t_gpu_done - vk->inflight_t_prep_ns) : 0ULL;
    const uint64_t rb_ns     = (t_rb_done >= t_gpu_done) ? (t_rb_done - t_gpu_done) : 0ULL;
    const uint64_t dt        = t_rb_done - vk->inflight_t0_ns;

    if (vk->prof_enabled && vk->inflight_prof_mask != 0u) {
        qvk_harvest_prof_timestamps(vk, gpu_ns);
    }

    atomic_fetch_add_explicit(&vk->stat_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_experts, vk->inflight_experts, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_bytes, vk->inflight_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_ns, dt, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_prep_ns, prep_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_gpu_ns, gpu_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_rb_ns, rb_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_xslots_total, vk->inflight_xslots, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_gu_tasks_total, vk->inflight_gu_total, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_gu_t2_tasks, vk->inflight_gu_t2, memory_order_relaxed);
    return 0;
}

static void qvk_get_stats_impl(const void *impl, q4_tier2_gpu_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    if (!vk) return;
    out->calls            = atomic_load_explicit(&vk->stat_calls, memory_order_relaxed);
    out->experts          = atomic_load_explicit(&vk->stat_experts, memory_order_relaxed);
    out->bytes            = atomic_load_explicit(&vk->stat_bytes, memory_order_relaxed);
    out->time_ns          = atomic_load_explicit(&vk->stat_ns, memory_order_relaxed);
    out->prep_ns          = atomic_load_explicit(&vk->stat_prep_ns, memory_order_relaxed);
    out->gpu_ns           = atomic_load_explicit(&vk->stat_gpu_ns, memory_order_relaxed);
    out->rb_ns            = atomic_load_explicit(&vk->stat_rb_ns, memory_order_relaxed);
    out->xslots_total     = atomic_load_explicit(&vk->stat_xslots_total, memory_order_relaxed);
    out->gu_tasks_total   = atomic_load_explicit(&vk->stat_gu_tasks_total, memory_order_relaxed);
    out->gu_t2_tasks      = atomic_load_explicit(&vk->stat_gu_t2_tasks, memory_order_relaxed);
    out->fallbacks        = atomic_load_explicit(&vk->stat_fallbacks, memory_order_relaxed);
    out->zero_copy        = vk->zero_copy_active;
    out->iocoherent       = vk->iocoherent_active;
    out->fitq_dp4a        = true;
    out->fitq_sg          = true; /* RequiredSubgroupSize(64) + REQUIRE_FULL_SUBGROUPS_BIT */
    out->perf_hint_high   = vk->has_perf_hint && vk->perf_hint_allowed;
    out->prio_hint_high   = vk->qfam_async_compute;
    snprintf(out->slab_policy, sizeof(out->slab_policy), "%s",
             vk->zero_copy_active ? "vk-dmabuf" : "none");
    out->exp_cache_hits   = atomic_load_explicit(&vk->stat_exp_cache_hits, memory_order_relaxed);
    out->exp_cache_misses = atomic_load_explicit(&vk->stat_exp_cache_misses, memory_order_relaxed);
    out->prof_enabled     = vk->prof_enabled;
    out->max_strip        = vk->max_strip;
    for (uint32_t pk = 0u; pk < Q4_GPU_PROF_STAGES; pk++) {
        out->prof_ns[pk] = atomic_load_explicit(&vk->stat_prof_ns[pk], memory_order_relaxed);
    }
    out->prof_submit_ns   = atomic_load_explicit(&vk->stat_prof_submit_ns, memory_order_relaxed);
    out->prof_gap_ns      = atomic_load_explicit(&vk->stat_prof_gap_ns, memory_order_relaxed);
    out->chunks_bound     = vk->n_chunks;
    snprintf(out->device_name, sizeof(out->device_name), "%.*s",
             (int)(sizeof(out->device_name) - 1u), vk->props.deviceName);
    snprintf(out->backend_name, sizeof(out->backend_name), "%s", "vulkan-1.4");
    out->hpm_active       = vk->hpm_active;
    out->hpm_bytes        = vk->hpm_active ? vk->scratch_bytes : 0u;
    out->sg_rotate        = vk->use_sg_rotate;
}

static void qvk_set_idle_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (vk && !vk->device_lost) {
        qvk_set_perf_hint(vk, false);
    }
}

static void qvk_set_active_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (vk && !vk->device_lost) {
        qvk_set_perf_hint(vk, true);
    }
}

/* ============================================================================
 * Engine v1.2.0 (#916): Pass B Vulkan CoopMat FP16 Co-Executor (Adreno 840/830)
 * ============================================================================ */
static bool qvk_supports_coop_pass_b_impl(const void *impl) {
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    return vk && !vk->device_lost && vk->has_coop_pass_b;
}

static int qvk_bind_pass_b_buffers_impl(void *impl,
                                        int32_t arena_dmabuf_fd,
                                        size_t  arena_size_bytes,
                                        size_t  x_moe_byte_off,
                                        int32_t ygpu_dmabuf_fd,
                                        size_t  ygpu_byte_off,
                                        size_t  ygpu_size_bytes,
                                        bool    verbose) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || vk->device_lost || !vk->has_coop_pass_b ||
        arena_dmabuf_fd < 0 || arena_size_bytes == 0u || x_moe_byte_off >= arena_size_bytes ||
        ygpu_dmabuf_fd < 0 || ygpu_size_bytes < (size_t)QVK_DIM * sizeof(float) ||
        x_moe_byte_off + ygpu_size_bytes > arena_size_bytes) {
        return -1;
    }
    const bool ygpu_aliased = (ygpu_dmabuf_fd == arena_dmabuf_fd);
    if (ygpu_aliased) {
        if (ygpu_byte_off > arena_size_bytes ||
            ygpu_size_bytes > arena_size_bytes - ygpu_byte_off) {
            return -1;
        }
        /* Strictly reject overlapping [x_moe] and [y_gpu] sub-ranges inside the shared arena */
        if (!(ygpu_byte_off + ygpu_size_bytes <= x_moe_byte_off ||
              x_moe_byte_off + ygpu_size_bytes <= ygpu_byte_off)) {
            return -1;
        }
    } else if (ygpu_byte_off != 0u) {
        return -1;
    }

    if (vk->DeviceWaitIdle) (void)vk->DeviceWaitIdle(vk->dev);
    qvk_release_pass_b_buffers(vk);

    if (qvk_import_dmabuf_bda(vk, arena_dmabuf_fd, arena_size_bytes,
                              &vk->pb_arena_buf, &vk->pb_arena_mem, &vk->pb_arena_bda) != 0) {
        goto fail_bind;
    }
    vk->pb_arena_size = arena_size_bytes;
    vk->pb_x_moe_bda  = vk->pb_arena_bda + (uint64_t)x_moe_byte_off;

    if (ygpu_aliased) {
        /* #944: Zero extra DMA-BUF import — alias y_gpu directly at dense_io_off inside arena! */
        vk->pb_ygpu_buf  = VK_NULL_HANDLE;
        vk->pb_ygpu_mem  = VK_NULL_HANDLE;
        vk->pb_ygpu_bda  = vk->pb_arena_bda + (uint64_t)ygpu_byte_off;
    } else {
        if (qvk_import_dmabuf_bda(vk, ygpu_dmabuf_fd, ygpu_size_bytes,
                                  &vk->pb_ygpu_buf, &vk->pb_ygpu_mem, &vk->pb_ygpu_bda) != 0) {
            goto fail_bind;
        }
    }
    vk->pb_ygpu_size = ygpu_size_bytes;

    /* Lazy 2 MiB persistent mapped type[6] UMA metadata buffer (0 B when --gpu-pass-b OFF) */
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = (VkDeviceSize)QVK_PB_META_BYTES;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, &vk->pb_meta_buf) != VK_SUCCESS) goto fail_bind;

    VkMemoryRequirements req;
    vk->GetBufferMemoryRequirements(vk->dev, vk->pb_meta_buf, &req);
    int mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                true);
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true);
    }
    if (mti < 0) goto fail_bind;
    vk->pb_meta_coherent =
        (vk->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0u;

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &afi;
    mai.allocationSize  = (req.size > (VkDeviceSize)QVK_PB_META_BYTES) ? req.size : (VkDeviceSize)QVK_PB_META_BYTES;
    mai.memoryTypeIndex = (uint32_t)mti;

    if (vk->AllocateMemory(vk->dev, &mai, NULL, &vk->pb_meta_mem) != VK_SUCCESS) goto fail_bind;
    if (vk->BindBufferMemory(vk->dev, vk->pb_meta_buf, vk->pb_meta_mem, 0u) != VK_SUCCESS) goto fail_bind;

    void *mapped = NULL;
    if (vk->MapMemory(vk->dev, vk->pb_meta_mem, 0u, (VkDeviceSize)QVK_PB_META_BYTES, 0u, &mapped) != VK_SUCCESS ||
        !mapped) {
        goto fail_bind;
    }
    vk->pb_meta_map = (uint8_t *)mapped;

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = vk->pb_meta_buf;
    vk->pb_meta_bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    if (vk->pb_meta_bda == 0ULL) goto fail_bind;

    vk->h_pb_tok_slot = (int32_t *)malloc((size_t)Q4_TWO_PASS_KSUPER_2048 * sizeof(int32_t));
    if (!vk->h_pb_tok_slot) goto fail_bind;
    for (uint32_t i = 0u; i < Q4_TWO_PASS_KSUPER_2048; i++) {
        vk->h_pb_tok_slot[i] = -1;
    }

    vk->pb_buffers_bound = true;
    if (verbose) {
        fprintf(stderr,
                "[q4-npu] pass_b_gpu: bound zero-copy arena x_moe_bda=0x%016" PRIx64
                " y_gpu_bda=0x%016" PRIx64 " (%.2f MiB) meta=2.00 MiB hpm=%s(%.2f MiB) mode=%s\n",
                vk->pb_x_moe_bda, vk->pb_ygpu_bda,
                (double)ygpu_size_bytes / (1024.0 * 1024.0),
                vk->hpm_active ? "tile" : "dev_local",
                (double)vk->scratch_bytes / (1024.0 * 1024.0),
                vk->pb_use_int8 ? "v2-int8" : "v2-fp16");
    }
    return 0;

fail_bind:
    qvk_release_pass_b_buffers(vk);
    if (verbose) {
        fprintf(stderr, "[q4-npu] pass_b_gpu: zero-copy DMA-BUF bind failed (Solo-NPU fallback)\n");
    }
    return -1;
}

static const qvk_fitq_exp_cache_entry_t *qvk_resolve_fitq_expert_pb(
    q4_tier2_gpu_vk_t *vk,
    const q4_expert_desc_t *ed,
    const uint8_t *weights_ptr,
    uint64_t *io_hits,
    uint64_t *io_misses) {
    if (!vk || !ed || !weights_ptr || ed->layout_mode != Q4_LAYOUT_HVX_FITQ32) return NULL;
    const uint32_t eidx = (uint32_t)((uintptr_t)ed / sizeof(q4_expert_desc_t)) &
                          (QVK_FITQ_EXP_CACHE_SZ - 1u);
    qvk_fitq_exp_cache_entry_t *ce = &vk->h_exp_cache[eidx];
    if (ce->ed == ed && ce->weights_ptr == weights_ptr) {
        if (io_hits) (*io_hits)++;
        return ce;
    }

    uint64_t base_bda = 0ULL;
    if (qvk_find_chunk_for_ptr(vk, weights_ptr, ed->total_bytes, &base_bda) < 0 ||
        ed->gate_off >= ed->total_bytes ||
        ed->up_off >= ed->total_bytes ||
        ed->down_off >= ed->total_bytes) {
        return NULL;
    }
    const uint8_t *gb = weights_ptr + ed->gate_off;
    const uint8_t *ub = weights_ptr + ed->up_off;
    const uint8_t *db = weights_ptr + ed->down_off;
    q4_fitq_mat_hdr_t hg, hu, hd;
    if (qvk_read_validate_hdr(gb, ed->total_bytes - ed->gate_off, 512u, 2048u, &hg) != 0 ||
        qvk_read_validate_hdr(ub, ed->total_bytes - ed->up_off,   512u, 2048u, &hu) != 0 ||
        qvk_read_validate_hdr(db, ed->total_bytes - ed->down_off, 2048u, 512u, &hd) != 0) {
        return NULL;
    }
    const uint8_t *g_ins = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (gb + hg.insign_off) : NULL;
    const uint8_t *u_ins = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (ub + hu.insign_off) : NULL;
    uint64_t g_lo = 0ULL, g_hi = 0ULL, u_lo = 0ULL, u_hi = 0ULL;
    if (g_ins) q4_tier2_gpu_hash128(g_ins, 256u, &g_lo, &g_hi);
    const bool gu_same_sign = (g_ins == NULL && u_ins == NULL) ||
                              (g_ins != NULL && u_ins != NULL &&
                               (g_ins == u_ins || memcmp(g_ins, u_ins, 256u) == 0));
    if (gu_same_sign) {
        u_lo = g_lo; u_hi = g_hi;
    } else if (u_ins) {
        q4_tier2_gpu_hash128(u_ins, 256u, &u_lo, &u_hi);
    }
    const bool gu_same_x = gu_same_sign && (hg.rot_in == hu.rot_in);

    const uint64_t g_base = base_bda + (uint64_t)ed->gate_off;
    const uint64_t u_base = base_bda + (uint64_t)ed->up_off;
    const uint64_t d_base = base_bda + (uint64_t)ed->down_off;

    ce->ed          = ed;
    ce->weights_ptr = weights_ptr;
    ce->g_sh_lo     = g_lo;
    ce->g_sh_hi     = g_hi;
    ce->u_sh_lo     = u_lo;
    ce->u_sh_hi     = u_hi;
    ce->g_tiles_bda = g_base + (uint64_t)hg.tiles_off;
    ce->g_srow_bda  = g_base + (uint64_t)hg.srow_off;
    ce->g_ins_bda   = g_ins ? (g_base + (uint64_t)hg.insign_off) : 0ULL;
    ce->g_os_bda    = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (g_base + (uint64_t)hg.outsign_off) : 0ULL;
    ce->u_tiles_bda = u_base + (uint64_t)hu.tiles_off;
    ce->u_srow_bda  = u_base + (uint64_t)hu.srow_off;
    ce->u_ins_bda   = u_ins ? (u_base + (uint64_t)hu.insign_off) : 0ULL;
    ce->u_os_bda    = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (u_base + (uint64_t)hu.outsign_off) : 0ULL;
    ce->d_tiles_bda = d_base + (uint64_t)hd.tiles_off;
    ce->d_srow_bda  = d_base + (uint64_t)hd.srow_off;
    ce->d_ins_bda   = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (d_base + (uint64_t)hd.insign_off)  : 0ULL;
    ce->d_os_bda    = (hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (d_base + (uint64_t)hd.outsign_off) : 0ULL;
    ce->g_unit      = hg.unit_f32;
    ce->u_unit      = hu.unit_f32;
    ce->d_unit      = hd.unit_f32;
    ce->g_c256_eff  = (hg.code_id == FITQ_CODE_T4) ? hg.c256 : (hg.c256 - 32768);
    ce->u_c256_eff  = (hu.code_id == FITQ_CODE_T4) ? hu.c256 : (hu.c256 - 32768);
    ce->d_c256_eff  = (hd.code_id == FITQ_CODE_T4) ? hd.c256 : (hd.c256 - 32768);
    ce->g_rot_in    = hg.rot_in;
    ce->g_rot_out   = hg.rot_out;
    ce->u_rot_in    = hu.rot_in;
    ce->u_rot_out   = hu.rot_out;
    ce->d_rot_in    = hd.rot_in;
    ce->d_rot_out   = hd.rot_out;
    ce->g_code_id   = (uint8_t)hg.code_id;
    ce->u_code_id   = (uint8_t)hu.code_id;
    ce->d_code_id   = (uint8_t)hd.code_id;
    ce->flags       = (uint8_t)((g_ins ? 1u : 0u) | (u_ins ? 2u : 0u) | (gu_same_x ? 4u : 0u));
    if (io_misses) (*io_misses)++;
    return ce;
}

static uint32_t qvk_read_gpu_mhz(void) {
    /* #944: Probe KGSL clock_mhz -> gpuclk -> devfreq/cur_freq (silent 0 if SELinux denies) */
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/clock_mhz", "r");
    if (f) {
        unsigned long long mhz = 0ULL;
        if (fscanf(f, "%llu", &mhz) == 1 && mhz > 0ULL) {
            fclose(f);
            return (uint32_t)mhz;
        }
        fclose(f);
    }
    static const char *const kHzPaths[2] = {
        "/sys/class/kgsl/kgsl-3d0/gpuclk",
        "/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq"
    };
    for (int i = 0; i < 2; i++) {
        f = fopen(kHzPaths[i], "r");
        if (!f) continue;
        unsigned long long hz = 0ULL;
        if (fscanf(f, "%llu", &hz) == 1 && hz >= 1000000ULL) {
            fclose(f);
            return (uint32_t)(hz / 1000000ULL);
        }
        fclose(f);
    }
    return 0u;
}

static uint32_t qvk_pb_build_active_csr(const uint16_t *pair_tok,
                                        uint32_t n_pairs,
                                        uint32_t s_tok,
                                        int32_t  *tok_slot,
                                        uint32_t *dst_csr) {
    /* #1381 W4B-1: Sized to QVK_PB_V2_MAX_SB_PAIRS (2048) for single-chunk dynamic y_pair reduce */
    uint16_t act_toks[QVK_PB_V2_MAX_SB_PAIRS];
    uint16_t act_cnt[QVK_PB_V2_MAX_SB_PAIRS];
    uint32_t act_cur[QVK_PB_V2_MAX_SB_PAIRS];
    uint32_t n_act = 0u;

    for (uint32_t p = 0u; p < n_pairs; p++) {
        const uint32_t tok = pair_tok[p];
        if (tok >= s_tok) continue;
        int32_t slot = tok_slot[tok];
        if (slot < 0) {
            if (n_act >= QVK_PB_V2_MAX_SB_PAIRS) continue;
            slot = (int32_t)n_act++;
            tok_slot[tok]  = slot;
            act_toks[slot] = (uint16_t)tok;
            act_cnt[slot]  = 1u;
        } else {
            act_cnt[slot]++;
        }
    }

    uint32_t *out_tok  = dst_csr;
    uint32_t *out_off  = dst_csr + n_act;
    uint32_t *out_cnt  = dst_csr + 2u * n_act;
    uint32_t *out_pids = dst_csr + 3u * n_act;

    uint32_t acc = 0u;
    for (uint32_t a = 0u; a < n_act; a++) {
        out_tok[a] = (uint32_t)act_toks[a];
        out_off[a] = acc;
        out_cnt[a] = (uint32_t)act_cnt[a];
        act_cur[a] = acc;
        acc       += (uint32_t)act_cnt[a];
    }
    for (uint32_t p = 0u; p < n_pairs; p++) {
        const uint32_t tok = pair_tok[p];
        if (tok >= s_tok) continue;
        const int32_t slot = tok_slot[tok];
        if (slot >= 0) out_pids[act_cur[slot]++] = p;
    }
    for (uint32_t a = 0u; a < n_act; a++) {
        tok_slot[act_toks[a]] = -1;
    }
    return n_act;
}

static int qvk_submit_pass_b_async_mode(q4_tier2_gpu_vk_t *vk,
                                        bool force_i8,
                                        uint32_t s_tok,
                                        uint32_t x_moe_tok_off,
                                        size_t   ygpu_byte_off,
                                        const q4_pass_b_gpu_expert_t *experts,
                                        uint32_t n_experts,
                                        const uint16_t *csr_tok,
                                        const float *csr_w) {
    if (!vk || vk->device_lost || !vk->has_coop_pass_b || !vk->pb_buffers_bound ||
        vk->has_inflight || vk->pb_has_inflight ||
        !experts || n_experts == 0u || !csr_tok || !csr_w ||
        s_tok == 0u || s_tok > Q4_TWO_PASS_KSUPER_2048 ||
        (ygpu_byte_off & 127u) != 0u) {
        return -1;
    }
    if (force_i8 && !vk->has_coop_pass_b_i8)   return -1;
    if (!force_i8 && !vk->has_coop_pass_b_fp16) return -1;
    const size_t slice_bytes = (size_t)s_tok * QVK_DIM * sizeof(float);
    const uint64_t x_moe_base_off = vk->pb_x_moe_bda - vk->pb_arena_bda;
    if ((uint64_t)x_moe_tok_off * QVK_DIM * sizeof(float) + (uint64_t)slice_bytes >
        (uint64_t)vk->pb_arena_size - x_moe_base_off) {
        return -1;
    }
    const uint64_t x_moe_bda = vk->pb_x_moe_bda + (uint64_t)x_moe_tok_off * QVK_DIM * sizeof(float);
    uint64_t ygpu_bda = vk->pb_ygpu_bda + (uint64_t)ygpu_byte_off;
    if (ygpu_byte_off == 0u) {
        if (vk->pb_ygpu_size < slice_bytes) return -1;
    } else if (vk->pb_ygpu_buf == VK_NULL_HANDLE) {
        /* Aliased inside pb_arena_buf (dense_io_off + ygpu_byte_off): validate within arena! */
        const uint64_t y_base_off = vk->pb_ygpu_bda - vk->pb_arena_bda;
        if ((uint64_t)ygpu_byte_off > (uint64_t)vk->pb_arena_size - y_base_off ||
            (uint64_t)slice_bytes > (uint64_t)vk->pb_arena_size - y_base_off - (uint64_t)ygpu_byte_off) {
            return -1;
        }
    } else {
        if (ygpu_byte_off > vk->pb_ygpu_size || slice_bytes > vk->pb_ygpu_size - ygpu_byte_off) {
            return -1;
        }
    }

    /* #1247 Phase 1: Sort Pass B expert jobs descending by csr_cnt for pure M64/M48/M32/M16 tiers */
    q4_pass_b_gpu_expert_t sorted_stack[QVK_PB_V2_MAX_SORT_EX];
    q4_pass_b_gpu_expert_t *sorted_heap = NULL;
    q4_pass_b_gpu_expert_t *sorted_ex   = sorted_stack;
    if (n_experts > QVK_PB_V2_MAX_SORT_EX) {
        sorted_heap = (q4_pass_b_gpu_expert_t *)malloc((size_t)n_experts * sizeof(*sorted_heap));
        if (!sorted_heap) return -1;
        sorted_ex = sorted_heap;
    }
    memcpy(sorted_ex, experts, (size_t)n_experts * sizeof(*sorted_ex));
    q4_tier2_gpu_vk_sort_pb_jobs(sorted_ex, n_experts);

    const uint64_t t0 = q4_now_ns();
    qvk_set_perf_hint(vk, true);
    if (vk->verbose || vk->prof_enabled) {
        const uint32_t mhz = qvk_read_gpu_mhz();
        if (mhz > 0u) {
            if (vk->pb_prof_mhz_start == 0u) vk->pb_prof_mhz_start = mhz;
            if (mhz > vk->pb_prof_mhz_peak)  vk->pb_prof_mhz_peak  = mhz;
        }
    }

    const uint32_t max_submit_cols = q4_tier2_gpu_vk_pb_max_submit_cols(vk->inter_dim);
    uint32_t cmd_idx        = 0u;
    uint32_t cmd_strip_cols = 0u;
    vk->cmd = vk->pb_cmds[0];
    if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS) goto fail_submit;
    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) goto fail_submit;

    const bool pb_prof_span = (vk->pb_qpool != VK_NULL_HANDLE);
    const bool pb_prof_hw   = pb_prof_span && (vk->verbose || vk->prof_enabled);
    bool pb_prof_sb0_h1     = false;
    if (pb_prof_span) {
        vk->CmdResetQueryPool(vk->cmd, vk->pb_qpool,
                              pb_prof_hw ? 0u : 16u,
                              pb_prof_hw ? QVK_PB_PROF_SLOTS : 2u);
    }

    if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
        VkTileMemoryBindInfoQCOM bi;
        bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
        bi.pNext  = NULL;
        bi.memory = vk->scratch_mem;
        vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
    }

    /* Zero y_gpu[s_tok, 2048] ONCE per layer via coalesced vec4 stores (0 RMW on inactive tokens!) */
    if (pb_prof_span) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->pb_qpool, 16u);
    }
    if (pb_prof_hw) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->pb_qpool, 0u);
    }
    {
        qvk_fitq_push_t zpush;
        memset(&zpush, 0, sizeof(zpush));
        zpush.buf1_bda = ygpu_bda;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_zero_y);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(zpush), &zpush);
        vk->CmdDispatch(vk->cmd, QVK_DIM / 256u, s_tok, 1u);
    }

    const bool     use_i8    = force_i8;
    const q4_vk_pb_v2_slab_plan_t *v2p = use_i8 ? &vk->pb_v2_plan_i8 : &vk->pb_v2_plan_fp16;
    const uint32_t elem_sh   = use_i8 ? 2u : 1u; /* FP16: byte>>1; INT8: u32/i32 byte>>2 */
    const uint64_t bda_xmeta = vk->scratch_bda + (uint64_t)v2p->off_x_meta;
    const uint64_t bda_hmeta = vk->scratch_bda + (uint64_t)v2p->off_h_meta;
    const uint64_t bda_ypair = vk->scratch_bda + (uint64_t)v2p->off_y_pair;

    uint32_t meta_cursor  = 0u;
    uint32_t subbatch_idx = 0u;
    uint32_t sum_strips   = 0u;
    uint32_t ei_cur       = 0u;
    uint32_t tok_sub_cur  = 0u;
    uint32_t sum_pairs    = 0u;
    uint32_t sum_experts  = 0u;
    uint64_t sum_bytes    = 0ULL;
    uint64_t exp_hits     = 0ULL;
    uint64_t exp_misses   = 0ULL;

    typedef struct qvk_pb_v2_strip_plan_s {
        const qvk_fitq_exp_cache_entry_t *ce;
        uint64_t tids_bda;
        uint64_t rw_bda;
        uint32_t s_m;
        uint32_t m_pad;
        uint32_t m_tier;
        uint32_t g_xs;
        uint32_t u_xs;
        uint32_t g_xs_col_off;
        uint32_t u_xs_col_off;
        uint32_t strip_col_off;
        uint32_t rchunk_pair_base;
        bool     gu_same_x;
    } qvk_pb_v2_strip_plan_t;

    while (ei_cur < n_experts) {
        if (sorted_ex[ei_cur].csr_cnt == 0u) {
            ei_cur++;
            tok_sub_cur = 0u;
            continue;
        }

        qvk_pb_v2_strip_plan_t sb_plan[QVK_PB_V2_MAX_STRIPS];
        qvk_pb_xslot_desc_t    sb_xdesc[QVK_PB_V2_MAX_XSLOTS];
        qvk_pb_strip_meta_t    sb_smeta[QVK_PB_V2_MAX_STRIPS];
        qvk_pb_gemm_task_t     gu_raw[2u * QVK_PB_V2_MAX_STRIPS];
        uint8_t                gu_bkt[2u * QVK_PB_V2_MAX_STRIPS];
        qvk_pb_gemm_task_t     dn_raw[QVK_PB_V2_MAX_STRIPS];
        uint8_t                dn_bkt[QVK_PB_V2_MAX_STRIPS];
        uint16_t               sb_pair_tok[QVK_PB_V2_MAX_SB_PAIRS];
        uint32_t               gu_cnt[16];
        uint32_t               dn_cnt[16];
        uint32_t               rc_strip_start[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_strip_cnt[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_pair_start[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_pairs[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_m_max[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_off_csr[QVK_PB_V2_MAX_RCHUNKS];
        uint32_t               rc_n_act[QVK_PB_V2_MAX_RCHUNKS];
        memset(gu_cnt, 0, sizeof(gu_cnt));
        memset(dn_cnt, 0, sizeof(dn_cnt));
        memset(rc_strip_start, 0, sizeof(rc_strip_start));
        memset(rc_strip_cnt,   0, sizeof(rc_strip_cnt));
        memset(rc_pair_start,  0, sizeof(rc_pair_start));
        memset(rc_pairs,       0, sizeof(rc_pairs));
        memset(rc_m_max,       0, sizeof(rc_m_max));
        memset(rc_off_csr,     0, sizeof(rc_off_csr));
        memset(rc_n_act,       0, sizeof(rc_n_act));

        uint32_t n_strips       = 0u;
        uint32_t n_xs           = 0u;
        uint32_t sum_xs_cols    = 0u;
        uint32_t sum_strip_cols = 0u;
        uint32_t sb_pairs       = 0u;
        uint32_t sb_mpad_max    = 0u;
        uint32_t n_rchunks      = 0u;

        uint32_t cur = qvk_align64(meta_cursor);

        /* Pass 1: Greedily pack strips into dynamic HPM slab (up to 64 strips / 64 xslots / 2048 pairs) */
        while (ei_cur < n_experts && n_strips < v2p->max_strips) {
            const q4_pass_b_gpu_expert_t *ex = &sorted_ex[ei_cur];
            if (tok_sub_cur >= ex->csr_cnt) {
                ei_cur++;
                tok_sub_cur = 0u;
                continue;
            }
            const qvk_fitq_exp_cache_entry_t *ce = qvk_resolve_fitq_expert_pb(
                vk, ex->desc, ex->weights_ptr, &exp_hits, &exp_misses);
            if (!ce) goto fail_record;

            const bool     gu_same_x = (ce->flags & 4u) != 0u;
            const uint32_t need_xs   = gu_same_x ? 1u : 2u;
            const uint32_t rem_m     = ex->csr_cnt - tok_sub_cur;
            const uint32_t s_m       = q4_tier2_gpu_vk_pb_v2_pick_split_m(rem_m, s_tok <= 1024u);
            uint32_t m_tier = 3u;
            const uint32_t m_pad     = q4_tier2_gpu_vk_pb_v2_pick_strip_m(s_m, &m_tier);

            if (n_strips > 0u && n_xs + need_xs > v2p->max_xslots) {
                break;
            }
            if (n_strips > 0u && sb_pairs + s_m > QVK_PB_V2_MAX_SB_PAIRS) {
                break;
            }
            const uint32_t next_xs_cols    = sum_xs_cols + need_xs * m_pad;
            const uint32_t next_strip_cols = sum_strip_cols + m_pad;
            if (n_strips > 0u && next_strip_cols > max_submit_cols) {
                break;
            }
            if (!q4_tier2_gpu_vk_pb_v2_subbatch_fits(v2p, next_xs_cols, next_strip_cols,
                                                     NULL, NULL, NULL, NULL)) {
                if (n_strips == 0u) goto fail_record;
                break;
            }

            /* Determine Stage-4 reduce chunk (<= y_pair_cap_pairs per chunk, <= 8 chunks) */
            uint32_t rc_idx = (n_rchunks == 0u) ? 0u : (n_rchunks - 1u);
            bool new_chunk  = (n_rchunks == 0u);
            if (!new_chunk && rc_pairs[rc_idx] + s_m > v2p->y_pair_cap_pairs) {
                if (n_rchunks >= QVK_PB_V2_MAX_RCHUNKS) {
                    if (n_strips == 0u) goto fail_record;
                    break;
                }
                rc_idx    = n_rchunks;
                new_chunk = true;
            }

            const uint32_t off_tids = qvk_align64(cur);
            const uint32_t off_rw   = qvk_align64(off_tids + s_m * (uint32_t)sizeof(uint32_t));
            const uint32_t next_cur = qvk_align64(off_rw   + s_m * (uint32_t)sizeof(float));
            if (next_cur + 65536u > QVK_PB_META_BYTES) {
                if (n_strips == 0u) goto fail_record;
                break;
            }
            cur = next_cur;

            if (new_chunk) {
                rc_strip_start[rc_idx] = n_strips;
                rc_strip_cnt[rc_idx]   = 0u;
                rc_pair_start[rc_idx]  = sb_pairs;
                rc_pairs[rc_idx]       = 0u;
                rc_m_max[rc_idx]       = 0u;
                n_rchunks              = rc_idx + 1u;
            }

            const uint32_t chunk_pair_base = rc_pairs[rc_idx];
            uint32_t *tids_dst = (uint32_t *)(void *)(vk->pb_meta_map + off_tids);
            float    *rw_dst   = (float    *)(void *)(vk->pb_meta_map + off_rw);
            const uint32_t csr_base = ex->csr_off + tok_sub_cur;
            for (uint32_t k = 0u; k < s_m; k++) {
                const uint32_t tok = csr_tok[csr_base + k];
                if (tok >= s_tok) goto fail_record;
                tids_dst[k] = tok;
                rw_dst[k]   = csr_w[csr_base + k];
                sb_pair_tok[sb_pairs + k] = (uint16_t)tok;
            }

            const uint32_t si = n_strips++;
            qvk_pb_v2_strip_plan_t *sp = &sb_plan[si];
            sp->ce               = ce;
            sp->tids_bda         = vk->pb_meta_bda + (uint64_t)off_tids;
            sp->rw_bda           = vk->pb_meta_bda + (uint64_t)off_rw;
            sp->s_m              = s_m;
            sp->m_pad            = m_pad;
            sp->m_tier           = m_tier;
            sp->gu_same_x        = gu_same_x;
            sp->g_xs             = n_xs++;
            sp->g_xs_col_off     = sum_xs_cols;
            sum_xs_cols         += m_pad;
            if (!gu_same_x) {
                sp->u_xs         = n_xs++;
                sp->u_xs_col_off = sum_xs_cols;
                sum_xs_cols     += m_pad;
            } else {
                sp->u_xs         = sp->g_xs;
                sp->u_xs_col_off = sp->g_xs_col_off;
            }
            sp->strip_col_off    = sum_strip_cols;
            sum_strip_cols      += m_pad;
            sp->rchunk_pair_base = chunk_pair_base;

            if (m_pad > sb_mpad_max) sb_mpad_max = m_pad;
            rc_strip_cnt[rc_idx]++;
            rc_pairs[rc_idx] += s_m;
            if (s_m > rc_m_max[rc_idx]) rc_m_max[rc_idx] = s_m;
            sb_pairs += s_m;

            tok_sub_cur += s_m;
            if (tok_sub_cur >= ex->csr_cnt) {
                sum_experts++;
                sum_bytes += ex->desc->total_bytes;
                ei_cur++;
                tok_sub_cur = 0u;
            }
        }
        if (n_strips == 0u || sb_pairs == 0u) break;

        /* Pass 2: Finalize exact dynamic HPM byte bases & populate descriptors/tasks */
        uint32_t off_x_t = 0u, off_c_gu_t = 0u, off_h_t = 0u, off_c_dn_t = 0u;
        if (!q4_tier2_gpu_vk_pb_v2_subbatch_fits(v2p, sum_xs_cols, sum_strip_cols,
                                                 &off_x_t, &off_c_gu_t, &off_h_t, &off_c_dn_t)) {
            goto fail_record;
        }
        /* #1381 W4B-1: Dynamically expand y_pair into free HPM [phase_b_end .. slab_bytes) to
         * collapse multi-chunk Stage-4 reduces into 1 single pass whenever sb_pairs fits! */
        uint64_t sb_bda_ypair = bda_ypair;
        if (n_rchunks > 1u) {
            uint32_t dyn_off_yp = 0u, dyn_cap_yp = 0u;
            if (q4_tier2_gpu_vk_pb_v2_dyn_ypair_plan(v2p, sum_strip_cols, sb_pairs,
                                                     &dyn_off_yp, &dyn_cap_yp) &&
                sb_pairs <= dyn_cap_yp) {
                uint32_t acc_p = 0u, max_sm = 0u;
                for (uint32_t si = 0u; si < n_strips; si++) {
                    sb_plan[si].rchunk_pair_base = acc_p;
                    acc_p += sb_plan[si].s_m;
                    if (sb_plan[si].s_m > max_sm) max_sm = sb_plan[si].s_m;
                }
                n_rchunks         = 1u;
                rc_strip_start[0] = 0u;
                rc_strip_cnt[0]   = n_strips;
                rc_pair_start[0]  = 0u;
                rc_pairs[0]       = sb_pairs;
                rc_m_max[0]       = max_sm;
                sb_bda_ypair      = vk->scratch_bda + (uint64_t)dyn_off_yp;
            }
        }

        uint32_t n_gu_raw = 0u;
        uint32_t n_dn_raw = 0u;
        for (uint32_t si = 0u; si < n_strips; si++) {
            const qvk_pb_v2_strip_plan_t     *sp = &sb_plan[si];
            const qvk_fitq_exp_cache_entry_t *ce = sp->ce;

            const uint32_t g_xt_byte   = off_x_t    + sp->g_xs_col_off  * QVK_DIM * v2p->x_elem_bytes;
            const uint32_t u_xt_byte   = off_x_t    + sp->u_xs_col_off  * QVK_DIM * v2p->x_elem_bytes;
            const uint32_t g_cgut_byte = off_c_gu_t + sp->strip_col_off * 1024u   * v2p->c_elem_bytes;
            const uint32_t u_cgut_byte = g_cgut_byte + sp->m_pad        * 512u    * v2p->c_elem_bytes;
            const uint32_t h_t_byte    = off_h_t    + sp->strip_col_off * 512u    * v2p->x_elem_bytes;
            const uint32_t d_cdnt_byte = off_c_dn_t + sp->strip_col_off * QVK_DIM * v2p->c_elem_bytes;

            const uint32_t g_xt_el   = g_xt_byte   >> elem_sh;
            const uint32_t u_xt_el   = u_xt_byte   >> elem_sh;
            const uint32_t g_cgut_el = g_cgut_byte >> elem_sh;
            const uint32_t u_cgut_el = u_cgut_byte >> elem_sh;
            const uint32_t h_t_el    = h_t_byte    >> elem_sh;
            const uint32_t d_cdnt_el = d_cdnt_byte >> elem_sh;

            sb_xdesc[sp->g_xs].insign_bda  = ce->g_ins_bda;
            sb_xdesc[sp->g_xs].tok_ids_bda = sp->tids_bda;
            sb_xdesc[sp->g_xs].m_cnt       = sp->s_m;
            sb_xdesc[sp->g_xs].rot_in      = (uint32_t)ce->g_rot_in | (sp->m_pad << 16u);
            sb_xdesc[sp->g_xs].x_base_f16  = g_xt_el;
            sb_xdesc[sp->g_xs].x_meta_off  = sp->g_xs_col_off;

            if (!sp->gu_same_x) {
                sb_xdesc[sp->u_xs].insign_bda  = ce->u_ins_bda;
                sb_xdesc[sp->u_xs].tok_ids_bda = sp->tids_bda;
                sb_xdesc[sp->u_xs].m_cnt       = sp->s_m;
                sb_xdesc[sp->u_xs].rot_in      = (uint32_t)ce->u_rot_in | (sp->m_pad << 16u);
                sb_xdesc[sp->u_xs].x_base_f16  = u_xt_el;
                sb_xdesc[sp->u_xs].x_meta_off  = sp->u_xs_col_off;
            }

            {
                const uint8_t bk = (uint8_t)(sp->m_tier * 4u + (ce->g_code_id & 3u));
                qvk_pb_gemm_task_t *gt = &gu_raw[n_gu_raw];
                memset(gt, 0, sizeof(*gt));
                gt->tiles_bda  = ce->g_tiles_bda;
                gt->x_base_f16 = g_xt_el;
                gt->c_base_f16 = g_cgut_el;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            {
                const uint8_t bk = (uint8_t)(sp->m_tier * 4u + (ce->u_code_id & 3u));
                qvk_pb_gemm_task_t *ut = &gu_raw[n_gu_raw];
                memset(ut, 0, sizeof(*ut));
                ut->tiles_bda  = ce->u_tiles_bda;
                ut->x_base_f16 = u_xt_el;
                ut->c_base_f16 = u_cgut_el;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            {
                const uint8_t bk = (uint8_t)(sp->m_tier * 4u + (ce->d_code_id & 3u));
                qvk_pb_gemm_task_t *dt = &dn_raw[n_dn_raw];
                memset(dt, 0, sizeof(*dt));
                dt->tiles_bda  = ce->d_tiles_bda;
                dt->x_base_f16 = h_t_el;
                dt->c_base_f16 = d_cdnt_el;
                dn_bkt[n_dn_raw++] = bk;
                dn_cnt[bk]++;
            }

            qvk_pb_strip_meta_t *sm = &sb_smeta[si];
            memset(sm, 0, sizeof(*sm));
            sm->g_srow_bda   = ce->g_srow_bda;
            sm->g_os_bda     = ce->g_os_bda;
            sm->u_srow_bda   = ce->u_srow_bda;
            sm->u_os_bda     = ce->u_os_bda;
            sm->d_insign_bda = ce->d_ins_bda;
            sm->d_srow_bda   = ce->d_srow_bda;
            sm->d_os_bda     = ce->d_os_bda;
            sm->router_w_bda = sp->rw_bda;
            sm->g_cbase_f16  = g_cgut_el;
            sm->u_cbase_f16  = u_cgut_el;
            sm->h_base_f16   = h_t_el;
            sm->d_cbase_f16  = d_cdnt_el;
            sm->g_xmeta_off  = sp->g_xs_col_off;
            sm->u_xmeta_off  = sp->u_xs_col_off;
            sm->h_meta_off   = sp->strip_col_off;
            sm->pair_base    = sp->rchunk_pair_base;
            sm->m_cnt        = sp->s_m;
            sm->rot_packed0  = (uint32_t)ce->g_rot_out | ((uint32_t)ce->u_rot_out << 16);
            sm->rot_packed1  = (uint32_t)ce->d_rot_in  | ((uint32_t)ce->d_rot_out << 16);
            sm->g_unit       = ce->g_unit;
            sm->g_c256_eff   = ce->g_c256_eff;
            sm->u_unit       = ce->u_unit;
            sm->u_c256_eff   = ce->u_c256_eff;
            sm->d_unit       = ce->d_unit;
            sm->d_c256_eff   = ce->d_c256_eff;
            sm->strip_m      = sp->m_pad;
        }

        /* Pack xdesc, gu_tasks, smeta, dn_tasks, and compact active-token CSRs into pb_meta_map */
        const uint32_t off_xdesc = qvk_align64(cur);
        const uint32_t off_gu    = qvk_align64(off_xdesc + n_xs     * (uint32_t)sizeof(qvk_pb_xslot_desc_t));
        const uint32_t off_smeta = qvk_align64(off_gu    + n_gu_raw * (uint32_t)sizeof(qvk_pb_gemm_task_t));
        const uint32_t off_dn    = qvk_align64(off_smeta + n_strips * (uint32_t)sizeof(qvk_pb_strip_meta_t));
        uint32_t csr_cur         = qvk_align64(off_dn    + n_dn_raw * (uint32_t)sizeof(qvk_pb_gemm_task_t));
        const uint32_t csr_max_need = qvk_align64(4u * sb_pairs * (uint32_t)sizeof(uint32_t)) + n_rchunks * 64u;
        if (csr_cur + csr_max_need > QVK_PB_META_BYTES) goto fail_record;

        uint8_t *mbase = vk->pb_meta_map;
        memcpy(mbase + off_xdesc, sb_xdesc, (size_t)n_xs     * sizeof(qvk_pb_xslot_desc_t));
        memcpy(mbase + off_smeta, sb_smeta, (size_t)n_strips * sizeof(qvk_pb_strip_meta_t));

        qvk_pb_gemm_task_t *gu_dst = (qvk_pb_gemm_task_t *)(void *)(mbase + off_gu);
        uint32_t gu_off[16], gu_cur[16];
        uint32_t gacc = 0u;
        for (int bi = 0; bi < 16; bi++) { gu_off[bi] = gu_cur[bi] = gacc; gacc += gu_cnt[bi]; }
        for (uint32_t i = 0u; i < n_gu_raw; i++) {
            gu_dst[gu_cur[gu_bkt[i]]++] = gu_raw[i];
        }

        qvk_pb_gemm_task_t *dn_dst = (qvk_pb_gemm_task_t *)(void *)(mbase + off_dn);
        uint32_t dn_off[16], dn_cur[16];
        uint32_t dacc = 0u;
        for (int bi = 0; bi < 16; bi++) { dn_off[bi] = dn_cur[bi] = dacc; dacc += dn_cnt[bi]; }
        for (uint32_t i = 0u; i < n_dn_raw; i++) {
            dn_dst[dn_cur[dn_bkt[i]]++] = dn_raw[i];
        }

        for (uint32_t rc = 0u; rc < n_rchunks; rc++) {
            rc_off_csr[rc] = csr_cur;
            rc_n_act[rc]   = qvk_pb_build_active_csr(
                sb_pair_tok + rc_pair_start[rc], rc_pairs[rc], s_tok, vk->h_pb_tok_slot,
                (uint32_t *)(void *)(mbase + csr_cur));
            csr_cur = qvk_align64(csr_cur + (3u * rc_n_act[rc] + rc_pairs[rc]) * (uint32_t)sizeof(uint32_t));
        }
        if (csr_cur > QVK_PB_META_BYTES) goto fail_record;
        meta_cursor = csr_cur;

        /* Fence HPM reuse between consecutive sub-batches; split to a new <64 GFLOP vkQueueSubmit
         * command buffer whenever accumulating another sub-batch would exceed Adreno TDR cap (#1413/#1419). */
        if (subbatch_idx > 0u) {
            if (cmd_strip_cols > 0u &&
                cmd_strip_cols + sum_strip_cols > max_submit_cols &&
                cmd_idx + 1u < vk->pb_n_cmds_alloc) {
                qvk_cmd_barrier(vk,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) {
                    vk->cmd = vk->pb_cmds[0];
                    goto fail_submit;
                }
                cmd_idx++;
                cmd_strip_cols = 0u;
                vk->cmd = vk->pb_cmds[cmd_idx];
                if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS ||
                    vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) {
                    vk->cmd = vk->pb_cmds[0];
                    goto fail_submit;
                }
                if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
                    VkTileMemoryBindInfoQCOM bi;
                    bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
                    bi.pNext  = NULL;
                    bi.memory = vk->scratch_mem;
                    vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
                }
            } else {
                qvk_cmd_barrier(vk,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            }
        }

        const bool prof_this_sb = pb_prof_hw && (subbatch_idx == 0u);
        if (prof_this_sb) pb_prof_sb0_h1 = (n_rchunks > 1u);

        /* Bind HPM scratch_buf descriptor set once for Stages 0..4a chunk 0 */
        vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                  0u, 1u, &vk->pb_desc_set, 0u, NULL);

        /* ---- Stage 0: prep_x (FP16: T=8/WG 9 KiB LDS; INT8: T=4/WG 9 KiB LDS) -> packed X^T + x_meta ---- */
        qvk_pb_push_t push;
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_xdesc;
        push.buf0_bda = x_moe_bda;
        push.aux0_bda = bda_xmeta;
        push.param0   = n_xs;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            use_i8 ? vk->pb_p_prep_x_i8 : vk->pb_p_prep_x);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, use_i8 ? ((sb_mpad_max + 3u) >> 2u) : ((sb_mpad_max + 7u) >> 3u), n_xs, 1u);

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 1u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 2u);
        }

        /* ---- Stage 1: Gate + Up Multi-Wave CoopMat GEMM (4 M-tiers M16/M32/M48/M64 x 4 codes) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_gu;
        push.param0   = use_i8 ? 64u : 128u; /* K/32 (INT8) or K/16 (FP16) */
        push.param1   = 8u;                  /* n_tiles_x = 512 / 64 */
        push.param2   = 2048u;               /* k_elems */
        push.param3   = 8u * 4096u;
        for (uint32_t mt = 0u; mt < 4u; mt++) {
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t bk = mt * 4u + ci;
                if (gu_cnt[bk] == 0u) continue;
                push.param4 = gu_off[bk];
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    use_i8 ? vk->pb_p_coop_i8[mt][ci] : vk->pb_p_coop[mt][ci]);
                vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vk->CmdDispatch(vk->cmd, 8u, gu_cnt[bk], 1u);
            }
        }

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 3u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 4u);
        }

        /* ---- Stage 2: swiglu (T=4/WG, single reused <=9 KiB LDS, 3 WGs/SP = 12 waves!) -> top-anchored H^T ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_smeta;
        push.aux0_bda = bda_xmeta;
        push.aux1_bda = bda_hmeta;
        push.param0   = n_strips;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            use_i8 ? vk->pb_p_swiglu_i8 : vk->pb_p_swiglu);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (sb_mpad_max + 3u) >> 2u, n_strips, 1u);

        /* Phase A (X^T & C_gu^T) read done -> Phase B (C_down^T) reuses [meta_end..) while H^T stays live at top */
        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 5u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 6u);
        }

        /* ---- Stage 3: Down Multi-Wave CoopMat GEMM (H^T[top] -> C_down^T[meta_end..]) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_dn;
        push.param0   = use_i8 ? 16u : 32u; /* 512/32 (INT8) or 512/16 (FP16) */
        push.param1   = 32u;                /* n_tiles_x = 2048 / 64 */
        push.param2   = 512u;               /* k_elems */
        push.param3   = 32u * 4096u;
        for (uint32_t mt = 0u; mt < 4u; mt++) {
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t bk = mt * 4u + ci;
                if (dn_cnt[bk] == 0u) continue;
                push.param4 = dn_off[bk];
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    use_i8 ? vk->pb_p_coop_i8[mt][ci] : vk->pb_p_coop[mt][ci]);
                vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vk->CmdDispatch(vk->cmd, 32u, dn_cnt[bk], 1u);
            }
        }

        /* H^T at slab top is now DEAD -> full READ|WRITE barrier before Stage 4a aliases y_pair at slab top! */
        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 7u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 8u);
        }

        /* ---- Stage 4a + 4b: Multi-chunk Down Epilogue + Active Reduce (<= y_pair_cap_pairs/chunk) ---- */
        for (uint32_t rc = 0u; rc < n_rchunks; rc++) {
            if (rc > 0u) {
                qvk_cmd_barrier(vk,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                if (prof_this_sb && rc == 1u) {
                    vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 12u);
                }
                vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                          0u, 1u, &vk->pb_desc_set, 0u, NULL);
            }
            memset(&push, 0, sizeof(push));
            push.meta_bda = vk->pb_meta_bda + (uint64_t)off_smeta;
            push.buf0_bda = sb_bda_ypair;
            push.aux0_bda = bda_hmeta;
            push.param0   = rc_strip_cnt[rc];
            push.param4   = rc_strip_start[rc];
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                use_i8 ? vk->pb_p_down_epi_i8 : vk->pb_p_down_epi);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd,
                            use_i8 ? ((rc_m_max[rc] + 3u) >> 2u) : ((rc_m_max[rc] + 7u) >> 3u),
                            rc_strip_cnt[rc], 4u);

            qvk_cmd_barrier(vk,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (prof_this_sb && rc == 0u) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 9u);
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 10u);
            } else if (prof_this_sb && rc == 1u) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 13u);
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 14u);
            }

            if (rc_n_act[rc] > 0u) {
                qvk_fitq_push_t rpush;
                memset(&rpush, 0, sizeof(rpush));
                rpush.meta_bda = vk->pb_meta_bda + (uint64_t)rc_off_csr[rc];
                rpush.buf0_bda = sb_bda_ypair;
                rpush.buf1_bda = ygpu_bda;
                rpush.param0   = rc_n_act[rc];
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_reduce_y_act);
                vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(rpush), &rpush);
                vk->CmdDispatch(vk->cmd, QVK_DIM / 256u, rc_n_act[rc], 1u);
            }
            if (prof_this_sb && rc == 0u) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 11u);
            } else if (prof_this_sb && rc == 1u) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 15u);
            }
        }

        cmd_strip_cols += sum_strip_cols;
        sum_pairs      += sb_pairs;
        sum_strips     += n_strips;
        subbatch_idx++;
    }

    if (exp_hits)   atomic_fetch_add_explicit(&vk->stat_exp_cache_hits,   exp_hits,   memory_order_relaxed);
    if (exp_misses) atomic_fetch_add_explicit(&vk->stat_exp_cache_misses, exp_misses, memory_order_relaxed);

    if (subbatch_idx == 0u || sum_pairs == 0u) goto fail_record;

    /* Flush Adreno L2 writes on y_gpu DMA-BUF to external system memory before semaphore/fence signal */
    {
        VkMemoryBarrier ext_mb;
        ext_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        ext_mb.pNext         = NULL;
        ext_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ext_mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vk->CmdPipelineBarrier(vk->cmd,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                               0u, 1u, &ext_mb, 0u, NULL, 0u, NULL);
    }
    if (pb_prof_span) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk->pb_qpool, 17u);
    }

    const uint64_t t_prep = q4_now_ns();
    if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) {
        vk->cmd = vk->pb_cmds[0];
        goto fail_submit;
    }
    vk->cmd = vk->pb_cmds[0];

    if (!vk->pb_meta_coherent && vk->FlushMappedMemoryRanges) {
        VkMappedMemoryRange rng;
        memset(&rng, 0, sizeof(rng));
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = vk->pb_meta_mem;
        rng.offset = 0u;
        rng.size   = VK_WHOLE_SIZE;
        (void)vk->FlushMappedMemoryRanges(vk->dev, 1u, &rng);
    }

    const uint32_t n_cmds = cmd_idx + 1u;
    uint32_t n_submitted = 0u;
    VkResult sr = VK_SUCCESS;
    for (uint32_t ci = 0u; ci < n_cmds; ci++) {
        VkSubmitInfo si;
        memset(&si, 0, sizeof(si));
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1u;
        si.pCommandBuffers    = &vk->pb_cmds[ci];
        if (ci + 1u < n_cmds) {
            sr = vk->QueueSubmit(vk->queue, 1u, &si, VK_NULL_HANDLE);
        } else if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
            uint64_t next_val = vk->tl_val + 1ULL;
            VkTimelineSemaphoreSubmitInfo tsi;
            memset(&tsi, 0, sizeof(tsi));
            tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
            tsi.signalSemaphoreValueCount = 1u;
            tsi.pSignalSemaphoreValues    = &next_val;
            si.pNext                      = &tsi;
            si.signalSemaphoreCount       = 1u;
            si.pSignalSemaphores          = &vk->tl_sem;
            sr = vk->QueueSubmit(vk->queue, 1u, &si, VK_NULL_HANDLE);
            if (sr == VK_SUCCESS) vk->tl_val = next_val;
        } else {
            (void)vk->ResetFences(vk->dev, 1u, &vk->fence);
            sr = vk->QueueSubmit(vk->queue, 1u, &si, vk->fence);
        }
        if (sr != VK_SUCCESS) break;
        n_submitted++;
    }

    if (sr != VK_SUCCESS) {
        /* Guardrail G6: NEVER call vkGetDeviceFaultInfoEXT! */
        if (sr == VK_ERROR_DEVICE_LOST) {
            vk->device_lost = true;
        } else if (n_submitted > 0u && vk->DeviceWaitIdle) {
            /* Drain already-submitted earlier TDR chunks before returning error so caller
             * cannot unpin Tier-2 slabs, reuse aliased y_gpu, or reset live pb_cmds[0]. */
            VkResult wr = vk->DeviceWaitIdle(vk->dev);
            if (wr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        }
        goto fail_submit;
    }

    free(sorted_heap);
    vk->pb_inflight_experts    = sum_experts;
    vk->pb_inflight_pairs      = sum_pairs;
    vk->pb_inflight_subbatches = subbatch_idx;
    vk->pb_inflight_submits    = n_cmds;
    vk->pb_inflight_strips     = sum_strips;
    vk->pb_inflight_bytes      = sum_bytes;
    vk->pb_inflight_t0_ns      = t0;
    vk->pb_inflight_t_prep_ns  = t_prep;
    vk->pb_inflight_t_sub_ns   = q4_now_ns();
    vk->pb_inflight_hw_span    = pb_prof_span;
    vk->pb_inflight_hw_prof    = pb_prof_hw;
    vk->pb_inflight_hw_h1      = pb_prof_sb0_h1;
    vk->pb_has_inflight        = true;
    return 0;

fail_record:
    (void)vk->EndCommandBuffer(vk->cmd);
    vk->cmd = vk->pb_cmds[0];
fail_submit:
    free(sorted_heap);
    atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
}

static int qvk_submit_pass_b_async_ex_impl(void *impl,
                                           uint32_t s_tok,
                                           uint32_t x_moe_tok_off,
                                           size_t   ygpu_byte_off,
                                           const q4_pass_b_gpu_expert_t *experts,
                                           uint32_t n_experts,
                                           const uint16_t *csr_tok,
                                           const float *csr_w) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk) return -1;
    return qvk_submit_pass_b_async_mode(vk, vk->pb_use_int8 && vk->has_coop_pass_b_i8,
                                        s_tok, x_moe_tok_off, ygpu_byte_off,
                                        experts, n_experts, csr_tok, csr_w);
}

static int qvk_submit_pass_b_async_impl(void *impl,
                                        uint32_t s_tok,
                                        const q4_pass_b_gpu_expert_t *experts,
                                        uint32_t n_experts,
                                        const uint16_t *csr_tok,
                                        const float *csr_w) {
    return qvk_submit_pass_b_async_ex_impl(impl, s_tok, 0u, 0u, experts, n_experts, csr_tok, csr_w);
}

static int qvk_wait_pass_b_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || !vk->pb_has_inflight) return -1;
    vk->pb_has_inflight = false;

    const uint64_t t_w0 = q4_now_ns();
    VkResult wr = VK_SUCCESS;
    if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
        uint64_t cur = 0ULL;
        wr = vk->GetSemaphoreCounterValue(vk->dev, vk->tl_sem, &cur);
        if (wr == VK_SUCCESS && cur < vk->tl_val) {
            VkSemaphoreWaitInfo swi;
            memset(&swi, 0, sizeof(swi));
            swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
            swi.semaphoreCount = 1u;
            swi.pSemaphores    = &vk->tl_sem;
            swi.pValues        = &vk->tl_val;
            wr = vk->WaitSemaphores(vk->dev, &swi, 10000000000ULL);
        }
    } else {
        wr = vk->WaitForFences(vk->dev, 1u, &vk->fence, VK_TRUE, 10000000000ULL);
    }

    if (wr != VK_SUCCESS) {
        /* Guardrail G6: NEVER call vkGetDeviceFaultInfoEXT! */
        if (wr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    const uint64_t t_done    = q4_now_ns();
    const uint64_t prep_ns   = (vk->pb_inflight_t_prep_ns >= vk->pb_inflight_t0_ns)
                             ? (vk->pb_inflight_t_prep_ns - vk->pb_inflight_t0_ns) : 0ULL;
    const uint64_t submit_ns = (vk->pb_inflight_t_sub_ns >= vk->pb_inflight_t_prep_ns)
                             ? (vk->pb_inflight_t_sub_ns - vk->pb_inflight_t_prep_ns) : 0ULL;
    const uint64_t wait_ns   = (t_done >= t_w0) ? (t_done - t_w0) : 0ULL;
    const uint64_t gpu_ns    = (t_done >= vk->pb_inflight_t_sub_ns)
                             ? (t_done - vk->pb_inflight_t_sub_ns) : 0ULL;
    const uint64_t dt        = (t_done >= vk->pb_inflight_t0_ns)
                             ? (t_done - vk->pb_inflight_t0_ns) : 0ULL;

    vk->pb_prof_calls       += 1ULL;
    vk->pb_prof_subbatches  += vk->pb_inflight_subbatches;
    vk->pb_prof_submits     += vk->pb_inflight_submits;
    vk->pb_prof_strips      += vk->pb_inflight_strips;
    vk->pb_prof_total_pairs += vk->pb_inflight_pairs;
    vk->pb_prof_prep_ns     += prep_ns;
    vk->pb_prof_submit_ns   += submit_ns;
    vk->pb_prof_wait_ns     += wait_ns;
    vk->pb_prof_gpu_wall_ns += gpu_ns;

    if (vk->verbose || vk->prof_enabled) {
        const uint32_t mhz = qvk_read_gpu_mhz();
        if (mhz > vk->pb_prof_mhz_peak) vk->pb_prof_mhz_peak = mhz;
        if (mhz > 0u && vk->pb_prof_mhz_start == 0u) vk->pb_prof_mhz_start = mhz;
    }

    if (vk->pb_qpool != VK_NULL_HANDLE &&
        vk->GetQueryPoolResults && vk->timestamp_period_ns > 0.0) {
        if (vk->pb_inflight_hw_prof) {
            const uint32_t n_q = vk->pb_inflight_hw_h1 ? 16u : 12u;
            uint64_t ts[16];
            memset(ts, 0, sizeof(ts));
            if (vk->GetQueryPoolResults(vk->dev, vk->pb_qpool, 0u, n_q, sizeof(ts), ts,
                                        sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const double p = vk->timestamp_period_ns;
                for (uint32_t s = 0u; s < 6u; s++) {
                    const uint64_t a = ts[2u * s + 0u];
                    const uint64_t b = ts[2u * s + 1u];
                    if (b >= a) vk->pb_prof_hw_ns[s] += (uint64_t)((double)(b - a) * p);
                }
                if (vk->pb_inflight_hw_h1) {
                    if (ts[13] >= ts[12]) vk->pb_prof_hw_ns[4] += (uint64_t)((double)(ts[13] - ts[12]) * p);
                    if (ts[15] >= ts[14]) vk->pb_prof_hw_ns[5] += (uint64_t)((double)(ts[15] - ts[14]) * p);
                }
                vk->pb_prof_hw_samples++;
            }
        }
        /* #1247/#1327: Read full-layer true GPU HW span [slot 16 -> slot 17] separately
         * (always active when ts_avail so #1327 adaptive frac gets exact hw_gpu_ms even without -v!) */
        if (vk->pb_inflight_hw_span) {
            uint64_t ts_tot[2] = { 0ULL, 0ULL };
            if (vk->GetQueryPoolResults(vk->dev, vk->pb_qpool, 16u, 2u, sizeof(ts_tot), ts_tot,
                                        sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                if (ts_tot[1] >= ts_tot[0]) {
                    vk->pb_prof_hw_total_ns +=
                        (uint64_t)((double)(ts_tot[1] - ts_tot[0]) * vk->timestamp_period_ns);
                }
            }
        }
    }

    atomic_fetch_add_explicit(&vk->stat_calls,   1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_experts, vk->pb_inflight_experts, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_bytes,   vk->pb_inflight_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_ns,      dt, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_prep_ns, prep_ns + submit_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_gpu_ns,  gpu_ns, memory_order_relaxed);
    return 0;
}

static const char *qvk_code_name(uint8_t cid) {
    switch (cid & 3u) {
        case 0u: return "t2";
        case 1u: return "t2p5";
        case 2u: return "t3";
        case 3u: return "t4";
        default: return "?";
    }
}

typedef struct qvk_vec_cmp_s {
    double   cos_sim;
    double   rel_l2;
    double   max_err;
    double   norm_a;
    double   norm_b;
    uint32_t max_tok;
    uint32_t max_ch;
    uint32_t nan_a;
    uint32_t nan_b;
} qvk_vec_cmp_t;

static qvk_vec_cmp_t qvk_cmp_vecs(const float *a, const float *b, uint32_t s_tok) {
    qvk_vec_cmp_t r;
    memset(&r, 0, sizeof(r));
    double dot = 0.0, na2 = 0.0, nb2 = 0.0, diff2 = 0.0;
    for (uint32_t t = 0u; t < s_tok; t++) {
        const float *pa = a + (size_t)t * QVK_DIM;
        const float *pb = b + (size_t)t * QVK_DIM;
        for (uint32_t c = 0u; c < QVK_DIM; c++) {
            const float va = pa[c];
            const float vb = pb[c];
            const bool fa = isfinite(va);
            const bool fb = isfinite(vb);
            if (!fa) r.nan_a++;
            if (!fb) r.nan_b++;
            if (!fa || !fb) continue;
            dot += (double)va * (double)vb;
            na2 += (double)va * (double)va;
            nb2 += (double)vb * (double)vb;
            const double d = (double)va - (double)vb;
            diff2 += d * d;
            const double ad = fabs(d);
            if (ad > r.max_err) {
                r.max_err = ad;
                r.max_tok = t;
                r.max_ch  = c;
            }
        }
    }
    r.norm_a = sqrt(na2);
    r.norm_b = sqrt(nb2);
    r.cos_sim = (r.norm_a > 0.0 && r.norm_b > 0.0) ? (dot / (r.norm_a * r.norm_b)) : ((r.norm_a == 0.0 && r.norm_b == 0.0) ? 1.0 : 0.0);
    r.rel_l2  = (r.norm_b > 0.0) ? (sqrt(diff2) / r.norm_b) : sqrt(diff2);
    return r;
}

static int qvk_probe_submit_and_wait(q4_tier2_gpu_vk_t *vk) {
    {
        VkMemoryBarrier ext_mb;
        ext_mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        ext_mb.pNext         = NULL;
        ext_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        ext_mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vk->CmdPipelineBarrier(vk->cmd,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                               0u, 1u, &ext_mb, 0u, NULL, 0u, NULL);
    }
    if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
    if (!vk->pb_meta_coherent && vk->FlushMappedMemoryRanges) {
        VkMappedMemoryRange rng;
        memset(&rng, 0, sizeof(rng));
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = vk->pb_meta_mem;
        rng.offset = 0u;
        rng.size   = VK_WHOLE_SIZE;
        (void)vk->FlushMappedMemoryRanges(vk->dev, 1u, &rng);
    }
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &vk->cmd;
    VkResult sr = VK_SUCCESS;
    if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
        uint64_t next_val = vk->tl_val + 1ULL;
        VkTimelineSemaphoreSubmitInfo tsi;
        memset(&tsi, 0, sizeof(tsi));
        tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        tsi.signalSemaphoreValueCount = 1u;
        tsi.pSignalSemaphoreValues    = &next_val;
        si.pNext                      = &tsi;
        si.signalSemaphoreCount       = 1u;
        si.pSignalSemaphores          = &vk->tl_sem;
        sr = vk->QueueSubmit(vk->queue, 1u, &si, VK_NULL_HANDLE);
        if (sr != VK_SUCCESS) return -2;
        vk->tl_val = next_val;
        VkSemaphoreWaitInfo swi;
        memset(&swi, 0, sizeof(swi));
        swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        swi.semaphoreCount = 1u;
        swi.pSemaphores    = &vk->tl_sem;
        swi.pValues        = &vk->tl_val;
        sr = vk->WaitSemaphores(vk->dev, &swi, 10000000000ULL);
    } else {
        (void)vk->ResetFences(vk->dev, 1u, &vk->fence);
        sr = vk->QueueSubmit(vk->queue, 1u, &si, vk->fence);
        if (sr != VK_SUCCESS) return -2;
        sr = vk->WaitForFences(vk->dev, 1u, &vk->fence, VK_TRUE, 10000000000ULL);
    }
    return (sr == VK_SUCCESS) ? 0 : -3;
}

static void qvk_probe_emit_copy(q4_tier2_gpu_vk_t *vk, uint32_t src_u32_off,
                                uint64_t dst_bda, uint32_t count_u32) {
    if (count_u32 == 0u) return;
    qvk_pb_push_t cp;
    memset(&cp, 0, sizeof(cp));
    cp.buf0_bda = dst_bda;
    cp.param0   = count_u32;
    cp.param1   = src_u32_off;
    vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                              0u, 1u, &vk->pb_desc_set, 0u, NULL);
    vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_audit_copy);
    vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(cp), &cp);
    vk->CmdDispatch(vk->cmd, (count_u32 + 63u) >> 6u, 1u, 1u);
}

static double qvk_probe_cos_i32(const int32_t *a, const int32_t *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

static void qvk_probe_i8_single_strip(q4_tier2_gpu_vk_t *vk,
                                      uint32_t layer_id,
                                      uint32_t s_tok,
                                      uint32_t x_moe_tok_off,
                                      size_t   ygpu_byte_off,
                                      const float *x_moe_host,
                                      const float *ygpu_host,
                                      int32_t  ygpu_dmabuf_fd,
                                      void   (*sync_dmabuf_read)(int32_t fd),
                                      const q4_pass_b_gpu_expert_t *ex,
                                      const uint16_t *csr_tok,
                                      const float *csr_w) {
    if (!vk || !vk->pb_p_audit_copy || !vk->has_coop_pass_b_i8 || !ex || ex->csr_cnt == 0u) return;
    const uint32_t s_m = (ex->csr_cnt > QVK_PB_STRIP_MAX_M) ? QVK_PB_STRIP_MAX_M : ex->csr_cnt;
    uint32_t m_tier = 0u;
    const uint32_t m_pad = q4_tier2_gpu_vk_pb_v2_pick_strip_m(s_m, &m_tier);
    const size_t ygpu_cap = (size_t)s_tok * QVK_DIM * sizeof(float);
    const size_t need_xt  = (size_t)2048u * m_pad;
    const size_t need_c   = (size_t)512u * m_pad * sizeof(int32_t);
    if (ygpu_cap < 4096u + need_xt || ygpu_cap < need_c) return;

    const qvk_fitq_exp_cache_entry_t *ce = qvk_resolve_fitq_expert_pb(
        vk, ex->desc, ex->weights_ptr, NULL, NULL);
    if (!ce) return;

    const q4_vk_pb_v2_slab_plan_t *v2p = &vk->pb_v2_plan_i8;
    const bool     gu_same_x = (ce->flags & 4u) != 0u;
    const uint32_t n_xs      = gu_same_x ? 1u : 2u;
    uint32_t off_x_t = 0u, off_c_gu_t = 0u, off_h_t = 0u, off_c_dn_t = 0u;
    if (!q4_tier2_gpu_vk_pb_v2_subbatch_fits(v2p, n_xs * m_pad, m_pad,
                                             &off_x_t, &off_c_gu_t, &off_h_t, &off_c_dn_t)) {
        return;
    }

    /* Populate 1-strip metadata in pb_meta_map */
    uint8_t *mbase = vk->pb_meta_map;
    uint32_t cur = 0u;
    const uint32_t off_tids  = cur; cur = qvk_align64(cur + s_m * 4u);
    const uint32_t off_rw    = cur; cur = qvk_align64(cur + s_m * 4u);
    const uint32_t off_xdesc = cur; cur = qvk_align64(cur + n_xs * (uint32_t)sizeof(qvk_pb_xslot_desc_t));
    const uint32_t off_gu    = cur; cur = qvk_align64(cur + 2u * (uint32_t)sizeof(qvk_pb_gemm_task_t));
    const uint32_t off_smeta = cur; cur = qvk_align64(cur + (uint32_t)sizeof(qvk_pb_strip_meta_t));
    const uint32_t off_dn    = cur;

    uint32_t *tids_dst = (uint32_t *)(void *)(mbase + off_tids);
    float    *rw_dst   = (float    *)(void *)(mbase + off_rw);
    for (uint32_t k = 0u; k < s_m; k++) {
        tids_dst[k] = csr_tok[ex->csr_off + k];
        rw_dst[k]   = csr_w[ex->csr_off + k];
    }

    const uint32_t g_xt_el   = off_x_t >> 2u;
    const uint32_t u_xt_el   = (off_x_t + (gu_same_x ? 0u : (m_pad * QVK_DIM))) >> 2u;
    const uint32_t g_cgut_el = off_c_gu_t >> 2u;
    const uint32_t u_cgut_el = (off_c_gu_t + m_pad * 512u * 4u) >> 2u;
    const uint32_t h_t_el    = off_h_t >> 2u;
    const uint32_t d_cdnt_el = off_c_dn_t >> 2u;

    qvk_pb_xslot_desc_t *xd = (qvk_pb_xslot_desc_t *)(void *)(mbase + off_xdesc);
    memset(xd, 0, n_xs * sizeof(*xd));
    xd[0].insign_bda  = ce->g_ins_bda;
    xd[0].tok_ids_bda = vk->pb_meta_bda + off_tids;
    xd[0].m_cnt       = s_m;
    xd[0].rot_in      = (uint32_t)ce->g_rot_in | (m_pad << 16u);
    xd[0].x_base_f16  = g_xt_el;
    xd[0].x_meta_off  = 0u;
    if (!gu_same_x) {
        xd[1].insign_bda  = ce->u_ins_bda;
        xd[1].tok_ids_bda = vk->pb_meta_bda + off_tids;
        xd[1].m_cnt       = s_m;
        xd[1].rot_in      = (uint32_t)ce->u_rot_in | (m_pad << 16u);
        xd[1].x_base_f16  = u_xt_el;
        xd[1].x_meta_off  = m_pad;
    }

    qvk_pb_gemm_task_t *gt = (qvk_pb_gemm_task_t *)(void *)(mbase + off_gu);
    memset(gt, 0, 2u * sizeof(*gt));
    gt[0].tiles_bda  = ce->g_tiles_bda; gt[0].x_base_f16 = g_xt_el; gt[0].c_base_f16 = g_cgut_el;
    gt[1].tiles_bda  = ce->u_tiles_bda; gt[1].x_base_f16 = u_xt_el; gt[1].c_base_f16 = u_cgut_el;

    qvk_pb_gemm_task_t *dt = (qvk_pb_gemm_task_t *)(void *)(mbase + off_dn);
    memset(dt, 0, sizeof(*dt));
    dt[0].tiles_bda  = ce->d_tiles_bda; dt[0].x_base_f16 = h_t_el;  dt[0].c_base_f16 = d_cdnt_el;

    qvk_pb_strip_meta_t *sm = (qvk_pb_strip_meta_t *)(void *)(mbase + off_smeta);
    memset(sm, 0, sizeof(*sm));
    sm->g_srow_bda   = ce->g_srow_bda;   sm->g_os_bda     = ce->g_os_bda;
    sm->u_srow_bda   = ce->u_srow_bda;   sm->u_os_bda     = ce->u_os_bda;
    sm->d_insign_bda = ce->d_ins_bda;    sm->d_srow_bda   = ce->d_srow_bda; sm->d_os_bda = ce->d_os_bda;
    sm->router_w_bda = vk->pb_meta_bda + off_rw;
    sm->g_cbase_f16  = g_cgut_el;        sm->u_cbase_f16  = u_cgut_el;
    sm->h_base_f16   = h_t_el;           sm->d_cbase_f16  = d_cdnt_el;
    sm->g_xmeta_off  = 0u;               sm->u_xmeta_off  = gu_same_x ? 0u : m_pad;
    sm->h_meta_off   = 0u;               sm->pair_base    = 0u;
    sm->m_cnt        = s_m;              sm->strip_m      = m_pad;
    sm->rot_packed0  = (uint32_t)ce->g_rot_out | ((uint32_t)ce->u_rot_out << 16u);
    sm->rot_packed1  = (uint32_t)ce->d_rot_in  | ((uint32_t)ce->d_rot_out << 16u);
    sm->g_unit       = ce->g_unit;       sm->g_c256_eff   = ce->g_c256_eff;
    sm->u_unit       = ce->u_unit;       sm->u_c256_eff   = ce->u_c256_eff;
    sm->d_unit       = ce->d_unit;       sm->d_c256_eff   = ce->d_c256_eff;

    /* Compute C11 reference intermediates for Gate/Up/Down */
    const uint8_t *gb = ex->weights_ptr + ex->desc->gate_off;
    const uint8_t *ub = ex->weights_ptr + ex->desc->up_off;
    const uint8_t *db = ex->weights_ptr + ex->desc->down_off;
    q4_fitq_mat_hdr_t hg, hu, hd;
    if (qvk_ref_read_hdr(gb, ex->desc->total_bytes - ex->desc->gate_off, 512u, 2048u, &hg) != 0 ||
        qvk_ref_read_hdr(ub, ex->desc->total_bytes - ex->desc->up_off,   512u, 2048u, &hu) != 0 ||
        qvk_ref_read_hdr(db, ex->desc->total_bytes - ex->desc->down_off, 2048u, 512u, &hd) != 0) {
        return;
    }
    int8_t  *wg_log = (int8_t  *)malloc(512u * 2048u);
    int8_t  *wg_sw  = (int8_t  *)malloc(512u * 2048u);
    int8_t  *wu_log = (int8_t  *)malloc(512u * 2048u);
    int8_t  *wd_log = (int8_t  *)malloc(2048u * 512u);
    int8_t  *wd_sw0 = (int8_t  *)malloc(512u * 512u);
    int8_t  *xt_ref = (int8_t  *)calloc(2048u, m_pad);
    int8_t  *ht_ref = (int8_t  *)calloc(512u,  m_pad);
    int32_t *cg_ref = (int32_t *)calloc(512u,  m_pad * sizeof(int32_t));
    int32_t *cd_ref = (int32_t *)calloc(512u,  m_pad * sizeof(int32_t));
    float   xsc_ref[64], hsc_ref[64];
    int32_t xsum_ref[64], hsum_ref[64];
    memset(xsc_ref,  0, sizeof(xsc_ref));  memset(hsc_ref,  0, sizeof(hsc_ref));
    memset(xsum_ref, 0, sizeof(xsum_ref)); memset(hsum_ref, 0, sizeof(hsum_ref));
    if (!wg_log || !wg_sw || !wu_log || !wd_log || !wd_sw0 || !xt_ref || !ht_ref || !cg_ref || !cd_ref) {
        free(wg_log); free(wg_sw); free(wu_log); free(wd_log); free(wd_sw0);
        free(xt_ref); free(ht_ref); free(cg_ref); free(cd_ref);
        return;
    }
    qvk_ref_decode_mat_s8(gb, &hg, wg_log);
    qvk_ref_decode_mat_s8(ub, &hu, wu_log);
    qvk_ref_decode_mat_s8(db, &hd, wd_log);
    for (uint32_t sw = 0u; sw < 512u; sw++) {
        const uint32_t row = ((sw & 31u) << 4u) | (sw >> 5u);
        memcpy(wg_sw  + (size_t)sw * 2048u, wg_log + (size_t)row * 2048u, 2048u);
        memcpy(wd_sw0 + (size_t)sw *  512u, wd_log + (size_t)row *  512u,  512u);
    }

    const uint16_t *gsr = (const uint16_t *)(const void *)(gb + hg.srow_off);
    const uint16_t *usr = (const uint16_t *)(const void *)(ub + hu.srow_off);
    const uint8_t  *gis = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (gb + hg.insign_off)  : NULL;
    const uint8_t  *gos = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (gb + hg.outsign_off) : NULL;
    const uint8_t  *uis = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (ub + hu.insign_off)  : NULL;
    const uint8_t  *uos = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (ub + hu.outsign_off) : NULL;
    const uint8_t  *dis = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (db + hd.insign_off)  : NULL;

    for (uint32_t c = 0u; c < s_m; c++) {
        float xg[2048], xu[2048], gv[512], uv[512], hv[512];
        int8_t qg[2048], qu[2048], qh[512];
        const uint32_t tok = tids_dst[c];
        memcpy(xg, x_moe_host + (size_t)tok * 2048u, sizeof(xg));
        qvk_ref_apply_signs(xg, gis, 2048u);
        qvk_ref_fwht_inplace(xg, 2048u, hg.rot_in);
        qvk_ref_quant_i8(xg, 2048u, qg, &xsc_ref[c], &xsum_ref[c]);
        for (uint32_t k = 0u; k < 2048u; k++) {
            xt_ref[q4_tier2_gpu_vk_pb_packed_b_byte_off(k, c, 2048u)] = qg[k];
        }

        float scu = xsc_ref[c]; int32_t sumu = xsum_ref[c];
        if (!gu_same_x) {
            memcpy(xu, x_moe_host + (size_t)tok * 2048u, sizeof(xu));
            qvk_ref_apply_signs(xu, uis, 2048u);
            qvk_ref_fwht_inplace(xu, 2048u, hu.rot_in);
            qvk_ref_quant_i8(xu, 2048u, qu, &scu, &sumu);
        } else {
            memcpy(qu, qg, sizeof(qu));
        }
        for (uint32_t sw = 0u; sw < 512u; sw++) {
            int32_t acc = 0;
            const int8_t *wr = wg_sw + (size_t)sw * 2048u;
            for (uint32_t k = 0u; k < 2048u; k++) acc += (int32_t)wr[k] * (int32_t)qg[k];
            cg_ref[(size_t)sw * m_pad + c] = acc;
        }
        qvk_ref_matvec_i8(wg_log, 512u, 2048u, qg, xsc_ref[c], xsum_ref[c], &hg, gsr, gos, gv);
        qvk_ref_matvec_i8(wu_log, 512u, 2048u, qu, scu,        sumu,        &hu, usr, uos, uv);
        for (uint32_t i = 0u; i < 512u; i++) hv[i] = qvk_ref_silu(gv[i]) * uv[i];
        qvk_ref_apply_signs(hv, dis, 512u);
        qvk_ref_fwht_inplace(hv, 512u, hd.rot_in);
        qvk_ref_quant_i8(hv, 512u, qh, &hsc_ref[c], &hsum_ref[c]);
        for (uint32_t k = 0u; k < 512u; k++) {
            ht_ref[q4_tier2_gpu_vk_pb_packed_b_byte_off(k, c, 512u)] = qh[k];
        }
        for (uint32_t sw = 0u; sw < 512u; sw++) {
            int32_t acc = 0;
            const int8_t *wr = wd_sw0 + (size_t)sw * 512u;
            for (uint32_t k = 0u; k < 512u; k++) acc += (int32_t)wr[k] * (int32_t)qh[k];
            cd_ref[(size_t)sw * m_pad + c] = acc;
        }
    }

    const uint64_t x_moe_bda = vk->pb_x_moe_bda + (uint64_t)x_moe_tok_off * QVK_DIM * sizeof(float);
    const uint64_t ygpu_bda  = vk->pb_ygpu_bda + (uint64_t)ygpu_byte_off;
    const uint64_t bda_xmeta = vk->scratch_bda + (uint64_t)v2p->off_x_meta;
    const uint64_t bda_hmeta = vk->scratch_bda + (uint64_t)v2p->off_h_meta;

    for (int stage_cap = 0; stage_cap <= 3; stage_cap++) {
        if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS) break;
        VkCommandBufferBeginInfo cbbi;
        memset(&cbbi, 0, sizeof(cbbi));
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) break;
        if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
            VkTileMemoryBindInfoQCOM bi;
            bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
            bi.pNext  = NULL;
            bi.memory = vk->scratch_mem;
            vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
        }
        vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                  0u, 1u, &vk->pb_desc_set, 0u, NULL);

        /* Stage 0: prep_x_i8 */
        qvk_pb_push_t push;
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + off_xdesc;
        push.buf0_bda = x_moe_bda;
        push.aux0_bda = bda_xmeta;
        push.param0   = n_xs;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_prep_x_i8);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (m_pad + 3u) >> 2u, n_xs, 1u);
        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        if (stage_cap == 0) {
            qvk_probe_emit_copy(vk, v2p->off_x_meta >> 2u, ygpu_bda, m_pad * 2u);
            qvk_probe_emit_copy(vk, g_xt_el, ygpu_bda + 4096u, (uint32_t)(need_xt >> 2u));
            if (qvk_probe_submit_and_wait(vk) != 0) break;
            if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
            const uint32_t *g_xm = (const uint32_t *)(const void *)ygpu_host;
            const int8_t   *g_xt = (const int8_t   *)(const void *)((const uint8_t *)ygpu_host + 4096u);
            uint32_t sc_mism = 0u, sum_mism = 0u, xt_mism = 0u;
            for (uint32_t c = 0u; c < m_pad; c++) {
                float gsc = 0.0f; memcpy(&gsc, &g_xm[c * 2u + 0u], 4u);
                int32_t gsum = (int32_t)g_xm[c * 2u + 1u];
                if (fabsf(gsc - xsc_ref[c]) > 1e-6f * (fabsf(xsc_ref[c]) + 1e-6f)) sc_mism++;
                if (abs(gsum - xsum_ref[c]) > 4) sum_mism++;
            }
            for (size_t i = 0u; i < need_xt; i++) {
                if (abs((int)g_xt[i] - (int)xt_ref[i]) > 1) xt_mism++;
            }
            float gsc0 = 0.0f; memcpy(&gsc0, &g_xm[0], 4u);
            fprintf(stderr,
                    "[q4-npu] pb_probe L%u e=%u m=%u(M%u) S0_prep_x: sc_mism=%u/%u sum_mism=%u/%u "
                    "xt_byte_mism=%u/%zu gpu_xm0=(%.6f,%d) cpu_xm0=(%.6f,%d) "
                    "gpu_xt0=[%d,%d,%d,%d] cpu_xt0=[%d,%d,%d,%d]\n",
                    layer_id, (unsigned)ex->expert_id, s_m, m_pad,
                    sc_mism, m_pad, sum_mism, m_pad, xt_mism, need_xt,
                    gsc0, (int32_t)g_xm[1], xsc_ref[0], xsum_ref[0],
                    (int)g_xt[0], (int)g_xt[16u], (int)g_xt[32u], (int)g_xt[48u],
                    (int)xt_ref[0], (int)xt_ref[16u], (int)xt_ref[32u], (int)xt_ref[48u]);
            continue;
        }

        /* Stage 1: Gate + Up SINT8 CoopMat */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + off_gu;
        push.param0   = 64u;
        push.param1   = 8u;
        push.param2   = 2048u;
        push.param3   = 8u * 4096u;
        push.param4   = 0u;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop_i8[m_tier][ce->g_code_id & 3u]);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, 8u, 1u, 1u);
        if (stage_cap >= 2) {
            push.param4 = 1u;
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop_i8[m_tier][ce->u_code_id & 3u]);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, 8u, 1u, 1u);
        }
        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        if (stage_cap == 1) {
            qvk_probe_emit_copy(vk, g_cgut_el, ygpu_bda, (uint32_t)(need_c >> 2u));
            if (qvk_probe_submit_and_wait(vk) != 0) break;
            if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
            const int32_t *g_cg = (const int32_t *)(const void *)ygpu_host;

            const double cos_exact = qvk_probe_cos_i32(g_cg, cg_ref, 512u * m_pad);
            int32_t max_diff = 0; uint32_t n_exact = 0u;
            for (uint32_t sw = 0u; sw < 512u; sw++) {
                for (uint32_t c = 0u; c < s_m; c++) {
                    int32_t d = abs(g_cg[sw * m_pad + c] - cg_ref[sw * m_pad + c]);
                    if (d > max_diff) max_diff = d;
                    if (d == 0) n_exact++;
                }
            }
            /* Scan gpu_C for cpu_C[0,0] to detect transpose/permutation immediately */
            int hit_sw = -1, hit_c = -1;
            const int32_t target0 = cg_ref[0];
            for (uint32_t sw = 0u; sw < 512u && hit_sw < 0; sw++) {
                for (uint32_t c = 0u; c < m_pad; c++) {
                    if (abs(g_cg[sw * m_pad + c] - target0) <= 2) { hit_sw = (int)sw; hit_c = (int)c; break; }
                }
            }
            /* Compute 6 diagnostic hypothesis cosines on tile 0 (sw=0..63, c=0..15) */
            int32_t h_colc[1024], h_sw1[1024], h_xt1[1024], h_both1[1024], h_u8[1024], h_bswap[1024], g_t0[1024];
            const uint32_t c_lim = (s_m < 16u) ? s_m : 16u;
            for (uint32_t r = 0u; r < 64u; r++) {
                for (uint32_t c = 0u; c < 16u; c++) {
                    g_t0[r * 16u + c] = (c < c_lim) ? g_cg[r * m_pad + c] : 0;
                    /* colC: what if mC stored column-major within 64x16 block? */
                    uint32_t lin_cm = c * 64u + r;
                    uint32_t cm_r   = lin_cm / 16u;
                    uint32_t cm_c   = lin_cm % 16u;
                    h_colc[r * 16u + c] = (cm_c < c_lim) ? cg_ref[cm_r * m_pad + cm_c] : 0;
                }
            }
            memset(h_sw1, 0, sizeof(h_sw1)); memset(h_xt1, 0, sizeof(h_xt1));
            memset(h_both1, 0, sizeof(h_both1)); memset(h_u8, 0, sizeof(h_u8));
            memset(h_bswap, 0, sizeof(h_bswap));
            for (uint32_t kt = 0u; kt < 64u; kt++) {
                int8_t sw_tile[64u * 32u];
                for (uint32_t r = 0u; r < 64u; r++) {
                    memcpy(sw_tile + r * 32u, wg_sw + (size_t)r * 2048u + kt * 32u, 32u);
                }
                const int8_t *xt_tile = xt_ref + (size_t)kt * 512u;
                for (uint32_t r = 0u; r < 64u; r++) {
                    for (uint32_t c = 0u; c < c_lim; c++) {
                        int32_t s_sw1 = 0, s_xt1 = 0, s_b1 = 0, s_u8 = 0, s_bs = 0;
                        for (uint32_t k = 0u; k < 32u; k++) {
                            int32_t a_ex = (int32_t)sw_tile[r * 32u + k];
                            int32_t b_ex = (int32_t)xt_tile[k * 16u + c];
                            int32_t a_s1 = (int32_t)sw_tile[(r * 8u + k) & 2047u];
                            int32_t b_s1 = (int32_t)xt_tile[(k * 4u + c) & 511u];
                            s_sw1 += a_s1 * b_ex;
                            s_xt1 += a_ex * b_s1;
                            s_b1  += a_s1 * b_s1;
                            s_u8  += (int32_t)(uint8_t)sw_tile[r * 32u + k] * (int32_t)(uint8_t)xt_tile[k * 16u + c];
                            s_bs  += (int32_t)sw_tile[r * 32u + (k ^ 3u)] * (int32_t)xt_tile[k * 16u + (c ^ 3u)];
                        }
                        h_sw1[r * 16u + c]   += s_sw1;
                        h_xt1[r * 16u + c]   += s_xt1;
                        h_both1[r * 16u + c] += s_b1;
                        h_u8[r * 16u + c]    += s_u8;
                        h_bswap[r * 16u + c] += s_bs;
                    }
                }
            }
            fprintf(stderr,
                    "[q4-npu] pb_probe L%u e=%u S1_gate_i32: cos_exact=%.6f exact=%u/%u max_diff=%d hit0=(%d,%d)\n"
                    "  hyp_cos: sW_s1=%.4f xT_s1=%.4f both_s1=%.4f colC=%.4f u8=%.4f bswap=%.4f\n"
                    "  gpu_col0[0..7]=[%d,%d,%d,%d,%d,%d,%d,%d] cpu_col0[0..7]=[%d,%d,%d,%d,%d,%d,%d,%d]\n"
                    "  gpu_row0[0..7]=[%d,%d,%d,%d,%d,%d,%d,%d] cpu_row0[0..7]=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                    layer_id, (unsigned)ex->expert_id, cos_exact, n_exact, 512u * s_m, max_diff, hit_sw, hit_c,
                    qvk_probe_cos_i32(g_t0, h_sw1, 1024u), qvk_probe_cos_i32(g_t0, h_xt1, 1024u),
                    qvk_probe_cos_i32(g_t0, h_both1, 1024u), qvk_probe_cos_i32(g_t0, h_colc, 1024u),
                    qvk_probe_cos_i32(g_t0, h_u8, 1024u), qvk_probe_cos_i32(g_t0, h_bswap, 1024u),
                    g_cg[0*m_pad], g_cg[1*m_pad], g_cg[2*m_pad], g_cg[3*m_pad],
                    g_cg[4*m_pad], g_cg[5*m_pad], g_cg[6*m_pad], g_cg[7*m_pad],
                    cg_ref[0*m_pad], cg_ref[1*m_pad], cg_ref[2*m_pad], cg_ref[3*m_pad],
                    cg_ref[4*m_pad], cg_ref[5*m_pad], cg_ref[6*m_pad], cg_ref[7*m_pad],
                    g_cg[0], g_cg[1], g_cg[2], g_cg[3], g_cg[4], g_cg[5], g_cg[6], g_cg[7],
                    cg_ref[0], cg_ref[1], cg_ref[2], cg_ref[3], cg_ref[4], cg_ref[5], cg_ref[6], cg_ref[7]);
            continue;
        }

        /* Stage 2: swiglu_i8 */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + off_smeta;
        push.aux0_bda = bda_xmeta;
        push.aux1_bda = bda_hmeta;
        push.param0   = 1u;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_swiglu_i8);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (m_pad + 3u) >> 2u, 1u, 1u);
        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

        if (stage_cap == 2) {
            const size_t need_ht = (size_t)512u * m_pad;
            qvk_probe_emit_copy(vk, v2p->off_h_meta >> 2u, ygpu_bda, m_pad * 2u);
            qvk_probe_emit_copy(vk, h_t_el, ygpu_bda + 4096u, (uint32_t)(need_ht >> 2u));
            if (qvk_probe_submit_and_wait(vk) != 0) break;
            if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
            const uint32_t *g_hm = (const uint32_t *)(const void *)ygpu_host;
            const int8_t   *g_ht = (const int8_t   *)(const void *)((const uint8_t *)ygpu_host + 4096u);
            uint32_t ht_mism = 0u;
            for (size_t i = 0u; i < need_ht; i++) {
                if (abs((int)g_ht[i] - (int)ht_ref[i]) > 2) ht_mism++;
            }
            float hsc0 = 0.0f; memcpy(&hsc0, &g_hm[0], 4u);
            fprintf(stderr,
                    "[q4-npu] pb_probe L%u e=%u S2_swiglu: ht_byte_mism=%u/%zu gpu_hm0=(%.6f,%d) cpu_hm0=(%.6f,%d)\n",
                    layer_id, (unsigned)ex->expert_id, ht_mism, need_ht,
                    hsc0, (int32_t)g_hm[1], hsc_ref[0], hsum_ref[0]);
            continue;
        }

        /* Stage 3: Down SINT8 CoopMat */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + off_dn;
        push.param0   = 16u;
        push.param1   = 32u;
        push.param2   = 512u;
        push.param3   = 32u * 4096u;
        push.param4   = 0u;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop_i8[m_tier][ce->d_code_id & 3u]);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, 32u, 1u, 1u);
        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

        qvk_probe_emit_copy(vk, d_cdnt_el, ygpu_bda, (uint32_t)(need_c >> 2u));
        if (qvk_probe_submit_and_wait(vk) != 0) break;
        if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
        const int32_t *g_cd = (const int32_t *)(const void *)ygpu_host;
        fprintf(stderr,
                "[q4-npu] pb_probe L%u e=%u S3_down_b0: cos=%.6f gpu_cd0=[%d,%d,%d,%d] cpu_cd0=[%d,%d,%d,%d]\n",
                layer_id, (unsigned)ex->expert_id, qvk_probe_cos_i32(g_cd, cd_ref, 512u * m_pad),
                g_cd[0], g_cd[m_pad], g_cd[2u * m_pad], g_cd[3u * m_pad],
                cd_ref[0], cd_ref[m_pad], cd_ref[2u * m_pad], cd_ref[3u * m_pad]);
    }

    free(wg_log); free(wg_sw); free(wu_log); free(wd_log); free(wd_sw0);
    free(xt_ref); free(ht_ref); free(cg_ref); free(cd_ref);
}

static bool qvk_run_pb_v2_int8_selftest(q4_tier2_gpu_vk_t *vk,
                                        double *out_cos,
                                        int32_t *out_max_diff) {
    if (out_cos)      *out_cos      = 0.0;
    if (out_max_diff) *out_max_diff = 0;
    if (!vk || !vk->io_map || vk->io_bda == 0ULL || vk->scratch_bda == 0ULL ||
        vk->pb_p_prep_x_i8 == VK_NULL_HANDLE || vk->pb_p_coop_i8[0][0] == VK_NULL_HANDLE) {
        return false;
    }

    uint32_t off_x_t = 0u, off_c_gu_t = 0u;
    if (!q4_tier2_gpu_vk_pb_v2_subbatch_fits(&vk->pb_v2_plan_i8, 16u, 16u,
                                             &off_x_t, &off_c_gu_t, NULL, NULL)) {
        return false;
    }
    const size_t need_fxin  = 16u * QVK_DIM * sizeof(float);
    const size_t need_fyout = 1024u * sizeof(int32_t);
    const size_t need_fmeta = 256u + 1024u * sizeof(uint32_t);
    if ((VkDeviceSize)vk->io_off_fxin  + need_fxin  > vk->io_total_bytes ||
        (VkDeviceSize)vk->io_off_fyout + need_fyout > vk->io_total_bytes ||
        (VkDeviceSize)vk->io_off_fmeta + need_fmeta > vk->io_total_bytes) {
        return false;
    }

    VkPipeline copy_pipe = vk->pb_p_audit_copy;
    bool owned_copy_pipe = false;
    if (copy_pipe == VK_NULL_HANDLE) {
        if (qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_audit_copy_u32,
                                              sizeof(spv_vk_pb_audit_copy_u32), false, &copy_pipe) != 0 ||
            copy_pipe == VK_NULL_HANDLE) {
            return false;
        }
        owned_copy_pipe = true;
    }

    int32_t *c_ref = (int32_t *)malloc(1024u * sizeof(int32_t));
    if (!c_ref) {
        if (owned_copy_pipe && vk->DestroyPipeline) vk->DestroyPipeline(vk->dev, copy_pipe, NULL);
        return false;
    }

    uint8_t  *mbase = vk->io_map + vk->io_off_fmeta;
    uint64_t  mbda  = vk->io_bda + (uint64_t)vk->io_off_fmeta;
    const uint32_t off_tids  = 0u;
    const uint32_t off_xdesc = 64u;
    const uint32_t off_gt    = 128u;
    const uint32_t off_tiles = 256u;

    float    *x_dst     = (float    *)(void *)(vk->io_map + vk->io_off_fxin);
    uint32_t *tiles_dst = (uint32_t *)(void *)(mbase + off_tiles);
    q4_tier2_gpu_vk_i8_selftest_build_inputs(x_dst, tiles_dst, c_ref);

    uint32_t *tids_dst = (uint32_t *)(void *)(mbase + off_tids);
    for (uint32_t c = 0u; c < 16u; c++) tids_dst[c] = c;

    qvk_pb_xslot_desc_t *xd = (qvk_pb_xslot_desc_t *)(void *)(mbase + off_xdesc);
    memset(xd, 0, sizeof(*xd));
    xd->insign_bda  = 0ULL;
    xd->tok_ids_bda = mbda + off_tids;
    xd->m_cnt       = 16u;
    xd->rot_in      = (16u << 16u); /* rot_in = 0, strip_m = 16 */
    xd->x_base_f16  = off_x_t >> 2u;
    xd->x_meta_off  = 0u;

    qvk_pb_gemm_task_t *gt = (qvk_pb_gemm_task_t *)(void *)(mbase + off_gt);
    memset(gt, 0, sizeof(*gt));
    gt->tiles_bda  = mbda + off_tiles;
    gt->x_base_f16 = off_x_t >> 2u;
    gt->c_base_f16 = off_c_gu_t >> 2u;

    memset(vk->io_map + vk->io_off_fyout, 0, need_fyout);

    bool ok = false;
    if (!vk->io_coherent && vk->FlushMappedMemoryRanges) {
        VkMappedMemoryRange rng;
        memset(&rng, 0, sizeof(rng));
        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        rng.memory = vk->io_mem;
        rng.offset = 0u;
        rng.size   = VK_WHOLE_SIZE;
        (void)vk->FlushMappedMemoryRanges(vk->dev, 1u, &rng);
    }

    if (vk->ResetCommandBuffer(vk->cmd, 0u) == VK_SUCCESS) {
        VkCommandBufferBeginInfo cbbi;
        memset(&cbbi, 0, sizeof(cbbi));
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk->BeginCommandBuffer(vk->cmd, &cbbi) == VK_SUCCESS) {
            if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
                VkTileMemoryBindInfoQCOM bi;
                bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
                bi.pNext  = NULL;
                bi.memory = vk->scratch_mem;
                vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
            }
            vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                      0u, 1u, &vk->pb_desc_set, 0u, NULL);

            qvk_pb_push_t push;
            memset(&push, 0, sizeof(push));
            push.meta_bda = mbda + off_xdesc;
            push.buf0_bda = vk->io_bda + (uint64_t)vk->io_off_fxin;
            push.aux0_bda = vk->scratch_bda + (uint64_t)vk->pb_v2_plan_i8.off_x_meta;
            push.param0   = 1u;
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_prep_x_i8);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, 4u, 1u, 1u);
            qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

            memset(&push, 0, sizeof(push));
            push.meta_bda = mbda + off_gt;
            push.param0   = 1u;    /* n_ktiles = 1 (K = 32) */
            push.param1   = 1u;    /* n_tiles_x = 1 (64 rows) */
            push.param2   = 32u;   /* k_elems */
            push.param3   = 1024u; /* c_stride = 64 * 16 */
            push.param4   = 0u;    /* task_base */
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop_i8[0][0]);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, 1u, 1u, 1u);
            qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

            memset(&push, 0, sizeof(push));
            push.buf0_bda = vk->io_bda + (uint64_t)vk->io_off_fyout;
            push.param0   = 1024u;
            push.param1   = off_c_gu_t >> 2u;
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, copy_pipe);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, 16u, 1u, 1u);

            if (vk->EndCommandBuffer(vk->cmd) == VK_SUCCESS) {
                VkSubmitInfo si;
                memset(&si, 0, sizeof(si));
                si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1u;
                si.pCommandBuffers    = &vk->cmd;
                VkResult sr = VK_ERROR_UNKNOWN;
                if (vk->has_timeline_sem && vk->tl_sem != VK_NULL_HANDLE) {
                    uint64_t next_val = vk->tl_val + 1ULL;
                    VkTimelineSemaphoreSubmitInfo tsi;
                    memset(&tsi, 0, sizeof(tsi));
                    tsi.sType                     = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
                    tsi.signalSemaphoreValueCount = 1u;
                    tsi.pSignalSemaphoreValues    = &next_val;
                    si.pNext                      = &tsi;
                    si.signalSemaphoreCount       = 1u;
                    si.pSignalSemaphores          = &vk->tl_sem;
                    sr = vk->QueueSubmit(vk->queue, 1u, &si, VK_NULL_HANDLE);
                    if (sr == VK_SUCCESS) {
                        vk->tl_val = next_val;
                        VkSemaphoreWaitInfo swi;
                        memset(&swi, 0, sizeof(swi));
                        swi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                        swi.semaphoreCount = 1u;
                        swi.pSemaphores    = &vk->tl_sem;
                        swi.pValues        = &vk->tl_val;
                        sr = vk->WaitSemaphores(vk->dev, &swi, 10000000000ULL);
                    }
                } else {
                    (void)vk->ResetFences(vk->dev, 1u, &vk->fence);
                    sr = vk->QueueSubmit(vk->queue, 1u, &si, vk->fence);
                    if (sr == VK_SUCCESS) {
                        sr = vk->WaitForFences(vk->dev, 1u, &vk->fence, VK_TRUE, 10000000000ULL);
                    }
                }
                if (sr == VK_SUCCESS) {
                    if (!vk->io_coherent && vk->InvalidateMappedMemoryRanges) {
                        VkMappedMemoryRange rng;
                        memset(&rng, 0, sizeof(rng));
                        rng.sType  = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
                        rng.memory = vk->io_mem;
                        rng.offset = 0u;
                        rng.size   = VK_WHOLE_SIZE;
                        (void)vk->InvalidateMappedMemoryRanges(vk->dev, 1u, &rng);
                    }
                    const int32_t *g_c = (const int32_t *)(const void *)(vk->io_map + vk->io_off_fyout);
                    ok = q4_tier2_gpu_vk_i8_selftest_eval(g_c, c_ref, 1024u, out_cos, out_max_diff);
                }
            }
        }
    }

    memset(vk->io_map + vk->io_off_fxin,  0, need_fxin);
    memset(vk->io_map + vk->io_off_fyout, 0, need_fyout);
    memset(vk->io_map + vk->io_off_fmeta, 0, need_fmeta);
    free(c_ref);
    if (owned_copy_pipe && vk->DestroyPipeline) {
        vk->DestroyPipeline(vk->dev, copy_pipe, NULL);
    }
    return ok;
}

static int qvk_audit_pass_b_ex_impl(void *impl,
                                    uint32_t layer_id,
                                    uint32_t s_tok,
                                    uint32_t x_moe_tok_off,
                                    size_t   ygpu_byte_off,
                                    const float *x_moe_host,
                                    const float *ygpu_host,
                                    int32_t  ygpu_dmabuf_fd,
                                    void   (*sync_dmabuf_read)(int32_t fd),
                                    const q4_pass_b_gpu_expert_t *experts,
                                    uint32_t n_experts,
                                    const uint16_t *csr_tok,
                                    const float *csr_w) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || vk->pb_audit_mode <= 0) return 0;
    if (vk->pb_audit_mode == 1 && vk->pb_audit_l0_done) return 0;
    if (!vk->has_coop_pass_b || !vk->pb_buffers_bound ||
        !x_moe_host || !ygpu_host || !experts || n_experts == 0u || !csr_tok || !csr_w ||
        s_tok == 0u || s_tok > Q4_TWO_PASS_KSUPER_2048) {
        return 0;
    }
    if (!vk->has_coop_pass_b_fp16 || !vk->has_coop_pass_b_i8) {
        if (!vk->pb_audit_l0_done) {
            fprintf(stderr, "[q4-npu] pb_audit L%u: skipped (fp16=%d i8=%d)\n",
                    layer_id, (int)vk->has_coop_pass_b_fp16, (int)vk->has_coop_pass_b_i8);
            vk->pb_audit_l0_done = true;
        }
        return 0;
    }

    /* Save production profiler/stat counters so diagnostic runs never skew Pass B telemetry */
    const uint64_t sv_calls      = vk->pb_prof_calls;
    const uint64_t sv_sb         = vk->pb_prof_subbatches;
    const uint64_t sv_submits    = vk->pb_prof_submits;
    const uint64_t sv_strips     = vk->pb_prof_strips;
    const uint64_t sv_pairs      = vk->pb_prof_total_pairs;
    const uint64_t sv_prep       = vk->pb_prof_prep_ns;
    const uint64_t sv_sub        = vk->pb_prof_submit_ns;
    const uint64_t sv_wait       = vk->pb_prof_wait_ns;
    const uint64_t sv_wall       = vk->pb_prof_gpu_wall_ns;
    const uint64_t sv_hwtot      = vk->pb_prof_hw_total_ns;
    const uint32_t sv_hwsamp     = vk->pb_prof_hw_samples;
    uint64_t sv_hw[6];
    memcpy(sv_hw, vk->pb_prof_hw_ns, sizeof(sv_hw));
    const uint64_t st_calls      = atomic_load_explicit(&vk->stat_calls,   memory_order_relaxed);
    const uint64_t st_experts    = atomic_load_explicit(&vk->stat_experts, memory_order_relaxed);
    const uint64_t st_bytes      = atomic_load_explicit(&vk->stat_bytes,   memory_order_relaxed);
    const uint64_t st_ns         = atomic_load_explicit(&vk->stat_ns,      memory_order_relaxed);
    const uint64_t st_prep       = atomic_load_explicit(&vk->stat_prep_ns, memory_order_relaxed);
    const uint64_t st_gpu        = atomic_load_explicit(&vk->stat_gpu_ns,  memory_order_relaxed);

    const size_t vec_bytes = (size_t)s_tok * QVK_DIM * sizeof(float);
    float *y_f16 = (float *)malloc(vec_bytes);
    float *y_i8  = (float *)malloc(vec_bytes);
    if (!y_f16 || !y_i8) {
        free(y_f16); free(y_i8);
        return -1;
    }

    int rc = 0;
    if (qvk_submit_pass_b_async_mode(vk, false, s_tok, x_moe_tok_off, ygpu_byte_off,
                                     experts, n_experts, csr_tok, csr_w) != 0 ||
        qvk_wait_pass_b_impl(vk) != 0) {
        rc = -1;
        goto done_audit;
    }
    if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
    memcpy(y_f16, ygpu_host, vec_bytes);

    if (qvk_submit_pass_b_async_mode(vk, true, s_tok, x_moe_tok_off, ygpu_byte_off,
                                     experts, n_experts, csr_tok, csr_w) != 0 ||
        qvk_wait_pass_b_impl(vk) != 0) {
        rc = -1;
        goto done_audit;
    }
    if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
    memcpy(y_i8, ygpu_host, vec_bytes);

    {
        const qvk_vec_cmp_t c = qvk_cmp_vecs(y_i8, y_f16, s_tok);
        fprintf(stderr,
                "[q4-npu] pb_audit L%u (s_tok=%u exp=%u): i8_vs_fp16 cos=%.6f rel_l2=%.5f max_err=%.5f "
                "at(t=%u,ch=%u) n_nan=(f16:%u i8:%u) norm=(f16:%.3f i8:%.3f)\n",
                layer_id, s_tok, n_experts, c.cos_sim, c.rel_l2, c.max_err,
                c.max_tok, c.max_ch, c.nan_b, c.nan_a, c.norm_b, c.norm_a);
    }

    /* Detailed Layer-0 per-strip + full-layer C11 CPU reference comparison (runs ONCE) */
    if (!vk->pb_audit_l0_done) {
        vk->pb_audit_l0_done = true;

        q4_pass_b_gpu_expert_t sorted_ex[QVK_PB_V2_MAX_SORT_EX];
        const uint32_t n_sort = (n_experts <= QVK_PB_V2_MAX_SORT_EX) ? n_experts : QVK_PB_V2_MAX_SORT_EX;
        memcpy(sorted_ex, experts, (size_t)n_sort * sizeof(sorted_ex[0]));
        q4_tier2_gpu_vk_sort_pb_jobs(sorted_ex, n_sort);

        /* Select up to 10 representative experts (first 4 + first unseen (m_tier, g, u, d, same_x)) */
        uint32_t pick_idx[10];
        uint32_t pick_sig[10];
        uint32_t n_pick = 0u;
        for (uint32_t ei = 0u; ei < n_sort && n_pick < 10u; ei++) {
            const qvk_fitq_exp_cache_entry_t *ce = qvk_resolve_fitq_expert_pb(
                vk, sorted_ex[ei].desc, sorted_ex[ei].weights_ptr, NULL, NULL);
            if (!ce) continue;
            uint32_t mt = 0u;
            (void)q4_tier2_gpu_vk_pb_v2_pick_strip_m(sorted_ex[ei].csr_cnt, &mt);
            const uint32_t same_x = (ce->flags & 4u) ? 1u : 0u;
            const uint32_t sig = (mt << 8u) | ((uint32_t)(ce->g_code_id & 3u) << 6u)
                               | ((uint32_t)(ce->u_code_id & 3u) << 4u)
                               | ((uint32_t)(ce->d_code_id & 3u) << 2u) | same_x;
            bool dup = false;
            if (ei >= 4u) {
                for (uint32_t p = 0u; p < n_pick; p++) {
                    if (pick_sig[p] == sig) { dup = true; break; }
                }
            }
            if (!dup) {
                pick_idx[n_pick] = ei;
                pick_sig[n_pick] = sig;
                n_pick++;
            }
        }

        float *s_f16g = (float *)malloc(vec_bytes);
        float *s_i8g  = (float *)malloc(vec_bytes);
        float *s_i8c  = (float *)malloc(vec_bytes);
        float *s_f32c = (float *)malloc(vec_bytes);
        float *s_hybc = (float *)malloc(vec_bytes);
        if (s_f16g && s_i8g && s_i8c && s_f32c && s_hybc) {
            for (uint32_t pi = 0u; pi < n_pick; pi++) {
                const q4_pass_b_gpu_expert_t *ex = &sorted_ex[pick_idx[pi]];
                const qvk_fitq_exp_cache_entry_t *ce = qvk_resolve_fitq_expert_pb(
                    vk, ex->desc, ex->weights_ptr, NULL, NULL);
                if (!ce) continue;
                uint32_t mt = 0u;
                const uint32_t m_pad = q4_tier2_gpu_vk_pb_v2_pick_strip_m(ex->csr_cnt, &mt);

                memset(s_i8c,  0, vec_bytes);
                memset(s_f32c, 0, vec_bytes);
                memset(s_hybc, 0, vec_bytes);
                if (q4_tier2_gpu_vk_cpu_ref_fitq_expert(
                        ex->desc, ex->weights_ptr, x_moe_host, s_tok,
                        csr_tok + ex->csr_off, csr_w + ex->csr_off, ex->csr_cnt,
                        s_i8c, s_f32c, s_hybc) != 0) {
                    continue;
                }
                if (qvk_submit_pass_b_async_mode(vk, false, s_tok, x_moe_tok_off, ygpu_byte_off,
                                                 ex, 1u, csr_tok, csr_w) != 0 ||
                    qvk_wait_pass_b_impl(vk) != 0) {
                    continue;
                }
                if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
                memcpy(s_f16g, ygpu_host, vec_bytes);

                if (qvk_submit_pass_b_async_mode(vk, true, s_tok, x_moe_tok_off, ygpu_byte_off,
                                                 ex, 1u, csr_tok, csr_w) != 0 ||
                    qvk_wait_pass_b_impl(vk) != 0) {
                    continue;
                }
                if (sync_dmabuf_read) sync_dmabuf_read(ygpu_dmabuf_fd);
                memcpy(s_i8g, ygpu_host, vec_bytes);

                const qvk_vec_cmp_t ci8  = qvk_cmp_vecs(s_i8g,  s_i8c,  s_tok);
                const qvk_vec_cmp_t cf16 = qvk_cmp_vecs(s_f16g, s_f32c, s_tok);
                const qvk_vec_cmp_t cq8  = qvk_cmp_vecs(s_i8c,  s_f32c, s_tok);
                const qvk_vec_cmp_t chyb = qvk_cmp_vecs(s_hybc, s_f32c, s_tok);
                fprintf(stderr,
                        "[q4-npu] pb_audit_strip L%u #%u e=%u m=%u(M%u) codes=(%s,%s,%s) same_x=%u: "
                        "i8g_vs_i8c cos=%.6f max=%.5f | f16g_vs_f32c cos=%.6f max=%.5f | "
                        "i8c_vs_f32c cos=%.6f | hyb_vs_f32c cos=%.6f\n",
                        layer_id, pi, (unsigned)ex->expert_id, ex->csr_cnt, m_pad,
                        qvk_code_name(ce->g_code_id), qvk_code_name(ce->u_code_id),
                        qvk_code_name(ce->d_code_id), (ce->flags & 4u) ? 1u : 0u,
                        ci8.cos_sim, ci8.max_err, cf16.cos_sim, cf16.max_err,
                        cq8.cos_sim, chyb.cos_sim);
            }

            /* #1280: Run 4-stage + 6-hypothesis HPM intermediate probe on first (t2,t2,t2) & first M16 strip */
            {
                int probe_t2 = -1, probe_m16 = -1;
                for (uint32_t pi = 0u; pi < n_pick; pi++) {
                    const q4_pass_b_gpu_expert_t *ex = &sorted_ex[pick_idx[pi]];
                    const qvk_fitq_exp_cache_entry_t *ce = qvk_resolve_fitq_expert_pb(
                        vk, ex->desc, ex->weights_ptr, NULL, NULL);
                    if (!ce) continue;
                    if (probe_t2 < 0 && ce->g_code_id == 0u && ce->u_code_id == 0u && ce->d_code_id == 0u) {
                        probe_t2 = (int)pick_idx[pi];
                    }
                    if (probe_m16 < 0 && ex->csr_cnt <= 16u) {
                        probe_m16 = (int)pick_idx[pi];
                    }
                }
                if (probe_t2 < 0 && n_pick > 0u) probe_t2 = (int)pick_idx[0];
                if (probe_t2 >= 0) {
                    qvk_probe_i8_single_strip(vk, layer_id, s_tok, x_moe_tok_off, ygpu_byte_off,
                                              x_moe_host, ygpu_host, ygpu_dmabuf_fd, sync_dmabuf_read,
                                              &sorted_ex[probe_t2], csr_tok, csr_w);
                }
                if (probe_m16 >= 0 && probe_m16 != probe_t2) {
                    qvk_probe_i8_single_strip(vk, layer_id, s_tok, x_moe_tok_off, ygpu_byte_off,
                                              x_moe_host, ygpu_host, ygpu_dmabuf_fd, sync_dmabuf_read,
                                              &sorted_ex[probe_m16], csr_tok, csr_w);
                }
            }

            /* For short prompts (e.g. 38-tok 37*43), also verify FULL-LAYER multi-strip sum vs CPU ref! */
            if (s_tok <= 64u && n_experts <= 256u) {
                memset(s_i8c,  0, vec_bytes);
                memset(s_f32c, 0, vec_bytes);
                memset(s_hybc, 0, vec_bytes);
                uint32_t n_ref_ok = 0u;
                for (uint32_t ei = 0u; ei < n_experts; ei++) {
                    const q4_pass_b_gpu_expert_t *ex = &experts[ei];
                    if (q4_tier2_gpu_vk_cpu_ref_fitq_expert(
                            ex->desc, ex->weights_ptr, x_moe_host, s_tok,
                            csr_tok + ex->csr_off, csr_w + ex->csr_off, ex->csr_cnt,
                            s_i8c, s_f32c, s_hybc) == 0) {
                        n_ref_ok++;
                    }
                }
                if (n_ref_ok == n_experts) {
                    const qvk_vec_cmp_t ci8  = qvk_cmp_vecs(y_i8,   s_i8c,  s_tok);
                    const qvk_vec_cmp_t cf16 = qvk_cmp_vecs(y_f16,  s_f32c, s_tok);
                    const qvk_vec_cmp_t cq8  = qvk_cmp_vecs(s_i8c,  s_f32c, s_tok);
                    const qvk_vec_cmp_t chyb = qvk_cmp_vecs(s_hybc, s_f32c, s_tok);
                    fprintf(stderr,
                            "[q4-npu] pb_audit_full L%u (s_tok=%u exp=%u): "
                            "i8g_vs_i8c cos=%.6f max=%.5f at(t=%u,ch=%u) | "
                            "f16g_vs_f32c cos=%.6f max=%.5f | "
                            "i8c_vs_f32c cos=%.6f | hyb_vs_f32c cos=%.6f\n",
                            layer_id, s_tok, n_experts,
                            ci8.cos_sim, ci8.max_err, ci8.max_tok, ci8.max_ch,
                            cf16.cos_sim, cf16.max_err, cq8.cos_sim, chyb.cos_sim);
                }
            }
        }
        free(s_f16g); free(s_i8g); free(s_i8c); free(s_f32c); free(s_hybc);
    }

done_audit:
    free(y_f16);
    free(y_i8);

    vk->pb_prof_calls       = sv_calls;
    vk->pb_prof_subbatches  = sv_sb;
    vk->pb_prof_submits     = sv_submits;
    vk->pb_prof_strips      = sv_strips;
    vk->pb_prof_total_pairs = sv_pairs;
    vk->pb_prof_prep_ns     = sv_prep;
    vk->pb_prof_submit_ns   = sv_sub;
    vk->pb_prof_wait_ns     = sv_wait;
    vk->pb_prof_gpu_wall_ns = sv_wall;
    vk->pb_prof_hw_total_ns = sv_hwtot;
    vk->pb_prof_hw_samples  = sv_hwsamp;
    memcpy(vk->pb_prof_hw_ns, sv_hw, sizeof(sv_hw));
    atomic_store_explicit(&vk->stat_calls,   st_calls,   memory_order_relaxed);
    atomic_store_explicit(&vk->stat_experts, st_experts, memory_order_relaxed);
    atomic_store_explicit(&vk->stat_bytes,   st_bytes,   memory_order_relaxed);
    atomic_store_explicit(&vk->stat_ns,      st_ns,      memory_order_relaxed);
    atomic_store_explicit(&vk->stat_prep_ns, st_prep,    memory_order_relaxed);
    atomic_store_explicit(&vk->stat_gpu_ns,  st_gpu,     memory_order_relaxed);
    return rc;
}

static void qvk_get_pass_b_prof_impl(const void *impl, q4_pass_b_gpu_prof_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    if (!vk) return;
    out->calls         = vk->pb_prof_calls;
    out->subbatches    = vk->pb_prof_subbatches;
    out->strips        = vk->pb_prof_strips;
    out->prep_ns       = vk->pb_prof_prep_ns;
    out->submit_ns     = vk->pb_prof_submit_ns;
    out->wait_ns       = vk->pb_prof_wait_ns;
    out->gpu_wall_ns   = vk->pb_prof_gpu_wall_ns;
    out->hw_s0_ns      = vk->pb_prof_hw_ns[0];
    out->hw_s1_gu_ns   = vk->pb_prof_hw_ns[1];
    out->hw_s2_swg_ns  = vk->pb_prof_hw_ns[2];
    out->hw_s3_dn_ns   = vk->pb_prof_hw_ns[3];
    out->hw_s4_epi_ns  = vk->pb_prof_hw_ns[4];
    out->hw_s4_red_ns  = vk->pb_prof_hw_ns[5];
    out->hw_samples    = vk->pb_prof_hw_samples;
    out->gpu_mhz_start = vk->pb_prof_mhz_start;
    out->gpu_mhz_peak  = vk->pb_prof_mhz_peak;
    out->hw_total_ns   = vk->pb_prof_hw_total_ns;
    out->total_pairs   = vk->pb_prof_total_pairs;
    out->mode_int8     = vk->pb_use_int8;
}

static void qvk_reset_pass_b_prof_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk) return;
    vk->pb_prof_calls       = 0ULL;
    vk->pb_prof_subbatches  = 0ULL;
    vk->pb_prof_submits     = 0ULL;
    vk->pb_prof_strips      = 0ULL;
    vk->pb_prof_prep_ns     = 0ULL;
    vk->pb_prof_submit_ns   = 0ULL;
    vk->pb_prof_wait_ns     = 0ULL;
    vk->pb_prof_gpu_wall_ns = 0ULL;
    memset(vk->pb_prof_hw_ns, 0, sizeof(vk->pb_prof_hw_ns));
    vk->pb_prof_hw_total_ns = 0ULL;
    vk->pb_prof_total_pairs = 0ULL;
    vk->pb_prof_hw_samples  = 0u;
    vk->pb_prof_mhz_start   = 0u;
    vk->pb_prof_mhz_peak    = 0u;
}

/* ============================================================================
 * #1718 EG-B11: Adreno 840 VK_QCOM_tile_memory_heap On-Chip GMEM QSA Execution
 * ========================================================================== */
static int qvk_qsa_ensure_io_buf(q4_tier2_gpu_vk_t *vk, VkDeviceSize need_bytes) {
    if (!vk || !vk->dev) return -1;
    const VkDeviceSize want = (need_bytes + 4095ULL) & ~4095ULL;
    if (vk->qsa_io_buf != VK_NULL_HANDLE && vk->qsa_io_cap >= want &&
        vk->qsa_io_map != NULL && vk->qsa_io_bda != 0ULL) {
        return 0;
    }
    if (vk->qsa_io_map && vk->qsa_io_mem && vk->UnmapMemory) {
        vk->UnmapMemory(vk->dev, vk->qsa_io_mem);
    }
    if (vk->qsa_io_mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, vk->qsa_io_mem, NULL);
    if (vk->qsa_io_buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL);
    vk->qsa_io_buf = VK_NULL_HANDLE;
    vk->qsa_io_mem = VK_NULL_HANDLE;
    vk->qsa_io_bda = 0ULL;
    vk->qsa_io_map = NULL;
    vk->qsa_io_cap = 0u;

    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = want;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, &vk->qsa_io_buf) != VK_SUCCESS) return -2;

    VkMemoryRequirements req;
    vk->GetBufferMemoryRequirements(vk->dev, vk->qsa_io_buf, &req);
    int mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }
    if (mti < 0) {
        vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL);
        vk->qsa_io_buf = VK_NULL_HANDLE;
        return -3;
    }

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &afi;
    mai.allocationSize  = (req.size > want) ? req.size : want;
    mai.memoryTypeIndex = (uint32_t)mti;
    if (vk->AllocateMemory(vk->dev, &mai, NULL, &vk->qsa_io_mem) != VK_SUCCESS) {
        vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL);
        vk->qsa_io_buf = VK_NULL_HANDLE;
        return -4;
    }
    if (vk->BindBufferMemory(vk->dev, vk->qsa_io_buf, vk->qsa_io_mem, 0u) != VK_SUCCESS) {
        vk->FreeMemory(vk->dev, vk->qsa_io_mem, NULL); vk->qsa_io_mem = VK_NULL_HANDLE;
        vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL); vk->qsa_io_buf = VK_NULL_HANDLE;
        return -5;
    }
    void *mp = NULL;
    if (vk->MapMemory(vk->dev, vk->qsa_io_mem, 0u, want, 0u, &mp) != VK_SUCCESS || !mp) {
        vk->FreeMemory(vk->dev, vk->qsa_io_mem, NULL); vk->qsa_io_mem = VK_NULL_HANDLE;
        vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL); vk->qsa_io_buf = VK_NULL_HANDLE;
        return -6;
    }

    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = vk->qsa_io_buf;
    uint64_t bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    if (bda == 0ULL) {
        if (vk->UnmapMemory) vk->UnmapMemory(vk->dev, vk->qsa_io_mem);
        vk->FreeMemory(vk->dev, vk->qsa_io_mem, NULL); vk->qsa_io_mem = VK_NULL_HANDLE;
        vk->DestroyBuffer(vk->dev, vk->qsa_io_buf, NULL); vk->qsa_io_buf = VK_NULL_HANDLE;
        return -7;
    }
    vk->qsa_io_map = (uint8_t *)mp;
    vk->qsa_io_cap = want;
    vk->qsa_io_bda = bda;
    return 0;
}

static int qvk_qsa_exec_on_slab(q4_tier2_gpu_vk_t *vk,
                                VkDeviceMemory tile_mem,
                                uint64_t tile_bda,
                                uint32_t tile_bytes,
                                bool bind_tile_mem,
                                uint64_t q_bda,
                                uint64_t k_bda,
                                uint64_t v_bda,
                                uint64_t s_bda,
                                uint64_t vc_bda,
                                uint64_t o_bda,
                                uint32_t m_tokens,
                                uint32_t n_kv,
                                uint32_t pos_start,
                                uint32_t kv_fmt,
                                bool causal,
                                float attn_scale,
                                bool has_vcenter,
                                double *out_gpu_ms) {
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (!vk || !vk->has_qsa_tile || vk->device_lost ||
        vk->has_inflight || vk->pb_has_inflight || tile_bda == 0ULL) return -1;

    q4_vk_qsa_tile_plan_t plan;
    if (q4_tier2_gpu_vk_qsa_plan_tile(m_tokens, n_kv, tile_bytes, &plan) != 0) return -2;

    vk->cmd = vk->pb_cmds[0];
    if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS) return -3;
    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) return -4;

    const bool use_ts = (vk->pb_qpool != VK_NULL_HANDLE && vk->timestamp_period_ns > 0.0 &&
                         vk->CmdResetQueryPool && vk->CmdWriteTimestamp && vk->GetQueryPoolResults);
    if (use_ts) {
        vk->CmdResetQueryPool(vk->cmd, vk->pb_qpool, 16u, 2u);
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->pb_qpool, 16u);
    }

    if (bind_tile_mem && tile_mem != VK_NULL_HANDLE && vk->CmdBindTileMemoryQCOM) {
        VkTileMemoryBindInfoQCOM bi;
        bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
        bi.pNext  = NULL;
        bi.memory = tile_mem;
        vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
    }

    const uint32_t base_flags = (causal ? 1u : 0u) | (has_vcenter ? 8u : 0u);
    const float    eff_scale  = (attn_scale > 0.0f) ? attn_scale : Q4_VK_QSA_ATTN_SCALE;

    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    if (plan.use_splitkv) {
        qvk_qsa_push_t push;
        memset(&push, 0, sizeof(push));
        push.q_bda       = q_bda;
        push.k_bda       = k_bda;
        push.v_bda       = v_bda;
        push.s_bda       = s_bda;
        push.vc_bda      = vc_bda;
        push.tile_bda    = tile_bda;
        push.o_bda       = o_bda;
        push.m_tokens    = m_tokens;
        push.n_kv        = n_kv;
        push.pos_start   = pos_start;
        push.kv_off      = 0u;
        push.kv_cnt      = plan.n_splits;
        push.kv_fmt      = kv_fmt;
        push.flags       = base_flags | 2u | 4u;
        push.aux_off_u32 = plan.aux_off_bytes >> 2u;
        push.attn_scale  = eff_scale;
        push.tile_stride = 0u;

        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->qsa_p_splitkv);
        vk->CmdPushConstants(vk->cmd, vk->qsa_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, plan.n_splits, Q4_QSA_HEADS_KV, m_tokens);

        vk->CmdPipelineBarrier(vk->cmd,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0u, 1u, &mb, 0u, NULL, 0u, NULL);

        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->qsa_p_reduce);
        vk->CmdPushConstants(vk->cmd, vk->qsa_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                             0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, Q4_QSA_HEADS_Q, m_tokens, 1u);
    } else {
        for (uint32_t c = 0u; c < plan.n_chunks; c++) {
            const uint32_t kv_off = c * plan.tile_kv;
            const uint32_t kv_cnt = (kv_off + plan.tile_kv <= n_kv) ? plan.tile_kv : (n_kv - kv_off);
            if (c > 0u) {
                vk->CmdPipelineBarrier(vk->cmd,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       0u, 1u, &mb, 0u, NULL, 0u, NULL);
            }
            qvk_qsa_push_t push;
            memset(&push, 0, sizeof(push));
            push.q_bda       = q_bda;
            push.k_bda       = k_bda;
            push.v_bda       = v_bda;
            push.s_bda       = s_bda;
            push.vc_bda      = vc_bda;
            push.tile_bda    = tile_bda;
            push.o_bda       = o_bda;
            push.m_tokens    = m_tokens;
            push.n_kv        = n_kv;
            push.pos_start   = pos_start;
            push.kv_off      = kv_off;
            push.kv_cnt      = kv_cnt;
            push.kv_fmt      = kv_fmt;
            push.flags       = base_flags | ((c == 0u) ? 2u : 0u) | ((c + 1u == plan.n_chunks) ? 4u : 0u);
            push.aux_off_u32 = plan.aux_off_bytes >> 2u;
            push.attn_scale  = eff_scale;
            push.tile_stride = plan.tile_kv;

            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->qsa_p_unpack_kv);
            vk->CmdPushConstants(vk->cmd, vk->qsa_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, kv_cnt, Q4_QSA_HEADS_KV, 1u);

            vk->CmdPipelineBarrier(vk->cmd,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0u, 1u, &mb, 0u, NULL, 0u, NULL);

            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->qsa_p_prefill);
            vk->CmdPushConstants(vk->cmd, vk->qsa_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, (m_tokens + 1u) / 2u, Q4_QSA_HEADS_KV, 1u);
        }
    }

    if (use_ts) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk->pb_qpool, 17u);
    }
    if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) return -5;

    if (vk->ResetFences(vk->dev, 1u, &vk->fence) != VK_SUCCESS) return -6;
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers    = &vk->cmd;

    const uint64_t tw0 = q4_now_ns();
    VkResult sr = vk->QueueSubmit(vk->queue, 1u, &si, vk->fence);
    if (sr != VK_SUCCESS) {
        if (sr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        return -7;
    }
    VkResult wr = vk->WaitForFences(vk->dev, 1u, &vk->fence, VK_TRUE, 15000000000ULL);
    const uint64_t tw1 = q4_now_ns();
    if (wr != VK_SUCCESS) {
        if (wr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        return -8;
    }

    double ms = (double)(tw1 - tw0) * 1e-6;
    if (use_ts) {
        uint64_t ts[2] = { 0ULL, 0ULL };
        if (vk->GetQueryPoolResults(vk->dev, vk->pb_qpool, 16u, 2u, sizeof(ts), ts,
                                    sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS &&
            ts[1] > ts[0]) {
            ms = (double)(ts[1] - ts[0]) * vk->timestamp_period_ns * 1e-6;
        }
    }
    if (out_gpu_ms) *out_gpu_ms = ms;
    return 0;
}

static bool qvk_supports_qsa_tile_impl(const void *impl, bool *out_tile_heap_active) {
    const q4_tier2_gpu_vk_t *vk = (const q4_tier2_gpu_vk_t *)impl;
    if (out_tile_heap_active) *out_tile_heap_active = (vk && vk->has_qsa_tile && vk->hpm_active);
    return (vk != NULL && vk->has_qsa_tile && !vk->device_lost);
}

static int qvk_run_qsa_attn_impl(void *impl,
                                 const float *q_f32,
                                 const void *k_raw,
                                 const void *v_raw,
                                 const uint16_t *scales_f16,
                                 const float *v_center,
                                 uint32_t m_tokens,
                                 uint32_t n_kv,
                                 uint32_t pos_start,
                                 uint32_t kv_fmt,
                                 bool causal,
                                 float attn_scale,
                                 float *o_f32,
                                 double *out_gpu_ms,
                                 bool *out_tile_heap_active) {
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_tile_heap_active) *out_tile_heap_active = false;
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || !vk->has_qsa_tile || vk->device_lost ||
        vk->has_inflight || vk->pb_has_inflight ||
        !q_f32 || !k_raw || !v_raw || !o_f32 || m_tokens == 0u || n_kv == 0u) {
        return -1;
    }
    if (kv_fmt != Q4_KV_FMT_FP16 && kv_fmt != Q4_KV_FMT_K8V4_G64) return -2;
    if (kv_fmt == Q4_KV_FMT_K8V4_G64 && !scales_f16) return -3;

    const size_t q_sz  = (size_t)m_tokens * Q4_QSA_HEADS_Q * Q4_QSA_HEAD_DIM * sizeof(float);
    const size_t o_sz  = q_sz;
    const size_t k_sz  = (size_t)n_kv * ((kv_fmt == Q4_KV_FMT_FP16) ? 1024u : 512u);
    const size_t v_sz  = (size_t)n_kv * ((kv_fmt == Q4_KV_FMT_FP16) ? 1024u : 256u);
    const size_t s_sz  = (kv_fmt == Q4_KV_FMT_K8V4_G64) ? ((size_t)n_kv * 32u) : 0u;
    const size_t vc_sz = v_center ? (512u * sizeof(float)) : 0u;

    const size_t off_q  = 0u;
    const size_t off_o  = (off_q + q_sz + 255u) & ~(size_t)255u;
    const size_t off_k  = (off_o + o_sz + 255u) & ~(size_t)255u;
    const size_t off_v  = (off_k + k_sz + 255u) & ~(size_t)255u;
    const size_t off_s  = (off_v + v_sz + 255u) & ~(size_t)255u;
    const size_t off_vc = (off_s + s_sz + 255u) & ~(size_t)255u;
    const size_t total  = (off_vc + vc_sz + 4095u) & ~(size_t)4095u;

    if (qvk_qsa_ensure_io_buf(vk, (VkDeviceSize)total) != 0) return -4;

    memcpy(vk->qsa_io_map + off_q, q_f32, q_sz);
    memcpy(vk->qsa_io_map + off_k, k_raw, k_sz);
    memcpy(vk->qsa_io_map + off_v, v_raw, v_sz);
    if (s_sz > 0u)  memcpy(vk->qsa_io_map + off_s,  scales_f16, s_sz);
    if (vc_sz > 0u) memcpy(vk->qsa_io_map + off_vc, v_center,   vc_sz);

    qvk_set_perf_hint(vk, true);
    int rc = qvk_qsa_exec_on_slab(
        vk, vk->scratch_mem, vk->scratch_bda, vk->scratch_bytes, vk->hpm_active,
        vk->qsa_io_bda + (uint64_t)off_q,
        vk->qsa_io_bda + (uint64_t)off_k,
        vk->qsa_io_bda + (uint64_t)off_v,
        (s_sz  > 0u) ? (vk->qsa_io_bda + (uint64_t)off_s)  : 0ULL,
        (vc_sz > 0u) ? (vk->qsa_io_bda + (uint64_t)off_vc) : 0ULL,
        vk->qsa_io_bda + (uint64_t)off_o,
        m_tokens, n_kv, pos_start, kv_fmt, causal, attn_scale, vc_sz > 0u,
        out_gpu_ms);
    if (rc != 0) return rc;

    memcpy(o_f32, vk->qsa_io_map + off_o, o_sz);
    if (out_tile_heap_active) *out_tile_heap_active = vk->hpm_active;
    return 0;
}

static const q4_tier2_gpu_ops_t k_qvk_ops = {
    "vulkan-1.4",
    qvk_destroy_impl,
    qvk_register_chunks_impl,
    qvk_is_iocoherent_impl,
    qvk_supports_expert_impl,
    qvk_submit_async_impl,
    qvk_wait_and_accum_impl,
    qvk_set_idle_impl,
    qvk_set_active_impl,
    qvk_get_stats_impl,
    qvk_supports_coop_pass_b_impl,
    qvk_bind_pass_b_buffers_impl,
    qvk_submit_pass_b_async_impl,
    qvk_submit_pass_b_async_ex_impl,
    qvk_wait_pass_b_impl,
    qvk_audit_pass_b_ex_impl,
    qvk_get_pass_b_prof_impl,
    qvk_reset_pass_b_prof_impl,
    qvk_supports_qsa_tile_impl,
    qvk_run_qsa_attn_impl
};

void *q4_tier2_gpu_vk_create_impl(uint32_t inter_dim, bool verbose,
                                  const q4_tier2_gpu_ops_t **out_ops) {
    if (out_ops) *out_ops = NULL;
    if (inter_dim == 0u) inter_dim = Q4_EXPERT_INTER;
    if (inter_dim != 512u) return NULL; /* Wave-11A Vulkan targets FITQ_TILE32 inter=512 */

    void *dl = NULL;
    static const char *const kVkPaths[] = {
        "libvulkan.so",
        "/system/lib64/libvulkan.so",
        "libvulkan.so.1"
    };
    for (size_t i = 0u; i < sizeof(kVkPaths) / sizeof(kVkPaths[0]) && !dl; i++) {
        dl = dlopen(kVkPaths[i], RTLD_NOW | RTLD_LOCAL);
    }
    if (!dl) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: libvulkan.so unavailable\n");
        return NULL;
    }

    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)calloc(1, sizeof(*vk));
    if (!vk) { (void)dlclose(dl); return NULL; }
    vk->dl_handle     = dl;
    vk->tile_heap_idx = -1;
    vk->inter_dim     = inter_dim;
    vk->verbose       = verbose;
    vk->max_strip     = q4_tier2_gpu_parse_max_strip(getenv("HARMONY_GPU_MAX_STRIP"));

    const char *perf_env = getenv("Q4_VK_PERF_HINT");
    vk->perf_hint_allowed = !(perf_env && (strcmp(perf_env, "off") == 0 ||
                                           strcmp(perf_env, "default") == 0 ||
                                           strcmp(perf_env, "0") == 0));

    atomic_init(&vk->stat_calls, 0ULL);
    atomic_init(&vk->stat_experts, 0ULL);
    atomic_init(&vk->stat_bytes, 0ULL);
    atomic_init(&vk->stat_ns, 0ULL);
    atomic_init(&vk->stat_prep_ns, 0ULL);
    atomic_init(&vk->stat_gpu_ns, 0ULL);
    atomic_init(&vk->stat_rb_ns, 0ULL);
    atomic_init(&vk->stat_xslots_total, 0ULL);
    atomic_init(&vk->stat_gu_tasks_total, 0ULL);
    atomic_init(&vk->stat_gu_t2_tasks, 0ULL);
    atomic_init(&vk->stat_exp_cache_hits, 0ULL);
    atomic_init(&vk->stat_exp_cache_misses, 0ULL);
    for (uint32_t pk = 0u; pk < Q4_GPU_PROF_STAGES; pk++) {
        atomic_init(&vk->stat_prof_ns[pk], 0ULL);
    }
    atomic_init(&vk->stat_prof_submit_ns, 0ULL);
    atomic_init(&vk->stat_prof_gap_ns, 0ULL);
    atomic_init(&vk->stat_fallbacks, 0ULL);

    qvk_load_sym(&vk->GetInstanceProcAddr, dlsym(dl, "vkGetInstanceProcAddr"));
    if (!vk->GetInstanceProcAddr) { qvk_destroy_impl(vk); return NULL; }

    qvk_load_sym(&vk->EnumerateInstanceVersion,
                 (void *)(uintptr_t)vk->GetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    qvk_load_sym(&vk->CreateInstance,
                 (void *)(uintptr_t)vk->GetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!vk->CreateInstance) { qvk_destroy_impl(vk); return NULL; }

    uint32_t inst_ver = VK_API_VERSION_1_0;
    if (vk->EnumerateInstanceVersion) (void)vk->EnumerateInstanceVersion(&inst_ver);
    uint32_t req_ver = (inst_ver >= VK_MAKE_API_VERSION(0, 1, 4, 0))
                           ? VK_MAKE_API_VERSION(0, 1, 4, 0)
                           : VK_API_VERSION_1_3;

    VkApplicationInfo app;
    memset(&app, 0, sizeof(app));
    app.sType            = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "harmony-q4-npu";
    app.apiVersion       = req_ver;

    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof(ici));
    ici.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    VkResult r = vk->CreateInstance(&ici, NULL, &vk->instance);
    if (r != VK_SUCCESS && req_ver > VK_API_VERSION_1_3) {
        app.apiVersion = VK_API_VERSION_1_3;
        r = vk->CreateInstance(&ici, NULL, &vk->instance);
    }
    if (r != VK_SUCCESS || vk->instance == VK_NULL_HANDLE) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    QVK_LOAD_INST(vk, DestroyInstance);
    QVK_LOAD_INST(vk, EnumeratePhysicalDevices);
    QVK_LOAD_INST(vk, GetPhysicalDeviceProperties);
    QVK_LOAD_INST(vk, GetPhysicalDeviceProperties2);
    QVK_LOAD_INST(vk, GetPhysicalDeviceFeatures2);
    QVK_LOAD_INST(vk, GetPhysicalDeviceMemoryProperties);
    QVK_LOAD_INST(vk, GetPhysicalDeviceQueueFamilyProperties);
    QVK_LOAD_INST(vk, EnumerateDeviceExtensionProperties);
    QVK_LOAD_INST(vk, CreateDevice);
    QVK_LOAD_INST(vk, GetDeviceProcAddr);
    QVK_LOAD_INST(vk, GetPhysicalDeviceCooperativeMatrixPropertiesKHR);
    if (!vk->EnumeratePhysicalDevices || !vk->GetPhysicalDeviceProperties ||
        !vk->GetPhysicalDeviceProperties2 || !vk->GetPhysicalDeviceFeatures2 ||
        !vk->GetPhysicalDeviceMemoryProperties || !vk->GetPhysicalDeviceQueueFamilyProperties ||
        !vk->EnumerateDeviceExtensionProperties || !vk->CreateDevice || !vk->GetDeviceProcAddr) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    uint32_t ndev = 0u;
    (void)vk->EnumeratePhysicalDevices(vk->instance, &ndev, NULL);
    if (ndev == 0u) { qvk_destroy_impl(vk); return NULL; }
    if (ndev > 8u) ndev = 8u;
    VkPhysicalDevice devs[8];
    (void)vk->EnumeratePhysicalDevices(vk->instance, &ndev, devs);
    vk->phys = devs[0];

    vk->GetPhysicalDeviceProperties(vk->phys, &vk->props);
    vk->GetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);
    if (vk->props.apiVersion < VK_API_VERSION_1_3) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan < 1.3 (%u.%u), falling back\n",
                             VK_API_VERSION_MAJOR(vk->props.apiVersion),
                             VK_API_VERSION_MINOR(vk->props.apiVersion));
        qvk_destroy_impl(vk);
        return NULL;
    }

    for (uint32_t h = 0u; h < vk->mem_props.memoryHeapCount; h++) {
        if (vk->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM) {
            vk->tile_heap_idx = (int)h;
        }
    }

    uint32_t next = 0u;
    (void)vk->EnumerateDeviceExtensionProperties(vk->phys, NULL, &next, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties *)calloc(next ? next : 1u, sizeof(*exts));
    if (!exts) { qvk_destroy_impl(vk); return NULL; }
    if (next > 0u) (void)vk->EnumerateDeviceExtensionProperties(vk->phys, NULL, &next, exts);

    bool ext_mem_fd = qvk_ext_listed(exts, next, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    bool ext_dmabuf = qvk_ext_listed(exts, next, VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME);
    bool ext_tile   = qvk_ext_listed(exts, next, VK_QCOM_TILE_MEMORY_HEAP_EXTENSION_NAME);
    bool ext_perf   = qvk_ext_listed(exts, next, VK_QCOM_QUEUE_PERF_HINT_EXTENSION_NAME);
    bool ext_rot    = qvk_ext_listed(exts, next, VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME);
    bool ext_coop   = qvk_ext_listed(exts, next, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    bool ext_qcmcv  = qvk_ext_listed(exts, next, "VK_QCOM_cooperative_matrix_conversion");
    free(exts);
    vk->has_coop_mat_conv = ext_qcmcv;
    if (verbose) {
        fprintf(stderr,
                "[q4-npu] tier2_gpu: probe VK_QCOM_cooperative_matrix_conversion=%s (device='%s')\n",
                ext_qcmcv ? "yes" : "no",
                vk->props.deviceName[0] ? vk->props.deviceName : "unknown-vk-gpu");
    }

    if (!ext_mem_fd || !ext_dmabuf) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan lacks DMA-BUF external memory ext\n");
        qvk_destroy_impl(vk);
        return NULL;
    }

    /* Query SubgroupSizeControl & QueuePerfHint properties + device features */
    VkPhysicalDeviceProperties2 p2;
    VkPhysicalDeviceSubgroupSizeControlProperties sgc;
    VkPhysicalDeviceQueuePerfHintPropertiesQCOM perf_p;
    memset(&p2, 0, sizeof(p2));
    memset(&sgc, 0, sizeof(sgc));
    memset(&perf_p, 0, sizeof(perf_p));
    p2.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    sgc.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    perf_p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_PROPERTIES_QCOM;
    p2.pNext     = &sgc;
    if (ext_perf) {
        sgc.pNext = &perf_p;
    }
    vk->GetPhysicalDeviceProperties2(vk->phys, &p2);
    vk->perf_supported_queues = ext_perf ? perf_p.supportedQueues : 0u;

    VkPhysicalDeviceFeatures2 f2;
    VkPhysicalDeviceVulkan11Features v11;
    VkPhysicalDeviceVulkan12Features v12;
    VkPhysicalDeviceVulkan13Features v13;
    VkPhysicalDeviceTileMemoryHeapFeaturesQCOM tile_f;
    VkPhysicalDeviceQueuePerfHintFeaturesQCOM perf_f;
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR rot_f;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_f;
    memset(&f2, 0, sizeof(f2));
    memset(&v11, 0, sizeof(v11));
    memset(&v12, 0, sizeof(v12));
    memset(&v13, 0, sizeof(v13));
    memset(&tile_f, 0, sizeof(tile_f));
    memset(&perf_f, 0, sizeof(perf_f));
    memset(&rot_f, 0, sizeof(rot_f));
    memset(&coop_f, 0, sizeof(coop_f));

    f2.sType     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    v11.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    v12.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    v13.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    tile_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_FEATURES_QCOM;
    perf_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_FEATURES_QCOM;
    rot_f.sType  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
    coop_f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    const bool can_query_rot = ext_rot || (vk->props.apiVersion >= VK_MAKE_API_VERSION(0, 1, 4, 0));
    void **ft = &f2.pNext;
    *ft = &v11; ft = &v11.pNext;
    *ft = &v12; ft = &v12.pNext;
    *ft = &v13; ft = &v13.pNext;
    if (ext_tile)      { *ft = &tile_f; ft = &tile_f.pNext; }
    if (ext_perf)      { *ft = &perf_f; ft = &perf_f.pNext; }
    if (can_query_rot) { *ft = &rot_f;  ft = &rot_f.pNext;  }
    if (ext_coop)      { *ft = &coop_f; ft = &coop_f.pNext; }
    vk->GetPhysicalDeviceFeatures2(vk->phys, &f2);

    /* Probe VK_KHR_cooperative_matrix shapes for Pass B v2:
     *   - v2-FP16: 64x16x16 FP16xFP16->FP16 SUBGROUP
     *   - v2-INT8: 64x16x32 SINT8xSINT8->SINT32 SUBGROUP (7.06 TOPS on Adreno 840v2, 2x FP16!) */
    bool coop_fp16_ok = false;
    bool coop_i8_ok   = false;
    if (ext_coop && coop_f.cooperativeMatrix == VK_TRUE &&
        vk->GetPhysicalDeviceCooperativeMatrixPropertiesKHR &&
        v12.vulkanMemoryModel == VK_TRUE &&
        v12.vulkanMemoryModelDeviceScope == VK_TRUE) {
        const bool fp16_feats = (v11.storageBuffer16BitAccess == VK_TRUE &&
                                 v12.shaderFloat16 == VK_TRUE);
        /* Guardrail G7 (#1283): SINT8 uint32-pointer stride quirk is Qualcomm Adreno-specific (0x5143) */
        const bool i8_feats   = (v12.shaderInt8 == VK_TRUE && vk->props.vendorID == 0x5143u);
        uint32_t ncm = 0u;
        if (vk->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(vk->phys, &ncm, NULL) == VK_SUCCESS &&
            ncm > 0u) {
            if (ncm > 64u) ncm = 64u;
            VkCooperativeMatrixPropertiesKHR cmps[64];
            for (uint32_t ci = 0u; ci < ncm; ci++) {
                memset(&cmps[ci], 0, sizeof(cmps[ci]));
                cmps[ci].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            }
            if (vk->GetPhysicalDeviceCooperativeMatrixPropertiesKHR(vk->phys, &ncm, cmps) == VK_SUCCESS) {
                for (uint32_t ci = 0u; ci < ncm; ci++) {
                    if (fp16_feats &&
                        cmps[ci].MSize == 64u && cmps[ci].NSize == 16u && cmps[ci].KSize == 16u &&
                        cmps[ci].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].scope == VK_SCOPE_SUBGROUP_KHR) {
                        coop_fp16_ok = true;
                    }
                    if (i8_feats &&
                        cmps[ci].MSize == 64u && cmps[ci].NSize == 16u && cmps[ci].KSize == 32u &&
                        cmps[ci].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                        cmps[ci].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                        cmps[ci].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                        cmps[ci].ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                        cmps[ci].scope == VK_SCOPE_SUBGROUP_KHR) {
                        coop_i8_ok = true;
                    }
                }
            }
        }
    }
    vk->pb_audit_mode = q4_tier2_gpu_vk_parse_pb_audit_env(getenv("Q4_GPU_PB_AUDIT"));
    const bool allow_pb_int8 = q4_tier2_gpu_vk_parse_pb_int8_env(getenv("Q4_GPU_PB_INT8"), true);
    const bool want_coop_i8  = coop_i8_ok && (allow_pb_int8 || vk->pb_audit_mode > 0);
    const bool want_coop     = coop_fp16_ok || want_coop_i8;

    const bool has_int64 = (f2.features.shaderInt64 == VK_TRUE);
    const bool has_bda   = (v12.bufferDeviceAddress == VK_TRUE);
    const bool has_idot  = (v13.shaderIntegerDotProduct == VK_TRUE);
    const bool has_sg64  = (v13.subgroupSizeControl == VK_TRUE &&
                            (sgc.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                            sgc.minSubgroupSize <= 64u && sgc.maxSubgroupSize >= 64u);

    if (!has_int64 || !has_bda || !has_idot || !has_sg64) {
        if (verbose) {
            fprintf(stderr,
                    "[q4-npu] tier2_gpu: Vulkan missing core gate (int64=%d bda=%d idot=%d sg64=%d)\n",
                    (int)has_int64, (int)has_bda, (int)has_idot, (int)has_sg64);
        }
        qvk_destroy_impl(vk);
        return NULL;
    }

    vk->has_tile_mem     = (ext_tile && tile_f.tileMemoryHeap == VK_TRUE && vk->tile_heap_idx >= 0);
    vk->has_perf_hint    = (ext_perf && perf_f.queuePerfHint == VK_TRUE);
    vk->has_timeline_sem = (v12.timelineSemaphore == VK_TRUE);
    vk->has_sg_rotate    = (can_query_rot &&
                            rot_f.shaderSubgroupRotate == VK_TRUE &&
                            rot_f.shaderSubgroupRotateClustered == VK_TRUE);
    const char *force_xor_env = getenv("Q4_VK_FORCE_XOR");
    const bool force_xor      = (force_xor_env && strcmp(force_xor_env, "1") == 0);
    vk->use_sg_rotate         = vk->has_sg_rotate && !force_xor;

    /* Select queue family (Q4_VK_QFAM=0|1|auto; auto prefers async compute only if perf_hint supports it) */
    uint32_t nqf = 0u;
    vk->GetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, NULL);
    if (nqf == 0u) { qvk_destroy_impl(vk); return NULL; }
    if (nqf > 16u) nqf = 16u;
    VkQueueFamilyProperties qfs[16];
    vk->GetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, qfs);

    uint32_t qfam_async = UINT32_MAX, qfam_any = UINT32_MAX;
    for (uint32_t i = 0u; i < nqf; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
            if (qfam_any == UINT32_MAX) qfam_any = i;
            if ((qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u && qfam_async == UINT32_MAX) {
                qfam_async = i;
            }
        }
    }
    const char *qf_env = getenv("Q4_VK_QFAM");
    if (qf_env && strcmp(qf_env, "0") == 0) {
        vk->qfam = qfam_any;
    } else if (qf_env && strcmp(qf_env, "1") == 0) {
        vk->qfam = (qfam_async != UINT32_MAX) ? qfam_async : qfam_any;
    } else {
        bool async_ok = (qfam_async != UINT32_MAX);
        if (async_ok && vk->has_perf_hint && vk->perf_hint_allowed &&
            vk->perf_supported_queues != 0u) {
            async_ok = ((qfs[qfam_async].queueFlags & vk->perf_supported_queues &
                         (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0u);
        }
        vk->qfam = async_ok ? qfam_async : qfam_any;
    }
    if (vk->qfam == UINT32_MAX) { qvk_destroy_impl(vk); return NULL; }
    vk->qfam_async_compute = ((qfs[vk->qfam].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = vk->qfam;
    qci.queueCount       = 1u;
    qci.pQueuePriorities = &qprio;

    const char *en_exts[8];
    uint32_t n_en = 0u;
    en_exts[n_en++] = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    en_exts[n_en++] = VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME;
    if (vk->has_tile_mem)  en_exts[n_en++] = VK_QCOM_TILE_MEMORY_HEAP_EXTENSION_NAME;
    if (vk->has_perf_hint) en_exts[n_en++] = VK_QCOM_QUEUE_PERF_HINT_EXTENSION_NAME;
    if (vk->use_sg_rotate && ext_rot) en_exts[n_en++] = VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME;
    if (want_coop)         en_exts[n_en++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;

    VkPhysicalDeviceFeatures2 en_f2;
    VkPhysicalDeviceVulkan11Features en_v11;
    VkPhysicalDeviceVulkan12Features en_v12;
    VkPhysicalDeviceVulkan13Features en_v13;
    VkPhysicalDeviceTileMemoryHeapFeaturesQCOM en_tile;
    VkPhysicalDeviceQueuePerfHintFeaturesQCOM en_perf;
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR en_rot;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_coop;
    memset(&en_f2, 0, sizeof(en_f2));
    memset(&en_v11, 0, sizeof(en_v11));
    memset(&en_v12, 0, sizeof(en_v12));
    memset(&en_v13, 0, sizeof(en_v13));
    memset(&en_tile, 0, sizeof(en_tile));
    memset(&en_perf, 0, sizeof(en_perf));
    memset(&en_rot, 0, sizeof(en_rot));
    memset(&en_coop, 0, sizeof(en_coop));

    en_f2.sType                        = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_f2.features.shaderInt64         = VK_TRUE;
    en_v11.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en_v11.storageBuffer16BitAccess    = coop_fp16_ok ? VK_TRUE : VK_FALSE;
    en_v12.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en_v12.bufferDeviceAddress         = VK_TRUE;
    en_v12.timelineSemaphore           = vk->has_timeline_sem ? VK_TRUE : VK_FALSE;
    en_v12.shaderFloat16               = coop_fp16_ok ? VK_TRUE : VK_FALSE;
    en_v12.shaderInt8                  = want_coop_i8 ? VK_TRUE : VK_FALSE;
    en_v12.vulkanMemoryModel           = want_coop ? VK_TRUE : VK_FALSE;
    en_v12.vulkanMemoryModelDeviceScope = want_coop ? VK_TRUE : VK_FALSE;
    en_v13.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en_v13.shaderIntegerDotProduct     = VK_TRUE;
    en_v13.subgroupSizeControl         = VK_TRUE;
    en_v13.maintenance4                = v13.maintenance4;
    en_tile.sType                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TILE_MEMORY_HEAP_FEATURES_QCOM;
    en_tile.tileMemoryHeap             = VK_TRUE;
    en_perf.sType                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_QUEUE_PERF_HINT_FEATURES_QCOM;
    en_perf.queuePerfHint              = VK_TRUE;
    en_rot.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR;
    en_rot.shaderSubgroupRotate        = VK_TRUE;
    en_rot.shaderSubgroupRotateClustered = VK_TRUE;
    en_coop.sType                      = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    en_coop.cooperativeMatrix          = VK_TRUE;

    void **et = &en_f2.pNext;
    if (coop_fp16_ok)      { *et = &en_v11;  et = &en_v11.pNext;  }
    *et = &en_v12; et = &en_v12.pNext;
    *et = &en_v13; et = &en_v13.pNext;
    if (vk->has_tile_mem)  { *et = &en_tile; et = &en_tile.pNext; }
    if (vk->has_perf_hint) { *et = &en_perf; et = &en_perf.pNext; }
    if (vk->use_sg_rotate) { *et = &en_rot;  et = &en_rot.pNext;  }
    if (want_coop)         { *et = &en_coop; et = &en_coop.pNext; }

    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext                   = &en_f2;
    dci.queueCreateInfoCount    = 1u;
    dci.pQueueCreateInfos       = &qci;
    dci.enabledExtensionCount   = n_en;
    dci.ppEnabledExtensionNames = en_exts;

    if (vk->CreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS || vk->dev == VK_NULL_HANDLE) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    QVK_LOAD_DEV(vk, DestroyDevice);
    QVK_LOAD_DEV(vk, GetDeviceQueue);
    QVK_LOAD_DEV(vk, DeviceWaitIdle);
    QVK_LOAD_DEV(vk, CreateBuffer);
    QVK_LOAD_DEV(vk, DestroyBuffer);
    QVK_LOAD_DEV(vk, GetBufferMemoryRequirements);
    QVK_LOAD_DEV(vk, GetBufferMemoryRequirements2);
    QVK_LOAD_DEV(vk, AllocateMemory);
    QVK_LOAD_DEV(vk, FreeMemory);
    QVK_LOAD_DEV(vk, BindBufferMemory);
    QVK_LOAD_DEV(vk, MapMemory);
    QVK_LOAD_DEV(vk, UnmapMemory);
    QVK_LOAD_DEV(vk, FlushMappedMemoryRanges);
    QVK_LOAD_DEV(vk, InvalidateMappedMemoryRanges);
    QVK_LOAD_DEV(vk, GetBufferDeviceAddress);
    if (!vk->GetBufferDeviceAddress) {
        PFN_vkVoidFunction p = vk->GetDeviceProcAddr(vk->dev, "vkGetBufferDeviceAddressKHR");
        qvk_load_sym(&vk->GetBufferDeviceAddress, (void *)(uintptr_t)p);
    }
    QVK_LOAD_DEV(vk, GetMemoryFdPropertiesKHR);
    QVK_LOAD_DEV(vk, CreateShaderModule);
    QVK_LOAD_DEV(vk, DestroyShaderModule);
    QVK_LOAD_DEV(vk, CreatePipelineLayout);
    QVK_LOAD_DEV(vk, DestroyPipelineLayout);
    QVK_LOAD_DEV(vk, CreatePipelineCache);
    QVK_LOAD_DEV(vk, DestroyPipelineCache);
    QVK_LOAD_DEV(vk, GetPipelineCacheData);
    QVK_LOAD_DEV(vk, CreateComputePipelines);
    QVK_LOAD_DEV(vk, DestroyPipeline);
    QVK_LOAD_DEV(vk, CreateCommandPool);
    QVK_LOAD_DEV(vk, DestroyCommandPool);
    QVK_LOAD_DEV(vk, AllocateCommandBuffers);
    QVK_LOAD_DEV(vk, FreeCommandBuffers);
    QVK_LOAD_DEV(vk, BeginCommandBuffer);
    QVK_LOAD_DEV(vk, EndCommandBuffer);
    QVK_LOAD_DEV(vk, ResetCommandBuffer);
    QVK_LOAD_DEV(vk, CmdBindPipeline);
    QVK_LOAD_DEV(vk, CmdPushConstants);
    QVK_LOAD_DEV(vk, CmdDispatch);
    QVK_LOAD_DEV(vk, CmdPipelineBarrier);
    QVK_LOAD_DEV(vk, CreateFence);
    QVK_LOAD_DEV(vk, DestroyFence);
    QVK_LOAD_DEV(vk, ResetFences);
    QVK_LOAD_DEV(vk, WaitForFences);
    QVK_LOAD_DEV(vk, CreateSemaphore);
    QVK_LOAD_DEV(vk, DestroySemaphore);
    QVK_LOAD_DEV(vk, GetSemaphoreCounterValue);
    QVK_LOAD_DEV(vk, WaitSemaphores);
    QVK_LOAD_DEV(vk, QueueSubmit);
    QVK_LOAD_DEV(vk, CreateQueryPool);
    QVK_LOAD_DEV(vk, DestroyQueryPool);
    QVK_LOAD_DEV(vk, CmdResetQueryPool);
    QVK_LOAD_DEV(vk, CmdWriteTimestamp);
    QVK_LOAD_DEV(vk, GetQueryPoolResults);
    QVK_LOAD_DEV(vk, CmdBindTileMemoryQCOM);
    QVK_LOAD_DEV(vk, QueueSetPerfHintQCOM);
    QVK_LOAD_DEV(vk, CreateDescriptorSetLayout);
    QVK_LOAD_DEV(vk, DestroyDescriptorSetLayout);
    QVK_LOAD_DEV(vk, CreateDescriptorPool);
    QVK_LOAD_DEV(vk, DestroyDescriptorPool);
    QVK_LOAD_DEV(vk, AllocateDescriptorSets);
    QVK_LOAD_DEV(vk, UpdateDescriptorSets);
    QVK_LOAD_DEV(vk, CmdBindDescriptorSets);

    if (!vk->DestroyDevice || !vk->GetDeviceQueue || !vk->CreateBuffer ||
        !vk->DestroyBuffer || !vk->GetBufferMemoryRequirements ||
        !vk->AllocateMemory || !vk->FreeMemory || !vk->BindBufferMemory ||
        !vk->MapMemory || !vk->UnmapMemory || !vk->GetBufferDeviceAddress ||
        !vk->GetMemoryFdPropertiesKHR || !vk->CreateShaderModule ||
        !vk->DestroyShaderModule || !vk->CreatePipelineLayout ||
        !vk->DestroyPipelineLayout || !vk->CreateComputePipelines ||
        !vk->DestroyPipeline || !vk->CreateCommandPool || !vk->DestroyCommandPool ||
        !vk->AllocateCommandBuffers || !vk->BeginCommandBuffer ||
        !vk->EndCommandBuffer || !vk->ResetCommandBuffer ||
        !vk->CmdBindPipeline || !vk->CmdPushConstants || !vk->CmdDispatch ||
        !vk->CmdPipelineBarrier || !vk->CreateFence || !vk->DestroyFence ||
        !vk->ResetFences || !vk->WaitForFences || !vk->QueueSubmit) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    vk->GetDeviceQueue(vk->dev, vk->qfam, 0u, &vk->queue);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vk->qfam;
    if (vk->CreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool        = vk->cmd_pool;
    cbai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = QVK_PB_MAX_SUBMIT_CMDS;
    if (vk->AllocateCommandBuffers(vk->dev, &cbai, vk->pb_cmds) != VK_SUCCESS) {
        qvk_destroy_impl(vk);
        return NULL;
    }
    vk->pb_n_cmds_alloc = QVK_PB_MAX_SUBMIT_CMDS;
    vk->cmd             = vk->pb_cmds[0];

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vk->CreateFence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    if (vk->has_timeline_sem && vk->CreateSemaphore &&
        vk->GetSemaphoreCounterValue && vk->WaitSemaphores) {
        VkSemaphoreTypeCreateInfo stci;
        memset(&stci, 0, sizeof(stci));
        stci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        stci.initialValue  = 0ULL;

        VkSemaphoreCreateInfo sci;
        memset(&sci, 0, sizeof(sci));
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &stci;
        if (vk->CreateSemaphore(vk->dev, &sci, NULL, &vk->tl_sem) != VK_SUCCESS) {
            vk->tl_sem           = VK_NULL_HANDLE;
            vk->has_timeline_sem = false;
        }
    } else {
        vk->has_timeline_sem = false;
    }

    /* Opt-in hardware GPU timestamp profiler (HARMONY_GPU_PROF=1, 0 overhead when unset!) */
    const char *prof_env = getenv("HARMONY_GPU_PROF");
    const bool ts_avail  = (vk->props.limits.timestampPeriod > 0.0f &&
                            qfs[vk->qfam].timestampValidBits > 0u &&
                            vk->CreateQueryPool && vk->CmdResetQueryPool &&
                            vk->CmdWriteTimestamp && vk->GetQueryPoolResults);
    if (ts_avail) {
        vk->timestamp_period_ns = (double)vk->props.limits.timestampPeriod;
    }
    if (prof_env && strcmp(prof_env, "1") == 0 && ts_avail) {
        VkQueryPoolCreateInfo qpci;
        memset(&qpci, 0, sizeof(qpci));
        qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = QVK_PROF_QUERY_SLOTS;
        if (vk->CreateQueryPool(vk->dev, &qpci, NULL, &vk->qpool) == VK_SUCCESS && vk->qpool != VK_NULL_HANDLE) {
            vk->prof_enabled = true;
        }
    }
    /* Engine v1.2.0 (#939/#1327): Pass B HW timestamp pool (2-slot total span always active when
     * ts_avail for #1327 adaptive frac; full 16-slot per-stage breakdown only when -v / GPU_PROF=1) */
    if (ts_avail) {
        VkQueryPoolCreateInfo pb_qpci;
        memset(&pb_qpci, 0, sizeof(pb_qpci));
        pb_qpci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        pb_qpci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
        pb_qpci.queryCount = QVK_PB_PROF_SLOTS;
        if (vk->CreateQueryPool(vk->dev, &pb_qpci, NULL, &vk->pb_qpool) != VK_SUCCESS) {
            vk->pb_qpool = VK_NULL_HANDLE;
        }
    }

    /* Shared descriptorless VkPipelineLayout (setLayoutCount = 0, 64 B push constants) */
    VkPushConstantRange pcr;
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset     = 0u;
    pcr.size       = sizeof(qvk_fitq_push_t);

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount         = 0u;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges    = &pcr;
    if (vk->CreatePipelineLayout(vk->dev, &plci, NULL, &vk->pipe_layout) != VK_SUCCESS) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    char pcache_path[512];
    pcache_path[0] = '\0';
    const bool pcache_disk_enabled = q4_vk_pipeline_cache_resolve_path(
        getenv("Q4_VK_PIPELINE_CACHE"), getenv("TMPDIR"),
        pcache_path, sizeof(pcache_path));
    bool pcache_loaded_from_disk = false;
    if (vk->CreatePipelineCache) {
        uint8_t *pc_data = NULL;
        size_t   pc_len  = 0u;
        if (pcache_disk_enabled &&
            q4_vk_pipeline_cache_load_file(pcache_path,
                                           vk->props.vendorID,
                                           vk->props.deviceID,
                                           vk->props.pipelineCacheUUID,
                                           &pc_data, &pc_len) == 0) {
            pcache_loaded_from_disk = true;
        }
        VkPipelineCacheCreateInfo pcci;
        memset(&pcci, 0, sizeof(pcci));
        pcci.sType           = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = pc_len;
        pcci.pInitialData    = pc_data;
        if (vk->CreatePipelineCache(vk->dev, &pcci, NULL, &vk->pipe_cache) != VK_SUCCESS) {
            pcache_loaded_from_disk = false;
            if (pc_data) {
                memset(&pcci, 0, sizeof(pcci));
                pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
                (void)vk->CreatePipelineCache(vk->dev, &pcci, NULL, &vk->pipe_cache);
            }
        }
        free(pc_data);
    }

    /* Compile all 36 compute pipelines from embedded SPIR-V 1.6 modules */
    const uint32_t *qx_spv  = vk->use_sg_rotate ? spv_vk_fitq_quant_x_rot       : spv_vk_fitq_quant_x_xor;
    const size_t    qx_sz   = vk->use_sg_rotate ? sizeof(spv_vk_fitq_quant_x_rot) : sizeof(spv_vk_fitq_quant_x_xor);
    const uint32_t *sw_spv  = vk->use_sg_rotate ? spv_vk_fitq_swiglu_quant_rot       : spv_vk_fitq_swiglu_quant_xor;
    const size_t    sw_sz   = vk->use_sg_rotate ? sizeof(spv_vk_fitq_swiglu_quant_rot) : sizeof(spv_vk_fitq_swiglu_quant_xor);
    const uint32_t *ep_spv  = vk->use_sg_rotate ? spv_vk_fitq_down_epilogue_rot       : spv_vk_fitq_down_epilogue_xor;
    const size_t    ep_sz   = vk->use_sg_rotate ? sizeof(spv_vk_fitq_down_epilogue_rot) : sizeof(spv_vk_fitq_down_epilogue_xor);

    if (qvk_build_module_pipelines(vk, qx_spv, qx_sz, false, &vk->p_quant_x) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_gu_t2,   sizeof(spv_vk_fitq_gu_t2),   true, vk->p_gu[0]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_gu_t2p5, sizeof(spv_vk_fitq_gu_t2p5), true, vk->p_gu[1]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_gu_t3,   sizeof(spv_vk_fitq_gu_t3),   true, vk->p_gu[2]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_gu_t4,   sizeof(spv_vk_fitq_gu_t4),   true, vk->p_gu[3]) != 0 ||
        qvk_build_module_pipelines(vk, sw_spv, sw_sz, false, &vk->p_swiglu_quant) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_down_t2,   sizeof(spv_vk_fitq_down_t2),   true, vk->p_down[0]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_down_t2p5, sizeof(spv_vk_fitq_down_t2p5), true, vk->p_down[1]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_down_t3,   sizeof(spv_vk_fitq_down_t3),   true, vk->p_down[2]) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_down_t4,   sizeof(spv_vk_fitq_down_t4),   true, vk->p_down[3]) != 0 ||
        qvk_build_module_pipelines(vk, ep_spv, ep_sz, false, &vk->p_down_epi) != 0 ||
        qvk_build_module_pipelines(vk, spv_vk_fitq_reduce_y, sizeof(spv_vk_fitq_reduce_y), false, &vk->p_reduce_y) != 0) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan pipeline creation failed\n");
        qvk_destroy_impl(vk);
        return NULL;
    }

    /* Allocate Domain 2 (persistent mapped type[6] I/O) & Domain 3 (HPM up to 13.75 MiB or DEV_LOCAL) */
    if (qvk_alloc_io_arena(vk) != 0 || qvk_alloc_scratch_slab(vk, want_coop) != 0) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan Domain 2/3 allocation failed\n");
        qvk_destroy_impl(vk);
        return NULL;
    }

    /* #1718 EG-B11: Build 4 lightweight QSA Tile FlashAttention pipelines (31.6 KiB SPIR-V, cached) */
    {
        VkPushConstantRange qpcr;
        qpcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        qpcr.offset     = 0u;
        qpcr.size       = sizeof(qvk_qsa_push_t);

        VkPipelineLayoutCreateInfo qplci;
        memset(&qplci, 0, sizeof(qplci));
        qplci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        qplci.setLayoutCount         = 0u;
        qplci.pushConstantRangeCount = 1u;
        qplci.pPushConstantRanges    = &qpcr;
        if (vk->CreatePipelineLayout(vk->dev, &qplci, NULL, &vk->qsa_pipe_layout) == VK_SUCCESS) {
            if (qvk_build_module_pipelines_layout(vk, vk->qsa_pipe_layout,
                                                  spv_vk_qsa_tile_unpack_kv, sizeof(spv_vk_qsa_tile_unpack_kv),
                                                  false, &vk->qsa_p_unpack_kv) == 0 &&
                qvk_build_module_pipelines_layout(vk, vk->qsa_pipe_layout,
                                                  spv_vk_qsa_tile_prefill, sizeof(spv_vk_qsa_tile_prefill),
                                                  false, &vk->qsa_p_prefill) == 0 &&
                qvk_build_module_pipelines_layout(vk, vk->qsa_pipe_layout,
                                                  spv_vk_qsa_tile_splitkv, sizeof(spv_vk_qsa_tile_splitkv),
                                                  false, &vk->qsa_p_splitkv) == 0 &&
                qvk_build_module_pipelines_layout(vk, vk->qsa_pipe_layout,
                                                  spv_vk_qsa_tile_reduce, sizeof(spv_vk_qsa_tile_reduce),
                                                  false, &vk->qsa_p_reduce) == 0) {
                vk->has_qsa_tile = true;
            }
        }
    }

    /* Engine v2.0 (#916/#939/#1247): Pass B v2 CoopMat FP16 + SINT8 pipelines (reuses vk->scratch_buf).
     * Graceful non-fatal fallback: if SINT8 fails -> v2-FP16; if CoopMat fails -> Wave-11A DP4A. */
    if (want_coop &&
        vk->CreateDescriptorSetLayout && vk->DestroyDescriptorSetLayout &&
        vk->CreateDescriptorPool && vk->DestroyDescriptorPool &&
        vk->AllocateDescriptorSets && vk->UpdateDescriptorSets && vk->CmdBindDescriptorSets &&
        q4_tier2_gpu_vk_plan_pb_hpm_layout(QVK_PB_CAP_STRIPS, QVK_PB_CAP_XSLOTS, QVK_PB_CAP_HALF_PAIRS,
                                           &vk->pb_hpm_layout) == 0 &&
        vk->scratch_bytes >= vk->hpm_layout.total_bytes) {
        VkDescriptorSetLayoutBinding dslb[2];
        memset(dslb, 0, sizeof(dslb));
        dslb[0].binding         = 0u;
        dslb[0].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dslb[0].descriptorCount = 1u;
        dslb[0].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
        dslb[1].binding         = 1u;
        dslb[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dslb[1].descriptorCount = 1u;
        dslb[1].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutCreateInfo dslci;
        memset(&dslci, 0, sizeof(dslci));
        dslci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = 2u;
        dslci.pBindings    = dslb;

        VkPushConstantRange pb_pcr;
        pb_pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pb_pcr.offset     = 0u;
        pb_pcr.size       = sizeof(qvk_pb_push_t);

        VkDescriptorPoolSize dps;
        dps.type            = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        dps.descriptorCount = 2u;
        VkDescriptorPoolCreateInfo dpci;
        memset(&dpci, 0, sizeof(dpci));
        dpci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets       = 1u;
        dpci.poolSizeCount = 1u;
        dpci.pPoolSizes    = &dps;

        bool pb_ok = (vk->CreateDescriptorSetLayout(vk->dev, &dslci, NULL, &vk->pb_desc_layout) == VK_SUCCESS);
        if (pb_ok) {
            VkPipelineLayoutCreateInfo pb_plci;
            memset(&pb_plci, 0, sizeof(pb_plci));
            pb_plci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pb_plci.setLayoutCount         = 1u;
            pb_plci.pSetLayouts            = &vk->pb_desc_layout;
            pb_plci.pushConstantRangeCount = 1u;
            pb_plci.pPushConstantRanges    = &pb_pcr;
            pb_ok = (vk->CreatePipelineLayout(vk->dev, &pb_plci, NULL, &vk->pb_pipe_layout) == VK_SUCCESS);
        }
        if (pb_ok) {
            pb_ok = (vk->CreateDescriptorPool(vk->dev, &dpci, NULL, &vk->pb_desc_pool) == VK_SUCCESS);
        }
        if (pb_ok) {
            VkDescriptorSetAllocateInfo dsai;
            memset(&dsai, 0, sizeof(dsai));
            dsai.sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsai.descriptorPool     = vk->pb_desc_pool;
            dsai.descriptorSetCount = 1u;
            dsai.pSetLayouts        = &vk->pb_desc_layout;
            pb_ok = (vk->AllocateDescriptorSets(vk->dev, &dsai, &vk->pb_desc_set) == VK_SUCCESS);
        }
        bool fp16_ok = false;
        bool i8_ok   = false;
        if (pb_ok) {
            VkDescriptorBufferInfo dbi;
            dbi.buffer = vk->scratch_buf;
            dbi.offset = 0u;
            dbi.range  = VK_WHOLE_SIZE;

            VkWriteDescriptorSet wds[2];
            memset(wds, 0, sizeof(wds));
            for (uint32_t bi = 0u; bi < 2u; bi++) {
                wds[bi].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                wds[bi].dstSet          = vk->pb_desc_set;
                wds[bi].dstBinding      = bi;
                wds[bi].descriptorCount = 1u;
                wds[bi].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                wds[bi].pBufferInfo     = &dbi;
            }
            vk->UpdateDescriptorSets(vk->dev, 2u, wds, 0u, NULL);

            pb_ok = (qvk_build_module_pipelines_layout(vk, vk->pipe_layout, spv_vk_pb_zero_f32,
                                                       sizeof(spv_vk_pb_zero_f32), false, &vk->pb_p_zero_y) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pipe_layout, spv_vk_pb_reduce_y_active,
                                                       sizeof(spv_vk_pb_reduce_y_active), false, &vk->pb_p_reduce_y_act) == 0);
            if (pb_ok && vk->pb_audit_mode > 0) {
                (void)qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_audit_copy_u32,
                                                        sizeof(spv_vk_pb_audit_copy_u32), false, &vk->pb_p_audit_copy);
            }
        }
        if (pb_ok && coop_fp16_ok) {
            const uint32_t *pb_px_spv = vk->use_sg_rotate ? spv_vk_pb_prep_x_f16_rot       : spv_vk_pb_prep_x_f16_xor;
            const size_t    pb_px_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_prep_x_f16_rot) : sizeof(spv_vk_pb_prep_x_f16_xor);
            const uint32_t *pb_sw_spv = vk->use_sg_rotate ? spv_vk_pb_swiglu_f16_rot       : spv_vk_pb_swiglu_f16_xor;
            const size_t    pb_sw_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_swiglu_f16_rot) : sizeof(spv_vk_pb_swiglu_f16_xor);
            const uint32_t *pb_ep_spv = vk->use_sg_rotate ? spv_vk_pb_down_epi_f16_rot       : spv_vk_pb_down_epi_f16_xor;
            const size_t    pb_ep_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_down_epi_f16_rot) : sizeof(spv_vk_pb_down_epi_f16_xor);

            fp16_ok = (qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_px_spv, pb_px_sz, false, &vk->pb_p_prep_x) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t2,   sizeof(spv_vk_pb_coop_m16_t2),   false, &vk->pb_p_coop[0][0]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t2p5, sizeof(spv_vk_pb_coop_m16_t2p5), false, &vk->pb_p_coop[0][1]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t3,   sizeof(spv_vk_pb_coop_m16_t3),   false, &vk->pb_p_coop[0][2]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t4,   sizeof(spv_vk_pb_coop_m16_t4),   false, &vk->pb_p_coop[0][3]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t2,   sizeof(spv_vk_pb_coop_m32_t2),   false, &vk->pb_p_coop[1][0]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t2p5, sizeof(spv_vk_pb_coop_m32_t2p5), false, &vk->pb_p_coop[1][1]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t3,   sizeof(spv_vk_pb_coop_m32_t3),   false, &vk->pb_p_coop[1][2]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t4,   sizeof(spv_vk_pb_coop_m32_t4),   false, &vk->pb_p_coop[1][3]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m48_t2,   sizeof(spv_vk_pb_coop_m48_t2),   false, &vk->pb_p_coop[2][0]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m48_t2p5, sizeof(spv_vk_pb_coop_m48_t2p5), false, &vk->pb_p_coop[2][1]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m48_t3,   sizeof(spv_vk_pb_coop_m48_t3),   false, &vk->pb_p_coop[2][2]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m48_t4,   sizeof(spv_vk_pb_coop_m48_t4),   false, &vk->pb_p_coop[2][3]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t2,   sizeof(spv_vk_pb_coop_m64_t2),   false, &vk->pb_p_coop[3][0]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t2p5, sizeof(spv_vk_pb_coop_m64_t2p5), false, &vk->pb_p_coop[3][1]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t3,   sizeof(spv_vk_pb_coop_m64_t3),   false, &vk->pb_p_coop[3][2]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t4,   sizeof(spv_vk_pb_coop_m64_t4),   false, &vk->pb_p_coop[3][3]) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_sw_spv, pb_sw_sz, false, &vk->pb_p_swiglu) == 0 &&
                       qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_ep_spv, pb_ep_sz, false, &vk->pb_p_down_epi) == 0);
        }
        if (pb_ok && want_coop_i8) {
            const uint32_t *i8_px_spv = vk->use_sg_rotate ? spv_vk_pb_prep_x_i8_rot       : spv_vk_pb_prep_x_i8_xor;
            const size_t    i8_px_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_prep_x_i8_rot) : sizeof(spv_vk_pb_prep_x_i8_xor);
            const uint32_t *i8_sw_spv = vk->use_sg_rotate ? spv_vk_pb_swiglu_i8_rot       : spv_vk_pb_swiglu_i8_xor;
            const size_t    i8_sw_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_swiglu_i8_rot) : sizeof(spv_vk_pb_swiglu_i8_xor);
            const uint32_t *i8_ep_spv = vk->use_sg_rotate ? spv_vk_pb_down_epi_i8_rot       : spv_vk_pb_down_epi_i8_xor;
            const size_t    i8_ep_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_down_epi_i8_rot) : sizeof(spv_vk_pb_down_epi_i8_xor);

            i8_ok = (qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, i8_px_spv, i8_px_sz, false, &vk->pb_p_prep_x_i8) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m16_t2,   sizeof(spv_vk_pb_coop_i8_m16_t2),   false, &vk->pb_p_coop_i8[0][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m16_t2p5, sizeof(spv_vk_pb_coop_i8_m16_t2p5), false, &vk->pb_p_coop_i8[0][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m16_t3,   sizeof(spv_vk_pb_coop_i8_m16_t3),   false, &vk->pb_p_coop_i8[0][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m16_t4,   sizeof(spv_vk_pb_coop_i8_m16_t4),   false, &vk->pb_p_coop_i8[0][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m32_t2,   sizeof(spv_vk_pb_coop_i8_m32_t2),   false, &vk->pb_p_coop_i8[1][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m32_t2p5, sizeof(spv_vk_pb_coop_i8_m32_t2p5), false, &vk->pb_p_coop_i8[1][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m32_t3,   sizeof(spv_vk_pb_coop_i8_m32_t3),   false, &vk->pb_p_coop_i8[1][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m32_t4,   sizeof(spv_vk_pb_coop_i8_m32_t4),   false, &vk->pb_p_coop_i8[1][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m48_t2,   sizeof(spv_vk_pb_coop_i8_m48_t2),   false, &vk->pb_p_coop_i8[2][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m48_t2p5, sizeof(spv_vk_pb_coop_i8_m48_t2p5), false, &vk->pb_p_coop_i8[2][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m48_t3,   sizeof(spv_vk_pb_coop_i8_m48_t3),   false, &vk->pb_p_coop_i8[2][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m48_t4,   sizeof(spv_vk_pb_coop_i8_m48_t4),   false, &vk->pb_p_coop_i8[2][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m64_t2,   sizeof(spv_vk_pb_coop_i8_m64_t2),   false, &vk->pb_p_coop_i8[3][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m64_t2p5, sizeof(spv_vk_pb_coop_i8_m64_t2p5), false, &vk->pb_p_coop_i8[3][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m64_t3,   sizeof(spv_vk_pb_coop_i8_m64_t3),   false, &vk->pb_p_coop_i8[3][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_i8_m64_t4,   sizeof(spv_vk_pb_coop_i8_m64_t4),   false, &vk->pb_p_coop_i8[3][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, i8_sw_spv, i8_sw_sz, false, &vk->pb_p_swiglu_i8) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, i8_ep_spv, i8_ep_sz, false, &vk->pb_p_down_epi_i8) == 0);
            if (!i8_ok) {
                qvk_destroy_pass_b_i8_pipelines(vk);
                if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: CoopMat SINT8 Pass B pipelines unavailable (v2-FP16 active)\n");
            }
        }
        const bool fp16_plan_ok = fp16_ok &&
            (q4_tier2_gpu_vk_plan_pb_v2_slab(vk->scratch_bytes, false, &vk->pb_v2_plan_fp16) == 0);
        bool i8_plan_ok   = i8_ok &&
            (q4_tier2_gpu_vk_plan_pb_v2_slab(vk->scratch_bytes, true,  &vk->pb_v2_plan_i8) == 0);
        bool chosen_i8    = pb_ok && i8_plan_ok && allow_pb_int8;
        if (chosen_i8 && vk->props.vendorID == 0x5143u) {
            /* #1316: <0.5 ms live silicon M16 t2 SINT8 CoopMat self-test against exact C11 ref.
             * Fails closed to Khronos spec-exact v2-FP16 if a future Adreno 845/850+ driver
             * changes Guardrail G7's uint32[] CoopMat stride convention! */
            double  st_cos  = 0.0;
            int32_t st_diff = 0;
            if (qvk_run_pb_v2_int8_selftest(vk, &st_cos, &st_diff)) {
                if (verbose) {
                    fprintf(stderr,
                            "[q4-npu] vk_pb_v2_int8_selftest: PASS (cos=%.6f, max_diff=%d)\n",
                            st_cos, st_diff);
                }
            } else {
                fprintf(stderr,
                        "[q4-npu] vk_pb_v2_int8_selftest: FAIL (cos=%.6f, max_diff=%d) — "
                        "failing closed to spec-exact %s!\n",
                        st_cos, st_diff, fp16_plan_ok ? "v2-FP16" : "DP4A");
                qvk_destroy_pass_b_i8_pipelines(vk);
                i8_plan_ok = false;
                chosen_i8  = false;
            }
        }
        bool eff_use_i8 = false, eff_use_coop = false;
        q4_tier2_gpu_vk_i8_selftest_resolve(chosen_i8, i8_plan_ok, fp16_plan_ok,
                                            &eff_use_i8, &eff_use_coop);
        if (pb_ok && eff_use_coop) {
            vk->has_coop_pass_b      = true;
            vk->has_coop_pass_b_fp16 = fp16_plan_ok;
            vk->has_coop_pass_b_i8   = i8_plan_ok;
            vk->pb_use_int8          = eff_use_i8;
            vk->pb_v2_plan           = eff_use_i8 ? vk->pb_v2_plan_i8 : vk->pb_v2_plan_fp16;
        } else {
            qvk_destroy_pass_b_pipelines(vk);
            if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: CoopMat Pass B pipelines unavailable (DP4A active)\n");
        }
    }

    /* #1693 (Strata#8193): Atomically persist compiled VkPipelineCache to disk (non-fatal if unwritable) */
    if (pcache_disk_enabled && vk->pipe_cache != VK_NULL_HANDLE && vk->GetPipelineCacheData) {
        size_t pc_out_sz = 0u;
        if (vk->GetPipelineCacheData(vk->dev, vk->pipe_cache, &pc_out_sz, NULL) == VK_SUCCESS &&
            pc_out_sz >= (size_t)Q4_VK_PIPELINE_CACHE_HDR_MIN &&
            pc_out_sz <= (size_t)(64u * 1024u * 1024u)) {
            uint8_t *pc_out = (uint8_t *)malloc(pc_out_sz);
            if (pc_out) {
                if (vk->GetPipelineCacheData(vk->dev, vk->pipe_cache, &pc_out_sz, pc_out) == VK_SUCCESS &&
                    q4_vk_pipeline_cache_hdr_valid(pc_out, pc_out_sz,
                                                   vk->props.vendorID,
                                                   vk->props.deviceID,
                                                   vk->props.pipelineCacheUUID)) {
                    int save_rc = q4_vk_pipeline_cache_save_file_atomic(pcache_path, pc_out, pc_out_sz);
                    if (verbose) {
                        fprintf(stderr,
                                "[q4-npu] tier2_gpu: VkPipelineCache %s (%zu B, loaded=%s, saved=%s)\n",
                                pcache_path, pc_out_sz,
                                pcache_loaded_from_disk ? "hit" : "miss",
                                (save_rc == 0) ? "ok" : "skip");
                    }
                }
                free(pc_out);
            }
        }
    }

    /* Pre-allocate host prep scratch (0 heap allocations in hot path!) */
    vk->h_exp_cache = (qvk_fitq_exp_cache_entry_t *)calloc(QVK_FITQ_EXP_CACHE_SZ, sizeof(qvk_fitq_exp_cache_entry_t));
    vk->h_xht       = (int32_t *)malloc((size_t)QVK_FITQ_XHT_SIZE * sizeof(int32_t));
    vk->h_xkeys     = (qvk_xslot_key_t *)malloc((size_t)QVK_FITQ_CAP_XSLOTS * sizeof(qvk_xslot_key_t));
    vk->h_gu_raw    = (qvk_fitq_gu_task_t *)malloc((size_t)2u * QVK_FITQ_CAP_STRIPS * sizeof(qvk_fitq_gu_task_t));
    vk->h_gu_bkt    = (uint8_t *)malloc((size_t)2u * QVK_FITQ_CAP_STRIPS);
    vk->h_pmeta     = (qvk_fitq_pair_meta_t *)malloc((size_t)QVK_FITQ_CAP_PAIRS * sizeof(qvk_fitq_pair_meta_t));
    vk->h_dn_raw    = (qvk_fitq_down_task_t *)malloc((size_t)QVK_FITQ_CAP_STRIPS * sizeof(qvk_fitq_down_task_t));
    vk->h_dn_bkt    = (uint8_t *)malloc((size_t)QVK_FITQ_CAP_STRIPS);
    vk->h_pair_tok  = (uint16_t *)malloc((size_t)QVK_FITQ_CAP_PAIRS * sizeof(uint16_t));
    if (!vk->h_exp_cache || !vk->h_xht || !vk->h_xkeys ||
        !vk->h_gu_raw || !vk->h_gu_bkt || !vk->h_pmeta ||
        !vk->h_dn_raw || !vk->h_dn_bkt || !vk->h_pair_tok) {
        qvk_destroy_impl(vk);
        return NULL;
    }

    if (verbose) {
        char hpm_str[32];
        if (vk->hpm_active) {
            snprintf(hpm_str, sizeof(hpm_str), "%.2fMiB",
                     (double)vk->scratch_bytes / (1024.0 * 1024.0));
        } else {
            snprintf(hpm_str, sizeof(hpm_str), "off");
        }
        const char *pb_str = !vk->has_coop_pass_b ? "no"
                           : (vk->pb_use_int8 ? "v2-int8" : "v2-fp16");
        fprintf(stderr,
                "[q4-npu] tier2_gpu: initialized backend=vulkan-1.4 device='%s' "
                "(api=%u.%u.%u, qfam=%u%s, hpm=%s, sg=64, fwht=%s, bda=yes, "
                "perf=%s, perf_q=0x%x, tl_sem=%s, strip=%u, prof=%s, io_coh=yes, coop_pb=%s)\n",
                vk->props.deviceName[0] ? vk->props.deviceName : "unknown-vk-gpu",
                VK_API_VERSION_MAJOR(vk->props.apiVersion),
                VK_API_VERSION_MINOR(vk->props.apiVersion),
                VK_API_VERSION_PATCH(vk->props.apiVersion),
                vk->qfam, vk->qfam_async_compute ? "(async)" : "",
                hpm_str,
                vk->use_sg_rotate ? "rot" : "xor",
                (vk->has_perf_hint && vk->perf_hint_allowed) ? "max" : "def",
                (unsigned)vk->perf_supported_queues,
                vk->has_timeline_sem ? "yes" : "fence",
                vk->max_strip,
                vk->prof_enabled ? "on" : "off",
                pb_str);
    }

    if (out_ops) *out_ops = &k_qvk_ops;
    return vk;
}

static int qvk_qsa_alloc_dev_local_slab(q4_tier2_gpu_vk_t *vk,
                                        uint32_t slab_bytes,
                                        VkBuffer *out_buf,
                                        VkDeviceMemory *out_mem,
                                        uint64_t *out_bda) {
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    *out_bda = 0ULL;
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = (VkDeviceSize)slab_bytes;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk->CreateBuffer(vk->dev, &bci, NULL, out_buf) != VK_SUCCESS) return -1;

    VkMemoryRequirements req;
    vk->GetBufferMemoryRequirements(vk->dev, *out_buf, &req);
    int mti = -1;
    for (uint32_t i = 0u; i < vk->mem_props.memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i))) continue;
        uint32_t h = vk->mem_props.memoryTypes[i].heapIndex;
        if (vk->mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM) continue;
        if (vk->mem_props.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
            mti = (int)i;
            break;
        }
    }
    if (mti < 0) {
        mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
    }
    if (mti < 0) mti = qvk_find_mem_type(&vk->mem_props, req.memoryTypeBits, 0u, 0u, true);
    if (mti < 0) { vk->DestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE; return -2; }

    VkMemoryAllocateFlagsInfo afi;
    memset(&afi, 0, sizeof(afi));
    afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &afi;
    mai.allocationSize  = (req.size > (VkDeviceSize)slab_bytes) ? req.size : (VkDeviceSize)slab_bytes;
    mai.memoryTypeIndex = (uint32_t)mti;
    if (vk->AllocateMemory(vk->dev, &mai, NULL, out_mem) != VK_SUCCESS) {
        vk->DestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE;
        return -3;
    }
    if (vk->BindBufferMemory(vk->dev, *out_buf, *out_mem, 0u) != VK_SUCCESS) {
        vk->FreeMemory(vk->dev, *out_mem, NULL); *out_mem = VK_NULL_HANDLE;
        vk->DestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE;
        return -4;
    }
    VkBufferDeviceAddressInfo bdai;
    memset(&bdai, 0, sizeof(bdai));
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = *out_buf;
    *out_bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    if (*out_bda == 0ULL) {
        vk->FreeMemory(vk->dev, *out_mem, NULL); *out_mem = VK_NULL_HANDLE;
        vk->DestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE;
        return -5;
    }
    return 0;
}

#else /* !Q4_HAVE_VULKAN_HEADERS (e.g. Linux host builds without libvulkan-dev) */

void *q4_tier2_gpu_vk_create_impl(uint32_t inter_dim, bool verbose,
                                  const q4_tier2_gpu_ops_t **out_ops) {
    (void)inter_dim;
    (void)verbose;
    if (out_ops) *out_ops = NULL;
    return NULL;
}

#endif /* Q4_HAVE_VULKAN_HEADERS */

/* ============================================================================
 * #1718 EG-B11: Standalone Live Silicon Microbenchmark & Accuracy Self-Test
 * (--bench-vk-qsa-tile): M=1 decode & M=64,512,2048 prefill x N_kv=512,2048,8192
 * Compares VK_QCOM_tile_memory_heap vs DEVICE_LOCAL Vulkan vs CPU FP32 reference!
 * ========================================================================== */
static void qvk_qsa_bench_compare_rows(const float *gpu_o,
                                       const float *q_f32,
                                       const void *k_raw,
                                       const void *v_raw,
                                       const uint16_t *scales_f16,
                                       const float *v_center,
                                       uint32_t m_tokens,
                                       uint32_t n_kv,
                                       uint32_t pos_start,
                                       uint32_t kv_fmt,
                                       double *out_cos,
                                       float *out_max_abs,
                                       double *out_cpu_ms) {
    const size_t row_elems = (size_t)Q4_QSA_HEADS_Q * (size_t)Q4_QSA_HEAD_DIM;
    uint32_t check_rows[64];
    uint32_t n_check = 0u;
    if (m_tokens <= 64u) {
        for (uint32_t m = 0u; m < m_tokens; m++) check_rows[n_check++] = m;
    } else {
        /* 16 deterministic stratified boundary-inclusive rows (start, quartiles, tail) */
        for (uint32_t k = 0u; k < 16u; k++) {
            uint32_t idx = (k == 15u) ? (m_tokens - 1u) : (uint32_t)(((uint64_t)k * (uint64_t)(m_tokens - 1u)) / 15ULL);
            if (n_check == 0u || check_rows[n_check - 1u] != idx) {
                check_rows[n_check++] = idx;
            }
        }
    }
    float *ref_row = (float *)malloc(row_elems * sizeof(float));
    if (!ref_row) {
        if (out_cos) *out_cos = 0.0;
        if (out_max_abs) *out_max_abs = 1e9f;
        if (out_cpu_ms) *out_cpu_ms = 0.0;
        return;
    }
    double dot = 0.0, ng = 0.0, nr = 0.0;
    float max_abs = 0.0f;
    const uint64_t tc0 = q4_now_ns();
    for (uint32_t ci = 0u; ci < n_check; ci++) {
        const uint32_t m = check_rows[ci];
        qvk_qsa_attn_cpu_ref_row(q_f32 + (size_t)m * row_elems,
                                 k_raw, v_raw, scales_f16, v_center,
                                 n_kv, pos_start + m, kv_fmt, true,
                                 Q4_VK_QSA_ATTN_SCALE, ref_row);
        if (gpu_o) {
            const float *gr = gpu_o + (size_t)m * row_elems;
            for (size_t e = 0u; e < row_elems; e++) {
                const double gv = (double)gr[e];
                const double rv = (double)ref_row[e];
                dot += gv * rv;
                ng  += gv * gv;
                nr  += rv * rv;
                const float ad = fabsf(gr[e] - ref_row[e]);
                if (ad > max_abs) max_abs = ad;
            }
        }
    }
    const uint64_t tc1 = q4_now_ns();
    free(ref_row);
    const double raw_cpu_ms = (double)(tc1 - tc0) * 1e-6;
    if (out_cpu_ms) {
        *out_cpu_ms = (n_check > 0u) ? (raw_cpu_ms * ((double)m_tokens / (double)n_check)) : raw_cpu_ms;
    }
    if (gpu_o) {
        const double denom = sqrt(ng * nr);
        if (out_cos)     *out_cos     = (denom > 1e-18) ? (dot / denom) : 0.0;
        if (out_max_abs) *out_max_abs = max_abs;
    } else {
        if (out_cos)     *out_cos     = 1.0;
        if (out_max_abs) *out_max_abs = 0.0f;
    }
}

int q4_tier2_gpu_vk_bench_qsa_tile(bool verbose,
                                   const char *json_out_path,
                                   uint32_t kv_fmt_mask,
                                   uint32_t iters,
                                   q4_vk_qsa_bench_row_t *out_rows,
                                   uint32_t max_rows,
                                   uint32_t *out_n_rows) {
    if (out_n_rows) *out_n_rows = 0u;
    const uint32_t n_iters = (iters > 0u) ? iters : 5u;
    const uint32_t fmt_mask = (kv_fmt_mask != 0u) ? kv_fmt_mask : ((1u << Q4_KV_FMT_K8V4_G64) | (1u << Q4_KV_FMT_FP16));

    static const struct { uint32_t m; uint32_t n_kv; } kCases[11] = {
        {    1u,  512u }, {    1u, 2048u }, {    1u, 8192u },
        {   64u,  512u }, {   64u, 2048u }, {   64u, 8192u },
        {  512u,  512u }, {  512u, 2048u }, {  512u, 8192u },
        { 2048u, 2048u }, { 2048u, 8192u },
    };
    const uint32_t fmts[2] = { Q4_KV_FMT_K8V4_G64, Q4_KV_FMT_FP16 };

    const uint32_t max_m   = 2048u;
    const uint32_t max_nkv = 8192u;
    const size_t q_max_elems  = (size_t)max_m * Q4_QSA_HEADS_Q * Q4_QSA_HEAD_DIM;
    const size_t kv_max_elems = (size_t)max_nkv * Q4_QSA_HEADS_KV * Q4_QSA_HEAD_DIM;

    float *q_buf  = (float *)malloc(q_max_elems * sizeof(float));
    float *k_f32  = (float *)malloc(kv_max_elems * sizeof(float));
    float *v_f32  = (float *)malloc(kv_max_elems * sizeof(float));
    float *vc_buf = (float *)malloc(512u * sizeof(float));
    if (!q_buf || !k_f32 || !v_f32 || !vc_buf) {
        free(q_buf); free(k_f32); free(v_f32); free(vc_buf);
        return -1;
    }

    uint32_t rng = 0x51A7E840u;
    for (size_t i = 0u; i < q_max_elems; i++) {
        q_buf[i] = ((float)(int32_t)(qvk_selftest_next_u32(&rng) & 0xFFFFu) - 32768.0f) * (1.25f / 32768.0f);
    }
    for (size_t i = 0u; i < kv_max_elems; i++) {
        k_f32[i] = ((float)(int32_t)(qvk_selftest_next_u32(&rng) & 0xFFFFu) - 32768.0f) * (1.10f / 32768.0f);
        v_f32[i] = ((float)(int32_t)(qvk_selftest_next_u32(&rng) & 0xFFFFu) - 32768.0f) * (0.95f / 32768.0f);
    }
    for (uint32_t i = 0u; i < 512u; i++) {
        vc_buf[i] = ((float)(int32_t)(qvk_selftest_next_u32(&rng) & 0xFFFFu) - 32768.0f) * (0.15f / 32768.0f);
    }

    uint16_t *k_f16 = NULL, *v_f16 = NULL, *s_f16 = NULL;
    int8_t   *k_i8  = NULL;
    uint8_t  *v_i4  = NULL;
    if ((fmt_mask & (1u << Q4_KV_FMT_FP16)) != 0u) {
        k_f16 = (uint16_t *)malloc(kv_max_elems * sizeof(uint16_t));
        v_f16 = (uint16_t *)malloc(kv_max_elems * sizeof(uint16_t));
        if (!k_f16 || !v_f16 || q4_qsa_kv_pack_fp16(k_f32, v_f32, max_nkv, k_f16, v_f16) != 0) {
            free(q_buf); free(k_f32); free(v_f32); free(vc_buf); free(k_f16); free(v_f16);
            return -2;
        }
    }
    if ((fmt_mask & (1u << Q4_KV_FMT_K8V4_G64)) != 0u) {
        k_i8  = (int8_t   *)malloc((size_t)max_nkv * 512u);
        v_i4  = (uint8_t  *)malloc((size_t)max_nkv * 256u);
        s_f16 = (uint16_t *)malloc((size_t)max_nkv * 16u * sizeof(uint16_t));
        if (!k_i8 || !v_i4 || !s_f16 ||
            q4_qsa_kv_pack_k8v4_g64(k_f32, v_f32, vc_buf, max_nkv, k_i8, v_i4, s_f16) != 0) {
            free(q_buf); free(k_f32); free(v_f32); free(vc_buf);
            free(k_f16); free(v_f16); free(k_i8); free(v_i4); free(s_f16);
            return -3;
        }
    }
    free(k_f32);
    free(v_f32);

    q4_vk_qsa_bench_row_t local_rows[24];
    uint32_t n_rows = 0u;
    bool all_pass = true;

#if defined(Q4_HAVE_VULKAN_HEADERS)
    const q4_tier2_gpu_ops_t *vk_ops = NULL;
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)q4_tier2_gpu_vk_create_impl(512u, verbose, &vk_ops);
    VkBuffer       dev_slab_buf = VK_NULL_HANDLE;
    VkDeviceMemory dev_slab_mem = VK_NULL_HANDLE;
    uint64_t       dev_slab_bda = 0ULL;
    bool           have_dev_slab = false;
    float         *o_tile = NULL;
    float         *o_dev  = NULL;

    if (vk && vk->has_qsa_tile) {
        if (qvk_qsa_alloc_dev_local_slab(vk, vk->scratch_bytes, &dev_slab_buf, &dev_slab_mem, &dev_slab_bda) == 0) {
            have_dev_slab = true;
        }
        o_tile = (float *)malloc(q_max_elems * sizeof(float));
        o_dev  = (float *)malloc(q_max_elems * sizeof(float));
        if (!o_tile || !o_dev) {
            free(o_tile); free(o_dev);
            o_tile = NULL; o_dev = NULL;
        }
    }
    const bool vk_ok = (vk != NULL && vk->has_qsa_tile && o_tile != NULL && o_dev != NULL);
    const char *dev_name = (vk && vk->props.deviceName[0]) ? vk->props.deviceName : "cpu-only-no-vulkan";
    const int tile_active = (vk && vk->hpm_active) ? 1 : 0;
#else
    (void)verbose;
    const bool vk_ok = false;
    const char *dev_name = "cpu-only-no-vulkan-headers";
    const int tile_active = 0;
#endif

    printf("\n=== EG-B11 Vulkan VK_QCOM_tile_memory_heap QSA FlashAttention Bench ===\n");
    printf("  device=%s | vk_available=%d | tile_heap_active=%d | GQA=16:2 (8:1) D=256 | iters=%u\n",
           dev_name, vk_ok ? 1 : 0, tile_active, n_iters);
    printf("  %-6s %5s %5s | %4s | %8s %7s %9s %8s | %8s %7s %9s %8s | %6s | %s\n",
           "KV_FMT", "M", "N_kv", "TILE",
           "tile_ms", "t_GB/s", "tile_cos", "t_maxabs",
           "dev_ms",  "d_GB/s", "dev_cos",  "d_maxabs",
           "t_vs_d", "PASS");

    for (uint32_t fi = 0u; fi < 2u; fi++) {
        const uint32_t kv_fmt = fmts[fi];
        if ((fmt_mask & (1u << kv_fmt)) == 0u) continue;
        const char *fmt_str = (kv_fmt == Q4_KV_FMT_FP16) ? "FP16" : "K8V4";
        const void *k_ptr = (kv_fmt == Q4_KV_FMT_FP16) ? (const void *)k_f16 : (const void *)k_i8;
        const void *v_ptr = (kv_fmt == Q4_KV_FMT_FP16) ? (const void *)v_f16 : (const void *)v_i4;
        const uint16_t *s_ptr = (kv_fmt == Q4_KV_FMT_K8V4_G64) ? s_f16 : NULL;
        const float *vc_ptr   = (kv_fmt == Q4_KV_FMT_K8V4_G64) ? vc_buf : NULL;

        for (uint32_t ci = 0u; ci < 11u && n_rows < 24u; ci++) {
            const uint32_t M    = kCases[ci].m;
            const uint32_t N_kv = kCases[ci].n_kv;
            const uint32_t pos_start = (N_kv >= M) ? (N_kv - M) : 0u;

            q4_vk_qsa_bench_row_t row;
            memset(&row, 0, sizeof(row));
            row.m_tokens         = M;
            row.n_kv             = N_kv;
            row.kv_fmt           = kv_fmt;
            row.tile_heap_active = tile_active;
            row.vk_available     = vk_ok;

            const double bytes_moved =
                2.0 * (double)M * (double)Q4_QSA_HEADS_Q * (double)Q4_QSA_HEAD_DIM * (double)sizeof(float) +
                (double)N_kv * ((kv_fmt == Q4_KV_FMT_FP16) ? 2048.0 : 800.0);

#if defined(Q4_HAVE_VULKAN_HEADERS)
            if (vk_ok) {
                const size_t q_sz  = (size_t)M * Q4_QSA_HEADS_Q * Q4_QSA_HEAD_DIM * sizeof(float);
                const size_t o_sz  = q_sz;
                const size_t k_sz  = (size_t)N_kv * ((kv_fmt == Q4_KV_FMT_FP16) ? 1024u : 512u);
                const size_t v_sz  = (size_t)N_kv * ((kv_fmt == Q4_KV_FMT_FP16) ? 1024u : 256u);
                const size_t s_sz  = (kv_fmt == Q4_KV_FMT_K8V4_G64) ? ((size_t)N_kv * 32u) : 0u;
                const size_t vc_sz = vc_ptr ? (512u * sizeof(float)) : 0u;

                const size_t off_q  = 0u;
                const size_t off_o  = (off_q + q_sz + 255u) & ~(size_t)255u;
                const size_t off_k  = (off_o + o_sz + 255u) & ~(size_t)255u;
                const size_t off_v  = (off_k + k_sz + 255u) & ~(size_t)255u;
                const size_t off_s  = (off_v + v_sz + 255u) & ~(size_t)255u;
                const size_t off_vc = (off_s + s_sz + 255u) & ~(size_t)255u;
                const size_t total  = (off_vc + vc_sz + 4095u) & ~(size_t)4095u;

                int iorc = qvk_qsa_ensure_io_buf(vk, (VkDeviceSize)total);
                if (iorc == 0) {
                    memcpy(vk->qsa_io_map + off_q, q_buf, q_sz);
                    memcpy(vk->qsa_io_map + off_k, k_ptr, k_sz);
                    memcpy(vk->qsa_io_map + off_v, v_ptr, v_sz);
                    if (s_sz > 0u)  memcpy(vk->qsa_io_map + off_s,  s_ptr,  s_sz);
                    if (vc_sz > 0u) memcpy(vk->qsa_io_map + off_vc, vc_ptr, vc_sz);
                    qvk_set_perf_hint(vk, true);

                    const uint64_t q_b  = vk->qsa_io_bda + (uint64_t)off_q;
                    const uint64_t o_b  = vk->qsa_io_bda + (uint64_t)off_o;
                    const uint64_t k_b  = vk->qsa_io_bda + (uint64_t)off_k;
                    const uint64_t v_b  = vk->qsa_io_bda + (uint64_t)off_v;
                    const uint64_t s_b  = (s_sz > 0u)  ? (vk->qsa_io_bda + (uint64_t)off_s)  : 0ULL;
                    const uint64_t vc_b = (vc_sz > 0u) ? (vk->qsa_io_bda + (uint64_t)off_vc) : 0ULL;

                    /* Path A: On-chip VK_QCOM_tile_memory_heap (or primary scratch fallback) */
                    double ms_sum = 0.0, dummy = 0.0;
                    int r_tile = qvk_qsa_exec_on_slab(vk, vk->scratch_mem, vk->scratch_bda,
                                                      vk->scratch_bytes, vk->hpm_active,
                                                      q_b, k_b, v_b, s_b, vc_b, o_b,
                                                      M, N_kv, pos_start, kv_fmt, true,
                                                      Q4_VK_QSA_ATTN_SCALE, vc_sz > 0u, &dummy);
                    for (uint32_t it = 0u; r_tile == 0 && it < n_iters; it++) {
                        double tms = 0.0;
                        r_tile = qvk_qsa_exec_on_slab(vk, vk->scratch_mem, vk->scratch_bda,
                                                      vk->scratch_bytes, vk->hpm_active,
                                                      q_b, k_b, v_b, s_b, vc_b, o_b,
                                                      M, N_kv, pos_start, kv_fmt, true,
                                                      Q4_VK_QSA_ATTN_SCALE, vc_sz > 0u, &tms);
                        ms_sum += tms;
                    }
                    if (r_tile == 0) {
                        memcpy(o_tile, vk->qsa_io_map + off_o, o_sz);
                        row.tile_ms   = ms_sum / (double)n_iters;
                        row.tile_gbps = (row.tile_ms > 1e-9) ? (bytes_moved / (row.tile_ms * 1e6)) : 0.0;
                    }

                    /* Path B: Standard DEVICE_LOCAL Vulkan fallback (tile_heap_active=0) */
                    int r_dev = -1;
                    if (have_dev_slab) {
                        double dms_sum = 0.0;
                        r_dev = qvk_qsa_exec_on_slab(vk, dev_slab_mem, dev_slab_bda,
                                                     vk->scratch_bytes, false,
                                                     q_b, k_b, v_b, s_b, vc_b, o_b,
                                                     M, N_kv, pos_start, kv_fmt, true,
                                                     Q4_VK_QSA_ATTN_SCALE, vc_sz > 0u, &dummy);
                        for (uint32_t it = 0u; r_dev == 0 && it < n_iters; it++) {
                            double dms = 0.0;
                            r_dev = qvk_qsa_exec_on_slab(vk, dev_slab_mem, dev_slab_bda,
                                                         vk->scratch_bytes, false,
                                                         q_b, k_b, v_b, s_b, vc_b, o_b,
                                                         M, N_kv, pos_start, kv_fmt, true,
                                                         Q4_VK_QSA_ATTN_SCALE, vc_sz > 0u, &dms);
                            dms_sum += dms;
                        }
                        if (r_dev == 0) {
                            memcpy(o_dev, vk->qsa_io_map + off_o, o_sz);
                            row.dev_ms   = dms_sum / (double)n_iters;
                            row.dev_gbps = (row.dev_ms > 1e-9) ? (bytes_moved / (row.dev_ms * 1e6)) : 0.0;
                        }
                    }

                    qvk_qsa_bench_compare_rows((r_tile == 0) ? o_tile : NULL, q_buf, k_ptr, v_ptr,
                                               s_ptr, vc_ptr, M, N_kv, pos_start, kv_fmt,
                                               &row.tile_cos, &row.tile_max_abs, &row.cpu_ms);
                    if (r_dev == 0) {
                        double dummy_cpu = 0.0;
                        qvk_qsa_bench_compare_rows(o_dev, q_buf, k_ptr, v_ptr,
                                                   s_ptr, vc_ptr, M, N_kv, pos_start, kv_fmt,
                                                   &row.dev_cos, &row.dev_max_abs, &dummy_cpu);
                    }
                    row.speedup_tile_vs_dev = (row.tile_ms > 1e-9 && row.dev_ms > 1e-9)
                                            ? (row.dev_ms / row.tile_ms) : 0.0;
                    const double cos_min = (kv_fmt == Q4_KV_FMT_FP16) ? 0.9999 : 0.9995;
                    row.pass = (r_tile == 0 && row.tile_cos >= cos_min && row.tile_max_abs <= 0.05f &&
                                (!have_dev_slab || (r_dev == 0 && row.dev_cos >= cos_min && row.dev_max_abs <= 0.05f)));
                } else {
                    row.pass = false;
                }
            } else
#endif
            {
                /* CPU-only host: verify planner + exact CPU FP32 reference without fabricating GPU numbers */
                q4_vk_qsa_tile_plan_t pl;
                int prc = q4_tier2_gpu_vk_qsa_plan_tile(M, N_kv, Q4_VK_QSA_DEFAULT_HPM_B, &pl);
                if (M <= 64u && N_kv <= 2048u) {
                    qvk_qsa_bench_compare_rows(NULL, q_buf, k_ptr, v_ptr, s_ptr, vc_ptr,
                                               M, N_kv, pos_start, kv_fmt,
                                               &row.tile_cos, &row.tile_max_abs, &row.cpu_ms);
                } else {
                    row.tile_cos = 1.0;
                }
                row.dev_cos = row.tile_cos;
                row.pass = (prc == 0 && pl.total_tile_bytes <= Q4_VK_QSA_DEFAULT_HPM_B);
                (void)bytes_moved;
            }

            if (!row.pass) all_pass = false;
            printf("  %-6s %5u %5u | %4d | %8.3f %7.2f %9.6f %8.5f | %8.3f %7.2f %9.6f %8.5f | %5.2fx | %s\n",
                   fmt_str, M, N_kv, row.tile_heap_active,
                   row.tile_ms, row.tile_gbps, row.tile_cos, (double)row.tile_max_abs,
                   row.dev_ms,  row.dev_gbps,  row.dev_cos,  (double)row.dev_max_abs,
                   row.speedup_tile_vs_dev, row.pass ? "PASS" : "FAIL");

            local_rows[n_rows++] = row;
            if (out_rows && n_rows <= max_rows) {
                out_rows[n_rows - 1u] = row;
            }
        }
    }

    char dev_esc[512];
    {
        size_t o = 0u;
        for (size_t i = 0u; dev_name && dev_name[i] != '\0' && o + 6u < sizeof(dev_esc); i++) {
            unsigned char ch = (unsigned char)dev_name[i];
            if (ch == '"' || ch == '\\') {
                dev_esc[o++] = '\\';
                dev_esc[o++] = (char)ch;
            } else if (ch < 0x20u) {
                o += (size_t)snprintf(dev_esc + o, sizeof(dev_esc) - o, "\\u%04x", (unsigned)ch);
            } else {
                dev_esc[o++] = (char)ch;
            }
        }
        dev_esc[o] = '\0';
    }

    printf("{\"test\":\"bench_vk_qsa_tile\",\"device\":\"%s\",\"vk_available\":%s,"
           "\"tile_heap_active\":%d,\"rows\":%u,\"pass\":%s}\n",
           dev_esc, vk_ok ? "true" : "false", tile_active, n_rows, all_pass ? "true" : "false");

    if (json_out_path && json_out_path[0]) {
        FILE *jf = fopen(json_out_path, "wb");
        if (jf) {
            fprintf(jf, "{\"test\":\"bench_vk_qsa_tile\",\"device\":\"%s\",\"vk_available\":%s,"
                        "\"tile_heap_active\":%d,\"pass\":%s,\"rows\":[\n",
                    dev_esc, vk_ok ? "true" : "false", tile_active, all_pass ? "true" : "false");
            for (uint32_t r = 0u; r < n_rows; r++) {
                const q4_vk_qsa_bench_row_t *rw = &local_rows[r];
                fprintf(jf,
                        "  {\"kv_fmt\":\"%s\",\"M\":%u,\"N_kv\":%u,\"tile_heap_active\":%d,"
                        "\"tile_ms\":%.4f,\"tile_gbps\":%.2f,\"tile_cos\":%.6f,\"tile_max_abs\":%.6f,"
                        "\"dev_ms\":%.4f,\"dev_gbps\":%.2f,\"dev_cos\":%.6f,\"dev_max_abs\":%.6f,"
                        "\"cpu_ms\":%.3f,\"speedup_tile_vs_dev\":%.3f,\"pass\":%s}%s\n",
                        (rw->kv_fmt == Q4_KV_FMT_FP16) ? "FP16" : "K8V4",
                        rw->m_tokens, rw->n_kv, rw->tile_heap_active,
                        rw->tile_ms, rw->tile_gbps, rw->tile_cos, (double)rw->tile_max_abs,
                        rw->dev_ms,  rw->dev_gbps,  rw->dev_cos,  (double)rw->dev_max_abs,
                        rw->cpu_ms, rw->speedup_tile_vs_dev,
                        rw->pass ? "true" : "false",
                        (r + 1u < n_rows) ? "," : "");
            }
            fprintf(jf, "]}\n");
            fclose(jf);
        }
    }

    if (out_n_rows) *out_n_rows = n_rows;
#if defined(Q4_HAVE_VULKAN_HEADERS)
    free(o_tile);
    free(o_dev);
    if (vk) {
        if (vk->dev) {
            if (dev_slab_mem && vk->FreeMemory)    vk->FreeMemory(vk->dev, dev_slab_mem, NULL);
            if (dev_slab_buf && vk->DestroyBuffer) vk->DestroyBuffer(vk->dev, dev_slab_buf, NULL);
        }
        qvk_destroy_impl(vk);
    }
#endif
    free(q_buf); free(vc_buf);
    free(k_f16); free(v_f16);
    free(k_i8);  free(v_i4); free(s_f16);
    return all_pass ? 0 : 1;
}
