/*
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
#include "../hw_quant/v4/fitq_ref.h"

#include <dlfcn.h>
#include <inttypes.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
#define QVK_PB_PROF_SLOTS     16u            /* Pass B: 6 stage pairs + 2 Half-1 pairs = 16 */
#define QVK_PB_CAP_STRIPS     16u            /* Pass B CoopMat: 16 strips <= 64 tok each (1,024 pairs/sub-batch!) */
#define QVK_PB_CAP_XSLOTS     24u            /* Pass B CoopMat (#944): 24 X slots (6.00 MiB X^T + 2.00 MiB C_gu^T = 8.00 MiB) */
#define QVK_PB_CAP_HALF_PAIRS 512u           /* Pass B CoopMat: 512 pairs per half-reduce y_pair (4.00 MiB) */
#define QVK_PB_CAP_PAIRS      1024u          /* Pass B CoopMat: up to 1,024 pairs/sub-batch across 2 reduce halves */
#define QVK_PB_STRIP_MAX_M    64u            /* Max tokens per Pass B CoopMat strip (M64_4W) */
#define QVK_PB_META_BYTES     (2u * 1024u * 1024u) /* 2 MiB lazy type[6] UMA meta arena (0 B when --gpu-pass-b OFF) */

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
    uint32_t pad[3];       /* @132..143 */
} qvk_pb_strip_meta_t;
_Static_assert(sizeof(qvk_pb_strip_meta_t) == 144, "qvk_pb_strip_meta_t must be 144 bytes");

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
    return 0;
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
    VK_COMPONENT_TYPE_FLOAT16_KHR = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR = 1,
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

    /* Engine v1.2.0 (#916/#939): Pass B CoopMat FP16 pipelines, descriptor set & zero-copy buffers */
    bool                             has_coop_pass_b;
    q4_vk_pb_hpm_layout_t            pb_hpm_layout;
    VkDescriptorSetLayout            pb_desc_layout;
    VkPipelineLayout                 pb_pipe_layout;
    VkDescriptorPool                 pb_desc_pool;
    VkDescriptorSet                  pb_desc_set;
    VkPipeline                       pb_p_prep_x;
    VkPipeline                       pb_p_zero_y;
    VkPipeline                       pb_p_reduce_y_act;
    VkPipeline                       pb_p_coop[3][4]; /* [m_tier: 0=M16, 1=M32, 2=M64][code_id: 0..3] */
    VkPipeline                       pb_p_swiglu;
    VkPipeline                       pb_p_down_epi;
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
    bool                             pb_inflight_hw_prof;
    bool                             pb_inflight_hw_h1;
    uint32_t                         pb_inflight_experts;
    uint32_t                         pb_inflight_pairs;
    uint32_t                         pb_inflight_subbatches;
    uint32_t                         pb_inflight_strips;
    uint64_t                         pb_inflight_bytes;
    uint64_t                         pb_inflight_t0_ns;
    uint64_t                         pb_inflight_t_prep_ns;
    uint64_t                         pb_inflight_t_sub_ns;
    /* Pass B per-turn profiler counters (#939) */
    uint64_t                         pb_prof_calls;
    uint64_t                         pb_prof_subbatches;
    uint64_t                         pb_prof_strips;
    uint64_t                         pb_prof_prep_ns;
    uint64_t                         pb_prof_submit_ns;
    uint64_t                         pb_prof_wait_ns;
    uint64_t                         pb_prof_gpu_wall_ns;
    uint64_t                         pb_prof_hw_ns[6];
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
    VkBuffer                         scratch_buf;
    VkDeviceMemory                   scratch_mem;
    uint64_t                         scratch_bda;
    bool                             hpm_active;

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

static int qvk_alloc_scratch_slab(q4_tier2_gpu_vk_t *vk) {
    if (q4_tier2_gpu_vk_plan_hpm_layout(QVK_FITQ_CAP_XSLOTS, QVK_FITQ_CAP_PAIRS, &vk->hpm_layout) != 0) {
        return -1;
    }
    const VkDeviceSize slab_sz = (VkDeviceSize)vk->hpm_layout.total_bytes;
    const char *force_dev_env  = getenv("Q4_VK_FORCE_DEV_LOCAL");
    const bool force_dev_local = (force_dev_env && strcmp(force_dev_env, "1") == 0);

    /* Attempt 1: On-chip VK_QCOM_tile_memory_heap (178 GB/s HPM SRAM, VUID-10764 allows BDA!) */
    if (vk->has_tile_mem && vk->CmdBindTileMemoryQCOM && vk->tile_heap_idx >= 0 && !force_dev_local &&
        vk->mem_props.memoryHeaps[vk->tile_heap_idx].size >= slab_sz) {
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

            if (tile_mti >= 0 && tile_req.size > 0u &&
                alloc_sz <= vk->mem_props.memoryHeaps[vk->tile_heap_idx].size) {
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
                            vk->scratch_buf = tbuf;
                            vk->scratch_mem = tmem;
                            vk->scratch_bda = bda;
                            vk->hpm_active  = true;
                            return 0;
                        }
                    }
                    vk->FreeMemory(vk->dev, tmem, NULL);
                }
            }
            vk->DestroyBuffer(vk->dev, tbuf, NULL);
        }
    }

    /* Attempt 2: Automatic pure DEV_LOCAL fallback (0 shader changes!) */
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
    vk->scratch_bda = (uint64_t)vk->GetBufferDeviceAddress(vk->dev, &bdai);
    vk->hpm_active  = false;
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

static void qvk_destroy_pass_b_pipelines(q4_tier2_gpu_vk_t *vk) {
    if (!vk || !vk->dev) return;
    if (vk->DestroyPipeline) {
        if (vk->pb_p_prep_x)       vk->DestroyPipeline(vk->dev, vk->pb_p_prep_x, NULL);
        if (vk->pb_p_zero_y)       vk->DestroyPipeline(vk->dev, vk->pb_p_zero_y, NULL);
        if (vk->pb_p_reduce_y_act) vk->DestroyPipeline(vk->dev, vk->pb_p_reduce_y_act, NULL);
        if (vk->pb_p_swiglu)       vk->DestroyPipeline(vk->dev, vk->pb_p_swiglu, NULL);
        if (vk->pb_p_down_epi)     vk->DestroyPipeline(vk->dev, vk->pb_p_down_epi, NULL);
        for (int mt = 0; mt < 3; mt++) {
            for (int c = 0; c < 4; c++) {
                if (vk->pb_p_coop[mt][c]) vk->DestroyPipeline(vk->dev, vk->pb_p_coop[mt][c], NULL);
                vk->pb_p_coop[mt][c] = VK_NULL_HANDLE;
            }
        }
    }
    vk->pb_p_prep_x       = VK_NULL_HANDLE;
    vk->pb_p_zero_y       = VK_NULL_HANDLE;
    vk->pb_p_reduce_y_act = VK_NULL_HANDLE;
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
        if (vk->cmd && vk->cmd_pool && vk->FreeCommandBuffers) {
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
    if (!vk || vk->device_lost || vk->has_inflight ||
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
    snprintf(out->device_name, sizeof(out->device_name), "%s", vk->props.deviceName);
    snprintf(out->backend_name, sizeof(out->backend_name), "%s", "vulkan-1.4");
    out->hpm_active       = vk->hpm_active;
    out->hpm_bytes        = vk->hpm_active ? vk->hpm_layout.total_bytes : 0u;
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
                " y_gpu_bda=0x%016" PRIx64 " (%.2f MiB) meta=2.00 MiB hpm=%s(%.2f MiB)\n",
                vk->pb_x_moe_bda, vk->pb_ygpu_bda,
                (double)ygpu_size_bytes / (1024.0 * 1024.0),
                vk->hpm_active ? "tile" : "dev_local",
                (double)vk->pb_hpm_layout.total_bytes / (1024.0 * 1024.0));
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
    uint32_t act_toks[QVK_PB_CAP_HALF_PAIRS];
    uint32_t act_cnt[QVK_PB_CAP_HALF_PAIRS];
    uint32_t act_cur[QVK_PB_CAP_HALF_PAIRS];
    uint32_t n_act = 0u;

    for (uint32_t p = 0u; p < n_pairs; p++) {
        const uint32_t tok = pair_tok[p];
        if (tok >= s_tok) continue;
        int32_t slot = tok_slot[tok];
        if (slot < 0) {
            slot = (int32_t)n_act++;
            tok_slot[tok]  = slot;
            act_toks[slot] = tok;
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
        out_tok[a] = act_toks[a];
        out_off[a] = acc;
        out_cnt[a] = act_cnt[a];
        act_cur[a] = acc;
        acc       += act_cnt[a];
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

static int qvk_submit_pass_b_async_impl(void *impl,
                                        uint32_t s_tok,
                                        const q4_pass_b_gpu_expert_t *experts,
                                        uint32_t n_experts,
                                        const uint16_t *csr_tok,
                                        const float *csr_w) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk || vk->device_lost || !vk->has_coop_pass_b || !vk->pb_buffers_bound ||
        vk->has_inflight || vk->pb_has_inflight ||
        !experts || n_experts == 0u || !csr_tok || !csr_w ||
        s_tok == 0u || s_tok > Q4_TWO_PASS_KSUPER_2048 ||
        vk->pb_ygpu_size < (size_t)s_tok * QVK_DIM * sizeof(float)) {
        return -1;
    }

    const uint64_t t0 = q4_now_ns();
    qvk_set_perf_hint(vk, true);
    if (vk->verbose || vk->prof_enabled) {
        const uint32_t mhz = qvk_read_gpu_mhz();
        if (mhz > 0u) {
            if (vk->pb_prof_mhz_start == 0u) vk->pb_prof_mhz_start = mhz;
            if (mhz > vk->pb_prof_mhz_peak)  vk->pb_prof_mhz_peak  = mhz;
        }
    }

    if (vk->ResetCommandBuffer(vk->cmd, 0u) != VK_SUCCESS) goto fail_submit;
    VkCommandBufferBeginInfo cbbi;
    memset(&cbbi, 0, sizeof(cbbi));
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->BeginCommandBuffer(vk->cmd, &cbbi) != VK_SUCCESS) goto fail_submit;

    const bool pb_prof_hw = (vk->pb_qpool != VK_NULL_HANDLE);
    bool pb_prof_sb0_h1   = false;
    if (pb_prof_hw) {
        vk->CmdResetQueryPool(vk->cmd, vk->pb_qpool, 0u, QVK_PB_PROF_SLOTS);
    }

    if (vk->hpm_active && vk->CmdBindTileMemoryQCOM) {
        VkTileMemoryBindInfoQCOM bi;
        bi.sType  = VK_STRUCTURE_TYPE_TILE_MEMORY_BIND_INFO_QCOM;
        bi.pNext  = NULL;
        bi.memory = vk->scratch_mem;
        vk->CmdBindTileMemoryQCOM(vk->cmd, &bi);
    }

    /* Zero y_gpu[s_tok, 2048] ONCE per layer via coalesced vec4 stores (0 RMW on inactive tokens!) */
    if (pb_prof_hw) {
        vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->pb_qpool, 0u);
    }
    {
        qvk_fitq_push_t zpush;
        memset(&zpush, 0, sizeof(zpush));
        zpush.buf1_bda = vk->pb_ygpu_bda;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_zero_y);
        vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(zpush), &zpush);
        vk->CmdDispatch(vk->cmd, QVK_DIM / 256u, s_tok, 1u);
    }

    const q4_vk_pb_hpm_layout_t *hl = &vk->pb_hpm_layout;
    const uint64_t bda_xmeta   = vk->scratch_bda + (uint64_t)hl->off_x_meta;
    const uint64_t bda_hmeta   = vk->scratch_bda + (uint64_t)hl->off_h_meta;
    const uint64_t bda_ypair   = vk->scratch_bda + (uint64_t)hl->off_y_pair;
    const uint32_t f16_ht      = hl->off_h_t    >> 1u;
    const uint32_t f16_xt      = hl->off_x_t    >> 1u;
    const uint32_t f16_cgut    = hl->off_c_gu_t >> 1u;
    const uint32_t f16_cdnt    = hl->off_c_dn_t >> 1u;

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

    while (ei_cur < n_experts) {
        if (experts[ei_cur].csr_cnt == 0u) {
            ei_cur++;
            tok_sub_cur = 0u;
            continue;
        }

        qvk_pb_xslot_desc_t sb_xdesc[QVK_PB_CAP_XSLOTS];
        qvk_pb_strip_meta_t sb_smeta[QVK_PB_CAP_STRIPS];
        qvk_pb_gemm_task_t  gu_raw[2u * QVK_PB_CAP_STRIPS];
        uint8_t             gu_bkt[2u * QVK_PB_CAP_STRIPS];
        qvk_pb_gemm_task_t  dn_raw[QVK_PB_CAP_STRIPS];
        uint8_t             dn_bkt[QVK_PB_CAP_STRIPS];
        uint16_t            h0_pair_tok[QVK_PB_CAP_HALF_PAIRS];
        uint16_t            h1_pair_tok[QVK_PB_CAP_HALF_PAIRS];
        uint32_t            gu_cnt[12];
        uint32_t            dn_cnt[12];
        memset(gu_cnt, 0, sizeof(gu_cnt));
        memset(dn_cnt, 0, sizeof(dn_cnt));

        uint32_t n_strips    = 0u;
        uint32_t n_xs        = 0u;
        uint32_t h0_strips   = 0u;
        uint32_t h0_pairs    = 0u;
        uint32_t h0_m_max    = 0u;
        uint32_t h1_strips   = 0u;
        uint32_t h1_pairs    = 0u;
        uint32_t h1_m_max    = 0u;
        bool     in_half1    = false;
        uint32_t n_gu_raw    = 0u;
        uint32_t n_dn_raw    = 0u;
        uint32_t sb_mpad_max = 0u;

        /* Reserve space in persistent pb_meta_map for variable tok_ids + router_w slices first */
        uint32_t cur = qvk_align64(meta_cursor);

        while (ei_cur < n_experts && n_strips < QVK_PB_CAP_STRIPS) {
            const q4_pass_b_gpu_expert_t *ex = &experts[ei_cur];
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
            const uint32_t s_m       = (rem_m > QVK_PB_STRIP_MAX_M) ? QVK_PB_STRIP_MAX_M : rem_m;

            if (n_strips > 0u && n_xs + need_xs > QVK_PB_CAP_XSLOTS) {
                break;
            }
            bool use_half1 = in_half1;
            if (!use_half1 && h0_pairs + s_m > QVK_PB_CAP_HALF_PAIRS) {
                use_half1 = true;
            }
            if (use_half1 && h1_pairs + s_m > QVK_PB_CAP_HALF_PAIRS) {
                break;
            }

            const uint32_t off_tids = qvk_align64(cur);
            const uint32_t off_rw   = qvk_align64(off_tids + s_m * (uint32_t)sizeof(uint32_t));
            const uint32_t next_cur = qvk_align64(off_rw   + s_m * (uint32_t)sizeof(float));
            if (next_cur + 32768u > QVK_PB_META_BYTES) goto fail_record;
            cur = next_cur;

            in_half1 = use_half1;
            const uint32_t half_pair_base = use_half1 ? h1_pairs : h0_pairs;
            uint16_t      *half_ptok_dst  = use_half1 ? h1_pair_tok : h0_pair_tok;

            uint32_t *tids_dst = (uint32_t *)(void *)(vk->pb_meta_map + off_tids);
            float    *rw_dst   = (float    *)(void *)(vk->pb_meta_map + off_rw);
            const uint32_t csr_base = ex->csr_off + tok_sub_cur;
            for (uint32_t k = 0u; k < s_m; k++) {
                const uint32_t tok = csr_tok[csr_base + k];
                if (tok >= s_tok) goto fail_record;
                tids_dst[k] = tok;
                rw_dst[k]   = csr_w[csr_base + k];
                half_ptok_dst[half_pair_base + k] = (uint16_t)tok;
            }

            const uint64_t tids_bda = vk->pb_meta_bda + (uint64_t)off_tids;
            const uint64_t rw_bda   = vk->pb_meta_bda + (uint64_t)off_rw;
            const uint32_t m_tier   = (s_m <= 16u) ? 0u : ((s_m <= 32u) ? 1u : 2u);
            const uint32_t m_pad    = (m_tier == 0u) ? 16u : ((m_tier == 1u) ? 32u : 64u);
            if (m_pad > sb_mpad_max) sb_mpad_max = m_pad;

            /* #944: Fused Stage 0 writes directly to HPM X^T (Phase A[0..6 MiB], 0 xpose!) */
            const uint32_t g_xs        = n_xs++;
            const uint32_t g_xt_f16    = f16_xt + g_xs * (QVK_DIM * 64u);
            const uint32_t g_xmeta_off = g_xs * 64u;
            sb_xdesc[g_xs].insign_bda  = ce->g_ins_bda;
            sb_xdesc[g_xs].tok_ids_bda = tids_bda;
            sb_xdesc[g_xs].m_cnt       = s_m;
            sb_xdesc[g_xs].rot_in      = ce->g_rot_in;
            sb_xdesc[g_xs].x_base_f16  = g_xt_f16;
            sb_xdesc[g_xs].x_meta_off  = g_xmeta_off;

            uint32_t u_xs        = g_xs;
            uint32_t u_xt_f16    = g_xt_f16;
            uint32_t u_xmeta_off = g_xmeta_off;
            if (!gu_same_x) {
                u_xs = n_xs++;
                u_xt_f16    = f16_xt + u_xs * (QVK_DIM * 64u);
                u_xmeta_off = u_xs * 64u;
                sb_xdesc[u_xs].insign_bda  = ce->u_ins_bda;
                sb_xdesc[u_xs].tok_ids_bda = tids_bda;
                sb_xdesc[u_xs].m_cnt       = s_m;
                sb_xdesc[u_xs].rot_in      = ce->u_rot_in;
                sb_xdesc[u_xs].x_base_f16  = u_xt_f16;
                sb_xdesc[u_xs].x_meta_off  = u_xmeta_off;
            }

            const uint32_t si         = n_strips++;
            const uint32_t g_cgut_f16 = f16_cgut + (2u * si + 0u) * (512u * 64u);
            const uint32_t u_cgut_f16 = f16_cgut + (2u * si + 1u) * (512u * 64u);
            const uint32_t h_t_f16    = f16_ht   + si * (512u * 64u);
            const uint32_t d_cdnt_f16 = f16_cdnt + si * (QVK_DIM * 64u);
            const uint32_t h_meta_off = si * 64u;

            /* Stage 1 Gate + Up GEMM tasks: read X^T (Region B), write C_gu^T (Region A) */
            {
                const uint8_t bk = (uint8_t)(m_tier * 4u + (ce->g_code_id & 3u));
                qvk_pb_gemm_task_t *gt = &gu_raw[n_gu_raw];
                memset(gt, 0, sizeof(*gt));
                gt->tiles_bda  = ce->g_tiles_bda;
                gt->x_base_f16 = g_xt_f16;
                gt->c_base_f16 = g_cgut_f16;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            {
                const uint8_t bk = (uint8_t)(m_tier * 4u + (ce->u_code_id & 3u));
                qvk_pb_gemm_task_t *ut = &gu_raw[n_gu_raw];
                memset(ut, 0, sizeof(*ut));
                ut->tiles_bda  = ce->u_tiles_bda;
                ut->x_base_f16 = u_xt_f16;
                ut->c_base_f16 = u_cgut_f16;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            /* Stage 3 Down GEMM task: read H^T (Perm), write C_down^T (Region A) */
            {
                const uint8_t bk = (uint8_t)(m_tier * 4u + (ce->d_code_id & 3u));
                qvk_pb_gemm_task_t *dt = &dn_raw[n_dn_raw];
                memset(dt, 0, sizeof(*dt));
                dt->tiles_bda  = ce->d_tiles_bda;
                dt->x_base_f16 = h_t_f16;
                dt->c_base_f16 = d_cdnt_f16;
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
            sm->router_w_bda = rw_bda;
            sm->g_cbase_f16  = g_cgut_f16;
            sm->u_cbase_f16  = u_cgut_f16;
            sm->h_base_f16   = h_t_f16;
            sm->d_cbase_f16  = d_cdnt_f16;
            sm->g_xmeta_off  = g_xmeta_off;
            sm->u_xmeta_off  = u_xmeta_off;
            sm->h_meta_off   = h_meta_off;
            sm->pair_base    = half_pair_base;
            sm->m_cnt        = s_m;
            sm->rot_packed0  = (uint32_t)ce->g_rot_out | ((uint32_t)ce->u_rot_out << 16);
            sm->rot_packed1  = (uint32_t)ce->d_rot_in  | ((uint32_t)ce->d_rot_out << 16);
            sm->g_unit       = ce->g_unit;
            sm->g_c256_eff   = ce->g_c256_eff;
            sm->u_unit       = ce->u_unit;
            sm->u_c256_eff   = ce->u_c256_eff;
            sm->d_unit       = ce->d_unit;
            sm->d_c256_eff   = ce->d_c256_eff;

            if (use_half1) {
                h1_strips++;
                h1_pairs += s_m;
                if (s_m > h1_m_max) h1_m_max = s_m;
            } else {
                h0_strips++;
                h0_pairs += s_m;
                if (s_m > h0_m_max) h0_m_max = s_m;
            }

            tok_sub_cur += s_m;
            if (tok_sub_cur >= ex->csr_cnt) {
                sum_experts++;
                sum_bytes += ex->desc->total_bytes;
                ei_cur++;
                tok_sub_cur = 0u;
            }
        }
        const uint32_t sb_pairs = h0_pairs + h1_pairs;
        if (n_strips == 0u || sb_pairs == 0u) break;

        /* Pack xdesc, gu_tasks, smeta, dn_tasks, and compact active-token CSRs into pb_meta_map */
        const uint32_t off_xdesc    = qvk_align64(cur);
        const uint32_t off_gu       = qvk_align64(off_xdesc + n_xs     * (uint32_t)sizeof(qvk_pb_xslot_desc_t));
        const uint32_t off_smeta    = qvk_align64(off_gu    + n_gu_raw * (uint32_t)sizeof(qvk_pb_gemm_task_t));
        const uint32_t off_dn       = qvk_align64(off_smeta + n_strips * (uint32_t)sizeof(qvk_pb_strip_meta_t));
        const uint32_t off_csr0     = qvk_align64(off_dn    + n_dn_raw * (uint32_t)sizeof(qvk_pb_gemm_task_t));
        const uint32_t csr_max_need = qvk_align64(4u * h0_pairs * (uint32_t)sizeof(uint32_t)) +
                                      qvk_align64(4u * h1_pairs * (uint32_t)sizeof(uint32_t));
        if (off_csr0 + csr_max_need > QVK_PB_META_BYTES) goto fail_record;

        uint8_t *mbase = vk->pb_meta_map;
        memcpy(mbase + off_xdesc, sb_xdesc, (size_t)n_xs     * sizeof(qvk_pb_xslot_desc_t));
        memcpy(mbase + off_smeta, sb_smeta, (size_t)n_strips * sizeof(qvk_pb_strip_meta_t));

        qvk_pb_gemm_task_t *gu_dst = (qvk_pb_gemm_task_t *)(void *)(mbase + off_gu);
        uint32_t gu_off[12], gu_cur[12];
        uint32_t gacc = 0u;
        for (int bi = 0; bi < 12; bi++) { gu_off[bi] = gu_cur[bi] = gacc; gacc += gu_cnt[bi]; }
        for (uint32_t i = 0u; i < n_gu_raw; i++) {
            gu_dst[gu_cur[gu_bkt[i]]++] = gu_raw[i];
        }

        qvk_pb_gemm_task_t *dn_dst = (qvk_pb_gemm_task_t *)(void *)(mbase + off_dn);
        uint32_t dn_off[12], dn_cur[12];
        uint32_t dacc = 0u;
        for (int bi = 0; bi < 12; bi++) { dn_off[bi] = dn_cur[bi] = dacc; dacc += dn_cnt[bi]; }
        for (uint32_t i = 0u; i < n_dn_raw; i++) {
            dn_dst[dn_cur[dn_bkt[i]]++] = dn_raw[i];
        }

        const uint32_t n_act0 = qvk_pb_build_active_csr(
            h0_pair_tok, h0_pairs, s_tok, vk->h_pb_tok_slot,
            (uint32_t *)(void *)(mbase + off_csr0));
        const uint32_t off_csr1 = qvk_align64(off_csr0 + (3u * n_act0 + h0_pairs) * (uint32_t)sizeof(uint32_t));
        uint32_t n_act1 = 0u;
        uint32_t end_meta = off_csr1;
        if (h1_strips > 0u) {
            n_act1 = qvk_pb_build_active_csr(
                h1_pair_tok, h1_pairs, s_tok, vk->h_pb_tok_slot,
                (uint32_t *)(void *)(mbase + off_csr1));
            end_meta = qvk_align64(off_csr1 + (3u * n_act1 + h1_pairs) * (uint32_t)sizeof(uint32_t));
        }
        if (end_meta > QVK_PB_META_BYTES) goto fail_record;
        meta_cursor = end_meta;

        /* Fence HPM reuse between consecutive sub-batches inside the single cmdbuf */
        if (subbatch_idx > 0u) {
            qvk_cmd_barrier(vk,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }

        const bool prof_this_sb = pb_prof_hw && (subbatch_idx == 0u);
        if (prof_this_sb) pb_prof_sb0_h1 = (h1_strips > 0u);

        /* Bind HPM scratch_buf descriptor set once for Stages 0a..4b Half 0 */
        vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                  0u, 1u, &vk->pb_desc_set, 0u, NULL);

        /* ---- Stage 0 (#944 Fused): vk_pb_prep_x_f16 (T=8/WG, REG8 FWHT -> direct HPM X^T + x_meta) ---- */
        qvk_pb_push_t push;
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_xdesc;
        push.buf0_bda = vk->pb_x_moe_bda;
        push.aux0_bda = bda_xmeta;
        push.param0   = n_xs;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_prep_x);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (sb_mpad_max + 7u) >> 3u, n_xs, 1u);

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 1u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 2u);
        }

        /* ---- Stage 1: Gate + Up Multi-Wave CoopMat FP16 GEMM (X^T -> C_gu^T in Phase A, 0 inter-bucket barriers!) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_gu;
        push.param0   = 128u;        /* n_ktiles = 2048 / 16 */
        push.param1   = 8u;          /* n_tiles_x = 512 / 64 */
        push.param2   = 2048u;       /* k_elems */
        push.param3   = 8u * 4096u;  /* c_stride */
        for (uint32_t mt = 0u; mt < 3u; mt++) {
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t bk = mt * 4u + ci;
                if (gu_cnt[bk] == 0u) continue;
                push.param4 = gu_off[bk];
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop[mt][ci]);
                vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vk->CmdDispatch(vk->cmd, 8u, gu_cnt[bk], 1u);
            }
        }

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 3u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 4u);
        }

        /* ---- Stage 2 (#944 Fused): vk_pb_swiglu_f16 (T=8/WG, C_gu^T -> REG8 FWHT -> direct H^T + h_meta) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_smeta;
        push.aux0_bda = bda_xmeta;
        push.aux1_bda = bda_hmeta;
        push.param0   = n_strips;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_swiglu);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (sb_mpad_max + 7u) >> 3u, n_strips, 1u);

        /* Phase A (X^T & C_gu^T) read done -> Phase B (C_down^T & y_pair) reuses perm_end.. */
        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 5u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 6u);
        }

        /* ---- Stage 3: Down Multi-Wave CoopMat FP16 GEMM (H^T[Perm] -> C_down^T[Phase B], 0 inter-bucket barriers!) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_dn;
        push.param0   = 32u;          /* n_ktiles = 512 / 16 */
        push.param1   = 32u;          /* n_tiles_x = 2048 / 64 */
        push.param2   = 512u;         /* k_elems */
        push.param3   = 32u * 4096u;  /* c_stride */
        for (uint32_t mt = 0u; mt < 3u; mt++) {
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t bk = mt * 4u + ci;
                if (dn_cnt[bk] == 0u) continue;
                push.param4 = dn_off[bk];
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_coop[mt][ci]);
                vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vk->CmdDispatch(vk->cmd, 32u, dn_cnt[bk], 1u);
            }
        }

        qvk_cmd_barrier(vk, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 7u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 8u);
        }

        /* ---- Stage 4a + 4b (#944 Fused Half 0: strips 0..h0_strips-1, C_down^T -> y_pair -> y_gpu) ---- */
        memset(&push, 0, sizeof(push));
        push.meta_bda = vk->pb_meta_bda + (uint64_t)off_smeta;
        push.buf0_bda = bda_ypair;
        push.aux0_bda = bda_hmeta;
        push.param0   = h0_strips;
        push.param4   = 0u;
        vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_down_epi);
        vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vk->CmdDispatch(vk->cmd, (h0_m_max + 7u) >> 3u, h0_strips, 4u);

        qvk_cmd_barrier(vk,
                        VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 9u);
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 10u);
        }

        if (n_act0 > 0u) {
            qvk_fitq_push_t rpush;
            memset(&rpush, 0, sizeof(rpush));
            rpush.meta_bda = vk->pb_meta_bda + (uint64_t)off_csr0;
            rpush.buf0_bda = bda_ypair;
            rpush.buf1_bda = vk->pb_ygpu_bda;
            rpush.param0   = n_act0;
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_reduce_y_act);
            vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(rpush), &rpush);
            vk->CmdDispatch(vk->cmd, QVK_DIM / 256u, n_act0, 1u);
        }
        if (prof_this_sb) {
            vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 11u);
        }

        /* ---- Stage 4a + 4b (#944 Fused Half 1: strips h0_strips..n_strips-1, iff sub-batch > 512 pairs) ---- */
        if (h1_strips > 0u) {
            qvk_cmd_barrier(vk,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (prof_this_sb) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 12u);
            }
            vk->CmdBindDescriptorSets(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_pipe_layout,
                                      0u, 1u, &vk->pb_desc_set, 0u, NULL);
            memset(&push, 0, sizeof(push));
            push.meta_bda = vk->pb_meta_bda + (uint64_t)off_smeta;
            push.buf0_bda = bda_ypair;
            push.aux0_bda = bda_hmeta;
            push.param0   = h1_strips;
            push.param4   = h0_strips;
            vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_down_epi);
            vk->CmdPushConstants(vk->cmd, vk->pb_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vk->CmdDispatch(vk->cmd, (h1_m_max + 7u) >> 3u, h1_strips, 4u);

            qvk_cmd_barrier(vk,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (prof_this_sb) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 13u);
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 14u);
            }
            if (n_act1 > 0u) {
                qvk_fitq_push_t rpush;
                memset(&rpush, 0, sizeof(rpush));
                rpush.meta_bda = vk->pb_meta_bda + (uint64_t)off_csr1;
                rpush.buf0_bda = bda_ypair;
                rpush.buf1_bda = vk->pb_ygpu_bda;
                rpush.param0   = n_act1;
                vk->CmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pb_p_reduce_y_act);
                vk->CmdPushConstants(vk->cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(rpush), &rpush);
                vk->CmdDispatch(vk->cmd, QVK_DIM / 256u, n_act1, 1u);
            }
            if (prof_this_sb) {
                vk->CmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk->pb_qpool, 15u);
            }
        }

        sum_pairs  += sb_pairs;
        sum_strips += n_strips;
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

    const uint64_t t_prep = q4_now_ns();
    if (vk->EndCommandBuffer(vk->cmd) != VK_SUCCESS) goto fail_submit;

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
        /* Guardrail G6: NEVER call vkGetDeviceFaultInfoEXT! */
        if (sr == VK_ERROR_DEVICE_LOST) vk->device_lost = true;
        goto fail_submit;
    }

    vk->pb_inflight_experts    = sum_experts;
    vk->pb_inflight_pairs      = sum_pairs;
    vk->pb_inflight_subbatches = subbatch_idx;
    vk->pb_inflight_strips     = sum_strips;
    vk->pb_inflight_bytes      = sum_bytes;
    vk->pb_inflight_t0_ns      = t0;
    vk->pb_inflight_t_prep_ns  = t_prep;
    vk->pb_inflight_t_sub_ns   = q4_now_ns();
    vk->pb_inflight_hw_prof    = pb_prof_hw;
    vk->pb_inflight_hw_h1      = pb_prof_sb0_h1;
    vk->pb_has_inflight        = true;
    return 0;

fail_record:
    (void)vk->EndCommandBuffer(vk->cmd);
fail_submit:
    atomic_fetch_add_explicit(&vk->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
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
    vk->pb_prof_strips      += vk->pb_inflight_strips;
    vk->pb_prof_prep_ns     += prep_ns;
    vk->pb_prof_submit_ns   += submit_ns;
    vk->pb_prof_wait_ns     += wait_ns;
    vk->pb_prof_gpu_wall_ns += gpu_ns;

    if (vk->verbose || vk->prof_enabled) {
        const uint32_t mhz = qvk_read_gpu_mhz();
        if (mhz > vk->pb_prof_mhz_peak) vk->pb_prof_mhz_peak = mhz;
        if (mhz > 0u && vk->pb_prof_mhz_start == 0u) vk->pb_prof_mhz_start = mhz;
    }

    if (vk->pb_inflight_hw_prof && vk->pb_qpool != VK_NULL_HANDLE &&
        vk->GetQueryPoolResults && vk->timestamp_period_ns > 0.0) {
        const uint32_t n_q = vk->pb_inflight_hw_h1 ? 16u : 12u;
        uint64_t ts[QVK_PB_PROF_SLOTS];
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

    atomic_fetch_add_explicit(&vk->stat_calls,   1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_experts, vk->pb_inflight_experts, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_bytes,   vk->pb_inflight_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_ns,      dt, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_prep_ns, prep_ns + submit_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&vk->stat_gpu_ns,  gpu_ns, memory_order_relaxed);
    return 0;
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
}

static void qvk_reset_pass_b_prof_impl(void *impl) {
    q4_tier2_gpu_vk_t *vk = (q4_tier2_gpu_vk_t *)impl;
    if (!vk) return;
    vk->pb_prof_calls       = 0ULL;
    vk->pb_prof_subbatches  = 0ULL;
    vk->pb_prof_strips      = 0ULL;
    vk->pb_prof_prep_ns     = 0ULL;
    vk->pb_prof_submit_ns   = 0ULL;
    vk->pb_prof_wait_ns     = 0ULL;
    vk->pb_prof_gpu_wall_ns = 0ULL;
    memset(vk->pb_prof_hw_ns, 0, sizeof(vk->pb_prof_hw_ns));
    vk->pb_prof_hw_samples  = 0u;
    vk->pb_prof_mhz_start   = 0u;
    vk->pb_prof_mhz_peak    = 0u;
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
    qvk_wait_pass_b_impl,
    qvk_get_pass_b_prof_impl,
    qvk_reset_pass_b_prof_impl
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
    free(exts);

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

    /* Probe VK_KHR_cooperative_matrix 64x16x16 FP16xFP16->FP16 SUBGROUP shape for Pass B */
    bool coop_shape_ok = false;
    if (ext_coop && coop_f.cooperativeMatrix == VK_TRUE &&
        vk->GetPhysicalDeviceCooperativeMatrixPropertiesKHR &&
        v11.storageBuffer16BitAccess == VK_TRUE &&
        v12.shaderFloat16 == VK_TRUE &&
        v12.vulkanMemoryModel == VK_TRUE &&
        v12.vulkanMemoryModelDeviceScope == VK_TRUE) {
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
                    if (cmps[ci].MSize == 64u && cmps[ci].NSize == 16u && cmps[ci].KSize == 16u &&
                        cmps[ci].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                        cmps[ci].scope == VK_SCOPE_SUBGROUP_KHR) {
                        coop_shape_ok = true;
                        break;
                    }
                }
            }
        }
    }
    const bool want_coop = coop_shape_ok;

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
    en_v11.storageBuffer16BitAccess    = want_coop ? VK_TRUE : VK_FALSE;
    en_v12.sType                       = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en_v12.bufferDeviceAddress         = VK_TRUE;
    en_v12.timelineSemaphore           = vk->has_timeline_sem ? VK_TRUE : VK_FALSE;
    en_v12.shaderFloat16               = want_coop ? VK_TRUE : VK_FALSE;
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
    if (want_coop)         { *et = &en_v11;  et = &en_v11.pNext;  }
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
    cbai.commandBufferCount = 1u;
    if (vk->AllocateCommandBuffers(vk->dev, &cbai, &vk->cmd) != VK_SUCCESS) {
        qvk_destroy_impl(vk);
        return NULL;
    }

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
    /* Engine v1.2.0 (#939): Pass B per-stage HW timestamp pool (active only when -v or HARMONY_GPU_PROF=1) */
    if ((vk->verbose || vk->prof_enabled) && ts_avail) {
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

    if (vk->CreatePipelineCache) {
        VkPipelineCacheCreateInfo pcci;
        memset(&pcci, 0, sizeof(pcci));
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        (void)vk->CreatePipelineCache(vk->dev, &pcci, NULL, &vk->pipe_cache);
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

    /* Allocate Domain 2 (persistent mapped type[6] I/O) & Domain 3 (HPM or DEV_LOCAL scratch) */
    if (qvk_alloc_io_arena(vk) != 0 || qvk_alloc_scratch_slab(vk) != 0) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan Domain 2/3 allocation failed\n");
        qvk_destroy_impl(vk);
        return NULL;
    }

    /* Engine v1.2.0 (#916/#939): Optional Pass B CoopMat FP16 pipelines (reuses vk->scratch_buf, +0 B HPM!).
     * Graceful non-fatal fallback: if any driver fails CoopMat pipeline build, Wave-11A DP4A stays active. */
    if (want_coop &&
        vk->CreateDescriptorSetLayout && vk->DestroyDescriptorSetLayout &&
        vk->CreateDescriptorPool && vk->DestroyDescriptorPool &&
        vk->AllocateDescriptorSets && vk->UpdateDescriptorSets && vk->CmdBindDescriptorSets &&
        q4_tier2_gpu_vk_plan_pb_hpm_layout(QVK_PB_CAP_STRIPS, QVK_PB_CAP_XSLOTS, QVK_PB_CAP_HALF_PAIRS,
                                           &vk->pb_hpm_layout) == 0 &&
        vk->pb_hpm_layout.total_bytes <= vk->hpm_layout.total_bytes) {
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

            const uint32_t *pb_px_spv = vk->use_sg_rotate ? spv_vk_pb_prep_x_f16_rot       : spv_vk_pb_prep_x_f16_xor;
            const size_t    pb_px_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_prep_x_f16_rot) : sizeof(spv_vk_pb_prep_x_f16_xor);
            const uint32_t *pb_sw_spv = vk->use_sg_rotate ? spv_vk_pb_swiglu_f16_rot       : spv_vk_pb_swiglu_f16_xor;
            const size_t    pb_sw_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_swiglu_f16_rot) : sizeof(spv_vk_pb_swiglu_f16_xor);
            const uint32_t *pb_ep_spv = vk->use_sg_rotate ? spv_vk_pb_down_epi_f16_rot       : spv_vk_pb_down_epi_f16_xor;
            const size_t    pb_ep_sz  = vk->use_sg_rotate ? sizeof(spv_vk_pb_down_epi_f16_rot) : sizeof(spv_vk_pb_down_epi_f16_xor);

            pb_ok = (qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_px_spv, pb_px_sz, false, &vk->pb_p_prep_x) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pipe_layout,    spv_vk_pb_zero_f32,  sizeof(spv_vk_pb_zero_f32),  false, &vk->pb_p_zero_y) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pipe_layout,    spv_vk_pb_reduce_y_active, sizeof(spv_vk_pb_reduce_y_active), false, &vk->pb_p_reduce_y_act) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t2,   sizeof(spv_vk_pb_coop_m16_t2),   false, &vk->pb_p_coop[0][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t2p5, sizeof(spv_vk_pb_coop_m16_t2p5), false, &vk->pb_p_coop[0][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t3,   sizeof(spv_vk_pb_coop_m16_t3),   false, &vk->pb_p_coop[0][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m16_t4,   sizeof(spv_vk_pb_coop_m16_t4),   false, &vk->pb_p_coop[0][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t2,   sizeof(spv_vk_pb_coop_m32_t2),   false, &vk->pb_p_coop[1][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t2p5, sizeof(spv_vk_pb_coop_m32_t2p5), false, &vk->pb_p_coop[1][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t3,   sizeof(spv_vk_pb_coop_m32_t3),   false, &vk->pb_p_coop[1][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m32_t4,   sizeof(spv_vk_pb_coop_m32_t4),   false, &vk->pb_p_coop[1][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t2,   sizeof(spv_vk_pb_coop_m64_t2),   false, &vk->pb_p_coop[2][0]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t2p5, sizeof(spv_vk_pb_coop_m64_t2p5), false, &vk->pb_p_coop[2][1]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t3,   sizeof(spv_vk_pb_coop_m64_t3),   false, &vk->pb_p_coop[2][2]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, spv_vk_pb_coop_m64_t4,   sizeof(spv_vk_pb_coop_m64_t4),   false, &vk->pb_p_coop[2][3]) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_sw_spv, pb_sw_sz, false, &vk->pb_p_swiglu) == 0 &&
                     qvk_build_module_pipelines_layout(vk, vk->pb_pipe_layout, pb_ep_spv, pb_ep_sz, false, &vk->pb_p_down_epi) == 0);
        }
        if (pb_ok) {
            vk->has_coop_pass_b = true;
        } else {
            qvk_destroy_pass_b_pipelines(vk);
            if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: CoopMat FP16 Pass B pipelines unavailable (DP4A active)\n");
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
                     (double)vk->hpm_layout.total_bytes / (1024.0 * 1024.0));
        } else {
            snprintf(hpm_str, sizeof(hpm_str), "off");
        }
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
                vk->has_coop_pass_b ? "yes" : "no");
    }

    if (out_ops) *out_ops = &k_qvk_ops;
    return vk;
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
