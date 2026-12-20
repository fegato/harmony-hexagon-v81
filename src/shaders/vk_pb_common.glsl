// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// vk_pb_common.glsl - Shared ABI for Engine v1.2.0 Pass B Vulkan CoopMat FP16
// (C^T = W * X^T) FITQ_TILE32 MoE co-executor on Adreno 840/830.
//
// Guardrails enforced:
//   G1: ZERO unpack8 / pack32(i8/u8); pure bitfieldExtract on uint32.
//   G2: ZERO subgroupAdd / subgroupMax / subgroupMin; uniform shuffle/rotate only.
//   G3: RequiredSubgroupSize(64) + REQUIRE_FULL_SUBGROUPS_BIT on all pipelines.
//   G4: CoopMat shaders compiled strictly WITHOUT -O / spirv-opt.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

/* ---- 64-byte Push Constant ABI (shared across Pass B pipelines) ---- */
layout(push_constant) uniform QvkPbPush {
    uint64_t meta_bda;   /* @0:  Sub-array base BDA in persistent mapped d_fmeta */
    uint64_t buf0_bda;   /* @8:  Primary BDA (x_moe_bda | y_pair_bda) */
    uint64_t buf1_bda;   /* @16: Secondary BDA (y_gpu_bda) */
    uint64_t aux0_bda;   /* @24: x_meta / h_meta BDA in HPM */
    uint64_t aux1_bda;   /* @32: h_meta BDA in HPM */
    uint     param0;     /* @40: n_ktiles (GEMM) or n_xslots/n_strips */
    uint     param1;     /* @44: n_tiles_x (GEMM: 8 or 32) */
    uint     param2;     /* @48: k_elems (2048 or 512) */
    uint     param3;     /* @52: c_stride_elems (n_tiles_x * 4096) */
    uint     param4;     /* @56: task_base_idx */
    uint     param5;     /* @60: reserved */
} pc;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QvkPbU32Ro  { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QvkPbF32Ro  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer QvkPbVec2Ro  { vec2  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  writeonly buffer QvkPbVec2Wo  { vec2  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  readonly  buffer QvkPbUvec2Ro { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  writeonly buffer QvkPbUvec2Wo { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer QvkPbVec4Ro { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer QvkPbVec4Wo { vec4  v[]; };

/* ---- 32-byte Stage-0 X^T Prep Descriptor (std430 == C11 qvk_pb_xslot_desc_t) ---- */
struct QvkPbXSlotDesc {
    uint64_t insign_bda;  /* @0:  256B in_signs bitmask BDA or 0ULL */
    uint64_t tok_ids_bda; /* @8:  uint32_t tok_ids[m_cnt] BDA in d_fmeta */
    uint     m_cnt;       /* @16: active tokens in strip (1..64) */
    uint     rot_in;      /* @20: [15:0]=FWHT rot_in, [31:16]=strip_m (0->64, else 16/32/48/64) */
    uint     x_base_f16;  /* @24: FP16 elem offset (v2-FP16) or uint32 elem offset (v2-INT8) in HPM */
    uint     x_meta_off;  /* @28: vec2 index offset in HPM x_meta */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkPbXSlotDescBuf {
    QvkPbXSlotDesc v[];
};

/* ---- 32-byte Stage-1 / Stage-3 CoopMat GEMM Task (std430 == C11 qvk_pb_gemm_task_t) ---- */
struct QvkPbGemmTask {
    uint64_t tiles_bda;  /* @0:  Direct BDA to FITQ32 tiles base (128B aligned) */
    uint     x_base_f16; /* @8:  FP16 element offset of X^T (or H^T) in HPM */
    uint     c_base_f16; /* @12: FP16 element offset of C^T in HPM */
    uint     pad0;       /* @16 */
    uint     pad1;       /* @20 */
    uint     pad2;       /* @24 */
    uint     pad3;       /* @28 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkPbGemmTaskBuf {
    QvkPbGemmTask v[];
};

/* ---- 144-byte Stage-2 / Stage-4 Strip Metadata (std430 == C11 qvk_pb_strip_meta_t) ---- */
struct QvkPbStripMeta {
    uint64_t g_srow_bda;   /* @0   FP16[512] Gate row scales */
    uint64_t g_os_bda;     /* @8   64B Gate out_signs or 0ULL */
    uint64_t u_srow_bda;   /* @16  FP16[512] Up row scales */
    uint64_t u_os_bda;     /* @24  64B Up out_signs or 0ULL */
    uint64_t d_insign_bda; /* @32  64B Down in_signs or 0ULL */
    uint64_t d_srow_bda;   /* @40  FP16[2048] Down row scales */
    uint64_t d_os_bda;     /* @48  256B Down out_signs or 0ULL */
    uint64_t router_w_bda; /* @56  float[m_cnt] router weights BDA in d_fmeta */
    uint     g_cbase_f16;  /* @64  Gate C^T FP16 element offset in HPM */
    uint     u_cbase_f16;  /* @68  Up C^T FP16 element offset in HPM */
    uint     h_base_f16;   /* @72  H^T FP16 element offset in HPM */
    uint     d_cbase_f16;  /* @76  Down C^T FP16 element offset in HPM */
    uint     g_xmeta_off;  /* @80  Gate x_meta vec2 offset */
    uint     u_xmeta_off;  /* @84  Up x_meta vec2 offset */
    uint     h_meta_off;   /* @88  h_meta vec2 offset */
    uint     pair_base;    /* @92  First pair index in HPM y_pair[] */
    uint     m_cnt;        /* @96  Active tokens in strip (1..64) */
    uint     rot_packed0;  /* @100 g_rot_out | (u_rot_out << 16) */
    uint     rot_packed1;  /* @104 d_rot_in  | (d_rot_out << 16) */
    float    g_unit;       /* @108 */
    int      g_c256_eff;   /* @112 */
    float    u_unit;       /* @116 */
    int      u_c256_eff;   /* @120 */
    float    d_unit;       /* @124 */
    int      d_c256_eff;   /* @128 */
    uint     strip_m;      /* @132 Packed strip column stride (0->64, else 16/32/48/64) */
    uint     pad1;         /* @136 */
    uint     pad2;         /* @140 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkPbStripMetaBuf {
    QvkPbStripMeta v[];
};

uint pb_unpack_rot_in(uint packed) {
    return packed & 0xFFFFu;
}

uint pb_unpack_strip_m(uint packed) {
    uint sm = packed >> 16u;
    return (sm == 0u) ? 64u : sm;
}

/* ---- Exact Non-FTZ IEEE-754 Binary16 -> Binary32 ---- */
float pb_f16_to_f32_exact(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp5 = (h >> 10u) & 0x1Fu;
    uint man  = h & 0x03FFu;
    if (exp5 == 0u) {
        if (man == 0u) return uintBitsToFloat(sign);
        float mag = float(man) * uintBitsToFloat(0x33800000u);
        return (sign != 0u) ? -mag : mag;
    }
    if (exp5 == 31u) return uintBitsToFloat(sign | 0x7F800000u | (man << 13u));
    return uintBitsToFloat(sign | ((exp5 + 112u) << 23u) | (man << 13u));
}

float pb_load_srow_f32(QvkPbU32Ro srow_u32, uint row) {
    uint w = srow_u32.v[row >> 1u];
    uint h = ((row & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
    return pb_f16_to_f32_exact(h);
}

float pb_silu(float x) {
    if (x >= 0.0) return x / (1.0 + exp(-x));
    float e = exp(x);
    return x * (e / (1.0 + e));
}

/* 100% uniform Wave64 butterfly float max/sum within a single Wave64 (0 LDS, 0 barriers, G2 safe) */
#define QVK_SG_REDUCE_MAX_F32(VAL) { \
    (VAL) = max((VAL), subgroupShuffleXor((VAL), 32u)); \
    (VAL) = max((VAL), subgroupShuffleXor((VAL), 16u)); \
    (VAL) = max((VAL), subgroupShuffleXor((VAL),  8u)); \
    (VAL) = max((VAL), subgroupShuffleXor((VAL),  4u)); \
    (VAL) = max((VAL), subgroupShuffleXor((VAL),  2u)); \
    (VAL) = max((VAL), subgroupShuffleXor((VAL),  1u)); \
}

#define QVK_SG_REDUCE_SUM_F32(VAL) { \
    (VAL) += subgroupShuffleXor((VAL), 32u); \
    (VAL) += subgroupShuffleXor((VAL), 16u); \
    (VAL) += subgroupShuffleXor((VAL),  8u); \
    (VAL) += subgroupShuffleXor((VAL),  4u); \
    (VAL) += subgroupShuffleXor((VAL),  2u); \
    (VAL) += subgroupShuffleXor((VAL),  1u); \
}

#define QVK_SG_REDUCE_SUM_I32(VAL) { \
    (VAL) += subgroupShuffleXor((VAL), 32u); \
    (VAL) += subgroupShuffleXor((VAL), 16u); \
    (VAL) += subgroupShuffleXor((VAL),  8u); \
    (VAL) += subgroupShuffleXor((VAL),  4u); \
    (VAL) += subgroupShuffleXor((VAL),  2u); \
    (VAL) += subgroupShuffleXor((VAL),  1u); \
}

/* #944: Zero-LDS, Zero-Barrier Register + Wave64 FWHT(BLK_SZ) on 512 elements (vec4 pairs).
 * Lane L in 0..63 holds 8 contiguous floats (lo=8*L+0..3, hi=8*L+4..7).
 * Stages h=1,2,4 are pure vec4 register butterflies; h=8..256 use Wave64 shuffle/rotate on vec4.
 * Compact helper function keeps SPIR-V & Adreno SP I-cache tiny (non-CoopMat shaders only). */
#if defined(QVK_USE_ROTATE) && (QVK_USE_ROTATE == 1)
#define QVK_FWHT_SG_STEP_V4(V, LANE, H) { \
    vec4 _peer = subgroupClusteredRotate((V), (H), ((H) << 1u)); \
    (V) = (((LANE) & (H)) == 0u) ? ((V) + _peer) : (_peer - (V)); \
}
#else
#define QVK_FWHT_SG_STEP_V4(V, LANE, H) { \
    vec4 _peer = subgroupShuffleXor((V), (H)); \
    (V) = (((LANE) & (H)) == 0u) ? ((V) + _peer) : (_peer - (V)); \
}
#endif

void pb_fwht_reg8(inout vec4 lo, inout vec4 hi, uint blk_sz, uint lane) {
    if (blk_sz <= 1u || blk_sz > 512u) return;
    if (blk_sz >= 2u) {
        lo = vec4(lo.x + lo.y, lo.x - lo.y, lo.z + lo.w, lo.z - lo.w);
        hi = vec4(hi.x + hi.y, hi.x - hi.y, hi.z + hi.w, hi.z - hi.w);
    }
    if (blk_sz >= 4u) {
        lo = vec4(lo.xy + lo.zw, lo.xy - lo.zw);
        hi = vec4(hi.xy + hi.zw, hi.xy - hi.zw);
    }
    if (blk_sz >= 8u) {
        vec4 t = lo + hi;
        hi = lo - hi;
        lo = t;
    }
    if (blk_sz >= 16u)  { QVK_FWHT_SG_STEP_V4(lo, lane,  1u) QVK_FWHT_SG_STEP_V4(hi, lane,  1u) }
    if (blk_sz >= 32u)  { QVK_FWHT_SG_STEP_V4(lo, lane,  2u) QVK_FWHT_SG_STEP_V4(hi, lane,  2u) }
    if (blk_sz >= 64u)  { QVK_FWHT_SG_STEP_V4(lo, lane,  4u) QVK_FWHT_SG_STEP_V4(hi, lane,  4u) }
    if (blk_sz >= 128u) { QVK_FWHT_SG_STEP_V4(lo, lane,  8u) QVK_FWHT_SG_STEP_V4(hi, lane,  8u) }
    if (blk_sz >= 256u) { QVK_FWHT_SG_STEP_V4(lo, lane, 16u) QVK_FWHT_SG_STEP_V4(hi, lane, 16u) }
    if (blk_sz >= 512u) { QVK_FWHT_SG_STEP_V4(lo, lane, 32u) QVK_FWHT_SG_STEP_V4(hi, lane, 32u) }
    const float inv = (blk_sz == 512u) ? 0.04419417382415922
                    : ((blk_sz == 128u) ? 0.08838834764831845
                    : (1.0 / sqrt(float(blk_sz))));
    lo *= inv;
    hi *= inv;
}

vec4 pb_apply_sign4(vec4 v, uint bits4) {
    uvec4 s = uvec4((bits4 & 1u) << 31u, (bits4 & 2u) << 30u,
                    (bits4 & 4u) << 29u, (bits4 & 8u) << 28u);
    return uintBitsToFloat(floatBitsToUint(v) ^ s);
}

vec4 pb_silu4(vec4 v) {
    return vec4(pb_silu(v.x), pb_silu(v.y), pb_silu(v.z), pb_silu(v.w));
}

/* 100% uniform Wave64 butterfly float sum across 2 subgroups (128 threads, G2 safe) */
#define QVK_WG_REDUCE_SUM_F32(VAL, SG_ID, LANE, SG_ARR, OUT_VAR) { \
    float _s = (VAL); \
    _s += subgroupShuffleXor(_s, 32u); \
    _s += subgroupShuffleXor(_s, 16u); \
    _s += subgroupShuffleXor(_s, 8u); \
    _s += subgroupShuffleXor(_s, 4u); \
    _s += subgroupShuffleXor(_s, 2u); \
    _s += subgroupShuffleXor(_s, 1u); \
    if ((LANE) == 0u) (SG_ARR)[(SG_ID)] = _s; \
    memoryBarrierShared(); \
    barrier(); \
    (OUT_VAR) = (SG_ARR)[0] + (SG_ARR)[1]; \
}
