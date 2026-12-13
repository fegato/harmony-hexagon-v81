// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// vk_fitq_common.glsl — Shared Vulkan 1.4 / SPIR-V 1.6 BDA ABI, FITQ_TILE32
// integer-dot codecs (t2, t2p5, t3, t4), and Adreno 830/840 safe subgroup helpers.
//
// Mandatory Stock Adreno 830/840 Driver Guardrails enforced across all shaders:
//   G1 (llama.cpp#30821): ZERO 8-bit vector pack/unpack intrinsics anywhere.
//   G2 (ggml-vulkan:5288): ZERO subgroup reduction intrinsics; explicit uniform shuffle/rotate butterflies.
//   G3 (iree#25248): Pipeline enforces requiredSubgroupSize=64 + REQUIRE_FULL_SUBGROUPS_BIT.
//   G5 (ggml-vulkan:1344): Pure-SSA scalar accumulators via specialization constant NT=1..4.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

/* ---- 64-byte Push Constant ABI (shared across ALL 36 pipelines, setLayoutCount = 0) ---- */
layout(push_constant) uniform QvkFitqPush {
    uint64_t meta_bda;   /* @0:  Sub-array base BDA in persistent type[6] d_fmeta */
    uint64_t buf0_bda;   /* @8:  Primary input BDA */
    uint64_t buf1_bda;   /* @16: Primary output BDA */
    uint64_t aux0_bda;   /* @24: Secondary BDA 0 (d_fxsc | d_fhsc) */
    uint64_t aux1_bda;   /* @32: Secondary BDA 1 (d_fxsum | d_fhsum) */
    uint64_t aux2_bda;   /* @40: Secondary BDA 2 (Stage-2 d_fhsc) */
    uint64_t aux3_bda;   /* @48: Secondary BDA 3 (Stage-2 d_fhsum) */
    uint     param0;     /* @56: batch_k (Stage-4) or n_tasks */
    uint     param1;     /* @60: accum_mode (Stage-4: 0=store, 1=add) */
} pc;

/* ---- Core 32-bit / 128-bit BDA Buffer Reference Types (0 8-bit/16-bit storage ext req!) ---- */
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QvkU32Ro   { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer QvkU32Wo   { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QvkI32Ro   { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer QvkI32Wo   { int   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QvkF32Ro   { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer QvkF32Wo   { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)            buffer QvkF32Rw   { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer QvkUVec4Ro { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) writeonly buffer QvkVec4Wo  { vec4  v[]; };

/* ---- Naturally-Aligned Metadata Structs (identical offsets in std430 and C11) ---- */
struct QvkQuantXDesc {
    uint64_t insign_bda; /* @0:  256B in_signs bitmask BDA or 0ULL */
    uint     tok;        /* @8:  Batch token index 0..batch_k-1 */
    uint     rot_in;     /* @12: FWHT block size (<= 1 off, 2..512 power of 2) */
    uint     flags;      /* @16: bit0 = has_insign */
    uint     pad0;       /* @20 */
    uint     pad1;       /* @24 */
    uint     pad2;       /* @28 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkQuantXDescBuf {
    QvkQuantXDesc v[];
};

struct QvkGuTask {
    uint64_t tiles_bda;  /* @0:  Direct BDA to FITQ32 tiles base (128B aligned) */
    uint     pair_base;  /* @8:  First (expert, token) pair index */
    uint     meta;       /* @12: [1:0]=code_id, [3:2]=nt-1, [4]=is_up */
    uint     x_slot0;    /* @16 */
    uint     x_slot1;    /* @20 */
    uint     x_slot2;    /* @24 */
    uint     x_slot3;    /* @28 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkGuTaskBuf {
    QvkGuTask v[];
};

struct QvkDownTask {
    uint64_t tiles_bda;  /* @0:  Direct BDA to FITQ32 Down tiles base (128B aligned) */
    uint     pair_base;  /* @8:  First pair index */
    uint     meta;       /* @12: [1:0]=code_id, [3:2]=nt-1 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkDownTaskBuf {
    QvkDownTask v[];
};

struct QvkPairMeta {
    uint64_t g_srow_bda;   /* @0   FP16[512] Gate row scales */
    uint64_t g_os_bda;     /* @8   64B Gate out_signs or 0ULL */
    uint64_t u_srow_bda;   /* @16  FP16[512] Up row scales */
    uint64_t u_os_bda;     /* @24  64B Up out_signs or 0ULL */
    uint64_t d_insign_bda; /* @32  64B Down in_signs or 0ULL */
    uint64_t d_srow_bda;   /* @40  FP16[2048] Down row scales */
    uint64_t d_os_bda;     /* @48  256B Down out_signs or 0ULL */
    uint     g_xslot;      /* @56 */
    uint     u_xslot;      /* @60 */
    float    g_unit;       /* @64 */
    int      g_c256_eff;   /* @68: code==T4 ? c256 : c256 - 32768 */
    float    u_unit;       /* @72 */
    int      u_c256_eff;   /* @76 */
    float    d_unit;       /* @80 */
    int      d_c256_eff;   /* @84 */
    float    router_w;     /* @88 */
    uint     rot_packed0;  /* @92: g_rot_out | (u_rot_out << 16) */
    uint     rot_packed1;  /* @96: d_rot_in  | (d_rot_out << 16) */
    uint     flags;        /* @100: [1:0]=g_code, [3:2]=u_code, [5:4]=d_code */
    uint     pad0;         /* @104 */
    uint     pad1;         /* @108 */
    uint     pad2;         /* @112 */
    uint     pad3;         /* @116 */
    uint     pad4;         /* @120 */
    uint     pad5;         /* @124 */
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer QvkPairMetaBuf {
    QvkPairMeta v[];
};

/* ---- Exact Non-FTZ IEEE-754 Binary16 -> Binary32 (preserves all 2,046 subnormals!) ---- */
float fq_f16_to_f32_exact(uint h) {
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

float fq_load_srow_f32(QvkU32Ro srow_u32, uint row) {
    uint w = srow_u32.v[row >> 1u];
    uint h = ((row & 1u) == 0u) ? (w & 0xFFFFu) : (w >> 16u);
    return fq_f16_to_f32_exact(h);
}

float fq_silu(float x) {
    if (x >= 0.0) return x / (1.0 + exp(-x));
    float e = exp(x);
    return x * (e / (1.0 + e));
}

/* ---- FITQ_TILE32 Codecs (bit-exact to hw_quant/v4/fitq_ref.h) ---- */
#define FQ_WIN32(W0, W1, BO) (((W0) << (BO)) | ((W1) >> (32u - (BO))))

uint fq_syav_s8(uint x, uint k) {
    uint r1 = x * k;
    uint y  = r1 & 0x87878787u;
    return (r1 + y + (y << 4u)) ^ 0x80808080u;
}

uint fq_t4_s8(uint x, uint k0, uint k1, uint fw_shift) {
    uint A = x * k0;
    uint B = x * k1;
    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
    return c + ((fw_shift & 0x03030303u) << 2u);
}
