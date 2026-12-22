// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// vk_qsa_common.glsl - Shared ABI & Adreno 840-safe helpers for EG-B11
// (llama.cpp#34784) VK_QCOM_tile_memory_heap On-Chip GMEM QSA FlashAttention.
//
// Qwen4-35B-A3B QSA geometry:
//   H_q = 16, H_kv = 2 (GQA 8:1), D = 256, scale = 0.0625 (1/sqrt(256))
//   Supported KV formats: Q4_KV_FMT_FP16 (0) & Q4_KV_FMT_K8V4_G64 (3)
//
// Adreno 830/840 Guardrails enforced:
//   G1: ZERO unpack8 / pack32(i8/u8) / Int8 storage; pure bitfieldExtract on uint32.
//   G2: ZERO subgroupAdd / subgroupMax / subgroupMin; explicit Wave64 shuffleXor only.
//   G3: RequiredSubgroupSize(64) + REQUIRE_FULL_SUBGROUPS_BIT on all 4 pipelines.
//   G4: Validated via Khronos glslang --spirv-val + --spirv-dis audit.

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

const uint QSA_HEADS_Q  = 16u;
const uint QSA_HEADS_KV = 2u;
const uint QSA_GQA      = 8u;
const uint QSA_HEAD_DIM = 256u;
const uint QSA_KV_FP16  = 0u;
const uint QSA_KV_K8V4  = 3u;

const uint QSA_FLAG_CAUSAL   = 1u;
const uint QSA_FLAG_IS_FIRST = 2u;
const uint QSA_FLAG_IS_LAST  = 4u;
const uint QSA_FLAG_VCENTER  = 8u;

/* ---- 96-byte Push Constant ABI (std430 == C11 qvk_qsa_push_t, <= 128 B core min) ---- */
layout(push_constant) uniform QvkQsaPush {
    uint64_t q_bda;       /* @0:  Q[M, 16, 256] FP32 */
    uint64_t k_bda;       /* @8:  Raw K cache (FP16 or K8V4 packed u32) */
    uint64_t v_bda;       /* @16: Raw V cache (FP16 or K8V4 packed u32) */
    uint64_t s_bda;       /* @24: K8V4 FP16 scales [N_kv, 16] packed u32 (or 0) */
    uint64_t vc_bda;      /* @32: Optional v_center[512] FP32 (or 0) */
    uint64_t tile_bda;    /* @40: On-chip VK_QCOM_tile_memory_heap (or DEV_LOCAL) slab */
    uint64_t o_bda;       /* @48: O[M, 16, 256] FP32 */
    uint     m_tokens;    /* @56: Query batch M (1..2048+) */
    uint     n_kv;        /* @60: Total KV length (or active chunk count) */
    uint     pos_start;   /* @64: Logical sequence position of query m=0 */
    uint     kv_off;      /* @68: Chunk start token offset in KV cache */
    uint     kv_cnt;      /* @72: Chunk token count (prefill) or n_splits (splitkv) */
    uint     kv_fmt;      /* @76: 0=FP16, 3=K8V4_G64 */
    uint     flags;       /* @80: causal | is_first | is_last | vcenter */
    uint     aux_off_u32; /* @84: uint32 offset of ml_state / ml_part inside tile_bda */
    float    attn_scale;  /* @88: 1.0 / sqrt(256.0) = 0.0625 */
    uint     tile_stride; /* @92: Tile KV token stride (prefill) or 0 */
} pc;

layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QsaU32Ro  { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  writeonly buffer QsaU32Wo  { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  readonly  buffer QsaF32Ro  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4)  buffer           QsaF32Rw  { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8)  buffer           QsaVec2Rw { vec2  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly  buffer QsaVec4Ro { vec4  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer           QsaVec4Rw { vec4  v[]; };

/* 100% Guardrail-G2-safe Wave64 butterfly float sum (zero OpGroupNonUniformFAdd) */
float qsa_sg64_sum(float v) {
    v += subgroupShuffleXor(v, 32u);
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

/* Exact Non-FTZ IEEE-754 Binary16 -> Binary32 (preserves subnormal K8V4 scales on Adreno!) */
float qsa_f16_to_f32_exact(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp5 = (h >> 10u) & 0x1Fu;
    uint man  = h & 0x03FFu;
    if (exp5 == 0u) {
        if (man == 0u) return uintBitsToFloat(sign);
        float mag = float(man) * uintBitsToFloat(0x33800000u);
        return (sign != 0u) ? -mag : mag;
    }
    if (exp5 == 31u) {
        return uintBitsToFloat(sign | 0x7F800000u | (man << 13u));
    }
    return uintBitsToFloat(sign | ((exp5 + 112u) << 23u) | (man << 13u));
}

/* Dequantize a pair of dims (d0 = 2*pair, d1 = d0 + 1) from raw K & V cache.
 * Exact 1:1 match with dsp/qsa_attn.c (Q4_KV_FMT_FP16 and Q4_KV_FMT_K8V4_G64).
 * Zero 8-bit storage or unpack8 intrinsics (Guardrail G1). */
void qsa_load_kv_pair(uint tok_idx, uint kh, uint pair_idx, out vec2 k_pair, out vec2 v_pair) {
    QsaU32Ro k_buf = QsaU32Ro(pc.k_bda);
    QsaU32Ro v_buf = QsaU32Ro(pc.v_bda);
    if (pc.kv_fmt == QSA_KV_FP16) {
        const uint woff = tok_idx * 256u + kh * 128u + pair_idx;
        k_pair = unpackHalf2x16(k_buf.v[woff]);
        v_pair = unpackHalf2x16(v_buf.v[woff]);
    } else {
        /* Q4_KV_FMT_K8V4_G64: K=INT8 g=64 (512 B/tok), V=INT4 mid-riser g=64 (256 B/tok),
         * scales=FP16[16] (32 B/tok: [0..7]=K, [8..15]=V). */
        const uint d0   = pair_idx * 2u;
        const uint grp  = d0 >> 6u; /* 0..3 */
        QsaU32Ro s_buf  = QsaU32Ro(pc.s_bda);
        const uint ks_w = s_buf.v[tok_idx * 8u + kh * 2u + (grp >> 1u)];
        const uint vs_w = s_buf.v[tok_idx * 8u + 4u + kh * 2u + (grp >> 1u)];
        const uint ks_h = ((grp & 1u) == 0u) ? (ks_w & 0xFFFFu) : (ks_w >> 16u);
        const uint vs_h = ((grp & 1u) == 0u) ? (vs_w & 0xFFFFu) : (vs_w >> 16u);
        const float sk      = qsa_f16_to_f32_exact(ks_h);
        const float sv_half = 0.5 * qsa_f16_to_f32_exact(vs_h);

        /* K8: 4 signed int8s packed per uint32 */
        const uint kw  = k_buf.v[tok_idx * 128u + kh * 64u + (pair_idx >> 1u)];
        const int  ksh = int((pair_idx & 1u) * 16u);
        const float k0 = float(bitfieldExtract(int(kw), ksh,      8)) * sk;
        const float k1 = float(bitfieldExtract(int(kw), ksh + 8,  8)) * sk;
        k_pair = vec2(k0, k1);

        /* V4: 8 unsigned nibbles per uint32 -> mid-riser (2*q - 15) * (s/2) + v_center */
        const uint vw  = v_buf.v[tok_idx * 64u + kh * 32u + (pair_idx >> 2u)];
        const int  vsh = int((pair_idx & 3u) * 8);
        const int  q0  = int(bitfieldExtract(vw, vsh,     4));
        const int  q1  = int(bitfieldExtract(vw, vsh + 4, 4));
        float vc0 = 0.0;
        float vc1 = 0.0;
        if ((pc.flags & QSA_FLAG_VCENTER) != 0u && pc.vc_bda != 0ul) {
            QsaF32Ro vc_buf = QsaF32Ro(pc.vc_bda);
            const uint voff = kh * 256u + d0;
            vc0 = vc_buf.v[voff];
            vc1 = vc_buf.v[voff + 1u];
        }
        v_pair = vec2(float(2 * q0 - 15) * sv_half + vc0,
                      float(2 * q1 - 15) * sv_half + vc1);
    }
}
