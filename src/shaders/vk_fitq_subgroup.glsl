// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// vk_fitq_subgroup.glsl — Adreno 830/840 safe Wave64 subgroup FWHT & uniform
// butterfly reductions (Guardrails G2 & G3: explicit uniform shuffle/rotate only).

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#if defined(QVK_USE_ROTATE) && (QVK_USE_ROTATE == 1)
#extension GL_KHR_shader_subgroup_rotate : require
#define QVK_FWHT_SG_STEP(V, LANE, H) { \
    float _peer = subgroupClusteredRotate((V), (H), ((H) << 1u)); \
    (V) = (((LANE) & (H)) == 0u) ? ((V) + _peer) : (_peer - (V)); \
}
#else
#define QVK_FWHT_SG_STEP(V, LANE, H) { \
    float _peer = subgroupShuffleXor((V), (H)); \
    (V) = (((LANE) & (H)) == 0u) ? ((V) + _peer) : (_peer - (V)); \
}
#endif

/* Hybrid Subgroup-64 + Outer-LDS FWHT on shared float ARR[N_ELEMS] (N_ELEMS in {512, 2048}).
 * Requires local_size = {128, 1, 1} with requiredSubgroupSize = 64 (2 full Wave64 subgroups).
 * BLK_SZ MUST be workgroup-uniform! Zero barriers for stages h = 1..32; only 1..3 LDS barriers for h >= 64. */
#define QVK_FWHT_F32(ARR, N_ELEMS, BLK_SZ, TID, LANE) { \
    if ((BLK_SZ) > 1u && (BLK_SZ) <= 512u) { \
        const float _inv = ((BLK_SZ) == 512u) ? 0.04419417382415922 \
                         : (((BLK_SZ) == 128u) ? 0.08838834764831845 \
                         : (1.0 / sqrt(float(BLK_SZ)))); \
        for (uint _base = 0u; _base < (N_ELEMS); _base += 128u) { \
            float _v = (ARR)[_base + (TID)]; \
            if ((BLK_SZ) >= 2u)  QVK_FWHT_SG_STEP(_v, (LANE), 1u) \
            if ((BLK_SZ) >= 4u)  QVK_FWHT_SG_STEP(_v, (LANE), 2u) \
            if ((BLK_SZ) >= 8u)  QVK_FWHT_SG_STEP(_v, (LANE), 4u) \
            if ((BLK_SZ) >= 16u) QVK_FWHT_SG_STEP(_v, (LANE), 8u) \
            if ((BLK_SZ) >= 32u) QVK_FWHT_SG_STEP(_v, (LANE), 16u) \
            if ((BLK_SZ) >= 64u) QVK_FWHT_SG_STEP(_v, (LANE), 32u) \
            if ((BLK_SZ) <= 64u) _v *= _inv; \
            (ARR)[_base + (TID)] = _v; \
        } \
        memoryBarrierShared(); \
        barrier(); \
        if ((BLK_SZ) > 64u) { \
            const uint _hb       = (BLK_SZ) >> 1u; \
            const uint _hb_mask  = _hb - 1u; \
            const uint _hb_shift = uint(findMSB(_hb)); \
            const uint _blk_sh   = _hb_shift + 1u; \
            const uint _npairs   = (N_ELEMS) >> 1u; \
            for (uint _h = 64u; _h < (BLK_SZ); _h <<= 1u) { \
                const uint _hm = _h - 1u; \
                for (uint _p = (TID); _p < _npairs; _p += 128u) { \
                    const uint _blk = _p >> _hb_shift; \
                    const uint _k   = _p & _hb_mask; \
                    const uint _bi  = (_blk << _blk_sh) + ((_k & ~_hm) << 1u) + (_k & _hm); \
                    float _u = (ARR)[_bi]; \
                    float _w = (ARR)[_bi + _h]; \
                    (ARR)[_bi]      = _u + _w; \
                    (ARR)[_bi + _h] = _u - _w; \
                } \
                memoryBarrierShared(); \
                barrier(); \
            } \
            for (uint _i = (TID); _i < (N_ELEMS); _i += 128u) (ARR)[_i] *= _inv; \
            memoryBarrierShared(); \
            barrier(); \
        } \
    } \
}

/* 100% uniform Wave64 butterfly max across 2 subgroups (128 threads, explicit xor only) */
#define QVK_WG_REDUCE_MAX_F32(VAL, SG_ID, LANE, SG_ARR, OUT_VAR) { \
    float _m = (VAL); \
    _m = max(_m, subgroupShuffleXor(_m, 32u)); \
    _m = max(_m, subgroupShuffleXor(_m, 16u)); \
    _m = max(_m, subgroupShuffleXor(_m, 8u)); \
    _m = max(_m, subgroupShuffleXor(_m, 4u)); \
    _m = max(_m, subgroupShuffleXor(_m, 2u)); \
    _m = max(_m, subgroupShuffleXor(_m, 1u)); \
    if ((LANE) == 0u) (SG_ARR)[(SG_ID)] = _m; \
    memoryBarrierShared(); \
    barrier(); \
    (OUT_VAR) = max((SG_ARR)[0], (SG_ARR)[1]); \
}

/* 100% uniform Wave64 butterfly int32 sum across 2 subgroups (explicit xor only) */
#define QVK_WG_REDUCE_SUM_I32(VAL, SG_ID, LANE, SG_ARR, OUT_VAR) { \
    int _s = (VAL); \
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
