// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Harmony Contributors
//
// vk_fitq_gemm_macros.glsl — Pure-SSA, 1 KiB double-buffered halo[2][4][32]
// FITQ_TILE32 inner loops for ALL 4 codes (t2, t2p5, t3, t4), NT in {1..4}.
// Zero epilogue/FWHT/srow inside GEMM loop; zero dummy do-while loops; <= 44 GPRs; 0 spills!

/* CRITICAL SIGN DISCIPLINE: cast BOTH operands to int() -> signed OpSDotAccSatKHR! */
int fq_dot4_ss(uint w_u32, uint a_u32, int acc) {
    return dotPacked4x8AccSatEXT(int(w_u32), int(a_u32), acc);
}

#define FQ_DOT4_ROW(W0, W1, W2, W3, ACC0, ACC1, ACC2, ACC3) { \
    ACC0 = fq_dot4_ss((W0), a0.x, ACC0); \
    ACC0 = fq_dot4_ss((W1), a0.y, ACC0); \
    ACC0 = fq_dot4_ss((W2), a0.z, ACC0); \
    ACC0 = fq_dot4_ss((W3), a0.w, ACC0); \
    if (NT > 1u) { \
        ACC1 = fq_dot4_ss((W0), a1.x, ACC1); \
        ACC1 = fq_dot4_ss((W1), a1.y, ACC1); \
        ACC1 = fq_dot4_ss((W2), a1.z, ACC1); \
        ACC1 = fq_dot4_ss((W3), a1.w, ACC1); \
    } \
    if (NT > 2u) { \
        ACC2 = fq_dot4_ss((W0), a2.x, ACC2); \
        ACC2 = fq_dot4_ss((W1), a2.y, ACC2); \
        ACC2 = fq_dot4_ss((W2), a2.z, ACC2); \
        ACC2 = fq_dot4_ss((W3), a2.w, ACC2); \
    } \
    if (NT > 3u) { \
        ACC3 = fq_dot4_ss((W0), a3.x, ACC3); \
        ACC3 = fq_dot4_ss((W1), a3.y, ACC3); \
        ACC3 = fq_dot4_ss((W2), a3.z, ACC3); \
        ACC3 = fq_dot4_ss((W3), a3.w, ACC3); \
    } \
}

#define FQ_SYAV_ROW(V0A,V0B,B0, V1A,V1B,B1, V2A,V2B,B2, V3A,V3B,B3, ACC0, ACC1, ACC2, ACC3) { \
    uint _w0 = fq_syav_s8(FQ_WIN32((V0A), (V0B), (B0)), 0x229C08B7u); \
    uint _w1 = fq_syav_s8(FQ_WIN32((V1A), (V1B), (B1)), 0x1721C301u); \
    uint _w2 = fq_syav_s8(FQ_WIN32((V2A), (V2B), (B2)), 0x1CBE79B1u); \
    uint _w3 = fq_syav_s8(FQ_WIN32((V3A), (V3B), (B3)), 0xEF93FDEDu); \
    FQ_DOT4_ROW(_w0, _w1, _w2, _w3, ACC0, ACC1, ACC2, ACC3) \
}

#define FQ_SYAV_ROW_Z3(V0A,V0B,B0, V1A,V1B,B1, V2A,V2B,B2, V3, ACC0, ACC1, ACC2, ACC3) { \
    uint _w0 = fq_syav_s8(FQ_WIN32((V0A), (V0B), (B0)), 0x229C08B7u); \
    uint _w1 = fq_syav_s8(FQ_WIN32((V1A), (V1B), (B1)), 0x1721C301u); \
    uint _w2 = fq_syav_s8(FQ_WIN32((V2A), (V2B), (B2)), 0x1CBE79B1u); \
    uint _w3 = fq_syav_s8((V3),                         0xEF93FDEDu); \
    FQ_DOT4_ROW(_w0, _w1, _w2, _w3, ACC0, ACC1, ACC2, ACC3) \
}

#define FQ_T4_ROW(WP, WC, FW, ACC0, ACC1, ACC2, ACC3) { \
    uint _w0 = fq_t4_s8(FQ_WIN32((WP), (WC),  8u), 0xA4B0A0D3u, 0xCA260199u, (FW)); \
    uint _w1 = fq_t4_s8(FQ_WIN32((WP), (WC), 16u), 0x56A38BFBu, 0xE0A3BAE7u, (FW) >> 2u); \
    uint _w2 = fq_t4_s8(FQ_WIN32((WP), (WC), 24u), 0x67BC822Du, 0x30541CA5u, (FW) >> 4u); \
    uint _w3 = fq_t4_s8((WC),                      0xED744423u, 0x6764AA37u, (FW) >> 6u); \
    FQ_DOT4_ROW(_w0, _w1, _w2, _w3, ACC0, ACC1, ACC2, ACC3) \
}

#define FQ_LOAD_A_NT(XQ_V4, KT) \
    uvec4 a0 = (XQ_V4).v[xoff0 + (KT)]; \
    uvec4 a1 = (NT > 1u) ? (XQ_V4).v[xoff1 + (KT)] : uvec4(0u); \
    uvec4 a2 = (NT > 2u) ? (XQ_V4).v[xoff2 + (KT)] : uvec4(0u); \
    uvec4 a3 = (NT > 3u) ? (XQ_V4).v[xoff3 + (KT)] : uvec4(0u);

/* ---- Code 0: t2 (W = 16 u32/lane, tile_stride = 512 u32, 1 barrier/kt!) ---- */
#define FQ_LOOP_T2(TILES, XQ_V4, N_KT) { \
    for (uint kt = 0u; kt < (N_KT); kt++) { \
        const uint kb = kt * 512u; \
        const uint p  = kt & 1u; \
        uint w_last = (TILES).v[kb + (r0 + 3u) * 32u + lid]; \
        halo[p][ty][lid] = w_last; \
        memoryBarrierShared(); \
        barrier(); \
        uint wp = halo[p][(ty + 3u) & 3u][lid]; \
        FQ_LOAD_A_NT(XQ_V4, kt) \
        uint wc = (TILES).v[kb + (r0 + 0u) * 32u + lid]; \
        FQ_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, acc0_0, acc0_1, acc0_2, acc0_3) \
        wp = wc; \
        wc = (TILES).v[kb + (r0 + 1u) * 32u + lid]; \
        FQ_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, acc1_0, acc1_1, acc1_2, acc1_3) \
        wp = wc; \
        wc = (TILES).v[kb + (r0 + 2u) * 32u + lid]; \
        FQ_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, acc2_0, acc2_1, acc2_2, acc2_3) \
        wp = wc; \
        FQ_SYAV_ROW_Z3(wp, w_last, 8u, wp, w_last, 16u, wp, w_last, 24u, w_last, acc3_0, acc3_1, acc3_2, acc3_3) \
    } \
}

/* ---- Code 1: t2p5 (W = 20 u32/lane, tile_stride = 640 u32, 1 barrier/kt!) ---- */
#define FQ_LOOP_T2P5(TILES, XQ_V4, N_KT) { \
    const uint b = ty * 5u; \
    for (uint kt = 0u; kt < (N_KT); kt++) { \
        const uint kb = kt * 640u; \
        const uint p  = kt & 1u; \
        uint w4 = (TILES).v[kb + (b + 4u) * 32u + lid]; \
        halo[p][ty][lid] = w4; \
        memoryBarrierShared(); \
        barrier(); \
        uint wm1 = halo[p][(ty + 3u) & 3u][lid]; \
        FQ_LOAD_A_NT(XQ_V4, kt) \
        uint w0 = (TILES).v[kb + (b + 0u) * 32u + lid]; \
        uint w1 = (TILES).v[kb + (b + 1u) * 32u + lid]; \
        FQ_SYAV_ROW(wm1, w0, 10u, wm1, w0, 20u, wm1, w0, 30u, w0, w1,  8u, acc0_0, acc0_1, acc0_2, acc0_3) \
        uint w2 = (TILES).v[kb + (b + 2u) * 32u + lid]; \
        FQ_SYAV_ROW(w0,  w1, 18u, w0,  w1, 28u, w1,  w2,  6u, w1, w2, 16u, acc1_0, acc1_1, acc1_2, acc1_3) \
        uint w3 = (TILES).v[kb + (b + 3u) * 32u + lid]; \
        FQ_SYAV_ROW(w1,  w2, 26u, w2,  w3,  4u, w2,  w3, 14u, w2, w3, 24u, acc2_0, acc2_1, acc2_2, acc2_3) \
        FQ_SYAV_ROW_Z3(w3, w4, 2u, w3, w4, 12u, w3, w4, 22u, w4,           acc3_0, acc3_1, acc3_2, acc3_3) \
    } \
}

/* ---- Code 2: t3 (W = 24 u32/lane, tile_stride = 768 u32, 1 barrier/kt!) ---- */
#define FQ_LOOP_T3(TILES, XQ_V4, N_KT) { \
    const uint b = ty * 6u; \
    for (uint kt = 0u; kt < (N_KT); kt++) { \
        const uint kb = kt * 768u; \
        const uint p  = kt & 1u; \
        uint w5 = (TILES).v[kb + (b + 5u) * 32u + lid]; \
        halo[p][ty][lid] = w5; \
        memoryBarrierShared(); \
        barrier(); \
        uint wm1 = halo[p][(ty + 3u) & 3u][lid]; \
        FQ_LOAD_A_NT(XQ_V4, kt) \
        uint w0 = (TILES).v[kb + (b + 0u) * 32u + lid]; \
        uint w1 = (TILES).v[kb + (b + 1u) * 32u + lid]; \
        FQ_SYAV_ROW(wm1, w0, 12u, wm1, w0, 24u, w0, w1,  4u, w0, w1, 16u, acc0_0, acc0_1, acc0_2, acc0_3) \
        uint w2 = (TILES).v[kb + (b + 2u) * 32u + lid]; \
        FQ_SYAV_ROW_Z3(w0, w1, 28u, w1, w2, 8u, w1, w2, 20u, w2,          acc1_0, acc1_1, acc1_2, acc1_3) \
        uint w3 = (TILES).v[kb + (b + 3u) * 32u + lid]; \
        uint w4 = (TILES).v[kb + (b + 4u) * 32u + lid]; \
        FQ_SYAV_ROW(w2,  w3, 12u, w2,  w3, 24u, w3, w4,  4u, w3, w4, 16u, acc2_0, acc2_1, acc2_2, acc2_3) \
        FQ_SYAV_ROW_Z3(w3, w4, 28u, w4, w5, 8u, w4, w5, 20u, w5,          acc3_0, acc3_1, acc3_2, acc3_3) \
    } \
}

/* ---- Code 3: t4 (W = 32 u32/lane: 16 coarse + 16 fine, tile_stride = 1024 u32, 1 barrier/kt!) ---- */
#define FQ_LOOP_T4(TILES, XQ_V4, N_KT) { \
    for (uint kt = 0u; kt < (N_KT); kt++) { \
        const uint kb = kt * 1024u; \
        const uint p  = kt & 1u; \
        uint w_last = (TILES).v[kb + (r0 + 3u) * 32u + lid]; \
        halo[p][ty][lid] = w_last; \
        memoryBarrierShared(); \
        barrier(); \
        uint wp = halo[p][(ty + 3u) & 3u][lid]; \
        FQ_LOAD_A_NT(XQ_V4, kt) \
        uint wc = (TILES).v[kb + (r0 + 0u) * 32u + lid]; \
        uint fw = (TILES).v[kb + (16u + r0 + 0u) * 32u + lid]; \
        FQ_T4_ROW(wp, wc, fw, acc0_0, acc0_1, acc0_2, acc0_3) \
        wp = wc; \
        wc = (TILES).v[kb + (r0 + 1u) * 32u + lid]; \
        fw = (TILES).v[kb + (16u + r0 + 1u) * 32u + lid]; \
        FQ_T4_ROW(wp, wc, fw, acc1_0, acc1_1, acc1_2, acc1_3) \
        wp = wc; \
        wc = (TILES).v[kb + (r0 + 2u) * 32u + lid]; \
        fw = (TILES).v[kb + (16u + r0 + 2u) * 32u + lid]; \
        FQ_T4_ROW(wp, wc, fw, acc2_0, acc2_1, acc2_2, acc2_3) \
        wp = wc; \
        fw = (TILES).v[kb + (16u + r0 + 3u) * 32u + lid]; \
        FQ_T4_ROW(wp, w_last, fw, acc3_0, acc3_1, acc3_2, acc3_3) \
    } \
}
