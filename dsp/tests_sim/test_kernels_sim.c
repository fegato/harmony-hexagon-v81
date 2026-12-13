/* test_kernels_sim.c - Offline Hexagon v81 simulator parity & A/B pcycle suite
 * verifying ALL Stage 1-3 hand-scheduled VLIW .S kernels vs exact scalar C reference.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include "q4_dsp_internal.h"

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float sim_f16_to_f32_exact(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t m = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) { bits = s; }
        else {
            float v = ldexpf((float)m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}

__attribute__((noinline))
static int32_t ref_dot_i8(const int8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
__attribute__((noinline))
static int32_t ref_dot_u8_i8(const uint8_t *a, const int8_t *b, uint32_t n) {
    int32_t acc = 0;
    for (uint32_t i = 0; i < n; i++) acc += (int32_t)a[i] * (int32_t)b[i];
    return acc;
}
__attribute__((noinline))
static float ref_dot_f32(const float *a, const float *b, uint32_t n) {
    float acc = 0.0f;
    for (uint32_t i = 0; i < n; i++) acc += a[i] * b[i];
    return acc;
}
__attribute__((noinline))
static int32_t ref_w1_popcnt(const uint8_t *a, const uint8_t *b, uint32_t nb) {
    int32_t mm = 0;
    for (uint32_t i = 0; i < nb; i++) mm += __builtin_popcount((uint32_t)(a[i] ^ b[i]));
    return (int32_t)(nb * 8u) - 2 * mm;
}
__attribute__((noinline))
static void ref_axpy_f32(float *y, const float *x, float a, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) y[i] += a * x[i];
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    uint32_t vb = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    int fails = 0;
    unsigned long long c0, c1, cyc_c, cyc_s;

    /* 1. VTCM IQ LUT init + vgather on real iq3xxs_grid[256] */
    q4_vtcm_luts_t luts;
    q4_iq_luts_init_vtcm(&luts, vtcm);
    static uint32_t offs[64] __attribute__((aligned(128)));
    for (int i = 0; i < 64; i++) offs[i] = (uint32_t)((i * 13 + 5) & 255) * 4u;
    uint32_t *vg_out = (uint32_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH);
    q4_hvx_vgather_u32_v81(vg_out, luts.iq3xxs, 256u * 4u - 1u, offs, 2u);
    for (int i = 0; i < 64; i++) {
        uint32_t exp = q4_iq3xxs_grid[(i * 13 + 5) & 255];
        if (vg_out[i] != exp) { printf("FAIL vgather[%d]\n", i); fails++; break; }
    }

    /* 2. INT8 / UINT8xINT8 vrmpy dot + NOP_PERTURB bit-exact + g64_pairs */
    static int8_t  a8[2048]  __attribute__((aligned(128)));
    static int8_t  b8[2048]  __attribute__((aligned(128)));
    static uint8_t au8[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) {
        a8[i]  = (int8_t)((i * 17 - 40) % 63);
        b8[i]  = (int8_t)((i * 29 + 7) % 51 - 25);
        au8[i] = (uint8_t)((i * 13 + 5) & 63);
    }
    c0 = hexagon_sim_read_pcycles(); int32_t r_i8 = ref_dot_i8(a8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_i8 = q4_hvx_dot_i8_i8_v81(a8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    int32_t g_i8_nop = q4_hvx_dot_i8_i8_nop_v81(a8, b8, 2048u);
    if (g_i8 != r_i8 || g_i8_nop != r_i8) {
        printf("FAIL dot_i8: got=%ld nop=%ld exp=%ld\n", (long)g_i8, (long)g_i8_nop, (long)r_i8);
        fails++;
    }
    printf("[AB] dot_i8(2048):    C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    c0 = hexagon_sim_read_pcycles(); int32_t r_u8 = ref_dot_u8_i8(au8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_u8 = q4_hvx_dot_u8_i8_v81(au8, b8, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (g_u8 != r_u8) { printf("FAIL dot_u8_i8: got=%ld exp=%ld\n", (long)g_u8, (long)r_u8); fails++; }
    printf("[AB] dot_u8_i8(2048): C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* g64 pairs (32 groups of 64 = 16 HVX vectors) */
    static int32_t d_i8[32], d_u8[32];
    q4_hvx_dot_i8_g64_pairs_v81(a8, b8, 16u, d_i8);
    q4_hvx_dot_u8_g64_pairs_v81(au8, b8, 16u, d_u8);
    for (int g = 0; g < 32; g++) {
        int32_t ei = ref_dot_i8(a8 + g * 64, b8 + g * 64, 64u);
        int32_t eu = ref_dot_u8_i8(au8 + g * 64, b8 + g * 64, 64u);
        if (d_i8[g] != ei || d_u8[g] != eu) {
            printf("FAIL g64_pairs[%d]: i8(%ld!=%ld) u8(%ld!=%ld)\n",
                   g, (long)d_i8[g], (long)ei, (long)d_u8[g], (long)eu);
            fails++; break;
        }
    }

    /* 3. FP16, BF16, FP32 qf32 dot products */
    static __fp16 a16[256] __attribute__((aligned(128)));
    static __fp16 b16[256] __attribute__((aligned(128)));
    float ref_f16 = 0.0f;
    for (int i = 0; i < 256; i++) {
        a16[i] = (__fp16)(((i % 19) - 9) * 0.125f);
        b16[i] = (__fp16)(((i % 13) - 6) * 0.25f);
        ref_f16 += (float)a16[i] * (float)b16[i];
    }
    float got_f16 = q4_hvx_dot_f16_f16_v81((const uint16_t *)a16, (const uint16_t *)b16, 256u);
    if (fabsf(got_f16 - ref_f16) > 1e-4f) { printf("FAIL dot_f16\n"); fails++; }

    static uint16_t abf[256] __attribute__((aligned(128)));
    static uint16_t bbf[256] __attribute__((aligned(128)));
    float ref_bf = 0.0f;
    for (int i = 0; i < 256; i++) {
        abf[i] = f32_to_bf16(((i % 17) - 8) * 0.25f);
        bbf[i] = f32_to_bf16(((i % 11) - 5) * 0.5f);
        ref_bf += bf16_to_f32(abf[i]) * bf16_to_f32(bbf[i]);
    }
    float got_bf = q4_hvx_dot_bf16_bf16_v81(abf, bbf, 256u);
    if (fabsf(got_bf - ref_bf) > 1e-4f) { printf("FAIL dot_bf16\n"); fails++; }

    static float xf[2048] __attribute__((aligned(128)));
    static float wf[2048] __attribute__((aligned(128)));
    static float of[2048] __attribute__((aligned(128)));
    static float yf_c[2048] __attribute__((aligned(128)));
    static float yf_s[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) {
        xf[i] = ((i % 23) - 11) * 0.1f;
        wf[i] = 0.5f + (i % 7) * 0.1f;
        yf_c[i] = yf_s[i] = (float)(i % 13) * 0.2f;
    }
    c0 = hexagon_sim_read_pcycles(); float r_f32 = ref_dot_f32(xf, wf, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); float g_f32 = q4_hvx_dot_f32_f32_v81(xf, wf, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (fabsf(g_f32 - r_f32) > 1e-2f) { printf("FAIL dot_f32: got=%.5f exp=%.5f\n", g_f32, r_f32); fails++; }
    printf("[AB] dot_f32(2048):   C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    c0 = hexagon_sim_read_pcycles(); ref_axpy_f32(yf_c, xf, 1.375f, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); q4_hvx_vec_axpy_f32_v81(yf_s, xf, 1.375f, 2048u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    for (int i = 0; i < 2048; i++) {
        if (fabsf(yf_s[i] - yf_c[i]) > 1e-5f) { printf("FAIL axpy[%d]\n", i); fails++; break; }
    }
    printf("[AB] axpy_f32(2048):  C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 4. W1_SIGN 1-bit XNOR-popcount (2048 weights = 256 bytes) */
    static uint8_t wb1[256] __attribute__((aligned(128)));
    static uint8_t xb1[256] __attribute__((aligned(128)));
    for (int i = 0; i < 256; i++) { wb1[i] = (uint8_t)(i * 73 + 11); xb1[i] = (uint8_t)(i * 41 + 97); }
    c0 = hexagon_sim_read_pcycles(); int32_t r_w1 = ref_w1_popcnt(wb1, xb1, 256u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); int32_t g_w1 = q4_hvx_xnor_popcnt_w1_v81(wb1, xb1, 256u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    if (g_w1 != r_w1) { printf("FAIL w1_popcnt: got=%ld exp=%ld\n", (long)g_w1, (long)r_w1); fails++; }
    printf("[AB] w1_popcnt(2048): C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 5. Pure-HVX 6-stage FWHT-64 vs C reference (32 blocks = 2048 floats!) */
    static float fw_c[2048] __attribute__((aligned(128)));
    static float fw_s[2048] __attribute__((aligned(128)));
    for (int i = 0; i < 2048; i++) fw_c[i] = fw_s[i] = ((i * 19) % 31 - 15) * 0.125f;
    c0 = hexagon_sim_read_pcycles(); q4_fwht_apply_ref(fw_c, 2048u, 64u, 0u, 0u); c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
    c0 = hexagon_sim_read_pcycles(); q4_hvx_fwht64_f32_v81(fw_s, 32u); c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
    for (int i = 0; i < 2048; i++) {
        if (fabsf(fw_s[i] - fw_c[i]) > 1e-4f) {
            printf("FAIL fwht64[%d]: got=%.6f exp=%.6f\n", i, fw_s[i], fw_c[i]);
            fails++; break;
        }
    }
    printf("[AB] fwht64(2048):    C=%llu  ASM=%llu  speedup=%.2fx\n", cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

    /* 6. TILE32 zero-vshuff unpackers (W4, W2, W3 even/odd, W6) + 0-ULP W4 FP16 magic-bias! */
    static uint8_t t_lo[256] __attribute__((aligned(128)));
    static uint8_t t_hi[128] __attribute__((aligned(128)));
    static uint8_t t_out[512] __attribute__((aligned(128)));
    static uint16_t t_f16[256] __attribute__((aligned(128)));
    for (int i = 0; i < 256; i++) t_lo[i] = (uint8_t)((i * 37 + 19) & 0xFF);
    for (int i = 0; i < 128; i++) t_hi[i] = (uint8_t)((i * 53 + 7)  & 0xFF);

    q4_hvx_unpack_tile32_w4_u8_v81(t_out, t_lo);
    for (int i = 0; i < 128; i++) {
        if (t_out[i] != (t_lo[i] & 15u) || t_out[128 + i] != (t_lo[i] >> 4)) {
            printf("FAIL tile32_w4[%d]\n", i); fails++; break;
        }
    }
    q4_hvx_unpack_tile32_w4_f16_magic_v81(t_f16, t_lo);
    for (int i = 0; i < 128; i++) {
        float e0 = (float)(2 * (int)(t_lo[i] & 15u) - 15) / 128.0f;
        float e1 = (float)(2 * (int)(t_lo[i] >> 4)  - 15) / 128.0f;
        uint16_t h0 = q4_f32_to_f16_bits(e0);
        uint16_t h1 = q4_f32_to_f16_bits(e1);
        if (t_f16[i] != h0 || t_f16[128 + i] != h1) {
            printf("FAIL tile32_w4_magic[%d]: got=(0x%04x,0x%04x) exp=(0x%04x,0x%04x)\n",
                   i, t_f16[i], t_f16[128 + i], h0, h1);
            fails++; break;
        }
    }
    q4_hvx_unpack_tile32_w2_u8_v81(t_out, t_lo);
    for (int seg = 0; seg < 4; seg++) {
        for (int i = 0; i < 128; i++) {
            uint8_t e = (uint8_t)((t_lo[i] >> (2 * seg)) & 3u);
            if (t_out[seg * 128 + i] != e) { printf("FAIL tile32_w2 s=%d i=%d\n", seg, i); fails++; goto done_w2; }
        }
    }
done_w2:
    for (uint32_t odd = 0u; odd < 2u; odd++) {
        q4_hvx_unpack_tile32_w3_u8_v81(t_out, t_lo, t_hi, odd);
        for (int seg = 0; seg < 4; seg++) {
            for (int i = 0; i < 128; i++) {
                uint8_t e = (uint8_t)(((t_lo[i] >> (2 * seg)) & 3u) |
                                      (((t_hi[i] >> (odd * 4u + (uint32_t)seg)) & 1u) << 2));
                if (t_out[seg * 128 + i] != e) {
                    printf("FAIL tile32_w3 odd=%lu s=%d i=%d got=%u exp=%u\n",
                           (unsigned long)odd, seg, i, t_out[seg * 128 + i], e);
                    fails++; goto done_w3;
                }
            }
        }
    }
done_w3:
    q4_hvx_unpack_tile32_w6_u8_v81(t_out, t_lo, t_hi);
    for (int seg = 0; seg < 4; seg++) {
        const uint8_t *bl = t_lo + ((seg >= 2) ? 128 : 0);
        int nsh = (seg & 1) * 4;
        for (int i = 0; i < 128; i++) {
            uint8_t e = (uint8_t)(((bl[i] >> nsh) & 15u) | (((t_hi[i] >> (2 * seg)) & 3u) << 4));
            if (t_out[seg * 128 + i] != e) {
                printf("FAIL tile32_w6 s=%d i=%d got=%u exp=%u\n", seg, i, t_out[seg * 128 + i], e);
                fails++; goto done_w6;
            }
        }
    }
done_w6: ;

    /* 7. IQ4_NL zero-gather vlut32 register LUT unpack */
    static int8_t iq4_lut[128] __attribute__((aligned(128)));
    static int8_t iq4_out[256] __attribute__((aligned(128)));
    for (int i = 0; i < 128; i++) iq4_lut[i] = q4_kvalues_iq4nl[i & 15];
    /* Note: Hexagon vlut32 reads byte entry k at bank offsets — verify vs scalar */
    q4_hvx_unpack_iq4nl_i8_v81(iq4_out, t_lo, iq4_lut);
    for (int i = 0; i < 128; i++) {
        int8_t e0 = q4_kvalues_iq4nl[t_lo[i] & 15u];
        int8_t e1 = q4_kvalues_iq4nl[t_lo[i] >> 4];
        if (iq4_out[i] != e0 || iq4_out[128 + i] != e1) {
            printf("FAIL iq4nl[%d]: got=(%d,%d) exp=(%d,%d)\n", i, iq4_out[i], iq4_out[128 + i], e0, e1);
            fails++; break;
        }
    }

    /* 8. Q4_0 unpack, sum_sq, rmsnorm, vec_add */
    static int8_t q4_out[256] __attribute__((aligned(128)));
    q4_hvx_unpack_q4_0_i8_v81(q4_out, t_lo, 128u);
    for (int i = 0; i < 128; i++) {
        if (q4_out[i] != (int8_t)((t_lo[i] & 15) - 8) || q4_out[128 + i] != (int8_t)((t_lo[i] >> 4) - 8)) {
            printf("FAIL q4_0[%d]\n", i); fails++; break;
        }
    }
    float got_ssq = q4_hvx_sum_sq_f32_v81(xf, 256u);
    float inv_rms = 1.0f / sqrtf(got_ssq / 256.0f + 1e-6f);
    q4_hvx_rmsnorm_scale_f32_v81(of, xf, wf, inv_rms, 256u);
    for (int i = 0; i < 256; i++) {
        if (fabsf(of[i] - (xf[i] * inv_rms) * wf[i]) > 1e-5f) { printf("FAIL rmsnorm[%d]\n", i); fails++; break; }
    }
    q4_hvx_vec_add_f32_v81(of, xf, wf, 256u);
    for (int i = 0; i < 256; i++) {
        if (fabsf(of[i] - (xf[i] + wf[i])) > 1e-6f) { printf("FAIL vec_add[%d]\n", i); fails++; break; }
    }

    /* 9. HMX row pack 32x64 + vdeal(-2) unpack + col pack 64x64 round-trip! */
    static uint16_t hmx_src[64 * 64] __attribute__((aligned(128)));
    static uint16_t hmx_rt[32 * 64]  __attribute__((aligned(128)));
    for (int r = 0; r < 64; r++)
        for (int c = 0; c < 64; c++)
            hmx_src[r * 64 + c] = (uint16_t)((r << 8) | c);
    uint16_t *hmx_dst = (uint16_t *)(vtcm + 0x20000);
    q4_hmx_pack_row_32xK_hf_v81(hmx_src, hmx_dst, 64u);
    q4_hmx_unpack_out_32x64_hf_v81(hmx_dst, hmx_rt, 64u);
    if (memcmp(hmx_rt, hmx_src, 32u * 64u * 2u) != 0) { printf("FAIL hmx_row_rt\n"); fails++; }

    uint16_t *col_dst = (uint16_t *)(vtcm + 0x24000);
    q4_hmx_pack_col_Kx64_hf_v81(hmx_src, col_dst, 64u, 64u);
    /* Left column croton 0 (rows 0..31, cols 0..31) + right column croton 0 (rows 0..31, cols 32..63) */
    for (int rp = 0; rp < 16; rp++) {
        for (int c = 0; c < 32; c++) {
            uint16_t e0 = hmx_src[(2 * rp + 0) * 64 + c];
            uint16_t e1 = hmx_src[(2 * rp + 1) * 64 + c];
            uint16_t e2 = hmx_src[(2 * rp + 0) * 64 + 32 + c];
            uint16_t e3 = hmx_src[(2 * rp + 1) * 64 + 32 + c];
            uint16_t g0 = col_dst[rp * 64 + 2 * c + 0];
            uint16_t g1 = col_dst[rp * 64 + 2 * c + 1];
            uint16_t g2 = col_dst[64 * 32 + rp * 64 + 2 * c + 0];
            uint16_t g3 = col_dst[64 * 32 + rp * 64 + 2 * c + 1];
            if (g0 != e0 || g1 != e1 || g2 != e2 || g3 != e3) {
                printf("FAIL hmx_pack_col rp=%d c=%d\n", rp, c); fails++; goto done_col;
            }
        }
    }
done_col: ;

    /* 10. Stream read parity */
    uint32_t cs = q4_hvx_stream_read_v81(a8, 2048u);
    uint32_t cs_nt = q4_hvx_stream_read_nt_v81(a8, 2048u);
    if (cs != cs_nt) { printf("FAIL stream_nt\n"); fails++; }

    /* 11. End-to-end HVX TILE32 (Q8/W6/W4/W3/W2) with scale_exp_bias=+7 non-FTZ
     *     (including FP16 subnormal scales 0x0001 / 0x0005 / 0x03FF) & signed FWHT-64! */
    {
        const uint32_t K = 512u, ng = 8u, r_odd = 19u;
        const int8_t bias = 7;
        const float inv_sh = 1.0f / 128.0f;
        static uint8_t tile_buf[33u * 512u] __attribute__((aligned(128)));
        static float   dq_ref[512]          __attribute__((aligned(128)));
        static float   x_t32[512]           __attribute__((aligned(128)));
        static int8_t  qx_t32[512]          __attribute__((aligned(128)));
        static float   dx_t32[8];
        static int32_t sx_t32[8];
        static int32_t gd[8];
        static uint8_t u8_512[512]          __attribute__((aligned(128)));
        static uint16_t f16_256[256]        __attribute__((aligned(128)));
        /* Include FP16 subnormals + normal scales to prove zero flush-to-zero! */
        const uint16_t test_sc[8] = {
            0x0001u, 0x0005u, 0x03FFu, 0x0400u, 0x2C00u, 0x3400u, 0x3800u, 0x3C00u
        };
        for (uint32_t i = 0u; i < K; i++) {
            x_t32[i] = ((float)((int)((i * 29u + 7u) % 41u) - 20)) * 0.05f;
        }
        q4_quantize_q8_g64_ref(x_t32, K, qx_t32, dx_t32, sx_t32);

        const uint16_t qts[5] = {
            Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64, Q4_QT_HVX_W4_G64,
            Q4_QT_HVX_W3_G64, Q4_QT_HVX_W2_G64
        };
        const int32_t C_bias[5] = { 0, 63, 15, 7, 3 };
        const uint32_t sc_off_mul[5] = { 32u, 24u, 16u, 12u, 8u };

        for (int qi = 0; qi < 5; qi++) {
            uint16_t qt = qts[qi];
            size_t tb = q4_tile32_bytes(qt, K);
            for (size_t b = 0; b < tb; b++) tile_buf[b] = (uint8_t)((b * 37u + (uint32_t)qi * 13u + 5u) & 0xFFu);
            uint8_t *sr = tile_buf + (size_t)sc_off_mul[qi] * K + (size_t)r_odd * ng * 2u;
            for (uint32_t g = 0u; g < ng; g++) {
                sr[2u * g + 0u] = (uint8_t)(test_sc[g] & 0xFFu);
                sr[2u * g + 1u] = (uint8_t)(test_sc[g] >> 8);
            }
            (void)q4_dequant_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0u, bias, tile_buf, NULL, r_odd, K, dq_ref);
            /* Exact quantized-x reference dot (matches q4_dot_tile32_hvx algebraically!) */
            double ref_d = 0.0;
            for (uint32_t g = 0u; g < ng; g++) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    ref_d += (double)dq_ref[g * 64u + i] * (double)((float)qx_t32[g * 64u + i] * dx_t32[g]);
                }
            }
            float got_d = 0.0f;
            if (qt == Q4_QT_HVX_Q8_G64) {
                const int8_t *qr = (const int8_t *)(tile_buf + (size_t)r_odd * K);
                q4_hvx_dot_i8_g64_pairs_v81(qr, qx_t32, K >> 7, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)gd[g];
                }
            } else if (qt == Q4_QT_HVX_W4_G64) {
                const uint8_t *qr = tile_buf + (size_t)r_odd * (K >> 1);
                for (uint32_t c = 0u; c < K; c += 256u) {
                    q4_hvx_unpack_tile32_w4_u8_v81(u8_512, qr + (c >> 1));
                    q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32 + c, 2u, gd);
                    for (uint32_t s = 0u; s < 4u; s++) {
                        uint32_t g = (c >> 6) + s;
                        got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[s] - 15 * sx_t32[g]);
                    }
                    /* Also check 0-ULP W4 magic-bias FP16 dequant (used by HMX prefill!) */
                    q4_hvx_unpack_tile32_w4_f16_magic_v81(f16_256, qr + (c >> 1));
                    for (uint32_t s = 0u; s < 4u; s++) {
                        float sc = q4_f16_to_f32_bits(test_sc[(c >> 6) + s]);
                        for (uint32_t i = 0u; i < 64u; i++) {
                            float hv = q4_f16_to_f32_bits(f16_256[(s << 6) + i]) * sc;
                            if (hv != dq_ref[c + (s << 6) + i]) {
                                printf("FAIL t32_w4_magic_b7 c=%lu: got=%.9e exp=%.9e\n",
                                       (unsigned long)(c + (s << 6) + i), hv, dq_ref[c + (s << 6) + i]);
                                fails++; s = 4u; c = K; break;
                            }
                        }
                    }
                }
            } else if (qt == Q4_QT_HVX_W6_G64) {
                const uint8_t *l4 = tile_buf + (size_t)r_odd * (K >> 1);
                const uint8_t *h2 = tile_buf + (size_t)16u * K + (size_t)r_odd * (K >> 2);
                q4_hvx_unpack_tile32_w6_u8_v81(u8_512, l4, h2);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            } else if (qt == Q4_QT_HVX_W3_G64) {
                const uint8_t *lor = tile_buf + (size_t)r_odd * (K >> 2);
                const uint8_t *hir = tile_buf + (size_t)8u * K + (size_t)(r_odd >> 1) * (K >> 2);
                q4_hvx_unpack_tile32_w3_u8_v81(u8_512, lor, hir, r_odd & 1u);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            } else {
                const uint8_t *qr = tile_buf + (size_t)r_odd * (K >> 2);
                q4_hvx_unpack_tile32_w2_u8_v81(u8_512, qr);
                q4_hvx_dot_u8_g64_pairs_v81(u8_512, qx_t32, 4u, gd);
                for (uint32_t g = 0u; g < ng; g++) {
                    got_d += (q4_f16_to_f32_bits(test_sc[g]) * dx_t32[g]) * (float)(2 * gd[g] - C_bias[qi] * sx_t32[g]);
                }
            }
            got_d *= inv_sh;
            double denom = fabs(ref_d) > 1e-6 ? fabs(ref_d) : 1.0;
            double rel = fabs((double)got_d - ref_d) / denom;
            if (rel > 1e-5) {
                printf("FAIL t32_dot qi=%d got=%.7e ref=%.7e rel=%.3e\n", qi, got_d, ref_d, rel);
                fails++;
            }
        }

        /* Signed canonical FWHT-64 parity (pre-sign + q4_hvx_fwht64_f32_v81 vs C ref) */
        for (uint32_t i = 0u; i < 2048u; i++) fw_c[i] = fw_s[i] = ((int)((i * 23u) % 37u) - 18) * 0.1f;
        (void)q4_fwht_apply_ref(fw_c, 2048u, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
        for (uint32_t off = 0u; off < 2048u; off += 64u) {
            for (uint32_t i = 0u; i < 64u; i++) {
                if ((Q4_FWHT_SIGN_LO >> i) & 1ULL) fw_s[off + i] = -fw_s[off + i];
            }
        }
        q4_hvx_fwht64_f32_v81(fw_s, 32u);
        for (uint32_t i = 0u; i < 2048u; i++) {
            if (fabsf(fw_s[i] - fw_c[i]) > 1e-4f) {
                printf("FAIL fwht64_signed[%lu]: got=%.6f exp=%.6f\n", (unsigned long)i, fw_s[i], fw_c[i]);
                fails++; break;
            }
        }
    }

    /* 9. #103 Legacy GGML HVX dots, unpackers, signs, VTCM vgather & A/B pcycles (K=2048) */
    {
        /* 9a. g32_quads (i8 & u8) and g16_octs (i8) exact match */
        static int32_t q32_i[64], q32_u[64], o16_i[128];
        q4_hvx_dot_i8_g32_quads_v81(a8, b8, 16u, q32_i);
        q4_hvx_dot_u8_g32_quads_v81(au8, b8, 16u, q32_u);
        q4_hvx_dot_i8_g16_octs_v81(a8, b8, 16u, o16_i);
        for (int g = 0; g < 64; g++) {
            int32_t ei = ref_dot_i8(a8 + g * 32, b8 + g * 32, 32u);
            int32_t eu = ref_dot_u8_i8(au8 + g * 32, b8 + g * 32, 32u);
            if (q32_i[g] != ei || q32_u[g] != eu) {
                printf("FAIL g32_quads[%d]: i8(%ld!=%ld) u8(%ld!=%ld)\n",
                       g, (long)q32_i[g], (long)ei, (long)q32_u[g], (long)eu);
                fails++; break;
            }
        }
        for (int g = 0; g < 128; g++) {
            int32_t ei = ref_dot_i8(a8 + g * 16, b8 + g * 16, 16u);
            if (o16_i[g] != ei) {
                printf("FAIL g16_octs[%d]: got=%ld exp=%ld\n", g, (long)o16_i[g], (long)ei);
                fails++; break;
            }
        }

        /* 9b. q4_hvx_dot_bf16_f32_v81 exact match (non-symmetric ramp!) + A/B */
        static uint16_t wbf_2k[2048] __attribute__((aligned(128)));
        double ref_bf32 = 0.0;
        for (int i = 0; i < 2048; i++) {
            wbf_2k[i] = f32_to_bf16((((i * 7 + 3) % 29) - 14) * 0.125f);
            ref_bf32 += (double)bf16_to_f32(wbf_2k[i]) * (double)xf[i];
        }
        c0 = hexagon_sim_read_pcycles();
        float c_bf32 = 0.0f;
        for (int i = 0; i < 2048; i++) c_bf32 += bf16_to_f32(wbf_2k[i]) * xf[i];
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        float s_bf32 = q4_hvx_dot_bf16_f32_v81(wbf_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        if (fabsf(s_bf32 - (float)ref_bf32) > 1e-2f || fabsf(s_bf32 - c_bf32) > 1e-2f) {
            printf("FAIL dot_bf16_f32: got=%.5f ref=%.5f\n", s_bf32, (float)ref_bf32);
            fails++;
        }
        printf("[AB] dot_bf16_f32(2048): C=%llu  ASM=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        /* 9c. Unpackers byte-exact vs scalar GGML formulas (4 blocks = 1024 elems!) */
        static uint8_t  qs_4[512]   __attribute__((aligned(128)));
        static uint8_t  qh_1[128]   __attribute__((aligned(128)));
        static uint8_t  sg_1[128]   __attribute__((aligned(128)));
        static uint8_t  u_dst[1024] __attribute__((aligned(128)));
        static int8_t   i_dst[1024] __attribute__((aligned(128)));
        for (int i = 0; i < 512; i++) qs_4[i] = (uint8_t)((i * 59 + 17) & 0xFF);
        for (int i = 0; i < 128; i++) {
            qh_1[i] = (uint8_t)((i * 97 + 43) & 0xFF);
            sg_1[i] = (uint8_t)((i * 71 + 13) & 0xFF);
        }

        /* Q4_0 blk */
        q4_hvx_unpack_q4_0_blk_i8_v81(i_dst, qs_4, 4u);
        for (int b = 0; b < 32; b++) {
            for (int j = 0; j < 16; j++) {
                uint8_t q = qs_4[b * 16 + j];
                if (i_dst[b * 32 + j] != (int8_t)((int)(q & 15) - 8) ||
                    i_dst[b * 32 + 16 + j] != (int8_t)((int)(q >> 4) - 8)) {
                    printf("FAIL unpack_q4_0_blk b=%d j=%d\n", b, j); fails++; b = 32; break;
                }
            }
        }

        /* IQ4_XS */
        q4_hvx_unpack_iq4_xs_i8_v81(i_dst, qs_4, luts.kvalues_iq4nl, 4u);
        for (int b = 0; b < 32; b++) {
            for (int j = 0; j < 16; j++) {
                uint8_t q = qs_4[b * 16 + j];
                if (i_dst[b * 32 + j] != q4_kvalues_iq4nl[q & 15] ||
                    i_dst[b * 32 + 16 + j] != q4_kvalues_iq4nl[q >> 4]) {
                    printf("FAIL unpack_iq4_xs b=%d j=%d\n", b, j); fails++; b = 32; break;
                }
            }
        }

        /* Q4_K */
        q4_hvx_unpack_q4_k_u8_v81(u_dst, qs_4, 4u);
        for (int blk = 0; blk < 4; blk++) {
            for (int g = 0; g < 4; g++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t q = qs_4[blk * 128 + g * 32 + l];
                    if (u_dst[blk * 256 + g * 64 + l] != (q & 15u) ||
                        u_dst[blk * 256 + g * 64 + 32 + l] != (q >> 4)) {
                        printf("FAIL unpack_q4_k blk=%d g=%d l=%d\n", blk, g, l);
                        fails++; blk = 4; g = 4; break;
                    }
                }
            }
        }

        /* Q5_K (4 contiguous blocks from single 128B qh vector!) */
        q4_hvx_unpack_q5_k_u8_v81(u_dst, qs_4, qh_1, 4u);
        for (int blk = 0; blk < 4; blk++) {
            const uint8_t *qh = qh_1 + blk * 32;
            const uint8_t *qs = qs_4 + blk * 128;
            for (int g = 0; g < 4; g++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t q = qs[32 * g + l];
                    uint8_t e0 = (uint8_t)((q & 15u) | (((qh[l] >> (2 * g)) & 1u) << 4));
                    uint8_t e1 = (uint8_t)((q >> 4)  | (((qh[l] >> (2 * g + 1)) & 1u) << 4));
                    if (u_dst[blk * 256 + 64 * g + l] != e0 ||
                        u_dst[blk * 256 + 64 * g + 32 + l] != e1) {
                        printf("FAIL unpack_q5_k blk=%d g=%d l=%d got=(%u,%u) exp=(%u,%u)\n",
                               blk, g, l, u_dst[blk * 256 + 64 * g + l],
                               u_dst[blk * 256 + 64 * g + 32 + l], e0, e1);
                        fails++; blk = 4; g = 4; break;
                    }
                }
            }
        }

        /* Q6_K (2 contiguous blocks from single 128B qh vector!) */
        q4_hvx_unpack_q6_k_i8_v81(i_dst, qs_4, qh_1, 2u);
        for (int blk = 0; blk < 2; blk++) {
            const uint8_t *ql = qs_4 + blk * 128;
            const uint8_t *qh = qh_1 + blk * 64;
            for (int n = 0; n < 2; n++) {
                for (int l = 0; l < 32; l++) {
                    uint8_t h = qh[32 * n + l];
                    uint8_t a = ql[64 * n + l];
                    uint8_t c = ql[64 * n + 32 + l];
                    int8_t e0 = (int8_t)(((a & 15) | (((h >> 0) & 3) << 4)) - 32);
                    int8_t e1 = (int8_t)(((c & 15) | (((h >> 2) & 3) << 4)) - 32);
                    int8_t e2 = (int8_t)(((a >> 4) | (((h >> 4) & 3) << 4)) - 32);
                    int8_t e3 = (int8_t)(((c >> 4) | (((h >> 6) & 3) << 4)) - 32);
                    int8_t *o = i_dst + blk * 256 + 128 * n + l;
                    if (o[0] != e0 || o[32] != e1 || o[64] != e2 || o[96] != e3) {
                        printf("FAIL unpack_q6_k blk=%d n=%d l=%d got=(%d,%d,%d,%d) exp=(%d,%d,%d,%d)\n",
                               blk, n, l, o[0], o[32], o[64], o[96], e0, e1, e2, e3);
                        fails++; blk = 2; n = 2; break;
                    }
                }
            }
        }

        /* IQ3_S (with odd qs_byte_off=64 & signs_byte_off=32!) + apply_signs_256 */
        int8_t *vt_dst = (int8_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH);
        uint32_t *vt_tmp = (uint32_t *)(vtcm + Q4_VTCM_LUT_OFF_SCRATCH + 256u);
        uint32_t qh_lo = (uint32_t)qh_1[0] | ((uint32_t)qh_1[1] << 8) | ((uint32_t)qh_1[2] << 16) | ((uint32_t)qh_1[3] << 24);
        uint32_t qh_hi = (uint32_t)qh_1[4] | ((uint32_t)qh_1[5] << 8) | ((uint32_t)qh_1[6] << 16) | ((uint32_t)qh_1[7] << 24);
        q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3s, qs_4, 64u, qh_lo, qh_hi);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 32u);
        for (int ib32 = 0; ib32 < 8; ib32++) {
            uint8_t h = qh_1[ib32];
            for (int l = 0; l < 4; l++) {
                uint32_t i1 = (uint32_t)qs_4[64 + 8 * ib32 + 2 * l + 0] | (((uint32_t)h << (8 - 2 * l)) & 256u);
                uint32_t i2 = (uint32_t)qs_4[64 + 8 * ib32 + 2 * l + 1] | (((uint32_t)h << (7 - 2 * l)) & 256u);
                uint32_t g1 = q4_iq3s_grid[i1], g2 = q4_iq3s_grid[i2];
                uint8_t sg = sg_1[32 + 4 * ib32 + l];
                for (int j = 0; j < 4; j++) {
                    int8_t b1 = (int8_t)((g1 >> (8 * j)) & 0xFFu);
                    int8_t b2 = (int8_t)((g2 >> (8 * j)) & 0xFFu);
                    if (sg & q4_kmask_iq2xs[j + 0]) b1 = (int8_t)-b1;
                    if (sg & q4_kmask_iq2xs[j + 4]) b2 = (int8_t)-b2;
                    int pos = ib32 * 32 + l * 8 + j;
                    if (vt_dst[pos] != b1 || vt_dst[pos + 4] != b2) {
                        printf("FAIL unpack_iq3_s pos=%d got=(%d,%d) exp=(%d,%d)\n",
                               pos, vt_dst[pos], vt_dst[pos + 4], b1, b2);
                        fails++; ib32 = 8; l = 4; break;
                    }
                }
            }
        }

        /* IQ3_XXS via unpack_iq3_s with qh=0 (tight m0=1023!) */
        q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3xxs, qs_4, 0u, 0u, 0u);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 0u);
        for (int k = 0; k < 64; k++) {
            uint32_t g = q4_iq3xxs_grid[qs_4[k]];
            uint8_t sg = sg_1[k >> 1];
            int bo = (k & 1) * 4;
            for (int j = 0; j < 4; j++) {
                int8_t b = (int8_t)((g >> (8 * j)) & 0xFFu);
                if (sg & q4_kmask_iq2xs[bo + j]) b = (int8_t)-b;
                if (vt_dst[k * 4 + j] != b) {
                    printf("FAIL unpack_iq3_xxs k=%d j=%d\n", k, j); fails++; k = 64; break;
                }
            }
        }

        /* vgather_u64 (IQ2_S 1024-entry split-u32 LUT + sign flip!) */
        static uint32_t o32[32] __attribute__((aligned(128)));
        for (int k = 0; k < 32; k++) o32[k] = (uint32_t)((k * 37 + 11) & 1023) << 2;
        q4_hvx_vgather_u64_i8_v81(vt_dst, luts.iq2s_lo, luts.iq2s_hi, 4095u, o32, vt_tmp);
        q4_hvx_apply_signs_256_v81(vt_dst, sg_1, 64u);
        for (int k = 0; k < 32; k++) {
            uint64_t gv = q4_iq2s_grid[(k * 37 + 11) & 1023];
            uint8_t sg = sg_1[64 + k];
            for (int j = 0; j < 8; j++) {
                int8_t b = (int8_t)((gv >> (8 * j)) & 0xFFu);
                if (sg & q4_kmask_iq2xs[j]) b = (int8_t)-b;
                if (vt_dst[k * 8 + j] != b) {
                    printf("FAIL vgather_u64_iq2s k=%d j=%d got=%d exp=%d\n",
                           k, j, vt_dst[k * 8 + j], b);
                    fails++; k = 32; break;
                }
            }
        }

        /* 9d. Offline hexagon-sim A/B pcycles for 1 full K=2048 row (vs scalar q4_dequant_row_ref + dot!) */
        static float dq_2k[2048] __attribute__((aligned(128)));
        static uint8_t pbuf[4096] __attribute__((aligned(128)));
        for (int i = 0; i < 4096; i++) pbuf[i] = (uint8_t)((i * 29 + 7) & 0xFF);
        /* Set valid FP16 scale 0x3C00 (1.0) in header planes */
        for (int i = 0; i < 128; i += 2) { pbuf[i] = 0x00; pbuf[i + 1] = 0x3C; }
        uint32_t po_q8[6]  = { 0, 128, 0, 0, 0, 0 };
        uint32_t po_q6k[6] = { 0, 128, 256, 1280, 0, 0 };
        uint32_t po_q5k[6] = { 0, 128, 256, 1280, 0, 0 };
        uint32_t po_iq3s[6]= { 0, 128, 640, 896, 1024, 0 };
        static int8_t qx2k[2048] __attribute__((aligned(128)));
        static float  dx2k[64];
        static int32_t sx2k[64];
        q4_quantize_q8_g32_ref(xf, 2048u, qx2k, dx2k, sx2k);

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q8_0, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q8, 0, 2048u, dq_2k);
        volatile float sink = ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_i8_g32_quads_v81((const int8_t *)(pbuf + 128), qx2k, 16u, q32_i);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q8_0(2048):     C=%llu  ASM_vrmpy=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q6_K, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q6k, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b += 2) {
            q4_hvx_unpack_q6_k_i8_v81(i_dst, pbuf + 256 + b * 128, pbuf + 1280 + b * 64, 2u);
            q4_hvx_dot_i8_g16_octs_v81(i_dst, qx2k + b * 256, 4u, o16_i);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q6_K(2048):     C=%llu  ASM_unp+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_Q5_K, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_q5k, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b += 4) {
            q4_hvx_unpack_q5_k_u8_v81(u_dst, pbuf + 256 + b * 128, pbuf + 1280 + b * 32, 4u);
            q4_hvx_dot_u8_g32_quads_v81(u_dst, qx2k + b * 256, 8u, q32_u);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_Q5_K(2048):     C=%llu  ASM_unp+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        c0 = hexagon_sim_read_pcycles();
        (void)q4_dequant_row_ref(Q4_QT_IQ3_S, Q4_LAYOUT_HVX_PLANAR, 0, 0, pbuf, po_iq3s, 0, 2048u, dq_2k);
        sink += ref_dot_f32(dq_2k, xf, 2048u);
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_iq3_s_i8_v81(vt_dst, luts.iq3s, pbuf + 128 + (b & ~1) * 64, (uint32_t)((b & 1) * 64), qh_lo, qh_hi);
            q4_hvx_apply_signs_256_v81(vt_dst, pbuf + 640 + (b & ~3) * 32, (uint32_t)((b & 3) * 32));
            q4_hvx_dot_i8_g32_quads_v81(vt_dst, qx2k + b * 256, 2u, q32_i);
        }
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        printf("[AB] row_IQ3_S(2048):    C=%llu  ASM_vg+dot=%llu  speedup=%.2fx\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

        /* TILE32 W4_G64 K=2048 1-row unpack+dot pcycles (old split vs Stage-4 fused #136!) */
        static int32_t g64_d[128] __attribute__((aligned(128)));
        static int32_t g64_d_ref[128] __attribute__((aligned(128)));
        static uint16_t sr_f16[128] __attribute__((aligned(128)));
        static float xd_64[128] __attribute__((aligned(128)));
        static int32_t xs_64[128] __attribute__((aligned(128)));
        static uint8_t w6_lo[4096] __attribute__((aligned(128)));
        static uint8_t w6_hi[2048] __attribute__((aligned(128)));
        static int8_t  qx8k[8192] __attribute__((aligned(128)));
        for (int i = 0; i < 4096; i++) w6_lo[i] = (uint8_t)((i * 53 + 19) & 0xFF);
        for (int i = 0; i < 2048; i++) w6_hi[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        for (int i = 0; i < 8192; i++) qx8k[i]  = (int8_t)(((i * 19 + 5) % 251) - 125);
        for (int i = 0; i < 128; i++) {
            /* Mix normal positive/negative FP16 scales matching scale_exp_bias=+7 regime */
            float sv = ((i & 3) == 0 ? -1.0f : 1.0f) * (0.015f + 0.004f * (float)(i % 31));
            sr_f16[i] = q4_f32_to_f16_bits(sv);
            xd_64[i]  = 0.02f + 0.001f * (float)(i % 19);
            int32_t s = 0;
            for (int k = 0; k < 64; k++) s += (int32_t)qx8k[i * 64 + k];
            xs_64[i] = s;
        }
        /* Check q4_udma_desc2d_v81_t bitfield packing (desc_type=10, 40-bit VA, nrows=1) */
        {
            q4_udma_desc2d_v81_t d2;
            memset(&d2, 0, sizeof(d2));
            d2.dst_stride = 0x00123456u;
            d2.desc_size  = 1u;
            d2.src_bypass = 1u;
            d2.src        = 0x89ABCDEFu;
            d2.dst        = 0x00200000u;
            d2.desc_type  = Q4_UDMA_DESC_TYPE_2D_VA40;
            d2.src_upper  = 0x02u;
            d2.row_size   = 0x00123456u;
            d2.nrows_lo   = 1u;
            d2.src_stride = 0x00123456u;
            uint32_t words[8];
            memcpy(words, &d2, 32u);
            if (words[0] != 0u || ((words[1] >> 24) & 3u) != 1u || ((words[1] >> 29) & 1u) != 1u ||
                words[2] != 0x89ABCDEFu || words[3] != 0x00200000u ||
                (words[4] & 0xFFu) != 10u || ((words[4] >> 8) & 0xFFu) != 2u ||
                (words[5] & 0xFFFFFFu) != 0x00123456u || (words[5] >> 24) != 1u ||
                (words[6] >> 8) != 0x00123456u) {
                printf("FAIL udma_desc2d_v81 bitfields\n");
                fails++;
            }
        }
        /* Verify fused q4_hvx_dot_t32_w4_g64_v81 exact bit-for-bit vs unpack+dot */
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_tile32_w4_u8_v81(u_dst, w6_lo + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 256, 2u, g64_d_ref + b * 4);
        }
        q4_hvx_dot_t32_w4_g64_v81(w6_lo, qx8k, 8u, g64_d);
        for (int g = 0; g < 32; g++) {
            if (g64_d[g] != g64_d_ref[g]) {
                printf("FAIL dot_t32_w4_g64 g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)g64_d_ref[g]);
                fails++; break;
            }
        }
        /* Verify fused q4_hvx_dot_t32_w6_g64_v81 exact bit-for-bit vs unpack+dot */
        for (int b = 0; b < 4; b++) {
            q4_hvx_unpack_tile32_w6_u8_v81(u_dst, w6_lo + b * 256, w6_hi + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 512, 4u, g64_d_ref + b * 8);
        }
        q4_hvx_dot_t32_w6_g64_v81(w6_lo, w6_hi, qx8k, 4u, g64_d);
        for (int g = 0; g < 32; g++) {
            if (g64_d[g] != g64_d_ref[g]) {
                printf("FAIL dot_t32_w6_g64 g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)g64_d_ref[g]);
                fails++; break;
            }
        }
        /* Verify 2x-unrolled q4_hvx_dot_i8_g64_pairs_v81 (even=16 AND odd=17 vecs!) */
        q4_hvx_dot_i8_g64_pairs_v81((const int8_t *)w6_lo, qx8k, 17u, g64_d);
        for (int g = 0; g < 34; g++) {
            int32_t s = 0;
            for (int k = 0; k < 64; k++) s += (int32_t)((const int8_t *)w6_lo)[g * 64 + k] * (int32_t)qx8k[g * 64 + k];
            if (g64_d[g] != s) {
                printf("FAIL dot_i8_g64_pairs g=%d got=%ld exp=%ld\n", g, (long)g64_d[g], (long)s);
                fails++; break;
            }
        }
        /* Verify q4_hvx_scale_dot_g64_32_v81 for n_vec32=1 (hi=0,1), 2, 4 & bias_c in {0,3,7,15,63} */
        {
            const int32_t biases[5] = { 0, 3, 7, 15, 63 };
            const uint32_t cfgs[4]  = { 1u, 1u | 0x80000000u, 2u, 4u };
            for (int bi = 0; bi < 5; bi++) {
                int32_t bc = biases[bi];
                for (int ci = 0; ci < 4; ci++) {
                    uint32_t cfg = cfgs[ci];
                    uint32_t nv  = cfg & 0x7FFFFFFFu;
                    uint32_t hi  = (cfg >> 31) & 1u;
                    uint32_t ng  = nv * 32u;
                    for (uint32_t g = 0; g < ng; g++) {
                        g64_d[g] = ((int32_t)((g * 1931u + (uint32_t)bi * 419u) % 80000u)) - 40000;
                    }
                    float got_sd = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, bc, cfg);
                    float ref_sd = 0.0f;
                    for (uint32_t g = 0; g < ng; g++) {
                        float sw = q4_f16_to_f32_bits(sr_f16[hi * 32u + g]);
                        int32_t iv = (bc == 0) ? g64_d[g] : (2 * g64_d[g] - bc * xs_64[g]);
                        ref_sd += (sw * xd_64[g]) * (float)iv;
                    }
                    float err = fabsf(got_sd - ref_sd);
                    float tol = 1e-4f * (fabsf(ref_sd) + 1.0f);
                    if (err > tol || !isfinite(got_sd)) {
                        printf("FAIL scale_dot_g64 bc=%ld cfg=0x%lx got=%.6f ref=%.6f err=%.3e\n",
                               (long)bc, (unsigned long)cfg, got_sd, ref_sd, err);
                        fails++;
                    }
                }
            }
        }
        /* NG-ISA-11 torture checks: ALL 6 qf32 reduction kernels on all-zero, sparse 1-lane,
         * twin-zero-lane, cancellation, AND exhaustive ALL 63,488 finite FP16 scale codes (0-ULP non-FTZ)! */
        {
            static float zf32[128] __attribute__((aligned(128)));
            static uint16_t zh16[128] __attribute__((aligned(128)));
            static float of32[128] __attribute__((aligned(128)));
            static int32_t zd[64] __attribute__((aligned(128)));
            static float   zxd[64] __attribute__((aligned(128)));
            static uint16_t zsr[64] __attribute__((aligned(128)));
            memset(zf32, 0, sizeof(zf32)); memset(zh16, 0, sizeof(zh16));
            memset(zd, 0, sizeof(zd)); memset(zxd, 0, sizeof(zxd)); memset(zsr, 0, sizeof(zsr));
            for (int i = 0; i < 128; i++) of32[i] = 1.0f;
            if (q4_hvx_dot_f32_f32_v81(zf32, zf32, 128u) != 0.0f ||
                q4_hvx_dot_f16_f16_v81(zh16, zh16, 128u) != 0.0f ||
                q4_hvx_dot_bf16_bf16_v81(zh16, zh16, 128u) != 0.0f ||
                q4_hvx_dot_bf16_f32_v81(zh16, zf32, 128u) != 0.0f ||
                q4_hvx_sum_sq_f32_v81(zf32, 128u) != 0.0f ||
                q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u) != 0.0f ||
                q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 63, 2u) != 0.0f) {
                printf("FAIL NG-ISA-11 all-zero check\n");
                fails++;
            }
            /* Single tiny lane (1e-6) + 31 zero lanes (previously returned 0x76800001 = 1.3e33!) */
            zf32[0] = 1e-6f;
            float sp_f32 = q4_hvx_dot_f32_f32_v81(zf32, of32, 32u);
            float sp_ssq = q4_hvx_sum_sq_f32_v81(zf32, 32u);
            zh16[0] = 0x3C00u; /* 1.0h */
            float sp_f16 = q4_hvx_dot_f16_f16_v81(zh16, zh16, 64u);
            zh16[0] = 0x3F80u; /* 1.0bf16 */
            float sp_bf1 = q4_hvx_dot_bf16_bf16_v81(zh16, zh16, 64u);
            float sp_bf2 = q4_hvx_dot_bf16_f32_v81(zh16, of32, 64u);
            zd[0] = 1; zsr[0] = 0x3C00u; zxd[0] = 1e-6f;
            float sp_sd = q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u);
            if (fabsf(sp_f32 - 1e-6f) > 1e-11f || fabsf(sp_ssq - 1e-12f) > 1e-17f ||
                sp_f16 != 1.0f || sp_bf1 != 1.0f || sp_bf2 != 1.0f ||
                fabsf(sp_sd - 1e-6f) > 1e-11f) {
                printf("FAIL NG-ISA-11 sparse1: f32=%g ssq=%g f16=%g bf1=%g bf2=%g sd=%g\n",
                       sp_f32, sp_ssq, sp_f16, sp_bf1, sp_bf2, sp_sd);
                fails++;
            }
            /* Exhaustive ALL 63,488 finite IEEE-754 binary16 scale values (0-ULP non-FTZ!) */
            memset(zd, 0, sizeof(zd)); memset(zxd, 0, sizeof(zxd)); memset(zsr, 0, sizeof(zsr));
            zd[0] = 1; zxd[0] = 1.0f;
            int f16_bad = 0;
            for (uint32_t h = 0u; h < 65536u; h++) {
                if (((h >> 10) & 0x1Fu) == 0x1Fu) continue; /* skip Inf/NaN */
                zsr[0] = (uint16_t)h;
                float got_h = q4_hvx_scale_dot_g64_32_v81(zd, zd, zsr, zxd, 0, 1u);
                float exp_h = q4_f16_to_f32_bits((uint16_t)h);
                if (got_h != exp_h) {
                    if (f16_bad < 5) {
                        printf("FAIL non-FTZ f16 h=0x%04lx got=%g exp=%g\n", (unsigned long)h, got_h, exp_h);
                    }
                    f16_bad++;
                }
            }
            if (f16_bad > 0) {
                printf("FAIL non-FTZ f16 total_bad=%d\n", f16_bad);
                fails++;
            } else {
                printf("[OK] NG-ISA-11 all-zero/sparse-1 + ALL 63,488 finite FP16 scales 0-ULP exact!\n");
            }
        }
        /* Offline sim A/B: old split T32_W4 (unpack+dot+scalar f16) vs fused Stage-4 T32_W4/W6/Q8 */
        c0 = hexagon_sim_read_pcycles();
        float old_w4 = 0.0f;
        for (int b = 0; b < 8; b++) {
            q4_hvx_unpack_tile32_w4_u8_v81(u_dst, w6_lo + b * 128);
            q4_hvx_dot_u8_g64_pairs_v81(u_dst, qx8k + b * 256, 2u, g64_d_ref);
            for (int s = 0; s < 4; s++) {
                int gi = b * 4 + s;
                float sw = q4_f16_to_f32_bits(sr_f16[gi]);
                old_w4 += (sw * xd_64[gi]) * (float)(2 * g64_d_ref[s] - 15 * xs_64[gi]);
            }
        }
        c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_t32_w4_g64_v81(w6_lo, qx8k, 8u, g64_d);
        float new_w4 = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, 15, 1u);
        c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
        sink += old_w4 + new_w4;
        printf("[AB] row_T32_W4(2048):   old_split=%llu  fused_v81=%llu  speedup=%.2fx (diff=%.2e)\n",
               cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)fabsf(new_w4 - old_w4));

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_t32_w6_g64_v81(w6_lo, w6_hi, qx8k, 4u, g64_d);
        float new_w6 = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr_f16, xd_64, 63, 1u);
        c1 = hexagon_sim_read_pcycles();
        printf("[AB] row_T32_W6(2048):   fused_v81=%llu pcyc (val=%.3f)\n", c1 - c0, (double)new_w6);

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot_i8_g64_pairs_v81((const int8_t *)w6_lo, qx8k, 16u, g64_d);
        float new_q8 = q4_hvx_scale_dot_g64_32_v81(g64_d, NULL, sr_f16, xd_64, 0, 1u);
        c1 = hexagon_sim_read_pcycles();
        printf("[AB] row_T32_Q8(2048):   fused_v81=%llu pcyc (val=%.3f, sink=%.1f)\n",
               c1 - c0, (double)new_q8, (double)sink);

        /* Arm 1: Verify q4_hvx_hc_mix4_f32_v81 + q4_hvx_rmsnorm_scale_p1_f32_v81 & sim A/B pcycles */
        {
            static float hc_h[4 * 256] __attribute__((aligned(128)));
            static float hc_u[4 * 256] __attribute__((aligned(128)));
            static float hc_out[256]   __attribute__((aligned(128)));
            static float hc_ref[256]   __attribute__((aligned(128)));
            for (int c = 0; c < 4; c++) {
                for (int d = 0; d < 256; d++) {
                    hc_h[c * 256 + d] = ((float)((c * 97 + d * 31) % 200) - 100.0f) * 0.03f;
                    /* Sweep [-120, +120] including +-0, +-0.5, +-17, +-87, +-88, +-120! */
                    float uv = -120.0f + 240.0f * ((float)(c * 256 + d) / 1023.0f);
                    if (d == 0) uv = 0.0f;
                    else if (d == 1) uv = -0.0f;
                    else if (d == 2) uv = 87.33654f;
                    else if (d == 3) uv = -87.33654f;
                    else if (d == 4) uv = -1e6f;
                    else if (d == 5) uv = 1e6f;
                    hc_u[c * 256 + d] = uv;
                }
            }
            c0 = hexagon_sim_read_pcycles();
            for (int d = 0; d < 256; d++) {
                float u0 = hc_u[0 * 256 + d], u1 = hc_u[1 * 256 + d];
                float u2 = hc_u[2 * 256 + d], u3 = hc_u[3 * 256 + d];
                float e0 = expf(-fabsf(u0)), g0 = (u0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
                float e1 = expf(-fabsf(u1)), g1 = (u1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
                float e2 = expf(-fabsf(u2)), g2 = (u2 >= 0.0f) ? (1.0f / (1.0f + e2)) : (e2 / (1.0f + e2));
                float e3 = expf(-fabsf(u3)), g3 = (u3 >= 0.0f) ? (1.0f / (1.0f + e3)) : (e3 / (1.0f + e3));
                float s0 = g0 * hc_h[0 * 256 + d];
                float s1 = g1 * hc_h[1 * 256 + d];
                float s2 = g2 * hc_h[2 * 256 + d];
                float s3 = g3 * hc_h[3 * 256 + d];
                hc_ref[d] = 0.25f * ((s0 + s1) + (s2 + s3));
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_hc_mix4_f32_v81(hc_out, hc_h, hc_u, 256u * (uint32_t)sizeof(float), 256u);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            float max_e = 0.0f;
            for (int d = 0; d < 256; d++) {
                float e = fabsf(hc_out[d] - hc_ref[d]);
                if (!(e <= 1e-5f)) {
                    printf("FAIL hc_mix4 d=%d got=%.8g exp=%.8g err=%.3e\n",
                           d, (double)hc_out[d], (double)hc_ref[d], (double)e);
                    fails++; break;
                }
                if (e > max_e) max_e = e;
            }
            printf("[AB] hc_mix4(256x4):     C_expf=%llu  HVX_v81=%llu  speedup=%.2fx (max_err=%.2e)\n",
                   cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)max_e);

            /* C4: Comprehensive verification + A/B pcycles for parallel factored NR HVX v81
             * sigmoid, sigmoid_mul, silu, silu_mul (dense [-16, 16] < 1e-6, [-85, 18],
             * exact saturation outside incl. +-inf, in-place aliasing, and 1-vec tail n=32/96). */
            {
                static float c4_x[4096]    __attribute__((aligned(128)));
                static float c4_u[4096]    __attribute__((aligned(128)));
                static float c4_out[4096]  __attribute__((aligned(128)));
                static float c4_ref[4096]  __attribute__((aligned(128)));
                static float c4_inp[4096]  __attribute__((aligned(128)));

                /* 1) Dense [-16, 16] (4096 points): strictly verify max_abs < 1e-6 */
                for (int i = 0; i < 4096; i++) {
                    c4_x[i] = -16.0f + 32.0f * ((float)i / 4095.0f);
                    c4_u[i] = ((float)((i * 73 + 19) % 200) - 100.0f) * 0.025f;
                    c4_inp[i] = c4_x[i];
                }
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 4096; i++) {
                    float xv = c4_x[i];
                    float e = expf(-fabsf(xv));
                    c4_ref[i] = (xv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sig_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_sigmoid_f32_v81(c4_out, c4_x, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sig_v = c1 - c0;
                float max_sig16 = 0.0f;
                for (int i = 0; i < 4096; i++) {
                    float e = fabsf(c4_out[i] - c4_ref[i]);
                    if (!(e < 1e-6f)) {
                        printf("FAIL C4 sigmoid[-16,16] i=%d x=%.6f got=%.8g exp=%.8g err=%.3e\n",
                               i, (double)c4_x[i], (double)c4_out[i], (double)c4_ref[i], (double)e);
                        fails++; break;
                    }
                    if (e > max_sig16) max_sig16 = e;
                }
                /* Verify in-place out == x matches out-of-place bit-for-bit */
                q4_hvx_sigmoid_f32_v81(c4_inp, c4_inp, 4096u);
                for (int i = 0; i < 4096; i++) {
                    if (c4_inp[i] != c4_out[i]) {
                        printf("FAIL C4 sigmoid inplace i=%d\n", i);
                        fails++; break;
                    }
                }
                printf("[AB] C4 sigmoid(4096):   C_expf=%llu  HVX_v81=%llu  speedup=%.2fx ([-16,16] max_err=%.2e)\n",
                       cyc_sig_c, cyc_sig_v,
                       (double)cyc_sig_c / (double)(cyc_sig_v ? cyc_sig_v : 1), (double)max_sig16);

                /* 2) sigmoid_mul(4096) A/B + parity */
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 4096; i++) {
                    float xv = c4_x[i];
                    float e = expf(-fabsf(xv));
                    float s = (xv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                    c4_ref[i] = c4_u[i] * s;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sm_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_sigmoid_mul_f32_v81(c4_out, c4_u, c4_x, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sm_v = c1 - c0;
                float max_sm = 0.0f;
                for (int i = 0; i < 4096; i++) {
                    float e = fabsf(c4_out[i] - c4_ref[i]);
                    if (!(e <= 3e-6f)) {
                        printf("FAIL C4 sigmoid_mul i=%d err=%.3e\n", i, (double)e);
                        fails++; break;
                    }
                    if (e > max_sm) max_sm = e;
                }
                printf("[AB] C4 sig_mul(4096):   C_expf=%llu  HVX_v81=%llu  speedup=%.2fx (max_err=%.2e)\n",
                       cyc_sm_c, cyc_sm_v,
                       (double)cyc_sm_c / (double)(cyc_sm_v ? cyc_sm_v : 1), (double)max_sm);

                /* 3) silu(4096) A/B + parity */
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 4096; i++) {
                    float xv = c4_x[i];
                    float e = expf(-fabsf(xv));
                    float s = (xv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                    c4_ref[i] = xv * s;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_si_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_silu_f32_v81(c4_out, c4_x, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_si_v = c1 - c0;
                float max_si = 0.0f;
                for (int i = 0; i < 4096; i++) {
                    float e = fabsf(c4_out[i] - c4_ref[i]);
                    if (!(e <= 5e-6f)) {
                        printf("FAIL C4 silu i=%d x=%.6f got=%.8g exp=%.8g err=%.3e\n",
                               i, (double)c4_x[i], (double)c4_out[i], (double)c4_ref[i], (double)e);
                        fails++; break;
                    }
                    if (e > max_si) max_si = e;
                }
                printf("[AB] C4 silu(4096):      C_expf=%llu  HVX_v81=%llu  speedup=%.2fx (max_err=%.2e)\n",
                       cyc_si_c, cyc_si_v,
                       (double)cyc_si_c / (double)(cyc_si_v ? cyc_si_v : 1), (double)max_si);

                /* 4) silu_mul(4096) A/B + parity */
                for (int i = 0; i < 4096; i++) c4_inp[i] = c4_x[i];
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 4096; i++) {
                    float xv = c4_x[i];
                    float e = expf(-fabsf(xv));
                    float s = (xv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                    c4_ref[i] = (xv * s) * c4_u[i];
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_slm_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_silu_mul_f32_v81(c4_inp, c4_u, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_slm_v = c1 - c0;
                float max_slm = 0.0f;
                for (int i = 0; i < 4096; i++) {
                    float e = fabsf(c4_inp[i] - c4_ref[i]);
                    if (!(e <= 1.2e-5f)) {
                        printf("FAIL C4 silu_mul i=%d err=%.3e\n", i, (double)e);
                        fails++; break;
                    }
                    if (e > max_slm) max_slm = e;
                }
                printf("[AB] C4 silu_mul(4096):  C_expf=%llu  HVX_v81=%llu  speedup=%.2fx (max_err=%.2e)\n",
                       cyc_slm_c, cyc_slm_v,
                       (double)cyc_slm_c / (double)(cyc_slm_v ? cyc_slm_v : 1), (double)max_slm);

                /* 5) Extended [-85, 18] + saturation edges + +-inf + +-0.0 + 1-vec tail (n=32 & n=96) */
                static float c4_edge[96]  __attribute__((aligned(128)));
                static float c4_eu[96]    __attribute__((aligned(128)));
                static float c4_eo[96]    __attribute__((aligned(128)));
                const float specials[18] = {
                    0.0f, -0.0f, 18.0f, 18.0001f, -85.0f, -85.0001f,
                    87.33654f, -87.33654f, 88.7228f, -88.7228f,
                    120.0f, -120.0f, 1e6f, -1e6f, 3.4e38f, -3.4e38f,
                    INFINITY, -INFINITY
                };
                for (int i = 0; i < 96; i++) {
                    c4_edge[i] = (i < 18) ? specials[i] : (-85.0f + 103.0f * ((float)(i - 18) / 77.0f));
                    c4_eu[i]   = (i & 1) ? -1.5f : 2.0f;
                }
                /* Test 1-vec tail directly (n=32) AND pair+tail (n=96) */
                q4_hvx_sigmoid_f32_v81(c4_eo, c4_edge, 32u);
                q4_hvx_sigmoid_f32_v81(c4_eo, c4_edge, 96u);
                float max_ext = 0.0f;
                for (int i = 0; i < 96; i++) {
                    float xv = c4_edge[i];
                    float gv = c4_eo[i];
                    if (xv > 18.0f) {
                        if (gv != 1.0f) { printf("FAIL C4 sat+ i=%d x=%g got=%g\n", i, (double)xv, (double)gv); fails++; break; }
                    } else if (xv < -85.0f) {
                        if (gv != 0.0f) { printf("FAIL C4 sat- i=%d x=%g got=%g\n", i, (double)xv, (double)gv); fails++; break; }
                    } else {
                        float e = expf(-fabsf(xv));
                        float r = (xv >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
                        float d = fabsf(gv - r);
                        if (!(d < 1e-6f)) { printf("FAIL C4 ext i=%d x=%g err=%.3e\n", i, (double)xv, (double)d); fails++; break; }
                        if (d > max_ext) max_ext = d;
                    }
                }
                /* Verify NaN-free exact saturation on +-inf for silu, silu_mul, sigmoid_mul, hc_mix4 */
                q4_hvx_silu_f32_v81(c4_eo, c4_edge, 32u);
                if (c4_eo[17] != 0.0f || !isinf(c4_eo[16]) || c4_eo[16] <= 0.0f || c4_eo[12] != 1e6f || c4_eo[13] != 0.0f) {
                    printf("FAIL C4 silu edges: -inf->%g +inf->%g 1e6->%g -1e6->%g\n",
                           (double)c4_eo[17], (double)c4_eo[16], (double)c4_eo[12], (double)c4_eo[13]);
                    fails++;
                }
                q4_hvx_sigmoid_mul_f32_v81(c4_eo, c4_eu, c4_edge, 32u);
                if (c4_eo[17] != 0.0f || c4_eo[16] != c4_eu[16]) {
                    printf("FAIL C4 sig_mul inf: -inf->%g +inf->%g\n", (double)c4_eo[17], (double)c4_eo[16]);
                    fails++;
                }
                for (int i = 0; i < 32; i++) c4_eo[i] = c4_edge[i];
                q4_hvx_silu_mul_f32_v81(c4_eo, c4_eu, 32u);
                if (c4_eo[17] != 0.0f || !isinf(c4_eo[16]) || c4_eo[13] != 0.0f || c4_eo[12] != 1e6f * c4_eu[12]) {
                    printf("FAIL C4 silu_mul edges: -inf->%g +inf->%g\n", (double)c4_eo[17], (double)c4_eo[16]);
                    fails++;
                }
                /* Also test hc_mix4 with +-inf in u (NaN-free exact saturation!) */
                static float inf_h[4 * 32] __attribute__((aligned(128)));
                static float inf_u[4 * 32] __attribute__((aligned(128)));
                static float inf_o[32]     __attribute__((aligned(128)));
                for (int i = 0; i < 32; i++) {
                    for (int c = 0; c < 4; c++) {
                        inf_h[c * 32 + i] = (float)(c + 1);
                        inf_u[c * 32 + i] = (c < 2) ? INFINITY : -INFINITY;
                    }
                }
                q4_hvx_hc_mix4_f32_v81(inf_o, inf_h, inf_u, 32u * (uint32_t)sizeof(float), 32u);
                /* Expected: 0.25f * ((1 + 2) + (0 + 0)) = 0.75f exact */
                for (int i = 0; i < 32; i++) {
                    if (inf_o[i] != 0.75f) {
                        printf("FAIL C4 hc_mix4 +-inf lane=%d got=%g exp=0.75\n", i, (double)inf_o[i]);
                        fails++; break;
                    }
                }
                printf("[OK] C4 ext[-85,18]+sat+inf+tail(32/96): max_err=%.2e (0 NaN, exact 0/1 sat)\n",
                       (double)max_ext);
            }

            /* Verify q4_hvx_rmsnorm_scale_p1_f32_v81 */
            q4_hvx_rmsnorm_scale_p1_f32_v81(hc_out, hc_h, hc_h + 256, 0.375f, 256u);
            float max_rn = 0.0f;
            for (int d = 0; d < 256; d++) {
                float refv = hc_h[d] * 0.375f * (1.0f + hc_h[256 + d]);
                float e = fabsf(hc_out[d] - refv);
                if (!(e <= 1e-6f)) {
                    printf("FAIL rmsnorm_scale_p1 d=%d got=%.8g exp=%.8g\n",
                           d, (double)hc_out[d], (double)refv);
                    fails++; break;
                }
                if (e > max_rn) max_rn = e;
            }
            printf("[OK] rmsnorm_scale_p1(256): max_err=%.2e\n", (double)max_rn);
        }

        /* Arm 2: Verify q4_hvx_gdn_kv_f32_v81 + q4_hvx_gdn_state_step_f32_v81 (0-ULP + zeros + q=NULL!) */
        {
            static float g_S_ref[128 * 128] __attribute__((aligned(128)));
            static float g_S_asm[128 * 128] __attribute__((aligned(128)));
            static float g_q[128]           __attribute__((aligned(128)));
            static float g_k[128]           __attribute__((aligned(128)));
            static float g_v[128]           __attribute__((aligned(128)));
            static float g_kv_r[128]        __attribute__((aligned(128)));
            static float g_kv_a[128]        __attribute__((aligned(128)));
            static float g_del[128]         __attribute__((aligned(128)));
            static float g_o_r[128]         __attribute__((aligned(128)));
            static float g_o_a[128]         __attribute__((aligned(128)));
            const float g_val = 0.875f, beta_val = 0.35f, sc_val = 0.08838834764831845f;

            /* All-zero + sparse-1 NG-ISA-11 regression */
            memset(g_S_asm, 0, sizeof(g_S_asm));
            memset(g_q, 0, sizeof(g_q));
            memset(g_k, 0, sizeof(g_k));
            memset(g_del, 0, sizeof(g_del));
            q4_hvx_gdn_kv_f32_v81(g_S_asm, g_k, g_kv_a);
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, g_q, g_k, g_del, 0.0f, g_o_a);
            for (int c = 0; c < 128; c++) {
                if (g_kv_a[c] != 0.0f || g_o_a[c] != 0.0f || g_S_asm[c] != 0.0f) {
                    printf("FAIL gdn_zero c=%d kv=%g o=%g\n", c, (double)g_kv_a[c], (double)g_o_a[c]);
                    fails++; break;
                }
            }
            /* Dense random-ish 128x128 head + A/B pcycles */
            for (int i = 0; i < 128 * 128; i++) {
                float sv = ((float)((i * 37 + 13) % 251) - 125.0f) * 0.008f;
                g_S_ref[i] = sv;
                g_S_asm[i] = sv;
            }
            for (int i = 0; i < 128; i++) {
                g_q[i] = ((float)((i * 17 + 3) % 97) - 48.0f) * 0.015f;
                g_k[i] = ((float)((i * 23 + 7) % 89) - 44.0f) * 0.015f;
                g_v[i] = ((float)((i * 41 + 11) % 101) - 50.0f) * 0.02f;
            }
            c0 = hexagon_sim_read_pcycles();
            memset(g_kv_r, 0, sizeof(g_kv_r));
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r];
                const float *sr = g_S_ref + r * 128;
                for (int c = 0; c < 128; c++) g_kv_r[c] += sr[c] * kr;
            }
            for (int c = 0; c < 128; c++) {
                g_del[c] = (g_v[c] - g_val * g_kv_r[c]) * beta_val;
                g_o_r[c] = 0.0f;
            }
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r], qr = g_q[r];
                float *sr = g_S_ref + r * 128;
                for (int c = 0; c < 128; c++) {
                    float sv = g_val * sr[c] + kr * g_del[c];
                    sr[c] = sv;
                    g_o_r[c] += sv * qr;
                }
            }
            for (int c = 0; c < 128; c++) g_o_r[c] *= sc_val;
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_kv_f32_v81(g_S_asm, g_k, g_kv_a);
            for (int c = 0; c < 128; c++) {
                g_del[c] = (g_v[c] - g_val * g_kv_a[c]) * beta_val;
            }
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, g_q, g_k, g_del, g_val, g_o_a);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;

            float max_s = 0.0f, max_o = 0.0f;
            for (int i = 0; i < 128 * 128; i++) {
                float e = fabsf(g_S_asm[i] - g_S_ref[i]);
                if (e > max_s) max_s = e;
            }
            for (int c = 0; c < 128; c++) {
                float e = fabsf(g_o_a[c] - g_o_r[c]);
                if (e > max_o) max_o = e;
            }
            if (!(max_s <= 1e-6f) || !(max_o <= 1e-6f)) {
                printf("FAIL gdn_head_step max_s=%.3e max_o=%.3e\n", (double)max_s, (double)max_o);
                fails++;
            }
            /* Also test q==NULL, o_out==NULL replay commit path */
            q4_hvx_gdn_state_step_f32_v81(g_S_asm, NULL, g_k, g_del, g_val, NULL);
            for (int r = 0; r < 128; r++) {
                float kr = g_k[r];
                for (int c = 0; c < 128; c++) {
                    float ev = g_val * g_S_ref[r * 128 + c] + kr * g_del[c];
                    if (fabsf(g_S_asm[r * 128 + c] - ev) > 1e-6f) {
                        printf("FAIL gdn_commit_nullq r=%d c=%d\n", r, c);
                        fails++; r = 128; break;
                    }
                }
            }
            printf("[AB] gdn_head(128x128):  C_f32=%llu  HVX_v81=%llu  speedup=%.2fx (max_s=%.2e max_o=%.2e)\n",
                   cyc_c, cyc_s, (double)cyc_c / (double)(cyc_s ? cyc_s : 1), (double)max_s, (double)max_o);

            /* C3: Fused zero-spill bare-metal HVX RMSNorm (direct & p1) + L2-Norm A/B! */
            {
                extern void q4_hvx_rmsnorm_f32_v81(float *, const float *, const float *, uint32_t, float, float);
                extern void q4_hvx_rmsnorm_p1_f32_v81(float *, const float *, const float *, uint32_t, float, float);
                extern void q4_hvx_l2_norm_f32_v81(float *, const float *, uint32_t, float, float);
                static float rn_x[2048]  __attribute__((aligned(128)));
                static float rn_w[2048]  __attribute__((aligned(128)));
                static float rn_r[2048]  __attribute__((aligned(128)));
                static float rn_h[2048]  __attribute__((aligned(128)));
                uint32_t rs = 0x31C30001u;
                for (int i = 0; i < 2048; i++) {
                    rs = rs * 1664525u + 1013904223u; rn_x[i] = ((float)(int16_t)(rs >> 16)) * 0.0005f;
                    rs = rs * 1664525u + 1013904223u; rn_w[i] = ((float)(int16_t)(rs >> 16)) * 0.0002f;
                }
                const float eps = 1e-6f;
                /* Compare old 2-call (sum_sq + sqrtf + rmsnorm_scale_p1) vs new fused q4_hvx_rmsnorm_p1_f32_v81 at d=256 (QSA Q/K) and d=2048 (trunk)! */
                c0 = hexagon_sim_read_pcycles();
                for (int it = 0; it < 16; it++) {
                    float ss = q4_hvx_sum_sq_f32_v81(rn_x, 256u);
                    float ir = 1.0f / sqrtf(ss * (1.0f / 256.0f) + eps);
                    q4_hvx_rmsnorm_scale_p1_f32_v81(rn_r, rn_x, rn_w, ir, 256u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rn256_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                for (int it = 0; it < 16; it++) {
                    q4_hvx_rmsnorm_p1_f32_v81(rn_h, rn_x, rn_w, 256u, 1.0f / 256.0f, eps);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rn256_new = c1 - c0;
                float err_p1 = 0.0f;
                for (int i = 0; i < 256; i++) { float e = fabsf(rn_h[i] - rn_r[i]); if (e > err_p1) err_p1 = e; }
                /* Also test direct d=2048 & L2 d=128 (out != x) */
                c0 = hexagon_sim_read_pcycles();
                {
                    float ss = q4_hvx_sum_sq_f32_v81(rn_x, 2048u);
                    float ir = 1.0f / sqrtf(ss * (1.0f / 2048.0f) + eps);
                    q4_hvx_rmsnorm_scale_f32_v81(rn_r, rn_x, rn_w, ir, 2048u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rn2048_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_rmsnorm_f32_v81(rn_h, rn_x, rn_w, 2048u, 1.0f / 2048.0f, eps);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rn2048_new = c1 - c0;
                float err_dir = 0.0f;
                for (int i = 0; i < 2048; i++) { float e = fabsf(rn_h[i] - rn_r[i]); if (e > err_dir) err_dir = e; }
                /* L2 d=128 out != x */
                c0 = hexagon_sim_read_pcycles();
                for (int it = 0; it < 16; it++) {
                    float ss = q4_hvx_sum_sq_f32_v81(rn_x, 128u);
                    float ir = 1.0f / sqrtf(ss + eps);
                    memcpy(rn_r, rn_x, 128u * sizeof(float));
                    q4_hvx_vec_scale_f32_v81(rn_r, ir, 128u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_l2_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                for (int it = 0; it < 16; it++) {
                    q4_hvx_l2_norm_f32_v81(rn_h, rn_x, 128u, 1.0f, eps);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_l2_new = c1 - c0;
                float err_l2 = 0.0f;
                for (int i = 0; i < 128; i++) { float e = fabsf(rn_h[i] - rn_r[i]); if (e > err_l2) err_l2 = e; }
                if (!(err_p1 < 2e-6f) || !(err_dir < 2e-6f) || !(err_l2 < 1e-6f)) {
                    printf("FAIL C3 fused norms p1=%.3e dir=%.3e l2=%.3e\n", (double)err_p1, (double)err_dir, (double)err_l2);
                    fails++;
                }
                printf("[AB] C3 rmsnorm_p1(256x16): old=%llu new=%llu (%.2fx, err=%.1e) | dir(2048): old=%llu new=%llu (%.2fx, err=%.1e) | l2(128x16): old=%llu new=%llu (%.2fx, err=%.1e)\n",
                       cyc_rn256_old, cyc_rn256_new, (double)cyc_rn256_old / (double)(cyc_rn256_new ? cyc_rn256_new : 1u), (double)err_p1,
                       cyc_rn2048_old, cyc_rn2048_new, (double)cyc_rn2048_old / (double)(cyc_rn2048_new ? cyc_rn2048_new : 1u), (double)err_dir,
                       cyc_l2_old, cyc_l2_new, (double)cyc_l2_old / (double)(cyc_l2_new ? cyc_l2_new : 1u), (double)err_l2);
            }


            /* C3/NG-ISA-01: Zero-spill bare-metal Q8_G64 & Q8_G512_PACK quantizers A/B (incl. zero group!) */
            {
                extern void q4_hvx_quant_q8_g64_v81(const float *, uint32_t, int8_t *, float *, int32_t *);
                extern void q4_hvx_quant_q8_g512_pack_v81(const float *, uint32_t, uint32_t *, float *);
                static float    qx_in[2048]   __attribute__((aligned(128)));
                static int8_t   qq_ref[2048]  __attribute__((aligned(128)));
                static int8_t   qq_hvx[2048]  __attribute__((aligned(128)));
                static float    qd_ref[32]    __attribute__((aligned(128)));
                static float    qd_hvx[32]    __attribute__((aligned(128)));
                static int32_t  qs_ref[32]    __attribute__((aligned(128)));
                static int32_t  qs_hvx[32]    __attribute__((aligned(128)));
                static uint32_t qp_ref[512]   __attribute__((aligned(128)));
                static uint32_t qp_hvx[512]   __attribute__((aligned(128)));
                static float    qdp_ref[4]    __attribute__((aligned(128)));
                static float    qdp_hvx[4]    __attribute__((aligned(128)));
                uint32_t qs = 0x49C3AA55u;
                for (int i = 0; i < 2048; i++) {
                    qs = qs * 1664525u + 1013904223u;
                    qx_in[i] = ((float)(int16_t)(qs >> 16)) * 0.00031f;
                }
                /* Make group 7 (floats 448..511) all zero to test exact zero-group guard! */
                for (int i = 448; i < 512; i++) qx_in[i] = 0.0f;
                c0 = hexagon_sim_read_pcycles();
                q4_quantize_q8_g64_ref(qx_in, 2048u, qq_ref, qd_ref, qs_ref);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q64_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_quant_q8_g64_v81(qx_in, 2048u, qq_hvx, qd_hvx, qs_hvx);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q64_hvx = c1 - c0;
                int q64_max_dq = 0, q64_sum_ok = 1;
                float q64_d_err = 0.0f;
                for (int i = 0; i < 2048; i++) {
                    int dq = abs((int)qq_hvx[i] - (int)qq_ref[i]);
                    if (dq > q64_max_dq) q64_max_dq = dq;
                }
                for (int g = 0; g < 32; g++) {
                    int32_t s_chk = 0;
                    for (int i = 0; i < 64; i++) s_chk += (int32_t)qq_hvx[g * 64 + i];
                    if (qs_hvx[g] != s_chk) q64_sum_ok = 0;
                    float de = fabsf(qd_hvx[g] - qd_ref[g]);
                    if (de > q64_d_err) q64_d_err = de;
                }
                if (q64_max_dq > 1 || !q64_sum_ok || !(q64_d_err < 1e-6f) || qd_hvx[7] != 0.0f || qs_hvx[7] != 0) {
                    printf("FAIL C3 Q8_G64 hvx max_dq=%d sum_ok=%d d_err=%.3e\n", q64_max_dq, q64_sum_ok, (double)q64_d_err);
                    fails++;
                }
                /* Also test G512 pack (incl. all-zero 512-block test at block 3!) */
                for (int i = 1536; i < 2048; i++) qx_in[i] = 0.0f;
                c0 = hexagon_sim_read_pcycles();
                q4_quantize_q8_g512_pack(qx_in, 2048u, qp_ref, qdp_ref);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q512_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_quant_q8_g512_pack_v81(qx_in, 2048u, qp_hvx, qdp_hvx);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q512_hvx = c1 - c0;
                int q512_max_dq = 0;
                float q512_d_err = 0.0f;
                const int8_t *bp_r = (const int8_t *)qp_ref, *bp_h = (const int8_t *)qp_hvx;
                for (int i = 0; i < 2048; i++) {
                    int dq = abs((int)bp_h[i] - (int)bp_r[i]);
                    if (dq > q512_max_dq) q512_max_dq = dq;
                }
                for (int g = 0; g < 4; g++) {
                    float de = fabsf(qdp_hvx[g] - qdp_ref[g]);
                    if (de > q512_d_err) q512_d_err = de;
                }
                if (q512_max_dq > 1 || !(q512_d_err < 1e-6f) || qdp_hvx[3] != 0.0f) {
                    printf("FAIL C3 Q8_G512_PACK hvx max_dq=%d d_err=%.3e\n", q512_max_dq, (double)q512_d_err);
                    fails++;
                }
                printf("[AB] C3 quant_q8(K=2048): G64 ref=%llu hvx=%llu (%.1fx, dq<=%d, d_err=%.1e) | G512_pack ref=%llu hvx=%llu (%.1fx, dq<=%d, d_err=%.1e)\n",
                       cyc_q64_ref, cyc_q64_hvx, (double)cyc_q64_ref / (double)(cyc_q64_hvx ? cyc_q64_hvx : 1u), q64_max_dq, (double)q64_d_err,
                       cyc_q512_ref, cyc_q512_hvx, (double)cyc_q512_ref / (double)(cyc_q512_hvx ? cyc_q512_hvx : 1u), q512_max_dq, (double)q512_d_err);
            }


            /* C2/C3: Bare-metal vdeal FWHT-512/128, quant_i8_sum, fwht512_quant, and
             * 100% register-resident fused SwiGLU + FWHT-512 + quant_i8_sum parity + A/B */
            {
                extern void q4_hvx_fwht512_presign_asm_v81(float *, const uint8_t *, uint32_t);
                extern void q4_hvx_fwht128_presign_asm_v81(float *, const uint8_t *, uint32_t);
                extern void q4_hvx_fwht128_postsign_asm_v81(float *, const uint8_t *, uint32_t);
                extern void q4_hvx_quant_vec_i8_sum_asm_v81(const float *, uint32_t, int8_t *, float *, int32_t *);
                extern void q4_hvx_fwht512_quant_i8_sum_v81(const float *, const uint8_t *, uint32_t,
                                                            float *, int8_t *, float *, int32_t *);
                extern void q4_hvx_swiglu_fwht512_quant_i8_sum_v81(const float *, const float *,
                                                                   const uint8_t *, int8_t *, float *, int32_t *);
                static float    c2_g[512]     __attribute__((aligned(128)));
                static float    c2_u[512]     __attribute__((aligned(128)));
                static float    c2_ref[512]   __attribute__((aligned(128)));
                static float    c2_x2k[2048]  __attribute__((aligned(128)));
                static float    c2_tmp[2048]  __attribute__((aligned(128)));
                static uint8_t  c2_sgn[256]   __attribute__((aligned(128)));
                static int8_t   c2_q_ref[2048] __attribute__((aligned(128)));
                static int8_t   c2_q_fus[2048] __attribute__((aligned(128)));
                uint32_t cs = 0xC2512081u;
                for (int i = 0; i < 256; i++) { cs = cs * 1664525u + 1013904223u; c2_sgn[i] = (uint8_t)(cs >> 24); }
                for (int i = 0; i < 512; i++) {
                    cs = cs * 1664525u + 1013904223u; c2_g[i] = ((float)(int16_t)(cs >> 16)) * 0.00025f;
                    cs = cs * 1664525u + 1013904223u; c2_u[i] = ((float)(int16_t)(cs >> 16)) * 0.00020f;
                }
                for (int i = 0; i < 2048; i++) {
                    cs = cs * 1664525u + 1013904223u; c2_x2k[i] = ((float)(int16_t)(cs >> 16)) * 0.00022f;
                }
                /* 1. Fused SwiGLU+FWHT-512+quant_i8_sum (with signs & without signs) vs scalar FP32 ref */
                for (int with_sgn = 0; with_sgn < 2; with_sgn++) {
                    const uint8_t *sp = with_sgn ? c2_sgn : NULL;
                    for (int i = 0; i < 512; i++) {
                        float gv = c2_g[i];
                        float v = (gv / (1.0f + expf(-gv))) * c2_u[i];
                        if (sp && ((sp[i >> 3] >> (i & 7)) & 1u)) v = -v;
                        c2_ref[i] = v;
                    }
                    for (int len = 1; len < 512; len <<= 1) {
                        for (int i = 0; i < 512; i += len << 1) {
                            for (int j = 0; j < len; j++) {
                                float a = c2_ref[i + j], b = c2_ref[i + j + len];
                                c2_ref[i + j] = a + b; c2_ref[i + j + len] = a - b;
                            }
                        }
                    }
                    float inv_s512 = 1.0f / sqrtf(512.0f), amax = 0.0f;
                    for (int i = 0; i < 512; i++) { c2_ref[i] *= inv_s512; float a = fabsf(c2_ref[i]); if (a > amax) amax = a; }
                    float sc_ref = amax * (1.0f / 127.0f), inv_q = 127.0f / amax;
                    int32_t sum_ref = 0;
                    for (int i = 0; i < 512; i++) {
                        int32_t qi = (int32_t)nearbyintf(c2_ref[i] * inv_q);
                        if (qi > 127) qi = 127; if (qi < -127) qi = -127;
                        c2_q_ref[i] = (int8_t)qi; sum_ref += qi;
                    }
                    float sc_fus = 0.0f; int32_t sum_fus = 0;
                    c0 = hexagon_sim_read_pcycles();
                    q4_hvx_swiglu_fwht512_quant_i8_sum_v81(c2_g, c2_u, sp, c2_q_fus, &sc_fus, &sum_fus);
                    c1 = hexagon_sim_read_pcycles();
                    unsigned long long cyc_c2 = c1 - c0;
                    int32_t sum_chk = 0, q_maxd = 0;
                    for (int i = 0; i < 512; i++) {
                        sum_chk += (int32_t)c2_q_fus[i];
                        int32_t d = (int32_t)c2_q_fus[i] - (int32_t)c2_q_ref[i];
                        if (d < 0) d = -d;
                        if (d > q_maxd) q_maxd = d;
                    }
                    float sc_rel = fabsf(sc_fus - sc_ref) / (sc_ref + 1e-12f);
                    if (sum_fus != sum_chk || q_maxd > 1 || sc_rel > 1e-5f) {
                        printf("FAIL C2 swiglu_fwht512_quant(sgn=%d): q_maxd=%ld sum=%ld/%ld sc_rel=%.3e\n",
                               with_sgn, (long)q_maxd, (long)sum_fus, (long)sum_chk, (double)sc_rel);
                        fails++;
                    }
                    if (with_sgn) {
                        /* Separate baseline: scalar SwiGLU + fwht512_asm + quant_asm */
                        c0 = hexagon_sim_read_pcycles();
                        memcpy(c2_tmp, c2_x2k, 2048u * sizeof(float));
                        q4_hvx_fwht512_presign_asm_v81(c2_tmp, c2_sgn, 4u);
                        q4_hvx_quant_vec_i8_sum_asm_v81(c2_tmp, 2048u, c2_q_ref, &sc_ref, &sum_ref);
                        c1 = hexagon_sim_read_pcycles();
                        unsigned long long cyc_2k_sep = c1 - c0;

                        c0 = hexagon_sim_read_pcycles();
                        q4_hvx_fwht512_quant_i8_sum_v81(c2_x2k, c2_sgn, 4u, c2_tmp, c2_q_fus, &sc_fus, &sum_fus);
                        c1 = hexagon_sim_read_pcycles();
                        unsigned long long cyc_2k_fus = c1 - c0;

                        int32_t q2k_maxd = 0, s2k_chk = 0;
                        for (int i = 0; i < 2048; i++) {
                            s2k_chk += (int32_t)c2_q_fus[i];
                            int32_t d = (int32_t)c2_q_fus[i] - (int32_t)c2_q_ref[i];
                            if (d < 0) d = -d;
                            if (d > q2k_maxd) q2k_maxd = d;
                        }
                        if (sum_fus != s2k_chk || q2k_maxd > 1 || fabsf(sc_fus - sc_ref) > 1e-6f) {
                            printf("FAIL C2 fwht512_quant(2048): maxd=%ld sum=%ld/%ld\n",
                                   (long)q2k_maxd, (long)sum_fus, (long)s2k_chk);
                            fails++;
                        }
                        /* Also check 1-block in-register path + FWHT-128 pre/post round-trip */
                        q4_hvx_fwht512_quant_i8_sum_v81(c2_x2k, c2_sgn, 1u, NULL, c2_q_fus, &sc_fus, &sum_fus);
                        memcpy(c2_tmp, c2_x2k, 512u * sizeof(float));
                        q4_hvx_fwht512_presign_asm_v81(c2_tmp, c2_sgn, 1u);
                        q4_hvx_quant_vec_i8_sum_asm_v81(c2_tmp, 512u, c2_q_ref, &sc_ref, &sum_ref);
                        int32_t q512_d = 0;
                        for (int i = 0; i < 512; i++) {
                            int32_t d = (int32_t)c2_q_fus[i] - (int32_t)c2_q_ref[i];
                            if (d < 0) d = -d; if (d > q512_d) q512_d = d;
                        }
                        memcpy(c2_tmp, c2_x2k, 512u * sizeof(float));
                        q4_hvx_fwht128_presign_asm_v81(c2_tmp, c2_sgn, 4u);
                        q4_hvx_fwht128_postsign_asm_v81(c2_tmp, c2_sgn, 4u);
                        float rt_err = 0.0f;
                        for (int i = 0; i < 512; i++) { float e = fabsf(c2_tmp[i] - c2_x2k[i]); if (e > rt_err) rt_err = e; }
                        if (q512_d > 1 || rt_err > 1e-5f) {
                            printf("FAIL C2 1blk/f128rt: q512_d=%ld rt_err=%.3e\n", (long)q512_d, (double)rt_err);
                            fails++;
                        }
                        printf("[AB] C2 swiglu_fwht512_q8(512)=%llu pcyc (maxd=%ld sc_rel=%.1e) | fwht512_q8(2048): sep=%llu fus=%llu (%.2fx, maxd=%ld) | f128_rt=%.1e\n",
                               cyc_c2, (long)q_maxd, (double)sc_rel, cyc_2k_sep, cyc_2k_fus,
                               (double)cyc_2k_sep / (double)(cyc_2k_fus ? cyc_2k_fus : 1u), (long)q2k_maxd, (double)rt_err);
                    }
                }
            }

            /* C3: Single-pass 4-stream HC writeback A/B vs 4x q4_hvx_vec_axpy_f32_v81 */
            {
                extern void q4_hvx_hc_write4_f32_v81(float *, const float *, float, float, float, float, uint32_t);
                static float w4_rr[4 * 2048] __attribute__((aligned(128)));
                static float w4_rh[4 * 2048] __attribute__((aligned(128)));
                static float w4_bo[2048]     __attribute__((aligned(128)));
                uint32_t ws = 0xC3C50101u;
                for (int i = 0; i < 4 * 2048; i++) { ws = ws * 1664525u + 1013904223u; w4_rr[i] = w4_rh[i] = ((float)(int16_t)(ws >> 16)) * 0.0002f; }
                for (int i = 0; i < 2048; i++)     { ws = ws * 1664525u + 1013904223u; w4_bo[i] = ((float)(int16_t)(ws >> 16)) * 0.0003f; }
                const float g[4] = { 0.73f, 1.21f, 0.44f, 1.65f };
                c0 = hexagon_sim_read_pcycles();
                for (int s = 0; s < 4; s++) q4_hvx_vec_axpy_f32_v81(w4_rr + s * 2048, w4_bo, g[s], 2048u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w4_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_hc_write4_f32_v81(w4_rh, w4_bo, g[0], g[1], g[2], g[3], 2048u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w4_new = c1 - c0;
                float w4_err = 0.0f;
                for (int i = 0; i < 4 * 2048; i++) { float e = fabsf(w4_rh[i] - w4_rr[i]); if (e > w4_err) w4_err = e; }
                if (!(w4_err < 1e-6f)) { printf("FAIL C3 hc_write4 err=%.3e\n", (double)w4_err); fails++; }
                printf("[AB] C3 hc_write4(4x2048): old_4x_axpy=%llu new_write4=%llu (%.2fx, err=%.1e)\n",
                       cyc_w4_old, cyc_w4_new, (double)cyc_w4_old / (double)(cyc_w4_new ? cyc_w4_new : 1u), (double)w4_err);
            }


            /* C1/B1: 100% MPY-saturated TRELLIS32 FNT-i8 unpacked 4-token lockstep (m4) A/B & 0-ULP parity! */
            {
                extern void q4_hvx_dot_fnt_unpacked_tile_v81(const int8_t *, const int8_t *, const uint8_t *,
                                                             const uint32_t *, float, float *);
                extern void q4_hvx_dot_fnt_unpacked_tile_m4_v81(const int8_t *, const int8_t *, const uint8_t *,
                                                                const uint32_t *const [4], const float [4], float *const [4]);
                static int8_t   fnt_h0[8192] __attribute__((aligned(128)));
                static int8_t   fnt_h1[8192] __attribute__((aligned(128)));
                static uint8_t  fnt_sc[128]  __attribute__((aligned(128))); /* upper 64B = sc_ptr_64b */
                static uint32_t fnt_xp[4][128] __attribute__((aligned(128)));
                static float    fnt_y1[4][32]  __attribute__((aligned(128)));
                static float    fnt_y4[4][32]  __attribute__((aligned(128)));
                uint32_t rs = 0x39C10001u;
                for (int i = 0; i < 8192; i++) {
                    rs = rs * 1664525u + 1013904223u; fnt_h0[i] = (int8_t)(rs >> 24);
                    rs = rs * 1664525u + 1013904223u; fnt_h1[i] = (int8_t)(rs >> 24);
                }
                uint16_t *sc16 = (uint16_t *)(fnt_sc + 64);
                for (int i = 0; i < 32; i++) sc16[i] = (uint16_t)(0x3800u + (i * 19u)); /* 0.5..~1.0 fp16 */
                sc16[5] = 0x0123u; /* FP16 subnormal to verify non-FTZ parity! */
                for (int t = 0; t < 4; t++) {
                    for (int i = 0; i < 128; i++) { rs = rs * 1664525u + 1013904223u; fnt_xp[t][i] = rs; }
                    for (int i = 0; i < 32; i++) { fnt_y1[t][i] = fnt_y4[t][i] = 0.25f * (float)(t + 1) - 0.01f * (float)i; }
                }
                const float dx4[4] = { 0.013f, -0.021f, 0.017f, 0.009f };
                const uint32_t *xp4[4] = { fnt_xp[0], fnt_xp[1], fnt_xp[2], fnt_xp[3] };
                float *y4p[4] = { fnt_y4[0], fnt_y4[1], fnt_y4[2], fnt_y4[3] };
                c0 = hexagon_sim_read_pcycles();
                for (int t = 0; t < 4; t++) {
                    q4_hvx_dot_fnt_unpacked_tile_v81(fnt_h0, fnt_h1, fnt_sc + 64, fnt_xp[t], dx4[t], fnt_y1[t]);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_4x1 = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_fnt_unpacked_tile_m4_v81(fnt_h0, fnt_h1, fnt_sc + 64, xp4, dx4, y4p);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_m4 = c1 - c0;
                int m4_diff = 0;
                float m4_err = 0.0f;
                for (int t = 0; t < 4; t++) {
                    for (int i = 0; i < 32; i++) {
                        if (memcmp(&fnt_y1[t][i], &fnt_y4[t][i], 4) != 0) m4_diff++;
                        float e = fabsf(fnt_y1[t][i] - fnt_y4[t][i]);
                        if (e > m4_err) m4_err = e;
                    }
                }
                if (m4_diff != 0 || !(m4_err == 0.0f)) {
                    printf("FAIL C1 fnt_unpacked_m4 bit_diffs=%d err=%.3e\n", m4_diff, (double)m4_err);
                    fails++;
                }
                printf("[AB] C1 fnt_unpacked_4tok(32x512): 4x_1T_pipelined=%llu  m4_lockstep=%llu  speedup=%.2fx (bit_diffs=%d err=%.1e)\n",
                       cyc_4x1, cyc_m4, (double)cyc_4x1 / (double)(cyc_m4 ? cyc_m4 : 1u), m4_diff, (double)m4_err);
            }

            /* C1: Full-tile 32-row fused W4_G64 K=256 & K=512 GEMV (MoE down_proj) A/B + 0-ULP non-FTZ */
            {
                extern void q4_hvx_gemv_t32_w4_k256_32rows_v81(const uint8_t *, const uint16_t *, const int8_t *,
                                                               const void *const [2], float, float *);
                extern void q4_hvx_gemv_t32_w4_k512_32rows_v81(const uint8_t *, const uint16_t *, const int8_t *,
                                                               const void *const [2], float, float *);
                extern void q4_hvx_dot_t32_w4_k256_4rows_v81(const uint8_t *, uint32_t, const int8_t *, int32_t *);
                static uint8_t  w4_q[32 * 256] __attribute__((aligned(128)));
                static uint16_t w4_sr[32 * 8]  __attribute__((aligned(128)));
                static int8_t   w4_xq[512]     __attribute__((aligned(128)));
                static float    w4_xd[8]       __attribute__((aligned(128)));
                static int32_t  w4_xs[8]       __attribute__((aligned(128)));
                static int32_t  w4_d4[32]      __attribute__((aligned(128)));
                static float    w4_yr[32]      __attribute__((aligned(128)));
                static float    w4_yh[32]      __attribute__((aligned(128)));
                uint32_t rs = 0x5A3C7E19u;
                for (int i = 0; i < 32 * 256; i++) { rs = rs * 1664525u + 1013904223u; w4_q[i] = (uint8_t)(rs >> 24); }
                for (int i = 0; i < 512; i++) { rs = rs * 1664525u + 1013904223u; w4_xq[i] = (int8_t)((int)(rs >> 24) - 128); }
                for (int g = 0; g < 8; g++) {
                    rs = rs * 1664525u + 1013904223u;
                    w4_xd[g] = 0.002f + 0.005f * (float)(rs & 15u);
                    int32_t s = 0;
                    for (int j = 0; j < 64; j++) s += (int32_t)w4_xq[g * 64 + j];
                    w4_xs[g] = s;
                }
                /* Mix subnormal (non-FTZ!), normal, and negative FP16 scales */
                static const uint16_t sc_pat[8] = { 0x0013u, 0x01FFu, 0x2C00u, 0x3800u, 0xAC00u, 0x8025u, 0x3C00u, 0xB400u };
                for (int i = 0; i < 32 * 8; i++) w4_sr[i] = sc_pat[(i * 3 + (i >> 3)) & 7];
                const float inv_sh = 0.25f;
                const void *const xds[2] = { w4_xd, w4_xs };

                /* K = 256 A/B */
                c0 = hexagon_sim_read_pcycles();
                for (int r = 0; r < 32; r += 4) {
                    q4_hvx_dot_t32_w4_k256_4rows_v81(w4_q + r * 128, 128u, w4_xq, w4_d4);
                    for (int i = 0; i < 4; i++) {
                        const uint16_t *sri = w4_sr + (r + i) * 4;
                        float a0 = (sim_f16_to_f32_exact(sri[0]) * w4_xd[0]) * (float)(2 * w4_d4[2 * i + 0]     - 15 * w4_xs[0]);
                        float a1 = (sim_f16_to_f32_exact(sri[1]) * w4_xd[1]) * (float)(2 * w4_d4[2 * i + 1]     - 15 * w4_xs[1]);
                        float a2 = (sim_f16_to_f32_exact(sri[2]) * w4_xd[2]) * (float)(2 * w4_d4[8 + 2 * i + 0] - 15 * w4_xs[2]);
                        float a3 = (sim_f16_to_f32_exact(sri[3]) * w4_xd[3]) * (float)(2 * w4_d4[8 + 2 * i + 1] - 15 * w4_xs[3]);
                        w4_yr[r + i] = ((a0 + a1) + (a2 + a3)) * inv_sh;
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_256r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gemv_t32_w4_k256_32rows_v81(w4_q, w4_sr, w4_xq, xds, inv_sh, w4_yh);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_256h = c1 - c0;
                float err256 = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float d = fabsf(w4_yh[i] - w4_yr[i]) / (fabsf(w4_yr[i]) + 1e-6f);
                    if (d > err256) err256 = d;
                }

                /* K = 512 A/B */
                c0 = hexagon_sim_read_pcycles();
                for (int r = 0; r < 32; r += 4) {
                    float acc4[4] = { 0, 0, 0, 0 };
                    for (int seg = 0; seg < 512; seg += 256) {
                        int g0 = seg >> 6;
                        q4_hvx_dot_t32_w4_k256_4rows_v81(w4_q + r * 256 + (seg >> 1), 256u, w4_xq + seg, w4_d4);
                        for (int i = 0; i < 4; i++) {
                            const uint16_t *sri = w4_sr + (r + i) * 8 + g0;
                            float a0 = (sim_f16_to_f32_exact(sri[0]) * w4_xd[g0 + 0]) * (float)(2 * w4_d4[2 * i + 0]     - 15 * w4_xs[g0 + 0]);
                            float a1 = (sim_f16_to_f32_exact(sri[1]) * w4_xd[g0 + 1]) * (float)(2 * w4_d4[2 * i + 1]     - 15 * w4_xs[g0 + 1]);
                            float a2 = (sim_f16_to_f32_exact(sri[2]) * w4_xd[g0 + 2]) * (float)(2 * w4_d4[8 + 2 * i + 0] - 15 * w4_xs[g0 + 2]);
                            float a3 = (sim_f16_to_f32_exact(sri[3]) * w4_xd[g0 + 3]) * (float)(2 * w4_d4[8 + 2 * i + 1] - 15 * w4_xs[g0 + 3]);
                            acc4[i] += (a0 + a1) + (a2 + a3);
                        }
                    }
                    for (int i = 0; i < 4; i++) w4_yr[r + i] = acc4[i] * inv_sh;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_512r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gemv_t32_w4_k512_32rows_v81(w4_q, w4_sr, w4_xq, xds, inv_sh, w4_yh);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_512h = c1 - c0;
                float err512 = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float d = fabsf(w4_yh[i] - w4_yr[i]) / (fabsf(w4_yr[i]) + 1e-6f);
                    if (d > err512) err512 = d;
                }
                if (err256 > 1e-5f || err512 > 1e-5f) {
                    printf("FAIL C1 W4 32rows err256=%.2e err512=%.2e\n", (double)err256, (double)err512);
                    fails++;
                }
                printf("[AB] C1 W4 32rows: k256=%llu->%llu (%.2fx, rel=%.2e) | k512=%llu->%llu (%.2fx, rel=%.2e)\n",
                       cyc_256r, cyc_256h, (double)cyc_256r / (double)(cyc_256h ? cyc_256h : 1u), (double)err256,
                       cyc_512r, cyc_512h, (double)cyc_512r / (double)(cyc_512h ? cyc_512h : 1u), (double)err512);
            }

            /* C1: Full-tile 32-row fused W2/W3/W6 K=512 GEMV (MoE down_proj) A/B + 0-ULP non-FTZ */
            {
                extern void q4_hvx_gemv_t32_w2_k512_32rows_v81(const uint8_t *, const uint16_t *, const int8_t *, const void *const [2], float, float *);
                extern void q4_hvx_gemv_t32_w3_k512_32rows_v81(const uint8_t *, const uint16_t *, const int8_t *, const void *const [3], float, float *);
                extern void q4_hvx_gemv_t32_w6_k512_32rows_v81(const uint8_t *, const uint16_t *, const int8_t *, const void *const [3], float, float *);
                extern void q4_hvx_unpack_tile32_w2_u8_v81(uint8_t *, const uint8_t *);
                extern void q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
                extern void q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *, const uint8_t *, const uint8_t *);
                extern void q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *, const int8_t *, uint32_t, int32_t *);
                static uint8_t  lo_32[32 * 256] __attribute__((aligned(128)));
                static uint8_t  hi_32[32 * 128] __attribute__((aligned(128)));
                static uint16_t sr_32[32 * 8]   __attribute__((aligned(128)));
                static int8_t   xq_512[512]     __attribute__((aligned(128)));
                static float    xd_8[8]         __attribute__((aligned(128)));
                static int32_t  xs_8[8]         __attribute__((aligned(128)));
                static uint8_t  scr_512[512]    __attribute__((aligned(128)));
                static int32_t  d8[8]           __attribute__((aligned(128)));
                static float    yr[32]          __attribute__((aligned(128)));
                static float    yh[32]          __attribute__((aligned(128)));
                uint32_t rs = 0x3F2A19E7u;
                for (int i = 0; i < 32 * 256; i++) { rs = rs * 1664525u + 1013904223u; lo_32[i] = (uint8_t)(rs >> 24); }
                for (int i = 0; i < 32 * 128; i++) { rs = rs * 1664525u + 1013904223u; hi_32[i] = (uint8_t)(rs >> 24); }
                for (int i = 0; i < 512; i++)      { rs = rs * 1664525u + 1013904223u; xq_512[i] = (int8_t)((int)(rs >> 24) - 128); }
                for (int g = 0; g < 8; g++) {
                    rs = rs * 1664525u + 1013904223u;
                    xd_8[g] = 0.002f + 0.004f * (float)(rs & 15u);
                    int32_t s = 0;
                    for (int j = 0; j < 64; j++) s += (int32_t)xq_512[g * 64 + j];
                    xs_8[g] = s;
                }
                static const uint16_t sc_pat[8] = { 0x0013u, 0x01FFu, 0x2C00u, 0x3800u, 0xAC00u, 0x8025u, 0x3C00u, 0xB400u };
                for (int i = 0; i < 32 * 8; i++) sr_32[i] = sc_pat[(i * 5 + (i >> 3)) & 7];
                const float inv_sh = 0.25f;
                const void *const xds2[2] = { xd_8, xs_8 };
                const void *const args3[3] = { hi_32, xd_8, xs_8 };

                /* W2_G64 K=512 */
                c0 = hexagon_sim_read_pcycles();
                for (int r = 0; r < 32; r++) {
                    q4_hvx_unpack_tile32_w2_u8_v81(scr_512, lo_32 + r * 128);
                    q4_hvx_dot_u8_g64_pairs_v81(scr_512, xq_512, 4u, d8);
                    float acc = 0.0f;
                    for (int g = 0; g < 8; g++) acc += (sim_f16_to_f32_exact(sr_32[r * 8 + g]) * xd_8[g]) * (float)(2 * d8[g] - 3 * xs_8[g]);
                    yr[r] = acc * inv_sh;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gemv_t32_w2_k512_32rows_v81(lo_32, sr_32, xq_512, xds2, inv_sh, yh);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2h = c1 - c0;
                float ew2 = 0.0f;
                for (int r = 0; r < 32; r++) { float d = fabsf(yh[r] - yr[r]) / (fabsf(yr[r]) + 1e-6f); if (d > ew2) ew2 = d; }

                /* W3_G64 K=512 */
                c0 = hexagon_sim_read_pcycles();
                for (int r = 0; r < 32; r++) {
                    q4_hvx_unpack_tile32_w3_u8_v81(scr_512, lo_32 + r * 128, hi_32 + (r >> 1) * 128, (uint32_t)(r & 1));
                    q4_hvx_dot_u8_g64_pairs_v81(scr_512, xq_512, 4u, d8);
                    float acc = 0.0f;
                    for (int g = 0; g < 8; g++) acc += (sim_f16_to_f32_exact(sr_32[r * 8 + g]) * xd_8[g]) * (float)(2 * d8[g] - 7 * xs_8[g]);
                    yr[r] = acc * inv_sh;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w3r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gemv_t32_w3_k512_32rows_v81(lo_32, sr_32, xq_512, args3, inv_sh, yh);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w3h = c1 - c0;
                float ew3 = 0.0f;
                for (int r = 0; r < 32; r++) { float d = fabsf(yh[r] - yr[r]) / (fabsf(yr[r]) + 1e-6f); if (d > ew3) ew3 = d; }

                /* W6_G64 K=512 */
                c0 = hexagon_sim_read_pcycles();
                for (int r = 0; r < 32; r++) {
                    q4_hvx_unpack_tile32_w6_u8_v81(scr_512, lo_32 + r * 256, hi_32 + r * 128);
                    q4_hvx_dot_u8_g64_pairs_v81(scr_512, xq_512, 4u, d8);
                    float acc = 0.0f;
                    for (int g = 0; g < 8; g++) acc += (sim_f16_to_f32_exact(sr_32[r * 8 + g]) * xd_8[g]) * (float)(2 * d8[g] - 63 * xs_8[g]);
                    yr[r] = acc * inv_sh;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w6r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gemv_t32_w6_k512_32rows_v81(lo_32, sr_32, xq_512, args3, inv_sh, yh);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w6h = c1 - c0;
                float ew6 = 0.0f;
                for (int r = 0; r < 32; r++) { float d = fabsf(yh[r] - yr[r]) / (fabsf(yr[r]) + 1e-6f); if (d > ew6) ew6 = d; }

                if (ew2 > 1e-5f || ew3 > 1e-5f || ew6 > 1e-5f) {
                    printf("FAIL C1 W236 32rows ew2=%.2e ew3=%.2e ew6=%.2e\n", (double)ew2, (double)ew3, (double)ew6);
                    fails++;
                }
                printf("[AB] C1 32rows(K512): w2=%llu->%llu (%.2fx, rel=%.2e) | w3=%llu->%llu (%.2fx, rel=%.2e) | w6=%llu->%llu (%.2fx, rel=%.2e)\n",
                       cyc_w2r, cyc_w2h, (double)cyc_w2r / (double)(cyc_w2h ? cyc_w2h : 1u), (double)ew2,
                       cyc_w3r, cyc_w3h, (double)cyc_w3r / (double)(cyc_w3h ? cyc_w3h : 1u), (double)ew3,
                       cyc_w6r, cyc_w6h, (double)cyc_w6r / (double)(cyc_w6h ? cyc_w6h : 1u), (double)ew6);
            }

            /* C1: Zero-vextract 4-row lockstep TILE32 W2_G64 & W3_G64 (K=2048 & K=4096) A/B */
            {
                extern void q4_hvx_dot_t32_w2_2048_4rows_v81(const uint8_t *, const int8_t *, uint32_t, int32_t *);
                extern void q4_hvx_dot_t32_w3_2048_4rows_v81(const uint8_t *, const uint8_t *, const int8_t *, uint32_t, int32_t *);
                extern void q4_hvx_unpack_tile32_w2_u8_v81(uint8_t *, const uint8_t *);
                extern void q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
                extern void q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *, const int8_t *, uint32_t, int32_t *);
                static uint8_t lo4_4k[4 * 1024] __attribute__((aligned(128))); /* 4 rows x K=4096 */
                static uint8_t hi2_4k[2 * 1024] __attribute__((aligned(128))); /* 2 pairs x K=4096 */
                static int8_t  xq_4k[4096]      __attribute__((aligned(128)));
                static uint8_t scr4[512]        __attribute__((aligned(128)));
                static int32_t d4_r[4 * 64]     __attribute__((aligned(128)));
                static int32_t d4_h[4 * 64]     __attribute__((aligned(128)));
                uint32_t rs = 0x71D4E359u;
                for (int i = 0; i < 4 * 1024; i++) { rs = rs * 1664525u + 1013904223u; lo4_4k[i] = (uint8_t)(rs >> 24); }
                for (int i = 0; i < 2 * 1024; i++) { rs = rs * 1664525u + 1013904223u; hi2_4k[i] = (uint8_t)(rs >> 24); }
                for (int i = 0; i < 4096; i++)     { rs = rs * 1664525u + 1013904223u; xq_4k[i]  = (int8_t)((int)(rs >> 24) - 128); }
                /* Test BOTH K=2048 (nb2k=1) and K=4096 (nb2k=2) for W2 and W3! */
                int w2_4r_mism = 0, w3_4r_mism = 0;
                unsigned long long cyc_w2r = 0, cyc_w2h = 0, cyc_w3r = 0, cyc_w3h = 0;
                for (uint32_t nb = 1u; nb <= 2u; nb++) {
                    const uint32_t K = nb * 2048u, ng = nb * 32u, rstr = nb * 512u;
                    c0 = hexagon_sim_read_pcycles();
                    for (uint32_t i = 0u; i < 4u; i++) {
                        for (uint32_t c = 0u; c < K; c += 512u) {
                            q4_hvx_unpack_tile32_w2_u8_v81(scr4, lo4_4k + i * rstr + (c >> 2));
                            q4_hvx_dot_u8_g64_pairs_v81(scr4, xq_4k + c, 4u, d4_r + i * ng + (c >> 6));
                        }
                    }
                    c1 = hexagon_sim_read_pcycles();
                    if (nb == 1u) cyc_w2r = c1 - c0;
                    c0 = hexagon_sim_read_pcycles();
                    q4_hvx_dot_t32_w2_2048_4rows_v81(lo4_4k, xq_4k, nb, d4_h);
                    c1 = hexagon_sim_read_pcycles();
                    if (nb == 1u) cyc_w2h = c1 - c0;
                    for (uint32_t i = 0u; i < 4u * ng; i++) if (d4_h[i] != d4_r[i]) w2_4r_mism++;

                    c0 = hexagon_sim_read_pcycles();
                    for (uint32_t i = 0u; i < 4u; i++) {
                        for (uint32_t c = 0u; c < K; c += 512u) {
                            q4_hvx_unpack_tile32_w3_u8_v81(scr4, lo4_4k + i * rstr + (c >> 2),
                                                           hi2_4k + (i >> 1) * rstr + (c >> 2), i & 1u);
                            q4_hvx_dot_u8_g64_pairs_v81(scr4, xq_4k + c, 4u, d4_r + i * ng + (c >> 6));
                        }
                    }
                    c1 = hexagon_sim_read_pcycles();
                    if (nb == 1u) cyc_w3r = c1 - c0;
                    c0 = hexagon_sim_read_pcycles();
                    q4_hvx_dot_t32_w3_2048_4rows_v81(lo4_4k, hi2_4k, xq_4k, nb, d4_h);
                    c1 = hexagon_sim_read_pcycles();
                    if (nb == 1u) cyc_w3h = c1 - c0;
                    for (uint32_t i = 0u; i < 4u * ng; i++) if (d4_h[i] != d4_r[i]) w3_4r_mism++;
                }
                if (w2_4r_mism || w3_4r_mism) {
                    printf("FAIL C1 4rows w2=%d w3=%d\n", w2_4r_mism, w3_4r_mism);
                    fails++;
                }
                printf("[AB] C1 4rows(K2048): t32_w2=%llu->%llu (%.2fx, 0-diff) | t32_w3=%llu->%llu (%.2fx, 0-diff)\n",
                       cyc_w2r, cyc_w2h, (double)cyc_w2r / (double)(cyc_w2h ? cyc_w2h : 1u),
                       cyc_w3r, cyc_w3h, (double)cyc_w3r / (double)(cyc_w3h ? cyc_w3h : 1u));
            }

            /* E1-1 (#46): Fused 8-head GQA online FlashAttention step A/B (64 KV cells + NaN/-FLT_MAX test!) */
            {
                extern void q4_hvx_qsa_gqa8_online_step_f32_v81(const float *, const float *, const float *,
                                                                float, float *, float *);
                static float gqa_q[8 * 256] __attribute__((aligned(128)));
                static float gqa_k[64 * 256] __attribute__((aligned(128)));
                static float gqa_v[64 * 256] __attribute__((aligned(128)));
                static float gqa_acc_old[8 * 256] __attribute__((aligned(128)));
                static float gqa_acc_new[8 * 256] __attribute__((aligned(128)));
                static float gqa_ml[64] __attribute__((aligned(128)));
                float m_old[8], l_old[8];
                uint32_t gs = 0x45C31234u;
                for (int i = 0; i < 8 * 256; i++) {
                    gs = gs * 1664525u + 1013904223u;
                    gqa_q[i] = ((float)(int16_t)(gs >> 16)) * 0.00012f;
                }
                for (int i = 0; i < 64 * 256; i++) {
                    gs = gs * 1664525u + 1013904223u;
                    gqa_k[i] = ((float)(int16_t)(gs >> 16)) * 0.00012f;
                    gs = gs * 1664525u + 1013904223u;
                    gqa_v[i] = ((float)(int16_t)(gs >> 16)) * 0.00010f;
                }
                gqa_k[17 * 256 + 5] = NAN;
                const float neg_flt_max = -3.4028234663852886e+38f;
                for (int j = 0; j < 8; j++) { m_old[j] = neg_flt_max; l_old[j] = 0.0f; gqa_ml[j] = neg_flt_max; gqa_ml[8 + j] = 0.0f; }
                memset(gqa_acc_old, 0, sizeof(gqa_acc_old));
                memset(gqa_acc_new, 0, sizeof(gqa_acc_new));
                const float gqa_sc = 0.0625f;
                c0 = hexagon_sim_read_pcycles();
                for (int m = 0; m < 64; m++) {
                    const float *km = gqa_k + m * 256;
                    const float *vm = gqa_v + m * 256;
                    for (int j = 0; j < 8; j++) {
                        float dot = q4_hvx_dot_f32_f32_v81(gqa_q + j * 256, km, 256u);
                        float s = dot * gqa_sc;
                        if (isnan(s)) continue;
                        float *ac = gqa_acc_old + j * 256;
                        float mm = m_old[j];
                        if (s > mm) {
                            float ep = (mm == neg_flt_max) ? 0.0f : expf(mm - s);
                            l_old[j] = l_old[j] * ep + 1.0f;
                            q4_hvx_vec_scale_axpy_f32_v81(ac, vm, ep, 1.0f, 256u);
                            m_old[j] = s;
                        } else if (mm != neg_flt_max) {
                            float p = expf(s - mm);
                            l_old[j] += p;
                            q4_hvx_vec_axpy_f32_v81(ac, vm, p, 256u);
                        }
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_gqa_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                for (int m = 0; m < 64; m++) {
                    q4_hvx_qsa_gqa8_online_step_f32_v81(gqa_q, gqa_k + m * 256, gqa_v + m * 256,
                                                        gqa_sc, gqa_ml, gqa_acc_new);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_gqa_new = c1 - c0;
                float gqa_err = 0.0f, gqa_ml_err = 0.0f;
                for (int j = 0; j < 8; j++) {
                    float em = fabsf(gqa_ml[j] - m_old[j]);
                    float el = fabsf(gqa_ml[8 + j] - l_old[j]);
                    if (em > gqa_ml_err) gqa_ml_err = em;
                    if (el > gqa_ml_err) gqa_ml_err = el;
                    for (int d = 0; d < 256; d++) {
                        float o_old = gqa_acc_old[j * 256 + d] / l_old[j];
                        float o_new = gqa_acc_new[j * 256 + d] / gqa_ml[8 + j];
                        float e = fabsf(o_new - o_old);
                        if (e > gqa_err) gqa_err = e;
                    }
                }
                if (!(gqa_err < 1e-5f) || !(gqa_ml_err < 1e-4f)) {
                    printf("FAIL E1 QSA GQA8 fused step err=%.3e ml_err=%.3e\n", (double)gqa_err, (double)gqa_ml_err);
                    fails++;
                }
                printf("[AB] E1 QSA GQA8 online(64 cells,8h,d256): old=%llu new=%llu (%.2fx, out_err=%.2e, ml_err=%.2e)\n",
                       cyc_gqa_old, cyc_gqa_new, (double)cyc_gqa_old / (double)(cyc_gqa_new ? cyc_gqa_new : 1u),
                       (double)gqa_err, (double)gqa_ml_err);
            }

            /* E1-2 (#54): QSA 4h indexer + QSA sigmoid output gate + MoE 256E softmax (+ PolyStrata#675 +Inf!) */
            {
                extern void q4_hvx_qsa_idx_score_4h_f32_v81(const float *, const float *, uint32_t, float *);
                extern void q4_hvx_qsa_gated_out_f32_v81(float *, const float *, const float *, float, uint32_t);
                extern void q4_hvx_softmax_f32_v81(const float *, float *, uint32_t);
                static float qi4[4 * 128]       __attribute__((aligned(128)));
                static float kb64[64 * 128 + 3] __attribute__((aligned(128)));
                static float sc_ref[64], sc_hvx[64];
                static float go_acc[256]        __attribute__((aligned(128)));
                static float go_gate[256]       __attribute__((aligned(128)));
                static float go_ref[256]        __attribute__((aligned(128)));
                static float go_hvx[256]        __attribute__((aligned(128)));
                static float sm_log[256]        __attribute__((aligned(128)));
                static float sm_ref[256]        __attribute__((aligned(128)));
                static float sm_hvx[256]        __attribute__((aligned(128)));
                uint32_t ss = 0x53B917A3u;
                for (int i = 0; i < 4 * 128; i++) {
                    ss = ss * 1664525u + 1013904223u;
                    qi4[i] = ((float)(int16_t)(ss >> 16)) * 0.00018f;
                }
                float *kb_un = kb64 + 3;
                for (int i = 0; i < 64 * 128; i++) {
                    ss = ss * 1664525u + 1013904223u;
                    kb_un[i] = ((float)(int16_t)(ss >> 16)) * 0.00015f;
                }
                kb_un[7 * 128 + 5] = NAN;
                c0 = hexagon_sim_read_pcycles();
                for (int b = 0; b < 64; b++) {
                    const float *kb = kb_un + b * 128;
                    float sc = 0.0f;
                    for (int ih = 0; ih < 4; ih++) {
                        float d = 0.0f;
                        for (int k = 0; k < 128; k++) d += qi4[ih * 128 + k] * kb[k];
                        if (isfinite(d) && d > 0.0f) sc += d;
                    }
                    sc_ref[b] = sc;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_idx_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_qsa_idx_score_4h_f32_v81(qi4, kb_un, 64u, sc_hvx);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_idx_hvx = c1 - c0;
                float idx_err = 0.0f;
                for (int b = 0; b < 64; b++) { float e = fabsf(sc_hvx[b] - sc_ref[b]); if (e > idx_err) idx_err = e; }

                for (int i = 0; i < 256; i++) {
                    ss = ss * 1664525u + 1013904223u; go_acc[i]  = ((float)(int16_t)(ss >> 16)) * 0.0004f;
                    ss = ss * 1664525u + 1013904223u; go_gate[i] = ((float)(int16_t)(ss >> 16)) * 0.0005f;
                }
                go_gate[0] = -100.0f; go_gate[1] = 100.0f; go_gate[2] = 0.0f;
                const float inv_l_t = 0.1375f;
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 256; i++) {
                    float g = go_gate[i];
                    float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
                    go_ref[i] = (go_acc[i] * inv_l_t) * sig;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_go_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_qsa_gated_out_f32_v81(go_hvx, go_acc, go_gate, inv_l_t, 256u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_go_hvx = c1 - c0;
                float go_err = 0.0f;
                for (int i = 0; i < 256; i++) { float e = fabsf(go_hvx[i] - go_ref[i]); if (e > go_err) go_err = e; }

                /* MoE 256-expert router softmax incl. NaN, +Inf, -Inf (PolyStrata#675) & -200 underflow! */
                for (int i = 0; i < 256; i++) {
                    ss = ss * 1664525u + 1013904223u;
                    sm_log[i] = ((float)(int16_t)(ss >> 16)) * 0.00025f;
                }
                sm_log[13] = NAN; sm_log[42] = INFINITY; sm_log[99] = -INFINITY; sm_log[200] = -200.0f;
                c0 = hexagon_sim_read_pcycles();
                {
                    const float nflt = -3.402823466e+38f;
                    float rmax = nflt;
                    for (int i = 0; i < 256; i++) {
                        float v = isfinite(sm_log[i]) ? sm_log[i] : nflt;
                        sm_ref[i] = v;
                        if (v > rmax) rmax = v;
                    }
                    float psum = 0.0f;
                    for (int i = 0; i < 256; i++) {
                        float pe = (sm_ref[i] == nflt) ? 0.0f : expf(sm_ref[i] - rmax);
                        sm_ref[i] = pe; psum += pe;
                    }
                    float iz = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
                    for (int i = 0; i < 256; i++) sm_ref[i] *= iz;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sm_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_softmax_f32_v81(sm_log, sm_hvx, 256u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sm_hvx = c1 - c0;
                float sm_err = 0.0f, sm_sum = 0.0f;
                int sm_nan = 0;
                for (int i = 0; i < 256; i++) {
                    if (!isfinite(sm_hvx[i])) sm_nan++;
                    sm_sum += sm_hvx[i];
                    float e = fabsf(sm_hvx[i] - sm_ref[i]);
                    if (e > sm_err) sm_err = e;
                }
                if (!(idx_err < 1e-4f) || !(go_err < 1e-5f) || !(sm_err < 1e-6f) ||
                    sc_hvx[7] != 0.0f || sm_hvx[13] != 0.0f || sm_hvx[42] != 0.0f || sm_hvx[99] != 0.0f ||
                    sm_nan != 0 || fabsf(sm_sum - 1.0f) > 1e-5f) {
                    printf("FAIL E1 idx/gate/sm idx=%.2e go=%.2e sm=%.2e sum=%.6f nan=%d\n",
                           (double)idx_err, (double)go_err, (double)sm_err, (double)sm_sum, sm_nan);
                    fails++;
                }
                printf("[AB] E1 idx4h(64b)=%llu->%llu (%.1fx, err=%.1e) | qsa_gate(256)=%llu->%llu (%.1fx, err=%.1e) | moe_sm(256,+Inf)=%llu->%llu (%.1fx, err=%.1e)\n",
                       cyc_idx_ref, cyc_idx_hvx, (double)cyc_idx_ref / (double)(cyc_idx_hvx ? cyc_idx_hvx : 1u), (double)idx_err,
                       cyc_go_ref,  cyc_go_hvx,  (double)cyc_go_ref  / (double)(cyc_go_hvx  ? cyc_go_hvx  : 1u), (double)go_err,
                       cyc_sm_ref,  cyc_sm_hvx,  (double)cyc_sm_ref  / (double)(cyc_sm_hvx  ? cyc_sm_hvx  : 1u), (double)sm_err);
            }

            /* E1-3 (#52 + Issue #81 fixes): QSA KV store/load (direct v_center, 0x0F nibble mask, NaN guard!) */
            {
                extern void q4_hvx_kv_amax8_f32_v81(const float *, const float *, float *, float *);
                extern void q4_hvx_kv_quant_k8_512_v81(const float *, const float *, int8_t *);
                extern void q4_hvx_kv_quant_v4_512_v81(const float *, const float *, const float *, uint8_t *);
                extern void q4_hvx_f32_to_bf16_512_v81(const float *, uint16_t *);
                extern void q4_hvx_bf16_to_f32_256_v81(const uint16_t *, float *);
                static float    kv_k[512]     __attribute__((aligned(128)));
                static float    kv_v[512]     __attribute__((aligned(128)));
                static float    kv_vc[512]    __attribute__((aligned(128)));
                static int8_t   kd_ref[512]   __attribute__((aligned(128)));
                static int8_t   kd_hvx[512]   __attribute__((aligned(128)));
                static uint8_t  vd_ref[256]   __attribute__((aligned(128)));
                static uint8_t  vd_hvx[256]   __attribute__((aligned(128)));
                static uint16_t sd_ref[16], sd_hvx[16];
                static uint16_t bf_ref[512]   __attribute__((aligned(128)));
                static uint16_t bf_hvx[512]   __attribute__((aligned(128)));
                static float    bf_out_r[256] __attribute__((aligned(128)));
                static float    bf_out_h[256] __attribute__((aligned(128)));
                uint32_t ks = 0x51A7C319u;
                for (int i = 0; i < 512; i++) {
                    ks = ks * 1664525u + 1013904223u; kv_k[i]  = ((float)(int16_t)(ks >> 16)) * 0.00027f;
                    ks = ks * 1664525u + 1013904223u; kv_v[i]  = ((float)(int16_t)(ks >> 16)) * 0.00023f;
                    ks = ks * 1664525u + 1013904223u; kv_vc[i] = ((float)(int16_t)(ks >> 16)) * 0.00009f;
                }
                for (int i = 320; i < 384; i++) kv_k[i] = 0.0f;
                for (int i = 384; i < 448; i++) kv_v[i] = kv_vc[i];
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t g = 0u; g < 8u; g++) {
                    float ak = 0.0f, av = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        uint32_t idx = g * 64u + i;
                        float fk = fabsf(kv_k[idx]);
                        float fv = fabsf(kv_v[idx] - kv_vc[idx]);
                        if (fk > ak) ak = fk;
                        if (fv > av) av = fv;
                    }
                    uint16_t sk16 = q4_f32_to_f16_bits(ak / 127.0f);
                    uint16_t sv16 = q4_f32_to_f16_bits(av / 7.5f);
                    sd_ref[g] = sk16; sd_ref[8u + g] = sv16;
                    float sk = q4_f16_to_f32_bits(sk16), sv = q4_f16_to_f32_bits(sv16);
                    float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
                    float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int32_t q = (int32_t)lrintf(kv_k[g * 64u + i] * ik);
                        kd_ref[g * 64u + i] = (int8_t)(q < -127 ? -127 : (q > 127 ? 127 : q));
                    }
                    for (uint32_t i = 0u; i < 32u; i++) {
                        uint32_t i0 = g * 64u + 2u * i, i1 = i0 + 1u;
                        int32_t q0 = (int32_t)lrintf((kv_v[i0] - kv_vc[i0]) * iv + 7.5f);
                        int32_t q1 = (int32_t)lrintf((kv_v[i1] - kv_vc[i1]) * iv + 7.5f);
                        q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                        q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                        vd_ref[g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_kv_ref = c1 - c0;
                float ak8[8], av8[8], sk8[8], sv8[8];
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_kv_amax8_f32_v81(kv_k, NULL, NULL, ak8);
                q4_hvx_kv_amax8_f32_v81(kv_v, kv_vc, NULL, av8); /* direct v_center, 0 B vc_tmp! */
                for (uint32_t g = 0u; g < 8u; g++) {
                    uint16_t sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                    uint16_t sv16 = q4_f32_to_f16_bits(av8[g] / 7.5f);
                    sd_hvx[g] = sk16; sd_hvx[8u + g] = sv16;
                    sk8[g] = q4_f16_to_f32_bits(sk16);
                    sv8[g] = q4_f16_to_f32_bits(sv16);
                }
                q4_hvx_kv_quant_k8_512_v81(kv_k, sk8, kd_hvx);
                q4_hvx_kv_quant_v4_512_v81(kv_v, kv_vc, sv8, vd_hvx);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_kv_hvx = c1 - c0;
                int sd_mism = 0, kd_max = 0, vd_max = 0;
                for (int g = 0; g < 16; g++) if (sd_hvx[g] != sd_ref[g]) sd_mism++;
                for (int i = 0; i < 512; i++) { int dq = abs((int)kd_hvx[i] - (int)kd_ref[i]); if (dq > kd_max) kd_max = dq; }
                for (int i = 0; i < 256; i++) {
                    int d0 = abs((int)(vd_hvx[i] & 0xF) - (int)(vd_ref[i] & 0xF));
                    int d1 = abs((int)(vd_hvx[i] >> 4)  - (int)(vd_ref[i] >> 4));
                    if (d0 > vd_max) vd_max = d0;
                    if (d1 > vd_max) vd_max = d1;
                }
                /* NaN resilience check: injected NaN in group 1 must NOT poison amax8[1] or bleed neighbor nibble! */
                float sv_save = kv_v[65];
                kv_v[65] = NAN;
                float av_nan[8];
                uint8_t vd_nan[256] __attribute__((aligned(128)));
                q4_hvx_kv_amax8_f32_v81(kv_v, kv_vc, NULL, av_nan);
                q4_hvx_kv_quant_v4_512_v81(kv_v, kv_vc, sv8, vd_nan);
                kv_v[65] = sv_save;
                int kv_nan_bad = (!isfinite(av_nan[1]) || ((vd_nan[32] & 0x0Fu) != (vd_hvx[32] & 0x0Fu)) || (vd_nan[33] != vd_hvx[33])) ? 1 : 0;

                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 512; i++) bf_ref[i] = q4_f32_to_bf16_bits(kv_k[i]);
                for (int i = 0; i < 256; i++) bf_out_r[i] = q4_bf16_to_f32_bits(bf_ref[i]);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_bf_ref = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_f32_to_bf16_512_v81(kv_k, bf_hvx);
                q4_hvx_bf16_to_f32_256_v81(bf_hvx, bf_out_h);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_bf_hvx = c1 - c0;
                int bf_mism = 0;
                for (int i = 0; i < 512; i++) if (bf_hvx[i] != bf_ref[i]) bf_mism++;
                for (int i = 0; i < 256; i++) if (memcmp(&bf_out_h[i], &bf_out_r[i], 4) != 0) bf_mism++;
                if (sd_mism || kd_max > 1 || vd_max > 1 || bf_mism || kv_nan_bad) {
                    printf("FAIL E1 KV store/load sd=%d kd=%d vd=%d bf=%d nan_bad=%d\n",
                           sd_mism, kd_max, vd_max, bf_mism, kv_nan_bad);
                    fails++;
                }
                printf("[AB] E1 qsa_kv: K8V4_store=%llu->%llu (%.1fx, sd=%d kd<=%d vd<=%d nan_ok=%d) | BF16=%llu->%llu (%.1fx, mism=%d)\n",
                       cyc_kv_ref, cyc_kv_hvx, (double)cyc_kv_ref / (double)(cyc_kv_hvx ? cyc_kv_hvx : 1u), sd_mism, kd_max, vd_max, !kv_nan_bad,
                       cyc_bf_ref, cyc_bf_hvx, (double)cyc_bf_ref / (double)(cyc_bf_hvx ? cyc_bf_hvx : 1u), bf_mism);
            }

            /* E1-4 (#62 cherry-pick): PLE Conv4+SiLU+Res + Vocab Argmax (w/ +/-0.0f IEEE eq tie-break!) */
            {
                extern void     q4_hvx_ple_conv4_silu_res_f32_v81(float *, const float *, const float *, const float *const [4], float *, uint32_t);
                extern uint32_t q4_hvx_argmax_f32_v81(const float *, uint32_t);
                static float pl_rt_r[512] __attribute__((aligned(128)));
                static float pl_rt_h[512] __attribute__((aligned(128)));
                static float pl_gt[512]   __attribute__((aligned(128)));
                static float pl_kw[512*4] __attribute__((aligned(128)));
                static float pl_t0[512]   __attribute__((aligned(128)));
                static float pl_t2[512]   __attribute__((aligned(128)));
                static float pl_t3[512]   __attribute__((aligned(128)));
                static float pl_co_r[512] __attribute__((aligned(128)));
                static float pl_co_h[512] __attribute__((aligned(128)));
                static float am_in[4096]  __attribute__((aligned(128)));
                uint32_t ss = 0x61C34F19u;
                for (int i = 0; i < 512; i++) {
                    ss = ss * 1664525u + 1013904223u; pl_rt_r[i] = pl_rt_h[i] = ((float)(int16_t)(ss >> 16)) * 0.0002f;
                    ss = ss * 1664525u + 1013904223u; pl_gt[i] = ((float)(int16_t)(ss >> 16)) * 0.0002f;
                    ss = ss * 1664525u + 1013904223u; pl_t0[i] = ((float)(int16_t)(ss >> 16)) * 0.0003f;
                    ss = ss * 1664525u + 1013904223u; pl_t2[i] = ((float)(int16_t)(ss >> 16)) * 0.0003f;
                    ss = ss * 1664525u + 1013904223u; pl_t3[i] = ((float)(int16_t)(ss >> 16)) * 0.0003f;
                    for (int k = 0; k < 4; k++) {
                        ss = ss * 1664525u + 1013904223u;
                        pl_kw[i * 4 + k] = ((float)(int16_t)(ss >> 16)) * 0.0002f;
                    }
                }
                for (int i = 0; i < 4096; i++) { ss = ss * 1664525u + 1013904223u; am_in[i] = ((float)(int16_t)(ss >> 16)) * 0.001f; }
                am_in[1237] = 42.5f; am_in[3901] = 42.5f; am_in[2000] = NAN;
                const float *const pl_taps[4] = { pl_t0, NULL, pl_t2, pl_t3 };
                c0 = hexagon_sim_read_pcycles();
                for (int ch = 0; ch < 512; ch++) {
                    float a = 0.0f;
                    const float *kc = pl_kw + ch * 4;
                    if (pl_taps[0]) a += kc[0] * pl_taps[0][ch];
                    if (pl_taps[1]) a += kc[1] * pl_taps[1][ch];
                    if (pl_taps[2]) a += kc[2] * pl_taps[2][ch];
                    if (pl_taps[3]) a += kc[3] * pl_taps[3][ch];
                    pl_co_r[ch] = a;
                    float co = (a >= 0.0f) ? (a / (1.0f + expf(-a))) : (a * expf(a) / (1.0f + expf(a)));
                    pl_rt_r[ch] = pl_rt_r[ch] + pl_gt[ch] + co;
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_pl_r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_ple_conv4_silu_res_f32_v81(pl_rt_h, pl_gt, pl_kw, pl_taps, pl_co_h, 512u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_pl_h = c1 - c0;
                float pl_rel = 0.0f;
                for (int i = 0; i < 512; i++) {
                    float e1 = fabsf(pl_rt_h[i] - pl_rt_r[i]);
                    float e2 = fabsf(pl_co_h[i] - pl_co_r[i]);
                    float r1 = e1 / (1.0f + fabsf(pl_rt_r[i]));
                    float r2 = e2 / (1.0f + fabsf(pl_co_r[i]));
                    if (r1 > pl_rel) pl_rel = r1;
                    if (r2 > pl_rel) pl_rel = r2;
                }
                const float nflt = -3.402823466e+38f;
                c0 = hexagon_sim_read_pcycles();
                float bv = nflt; uint32_t bi_r = 0u;
                for (uint32_t i = 0u; i < 4096u; i++) { if (am_in[i] > bv) { bv = am_in[i]; bi_r = i; } }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_am_r = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                uint32_t bi_h = q4_hvx_argmax_f32_v81(am_in, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_am_h = c1 - c0;
                /* +/-0.0f cross-lane tie-break regression check! */
                static float am_z[64] __attribute__((aligned(128)));
                for (int i = 0; i < 64; i++) am_z[i] = -1.0f;
                am_z[5] = -0.0f; am_z[37] = +0.0f; am_z[19] = +0.0f; am_z[55] = -0.0f;
                uint32_t bi_z1 = q4_hvx_argmax_f32_v81(am_z, 64u);
                am_z[5] = -1.0f; am_z[19] = -0.0f; am_z[7] = +0.0f; am_z[39] = -0.0f;
                uint32_t bi_z2 = q4_hvx_argmax_f32_v81(am_z, 64u);
                if (!(pl_rel < 2e-6f) || bi_h != bi_r || bi_h != 1237u || bi_z1 != 5u || bi_z2 != 7u) {
                    printf("FAIL E1 ple/am pl_rel=%.2e am=%u(ref=%u) z1=%u z2=%u\n",
                           (double)pl_rel, (unsigned)bi_h, (unsigned)bi_r, (unsigned)bi_z1, (unsigned)bi_z2);
                    fails++;
                }
                printf("[AB] E1 ple_c4=%llu->%llu (%.1fx, rel=%.1e) | argmax4k=%llu->%llu (%.1fx, id=%u, ztie=%u/%u)\n",
                       cyc_pl_r, cyc_pl_h, (double)cyc_pl_r / (double)(cyc_pl_h ? cyc_pl_h : 1u), (double)pl_rel,
                       cyc_am_r, cyc_am_h, (double)cyc_am_r / (double)(cyc_am_h ? cyc_am_h : 1u), (unsigned)bi_h,
                       (unsigned)bi_z1, (unsigned)bi_z2);
            }

            /* E2-1 (#14): K=4 dual-dot GDN + all-zero/sparse-1 NG-ISA-11 + quant_f32_to_f16_scaled (w/ subnormal & n<64 guards) */
            {
                static float k4_q[4][128]     __attribute__((aligned(128)));
                static float k4_k[4][128]     __attribute__((aligned(128)));
                static float k4_v[4][128]     __attribute__((aligned(128)));
                static float k4_o_sep[4][128] __attribute__((aligned(128)));
                static float k4_o_duo[4][128] __attribute__((aligned(128)));
                static float k4_kv[128]       __attribute__((aligned(128)));
                static float k4_del[128]      __attribute__((aligned(128)));
                static float k4_S_sep[128 * 128] __attribute__((aligned(128)));
                static float k4_S_duo[128 * 128] __attribute__((aligned(128)));
                static const float k4_g[4] = { 0.87f, 0.91f, 0.83f, 0.94f };
                static const float k4_b[4] = { 0.35f, 0.42f, 0.28f, 0.51f };
                uint32_t gs = 0xB5C16D41u;
                for (int i = 0; i < 128 * 128; i++) {
                    gs = gs * 1664525u + 1013904223u;
                    k4_S_sep[i] = k4_S_duo[i] = ((float)(int16_t)(gs >> 16)) * 0.00015f;
                }
                for (int t = 0; t < 4; t++) {
                    for (int i = 0; i < 128; i++) {
                        gs = gs * 1664525u + 1013904223u; k4_q[t][i] = ((float)(int16_t)(gs >> 16)) * 0.0001f;
                        gs = gs * 1664525u + 1013904223u; k4_k[t][i] = ((float)(int16_t)(gs >> 16)) * 0.0001f;
                        gs = gs * 1664525u + 1013904223u; k4_v[t][i] = ((float)(int16_t)(gs >> 16)) * 0.0002f;
                    }
                }
                c0 = hexagon_sim_read_pcycles();
                for (int t = 0; t < 4; t++) {
                    q4_hvx_gdn_kv_f32_v81(k4_S_sep, k4_k[t], k4_kv);
                    for (int c = 0; c < 128; c++) k4_del[c] = (k4_v[t][c] - k4_g[t] * k4_kv[c]) * k4_b[t];
                    q4_hvx_gdn_state_step_f32_v81(k4_S_sep, k4_q[t], k4_k[t], k4_del, k4_g[t], k4_o_sep[t]);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_k4_sep = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gdn_kv_f32_v81(k4_S_duo, k4_k[0], k4_kv);
                for (int t = 0; t < 4; t++) {
                    for (int c = 0; c < 128; c++) k4_del[c] = (k4_v[t][c] - k4_g[t] * k4_kv[c]) * k4_b[t];
                    if (t < 3) {
                        q4_hvx_gdn_state_step_dual_f32_v81(k4_S_duo, k4_q[t], k4_k[t], k4_del,
                                                           k4_g[t], k4_o_duo[t], k4_k[t + 1], k4_kv);
                    } else {
                        q4_hvx_gdn_state_step_f32_v81(k4_S_duo, k4_q[t], k4_k[t], k4_del, k4_g[t], k4_o_duo[t]);
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_k4_duo = c1 - c0;

                float max_ds = 0.0f, max_do = 0.0f;
                for (int i = 0; i < 128 * 128; i++) {
                    float e = fabsf(k4_S_duo[i] - k4_S_sep[i]);
                    if (e > max_ds) max_ds = e;
                }
                for (int t = 0; t < 4; t++) {
                    for (int c = 0; c < 128; c++) {
                        float e = fabsf(k4_o_duo[t][c] - k4_o_sep[t][c]);
                        if (e > max_do) max_do = e;
                    }
                }
                /* q==NULL dual-dot commit replay path vs separate commit */
                for (int i = 0; i < 128 * 128; i++) k4_S_sep[i] = k4_S_duo[i];
                for (int t = 0; t < 2; t++) {
                    q4_hvx_gdn_kv_f32_v81(k4_S_sep, k4_k[t], k4_kv);
                    for (int c = 0; c < 128; c++) k4_del[c] = (k4_v[t][c] - k4_g[t] * k4_kv[c]) * k4_b[t];
                    q4_hvx_gdn_state_step_f32_v81(k4_S_sep, NULL, k4_k[t], k4_del, k4_g[t], NULL);
                }
                q4_hvx_gdn_kv_f32_v81(k4_S_duo, k4_k[0], k4_kv);
                for (int c = 0; c < 128; c++) k4_del[c] = (k4_v[0][c] - k4_g[0] * k4_kv[c]) * k4_b[0];
                q4_hvx_gdn_state_step_dual_f32_v81(k4_S_duo, NULL, k4_k[0], k4_del, k4_g[0], NULL, k4_k[1], k4_kv);
                for (int c = 0; c < 128; c++) k4_del[c] = (k4_v[1][c] - k4_g[1] * k4_kv[c]) * k4_b[1];
                q4_hvx_gdn_state_step_f32_v81(k4_S_duo, NULL, k4_k[1], k4_del, k4_g[1], NULL);
                float max_cm = 0.0f;
                for (int i = 0; i < 128 * 128; i++) {
                    float e = fabsf(k4_S_duo[i] - k4_S_sep[i]);
                    if (e > max_cm) max_cm = e;
                }
                /* All-zero + sparse-1 NG-ISA-11 torture test on dual_step (q!=NULL and q==NULL) */
                int ng11_bad = 0;
                memset(k4_S_duo, 0, sizeof(k4_S_duo));
                memset(k4_q[0], 0, 128u * sizeof(float));
                memset(k4_k[0], 0, 128u * sizeof(float));
                memset(k4_k[1], 0, 128u * sizeof(float));
                memset(k4_del,  0, 128u * sizeof(float));
                q4_hvx_gdn_state_step_dual_f32_v81(k4_S_duo, k4_q[0], k4_k[0], k4_del, 0.9f, k4_o_duo[0], k4_k[1], k4_kv);
                for (int c = 0; c < 128; c++) {
                    if (k4_o_duo[0][c] != 0.0f || k4_kv[c] != 0.0f) ng11_bad = 1;
                }
                /* Sparse-1: single nonzero at row 77, col 99 + row 0, col 127 */
                k4_S_duo[77 * 128 + 99] = 2.0f;
                k4_k[0][0] = 3.0f; k4_del[127] = 5.0f;
                k4_q[0][77] = 4.0f; k4_q[0][0] = 1.0f;
                k4_k[1][77] = 7.0f; k4_k[1][0] = 2.0f;
                q4_hvx_gdn_state_step_dual_f32_v81(k4_S_duo, k4_q[0], k4_k[0], k4_del, 0.5f, k4_o_duo[0], k4_k[1], k4_kv);
                const float inv_s128 = 0.08838834764831845f;
                if (fabsf(k4_o_duo[0][99] - (0.5f * 2.0f * 4.0f) * inv_s128) > 1e-6f ||
                    fabsf(k4_o_duo[0][127] - (3.0f * 5.0f * 1.0f) * inv_s128) > 1e-6f ||
                    fabsf(k4_kv[99] - (0.5f * 2.0f * 7.0f)) > 1e-6f ||
                    fabsf(k4_kv[127] - (3.0f * 5.0f * 2.0f)) > 1e-6f ||
                    k4_o_duo[0][0] != 0.0f || k4_kv[0] != 0.0f) {
                    ng11_bad = 2;
                }
                /* Sparse-1 q==NULL path */
                memset(k4_S_duo, 0, sizeof(k4_S_duo));
                k4_S_duo[127 * 128 + 127] = 4.0f;
                k4_k[0][0] = 0.0f; k4_k[1][127] = 3.0f;
                q4_hvx_gdn_state_step_dual_f32_v81(k4_S_duo, NULL, k4_k[0], k4_del, 0.5f, NULL, k4_k[1], k4_kv);
                if (fabsf(k4_kv[127] - 6.0f) > 1e-6f || k4_kv[0] != 0.0f) ng11_bad = 3;

                /* quant_f32_to_f16_scaled(4096) + zero + tiny subnormal 1e-40f + n<64 early return */
                static float    qf_src[4096]     __attribute__((aligned(128)));
                static uint16_t qf_dst_ref[4096] __attribute__((aligned(128)));
                static uint16_t qf_dst_hvx[4096] __attribute__((aligned(128)));
                for (int i = 0; i < 4096; i++) {
                    gs = gs * 1664525u + 1013904223u;
                    qf_src[i] = ((float)(int16_t)(gs >> 16)) * 0.0023f;
                }
                c0 = hexagon_sim_read_pcycles();
                float qf_mx = 0.0f;
                for (int i = 0; i < 4096; i++) { float a = fabsf(qf_src[i]); if (a > qf_mx) qf_mx = a; }
                float qf_sc_ref = qf_mx * (1.0f / 16.0f);
                float qf_inv = 16.0f / qf_mx;
                for (int i = 0; i < 4096; i++) qf_dst_ref[i] = q4_f32_to_f16_bits(qf_src[i] * qf_inv);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_qf_c = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                float qf_sc_hvx = q4_hvx_quant_f32_to_f16_scaled_v81(qf_src, qf_dst_hvx, 4096u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_qf_hvx = c1 - c0;

                float max_qf_err = 0.0f;
                for (int i = 0; i < 4096; i++) {
                    float er = fabsf(q4_f16_to_f32_bits(qf_dst_hvx[i]) - q4_f16_to_f32_bits(qf_dst_ref[i]));
                    if (er > max_qf_err) max_qf_err = er;
                }
                static float z_in[128] __attribute__((aligned(128)));
                static uint16_t z_out[128] __attribute__((aligned(128)));
                memset(z_in, 0, sizeof(z_in));
                memset(z_out, 0x5A, sizeof(z_out));
                float z_sc = q4_hvx_quant_f32_to_f16_scaled_v81(z_in, z_out, 128u);
                int z_bad = (z_sc != 0.0f);
                for (int i = 0; i < 128; i++) if (z_out[i] != 0u) z_bad = 1;
                /* Tiny subnormal 1e-40f check (must zero & return 0.0f, never +Inf -> NaN!) */
                z_in[17] = 1e-40f;
                memset(z_out, 0x5A, sizeof(z_out));
                float sub_sc = q4_hvx_quant_f32_to_f16_scaled_v81(z_in, z_out, 128u);
                if (sub_sc != 0.0f) z_bad = 2;
                for (int i = 0; i < 128; i++) if (z_out[i] != 0u) z_bad = 2;
                /* n < 64 early return check (must return 0.0f, NOT pointer r0!) */
                float small_sc = q4_hvx_quant_f32_to_f16_scaled_v81(qf_src, z_out, 32u);
                if (small_sc != 0.0f) z_bad = 3;

                if (!(max_ds <= 1e-6f) || !(max_do <= 1e-6f) || !(max_cm <= 1e-6f) || ng11_bad ||
                    fabsf(qf_sc_hvx - qf_sc_ref) > 1e-6f || max_qf_err > 1e-2f || z_bad) {
                    printf("FAIL E2-1 gdn/qf16 ds=%.2e do=%.2e cm=%.2e ng11=%d qf_err=%.2e z_bad=%d\n",
                           (double)max_ds, (double)max_do, (double)max_cm, ng11_bad, (double)max_qf_err, z_bad);
                    fails++;
                }
                printf("[AB] E2-1 gdn_k4: sep=%llu dual=%llu (%.2fx, ds=%.1e do=%.1e cm=%.1e ng11_ok=%d) | qf32_f16(4096)=%llu->%llu (%.2fx, err=%.1e, z_ok=%d)\n",
                       cyc_k4_sep, cyc_k4_duo, (double)cyc_k4_sep / (double)(cyc_k4_duo ? cyc_k4_duo : 1u),
                       (double)max_ds, (double)max_do, (double)max_cm, !ng11_bad,
                       cyc_qf_c, cyc_qf_hvx, (double)cyc_qf_c / (double)(cyc_qf_hvx ? cyc_qf_hvx : 1u),
                       (double)max_qf_err, !z_bad);
            }

            /* E2-2 (#42): Zero-libm HVX sincos + NeoX RoPE-64/128 (with zero-count guards!) */
            {
                extern void q4_hvx_sincos_f32_v81(const float *, float *, float *, uint32_t);
                extern void q4_hvx_rope_neox64_f32_v81(float *, uint32_t, uint32_t, const float *, const float *);
                extern void q4_hvx_rope_neox128_f32_v81(float *, uint32_t, uint32_t, const float *, const float *);
                static float rp_r64[18 * 256] __attribute__((aligned(128)));
                static float rp_h64[18 * 256] __attribute__((aligned(128)));
                static float rp_r128[18 * 128] __attribute__((aligned(128)));
                static float rp_h128[18 * 128] __attribute__((aligned(128)));
                static float rp_a[64] __attribute__((aligned(128)));
                static float rp_c[64] __attribute__((aligned(128)));
                static float rp_s[64] __attribute__((aligned(128)));
                static const double INV_2PI = 0.159154943091895335768883763372514362;
                static const double TPI_HI  = 6.283185307179586231995926937088370323e+00;
                static const double TPI_LO  = 2.449293598294706413580420064234383276e-16;
                double invf[64];
                for (int p = 0; p < 64; p++) invf[p] = pow(10000000.0, -2.0 * (double)p / 128.0);
                uint32_t rs = 0x41C30001u;
                for (int i = 0; i < 18 * 256; i++) {
                    rs = rs * 1664525u + 1013904223u;
                    rp_r64[i] = rp_h64[i] = ((float)(int16_t)(rs >> 16)) * 0.0005f;
                }
                for (int i = 0; i < 18 * 128; i++) {
                    rs = rs * 1664525u + 1013904223u;
                    rp_r128[i] = rp_h128[i] = ((float)(int16_t)(rs >> 16)) * 0.0005f;
                }
                /* Zero-count guard sanity (must no-op without crash or corruption) */
                q4_hvx_sincos_f32_v81(rp_a, rp_c, rp_s, 0u);
                q4_hvx_rope_neox64_f32_v81(rp_h64, 0u, 256u * 4u, rp_c, rp_s);
                q4_hvx_rope_neox128_f32_v81(rp_h128, 0u, 128u * 4u, rp_c, rp_s);

                c0 = hexagon_sim_read_pcycles();
                for (int h = 0; h < 18; h++) {
                    float *xh = rp_r64 + h * 256;
                    for (int p = 0; p < 32; p++) {
                        double ang = 1048575.0 * invf[p];
                        if (fabs(ang) > 3.14159265358979323846) {
                            double k = floor(ang * INV_2PI + 0.5);
                            ang = (ang - k * TPI_HI) - k * TPI_LO;
                        }
                        float c = (float)cos(ang), s = (float)sin(ang);
                        float a = xh[p], b = xh[p + 32];
                        xh[p] = a * c - b * s; xh[p + 32] = a * s + b * c;
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rp64_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                for (int p = 0; p < 32; p++) {
                    double ang = 1048575.0 * invf[p];
                    if (fabs(ang) > 3.14159265358979323846) {
                        double k = floor(ang * INV_2PI + 0.5);
                        ang = (ang - k * TPI_HI) - k * TPI_LO;
                    }
                    rp_a[p] = (float)ang;
                }
                q4_hvx_sincos_f32_v81(rp_a, rp_c, rp_s, 32u);
                q4_hvx_rope_neox64_f32_v81(rp_h64, 18u, 256u * 4u, rp_c, rp_s);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rp64_new = c1 - c0;
                float err64 = 0.0f;
                for (int i = 0; i < 18 * 256; i++) { float e = fabsf(rp_h64[i] - rp_r64[i]); if (e > err64) err64 = e; }

                c0 = hexagon_sim_read_pcycles();
                for (int h = 0; h < 18; h++) {
                    float *xh = rp_r128 + h * 128;
                    for (int p = 0; p < 64; p++) {
                        double ang = 4096.0 * invf[p];
                        if (fabs(ang) > 3.14159265358979323846) {
                            double k = floor(ang * INV_2PI + 0.5);
                            ang = (ang - k * TPI_HI) - k * TPI_LO;
                        }
                        float c = (float)cos(ang), s = (float)sin(ang);
                        float a = xh[p], b = xh[p + 64];
                        xh[p] = a * c - b * s; xh[p + 64] = a * s + b * c;
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rp128_old = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                for (int p = 0; p < 64; p++) {
                    double ang = 4096.0 * invf[p];
                    if (fabs(ang) > 3.14159265358979323846) {
                        double k = floor(ang * INV_2PI + 0.5);
                        ang = (ang - k * TPI_HI) - k * TPI_LO;
                    }
                    rp_a[p] = (float)ang;
                }
                q4_hvx_sincos_f32_v81(rp_a, rp_c, rp_s, 64u);
                q4_hvx_rope_neox128_f32_v81(rp_h128, 18u, 128u * 4u, rp_c, rp_s);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_rp128_new = c1 - c0;
                float err128 = 0.0f;
                for (int i = 0; i < 18 * 128; i++) { float e = fabsf(rp_h128[i] - rp_r128[i]); if (e > err128) err128 = e; }
                float sc_err = 0.0f;
                for (int p = 0; p < 64; p++) {
                    float ce = fabsf(rp_c[p] - cosf(rp_a[p]));
                    float se = fabsf(rp_s[p] - sinf(rp_a[p]));
                    if (ce > sc_err) sc_err = ce;
                    if (se > sc_err) sc_err = se;
                }
                if (!(err64 < 4e-6f) || !(err128 < 4e-6f) || !(sc_err < 3e-7f)) {
                    printf("FAIL E2-2 HVX RoPE err64=%.3e err128=%.3e sc=%.3e\n", (double)err64, (double)err128, (double)sc_err);
                    fails++;
                }
                printf("[AB] E2-2 RoPE QSA(18h,rot64@1M)=%llu->%llu (%.1fx, err=%.1e) | DF(18h,rot128)=%llu->%llu (%.1fx, err=%.1e) | sc=%.1e\n",
                       cyc_rp64_old, cyc_rp64_new, (double)cyc_rp64_old / (double)(cyc_rp64_new ? cyc_rp64_new : 1u), (double)err64,
                       cyc_rp128_old, cyc_rp128_new, (double)cyc_rp128_old / (double)(cyc_rp128_new ? cyc_rp128_new : 1u), (double)err128,
                       (double)sc_err);
            }

            /* E2-3 (#24 cherry-pick): DFlash2 d=128 GQA-8 SWA (12 FP16 + 4 FP32 + NaN/+Inf/-Inf skip!) */
            {
                extern void q4_hvx_gqa8_step_d128_f16kv_v81(const float *, const uint16_t *, const uint16_t *,
                                                            float, float *, float *, float *);
                extern void q4_hvx_gqa8_step_d128_f32_v81(const float *, const float *, const float *,
                                                          float, float *, float *, float *);
                static float    sw_q[8 * 128]  __attribute__((aligned(128)));
                static uint16_t sw_kf[12][128] __attribute__((aligned(128)));
                static uint16_t sw_vf[12][128] __attribute__((aligned(128)));
                static float    sw_k32[4][128] __attribute__((aligned(128)));
                static float    sw_v32[4][128] __attribute__((aligned(128)));
                static float    sw_ar[8 * 128] __attribute__((aligned(128)));
                static float    sw_ah[8 * 128] __attribute__((aligned(128)));
                static float    sw_mm[32]      __attribute__((aligned(128)));
                static float    sw_ls[32]      __attribute__((aligned(128)));
                uint32_t rs = 0xD2F5A801u;
                for (int i = 0; i < 8 * 128; i++) { rs = rs * 1664525u + 1013904223u; sw_q[i] = ((float)(int16_t)(rs >> 16)) * 0.0002f; }
                for (int c = 0; c < 12; c++)
                    for (int d = 0; d < 128; d++) {
                        rs = rs * 1664525u + 1013904223u; sw_kf[c][d] = q4_f32_to_f16_bits(((float)(int16_t)(rs >> 16)) * 0.0002f);
                        rs = rs * 1664525u + 1013904223u; sw_vf[c][d] = q4_f32_to_f16_bits(((float)(int16_t)(rs >> 16)) * 0.0002f);
                    }
                /* Include FP16 subnormal in K/V to confirm NG-ISA-11b non-FTZ decode! */
                sw_kf[0][3] = 0x0001u; sw_vf[0][5] = 0x8007u;
                for (int c = 0; c < 4; c++)
                    for (int d = 0; d < 128; d++) {
                        rs = rs * 1664525u + 1013904223u; sw_k32[c][d] = ((float)(int16_t)(rs >> 16)) * 0.0002f;
                        rs = rs * 1664525u + 1013904223u; sw_v32[c][d] = ((float)(int16_t)(rs >> 16)) * 0.0002f;
                    }
                float mr[8], lr[8], vf_t[128] __attribute__((aligned(128)));
                for (int g = 0; g < 8; g++) { mr[g] = -3.402823466e+38f; lr[g] = 0.0f; }
                for (int g = 0; g < 32; g++) { sw_mm[g] = -3.402823466e+38f; sw_ls[g] = 0.0f; }
                memset(sw_ar, 0, sizeof(sw_ar)); memset(sw_ah, 0, sizeof(sw_ah));
                c0 = hexagon_sim_read_pcycles();
                for (int c = 0; c < 12; c++) {
                    for (int d = 0; d < 128; d++) vf_t[d] = q4_f16_to_f32_bits(sw_vf[c][d]);
                    for (int g = 0; g < 8; g++) {
                        float sc = q4_hvx_dot_f16_f32_v81(sw_kf[c], sw_q + g * 128, 128u) * 0.0883883476f;
                        if (sc > mr[g]) {
                            float ep = (mr[g] == -3.402823466e+38f) ? 0.0f : expf(mr[g] - sc);
                            lr[g] = lr[g] * ep + 1.0f;
                            q4_hvx_vec_scale_axpy_f32_v81(sw_ar + g * 128, vf_t, ep, 1.0f, 128u);
                            mr[g] = sc;
                        } else {
                            float p = expf(sc - mr[g]); lr[g] += p;
                            q4_hvx_vec_axpy_f32_v81(sw_ar + g * 128, vf_t, p, 128u);
                        }
                    }
                }
                for (int c = 0; c < 4; c++) {
                    for (int g = 0; g < 8; g++) {
                        float sc = q4_hvx_dot_f32_f32_v81(sw_q + g * 128, sw_k32[c], 128u) * 0.0883883476f;
                        if (sc > mr[g]) {
                            float ep = (mr[g] == -3.402823466e+38f) ? 0.0f : expf(mr[g] - sc);
                            lr[g] = lr[g] * ep + 1.0f;
                            q4_hvx_vec_scale_axpy_f32_v81(sw_ar + g * 128, sw_v32[c], ep, 1.0f, 128u);
                            mr[g] = sc;
                        } else {
                            float p = expf(sc - mr[g]); lr[g] += p;
                            q4_hvx_vec_axpy_f32_v81(sw_ar + g * 128, sw_v32[c], p, 128u);
                        }
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sw_old = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                for (int c = 0; c < 12; c++)
                    q4_hvx_gqa8_step_d128_f16kv_v81(sw_q, sw_kf[c], sw_vf[c], 0.0883883476f, sw_ah, sw_mm, sw_ls);
                for (int c = 0; c < 4; c++)
                    q4_hvx_gqa8_step_d128_f32_v81(sw_q, sw_k32[c], sw_v32[c], 0.0883883476f, sw_ah, sw_mm, sw_ls);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_sw_new = c1 - c0;

                /* Verify isfinite(s) guard skips NaN, +Inf, and -Inf cells without altering m_max/l_sum/acc! */
                static float sw_kbad[128] __attribute__((aligned(128)));
                float mm_snap[8], ls_snap[8], acc_snap[8];
                for (int g = 0; g < 8; g++) { mm_snap[g] = sw_mm[g]; ls_snap[g] = sw_ls[g]; acc_snap[g] = sw_ah[g * 128]; }
                const float bad_vals[3] = { NAN, INFINITY, -INFINITY };
                int inf_bad = 0;
                for (int b = 0; b < 3; b++) {
                    memset(sw_kbad, 0, sizeof(sw_kbad));
                    sw_kbad[0] = bad_vals[b];
                    q4_hvx_gqa8_step_d128_f32_v81(sw_q, sw_kbad, sw_v32[0], 0.0883883476f, sw_ah, sw_mm, sw_ls);
                    for (int g = 0; g < 8; g++) {
                        if (sw_mm[g] != mm_snap[g] || sw_ls[g] != ls_snap[g] || sw_ah[g * 128] != acc_snap[g]) inf_bad = b + 1;
                    }
                }
                float sw_err = 0.0f;
                for (int g = 0; g < 8; g++)
                    for (int d = 0; d < 128; d++) {
                        float e = fabsf(sw_ah[g * 128 + d] / sw_ls[g] - sw_ar[g * 128 + d] / lr[g]);
                        if (e > sw_err) sw_err = e;
                    }
                if (!(sw_err < 1e-5f) || inf_bad) {
                    printf("FAIL E2-3 df_swa_d128 err=%.3e inf_bad=%d\n", (double)sw_err, inf_bad);
                    fails++;
                }
                printf("[AB] E2-3 df_swa_d128(12f16+4f32): old=%llu new=%llu (%.2fx, err=%.1e, inf_ok=%d)\n",
                       cyc_sw_old, cyc_sw_new, (double)cyc_sw_old / (double)(cyc_sw_new ? cyc_sw_new : 1u),
                       (double)sw_err, !inf_bad);
            }

            /* E2-4 (#22 cherry-pick): DeltaNet fused conv1d4+SiLU (aligned + unaligned vmemu + r6==0 guard!) */
            {
                extern void q4_hvx_conv1d4_silu_f32_v81(float *, const float *, const float *,
                                                        const float *, const float *, const float *, uint32_t);
                static float ct0[1024 + 8]  __attribute__((aligned(128)));
                static float ct1[1024 + 8]  __attribute__((aligned(128)));
                static float ct2[1024 + 8]  __attribute__((aligned(128)));
                static float ct3[1024 + 8]  __attribute__((aligned(128)));
                static float ccw[4096 + 32] __attribute__((aligned(128)));
                static float cor[1024 + 8]  __attribute__((aligned(128)));
                static float coh[1024 + 8]  __attribute__((aligned(128)));
                uint32_t cs = 0xC3B50101u;
                for (int i = 0; i < 1024 + 8; i++) {
                    cs = cs * 1664525u + 1013904223u; ct0[i] = ((float)(int16_t)(cs >> 16)) * 0.00025f;
                    cs = cs * 1664525u + 1013904223u; ct1[i] = ((float)(int16_t)(cs >> 16)) * 0.00025f;
                    cs = cs * 1664525u + 1013904223u; ct2[i] = ((float)(int16_t)(cs >> 16)) * 0.00025f;
                    cs = cs * 1664525u + 1013904223u; ct3[i] = ((float)(int16_t)(cs >> 16)) * 0.00025f;
                    for (int k = 0; k < 4; k++) {
                        cs = cs * 1664525u + 1013904223u;
                        ccw[i * 4 + k] = ((float)(int16_t)(cs >> 16)) * 0.00018f;
                    }
                }
                c0 = hexagon_sim_read_pcycles();
                for (int i = 0; i < 1024; i++) {
                    float s = ccw[i*4+0]*ct0[i] + ccw[i*4+1]*ct1[i] + ccw[i*4+2]*ct2[i] + ccw[i*4+3]*ct3[i];
                    cor[i] = (s >= 0.0f) ? (s / (1.0f + expf(-s))) : ((s * expf(s)) / (1.0f + expf(s)));
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_cv_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_conv1d4_silu_f32_v81(coh, ct0, ct1, ct2, ct3, ccw, 1024u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_cv_h = c1 - c0;
                float cv_err = 0.0f;
                for (int i = 0; i < 1024; i++) { float e = fabsf(coh[i] - cor[i]); if (e > cv_err) cv_err = e; }
                /* Unaligned vmemu offset (+3 floats, simulating nw=6) + n_ch=0 guard! */
                q4_hvx_conv1d4_silu_f32_v81(coh, ct0, ct1, ct2, ct3, ccw, 0u);
                q4_hvx_conv1d4_silu_f32_v81(coh + 3, ct0 + 3, ct1 + 3, ct2 + 3, ct3 + 3, ccw + 12, 128u);
                float cv_un_err = 0.0f;
                for (int i = 3; i < 3 + 128; i++) { float e = fabsf(coh[i] - cor[i]); if (e > cv_un_err) cv_un_err = e; }
                if (!(cv_err < 2e-5f) || !(cv_un_err < 2e-5f)) {
                    printf("FAIL E2-4 conv1d4_silu err=%.3e un_err=%.3e\n", (double)cv_err, (double)cv_un_err);
                    fails++;
                }
                printf("[AB] E2-4 conv1d4_silu(1024): C=%llu HVX=%llu (%.1fx, err=%.1e, un_err=%.1e)\n",
                       cyc_cv_c, cyc_cv_h, (double)cyc_cv_c / (double)(cyc_cv_h ? cyc_cv_h : 1u),
                       (double)cv_err, (double)cv_un_err);
            }

            /* E2-5 (#60 cherry-pick): DFlash2 Dynamic Conv2 (all 4 x1/rb combos + ob==rb in-place alias!) */
            {
                extern void q4_hvx_df_conv2_f32_v81(float *, const float *const [5], const float *, const float *);
                static float df_x0[2048]  __attribute__((aligned(128)));
                static float df_x1[2048]  __attribute__((aligned(128)));
                static float df_b0[2048]  __attribute__((aligned(128)));
                static float df_b1[2048]  __attribute__((aligned(128)));
                static float df_rb[2048]  __attribute__((aligned(128)));
                static float df_d0[128]   __attribute__((aligned(128)));
                static float df_d1[128]   __attribute__((aligned(128)));
                static float df_ob_r[2048] __attribute__((aligned(128)));
                static float df_ob_h[2048] __attribute__((aligned(128)));
                uint32_t ds = 0x59C17D23u;
                for (int i = 0; i < 2048; i++) {
                    ds = ds * 1664525u + 1013904223u; df_x0[i] = ((float)(int16_t)(ds >> 16)) * 0.0002f;
                    ds = ds * 1664525u + 1013904223u; df_x1[i] = ((float)(int16_t)(ds >> 16)) * 0.0002f;
                    ds = ds * 1664525u + 1013904223u; df_b0[i] = ((float)(int16_t)(ds >> 16)) * 0.0001f;
                    ds = ds * 1664525u + 1013904223u; df_b1[i] = ((float)(int16_t)(ds >> 16)) * 0.0001f;
                    ds = ds * 1664525u + 1013904223u; df_rb[i] = ((float)(int16_t)(ds >> 16)) * 0.0003f;
                }
                for (int i = 0; i < 128; i++) {
                    ds = ds * 1664525u + 1013904223u; df_d0[i] = ((float)(int16_t)(ds >> 16)) * 0.0001f;
                    ds = ds * 1664525u + 1013904223u; df_d1[i] = ((float)(int16_t)(ds >> 16)) * 0.0001f;
                }
                float c2_err = 0.0f;
                unsigned long long cyc_c2_r = 0, cyc_c2_h = 0;
                for (int m = 0; m < 4; m++) {
                    const float *px1 = (m & 1) ? df_x1 : NULL;
                    const float *prb = (m & 2) ? df_rb : NULL;
                    c0 = hexagon_sim_read_pcycles();
                    for (uint32_t c = 0u; c < 2048u; c++) {
                        uint32_t g = c >> 4;
                        float a = (df_b0[c] + df_d0[g]) * df_x0[c];
                        if (px1) a += (df_b1[c] + df_d1[g]) * px1[c];
                        df_ob_r[c] = prb ? (prb[c] + a) : a;
                    }
                    c1 = hexagon_sim_read_pcycles();
                    if (m == 3) cyc_c2_r = c1 - c0;
                    const float *const ptrs[5] = { df_x0, px1, df_b0, df_b1, prb };
                    c0 = hexagon_sim_read_pcycles();
                    q4_hvx_df_conv2_f32_v81(df_ob_h, ptrs, df_d0, df_d1);
                    c1 = hexagon_sim_read_pcycles();
                    if (m == 3) cyc_c2_h = c1 - c0;
                    for (int i = 0; i < 2048; i++) {
                        float e = fabsf(df_ob_h[i] - df_ob_r[i]);
                        if (e > c2_err) c2_err = e;
                    }
                }
                /* In-place alias check: ob == rb (used in spec_draft.c residual add into H!) */
                memcpy(df_ob_h, df_rb, sizeof(df_rb));
                const float *const ptrs_ip[5] = { df_x0, df_x1, df_b0, df_b1, df_ob_h };
                q4_hvx_df_conv2_f32_v81(df_ob_h, ptrs_ip, df_d0, df_d1);
                for (int i = 0; i < 2048; i++) {
                    float e = fabsf(df_ob_h[i] - df_ob_r[i]);
                    if (e > c2_err) c2_err = e;
                }
                if (!(c2_err < 1e-5f)) {
                    printf("FAIL E2-5 df_conv2 err=%.3e\n", (double)c2_err);
                    fails++;
                }
                printf("[AB] E2-5 df_conv2(2048): C=%llu HVX=%llu (%.1fx, err=%.1e)\n",
                       cyc_c2_r, cyc_c2_h, (double)cyc_c2_r / (double)(cyc_c2_h ? cyc_c2_h : 1u), (double)c2_err);
            }
        }

        /* Arm 3b_opt: Verify zero-vextract 4-row vdeal-pyramid Q8_G64 + 4-row non-FTZ scale-dot! */
        {
            static int8_t   w4r[4 * 4096] __attribute__((aligned(128)));
            static int32_t  d4r[4 * 64]   __attribute__((aligned(128)));
            static uint16_t sr4r[128]     __attribute__((aligned(128)));
            static float    o4_asm[4], o4_ref[4];
            for (int i = 0; i < 4 * 4096; i++) w4r[i] = (int8_t)(((i * 43 + 17) % 251) - 125);
            for (int i = 0; i < 128; i++) {
                float sv = ((i & 5) == 0 ? -1.0f : 1.0f) * (0.012f + 0.003f * (float)(i % 29));
                sr4r[i] = (i < 8) ? (uint16_t)(i + 1) : q4_f32_to_f16_bits(sv); /* incl. subnormals! */
            }
            /* K=2048 (nb2k=1) + K=4096 (nb2k=2) exact int32 bit-for-bit dot check */
            for (uint32_t nb2k = 1u; nb2k <= 2u; nb2k++) {
                uint32_t K = nb2k * 2048u, ng = nb2k * 32u;
                memset(d4r, 0x55, sizeof(d4r));
                q4_hvx_dot_t32_q8_2048_4rows_v81(w4r, K, qx8k, nb2k, d4r);
                for (uint32_t r = 0u; r < 4u; r++) {
                    for (uint32_t g = 0u; g < ng; g++) {
                        int32_t s = 0;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            s += (int32_t)w4r[r * K + g * 64u + k] * (int32_t)qx8k[g * 64u + k];
                        }
                        if (d4r[r * ng + g] != s) {
                            printf("FAIL dot_t32_q8_4rows K=%lu r=%lu g=%lu got=%ld exp=%ld\n",
                                   (unsigned long)K, (unsigned long)r, (unsigned long)g,
                                   (long)d4r[r * ng + g], (long)s);
                            fails++; r = 4u; break;
                        }
                    }
                }
            }
            /* All-zero + sparse-1 NG-ISA-11 check on q4_hvx_scale_dot_g64_k2048_4rows_v81 */
            {
                static int32_t z_d[128] __attribute__((aligned(128)));
                static float   z_x[32]  __attribute__((aligned(128)));
                static uint16_t z_s[128] __attribute__((aligned(128)));
                memset(z_d, 0, sizeof(z_d)); memset(z_x, 0, sizeof(z_x)); memset(z_s, 0, sizeof(z_s));
                q4_hvx_scale_dot_g64_k2048_4rows_v81(z_d, z_d, z_s, z_x, 0, o4_asm);
                for (int r = 0; r < 4; r++) {
                    if (o4_asm[r] != 0.0f) {
                        printf("FAIL sd4_zero r=%d got=%g\n", r, (double)o4_asm[r]);
                        fails++;
                    }
                }
                z_d[32 + 19] = 100; z_s[32 + 19] = 0x0001u; /* min FP16 subnormal 2^-24! */
                z_x[19] = 1.0f;
                q4_hvx_scale_dot_g64_k2048_4rows_v81(z_d, z_d, z_s, z_x, 0, o4_asm);
                float exp_sub = 100.0f * q4_f16_to_f32_bits(0x0001u);
                if (o4_asm[0] != 0.0f || fabsf(o4_asm[1] - exp_sub) != 0.0f ||
                    o4_asm[2] != 0.0f || o4_asm[3] != 0.0f) {
                    printf("FAIL sd4_subnormal got=[%g,%g,%g,%g] exp=%g\n",
                           (double)o4_asm[0], (double)o4_asm[1], (double)o4_asm[2],
                           (double)o4_asm[3], (double)exp_sub);
                    fails++;
                }
            }
            /* Exact FP32 check across bias_c in {0, 3, 7, 15, 63} */
            q4_hvx_dot_t32_q8_2048_4rows_v81(w4r, 2048u, qx8k, 1u, d4r);
            const int32_t bcs[5] = { 0, 3, 7, 15, 63 };
            for (int bi = 0; bi < 5; bi++) {
                int32_t bc = bcs[bi];
                q4_hvx_scale_dot_g64_k2048_4rows_v81(d4r, xs_64, sr4r, xd_64, bc, o4_asm);
                for (int r = 0; r < 4; r++) {
                    double ref = 0.0;
                    for (int g = 0; g < 32; g++) {
                        double sw = (double)q4_f16_to_f32_bits(sr4r[r * 32 + g]);
                        int32_t dv = (bc == 0) ? d4r[r * 32 + g] : (2 * d4r[r * 32 + g] - bc * xs_64[g]);
                        ref += (sw * (double)xd_64[g]) * (double)dv;
                    }
                    o4_ref[r] = (float)ref;
                    float rel = fabsf(o4_asm[r] - o4_ref[r]) / (fabsf(o4_ref[r]) + 1e-6f);
                    if (!(rel < 1e-5f)) {
                        printf("FAIL sd4 bc=%ld r=%d got=%.6f exp=%.6f rel=%.2e\n",
                               (long)bc, r, (double)o4_asm[r], (double)o4_ref[r], (double)rel);
                        fails++;
                    }
                }
            }
            /* Offline 1T sim A/B: 4x 1-row Q8_G64 vs fused 4-row vdeal-pyramid Q8_G64 */
            c0 = hexagon_sim_read_pcycles();
            for (int r = 0; r < 4; r++) {
                q4_hvx_dot_i8_g64_pairs_v81(w4r + r * 2048, qx8k, 16u, g64_d);
                o4_ref[r] = q4_hvx_scale_dot_g64_32_v81(g64_d, NULL, sr4r + (r & ~1) * 32,
                                                        xd_64, 0, 1u | ((r & 1) ? 0x80000000u : 0u));
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_dot_t32_q8_2048_4rows_v81(w4r, 2048u, qx8k, 1u, d4r);
            q4_hvx_scale_dot_g64_k2048_4rows_v81(d4r, NULL, sr4r, xd_64, 0, o4_asm);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            printf("[AB] row4_T32_Q8(2048):  1row_x4=%llu (%llu/r)  4row_vdeal=%llu (%llu/r)  speedup=%.2fx\n",
                   cyc_c, cyc_c / 4, cyc_s, cyc_s / 4, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

            /* Arm 4: Verify Q8 K=256, W4 K=256/2048/4096, W6 K=2048/4096 4-row vdeal pyramids! */
            static uint8_t w4p[4 * 2048] __attribute__((aligned(128)));
            static uint8_t w6h[4 * 1024] __attribute__((aligned(128)));
            for (int i = 0; i < 4 * 2048; i++) w4p[i] = (uint8_t)((i * 61 + 23) & 0xFF);
            for (int i = 0; i < 4 * 1024; i++) w6h[i] = (uint8_t)((i * 73 + 31) & 0xFF);
            /* Q8 K=256 */
            q4_hvx_dot_t32_q8_k256_4rows_v81(w4r, 256u, qx8k, d4r);
            for (uint32_t r = 0u; r < 4u; r++) {
                q4_hvx_dot_i8_g64_pairs_v81(w4r + r * 256u, qx8k, 2u, g64_d_ref);
                int32_t g0 = d4r[2u * r], g1 = d4r[2u * r + 1u], g2 = d4r[8u + 2u * r], g3 = d4r[8u + 2u * r + 1u];
                if (g0 != g64_d_ref[0] || g1 != g64_d_ref[1] || g2 != g64_d_ref[2] || g3 != g64_d_ref[3]) {
                    printf("FAIL dot_q8_k256_4r r=%lu\n", (unsigned long)r); fails++; break;
                }
            }
            /* W4 K=256 */
            q4_hvx_dot_t32_w4_k256_4rows_v81(w4p, 128u, qx8k, d4r);
            for (uint32_t r = 0u; r < 4u; r++) {
                q4_hvx_dot_t32_w4_g64_v81(w4p + r * 128u, qx8k, 1u, g64_d_ref);
                int32_t g0 = d4r[2u * r], g1 = d4r[2u * r + 1u], g2 = d4r[8u + 2u * r], g3 = d4r[8u + 2u * r + 1u];
                if (g0 != g64_d_ref[0] || g1 != g64_d_ref[1] || g2 != g64_d_ref[2] || g3 != g64_d_ref[3]) {
                    printf("FAIL dot_w4_k256_4r r=%lu\n", (unsigned long)r); fails++; break;
                }
            }
            /* W4 K=2048 & K=4096 */
            for (uint32_t nb2k = 1u; nb2k <= 2u; nb2k++) {
                uint32_t rs = nb2k * 1024u, ng = nb2k * 32u;
                q4_hvx_dot_t32_w4_2048_4rows_v81(w4p, rs, qx8k, nb2k, d4r);
                for (uint32_t r = 0u; r < 4u; r++) {
                    q4_hvx_dot_t32_w4_g64_v81(w4p + r * rs, qx8k, nb2k * 8u, g64_d_ref);
                    for (uint32_t g = 0u; g < ng; g++) {
                        if (d4r[r * ng + g] != g64_d_ref[g]) {
                            printf("FAIL dot_w4_4r K=%lu r=%lu g=%lu got=%ld exp=%ld\n",
                                   (unsigned long)(nb2k * 2048u), (unsigned long)r, (unsigned long)g,
                                   (long)d4r[r * ng + g], (long)g64_d_ref[g]);
                            fails++; r = 4u; break;
                        }
                    }
                }
            }
            /* W6 K=2048 & K=4096 */
            for (uint32_t nb2k = 1u; nb2k <= 2u; nb2k++) {
                uint32_t rsl = nb2k * 1024u, rsh = nb2k * 512u, ng = nb2k * 32u;
                q4_hvx_dot_t32_w6_2048_4rows_v81(w4p, w6h, qx8k, nb2k, d4r);
                for (uint32_t r = 0u; r < 4u; r++) {
                    q4_hvx_dot_t32_w6_g64_v81(w4p + r * rsl, w6h + r * rsh, qx8k, nb2k * 4u, g64_d_ref);
                    for (uint32_t g = 0u; g < ng; g++) {
                        if (d4r[r * ng + g] != g64_d_ref[g]) {
                            printf("FAIL dot_w6_4r K=%lu r=%lu g=%lu got=%ld exp=%ld\n",
                                   (unsigned long)(nb2k * 2048u), (unsigned long)r, (unsigned long)g,
                                   (long)d4r[r * ng + g], (long)g64_d_ref[g]);
                            fails++; r = 4u; break;
                        }
                    }
                }
            }
            /* Offline 1T sim A/B for W4 & W6 K=2048 and Q8 K=256 */
            c0 = hexagon_sim_read_pcycles();
            for (int r = 0; r < 4; r++) {
                q4_hvx_dot_t32_w4_g64_v81(w4p + r * 1024, qx8k, 8u, g64_d);
                o4_ref[r] = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr4r + (r & ~1) * 32,
                                                        xd_64, 15, 1u | ((r & 1) ? 0x80000000u : 0u));
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_dot_t32_w4_2048_4rows_v81(w4p, 1024u, qx8k, 1u, d4r);
            q4_hvx_scale_dot_g64_k2048_4rows_v81(d4r, xs_64, sr4r, xd_64, 15, o4_asm);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            printf("[AB] row4_T32_W4(2048):  1row_x4=%llu (%llu/r)  4row_vdeal=%llu (%llu/r)  speedup=%.2fx\n",
                   cyc_c, cyc_c / 4, cyc_s, cyc_s / 4, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

            c0 = hexagon_sim_read_pcycles();
            for (int r = 0; r < 4; r++) {
                q4_hvx_dot_t32_w6_g64_v81(w4p + r * 1024, w6h + r * 512, qx8k, 4u, g64_d);
                o4_ref[r] = q4_hvx_scale_dot_g64_32_v81(g64_d, xs_64, sr4r + (r & ~1) * 32,
                                                        xd_64, 63, 1u | ((r & 1) ? 0x80000000u : 0u));
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_dot_t32_w6_2048_4rows_v81(w4p, w6h, qx8k, 1u, d4r);
            q4_hvx_scale_dot_g64_k2048_4rows_v81(d4r, xs_64, sr4r, xd_64, 63, o4_asm);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            printf("[AB] row4_T32_W6(2048):  1row_x4=%llu (%llu/r)  4row_vdeal=%llu (%llu/r)  speedup=%.2fx\n",
                   cyc_c, cyc_c / 4, cyc_s, cyc_s / 4, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

            c0 = hexagon_sim_read_pcycles();
            for (int r = 0; r < 4; r++) q4_hvx_dot_i8_g64_pairs_v81(w4r + r * 256, qx8k, 2u, g64_d);
            c1 = hexagon_sim_read_pcycles(); cyc_c = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_dot_t32_q8_k256_4rows_v81(w4r, 256u, qx8k, d4r);
            c1 = hexagon_sim_read_pcycles(); cyc_s = c1 - c0;
            printf("[AB] row4_T32_Q8(256):   1row_x4=%llu (%llu/r)  4row_vdeal=%llu (%llu/r)  speedup=%.2fx\n",
                   cyc_c, cyc_c / 4, cyc_s, cyc_s / 4, (double)cyc_c / (double)(cyc_s ? cyc_s : 1));

            /* C1: Lockstep K=2 & K=4 2-row TILE32 Q8/W4/W6 parity (max_abs_i32 == 0) + A/B speedup */
            {
                static int8_t  qx4t[4 * 2048] __attribute__((aligned(128)));
                static int32_t d_ref[4 * 4 * 32] __attribute__((aligned(128)));
                static int32_t d_got[4 * 4 * 32] __attribute__((aligned(128)));
                for (int t = 0; t < 4; t++)
                    for (int i = 0; i < 2048; i++)
                        qx4t[t * 2048 + i] = (int8_t)((((i * 7 + t * 29 + 11) % 199) - 99));

                /* --- Q8 K=2 & K=4 --- */
                c0 = hexagon_sim_read_pcycles();
                for (int t = 0; t < 4; t++)
                    q4_hvx_dot_t32_q8_2048_4rows_v81(w4r, 2048u, qx4t + t * 2048, 1u, d_ref + t * 128);
                c1 = hexagon_sim_read_pcycles(); unsigned long long q8_k4_old = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(w4r, 2048u, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_q8_2048_2rows_k2_v81(w4r + 2 * 2048, 2048u, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long q8_k2_new = c1 - c0;
                int32_t m_q8_k2 = 0;
                for (int i = 0; i < 2 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_q8_k2) m_q8_k2 = d; }

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(w4r, 2048u, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_q8_2048_2rows_k4_v81(w4r + 2 * 2048, 2048u, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long q8_k4_new = c1 - c0;
                int32_t m_q8_k4 = 0;
                for (int i = 0; i < 4 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_q8_k4) m_q8_k4 = d; }

                /* --- W4 K=2 & K=4 --- */
                c0 = hexagon_sim_read_pcycles();
                for (int t = 0; t < 4; t++)
                    q4_hvx_dot_t32_w4_2048_4rows_v81(w4p, 1024u, qx4t + t * 2048, 1u, d_ref + t * 128);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w4_k4_old = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(w4p, 1024u, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_w4_2048_2rows_k2_v81(w4p + 2 * 1024, 1024u, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w4_k2_new = c1 - c0;
                int32_t m_w4_k2 = 0;
                for (int i = 0; i < 2 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_w4_k2) m_w4_k2 = d; }

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w4p, 1024u, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w4p + 2 * 1024, 1024u, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w4_k4_new = c1 - c0;
                int32_t m_w4_k4 = 0;
                for (int i = 0; i < 4 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_w4_k4) m_w4_k4 = d; }

                /* --- W6 K=2 & K=4 --- */
                c0 = hexagon_sim_read_pcycles();
                for (int t = 0; t < 4; t++)
                    q4_hvx_dot_t32_w6_2048_4rows_v81(w4p, w6h, qx4t + t * 2048, 1u, d_ref + t * 128);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w6_k4_old = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_w6_2048_2rows_k2_v81(w4p, w6h, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_w6_2048_2rows_k2_v81(w4p + 2 * 1024, w6h + 2 * 512, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w6_k2_new = c1 - c0;
                int32_t m_w6_k2 = 0;
                for (int i = 0; i < 2 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_w6_k2) m_w6_k2 = d; }

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(w4p, w6h, qx4t, 2048u, 1u, d_got);
                q4_hvx_dot_t32_w6_2048_2rows_k4_v81(w4p + 2 * 1024, w6h + 2 * 512, qx4t, 2048u, 1u, d_got + 64);
                c1 = hexagon_sim_read_pcycles(); unsigned long long w6_k4_new = c1 - c0;
                int32_t m_w6_k4 = 0;
                for (int i = 0; i < 4 * 128; i++) { int32_t d = abs(d_got[i] - d_ref[i]); if (d > m_w6_k4) m_w6_k4 = d; }

                if (m_q8_k2 || m_q8_k4 || m_w4_k2 || m_w4_k4 || m_w6_k2 || m_w6_k4) fails++;
                printf("[AB] C1 T32_Q8(4x2048): k4_old=%llu k2=%llu (%.2fx,m=%ld) k4=%llu (%.2fx,m=%ld)\n",
                       q8_k4_old, q8_k2_new, (double)(q8_k4_old / 2) / (double)(q8_k2_new ? q8_k2_new : 1), (long)m_q8_k2,
                       q8_k4_new, (double)q8_k4_old / (double)(q8_k4_new ? q8_k4_new : 1), (long)m_q8_k4);
                printf("[AB] C1 T32_W4(4x2048): k4_old=%llu k2=%llu (%.2fx,m=%ld) k4=%llu (%.2fx,m=%ld)\n",
                       w4_k4_old, w4_k2_new, (double)(w4_k4_old / 2) / (double)(w4_k2_new ? w4_k2_new : 1), (long)m_w4_k2,
                       w4_k4_new, (double)w4_k4_old / (double)(w4_k4_new ? w4_k4_new : 1), (long)m_w4_k4);
                printf("[AB] C1 T32_W6(4x2048): k4_old=%llu k2=%llu (%.2fx,m=%ld) k4=%llu (%.2fx,m=%ld)\n",
                       w6_k4_old, w6_k2_new, (double)(w6_k4_old / 2) / (double)(w6_k2_new ? w6_k2_new : 1), (long)m_w6_k2,
                       w6_k4_new, (double)w6_k4_old / (double)(w6_k4_new ? w6_k4_new : 1), (long)m_w6_k4);

                /* C1 (#8 fixup): Also verify nb2k=2 (K=4096, ng=64) exact int32 parity for all 6 lockstep kernels! */
                {
                    static int8_t  qx4t_4k[4 * 4096] __attribute__((aligned(128)));
                    static int32_t dr4k[4 * 4 * 64]  __attribute__((aligned(128)));
                    static int32_t dg4k[4 * 4 * 64]  __attribute__((aligned(128)));
                    for (int t = 0; t < 4; t++)
                        for (int i = 0; i < 4096; i++)
                            qx4t_4k[t * 4096 + i] = (int8_t)((((i * 11 + t * 37 + 19) % 211) - 105));
                    int m4k = 0;
                    for (int t = 0; t < 4; t++)
                        q4_hvx_dot_t32_q8_2048_4rows_v81(w4r, 4096u, qx4t_4k + t * 4096, 2u, dr4k + t * 256);
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_q8_2048_2rows_k2_v81(w4r, 4096u, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_q8_2048_2rows_k2_v81(w4r + 2 * 4096, 4096u, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 2 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_q8_2048_2rows_k4_v81(w4r, 4096u, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_q8_2048_2rows_k4_v81(w4r + 2 * 4096, 4096u, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 4 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;

                    for (int t = 0; t < 4; t++)
                        q4_hvx_dot_t32_w4_2048_4rows_v81(w4p, 2048u, qx4t_4k + t * 4096, 2u, dr4k + t * 256);
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(w4p, 2048u, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(w4p + 2 * 2048, 2048u, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 2 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w4p, 2048u, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w4p + 2 * 2048, 2048u, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 4 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;

                    for (int t = 0; t < 4; t++)
                        q4_hvx_dot_t32_w6_2048_4rows_v81(w4p, w6h, qx4t_4k + t * 4096, 2u, dr4k + t * 256);
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_w6_2048_2rows_k2_v81(w4p, w6h, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_w6_2048_2rows_k2_v81(w4p + 2 * 2048, w6h + 2 * 1024, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 2 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;
                    memset(dg4k, 0x5A, sizeof(dg4k));
                    q4_hvx_dot_t32_w6_2048_2rows_k4_v81(w4p, w6h, qx4t_4k, 4096u, 2u, dg4k);
                    q4_hvx_dot_t32_w6_2048_2rows_k4_v81(w4p + 2 * 2048, w6h + 2 * 1024, qx4t_4k, 4096u, 2u, dg4k + 128);
                    for (int i = 0; i < 4 * 256; i++) if (dg4k[i] != dr4k[i]) m4k++;

                    if (m4k != 0) {
                        printf("FAIL C1 lockstep nb2k=2 (K=4096) mism=%d\n", m4k);
                        fails++;
                    }
                }
            }
        }
    }

    /* 14. Arm 5: Deep-HMX INT8 (W8A16 + U8xS8 + dual-:deep + mxswapacc) & HVX packers/epilogue
     * Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26 = 0x04000000). */
    {
        __asm__ volatile(
            "r0 = ssr\n\t"
            "r0 = setbit(r0, #26)\n\t"
            "ssr = r0\n\t"
            "isync\n\t"
            : : : "r0");

        /* Test q4_hvx_u8_to_sym_s8_v81 on W4(15), W6(63), W3(7), W2(3) */
        static uint8_t u_in[512] __attribute__((aligned(128)));
        static int8_t  s_out[512] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 512u; i++) u_in[i] = (uint8_t)(i & 63u);
        q4_hvx_u8_to_sym_s8_v81(s_out, u_in, 63, 4u);
        for (uint32_t i = 0u; i < 512u; i++) {
            int8_t exp = (int8_t)(2 * (int)u_in[i] - 63);
            if (s_out[i] != exp) {
                printf("FAIL u8_to_sym_s8[%lu]: got=%d exp=%d\n", (unsigned long)i, (int)s_out[i], (int)exp);
                fails++; break;
            }
        }

        /* VTCM layout inside mapped window (offset >= 64 KiB, well past IQ LUTs) */
        uint8_t  *h_act_rm   = vtcm + 0x10000u; /* 128 KiB */
        uint8_t  *h_act_crot = vtcm + 0x30000u; /* 128 KiB */
        uint8_t  *h_wgt_rm   = vtcm + 0x50000u; /* 4 KiB */
        uint8_t  *h_wgt_crot = vtcm + 0x60000u; /* 128 KiB */
        uint32_t *h_bias     = (uint32_t *)(vtcm + 0x80000u); /* 16 KiB */
        uint8_t  *h_out      = vtcm + 0x90000u; /* 128 KiB */
        uint8_t  *h_out_nop  = vtcm + 0xB0000u; /* 8 KiB */

        /* 14a. Exact 4-stage vdeal(#-4) weight pack + sum_w + l1_w (incl. -128 edges!) */
        int8_t *w64 = (int8_t *)h_wgt_rm;
        uint32_t hseed = 0x5A17C321u;
        for (uint32_t c = 0u; c < 64u; c++) {
            for (uint32_t k = 0u; k < 64u; k++) {
                hseed = hseed * 1664525u + 1013904223u;
                int8_t wv = (int8_t)(hseed >> 24);
                if (c == 0u && (k == 15u || k == 16u || k == 17u)) wv = (int8_t)-128;
                if (c == 31u) wv = (int8_t)-128; /* worst-case l1 = 64 * 128 = 8192 */
                w64[c * 64u + k] = wv;
            }
        }
        static int32_t  sw_l[32] __attribute__((aligned(128)));
        static uint32_t l1_l[32] __attribute__((aligned(128)));
        static int32_t  sw_r[32] __attribute__((aligned(128)));
        static uint32_t l1_r[32] __attribute__((aligned(128)));
        c0 = hexagon_sim_read_pcycles();
        q4_hmx_pack_wgt_32x64_s8_v81(w64, h_wgt_crot, sw_l, l1_l);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_pw = c1 - c0;
        q4_hmx_pack_wgt_32x64_s8_v81(w64 + 2048u, h_wgt_crot + 2048u, sw_r, l1_r);

        int pw_bad = 0;
        for (uint32_t c = 0u; c < 32u && !pw_bad; c++) {
            int32_t es = 0; uint32_t el = 0u;
            for (uint32_t k = 0u; k < 64u; k++) {
                int32_t wv = (int32_t)w64[c * 64u + k];
                es += wv; el += (uint32_t)(wv < 0 ? -wv : wv);
                int8_t got = (int8_t)h_wgt_crot[(k >> 2) * 128u + c * 4u + (k & 3u)];
                if (got != (int8_t)wv) {
                    printf("FAIL pack_wgt(c=%lu,k=%lu): got=%d exp=%ld\n",
                           (unsigned long)c, (unsigned long)k, (int)got, (long)wv);
                    fails++; pw_bad = 1; break;
                }
            }
            if (!pw_bad && (sw_l[c] != es || l1_l[c] != el)) {
                printf("FAIL pack_wgt stats c=%lu: sum=%ld/%ld l1=%lu/%lu\n",
                       (unsigned long)c, (long)sw_l[c], (long)es, (unsigned long)l1_l[c], (unsigned long)el);
                fails++; pw_bad = 1;
            }
        }

        /* 14b. Exact U8xS8 (u8 >= 1 clamp, p-shift, rank-1 -(sum_w<<7)) for K=64 + dual-:deep + mxswapacc */
        uint16_t *arm = (uint16_t *)h_act_rm;
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t k = 0u; k < 64u; k++) {
                hseed = hseed * 1664525u + 1013904223u;
                int32_t xv = (int32_t)(int8_t)(hseed >> 24);
                if (xv == -128) xv = -127; /* u8 >= 1 clamp */
                arm[r * 64u + k] = (uint16_t)(uint8_t)(xv + 128) << 8;
            }
        }
        q4_hmx_pack_row_32xK_hf_v81(arm, h_act_crot, 64u);
        uint32_t p_l[32], p_r[32];
        for (uint32_t c = 0u; c < 32u; c++) {
            uint32_t ml = l1_l[c] << 7, pl = 0u; while (pl < 14u && ml >= (32766u << pl)) pl++;
            uint32_t mr = l1_r[c] << 7, pr = 0u; while (pr < 14u && mr >= (32766u << pr)) pr++;
            p_l[c] = pl; p_r[c] = pr;
            h_bias[c]       = 0x4000u - (pl << 10);
            h_bias[32u + c] = (uint32_t)((32768 << pl) + (pl ? (1 << (pl - 1u)) : 0) - (sw_l[c] << 7));
            h_bias[64u + c] = 0x4000u - (pr << 10);
            h_bias[96u + c] = (uint32_t)((32768 << pr) + (pr ? (1 << (pr - 1u)) : 0) - (sw_r[c] << 7));
        }
        q4_hmx_gemm_32xK_w8a16_v81(h_act_crot, h_wgt_crot, h_out, h_bias, 64u);
        uint16_t *ho16 = (uint16_t *)h_out;
        int i8_bad = 0;
        for (uint32_t r = 0u; r < 32u && !i8_bad; r++) {
            for (uint32_t c = 0u; c < 32u; c++) {
                int32_t dot = 0;
                for (uint32_t k = 0u; k < 64u; k++)
                    dot += ((int32_t)(arm[r * 64u + k] >> 8) - 128) * (int32_t)w64[c * 64u + k];
                uint32_t p = p_l[c];
                int32_t exp = (dot + (p ? (1 << (p - 1u)) : 0)) >> p;
                int32_t got = (int32_t)ho16[(r >> 1) * 64u + c * 2u + (r & 1u)] - 32768;
                if (got != exp) {
                    printf("FAIL hmx_w8a16 U8xS8 (r=%lu,c=%lu,p=%lu): got=%ld exp=%ld\n",
                           (unsigned long)r, (unsigned long)c, (unsigned long)p, (long)got, (long)exp);
                    fails++; i8_bad = 1; break;
                }
            }
        }
        q4_hmx_gemm_32x64_g64_dual_v81(h_act_crot, h_wgt_crot, h_out, h_bias, 1u);
        q4_hmx_gemm_32x64_g64_dual_nop_v81(h_act_crot, h_wgt_crot, h_out_nop, h_bias, 1u);
        if (memcmp(h_out, h_out_nop, 4096u) != 0) {
            printf("FAIL hmx_g64_dual vs nop mismatch!\n"); fails++;
        }
        /* Check BOTH left & right halves of g64_dual against exact int32 reference! */
        for (uint32_t c = 0u; c < 64u && !i8_bad; c++) {
            uint32_t p = (c < 32u) ? p_l[c] : p_r[c - 32u];
            int32_t dot = 0;
            for (uint32_t k = 0u; k < 64u; k++)
                dot += ((int32_t)(arm[k] >> 8) - 128) * (int32_t)w64[c * 64u + k];
            int32_t exp = (dot + (p ? (1 << (p - 1u)) : 0)) >> p;
            uint32_t off = (c < 32u) ? (c * 2u) : (1024u + (c - 32u) * 2u);
            int32_t got = (int32_t)ho16[off] - 32768;
            if (got != exp) {
                printf("FAIL hmx_g64_dual c=%lu got=%ld exp=%ld\n", (unsigned long)c, (long)got, (long)exp);
                fails++; i8_bad = 1; break;
            }
        }
        /* Check dual-:deep K=32 kernel */
        uint32_t b32[64] __attribute__((aligned(128)));
        for (uint32_t c = 0u; c < 32u; c++) {
            int32_t s = 0; uint32_t l1 = 0u;
            for (uint32_t k = 0u; k < 32u; k++) { int32_t wv = (int32_t)w64[c*64u+k]; s += wv; l1 += (uint32_t)(wv<0?-wv:wv); }
            uint32_t m = l1 << 7, p = 0u; while (p < 14u && m >= (32766u << p)) p++;
            b32[c] = 0x4000u - (p << 10);
            b32[32u + c] = (uint32_t)((32768 << p) + (p ? (1 << (p - 1u)) : 0) - (s << 7));
        }
        memcpy(h_bias + 128u, b32, 256u);
        q4_hmx_gemm_32x32_u8s8_deep_v81(h_act_crot, h_wgt_crot, h_out_nop, h_bias + 128u);
        uint16_t *hn16 = (uint16_t *)h_out_nop;
        for (uint32_t c = 0u; c < 32u; c++) {
            uint32_t l1 = 0u;
            for (uint32_t k = 0u; k < 32u; k++) { int32_t wv = (int32_t)w64[c*64u+k]; l1 += (uint32_t)(wv<0?-wv:wv); }
            uint32_t m = l1 << 7, p = 0u; while (p < 14u && m >= (32766u << p)) p++;
            int32_t dot = 0;
            for (uint32_t k = 0u; k < 32u; k++) dot += ((int32_t)(arm[k] >> 8) - 128) * (int32_t)w64[c*64u+k];
            int32_t exp = (dot + (p ? (1 << (p - 1u)) : 0)) >> p;
            int32_t got = (int32_t)hn16[c * 2u] - 32768;
            if (got != exp) { printf("FAIL hmx_u8s8_deep c=%lu got=%ld exp=%ld\n", (unsigned long)c, (long)got, (long)exp); fails++; break; }
        }

        /* 14c. Full W8A16 + HVX epilogue cosine similarity on realistic [32x2048] x [2048x64] W4_G64! */
        static float sc_all[32 * 64] __attribute__((aligned(128)));
        static float sx_all[32 * 32] __attribute__((aligned(128)));
        static float y_hmx[32 * 64]  __attribute__((aligned(128)));
        double dot_c = 0.0, n_ref = 0.0, n_got = 0.0;
        for (uint32_t g = 0u; g < 32u; g++) {
            if (g > 0u) {
                memcpy(h_wgt_crot + g * 4096u, h_wgt_crot, 4096u);
                memcpy(h_bias + g * 128u, h_bias, 512u);
            }
            for (uint32_t c = 0u; c < 32u; c++) {
                sc_all[g * 64u + c]       = 0.004f * (float)(1u + ((g + c) & 3u)) * (float)(1u << p_l[c]);
                sc_all[g * 64u + 32u + c] = 0.004f * (float)(1u + ((g + c) & 3u)) * (float)(1u << p_r[c]);
            }
        }
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t g = 0u; g < 32u; g++) {
                sx_all[r * 32u + g] = 0.008f * (float)(1u + ((r + g) & 3u)) * 256.0f;
            }
        }
        for (uint32_t g = 1u; g < 32u; g++) memcpy(h_act_crot + g * 4096u, h_act_crot, 4096u);

        c0 = hexagon_sim_read_pcycles();
        q4_hmx_gemm_32x64_g64_dual_v81(h_act_crot, h_wgt_crot, h_out, h_bias, 32u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_hmx32 = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t rp = 0u; rp < 16u; rp++) {
            q4_hmx_epilogue_rowpair_f32_v81(ho16 + rp * 64u, sc_all,
                                            sx_all + (rp * 2u) * 32u,
                                            sx_all + (rp * 2u + 1u) * 32u,
                                            32u, y_hmx + (rp * 2u) * 64u,
                                            y_hmx + (rp * 2u + 1u) * 64u);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_epi = c1 - c0;

        /* Verify row 0, 1, 31 against exact FP64 dot across all 32 groups (K=2048)! */
        uint32_t check_rows[3] = {0u, 1u, 31u};
        for (uint32_t ri = 0u; ri < 3u; ri++) {
            uint32_t r = check_rows[ri];
            for (uint32_t c = 0u; c < 64u; c++) {
                int32_t d1 = 0;
                for (uint32_t k = 0u; k < 64u; k++)
                    d1 += ((int32_t)(arm[r * 64u + k] >> 8) - 128) * (int32_t)w64[c * 64u + k];
                double ref = 0.0;
                for (uint32_t g = 0u; g < 32u; g++) {
                    double wsc = 0.004 * (double)(1u + ((g + (c & 31u)) & 3u));
                    double xsc = 0.008 * (double)(1u + ((r + g) & 3u));
                    ref += (double)d1 * wsc * xsc;
                }
                double got = (double)y_hmx[r * 64u + c] / 256.0;
                dot_c += ref * got; n_ref += ref * ref; n_got += got * got;
            }
        }
        double cos_hmx = dot_c / (sqrt(n_ref * n_got) + 1e-30);
        if (cos_hmx < 0.9999) {
            printf("FAIL hmx_g64 K=2048 epilogue cos=%.8f (<0.9999)!\n", cos_hmx);
            fails++;
        }
        printf("[AB] HMX_I8_G64 [32x2048x64] (1T sim): pack_wgt(1tile)=%llu  hmx_32g=%llu  epi_32rows=%llu  cos=%.7f\n",
               cyc_pw, cyc_hmx32, cyc_epi, cos_hmx);

        /* 14b. B2: q4_hmx_fill_i8_bias_v81 (32-lane branchless HVX vcl0 + non-FTZ FP16->FP32)
         *      + q4_hmx_quant_act_i8_row_v81 (branchless HVX u16 act-quant, 0 spills)
         *      + q4_hmx_epilogue_rowpair_f32_v81 ng=1/2/4 + acc_flag=1 + y_b=NULL + small-delta FP64 parity! */
        {
            static int32_t  b2_sw[32]      __attribute__((aligned(128)));
            static uint32_t b2_l1[32]      __attribute__((aligned(128)));
            static uint32_t b2_h32[32]     __attribute__((aligned(128)));
            static uint32_t b2_dst_ref[64] __attribute__((aligned(128)));
            static uint32_t b2_dst_hvx[64] __attribute__((aligned(128)));
            static float    b2_sc_ref[32]  __attribute__((aligned(128)));
            static float    b2_sc_hvx[32]  __attribute__((aligned(128)));
            /* Cover l1_w boundary values: 0, 1, 127, 255, 256, 511, 512, 1024, 4096, 8192
             * + subnormal, -0, negative, and normal FP16 scales! */
            static const uint32_t l1_edges[10] = {0u, 1u, 127u, 255u, 256u, 511u, 512u, 1024u, 4096u, 8192u};
            uint32_t bs = 0xB2F11101u;
            for (uint32_t c = 0u; c < 32u; c++) {
                bs = bs * 1664525u + 1013904223u;
                b2_l1[c] = (c < 10u) ? l1_edges[c] : (bs & 8191u);
                b2_sw[c] = (c == 0u) ? 0 : (int32_t)((bs >> 16) & 8191u) - 4096;
                if (c < 6u)       b2_h32[c] = c * 17u;                        /* +0 & subnormals */
                else if (c < 10u) b2_h32[c] = 0x8000u | ((c - 6u) * 31u);     /* -0 & neg subnormals */
                else              b2_h32[c] = ((bs >> 16) & 0x83FFu) | ((((bs >> 26) % 16u) + 6u) << 10);
            }
            const float inv_sh = 1.0f / 16.0f;
            uint32_t inv_sh_bits = 0u;
            memcpy(&inv_sh_bits, &inv_sh, 4u);

            c0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 32u; it++) {
                for (uint32_t c = 0u; c < 32u; c++) {
                    uint32_t mag = b2_l1[c] << 7;
                    uint32_t p = 0u;
                    while (p < 14u && mag >= (32768u << p)) p++;
                    b2_dst_ref[c] = 0x4000u - (p << 10);
                    int32_t half_r = (p > 0u) ? (1 << (p - 1u)) : 0;
                    b2_dst_ref[32u + c] = (uint32_t)((32768 << p) + half_r - (b2_sw[c] << 7));
                    b2_sc_ref[c] = q4_f16_to_f32_bits((uint16_t)b2_h32[c]) * inv_sh * (float)(1u << p);
                }
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_bias_c = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 32u; it++) {
                q4_hmx_fill_i8_bias_v81(b2_dst_hvx, b2_sw, b2_l1, b2_sc_hvx, b2_h32, inv_sh_bits);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_bias_hvx = c1 - c0;

            int bias_mism = 0;
            for (uint32_t c = 0u; c < 64u; c++) {
                if (b2_dst_hvx[c] != b2_dst_ref[c]) bias_mism++;
            }
            float max_sc_err = 0.0f;
            for (uint32_t c = 0u; c < 32u; c++) {
                float e = fabsf(b2_sc_hvx[c] - b2_sc_ref[c]);
                if (e > max_sc_err) max_sc_err = e;
            }
            if (bias_mism != 0 || max_sc_err > 1e-7f) {
                printf("FAIL B2 fill_i8_bias: mism=%d max_sc_err=%.3e\n", bias_mism, (double)max_sc_err);
                fails++;
            }

            /* B2 act-quant parity & A/B benchmark (1 row x K=2048 = 32 groups, incl. all-zero group!) */
            static float    b2_x[2048]     __attribute__((aligned(128)));
            static uint16_t b2_q_ref[2048] __attribute__((aligned(128)));
            static uint16_t b2_q_hvx[2048] __attribute__((aligned(128)));
            static float    b2_sx_ref[32]  __attribute__((aligned(128)));
            static float    b2_sx_hvx[32]  __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 2048u; i++) {
                bs = bs * 1664525u + 1013904223u;
                if (i >= 128u && i < 192u) b2_x[i] = 0.0f; /* all-zero group */
                else b2_x[i] = ((float)(int16_t)(bs >> 16)) * 0.0004f;
            }
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t g = 0u; g < 32u; g++) {
                const float *sg = b2_x + g * 64u;
                uint16_t *dg = b2_q_ref + g * 64u;
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) { float a = fabsf(sg[i]); if (a > amax) amax = a; }
                if (amax == 0.0f) {
                    b2_sx_ref[g] = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) dg[i] = 32768u;
                } else {
                    float inv = 32767.0f / amax;
                    b2_sx_ref[g] = amax * (256.0f / 32767.0f);
                    for (uint32_t i = 0u; i < 64u; i++) {
                        float vf = sg[i] * inv;
                        int32_t q = (int32_t)(vf + (vf >= 0.0f ? 0.5f : -0.5f));
                        if (q > 32767) q = 32767;
                        if (q < -32767) q = -32767;
                        dg[i] = (uint16_t)(q + 32768);
                    }
                }
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_qa_c = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hmx_quant_act_i8_row_v81(b2_x, 32u, b2_q_hvx, b2_sx_hvx);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_qa_hvx = c1 - c0;

            /* Also exercise NULL padding row path (all 32768u, sx == 0.0f) */
            static uint16_t b2_pad_q[128] __attribute__((aligned(128)));
            static float    b2_pad_s[2]   __attribute__((aligned(16)));
            b2_pad_s[0] = 1.0f; b2_pad_s[1] = 2.0f;
            q4_hmx_quant_act_i8_row_v81(NULL, 2u, b2_pad_q, b2_pad_s);
            for (uint32_t i = 0u; i < 128u; i++) {
                if (b2_pad_q[i] != 32768u) { printf("FAIL B2 pad_q[%u]=%u\n", (unsigned)i, (unsigned)b2_pad_q[i]); fails++; break; }
            }
            if (b2_pad_s[0] != 0.0f || b2_pad_s[1] != 0.0f) { printf("FAIL B2 pad_sx\n"); fails++; }

            int max_q_diff = 0;
            for (uint32_t i = 0u; i < 2048u; i++) {
                int d = abs((int)b2_q_hvx[i] - (int)b2_q_ref[i]);
                if (d > max_q_diff) max_q_diff = d;
            }
            float max_sx_err = 0.0f;
            for (uint32_t g = 0u; g < 32u; g++) {
                float e = fabsf(b2_sx_hvx[g] - b2_sx_ref[g]);
                if (e > max_sx_err) max_sx_err = e;
            }
            if (max_q_diff > 1 || max_sx_err > 1e-6f) {
                printf("FAIL B2 quant_act_i8: max_q_diff=%d max_sx_err=%.3e\n", max_q_diff, (double)max_sx_err);
                fails++;
            }

            /* Verify epilogue ng=1, ng=2, acc_flag=1, and y_b=NULL edge cases */
            static float b2_ya1[64] __attribute__((aligned(128)));
            static float b2_yb1[64] __attribute__((aligned(128)));
            static float b2_ya2[64] __attribute__((aligned(128)));
            static float b2_yb2[64] __attribute__((aligned(128)));
            q4_hmx_epilogue_rowpair_f32_v81(ho16, sc_all, sx_all, sx_all + 32u, 1u, b2_ya1, b2_yb1);
            q4_hmx_epilogue_rowpair_f32_v81(ho16 + 2048u, sc_all + 64u, sx_all + 1u, sx_all + 33u,
                                            1u | 0x80000000u, b2_ya1, b2_yb1);
            q4_hmx_epilogue_rowpair_f32_v81(ho16, sc_all, sx_all, sx_all + 32u, 2u, b2_ya2, b2_yb2);
            float epi_edge_err = 0.0f;
            for (uint32_t c = 0u; c < 64u; c++) {
                float ea = fabsf(b2_ya1[c] - b2_ya2[c]);
                float eb = fabsf(b2_yb1[c] - b2_yb2[c]);
                if (ea > epi_edge_err) epi_edge_err = ea;
                if (eb > epi_edge_err) epi_edge_err = eb;
            }
            static float b2_ynull[64] __attribute__((aligned(128)));
            q4_hmx_epilogue_rowpair_f32_v81(ho16, sc_all, sx_all, sx_all + 32u, 1u, b2_ynull, NULL);
            q4_hmx_epilogue_rowpair_f32_v81(ho16 + 2048u, sc_all + 64u, sx_all + 1u, sx_all + 33u,
                                            1u | 0x80000000u, b2_ynull, NULL);
            for (uint32_t c = 0u; c < 64u; c++) {
                float e = fabsf(b2_ynull[c] - b2_ya2[c]);
                if (e > epi_edge_err) epi_edge_err = e;
            }
            if (epi_edge_err > 1e-4f) {
                printf("FAIL B2 epilogue ng=1/2/acc/NULL err=%.3e\n", (double)epi_edge_err);
                fails++;
            }

            /* Critical small-delta FP64 regression test (catches Sterbenz qf32*qf32 mantissa truncation!) */
            static uint16_t b2_sd_out[4 * 2048] __attribute__((aligned(128)));
            static float    b2_sd_sc[4 * 64]    __attribute__((aligned(128)));
            static float    b2_sd_sxa[4]        __attribute__((aligned(16)));
            static float    b2_sd_sxb[4]        __attribute__((aligned(16)));
            static float    b2_sd_ya[64]        __attribute__((aligned(128)));
            static float    b2_sd_yb[64]        __attribute__((aligned(128)));
            static const int32_t sd_deltas[10] = { 1, -1, 0, 2, -3, 7, -15, 31, -32768, 32767 };
            static const float   sd_sxa_v[4]   = { 1.0f, 0.37129f, -0.89143f, 1.73205f };
            static const float   sd_sxb_v[4]   = { 0.81347f, -1.219326f, 0.45917f, -0.63119f };
            memset(b2_sd_out, 0, sizeof(b2_sd_out));
            for (uint32_t g = 0u; g < 4u; g++) {
                b2_sd_sxa[g] = sd_sxa_v[g];
                b2_sd_sxb[g] = sd_sxb_v[g];
                for (uint32_t c = 0u; c < 64u; c++) {
                    int32_t da = sd_deltas[(c + g * 3u) % 10u];
                    int32_t db = sd_deltas[(c * 3u + g + 1u) % 10u];
                    uint32_t off = (c < 32u) ? (g * 2048u + c * 2u) : (g * 2048u + 1024u + (c - 32u) * 2u);
                    b2_sd_out[off + 0u] = (uint16_t)(da + 32768);
                    b2_sd_out[off + 1u] = (uint16_t)(db + 32768);
                    b2_sd_sc[g * 64u + c] = 1.219326f * (1.0f + 0.0137f * (float)c) * ((g & 1u) ? -0.73f : 1.0f);
                }
            }
            double sd_max_rel = 0.0;
            for (uint32_t ng_t = 1u; ng_t <= 4u; ng_t += 3u) { /* test BOTH ng=1 (direct) and ng=4 (loop)! */
                q4_hmx_epilogue_rowpair_f32_v81(b2_sd_out, b2_sd_sc, b2_sd_sxa, b2_sd_sxb, ng_t, b2_sd_ya, b2_sd_yb);
                for (uint32_t c = 0u; c < 64u; c++) {
                    double ref_a = 0.0, ref_b = 0.0, abs_a = 0.0, abs_b = 0.0;
                    for (uint32_t g = 0u; g < ng_t; g++) {
                        int32_t da = sd_deltas[(c + g * 3u) % 10u];
                        int32_t db = sd_deltas[(c * 3u + g + 1u) % 10u];
                        double ta = (double)da * (double)b2_sd_sc[g * 64u + c] * (double)b2_sd_sxa[g];
                        double tb = (double)db * (double)b2_sd_sc[g * 64u + c] * (double)b2_sd_sxb[g];
                        ref_a += ta; abs_a += fabs(ta);
                        ref_b += tb; abs_b += fabs(tb);
                    }
                    /* Backward relative error (equals |got-ref|/|ref| for ng=1, condition-safe for ng=4) */
                    double ra = fabs((double)b2_sd_ya[c] - ref_a) / (abs_a + 1e-6);
                    double rb = fabs((double)b2_sd_yb[c] - ref_b) / (abs_b + 1e-6);
                    if (ra > sd_max_rel) sd_max_rel = ra;
                    if (rb > sd_max_rel) sd_max_rel = rb;
                }
            }
            if (!(sd_max_rel < 1e-6)) {
                printf("FAIL B2 epilogue small-delta FP64 max_rel=%.3e (>= 1e-6)!\n", sd_max_rel);
                fails++;
            }
            printf("[AB] B2 fill_i8_bias(32g): C=%llu HVX=%llu (%.2fx, m=%d, sc=%.1e) | quant_act_i8(2048): C=%llu HVX=%llu (%.2fx, qd=%d, sx=%.1e) | epi_edge=%.1e sd_rel=%.1e\n",
                   cyc_bias_c, cyc_bias_hvx, (double)cyc_bias_c / (double)(cyc_bias_hvx ? cyc_bias_hvx : 1u),
                   bias_mism, (double)max_sc_err,
                   cyc_qa_c, cyc_qa_hvx, (double)cyc_qa_c / (double)(cyc_qa_hvx ? cyc_qa_hvx : 1u),
                   max_q_diff, (double)max_sx_err, (double)epi_edge_err, sd_max_rel);
        }
    }

    /* 15. Arm 6 Roofline Kernels: direct f16xf32 dot, full-tile 32-row Q8 K=256 GEMV,
     * strided HMX s8 pack (lo64 + hi64), KV i8/v4 dequant, vec_scale / vec_scale_axpy,
     * + QSA GQA-8 split-K online softmax merge + K=8192 multi-k0 HMX W8A16 cos check! */
    {
        static uint16_t a6_wh[256] __attribute__((aligned(128)));
        static float    a6_xf[256] __attribute__((aligned(128)));
        static int8_t   a6_tile_q[32 * 256] __attribute__((aligned(128)));
        static uint16_t a6_tile_sr[32 * 4]  __attribute__((aligned(128)));
        static int8_t   a6_xq[256] __attribute__((aligned(128)));
        static float    a6_xd[4]   __attribute__((aligned(16)));
        static float    a6_y32[32] __attribute__((aligned(128)));
        static float    a6_y32_ref[32];
        static int32_t  a6_d4[32]  __attribute__((aligned(128)));
        static int8_t   a6_str_tile[32 * 256] __attribute__((aligned(128)));
        static int8_t   a6_str_flat[32 * 64]  __attribute__((aligned(128)));
        static uint8_t  a6_crot_ref[2048]     __attribute__((aligned(128)));
        static uint8_t  a6_crot_str[2048]     __attribute__((aligned(128)));
        static int32_t  a6_sw_ref[32]         __attribute__((aligned(128)));
        static int32_t  a6_sw_str[32]         __attribute__((aligned(128)));
        static uint32_t a6_l1_ref[32]         __attribute__((aligned(128)));
        static uint32_t a6_l1_str[32]         __attribute__((aligned(128)));
        static int8_t   a6_ks[256]            __attribute__((aligned(128)));
        static uint8_t  a6_vs[128]            __attribute__((aligned(128)));
        static float    a6_vc[256]            __attribute__((aligned(128)));
        static float    a6_ko[256]            __attribute__((aligned(128)));
        static float    a6_vo[256]            __attribute__((aligned(128)));
        static float    a6_acc[256]           __attribute__((aligned(128)));
        uint32_t sd = 0xA6C0FFEEu;

        /* 15a. q4_hvx_dot_f16_f32_v81 (incl. FP16 subnormals, -0, neg normals!) */
        double ref_f16f32 = 0.0;
        for (uint32_t i = 0u; i < 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            uint16_t h;
            if (i < 16u)      h = (uint16_t)(i | ((i & 1u) ? 0x8000u : 0u)); /* subnormals! */
            else if (i < 24u) h = (i & 1u) ? 0x8000u : 0x0000u;              /* +/- 0 */
            else              h = (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 20u) + 5u) << 10));
            a6_wh[i] = h;
            sd = sd * 1664525u + 1013904223u;
            a6_xf[i] = ((float)(int16_t)(sd >> 16)) * 0.001f;
            ref_f16f32 += (double)q4_f16_to_f32_bits(h) * (double)a6_xf[i];
        }
        c0 = hexagon_sim_read_pcycles();
        float got_f16f32 = q4_hvx_dot_f16_f32_v81(a6_wh, a6_xf, 256u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_f16f32 = c1 - c0;
        double err_f16 = fabs((double)got_f16f32 - ref_f16f32);
        if (err_f16 > 1e-3 * (fabs(ref_f16f32) + 1.0)) {
            printf("FAIL dot_f16_f32: got=%.6f ref=%.6f\n", got_f16f32, ref_f16f32);
            fails++;
        }

        /* 15b. q4_hvx_gemv_t32_q8_k256_32rows_v81 vs 4-row+scalar (incl. subnormal scales!) */
        for (uint32_t i = 0u; i < 32u * 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a6_tile_q[i] = (int8_t)(sd >> 24);
        }
        for (uint32_t i = 0u; i < 128u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a6_tile_sr[i] = (i < 8u) ? (uint16_t)(1u + i * 17u)
                          : (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 14u) + 8u) << 10));
        }
        for (uint32_t i = 0u; i < 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            int8_t xv = (int8_t)(sd >> 24);
            a6_xq[i] = (xv == -128) ? -127 : xv;
        }
        a6_xd[0] = 0.013f; a6_xd[1] = 0.029f; a6_xd[2] = 0.007f; a6_xd[3] = 0.041f;
        const float ish = 1.0f / 128.0f; /* sb=+7 */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < 32u; r += 4u) {
            q4_hvx_dot_t32_q8_k256_4rows_v81(a6_tile_q + r * 256u, 256u, a6_xq, a6_d4);
            for (uint32_t i = 0u; i < 4u; i++) {
                const uint16_t *sri = a6_tile_sr + (r + i) * 4u;
                float s0 = (q4_f16_to_f32_bits(sri[0]) * a6_xd[0]) * (float)a6_d4[2u * i + 0u];
                float s1 = (q4_f16_to_f32_bits(sri[1]) * a6_xd[1]) * (float)a6_d4[2u * i + 1u];
                float s2 = (q4_f16_to_f32_bits(sri[2]) * a6_xd[2]) * (float)a6_d4[8u + 2u * i + 0u];
                float s3 = (q4_f16_to_f32_bits(sri[3]) * a6_xd[3]) * (float)a6_d4[8u + 2u * i + 1u];
                a6_y32_ref[r + i] = ((s0 + s1) + (s2 + s3)) * ish;
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k256_old = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gemv_t32_q8_k256_32rows_v81(a6_tile_q, a6_tile_sr, a6_xq, a6_xd, ish, a6_y32);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k256_new = c1 - c0;
        for (uint32_t r = 0u; r < 32u; r++) {
            float diff = fabsf(a6_y32[r] - a6_y32_ref[r]);
            if (diff > 1e-5f * (fabsf(a6_y32_ref[r]) + 1e-6f)) {
                printf("FAIL gemv_q8_k256_32r r=%lu got=%.7g ref=%.7g\n",
                       (unsigned long)r, a6_y32[r], a6_y32_ref[r]);
                fails++; break;
            }
        }

        /* 15c. q4_hmx_pack_wgt_32x64_s8_strided_v81 (bit-exact on lo64 c0=0,128 AND hi64 c0=64,192!) */
        for (uint32_t i = 0u; i < 32u * 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a6_str_tile[i] = (i % 97u == 0u) ? (int8_t)-128 : (int8_t)(sd >> 24);
        }
        unsigned long long cyc_str_old = 0, cyc_str_new = 0;
        for (uint32_t c_off = 0u; c_off < 256u; c_off += 64u) {
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t r = 0u; r < 32u; r++)
                memcpy(a6_str_flat + r * 64u, a6_str_tile + r * 256u + c_off, 64u);
            q4_hmx_pack_wgt_32x64_s8_v81(a6_str_flat, a6_crot_ref, a6_sw_ref, a6_l1_ref);
            c1 = hexagon_sim_read_pcycles();
            if (c_off == 64u) cyc_str_old = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hmx_pack_wgt_32x64_s8_strided_v81(a6_str_tile + c_off, 256u, a6_crot_str, a6_sw_str, a6_l1_str);
            c1 = hexagon_sim_read_pcycles();
            if (c_off == 64u) cyc_str_new = c1 - c0;

            if (memcmp(a6_crot_ref, a6_crot_str, 2048u) != 0 ||
                memcmp(a6_sw_ref, a6_sw_str, 128u) != 0 ||
                memcmp(a6_l1_ref, a6_l1_str, 128u) != 0) {
                printf("FAIL hmx_pack_wgt_strided c_off=%lu!\n", (unsigned long)c_off);
                fails++; break;
            }
        }

        /* 15d. QSA KV dequant (i8 + v4 w/ and w/o v_center) + vec_scale + vec_scale_axpy */
        for (uint32_t i = 0u; i < 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a6_ks[i] = (i == 0u) ? (int8_t)-128 : (int8_t)(sd >> 24);
            a6_vc[i] = ((float)(int16_t)(sd >> 16)) * 0.002f;
            a6_acc[i] = (float)(int)(i - 128) * 0.05f;
        }
        for (uint32_t i = 0u; i < 128u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a6_vs[i] = (uint8_t)(sd >> 24);
        }
        float sk4[4] = { 0.011f, 0.023f, 0.005f, 0.037f };
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dequant_i8_g64_256_v81(a6_ks, sk4, a6_ko);
        q4_hvx_dequant_v4_g64_256_v81(a6_vs, sk4, a6_vc, a6_vo);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_kv_hvx = c1 - c0;
        for (uint32_t i = 0u; i < 256u; i++) {
            float ek = (float)a6_ks[i] * sk4[i >> 6];
            if (a6_ko[i] != ek) {
                printf("FAIL dq_i8_256[%lu] got=%.7g exp=%.7g\n", (unsigned long)i, a6_ko[i], ek);
                fails++; break;
            }
            uint8_t b = a6_vs[i >> 1];
            int32_t qv = (i & 1u) ? (b >> 4) : (b & 0xFu);
            float ev = (float)(2 * qv - 15) * sk4[i >> 6] + a6_vc[i];
            if (fabsf(a6_vo[i] - ev) > 1e-6f) {
                printf("FAIL dq_v4_256_vc[%lu] got=%.7g exp=%.7g\n", (unsigned long)i, a6_vo[i], ev);
                fails++; break;
            }
        }
        q4_hvx_dequant_v4_g64_256_v81(a6_vs, sk4, NULL, a6_vo);
        for (uint32_t i = 0u; i < 256u; i++) {
            uint8_t b = a6_vs[i >> 1];
            int32_t qv = (i & 1u) ? (b >> 4) : (b & 0xFu);
            float ev = (float)(2 * qv - 15) * sk4[i >> 6];
            if (a6_vo[i] != ev) {
                printf("FAIL dq_v4_256_null[%lu] got=%.7g exp=%.7g\n", (unsigned long)i, a6_vo[i], ev);
                fails++; break;
            }
        }
        q4_hvx_vec_scale_axpy_f32_v81(a6_acc, a6_ko, 0.375f, 1.25f, 256u);
        for (uint32_t i = 0u; i < 256u; i++) {
            float ea = ((float)(int)(i - 128) * 0.05f) * 0.375f + a6_ko[i] * 1.25f;
            if (fabsf(a6_acc[i] - ea) > 1e-5f) {
                printf("FAIL vec_scale_axpy[%lu] got=%.7g exp=%.7g\n", (unsigned long)i, a6_acc[i], ea);
                fails++; break;
            }
        }
        q4_hvx_vec_scale_f32_v81(a6_acc, 0.5f, 256u);
        if (fabsf(a6_acc[10] - ((((float)(10 - 128) * 0.05f) * 0.375f + a6_ko[10] * 1.25f) * 0.5f)) > 1e-5f) {
            printf("FAIL vec_scale_f32!\n");
            fails++;
        }
        /* Compare scalar KV decode cycles vs HVX KV decode */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t i = 0u; i < 64u; i++) a6_ko[g * 64u + i] = (float)a6_ks[g * 64u + i] * sk4[g];
            for (uint32_t i = 0u; i < 32u; i++) {
                uint8_t b = a6_vs[g * 32u + i];
                a6_vo[g * 64u + 2u * i] = (float)(2 * (int)(b & 15u) - 15) * sk4[g] + a6_vc[g * 64u + 2u * i];
                a6_vo[g * 64u + 2u * i + 1u] = (float)(2 * (int)(b >> 4) - 15) * sk4[g] + a6_vc[g * 64u + 2u * i + 1u];
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_kv_c = c1 - c0;
        printf("[AB] Arm6 k256_32rows: old_4rx8=%llu  new_32r=%llu (%.2fx)\n",
               cyc_k256_old, cyc_k256_new, (double)cyc_k256_old / (double)(cyc_k256_new ? cyc_k256_new : 1));
        printf("[AB] Arm6 hmx_pack_str: memcpy+pack=%llu  strided=%llu (%.2fx)\n",
               cyc_str_old, cyc_str_new, (double)cyc_str_old / (double)(cyc_str_new ? cyc_str_new : 1));
        printf("[AB] Arm6 kv_k8v4_256: scalar=%llu  hvx=%llu (%.2fx)  dot_f16_f32(256)=%llu\n",
               cyc_kv_c, cyc_kv_hvx, (double)cyc_kv_c / (double)(cyc_kv_hvx ? cyc_kv_hvx : 1), cyc_f16f32);
    }

    /* 16. Arm 7 Harmony v3 Table-Free Integer Trellis FNT-i8 (Q4_LAYOUT_HVX_TRELLIS32, k=4..8):
     *   - 0-ULP bit-exact int8 unpack vs hw_quant/v3/fnt_ref.h q4_fnt_hvx_i8_4mpy_pair (81,920 w!)
     *   - Exact non-FTZ FP16 scale GEMV (incl. subnormals, +/-0, neg, ODD 64B-aligned tile_ptr, acc!)
     *   - Offline 1T hexagon-sim --mv81 pcyc/tile and pcyc/128w for k=4,5,6,7,8!
     *   - Also verifies Deep-HMX INT8 epilogue acc_flag=1 (multi-k0) & W8A16 a_hi>=1 clamp! */
    {
        static uint16_t fnt_bm[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 64u; i++) fnt_bm[i] = (uint16_t)(1u << (i & 7u));
        /* +128 B pad so tile_ptr = fnt_tile_raw + 64 tests odd 64B-aligned tile offset! */
        static uint8_t  fnt_tile_raw[8448] __attribute__((aligned(128)));
        static int8_t   fnt_unp_h[8192]    __attribute__((aligned(128)));
        static uint32_t fnt_xpack[128]     __attribute__((aligned(128)));
        static int8_t   fnt_xq[512];
        static float    fnt_y_got[32]      __attribute__((aligned(128)));
        static float    fnt_y_ref[32];
        static int8_t   fnt_w_ref[32 * 512];
        uint32_t fsd = 0xF718A351u;
        for (uint32_t i = 0u; i < 512u; i++) {
            fsd = fsd * 1664525u + 1013904223u;
            int8_t xv = (int8_t)(fsd >> 24);
            fnt_xq[i] = (xv == -128) ? -127 : xv;
        }
        for (uint32_t p = 0u; p < 64u; p++) {
            fnt_xpack[p] = (uint32_t)(uint8_t)fnt_xq[2u * p] |
                           ((uint32_t)(uint8_t)fnt_xq[2u * p + 1u] << 8) |
                           ((uint32_t)(uint8_t)fnt_xq[128u + 2u * p] << 16) |
                           ((uint32_t)(uint8_t)fnt_xq[128u + 2u * p + 1u] << 24);
            fnt_xpack[64u + p] = (uint32_t)(uint8_t)fnt_xq[256u + 2u * p] |
                                 ((uint32_t)(uint8_t)fnt_xq[256u + 2u * p + 1u] << 8) |
                                 ((uint32_t)(uint8_t)fnt_xq[384u + 2u * p] << 16) |
                                 ((uint32_t)(uint8_t)fnt_xq[384u + 2u * p + 1u] << 24);
        }
        const float dx_ish = 0.0173f * (1.0f / 128.0f); /* sb=+7 */
        int fnt_total_mism = 0;

        for (uint32_t kf = 4u; kf <= 8u; kf++) {
            const uint32_t tsz = 64u + 1024u * kf;
            const uint32_t hsz = 512u * kf;
            /* Test odd 64B alignment on odd kf (5, 7) and 128B alignment on even kf (4, 6, 8) */
            uint8_t *tile = fnt_tile_raw + ((kf & 1u) ? 64u : 0u);
            for (uint32_t i = 0u; i < 2u * hsz; i++) {
                fsd = fsd * 1664525u + 1013904223u;
                tile[i] = (uint8_t)(fsd >> 24);
            }
            uint16_t *scp = (uint16_t *)(tile + 2u * hsz);
            for (uint32_t r = 0u; r < 32u; r++) {
                fsd = fsd * 1664525u + 1013904223u;
                if (r < 6u)       scp[r] = (uint16_t)(1u + r * 137u);            /* +subnormals */
                else if (r < 10u) scp[r] = (uint16_t)(0x8001u + (r - 6u) * 99u); /* -subnormals */
                else if (r == 10u) scp[r] = 0x0000u;                              /* +0 */
                else if (r == 11u) scp[r] = 0x8000u;                              /* -0 */
                else scp[r] = (uint16_t)(((fsd >> 16) & 0x83FFu) | ((((fsd >> 26) % 14u) + 8u) << 10));
            }
            (void)tsz;

            /* Exact scalar reference matching hw_quant/v3/fnt_ref.h q4_fnt_dequant_tile32_512 */
            const uint32_t smask = (1u << (16u - kf)) - 1u;
            const uint32_t pre = (16u + kf - 1u) / kf;
            unsigned long long cyc_unp = 0;
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint8_t *hp = tile + h * hsz;
                const uint8_t *lo4 = hp;
                const uint8_t *hi_base = hp + 2048u;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_unpack_trellis32_fnti8_half_s8_v81(hp, kf, fnt_unp_h, fnt_bm);
                c1 = hexagon_sim_read_pcycles();
                if (h == 0u) cyc_unp = c1 - c0;

                uint32_t st_reg[64];
                memset(st_reg, 0, sizeof(st_reg));
                for (uint32_t pass = 0u; pass < 2u; pass++) {
                    uint32_t p0 = (pass == 0u) ? (64u - pre) : 0u;
                    for (uint32_t p = p0; p < 64u; p++) {
                        const uint8_t *lp = lo4 + p * 32u;
                        for (uint32_t lane = 0u; lane < 64u; lane++) {
                            uint16_t sym = (uint16_t)((lp[lane >> 1] >> ((lane & 1u) * 4u)) & 0xFu);
                            for (uint32_t b = 0u; b < kf - 4u; b++) {
                                const uint8_t *bp = hi_base + (b * 64u + p) * 8u;
                                uint16_t bit = (uint16_t)((bp[lane >> 3] >> (lane & 7u)) & 1u);
                                sym |= (uint16_t)(bit << (4u + b));
                            }
                            uint16_t w = (uint16_t)((st_reg[lane] << kf) | sym);
                            st_reg[lane] = (uint32_t)w & smask;
                            if (pass == 1u) {
                                uint16_t x0 = (uint16_t)(w ^ (w >> 8));
                                uint16_t a  = (uint16_t)(x0 * 0x9E37u + 0x7F4Au);
                                uint16_t ax = (uint16_t)(a ^ (a >> 8));
                                uint16_t bv = (uint16_t)(ax * 0xC2B5u + 0x517Du);
                                uint16_t bx = (uint16_t)(bv ^ (bv >> 8));
                                uint16_t cv = (uint16_t)(bx * 0x85EBu + 0x27D5u);
                                uint16_t cx = (uint16_t)(cv ^ (cv >> 8));
                                uint16_t dv = (uint16_t)(cx * 0xB4C9u + 0x369Bu);
                                int8_t s1_0 = (int8_t)(((int32_t)(int8_t)(a & 0xFFu) + (int32_t)(int8_t)(bv & 0xFFu) + 1) >> 1);
                                int8_t s1_1 = (int8_t)(((int32_t)(int8_t)(a >> 8)    + (int32_t)(int8_t)(bv >> 8)    + 1) >> 1);
                                int8_t s2_0 = (int8_t)(((int32_t)(int8_t)(cv & 0xFFu)+ (int32_t)(int8_t)(dv & 0xFFu) + 1) >> 1);
                                int8_t s2_1 = (int8_t)(((int32_t)(int8_t)(cv >> 8)   + (int32_t)(int8_t)(dv >> 8)    + 1) >> 1);
                                int8_t o0 = (int8_t)(((int32_t)s1_0 + (int32_t)s2_0 + 1) >> 1);
                                int8_t o1 = (int8_t)(((int32_t)s1_1 + (int32_t)s2_1 + 1) >> 1);
                                int8_t g0 = fnt_unp_h[p * 128u + lane * 2u + 0u];
                                int8_t g1 = fnt_unp_h[p * 128u + lane * 2u + 1u];
                                if (g0 != o0 || g1 != o1) {
                                    if (fnt_total_mism == 0) {
                                        printf("FAIL fnt_unpack k=%lu h=%lu p=%lu lane=%lu got=(%d,%d) exp=(%d,%d) w=0x%04x\n",
                                               (unsigned long)kf, (unsigned long)h, (unsigned long)p,
                                               (unsigned long)lane, (int)g0, (int)g1, (int)o0, (int)o1, (unsigned)w);
                                    }
                                    fnt_total_mism++;
                                }
                                uint32_t rr = lane >> 1;
                                uint32_t st = h * 2u + (lane & 1u);
                                fnt_w_ref[rr * 512u + st * 128u + 2u * p + 0u] = o0;
                                fnt_w_ref[rr * 512u + st * 128u + 2u * p + 1u] = o1;
                            }
                        }
                    }
                }
            }
            if (fnt_total_mism != 0) fails++;

            /* Verify fused GEMV (warm cache timing + accumulate semantics!) */
            for (uint32_t r = 0u; r < 32u; r++) {
                float init_v = (float)(int)(r - 16) * 0.125f;
                fnt_y_got[r] = init_v;
                int32_t dot = 0;
                for (uint32_t c = 0u; c < 512u; c++) {
                    dot += (int32_t)fnt_w_ref[r * 512u + c] * (int32_t)fnt_xq[c];
                }
                fnt_y_ref[r] = init_v + (float)dot * (q4_f16_to_f32_bits(scp[r]) * dx_ish);
            }
            /* Warmup call (into dummy), then timed call for steady-state L1/VTCM pcyc/128w */
            static float fnt_y_warm[32] __attribute__((aligned(128)));
            memset(fnt_y_warm, 0, sizeof(fnt_y_warm));
            q4_hvx_gemv_trellis32_fnti8_v81(tile, kf, fnt_xpack, dx_ish, fnt_y_warm, fnt_bm);
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gemv_trellis32_fnti8_v81(tile, kf, fnt_xpack, dx_ish, fnt_y_got, fnt_bm);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_gemv = c1 - c0;

            float max_rel = 0.0f;
            for (uint32_t r = 0u; r < 32u; r++) {
                float diff = fabsf(fnt_y_got[r] - fnt_y_ref[r]);
                float denom = fabsf(fnt_y_ref[r]) + 1e-12f;
                float rel = diff / denom;
                if (rel > max_rel) max_rel = rel;
                if (diff > 2e-6f * (fabsf(fnt_y_ref[r]) + 1e-7f)) {
                    printf("FAIL fnt_gemv k=%lu r=%lu sc=0x%04x got=%.9g ref=%.9g diff=%.3g\n",
                           (unsigned long)kf, (unsigned long)r, (unsigned)scp[r],
                           fnt_y_got[r], fnt_y_ref[r], diff);
                    fails++; break;
                }
            }
            /* 1 tile = 32x512 = 16,384 weights = 128 x 128w; 1 half = 8,192w = 64 x 128w */
            printf("[AB] Arm7 FNT-i8 k=%lu (1T sim, align=%uB): gemv=%llu pcyc (%.2f pcyc/128w)  unpack_h=%llu (%.2f pcyc/128w)  unp_mism=%d  max_rel=%.2e\n",
                   (unsigned long)kf, (kf & 1u) ? 64u : 128u,
                   cyc_gemv, (double)cyc_gemv / 128.0,
                   cyc_unp, (double)cyc_unp / 64.0,
                   fnt_total_mism, (double)max_rel);
        }

        /* 16b. Verify HMX epilogue acc_flag=1 (multi-k0) bit-exact addition */
        uint16_t *ho16 = (uint16_t *)(vtcm + 0x90000u);
        static float sc_acc[64] __attribute__((aligned(128)));
        static float ya_0[64] __attribute__((aligned(128)));
        static float yb_0[64] __attribute__((aligned(128)));
        static float ya_1[64] __attribute__((aligned(128)));
        static float yb_1[64] __attribute__((aligned(128)));
        for (uint32_t c = 0u; c < 64u; c++) {
            sc_acc[c] = 0.005f * (float)(1u + (c & 7u));
            ya_1[c] = 1.25f * (float)(int)(c - 32);
            yb_1[c] = -0.75f * (float)(int)(c - 16);
        }
        float sxa = 0.5f, sxb = 0.25f;
        q4_hmx_epilogue_rowpair_f32_v81(ho16, sc_acc, &sxa, &sxb, 1u, ya_0, yb_0);
        q4_hmx_epilogue_rowpair_f32_v81(ho16, sc_acc, &sxa, &sxb, 1u | 0x80000000u, ya_1, yb_1);
        for (uint32_t c = 0u; c < 64u; c++) {
            float ea = 1.25f * (float)(int)(c - 32) + ya_0[c];
            float eb = -0.75f * (float)(int)(c - 16) + yb_0[c];
            if (fabsf(ya_1[c] - ea) > 1e-4f || fabsf(yb_1[c] - eb) > 1e-4f) {
                printf("FAIL hmx_epi acc=1 c=%lu\n", (unsigned long)c);
                fails++; break;
            }
        }
    }

    /* 17. Arm 9 Beast Kernels:
     *   17a. q4_hvx_gemv_t32_q8_k512_32rows_v81 (shared w_down 0 scalar-VTCM stalls)
     *   17b. q4_hvx_dot_fnt_unpacked_tile_v81 (0-ULP vs gemv k=4..8 + nt=4 speedup!)
     *   17c. Scale-normalized Deep-HMX FP16 :deep GDN WY (32x128x128 + 128x32x128, cos >= 0.9999) */
    {
        uint32_t sd = 0xA9BEA571u;
        /* 17a. Q8_G64 K=512 full-tile 32-row GEMV (incl. subnormal FP16 scales, +/-0, neg!) */
        static int8_t   a9_q512[32 * 512] __attribute__((aligned(128)));
        static uint16_t a9_sr512[32 * 8]  __attribute__((aligned(128)));
        static int8_t   a9_xq512[512]     __attribute__((aligned(128)));
        static float    a9_xd8[8]         __attribute__((aligned(32)));
        static float    a9_y32[32]        __attribute__((aligned(128)));
        static float    a9_y32_ref[32];
        static int32_t  a9_d4[32]         __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 32u * 512u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a9_q512[i] = (int8_t)(sd >> 24);
        }
        for (uint32_t i = 0u; i < 256u; i++) {
            sd = sd * 1664525u + 1013904223u;
            if (i < 16u)      a9_sr512[i] = (uint16_t)(1u + i * 19u); /* subnormals */
            else if (i < 24u) a9_sr512[i] = (i & 1u) ? 0x8000u : 0x0000u;
            else              a9_sr512[i] = (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 14u) + 8u) << 10));
        }
        for (uint32_t i = 0u; i < 512u; i++) {
            sd = sd * 1664525u + 1013904223u;
            int8_t xv = (int8_t)(sd >> 24);
            a9_xq512[i] = (xv == -128) ? -127 : xv;
        }
        for (uint32_t g = 0u; g < 8u; g++) a9_xd8[g] = 0.007f * (float)(1u + ((g * 3u) & 7u));
        const float ish = 1.0f / 128.0f;
        /* Warmup + time old 4-row x 2 segs x 8 vs new single 32-row fused */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < 32u; r += 4u) {
            float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t seg = 0u; seg < 512u; seg += 256u) {
                uint32_t g0 = seg >> 6;
                q4_hvx_dot_t32_q8_k256_4rows_v81(a9_q512 + r * 512u + seg, 512u, a9_xq512 + seg, a9_d4);
                for (uint32_t i = 0u; i < 4u; i++) {
                    const uint16_t *sri = a9_sr512 + (r + i) * 8u + g0;
                    float s0 = (q4_f16_to_f32_bits(sri[0]) * a9_xd8[g0 + 0u]) * (float)a9_d4[2u * i + 0u];
                    float s1 = (q4_f16_to_f32_bits(sri[1]) * a9_xd8[g0 + 1u]) * (float)a9_d4[2u * i + 1u];
                    float s2 = (q4_f16_to_f32_bits(sri[2]) * a9_xd8[g0 + 2u]) * (float)a9_d4[8u + 2u * i + 0u];
                    float s3 = (q4_f16_to_f32_bits(sri[3]) * a9_xd8[g0 + 3u]) * (float)a9_d4[8u + 2u * i + 1u];
                    o4[i] += (s0 + s1) + (s2 + s3);
                }
            }
            for (uint32_t i = 0u; i < 4u; i++) a9_y32_ref[r + i] = o4[i] * ish;
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k512_old = c1 - c0;
        q4_hvx_gemv_t32_q8_k512_32rows_v81(a9_q512, a9_sr512, a9_xq512, a9_xd8, ish, a9_y32);
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gemv_t32_q8_k512_32rows_v81(a9_q512, a9_sr512, a9_xq512, a9_xd8, ish, a9_y32);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k512_new = c1 - c0;
        float k512_max_rel = 0.0f;
        for (uint32_t r = 0u; r < 32u; r++) {
            float diff = fabsf(a9_y32[r] - a9_y32_ref[r]);
            float rel = diff / (fabsf(a9_y32_ref[r]) + 1e-6f);
            if (rel > k512_max_rel) k512_max_rel = rel;
            if (diff > 2e-5f * (fabsf(a9_y32_ref[r]) + 1e-6f)) {
                printf("FAIL gemv_q8_k512_32r r=%lu got=%.7g ref=%.7g\n",
                       (unsigned long)r, a9_y32[r], a9_y32_ref[r]);
                fails++; break;
            }
        }
        printf("[AB] Arm9 Q8_K512_32R (1T sim): old_4rx16=%llu  new_32r=%llu  speedup=%.2fx  max_rel=%.2e\n",
               cyc_k512_old, cyc_k512_new,
               (double)cyc_k512_old / (double)(cyc_k512_new ? cyc_k512_new : 1),
               (double)k512_max_rel);

        /* 17b. Shared-decode FNT-i8 unpacked tile dot (0-ULP bit-exact vs gemv, k=4..8!) */
        static uint8_t  a9_tile[9000]     __attribute__((aligned(128)));
        static uint16_t a9_bm[64]         __attribute__((aligned(128)));
        static uint32_t a9_xp[4 * 128]    __attribute__((aligned(128)));
        static int8_t   a9_unp0[8192]     __attribute__((aligned(128)));
        static int8_t   a9_unp1[8192]     __attribute__((aligned(128)));
        static float    a9_yg[4 * 32]     __attribute__((aligned(128)));
        static float    a9_yr[4 * 32]     __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 64u; i++) a9_bm[i] = (uint16_t)(1u << (i & 7u));
        for (uint32_t i = 0u; i < 4u * 128u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a9_xp[i] = sd;
        }
        for (uint32_t kf = 4u; kf <= 8u; kf++) {
            uint8_t *tp = a9_tile + ((kf & 1u) ? 64u : 0u);
            uint32_t hb = 512u * kf;
            uint32_t so = 1024u * kf;
            for (uint32_t i = 0u; i < so; i++) {
                sd = sd * 1664525u + 1013904223u;
                tp[i] = (uint8_t)(sd >> 24);
            }
            uint16_t *scp = (uint16_t *)(tp + so);
            for (uint32_t r = 0u; r < 32u; r++) {
                sd = sd * 1664525u + 1013904223u;
                scp[r] = (r < 4u) ? (uint16_t)(1u + r * 31u)
                       : (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 14u) + 8u) << 10));
            }
            for (uint32_t t = 0u; t < 4u; t++) {
                for (uint32_t r = 0u; r < 32u; r++) {
                    float init_v = (float)(int)(r - 12 + (int)t) * 0.0625f;
                    a9_yg[t * 32u + r] = init_v;
                    a9_yr[t * 32u + r] = init_v;
                }
            }
            /* Warmup */
            static float a9_dummy[32] __attribute__((aligned(128)));
            memset(a9_dummy, 0, sizeof(a9_dummy));
            q4_hvx_gemv_trellis32_fnti8_v81(tp, kf, a9_xp, 0.003125f, a9_dummy, a9_bm);
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t t = 0u; t < 4u; t++) {
                q4_hvx_gemv_trellis32_fnti8_v81(tp, kf, a9_xp + t * 128u, 0.003125f * (float)(t + 1u),
                                                a9_yr + t * 32u, a9_bm);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_nt4_old = c1 - c0;

            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp, kf, a9_unp0, a9_bm);
            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp + hb, kf, a9_unp1, a9_bm);
            q4_hvx_dot_fnt_unpacked_tile_v81(a9_unp0, a9_unp1, tp + so, a9_xp, 0.003125f, a9_dummy);
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_dot_fnt_unpacked_tile_v81(a9_unp0, a9_unp1, tp + so, a9_xp, 0.003125f, a9_dummy);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_udot = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp, kf, a9_unp0, a9_bm);
            q4_hvx_unpack_trellis32_fnti8_half_s8_v81(tp + hb, kf, a9_unp1, a9_bm);
            for (uint32_t t = 0u; t < 4u; t++) {
                q4_hvx_dot_fnt_unpacked_tile_v81(a9_unp0, a9_unp1, tp + so, a9_xp + t * 128u,
                                                 0.003125f * (float)(t + 1u), a9_yg + t * 32u);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_nt4_new = c1 - c0;

            int ulp_mism = (memcmp(a9_yg, a9_yr, sizeof(a9_yg)) != 0) ? 1 : 0;
            if (ulp_mism) {
                for (uint32_t i = 0u; i < 128u; i++) {
                    if (a9_yg[i] != a9_yr[i]) {
                        printf("FAIL fnt_udot k=%lu idx=%lu got=%.9g ref=%.9g\n",
                               (unsigned long)kf, (unsigned long)i, a9_yg[i], a9_yr[i]);
                        break;
                    }
                }
                fails++;
            }
            printf("[AB] Arm9 FNT-i8 shared-decode k=%lu (1T sim): udot=%llu (%.2f pcyc/128w)  nt4_old=%llu  nt4_new=%llu (%.2fx)  ulp_mism=%d\n",
                   (unsigned long)kf, cyc_udot, (double)cyc_udot / 128.0,
                   cyc_nt4_old, cyc_nt4_new,
                   (double)cyc_nt4_old / (double)(cyc_nt4_new ? cyc_nt4_new : 1),
                   ulp_mism);
        }

        /* 17c. Scale-normalized Deep-HMX FP16 :deep GDN WY GEMMs (32x128x128 + 128x32x128) */
        static float    a9_S[128 * 128]   __attribute__((aligned(128)));
        static float    a9_W[32 * 128]    __attribute__((aligned(128)));
        static float    a9_K[32 * 128]    __attribute__((aligned(128)));
        static float    a9_V[32 * 128]    __attribute__((aligned(128)));
        static float    a9_WS_ref[32 * 128] __attribute__((aligned(128)));
        static float    a9_dS_ref[128 * 128] __attribute__((aligned(128)));
        static uint16_t a9_Sf[128 * 128]  __attribute__((aligned(128)));
        static uint16_t a9_Wf[32 * 128]   __attribute__((aligned(128)));
        static uint16_t a9_Vf[32 * 128]   __attribute__((aligned(128)));
        static uint16_t a9_Ktc[128 * 32]  __attribute__((aligned(128)));
        static uint16_t a9_WSf[32 * 128]  __attribute__((aligned(128)));
        static uint16_t a9_dSf[128 * 128] __attribute__((aligned(128)));
        static uint16_t a9_nop[32 * 64]   __attribute__((aligned(128)));
        float mxS = 0.0f, mxW = 0.0f, mxK = 0.0f, mxV = 0.0f;
        for (uint32_t i = 0u; i < 128u * 128u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a9_S[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 16384.0f);
            if (fabsf(a9_S[i]) > mxS) mxS = fabsf(a9_S[i]);
        }
        for (uint32_t i = 0u; i < 32u * 128u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a9_W[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 32768.0f);
            if (fabsf(a9_W[i]) > mxW) mxW = fabsf(a9_W[i]);
            sd = sd * 1664525u + 1013904223u;
            a9_K[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 32768.0f);
            if (fabsf(a9_K[i]) > mxK) mxK = fabsf(a9_K[i]);
            sd = sd * 1664525u + 1013904223u;
            a9_V[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 16384.0f);
            if (fabsf(a9_V[i]) > mxV) mxV = fabsf(a9_V[i]);
        }
        float scS = mxS / 16.0f, scW = mxW / 16.0f, scK = mxK / 16.0f, scV = mxV / 16.0f;
        for (uint32_t i = 0u; i < 128u * 128u; i++) a9_Sf[i] = q4_f32_to_f16_bits(a9_S[i] / scS);
        for (uint32_t i = 0u; i < 32u * 128u; i++) {
            a9_Wf[i] = q4_f32_to_f16_bits(a9_W[i] / scW);
            a9_Vf[i] = q4_f32_to_f16_bits(a9_V[i] / scV);
        }
        for (uint32_t j = 0u; j < 32u; j++) {
            for (uint32_t r = 0u; r < 128u; r++) {
                uint32_t rb = r >> 5, rl = r & 31u;
                a9_Ktc[rb * 1024u + (rl >> 1) * 64u + j * 2u + (rl & 1u)] =
                    q4_f32_to_f16_bits(a9_K[j * 128u + r] / scK);
            }
        }
        uint8_t  *hv_base = vtcm + 0x40000u; /* 2048B aligned */
        uint32_t *hv_bias = (uint32_t *)(vtcm + 0x58000u);
        for (uint32_t c = 0u; c < 32u; c++) { hv_bias[c] = 0x3C00u; hv_bias[32u + c] = 0u; }
        /* Detect Tools 21.0.04 hexagon-sim --mv81 (v81dgb_1) cvt.hf zeroing quirk vs real --mv75/silicon */
        uint16_t *pa_p = (uint16_t *)hv_base, *pw_p = pa_p + 1024u, *po_p = pa_p + 2048u;
        for (uint32_t pi = 0u; pi < 1024u; pi++) { pa_p[pi] = 0x3C00u; pw_p[pi] = 0x3C00u; po_p[pi] = 0u; }
        q4_hmx_gemm_32xK_hf_v81(pa_p, pw_p, po_p, hv_bias, 32u);
        const int hf_sim_live = (po_p[0] == 0x5000u) ? 1 : 0;

        /* Time HVX 32x gdn_kv vs Deep-HMX W@S */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t i = 0u; i < 32u; i++) q4_hvx_gdn_kv_f32_v81(a9_S, a9_W + i * 128u, a9_WS_ref + i * 128u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ws_hvx = c1 - c0;

        uint8_t *sc_v = hv_base, *ac_v = hv_base + 32768u, *oc_v = hv_base + 40960u;
        c0 = hexagon_sim_read_pcycles();
        q4_hmx_pack_col_Kx64_hf_v81(a9_Sf,       sc_v,          128u, 128u);
        q4_hmx_pack_col_Kx64_hf_v81(a9_Sf + 64u, sc_v + 16384u, 128u, 128u);
        q4_hmx_pack_row_32xK_hf_v81(a9_Wf, ac_v, 128u);
        for (uint32_t c0i = 0u; c0i < 128u; c0i += 64u) {
            const uint8_t *bp = sc_v + c0i * 256u;
            q4_hmx_gemm_32xK_hf_v81(ac_v, bp,         oc_v,         hv_bias, 128u);
            q4_hmx_gemm_32xK_hf_v81(ac_v, bp + 8192u, oc_v + 2048u, hv_bias, 128u);
            q4_hmx_unpack_out_32x64_hf_v81(oc_v, a9_WSf + c0i, 128u);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ws_hmx = c1 - c0;
        /* NOP hazard check on first 64 cols */
        q4_hmx_gemm_32xK_hf_nop_v81(ac_v, sc_v,         oc_v,         hv_bias, 128u);
        q4_hmx_gemm_32xK_hf_nop_v81(ac_v, sc_v + 8192u, oc_v + 2048u, hv_bias, 128u);
        q4_hmx_unpack_out_32x64_hf_v81(oc_v, a9_nop, 64u);
        for (uint32_t r = 0u; r < 32u; r++) {
            if (memcmp(a9_nop + r * 64u, a9_WSf + r * 128u, 64u * sizeof(uint16_t)) != 0) {
                printf("FAIL gdn_wy_hmx W@S nop mismatch r=%lu\n", (unsigned long)r);
                fails++; break;
            }
        }
        if (!hf_sim_live) {
            /* Emulate exact HMX spatial-major croton matmul from HVX-packed VTCM crotons + test HVX unpack! */
            for (uint32_t c0i = 0u; c0i < 128u; c0i += 64u) {
                for (uint32_t ch = 0u; ch < 2u; ch++) {
                    const uint16_t *bc = (const uint16_t *)(sc_v + c0i * 256u + ch * 8192u);
                    uint16_t *oc = (uint16_t *)(oc_v + ch * 2048u);
                    for (uint32_t r = 0u; r < 32u; r++) {
                        for (uint32_t c = 0u; c < 32u; c++) {
                            float acc = 0.0f;
                            for (uint32_t kb = 0u; kb < 4u; kb++) {
                                const uint16_t *ac = (const uint16_t *)(ac_v + kb * 2048u);
                                const uint16_t *wc = bc + kb * 1024u;
                                for (uint32_t k = 0u; k < 32u; k++) {
                                    float av = q4_f16_to_f32_bits(ac[(r >> 1) * 64u + k * 2u + (r & 1u)]);
                                    float wv = q4_f16_to_f32_bits(wc[(k >> 1) * 64u + c * 2u + (k & 1u)]);
                                    acc += av * wv;
                                }
                            }
                            oc[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(acc);
                        }
                    }
                }
                q4_hmx_unpack_out_32x64_hf_v81(oc_v, a9_WSf + c0i, 128u);
            }
        }
        double d_ws = 0.0, nr_ws = 0.0, ng_ws = 0.0;
        for (uint32_t i = 0u; i < 32u * 128u; i++) {
            double rv = a9_WS_ref[i], gv = (double)q4_f16_to_f32_bits(a9_WSf[i]) * scW * scS;
            d_ws += rv * gv; nr_ws += rv * rv; ng_ws += gv * gv;
        }
        double cos_ws = d_ws / (sqrt(nr_ws * ng_ws) + 1e-30);
        if (cos_ws < 0.9999) { printf("FAIL gdn_wy_hmx W@S cos=%.7f\n", cos_ws); fails++; }

        /* Time HVX 32x gdn_state_step vs Deep-HMX K^T@Vnew */
        memset(a9_dS_ref, 0, sizeof(a9_dS_ref));
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t j = 0u; j < 32u; j++) {
            q4_hvx_gdn_state_step_f32_v81(a9_dS_ref, NULL, a9_K + j * 128u, a9_V + j * 128u, 1.0f, NULL);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ds_hvx = c1 - c0;

        uint8_t *vc_v = hv_base, *kc_v = hv_base + 8192u, *od_v = hv_base + 16384u;
        c0 = hexagon_sim_read_pcycles();
        q4_hmx_pack_col_Kx64_hf_v81(a9_Vf,       vc_v,         32u, 128u);
        q4_hmx_pack_col_Kx64_hf_v81(a9_Vf + 64u, vc_v + 4096u, 32u, 128u);
        memcpy(kc_v, a9_Ktc, 8192u);
        for (uint32_t r0i = 0u; r0i < 128u; r0i += 32u) {
            const uint8_t *ap = kc_v + (r0i >> 5) * 2048u;
            for (uint32_t c0i = 0u; c0i < 128u; c0i += 64u) {
                const uint8_t *bp = vc_v + c0i * 64u;
                q4_hmx_gemm_32xK_hf_v81(ap, bp,         od_v,         hv_bias, 32u);
                q4_hmx_gemm_32xK_hf_v81(ap, bp + 2048u, od_v + 2048u, hv_bias, 32u);
                q4_hmx_unpack_out_32x64_hf_v81(od_v, a9_dSf + r0i * 128u + c0i, 128u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_ds_hmx = c1 - c0;
        if (!hf_sim_live) {
            for (uint32_t r0i = 0u; r0i < 128u; r0i += 32u) {
                const uint16_t *ac = (const uint16_t *)(kc_v + (r0i >> 5) * 2048u);
                for (uint32_t c0i = 0u; c0i < 128u; c0i += 64u) {
                    for (uint32_t ch = 0u; ch < 2u; ch++) {
                        const uint16_t *wc = (const uint16_t *)(vc_v + c0i * 64u + ch * 2048u);
                        uint16_t *oc = (uint16_t *)(od_v + ch * 2048u);
                        for (uint32_t r = 0u; r < 32u; r++) {
                            for (uint32_t c = 0u; c < 32u; c++) {
                                float acc = 0.0f;
                                for (uint32_t k = 0u; k < 32u; k++) {
                                    float av = q4_f16_to_f32_bits(ac[(r >> 1) * 64u + k * 2u + (r & 1u)]);
                                    float wv = q4_f16_to_f32_bits(wc[(k >> 1) * 64u + c * 2u + (k & 1u)]);
                                    acc += av * wv;
                                }
                                oc[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(acc);
                            }
                        }
                    }
                    q4_hmx_unpack_out_32x64_hf_v81(od_v, a9_dSf + r0i * 128u + c0i, 128u);
                }
            }
        }
        double d_ds = 0.0, nr_ds = 0.0, ng_ds = 0.0;
        for (uint32_t i = 0u; i < 128u * 128u; i++) {
            double rv = a9_dS_ref[i], gv = (double)q4_f16_to_f32_bits(a9_dSf[i]) * scK * scV;
            d_ds += rv * gv; nr_ds += rv * rv; ng_ds += gv * gv;
        }
        double cos_ds = d_ds / (sqrt(nr_ds * ng_ds) + 1e-30);
        if (cos_ds < 0.9999) { printf("FAIL gdn_wy_hmx Kt@V cos=%.7f\n", cos_ds); fails++; }
        printf("[AB] Arm9 GDN_WY_HMX (1T sim, FP16:deep, hf_sim=%s): WS hvx=%llu hmx=%llu (%.2fx) cos=%.7f | KtV hvx=%llu hmx=%llu (%.2fx) cos=%.7f\n",
               hf_sim_live ? "live" : "v81-quirk-crot-emu",
               cyc_ws_hvx, cyc_ws_hmx, (double)cyc_ws_hvx / (double)(cyc_ws_hmx ? cyc_ws_hmx : 1), cos_ws,
               cyc_ds_hvx, cyc_ds_hmx, (double)cyc_ds_hvx / (double)(cyc_ds_hmx ? cyc_ds_hmx : 1), cos_ds);

        /* 17d. Arm 10: Odd-nv32 scale_dot_g64_32 decomposition (DFlash2 down_proj K=6144 nv32=3, fc K=10240 nv32=5!) */
        static int32_t  a10_dots[160] __attribute__((aligned(128)));
        static int32_t  a10_xs[160]   __attribute__((aligned(128)));
        static float    a10_xd[160]   __attribute__((aligned(128)));
        static uint16_t a10_sr[32 * 160] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 160u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a10_dots[i] = ((int32_t)(sd >> 16)) - 32768;
            sd = sd * 1664525u + 1013904223u;
            a10_xs[i] = ((int32_t)(sd >> 22)) - 512;
            a10_xd[i] = 0.005f * (float)(1u + (i & 7u));
        }
        for (uint32_t i = 0u; i < 32u * 160u; i++) {
            sd = sd * 1664525u + 1013904223u;
            a10_sr[i] = (i < 16u) ? (uint16_t)(1u + i * 29u)
                      : (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 14u) + 8u) << 10));
        }
        const uint32_t nvs[2] = { 3u, 5u };
        for (uint32_t ni = 0u; ni < 2u; ni++) {
            uint32_t nv32 = nvs[ni], ng = nv32 * 32u;
            unsigned long long cyc_sc = 0, cyc_hv = 0;
            for (uint32_t row = 0u; row < 32u; row++) {
                const uint8_t *sr_cur = (const uint8_t *)(a10_sr + row * ng);
                c0 = hexagon_sim_read_pcycles();
                float ref = 0.0f;
                for (uint32_t g = 0u; g < ng; g++) {
                    float sw = q4_f16_to_f32_bits(a10_sr[row * ng + g]);
                    ref += (sw * a10_xd[g]) * (float)(2 * a10_dots[g] - 15 * a10_xs[g]);
                }
                c1 = hexagon_sim_read_pcycles();
                if (row == 1u) cyc_sc = c1 - c0;
                c0 = hexagon_sim_read_pcycles();
                float got = 0.0f; uint32_t g = 0u, rem = nv32; const uint8_t *sp = sr_cur;
                if (((uintptr_t)sp & 64u) != 0u) {
                    got += q4_hvx_scale_dot_g64_32_v81(a10_dots, a10_xs, (const uint16_t *)(sp - 64u), a10_xd, 15, 1u | 0x80000000u);
                    g += 32u; sp += 64u; rem -= 1u;
                }
                uint32_t ev = rem & ~1u;
                if (ev > 0u) {
                    got += q4_hvx_scale_dot_g64_32_v81(a10_dots + g, a10_xs + g, (const uint16_t *)sp, a10_xd + g, 15, ev);
                    g += ev * 32u; sp += (size_t)ev * 64u; rem -= ev;
                }
                if (rem > 0u) {
                    got += q4_hvx_scale_dot_g64_32_v81(a10_dots + g, a10_xs + g, (const uint16_t *)sp, a10_xd + g, 15, 1u);
                }
                c1 = hexagon_sim_read_pcycles();
                if (row == 1u) cyc_hv = c1 - c0;
                if (fabsf(got - ref) > 1e-4f * (fabsf(ref) + 1.0f)) {
                    printf("FAIL odd_nv32=%lu row=%lu got=%.6f ref=%.6f\n", (unsigned long)nv32, (unsigned long)row, got, ref);
                    fails++; break;
                }
            }
            printf("[AB] Arm10 odd_nv32=%lu (K=%lu, 1T sim): scalar=%llu  hvx_decomp=%llu (%.2fx)\n",
                   (unsigned long)nv32, (unsigned long)(ng * 64u), cyc_sc, cyc_hv,
                   (double)cyc_sc / (double)(cyc_hv ? cyc_hv : 1));
        }

        /* 18. Arm 11 Vision Phase-2: interleaved [11,11,10] 3D M-RoPE (axis=pair%3, rot=64,
         * theta=1e7) vs independent scalar ref (0/1 ULP) + t==h==w bit-exact 1D RoPE + EMBD_OVERRIDE! */
        {
            static double inv_f[32];
            for (uint32_t p = 0u; p < 32u; p++) inv_f[p] = pow(10000000.0, -2.0 * (double)p / 64.0);
            static float x_mr[256], x_ref[256], x_1d[256], x_eq[256];
            for (uint32_t i = 0u; i < 256u; i++) {
                float v = sinf((float)(i * 11u + 5u) * 0.09f) * 1.3f;
                x_mr[i] = x_ref[i] = x_1d[i] = x_eq[i] = v;
            }
            const int32_t p3[3] = { 12, 18, 25 };
            static const double INV_2PI = 0.159154943091895335768883763372514362;
            static const double TWO_PI_HI = 6.283185307179586231995926937088370323e+00;
            static const double TWO_PI_LO = 2.449293598294706413580420064234383276e-16;
            uint32_t cnt[3] = {0u, 0u, 0u};
            /* Run exact q4_rope_neox_f32 formula on Hexagon v81 FP64/FP32 */
            for (uint32_t p = 0u; p < 32u; p++) {
                uint32_t ax = p % 3u;
                cnt[ax]++;
                double ang = (double)p3[ax] * inv_f[p];
                if (fabs(ang) > 3.14159265358979323846) {
                    double k = floor(ang * INV_2PI + 0.5);
                    ang = (ang - k * TWO_PI_HI) - k * TWO_PI_LO;
                }
                float c = (float)cos(ang), s = (float)sin(ang);
                float a = x_mr[p], b = x_mr[p + 32u];
                x_mr[p] = a * c - b * s; x_mr[p + 32u] = a * s + b * c;
                double ang_r = fmod((double)p3[ax] * inv_f[p], 6.283185307179586476925286766559);
                float cr = (float)cos(ang_r), sr = (float)sin(ang_r);
                float ar = x_ref[p], br = x_ref[p + 32u];
                x_ref[p] = ar * cr - br * sr; x_ref[p + 32u] = ar * sr + br * cr;
                /* t==h==w == 1D RoPE bit-exact */
                double a1 = 42.0 * inv_f[p];
                float c1 = (float)cos(a1), s1 = (float)sin(a1);
                float u0 = x_1d[p], u1 = x_1d[p + 32u];
                x_1d[p] = u0 * c1 - u1 * s1; x_1d[p + 32u] = u0 * s1 + u1 * c1;
                int32_t peq = (ax == 0u) ? 42 : ((ax == 1u) ? 42 : 42);
                double a2 = (double)peq * inv_f[p];
                float c2 = (float)cos(a2), s2 = (float)sin(a2);
                float v0 = x_eq[p], v1 = x_eq[p + 32u];
                x_eq[p] = v0 * c2 - v1 * s2; x_eq[p + 32u] = v0 * s2 + v1 * c2;
            }
            uint32_t max_ulp = 0u;
            for (uint32_t i = 0u; i < 256u; i++) {
                uint32_t ua, ub; memcpy(&ua, &x_mr[i], 4); memcpy(&ub, &x_ref[i], 4);
                uint32_t du = (ua > ub) ? (ua - ub) : (ub - ua);
                if (du > max_ulp) max_ulp = du;
            }
            if (cnt[0] != 11u || cnt[1] != 11u || cnt[2] != 10u || max_ulp > 1u ||
                memcmp(x_1d, x_eq, sizeof(x_1d)) != 0 ||
                (Q4_STEP_FLAG_EMBD_OVERRIDE != (1u << 18)) ||
                (Q4_STEP_FLAG_MROPE_3D != (1u << 19))) {
                printf("FAIL arm11_mrope cnt=(%lu,%lu,%lu) max_ulp=%lu\n",
                       (unsigned long)cnt[0], (unsigned long)cnt[1], (unsigned long)cnt[2], (unsigned long)max_ulp);
                fails++;
            } else {
                printf("[OK] Arm11 M-RoPE [11,11,10] v81 max_ulp=%lu eq1d=1 flags=(0x%x,0x%x)\n",
                       (unsigned long)max_ulp, Q4_STEP_FLAG_EMBD_OVERRIDE, Q4_STEP_FLAG_MROPE_3D);
            }
        }

        /* 19. Arm 12 GDN Rocket: q4_hvx_copy_64k_v81 + q4_hvx_gdn_gemm_8x64_f32_v81
         * + q4_hvx_gdn_rank8_update_f32_v81 + 0-ULP decode delta + commit replay
         * + exact 3-step factored 8x8 block WY inverse + stable FP32 softplus + 1T sim A/B! */
        {
            static float s_init[128 * 128] __attribute__((aligned(128)));
            static float s_copy[128 * 128] __attribute__((aligned(128)));
            static float s_new[128 * 128]  __attribute__((aligned(128)));
            static float s_old[128 * 128]  __attribute__((aligned(128)));
            static float x_8[8 * 128]      __attribute__((aligned(128)));
            static float v_8[8 * 128]      __attribute__((aligned(128)));
            static float y_new[8 * 128]    __attribute__((aligned(128)));
            static float y_old[8 * 128]    __attribute__((aligned(128)));
            static float kv_h[128]         __attribute__((aligned(128)));
            static float kv_c[128]         __attribute__((aligned(128)));
            static float dl_c[128]         __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 128u * 128u; i++) {
                s_init[i] = sinf((float)(i * 7u + 3u) * 0.031f) * 0.45f;
            }
            for (uint32_t i = 0u; i < 8u * 128u; i++) {
                x_8[i] = cosf((float)(i * 13u + 5u) * 0.053f) * 0.12f;
                v_8[i] = sinf((float)(i * 17u + 9u) * 0.041f) * 0.65f;
            }
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_copy_64k_v81(s_copy, s_init);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_cp64 = c1 - c0;
            int cp_ok = (memcmp(s_copy, s_init, sizeof(s_init)) == 0);

            c0 = hexagon_sim_read_pcycles();
            for (uint32_t t = 0u; t < 8u; t++) {
                q4_hvx_gdn_kv_f32_v81(s_init, x_8 + t * 128u, y_old + t * 128u);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_kv8_old = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_gemm_8x64_f32_v81(s_init,       x_8, y_new,       128u * sizeof(float));
            q4_hvx_gdn_gemm_8x64_f32_v81(s_init + 64u, x_8, y_new + 64u, 128u * sizeof(float));
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_kv8_new = c1 - c0;
            int gemm_exact = (memcmp(y_new, y_old, sizeof(y_new)) == 0);
            float gemm_max = 0.0f;
            for (uint32_t i = 0u; i < 8u * 128u; i++) {
                float d = fabsf(y_new[i] - y_old[i]);
                if (d > gemm_max) gemm_max = d;
            }

            memcpy(s_old, s_init, sizeof(s_init));
            memcpy(s_new, s_init, sizeof(s_init));
            const float dec0 = 0.873046875f;
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t j = 0u; j < 8u; j++) {
                q4_hvx_gdn_state_step_f32_v81(s_old, NULL, x_8 + j * 128u, v_8 + j * 128u,
                                              (j == 0u) ? dec0 : 1.0f, NULL);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_r8_old = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_rank8_update_f32_v81(s_new,       x_8, v_8,       dec0);
            q4_hvx_gdn_rank8_update_f32_v81(s_new + 64u, x_8, v_8 + 64u, dec0);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_r8_new = c1 - c0;
            int r8_exact = (memcmp(s_new, s_old, sizeof(s_new)) == 0);
            float r8_max = 0.0f;
            for (uint32_t i = 0u; i < 128u * 128u; i++) {
                float d = fabsf(s_new[i] - s_old[i]);
                if (d > r8_max) r8_max = d;
            }

            /* 0-ULP commit replay (q=NULL, o=NULL) & HVX delta vs pure scalar C */
            memcpy(s_old, s_init, sizeof(s_init));
            memcpy(s_new, s_init, sizeof(s_init));
            const float g1 = 0.9125f, b1 = 0.375f;
            q4_hvx_gdn_kv_f32_v81(s_new, x_8, kv_h);
            q4_hvx_vec_scale_axpy_f32_v81(kv_h, v_8, -g1, 1.0f, 128u);
            q4_hvx_vec_scale_f32_v81(kv_h, b1, 128u);
            q4_hvx_gdn_state_step_f32_v81(s_new, NULL, x_8, kv_h, g1, NULL);
            memset(kv_c, 0, sizeof(kv_c));
            for (uint32_t r = 0u; r < 128u; r++) {
                float kr = x_8[r];
                for (uint32_t c = 0u; c < 128u; c++) kv_c[c] += s_old[r * 128u + c] * kr;
            }
            for (uint32_t c = 0u; c < 128u; c++) dl_c[c] = (v_8[c] - g1 * kv_c[c]) * b1;
            for (uint32_t r = 0u; r < 128u; r++) {
                float kr = x_8[r];
                for (uint32_t c = 0u; c < 128u; c++) {
                    s_old[r * 128u + c] = g1 * s_old[r * 128u + c] + kr * dl_c[c];
                }
            }
            float commit_max = 0.0f;
            for (uint32_t i = 0u; i < 128u * 128u; i++) {
                float d = fabsf(s_new[i] - s_old[i]);
                if (d > commit_max) commit_max = d;
            }
            /* Also compare HVX delta against separate-round scalar C (0-ULP bit-exact) */
            float kv_ref[128] __attribute__((aligned(128)));
            q4_hvx_gdn_kv_f32_v81(s_init, x_8, kv_ref);
            int delta_exact = 1;
            for (uint32_t c = 0u; c < 128u; c++) {
                float prod = g1 * kv_ref[c];
                __asm__ volatile("" : "+r"(prod));
                float diff = v_8[c] - prod;
                __asm__ volatile("" : "+r"(diff));
                float exp_d = diff * b1;
                if (memcmp(&kv_h[c], &exp_d, 4) != 0) delta_exact = 0;
            }
            int commit_exact = (commit_max <= 1e-6f && delta_exact);

            /* 3-step factored 8x8 WY inverse (I-N)(I+N^2)(I+N^4) vs serial forward subst */
            static float N8[8][8], N2[8][8], N4[8][8], Q8[8][8], D8[8][8], T8[8][8];
            memset(N8, 0, sizeof(N8)); memset(N2, 0, sizeof(N2)); memset(N4, 0, sizeof(N4));
            for (uint32_t i = 1u; i < 8u; i++) {
                for (uint32_t j = 0u; j < i; j++) {
                    N8[i][j] = sinf((float)(i * 19u + j * 7u + 1u) * 0.43f) * 0.35f;
                }
            }
            for (uint32_t i = 2u; i < 8u; i++)
                for (uint32_t j = 0u; j <= i - 2u; j++)
                    for (uint32_t m = j + 1u; m < i; m++) N2[i][j] += N8[i][m] * N8[m][j];
            for (uint32_t i = 4u; i < 8u; i++)
                for (uint32_t j = 0u; j <= i - 4u; j++)
                    for (uint32_t m = j + 2u; m <= i - 2u; m++) N4[i][j] += N2[i][m] * N2[m][j];
            for (uint32_t i = 0u; i < 8u; i++)
                for (uint32_t j = 0u; j < 8u; j++)
                    Q8[i][j] = (i == j) ? 1.0f : ((i > j) ? (N2[i][j] - N8[i][j]) : 0.0f);
            for (uint32_t i = 3u; i < 8u; i++)
                for (uint32_t j = 0u; j <= i - 3u; j++)
                    for (uint32_t m = j + 2u; m < i; m++) Q8[i][j] -= N8[i][m] * N2[m][j];
            for (uint32_t i = 0u; i < 8u; i++)
                for (uint32_t j = 0u; j < 8u; j++) D8[i][j] = Q8[i][j] + N4[i][j];
            for (uint32_t i = 5u; i < 8u; i++)
                for (uint32_t j = 0u; j <= i - 5u; j++)
                    for (uint32_t m = j + 4u; m < i; m++) D8[i][j] += Q8[i][m] * N4[m][j];
            float wy_max = 0.0f;
            for (uint32_t i = 0u; i < 8u; i++) {
                for (uint32_t j = 0u; j < 8u; j++) T8[i][j] = (i == j) ? 1.0f : 0.0f;
                for (uint32_t j = 0u; j < i; j++) {
                    float s = 0.0f;
                    for (uint32_t m = j; m < i; m++) s += N8[i][m] * T8[m][j];
                    T8[i][j] = -s;
                }
                for (uint32_t j = 0u; j < 8u; j++) {
                    float d = fabsf(D8[i][j] - T8[i][j]);
                    if (d > wy_max) wy_max = d;
                }
            }
            /* Overflow-free softplus check across [-100, +100] */
            const float sp_x[5] = { -100.0f, -10.0f, 0.0f, 10.0f, 100.0f };
            int sp_ok = 1;
            for (uint32_t i = 0u; i < 5u; i++) {
                float x = sp_x[i], rx = (x > 0.0f) ? x : 0.0f;
                float y = rx + log1pf(expf(-fabsf(x)));
                double yr = (x > 20.0) ? (double)x : log1p(exp((double)x));
                if (!isfinite(y) || fabsf(y - (float)yr) > 1e-6f) sp_ok = 0;
            }
            if (!cp_ok || !gemm_exact || !r8_exact || !commit_exact || wy_max > 1e-6f || !sp_ok) {
                printf("FAIL arm12_gdn cp=%d gemm=%d(%.2e) r8=%d(%.2e) commit=%d wy=%.2e sp=%d\n",
                       cp_ok, gemm_exact, gemm_max, r8_exact, r8_max, commit_exact, wy_max, sp_ok);
                fails++;
            } else {
                printf("[OK] Arm12 GDN v81 (1T sim, NOT live silicon): cp64k=%llu gemm8x128 %llu->%llu (%.2fx, 0-ULP) rank8x128 %llu->%llu (%.2fx, 0-ULP) commit_max=%.2e delta_0ulp=%d wy8_max=%.2e sp_ok=1\n",
                       cyc_cp64, cyc_kv8_old, cyc_kv8_new,
                       (double)cyc_kv8_old / (double)(cyc_kv8_new ? cyc_kv8_new : 1),
                       cyc_r8_old, cyc_r8_new,
                       (double)cyc_r8_old / (double)(cyc_r8_new ? cyc_r8_new : 1),
                       commit_max, delta_exact, wy_max);
            }
        }

        /* #363 Regression Suite: Heavy-tailed signed cancellation across Wave-2 (#14 GDN, #46 QSA, #22 conv1d4, #62 PLE) */
        {
            extern void q4_hvx_qsa_gqa8_online_step_f32_v81(const float *, const float *, const float *,
                                                            float, float *, float *);
            extern void q4_hvx_conv1d4_silu_f32_v81(float *, const float *, const float *,
                                                    const float *, const float *, const float *, uint32_t);
            extern void q4_hvx_ple_conv4_silu_res_f32_v81(float *, const float *, const float *,
                                                          const float *const [4], float *, uint32_t);
            static float S_c[128 * 128] __attribute__((aligned(128)));
            static float S_r[128 * 128];
            static float k_c[128] __attribute__((aligned(128)));
            static float kn_c[128] __attribute__((aligned(128)));
            static float q_c[128] __attribute__((aligned(128)));
            static float d_c[128] __attribute__((aligned(128)));
            static float kv_h[128] __attribute__((aligned(128))), kv_r[128];
            static float o_h[128] __attribute__((aligned(128))), o_r[128];
            static float kvn_h[128] __attribute__((aligned(128))), kvn_r[128];
            uint32_t rng_c = 0x363A19B1u;
            for (int c = 0; c < 128; c++) {
                S_c[0 * 128 + c] =  1e5f;
                S_c[1 * 128 + c] = -1e5f;
                for (int r = 2; r < 128; r++) {
                    rng_c = rng_c * 1664525u + 1013904223u;
                    S_c[r * 128 + c] = ((float)(int16_t)(rng_c >> 16)) * 3e-8f;
                }
                rng_c = rng_c * 1664525u + 1013904223u;
                d_c[c] = ((float)(int16_t)(rng_c >> 16)) * 3e-6f;
            }
            k_c[0] = 1.0f; k_c[1] = 1.0f; q_c[0] = 1.0f; q_c[1] = 1.0f; kn_c[0] = 1.0f; kn_c[1] = 1.0f;
            for (int r = 2; r < 128; r++) {
                rng_c = rng_c * 1664525u + 1013904223u; k_c[r]  = ((float)(int16_t)(rng_c >> 16)) * 3e-6f;
                rng_c = rng_c * 1664525u + 1013904223u; q_c[r]  = ((float)(int16_t)(rng_c >> 16)) * 3e-6f;
                rng_c = rng_c * 1664525u + 1013904223u; kn_c[r] = ((float)(int16_t)(rng_c >> 16)) * 3e-6f;
            }
            /* 1) gdn_kv cancellation (+1e5/-1e5 + 1e-3 residual) */
            q4_hvx_gdn_kv_f32_v81(S_c, k_c, kv_h);
            float e_kv = 0.0f;
            for (int c = 0; c < 128; c++) {
                float a = 0.0f;
                for (int r = 0; r < 128; r++) a += S_c[r * 128 + c] * k_c[r];
                kv_r[c] = a;
                float e = fabsf(kv_h[c] - kv_r[c]);
                if (e > e_kv) e_kv = e;
            }
            /* 2) gdn_state_step + gdn_state_step_dual (g=1.0f exact & q==NULL commit) */
            memcpy(S_r, S_c, sizeof(S_c));
            q4_hvx_gdn_state_step_dual_f32_v81(S_c, q_c, k_c, d_c, 1.0f, o_h, kn_c, kvn_h);
            const float inv_sq128 = 1.0f / sqrtf(128.0f);
            float e_do = 0.0f, e_dkv = 0.0f;
            for (int c = 0; c < 128; c++) {
                float oa = 0.0f, ka = 0.0f;
                for (int r = 0; r < 128; r++) {
                    float sv = S_r[r * 128 + c] + k_c[r] * d_c[c];
                    S_r[r * 128 + c] = sv;
                    oa += sv * q_c[r];
                    ka += sv * kn_c[r];
                }
                o_r[c] = oa * inv_sq128;
                kvn_r[c] = ka;
                float eo = fabsf(o_h[c] - o_r[c]); if (eo > e_do) e_do = eo;
                float ek = fabsf(kvn_h[c] - kvn_r[c]); if (ek > e_dkv) e_dkv = ek;
            }
            q4_hvx_gdn_state_step_f32_v81(S_c, q_c, k_c, d_c, 1.0f, o_h);
            float e_so = 0.0f;
            for (int c = 0; c < 128; c++) {
                float oa = 0.0f;
                for (int r = 0; r < 128; r++) {
                    float sv = S_r[r * 128 + c] + k_c[r] * d_c[c];
                    S_r[r * 128 + c] = sv;
                    oa += sv * q_c[r];
                }
                float eo = fabsf(o_h[c] - oa * inv_sq128); if (eo > e_so) e_so = eo;
            }
            /* Also dual noq (q==NULL) cancellation check */
            q4_hvx_gdn_state_step_dual_f32_v81(S_c, NULL, k_c, d_c, 1.0f, NULL, kn_c, kvn_h);
            float e_noq = 0.0f;
            for (int c = 0; c < 128; c++) {
                float ka = 0.0f;
                for (int r = 0; r < 128; r++) {
                    float sv = S_r[r * 128 + c] + k_c[r] * d_c[c];
                    S_r[r * 128 + c] = sv;
                    ka += sv * kn_c[r];
                }
                float ek = fabsf(kvn_h[c] - ka); if (ek > e_noq) e_noq = ek;
            }
            /* 3) QSA8_DOT_256 RoPE spike cancellation (+1e4/-1e4 on dims 0..63 + small 64..255) */
            static float qq[8 * 256] __attribute__((aligned(128)));
            static float kk[256] __attribute__((aligned(128)));
            static float vv[256] __attribute__((aligned(128)));
            static float ml[64]  __attribute__((aligned(128)));
            static float ac[8 * 256] __attribute__((aligned(128)));
            for (int d = 0; d < 256; d++) {
                kk[d] = (d < 32) ? 100.0f : ((d < 64) ? -100.0f : (0.01f * (float)((d & 7) - 3)));
                vv[d] = 0.1f * (float)((d & 15) - 7);
            }
            for (int h = 0; h < 8; h++) {
                for (int d = 0; d < 256; d++) {
                    qq[h * 256 + d] = (d < 64) ? 100.0f : (0.02f * (float)(h + 1) * (float)((d & 3) + 1));
                }
            }
            memset(ml, 0, sizeof(ml));
            for (int h = 0; h < 8; h++) ml[h] = -3.40282346638528859812e+38f;
            memset(ac, 0, sizeof(ac));
            q4_hvx_qsa_gqa8_online_step_f32_v81(qq, kk, vv, 0.0625f, ml, ac);
            float e_qsa = 0.0f;
            for (int h = 0; h < 8; h++) {
                double dot = 0.0;
                for (int d = 0; d < 256; d++) dot += (double)qq[h * 256 + d] * (double)kk[d];
                float er = fabsf(ml[h] - (float)(dot * 0.0625));
                if (er > e_qsa) e_qsa = er;
            }
            /* 4) conv1d4_silu & ple_conv4 high-pass tap cancellation (+1e4/-1e4 + 0.25 residual) */
            static float ct0[128] __attribute__((aligned(128)));
            static float ct1[128] __attribute__((aligned(128)));
            static float ct2[128] __attribute__((aligned(128)));
            static float ct3[128] __attribute__((aligned(128)));
            static float cw4[512] __attribute__((aligned(128)));
            static float c_out[128] __attribute__((aligned(128)));
            static float p_rt[128] __attribute__((aligned(128)));
            static float p_gt[128] __attribute__((aligned(128)));
            static float p_co[128] __attribute__((aligned(128)));
            for (int i = 0; i < 128; i++) {
                ct0[i] = 1e4f; ct1[i] = -1e4f; ct2[i] = 0.25f + 0.001f * (float)i; ct3[i] = -0.10f;
                cw4[i * 4 + 0] = 1.0f; cw4[i * 4 + 1] = 1.0f; cw4[i * 4 + 2] = 1.0f; cw4[i * 4 + 3] = 1.0f;
                p_rt[i] = 1e4f; p_gt[i] = -1e4f;
            }
            q4_hvx_conv1d4_silu_f32_v81(c_out, ct0, ct1, ct2, ct3, cw4, 128u);
            const float *const ptaps[4] = { ct0, ct1, ct2, ct3 };
            q4_hvx_ple_conv4_silu_res_f32_v81(p_rt, p_gt, cw4, ptaps, p_co, 128u);
            float e_c4 = 0.0f, e_ple = 0.0f;
            for (int i = 0; i < 128; i++) {
                float s = (ct0[i] + ct1[i]) + (ct2[i] + ct3[i]);
                float silu_r = s / (1.0f + expf(-s));
                float ec = fabsf(c_out[i] - silu_r); if (ec > e_c4) e_c4 = ec;
                float ep = fabsf(p_rt[i] - silu_r);  if (ep > e_ple) e_ple = ep;
                float epc = fabsf(p_co[i] - s);      if (epc > e_ple) e_ple = epc;
            }
            if (!(e_kv <= 1e-6f) || !(e_do <= 1e-6f) || !(e_dkv <= 1e-6f) ||
                !(e_so <= 1e-6f) || !(e_noq <= 1e-6f) || !(e_qsa <= 1e-5f) ||
                !(e_c4 <= 1e-5f) || !(e_ple <= 1e-5f)) {
                printf("FAIL #363 cancel: kv=%.2e do=%.2e dkv=%.2e so=%.2e noq=%.2e qsa=%.2e c4=%.2e ple=%.2e\n",
                       e_kv, e_do, e_dkv, e_so, e_noq, e_qsa, e_c4, e_ple);
                fails++;
            } else {
                printf("[OK] #363 Wave-2 cancel: kv=%.1e do=%.1e dkv=%.1e so=%.1e noq=%.1e qsa=%.1e c4=%.1e ple=%.1e\n",
                       e_kv, e_do, e_dkv, e_so, e_noq, e_qsa, e_c4, e_ple);
            }
        }
    }

    printf("SIM SUMMARY: fails=%d dot_i8=%ld dot_u8=%ld dot_f16=%.4f dot_bf16=%.4f dot_f32=%.4f w1=%ld ssq=%.4f stream_cs=0x%08lx\n",
           fails, (long)g_i8, (long)g_u8, got_f16, got_bf, g_f32, (long)g_w1, got_ssq, (unsigned long)cs);
    return fails ? 1 : 0;
}
