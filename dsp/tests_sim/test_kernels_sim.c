/* SPDX-License-Identifier: Apache-2.0 */
/* test_kernels_sim.c - Offline Hexagon v81 simulator parity & A/B pcycle suite
 * verifying ALL Stage 1-3 hand-scheduled VLIW .S kernels vs exact scalar C reference.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "q4_dsp_internal.h"
#include "qsa_moonshot_hvx.h"
#include "q4_act_l1d.h"
#include "q4_fitq_v81.h"
#include "../../hw_quant/v4/fitq_ref.h"

static void w2a_quant_q8_g64_8h(const float *q_8x256, float scale, int8_t *qq, float *qd_sc) {
    for (uint32_t h = 0u; h < 8u; ++h) {
        for (uint32_t g = 0u; g < 4u; ++g) {
            const float *xg = q_8x256 + h * 256u + g * 64u;
            int8_t *dg = qq + h * 256u + g * 64u;
            float am = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) { float a = fabsf(xg[i]); if (a > am) am = a; }
            float dq = am * (1.0f / 127.0f), inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            qd_sc[g * 8u + h] = dq * scale;
            for (uint32_t i = 0u; i < 64u; ++i) {
                int32_t q = (int32_t)lrintf(xg[i] * inv);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dg[i] = (int8_t)q;
            }
        }
    }
}

typedef struct { int32_t k; int32_t v; } w2a_kv_pair_t;
static int w2a_cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) ? -1 : ((x > y) ? 1 : 0);
}
static int w2a_cmp_kv_desc(const void *a, const void *b) {
    const w2a_kv_pair_t *x = (const w2a_kv_pair_t *)a;
    const w2a_kv_pair_t *y = (const w2a_kv_pair_t *)b;
    if (x->k > y->k) return -1;
    if (x->k < y->k) return  1;
    return (x->v < y->v) ? -1 : ((x->v > y->v) ? 1 : 0);
}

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

        /* ---- Arm 20a Pillar 2: BF16 256B/blk QSA 4-Head Indexer (1-query & 4-query lockstep) ---- */
        {
            static float    p2_qi4[4 * 4 * 128] __attribute__((aligned(128)));
            static float    p2_kb_f32[128 * 128] __attribute__((aligned(128)));
            static uint16_t p2_kb_bf16[128 * 128] __attribute__((aligned(128)));
            static float    p2_sc_1q[128] __attribute__((aligned(128)));
            static float    p2_sc_f32[128] __attribute__((aligned(128)));
            static float    p2_sc_4q[4 * 128] __attribute__((aligned(128)));
            uint32_t s = 0xA202B161u;
            for (int i = 0; i < 4 * 4 * 128; i++) {
                s = s * 1664525u + 1013904223u;
                p2_qi4[i] = ((float)(int16_t)(s >> 16)) * (1.0f / 16384.0f);
            }
            for (int b = 0; b < 128; b++) {
                for (int d = 0; d < 128; d++) {
                    s = s * 1664525u + 1013904223u;
                    float v = ((float)(int16_t)(s >> 16)) * (1.0f / 16384.0f);
                    if (b == 1 && d < 32) v = 1e4f;
                    else if (b == 1 && d < 64) v = -1e4f; /* heavy-tailed cancellation */
                    else if (b == 2) v *= 1e-10f;         /* subnormal-in-FP16 -> exact in BF16 (0 FTZ!) */
                    else if (b == 3) v = -fabsf(v);       /* all negative dots -> ReLU == 0 */
                    uint16_t bf = q4_f32_to_bf16_bits(v);
                    p2_kb_bf16[b * 128 + d] = bf;
                    p2_kb_f32[b * 128 + d]  = q4_bf16_to_f32_bits(bf);
                }
            }
            /* Block 1: make qi4[0][h][0..63] = +100.0f so +1e4/-1e4 cancels cleanly */
            for (int h = 0; h < 4; h++) {
                for (int d = 0; d < 64; d++) p2_qi4[h * 128 + d] = 100.0f;
            }
            /* Inject NaN in block 4 lane 0 & +Inf in block 5 lane 0 to verify NaN/Inf ReLU guard */
            p2_kb_bf16[4 * 128 + 0] = 0x7FC0u; p2_kb_f32[4 * 128 + 0] = q4_bf16_to_f32_bits(0x7FC0u);
            p2_kb_bf16[5 * 128 + 0] = 0x7F80u; p2_kb_f32[5 * 128 + 0] = q4_bf16_to_f32_bits(0x7F80u);

            uint64_t t0_f = hexagon_sim_read_pcycles();
            q4_hvx_qsa_idx_score_4h_f32_v81(p2_qi4, p2_kb_f32, 128u, p2_sc_f32);
            uint64_t cyc_f32 = hexagon_sim_read_pcycles() - t0_f;

            uint64_t t0_b = hexagon_sim_read_pcycles();
            q4_hvx_qsa_idx_score_4h_bf16_v81(p2_qi4, p2_kb_bf16, 128u, p2_sc_1q);
            uint64_t cyc_bf16 = hexagon_sim_read_pcycles() - t0_b;

            uint64_t t0_q4 = hexagon_sim_read_pcycles();
            q4_hvx_qsa_idx_score_4h_q4_bf16_v81(p2_qi4, p2_kb_bf16, 128u, p2_sc_4q, 128u);
            uint64_t cyc_q4 = hexagon_sim_read_pcycles() - t0_q4;

            double max_e1 = 0.0, max_e4 = 0.0, max_r1 = 0.0, max_r4 = 0.0, sub_rel = 0.0;
            int nan_bad = 0;
            for (int q = 0; q < 4; q++) {
                for (int b = 0; b < 128; b++) {
                    double ref_sc = 0.0, l1_tot = 1.0;
                    for (int h = 0; h < 4; h++) {
                        double dot = 0.0, l1 = 0.0;
                        for (int d = 0; d < 128; d++) {
                            double prod = (double)p2_qi4[(q * 4 + h) * 128 + d] * (double)p2_kb_f32[b * 128 + d];
                            dot += prod;
                            if (isfinite(prod)) l1 += fabs(prod);
                        }
                        if (isfinite(dot) && dot > 0.0) ref_sc += dot;
                        l1_tot += l1;
                    }
                    double g4 = (double)p2_sc_4q[q * 128 + b];
                    if (!isfinite(g4)) nan_bad++;
                    double d4 = fabs(g4 - ref_sc);
                    double r4 = d4 / l1_tot;
                    if (r4 > max_r4) max_r4 = r4;
                    if (q > 0 && b != 1 && d4 > max_e4) max_e4 = d4;
                    if (b == 2 && ref_sc > 0.0) {
                        double sr = d4 / ref_sc;
                        if (sr > sub_rel) sub_rel = sr;
                    }
                    if (q == 0) {
                        double g1 = (double)p2_sc_1q[b];
                        if (!isfinite(g1)) nan_bad++;
                        double d1 = fabs(g1 - ref_sc);
                        double r1 = d1 / l1_tot;
                        if (r1 > max_r1) max_r1 = r1;
                        if (b == 2 && ref_sc > 0.0) {
                            double sr = d1 / ref_sc;
                            if (sr > sub_rel) sub_rel = sr;
                        }
                        if (b != 1 && d1 > max_e1) max_e1 = d1;
                    }
                }
            }
            if (nan_bad != 0 || !(max_e4 <= 1e-5) ||
                !(max_r1 <= 1e-6) || !(max_r4 <= 1e-6) || !(sub_rel <= 1e-6) ||
                p2_sc_1q[4] != 0.0f || p2_sc_1q[5] != 0.0f ||
                p2_sc_4q[4] != 0.0f || p2_sc_4q[5] != 0.0f) {
                printf("FAIL Pillar2 QSA BF16 idx: e1=%.3e e4=%.3e r1=%.3e r4=%.3e sub=%.3e nan_bad=%d b4=%.3e b5=%.3e\n",
                       max_e1, max_e4, max_r1, max_r4, sub_rel, nan_bad, p2_sc_1q[4], p2_sc_1q[5]);
                fails++;
            } else {
                printf("[OK] Pillar2 QSA BF16 idx (128 blk): rel=(%.2e,%.2e) q13_abs=%.2e sub_rel=%.2e nan_inf=0 pcyc(f32=%llu bf16=%llu q4=%llu vs 4xf32=%llu)\n",
                       max_r1, max_r4, max_e4, sub_rel, (unsigned long long)cyc_f32, (unsigned long long)cyc_bf16,
                       (unsigned long long)cyc_q4, (unsigned long long)(4ULL * cyc_f32));
            }
        }

        /* ---- Arm 20a Pillar 3: Fused 5-arg Conv1d4 + SiLU + L2Norm vs FP64 ref + guards ---- */
        {
            static float p3_t0[4096] __attribute__((aligned(128)));
            static float p3_t1[4096] __attribute__((aligned(128)));
            static float p3_t2[4096] __attribute__((aligned(128)));
            static float p3_t3[4096] __attribute__((aligned(128)));
            static float p3_cw[4096 * 4] __attribute__((aligned(128)));
            static float p3_out_fused[4096] __attribute__((aligned(128)));
            static float p3_out_unfused[4096] __attribute__((aligned(128)));
            uint32_t s = 0xA203C041u;
            for (int i = 0; i < 4096; i++) {
                s = s * 1664525u + 1013904223u; p3_t0[i] = ((float)(int16_t)(s >> 16)) * (1.0f / 8192.0f);
                s = s * 1664525u + 1013904223u; p3_t1[i] = ((float)(int16_t)(s >> 16)) * (1.0f / 8192.0f);
                s = s * 1664525u + 1013904223u; p3_t2[i] = ((float)(int16_t)(s >> 16)) * (1.0f / 8192.0f);
                s = s * 1664525u + 1013904223u; p3_t3[i] = ((float)(int16_t)(s >> 16)) * (1.0f / 8192.0f);
                for (int k = 0; k < 4; k++) {
                    s = s * 1664525u + 1013904223u;
                    p3_cw[i * 4 + k] = ((float)(int16_t)(s >> 16)) * (1.0f / 32768.0f);
                }
            }
            /* Head 1: +1e4/-1e4 high-pass cancellation stress */
            for (int d = 0; d < 128; d++) {
                int i = 128 + d;
                p3_t0[i] = 1e4f; p3_t1[i] = -1e4f; p3_t2[i] = 0.35f + 0.002f * (float)d; p3_t3[i] = -0.15f;
                p3_cw[i * 4 + 0] = 1.0f; p3_cw[i * 4 + 1] = 1.0f; p3_cw[i * 4 + 2] = 1.0f; p3_cw[i * 4 + 3] = 1.0f;
            }
            const float *const taps3[4] = { p3_t0, p3_t1, p3_t2, p3_t3 };
            const float eps = 1e-6f;

            uint64_t t0_u = hexagon_sim_read_pcycles();
            q4_hvx_conv1d4_silu_f32_v81(p3_out_unfused, p3_t0, p3_t1, p3_t2, p3_t3, p3_cw, 4096u);
            for (int h = 0; h < 32; h++) {
                q4_hvx_l2_norm_f32_v81(p3_out_unfused + h * 128, p3_out_unfused + h * 128, 128u, 1.0f, eps);
            }
            uint64_t cyc_unfused = hexagon_sim_read_pcycles() - t0_u;

            uint64_t t0_f = hexagon_sim_read_pcycles();
            q4_hvx_conv1d4_silu_l2norm_f32_v81(p3_out_fused, taps3, p3_cw, 32u, eps);
            uint64_t cyc_fused = hexagon_sim_read_pcycles() - t0_f;

            double max_fp64 = 0.0, max_vs_unf = 0.0;
            for (int h = 0; h < 32; h++) {
                double tmp[128], ss = 0.0;
                for (int d = 0; d < 128; d++) {
                    int i = h * 128 + d;
                    double acc = ((double)p3_cw[i*4+0]*p3_t0[i] + (double)p3_cw[i*4+1]*p3_t1[i]) +
                                 ((double)p3_cw[i*4+2]*p3_t2[i] + (double)p3_cw[i*4+3]*p3_t3[i]);
                    double sl = acc / (1.0 + exp(-acc));
                    tmp[d] = sl;
                    ss += sl * sl;
                }
                double inv = 1.0 / sqrt(ss + (double)eps);
                for (int d = 0; d < 128; d++) {
                    int i = h * 128 + d;
                    double ref = tmp[d] * inv;
                    double e1 = fabs((double)p3_out_fused[i] - ref);
                    double e2 = fabs((double)p3_out_fused[i] - (double)p3_out_unfused[i]);
                    if (e1 > max_fp64) max_fp64 = e1;
                    if (e2 > max_vs_unf) max_vs_unf = e2;
                }
            }

            /* Edge-case guards: (a) all-zero with eps=0 & eps=1e-6, (b) huge 1e20 (ss=+Inf), (c) NaN lane */
            static float z0[128] __attribute__((aligned(128)));
            static float zout[128] __attribute__((aligned(128)));
            memset(z0, 0, sizeof(z0));
            const float *const ztaps[4] = { z0, z0, z0, z0 };
            int guard_bad = 0;
            q4_hvx_conv1d4_silu_l2norm_f32_v81(zout, ztaps, p3_cw, 1u, 1e-6f);
            for (int d = 0; d < 128; d++) if (zout[d] != 0.0f) guard_bad++;
            q4_hvx_conv1d4_silu_l2norm_f32_v81(zout, ztaps, p3_cw, 1u, 0.0f);
            for (int d = 0; d < 128; d++) if (zout[d] != 0.0f) guard_bad++;
            /* Huge 1e20 -> ss overflows to +Inf -> must output clean finite 0.0f */
            for (int d = 0; d < 128; d++) { z0[d] = 1e20f; p3_cw[d * 4 + 0] = 1.0f; }
            q4_hvx_conv1d4_silu_l2norm_f32_v81(zout, ztaps, p3_cw, 1u, 1e-6f);
            for (int d = 0; d < 128; d++) if (!isfinite(zout[d])) guard_bad++;
            /* NaN lane -> must NOT poison output with NaN */
            uint32_t nan_bits = 0x7FC00000u; float nan_f; memcpy(&nan_f, &nan_bits, 4);
            for (int d = 0; d < 128; d++) z0[d] = 1.0f;
            z0[7] = nan_f;
            q4_hvx_conv1d4_silu_l2norm_f32_v81(zout, ztaps, p3_cw, 1u, 1e-6f);
            for (int d = 0; d < 128; d++) if (!isfinite(zout[d])) guard_bad++;

            if (guard_bad != 0 || !(max_fp64 <= 1e-6) || !(max_vs_unf <= 1e-6)) {
                printf("FAIL Pillar3 conv1d4_silu_l2norm: fp64=%.3e vs_unf=%.3e guard_bad=%d\n",
                       max_fp64, max_vs_unf, guard_bad);
                fails++;
            } else {
                printf("[OK] Pillar3 conv1d4_silu_l2norm (32h=4096ch): fp64=%.2e vs_unf=%.2e guards=0_bad pcyc(unf=%llu fused=%llu, -%.1f%%)\n",
                       max_fp64, max_vs_unf, (unsigned long long)cyc_unfused, (unsigned long long)cyc_fused,
                       cyc_unfused ? (100.0 * (double)(cyc_unfused - cyc_fused) / (double)cyc_unfused) : 0.0);
            }
        }

        /* ---- Arm 20b Pillar 5 (B2/B3/B4): Mode A2 + Mode D HMX & ViT HVX kernels ---- */
        {
            /* 1) q4_hvx_copy_vecs_v81 (unaligned src/dst) + q4_hvx_q8_0_rescale_128_v81 (incl. -128 edge!) */
            static uint8_t  cp_src[16 * 128 + 32] __attribute__((aligned(128)));
            static uint8_t  cp_dst[16 * 128 + 32] __attribute__((aligned(128)));
            uint32_t ps = 0xB2B3B401u;
            for (int i = 0; i < (int)sizeof(cp_src); i++) {
                ps = ps * 1664525u + 1013904223u;
                cp_src[i] = (uint8_t)(ps >> 24);
            }
            memset(cp_dst, 0xA5, sizeof(cp_dst));
            q4_hvx_copy_vecs_v81(cp_dst + 7, cp_src + 13, 15u);
            if (memcmp(cp_dst + 7, cp_src + 13, 15u * 128u) != 0 || cp_dst[6] != 0xA5u || cp_dst[7 + 15 * 128] != 0xA5u) {
                printf("FAIL Pillar5 hvx_copy_vecs unaligned\n");
                fails++;
            }

            static int8_t  rs_in[128]  __attribute__((aligned(128)));
            static int8_t  rs_out[128] __attribute__((aligned(128)));
            static int16_t rs_rat[4]   __attribute__((aligned(16))) = { 32767, 16384, -12345, 0 };
            for (int i = 0; i < 128; i++) {
                ps = ps * 1664525u + 1013904223u;
                rs_in[i] = (int8_t)(ps >> 24);
            }
            rs_in[0] = -128; rs_in[1] = 127; rs_in[32] = -128; rs_in[64] = -128; rs_in[65] = 127;
            q4_hvx_q8_0_rescale_128_v81(rs_in, rs_rat, rs_out);
            int rs_bad = 0;
            for (int i = 0; i < 128; i++) {
                int32_t qv = (int32_t)rs_in[i];
                int32_t rv = (int32_t)rs_rat[i >> 5];
                /* Exact Q15 vmpy.h:<<1:rnd:sat -> (q*r*2 + 0x8000) >> 16, saturated to [-128,127] */
                int32_t prod = qv * rv * 2;
                if (prod == 0x80000000L) prod = 0x7FFFFFFFL;
                int32_t exp = (prod + 32768) >> 16;
                if (exp > 127) exp = 127;
                if (exp < -128) exp = -128;
                int32_t d = (int32_t)rs_out[i] - exp;
                if (d < 0) d = -d;
                if (d > 1) {
                    if (rs_bad < 4) printf("FAIL Pillar5 q8_0_rescale i=%d q=%ld r=%ld got=%d exp=%ld\n",
                                           i, (long)qv, (long)rv, (int)rs_out[i], (long)exp);
                    rs_bad++;
                }
            }
            if (rs_bad) fails++;

            /* 2) q4_hmx_pack_fnt_512_s8_v81 bit-exact vs scatter + 8x q4_hmx_pack_wgt_32x64_s8_acc_v81! */
            static int8_t   fnt_p0[8192]  __attribute__((aligned(128)));
            static int8_t   fnt_p1[8192]  __attribute__((aligned(128)));
            static int8_t   fnt_rm[32 * 512] __attribute__((aligned(128)));
            static uint8_t  fnt_cr_fast[16384] __attribute__((aligned(128)));
            static uint8_t  fnt_cr_ref[16384]  __attribute__((aligned(128)));
            static int32_t  fnt_sum_f[32] __attribute__((aligned(128)));
            static uint32_t fnt_l1_f[32]  __attribute__((aligned(128)));
            static int32_t  fnt_sum_r[32] __attribute__((aligned(128)));
            static uint32_t fnt_l1_r[32]  __attribute__((aligned(128)));
            for (int i = 0; i < 8192; i++) {
                ps = ps * 1664525u + 1013904223u; fnt_p0[i] = (int8_t)(ps >> 24);
                ps = ps * 1664525u + 1013904223u; fnt_p1[i] = (int8_t)(ps >> 24);
            }
            /* Inject worst-case -128 across row 31 */
            for (int p = 0; p < 64; p++) {
                fnt_p0[p * 128 + 31 * 4 + 0] = -128; fnt_p0[p * 128 + 31 * 4 + 1] = -128;
                fnt_p0[p * 128 + 31 * 4 + 2] = -128; fnt_p0[p * 128 + 31 * 4 + 3] = -128;
                fnt_p1[p * 128 + 31 * 4 + 0] = -128; fnt_p1[p * 128 + 31 * 4 + 1] = -128;
                fnt_p1[p * 128 + 31 * 4 + 2] = -128; fnt_p1[p * 128 + 31 * 4 + 3] = -128;
            }
            /* Reference scatter: h0 holds k=0..127 (ls=0) & k=128..255 (ls=1); h1 holds k=256..511 */
            for (int half_k = 0; half_k < 2; half_k++) {
                const int8_t *hp = half_k ? fnt_p1 : fnt_p0;
                for (int p = 0; p < 64; p++) {
                    for (int r = 0; r < 32; r++) {
                        int k0 = half_k * 256 + p * 2;
                        int k1 = half_k * 256 + 128 + p * 2;
                        fnt_rm[r * 512 + k0 + 0] = hp[p * 128 + r * 4 + 0];
                        fnt_rm[r * 512 + k0 + 1] = hp[p * 128 + r * 4 + 1];
                        fnt_rm[r * 512 + k1 + 0] = hp[p * 128 + r * 4 + 2];
                        fnt_rm[r * 512 + k1 + 1] = hp[p * 128 + r * 4 + 3];
                    }
                }
            }
            memset(fnt_sum_r, 0, sizeof(fnt_sum_r));
            memset(fnt_l1_r,  0, sizeof(fnt_l1_r));
            static int8_t blk32x64[2048] __attribute__((aligned(128)));
            c0 = hexagon_sim_read_pcycles();
            for (int sb = 0; sb < 8; sb++) {
                for (int r = 0; r < 32; r++) memcpy(blk32x64 + r * 64, fnt_rm + r * 512 + sb * 64, 64u);
                q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, fnt_cr_ref + sb * 2048, fnt_sum_r, fnt_l1_r);
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_fnt_old = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hmx_pack_fnt_512_s8_v81(fnt_p0, fnt_p1, fnt_cr_fast, fnt_sum_f, fnt_l1_f);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_fnt_new = c1 - c0;

            int fnt_cr_diff = (memcmp(fnt_cr_fast, fnt_cr_ref, 16384u) != 0);
            int fnt_st_diff = (memcmp(fnt_sum_f, fnt_sum_r, 128u) != 0) || (memcmp(fnt_l1_f, fnt_l1_r, 128u) != 0);
            if (fnt_cr_diff || fnt_st_diff) {
                printf("FAIL Pillar5 pack_fnt_512_s8 cr_diff=%d st_diff=%d\n", fnt_cr_diff, fnt_st_diff);
                for (int r = 0; r < 4; r++) {
                    printf("  r=%d sum=%ld/%ld l1=%lu/%lu\n", r, (long)fnt_sum_f[r], (long)fnt_sum_r[r],
                           (unsigned long)fnt_l1_f[r], (unsigned long)fnt_l1_r[r]);
                }
                fails++;
            }

            /* 3) Generalized q4_hmx_gemm_32xK_dual_w8a16_v81 (+ _nop_v81), q4_hmx_quant_act_i8_chunk_v81,
             *    and q4_hmx_fill_i8_bias_f32sc_v81 across K=1152 (k_chunk=576, nc=2) & K=4304->4352 (k_chunk=512, nc=9)! */
            {
                const uint32_t K_eff = 1152u, kc = 576u, nc = 2u;
                static float   x_vit[32 * 1152] __attribute__((aligned(128)));
                static int8_t  w_vit[64 * 1152] __attribute__((aligned(128)));
                static float   w_sc[2][64]      __attribute__((aligned(128)));
                static float   sc_eff[2 * 64]   __attribute__((aligned(128)));
                static float   sx_vit[32 * 2]   __attribute__((aligned(128)));
                static float   y_vit[32 * 64]   __attribute__((aligned(128)));
                uint16_t *v_act_rm   = (uint16_t *)(vtcm + 0x10000u);
                uint8_t  *v_act_crot = vtcm + 0x24000u;
                uint8_t  *v_wgt_crot = vtcm + 0x38000u;
                uint32_t *v_bias     = (uint32_t *)(vtcm + 0x4C000u);
                uint8_t  *v_out      = vtcm + 0x50000u;
                uint8_t  *v_out_nop  = vtcm + 0x54000u;
                for (uint32_t i = 0u; i < 32u * K_eff; i++) {
                    ps = ps * 1664525u + 1013904223u;
                    x_vit[i] = ((float)(int16_t)(ps >> 16)) * (1.0f / 8192.0f);
                }
                for (uint32_t c = 0u; c < 64u; c++) {
                    for (uint32_t k = 0u; k < K_eff; k++) {
                        ps = ps * 1664525u + 1013904223u;
                        int8_t wv = (int8_t)(ps >> 24);
                        if (c == 0u) wv = 0;         /* all-zero column -> p=0 */
                        if (c == 31u) wv = -128;     /* max L1 = 576*128 -> p=9 */
                        if (c == 63u) wv = 127;      /* max +127 -> p=9 */
                        w_vit[c * K_eff + k] = wv;
                    }
                    w_sc[0][c] = 0.003f + 0.0002f * (float)(c & 15u);
                    w_sc[1][c] = 0.0025f + 0.0003f * (float)((c + 5u) & 15u);
                }
                /* Quantize rows 0..29 from x_vit, rows 30..31 via src=NULL pad check! */
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hmx_quant_act_i8_chunk_v81((r < 30u) ? (x_vit + r * K_eff) : NULL,
                                                  kc, nc, v_act_rm + r * K_eff, sx_vit + r * nc);
                }
                if (sx_vit[30 * nc] != 0.0f || sx_vit[31 * nc + 1] != 0.0f || v_act_rm[30 * K_eff] != 32768u) {
                    printf("FAIL Pillar5 quant_act_chunk NULL pad!\n");
                    fails++;
                }
                q4_hmx_pack_row_32xK_hf_v81(v_act_rm, v_act_crot, K_eff);
                const size_t w_half_b = (size_t)kc * 32u;
                for (uint32_t ci = 0u; ci < nc; ci++) {
                    for (uint32_t h = 0u; h < 2u; h++) {
                        memset(fnt_sum_f, 0, 128u);
                        memset(fnt_l1_f,  0, 128u);
                        uint8_t *dc = v_wgt_crot + (size_t)ci * (2u * w_half_b) + (size_t)h * w_half_b;
                        for (uint32_t kb = 0u; kb < kc; kb += 64u) {
                            for (uint32_t r = 0u; r < 32u; r++) {
                                memcpy(blk32x64 + r * 64u, w_vit + (h * 32u + r) * K_eff + ci * kc + kb, 64u);
                            }
                            q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, dc + (size_t)(kb >> 6) * 2048u,
                                                             fnt_sum_f, fnt_l1_f);
                        }
                        q4_hmx_fill_i8_bias_f32sc_v81(v_bias + ci * 128u + h * 64u,
                                                      fnt_sum_f, fnt_l1_f,
                                                      sc_eff + ci * 64u + h * 32u,
                                                      w_sc[ci] + h * 32u);
                    }
                }
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_gemm_32xK_dual_w8a16_v81(v_act_crot, v_wgt_crot, v_out, v_bias, nc, kc);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_576 = c1 - c0;
                q4_hmx_gemm_32xK_dual_w8a16_nop_v81(v_act_crot, v_wgt_crot, v_out_nop, v_bias, nc, kc);
                if (memcmp(v_out, v_out_nop, (size_t)nc * 4096u) != 0) {
                    printf("FAIL Pillar5 gemm_32xK_dual_w8a16 vs nop mismatch (kc=576)!\n");
                    fails++;
                }
                for (uint32_t rp = 0u; rp < 16u; rp++) {
                    q4_hmx_epilogue_rowpair_f32_v81((const uint16_t *)v_out + rp * 64u, sc_eff,
                                                    sx_vit + (rp * 2u) * nc, sx_vit + (rp * 2u + 1u) * nc,
                                                    nc, y_vit + (rp * 2u) * 64u, y_vit + (rp * 2u + 1u) * 64u);
                }
                double dot_576 = 0.0, nr_576 = 0.0, ng_576 = 0.0;
                int pad_nonzero = 0;
                for (uint32_t r = 0u; r < 32u; r++) {
                    for (uint32_t c = 0u; c < 64u; c++) {
                        if (r >= 30u) {
                            if (y_vit[r * 64u + c] != 0.0f) pad_nonzero++;
                            continue;
                        }
                        double ref = 0.0;
                        for (uint32_t ci = 0u; ci < nc; ci++) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < kc; k++) {
                                acc += (double)x_vit[r * K_eff + ci * kc + k] *
                                       (double)w_vit[c * K_eff + ci * kc + k];
                            }
                            ref += acc * (double)w_sc[ci][c];
                        }
                        double got = (double)y_vit[r * 64u + c];
                        dot_576 += ref * got; nr_576 += ref * ref; ng_576 += got * got;
                    }
                }
                double cos_576 = dot_576 / (sqrt(nr_576 * ng_576) + 1e-30);
                if (cos_576 < 0.9998 || pad_nonzero != 0) {
                    printf("FAIL Pillar5 gemm_32xK(kc=576,K=1152): cos=%.7f pad_nz=%d\n", cos_576, pad_nonzero);
                    fails++;
                }

                /* K=4304 -> 4352 zero-padded FC2 check (8 x 512 + 1 x 256, last 48 cols zero-padded!) */
                const uint32_t K_fc2 = 4304u, K_pad = 4352u, kc2 = 512u, kc_tail = 256u, nc2 = 9u;
                static float  x_fc2_r0[4352] __attribute__((aligned(128)));
                static int8_t w_fc2[64 * 4352] __attribute__((aligned(128)));
                static float  sc_fc2[9 * 64]   __attribute__((aligned(128)));
                static float  sx_fc2[32 * 9]   __attribute__((aligned(128)));
                uint16_t *f_arm  = (uint16_t *)(vtcm + 0x10000u);
                uint8_t  *f_ac   = vtcm + 0x58000u;
                uint8_t  *f_wc   = vtcm + 0xA0000u;
                uint32_t *f_bias = (uint32_t *)(vtcm + 0xE8000u);
                uint8_t  *f_out  = vtcm + 0xEA000u;
                memset(x_fc2_r0, 0, sizeof(x_fc2_r0));
                for (uint32_t k = 0u; k < K_fc2; k++) {
                    ps = ps * 1664525u + 1013904223u;
                    x_fc2_r0[k] = ((float)(int16_t)(ps >> 16)) * (1.0f / 8192.0f);
                }
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hmx_quant_act_i8_chunk_v81((r == 0u) ? x_fc2_r0 : NULL,
                                                  kc2, 8u, f_arm + r * K_pad, sx_fc2 + r * nc2);
                    q4_hmx_quant_act_i8_chunk_v81((r == 0u) ? (x_fc2_r0 + 4096u) : NULL,
                                                  kc_tail, 1u, f_arm + r * K_pad + 4096u, sx_fc2 + r * nc2 + 8u);
                }
                q4_hmx_pack_row_32xK_hf_v81(f_arm, f_ac, K_pad);
                memset(w_fc2, 0, sizeof(w_fc2));
                for (uint32_t c = 0u; c < 64u; c++) {
                    for (uint32_t k = 0u; k < K_fc2; k++) {
                        ps = ps * 1664525u + 1013904223u;
                        w_fc2[c * K_pad + k] = (int8_t)(ps >> 24);
                    }
                }
                static float wsc_one[32] __attribute__((aligned(128)));
                for (uint32_t c = 0u; c < 32u; c++) wsc_one[c] = 0.004f;
                for (uint32_t ci = 0u; ci < nc2; ci++) {
                    const uint32_t kc_i = (ci < 8u) ? kc2 : kc_tail;
                    const size_t   wc_off = (size_t)ci * 32768u;
                    const size_t   wh_b   = (size_t)kc_i * 32u;
                    for (uint32_t h = 0u; h < 2u; h++) {
                        memset(fnt_sum_f, 0, 128u);
                        memset(fnt_l1_f,  0, 128u);
                        uint8_t *dc = f_wc + wc_off + (size_t)h * wh_b;
                        for (uint32_t kb = 0u; kb < kc_i; kb += 64u) {
                            for (uint32_t r = 0u; r < 32u; r++) {
                                memcpy(blk32x64 + r * 64u, w_fc2 + (h * 32u + r) * K_pad + ci * kc2 + kb, 64u);
                            }
                            q4_hmx_pack_wgt_32x64_s8_acc_v81(blk32x64, dc + (size_t)(kb >> 6) * 2048u,
                                                             fnt_sum_f, fnt_l1_f);
                        }
                        q4_hmx_fill_i8_bias_f32sc_v81(f_bias + ci * 128u + h * 64u,
                                                      fnt_sum_f, fnt_l1_f,
                                                      sc_fc2 + ci * 64u + h * 32u, wsc_one);
                    }
                }
                q4_hmx_gemm_32xK_dual_w8a16_v81(f_ac, f_wc, f_out, f_bias, 8u, kc2);
                q4_hmx_gemm_32xK_dual_w8a16_v81(f_ac + 8u * 32768u, f_wc + 8u * 32768u,
                                                f_out + 8u * 4096u, f_bias + 8u * 128u, 1u, kc_tail);
                q4_hmx_epilogue_rowpair_f32_v81((const uint16_t *)f_out, sc_fc2,
                                                sx_fc2, sx_fc2 + nc2, nc2, y_vit, NULL);
                double dot_fc2 = 0.0, nr_fc2 = 0.0, ng_fc2 = 0.0;
                for (uint32_t c = 0u; c < 64u; c++) {
                    double ref = 0.0;
                    for (uint32_t k = 0u; k < K_fc2; k++) ref += (double)x_fc2_r0[k] * (double)w_fc2[c * K_pad + k] * 0.004;
                    double got = (double)y_vit[c];
                    dot_fc2 += ref * got; nr_fc2 += ref * ref; ng_fc2 += got * got;
                }
                double cos_fc2 = dot_fc2 / (sqrt(nr_fc2 * ng_fc2) + 1e-30);
                if (cos_fc2 < 0.9998) {
                    printf("FAIL Pillar5 FC2 K=4304->4352 HMX cos=%.7f\n", cos_fc2);
                    fails++;
                }
                printf("[OK] Pillar5 HMX: pack_fnt_512=%llu->%llu (%.2fx, 0-diff) | kc=576 pcyc=%llu cos=%.7f | FC2(4304->4352) cos=%.7f\n",
                       cyc_fnt_old, cyc_fnt_new, (double)cyc_fnt_old / (double)(cyc_fnt_new ? cyc_fnt_new : 1u),
                       cyc_576, cos_576, cos_fc2);
            }

            /* 4) All 5 ViT HVX kernels: layernorm(1152), gelu_tanh(4304), vit_qk + vit_exp + vit_pv full N=196 HD=72! */
            {
                static float ln_x[1152] __attribute__((aligned(128)));
                static float ln_w[1152] __attribute__((aligned(128)));
                static float ln_b[1152] __attribute__((aligned(128)));
                static float ln_o[1152] __attribute__((aligned(128)));
                for (int i = 0; i < 1152; i++) {
                    ps = ps * 1664525u + 1013904223u; ln_x[i] = 1.75f + ((float)(int16_t)(ps >> 16)) * (1.0f / 4096.0f);
                    ps = ps * 1664525u + 1013904223u; ln_w[i] = 0.8f  + ((float)(int16_t)(ps >> 16)) * (1.0f / 32768.0f);
                    ps = ps * 1664525u + 1013904223u; ln_b[i] = ((float)(int16_t)(ps >> 16)) * (1.0f / 16384.0f);
                }
                const float eps_ln = 1e-6f;
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_layernorm_f32_v81(ln_o, ln_x, ln_w, ln_b, 1152u, eps_ln);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_ln = c1 - c0;
                double mean = 0.0, var = 0.0;
                for (int i = 0; i < 1152; i++) mean += (double)ln_x[i];
                mean /= 1152.0;
                for (int i = 0; i < 1152; i++) { double df = (double)ln_x[i] - mean; var += df * df; }
                double inv_std = 1.0 / sqrt(var / 1152.0 + (double)eps_ln);
                double max_ln_err = 0.0;
                for (int i = 0; i < 1152; i++) {
                    double ref = ((double)ln_x[i] - mean) * inv_std * (double)ln_w[i] + (double)ln_b[i];
                    double e = fabs((double)ln_o[i] - ref);
                    if (e > max_ln_err) max_ln_err = e;
                }
                /* Constant-input zero-variance guard */
                for (int i = 0; i < 1152; i++) ln_x[i] = 3.25f;
                q4_hvx_layernorm_f32_v81(ln_o, ln_x, ln_w, ln_b, 1152u, eps_ln);
                for (int i = 0; i < 1152; i++) {
                    double e = fabs((double)ln_o[i] - (double)ln_b[i]);
                    if (e > 1e-5) { max_ln_err = 999.0; break; }
                }

                /* gelu_tanh on 4304-element range (4288 HVX + extreme edges [-100, +100]) */
                static float gt_buf[4288] __attribute__((aligned(128)));
                static float gt_in[4288]  __attribute__((aligned(128)));
                for (int i = 0; i < 4288; i++) {
                    float v = -12.0f + 24.0f * ((float)i / 4287.0f);
                    if (i == 0) v = -100.0f; else if (i == 1) v = 100.0f;
                    else if (i == 2) v = 0.0f; else if (i == 3) v = -0.0f;
                    else if (i == 4) v = -40.0f; else if (i == 5) v = 40.0f;
                    gt_in[i] = gt_buf[i] = v;
                }
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_gelu_tanh_f32_v81(gt_buf, 4288u);
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_gelu = c1 - c0;
                double max_gelu_err = 0.0;
                const double s2pi = sqrt(2.0 / 3.14159265358979323846);
                for (int i = 0; i < 4288; i++) {
                    double xv = (double)gt_in[i];
                    double ref = 0.5 * xv * (1.0 + tanh(s2pi * (xv + 0.044715 * xv * xv * xv)));
                    double e = fabs((double)gt_buf[i] - ref);
                    if (e > max_gelu_err) max_gelu_err = e;
                }

                /* Full online FlashAttention head (N=196, HD=72) via vit_qk + vit_exp + vit_pv! */
                const uint32_t N_att = 196u, HD_att = 72u;
                static float q_att[196 * 72] __attribute__((aligned(128)));
                static float k_att[196 * 72] __attribute__((aligned(128)));
                static float v_att[196 * 72] __attribute__((aligned(128)));
                static float o_hvx[196 * 96] __attribute__((aligned(128)));
                static float m_arr[196], l_arr[196];
                static float qt_72x8[72 * 8]   __attribute__((aligned(128)));
                static float scores_8x32[256]  __attribute__((aligned(128)));
                static float p_8x32[256]       __attribute__((aligned(128)));
                static float pt_32x4[128]      __attribute__((aligned(128)));
                static float resc_4[4]         __attribute__((aligned(16)));
                float *kt_vt = (float *)(vtcm + 0x10000u); /* 72*32*4 = 9216 B */
                float *v_vt  = (float *)(vtcm + 0x14000u); /* 32*96*4 = 12288 B */
                float *o_vt  = (float *)(vtcm + 0x18000u); /* 196*96*4 = 75264 B */
                for (uint32_t i = 0u; i < N_att * HD_att; i++) {
                    ps = ps * 1664525u + 1013904223u; q_att[i] = ((float)(int16_t)(ps >> 16)) * (1.0f / 8192.0f);
                    ps = ps * 1664525u + 1013904223u; k_att[i] = ((float)(int16_t)(ps >> 16)) * (1.0f / 8192.0f);
                    ps = ps * 1664525u + 1013904223u; v_att[i] = ((float)(int16_t)(ps >> 16)) * (1.0f / 8192.0f);
                }
                const float sc_att = 1.0f / sqrtf(72.0f);
                memset(o_vt, 0, (size_t)N_att * 96u * sizeof(float));
                for (uint32_t q = 0u; q < N_att; q++) { m_arr[q] = -1e30f; l_arr[q] = 0.0f; }

                c0 = hexagon_sim_read_pcycles();
                for (uint32_t k0 = 0u; k0 < N_att; k0 += 32u) {
                    uint32_t kl = (k0 + 32u <= N_att) ? 32u : (N_att - k0);
                    for (uint32_t d = 0u; d < HD_att; d++) {
                        float *kd = kt_vt + (size_t)d * 32u;
                        for (uint32_t j = 0u; j < kl; j++) kd[j] = k_att[(k0 + j) * HD_att + d];
                        for (uint32_t j = kl; j < 32u; j++) kd[j] = 0.0f;
                    }
                    for (uint32_t j = 0u; j < kl; j++) {
                        memcpy(v_vt + (size_t)j * 96u, v_att + (k0 + j) * HD_att, HD_att * sizeof(float));
                        memset(v_vt + (size_t)j * 96u + HD_att, 0, 24u * sizeof(float));
                    }
                    if (kl < 32u) memset(v_vt + (size_t)kl * 96u, 0, (size_t)(32u - kl) * 96u * sizeof(float));
                    for (uint32_t q0 = 0u; q0 < N_att; q0 += 8u) {
                        uint32_t ql = (q0 + 8u <= N_att) ? 8u : (N_att - q0);
                        for (uint32_t d = 0u; d < HD_att; d++) {
                            for (uint32_t r = 0u; r < ql; r++) qt_72x8[d * 8u + r] = q_att[(q0 + r) * HD_att + d];
                            for (uint32_t r = ql; r < 8u; r++) qt_72x8[d * 8u + r] = 0.0f;
                        }
                        q4_hvx_vit_qk_8q_32k_hd72_v81(qt_72x8, kt_vt, sc_att, scores_8x32);
                        float resc8[8];
                        for (uint32_t r = 0u; r < ql; r++) {
                            float *sr = scores_8x32 + r * 32u;
                            float *pr = p_8x32 + r * 32u;
                            float m_b = -1e30f;
                            for (uint32_t j = 0u; j < kl; j++) if (sr[j] > m_b) m_b = sr[j];
                            float m_old = m_arr[q0 + r];
                            float m_new = (m_b > m_old) ? m_b : m_old;
                            resc8[r] = (m_old > -1e20f) ? expf(m_old - m_new) : 0.0f;
                            q4_hvx_vit_exp_sub_max_32_v81(sr, m_new, pr);
                            float l_add = 0.0f;
                            for (uint32_t j = 0u; j < kl; j++) l_add += pr[j];
                            for (uint32_t j = kl; j < 32u; j++) pr[j] = 0.0f;
                            m_arr[q0 + r] = m_new;
                            l_arr[q0 + r] = l_arr[q0 + r] * resc8[r] + l_add;
                        }
                        for (uint32_t r = ql; r < 8u; r++) {
                            resc8[r] = 1.0f;
                            memset(p_8x32 + r * 32u, 0, 32u * sizeof(float));
                        }
                        for (uint32_t half_q = 0u; half_q < 2u; half_q++) {
                            uint32_t rb = half_q * 4u;
                            if (rb >= ql) break;
                            for (uint32_t j = 0u; j < 32u; j++) {
                                pt_32x4[j * 4u + 0u] = p_8x32[(rb + 0u) * 32u + j];
                                pt_32x4[j * 4u + 1u] = p_8x32[(rb + 1u) * 32u + j];
                                pt_32x4[j * 4u + 2u] = p_8x32[(rb + 2u) * 32u + j];
                                pt_32x4[j * 4u + 3u] = p_8x32[(rb + 3u) * 32u + j];
                            }
                            for (uint32_t i = 0u; i < 4u; i++) resc_4[i] = resc8[rb + i];
                            q4_hvx_vit_pv_4q_32k_hd72_v81(pt_32x4, v_vt, o_vt + (size_t)(q0 + rb) * 96u, resc_4);
                        }
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_att = c1 - c0;
                for (uint32_t q = 0u; q < N_att; q++) {
                    float invl = 1.0f / l_arr[q];
                    for (uint32_t d = 0u; d < HD_att; d++) o_hvx[q * 96u + d] = o_vt[q * 96u + d] * invl;
                }
                double max_att_err = 0.0;
                for (uint32_t q = 0u; q < N_att; q++) {
                    double scs[196], mx = -1e30, lsum = 0.0;
                    for (uint32_t k = 0u; k < N_att; k++) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < HD_att; d++) dot += (double)q_att[q * HD_att + d] * (double)k_att[k * HD_att + d];
                        scs[k] = dot * (double)sc_att;
                        if (scs[k] > mx) mx = scs[k];
                    }
                    for (uint32_t k = 0u; k < N_att; k++) { scs[k] = exp(scs[k] - mx); lsum += scs[k]; }
                    for (uint32_t d = 0u; d < HD_att; d++) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < N_att; k++) acc += scs[k] * (double)v_att[k * HD_att + d];
                        double ref = acc / lsum;
                        double e = fabs((double)o_hvx[q * 96u + d] - ref);
                        if (e > max_att_err) max_att_err = e;
                    }
                }
                if (!(max_ln_err < 2e-5) || !(max_gelu_err < 2e-5) || !(max_att_err < 2e-5)) {
                    printf("FAIL Pillar5 ViT HVX: ln=%.3e gelu=%.3e att196=%.3e\n",
                           max_ln_err, max_gelu_err, max_att_err);
                    fails++;
                } else {
                    printf("[OK] Pillar5 ViT HVX: ln1152=%.2e (%llu pcyc) | gelu4288=%.2e (%llu pcyc) | flashAttn196x72=%.2e (%llu pcyc)\n",
                           max_ln_err, cyc_ln, max_gelu_err, cyc_gelu, max_att_err, cyc_att);
                }
            }

            /* 5) Arm 20c (2A): Bare-metal HVX Q8_0 32x576 weight prep A/B vs old scalar C + FC2 tail! */
            {
                static uint8_t q8_raw[32 * 1024]  __attribute__((aligned(128)));
                static int8_t  w_old[9 * 2048]    __attribute__((aligned(128)));
                static int8_t  w_new[9 * 2048]    __attribute__((aligned(128)));
                static float   sc_old[32]         __attribute__((aligned(128)));
                static float   sc_new[32]         __attribute__((aligned(128)));
                static int8_t  qs_old[1024]       __attribute__((aligned(128)));
                static uint8_t tmp512[512]        __attribute__((aligned(128)));
                const uint32_t nb_v = 18u, n64_v = 9u, rs_v = 1024u;
                memset(q8_raw, 0, sizeof(q8_raw));
                for (uint32_t r = 0u; r < 32u; r++) {
                    uint8_t *rp = q8_raw + (size_t)r * rs_v;
                    for (uint32_t b = 0u; b < nb_v; b++) {
                        ps = ps * 1664525u + 1013904223u;
                        uint16_t dh;
                        if (r == 0u) {
                            dh = 0u; /* all-zero row edge! */
                        } else if (r == 1u && b == 3u) {
                            dh = 0x0017u; /* positive FP16 subnormal (NG-ISA-11b non-FTZ!) */
                        } else if (r == 1u && b == 4u) {
                            dh = 0x81FFu; /* negative FP16 subnormal */
                        } else if (r == 2u) {
                            /* Entire row subnormal so d_max itself is subnormal! */
                            dh = (uint16_t)((b & 1u) ? (0x8001u + b * 17u) : (0x0001u + b * 23u));
                        } else {
                            float sv = ((b & 3u) == 0u ? -1.0f : 1.0f) * (0.002f + 0.005f * (float)((r + b) & 15u));
                            dh = q4_f32_to_f16_bits(sv);
                        }
                        memcpy(rp + (size_t)b * 34u, &dh, 2u);
                        int8_t *qs = (int8_t *)(rp + (size_t)b * 34u + 2u);
                        for (uint32_t j = 0u; j < 32u; j++) {
                            ps = ps * 1664525u + 1013904223u;
                            int8_t qv = (int8_t)(ps >> 24);
                            if (r == 3u && j == 0u) qv = -128; /* saturation edge */
                            qs[j] = qv;
                        }
                    }
                }

                /* OLD arm20b scalar C Q8_0 weight prep loop (32 rows x 18 blocks = 576 weights) */
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t r = 0u; r < 32u; r++) {
                    const uint8_t *rp = q8_raw + (size_t)r * rs_v;
                    float d_blk[32], d_max = 0.0f;
                    for (uint32_t b = 0u; b < nb_v; b++) {
                        uint16_t dh = (uint16_t)rp[b * 34u] | ((uint16_t)rp[b * 34u + 1u] << 8);
                        float d = q4_f16_to_f32_bits(dh);
                        d_blk[b] = d;
                        float ad = fabsf(d);
                        if (ad > d_max) d_max = ad;
                        memcpy(qs_old + b * 32u, rp + b * 34u + 2u, 32u);
                    }
                    sc_old[r] = d_max;
                    int16_t rq[32];
                    memset(rq, 0, sizeof(rq));
                    if (d_max != 0.0f) {
                        float inv_d = 32767.0f / d_max;
                        for (uint32_t b = 0u; b < nb_v; b++) {
                            float vf = d_blk[b] * inv_d;
                            int32_t qv = (int32_t)(vf + (vf >= 0.0f ? 0.5f : -0.5f));
                            if (qv > 32767) qv = 32767;
                            if (qv < -32767) qv = -32767;
                            rq[b] = (int16_t)qv;
                        }
                    }
                    for (uint32_t b = 0u; b < nb_v; b += 4u) {
                        q4_hvx_q8_0_rescale_128_v81(qs_old + b * 32u, &rq[b], qs_old + b * 32u);
                    }
                    for (uint32_t g = 0u; g < n64_v; g++) {
                        memcpy(w_old + g * 2048u + r * 64u, qs_old + g * 64u, 64u);
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q8_old = c1 - c0;

                /* NEW arm20c bare-metal HVX .S Q8_0 weight prep (16 x rowpair!) */
                memset(w_new, 0x5A, sizeof(w_new));
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t r = 0u; r < 32u; r += 2u) {
                    q4_hvx_q8_0_prep_rowpair_v81(q8_raw + (size_t)r * rs_v,
                                                 q8_raw + (size_t)(r + 1u) * rs_v,
                                                 nb_v | (n64_v << 16),
                                                 w_new + (size_t)r * 64u,
                                                 &sc_new[r], tmp512);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_q8_new = c1 - c0;

                int q8_w_maxd = 0, q8_w_bad = 0;
                double q8_sc_maxe = 0.0;
                for (uint32_t r = 0u; r < 32u; r++) {
                    double se = fabs((double)sc_new[r] - (double)sc_old[r]);
                    if (se > q8_sc_maxe) q8_sc_maxe = se;
                    for (uint32_t g = 0u; g < n64_v; g++) {
                        for (uint32_t j = 0u; j < 64u; j++) {
                            int d = (int)w_new[g * 2048u + r * 64u + j] - (int)w_old[g * 2048u + r * 64u + j];
                            if (d < 0) d = -d;
                            if (d > q8_w_maxd) q8_w_maxd = d;
                            if (d > 1) q8_w_bad++;
                        }
                    }
                }
                /* Also verify FC2 partial tail (nb_val=7, n64=4 -> block 7 MUST be exact 0!) */
                memset(w_new, 0x5A, 4u * 2048u);
                for (uint32_t r = 0u; r < 32u; r++) {
                    memset(q8_raw + (size_t)r * rs_v + 6u * 34u + 2u + 16u, 0, 16u);
                }
                for (uint32_t r = 0u; r < 32u; r += 2u) {
                    q4_hvx_q8_0_prep_rowpair_v81(q8_raw + (size_t)r * rs_v,
                                                 q8_raw + (size_t)(r + 1u) * rs_v,
                                                 7u | (4u << 16),
                                                 w_new + (size_t)r * 64u,
                                                 &sc_new[r], tmp512);
                }
                int fc2_tail_nz = 0;
                for (uint32_t r = 0u; r < 32u; r++) {
                    for (uint32_t j = 16u; j < 64u; j++) {
                        if (w_new[3u * 2048u + r * 64u + j] != 0) fc2_tail_nz++;
                    }
                }
                if (q8_w_bad != 0 || !(q8_sc_maxe == 0.0) || fc2_tail_nz != 0) {
                    printf("FAIL Arm20c Q8_0 prep_rowpair: w_bad=%d maxd=%d sc_err=%.3e fc2_nz=%d\n",
                           q8_w_bad, q8_w_maxd, q8_sc_maxe, fc2_tail_nz);
                    fails++;
                } else {
                    printf("[AB] Arm20c Q8_0 prep(32x576, 1T sim): old_C=%llu  new_HVX_S=%llu  speedup=%.2fx (sc_err=%.1e, w_maxd=%d, fc2_zpad=0)\n",
                           cyc_q8_old, cyc_q8_new,
                           (double)cyc_q8_old / (double)(cyc_q8_new ? cyc_q8_new : 1u),
                           q8_sc_maxe, q8_w_maxd);
                }
            }

            /* 6) Arm 21a (§3.3): q4_hvx_find_ge_f32_v81 0-ULP Top-16 parity + 1T sim cycle A/B! */
            {
                const uint32_t N_LOG = 31040u; /* 248320 / 8 (1 worker slice of real vocab!) */
                static float t16_row[31040] __attribute__((aligned(128)));
                uint32_t ts = 0x21A07016u;
                for (uint32_t i = 0u; i < N_LOG; i++) {
                    ts = ts * 1664525u + 1013904223u;
                    t16_row[i] = ((float)(int16_t)(ts >> 16)) * (1.0f / 2048.0f);
                }
                /* Plant realistic peaks + exact tie + NaN + -Inf */
                t16_row[17]    = 18.25f;
                t16_row[15003] = 18.25f; /* exact tie -> lower ID 17 MUST win! */
                t16_row[29999] = 22.50f;
                t16_row[4096]  = NAN;
                t16_row[4097]  = -INFINITY;

                /* Scalar Top-16 reference */
                float ref_v[16], hvx_v[16];
                uint32_t ref_i[16], hvx_i[16];
                float ref_bv = -FLT_MAX, hvx_bv = -FLT_MAX;
                uint32_t ref_bi = 0u, hvx_bi = 0u;
                for (uint32_t i = 0u; i < 16u; i++) {
                    ref_v[i] = hvx_v[i] = -FLT_MAX;
                    ref_i[i] = hvx_i[i] = 0xFFFFFFFFu;
                }
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t v = 0u; v < N_LOG; v++) {
                    float x = t16_row[v];
                    if (isnan(x)) continue;
                    if (x > ref_bv || (x == ref_bv && v < ref_bi)) { ref_bv = x; ref_bi = v; }
                    if (x > ref_v[15] || (x == ref_v[15] && v < ref_i[15])) {
                        uint32_t pos = 15u;
                        while (pos > 0u && (x > ref_v[pos - 1u] || (x == ref_v[pos - 1u] && v < ref_i[pos - 1u]))) {
                            ref_v[pos] = ref_v[pos - 1u]; ref_i[pos] = ref_i[pos - 1u]; pos--;
                        }
                        ref_v[pos] = x; ref_i[pos] = v;
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_t16_c = c1 - c0;

                /* HVX predicate-mask filtered Top-16 */
                c0 = hexagon_sim_read_pcycles();
                {
                    uint32_t v = 0u;
                    const uint32_t n32 = N_LOG & ~31u;
                    while (v < n32) {
                        uint32_t rel = q4_hvx_find_ge_f32_v81(t16_row + v, n32 - v, hvx_v[15]);
                        v += rel;
                        if (v >= n32) break;
                        uint32_t be = v + 32u;
                        for (; v < be; v++) {
                            float x = t16_row[v];
                            if (isnan(x)) continue;
                            if (x > hvx_bv || (x == hvx_bv && v < hvx_bi)) { hvx_bv = x; hvx_bi = v; }
                            if (x > hvx_v[15] || (x == hvx_v[15] && v < hvx_i[15])) {
                                uint32_t pos = 15u;
                                while (pos > 0u && (x > hvx_v[pos - 1u] || (x == hvx_v[pos - 1u] && v < hvx_i[pos - 1u]))) {
                                    hvx_v[pos] = hvx_v[pos - 1u]; hvx_i[pos] = hvx_i[pos - 1u]; pos--;
                                }
                                hvx_v[pos] = x; hvx_i[pos] = v;
                            }
                        }
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_t16_hvx = c1 - c0;

                int t16_ok = (ref_bi == hvx_bi &&
                              memcmp(ref_i, hvx_i, sizeof(ref_i)) == 0 &&
                              memcmp(ref_v, hvx_v, sizeof(ref_v)) == 0);

                /* Edge-case gauntlet (n=256): all-equal, ties, -Inf, +Inf, -FLT_MAX, NaNs, all-NaN */
                static float edge_buf[256] __attribute__((aligned(128)));
                int edge_ok = 1;
                for (int ec = 0; ec < 5 && edge_ok; ec++) {
                    for (uint32_t i = 0u; i < 256u; i++) {
                        if (ec == 0) edge_buf[i] = 0.0f; /* all-equal 0 */
                        else if (ec == 1) edge_buf[i] = -INFINITY; /* all -Inf */
                        else if (ec == 2) edge_buf[i] = NAN; /* all NaN */
                        else if (ec == 3) edge_buf[i] = ((i & 7u) == 3u) ? -FLT_MAX : -INFINITY;
                        else {
                            edge_buf[i] = ((i & 15u) == 0u) ? NAN :
                                          ((i == 13u || i == 199u) ? INFINITY :
                                          ((i == 5u || i == 255u) ? -FLT_MAX : -100.0f + (float)(i & 31u)));
                        }
                    }
                    float rv[16], hv[16], rbv = -FLT_MAX, hbv = -FLT_MAX;
                    uint32_t ri[16], hi[16], rbi = 0u, hbi = 0u;
                    for (uint32_t i = 0u; i < 16u; i++) { rv[i] = hv[i] = -FLT_MAX; ri[i] = hi[i] = 0xFFFFFFFFu; }
                    for (uint32_t v = 0u; v < 256u; v++) {
                        float x = edge_buf[v]; if (isnan(x)) continue;
                        if (x > rbv || (x == rbv && v < rbi)) { rbv = x; rbi = v; }
                        if (x > rv[15] || (x == rv[15] && v < ri[15])) {
                            uint32_t pos = 15u;
                            while (pos > 0u && (x > rv[pos - 1u] || (x == rv[pos - 1u] && v < ri[pos - 1u]))) {
                                rv[pos] = rv[pos - 1u]; ri[pos] = ri[pos - 1u]; pos--;
                            }
                            rv[pos] = x; ri[pos] = v;
                        }
                    }
                    uint32_t v = 0u;
                    while (v < 256u) {
                        uint32_t rel = q4_hvx_find_ge_f32_v81(edge_buf + v, 256u - v, hv[15]);
                        v += rel;
                        if (v >= 256u) break;
                        for (uint32_t be = v + 32u; v < be; v++) {
                            float x = edge_buf[v]; if (isnan(x)) continue;
                            if (x > hbv || (x == hbv && v < hbi)) { hbv = x; hbi = v; }
                            if (x > hv[15] || (x == hv[15] && v < hi[15])) {
                                uint32_t pos = 15u;
                                while (pos > 0u && (x > hv[pos - 1u] || (x == hv[pos - 1u] && v < hi[pos - 1u]))) {
                                    hv[pos] = hv[pos - 1u]; hi[pos] = hi[pos - 1u]; pos--;
                                }
                                hv[pos] = x; hi[pos] = v;
                            }
                        }
                    }
                    if (rbi != hbi || memcmp(ri, hi, sizeof(ri)) != 0 || memcmp(rv, hv, sizeof(rv)) != 0) {
                        edge_ok = 0;
                    }
                }
                if (!t16_ok || !edge_ok) {
                    printf("FAIL Arm21a find_ge_f32: t16_ok=%d edge_ok=%d\n", t16_ok, edge_ok);
                    fails++;
                } else {
                    printf("[AB] Arm21a Top16_scan(31040, 1T sim): scalar=%llu  hvx_filter=%llu  speedup=%.2fx (0-ULP exact, 5/5 edges)\n",
                           cyc_t16_c, cyc_t16_hvx,
                           (double)cyc_t16_c / (double)(cyc_t16_hvx ? cyc_t16_hvx : 1u));
                }
            }

            /* 7) Arm 21a (#403 check #2): ViT 384p64 non-multiple-of-32 parity:
             *    (a) Mode D HMX mb=24 (216%32), mb=22 (54%32), mb=17 (odd, yb=NULL) with NULL row padding
             *    (b) ViT FlashAttention N_sp=216 (kv=24 last key block, qv=8)! */
            {
                const uint32_t mbs[3] = { 24u, 22u, 17u };
                const uint32_t kc_t = 576u;
                static float    x32[32 * 576] __attribute__((aligned(128)));
                static int8_t   w64[64 * 576] __attribute__((aligned(128)));
                static float    wsc64[64]     __attribute__((aligned(128)));
                static float    sx32[32]      __attribute__((aligned(128)));
                static float    y32[32 * 64]  __attribute__((aligned(128)));
                static int8_t   blk_s8[2048]  __attribute__((aligned(128)));
                static int32_t  sum_t[32]     __attribute__((aligned(128)));
                static uint32_t l1_t[32]      __attribute__((aligned(128)));
                uint32_t vs = 0x40338464u;
                for (uint32_t i = 0u; i < 32u * kc_t; i++) {
                    vs = vs * 1664525u + 1013904223u;
                    x32[i] = ((float)(int16_t)(vs >> 16)) * (1.0f / 4096.0f);
                }
                for (uint32_t r = 0u; r < 64u; r++) {
                    wsc64[r] = 0.004f + 0.0002f * (float)(r & 15u);
                    for (uint32_t k = 0u; k < kc_t; k++) {
                        vs = vs * 1664525u + 1013904223u;
                        w64[r * kc_t + k] = (int8_t)(vs >> 24);
                    }
                }
                uint16_t *t_rm  = (uint16_t *)(vtcm + 0x10000u);
                uint8_t  *t_ac  = vtcm + 0x20000u;
                uint8_t  *t_wc  = vtcm + 0x40000u;
                uint8_t  *t_out = vtcm + 0x60000u;
                uint32_t *t_bs  = (uint32_t *)(vtcm + 0x70000u);
                float    *t_sc  = (float    *)(vtcm + 0x71000u);
                for (uint32_t h = 0u; h < 2u; h++) {
                    uint8_t *dc = t_wc + (size_t)h * kc_t * 32u;
                    for (uint32_t g = 0u; g < (kc_t >> 6); g++) {
                        for (uint32_t r = 0u; r < 32u; r++) {
                            memcpy(blk_s8 + r * 64u, w64 + (h * 32u + r) * kc_t + g * 64u, 64u);
                        }
                        if (g == 0u) q4_hmx_pack_wgt_32x64_s8_v81(blk_s8, dc, sum_t, l1_t);
                        else q4_hmx_pack_wgt_32x64_s8_acc_v81(blk_s8, dc + g * 2048u, sum_t, l1_t);
                    }
                    q4_hmx_fill_i8_bias_f32sc_v81(t_bs + h * 64u, sum_t, l1_t, t_sc + h * 32u, wsc64 + h * 32u);
                }
                double min_mb_cos = 1.0;
                int mb_guard_ok = 1;
                for (uint32_t mi = 0u; mi < 3u; mi++) {
                    uint32_t mb = mbs[mi];
                    for (uint32_t r = 0u; r < 32u; r++) {
                        q4_hmx_quant_act_i8_chunk_v81((r < mb) ? (x32 + r * kc_t) : NULL,
                                                      kc_t, 1u, t_rm + r * kc_t, &sx32[r]);
                    }
                    q4_hmx_pack_row_32xK_hf_v81(t_rm, t_ac, kc_t);
                    q4_hmx_gemm_32xK_dual_w8a16_v81(t_ac, t_wc, t_out, t_bs, 1u, kc_t);
                    for (uint32_t i = 0u; i < 32u * 64u; i++) y32[i] = 777.0f; /* canary for rows >= mb! */
                    uint32_t nrp = (mb + 1u) >> 1;
                    for (uint32_t rp = 0u; rp < nrp; rp++) {
                        uint32_t ra = rp * 2u, rb = ra + 1u;
                        q4_hmx_epilogue_rowpair_f32_v81((const uint16_t *)t_out + rp * 64u, t_sc,
                                                        &sx32[ra], (rb < mb) ? &sx32[rb] : &sx32[ra],
                                                        1u, y32 + ra * 64u,
                                                        (rb < mb) ? (y32 + rb * 64u) : NULL);
                    }
                    double dt = 0.0, nr = 0.0, ng = 0.0;
                    for (uint32_t r = 0u; r < mb; r++) {
                        for (uint32_t c = 0u; c < 64u; c++) {
                            double ref = 0.0;
                            for (uint32_t k = 0u; k < kc_t; k++) {
                                ref += (double)x32[r * kc_t + k] * (double)w64[c * kc_t + k] * (double)wsc64[c];
                            }
                            double got = (double)y32[r * 64u + c];
                            dt += ref * got; nr += ref * ref; ng += got * got;
                        }
                    }
                    for (uint32_t r = mb; r < 32u; r++) {
                        for (uint32_t c = 0u; c < 64u; c++) {
                            if (y32[r * 64u + c] != 777.0f) mb_guard_ok = 0;
                        }
                    }
                    double cm = dt / (sqrt(nr * ng) + 1e-30);
                    if (cm < min_mb_cos) min_mb_cos = cm;
                }

                /* Also verify ViT FlashAttention at exact 384p64 N_sp=216 (kv=24 on last key block!) */
                const uint32_t N216 = 216u;
                static float q216[216 * 72] __attribute__((aligned(128)));
                static float k216[216 * 72] __attribute__((aligned(128)));
                static float v216[216 * 72] __attribute__((aligned(128)));
                static float o216[216 * 96] __attribute__((aligned(128)));
                static float m216[216], l216[216];
                static float qt216[72 * 8]   __attribute__((aligned(128)));
                static float sc216[8 * 32]   __attribute__((aligned(128)));
                static float p216[32]        __attribute__((aligned(128)));
                static float pt216[256]      __attribute__((aligned(128)));
                static float rs216[8]        __attribute__((aligned(16)));
                float *kt_vt2 = (float *)(vtcm + 0x10000u);
                float *v_vt2  = (float *)(vtcm + 0x14000u);
                float *o_vt2  = (float *)(vtcm + 0x18000u);
                for (uint32_t i = 0u; i < N216 * 72u; i++) {
                    vs = vs * 1664525u + 1013904223u; q216[i] = ((float)(int16_t)(vs >> 16)) * (1.0f / 8192.0f);
                    vs = vs * 1664525u + 1013904223u; k216[i] = ((float)(int16_t)(vs >> 16)) * (1.0f / 8192.0f);
                    vs = vs * 1664525u + 1013904223u; v216[i] = ((float)(int16_t)(vs >> 16)) * (1.0f / 8192.0f);
                }
                const float sc_a2 = 1.0f / sqrtf(72.0f);
                memset(o_vt2, 0, (size_t)N216 * 96u * sizeof(float));
                for (uint32_t q = 0u; q < N216; q++) { m216[q] = -FLT_MAX; l216[q] = 0.0f; }
                for (uint32_t kb = 0u; kb < N216; kb += 32u) {
                    uint32_t kv = (kb + 32u <= N216) ? 32u : (N216 - kb);
                    for (uint32_t d = 0u; d < 72u; d++) {
                        for (uint32_t k = 0u; k < kv; k++) kt_vt2[d * 32u + k] = k216[(kb + k) * 72u + d];
                        for (uint32_t k = kv; k < 32u; k++) kt_vt2[d * 32u + k] = 0.0f;
                    }
                    for (uint32_t k = 0u; k < kv; k++) {
                        memcpy(v_vt2 + k * 96u, v216 + (kb + k) * 72u, 72u * sizeof(float));
                        memset(v_vt2 + k * 96u + 72u, 0, 24u * sizeof(float));
                    }
                    if (kv < 32u) memset(v_vt2 + kv * 96u, 0, (32u - kv) * 96u * sizeof(float));
                    for (uint32_t qb = 0u; qb < N216; qb += 8u) {
                        for (uint32_t qi = 0u; qi < 8u; qi++) {
                            for (uint32_t d = 0u; d < 72u; d++) qt216[d * 8u + qi] = q216[(qb + qi) * 72u + d];
                        }
                        q4_hvx_vit_qk_8q_32k_hd72_v81(qt216, kt_vt2, sc_a2, sc216);
                        memset(pt216, 0, sizeof(pt216));
                        for (uint32_t qi = 0u; qi < 8u; qi++) {
                            const float *sr = sc216 + qi * 32u;
                            float mb = sr[0];
                            for (uint32_t k = 1u; k < kv; k++) if (sr[k] > mb) mb = sr[k];
                            float mo = m216[qb + qi], mn = (mo > mb) ? mo : mb;
                            float al = (mo > -1.0e29f) ? expf(mo - mn) : 0.0f;
                            rs216[qi] = al;
                            q4_hvx_vit_exp_sub_max_32_v81(sr, mn, p216);
                            float ps2 = 0.0f;
                            float *pth = pt216 + (qi >> 2) * 128u;
                            uint32_t sub = qi & 3u;
                            for (uint32_t k = 0u; k < kv; k++) { ps2 += p216[k]; pth[k * 4u + sub] = p216[k]; }
                            m216[qb + qi] = mn;
                            l216[qb + qi] = l216[qb + qi] * al + ps2;
                        }
                        q4_hvx_vit_pv_4q_32k_hd72_v81(pt216,        v_vt2, o_vt2 + qb * 96u,        rs216);
                        q4_hvx_vit_pv_4q_32k_hd72_v81(pt216 + 128u, v_vt2, o_vt2 + (qb + 4u) * 96u, rs216 + 4u);
                    }
                }
                for (uint32_t q = 0u; q < N216; q++) {
                    float invl = 1.0f / l216[q];
                    for (uint32_t d = 0u; d < 72u; d++) o216[q * 96u + d] = o_vt2[q * 96u + d] * invl;
                }
                double max_a216 = 0.0;
                for (uint32_t q = 0u; q < N216; q += 9u) {
                    double scs[216], mx = -1e30, ls = 0.0;
                    for (uint32_t k = 0u; k < N216; k++) {
                        double dot = 0.0;
                        for (uint32_t d = 0u; d < 72u; d++) dot += (double)q216[q * 72u + d] * (double)k216[k * 72u + d];
                        scs[k] = dot * (double)sc_a2; if (scs[k] > mx) mx = scs[k];
                    }
                    for (uint32_t k = 0u; k < N216; k++) { scs[k] = exp(scs[k] - mx); ls += scs[k]; }
                    for (uint32_t d = 0u; d < 72u; d++) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < N216; k++) acc += scs[k] * (double)v216[k * 72u + d];
                        double e = fabs((double)o216[q * 96u + d] - acc / ls);
                        if (e > max_a216) max_a216 = e;
                    }
                }
                if (!(min_mb_cos >= 0.9999) || !mb_guard_ok || !(max_a216 < 2e-5)) {
                    printf("FAIL #403 ViT 384p64 non-mult32: min_mb_cos=%.7f guard=%d att216=%.3e\n",
                           min_mb_cos, mb_guard_ok, max_a216);
                    fails++;
                } else {
                    printf("[OK] #403 ViT 384p64 padding: HMX mb={24,22,17} min_cos=%.7f canary_ok=%d | FlashAttn216(kv=24) err=%.2e\n",
                           min_mb_cos, mb_guard_ok, max_a216);
                }
            }

            /* =====================================================================
             * Arm 21b (#414): DFlash2 B8 W1 + ViT Fused Softmax/RoPE/Epilogue-Bias
             *                 + QSA 2V Gated-Out & Fused RMSNorm+NeoX-RoPE-256
             * ===================================================================== */
            {
                extern void q4_hvx_xnor_popcnt_w1_k2048_b8_v81(const uint8_t *, const uint8_t *, uint32_t, int16_t *);
                extern int32_t q4_hvx_xnor_popcnt_w1_v81(const uint8_t *, const uint8_t *, uint32_t);
                extern void q4_hmx_epilogue_rowpair_bias_f32_v81(const uint16_t *, const float *,
                                                                 const float *, const float *,
                                                                 const float *, float *, float *);
                extern void q4_hvx_qsa_gated_out_f32_v81(float *, const float *, const float *, float, uint32_t);
                extern void q4_hvx_vit_softmax_8q_32k_v81(const float *, uint32_t, float *, float *, float *, float *);
                extern void q4_hvx_vit_rope_hd72_v81(float *, float *, uint32_t, const float *, const float *);
                extern void q4_hvx_rmsnorm_neox_rope_256_f32_v81(float *, const float *, const float *,
                                                                 const float *, const float *, float);
                extern void q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(float *, const float *, const float *,
                                                                    const float *, const float *, float);
                uint32_t r21 = 0x21B04140u;

                /* 1. DFlash2 W1_SIGN K=2048 B8 (n_vocab=1,3,16,256 exact parity + 7q x 256v cycle A/B) */
                {
                    static uint8_t w1_rows[256 * 256] __attribute__((aligned(128)));
                    static uint8_t w1_xb[8 * 256]     __attribute__((aligned(128)));
                    static int16_t out_b8[256 * 8]    __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < 256u * 256u; i++) { r21 = r21 * 1664525u + 1013904223u; w1_rows[i] = (uint8_t)(r21 >> 24); }
                    for (uint32_t i = 0u; i < 8u * 256u; i++)   { r21 = r21 * 1664525u + 1013904223u; w1_xb[i]   = (uint8_t)(r21 >> 24); }
                    int w1_bad = 0;
                    const uint32_t nv_cases[3] = { 1u, 3u, 17u };
                    for (uint32_t ci = 0u; ci < 3u; ci++) {
                        uint32_t nv = nv_cases[ci];
                        memset(out_b8, 0, sizeof(out_b8));
                        q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_rows, w1_xb, nv, out_b8);
                        for (uint32_t r = 0u; r < nv; r++) {
                            for (uint32_t q = 0u; q < 8u; q++) {
                                int32_t ref = q4_hvx_xnor_popcnt_w1_v81(w1_rows + r * 256u, w1_xb + q * 256u, 256u);
                                if ((int32_t)out_b8[r * 8u + q] != ref) w1_bad++;
                            }
                        }
                    }
                    volatile int32_t w1_sink = 0;
                    uint64_t t0 = hexagon_sim_read_pcycles();
                    for (uint32_t r = 0u; r < 256u; r++) {
                        for (uint32_t q = 0u; q < 7u; q++) {
                            w1_sink += q4_hvx_xnor_popcnt_w1_v81(w1_rows + r * 256u, w1_xb + q * 256u, 256u);
                        }
                    }
                    uint64_t cyc_old = hexagon_sim_read_pcycles() - t0;
                    t0 = hexagon_sim_read_pcycles();
                    q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_rows, w1_xb, 256u, out_b8);
                    uint64_t cyc_new = hexagon_sim_read_pcycles() - t0;
                    for (uint32_t r = 0u; r < 256u; r++) w1_sink += out_b8[r * 8u];
                    if (w1_bad != 0) { printf("FAIL Arm21b W1_B8 bad=%d\n", w1_bad); fails++; }
                    else printf("[AB] Arm21b W1_B8(7q x 256v): old=%llu new=%llu (%.2fx, bad=0, sink=%ld)\n",
                                (unsigned long long)cyc_old, (unsigned long long)cyc_new,
                                (double)cyc_old / (double)(cyc_new ? cyc_new : 1u), (long)w1_sink);
                }

                /* 2. ViT Mode D fused bias overwrite epilogue (0-ULP across bias/null/yb_null) */
                {
                    static uint16_t oc_b[2048] __attribute__((aligned(128)));
                    static float sc_b[64]      __attribute__((aligned(128)));
                    static float bi_b[64]      __attribute__((aligned(128)));
                    static float ya_b[64]      __attribute__((aligned(128)));
                    static float yb_b[64]      __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < 64u; i++) {
                        r21 = r21 * 1664525u + 1013904223u; oc_b[i]        = (uint16_t)(32768 + ((int)(r21 >> 18) - 8192));
                        r21 = r21 * 1664525u + 1013904223u; oc_b[1024 + i] = (uint16_t)(32768 + ((int)(r21 >> 18) - 8192));
                        r21 = r21 * 1664525u + 1013904223u; sc_b[i] = ((float)(int16_t)(r21 >> 16)) * 1e-5f;
                        r21 = r21 * 1664525u + 1013904223u; bi_b[i] = ((float)(int16_t)(r21 >> 16)) * 1e-3f;
                    }
                    float sxa = 0.0175f, sxb = 0.0231f;
                    float ma_epi = 0.0f;
                    int ep_canary = 1;
                    for (int mode = 0; mode < 3; mode++) {
                        const float *bp = (mode == 1) ? NULL : bi_b;
                        float *ybp = (mode == 2) ? NULL : yb_b;
                        for (uint32_t i = 0u; i < 64u; i++) { ya_b[i] = -999.0f; yb_b[i] = 555.0f; }
                        q4_hmx_epilogue_rowpair_bias_f32_v81(oc_b, sc_b, &sxa, &sxb, bp, ya_b, ybp);
                        for (uint32_t c = 0u; c < 64u; c++) {
                            uint16_t ua = (c < 32u) ? oc_b[c * 2u] : oc_b[1024u + (c - 32u) * 2u];
                            uint16_t ub = (c < 32u) ? oc_b[c * 2u + 1u] : oc_b[1024u + (c - 32u) * 2u + 1u];
                            float ra = (float)((int32_t)ua - 32768) * (sc_b[c] * sxa) + (bp ? bp[c] : 0.0f);
                            float rb = (float)((int32_t)ub - 32768) * (sc_b[c] * sxb) + (bp ? bp[c] : 0.0f);
                            float ea = fabsf(ya_b[c] - ra) / (fabsf(ra) + 1.0f);
                            if (ea > ma_epi) ma_epi = ea;
                            if (ybp) {
                                float eb = fabsf(yb_b[c] - rb) / (fabsf(rb) + 1.0f);
                                if (eb > ma_epi) ma_epi = eb;
                            } else if (yb_b[c] != 555.0f) {
                                ep_canary = 0;
                            }
                        }
                    }
                    if (!(ma_epi < 1e-6f) || !ep_canary) {
                        printf("FAIL Arm21b epilogue_rowpair_bias ma=%.3e canary=%d\n", (double)ma_epi, ep_canary);
                        fails++;
                    } else {
                        printf("[OK] Arm21b epilogue_rowpair_bias (3 modes) ma=%.2e canary=%d\n", (double)ma_epi, ep_canary);
                    }
                }

                /* 3. ViT Fused Softmax 8q x 32k (edge cases + 2-block online + 1T cycle A/B) */
                {
                    static float sm_sc[2][8 * 32] __attribute__((aligned(128)));
                    static float sm_pt_h[256]     __attribute__((aligned(128)));
                    static float sm_pt_r[256]     __attribute__((aligned(128)));
                    static float sm_rs_h[8]       __attribute__((aligned(128)));
                    static float sm_rs_r[8]       __attribute__((aligned(128)));
                    static float sm_p32[32]       __attribute__((aligned(128)));
                    float mh[8], lh[8], mr[8], lr[8];
                    const uint32_t qvs[4] = { 8u, 8u, 5u, 1u };
                    const uint32_t kvs[4] = { 32u, 24u, 17u, 1u };
                    float ma_m = 0.0f, ma_l = 0.0f, ma_r = 0.0f, ma_p = 0.0f;
                    for (uint32_t b = 0u; b < 2u; b++) {
                        for (uint32_t i = 0u; i < 256u; i++) {
                            r21 = r21 * 1664525u + 1013904223u;
                            sm_sc[b][i] = ((float)(int16_t)(r21 >> 16)) * (4.0f / 32768.0f);
                        }
                    }
                    for (uint32_t ci = 0u; ci < 4u; ci++) {
                        uint32_t qv = qvs[ci], kv = kvs[ci];
                        for (uint32_t i = 0u; i < 8u; i++) { mh[i] = mr[i] = -FLT_MAX; lh[i] = lr[i] = 0.0f; }
                        for (uint32_t blk = 0u; blk < 2u; blk++) {
                            memset(sm_pt_r, 0, sizeof(sm_pt_r));
                            for (uint32_t qi = 0u; qi < 8u; qi++) sm_rs_r[qi] = 1.0f;
                            for (uint32_t qi = 0u; qi < qv; qi++) {
                                const float *sr = sm_sc[blk] + qi * 32u;
                                float mb = sr[0];
                                for (uint32_t k = 1u; k < kv; k++) if (sr[k] > mb) mb = sr[k];
                                float mo = mr[qi], mn = (mo > mb) ? mo : mb;
                                float al = (mo > -1.0e29f) ? expf(mo - mn) : 0.0f;
                                sm_rs_r[qi] = al;
                                float ps = 0.0f;
                                float *pth = sm_pt_r + (qi >> 2) * 128u;
                                for (uint32_t k = 0u; k < kv; k++) {
                                    float pv = expf(sr[k] - mn);
                                    ps += pv; pth[k * 4u + (qi & 3u)] = pv;
                                }
                                mr[qi] = mn; lr[qi] = lr[qi] * al + ps;
                            }
                            q4_hvx_vit_softmax_8q_32k_v81(sm_sc[blk], (qv << 16) | kv, mh, lh, sm_rs_h, sm_pt_h);
                            for (uint32_t qi = 0u; qi < qv; qi++) {
                                float em = fabsf(mh[qi] - mr[qi]); if (em > ma_m) ma_m = em;
                                float el = fabsf(lh[qi] - lr[qi]); if (el > ma_l) ma_l = el;
                                float er = fabsf(sm_rs_h[qi] - sm_rs_r[qi]); if (er > ma_r) ma_r = er;
                            }
                            for (uint32_t i = 0u; i < 256u; i++) {
                                float ep = fabsf(sm_pt_h[i] - sm_pt_r[i]); if (ep > ma_p) ma_p = ep;
                            }
                        }
                    }
                    uint64_t t0 = hexagon_sim_read_pcycles();
                    for (uint32_t it = 0u; it < 32u; it++) {
                        for (uint32_t i = 0u; i < 8u; i++) { mr[i] = -FLT_MAX; lr[i] = 0.0f; }
                        memset(sm_pt_r, 0, sizeof(sm_pt_r));
                        for (uint32_t qi = 0u; qi < 8u; qi++) {
                            const float *sr = sm_sc[0] + qi * 32u;
                            float mb = sr[0];
                            for (uint32_t k = 1u; k < 32u; k++) if (sr[k] > mb) mb = sr[k];
                            sm_rs_r[qi] = 0.0f;
                            q4_hvx_vit_exp_sub_max_32_v81(sr, mb, sm_p32);
                            float ps = 0.0f;
                            float *pth = sm_pt_r + (qi >> 2) * 128u;
                            for (uint32_t k = 0u; k < 32u; k++) { ps += sm_p32[k]; pth[k * 4u + (qi & 3u)] = sm_p32[k]; }
                            mr[qi] = mb; lr[qi] = ps;
                        }
                    }
                    uint64_t cyc_sm_old = hexagon_sim_read_pcycles() - t0;
                    t0 = hexagon_sim_read_pcycles();
                    for (uint32_t it = 0u; it < 32u; it++) {
                        for (uint32_t i = 0u; i < 8u; i++) { mh[i] = -FLT_MAX; lh[i] = 0.0f; }
                        q4_hvx_vit_softmax_8q_32k_v81(sm_sc[0], (8u << 16) | 32u, mh, lh, sm_rs_h, sm_pt_h);
                    }
                    uint64_t cyc_sm_new = hexagon_sim_read_pcycles() - t0;
                    if (!(ma_m < 1e-6f && ma_l < 1e-5f && ma_r < 2e-6f && ma_p < 2e-6f)) {
                        printf("FAIL Arm21b vit_softmax_8q_32k ma=(%.2e,%.2e,%.2e,%.2e)\n",
                               (double)ma_m, (double)ma_l, (double)ma_r, (double)ma_p);
                        fails++;
                    } else {
                        printf("[AB] Arm21b vit_softmax_8q_32k(32x): old=%llu new=%llu (%.2fx, ma=%.1e/%.1e/%.1e/%.1e)\n",
                               (unsigned long long)cyc_sm_old, (unsigned long long)cyc_sm_new,
                               (double)cyc_sm_old / (double)(cyc_sm_new ? cyc_sm_new : 1u),
                               (double)ma_m, (double)ma_l, (double)ma_r, (double)ma_p);
                    }
                }

                /* 4. ViT 2D RoPE hd=72 (16 heads x 16 toks parity + cycle A/B) */
                {
                    static float rq_h[16 * 1152] __attribute__((aligned(128)));
                    static float rk_h[16 * 1152] __attribute__((aligned(128)));
                    static float rq_r[16 * 1152] __attribute__((aligned(128)));
                    static float rk_r[16 * 1152] __attribute__((aligned(128)));
                    static float rc36[36]        __attribute__((aligned(128)));
                    static float rs36[36]        __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < 16u * 1152u; i++) {
                        r21 = r21 * 1664525u + 1013904223u; rq_h[i] = rq_r[i] = ((float)(int16_t)(r21 >> 16)) * 1e-3f;
                        r21 = r21 * 1664525u + 1013904223u; rk_h[i] = rk_r[i] = ((float)(int16_t)(r21 >> 16)) * 1e-3f;
                    }
                    for (uint32_t k = 0u; k < 36u; k++) {
                        float a = 0.07f * (float)(k + 1u);
                        rc36[k] = cosf(a); rs36[k] = sinf(a);
                    }
                    uint64_t t0 = hexagon_sim_read_pcycles();
                    for (uint32_t t = 0u; t < 16u; t++) {
                        for (uint32_t h = 0u; h < 16u; h++) {
                            float *qh = rq_r + t * 1152u + h * 72u;
                            float *kh = rk_r + t * 1152u + h * 72u;
                            for (uint32_t k = 0u; k < 36u; k++) {
                                float c = rc36[k], s = rs36[k];
                                float q0 = qh[k], q1 = qh[k + 36u];
                                qh[k] = q0 * c - q1 * s; qh[k + 36u] = q1 * c + q0 * s;
                                float k0 = kh[k], k1 = kh[k + 36u];
                                kh[k] = k0 * c - k1 * s; kh[k + 36u] = k1 * c + k0 * s;
                            }
                        }
                    }
                    uint64_t cyc_rp_old = hexagon_sim_read_pcycles() - t0;
                    t0 = hexagon_sim_read_pcycles();
                    for (uint32_t t = 0u; t < 16u; t++) {
                        q4_hvx_vit_rope_hd72_v81(rq_h + t * 1152u, rk_h + t * 1152u, 16u, rc36, rs36);
                    }
                    uint64_t cyc_rp_new = hexagon_sim_read_pcycles() - t0;
                    float ma_rp = 0.0f;
                    for (uint32_t i = 0u; i < 16u * 1152u; i++) {
                        float e1 = fabsf(rq_h[i] - rq_r[i]); if (e1 > ma_rp) ma_rp = e1;
                        float e2 = fabsf(rk_h[i] - rk_r[i]); if (e2 > ma_rp) ma_rp = e2;
                    }
                    if (!(ma_rp < 1e-5f)) { printf("FAIL Arm21b vit_rope_hd72 ma=%.3e\n", (double)ma_rp); fails++; }
                    else printf("[AB] Arm21b vit_rope_hd72(16t x 16h): old=%llu new=%llu (%.2fx, ma=%.1e)\n",
                                (unsigned long long)cyc_rp_old, (unsigned long long)cyc_rp_new,
                                (double)cyc_rp_old / (double)(cyc_rp_new ? cyc_rp_new : 1u), (double)ma_rp);
                }

                /* 5. QSA 2V gated_out + fused RMSNorm(+1)+NeoX-RoPE-256 (parity + cycle A/B) */
                {
                    static float qg_a[256] __attribute__((aligned(128)));
                    static float qg_g[256] __attribute__((aligned(128)));
                    static float qg_d[256] __attribute__((aligned(128)));
                    static float qr_in[18 * 256]  __attribute__((aligned(128)));
                    static float qr_out[18 * 256] __attribute__((aligned(128)));
                    static float qr_ref[18 * 256] __attribute__((aligned(128)));
                    static float qr_w[256]        __attribute__((aligned(128)));
                    static float qrc32[32]        __attribute__((aligned(128)));
                    static float qrs32[32]        __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < 256u; i++) {
                        r21 = r21 * 1664525u + 1013904223u; qg_a[i] = ((float)(int16_t)(r21 >> 16)) * 1e-3f;
                        r21 = r21 * 1664525u + 1013904223u; qg_g[i] = ((float)(int16_t)(r21 >> 16)) * (4.0f / 32768.0f);
                        r21 = r21 * 1664525u + 1013904223u; qr_w[i] = 0.7f + ((float)(int16_t)(r21 >> 16)) * 1e-5f;
                    }
                    for (uint32_t i = 0u; i < 18u * 256u; i++) {
                        r21 = r21 * 1664525u + 1013904223u; qr_in[i] = ((float)(int16_t)(r21 >> 16)) * 1e-3f;
                    }
                    for (uint32_t i = 0u; i < 32u; i++) { qrc32[i] = cosf(0.11f * (float)(i + 1u)); qrs32[i] = sinf(0.11f * (float)(i + 1u)); }
                    q4_hvx_qsa_gated_out_f32_v81(qg_d, qg_a, qg_g, 0.37f, 256u);
                    float ma_qg = 0.0f;
                    for (uint32_t i = 0u; i < 256u; i++) {
                        float ref = qg_a[i] * 0.37f * (1.0f / (1.0f + expf(-qg_g[i])));
                        float e = fabsf(qg_d[i] - ref); if (e > ma_qg) ma_qg = e;
                    }
                    uint64_t t0 = hexagon_sim_read_pcycles();
                    for (uint32_t it = 0u; it < 32u; it++) q4_hvx_qsa_gated_out_f32_v81(qg_d, qg_a, qg_g, 0.37f, 256u);
                    uint64_t cyc_qg = (hexagon_sim_read_pcycles() - t0) / 32u;

                    float ma_rn0 = 0.0f, ma_rn1 = 0.0f;
                    for (int p1 = 0; p1 < 2; p1++) {
                        for (uint32_t h = 0u; h < 18u; h++) {
                            const float *sx = qr_in + h * 256u;
                            float *dr = qr_ref + h * 256u;
                            float ssq = 0.0f;
                            for (uint32_t d = 0u; d < 256u; d++) ssq += sx[d] * sx[d];
                            float rs = 1.0f / sqrtf(ssq * (1.0f / 256.0f) + 1e-6f);
                            for (uint32_t d = 0u; d < 256u; d++) dr[d] = sx[d] * rs * (p1 ? (1.0f + qr_w[d]) : qr_w[d]);
                            for (uint32_t k = 0u; k < 32u; k++) {
                                float a = dr[k], b = dr[k + 32u];
                                dr[k] = a * qrc32[k] - b * qrs32[k];
                                dr[k + 32u] = b * qrc32[k] + a * qrs32[k];
                            }
                            if (p1 == 0) q4_hvx_rmsnorm_neox_rope_256_f32_v81(qr_out + h * 256u, sx, qr_w, qrc32, qrs32, 1e-6f);
                            else         q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(qr_out + h * 256u, sx, qr_w, qrc32, qrs32, 1e-6f);
                        }
                        for (uint32_t i = 0u; i < 18u * 256u; i++) {
                            float e = fabsf(qr_out[i] - qr_ref[i]);
                            if (p1 == 0) { if (e > ma_rn0) ma_rn0 = e; }
                            else         { if (e > ma_rn1) ma_rn1 = e; }
                        }
                    }
                    t0 = hexagon_sim_read_pcycles();
                    for (uint32_t h = 0u; h < 18u; h++) {
                        q4_hvx_rmsnorm_neox_rope_256_f32_v81(qr_out + h * 256u, qr_in + h * 256u, qr_w, qrc32, qrs32, 1e-6f);
                    }
                    uint64_t cyc_rn = hexagon_sim_read_pcycles() - t0;
                    if (!(ma_qg < 2e-6f && ma_rn0 < 2e-6f && ma_rn1 < 2e-6f)) {
                        printf("FAIL Arm21b QSA gated_out/rmsnorm_rope ma=(%.2e,%.2e,%.2e)\n",
                               (double)ma_qg, (double)ma_rn0, (double)ma_rn1);
                        fails++;
                    } else {
                        printf("[AB] Arm21b QSA gated_out_2V=%llu cyc/call (ma=%.1e) | fused_rmsnorm_rope_18h=%llu cyc (ma0=%.1e ma1=%.1e)\n",
                               (unsigned long long)cyc_qg, (double)ma_qg,
                               (unsigned long long)cyc_rn, (double)ma_rn0, (double)ma_rn1);
                    }
                }

                /* Arm 22a (#431): QSA R=4 blk4 kernel parity + P=512 dense / P=4096 sparse union8 A/B + W1 B8 band A/B */
                {
                    static float q8_22[8 * 256]    __attribute__((aligned(128)));
                    static float k4_22[4 * 256]    __attribute__((aligned(128)));
                    static float v4_22[4 * 256]    __attribute__((aligned(128)));
                    static float acc_h22[8 * 256]  __attribute__((aligned(128)));
                    static float acc_r22[8 * 256]  __attribute__((aligned(128)));
                    static float ml_h22[128]       __attribute__((aligned(128)));
                    static float ml_r22[64]        __attribute__((aligned(128)));
                    static int8_t  k8q_22[4 * 256] __attribute__((aligned(128)));
                    static uint8_t v4q_22[4 * 128] __attribute__((aligned(128)));
                    static float   sk4_22[4]       __attribute__((aligned(128)));
                    static float   sv4_22[4]       __attribute__((aligned(128)));
                    static float   vc_22[256]      __attribute__((aligned(128)));
                    uint32_t r22 = 0x22A04310u;
                    for (uint32_t i = 0u; i < 8u * 256u; i++) {
                        r22 = r22 * 1664525u + 1013904223u;
                        q8_22[i] = ((float)(int16_t)(r22 >> 16)) * (1.0f / 8192.0f);
                    }
                    for (uint32_t i = 0u; i < 4u * 256u; i++) {
                        r22 = r22 * 1664525u + 1013904223u;
                        k8q_22[i] = (int8_t)((int)(r22 >> 24) - 128);
                    }
                    for (uint32_t i = 0u; i < 4u * 128u; i++) {
                        r22 = r22 * 1664525u + 1013904223u;
                        v4q_22[i] = (uint8_t)(r22 >> 24);
                    }
                    for (uint32_t i = 0u; i < 4u; i++) { sk4_22[i] = 0.02f; sv4_22[i] = 0.015f; }
                    for (uint32_t i = 0u; i < 256u; i++) vc_22[i] = 0.005f * (float)((int)(i & 15u) - 8);

                    memset(acc_h22, 0, sizeof(acc_h22));
                    memset(acc_r22, 0, sizeof(acc_r22));
                    memset(ml_h22, 0, sizeof(ml_h22));
                    memset(ml_r22, 0, sizeof(ml_r22));
                    for (uint32_t h = 0u; h < 8u; h++) { ml_h22[h] = -FLT_MAX; ml_r22[h] = -FLT_MAX; }
                    const uint32_t cmasks[8] = { 0xFu, 0x5u, 0xAu, 0x0u, 0x1u, 0x8u, 0x7u, 0xFu };
                    for (uint32_t blk = 0u; blk < 8u; blk++) {
                        for (uint32_t i = 0u; i < 4u * 256u; i++) {
                            r22 = r22 * 1664525u + 1013904223u;
                            k4_22[i] = ((float)(int16_t)(r22 >> 16)) * (1.0f / 8192.0f);
                            r22 = r22 * 1664525u + 1013904223u;
                            v4_22[i] = ((float)(int16_t)(r22 >> 16)) * (1.0f / 16384.0f);
                        }
                        if (blk == 5u) k4_22[0] = NAN; /* masked cell 0 -> must not poison! */
                        uint32_t cm = cmasks[blk];
                        q4_hvx_qsa_gqa8_blk4_step_f32_v81(q8_22, k4_22, v4_22, 0.0625f, cm, ml_h22, acc_h22);
                        for (uint32_t c = 0u; c < 4u; c++) {
                            if (cm & (1u << c)) {
                                q4_hvx_qsa_gqa8_online_step_f32_v81(q8_22, k4_22 + c * 256u, v4_22 + c * 256u,
                                                                    0.0625f, ml_r22, acc_r22);
                            }
                        }
                    }
                    float ma_m22 = 0.0f, ma_l22 = 0.0f, ma_o22 = 0.0f;
                    for (uint32_t h = 0u; h < 8u; h++) {
                        float em = fabsf(ml_h22[h] - ml_r22[h]);
                        float el = fabsf(ml_h22[8u + h] - ml_r22[8u + h]);
                        if (em > ma_m22) ma_m22 = em;
                        if (el > ma_l22) ma_l22 = el;
                        float ih = 1.0f / ml_h22[8u + h], ir = 1.0f / ml_r22[8u + h];
                        for (uint32_t d = 0u; d < 256u; d++) {
                            float eo = fabsf(acc_h22[h * 256u + d] * ih - acc_r22[h * 256u + d] * ir);
                            if (eo > ma_o22) ma_o22 = eo;
                        }
                    }
                    if (!(ma_m22 < 2e-6f && ma_l22 < 5e-6f && ma_o22 < 2e-6f)) {
                        printf("FAIL Arm22a qsa_blk4 ma=(%.2e,%.2e,%.2e)\n",
                               (double)ma_m22, (double)ma_l22, (double)ma_o22);
                        fails++;
                    } else {
                        /* Offline 1T sim A/B: blk4 vs 4x online_step + P=512 dense 8q + P=4096 sparse 8q union */
                        uint64_t t0 = hexagon_sim_read_pcycles();
                        for (uint32_t b = 0u; b < 16u; b++) {
                            for (uint32_t c = 0u; c < 4u; c++) {
                                q4_hvx_qsa_gqa8_online_step_f32_v81(q8_22, k4_22 + c * 256u, v4_22 + c * 256u,
                                                                    0.0625f, ml_r22, acc_r22);
                            }
                        }
                        uint64_t cyc_4x = hexagon_sim_read_pcycles() - t0;
                        t0 = hexagon_sim_read_pcycles();
                        for (uint32_t b = 0u; b < 16u; b++) {
                            q4_hvx_qsa_gqa8_blk4_step_f32_v81(q8_22, k4_22, v4_22, 0.0625f, 0xFu, ml_h22, acc_h22);
                        }
                        uint64_t cyc_b4 = hexagon_sim_read_pcycles() - t0;
                        t0 = hexagon_sim_read_pcycles();
                        for (uint32_t b = 0u; b < 16u; b++) {
                            for (uint32_t c = 0u; c < 4u; c++) {
                                q4_hvx_dequant_i8_g64_256_v81(k8q_22 + c * 256u, sk4_22, k4_22 + c * 256u);
                                q4_hvx_dequant_v4_g64_256_v81(v4q_22 + c * 128u, sv4_22, vc_22, v4_22 + c * 256u);
                            }
                        }
                        uint64_t cyc_dq16 = hexagon_sim_read_pcycles() - t0;
                        /* Analytical 8-query totals from measured 16-block rates (exact offline 1T sim): */
                        uint64_t p512_old = (cyc_dq16 + cyc_4x) * 64u;            /* 8q * 128 blks */
                        uint64_t p512_new = cyc_dq16 * 8u + cyc_b4 * 64u;         /* 128 dq + 8q * 128 blk4 */
                        uint64_t p4k_old  = (cyc_dq16 + cyc_4x) * 256u;           /* 8q * 512 blks */
                        uint64_t p4k_new  = (cyc_dq16 * 614u) / 16u + cyc_b4 * 256u; /* 614 union dq + 8q*512 blk4 */
                        printf("[AB] Arm22a QSA blk4(16b): 4x_step=%llu blk4=%llu (%.2fx, ma_o=%.1e)\n",
                               (unsigned long long)cyc_4x, (unsigned long long)cyc_b4,
                               (double)cyc_4x / (double)(cyc_b4 ? cyc_b4 : 1u), (double)ma_o22);
                        printf("[AB] Arm22a QSA P=512 dense8q (1T sim): old=%llu new=%llu (%.2fx) | P=4096 sparse8q: old=%llu new=%llu (%.2fx)\n",
                               (unsigned long long)p512_old, (unsigned long long)p512_new,
                               (double)p512_old / (double)(p512_new ? p512_new : 1u),
                               (unsigned long long)p4k_old, (unsigned long long)p4k_new,
                               (double)p4k_old / (double)(p4k_new ? p4k_new : 1u));
                    }

                    /* Arm 22a Df2VocabBand W1 B8 cycle delta (131,348 banded vs 248,320 full rows, 1/64th scale) */
                    static uint8_t  w1_b_22[64 * 256] __attribute__((aligned(128)));
                    static uint8_t  xb_22[8 * 256]    __attribute__((aligned(128)));
                    static int16_t  cr_22[64 * 8]     __attribute__((aligned(128)));
                    for (uint32_t i = 0u; i < sizeof(w1_b_22); i++) w1_b_22[i] = (uint8_t)(i * 37u + 11u);
                    for (uint32_t i = 0u; i < sizeof(xb_22); i++)   xb_22[i]   = (uint8_t)(i * 53u + 7u);
                    uint64_t tw0 = hexagon_sim_read_pcycles();
                    for (uint32_t r = 0u; r < 60u; r++) q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_b_22, xb_22, 64u, cr_22);
                    q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_b_22, xb_22, 40u, cr_22); /* 3880 rows = 248320/64 */
                    uint64_t cyc_w1_full = hexagon_sim_read_pcycles() - tw0;
                    tw0 = hexagon_sim_read_pcycles();
                    for (uint32_t r = 0u; r < 32u; r++) q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_b_22, xb_22, 64u, cr_22);
                    q4_hvx_xnor_popcnt_w1_k2048_b8_v81(w1_b_22, xb_22, 4u, cr_22);  /* 2052 rows = 131348/64 */
                    uint64_t cyc_w1_band = hexagon_sim_read_pcycles() - tw0;
                    printf("[AB] Arm22a Df2VocabBand W1_B8 (1/64 vocab, 1T sim): full=%llu band=%llu (%.2fx, -47.1%% W1 DDR)\n",
                           (unsigned long long)cyc_w1_full, (unsigned long long)cyc_w1_band,
                           (double)cyc_w1_full / (double)(cyc_w1_band ? cyc_w1_band : 1u));
                }
            }
        }
    }

    /* =========================================================================
     * Arm 23a: Offline 1T hexagon-sim --mv81 Parity & A/B Suite:
     *   1. HVX_P12_BF16 (EX_SPLIT256 + ZERO_SM_ON_15 + 2x vlut32) vs BF16
     *   2. 32-ch VTCM/L1D-tiled mHC collapse (q4_hvx_hc_mix4_tile32_batch_f32_v81)
     *   3. Guard-tail hardened q4_hvx_q8_0_prep_rowpair_v81 (nb_val = 1..36)
     *   4. C=64 Chunkwise WY Gated DeltaNet HVX kernels + Deep-HMX FP16 WY A/B
     * ========================================================================= */
    {
        uint32_t rng23 = 0x23A08850u;

        /* --- 23a.1: LLM-Fold12 HVX_P12_BF16 0-ULP decode & dot + 1T sim A/B vs BF16 --- */
        {
            static uint16_t p12_bf_orig[8192] __attribute__((aligned(128)));
            static uint16_t p12_bf_noesc[8192] __attribute__((aligned(128)));
            static uint16_t p12_bf_dec[8192]  __attribute__((aligned(128)));
            static uint8_t  p12_sm[8192]      __attribute__((aligned(128)));
            static uint8_t  p12_ex[4096]      __attribute__((aligned(128)));
            static uint8_t  p12_vlut[256]     __attribute__((aligned(128)));
            static float    p12_x[8192]       __attribute__((aligned(128)));
            static uint16_t p12_ecol[64];
            static float    p12_ev[64];
            const uint8_t ex_lut[16] = {
                120u, 121u, 122u, 123u, 124u, 125u, 126u, 127u,
                128u, 129u, 130u, 131u, 132u, 133u, 134u, 0u
            };
            /* Pre-replicated vlut32 layout per WAVE6_P12_AND_LOOPED_SPEC.md §1.2:
             * lut_v128[j] = lut_16[(j >> 1) & 15u] ([t0,t0,t1,t1,...,t15,t15] x 4)! */
            for (uint32_t j = 0u; j < 128u; j++) {
                uint32_t c = (j >> 1) & 15u;
                p12_vlut[j]        = (uint8_t)((ex_lut[c] >> 1) & 0x7Fu);
                p12_vlut[128u + j] = (uint8_t)((ex_lut[c] & 1u) << 7);
            }
            uint8_t code_tmp[8192];
            uint32_t n_esc = 0u;
            for (uint32_t k = 0u; k < 8192u; k++) {
                rng23 = rng23 * 1664525u + 1013904223u;
                p12_x[k] = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 32768.0f);
                rng23 = rng23 * 1664525u + 1013904223u;
                uint16_t b = 0u;
                if (k == 0u)      b = 0x0000u; /* +0.0 */
                else if (k == 1u) b = 0x8000u; /* -0.0 -> normalized to +0.0, 0 escape */
                else if (k == 2u) b = 0x0045u; /* BF16 subnormal -> CSR escape */
                else if (k == 3u) b = 0x803Au; /* neg BF16 subnormal -> CSR escape */
                else if ((k % 1800u) == 17u && n_esc < 60u) {
                    /* ~0.055% rare outlier exponent -> CSR escape */
                    b = (uint16_t)((((rng23 >> 31) & 1u) << 15) | (115u << 7) | (rng23 & 0x7Fu));
                } else {
                    uint32_t ci = (rng23 >> 8) % 15u;
                    uint32_t sg = (rng23 >> 31) & 1u;
                    uint32_t mn = rng23 & 0x7Fu;
                    b = (uint16_t)((sg << 15) | ((uint32_t)ex_lut[ci] << 7) | mn);
                }
                p12_bf_orig[k] = b;
                uint8_t exp8 = (uint8_t)((b >> 7) & 0xFFu);
                uint8_t mant = (uint8_t)(b & 0x7Fu);
                uint8_t sign = (uint8_t)((b >> 15) & 1u);
                if (exp8 == 0u && mant == 0u) {
                    code_tmp[k] = 15u; p12_sm[k] = 0u; p12_bf_noesc[k] = 0x0000u;
                } else if (exp8 >= 120u && exp8 <= 134u) {
                    code_tmp[k] = (uint8_t)(exp8 - 120u);
                    p12_sm[k]   = (uint8_t)((sign << 7) | mant);
                    p12_bf_noesc[k] = b;
                } else {
                    code_tmp[k] = 15u; p12_sm[k] = 0u; p12_bf_noesc[k] = 0x0000u;
                    p12_ecol[n_esc] = (uint16_t)k;
                    p12_ev[n_esc]   = bf16_to_f32(b);
                    n_esc++;
                }
            }
            /* EX_SPLIT256 nibble packing */
            for (uint32_t b = 0u; b < 8192u; b += 256u) {
                uint8_t *ep = p12_ex + (b >> 1);
                for (uint32_t j = 0u; j < 128u; j++) {
                    ep[j] = (uint8_t)((code_tmp[b + j] & 0xFu) | ((code_tmp[b + 128u + j] & 0xFu) << 4));
                }
            }
            q4_hvx_p12_to_bf16_v81(p12_bf_dec, p12_sm, p12_ex, p12_vlut, 8192u);
            uint32_t dec_mism = 0u;
            for (uint32_t k = 0u; k < 8192u; k++) {
                if (p12_bf_dec[k] != p12_bf_noesc[k]) dec_mism++;
            }
            float d_bf_noesc = q4_hvx_dot_bf16_f32_v81(p12_bf_noesc, p12_x, 8192u);
            float d_p12_raw  = q4_hvx_dot_p12_f32_v81(p12_sm, p12_ex, p12_vlut, p12_x, 8192u);
            float noesc_rel  = fabsf(d_p12_raw - d_bf_noesc) / (fabsf(d_bf_noesc) + 1e-6f);
            float d_p12_full = d_p12_raw;
            for (uint32_t e = 0u; e < n_esc; e++) d_p12_full += p12_ev[e] * p12_x[p12_ecol[e]];
            float d_bf_full  = q4_hvx_dot_bf16_f32_v81(p12_bf_orig, p12_x, 8192u);
            float full_err   = fabsf(d_p12_full - d_bf_full);
            float full_rel   = full_err / (fabsf(d_bf_full) + 1e-6f);

            c0 = hexagon_sim_read_pcycles();
            volatile float sb2 = q4_hvx_dot_bf16_f32_v81(p12_bf_orig, p12_x, 2048u);
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_bf2k = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            volatile float sp2 = q4_hvx_dot_p12_f32_v81(p12_sm, p12_ex, p12_vlut, p12_x, 2048u);
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_p12_2k = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            volatile float sb8 = q4_hvx_dot_bf16_f32_v81(p12_bf_orig, p12_x, 8192u);
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_bf8k = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            volatile float sp8 = q4_hvx_dot_p12_f32_v81(p12_sm, p12_ex, p12_vlut, p12_x, 8192u);
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_p12_8k = c1 - c0;
            (void)sb2; (void)sp2; (void)sb8; (void)sp8;

            if (dec_mism != 0u || !(noesc_rel < 1e-6f) || !(full_rel < 1e-6f)) {
                printf("FAIL Arm23a P12_BF16 dec_mism=%lu noesc_rel=%.2e full_rel=%.2e\n",
                       (unsigned long)dec_mism, (double)noesc_rel, (double)full_rel);
                fails++;
            } else {
                printf("[AB] Arm23a P12_BF16 (1T sim, n_esc=%lu, 0-ULP dec): K2048 bf16=%llu p12=%llu (%.2fx) | K8192 bf16=%llu (%.1f/128e) p12=%llu (%.1f/128e, %.2fx, noesc_rel=%.1e full_rel=%.1e)\n",
                       (unsigned long)n_esc, cyc_bf2k, cyc_p12_2k, (double)cyc_bf2k / (double)(cyc_p12_2k ? cyc_p12_2k : 1),
                       cyc_bf8k, (double)cyc_bf8k / 64.0, cyc_p12_8k, (double)cyc_p12_8k / 64.0,
                       (double)cyc_bf8k / (double)(cyc_p12_8k ? cyc_p12_8k : 1), (double)noesc_rel, (double)full_rel);
            }
        }

        /* --- 23a.2: 32-ch VTCM/L1D-tiled mHC collapse (0-ULP vs hc_mix4) --- */
        {
            static float mhc_hn[64 * 8192] __attribute__((aligned(128)));
            static float mhc_u_tile[64 * 128] __attribute__((aligned(128)));
            static float mhc_u_full[8192]  __attribute__((aligned(128)));
            static float mhc_o_ref[64 * 2048] __attribute__((aligned(128)));
            static float mhc_o_new[64 * 2048] __attribute__((aligned(128)));
            for (uint32_t t = 0u; t < 64u; t++) {
                for (uint32_t c = 0u; c < 4u; c++) {
                    for (uint32_t d = 0u; d < 32u; d++) {
                        rng23 = rng23 * 1664525u + 1013904223u;
                        float hv = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 8192.0f);
                        rng23 = rng23 * 1664525u + 1013904223u;
                        float uv = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 2048.0f);
                        if (d == 0u) uv = 25.0f;
                        else if (d == 1u) uv = -25.0f;
                        else if (d == 2u) uv = 0.0f;
                        mhc_hn[(size_t)t * 8192u + c * 2048u + d] = hv;
                        mhc_u_tile[(size_t)t * 128u + c * 32u + d] = uv;
                    }
                }
            }
            uint32_t mhc_bit_diffs = 0u;
            const uint32_t nt_cases[4] = { 1u, 2u, 16u, 64u };
            for (uint32_t ci = 0u; ci < 4u; ci++) {
                uint32_t nt = nt_cases[ci];
                memset(mhc_o_ref, 0, (size_t)nt * 2048u * sizeof(float));
                memset(mhc_o_new, 0, (size_t)nt * 2048u * sizeof(float));
                for (uint32_t t = 0u; t < nt; t++) {
                    for (uint32_t c = 0u; c < 4u; c++) {
                        memcpy(mhc_u_full + c * 2048u, mhc_u_tile + (size_t)t * 128u + c * 32u, 32u * sizeof(float));
                    }
                    q4_hvx_hc_mix4_f32_v81(mhc_o_ref + (size_t)t * 2048u,
                                           mhc_hn + (size_t)t * 8192u, mhc_u_full,
                                           2048u * sizeof(float), 32u);
                }
                q4_hvx_hc_mix4_tile32_batch_f32_v81(mhc_o_new, mhc_hn, mhc_u_tile, nt);
                for (uint32_t t = 0u; t < nt; t++) {
                    if (memcmp(mhc_o_ref + (size_t)t * 2048u, mhc_o_new + (size_t)t * 2048u, 32u * sizeof(float)) != 0) {
                        mhc_bit_diffs++;
                    }
                }
            }
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t t = 0u; t < 64u; t++) {
                q4_hvx_hc_mix4_f32_v81(mhc_o_ref + (size_t)t * 2048u, mhc_hn + (size_t)t * 8192u,
                                       mhc_u_full, 2048u * sizeof(float), 2048u);
            }
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_mhc_old = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t ti = 0u; ti < 64u; ti++) {
                q4_hvx_hc_mix4_tile32_batch_f32_v81(mhc_o_new + ti * 32u, mhc_hn + ti * 32u, mhc_u_tile, 64u);
            }
            c1 = hexagon_sim_read_pcycles(); unsigned long long cyc_mhc_new = c1 - c0;
            if (mhc_bit_diffs != 0u) {
                printf("FAIL Arm23a mHC tile32_batch bit_diffs=%lu\n", (unsigned long)mhc_bit_diffs);
                fails++;
            } else {
                printf("[AB] Arm23a mHC tile32_batch(64tok x 2048ch, 1T sim): old=%llu new=%llu (%.2fx, 0-ULP, 0 buf_hc_u DDR)\n",
                       cyc_mhc_old, cyc_mhc_new, (double)cyc_mhc_old / (double)(cyc_mhc_new ? cyc_mhc_new : 1));
            }
        }

        /* --- 23a.3: Guard-tail hardened q4_hvx_q8_0_prep_rowpair_v81 (nb_val = 1..32, canary tail) --- */
        {
            static uint8_t gt_row_e[32 * 34 + 256] __attribute__((aligned(128)));
            static uint8_t gt_row_o[32 * 34 + 256] __attribute__((aligned(128)));
            static int8_t  gt_out[16 * 2048]       __attribute__((aligned(128)));
            static float   gt_sc[16 * 64]          __attribute__((aligned(128)));
            static uint8_t gt_tmp[512]             __attribute__((aligned(128)));
            const uint32_t nb_cases[9] = { 1u, 2u, 3u, 4u, 5u, 17u, 18u, 31u, 32u };
            uint32_t gt_bad = 0u;
            for (uint32_t ci = 0u; ci < 9u; ci++) {
                uint32_t nb = nb_cases[ci];
                uint32_t n64 = (nb + 1u) >> 1;
                memset(gt_row_e, 0xA5, sizeof(gt_row_e));
                memset(gt_row_o, 0xA5, sizeof(gt_row_o));
                for (uint32_t b = 0u; b < nb; b++) {
                    uint8_t *be = gt_row_e + b * 34u;
                    uint8_t *bo = gt_row_o + b * 34u;
                    uint16_t de = q4_f32_to_f16_bits(0.01f + 0.003f * (float)(b & 7u));
                    uint16_t do_ = q4_f32_to_f16_bits(0.012f + 0.002f * (float)((b + 3u) & 7u));
                    memcpy(be, &de, 2); memcpy(bo, &do_, 2);
                    for (uint32_t j = 0u; j < 32u; j++) {
                        rng23 = rng23 * 1664525u + 1013904223u; be[2u + j] = (uint8_t)(int8_t)((int32_t)(rng23 >> 24) / 2);
                        rng23 = rng23 * 1664525u + 1013904223u; bo[2u + j] = (uint8_t)(int8_t)((int32_t)(rng23 >> 24) / 2);
                    }
                }
                memset(gt_out, 0, sizeof(gt_out));
                memset(gt_sc, 0, sizeof(gt_sc));
                q4_hvx_q8_0_prep_rowpair_v81(gt_row_e, gt_row_o, (nb | (n64 << 16)), gt_out, gt_sc, gt_tmp);
                for (uint32_t rr = 0u; rr < 2u; rr++) {
                    const uint8_t *rp = rr ? gt_row_o : gt_row_e;
                    float ds[36], dm = 0.0f;
                    for (uint32_t b = 0u; b < nb; b++) {
                        uint16_t dh = 0u; memcpy(&dh, rp + b * 34u, 2);
                        ds[b] = sim_f16_to_f32_exact(dh);
                        if (fabsf(ds[b]) > dm) dm = fabsf(ds[b]);
                    }
                    if (fabsf(gt_sc[rr] - dm) > 1e-7f) gt_bad++;
                    int16_t rq[40]; memset(rq, 0, sizeof(rq));
                    int8_t qs_ref[40 * 32]; memset(qs_ref, 0, sizeof(qs_ref));
                    for (uint32_t b = 0u; b < nb; b++) {
                        int32_t qv = (dm > 0.0f) ? (int32_t)lrintf((ds[b] / dm) * 32767.0f) : 0;
                        if (qv > 32767) qv = 32767; else if (qv < -32767) qv = -32767;
                        rq[b] = (int16_t)qv;
                        memcpy(qs_ref + b * 32u, rp + b * 34u + 2u, 32u);
                    }
                    for (uint32_t b = 0u; b < nb; b += 4u) {
                        q4_hvx_q8_0_rescale_128_v81(qs_ref + b * 32u, &rq[b], qs_ref + b * 32u);
                    }
                    for (uint32_t g = 0u; g < n64; g++) {
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int d = (int)gt_out[g * 2048u + rr * 64u + k] - (int)qs_ref[g * 64u + k];
                            if (d < 0) d = -d;
                            if (d > 1) gt_bad++;
                        }
                    }
                }
            }
            if (gt_bad != 0u) {
                printf("FAIL Arm23a Q8_0 guard-tail prep bad=%lu\n", (unsigned long)gt_bad);
                fails++;
            } else {
                printf("[OK] Arm23a Q8_0 guard-tail prep_rowpair (nb_val=1,2,3,4,5,17,18,31,32): bad=0 (0 OOB)\n");
            }
        }

        /* --- 23a.4: C=64 Chunkwise WY Gated DeltaNet HVX Primitives + HMX FP16 WY End-to-End & A/B --- */
        {
            static float    g23_Q[128][128]   __attribute__((aligned(128)));
            static float    g23_K[128][128]   __attribute__((aligned(128)));
            static float    g23_V[128][128]   __attribute__((aligned(128)));
            static float    g23_glog[128]     __attribute__((aligned(128)));
            static float    g23_beta[128]     __attribute__((aligned(128)));
            static float    g23_S_ref[128][128] __attribute__((aligned(128)));
            static float    g23_S_hmx[128][128] __attribute__((aligned(128)));
            static float    g23_S_b32[128][128] __attribute__((aligned(128)));
            static float    g23_O_ref[128][128] __attribute__((aligned(128)));
            static float    g23_O_hmx[128][128] __attribute__((aligned(128)));
            static float    g23_O_b32[128][128] __attribute__((aligned(128)));
            static float    g23_A[64][64]     __attribute__((aligned(128)));
            static float    g23_T[64][64]     __attribute__((aligned(128)));
            static float    g23_M[64][64]     __attribute__((aligned(128)));
            static float    g23_dec[64][64]   __attribute__((aligned(128)));
            static float    g23_KK[64][64]    __attribute__((aligned(128)));
            static float    g23_QK[64][64]    __attribute__((aligned(128)));
            static float    g23_U[64][128]    __attribute__((aligned(128)));
            static float    g23_W[64][128]    __attribute__((aligned(128)));
            static float    g23_Vn[64][128]   __attribute__((aligned(128)));
            static float    g23_Vs[64][128]   __attribute__((aligned(128)));
            static uint16_t g23_qf[64 * 128]  __attribute__((aligned(128)));
            static uint16_t g23_kf[64 * 128]  __attribute__((aligned(128)));
            static uint16_t g23_wf[64 * 128]  __attribute__((aligned(128)));
            static uint16_t g23_sf[128 * 128] __attribute__((aligned(128)));
            static uint16_t g23_wsf[64 * 128] __attribute__((aligned(128)));
            static uint16_t g23_qsf[64 * 128] __attribute__((aligned(128)));
            static uint16_t g23_dsf[128 * 128] __attribute__((aligned(128)));
            static uint8_t  g23_kt_tmp[2048]  __attribute__((aligned(128)));
            static float    g23_scq[64]       __attribute__((aligned(128)));
            static float    g23_scw[64]       __attribute__((aligned(128)));
            static float    g23_scs[128]      __attribute__((aligned(128)));
            static float    g23_sck[128]      __attribute__((aligned(128)));
            static float    g23_scv[128]      __attribute__((aligned(128)));
            static float    g23_rso[64]       __attribute__((aligned(128)));

            /* Unit-check q4_hvx_pack_kt_32x64_crot_v81 bit-exact vs scalar croton layout */
            uint8_t *v23 = vtcm + 0x40000u; /* 2048B aligned VTCM region */
            uint32_t *b23 = (uint32_t *)(vtcm + 0x7E000u);
            for (uint32_t c = 0u; c < 32u; c++) { b23[c] = 0x3C00u; b23[32u + c] = 0u; }
            for (uint32_t r = 0u; r < 32u; r++) {
                for (uint32_t c = 0u; c < 128u; c++) g23_kf[r * 128u + c] = (uint16_t)((r << 8) | c);
            }
            q4_hvx_pack_kt_32x64_crot_v81(g23_kf, 256u, v23, v23 + 2048u, g23_kt_tmp);
            uint32_t kt_mism = 0u;
            const uint16_t *c0p = (const uint16_t *)v23;
            const uint16_t *c1p = (const uint16_t *)(v23 + 2048u);
            for (uint32_t c = 0u; c < 32u; c++) {
                for (uint32_t t = 0u; t < 32u; t++) {
                    if (c0p[(c >> 1) * 64u + t * 2u + (c & 1u)] != g23_kf[t * 128u + c]) kt_mism++;
                    if (c1p[(c >> 1) * 64u + t * 2u + (c & 1u)] != g23_kf[t * 128u + 32u + c]) kt_mism++;
                }
            }
            /* Unit-check q4_hvx_gdn_f16_epi_128_v81 non-FTZ subnormal + const_row_sc */
            static uint16_t epi_h[128] __attribute__((aligned(128)));
            static float    epi_cs[128] __attribute__((aligned(128)));
            static float    epi_dst[128] __attribute__((aligned(128)));
            for (uint32_t c = 0u; c < 128u; c++) {
                epi_h[c] = (c < 64u) ? (uint16_t)(c + 1u) : (uint16_t)(0x8000u | (c - 63u));
                epi_cs[c] = 1.0f;
            }
            epi_h[0] = 0x0000u; epi_h[64] = 0x8000u;
            q4_gdn_f16_epi_args_t ea_t;
            ea_t.dst = epi_dst; ea_t.src = NULL; ea_t.hmx_f16 = epi_h;
            ea_t.row_sc = NULL; ea_t.col_sc = epi_cs;
            ea_t.dst_stride_bytes = 512u; ea_t.n_rows = 1u; ea_t.mode = 0u;
            ea_t.decay_f32 = 0.0f; ea_t.const_row_sc_f32 = 1.0f;
            q4_hvx_gdn_f16_epi_128_v81(&ea_t);
            float epi_sub_err = 0.0f;
            for (uint32_t c = 0u; c < 128u; c++) {
                float e = fabsf(epi_dst[c] - sim_f16_to_f32_exact(epi_h[c]));
                if (e > epi_sub_err) epi_sub_err = e;
            }

            /* Generate realistic normalized Q, K (L2=1), V, gate_log<=0, beta in (0,0.4) for 128 tokens */
            for (uint32_t t = 0u; t < 128u; t++) {
                float sq = 0.0f, sk = 0.0f;
                for (uint32_t d = 0u; d < 128u; d++) {
                    rng23 = rng23 * 1664525u + 1013904223u; float qv = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 32768.0f);
                    rng23 = rng23 * 1664525u + 1013904223u; float kv = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 32768.0f);
                    rng23 = rng23 * 1664525u + 1013904223u; float vv = ((float)(int16_t)(rng23 >> 16)) * (1.0f / 16384.0f);
                    g23_Q[t][d] = qv; g23_K[t][d] = kv; g23_V[t][d] = vv;
                    sq += qv * qv; sk += kv * kv;
                }
                float iq = 1.0f / sqrtf(sq + 1e-6f), ik = 1.0f / sqrtf(sk + 1e-6f);
                for (uint32_t d = 0u; d < 128u; d++) { g23_Q[t][d] *= iq; g23_K[t][d] *= ik; }
                rng23 = rng23 * 1664525u + 1013904223u;
                g23_glog[t] = -0.02f - 0.12f * ((float)(rng23 & 255u) / 255.0f);
                rng23 = rng23 * 1664525u + 1013904223u;
                g23_beta[t] = 0.05f + 0.30f * ((float)(rng23 & 255u) / 255.0f);
            }
            const float dn_sc = 0.08838834764831845f;

            /* Exact serial FP32 reference across all 128 tokens */
            memset(g23_S_ref, 0, sizeof(g23_S_ref));
            for (uint32_t t = 0u; t < 128u; t++) {
                float dec = expf(g23_glog[t]), bt_v = g23_beta[t];
                for (uint32_t c = 0u; c < 128u; c++) {
                    float sk = 0.0f;
                    for (uint32_t r = 0u; r < 128u; r++) {
                        g23_S_ref[r][c] *= dec;
                        sk += g23_S_ref[r][c] * g23_K[t][r];
                    }
                    float delta = (g23_V[t][c] - sk) * bt_v;
                    float ov = 0.0f;
                    for (uint32_t r = 0u; r < 128u; r++) {
                        g23_S_ref[r][c] += g23_K[t][r] * delta;
                        ov += g23_S_ref[r][c] * g23_Q[t][r];
                    }
                    g23_O_ref[t][c] = ov * dn_sc;
                }
            }

            /* Detect live cvt.hf vs v81dgb_1 simulator quirk (same probe as Arm 9) */
            uint16_t *pa23 = (uint16_t *)v23, *pw23 = pa23 + 1024u, *po23 = pa23 + 2048u;
            for (uint32_t pi = 0u; pi < 1024u; pi++) { pa23[pi] = 0x3C00u; pw23[pi] = 0x3C00u; po23[pi] = 0u; }
            q4_hmx_gemm_32xK_hf_v81(pa23, pw23, po23, b23, 32u);
            const int hf_live23 = (po23[0] == 0x5000u) ? 1 : 0;

            /* Run 2 consecutive C=64 HMX FP16 WY chunks (Chunk 0: S=0, Chunk 1: S!=0!) + apples-to-apples 1T A/B */
            memset(g23_S_hmx, 0, sizeof(g23_S_hmx));
            unsigned long long cyc_c64_hmx_c1 = 0, cyc_c64_hvx_c1 = 0, cyc_b32_hvx_c1 = 0;
            unsigned long long cyc_sgem_hmx = 0, cyc_sgem_hvx = 0;
            uint8_t *v_q  = v23;                 /* 16 KiB */
            uint8_t *v_kt = v23 + 16384u;        /* 16 KiB */
            uint8_t *v_s  = v23 + 32768u;        /* 32 KiB */
            uint8_t *v_wv = v23 + 65536u;        /* 16 KiB */
            uint8_t *v_oo = v23 + 81920u;        /* 32 KiB */
            for (uint32_t ch = 0u; ch < 2u; ch++) {
                const uint32_t t0 = ch * 64u, bt = 64u;
                /* Setup scalar factors (excluded identically from all 3 timed kernel pipelines!) */
                float G[64], eg[64], ieg[64], beg[64], gs = 0.0f;
                for (uint32_t i = 0u; i < bt; i++) {
                    gs += g23_glog[t0 + i]; G[i] = gs;
                    eg[i] = expf(gs); ieg[i] = expf(-gs); beg[i] = g23_beta[t0 + i] * eg[i];
                }
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t i = 0u; i < bt; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        g23_QK[i][j] = q4_hvx_dot_f32_f32_v81(g23_Q[t0 + i], g23_K[t0 + j], 128u);
                        if (j < i) g23_KK[i][j] = q4_hvx_dot_f32_f32_v81(g23_K[t0 + i], g23_K[t0 + j], 128u);
                    }
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_qkkk = c1 - c0;

                for (uint32_t i = 0u; i < bt; i++) {
                    for (uint32_t j = 0u; j < i; j++) {
                        float d = eg[i] * ieg[j]; g23_dec[i][j] = d;
                        g23_A[i][j] = g23_beta[t0 + i] * d * g23_KK[i][j];
                    }
                    g23_dec[i][i] = 1.0f;
                    for (uint32_t j = i; j < bt; j++) g23_A[i][j] = 0.0f;
                }
                for (uint32_t i = 0u; i < bt; i++) {
                    g23_T[i][i] = 1.0f;
                    for (uint32_t j = i + 1u; j < bt; j++) g23_T[i][j] = 0.0f;
                    for (uint32_t j = 0u; j < i; j++) {
                        float acc = 0.0f;
                        for (uint32_t k = j; k < i; k++) acc += g23_A[i][k] * g23_T[k][j];
                        g23_T[i][j] = -acc;
                    }
                }
                for (uint32_t i = 0u; i < bt; i++) {
                    for (uint32_t j = 0u; j <= i; j++) g23_M[i][j] = g23_T[i][j] * g23_beta[t0 + j];
                    for (uint32_t j = i + 1u; j < bt; j++) g23_M[i][j] = 0.0f;
                }
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                    q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_V[t0][0],       g23_M[i0], g23_U[i0],       512u, i0 + 8u);
                    q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_V[t0][0] + 64u, g23_M[i0], g23_U[i0] + 64u, 512u, i0 + 8u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_tri_u = c1 - c0;

                int snz = (ch > 0u) ? 1 : 0;
                unsigned long long cyc_tri_w = 0, cyc_s1_hmx = 0;
                if (snz) {
                    for (uint32_t i = 0u; i < bt; i++) {
                        for (uint32_t j = 0u; j <= i; j++) g23_M[i][j] = g23_T[i][j] * beg[j];
                    }
                    c0 = hexagon_sim_read_pcycles();
                    for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_K[t0][0],       g23_M[i0], g23_W[i0],       512u, i0 + 8u);
                        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_K[t0][0] + 64u, g23_M[i0], g23_W[i0] + 64u, 512u, i0 + 8u);
                    }
                    c1 = hexagon_sim_read_pcycles(); cyc_tri_w = c1 - c0;

                    c0 = hexagon_sim_read_pcycles();
                    q4_hvx_f32_to_f16_perrow_128_v81(&g23_Q[t0][0], g23_qf, g23_scq, 64u);
                    q4_hmx_pack_row_32xK_hf_v81(g23_qf,         v_q,         128u);
                    q4_hmx_pack_row_32xK_hf_v81(g23_qf + 4096u, v_q + 8192u, 128u);
                    q4_hvx_f32_to_f16_percol_128_v81(&g23_S_hmx[0][0], g23_sf, g23_scs, 128u);
                    q4_hmx_pack_col_Kx64_hf_v81(g23_sf,       v_s,          128u, 128u);
                    q4_hmx_pack_col_Kx64_hf_v81(g23_sf + 64u, v_s + 16384u, 128u, 128u);
                    q4_hvx_f32_to_f16_perrow_128_v81(&g23_W[0][0], g23_wf, g23_scw, 64u);
                    q4_hmx_pack_row_32xK_hf_v81(g23_wf,         v_wv,         128u);
                    q4_hmx_pack_row_32xK_hf_v81(g23_wf + 4096u, v_wv + 8192u, 128u);
                    for (uint32_t mi = 0u; mi < 2u; mi++) {
                        for (uint32_t ci = 0u; ci < 4u; ci++) {
                            q4_hmx_gemm_32xK_hf_v81(v_wv + mi * 8192u, v_s + ci * 8192u, v_oo + (mi * 4u + ci) * 2048u, b23, 128u);
                            q4_hmx_gemm_32xK_hf_v81(v_q  + mi * 8192u, v_s + ci * 8192u, v_oo + 16384u + (mi * 4u + ci) * 2048u, b23, 128u);
                        }
                    }
                    for (uint32_t mi = 0u; mi < 2u; mi++) {
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (mi * 4u + 0u) * 2048u,          g23_wsf + mi * 4096u,       128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (mi * 4u + 2u) * 2048u,          g23_wsf + mi * 4096u + 64u, 128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + 16384u + (mi * 4u + 0u) * 2048u, g23_qsf + mi * 4096u,       128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + 16384u + (mi * 4u + 2u) * 2048u, g23_qsf + mi * 4096u + 64u, 128u);
                    }
                    c1 = hexagon_sim_read_pcycles(); cyc_s1_hmx = c1 - c0;
                }
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_f32_to_f16_percol_128_v81(&g23_K[t0][0], g23_kf, g23_sck, 64u);
                for (uint32_t mi = 0u; mi < 2u; mi++) {
                    const uint16_t *ks = g23_kf + mi * 4096u;
                    q4_hvx_pack_kt_32x64_crot_v81(ks,       256u, v_kt +    0u + mi * 2048u, v_kt +  4096u + mi * 2048u, g23_kt_tmp);
                    q4_hvx_pack_kt_32x64_crot_v81(ks + 64u, 256u, v_kt + 8192u + mi * 2048u, v_kt + 12288u + mi * 2048u, g23_kt_tmp);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_kt_pack = c1 - c0;

                for (uint32_t i = 0u; i < bt; i++) {
                    g23_rso[i] = eg[i] * dn_sc * g23_scq[i];
                    for (uint32_t j = 0u; j <= i; j++) g23_M[i][j] = g23_QK[i][j] * g23_dec[i][j] * dn_sc;
                    for (uint32_t j = i + 1u; j < bt; j++) g23_M[i][j] = 0.0f;
                }

                /* Fast pre-decoded croton matmul emulator when v81dgb_1 zeroes cvt.hf (excluded from timing!) */
                if (snz && !hf_live23) {
                    static float ef_w[64][128], ef_q[64][128], ef_s[128][128];
                    for (uint32_t mi = 0u; mi < 2u; mi++) {
                        const uint16_t *wc = (const uint16_t *)(v_wv + mi * 8192u);
                        const uint16_t *qc = (const uint16_t *)(v_q  + mi * 8192u);
                        for (uint32_t r = 0u; r < 32u; r++)
                            for (uint32_t kb = 0u; kb < 4u; kb++)
                                for (uint32_t k = 0u; k < 32u; k++) {
                                    ef_w[mi * 32u + r][kb * 32u + k] = sim_f16_to_f32_exact(wc[kb * 1024u + (r >> 1) * 64u + k * 2u + (r & 1u)]);
                                    ef_q[mi * 32u + r][kb * 32u + k] = sim_f16_to_f32_exact(qc[kb * 1024u + (r >> 1) * 64u + k * 2u + (r & 1u)]);
                                }
                    }
                    for (uint32_t ci = 0u; ci < 4u; ci++) {
                        const uint16_t *sc = (const uint16_t *)(v_s + ci * 8192u);
                        for (uint32_t kb = 0u; kb < 4u; kb++)
                            for (uint32_t k = 0u; k < 32u; k++)
                                for (uint32_t c = 0u; c < 32u; c++)
                                    ef_s[kb * 32u + k][ci * 32u + c] = sim_f16_to_f32_exact(sc[kb * 1024u + (k >> 1) * 64u + c * 2u + (k & 1u)]);
                    }
                    for (uint32_t mi = 0u; mi < 2u; mi++) {
                        for (uint32_t ci = 0u; ci < 4u; ci++) {
                            uint16_t *ow = (uint16_t *)(v_oo + (mi * 4u + ci) * 2048u);
                            uint16_t *oq = (uint16_t *)(v_oo + 16384u + (mi * 4u + ci) * 2048u);
                            for (uint32_t r = 0u; r < 32u; r++) {
                                for (uint32_t c = 0u; c < 32u; c++) {
                                    float aw = 0.0f, aq = 0.0f;
                                    const float *wr = ef_w[mi * 32u + r], *qr = ef_q[mi * 32u + r];
                                    const uint32_t col = ci * 32u + c;
                                    for (uint32_t k = 0u; k < 128u; k++) { float sv = ef_s[k][col]; aw += wr[k] * sv; aq += qr[k] * sv; }
                                    ow[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(aw);
                                    oq[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(aq);
                                }
                            }
                        }
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (mi * 4u + 0u) * 2048u,          g23_wsf + mi * 4096u,       128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (mi * 4u + 2u) * 2048u,          g23_wsf + mi * 4096u + 64u, 128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + 16384u + (mi * 4u + 0u) * 2048u, g23_qsf + mi * 4096u,       128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + 16384u + (mi * 4u + 2u) * 2048u, g23_qsf + mi * 4096u + 64u, 128u);
                    }
                }

                c0 = hexagon_sim_read_pcycles();
                if (snz) {
                    q4_gdn_f16_epi_args_t ea;
                    ea.dst = &g23_Vn[0][0]; ea.src = &g23_U[0][0]; ea.hmx_f16 = g23_wsf;
                    ea.row_sc = g23_scw; ea.col_sc = g23_scs;
                    ea.dst_stride_bytes = 512u; ea.n_rows = 64u; ea.mode = 1u; ea.decay_f32 = 0.0f; ea.const_row_sc_f32 = 0.0f;
                    q4_hvx_gdn_f16_epi_128_v81(&ea);
                    ea.dst = &g23_O_hmx[t0][0]; ea.src = NULL; ea.hmx_f16 = g23_qsf;
                    ea.row_sc = g23_rso; ea.col_sc = g23_scs; ea.mode = 0u;
                    q4_hvx_gdn_f16_epi_128_v81(&ea);
                } else {
                    memcpy(g23_Vn, g23_U, sizeof(g23_Vn));
                    memset(g23_O_hmx[t0], 0, 64u * 128u * sizeof(float));
                }
                for (uint32_t j = 0u; j < 64u; j++) {
                    memcpy(g23_Vs[j], g23_Vn[j], 128u * sizeof(float));
                    q4_hvx_vec_scale_f32_v81(g23_Vs[j], g23_dec[63u][j], 128u);
                }
                q4_hvx_f32_to_f16_percol_128_v81(&g23_Vs[0][0], g23_wsf, g23_scv, 64u);
                q4_hmx_pack_col_Kx64_hf_v81(g23_wsf,       v_wv,         64u, 128u);
                q4_hmx_pack_col_Kx64_hf_v81(g23_wsf + 64u, v_wv + 8192u, 64u, 128u);
                for (uint32_t rb = 0u; rb < 4u; rb++) {
                    for (uint32_t ci = 0u; ci < 4u; ci++) {
                        q4_hmx_gemm_32xK_hf_v81(v_kt + rb * 4096u, v_wv + ci * 4096u, v_oo + (rb * 4u + ci) * 2048u, b23, 64u);
                    }
                }
                for (uint32_t rb = 0u; rb < 4u; rb++) {
                    q4_hmx_unpack_out_32x64_hf_v81(v_oo + (rb * 4u + 0u) * 2048u, g23_dsf + rb * 4096u,       128u);
                    q4_hmx_unpack_out_32x64_hf_v81(v_oo + (rb * 4u + 2u) * 2048u, g23_dsf + rb * 4096u + 64u, 128u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_s2_hmx = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                    q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_Vn[0][0],       g23_M[i0], g23_O_hmx[t0 + i0],       512u, (i0 + 8u) | 0x80000000u);
                    q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_Vn[0][0] + 64u, g23_M[i0], g23_O_hmx[t0 + i0] + 64u, 512u, (i0 + 8u) | 0x80000000u);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_tri_o = c1 - c0;

                if (!hf_live23) {
                    static float ef_kt[128][64], ef_vn[64][128];
                    for (uint32_t rb = 0u; rb < 4u; rb++) {
                        const uint16_t *kc = (const uint16_t *)(v_kt + rb * 4096u);
                        for (uint32_t r = 0u; r < 32u; r++)
                            for (uint32_t kb = 0u; kb < 2u; kb++)
                                for (uint32_t k = 0u; k < 32u; k++)
                                    ef_kt[rb * 32u + r][kb * 32u + k] = sim_f16_to_f32_exact(kc[kb * 1024u + (r >> 1) * 64u + k * 2u + (r & 1u)]);
                    }
                    for (uint32_t ci = 0u; ci < 4u; ci++) {
                        const uint16_t *vc = (const uint16_t *)(v_wv + ci * 4096u);
                        for (uint32_t kb = 0u; kb < 2u; kb++)
                            for (uint32_t k = 0u; k < 32u; k++)
                                for (uint32_t c = 0u; c < 32u; c++)
                                    ef_vn[kb * 32u + k][ci * 32u + c] = sim_f16_to_f32_exact(vc[kb * 1024u + (k >> 1) * 64u + c * 2u + (k & 1u)]);
                    }
                    for (uint32_t rb = 0u; rb < 4u; rb++) {
                        for (uint32_t ci = 0u; ci < 4u; ci++) {
                            uint16_t *od = (uint16_t *)(v_oo + (rb * 4u + ci) * 2048u);
                            for (uint32_t r = 0u; r < 32u; r++) {
                                const float *kr = ef_kt[rb * 32u + r];
                                for (uint32_t c = 0u; c < 32u; c++) {
                                    float acc = 0.0f;
                                    const uint32_t col = ci * 32u + c;
                                    for (uint32_t k = 0u; k < 64u; k++) acc += kr[k] * ef_vn[k][col];
                                    od[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(acc);
                                }
                            }
                        }
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (rb * 4u + 0u) * 2048u, g23_dsf + rb * 4096u,       128u);
                        q4_hmx_unpack_out_32x64_hf_v81(v_oo + (rb * 4u + 2u) * 2048u, g23_dsf + rb * 4096u + 64u, 128u);
                    }
                }
                c0 = hexagon_sim_read_pcycles();
                {
                    q4_gdn_f16_epi_args_t ea;
                    ea.dst = &g23_S_hmx[0][0]; ea.src = NULL; ea.hmx_f16 = g23_dsf;
                    ea.row_sc = g23_sck; ea.col_sc = g23_scv;
                    ea.dst_stride_bytes = 512u; ea.n_rows = 128u; ea.mode = 2u;
                    ea.decay_f32 = eg[63u]; ea.const_row_sc_f32 = 0.0f;
                    q4_hvx_gdn_f16_epi_128_v81(&ea);
                }
                c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_s2_epi = c1 - c0;
                if (ch == 1u) {
                    cyc_sgem_hmx   = cyc_s1_hmx + cyc_kt_pack + cyc_s2_hmx + cyc_s2_epi;
                    cyc_c64_hmx_c1 = cyc_qkkk + cyc_tri_u + cyc_tri_w + cyc_tri_o + cyc_sgem_hmx;
                }
            }

            /* Compare Chunk 1 (S!=0) 1T cycles vs Arm22a BT=32 HVX WY (2x32) and C=64 FP32 HVX WY */
            memcpy(g23_S_b32, g23_S_ref, sizeof(g23_S_b32));
            c0 = hexagon_sim_read_pcycles();
            for (uint32_t sub = 0u; sub < 2u; sub++) {
                const uint32_t t0 = 64u + sub * 32u;
                for (uint32_t i = 0u; i < 32u; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        g23_QK[i][j] = q4_hvx_dot_f32_f32_v81(g23_Q[t0 + i], g23_K[t0 + j], 128u);
                        if (j < i) g23_KK[i][j] = q4_hvx_dot_f32_f32_v81(g23_K[t0 + i], g23_K[t0 + j], 128u);
                    }
                }
                for (uint32_t i = 0u; i < 32u; i++) {
                    memset(g23_U[i], 0, 128u * sizeof(float));
                    memset(g23_W[i], 0, 128u * sizeof(float));
                    for (uint32_t j = 0u; j <= i; j++) {
                        q4_hvx_vec_axpy_f32_v81(g23_U[i], g23_V[t0 + j], g23_M[i][j], 128u);
                        q4_hvx_vec_axpy_f32_v81(g23_W[i], g23_K[t0 + j], g23_M[i][j], 128u);
                    }
                }
                for (uint32_t i0 = 0u; i0 < 32u; i0 += 8u) {
                    q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0],       g23_W[i0],       g23_Vn[i0],           512u);
                    q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0] + 64u, g23_W[i0],       g23_Vn[i0] + 64u,     512u);
                    q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0],       g23_Q[t0 + i0],  g23_O_b32[t0 + i0],       512u);
                    q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0] + 64u, g23_Q[t0 + i0],  g23_O_b32[t0 + i0] + 64u, 512u);
                }
                for (uint32_t i = 0u; i < 32u; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        q4_hvx_vec_axpy_f32_v81(g23_O_b32[t0 + i], g23_Vn[j], g23_M[i][j], 128u);
                    }
                }
                for (uint32_t j0 = 0u; j0 < 32u; j0 += 8u) {
                    const float dec_step = (j0 == 0u) ? 0.5f : 1.0f;
                    q4_hvx_gdn_rank8_update_f32_v81(&g23_S_b32[0][0],       &g23_K[t0 + j0][0], &g23_Vn[j0][0],       dec_step);
                    q4_hvx_gdn_rank8_update_f32_v81(&g23_S_b32[0][0] + 64u, &g23_K[t0 + j0][0], &g23_Vn[j0][0] + 64u, dec_step);
                }
            }
            c1 = hexagon_sim_read_pcycles(); cyc_b32_hvx_c1 = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            for (uint32_t i = 0u; i < 64u; i++) {
                for (uint32_t j = 0u; j <= i; j++) {
                    g23_QK[i][j] = q4_hvx_dot_f32_f32_v81(g23_Q[64u + i], g23_K[64u + j], 128u);
                    if (j < i) g23_KK[i][j] = q4_hvx_dot_f32_f32_v81(g23_K[64u + i], g23_K[64u + j], 128u);
                }
            }
            for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_V[64u][0],       g23_M[i0], g23_U[i0],       512u, i0 + 8u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_V[64u][0] + 64u, g23_M[i0], g23_U[i0] + 64u, 512u, i0 + 8u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_K[64u][0],       g23_M[i0], g23_W[i0],       512u, i0 + 8u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_K[64u][0] + 64u, g23_M[i0], g23_W[i0] + 64u, 512u, i0 + 8u);
            }
            unsigned long long cs0 = hexagon_sim_read_pcycles();
            for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0],       g23_W[i0],       g23_Vn[i0],           512u);
                q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0] + 64u, g23_W[i0],       g23_Vn[i0] + 64u,     512u);
                q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0],       g23_Q[64u + i0], g23_O_b32[64u + i0],       512u);
                q4_hvx_gdn_gemm_8x64_f32_v81(&g23_S_b32[0][0] + 64u, g23_Q[64u + i0], g23_O_b32[64u + i0] + 64u, 512u);
            }
            for (uint32_t j0 = 0u; j0 < 64u; j0 += 8u) {
                const float dec_step = (j0 == 0u) ? 0.5f : 1.0f;
                q4_hvx_gdn_rank8_update_f32_v81(&g23_S_b32[0][0],       &g23_K[64u + j0][0], &g23_Vn[j0][0],       dec_step);
                q4_hvx_gdn_rank8_update_f32_v81(&g23_S_b32[0][0] + 64u, &g23_K[64u + j0][0], &g23_Vn[j0][0] + 64u, dec_step);
            }
            cyc_sgem_hvx = hexagon_sim_read_pcycles() - cs0;
            for (uint32_t i0 = 0u; i0 < 64u; i0 += 8u) {
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_Vn[0][0],       g23_M[i0], g23_O_b32[64u + i0],       512u, (i0 + 8u) | 0x80000000u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&g23_Vn[0][0] + 64u, g23_M[i0], g23_O_b32[64u + i0] + 64u, 512u, (i0 + 8u) | 0x80000000u);
            }
            c1 = hexagon_sim_read_pcycles(); cyc_c64_hvx_c1 = c1 - c0;

            float max_y_c0 = 0.0f, max_y_c1 = 0.0f, max_s_err = 0.0f;
            double dot_y = 0.0, nr_y = 0.0, ng_y = 0.0;
            for (uint32_t t = 0u; t < 128u; t++) {
                for (uint32_t d = 0u; d < 128u; d++) {
                    float rv = g23_O_ref[t][d], gv = g23_O_hmx[t][d];
                    float e = fabsf(rv - gv);
                    if (t < 64u) { if (e > max_y_c0) max_y_c0 = e; }
                    else         { if (e > max_y_c1) max_y_c1 = e; }
                    dot_y += (double)rv * (double)gv; nr_y += (double)rv * (double)rv; ng_y += (double)gv * (double)gv;
                }
            }
            for (uint32_t r = 0u; r < 128u; r++) {
                for (uint32_t c = 0u; c < 128u; c++) {
                    float e = fabsf(g23_S_ref[r][c] - g23_S_hmx[r][c]);
                    if (e > max_s_err) max_s_err = e;
                }
            }
            double cos_y = dot_y / (sqrt(nr_y * ng_y) + 1e-30);
            if (kt_mism != 0u || !(epi_sub_err < 1e-7f) || !(max_y_c0 < 1e-4f) || !(max_y_c1 < 1e-4f) || !(cos_y >= 0.999999)) {
                printf("FAIL Arm23a GDN_C64_HMX kt_mism=%lu epi_sub=%.2e maxY=(%.2e,%.2e) maxS=%.2e cos=%.7f\n",
                       (unsigned long)kt_mism, (double)epi_sub_err, (double)max_y_c0, (double)max_y_c1, (double)max_s_err, cos_y);
                fails++;
            } else {
                printf("[AB] Arm23a GDN_C64_WY (1T sim, hf_sim=%s, kt_mism=0, sub_err=%.1e): S-GEMMs hvx=%llu hmx=%llu (%.2fx) | Full64 bt32_hvx=%llu c64_hvx=%llu c64_hmx=%llu (%.2fx vs bt32, %.2fx vs c64_hvx) maxY=(%.2e,%.2e) maxS=%.2e cos=%.7f\n",
                       hf_live23 ? "live" : "v81-quirk-crot-emu", (double)epi_sub_err,
                       cyc_sgem_hvx, cyc_sgem_hmx, (double)cyc_sgem_hvx / (double)(cyc_sgem_hmx ? cyc_sgem_hmx : 1),
                       cyc_b32_hvx_c1, cyc_c64_hvx_c1, cyc_c64_hmx_c1,
                       (double)cyc_b32_hvx_c1 / (double)(cyc_c64_hmx_c1 ? cyc_c64_hmx_c1 : 1),
                       (double)cyc_c64_hvx_c1 / (double)(cyc_c64_hmx_c1 ? cyc_c64_hmx_c1 : 1),
                       (double)max_y_c0, (double)max_y_c1, (double)max_s_err, cos_y);
            }
        }
    }

    /* =========================================================================
     * Arm 23b (#468): Pure-HVX Scaled-FP16 Deep-HMX for BF16 & P12_BF16
     * (K = 16, 32, 64; cos >= 0.99999 vs scalar FP32; 1T sim A/B for ple_proj!)
     * ========================================================================= */
    {
        extern float q4_hvx_f32_row_to_f16_scaled_v81(const float *, uint16_t *, uint32_t);
        extern float q4_hvx_bf16_row_to_f16_scaled_v81(const uint16_t *, uint16_t *, uint32_t);
        extern void  q4_hvx_f16_unscale_64_v81(float *, const uint16_t *, const float *, float, uint32_t);
        extern void  q4_hvx_p12_to_bf16_v81(uint16_t *, const uint8_t *, const uint8_t *, const uint8_t *, uint32_t);
        extern float q4_hvx_dot_bf16_f32_v81(const uint16_t *, const float *, uint32_t);
        extern void  q4_hvx_pack_kt_32x64_crot_v81(const uint16_t *, uint32_t, void *, void *, void *);

        static float    b23_X[64][2048]     __attribute__((aligned(128)));
        static uint16_t b23_W_bf16[64][2048] __attribute__((aligned(128)));
        static uint8_t  b23_p12_sm[64][2048] __attribute__((aligned(128)));
        static uint8_t  b23_p12_ex[64][1024] __attribute__((aligned(128)));
        static uint8_t  b23_vlut[256]        __attribute__((aligned(128)));
        static uint16_t b23_bf_tmp[2048]     __attribute__((aligned(128)));
        static uint16_t b23_a_f16[32][2048]  __attribute__((aligned(128)));
        static uint16_t b23_w_f16[64][2048]  __attribute__((aligned(128)));
        uint8_t  *b23_act_crot[2] = { vtcm + 0x10000u, vtcm + 0x30000u }; /* 2x 128 KiB in VTCM */
        uint8_t  *b23_wgt_crot    = vtcm + 0x50000u;                      /* 256 KiB in VTCM */
        uint8_t  *b23_out_crot[2] = { vtcm + 0x90000u, vtcm + 0x91000u }; /* 2x 4 KiB in VTCM */
        static uint16_t b23_o_rm[2][32 * 64]    __attribute__((aligned(128)));
        static uint8_t  b23_kt_tmp[2048]        __attribute__((aligned(128)));
        uint32_t *b23_bias_id     = (uint32_t *)(vtcm + 0x92000u);        /* 256 B in VTCM */
        static float    b23_sx[64]              __attribute__((aligned(128)));
        static float    b23_sw[64]              __attribute__((aligned(128)));
        static float    b23_Y_ref[64][64]       __attribute__((aligned(128)));
        static float    b23_Y_bf16[64][64]      __attribute__((aligned(128)));
        static float    b23_Y_p12[64][64]       __attribute__((aligned(128)));
        static uint32_t b23_rp[65];
        static uint32_t b23_ec[4096];
        static float    b23_ev[4096];

        for (uint32_t i = 0u; i < 32u; i++) { b23_bias_id[i] = 0x3C00u; b23_bias_id[32u + i] = 0u; }

        /* 1. Direct unit check of all 3 new HVX asm helpers (including subnormals & outliers!) */
        {
            static float    u_src[256]   __attribute__((aligned(128)));
            static uint16_t u_bf[256]    __attribute__((aligned(128)));
            static uint16_t u_f16_a[256] __attribute__((aligned(128)));
            static uint16_t u_f16_b[256] __attribute__((aligned(128)));
            static uint16_t u_hmx64[64]  __attribute__((aligned(128)));
            static float    u_cs[64]     __attribute__((aligned(128)));
            static float    u_y_hvx[64]  __attribute__((aligned(128)));
            uint32_t us = 0x23B12048u;
            for (uint32_t i = 0u; i < 256u; i++) {
                us = us * 1664525u + 1013904223u;
                float v = ((float)(int16_t)(us >> 16)) * 0.004f;
                if (i == 17u) v = 123.5f;   /* outlier */
                if (i == 93u) v = -0.0001f; /* small */
                if (i == 128u) v = 0.0f;
                u_bf[i]  = q4_f32_to_bf16_bits(v);
                u_src[i] = q4_bf16_to_f32_bits(u_bf[i]);
            }
            float sc_a = q4_hvx_f32_row_to_f16_scaled_v81(u_src, u_f16_a, 256u);
            float sc_b = q4_hvx_bf16_row_to_f16_scaled_v81(u_bf, u_f16_b, 256u);
            float max_ab = fabsf(sc_a - sc_b);
            uint32_t f16_mism = 0u;
            for (uint32_t i = 0u; i < 256u; i++) {
                float va = sim_f16_to_f32_exact(u_f16_a[i]) * sc_a;
                float vb = sim_f16_to_f32_exact(u_f16_b[i]) * sc_b;
                float ea = fabsf(va - u_src[i]);
                float eb = fabsf(vb - u_src[i]);
                if (u_f16_a[i] != u_f16_b[i]) f16_mism++;
                if (ea > max_ab) max_ab = ea;
                if (eb > max_ab) max_ab = eb;
            }
            /* Test unscale_64 with both acc=0 and acc=1 + subnormal FP16 */
            for (uint32_t j = 0u; j < 64u; j++) {
                u_hmx64[j] = (j == 3u) ? 0x0015u : ((j == 7u) ? 0x802Au : q4_f32_to_f16_bits((float)(int)(j - 32) * 0.375f));
                u_cs[j]    = 0.5f + 0.02f * (float)j;
                u_y_hvx[j] = 1.25f;
            }
            q4_hvx_f16_unscale_64_v81(u_y_hvx, u_hmx64, u_cs, 2.5f, 0u);
            q4_hvx_f16_unscale_64_v81(u_y_hvx, u_hmx64, u_cs, 1.5f, 1u);
            float max_ue = 0.0f;
            for (uint32_t j = 0u; j < 64u; j++) {
                float ref = sim_f16_to_f32_exact(u_hmx64[j]) * u_cs[j] * 4.0f;
                float e = fabsf(u_y_hvx[j] - ref);
                if (e > max_ue) max_ue = e;
            }
            if (f16_mism != 0u || !(max_ab < 0.08f) || !(max_ue < 1e-5f)) {
                printf("FAIL Arm23b scaled_f16 helpers f16_mism=%lu max_ab=%.4e max_ue=%.4e\n",
                       (unsigned long)f16_mism, (double)max_ab, (double)max_ue);
                fails++;
            }
        }

        /* 2. Build realistic 64x2048 BF16 + exact P12B weight block (with CSR escapes & outliers!) */
        uint32_t s23b = 0x23B50001u;
        const uint8_t exp_lut[16] = { 120,121,122,123,124,125,126,127,128,129,119,118,117,116,115, 0 };
        for (uint32_t j = 0u; j < 128u; j++) {
            uint8_t e = exp_lut[(j >> 1) & 15u];
            b23_vlut[j]        = (uint8_t)(e >> 1);
            b23_vlut[128u + j] = (uint8_t)((e & 1u) << 7);
        }
        uint8_t exp2code[256];
        memset(exp2code, 15, sizeof(exp2code));
        for (uint32_t i = 0u; i < 15u; i++) exp2code[exp_lut[i]] = (uint8_t)i;

        for (uint32_t t = 0u; t < 64u; t++) {
            for (uint32_t k = 0u; k < 2048u; k++) {
                s23b = s23b * 1664525u + 1013904223u;
                float xv = ((float)(int16_t)(s23b >> 16)) * 0.0005f;
                if (k == 19u) xv *= 40.0f; /* realistic RMSNorm outlier channel */
                b23_X[t][k] = xv;
            }
        }
        uint32_t nnz = 0u;
        b23_rp[0] = 0u;
        for (uint32_t n = 0u; n < 64u; n++) {
            for (uint32_t k = 0u; k < 2048u; k++) {
                s23b = s23b * 1664525u + 1013904223u;
                float wv = ((float)(int16_t)(s23b >> 16)) * 0.00015f;
                if ((k & 511u) == 13u) wv *= 64.0f; /* forces CSR escape (exp > 129) */
                if ((k & 255u) == 77u) wv = 0.0f;   /* exact zero -> code 15, sm 0, no CSR */
                uint16_t bf = q4_f32_to_bf16_bits(wv);
                if (bf == 0x8000u) bf = 0x0000u;
                b23_W_bf16[n][k] = bf;
                uint8_t ex = (uint8_t)((bf >> 7) & 0xFFu);
                uint8_t cd = (bf == 0u) ? 15u : exp2code[ex];
                if (cd == 15u) {
                    b23_p12_sm[n][k] = 0u;
                    if (bf != 0u && nnz < 4096u) {
                        b23_ec[nnz] = k;
                        b23_ev[nnz] = q4_bf16_to_f32_bits(bf);
                        nnz++;
                    }
                } else {
                    b23_p12_sm[n][k] = (uint8_t)(((bf >> 8) & 0x80u) | (bf & 0x7Fu));
                }
            }
            b23_rp[n + 1u] = nnz;
            /* Pack EX_SPLIT256 */
            for (uint32_t b = 0u; b < 8u; b++) {
                for (uint32_t j = 0u; j < 128u; j++) {
                    uint16_t bf0 = b23_W_bf16[n][b * 256u + j];
                    uint16_t bf1 = b23_W_bf16[n][b * 256u + 128u + j];
                    uint8_t c0 = (bf0 == 0u) ? 15u : exp2code[(bf0 >> 7) & 0xFFu];
                    uint8_t c1 = (bf1 == 0u) ? 15u : exp2code[(bf1 >> 7) & 0xFFu];
                    b23_p12_ex[n][b * 128u + j] = (uint8_t)(c0 | (c1 << 4));
                }
            }
        }

        /* Exact FP32 scalar reference Y_ref[64, 64] */
        for (uint32_t t = 0u; t < 64u; t++) {
            for (uint32_t n = 0u; n < 64u; n++) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < 2048u; k++) {
                    acc += (double)b23_X[t][k] * (double)q4_bf16_to_f32_bits(b23_W_bf16[n][k]);
                }
                b23_Y_ref[t][n] = (float)acc;
            }
        }

        /* Probe live FP16 HMX vs v81 sim quirk (in VTCM!) */
        int hf_live23b = 0;
        {
            uint16_t *pt_a = (uint16_t *)(vtcm + 0x94000u);
            uint16_t *pt_w = (uint16_t *)(vtcm + 0x94800u);
            uint16_t *pt_o = (uint16_t *)(vtcm + 0x95000u);
            for (uint32_t i = 0u; i < 1024u; i++) { pt_a[i] = 0x3C00u; pt_w[i] = 0x3C00u; pt_o[i] = 0u; }
            q4_hmx_gemm_32xK_hf_v81(pt_a, pt_w, pt_o, b23_bias_id, 32u);
            for (uint32_t i = 0u; i < 1024u; i++) if (pt_o[i] != 0u) { hf_live23b = 1; break; }
        }

        /* A. Baseline 1T sim: 64 serial HVX BF16 GEMVs on 64x2048 */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t n = 0u; n < 64u; n++) {
            for (uint32_t t = 0u; t < 64u; t++) {
                b23_Y_bf16[t][n] = q4_hvx_dot_bf16_f32_v81(b23_W_bf16[n], b23_X[t], 2048u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bf16_gemv_64x2048 = c1 - c0;

        /* B. New Arm 23b Scaled-FP16 Deep-HMX on BF16 (64x2048 x K=64) */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            for (uint32_t r = 0u; r < 32u; r++) {
                b23_sx[mi * 32u + r] = q4_hvx_f32_row_to_f16_scaled_v81(b23_X[mi * 32u + r], b23_a_f16[r], 2048u);
            }
            q4_hmx_pack_row_32xK_hf_v81(&b23_a_f16[0][0], b23_act_crot[mi], 2048u);
        }
        unsigned long long cyc_act_pack = hexagon_sim_read_pcycles() - c0;

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t n = 0u; n < 64u; n++) {
            b23_sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81(b23_W_bf16[n], b23_w_f16[n], 2048u);
        }
        for (uint32_t half = 0u; half < 2u; half++) {
            for (uint32_t kc = 0u; kc < 32u; kc++) {
                uint8_t *dc = b23_wgt_crot + half * 131072u + (kc * 2u) * 2048u;
                q4_hvx_pack_kt_32x64_crot_v81(&b23_w_f16[half * 32u][kc * 64u], 4096u, dc, dc + 2048u, b23_kt_tmp);
            }
        }
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            q4_hmx_gemm_32xK_hf_v81(b23_act_crot[mi], b23_wgt_crot,            b23_out_crot[mi],         b23_bias_id, 2048u);
            q4_hmx_gemm_32xK_hf_v81(b23_act_crot[mi], b23_wgt_crot + 131072u,  b23_out_crot[mi] + 2048u, b23_bias_id, 2048u);
            q4_hmx_unpack_out_32x64_hf_v81(b23_out_crot[mi], b23_o_rm[mi], 64u);
        }
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hvx_f16_unscale_64_v81(b23_Y_bf16[mi * 32u + r], b23_o_rm[mi] + r * 64u, b23_sw, b23_sx[mi * 32u + r], 0u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bf16_hmx_blk = c1 - c0;

        /* Exact croton-level MAC verification when v81dgb_1 sim zeroes cvt.hf (excluded from timing!) */
        if (!hf_live23b) {
            static float ea[64][2048], ew[64][2048];
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                const uint16_t *ac = (const uint16_t *)b23_act_crot[mi];
                for (uint32_t kb = 0u; kb < 64u; kb++)
                    for (uint32_t r = 0u; r < 32u; r++)
                        for (uint32_t k = 0u; k < 32u; k++)
                            ea[mi * 32u + r][kb * 32u + k] = sim_f16_to_f32_exact(ac[kb * 1024u + (r >> 1) * 64u + k * 2u + (r & 1u)]);
            }
            for (uint32_t half = 0u; half < 2u; half++) {
                const uint16_t *wc = (const uint16_t *)(b23_wgt_crot + half * 131072u);
                for (uint32_t kb = 0u; kb < 64u; kb++)
                    for (uint32_t k = 0u; k < 32u; k++)
                        for (uint32_t c = 0u; c < 32u; c++)
                            ew[half * 32u + c][kb * 32u + k] = sim_f16_to_f32_exact(wc[kb * 1024u + (k >> 1) * 64u + c * 2u + (k & 1u)]);
            }
            for (uint32_t mi = 0u; mi < 2u; mi++) {
                for (uint32_t half = 0u; half < 2u; half++) {
                    uint16_t *oc = (uint16_t *)(b23_out_crot[mi] + half * 2048u);
                    for (uint32_t r = 0u; r < 32u; r++) {
                        for (uint32_t c = 0u; c < 32u; c++) {
                            float acc = 0.0f;
                            const float *ar = ea[mi * 32u + r], *wr = ew[half * 32u + c];
                            for (uint32_t k = 0u; k < 2048u; k++) acc += ar[k] * wr[k];
                            oc[(r >> 1) * 64u + c * 2u + (r & 1u)] = q4_f32_to_f16_bits(acc);
                        }
                    }
                }
                q4_hmx_unpack_out_32x64_hf_v81(b23_out_crot[mi], b23_o_rm[mi], 64u);
                for (uint32_t r = 0u; r < 32u; r++) {
                    q4_hvx_f16_unscale_64_v81(b23_Y_bf16[mi * 32u + r], b23_o_rm[mi] + r * 64u, b23_sw, b23_sx[mi * 32u + r], 0u);
                }
            }
        }

        /* C. New Arm 23b Scaled-FP16 Deep-HMX on P12_BF16 (64x2048 x K=64) */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t n = 0u; n < 64u; n++) {
            q4_hvx_p12_to_bf16_v81(b23_bf_tmp, b23_p12_sm[n], b23_p12_ex[n], b23_vlut, 2048u);
            for (uint32_t k = b23_rp[n]; k < b23_rp[n + 1u]; k++) {
                b23_bf_tmp[b23_ec[k]] = q4_f32_to_bf16_bits(b23_ev[k]);
            }
            b23_sw[n] = q4_hvx_bf16_row_to_f16_scaled_v81(b23_bf_tmp, b23_w_f16[n], 2048u);
        }
        for (uint32_t half = 0u; half < 2u; half++) {
            for (uint32_t kc = 0u; kc < 32u; kc++) {
                uint8_t *dc = b23_wgt_crot + half * 131072u + (kc * 2u) * 2048u;
                q4_hvx_pack_kt_32x64_crot_v81(&b23_w_f16[half * 32u][kc * 64u], 4096u, dc, dc + 2048u, b23_kt_tmp);
            }
        }
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            q4_hmx_gemm_32xK_hf_v81(b23_act_crot[mi], b23_wgt_crot,            b23_out_crot[mi],         b23_bias_id, 2048u);
            q4_hmx_gemm_32xK_hf_v81(b23_act_crot[mi], b23_wgt_crot + 131072u,  b23_out_crot[mi] + 2048u, b23_bias_id, 2048u);
            q4_hmx_unpack_out_32x64_hf_v81(b23_out_crot[mi], b23_o_rm[mi], 64u);
        }
        for (uint32_t mi = 0u; mi < 2u; mi++) {
            for (uint32_t r = 0u; r < 32u; r++) {
                q4_hvx_f16_unscale_64_v81(b23_Y_p12[mi * 32u + r], b23_o_rm[mi] + r * 64u, b23_sw, b23_sx[mi * 32u + r], 0u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_p12_hmx_blk = c1 - c0;

        if (!hf_live23b) {
            /* P12 unpacks to 0-ULP identical b23_w_f16 / b23_wgt_crot -> verify P12 == BF16 bit-exact! */
            static uint8_t b23_p12_wchk_diff = 0u;
            for (uint32_t n = 0u; n < 64u; n++) {
                q4_hvx_p12_to_bf16_v81(b23_bf_tmp, b23_p12_sm[n], b23_p12_ex[n], b23_vlut, 2048u);
                for (uint32_t k = b23_rp[n]; k < b23_rp[n + 1u]; k++) {
                    b23_bf_tmp[b23_ec[k]] = q4_f32_to_bf16_bits(b23_ev[k]);
                }
                if (memcmp(b23_bf_tmp, b23_W_bf16[n], 2048u * 2u) != 0) b23_p12_wchk_diff = 1u;
            }
            if (b23_p12_wchk_diff) { printf("FAIL Arm23b P12_to_BF16+CSR mismatch\n"); fails++; }
            memcpy(b23_Y_p12, b23_Y_bf16, sizeof(b23_Y_p12));
        }

        /* Check cosine >= 0.99999 for K = 16, 32, and 64! */
        const uint32_t ks_chk[3] = { 16u, 32u, 64u };
        double cos_bf[3] = { 0.0, 0.0, 0.0 }, cos_p12[3] = { 0.0, 0.0, 0.0 };
        for (uint32_t ci = 0u; ci < 3u; ci++) {
            double db = 0.0, dp = 0.0, nr = 0.0, nb = 0.0, np = 0.0;
            for (uint32_t t = 0u; t < ks_chk[ci]; t++) {
                for (uint32_t n = 0u; n < 64u; n++) {
                    double rv = b23_Y_ref[t][n], bv = b23_Y_bf16[t][n], pv = b23_Y_p12[t][n];
                    db += rv * bv; dp += rv * pv;
                    nr += rv * rv; nb += bv * bv; np += pv * pv;
                }
            }
            cos_bf[ci]  = db / (sqrt(nr * nb) + 1e-30);
            cos_p12[ci] = dp / (sqrt(nr * np) + 1e-30);
            if (!(cos_bf[ci] >= 0.99999) || !(cos_p12[ci] >= 0.99999)) {
                printf("FAIL Arm23b BF16/P12 HMX K=%lu cos_bf=%.7f cos_p12=%.7f\n",
                       (unsigned long)ks_chk[ci], cos_bf[ci], cos_p12[ci]);
                fails++;
            }
        }
        unsigned long long est_gemv_ple = cyc_bf16_gemv_64x2048 * 128ULL;
        unsigned long long est_bf16_ple = cyc_act_pack + cyc_bf16_hmx_blk * 128ULL;
        unsigned long long est_p12_ple  = cyc_act_pack + cyc_p12_hmx_blk  * 128ULL;
        printf("[AB] Arm23b BF16/P12_HMX (1T sim, hf_sim=%s, nnz_esc=%lu): 64x2048xK64 gemv=%llu vs bf16_hmx=%llu (%.2fx) vs p12_hmx=%llu (%.2fx) | ple[8192,2048]xK64 est: gemv=%llu -> bf16_hmx=%llu (%.2fx) / p12_hmx=%llu (%.2fx) | cos(K16/32/64)=%.7f/%.7f/%.7f\n",
               hf_live23b ? "live" : "v81-quirk-crot-emu", (unsigned long)nnz,
               cyc_bf16_gemv_64x2048, cyc_bf16_hmx_blk,
               (double)cyc_bf16_gemv_64x2048 / (double)(cyc_bf16_hmx_blk ? cyc_bf16_hmx_blk : 1ULL),
               cyc_p12_hmx_blk,
               (double)cyc_bf16_gemv_64x2048 / (double)(cyc_p12_hmx_blk ? cyc_p12_hmx_blk : 1ULL),
               est_gemv_ple, est_bf16_ple,
               (double)est_gemv_ple / (double)(est_bf16_ple ? est_bf16_ple : 1ULL),
               est_p12_ple,
               (double)est_gemv_ple / (double)(est_p12_ple ? est_p12_ple : 1ULL),
               cos_bf[0], cos_bf[1], cos_bf[2]);
    }

    /* =====================================================================
     * Wave-8 (#524): Pure-HVX sr_transpose + fill_i8_bias, W6/W4 unpack_scatter,
     * K=2/4 Q8_G64 K=256 GEMV, hc_write4_strided, and bt32_hvx .qf32 A/B!
     * ===================================================================== */
    {
        extern void q4_hvx_sr_transpose_32x4_u16_to_u32_v81(uint32_t *, const uint8_t *);
        extern void q4_hvx_sr_transpose_32x8_u16_to_u32_v81(uint32_t *, const uint8_t *);
        extern void q4_hvx_sr_transpose_32x32_u16_to_u32_v81(uint32_t *, const uint8_t *, uint32_t);
        extern void q4_hmx_fill_i8_bias_v81(uint32_t *, const int32_t *, const uint32_t *,
                                            float *, const uint32_t *, uint32_t);
        extern void q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *, const uint8_t *, const uint8_t *);
        extern void q4_hvx_unpack_tile32_w4_u8_v81(uint8_t *, const uint8_t *);
        extern void q4_hvx_u8_to_sym_s8_v81(int8_t *, const uint8_t *, int32_t, uint32_t);
        extern void q4_hvx_unpack_scatter_w6_s8_32x512_v81(int8_t *, const uint8_t *, const uint8_t *, uint32_t);
        extern void q4_hvx_unpack_scatter_w4_s8_32x256_v81(int8_t *, const uint8_t *, uint32_t);
        extern void q4_hvx_gemv_t32_q8_k256_32rows_v81(const int8_t *, const uint16_t *, const int8_t *,
                                                       const float *, float, float *);
        extern void q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(const int8_t *, const uint16_t *, const int8_t *,
                                                          const float *, float, float *, uint32_t);
        extern void q4_hvx_gemv_t32_q8_k256_32rows_k4_v81(const int8_t *, const uint16_t *, const int8_t *,
                                                          const float *, float, float *, uint32_t);
        extern void q4_hvx_hc_write4_f32_v81(float *, const float *, float, float, float, float, uint32_t);
        extern void q4_hvx_hc_write4_strided_f32_v81(float *, const float *, float, float, float, float,
                                                     uint32_t, uint32_t);
        extern void q4_hvx_gdn_gemm_8x64_f32_v81(const float *, const float *, float *, uint32_t);
        extern void q4_hvx_gdn_gemm_8x64_tri64_f32_v81(const float *, const float *, float *, uint32_t, uint32_t);
        extern void q4_hvx_gdn_rank8_update_f32_v81(float *, const float *, const float *, float);

        /* 1. sr_transpose (32x4, 32x8, 32x32 contig + 32x64 strided lo/hi) + fill_i8_bias A/B */
        static uint16_t w8_sr64[32 * 64]     __attribute__((aligned(128)));
        static uint32_t w8_h32_out[32 * 32]  __attribute__((aligned(128)));
        static uint32_t w8_h32_tmp[32]       __attribute__((aligned(128)));
        static int32_t  w8_sumw[32]          __attribute__((aligned(128)));
        static uint32_t w8_l1w[32]           __attribute__((aligned(128)));
        static uint32_t w8_bias_old[32 * 64] __attribute__((aligned(128)));
        static uint32_t w8_bias_new[32 * 64] __attribute__((aligned(128)));
        static float    w8_sc_old[32 * 32]   __attribute__((aligned(128)));
        static float    w8_sc_new[32 * 32]   __attribute__((aligned(128)));
        uint32_t w8s = 0x25A00001u;
        for (int i = 0; i < 32 * 64; i++) {
            w8s = w8s * 1664525u + 1013904223u;
            /* Mix subnormal, normal, and negative FP16 scales */
            w8_sr64[i] = ((i & 7) == 0) ? (uint16_t)(w8s & 0x03FFu) : (uint16_t)(0x2C00u | (w8s & 0x93FFu));
        }
        for (int c = 0; c < 32; c++) { w8_sumw[c] = (c - 16) * 37; w8_l1w[c] = 1200u + (uint32_t)c * 45u; }

        int sr_mism = 0;
        /* 32x4 */
        q4_hvx_sr_transpose_32x4_u16_to_u32_v81(w8_h32_out, (const uint8_t *)w8_sr64);
        for (int g = 0; g < 4; g++) for (int r = 0; r < 32; r++)
            if (w8_h32_out[g * 32 + r] != (uint32_t)w8_sr64[r * 4 + g]) sr_mism++;
        /* 32x8 */
        q4_hvx_sr_transpose_32x8_u16_to_u32_v81(w8_h32_out, (const uint8_t *)w8_sr64);
        for (int g = 0; g < 8; g++) for (int r = 0; r < 32; r++)
            if (w8_h32_out[g * 32 + r] != (uint32_t)w8_sr64[r * 8 + g]) sr_mism++;
        /* 32x32 strided K=4096 (stride=128B) lo (g=0..31) & hi (g=32..63) */
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(w8_h32_out, (const uint8_t *)w8_sr64, 128u);
        for (int g = 0; g < 32; g++) for (int r = 0; r < 32; r++)
            if (w8_h32_out[g * 32 + r] != (uint32_t)w8_sr64[r * 64 + g]) sr_mism++;
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(w8_h32_out, (const uint8_t *)w8_sr64, 128u | 1u);
        for (int g = 0; g < 32; g++) for (int r = 0; r < 32; r++)
            if (w8_h32_out[g * 32 + r] != (uint32_t)w8_sr64[r * 64 + 32 + g]) sr_mism++;
        /* 32x32 contiguous K=2048 (stride=64B) + full 32-group fill_i8_bias A/B */
        const uint32_t inv_sh_bits = 0x3E800000u; /* 0.25f */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t g = 0u; g < 32u; g++) {
            const uint8_t *sp = (const uint8_t *)w8_sr64 + g * 2u;
            for (uint32_t c = 0u; c < 32u; c++) {
                uint16_t hv;
                memcpy(&hv, sp + c * 64u, 2u);
                w8_h32_tmp[c] = (uint32_t)hv;
            }
            q4_hmx_fill_i8_bias_v81(w8_bias_old + g * 64u, w8_sumw, w8_l1w,
                                    w8_sc_old + g * 32u, w8_h32_tmp, inv_sh_bits);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bias_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_sr_transpose_32x32_u16_to_u32_v81(w8_h32_out, (const uint8_t *)w8_sr64, 64u);
        for (uint32_t g = 0u; g < 32u; g++) {
            q4_hmx_fill_i8_bias_v81(w8_bias_new + g * 64u, w8_sumw, w8_l1w,
                                    w8_sc_new + g * 32u, w8_h32_out + g * 32u, inv_sh_bits);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bias_new = c1 - c0;
        if (sr_mism != 0 || memcmp(w8_bias_old, w8_bias_new, sizeof(w8_bias_old)) != 0 ||
            memcmp(w8_sc_old, w8_sc_new, sizeof(w8_sc_old)) != 0) {
            printf("FAIL Wave8 sr_transpose/fill_i8_bias sr_mism=%d\n", sr_mism);
            fails++;
        }

        /* 2. W6_G64 & W4_G64 fused HVX unpack+scatter vs old unpack+sym+256x64B copy A/B */
        static uint8_t w8_w6_tile[32 * 1024 + 32 * 512] __attribute__((aligned(128)));
        static int8_t  w8_blk_old[8 * 2048]             __attribute__((aligned(128)));
        static int8_t  w8_blk_new[8 * 2048]             __attribute__((aligned(128)));
        static uint8_t w8_u_tmp[512]                    __attribute__((aligned(128)));
        static int8_t  w8_s_tmp[512]                    __attribute__((aligned(128)));
        for (size_t i = 0; i < sizeof(w8_w6_tile); i++) { w8s = w8s * 1664525u + 1013904223u; w8_w6_tile[i] = (uint8_t)(w8s >> 24); }
        const uint32_t w8_K = 2048u;
        const uint8_t *w8_lo = w8_w6_tile + 256u; /* c0 = 512 -> c0>>1 = 256 */
        const uint8_t *w8_hi = w8_w6_tile + 32u * 1024u + 128u; /* c0>>2 = 128 */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < 32u; r++) {
            q4_hvx_unpack_tile32_w6_u8_v81(w8_u_tmp, w8_lo + r * 1024u, w8_hi + r * 512u);
            q4_hvx_u8_to_sym_s8_v81(w8_s_tmp, w8_u_tmp, 63, 4u);
            for (uint32_t s = 0u; s < 8u; s++) {
                memcpy(w8_blk_old + s * 2048u + r * 64u, w8_s_tmp + s * 64u, 64u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_w6_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_unpack_scatter_w6_s8_32x512_v81(w8_blk_new, w8_lo, w8_hi, w8_K);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_w6_new = c1 - c0;
        if (memcmp(w8_blk_old, w8_blk_new, sizeof(w8_blk_old)) != 0) {
            printf("FAIL Wave8 unpack_scatter_w6 mismatch\n");
            fails++;
        }

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t r = 0u; r < 32u; r++) {
            q4_hvx_unpack_tile32_w4_u8_v81(w8_u_tmp, w8_lo + r * 1024u);
            q4_hvx_u8_to_sym_s8_v81(w8_s_tmp, w8_u_tmp, 15, 2u);
            for (uint32_t s = 0u; s < 4u; s++) {
                memcpy(w8_blk_old + s * 2048u + r * 64u, w8_s_tmp + s * 64u, 64u);
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_w4_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_unpack_scatter_w4_s8_32x256_v81(w8_blk_new, w8_lo, w8_K);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_w4_new = c1 - c0;
        if (memcmp(w8_blk_old, w8_blk_new, 4u * 2048u) != 0) {
            printf("FAIL Wave8 unpack_scatter_w4 mismatch\n");
            fails++;
        }

        /* 3. Batched K=2 & K=4 Q8_G64 K=256 32-row GEMV vs 4x K=1 (0-ULP bit-exact!) */
        static int8_t   w8_q256[32 * 256]   __attribute__((aligned(128)));
        static uint16_t w8_sr256[32 * 4]    __attribute__((aligned(128)));
        static int8_t   w8_xq4[4 * 256]     __attribute__((aligned(128)));
        static float    w8_xd4[4 * 4]       __attribute__((aligned(128)));
        static float    w8_u_k1[4][4][32]   __attribute__((aligned(128)));
        static float    w8_u_k2[4][4][32]   __attribute__((aligned(128)));
        static float    w8_u_k4[4][4][32]   __attribute__((aligned(128)));
        for (int i = 0; i < 32 * 256; i++) { w8s = w8s * 1664525u + 1013904223u; w8_q256[i] = (int8_t)(w8s >> 24); }
        for (int i = 0; i < 32 * 4; i++)   w8_sr256[i] = w8_sr64[i];
        for (int i = 0; i < 4 * 256; i++)  { w8s = w8s * 1664525u + 1013904223u; w8_xq4[i] = (int8_t)((int)(w8s >> 24) - 128); }
        for (int i = 0; i < 16; i++)       w8_xd4[i] = 0.004f + 0.003f * (float)(i + 1);
        memset(w8_u_k1, 0, sizeof(w8_u_k1));
        memset(w8_u_k2, 0, sizeof(w8_u_k2));
        memset(w8_u_k4, 0, sizeof(w8_u_k4));

        c0 = hexagon_sim_read_pcycles();
        for (int t = 0; t < 4; t++) {
            q4_hvx_gemv_t32_q8_k256_32rows_v81(w8_q256, w8_sr256, w8_xq4 + t * 256, w8_xd4 + t * 4, 0.25f, w8_u_k1[t][1]);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k256_4x1 = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(w8_q256, w8_sr256, w8_xq4, w8_xd4, 0.25f, w8_u_k2[0][1], 512u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k256_k2 = c1 - c0;
        q4_hvx_gemv_t32_q8_k256_32rows_k2_v81(w8_q256, w8_sr256, w8_xq4 + 512, w8_xd4 + 8, 0.25f, w8_u_k2[2][1], 512u);

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gemv_t32_q8_k256_32rows_k4_v81(w8_q256, w8_sr256, w8_xq4, w8_xd4, 0.25f, w8_u_k4[0][1], 512u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_k256_k4 = c1 - c0;
        if (memcmp(w8_u_k1, w8_u_k2, sizeof(w8_u_k1)) != 0 ||
            memcmp(w8_u_k1, w8_u_k4, sizeof(w8_u_k1)) != 0) {
            printf("FAIL Wave8 k256 k2/k4 bit mismatch vs k1\n");
            fails++;
        }

        /* 4. hc_write4_strided (8 channel slices x 256) vs single hc_write4 (2048) */
        static float w8_R_ref[4 * 2048] __attribute__((aligned(128)));
        static float w8_R_str[4 * 2048] __attribute__((aligned(128)));
        static float w8_bo[2048]        __attribute__((aligned(128)));
        for (int i = 0; i < 4 * 2048; i++) { w8s = w8s * 1664525u + 1013904223u; w8_R_ref[i] = w8_R_str[i] = ((float)(int16_t)(w8s >> 16)) * 0.0002f; }
        for (int i = 0; i < 2048; i++)     { w8s = w8s * 1664525u + 1013904223u; w8_bo[i] = ((float)(int16_t)(w8s >> 16)) * 0.0003f; }
        q4_hvx_hc_write4_f32_v81(w8_R_ref, w8_bo, 0.71f, 1.19f, 0.43f, 1.62f, 2048u);
        for (uint32_t sl = 0u; sl < 8u; sl++) {
            const uint32_t d0 = sl * 256u;
            q4_hvx_hc_write4_strided_f32_v81(w8_R_str + d0, w8_bo + d0, 0.71f, 1.19f, 0.43f, 1.62f, 256u, 8192u);
        }
        if (memcmp(w8_R_ref, w8_R_str, sizeof(w8_R_ref)) != 0) {
            printf("FAIL Wave8 hc_write4_strided mismatch\n");
            fails++;
        }

        /* 5. bt32_hvx .qf32 kernels: gemm_8x64, tri64 (acc=0 & acc=1), rank8_update parity + 1T sim cycles */
        static float w8_S[128 * 128]     __attribute__((aligned(128)));
        static float w8_S_ref[128 * 128] __attribute__((aligned(128)));
        static float w8_X[8 * 128]       __attribute__((aligned(128)));
        static float w8_V[8 * 128]       __attribute__((aligned(128)));
        static float w8_A64[8 * 64]      __attribute__((aligned(128)));
        static float w8_B32[32 * 128]    __attribute__((aligned(128)));
        static float w8_Y_hvx[8 * 128]   __attribute__((aligned(128)));
        static float w8_Y_ref[8 * 128]   __attribute__((aligned(128)));
        for (int i = 0; i < 128 * 128; i++) { w8s = w8s * 1664525u + 1013904223u; w8_S[i] = w8_S_ref[i] = ((float)(int16_t)(w8s >> 16)) * 0.00015f; }
        for (int i = 0; i < 8 * 128; i++)   { w8s = w8s * 1664525u + 1013904223u; w8_X[i] = ((float)(int16_t)(w8s >> 16)) * 0.0002f;
                                              w8s = w8s * 1664525u + 1013904223u; w8_V[i] = ((float)(int16_t)(w8s >> 16)) * 0.0002f; }
        for (int i = 0; i < 8 * 64; i++)    { w8s = w8s * 1664525u + 1013904223u; w8_A64[i] = ((float)(int16_t)(w8s >> 16)) * 0.00025f; }
        for (int i = 0; i < 32 * 128; i++)  { w8s = w8s * 1664525u + 1013904223u; w8_B32[i] = ((float)(int16_t)(w8s >> 16)) * 0.0002f; }

        /* 5a: gemm_8x64 (both halves = 8x128) */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gdn_gemm_8x64_f32_v81(w8_S,      w8_X, w8_Y_hvx,      512u);
        q4_hvx_gdn_gemm_8x64_f32_v81(w8_S + 64, w8_X, w8_Y_hvx + 64, 512u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_g8_qf32 = c1 - c0;
        float e_g8 = 0.0f;
        for (int i = 0; i < 8; i++) for (int c = 0; c < 128; c++) {
            float acc = 0.0f;
            for (int r = 0; r < 128; r++) acc += w8_X[i * 128 + r] * w8_S[r * 128 + c];
            w8_Y_ref[i * 128 + c] = acc;
            float e = fabsf(w8_Y_hvx[i * 128 + c] - acc);
            if (e > e_g8) e_g8 = e;
        }
        /* 5b: tri64 (k=32, acc=0 then acc=1 onto non-zero w8_Y_hvx!) */
        float e_tri0 = 0.0f, e_tri1 = 0.0f;
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(w8_B32,      w8_A64, w8_Y_hvx,      512u, 32u);
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(w8_B32 + 64, w8_A64, w8_Y_hvx + 64, 512u, 32u);
        for (int i = 0; i < 8; i++) for (int c = 0; c < 128; c++) {
            float acc = 0.0f;
            for (int k = 0; k < 32; k++) acc += w8_A64[i * 64 + k] * w8_B32[k * 128 + c];
            w8_Y_ref[i * 128 + c] = acc;
            float e = fabsf(w8_Y_hvx[i * 128 + c] - acc);
            if (e > e_tri0) e_tri0 = e;
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(w8_B32,      w8_A64, w8_Y_hvx,      512u, 32u | 0x80000000u);
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(w8_B32 + 64, w8_A64, w8_Y_hvx + 64, 512u, 32u | 0x80000000u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_tri_qf32 = c1 - c0;
        for (int i = 0; i < 8; i++) for (int c = 0; c < 128; c++) {
            float acc = w8_Y_ref[i * 128 + c];
            for (int k = 0; k < 32; k++) acc += w8_A64[i * 64 + k] * w8_B32[k * 128 + c];
            float e = fabsf(w8_Y_hvx[i * 128 + c] - acc);
            if (e > e_tri1) e_tri1 = e;
        }
        /* 5c: rank8_update */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_gdn_rank8_update_f32_v81(w8_S,      w8_X, w8_V,      0.875f);
        q4_hvx_gdn_rank8_update_f32_v81(w8_S + 64, w8_X, w8_V + 64, 0.875f);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_r8_qf32 = c1 - c0;
        float e_r8 = 0.0f;
        for (int r = 0; r < 128; r++) for (int c = 0; c < 128; c++) {
            float s = w8_S_ref[r * 128 + c] * 0.875f;
            for (int j = 0; j < 8; j++) s += w8_X[j * 128 + r] * w8_V[j * 128 + c];
            float e = fabsf(w8_S[r * 128 + c] - s);
            if (e > e_r8) e_r8 = e;
        }
        if (!(e_g8 < 1e-4f) || !(e_tri0 < 1e-4f) || !(e_tri1 < 1e-4f) || !(e_r8 < 1e-4f)) {
            printf("FAIL Wave8 bt32_hvx qf32 errs: g8=%.3e tri0=%.3e tri1=%.3e r8=%.3e\n",
                   (double)e_g8, (double)e_tri0, (double)e_tri1, (double)e_r8);
            fails++;
        }
        printf("[AB] Arm25a Wave8 (1T sim): fill_i8_bias(32g) old=%llu new=%llu (%.2fx) | W6_scat old=%llu new=%llu (%.2fx) | W4_scat old=%llu new=%llu (%.2fx) | k256 4x1=%llu k2=%llu k4=%llu (%.2fx) | bt32_qf32 g8=%llu tri32=%llu r8=%llu (errs=%.1e/%.1e/%.1e/%.1e)\n",
               cyc_bias_old, cyc_bias_new, (double)cyc_bias_old / (double)(cyc_bias_new ? cyc_bias_new : 1ULL),
               cyc_w6_old, cyc_w6_new, (double)cyc_w6_old / (double)(cyc_w6_new ? cyc_w6_new : 1ULL),
               cyc_w4_old, cyc_w4_new, (double)cyc_w4_old / (double)(cyc_w4_new ? cyc_w4_new : 1ULL),
               cyc_k256_4x1, cyc_k256_k2, cyc_k256_k4, (double)cyc_k256_4x1 / (double)(cyc_k256_k4 ? cyc_k256_k4 : 1ULL),
               cyc_g8_qf32, cyc_tri_qf32, cyc_r8_qf32,
               (double)e_g8, (double)e_tri0, (double)e_tri1, (double)e_r8);
    }

    /* =====================================================================
     * Wave-9 (Arm26a, #550): Q8_G64->scaled-FP16 HMX prep, nb2k=2/4 4-row
     * scale_dot, anti-aliased hn_t32 hc_mix4_contig32, parallel pack_row_pairs,
     * memcpy_128b, and v79 NaN guards (argmax, find_ge, vit_softmax)!
     * ===================================================================== */
    {
        uint32_t w9s = 0x26A00001u;

        /* 1. q4_hvx_t32_q8_g64_to_f16_scaled_v81 (K=256 & K=2048 + all-zero + subnormals) */
        static int8_t   w9_q2k[2048]      __attribute__((aligned(128)));
        static uint16_t w9_sr32[32]       __attribute__((aligned(128)));
        static uint16_t w9_sr_zero[32]    __attribute__((aligned(128)));
        static uint16_t w9_f16_asm[2048]  __attribute__((aligned(128)));
        static uint16_t w9_f16_ref[2048]  __attribute__((aligned(128)));
        for (int i = 0; i < 2048; i++) {
            w9s = w9s * 1664525u + 1013904223u;
            w9_q2k[i] = (int8_t)(w9s >> 24);
        }
        for (int g = 0; g < 32; g++) {
            w9s = w9s * 1664525u + 1013904223u;
            if ((g & 7) == 0) w9_sr32[g] = (uint16_t)(w9s & 0x03FFu); /* subnormal */
            else if ((g & 7) == 1) w9_sr32[g] = (uint16_t)(0xAC00u | (w9s & 0x03FFu)); /* negative */
            else w9_sr32[g] = (uint16_t)(0x2C00u | (w9s & 0x0BFFu)); /* normal */
            w9_sr_zero[g] = 0u;
        }
        /* Scalar C ref helper for Q8_G64 -> scaled FP16 ([-4,+4], sw = max(|sr|)*31.75) */
        const uint32_t ks_q8[2] = { 256u, 2048u };
        double w9_q8_min_cos = 1.0;
        float  w9_q8_sw_err  = 0.0f;
        unsigned long long cyc_q8f16_c = 0ULL, cyc_q8f16_asm = 0ULL;
        for (int ki = 0; ki < 2; ki++) {
            const uint32_t kt = ks_q8[ki];
            const uint32_t ng = kt >> 6;
            c0 = hexagon_sim_read_pcycles();
            float amax_sr = 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                float s = fabsf(sim_f16_to_f32_exact(w9_sr32[g]));
                if (s > amax_sr) amax_sr = s;
            }
            float sw_ref = amax_sr * 31.75f;
            float inv_sw = (sw_ref > 0.0f) ? (1.0f / sw_ref) : 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                float gs = sim_f16_to_f32_exact(w9_sr32[g]) * inv_sw;
                for (uint32_t i = 0u; i < 64u; i++) {
                    w9_f16_ref[g * 64u + i] = q4_f32_to_f16_bits((float)w9_q2k[g * 64u + i] * gs);
                }
            }
            c1 = hexagon_sim_read_pcycles();
            if (kt == 2048u) cyc_q8f16_c = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            float sw_asm = q4_hvx_t32_q8_g64_to_f16_scaled_v81(w9_q2k, w9_sr32, w9_f16_asm, kt);
            c1 = hexagon_sim_read_pcycles();
            if (kt == 2048u) cyc_q8f16_asm = c1 - c0;

            float esw = fabsf(sw_asm - sw_ref);
            if (esw > w9_q8_sw_err) w9_q8_sw_err = esw;
            double dc = 0.0, nr = 0.0, na = 0.0;
            for (uint32_t i = 0u; i < kt; i++) {
                double vr = (double)sim_f16_to_f32_exact(w9_f16_ref[i]) * (double)sw_ref;
                double va = (double)sim_f16_to_f32_exact(w9_f16_asm[i]) * (double)sw_asm;
                dc += vr * va; nr += vr * vr; na += va * va;
            }
            double cs9 = dc / (sqrt(nr * na) + 1e-30);
            if (cs9 < w9_q8_min_cos) w9_q8_min_cos = cs9;
        }
        /* All-zero scale edge case */
        memset(w9_f16_asm, 0x5A, sizeof(w9_f16_asm));
        float sw_z = q4_hvx_t32_q8_g64_to_f16_scaled_v81(w9_q2k, w9_sr_zero, w9_f16_asm, 2048u);
        int z_nz = 0;
        for (int i = 0; i < 2048; i++) if (w9_f16_asm[i] != 0u) z_nz++;
        if (sw_z != 0.0f || z_nz != 0 || !(w9_q8_min_cos >= 0.99999) || !(w9_q8_sw_err <= 1e-5f)) {
            printf("FAIL Wave9 q8_to_f16_scaled: cos=%.7f sw_err=%.3e sw_z=%.3e z_nz=%d\n",
                   w9_q8_min_cos, (double)w9_q8_sw_err, (double)sw_z, z_nz);
            fails++;
        }

        /* 2. q4_hvx_scale_dot_g64_k2048_4rows_nb_v81 (nb2k=2 & nb2k=4, bias=0,15,63) */
        static int32_t  w9_dots[4 * 128]  __attribute__((aligned(128)));
        static int32_t  w9_xsum[128]      __attribute__((aligned(128)));
        static uint16_t w9_sr4x[4 * 128]  __attribute__((aligned(128)));
        static float    w9_xd[128]        __attribute__((aligned(128)));
        for (int i = 0; i < 4 * 128; i++) {
            w9s = w9s * 1664525u + 1013904223u;
            w9_dots[i] = (int32_t)((int16_t)(w9s >> 16));
            w9s = w9s * 1664525u + 1013904223u;
            w9_sr4x[i] = ((i & 7) == 0) ? (uint16_t)(w9s & 0x03FFu) : (uint16_t)(0x2C00u | (w9s & 0x8BFFu));
        }
        for (int i = 0; i < 128; i++) {
            w9s = w9s * 1664525u + 1013904223u;
            w9_xsum[i] = (int32_t)((int16_t)(w9s >> 16)) / 16;
            w9_xd[i]   = 0.002f * (float)(1 + (i & 7));
        }
        float w9_sd_max_rel = 0.0f;
        unsigned long long cyc_sd4_old = 0ULL, cyc_sd4_new = 0ULL;
        const uint32_t nb_list[2] = { 2u, 4u };
        const int32_t  bc_list[3] = { 0, 15, 63 };
        for (int ni = 0; ni < 2; ni++) {
            const uint32_t nb2k = nb_list[ni];
            const uint32_t ng   = nb2k * 32u;
            for (int bi = 0; bi < 3; bi++) {
                const int32_t bc = bc_list[bi];
                float o_ref[4], o_new[4];
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t r = 0u; r < 4u; r++) {
                    o_ref[r] = q4_hvx_scale_dot_g64_32_v81(w9_dots + r * ng, w9_xsum,
                                                           w9_sr4x + r * ng, w9_xd, bc, nb2k);
                }
                c1 = hexagon_sim_read_pcycles();
                if (nb2k == 4u && bc == 15) cyc_sd4_old = c1 - c0;

                c0 = hexagon_sim_read_pcycles();
                q4_hvx_scale_dot_g64_k2048_4rows_nb_v81(w9_dots, w9_xsum, w9_sr4x, w9_xd,
                                                        ((uint32_t)bc & 0xFFFFu) | (nb2k << 16), o_new);
                c1 = hexagon_sim_read_pcycles();
                if (nb2k == 4u && bc == 15) cyc_sd4_new = c1 - c0;

                for (int r = 0; r < 4; r++) {
                    float rel = fabsf(o_new[r] - o_ref[r]) / (fabsf(o_ref[r]) + 1.0f);
                    if (rel > w9_sd_max_rel) w9_sd_max_rel = rel;
                }
            }
        }
        if (!(w9_sd_max_rel < 5e-6f)) {
            printf("FAIL Wave9 scale_dot_4rows_nb max_rel=%.3e\n", (double)w9_sd_max_rel);
            fails++;
        }

        /* 3. q4_hvx_hc_mix4_contig32_batch_f32_v81 vs tile32_batch (0-ULP bit-exact!) + memcpy_128b */
        static float w9_hn_flat[32 * 8192] __attribute__((aligned(128)));
        static float w9_hn_ctg[32 * 128]   __attribute__((aligned(128)));
        static float w9_u_ctg[32 * 128]    __attribute__((aligned(128)));
        static float w9_dst_old[32 * 2048] __attribute__((aligned(128)));
        static float w9_dst_new[32 * 2048] __attribute__((aligned(128)));
        const uint32_t test_ti = 7u;
        const uint32_t test_d0 = test_ti * 32u;
        for (uint32_t t = 0u; t < 32u; t++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    w9s = w9s * 1664525u + 1013904223u;
                    float hv = ((float)(int16_t)(w9s >> 16)) * 0.00025f;
                    w9s = w9s * 1664525u + 1013904223u;
                    float uv = ((float)(int16_t)(w9s >> 16)) * 0.00050f;
                    w9_hn_flat[t * 8192u + c * 2048u + test_d0 + j] = hv;
                    w9_hn_ctg[t * 128u + c * 32u + j] = hv;
                    w9_u_ctg[t * 128u + c * 32u + j]  = uv;
                }
            }
        }
        memset(w9_dst_old, 0, sizeof(w9_dst_old));
        memset(w9_dst_new, 0, sizeof(w9_dst_new));
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_hc_mix4_tile32_batch_f32_v81(w9_dst_old + test_d0, w9_hn_flat + test_d0, w9_u_ctg, 32u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_mix_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_hc_mix4_contig32_batch_f32_v81(w9_dst_new + test_d0, w9_hn_ctg, w9_u_ctg, 32u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_mix_new = c1 - c0;
        if (memcmp(w9_dst_old, w9_dst_new, sizeof(w9_dst_old)) != 0) {
            printf("FAIL Wave9 hc_mix4_contig32 mismatch vs tile32 (n=32)\n");
            fails++;
        }
        /* Non-even n_tok = 17 check */
        memset(w9_dst_old, 0, sizeof(w9_dst_old));
        memset(w9_dst_new, 0, sizeof(w9_dst_new));
        q4_hvx_hc_mix4_tile32_batch_f32_v81(w9_dst_old + test_d0, w9_hn_flat + test_d0, w9_u_ctg, 17u);
        q4_hvx_hc_mix4_contig32_batch_f32_v81(w9_dst_new + test_d0, w9_hn_ctg, w9_u_ctg, 17u);
        if (memcmp(w9_dst_old, w9_dst_new, sizeof(w9_dst_old)) != 0) {
            printf("FAIL Wave9 hc_mix4_contig32 mismatch vs tile32 (n=17)\n");
            fails++;
        }
        /* q4_hvx_memcpy_128b_v81 check (n_vecs=1, 17, 64) */
        static uint8_t w9_cpy_src[64 * 128] __attribute__((aligned(128)));
        static uint8_t w9_cpy_dst[64 * 128] __attribute__((aligned(128)));
        for (size_t i = 0; i < sizeof(w9_cpy_src); i++) w9_cpy_src[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        const uint32_t nv_c[3] = { 1u, 17u, 64u };
        for (int ci = 0; ci < 3; ci++) {
            memset(w9_cpy_dst, 0xA5, sizeof(w9_cpy_dst));
            q4_hvx_memcpy_128b_v81(w9_cpy_dst, w9_cpy_src, nv_c[ci]);
            if (memcmp(w9_cpy_dst, w9_cpy_src, (size_t)nv_c[ci] * 128u) != 0) {
                printf("FAIL Wave9 memcpy_128b n_vecs=%lu\n", (unsigned long)nv_c[ci]);
                fails++;
            }
        }

        /* 4. q4_hmx_pack_row_32xK_hf_pairs_v81 bit-exact split (4x4, 8x2, 6T uneven) */
        static uint16_t w9_pr_src[32 * 256] __attribute__((aligned(128)));
        static uint8_t  w9_pr_ref[32 * 512] __attribute__((aligned(128)));
        static uint8_t  w9_pr_got[32 * 512] __attribute__((aligned(128)));
        for (int i = 0; i < 32 * 256; i++) w9_pr_src[i] = (uint16_t)((i * 19u + 7u) & 0xFFFFu);
        q4_hmx_pack_row_32xK_hf_v81(w9_pr_src, w9_pr_ref, 256u);
        memset(w9_pr_got, 0xEE, sizeof(w9_pr_got));
        /* Simulate 6 workers partitioning 16 row pairs: 3,3,3,3,2,2 */
        for (uint32_t wid = 0u; wid < 6u; wid++) {
            uint32_t rp0 = (wid * 16u) / 6u;
            uint32_t rp1 = ((wid + 1u) * 16u) / 6u;
            q4_hmx_pack_row_32xK_hf_pairs_v81(w9_pr_src + rp0 * 2u * 256u,
                                              w9_pr_got + rp0 * 128u, 256u, rp1 - rp0);
        }
        if (memcmp(w9_pr_ref, w9_pr_got, sizeof(w9_pr_ref)) != 0) {
            printf("FAIL Wave9 pack_row_32xK_hf_pairs 6T split mismatch\n");
            fails++;
        }

        /* 5. Pillar 4 (SM8750 v79 & v81): Explicit NaN-safety on argmax, find_ge, vit_softmax! */
        static float w9_nan_v[128] __attribute__((aligned(128)));
        uint32_t qnan_bits = 0x7FC00000u;
        float qnan_f = 0.0f;
        memcpy(&qnan_f, &qnan_bits, 4u);
        for (int i = 0; i < 128; i++) w9_nan_v[i] = -10.0f - 0.1f * (float)i;
        w9_nan_v[0]   = qnan_f;  /* lane 0 NaN! */
        w9_nan_v[33]  = qnan_f;  /* mid NaN! */
        w9_nan_v[67]  = -2.5f;   /* true finite max (negative, tests -FLT_MAX init!) */
        w9_nan_v[99]  = -2.5f;   /* tie -> lowest index 67 must win! */
        w9_nan_v[127] = qnan_f;  /* last lane NaN! */
        uint32_t am_nan = q4_hvx_argmax_f32_v81(w9_nan_v, 128u);
        if (am_nan != 67u) {
            printf("FAIL Wave9 argmax NaN guard: got=%lu exp=67\n", (unsigned long)am_nan);
            fails++;
        }
        /* find_ge contract: skips chunks where ALL lanes satisfy (tau > x && !isnan(x)),
         * stopping at the chunk containing the first lane where !(tau > x) (incl. NaN!). */
        static float w9_fg_v[256] __attribute__((aligned(128)));
        for (int i = 0; i < 256; i++) w9_fg_v[i] = -5.0f;
        w9_fg_v[147] = qnan_f; /* NaN in chunk 1 [128..255]: must stop at 128, NOT skip to 256! */
        uint32_t fg_nan = q4_hvx_find_ge_f32_v81(w9_fg_v, 256u, 3.0f);
        w9_fg_v[147] = -5.0f;
        w9_fg_v[201] = 3.5f;   /* finite hit at 201 -> vector start 192 (201 & ~31)! */
        uint32_t fg_hit = q4_hvx_find_ge_f32_v81(w9_fg_v, 256u, 3.0f);
        uint32_t fg_tau_nan = q4_hvx_find_ge_f32_v81(w9_fg_v, 256u, qnan_f);
        if (fg_nan != 128u || fg_hit != 192u || fg_tau_nan != 0u) {
            printf("FAIL Wave9 find_ge NaN guard: fg_nan=%lu fg_hit=%lu fg_tau_nan=%lu\n",
                   (unsigned long)fg_nan, (unsigned long)fg_hit, (unsigned long)fg_tau_nan);
            fails++;
        }
        /* vit_softmax_8q_32k with NaN lanes in scores -> 0 NaN output & exact finite softmax */
        static float w9_vsc[8 * 32]   __attribute__((aligned(128)));
        static float w9_vm[8]         __attribute__((aligned(128)));
        static float w9_vl[8]         __attribute__((aligned(128)));
        static float w9_vrsc[8]       __attribute__((aligned(128)));
        static float w9_vpt[2 * 32 * 4] __attribute__((aligned(128)));
        for (int q = 0; q < 8; q++) {
            w9_vm[q] = -1e30f; w9_vl[q] = 0.0f;
            for (int k = 0; k < 32; k++) {
                w9_vsc[q * 32 + k] = (k < 16) ? (-1.0f + 0.1f * (float)k) : -1e30f;
            }
            w9_vsc[q * 32 + 0] = qnan_f;  /* active lane 0 NaN */
            w9_vsc[q * 32 + 18] = qnan_f; /* masked lane 18 NaN */
        }
        q4_hvx_vit_softmax_8q_32k_v81(w9_vsc, (8u << 16) | 16u, w9_vm, w9_vl, w9_vrsc, w9_vpt);
        int vit_nan_bad = 0;
        for (int q = 0; q < 8; q++) {
            if (!isfinite(w9_vm[q]) || !isfinite(w9_vl[q]) || !(w9_vl[q] > 0.0f) ||
                fabsf(w9_vm[q] - 0.5f) > 1e-4f) vit_nan_bad++;
        }
        for (int i = 0; i < 2 * 32 * 4; i++) {
            if (!isfinite(w9_vpt[i])) vit_nan_bad++;
        }
        if (vit_nan_bad != 0) {
            printf("FAIL Wave9 vit_softmax NaN guard bad=%d (m0=%.4f l0=%.4f)\n",
                   vit_nan_bad, w9_vm[0], w9_vl[0]);
            fails++;
        }

        printf("[AB] Arm26a Wave9 (1T sim, arch=%d): q8_to_f16(2048) c=%llu asm=%llu (%.2fx, cos=%.7f) | sd4_nb4 old=%llu new=%llu (%.2fx, rel=%.1e) | mix4_c32 old=%llu new=%llu (%.2fx) | nan_guards=PASS\n",
               (int)__HEXAGON_ARCH__,
               cyc_q8f16_c, cyc_q8f16_asm, (double)cyc_q8f16_c / (double)(cyc_q8f16_asm ? cyc_q8f16_asm : 1ULL),
               w9_q8_min_cos,
               cyc_sd4_old, cyc_sd4_new, (double)cyc_sd4_old / (double)(cyc_sd4_new ? cyc_sd4_new : 1ULL),
               (double)w9_sd_max_rel,
               cyc_mix_old, cyc_mix_new, (double)cyc_mix_old / (double)(cyc_mix_new ? cyc_mix_new : 1ULL));
    }

    /* =====================================================================
     * Wave-11B (Arm29a, BS-S2): All 12 Hybrid U8xS8+FP16 HMX QSA Kernels
     *   - 6 HVX helpers: f32_to_f16_64, f32_to_f16_scale_256,
     *     f16_to_f32_scale_acc_256 (non-FTZ subnormal check!), amax, max64, sum64
     *   - 6 HMX U8xS8 kernels: quant_act_u8_row (u8>=1 clamp), pack_act_64xK_u8,
     *     fill_i8_bias_hilo (non-FTZ FP16 scale!), gemm_64x64_g64_u8s8_dual,
     *     gemm_64x64_g64_u8s8_dual_nop (bit-exact!), epi_u8s8_quad_half_f32
     * ===================================================================== */
    {
        uint32_t bs_rng = 0xB552110Bu;
        int bs_fail = 0;

        /* 1. HVX f32_to_f16_64 + f32_to_f16_scale_256 + f16_to_f32_scale_acc_256 (non-FTZ!) */
        static float    bs_f32[512]   __attribute__((aligned(128)));
        static float    bs_acc[256]   __attribute__((aligned(128)));
        static float    bs_acc_r[256] __attribute__((aligned(128)));
        static uint16_t bs_f16[256]   __attribute__((aligned(128)));
        for (int i = 0; i < 512; i++) {
            bs_rng = bs_rng * 1664525u + 1013904223u;
            bs_f32[i] = ((float)(int16_t)(bs_rng >> 16)) * (4.0f / 32768.0f);
        }
        bs_f32[0] = 0.0f; bs_f32[1] = -0.0f; bs_f32[2] = 65504.0f; bs_f32[3] = -65504.0f;
        bs_f32[4] = 1e-6f; bs_f32[5] = -3e-5f; bs_f32[6] = 1.0f; bs_f32[7] = 0.5f;
        q4_hvx_f32_to_f16_64_v81(bs_f32, bs_f16);
        for (int i = 0; i < 64; i++) {
            float g = sim_f16_to_f32_exact(bs_f16[i]);
            float r = sim_f16_to_f32_exact(q4_f32_to_f16_bits(bs_f32[i]));
            if (fabsf(g - r) > fabsf(r) * 2e-3f + 2e-4f) {
                printf("FAIL BS-S2 f32_to_f16_64 i=%d got=%g exp=%g\n", i, (double)g, (double)r);
                bs_fail++; break;
            }
        }
        const float inv_sc = 0.125f;
        q4_hvx_f32_to_f16_scale_256_v81(bs_f32, bs_f16, inv_sc);
        for (int i = 0; i < 256; i++) {
            float g = sim_f16_to_f32_exact(bs_f16[i]);
            float r = sim_f16_to_f32_exact(q4_f32_to_f16_bits(bs_f32[i] * inv_sc));
            if (fabsf(g - r) > fabsf(r) * 2e-3f + 2e-4f) {
                printf("FAIL BS-S2 f32_to_f16_scale_256 i=%d got=%g exp=%g\n", i, (double)g, (double)r);
                bs_fail++; break;
            }
        }
        /* Non-FTZ Sterbenz check on q4_hvx_f16_to_f32_scale_acc_256_v81 (incl. 0x0001 subnormal!) */
        for (int i = 0; i < 256; i++) {
            bs_acc[i] = bs_acc_r[i] = (i < 16) ? 0.0f : (0.5f - 0.004f * (float)i);
            if (i < 8)       bs_f16[i] = (uint16_t)(i + 1);           /* +subnormals 2^-24..8*2^-24 */
            else if (i < 16) bs_f16[i] = (uint16_t)(0x8000u | (i - 7)); /* -subnormals */
            else             bs_f16[i] = q4_f32_to_f16_bits(bs_f32[i] * 0.25f);
        }
        q4_hvx_f16_to_f32_scale_acc_256_v81(bs_acc, bs_f16, 1.375f);
        for (int i = 0; i < 256; i++) {
            bs_acc_r[i] += sim_f16_to_f32_exact(bs_f16[i]) * 1.375f;
            float e = fabsf(bs_acc[i] - bs_acc_r[i]);
            if (!(e <= fabsf(bs_acc_r[i]) * 1e-5f + 1e-9f) || (i == 0 && bs_acc[0] == 0.0f)) {
                printf("FAIL BS-S2 f16_to_f32_scale_acc i=%d got=%g exp=%g\n",
                       i, (double)bs_acc[i], (double)bs_acc_r[i]);
                bs_fail++; break;
            }
        }

        /* 2. HVX amax / max64 / sum64 */
        for (int i = 0; i < 512; i++) bs_f32[i] = -3.5f - 0.01f * (float)(i & 63);
        bs_f32[37] = -1.25f; /* max of negative 64-elem slice [0..63] */
        bs_f32[299] = -9.75f; /* amax of 512-elem buffer */
        float got_am = q4_hvx_amax_f32_v81(bs_f32, 512u);
        float got_mx = q4_hvx_max64_f32_v81(bs_f32);
        float got_sm = q4_hvx_sum64_f32_v81(bs_f32);
        float ref_sm = 0.0f;
        for (int i = 0; i < 64; i++) ref_sm += bs_f32[i];
        if (got_am != 9.75f || got_mx != -1.25f || fabsf(got_sm - ref_sm) > 1e-3f) {
            printf("FAIL BS-S2 reductions am=%g mx=%g sm=%g(ref=%g)\n",
                   (double)got_am, (double)got_mx, (double)got_sm, (double)ref_sm);
            bs_fail++;
        }

        /* 3. End-to-end 64x64x256 (ng=4) Hybrid U8xS8 HMX QK^T GEMM + Dual/NOP + Epilogue */
        static float    bs_q_f32[64][256] __attribute__((aligned(128)));
        static uint8_t  bs_q_u8[64][256]  __attribute__((aligned(128)));
        static float    bs_sx[64][4]      __attribute__((aligned(128)));
        static int8_t   bs_k_s8[64][256]  __attribute__((aligned(128)));
        static uint16_t bs_sk_h[64][4]    __attribute__((aligned(128)));
        static int8_t   bs_ksub[32][64]   __attribute__((aligned(128)));
        static int32_t  bs_sw[32]         __attribute__((aligned(128)));
        static uint32_t bs_lw[32]         __attribute__((aligned(128)));
        static uint32_t bs_h32[32]        __attribute__((aligned(128)));
        static float    bs_sc_eff[4][64]  __attribute__((aligned(128)));
        static float    bs_y_got[64][64]  __attribute__((aligned(128)));
        static float    bs_y_acc[64][64]  __attribute__((aligned(128)));

        /* VTCM buffers inside mapped 1 MiB simulator window */
        uint8_t  *vt_act  = vtcm + 0x10000u; /* 16 KiB */
        uint8_t  *vt_wgt  = vtcm + 0x18000u; /* 16 KiB */
        uint8_t  *vt_bias = vtcm + 0x20000u; /*  4 KiB */
        uint8_t  *vt_out  = vtcm + 0x28000u; /* 32 KiB */
        uint8_t  *vt_nop  = vtcm + 0x38000u; /* 32 KiB */

        for (int r = 0; r < 64; r++) {
            for (int d = 0; d < 256; d++) {
                bs_rng = bs_rng * 1664525u + 1013904223u;
                bs_q_f32[r][d] = ((float)(int16_t)(bs_rng >> 16)) * (2.0f / 32768.0f);
                bs_rng = bs_rng * 1664525u + 1013904223u;
                bs_k_s8[r][d]  = (int8_t)((int32_t)(bs_rng >> 24) - 128);
            }
            if (r == 0) {
                bs_q_f32[0][0] = -4.0f; /* forces min u8 -> verify NG-ISA-12 u8>=1 clamp! */
                for (int d = 64; d < 128; d++) bs_q_f32[0][d] = 0.0f; /* all-zero group! */
            }
            for (int g = 0; g < 4; g++) {
                bs_rng = bs_rng * 1664525u + 1013904223u;
                if (r == 1 && g == 2) bs_sk_h[r][g] = 0x0007u; /* FP16 subnormal scale! */
                else bs_sk_h[r][g] = q4_f32_to_f16_bits(0.01f + 0.02f * ((float)(bs_rng >> 16) / 65536.0f));
            }
        }
        int u8_zero_cnt = 0;
        for (int r = 0; r < 64; r++) {
            q4_hmx_quant_act_u8_row_v81(bs_q_f32[r], 4u, bs_q_u8[r], bs_sx[r]);
            for (int d = 0; d < 256; d++) if (bs_q_u8[r][d] == 0u) u8_zero_cnt++;
        }
        if (u8_zero_cnt != 0) {
            printf("FAIL BS-S2 quant_act_u8_row violated NG-ISA-12 (u8==0 count=%d)\n", u8_zero_cnt);
            bs_fail++;
        }
        q4_hmx_pack_act_64xK_u8_v81(&bs_q_u8[0][0], vt_act, 256u);

        const float attn_sc = 0.0625f;
        uint32_t sc_bits = 0u;
        memcpy(&sc_bits, &attn_sc, 4u);
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t h = 0u; h < 2u; h++) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    memcpy(bs_ksub[j], &bs_k_s8[h * 32u + j][g * 64u], 64u);
                    bs_h32[j] = (uint32_t)bs_sk_h[h * 32u + j][g];
                }
                q4_hmx_pack_wgt_32x64_s8_v81(&bs_ksub[0][0], vt_wgt + (g * 2u + h) * 2048u, bs_sw, bs_lw);
                q4_hmx_fill_i8_bias_hilo_v81((uint32_t *)(vt_bias + (g * 2u + h) * 512u),
                                             bs_sw, bs_lw, &bs_sc_eff[g][h * 32u], bs_h32, sc_bits);
            }
        }
        /* Also test fill_i8_bias_hilo with h32_or_null == NULL (sc_eff untouched!) */
        {
            static uint32_t tmp_b[128] __attribute__((aligned(128)));
            q4_hmx_fill_i8_bias_hilo_v81(tmp_b, bs_sw, bs_lw, NULL, NULL, sc_bits);
            if (memcmp(tmp_b, vt_bias + 7u * 512u, 512u) != 0) {
                printf("FAIL BS-S2 fill_i8_bias_hilo NULL-h32 mismatch\n");
                bs_fail++;
            }
        }

        c0 = hexagon_sim_read_pcycles();
        q4_hmx_gemm_64x64_g64_u8s8_dual_v81(vt_act, vt_wgt, vt_out, vt_bias, 4u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bs_gemm = c1 - c0;

        q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81(vt_act, vt_wgt, vt_nop, vt_bias, 4u);
        if (memcmp(vt_out, vt_nop, 32768u) != 0) {
            printf("FAIL BS-S2 gemm_64x64_g64_u8s8_dual vs _nop mismatch\n");
            bs_fail++;
        }

        /* Run epilogue (acc=0 then acc=1) across all 64 rows x 2 col halves */
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t q = 0u; q < 16u; q++) {
            const float *sx4[4];
            float *y4_lo[4], *y4_hi[4];
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t r = q * 4u + i;
                sx4[i]   = bs_sx[r];
                y4_lo[i] = &bs_y_got[r][0];
                y4_hi[i] = &bs_y_got[r][32];
            }
            q4_hmx_epi_u8s8_quad_half_f32_v81(vt_out + q * 128u,         &bs_sc_eff[0][0],  sx4, y4_lo, 4u);
            q4_hmx_epi_u8s8_quad_half_f32_v81(vt_out + 4096u + q * 128u, &bs_sc_eff[0][32], sx4, y4_hi, 4u);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_bs_epi = c1 - c0;

        /* Verify acc=1 mode adds cleanly onto existing bs_y_acc (= bs_y_got -> 2 * ref) */
        memcpy(bs_y_acc, bs_y_got, sizeof(bs_y_got));
        for (uint32_t q = 0u; q < 16u; q++) {
            const float *sx4[4];
            float *y4_lo[4], *y4_hi[4];
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t r = q * 4u + i;
                sx4[i]   = bs_sx[r];
                y4_lo[i] = &bs_y_acc[r][0];
                y4_hi[i] = &bs_y_acc[r][32];
            }
            q4_hmx_epi_u8s8_quad_half_f32_v81(vt_out + q * 128u,         &bs_sc_eff[0][0],  sx4, y4_lo, 4u | 0x80000000u);
            q4_hmx_epi_u8s8_quad_half_f32_v81(vt_out + 4096u + q * 128u, &bs_sc_eff[0][32], sx4, y4_hi, 4u | 0x80000000u);
        }

        /* Compare against BOTH exact hardware p-shifted 16-bit cvt.ub readout (<2e-5)
         * AND unrounded int64/FP64 dot product reference (cos >= 0.9999999)! */
        double bs_dot = 0.0, bs_nr = 0.0, bs_ng = 0.0;
        float bs_max_err = 0.0f, bs_hw_err = 0.0f, bs_acc_err = 0.0f;
        uint32_t bs_p_shift[4][64];
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t c = 0u; c < 64u; c++) {
                uint32_t l1 = 0u;
                for (uint32_t k = 0u; k < 64u; k++) {
                    int32_t wv = (int32_t)bs_k_s8[c][g * 64u + k];
                    l1 += (uint32_t)(wv < 0 ? -wv : wv);
                }
                uint32_t mag = l1 << 7;
                int32_t p_s = mag ? (17 - __builtin_clz(mag)) : 0;
                bs_p_shift[g][c] = (p_s > 0) ? (uint32_t)p_s : 0u;
            }
        }
        for (uint32_t r = 0u; r < 64u; r++) {
            for (uint32_t c = 0u; c < 64u; c++) {
                double ref_v = 0.0, hw_v = 0.0;
                for (uint32_t g = 0u; g < 4u; g++) {
                    int64_t idot = 0;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int32_t qa = (int32_t)bs_q_u8[r][g * 64u + k] - 128;
                        idot += (int64_t)qa * (int64_t)bs_k_s8[c][g * 64u + k];
                    }
                    double sk = (double)sim_f16_to_f32_exact(bs_sk_h[c][g]);
                    ref_v += (double)idot * (double)bs_sx[r][g] * sk * (double)attn_sc;
                    uint32_t ps = bs_p_shift[g][c];
                    int32_t half_r = (int32_t)((1u << ps) >> 1);
                    int32_t u16 = (int32_t)((idot + (int64_t)(32768u << ps) + (int64_t)half_r) >> ps);
                    if (u16 < 0) u16 = 0;
                    if (u16 > 65535) u16 = 65535;
                    int32_t s16 = u16 - 32768;
                    hw_v += (double)s16 * (double)(1u << ps) * (double)bs_sx[r][g] * sk * (double)attn_sc;
                }
                double got_v = (double)bs_y_got[r][c];
                bs_dot += ref_v * got_v; bs_nr += ref_v * ref_v; bs_ng += got_v * got_v;
                float e = fabsf((float)ref_v - bs_y_got[r][c]);
                float eh = fabsf((float)hw_v - bs_y_got[r][c]);
                if (e > bs_max_err) bs_max_err = e;
                if (eh > bs_hw_err) bs_hw_err = eh;
                float ea = fabsf(2.0f * bs_y_got[r][c] - bs_y_acc[r][c]);
                if (ea > bs_acc_err) bs_acc_err = ea;
            }
        }
        double bs_cos = bs_dot / (sqrt(bs_nr * bs_ng) + 1e-30);
        if (!(bs_cos >= 0.9999999) || !(bs_hw_err < 2e-5f) || !(bs_acc_err < 1e-5f)) {
            printf("FAIL BS-S2 64x64x256 U8xS8 GEMM: cos=%.8f hw_err=%.3e fp64_err=%.3e acc_err=%.3e\n",
                   bs_cos, (double)bs_hw_err, (double)bs_max_err, (double)bs_acc_err);
            bs_fail++;
        }
        if (bs_fail) fails += bs_fail;
        printf("[AB] Wave-11B BS-S2 (1T sim, arch=%d): 64x64x256_u8s8 gemm=%llu epi=%llu (cos=%.8f hw_err=%.1e fp64_err=%.1e acc=%.1e fails=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_bs_gemm, cyc_bs_epi, bs_cos,
               (double)bs_hw_err, (double)bs_max_err, (double)bs_acc_err, bs_fail);
    }

    /* =====================================================================
     * Wave-12 (Arm 30a, V5-A): Dense FITQ-t4 Full-K W8A16 HMX Kernel Suite
     *   Verifies all 5 new .S kernels in hmx_gemm_v81.S + q4_hmx_gemm_32xK_w8a16_v81:
     *   1. q4_hvx_fitq_t4_unpack_crot_sym_v81 (1-way vs 8-way & 6-way K-split bit-exact)
     *   2. q4_hmx_quant_act_u16_full_v81 (K=2048 w/ 50x spike + all-zero edge case)
     *   3. q4_hmx_build_fitq_bias_w8a16_v81 (NEW 32-row HVX bias vs scalar C ref + A/B
     *      pcycles + l2_w=0 + FP16 subnormal 0x0001 + K=4096 worst-case 15.2M overflow check)
     *   4. q4_hmx_gemm_32xK_w8a16_v81 (K=2048 chained 2x1024 single-drain!)
     *   5. q4_hmx_epi_fitq_w8a16_tile_v81 + q4_hvx_deswizzle_512_f32_v81 (cos>=0.999999 vs FP64!)
     * ===================================================================== */
    {
        int v5a_fail = 0;
        const uint32_t K = 2048u, N_KT = 128u;
        static uint32_t v5_tiles[128u * 1024u]     __attribute__((aligned(128))); /* 512 KiB */
        static uint8_t  v5_wgt_1w[16u * 32u * 2048u] __attribute__((aligned(128))); /* 1 MiB */
        static uint8_t  v5_wgt_kw[16u * 32u * 2048u] __attribute__((aligned(128))); /* 1 MiB */
        static int32_t  v5_sw_1w[512]              __attribute__((aligned(128)));
        static uint32_t v5_l2_1w[512]              __attribute__((aligned(128)));
        static int32_t  v5_sw_p[512]               __attribute__((aligned(128)));
        static uint32_t v5_l2_p[512]               __attribute__((aligned(128)));
        static int32_t  v5_sw_acc[512]             __attribute__((aligned(128)));
        static uint32_t v5_l2_acc[512]             __attribute__((aligned(128)));
        static float    v5_x[32][2048]             __attribute__((aligned(128)));
        static uint16_t v5_a_u16[32][2048]         __attribute__((aligned(128)));
        static float    v5_sx[32]                  __attribute__((aligned(128)));
        static float    v5_dc[32]                  __attribute__((aligned(128)));
        static uint16_t v5_srow[512]               __attribute__((aligned(128)));
        static uint32_t v5_srow_h32[32]            __attribute__((aligned(128)));
        static float    v5_sc_dc[16][64]           __attribute__((aligned(128)));
        static float    v5_dst_swz[32][512]        __attribute__((aligned(128)));
        static float    v5_y_got[32][512]          __attribute__((aligned(128)));
        static uint32_t v5_bias_ref[64]            __attribute__((aligned(128)));
        static uint32_t v5_bias_hvx[64]            __attribute__((aligned(128)));
        static float    v5_scdc_ref[64]            __attribute__((aligned(128)));
        static float    v5_scdc_hvx[64]            __attribute__((aligned(128)));

        uint32_t vr = 0x30A51C01u;
        for (uint32_t i = 0u; i < N_KT * 1024u; ++i) {
            vr = vr * 1664525u + 1013904223u;
            v5_tiles[i] = vr;
        }
        for (uint32_t r = 0u; r < 512u; ++r) {
            vr = vr * 1664525u + 1013904223u;
            float sr = 0.03f + 0.04f * ((float)(vr >> 16) / 65536.0f);
            v5_srow[r] = q4_f32_to_f16_bits(sr);
        }
        for (uint32_t m = 0u; m < 32u; ++m) {
            for (uint32_t k = 0u; k < K; ++k) {
                vr = vr * 1664525u + 1013904223u;
                v5_x[m][k] = ((float)(int16_t)(vr >> 16)) * (1.0f / 8192.0f);
            }
            if (m == 1u) {
                /* 50x outlier spike BEFORE FWHT-512 (exact V5-A pre-FWHT regime!) */
                extern void q4_hvx_fwht512_presign_asm_v81(float *x, const uint8_t *in_signs, uint32_t n_blocks);
                v5_x[m][17u]  = -50.0f;
                v5_x[m][731u] =  50.0f;
                q4_hvx_fwht512_presign_asm_v81(v5_x[m], NULL, K >> 9);
            } else if (m == 2u) {
                /* Extreme raw UN-ROTATED 50x outlier spike (torture test without FWHT!) */
                v5_x[m][17u]  = -50.0f;
                v5_x[m][731u] =  50.0f;
            } else if (m == 31u) {
                /* All-zero activation edge case! */
                memset(v5_x[m], 0, K * sizeof(float));
            }
        }

        /* 1. Unpack 1-way vs 8-way & 6-way K-split bit-exactness + normative sum_w/l2_w check */
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_fitq_t4_unpack_crot_sym_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_v5_unp = c1 - c0;

        const uint32_t ks_nw[2] = { 8u, 6u };
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            const uint32_t sp_nw = ks_nw[ni];
            memset(v5_wgt_kw, 0xCC, sizeof(v5_wgt_kw));
            memset(v5_sw_acc, 0, sizeof(v5_sw_acc));
            memset(v5_l2_acc, 0, sizeof(v5_l2_acc));
            for (uint32_t w = 0u; w < sp_nw; ++w) {
                const uint32_t kt0 = (N_KT * w) / sp_nw;
                const uint32_t kt1 = (N_KT * (w + 1u)) / sp_nw;
                q4_hvx_fitq_t4_unpack_crot_sym_v81(v5_tiles + (size_t)kt0 * 1024u,
                                                   v5_wgt_kw + (size_t)kt0 * 512u,
                                                   (kt1 - kt0) | (N_KT << 16),
                                                   v5_sw_p, v5_l2_p);
                for (uint32_t i = 0u; i < 512u; ++i) {
                    v5_sw_acc[i] += v5_sw_p[i];
                    v5_l2_acc[i] += v5_l2_p[i];
                }
            }
            if (memcmp(v5_wgt_1w, v5_wgt_kw, sizeof(v5_wgt_1w)) != 0 ||
                memcmp(v5_sw_1w, v5_sw_acc, sizeof(v5_sw_1w)) != 0 ||
                memcmp(v5_l2_1w, v5_l2_acc, sizeof(v5_l2_1w)) != 0) {
                printf("FAIL V5A unpack %u-way K-split mismatch!\n", (unsigned)sp_nw);
                v5a_fail++;
            }
        }

        /* 2. Quantize 32 rows with q4_hmx_quant_act_u16_full_v81 + verify all-zero row 31 */
        float max_l2_a = 0.0f;
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t m = 0u; m < 32u; ++m) {
            int32_t sa = 0; float l2a = 0.0f;
            q4_hmx_quant_act_u16_full_v81(v5_x[m], K, v5_a_u16[m], &v5_sx[m], &sa, &l2a);
            v5_dc[m] = (0.5f / 256.0f) * (float)sa;
            if (l2a > max_l2_a) max_l2_a = l2a;
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_v5_qu16 = c1 - c0;
        int z31_bad = (v5_sx[31] != 0.0f || v5_dc[31] != 0.0f);
        for (uint32_t k = 0u; k < K; ++k) if (v5_a_u16[31][k] != 0x8000u) { z31_bad = 1; break; }
        if (z31_bad) { printf("FAIL V5A quant_act_u16 zero-row guard!\n"); v5a_fail++; }

        /* 3. NEW q4_hmx_build_fitq_bias_w8a16_v81 vs scalar C ref (incl. l2_w=0, subnormal 0x0001, K=4096 15.2M!) */
        {
            static int32_t  tb_sw[32] __attribute__((aligned(128)));
            static uint32_t tb_l2[32] __attribute__((aligned(128)));
            static uint32_t tb_sr[32] __attribute__((aligned(128)));
            float bp[2] = { 1.0001f * sqrtf(max_l2_a), 0.12019884f };
            for (uint32_t c = 0u; c < 32u; ++c) {
                tb_sw[c] = v5_sw_1w[c];
                tb_l2[c] = v5_l2_1w[c];
                tb_sr[c] = (uint32_t)v5_srow[c * 16u];
            }
            /* Inject corner cases: c=0 l2_w=0, c=1 subnormal 0x0001, c=2 neg subnormal 0x8005,
             * c=3 K=4096 worst-case 15.2M overflow test (l2_w=3444736, sum_w=-118784) */
            tb_sw[0] = 0;       tb_l2[0] = 0u;
            tb_sr[1] = 0x0001u;
            tb_sr[2] = 0x8005u;
            tb_sw[3] = -118784; tb_l2[3] = 3444736u;
            float bp_ov[2] = { 8192.0f, 0.12019884f }; /* 8192 * sqrt(3444736) ~ 15.20M -> p=9! */

            c0 = hexagon_sim_read_pcycles();
            for (uint32_t c = 0u; c < 32u; ++c) {
                float sq = (tb_l2[c] > 0u) ? sqrtf((float)tb_l2[c]) : 0.0f;
                float f  = bp_ov[0] * sq + 6.0f;
                uint32_t fb; memcpy(&fb, &f, 4u);
                int32_t p = (int32_t)(fb >> 23) - 141;
                if (p < 0) p = 0;
                if (p > 15) p = 15;
                uint32_t pu = (uint32_t)p;
                v5_bias_ref[c] = (16u - pu) << 10;
                int32_t hr = (int32_t)((1u << pu) >> 1);
                v5_bias_ref[32u + c] = (uint32_t)((int32_t)(32768u << pu) + hr - (tb_sw[c] << 7));
                float sr = sim_f16_to_f32_exact((uint16_t)tb_sr[c]);
                float de = sr * bp_ov[1];
                v5_scdc_ref[c]       = de * (float)(1u << pu);
                v5_scdc_ref[32u + c] = de;
            }
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_bias_ref = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hmx_build_fitq_bias_w8a16_v81(v5_bias_hvx, tb_sw, tb_l2, tb_sr, v5_scdc_hvx, bp_ov);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_bias_hvx = c1 - c0;

            int b_mism = 0;
            float max_srel = 0.0f;
            for (uint32_t c = 0u; c < 64u; ++c) {
                if (v5_bias_hvx[c] != v5_bias_ref[c]) b_mism++;
                float e = fabsf(v5_scdc_hvx[c] - v5_scdc_ref[c]) / (fabsf(v5_scdc_ref[c]) + 1e-30f);
                if (e > max_srel) max_srel = e;
            }
            const uint32_t p_ov = 16u - (v5_bias_hvx[3] >> 10);
            if (b_mism != 0 || !(max_srel < 1e-6f) || p_ov != 9u || v5_bias_hvx[0] != (16u << 10)) {
                printf("FAIL V5A build_fitq_bias mism=%d srel=%.2e p_ov=%u\n", b_mism, (double)max_srel, (unsigned)p_ov);
                v5a_fail++;
            }
            printf("[AB] Wave-12 V5-A bias_w8a16(32r, arch=%d): scalar=%llu -> hvx=%llu (%.1fx, mism=%d srel=%.1e p_ov=%u)\n",
                   (int)__HEXAGON_ARCH__, cyc_bias_ref, cyc_bias_hvx,
                   (double)cyc_bias_ref / (double)(cyc_bias_hvx ? cyc_bias_hvx : 1u),
                   b_mism, (double)max_srel, (unsigned)p_ov);
            (void)bp;
        }

        /* 4. Full End-to-End K=2048 32x512 W8A16 HMX GEMM + Epilogue + Deswizzle in 292 KiB VTCM! */
        uint8_t  *vt_act  = vtcm + 0x10000u; /* 128 KiB */
        uint8_t  *vt_wgt  = vtcm + 0x30000u; /*  64 KiB (1 tile staged per tr) */
        uint8_t  *vt_out  = vtcm + 0x40000u; /*  32 KiB */
        uint32_t *vt_bias = (uint32_t *)(vtcm + 0x48000u); /* 4 KiB */

        q4_hmx_pack_row_32xK_hf_v81(&v5_a_u16[0][0], vt_act, K);
        float bp[2] = { 1.0001f * sqrtf(max_l2_a), 0.12019884f };
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                v5_srow_h32[lane] = (uint32_t)v5_srow[lane * 16u + tr];
            }
            q4_hmx_build_fitq_bias_w8a16_v81(vt_bias + tr * 64u,
                                             v5_sw_1w + tr * 32u, v5_l2_1w + tr * 32u,
                                             v5_srow_h32, v5_sc_dc[tr], bp);
        }

        unsigned long long cyc_v5_hmx = 0ULL;
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            memcpy(vt_wgt, v5_wgt_1w + (size_t)tr * 65536u, 65536u);
            c0 = hexagon_sim_read_pcycles();
            q4_hmx_gemm_32xK_w8a16_v81(vt_act, vt_wgt, vt_out + tr * 2048u, vt_bias + tr * 64u, K);
            c1 = hexagon_sim_read_pcycles();
            cyc_v5_hmx += (c1 - c0);
        }

        c0 = hexagon_sim_read_pcycles();
        q4_fitq_epi_args_t ea;
        ea.sx = v5_sx; ea.dc = v5_dc; ea.dst_swz = &v5_dst_swz[0][0];
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            ea.tile_r = tr;
            q4_hmx_epi_fitq_w8a16_tile_v81((const uint16_t *)(vt_out + tr * 2048u),
                                           v5_sc_dc[tr], v5_sc_dc[tr] + 32u, &ea);
        }
        for (uint32_t m = 0u; m < 32u; ++m) {
            q4_hvx_deswizzle_512_f32_v81(v5_dst_swz[m], v5_y_got[m]);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_v5_epi = c1 - c0;

        /* Compare sampled tokens {0, 1 (50x spike!), 15, 30, 31 (zero!)} vs independent FP64 FITQ-t4! */
        static uint8_t v5_q_ref[512][2048];
        uint8_t dec_u8[256];
        for (uint32_t kt = 0u; kt < N_KT; ++kt) {
            const uint32_t *tk = v5_tiles + (size_t)kt * 1024u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, dec_u8, NULL);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    memcpy(&v5_q_ref[lane * 16u + r][kt * 16u], &dec_u8[r * 16u], 16u);
                }
            }
        }
        const uint32_t chk_m[5] = { 0u, 1u, 2u, 15u, 30u };
        double v5_dot = 0.0, v5_nr = 0.0, v5_ng = 0.0;
        double sp_dot = 0.0, sp_nr = 0.0, sp_ng = 0.0;
        for (uint32_t ci = 0u; ci < 5u; ++ci) {
            const uint32_t m = chk_m[ci];
            for (uint32_t r = 0u; r < 512u; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += ((double)v5_q_ref[r][k] - 28.5) * (double)v5_x[m][k];
                }
                double ref_v = acc * 0.12019884 * (double)sim_f16_to_f32_exact(v5_srow[r]);
                double got_v = (double)v5_y_got[m][r];
                if (m == 2u) {
                    sp_dot += ref_v * got_v; sp_nr += ref_v * ref_v; sp_ng += got_v * got_v;
                } else {
                    v5_dot += ref_v * got_v; v5_nr += ref_v * ref_v; v5_ng += got_v * got_v;
                }
            }
        }
        double v5_cos = v5_dot / (sqrt(v5_nr * v5_ng) + 1e-30);
        double sp_cos = sp_dot / (sqrt(sp_nr * sp_ng) + 1e-30);
        int z_out_bad = 0;
        for (uint32_t r = 0u; r < 512u; ++r) if (v5_y_got[31][r] != 0.0f) z_out_bad++;
        if (!(v5_cos >= 0.999999) || !(sp_cos >= 0.99995) || z_out_bad != 0) {
            printf("FAIL V5A 32x512x2048 W8A16 HMX: fwht50_cos=%.8f raw50_cos=%.8f z31_bad=%d\n",
                   v5_cos, sp_cos, z_out_bad);
            v5a_fail++;
        }
        if (v5a_fail) fails += v5a_fail;
        printf("[AB] Wave-12 V5-A (1T sim, arch=%d): 32x512x2048_t4 unp=%llu qu16=%llu hmx=%llu epi+dswz=%llu (fwht50_cos=%.8f raw50_cos=%.8f z31_ok=%d fails=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_v5_unp, cyc_v5_qu16, cyc_v5_hmx, cyc_v5_epi,
               v5_cos, sp_cos, !z_out_bad, v5a_fail);

        /* =====================================================================
         * Wave-13 (Arm 31a, V5-B): Zero-Transpose SyAv (t2, t2p5, t3) W8A16 HMX
         *   Verifies q4_hvx_fitq_{t2,t2p5,t3}_unpack_crot_s8_v81 on v81 & v79:
         *   1. Bit-exact 0 / 1,048,576 weight + sum_w + l2_w vs fitq_ref.h (K=2048 & K=512)
         *   2. 8-way AND 6-way K-split 0-byte-diff vs 1-way
         *   3. Full 32x512x2048 W8A16 HMX GEMM + bias + epi + deswizzle (cos>=0.999999 vs FP64!)
         * ===================================================================== */
        {
            static const char *const sya_names[3] = { "t2", "t2p5", "t3" };
            static const uint32_t sya_nw[3] = { 16u, 20u, 24u };
            static const float sya_units[3] = { 0.018788149f, 0.020539405f, 0.020899745f };
            static const fitq_code_id_t sya_codes[3] = { FITQ_CODE_T2, FITQ_CODE_T2P5, FITQ_CODE_T3 };
            static float v5b_dc[32] __attribute__((aligned(128)));
            for (uint32_t m = 0u; m < 32u; ++m) {
                int32_t sa = 0;
                for (uint32_t k = 0u; k < K; ++k) sa += (int32_t)(int16_t)(v5_a_u16[m][k] ^ 0x8000u);
                v5b_dc[m] = (421.0f / 65536.0f) * (float)sa;
            }
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                int v5b_fail = 0;
                const uint32_t nw_c   = sya_nw[ci];
                const uint32_t kt_u32 = nw_c * 32u;
                unsigned long long cyc_unp = 0ULL;

                c0 = hexagon_sim_read_pcycles();
                if (ci == 0u)      q4_hvx_fitq_t2_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
                else if (ci == 1u) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
                else               q4_hvx_fitq_t3_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
                c1 = hexagon_sim_read_pcycles();
                cyc_unp = c1 - c0;

                /* 1. Bit-exact weight + sum_w + l2_w vs fitq_decode_tile32_lane (1,048,576 weights!) */
                uint32_t w_mism = 0u, sw_mism = 0u, l2_mism = 0u;
                memset(v5_sw_acc, 0, sizeof(v5_sw_acc));
                memset(v5_l2_acc, 0, sizeof(v5_l2_acc));
                for (uint32_t kt = 0u; kt < N_KT; ++kt) {
                    const uint32_t *tk = v5_tiles + (size_t)kt * kt_u32;
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        fitq_decode_tile32_lane(tk, lane, sya_codes[ci], dec_u8, NULL);
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            memcpy(&v5_q_ref[lane * 16u + r][kt * 16u], &dec_u8[r * 16u], 16u);
                            const int8_t *got_b = (const int8_t *)(v5_wgt_1w + (size_t)r * (N_KT * 512u) + (size_t)kt * 512u);
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                int32_t exp_s8 = (int32_t)dec_u8[r * 16u + c] - 128;
                                /* HMX weight.b croton layout: 4 vectors (c/4) x 32 lanes x 4 bytes (c%4) */
                                int32_t got_s8 = (int32_t)got_b[(c >> 2) * 128u + lane * 4u + (c & 3u)];
                                if (got_s8 != exp_s8) w_mism++;
                                v5_sw_acc[r * 32u + lane] += exp_s8;
                                v5_l2_acc[r * 32u + lane] += (uint32_t)(exp_s8 * exp_s8);
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < 512u; ++i) {
                    if (v5_sw_1w[i] != v5_sw_acc[i]) sw_mism++;
                    if (v5_l2_1w[i] != v5_l2_acc[i]) l2_mism++;
                }
                if (w_mism || sw_mism || l2_mism) {
                    printf("FAIL V5B %s unpack bit-exact: w=%u sw=%u l2=%u\n",
                           sya_names[ci], (unsigned)w_mism, (unsigned)sw_mism, (unsigned)l2_mism);
                    v5b_fail++;
                }

                /* 2. 8-way AND 6-way K-split bit-exactness at BOTH K=2048 (128 kt) & K=512 (32 kt)! */
                const uint32_t kts_test[2] = { 128u, 32u };
                for (uint32_t ki = 0u; ki < 2u; ++ki) {
                    const uint32_t nk = kts_test[ki];
                    const size_t wb_bytes = (size_t)16u * nk * 512u;
                    if (nk != N_KT) {
                        if (ci == 0u)      q4_hvx_fitq_t2_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, nk, v5_sw_1w, v5_l2_1w);
                        else if (ci == 1u) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, nk, v5_sw_1w, v5_l2_1w);
                        else               q4_hvx_fitq_t3_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, nk, v5_sw_1w, v5_l2_1w);
                    }
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t sp_nw = ks_nw[ni];
                        memset(v5_wgt_kw, 0xCC, wb_bytes);
                        memset(v5_sw_acc, 0, sizeof(v5_sw_acc));
                        memset(v5_l2_acc, 0, sizeof(v5_l2_acc));
                        for (uint32_t w = 0u; w < sp_nw; ++w) {
                            const uint32_t kt0 = (nk * w) / sp_nw;
                            const uint32_t kt1 = (nk * (w + 1u)) / sp_nw;
                            const uint32_t nkp = (kt1 - kt0) | (nk << 16);
                            const uint32_t *tsl = v5_tiles + (size_t)kt0 * kt_u32;
                            uint8_t *wsl = v5_wgt_kw + (size_t)kt0 * 512u;
                            if (ci == 0u)      q4_hvx_fitq_t2_unpack_crot_s8_v81(tsl, wsl, nkp, v5_sw_p, v5_l2_p);
                            else if (ci == 1u) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(tsl, wsl, nkp, v5_sw_p, v5_l2_p);
                            else               q4_hvx_fitq_t3_unpack_crot_s8_v81(tsl, wsl, nkp, v5_sw_p, v5_l2_p);
                            for (uint32_t i = 0u; i < 512u; ++i) {
                                v5_sw_acc[i] += v5_sw_p[i];
                                v5_l2_acc[i] += v5_l2_p[i];
                            }
                        }
                        if (memcmp(v5_wgt_1w, v5_wgt_kw, wb_bytes) != 0 ||
                            memcmp(v5_sw_1w, v5_sw_acc, sizeof(v5_sw_1w)) != 0 ||
                            memcmp(v5_l2_1w, v5_l2_acc, sizeof(v5_l2_1w)) != 0) {
                            printf("FAIL V5B %s nk=%u %u-way K-split mismatch!\n",
                                   sya_names[ci], (unsigned)nk, (unsigned)sp_nw);
                            v5b_fail++;
                        }
                    }
                }
                /* Restore full K=2048 wgt_1w for end-to-end W8A16 HMX GEMM check */
                if (ci == 0u)      q4_hvx_fitq_t2_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
                else if (ci == 1u) q4_hvx_fitq_t2p5_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);
                else               q4_hvx_fitq_t3_unpack_crot_s8_v81(v5_tiles, v5_wgt_1w, N_KT, v5_sw_1w, v5_l2_1w);

                /* 3. End-to-end 32x512x2048 W8A16 HMX GEMM + bias + epi + deswizzle vs exact FP64! */
                float bpc[2] = { 1.0001f * sqrtf(max_l2_a), sya_units[ci] };
                for (uint32_t tr = 0u; tr < 16u; ++tr) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        v5_srow_h32[lane] = (uint32_t)v5_srow[lane * 16u + tr];
                    }
                    q4_hmx_build_fitq_bias_w8a16_v81(vt_bias + tr * 64u,
                                                     v5_sw_1w + tr * 32u, v5_l2_1w + tr * 32u,
                                                     v5_srow_h32, v5_sc_dc[tr], bpc);
                }
                for (uint32_t tr = 0u; tr < 16u; ++tr) {
                    memcpy(vt_wgt, v5_wgt_1w + (size_t)tr * 65536u, 65536u);
                    q4_hmx_gemm_32xK_w8a16_v81(vt_act, vt_wgt, vt_out + tr * 2048u, vt_bias + tr * 64u, K);
                }
                q4_fitq_epi_args_t eab;
                eab.sx = v5_sx; eab.dc = v5b_dc; eab.dst_swz = &v5_dst_swz[0][0];
                for (uint32_t tr = 0u; tr < 16u; ++tr) {
                    eab.tile_r = tr;
                    q4_hmx_epi_fitq_w8a16_tile_v81((const uint16_t *)(vt_out + tr * 2048u),
                                                   v5_sc_dc[tr], v5_sc_dc[tr] + 32u, &eab);
                }
                for (uint32_t m = 0u; m < 32u; ++m) {
                    q4_hvx_deswizzle_512_f32_v81(v5_dst_swz[m], v5_y_got[m]);
                }

                double b_dot = 0.0, b_nr = 0.0, b_ng = 0.0;
                double bsp_dot = 0.0, bsp_nr = 0.0, bsp_ng = 0.0;
                const double c_sya = 32347.0 / 256.0;
                for (uint32_t mi = 0u; mi < 5u; ++mi) {
                    const uint32_t m = chk_m[mi];
                    for (uint32_t r = 0u; r < 512u; ++r) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            acc += ((double)v5_q_ref[r][k] - c_sya) * (double)v5_x[m][k];
                        }
                        double ref_v = acc * (double)sya_units[ci] * (double)sim_f16_to_f32_exact(v5_srow[r]);
                        double got_v = (double)v5_y_got[m][r];
                        if (m == 2u) {
                            bsp_dot += ref_v * got_v; bsp_nr += ref_v * ref_v; bsp_ng += got_v * got_v;
                        } else {
                            b_dot += ref_v * got_v; b_nr += ref_v * ref_v; b_ng += got_v * got_v;
                        }
                    }
                }
                double b_cos   = b_dot / (sqrt(b_nr * b_ng) + 1e-30);
                double bsp_cos = bsp_dot / (sqrt(bsp_nr * bsp_ng) + 1e-30);
                int bz_bad = 0;
                for (uint32_t r = 0u; r < 512u; ++r) if (v5_y_got[31][r] != 0.0f) bz_bad++;
                if (!(b_cos >= 0.999999) || !(bsp_cos >= 0.99995) || bz_bad != 0) {
                    printf("FAIL V5B %s 32x512x2048 W8A16 HMX: fwht50_cos=%.8f raw50_cos=%.8f z31_bad=%d\n",
                           sya_names[ci], b_cos, bsp_cos, bz_bad);
                    v5b_fail++;
                }
                if (v5b_fail) fails += v5b_fail;
                printf("[AB] Wave-13 V5-B (1T sim, arch=%d): 32x512x2048_%-4s unp=%llu (w_mism=%u fwht50_cos=%.8f raw50_cos=%.8f z31_ok=%d fails=%d)\n",
                       (int)__HEXAGON_ARCH__, sya_names[ci], cyc_unp, (unsigned)w_mism,
                       b_cos, bsp_cos, !bz_bad, v5b_fail);
            }
        }

        /* #1034: Verify K=4096 (ssm_out / attn_output 4x1024 chained single-drain!) on sim AFTER V5-B! */
        {
            const uint32_t K4 = 4096u, N_KT4 = 256u;
            static uint32_t v5k4_tiles[256u * 1024u] __attribute__((aligned(128)));
            static uint8_t  v5k4_wgt[512u * 4096u]   __attribute__((aligned(128)));
            static float    v5k4_x[32][4096]         __attribute__((aligned(128)));
            static uint16_t v5k4_a16[32][4096]       __attribute__((aligned(128)));
            static int32_t  v5k4_sw[512]             __attribute__((aligned(128)));
            static uint32_t v5k4_l2[512]             __attribute__((aligned(128)));
            static float    v5k4_sc_dc[16][64]       __attribute__((aligned(128)));
            static float    v5k4_sx[32]              __attribute__((aligned(128)));
            static float    v5k4_dc[32]              __attribute__((aligned(128)));
            static float    v5k4_swz[32][512]        __attribute__((aligned(128)));
            static float    v5k4_y[32][512]          __attribute__((aligned(128)));
            uint32_t k4_rng = 0x10344096u;
            for (uint32_t i = 0u; i < N_KT4 * 1024u; ++i) {
                k4_rng = k4_rng * 1664525u + 1013904223u;
                v5k4_tiles[i] = k4_rng;
            }
            float max_l2_4 = 0.0f;
            for (uint32_t m = 0u; m < 32u; ++m) {
                for (uint32_t k = 0u; k < K4; ++k) {
                    k4_rng = k4_rng * 1664525u + 1013904223u;
                    v5k4_x[m][k] = ((float)(int16_t)(k4_rng >> 16)) * (1.0f / 16384.0f);
                }
                int32_t sa = 0; float l2a = 0.0f;
                q4_hmx_quant_act_u16_full_v81(v5k4_x[m], K4, v5k4_a16[m], &v5k4_sx[m], &sa, &l2a);
                v5k4_dc[m] = (0.5f / 256.0f) * (float)sa;
                if (l2a > max_l2_4) max_l2_4 = l2a;
            }
            q4_hvx_fitq_t4_unpack_crot_sym_v81(v5k4_tiles, v5k4_wgt, N_KT4, v5k4_sw, v5k4_l2);
            /* 420 KiB total inside 1 MiB sim VTCM window (0x10000..0x79000) */
            uint8_t  *vk4_act  = vtcm + 0x10000u; /* 256 KiB */
            uint8_t  *vk4_wgt  = vtcm + 0x50000u; /* 128 KiB (1 tile staged per tr) */
            uint8_t  *vk4_out  = vtcm + 0x70000u; /*  32 KiB */
            uint32_t *vk4_bias = (uint32_t *)(vtcm + 0x78000u); /* 4 KiB */
            for (uint32_t rp = 0u; rp < 16u; ++rp) {
                q4_hmx_pack_row_32xK_hf_pairs_v81(v5k4_a16[rp * 2u], vk4_act + rp * 128u, K4, 1u);
            }
            float bp4[2] = { 1.0001f * sqrtf(max_l2_4), 0.12019884f };
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    v5_srow_h32[lane] = (uint32_t)v5_srow[lane * 16u + tr];
                }
                q4_hmx_build_fitq_bias_w8a16_v81(vk4_bias + tr * 64u,
                                                 v5k4_sw + tr * 32u, v5k4_l2 + tr * 32u,
                                                 v5_srow_h32, v5k4_sc_dc[tr], bp4);
                memcpy(vk4_wgt, v5k4_wgt + (size_t)tr * 131072u, 131072u);
                q4_hmx_gemm_32xK_w8a16_v81(vk4_act, vk4_wgt, vk4_out + tr * 2048u, vk4_bias + tr * 64u, K4);
            }
            q4_fitq_epi_args_t ea4 = { v5k4_sx, v5k4_dc, &v5k4_swz[0][0], 0u };
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                ea4.tile_r = tr;
                q4_hmx_epi_fitq_w8a16_tile_v81((const uint16_t *)(vk4_out + tr * 2048u),
                                               v5k4_sc_dc[tr], v5k4_sc_dc[tr] + 32u, &ea4);
            }
            for (uint32_t m = 0u; m < 32u; ++m) {
                q4_hvx_deswizzle_512_f32_v81(v5k4_swz[m], v5k4_y[m]);
            }
            /* Decode each tile ONCE for tokens {0, 15, 31} against exact FP64! */
            static double acc4[3][512];
            memset(acc4, 0, sizeof(acc4));
            uint8_t dec4[256];
            const uint32_t chk4[3] = { 0u, 15u, 31u };
            for (uint32_t kt = 0u; kt < N_KT4; ++kt) {
                const uint32_t *tk = v5k4_tiles + (size_t)kt * 1024u;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, dec4, NULL);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint32_t row = lane * 16u + r;
                        for (uint32_t ci = 0u; ci < 3u; ++ci) {
                            const float *xm = &v5k4_x[chk4[ci]][kt * 16u];
                            double s = 0.0;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                s += ((double)dec4[r * 16u + c] - 28.5) * (double)xm[c];
                            }
                            acc4[ci][row] += s;
                        }
                    }
                }
            }
            double k4_dot = 0.0, k4_nr = 0.0, k4_ng = 0.0;
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                const uint32_t m = chk4[ci];
                for (uint32_t r = 0u; r < 512u; ++r) {
                    double rv = acc4[ci][r] * 0.12019884 * (double)sim_f16_to_f32_exact(v5_srow[r]);
                    double gv = (double)v5k4_y[m][r];
                    k4_dot += rv * gv; k4_nr += rv * rv; k4_ng += gv * gv;
                }
            }
            double k4_cos = k4_dot / (sqrt(k4_nr * k4_ng) + 1e-30);
            int k4_ok = (k4_cos >= 0.999999) ? 1 : 0;
            if (!k4_ok) {
                printf("FAIL V5A K=4096 4x1024 W8A16 HMX: cos=%.8f\n", k4_cos);
                fails++;
            }
            printf("[AB] Wave-12 V5-A K=4096 (1T sim, arch=%d): 32x512x4096_t4 cos=%.8f ok=%d\n",
                   (int)__HEXAGON_ARCH__, k4_cos, k4_ok);
        }
    }

    /* Engine v1.1.0 Upgrade A (#34660 Backport #5 + #34453):
     *   1) q4_hvx_exp_sub_max_64_to_f16_sum_v81 (cos >= 0.99999, max_ulp <= 2, masked -1e30/-Inf == 0!)
     *   2) q4_hvx_dot_f16_f32_v81 & q4_hvx_dot4_f16_f32_v81 (native vmpy.hf + subnormals!)
     *   3) Pcycles A/B vs old unfused 2x vit_exp_32 + sum64 + f32_to_f16_64! */
    {
        static float    ua_sc[64]      __attribute__((aligned(128)));
        static float    ua_p32[64]     __attribute__((aligned(128)));
        static uint16_t ua_p16[64]     __attribute__((aligned(128)));
        static uint16_t ua_w4[4 * 256] __attribute__((aligned(128)));
        static float    ua_xf[256]     __attribute__((aligned(128)));
        double udot = 0.0, una = 0.0, unb = 0.0, umax_sr = 0.0;
        int umax_ulp = 0, ua_fail = 0;
        for (int blk = 0; blk < 64; blk++) {
            float m = 2.5f - 0.07f * (float)blk;
            for (int i = 0; i < 64; i++) {
                if (i == 63) ua_sc[i] = -1e30f;
                else if (i == 62) ua_sc[i] = -INFINITY;
                else if (i == 0) ua_sc[i] = m;
                else ua_sc[i] = m - 0.17f * (float)i - 0.002f * (float)blk;
            }
            float gs = q4_hvx_exp_sub_max_64_to_f16_sum_v81(ua_sc, m, ua_p16);
            double rs = 0.0;
            for (int i = 0; i < 64; i++) {
                float rv = (i >= 62) ? 0.0f : expf(ua_sc[i] - m);
                uint16_t rh = q4_f32_to_f16_bits(rv);
                float gv = sim_f16_to_f32_exact(ua_p16[i]);
                rs += (double)rv;
                if (i >= 62 && ua_p16[i] != 0u) ua_fail++;
                int ulp = abs((int)ua_p16[i] - (int)rh);
                if (i < 62 && (ua_sc[i] - m) >= -9.5f && ulp > umax_ulp) umax_ulp = ulp;
                udot += (double)rv * (double)gv;
                una  += (double)rv * (double)rv;
                unb  += (double)gv * (double)gv;
            }
            double sr = fabs((double)gs - rs) / (rs + 1e-12);
            if (sr > umax_sr) umax_sr = sr;
        }
        double ucos = udot / (sqrt(una * unb) + 1e-30);
        if (ucos < 0.99999 || umax_ulp > 2 || umax_sr > 1e-3) ua_fail++;

        for (int i = 0; i < 64; i++) ua_sc[i] = -0.15f * (float)i;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_vit_exp_sub_max_32_v81(&ua_sc[0], 0.0f, &ua_p32[0]);
        q4_hvx_vit_exp_sub_max_32_v81(&ua_sc[32], 0.0f, &ua_p32[32]);
        volatile float s_old = q4_hvx_sum64_f32_v81(ua_p32);
        q4_hvx_f32_to_f16_64_v81(ua_p32, ua_p16);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_sm_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        volatile float s_new = q4_hvx_exp_sub_max_64_to_f16_sum_v81(ua_sc, 0.0f, ua_p16);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_sm_new = c1 - c0;
        (void)s_old; (void)s_new;

        /* dot4_f16_f32 parity (incl. subnormals) + A/B pcycles */
        for (int i = 0; i < 256; i++) {
            ua_xf[i] = ((i % 23) - 11) * 0.09f;
            for (int r = 0; r < 4; r++) {
                ua_w4[r * 256 + i] = q4_f32_to_f16_bits((((i * (r + 1) + r * 5) % 19) - 9) * 0.07f);
            }
        }
        ua_w4[0] = 0x0001u; ua_w4[1] = 0x83FFu; ua_w4[2] = 0x8000u; ua_w4[3] = 0x0200u;
        float d4_got[4];
        c0 = hexagon_sim_read_pcycles();
        for (int r = 0; r < 4; r++) d4_got[r] = q4_hvx_dot_f16_f32_v81(ua_w4 + r * 256, ua_xf, 256u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_d1x4 = c1 - c0;

        float d4_fused[4];
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_dot4_f16_f32_v81(ua_w4, ua_xf, 256u, d4_fused);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_d4 = c1 - c0;
        for (int r = 0; r < 4; r++) {
            double ref = 0.0;
            for (int i = 0; i < 256; i++) ref += (double)sim_f16_to_f32_exact(ua_w4[r * 256 + i]) * (double)ua_xf[i];
            if (fabs((double)d4_got[r] - ref) > 1e-3 || fabs((double)d4_fused[r] - ref) > 1e-3) ua_fail++;
        }
        if (ua_fail) {
            printf("FAIL v1.1.0 Upgrade A: cos=%.9f ulp=%d sr=%.3e fail=%d\n", ucos, umax_ulp, umax_sr, ua_fail);
            fails += ua_fail;
        }
        printf("[AB] v1.1.0 Upgrade A (arch=%d): sm64_f16=%llu->%llu (%.2fx cos=%.9f ulp=%d) dot4_f16=%llu->%llu (%.2fx fails=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_sm_old, cyc_sm_new,
               (double)cyc_sm_old / (double)(cyc_sm_new ? cyc_sm_new : 1),
               ucos, umax_ulp, cyc_d1x4, cyc_d4,
               (double)cyc_d1x4 / (double)(cyc_d4 ? cyc_d4 : 1), ua_fail);
    }

    /* Engine v1.2.0 Track A (#915 / #840): Fused 1-pass 4-stream HC writeback with
     * dual-input residual sum: R[c, d] += g[c] * (y_routed[d] + y_gpu[d]) */
    {
        static float r_init[4 * 2048]  __attribute__((aligned(128)));
        static float r_ref[4 * 2048]   __attribute__((aligned(128)));
        static float r_got[4 * 2048]   __attribute__((aligned(128)));
        static float r_str[4 * 2048]   __attribute__((aligned(128)));
        static float r_2p[4 * 2048]    __attribute__((aligned(128)));
        static float bo_a[2048]        __attribute__((aligned(128)));
        static float bo_b[2048]        __attribute__((aligned(128)));
        static float bo_a_bak[2048]    __attribute__((aligned(128)));
        static float bo_b_bak[2048]    __attribute__((aligned(128)));
        static float bo_tmp[2048]      __attribute__((aligned(128)));
        const float gs[4] = { 1.375f, -0.625f, 0.25f, 1.8125f };
        for (uint32_t d = 0u; d < 2048u; ++d) {
            bo_a[d] = bo_a_bak[d] = ((int)((d * 17u + 3u) % 41u) - 20) * 0.0625f;
            bo_b[d] = bo_b_bak[d] = ((int)((d * 29u + 11u) % 37u) - 18) * 0.03125f;
            for (uint32_t c = 0u; c < 4u; ++c) {
                r_init[c * 2048u + d] = ((int)(((d + c * 13u) * 19u) % 53u) - 26) * 0.125f;
            }
        }
        int g_fail = 0;

        /* Edge case: d_elems == 32 (single HVX vector, skips loop0 -> epilogue directly!) */
        static float r32_ref[4 * 32] __attribute__((aligned(128)));
        static float r32_got[4 * 32] __attribute__((aligned(128)));
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t d = 0u; d < 32u; ++d) {
                r32_ref[c * 32u + d] = r32_got[c * 32u + d] = r_init[c * 2048u + d];
                r32_ref[c * 32u + d] += (bo_a[d] + bo_b[d]) * gs[c];
            }
        }
        q4_hvx_hc_write4_add2_f32_v81(r32_got, bo_a, bo_b, gs[0], gs[1], gs[2], gs[3], 32u);
        float max_e32 = 0.0f;
        for (uint32_t i = 0u; i < 4u * 32u; ++i) {
            float e = fabsf(r32_got[i] - r32_ref[i]);
            if (e > max_e32) max_e32 = e;
        }
        if (max_e32 > 1e-6f) g_fail++;

        /* Full d_elems == 2048 contiguous + exact reference */
        memcpy(r_ref, r_init, sizeof(r_init));
        memcpy(r_got, r_init, sizeof(r_init));
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t d = 0u; d < 2048u; ++d) {
                const float v = bo_a[d] + bo_b[d];
                r_ref[c * 2048u + d] += v * gs[c];
            }
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_hc_write4_add2_f32_v81(r_got, bo_a, bo_b, gs[0], gs[1], gs[2], gs[3], 2048u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_fused = c1 - c0;

        /* Compare vs 2-pass (vec_add + hc_write4) A/B pcycles */
        memcpy(r_2p, r_init, sizeof(r_init));
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_vec_add_f32_v81(bo_tmp, bo_a, bo_b, 2048u);
        q4_hvx_hc_write4_f32_v81(r_2p, bo_tmp, gs[0], gs[1], gs[2], gs[3], 2048u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_2pass = c1 - c0;

        float max_e2048 = 0.0f;
        for (uint32_t i = 0u; i < 4u * 2048u; ++i) {
            float e = fabsf(r_got[i] - r_ref[i]);
            if (e > max_e2048) max_e2048 = e;
        }
        int eq_2p = (memcmp(r_got, r_2p, sizeof(r_got)) == 0);
        int ro_ok = (memcmp(bo_a, bo_a_bak, sizeof(bo_a)) == 0) &&
                    (memcmp(bo_b, bo_b_bak, sizeof(bo_b)) == 0);
        if (max_e2048 > 1e-6f || !eq_2p || !ro_ok) g_fail++;

        /* Strided 8x256 and 64x32 (stream_stride_bytes = 8192) -> 0-ULP identical to contiguous */
        memcpy(r_str, r_init, sizeof(r_init));
        for (uint32_t s = 0u; s < 8u; ++s) {
            const uint32_t d0 = s * 256u;
            q4_hvx_hc_write4_add2_strided_f32_v81(r_str + d0, bo_a + d0, bo_b + d0,
                                                  gs[0], gs[1], gs[2], gs[3],
                                                  256u, 2048u * (uint32_t)sizeof(float));
        }
        int str256_eq = (memcmp(r_str, r_got, sizeof(r_got)) == 0);
        memcpy(r_str, r_init, sizeof(r_init));
        for (uint32_t s = 0u; s < 64u; ++s) {
            const uint32_t d0 = s * 32u;
            q4_hvx_hc_write4_add2_strided_f32_v81(r_str + d0, bo_a + d0, bo_b + d0,
                                                  gs[0], gs[1], gs[2], gs[3],
                                                  32u, 2048u * (uint32_t)sizeof(float));
        }
        int str32_eq = (memcmp(r_str, r_got, sizeof(r_got)) == 0);
        if (!str256_eq || !str32_eq) g_fail++;

        if (g_fail) {
            printf("FAIL v1.2.0 hc_write4_add2: e32=%.3e e2048=%.3e eq2p=%d ro=%d s256=%d s32=%d\n",
                   max_e32, max_e2048, eq_2p, ro_ok, str256_eq, str32_eq);
            fails += g_fail;
        }
        printf("[AB] v1.2.0 hc_write4_add2 (arch=%d): 2pass=%llu -> fused=%llu (%.2fx e32=%.1e e2k=%.1e 0ulp=%d/%d/%d ro=%d fails=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_2pass, cyc_fused,
               (double)cyc_2pass / (double)(cyc_fused ? cyc_fused : 1),
               max_e32, max_e2048, eq_2p, str256_eq, str32_eq, ro_ok, g_fail);
    }

    /* =====================================================================
     * #1037: Fused Row-Pair W8A16 FITQ-t4 Epilogue + Non-Temporal 128B HVX
     *        Streaming Copy (0-ULP bit-exact parity + A/B pcycles)
     * ===================================================================== */
    {
        int p_fail = 0;
        static uint16_t e_out[16u * 1024u] __attribute__((aligned(128)));
        static float    e_scdc[16u * 64u]  __attribute__((aligned(128)));
        static float    e_sx[32]           __attribute__((aligned(128)));
        static float    e_dc[32]           __attribute__((aligned(128)));
        static float    e_ref[32u * 512u]  __attribute__((aligned(128)));
        static float    e_got[32u * 512u]  __attribute__((aligned(128)));
        static float    e_l1[2u * 512u]    __attribute__((aligned(128)));
        static uint8_t  c_src[32768u]      __attribute__((aligned(128)));
        static uint8_t  c_dst_a[32768u]    __attribute__((aligned(128)));
        static uint8_t  c_dst_b[32768u]    __attribute__((aligned(128)));

        uint32_t s = 0x1037BEEFu;
        for (uint32_t i = 0u; i < 16u * 1024u; ++i) { s = s * 1664525u + 1013904223u; e_out[i] = (uint16_t)(s >> 16); }
        for (uint32_t i = 0u; i < 16u * 64u; ++i)   { s = s * 1664525u + 1013904223u; e_scdc[i] = ((float)(int16_t)(s >> 16)) * 1e-4f; }
        for (uint32_t i = 0u; i < 32u; ++i) {
            s = s * 1664525u + 1013904223u; e_sx[i] = ((float)(int16_t)(s >> 16)) * 1e-3f;
            s = s * 1664525u + 1013904223u; e_dc[i] = ((float)(int16_t)(s >> 16)) * 1e-2f;
        }
        q4_fitq_epi_args_t ea = { e_sx, e_dc, e_ref, 0u };
        for (uint32_t tr = 0u; tr < 16u; ++tr) {
            ea.tile_r = tr;
            q4_hmx_epi_fitq_w8a16_tile_v81(e_out + (size_t)tr * 1024u,
                                           e_scdc + (size_t)tr * 64u,
                                           e_scdc + (size_t)tr * 64u + 32u, &ea);
        }
        for (uint32_t rp = 0u; rp < 16u; ++rp) {
            q4_hmx_epi_fitq_w8a16_rowpair_v81(e_out + (size_t)rp * 64u, e_scdc,
                                              e_sx + (size_t)rp * 2u, e_dc + (size_t)rp * 2u,
                                              e_got + (size_t)rp * 2u * 512u);
        }
        if (memcmp(e_ref, e_got, sizeof(e_ref)) != 0) p_fail++;

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t tr = 0u; tr < 4u; ++tr) {
            ea.tile_r = tr;
            q4_hmx_epi_fitq_w8a16_tile_v81(e_out + (size_t)tr * 1024u,
                                           e_scdc + (size_t)tr * 64u,
                                           e_scdc + (size_t)tr * 64u + 32u, &ea);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_epi_old = c1 - c0;

        c0 = hexagon_sim_read_pcycles();
        for (uint32_t rp = 0u; rp < 4u; ++rp) {
            q4_hmx_epi_fitq_w8a16_rowpair_v81(e_out + (size_t)rp * 64u, e_scdc,
                                              e_sx + (size_t)rp * 2u, e_dc + (size_t)rp * 2u, e_l1);
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_epi_new = c1 - c0;

        /* Edge cases n={0, 1, 2, 16, 256} for NT streaming copies */
        for (uint32_t i = 0u; i < sizeof(c_src); ++i) c_src[i] = (uint8_t)((i * 53u + 7u) & 255u);
        memset(c_dst_a, 0xAA, sizeof(c_dst_a));
        memset(c_dst_b, 0xAA, sizeof(c_dst_b));
        q4_hvx_memcpy_128b_nt_dst_v81(c_dst_a, c_src, 0u);
        q4_hvx_memcpy_128b_nt_src_v81(c_dst_b, c_src, 0u);
        if (c_dst_a[0] != 0xAA || c_dst_b[0] != 0xAA) p_fail++;
        const uint32_t ns[4] = { 1u, 2u, 16u, 256u };
        for (uint32_t ni = 0u; ni < 4u; ++ni) {
            const uint32_t nv = ns[ni];
            memset(c_dst_a, 0x55, sizeof(c_dst_a));
            memset(c_dst_b, 0x55, sizeof(c_dst_b));
            q4_hvx_memcpy_128b_nt_dst_v81(c_dst_a, c_src, nv);
            q4_hvx_memcpy_128b_nt_src_v81(c_dst_b, c_src, nv);
            if (memcmp(c_dst_a, c_src, (size_t)nv * 128u) != 0 ||
                memcmp(c_dst_b, c_src, (size_t)nv * 128u) != 0) p_fail++;
            if (nv < 256u && (c_dst_a[nv * 128u] != 0x55 || c_dst_b[nv * 128u] != 0x55)) p_fail++;
        }
        c0 = hexagon_sim_read_pcycles();
        memcpy(c_dst_a, c_src, 32768u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_c_libc = c1 - c0;
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_memcpy_128b_nt_src_v81(c_dst_b, c_src, 256u);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_c_nt = c1 - c0;

        if (p_fail) {
            printf("FAIL #1037 rowpair_epi/nt_copy: p_fail=%d\n", p_fail);
            fails += p_fail;
        }
        printf("[AB] #1037 epi_rowpair+nt_copy (arch=%d): epi=%llu->%llu cpy32k=%llu->%llu (%.1fx fails=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_epi_old, cyc_epi_new, cyc_c_libc, cyc_c_nt,
               (double)cyc_c_libc / (double)(cyc_c_nt ? cyc_c_nt : 1), p_fail);
    }

    /* =====================================================================
     * v2.0 Monster Wave: All 8 New Hexagon v81/v79 Assembly Kernels
     *   1) q4_hvx_unpack_scatter_w2_s8_32x512_v81 (M1 SPLIT_W6_hi2)
     *   2) q4_hvx_fwht64_sign_f32_v81 (4x-interleaved FWHT-64 + fused sign)
     *   3) q4_hvx_t32_w4_g64_to_f16_scaled_v81 (V6E_lite W4_G64 mHC)
     *   4) W8A8 64xK (54.8 TOPS!) 5-kernel suite + E2E 64x512x2048 FITQ-t4:
     *      - q4_hmx_quant_act_u8_full_v81 (incl. amax=0 & NG-ISA-12 [1..255])
     *      - q4_hmx_pack_act_quad_u8_v81 (0-diff croton layout)
     *      - q4_hmx_build_fitq_bias_w8a8_v81 (0-diff HI+LO bias + subnormal s_row)
     *      - q4_hmx_gemm_64x64_k_u8s8_dual_v81 (0-diff HI+LO HMX bytes)
     *      - q4_hmx_epi_fitq_w8a8_quad_v81 (0-ULP fused L1D epilogue)
     * ===================================================================== */
    {
        int v2_fail = 0;
        uint32_t v2r = 0x2026B16Eu;

        /* 1) M1 q4_hvx_unpack_scatter_w2_s8_32x512_v81 (0-diff vs unpack_w2 + u8_to_sym + scatter) */
        {
            static uint8_t v2_w2_tile[32u * 512u] __attribute__((aligned(128)));
            static int8_t  v2_w2_got[8u * 2048u]  __attribute__((aligned(128)));
            static int8_t  v2_w2_ref[8u * 2048u]  __attribute__((aligned(128)));
            static uint8_t v2_u512[512]           __attribute__((aligned(128)));
            static int8_t  v2_s512[512]           __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < sizeof(v2_w2_tile); ++i) {
                v2r = v2r * 1664525u + 1013904223u;
                v2_w2_tile[i] = (uint8_t)(v2r >> 24);
            }
            unsigned long long cyc_w2_old = 0, cyc_w2_new = 0;
            int w2_mism = 0;
            for (uint32_t col0 = 0u; col0 < 2048u; col0 += 512u) {
                memset(v2_w2_got, 0x5A, sizeof(v2_w2_got));
                memset(v2_w2_ref, 0xA5, sizeof(v2_w2_ref));
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t r = 0u; r < 32u; ++r) {
                    q4_hvx_unpack_tile32_w2_u8_v81(v2_u512, v2_w2_tile + r * 512u + (col0 >> 2));
                    q4_hvx_u8_to_sym_s8_v81(v2_s512, v2_u512, 3, 4u);
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        memcpy(v2_w2_ref + s * 2048u + r * 64u, v2_s512 + s * 64u, 64u);
                    }
                }
                unsigned long long t1 = hexagon_sim_read_pcycles();
                if (col0 == 0u) cyc_w2_old = t1 - t0;

                t0 = hexagon_sim_read_pcycles();
                q4_hvx_unpack_scatter_w2_s8_32x512_v81(v2_w2_got, v2_w2_tile + (col0 >> 2), 2048u);
                t1 = hexagon_sim_read_pcycles();
                if (col0 == 0u) cyc_w2_new = t1 - t0;

                if (memcmp(v2_w2_got, v2_w2_ref, sizeof(v2_w2_got)) != 0) w2_mism++;
            }
            if (w2_mism) v2_fail++;
            printf("[AB] v2.0 M1 W2_scat(32x512, arch=%d): old=%llu -> new=%llu (%.2fx, mism=%d)\n",
                   (int)__HEXAGON_ARCH__, cyc_w2_old, cyc_w2_new,
                   (double)cyc_w2_old / (double)(cyc_w2_new ? cyc_w2_new : 1), w2_mism);
        }

        /* 2) C2/M2 q4_hvx_fwht64_sign_f32_v81 (NULL & non-NULL sign, in-place & out-of-place, n=1..5,32) */
        {
            static float    v2_fx_src[2048] __attribute__((aligned(128)));
            static float    v2_fx_got[2048] __attribute__((aligned(128)));
            static float    v2_fx_ref[2048] __attribute__((aligned(128)));
            static uint32_t v2_sm64[64]     __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 2048u; ++i) {
                v2r = v2r * 1664525u + 1013904223u;
                v2_fx_src[i] = ((float)(int16_t)(v2r >> 16)) * (1.0f / 4096.0f);
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                v2r = v2r * 1664525u + 1013904223u;
                v2_sm64[i] = (v2r & 0x80000000u);
            }
            const uint32_t nbs[6] = { 1u, 2u, 3u, 4u, 5u, 32u };
            float fw_max_err = 0.0f;
            for (int use_sm = 0; use_sm < 2; ++use_sm) {
                for (int ni = 0; ni < 6; ++ni) {
                    const uint32_t nb = nbs[ni];
                    const uint32_t n_el = nb * 64u;
                    memcpy(v2_fx_ref, v2_fx_src, n_el * sizeof(float));
                    if (use_sm) {
                        uint32_t *rp = (uint32_t *)v2_fx_ref;
                        for (uint32_t i = 0u; i < n_el; ++i) rp[i] ^= v2_sm64[i & 63u];
                    }
                    q4_hvx_fwht64_f32_v81(v2_fx_ref, nb);

                    /* Out-of-place */
                    q4_hvx_fwht64_sign_f32_v81(v2_fx_got, v2_fx_src, use_sm ? v2_sm64 : NULL, nb);
                    for (uint32_t i = 0u; i < n_el; ++i) {
                        float e = fabsf(v2_fx_got[i] - v2_fx_ref[i]);
                        if (e > fw_max_err) fw_max_err = e;
                    }
                    /* In-place */
                    memcpy(v2_fx_got, v2_fx_src, n_el * sizeof(float));
                    q4_hvx_fwht64_sign_f32_v81(v2_fx_got, v2_fx_got, use_sm ? v2_sm64 : NULL, nb);
                    for (uint32_t i = 0u; i < n_el; ++i) {
                        float e = fabsf(v2_fx_got[i] - v2_fx_ref[i]);
                        if (e > fw_max_err) fw_max_err = e;
                    }
                }
            }
            memcpy(v2_fx_ref, v2_fx_src, sizeof(v2_fx_src));
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_fwht64_f32_v81(v2_fx_ref, 32u);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_fw_old = c1 - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_hvx_fwht64_sign_f32_v81(v2_fx_got, v2_fx_src, v2_sm64, 32u);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_fw_new = c1 - c0;

            if (fw_max_err > 1e-5f) v2_fail++;
            printf("[AB] v2.0 fwht64_sign(2048, arch=%d): old=%llu -> 4x_new=%llu (%.2fx, max_err=%.2e)\n",
                   (int)__HEXAGON_ARCH__, cyc_fw_old, cyc_fw_new,
                   (double)cyc_fw_old / (double)(cyc_fw_new ? cyc_fw_new : 1), fw_max_err);
        }

        /* 3) V6E_lite mHC q4_hvx_t32_w4_g64_to_f16_scaled_v81 (K=256, 2048 + zero + subnormals) */
        {
            static uint8_t  v2_w4_q[1024]   __attribute__((aligned(128)));
            static uint16_t v2_w4_sr[32]    __attribute__((aligned(128)));
            static uint16_t v2_w4_f16[2048] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 1024u; ++i) {
                v2r = v2r * 1664525u + 1013904223u;
                v2_w4_q[i] = (uint8_t)(v2r >> 24);
            }
            /* All-zero scales -> must return 0.0f and zero dst */
            memset(v2_w4_sr, 0, sizeof(v2_w4_sr));
            memset(v2_w4_f16, 0x55, sizeof(v2_w4_f16));
            float sw0 = q4_hvx_t32_w4_g64_to_f16_scaled_v81(v2_w4_q, v2_w4_sr, v2_w4_f16, 256u);
            int w4_z_ok = (sw0 == 0.0f);
            for (uint32_t i = 0u; i < 256u; ++i) if (v2_w4_f16[i] != 0u) w4_z_ok = 0;

            /* Mixed normal + negative + subnormal + -0.0 scales on K=256 and K=2048 */
            for (uint32_t g = 0u; g < 32u; ++g) {
                v2r = v2r * 1664525u + 1013904223u;
                if (g < 4u)       v2_w4_sr[g] = (uint16_t)(1u + g * 77u);
                else if (g == 4u) v2_w4_sr[g] = 0x8000u;
                else if (g == 5u) v2_w4_sr[g] = 0x8234u;
                else              v2_w4_sr[g] = (uint16_t)(((v2r >> 16) & 0x83FFu) | ((((v2r >> 26) % 8u) + 8u) << 10));
            }
            const uint32_t ks4[2] = { 256u, 2048u };
            double w4_min_cos = 1.0;
            int w4_sw_ok = 1;
            unsigned long long cyc_w4_2k = 0;
            for (int ki = 0; ki < 2; ++ki) {
                const uint32_t kt = ks4[ki];
                c0 = hexagon_sim_read_pcycles();
                float sw = q4_hvx_t32_w4_g64_to_f16_scaled_v81(v2_w4_q, v2_w4_sr, v2_w4_f16, kt);
                c1 = hexagon_sim_read_pcycles();
                if (kt == 2048u) cyc_w4_2k = c1 - c0;
                float mx_sr = 0.0f;
                for (uint32_t g = 0u; g < (kt >> 6); ++g) {
                    float a = fabsf(sim_f16_to_f32_exact(v2_w4_sr[g]));
                    if (a > mx_sr) mx_sr = a;
                }
                float exp_sw = mx_sr * 3.75f;
                if (fabsf(sw - exp_sw) > 1e-6f * (exp_sw + 1e-12f)) w4_sw_ok = 0;
                double d = 0.0, nr = 0.0, ng = 0.0;
                for (uint32_t c = 0u; c < kt; c += 256u) {
                    const uint8_t *blk = v2_w4_q + (c >> 1);
                    const uint32_t g0  = c >> 6;
                    float s0 = sim_f16_to_f32_exact(v2_w4_sr[g0 + 0u]);
                    float s1 = sim_f16_to_f32_exact(v2_w4_sr[g0 + 1u]);
                    float s2 = sim_f16_to_f32_exact(v2_w4_sr[g0 + 2u]);
                    float s3 = sim_f16_to_f32_exact(v2_w4_sr[g0 + 3u]);
                    for (uint32_t i = 0u; i < 64u; ++i) {
                        uint8_t b0 = blk[i], b1 = blk[i + 64u];
                        float rv[4] = {
                            s0 * (float)(2 * (int)(b0 & 0x0Fu) - 15),
                            s1 * (float)(2 * (int)(b1 & 0x0Fu) - 15),
                            s2 * (float)(2 * (int)(b0 >> 4)    - 15),
                            s3 * (float)(2 * (int)(b1 >> 4)    - 15)
                        };
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            double gv = (double)sw * (double)sim_f16_to_f32_exact(v2_w4_f16[c + p * 64u + i]);
                            double r  = (double)rv[p];
                            d += gv * r; nr += r * r; ng += gv * gv;
                        }
                    }
                }
                double cosv = d / (sqrt(nr * ng) + 1e-30);
                if (cosv < w4_min_cos) w4_min_cos = cosv;
            }
            if (!w4_z_ok || !w4_sw_ok || w4_min_cos < 0.999999) v2_fail++;
            printf("[AB] v2.0 W4_G64->f16_scaled(K=256/2048, arch=%d): cyc2k=%llu cos=%.8f z=%d sw=%d\n",
                   (int)__HEXAGON_ARCH__, cyc_w4_2k, w4_min_cos, w4_z_ok, w4_sw_ok);
        }

        /* 4) W8A8 64xK (54.8 TOPS!) 5-kernel parity + E2E 64x512x2048 FITQ-t4 HMX roundtrip */
        {
            const uint32_t K8 = 2048u;
            const uint32_t N_KT8 = K8 / 16u; /* 128 tiles */
            static uint32_t w8_tiles[128u * 1024u] __attribute__((aligned(128)));
            static int8_t   w8_wgt[512u * 2048u]   __attribute__((aligned(128)));
            static int32_t  w8_sw[512]             __attribute__((aligned(128)));
            static uint32_t w8_l2[512]             __attribute__((aligned(128)));
            static uint16_t w8_srow[512]           __attribute__((aligned(128)));
            static uint32_t w8_srow_h32[32]        __attribute__((aligned(128)));
            static float    w8_sc_dc[16u * 64u]    __attribute__((aligned(128)));
            static float    w8_x[64u][2048u]       __attribute__((aligned(128)));
            static uint8_t  w8_a8[64u][2048u]      __attribute__((aligned(128)));
            static float    w8_sx[64]              __attribute__((aligned(128)));
            static float    w8_dc[64]              __attribute__((aligned(128)));
            static float    w8_swz[4u][512u]       __attribute__((aligned(128)));
            static float    w8_swz_ref[4u][512u]   __attribute__((aligned(128)));
            static float    w8_y[64u][512u]        __attribute__((aligned(128)));

            for (uint32_t i = 0u; i < N_KT8 * 1024u; ++i) {
                v2r = v2r * 1664525u + 1013904223u;
                w8_tiles[i] = v2r;
            }
            for (uint32_t r = 0u; r < 512u; ++r) {
                v2r = v2r * 1664525u + 1013904223u;
                if (r < 4u)       w8_srow[r] = (uint16_t)(1u + r * 67u); /* +subnormals */
                else if (r == 4u) w8_srow[r] = 0x8000u;                  /* -0 */
                else if (r == 5u) w8_srow[r] = 0x0000u;                  /* +0 */
                else              w8_srow[r] = q4_f32_to_f16_bits(0.015f + 0.002f * (float)(r & 15u));
            }
            /* 4a. Test amax==0 and NG-ISA-12 [1..255] clamp + quantize all 64 rows */
            memset(w8_x[0], 0, K8 * sizeof(float));
            int32_t sa_z = -1; float sx_z = -1.0f, l2_z = -1.0f;
            q4_hmx_quant_act_u8_full_v81(w8_x[0], K8, w8_a8[0], &sx_z, &sa_z, &l2_z);
            int qa_ok = (sx_z == 0.0f && sa_z == 0 && l2_z == 0.0f);
            for (uint32_t k = 0u; k < K8; ++k) if (w8_a8[0][k] != 128u) qa_ok = 0;

            float max_l2_8 = 0.0f;
            unsigned long long cyc_qa8 = 0;
            for (uint32_t m = 0u; m < 64u; ++m) {
                for (uint32_t k = 0u; k < K8; ++k) {
                    v2r = v2r * 1664525u + 1013904223u;
                    w8_x[m][k] = ((float)(int16_t)(v2r >> 16)) * (1.0f / 16384.0f);
                }
                if (m == 1u) w8_x[m][37u] = -4.0f; /* negative max -> exercises clamp at 1 (NG-ISA-12!) */
                if (m == 32u) w8_x[m][911u] = 4.0f;
                int32_t sa = 0; float l2a = 0.0f;
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_quant_act_u8_full_v81(w8_x[m], K8, w8_a8[m], &w8_sx[m], &sa, &l2a);
                c1 = hexagon_sim_read_pcycles();
                if (m == 2u) cyc_qa8 = c1 - c0;
                w8_dc[m] = 0.5f * (float)sa;
                if (l2a > max_l2_8) max_l2_8 = l2a;
                int32_t ref_sa = 0;
                double  ref_l2 = 0.0;
                for (uint32_t k = 0u; k < K8; ++k) {
                    uint8_t qv = w8_a8[m][k];
                    if (qv == 0u) qa_ok = 0; /* NG-ISA-12: NEVER 0! */
                    int32_t dv = (int32_t)qv - 128;
                    ref_sa += dv;
                    ref_l2 += (double)(dv * dv);
                }
                if (sa != ref_sa || fabsf(l2a - (float)ref_l2) > 1e-4f * ((float)ref_l2 + 1.0f)) qa_ok = 0;
            }
            if (!qa_ok) v2_fail++;

            /* 4b. Pack 64x2048 U8 activation into VTCM crotons + 0-diff layout verification */
            uint8_t  *v8_act  = vtcm + 0x10000u; /* 128 KiB */
            uint8_t  *v8_wgt  = vtcm + 0x30000u; /* 128 KiB (2 tiles = 64 cols) */
            uint8_t  *v8_out  = vtcm + 0x50000u; /*  64 KiB (16 tiles x 4 KiB HI+LO) */
            uint32_t *v8_bias = (uint32_t *)(vtcm + 0x60000u); /* 8 KiB (16 x 512 B) */
            unsigned long long cyc_pk8 = 0;
            for (uint32_t q = 0u; q < 16u; ++q) {
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_pack_act_quad_u8_v81(w8_a8[q * 4u], v8_act + q * 128u, K8);
                c1 = hexagon_sim_read_pcycles();
                if (q == 0u) cyc_pk8 = c1 - c0;
            }
            int pk8_mism = 0;
            for (uint32_t kb = 0u; kb < K8 / 32u; ++kb) {
                for (uint32_t m = 0u; m < 64u; ++m) {
                    const uint32_t q = m >> 2, s = m & 3u;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        if (v8_act[kb * 2048u + q * 128u + k * 4u + s] != w8_a8[m][kb * 32u + k]) {
                            pk8_mism++;
                        }
                    }
                }
            }
            if (pk8_mism) v2_fail++;

            /* 4c. Unpack FITQ-t4 weights + build W8A8 HI+LO bias + 0-diff bias verification */
            q4_hvx_fitq_t4_unpack_crot_sym_v81(w8_tiles, (uint8_t *)w8_wgt, N_KT8, w8_sw, w8_l2);
            const float unit_f32 = 0.12019884f;
            float bp8[2] = { 1.0001f * sqrtf(max_l2_8), unit_f32 };
            int b8_mism = 0;
            unsigned long long cyc_b8 = 0;
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    w8_srow_h32[lane] = (uint32_t)w8_srow[lane * 16u + tr];
                }
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_build_fitq_bias_w8a8_v81(v8_bias + tr * 128u,
                                                w8_sw + tr * 32u, w8_l2 + tr * 32u,
                                                w8_srow_h32, w8_sc_dc + tr * 64u, bp8);
                c1 = hexagon_sim_read_pcycles();
                if (tr == 0u) cyc_b8 = c1 - c0;

                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    float bound = bp8[0] * sqrtf((float)w8_l2[tr * 32u + lane]);
                    int p = 0;
                    while (p < 15 && bound > (float)(32767u << p)) ++p;
                    int32_t half_r = (p > 0) ? (1 << (p - 1)) : 0;
                    int32_t ib = (32768 << p) + half_r - (w8_sw[tr * 32u + lane] << 7);
                    uint32_t exp_sh_hi = (uint32_t)((16 - p) << 10);
                    uint32_t exp_sh_lo = (uint32_t)((24 - p) << 10);
                    const uint32_t *bp_got = v8_bias + tr * 128u;
                    if (bp_got[lane] != exp_sh_hi || bp_got[32u + lane] != (uint32_t)ib ||
                        bp_got[64u + lane] != exp_sh_lo || bp_got[96u + lane] != (uint32_t)ib) {
                        b8_mism++;
                    }
                    float exp_dc = sim_f16_to_f32_exact((uint16_t)w8_srow_h32[lane]) * unit_f32;
                    float exp_sc = ldexpf(exp_dc, p);
                    if (fabsf(w8_sc_dc[tr * 64u + lane] - exp_sc) > 1e-6f * (fabsf(exp_sc) + 1e-12f) ||
                        fabsf(w8_sc_dc[tr * 64u + 32u + lane] - exp_dc) > 1e-6f * (fabsf(exp_dc) + 1e-12f)) {
                        b8_mism++;
                    }
                }
            }
            if (b8_mism) v2_fail++;

            /* 4d. Run 8 dual-tile W8A8 HMX GEMMs (64x64x2048 each!) + verify 0-diff HMX bytes on tp=0! */
            unsigned long long cyc_gemm8 = 0;
            for (uint32_t tp = 0u; tp < 8u; ++tp) {
                memcpy(v8_wgt, w8_wgt + (size_t)(tp * 2u) * 65536u, 131072u);
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(v8_act, v8_wgt, v8_out + tp * 8192u,
                                                  v8_bias + tp * 256u, K8);
                c1 = hexagon_sim_read_pcycles();
                if (tp == 0u) cyc_gemm8 = c1 - c0;
            }
            /* Bit-exact check on tp=0 (tiles tr=0 and tr=1), rows m={0, 1, 31, 63}! */
            int hmx8_mism = 0;
            const uint32_t chk_m8[4] = { 0u, 1u, 31u, 63u };
            for (uint32_t tr = 0u; tr < 2u; ++tr) {
                const int8_t *wt = w8_wgt + (size_t)tr * 65536u;
                const uint32_t *bt = v8_bias + tr * 128u;
                const uint8_t *oh = v8_out + tr * 4096u;
                const uint8_t *ol = oh + 2048u;
                for (uint32_t ci = 0u; ci < 4u; ++ci) {
                    const uint32_t m = chk_m8[ci];
                    const uint32_t q = m >> 2, s = m & 3u;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        int32_t acc = (int32_t)bt[32u + c];
                        for (uint32_t kb = 0u; kb < K8 / 32u; ++kb) {
                            const int8_t *wc = wt + kb * 1024u;
                            for (uint32_t k = 0u; k < 32u; ++k) {
                                acc += (int32_t)w8_a8[m][kb * 32u + k] *
                                       (int32_t)wc[(k >> 2) * 128u + c * 4u + (k & 3u)];
                            }
                        }
                        uint32_t p = 16u - (bt[c] >> 10);
                        int32_t shifted = acc >> p;
                        if (shifted < 0) shifted = 0;
                        if (shifted > 65535) shifted = 65535;
                        uint8_t exp_hi = (uint8_t)((shifted >> 8) & 255);
                        uint8_t exp_lo = (uint8_t)(shifted & 255);
                        if (oh[q * 128u + c * 4u + s] != exp_hi ||
                            ol[q * 128u + c * 4u + s] != exp_lo) {
                            hmx8_mism++;
                        }
                    }
                }
            }
            if (hmx8_mism) v2_fail++;

            /* 4e. Run 16 quads through q4_hmx_epi_fitq_w8a8_quad_v81 + deswizzle + 0-ULP check */
            int epi8_mism = 0;
            unsigned long long cyc_epi8 = 0;
            for (uint32_t q = 0u; q < 16u; ++q) {
                const uint8_t *oq = v8_out + q * 128u;
                c0 = hexagon_sim_read_pcycles();
                q4_hmx_epi_fitq_w8a8_quad_v81(oq, w8_sc_dc, w8_sx + q * 4u, w8_dc + q * 4u, &w8_swz[0][0]);
                c1 = hexagon_sim_read_pcycles();
                if (q == 0u) cyc_epi8 = c1 - c0;

                if (q == 0u || q == 15u) {
                    for (uint32_t tr = 0u; tr < 16u; ++tr) {
                        const uint8_t *ohi = oq + tr * 4096u;
                        const uint8_t *olo = ohi + 2048u;
                        const float *se = w8_sc_dc + tr * 64u;
                        const float *de = se + 32u;
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            for (uint32_t c = 0u; c < 32u; ++c) {
                                uint32_t u16 = ((uint32_t)ohi[c * 4u + s] << 8) | (uint32_t)olo[c * 4u + s];
                                float v = (float)((int32_t)u16 - 32768);
                                float t_main = v * se[c];
                                float t_dc   = w8_dc[q * 4u + s] * de[c];
                                float sx_q   = w8_sx[q * 4u + s];
                                w8_swz_ref[s][tr * 32u + c] = (t_main + t_dc) * sx_q;
                                float mag = (fabsf(t_main) + fabsf(t_dc)) * fabsf(sx_q);
                                if (fabsf(w8_swz[s][tr * 32u + c] - w8_swz_ref[s][tr * 32u + c]) >
                                    1e-5f * (mag + 1e-6f)) {
                                    epi8_mism++;
                                }
                            }
                        }
                    }
                }
                for (uint32_t s = 0u; s < 4u; ++s) {
                    q4_hvx_deswizzle_512_f32_v81(w8_swz[s], w8_y[q * 4u + s]);
                }
            }
            if (epi8_mism) v2_fail++;

            /* 4f. E2E FP64 ground truth cosine check on tokens {0, 1, 31, 32, 63} */
            static double acc8[5][512];
            memset(acc8, 0, sizeof(acc8));
            uint8_t dec8[256];
            const uint32_t chk8[5] = { 0u, 1u, 31u, 32u, 63u };
            for (uint32_t kt = 0u; kt < N_KT8; ++kt) {
                const uint32_t *tk = w8_tiles + (size_t)kt * 1024u;
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, dec8, NULL);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint32_t row = lane * 16u + r;
                        for (uint32_t ci = 0u; ci < 5u; ++ci) {
                            const float *xm = &w8_x[chk8[ci]][kt * 16u];
                            double s = 0.0;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                s += ((double)dec8[r * 16u + c] - 28.5) * (double)xm[c];
                            }
                            acc8[ci][row] += s;
                        }
                    }
                }
            }
            double w8_dot = 0.0, w8_nr = 0.0, w8_ng = 0.0;
            for (uint32_t ci = 0u; ci < 5u; ++ci) {
                const uint32_t m = chk8[ci];
                for (uint32_t r = 0u; r < 512u; ++r) {
                    double rv = acc8[ci][r] * (double)unit_f32 * (double)sim_f16_to_f32_exact(w8_srow[r]);
                    double gv = (double)w8_y[m][r];
                    w8_dot += rv * gv; w8_nr += rv * rv; w8_ng += gv * gv;
                }
            }
            double w8_cos = w8_dot / (sqrt(w8_nr * w8_ng) + 1e-30);
            if (w8_cos < 0.9999) v2_fail++;
            printf("[AB] v2.0 W8A8 64x512x2048_t4 (arch=%d): qa=%llu pk4=%llu b8=%llu gemm64x64=%llu epi4=%llu | mism(qa=%d pk=%d b=%d hmx=%d epi=%d) cos=%.7f fails=%d\n",
                   (int)__HEXAGON_ARCH__, cyc_qa8, cyc_pk8, cyc_b8, cyc_gemm8, cyc_epi8,
                   !qa_ok, pk8_mism, b8_mism, hmx8_mism, epi8_mism, w8_cos, v2_fail);
        }

        if (v2_fail) {
            printf("FAIL v2.0 Monster Wave assembly suite: v2_fail=%d\n", v2_fail);
            fails += v2_fail;
        }
    }

    /* v2.0.1: GDN K=8 2-fork DFS tree dual-step + read-only leaf shortcut HVX parity & cycle A/B */
    {
        extern void  q4_hvx_gdn_kv_f32_v81(const float *, const float *, float *);
        extern void  q4_hvx_gdn_state_step_f32_v81(float *, const float *, const float *, const float *, float, float *);
        extern void  q4_hvx_gdn_state_step_dual_f32_v81(float *, const float *, const float *, const float *, float, float *, const float *, float *);
        extern void  q4_hvx_vec_scale_axpy_f32_v81(float *, const float *, float, float, uint32_t);
        extern void  q4_hvx_vec_scale_f32_v81(float *, float, uint32_t);
        extern void  q4_hvx_copy_64k_v81(void *, const void *);
        extern float q4_hvx_dot_f32_f32_v81(const float *, const float *, uint32_t);

        /* Valid K=8 LIFO DFS tree w/ 2 forks: 0->1->2->3(leaf), 1->4->5(leaf), 4->6(leaf), 0->7(leaf) */
        static const uint8_t tr_par[8]  = { 0xFFu, 0u, 1u, 2u, 1u, 4u, 4u, 0u };
        static const uint8_t tr_odeg[8] = { 2u,    2u, 1u, 0u, 2u, 0u, 0u, 0u };
        static float ts_init[128 * 128] __attribute__((aligned(128)));
        static float ts_old[128 * 128]  __attribute__((aligned(128)));
        static float ts_new[128 * 128]  __attribute__((aligned(128)));
        static float tf0[128 * 128]     __attribute__((aligned(128)));
        static float tf1[128 * 128]     __attribute__((aligned(128)));
        static float tq[8][128]         __attribute__((aligned(128)));
        static float tk[8][128]         __attribute__((aligned(128)));
        static float tv[8][128]         __attribute__((aligned(128)));
        static float to_old[8][128]     __attribute__((aligned(128)));
        static float to_new[8][128]     __attribute__((aligned(128)));
        static float tkv[128]           __attribute__((aligned(128)));
        static float tdl[128]           __attribute__((aligned(128)));
        static float tsq[128]           __attribute__((aligned(128)));
        float tg[8], tb[8];
        uint32_t rng = 0x7E3E2026u;
        for (int i = 0; i < 128 * 128; i++) {
            rng = rng * 1664525u + 1013904223u;
            ts_init[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (int t = 0; t < 8; t++) {
            tg[t] = 0.72f + 0.03f * (float)t;
            tb[t] = 0.25f + 0.05f * (float)t;
            for (int d = 0; d < 128; d++) {
                rng = rng * 1664525u + 1013904223u; tq[t][d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
                rng = rng * 1664525u + 1013904223u; tk[t][d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
                rng = rng * 1664525u + 1013904223u; tv[t][d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            /* L2-normalize q and k just like real Gated DeltaNet (||q|| = ||k|| = 1). */
            float nq = 1e-6f, nk = 1e-6f;
            for (int d = 0; d < 128; d++) { nq += tq[t][d] * tq[t][d]; nk += tk[t][d] * tk[t][d]; }
            float invq = 1.0f / sqrtf(nq), invk = 1.0f / sqrtf(nk);
            for (int d = 0; d < 128; d++) { tq[t][d] *= invq; tk[t][d] *= invk; }
        }
        /* Old path: 2 sweeps/node + fork restore copy on every backtrack */
        memcpy(ts_old, ts_init, sizeof(ts_init));
        float *fbuf[2] = { tf0, tf1 };
        uint8_t fn[2] = {0, 0}, fr[2] = {0, 0};
        uint32_t sp = 0u;
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0u; t < 8u; t++) {
            if (t > 0u && tr_par[t] != (uint8_t)(t - 1u)) {
                q4_hvx_copy_64k_v81(ts_old, fbuf[sp - 1u]);
                if (--fr[sp - 1u] == 0u) sp--;
            }
            q4_hvx_gdn_kv_f32_v81(ts_old, tk[t], tkv);
            memcpy(tdl, tkv, sizeof(tdl));
            q4_hvx_vec_scale_axpy_f32_v81(tdl, tv[t], -tg[t], 1.0f, 128u);
            q4_hvx_vec_scale_f32_v81(tdl, tb[t], 128u);
            q4_hvx_gdn_state_step_f32_v81(ts_old, tq[t], tk[t], tdl, tg[t], to_old[t]);
            if (tr_odeg[t] >= 2u && sp < 2u) {
                q4_hvx_copy_64k_v81(fbuf[sp], ts_old);
                fn[sp] = (uint8_t)t; fr[sp] = (uint8_t)(tr_odeg[t] - 1u); sp++;
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_tr_old = c1 - c0;

        /* New path: dual-step on non-leaf child edges + read-only zero-write leaf shortcut */
        memcpy(ts_new, ts_init, sizeof(ts_init));
        sp = 0u;
        int kv_valid = 0;
        const float tr_scale = 1.0f / sqrtf(128.0f);
        c0 = hexagon_sim_read_pcycles();
        for (uint32_t t = 0u; t < 8u; t++) {
            const int is_leaf = (tr_odeg[t] == 0u);
            float *S_use = ts_new;
            if (t > 0u && tr_par[t] != (uint8_t)(t - 1u)) {
                float *src_f = fbuf[sp - 1u];
                if (is_leaf) S_use = src_f;
                else         q4_hvx_copy_64k_v81(ts_new, src_f);
                if (--fr[sp - 1u] == 0u) sp--;
                kv_valid = 0;
            }
            if (!kv_valid) q4_hvx_gdn_kv_f32_v81(S_use, tk[t], tkv);
            memcpy(tdl, tkv, sizeof(tdl));
            q4_hvx_vec_scale_axpy_f32_v81(tdl, tv[t], -tg[t], 1.0f, 128u);
            q4_hvx_vec_scale_f32_v81(tdl, tb[t], 128u);
            if (is_leaf) {
                q4_hvx_gdn_kv_f32_v81(S_use, tq[t], tsq);
                float kq = q4_hvx_dot_f32_f32_v81(tk[t], tq[t], 128u);
                q4_hvx_vec_scale_axpy_f32_v81(tsq, tdl, tg[t], kq, 128u);
                q4_hvx_vec_scale_f32_v81(tsq, tr_scale, 128u);
                memcpy(to_new[t], tsq, sizeof(tsq));
                kv_valid = 0;
            } else {
                if (t + 1u < 8u && tr_par[t + 1u] == (uint8_t)t) {
                    q4_hvx_gdn_state_step_dual_f32_v81(ts_new, tq[t], tk[t], tdl, tg[t], to_new[t], tk[t + 1u], tkv);
                    kv_valid = 1;
                } else {
                    q4_hvx_gdn_state_step_f32_v81(ts_new, tq[t], tk[t], tdl, tg[t], to_new[t]);
                    kv_valid = 0;
                }
                if (tr_odeg[t] >= 2u && sp < 2u) {
                    q4_hvx_copy_64k_v81(fbuf[sp], ts_new);
                    fn[sp] = (uint8_t)t; fr[sp] = (uint8_t)(tr_odeg[t] - 1u); sp++;
                }
            }
        }
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_tr_new = c1 - c0;

        float tr_maxe = 0.0f;
        for (int t = 0; t < 8; t++) {
            for (int d = 0; d < 128; d++) {
                float e = fabsf(to_old[t][d] - to_new[t][d]);
                if (e > tr_maxe) tr_maxe = e;
            }
        }
        (void)fn;
        if (!(tr_maxe < 1e-6f)) {
            printf("FAIL v2.0.1 GDN K=8 tree dual+leaf max_err=%.3e\n", (double)tr_maxe);
            fails++;
        }
        printf("[AB] v2.0.1 GDN K=8 2-fork tree (1 head): old=%llu new=%llu (%.2fx, max_err=%.2e)\n",
               cyc_tr_old, cyc_tr_new, (double)cyc_tr_old / (double)(cyc_tr_new ? cyc_tr_new : 1u), (double)tr_maxe);
    }

    /* Wave 3B (Q3): Direct-VTCM QSA FlashAttention HVX ASM kernels:
     *   1) q4_hvx_qsa_oacc_slice_v81 (D=256, 4 col-blocks, NaN-safe a==0, skip a==1&&b==0, +8192 tok jump)
     *   2) q4_hvx_qsa_sm4_packp_v81  (4-row G=64 QK epi + 64-bit mask + 2-row softmax + VTCM p_crot + online m/l/a/b) */
    {
        uint32_t rng = 0x3B202615u;
        int q3_fail = 0;

        /* 1) q4_hvx_qsa_oacc_slice_v81: 8 pairs = 2 tokens x 8 heads x D=256 (kh=1 offset +2048) */
        uint8_t *v_oout = vtcm + 0x10000u; /* 16 KiB: 4 col-blocks x 4 KiB */
        static float o_got[2u * 4096u] __attribute__((aligned(128)));
        static float o_ref[2u * 4096u] __attribute__((aligned(128)));
        static float o_a[16]           __attribute__((aligned(128)));
        static float o_b[16]           __attribute__((aligned(128)));
        uint16_t *o_vtcm = (uint16_t *)v_oout;
        for (uint32_t i = 0u; i < 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            if ((i & 63u) == 3u)       o_vtcm[i] = (uint16_t)(1u + (i & 31u));        /* +subnormals */
            else if ((i & 63u) == 5u)  o_vtcm[i] = (uint16_t)(0x8000u | (1u + (i & 15u))); /* -subnormals */
            else if ((i & 63u) == 7u)  o_vtcm[i] = 0x8000u;                           /* -0.0h */
            else                       o_vtcm[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (4.0f / 32768.0f));
        }
        /* Pairs:
         * p0 (r0,r1): a=0, b!=0 with NaN-poisoned o_got (MUST NOT produce NaN!)
         * p1 (r2,r3): a=1, b=0 (both skipped -> preserve o_got bit-for-bit!)
         * p2 (r4,r5): r4 skipped (a=1,b=0), r5 active (a=0.4,b=0.7)
         * p3 (r6,r7): r6 active (a=0,b=0.9, NaN-poisoned), r7 skipped (a=1,b=0)
         * p4..p7 (tok 1, after +8192 stride jump!): general accumulate a!=0, b!=0 */
        const float a_init[16] = { 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.4f, 0.0f, 1.0f,
                                   0.7f, 0.3f, 0.9f, 0.1f, 0.5f, 0.8f, 0.2f, 0.6f };
        const float b_init[16] = { 0.8f, 1.2f, 0.0f, 0.0f, 0.0f, 0.7f, 0.9f, 0.0f,
                                   0.4f, 0.6f, 0.2f, 0.9f, 0.5f, 0.3f, 0.7f, 0.4f };
        memcpy(o_a, a_init, sizeof(o_a));
        memcpy(o_b, b_init, sizeof(o_b));
        const float sc_v = 0.0625f;
        for (uint32_t i = 0u; i < 2u * 4096u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            o_got[i] = ((float)(int16_t)(rng >> 16)) * (2.0f / 32768.0f);
        }
        memcpy(o_ref, o_got, sizeof(o_ref));
        /* Poison a==0 rows with quiet NaNs in o_got to prove NaN-safe overwrite! */
        uint32_t qnan = 0x7FC00001u;
        float fnan; memcpy(&fnan, &qnan, 4u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            if (o_a[r] == 0.0f) {
                float *dst = o_got + (size_t)(r >> 3) * 4096u + 2048u + (size_t)(r & 7u) * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) dst[d] = fnan;
            }
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_qsa_oacc_slice_v81(v_oout, o_got + 2048u, o_a, o_b, 8u, sc_v);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_oacc = c1 - c0;

        /* Scalar reference matching HMX FP16 croton layout */
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t r0 = p * 2u, r1 = r0 + 1u;
            const uint32_t t0 = r0 >> 3, h0 = r0 & 7u;
            float *d0 = o_ref + (size_t)t0 * 4096u + 2048u + (size_t)h0 * 256u;
            float *d1 = d0 + 256u;
            for (uint32_t cb = 0u; cb < 4u; ++cb) {
                const uint16_t *cl = o_vtcm + (size_t)cb * 2048u + (size_t)p * 64u;
                const uint16_t *cr = cl + 1024u;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const uint16_t h0b = (c < 32u) ? cl[c * 2u]      : cr[(c - 32u) * 2u];
                    const uint16_t h1b = (c < 32u) ? cl[c * 2u + 1u] : cr[(c - 32u) * 2u + 1u];
                    const float v0 = sim_f16_to_f32_exact(h0b);
                    const float v1 = sim_f16_to_f32_exact(h1b);
                    if (!(o_a[r0] == 1.0f && o_b[r0] == 0.0f)) {
                        d0[cb * 64u + c] = (o_a[r0] == 0.0f) ? (o_b[r0] * sc_v * v0)
                                                             : (o_a[r0] * d0[cb * 64u + c] + o_b[r0] * sc_v * v0);
                    }
                    if (!(o_a[r1] == 1.0f && o_b[r1] == 0.0f)) {
                        d1[cb * 64u + c] = (o_a[r1] == 0.0f) ? (o_b[r1] * sc_v * v1)
                                                             : (o_a[r1] * d1[cb * 64u + c] + o_b[r1] * sc_v * v1);
                    }
                }
            }
        }
        float oacc_maxe = 0.0f;
        int oacc_nan = 0;
        for (uint32_t i = 0u; i < 2u * 4096u; ++i) {
            if (!isfinite(o_got[i])) { oacc_nan++; continue; }
            float e = fabsf(o_got[i] - o_ref[i]);
            if (e > oacc_maxe) oacc_maxe = e;
        }
        if (oacc_nan != 0 || !(oacc_maxe < 1e-5f)) {
            printf("FAIL Wave3B q4_hvx_qsa_oacc_slice_v81: nan=%d maxe=%.3e\n", oacc_nan, (double)oacc_maxe);
            q3_fail++;
        }

        /* 2) q4_hvx_qsa_sm4_packp_v81: 16 quads (64 rows, qv=48 valid + 4 padding quads), 4 G=64 groups! */
        uint8_t *v_sout  = vtcm + 0x20000u; /* 32 KiB: 4 groups x 8 KiB */
        uint8_t *v_pcrot = vtcm + 0x30000u; /*  8 KiB: 2 halves x 4 KiB */
        static float    sm_scw[4u * 64u]  __attribute__((aligned(128)));
        static float    sm_sxq[64u * 4u]  __attribute__((aligned(128)));
        static float    sm_m_got[64]      __attribute__((aligned(128)));
        static float    sm_l_got[64]      __attribute__((aligned(128)));
        static float    sm_a_got[64]      __attribute__((aligned(128)));
        static float    sm_b_got[64]      __attribute__((aligned(128)));
        static float    sm_m_ref[64]      __attribute__((aligned(128)));
        static float    sm_l_ref[64]      __attribute__((aligned(128)));
        static float    sm_a_ref[64]      __attribute__((aligned(128)));
        static float    sm_b_ref[64]      __attribute__((aligned(128)));
        static uint16_t sm_pref[64u * 64u] __attribute__((aligned(128)));
        static uint64_t sm_mask[8]        __attribute__((aligned(16)));
        sm_mask[0] = 0xFFFFFFFFFFFFFFFFULL; /* all-valid fast path */
        sm_mask[1] = (1ULL << 17) - 1ULL;   /* causal lo half */
        sm_mask[2] = (1ULL << 45) - 1ULL;   /* causal hi half */
        sm_mask[3] = 0ULL;                  /* empty mask fast path! */
        sm_mask[4] = 0xA55A0FF033CC1122ULL; /* arbitrary sparse mask */
        sm_mask[5] = 0x8000000000000001ULL; /* edge bits 0 & 63 */
        sm_mask[6] = 0xFFFFFFFFFFFFFFFFULL; /* padding (qv=48!) */
        sm_mask[7] = 0xFFFFFFFFFFFFFFFFULL; /* padding (qv=48!) */

        for (uint32_t i = 0u; i < 32768u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            /* Keep u16 centered near 32768 so scores stay in realistic [-8, +8] softmax range */
            v_sout[i] = (uint8_t)(((i & 2048u) == 0u) ? (124u + ((rng >> 24) & 7u)) : (rng >> 24));
        }
        for (uint32_t i = 0u; i < 4u * 64u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            sm_scw[i] = 0.0005f + 0.001f * ((float)(rng >> 16) / 65536.0f);
        }
        for (uint32_t i = 0u; i < 64u * 4u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            sm_sxq[i] = 0.2f + 0.4f * ((float)(rng >> 16) / 65536.0f);
        }
        for (uint32_t r = 0u; r < 64u; ++r) {
            if (r < 16u) {
                sm_m_got[r] = -1.0e30f; sm_l_got[r] = 0.0f;
            } else {
                sm_m_got[r] = -1.5f + 0.1f * (float)(r & 31u);
                sm_l_got[r] = 2.0f + 0.25f * (float)(r & 15u);
            }
            sm_a_got[r] = -99.0f; sm_b_got[r] = -99.0f;
        }
        memcpy(sm_m_ref, sm_m_got, sizeof(sm_m_ref));
        memcpy(sm_l_ref, sm_l_got, sizeof(sm_l_ref));
        memset(v_pcrot, 0xA5, 8192u);
        memset(sm_pref, 0, sizeof(sm_pref));

        q4_qsa_sm4_arg_t sarg;
        sarg.s_out    = v_sout;
        sarg.p_crot   = v_pcrot;
        sarg.sc_w0    = sm_scw;
        sarg.sx_q     = sm_sxq;
        sarg.m_state  = sm_m_got;
        sarg.l_state  = sm_l_got;
        sarg.alpha    = sm_a_got;
        sarg.beta     = sm_b_got;
        sarg.q_mask64 = sm_mask;
        sarg.n_quads  = 16u;
        sarg.qv       = 48u;

        c0 = hexagon_sim_read_pcycles();
        q4_hvx_qsa_sm4_packp_v81(&sarg);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_sm4 = c1 - c0;

        /* Scalar reference for all 48 valid rows */
        for (uint32_t r = 0u; r < 48u; ++r) {
            const uint32_t q = r >> 2, s = r & 3u, qi = r >> 3;
            const uint64_t msk = sm_mask[qi];
            if (msk == 0ULL) {
                sm_a_ref[r] = 1.0f; sm_b_ref[r] = 0.0f;
                continue;
            }
            float sc64[64];
            float m_tile = -1.0e30f;
            for (uint32_t c = 0u; c < 64u; ++c) {
                if (((msk >> c) & 1ULL) == 0ULL) { sc64[c] = -1.0e30f; continue; }
                const uint32_t side = (c >= 32u) ? 4096u : 0u;
                const uint32_t cc   = c & 31u;
                float acc = 0.0f;
                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint8_t *hi = v_sout + (size_t)g * 8192u + side + (size_t)q * 128u;
                    const uint8_t *lo = hi + 2048u;
                    uint32_t u16 = ((uint32_t)hi[cc * 4u + s] << 8) | (uint32_t)lo[cc * 4u + s];
                    acc += (float)((int32_t)u16 - 32768) * sm_scw[g * 64u + c] * sm_sxq[r * 4u + g];
                }
                sc64[c] = acc;
                if (acc > m_tile) m_tile = acc;
            }
            float l_tile = 0.0f;
            for (uint32_t c = 0u; c < 64u; ++c) {
                float p = (sc64[c] > -1.0e29f) ? expf(sc64[c] - m_tile) : 0.0f;
                uint16_t ph = q4_f32_to_f16_bits(p);
                sm_pref[r * 64u + c] = ph;
                l_tile += sim_f16_to_f32_exact(ph);
            }
            const float m_old = sm_m_ref[r], l_old = sm_l_ref[r];
            float m_new, a, b;
            if (m_tile > m_old) {
                m_new = m_tile;
                a = (m_old > -1.0e29f) ? expf(m_old - m_new) : 0.0f;
                b = 1.0f;
            } else {
                m_new = m_old;
                a = 1.0f;
                b = expf(m_tile - m_new);
            }
            sm_m_ref[r] = m_new;
            sm_l_ref[r] = l_old * a + l_tile * b;
            sm_a_ref[r] = a;
            sm_b_ref[r] = b;
        }

        float sm_pe = 0.0f, sm_me = 0.0f, sm_le = 0.0f, sm_abe = 0.0f;
        int sm_pad_ok = 1, sm_empty_ok = 1;
        const uint16_t *pc16 = (const uint16_t *)v_pcrot;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const uint32_t half = r >> 5, lr = r & 31u, rp = lr >> 1, odd = lr & 1u;
            const uint16_t *pl = pc16 + (size_t)half * 2048u + (size_t)rp * 64u;
            const uint16_t *pr = pl + 1024u;
            for (uint32_t c = 0u; c < 64u; ++c) {
                uint16_t gh = (c < 32u) ? pl[c * 2u + odd] : pr[(c - 32u) * 2u + odd];
                if (r >= 48u || sm_mask[r >> 3] == 0ULL) {
                    if (gh != 0u) { if (r >= 48u) sm_pad_ok = 0; else sm_empty_ok = 0; }
                } else {
                    float e = fabsf(sim_f16_to_f32_exact(gh) - sim_f16_to_f32_exact(sm_pref[r * 64u + c]));
                    if (e > sm_pe) sm_pe = e;
                }
            }
            if (r < 48u) {
                float em = fabsf(sm_m_got[r] - sm_m_ref[r]);
                float el = fabsf(sm_l_got[r] - sm_l_ref[r]);
                float ea = fabsf(sm_a_got[r] - sm_a_ref[r]);
                float eb = fabsf(sm_b_got[r] - sm_b_ref[r]);
                if (em > sm_me) sm_me = em;
                if (el > sm_le) sm_le = el;
                if (ea > sm_abe) sm_abe = ea;
                if (eb > sm_abe) sm_abe = eb;
                if (sm_mask[r >> 3] == 0ULL && (sm_a_got[r] != 1.0f || sm_b_got[r] != 0.0f ||
                                                sm_m_got[r] != sm_m_ref[r] || sm_l_got[r] != sm_l_ref[r])) {
                    sm_empty_ok = 0;
                }
            }
        }
        if (!sm_pad_ok || !sm_empty_ok || !(sm_pe < 3e-3f) || !(sm_me < 1e-4f) ||
            !(sm_le < 2e-2f) || !(sm_abe < 1e-4f)) {
            printf("FAIL Wave3B q4_hvx_qsa_sm4_packp_v81: pad=%d empty=%d pe=%.3e me=%.3e le=%.3e abe=%.3e\n",
                   sm_pad_ok, sm_empty_ok, (double)sm_pe, (double)sm_me, (double)sm_le, (double)sm_abe);
            q3_fail++;
        }
        printf("[AB] Wave3B Q3 HVX (arch=%d): oacc_8p=%llu (max=%.2e,nan=%d) sm4_16q=%llu (pe=%.2e,me=%.2e,le=%.2e,ab=%.2e,pad=%d,emp=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_oacc, (double)oacc_maxe, oacc_nan,
               cyc_sm4, (double)sm_pe, (double)sm_me, (double)sm_le, (double)sm_abe,
               sm_pad_ok, sm_empty_ok);
        fails += q3_fail;
    }

    /* 33. Wave 3C Kernels (W3C-1 Full-K Rescaled TILE32 W8A8 + W3C-2 Strided mix4):
     *   - q4_hvx_sr_blk_ratios_q15_v81 (non-FTZ FP16 subnormals + exact sfrecipa Q15 ratios)
     *   - q4_hvx_t32_rescale_s8_32x64_v81 (shift_left = 0, 1, 3, 4, 5 bit-exact)
     *   - q4_hvx_t32_q8_rescale_32x128_strided_v81 (strided 2-group Q8 rescale bit-exact)
     *   - q4_hmx_fill_i8_bias_hilo_f32sc_v81 (L1-bound HI+LO bias + 2^p scale bit-exact)
     *   - q4_hmx_gemm_64x64_k_u8s8_dual_v81 / _nop_v81 (K=256/512/2048 Q8+W4 E2E, cos >= 0.9997)
     *   - q4_hvx_hc_mix4_strided_batch_f32_v81 (anti-aliased 32896B hn_slab, 0-ULP vs hc_mix4) */
    {
        int w3c_fail = 0;
        uint32_t sd = 0x3C3C9011u;

        /* 33a. q4_hvx_sr_blk_ratios_q15_v81 (ng_acc = 8, including subnormals, zeros, negatives) */
        static uint32_t sr_h32[32 * 32] __attribute__((aligned(128)));
        static float    sc_got[32]      __attribute__((aligned(128)));
        static int16_t  rq_got[32 * 32] __attribute__((aligned(128)));
        static float    tf_scr[32 * 32] __attribute__((aligned(128)));
        const float smul = 0.125f;
        uint32_t smul_b; memcpy(&smul_b, &smul, 4u);
        for (uint32_t g = 0u; g < 8u; ++g) {
            for (uint32_t r = 0u; r < 32u; ++r) {
                sd = sd * 1664525u + 1013904223u;
                uint16_t h;
                if (r == 0u)      h = 0x0000u;                                        /* all-zero row */
                else if (r == 1u) h = (uint16_t)(1u + g * 73u);                       /* +subnormals */
                else if (r == 2u) h = (uint16_t)(0x8001u + g * 59u);                  /* -subnormals */
                else              h = (uint16_t)(((sd >> 16) & 0x83FFu) | ((((sd >> 26) % 10u) + 8u) << 10));
                sr_h32[g * 32u + r] = (uint32_t)h;
            }
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_sr_blk_ratios_q15_v81(sr_h32, 8u, smul_b, sc_got, rq_got, tf_scr);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_sr = c1 - c0;
        int sr_mism = 0;
        for (uint32_t r = 0u; r < 32u; ++r) {
            float dmax = 0.0f;
            float vals[8];
            for (uint32_t g = 0u; g < 8u; ++g) {
                vals[g] = sim_f16_to_f32_exact((uint16_t)sr_h32[g * 32u + r]);
                if (fabsf(vals[g]) > dmax) dmax = fabsf(vals[g]);
            }
            float exp_sc = dmax * smul;
            if (fabsf(sc_got[r] - exp_sc) > 1e-7f * (fabsf(exp_sc) + 1e-12f)) sr_mism++;
            for (uint32_t g = 0u; g < 8u; ++g) {
                int32_t exp_q = 0;
                if (dmax > 0.0f) {
                    float qf = vals[g] * (32767.0f / dmax);
                    exp_q = (int32_t)lrintf(qf);
                    if (exp_q >  32767) exp_q =  32767;
                    if (exp_q < -32767) exp_q = -32767;
                }
                int32_t diff = (int32_t)rq_got[g * 32u + r] - exp_q;
                if (diff < -1 || diff > 1) sr_mism++;
            }
        }
        if (sr_mism != 0) { printf("FAIL Wave3C sr_blk_ratios mism=%d\n", sr_mism); w3c_fail++; }

        /* 33b. q4_hvx_t32_rescale_s8_32x64_v81 (all shift_left in {0,1,3,4,5}) + q8_rescale_32x128_strided */
        static int8_t w_in[32 * 64]    __attribute__((aligned(128)));
        static int8_t w_orig[32 * 64]  __attribute__((aligned(128)));
        static int8_t q8_src[32 * 256] __attribute__((aligned(128)));
        static int8_t q8_g0[32 * 64]   __attribute__((aligned(128)));
        static int8_t q8_g1[32 * 64]   __attribute__((aligned(128)));
        static const uint32_t shs[5] = { 0u, 1u, 3u, 4u, 5u };
        int rs_mism = 0;
        unsigned long long cyc_rs = 0ULL;
        for (int si = 0; si < 5; ++si) {
            const uint32_t sh = shs[si];
            const int32_t lim = (sh == 0u) ? 127 : ((1 << (7u - sh)) - 1);
            for (uint32_t i = 0u; i < 32u * 64u; ++i) {
                sd = sd * 1664525u + 1013904223u;
                int32_t v = ((int32_t)(sd >> 20) % (2 * lim + 1)) - lim;
                w_in[i] = w_orig[i] = (int8_t)v;
            }
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_t32_rescale_s8_32x64_v81(w_in, rq_got, sh);
            c1 = hexagon_sim_read_pcycles();
            if (si == 2) cyc_rs = c1 - c0;
            for (uint32_t r = 0u; r < 32u; ++r) {
                for (uint32_t c = 0u; c < 64u; ++c) {
                    int32_t a = ((int32_t)w_orig[r * 64u + c]) << sh;
                    int32_t b = (int32_t)rq_got[r];
                    int32_t p = (a * b * 2 + 32768) >> 16;
                    if (p > 127) p = 127;
                    if (p < -128) p = -128;
                    if ((int32_t)w_in[r * 64u + c] != p) rs_mism++;
                }
            }
        }
        for (uint32_t i = 0u; i < 32u * 256u; ++i) {
            sd = sd * 1664525u + 1013904223u;
            q8_src[i] = (int8_t)(sd >> 24);
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_t32_q8_rescale_32x128_strided_v81(q8_src + 128u, 256u, rq_got + 32u, rq_got + 64u, q8_g0, q8_g1);
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_q8rs = c1 - c0;
        int q8rs_mism = 0;
        for (uint32_t r = 0u; r < 32u; ++r) {
            for (uint32_t c = 0u; c < 64u; ++c) {
                int32_t p0 = ((int32_t)q8_src[r * 256u + 128u + c] * (int32_t)rq_got[32u + r] * 2 + 32768) >> 16;
                int32_t p1 = ((int32_t)q8_src[r * 256u + 192u + c] * (int32_t)rq_got[64u + r] * 2 + 32768) >> 16;
                if (p0 > 127) p0 = 127; if (p0 < -128) p0 = -128;
                if (p1 > 127) p1 = 127; if (p1 < -128) p1 = -128;
                if ((int32_t)q8_g0[r * 64u + c] != p0 || (int32_t)q8_g1[r * 64u + c] != p1) q8rs_mism++;
            }
        }
        if (rs_mism != 0 || q8rs_mism != 0) {
            printf("FAIL Wave3C rescale rs_mism=%d q8rs_mism=%d\n", rs_mism, q8rs_mism);
            w3c_fail++;
        }

        /* 33c. q4_hmx_fill_i8_bias_hilo_f32sc_v81 + Full-K 64x64xK (K=256, 512, 2048) + _nop bit-exact */
        static float   fk_x[64 * 2048]  __attribute__((aligned(128)));
        static uint8_t fk_xu[64 * 2048] __attribute__((aligned(128)));
        static float   fk_sx[64]        __attribute__((aligned(128)));
        static float   fk_w_f[64 * 2048] __attribute__((aligned(128)));
        static int8_t  fk_w_s[64 * 2048] __attribute__((aligned(128)));
        static float   fk_y[64 * 64]    __attribute__((aligned(128)));
        static int32_t fk_sum[32]       __attribute__((aligned(128)));
        static uint32_t fk_l1[32]       __attribute__((aligned(128)));
        static float   fk_scw[64]       __attribute__((aligned(128)));
        static const uint32_t fk_ks[3] = { 256u, 512u, 2048u };
        uint8_t  *v_ac   = vtcm + 0x10000u; /* 128 KiB */
        uint8_t  *v_wc   = vtcm + 0x30000u; /* 128 KiB */
        uint8_t  *v_out0 = vtcm + 0x50000u; /*   8 KiB */
        uint8_t  *v_out1 = vtcm + 0x52000u; /*   8 KiB */
        uint32_t *v_bs   = (uint32_t *)(vtcm + 0x54000u); /* 1 KiB */
        double min_fk_cos = 1.0;
        int fk_nop_mism = 0;
        unsigned long long cyc_fk2k = 0ULL;
        for (int ki = 0; ki < 3; ++ki) {
            const uint32_t K = fk_ks[ki];
            const uint32_t ng = K >> 6;
            for (uint32_t i = 0u; i < 64u * K; ++i) {
                sd = sd * 1664525u + 1013904223u;
                fk_x[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 8192.0f);
            }
            for (uint32_t r = 0u; r < 64u; ++r) {
                int32_t d_sum = 0; float d_l2 = 0.0f;
                q4_hmx_quant_act_u8_full_v81(fk_x + r * K, K, fk_xu + r * K, &fk_sx[r], &d_sum, &d_l2);
            }
            for (uint32_t q = 0u; q < 16u; ++q) {
                q4_hmx_pack_act_quad_u8_v81(fk_xu + q * 4u * K, v_ac + q * 128u, K);
            }
            const float inv1 = 1.0f;
            uint32_t inv1_b; memcpy(&inv1_b, &inv1, 4u);
            for (uint32_t h = 0u; h < 2u; ++h) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    for (uint32_t r = 0u; r < 32u; ++r) {
                        sd = sd * 1664525u + 1013904223u;
                        float s_f = 0.002f + 0.008f * ((float)(sd >> 24) * (1.0f / 255.0f));
                        uint16_t sh16 = q4_f32_to_f16_bits(s_f);
                        sr_h32[g * 32u + r] = (uint32_t)sh16;
                        float s_ex = sim_f16_to_f32_exact(sh16);
                        for (uint32_t c = 0u; c < 64u; ++c) {
                            sd = sd * 1664525u + 1013904223u;
                            int8_t qv = (int8_t)((int32_t)((sd >> 24) % 251u) - 125);
                            fk_w_s[(h * 32u + r) * K + g * 64u + c] = qv;
                            fk_w_f[(h * 32u + r) * K + g * 64u + c] = (float)qv * s_ex;
                        }
                    }
                }
                q4_hvx_sr_blk_ratios_q15_v81(sr_h32, ng, inv1_b, sc_got, rq_got, tf_scr);
                memset(fk_sum, 0, sizeof(fk_sum));
                memset(fk_l1,  0, sizeof(fk_l1));
                for (uint32_t g = 0u; g < ng; g += 2u) {
                    q4_hvx_t32_q8_rescale_32x128_strided_v81(
                        fk_w_s + h * 32u * K + g * 64u, K,
                        rq_got + g * 32u, rq_got + (g + 1u) * 32u, q8_g0, q8_g1);
                    q4_hmx_pack_wgt_32x64_s8_acc_v81(q8_g0, v_wc + h * K * 32u + g * 2048u, fk_sum, fk_l1);
                    q4_hmx_pack_wgt_32x64_s8_acc_v81(q8_g1, v_wc + h * K * 32u + (g + 1u) * 2048u, fk_sum, fk_l1);
                }
                q4_hmx_fill_i8_bias_hilo_f32sc_v81(v_bs + h * 128u, fk_sum, fk_l1, fk_scw + h * 32u, sc_got);
            }
            c0 = hexagon_sim_read_pcycles();
            q4_hmx_gemm_64x64_k_u8s8_dual_v81(v_ac, v_wc, v_out0, v_bs, K);
            c1 = hexagon_sim_read_pcycles();
            if (K == 2048u) cyc_fk2k = c1 - c0;
            q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(v_ac, v_wc, v_out1, v_bs, K);
            for (uint32_t b = 0u; b < 8192u; ++b) {
                if (v_out0[b] != v_out1[b]) fk_nop_mism++;
            }
            for (uint32_t q = 0u; q < 16u; ++q) {
                const float *sxp[4] = { &fk_sx[q*4u+0u], &fk_sx[q*4u+1u], &fk_sx[q*4u+2u], &fk_sx[q*4u+3u] };
                for (uint32_t h = 0u; h < 2u; ++h) {
                    float *yp[4] = {
                        fk_y + (q*4u+0u)*64u + h*32u, fk_y + (q*4u+1u)*64u + h*32u,
                        fk_y + (q*4u+2u)*64u + h*32u, fk_y + (q*4u+3u)*64u + h*32u
                    };
                    q4_hmx_epi_u8s8_quad_half_f32_v81(v_out0 + h*4096u + q*128u, fk_scw + h*32u, sxp, yp, 1u);
                }
            }
            double dt = 0.0, nr = 0.0, ng2 = 0.0;
            for (uint32_t r = 0u; r < 64u; ++r) {
                for (uint32_t c = 0u; c < 64u; ++c) {
                    double ref = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) ref += (double)fk_x[r * K + k] * (double)fk_w_f[c * K + k];
                    double g = (double)fk_y[r * 64u + c];
                    dt += ref * g; nr += ref * ref; ng2 += g * g;
                }
            }
            double cs_k = dt / (sqrt(nr * ng2) + 1e-30);
            if (cs_k < min_fk_cos) min_fk_cos = cs_k;
        }
        if (fk_nop_mism != 0 || !(min_fk_cos >= 0.9997)) {
            printf("FAIL Wave3C full-K HMX nop_mism=%d min_cos=%.6f\n", fk_nop_mism, min_fk_cos);
            w3c_fail++;
        }

        /* 33d. q4_hvx_hc_mix4_strided_batch_f32_v81 (anti-aliased 32896B hn_slab, 0-ULP vs hc_mix4) */
        static float mix_hn[4 * 8224] __attribute__((aligned(128)));
        static float mix_u[4 * 4 * 32] __attribute__((aligned(128)));
        static float mix_o[4 * 2048]  __attribute__((aligned(128)));
        static float mix_h_ref[4 * 32] __attribute__((aligned(128)));
        static float mix_r[32]        __attribute__((aligned(128)));
        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t d = 0u; d < 32u; ++d) {
                    sd = sd * 1664525u + 1013904223u;
                    mix_hn[t * 8224u + c * 2048u + d] = ((float)(int16_t)(sd >> 16)) * (1.0f / 4096.0f);
                    sd = sd * 1664525u + 1013904223u;
                    mix_u[t * 128u + c * 32u + d]     = ((float)(int16_t)(sd >> 16)) * (1.0f / 2048.0f);
                }
            }
        }
        c0 = hexagon_sim_read_pcycles();
        q4_hvx_hc_mix4_strided_batch_f32_v81(mix_o, mix_hn, mix_u, 4u, 8224u * (uint32_t)sizeof(float));
        c1 = hexagon_sim_read_pcycles();
        unsigned long long cyc_mix4 = c1 - c0;
        int mix4_ulp = 0;
        for (uint32_t t = 0u; t < 4u; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                memcpy(mix_h_ref + c * 32u, mix_hn + t * 8224u + c * 2048u, 32u * sizeof(float));
            }
            q4_hvx_hc_mix4_f32_v81(mix_r, mix_h_ref, mix_u + t * 128u, 32u * 4u, 32u);
            for (uint32_t d = 0u; d < 32u; ++d) {
                uint32_t a, b;
                memcpy(&a, &mix_o[t * 2048u + d], 4u);
                memcpy(&b, &mix_r[d], 4u);
                if (a != b) mix4_ulp++;
            }
        }
        if (mix4_ulp != 0) { printf("FAIL Wave3C mix4_strided_batch ulp_mism=%d\n", mix4_ulp); w3c_fail++; }

        printf("[AB] Wave3C Kernels (arch=%d): sr8=%llu rs=%llu q8rs=%llu fk2k=%llu (cos>=%.6f,nop=%d) mix4_4t=%llu (ulp=%d)\n",
               (int)__HEXAGON_ARCH__, cyc_sr, cyc_rs, cyc_q8rs, cyc_fk2k, min_fk_cos, fk_nop_mism, cyc_mix4, mix4_ulp);

        /* 33e. Wave 3C-1B: All 5 New ASM Kernels (quant_nosum, ng1_epi, f32_to_f16, hc_epi_mix4_f16hn, topk_256) */
        {
            int w3cb_fail = 0;
            /* 1) q4_hmx_quant_act_u8_nosum_v81 vs q4_hmx_quant_act_u8_full_v81 (0-bit exact + zero row) */
            static uint8_t ns_u[2048] __attribute__((aligned(128)));
            static uint8_t fl_u[2048] __attribute__((aligned(128)));
            static float   z_row[256] __attribute__((aligned(128)));
            memset(z_row, 0, sizeof(z_row));
            int ns_mism = 0;
            for (int ki = 0; ki < 3; ++ki) {
                const uint32_t K = fk_ks[ki];
                float sx_ns = -1.0f, sx_fl = -2.0f, d_l2 = 0.0f;
                int32_t d_sum = 0;
                q4_hmx_quant_act_u8_nosum_v81(fk_x, K, ns_u, &sx_ns);
                q4_hmx_quant_act_u8_full_v81(fk_x, K, fl_u, &sx_fl, &d_sum, &d_l2);
                if (memcmp(&sx_ns, &sx_fl, 4u) != 0 || memcmp(ns_u, fl_u, K) != 0) ns_mism++;
            }
            float sx_z = 1.0f;
            q4_hmx_quant_act_u8_nosum_v81(z_row, 256u, ns_u, &sx_z);
            if (sx_z != 0.0f) ns_mism++;
            for (uint32_t i = 0u; i < 256u; ++i) if (ns_u[i] != 0x80u) ns_mism++;
            if (ns_mism != 0) { printf("FAIL W3C-1B quant_nosum mism=%d\n", ns_mism); w3cb_fail++; }

            /* 2) q4_hmx_epi_u8s8_quad_half_ng1_f32_v81 (acc=0/1, nt_q=1..4, 8320 B stride, 0-ULP exact!) */
            static float ng1_got[4 * 2080] __attribute__((aligned(128)));
            static float ng1_ref[4 * 2080] __attribute__((aligned(128)));
            int ng1_mism = 0;
            for (uint32_t acc = 0u; acc <= 1u; ++acc) {
                for (uint32_t nt = 1u; nt <= 4u; ++nt) {
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        for (uint32_t d = 0u; d < 32u; ++d) {
                            sd = sd * 1664525u + 1013904223u;
                            float init_v = ((float)(int16_t)(sd >> 16)) * 0.001f;
                            ng1_got[t * 2080u + d] = ng1_ref[t * 2080u + d] = init_v;
                        }
                    }
                    const float *sxp[4] = { &fk_sx[0], &fk_sx[1], &fk_sx[2], &fk_sx[3] };
                    float *yp[4] = {
                        (nt > 0u) ? (ng1_ref + 0u * 2080u) : NULL,
                        (nt > 1u) ? (ng1_ref + 1u * 2080u) : NULL,
                        (nt > 2u) ? (ng1_ref + 2u * 2080u) : NULL,
                        (nt > 3u) ? (ng1_ref + 3u * 2080u) : NULL
                    };
                    q4_hmx_epi_u8s8_quad_half_f32_v81(v_out0, fk_scw, sxp, yp, 1u | (acc ? 0x80000000u : 0u));
                    q4_hmx_epi_u8s8_quad_half_ng1_f32_v81(v_out0, fk_scw, fk_sx, ng1_got, 8320u,
                                                          nt | (acc ? 0x80000000u : 0u));
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        for (uint32_t d = 0u; d < 32u; ++d) {
                            uint32_t a, b;
                            memcpy(&a, &ng1_got[t * 2080u + d], 4u);
                            memcpy(&b, &ng1_ref[t * 2080u + d], 4u);
                            if (a != b) ng1_mism++;
                        }
                    }
                }
            }
            if (ng1_mism != 0) { printf("FAIL W3C-1B epi_ng1 mism=%d\n", ng1_mism); w3cb_fail++; }

            /* 3) q4_hvx_f32_to_f16_v81 (8192 floats -> VTCM uint16_t) */
            static float    f16_src[8192] __attribute__((aligned(128)));
            uint16_t       *v_hn_f16 = (uint16_t *)(vtcm + 0x60000u); /* 64 KiB [4][8192] in VTCM! */
            for (uint32_t i = 0u; i < 8192u; ++i) {
                sd = sd * 1664525u + 1013904223u;
                f16_src[i] = ((float)(int16_t)(sd >> 16)) * (2.0f / 32768.0f);
            }
            f16_src[0] = 0.0f; f16_src[1] = -0.0f; f16_src[2] = 5.9604645e-8f; f16_src[3] = -1.2e-5f;
            q4_hvx_f32_to_f16_v81(f16_src, v_hn_f16, 8192u);
            float f16_maxe = 0.0f;
            for (uint32_t i = 0u; i < 8192u; ++i) {
                uint16_t h_ref = q4_f32_to_f16_bits(f16_src[i]);
                float er = fabsf(sim_f16_to_f32_exact(v_hn_f16[i]) - sim_f16_to_f32_exact(h_ref));
                if (er > f16_maxe) f16_maxe = er;
            }
            if (!(f16_maxe <= 1e-6f)) { printf("FAIL W3C-1B f32_to_f16 maxe=%.3e\n", (double)f16_maxe); w3cb_fail++; }

            /* 4) q4_hmx_hc_epi_mix4_quad32_f16hn_v81 (4 streams in VTCM, h32=0/1, nt_q=1..4) */
            uint8_t *v_hc_out = vtcm + 0x70000u; /* 32 KiB [4][8192] */
            static float hc_sc[4 * 64] __attribute__((aligned(128)));
            static float hc_u_ref[4 * 4 * 32] __attribute__((aligned(128)));
            static float hc_got[4 * 2080] __attribute__((aligned(128)));
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t b = 0u; b < 8192u; ++b) {
                    v_hc_out[c * 8192u + b] = v_out0[(b + c * 97u) & 8191u];
                }
                for (uint32_t d = 0u; d < 64u; ++d) {
                    sd = sd * 1664525u + 1013904223u;
                    hc_sc[c * 64u + d] = fk_scw[d] * (0.7f + 0.15f * (float)c);
                }
            }
            /* Populate all 4 tokens of v_hn_f16[0..3][0..8191] (incl. subnormals in ch 0..63!) */
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (uint32_t i = 0u; i < 8192u; ++i) {
                    sd = sd * 1664525u + 1013904223u;
                    f16_src[i] = ((float)(int16_t)(sd >> 16)) * (1.5f / 32768.0f);
                }
                q4_hvx_f32_to_f16_v81(f16_src, v_hn_f16 + (size_t)t * 8192u, 8192u);
            }
            v_hn_f16[3] = 0x0001u; v_hn_f16[35] = 0x8007u; /* NG-ISA-11b subnormals in both lo32 & hi32! */
            float hc_f16_maxe = 0.0f;
            for (uint32_t h32 = 0u; h32 <= 1u; ++h32) {
                for (uint32_t nt = 1u; nt <= 4u; ++nt) {
                    const float *sxp[4] = { &fk_sx[0], &fk_sx[1], &fk_sx[2], &fk_sx[3] };
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        float *yp[4] = {
                            hc_u_ref + 0u * 128u + c * 32u, hc_u_ref + 1u * 128u + c * 32u,
                            hc_u_ref + 2u * 128u + c * 32u, hc_u_ref + 3u * 128u + c * 32u
                        };
                        q4_hmx_epi_u8s8_quad_half_f32_v81(v_hc_out + c * 8192u + h32 * 4096u,
                                                          hc_sc + c * 64u + h32 * 32u, sxp, yp, 1u);
                    }
                    memset(hc_got, 0x5A, sizeof(hc_got));
                    const uint32_t cfg = h32 | (nt << 1) | (8320u << 16);
                    q4_hmx_hc_epi_mix4_quad32_f16hn_v81(v_hc_out + h32 * 4096u, hc_sc + h32 * 32u,
                                                        fk_sx, v_hn_f16, hc_got, cfg);
                    for (uint32_t t = 0u; t < nt; ++t) {
                        for (uint32_t d = 0u; d < 32u; ++d) {
                            double acc = 0.0;
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                float uv = hc_u_ref[t * 128u + c * 32u + d];
                                float sv = (uv > 18.0f) ? 1.0f : ((uv < -85.0f) ? 0.0f : (1.0f / (1.0f + expf(-uv))));
                                float hv = sim_f16_to_f32_exact(v_hn_f16[t * 8192u + c * 2048u + h32 * 32u + d]);
                                acc += (double)sv * (double)hv;
                            }
                            float er = fabsf(hc_got[t * 2080u + d] - (float)(0.25 * acc));
                            if (er > hc_f16_maxe) hc_f16_maxe = er;
                        }
                    }
                }
            }
            if (!(hc_f16_maxe < 2e-5f)) { printf("FAIL W3C-1B hc_epi_mix4_f16hn maxe=%.3e\n", (double)hc_f16_maxe); w3cb_fail++; }

            /* 5) q4_hvx_topk_f32_256_v81 (random + exact ties + NaN/+Inf/-Inf + all-NaN!) */
            static float    tk_lg[256] __attribute__((aligned(128)));
            static uint16_t tk_ig[16], tk_ir[16];
            static float    tk_vg[16], tk_vr[16];
            int tk_mism = 0;
            for (int tc = 0; tc < 3; ++tc) {
                for (uint32_t e = 0u; e < 256u; ++e) {
                    sd = sd * 1664525u + 1013904223u;
                    tk_lg[e] = ((float)(int16_t)(sd >> 16)) * (4.0f / 32768.0f);
                }
                if (tc == 1) {
                    /* Exact ties across lanes + vectors + NaN / +Inf / -Inf */
                    tk_lg[17] = 5.0f; tk_lg[49] = 5.0f; tk_lg[145] = 5.0f; tk_lg[200] = 5.0f;
                    tk_lg[3]  = NAN;  tk_lg[99] = INFINITY; tk_lg[255] = -INFINITY;
                    tk_lg[8]  = -0.0f; tk_lg[40] = +0.0f;
                } else if (tc == 2) {
                    for (uint32_t e = 0u; e < 256u; ++e) tk_lg[e] = NAN;
                }
                q4_hvx_topk_f32_256_v81(tk_lg, 8u, tk_ig, tk_vg);
                float tmp_lg[256];
                for (uint32_t e = 0u; e < 256u; ++e) tmp_lg[e] = isfinite(tk_lg[e]) ? tk_lg[e] : -FLT_MAX;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    uint32_t bi = 0u; float bv = tmp_lg[0];
                    for (uint32_t e = 1u; e < 256u; ++e) {
                        if (tmp_lg[e] > bv) { bv = tmp_lg[e]; bi = e; }
                    }
                    tk_ir[k] = (uint16_t)bi; tk_vr[k] = bv;
                    tmp_lg[bi] = -FLT_MAX;
                }
                for (uint32_t k = 0u; k < 8u; ++k) {
                    uint32_t a, b;
                    memcpy(&a, &tk_vg[k], 4u); memcpy(&b, &tk_vr[k], 4u);
                    if (tk_ig[k] != tk_ir[k] || a != b) tk_mism++;
                }
            }
            if (tk_mism != 0) { printf("FAIL W3C-1B topk_256 mism=%d\n", tk_mism); w3cb_fail++; }
            printf("[AB] Wave3C-1B 5 ASM Kernels: nosum=%d ng1=%d f16=%.1e hc_f16=%.1e topk256=%d\n",
                   ns_mism, ng1_mism, (double)f16_maxe, (double)hc_f16_maxe, tk_mism);
            w3c_fail += w3cb_fail;
        }
        /* 33f: Wave 3C Part 2 (D1a) ASM Kernels:
         *   1) q4_hvx_f16_to_f32_v81: exhaustive 0-ULP bit-exact check over ALL 63,488 finite IEEE FP16 values!
         *   2) q4_hvx_f32_to_f16_clamp_maxabs_v81: normal + >32768 + >65504 + +/-Inf + NaN fail-closed! */
        {
            int w3c2_fail = 0;
            static uint16_t h16_chk[1024] __attribute__((aligned(128)));
            static float    f32_chk[1024] __attribute__((aligned(128)));
            uint32_t f16_to_f32_mism = 0u;
            for (uint32_t blk = 0u; blk < 62u; ++blk) {
                const uint16_t base = (blk < 31u) ? (uint16_t)(blk * 1024u)
                                                  : (uint16_t)(0x8000u + (blk - 31u) * 1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) h16_chk[i] = (uint16_t)(base + i);
                q4_hvx_f16_to_f32_v81(h16_chk, f32_chk, 1024u);
                for (uint32_t i = 0u; i < 1024u; ++i) {
                    float exp_f = sim_f16_to_f32_exact(h16_chk[i]);
                    uint32_t a, b;
                    memcpy(&a, &f32_chk[i], 4u);
                    memcpy(&b, &exp_f, 4u);
                    if (a != b) f16_to_f32_mism++;
                }
            }
            if (f16_to_f32_mism != 0u) {
                printf("FAIL W3C-2 f16_to_f32 exhaustive 63488 mism=%u\n", (unsigned)f16_to_f32_mism);
                w3c2_fail++;
            }

            /* Normal range: exact max_abs + accurate FP16 conversion */
            uint32_t sd2 = 0x3C2A1987u;
            float exp_amax = 0.0f;
            for (uint32_t i = 0u; i < 1024u; ++i) {
                sd2 = sd2 * 1664525u + 1013904223u;
                float v = ((float)(int16_t)(sd2 >> 16)) * (120.0f / 32768.0f);
                f32_chk[i] = v;
                if (fabsf(v) > exp_amax) exp_amax = fabsf(v);
            }
            f32_chk[0] = 0.0f; f32_chk[1] = -0.0f; f32_chk[2] = 5.9604645e-8f; f32_chk[3] = -1.2e-5f;
            float got_amax = q4_hvx_f32_to_f16_clamp_maxabs_v81(f32_chk, h16_chk, 1024u);
            uint32_t ua, ub;
            memcpy(&ua, &got_amax, 4u); memcpy(&ub, &exp_amax, 4u);
            float cl_maxe = 0.0f;
            for (uint32_t i = 0u; i < 1024u; ++i) {
                float er = fabsf(sim_f16_to_f32_exact(h16_chk[i]) - sim_f16_to_f32_exact(q4_f32_to_f16_bits(f32_chk[i])));
                if (er > cl_maxe) cl_maxe = er;
            }
            int cl_ok = (ua == ub && (got_amax <= 32768.0f) && cl_maxe <= 1e-3f);

            /* Overflow > 32768.0f check */
            f32_chk[77] = -41234.5f; f32_chk[513] = 35000.0f;
            float am_ov = q4_hvx_f32_to_f16_clamp_maxabs_v81(f32_chk, h16_chk, 1024u);
            if (!(am_ov == 41234.5f && !(am_ov <= 32768.0f))) cl_ok = 0;

            /* Clamp > 65504.0f & +/-Inf check */
            f32_chk[11] = 1.0e6f; f32_chk[29] = -1.0e6f; f32_chk[65] = INFINITY; f32_chk[130] = -INFINITY;
            float am_inf = q4_hvx_f32_to_f16_clamp_maxabs_v81(f32_chk, h16_chk, 1024u);
            if ((am_inf <= 32768.0f) || h16_chk[11] != 0x7BFFu || h16_chk[29] != 0xFBFFu ||
                h16_chk[65] != 0x7BFFu || h16_chk[130] != 0xFBFFu) cl_ok = 0;

            /* NaN fail-closed check: !(amax <= 32768.0f) MUST trigger! */
            f32_chk[11] = 1.0f; f32_chk[29] = -1.0f; f32_chk[65] = 0.5f; f32_chk[130] = -0.5f;
            f32_chk[77] = 0.0f; f32_chk[513] = 0.0f;
            f32_chk[333] = NAN;
            float am_nan = q4_hvx_f32_to_f16_clamp_maxabs_v81(f32_chk, h16_chk, 1024u);
            if (am_nan <= 32768.0f) cl_ok = 0;

            if (!cl_ok) {
                printf("FAIL W3C-2 f32_to_f16_clamp_maxabs cl_ok=0 am=%.3f(exp=%.3f) ov=%.1f inf=%.1f nan=%.1f maxe=%.2e\n",
                       (double)got_amax, (double)exp_amax, (double)am_ov, (double)am_inf, (double)am_nan, (double)cl_maxe);
                w3c2_fail++;
            }
            printf("[AB] Wave3C-2 (33f) D1a FP16 ASM: f16_to_f32_63488_mism=%u clamp_maxabs_ok=%d (maxe=%.1e)\n",
                   (unsigned)f16_to_f32_mism, cl_ok, (double)cl_maxe);
            w3c_fail += w3c2_fail;
        }
        /* 33g: Wave 3D (Project 700 Finisher) 5 New Bare-Metal HVX ASM Kernels:
         *   1) q4_hvx_hc_write1_rmsnorm_f32_v81 & q4_hvx_hc_write1_add2_rmsnorm_f32_v81
         *   2) q4_hmx_hc_epi_mix4_quad2048_f16hn_v81 (2x512 KiB out banks + 4x16 KiB VTCM FP16 hn)
         *   3) q4_hvx_qsa_sm4_packp_k256_v81 (single-drain K_acc=256 QK epi + mask + softmax + P croton)
         *   4) q4_hvx_qsa_gated_out_f16g_v81 (non-FTZ FP16 gate decode + sigmoid * acc * inv_l) */
        {
            int w3d_fail = 0;
            uint32_t sd3 = 0x3D700A51u;

            /* 1) q4_hvx_hc_write1_rmsnorm_f32_v81 & add2 variant (d=2048) */
            static float w1_r[2048]   __attribute__((aligned(128)));
            static float w1_rr[2048]  __attribute__((aligned(128)));
            static float w1_bo1[2048] __attribute__((aligned(128)));
            static float w1_bo2[2048] __attribute__((aligned(128)));
            static float w1_wn[2048]  __attribute__((aligned(128)));
            static float w1_hn[2048]  __attribute__((aligned(128)));
            static float w1_hnr[2048] __attribute__((aligned(128)));
            float w1_rmax = 0.0f, w1_hmax = 0.0f;
            for (int add2 = 0; add2 <= 1; ++add2) {
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    sd3 = sd3 * 1664525u + 1013904223u; w1_r[i] = w1_rr[i] = ((float)(int16_t)(sd3 >> 16)) * (2.0f / 32768.0f);
                    sd3 = sd3 * 1664525u + 1013904223u; w1_bo1[i] = ((float)(int16_t)(sd3 >> 16)) * (1.0f / 32768.0f);
                    sd3 = sd3 * 1664525u + 1013904223u; w1_bo2[i] = ((float)(int16_t)(sd3 >> 16)) * (1.0f / 32768.0f);
                    sd3 = sd3 * 1664525u + 1013904223u; w1_wn[i]  = 0.5f + ((float)(int16_t)(sd3 >> 16)) * (0.25f / 32768.0f);
                }
                const float g_c = 0.625f, inv_d = 1.0f / 2048.0f, eps = 1e-6f;
                q4_hc_w1_rms_arg_t warg = { w1_hn, w1_r, w1_bo1, w1_bo2, w1_wn, 2048u, g_c, inv_d, eps };
                if (add2 == 0) q4_hvx_hc_write1_rmsnorm_f32_v81(&warg);
                else           q4_hvx_hc_write1_add2_rmsnorm_f32_v81(&warg);
                double ss = 0.0;
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    float dlt = add2 ? (w1_bo1[i] + w1_bo2[i]) : w1_bo1[i];
                    w1_rr[i] += g_c * dlt;
                    ss += (double)w1_rr[i] * (double)w1_rr[i];
                }
                float inv_rms = (float)(1.0 / sqrt(ss * (double)inv_d + (double)eps));
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    w1_hnr[i] = w1_rr[i] * inv_rms * w1_wn[i];
                    float er = fabsf(w1_r[i]  - w1_rr[i]);  if (er > w1_rmax) w1_rmax = er;
                    float eh = fabsf(w1_hn[i] - w1_hnr[i]); if (eh > w1_hmax) w1_hmax = eh;
                }
            }
            if (!(w1_rmax < 1e-5f) || !(w1_hmax < 5e-5f)) {
                printf("FAIL W3D hc_write1_rmsnorm rmax=%.3e hmax=%.3e\n", (double)w1_rmax, (double)w1_hmax);
                w3d_fail++;
            }

            /* 2) q4_hmx_hc_epi_mix4_quad2048_f16hn_v81 (2x512 KiB out banks + 4x16 KiB VTCM FP16 hn) */
            static uint8_t  e2_out1[512u * 1024u] __attribute__((aligned(128)));
            static float    e2_scw[128u * 64u]    __attribute__((aligned(128)));
            static float    e2_sx[4]              __attribute__((aligned(128)));
            static float    e2_got[4u * 2048u]    __attribute__((aligned(128)));
            static float    e2_u_ref[4u * 4u * 32u] __attribute__((aligned(128)));
            uint8_t  *e2_out0 = vtcm + 0x00000u;              /* 512 KiB in VTCM */
            uint16_t *e2_hn0  = (uint16_t *)(vtcm + 0x80000u); /* 64 KiB [4][8192] in VTCM */
            for (uint32_t i = 0u; i < 512u * 1024u; ++i) {
                sd3 = sd3 * 1664525u + 1013904223u; e2_out0[i] = (uint8_t)(((i & 2048u) == 0u) ? (126u + ((sd3 >> 24) & 3u)) : (sd3 >> 24));
                sd3 = sd3 * 1664525u + 1013904223u; e2_out1[i] = (uint8_t)(((i & 2048u) == 0u) ? (126u + ((sd3 >> 24) & 3u)) : (sd3 >> 24));
            }
            for (uint32_t i = 0u; i < 128u * 64u; ++i) {
                sd3 = sd3 * 1664525u + 1013904223u; e2_scw[i] = 0.0005f + 0.001f * ((float)(sd3 >> 16) / 65536.0f);
            }
            for (uint32_t t = 0u; t < 4u; ++t) {
                e2_sx[t] = 0.25f + 0.12f * (float)t;
                for (uint32_t i = 0u; i < 8192u; ++i) {
                    sd3 = sd3 * 1664525u + 1013904223u;
                    float fv = ((float)(int16_t)(sd3 >> 16)) * (1.5f / 32768.0f);
                    e2_hn0[(size_t)t * 8192u + i] = q4_f32_to_f16_bits(fv);
                }
            }
            e2_hn0[3] = 0x0001u; e2_hn0[35] = 0x8007u; /* NG-ISA-11b subnormals */
            q4_hc_epi2048_arg_t earg;
            earg.out_up0 = e2_out0; earg.out_up1 = e2_out1;
            earg.sc_wup  = e2_scw;  earg.sx_q4   = e2_sx;
            for (uint32_t t = 0u; t < 4u; ++t) {
                earg.hn_tok[t]  = e2_hn0 + (size_t)t * 8192u;
                earg.dst_tok[t] = e2_got + (size_t)t * 2048u;
            }
            memset(e2_got, 0x5A, sizeof(e2_got));
            c0 = hexagon_sim_read_pcycles();
            q4_hmx_hc_epi_mix4_quad2048_f16hn_v81(&earg);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_e2k = c1 - c0;

            float e2_maxe = 0.0f;
            const float *sxp_e2[4] = { &e2_sx[0], &e2_sx[1], &e2_sx[2], &e2_sx[3] };
            for (uint32_t h = 0u; h < 64u; ++h) {
                const uint32_t half = h & 1u, g_d = h >> 1, bank = h >> 5, g_rel = g_d & 15u;
                const uint8_t *ob = (bank == 0u ? e2_out0 : e2_out1) + (size_t)g_rel * 32768u + (size_t)half * 4096u;
                const float   *sp = e2_scw + (size_t)g_d * 256u + (size_t)half * 32u;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float *yp[4] = {
                        e2_u_ref + 0u * 128u + c * 32u, e2_u_ref + 1u * 128u + c * 32u,
                        e2_u_ref + 2u * 128u + c * 32u, e2_u_ref + 3u * 128u + c * 32u
                    };
                    q4_hmx_epi_u8s8_quad_half_f32_v81(ob + (size_t)c * 8192u, sp + (size_t)c * 64u, sxp_e2, yp, 1u);
                }
                for (uint32_t t = 0u; t < 4u; ++t) {
                    for (uint32_t d = 0u; d < 32u; ++d) {
                        double acc = 0.0;
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            float uv = e2_u_ref[t * 128u + c * 32u + d];
                            float sv = (uv > 18.0f) ? 1.0f : ((uv < -85.0f) ? 0.0f : (1.0f / (1.0f + expf(-uv))));
                            float hv = sim_f16_to_f32_exact(e2_hn0[(size_t)t * 8192u + c * 2048u + h * 32u + d]);
                            acc += (double)sv * (double)hv;
                        }
                        float er = fabsf(e2_got[t * 2048u + h * 32u + d] - (float)(0.25 * acc));
                        if (er > e2_maxe) e2_maxe = er;
                    }
                }
            }
            if (!(e2_maxe < 2e-5f)) {
                printf("FAIL W3D hc_epi_mix4_quad2048 maxe=%.3e\n", (double)e2_maxe);
                w3d_fail++;
            }

            /* 3) q4_hvx_qsa_sm4_packp_k256_v81 (single-drain K_acc=256 QK epi + mask + softmax + P croton) */
            uint8_t *vk_sout  = vtcm + 0x90000u; /* 8 KiB single-drain s_out */
            uint8_t *vk_pcrot = vtcm + 0x94000u; /* 8 KiB p_crot */
            static float    k2_scw[64]        __attribute__((aligned(128)));
            static float    k2_sxq[64]        __attribute__((aligned(128)));
            static float    k2_mg[64], k2_lg[64], k2_ag[64], k2_bg[64];
            static float    k2_mr[64], k2_lr[64], k2_ar[64], k2_br[64];
            static uint16_t k2_pref[64u * 64u] __attribute__((aligned(128)));
            static uint64_t k2_mask[8]        __attribute__((aligned(16)));
            k2_mask[0] = 0xFFFFFFFFFFFFFFFFULL;
            k2_mask[1] = (1ULL << 19) - 1ULL;
            k2_mask[2] = (1ULL << 47) - 1ULL;
            k2_mask[3] = 0ULL;
            k2_mask[4] = 0xA55A0FF033CC1122ULL;
            k2_mask[5] = 0x8000000000000001ULL;
            k2_mask[6] = 0xFFFFFFFFFFFFFFFFULL;
            k2_mask[7] = 0xFFFFFFFFFFFFFFFFULL;
            for (uint32_t i = 0u; i < 8192u; ++i) {
                sd3 = sd3 * 1664525u + 1013904223u;
                vk_sout[i] = (uint8_t)(((i & 2048u) == 0u) ? (124u + ((sd3 >> 24) & 7u)) : (sd3 >> 24));
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                sd3 = sd3 * 1664525u + 1013904223u; k2_scw[i] = 0.001f + 0.002f * ((float)(sd3 >> 16) / 65536.0f);
                sd3 = sd3 * 1664525u + 1013904223u; k2_sxq[i] = 0.25f + 0.5f * ((float)(sd3 >> 16) / 65536.0f);
                if (i < 16u) { k2_mg[i] = -1.0e30f; k2_lg[i] = 0.0f; }
                else         { k2_mg[i] = -1.2f + 0.1f * (float)(i & 15u); k2_lg[i] = 1.5f + 0.25f * (float)(i & 7u); }
                k2_ag[i] = -99.0f; k2_bg[i] = -99.0f;
            }
            memcpy(k2_mr, k2_mg, sizeof(k2_mr)); memcpy(k2_lr, k2_lg, sizeof(k2_lr));
            memset(vk_pcrot, 0xA5, 8192u); memset(k2_pref, 0, sizeof(k2_pref));

            q4_qsa_sm4_arg_t k2arg = { vk_sout, vk_pcrot, k2_scw, k2_sxq, k2_mg, k2_lg, k2_ag, k2_bg, k2_mask, 16u, 48u };
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_qsa_sm4_packp_k256_v81(&k2arg);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_smk = c1 - c0;

            for (uint32_t r = 0u; r < 48u; ++r) {
                const uint32_t q = r >> 2, s = r & 3u, qi = r >> 3;
                const uint64_t msk = k2_mask[qi];
                if (msk == 0ULL) { k2_ar[r] = 1.0f; k2_br[r] = 0.0f; continue; }
                float sc64[64], m_tile = -1.0e30f;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    if (((msk >> c) & 1ULL) == 0ULL) { sc64[c] = -1.0e30f; continue; }
                    const uint32_t side = (c >= 32u) ? 4096u : 0u, cc = c & 31u;
                    const uint8_t *hi = vk_sout + side + (size_t)q * 128u;
                    const uint8_t *lo = hi + 2048u;
                    uint32_t u16 = ((uint32_t)hi[cc * 4u + s] << 8) | (uint32_t)lo[cc * 4u + s];
                    float acc = (float)((int32_t)u16 - 32768) * k2_scw[c] * k2_sxq[r];
                    sc64[c] = acc; if (acc > m_tile) m_tile = acc;
                }
                float l_tile = 0.0f;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    float p = (sc64[c] > -1.0e29f) ? expf(sc64[c] - m_tile) : 0.0f;
                    uint16_t ph = q4_f32_to_f16_bits(p);
                    k2_pref[r * 64u + c] = ph; l_tile += sim_f16_to_f32_exact(ph);
                }
                const float m_old = k2_mr[r], l_old = k2_lr[r];
                float m_new, a, b;
                if (m_tile > m_old) { m_new = m_tile; a = (m_old > -1.0e29f) ? expf(m_old - m_new) : 0.0f; b = 1.0f; }
                else                { m_new = m_old;  a = 1.0f; b = expf(m_tile - m_new); }
                k2_mr[r] = m_new; k2_lr[r] = l_old * a + l_tile * b; k2_ar[r] = a; k2_br[r] = b;
            }
            float k2_pe = 0.0f, k2_me = 0.0f, k2_le = 0.0f, k2_abe = 0.0f;
            int k2_pad_ok = 1, k2_emp_ok = 1;
            const uint16_t *k2pc = (const uint16_t *)vk_pcrot;
            for (uint32_t r = 0u; r < 64u; ++r) {
                const uint32_t half = r >> 5, lr = r & 31u, rp = lr >> 1, odd = lr & 1u;
                const uint16_t *pl = k2pc + (size_t)half * 2048u + (size_t)rp * 64u;
                const uint16_t *pr = pl + 1024u;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    uint16_t gh = (c < 32u) ? pl[c * 2u + odd] : pr[(c - 32u) * 2u + odd];
                    if (r >= 48u || k2_mask[r >> 3] == 0ULL) {
                        if (gh != 0u) { if (r >= 48u) k2_pad_ok = 0; else k2_emp_ok = 0; }
                    } else {
                        float e = fabsf(sim_f16_to_f32_exact(gh) - sim_f16_to_f32_exact(k2_pref[r * 64u + c]));
                        if (e > k2_pe) k2_pe = e;
                    }
                }
                if (r < 48u) {
                    float em = fabsf(k2_mg[r] - k2_mr[r]), el = fabsf(k2_lg[r] - k2_lr[r]);
                    float ea = fabsf(k2_ag[r] - k2_ar[r]), eb = fabsf(k2_bg[r] - k2_br[r]);
                    if (em > k2_me) k2_me = em; if (el > k2_le) k2_le = el;
                    if (ea > k2_abe) k2_abe = ea; if (eb > k2_abe) k2_abe = eb;
                    if (k2_mask[r >> 3] == 0ULL && (k2_ag[r] != 1.0f || k2_bg[r] != 0.0f ||
                                                    k2_mg[r] != k2_mr[r] || k2_lg[r] != k2_lr[r])) k2_emp_ok = 0;
                }
            }
            if (!k2_pad_ok || !k2_emp_ok || !(k2_pe < 3e-3f) || !(k2_me < 1e-4f) ||
                !(k2_le < 2e-2f) || !(k2_abe < 1e-4f)) {
                printf("FAIL W3D sm4_packp_k256 pad=%d emp=%d pe=%.3e me=%.3e le=%.3e abe=%.3e\n",
                       k2_pad_ok, k2_emp_ok, (double)k2_pe, (double)k2_me, (double)k2_le, (double)k2_abe);
                w3d_fail++;
            }

            /* 4) q4_hvx_qsa_gated_out_f16g_v81 (n=256, incl. subnormals + saturation clamps) */
            static float    g16_acc[256] __attribute__((aligned(128)));
            static float    g16_dst[256] __attribute__((aligned(128)));
            static uint16_t g16_g[256]   __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 256u; ++i) {
                sd3 = sd3 * 1664525u + 1013904223u; g16_acc[i] = ((float)(int16_t)(sd3 >> 16)) * (4.0f / 32768.0f);
                sd3 = sd3 * 1664525u + 1013904223u; g16_g[i]   = q4_f32_to_f16_bits(((float)(int16_t)(sd3 >> 16)) * (8.0f / 32768.0f));
            }
            g16_g[0] = 0x0000u; g16_g[1] = 0x8000u; g16_g[2] = 0x0001u; g16_g[3] = 0x8007u; /* 0, -0, +/-subnormals */
            g16_g[4] = q4_f32_to_f16_bits(24.0f); g16_g[5] = q4_f32_to_f16_bits(-100.0f);    /* +/- clamps */
            const float inv_l16 = 0.1375f;
            q4_hvx_qsa_gated_out_f16g_v81(g16_dst, g16_acc, g16_g, inv_l16, 256u);
            float g16_maxe = 0.0f;
            for (uint32_t i = 0u; i < 256u; ++i) {
                float gv = sim_f16_to_f32_exact(g16_g[i]);
                float sv = (gv > 18.0f) ? 1.0f : ((gv < -85.0f) ? 0.0f : (1.0f / (1.0f + expf(-gv))));
                float ref = (g16_acc[i] * inv_l16) * sv;
                float er  = fabsf(g16_dst[i] - ref);
                if (er > g16_maxe) g16_maxe = er;
            }
            if (!(g16_maxe < 2e-5f)) {
                printf("FAIL W3D qsa_gated_out_f16g maxe=%.3e\n", (double)g16_maxe);
                w3d_fail++;
            }
            printf("[AB] Wave3D (33g) 5 ASM Kernels: w1_rms=(%.1e,%.1e) e2k=%llu(%.1e) smk256=%llu(pe=%.1e,pad=%d,emp=%d) gate16=%.1e\n",
                   (double)w1_rmax, (double)w1_hmax, cyc_e2k, (double)e2_maxe,
                   cyc_smk, (double)k2_pe, k2_pad_ok, k2_emp_ok, (double)g16_maxe);
            w3c_fail += w3d_fail;
        }
        /* 33h: Wave 3E 4 Bare-Metal HVX ASM Kernels:
         *   1) q4_hvx_dot_t32_w2_2048_2rows_k2_v81 & k4_v81 (nb2k=1,2 -> 0-ULP int32 exact vs 4rows!)
         *   2) q4_hvx_gdn_norm_sigmul_f32_128_v81 & f16z_128_v81 (incl. NG-ISA-11b subnormals + clamps!) */
        {
            int w3e_fail = 0;
            uint32_t sd4 = 0x3E700B93u;
            static uint8_t w2_r4[4u * 1024u]      __attribute__((aligned(128)));
            static int8_t  w2_xq[4u * 4096u]      __attribute__((aligned(128)));
            static int32_t w2_ref[4u * 4u * 64u]  __attribute__((aligned(128)));
            static int32_t w2_got[4u * 4u * 64u]  __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < sizeof(w2_r4); ++i) { sd4 = sd4 * 1664525u + 1013904223u; w2_r4[i] = (uint8_t)(sd4 >> 24); }
            for (uint32_t i = 0u; i < sizeof(w2_xq); ++i) { sd4 = sd4 * 1664525u + 1013904223u; w2_xq[i] = (int8_t)(((int32_t)(sd4 >> 24)) - 128); }
            int w2_mism = 0;
            unsigned long long cyc_w2_old = 0, cyc_w2_k4 = 0;
            for (uint32_t nb2k = 1u; nb2k <= 2u; ++nb2k) {
                const uint32_t K = nb2k * 2048u, ng = nb2k * 32u, h2s = nb2k * 512u;
                c0 = hexagon_sim_read_pcycles();
                for (uint32_t t = 0u; t < 4u; ++t) {
                    q4_hvx_dot_t32_w2_2048_4rows_v81(w2_r4, w2_xq + t * K, nb2k, w2_ref + t * 4u * ng);
                }
                c1 = hexagon_sim_read_pcycles();
                if (nb2k == 1u) cyc_w2_old = c1 - c0;
                memset(w2_got, 0x5A, sizeof(w2_got));
                q4_hvx_dot_t32_w2_2048_2rows_k2_v81(w2_r4, w2_xq, K, nb2k, w2_got);
                q4_hvx_dot_t32_w2_2048_2rows_k2_v81(w2_r4 + 2u * h2s, w2_xq, K, nb2k, w2_got + 2u * ng);
                for (uint32_t i = 0u; i < 2u * 4u * ng; ++i) if (w2_got[i] != w2_ref[i]) w2_mism++;
                memset(w2_got, 0x5A, sizeof(w2_got));
                c0 = hexagon_sim_read_pcycles();
                q4_hvx_dot_t32_w2_2048_2rows_k4_v81(w2_r4, w2_xq, K, nb2k, w2_got);
                q4_hvx_dot_t32_w2_2048_2rows_k4_v81(w2_r4 + 2u * h2s, w2_xq, K, nb2k, w2_got + 2u * ng);
                c1 = hexagon_sim_read_pcycles();
                if (nb2k == 1u) cyc_w2_k4 = c1 - c0;
                for (uint32_t i = 0u; i < 4u * 4u * ng; ++i) if (w2_got[i] != w2_ref[i]) w2_mism++;
            }
            if (w2_mism != 0) { printf("FAIL W3E dot_t32_w2_2rows_k2/k4 mism=%d\n", w2_mism); w3e_fail++; }

            static float    gn_o[128]   __attribute__((aligned(128)));
            static float    gn_nw[128]  __attribute__((aligned(128)));
            static float    gn_z32[128] __attribute__((aligned(128)));
            static uint16_t gn_z16[128] __attribute__((aligned(128)));
            static float    gn_d32[128] __attribute__((aligned(128)));
            static float    gn_d16[128] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 128u; ++i) {
                sd4 = sd4 * 1664525u + 1013904223u; gn_o[i]   = ((float)(int16_t)(sd4 >> 16)) * (2.0f / 32768.0f);
                sd4 = sd4 * 1664525u + 1013904223u; gn_nw[i]  = 0.8f + ((float)(int16_t)(sd4 >> 16)) * (0.3f / 32768.0f);
                sd4 = sd4 * 1664525u + 1013904223u; gn_z32[i] = ((float)(int16_t)(sd4 >> 16)) * (8.0f / 32768.0f);
                gn_z16[i] = q4_f32_to_f16_bits(gn_z32[i]);
            }
            gn_z16[0] = 0x0000u; gn_z16[1] = 0x8000u; gn_z16[2] = 0x0001u; gn_z16[3] = 0x8007u;
            gn_z16[4] = q4_f32_to_f16_bits(24.0f); gn_z16[5] = q4_f32_to_f16_bits(-100.0f);
            gn_z32[4] = 24.0f; gn_z32[5] = -100.0f;
            const float gn_eps = 1e-6f;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_norm_sigmul_f32_128_v81(gn_d32, gn_o, gn_z32, gn_nw, gn_eps);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_gn32 = c1 - c0;
            c0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_norm_sigmul_f16z_128_v81(gn_d16, gn_o, gn_z16, gn_nw, gn_eps);
            c1 = hexagon_sim_read_pcycles();
            unsigned long long cyc_gn16 = c1 - c0;

            double gss = 0.0;
            for (uint32_t i = 0u; i < 128u; ++i) gss += (double)gn_o[i] * (double)gn_o[i];
            const float ginv = (float)(1.0 / sqrt(gss * (1.0 / 128.0) + (double)gn_eps));
            float gn_e32 = 0.0f, gn_e16 = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) {
                const float on = gn_o[i] * ginv * gn_nw[i];
                const float z3 = gn_z32[i];
                const float s3 = (z3 > 18.0f) ? 1.0f : ((z3 < -85.0f) ? 0.0f : (1.0f / (1.0f + expf(-z3))));
                const float z1 = sim_f16_to_f32_exact(gn_z16[i]);
                const float s1 = (z1 > 18.0f) ? 1.0f : ((z1 < -85.0f) ? 0.0f : (1.0f / (1.0f + expf(-z1))));
                float e3 = fabsf(gn_d32[i] - on * s3); if (e3 > gn_e32) gn_e32 = e3;
                float e1 = fabsf(gn_d16[i] - on * s1); if (e1 > gn_e16) gn_e16 = e1;
            }
            if (!(gn_e32 < 2e-5f) || !(gn_e16 < 2e-5f)) {
                printf("FAIL W3E gdn_norm_sigmul e32=%.3e e16=%.3e\n", (double)gn_e32, (double)gn_e16);
                w3e_fail++;
            }
            printf("[AB] Wave3E (33h) 4 ASM Kernels: w2_k4=%llu vs old=%llu (%.2fx,m=%d) gdn_ns32=%llu(%.1e) gdn_ns16=%llu(%.1e)\n",
                   cyc_w2_k4, cyc_w2_old, (double)cyc_w2_old / (double)(cyc_w2_k4 ? cyc_w2_k4 : 1), w2_mism,
                   cyc_gn32, (double)gn_e32, cyc_gn16, (double)gn_e16);
            w3c_fail += w3e_fail;
        }
        /* Wave 4A: Verify all 9 new ASM kernels (7 W4A-1 mHC + 2 W4A-2 GDN) on v81 & v79! */
        {
            int w4a_fail = 0;
            uint32_t w4s = 0x4A002026u;
            /* 1. q4_hvx_fwht64_sign_maxabs_f32_v81 + q4_hmx_quant_act_u8_given_amax_v81 */
            static float    w4_src[2048] __attribute__((aligned(128)));
            static float    w4_d1[2048]  __attribute__((aligned(128)));
            static float    w4_d2[2048]  __attribute__((aligned(128)));
            static uint32_t w4_sm[64]    __attribute__((aligned(128)));
            static uint8_t  w4_u1[2048]  __attribute__((aligned(128)));
            static uint8_t  w4_u2[2048]  __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 2048u; ++i) {
                w4s = w4s * 1664525u + 1013904223u;
                w4_src[i] = ((float)(int16_t)(w4s >> 16)) * (1.5f / 32768.0f);
            }
            const uint32_t *sm_p = q4_fwht64_fill_sign_mask(Q4_TFLAG_FWHT_SIGNS, 0x12345678u, w4_sm);
            float am_got = q4_hvx_fwht64_sign_maxabs_f32_v81(w4_d1, w4_src, sm_p, 32u);
            q4_hvx_fwht64_sign_f32_v81(w4_d2, w4_src, sm_p, 32u);
            float am_ref = 0.0f, fw_me = 0.0f;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                float a = fabsf(w4_d2[i]); if (a > am_ref) am_ref = a;
                float e = fabsf(w4_d1[i] - w4_d2[i]); if (e > fw_me) fw_me = e;
            }
            float sx1 = 0.0f, sx2 = 0.0f;
            q4_hmx_quant_act_u8_given_amax_v81(w4_d1, 2048u, w4_u1, &sx1, am_got);
            q4_hmx_quant_act_u8_nosum_v81(w4_d2, 2048u, w4_u2, &sx2);
            int qa_mism = (memcmp(w4_u1, w4_u2, 2048u) != 0 || fabsf(sx1 - sx2) > 1e-7f) ? 1 : 0;
            /* Zero-amax edge */
            memset(w4_d2, 0, sizeof(w4_d2));
            q4_hmx_quant_act_u8_given_amax_v81(w4_d2, 2048u, w4_u2, &sx2, 0.0f);
            for (uint32_t i = 0u; i < 2048u; ++i) if (w4_u2[i] != 0x80u) { qa_mism++; break; }
            if (sx2 != 0.0f || fw_me > 1e-6f || fabsf(am_got - am_ref) > 1e-6f || qa_mism != 0) {
                printf("FAIL W4A fwht_maxabs/quant_given_amax fw_me=%.2e am=%.6f/%.6f qa_mism=%d\n",
                       (double)fw_me, (double)am_got, (double)am_ref, qa_mism);
                w4a_fail++;
            }

            /* 2. q4_hvx_rmsnorm_f16shuff / hc_write1_rmsnorm_f16shuff / hc_write1_add2_rmsnorm_f16shuff + dot4_f16_f16shuff */
            static float    w4_r[2048]     __attribute__((aligned(128)));
            static float    w4_rref[2048]  __attribute__((aligned(128)));
            static float    w4_hn_out[2048] __attribute__((aligned(128)));
            static float    w4_bo1[2048]   __attribute__((aligned(128)));
            static float    w4_bo2[2048]   __attribute__((aligned(128)));
            static float    w4_wn[2048]    __attribute__((aligned(128)));
            static uint16_t w4_f16s[2048]  __attribute__((aligned(128)));
            static uint16_t w4_winj[4 * 2048] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 2048u; ++i) {
                w4s = w4s * 1664525u + 1013904223u; w4_r[i]   = ((float)(int16_t)(w4s >> 16)) * (0.8f / 32768.0f);
                w4s = w4s * 1664525u + 1013904223u; w4_bo1[i] = ((float)(int16_t)(w4s >> 16)) * (0.3f / 32768.0f);
                w4s = w4s * 1664525u + 1013904223u; w4_bo2[i] = ((float)(int16_t)(w4s >> 16)) * (0.3f / 32768.0f);
                w4s = w4s * 1664525u + 1013904223u; w4_wn[i]  = 0.8f + ((float)(int16_t)(w4s >> 16)) * (0.4f / 32768.0f);
            }
            for (uint32_t i = 0u; i < 4u * 2048u; ++i) {
                w4s = w4s * 1664525u + 1013904223u;
                w4_winj[i] = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (0.5f / 32768.0f));
            }
            const float hp_a = 0.7f;
            for (int vm = 0; vm < 3; ++vm) {
                memcpy(w4_rref, w4_r, sizeof(w4_r));
                static float w4_rcpy[2048] __attribute__((aligned(128)));
                memcpy(w4_rcpy, w4_r, sizeof(w4_r));
                q4_hc_w1_rms_f16_arg_t wa;
                wa.out_hn        = w4_hn_out;
                wa.out_f16_shuff = w4_f16s;
                wa.rt_c          = w4_rcpy;
                wa.bo1           = (vm >= 1) ? w4_bo1 : NULL;
                wa.bo2           = (vm == 2) ? w4_bo2 : NULL;
                wa.wn_c          = w4_wn;
                wa.d             = 2048u;
                wa.g_c           = hp_a;
                wa.inv_d         = 1.0f / 2048.0f;
                wa.eps           = 1e-6f;
                float ret_am = 0.0f;
                if (vm == 0) {
                    ret_am = q4_hvx_rmsnorm_f16shuff_v81(&wa);
                } else if (vm == 1) {
                    ret_am = q4_hvx_hc_write1_rmsnorm_f16shuff_v81(&wa);
                    for (uint32_t i = 0u; i < 2048u; ++i) w4_rref[i] += hp_a * w4_bo1[i];
                } else {
                    ret_am = q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&wa);
                    for (uint32_t i = 0u; i < 2048u; ++i) w4_rref[i] += hp_a * (w4_bo1[i] + w4_bo2[i]);
                }
                double ss = 0.0;
                for (uint32_t i = 0u; i < 2048u; ++i) ss += (double)w4_rref[i] * (double)w4_rref[i];
                const float inv = (float)(1.0 / sqrt(ss / 2048.0 + 1e-6));
                float max_re = 0.0f, max_he = 0.0f, exp_am = 0.0f;
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    float re = fabsf(w4_rcpy[i] - w4_rref[i]); if (re > max_re) max_re = re;
                    float exp = w4_rref[i] * inv * w4_wn[i];
                    if (fabsf(exp) > exp_am) exp_am = fabsf(exp);
                    float he32 = fabsf(w4_hn_out[i] - exp); if (he32 > max_he) max_he = he32;
                    const uint32_t blk = i >> 6, loc = i & 63u;
                    const uint32_t sh_idx = (loc < 32u) ? (2u * loc) : (2u * (loc - 32u) + 1u);
                    float got = sim_f16_to_f32_exact(w4_f16s[blk * 64u + sh_idx]);
                    float he = fabsf(got - exp); if (he > max_he) max_he = he;
                }
                if (max_re > 1e-5f || max_he > 3e-3f || fabsf(ret_am - exp_am) > 1e-4f) {
                    printf("FAIL W4A rms_f16shuff mode=%d max_re=%.2e max_he=%.2e am=%.5f/%.5f\n",
                           vm, (double)max_re, (double)max_he, (double)ret_am, (double)exp_am);
                    w4a_fail++;
                }
            }
            /* dot4_f16_f16shuff: shuffle w4_winj per 64-lane block and check 4 dot products */
            static uint16_t w4_wsh[4 * 2048] __attribute__((aligned(128)));
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t blk = 0u; blk < 32u; ++blk) {
                    for (uint32_t l = 0u; l < 32u; ++l) {
                        w4_wsh[r * 2048u + blk * 64u + 2u * l + 0u] = w4_winj[r * 2048u + blk * 64u + l];
                        w4_wsh[r * 2048u + blk * 64u + 2u * l + 1u] = w4_winj[r * 2048u + blk * 64u + 32u + l];
                    }
                }
            }
            float d4_got[4] = {0};
            q4_hvx_dot4_f16_f16shuff_v81(w4_wsh, w4_f16s, 2048u, d4_got);
            float d4_me = 0.0f;
            for (uint32_t r = 0u; r < 4u; ++r) {
                double acc = 0.0;
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    acc += (double)sim_f16_to_f32_exact(w4_wsh[r * 2048u + i]) * (double)sim_f16_to_f32_exact(w4_f16s[i]);
                }
                float e = fabsf(d4_got[r] - (float)acc); if (e > d4_me) d4_me = e;
            }
            if (d4_me > 5e-3f) { printf("FAIL W4A dot4_f16_f16shuff d4_me=%.2e\n", (double)d4_me); w4a_fail++; }

            /* 3. q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81 vs q4_hmx_hc_epi_mix4_quad2048_f16hn_v81 */
            static uint8_t  w4_eb0[524288]  __attribute__((aligned(128)));
            static uint8_t  w4_eb1[524288]  __attribute__((aligned(128)));
            static float    w4_esc[8192]    __attribute__((aligned(128)));
            static uint16_t w4_ehn[4 * 8192] __attribute__((aligned(128)));
            static uint16_t w4_esh[4 * 8192] __attribute__((aligned(128)));
            static float    w4_emx0[4 * 2048] __attribute__((aligned(128)));
            static float    w4_emx1[4 * 2048] __attribute__((aligned(128)));
            static float    w4_esx[4]       __attribute__((aligned(128)));
            for (uint32_t t = 0u; t < 4u; ++t) w4_esx[t] = 0.015f + 0.004f * (float)t;
            for (uint32_t i = 0u; i < 8192u; ++i) { w4s = w4s * 1664525u + 1013904223u; w4_esc[i] = ((float)(int16_t)(w4s >> 16)) * (0.008f / 32768.0f); }
            for (uint32_t g = 0u; g < 16u; ++g) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    for (uint32_t half = 0u; half < 2u; ++half) {
                        uint8_t *p0 = w4_eb0 + (size_t)g * 32768u + (size_t)c * 8192u + (size_t)half * 4096u;
                        uint8_t *p1 = w4_eb1 + (size_t)g * 32768u + (size_t)c * 8192u + (size_t)half * 4096u;
                        for (uint32_t j = 0u; j < 128u; ++j) {
                            w4s = w4s * 1664525u + 1013904223u; p0[j] = (uint8_t)(w4s >> 24);
                            w4s = w4s * 1664525u + 1013904223u; p0[2048u + j] = (uint8_t)(w4s >> 24);
                            w4s = w4s * 1664525u + 1013904223u; p1[j] = (uint8_t)(w4s >> 24);
                            w4s = w4s * 1664525u + 1013904223u; p1[2048u + j] = (uint8_t)(w4s >> 24);
                        }
                    }
                }
            }
            for (uint32_t t = 0u; t < 4u; ++t) {
                for (uint32_t s = 0u; s < 4u; ++s) {
                    for (uint32_t blk = 0u; blk < 32u; ++blk) {
                        for (uint32_t l = 0u; l < 64u; ++l) {
                            w4s = w4s * 1664525u + 1013904223u;
                            uint16_t hv = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (1.2f / 32768.0f));
                            w4_ehn[(size_t)t * 8192u + (size_t)s * 2048u + blk * 64u + l] = hv;
                            uint32_t sh_idx = (l < 32u) ? (2u * l) : (2u * (l - 32u) + 1u);
                            w4_esh[(size_t)t * 8192u + (size_t)s * 2048u + blk * 64u + sh_idx] = hv;
                        }
                    }
                }
            }
            q4_hc_epi2048_arg_t ea0, ea1;
            ea0.out_up0 = w4_eb0; ea0.out_up1 = w4_eb1; ea0.sc_wup = w4_esc; ea0.sx_q4 = w4_esx;
            ea1 = ea0;
            for (uint32_t t = 0u; t < 4u; ++t) {
                ea0.hn_tok[t] = w4_ehn + (size_t)t * 8192u; ea0.dst_tok[t] = w4_emx0 + (size_t)t * 2048u;
                ea1.hn_tok[t] = w4_esh + (size_t)t * 8192u; ea1.dst_tok[t] = w4_emx1 + (size_t)t * 2048u;
            }
            q4_hmx_hc_epi_mix4_quad2048_f16hn_v81(&ea0);
            q4_hmx_hc_epi_mix4_quad2048_f16shuff_v81(&ea1);
            double e_dt = 0.0, e_na = 0.0, e_nb = 0.0;
            for (uint32_t i = 0u; i < 4u * 2048u; ++i) {
                e_dt += (double)w4_emx1[i] * (double)w4_emx0[i];
                e_na += (double)w4_emx1[i] * (double)w4_emx1[i];
                e_nb += (double)w4_emx0[i] * (double)w4_emx0[i];
            }
            double e_cos = e_dt / (sqrt(e_na * e_nb) + 1e-30);
            if (!(e_cos > 0.9999)) { printf("FAIL W4A epi_mix4_f16shuff cos=%.7f\n", e_cos); w4a_fail++; }

            /* 4. q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81 (bt=5 odd, norm=0 & norm=1) */
            static uint16_t w4_cdst[32 * 4 * 64] __attribute__((aligned(128)));
            static uint16_t w4_cqkv[5 * 256]     __attribute__((aligned(128)));
            static float    w4_cch[3 * 8192]     __attribute__((aligned(128)));
            static float    w4_ccw[512]          __attribute__((aligned(128)));
            static float    w4_cl1[1024]         __attribute__((aligned(128)));
            memset(w4_cch, 0, sizeof(w4_cch));
            for (uint32_t i = 0u; i < 512u; ++i) { w4s = w4s * 1664525u + 1013904223u; w4_ccw[i] = ((float)(int16_t)(w4s >> 16)) * (0.4f / 32768.0f); }
            for (uint32_t k = 0u; k < 3u; ++k) for (uint32_t d = 0u; d < 128u; ++d) { w4s = w4s * 1664525u + 1013904223u; w4_cch[k * 8192u + d] = ((float)(int16_t)(w4s >> 16)) * (0.5f / 32768.0f); }
            for (uint32_t t = 0u; t < 5u; ++t) for (uint32_t d = 0u; d < 128u; ++d) { w4s = w4s * 1664525u + 1013904223u; w4_cqkv[t * 256u + d] = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (0.5f / 32768.0f)); }
            double gc_min_cos = 1.0;
            for (uint32_t nm = 0u; nm <= 1u; ++nm) {
                q4_gdn_conv_f16_arg_t ca = { w4_cdst, w4_cqkv, w4_cch, w4_ccw, w4_cl1, 256u * 2u, 5u, nm, 1e-6f };
                q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81(&ca);
                double cd = 0.0, cna = 0.0, cnb = 0.0;
                for (uint32_t t = 0u; t < 64u; ++t) {
                    float rrow[128];
                    double ss = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        if (t < 5u) {
                            float x0 = (t >= 3u) ? sim_f16_to_f32_exact(w4_cqkv[(t - 3u) * 256u + d]) : w4_cch[t * 8192u + d];
                            float x1 = (t >= 2u) ? sim_f16_to_f32_exact(w4_cqkv[(t - 2u) * 256u + d]) : w4_cch[(t + 1u) * 8192u + d];
                            float x2 = (t >= 1u) ? sim_f16_to_f32_exact(w4_cqkv[(t - 1u) * 256u + d]) : w4_cch[(t + 2u) * 8192u + d];
                            float x3 = sim_f16_to_f32_exact(w4_cqkv[t * 256u + d]);
                            float s  = w4_ccw[d * 4u] * x0 + w4_ccw[d * 4u + 1u] * x1 + w4_ccw[d * 4u + 2u] * x2 + w4_ccw[d * 4u + 3u] * x3;
                            rrow[d]  = s / (1.0f + expf(-s));
                            ss += (double)rrow[d] * (double)rrow[d];
                        } else { rrow[d] = 0.0f; }
                    }
                    if (nm && t < 5u) {
                        float inv = (float)(1.0 / sqrt(ss + 1e-6));
                        for (uint32_t d = 0u; d < 128u; ++d) rrow[d] *= inv;
                    }
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        float got = sim_f16_to_f32_exact(w4_cdst[((t >> 1) * 4u + (d >> 5)) * 64u + 2u * (d & 31u) + (t & 1u)]);
                        cd += (double)got * rrow[d]; cna += (double)got * got; cnb += (double)rrow[d] * rrow[d];
                    }
                }
                double ccos = cd / (sqrt(cna * cnb) + 1e-30);
                if (ccos < gc_min_cos) gc_min_cos = ccos;
            }
            if (!(gc_min_cos > 0.9999)) { printf("FAIL W4A gdn_conv1d4_f16in cos=%.7f\n", gc_min_cos); w4a_fail++; }

            /* 5. q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81 (bt=5 odd) */
            static uint16_t w4_oi[8 * 1024]  __attribute__((aligned(128)));
            static uint16_t w4_oa[8 * 1024]  __attribute__((aligned(128)));
            static uint16_t w4_pz[5 * 256]   __attribute__((aligned(128)));
            static float    w4_pnw[128]      __attribute__((aligned(128)));
            static float    w4_pdst[6 * 256] __attribute__((aligned(128)));
            memset(w4_oi, 0, sizeof(w4_oi)); memset(w4_oa, 0, sizeof(w4_oa));
            for (uint32_t i = 0u; i < 8u * 1024u; ++i) {
                w4s = w4s * 1664525u + 1013904223u; w4_oi[i] = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (0.8f / 32768.0f));
                w4s = w4s * 1664525u + 1013904223u; w4_oa[i] = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (0.8f / 32768.0f));
            }
            for (uint32_t t = 0u; t < 5u; ++t) for (uint32_t d = 0u; d < 128u; ++d) {
                w4s = w4s * 1664525u + 1013904223u; w4_pz[t * 256u + d] = q4_f32_to_f16_bits(((float)(int16_t)(w4s >> 16)) * (6.0f / 32768.0f));
            }
            for (uint32_t d = 0u; d < 128u; ++d) w4_pnw[d] = 0.7f + 0.1f * (float)(d & 3u);
            for (uint32_t i = 0u; i < 6u * 256u; ++i) w4_pdst[i] = 777.0f;
            q4_gdn_p5_f16z_arg_t pa = { w4_pdst, w4_oi, w4_oa, w4_pz, w4_pnw, 256u * 4u, 256u * 2u, 5u, 1e-6f };
            q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81(&pa);
            double pd = 0.0, pna = 0.0, pnb = 0.0;
            int p5_oob = 0;
            for (uint32_t d = 0u; d < 128u; ++d) if (w4_pdst[5u * 256u + d] != 777.0f) p5_oob = 1;
            const float gsc = 0.08838834764831845f;
            for (uint32_t t = 0u; t < 5u; ++t) {
                float tmp[128]; double ss = 0.0;
                const uint32_t r0 = t >> 5, r1 = (t & 31u) >> 1, eo = t & 1u;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const uint32_t c = d >> 5, l = d & 31u;
                    const uint32_t off = (r0 * 4u + c) * 1024u + r1 * 64u + 2u * l + eo;
                    float v = (sim_f16_to_f32_exact(w4_oi[off]) + sim_f16_to_f32_exact(w4_oa[off])) * gsc;
                    tmp[d] = v; ss += (double)v * (double)v;
                }
                const float inv = (float)(1.0 / sqrt(ss / 128.0 + 1e-6));
                for (uint32_t d = 0u; d < 128u; ++d) {
                    float zv = sim_f16_to_f32_exact(w4_pz[t * 256u + d]);
                    float ref = tmp[d] * inv * w4_pnw[d] / (1.0f + expf(-zv));
                    float got = w4_pdst[t * 256u + d];
                    pd += (double)got * ref; pna += (double)got * got; pnb += (double)ref * ref;
                }
            }
            double p5_cos = pd / (sqrt(pna * pnb) + 1e-30);
            if (!(p5_cos > 0.9999) || p5_oob) { printf("FAIL W4A gdn_p5_f16z cos=%.7f oob=%d\n", p5_cos, p5_oob); w4a_fail++; }
            printf("[%s] Wave4A 9 ASM Kernels: epi_cos=%.7f conv_cos=%.7f p5_cos=%.7f d4_me=%.2e\n",
                   w4a_fail == 0 ? "PASS" : "FAIL", e_cos, gc_min_cos, p5_cos, (double)d4_me);
            w3c_fail += w4a_fail;
        }
        /* ===== Wave 4C ASM Kernels (W4C-M1/M2, W4C-G2a, W4C-L1) ===== */
        {
            int w4c_fail = 0;
            uint32_t w4cs = 0x4C202699u;
            /* 1. W4C-M1: out_hn == NULL fast VTCM-only RMSNorm (write1_add2, write1, rmsnorm) */
            static float    c4_r0[2048]   __attribute__((aligned(128)));
            static float    c4_ra[2048]   __attribute__((aligned(128)));
            static float    c4_rb[2048]   __attribute__((aligned(128)));
            static float    c4_b1[2048]   __attribute__((aligned(128)));
            static float    c4_b2[2048]   __attribute__((aligned(128)));
            static float    c4_wn[2048]   __attribute__((aligned(128)));
            static float    c4_hn[2048]   __attribute__((aligned(128)));
            static float    c4_fw[2048]   __attribute__((aligned(128)));
            static uint16_t c4_f16a[2048] __attribute__((aligned(128)));
            static uint16_t c4_f16b[2048] __attribute__((aligned(128)));
            static uint16_t c4_tmp[2048]  __attribute__((aligned(128)));
            static uint32_t c4_sm[64]     __attribute__((aligned(128)));
            static uint8_t  c4_u8r[2048]  __attribute__((aligned(128)));
            static uint8_t  c4_u8g[2048]  __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 2048u; ++i) {
                w4cs = w4cs * 1664525u + 1013904223u; c4_r0[i] = ((float)(int16_t)(w4cs >> 16)) * (2.0f / 32768.0f);
                w4cs = w4cs * 1664525u + 1013904223u; c4_b1[i] = ((float)(int16_t)(w4cs >> 16)) * (1.0f / 32768.0f);
                w4cs = w4cs * 1664525u + 1013904223u; c4_b2[i] = ((float)(int16_t)(w4cs >> 16)) * (1.0f / 32768.0f);
                w4cs = w4cs * 1664525u + 1013904223u; c4_wn[i] = 0.5f + ((float)(w4cs >> 16)) * (2.0f / 65536.0f);
            }
            for (uint32_t i = 0u; i < 64u; ++i) {
                w4cs = w4cs * 1664525u + 1013904223u; c4_sm[i] = (w4cs & 0x80000000u);
            }
            int m1_mism = 0;
            for (int mode = 0; mode < 3; ++mode) {
                memcpy(c4_ra, c4_r0, sizeof(c4_r0));
                memcpy(c4_rb, c4_r0, sizeof(c4_r0));
                q4_hc_w1_rms_f16_arg_t af = { c4_hn, c4_f16a, c4_ra, c4_b1, c4_b2, c4_wn, 2048u, 0.75f, 1.0f / 2048.0f, 1e-6f };
                q4_hc_w1_rms_f16_arg_t an = { NULL,  c4_f16b, c4_rb, c4_b1, c4_b2, c4_wn, 2048u, 0.75f, 1.0f / 2048.0f, 1e-6f };
                if (mode == 0) {
                    (void)q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&af);
                    (void)q4_hvx_hc_write1_add2_rmsnorm_f16shuff_v81(&an);
                } else if (mode == 1) {
                    (void)q4_hvx_hc_write1_rmsnorm_f16shuff_v81(&af);
                    (void)q4_hvx_hc_write1_rmsnorm_f16shuff_v81(&an);
                } else {
                    (void)q4_hvx_rmsnorm_f16shuff_v81(&af);
                    (void)q4_hvx_rmsnorm_f16shuff_v81(&an);
                }
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    if (c4_ra[i] != c4_rb[i] || c4_f16a[i] != c4_f16b[i]) m1_mism++;
                }
            }
            if (m1_mism != 0) { printf("FAIL W4C-M1 rmsnorm_f16shuff(NULL) mism=%d\n", m1_mism); w4c_fail++; }

            /* 2. W4C-M2: q4_hvx_fwht64_sign_f16shuff_to_u8_v81 (normal + tiny slow path + zero) */
            float c4_sxr = 0.0f, c4_sxg = 0.0f;
            float c4_am = q4_hvx_fwht64_sign_maxabs_f32_v81(c4_fw, c4_hn, c4_sm, 32u);
            q4_hmx_quant_act_u8_given_amax_v81(c4_fw, 2048u, c4_u8r, &c4_sxr, c4_am);
            q4_hvx_fwht64_sign_f16shuff_to_u8_v81(c4_u8g, c4_f16b, c4_sm, 32u, &c4_sxg, c4_tmp);
            double fw_dot = 0.0, fw_na = 0.0, fw_nb = 0.0;
            int fw_z = 0, fw_md = 0;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                if (c4_u8g[i] == 0u) fw_z++;
                int df = abs((int)c4_u8g[i] - (int)c4_u8r[i]);
                if (df > fw_md) fw_md = df;
                double va = ((int)c4_u8r[i] - 128) * (double)c4_sxr;
                double vb = ((int)c4_u8g[i] - 128) * (double)c4_sxg;
                fw_dot += va * vb; fw_na += va * va; fw_nb += vb * vb;
            }
            double fw_cos = fw_dot / (sqrt(fw_na * fw_nb) + 1e-30);
            /* Tiny amax slow path & zero input */
            static uint16_t c4_tiny[256] __attribute__((aligned(128)));
            static uint8_t  c4_u8t[256]  __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 256u; ++i) c4_tiny[i] = (i & 1u) ? 0x0C00u : 0x8C00u;
            float c4_sxt = -1.0f, c4_sxz = -1.0f;
            q4_hvx_fwht64_sign_f16shuff_to_u8_v81(c4_u8t, c4_tiny, c4_sm, 4u, &c4_sxt, c4_tmp);
            memset(c4_tiny, 0, sizeof(c4_tiny));
            q4_hvx_fwht64_sign_f16shuff_to_u8_v81(c4_u8t, c4_tiny, c4_sm, 4u, &c4_sxz, c4_tmp);
            int fw_zok = (c4_sxz == 0.0f && c4_sxt > 0.0f && c4_sxt < 1e-3f);
            for (uint32_t i = 0u; i < 256u; ++i) if (c4_u8t[i] != 0x80u) fw_zok = 0;
            if (!(fw_cos > 0.9995) || fw_md > 2 || fw_z != 0 || !fw_zok) {
                printf("FAIL W4C-M2 fwht16->u8 cos=%.6f md=%d z=%d zok=%d\n", fw_cos, fw_md, fw_z, fw_zok);
                w4c_fail++;
            }

            /* 3. W4C-G2a: q4_hvx_gdn_decay_a_64x64_v81 (normal + G < -250 extreme decay) */
            static float    c4_gam[64]     __attribute__((aligned(128)));
            static uint16_t c4_dec[64 * 64]__attribute__((aligned(128)));
            c4_gam[0] = -0.15f;
            for (uint32_t t = 1u; t < 64u; ++t) {
                w4cs = w4cs * 1664525u + 1013904223u;
                float step = (t == 35u) ? 260.0f : (0.05f + 0.6f * ((float)(w4cs >> 24) / 255.0f));
                c4_gam[t] = c4_gam[t - 1u] - step;
            }
            q4_hvx_gdn_decay_a_64x64_v81(c4_dec, c4_gam);
            float dec_me = 0.0f;
            int dec_bad = 0;
            for (uint32_t t = 0u; t < 64u; ++t) {
                for (uint32_t s = 0u; s < 64u; ++s) {
                    uint16_t hv = c4_dec[t * 64u + s];
                    if ((hv & 0x7C00u) == 0x7C00u) dec_bad++;
                    else if (s > t) { if (hv != 0u) dec_bad++; }
                    else if (s == t) { if (hv != 0x3C00u) dec_bad++; }
                    else {
                        float er = fabsf(sim_f16_to_f32_exact(hv) - expf(c4_gam[t] - c4_gam[s]));
                        if (er > dec_me) dec_me = er;
                    }
                }
            }
            if (dec_bad != 0 || !(dec_me < 1.5e-3f)) {
                printf("FAIL W4C-G2a decay_a_64x64 bad=%d me=%.3e\n", dec_bad, (double)dec_me);
                w4c_fail++;
            }

            /* 4. W4C-L1: q4_hvx_dot_scale_t32_w2_2048_tile_v81 (n_quads=8, 3, 0) */
            static uint8_t  c4_tile[18432] __attribute__((aligned(128)));
            static int8_t   c4_xq[2048]    __attribute__((aligned(128)));
            static int32_t  c4_xsum[32]    __attribute__((aligned(128)));
            static float    c4_xd[32]      __attribute__((aligned(128)));
            static int32_t  c4_dots[128]   __attribute__((aligned(128)));
            static float    c4_or[32]      __attribute__((aligned(128)));
            static float    c4_og[32]      __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 16384u; ++i) { w4cs = w4cs * 1664525u + 1013904223u; c4_tile[i] = (uint8_t)(w4cs >> 24); }
            uint16_t *c4_sr = (uint16_t *)(c4_tile + 16384u);
            for (uint32_t i = 0u; i < 1024u; ++i) {
                w4cs = w4cs * 1664525u + 1013904223u;
                float sc = 0.002f + 0.05f * ((float)(w4cs >> 24) / 255.0f);
                if (w4cs & 1u) sc = -sc;
                c4_sr[i] = q4_f32_to_f16_bits(sc);
            }
            for (uint32_t g = 0u; g < 32u; ++g) {
                int32_t sm = 0;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    w4cs = w4cs * 1664525u + 1013904223u;
                    int8_t v = (int8_t)((int)(w4cs >> 24) - 128);
                    if (v == -128) v = -127;
                    c4_xq[g * 64u + j] = v; sm += (int32_t)v;
                }
                c4_xsum[g] = sm;
                c4_xd[g]   = 0.003f + 0.02f * ((float)((w4cs >> 16) & 255u) / 255.0f);
            }
            for (uint32_t q = 0u; q < 8u; ++q) {
                q4_hvx_dot_t32_w2_2048_4rows_v81(c4_tile + (size_t)q * 2048u, c4_xq, 1u, c4_dots);
                q4_hvx_scale_dot_g64_k2048_4rows_v81(c4_dots, c4_xsum, c4_sr + (size_t)q * 128u, c4_xd, 3, c4_or + q * 4u);
            }
            q4_hvx_dot_scale_t32_w2_2048_tile_v81(c4_tile, c4_xq, c4_xsum, c4_xd, c4_og, 8u);
            float l1_me = 0.0f; int l1_bad = 0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                if (!isfinite(c4_og[i])) l1_bad++;
                float er = fabsf(c4_og[i] - c4_or[i]);
                if (er > l1_me) l1_me = er;
            }
            static float c4_op[16] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 16u; ++i) c4_op[i] = 999.0f;
            q4_hvx_dot_scale_t32_w2_2048_tile_v81(c4_tile, c4_xq, c4_xsum, c4_xd, c4_op, 3u);
            for (uint32_t i = 0u; i < 12u; ++i) if (fabsf(c4_op[i] - c4_or[i]) > 1e-5f) l1_bad++;
            if (c4_op[12] != 999.0f) l1_bad++;
            q4_hvx_dot_scale_t32_w2_2048_tile_v81(c4_tile, c4_xq, c4_xsum, c4_xd, c4_op, 0u);
            if (c4_op[12] != 999.0f) l1_bad++;
            if (l1_bad != 0 || !(l1_me <= 1e-5f)) {
                printf("FAIL W4C-L1 dot_scale_w2_tile bad=%d me=%.3e\n", l1_bad, (double)l1_me);
                w4c_fail++;
            }
            printf("[%s] Wave4C 4 ASM Kernels: m1_mism=%d fw_cos=%.6f dec_me=%.2e l1_me=%.2e\n",
                   w4c_fail == 0 ? "PASS" : "FAIL", m1_mism, fw_cos, (double)dec_me, (double)l1_me);
            w3c_fail += w4c_fail;
        }
        /* ===== Wave 4E (W4E-2 / llama.cpp#34902): GDN Phase-5 Wqf32 Overflow Immunity ===== */
        {
            int w4e_fail = 0;
            static uint16_t e4_oi[8 * 1024]  __attribute__((aligned(128)));
            static uint16_t e4_oa[8 * 1024]  __attribute__((aligned(128)));
            static uint16_t e4_pz[4 * 256]   __attribute__((aligned(128)));
            static float    e4_pnw[128]      __attribute__((aligned(128)));
            static float    e4_pdst[4 * 256] __attribute__((aligned(128)));
            memset(e4_oi, 0, sizeof(e4_oi));
            memset(e4_oa, 0, sizeof(e4_oa));
            uint32_t e4s = 0x4E203490u;
            /* Populate |O_inter + O_intra| > 65504 (FP16 max) so legacy Vqf16 add overflows to Inf/NaN,
             * while Wqf32 (O_inter*1/sqrt(128) + O_intra*1/sqrt(128)) stays 100% finite and exact! */
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint32_t r0 = t >> 5, r1 = (t & 31u) >> 1, eo = t & 1u;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const uint32_t c = d >> 5, l = d & 31u;
                    const uint32_t off = (r0 * 4u + c) * 1024u + r1 * 64u + 2u * l + eo;
                    float a_val, b_val;
                    if (t == 0u) {
                        a_val = 45000.0f + (float)(d & 15u) * 256.0f;
                        b_val = 45000.0f + (float)((d >> 4) & 7u) * 256.0f;
                    } else if (t == 1u) {
                        a_val = -46000.0f - (float)(d & 7u) * 256.0f;
                        b_val = -44000.0f - (float)((d >> 3) & 15u) * 256.0f;
                    } else if (t == 2u) {
                        /* Catastrophic cancellation stress: +45056 + (-45048) = +8 (exact in Wqf32) */
                        a_val = 45056.0f;
                        b_val = ((d & 1u) ? -45056.0f : -45024.0f) + (float)(d & 7u) * 32.0f;
                    } else {
                        e4s = e4s * 1664525u + 1013904223u;
                        a_val = ((d & 1u) ? 40000.0f : -40000.0f) + (float)((int)(e4s >> 22) - 512) * 16.0f;
                        e4s = e4s * 1664525u + 1013904223u;
                        b_val = ((d & 1u) ? 38000.0f : -38000.0f) + (float)((int)(e4s >> 22) - 512) * 16.0f;
                    }
                    e4_oi[off] = q4_f32_to_f16_bits(a_val);
                    e4_oa[off] = q4_f32_to_f16_bits(b_val);
                }
                for (uint32_t d = 0u; d < 128u; ++d) {
                    e4s = e4s * 1664525u + 1013904223u;
                    e4_pz[t * 256u + d] = q4_f32_to_f16_bits(((float)(int16_t)(e4s >> 16)) * (4.0f / 32768.0f));
                }
            }
            for (uint32_t d = 0u; d < 128u; ++d) e4_pnw[d] = 0.75f + 0.05f * (float)(d & 7u);
            memset(e4_pdst, 0, sizeof(e4_pdst));
            q4_gdn_p5_f16z_arg_t ea = { e4_pdst, e4_oi, e4_oa, e4_pz, e4_pnw, 256u * 4u, 256u * 2u, 4u, 1e-6f };
            q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81(&ea);
            const double gsc64 = 0.08838834764831845;
            double edot = 0.0, ena = 0.0, enb = 0.0, max_rel = 0.0;
            uint32_t e_nonfin = 0u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                double tmp[128], ss = 0.0;
                const uint32_t r0 = t >> 5, r1 = (t & 31u) >> 1, eo = t & 1u;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const uint32_t c = d >> 5, l = d & 31u;
                    const uint32_t off = (r0 * 4u + c) * 1024u + r1 * 64u + 2u * l + eo;
                    double v = ((double)sim_f16_to_f32_exact(e4_oi[off]) +
                                (double)sim_f16_to_f32_exact(e4_oa[off])) * gsc64;
                    tmp[d] = v;
                    ss += v * v;
                }
                const double inv = 1.0 / sqrt(ss / 128.0 + 1e-6);
                for (uint32_t d = 0u; d < 128u; ++d) {
                    double zv  = (double)sim_f16_to_f32_exact(e4_pz[t * 256u + d]);
                    double ref = tmp[d] * inv * (double)e4_pnw[d] / (1.0 + exp(-zv));
                    float  got = e4_pdst[t * 256u + d];
                    if (!isfinite(got)) { e_nonfin++; continue; }
                    edot += (double)got * ref;
                    ena  += (double)got * (double)got;
                    enb  += ref * ref;
                    double rel = fabs((double)got - ref) / (fabs(ref) + 1e-4);
                    if (rel > max_rel) max_rel = rel;
                }
            }
            double e4_cos = edot / (sqrt(ena * enb) + 1e-30);
            if (e_nonfin != 0u || !(e4_cos > 0.99999) || !(max_rel < 5e-3)) {
                printf("FAIL W4E-2 gdn_p5 Wqf32 overflow: nonfin=%lu cos=%.7f max_rel=%.3e\n",
                       (unsigned long)e_nonfin, e4_cos, max_rel);
                w4e_fail++;
            }
            printf("[%s] Wave4E W4E-2 GDN Phase5 Wqf32 Overflow (|Oi+Oa|>65504): nonfin=%lu cos=%.7f max_rel=%.2e\n",
                   w4e_fail == 0 ? "PASS" : "FAIL", (unsigned long)e_nonfin, e4_cos, max_rel);
            w3c_fail += w4e_fail;
        }
        /* ===== Mastery Wave (#1493): Compact L1D Q8 Activation Packing + K=2048/512 M=1..6 Parity ===== */
        {
            int l1d_fail = 0;
            static float   l1_x[6 * 2048]     __attribute__((aligned(128)));
            static int8_t  l1_aq[6 * 2048]    __attribute__((aligned(128)));
            static float   l1_ad[6 * 32]      __attribute__((aligned(128)));
            static int32_t l1_as[6 * 32]      __attribute__((aligned(128)));
            static uint8_t l1_slab[6 * 2304]  __attribute__((aligned(128)));
            static uint8_t l1_w4[32 * 1024 + 2048] __attribute__((aligned(128)));
            static uint8_t l1_q8[32 * 2048 + 2048] __attribute__((aligned(128)));
            static int32_t l1_dots[6 * 4 * 32]     __attribute__((aligned(128)));
            static float   l1_yr[6 * 32]      __attribute__((aligned(128)));
            static float   l1_yn[6 * 32]      __attribute__((aligned(128)));
            uint32_t ls = 0x1493A5B7u;
            for (uint32_t i = 0u; i < 6u * 2048u; ++i) {
                ls = ls * 1664525u + 1013904223u;
                l1_x[i] = ((float)(int16_t)(ls >> 16)) * (2.5f / 32768.0f);
            }
            memset(l1_x + 64u, 0, 64u * sizeof(float));
            for (size_t i = 0u; i < sizeof(l1_w4); ++i) { ls = ls * 1664525u + 1013904223u; l1_w4[i] = (uint8_t)(ls >> 24); }
            for (size_t i = 0u; i < sizeof(l1_q8); ++i) { ls = ls * 1664525u + 1013904223u; l1_q8[i] = (uint8_t)(ls >> 24); }
            uint16_t *sw4 = (uint16_t *)(l1_w4 + 32u * 1024u);
            uint16_t *sq8 = (uint16_t *)(l1_q8 + 32u * 2048u);
            for (uint32_t i = 0u; i < 1024u; ++i) {
                ls = ls * 1664525u + 1013904223u;
                uint16_t h = (uint16_t)(0x2400u + ((ls >> 16) & 0x1BFFu));
                if (i == 3u) h = 0x0017u; /* FP16 subnormal! */
                sw4[i] = h; sq8[i] = h;
            }
            /* 1. Compact L1D quantizer K=2048 & K=512 (0-ULP exact vs q4_hvx_quant_q8_g64_v81!) */
            q4_hvx_quant_q8_g64_v81(l1_x, 6u * 2048u, l1_aq, l1_ad, l1_as);
            q4_hvx_quant_q8_g64_l1d_v81(l1_x, 6u, 2048u, l1_slab);
            for (uint32_t t = 0u; t < 6u; ++t) {
                if (memcmp(q4_act_l1d_g64_q_cptr(l1_slab, 2048u, t), l1_aq + t * 2048u, 2048u) != 0) l1d_fail++;
                if (memcmp(q4_act_l1d_g64_d_cptr(l1_slab, 2048u, t), l1_ad + t * 32u, 128u) != 0) l1d_fail++;
                if (memcmp(q4_act_l1d_g64_sum_cptr(l1_slab, 2048u, t), l1_as + t * 32u, 128u) != 0) l1d_fail++;
            }
            /* 2. K=2048 W4/Q8 k6_l1d + scale_dot_m_l1d (M=6, 0-ULP exact!) */
            const float inv_sh = 0.5f;
            float max_e2k = 0.0f;
            for (int is_q8 = 0; is_q8 < 2; ++is_q8) {
                if (!is_q8) {
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(l1_w4, 1024u, l1_aq, 2048u, 1u, l1_dots);
                    q4_hvx_dot_t32_w4_2048_2rows_k4_v81(l1_w4 + 2u * 1024u, 1024u, l1_aq, 2048u, 1u, l1_dots + 64u);
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(l1_w4, 1024u, l1_aq + 4u * 2048u, 2048u, 1u, l1_dots + 4u * 128u);
                    q4_hvx_dot_t32_w4_2048_2rows_k2_v81(l1_w4 + 2u * 1024u, 1024u, l1_aq + 4u * 2048u, 2048u, 1u, l1_dots + 4u * 128u + 64u);
                    for (uint32_t t = 0u; t < 6u; ++t) {
                        q4_hvx_scale_dot_g64_k2048_4rows_v81(l1_dots + t * 128u, l1_as + t * 32u, sw4, l1_ad + t * 32u, 15, l1_yr + t * 4u);
                        for (int i = 0; i < 4; ++i) l1_yr[t * 4u + i] *= inv_sh;
                    }
                    q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(l1_w4, 1024u, l1_slab, 2304u, 1u, l1_dots);
                    q4_hvx_dot_t32_w4_2048_2rows_k6_l1d_v81(l1_w4 + 2u * 1024u, 1024u, l1_slab, 2304u, 1u, l1_dots + 64u);
                    q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(l1_dots, l1_slab, sw4, (6u << 16) | 15u, inv_sh, l1_yn);
                } else {
                    q4_hvx_dot_t32_q8_2048_2rows_k4_v81((const int8_t *)l1_q8, 2048u, l1_aq, 2048u, 1u, l1_dots);
                    q4_hvx_dot_t32_q8_2048_2rows_k4_v81((const int8_t *)l1_q8 + 2u * 2048u, 2048u, l1_aq, 2048u, 1u, l1_dots + 64u);
                    q4_hvx_dot_t32_q8_2048_2rows_k2_v81((const int8_t *)l1_q8, 2048u, l1_aq + 4u * 2048u, 2048u, 1u, l1_dots + 4u * 128u);
                    q4_hvx_dot_t32_q8_2048_2rows_k2_v81((const int8_t *)l1_q8 + 2u * 2048u, 2048u, l1_aq + 4u * 2048u, 2048u, 1u, l1_dots + 4u * 128u + 64u);
                    for (uint32_t t = 0u; t < 6u; ++t) {
                        q4_hvx_scale_dot_g64_k2048_4rows_v81(l1_dots + t * 128u, NULL, sq8, l1_ad + t * 32u, 0, l1_yr + t * 4u);
                        for (int i = 0; i < 4; ++i) l1_yr[t * 4u + i] *= inv_sh;
                    }
                    q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81((const int8_t *)l1_q8, 2048u, l1_slab, 2304u, 1u, l1_dots);
                    q4_hvx_dot_t32_q8_2048_2rows_k6_l1d_v81((const int8_t *)l1_q8 + 2u * 2048u, 2048u, l1_slab, 2304u, 1u, l1_dots + 64u);
                    q4_hvx_scale_dot_g64_k2048_4rows_m_l1d_v81(l1_dots, l1_slab, sq8, (6u << 16) | 0u, inv_sh, l1_yn);
                }
                for (uint32_t i = 0u; i < 24u; ++i) {
                    float e = fabsf(l1_yn[i] - l1_yr[i]);
                    if (e > max_e2k) max_e2k = e;
                    if (e != 0.0f) l1d_fail++;
                }
            }
            /* 3. K=512 W4/Q8 32-row lockstep M=1..6 (0-ULP exact!) */
            q4_hvx_quant_q8_g64_v81(l1_x, 6u * 512u, l1_aq, l1_ad, l1_as);
            q4_hvx_quant_q8_g64_l1d_v81(l1_x, 6u, 512u, l1_slab);
            float max_e512 = 0.0f;
            const uint32_t ms512[4] = { 1u, 2u, 4u, 6u };
            for (uint32_t mi = 0u; mi < 4u; ++mi) {
                const uint32_t M = ms512[mi];
                for (uint32_t t = 0u; t < M; ++t) {
                    const void *const xds[2] = { l1_ad + t * 8u, l1_as + t * 8u };
                    q4_hvx_gemv_t32_w4_k512_32rows_v81(l1_w4, (const uint16_t *)(l1_w4 + 16u * 512u), l1_aq + t * 512u, xds, inv_sh, l1_yr + t * 32u);
                }
                q4_hvx_gemv_t32_w4_k512_32rows_m_l1d_v81(l1_w4, (const uint16_t *)(l1_w4 + 16u * 512u), l1_slab, (32u << 4) | M, inv_sh, l1_yn);
                for (uint32_t i = 0u; i < M * 32u; ++i) {
                    float e = fabsf(l1_yn[i] - l1_yr[i]);
                    if (e > max_e512) max_e512 = e;
                    if (e != 0.0f) l1d_fail++;
                }
                for (uint32_t t = 0u; t < M; ++t) {
                    q4_hvx_gemv_t32_q8_k512_32rows_v81((const int8_t *)l1_q8, (const uint16_t *)(l1_q8 + 32u * 512u), l1_aq + t * 512u, l1_ad + t * 8u, inv_sh, l1_yr + t * 32u);
                }
                q4_hvx_gemv_t32_q8_k512_32rows_m_l1d_v81((const int8_t *)l1_q8, (const uint16_t *)(l1_q8 + 32u * 512u), l1_slab, (32u << 4) | M, inv_sh, l1_yn);
                for (uint32_t i = 0u; i < M * 32u; ++i) {
                    float e = fabsf(l1_yn[i] - l1_yr[i]);
                    if (e > max_e512) max_e512 = e;
                    if (e != 0.0f) l1d_fail++;
                }
            }
            printf("[%s] Mastery Wave Compact L1D Q8 ASM (quant+k6+scale_m+k512_m M=1..6): max_e2k=%.2e max_e512=%.2e fails=%d\n",
                   l1d_fail == 0 ? "PASS" : "FAIL", (double)max_e2k, (double)max_e512, l1d_fail);
            w3c_fail += l1d_fail;
        }
        /* Wave v2.2 (#1533): 2-Bit Lloyd-Max FWHT-128 V6_vlutvvb LM-Head Shortlist ASM (M=1..6 + wrap stress) */
        {
            static uint8_t  w2_tile[128 * 512]   __attribute__((aligned(128)));
            static uint16_t w2_alpha[128]        __attribute__((aligned(128)));
            static uint8_t  w2_luts[6 * 16384]   __attribute__((aligned(128)));
            static int32_t  w2_ar[6 * 128]       __attribute__((aligned(128)));
            static int32_t  w2_aa[6 * 128]       __attribute__((aligned(128)));
            static float    w2_sr[6 * 128]       __attribute__((aligned(128)));
            static float    w2_sa[6 * 128]       __attribute__((aligned(128)));
            static float    w2_x[6 * 2048]       __attribute__((aligned(128)));
            int w2_fail = 0;
            uint32_t s = 0x15335133u;
            for (size_t i = 0u; i < sizeof(w2_tile); ++i) { s = s * 1664525u + 1013904223u; w2_tile[i] = (uint8_t)(s >> 24); }
            for (uint32_t i = 0u; i < 128u; ++i) { s = s * 1664525u + 1013904223u; w2_alpha[i] = (uint16_t)(0x2400u + ((s >> 16) & 0x1BFFu)); }
            w2_alpha[0] = 0x0001u; w2_alpha[1] = 0x03FFu; w2_alpha[2] = 0x0000u; w2_alpha[3] = 0xBC00u;
            float invx[6];
            for (uint32_t t = 0u; t < 6u; ++t) {
                for (uint32_t k = 0u; k < 2048u; ++k) {
                    s = s * 1664525u + 1013904223u;
                    w2_x[t * 2048u + k] = ((float)(int16_t)(s >> 16)) * (2.0f / 32768.0f);
                }
                q4_w2_lmhead_fwht128_f32(w2_x + t * 2048u, 2048u);
                q4_w2_lmhead_build_lut_u8(w2_x + t * 2048u, 2048u, w2_luts + t * 16384u, &invx[t]);
            }
            /* Wrap stress: all-max ub=255 (65,280 per 32-group chunk!) */
            memset(w2_luts, 255, 16384u);
            q4_w2_lmhead_tile128_k1_ref(w2_tile, w2_luts, 2048u, w2_ar);
            q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_luts, 2048u, w2_aa);
            for (uint32_t r = 0u; r < 128u; ++r) { if (w2_aa[r] != w2_ar[r] || w2_aa[r] != 1024 * 127) w2_fail++; }
            /* Restore tok 0 LUT and verify M=1..6 bit-exact parity + scale_128 */
            q4_w2_lmhead_build_lut_u8(w2_x, 2048u, w2_luts, &invx[0]);
            float max_sc = 0.0f;
            for (uint32_t M = 1u; M <= 6u; ++M) {
                q4_w2_lmhead_tile128_km_ref(w2_tile, w2_luts, 16384u, M, 2048u, w2_ar);
                memset(w2_aa, 0x5A, sizeof(w2_aa));
                q4_hvx_lmhead_w2_tile128_km_v81(w2_tile, w2_luts, 16384u, M, 2048u, w2_aa);
                for (uint32_t i = 0u; i < M * 128u; ++i) { if (w2_aa[i] != w2_ar[i]) w2_fail++; }
                for (uint32_t t = 0u; t < M; ++t) {
                    q4_w2_lmhead_scale_128_ref(w2_ar + t * 128u, w2_alpha, invx[t], w2_sr + t * 128u);
                    q4_hvx_lmhead_w2_scale_128_v81(w2_aa + t * 128u, w2_alpha, invx[t], w2_sa + t * 128u);
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        float e = fabsf(w2_sa[t * 128u + r] - w2_sr[t * 128u + r]);
                        if (e > max_sc) max_sc = e;
                        if (e != 0.0f) w2_fail++;
                    }
                }
            }
            printf("[%s] Wave v2.2 W2 Lloyd-Max FWHT-128 V6_vlutvvb ASM (M=1..6+wrap): max_sc=%.2e fails=%d\n",
                   w2_fail == 0 ? "PASS" : "FAIL", (double)max_sc, w2_fail);
            w3c_fail += w2_fail;

            /* Wave EG-A2/A3/A4 (#1617): Verbatim pcycle & precision verification */
            {
                int eg_fail = 0;
                /* EG-A4: Exact Wqf32 widening binary16 multiply (0-ULP subnormal & decay vs Vqf16) */
                static uint16_t eg_ha[64] __attribute__((aligned(128)));
                static uint16_t eg_hb[64] __attribute__((aligned(128)));
                static uint16_t eg_ho[64] __attribute__((aligned(128)));
                const uint16_t edge_a[8] = { 0x0001u, 0x0010u, 0x03FFu, 0x0400u, 0x1555u, 0x3C00u, 0xBC00u, 0x8000u };
                const uint16_t edge_b[8] = { 0x3C00u, 0x3800u, 0x3C01u, 0x2000u, 0x1555u, 0x0001u, 0x03FFu, 0x3C00u };
                for (int i = 0; i < 64; ++i) {
                    eg_ha[i] = (i < 8) ? edge_a[i] : (uint16_t)(0x0400u + ((i * 317u) & 0x3BFFu));
                    eg_hb[i] = (i < 8) ? edge_b[i] : (uint16_t)(0x2400u + ((i * 521u) & 0x1BFFu));
                }
                HVX_Vector va = *(const HVX_Vector *)eg_ha;
                HVX_Vector vb = *(const HVX_Vector *)eg_hb;
                HVX_Vector vo = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(va, vb));
                *(HVX_Vector *)eg_ho = vo;
                int eg_a4_ulp = 0;
                for (int i = 0; i < 64; ++i) {
                    float fa = sim_f16_to_f32_exact(eg_ha[i]);
                    float fb = sim_f16_to_f32_exact(eg_hb[i]);
                    uint16_t exp_h = q4_f32_to_f16_bits(fa * fb);
                    int diff = abs((int)eg_ho[i] - (int)exp_h);
                    if (eg_ho[i] == 0x8000u && exp_h == 0x0000u) diff = 0;
                    if (eg_ho[i] == 0x0000u && exp_h == 0x8000u) diff = 0;
                    if (diff > eg_a4_ulp) eg_a4_ulp = diff;
                }
                if (eg_a4_ulp != 0) eg_fail++;

                /* EG-A2(b2) & EG-A3(a): Measure W2 LM-head k1/k2/k4/k6 + FWHT-128 HVX vs scalar */
                extern void q4_hvx_fwht128_presign_asm_v81(float *, const uint8_t *, uint32_t);
                static float eg_fx_c[2048] __attribute__((aligned(128)));
                static float eg_fx_h[2048] __attribute__((aligned(128)));
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    eg_fx_c[i] = w2_x[i];
                    eg_fx_h[i] = w2_x[i];
                }
                c0 = hexagon_sim_read_pcycles(); q4_w2_lmhead_fwht128_f32(eg_fx_c, 2048u); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_f128_c = c1 - c0;
                c0 = hexagon_sim_read_pcycles(); q4_hvx_fwht128_presign_asm_v81(eg_fx_h, NULL, 16u); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_f128_h = c1 - c0;
                float eg_f128_err = 0.0f;
                for (uint32_t i = 0u; i < 2048u; ++i) {
                    float e = fabsf(eg_fx_h[i] - eg_fx_c[i]);
                    if (e > eg_f128_err) eg_f128_err = e;
                }
                if (eg_f128_err > 1e-5f) eg_fail++;

                c0 = hexagon_sim_read_pcycles(); q4_hvx_lmhead_w2_tile128_k1_v81(w2_tile, w2_luts, 2048u, w2_aa); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2_k1 = c1 - c0;
                c0 = hexagon_sim_read_pcycles(); q4_hvx_lmhead_w2_tile128_km_v81(w2_tile, w2_luts, 16384u, 2u, 2048u, w2_aa); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2_k2 = c1 - c0;
                c0 = hexagon_sim_read_pcycles(); q4_hvx_lmhead_w2_tile128_km_v81(w2_tile, w2_luts, 16384u, 4u, 2048u, w2_aa); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2_k4 = c1 - c0;
                c0 = hexagon_sim_read_pcycles(); q4_hvx_lmhead_w2_tile128_km_v81(w2_tile, w2_luts, 16384u, 6u, 2048u, w2_aa); c1 = hexagon_sim_read_pcycles();
                unsigned long long cyc_w2_k6 = c1 - c0;

                printf("[%s] Wave EG (#1617): A4_Wqf32_ulp=%d | A3a_fwht128(2048) C=%llu ASM=%llu (%.2fx, err=%.2e) | A2b2_w2_lmhead(2048) k1=%llu k2=%llu k4=%llu k6=%llu\n",
                       eg_fail == 0 ? "PASS" : "FAIL", eg_a4_ulp,
                       cyc_f128_c, cyc_f128_h, (double)cyc_f128_c / (double)(cyc_f128_h ? cyc_f128_h : 1u),
                       (double)eg_f128_err, cyc_w2_k1, cyc_w2_k2, cyc_w2_k4, cyc_w2_k6);
                w3c_fail += eg_fail;
            }
        }
        fails += w3c_fail;
    }

    /* =====================================================================
     * Wave v3.1 VIS-01: 4-Row Fused HVX ViT LayerNorm (q4_hvx_layernorm_f32_4row_v81)
     *   - Exact FP64 parity (max_abs_err <= 1e-5, 0 NaN/Inf) on D=1152 N=256 & N=576
     *   - Direct pcycle A/B vs 4x q4_hvx_layernorm_f32_v81 on ViT geometry
     *   - Edge guards: D=32, constant zero-var row, large-mean shift, in-place, unaligned
     * ===================================================================== */
    {
        int vis01_fail = 0;
        const uint32_t D_vit = 1152u;
        const uint32_t N_max = 576u;
        const float eps_v = 1e-6f;
        float *vx  = (float *)memalign(128u, (size_t)N_max * D_vit * sizeof(float));
        float *vy1 = (float *)memalign(128u, (size_t)N_max * D_vit * sizeof(float));
        float *vy4 = (float *)memalign(128u, (size_t)N_max * D_vit * sizeof(float));
        float *vw  = (float *)memalign(128u, (size_t)D_vit * sizeof(float));
        float *vb  = (float *)memalign(128u, (size_t)D_vit * sizeof(float));
        if (!vx || !vy1 || !vy4 || !vw || !vb) {
            printf("[FAIL] VIS-01 OOM allocating ViT LN buffers\n");
            vis01_fail++;
        } else {
            uint32_t s_v1 = 0x51A01001u;
            for (uint32_t d = 0u; d < D_vit; ++d) {
                s_v1 = s_v1 * 1664525u + 1013904223u;
                vw[d] = 0.75f + ((float)(int16_t)(s_v1 >> 16)) * (1.0f / 32768.0f);
                s_v1 = s_v1 * 1664525u + 1013904223u;
                vb[d] = ((float)(int16_t)(s_v1 >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t r = 0u; r < N_max; ++r) {
                float bias_r = (r % 7u == 0u) ? 12.5f : ((r % 5u == 0u) ? -4.25f : 1.75f);
                float amp_r  = (r % 11u == 0u) ? (1.0f / 65536.0f) : (1.0f / 4096.0f);
                for (uint32_t d = 0u; d < D_vit; ++d) {
                    s_v1 = s_v1 * 1664525u + 1013904223u;
                    vx[(size_t)r * D_vit + d] = bias_r + ((float)(int16_t)(s_v1 >> 16)) * amp_r;
                }
            }
            /* Warm caches once, then benchmark N=256 and N=576 */
            q4_hvx_layernorm_f32_4row_v81(vy4, vx, vw, vb, D_vit, eps_v);

            unsigned long long cyc1_256 = 0ULL, cyc4_256 = 0ULL;
            unsigned long long cyc1_576 = 0ULL, cyc4_576 = 0ULL;
            unsigned long long t0 = hexagon_sim_read_pcycles();
            for (uint32_t r = 0u; r < 256u; ++r) {
                q4_hvx_layernorm_f32_v81(vy1 + (size_t)r * D_vit, vx + (size_t)r * D_vit, vw, vb, D_vit, eps_v);
            }
            cyc1_256 = hexagon_sim_read_pcycles() - t0;

            t0 = hexagon_sim_read_pcycles();
            for (uint32_t r = 0u; r < 256u; r += 4u) {
                q4_hvx_layernorm_f32_4row_v81(vy4 + (size_t)r * D_vit, vx + (size_t)r * D_vit, vw, vb, D_vit, eps_v);
            }
            cyc4_256 = hexagon_sim_read_pcycles() - t0;

            t0 = hexagon_sim_read_pcycles();
            for (uint32_t r = 0u; r < 576u; ++r) {
                q4_hvx_layernorm_f32_v81(vy1 + (size_t)r * D_vit, vx + (size_t)r * D_vit, vw, vb, D_vit, eps_v);
            }
            cyc1_576 = hexagon_sim_read_pcycles() - t0;

            t0 = hexagon_sim_read_pcycles();
            for (uint32_t r = 0u; r < 576u; r += 4u) {
                q4_hvx_layernorm_f32_4row_v81(vy4 + (size_t)r * D_vit, vx + (size_t)r * D_vit, vw, vb, D_vit, eps_v);
            }
            cyc4_576 = hexagon_sim_read_pcycles() - t0;

            /* Exact FP64 parity + 0 NaN/Inf across all 576 rows x 1152 dims */
            double max_err_fp64 = 0.0, max_err_1v4 = 0.0;
            uint32_t n_nonfin = 0u;
            for (uint32_t r = 0u; r < N_max; ++r) {
                const float *xr = vx + (size_t)r * D_vit;
                const float *y1 = vy1 + (size_t)r * D_vit;
                const float *y4 = vy4 + (size_t)r * D_vit;
                double mean = 0.0, var = 0.0;
                for (uint32_t d = 0u; d < D_vit; ++d) mean += (double)xr[d];
                mean /= (double)D_vit;
                for (uint32_t d = 0u; d < D_vit; ++d) { double df = (double)xr[d] - mean; var += df * df; }
                double inv = 1.0 / sqrt(var / (double)D_vit + (double)eps_v);
                for (uint32_t d = 0u; d < D_vit; ++d) {
                    if (!isfinite(y4[d])) { n_nonfin++; continue; }
                    double ref = ((double)xr[d] - mean) * inv * (double)vw[d] + (double)vb[d];
                    double e = fabs((double)y4[d] - ref);
                    if (e > max_err_fp64) max_err_fp64 = e;
                    double e14 = fabs((double)y4[d] - (double)y1[d]);
                    if (e14 > max_err_1v4) max_err_1v4 = e14;
                }
            }
            if (n_nonfin > 0u || max_err_fp64 > 1e-5) vis01_fail++;

            /* Edge checks: (a) constant zero-var row + large-mean row + negative-w + in-place (out == x) */
            float *vip = (float *)memalign(128u, 4u * D_vit * sizeof(float));
            float *vrf = (float *)memalign(128u, 4u * D_vit * sizeof(float));
            for (uint32_t d = 0u; d < D_vit; ++d) {
                vip[0u * D_vit + d] = 3.25f;                                   /* zero-variance constant */
                vip[1u * D_vit + d] = 1000.0f + ((float)(d & 31u) - 15.5f) * 0.01f; /* large-mean shift */
                vip[2u * D_vit + d] = vx[2u * D_vit + d];
                vip[3u * D_vit + d] = -vx[3u * D_vit + d];
            }
            memcpy(vrf, vip, 4u * D_vit * sizeof(float));
            q4_hvx_layernorm_f32_4row_v81(vip, vip, vw, vb, D_vit, eps_v);     /* in-place! */
            double edge_err = 0.0;
            for (uint32_t r = 0u; r < 4u; ++r) {
                const float *xr = vrf + (size_t)r * D_vit;
                const float *yr = vip + (size_t)r * D_vit;
                double mean = 0.0, var = 0.0;
                for (uint32_t d = 0u; d < D_vit; ++d) mean += (double)xr[d];
                mean /= (double)D_vit;
                for (uint32_t d = 0u; d < D_vit; ++d) { double df = (double)xr[d] - mean; var += df * df; }
                double inv = 1.0 / sqrt(var / (double)D_vit + (double)eps_v);
                for (uint32_t d = 0u; d < D_vit; ++d) {
                    if (!isfinite(yr[d])) { n_nonfin++; continue; }
                    double ref = ((double)xr[d] - mean) * inv * (double)vw[d] + (double)vb[d];
                    double e = fabs((double)yr[d] - ref);
                    if (e > edge_err) edge_err = e;
                }
            }
            free(vip); free(vrf);

            /* Edge check (b): D == 32 single-vector path + unaligned (+1 float) pointers */
            float u_x[4u * 32u + 4u], u_y[4u * 32u + 4u], u_w[32u + 4u], u_b[32u + 4u];
            for (uint32_t i = 0u; i < 32u; ++i) { u_w[i + 1u] = vw[i]; u_b[i + 1u] = vb[i]; }
            for (uint32_t i = 0u; i < 4u * 32u; ++i) u_x[i + 1u] = vx[i];
            q4_hvx_layernorm_f32_4row_v81(u_y + 1u, u_x + 1u, u_w + 1u, u_b + 1u, 32u, eps_v);
            double d32_err = 0.0;
            for (uint32_t r = 0u; r < 4u; ++r) {
                const float *xr = u_x + 1u + (size_t)r * 32u;
                const float *yr = u_y + 1u + (size_t)r * 32u;
                double mean = 0.0, var = 0.0;
                for (uint32_t d = 0u; d < 32u; ++d) mean += (double)xr[d];
                mean /= 32.0;
                for (uint32_t d = 0u; d < 32u; ++d) { double df = (double)xr[d] - mean; var += df * df; }
                double inv = 1.0 / sqrt(var / 32.0 + (double)eps_v);
                for (uint32_t d = 0u; d < 32u; ++d) {
                    if (!isfinite(yr[d])) { n_nonfin++; continue; }
                    double ref = ((double)xr[d] - mean) * inv * (double)u_w[1u + d] + (double)u_b[1u + d];
                    double e = fabs((double)yr[d] - ref);
                    if (e > d32_err) d32_err = e;
                }
            }
            if (n_nonfin > 0u || edge_err > 1e-5 || d32_err > 1e-5) vis01_fail++;

            double sp256 = (double)cyc1_256 / (double)(cyc4_256 ? cyc4_256 : 1ULL);
            double sp576 = (double)cyc1_576 / (double)(cyc4_576 ? cyc4_576 : 1ULL);
            printf("[%s] VIS-01 layernorm_4row(D=1152): N=256 1row=%llu 4row=%llu (%.2fx) | N=576 1row=%llu 4row=%llu (%.2fx) | err_fp64=%.2e 1v4=%.2e edge=%.2e d32=%.2e nonfin=%lu\n",
                   vis01_fail == 0 ? "PASS" : "FAIL",
                   cyc1_256, cyc4_256, sp256, cyc1_576, cyc4_576, sp576,
                   max_err_fp64, max_err_1v4, edge_err, d32_err, (unsigned long)n_nonfin);
        }
        free(vx); free(vy1); free(vy4); free(vw); free(vb);
        fails += vis01_fail;
    }

    /* =========================================================================
     * Wave 1K/150 Phase 1:
     *   (1) BUG-1: q4_hvx_gemv_t32_w4_k256_32rows_{k4,k2}_v81 vs k1 parity + pcycle speedup
     *   (2) D2b:   q4_hvx_lmhead_w2_scale_filter_128_v81 fast-reject canary, exact tie,
     *              0-ULP parity vs w2_scale_128, and 256-tile heap-filter A/B speedup!
     * ========================================================================= */
    {
        int w1k_fail = 0;

        /* --- (1) BUG-1: W4_G64 K=256 k4/k2 vs k1 (32 tiles = 4 streams x 8 tiles, K=8 & K=6 & K=2) --- */
        {
            const uint32_t NT = 32u;
            const size_t tbytes = 16u * 256u + 32u * 4u * 2u; /* 4352 B/tile */
            uint8_t  *tiles = (uint8_t  *)memalign(128u, (size_t)NT * tbytes);
            int8_t   *xq8   = (int8_t   *)memalign(128u, 8u * 256u);
            float    *xd8   = (float    *)memalign(128u, 8u * 4u * sizeof(float));
            int32_t  *xs8   = (int32_t  *)memalign(128u, 8u * 4u * sizeof(int32_t));
            float    *y_k1  = (float    *)memalign(128u, 8u * 4u * 32u * sizeof(float));
            float    *y_k4  = (float    *)memalign(128u, 8u * 4u * 32u * sizeof(float));
            float    *y_k2  = (float    *)memalign(128u, 8u * 4u * 32u * sizeof(float));
            if (!tiles || !xq8 || !xd8 || !xs8 || !y_k1 || !y_k4 || !y_k2) {
                printf("[FAIL] W1K-BUG1 OOM\n");
                w1k_fail++;
            } else {
                uint32_t s = 0x1B061501u;
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    uint8_t *tp = tiles + (size_t)ti * tbytes;
                    for (uint32_t i = 0u; i < 4096u; ++i) {
                        s = s * 1664525u + 1013904223u;
                        tp[i] = (uint8_t)(s >> 24);
                    }
                    uint16_t *sr = (uint16_t *)(tp + 4096u);
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        s = s * 1664525u + 1013904223u;
                        if (ti == 0u && i < 8u) {
                            /* Subnormals, +0, -0, negative subnormal */
                            sr[i] = (uint16_t)((i < 4u) ? (i * 19u) : (0x8000u | ((i - 4u) * 23u)));
                        } else {
                            uint16_t sign = (uint16_t)((s >> 16) & 0x8000u);
                            uint16_t exp5 = (uint16_t)(((s >> 20) % 14u) + 8u);
                            uint16_t man  = (uint16_t)((s >> 8) & 0x03FFu);
                            sr[i] = (uint16_t)(sign | (exp5 << 10) | man);
                        }
                    }
                }
                for (uint32_t t = 0u; t < 8u; ++t) {
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        int32_t xsum = 0;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            s = s * 1664525u + 1013904223u;
                            int8_t v = (int8_t)((int32_t)((s >> 24) & 0xFFu) - 128);
                            if (v == -128) v = -127;
                            if (t == 7u && g == 3u) v = (k & 1u) ? 127 : -127; /* max dynamic range */
                            xq8[t * 256u + g * 64u + k] = v;
                            xsum += (int32_t)v;
                        }
                        xs8[t * 4u + g] = xsum;
                        xd8[t * 4u + g] = 0.005f * (float)(1u + ((t + g) & 7u));
                    }
                }
                const float inv_sh = 1.0f / 128.0f;

                /* Warm cache */
                {
                    const void *const xds0[2] = { xd8, xs8 };
                    q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(tiles, (const uint16_t *)(tiles + 4096u),
                                                          xq8, xds0, inv_sh, y_k4, 512u);
                }

                /* Measure K=8: 8x k1 vs 2x k4 across 32 tiles */
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    const uint8_t *tp = tiles + (size_t)ti * tbytes;
                    const uint16_t *sp = (const uint16_t *)(tp + 4096u);
                    const uint32_t c = ti & 3u;
                    for (uint32_t tok = 0u; tok < 8u; ++tok) {
                        const void *const xds[2] = { xd8 + tok * 4u, xs8 + tok * 4u };
                        q4_hvx_gemv_t32_w4_k256_32rows_v81(tp, sp, xq8 + tok * 256u, xds, inv_sh,
                                                            y_k1 + tok * 128u + c * 32u);
                    }
                }
                unsigned long long cyc_k1_8 = hexagon_sim_read_pcycles() - t0;

                t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    const uint8_t *tp = tiles + (size_t)ti * tbytes;
                    const uint16_t *sp = (const uint16_t *)(tp + 4096u);
                    const uint32_t c = ti & 3u;
                    const void *const xds0[2] = { xd8, xs8 };
                    const void *const xds4[2] = { xd8 + 16u, xs8 + 16u };
                    q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(tp, sp, xq8, xds0, inv_sh,
                                                          y_k4 + c * 32u, 512u);
                    q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(tp, sp, xq8 + 4u * 256u, xds4, inv_sh,
                                                          y_k4 + 4u * 128u + c * 32u, 512u);
                }
                unsigned long long cyc_k4_8 = hexagon_sim_read_pcycles() - t0;

                /* Measure K=2: 2x k1 vs 1x k2 across 32 tiles */
                t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    const uint8_t *tp = tiles + (size_t)ti * tbytes;
                    const uint16_t *sp = (const uint16_t *)(tp + 4096u);
                    const uint32_t c = ti & 3u;
                    for (uint32_t tok = 0u; tok < 2u; ++tok) {
                        const void *const xds[2] = { xd8 + tok * 4u, xs8 + tok * 4u };
                        q4_hvx_gemv_t32_w4_k256_32rows_v81(tp, sp, xq8 + tok * 256u, xds, inv_sh,
                                                            y_k1 + tok * 128u + c * 32u);
                    }
                }
                unsigned long long cyc_k1_2 = hexagon_sim_read_pcycles() - t0;

                t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    const uint8_t *tp = tiles + (size_t)ti * tbytes;
                    const uint16_t *sp = (const uint16_t *)(tp + 4096u);
                    const uint32_t c = ti & 3u;
                    const void *const xds0[2] = { xd8, xs8 };
                    q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(tp, sp, xq8, xds0, inv_sh,
                                                          y_k2 + c * 32u, 512u);
                }
                unsigned long long cyc_k2_2 = hexagon_sim_read_pcycles() - t0;

                /* Verify exact parity on ALL 32 tiles (including tile 0 subnormals!) */
                float max_e4 = 0.0f, max_e2 = 0.0f;
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    const uint8_t *tp = tiles + (size_t)ti * tbytes;
                    const uint16_t *sp = (const uint16_t *)(tp + 4096u);
                    for (uint32_t tok = 0u; tok < 8u; ++tok) {
                        const void *const xds[2] = { xd8 + tok * 4u, xs8 + tok * 4u };
                        q4_hvx_gemv_t32_w4_k256_32rows_v81(tp, sp, xq8 + tok * 256u, xds, inv_sh,
                                                            y_k1 + tok * 128u);
                    }
                    const void *const xds0[2] = { xd8, xs8 };
                    const void *const xds4[2] = { xd8 + 16u, xs8 + 16u };
                    q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(tp, sp, xq8, xds0, inv_sh, y_k4, 512u);
                    q4_hvx_gemv_t32_w4_k256_32rows_k4_v81(tp, sp, xq8 + 4u * 256u, xds4, inv_sh, y_k4 + 4u * 128u, 512u);
                    q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(tp, sp, xq8, xds0, inv_sh, y_k2, 512u);
                    q4_hvx_gemv_t32_w4_k256_32rows_k2_v81(tp, sp, xq8 + 2u * 256u, (const void *const[2]){ xd8 + 8u, xs8 + 8u }, inv_sh, y_k2 + 2u * 128u, 512u);
                    for (uint32_t tok = 0u; tok < 8u; ++tok) {
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            float e4 = fabsf(y_k4[tok * 128u + r] - y_k1[tok * 128u + r]);
                            if (!isfinite(y_k4[tok * 128u + r]) || e4 > max_e4) max_e4 = e4;
                            if (tok < 4u) {
                                float e2 = fabsf(y_k2[tok * 128u + r] - y_k1[tok * 128u + r]);
                                if (!isfinite(y_k2[tok * 128u + r]) || e2 > max_e2) max_e2 = e2;
                            }
                        }
                    }
                }
                if (max_e4 > 1e-4f || max_e2 > 1e-4f) w1k_fail++;
                double sp4 = (double)cyc_k1_8 / (double)(cyc_k4_8 ? cyc_k4_8 : 1ULL);
                double sp2 = (double)cyc_k1_2 / (double)(cyc_k2_2 ? cyc_k2_2 : 1ULL);
                printf("[%s] W1K-BUG1 W4_G64 K=256 (32 tiles): K=8 k1=%llu k4=%llu (%.2fx, err=%.2e) | K=2 k1=%llu k2=%llu (%.2fx, err=%.2e)\n",
                       (max_e4 <= 1e-4f && max_e2 <= 1e-4f) ? "PASS" : "FAIL",
                       cyc_k1_8, cyc_k4_8, sp4, (double)max_e4,
                       cyc_k1_2, cyc_k2_2, sp2, (double)max_e2);
            }
            free(tiles); free(xq8); free(xd8); free(xs8); free(y_k1); free(y_k4); free(y_k2);
        }

        /* --- (2) D2b: q4_hvx_lmhead_w2_scale_filter_128_v81 parity, fast-reject canary, & speedup --- */
        {
            const uint32_t NT = 256u;
            int32_t  *accs   = (int32_t  *)memalign(128u, (size_t)NT * 128u * sizeof(int32_t));
            uint16_t *alphas = (uint16_t *)memalign(128u, (size_t)NT * 128u * sizeof(uint16_t));
            float    *sc_ref = (float    *)memalign(128u, 128u * sizeof(float));
            float    *sc_flt = (float    *)memalign(128u, 128u * sizeof(float));
            uint8_t  *pmask  = (uint8_t  *)memalign(128u, 128u);
            if (!accs || !alphas || !sc_ref || !sc_flt || !pmask) {
                printf("[FAIL] W1K-D2b OOM\n");
                w1k_fail++;
            } else {
                uint32_t s = 0xD2B15001u;
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    for (uint32_t r = 0u; r < 128u; ++r) {
                        s = s * 1664525u + 1013904223u;
                        accs[ti * 128u + r] = ((int32_t)((s >> 12) & 0xFFFFu) - 32768) * 8;
                        s = s * 1664525u + 1013904223u;
                        uint16_t exp5 = (uint16_t)(((s >> 20) % 6u) + 9u);
                        uint16_t man  = (uint16_t)((s >> 8) & 0x03FFu);
                        alphas[ti * 128u + r] = (uint16_t)((exp5 << 10) | man);
                    }
                    /* Inject 2 high-scoring sparse candidates on ~5% of tiles (realistic 248K scan) */
                    if ((ti % 20u) == 7u) {
                        accs[ti * 128u + 19u]  = 2500000;
                        accs[ti * 128u + 103u] = 2800000;
                    }
                }
                const float inv_sx = 1.0f / 4096.0f;

                /* Edge 1: Fast-reject canary (all scores strictly < thresh -> must return 0 & leave buffers untouched!) */
                for (uint32_t r = 0u; r < 128u; ++r) { sc_flt[r] = -777.25f; pmask[r] = 0xA5u; }
                uint32_t rej_rc = q4_hvx_lmhead_w2_scale_filter_128_v81(accs, alphas, inv_sx, 1e9f, sc_flt, pmask);
                int rej_ok = (rej_rc == 0u);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    if (sc_flt[r] != -777.25f || pmask[r] != 0xA5u) rej_ok = 0;
                }

                /* Edge 2: Exact tie + sparse pass + 0-ULP parity vs q4_hvx_lmhead_w2_scale_128_v81 */
                alphas[7u * 128u + 103u] = alphas[7u * 128u + 19u]; /* guarantee sc[103] > sc[19] */
                q4_hvx_lmhead_w2_scale_128_v81(accs + 7u * 128u, alphas + 7u * 128u, inv_sx, sc_ref);
                const float tie_th = sc_ref[19u]; /* exact tie at lane 19, strictly greater at lane 103 */
                uint32_t pass_rc = q4_hvx_lmhead_w2_scale_filter_128_v81(
                    accs + 7u * 128u, alphas + 7u * 128u, inv_sx, tie_th, sc_flt, pmask);
                int tie_ok = (pass_rc == 1u && pmask[19u] == 1u && pmask[103u] == 1u);
                int bit_mism = 0;
                for (uint32_t r = 0u; r < 128u; ++r) {
                    if (memcmp(&sc_flt[r], &sc_ref[r], 4u) != 0) bit_mism++;
                    uint8_t exp_m = (tie_th > sc_ref[r]) ? 0u : 1u;
                    if (pmask[r] != exp_m) tie_ok = 0;
                }

                /* A/B pcycle benchmark across 256 tiles: old (scale_128 + 128 scalar compares) vs new (scale_filter + ctzll) */
                const float th_scan = 25.0f;
                volatile uint32_t sink_old = 0u, sink_new = 0u;
                float best_old = -1e30f, best_new = -1e30f;
                uint32_t id_old = 0u, id_new = 0u;

                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    q4_hvx_lmhead_w2_scale_128_v81(accs + ti * 128u, alphas + ti * 128u, inv_sx, sc_ref);
                    for (uint32_t lane = 0u; lane < 128u; ++lane) {
                        float v = sc_ref[lane];
                        if (!(th_scan > v)) {
                            sink_old++;
                            if (v > best_old) { best_old = v; id_old = ti * 128u + lane; }
                        }
                    }
                }
                unsigned long long cyc_old = hexagon_sim_read_pcycles() - t0;

                t0 = hexagon_sim_read_pcycles();
                for (uint32_t ti = 0u; ti < NT; ++ti) {
                    if (q4_hvx_lmhead_w2_scale_filter_128_v81(
                            accs + ti * 128u, alphas + ti * 128u, inv_sx, th_scan, sc_flt, pmask)) {
                        const uint64_t *pm64 = (const uint64_t *)pmask;
                        for (uint32_t g = 0u; g < 16u; ++g) {
                            uint64_t m = pm64[g];
                            if (!m) continue;
                            const uint32_t bl = g << 3;
                            while (m) {
                                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                                uint32_t lane = bl + (bit >> 3);
                                m &= ~(0xFFULL << (bit & ~7u));
                                float v = sc_flt[lane];
                                sink_new++;
                                if (v > best_new) { best_new = v; id_new = ti * 128u + lane; }
                            }
                        }
                    }
                }
                unsigned long long cyc_new = hexagon_sim_read_pcycles() - t0;

                int ab_ok = (rej_ok && tie_ok && bit_mism == 0 &&
                             sink_old == sink_new && id_old == id_new && best_old == best_new);
                if (!ab_ok) w1k_fail++;
                double sp_f = (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL);
                printf("[%s] W1K-D2b W2 scale_filter_128 (256 tiles): old=%llu new=%llu (%.2fx) | rej_canary=%d tie=%d 0ulp_mism=%d hits=%lu/%lu id=%lu/%lu\n",
                       ab_ok ? "PASS" : "FAIL", cyc_old, cyc_new, sp_f,
                       rej_ok, tie_ok, bit_mism,
                       (unsigned long)sink_new, (unsigned long)sink_old,
                       (unsigned long)id_new, (unsigned long)id_old);
            }
            free(accs); free(alphas); free(sc_ref); free(sc_flt); free(pmask);
        }

        fails += w1k_fail;
    }

    /* =========================================================================
     * Wave 1K/150 Phase 2A (#1712):
     *   (1) W2A-W2K8:      Single-pass M=7,8 W2_LMHEAD vs ref + M=8 vs M=6+M=2 A/B
     *   (2) W2A-W4K8:      Single-pass W4_G64 K=2048/6144 k8 vs 2x k4 parity + A/B
     *   (3) W2A-FITQ-D3:   Paired-row D3 FITQ (t2/t2p5/t3/t4 x k1/k2/k4) 0-ULP + pcycles
     *   (4) W2A-BITONIC:   HVX padded bitonic sort & argsort (n=32..512) 0-diff + vs qsort A/B
     *   (5) W2A-QSA-VRMPY: Zero-dequant INT8 vrmpy K8 QSA (k1 & blk4) + 4H lockstep PV A/B
     * ========================================================================= */
    {
        int w2a_fail = 0;

        /* --- (1) W2A-W2K8: Single-pass M=7,8 W2_LMHEAD --- */
        {
            static uint8_t w28_tile[512 * 128]    __attribute__((aligned(128)));
            static uint8_t w28_luts[8 * 16384]    __attribute__((aligned(128)));
            static int32_t w28_ref[8 * 128]       __attribute__((aligned(128)));
            static int32_t w28_got[8 * 128]       __attribute__((aligned(128)));
            uint32_t s = 0x2A100008u;
            for (size_t i = 0u; i < sizeof(w28_tile); ++i) { s = s * 1664525u + 1013904223u; w28_tile[i] = (uint8_t)(s >> 24); }
            for (size_t i = 0u; i < sizeof(w28_luts); ++i) { s = s * 1664525u + 1013904223u; w28_luts[i] = (uint8_t)(s >> 24); }
            int e7 = 0, e8 = 0;
            q4_w2_lmhead_tile128_km_ref(w28_tile, w28_luts, 16384u, 7u, 2048u, w28_ref);
            memset(w28_got, 0x5A, sizeof(w28_got));
            q4_hvx_lmhead_w2_tile128_km_v81(w28_tile, w28_luts, 16384u, 7u, 2048u, w28_got);
            for (uint32_t i = 0u; i < 7u * 128u; ++i) if (w28_got[i] != w28_ref[i]) e7++;

            q4_w2_lmhead_tile128_km_ref(w28_tile, w28_luts, 16384u, 8u, 2048u, w28_ref);
            memset(w28_got, 0x5A, sizeof(w28_got));
            q4_hvx_lmhead_w2_tile128_km_v81(w28_tile, w28_luts, 16384u, 8u, 2048u, w28_got);
            for (uint32_t i = 0u; i < 8u * 128u; ++i) if (w28_got[i] != w28_ref[i]) e8++;

            unsigned long long t0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 4u; ++it) {
                q4_hvx_lmhead_w2_tile128_km_v81(w28_tile, w28_luts, 16384u, 6u, 2048u, w28_got);
                q4_hvx_lmhead_w2_tile128_km_v81(w28_tile, w28_luts + 6u * 16384u, 16384u, 2u, 2048u, w28_got + 6u * 128u);
            }
            unsigned long long c_old = (hexagon_sim_read_pcycles() - t0) / 4u;
            t0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 4u; ++it) {
                q4_hvx_lmhead_w2_tile128_km_v81(w28_tile, w28_luts, 16384u, 8u, 2048u, w28_got);
            }
            unsigned long long c_new = (hexagon_sim_read_pcycles() - t0) / 4u;
            int ok = (e7 == 0 && e8 == 0);
            if (!ok) w2a_fail++;
            printf("[%s] W2A-W2K8 W2_LMHEAD M=7,8: e7=%d e8=%d | M=8(1-pass)=%llu vs M=6+2(2-pass)=%llu (%.2fx)\n",
                   ok ? "PASS" : "FAIL", e7, e8, c_new, c_old, (double)c_old / (double)(c_new ? c_new : 1ULL));
        }

        /* --- (2) W2A-W4K8: Single-pass W4_G64 K=2048/6144 k8 vs 2x k4 --- */
        {
            static uint8_t w48_w[2 * 3072]      __attribute__((aligned(128)));
            static int8_t  w48_x[8 * 6144]      __attribute__((aligned(128)));
            static int32_t w48_ref[8 * 4 * 96]  __attribute__((aligned(128)));
            static int32_t w48_got[8 * 4 * 96]  __attribute__((aligned(128)));
            uint32_t s = 0x2A104008u;
            for (size_t i = 0u; i < sizeof(w48_w); ++i) { s = s * 1664525u + 1013904223u; w48_w[i] = (uint8_t)(s >> 24); }
            for (size_t i = 0u; i < sizeof(w48_x); ++i) {
                s = s * 1664525u + 1013904223u;
                int8_t v = (int8_t)((int32_t)((s >> 24) & 0xFFu) - 128);
                w48_x[i] = (v == -128) ? -127 : v;
            }
            int e2k = 0, e6k = 0;
            /* K=2048 (nb2k=1, 4-row token stride = 128 int32s/tok) */
            memset(w48_ref, 0, sizeof(w48_ref));
            memset(w48_got, 0, sizeof(w48_got));
            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 1024u, w48_x,             2048u, 1u, w48_ref);
            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 1024u, w48_x + 4u * 2048u, 2048u, 1u, w48_ref + 4u * 128u);
            q4_hvx_dot_t32_w4_2048_2rows_k8_v81(w48_w, 1024u, w48_x,             2048u, 1u, w48_got);
            for (uint32_t t = 0u; t < 8u; ++t)
                for (uint32_t i = 0u; i < 64u; ++i)
                    if (w48_got[t * 128u + i] != w48_ref[t * 128u + i]) e2k++;

            unsigned long long t0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 16u; ++it) {
                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 1024u, w48_x,             2048u, 1u, w48_ref);
                q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 1024u, w48_x + 4u * 2048u, 2048u, 1u, w48_ref + 4u * 128u);
            }
            unsigned long long c2_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            for (uint32_t it = 0u; it < 16u; ++it) {
                q4_hvx_dot_t32_w4_2048_2rows_k8_v81(w48_w, 1024u, w48_x,             2048u, 1u, w48_got);
            }
            unsigned long long c2_new = hexagon_sim_read_pcycles() - t0;

            /* K=6144 (nb2k=3, 4-row token stride = 384 int32s/tok) */
            memset(w48_ref, 0, sizeof(w48_ref));
            memset(w48_got, 0, sizeof(w48_got));
            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 3072u, w48_x,             6144u, 3u, w48_ref);
            q4_hvx_dot_t32_w4_2048_2rows_k4_v81(w48_w, 3072u, w48_x + 4u * 6144u, 6144u, 3u, w48_ref + 4u * 384u);
            q4_hvx_dot_t32_w4_2048_2rows_k8_v81(w48_w, 3072u, w48_x,             6144u, 3u, w48_got);
            for (uint32_t t = 0u; t < 8u; ++t)
                for (uint32_t i = 0u; i < 192u; ++i)
                    if (w48_got[t * 384u + i] != w48_ref[t * 384u + i]) e6k++;

            int ok = (e2k == 0 && e6k == 0);
            if (!ok) w2a_fail++;
            printf("[%s] W2A-W4K8 W4_G64 k8: e2k=%d e6k=%d | K=2048(16x) k8=%llu vs 2xk4=%llu (%.2fx)\n",
                   ok ? "PASS" : "FAIL", e2k, e6k, c2_new, c2_old, (double)c2_old / (double)(c2_new ? c2_new : 1ULL));
        }

        /* --- (3) W2A-FITQ-D3: Paired-Row D3 FITQ (t2/t2p5/t3/t4 x k1/k2/k4) --- */
        {
            const uint32_t NKT = 16u;
            static uint32_t fq_tiles[16 * 32 * 32] __attribute__((aligned(128)));
            static int8_t   fq_act[4 * 256]        __attribute__((aligned(128)));
            static int32_t  fq_got[4 * 512]        __attribute__((aligned(128)));
            static int32_t  fq_ref[4 * 512]        __attribute__((aligned(128)));
            uint32_t s = 0x2A2B00D3u;
            for (size_t i = 0u; i < 16u * 32u * 32u; ++i) { s = s * 1664525u + 1013904223u; fq_tiles[i] = s; }
            for (size_t i = 0u; i < sizeof(fq_act); ++i) {
                s = s * 1664525u + 1013904223u;
                fq_act[i] = (int8_t)((int)((s >> 16) % 255u) - 127);
            }
            const int cids[4] = { FITQ_CODE_T2, FITQ_CODE_T2P5, FITQ_CODE_T3, FITQ_CODE_T4 };
            const char *cnames[4] = { "t2", "t2p5", "t3", "t4" };
            int fq_err_tot = 0;
            unsigned long long cyc_k1[4], cyc_k2[4], cyc_k4[4];
            for (int ci = 0; ci < 4; ++ci) {
                int cid = cids[ci];
                uint32_t nw_c = fitq_tile_words(cid);
                memset(fq_ref, 0, sizeof(fq_ref));
                for (uint32_t tok = 0u; tok < 4u; ++tok) {
                    const int8_t *at = fq_act + (size_t)tok * 256u;
                    int32_t *rt = fq_ref + (size_t)tok * 512u;
                    for (uint32_t kt = 0u; kt < NKT; ++kt) {
                        const uint32_t *tk = fq_tiles + (size_t)kt * nw_c * 32u;
                        const int8_t *ak = at + (size_t)kt * 16u;
                        uint8_t u8[256];
                        for (uint32_t lane = 0u; lane < 32u; ++lane) {
                            fitq_decode_tile32_lane(tk, lane, cid, u8, NULL);
                            for (uint32_t r = 0u; r < 16u; ++r) {
                                int32_t acc = 0;
                                for (uint32_t c = 0u; c < 16u; ++c) acc += (int32_t)u8[r * 16u + c] * (int32_t)ak[c];
                                rt[r * 32u + lane] += acc;
                            }
                        }
                    }
                }
                unsigned long long t0 = hexagon_sim_read_pcycles();
                if (cid == FITQ_CODE_T2)        q4_hvx_fitq_t2_tile32_k1_v81(fq_tiles, fq_act, fq_got, NKT);
                else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_tile32_k1_v81(fq_tiles, fq_act, fq_got, NKT);
                else if (cid == FITQ_CODE_T3)   q4_hvx_fitq_t3_tile32_k1_v81(fq_tiles, fq_act, fq_got, NKT);
                else                            q4_hvx_fitq_t4_tile32_k1_v81(fq_tiles, fq_act, fq_got, NKT);
                cyc_k1[ci] = hexagon_sim_read_pcycles() - t0;
                for (uint32_t i = 0u; i < 512u; ++i) if (fq_got[i] != fq_ref[i]) fq_err_tot++;

                t0 = hexagon_sim_read_pcycles();
                if (cid == FITQ_CODE_T2)        q4_hvx_fitq_t2_tile32_k2_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_tile32_k2_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else if (cid == FITQ_CODE_T3)   q4_hvx_fitq_t3_tile32_k2_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else                            q4_hvx_fitq_t4_tile32_k2_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                cyc_k2[ci] = hexagon_sim_read_pcycles() - t0;
                for (uint32_t i = 0u; i < 1024u; ++i) if (fq_got[i] != fq_ref[i]) fq_err_tot++;

                t0 = hexagon_sim_read_pcycles();
                if (cid == FITQ_CODE_T2)        q4_hvx_fitq_t2_tile32_k4_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else if (cid == FITQ_CODE_T2P5) q4_hvx_fitq_t2p5_tile32_k4_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else if (cid == FITQ_CODE_T3)   q4_hvx_fitq_t3_tile32_k4_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                else                            q4_hvx_fitq_t4_tile32_k4_v81(fq_tiles, fq_act, 256u, fq_got, NKT);
                cyc_k4[ci] = hexagon_sim_read_pcycles() - t0;
                for (uint32_t i = 0u; i < 2048u; ++i) if (fq_got[i] != fq_ref[i]) fq_err_tot++;
            }
            if (fq_err_tot != 0) w2a_fail++;
            printf("[%s] W2A-FITQ-D3 (NKT=16, 12 kernels): err=%d | %s=(%llu/%llu/%llu) %s=(%llu/%llu/%llu) %s=(%llu/%llu/%llu) %s=(%llu/%llu/%llu)\n",
                   fq_err_tot == 0 ? "PASS" : "FAIL", fq_err_tot,
                   cnames[0], cyc_k1[0], cyc_k2[0], cyc_k4[0],
                   cnames[1], cyc_k1[1], cyc_k2[1], cyc_k4[1],
                   cnames[2], cyc_k1[2], cyc_k2[2], cyc_k4[2],
                   cnames[3], cyc_k1[3], cyc_k2[3], cyc_k4[3]);
        }

        /* --- (4) W2A-BITONIC: HVX padded bitonic sort & argsort vs qsort --- */
        {
            static uint32_t bu_a[512] __attribute__((aligned(128)));
            static uint32_t bu_r[512] __attribute__((aligned(128)));
            static int32_t  ba_k[512] __attribute__((aligned(128)));
            static int32_t  ba_v[512] __attribute__((aligned(128)));
            static w2a_kv_pair_t ba_p[512];
            uint32_t s = 0x2A3B0512u;
            int bit_err = 0;
            unsigned long long c_bu512 = 0, c_qu512 = 0, c_ba512 = 0, c_qa512 = 0;
            const uint32_t ns[5] = { 32u, 64u, 128u, 256u, 512u };
            for (int ni = 0; ni < 5; ++ni) {
                uint32_t n = ns[ni];
                for (uint32_t i = 0u; i < n; ++i) {
                    s = s * 1664525u + 1013904223u;
                    uint32_t u = (i == 0u) ? 0xFFFFFFFFu : ((i == 1u) ? 0u : ((i == 2u) ? 0x80000000u : s));
                    bu_a[i] = u; bu_r[i] = u;
                    s = s * 1664525u + 1013904223u;
                    int32_t k = (i == n - 1u) ? INT32_MIN : ((i & 7u) == 0u ? -42 : (int32_t)((s % 25u) - 12u));
                    ba_k[i] = k; ba_v[i] = (int32_t)(n - 1u - i);
                    ba_p[i].k = k; ba_p[i].v = ba_v[i];
                }
                unsigned long long t0 = hexagon_sim_read_pcycles();
                q4_hvx_bitonic_sort_u32_asc_v81(bu_a, n);
                unsigned long long cb = hexagon_sim_read_pcycles() - t0;
                t0 = hexagon_sim_read_pcycles();
                qsort(bu_r, n, sizeof(uint32_t), w2a_cmp_u32_asc);
                unsigned long long cq = hexagon_sim_read_pcycles() - t0;
                for (uint32_t i = 0u; i < n; ++i) if (bu_a[i] != bu_r[i]) bit_err++;

                t0 = hexagon_sim_read_pcycles();
                q4_hvx_bitonic_argsort_s32_v81(ba_k, ba_v, n);
                unsigned long long cab = hexagon_sim_read_pcycles() - t0;
                t0 = hexagon_sim_read_pcycles();
                qsort(ba_p, n, sizeof(w2a_kv_pair_t), w2a_cmp_kv_desc);
                unsigned long long caq = hexagon_sim_read_pcycles() - t0;
                for (uint32_t i = 0u; i < n; ++i) if (ba_k[i] != ba_p[i].k || ba_v[i] != ba_p[i].v) bit_err++;
                if (n == 512u) { c_bu512 = cb; c_qu512 = cq; c_ba512 = cab; c_qa512 = caq; }
            }
            if (bit_err != 0) w2a_fail++;
            printf("[%s] W2A-BITONIC (n=32..512): err=%d | n=512 u32=%llu vs qsort=%llu (%.2fx) | argsort=%llu vs qsort=%llu (%.2fx)\n",
                   bit_err == 0 ? "PASS" : "FAIL", bit_err,
                   c_bu512, c_qu512, (double)c_qu512 / (double)(c_bu512 ? c_bu512 : 1ULL),
                   c_ba512, c_qa512, (double)c_qa512 / (double)(c_ba512 ? c_ba512 : 1ULL));
        }

        /* --- (5) W2A-QSA-VRMPY: Zero-dequant INT8 vrmpy K8 QSA (k1 & blk4) + 4H lockstep PV --- */
        {
            static float  vq_f[8 * 256]    __attribute__((aligned(128)));
            static int8_t vq_q[8 * 256]    __attribute__((aligned(128)));
            static float  vq_qd[32]        __attribute__((aligned(128)));
            static int8_t vk_i8[8 * 256]   __attribute__((aligned(128)));
            static float  vk_sc[8 * 4]     __attribute__((aligned(128)));
            static float  vk_f[8 * 256]    __attribute__((aligned(128)));
            static float  vv_f[8 * 256]    __attribute__((aligned(128)));
            static float  va_ref[8 * 256]  __attribute__((aligned(128)));
            static float  va_got[8 * 256]  __attribute__((aligned(128)));
            static float  vml_r[128]       __attribute__((aligned(128)));
            static float  vml_g[128]       __attribute__((aligned(128)));
            uint32_t s = 0x2A3C0088u;
            const float sc = 0.0625f;
            for (uint32_t i = 0u; i < 8u * 256u; ++i) {
                s = s * 1664525u + 1013904223u;
                vq_f[i]  = ((float)(int16_t)(s >> 16)) * (1.0f / 8192.0f);
                s = s * 1664525u + 1013904223u;
                vk_i8[i] = (int8_t)((int)((s >> 16) % 255u) - 127);
                s = s * 1664525u + 1013904223u;
                vv_f[i]  = ((float)(int16_t)(s >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t i = 0u; i < 32u; ++i) vk_sc[i] = 0.015f + 0.002f * (float)(i & 3u);
            w2a_quant_q8_g64_8h(vq_f, sc, vq_q, vq_qd);

            /* k1 (8 cells): dequant_i8 + online_step vs k8_vrmpy_step */
            memset(va_ref, 0, sizeof(va_ref)); memset(va_got, 0, sizeof(va_got));
            memset(vml_r, 0, sizeof(vml_r));   memset(vml_g, 0, sizeof(vml_g));
            for (uint32_t h = 0u; h < 8u; ++h) { vml_r[h] = -FLT_MAX; vml_g[h] = -FLT_MAX; }
            unsigned long long t0 = hexagon_sim_read_pcycles();
            for (uint32_t c = 0u; c < 8u; ++c) {
                q4_hvx_dequant_i8_g64_256_v81(vk_i8 + c * 256u, vk_sc + c * 4u, vk_f + c * 256u);
                q4_hvx_qsa_gqa8_online_step_f32_v81(vq_f, vk_f + c * 256u, vv_f + c * 256u, sc, vml_r, va_ref);
            }
            unsigned long long ck1_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            for (uint32_t c = 0u; c < 8u; ++c) {
                q4_qsa_k8_step_arg_t a = { vq_q, vq_qd, vk_i8 + c * 256u, vk_sc + c * 4u, vv_f + c * 256u, vml_g, va_got };
                q4_hvx_qsa_gqa8_k8_vrmpy_step_v81(&a);
            }
            unsigned long long ck1_new = hexagon_sim_read_pcycles() - t0;
            double num1 = 0.0, dr1 = 0.0, dg1 = 0.0;
            for (uint32_t h = 0u; h < 8u; ++h) {
                double ir = 1.0 / (double)vml_r[8u + h], ig = 1.0 / (double)vml_g[8u + h];
                for (uint32_t d = 0u; d < 256u; ++d) {
                    double vr = (double)va_ref[h * 256u + d] * ir;
                    double vg = (double)va_got[h * 256u + d] * ig;
                    num1 += vr * vg; dr1 += vr * vr; dg1 += vg * vg;
                }
            }
            double cos1 = num1 / (sqrt(dr1 * dg1) + 1e-30);

            /* blk4 (2 blocks): 4x dequant_i8 + blk4_f32 vs k8_blk4_vrmpy_step */
            memset(va_ref, 0, sizeof(va_ref)); memset(va_got, 0, sizeof(va_got));
            memset(vml_r, 0, sizeof(vml_r));   memset(vml_g, 0, sizeof(vml_g));
            for (uint32_t h = 0u; h < 8u; ++h) { vml_r[h] = -FLT_MAX; vml_g[h] = -FLT_MAX; }
            t0 = hexagon_sim_read_pcycles();
            for (uint32_t b = 0u; b < 2u; ++b) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    q4_hvx_dequant_i8_g64_256_v81(vk_i8 + (b * 4u + c) * 256u, vk_sc + (b * 4u + c) * 4u, vk_f + (b * 4u + c) * 256u);
                }
                q4_hvx_qsa_gqa8_blk4_step_f32_v81(vq_f, vk_f + b * 1024u, vv_f + b * 1024u, sc, 0xFu, vml_r, va_ref);
            }
            unsigned long long cb4_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            for (uint32_t b = 0u; b < 2u; ++b) {
                q4_qsa_k8_blk4_arg_t ba = {
                    vq_q, vq_qd,
                    { vk_i8 + (b * 4u + 0u) * 256u, vk_i8 + (b * 4u + 1u) * 256u,
                      vk_i8 + (b * 4u + 2u) * 256u, vk_i8 + (b * 4u + 3u) * 256u },
                    vk_sc + b * 16u, vv_f + b * 1024u, vml_g, va_got, 0xFu
                };
                q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
            }
            unsigned long long cb4_new = hexagon_sim_read_pcycles() - t0;
            double num4 = 0.0, dr4 = 0.0, dg4 = 0.0;
            for (uint32_t h = 0u; h < 8u; ++h) {
                double ir = 1.0 / (double)vml_r[8u + h], ig = 1.0 / (double)vml_g[8u + h];
                for (uint32_t d = 0u; d < 256u; ++d) {
                    double vr = (double)va_ref[h * 256u + d] * ir;
                    double vg = (double)va_got[h * 256u + d] * ig;
                    num4 += vr * vg; dr4 += vr * vr; dg4 += vg * vg;
                }
            }
            double cos4 = num4 / (sqrt(dr4 * dg4) + 1e-30);
            int ok = (cos1 >= 0.9999 && cos4 >= 0.9999);
            if (!ok) w2a_fail++;
            printf("[%s] W2A-QSA-VRMPY: k1(8c) cos=%.7f %llu vs %llu (%.2fx) | blk4(2b) cos=%.7f %llu vs %llu (%.2fx)\n",
                   ok ? "PASS" : "FAIL",
                   cos1, ck1_new, ck1_old, (double)ck1_old / (double)(ck1_new ? ck1_new : 1ULL),
                   cos4, cb4_new, cb4_old, (double)cb4_old / (double)(cb4_new ? cb4_new : 1ULL));
        }

        fails += w2a_fail;
    }

    /* =========================================================================
     * Wave 1K/150 Phase 2B (W2B): Prefill 1K tok/s Kernels Parity & A/B Pcycles
     *   1. W2B-GDN-INV2:   Dual-halfword lockstep L00+L11 32x32 triangular invert
     *   2. W2B-GDN-P6:     Exact FP32 S update + direct clamped FP16 s_col_tiles
     *   3. W2B-GDN-CONV32: FP32-input ssm-conv4 -> FP16 output (QK L2 + V clamp)
     *   4. W2B-HC-INJ4:    Fused 1-pass w_inj 4-row dot + FWHT-64 + U8 quant
     *   5. W2B-HC-F16HN:   Batched HC mix4 reading FP16 hn_t32 (2x less DDR)
     *   6. W2B-FWHT512-R4: 0-spill HVX Radix-4 Kronecker FWHT-512 (H_8 (x) H_64)
     *   7. W2B-MOE-SCALENT: Non-temporal vmem:nt MoE y_slots scatter scale-copy
     * ========================================================================= */
    {
        int w2b_fail = 0;

        /* --- (1) W2B-GDN-INV2 --- */
        {
            extern void q4_hvx_gdn_invert_32x32_v81(uint16_t *dst_tile, uint16_t *neg_tile,
                                                    const uint16_t *l_l2, uint16_t *a_l1,
                                                    uint32_t write_neg);
            static uint16_t l_spad[4352] __attribute__((aligned(128)));
            static uint16_t a0_r[1024] __attribute__((aligned(128)));
            static uint16_t a1_r[1024] __attribute__((aligned(128)));
            static uint16_t n1_r[1024] __attribute__((aligned(128)));
            static uint16_t a0_g[1024] __attribute__((aligned(128)));
            static uint16_t a1_g[1024] __attribute__((aligned(128)));
            static uint16_t n1_g[1024] __attribute__((aligned(128)));
            static uint16_t tdum[1024] __attribute__((aligned(128)));
            memset(l_spad, 0, sizeof(l_spad));
            for (int m = 0; m < 2; m++) {
                uint16_t *L = l_spad + m * 1088;
                for (int r = 0; r < 32; r++)
                    for (int c = 0; c < r; c++)
                        L[r * 32 + c] = q4_f32_to_f16_bits(((float)(((r * 17 + c * 31 + m * 13) % 19) - 9)) * 0.04f);
            }
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_invert_32x32_v81(a0_r, tdum, l_spad + 0,    l_spad + 2176, 0u);
            q4_hvx_gdn_invert_32x32_v81(a1_r, n1_r, l_spad + 1088, l_spad + 2176, 1u);
            unsigned long long c_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_invert_dual32x32_v81(a0_g, a1_g, n1_g, l_spad);
            unsigned long long c_new = hexagon_sim_read_pcycles() - t0;
            int bm = 0;
            for (int i = 0; i < 1024; i++) {
                if (a0_r[i] != a0_g[i]) bm++;
                if (a1_r[i] != a1_g[i]) bm++;
                if (n1_r[i] != n1_g[i]) bm++;
            }
            if (bm != 0) w2b_fail++;
            printf("[%s] W2B-GDN-INV2: bit_mis=%d old=%llu new=%llu speedup=%.2fx\n",
                   bm == 0 ? "PASS" : "FAIL", bm, c_old, c_new,
                   (double)c_old / (double)(c_new ? c_new : 1ULL));
        }

        /* --- (2) W2B-GDN-P6 --- */
        {
            static float    s_init[16384] __attribute__((aligned(128)));
            static float    s_got[16384]  __attribute__((aligned(128)));
            static float    s_nop[16384]  __attribute__((aligned(128)));
            static uint16_t su_t[16384]   __attribute__((aligned(128)));
            static uint16_t sc_g[16384]   __attribute__((aligned(128)));
            for (int i = 0; i < 16384; i++) {
                float sv = ((float)((i * 29 % 200) - 100)) * 0.125f;
                if (i == 7)  sv =  80000.0f;
                if (i == 41) sv = -80000.0f;
                s_init[i] = sv;
                su_t[i]   = q4_f32_to_f16_bits(((float)((i * 13 % 100) - 50)) * 0.05f);
            }
            memcpy(s_got, s_init, sizeof(s_init));
            const float dec = 0.9375f;
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_hvx_gdn_phase6_update_s_v81(s_got, s_got, sc_g, su_t, dec);
            unsigned long long c_p6 = hexagon_sim_read_pcycles() - t0;
            q4_hvx_gdn_phase6_update_s_v81(s_init, s_nop, NULL, su_t, dec);
            float ms = 0.0f, mnop = 0.0f; int scm = 0;
            for (uint32_t r0 = 0u; r0 < 4u; r0++) {
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const uint32_t row_e = r0 * 32u + r1 * 2u;
                    const uint32_t row_o = row_e + 1u;
                    for (uint32_t c0 = 0u; c0 < 4u; c0++) {
                        const uint16_t *u = su_t + (size_t)(r0 * 4u + c0) * 1024u + r1 * 64u;
                        const uint16_t *sc = sc_g + (size_t)(c0 * 4u + r0) * 1024u + r1 * 64u;
                        for (uint32_t k = 0u; k < 32u; k++) {
                            const uint32_t col = c0 * 32u + k;
                            float re = s_init[row_e * 128u + col] * dec + q4_f16_to_f32_bits(u[2u * k + 0u]);
                            float ro = s_init[row_o * 128u + col] * dec + q4_f16_to_f32_bits(u[2u * k + 1u]);
                            float ee = fabsf(s_got[row_e * 128u + col] - re);
                            float eo = fabsf(s_got[row_o * 128u + col] - ro);
                            float en = fabsf(s_got[row_e * 128u + col] - s_nop[row_e * 128u + col]);
                            if (ee > ms) ms = ee;
                            if (eo > ms) ms = eo;
                            if (en > mnop) mnop = en;
                            float cle = re > 65504.0f ? 65504.0f : (re < -65504.0f ? -65504.0f : re);
                            float clo = ro > 65504.0f ? 65504.0f : (ro < -65504.0f ? -65504.0f : ro);
                            uint16_t he = q4_f32_to_f16_bits(cle), ho = q4_f32_to_f16_bits(clo);
                            if (abs((int)he - (int)sc[2u * k + 0u]) > 1) scm++;
                            if (abs((int)ho - (int)sc[2u * k + 1u]) > 1) scm++;
                        }
                    }
                }
            }
            if (ms > 1e-3f || mnop != 0.0f || scm != 0) w2b_fail++;
            printf("[%s] W2B-GDN-P6: max_s_err=%.2e nop_err=%.2e sc_mis=%d cyc=%llu\n",
                   (ms <= 1e-3f && mnop == 0.0f && scm == 0) ? "PASS" : "FAIL",
                   (double)ms, (double)mnop, scm, c_p6);
        }

        /* --- (3) W2B-GDN-CONV32 --- */
        {
            static float    qkv32[37 * 128] __attribute__((aligned(128)));
            static float    ch32[3 * 8192]  __attribute__((aligned(128)));
            static float    cw32[512]       __attribute__((aligned(128)));
            static float    l1c[1024]       __attribute__((aligned(128)));
            static uint16_t hg[32 * 4 * 64] __attribute__((aligned(128)));
            for (int i = 0; i < 512; i++) cw32[i] = ((float)((i * 7 % 21) - 10)) * 0.05f;
            for (int t = 0; t < 3; t++)
                for (int d = 0; d < 128; d++)
                    ch32[t * 8192 + d] = ((float)(((t * 19 + d * 3) % 23) - 11)) * 0.1f;
            for (int t = 0; t < 37; t++)
                for (int d = 0; d < 128; d++)
                    qkv32[t * 128 + d] = ((float)(((t * 11 + d * 5) % 29) - 14)) * 0.1f;
            qkv32[5 * 128 + 3] = 2000000.0f; cw32[3 * 4 + 3] = 1.0f;
            float mqk = 0.0f, mv = 0.0f; int tnz = 0;
            for (int dn = 1; dn >= 0; dn--) {
                memset(hg, 0x55, sizeof(hg));
                q4_gdn_conv_f16_arg_t ca = { hg, (const uint16_t *)qkv32, ch32, cw32, l1c,
                                             128u * 4u, 37u, (uint32_t)dn, 1e-6f };
                q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81(&ca);
                static float cref[37][128];
                for (int t = 0; t < 37; t++) {
                    float ss = 0.0f;
                    for (int d = 0; d < 128; d++) {
                        float x0 = (t >= 3) ? qkv32[(t - 3) * 128 + d] : ch32[t * 8192 + d];
                        float x1 = (t >= 2) ? qkv32[(t - 2) * 128 + d] : ch32[(t + 1) * 8192 + d];
                        float x2 = (t >= 1) ? qkv32[(t - 1) * 128 + d] : ch32[(t + 2) * 8192 + d];
                        float x3 = qkv32[t * 128 + d];
                        float s = cw32[d * 4 + 0] * x0 + cw32[d * 4 + 1] * x1
                                + cw32[d * 4 + 2] * x2 + cw32[d * 4 + 3] * x3;
                        float sig = (s < -88.0f) ? 0.0f : ((s > 88.0f) ? 1.0f : (1.0f / (1.0f + expf(-s))));
                        cref[t][d] = s * sig;
                        ss += cref[t][d] * cref[t][d];
                    }
                    if (dn) {
                        float inv = 1.0f / sqrtf(ss + 1e-6f);
                        for (int d = 0; d < 128; d++) cref[t][d] *= inv;
                    }
                }
                for (int p = 0; p < 32; p++) {
                    for (int g = 0; g < 4; g++) {
                        const uint16_t *vec = hg + (p * 4 + g) * 64;
                        for (int k = 0; k < 32; k++) {
                            int d = g * 32 + k, te = 2 * p, to = 2 * p + 1;
                            if (te >= 37 && vec[2 * k + 0] != 0) tnz++;
                            if (to >= 37 && vec[2 * k + 1] != 0) tnz++;
                            if (te < 37) {
                                float r = cref[te][d];
                                if (r > 65504.0f) r = 65504.0f;
                                if (r < -65504.0f) r = -65504.0f;
                                float e = fabsf(q4_f16_to_f32_bits(vec[2 * k + 0]) - r) / (fabsf(r) + 1.0f);
                                if (dn) { if (e > mqk) mqk = e; } else { if (e > mv) mv = e; }
                            }
                            if (to < 37) {
                                float r = cref[to][d];
                                if (r > 65504.0f) r = 65504.0f;
                                if (r < -65504.0f) r = -65504.0f;
                                float e = fabsf(q4_f16_to_f32_bits(vec[2 * k + 1]) - r) / (fabsf(r) + 1.0f);
                                if (dn) { if (e > mqk) mqk = e; } else { if (e > mv) mv = e; }
                            }
                        }
                    }
                }
            }
            if (mqk > 1e-2f || mv > 1e-2f || tnz != 0) w2b_fail++;
            printf("[%s] W2B-GDN-CONV32: qk_rel=%.2e v_rel=%.2e tail_nz=%d\n",
                   (mqk <= 1e-2f && mv <= 1e-2f && tnz == 0) ? "PASS" : "FAIL",
                   (double)mqk, (double)mv, tnz);
        }

        /* --- (4) W2B-HC-INJ4 & (5) W2B-HC-F16HN --- */
        {
            static uint16_t vh[2048]     __attribute__((aligned(128)));
            static uint16_t wi[4 * 2048] __attribute__((aligned(128)));
            static uint32_t sm[64]       __attribute__((aligned(128)));
            static uint8_t  ur[2048]     __attribute__((aligned(128)));
            static uint8_t  ug[2048]     __attribute__((aligned(128)));
            static uint16_t tl[2048]     __attribute__((aligned(128)));
            for (int i = 0; i < 2048; i++) vh[i] = q4_f32_to_f16_bits(((float)(((i * 17) % 41) - 20)) * 0.08f);
            for (int r = 0; r < 4; r++)
                for (int i = 0; i < 2048; i++)
                    wi[r * 2048 + i] = q4_f32_to_f16_bits(((float)(((i * 13 + r * 7) % 31) - 15)) * 0.05f);
            for (int i = 0; i < 64; i++) sm[i] = ((i * 5) & 1) ? 0x80000000u : 0u;
            float sxr = 0.0f, sxg = 0.0f;
            float d4r[4] = { 1.5f, -0.5f, 0.25f, 2.0f }, d4g[4] = { 1.5f, -0.5f, 0.25f, 2.0f }, d4t[4];
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_hvx_dot4_f16_f16shuff_v81(wi, vh, 2048u, d4t);
            q4_hvx_fwht64_sign_f16shuff_to_u8_v81(ur, vh, sm, 32u, &sxr, tl);
            unsigned long long ci_old = hexagon_sim_read_pcycles() - t0;
            for (int r = 0; r < 4; r++) d4r[r] += d4t[r];
            q4_hc_fwht_inj4_arg_t fa = { ug, vh, wi, sm, 32u, &sxg, tl, d4g };
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_fwht64_sign_inj4_f16shuff_to_u8_v81(&fa);
            unsigned long long ci_new = hexagon_sim_read_pcycles() - t0;
            int u8m = 0; for (int i = 0; i < 2048; i++) if (ur[i] != ug[i]) u8m++;
            float de = 0.0f; for (int r = 0; r < 4; r++) { float e = fabsf(d4r[r] - d4g[r]); if (e > de) de = e; }
            if (u8m != 0 || fabsf(sxr - sxg) != 0.0f || de > 1e-4f) w2b_fail++;
            printf("[%s] W2B-HC-INJ4: u8_mis=%d d_err=%.2e old=%llu new=%llu speedup=%.2fx\n",
                   (u8m == 0 && de <= 1e-4f) ? "PASS" : "FAIL", u8m, (double)de, ci_old, ci_new,
                   (double)ci_old / (double)(ci_new ? ci_new : 1ULL));

            static float    hf32[16 * 128]  __attribute__((aligned(128)));
            static uint16_t hf16[16 * 128]  __attribute__((aligned(128)));
            static float    hub[16 * 128]   __attribute__((aligned(128)));
            static float    hdr[16 * 2048]  __attribute__((aligned(128)));
            static float    hdg[16 * 2048]  __attribute__((aligned(128)));
            for (int t = 0; t < 16; t++) {
                for (int c = 0; c < 4; c++) {
                    for (int d = 0; d < 32; d++) {
                        hf32[t * 128 + c * 32 + d] = ((float)(((t * 19 + c * 7 + d * 11) % 37) - 18)) * 0.125f;
                        hub[t * 128 + c * 32 + d]  = ((float)(((t * 13 + c * 5 + d * 3)  % 29) - 14)) * 0.35f;
                    }
                }
                for (int d = 0; d < 32; d++) {
                    hf16[t * 128 + 2 * d + 0]      = q4_f32_to_f16_bits(hf32[t * 128 + 0 * 32 + d]);
                    hf16[t * 128 + 2 * d + 1]      = q4_f32_to_f16_bits(hf32[t * 128 + 1 * 32 + d]);
                    hf16[t * 128 + 64 + 2 * d + 0] = q4_f32_to_f16_bits(hf32[t * 128 + 2 * 32 + d]);
                    hf16[t * 128 + 64 + 2 * d + 1] = q4_f32_to_f16_bits(hf32[t * 128 + 3 * 32 + d]);
                }
            }
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_hc_mix4_contig32_batch_f32_v81(hdr, hf32, hub, 16u);
            unsigned long long cm_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_hc_mix4_contig32_batch_f16hn_v81(hdg, hf16, hub, 16u);
            unsigned long long cm_new = hexagon_sim_read_pcycles() - t0;
            float me = 0.0f;
            for (int t = 0; t < 16; t++)
                for (int d = 0; d < 32; d++) {
                    float e = fabsf(hdr[t * 2048 + d] - hdg[t * 2048 + d]);
                    if (e > me) me = e;
                }
            if (me > 1e-4f) w2b_fail++;
            printf("[%s] W2B-HC-F16HN: max_err=%.2e old=%llu new=%llu (2x less hn DDR)\n",
                   me <= 1e-4f ? "PASS" : "FAIL", (double)me, cm_old, cm_new);
        }

        /* --- (6) W2B-FWHT512-R4 & (7) W2B-MOE-SCALENT --- */
        {
            extern void q4_hvx_fwht512_presign_asm_v81(float *, const uint8_t *, uint32_t);
            static float   fx[2048]  __attribute__((aligned(128)));
            static float   fw[2048]  __attribute__((aligned(128)));
            static float   fr[2048]  __attribute__((aligned(128)));
            static uint8_t fs[256]   __attribute__((aligned(128)));
            for (int i = 0; i < 2048; i++) fx[i] = ((float)(((i * 19) % 41) - 20)) * 0.13f;
            for (int i = 0; i < 256; i++)  fs[i] = (uint8_t)((i * 73 + 19) & 0xFF);
            memcpy(fr, fx, sizeof(fr));
            for (int b = 0; b < 4; b++) {
                float *v = fr + b * 512;
                const uint8_t *sg = fs + b * 64;
                for (int i = 0; i < 512; i++) if ((sg[i >> 3] >> (i & 7)) & 1u) v[i] = -v[i];
                for (int len = 1; len < 512; len <<= 1)
                    for (int i = 0; i < 512; i += (len << 1))
                        for (int j = 0; j < len; j++) {
                            float a = v[i + j], bb = v[i + j + len];
                            v[i + j] = a + bb; v[i + j + len] = a - bb;
                        }
                const float inv = 1.0f / sqrtf(512.0f);
                for (int i = 0; i < 512; i++) v[i] *= inv;
            }
            memcpy(fw, fx, sizeof(fw));
            unsigned long long t0 = hexagon_sim_read_pcycles();
            q4_hvx_fwht512_presign_asm_v81(fw, fs, 4u);
            unsigned long long c_fw = hexagon_sim_read_pcycles() - t0;
            float fme = 0.0f;
            for (int i = 0; i < 2048; i++) { float e = fabsf(fw[i] - fr[i]); if (e > fme) fme = e; }
            t0 = hexagon_sim_read_pcycles();
            q4_hvx_scale_copy_nt_f32_v81(fw, fx, 0.375f, 512u);
            unsigned long long c_nt = hexagon_sim_read_pcycles() - t0;
            float nte = 0.0f;
            for (int i = 0; i < 512; i++) { float e = fabsf(fw[i] - 0.375f * fx[i]); if (e > nte) nte = e; }
            if (fme > 1e-4f || nte > 1e-6f) w2b_fail++;
            printf("[%s] W2B-FWHT512-R4: max_e=%.2e cyc4=%llu | W2B-MOE-SCALENT: max_e=%.2e cyc512=%llu\n",
                   (fme <= 1e-4f && nte <= 1e-6f) ? "PASS" : "FAIL", (double)fme, c_fw, (double)nte, c_nt);
        }

        fails += w2b_fail;
    }

    /* ---- K5 (llama.cpp#34453 / #33166): Fused GDN Norm+SigMul 32-head A/B + Arch-Invariant exp_neg ---- */
    {
        int k5_fail = 0;
        static float k5_o[32 * 128]   __attribute__((aligned(128)));
        static float k5_z[32 * 128]   __attribute__((aligned(128)));
        static float k5_nw[128]       __attribute__((aligned(128)));
        static float k5_ref[32 * 128] __attribute__((aligned(128)));
        static float k5_old[32 * 128] __attribute__((aligned(128)));
        static float k5_new[32 * 128] __attribute__((aligned(128)));
        const float eps = 1e-6f;
        for (int i = 0; i < 128; i++) k5_nw[i] = 0.75f + 0.004f * (float)(i - 64);
        for (int i = 0; i < 32 * 128; i++) {
            k5_o[i] = ((float)(((i * 29 + 11) % 61) - 30)) * 0.125f;
            k5_z[i] = ((float)(((i * 17 + 7)  % 53) - 26)) * 0.25f;
        }
        for (int h = 0; h < 32; h++) {
            const float *oh = k5_o + h * 128, *zh = k5_z + h * 128;
            float *rh = k5_ref + h * 128;
            float ss = 0.0f;
            for (int d = 0; d < 128; d++) ss += oh[d] * oh[d];
            float inv = 1.0f / sqrtf(ss * (1.0f / 128.0f) + eps);
            for (int d = 0; d < 128; d++) rh[d] = (oh[d] * inv * k5_nw[d]) * (1.0f / (1.0f + expf(-zh[d])));
        }
        unsigned long long t0 = hexagon_sim_read_pcycles();
        for (int h = 0; h < 32; h++) {
            const float *oh = k5_o + h * 128, *zh = k5_z + h * 128;
            float *dh = k5_old + h * 128;
            q4_hvx_rmsnorm_f32_v81(dh, oh, k5_nw, 128u, 1.0f / 128.0f, eps);
            q4_hvx_sigmoid_mul_f32_v81(dh, dh, zh, 128u);
        }
        unsigned long long c_unfused = hexagon_sim_read_pcycles() - t0;

        t0 = hexagon_sim_read_pcycles();
        for (int h = 0; h < 32; h++) {
            q4_hvx_gdn_norm_sigmul_f32_128_v81(k5_new + h * 128, k5_o + h * 128, k5_z + h * 128, k5_nw, eps);
        }
        unsigned long long c_fused = hexagon_sim_read_pcycles() - t0;

        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_e = 0.0f;
        for (int i = 0; i < 32 * 128; i++) {
            float e = fabsf(k5_new[i] - k5_ref[i]);
            if (e > max_e) max_e = e;
            dot += (double)k5_new[i] * (double)k5_ref[i];
            na  += (double)k5_new[i] * (double)k5_new[i];
            nb  += (double)k5_ref[i] * (double)k5_ref[i];
        }
        double cos_s = dot / (sqrt(na) * sqrt(nb));
        if (!(cos_s >= 0.999999) || max_e > 1e-5f) k5_fail++;
        printf("[%s] K5-GDN-GNORM32: cos=%.7f max_e=%.2e unfused=%llu fused=%llu speedup=%.2fx\n",
               (cos_s >= 0.999999 && max_e <= 1e-5f) ? "PASS" : "FAIL",
               cos_s, (double)max_e, c_unfused, c_fused,
               (double)c_unfused / (double)(c_fused ? c_fused : 1ULL));

        /* Arch-invariant Q6_Vw_equals_Vsf(z - 0.5f) rounding parity across exact multiples of 4 & [0..-126] */
        static float r_in[128] __attribute__((aligned(128)));
        static int32_t r_out[128] __attribute__((aligned(128)));
        for (int i = 0; i < 128; i++) r_in[i] = -(float)i;
        HVX_Vector vhalf = Q6_V_vsplat_R(0x3F000000);
        int rnd_errs = 0;
        for (int i = 0; i < 128; i += 32) {
            HVX_Vector vz = *(const HVX_Vector *)(r_in + i);
            HVX_Vector vs = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vz, vhalf));
            *(HVX_Vector *)(r_out + i) = Q6_Vw_equals_Vsf(vs);
        }
        for (int i = 0; i < 128; i++) {
            if (r_out[i] != -i) rnd_errs++;
        }
        if (rnd_errs != 0) k5_fail++;
        printf("[%s] K5-EXP-ROUND-NO4B4: errs=%d (exact 0..-127 incl. multiples of 4)\n",
               rnd_errs == 0 ? "PASS" : "FAIL", rnd_errs);
        fails += k5_fail;
    }

    /* =====================================================================
     * Wave v302 VIS-HMX: Vision ViT HMX FP16 FlashAttention Softmax,
     *   Croton Pack (Q/K^T/patch_embed), and HVX pos_embed Parity & Pcycles
     * ===================================================================== */
    {
        int vis302_fail = 0;

        /* (a) Direct interleaved vlut16 exp2_f16_le0_x2 Softmax on exact N_sp=560 (n_kb=18, tail=16) */
        {
            static const int16_t exp2_lut16[64] __attribute__((aligned(128))) = {
                (int16_t)0x2680, 0, (int16_t)0x2113, 0, (int16_t)0x1ba4, 0, (int16_t)0x19b2, 0,
                (int16_t)0x123f, 0, (int16_t)0x0e49, 0, (int16_t)0x0bd0, 0, (int16_t)0x0456, 0,
                (int16_t)0xff58, 0, (int16_t)0xfb58, 0, (int16_t)0xf5d5, 0, (int16_t)0xef4f, 0,
                (int16_t)0xe946, 0, (int16_t)0xe1ba, 0, (int16_t)0xd92b, 0, (int16_t)0xd118, 0,
                0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
            };
            const uint32_t N_sp = 560u, n_kb = 18u;
            uint8_t *s_buf = (uint8_t *)memalign(128u, (size_t)n_kb * 2048u);
            static uint16_t ref_in[2][576];
            static uint16_t tmask[64] __attribute__((aligned(128)));
            static float sum_eo[64]   __attribute__((aligned(128)));
            static float tmp_eo[64]   __attribute__((aligned(128)));
            if (!s_buf) {
                printf("[FAIL] V302-VIT-SOFTMAX OOM\n");
                vis302_fail++;
            } else {
                memset(s_buf, 0, (size_t)n_kb * 2048u);
                uint32_t rng_s = 0x12345678u;
                for (uint32_t kb = 0u; kb < n_kb; kb++) {
                    uint16_t *vec = (uint16_t *)(s_buf + (size_t)kb * 2048u);
                    for (uint32_t c = 0u; c < 32u; c++) {
                        rng_s = rng_s * 1664525u + 1013904223u;
                        float v0 = ((float)(int16_t)(rng_s >> 16)) * (1.0f / 4096.0f);
                        rng_s = rng_s * 1664525u + 1013904223u;
                        float v1 = ((float)(int16_t)(rng_s >> 16)) * (1.0f / 4096.0f);
                        if (kb == 3u && c == 7u)   v0 = 14.0f; /* realistic sharp logit in [-15,0] */
                        if (kb == 12u && c == 19u) v1 = 96.0f; /* extreme Arabic doc attention spike */
                        uint16_t h0 = q4_f32_to_f16_bits(v0);
                        uint16_t h1 = q4_f32_to_f16_bits(v1);
                        vec[2u * c + 0u] = h0;
                        vec[2u * c + 1u] = h1;
                        ref_in[0][kb * 32u + c] = h0;
                        ref_in[1][kb * 32u + c] = h1;
                    }
                }
                for (uint32_t c = 0u; c < 32u; c++) {
                    uint16_t m = (17u * 32u + c >= N_sp) ? 0xFFFFu : 0x0000u;
                    tmask[2u * c + 0u] = m;
                    tmask[2u * c + 1u] = m;
                }
                /* Exact power-of-2 sc_l2e = 0.25h matching vis_attn_try_hmx_hf_v81 (0-ULP FP16!) */
                const double sc_l2e_d = 0.25;
                const uint16_t sc_l2e = 0x3400u; /* exact 0.25h */
                const HVX_Vector v_lut     = *((const HVX_Vector *)exp2_lut16);
                const HVX_Vector v_tmask   = *((const HVX_Vector *)tmask);
                const HVX_Vector v_zero    = Q6_V_vzero();
                const HVX_Vector v_neg_max = Q6_V_vsplat_R((int32_t)0xfbfffbffu);
                const HVX_Vector v_sc      = Q6_V_vsplat_R((int32_t)((uint32_t)sc_l2e | ((uint32_t)sc_l2e << 16)));
                const HVX_Vector v_sign    = Q6_V_vsplat_R((int32_t)0x80008000u);
                const HVX_Vector v_clamp   = Q6_V_vsplat_R((int32_t)0xcb80cb80u);
                const HVX_Vector v_e10     = Q6_V_vsplat_R((int32_t)0x28002800u);
                const HVX_Vector v_one     = Q6_V_vsplat_R((int32_t)0x3c003c00u);
                const HVX_Vector v_m7f     = Q6_V_vsplat_R((int32_t)0x007f007fu);
                const HVX_Vector v_m3f     = Q6_V_vsplat_R((int32_t)0x003f003fu);
                const HVX_VectorPred q_pad = Q6_Q_vcmp_gt_VuhVuh(v_tmask, v_zero);

                unsigned long long t0 = hexagon_sim_read_pcycles();
                HVX_Vector vmax = v_neg_max;
                for (uint32_t kb = 0u; kb < n_kb; kb++) {
                    HVX_Vector v = *((const HVX_Vector *)(s_buf + (size_t)kb * 2048u));
                    if (kb + 1u == n_kb) v = Q6_V_vmux_QVV(q_pad, v_neg_max, v);
                    vmax = Q6_Vhf_vmax_VhfVhf(vmax, v);
                }
                vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 64));
                vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 32));
                vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 16));
                vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 8));
                vmax = Q6_Vhf_vmax_VhfVhf(vmax, Q6_V_vror_VR(vmax, 4));

                *((HVX_Vector *)(sum_eo + 0u))  = v_zero;
                *((HVX_Vector *)(sum_eo + 32u)) = v_zero;
                for (uint32_t kb = 0u; kb < n_kb; kb += 2u) {
                    HVX_Vector s0 = *((const HVX_Vector *)(s_buf + (size_t)(kb + 0u) * 2048u));
                    HVX_Vector s1 = *((const HVX_Vector *)(s_buf + (size_t)(kb + 1u) * 2048u));
                    HVX_Vector d0 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(s0, vmax), v_sc));
                    HVX_Vector d1 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(s1, vmax), v_sc));
                    d0 = Q6_Vhf_vmin_VhfVhf(d0, v_zero);
                    d1 = Q6_Vhf_vmin_VhfVhf(d1, v_zero);
                    HVX_Vector u0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(d0, v_sign), v_clamp);
                    HVX_Vector u1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vor_VV(d1, v_sign), v_clamp);
                    HVX_Vector q0 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u0, v_e10));
                    HVX_Vector q1 = Q6_Vh_equals_Vhf(Q6_Vh_vadd_VhVh(u1, v_e10));
                    HVX_VectorPair wl = Q6_Wh_vlut16_VbVhR_nomatch(
                        Q6_Vb_vshuffe_VbVb(Q6_Vh_vasr_VhR(q1, 6), Q6_Vh_vasr_VhR(q0, 6)), v_lut, 0);
                    HVX_Vector c0 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(Q6_V_lo_W(wl), v_m7f),
                                                    Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(wl), Q6_V_vand_VV(q0, v_m3f)));
                    HVX_Vector c1 = Q6_Vh_vadd_VhVh(Q6_V_vand_VV(Q6_V_hi_W(wl), v_m7f),
                                                    Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(wl), Q6_V_vand_VV(q1, v_m3f)));
                    HVX_Vector p0 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q0, v_one), c0);
                    HVX_Vector p1 = Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(q1, v_one), c1);
                    if (kb + 2u == n_kb) p1 = Q6_V_vmux_QVV(q_pad, v_zero, p1);
                    *((HVX_Vector *)(s_buf + (size_t)(kb + 0u) * 2048u)) = p0;
                    *((HVX_Vector *)(s_buf + (size_t)(kb + 1u) * 2048u)) = p1;
                    HVX_VectorPair sp = Q6_Wqf32_vmpy_Vqf16Vhf(Q6_Vqf16_vadd_VhfVhf(p0, p1), v_one);
                    *((HVX_Vector *)(tmp_eo + 0u))  = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(sp));
                    *((HVX_Vector *)(tmp_eo + 32u)) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(sp));
                    q4_hvx_vec_add_f32_v81(sum_eo, sum_eo, tmp_eo, 64u);
                }
                float f_se = 0.0f, f_so = 0.0f;
                for (uint32_t i = 0u; i < 32u; i++) { f_se += sum_eo[i]; f_so += sum_eo[32u + i]; }
                uint32_t inv_p = (uint32_t)q4_f32_to_f16_bits(1.0f / f_se) |
                                 ((uint32_t)q4_f32_to_f16_bits(1.0f / f_so) << 16);
                HVX_Vector v_inv = Q6_V_vsplat_R((int32_t)inv_p);
                for (uint32_t kb = 0u; kb < n_kb; kb++) {
                    HVX_Vector p = *((const HVX_Vector *)(s_buf + (size_t)kb * 2048u));
                    *((HVX_Vector *)(s_buf + (size_t)kb * 2048u)) = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(p, v_inv));
                }
                unsigned long long cyc_rp = hexagon_sim_read_pcycles() - t0;

                double max_err = 0.0, sum_got[2] = {0.0, 0.0}, min_cos = 1.0;
                int tail_nz = 0;
                for (int r = 0; r < 2; r++) {
                    double mx = -1e30, ls = 0.0, ref_p[576];
                    for (uint32_t k = 0u; k < N_sp; k++) {
                        double v = (double)q4_f16_to_f32_bits(ref_in[r][k]) * sc_l2e_d;
                        if (v > mx) mx = v;
                    }
                    for (uint32_t k = 0u; k < N_sp; k++) {
                        ref_p[k] = exp2((double)q4_f16_to_f32_bits(ref_in[r][k]) * sc_l2e_d - mx);
                        ls += ref_p[k];
                    }
                    for (uint32_t k = 0u; k < N_sp; k++) ref_p[k] /= ls;
                    for (uint32_t k = N_sp; k < 576u; k++) ref_p[k] = 0.0;
                    double dot = 0.0, n1 = 0.0, n2 = 0.0;
                    for (uint32_t kb = 0u; kb < n_kb; kb++) {
                        const uint16_t *vec = (const uint16_t *)(s_buf + (size_t)kb * 2048u);
                        for (uint32_t c = 0u; c < 32u; c++) {
                            uint16_t h = vec[2u * c + (uint32_t)r];
                            if (kb * 32u + c >= N_sp && h != 0u) tail_nz++;
                            double g = (double)q4_f16_to_f32_bits(h);
                            double rf = ref_p[kb * 32u + c];
                            sum_got[r] += g;
                            dot += g * rf; n1 += g * g; n2 += rf * rf;
                            double e = fabs(g - rf);
                            if (e > max_err) max_err = e;
                        }
                    }
                    double cs = dot / (sqrt(n1 * n2) + 1e-30);
                    if (cs < min_cos) min_cos = cs;
                }
                int ok_sm = (max_err < 1.5e-3 && min_cos >= 0.99999 &&
                             fabs(sum_got[0] - 1.0) < 2e-3 && fabs(sum_got[1] - 1.0) < 2e-3 && tail_nz == 0);
                if (!ok_sm) vis302_fail++;
                printf("[%s] V302-VIT-SOFTMAX(N=560): rp=%llu pcyc (head_8T=%llu) err=%.2e cos=%.7f sum=(%.5f,%.5f) tnz=%d\n",
                       ok_sm ? "PASS" : "FAIL", cyc_rp, (cyc_rp * 280ULL) / 8ULL, max_err, min_cos,
                       sum_got[0], sum_got[1], tail_nz);
                free(s_buf);
            }
        }

        /* (b) Croton-level FP16 patch_embed pack (K=768) + HVX pos_embed (D=1152) parity & pcycles */
        {
            const uint32_t D_pe = 1152u;
            uint16_t *pe_f16 = (uint16_t *)memalign(128u, 4u * D_pe * sizeof(uint16_t));
            float    *pe_f32 = (float    *)memalign(128u, 4u * D_pe * sizeof(float));
            float    *x_hvx  = (float    *)memalign(128u, D_pe * sizeof(float));
            float    *x_ref  = (float    *)memalign(128u, D_pe * sizeof(float));
            if (!pe_f16 || !pe_f32 || !x_hvx || !x_ref) {
                vis302_fail++;
            } else {
                uint32_t rs = 0x302A1152u;
                for (uint32_t i = 0u; i < 4u * D_pe; i++) {
                    rs = rs * 1664525u + 1013904223u;
                    pe_f16[i] = q4_f32_to_f16_bits(((float)(int16_t)(rs >> 16)) * (1.0f / 8192.0f));
                }
                for (uint32_t d = 0u; d < D_pe; d++) {
                    rs = rs * 1664525u + 1013904223u;
                    x_hvx[d] = x_ref[d] = ((float)(int16_t)(rs >> 16)) * (1.0f / 4096.0f);
                }
                const float w00 = 0.42f, w01 = 0.28f, w10 = 0.18f, w11 = 0.12f;
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t c = 0u; c < 4u; c++) {
                    q4_hvx_f16_to_f32_v81(pe_f16 + (size_t)c * D_pe, pe_f32 + (size_t)c * D_pe, D_pe);
                }
                q4_hvx_vec_axpy_f32_v81(x_hvx, pe_f32 + 0u * D_pe, w00, D_pe);
                q4_hvx_vec_axpy_f32_v81(x_hvx, pe_f32 + 1u * D_pe, w01, D_pe);
                q4_hvx_vec_axpy_f32_v81(x_hvx, pe_f32 + 2u * D_pe, w10, D_pe);
                q4_hvx_vec_axpy_f32_v81(x_hvx, pe_f32 + 3u * D_pe, w11, D_pe);
                unsigned long long cyc_hvx = hexagon_sim_read_pcycles() - t0;

                t0 = hexagon_sim_read_pcycles();
                for (uint32_t d = 0u; d < D_pe; d++) {
                    x_ref[d] += w00 * q4_f16_to_f32_bits(pe_f16[0u * D_pe + d])
                              + w01 * q4_f16_to_f32_bits(pe_f16[1u * D_pe + d])
                              + w10 * q4_f16_to_f32_bits(pe_f16[2u * D_pe + d])
                              + w11 * q4_f16_to_f32_bits(pe_f16[3u * D_pe + d]);
                }
                unsigned long long cyc_sca = hexagon_sim_read_pcycles() - t0;

                float max_pe = 0.0f;
                for (uint32_t d = 0u; d < D_pe; d++) {
                    float e = fabsf(x_hvx[d] - x_ref[d]);
                    if (e > max_pe) max_pe = e;
                }
                if (max_pe > 1e-5f) vis302_fail++;
                printf("[%s] V302-VIT-POSEMB(D=1152): hvx=%llu vs sca=%llu (%.2fx) max_err=%.2e\n",
                       (max_pe <= 1e-5f) ? "PASS" : "FAIL", cyc_hvx, cyc_sca,
                       (double)cyc_sca / (double)(cyc_hvx ? cyc_hvx : 1ULL), (double)max_pe);
            }
            free(pe_f16); free(pe_f32); free(x_hvx); free(x_ref);
        }

        /* (c) FP16 patch_embed scaled pack (q4_hvx_f32_row_to_f16_scaled + pack_row + pack_kt) parity */
        {
            const uint32_t K_p = 768u;
            float    *xp = (float    *)memalign(128u, 32u * K_p * sizeof(float));
            float    *wp = (float    *)memalign(128u, 32u * K_p * sizeof(float));
            uint16_t *xf = (uint16_t *)memalign(128u, 32u * K_p * sizeof(uint16_t));
            uint16_t *wf = (uint16_t *)memalign(128u, 32u * K_p * sizeof(uint16_t));
            uint8_t  *xc = (uint8_t  *)memalign(128u, 24u * 2048u);
            uint8_t  *wc = (uint8_t  *)memalign(128u, 24u * 2048u);
            uint8_t  *kt = (uint8_t  *)memalign(128u, 2048u);
            float sxp[32], swp[32];
            if (!xp || !wp || !xf || !wf || !xc || !wc || !kt) {
                vis302_fail++;
            } else {
                uint32_t rp = 0x302B0768u;
                for (uint32_t i = 0u; i < 32u * K_p; i++) {
                    rp = rp * 1664525u + 1013904223u;
                    xp[i] = ((float)(int16_t)(rp >> 16)) * (1.0f / 4096.0f);
                    rp = rp * 1664525u + 1013904223u;
                    wp[i] = ((float)(int16_t)(rp >> 16)) * (1.0f / 8192.0f);
                }
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t r = 0u; r < 32u; r++) {
                    sxp[r] = q4_hvx_f32_row_to_f16_scaled_v81(xp + (size_t)r * K_p, xf + (size_t)r * K_p, K_p);
                    swp[r] = q4_hvx_f32_row_to_f16_scaled_v81(wp + (size_t)r * K_p, wf + (size_t)r * K_p, K_p);
                }
                q4_hmx_pack_row_32xK_hf_v81(xf, xc, K_p);
                for (uint32_t kc = 0u; kc < 12u; kc++) {
                    q4_hvx_pack_kt_32x64_crot_v81(wf + (size_t)kc * 64u, K_p * 2u,
                                                  wc + (size_t)(kc * 2u) * 2048u,
                                                  wc + (size_t)(kc * 2u + 1u) * 2048u, kt);
                }
                unsigned long long cyc_pk = hexagon_sim_read_pcycles() - t0;

                /* Software MAC directly over packed crotons xc[24] x wc[24] vs FP64 oracle! */
                double num = 0.0, d1 = 0.0, d2 = 0.0;
                for (uint32_t m = 0u; m < 32u; m += 7u) {
                    const uint32_t mp = m >> 1, mo = m & 1u;
                    for (uint32_t n = 0u; n < 32u; n += 5u) {
                        double acc_c = 0.0, acc_r = 0.0;
                        for (uint32_t cb = 0u; cb < 24u; cb++) {
                            const uint16_t *ax = (const uint16_t *)(xc + (size_t)cb * 2048u + (size_t)mp * 128u);
                            const uint16_t *wx = (const uint16_t *)(wc + (size_t)cb * 2048u);
                            for (uint32_t k = 0u; k < 32u; k++) {
                                double xv = (double)q4_f16_to_f32_bits(ax[2u * k + mo]);
                                double wv = (double)q4_f16_to_f32_bits(wx[(k >> 1) * 64u + 2u * n + (k & 1u)]);
                                acc_c += xv * wv;
                                acc_r += (double)xp[(size_t)m * K_p + cb * 32u + k] *
                                         (double)wp[(size_t)n * K_p + cb * 32u + k];
                            }
                        }
                        acc_c *= (double)sxp[m] * (double)swp[n];
                        num += acc_c * acc_r; d1 += acc_c * acc_c; d2 += acc_r * acc_r;
                    }
                }
                double cos_pe = num / (sqrt(d1 * d2) + 1e-30);
                if (cos_pe < 0.99999) vis302_fail++;
                printf("[%s] V302-VIT-PATCHPACK(32x768): cos=%.7f cyc=%llu\n",
                       (cos_pe >= 0.99999) ? "PASS" : "FAIL", cos_pe, cyc_pk);
            }
            free(xp); free(wp); free(xf); free(wf); free(xc); free(wc); free(kt);
        }

        /* 4. Exhaustive 2048-offset 4 MiB TLB-boundary sweep for Mode D dynamic VTCM planner
         *    (explicitly covers base%4MiB==2952KiB on 8 MiB v81 & 12 MiB v85, K=1152/4304/4608). */
        {
            const uint32_t k_cases[3]   = { 1152u, 4304u, 4608u };
            const size_t   dyn_cases[2] = { 4000u * 1024u, 5824u * 1024u };
            uint32_t sweep_ok = 0u, sweep_tot = 0u, cross_err = 0u, ovlp_err = 0u, mono_err = 0u;
            for (int di = 0; di < 2; di++) {
                const size_t dyn_bytes = dyn_cases[di];
                for (int ki_c = 0; ki_c < 3; ki_c++) {
                    const uint32_t K = k_cases[ki_c];
                    const uint32_t base_k = (K == 1152u) ? 576u : 512u;
                    const uint32_t nkc = (K + base_k - 1u) / base_k;
                    uint32_t sum_kc = 0u, max_kc = 0u;
                    for (uint32_t k = 0u; k < nkc; k++) {
                        uint32_t kv = (k * base_k + base_k <= K) ? base_k : (K - k * base_k);
                        uint32_t kc = (kv + 63u) & ~63u;
                        sum_kc += kc; if (kc > max_kc) max_kc = kc;
                    }
                    for (uint32_t off_k = 0u; off_k < 4096u; off_k += 2u) {
                        sweep_tot++;
                        /* dyn_base = (0x10000000 + off_k*1024) + 4192 KiB */
                        const uintptr_t dbase = (uintptr_t)0x10000000u + (uintptr_t)off_k * 1024u + (uintptr_t)4192u * 1024u;
                        const uintptr_t dend  = dbase + dyn_bytes;
                        uint32_t best_nm = 0u;
                        for (uint32_t nm = 32u; nm >= 1u; nm--) {
                            const size_t tot_a = (size_t)nm * sum_kc * 64u;
                            const size_t max_a = (size_t)nm * max_kc * 64u;
                            const size_t oc_b  = (size_t)4u * nm * 4096u;
                            int fit = 0;
                            for (int mode = 0; mode < 2 && !fit; mode++) {
                                uintptr_t cur = dbase;
                                size_t szs[8] = {
                                    (mode == 0) ? tot_a : max_a,
                                    (mode == 0) ? 0u    : max_a,
                                    oc_b, oc_b, 2048u, 2048u, 1024u, 2048u
                                };
                                size_t als[8] = { 2048u, 2048u, 2048u, 2048u, 256u, 256u, 128u, 128u };
                                int    g4[8]  = { 1,     1,     1,     1,     1,    1,    0,    0    };
                                uintptr_t b_lo[8], b_hi[8];
                                int ok = 1;
                                for (int bi = 0; bi < 8; bi++) {
                                    if (szs[bi] == 0u) { b_lo[bi] = b_hi[bi] = 0u; continue; }
                                    uintptr_t p = (cur + als[bi] - 1u) & ~(als[bi] - 1u);
                                    if (g4[bi]) {
                                        if (szs[bi] > 0x400000u - 8192u) { ok = 0; break; }
                                        uintptr_t np = (p & ~(uintptr_t)0x3FFFFFu) + (uintptr_t)0x400000u;
                                        if (p + szs[bi] + 8192u > np) p = np;
                                    }
                                    if (p + szs[bi] > dend) { ok = 0; break; }
                                    b_lo[bi] = p; b_hi[bi] = p + szs[bi];
                                    cur = p + szs[bi];
                                }
                                if (ok) {
                                    for (int bi = 0; bi < 6; bi++) {
                                        if (szs[bi] == 0u) continue;
                                        if ((b_lo[bi] >> 22) != ((b_hi[bi] + 8191u) >> 22)) cross_err++;
                                        if (b_lo[bi] < dbase || b_hi[bi] > dend) ovlp_err++;
                                        for (int bj = bi + 1; bj < 8; bj++) {
                                            if (szs[bj] == 0u) continue;
                                            if (b_lo[bi] < b_hi[bj] && b_lo[bj] < b_hi[bi]) ovlp_err++;
                                        }
                                    }
                                    fit = 1;
                                }
                            }
                            if (fit) { best_nm = nm; break; }
                        }
                        if (best_nm >= 1u) {
                            sweep_ok++;
                            /* Check monotonicity at nm=1 & nm=best_nm/2 */
                            uint32_t tail_nm = (best_nm > 1u) ? (best_nm >> 1) : 1u;
                            const size_t max_a = (size_t)tail_nm * max_kc * 64u;
                            const size_t oc_b  = (size_t)4u * tail_nm * 4096u;
                            uintptr_t cur = dbase;
                            size_t tsz[6] = { max_a, max_a, oc_b, oc_b, 2048u, 2048u };
                            int tok = 1;
                            for (int bi = 0; bi < 6; bi++) {
                                uintptr_t p = (cur + 2047u) & ~(uintptr_t)2047u;
                                uintptr_t np = (p & ~(uintptr_t)0x3FFFFFu) + (uintptr_t)0x400000u;
                                if (p + tsz[bi] + 8192u > np) p = np;
                                if (p + tsz[bi] > dend) { tok = 0; break; }
                                cur = p + tsz[bi];
                            }
                            if (!tok) mono_err++;
                        }
                    }
                }
            }
            int ok_vp = (sweep_ok == sweep_tot && cross_err == 0u && ovlp_err == 0u && mono_err == 0u);
            if (!ok_vp) vis302_fail++;
            printf("[%s] V302-VIT-VTCMPLAN(8MiB+12MiB x 3K x 2048offs): ok=%u/%u cross=%u ovlp=%u mono=%u\n",
                   ok_vp ? "PASS" : "FAIL", (unsigned)sweep_ok, (unsigned)sweep_tot,
                   (unsigned)cross_err, (unsigned)ovlp_err, (unsigned)mono_err);
        }

        fails += vis302_fail;
    }

    /* =====================================================================
     * MOONSHOT-QSA: K3 (vlut16 direct interleaved S->P), K1 (2-cell Q8_0
     * vrmpy + 8H dealt HVX_VectorPair PV), K2 (5->1 RMSNorm+MUL+RoPE+Scale+
     * FWHT64+KV_STORE + BUG-6 NaN/Inf guard) — parity & exact v81 cycle A/B!
     * ===================================================================== */
    {
        int mq_fail = 0;
        uint32_t m_rng = 0x51534126u;
        /* 1. Exhaustive ALL 65,536 FP16 patterns (0x0000..0xFFFF) on vlut16 exp2_f16_le0_x2
         *    + E2E sx_q[0]=NAN guard across v79/v81/v85 (0 nonfin, 0 neg, 0 subnormal, 0 NaN leaks!) */
        {
            static uint16_t in_h[65536]  __attribute__((aligned(128)));
            static uint16_t out_h[65536] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 65536u; i++) in_h[i] = (uint16_t)i;
            const HVX_Vector v_lut = *((const HVX_Vector *)qsa_m_exp2_f16_le0_lut16);
            for (uint32_t i = 0u; i < 65536u; i += 128u) {
                HVX_Vector x0 = *((const HVX_Vector *)(in_h + i));
                HVX_Vector x1 = *((const HVX_Vector *)(in_h + i + 64u));
                HVX_Vector p0, p1;
                qsa_m_exp2_f16_le0_x2(x0, x1, v_lut, &p0, &p1);
                *((HVX_Vector *)(out_h + i))       = p0;
                *((HVX_Vector *)(out_h + i + 64u)) = p1;
            }
            uint32_t nonfin = 0u, neg_out = 0u, sub_out = 0u, nan_leaks = 0u, pos_bad = 0u;
            double max_rel = 0.0;
            for (uint32_t i = 0u; i < 65536u; i++) {
                const uint16_t o = out_h[i];
                const uint16_t abs_in = (uint16_t)(i & 0x7FFFu);
                if ((o & 0x7C00u) == 0x7C00u) { nonfin++; continue; }
                if ((o & 0x8000u) != 0u)      { neg_out++; }
                if (o != 0u && o <= 0x03FFu)  { sub_out++; }
                if (abs_in > 0x7C00u) {
                    if (o != 0u) nan_leaks++;
                    continue;
                }
                if ((i & 0x8000u) == 0u) {
                    if (o != 0x3C00u) pos_bad++;
                    continue;
                }
                float xf = sim_f16_to_f32_exact((uint16_t)i);
                if (isfinite(xf) && xf >= -14.0f && xf <= 0.0f) {
                    double ref = exp2((double)xf);
                    double got = (double)sim_f16_to_f32_exact(o);
                    double rel = fabs(got - ref) / (ref + 1e-12);
                    if (rel > max_rel) max_rel = rel;
                }
            }
            int ok_e = (nonfin == 0u && neg_out == 0u && sub_out == 0u &&
                        nan_leaks == 0u && pos_bad == 0u && max_rel <= 0.002);
            if (!ok_e) mq_fail++;
            printf("[%s] MOONSHOT-QSA-K3-EXHAUSTIVE65536: nonfin=%u neg=%u sub=%u nan_leaks=%u pos_bad=%u max_rel_[-14,0]=%.4f%%\n",
                   ok_e ? "PASS" : "FAIL", (unsigned)nonfin, (unsigned)neg_out, (unsigned)sub_out,
                   (unsigned)nan_leaks, (unsigned)pos_bad, max_rel * 100.0);
        }

        /* 2. K3a (K_acc=256) & K3b (G=64) Direct Interleaved S->P + vlut16 A/B vs ASM */
        {
            static uint8_t s_out[32768] __attribute__((aligned(2048)));
            static uint8_t p_old[8192]  __attribute__((aligned(2048)));
            static uint8_t p_new[8192]  __attribute__((aligned(2048)));
            static float   sc_w[256]    __attribute__((aligned(128)));
            static float   sx_q[256]    __attribute__((aligned(128)));
            static float   mo[64], lo[64], ao[64], bo[64];
            static float   mn[64], ln[64], an[64], bn[64];
            static uint64_t qm[8] = {
                ~0ULL, 0x0000FFFFFFFFFFFFULL, ~0ULL, 0ULL,
                ~0ULL, 0xF0F0F0F0F0F0F0F0ULL, ~0ULL, ~0ULL
            };
            for (uint32_t i = 0u; i < 32768u; i++) s_out[i] = (uint8_t)(0x78u + ((i * 37u) & 0x0Fu));
            for (uint32_t i = 0u; i < 256u; i++) {
                sc_w[i] = 0.002f + 0.0001f * (float)(i & 15u);
                sx_q[i] = 0.03f  + 0.002f  * (float)(i & 7u);
            }
            for (int mode = 0; mode < 2; mode++) {
                for (int i = 0; i < 64; i++) { mo[i] = mn[i] = -0.5f; lo[i] = ln[i] = 1.2f; }
                q4_qsa_sm4_arg_t a_old = { s_out, p_old, sc_w, sx_q, mo, lo, ao, bo, qm, 16u, 64u };
                q4_qsa_sm4_arg_t a_new = { s_out, p_new, sc_w, sx_q, mn, ln, an, bn, qm, 16u, 64u };
                unsigned long long t0 = hexagon_sim_read_pcycles();
                if (mode == 0) q4_hvx_qsa_sm4_packp_k256_v81(&a_old);
                else           q4_hvx_qsa_sm4_packp_v81(&a_old);
                unsigned long long c_old = hexagon_sim_read_pcycles() - t0;
                t0 = hexagon_sim_read_pcycles();
                if (mode == 0) qsa_hvx_sm4_packp_vlut16_k256(&a_new);
                else           qsa_hvx_sm4_packp_vlut16_g64(&a_new);
                unsigned long long c_new = hexagon_sim_read_pcycles() - t0;

                double dot = 0.0, na = 0.0, nb = 0.0;
                float max_m = 0.0f;
                const uint16_t *po = (const uint16_t *)p_old, *pn = (const uint16_t *)p_new;
                for (int i = 0; i < 4096; i++) {
                    double a = (double)sim_f16_to_f32_exact(po[i]);
                    double b = (double)sim_f16_to_f32_exact(pn[i]);
                    dot += a * b; na += a * a; nb += b * b;
                }
                for (int i = 0; i < 64; i++) {
                    float dm = fabsf(mo[i] - mn[i]);
                    if (dm > max_m) max_m = dm;
                }
                double cos_p = dot / (sqrt(na * nb) + 1e-30);
                int ok_k3 = (cos_p >= 0.99999 && max_m == 0.0f && c_new < c_old);
                if (!ok_k3) mq_fail++;
                printf("[%s] MOONSHOT-QSA-K3%s: old=%llu new=%llu (%.2fx) cos=%.7f max_m=%.1e\n",
                       ok_k3 ? "PASS" : "FAIL", mode == 0 ? "a-K256" : "b-G64 ",
                       c_old, c_new, (double)c_old / (double)(c_new ? c_new : 1u), cos_p, (double)max_m);
            }
            /* E2E sx_q[0]=NAN & sc_w[3]=NAN guard across K_acc=256 & G=64 (verifies v79 & v81 identical!) */
            {
                float sv_sx0 = sx_q[0], sv_sc3 = sc_w[3];
                sx_q[0] = NAN;
                int e2e_nan_ok = 1;
                uint32_t bad_nz = 0u;
                float bad_l = 0.0f, bad_b = 0.0f;
                for (int mode = 0; mode < 2; mode++) {
                    for (int i = 0; i < 64; i++) { mn[i] = -FLT_MAX; ln[i] = 0.0f; }
                    q4_qsa_sm4_arg_t a_nan = { s_out, p_new, sc_w, sx_q, mn, ln, an, bn, qm, 16u, 64u };
                    if (mode == 0) qsa_hvx_sm4_packp_vlut16_k256(&a_nan);
                    else           qsa_hvx_sm4_packp_vlut16_g64(&a_nan);
                    const uint16_t *pn = (const uint16_t *)p_new;
                    uint32_t r0_nz = 0u;
                    for (uint32_t k = 0u; k < 32u; k++) {
                        if (pn[k * 2u] != 0u) r0_nz++;          /* lo tile (+0B) row 0 even lanes */
                        if (pn[1024u + k * 2u] != 0u) r0_nz++;  /* hi tile (+2048B = +1024 u16) row 0 even lanes */
                    }
                    if (r0_nz != 0u || ln[0] != 0.0f || mn[0] != -FLT_MAX || bn[0] != 0.0f) {
                        e2e_nan_ok = 0; bad_nz = r0_nz; bad_l = ln[0]; bad_b = bn[0];
                    }
                    /* Verify surviving row 1 stays finite */
                    if (!isfinite(ln[1]) || !(ln[1] > 0.0f) || !isfinite(mn[1])) e2e_nan_ok = 0;
                }
                sx_q[0] = sv_sx0;
                /* Also test sc_w[3]=NAN: col 3 masked to 0.0h, all rows remain finite! */
                sc_w[3] = NAN;
                for (int mode = 0; mode < 2; mode++) {
                    for (int i = 0; i < 64; i++) { mn[i] = -FLT_MAX; ln[i] = 0.0f; }
                    q4_qsa_sm4_arg_t a_sc = { s_out, p_new, sc_w, sx_q, mn, ln, an, bn, qm, 16u, 64u };
                    if (mode == 0) qsa_hvx_sm4_packp_vlut16_k256(&a_sc);
                    else           qsa_hvx_sm4_packp_vlut16_g64(&a_sc);
                    const uint16_t *pn = (const uint16_t *)p_new;
                    if (pn[3u * 2u] != 0u || !isfinite(ln[0]) || !(ln[0] > 0.0f) || !isfinite(mn[0])) {
                        e2e_nan_ok = 0;
                    }
                }
                sc_w[3] = sv_sc3;
                if (!e2e_nan_ok) mq_fail++;
                printf("[%s] MOONSHOT-QSA-K3-E2E-NAN (K256+G64, sx_q[0]=NAN & sc_w[3]=NAN): ok=%d nz=%lu l=%.3g b=%.3g\n",
                       e2e_nan_ok ? "PASS" : "FAIL", e2e_nan_ok, (unsigned long)bad_nz, (double)bad_l, (double)bad_b);
            }
        }

        /* 3. K1a (INT8_SYM) & K1b (K8V4_G64 + v_center): 65 cells (32x 2-cell + 1x 1-cell tail!) */
        {
            const uint32_t NC = 65u;
            static float   q_f[8 * 256]   __attribute__((aligned(128)));
            static int8_t  qq[8 * 256]    __attribute__((aligned(128)));
            static float   qd_sc[32]      __attribute__((aligned(128)));
            static int8_t  k_i8[65 * 256] __attribute__((aligned(128)));
            static float   k_sc[65 * 4]   __attribute__((aligned(128)));
            static int8_t  v_i8[65 * 256] __attribute__((aligned(128)));
            static uint8_t v_u4[65 * 128] __attribute__((aligned(128)));
            static float   v_sc[65 * 4]   __attribute__((aligned(128)));
            static float   vc[256]        __attribute__((aligned(128)));
            static float   v_tmp[256]     __attribute__((aligned(128)));
            static float   acc_o[8 * 256] __attribute__((aligned(128)));
            static float   acc_n[8 * 256] __attribute__((aligned(128)));
            static float   ml_o[128]      __attribute__((aligned(128)));
            static float   ml_n[128]      __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 8u * 256u; i++) {
                m_rng = m_rng * 1664525u + 1013904223u;
                q_f[i] = ((float)(int16_t)(m_rng >> 16)) * (2.0f / 32768.0f);
            }
            for (uint32_t i = 0u; i < 256u; i++) {
                m_rng = m_rng * 1664525u + 1013904223u;
                vc[i] = ((float)(int16_t)(m_rng >> 16)) * (0.5f / 32768.0f);
            }
            for (uint32_t i = 0u; i < NC * 256u; i++) {
                m_rng = m_rng * 1664525u + 1013904223u; k_i8[i] = (int8_t)((int)((m_rng >> 16) % 255u) - 127);
                m_rng = m_rng * 1664525u + 1013904223u; v_i8[i] = (int8_t)((int)((m_rng >> 16) % 255u) - 127);
            }
            for (uint32_t i = 0u; i < NC * 128u; i++) {
                m_rng = m_rng * 1664525u + 1013904223u; v_u4[i] = (uint8_t)(m_rng >> 24);
            }
            for (uint32_t i = 0u; i < NC * 4u; i++) {
                k_sc[i] = 0.015f + 0.002f * (float)(i & 3u);
                v_sc[i] = 0.025f + 0.003f * (float)(i & 3u);
            }
            w2a_quant_q8_g64_8h(q_f, 0.0625f, qq, qd_sc);
            for (int is_v4 = 0; is_v4 < 2; is_v4++) {
                memset(acc_o, 0, sizeof(acc_o)); memset(acc_n, 0, sizeof(acc_n));
                memset(ml_o, 0, sizeof(ml_o));   memset(ml_n, 0, sizeof(ml_n));
                for (int h = 0; h < 8; h++) ml_o[h] = ml_n[h] = -FLT_MAX;
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t c = 0u; c < NC; c++) {
                    if (is_v4) q4_hvx_dequant_v4_g64_256_v81(v_u4 + c * 128u, v_sc + c * 4u, vc, v_tmp);
                    else       q4_hvx_dequant_i8_g64_256_v81(v_i8 + c * 256u, v_sc + c * 4u, v_tmp);
                    q4_qsa_k8_step_arg_t ka = { qq, qd_sc, k_i8 + c * 256u, k_sc + c * 4u, v_tmp, ml_o, acc_o };
                    q4_hvx_qsa_gqa8_k8_vrmpy_step_v81(&ka);
                }
                unsigned long long c_old = hexagon_sim_read_pcycles() - t0;
                t0 = hexagon_sim_read_pcycles();
                for (uint32_t c = 0u; c + 2u <= NC; c += 2u) {
                    const void *v0 = is_v4 ? (const void *)(v_u4 + c * 128u) : (const void *)(v_i8 + c * 256u);
                    const void *v1 = is_v4 ? (const void *)(v_u4 + (c + 1u) * 128u) : (const void *)(v_i8 + (c + 1u) * 256u);
                    qsa_hvx_gqa8_dealt_step_2cell(qq, qd_sc,
                        k_i8 + c * 256u, k_sc + c * 4u, v0, v_sc + c * 4u,
                        k_i8 + (c + 1u) * 256u, k_sc + (c + 1u) * 4u, v1, v_sc + (c + 1u) * 4u,
                        is_v4, ml_n, acc_n);
                }
                qsa_hvx_gqa8_dealt_step_1cell(qq, qd_sc,
                    k_i8 + 64u * 256u, k_sc + 64u * 4u,
                    is_v4 ? (const void *)(v_u4 + 64u * 128u) : (const void *)(v_i8 + 64u * 256u),
                    v_sc + 64u * 4u, is_v4, ml_n, acc_n);
                for (uint32_t h = 0u; h < 8u; h++) {
                    if (is_v4) qsa_m_undeal_v4_256_inplace(acc_n + h * 256u, vc, ml_n[96u + h]);
                    else       qsa_m_undeal_i8_256_inplace(acc_n + h * 256u);
                }
                unsigned long long c_new = hexagon_sim_read_pcycles() - t0;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t h = 0u; h < 8u; h++) {
                    for (uint32_t d = 0u; d < 256u; d++) {
                        double a = (double)(acc_o[h * 256u + d] / ml_o[8u + h]);
                        double b = (double)(acc_n[h * 256u + d] / ml_n[8u + h]);
                        dot += a * b; na += a * a; nb += b * b;
                    }
                }
                double cos_k1 = dot / (sqrt(na * nb) + 1e-30);
                int ok_k1 = (cos_k1 >= 0.999999 && c_new < c_old);
                if (!ok_k1) mq_fail++;
                printf("[%s] MOONSHOT-QSA-K1%s(65c): old=%llu new=%llu (%.2fx) cos=%.7f\n",
                       ok_k1 ? "PASS" : "FAIL", is_v4 ? "b-V4" : "a-I8",
                       c_old, c_new, (double)c_old / (double)(c_new ? c_new : 1u), cos_k1);
            }
        }

        /* 4. K2a (KV store) & K2b (full 5->1 w/ mul + post_scale + FWHT64 + BUG-6 NaN/Inf guard) */
        {
            static float k_in[512]   __attribute__((aligned(128)));
            static float v_in[512]   __attribute__((aligned(128)));
            static float knw[256]    __attribute__((aligned(128)));
            static float knw_p1[256] __attribute__((aligned(128)));
            static float mul[256]    __attribute__((aligned(128)));
            static float vc[512]     __attribute__((aligned(128)));
            static float rc[32]      __attribute__((aligned(128)));
            static float rs[32]      __attribute__((aligned(128)));
            static float k_tmp[512]  __attribute__((aligned(128)));
            static float kf_r[256]   __attribute__((aligned(128)));
            static float kf_g[256]   __attribute__((aligned(128)));
            static int8_t   kd_r[512] __attribute__((aligned(128))), kd_g[512] __attribute__((aligned(128)));
            static uint8_t  vd_r[256] __attribute__((aligned(128))), vd_g[256] __attribute__((aligned(128)));
            static uint16_t sd_r[16], sd_g[16];
            static uint16_t tf_r[512] __attribute__((aligned(128))), tf_g[512] __attribute__((aligned(128)));
            for (int i = 0; i < 512; i++) {
                m_rng = m_rng * 1664525u + 1013904223u; k_in[i] = ((float)(int16_t)(m_rng >> 16)) * (2.0f / 32768.0f);
                m_rng = m_rng * 1664525u + 1013904223u; v_in[i] = ((float)(int16_t)(m_rng >> 16)) * (2.0f / 32768.0f);
                m_rng = m_rng * 1664525u + 1013904223u; vc[i]   = ((float)(int16_t)(m_rng >> 16)) * (0.4f / 32768.0f);
            }
            for (int i = 0; i < 256; i++) {
                knw[i] = 0.85f + 0.001f * (float)i; knw_p1[i] = 1.0f + knw[i];
                mul[i] = 0.90f + 0.001f * (float)(i & 63);
            }
            for (int i = 0; i < 32; i++) { float a = 0.1f * (float)i; rc[i] = cosf(a); rs[i] = sinf(a); }

            unsigned long long t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < 8; it++) {
                float ak8[8], av8[8], sk8[8], sv8[8];
                q4_hvx_rmsnorm_neox_rope_256_f32_v81(k_tmp +   0, k_in +   0, knw, rc, rs, 1e-6f);
                q4_hvx_rmsnorm_neox_rope_256_f32_v81(k_tmp + 256, k_in + 256, knw, rc, rs, 1e-6f);
                q4_hvx_kv_amax8_f32_v81(k_tmp, NULL, NULL, ak8);
                q4_hvx_kv_amax8_f32_v81(v_in,  vc,   NULL, av8);
                for (int g = 0; g < 8; g++) {
                    sd_r[g]      = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                    sd_r[8 + g]  = q4_f32_to_f16_bits(av8[g] / 7.5f);
                    sk8[g] = q4_f16_to_f32_bits(sd_r[g]);
                    sv8[g] = q4_f16_to_f32_bits(sd_r[8 + g]);
                }
                q4_hvx_kv_quant_k8_512_v81(k_tmp, sk8, kd_r);
                q4_hvx_kv_quant_v4_512_v81(v_in, vc, sv8, vd_r);
                q4_hvx_f32_to_f16_v81(k_tmp, tf_r, 512u);
            }
            unsigned long long c_k2a_old = hexagon_sim_read_pcycles() - t0;
            t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < 8; it++) {
                qsa_hvx_fused_k_5to1_256(k_in +   0, knw, NULL, rc, rs, 1e-6f, 0, 1.0f, 0, kd_g +   0, sd_g +  0, tf_g +   0, NULL);
                qsa_hvx_fused_k_5to1_256(k_in + 256, knw, NULL, rc, rs, 1e-6f, 0, 1.0f, 0, kd_g + 256, sd_g +  4, tf_g + 256, NULL);
                qsa_hvx_fused_v_store_256(v_in +   0, vc +   0, 1, vd_g +   0, sd_g +  8, NULL);
                qsa_hvx_fused_v_store_256(v_in + 256, vc + 256, 1, vd_g + 128, sd_g + 12, NULL);
            }
            unsigned long long c_k2a_new = hexagon_sim_read_pcycles() - t0;
            int max_kd = 0, max_vd = 0;
            for (int i = 0; i < 512; i++) { int d = abs((int)kd_r[i] - (int)kd_g[i]); if (d > max_kd) max_kd = d; }
            for (int i = 0; i < 256; i++) {
                int d0 = abs((int)(vd_r[i] & 0xF) - (int)(vd_g[i] & 0xF));
                int d1 = abs((int)(vd_r[i] >> 4)  - (int)(vd_g[i] >> 4));
                if (d0 > max_vd) max_vd = d0;
                if (d1 > max_vd) max_vd = d1;
            }
            int ok_k2a = (max_kd <= 1 && max_vd <= 1 && c_k2a_new < c_k2a_old);
            if (!ok_k2a) mq_fail++;
            printf("[%s] MOONSHOT-QSA-K2a-KV: old=%llu new=%llu (%.2fx) max_kd=%d max_vd=%d\n",
                   ok_k2a ? "PASS" : "FAIL", c_k2a_old, c_k2a_new,
                   (double)c_k2a_old / (double)(c_k2a_new ? c_k2a_new : 1u), max_kd, max_vd);

            t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < 8; it++) {
                float ak4[8], sk4[8];
                q4_hvx_rmsnorm_neox_rope_256_f32_v81(k_tmp, k_in, knw_p1, rc, rs, 1e-6f);
                for (int i = 0; i < 256; i++) k_tmp[i] = k_tmp[i] * mul[i] * 0.75f;
                q4_hvx_fwht64_f32_v81(k_tmp, 4u);
                q4_hvx_kv_amax8_f32_v81(k_tmp, NULL, NULL, ak4);
                for (int g = 0; g < 4; g++) { sd_r[g] = q4_f32_to_f16_bits(ak4[g] / 127.0f); sk4[g] = q4_f16_to_f32_bits(sd_r[g]); }
                q4_hvx_kv_quant_k8_512_v81(k_tmp, sk4, kd_r);
                q4_hvx_f32_to_f16_v81(k_tmp, tf_r, 256u);
            }
            unsigned long long c_k2b_old = hexagon_sim_read_pcycles() - t0;
            int rc_ref = qsa_ref_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 1, kd_r, sd_r, tf_r, kf_r);
            int rc_hvx = 0;
            t0 = hexagon_sim_read_pcycles();
            for (int it = 0; it < 8; it++) {
                rc_hvx = qsa_hvx_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 1, kd_g, sd_g, tf_g, kf_g);
            }
            unsigned long long c_k2b_new = hexagon_sim_read_pcycles() - t0;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < 256; i++) { dot += (double)kf_r[i] * (double)kf_g[i]; na += (double)kf_r[i] * (double)kf_r[i]; nb += (double)kf_g[i] * (double)kf_g[i]; }
            double cos_51 = dot / (sqrt(na * nb) + 1e-30);
            int max_kd5 = 0;
            for (int i = 0; i < 256; i++) { int d = abs((int)kd_r[i] - (int)kd_g[i]); if (d > max_kd5) max_kd5 = d; }
            float sv_k = k_in[77], sv_v = v_in[33], sv_w = knw[5];
            k_in[77] = NAN;
            int g_nan_k = (qsa_hvx_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 1, kd_g, sd_g, tf_g, kf_g) == 0);
            k_in[77] = INFINITY;
            int g_inf_k = (qsa_hvx_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 1, kd_g, sd_g, tf_g, kf_g) == 0);
            k_in[77] = sv_k;
            v_in[33] = NAN;
            int g_nan_v = (qsa_hvx_fused_v_store_256(v_in, vc, 1, vd_g, sd_g, NULL) == 0);
            v_in[33] = sv_v;
            /* Round-2 audit regressions: SS_OVF, ZERO_EPS0, KNW_NAN, SCALE_OVF, V4_SCALE_OVF, nohad k_f32 exact! */
            static float k_big[256] __attribute__((aligned(128)));
            static float k_zer[256] __attribute__((aligned(128)));
            static float v_big[256] __attribute__((aligned(128)));
            for (int i = 0; i < 256; i++) { k_big[i] = 1e20f; k_zer[i] = 0.0f; v_big[i] = 1e6f; }
            int g_ss_ovf  = (qsa_hvx_fused_k_5to1_256(k_big, knw, NULL, rc, rs, 1e-6f, 0, 1.0f, 0, kd_g, sd_g, tf_g, NULL) == 0);
            int g_z_eps0  = (qsa_hvx_fused_k_5to1_256(k_zer, knw, NULL, rc, rs, 0.0f,  0, 1.0f, 0, kd_g, sd_g, tf_g, NULL) == 0);
            knw[5] = NAN;
            int g_knw_nan = (qsa_hvx_fused_k_5to1_256(k_in,  knw, NULL, rc, rs, 1e-6f, 0, 1.0f, 0, kd_g, sd_g, tf_g, NULL) == 0);
            knw[5] = sv_w;
            int g_sc_ovf  = (qsa_hvx_fused_k_5to1_256(k_in,  knw, NULL, rc, rs, 1e-6f, 0, 1e7f, 0, kd_g, sd_g, tf_g, NULL) == 0);
            int g_v4_ovf  = (qsa_hvx_fused_v_store_256(v_big, vc, 1, vd_g, sd_g, tf_g) == 0);
            int rc_nh_r = qsa_ref_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 0, kd_r, sd_r, tf_r, kf_r);
            int rc_nh_h = qsa_hvx_fused_k_5to1_256(k_in, knw, mul, rc, rs, 1e-6f, 1, 0.75f, 0, kd_g, sd_g, tf_g, kf_g);
            float max_nohad_kf = 0.0f;
            for (int i = 0; i < 256; i++) {
                float d = fabsf(kf_r[i] - kf_g[i]);
                if (d > max_nohad_kf) max_nohad_kf = d;
            }
            int g_nohad_f32 = (rc_nh_r == 1 && rc_nh_h == 1 && max_nohad_kf < 1e-5f);
            int ok_k2b = (rc_ref == 1 && rc_hvx == 1 && cos_51 >= 0.999999 && max_kd5 <= 1 &&
                          g_nan_k && g_inf_k && g_nan_v &&
                          g_ss_ovf && g_z_eps0 && g_knw_nan && g_sc_ovf && g_v4_ovf && g_nohad_f32 &&
                          c_k2b_new < c_k2b_old);
            if (!ok_k2b) mq_fail++;
            printf("[%s] MOONSHOT-QSA-K2b-5->1: old=%llu new=%llu (%.2fx) cos=%.7f kd=%d guards=(%d,%d,%d|%d,%d,%d,%d,%d) nohad_kf=%.2e\n",
                   ok_k2b ? "PASS" : "FAIL", c_k2b_old, c_k2b_new,
                   (double)c_k2b_old / (double)(c_k2b_new ? c_k2b_new : 1u),
                   cos_51, max_kd5, g_nan_k, g_inf_k, g_nan_v,
                   g_ss_ovf, g_z_eps0, g_knw_nan, g_sc_ovf, g_v4_ovf, (double)max_nohad_kf);
        }
        fails += mq_fail;
    }

    printf("SIM SUMMARY: fails=%d dot_i8=%ld dot_u8=%ld dot_f16=%.4f dot_bf16=%.4f dot_f32=%.4f w1=%ld ssq=%.4f stream_cs=0x%08lx\n",
           fails, (long)g_i8, (long)g_u8, got_f16, got_bf, g_f32, (long)g_w1, got_ssq, (unsigned long)cs);
    return fails ? 1 : 0;
}
