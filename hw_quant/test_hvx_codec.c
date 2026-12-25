/* SPDX-License-Identifier: Apache-2.0 */
/* Standalone C11 unit & adversarial edge-case test for hvx_quant_ref.h (v1.1) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../include/q4_format.h"
#include "hvx_quant_ref.h"

static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static int popcnt64(uint64_t v) {
    int c = 0;
    while (v) { c += (int)(v & 1ULL); v >>= 1; }
    return c;
}

static int check_magic_bias_0ulp(void) {
    /* Exhaustive 0-ULP proof for all 5 Diamond-v2 scale-shifted magic-bias formulas */
    for (int q = 0; q < 256; ++q) {
        float got = q4_fp16_to_f32((uint16_t)(Q4_MAGIC_Q8_OR | q)) + q4_fp16_to_f32(Q4_MAGIC_Q8_SUB_F16);
        float exp = (float)(q - 128) / 128.0f;
        if (got != exp) return 10;
    }
    const struct { int bits; uint16_t mor; uint16_t msub; } tbl[4] = {
        {6, Q4_MAGIC_W6_OR, Q4_MAGIC_W6_SUB_F16},
        {4, Q4_MAGIC_W4_OR, Q4_MAGIC_W4_SUB_F16},
        {3, Q4_MAGIC_W3_OR, Q4_MAGIC_W3_SUB_F16},
        {2, Q4_MAGIC_W2_OR, Q4_MAGIC_W2_SUB_F16},
    };
    for (int i = 0; i < 4; ++i) {
        int nlev = 1 << tbl[i].bits;
        int bias = nlev - 1;
        for (int q = 0; q < nlev; ++q) {
            float sum = q4_fp16_to_f32((uint16_t)(tbl[i].mor | (q << 1))) + q4_fp16_to_f32(tbl[i].msub);
            float got = q4_fp16_to_f32(q4_f32_to_fp16(sum)); /* rounded in actual binary16! */
            float exp = (float)(2 * q - bias) / 128.0f;      /* uniform scale_exp_bias = +7 */
            if (got != exp) return 20 + i;
        }
    }
    return 0;
}

static int check_halfword_shift_identity(void) {
    for (uint32_t b_lo = 0; b_lo < 256u; ++b_lo) {
        for (uint32_t b_hi = 0; b_hi < 256u; ++b_hi) {
            uint16_t hw = (uint16_t)(b_lo | (b_hi << 8));
            if ((uint8_t)((hw >> 4) & 0x0Fu) != (b_lo >> 4)) return 1;
            if ((uint8_t)(((hw >> 4) >> 8) & 0x0Fu) != (b_hi >> 4)) return 1;
            for (uint32_t s = 0; s < 4u; ++s) {
                uint16_t sh = (uint16_t)(hw >> (2u * s));
                if ((sh & 0x03u) != ((b_lo >> (2u * s)) & 0x03u)) return 2;
                if (((sh >> 8) & 0x03u) != ((b_hi >> (2u * s)) & 0x03u)) return 3;
            }
            for (uint32_t k = 0; k < 8u; ++k) {
                uint16_t sh = (k < 2u) ? (uint16_t)(hw << (2u - k)) : (uint16_t)(hw >> (k - 2u));
                if ((uint8_t)(sh & 0x04u) != (uint8_t)(((b_lo >> k) & 1u) << 2)) return 4;
                if ((uint8_t)((sh >> 8) & 0x04u) != (uint8_t)(((b_hi >> k) & 1u) << 2)) return 4;
            }
        }
    }
    return 0;
}

int main(void) {
    if (popcnt64(Q4_FWHT_SIGN_LO) != 32 || popcnt64(Q4_FWHT_SIGN_HI) != 32) return 1;
    int rc = check_magic_bias_0ulp();
    if (rc) { fprintf(stderr, "FAIL magic bias rc=%d\n", rc); return 1; }
    printf("[PASS] Exhaustive 0-ULP FP16 magic-bias proof (Q8/W6/W4/W3/W2 = 348 codes)\n");

    rc = check_halfword_shift_identity();
    if (rc) { fprintf(stderr, "FAIL halfword shift rc=%d\n", rc); return 1; }
    printf("[PASS] HVX .uh shift-mask zero cross-byte contamination (851,968 exhaustive checks)\n");

    const uint32_t fmts[5] = {
        Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64, Q4_QT_HVX_W4_G64, Q4_QT_HVX_W3_G64, Q4_QT_HVX_W2_G64
    };
    const char *names[5] = {"Q8_G64","W6_G64","W4_G64","W3_G64","W2_G64"};
    const size_t exp_kib[5] = {1056, 800, 544, 416, 288};
    for (int i = 0; i < 5; ++i) {
        size_t bg = q4_hvx_matrix_bytes(fmts[i], 512, 2048);
        size_t bd = q4_hvx_matrix_bytes(fmts[i], 2048, 512);
        uint64_t rb = q4_qtype_raw_bytes((uint16_t)fmts[i], 512ULL * 2048ULL);
        if (bg != bd || bg != rb || bg != exp_kib[i] * 1024u || (bg % 4096u) != 0) {
            fprintf(stderr, "FAIL align %s: bg=%zu rb=%llu\n", names[i], bg, (unsigned long long)rb);
            return 1;
        }
    }
    printf("[PASS] Exact match with include/q4_format.h (IDs 40..44) + 128B tile & 4KB O_DIRECT align\n");

    /* FWHT-64 & FWHT-128 invariance */
    const uint32_t K = 512;
    float x[512], w[512], xr[512], wr[512];
    double d0 = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        x[i] = ((int32_t)(xorshift32() % 2001u) - 1000) * 0.0037f;
        w[i] = ((int32_t)(xorshift32() % 2001u) - 1000) * 0.0029f;
        d0 += (double)x[i] * (double)w[i];
    }
    for (int bi = 0; bi < 2; ++bi) {
        uint32_t B = bi == 0 ? 64u : 128u;
        for (int sg = 0; sg <= 1; ++sg) {
            memcpy(xr, x, sizeof(x)); memcpy(wr, w, sizeof(w));
            q4_fwht_f32_inplace(xr, K, B, sg);
            q4_fwht_f32_inplace(wr, K, B, sg);
            double dr = 0.0;
            for (uint32_t i = 0; i < K; ++i) dr += (double)xr[i] * (double)wr[i];
            if (fabs(dr - d0) > 1e-4) return 1;
        }
    }
    printf("[PASS] FWHT-64 & FWHT-128 dot-product invariance (with & without Q4_FWHT_SIGN_LO/HI)\n");

    /* Round-trip for BOTH unshifted (0) and Diamond-v2 scale-shifted (1) modes + ScaleAuditStats */
    const uint32_t Kt = 1024, ng = Kt / 64u;
    uint8_t  *q_u8   = (uint8_t *)malloc(32u * Kt);
    int8_t   *q_i8   = (int8_t *)malloc(32u * Kt);
    uint16_t *scales = (uint16_t *)malloc(32u * ng * sizeof(uint16_t));
    float    *ref    = (float *)malloc(32u * Kt * sizeof(float));
    float    *got    = (float *)malloc(32u * Kt * sizeof(float));
    uint8_t  *tile   = (uint8_t *)malloc(q4_hvx_tile_bytes(Q4_QT_HVX_Q8_G64, Kt));

    for (uint32_t r = 0; r < 32u; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            if (r == 0 || (r == 17 && g == 5)) scales[r * ng + g] = 0x0000u;
            else if (r == 31 && g == ng - 1u) scales[r * ng + g] = 0x0001u; /* smallest fp16 subnormal */
            else scales[r * ng + g] = q4_f32_to_fp16(0.01f + (float)(xorshift32() % 10000u) * 1e-4f);
        }
    }
    q4_hvx_scale_audit_t audit;
    q4_audit_fp16_scales(scales, 32u * ng, &audit);
    if (audit.nan_or_inf_count != 0 || audit.zero_count != ng + 1u || audit.subnormal_count != 1u) {
        fprintf(stderr, "FAIL scale audit\n"); return 1;
    }

    const int bits_arr[5] = {8, 6, 4, 3, 2};
    for (int shifted = 0; shifted <= 1; ++shifted) {
        for (int fi = 0; fi < 5; ++fi) {
            int b = bits_arr[fi], nlev = 1 << b, bias = nlev - 1;
            float inv_sh = q4_hvx_inv_scale_shift(fmts[fi], shifted);
            for (uint32_t r = 0; r < 32u; ++r) {
                for (uint32_t c = 0; c < Kt; ++c) {
                    float s = q4_fp16_to_f32(scales[r * ng + (c / 64u)]) * inv_sh;
                    if (b == 8) {
                        int8_t v = (int8_t)((int)(xorshift32() % 255u) - 127);
                        q_i8[r * Kt + c] = v;
                        ref[r * Kt + c] = (float)v * s;
                    } else {
                        uint8_t v = (uint8_t)(xorshift32() % (uint32_t)nlev);
                        if (r == 1) v = 0;
                        if (r == 2) v = (uint8_t)(nlev - 1);
                        q_u8[r * Kt + c] = v;
                        ref[r * Kt + c] = s * (float)(2 * (int)v - bias);
                    }
                }
            }
            switch (fmts[fi]) {
                case Q4_QT_HVX_Q8_G64: q4_pack_tile_q8_g64(q_i8, scales, Kt, tile); q4_dequant_tile_q8_g64(tile, Kt, shifted, got); break;
                case Q4_QT_HVX_W6_G64: q4_pack_tile_w6_g64(q_u8, scales, Kt, tile); q4_dequant_tile_w6_g64(tile, Kt, shifted, got); break;
                case Q4_QT_HVX_W4_G64: q4_pack_tile_w4_g64(q_u8, scales, Kt, tile); q4_dequant_tile_w4_g64(tile, Kt, shifted, got); break;
                case Q4_QT_HVX_W3_G64: q4_pack_tile_w3_g64(q_u8, scales, Kt, tile); q4_dequant_tile_w3_g64(tile, Kt, shifted, got); break;
                case Q4_QT_HVX_W2_G64: q4_pack_tile_w2_g64(q_u8, scales, Kt, tile); q4_dequant_tile_w2_g64(tile, Kt, shifted, got); break;
            }
            for (size_t i = 0; i < (size_t)32u * Kt; ++i) {
                if (got[i] != ref[i] || isnan(got[i])) {
                    fprintf(stderr, "FAIL %s shifted=%d idx=%zu\n", names[fi], shifted, i);
                    return 1;
                }
            }
            if (b < 8) {
                int8_t qx[64]; int32_t sqx = 0;
                for (int i = 0; i < 64; ++i) { qx[i] = (int8_t)((int)(xorshift32() % 255u) - 127); sqx += qx[i]; }
                float sw = q4_fp16_to_f32(scales[3 * ng + 2]);
                float sx = 0.0137f;
                float vr = q4_group64_vrmpy_midriser(q_u8 + 3 * Kt + 128, qx, sqx, sw, sx * inv_sh, bias);
                double ex = 0.0;
                for (int i = 0; i < 64; ++i) ex += (double)ref[3 * Kt + 128 + i] * ((double)qx[i] * sx);
                if (fabs((double)vr - ex) > 1e-4) { fprintf(stderr, "FAIL vrmpy %s\n", names[fi]); return 1; }
            }
        }
    }
    printf("[PASS] Bit-exact round-trip + ScaleAuditStats + vrmpy (shifted=0 & shifted=1, 0x0001 subnormal, 0x0000 zero)\n");
    free(q_u8); free(q_i8); free(scales); free(ref); free(got); free(tile);
    return 0;
}
