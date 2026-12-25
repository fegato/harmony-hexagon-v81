/* SPDX-License-Identifier: Apache-2.0 AND MIT */
/* IQ lattice codebook values originate from ggml-org/ggml (MIT); loader code is Apache-2.0. */
/* q4_iq_tables.h - Exact GGUF IQ lattice codebooks & VTCM LUT layout for Hexagon v81 HVX */
#ifndef Q4_IQ_TABLES_H
#define Q4_IQ_TABLES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Total VTCM LUT footprint (128B-aligned sections, 34,816 B = 34 KB out of 8 MB VTCM) */
#define Q4_VTCM_LUT_OFF_IQ3XXS     0u       /* 256 x u32 =  1024 B */
#define Q4_VTCM_LUT_OFF_IQ3S       1024u    /* 512 x u32 =  2048 B */
#define Q4_VTCM_LUT_OFF_IQ2XXS_LO  3072u    /* 256 x u32 =  1024 B */
#define Q4_VTCM_LUT_OFF_IQ2XXS_HI  4096u    /* 256 x u32 =  1024 B */
#define Q4_VTCM_LUT_OFF_IQ2XS_LO   5120u    /* 512 x u32 =  2048 B */
#define Q4_VTCM_LUT_OFF_IQ2XS_HI   7168u    /* 512 x u32 =  2048 B */
#define Q4_VTCM_LUT_OFF_IQ2S_LO    9216u    /* 1024 x u32 = 4096 B */
#define Q4_VTCM_LUT_OFF_IQ2S_HI    13312u   /* 1024 x u32 = 4096 B */
#define Q4_VTCM_LUT_OFF_IQ1S_LO    17408u   /* 2048 x u32 = 8192 B */
#define Q4_VTCM_LUT_OFF_IQ1S_HI    25600u   /* 2048 x u32 = 8192 B */
#define Q4_VTCM_LUT_OFF_KSIGNS     33792u   /* 128 x u8  =   128 B */
#define Q4_VTCM_LUT_OFF_IQ4NL      33920u   /* 16 x i8 repeated x8 = 128 B */
#define Q4_VTCM_LUT_OFF_SIGN4_MASK 34048u   /* 16 x u32 repeated x2 = 128 B */
#define Q4_VTCM_LUT_OFF_HMX_BIAS   34304u   /* 256 B aligned default identity HMX bias/scale */
#define Q4_VTCM_LUT_OFF_SCRATCH    34816u   /* Per-thread vgather scratch starts after LUTs */
#define Q4_VTCM_LUT_TOTAL_BYTES    34816u

/* Split uint32_t layout enables single-instruction HVX vgather.w (32 entries = 128 weights/pkt). */
typedef struct {
    uint8_t  *base;
    uint32_t *iq3xxs;
    uint32_t *iq3s;
    uint32_t *iq2xxs_lo;
    uint32_t *iq2xxs_hi;
    uint32_t *iq2xs_lo;
    uint32_t *iq2xs_hi;
    uint32_t *iq2s_lo;
    uint32_t *iq2s_hi;
    uint32_t *iq1s_lo;
    uint32_t *iq1s_hi;
    uint8_t  *ksigns_iq2xs;
    int8_t   *kvalues_iq4nl;
    uint32_t *sign4_mask;
} q4_vtcm_luts_t;

extern const uint8_t  q4_ksigns_iq2xs[128] __attribute__((aligned(128)));
extern const uint8_t  q4_kmask_iq2xs[8];
extern const int8_t   q4_kvalues_iq4nl[128] __attribute__((aligned(128)));
extern const uint32_t q4_sign4_mask[32] __attribute__((aligned(128)));
extern const uint32_t q4_iq3xxs_grid[256] __attribute__((aligned(128)));
extern const uint32_t q4_iq3s_grid[512] __attribute__((aligned(128)));
extern const uint64_t q4_iq2xxs_grid[256] __attribute__((aligned(128)));
extern const uint64_t q4_iq2xs_grid[512] __attribute__((aligned(128)));
extern const uint64_t q4_iq2s_grid[1024] __attribute__((aligned(128)));
extern const uint64_t q4_iq1s_grid[2048] __attribute__((aligned(128)));

/* Populate VTCM resident LUTs (call once after locking VTCM). */
void q4_iq_luts_init_vtcm(q4_vtcm_luts_t *luts, void *vtcm_base_256_aligned);

#ifdef __cplusplus
}
#endif
#endif /* Q4_IQ_TABLES_H */
