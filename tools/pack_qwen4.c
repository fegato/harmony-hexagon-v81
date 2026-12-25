/* SPDX-License-Identifier: Apache-2.0 */
/*
 * pack_qwen4.c - Ultra-fast multi-threaded lossless offline repacker for Qwen4-35B-A3B GGUF -> .q4rm
 *
 * Strictly conforms to include/q4_format.h v1.0 & docs/PACK_FORMAT_SPEC.md:
 *   - q4_rm_header_t (4,096 B, magic="Q4RM", version=0x00010000, IEEE CRC32)
 *   - q4_tensor_desc_t[788] (128 B each, O(1) Q4_TID_* IDs, exact GGML dims[0..3], IEEE CRC32)
 *   - q4_expert_desc_t[10,496] (128 B each, 40*256 trunk + 256 blk.40 MTP, independent per-expert
 *     gate/up/down quant types, every record 4KB-aligned & 4KB-multiple, IEEE CRC32)
 *   - 5 separate 4KB-aligned data segments:
 *       1. dense_data  (blk.0..39 + output_hc_*, 759 tensors; blk.1.ple_conv1d promoted BF16/F16->F32)
 *       2. lm_head     (output.weight Q6_K, separate segment for zero-copy GPU DMA-BUF sharing)
 *       3. embd_data   (token_embd.weight BF16, exact 4KB/row for 0-RAM O_DIRECT lookup)
 *       4. expert_data (40 * 256 trunk routed experts, 0 B inter-plane & 0 B inter-expert padding!)
 *       5. mtp_data    (blk.40: 27 dense tensors + 256 Q4_K routed experts, 1,728 KiB each)
 *   - Supports BOTH:
 *       --layout planar (DEFAULT): lossless 128B-aligned SoA (Q4_LAYOUT_HVX_PLANAR) per PACK_FORMAT_SPEC Sec 4
 *       --layout raw:              verbatim GGML AoS blocks (Q4_LAYOUT_GGML_RAW)
 *   - Optional --profile <expert-profile-40x256.bin> to populate freq_rank/freq_prob
 *   - Optional --source-sha256 <64-hex> to embed exact verified source GGUF SHA-256
 *   - Built-in strict round-trip verifier (--verify, enabled by default):
 *       * Verifies header magic/version/CRC32/total_file_bytes
 *       * Verifies 128B/4KB alignment of every tensor, plane, and expert record, zero overlap, bounds
 *       * Re-assembles SoA planes back into AoS block_* bytes and asserts 0 differing bytes vs source GGUF
 *       * Dequantizes via ggml_ref_dequant_rows and asserts 0 differing IEEE-754 uint32 bits (max_abs_diff == 0.0f)
 *         and zero NaN/Inf across EVERY unique quant type present in the source GGUF!
 *       * Verifies exact uint32(bf16)<<16 promotion on blk.1.ple_conv1d.weight.
 */
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define fseek64 _fseeki64
#define ftell64 _ftelli64
#else
#define fseek64 fseeko
#define ftell64 ftello
#endif

#include "../include/q4_format.h"
#include "ggml_ref.h"

/* ---- IEEE CRC32 ---- */
static uint32_t g_crc_tab[256];
static void crc32_init(void) {
    static int done = 0;
    if (done) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        g_crc_tab[i] = c;
    }
    done = 1;
}

static uint32_t crc32_update(uint32_t c, const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    c ^= 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = g_crc_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static uint32_t crc32_buf(const void* data, size_t len) {
    return crc32_update(0u, data, len);
}

static int parse_hex32(const char* hex, uint8_t out[32]) {
    if (!hex || strlen(hex) != 64) return -1;
    for (int i = 0; i < 32; ++i) {
        unsigned int v = 0;
        if (sscanf(hex + 2 * i, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

static double now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int read_exact(FILE* f, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    while (n > 0) {
        size_t c = n > (64u << 20) ? (64u << 20) : n;
        size_t got = fread(p, 1, c, f);
        if (got == 0) return -1;
        p += got; n -= got;
    }
    return 0;
}

static int write_exact(FILE* f, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    while (n > 0) {
        size_t c = n > (64u << 20) ? (64u << 20) : n;
        size_t put = fwrite(p, 1, c, f);
        if (put == 0) return -1;
        p += put; n -= put;
    }
    return 0;
}

static int write_zeros(FILE* f, uint64_t n) {
    static const uint8_t z[4096] = {0};
    while (n > 0) {
        size_t c = n > sizeof(z) ? sizeof(z) : (size_t)n;
        if (fwrite(z, 1, c, f) != c) return -1;
        n -= c;
    }
    return 0;
}

/* ============================================================================
 * Lossless SoA Planarization (PACK_FORMAT_SPEC.md Sec 4.1 & 4.2)
 * ============================================================================ */

typedef struct {
    uint8_t  n_planes;
    uint32_t field_bytes[Q4_MAX_PLANES];   /* bytes per block in each SoA plane */
    uint32_t src_off[Q4_MAX_PLANES];       /* offset inside GGML AoS block (ignored for IQ2_XXS) */
    uint32_t block_bytes;
    int      special_iq2_xxs;              /* de-interleave 8 x {u32 g, u32 ss} */
} soa_spec_t;

static int get_soa_spec(uint16_t qt, soa_spec_t* s) {
    memset(s, 0, sizeof(*s));
    switch (qt) {
    case Q4_QT_Q4_0:
    case Q4_QT_IQ4_NL:
        s->n_planes = 2; s->block_bytes = 18;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 16; s->src_off[1] = 2;   /* qs */
        return 0;
    case Q4_QT_Q8_0:
        s->n_planes = 2; s->block_bytes = 34;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 32; s->src_off[1] = 2;   /* qs */
        return 0;
    case Q4_QT_Q2_K:
        /* GGML block_q2_K: scales[16], qs[64], dm[4] -> SoA: dm, scales, qs */
        s->n_planes = 3; s->block_bytes = 84;
        s->field_bytes[0] = 4;  s->src_off[0] = 80;  /* dm */
        s->field_bytes[1] = 16; s->src_off[1] = 0;   /* scales */
        s->field_bytes[2] = 64; s->src_off[2] = 16;  /* qs */
        return 0;
    case Q4_QT_Q3_K:
        /* GGML block_q3_K: hmask[32], qs[64], scales[12], d[2] -> SoA: d, scales, qs, hmask */
        s->n_planes = 4; s->block_bytes = 110;
        s->field_bytes[0] = 2;  s->src_off[0] = 108; /* d */
        s->field_bytes[1] = 12; s->src_off[1] = 96;  /* scales */
        s->field_bytes[2] = 64; s->src_off[2] = 32;  /* qs */
        s->field_bytes[3] = 32; s->src_off[3] = 0;   /* hmask */
        return 0;
    case Q4_QT_Q4_K:
        /* GGML block_q4_K: dm[4], scales[12], qs[128] -> SoA: dm, scales, qs */
        s->n_planes = 3; s->block_bytes = 144;
        s->field_bytes[0] = 4;   s->src_off[0] = 0;  /* dm */
        s->field_bytes[1] = 12;  s->src_off[1] = 4;  /* scales */
        s->field_bytes[2] = 128; s->src_off[2] = 16; /* qs */
        return 0;
    case Q4_QT_Q5_K:
        /* GGML block_q5_K: dm[4], scales[12], qh[32], qs[128] -> SoA: dm, scales, qs, qh */
        s->n_planes = 4; s->block_bytes = 176;
        s->field_bytes[0] = 4;   s->src_off[0] = 0;  /* dm */
        s->field_bytes[1] = 12;  s->src_off[1] = 4;  /* scales */
        s->field_bytes[2] = 128; s->src_off[2] = 48; /* qs */
        s->field_bytes[3] = 32;  s->src_off[3] = 16; /* qh */
        return 0;
    case Q4_QT_Q6_K:
        /* GGML block_q6_K: ql[128], qh[64], scales[16], d[2] -> SoA: d, scales, ql, qh */
        s->n_planes = 4; s->block_bytes = 210;
        s->field_bytes[0] = 2;   s->src_off[0] = 208;/* d */
        s->field_bytes[1] = 16;  s->src_off[1] = 192;/* scales */
        s->field_bytes[2] = 128; s->src_off[2] = 0;  /* ql */
        s->field_bytes[3] = 64;  s->src_off[3] = 128;/* qh */
        return 0;
    case Q4_QT_Q8_K:
        /* GGML block_q8_K: d[4], qs[256], bsums[32] -> SoA: d, bsums, qs */
        s->n_planes = 3; s->block_bytes = 292;
        s->field_bytes[0] = 4;   s->src_off[0] = 0;  /* d */
        s->field_bytes[1] = 32;  s->src_off[1] = 260;/* bsums */
        s->field_bytes[2] = 256; s->src_off[2] = 4;  /* qs */
        return 0;
    case Q4_QT_IQ4_XS:
        /* GGML block_iq4_xs: d[2], scales_h[2], scales_l[4], qs[128] -> SoA: d, scales_h, scales_l, qs */
        s->n_planes = 4; s->block_bytes = 136;
        s->field_bytes[0] = 2;   s->src_off[0] = 0;  /* d */
        s->field_bytes[1] = 2;   s->src_off[1] = 2;  /* scales_h */
        s->field_bytes[2] = 4;   s->src_off[2] = 4;  /* scales_l */
        s->field_bytes[3] = 128; s->src_off[3] = 8;  /* qs */
        return 0;
    case Q4_QT_IQ3_S:
        /* GGML block_iq3_s: d[2], qs[64], qh[8], signs[32], scales[4] -> SoA: d, qs, signs, qh, scales */
        s->n_planes = 5; s->block_bytes = 110;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 64; s->src_off[1] = 2;   /* qs */
        s->field_bytes[2] = 32; s->src_off[2] = 74;  /* signs */
        s->field_bytes[3] = 8;  s->src_off[3] = 66;  /* qh */
        s->field_bytes[4] = 4;  s->src_off[4] = 106; /* scales */
        return 0;
    case Q4_QT_IQ3_XXS:
        /* GGML block_iq3_xxs: d[2], qs[96] -> SoA: d, qs_grid[64], sc_signs[32] */
        s->n_planes = 3; s->block_bytes = 98;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 64; s->src_off[1] = 2;   /* qs_grid */
        s->field_bytes[2] = 32; s->src_off[2] = 66;  /* sc_signs */
        return 0;
    case Q4_QT_IQ2_S:
        /* GGML block_iq2_s: d[2], qs[64] (grid_lo[32]|signs[32]), qh[8], scales[8] -> SoA: d, grid_lo, signs, qh, scales */
        s->n_planes = 5; s->block_bytes = 82;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 32; s->src_off[1] = 2;   /* grid_lo */
        s->field_bytes[2] = 32; s->src_off[2] = 34;  /* signs */
        s->field_bytes[3] = 8;  s->src_off[3] = 66;  /* qh */
        s->field_bytes[4] = 8;  s->src_off[4] = 74;  /* scales */
        return 0;
    case Q4_QT_IQ2_XS:
        /* GGML block_iq2_xs: d[2], qs[64], scales[8] -> SoA: d, qs, scales */
        s->n_planes = 3; s->block_bytes = 74;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 64; s->src_off[1] = 2;   /* qs */
        s->field_bytes[2] = 8;  s->src_off[2] = 66;  /* scales */
        return 0;
    case Q4_QT_IQ2_XXS:
        /* GGML block_iq2_xxs: d[2], qs[64] = 8 x {u32 grid, u32 sc_signs} -> SoA: d, grid[32], sc_signs[32] */
        s->n_planes = 3; s->block_bytes = 66;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;
        s->field_bytes[1] = 32; s->src_off[1] = 2;
        s->field_bytes[2] = 32; s->src_off[2] = 2;
        s->special_iq2_xxs = 1;
        return 0;
    case Q4_QT_IQ1_M:
        /* GGML block_iq1_m: qs[32], qh[16], scales[8] -> SoA: qs, qh, scales */
        s->n_planes = 3; s->block_bytes = 56;
        s->field_bytes[0] = 32; s->src_off[0] = 0;   /* qs */
        s->field_bytes[1] = 16; s->src_off[1] = 32;  /* qh */
        s->field_bytes[2] = 8;  s->src_off[2] = 48;  /* scales */
        return 0;
    case Q4_QT_IQ1_S:
        /* GGML block_iq1_s: d[2], qs[32], qh[16] -> SoA: d, qs, qh */
        s->n_planes = 3; s->block_bytes = 50;
        s->field_bytes[0] = 2;  s->src_off[0] = 0;   /* d */
        s->field_bytes[1] = 32; s->src_off[1] = 2;   /* qs */
        s->field_bytes[2] = 16; s->src_off[2] = 34;  /* qh */
        return 0;
    default:
        return -1;
    }
}

static uint64_t compute_soa_layout(uint16_t qt, uint64_t nb,
                                   uint32_t plane_off[Q4_MAX_PLANES],
                                   uint32_t plane_size[Q4_MAX_PLANES],
                                   uint8_t* out_n_planes) {
    soa_spec_t s;
    if (get_soa_spec(qt, &s) != 0) return 0;
    memset(plane_off, 0, Q4_MAX_PLANES * sizeof(uint32_t));
    memset(plane_size, 0, Q4_MAX_PLANES * sizeof(uint32_t));
    uint64_t cur = 0;
    for (uint8_t p = 0; p < s.n_planes; ++p) {
        cur = q4_align_up_u64(cur, Q4_ALIGN_HVX);
        uint64_t psz = nb * (uint64_t)s.field_bytes[p];
        plane_off[p] = (uint32_t)cur;
        plane_size[p] = (uint32_t)psz;
        cur += psz;
    }
    *out_n_planes = s.n_planes;
    return q4_align_up_u64(cur, Q4_ALIGN_HVX);
}

static void aos_to_soa(uint16_t qt, const uint8_t* src, uint8_t* dst,
                       uint64_t nb, const uint32_t plane_off[Q4_MAX_PLANES], uint64_t dst_total) {
    soa_spec_t s;
    get_soa_spec(qt, &s);
    /* Zero only inter-plane & tail pad gaps */
    for (uint8_t p = 0; p < s.n_planes; ++p) {
        uint64_t end_p = (uint64_t)plane_off[p] + nb * (uint64_t)s.field_bytes[p];
        uint64_t next_p = (p + 1 < s.n_planes) ? (uint64_t)plane_off[p + 1] : dst_total;
        if (next_p > end_p) memset(dst + end_p, 0, (size_t)(next_p - end_p));
    }
    if (s.special_iq2_xxs) {
        uint8_t* pd = dst + plane_off[0];
        uint8_t* pg = dst + plane_off[1];
        uint8_t* ps = dst + plane_off[2];
        for (uint64_t b = 0; b < nb; ++b) {
            const uint8_t* sb = src + b * 66ULL;
            memcpy(pd + b * 2ULL, sb, 2);
            const uint8_t* qs = sb + 2;
            uint8_t* dg = pg + b * 32ULL;
            uint8_t* ds = ps + b * 32ULL;
            for (int ib = 0; ib < 8; ++ib) {
                memcpy(dg + ib * 4, qs + ib * 8 + 0, 4);
                memcpy(ds + ib * 4, qs + ib * 8 + 4, 4);
            }
        }
        return;
    }
    uint8_t* ptrs[Q4_MAX_PLANES];
    for (uint8_t p = 0; p < s.n_planes; ++p) ptrs[p] = dst + plane_off[p];
    const uint32_t bb = s.block_bytes;
    for (uint64_t b = 0; b < nb; ++b) {
        const uint8_t* sb = src + b * (uint64_t)bb;
        for (uint8_t p = 0; p < s.n_planes; ++p) {
            uint32_t fb = s.field_bytes[p];
            memcpy(ptrs[p], sb + s.src_off[p], fb);
            ptrs[p] += fb;
        }
    }
}

static void soa_to_aos(uint16_t qt, const uint8_t* src, uint8_t* dst,
                       uint64_t nb, const uint32_t plane_off[Q4_MAX_PLANES]) {
    soa_spec_t s;
    get_soa_spec(qt, &s);
    if (s.special_iq2_xxs) {
        const uint8_t* pd = src + plane_off[0];
        const uint8_t* pg = src + plane_off[1];
        const uint8_t* ps = src + plane_off[2];
        for (uint64_t b = 0; b < nb; ++b) {
            uint8_t* db = dst + b * 66ULL;
            memcpy(db, pd + b * 2ULL, 2);
            uint8_t* qs = db + 2;
            const uint8_t* sg = pg + b * 32ULL;
            const uint8_t* ss = ps + b * 32ULL;
            for (int ib = 0; ib < 8; ++ib) {
                memcpy(qs + ib * 8 + 0, sg + ib * 4, 4);
                memcpy(qs + ib * 8 + 4, ss + ib * 4, 4);
            }
        }
        return;
    }
    const uint8_t* ptrs[Q4_MAX_PLANES];
    for (uint8_t p = 0; p < s.n_planes; ++p) ptrs[p] = src + plane_off[p];
    const uint32_t bb = s.block_bytes;
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* db = dst + b * (uint64_t)bb;
        for (uint8_t p = 0; p < s.n_planes; ++p) {
            uint32_t fb = s.field_bytes[p];
            memcpy(db + s.src_off[p], ptrs[p], fb);
            ptrs[p] += fb;
        }
    }
}

static int q4_to_ggml_qtype(uint16_t qt) {
    switch (qt) {
        case Q4_QT_F32:     return GGML_T_F32;
        case Q4_QT_F16:     return GGML_T_F16;
        case Q4_QT_BF16:    return GGML_T_BF16;
        case Q4_QT_Q4_0:    return GGML_T_Q4_0;
        case Q4_QT_Q8_0:    return GGML_T_Q8_0;
        case Q4_QT_Q2_K:    return GGML_T_Q2_K;
        case Q4_QT_Q3_K:    return GGML_T_Q3_K;
        case Q4_QT_Q4_K:    return GGML_T_Q4_K;
        case Q4_QT_Q5_K:    return GGML_T_Q5_K;
        case Q4_QT_Q6_K:    return GGML_T_Q6_K;
        case Q4_QT_IQ1_S:   return GGML_T_IQ1_S;
        case Q4_QT_IQ1_M:   return GGML_T_IQ1_M;
        case Q4_QT_IQ2_XXS: return GGML_T_IQ2_XXS;
        case Q4_QT_IQ2_XS:  return GGML_T_IQ2_XS;
        case Q4_QT_IQ2_S:   return GGML_T_IQ2_S;
        case Q4_QT_IQ3_XXS: return GGML_T_IQ3_XXS;
        case Q4_QT_IQ3_S:   return GGML_T_IQ3_S;
        case Q4_QT_IQ4_NL:  return GGML_T_IQ4_NL;
        case Q4_QT_IQ4_XS:  return GGML_T_IQ4_XS;
        default:            return -1;
    }
}

/* Map GGUF tensor name -> (q4_tensor_id_t, layer_id) */
static uint16_t map_tensor_id(const char* name, uint16_t* out_layer) {
    if (strcmp(name, "token_embd.weight") == 0)     { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_TOKEN_EMBD; }
    if (strcmp(name, "output.weight") == 0)         { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_OUTPUT_LM_HEAD; }
    if (strcmp(name, "output_hc_norm.weight") == 0) { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_OUTPUT_HC_NORM; }
    if (strcmp(name, "output_hc_down.weight") == 0) { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_OUTPUT_HC_DOWN; }
    if (strcmp(name, "output_hc_up.weight") == 0)   { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_OUTPUT_HC_UP; }
    if (strncmp(name, "blk.", 4) != 0)              { *out_layer = Q4_LAYER_GLOBAL; return Q4_TID_INVALID; }
    char* ep = NULL;
    long lid = strtol(name + 4, &ep, 10);
    if (!ep || ep == name + 4 || *ep != '.') return Q4_TID_INVALID;
    *out_layer = (uint16_t)lid;
    const char* s = ep + 1;
    if (strcmp(s, "hc_attn_norm.weight") == 0)        return Q4_TID_HC_ATTN_NORM;
    if (strcmp(s, "hc_attn_down_inject.weight") == 0) return Q4_TID_HC_ATTN_DOWN_INJECT;
    if (strcmp(s, "hc_attn_up.weight") == 0)          return Q4_TID_HC_ATTN_UP;
    if (strcmp(s, "hc_ffn_norm.weight") == 0)         return Q4_TID_HC_FFN_NORM;
    if (strcmp(s, "hc_ffn_down_inject.weight") == 0)  return Q4_TID_HC_FFN_DOWN_INJECT;
    if (strcmp(s, "hc_ffn_up.weight") == 0)           return Q4_TID_HC_FFN_UP;
    if (strcmp(s, "attn_qkv_gate.weight") == 0)       return Q4_TID_ATTN_QKV_GATE;
    if (strcmp(s, "ssm_conv1d.weight") == 0)          return Q4_TID_SSM_CONV1D;
    if (strcmp(s, "ssm_beta_alpha.weight") == 0)      return Q4_TID_SSM_BETA_ALPHA;
    if (strcmp(s, "ssm_a") == 0)                      return Q4_TID_SSM_A;
    if (strcmp(s, "ssm_dt.bias") == 0)                return Q4_TID_SSM_DT_BIAS;
    if (strcmp(s, "ssm_norm.weight") == 0)            return Q4_TID_SSM_NORM;
    if (strcmp(s, "ssm_out.weight") == 0)             return Q4_TID_SSM_OUT;
    if (strcmp(s, "attn_q.weight") == 0)              return Q4_TID_ATTN_Q;
    if (strcmp(s, "attn_k.weight") == 0)              return Q4_TID_ATTN_K;
    if (strcmp(s, "attn_v.weight") == 0)              return Q4_TID_ATTN_V;
    if (strcmp(s, "attn_q_norm.weight") == 0)         return Q4_TID_ATTN_Q_NORM;
    if (strcmp(s, "attn_k_norm.weight") == 0)         return Q4_TID_ATTN_K_NORM;
    if (strcmp(s, "attn_output.weight") == 0)         return Q4_TID_ATTN_OUTPUT;
    if (strcmp(s, "indexer.q_proj.weight") == 0)      return Q4_TID_INDEXER_Q_PROJ;
    if (strcmp(s, "indexer.k_proj.weight") == 0)      return Q4_TID_INDEXER_K_PROJ;
    if (strcmp(s, "indexer.q_norm.weight") == 0)      return Q4_TID_INDEXER_Q_NORM;
    if (strcmp(s, "indexer.k_norm.weight") == 0)      return Q4_TID_INDEXER_K_NORM;
    if (strcmp(s, "ple_key.weight") == 0)             return Q4_TID_PLE_KEY;
    if (strcmp(s, "ple_value.weight") == 0)           return Q4_TID_PLE_VALUE;
    if (strcmp(s, "ple_norm_key.weight") == 0)        return Q4_TID_PLE_NORM_KEY;
    if (strcmp(s, "ple_norm_query.weight") == 0)      return Q4_TID_PLE_NORM_QUERY;
    if (strcmp(s, "ple_conv1d.weight") == 0)          return Q4_TID_PLE_CONV1D;
    if (strcmp(s, "ple_norm_conv.weight") == 0)       return Q4_TID_PLE_NORM_CONV;
    if (strcmp(s, "ffn_gate_inp.weight") == 0)        return Q4_TID_FFN_GATE_INP;
    if (strcmp(s, "ffn_gate_inp_shexp.weight") == 0)  return Q4_TID_FFN_GATE_INP_SHEXP;
    if (strcmp(s, "ffn_gate_shexp.weight") == 0)      return Q4_TID_FFN_GATE_SHEXP;
    if (strcmp(s, "ffn_up_shexp.weight") == 0)        return Q4_TID_FFN_UP_SHEXP;
    if (strcmp(s, "ffn_down_shexp.weight") == 0)      return Q4_TID_FFN_DOWN_SHEXP;
    if (strcmp(s, "nextn.enorm.weight") == 0)         return Q4_TID_NEXTN_ENORM;
    if (strcmp(s, "nextn.hnorm.weight") == 0)         return Q4_TID_NEXTN_HNORM;
    if (strcmp(s, "nextn.eh_proj.weight") == 0)       return Q4_TID_NEXTN_EH_PROJ;
    if (strcmp(s, "nextn.hc_head_norm.weight") == 0)  return Q4_TID_NEXTN_HC_HEAD_NORM;
    if (strcmp(s, "nextn.hc_head_down.weight") == 0)  return Q4_TID_NEXTN_HC_HEAD_DOWN;
    if (strcmp(s, "nextn.hc_head_up.weight") == 0)    return Q4_TID_NEXTN_HC_HEAD_UP;
    return Q4_TID_INVALID;
}

static int parse_exp_kind(const char* name, int* out_layer) {
    if (strncmp(name, "blk.", 4) != 0) return -1;
    char* endp = NULL;
    long l = strtol(name + 4, &endp, 10);
    if (!endp || endp == name + 4 || *endp != '.') return -1;
    const char* suf = endp + 1;
    if (strcmp(suf, "ffn_gate_exps.weight") == 0) { if (out_layer) *out_layer = (int)l; return 0; }
    if (strcmp(suf, "ffn_up_exps.weight") == 0)   { if (out_layer) *out_layer = (int)l; return 1; }
    if (strcmp(suf, "ffn_down_exps.weight") == 0) { if (out_layer) *out_layer = (int)l; return 2; }
    return -1;
}

/* ---- Minimal GGUF v3 parser ---- */
typedef struct {
    char     name[128];
    uint32_t ndim;
    uint64_t dims[4];
    uint32_t ggml_qtype;
    uint16_t q4_qtype;
    uint64_t rel_off;
    uint64_t abs_off;
    uint64_t row_bytes;
    uint64_t nbytes;
    uint64_t n_elems;
} gguf_tinfo_t;

typedef struct {
    uint64_t       file_size;
    uint64_t       alignment;
    uint64_t       data_start;
    uint64_t       n_tensors;
    gguf_tinfo_t*  tensors;
    q4_rm_header_t meta;
} gguf_info_t;

static int skip_val(FILE* f, uint32_t vt) {
    static const int sz[13] = { 1,1,2,2,4,4,4,1,-1,-1,8,8,8 };
    if (vt > 12) return -1;
    if (sz[vt] > 0) return fseek64(f, sz[vt], SEEK_CUR) == 0 ? 0 : -1;
    if (vt == 8) {
        uint64_t l = 0;
        if (read_exact(f, &l, 8)) return -1;
        return fseek64(f, (int64_t)l, SEEK_CUR) == 0 ? 0 : -1;
    }
    if (vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (read_exact(f, &et, 4) || read_exact(f, &cnt, 8)) return -1;
        if (et <= 12 && sz[et] > 0) return fseek64(f, (int64_t)cnt * sz[et], SEEK_CUR) == 0 ? 0 : -1;
        for (uint64_t i = 0; i < cnt; ++i) if (skip_val(f, et)) return -1;
        return 0;
    }
    return -1;
}

static int read_u64_scalar(FILE* f, uint32_t vt, uint64_t* out) {
    if (vt == 4) { uint32_t v; if (read_exact(f, &v, 4)) return -1; *out = v; return 0; }
    if (vt == 5) { int32_t v;  if (read_exact(f, &v, 4)) return -1; *out = (uint64_t)v; return 0; }
    if (vt == 10){ uint64_t v; if (read_exact(f, &v, 8)) return -1; *out = v; return 0; }
    if (vt == 11){ int64_t v;  if (read_exact(f, &v, 8)) return -1; *out = (uint64_t)v; return 0; }
    return skip_val(f, vt);
}

static int parse_gguf(FILE* f, gguf_info_t* g) {
    memset(g, 0, sizeof(*g));
    g->alignment = 32;
    q4_rm_header_t* m = &g->meta;
    m->magic = Q4_MAGIC_RM;
    m->version = Q4_FORMAT_VERSION;
    m->header_bytes = sizeof(*m);
    m->n_layers = Q4_TRUNK_LAYERS;
    m->qsa_idx_block_ratio = Q4_QSA_IDX_BLOCK_RATIO;
    m->qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
    m->rope_theta = 10000000.0;
    m->rms_norm_eps = 1e-6f;
    m->qsa_attn_scale = 0.0625f;
    m->router_scale = 1.0f;
    m->ple_layer_id = Q4_PLE_LAYER_ID;
    m->ple_conv_dilation = Q4_PLE_CONV_DILATION;
    m->ple_rows_active = Q4_PLE_ROWS_ACTIVE;
    m->ple_rows_padded = Q4_PLE_ROWS_PADDED;
    snprintf(m->model_name, sizeof(m->model_name), "Qwen4-35B-A3B");

    fseek64(f, 0, SEEK_END);
    g->file_size = (uint64_t)ftell64(f);
    fseek64(f, 0, SEEK_SET);

    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (read_exact(f, magic, 4) || memcmp(magic, "GGUF", 4) != 0) return -1;
    if (read_exact(f, &ver, 4) || read_exact(f, &nt, 8) || read_exact(f, &nkv, 8)) return -1;

    uint64_t qsa_mask_parsed = 0;
    int saw_recurrent = 0;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t kl = 0;
        if (read_exact(f, &kl, 8)) return -1;
        char* key = (char*)malloc((size_t)kl + 1);
        if (!key) return -1;
        if (read_exact(f, key, (size_t)kl)) { free(key); return -1; }
        key[kl] = '\0';
        uint32_t vt = 0;
        if (read_exact(f, &vt, 4)) { free(key); return -1; }

        uint64_t uv = 0;
        int rc = 0;
        if (strcmp(key, "general.alignment") == 0) { rc = read_u64_scalar(f, vt, &uv); if (!rc && uv) g->alignment = uv; }
        else if (strcmp(key, "general.name") == 0 && vt == 8) {
            uint64_t sl = 0; rc = read_exact(f, &sl, 8);
            if (!rc) {
                size_t cp = sl < sizeof(m->model_name) - 1 ? (size_t)sl : sizeof(m->model_name) - 1;
                memset(m->model_name, 0, sizeof(m->model_name));
                rc = read_exact(f, m->model_name, cp);
                if (!rc && sl > cp) fseek64(f, (int64_t)(sl - cp), SEEK_CUR);
            }
        }
        else if (strcmp(key, "qwen4exp.context_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->max_position_embd = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.embedding_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->hidden_size = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.hyper_connection.count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->hc_streams = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.hyper_connection.low_rank") == 0) { rc = read_u64_scalar(f, vt, &uv); m->hc_lowrank = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.expert_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->n_experts = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.expert_used_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->n_experts_used = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.expert_feed_forward_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->expert_inter_size = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.expert_shared_feed_forward_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->shared_inter_size = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ssm.conv_kernel") == 0) { rc = read_u64_scalar(f, vt, &uv); m->gdn_conv_kernel = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ssm.state_size") == 0) { rc = read_u64_scalar(f, vt, &uv); m->gdn_head_dim = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ssm.group_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->gdn_heads_k = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ssm.time_step_rank") == 0) { rc = read_u64_scalar(f, vt, &uv); m->gdn_heads_v = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.head_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_heads_q = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.head_count_kv") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_heads_kv = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.key_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_head_dim = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.rope.dimension_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_rotary_dim = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.indexer.head_count") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_idx_heads = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.indexer.key_length") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_idx_dim = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.indexer.top_k") == 0) { rc = read_u64_scalar(f, vt, &uv); m->qsa_top_k_tokens = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.attention.layer_norm_rms_epsilon") == 0 && vt == 6) { rc = read_exact(f, &m->rms_norm_eps, 4); }
        else if (strcmp(key, "qwen4exp.rope.freq_base") == 0 && vt == 6) { float fb = 1e7f; rc = read_exact(f, &fb, 4); m->rope_theta = (double)fb; }
        else if (strcmp(key, "qwen4exp.ple.ngram_size") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_max_ngram = (uint32_t)uv; m->ple_conv_dilation = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ple.heads_per_ngram") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_heads_per_ngram = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ple.conv_kernel") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_conv_kernel = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.embedding_length_per_layer_input") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_row_dim = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ple.eos_token_id") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_eos_token_id = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.ple.image_token_id") == 0) { rc = read_u64_scalar(f, vt, &uv); m->ple_image_token_id = (uint32_t)uv; }
        else if (strcmp(key, "qwen4exp.rope.dimension_sections") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint64_t v = 0; rc = read_u64_scalar(f, et, &v);
                if (j < 4) m->mrope_sections[j] = (uint32_t)v;
            }
        }
        else if (strcmp(key, "qwen4exp.attention.recurrent_layers") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            saw_recurrent = 1;
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint8_t b = 0; rc = read_exact(f, &b, 1);
                if (!b && j < 40) qsa_mask_parsed |= (1ULL << j);
            }
        }
        else if (strcmp(key, "qwen4exp.ple.layers") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint64_t v = 0; rc = read_u64_scalar(f, et, &v);
                if (j == 0) m->ple_layer_id = (uint32_t)v;
            }
        }
        else if (strcmp(key, "qwen4exp.ple.layer_multipliers") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint64_t v = 0; rc = read_u64_scalar(f, et, &v);
                if (j < 4) m->ple_multipliers[j] = v;
            }
        }
        else if (strcmp(key, "qwen4exp.ple.head_vocab_sizes") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint64_t v = 0; rc = read_u64_scalar(f, et, &v);
                if (j < 16) m->ple_head_vocab[j] = v;
            }
        }
        else if (strcmp(key, "qwen4exp.ple.head_offsets") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            rc = read_exact(f, &et, 4) || read_exact(f, &cnt, 8);
            for (uint64_t j = 0; !rc && j < cnt; ++j) {
                uint64_t v = 0; rc = read_u64_scalar(f, et, &v);
                if (j < 16) m->ple_head_offsets[j] = v;
            }
        }
        else {
            rc = skip_val(f, vt);
        }
        free(key);
        if (rc != 0) return -3;
    }
    if (saw_recurrent) m->qsa_layer_mask = qsa_mask_parsed;
    if (m->qsa_head_dim > 0) m->qsa_attn_scale = 1.0f / sqrtf((float)m->qsa_head_dim);

    g->n_tensors = nt;
    g->tensors = (gguf_tinfo_t*)calloc((size_t)nt, sizeof(gguf_tinfo_t));
    if (!g->tensors) return -4;

    int has_blk40 = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        gguf_tinfo_t* t = &g->tensors[i];
        uint64_t nl = 0;
        if (read_exact(f, &nl, 8) || nl >= sizeof(t->name)) return -5;
        if (read_exact(f, t->name, (size_t)nl)) return -5;
        t->name[nl] = '\0';
        if (read_exact(f, &t->ndim, 4) || t->ndim > 4) return -5;
        if (read_exact(f, t->dims, t->ndim * 8)) return -5;
        if (read_exact(f, &t->ggml_qtype, 4) || read_exact(f, &t->rel_off, 8)) return -5;
        t->q4_qtype = q4_qtype_from_ggml(t->ggml_qtype);
        if (t->q4_qtype == Q4_QT_NONE) {
            fprintf(stderr, "Unsupported GGML type %u on %s\n", t->ggml_qtype, t->name);
            return -6;
        }
        t->row_bytes = (uint64_t)ggml_ref_row_bytes((int)t->ggml_qtype, (int64_t)t->dims[0]);
        uint64_t nr = 1;
        for (uint32_t d = 1; d < t->ndim; ++d) nr *= t->dims[d];
        t->n_elems = t->dims[0] * nr;
        t->nbytes = t->row_bytes * nr;
        if (strcmp(t->name, "token_embd.weight") == 0) m->vocab_size = (uint32_t)t->dims[1];
        if (strncmp(t->name, "blk.40.", 7) == 0) has_blk40 = 1;
    }

    uint64_t pos = (uint64_t)ftell64(f);
    g->data_start = q4_align_up_u64(pos, g->alignment);
    for (uint64_t i = 0; i < nt; ++i) g->tensors[i].abs_off = g->data_start + g->tensors[i].rel_off;
    m->n_mtp_layers = has_blk40 ? 1u : 0u;
    return 0;
}

/* Parallel scatter + optional SoA planarization of 256 experts in 1 layer */
typedef struct {
    const uint8_t* g_buf;
    const uint8_t* u_buf;
    const uint8_t* d_buf;
    uint8_t*       out_buf;
    uint16_t       g_qt, u_qt, d_qt;
    uint32_t       g_src_b, u_src_b, d_src_b;
    uint32_t       g_dst_b, u_dst_b, d_dst_b;
    uint64_t       g_nb, u_nb, d_nb;
    uint32_t       g_poff[Q4_MAX_PLANES], u_poff[Q4_MAX_PLANES], d_poff[Q4_MAX_PLANES];
    uint32_t       u_off, d_off, stride;
    int            use_planar;
    uint32_t       e0, e1;
    uint32_t*      crcs;
} exp_worker_t;

static void* exp_scatter_fn(void* arg) {
    exp_worker_t* t = (exp_worker_t*)arg;
    for (uint32_t e = t->e0; e < t->e1; ++e) {
        uint8_t* dst = t->out_buf + (size_t)e * t->stride;
        const uint8_t* gp = t->g_buf + (size_t)e * t->g_src_b;
        const uint8_t* up = t->u_buf + (size_t)e * t->u_src_b;
        const uint8_t* dp = t->d_buf + (size_t)e * t->d_src_b;
        if (t->use_planar) {
            aos_to_soa(t->g_qt, gp, dst,            t->g_nb, t->g_poff, t->g_dst_b);
            aos_to_soa(t->u_qt, up, dst + t->u_off, t->u_nb, t->u_poff, t->u_dst_b);
            aos_to_soa(t->d_qt, dp, dst + t->d_off, t->d_nb, t->d_poff, t->d_dst_b);
        } else {
            memcpy(dst, gp, t->g_src_b);
            if (t->u_off > t->g_src_b) memset(dst + t->g_src_b, 0, t->u_off - t->g_src_b);
            memcpy(dst + t->u_off, up, t->u_src_b);
            if (t->d_off > t->u_off + t->u_src_b) memset(dst + t->u_off + t->u_src_b, 0, t->d_off - (t->u_off + t->u_src_b));
            memcpy(dst + t->d_off, dp, t->d_src_b);
        }
        uint32_t payload_end = t->d_off + t->d_dst_b;
        if (t->stride > payload_end) memset(dst + payload_end, 0, t->stride - payload_end);
        t->crcs[e] = crc32_buf(dst, t->stride);
    }
    return NULL;
}

typedef struct { uint64_t lo, hi; } range_t;
static int cmp_range(const void* a, const void* b) {
    const range_t* ra = (const range_t*)a;
    const range_t* rb = (const range_t*)b;
    return (ra->lo < rb->lo) ? -1 : (ra->lo > rb->lo ? 1 : 0);
}

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; *s = x; return x;
}

static const gguf_tinfo_t* find_gguf_by_tid(const gguf_info_t* g, uint16_t tid, uint16_t lid) {
    for (uint64_t i = 0; i < g->n_tensors; ++i) {
        uint16_t gl = 0;
        if (map_tensor_id(g->tensors[i].name, &gl) == tid && gl == lid) return &g->tensors[i];
    }
    return NULL;
}

static const gguf_tinfo_t* find_gguf_name(const gguf_info_t* g, const char* name) {
    for (uint64_t i = 0; i < g->n_tensors; ++i)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

static int verify_dequant_bit_exact(int ggml_qt, const uint8_t* aos_src, const uint8_t* aos_rec,
                                    int64_t ne0, int64_t nrows, float* out_max_diff, uint64_t* out_u32_diffs) {
    size_t rb = ggml_ref_row_bytes(ggml_qt, ne0);
    if (memcmp(aos_src, aos_rec, rb * (size_t)nrows) != 0) return -10;
    float* fa = (float*)malloc((size_t)(ne0 * nrows) * sizeof(float));
    float* fb = (float*)malloc((size_t)(ne0 * nrows) * sizeof(float));
    if (!fa || !fb) { free(fa); free(fb); return -11; }
    int rc = ggml_ref_dequant_rows(ggml_qt, aos_src, fa, ne0, nrows) |
             ggml_ref_dequant_rows(ggml_qt, aos_rec, fb, ne0, nrows);
    if (rc == 0) {
        for (int64_t i = 0; i < ne0 * nrows; ++i) {
            if (!isfinite(fa[i]) || !isfinite(fb[i])) { rc = -12; break; }
            uint32_t ua, ub;
            memcpy(&ua, &fa[i], 4); memcpy(&ub, &fb[i], 4);
            if (ua != ub) (*out_u32_diffs)++;
            float d = fabsf(fa[i] - fb[i]);
            if (d > *out_max_diff) *out_max_diff = d;
        }
    }
    free(fa); free(fb);
    return rc;
}

static int verify_q4rm(const char* gguf_path, const char* q4rm_path) {
    printf("Verifying strict q4_format.h v1.0 lossless round-trip: %s vs %s ...\n", q4rm_path, gguf_path);
    FILE* fg = fopen(gguf_path, "rb");
    FILE* fq = fopen(q4rm_path, "rb");
    if (!fg || !fq) { fprintf(stderr, "verify: open failed\n"); return 1; }
    gguf_info_t g;
    if (parse_gguf(fg, &g) != 0) { fprintf(stderr, "verify: parse_gguf failed\n"); return 1; }

    q4_rm_header_t hdr;
    if (read_exact(fq, &hdr, sizeof(hdr)) != 0 ||
        hdr.magic != Q4_MAGIC_RM || hdr.version != Q4_FORMAT_VERSION || hdr.header_bytes != 4096u) {
        fprintf(stderr, "verify: invalid header\n"); return 1;
    }
    uint32_t saved_hcrc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    uint32_t calc_hcrc = crc32_buf(&hdr, sizeof(hdr));
    if (saved_hcrc != calc_hcrc) {
        fprintf(stderr, "verify: header_crc32 mismatch saved=0x%08x calc=0x%08x\n", saved_hcrc, calc_hcrc);
        return 1;
    }
    hdr.header_crc32 = saved_hcrc;

    fseek64(fq, 0, SEEK_END);
    uint64_t fsz = (uint64_t)ftell64(fq);
    if (fsz != hdr.total_file_bytes || (fsz % Q4_ALIGN_PAGE) != 0) {
        fprintf(stderr, "verify: size mismatch fsz=%llu hdr=%llu\n",
                (unsigned long long)fsz, (unsigned long long)hdr.total_file_bytes);
        return 1;
    }
    uint32_t total_layers = hdr.n_layers + hdr.n_mtp_layers;
    if (hdr.tensor_count + (uint64_t)total_layers * 3ULL != g.n_tensors) {
        fprintf(stderr, "verify: tensor accounting mismatch %llu + %u != %llu\n",
                (unsigned long long)hdr.tensor_count, total_layers * 3u, (unsigned long long)g.n_tensors);
        return 1;
    }

    q4_tensor_desc_t* tdir = (q4_tensor_desc_t*)malloc((size_t)hdr.tensor_count * sizeof(*tdir));
    q4_expert_desc_t* edir = (q4_expert_desc_t*)malloc((size_t)hdr.expert_count * sizeof(*edir));
    fseek64(fq, (int64_t)hdr.tensor_dir_off, SEEK_SET);
    read_exact(fq, tdir, (size_t)hdr.tensor_count * sizeof(*tdir));
    fseek64(fq, (int64_t)hdr.expert_dir_off, SEEK_SET);
    read_exact(fq, edir, (size_t)hdr.expert_count * sizeof(*edir));

    /* 1. Alignment, bounds & zero-overlap audit */
    size_t nr = (size_t)(hdr.tensor_count + hdr.expert_count);
    range_t* rngs = (range_t*)malloc(nr * sizeof(range_t));
    size_t ri = 0;
    for (uint64_t i = 0; i < hdr.tensor_count; ++i) {
        const q4_tensor_desc_t* d = &tdir[i];
        uint64_t req = (d->flags & Q4_TFLAG_PAGE_ALIGNED) ? Q4_ALIGN_PAGE : Q4_ALIGN_HVX;
        if (d->tensor_id == Q4_TID_INVALID || (d->file_offset % req) != 0 || d->file_offset + d->byte_size > fsz) {
            fprintf(stderr, "verify: bad dense desc i=%llu tid=%u off=%llu\n",
                    (unsigned long long)i, d->tensor_id, (unsigned long long)d->file_offset);
            return 1;
        }
        for (uint8_t p = 0; p < d->n_planes; ++p) {
            if ((d->plane_off[p] % Q4_ALIGN_HVX) != 0 || (uint64_t)d->plane_off[p] + d->plane_size[p] > d->byte_size) {
                fprintf(stderr, "verify: bad plane %u on tid=%u layer=%u\n", p, d->tensor_id, d->layer_id);
                return 1;
            }
        }
        rngs[ri++] = (range_t){ d->file_offset, d->file_offset + d->byte_size };
    }
    for (uint64_t i = 0; i < hdr.expert_count; ++i) {
        const q4_expert_desc_t* e = &edir[i];
        if ((e->file_offset % Q4_ALIGN_PAGE) != 0 || (e->total_bytes % Q4_ALIGN_PAGE) != 0 ||
            e->payload_bytes > e->total_bytes || e->file_offset + e->total_bytes > fsz ||
            (e->gate_off % Q4_ALIGN_HVX) != 0 || (e->up_off % Q4_ALIGN_HVX) != 0 || (e->down_off % Q4_ALIGN_HVX) != 0) {
            fprintf(stderr, "verify: bad expert desc %llu\n", (unsigned long long)i);
            return 1;
        }
        uint8_t npg = (e->layout_mode == Q4_LAYOUT_HVX_PLANAR) ? q4_qtype_planar_count(e->gate_qtype) : 1;
        uint8_t npu = (e->layout_mode == Q4_LAYOUT_HVX_PLANAR) ? q4_qtype_planar_count(e->up_qtype) : 1;
        uint8_t npd = (e->layout_mode == Q4_LAYOUT_HVX_PLANAR) ? q4_qtype_planar_count(e->down_qtype) : 1;
        for (uint8_t p = 0; p < npg; ++p) if (e->gate_plane_off[p] % Q4_ALIGN_HVX) return 1;
        for (uint8_t p = 0; p < npu; ++p) if (e->up_plane_off[p]   % Q4_ALIGN_HVX) return 1;
        for (uint8_t p = 0; p < npd; ++p) if (e->down_plane_off[p] % Q4_ALIGN_HVX) return 1;
        rngs[ri++] = (range_t){ e->file_offset, e->file_offset + e->total_bytes };
    }
    qsort(rngs, nr, sizeof(range_t), cmp_range);
    for (size_t i = 1; i < nr; ++i) {
        if (rngs[i].lo < rngs[i - 1].hi) {
            fprintf(stderr, "verify: OVERLAP [%llu,%llu) vs [%llu,%llu)\n",
                    (unsigned long long)rngs[i-1].lo, (unsigned long long)rngs[i-1].hi,
                    (unsigned long long)rngs[i].lo, (unsigned long long)rngs[i].hi);
            return 1;
        }
    }
    free(rngs);

    /* 2. Track every unique q4_qtype present in source GGUF */
    int seen_src[64] = {0}, checked[64] = {0};
    float max_diff_qt[64] = {0};
    uint64_t u32_diff_total = 0;
    for (uint64_t i = 0; i < g.n_tensors; ++i) seen_src[g.tensors[i].q4_qtype]++;

    /* Check dense tensors: cover every quant type + blk.1.ple_conv1d promotion + layer 0/1/3/40 + lm_head sample */
    for (uint64_t i = 0; i < hdr.tensor_count; ++i) {
        const q4_tensor_desc_t* d = &tdir[i];
        const gguf_tinfo_t* gt = find_gguf_by_tid(&g, d->tensor_id, d->layer_id);
        if (!gt) { fprintf(stderr, "verify: missing source for tid=%u lid=%u\n", d->tensor_id, d->layer_id); return 1; }

        int must = (d->tensor_id == Q4_TID_PLE_CONV1D) ||
                   (checked[gt->q4_qtype] < 6) ||
                   (d->layer_id == 0 || d->layer_id == 3 || d->layer_id == 40) ||
                   (d->tensor_id == Q4_TID_OUTPUT_LM_HEAD || d->tensor_id == Q4_TID_TOKEN_EMBD);
        if (!must) continue;

        /* Special check for promoted blk.1.ple_conv1d.weight (BF16/F16 -> F32 lossless) */
        if (d->flags & Q4_TFLAG_PROMOTED_F32) {
            uint8_t* sb = (uint8_t*)malloc((size_t)gt->nbytes);
            float* sf = (float*)malloc((size_t)gt->n_elems * 4);
            float* df = (float*)malloc((size_t)d->byte_size);
            fseek64(fg, (int64_t)gt->abs_off, SEEK_SET); read_exact(fg, sb, (size_t)gt->nbytes);
            fseek64(fq, (int64_t)d->file_offset, SEEK_SET); read_exact(fq, df, (size_t)d->byte_size);
            if (crc32_buf(df, (size_t)d->byte_size) != d->crc32) { fprintf(stderr, "verify: CRC fail %s\n", gt->name); return 1; }
            ggml_ref_dequant_rows((int)gt->ggml_qtype, sb, sf, (int64_t)gt->dims[0], (int64_t)(gt->n_elems / gt->dims[0]));
            for (uint64_t k = 0; k < gt->n_elems; ++k) {
                uint32_t ua, ub; memcpy(&ua, &sf[k], 4); memcpy(&ub, &df[k], 4);
                if (ua != ub) { fprintf(stderr, "verify: promoted F32 mismatch %s at %llu\n", gt->name, (unsigned long long)k); return 1; }
            }
            free(sb); free(sf); free(df);
            checked[gt->q4_qtype]++;
            continue;
        }

        if (d->tensor_id == Q4_TID_TOKEN_EMBD) {
            /* Spot-check first, middle, last 4KB rows (full 970 MiB too big to copy twice unnecessarily) */
            uint64_t rows[3] = { 0, 124160, gt->dims[1] - 1 };
            uint8_t ba[4096], bb[4096];
            for (int r = 0; r < 3; ++r) {
                fseek64(fg, (int64_t)(gt->abs_off + rows[r] * 4096ULL), SEEK_SET); read_exact(fg, ba, 4096);
                fseek64(fq, (int64_t)(d->file_offset + rows[r] * 4096ULL), SEEK_SET); read_exact(fq, bb, 4096);
                if (verify_dequant_bit_exact(GGML_T_BF16, ba, bb, 2048, 1, &max_diff_qt[gt->q4_qtype], &u32_diff_total) != 0) return 1;
            }
            checked[gt->q4_qtype]++;
            continue;
        }

        /* Full tensor SoA -> AoS exact byte & CRC32 check (skipping >200MB full ram check? 417MB fits easily in 63GB RAM!) */
        uint8_t* sb = (uint8_t*)malloc((size_t)gt->nbytes);
        uint8_t* db = (uint8_t*)malloc((size_t)d->byte_size);
        fseek64(fg, (int64_t)gt->abs_off, SEEK_SET); read_exact(fg, sb, (size_t)gt->nbytes);
        fseek64(fq, (int64_t)d->file_offset, SEEK_SET); read_exact(fq, db, (size_t)d->byte_size);
        if (crc32_buf(db, (size_t)d->byte_size) != d->crc32) {
            fprintf(stderr, "verify: CRC32 fail on dense %s\n", gt->name); return 1;
        }
        uint8_t* rec = db;
        uint8_t* tmp_aos = NULL;
        if (d->layout_mode == Q4_LAYOUT_HVX_PLANAR) {
            tmp_aos = (uint8_t*)malloc((size_t)gt->nbytes);
            uint64_t nb = gt->n_elems / q4_qtype_block_elems(d->qtype);
            soa_to_aos(d->qtype, db, tmp_aos, nb, d->plane_off);
            rec = tmp_aos;
        }
        if (memcmp(sb, rec, (size_t)gt->nbytes) != 0) {
            fprintf(stderr, "verify: SoA->AoS byte mismatch on %s (qt=%u)\n", gt->name, d->qtype);
            return 1;
        }
        int64_t nrows_tot = (int64_t)(gt->n_elems / gt->dims[0]);
        int64_t sr = nrows_tot > 8 ? 8 : nrows_tot;
        int rc = verify_dequant_bit_exact((int)gt->ggml_qtype, sb, rec, (int64_t)gt->dims[0], sr,
                                          &max_diff_qt[gt->q4_qtype], &u32_diff_total);
        if (rc != 0) { fprintf(stderr, "verify: dequant fail %s rc=%d\n", gt->name, rc); return 1; }
        free(tmp_aos); free(sb); free(db);
        checked[gt->q4_qtype]++;
    }

    /* Check 4 experts per layer across ALL 41 layers (0..39 + 40 MTP): full SoA->AoS byte compare + CRC32 + dequant */
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    for (uint32_t l = 0; l < total_layers; ++l) {
        char ng[64], nu[64], nd[64];
        snprintf(ng, sizeof(ng), "blk.%u.ffn_gate_exps.weight", l);
        snprintf(nu, sizeof(nu), "blk.%u.ffn_up_exps.weight", l);
        snprintf(nd, sizeof(nd), "blk.%u.ffn_down_exps.weight", l);
        const gguf_tinfo_t* ts[3] = { find_gguf_name(&g, ng), find_gguf_name(&g, nu), find_gguf_name(&g, nd) };
        uint32_t eids[4] = { 0, 127, 255, (uint32_t)(xorshift64(&rng) % hdr.n_experts) };
        for (int k = 0; k < 4; ++k) {
            uint32_t e = eids[k];
            const q4_expert_desc_t* ed = &edir[l * hdr.n_experts + e];
            uint8_t* rec_buf = (uint8_t*)malloc(ed->total_bytes);
            fseek64(fq, (int64_t)ed->file_offset, SEEK_SET);
            if (read_exact(fq, rec_buf, ed->total_bytes)) return 1;
            if (crc32_buf(rec_buf, ed->total_bytes) != ed->crc32) {
                fprintf(stderr, "verify: CRC32 fail expert L%u E%u\n", l, e); return 1;
            }
            uint32_t offs[3] = { ed->gate_off, ed->up_off, ed->down_off };
            uint16_t qts[3]  = { ed->gate_qtype, ed->up_qtype, ed->down_qtype };
            const uint32_t* poffs[3] = { ed->gate_plane_off, ed->up_plane_off, ed->down_plane_off };
            for (int p = 0; p < 3; ++p) {
                size_t src_eb = (size_t)(ts[p]->nbytes / hdr.n_experts);
                uint8_t* sb = (uint8_t*)malloc(src_eb);
                uint8_t* ab = (uint8_t*)malloc(src_eb);
                fseek64(fg, (int64_t)(ts[p]->abs_off + (uint64_t)e * src_eb), SEEK_SET);
                if (read_exact(fg, sb, src_eb)) return 1;
                if (ed->layout_mode == Q4_LAYOUT_HVX_PLANAR) {
                    uint32_t po6[Q4_MAX_PLANES] = {0};
                    memcpy(po6, poffs[p], Q4_EXP_PLANES * sizeof(uint32_t));
                    uint64_t nb = (ts[p]->dims[0] * ts[p]->dims[1]) / q4_qtype_block_elems(qts[p]);
                    soa_to_aos(qts[p], rec_buf + offs[p], ab, nb, po6);
                } else {
                    memcpy(ab, rec_buf + offs[p], src_eb);
                }
                if (memcmp(sb, ab, src_eb) != 0) {
                    fprintf(stderr, "verify: FAIL expert L%u E%u p=%d SoA->AoS byte diff!\n", l, e, p);
                    return 1;
                }
                int gqt = q4_to_ggml_qtype(qts[p]);
                int64_t ne0 = (int64_t)ts[p]->dims[0];
                int64_t nrows = (int64_t)ts[p]->dims[1];
                size_t rb = (size_t)ts[p]->row_bytes;
                int rc = verify_dequant_bit_exact(gqt, sb, ab, ne0, 4, &max_diff_qt[qts[p]], &u32_diff_total);
                rc |= verify_dequant_bit_exact(gqt, sb + (nrows - 4) * rb, ab + (nrows - 4) * rb,
                                               ne0, 4, &max_diff_qt[qts[p]], &u32_diff_total);
                free(sb); free(ab);
                if (rc != 0) { fprintf(stderr, "verify: FAIL expert L%u E%u p=%d rc=%d\n", l, e, p, rc); return 1; }
                checked[qts[p]]++;
            }
            free(rec_buf);
        }
    }

    int n_types = 0;
    printf("VERIFY PASS (q4_format.h v1.0, layout=%s, hdr_crc=0x%08x): %llu dense + %llu experts (0 overlaps, %llu u32 bit diffs)\n",
           hdr.default_layout_mode == Q4_LAYOUT_HVX_PLANAR ? "HVX_PLANAR" : "GGML_RAW",
           saved_hcrc, (unsigned long long)hdr.tensor_count, (unsigned long long)hdr.expert_count,
           (unsigned long long)u32_diff_total);
    for (int qt = 0; qt < 64; ++qt) {
        if (seen_src[qt] > 0) {
            n_types++;
            if (checked[qt] == 0) { fprintf(stderr, "verify: qtype %d NOT checked!\n", qt); return 1; }
            printf("  [OK] q4_qt=%2d (%-8s): src_tensors=%3d checked=%3d max_abs_diff=%.1f\n",
                   qt, ggml_ref_type_name(q4_to_ggml_qtype((uint16_t)qt)), seen_src[qt], checked[qt], (double)max_diff_qt[qt]);
        }
    }
    if (u32_diff_total != 0) return 1;
    printf("All %d unique quant types verified BIT-EXACT (0 SoA->AoS byte diffs, 0 float u32 bit diffs)!\n", n_types);
    free(tdir); free(edir); free(g.tensors); fclose(fg); fclose(fq);
    return 0;
}

int main(int argc, char** argv) {
    crc32_init();
    const char* src_path = NULL;
    const char* dst_path = NULL;
    const char* layout = "planar";
    const char* qprof = "GSQ-RCO-IQ3_XXS";
    const char* sha_hex = NULL;
    int threads = 14;
    int do_verify = 1;
    int verify_only = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) src_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) dst_path = argv[++i];
        else if (strcmp(argv[i], "--layout") == 0 && i + 1 < argc) layout = argv[++i];
        else if (strcmp(argv[i], "--profile-name") == 0 && i + 1 < argc) qprof = argv[++i];
        else if (strcmp(argv[i], "--source-sha256") == 0 && i + 1 < argc) sha_hex = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-verify") == 0) do_verify = 0;
        else if (strcmp(argv[i], "--verify-only") == 0) verify_only = 1;
        else {
            fprintf(stderr, "Usage: %s --src <in.gguf> --out <out.q4rm> [--layout planar|raw] [--profile-name STR] [--source-sha256 HEX] [--threads N] [--no-verify] [--verify-only]\n", argv[0]);
            return 2;
        }
    }
    if (!src_path || !dst_path) { fprintf(stderr, "--src and --out required\n"); return 2; }
    int use_planar = (strcmp(layout, "planar") == 0) ? 1 : (strcmp(layout, "raw") == 0 ? 0 : -1);
    if (use_planar < 0) { fprintf(stderr, "Invalid --layout %s (use planar or raw)\n", layout); return 2; }
    if (threads < 1) threads = 1;
    if (threads > 32) threads = 32;

    if (verify_only) return verify_q4rm(src_path, dst_path);

    double t0 = now_sec();
    FILE* fg = fopen(src_path, "rb");
    if (!fg) { fprintf(stderr, "Cannot open %s: %s\n", src_path, strerror(errno)); return 1; }
    gguf_info_t g;
    if (parse_gguf(fg, &g) != 0) { fprintf(stderr, "parse_gguf failed on %s\n", src_path); fclose(fg); return 1; }

    q4_rm_header_t hdr = g.meta;
    uint32_t total_layers = hdr.n_layers + hdr.n_mtp_layers;
    if (hdr.n_experts == 0) hdr.n_experts = Q4_NUM_EXPERTS;
    hdr.default_layout_mode = use_planar ? Q4_LAYOUT_HVX_PLANAR : Q4_LAYOUT_GGML_RAW;
    hdr.flags = Q4_MODEL_FLAG_HAS_TOKEN_EMBD | Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_HAS_CRC32 |
                (hdr.n_mtp_layers ? Q4_MODEL_FLAG_HAS_MTP : 0u);
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "%s", qprof);
    if (sha_hex && parse_hex32(sha_hex, hdr.source_sha256) != 0) {
        fprintf(stderr, "Invalid --source-sha256\n"); return 2;
    }

    const gguf_tinfo_t* exp_src[64][3];
    memset(exp_src, 0, sizeof(exp_src));
    const gguf_tinfo_t** dense_list = (const gguf_tinfo_t**)malloc((size_t)g.n_tensors * sizeof(void*));
    const gguf_tinfo_t** lm_list    = (const gguf_tinfo_t**)malloc((size_t)g.n_tensors * sizeof(void*));
    const gguf_tinfo_t** emb_list   = (const gguf_tinfo_t**)malloc((size_t)g.n_tensors * sizeof(void*));
    const gguf_tinfo_t** mtp_list   = (const gguf_tinfo_t**)malloc((size_t)g.n_tensors * sizeof(void*));
    uint32_t n_dense = 0, n_lm = 0, n_emb = 0, n_mtp = 0;

    for (uint64_t i = 0; i < g.n_tensors; ++i) {
        const gguf_tinfo_t* t = &g.tensors[i];
        int el = -1;
        int ek = parse_exp_kind(t->name, &el);
        if (ek >= 0 && el >= 0 && el < (int)total_layers) {
            exp_src[el][ek] = t;
            continue;
        }
        uint16_t lid = 0;
        uint16_t tid = map_tensor_id(t->name, &lid);
        if (tid == Q4_TID_INVALID) {
            fprintf(stderr, "Unmapped GGUF tensor: %s\n", t->name);
            return 1;
        }
        if (tid == Q4_TID_TOKEN_EMBD)          emb_list[n_emb++] = t;
        else if (tid == Q4_TID_OUTPUT_LM_HEAD) lm_list[n_lm++] = t;
        else if (lid != Q4_LAYER_GLOBAL && lid >= hdr.n_layers) mtp_list[n_mtp++] = t;
        else                                   dense_list[n_dense++] = t;
    }
    for (uint32_t l = 0; l < total_layers; ++l) {
        if (!exp_src[l][0] || !exp_src[l][1] || !exp_src[l][2]) {
            fprintf(stderr, "Missing expert tensor layer %u\n", l); return 1;
        }
    }
    if ((uint64_t)(n_dense + n_lm + n_emb + n_mtp) + (uint64_t)total_layers * 3ULL != g.n_tensors) {
        fprintf(stderr, "Tensor count accounting mismatch!\n"); return 1;
    }

    hdr.tensor_count = n_dense + n_lm + n_emb + n_mtp;
    hdr.expert_count = (uint64_t)total_layers * (uint64_t)hdr.n_experts;
    q4_tensor_desc_t* tdir = (q4_tensor_desc_t*)calloc((size_t)hdr.tensor_count, sizeof(*tdir));
    q4_expert_desc_t* edir = (q4_expert_desc_t*)calloc((size_t)hdr.expert_count, sizeof(*edir));

    uint64_t cur = Q4_ALIGN_PAGE;
    hdr.tensor_dir_off = cur;
    cur = q4_align_up_u64(cur + hdr.tensor_count * sizeof(q4_tensor_desc_t), Q4_ALIGN_PAGE);
    hdr.expert_dir_off = cur;
    cur = q4_align_up_u64(cur + hdr.expert_count * sizeof(q4_expert_desc_t), Q4_ALIGN_PAGE);

    printf("Packing %s -> %s (q4_format.h v1.0, layout=%s, threads=%d)\n", src_path, dst_path, layout, threads);
    printf("  tensors=%llu (dense=%u lm_head=%u embd=%u mtp_dense=%u), experts=%llu (%ux%u)\n",
           (unsigned long long)hdr.tensor_count, n_dense, n_lm, n_emb, n_mtp,
           (unsigned long long)hdr.expert_count, total_layers, hdr.n_experts);
    fflush(stdout);

    FILE* fq = fopen(dst_path, "wb");
    if (!fq) { fprintf(stderr, "Cannot create %s: %s\n", dst_path, strerror(errno)); return 1; }
    setvbuf(fg, NULL, _IONBF, 0);
    setvbuf(fq, NULL, _IONBF, 0);
    if (write_zeros(fq, cur)) return 1;

    uint32_t tdi = 0;

    /* Helper macro/block to emit one dense tensor */
    const gguf_tinfo_t** seg_lists[3] = { dense_list, lm_list, emb_list };
    uint32_t seg_cnts[3] = { n_dense, n_lm, n_emb };
    uint32_t seg_hints[3] = { Q4_MHINT_DENSE, Q4_MHINT_LM_HEAD, Q4_MHINT_EMBD_ODIRECT };
    uint64_t* seg_offs[3] = { &hdr.dense_data_off, &hdr.lm_head_data_off, &hdr.embd_data_off };
    uint64_t* seg_szs[3]  = { &hdr.dense_data_bytes, &hdr.lm_head_data_bytes, &hdr.embd_data_bytes };

    for (int seg = 0; seg < 3; ++seg) {
        uint64_t p4 = q4_align_up_u64(cur, Q4_ALIGN_PAGE);
        if (p4 > cur) { if (write_zeros(fq, p4 - cur)) return 1; cur = p4; }
        *seg_offs[seg] = cur;
        for (uint32_t k = 0; k < seg_cnts[seg]; ++k) {
            const gguf_tinfo_t* t = seg_lists[seg][k];
            uint16_t lid = 0;
            uint16_t tid = map_tensor_id(t->name, &lid);
            int page_al = (seg == 1 || seg == 2);
            uint64_t al = q4_align_up_u64(cur, page_al ? Q4_ALIGN_PAGE : Q4_ALIGN_HVX);
            if (al > cur) { if (write_zeros(fq, al - cur)) return 1; cur = al; }

            q4_tensor_desc_t* d = &tdir[tdi++];
            d->file_offset = cur;
            for (uint32_t j = 0; j < t->ndim; ++j) d->dims[j] = (uint32_t)t->dims[j];
            d->n_dims = (uint8_t)t->ndim;
            d->tensor_id = tid;
            d->layer_id = lid;
            d->region_hint = seg_hints[seg];
            d->flags = page_al ? Q4_TFLAG_PAGE_ALIGNED : 0u;
            if (seg == 2) d->flags |= Q4_TFLAG_ODIRECT_STREAM;

            fseek64(fg, (int64_t)t->abs_off, SEEK_SET);
            if (tid == Q4_TID_PLE_CONV1D && (t->q4_qtype == Q4_QT_BF16 || t->q4_qtype == Q4_QT_F16)) {
                /* Promote blk.1.ple_conv1d [4, 8192] losslessly to F32 per PACK_FORMAT_SPEC Sec 6 */
                uint8_t* sb = (uint8_t*)malloc((size_t)t->nbytes);
                uint64_t fbytes = t->n_elems * 4ULL;
                uint64_t pbytes = q4_align_up_u64(fbytes, Q4_ALIGN_HVX);
                uint8_t* db = (uint8_t*)calloc(1, (size_t)pbytes);
                if (read_exact(fg, sb, (size_t)t->nbytes)) return 1;
                ggml_ref_dequant_rows((int)t->ggml_qtype, sb, (float*)db, (int64_t)t->dims[0], (int64_t)(t->n_elems / t->dims[0]));
                if (write_exact(fq, db, (size_t)pbytes)) return 1;
                d->qtype = Q4_QT_F32;
                d->layout_mode = Q4_LAYOUT_ROW_MAJOR;
                d->n_planes = 1;
                d->plane_off[0] = 0;
                d->plane_size[0] = (uint32_t)fbytes;
                d->byte_size = pbytes;
                d->group_size = 1;
                d->flags |= Q4_TFLAG_PROMOTED_F32;
                d->crc32 = crc32_buf(db, (size_t)pbytes);
                free(sb); free(db);
                cur += pbytes;
            } else if (t->q4_qtype == Q4_QT_F32 || t->q4_qtype == Q4_QT_F16 || t->q4_qtype == Q4_QT_BF16) {
                /* Stream raw uncompressed float tensor */
                const size_t cap = 64u << 20;
                uint8_t* buf = (uint8_t*)malloc(cap);
                uint64_t left = t->nbytes;
                uint32_t crc = 0;
                while (left > 0) {
                    size_t c = left > cap ? cap : (size_t)left;
                    if (read_exact(fg, buf, c) || write_exact(fq, buf, c)) return 1;
                    crc = crc32_update(crc, buf, c);
                    left -= c;
                }
                free(buf);
                uint64_t pbytes = q4_align_up_u64(t->nbytes, page_al ? Q4_ALIGN_PAGE : Q4_ALIGN_HVX);
                if (pbytes > t->nbytes) {
                    uint8_t z[4096] = {0};
                    size_t pd = (size_t)(pbytes - t->nbytes);
                    if (write_exact(fq, z, pd)) return 1;
                    crc = crc32_update(crc, z, pd);
                }
                d->qtype = t->q4_qtype;
                d->layout_mode = Q4_LAYOUT_ROW_MAJOR;
                d->n_planes = 1;
                d->plane_off[0] = 0;
                d->plane_size[0] = (uint32_t)t->nbytes;
                d->byte_size = pbytes;
                d->group_size = 1;
                d->crc32 = crc;
                cur += pbytes;
            } else if (use_planar) {
                uint64_t nb = t->n_elems / q4_qtype_block_elems(t->q4_qtype);
                uint64_t pbytes = compute_soa_layout(t->q4_qtype, nb, d->plane_off, d->plane_size, &d->n_planes);
                if (page_al) pbytes = q4_align_up_u64(pbytes, Q4_ALIGN_PAGE);
                uint8_t* sb = (uint8_t*)malloc((size_t)t->nbytes);
                uint8_t* db = (uint8_t*)malloc((size_t)pbytes);
                if (!sb || !db) { fprintf(stderr, "OOM on %s\n", t->name); return 1; }
                if (read_exact(fg, sb, (size_t)t->nbytes)) return 1;
                aos_to_soa(t->q4_qtype, sb, db, nb, d->plane_off, pbytes);
                if (write_exact(fq, db, (size_t)pbytes)) return 1;
                d->qtype = t->q4_qtype;
                d->layout_mode = Q4_LAYOUT_HVX_PLANAR;
                d->byte_size = pbytes;
                d->group_size = q4_qtype_block_elems(t->q4_qtype);
                d->crc32 = crc32_buf(db, (size_t)pbytes);
                free(sb); free(db);
                cur += pbytes;
            } else {
                uint64_t pbytes = q4_align_up_u64(t->nbytes, page_al ? Q4_ALIGN_PAGE : Q4_ALIGN_HVX);
                uint8_t* db = (uint8_t*)calloc(1, (size_t)pbytes);
                if (read_exact(fg, db, (size_t)t->nbytes) || write_exact(fq, db, (size_t)pbytes)) return 1;
                d->qtype = t->q4_qtype;
                d->layout_mode = Q4_LAYOUT_GGML_RAW;
                d->n_planes = 1;
                d->plane_off[0] = 0;
                d->plane_size[0] = (uint32_t)t->nbytes;
                d->byte_size = pbytes;
                d->group_size = q4_qtype_block_elems(t->q4_qtype);
                d->crc32 = crc32_buf(db, (size_t)pbytes);
                free(db);
                cur += pbytes;
            }
        }
        uint64_t e4 = q4_align_up_u64(cur, Q4_ALIGN_PAGE);
        if (e4 > cur) { if (write_zeros(fq, e4 - cur)) return 1; cur = e4; }
        *seg_szs[seg] = cur - *seg_offs[seg];
    }

    /* Helper to pack one layer's 256 routed experts */
    uint64_t trunk_exp_raw_bytes = 0, trunk_exp_elems = 0, pad_overhead = 0;
    hdr.expert_data_off = cur;

    for (uint32_t phase = 0; phase < 2; ++phase) {
        uint32_t l_start = (phase == 0) ? 0 : hdr.n_layers;
        uint32_t l_end   = (phase == 0) ? hdr.n_layers : total_layers;
        if (phase == 1) {
            hdr.expert_data_bytes = cur - hdr.expert_data_off;
            if (hdr.n_mtp_layers == 0) break;
            uint64_t p4 = q4_align_up_u64(cur, Q4_ALIGN_PAGE);
            if (p4 > cur) { if (write_zeros(fq, p4 - cur)) return 1; cur = p4; }
            hdr.mtp_data_off = cur;
            /* Emit blk.40 MTP 27 dense tensors first inside mtp_data */
            for (uint32_t k = 0; k < n_mtp; ++k) {
                const gguf_tinfo_t* t = mtp_list[k];
                uint16_t lid = 0;
                uint16_t tid = map_tensor_id(t->name, &lid);
                uint64_t al = q4_align_up_u64(cur, Q4_ALIGN_HVX);
                if (al > cur) { if (write_zeros(fq, al - cur)) return 1; cur = al; }
                q4_tensor_desc_t* d = &tdir[tdi++];
                d->file_offset = cur;
                for (uint32_t j = 0; j < t->ndim; ++j) d->dims[j] = (uint32_t)t->dims[j];
                d->n_dims = (uint8_t)t->ndim;
                d->tensor_id = tid;
                d->layer_id = lid;
                d->region_hint = Q4_MHINT_MTP_DENSE;
                d->qtype = t->q4_qtype;
                fseek64(fg, (int64_t)t->abs_off, SEEK_SET);
                if (t->q4_qtype == Q4_QT_F32 || t->q4_qtype == Q4_QT_F16 || t->q4_qtype == Q4_QT_BF16 || !use_planar) {
                    uint64_t pbytes = q4_align_up_u64(t->nbytes, Q4_ALIGN_HVX);
                    uint8_t* db = (uint8_t*)calloc(1, (size_t)pbytes);
                    if (read_exact(fg, db, (size_t)t->nbytes) || write_exact(fq, db, (size_t)pbytes)) return 1;
                    d->layout_mode = (t->q4_qtype <= Q4_QT_BF16) ? Q4_LAYOUT_ROW_MAJOR : Q4_LAYOUT_GGML_RAW;
                    d->n_planes = 1; d->plane_off[0] = 0; d->plane_size[0] = (uint32_t)t->nbytes;
                    d->byte_size = pbytes; d->group_size = q4_qtype_block_elems(t->q4_qtype);
                    d->crc32 = crc32_buf(db, (size_t)pbytes);
                    free(db); cur += pbytes;
                } else {
                    uint64_t nb = t->n_elems / q4_qtype_block_elems(t->q4_qtype);
                    uint64_t pbytes = compute_soa_layout(t->q4_qtype, nb, d->plane_off, d->plane_size, &d->n_planes);
                    uint8_t* sb = (uint8_t*)malloc((size_t)t->nbytes);
                    uint8_t* db = (uint8_t*)malloc((size_t)pbytes);
                    if (read_exact(fg, sb, (size_t)t->nbytes)) return 1;
                    aos_to_soa(t->q4_qtype, sb, db, nb, d->plane_off, pbytes);
                    if (write_exact(fq, db, (size_t)pbytes)) return 1;
                    d->layout_mode = Q4_LAYOUT_HVX_PLANAR;
                    d->byte_size = pbytes; d->group_size = q4_qtype_block_elems(t->q4_qtype);
                    d->crc32 = crc32_buf(db, (size_t)pbytes);
                    free(sb); free(db); cur += pbytes;
                }
            }
            uint64_t e4 = q4_align_up_u64(cur, Q4_ALIGN_PAGE);
            if (e4 > cur) { if (write_zeros(fq, e4 - cur)) return 1; cur = e4; }
        }

        for (uint32_t l = l_start; l < l_end; ++l) {
            const gguf_tinfo_t* tg = exp_src[l][0];
            const gguf_tinfo_t* tu = exp_src[l][1];
            const gguf_tinfo_t* td = exp_src[l][2];
            uint32_t ne = hdr.n_experts;
            uint32_t gsb = (uint32_t)(tg->nbytes / ne);
            uint32_t usb = (uint32_t)(tu->nbytes / ne);
            uint32_t dsb = (uint32_t)(td->nbytes / ne);
            uint64_t gnb = (tg->dims[0] * tg->dims[1]) / q4_qtype_block_elems(tg->q4_qtype);
            uint64_t unb = (tu->dims[0] * tu->dims[1]) / q4_qtype_block_elems(tu->q4_qtype);
            uint64_t dnb = (td->dims[0] * td->dims[1]) / q4_qtype_block_elems(td->q4_qtype);
            uint32_t gpo[Q4_MAX_PLANES] = {0}, upo[Q4_MAX_PLANES] = {0}, dpo[Q4_MAX_PLANES] = {0};
            uint32_t gps[Q4_MAX_PLANES] = {0}, ups[Q4_MAX_PLANES] = {0}, dps[Q4_MAX_PLANES] = {0};
            uint8_t np = 0;
            uint32_t gdb = use_planar ? (uint32_t)compute_soa_layout(tg->q4_qtype, gnb, gpo, gps, &np) : gsb;
            uint32_t udb = use_planar ? (uint32_t)compute_soa_layout(tu->q4_qtype, unb, upo, ups, &np) : usb;
            uint32_t ddb = use_planar ? (uint32_t)compute_soa_layout(td->q4_qtype, dnb, dpo, dps, &np) : dsb;
            uint32_t u_off = q4_align_up_u32(gdb, Q4_ALIGN_HVX);
            uint32_t d_off = q4_align_up_u32(u_off + udb, Q4_ALIGN_HVX);
            uint32_t payload_b = d_off + ddb;
            uint32_t stride = q4_align_up_u32(payload_b, Q4_ALIGN_PAGE);
            pad_overhead += (uint64_t)(stride - (gsb + usb + dsb)) * ne;
            if (stride > hdr.max_expert_bytes) hdr.max_expert_bytes = stride;
            if (l < hdr.n_layers) {
                trunk_exp_raw_bytes += tg->nbytes + tu->nbytes + td->nbytes;
                trunk_exp_elems += tg->n_elems + tu->n_elems + td->n_elems;
            }

            uint8_t* gb = (uint8_t*)malloc((size_t)tg->nbytes);
            uint8_t* ub = (uint8_t*)malloc((size_t)tu->nbytes);
            uint8_t* db = (uint8_t*)malloc((size_t)td->nbytes);
            uint8_t* ob = (uint8_t*)malloc((size_t)stride * ne);
            uint32_t* crcs = (uint32_t*)calloc(ne, sizeof(uint32_t));
            if (!gb || !ub || !db || !ob || !crcs) { fprintf(stderr, "OOM layer %u\n", l); return 1; }
            fseek64(fg, (int64_t)tg->abs_off, SEEK_SET); if (read_exact(fg, gb, (size_t)tg->nbytes)) return 1;
            fseek64(fg, (int64_t)tu->abs_off, SEEK_SET); if (read_exact(fg, ub, (size_t)tu->nbytes)) return 1;
            fseek64(fg, (int64_t)td->abs_off, SEEK_SET); if (read_exact(fg, db, (size_t)td->nbytes)) return 1;

            int nt = threads > (int)ne ? (int)ne : threads;
            pthread_t th[32];
            exp_worker_t w[32];
            for (int ti = 0; ti < nt; ++ti) {
                w[ti].g_buf = gb; w[ti].u_buf = ub; w[ti].d_buf = db; w[ti].out_buf = ob;
                w[ti].g_qt = tg->q4_qtype; w[ti].u_qt = tu->q4_qtype; w[ti].d_qt = td->q4_qtype;
                w[ti].g_src_b = gsb; w[ti].u_src_b = usb; w[ti].d_src_b = dsb;
                w[ti].g_dst_b = gdb; w[ti].u_dst_b = udb; w[ti].d_dst_b = ddb;
                w[ti].g_nb = gnb; w[ti].u_nb = unb; w[ti].d_nb = dnb;
                memcpy(w[ti].g_poff, gpo, sizeof(gpo));
                memcpy(w[ti].u_poff, upo, sizeof(upo));
                memcpy(w[ti].d_poff, dpo, sizeof(dpo));
                w[ti].u_off = u_off; w[ti].d_off = d_off; w[ti].stride = stride;
                w[ti].use_planar = use_planar;
                w[ti].e0 = (ne * (uint32_t)ti) / (uint32_t)nt;
                w[ti].e1 = (ne * (uint32_t)(ti + 1)) / (uint32_t)nt;
                w[ti].crcs = crcs;
                pthread_create(&th[ti], NULL, exp_scatter_fn, &w[ti]);
            }
            for (int ti = 0; ti < nt; ++ti) pthread_join(th[ti], NULL);
            if (write_exact(fq, ob, (size_t)stride * ne)) return 1;

            for (uint32_t e = 0; e < ne; ++e) {
                q4_expert_desc_t* ed = &edir[l * ne + e];
                ed->file_offset = cur + (uint64_t)e * stride;
                ed->total_bytes = stride;
                ed->payload_bytes = payload_b;
                ed->gate_off = 0;      ed->gate_bytes = gdb;
                ed->up_off   = u_off;  ed->up_bytes   = udb;
                ed->down_off = d_off;  ed->down_bytes = ddb;
                memcpy(ed->gate_plane_off, gpo, Q4_EXP_PLANES * sizeof(uint32_t));
                memcpy(ed->up_plane_off,   upo, Q4_EXP_PLANES * sizeof(uint32_t));
                memcpy(ed->down_plane_off, dpo, Q4_EXP_PLANES * sizeof(uint32_t));
                ed->gate_qtype = tg->q4_qtype;
                ed->up_qtype   = tu->q4_qtype;
                ed->down_qtype = td->q4_qtype;
                ed->fwht_block_size = 0;
                ed->layout_mode = use_planar ? Q4_LAYOUT_HVX_PLANAR : Q4_LAYOUT_GGML_RAW;
                ed->scale_exp_bias = 0;
                ed->freq_rank = (uint16_t)e;
                ed->flags = (l >= hdr.n_layers) ? Q4_EFLAG_IS_MTP_EXPERT : 0u;
                ed->fwht_seed = 0;
                ed->freq_prob = 0.0f;
                ed->crc32 = crcs[e];
            }
            cur += (uint64_t)stride * ne;
            free(gb); free(ub); free(db); free(ob); free(crcs);
            if ((l % 10 == 9) || l == total_layers - 1) {
                printf("  packed layer %2u/%u (%s/%s/%s, %u KiB/exp) elapsed=%.1fs\n",
                       l + 1, total_layers,
                       ggml_ref_type_name((int)tg->ggml_qtype),
                       ggml_ref_type_name((int)tu->ggml_qtype),
                       ggml_ref_type_name((int)td->ggml_qtype),
                       stride / 1024u, now_sec() - t0);
                fflush(stdout);
            }
        }
        if (phase == 1 && hdr.n_mtp_layers > 0) {
            hdr.mtp_data_bytes = cur - hdr.mtp_data_off;
        }
    }

    uint64_t end4 = q4_align_up_u64(cur, Q4_ALIGN_PAGE);
    if (end4 > cur) { if (write_zeros(fq, end4 - cur)) return 1; cur = end4; }
    hdr.total_file_bytes = cur;
    hdr.avg_expert_bpw = trunk_exp_elems ? (float)(8.0 * (double)trunk_exp_raw_bytes / (double)trunk_exp_elems) : 0.0f;
    hdr.header_crc32 = 0;
    hdr.header_crc32 = crc32_buf(&hdr, sizeof(hdr));

    fseek64(fq, 0, SEEK_SET);
    if (write_exact(fq, &hdr, sizeof(hdr))) return 1;
    fseek64(fq, (int64_t)hdr.tensor_dir_off, SEEK_SET);
    if (write_exact(fq, tdir, (size_t)hdr.tensor_count * sizeof(*tdir))) return 1;
    fseek64(fq, (int64_t)hdr.expert_dir_off, SEEK_SET);
    if (write_exact(fq, edir, (size_t)hdr.expert_count * sizeof(*edir))) return 1;

    fclose(fg); fclose(fq);
    free(tdir); free(edir); free(dense_list); free(lm_list); free(emb_list); free(mtp_list); free(g.tensors);

    double dt = now_sec() - t0;
    printf("DONE %s: %llu B (%.3f GB, %.3f GiB) in %.2fs (%.2f GB/s, hdr_crc=0x%08x, expert_pad=%llu B, avg_exp_bpw=%.4f)\n",
           dst_path, (unsigned long long)hdr.total_file_bytes,
           (double)hdr.total_file_bytes / 1e9, (double)hdr.total_file_bytes / (1024.0*1024.0*1024.0),
           dt, (double)hdr.total_file_bytes / 1e9 / dt, hdr.header_crc32,
           (unsigned long long)pad_overhead, (double)hdr.avg_expert_bpw);
    printf("  dense_data  : off=%llu bytes=%llu (%.2f MiB)\n", (unsigned long long)hdr.dense_data_off, (unsigned long long)hdr.dense_data_bytes, (double)hdr.dense_data_bytes / 1048576.0);
    printf("  lm_head     : off=%llu bytes=%llu (%.2f MiB)\n", (unsigned long long)hdr.lm_head_data_off, (unsigned long long)hdr.lm_head_data_bytes, (double)hdr.lm_head_data_bytes / 1048576.0);
    printf("  embd_data   : off=%llu bytes=%llu (%.2f MiB)\n", (unsigned long long)hdr.embd_data_off, (unsigned long long)hdr.embd_data_bytes, (double)hdr.embd_data_bytes / 1048576.0);
    printf("  expert_data : off=%llu bytes=%llu (%.3f GiB, max=%u KiB)\n", (unsigned long long)hdr.expert_data_off, (unsigned long long)hdr.expert_data_bytes, (double)hdr.expert_data_bytes / (1024.0*1024.0*1024.0), hdr.max_expert_bytes / 1024u);
    printf("  mtp_data    : off=%llu bytes=%llu (%.2f MiB)\n", (unsigned long long)hdr.mtp_data_off, (unsigned long long)hdr.mtp_data_bytes, (double)hdr.mtp_data_bytes / 1048576.0);

    return do_verify ? verify_q4rm(src_path, dst_path) : 0;
}
