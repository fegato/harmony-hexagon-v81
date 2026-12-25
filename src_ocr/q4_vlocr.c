/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_vlocr.c — Bare-Metal C11 Q4VLOCR v1 ("Q4VO") Vision-Language OCR Runtime
 *
 * Self-contained single-pass Vision-Language OCR engine for Qwen3.5-0.8B models:
 *   - ATH-MaaS/OvisOCR3 (12L ViT + 24L = 18 GDN + 6 GQA, gqa_layer_mask=0x00888888)
 *   - SalahALHaismawi/Nuqta-Arabic-OCR-0.8B (12L ViT + 26L = 18 GDN + 8 GQA, 0x03111888)
 *   - lightonai/LightOnOCR-3-0.8B (12L ViT + 24L)
 *
 * Key engineering invariants:
 *   - Fail-closed O_NOFOLLOW | O_CLOEXEC loader with Header CRC32, Directory CRC32,
 *     optional per-tensor CRC32, and streaming FIPS 180-4 SHA-256 verification.
 *   - 4KB & 16KB page-size safe mmap alignment: ViT section is mapped lazily ONLY
 *     during image encoding and immediately released via madvise(MADV_DONTNEED) +
 *     munmap() before LLM decode (0 B ViT weight RAM resident during decode!).
 *   - Full 12L ViT: aspect-ratio-preserving smart resize, Keys bicubic resize,
 *     patchify, bilinear align_corners=true pos_embed, 2D NeoX RoPE, FP32 LayerNorm,
 *     online-softmax tiled FlashAttention, gelu_pytorch_tanh MLP, 2x2 spatial merger.
 *   - Full 24L/26L hybrid GDN+GQA decoder driven by gqa_layer_mask:
 *     strictly FP32 GDN recurrent state S_mat + causal conv1d, 3D interleaved M-RoPE,
 *     gated GQA + QK-norm + FP16/FP32 KV cache, SwiGLU MLP, greedy + repetition-loop
 *     guard + valid-UTF-8 streaming token callback.
 *   - Base ARMv8.0-A NEON fast paths ONLY (PER_TU_ARM64_BASE_C_ISA_LEAKS = 0).
 */

#define _GNU_SOURCE
#include "q4_vlocr.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 0
#endif

#define Q4_VLOCR_MAX_IMG_DIM           8192u
#define Q4_VLOCR_MAX_DECODED_PIXELS    (32u * 1024u * 1024u)
#define Q4_VLOCR_MAX_LLM_STATE_BYTES   (2ULL * 1024ULL * 1024ULL * 1024ULL)
#define Q4_VLOCR_MAX_VIT_SCRATCH_BYTES (1024ULL * 1024ULL * 1024ULL)
#define Q4_VLOCR_MAX_VIT_TOKENS        65536u
#define Q4_VLOCR_DEFAULT_MAX_CTX       4096u
#define Q4_VLOCR_MAX_CTX_CAP           32768u
#define Q4_VLOCR_FLASH_KV_TILE         64u

/* =========================================================================
 * 1. Portable Helpers: Finiteness, IEEE FP16, CRC32 & Streaming SHA-256
 * ========================================================================= */

static inline bool vl_f32_isfinite(float v) {
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7F800000u) != 0x7F800000u;
}

static inline uint16_t vl_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static inline uint32_t vl_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static inline float vl_rd_f32_unaligned(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline float vl_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15u) << 31u;
    const uint32_t exp  = (uint32_t)(h >> 10u) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e--;
            }
            m &= 0x03FFu;
            f_bits = sign | ((uint32_t)(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &f_bits, sizeof(out));
    return out;
}

static inline uint16_t vl_f32_to_fp16(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp  = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255u) {
        if (mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    const int32_t he = (int32_t)exp - 127 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);
    if (he <= 0) {
        if (he < -10) return (uint16_t)sign;
        const uint32_t m = (mant | 0x00800000u) >> (uint32_t)(1 - he);
        return (uint16_t)(sign | ((m + 0x1000u) >> 13u));
    }
    uint32_t h = sign | ((uint32_t)he << 10u) | (mant >> 13u);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (h & 1u) != 0u)) {
        h += 1u;
    }
    return (uint16_t)h;
}

uint32_t q4_vlocr_crc32(const void *data, size_t len) {
    if (!data && len > 0u) return 0u;
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            const uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* Streaming FIPS 180-4 SHA-256 (avoids mapping ViT section during verification) */
typedef struct vl_sha256_ctx {
    uint32_t st[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;
} vl_sha256_ctx_t;

static const uint32_t k_vl_sha256_k[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t vl_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void vl_sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24u) | ((uint32_t)blk[i * 4 + 1] << 16u) |
               ((uint32_t)blk[i * 4 + 2] << 8u)  |  (uint32_t)blk[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = vl_rotr32(w[i - 15], 7u) ^ vl_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = vl_rotr32(w[i - 2], 17u) ^ vl_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t S1  = vl_rotr32(e, 6u) ^ vl_rotr32(e, 11u) ^ vl_rotr32(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + k_vl_sha256_k[i] + w[i];
        const uint32_t S0  = vl_rotr32(a, 2u) ^ vl_rotr32(a, 13u) ^ vl_rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void vl_sha256_init(vl_sha256_ctx_t *ctx) {
    ctx->st[0] = 0x6a09e667u; ctx->st[1] = 0xbb67ae85u;
    ctx->st[2] = 0x3c6ef372u; ctx->st[3] = 0xa54ff53au;
    ctx->st[4] = 0x510e527fu; ctx->st[5] = 0x9b05688cu;
    ctx->st[6] = 0x1f83d9abu; ctx->st[7] = 0x5be0cd19u;
    ctx->total_len = 0ULL;
    ctx->buf_len   = 0u;
}

static void vl_sha256_update(vl_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    ctx->total_len += (uint64_t)len;
    size_t pos = 0u;
    if (ctx->buf_len > 0u) {
        const size_t need = 64u - ctx->buf_len;
        const size_t take = (len < need) ? len : need;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        pos += take;
        if (ctx->buf_len == 64u) {
            vl_sha256_compress(ctx->st, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (pos + 64u <= len) {
        vl_sha256_compress(ctx->st, data + pos);
        pos += 64u;
    }
    if (pos < len) {
        const size_t rem = len - pos;
        memcpy(ctx->buf, data + pos, rem);
        ctx->buf_len = rem;
    }
}

static void vl_sha256_final(vl_sha256_ctx_t *ctx, uint8_t out[32]) {
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (ctx->buf_len > 0u) memcpy(tail, ctx->buf, ctx->buf_len);
    tail[ctx->buf_len] = 0x80u;
    const size_t pad_len = (ctx->buf_len < 56u) ? 64u : 128u;
    const uint64_t bits = ctx->total_len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[pad_len - 8u + (size_t)i] = (uint8_t)(bits >> (56 - i * 8));
    }
    vl_sha256_compress(ctx->st, tail);
    if (pad_len == 128u) vl_sha256_compress(ctx->st, tail + 64u);
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)(ctx->st[i] >> 24u);
        out[i * 4 + 1] = (uint8_t)(ctx->st[i] >> 16u);
        out[i * 4 + 2] = (uint8_t)(ctx->st[i] >> 8u);
        out[i * 4 + 3] = (uint8_t)(ctx->st[i]);
    }
}

static bool vl_ct_memeq(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0u;
    for (size_t i = 0u; i < n; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0u;
}

static int vl_pread_exact(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *dst = (uint8_t *)buf;
    size_t got = 0u;
    while (got < len) {
        ssize_t n = pread(fd, dst + got, len - got, (off_t)(off + (uint64_t)got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return Q4_VLOCR_ERR_IO;
        }
        if (n == 0) return Q4_VLOCR_ERR_FORMAT;
        got += (size_t)n;
    }
    return Q4_VLOCR_OK;
}

/* Page-aligned mmap helper safe on BOTH 4KB and Android 16KB page kernels */
typedef struct vl_mmap_region {
    uint8_t *raw_base;
    size_t   raw_len;
    const uint8_t *data;
    uint64_t file_off;
    size_t   data_len;
} vl_mmap_region_t;

static int vl_mmap_section(int fd, uint64_t file_off, size_t len, vl_mmap_region_t *out) {
    memset(out, 0, sizeof(*out));
    if (fd < 0 || len == 0u) return Q4_VLOCR_ERR_ARG;
    long ps_l = sysconf(_SC_PAGESIZE);
    size_t ps = (ps_l > 0) ? (size_t)ps_l : 4096u;
    if ((ps & (ps - 1u)) != 0u) ps = 4096u;
    const uint64_t aligned_off = file_off & ~((uint64_t)ps - 1ULL);
    const size_t   delta       = (size_t)(file_off - aligned_off);
    if (len > SIZE_MAX - delta) return Q4_VLOCR_ERR_FORMAT;
    const size_t map_len = len + delta;
    void *mp = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, (off_t)aligned_off);
    if (mp == MAP_FAILED) return Q4_VLOCR_ERR_IO;
    out->raw_base = (uint8_t *)mp;
    out->raw_len  = map_len;
    out->data     = (const uint8_t *)mp + delta;
    out->file_off = file_off;
    out->data_len = len;
    return Q4_VLOCR_OK;
}

static void vl_munmap_section(vl_mmap_region_t *reg) {
    if (!reg || !reg->raw_base) return;
#if defined(MADV_DONTNEED)
    (void)madvise(reg->raw_base, reg->raw_len, MADV_DONTNEED);
#endif
    (void)munmap(reg->raw_base, reg->raw_len);
    memset(reg, 0, sizeof(*reg));
}

/* =========================================================================
 * 2. Pure Fail-Closed Container Validators (Header & Descriptors)
 * ========================================================================= */

int q4_vlocr_validate_header(const q4_vlocr_header_t *hdr, uint64_t file_size) {
    if (!hdr) return Q4_VLOCR_ERR_ARG;
    if (file_size < (uint64_t)Q4_VLOCR_HEADER_BYTES) return Q4_VLOCR_ERR_FORMAT;
    if (hdr->magic != Q4_VLOCR_MAGIC ||
        hdr->version != Q4_VLOCR_VERSION ||
        hdr->header_bytes != Q4_VLOCR_HEADER_BYTES ||
        hdr->tensor_align != Q4_VLOCR_TENSOR_ALIGN ||
        hdr->page_align != Q4_VLOCR_PAGE_ALIGN ||
        hdr->reserved_id0 != 0u ||
        hdr->vit_reserved0 != 0u ||
        hdr->llm_reserved0 != 0u ||
        hdr->llm_reserved1 != 0u ||
        hdr->total_file_bytes != file_size) {
        return Q4_VLOCR_ERR_FORMAT;
    }

    /* Header CRC32 over bytes [0 .. offsetof(header_crc32)) + zero reserved pad */
    const uint32_t calc_crc = q4_vlocr_crc32(hdr, offsetof(q4_vlocr_header_t, header_crc32));
    if (calc_crc != hdr->header_crc32) return Q4_VLOCR_ERR_INTEGRITY;
    for (size_t i = 0u; i < sizeof(hdr->pad); i++) {
        if (hdr->pad[i] != 0u) return Q4_VLOCR_ERR_FORMAT;
    }

    /* ViT geometry invariants (with strict upper bounds & overflow guards) */
    if (hdr->vit_depth == 0u || hdr->vit_depth > Q4_VLOCR_MAX_VIT_LAYERS ||
        hdr->vit_hidden_size == 0u || hdr->vit_hidden_size > 8192u ||
        hdr->vit_num_heads == 0u || hdr->vit_num_heads > 128u ||
        hdr->vit_head_dim == 0u || hdr->vit_head_dim > 512u ||
        (hdr->vit_head_dim % 4u) != 0u ||
        (uint64_t)hdr->vit_num_heads * (uint64_t)hdr->vit_head_dim != (uint64_t)hdr->vit_hidden_size ||
        hdr->vit_intermediate_size == 0u || hdr->vit_intermediate_size > 32768u ||
        hdr->vit_in_channels != 3u ||
        hdr->vit_patch_size == 0u || hdr->vit_patch_size > 64u ||
        (hdr->vit_temporal_patch != 1u && hdr->vit_temporal_patch != 2u) ||
        hdr->vit_spatial_merge != 2u ||
        hdr->vit_pos_grid_size == 0u || hdr->vit_pos_grid_size > 512u ||
        (uint64_t)hdr->vit_pos_grid_size * (uint64_t)hdr->vit_pos_grid_size != (uint64_t)hdr->vit_num_pos_embed ||
        hdr->vit_merger_hidden_size == 0u || hdr->vit_merger_hidden_size > 32768u ||
        hdr->vit_out_hidden_size == 0u || hdr->vit_out_hidden_size > 16384u ||
        hdr->vit_out_hidden_size != hdr->llm_hidden_size ||
        !vl_f32_isfinite(hdr->vit_norm_eps) || hdr->vit_norm_eps < 0.0f ||
        !vl_f32_isfinite(hdr->vit_rope_theta) || hdr->vit_rope_theta <= 1.0f) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    for (int c = 0; c < 3; c++) {
        if (!vl_f32_isfinite(hdr->vit_image_mean[c]) ||
            !vl_f32_isfinite(hdr->vit_image_std[c]) ||
            !(hdr->vit_image_std[c] > 0.0f)) {
            return Q4_VLOCR_ERR_FORMAT;
        }
    }
    if (hdr->img_min_pixels > Q4_VLOCR_MAX_DECODED_PIXELS ||
        hdr->img_max_pixels > Q4_VLOCR_MAX_DECODED_PIXELS ||
        (hdr->img_max_pixels > 0u && hdr->img_min_pixels > hdr->img_max_pixels)) {
        return Q4_VLOCR_ERR_FORMAT;
    }

    /* LLM geometry invariants (strict upper bounds & checked uint64_t products) */
    if (hdr->llm_num_layers == 0u || hdr->llm_num_layers > Q4_VLOCR_MAX_LLM_LAYERS ||
        hdr->llm_hidden_size == 0u || hdr->llm_hidden_size > 16384u ||
        hdr->llm_intermediate_size == 0u || hdr->llm_intermediate_size > 65536u ||
        hdr->vocab_size == 0u || hdr->vocab_size > 1048576u ||
        hdr->pruned_vocab_size == 0u ||
        hdr->pruned_vocab_size > hdr->vocab_size ||
        hdr->gqa_q_heads == 0u || hdr->gqa_q_heads > 128u ||
        hdr->gqa_kv_heads == 0u || hdr->gqa_kv_heads > 128u ||
        (hdr->gqa_q_heads % hdr->gqa_kv_heads) != 0u ||
        hdr->gqa_head_dim < 4u || hdr->gqa_head_dim > 1024u ||
        hdr->rope_rot_dim < 2u || hdr->rope_rot_dim > hdr->gqa_head_dim ||
        (hdr->rope_rot_dim & 1u) != 0u ||
        !vl_f32_isfinite(hdr->llm_rope_theta) || hdr->llm_rope_theta <= 1.0f ||
        !vl_f32_isfinite(hdr->llm_rms_norm_eps) || hdr->llm_rms_norm_eps < 0.0f ||
        hdr->gdn_k_heads == 0u || hdr->gdn_k_heads > 128u ||
        hdr->gdn_v_heads == 0u || hdr->gdn_v_heads > 128u ||
        hdr->gdn_k_dim == 0u || hdr->gdn_k_dim > 512u ||
        hdr->gdn_v_dim == 0u || hdr->gdn_v_dim > 512u ||
        hdr->gdn_conv_kernel == 0u || hdr->gdn_conv_kernel > 16u) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    {
        const uint64_t gdn_qdim64 = (uint64_t)hdr->gdn_k_heads * (uint64_t)hdr->gdn_k_dim;
        const uint64_t gdn_vdim64 = (uint64_t)hdr->gdn_v_heads * (uint64_t)hdr->gdn_v_dim;
        const uint64_t c_ssm64    = 2ULL * gdn_qdim64 + gdn_vdim64;
        const uint64_t smat64     = (uint64_t)hdr->gdn_v_heads * (uint64_t)hdr->gdn_k_dim * (uint64_t)hdr->gdn_v_dim;
        const uint64_t hist64     = c_ssm64 * (uint64_t)(hdr->gdn_conv_kernel > 1u ? (hdr->gdn_conv_kernel - 1u) : 1u);
        const uint64_t q_mult     = ((hdr->flags & Q4_VLOCR_FLAG_GQA_GATED) != 0u) ? 2ULL : 1ULL;
        const uint64_t q_rows64   = (uint64_t)hdr->gqa_q_heads * (uint64_t)hdr->gqa_head_dim * q_mult;
        const uint64_t kv_tok64   = (uint64_t)hdr->gqa_kv_heads * (uint64_t)hdr->gqa_head_dim;
        if (gdn_qdim64 == 0ULL || gdn_qdim64 > 65536ULL ||
            gdn_vdim64 == 0ULL || gdn_vdim64 > 65536ULL ||
            c_ssm64 == 0ULL || c_ssm64 > 196608ULL ||
            smat64 == 0ULL || smat64 > (64ULL * 1024ULL * 1024ULL) ||
            hist64 > (64ULL * 1024ULL * 1024ULL) ||
            q_rows64 == 0ULL || q_rows64 > 65536ULL ||
            kv_tok64 == 0ULL || kv_tok64 > 65536ULL) {
            return Q4_VLOCR_ERR_FORMAT;
        }
    }
    const uint64_t mrope_sum = (uint64_t)hdr->mrope_section[0] +
                               (uint64_t)hdr->mrope_section[1] +
                               (uint64_t)hdr->mrope_section[2];
    if (mrope_sum * 2ULL != (uint64_t)hdr->rope_rot_dim) {
        return Q4_VLOCR_ERR_FORMAT;
    }

    /* Overflow-safe monotonic section bounds */
    if (hdr->vit_tensor_count == 0u || hdr->vit_tensor_count > Q4_VLOCR_MAX_TENSORS ||
        hdr->llm_tensor_count == 0u || hdr->llm_tensor_count > Q4_VLOCR_MAX_TENSORS) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    const uint64_t exp_vit_dir = (uint64_t)hdr->vit_tensor_count * (uint64_t)sizeof(q4_vlocr_tensor_desc_t);
    const uint64_t exp_llm_dir = (uint64_t)hdr->llm_tensor_count * (uint64_t)sizeof(q4_vlocr_tensor_desc_t);
    if (hdr->vit_dir_off != (uint64_t)Q4_VLOCR_HEADER_BYTES ||
        hdr->vit_dir_bytes != exp_vit_dir ||
        hdr->vit_dir_bytes > file_size - hdr->vit_dir_off ||
        hdr->llm_dir_off < hdr->vit_dir_off + hdr->vit_dir_bytes ||
        (hdr->llm_dir_off & 7ULL) != 0ULL ||
        hdr->llm_dir_off > file_size ||
        hdr->llm_dir_bytes != exp_llm_dir ||
        hdr->llm_dir_bytes > file_size - hdr->llm_dir_off) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    const uint64_t after_dirs = hdr->llm_dir_off + hdr->llm_dir_bytes;

    if (hdr->vit_data_off < after_dirs ||
        (hdr->vit_data_off % (uint64_t)Q4_VLOCR_PAGE_ALIGN) != 0ULL ||
        hdr->vit_data_off > file_size ||
        hdr->vit_data_bytes == 0ULL ||
        hdr->vit_data_bytes > file_size - hdr->vit_data_off) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    const uint64_t vit_end = hdr->vit_data_off + hdr->vit_data_bytes;
    if (hdr->llm_data_off < vit_end ||
        (hdr->llm_data_off % (uint64_t)Q4_VLOCR_PAGE_ALIGN) != 0ULL ||
        hdr->llm_data_off > file_size ||
        hdr->llm_data_bytes == 0ULL ||
        hdr->llm_data_bytes != file_size - hdr->llm_data_off) {
        return Q4_VLOCR_ERR_FORMAT;
    }

    if ((hdr->flags & Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP) != 0u) {
        const uint64_t exp_vm = (uint64_t)hdr->pruned_vocab_size * 4ULL;
        if (hdr->vocab_map_off < after_dirs ||
            (hdr->vocab_map_off & 3ULL) != 0ULL ||
            hdr->vocab_map_bytes != exp_vm ||
            hdr->vocab_map_off > hdr->vit_data_off ||
            hdr->vocab_map_bytes > hdr->vit_data_off - hdr->vocab_map_off) {
            return Q4_VLOCR_ERR_FORMAT;
        }
    }
    if ((hdr->flags & Q4_VLOCR_FLAG_HAS_TOK_TABLE) != 0u) {
        if (hdr->tok_table_off < after_dirs ||
            (hdr->tok_table_off & 3ULL) != 0ULL ||
            hdr->tok_table_bytes < 12ULL ||
            hdr->tok_table_off > hdr->vit_data_off ||
            hdr->tok_table_bytes > hdr->vit_data_off - hdr->tok_table_off) {
            return Q4_VLOCR_ERR_FORMAT;
        }
    }

    return Q4_VLOCR_OK;
}

int q4_vlocr_validate_tensor_desc(const q4_vlocr_tensor_desc_t *td,
                                  uint64_t section_lo,
                                  uint64_t section_hi,
                                  uint32_t tensor_align) {
    if (!td || section_hi < section_lo || tensor_align == 0u) return Q4_VLOCR_ERR_ARG;
    if ((tensor_align & (tensor_align - 1u)) != 0u) return Q4_VLOCR_ERR_ARG;
    if (td->qtype > Q4_VLOCR_QT_W4_G64) return Q4_VLOCR_ERR_FORMAT;
    const uint64_t exp = q4_vlocr_tensor_expected_bytes(td->qtype, td->rows, td->cols);
    if (exp == 0ULL || td->byte_size != exp) return Q4_VLOCR_ERR_FORMAT;
    if (td->file_offset < section_lo || td->file_offset > section_hi) return Q4_VLOCR_ERR_FORMAT;
    if ((td->file_offset & ((uint64_t)tensor_align - 1ULL)) != 0ULL) return Q4_VLOCR_ERR_FORMAT;
    if (td->byte_size > section_hi - td->file_offset) return Q4_VLOCR_ERR_FORMAT;
    return Q4_VLOCR_OK;
}

/* =========================================================================
 * 3. Base ARMv8.0-A NEON + Scalar Quantized Linear & Math Primitives
 *    (Strictly ZERO dotprod / i8mm / fullfp16 instructions!)
 * ========================================================================= */

static inline float vl_sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = expf(x);
    return z / (1.0f + z);
}

static inline float vl_silu(float x) {
    return x * vl_sigmoid(x);
}

static inline float vl_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static inline float vl_gelu_tanh(float z) {
    const float k = 0.7978845608028654f;
    return 0.5f * z * (1.0f + tanhf(k * z * (1.0f + 0.044715f * z * z)));
}

static inline float vl_gelu_erf(float z) {
    return 0.5f * z * (1.0f + erff(z * 0.7071067811865475f));
}

static void vl_rmsnorm(const float *x, const float *w, float *y,
                       uint32_t dim, float eps, bool plus_one) {
    double ssq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)x[i];
        ssq += v * v;
    }
    const float inv = (float)(1.0 / sqrt(ssq / (double)dim + (double)eps));
    if (w) {
        if (plus_one) {
            for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv * (1.0f + w[i]);
        } else {
            for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv * w[i];
        }
    } else {
        for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv;
    }
}

static void vl_l2norm_inplace(float *x, uint32_t dim, float eps) {
    double ssq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        const double v = (double)x[i];
        ssq += v * v;
    }
    const float inv = (float)(1.0 / sqrt(ssq + (double)eps));
    for (uint32_t i = 0u; i < dim; i++) x[i] *= inv;
}

static void vl_layernorm_rows(const float *x, const float *g, const float *b,
                              float *y, uint32_t rows, uint32_t dim, float eps) {
    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
        double sum = 0.0;
        for (uint32_t d = 0u; d < dim; d++) sum += (double)xr[d];
        const float mean = (float)(sum / (double)dim);
        double var = 0.0;
        for (uint32_t d = 0u; d < dim; d++) {
            const double diff = (double)xr[d] - (double)mean;
            var += diff * diff;
        }
        const float inv = (float)(1.0 / sqrt(var / (double)dim + (double)eps));
        uint32_t d = 0u;
#if defined(__aarch64__)
        const float32x4_t vmean = vdupq_n_f32(mean);
        const float32x4_t vinv  = vdupq_n_f32(inv);
        for (; d + 4u <= dim; d += 4u) {
            float32x4_t v = vmulq_f32(vsubq_f32(vld1q_f32(xr + d), vmean), vinv);
            v = vfmaq_f32(vld1q_f32(b + d), v, vld1q_f32(g + d));
            vst1q_f32(yr + d, v);
        }
#endif
        for (; d < dim; d++) yr[d] = (xr[d] - mean) * inv * g[d] + b[d];
    }
}

/* Dequantize a single row [row, 0..K-1] into FP32 */
static int vl_dequant_row(uint32_t qtype, const uint8_t *base,
                          uint32_t row, uint32_t rows, uint32_t K,
                          float *out) {
    if (!base || !out || row >= rows || K == 0u) return Q4_VLOCR_ERR_ARG;
    switch (qtype) {
        case Q4_VLOCR_QT_F32:
            memcpy(out, base + (size_t)row * K * 4u, (size_t)K * sizeof(float));
            return Q4_VLOCR_OK;
        case Q4_VLOCR_QT_F16: {
            const uint8_t *rp = base + (size_t)row * K * 2u;
            for (uint32_t k = 0u; k < K; k++) {
                out[k] = vl_fp16_to_f32(vl_rd_u16_le(rp + (size_t)k * 2u));
            }
            return Q4_VLOCR_OK;
        }
        case Q4_VLOCR_QT_Q8_0: {
            const uint32_t nblk = (K + 31u) / 32u;
            const uint8_t *bp = base + (size_t)row * (size_t)nblk * Q4_VLOCR_Q8_0_BLK_BYTES;
            for (uint32_t b = 0u; b < nblk; b++) {
                const float d = vl_fp16_to_f32(vl_rd_u16_le(bp));
                const int8_t *qs = (const int8_t *)(bp + 2u);
                const uint32_t base_k = b * 32u;
                const uint32_t cnt = (K - base_k < 32u) ? (K - base_k) : 32u;
                for (uint32_t i = 0u; i < cnt; i++) out[base_k + i] = d * (float)qs[i];
                bp += Q4_VLOCR_Q8_0_BLK_BYTES;
            }
            return Q4_VLOCR_OK;
        }
        case Q4_VLOCR_QT_Q8_ROW: {
            const int8_t *qr = (const int8_t *)(base + (size_t)row * K);
            const float sc = vl_rd_f32_unaligned(base + (size_t)rows * K + (size_t)row * 4u);
            for (uint32_t k = 0u; k < K; k++) out[k] = (float)qr[k] * sc;
            return Q4_VLOCR_OK;
        }
        case Q4_VLOCR_QT_W4_G64: {
            if ((K & 63u) != 0u) return Q4_VLOCR_ERR_FORMAT;
            const uint32_t ng = K / 64u;
            const uint8_t *bp = base + (size_t)row * (size_t)ng * Q4_VLOCR_W4_G64_BLK_BYTES;
            for (uint32_t g = 0u; g < ng; g++) {
                const float d = vl_fp16_to_f32(vl_rd_u16_le(bp));
                const uint8_t *qs = bp + 2u;
                float *dst = out + (size_t)g * 64u;
                for (uint32_t i = 0u; i < 32u; i++) {
                    dst[i]       = (float)((int32_t)(qs[i] & 0x0Fu) - 8) * d;
                    dst[i + 32u] = (float)((int32_t)(qs[i] >> 4u)   - 8) * d;
                }
                bp += Q4_VLOCR_W4_G64_BLK_BYTES;
            }
            return Q4_VLOCR_OK;
        }
        default:
            return Q4_VLOCR_ERR_UNSUP;
    }
}

/* Base ARMv8.0-A NEON dot helpers (strictly 0 dotprod/i8mm/fp16 instructions!) */
#if defined(__aarch64__)
static inline float vl_dot_f32_neon(const float *a, const float *b, uint32_t K) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k),      vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4u), vld1q_f32(b + k + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; k < K; k++) sum += a[k] * b[k];
    return sum;
}

static inline float vl_dot_q8_f32_neon(const int8_t *q, const float *x, uint32_t K) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t k = 0u;
    for (; k + 8u <= K; k += 8u) {
        int16x8_t q16 = vmovl_s8(vld1_s8(q + k));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16))),  vld1q_f32(x + k));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16))), vld1q_f32(x + k + 4u));
    }
    float sum = vaddvq_f32(vaddq_f32(s0, s1));
    for (; k < K; k++) sum += (float)q[k] * x[k];
    return sum;
}

static inline float vl_dot_w4_blk64_f32_neon(const uint8_t *qs, const float *x) {
    const uint8x16_t mask = vdupq_n_u8(0x0Fu);
    const int8x16_t  bias = vdupq_n_s8(8);
    float32x4_t acc_lo = vdupq_n_f32(0.0f);
    float32x4_t acc_hi = vdupq_n_f32(0.0f);
    for (uint32_t chunk = 0u; chunk < 2u; chunk++) {
        const uint8x16_t b   = vld1q_u8(qs + chunk * 16u);
        const int8x16_t  qlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, mask)), bias);
        const int8x16_t  qhi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), bias);
        const int16x8_t  lo0 = vmovl_s8(vget_low_s8(qlo));
        const int16x8_t  lo1 = vmovl_s8(vget_high_s8(qlo));
        const int16x8_t  hi0 = vmovl_s8(vget_low_s8(qhi));
        const int16x8_t  hi1 = vmovl_s8(vget_high_s8(qhi));
        const float *xlo = x + chunk * 16u;
        const float *xhi = x + 32u + chunk * 16u;
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vld1q_f32(xlo + 0u));
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xlo + 4u));
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vld1q_f32(xlo + 8u));
        acc_lo = vfmaq_f32(acc_lo, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xlo + 12u));
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vld1q_f32(xhi + 0u));
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xhi + 4u));
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vld1q_f32(xhi + 8u));
        acc_hi = vfmaq_f32(acc_hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xhi + 12u));
    }
    return vaddvq_f32(vaddq_f32(acc_lo, acc_hi));
}
#endif

static float vl_dot_row_f32(uint32_t qtype, const uint8_t *w_base,
                            uint32_t row, uint32_t rows, uint32_t K,
                            const float *x) {
    switch (qtype) {
        case Q4_VLOCR_QT_F32: {
            const float *wr = (const float *)(w_base + (size_t)row * K * 4u);
#if defined(__aarch64__)
            return vl_dot_f32_neon(wr, x, K);
#else
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) s += wr[k] * x[k];
            return s;
#endif
        }
        case Q4_VLOCR_QT_F16: {
            const uint8_t *rp = w_base + (size_t)row * K * 2u;
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                s += vl_fp16_to_f32(vl_rd_u16_le(rp + (size_t)k * 2u)) * x[k];
            }
            return s;
        }
        case Q4_VLOCR_QT_Q8_0: {
            const uint32_t nblk = (K + 31u) / 32u;
            const uint32_t nfull = K / 32u;
            const uint32_t tail  = K % 32u;
            const uint8_t *bp = w_base + (size_t)row * (size_t)nblk * Q4_VLOCR_Q8_0_BLK_BYTES;
            float sum = 0.0f;
            for (uint32_t b = 0u; b < nfull; b++) {
                const float d = vl_fp16_to_f32(vl_rd_u16_le(bp));
                const int8_t *qs = (const int8_t *)(bp + 2u);
                const float  *xb = x + (size_t)b * 32u;
#if defined(__aarch64__)
                const float bs = vl_dot_q8_f32_neon(qs, xb, 32u);
#else
                float bs = 0.0f;
                for (uint32_t i = 0u; i < 32u; i++) bs += (float)qs[i] * xb[i];
#endif
                sum += d * bs;
                bp += Q4_VLOCR_Q8_0_BLK_BYTES;
            }
            if (tail > 0u) {
                const float d = vl_fp16_to_f32(vl_rd_u16_le(bp));
                const int8_t *qs = (const int8_t *)(bp + 2u);
                const float  *xb = x + (size_t)nfull * 32u;
                float bs = 0.0f;
                for (uint32_t i = 0u; i < tail; i++) bs += (float)qs[i] * xb[i];
                sum += d * bs;
            }
            return sum;
        }
        case Q4_VLOCR_QT_Q8_ROW: {
            const int8_t *qr = (const int8_t *)(w_base + (size_t)row * K);
            const float sc = vl_rd_f32_unaligned(w_base + (size_t)rows * K + (size_t)row * 4u);
#if defined(__aarch64__)
            return sc * vl_dot_q8_f32_neon(qr, x, K);
#else
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) s += (float)qr[k] * x[k];
            return sc * s;
#endif
        }
        case Q4_VLOCR_QT_W4_G64: {
            const uint32_t ng = K / 64u;
            const uint8_t *bp = w_base + (size_t)row * (size_t)ng * Q4_VLOCR_W4_G64_BLK_BYTES;
            float sum = 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                const float d = vl_fp16_to_f32(vl_rd_u16_le(bp));
                const uint8_t *qs = bp + 2u;
                const float *xg = x + (size_t)g * 64u;
#if defined(__aarch64__)
                const float gs = vl_dot_w4_blk64_f32_neon(qs, xg);
#else
                float gs = 0.0f;
                for (uint32_t i = 0u; i < 32u; i++) {
                    const float w0 = (float)((int32_t)(qs[i] & 0x0Fu) - 8);
                    const float w1 = (float)((int32_t)(qs[i] >> 4u)   - 8);
                    gs += w0 * xg[i] + w1 * xg[i + 32u];
                }
#endif
                sum += d * gs;
                bp += Q4_VLOCR_W4_G64_BLK_BYTES;
            }
            return sum;
        }
        default:
            return 0.0f;
    }
}

enum {
    VL_ACT_NONE      = 0u,
    VL_ACT_GELU_TANH = 1u,
    VL_ACT_GELU_ERF  = 2u
};

typedef struct vl_linear_job {
    const float   *X;       /* [M, K] */
    const uint8_t *W;       /* [N, K] quantized */
    const float   *bias;    /* optional [N] */
    float         *Y;       /* [M, N] */
    uint32_t       qtype;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    bool           accum;
    uint8_t        act_mode;
} vl_linear_job_t;

static void vl_linear_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const vl_linear_job_t *j = (const vl_linear_job_t *)arg;
    const uint32_t n0 = (uint32_t)(((uint64_t)j->N * (uint64_t)tid) / (uint64_t)n_threads);
    const uint32_t n1 = (uint32_t)(((uint64_t)j->N * (uint64_t)(tid + 1u)) / (uint64_t)n_threads);
    if (n0 >= n1) return;

    for (uint32_t n = n0; n < n1; n++) {
        const float b = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < j->M; m++) {
            float v = vl_dot_row_f32(j->qtype, j->W, n, j->N, j->K, j->X + (size_t)m * j->K) + b;
            if (j->act_mode == VL_ACT_GELU_TANH) v = vl_gelu_tanh(v);
            else if (j->act_mode == VL_ACT_GELU_ERF) v = vl_gelu_erf(v);
            float *dst = j->Y + (size_t)m * j->N + n;
            *dst = j->accum ? (*dst + v) : v;
        }
    }
}

static void vl_linear_mt(q4_ocr_tpool_t *pool,
                         const float *X,
                         uint32_t qtype, const uint8_t *W,
                         const float *bias_opt,
                         float *Y,
                         uint32_t M, uint32_t N, uint32_t K,
                         bool accum, uint8_t act_mode) {
    vl_linear_job_t job;
    job.X        = X;
    job.W        = W;
    job.bias     = bias_opt;
    job.Y        = Y;
    job.qtype    = qtype;
    job.M        = M;
    job.N        = N;
    job.K        = K;
    job.accum    = accum;
    job.act_mode = act_mode;

    if (pool && N >= 16u && (uint64_t)M * (uint64_t)N * (uint64_t)K >= 32768ULL) {
        q4_ocr_tpool_run(pool, N, vl_linear_worker, &job);
    } else {
        vl_linear_worker(&job, 0u, 1u);
    }
}

/* =========================================================================
 * 4. Engine Internal Data Structures
 * ========================================================================= */

typedef struct vl_weight_view {
    const uint8_t *data;
    uint32_t       qtype;
    uint32_t       rows;
    uint32_t       cols;
} vl_weight_view_t;

typedef struct vl_llm_layer_w {
    bool             is_gqa;
    float           *attn_norm;   /* [H] */
    float           *ffn_norm;    /* [H] */
    vl_weight_view_t ffn_gate;    /* [I, H] */
    vl_weight_view_t ffn_up;      /* [I, H] */
    vl_weight_view_t ffn_down;    /* [H, I] */

    /* GDN */
    vl_weight_view_t gdn_qkv;
    vl_weight_view_t gdn_gate;
    vl_weight_view_t gdn_beta;
    vl_weight_view_t gdn_alpha;
    float           *gdn_conv1d;  /* [C_ssm * CK] */
    float           *gdn_ssm_a;   /* [HV] */
    float           *gdn_dt_bias; /* [HV] */
    float           *gdn_norm;    /* [DV] */
    vl_weight_view_t gdn_out;

    /* GQA */
    vl_weight_view_t gqa_q;
    vl_weight_view_t gqa_k;
    vl_weight_view_t gqa_v;
    vl_weight_view_t gqa_o;
    float           *gqa_q_norm;  /* optional [HD] */
    float           *gqa_k_norm;  /* optional [HD] */
} vl_llm_layer_w_t;

typedef struct vl_llm_layer_state {
    /* Strictly FP32 GDN recurrent state */
    float    *s_mat;       /* [HV * DK * DV] */
    float    *conv_hist;   /* [C_ssm * (CK - 1)] */
    /* GQA KV cache */
    uint16_t *k_cache_f16; /* [max_ctx * NKV * HD] */
    uint16_t *v_cache_f16;
    float    *k_cache_f32;
    float    *v_cache_f32;
} vl_llm_layer_state_t;

struct q4_vlocr_engine {
    q4_vlocr_header_t      hdr;
    q4_vlocr_opts_t        opts;
    q4_ocr_tpool_t        *pool;

    int                    fd;
    uint8_t               *meta_buf;        /* [vit_dir_off .. vit_data_off) */
    size_t                 meta_len;
    const q4_vlocr_tensor_desc_t *vit_dir;  /* points into meta_buf */
    const q4_vlocr_tensor_desc_t *llm_dir;  /* points into meta_buf */
    vl_mmap_region_t       llm_map;         /* ONLY LLM section stays mmapped! */

    /* Optional pruned vocab map & compact UTF-8 decode table */
    uint32_t              *pruned_to_canon;
    int32_t               *canon_to_pruned;
    uint32_t               tok_count;
    uint32_t              *tok_offsets;     /* [tok_count + 1] */
    const uint8_t         *tok_blob;        /* points into meta_buf */
    size_t                 tok_blob_len;

    /* LLM weights */
    vl_weight_view_t       token_embd;
    float                 *output_norm;
    vl_weight_view_t       lm_head;
    vl_llm_layer_w_t      *layers;
    vl_llm_layer_state_t  *states;

    /* Reusable single-token LLM decode scratch (0 malloc during decode!) */
    uint32_t               max_ctx;
    uint32_t               pos;
    int32_t                mrope_delta;
    float                 *s_x;
    float                 *s_xnorm;
    float                 *s_qkv;
    float                 *s_z;
    float                 *s_beta;
    float                 *s_alpha;
    float                 *s_gdn_h;
    float                 *s_gdn_y;
    float                 *s_gqa_q;
    float                 *s_gqa_k;
    float                 *s_gqa_v;
    float                 *s_gqa_o;
    float                 *s_mlp_g;
    float                 *s_mlp_u;
    float                 *s_attn_scores;
    float                 *s_logits;

    /* Telemetry */
    q4_vlocr_stats_t       stats;
};

static const q4_vlocr_tensor_desc_t *vl_find_desc(const q4_vlocr_tensor_desc_t *dir,
                                                  uint32_t count,
                                                  uint32_t role_id,
                                                  int32_t layer_id) {
    for (uint32_t i = 0u; i < count; i++) {
        if (dir[i].role_id == role_id && dir[i].layer_id == layer_id) return &dir[i];
    }
    return NULL;
}

static int vl_bind_llm_mat(const q4_vlocr_engine_t *eng,
                           uint32_t role_id, int32_t layer_id,
                           uint32_t exp_rows, uint32_t exp_cols,
                           vl_weight_view_t *out) {
    const q4_vlocr_tensor_desc_t *td = vl_find_desc(eng->llm_dir, eng->hdr.llm_tensor_count,
                                                    role_id, layer_id);
    if (!td || td->rows != exp_rows || td->cols != exp_cols) return Q4_VLOCR_ERR_FORMAT;
    const uint64_t rel = td->file_offset - eng->hdr.llm_data_off;
    out->data  = eng->llm_map.data + (size_t)rel;
    out->qtype = td->qtype;
    out->rows  = td->rows;
    out->cols  = td->cols;
    return Q4_VLOCR_OK;
}

static int vl_bind_llm_vec(const q4_vlocr_engine_t *eng,
                           uint32_t role_id, int32_t layer_id,
                           uint32_t exp_rows, uint32_t exp_cols,
                           float **out_vec) {
    const q4_vlocr_tensor_desc_t *td = vl_find_desc(eng->llm_dir, eng->hdr.llm_tensor_count,
                                                    role_id, layer_id);
    if (!td || td->rows != exp_rows || td->cols != exp_cols) return Q4_VLOCR_ERR_FORMAT;
    if (td->qtype != Q4_VLOCR_QT_F32 && td->qtype != Q4_VLOCR_QT_F16) return Q4_VLOCR_ERR_FORMAT;
    const size_t n = (size_t)exp_rows * (size_t)exp_cols;
    float *v = (float *)malloc(n * sizeof(float));
    if (!v) return Q4_VLOCR_ERR_OOM;
    const uint8_t *src = eng->llm_map.data + (size_t)(td->file_offset - eng->hdr.llm_data_off);
    if (td->qtype == Q4_VLOCR_QT_F32) {
        memcpy(v, src, n * sizeof(float));
    } else {
        for (size_t i = 0u; i < n; i++) v[i] = vl_fp16_to_f32(vl_rd_u16_le(src + i * 2u));
    }
    *out_vec = v;
    return Q4_VLOCR_OK;
}

static int vl_validate_dir_no_overlap(const q4_vlocr_tensor_desc_t *dir,
                                      uint32_t count,
                                      uint64_t sec_lo,
                                      uint64_t sec_hi,
                                      uint32_t align) {
    typedef struct { uint64_t s, e; } span_t;
    span_t *sp = (span_t *)malloc((size_t)count * sizeof(span_t));
    if (!sp) return Q4_VLOCR_ERR_OOM;
    for (uint32_t i = 0u; i < count; i++) {
        int rc = q4_vlocr_validate_tensor_desc(&dir[i], sec_lo, sec_hi, align);
        if (rc != Q4_VLOCR_OK) { free(sp); return rc; }
        /* Reject duplicate (role_id, layer_id) */
        for (uint32_t j = 0u; j < i; j++) {
            if (dir[j].role_id == dir[i].role_id && dir[j].layer_id == dir[i].layer_id) {
                free(sp);
                return Q4_VLOCR_ERR_FORMAT;
            }
        }
        sp[i].s = dir[i].file_offset;
        sp[i].e = dir[i].file_offset + dir[i].byte_size;
    }
    /* Insertion sort (count <= 4096) & check strictly non-overlapping */
    for (uint32_t i = 1u; i < count; i++) {
        span_t key = sp[i];
        uint32_t j = i;
        while (j > 0u && sp[j - 1u].s > key.s) {
            sp[j] = sp[j - 1u];
            j--;
        }
        sp[j] = key;
    }
    for (uint32_t i = 1u; i < count; i++) {
        if (sp[i].s < sp[i - 1u].e) {
            free(sp);
            return Q4_VLOCR_ERR_FORMAT;
        }
    }
    free(sp);
    return Q4_VLOCR_OK;
}

static int vl_validate_vit_schema(const q4_vlocr_header_t *h,
                                  const q4_vlocr_tensor_desc_t *dir) {
    const uint32_t D    = h->vit_hidden_size;
    const uint32_t FFN  = h->vit_intermediate_size;
    const uint32_t P    = h->vit_patch_size;
    const uint32_t Pt   = ((h->flags & Q4_VLOCR_FLAG_VIT_PATCH_SUMMED) != 0u) ? 1u : h->vit_temporal_patch;
    const uint32_t PK   = 3u * Pt * P * P;
    const uint32_t MI   = D * 4u;
    const uint32_t MH   = h->vit_merger_hidden_size;
    const uint32_t DO   = h->vit_out_hidden_size;
    const uint32_t MN   = ((h->flags & Q4_VLOCR_FLAG_VIT_POST_NORM) != 0u) ? MI : D;
    const uint32_t cnt  = h->vit_tensor_count;

#define VL_REQ_V(role, lid, r, c) do { \
    const q4_vlocr_tensor_desc_t *_td = vl_find_desc(dir, cnt, (role), (lid)); \
    if (!_td || _td->rows != (r) || _td->cols != (c)) return Q4_VLOCR_ERR_FORMAT; \
} while (0)
#define VL_REQ_V1D(role, lid, r) do { \
    const q4_vlocr_tensor_desc_t *_td = vl_find_desc(dir, cnt, (role), (lid)); \
    if (!_td || _td->rows != (r) || _td->cols != 1u || \
        (_td->qtype != Q4_VLOCR_QT_F32 && _td->qtype != Q4_VLOCR_QT_F16)) \
        return Q4_VLOCR_ERR_FORMAT; \
} while (0)

    VL_REQ_V(Q4_VLOCR_ROLE_VIT_PATCH_W, -1, D, PK);
    VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_PATCH_B, -1, D);
    VL_REQ_V(Q4_VLOCR_ROLE_VIT_POS_W,   -1, h->vit_num_pos_embed, D);
    for (uint32_t l = 0u; l < h->vit_depth; l++) {
        const int32_t lid = (int32_t)l;
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_NORM1_W, lid, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_NORM1_B, lid, D);
        VL_REQ_V(Q4_VLOCR_ROLE_VIT_QKV_W,     lid, 3u * D, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_QKV_B,   lid, 3u * D);
        VL_REQ_V(Q4_VLOCR_ROLE_VIT_PROJ_W,    lid, D, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_PROJ_B,  lid, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_NORM2_W, lid, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_NORM2_B, lid, D);
        VL_REQ_V(Q4_VLOCR_ROLE_VIT_FC1_W,     lid, FFN, D);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_FC1_B,   lid, FFN);
        VL_REQ_V(Q4_VLOCR_ROLE_VIT_FC2_W,     lid, D, FFN);
        VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_FC2_B,   lid, D);
    }
    VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_M_NORM_W, -1, MN);
    VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_M_NORM_B, -1, MN);
    VL_REQ_V(Q4_VLOCR_ROLE_VIT_M_FC1_W,    -1, MH, MI);
    VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_M_FC1_B,  -1, MH);
    VL_REQ_V(Q4_VLOCR_ROLE_VIT_M_FC2_W,    -1, DO, MH);
    VL_REQ_V1D(Q4_VLOCR_ROLE_VIT_M_FC2_B,  -1, DO);
#undef VL_REQ_V1D
#undef VL_REQ_V
    return Q4_VLOCR_OK;
}

static uint32_t vl_crc32_update(uint32_t crc_state, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = crc_state;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1u) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return c;
}

static int vl_verify_dir_crc32_mapped(const q4_vlocr_tensor_desc_t *dir,
                                      uint32_t count,
                                      const uint8_t *sec_base,
                                      uint64_t sec_off) {
    for (uint32_t i = 0u; i < count; i++) {
        const q4_vlocr_tensor_desc_t *td = &dir[i];
        const uint8_t *ptr = sec_base + (size_t)(td->file_offset - sec_off);
        const uint32_t calc = q4_vlocr_crc32(ptr, (size_t)td->byte_size);
        if (calc != td->crc32) return Q4_VLOCR_ERR_INTEGRITY;
    }
    return Q4_VLOCR_OK;
}

static int vl_verify_dir_crc32_streaming(int fd,
                                         const q4_vlocr_tensor_desc_t *dir,
                                         uint32_t count) {
    const size_t chunk_sz = 256u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk_sz);
    if (!buf) return Q4_VLOCR_ERR_OOM;
    for (uint32_t i = 0u; i < count; i++) {
        const q4_vlocr_tensor_desc_t *td = &dir[i];
        uint32_t st = 0xFFFFFFFFu;
        uint64_t done = 0ULL;
        while (done < td->byte_size) {
            const uint64_t rem = td->byte_size - done;
            const size_t take = (rem < (uint64_t)chunk_sz) ? (size_t)rem : chunk_sz;
            int rc = vl_pread_exact(fd, buf, take, td->file_offset + done);
            if (rc != Q4_VLOCR_OK) { free(buf); return rc; }
            st = vl_crc32_update(st, buf, take);
            done += (uint64_t)take;
        }
        if ((st ^ 0xFFFFFFFFu) != td->crc32) {
            free(buf);
            return Q4_VLOCR_ERR_INTEGRITY;
        }
    }
    free(buf);
    return Q4_VLOCR_OK;
}

/* =========================================================================
 * 5. Engine Lifecycle: Fail-Closed Open / Reset / Close
 * ========================================================================= */

void q4_vlocr_opts_default(q4_vlocr_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->num_threads         = 0u;
    opts->max_context_len     = Q4_VLOCR_DEFAULT_MAX_CTX;
    opts->img_min_pixels      = 0u;
    opts->img_max_pixels      = 0u;
    opts->override_min_pixels = false;
    opts->verify_sha256       = true;
    opts->verify_tensor_crc32 = false;
    opts->kv_fp16             = true;
}

void q4_vlocr_gen_opts_default(q4_vlocr_gen_opts_t *gopts) {
    if (!gopts) return;
    memset(gopts, 0, sizeof(*gopts));
    gopts->max_new_tokens        = 1024u;
    gopts->rep_guard_max_period  = 32u;
    gopts->rep_guard_min_repeats = 4u;
    gopts->stop_on_eos           = true;
    gopts->stop_on_im_end        = true;
    gopts->n_stop_tokens         = 0u;
}

int q4_vlocr_open(const char *q4vo_path,
                  const q4_vlocr_opts_t *opts_opt,
                  q4_vlocr_engine_t **out_eng) {
    if (out_eng) *out_eng = NULL;
    if (!q4vo_path || !q4vo_path[0] || !out_eng) return Q4_VLOCR_ERR_ARG;

    const uint64_t t0 = q4_ocr_now_ns();
    q4_vlocr_engine_t *eng = (q4_vlocr_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) return Q4_VLOCR_ERR_OOM;
    eng->fd = -1;
    if (opts_opt) {
        eng->opts = *opts_opt;
    } else {
        q4_vlocr_opts_default(&eng->opts);
    }

    /* 1. Fail-closed open (rejects symlinks & non-regular files; O_NONBLOCK prevents FIFO hang!) */
    int fd = open(q4vo_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        q4_vlocr_close(eng);
        return Q4_VLOCR_ERR_IO;
    }
    eng->fd = fd;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)Q4_VLOCR_HEADER_BYTES) {
        q4_vlocr_close(eng);
        return Q4_VLOCR_ERR_FORMAT;
    }
    const uint64_t file_size = (uint64_t)st.st_size;

    /* 2. Read & validate 4096-byte header */
    int rc = vl_pread_exact(fd, &eng->hdr, sizeof(eng->hdr), 0ULL);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    rc = q4_vlocr_validate_header(&eng->hdr, file_size);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

    /* 3. Read metadata region [vit_dir_off .. vit_data_off) into heap */
    const uint64_t meta_sz = eng->hdr.vit_data_off - eng->hdr.vit_dir_off;
    if (meta_sz == 0ULL || meta_sz > (256ULL * 1024ULL * 1024ULL)) {
        q4_vlocr_close(eng);
        return Q4_VLOCR_ERR_FORMAT;
    }
    eng->meta_buf = (uint8_t *)malloc((size_t)meta_sz);
    if (!eng->meta_buf) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
    eng->meta_len = (size_t)meta_sz;
    rc = vl_pread_exact(fd, eng->meta_buf, eng->meta_len, eng->hdr.vit_dir_off);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

    if ((eng->hdr.flags & Q4_VLOCR_FLAG_HAS_DIR_CRC32) != 0u) {
        if (q4_vlocr_crc32(eng->meta_buf, eng->meta_len) != eng->hdr.dir_crc32) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_INTEGRITY;
        }
    }

    eng->vit_dir = (const q4_vlocr_tensor_desc_t *)(eng->meta_buf);
    eng->llm_dir = (const q4_vlocr_tensor_desc_t *)(eng->meta_buf +
                   (size_t)(eng->hdr.llm_dir_off - eng->hdr.vit_dir_off));

    /* 4. Validate both ViT and LLM tensor directories (bounds, align, non-overlap, schema) */
    rc = vl_validate_dir_no_overlap(eng->vit_dir, eng->hdr.vit_tensor_count,
                                    eng->hdr.vit_data_off,
                                    eng->hdr.vit_data_off + eng->hdr.vit_data_bytes,
                                    eng->hdr.tensor_align);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    rc = vl_validate_dir_no_overlap(eng->llm_dir, eng->hdr.llm_tensor_count,
                                    eng->hdr.llm_data_off,
                                    eng->hdr.llm_data_off + eng->hdr.llm_data_bytes,
                                    eng->hdr.tensor_align);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    rc = vl_validate_vit_schema(&eng->hdr, eng->vit_dir);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

    /* 5. Optional pruned vocab map & compact UTF-8 decode table ("Q4VT") */
    if ((eng->hdr.flags & Q4_VLOCR_FLAG_PRUNED_VOCAB_MAP) != 0u) {
        const uint32_t PV = eng->hdr.pruned_vocab_size;
        const uint32_t V  = eng->hdr.vocab_size;
        eng->pruned_to_canon = (uint32_t *)malloc((size_t)PV * sizeof(uint32_t));
        eng->canon_to_pruned = (int32_t *)malloc((size_t)V * sizeof(int32_t));
        if (!eng->pruned_to_canon || !eng->canon_to_pruned) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_OOM;
        }
        for (uint32_t i = 0u; i < V; i++) eng->canon_to_pruned[i] = -1;
        const uint8_t *vm = eng->meta_buf + (size_t)(eng->hdr.vocab_map_off - eng->hdr.vit_dir_off);
        for (uint32_t i = 0u; i < PV; i++) {
            const uint32_t cid = vl_rd_u32_le(vm + (size_t)i * 4u);
            if (cid >= V || eng->canon_to_pruned[cid] >= 0) {
                q4_vlocr_close(eng);
                return Q4_VLOCR_ERR_FORMAT;
            }
            eng->pruned_to_canon[i]   = cid;
            eng->canon_to_pruned[cid] = (int32_t)i;
        }
    }

    if ((eng->hdr.flags & Q4_VLOCR_FLAG_HAS_TOK_TABLE) != 0u) {
        const uint8_t *tt = eng->meta_buf + (size_t)(eng->hdr.tok_table_off - eng->hdr.vit_dir_off);
        const size_t tlen = (size_t)eng->hdr.tok_table_bytes;
        if (tlen < 12u || vl_rd_u32_le(tt) != Q4_VLOCR_TOK_MAGIC) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_FORMAT;
        }
        const uint32_t tcnt = vl_rd_u32_le(tt + 4u);
        if (tcnt == 0u || tcnt > 1048576u) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_FORMAT; }
        const size_t off_bytes = ((size_t)tcnt + 1u) * 4u;
        if (8u + off_bytes > tlen) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_FORMAT; }
        const size_t blob_len = tlen - (8u + off_bytes);
        eng->tok_offsets = (uint32_t *)malloc(((size_t)tcnt + 1u) * sizeof(uint32_t));
        if (!eng->tok_offsets) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
        for (uint32_t i = 0u; i <= tcnt; i++) {
            eng->tok_offsets[i] = vl_rd_u32_le(tt + 8u + (size_t)i * 4u);
            if (i == 0u && eng->tok_offsets[i] != 0u) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_FORMAT; }
            if (i > 0u && eng->tok_offsets[i] < eng->tok_offsets[i - 1u]) {
                q4_vlocr_close(eng);
                return Q4_VLOCR_ERR_FORMAT;
            }
            if ((size_t)eng->tok_offsets[i] > blob_len) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_FORMAT; }
        }
        eng->tok_count    = tcnt;
        eng->tok_blob     = tt + 8u + off_bytes;
        eng->tok_blob_len = blob_len;
    }

    /* 6. Streaming FIPS 180-4 SHA-256 verification (fail-closed; 0 B ViT mmap retained!) */
    if (eng->opts.verify_sha256) {
        if ((eng->hdr.flags & Q4_VLOCR_FLAG_HAS_PAYLOAD_SHA256) == 0u) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_INTEGRITY;
        }
        const size_t chunk_sz = 256u * 1024u;
        uint8_t *io_buf = (uint8_t *)malloc(chunk_sz);
        if (!io_buf) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
        vl_sha256_ctx_t sctx;
        vl_sha256_init(&sctx);
        uint64_t off = eng->hdr.vit_data_off;
        while (off < file_size) {
            const uint64_t rem = file_size - off;
            const size_t take = (rem < (uint64_t)chunk_sz) ? (size_t)rem : chunk_sz;
            rc = vl_pread_exact(fd, io_buf, take, off);
            if (rc != Q4_VLOCR_OK) { free(io_buf); q4_vlocr_close(eng); return rc; }
            vl_sha256_update(&sctx, io_buf, take);
            off += (uint64_t)take;
        }
        free(io_buf);
        uint8_t digest[32];
        vl_sha256_final(&sctx, digest);
        if (!vl_ct_memeq(digest, eng->hdr.payload_sha256, 32u)) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_INTEGRITY;
        }
        eng->stats.sha256_verified = true;
    }

    /* 7. Map ONLY LLM section (ViT remains unmapped -> 0 B ViT RAM at rest!) */
    if (eng->hdr.llm_data_bytes > (uint64_t)SIZE_MAX) {
        q4_vlocr_close(eng);
        return Q4_VLOCR_ERR_OOM;
    }
    rc = vl_mmap_section(fd, eng->hdr.llm_data_off, (size_t)eng->hdr.llm_data_bytes, &eng->llm_map);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    eng->stats.llm_mapped_bytes = eng->hdr.llm_data_bytes;
    eng->stats.vit_mapped_bytes = 0ULL;

    /* 7b. Optional per-tensor IEEE CRC32 check (fail-closed if requested) */
    if (eng->opts.verify_tensor_crc32) {
        if ((eng->hdr.flags & Q4_VLOCR_FLAG_HAS_TENSOR_CRC32) == 0u) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_INTEGRITY;
        }
        rc = vl_verify_dir_crc32_mapped(eng->llm_dir, eng->hdr.llm_tensor_count,
                                        eng->llm_map.data, eng->hdr.llm_data_off);
        if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
        rc = vl_verify_dir_crc32_streaming(fd, eng->vit_dir, eng->hdr.vit_tensor_count);
        if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    }

    /* 8. Bind LLM global & per-layer weights driven strictly by gqa_layer_mask */
    const q4_vlocr_header_t *h = &eng->hdr;
    const uint32_t H     = h->llm_hidden_size;
    const uint32_t I     = h->llm_intermediate_size;
    const uint32_t PV    = h->pruned_vocab_size;
    const uint32_t HK    = h->gdn_k_heads;
    const uint32_t HV    = h->gdn_v_heads;
    const uint32_t DK    = h->gdn_k_dim;
    const uint32_t DV    = h->gdn_v_dim;
    const uint32_t CK    = h->gdn_conv_kernel;
    const uint32_t C_ssm = 2u * HK * DK + HV * DV;
    const uint32_t V_dim = HV * DV;
    const uint32_t NQ    = h->gqa_q_heads;
    const uint32_t NKV   = h->gqa_kv_heads;
    const uint32_t HD    = h->gqa_head_dim;
    const bool gqa_gated = ((h->flags & Q4_VLOCR_FLAG_GQA_GATED) != 0u);
    const bool gqa_qkn   = ((h->flags & Q4_VLOCR_FLAG_GQA_QK_NORM) != 0u);
    const uint32_t q_rows = NQ * HD * (gqa_gated ? 2u : 1u);

    rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_TOKEN_EMBD, -1, PV, H, &eng->token_embd);
    if (rc == Q4_VLOCR_OK)
        rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_OUTPUT_NORM, -1, H, 1u, &eng->output_norm);
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

    if (vl_find_desc(eng->llm_dir, h->llm_tensor_count, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1) != NULL) {
        rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_LM_HEAD, -1, PV, H, &eng->lm_head);
    } else if ((h->flags & Q4_VLOCR_FLAG_TIED_EMBED) != 0u) {
        eng->lm_head = eng->token_embd;
    } else {
        rc = Q4_VLOCR_ERR_FORMAT;
    }
    if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

    eng->layers = (vl_llm_layer_w_t *)calloc(h->llm_num_layers, sizeof(vl_llm_layer_w_t));
    if (!eng->layers) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }

    uint32_t n_gdn = 0u, n_gqa = 0u;
    for (uint32_t l = 0u; l < h->llm_num_layers; l++) {
        vl_llm_layer_w_t *lw = &eng->layers[l];
        const int32_t lid = (int32_t)l;
        lw->is_gqa = q4_vlocr_layer_is_gqa(h, l);

        rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_ATTN_NORM, lid, H, 1u, &lw->attn_norm);
        if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_FFN_NORM, lid, H, 1u, &lw->ffn_norm);
        if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_FFN_GATE, lid, I, H, &lw->ffn_gate);
        if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_FFN_UP,   lid, I, H, &lw->ffn_up);
        if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_FFN_DOWN, lid, H, I, &lw->ffn_down);
        if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }

        if (!lw->is_gqa) {
            n_gdn++;
            rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GDN_QKV,   lid, C_ssm, H, &lw->gdn_qkv);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GDN_GATE,  lid, V_dim, H, &lw->gdn_gate);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GDN_BETA,  lid, HV, H, &lw->gdn_beta);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GDN_ALPHA, lid, HV, H, &lw->gdn_alpha);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GDN_CONV1D, lid, C_ssm, CK, &lw->gdn_conv1d);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GDN_SSM_A,  lid, HV, 1u, &lw->gdn_ssm_a);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GDN_DT_BIAS, lid, HV, 1u, &lw->gdn_dt_bias);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GDN_NORM,   lid, DV, 1u, &lw->gdn_norm);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GDN_OUT,    lid, H, V_dim, &lw->gdn_out);
        } else {
            n_gqa++;
            rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GQA_Q, lid, q_rows, H, &lw->gqa_q);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GQA_K, lid, NKV * HD, H, &lw->gqa_k);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GQA_V, lid, NKV * HD, H, &lw->gqa_v);
            if (rc == Q4_VLOCR_OK) rc = vl_bind_llm_mat(eng, Q4_VLOCR_ROLE_LLM_GQA_O, lid, H, NQ * HD, &lw->gqa_o);
            if (rc == Q4_VLOCR_OK && gqa_qkn) {
                rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GQA_Q_NORM, lid, HD, 1u, &lw->gqa_q_norm);
                if (rc == Q4_VLOCR_OK)
                    rc = vl_bind_llm_vec(eng, Q4_VLOCR_ROLE_LLM_GQA_K_NORM, lid, HD, 1u, &lw->gqa_k_norm);
            }
        }
        if (rc != Q4_VLOCR_OK) { q4_vlocr_close(eng); return rc; }
    }
    eng->stats.gdn_layers = n_gdn;
    eng->stats.gqa_layers = n_gqa;

    /* 9. Pre-allocate reusable LLM recurrent GDN state + GQA KV cache + scratch
     *    Enforce aggregate <= 2 GiB state ceiling + SIZE_MAX check (ILP32-safe!) */
    uint32_t mctx = eng->opts.max_context_len ? eng->opts.max_context_len : Q4_VLOCR_DEFAULT_MAX_CTX;
    if (h->max_context_len > 0u && mctx > h->max_context_len) mctx = h->max_context_len;
    if (mctx > Q4_VLOCR_MAX_CTX_CAP) mctx = Q4_VLOCR_MAX_CTX_CAP;
    if (mctx < 16u) mctx = 16u;
    eng->max_ctx = mctx;

    {
        const uint64_t sz_max    = (uint64_t)SIZE_MAX;
        const uint64_t gdn_sb64  = (uint64_t)HV * (uint64_t)DK * (uint64_t)DV * (uint64_t)sizeof(float);
        const uint64_t gdn_hb64  = (CK > 1u)
                                 ? ((uint64_t)C_ssm * (uint64_t)(CK - 1u) * (uint64_t)sizeof(float))
                                 : (uint64_t)sizeof(float);
        const uint64_t gqa_kve64 = (uint64_t)mctx * (uint64_t)NKV * (uint64_t)HD;
        const uint64_t kv_esz    = eng->opts.kv_fp16 ? (uint64_t)sizeof(uint16_t) : (uint64_t)sizeof(float);
        const uint64_t gqa_one64 = (gqa_kve64 <= UINT64_MAX / kv_esz) ? (gqa_kve64 * kv_esz) : UINT64_MAX;
        uint64_t plan_bytes = (uint64_t)h->llm_num_layers * (uint64_t)sizeof(vl_llm_layer_state_t);

        for (uint32_t l = 0u; l < h->llm_num_layers; l++) {
            uint64_t layer_b = 0ULL;
            if (!eng->layers[l].is_gqa) {
                if (gdn_sb64 > sz_max || gdn_hb64 > sz_max || gdn_sb64 > UINT64_MAX - gdn_hb64) {
                    q4_vlocr_close(eng);
                    return Q4_VLOCR_ERR_OOM;
                }
                layer_b = gdn_sb64 + gdn_hb64;
            } else {
                if (gqa_one64 > sz_max || gqa_one64 > UINT64_MAX / 2ULL) {
                    q4_vlocr_close(eng);
                    return Q4_VLOCR_ERR_OOM;
                }
                layer_b = gqa_one64 * 2ULL;
            }
            if (layer_b > Q4_VLOCR_MAX_LLM_STATE_BYTES ||
                plan_bytes > Q4_VLOCR_MAX_LLM_STATE_BYTES - layer_b) {
                q4_vlocr_close(eng);
                return Q4_VLOCR_ERR_OOM;
            }
            plan_bytes += layer_b;
        }

        const uint64_t max_f32 = sz_max / (uint64_t)sizeof(float);
        if ((uint64_t)H > max_f32 || (uint64_t)C_ssm > max_f32 || (uint64_t)V_dim > max_f32 ||
            (uint64_t)q_rows > max_f32 || (uint64_t)NKV * (uint64_t)HD > max_f32 ||
            (uint64_t)NQ * (uint64_t)HD > max_f32 || (uint64_t)I > max_f32 ||
            (uint64_t)mctx > max_f32 || (uint64_t)PV > max_f32) {
            q4_vlocr_close(eng);
            return Q4_VLOCR_ERR_OOM;
        }
    }

    eng->states = (vl_llm_layer_state_t *)calloc(h->llm_num_layers, sizeof(vl_llm_layer_state_t));
    if (!eng->states) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }

    uint64_t state_bytes = (uint64_t)h->llm_num_layers * sizeof(vl_llm_layer_state_t);
    for (uint32_t l = 0u; l < h->llm_num_layers; l++) {
        vl_llm_layer_state_t *ls = &eng->states[l];
        if (!eng->layers[l].is_gqa) {
            const size_t sb = (size_t)HV * (size_t)DK * (size_t)DV * sizeof(float);
            const size_t hb = (CK > 1u) ? ((size_t)C_ssm * (size_t)(CK - 1u) * sizeof(float)) : sizeof(float);
            ls->s_mat     = (float *)calloc(1u, sb);
            ls->conv_hist = (float *)calloc(1u, hb);
            if (!ls->s_mat || !ls->conv_hist) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
            state_bytes += (uint64_t)(sb + hb);
        } else {
            const size_t kve = (size_t)mctx * (size_t)NKV * (size_t)HD;
            if (eng->opts.kv_fp16) {
                ls->k_cache_f16 = (uint16_t *)calloc(kve, sizeof(uint16_t));
                ls->v_cache_f16 = (uint16_t *)calloc(kve, sizeof(uint16_t));
                if (!ls->k_cache_f16 || !ls->v_cache_f16) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
                state_bytes += (uint64_t)(2u * kve * sizeof(uint16_t));
            } else {
                ls->k_cache_f32 = (float *)calloc(kve, sizeof(float));
                ls->v_cache_f32 = (float *)calloc(kve, sizeof(float));
                if (!ls->k_cache_f32 || !ls->v_cache_f32) { q4_vlocr_close(eng); return Q4_VLOCR_ERR_OOM; }
                state_bytes += (uint64_t)(2u * kve * sizeof(float));
            }
        }
    }
    eng->stats.state_alloc_bytes = state_bytes;

    eng->s_x           = (float *)calloc(H, sizeof(float));
    eng->s_xnorm       = (float *)calloc(H, sizeof(float));
    eng->s_qkv         = (float *)calloc(C_ssm, sizeof(float));
    eng->s_z           = (float *)calloc(V_dim, sizeof(float));
    eng->s_beta        = (float *)calloc(HV, sizeof(float));
    eng->s_alpha       = (float *)calloc(HV, sizeof(float));
    eng->s_gdn_h       = (float *)calloc(C_ssm, sizeof(float));
    eng->s_gdn_y       = (float *)calloc(V_dim, sizeof(float));
    eng->s_gqa_q       = (float *)calloc(q_rows, sizeof(float));
    eng->s_gqa_k       = (float *)calloc((size_t)NKV * HD, sizeof(float));
    eng->s_gqa_v       = (float *)calloc((size_t)NKV * HD, sizeof(float));
    eng->s_gqa_o       = (float *)calloc((size_t)NQ * HD, sizeof(float));
    eng->s_mlp_g       = (float *)calloc(I, sizeof(float));
    eng->s_mlp_u       = (float *)calloc(I, sizeof(float));
    eng->s_attn_scores = (float *)calloc(mctx, sizeof(float));
    eng->s_logits      = (float *)calloc(PV, sizeof(float));
    if (!eng->s_x || !eng->s_xnorm || !eng->s_qkv || !eng->s_z || !eng->s_beta ||
        !eng->s_alpha || !eng->s_gdn_h || !eng->s_gdn_y || !eng->s_gqa_q ||
        !eng->s_gqa_k || !eng->s_gqa_v || !eng->s_gqa_o || !eng->s_mlp_g ||
        !eng->s_mlp_u || !eng->s_attn_scores || !eng->s_logits) {
        q4_vlocr_close(eng);
        return Q4_VLOCR_ERR_OOM;
    }

    uint32_t nt = eng->opts.num_threads;
    if (nt == 0u) {
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        nt = (nc > 6) ? 6u : ((nc > 0) ? (uint32_t)nc : 1u);
    }
    eng->pool = q4_ocr_tpool_create(nt);
    eng->stats.load_ms = (double)(q4_ocr_now_ns() - t0) * 1e-6;

    *out_eng = eng;
    return Q4_VLOCR_OK;
}

void q4_vlocr_reset(q4_vlocr_engine_t *eng) {
    if (!eng || !eng->states) return;
    const q4_vlocr_header_t *h = &eng->hdr;
    const uint32_t C_ssm = 2u * h->gdn_k_heads * h->gdn_k_dim + h->gdn_v_heads * h->gdn_v_dim;
    const size_t sb = (size_t)h->gdn_v_heads * h->gdn_k_dim * h->gdn_v_dim * sizeof(float);
    const size_t hb = (h->gdn_conv_kernel > 1u)
                    ? ((size_t)C_ssm * (size_t)(h->gdn_conv_kernel - 1u) * sizeof(float))
                    : sizeof(float);
    const uint32_t kv_rows = (eng->pos < eng->max_ctx) ? eng->pos : eng->max_ctx;
    const size_t kve = (size_t)kv_rows * h->gqa_kv_heads * h->gqa_head_dim;

    for (uint32_t l = 0u; l < h->llm_num_layers; l++) {
        vl_llm_layer_state_t *ls = &eng->states[l];
        if (ls->s_mat)     memset(ls->s_mat, 0, sb);
        if (ls->conv_hist) memset(ls->conv_hist, 0, hb);
        if (kve > 0u) {
            if (ls->k_cache_f16) memset(ls->k_cache_f16, 0, kve * sizeof(uint16_t));
            if (ls->v_cache_f16) memset(ls->v_cache_f16, 0, kve * sizeof(uint16_t));
            if (ls->k_cache_f32) memset(ls->k_cache_f32, 0, kve * sizeof(float));
            if (ls->v_cache_f32) memset(ls->v_cache_f32, 0, kve * sizeof(float));
        }
    }
    eng->pos         = 0u;
    eng->mrope_delta = 0;
}

void q4_vlocr_close(q4_vlocr_engine_t *eng) {
    if (!eng) return;
    q4_ocr_tpool_destroy(eng->pool);
    eng->pool = NULL;

    free(eng->s_x);
    free(eng->s_xnorm);
    free(eng->s_qkv);
    free(eng->s_z);
    free(eng->s_beta);
    free(eng->s_alpha);
    free(eng->s_gdn_h);
    free(eng->s_gdn_y);
    free(eng->s_gqa_q);
    free(eng->s_gqa_k);
    free(eng->s_gqa_v);
    free(eng->s_gqa_o);
    free(eng->s_mlp_g);
    free(eng->s_mlp_u);
    free(eng->s_attn_scores);
    free(eng->s_logits);

    if (eng->layers) {
        for (uint32_t l = 0u; l < eng->hdr.llm_num_layers; l++) {
            free(eng->layers[l].attn_norm);
            free(eng->layers[l].ffn_norm);
            free(eng->layers[l].gdn_conv1d);
            free(eng->layers[l].gdn_ssm_a);
            free(eng->layers[l].gdn_dt_bias);
            free(eng->layers[l].gdn_norm);
            free(eng->layers[l].gqa_q_norm);
            free(eng->layers[l].gqa_k_norm);
        }
        free(eng->layers);
    }
    if (eng->states) {
        for (uint32_t l = 0u; l < eng->hdr.llm_num_layers; l++) {
            free(eng->states[l].s_mat);
            free(eng->states[l].conv_hist);
            free(eng->states[l].k_cache_f16);
            free(eng->states[l].v_cache_f16);
            free(eng->states[l].k_cache_f32);
            free(eng->states[l].v_cache_f32);
        }
        free(eng->states);
    }
    free(eng->output_norm);
    free(eng->pruned_to_canon);
    free(eng->canon_to_pruned);
    free(eng->tok_offsets);

    vl_munmap_section(&eng->llm_map);
    free(eng->meta_buf);
    if (eng->fd >= 0) close(eng->fd);
    free(eng);
}

void q4_vlocr_get_header(const q4_vlocr_engine_t *eng, q4_vlocr_header_t *out_hdr) {
    if (!eng || !out_hdr) return;
    *out_hdr = eng->hdr;
}

void q4_vlocr_get_stats(const q4_vlocr_engine_t *eng, q4_vlocr_stats_t *out_stats) {
    if (!eng || !out_stats) return;
    *out_stats = eng->stats;
}

const char *q4_vlocr_token_piece(const q4_vlocr_engine_t *eng,
                                 int32_t token_id,
                                 size_t *out_len) {
    if (out_len) *out_len = 0u;
    if (!eng || !eng->tok_blob || !eng->tok_offsets || token_id < 0) return NULL;
    const uint32_t tid = (uint32_t)token_id;
    if (tid >= eng->tok_count) return NULL;
    const uint32_t s = eng->tok_offsets[tid];
    const uint32_t e = eng->tok_offsets[tid + 1u];
    if (e < s || (size_t)e > eng->tok_blob_len) return NULL;
    if (out_len) *out_len = (size_t)(e - s);
    return (const char *)(eng->tok_blob + s);
}

/* =========================================================================
 * 6. Dynamic Aspect-Ratio-Preserving Smart Resize & 12L ViT Forward Pass
 *    (Lazy ViT mmap -> Encode -> Immediate MADV_DONTNEED + munmap!)
 * ========================================================================= */

int q4_vlocr_smart_resize(uint32_t w, uint32_t h, uint32_t align,
                          uint32_t min_pixels, uint32_t max_pixels,
                          uint32_t *out_w, uint32_t *out_h) {
    if (w == 0u || h == 0u || w > Q4_VLOCR_MAX_IMG_DIM || h > Q4_VLOCR_MAX_IMG_DIM ||
        align == 0u || !out_w || !out_h) {
        return Q4_VLOCR_ERR_ARG;
    }
    const double a = (double)align;
    double rw = floor((double)w / a + 0.5) * a;
    double rh = floor((double)h / a + 0.5) * a;
    if (rw < a) rw = a;
    if (rh < a) rh = a;

    if (max_pixels > 0u && rw * rh > (double)max_pixels) {
        const double area = (rw * rh > (double)w * (double)h) ? (rw * rh) : ((double)w * (double)h);
        const double beta = sqrt(area / (double)max_pixels);
        rw = floor((double)w / beta / a) * a;
        rh = floor((double)h / beta / a) * a;
        if (rw < a) rw = a;
        if (rh < a) rh = a;
        while (rw * rh > (double)max_pixels && (rw > a || rh > a)) {
            if (rw >= rh && rw > a) {
                const double cand = floor((double)max_pixels / rh / a) * a;
                rw = (cand < rw - a) ? cand : (rw - a);
                if (rw < a) rw = a;
            } else if (rh > a) {
                const double cand = floor((double)max_pixels / rw / a) * a;
                rh = (cand < rh - a) ? cand : (rh - a);
                if (rh < a) rh = a;
            } else {
                break;
            }
        }
    } else if (min_pixels > 0u && rw * rh < (double)min_pixels) {
        const double beta = sqrt((double)min_pixels / ((double)w * (double)h));
        rw = ceil((double)w * beta / a) * a;
        rh = ceil((double)h * beta / a) * a;
        if (max_pixels > 0u && rw * rh > (double)max_pixels) {
            const double beta2 = sqrt((rw * rh) / (double)max_pixels);
            rw = floor(rw / beta2 / a) * a;
            rh = floor(rh / beta2 / a) * a;
            if (rw < a) rw = a;
            if (rh < a) rh = a;
        }
    }
    if (rw > (double)Q4_VLOCR_MAX_IMG_DIM || rh > (double)Q4_VLOCR_MAX_IMG_DIM ||
        (uint64_t)(uint32_t)rw * (uint64_t)(uint32_t)rh > (uint64_t)Q4_VLOCR_MAX_DECODED_PIXELS) {
        return Q4_VLOCR_ERR_FORMAT;
    }
    *out_w = (uint32_t)rw;
    *out_h = (uint32_t)rh;
    return Q4_VLOCR_OK;
}

static inline float vl_keys_cubic(float x) {
    x = fabsf(x);
    if (x < 1.0f) return ((1.5f * x - 2.5f) * x) * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

static inline uint8_t vl_clamp_u8(int v) {
    if (v < 0) return 0u;
    if (v > 255) return 255u;
    return (uint8_t)v;
}

static int vl_rgba_to_resized_rgb(const uint8_t *rgba, uint32_t sw, uint32_t sh,
                                  uint8_t *dst_rgb, uint32_t dw, uint32_t dh) {
    /* First composite RGBA onto white background into RGB24 */
    const uint64_t snpix64 = (uint64_t)sw * (uint64_t)sh;
    if (snpix64 > (uint64_t)SIZE_MAX / 3ULL) return Q4_VLOCR_ERR_OOM;
    const size_t snpix = (size_t)snpix64;
    uint8_t *src_rgb = (uint8_t *)malloc(snpix * 3u);
    if (!src_rgb) return Q4_VLOCR_ERR_OOM;
    for (size_t i = 0u; i < snpix; i++) {
        const uint32_t a = rgba[i * 4u + 3u];
        if (a == 255u) {
            src_rgb[i * 3u + 0u] = rgba[i * 4u + 0u];
            src_rgb[i * 3u + 1u] = rgba[i * 4u + 1u];
            src_rgb[i * 3u + 2u] = rgba[i * 4u + 2u];
        } else {
            const uint32_t inv = 255u - a;
            src_rgb[i * 3u + 0u] = (uint8_t)((rgba[i * 4u + 0u] * a + 255u * inv + 127u) / 255u);
            src_rgb[i * 3u + 1u] = (uint8_t)((rgba[i * 4u + 1u] * a + 255u * inv + 127u) / 255u);
            src_rgb[i * 3u + 2u] = (uint8_t)((rgba[i * 4u + 2u] * a + 255u * inv + 127u) / 255u);
        }
    }
    if (sw == dw && sh == dh) {
        memcpy(dst_rgb, src_rgb, snpix * 3u);
        free(src_rgb);
        return Q4_VLOCR_OK;
    }

    /* Separable Keys bicubic resize (horizontal then vertical, row-major cache-friendly) */
    if ((uint64_t)sh * (uint64_t)dw > (uint64_t)SIZE_MAX / (3ULL * (uint64_t)sizeof(float))) {
        free(src_rgb);
        return Q4_VLOCR_ERR_OOM;
    }
    float *tmp = (float *)malloc((size_t)sh * (size_t)dw * 3u * sizeof(float));
    int   *hx_idx = (int *)malloc((size_t)dw * 4u * sizeof(int));
    float *hx_w   = (float *)malloc((size_t)dw * 4u * sizeof(float));
    if (!tmp || !hx_idx || !hx_w) {
        free(src_rgb); free(tmp); free(hx_idx); free(hx_w);
        return Q4_VLOCR_ERR_OOM;
    }
    const float sx = (float)sw / (float)dw;
    const float sy = (float)sh / (float)dh;

    for (uint32_t x = 0u; x < dw; x++) {
        const float cx = ((float)x + 0.5f) * sx - 0.5f;
        const int ix = (int)floorf(cx);
        float wsum = 0.0f;
        for (int k = 0; k < 4; k++) {
            int p = ix - 1 + k;
            if (p < 0) p = 0;
            if (p >= (int)sw) p = (int)sw - 1;
            hx_idx[(size_t)x * 4u + (size_t)k] = p;
            const float wk = vl_keys_cubic(cx - (float)(ix - 1 + k));
            hx_w[(size_t)x * 4u + (size_t)k] = wk;
            wsum += wk;
        }
        const float inv_w = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; k++) hx_w[(size_t)x * 4u + (size_t)k] *= inv_w;
    }

    for (uint32_t y = 0u; y < sh; y++) {
        const uint8_t *sr = src_rgb + (size_t)y * sw * 3u;
        float *dr_row = tmp + (size_t)y * dw * 3u;
        for (uint32_t x = 0u; x < dw; x++) {
            const int   *i4 = hx_idx + (size_t)x * 4u;
            const float *w4 = hx_w   + (size_t)x * 4u;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; k++) {
                const uint8_t *sp = sr + (size_t)i4[k] * 3u;
                r += w4[k] * (float)sp[0];
                g += w4[k] * (float)sp[1];
                b += w4[k] * (float)sp[2];
            }
            dr_row[(size_t)x * 3u + 0u] = r;
            dr_row[(size_t)x * 3u + 1u] = g;
            dr_row[(size_t)x * 3u + 2u] = b;
        }
    }
    free(hx_idx);
    free(hx_w);
    free(src_rgb);

    for (uint32_t y = 0u; y < dh; y++) {
        const float cy = ((float)y + 0.5f) * sy - 0.5f;
        const int iy = (int)floorf(cy);
        float w4[4];
        float wsum = 0.0f;
        int idx4[4];
        for (int k = 0; k < 4; k++) {
            int p = iy - 1 + k;
            if (p < 0) p = 0;
            if (p >= (int)sh) p = (int)sh - 1;
            idx4[k] = p;
            w4[k] = vl_keys_cubic(cy - (float)(iy - 1 + k));
            wsum += w4[k];
        }
        const float inv_w = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; k++) w4[k] *= inv_w;

        uint8_t *dr = dst_rgb + (size_t)y * dw * 3u;
        for (uint32_t x = 0u; x < dw; x++) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; k++) {
                const float *sp = tmp + ((size_t)idx4[k] * dw + x) * 3u;
                r += w4[k] * sp[0];
                g += w4[k] * sp[1];
                b += w4[k] * sp[2];
            }
            dr[x * 3u + 0u] = vl_clamp_u8((int)lrintf(r));
            dr[x * 3u + 1u] = vl_clamp_u8((int)lrintf(g));
            dr[x * 3u + 2u] = vl_clamp_u8((int)lrintf(b));
        }
    }
    free(tmp);
    return Q4_VLOCR_OK;
}

/* Online-softmax tiled bidirectional FlashAttention (O(KV_TILE) scratch per head!) */
typedef struct vl_vit_attn_job {
    const float *qkv; /* [N, 3*D] contiguous Q|K|V */
    float       *ctx; /* [N, D] */
    uint32_t     N;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    float        scale;
} vl_vit_attn_job_t;

static void vl_vit_flash_attn_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const vl_vit_attn_job_t *j = (const vl_vit_attn_job_t *)arg;
    const uint32_t h0 = (j->H * tid) / n_threads;
    const uint32_t h1 = (j->H * (tid + 1u)) / n_threads;
    const uint32_t N  = j->N;
    const uint32_t D  = j->D;
    const uint32_t HD = j->HD;
    const size_t qkv_s = (size_t)3u * D;
    const float scale  = j->scale;

    for (uint32_t h = h0; h < h1; h++) {
        const size_t q_off = (size_t)h * HD;
        const size_t k_off = (size_t)D + (size_t)h * HD;
        const size_t v_off = (size_t)2u * D + (size_t)h * HD;

        for (uint32_t i = 0u; i < N; i++) {
            const float *qi = j->qkv + (size_t)i * qkv_s + q_off;
            float *oi = j->ctx + (size_t)i * D + q_off;
            memset(oi, 0, (size_t)HD * sizeof(float));

            float m_run = -1e30f;
            float l_run = 0.0f;
            float tile_scores[Q4_VLOCR_FLASH_KV_TILE];

            for (uint32_t j0 = 0u; j0 < N; j0 += Q4_VLOCR_FLASH_KV_TILE) {
                const uint32_t jlen = (j0 + Q4_VLOCR_FLASH_KV_TILE <= N)
                                    ? Q4_VLOCR_FLASH_KV_TILE : (N - j0);
                float m_tile = -1e30f;
                for (uint32_t jj = 0u; jj < jlen; jj++) {
                    const float *kj = j->qkv + (size_t)(j0 + jj) * qkv_s + k_off;
#if defined(__aarch64__)
                    const float s = vl_dot_f32_neon(qi, kj, HD) * scale;
#else
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < HD; d++) dot += qi[d] * kj[d];
                    const float s = dot * scale;
#endif
                    tile_scores[jj] = s;
                    if (s > m_tile) m_tile = s;
                }
                const float m_new = (m_tile > m_run) ? m_tile : m_run;
                const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                if (alpha != 1.0f && l_run > 0.0f) {
                    for (uint32_t d = 0u; d < HD; d++) oi[d] *= alpha;
                }
                float l_new = l_run * alpha;
                for (uint32_t jj = 0u; jj < jlen; jj++) {
                    const float p = expf(tile_scores[jj] - m_new);
                    l_new += p;
                    const float *vj = j->qkv + (size_t)(j0 + jj) * qkv_s + v_off;
                    uint32_t d = 0u;
#if defined(__aarch64__)
                    const float32x4_t vp = vdupq_n_f32(p);
                    for (; d + 4u <= HD; d += 4u) {
                        vst1q_f32(oi + d, vfmaq_f32(vld1q_f32(oi + d), vld1q_f32(vj + d), vp));
                    }
#endif
                    for (; d < HD; d++) oi[d] += p * vj[d];
                }
                m_run = m_new;
                l_run = l_new;
            }
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            for (uint32_t d = 0u; d < HD; d++) oi[d] *= inv_l;
        }
    }
}

static bool vl_load_vit_vec(const uint8_t *vit_base, uint64_t vit_off,
                            const q4_vlocr_tensor_desc_t *td,
                            uint32_t len, float *dst) {
    if (!td || td->rows != len || td->cols != 1u ||
        (td->qtype != Q4_VLOCR_QT_F32 && td->qtype != Q4_VLOCR_QT_F16)) {
        return false;
    }
    const uint8_t *src = vit_base + (size_t)(td->file_offset - vit_off);
    return vl_dequant_row(td->qtype, src, 0u, 1u, len, dst) == Q4_VLOCR_OK;
}

int q4_vlocr_encode_rgba(q4_vlocr_engine_t *eng,
                         const uint8_t *rgba,
                         uint32_t width,
                         uint32_t height,
                         q4_vlocr_vit_emb_t *out_emb) {
    if (out_emb) memset(out_emb, 0, sizeof(*out_emb));
    if (!eng || !rgba || !out_emb || width == 0u || height == 0u ||
        width > Q4_VLOCR_MAX_IMG_DIM || height > Q4_VLOCR_MAX_IMG_DIM ||
        (uint64_t)width * (uint64_t)height > (uint64_t)Q4_VLOCR_MAX_DECODED_PIXELS) {
        return Q4_VLOCR_ERR_ARG;
    }

    const uint64_t t0 = q4_ocr_now_ns();
    const q4_vlocr_header_t *h = &eng->hdr;
    const uint32_t D     = h->vit_hidden_size;
    const uint32_t H     = h->vit_num_heads;
    const uint32_t HD    = h->vit_head_dim;
    const uint32_t FFN   = h->vit_intermediate_size;
    const uint32_t P     = h->vit_patch_size;
    const uint32_t G     = h->vit_pos_grid_size;
    const uint32_t MI    = D * 4u;
    const uint32_t MH    = h->vit_merger_hidden_size;
    const uint32_t DO    = h->vit_out_hidden_size;
    const uint32_t align = P * h->vit_spatial_merge;

    const uint32_t min_px = eng->opts.override_min_pixels ? eng->opts.img_min_pixels
                          : (eng->opts.img_min_pixels ? eng->opts.img_min_pixels : h->img_min_pixels);
    const uint32_t raw_max_px = eng->opts.img_max_pixels ? eng->opts.img_max_pixels : h->img_max_pixels;
    if (min_px > Q4_VLOCR_MAX_DECODED_PIXELS ||
        raw_max_px > Q4_VLOCR_MAX_DECODED_PIXELS ||
        (raw_max_px > 0u && min_px > raw_max_px)) {
        return Q4_VLOCR_ERR_ARG;
    }
    const uint32_t max_px = (raw_max_px > 0u) ? raw_max_px : Q4_VLOCR_MAX_DECODED_PIXELS;

    uint32_t rw = 0u, rh = 0u;
    int rc = q4_vlocr_smart_resize(width, height, align, min_px, max_px, &rw, &rh);
    if (rc != Q4_VLOCR_OK) return rc;
    if (rw == 0u || rh == 0u || (rw % align) != 0u || (rh % align) != 0u ||
        (uint64_t)rw * (uint64_t)rh > (uint64_t)Q4_VLOCR_MAX_DECODED_PIXELS) {
        return Q4_VLOCR_ERR_FORMAT;
    }

    const uint32_t pw = rw / P;
    const uint32_t ph = rh / P;
    const uint32_t nx = pw / 2u;
    const uint32_t ny = ph / 2u;
    const uint64_t n64 = (uint64_t)pw * (uint64_t)ph;
    const uint64_t m64 = (uint64_t)nx * (uint64_t)ny;
    if (n64 == 0ULL || m64 == 0ULL ||
        n64 > (uint64_t)Q4_VLOCR_MAX_VIT_TOKENS ||
        m64 > (uint64_t)(Q4_VLOCR_MAX_VIT_TOKENS / 4u)) {
        return Q4_VLOCR_ERR_OOM;
    }
    const uint32_t N  = (uint32_t)n64;
    const uint32_t M  = (uint32_t)m64;
    const uint32_t K_still = 3u * P * P;

    /* Fail-closed ViT token/scratch ceiling & 32-bit ILP32 size_t overflow guard */
    {
        const uint64_t b_res_rgb = (uint64_t)rw * (uint64_t)rh * 3ULL;
        const uint64_t b_tmp_rsz = (uint64_t)height * (uint64_t)rw * 3ULL * (uint64_t)sizeof(float);
        const uint64_t b_p_col   = n64 * (uint64_t)K_still * (uint64_t)sizeof(float);
        const uint64_t b_w_still = (uint64_t)D * (uint64_t)K_still * (uint64_t)sizeof(float);
        const uint64_t b_x       = n64 * (uint64_t)D * (uint64_t)sizeof(float);
        const uint64_t b_qkv     = n64 * 3ULL * (uint64_t)D * (uint64_t)sizeof(float);
        const uint64_t b_ffn     = n64 * (uint64_t)FFN * (uint64_t)sizeof(float);
        const uint64_t b_m1      = m64 * (uint64_t)MH * (uint64_t)sizeof(float);
        const uint64_t b_yout    = m64 * (uint64_t)DO * (uint64_t)sizeof(float);
        const uint64_t b_rope    = n64 * (uint64_t)(HD / 2u) * (uint64_t)sizeof(float);
        const uint64_t sz_max    = (uint64_t)SIZE_MAX;
        if (b_res_rgb > sz_max || b_tmp_rsz > sz_max || b_p_col > sz_max ||
            b_w_still > sz_max || b_x > sz_max || b_qkv > sz_max ||
            b_ffn > sz_max || b_m1 > sz_max || b_yout > sz_max || b_rope > sz_max) {
            return Q4_VLOCR_ERR_OOM;
        }
        const uint64_t tot_vit = b_res_rgb + b_tmp_rsz + b_p_col + b_w_still +
                                 (b_x * 2ULL) + b_qkv + b_ffn + b_m1 + b_yout + (b_rope * 2ULL);
        if (tot_vit > Q4_VLOCR_MAX_VIT_SCRATCH_BYTES) {
            return Q4_VLOCR_ERR_OOM;
        }
    }

    /* Lazily mmap ONLY the ViT section [vit_data_off .. +vit_data_bytes) */
    if (h->vit_data_bytes > (uint64_t)SIZE_MAX) {
        return Q4_VLOCR_ERR_OOM;
    }
    vl_mmap_region_t vit_map;
    rc = vl_mmap_section(eng->fd, h->vit_data_off, (size_t)h->vit_data_bytes, &vit_map);
    if (rc != Q4_VLOCR_OK) return rc;
    eng->stats.vit_mapped_bytes = h->vit_data_bytes;
    if (eng->opts.verify_tensor_crc32) {
        if ((h->flags & Q4_VLOCR_FLAG_HAS_TENSOR_CRC32) == 0u ||
            vl_verify_dir_crc32_mapped(eng->vit_dir, h->vit_tensor_count,
                                       vit_map.data, h->vit_data_off) != Q4_VLOCR_OK) {
            vl_munmap_section(&vit_map);
            eng->stats.vit_mapped_bytes = 0ULL;
            eng->stats.vit_unmap_count += 1u;
            return Q4_VLOCR_ERR_INTEGRITY;
        }
    }

    uint8_t  *res_rgb = (uint8_t *)malloc((size_t)rw * rh * 3u);
    float    *p_col   = (float *)malloc((size_t)N * K_still * sizeof(float));
    float    *w_still = (float *)malloc((size_t)D * K_still * sizeof(float));
    float    *x       = (float *)malloc((size_t)N * D * sizeof(float));
    float    *hbuf    = (float *)malloc((size_t)N * D * sizeof(float));
    float    *qkv     = (float *)malloc((size_t)N * 3u * D * sizeof(float));
    float    *ffn_buf = (float *)malloc((size_t)N * FFN * sizeof(float));
    uint32_t vmax_n = 3u * D;
    if (FFN > vmax_n) vmax_n = FFN;
    if (MH  > vmax_n) vmax_n = MH;
    if (DO  > vmax_n) vmax_n = DO;
    float    *bias_b  = (float *)malloc((size_t)vmax_n * sizeof(float));
    const size_t ncap = (MI > D) ? (size_t)MI : (size_t)D;
    float    *nw_b    = (float *)malloc(ncap * sizeof(float));
    float    *nb_b    = (float *)malloc(ncap * sizeof(float));
    float    *m1      = (float *)malloc((size_t)M * MH * sizeof(float));
    float    *y_out   = (float *)malloc((size_t)M * DO * sizeof(float));
    uint32_t *tx_arr  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *ty_arr  = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    float    *rope_c  = (float *)malloc((size_t)N * (HD / 2u) * sizeof(float));
    float    *rope_s  = (float *)malloc((size_t)N * (HD / 2u) * sizeof(float));

    rc = Q4_VLOCR_ERR_OOM;
    if (!res_rgb || !p_col || !w_still || !x || !hbuf || !qkv || !ffn_buf ||
        !bias_b || !nw_b || !nb_b || !m1 || !y_out || !tx_arr || !ty_arr ||
        !rope_c || !rope_s) {
        goto done;
    }

    /* 1. Bicubic resize + normalize directly into 2x2 merge-order patches [N, 3*P*P] */
    rc = vl_rgba_to_resized_rgb(rgba, width, height, res_rgb, rw, rh);
    if (rc != Q4_VLOCR_OK) goto done;

    const float inv255 = 1.0f / 255.0f;
    const float inv_s[3] = {
        1.0f / h->vit_image_std[0],
        1.0f / h->vit_image_std[1],
        1.0f / h->vit_image_std[2]
    };
    const uint32_t pp = P * P;
    uint32_t p_idx = 0u;
    for (uint32_t by = 0u; by < ny; by++) {
        for (uint32_t bx = 0u; bx < nx; bx++) {
            for (uint32_t sy = 0u; sy < 2u; sy++) {
                for (uint32_t sx = 0u; sx < 2u; sx++) {
                    const uint32_t ty = by * 2u + sy;
                    const uint32_t tx = bx * 2u + sx;
                    tx_arr[p_idx] = tx;
                    ty_arr[p_idx] = ty;
                    float *pd0 = p_col + (size_t)p_idx * K_still;
                    float *pd1 = pd0 + pp;
                    float *pd2 = pd1 + pp;
                    for (uint32_t ky = 0u; ky < P; ky++) {
                        const uint8_t *rr = res_rgb + ((size_t)(ty * P + ky) * rw + (size_t)tx * P) * 3u;
                        for (uint32_t kx = 0u; kx < P; kx++) {
                            const size_t o = (size_t)ky * P + kx;
                            pd0[o] = ((float)rr[kx * 3u + 0u] * inv255 - h->vit_image_mean[0]) * inv_s[0];
                            pd1[o] = ((float)rr[kx * 3u + 1u] * inv255 - h->vit_image_mean[1]) * inv_s[1];
                            pd2[o] = ((float)rr[kx * 3u + 2u] * inv255 - h->vit_image_mean[2]) * inv_s[2];
                        }
                    }
                    p_idx++;
                }
            }
        }
    }
    free(res_rgb); res_rgb = NULL;

    /* 2. Patch embedding projection (handles pre-summed t=1 or temporal t=2) */
    const q4_vlocr_tensor_desc_t *d_pw = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_PATCH_W, -1);
    const q4_vlocr_tensor_desc_t *d_pb = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_PATCH_B, -1);
    const q4_vlocr_tensor_desc_t *d_pe = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_POS_W,   -1);
    if (!d_pw || !d_pb || !d_pe) { rc = Q4_VLOCR_ERR_FORMAT; goto done; }

    {
        const uint32_t row_elems = d_pw->cols;
        const uint8_t *pw_ptr = vit_map.data + (size_t)(d_pw->file_offset - h->vit_data_off);
        float *rtmp = (float *)malloc((size_t)row_elems * sizeof(float));
        if (!rtmp) { rc = Q4_VLOCR_ERR_OOM; goto done; }
        for (uint32_t o = 0u; o < D; o++) {
            rc = vl_dequant_row(d_pw->qtype, pw_ptr, o, D, row_elems, rtmp);
            if (rc != Q4_VLOCR_OK) { free(rtmp); goto done; }
            float *wd = w_still + (size_t)o * K_still;
            if (row_elems == K_still) {
                memcpy(wd, rtmp, (size_t)K_still * sizeof(float));
            } else if (row_elems == 2u * K_still) {
                for (uint32_t c = 0u; c < 3u; c++) {
                    const float *tp0 = rtmp + (size_t)(c * 2u + 0u) * pp;
                    const float *tp1 = rtmp + (size_t)(c * 2u + 1u) * pp;
                    float *cd = wd + (size_t)c * pp;
                    for (uint32_t i = 0u; i < pp; i++) cd[i] = tp0[i] + tp1[i];
                }
            } else {
                free(rtmp);
                rc = Q4_VLOCR_ERR_FORMAT;
                goto done;
            }
        }
        free(rtmp);
    }
    if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, d_pb, D, bias_b)) {
        rc = Q4_VLOCR_ERR_FORMAT;
        goto done;
    }
    vl_linear_mt(eng->pool, p_col, Q4_VLOCR_QT_F32, (const uint8_t *)w_still,
                 bias_b, x, N, D, K_still, false, VL_ACT_NONE);
    free(p_col);   p_col   = NULL;
    free(w_still); w_still = NULL;

    /* 3. GxG (48x48) bilinear align_corners=true pos_embed interpolation */
    {
        float *r00 = (float *)malloc((size_t)D * sizeof(float));
        float *r01 = (float *)malloc((size_t)D * sizeof(float));
        float *r10 = (float *)malloc((size_t)D * sizeof(float));
        float *r11 = (float *)malloc((size_t)D * sizeof(float));
        if (!r00 || !r01 || !r10 || !r11) {
            free(r00); free(r01); free(r10); free(r11);
            rc = Q4_VLOCR_ERR_OOM;
            goto done;
        }
        const uint8_t *pe_ptr = vit_map.data + (size_t)(d_pe->file_offset - h->vit_data_off);
        const double inv_pw = (pw > 1u && G > 1u) ? ((double)(G - 1u) / (double)(pw - 1u)) : 0.0;
        const double inv_ph = (ph > 1u && G > 1u) ? ((double)(G - 1u) / (double)(ph - 1u)) : 0.0;
        for (uint32_t t = 0u; t < N; t++) {
            const double fy = (double)ty_arr[t] * inv_ph;
            const double fx = (double)tx_arr[t] * inv_pw;
            int y0 = (int)floor(fy); if (y0 < 0) y0 = 0; if (y0 >= (int)G) y0 = (int)G - 1;
            int x0 = (int)floor(fx); if (x0 < 0) x0 = 0; if (x0 >= (int)G) x0 = (int)G - 1;
            const int y1 = (y0 + 1 < (int)G) ? (y0 + 1) : ((int)G - 1);
            const int x1 = (x0 + 1 < (int)G) ? (x0 + 1) : ((int)G - 1);
            double dy = fy - (double)y0; if (dy < 0.0) dy = 0.0; if (dy > 1.0) dy = 1.0;
            double dx = fx - (double)x0; if (dx < 0.0) dx = 0.0; if (dx > 1.0) dx = 1.0;
            const float w00 = (float)((1.0 - dy) * (1.0 - dx));
            const float w01 = (float)((1.0 - dy) * dx);
            const float w10 = (float)(dy * (1.0 - dx));
            const float w11 = (float)(dy * dx);
            (void)vl_dequant_row(d_pe->qtype, pe_ptr, (uint32_t)y0 * G + (uint32_t)x0, G * G, D, r00);
            (void)vl_dequant_row(d_pe->qtype, pe_ptr, (uint32_t)y0 * G + (uint32_t)x1, G * G, D, r01);
            (void)vl_dequant_row(d_pe->qtype, pe_ptr, (uint32_t)y1 * G + (uint32_t)x0, G * G, D, r10);
            (void)vl_dequant_row(d_pe->qtype, pe_ptr, (uint32_t)y1 * G + (uint32_t)x1, G * G, D, r11);
            float *xt = x + (size_t)t * D;
            for (uint32_t d = 0u; d < D; d++) {
                xt[d] += w00 * r00[d] + w01 * r01[d] + w10 * r10[d] + w11 * r11[d];
            }
        }
        free(r00); free(r01); free(r10); free(r11);
    }

    /* 4. Precompute 2D ViT NeoX split-half RoPE tables (first HD/4 = Y, next HD/4 = X) */
    {
        const uint32_t half = HD / 2u;
        const uint32_t quarter = HD / 4u;
        if (quarter == 0u || quarter > 128u) { rc = Q4_VLOCR_ERR_FORMAT; goto done; }
        double inv_f[128];
        const double theta = (double)h->vit_rope_theta;
        for (uint32_t m = 0u; m < quarter; m++) {
            inv_f[m] = pow(theta, -2.0 * (double)m / (double)half);
        }
        for (uint32_t t = 0u; t < N; t++) {
            float *cr = rope_c + (size_t)t * half;
            float *sr = rope_s + (size_t)t * half;
            for (uint32_t j = 0u; j < half; j++) {
                const double p = (j < quarter) ? (double)ty_arr[t] : (double)tx_arr[t];
                const double ang = p * inv_f[j % quarter];
                cr[j] = (float)cos(ang);
                sr[j] = (float)sin(ang);
            }
        }
    }

    /* 5. ViT Transformer blocks (12L Pre-LN, 2D RoPE, FlashAttention, GELU-tanh MLP) */
    const uint32_t half_hd = HD / 2u;
    for (uint32_t L = 0u; L < h->vit_depth; L++) {
        const int32_t lid = (int32_t)L;
        const q4_vlocr_tensor_desc_t *n1w  = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_NORM1_W, lid);
        const q4_vlocr_tensor_desc_t *n1b  = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_NORM1_B, lid);
        const q4_vlocr_tensor_desc_t *qkvw = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_QKV_W,   lid);
        const q4_vlocr_tensor_desc_t *qkvb = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_QKV_B,   lid);
        const q4_vlocr_tensor_desc_t *prjw = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_PROJ_W,  lid);
        const q4_vlocr_tensor_desc_t *prjb = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_PROJ_B,  lid);
        const q4_vlocr_tensor_desc_t *n2w  = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_NORM2_W, lid);
        const q4_vlocr_tensor_desc_t *n2b  = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_NORM2_B, lid);
        const q4_vlocr_tensor_desc_t *fc1w = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_FC1_W,   lid);
        const q4_vlocr_tensor_desc_t *fc1b = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_FC1_B,   lid);
        const q4_vlocr_tensor_desc_t *fc2w = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_FC2_W,   lid);
        const q4_vlocr_tensor_desc_t *fc2b = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_FC2_B,   lid);
        if (!n1w || !n1b || !qkvw || !qkvb || !prjw || !prjb ||
            !n2w || !n2b || !fc1w || !fc1b || !fc2w || !fc2b) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, n1w, D, nw_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, n1b, D, nb_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, qkvb, 3u * D, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }

        vl_layernorm_rows(x, nw_b, nb_b, hbuf, N, D, h->vit_norm_eps);
        vl_linear_mt(eng->pool, hbuf, qkvw->qtype,
                     vit_map.data + (size_t)(qkvw->file_offset - h->vit_data_off),
                     bias_b, qkv, N, 3u * D, D, false, VL_ACT_NONE);

        /* Apply 2D NeoX RoPE in-place to Q [0..D-1] and K [D..2D-1] */
        for (uint32_t t = 0u; t < N; t++) {
            float *row = qkv + (size_t)t * 3u * D;
            const float *cr = rope_c + (size_t)t * half_hd;
            const float *sr = rope_s + (size_t)t * half_hd;
            for (uint32_t qk = 0u; qk < 2u; qk++) {
                float *base_qk = row + (size_t)qk * D;
                for (uint32_t hd_i = 0u; hd_i < H; hd_i++) {
                    float *vec = base_qk + (size_t)hd_i * HD;
                    for (uint32_t p = 0u; p < half_hd; p++) {
                        const float a = vec[p];
                        const float b = vec[p + half_hd];
                        vec[p]           = a * cr[p] - b * sr[p];
                        vec[p + half_hd] = a * sr[p] + b * cr[p];
                    }
                }
            }
        }

        /* Online-softmax tiled FlashAttention into hbuf [N, D] */
        vl_vit_attn_job_t aj = { qkv, hbuf, N, D, H, HD, 1.0f / sqrtf((float)HD) };
        if (eng->pool && H >= 2u && N >= 8u) {
            q4_ocr_tpool_run(eng->pool, H, vl_vit_flash_attn_worker, &aj);
        } else {
            vl_vit_flash_attn_worker(&aj, 0u, 1u);
        }

        if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, prjb, D, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        vl_linear_mt(eng->pool, hbuf, prjw->qtype,
                     vit_map.data + (size_t)(prjw->file_offset - h->vit_data_off),
                     bias_b, x, N, D, D, true, VL_ACT_NONE);

        /* MLP: LayerNorm -> fc1 + gelu_pytorch_tanh -> fc2 + residual */
        if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, n2w, D, nw_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, n2b, D, nb_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, fc1b, FFN, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        vl_layernorm_rows(x, nw_b, nb_b, hbuf, N, D, h->vit_norm_eps);
        vl_linear_mt(eng->pool, hbuf, fc1w->qtype,
                     vit_map.data + (size_t)(fc1w->file_offset - h->vit_data_off),
                     bias_b, ffn_buf, N, FFN, D, false, VL_ACT_GELU_TANH);

        if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, fc2b, D, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        vl_linear_mt(eng->pool, ffn_buf, fc2w->qtype,
                     vit_map.data + (size_t)(fc2w->file_offset - h->vit_data_off),
                     bias_b, x, N, D, FFN, true, VL_ACT_NONE);

#if defined(MADV_DONTNEED)
        /* Release completed ViT block pages immediately to minimize peak RSS */
        if (fc2b->file_offset + fc2b->byte_size > n1w->file_offset) {
            long ps_l = sysconf(_SC_PAGESIZE);
            const size_t ps = (ps_l > 0) ? (size_t)ps_l : 4096u;
            const uintptr_t lo_addr = (uintptr_t)(vit_map.data + (size_t)(n1w->file_offset - h->vit_data_off));
            const uintptr_t hi_addr = (uintptr_t)(vit_map.data + (size_t)(fc2b->file_offset + fc2b->byte_size - h->vit_data_off));
            const uintptr_t p0 = (lo_addr + ps - 1u) & ~(uintptr_t)(ps - 1u);
            const uintptr_t p1 = hi_addr & ~(uintptr_t)(ps - 1u);
            if (p1 > p0) (void)madvise((void *)p0, (size_t)(p1 - p0), MADV_DONTNEED);
        }
#endif
    }

    /* 6. 2x2 spatial merger -> [M, llm_hidden] */
    {
        const q4_vlocr_tensor_desc_t *mnw = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_NORM_W, -1);
        const q4_vlocr_tensor_desc_t *mnb = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_NORM_B, -1);
        const q4_vlocr_tensor_desc_t *m1w = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_FC1_W,  -1);
        const q4_vlocr_tensor_desc_t *m1b = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_FC1_B,  -1);
        const q4_vlocr_tensor_desc_t *m2w = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_FC2_W,  -1);
        const q4_vlocr_tensor_desc_t *m2b = vl_find_desc(eng->vit_dir, h->vit_tensor_count, Q4_VLOCR_ROLE_VIT_M_FC2_B,  -1);
        const bool post_norm = ((h->flags & Q4_VLOCR_FLAG_VIT_POST_NORM) != 0u);
        const uint32_t mn_dim = post_norm ? MI : D;
        if (!mnw || !mnb || !m1w || !m1b || !m2w || !m2b ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, mnw, mn_dim, nw_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, mnb, mn_dim, nb_b) ||
            !vl_load_vit_vec(vit_map.data, h->vit_data_off, m1b, MH, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        vl_layernorm_rows(x, nw_b, nb_b, hbuf, post_norm ? M : N, mn_dim, h->vit_norm_eps);
        /* Qwen3.5-VL PatchMerger uses exact erf nn.GELU() */
        vl_linear_mt(eng->pool, hbuf, m1w->qtype,
                     vit_map.data + (size_t)(m1w->file_offset - h->vit_data_off),
                     bias_b, m1, M, MH, MI, false, VL_ACT_GELU_ERF);
        if (!vl_load_vit_vec(vit_map.data, h->vit_data_off, m2b, DO, bias_b)) {
            rc = Q4_VLOCR_ERR_FORMAT;
            goto done;
        }
        vl_linear_mt(eng->pool, m1, m2w->qtype,
                     vit_map.data + (size_t)(m2w->file_offset - h->vit_data_off),
                     bias_b, y_out, M, DO, MH, false, VL_ACT_NONE);
    }

    out_emb->data      = y_out;
    y_out              = NULL;
    out_emb->n_tokens  = M;
    out_emb->grid_t    = 1u;
    out_emb->grid_y    = ny;
    out_emb->grid_x    = nx;
    out_emb->out_dim   = DO;
    out_emb->src_w     = width;
    out_emb->src_h     = height;
    out_emb->resized_w = rw;
    out_emb->resized_h = rh;
    out_emb->encode_ms = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    eng->stats.vit_ms     = out_emb->encode_ms;
    eng->stats.vit_tokens = M;
    rc = Q4_VLOCR_OK;

done:
    free(res_rgb); free(p_col); free(w_still);
    free(x); free(hbuf); free(qkv); free(ffn_buf);
    free(bias_b); free(nw_b); free(nb_b); free(m1); free(y_out);
    free(tx_arr); free(ty_arr); free(rope_c); free(rope_s);

    /* ALWAYS release ViT mmap immediately -> 0 B ViT RAM resident during decode! */
    vl_munmap_section(&vit_map);
    eng->stats.vit_mapped_bytes = 0ULL;
    eng->stats.vit_unmap_count += 1u;
    return rc;
}

void q4_vlocr_vit_emb_free(q4_vlocr_vit_emb_t *emb) {
    if (!emb) return;
    free(emb->data);
    memset(emb, 0, sizeof(*emb));
}

/* =========================================================================
 * 7. Hybrid 24L/26L GDN + GQA Autoregressive Decoder w/ 3D Interleaved M-RoPE
 * ========================================================================= */

static uint32_t vl_map_in_token(const q4_vlocr_engine_t *eng, int32_t cid) {
    if (eng->canon_to_pruned) {
        if (cid >= 0 && (uint32_t)cid < eng->hdr.vocab_size) {
            const int32_t p = eng->canon_to_pruned[cid];
            if (p >= 0) return (uint32_t)p;
        }
        return 0u;
    }
    if (cid >= 0 && (uint32_t)cid < eng->hdr.pruned_vocab_size) return (uint32_t)cid;
    return 0u;
}

static int32_t vl_map_out_token(const q4_vlocr_engine_t *eng, uint32_t pruned_idx) {
    if (eng->pruned_to_canon && pruned_idx < eng->hdr.pruned_vocab_size) {
        return (int32_t)eng->pruned_to_canon[pruned_idx];
    }
    return (int32_t)pruned_idx;
}

/* Generalized 3D interleaved NeoX split-half M-RoPE (e.g. section=[11,11,10], theta=1e7) */
static void vl_mrope_rotate_head(float *head, uint32_t head_dim, uint32_t rot_dim,
                                 const uint32_t section[3], bool interleaved,
                                 float rope_theta,
                                 int32_t pos_t, int32_t pos_h, int32_t pos_w) {
    if (rot_dim < 2u || rot_dim > head_dim) return;
    const uint32_t half = rot_dim / 2u;
    const double theta  = (double)rope_theta;
    const double d_rot  = (double)rot_dim;
    const uint32_t s_t  = section[0];
    const uint32_t s_h  = section[1];

    uint32_t rem_t = s_t, rem_h = s_h, rem_w = section[2];
    for (uint32_t p = 0u; p < half; p++) {
        int32_t coord = pos_t;
        if (interleaved) {
            const uint32_t ax = p % 3u;
            if (ax == 0u && rem_t > 0u) { coord = pos_t; rem_t--; }
            else if (ax == 1u && rem_h > 0u) { coord = pos_h; rem_h--; }
            else if (ax == 2u && rem_w > 0u) { coord = pos_w; rem_w--; }
            else if (rem_t > 0u) { coord = pos_t; rem_t--; }
            else if (rem_h > 0u) { coord = pos_h; rem_h--; }
            else { coord = pos_w; if (rem_w > 0u) rem_w--; }
        } else {
            if (p < s_t) coord = pos_t;
            else if (p < s_t + s_h) coord = pos_h;
            else coord = pos_w;
        }
        const double inv_f = pow(theta, -2.0 * (double)p / d_rot);
        const double ang   = (double)coord * inv_f;
        const float  c     = (float)cos(ang);
        const float  s     = (float)sin(ang);
        const float  a     = head[p];
        const float  b     = head[p + half];
        head[p]        = a * c - b * s;
        head[p + half] = a * s + b * c;
    }
}

/* Single-token strictly-FP32 Gated DeltaNet step (with base ARMv8.0-A NEON inner loops) */
static void vl_gdn_step_f32(float *S_mat, float *conv_hist,
                            const float *qkv_in, const float *z_in,
                            const float *beta_raw, const float *alpha_raw,
                            const float *conv_w, const float *ssm_a,
                            const float *dt_bias, const float *ssm_norm,
                            float *out_y, float *tmp_h,
                            uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                            uint32_t conv_k, float eps,
                            bool gate_sigmoid, bool pair_grouped) {
    if (hk == 0u || hv == 0u || dk == 0u || dv == 0u || conv_k == 0u) return;
    const uint32_t q_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const uint32_t c_ssm = 2u * q_dim + v_dim;
    const uint32_t hist_taps = (conv_k > 1u) ? (conv_k - 1u) : 0u;

    /* 1. Causal depthwise Conv1d + SiLU */
    for (uint32_t c = 0u; c < c_ssm; c++) {
        const float *cw = conv_w + (size_t)c * conv_k;
        float *ch = (hist_taps > 0u) ? (conv_hist + (size_t)c * hist_taps) : NULL;
        float sum = 0.0f;
        if (ch) {
            for (uint32_t k = 0u; k < hist_taps; k++) sum += cw[k] * ch[k];
        }
        const float x_cur = qkv_in[c];
        sum += cw[conv_k - 1u] * x_cur;
        tmp_h[c] = vl_silu(sum);
        if (ch) {
            for (uint32_t k = 0u; k + 1u < hist_taps; k++) ch[k] = ch[k + 1u];
            ch[hist_taps - 1u] = x_cur;
        }
    }

    /* 2. Per-head L2-norm on Q & K only */
    for (uint32_t qh = 0u; qh < hk; qh++) {
        vl_l2norm_inplace(tmp_h + (size_t)qh * dk, dk, eps);
        vl_l2norm_inplace(tmp_h + (size_t)q_dim + (size_t)qh * dk, dk, eps);
    }

    /* 3. Delta-rule recurrence in strictly FP32 */
    const float inv_sqrt_dk = 1.0f / sqrtf((float)dk);
    const uint32_t v_per_k = (hv >= hk) ? (hv / hk) : 1u;

    for (uint32_t vh = 0u; vh < hv; vh++) {
        const uint32_t qh_raw = pair_grouped ? (vh / v_per_k) : (vh % hk);
        const uint32_t qh = (qh_raw < hk) ? qh_raw : (hk - 1u);
        const float *qh_v = tmp_h + (size_t)qh * dk;
        const float *kh_v = tmp_h + (size_t)q_dim + (size_t)qh * dk;
        const float *vh_v = tmp_h + (size_t)(2u * q_dim) + (size_t)vh * dv;
        const float *zh_v = z_in  + (size_t)vh * dv;
        float       *yh_v = out_y + (size_t)vh * dv;
        float       *S    = S_mat + (size_t)vh * (size_t)dk * (size_t)dv;

        const float g_val = expf(ssm_a[vh] * vl_softplus(alpha_raw[vh] + dt_bias[vh]));
        const float beta  = vl_sigmoid(beta_raw[vh]);

        /* Strip-tiled over dv (16 floats per strip) for L1D locality */
        for (uint32_t c0 = 0u; c0 < dv; c0 += 16u) {
            const uint32_t tc = (c0 + 16u <= dv) ? 16u : (dv - c0);
            float kv[16], delta[16], o[16];
            for (uint32_t c = 0u; c < tc; c++) kv[c] = 0.0f;

            for (uint32_t r = 0u; r < dk; r++) {
                const float kr = kh_v[r];
                const float *sr = S + (size_t)r * dv + c0;
                uint32_t c = 0u;
#if defined(__aarch64__)
                const float32x4_t vk = vdupq_n_f32(kr);
                for (; c + 4u <= tc; c += 4u) {
                    vst1q_f32(kv + c, vfmaq_f32(vld1q_f32(kv + c), vld1q_f32(sr + c), vk));
                }
#endif
                for (; c < tc; c++) kv[c] += sr[c] * kr;
            }
            for (uint32_t c = 0u; c < tc; c++) {
                delta[c] = (vh_v[c0 + c] - g_val * kv[c]) * beta;
                o[c] = 0.0f;
            }
            for (uint32_t r = 0u; r < dk; r++) {
                const float kr = kh_v[r];
                const float qr = qh_v[r];
                float *sr = S + (size_t)r * dv + c0;
                uint32_t c = 0u;
#if defined(__aarch64__)
                const float32x4_t vg = vdupq_n_f32(g_val);
                const float32x4_t vk = vdupq_n_f32(kr);
                const float32x4_t vq = vdupq_n_f32(qr);
                for (; c + 4u <= tc; c += 4u) {
                    float32x4_t sn = vfmaq_f32(vmulq_f32(vld1q_f32(sr + c), vg), vk, vld1q_f32(delta + c));
                    vst1q_f32(sr + c, sn);
                    vst1q_f32(o + c, vfmaq_f32(vld1q_f32(o + c), sn, vq));
                }
#endif
                for (; c < tc; c++) {
                    const float sn = g_val * sr[c] + kr * delta[c];
                    sr[c] = sn;
                    o[c] += sn * qr;
                }
            }
            for (uint32_t c = 0u; c < tc; c++) yh_v[c0 + c] = o[c] * inv_sqrt_dk;
        }

        /* Per-head RMSNorm (NEVER +1!) * SiLU(z) or sigmoid(z) */
        double ssq = 0.0;
        for (uint32_t c = 0u; c < dv; c++) {
            const double v = (double)yh_v[c];
            ssq += v * v;
        }
        const float inv_rms = (float)(1.0 / sqrt(ssq / (double)dv + (double)eps));
        for (uint32_t c = 0u; c < dv; c++) {
            const float gn = ssm_norm ? ssm_norm[c] : 1.0f;
            const float zg = gate_sigmoid ? vl_sigmoid(zh_v[c]) : vl_silu(zh_v[c]);
            yh_v[c] = yh_v[c] * inv_rms * gn * zg;
        }
    }
}

/* Single-token forward pass through all 24L/26L layers (0 mallocs!) */
static int vl_llm_forward_one(q4_vlocr_engine_t *eng,
                              const float *emb_override_opt,
                              int32_t token_id,
                              int32_t pos_t, int32_t pos_h, int32_t pos_w,
                              bool compute_logits) {
    const q4_vlocr_header_t *h = &eng->hdr;
    if (eng->pos >= eng->max_ctx) return Q4_VLOCR_ERR_CTX;

    const uint32_t H     = h->llm_hidden_size;
    const uint32_t I     = h->llm_intermediate_size;
    const uint32_t PV    = h->pruned_vocab_size;
    const uint32_t HK    = h->gdn_k_heads;
    const uint32_t HV    = h->gdn_v_heads;
    const uint32_t DK    = h->gdn_k_dim;
    const uint32_t DV    = h->gdn_v_dim;
    const uint32_t CK    = h->gdn_conv_kernel;
    const uint32_t C_ssm = 2u * HK * DK + HV * DV;
    const uint32_t V_dim = HV * DV;
    const uint32_t NQ    = h->gqa_q_heads;
    const uint32_t NKV   = h->gqa_kv_heads;
    const uint32_t HD    = h->gqa_head_dim;
    const uint32_t GQA_G = (NKV > 0u) ? (NQ / NKV) : 1u;
    const float    eps   = (h->llm_rms_norm_eps > 0.0f) ? h->llm_rms_norm_eps : 1e-6f;
    const bool     p1    = ((h->flags & Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE) != 0u);
    const bool     gdn_s = ((h->flags & Q4_VLOCR_FLAG_GDN_GATE_SIGMOID) != 0u);
    const bool     gdn_g = ((h->flags & Q4_VLOCR_FLAG_GDN_PAIR_GROUPED) != 0u);
    const bool     gqa_g = ((h->flags & Q4_VLOCR_FLAG_GQA_GATED) != 0u);
    const uint32_t q_rows = NQ * HD * (gqa_g ? 2u : 1u);
    const uint32_t cur_pos = eng->pos;

    if (emb_override_opt) {
        memcpy(eng->s_x, emb_override_opt, (size_t)H * sizeof(float));
    } else {
        const uint32_t row = vl_map_in_token(eng, token_id);
        int erc = vl_dequant_row(eng->token_embd.qtype, eng->token_embd.data,
                                 row, eng->token_embd.rows, H, eng->s_x);
        if (erc != Q4_VLOCR_OK) return erc;
    }

    const float attn_scale = 1.0f / sqrtf((float)HD);
    const uint32_t q_stride = gqa_g ? (2u * HD) : HD;

    for (uint32_t l = 0u; l < h->llm_num_layers; l++) {
        const vl_llm_layer_w_t *lw = &eng->layers[l];
        vl_llm_layer_state_t   *ls = &eng->states[l];

        vl_rmsnorm(eng->s_x, lw->attn_norm, eng->s_xnorm, H, eps, p1);

        if (!lw->is_gqa) {
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gdn_qkv.qtype,   lw->gdn_qkv.data,   NULL, eng->s_qkv,   1u, C_ssm, H, false, VL_ACT_NONE);
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gdn_gate.qtype,  lw->gdn_gate.data,  NULL, eng->s_z,     1u, V_dim, H, false, VL_ACT_NONE);
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gdn_beta.qtype,  lw->gdn_beta.data,  NULL, eng->s_beta,  1u, HV,    H, false, VL_ACT_NONE);
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gdn_alpha.qtype, lw->gdn_alpha.data, NULL, eng->s_alpha, 1u, HV,    H, false, VL_ACT_NONE);

            vl_gdn_step_f32(ls->s_mat, ls->conv_hist,
                            eng->s_qkv, eng->s_z, eng->s_beta, eng->s_alpha,
                            lw->gdn_conv1d, lw->gdn_ssm_a, lw->gdn_dt_bias, lw->gdn_norm,
                            eng->s_gdn_y, eng->s_gdn_h,
                            HK, HV, DK, DV, CK, eps, gdn_s, gdn_g);

            vl_linear_mt(eng->pool, eng->s_gdn_y, lw->gdn_out.qtype, lw->gdn_out.data, NULL, eng->s_x, 1u, H, V_dim, true, VL_ACT_NONE);
        } else {
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gqa_q.qtype, lw->gqa_q.data, NULL, eng->s_gqa_q, 1u, q_rows,   H, false, VL_ACT_NONE);
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gqa_k.qtype, lw->gqa_k.data, NULL, eng->s_gqa_k, 1u, NKV * HD, H, false, VL_ACT_NONE);
            vl_linear_mt(eng->pool, eng->s_xnorm, lw->gqa_v.qtype, lw->gqa_v.data, NULL, eng->s_gqa_v, 1u, NKV * HD, H, false, VL_ACT_NONE);

            for (uint32_t qh = 0u; qh < NQ; qh++) {
                float *qv = eng->s_gqa_q + (size_t)qh * q_stride;
                if (lw->gqa_q_norm) vl_rmsnorm(qv, lw->gqa_q_norm, qv, HD, eps, p1);
                vl_mrope_rotate_head(qv, HD, h->rope_rot_dim, h->mrope_section,
                                     h->mrope_interleaved != 0u, h->llm_rope_theta,
                                     pos_t, pos_h, pos_w);
            }
            for (uint32_t kh = 0u; kh < NKV; kh++) {
                float *kv = eng->s_gqa_k + (size_t)kh * HD;
                if (lw->gqa_k_norm) vl_rmsnorm(kv, lw->gqa_k_norm, kv, HD, eps, p1);
                vl_mrope_rotate_head(kv, HD, h->rope_rot_dim, h->mrope_section,
                                     h->mrope_interleaved != 0u, h->llm_rope_theta,
                                     pos_t, pos_h, pos_w);
            }

            const size_t kv_off = (size_t)cur_pos * (size_t)NKV * (size_t)HD;
            if (eng->opts.kv_fp16) {
                uint16_t *kd = ls->k_cache_f16 + kv_off;
                uint16_t *vd = ls->v_cache_f16 + kv_off;
                for (uint32_t i = 0u; i < NKV * HD; i++) {
                    kd[i] = vl_f32_to_fp16(eng->s_gqa_k[i]);
                    vd[i] = vl_f32_to_fp16(eng->s_gqa_v[i]);
                }
            } else {
                memcpy(ls->k_cache_f32 + kv_off, eng->s_gqa_k, (size_t)NKV * HD * sizeof(float));
                memcpy(ls->v_cache_f32 + kv_off, eng->s_gqa_v, (size_t)NKV * HD * sizeof(float));
            }

            const uint32_t n_kv = cur_pos + 1u;
            for (uint32_t qh = 0u; qh < NQ; qh++) {
                const uint32_t kh = qh / GQA_G;
                const float *qv   = eng->s_gqa_q + (size_t)qh * q_stride;
                float       *ov   = eng->s_gqa_o + (size_t)qh * HD;

                float max_s = -1e30f;
                for (uint32_t j = 0u; j < n_kv; j++) {
                    const size_t koff = ((size_t)j * NKV + kh) * HD;
                    float dot = 0.0f;
                    if (eng->opts.kv_fp16) {
                        const uint16_t *kj = ls->k_cache_f16 + koff;
                        for (uint32_t d = 0u; d < HD; d++) dot += qv[d] * vl_fp16_to_f32(kj[d]);
                    } else {
                        const float *kj = ls->k_cache_f32 + koff;
#if defined(__aarch64__)
                        dot = vl_dot_f32_neon(qv, kj, HD);
#else
                        for (uint32_t d = 0u; d < HD; d++) dot += qv[d] * kj[d];
#endif
                    }
                    const float s = dot * attn_scale;
                    eng->s_attn_scores[j] = s;
                    if (s > max_s) max_s = s;
                }
                double esum = 0.0;
                for (uint32_t j = 0u; j < n_kv; j++) {
                    const float e = expf(eng->s_attn_scores[j] - max_s);
                    eng->s_attn_scores[j] = e;
                    esum += (double)e;
                }
                const float inv_e = (esum > 0.0) ? (float)(1.0 / esum) : 0.0f;
                memset(ov, 0, (size_t)HD * sizeof(float));
                for (uint32_t j = 0u; j < n_kv; j++) {
                    const float p = eng->s_attn_scores[j] * inv_e;
                    const size_t voff = ((size_t)j * NKV + kh) * HD;
                    if (eng->opts.kv_fp16) {
                        const uint16_t *vj = ls->v_cache_f16 + voff;
                        for (uint32_t d = 0u; d < HD; d++) ov[d] += p * vl_fp16_to_f32(vj[d]);
                    } else {
                        const float *vj = ls->v_cache_f32 + voff;
                        for (uint32_t d = 0u; d < HD; d++) ov[d] += p * vj[d];
                    }
                }
                if (gqa_g) {
                    const float *gv = qv + HD;
                    for (uint32_t d = 0u; d < HD; d++) ov[d] *= vl_sigmoid(gv[d]);
                }
            }

            vl_linear_mt(eng->pool, eng->s_gqa_o, lw->gqa_o.qtype, lw->gqa_o.data, NULL, eng->s_x, 1u, H, NQ * HD, true, VL_ACT_NONE);
        }

        /* Dense SwiGLU MLP */
        vl_rmsnorm(eng->s_x, lw->ffn_norm, eng->s_xnorm, H, eps, p1);
        vl_linear_mt(eng->pool, eng->s_xnorm, lw->ffn_gate.qtype, lw->ffn_gate.data, NULL, eng->s_mlp_g, 1u, I, H, false, VL_ACT_NONE);
        vl_linear_mt(eng->pool, eng->s_xnorm, lw->ffn_up.qtype,   lw->ffn_up.data,   NULL, eng->s_mlp_u, 1u, I, H, false, VL_ACT_NONE);
        for (uint32_t i = 0u; i < I; i++) eng->s_mlp_g[i] = vl_silu(eng->s_mlp_g[i]) * eng->s_mlp_u[i];
        vl_linear_mt(eng->pool, eng->s_mlp_g, lw->ffn_down.qtype, lw->ffn_down.data, NULL, eng->s_x, 1u, H, I, true, VL_ACT_NONE);
    }

    eng->pos += 1u;

    if (compute_logits) {
        vl_rmsnorm(eng->s_x, eng->output_norm, eng->s_xnorm, H, eps, p1);
        vl_linear_mt(eng->pool, eng->s_xnorm, eng->lm_head.qtype, eng->lm_head.data,
                     NULL, eng->s_logits, 1u, PV, H, false, VL_ACT_NONE);
    }
    return Q4_VLOCR_OK;
}

int q4_vlocr_prefill_multimodal(q4_vlocr_engine_t *eng,
                                const int32_t *prefix_tokens,
                                uint32_t n_prefix,
                                const q4_vlocr_vit_emb_t *vis_emb,
                                const int32_t *suffix_tokens,
                                uint32_t n_suffix,
                                float *out_logits_opt) {
    if (!eng || !vis_emb || !vis_emb->data || vis_emb->n_tokens == 0u ||
        vis_emb->grid_y == 0u || vis_emb->grid_x == 0u ||
        vis_emb->out_dim != eng->hdr.llm_hidden_size ||
        (uint64_t)vis_emb->grid_y * (uint64_t)vis_emb->grid_x != (uint64_t)vis_emb->n_tokens ||
        (n_prefix > 0u && !prefix_tokens) ||
        (n_suffix > 0u && !suffix_tokens)) {
        return Q4_VLOCR_ERR_ARG;
    }
    const uint64_t total_tok64 = (uint64_t)n_prefix + 1ULL +
                                 (uint64_t)vis_emb->n_tokens + 1ULL + (uint64_t)n_suffix;
    if (total_tok64 > (uint64_t)eng->max_ctx ||
        (uint64_t)eng->pos > (uint64_t)eng->max_ctx - total_tok64) {
        return Q4_VLOCR_ERR_CTX;
    }
    const uint32_t total_tok = (uint32_t)total_tok64;

    const uint64_t t0 = q4_ocr_now_ns();
    int32_t p_cur = (int32_t)eng->pos + eng->mrope_delta;

    /* 1. Prefix text tokens */
    for (uint32_t i = 0u; i < n_prefix; i++) {
        int rc = vl_llm_forward_one(eng, NULL, prefix_tokens[i], p_cur, p_cur, p_cur, false);
        if (rc != Q4_VLOCR_OK) return rc;
        p_cur++;
    }

    /* 2. <|vision_start|> */
    int rc = vl_llm_forward_one(eng, NULL, eng->hdr.vision_start_token_id, p_cur, p_cur, p_cur, false);
    if (rc != Q4_VLOCR_OK) return rc;
    p_cur++;

    /* 3. Visual embeddings with 2D spatial M-RoPE coordinates (t=p_cur, h=p_cur+r, w=p_cur+c) */
    const int32_t vis_base = p_cur;
    for (uint32_t r = 0u; r < vis_emb->grid_y; r++) {
        for (uint32_t c = 0u; c < vis_emb->grid_x; c++) {
            const uint32_t idx = r * vis_emb->grid_x + c;
            const float *emb = vis_emb->data + (size_t)idx * vis_emb->out_dim;
            rc = vl_llm_forward_one(eng, emb, eng->hdr.image_pad_token_id,
                                    vis_base, vis_base + (int32_t)r, vis_base + (int32_t)c, false);
            if (rc != Q4_VLOCR_OK) return rc;
        }
    }
    const uint32_t span_max = (vis_emb->grid_y > vis_emb->grid_x) ? vis_emb->grid_y : vis_emb->grid_x;
    p_cur = vis_base + (int32_t)span_max;

    /* 4. <|vision_end|> (compute logits if no suffix tokens) */
    const bool end_logits = (n_suffix == 0u);
    rc = vl_llm_forward_one(eng, NULL, eng->hdr.vision_end_token_id, p_cur, p_cur, p_cur, end_logits);
    if (rc != Q4_VLOCR_OK) return rc;
    p_cur++;

    /* 5. Suffix text tokens (compute logits on final token) */
    for (uint32_t i = 0u; i < n_suffix; i++) {
        const bool is_last = (i + 1u == n_suffix);
        rc = vl_llm_forward_one(eng, NULL, suffix_tokens[i], p_cur, p_cur, p_cur, is_last);
        if (rc != Q4_VLOCR_OK) return rc;
        p_cur++;
    }

    eng->mrope_delta = p_cur - (int32_t)eng->pos;
    eng->stats.prefill_ms    = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    eng->stats.prompt_tokens = total_tok;

    if (out_logits_opt) {
        memcpy(out_logits_opt, eng->s_logits, (size_t)eng->hdr.pruned_vocab_size * sizeof(float));
    }
    return Q4_VLOCR_OK;
}

int q4_vlocr_decode_step(q4_vlocr_engine_t *eng,
                         int32_t token_id,
                         float *out_logits_opt) {
    if (!eng) return Q4_VLOCR_ERR_ARG;
    const int32_t p = (int32_t)eng->pos + eng->mrope_delta;
    int rc = vl_llm_forward_one(eng, NULL, token_id, p, p, p, true);
    if (rc != Q4_VLOCR_OK) return rc;
    if (out_logits_opt) {
        memcpy(out_logits_opt, eng->s_logits, (size_t)eng->hdr.pruned_vocab_size * sizeof(float));
    }
    return Q4_VLOCR_OK;
}

/* =========================================================================
 * 8. Repetition-Loop Guard, Valid-UTF-8 Streaming & End-to-End Recognize
 * ========================================================================= */

bool q4_vlocr_detect_repetition_loop(const int32_t *tokens,
                                     uint32_t n_tokens,
                                     uint32_t max_period,
                                     uint32_t min_repeats) {
    if (!tokens || n_tokens == 0u || max_period == 0u || min_repeats < 2u) return false;
    for (uint32_t period = 1u; period <= max_period; period++) {
        const uint64_t need = (uint64_t)period * (uint64_t)min_repeats;
        if (need > (uint64_t)n_tokens) break;
        const uint32_t start = n_tokens - (uint32_t)need;
        bool match = true;
        for (uint32_t i = period; i < (uint32_t)need; i++) {
            if (tokens[start + i] != tokens[start + (i % period)]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

/* Compute prefix length of bytes ending strictly on a complete UTF-8 codepoint boundary */
static size_t vl_utf8_complete_prefix(const uint8_t *buf, size_t len) {
    size_t i = 0u;
    while (i < len) {
        const uint8_t b0 = buf[i];
        size_t need = 1u;
        if (b0 < 0x80u) need = 1u;
        else if ((b0 & 0xE0u) == 0xC0u) need = 2u;
        else if ((b0 & 0xF0u) == 0xE0u) need = 3u;
        else if ((b0 & 0xF8u) == 0xF0u) need = 4u;
        else { i += 1u; continue; } /* invalid lead byte: advance immediately */
        if (i + need > len) break;
        i += need;
    }
    return i;
}

static uint32_t vl_argmax_f32(const float *x, uint32_t n) {
    uint32_t best = 0u;
    float best_v = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] > best_v) {
            best_v = x[i];
            best   = i;
        }
    }
    return best;
}

typedef struct vl_strbuf {
    char  *data;
    size_t len;
    size_t cap;
} vl_strbuf_t;

static bool vl_sb_append(vl_strbuf_t *sb, const char *s, size_t n) {
    if (n == 0u) return true;
    if (n > SIZE_MAX - sb->len - 1u) return false;
    const size_t need = sb->len + n + 1u;
    if (need > sb->cap) {
        size_t ncap = sb->cap ? sb->cap : 256u;
        while (ncap < need) {
            if (ncap > (128u * 1024u * 1024u)) return false;
            ncap *= 2u;
        }
        char *nd = (char *)realloc(sb->data, ncap);
        if (!nd) return false;
        sb->data = nd;
        sb->cap  = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool vl_is_stop_token(const q4_vlocr_engine_t *eng,
                             const q4_vlocr_gen_opts_t *go,
                             int32_t tok_id) {
    if (go->stop_on_eos && tok_id == eng->hdr.eos_token_id) return true;
    if (go->stop_on_im_end && tok_id == Q4_VLOCR_IM_END_TOKEN_ID) return true;
    const uint32_t n_extra = (go->n_stop_tokens <= Q4_VLOCR_MAX_STOP_TOKENS)
                           ? go->n_stop_tokens : Q4_VLOCR_MAX_STOP_TOKENS;
    for (uint32_t i = 0u; i < n_extra; i++) {
        if (tok_id == go->stop_token_ids[i]) return true;
    }
    return false;
}

int q4_vlocr_recognize_rgba(q4_vlocr_engine_t *eng,
                            const uint8_t *rgba,
                            uint32_t width,
                            uint32_t height,
                            const int32_t *prefix_tokens_opt,
                            uint32_t n_prefix,
                            const int32_t *suffix_tokens_opt,
                            uint32_t n_suffix,
                            const q4_vlocr_gen_opts_t *gopts_opt,
                            q4_vlocr_stream_cb stream_cb,
                            void *stream_user,
                            q4_vlocr_result_t *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!eng || !rgba || !out_res ||
        (n_prefix > 0u && !prefix_tokens_opt) ||
        (n_suffix > 0u && !suffix_tokens_opt)) {
        return Q4_VLOCR_ERR_ARG;
    }

    q4_vlocr_gen_opts_t go;
    if (gopts_opt) go = *gopts_opt;
    else q4_vlocr_gen_opts_default(&go);

    q4_vlocr_reset(eng);
    eng->stats.stopped_by_eos       = false;
    eng->stats.stopped_by_rep_guard = false;
    eng->stats.stopped_by_cancel    = false;
    eng->stats.generated_tokens     = 0u;
    eng->stats.decode_ms            = 0.0;

    /* Stage 1: Lazy ViT encode (maps ViT, encodes, immediately munmaps ViT -> 0 B!) */
    q4_vlocr_vit_emb_t emb;
    int rc = q4_vlocr_encode_rgba(eng, rgba, width, height, &emb);
    if (rc != Q4_VLOCR_OK) return rc;

    /* Stage 2: Multimodal prefill with 3D interleaved M-RoPE */
    rc = q4_vlocr_prefill_multimodal(eng, prefix_tokens_opt, n_prefix, &emb,
                                     suffix_tokens_opt, n_suffix, NULL);
    q4_vlocr_vit_emb_free(&emb);
    if (rc != Q4_VLOCR_OK) return rc;

    /* Stage 3: Greedy autoregressive decode w/ repetition-loop guard & UTF-8 stream */
    const uint32_t max_new = go.max_new_tokens;
    int32_t *gen_ids = (max_new > 0u) ? (int32_t *)malloc((size_t)max_new * sizeof(int32_t)) : NULL;
    if (max_new > 0u && !gen_ids) return Q4_VLOCR_ERR_OOM;

    vl_strbuf_t full_txt = { NULL, 0u, 0u };
    uint8_t utf8_carry[8];
    size_t  carry_len = 0u;
    uint32_t n_gen = 0u;
    const uint64_t td0 = q4_ocr_now_ns();

    for (uint32_t step = 0u; step < max_new; step++) {
        const uint32_t best_p = vl_argmax_f32(eng->s_logits, eng->hdr.pruned_vocab_size);
        const int32_t  tok_id = vl_map_out_token(eng, best_p);

        if (vl_is_stop_token(eng, &go, tok_id)) {
            eng->stats.stopped_by_eos = true;
            break;
        }

        gen_ids[n_gen++] = tok_id;

        size_t plen = 0u;
        const char *piece = q4_vlocr_token_piece(eng, tok_id, &plen);
        if (piece && plen > 0u) {
            if (!vl_sb_append(&full_txt, piece, plen)) {
                free(full_txt.data);
                free(gen_ids);
                return Q4_VLOCR_ERR_OOM;
            }
            if (stream_cb) {
                /* Combine any trailing incomplete UTF-8 bytes with new piece */
                const size_t comb_len = carry_len + plen;
                uint8_t stack_b[128];
                uint8_t *comb = (comb_len <= sizeof(stack_b)) ? stack_b : (uint8_t *)malloc(comb_len);
                if (!comb) {
                    free(full_txt.data);
                    free(gen_ids);
                    return Q4_VLOCR_ERR_OOM;
                }
                if (carry_len > 0u) memcpy(comb, utf8_carry, carry_len);
                memcpy(comb + carry_len, piece, plen);

                const size_t emit_len = vl_utf8_complete_prefix(comb, comb_len);
                int cb_rc = 0;
                if (emit_len > 0u) {
                    cb_rc = stream_cb(tok_id, (const char *)comb, emit_len, stream_user);
                }
                const size_t rem = comb_len - emit_len;
                if (rem <= sizeof(utf8_carry)) {
                    if (rem > 0u) memcpy(utf8_carry, comb + emit_len, rem);
                    carry_len = rem;
                } else {
                    carry_len = 0u;
                }
                if (comb != stack_b) free(comb);
                if (cb_rc != 0) {
                    eng->stats.stopped_by_cancel = true;
                    break;
                }
            }
        } else if (stream_cb) {
            if (stream_cb(tok_id, "", 0u, stream_user) != 0) {
                eng->stats.stopped_by_cancel = true;
                break;
            }
        }

        if (go.rep_guard_max_period > 0u &&
            q4_vlocr_detect_repetition_loop(gen_ids, n_gen,
                                            go.rep_guard_max_period,
                                            go.rep_guard_min_repeats)) {
            eng->stats.stopped_by_rep_guard = true;
            break;
        }

        if (step + 1u < max_new) {
            rc = q4_vlocr_decode_step(eng, tok_id, NULL);
            if (rc == Q4_VLOCR_ERR_CTX) break;
            if (rc != Q4_VLOCR_OK) {
                free(full_txt.data);
                free(gen_ids);
                return rc;
            }
        }
    }

    if (stream_cb && carry_len > 0u && !eng->stats.stopped_by_cancel) {
        (void)stream_cb(-1, (const char *)utf8_carry, carry_len, stream_user);
    }

    eng->stats.decode_ms        = (double)(q4_ocr_now_ns() - td0) * 1e-6;
    eng->stats.generated_tokens = n_gen;
    eng->stats.n_strips         = 1u;

    if (!full_txt.data) {
        full_txt.data = (char *)calloc(1u, 1u);
        if (!full_txt.data) { free(gen_ids); return Q4_VLOCR_ERR_OOM; }
    }
    out_res->text                 = full_txt.data;
    out_res->token_ids            = gen_ids;
    out_res->n_tokens             = n_gen;
    out_res->stopped_by_eos       = eng->stats.stopped_by_eos;
    out_res->stopped_by_rep_guard = eng->stats.stopped_by_rep_guard;
    out_res->stopped_by_cancel    = eng->stats.stopped_by_cancel;
    out_res->stats                = eng->stats;
    return Q4_VLOCR_OK;
}

void q4_vlocr_result_free(q4_vlocr_result_t *res) {
    if (!res) return;
    free(res->text);
    free(res->token_ids);
    memset(res, 0, sizeof(*res));
}

/* =========================================================================
 * 9. Full C11 MushafStripTiler, Anchored Uthmani Overlap Stitcher & Accounting
 * ========================================================================= */

void q4_vlocr_strip_opts_default(q4_vlocr_strip_opts_t *sopts) {
    if (!sopts) return;
    memset(sopts, 0, sizeof(*sopts));
    sopts->max_strip_height    = 0u;     /* 0 => auto Mushaf line-aware tiler */
    sopts->overlap_px          = 0u;     /* auto (manual-height fallback) */
    sopts->valley_search_px    = 48u;
    sopts->max_strips          = 8u;
    sopts->lines_per_strip     = 5u;     /* overlapping 5-line Mushaf strips */
    sopts->overlap_lines       = 1u;     /* 1-line overlap for anchored stitching */
    sopts->min_lines_to_tile   = 9u;     /* <= 8 lines single-pass if diacritic >= 24px */
    sopts->min_diacritic_px    = 24.0f;  /* single-pass minimum diacritic height */
    sopts->target_diacritic_px = 32.0f;  /* strip target (>= 30px stacked Harakat!) */
    sopts->max_deskew_deg      = 5.0f;   /* +/-5 deg small-angle deskew */
    sopts->flags               = 0u;
}

void q4_vlocr_stitch_opts_default(q4_vlocr_stitch_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->max_overlap_lines = 3u;
    opts->max_overlap_words = 34u;
    opts->min_overlap_words = 3u;
    opts->min_line_sim      = 0.62f;
    opts->min_word_sim      = 0.78f;
}

/* -------------------------------------------------------------------------
 * 9.1 Image Luminance, Histogram Percentiles & Resize Helpers
 * ------------------------------------------------------------------------- */

static inline bool vl_check_rgba_dims_ok(uint32_t w, uint32_t h) {
    return (w > 0u && h > 0u && w <= Q4_VLOCR_MAX_IMG_DIM && h <= Q4_VLOCR_MAX_IMG_DIM &&
            (uint64_t)w * (uint64_t)h <= (uint64_t)Q4_VLOCR_MAX_DECODED_PIXELS);
}

static inline void vl_rgba_to_rgb_white(const uint8_t *p, uint8_t *r, uint8_t *g, uint8_t *b) {
    const uint32_t a = p[3];
    if (a == 255u) {
        *r = p[0];
        *g = p[1];
        *b = p[2];
    } else {
        const uint32_t inv = 255u - a;
        *r = (uint8_t)((p[0] * a + 255u * inv + 127u) / 255u);
        *g = (uint8_t)((p[1] * a + 255u * inv + 127u) / 255u);
        *b = (uint8_t)((p[2] * a + 255u * inv + 127u) / 255u);
    }
}

static inline uint8_t vl_rgba_luma_u8(const uint8_t *p) {
    uint8_t r = 0u, g = 0u, b = 0u;
    vl_rgba_to_rgb_white(p, &r, &g, &b);
    return (uint8_t)((77u * (uint32_t)r + 150u * (uint32_t)g + 29u * (uint32_t)b) >> 8u);
}

static float vl_hist_percentile(const uint32_t hist[256], uint64_t total, double pct) {
    if (total == 0ULL) return 0.0f;
    if (pct <= 0.0) {
        for (uint32_t v = 0u; v < 256u; v++) {
            if (hist[v] > 0u) return (float)v;
        }
        return 0.0f;
    }
    if (pct >= 100.0) {
        for (int v = 255; v >= 0; v--) {
            if (hist[v] > 0u) return (float)v;
        }
        return 255.0f;
    }
    const double rank = (pct / 100.0) * (double)(total - 1ULL);
    const uint64_t lo_idx = (uint64_t)floor(rank);
    const uint64_t hi_idx = (lo_idx + 1ULL < total) ? (lo_idx + 1ULL) : (total - 1ULL);
    const double frac = rank - (double)lo_idx;
    uint64_t acc = 0ULL;
    uint32_t v_lo = 0u, v_hi = 0u;
    bool got_lo = false;
    for (uint32_t v = 0u; v < 256u; v++) {
        acc += (uint64_t)hist[v];
        if (!got_lo && acc > lo_idx) {
            v_lo = v;
            got_lo = true;
        }
        if (acc > hi_idx) {
            v_hi = v;
            break;
        }
    }
    return (float)((double)v_lo + ((double)v_hi - (double)v_lo) * frac);
}

static int vl_cmp_f32(const void *a, const void *b) {
    const float fa = *(const float *)a;
    const float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static float vl_median_f32_inplace(float *vals, size_t n) {
    if (!vals || n == 0u) return 0.0f;
    qsort(vals, n, sizeof(float), vl_cmp_f32);
    if ((n & 1u) != 0u) return vals[n / 2u];
    return 0.5f * (vals[n / 2u - 1u] + vals[n / 2u]);
}

static uint32_t vl_row_ink_count(const uint8_t *rgba, uint32_t width, uint32_t y) {
    const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
    uint32_t ink = 0u;
    for (uint32_t x = 0u; x < width; x++) {
        if (vl_rgba_luma_u8(row + (size_t)x * 4u) < 185u) ink++;
    }
    return ink;
}

static uint32_t vl_row_ink_count_bg(const uint8_t *rgba, uint32_t width, uint32_t y,
                                    uint32_t x0, uint32_t x1, uint32_t bg_u8) {
    const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
    const uint32_t thr = (bg_u8 > 28u) ? (bg_u8 - 28u) : 0u;
    uint32_t ink = 0u;
    for (uint32_t x = x0; x < x1; x++) {
        if ((uint32_t)vl_rgba_luma_u8(row + (size_t)x * 4u) < thr) ink++;
    }
    return ink;
}

static float vl_compute_illum_span_rgba(const uint8_t *rgba, uint32_t w, uint32_t h) {
    if (!rgba || w < 4u || h < 4u) return 0.0f;
    uint32_t qhist[4][256];
    uint64_t qcnt[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint32_t h3hist[3][256];
    uint64_t h3cnt[3] = { 0ULL, 0ULL, 0ULL };
    memset(qhist, 0, sizeof(qhist));
    memset(h3hist, 0, sizeof(h3hist));

    const uint32_t hy = h / 2u;
    const uint32_t hx = w / 2u;
    const uint32_t t1 = w / 3u;
    const uint32_t t2 = (w * 2u) / 3u;
    const uint32_t step_y = (h > 512u) ? (h / 256u) : 1u;
    const uint32_t step_x = (w > 512u) ? (w / 256u) : 1u;

    for (uint32_t y = 0u; y < h; y += step_y) {
        const uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
        const uint32_t qy = (y >= hy) ? 2u : 0u;
        for (uint32_t x = 0u; x < w; x += step_x) {
            const uint8_t g = vl_rgba_luma_u8(row + (size_t)x * 4u);
            const uint32_t qi = qy + ((x >= hx) ? 1u : 0u);
            qhist[qi][g]++;
            qcnt[qi]++;
            const uint32_t hi = (x < t1) ? 0u : ((x < t2) ? 1u : 2u);
            h3hist[hi][g]++;
            h3cnt[hi]++;
        }
    }

    float qmin = 255.0f, qmax = 0.0f;
    for (int i = 0; i < 4; i++) {
        const float p90 = vl_hist_percentile(qhist[i], qcnt[i], 90.0);
        if (p90 < qmin) qmin = p90;
        if (p90 > qmax) qmax = p90;
    }
    float hmin = 255.0f, hmax = 0.0f;
    for (int i = 0; i < 3; i++) {
        const float p90 = vl_hist_percentile(h3hist[i], h3cnt[i], 90.0);
        if (p90 < hmin) hmin = p90;
        if (p90 > hmax) hmax = p90;
    }
    const float qspan = qmax - qmin;
    const float hspan = hmax - hmin;
    return (qspan > hspan) ? qspan : hspan;
}

static int vl_resize_rgba_bicubic(const uint8_t *src_rgba, uint32_t sw, uint32_t sh,
                                  uint8_t *dst_rgba, uint32_t dw, uint32_t dh) {
    const size_t dnpix = (size_t)dw * (size_t)dh;
    uint8_t *tmp_rgb = (uint8_t *)malloc(dnpix * 3u);
    if (!tmp_rgb) return Q4_VLOCR_ERR_OOM;
    int rc = vl_rgba_to_resized_rgb(src_rgba, sw, sh, tmp_rgb, dw, dh);
    if (rc != Q4_VLOCR_OK) {
        free(tmp_rgb);
        return rc;
    }
    for (size_t i = 0u; i < dnpix; i++) {
        dst_rgba[i * 4u + 0u] = tmp_rgb[i * 3u + 0u];
        dst_rgba[i * 4u + 1u] = tmp_rgb[i * 3u + 1u];
        dst_rgba[i * 4u + 2u] = tmp_rgb[i * 3u + 2u];
        dst_rgba[i * 4u + 3u] = 255u;
    }
    free(tmp_rgb);
    return Q4_VLOCR_OK;
}

/* -------------------------------------------------------------------------
 * 9.2 Stage 1: Auto Foreground Page Crop (Dark Desk / Smartphone Borders)
 * ------------------------------------------------------------------------- */

int q4_vlocr_detect_page_crop(const uint8_t *rgba,
                              uint32_t width,
                              uint32_t height,
                              q4_vlocr_rect_t *out_box,
                              bool *out_was_cropped) {
    if (out_was_cropped) *out_was_cropped = false;
    if (out_box) {
        out_box->x0 = 0u; out_box->y0 = 0u;
        out_box->x1 = width; out_box->y1 = height;
    }
    if (!rgba || !out_box || !vl_check_rgba_dims_ok(width, height)) {
        return Q4_VLOCR_ERR_ARG;
    }
    if (width < 32u || height < 32u) {
        return Q4_VLOCR_OK;
    }

    uint32_t b_hist[256];
    uint32_t c_hist[256];
    memset(b_hist, 0, sizeof(b_hist));
    memset(c_hist, 0, sizeof(c_hist));
    uint64_t b_cnt = 0ULL, c_cnt = 0ULL;

    const uint32_t bh = (height / 8u < 12u) ? (height / 8u) : 12u;
    const uint32_t bw = (width  / 8u < 12u) ? (width  / 8u) : 12u;
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        if (y < bh || y >= height - bh) {
            for (uint32_t x = 0u; x < width; x++) {
                b_hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
                b_cnt++;
            }
        } else {
            for (uint32_t x = 0u; x < bw; x++) {
                b_hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
                b_cnt++;
            }
            for (uint32_t x = width - bw; x < width; x++) {
                b_hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
                b_cnt++;
            }
        }
    }

    const uint32_t cy0 = height / 4u, cy1 = (3u * height) / 4u;
    const uint32_t cx0 = width  / 4u, cx1 = (3u * width)  / 4u;
    for (uint32_t y = cy0; y < cy1; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        for (uint32_t x = cx0; x < cx1; x++) {
            c_hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
            c_cnt++;
        }
    }

    const float med_border = vl_hist_percentile(b_hist, b_cnt, 50.0);
    const float med_center = vl_hist_percentile(c_hist, c_cnt, 50.0);
    /* Only trigger foreground page crop when border is clearly darker than page paper */
    if (med_center - med_border < 45.0f) {
        return Q4_VLOCR_OK;
    }

    const uint8_t thresh = (uint8_t)vl_clamp_u8((int)lrintf(0.5f * (med_center + med_border)));
    uint32_t *col_bright = (uint32_t *)calloc(width, sizeof(uint32_t));
    if (!col_bright) return Q4_VLOCR_ERR_OOM;

    uint32_t ys0 = height, ys1 = 0u;
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        uint32_t rb = 0u;
        for (uint32_t x = 0u; x < width; x++) {
            if (vl_rgba_luma_u8(row + (size_t)x * 4u) > thresh) {
                rb++;
                col_bright[x]++;
            }
        }
        if ((uint64_t)rb * 100ULL > (uint64_t)width * 35ULL) {
            if (ys0 == height) ys0 = y;
            ys1 = y;
        }
    }

    uint32_t xs0 = width, xs1 = 0u;
    for (uint32_t x = 0u; x < width; x++) {
        if ((uint64_t)col_bright[x] * 100ULL > (uint64_t)height * 35ULL) {
            if (xs0 == width) xs0 = x;
            xs1 = x;
        }
    }
    free(col_bright);

    if (ys0 >= height || xs0 >= width) return Q4_VLOCR_OK;
    const uint32_t cw = xs1 - xs0 + 1u;
    const uint32_t ch = ys1 - ys0 + 1u;
    if ((uint64_t)ch * 10ULL < (uint64_t)height * 4ULL ||
        (uint64_t)cw * 10ULL < (uint64_t)width  * 4ULL) {
        return Q4_VLOCR_OK;
    }

    /* Safety cushion so outer margin letters & ornamental page corners are NEVER clipped */
    const uint32_t pad_x = (width  / 100u > 6u) ? (width  / 100u) : 6u;
    const uint32_t pad_y = (height / 100u > 6u) ? (height / 100u) : 6u;
    const uint32_t x0 = (xs0 > pad_x) ? (xs0 - pad_x) : 0u;
    const uint32_t y0 = (ys0 > pad_y) ? (ys0 - pad_y) : 0u;
    const uint32_t x1 = (xs1 + 1u + pad_x < width)  ? (xs1 + 1u + pad_x) : width;
    const uint32_t y1 = (ys1 + 1u + pad_y < height) ? (ys1 + 1u + pad_y) : height;

    if (x0 <= 2u && y0 <= 2u && x1 + 2u >= width && y1 + 2u >= height) {
        return Q4_VLOCR_OK;
    }

    out_box->x0 = x0;
    out_box->y0 = y0;
    out_box->x1 = x1;
    out_box->y1 = y1;
    if (out_was_cropped) *out_was_cropped = true;
    return Q4_VLOCR_OK;
}

/* -------------------------------------------------------------------------
 * 9.3 Stage 2: Small-Angle Deskew (+/-5 deg) via Projection-Profile Variance
 * ------------------------------------------------------------------------- */

static double vl_score_skew_points(const float *pts_x, const float *pts_y, size_t n_pts,
                                   float cx, float cy, uint32_t sh, uint32_t pad_r,
                                   float deg, float *proj) {
    memset(proj, 0, (size_t)sh * sizeof(float));
    const float rad = deg * (3.14159265358979323846f / 180.0f);
    const float c = cosf(rad);
    const float s = sinf(rad);

    for (size_t i = 0u; i < n_pts; i++) {
        const float dx = pts_x[i] - cx;
        const float dy = pts_y[i] - cy;
        const float yr = cy + dy * c - dx * s;
        const int r0 = (int)floorf(yr);
        const float frac = yr - (float)r0;
        if (r0 >= 0 && r0 < (int)sh) {
            proj[r0] += (1.0f - frac);
        }
        if (r0 + 1 >= 0 && r0 + 1 < (int)sh) {
            proj[r0 + 1] += frac;
        }
    }

    const uint32_t r_lo = (pad_r < sh / 3u) ? pad_r : (sh / 4u);
    const uint32_t r_hi = (sh > r_lo) ? (sh - r_lo) : sh;
    if (r_hi <= r_lo + 2u) return 0.0;
    const uint32_t n = r_hi - r_lo;

    double mean = 0.0;
    for (uint32_t r = r_lo; r < r_hi; r++) mean += (double)proj[r];
    mean /= (double)n;

    double var = 0.0;
    double grad = 0.0;
    for (uint32_t r = r_lo; r < r_hi; r++) {
        const double d = (double)proj[r] - mean;
        var += d * d;
        if (r + 1u < r_hi) {
            const double df = (double)proj[r + 1u] - (double)proj[r];
            grad += df * df;
        }
    }
    var  /= (double)n;
    grad /= (double)(n - 1u);
    return var + 0.5 * grad;
}

int q4_vlocr_estimate_skew_deg(const uint8_t *rgba,
                               uint32_t width,
                               uint32_t height,
                               float max_deg,
                               float *out_deg) {
    if (out_deg) *out_deg = 0.0f;
    if (!rgba || !out_deg || !vl_check_rgba_dims_ok(width, height)) {
        return Q4_VLOCR_ERR_ARG;
    }
    if (width < 64u || height < 64u) {
        return Q4_VLOCR_OK;
    }

    if (!vl_f32_isfinite(max_deg) || max_deg <= 0.0f) max_deg = 5.0f;
    if (max_deg < 0.5f) max_deg = 0.5f;
    if (max_deg > 15.0f) max_deg = 15.0f;

    /* Work strictly on inner 78% region to avoid outer ornamental borders & table edges */
    const uint32_t ix0 = (width  * 11u) / 100u;
    const uint32_t ix1 = width - ix0;
    const uint32_t iy0 = (height * 11u) / 100u;
    const uint32_t iy1 = height - iy0;
    if (ix1 <= ix0 + 16u || iy1 <= iy0 + 16u) return Q4_VLOCR_OK;

    const uint32_t sub_w = ix1 - ix0;
    const uint32_t sub_h = iy1 - iy0;
    float scale = 320.0f / (float)sub_w;
    if (scale > 1.0f) scale = 1.0f;
    if ((float)sub_h * scale > 480.0f) scale = 480.0f / (float)sub_h;
    uint32_t sw = (uint32_t)lrintf((float)sub_w * scale);
    uint32_t sh = (uint32_t)lrintf((float)sub_h * scale);
    if (sw < 32u) sw = 32u;
    if (sh < 32u) sh = 32u;

    const size_t snpix = (size_t)sw * (size_t)sh;
    uint8_t *small_g = (uint8_t *)malloc(snpix);
    if (!small_g) return Q4_VLOCR_ERR_OOM;

    uint32_t ghist[256];
    memset(ghist, 0, sizeof(ghist));
    const float sx = (float)sub_w / (float)sw;
    const float sy = (float)sub_h / (float)sh;

    for (uint32_t y = 0u; y < sh; y++) {
        const float fy = (float)iy0 + ((float)y + 0.5f) * sy - 0.5f;
        int y0 = (int)floorf(fy);
        int y1 = y0 + 1;
        const float wy = fy - (float)y0;
        if (y0 < 0) y0 = 0;
        if (y1 >= (int)height) y1 = (int)height - 1;
        const uint8_t *r0 = rgba + (size_t)y0 * (size_t)width * 4u;
        const uint8_t *r1 = rgba + (size_t)y1 * (size_t)width * 4u;
        for (uint32_t x = 0u; x < sw; x++) {
            const float fx = (float)ix0 + ((float)x + 0.5f) * sx - 0.5f;
            int x0 = (int)floorf(fx);
            int x1 = x0 + 1;
            const float wx = fx - (float)x0;
            if (x0 < 0) x0 = 0;
            if (x1 >= (int)width) x1 = (int)width - 1;
            const float g00 = (float)vl_rgba_luma_u8(r0 + (size_t)x0 * 4u);
            const float g01 = (float)vl_rgba_luma_u8(r0 + (size_t)x1 * 4u);
            const float g10 = (float)vl_rgba_luma_u8(r1 + (size_t)x0 * 4u);
            const float g11 = (float)vl_rgba_luma_u8(r1 + (size_t)x1 * 4u);
            const float gv = (g00 * (1.0f - wx) + g01 * wx) * (1.0f - wy) +
                             (g10 * (1.0f - wx) + g11 * wx) * wy;
            const uint8_t gu = vl_clamp_u8((int)lrintf(gv));
            small_g[(size_t)y * sw + x] = gu;
            ghist[gu]++;
        }
    }

    const float bg = vl_hist_percentile(ghist, (uint64_t)snpix, 88.0);
    uint32_t ihist[256];
    memset(ihist, 0, sizeof(ihist));
    uint8_t max_ink = 0u;
    for (size_t i = 0u; i < snpix; i++) {
        const float d = bg - (float)small_g[i];
        const uint8_t iv = (d > 0.0f) ? vl_clamp_u8((int)lrintf(d)) : 0u;
        small_g[i] = iv;
        ihist[iv]++;
        if (iv > max_ink) max_ink = iv;
    }
    if (max_ink <= 18u) {
        free(small_g);
        return Q4_VLOCR_OK;
    }
    /* Cap cut at 0.55 * max_ink so dense uniform-black Mushaf calligraphy (>18% coverage)
     * never has p82(ink) == max_ink and drops all ink strokes! */
    float cut = vl_hist_percentile(ihist, (uint64_t)snpix, 82.0);
    if (cut > 0.55f * (float)max_ink) cut = 0.55f * (float)max_ink;
    if (cut < 18.0f) cut = 18.0f;

    size_t n_pts = 0u;
    for (size_t i = 0u; i < snpix; i++) {
        if ((float)small_g[i] > cut) n_pts++;
    }
    if (n_pts < 32u) {
        free(small_g);
        return Q4_VLOCR_OK;
    }

    float *pts_x = (float *)malloc(n_pts * sizeof(float));
    float *pts_y = (float *)malloc(n_pts * sizeof(float));
    float *proj  = (float *)malloc((size_t)sh * sizeof(float));
    if (!pts_x || !pts_y || !proj) {
        free(small_g); free(pts_x); free(pts_y); free(proj);
        return Q4_VLOCR_ERR_OOM;
    }

    size_t pi = 0u;
    for (uint32_t y = 0u; y < sh; y++) {
        for (uint32_t x = 0u; x < sw; x++) {
            if ((float)small_g[(size_t)y * sw + x] > cut) {
                pts_x[pi] = (float)x;
                pts_y[pi] = (float)y;
                pi++;
            }
        }
    }
    free(small_g);

    const float cx = 0.5f * (float)(sw - 1u);
    const float cy = 0.5f * (float)(sh - 1u);
    const float max_rad = max_deg * (3.14159265358979323846f / 180.0f);
    const uint32_t pad_r = (uint32_t)ceilf(0.5f * (float)sw * sinf(max_rad)) + 2u;

    const double score_zero = vl_score_skew_points(pts_x, pts_y, n_pts, cx, cy, sh, pad_r, 0.0f, proj);
    float best_coarse = 0.0f;
    double best_score = score_zero;

    /* Coarse sweep: 0.5 deg steps across [-max_deg, +max_deg] */
    const int n_coarse_half = (int)floorf(max_deg * 2.0f + 0.001f);
    for (int k = -n_coarse_half; k <= n_coarse_half; k++) {
        const float deg = (float)k * 0.5f;
        const double sc = vl_score_skew_points(pts_x, pts_y, n_pts, cx, cy, sh, pad_r, deg, proj);
        if (sc > best_score) {
            best_score  = sc;
            best_coarse = deg;
        }
    }

    /* Fine sweep: 0.1 deg steps around best_coarse */
    float best_fine = best_coarse;
    for (int k = -5; k <= 5; k++) {
        const float deg = best_coarse + (float)k * 0.1f;
        if (deg < -max_deg - 1e-4f || deg > max_deg + 1e-4f) continue;
        const double sc = vl_score_skew_points(pts_x, pts_y, n_pts, cx, cy, sh, pad_r, deg, proj);
        if (sc > best_score) {
            best_score = sc;
            best_fine  = deg;
        }
    }

    free(pts_x);
    free(pts_y);
    free(proj);

    /* Ignore sub-0.35 deg jitter or insignificant gain on clean upright scans */
    if (fabsf(best_fine) < 0.35f || best_score <= score_zero * 1.03) {
        *out_deg = 0.0f;
    } else {
        *out_deg = floorf(best_fine * 100.0f + ((best_fine >= 0.0f) ? 0.5f : -0.5f)) / 100.0f;
    }
    return Q4_VLOCR_OK;
}

static void vl_rotate_rgba_deskew(const uint8_t *src, uint32_t w, uint32_t h,
                                  float deg, uint8_t *dst) {
    /* Fill exposed corners with 85th-percentile paper RGB so no black wedges appear */
    uint32_t rh[256], gh[256], bh[256];
    memset(rh, 0, sizeof(rh));
    memset(gh, 0, sizeof(gh));
    memset(bh, 0, sizeof(bh));
    const uint32_t sy = (h > 512u) ? (h / 256u) : 1u;
    const uint32_t sx = (w > 512u) ? (w / 256u) : 1u;
    uint64_t cnt = 0ULL;
    for (uint32_t y = 0u; y < h; y += sy) {
        const uint8_t *row = src + (size_t)y * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x += sx) {
            uint8_t r = 0u, g = 0u, b = 0u;
            vl_rgba_to_rgb_white(row + (size_t)x * 4u, &r, &g, &b);
            rh[r]++; gh[g]++; bh[b]++;
            cnt++;
        }
    }
    const uint8_t fill_r = vl_clamp_u8((int)lrintf(vl_hist_percentile(rh, cnt, 85.0)));
    const uint8_t fill_g = vl_clamp_u8((int)lrintf(vl_hist_percentile(gh, cnt, 85.0)));
    const uint8_t fill_b = vl_clamp_u8((int)lrintf(vl_hist_percentile(bh, cnt, 85.0)));

    const float rad = deg * (3.14159265358979323846f / 180.0f);
    const float c = cosf(rad);
    const float s = sinf(rad);
    const float cx = 0.5f * (float)(w - 1u);
    const float cy = 0.5f * (float)(h - 1u);

    for (uint32_t yd = 0u; yd < h; yd++) {
        const float dy = (float)yd - cy;
        uint8_t *drow = dst + (size_t)yd * (size_t)w * 4u;
        for (uint32_t xd = 0u; xd < w; xd++) {
            const float dx = (float)xd - cx;
            const float xs = cx + dx * c - dy * s;
            const float ys = cy + dx * s + dy * c;
            const int x0 = (int)floorf(xs);
            const int y0 = (int)floorf(ys);
            if (x0 < 0 || y0 < 0 || x0 + 1 >= (int)w || y0 + 1 >= (int)h) {
                drow[xd * 4u + 0u] = fill_r;
                drow[xd * 4u + 1u] = fill_g;
                drow[xd * 4u + 2u] = fill_b;
                drow[xd * 4u + 3u] = 255u;
                continue;
            }
            const float wx = xs - (float)x0;
            const float wy = ys - (float)y0;
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w01 = wx * (1.0f - wy);
            const float w10 = (1.0f - wx) * wy;
            const float w11 = wx * wy;
            const uint8_t *p00 = src + ((size_t)y0 * w + (size_t)x0) * 4u;
            const uint8_t *p01 = p00 + 4u;
            const uint8_t *p10 = src + ((size_t)(y0 + 1) * w + (size_t)x0) * 4u;
            const uint8_t *p11 = p10 + 4u;
            uint8_t r00, g00, b00, r01, g01, b01, r10, g10, b10, r11, g11, b11;
            vl_rgba_to_rgb_white(p00, &r00, &g00, &b00);
            vl_rgba_to_rgb_white(p01, &r01, &g01, &b01);
            vl_rgba_to_rgb_white(p10, &r10, &g10, &b10);
            vl_rgba_to_rgb_white(p11, &r11, &g11, &b11);
            drow[xd * 4u + 0u] = vl_clamp_u8((int)lrintf(w00 * r00 + w01 * r01 + w10 * r10 + w11 * r11));
            drow[xd * 4u + 1u] = vl_clamp_u8((int)lrintf(w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11));
            drow[xd * 4u + 2u] = vl_clamp_u8((int)lrintf(w00 * b00 + w01 * b01 + w10 * b10 + w11 * b11));
            drow[xd * 4u + 3u] = 255u;
        }
    }
}

/* -------------------------------------------------------------------------
 * 9.4 Stage 3: Adaptive Illumination Normalization (Diacritic-Safe!)
 * ------------------------------------------------------------------------- */

int q4_vlocr_normalize_illumination_rgba(const uint8_t *rgba,
                                         uint32_t width,
                                         uint32_t height,
                                         uint8_t *out_rgba) {
    if (!rgba || !out_rgba || !vl_check_rgba_dims_ok(width, height)) {
        return Q4_VLOCR_ERR_ARG;
    }
    if (width < 16u || height < 16u) {
        const size_t npix = (size_t)width * (size_t)height;
        for (size_t i = 0u; i < npix; i++) {
            uint8_t r = 0u, g = 0u, b = 0u;
            vl_rgba_to_rgb_white(rgba + i * 4u, &r, &g, &b);
            out_rgba[i * 4u + 0u] = r;
            out_rgba[i * 4u + 1u] = g;
            out_rgba[i * 4u + 2u] = b;
            out_rgba[i * 4u + 3u] = 255u;
        }
        return Q4_VLOCR_OK;
    }

    uint32_t sw = width / 16u;
    uint32_t sh = height / 16u;
    if (sw < 16u) sw = 16u;
    if (sw > 96u) sw = 96u;
    if (sh < 16u) sh = 16u;
    if (sh > 96u) sh = 96u;

    const size_t snpix = (size_t)sw * (size_t)sh;
    float *bg_a = (float *)calloc(snpix * 3u, sizeof(float));
    float *bg_b = (float *)calloc(snpix * 3u, sizeof(float));
    uint32_t *cnt = (uint32_t *)calloc(snpix, sizeof(uint32_t));
    if (!bg_a || !bg_b || !cnt) {
        free(bg_a); free(bg_b); free(cnt);
        return Q4_VLOCR_ERR_OOM;
    }

    /* Area-average RGB downscale onto coarse background grid */
    for (uint32_t y = 0u; y < height; y++) {
        const uint32_t dy = (uint32_t)(((uint64_t)y * (uint64_t)sh) / (uint64_t)height);
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        for (uint32_t x = 0u; x < width; x++) {
            const uint32_t dx = (uint32_t)(((uint64_t)x * (uint64_t)sw) / (uint64_t)width);
            uint8_t r = 0u, g = 0u, b = 0u;
            vl_rgba_to_rgb_white(row + (size_t)x * 4u, &r, &g, &b);
            const size_t di = (size_t)dy * sw + dx;
            bg_a[di * 3u + 0u] += (float)r;
            bg_a[di * 3u + 1u] += (float)g;
            bg_a[di * 3u + 2u] += (float)b;
            cnt[di]++;
        }
    }
    for (size_t i = 0u; i < snpix; i++) {
        if (cnt[i] > 0u) {
            const float inv = 1.0f / (float)cnt[i];
            bg_a[i * 3u + 0u] *= inv;
            bg_a[i * 3u + 1u] *= inv;
            bg_a[i * 3u + 2u] *= inv;
        }
    }
    free(cnt);

    /* 3-pass separable box filter (smooth Gaussian-equivalent local background estimate) */
    uint32_t rad = ((sw < sh) ? sw : sh) / 10u;
    if (rad < 2u) rad = 2u;
    if (rad > 5u) rad = 5u;
    const float win_inv = 1.0f / (float)(2u * rad + 1u);

    for (int pass = 0; pass < 3; pass++) {
        /* Horizontal pass: bg_a -> bg_b */
        for (uint32_t y = 0u; y < sh; y++) {
            for (uint32_t x = 0u; x < sw; x++) {
                float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                for (int k = -(int)rad; k <= (int)rad; k++) {
                    int px = (int)x + k;
                    if (px < 0) px = 0;
                    if (px >= (int)sw) px = (int)sw - 1;
                    const float *sp = bg_a + ((size_t)y * sw + (size_t)px) * 3u;
                    sr += sp[0]; sg += sp[1]; sb += sp[2];
                }
                float *dp = bg_b + ((size_t)y * sw + x) * 3u;
                dp[0] = sr * win_inv;
                dp[1] = sg * win_inv;
                dp[2] = sb * win_inv;
            }
        }
        /* Vertical pass: bg_b -> bg_a */
        for (uint32_t y = 0u; y < sh; y++) {
            for (uint32_t x = 0u; x < sw; x++) {
                float sr = 0.0f, sg = 0.0f, sb = 0.0f;
                for (int k = -(int)rad; k <= (int)rad; k++) {
                    int py = (int)y + k;
                    if (py < 0) py = 0;
                    if (py >= (int)sh) py = (int)sh - 1;
                    const float *sp = bg_b + ((size_t)py * sw + x) * 3u;
                    sr += sp[0]; sg += sp[1]; sb += sp[2];
                }
                float *dp = bg_a + ((size_t)y * sw + x) * 3u;
                dp[0] = sr * win_inv;
                dp[1] = sg * win_inv;
                dp[2] = sb * win_inv;
            }
        }
    }
    free(bg_b);

    /* Precomputed gentle contrast lift LUT for dark ink (< 210), zero binarization! */
    uint8_t ink_lut[256];
    for (int v = 0; v < 256; v++) {
        if (v < 210) {
            const float lifted = 210.0f * powf((float)v / 210.0f, 1.08f);
            ink_lut[v] = vl_clamp_u8((int)lrintf(lifted));
        } else {
            ink_lut[v] = (uint8_t)v;
        }
    }

    /* Bilinearly upsample smooth background field and divide safely */
    const float sx = (float)sw / (float)width;
    const float sy = (float)sh / (float)height;
    for (uint32_t y = 0u; y < height; y++) {
        const float fy = ((float)y + 0.5f) * sy - 0.5f;
        int y0 = (int)floorf(fy);
        int y1 = y0 + 1;
        const float wy = fy - (float)y0;
        if (y0 < 0) y0 = 0;
        if (y0 >= (int)sh) y0 = (int)sh - 1;
        if (y1 < 0) y1 = 0;
        if (y1 >= (int)sh) y1 = (int)sh - 1;

        const uint8_t *srow = rgba + (size_t)y * (size_t)width * 4u;
        uint8_t       *drow = out_rgba + (size_t)y * (size_t)width * 4u;
        for (uint32_t x = 0u; x < width; x++) {
            const float fx = ((float)x + 0.5f) * sx - 0.5f;
            int x0 = (int)floorf(fx);
            int x1 = x0 + 1;
            const float wx = fx - (float)x0;
            if (x0 < 0) x0 = 0;
            if (x0 >= (int)sw) x0 = (int)sw - 1;
            if (x1 < 0) x1 = 0;
            if (x1 >= (int)sw) x1 = (int)sw - 1;

            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w01 = wx * (1.0f - wy);
            const float w10 = (1.0f - wx) * wy;
            const float w11 = wx * wy;
            const float *p00 = bg_a + ((size_t)y0 * sw + (size_t)x0) * 3u;
            const float *p01 = bg_a + ((size_t)y0 * sw + (size_t)x1) * 3u;
            const float *p10 = bg_a + ((size_t)y1 * sw + (size_t)x0) * 3u;
            const float *p11 = bg_a + ((size_t)y1 * sw + (size_t)x1) * 3u;

            float bgr = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
            float bgg = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            float bgb = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
            if (bgr < 45.0f) bgr = 45.0f;
            if (bgg < 45.0f) bgg = 45.0f;
            if (bgb < 45.0f) bgb = 45.0f;

            uint8_t r = 0u, g = 0u, b = 0u;
            vl_rgba_to_rgb_white(srow + (size_t)x * 4u, &r, &g, &b);
            const uint8_t nr = vl_clamp_u8((int)lrintf(((float)r / bgr) * 246.0f));
            const uint8_t ng = vl_clamp_u8((int)lrintf(((float)g / bgg) * 246.0f));
            const uint8_t nb = vl_clamp_u8((int)lrintf(((float)b / bgb) * 246.0f));
            drow[x * 4u + 0u] = ink_lut[nr];
            drow[x * 4u + 1u] = ink_lut[ng];
            drow[x * 4u + 2u] = ink_lut[nb];
            drow[x * 4u + 3u] = 255u;
        }
    }

    free(bg_a);
    return Q4_VLOCR_OK;
}

/* -------------------------------------------------------------------------
 * 9.5 Stage 4 & 5: Line Detection + Diacritic-Merge Guard + Tight X Crop
 * ------------------------------------------------------------------------- */

static void vl_compute_tight_x_band(const uint8_t *rgba, uint32_t w, uint32_t h,
                                    uint32_t y0, uint32_t y1, uint32_t bg_u8,
                                    uint32_t *out_x0, uint32_t *out_x1) {
    *out_x0 = 0u;
    *out_x1 = w;
    if (!rgba || w < 48u || y1 <= y0 || y1 > h) return;

    float *col_dens = (float *)calloc(w, sizeof(float));
    if (!col_dens) return;

    const uint32_t sh = y1 - y0;
    const uint32_t thr = (bg_u8 > 28u) ? (bg_u8 - 28u) : 0u;
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x++) {
            if ((uint32_t)vl_rgba_luma_u8(row + (size_t)x * 4u) < thr) {
                col_dens[x] += 1.0f;
            }
        }
    }
    const float inv_sh = 1.0f / (float)sh;
    for (uint32_t x = 0u; x < w; x++) col_dens[x] *= inv_sh;

    /* Suppress thin outer vertical ornamental Mushaf border frames (<= max(8, w/80) px wide) */
    const uint32_t edge_lim = (w * 12u) / 100u;
    const uint32_t max_frame_w = (w / 80u > 8u) ? (w / 80u) : 8u;
    for (uint32_t x = 0u; x < w; ) {
        if (col_dens[x] > 0.78f) {
            uint32_t xe = x + 1u;
            while (xe < w && col_dens[xe] > 0.78f) xe++;
            if ((xe - x) <= max_frame_w && (xe <= edge_lim || x >= w - edge_lim)) {
                for (uint32_t k = x; k < xe; k++) col_dens[k] = 0.0f;
            }
            x = xe;
        } else {
            x++;
        }
    }

    /* Require only a small absolute ink pixel floor per column (>= 2px for strips >= 40px,
     * >= 1px for shorter bands) so wide outer Quran verse lines on asymmetric/Surah-header
     * strips are NEVER clipped while isolated 1px margin dust is still ignored. */
    const float min_col_d = ((sh >= 40u) ? 2.0f : 1.0f) * inv_sh;
    uint32_t min_x = w, max_x = 0u;
    for (uint32_t x = 0u; x < w; x++) {
        if (col_dens[x] >= min_col_d) {
            if (min_x == w) min_x = x;
            max_x = x;
        }
    }
    free(col_dens);

    if (min_x >= w || max_x < min_x) return;
    /* 2% horizontal safety margin (min 8 px) so outer Arabic letters & Maddah are NEVER clipped */
    const uint32_t pad_x = (w / 50u > 8u) ? (w / 50u) : 8u;
    const uint32_t cx0 = (min_x > pad_x) ? (min_x - pad_x) : 0u;
    const uint32_t cx1 = (max_x + 1u + pad_x < w) ? (max_x + 1u + pad_x) : w;
    const uint32_t min_cw = (w / 4u > 32u) ? (w / 4u) : 32u;
    if (cx1 > cx0 && (cx1 - cx0) >= min_cw) {
        *out_x0 = cx0;
        *out_x1 = cx1;
    }
}

int q4_vlocr_detect_mushaf_lines(const uint8_t *rgba,
                                 uint32_t width,
                                 uint32_t height,
                                 q4_vlocr_line_band_t *out_lines,
                                 uint32_t max_lines,
                                 uint32_t *out_n_lines,
                                 uint32_t *out_satellites_merged,
                                 float *out_median_height,
                                 float *out_median_pitch) {
    if (out_n_lines) *out_n_lines = 0u;
    if (out_satellites_merged) *out_satellites_merged = 0u;
    if (out_median_height) *out_median_height = 0.0f;
    if (out_median_pitch) *out_median_pitch = 0.0f;
    if (!rgba || !out_lines || max_lines == 0u || !out_n_lines ||
        !vl_check_rgba_dims_ok(width, height)) {
        return Q4_VLOCR_ERR_ARG;
    }

    if (width < 16u || height < 16u) {
        out_lines[0].y0 = 0u; out_lines[0].y1 = height;
        out_lines[0].x0 = 0u; out_lines[0].x1 = width;
        out_lines[0].merged_satellites = 0u;
        *out_n_lines = 1u;
        if (out_median_height) *out_median_height = (float)height;
        if (out_median_pitch)  *out_median_pitch  = (float)height;
        return Q4_VLOCR_OK;
    }

    const uint32_t ix0 = width / 10u;
    const uint32_t ix1 = (width > ix0 * 2u) ? (width - ix0) : width;
    const uint32_t iw  = ix1 - ix0;

    /* 88th-percentile paper background on inner 80% width */
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    uint64_t hcnt = 0ULL;
    const uint32_t step_y = (height > 1024u) ? 2u : 1u;
    const uint32_t step_x = (iw > 1024u) ? 2u : 1u;
    for (uint32_t y = 0u; y < height; y += step_y) {
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        for (uint32_t x = ix0; x < ix1; x += step_x) {
            hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
            hcnt++;
        }
    }
    const uint32_t bg_u8 = (uint32_t)vl_clamp_u8((int)lrintf(vl_hist_percentile(hist, hcnt, 88.0)));
    const uint32_t ink_thr = (bg_u8 > 28u) ? (bg_u8 - 28u) : 0u;

    float *row_dens = (float *)calloc(height, sizeof(float));
    float *smooth   = (float *)calloc(height, sizeof(float));
    float *nz_vals  = (float *)malloc((size_t)height * sizeof(float));
    if (!row_dens || !smooth || !nz_vals) {
        free(row_dens); free(smooth); free(nz_vals);
        return Q4_VLOCR_ERR_OOM;
    }

    const float inv_iw = 1.0f / (float)iw;
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *row = rgba + (size_t)y * (size_t)width * 4u;
        uint32_t ic = 0u;
        for (uint32_t x = ix0; x < ix1; x++) {
            if ((uint32_t)vl_rgba_luma_u8(row + (size_t)x * 4u) < ink_thr) ic++;
        }
        row_dens[y] = (float)ic * inv_iw;
    }

    /* Suppress ONLY isolated thin horizontal decorative border rules (<= clamp(h/120, 6..16) px
     * surrounded by blank paper above & below) so dense Arabic baselines are NEVER split! */
    uint32_t max_rule_h = height / 120u;
    if (max_rule_h < 6u) max_rule_h = 6u;
    if (max_rule_h > 16u) max_rule_h = 16u;
    for (uint32_t y = 0u; y < height; ) {
        if (row_dens[y] > 0.85f) {
            uint32_t ye = y + 1u;
            while (ye < height && row_dens[ye] > 0.85f) ye++;
            const bool blank_above = (y <= 2u || row_dens[y - 2u] < 0.05f);
            const bool blank_below = (ye + 1u >= height || row_dens[ye + 1u] < 0.05f);
            if ((ye - y) <= max_rule_h && blank_above && blank_below) {
                for (uint32_t k = y; k < ye; k++) row_dens[k] = 0.0f;
            }
            y = ye;
        } else {
            y++;
        }
    }

    /* Light vertical smoothing (scaled with page height; small enough not to bridge real line valleys) */
    uint32_t r_sm = height / 600u;
    if (r_sm < 1u) r_sm = 1u;
    if (r_sm > 2u) r_sm = 2u;
    size_t n_nz = 0u;
    for (uint32_t y = 0u; y < height; y++) {
        const uint32_t lo = (y > r_sm) ? (y - r_sm) : 0u;
        const uint32_t hi = (y + r_sm + 1u < height) ? (y + r_sm + 1u) : height;
        float acc = 0.0f;
        for (uint32_t k = lo; k < hi; k++) acc += row_dens[k];
        const float sv = acc / (float)(hi - lo);
        smooth[y] = sv;
        if (sv > 0.003f) nz_vals[n_nz++] = sv;
    }
    free(row_dens);

    if (n_nz == 0u) {
        free(smooth); free(nz_vals);
        out_lines[0].y0 = 0u; out_lines[0].y1 = height;
        out_lines[0].x0 = 0u; out_lines[0].x1 = width;
        out_lines[0].merged_satellites = 0u;
        *out_n_lines = 1u;
        if (out_median_height) *out_median_height = (float)height;
        if (out_median_pitch)  *out_median_pitch  = (float)height;
        return Q4_VLOCR_OK;
    }

    qsort(nz_vals, n_nz, sizeof(float), vl_cmp_f32);
    const size_t p18_idx = (size_t)((double)(n_nz - 1u) * 0.18);
    float thr = nz_vals[p18_idx] * 0.55f;
    if (thr < 0.0045f) thr = 0.0045f;
    if (thr > 0.1200f) thr = 0.1200f;
    free(nz_vals);

    typedef struct vl_raw_band {
        uint32_t y0;
        uint32_t y1;
        uint32_t orig_y0;
        uint32_t orig_y1;
        uint32_t merged_sat;
        bool     alive;
        bool     is_sat;
    } vl_raw_band_t;

    const uint32_t k_max_raw = 256u;
    vl_raw_band_t *raw = (vl_raw_band_t *)calloc(k_max_raw, sizeof(vl_raw_band_t));
    if (!raw) {
        free(smooth);
        return Q4_VLOCR_ERR_OOM;
    }

    const uint32_t min_raw_h = (height / 500u > 2u) ? (height / 500u) : 2u;
    uint32_t n_raw = 0u;
    bool in_b = false;
    uint32_t b_start = 0u;
    for (uint32_t y = 0u; y < height; y++) {
        if (smooth[y] >= thr && !in_b) {
            in_b = true;
            b_start = y;
        } else if (smooth[y] < thr && in_b) {
            in_b = false;
            if (y - b_start >= min_raw_h && n_raw < k_max_raw) {
                raw[n_raw].y0      = b_start;
                raw[n_raw].y1      = y;
                raw[n_raw].orig_y0 = b_start;
                raw[n_raw].orig_y1 = y;
                raw[n_raw].alive   = true;
                n_raw++;
            }
        }
    }
    if (in_b && height - b_start >= min_raw_h && n_raw < k_max_raw) {
        raw[n_raw].y0      = b_start;
        raw[n_raw].y1      = height;
        raw[n_raw].orig_y0 = b_start;
        raw[n_raw].orig_y1 = height;
        raw[n_raw].alive   = true;
        n_raw++;
    }
    free(smooth);

    if (n_raw == 0u) {
        free(raw);
        out_lines[0].y0 = 0u; out_lines[0].y1 = height;
        out_lines[0].x0 = 0u; out_lines[0].x1 = width;
        out_lines[0].merged_satellites = 0u;
        *out_n_lines = 1u;
        if (out_median_height) *out_median_height = (float)height;
        if (out_median_pitch)  *out_median_pitch  = (float)height;
        return Q4_VLOCR_OK;
    }

    /* Filter isolated outer-frame border slivers in extreme top/bottom 2% margin ONLY
     * when detached from interior text bands (preserving stacked Waqf marks on Line 0!). */
    const uint32_t top_m = (height * 2u) / 100u;
    const uint32_t bot_m = height - top_m;
    const uint32_t max_sliver = (height / 50u > 8u) ? (height / 50u) : 8u;
    uint32_t n_interior = 0u;
    for (uint32_t i = 0u; i < n_raw; i++) {
        const uint32_t bh = raw[i].y1 - raw[i].y0;
        if (!((raw[i].y1 <= top_m || raw[i].y0 >= bot_m) && bh <= max_sliver)) {
            n_interior++;
        }
    }
    if (n_interior > 0u) {
        const uint32_t near_gap = (height / 120u > 10u) ? (height / 120u) : 10u;
        for (uint32_t i = 0u; i < n_raw; i++) {
            const uint32_t bh = raw[i].y1 - raw[i].y0;
            if ((raw[i].y1 <= top_m || raw[i].y0 >= bot_m) && bh <= max_sliver) {
                bool near_neighbor = false;
                if (i + 1u < n_raw && raw[i + 1u].y0 <= raw[i].y1 + near_gap) near_neighbor = true;
                if (i > 0u && raw[i].y0 <= raw[i - 1u].y1 + near_gap) near_neighbor = true;
                if (!near_neighbor) raw[i].alive = false;
            }
        }
    }

    /* Estimate physical median_line_height from substantive bands (>= 0.35 * max_band_height)
     * so floating Tashkeel/Shadda/Dagger-Alif/Waqf satellite rows never bias the median! */
    uint32_t max_bh = 0u;
    for (uint32_t i = 0u; i < n_raw; i++) {
        if (!raw[i].alive) continue;
        const uint32_t bh = raw[i].y1 - raw[i].y0;
        if (bh > max_bh) max_bh = bh;
    }
    float heights_tmp[256];
    size_t n_sub = 0u;
    const uint32_t sub_floor = ((uint32_t)((float)max_bh * 0.35f) > 4u)
                             ? (uint32_t)((float)max_bh * 0.35f) : 4u;
    for (uint32_t i = 0u; i < n_raw; i++) {
        if (!raw[i].alive) continue;
        const uint32_t bh = raw[i].y1 - raw[i].y0;
        if (bh >= sub_floor) heights_tmp[n_sub++] = (float)bh;
    }
    if (n_sub == 0u) {
        for (uint32_t i = 0u; i < n_raw; i++) {
            if (raw[i].alive) heights_tmp[n_sub++] = (float)(raw[i].y1 - raw[i].y0);
        }
    }
    const float med_h_init = vl_median_f32_inplace(heights_tmp, n_sub);

    /* Physical Line-Height Diacritic-Merge Guard:
     * Mark every tiny satellite band (height < 0.45 * median_line_height) and merge it
     * into its closest parent Arabic text line so strip cuts NEVER slice across Harakat/Waqf! */
    uint32_t n_parents = 0u;
    for (uint32_t i = 0u; i < n_raw; i++) {
        if (!raw[i].alive) continue;
        const float bh = (float)(raw[i].y1 - raw[i].y0);
        if (bh < 0.45f * med_h_init) {
            raw[i].is_sat = true;
        } else {
            raw[i].is_sat = false;
            n_parents++;
        }
    }

    uint32_t total_sat_merged = 0u;
    if (n_parents > 0u) {
        const uint32_t max_reach = ((uint32_t)(med_h_init * 0.95f) > 12u)
                                 ? (uint32_t)(med_h_init * 0.95f) : 12u;
        const uint32_t min_detached_h = ((uint32_t)(med_h_init * 0.20f) > 8u)
                                      ? (uint32_t)(med_h_init * 0.20f) : 8u;

        /* Pass A (order-independent): Promote detached substantial smaller-font Quran lines
         * (e.g. 20px Basmalah / Surah title / short verse separated by > max_reach from
         * taller vocalized lines) back to independent parent lines so they are NEVER deleted
         * AND any floating Harakat attached to them can merge cleanly in Pass B! */
        bool promote[256];
        memset(promote, 0, sizeof(promote));
        for (uint32_t i = 0u; i < n_raw; i++) {
            if (!raw[i].alive || !raw[i].is_sat) continue;
            const uint32_t bh = raw[i].orig_y1 - raw[i].orig_y0;
            if (bh < min_detached_h) continue;
            int prev_p = -1;
            for (int p = (int)i - 1; p >= 0; p--) {
                if (raw[p].alive && !raw[p].is_sat) { prev_p = p; break; }
            }
            int next_p = -1;
            for (uint32_t p = i + 1u; p < n_raw; p++) {
                if (raw[p].alive && !raw[p].is_sat) { next_p = (int)p; break; }
            }
            const uint32_t gap_prev = (prev_p >= 0)
                                    ? ((raw[i].orig_y0 >= raw[prev_p].orig_y1)
                                       ? (raw[i].orig_y0 - raw[prev_p].orig_y1) : 0u)
                                    : UINT32_MAX;
            const uint32_t gap_next = (next_p >= 0)
                                    ? ((raw[next_p].orig_y0 >= raw[i].orig_y1)
                                       ? (raw[next_p].orig_y0 - raw[i].orig_y1) : 0u)
                                    : UINT32_MAX;
            const uint32_t best_gap = (gap_prev < gap_next) ? gap_prev : gap_next;
            if (best_gap > max_reach) {
                promote[i] = true;
            }
        }
        for (uint32_t i = 0u; i < n_raw; i++) {
            if (promote[i]) raw[i].is_sat = false;
        }

        /* Pass B: Merge genuine nearby floating diacritic satellites into their nearest
         * parent line (measuring gaps strictly against unmutated original parent bounds
         * so stacked Waqf + Shadda/Fatha satellites never invert!). */
        for (uint32_t i = 0u; i < n_raw; i++) {
            if (!raw[i].alive || !raw[i].is_sat) continue;
            int prev_p = -1;
            for (int p = (int)i - 1; p >= 0; p--) {
                if (raw[p].alive && !raw[p].is_sat) { prev_p = p; break; }
            }
            int next_p = -1;
            for (uint32_t p = i + 1u; p < n_raw; p++) {
                if (raw[p].alive && !raw[p].is_sat) { next_p = (int)p; break; }
            }
            const uint32_t gap_prev = (prev_p >= 0)
                                    ? ((raw[i].orig_y0 >= raw[prev_p].orig_y1)
                                       ? (raw[i].orig_y0 - raw[prev_p].orig_y1) : 0u)
                                    : UINT32_MAX;
            const uint32_t gap_next = (next_p >= 0)
                                    ? ((raw[next_p].orig_y0 >= raw[i].orig_y1)
                                       ? (raw[next_p].orig_y0 - raw[i].orig_y1) : 0u)
                                    : UINT32_MAX;
            const uint32_t best_gap = (gap_prev < gap_next) ? gap_prev : gap_next;
            if (best_gap <= max_reach) {
                if (gap_prev <= gap_next && prev_p >= 0) {
                    if (raw[i].orig_y1 > raw[prev_p].y1) raw[prev_p].y1 = raw[i].orig_y1;
                    raw[prev_p].merged_sat++;
                } else if (next_p >= 0) {
                    if (raw[i].orig_y0 < raw[next_p].y0) raw[next_p].y0 = raw[i].orig_y0;
                    raw[next_p].merged_sat++;
                }
                total_sat_merged++;
            }
            raw[i].alive = false;
        }
    }

    /* Compact surviving lines & fuse any tiny residual intra-line micro-gaps */
    uint32_t n_final = 0u;
    const uint32_t micro_gap = ((uint32_t)(med_h_init * 0.12f) > 3u)
                             ? (uint32_t)(med_h_init * 0.12f) : 3u;
    const uint32_t max_fused_h = (uint32_t)(med_h_init * 1.85f) + 4u;
    for (uint32_t i = 0u; i < n_raw; i++) {
        if (!raw[i].alive) continue;
        if (n_final > 0u) {
            vl_raw_band_t *prev = &raw[n_final - 1u];
            if (raw[i].y0 <= prev->y1 + micro_gap && (raw[i].y1 - prev->y0) <= max_fused_h) {
                if (raw[i].y1 > prev->y1) prev->y1 = raw[i].y1;
                prev->merged_sat += raw[i].merged_sat;
                continue;
            }
        }
        raw[n_final++] = raw[i];
    }

    if (n_final == 0u) {
        free(raw);
        out_lines[0].y0 = 0u; out_lines[0].y1 = height;
        out_lines[0].x0 = 0u; out_lines[0].x1 = width;
        out_lines[0].merged_satellites = 0u;
        *out_n_lines = 1u;
        if (out_median_height) *out_median_height = (float)height;
        if (out_median_pitch)  *out_median_pitch  = (float)height;
        return Q4_VLOCR_OK;
    }

    /* Compute final median height & median inter-line pitch */
    float final_h[256];
    float pitches[256];
    for (uint32_t i = 0u; i < n_final; i++) {
        final_h[i] = (float)(raw[i].y1 - raw[i].y0);
    }
    const float med_h = vl_median_f32_inplace(final_h, n_final);
    float med_pitch = (float)height / (float)n_final;
    if (n_final >= 2u) {
        for (uint32_t i = 0u; i + 1u < n_final; i++) {
            const float c0 = 0.5f * (float)(raw[i].y0 + raw[i].y1);
            const float c1 = 0.5f * (float)(raw[i + 1u].y0 + raw[i + 1u].y1);
            pitches[i] = (c1 > c0) ? (c1 - c0) : 1.0f;
        }
        med_pitch = vl_median_f32_inplace(pitches, n_final - 1u);
    }

    const uint32_t emit_n = (n_final < max_lines) ? n_final : max_lines;
    for (uint32_t i = 0u; i < emit_n; i++) {
        out_lines[i].y0                = raw[i].y0;
        out_lines[i].y1                = raw[i].y1;
        out_lines[i].merged_satellites = raw[i].merged_sat;
        vl_compute_tight_x_band(rgba, width, height, raw[i].y0, raw[i].y1, bg_u8,
                                &out_lines[i].x0, &out_lines[i].x1);
    }

    free(raw);
    *out_n_lines = emit_n;
    if (out_satellites_merged) *out_satellites_merged = total_sat_merged;
    if (out_median_height)     *out_median_height     = med_h;
    if (out_median_pitch)      *out_median_pitch      = med_pitch;
    return Q4_VLOCR_OK;
}

static uint32_t vl_pick_valley_row(const uint8_t *rgba, uint32_t width, uint32_t bg_u8,
                                   uint32_t v_lo, uint32_t v_hi, uint32_t pref_y,
                                   uint32_t *out_ink) {
    const uint32_t ix0 = width / 10u;
    const uint32_t ix1 = (width > ix0 * 2u) ? (width - ix0) : width;
    if (v_lo >= v_hi) {
        const uint32_t ink = vl_row_ink_count_bg(rgba, width, v_lo, ix0, ix1, bg_u8);
        if (out_ink) *out_ink = ink;
        return v_lo;
    }
    uint32_t best_y   = pref_y;
    uint32_t best_ink = UINT32_MAX;
    for (uint32_t y = v_lo; y <= v_hi; y++) {
        const uint32_t ink = vl_row_ink_count_bg(rgba, width, y, ix0, ix1, bg_u8);
        const uint32_t d_cur  = (y >= pref_y) ? (y - pref_y) : (pref_y - y);
        const uint32_t d_best = (best_y >= pref_y) ? (best_y - pref_y) : (pref_y - best_y);
        if (ink < best_ink || (ink == best_ink && d_cur < d_best)) {
            best_ink = ink;
            best_y   = y;
        }
    }
    if (best_ink == UINT32_MAX) best_ink = 0u;
    if (out_ink) *out_ink = best_ink;
    return best_y;
}

static uint32_t vl_estimate_bg_u8(const uint8_t *rgba, uint32_t w, uint32_t h) {
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    uint64_t cnt = 0ULL;
    const uint32_t sy = (h > 512u) ? (h / 256u) : 1u;
    const uint32_t sx = (w > 512u) ? (w / 256u) : 1u;
    for (uint32_t y = 0u; y < h; y += sy) {
        const uint8_t *row = rgba + (size_t)y * (size_t)w * 4u;
        for (uint32_t x = 0u; x < w; x += sx) {
            hist[vl_rgba_luma_u8(row + (size_t)x * 4u)]++;
            cnt++;
        }
    }
    return (uint32_t)vl_clamp_u8((int)lrintf(vl_hist_percentile(hist, cnt, 88.0)));
}

/* -------------------------------------------------------------------------
 * 9.6 Stage 6: End-to-End MushafStripTiler Preprocessor & Strip Planner
 * ------------------------------------------------------------------------- */

void q4_vlocr_mushaf_plan_free(q4_vlocr_mushaf_plan_t *plan) {
    if (!plan) return;
    if (plan->strips) {
        for (uint32_t i = 0u; i < plan->n_strips; i++) {
            free(plan->strips[i].rgba);
        }
        free(plan->strips);
    }
    free(plan->lines);
    free(plan->cleaned_rgba);
    memset(plan, 0, sizeof(*plan));
}

static int vl_plan_mushaf_strips_on_cleaned(const uint8_t *rgba,
                                            uint32_t w,
                                            uint32_t h,
                                            uint32_t full_max_px,
                                            uint32_t strip_max_px,
                                            const q4_vlocr_strip_opts_t *so,
                                            const q4_vlocr_line_band_t *lines,
                                            uint32_t n_lines,
                                            float med_pitch,
                                            q4_vlocr_strip_t *out_strips,
                                            uint32_t cap_strips,
                                            uint32_t *out_n_strips,
                                            float *out_proj_full_diac,
                                            bool *out_triggered_tile) {
    const uint32_t eff_full_px  = (full_max_px  > 0u) ? full_max_px  : 1048576u;
    const uint32_t eff_strip_px = (strip_max_px > 0u) ? strip_max_px : ((eff_full_px >= 786432u) ? 786432u : eff_full_px);
    const uint32_t bg_u8 = vl_estimate_bg_u8(rgba, w, h);

    uint32_t full_rw = w, full_rh = h;
    if (q4_vlocr_smart_resize(w, h, 32u, 65536u, eff_full_px, &full_rw, &full_rh) != Q4_VLOCR_OK) {
        full_rw = w; full_rh = h;
    }
    const float scale_full = (float)full_rh / (float)((h > 0u) ? h : 1u);
    const float proj_line_full = med_pitch * scale_full;
    const float proj_diac_full = proj_line_full * 0.32f;
    if (out_proj_full_diac) *out_proj_full_diac = proj_diac_full;

    const uint32_t min_lines_tile = (so->min_lines_to_tile > 0u) ? so->min_lines_to_tile : 9u;
    float min_diac_px = (vl_f32_isfinite(so->min_diacritic_px) && so->min_diacritic_px > 0.0f)
                      ? so->min_diacritic_px : 24.0f;
    if (min_diac_px < 8.0f) min_diac_px = 8.0f;
    if (min_diac_px > 128.0f) min_diac_px = 128.0f;
    uint32_t lps = (so->lines_per_strip >= 2u) ? so->lines_per_strip : 5u;
    uint32_t ov_lines = (so->overlap_lines == Q4_VLOCR_OVERLAP_NONE) ? 0u
                      : ((so->overlap_lines > 0u) ? so->overlap_lines : 1u);
    if (ov_lines >= lps) ov_lines = lps - 1u;

    const bool force_tile = ((so->flags & Q4_VLOCR_TILER_FORCE_TILE) != 0u);
    bool need_tile = force_tile || (n_lines >= min_lines_tile) || (proj_diac_full < min_diac_px);
    if (n_lines < lps + 1u && !force_tile) need_tile = false;
    if (cap_strips <= 1u || n_lines <= 1u) need_tile = false;

    /* When caller forces tiling on a short multi-line page (2 <= n_lines <= lps), shrink lps
     * so we genuinely split into >= 2 strips rather than emitting 1 strip with triggered_tiling=true! */
    if (need_tile && force_tile && n_lines <= lps && cap_strips >= 2u) {
        lps = (n_lines == 2u) ? 1u : ((n_lines + 2u) / 2u);
        if (lps >= n_lines) lps = n_lines - 1u;
        if (lps < 1u) lps = 1u;
        if (ov_lines >= lps) ov_lines = (lps > 1u) ? (lps - 1u) : 0u;
    }

    const bool do_tight_x = ((so->flags & Q4_VLOCR_TILER_NO_TIGHT_X_CROP) == 0u);
    float target_diac = (vl_f32_isfinite(so->target_diacritic_px) && so->target_diacritic_px > 0.0f)
                      ? so->target_diacritic_px : 32.0f;
    if (target_diac < 12.0f) target_diac = 12.0f;
    if (target_diac > 128.0f) target_diac = 128.0f;
    const float target_line_h = target_diac / 0.32f;

    if (!need_tile) {
        uint32_t sx0 = 0u, sx1 = w;
        if (do_tight_x) {
            const uint32_t bx_y0 = (n_lines > 0u) ? lines[0].y0 : 0u;
            const uint32_t bx_y1 = (n_lines > 0u && lines[n_lines - 1u].y1 > bx_y0)
                                 ? lines[n_lines - 1u].y1 : h;
            vl_compute_tight_x_band(rgba, w, h, bx_y0, bx_y1, bg_u8, &sx0, &sx1);
            /* Union with per-line tight bounds so a single wide verse line is NEVER clipped */
            for (uint32_t k = 0u; k < n_lines; k++) {
                if (lines[k].x1 > lines[k].x0) {
                    if (lines[k].x0 < sx0) sx0 = lines[k].x0;
                    if (lines[k].x1 > sx1) sx1 = lines[k].x1;
                }
            }
            if (sx1 > w) sx1 = w;
        }
        const uint32_t cw = sx1 - sx0;
        uint32_t rw = cw, rh = h;
        if (q4_vlocr_smart_resize(cw, h, 32u, 65536u, eff_full_px, &rw, &rh) != Q4_VLOCR_OK) {
            rw = cw; rh = h;
        }
        const float sc = (float)rh / (float)((h > 0u) ? h : 1u);
        memset(&out_strips[0], 0, sizeof(out_strips[0]));
        out_strips[0].x0               = sx0;
        out_strips[0].x1               = sx1;
        out_strips[0].y0               = 0u;
        out_strips[0].y1               = h;
        out_strips[0].valley_ink       = 0u;
        out_strips[0].line_start       = 0u;
        out_strips[0].line_end         = n_lines;
        out_strips[0].est_diacritic_px = med_pitch * sc * 0.32f;
        *out_n_strips = 1u;
        if (out_triggered_tile) *out_triggered_tile = false;
        return Q4_VLOCR_OK;
    }

    /* If a wide page at 5 lines/strip would drop below 30px diacritics under strip_max_px,
     * adapt lines_per_strip down (4 or 3) when cap_strips allows so min_diacritic_px >= 30px! */
    if (eff_strip_px >= 262144u && lps > 3u) {
        uint32_t gx0 = 0u, gx1 = w;
        if (do_tight_x) vl_compute_tight_x_band(rgba, w, h, 0u, h, bg_u8, &gx0, &gx1);
        const uint32_t cw_est = (gx1 > gx0) ? (gx1 - gx0) : w;
        while (lps > 3u) {
            const uint32_t est_ch = (uint32_t)lrintf(med_pitch * ((float)lps + 0.4f));
            const uint32_t ch_cl = (est_ch < h) ? ((est_ch > 32u) ? est_ch : 32u) : h;
            const float ds = (target_line_h / ((med_pitch > 1.0f) ? med_pitch : 1.0f));
            const float sc_up = (ds > 1.0f) ? ds : 1.0f;
            uint32_t tw = (uint32_t)lrintf((float)cw_est * sc_up);
            uint32_t th = (uint32_t)lrintf((float)ch_cl  * sc_up);
            if (tw > Q4_VLOCR_MAX_IMG_DIM) tw = Q4_VLOCR_MAX_IMG_DIM;
            if (th > Q4_VLOCR_MAX_IMG_DIM) th = Q4_VLOCR_MAX_IMG_DIM;
            uint32_t rw = tw, rh = th;
            (void)q4_vlocr_smart_resize(tw, th, 32u, 65536u, eff_strip_px, &rw, &rh);
            const float est_diac = med_pitch * ((float)rh / (float)ch_cl) * 0.32f;
            if (est_diac >= 30.0f) break;
            const uint32_t next_lps = lps - 1u;
            const uint32_t next_ov  = (ov_lines < next_lps) ? ov_lines : (next_lps - 1u);
            const uint32_t next_step = (next_lps > next_ov) ? (next_lps - next_ov) : 1u;
            const uint32_t est_cnt = (n_lines + next_step - 1u) / next_step;
            if (est_cnt > cap_strips) break;
            lps = next_lps;
            ov_lines = next_ov;
        }
    }

    const uint32_t step = (lps > ov_lines) ? (lps - ov_lines) : 1u;
    uint32_t n_out = 0u;
    uint32_t li = 0u;
    while (li < n_lines && n_out < cap_strips) {
        uint32_t lj = li + lps;
        if (lj > n_lines || n_out + 1u == cap_strips) lj = n_lines;

        uint32_t sy0 = 0u;
        if (li == 0u) {
            /* Trim excess blank top margin only when it exceeds 0.65 * med_pitch,
             * preserving >= 0.45 * med_pitch headroom above line 0 for tall Waqf / headers! */
            const uint32_t pad_top = (uint32_t)lrintf(med_pitch * 0.45f);
            if (lines[0].y0 > (uint32_t)lrintf(med_pitch * 0.65f)) {
                sy0 = (lines[0].y0 > pad_top) ? (lines[0].y0 - pad_top) : 0u;
            }
        } else {
            const uint32_t v_lo = lines[li - 1u].y1;
            const uint32_t v_hi = (lines[li].y0 > 0u) ? (lines[li].y0 - 1u) : 0u;
            if (v_lo <= v_hi) {
                const uint32_t gap = v_hi - v_lo;
                /* Bias slightly upward into valley to give extra headroom to tall Waqf marks */
                const uint32_t pref = v_lo + (uint32_t)lrintf((float)gap * 0.35f);
                sy0 = vl_pick_valley_row(rgba, w, bg_u8, v_lo, v_hi, pref, NULL);
            } else {
                sy0 = lines[li].y0;
            }
        }

        uint32_t sy1 = h;
        uint32_t v_ink = 0u;
        if (lj >= n_lines) {
            const uint32_t pad_bot = (uint32_t)lrintf(med_pitch * 0.45f);
            const uint32_t bot_gap = (h > lines[n_lines - 1u].y1) ? (h - lines[n_lines - 1u].y1) : 0u;
            if (bot_gap > (uint32_t)lrintf(med_pitch * 0.65f)) {
                sy1 = (lines[n_lines - 1u].y1 + pad_bot < h) ? (lines[n_lines - 1u].y1 + pad_bot) : h;
            }
        } else {
            const uint32_t v_lo = lines[lj - 1u].y1;
            const uint32_t v_hi = (lines[lj].y0 > 0u) ? (lines[lj].y0 - 1u) : 0u;
            if (v_lo <= v_hi) {
                const uint32_t gap = v_hi - v_lo;
                /* Bias slightly downward into valley to protect deep Kasra & descenders */
                const uint32_t pref = v_lo + (uint32_t)lrintf((float)gap * 0.65f);
                sy1 = vl_pick_valley_row(rgba, w, bg_u8, v_lo, v_hi, pref, &v_ink);
                if (sy1 < h) sy1 += 1u;
            } else {
                sy1 = lines[lj - 1u].y1;
                v_ink = vl_row_ink_count_bg(rgba, w, (sy1 > 0u) ? (sy1 - 1u) : 0u,
                                            w / 10u, w - w / 10u, bg_u8);
            }
        }

        if (sy1 <= sy0) sy1 = (sy0 + 32u <= h) ? (sy0 + 32u) : h;
        uint32_t sx0 = 0u, sx1 = w;
        if (do_tight_x) {
            const uint32_t bx_y0 = lines[li].y0;
            const uint32_t bx_y1 = (lines[lj - 1u].y1 > bx_y0) ? lines[lj - 1u].y1 : sy1;
            vl_compute_tight_x_band(rgba, w, h, bx_y0, bx_y1, bg_u8, &sx0, &sx1);
            /* Union with per-line tight bounds over [li .. lj) so wide outer verse lines
             * below centered Surah headers / Basmalah are NEVER horizontally clipped! */
            for (uint32_t k = li; k < lj; k++) {
                if (lines[k].x1 > lines[k].x0) {
                    if (lines[k].x0 < sx0) sx0 = lines[k].x0;
                    if (lines[k].x1 > sx1) sx1 = lines[k].x1;
                }
            }
            if (sx1 > w) sx1 = w;
        }

        const uint32_t cw = sx1 - sx0;
        const uint32_t ch = sy1 - sy0;
        const float ds = target_line_h / ((med_pitch > 1.0f) ? med_pitch : 1.0f);
        const float sc_up = (ds > 1.0f) ? ((ds > 4.0f) ? 4.0f : ds) : 1.0f;
        uint32_t tw = (uint32_t)lrintf((float)cw * sc_up);
        uint32_t th = (uint32_t)lrintf((float)ch * sc_up);
        if (tw < 32u) tw = 32u;
        if (th < 32u) th = 32u;
        if (tw > Q4_VLOCR_MAX_IMG_DIM) tw = Q4_VLOCR_MAX_IMG_DIM;
        if (th > Q4_VLOCR_MAX_IMG_DIM) th = Q4_VLOCR_MAX_IMG_DIM;
        uint32_t rw = cw, rh = ch;
        if (eff_strip_px >= 65536u &&
            q4_vlocr_smart_resize(tw, th, 32u, 65536u, eff_strip_px, &rw, &rh) != Q4_VLOCR_OK) {
            rw = cw; rh = ch;
        }
        const float est_diac = med_pitch * ((float)rh / (float)((ch > 0u) ? ch : 1u)) * 0.32f;

        memset(&out_strips[n_out], 0, sizeof(out_strips[n_out]));
        out_strips[n_out].x0               = sx0;
        out_strips[n_out].x1               = sx1;
        out_strips[n_out].y0               = sy0;
        out_strips[n_out].y1               = sy1;
        out_strips[n_out].valley_ink       = v_ink;
        out_strips[n_out].line_start       = li;
        out_strips[n_out].line_end         = lj;
        out_strips[n_out].est_diacritic_px = est_diac;
        n_out++;

        if (lj >= n_lines) break;
        li += step;
    }

    *out_n_strips = n_out;
    if (out_triggered_tile) *out_triggered_tile = (n_out > 1u);
    return Q4_VLOCR_OK;
}

int q4_vlocr_mushaf_preprocess_rgba(const uint8_t *rgba,
                                    uint32_t width,
                                    uint32_t height,
                                    uint32_t full_max_pixels,
                                    uint32_t strip_max_pixels,
                                    const q4_vlocr_strip_opts_t *sopts_opt,
                                    q4_vlocr_mushaf_plan_t *out_plan) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (!rgba || !out_plan || !vl_check_rgba_dims_ok(width, height)) {
        return Q4_VLOCR_ERR_ARG;
    }

    q4_vlocr_strip_opts_t so;
    if (sopts_opt) so = *sopts_opt;
    else q4_vlocr_strip_opts_default(&so);

    /* Step 1: Auto Foreground Page Crop (strip dark desk / camera borders) */
    q4_vlocr_rect_t crop_box = { 0u, 0u, width, height };
    bool was_cropped = false;
    if ((so.flags & Q4_VLOCR_TILER_NO_PAGE_CROP) == 0u) {
        int rc = q4_vlocr_detect_page_crop(rgba, width, height, &crop_box, &was_cropped);
        if (rc != Q4_VLOCR_OK) return rc;
    }
    const uint32_t work_w = crop_box.x1 - crop_box.x0;
    const uint32_t work_h = crop_box.y1 - crop_box.y0;
    uint8_t *work = (uint8_t *)malloc((size_t)work_w * (size_t)work_h * 4u);
    if (!work) return Q4_VLOCR_ERR_OOM;

    for (uint32_t y = 0u; y < work_h; y++) {
        const uint8_t *src_row = rgba + ((size_t)(crop_box.y0 + y) * (size_t)width + crop_box.x0) * 4u;
        memcpy(work + (size_t)y * (size_t)work_w * 4u, src_row, (size_t)work_w * 4u);
    }

    /* Step 2: Small-Angle Deskew (+/-5 deg) */
    float skew_deg = 0.0f;
    if ((so.flags & Q4_VLOCR_TILER_NO_DESKEW) == 0u) {
        const float max_d = (so.max_deskew_deg > 0.0f) ? so.max_deskew_deg : 5.0f;
        int rc = q4_vlocr_estimate_skew_deg(work, work_w, work_h, max_d, &skew_deg);
        if (rc != Q4_VLOCR_OK) { free(work); return rc; }
        if (fabsf(skew_deg) >= 0.35f) {
            uint8_t *rot = (uint8_t *)malloc((size_t)work_w * (size_t)work_h * 4u);
            if (!rot) { free(work); return Q4_VLOCR_ERR_OOM; }
            vl_rotate_rgba_deskew(work, work_w, work_h, skew_deg, rot);
            free(work);
            work = rot;
        }
    }

    /* Step 3: Adaptive Illumination Normalization (when uneven lighting / camera photo detected) */
    const float span_before = vl_compute_illum_span_rgba(work, work_w, work_h);
    float span_after = span_before;
    bool illum_applied = false;
    if ((so.flags & Q4_VLOCR_TILER_NO_ILLUM_NORM) == 0u &&
        (was_cropped || fabsf(skew_deg) >= 0.35f || span_before > 16.0f ||
         (so.flags & Q4_VLOCR_TILER_FORCE_ILLUM_NORM) != 0u)) {
        int rc = q4_vlocr_normalize_illumination_rgba(work, work_w, work_h, work);
        if (rc != Q4_VLOCR_OK) { free(work); return rc; }
        illum_applied = true;
        span_after = vl_compute_illum_span_rgba(work, work_w, work_h);
    }

    /* Step 4: Detect Arabic text lines with Physical Line-Height Diacritic-Merge Guard */
    const uint32_t k_max_lines = 128u;
    q4_vlocr_line_band_t *lines = (q4_vlocr_line_band_t *)calloc(k_max_lines, sizeof(*lines));
    if (!lines) { free(work); return Q4_VLOCR_ERR_OOM; }

    uint32_t n_lines = 0u, sat_merged = 0u;
    float med_h = 0.0f, med_pitch = 0.0f;
    int rc = q4_vlocr_detect_mushaf_lines(work, work_w, work_h, lines, k_max_lines,
                                         &n_lines, &sat_merged, &med_h, &med_pitch);
    if (rc != Q4_VLOCR_OK) { free(lines); free(work); return rc; }

    /* Step 5: Plan single-pass vs overlapping 5-line Mushaf strips with tight [min_x, max_x] */
    uint32_t cap_strips = (so.max_strips > 0u) ? so.max_strips : 8u;
    if (cap_strips > 32u) cap_strips = 32u;
    q4_vlocr_strip_t planned[32];
    uint32_t n_strips = 0u;
    float proj_full_diac = 0.0f;
    bool triggered_tile = false;
    const uint32_t eff_full_px  = (full_max_pixels  > 0u) ? full_max_pixels  : 1048576u;
    const uint32_t eff_strip_px = (strip_max_pixels > 0u) ? strip_max_pixels : ((eff_full_px >= 786432u) ? 786432u : eff_full_px);

    rc = vl_plan_mushaf_strips_on_cleaned(work, work_w, work_h, eff_full_px, eff_strip_px, &so,
                                          lines, n_lines, med_pitch, planned, cap_strips,
                                          &n_strips, &proj_full_diac, &triggered_tile);
    if (rc != Q4_VLOCR_OK || n_strips == 0u) {
        free(lines); free(work);
        return (rc != Q4_VLOCR_OK) ? rc : Q4_VLOCR_ERR_FORMAT;
    }

    /* Step 6: Materialize tightly-cropped, diacritic-resolution-preserving RGBA strips */
    q4_vlocr_mushaf_strip_img_t *simgs = (q4_vlocr_mushaf_strip_img_t *)calloc(n_strips, sizeof(*simgs));
    if (!simgs) { free(lines); free(work); return Q4_VLOCR_ERR_OOM; }

    float target_diac = (vl_f32_isfinite(so.target_diacritic_px) && so.target_diacritic_px > 0.0f)
                      ? so.target_diacritic_px : 32.0f;
    if (target_diac < 12.0f) target_diac = 12.0f;
    if (target_diac > 128.0f) target_diac = 128.0f;
    const float target_line_h = target_diac / 0.32f;

    for (uint32_t s = 0u; s < n_strips; s++) {
        const uint32_t sx0 = planned[s].x0;
        const uint32_t sx1 = planned[s].x1;
        const uint32_t sy0 = planned[s].y0;
        const uint32_t sy1 = planned[s].y1;
        const uint32_t cw  = sx1 - sx0;
        const uint32_t ch  = sy1 - sy0;

        uint8_t *crop_buf = (uint8_t *)malloc((size_t)cw * (size_t)ch * 4u);
        if (!crop_buf) {
            for (uint32_t k = 0u; k < s; k++) free(simgs[k].rgba);
            free(simgs); free(lines); free(work);
            return Q4_VLOCR_ERR_OOM;
        }
        for (uint32_t y = 0u; y < ch; y++) {
            const uint8_t *sr = work + ((size_t)(sy0 + y) * (size_t)work_w + sx0) * 4u;
            memcpy(crop_buf + (size_t)y * (size_t)cw * 4u, sr, (size_t)cw * 4u);
        }

        uint8_t *final_buf = crop_buf;
        uint32_t fw = cw, fh = ch;
        const uint32_t px_budget = triggered_tile ? eff_strip_px : eff_full_px;
        if (px_budget >= 65536u && cw >= 32u && ch >= 32u) {
            uint32_t tw = cw, th = ch;
            if (triggered_tile) {
                float ds = target_line_h / ((med_pitch > 1.0f) ? med_pitch : 1.0f);
                if (ds > 4.0f) ds = 4.0f;
                if (ds > 1.0f) {
                    tw = (uint32_t)lrintf((float)cw * ds);
                    th = (uint32_t)lrintf((float)ch * ds);
                    if (tw > Q4_VLOCR_MAX_IMG_DIM) tw = Q4_VLOCR_MAX_IMG_DIM;
                    if (th > Q4_VLOCR_MAX_IMG_DIM) th = Q4_VLOCR_MAX_IMG_DIM;
                }
            }
            uint32_t rw = cw, rh = ch;
            if (q4_vlocr_smart_resize(tw, th, 32u, 65536u, px_budget, &rw, &rh) == Q4_VLOCR_OK &&
                (rw != cw || rh != ch)) {
                uint8_t *resz = (uint8_t *)malloc((size_t)rw * (size_t)rh * 4u);
                if (!resz) {
                    free(crop_buf);
                    for (uint32_t k = 0u; k < s; k++) free(simgs[k].rgba);
                    free(simgs); free(lines); free(work);
                    return Q4_VLOCR_ERR_OOM;
                }
                int rrc = vl_resize_rgba_bicubic(crop_buf, cw, ch, resz, rw, rh);
                free(crop_buf);
                if (rrc != Q4_VLOCR_OK) {
                    free(resz);
                    for (uint32_t k = 0u; k < s; k++) free(simgs[k].rgba);
                    free(simgs); free(lines); free(work);
                    return rrc;
                }
                final_buf = resz;
                fw = rw; fh = rh;
            }
        }

        const float sc = (float)fh / (float)((ch > 0u) ? ch : 1u);
        simgs[s].rgba             = final_buf;
        simgs[s].width            = fw;
        simgs[s].height           = fh;
        simgs[s].src_box.x0       = sx0;
        simgs[s].src_box.y0       = sy0;
        simgs[s].src_box.x1       = sx1;
        simgs[s].src_box.y1       = sy1;
        simgs[s].line_start       = planned[s].line_start;
        simgs[s].line_end         = planned[s].line_end;
        simgs[s].valley_ink       = planned[s].valley_ink;
        simgs[s].est_line_px      = med_pitch * sc;
        simgs[s].est_diacritic_px = med_pitch * sc * 0.32f;
    }

    out_plan->cleaned_rgba               = work;
    out_plan->cleaned_w                  = work_w;
    out_plan->cleaned_h                  = work_h;
    out_plan->page_crop_box              = crop_box;
    out_plan->was_page_cropped           = was_cropped;
    out_plan->skew_angle_deg             = skew_deg;
    out_plan->illum_normalized           = illum_applied;
    out_plan->illum_span_before          = span_before;
    out_plan->illum_span_after           = span_after;
    out_plan->lines                      = lines;
    out_plan->n_lines                    = n_lines;
    out_plan->satellites_merged          = sat_merged;
    out_plan->median_line_height_px      = med_h;
    out_plan->median_line_pitch_px       = med_pitch;
    out_plan->projected_full_diacritic_px = proj_full_diac;
    out_plan->triggered_tiling           = triggered_tile;
    out_plan->strips                     = simgs;
    out_plan->n_strips                   = n_strips;
    return Q4_VLOCR_OK;
}

int q4_vlocr_plan_vertical_strips(const uint8_t *rgba_opt,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t max_pixels,
                                  const q4_vlocr_strip_opts_t *sopts_opt,
                                  q4_vlocr_strip_t *out_strips,
                                  uint32_t max_out_strips,
                                  uint32_t *out_n_strips) {
    if (out_n_strips) *out_n_strips = 0u;
    if (!vl_check_rgba_dims_ok(width, height) || !out_strips || max_out_strips == 0u || !out_n_strips) {
        return Q4_VLOCR_ERR_ARG;
    }

    q4_vlocr_strip_opts_t so;
    if (sopts_opt) so = *sopts_opt;
    else q4_vlocr_strip_opts_default(&so);

    uint32_t cap_strips = (so.max_strips > 0u) ? so.max_strips : 8u;
    if (cap_strips > 32u) cap_strips = 32u;
    if (cap_strips > max_out_strips) cap_strips = max_out_strips;

    /* Use full physical line-height Mushaf strip planner when RGBA pixels are provided
     * on real-sized pages (>= 128x128) and caller did not pin manual max_strip_height. */
    if (rgba_opt != NULL && width >= 128u && height >= 128u && so.max_strip_height == 0u) {
        q4_vlocr_line_band_t lines[128];
        uint32_t n_lines = 0u;
        float med_h = 0.0f, med_pitch = 0.0f;
        int rc = q4_vlocr_detect_mushaf_lines(rgba_opt, width, height, lines, 128u,
                                              &n_lines, NULL, &med_h, &med_pitch);
        if (rc == Q4_VLOCR_OK && n_lines >= 2u) {
            const uint32_t full_px  = (max_pixels > 0u) ? max_pixels : 1048576u;
            const uint32_t strip_px = (full_px >= 786432u) ? 786432u : full_px;
            return vl_plan_mushaf_strips_on_cleaned(rgba_opt, width, height, full_px, strip_px,
                                                    &so, lines, n_lines, med_pitch,
                                                    out_strips, cap_strips, out_n_strips,
                                                    NULL, NULL);
        }
    }

    /* Fallback geometry / manual max_strip_height valley-snapping planner */
    uint32_t max_sh = so.max_strip_height;
    if (max_sh == 0u) {
        const uint64_t eff_max_px = (max_pixels > 0u) ? (uint64_t)max_pixels : 1048576ULL;
        const uint64_t budget_px  = (eff_max_px * 156ULL) / 100ULL;
        uint64_t h_allow = budget_px / (uint64_t)width;
        if (h_allow < 64ULL) h_allow = 64ULL;
        if (h_allow > (uint64_t)Q4_VLOCR_MAX_IMG_DIM) h_allow = Q4_VLOCR_MAX_IMG_DIM;
        max_sh = (uint32_t)h_allow;
    }
    if (max_sh < 8u) max_sh = 8u;

    if (height <= max_sh || cap_strips <= 1u) {
        memset(&out_strips[0], 0, sizeof(out_strips[0]));
        out_strips[0].x0         = 0u;
        out_strips[0].x1         = width;
        out_strips[0].y0         = 0u;
        out_strips[0].y1         = height;
        out_strips[0].valley_ink = 0u;
        *out_n_strips            = 1u;
        return Q4_VLOCR_OK;
    }

    uint32_t overlap = so.overlap_px;
    if (overlap == 0u) {
        overlap = height / 24u;
        if (overlap < 16u) overlap = 16u;
        if (overlap > 96u) overlap = 96u;
    }
    if (overlap >= max_sh / 2u) overlap = max_sh / 4u;

    uint32_t n_strips = (height + max_sh - 1u) / max_sh;
    if (n_strips < 2u) n_strips = 2u;
    if (n_strips > cap_strips) n_strips = cap_strips;

    uint32_t search = (so.valley_search_px > 0u) ? so.valley_search_px : 48u;
    const uint32_t max_search = (height / n_strips) / 3u;
    if (search > max_search) search = max_search;

    uint32_t cuts[33];
    uint32_t inks[33];
    cuts[0] = 0u;
    inks[0] = 0u;
    cuts[n_strips] = height;
    inks[n_strips] = 0u;

    for (uint32_t k = 1u; k < n_strips; k++) {
        const uint32_t target = (uint32_t)(((uint64_t)height * (uint64_t)k) / (uint64_t)n_strips);
        uint32_t best_y   = target;
        uint32_t best_ink = 0u;
        if (rgba_opt && search > 0u) {
            const uint32_t min_y = (target > search) ? (target - search) : 1u;
            const uint32_t max_y = (target + search < height) ? (target + search) : (height - 1u);
            const uint32_t lo    = (min_y > cuts[k - 1u] + 1u) ? min_y : (cuts[k - 1u] + 1u);
            const uint32_t hi    = (max_y < height) ? max_y : (height - 1u);
            if (lo <= hi) {
                best_ink = UINT32_MAX;
                for (uint32_t y = lo; y <= hi; y++) {
                    const uint32_t ink = vl_row_ink_count(rgba_opt, width, y);
                    const uint32_t dist_cur  = (y >= target) ? (y - target) : (target - y);
                    const uint32_t dist_best = (best_y >= target) ? (best_y - target) : (target - best_y);
                    if (ink < best_ink || (ink == best_ink && dist_cur < dist_best)) {
                        best_ink = ink;
                        best_y   = y;
                    }
                }
                if (best_ink == UINT32_MAX) best_ink = 0u;
            }
        }
        if (best_y <= cuts[k - 1u]) best_y = (cuts[k - 1u] + 1u < height) ? (cuts[k - 1u] + 1u) : (height - 1u);
        cuts[k] = best_y;
        inks[k] = best_ink;
    }

    const uint32_t half_ov = overlap / 2u;
    for (uint32_t k = 0u; k < n_strips; k++) {
        const uint32_t y0 = (k == 0u) ? 0u : ((cuts[k] > half_ov) ? (cuts[k] - half_ov) : 0u);
        const uint32_t y1 = (k + 1u == n_strips) ? height
                          : ((cuts[k + 1u] + half_ov < height) ? (cuts[k + 1u] + half_ov) : height);
        memset(&out_strips[k], 0, sizeof(out_strips[k]));
        out_strips[k].x0         = 0u;
        out_strips[k].x1         = width;
        out_strips[k].y0         = y0;
        out_strips[k].y1         = (y1 > y0) ? y1 : height;
        out_strips[k].valley_ink = inks[k + 1u];
    }
    *out_n_strips = n_strips;
    return Q4_VLOCR_OK;
}

/* -------------------------------------------------------------------------
 * 9.7 Pure-C11 Anchored Arabic Uthmani Overlap Stitcher
 *     (Line-level + Variable-width +/-3 word suffix-prefix alignment!)
 * ------------------------------------------------------------------------- */

static size_t vl_utf8_decode_strict(const uint8_t *s, size_t len, size_t pos, uint32_t *out_cp) {
    if (!s || pos >= len) {
        *out_cp = 0xFFFDu;
        return 0u;
    }
    const size_t rem = len - pos;
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && rem >= 2u) {
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6u) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && rem >= 3u) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12u) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6u)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { *out_cp = cp; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && rem >= 4u) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18u) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12u) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6u)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static inline bool vl_cp_is_harakat_mark(uint32_t cp) {
    return (cp >= 0x064Bu && cp <= 0x065Fu) ||
           (cp == 0x0670u) ||
           (cp >= 0x06DFu && cp <= 0x06E8u) ||
           (cp >= 0x06EAu && cp <= 0x06EDu) ||
           (cp >= 0x08F0u && cp <= 0x08F2u) ||
           (cp >= 0x0610u && cp <= 0x061Au);
}

static inline bool vl_cp_is_waqf_mark(uint32_t cp) {
    return (cp >= 0x06D6u && cp <= 0x06DCu);
}

static inline bool vl_cp_is_arabic_base(uint32_t cp) {
    if (cp == 0x0640u || vl_cp_is_harakat_mark(cp) || vl_cp_is_waqf_mark(cp)) return false;
    return (cp >= 0x0621u && cp <= 0x063Au) ||
           (cp >= 0x0641u && cp <= 0x064Au) ||
           (cp == 0x0671u) ||
           (cp >= 0x0672u && cp <= 0x06D3u) ||
           (cp >= 0x0870u && cp <= 0x088Eu);
}

static inline uint32_t vl_cp_relax_arabic_base(uint32_t cp) {
    switch (cp) {
        case 0x0671u: /* ٱ */
        case 0x0623u: /* أ */
        case 0x0625u: /* إ */
        case 0x0622u: /* آ */
            return 0x0627u; /* ا */
        case 0x0649u: /* ى */
        case 0x06CCu: /* ی */
        case 0x0626u: /* ئ */
            return 0x064Au; /* ي */
        case 0x06A9u: /* ک */
            return 0x0643u; /* ك */
        case 0x0629u: /* ة */
            return 0x0647u; /* ه */
        case 0x0624u: /* ؤ */
            return 0x0648u; /* و */
        default:
            return cp;
    }
}

static inline bool vl_is_ascii_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f');
}

typedef struct vl_cp_vec {
    uint32_t *data;
    size_t    len;
    size_t    cap;
} vl_cp_vec_t;

static bool vl_cp_vec_push(vl_cp_vec_t *v, uint32_t cp) {
    if (v->len >= 2048u) return true; /* bounded DP length cap */
    if (v->len >= v->cap) {
        const size_t ncap = v->cap ? (v->cap * 2u) : 64u;
        uint32_t *nd = (uint32_t *)realloc(v->data, ncap * sizeof(uint32_t));
        if (!nd) return false;
        v->data = nd;
        v->cap  = ncap;
    }
    v->data[v->len++] = cp;
    return true;
}

/* Extract normalized base-letter skeleton for line/word similarity comparison.
 * NEVER mutates emitted UTF-8 text — used strictly for alignment scoring! */
static bool vl_extract_skeleton(const char *s, size_t len, bool keep_spaces, vl_cp_vec_t *out) {
    memset(out, 0, sizeof(*out));
    if (!s || len == 0u) return true;
    const uint8_t *p = (const uint8_t *)s;

    bool has_arabic = false;
    bool has_alpha  = false;
    for (size_t i = 0u; i < len; ) {
        uint32_t cp = 0u;
        i += vl_utf8_decode_strict(p, len, i, &cp);
        if (vl_cp_is_arabic_base(cp)) { has_arabic = true; break; }
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
            (cp >= 0x00C0u && cp <= 0x02AFu) || (cp >= 0x0400u && cp <= 0x04FFu)) {
            has_alpha = true;
        }
    }

    if (!has_arabic && !has_alpha) {
        /* Pure digits / ayah rosette / punctuation (e.g. "٤٣", "۝١", "604") -> empty skeleton */
        return true;
    }

    bool pending_sp = false;
    for (size_t i = 0u; i < len; ) {
        uint32_t cp = 0u;
        i += vl_utf8_decode_strict(p, len, i, &cp);
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == 0x00A0u) {
            if (keep_spaces && out->len > 0u) pending_sp = true;
            continue;
        }
        if (has_arabic) {
            if (vl_cp_is_arabic_base(cp)) {
                if (pending_sp && !vl_cp_vec_push(out, ' ')) { free(out->data); out->data = NULL; return false; }
                pending_sp = false;
                if (!vl_cp_vec_push(out, vl_cp_relax_arabic_base(cp))) {
                    free(out->data); out->data = NULL; return false;
                }
            }
        } else {
            /* Non-Arabic text fallback: preserve case-folded alphanumerics so "t12" != "t99" */
            if (cp >= 'A' && cp <= 'Z') cp = cp - 'A' + 'a';
            if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9') ||
                (cp >= 0x00C0u && cp <= 0x02AFu) || (cp >= 0x0400u && cp <= 0x04FFu)) {
                if (pending_sp && !vl_cp_vec_push(out, ' ')) { free(out->data); out->data = NULL; return false; }
                pending_sp = false;
                if (!vl_cp_vec_push(out, cp)) {
                    free(out->data); out->data = NULL; return false;
                }
            }
        }
    }
    return true;
}

static float vl_cp_levenshtein_sim(const uint32_t *a, size_t la,
                                   const uint32_t *b, size_t lb) {
    if (la == 0u || lb == 0u) return 0.0f;
    if (la == lb && memcmp(a, b, la * sizeof(uint32_t)) == 0) return 1.0f;
    if (la > 2048u) la = 2048u;
    if (lb > 2048u) lb = 2048u;
    if (la < lb) {
        const uint32_t *ta = a; a = b; b = ta;
        const size_t tl = la; la = lb; lb = tl;
    }

    uint32_t stack_buf[512];
    uint32_t *prev = NULL, *curr = NULL, *heap_buf = NULL;
    if (2u * (lb + 1u) <= 512u) {
        prev = stack_buf;
        curr = stack_buf + (lb + 1u);
    } else {
        heap_buf = (uint32_t *)malloc(2u * (lb + 1u) * sizeof(uint32_t));
        if (!heap_buf) return 0.0f;
        prev = heap_buf;
        curr = heap_buf + (lb + 1u);
    }

    for (size_t j = 0u; j <= lb; j++) prev[j] = (uint32_t)j;
    for (size_t i = 1u; i <= la; i++) {
        curr[0] = (uint32_t)i;
        const uint32_t ai = a[i - 1u];
        for (size_t j = 1u; j <= lb; j++) {
            const uint32_t cost = (ai == b[j - 1u]) ? 0u : 1u;
            uint32_t m = prev[j] + 1u;
            const uint32_t ins = curr[j - 1u] + 1u;
            const uint32_t sub = prev[j - 1u] + cost;
            if (ins < m) m = ins;
            if (sub < m) m = sub;
            curr[j] = m;
        }
        uint32_t *tmp = prev; prev = curr; curr = tmp;
    }
    const uint32_t dist = prev[lb];
    free(heap_buf);
    const size_t denom = (la > lb) ? la : lb;
    return 1.0f - (float)dist / (float)denom;
}

static float vl_line_similarity(const char *a, size_t la, const char *b, size_t lb) {
    vl_cp_vec_t sa, sb;
    if (!vl_extract_skeleton(a, la, true, &sa)) return 0.0f;
    if (!vl_extract_skeleton(b, lb, true, &sb)) { free(sa.data); return 0.0f; }
    const float sim = vl_cp_levenshtein_sim(sa.data, sa.len, sb.data, sb.len);
    free(sa.data);
    free(sb.data);
    return sim;
}

typedef struct vl_richness {
    uint32_t marks;
    uint32_t special_uthmani;
    uint32_t base_letters;
} vl_richness_t;

static vl_richness_t vl_score_span_richness(const char *s, size_t len) {
    vl_richness_t r = { 0u, 0u, 0u };
    if (!s || len == 0u) return r;
    const uint8_t *p = (const uint8_t *)s;
    for (size_t i = 0u; i < len; ) {
        uint32_t cp = 0u;
        i += vl_utf8_decode_strict(p, len, i, &cp);
        if (vl_cp_is_harakat_mark(cp) || vl_cp_is_waqf_mark(cp)) {
            r.marks++;
            if (cp == 0x0670u || cp == 0x06E5u || cp == 0x06E6u || vl_cp_is_waqf_mark(cp)) {
                r.special_uthmani++;
            }
        } else if (vl_cp_is_arabic_base(cp)) {
            r.base_letters++;
            if (cp == 0x0671u) r.special_uthmani++;
        } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
            r.base_letters++;
        }
    }
    return r;
}

static bool vl_prefer_new_richness(vl_richness_t old_r, vl_richness_t new_r, bool prefer_new_on_tie) {
    if (new_r.marks != old_r.marks) return new_r.marks > old_r.marks;
    if (new_r.special_uthmani != old_r.special_uthmani) return new_r.special_uthmani > old_r.special_uthmani;
    if (new_r.base_letters != old_r.base_letters) return new_r.base_letters > old_r.base_letters;
    return prefer_new_on_tie;
}

static void vl_strip_code_fence_slice(const char *s, const char **out_p, size_t *out_len) {
    *out_p = "";
    *out_len = 0u;
    if (!s) return;
    size_t len = strlen(s);
    size_t lo = 0u, hi = len;
    while (lo < hi && vl_is_ascii_ws((uint8_t)s[lo])) lo++;
    while (hi > lo && vl_is_ascii_ws((uint8_t)s[hi - 1u])) hi--;
    if (hi - lo >= 3u && s[lo] == '`' && s[lo + 1u] == '`' && s[lo + 2u] == '`') {
        size_t p = lo + 3u;
        while (p < hi && ((s[p] >= 'a' && s[p] <= 'z') || (s[p] >= 'A' && s[p] <= 'Z'))) p++;
        while (p < hi && (s[p] == ' ' || s[p] == '\t')) p++;
        if (p < hi && s[p] == '\r') p++;
        if (p < hi && s[p] == '\n') p++;
        lo = p;
        while (lo < hi && vl_is_ascii_ws((uint8_t)s[lo])) lo++;
    }
    if (hi - lo >= 3u && s[hi - 3u] == '`' && s[hi - 2u] == '`' && s[hi - 1u] == '`') {
        hi -= 3u;
        while (hi > lo && vl_is_ascii_ws((uint8_t)s[hi - 1u])) hi--;
    }
    *out_p = s + lo;
    *out_len = hi - lo;
}

typedef struct vl_line_list {
    char  **items;
    size_t *lens;
    size_t  len;
    size_t  cap;
} vl_line_list_t;

static void vl_line_list_free(vl_line_list_t *ll) {
    if (!ll) return;
    for (size_t i = 0u; i < ll->len; i++) free(ll->items[i]);
    free(ll->items);
    free(ll->lens);
    memset(ll, 0, sizeof(*ll));
}

static bool vl_line_list_push_copy(vl_line_list_t *ll, const char *s, size_t len) {
    if (ll->len >= ll->cap) {
        const size_t ncap = ll->cap ? (ll->cap * 2u) : 16u;
        char **ni = (char **)realloc(ll->items, ncap * sizeof(char *));
        if (!ni) return false;
        ll->items = ni;
        size_t *nl = (size_t *)realloc(ll->lens, ncap * sizeof(size_t));
        if (!nl) return false;
        ll->lens = nl;
        ll->cap  = ncap;
    }
    char *cp = (char *)malloc(len + 1u);
    if (!cp) return false;
    if (len > 0u) memcpy(cp, s, len);
    cp[len] = '\0';
    ll->items[ll->len] = cp;
    ll->lens[ll->len]  = len;
    ll->len++;
    return true;
}

static bool vl_split_trimmed_lines(const char *s, size_t len, vl_line_list_t *out) {
    memset(out, 0, sizeof(*out));
    size_t i = 0u;
    while (i < len) {
        size_t e = i;
        while (e < len && s[e] != '\n' && s[e] != '\r') e++;
        size_t lo = i, hi = e;
        while (lo < hi && vl_is_ascii_ws((uint8_t)s[lo])) lo++;
        while (hi > lo && vl_is_ascii_ws((uint8_t)s[hi - 1u])) hi--;
        if (hi > lo) {
            if (!vl_line_list_push_copy(out, s + lo, hi - lo)) {
                vl_line_list_free(out);
                return false;
            }
        }
        i = e;
        if (i < len && s[i] == '\r') i++;
        if (i < len && s[i] == '\n') i++;
    }
    return true;
}

typedef struct vl_word_ref {
    const char *ptr;
    size_t      len;
    size_t      line_idx;
    vl_cp_vec_t skel;
} vl_word_ref_t;

typedef struct vl_word_vec {
    vl_word_ref_t *items;
    size_t         len;
    size_t         cap;
} vl_word_vec_t;

static void vl_word_vec_free(vl_word_vec_t *wv) {
    if (!wv) return;
    for (size_t i = 0u; i < wv->len; i++) free(wv->items[i].skel.data);
    free(wv->items);
    memset(wv, 0, sizeof(*wv));
}

static bool vl_flatten_lines_to_words(const vl_line_list_t *ll, vl_word_vec_t *out) {
    memset(out, 0, sizeof(*out));
    for (size_t li = 0u; li < ll->len; li++) {
        const char *s = ll->items[li];
        const size_t n = ll->lens[li];
        size_t i = 0u;
        while (i < n) {
            while (i < n && vl_is_ascii_ws((uint8_t)s[i])) i++;
            if (i >= n) break;
            const size_t st = i;
            while (i < n && !vl_is_ascii_ws((uint8_t)s[i])) i++;
            if (out->len >= out->cap) {
                const size_t ncap = out->cap ? (out->cap * 2u) : 64u;
                vl_word_ref_t *ni = (vl_word_ref_t *)realloc(out->items, ncap * sizeof(*ni));
                if (!ni) { vl_word_vec_free(out); return false; }
                out->items = ni;
                out->cap   = ncap;
            }
            vl_word_ref_t *wr = &out->items[out->len];
            wr->ptr      = s + st;
            wr->len      = i - st;
            wr->line_idx = li;
            if (!vl_extract_skeleton(wr->ptr, wr->len, false, &wr->skel)) {
                vl_word_vec_free(out);
                return false;
            }
            out->len++;
        }
    }
    return true;
}

static bool vl_join_word_skels(const vl_word_vec_t *wv, size_t lo, size_t hi,
                               vl_cp_vec_t *out, size_t *out_real_words) {
    memset(out, 0, sizeof(*out));
    size_t rw = 0u;
    for (size_t i = lo; i < hi; i++) {
        const vl_cp_vec_t *sk = &wv->items[i].skel;
        if (sk->len == 0u) continue;
        if (rw > 0u && !vl_cp_vec_push(out, ' ')) { free(out->data); out->data = NULL; return false; }
        for (size_t k = 0u; k < sk->len; k++) {
            if (!vl_cp_vec_push(out, sk->data[k])) { free(out->data); out->data = NULL; return false; }
        }
        rw++;
    }
    *out_real_words = rw;
    return true;
}

static bool vl_span_has_ayah_rosette(const char *s, size_t len) {
    if (!s || len == 0u) return false;
    const uint8_t *p = (const uint8_t *)s;
    for (size_t i = 0u; i < len; ) {
        uint32_t cp = 0u;
        const size_t adv = vl_utf8_decode_strict(p, len, i, &cp);
        if (adv == 0u) break;
        if (cp == 0x06DDu || cp == 0xFD3Eu || cp == 0xFD3Fu) return true;
        i += adv;
    }
    return false;
}

static bool vl_is_bare_numeric_line(const char *s, size_t len, bool *out_oom) {
    *out_oom = false;
    if (vl_span_has_ayah_rosette(s, len)) return false;
    vl_cp_vec_t sk;
    if (!vl_extract_skeleton(s, len, true, &sk)) {
        *out_oom = true;
        return false;
    }
    const bool empty = (sk.len == 0u);
    free(sk.data);
    return empty;
}

static void vl_find_best_word_overlap(const vl_word_vec_t *acc,
                                      const vl_word_vec_t *nxt,
                                      uint32_t max_words,
                                      uint32_t min_words,
                                      float min_sim,
                                      size_t *out_wt,
                                      size_t *out_wh,
                                      size_t *out_b_start) {
    *out_wt      = 0u;
    *out_wh      = 0u;
    *out_b_start = 0u;
    const size_t na = acc->len;
    const size_t nb = nxt->len;
    if (na < min_words || nb < min_words) return;

    size_t b_start = 0u;
    const size_t b_scan = (nb < 3u) ? nb : 3u;
    while (b_start < b_scan && nxt->items[b_start].skel.len == 0u) b_start++;
    if (b_start >= nb) return;

    size_t a_end = na - 1u;
    const size_t a_lo_scan = (na > 3u) ? (na - 3u) : 0u;
    while (a_end > a_lo_scan && acc->items[a_end].skel.len == 0u) a_end--;
    if (acc->items[a_end].skel.len == 0u) return;
    const bool acc_has_trailing_rosette = (a_end + 1u < na);

    float best_score = -1.0f;
    size_t best_wt = 0u, best_wh = 0u;
    const size_t lim_a = (na < (size_t)max_words) ? na : (size_t)max_words;

    for (size_t wt = (size_t)min_words; wt <= lim_a; wt++) {
        const size_t i_start = na - wt;
        const vl_cp_vec_t *a_st = &acc->items[i_start].skel;
        if (a_st->len == 0u) continue;
        const float start_sim = vl_cp_levenshtein_sim(
            a_st->data, a_st->len,
            nxt->items[b_start].skel.data, nxt->items[b_start].skel.len);
        if (start_sim < 0.60f) continue;

        const size_t lo_wh_raw = (wt > (size_t)min_words + 3u) ? (wt - 3u) : (size_t)min_words;
        const size_t lo_wh = (lo_wh_raw > b_start + (size_t)min_words) ? lo_wh_raw : (b_start + (size_t)min_words);
        size_t hi_wh = wt + b_start + 4u;
        if (hi_wh > b_start + (size_t)max_words + 4u) hi_wh = b_start + (size_t)max_words + 4u;
        if (hi_wh > nb) hi_wh = nb;

        vl_cp_vec_t tail_s;
        size_t tail_real = 0u;
        if (!vl_join_word_skels(acc, i_start, na, &tail_s, &tail_real)) return;
        if (tail_real < (size_t)min_words) { free(tail_s.data); continue; }

        for (size_t wh = lo_wh; wh <= hi_wh; wh++) {
            /* Do not consume a trailing numeric ayah rosette in nxt unless acc also had one */
            if (!acc_has_trailing_rosette && nxt->items[wh - 1u].skel.len == 0u) continue;

            size_t j_end = wh - 1u;
            while (j_end > b_start && nxt->items[j_end].skel.len == 0u) j_end--;
            if (nxt->items[j_end].skel.len == 0u) continue;

            const float end_sim = vl_cp_levenshtein_sim(
                acc->items[a_end].skel.data, acc->items[a_end].skel.len,
                nxt->items[j_end].skel.data, nxt->items[j_end].skel.len);
            if (end_sim < 0.60f) continue;

            vl_cp_vec_t head_s;
            size_t head_real = 0u;
            if (!vl_join_word_skels(nxt, b_start, wh, &head_s, &head_real)) {
                free(tail_s.data);
                return;
            }
            if (head_real < (size_t)min_words) { free(head_s.data); continue; }

            const float sim = vl_cp_levenshtein_sim(tail_s.data, tail_s.len, head_s.data, head_s.len);
            free(head_s.data);
            if (sim >= min_sim) {
                const size_t eff_wh = wh - b_start;
                const size_t min_w = (wt < eff_wh) ? wt : eff_wh;
                float score = sim * 100.0f + (float)min_w * 0.25f + 5.0f * (start_sim + end_sim);
                if (acc_has_trailing_rosette && nxt->items[wh - 1u].skel.len == 0u) {
                    score += 0.05f;
                }
                if (score > best_score) {
                    best_score = score;
                    best_wt = wt;
                    best_wh = wh;
                }
            }
        }
        free(tail_s.data);
    }

    *out_wt      = best_wt;
    *out_wh      = best_wh;
    *out_b_start = (best_wt > 0u && best_wh > 0u) ? b_start : 0u;
}

static bool vl_append_word_range(vl_strbuf_t *sb, const vl_word_vec_t *wv, size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; i++) {
        if (sb->len > 0u && !vl_sb_append(sb, " ", 1u)) return false;
        if (!vl_sb_append(sb, wv->items[i].ptr, wv->items[i].len)) return false;
    }
    return true;
}

static vl_richness_t vl_score_word_range_richness(const vl_word_vec_t *wv, size_t lo, size_t hi) {
    vl_richness_t tot = { 0u, 0u, 0u };
    for (size_t i = lo; i < hi; i++) {
        const vl_richness_t r = vl_score_span_richness(wv->items[i].ptr, wv->items[i].len);
        tot.marks           += r.marks;
        tot.special_uthmani += r.special_uthmani;
        tot.base_letters    += r.base_letters;
    }
    return tot;
}

int q4_vlocr_stitch_strip_texts(const char *const *strip_texts,
                                uint32_t n_strips,
                                const q4_vlocr_stitch_opts_t *opts_opt,
                                char **out_utf8) {
    if (out_utf8) *out_utf8 = NULL;
    if (!out_utf8 || (n_strips > 0u && !strip_texts)) return Q4_VLOCR_ERR_ARG;

    q4_vlocr_stitch_opts_t opt;
    if (opts_opt) opt = *opts_opt;
    else q4_vlocr_stitch_opts_default(&opt);
    if (opt.max_overlap_lines == 0u) opt.max_overlap_lines = 3u;
    if (opt.max_overlap_lines > 16u) opt.max_overlap_lines = 16u;
    if (opt.max_overlap_words == 0u) opt.max_overlap_words = 34u;
    if (opt.max_overlap_words > 128u) opt.max_overlap_words = 128u;
    if (opt.min_overlap_words == 0u) opt.min_overlap_words = 3u;
    if (opt.min_overlap_words > opt.max_overlap_words) opt.min_overlap_words = opt.max_overlap_words;
    if (!vl_f32_isfinite(opt.min_line_sim) || opt.min_line_sim <= 0.0f) opt.min_line_sim = 0.62f;
    if (opt.min_line_sim < 0.10f) opt.min_line_sim = 0.10f;
    if (opt.min_line_sim > 1.00f) opt.min_line_sim = 1.00f;
    if (!vl_f32_isfinite(opt.min_word_sim) || opt.min_word_sim <= 0.0f) opt.min_word_sim = 0.78f;
    if (opt.min_word_sim < 0.10f) opt.min_word_sim = 0.10f;
    if (opt.min_word_sim > 1.00f) opt.min_word_sim = 1.00f;

    vl_line_list_t acc = { NULL, NULL, 0u, 0u };
    bool have_first = false;

    for (uint32_t s = 0u; s < n_strips; s++) {
        const char *cp = NULL;
        size_t clen = 0u;
        vl_strip_code_fence_slice(strip_texts[s], &cp, &clen);
        if (clen == 0u) continue;

        vl_line_list_t nxt = { NULL, NULL, 0u, 0u };
        if (!vl_split_trimmed_lines(cp, clen, &nxt)) {
            vl_line_list_free(&acc);
            return Q4_VLOCR_ERR_OOM;
        }
        if (nxt.len == 0u) {
            vl_line_list_free(&nxt);
            continue;
        }

        if (!have_first) {
            acc = nxt;
            have_first = true;
            continue;
        }

        /* Strip leading/trailing standalone bare numeric page-number header/footer lines
         * (e.g. "٤٣" or "604" with no Arabic text & no U+06DD rosette) so they never break
         * Tier-1 line alignment or inject stray numbers into Quranic verses! */
        while (nxt.len > 0u) {
            bool oom = false;
            const bool bare = vl_is_bare_numeric_line(nxt.items[0], nxt.lens[0], &oom);
            if (oom) { vl_line_list_free(&nxt); vl_line_list_free(&acc); return Q4_VLOCR_ERR_OOM; }
            if (!bare) break;
            free(nxt.items[0]);
            if (nxt.len > 1u) {
                memmove(nxt.items, nxt.items + 1u, (nxt.len - 1u) * sizeof(char *));
                memmove(nxt.lens,  nxt.lens  + 1u, (nxt.len - 1u) * sizeof(size_t));
            }
            nxt.len--;
        }
        while (nxt.len > 0u) {
            bool oom = false;
            const bool bare = vl_is_bare_numeric_line(nxt.items[nxt.len - 1u], nxt.lens[nxt.len - 1u], &oom);
            if (oom) { vl_line_list_free(&nxt); vl_line_list_free(&acc); return Q4_VLOCR_ERR_OOM; }
            if (!bare) break;
            free(nxt.items[nxt.len - 1u]);
            nxt.len--;
        }
        if (nxt.len == 0u) {
            vl_line_list_free(&nxt);
            continue;
        }

        /* Ignore standalone empty-skeleton strips (e.g. lone punctuation/rosette) after first strip */
        if (nxt.len == 1u) {
            vl_cp_vec_t fsk;
            if (!vl_extract_skeleton(nxt.items[0], nxt.lens[0], true, &fsk)) {
                vl_line_list_free(&nxt);
                vl_line_list_free(&acc);
                return Q4_VLOCR_ERR_OOM;
            }
            const bool is_empty_skel = (fsk.len == 0u);
            free(fsk.data);
            if (is_empty_skel) {
                vl_line_list_free(&nxt);
                continue;
            }
        }

        /* Tier 1: Line-level suffix-prefix overlap alignment */
        size_t best_k = 0u;
        if (acc.len >= 1u && nxt.len >= 1u) {
            const bool both_single = (acc.len == 1u && nxt.len == 1u);
            const float eff_min_sim = both_single
                                    ? ((opt.min_line_sim > 0.78f) ? opt.min_line_sim : 0.78f)
                                    : opt.min_line_sim;
            size_t max_k = opt.max_overlap_lines;
            if (max_k > acc.len) max_k = acc.len;
            if (max_k > nxt.len) max_k = nxt.len;
            float best_sim = 0.0f;

            for (size_t k = 1u; k <= max_k; k++) {
                bool all_ok = true;
                float sum_sim = 0.0f;
                for (size_t idx = 0u; idx < k; idx++) {
                    const size_t ai = acc.len - k + idx;
                    const float sim = vl_line_similarity(acc.items[ai], acc.lens[ai],
                                                         nxt.items[idx], nxt.lens[idx]);
                    if (sim < eff_min_sim * 0.85f) { all_ok = false; break; }
                    sum_sim += sim;
                }
                if (!all_ok) continue;
                const float avg_sim = sum_sim / (float)k;
                if (avg_sim >= eff_min_sim &&
                    (avg_sim > best_sim + 1e-4f ||
                     (fabsf(avg_sim - best_sim) <= 1e-4f && k > best_k))) {
                    best_sim = avg_sim;
                    best_k = k;
                }
            }
        }

        if (best_k > 0u) {
            for (size_t idx = 0u; idx < best_k; idx++) {
                const size_t ai = acc.len - best_k + idx;
                const vl_richness_t ro = vl_score_span_richness(acc.items[ai], acc.lens[ai]);
                const vl_richness_t rn = vl_score_span_richness(nxt.items[idx], nxt.lens[idx]);
                /* Higher-confidence interior strip tie-break: first half favors acc interior,
                 * second half favors nxt interior; richer Uthmani diacritics ALWAYS win! */
                const bool prefer_new_tie = (best_k >= 2u) && (idx >= best_k / 2u);
                if (vl_prefer_new_richness(ro, rn, prefer_new_tie)) {
                    const size_t nlen = nxt.lens[idx];
                    char *dup = (char *)malloc(nlen + 1u);
                    if (!dup) {
                        vl_line_list_free(&nxt);
                        vl_line_list_free(&acc);
                        return Q4_VLOCR_ERR_OOM;
                    }
                    memcpy(dup, nxt.items[idx], nlen + 1u);
                    free(acc.items[ai]);
                    acc.items[ai] = dup;
                    acc.lens[ai]  = nlen;
                }
            }
            for (size_t idx = best_k; idx < nxt.len; idx++) {
                if (!vl_line_list_push_copy(&acc, nxt.items[idx], nxt.lens[idx])) {
                    vl_line_list_free(&nxt);
                    vl_line_list_free(&acc);
                    return Q4_VLOCR_ERR_OOM;
                }
            }
            vl_line_list_free(&nxt);
            continue;
        }

        /* Tier 2: Anchored variable-width (+/-3) word-sequence suffix-prefix overlap */
        vl_word_vec_t acc_w = { NULL, 0u, 0u };
        vl_word_vec_t nxt_w = { NULL, 0u, 0u };
        if (!vl_flatten_lines_to_words(&acc, &acc_w) ||
            !vl_flatten_lines_to_words(&nxt, &nxt_w)) {
            vl_word_vec_free(&acc_w);
            vl_word_vec_free(&nxt_w);
            vl_line_list_free(&nxt);
            vl_line_list_free(&acc);
            return Q4_VLOCR_ERR_OOM;
        }

        size_t wt = 0u, wh = 0u, b_start = 0u;
        vl_find_best_word_overlap(&acc_w, &nxt_w, opt.max_overlap_words,
                                  opt.min_overlap_words, opt.min_word_sim,
                                  &wt, &wh, &b_start);
        if (wt > 0u && wh > 0u && b_start < wh && wt <= acc_w.len && wh <= nxt_w.len &&
            acc_w.items != NULL && nxt_w.items != NULL) {
            const size_t a_ov_start = acc_w.len - wt;
            const size_t cut_line   = acc_w.items[a_ov_start].line_idx;
            const size_t nxt_cut_ln = nxt_w.items[wh - 1u].line_idx;

            const vl_richness_t ro = vl_score_word_range_richness(&acc_w, a_ov_start, acc_w.len);
            const vl_richness_t rn = vl_score_word_range_richness(&nxt_w, b_start, wh);
            const bool use_new_ov  = vl_prefer_new_richness(ro, rn, true);

            /* Build merged bridge line preserving all earlier acc lines & later nxt lines */
            vl_strbuf_t bridge = { NULL, 0u, 0u };
            bool ok = true;
            size_t line_first_w = a_ov_start;
            while (line_first_w > 0u && acc_w.items[line_first_w - 1u].line_idx == cut_line) {
                line_first_w--;
            }
            ok = ok && vl_append_word_range(&bridge, &acc_w, line_first_w, a_ov_start);

            /* Never duplicate an ayah rosette already emitted at acc_w[a_ov_start - 1]
             * and never inject bare leading page-number tokens (e.g. "٤٣") from nxt_w[0..b_start).
             * Only adopt a leading U+06DD ayah rosette from nxt_w[b_start - 1] if acc omitted it. */
            const bool acc_prev_rosette = (a_ov_start > 0u &&
                                           acc_w.items[a_ov_start - 1u].skel.len == 0u &&
                                           vl_span_has_ayah_rosette(acc_w.items[a_ov_start - 1u].ptr,
                                                                    acc_w.items[a_ov_start - 1u].len));
            if (!acc_prev_rosette && b_start > 0u &&
                vl_span_has_ayah_rosette(nxt_w.items[b_start - 1u].ptr,
                                         nxt_w.items[b_start - 1u].len)) {
                ok = ok && vl_append_word_range(&bridge, &nxt_w, b_start - 1u, b_start);
            }

            if (use_new_ov) {
                ok = ok && vl_append_word_range(&bridge, &nxt_w, b_start, wh);
                /* Preserve trailing ayah rosette from acc if nxt omitted it */
                if (acc_w.items[acc_w.len - 1u].skel.len == 0u &&
                    vl_span_has_ayah_rosette(acc_w.items[acc_w.len - 1u].ptr,
                                             acc_w.items[acc_w.len - 1u].len) &&
                    nxt_w.items[wh - 1u].skel.len != 0u) {
                    ok = ok && vl_append_word_range(&bridge, &acc_w, acc_w.len - 1u, acc_w.len);
                }
            } else {
                ok = ok && vl_append_word_range(&bridge, &acc_w, a_ov_start, acc_w.len);
            }
            size_t nxt_line_end_w = wh;
            while (nxt_line_end_w < nxt_w.len && nxt_w.items[nxt_line_end_w].line_idx == nxt_cut_ln) {
                nxt_line_end_w++;
            }
            ok = ok && vl_append_word_range(&bridge, &nxt_w, wh, nxt_line_end_w);

            if (!ok || !bridge.data) {
                free(bridge.data);
                vl_word_vec_free(&acc_w);
                vl_word_vec_free(&nxt_w);
                vl_line_list_free(&nxt);
                vl_line_list_free(&acc);
                return Q4_VLOCR_ERR_OOM;
            }

            /* Truncate acc at cut_line, insert bridge, append remaining nxt lines */
            for (size_t li = cut_line; li < acc.len; li++) free(acc.items[li]);
            acc.len = cut_line;
            bool push_ok = vl_line_list_push_copy(&acc, bridge.data, bridge.len);
            free(bridge.data);
            for (size_t li = nxt_cut_ln + 1u; li < nxt.len && push_ok; li++) {
                push_ok = vl_line_list_push_copy(&acc, nxt.items[li], nxt.lens[li]);
            }
            vl_word_vec_free(&acc_w);
            vl_word_vec_free(&nxt_w);
            vl_line_list_free(&nxt);
            if (!push_ok) {
                vl_line_list_free(&acc);
                return Q4_VLOCR_ERR_OOM;
            }
            continue;
        }

        vl_word_vec_free(&acc_w);
        vl_word_vec_free(&nxt_w);

        /* No genuine overlap found -> append nxt lines cleanly */
        for (size_t li = 0u; li < nxt.len; li++) {
            if (!vl_line_list_push_copy(&acc, nxt.items[li], nxt.lens[li])) {
                vl_line_list_free(&nxt);
                vl_line_list_free(&acc);
                return Q4_VLOCR_ERR_OOM;
            }
        }
        vl_line_list_free(&nxt);
    }

    vl_strbuf_t out = { NULL, 0u, 0u };
    for (size_t i = 0u; i < acc.len; i++) {
        if (i > 0u && !vl_sb_append(&out, "\n", 1u)) {
            free(out.data);
            vl_line_list_free(&acc);
            return Q4_VLOCR_ERR_OOM;
        }
        if (!vl_sb_append(&out, acc.items[i], acc.lens[i])) {
            free(out.data);
            vl_line_list_free(&acc);
            return Q4_VLOCR_ERR_OOM;
        }
    }
    vl_line_list_free(&acc);

    if (!out.data) {
        out.data = (char *)calloc(1u, 1u);
        if (!out.data) return Q4_VLOCR_ERR_OOM;
    }
    *out_utf8 = out.data;
    return Q4_VLOCR_OK;
}

typedef struct vl_tiled_cancel_probe {
    q4_vlocr_stream_cb inner_cb;
    void              *inner_user;
} vl_tiled_cancel_probe_t;

static int vl_tiled_cancel_probe_cb(int32_t token_id,
                                    const char *utf8_piece,
                                    size_t piece_len,
                                    void *user) {
    (void)utf8_piece;
    (void)piece_len;
    vl_tiled_cancel_probe_t *p = (vl_tiled_cancel_probe_t *)user;
    if (!p || !p->inner_cb) return 0;
    /* Probe caller cancellation per token without streaming un-stitched overlap bytes */
    return p->inner_cb(token_id, "", 0u, p->inner_user);
}

static bool vl_emit_utf8_stream_chunks(const char *utf8, size_t len,
                                       q4_vlocr_stream_cb cb, void *user) {
    if (!cb || !utf8 || len == 0u) return false;
    const uint8_t *p = (const uint8_t *)utf8;
    size_t pos = 0u;
    while (pos < len) {
        size_t take = len - pos;
        if (take > 256u) {
            take = vl_utf8_complete_prefix(p + pos, 256u);
            if (take == 0u) take = len - pos;
        }
        if (cb(-1, (const char *)(p + pos), take, user) != 0) {
            return true; /* canceled */
        }
        pos += take;
    }
    return false;
}

static const char *vl_block_type_name(q4_vlocr_block_type_t bt);
static bool        vl_sb_append_str(vl_strbuf_t *sb, const char *s);
static bool        vl_sb_append_json_str(vl_strbuf_t *sb, const char *s);

/* Remap per-strip grounded JSON blocks from strip-local [0, 1000) inside
 * strip_rects[s] into full-page [0, 1000) and merge into ONE valid JSON array.
 * Returns 1 if merged, 0 if strips are plain text (not grounded JSON), or < 0 on OOM. */
static int vl_merge_grounded_json_strips(const char *const *strip_texts,
                                         const q4_vlocr_rect_t *strip_rects,
                                         uint32_t n_strips,
                                         uint32_t page_w,
                                         uint32_t page_h,
                                         char **out_merged_json) {
    *out_merged_json = NULL;
    if (!strip_texts || !strip_rects || n_strips == 0u || page_w == 0u || page_h == 0u) {
        return 0;
    }

    q4_vlocr_doc_t *docs = (q4_vlocr_doc_t *)calloc(n_strips, sizeof(*docs));
    if (!docs) return Q4_VLOCR_ERR_OOM;

    uint32_t json_strips = 0u;
    bool non_json_found = false;
    int err_rc = Q4_VLOCR_OK;

    for (uint32_t s = 0u; s < n_strips; s++) {
        const char *st = strip_texts[s];
        if (!st) continue;
        while (*st == ' ' || *st == '\t' || *st == '\r' || *st == '\n') st++;
        if (*st == '\0') continue;

        const uint32_t rw = (strip_rects[s].x1 > strip_rects[s].x0)
                          ? (strip_rects[s].x1 - strip_rects[s].x0) : page_w;
        const uint32_t rh = (strip_rects[s].y1 > strip_rects[s].y0)
                          ? (strip_rects[s].y1 - strip_rects[s].y0) : page_h;
        int jrc = q4_vlocr_parse_grounded_json_only(st, rw, rh, &docs[s]);
        if (jrc < 0) {
            err_rc = jrc;
            break;
        }
        if (jrc == 0) {
            non_json_found = true;
            break;
        }
        json_strips++;
    }

    if (err_rc != Q4_VLOCR_OK || non_json_found || json_strips == 0u) {
        for (uint32_t s = 0u; s < n_strips; s++) q4_vlocr_doc_free(&docs[s]);
        free(docs);
        return (err_rc != Q4_VLOCR_OK) ? err_rc : 0;
    }

    vl_strbuf_t sb = { NULL, 0u, 0u };
    bool ok = vl_sb_append(&sb, "[", 1u);
    uint32_t emitted = 0u;
    const float inv_pw = 1000.0f / (float)page_w;
    const float inv_ph = 1000.0f / (float)page_h;

    for (uint32_t s = 0u; s < n_strips && ok; s++) {
        const q4_vlocr_rect_t r = strip_rects[s];
        const float rw = (r.x1 > r.x0) ? (float)(r.x1 - r.x0) : (float)page_w;
        const float rh = (r.y1 > r.y0) ? (float)(r.y1 - r.y0) : (float)page_h;
        for (uint32_t b = 0u; b < docs[s].n_blocks && ok; b++) {
            const q4_vlocr_block_t *blk = &docs[s].blocks[b];
            float rx0 = ((float)r.x0 + blk->bbox_norm[0] * 0.001f * rw) * inv_pw;
            float ry0 = ((float)r.y0 + blk->bbox_norm[1] * 0.001f * rh) * inv_ph;
            float rx1 = ((float)r.x0 + blk->bbox_norm[2] * 0.001f * rw) * inv_pw;
            float ry1 = ((float)r.y0 + blk->bbox_norm[3] * 0.001f * rh) * inv_ph;
            if (rx0 < 0.0f) rx0 = 0.0f; else if (rx0 > 1000.0f) rx0 = 1000.0f;
            if (ry0 < 0.0f) ry0 = 0.0f; else if (ry0 > 1000.0f) ry0 = 1000.0f;
            if (rx1 < rx0) rx1 = rx0;   else if (rx1 > 1000.0f) rx1 = 1000.0f;
            if (ry1 < ry0) ry1 = ry0;   else if (ry1 > 1000.0f) ry1 = 1000.0f;

            char hdr_buf[160];
            if (emitted > 0u) ok = ok && vl_sb_append(&sb, ",", 1u);
            snprintf(hdr_buf, sizeof(hdr_buf),
                     "{\"bbox\":[%.1f,%.1f,%.1f,%.1f],\"type\":",
                     (double)rx0, (double)ry0, (double)rx1, (double)ry1);
            ok = ok && vl_sb_append_str(&sb, hdr_buf) &&
                 vl_sb_append_json_str(&sb, vl_block_type_name(blk->type)) &&
                 vl_sb_append_str(&sb, ",\"text\":") &&
                 vl_sb_append_json_str(&sb, blk->raw_text ? blk->raw_text : "") &&
                 vl_sb_append(&sb, "}", 1u);
            emitted++;
        }
    }
    ok = ok && vl_sb_append(&sb, "]", 1u);

    for (uint32_t s = 0u; s < n_strips; s++) q4_vlocr_doc_free(&docs[s]);
    free(docs);

    if (!ok || !sb.data) {
        free(sb.data);
        return Q4_VLOCR_ERR_OOM;
    }
    *out_merged_json = sb.data;
    return 1;
}

int q4_vlocr_recognize_tiled_rgba(q4_vlocr_engine_t *eng,
                                  const uint8_t *rgba,
                                  uint32_t width,
                                  uint32_t height,
                                  const q4_vlocr_strip_opts_t *sopts_opt,
                                  const int32_t *prefix_tokens_opt,
                                  uint32_t n_prefix,
                                  const int32_t *suffix_tokens_opt,
                                  uint32_t n_suffix,
                                  const q4_vlocr_gen_opts_t *gopts_opt,
                                  q4_vlocr_stream_cb stream_cb,
                                  void *stream_user,
                                  q4_vlocr_result_t *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!eng || !rgba || !out_res ||
        !vl_check_rgba_dims_ok(width, height) ||
        (n_prefix > 0u && !prefix_tokens_opt) ||
        (n_suffix > 0u && !suffix_tokens_opt)) {
        return Q4_VLOCR_ERR_ARG;
    }

    q4_vlocr_strip_opts_t so;
    if (sopts_opt) so = *sopts_opt;
    else q4_vlocr_strip_opts_default(&so);

    const uint32_t full_max_px  = eng->opts.img_max_pixels ? eng->opts.img_max_pixels
                                : (eng->hdr.img_max_pixels ? eng->hdr.img_max_pixels : 1048576u);
    const uint32_t strip_max_px = (full_max_px >= 786432u) ? 786432u : full_max_px;
    const bool use_mushaf_pre   = (width >= 128u && height >= 128u && so.max_strip_height == 0u);

    q4_vlocr_mushaf_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    q4_vlocr_strip_t fallback_strips[32];
    uint32_t n_strips = 0u;
    int rc = Q4_VLOCR_OK;

    if (use_mushaf_pre) {
        rc = q4_vlocr_mushaf_preprocess_rgba(rgba, width, height, full_max_px, strip_max_px,
                                             &so, &plan);
        if (rc != Q4_VLOCR_OK) return rc;
        n_strips = plan.n_strips;
        if (n_strips <= 1u) {
            q4_vlocr_rect_t sr;
            sr.x0 = plan.page_crop_box.x0 + plan.strips[0].src_box.x0;
            sr.y0 = plan.page_crop_box.y0 + plan.strips[0].src_box.y0;
            sr.x1 = plan.page_crop_box.x0 + plan.strips[0].src_box.x1;
            sr.y1 = plan.page_crop_box.y0 + plan.strips[0].src_box.y1;
            if (sr.x0 > width)  sr.x0 = width;
            if (sr.y0 > height) sr.y0 = height;
            if (sr.x1 > width)  sr.x1 = width;
            if (sr.y1 > height) sr.y1 = height;
            const bool cropped = (sr.x0 > 0u || sr.y0 > 0u || sr.x1 < width || sr.y1 < height);

            vl_tiled_cancel_probe_t sprobe;
            sprobe.inner_cb   = stream_cb;
            sprobe.inner_user = stream_user;

            rc = q4_vlocr_recognize_rgba(eng, plan.strips[0].rgba,
                                         plan.strips[0].width, plan.strips[0].height,
                                         prefix_tokens_opt, n_prefix,
                                         suffix_tokens_opt, n_suffix,
                                         gopts_opt,
                                         (cropped && stream_cb) ? vl_tiled_cancel_probe_cb : stream_cb,
                                         (cropped && stream_cb) ? (void *)&sprobe : stream_user,
                                         out_res);
            if (rc == Q4_VLOCR_OK && cropped && out_res->text && out_res->text[0]) {
                const char *tarr[1] = { out_res->text };
                char *remapped = NULL;
                int mrc = vl_merge_grounded_json_strips(tarr, &sr, 1u, width, height, &remapped);
                if (mrc == 1 && remapped) {
                    free(out_res->text);
                    out_res->text = remapped;
                } else if (mrc < 0) {
                    q4_vlocr_result_free(out_res);
                    rc = mrc;
                }
            }
            if (rc == Q4_VLOCR_OK && cropped && stream_cb &&
                !out_res->stopped_by_cancel && out_res->text && out_res->text[0]) {
                if (vl_emit_utf8_stream_chunks(out_res->text, strlen(out_res->text),
                                               stream_cb, stream_user)) {
                    out_res->stopped_by_cancel       = true;
                    out_res->stopped_by_eos          = false;
                    out_res->stats.stopped_by_cancel = true;
                    out_res->stats.stopped_by_eos    = false;
                    eng->stats.stopped_by_cancel     = true;
                    eng->stats.stopped_by_eos        = false;
                }
            }
            q4_vlocr_mushaf_plan_free(&plan);
            return rc;
        }
    } else {
        rc = q4_vlocr_plan_vertical_strips(rgba, width, height, full_max_px, &so,
                                           fallback_strips, 32u, &n_strips);
        if (rc != Q4_VLOCR_OK) return rc;
        if (n_strips <= 1u) {
            return q4_vlocr_recognize_rgba(eng, rgba, width, height,
                                           prefix_tokens_opt, n_prefix,
                                           suffix_tokens_opt, n_suffix,
                                           gopts_opt, stream_cb, stream_user, out_res);
        }
    }

    char **strip_texts = (char **)calloc(n_strips, sizeof(char *));
    q4_vlocr_rect_t *strip_rects = (q4_vlocr_rect_t *)calloc(n_strips, sizeof(*strip_rects));
    if (!strip_texts || !strip_rects) {
        free(strip_texts);
        free(strip_rects);
        q4_vlocr_mushaf_plan_free(&plan);
        return Q4_VLOCR_ERR_OOM;
    }

    int32_t *all_toks = NULL;
    uint32_t n_all_toks = 0u;
    uint32_t cap_toks = 0u;
    q4_vlocr_stats_t agg;
    memset(&agg, 0, sizeof(agg));
    agg.load_ms           = eng->stats.load_ms;
    agg.gdn_layers        = eng->stats.gdn_layers;
    agg.gqa_layers        = eng->stats.gqa_layers;
    agg.llm_mapped_bytes  = eng->stats.llm_mapped_bytes;
    agg.state_alloc_bytes = eng->stats.state_alloc_bytes;
    agg.sha256_verified   = eng->stats.sha256_verified;
    bool all_eos = true;
    uint32_t ran_strips = 0u;

    vl_tiled_cancel_probe_t cprobe;
    cprobe.inner_cb   = stream_cb;
    cprobe.inner_user = stream_user;

    for (uint32_t s = 0u; s < n_strips; s++) {
        const uint8_t *strip_rgba = NULL;
        uint32_t sw = 0u, sh = 0u;
        q4_vlocr_rect_t srect;
        if (use_mushaf_pre) {
            strip_rgba = plan.strips[s].rgba;
            sw         = plan.strips[s].width;
            sh         = plan.strips[s].height;
            srect.x0   = plan.page_crop_box.x0 + plan.strips[s].src_box.x0;
            srect.y0   = plan.page_crop_box.y0 + plan.strips[s].src_box.y0;
            srect.x1   = plan.page_crop_box.x0 + plan.strips[s].src_box.x1;
            srect.y1   = plan.page_crop_box.y0 + plan.strips[s].src_box.y1;
            if (srect.x0 > width)  srect.x0 = width;
            if (srect.y0 > height) srect.y0 = height;
            if (srect.x1 > width)  srect.x1 = width;
            if (srect.y1 > height) srect.y1 = height;
        } else {
            const uint32_t y0 = fallback_strips[s].y0;
            sh = fallback_strips[s].y1 - y0;
            sw = width;
            strip_rgba = rgba + (size_t)y0 * (size_t)width * 4u;
            srect.x0   = 0u;
            srect.y0   = y0;
            srect.x1   = width;
            srect.y1   = fallback_strips[s].y1;
        }

        q4_vlocr_result_t sres;
        rc = q4_vlocr_recognize_rgba(eng, strip_rgba, sw, sh,
                                     prefix_tokens_opt, n_prefix,
                                     suffix_tokens_opt, n_suffix,
                                     gopts_opt,
                                     stream_cb ? vl_tiled_cancel_probe_cb : NULL,
                                     stream_cb ? &cprobe : NULL,
                                     &sres);
        if (rc != Q4_VLOCR_OK) {
            q4_vlocr_result_free(&sres);
            for (uint32_t k = 0u; k < ran_strips; k++) free(strip_texts[k]);
            free(strip_texts);
            free(strip_rects);
            free(all_toks);
            q4_vlocr_mushaf_plan_free(&plan);
            return rc;
        }

        strip_texts[ran_strips] = sres.text;
        strip_rects[ran_strips] = srect;
        sres.text = NULL;
        ran_strips++;

        if (sres.n_tokens > 0u) {
            if (sres.n_tokens > UINT32_MAX - n_all_toks) {
                q4_vlocr_result_free(&sres);
                for (uint32_t k = 0u; k < ran_strips; k++) free(strip_texts[k]);
                free(strip_texts);
                free(strip_rects);
                free(all_toks);
                q4_vlocr_mushaf_plan_free(&plan);
                return Q4_VLOCR_ERR_OOM;
            }
            const uint32_t need_toks = n_all_toks + sres.n_tokens;
            if (need_toks > cap_toks) {
                uint64_t ncap64 = cap_toks ? ((uint64_t)cap_toks * 2ULL) : 64ULL;
                while (ncap64 < (uint64_t)need_toks) ncap64 *= 2ULL;
                if (ncap64 > (uint64_t)(SIZE_MAX / sizeof(int32_t)) || ncap64 > (uint64_t)UINT32_MAX) {
                    q4_vlocr_result_free(&sres);
                    for (uint32_t k = 0u; k < ran_strips; k++) free(strip_texts[k]);
                    free(strip_texts);
                    free(strip_rects);
                    free(all_toks);
                    q4_vlocr_mushaf_plan_free(&plan);
                    return Q4_VLOCR_ERR_OOM;
                }
                int32_t *nt = (int32_t *)realloc(all_toks, (size_t)ncap64 * sizeof(int32_t));
                if (!nt) {
                    q4_vlocr_result_free(&sres);
                    for (uint32_t k = 0u; k < ran_strips; k++) free(strip_texts[k]);
                    free(strip_texts);
                    free(strip_rects);
                    free(all_toks);
                    q4_vlocr_mushaf_plan_free(&plan);
                    return Q4_VLOCR_ERR_OOM;
                }
                all_toks = nt;
                cap_toks = (uint32_t)ncap64;
            }
            memcpy(all_toks + n_all_toks, sres.token_ids, (size_t)sres.n_tokens * sizeof(int32_t));
            n_all_toks = need_toks;
        }

        agg.vit_ms           += sres.stats.vit_ms;
        agg.prefill_ms       += sres.stats.prefill_ms;
        agg.decode_ms        += sres.stats.decode_ms;
        agg.vit_tokens       += sres.stats.vit_tokens;
        agg.prompt_tokens    += sres.stats.prompt_tokens;
        agg.generated_tokens += sres.stats.generated_tokens;
        agg.vit_mapped_bytes  = sres.stats.vit_mapped_bytes;
        agg.vit_unmap_count   = sres.stats.vit_unmap_count;
        agg.n_strips          = ran_strips;
        if (!sres.stopped_by_eos) all_eos = false;
        if (sres.stopped_by_rep_guard) agg.stopped_by_rep_guard = true;
        const bool canceled = sres.stopped_by_cancel;
        q4_vlocr_result_free(&sres);
        if (canceled) {
            agg.stopped_by_cancel = true;
            all_eos = false;
            break;
        }
    }

    q4_vlocr_mushaf_plan_free(&plan);

    /* If strips emitted grounded JSON arrays, remap per-strip bboxes into full-page
     * [0, 1000) and merge into a single valid JSON array; otherwise run the anchored
     * Uthmani overlap stitcher (preserving 100% of #219 MushafStripTiler behavior!). */
    char *final_text = NULL;
    int jmerge_rc = vl_merge_grounded_json_strips((const char *const *)strip_texts,
                                                  strip_rects, ran_strips,
                                                  width, height, &final_text);
    if (jmerge_rc < 0) {
        rc = jmerge_rc;
    } else if (jmerge_rc == 0) {
        if ((so.flags & Q4_VLOCR_TILER_NO_STITCH) != 0u) {
            vl_strbuf_t raw_join = { NULL, 0u, 0u };
            for (uint32_t k = 0u; k < ran_strips; k++) {
                if (strip_texts[k] && strip_texts[k][0]) {
                    if (raw_join.len > 0u && !vl_sb_append(&raw_join, "\n", 1u)) {
                        free(raw_join.data); rc = Q4_VLOCR_ERR_OOM; break;
                    }
                    if (!vl_sb_append(&raw_join, strip_texts[k], strlen(strip_texts[k]))) {
                        free(raw_join.data); rc = Q4_VLOCR_ERR_OOM; break;
                    }
                }
            }
            if (rc == Q4_VLOCR_OK) {
                final_text = raw_join.data ? raw_join.data : (char *)calloc(1u, 1u);
                if (!final_text) rc = Q4_VLOCR_ERR_OOM;
            }
        } else {
            rc = q4_vlocr_stitch_strip_texts((const char *const *)strip_texts, ran_strips, NULL, &final_text);
        }
    }

    for (uint32_t k = 0u; k < ran_strips; k++) free(strip_texts[k]);
    free(strip_texts);
    free(strip_rects);

    if (rc != Q4_VLOCR_OK) {
        free(all_toks);
        free(final_text);
        return rc;
    }

    /* Emit deduplicated valid-UTF-8 stitched text cleanly to streaming callback
     * (skipped if caller already canceled during strip decoding) */
    if (stream_cb && !agg.stopped_by_cancel && final_text && final_text[0]) {
        if (vl_emit_utf8_stream_chunks(final_text, strlen(final_text), stream_cb, stream_user)) {
            agg.stopped_by_cancel = true;
            all_eos = false;
        }
    }

    agg.stopped_by_eos = all_eos && !agg.stopped_by_cancel && !agg.stopped_by_rep_guard;
    eng->stats = agg;
    out_res->text                 = final_text;
    out_res->token_ids            = all_toks;
    out_res->n_tokens             = n_all_toks;
    out_res->stopped_by_eos       = agg.stopped_by_eos;
    out_res->stopped_by_rep_guard = agg.stopped_by_rep_guard;
    out_res->stopped_by_cancel    = agg.stopped_by_cancel;
    out_res->stats                = agg;
    return Q4_VLOCR_OK;
}

void q4_vlocr_count_uthmani_marks(const char *utf8,
                                  q4_vlocr_uthmani_counts_t *out_counts) {
    if (!out_counts) return;
    memset(out_counts, 0, sizeof(*out_counts));
    if (!utf8) return;

    const uint8_t *s = (const uint8_t *)utf8;
    const size_t len = strlen(utf8);
    for (size_t i = 0u; i < len; ) {
        uint32_t cp = 0u;
        const uint8_t b0 = s[i];
        if (b0 < 0x80u) {
            cp = b0;
            i += 1u;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 2u <= len && (s[i + 1u] & 0xC0u) == 0x80u) {
            cp = (((uint32_t)(b0 & 0x1Fu)) << 6u) | (uint32_t)(s[i + 1u] & 0x3Fu);
            i += 2u;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 3u <= len &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u) {
            cp = (((uint32_t)(b0 & 0x0Fu)) << 12u) |
                 (((uint32_t)(s[i + 1u] & 0x3Fu)) << 6u) |
                 (uint32_t)(s[i + 2u] & 0x3Fu);
            i += 3u;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 4u <= len &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                   (s[i + 3u] & 0xC0u) == 0x80u) {
            cp = (((uint32_t)(b0 & 0x07u)) << 18u) |
                 (((uint32_t)(s[i + 1u] & 0x3Fu)) << 12u) |
                 (((uint32_t)(s[i + 2u] & 0x3Fu)) << 6u) |
                 (uint32_t)(s[i + 3u] & 0x3Fu);
            i += 4u;
        } else {
            i += 1u;
            continue;
        }

        if (cp == 0x0670u) {
            out_counts->dagger_alif++;
        } else if (cp == 0x0671u) {
            out_counts->alif_wasla++;
            out_counts->base_arabic++;
        } else if (cp == 0x06DDu) {
            out_counts->end_of_ayah++;
        } else if ((cp >= 0x064Bu && cp <= 0x065Fu) || (cp >= 0x0610u && cp <= 0x061Au)) {
            out_counts->tashkeel++;
        } else if ((cp >= 0x06D6u && cp <= 0x06DCu) || (cp >= 0x06DFu && cp <= 0x06EDu)) {
            out_counts->waqf_marks++;
        } else if (cp >= 0x0621u && cp <= 0x064Au) {
            out_counts->base_arabic++;
        }
    }
}

/* =========================================================================
 * 10. CLI & JNI Live Auto-Dispatch, Mushaf Auto-Tiling & Structured JSON
 * ========================================================================= */

q4_vlocr_container_kind_t q4_vlocr_probe_magic_mem(const uint8_t *buf, size_t len) {
    if (!buf || len < 4u) return Q4_VLOCR_CONTAINER_UNKNOWN;
    if (vl_rd_u32_le(buf) == Q4_VLOCR_MAGIC) {
        return Q4_VLOCR_CONTAINER_VLOCR;
    }
    if (len >= 8u && memcmp(buf, Q4OCR_MAGIC_STR, 8u) == 0) {
        return Q4_VLOCR_CONTAINER_WARAQA;
    }
    return Q4_VLOCR_CONTAINER_UNKNOWN;
}

int q4_vlocr_probe_file_magic(const char *path, q4_vlocr_container_kind_t *out_kind) {
    if (out_kind) *out_kind = Q4_VLOCR_CONTAINER_UNKNOWN;
    if (!path || !path[0] || !out_kind) return Q4_VLOCR_ERR_ARG;

    /* Reject symlinks (O_NOFOLLOW) and prevent indefinite FIFO hangs (O_NONBLOCK) */
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return Q4_VLOCR_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return Q4_VLOCR_ERR_FORMAT;
    }

    uint8_t magic_buf[8];
    memset(magic_buf, 0, sizeof(magic_buf));
    size_t got = 0u;
    while (got < sizeof(magic_buf)) {
        ssize_t n = pread(fd, magic_buf + got, sizeof(magic_buf) - got, (off_t)got);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return Q4_VLOCR_ERR_IO;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    close(fd);

    *out_kind = q4_vlocr_probe_magic_mem(magic_buf, got);
    return Q4_VLOCR_OK;
}

bool q4_vlocr_validate_rgba_dims(int64_t width,
                                 int64_t height,
                                 int64_t buf_len,
                                 uint32_t max_dim,
                                 uint64_t *out_bytes_opt) {
    if (out_bytes_opt) *out_bytes_opt = 0ULL;
    if (width <= 0 || height <= 0 || buf_len <= 0) return false;
    const uint64_t w64 = (uint64_t)width;
    const uint64_t h64 = (uint64_t)height;
    if (max_dim > 0u && (w64 > (uint64_t)max_dim || h64 > (uint64_t)max_dim)) return false;
    if (w64 > (UINT64_MAX / 4ULL) / h64) return false;
    const uint64_t need = w64 * h64 * 4ULL;
    if ((uint64_t)buf_len != need) return false;
    if (out_bytes_opt) *out_bytes_opt = need;
    return true;
}

bool q4_vlocr_should_auto_tile(uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) return false;
    return (uint64_t)height * 100ULL > (uint64_t)width * 135ULL;
}

void q4_vlocr_strip_opts_for_page(const q4_vlocr_header_t *hdr_opt,
                                  uint32_t width,
                                  uint32_t height,
                                  bool force_tile,
                                  uint32_t max_strips_opt,
                                  q4_vlocr_strip_opts_t *out_sopts) {
    if (!out_sopts) return;
    q4_vlocr_strip_opts_default(out_sopts);
    if (max_strips_opt > 0u) {
        out_sopts->max_strips = (max_strips_opt > 32u) ? 32u : max_strips_opt;
    }
    if (width == 0u || height == 0u) return;

    /* For real Mushaf / document pages (>= 128x128), leave max_strip_height = 0 so the
     * full C11 MushafStripTiler (crop + deskew + illum norm + diacritic-merge line
     * bands + tight X crop + anchored overlap stitching) runs automatically! */
    if (width >= 128u && height >= 128u) {
        if (force_tile) out_sopts->flags |= Q4_VLOCR_TILER_FORCE_TILE;
        return;
    }

    const uint32_t patch = (hdr_opt && hdr_opt->vit_patch_size > 0u) ? hdr_opt->vit_patch_size : 16u;
    const uint32_t merge = (hdr_opt && hdr_opt->vit_spatial_merge > 0u) ? hdr_opt->vit_spatial_merge : 2u;
    const uint32_t align = patch * merge;
    const uint32_t min_strip_h = force_tile ? ((align >= 8u) ? align : 8u)
                                            : ((align * 2u >= 16u) ? (align * 2u) : 16u);

    const uint32_t eff_max_px = (hdr_opt && hdr_opt->img_max_pixels > 0u)
                              ? hdr_opt->img_max_pixels : 1048576u;
    const uint64_t budget_h   = (((uint64_t)eff_max_px * 156ULL) / 100ULL) / (uint64_t)width;

    if ((force_tile || q4_vlocr_should_auto_tile(width, height)) &&
        height >= min_strip_h * 2u) {
        uint64_t aspect_h = (uint64_t)width;
        if (force_tile && aspect_h >= (uint64_t)height) {
            aspect_h = ((uint64_t)height + 1ULL) / 2ULL;
        }
        uint64_t target_h = (budget_h < aspect_h) ? budget_h : aspect_h;
        if (target_h < (uint64_t)min_strip_h) target_h = (uint64_t)min_strip_h;
        if (target_h >= (uint64_t)height) target_h = (uint64_t)height - 1ULL;
        if (target_h < 8ULL) target_h = 8ULL;

        out_sopts->max_strip_height = (uint32_t)target_h;
        if (target_h < 192ULL) {
            uint32_t vs = (uint32_t)(target_h / 4ULL);
            if (vs < 2u) vs = 2u;
            if (vs > 48u) vs = 48u;
            out_sopts->valley_search_px = vs;
        }
    }
}

uint64_t q4_vlocr_process_rss_bytes(void) {
#if defined(__linux__) || defined(__ANDROID__)
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) return 0ULL;
    unsigned long size_pages = 0ul, rss_pages = 0ul;
    const int n = fscanf(fp, "%lu %lu", &size_pages, &rss_pages);
    fclose(fp);
    (void)size_pages;
    if (n == 2 && rss_pages > 0ul) {
        const long ps_l = sysconf(_SC_PAGESIZE);
        const uint64_t ps = (ps_l > 0) ? (uint64_t)ps_l : 4096ULL;
        return (uint64_t)rss_pages * ps;
    }
#endif
    return 0ULL;
}

const char *q4_vlocr_family_name(uint32_t model_family) {
    switch (model_family) {
        case Q4_VLOCR_FAMILY_OVISOCR3:     return "ovisocr3";
        case Q4_VLOCR_FAMILY_NUQTA_ARABIC: return "nuqta_arabic";
        case Q4_VLOCR_FAMILY_LIGHTONOCR3:  return "lightonocr3";
        default:                           return "generic";
    }
}

static const char *vl_block_type_name(q4_vlocr_block_type_t bt) {
    switch (bt) {
        case Q4_VLOCR_BLK_HEADING: return "heading";
        case Q4_VLOCR_BLK_TABLE:   return "table";
        case Q4_VLOCR_BLK_FORMULA: return "formula";
        case Q4_VLOCR_BLK_LIST:    return "list";
        case Q4_VLOCR_BLK_CAPTION: return "caption";
        default:                   return "text";
    }
}

static size_t vl_json_utf8_next(const uint8_t *s, size_t len, size_t pos,
                                uint32_t *out_cp, bool *out_valid) {
    const uint8_t b0 = s[pos];
    *out_valid = true;
    if (b0 < 0x80u) { *out_cp = b0; return 1u; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6u) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12u) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6u)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { *out_cp = cp; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18u) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12u) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6u)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
        }
    }
    *out_valid = false;
    *out_cp    = 0xFFFDu;
    return 1u;
}

static bool vl_sb_append_str(vl_strbuf_t *sb, const char *s) {
    return vl_sb_append(sb, s, strlen(s));
}

static bool vl_sb_append_json_str(vl_strbuf_t *sb, const char *s) {
    if (!vl_sb_append(sb, "\"", 1u)) return false;
    if (s) {
        const uint8_t *p = (const uint8_t *)s;
        const size_t len = strlen(s);
        for (size_t i = 0u; i < len; ) {
            uint32_t cp = 0u;
            bool valid = true;
            const size_t adv = vl_json_utf8_next(p, len, i, &cp, &valid);
            if (!valid) {
                if (!vl_sb_append_str(sb, "\\ufffd")) return false;
            } else if (cp == '"') {
                if (!vl_sb_append_str(sb, "\\\"")) return false;
            } else if (cp == '\\') {
                if (!vl_sb_append_str(sb, "\\\\")) return false;
            } else if (cp == '\b') {
                if (!vl_sb_append_str(sb, "\\b")) return false;
            } else if (cp == '\f') {
                if (!vl_sb_append_str(sb, "\\f")) return false;
            } else if (cp == '\n') {
                if (!vl_sb_append_str(sb, "\\n")) return false;
            } else if (cp == '\r') {
                if (!vl_sb_append_str(sb, "\\r")) return false;
            } else if (cp == '\t') {
                if (!vl_sb_append_str(sb, "\\t")) return false;
            } else if (cp < 0x20u) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)cp);
                if (!vl_sb_append_str(sb, esc)) return false;
            } else if (cp >= 0x10000u) {
                const uint32_t u  = cp - 0x10000u;
                const uint32_t hi = 0xD800u + (u >> 10u);
                const uint32_t lo = 0xDC00u + (u & 0x3FFu);
                char esc[16];
                snprintf(esc, sizeof(esc), "\\u%04x\\u%04x", (unsigned int)hi, (unsigned int)lo);
                if (!vl_sb_append_str(sb, esc)) return false;
            } else {
                /* Preserve all BMP UTF-8 codepoints verbatim (100% NFC-safe Arabic/Uthmani!) */
                if (!vl_sb_append(sb, (const char *)(p + i), adv)) return false;
            }
            i += adv;
        }
    }
    return vl_sb_append(sb, "\"", 1u);
}

static inline double vl_json_safe_f64(double v) {
    if (!isfinite(v)) return 0.0;
    if (v > 1e15)  return 1e15;
    if (v < -1e15) return -1e15;
    return v;
}

char *q4_vlocr_format_result_json(const q4_vlocr_engine_t *eng_opt,
                                  const q4_vlocr_result_t *res,
                                  uint32_t page_w,
                                  uint32_t page_h,
                                  double elapsed_ms) {
    if (!res) return NULL;
    const char *text = res->text ? res->text : "";
    const uint32_t pw = (page_w > 0u) ? page_w : 1000u;
    const uint32_t ph = (page_h > 0u) ? page_h : 1000u;

    q4_vlocr_doc_t doc;
    memset(&doc, 0, sizeof(doc));
    q4_ocr_page_result_t page;
    memset(&page, 0, sizeof(page));
    if (text[0] != '\0') {
        if (q4_vlocr_parse_grounded_output(text, pw, ph, &doc) == Q4_OCR_OK) {
            (void)q4_vlocr_doc_to_page_result(&doc, &page);
        }
    }

    q4_vlocr_uthmani_counts_t uc;
    q4_vlocr_count_uthmani_marks(text, &uc);

    const uint32_t tile_count = (res->stats.n_strips > 0u) ? res->stats.n_strips : 1u;
    const double total_ms = (elapsed_ms > 0.0)
                          ? elapsed_ms
                          : (res->stats.vit_ms + res->stats.prefill_ms + res->stats.decode_ms);
    const uint64_t rss_bytes = q4_vlocr_process_rss_bytes();

    const char *family = "generic";
    char arch_safe[33];
    arch_safe[0] = '\0';
    if (eng_opt) {
        family = q4_vlocr_family_name(eng_opt->hdr.model_family);
        memcpy(arch_safe, eng_opt->hdr.arch_name, 32u);
        arch_safe[32] = '\0';
    }

    vl_strbuf_t sb = { NULL, 0u, 0u };
    char num[2048];
    bool ok = true;

    ok = ok && vl_sb_append_str(&sb, "{\"text\":") && vl_sb_append_json_str(&sb, text);
    ok = ok && vl_sb_append_str(&sb, ",\"lines\":[");
    for (uint32_t i = 0u; i < page.n_lines && ok; i++) {
        const q4_ocr_line_result_t *ln = &page.lines[i];
        if (i > 0u) ok = ok && vl_sb_append_str(&sb, ",");
        ok = ok && vl_sb_append_str(&sb, "{\"text\":") &&
             vl_sb_append_json_str(&sb, ln->text ? ln->text : "");
        snprintf(num, sizeof(num), ",\"conf\":%.4f,\"box\":[%.1f,%.1f,%.1f,%.1f]}",
                 vl_json_safe_f64((double)ln->conf),
                 vl_json_safe_f64((double)ln->box.x0), vl_json_safe_f64((double)ln->box.y0),
                 vl_json_safe_f64((double)ln->box.x1), vl_json_safe_f64((double)ln->box.y1));
        ok = ok && vl_sb_append_str(&sb, num);
    }

    ok = ok && vl_sb_append_str(&sb, "],\"blocks\":[");
    for (uint32_t i = 0u; i < doc.n_blocks && ok; i++) {
        const q4_vlocr_block_t *blk = &doc.blocks[i];
        if (i > 0u) ok = ok && vl_sb_append_str(&sb, ",");
        ok = ok && vl_sb_append_str(&sb, "{\"type\":") &&
             vl_sb_append_json_str(&sb, vl_block_type_name(blk->type));
        snprintf(num, sizeof(num),
                 ",\"bbox_norm\":[%.1f,%.1f,%.1f,%.1f],\"box_px\":[%.1f,%.1f,%.1f,%.1f],\"raw_text\":",
                 vl_json_safe_f64((double)blk->bbox_norm[0]), vl_json_safe_f64((double)blk->bbox_norm[1]),
                 vl_json_safe_f64((double)blk->bbox_norm[2]), vl_json_safe_f64((double)blk->bbox_norm[3]),
                 vl_json_safe_f64((double)blk->box_px.x0), vl_json_safe_f64((double)blk->box_px.y0),
                 vl_json_safe_f64((double)blk->box_px.x1), vl_json_safe_f64((double)blk->box_px.y1));
        ok = ok && vl_sb_append_str(&sb, num) &&
             vl_sb_append_json_str(&sb, blk->raw_text ? blk->raw_text : "") &&
             vl_sb_append_str(&sb, ",\"plain_text\":") &&
             vl_sb_append_json_str(&sb, blk->plain_text ? blk->plain_text : "") &&
             vl_sb_append_str(&sb, "}");
    }

    snprintf(num, sizeof(num),
             "],\"rotation\":0,\"elapsed_ms\":%.2f,\"load_ms\":%.2f,\"vit_ms\":%.2f,"
             "\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"rss_bytes\":%llu,"
             "\"vit_mapped_bytes\":%llu,\"vit_unmap_count\":%u,\"llm_mapped_bytes\":%llu,"
             "\"state_alloc_bytes\":%llu,\"tile_count\":%u,\"tiled\":%s,"
             "\"tokens\":%u,\"vit_tokens\":%u,\"gdn_layers\":%u,\"gqa_layers\":%u,"
             "\"stopped_by_eos\":%s,\"stopped_by_rep_guard\":%s,\"stopped_by_cancel\":%s,"
             "\"sha256_verified\":%s,\"backend\":\"q4vlocr\",\"family\":",
             vl_json_safe_f64(total_ms),
             vl_json_safe_f64(res->stats.load_ms),
             vl_json_safe_f64(res->stats.vit_ms),
             vl_json_safe_f64(res->stats.prefill_ms),
             vl_json_safe_f64(res->stats.decode_ms),
             (unsigned long long)rss_bytes,
             (unsigned long long)res->stats.vit_mapped_bytes,
             (unsigned int)res->stats.vit_unmap_count,
             (unsigned long long)res->stats.llm_mapped_bytes,
             (unsigned long long)res->stats.state_alloc_bytes,
             (unsigned int)tile_count,
             (tile_count > 1u) ? "true" : "false",
             (unsigned int)res->n_tokens,
             (unsigned int)res->stats.vit_tokens,
             (unsigned int)res->stats.gdn_layers,
             (unsigned int)res->stats.gqa_layers,
             res->stopped_by_eos ? "true" : "false",
             res->stopped_by_rep_guard ? "true" : "false",
             res->stopped_by_cancel ? "true" : "false",
             res->stats.sha256_verified ? "true" : "false");
    ok = ok && vl_sb_append_str(&sb, num) &&
         vl_sb_append_json_str(&sb, family) &&
         vl_sb_append_str(&sb, ",\"arch\":") &&
         vl_sb_append_json_str(&sb, arch_safe);

    snprintf(num, sizeof(num),
             ",\"uthmani\":{\"base_arabic\":%u,\"tashkeel\":%u,\"dagger_alif\":%u,"
             "\"alif_wasla\":%u,\"waqf_marks\":%u,\"end_of_ayah\":%u}}",
             (unsigned int)uc.base_arabic,
             (unsigned int)uc.tashkeel,
             (unsigned int)uc.dagger_alif,
             (unsigned int)uc.alif_wasla,
             (unsigned int)uc.waqf_marks,
             (unsigned int)uc.end_of_ayah);
    ok = ok && vl_sb_append_str(&sb, num);

    q4_ocr_page_result_free(&page);
    q4_vlocr_doc_free(&doc);
    if (!ok) {
        free(sb.data);
        return NULL;
    }
    return sb.data;
}

char *q4_vlocr_format_capabilities_json(const q4_vlocr_engine_t *eng_opt) {
    vl_strbuf_t sb = { NULL, 0u, 0u };
    char num[1024];
    const char *cpu_be = q4_ocr_backend_name(q4_ocr_detect_cpu_backend());
    const uint64_t rss_bytes = q4_vlocr_process_rss_bytes();
    bool ok = true;

    ok = ok && vl_sb_append_str(&sb,
        "{\"engine\":\"q4vlocr\",\"version\":1,\"container_magic\":\"Q4VO\","
        "\"legacy_magic\":\"Q4OCR001\",\"auto_dispatch\":true,\"lazy_vit_unmap\":true,"
        "\"mushaf_strip_tiling\":true,\"mushaf_anchored_stitcher\":true,"
        "\"mushaf_deskew_illum_crop\":true,\"auto_tile_aspect_ratio\":1.35,"
        "\"uthmani_nfc_preserve\":true,\"searchable_pdf_export\":true,"
        "\"verify_sha256\":true,\"verify_tensor_crc32\":true,\"cpu_backend\":");
    ok = ok && vl_sb_append_json_str(&sb, cpu_be ? cpu_be : "cpu_scalar");

    if (eng_opt) {
        char arch_safe[33];
        memcpy(arch_safe, eng_opt->hdr.arch_name, 32u);
        arch_safe[32] = '\0';
        const char *fam = q4_vlocr_family_name(eng_opt->hdr.model_family);
        ok = ok && vl_sb_append_str(&sb, ",\"loaded\":true,\"family\":") &&
             vl_sb_append_json_str(&sb, fam) &&
             vl_sb_append_str(&sb, ",\"arch\":") &&
             vl_sb_append_json_str(&sb, arch_safe);
        snprintf(num, sizeof(num),
                 ",\"llm_layers\":%u,\"gdn_layers\":%u,\"gqa_layers\":%u,\"vit_depth\":%u,"
                 "\"vocab_size\":%u,\"pruned_vocab_size\":%u,\"max_context_len\":%u,"
                 "\"img_min_pixels\":%u,\"img_max_pixels\":%u,"
                 "\"vit_mapped_bytes\":%llu,\"llm_mapped_bytes\":%llu,"
                 "\"state_alloc_bytes\":%llu,\"sha256_verified\":%s,\"rss_bytes\":%llu}",
                 (unsigned int)eng_opt->hdr.llm_num_layers,
                 (unsigned int)eng_opt->stats.gdn_layers,
                 (unsigned int)eng_opt->stats.gqa_layers,
                 (unsigned int)eng_opt->hdr.vit_depth,
                 (unsigned int)eng_opt->hdr.vocab_size,
                 (unsigned int)eng_opt->hdr.pruned_vocab_size,
                 (unsigned int)eng_opt->max_ctx,
                 (unsigned int)eng_opt->hdr.img_min_pixels,
                 (unsigned int)eng_opt->hdr.img_max_pixels,
                 (unsigned long long)eng_opt->stats.vit_mapped_bytes,
                 (unsigned long long)eng_opt->stats.llm_mapped_bytes,
                 (unsigned long long)eng_opt->stats.state_alloc_bytes,
                 eng_opt->stats.sha256_verified ? "true" : "false",
                 (unsigned long long)rss_bytes);
        ok = ok && vl_sb_append_str(&sb, num);
    } else {
        snprintf(num, sizeof(num), ",\"loaded\":false,\"rss_bytes\":%llu}",
                 (unsigned long long)rss_bytes);
        ok = ok && vl_sb_append_str(&sb, num);
    }

    if (!ok) {
        free(sb.data);
        return NULL;
    }
    return sb.data;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
