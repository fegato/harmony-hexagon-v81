/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_loader.c — Q4IM Container Parser, FIPS 180-4 SHA-256 Verifier,
 *                   CRC32 & Play Store Commercial License Guard.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * FIPS 180-4 SHA-256 (with ARMv8-A HW Crypto SHA-256 acceleration)
 * ========================================================================= */

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
extern void q4_img_sha256_blocks_arm64(uint32_t state[8],
                                       const uint8_t *data,
                                       size_t n_blocks,
                                       const uint32_t k_tbl[64]);

static pthread_once_t g_sha2_hw_once = PTHREAD_ONCE_INIT;
static bool           g_sha2_hw_ok   = false;

static void detect_sha2_hw_once(void) {
    unsigned long hwcap = getauxval(AT_HWCAP);
    g_sha2_hw_ok = ((hwcap & HWCAP_SHA2) != 0UL);
}

static bool sha2_hw_available(void) {
    pthread_once(&g_sha2_hw_once, detect_sha2_hw_once);
    return g_sha2_hw_ok;
}
#endif

static const uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (uint32_t i = 0u; i < 64u; i++) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_sha256_k[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void sha256_process_blocks(uint32_t state[8], const uint8_t *data, size_t n_blocks) {
    if (n_blocks == 0u) return;
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    if (sha2_hw_available()) {
        q4_img_sha256_blocks_arm64(state, data, n_blocks, k_sha256_k);
        return;
    }
#endif
    for (size_t i = 0u; i < n_blocks; i++) {
        sha256_transform(state, data + i * 64u);
    }
}

void q4_img_sha256_init(q4_img_sha256_ctx_t *ctx) {
    if (!ctx) return;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->total_bytes = 0ULL;
    ctx->buf_len = 0u;
}

void q4_img_sha256_update(q4_img_sha256_ctx_t *ctx, const void *data, size_t len) {
    if (!ctx || (!data && len > 0u)) return;
    const uint8_t *p = (const uint8_t *)data;
    ctx->total_bytes += (uint64_t)len;
    if (ctx->buf_len > 0u) {
        size_t take = 64u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, p, take);
        ctx->buf_len += take;
        p += take;
        len -= take;
        if (ctx->buf_len == 64u) {
            sha256_process_blocks(ctx->state, ctx->buf, 1u);
            ctx->buf_len = 0u;
        }
    }
    if (len >= 64u) {
        size_t n_blocks = len >> 6;
        sha256_process_blocks(ctx->state, p, n_blocks);
        p += n_blocks * 64u;
        len -= n_blocks * 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

void q4_img_sha256_final(q4_img_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    if (!ctx || !out_digest) return;
    if (ctx->buf_len >= 64u) {
        memset(out_digest, 0, 32u);
        return;
    }
    uint64_t total_bits = ctx->total_bytes * 8ULL;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        sha256_process_blocks(ctx->state, ctx->buf, 1u);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (uint32_t i = 0u; i < 8u; i++) {
        ctx->buf[56u + i] = (uint8_t)((total_bits >> (56u - i * 8u)) & 0xFFu);
    }
    sha256_process_blocks(ctx->state, ctx->buf, 1u);
    for (uint32_t i = 0u; i < 8u; i++) {
        out_digest[i * 4u + 0u] = (uint8_t)((ctx->state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
}

void q4_img_sha256_buf(const void *data, size_t len, uint8_t out_digest[32]) {
    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);
    q4_img_sha256_update(&ctx, data, len);
    q4_img_sha256_final(&ctx, out_digest);
}

void q4_img_compute_file_sha256(const q4_img_header_t *hdr,
                                const uint8_t *payload,
                                size_t payload_len,
                                uint8_t out_sha[32]) {
    if (!out_sha) return;
    if (!hdr || (!payload && payload_len > 0u)) {
        memset(out_sha, 0, 32u);
        return;
    }
    uint8_t hdr_bytes[sizeof(q4_img_header_t)];
    memcpy(hdr_bytes, hdr, sizeof(hdr_bytes));
    memset(hdr_bytes + offsetof(q4_img_header_t, payload_sha256), 0, 32u);
    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);
    q4_img_sha256_update(&ctx, hdr_bytes, sizeof(hdr_bytes));
    if (payload_len > 0u) {
        q4_img_sha256_update(&ctx, payload, payload_len);
    }
    q4_img_sha256_final(&ctx, out_sha);
}

int q4_img_utf16_to_utf8(const uint16_t *u16,
                         size_t u16_len,
                         char *out_utf8,
                         size_t out_cap,
                         size_t *out_len) {
    if (out_len) *out_len = 0u;
    if ((!u16 && u16_len > 0u) || (!out_utf8 && out_cap > 0u)) {
        return Q4_IMG_ERR_ARG;
    }
    size_t pos = 0u;
    for (size_t i = 0u; i < u16_len; i++) {
        uint32_t cp = (uint32_t)u16[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1u < u16_len) {
                uint32_t lo = (uint32_t)u16[i + 1u];
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    i++;
                } else {
                    cp = 0xFFFDu;
                }
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        uint8_t enc[4];
        size_t n = 0u;
        if (cp < 0x80u) {
            enc[0] = (uint8_t)cp;
            n = 1u;
        } else if (cp < 0x800u) {
            enc[0] = (uint8_t)(0xC0u | (cp >> 6));
            enc[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
            n = 2u;
        } else if (cp < 0x10000u) {
            enc[0] = (uint8_t)(0xE0u | (cp >> 12));
            enc[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
            enc[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
            n = 3u;
        } else {
            enc[0] = (uint8_t)(0xF0u | (cp >> 18));
            enc[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
            enc[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
            enc[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
            n = 4u;
        }
        if (out_utf8) {
            if (pos + n + 1u > out_cap) {
                if (out_cap > 0u) out_utf8[0] = '\0';
                return Q4_IMG_ERR_OOM;
            }
            memcpy(out_utf8 + pos, enc, n);
        }
        pos += n;
    }
    if (out_utf8) {
        if (pos + 1u > out_cap) {
            if (out_cap > 0u) out_utf8[0] = '\0';
            return Q4_IMG_ERR_OOM;
        }
        out_utf8[pos] = '\0';
    }
    if (out_len) *out_len = pos;
    return Q4_IMG_OK;
}

/* =========================================================================
 * IEEE 802.3 CRC32, BF16 Helpers & Monotonic Clock
 * ========================================================================= */

uint32_t q4_img_crc32(uint32_t crc_init, const uint8_t *data, size_t len) {
    uint32_t c = crc_init ^ 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

float q4_img_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t q4_img_f32_to_bf16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16u) | 0x0040u); /* quiet NaN */
    }
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb; /* round-to-nearest-even */
    return (uint16_t)(u >> 16u);
}

uint64_t q4_img_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

uint64_t q4_img_mem_available_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "rb");
    if (!fp) return 0ULL;
    char line[256];
    uint64_t avail_kb = 0ULL;
    while (fgets(line, (int)sizeof(line), fp)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long kb = 0ULL;
            if (sscanf(line + 13, "%llu", &kb) == 1) {
                avail_kb = (uint64_t)kb;
            }
            break;
        }
    }
    fclose(fp);
    return avail_kb * 1024ULL;
}

uint64_t q4_img_mem_total_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "rb");
    if (!fp) return 0ULL;
    char line[256];
    uint64_t total_kb = 0ULL;
    while (fgets(line, (int)sizeof(line), fp)) {
        if (strncmp(line, "MemTotal:", 9) == 0) {
            unsigned long long kb = 0ULL;
            if (sscanf(line + 9, "%llu", &kb) == 1) {
                total_kb = (uint64_t)kb;
            }
            break;
        }
    }
    fclose(fp);
    return total_kb * 1024ULL;
}

bool q4_img_should_auto_path_a_strict(uint64_t mem_total_bytes,
                                      uint64_t mem_avail_bytes,
                                      int32_t cache_budget_mb) {
    if (cache_budget_mb < 0) return true;
    if (cache_budget_mb > 0) return false;
    const uint64_t k_ten_gb_mib    = 10000ULL * 1024ULL * 1024ULL;
    const uint64_t k_tight_avail_b =  4500ULL * 1024ULL * 1024ULL;
    if (mem_total_bytes > 0ULL && mem_total_bytes < k_ten_gb_mib) return true;
    if (mem_avail_bytes > 0ULL && mem_avail_bytes < k_tight_avail_b) return true;
    return false;
}

bool q4_img_is_low_ram_device(void) {
    return q4_img_should_auto_path_a_strict(q4_img_mem_total_bytes(),
                                            q4_img_mem_available_bytes(),
                                            0);
}

/* =========================================================================
 * Q4IM Commercial License Guard & Binary Loader
 * ========================================================================= */

static void set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) {
        snprintf(buf, cap, "%s", msg ? msg : "");
    }
}

bool q4_img_license_is_commercial(const q4_img_header_t *hdr) {
    if (!hdr) return false;
    if (hdr->arch_id == (uint32_t)Q4_IMG_ARCH_QWEN_IMAGE_21 ||
        hdr->arch_id == (uint32_t)Q4_IMG_ARCH_VAE_QWEN21_RGBA ||
        hdr->arch_id == (uint32_t)Q4_IMG_ARCH_QWEN3_VL_8B_TE) {
        return false;
    }
    if ((hdr->flags & Q4_IMG_FLAG_COMMERCIAL_OK) == 0u) return false;
    char spdx[33];
    memcpy(spdx, hdr->license_spdx, 32u);
    spdx[32] = '\0';
    return (strcmp(spdx, "Apache-2.0") == 0 || strcmp(spdx, "MIT") == 0);
}

int q4_img_validate_header(const q4_img_header_t *hdr,
                           uint64_t file_size,
                           bool allow_byom,
                           char *err_buf,
                           size_t err_cap) {
    if (!hdr) {
        set_err(err_buf, err_cap, "q4_img_validate_header: invalid argument");
        return Q4_IMG_ERR_ARG;
    }
    if (file_size < (uint64_t)sizeof(q4_img_header_t)) {
        set_err(err_buf, err_cap, "q4_img_file_open: file too small for 4096B Q4IM header");
        return Q4_IMG_ERR_FORMAT;
    }
    if (hdr->magic != Q4_MAGIC_IMG ||
        hdr->version != Q4_IMG_FMT_VERSION ||
        hdr->header_bytes != (uint32_t)sizeof(q4_img_header_t)) {
        set_err(err_buf, err_cap, "q4_img_file_open: bad Q4IM magic, version, or header_bytes");
        return Q4_IMG_ERR_FORMAT;
    }
    if (hdr->tensor_table_off < (uint64_t)sizeof(q4_img_header_t) ||
        (hdr->tensor_table_off & 4095ULL) != 0ULL ||
        hdr->data_off < (uint64_t)sizeof(q4_img_header_t) ||
        (hdr->data_off & 4095ULL) != 0ULL ||
        hdr->tensor_table_off > hdr->data_off ||
        hdr->total_file_bytes < hdr->data_off ||
        hdr->total_file_bytes > file_size ||
        hdr->tensor_count > 65536u) {
        set_err(err_buf, err_cap, "q4_img_file_open: invalid Q4IM offsets or tensor_count");
        return Q4_IMG_ERR_FORMAT;
    }
    const uint64_t tbl_bytes = (uint64_t)hdr->tensor_count * (uint64_t)sizeof(q4_img_tensor_desc_t);
    if (tbl_bytes > (hdr->data_off - hdr->tensor_table_off)) {
        set_err(err_buf, err_cap, "q4_img_file_open: tensor table overlaps data section");
        return Q4_IMG_ERR_FORMAT;
    }
    if (!q4_img_license_is_commercial(hdr) && !allow_byom) {
        set_err(err_buf, err_cap,
                "q4_img_file_open: blocked by Play Store Commercial License Guard "
                "(requires Apache-2.0 or MIT with COMMERCIAL_OK=1, or explicit allow_byom)");
        return Q4_IMG_ERR_LICENSE;
    }
    if ((hdr->flags & Q4_IMG_FLAG_HAS_PREVIEW_PROJ) != 0u) {
        if (hdr->preview_proj_bytes < 12u ||
            (hdr->preview_proj_bytes % sizeof(float)) != 0u ||
            hdr->preview_proj_bytes > 65536u ||
            hdr->preview_proj_off < hdr->data_off ||
            hdr->preview_proj_off < (uint64_t)sizeof(q4_img_header_t) ||
            hdr->preview_proj_off > hdr->total_file_bytes ||
            (uint64_t)hdr->preview_proj_bytes > (hdr->total_file_bytes - hdr->preview_proj_off)) {
            set_err(err_buf, err_cap, "q4_img_file_open: invalid preview_proj offset or size");
            return Q4_IMG_ERR_FORMAT;
        }
    }
    if ((hdr->flags & Q4_IMG_FLAG_HAS_VAE_BN) != 0u) {
        if (hdr->vae_bn_channels == 0u ||
            hdr->vae_bn_channels > 1024u ||
            hdr->vae_bn_off < hdr->data_off ||
            hdr->vae_bn_off < (uint64_t)sizeof(q4_img_header_t) ||
            hdr->vae_bn_off > hdr->total_file_bytes) {
            set_err(err_buf, err_cap, "q4_img_file_open: invalid vae_bn offset or channel count");
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t vec_bytes = (uint64_t)hdr->vae_bn_channels * (uint64_t)sizeof(float);
        if ((2ULL * vec_bytes) > (hdr->total_file_bytes - hdr->vae_bn_off)) {
            set_err(err_buf, err_cap, "q4_img_file_open: vae_bn exceeds total_file_bytes");
            return Q4_IMG_ERR_FORMAT;
        }
    }
    return Q4_IMG_OK;
}

int q4_img_validate_tensor_desc(const q4_img_header_t *hdr,
                                const q4_img_tensor_desc_t *td) {
    if (!hdr || !td) return Q4_IMG_ERR_ARG;
    if (hdr->total_file_bytes < hdr->data_off) return Q4_IMG_ERR_FORMAT;
    if ((td->file_offset & 4095ULL) != 0ULL ||
        td->file_offset < hdr->data_off ||
        td->file_offset > hdr->total_file_bytes ||
        td->byte_size > (hdr->total_file_bytes - td->file_offset)) {
        return Q4_IMG_ERR_FORMAT;
    }
    return Q4_IMG_OK;
}

static int pread_all(int fd, uint64_t off, void *dst, size_t len) {
    if (off > (uint64_t)INT64_MAX || (uint64_t)len > ((uint64_t)INT64_MAX - off)) {
        return Q4_IMG_ERR_FORMAT;
    }
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_IMG_ERR_IO;
        }
        if (r == 0) return Q4_IMG_ERR_IO;
        done += (size_t)r;
    }
    return Q4_IMG_OK;
}

int q4_img_file_read_exact(const q4_img_file_t *f,
                           uint64_t offset,
                           void *dst,
                           size_t bytes) {
    if (!f || f->fd < 0 || (!dst && bytes > 0u)) return Q4_IMG_ERR_ARG;
    if (offset > f->file_size || (uint64_t)bytes > (f->file_size - offset)) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (bytes == 0u) return Q4_IMG_OK;
    return pread_all(f->fd, offset, dst, bytes);
}

/* Reusable 4 MiB 4096B-aligned anonymous bounce buffer for Android 16 VM_PFNMAP
 * DMA-BUF destinations (fixes NG-ODIR-DMABUF #91 EFAULT without page-cache bloat!). */
#define Q4_IMG_OD_BOUNCE_BYTES (4u * 1024u * 1024u)
static pthread_mutex_t g_od_bounce_mu = PTHREAD_MUTEX_INITIALIZER;
static uint8_t        *g_od_bounce_buf = NULL;

static uint8_t *od_acquire_bounce(bool *out_owned, size_t *out_cap) {
    *out_owned = false;
    *out_cap   = 0u;
    if (pthread_mutex_trylock(&g_od_bounce_mu) == 0) {
        if (!g_od_bounce_buf) {
            void *mem = NULL;
            if (posix_memalign(&mem, 4096u, Q4_IMG_OD_BOUNCE_BYTES) == 0 && mem) {
                g_od_bounce_buf = (uint8_t *)mem;
            }
        }
        if (g_od_bounce_buf) {
            *out_cap = Q4_IMG_OD_BOUNCE_BYTES;
            return g_od_bounce_buf;
        }
        pthread_mutex_unlock(&g_od_bounce_mu);
    }
    void *tmp = NULL;
    const size_t fallback_sz = 2u * 1024u * 1024u;
    if (posix_memalign(&tmp, 4096u, fallback_sz) == 0 && tmp) {
        *out_owned = true;
        *out_cap   = fallback_sz;
        return (uint8_t *)tmp;
    }
    return NULL;
}

static void od_release_bounce(uint8_t *buf, bool owned) {
    if (!buf) return;
    if (owned) free(buf);
    else       pthread_mutex_unlock(&g_od_bounce_mu);
}

int q4_img_file_read_direct(const q4_img_file_t *f,
                            uint64_t offset,
                            void *dst,
                            size_t bytes) {
    if (!f || f->fd < 0 || (!dst && bytes > 0u)) return Q4_IMG_ERR_ARG;
    if (offset > f->file_size || (uint64_t)bytes > (f->file_size - offset)) {
        return Q4_IMG_ERR_FORMAT;
    }
    if (bytes == 0u) return Q4_IMG_OK;

    uint8_t *p = (uint8_t *)dst;
    size_t done = 0u;
    const size_t full_aligned = bytes & ~((size_t)4095u);
    if (f->odirect_ok && f->odirect_fd >= 0 && full_aligned > 0u &&
        (offset & 4095ULL) == 0ULL) {
        bool use_bounce = ((((uintptr_t)dst) & 4095u) != 0u);
        if (!use_bounce) {
            while (done < full_aligned) {
                size_t step = full_aligned - done;
                if (step > Q4_IMG_STREAM_CHUNK_BYTES) step = Q4_IMG_STREAM_CHUNK_BYTES;
                step &= ~((size_t)4095u);
                if (step == 0u) break;
                ssize_t r = pread(f->odirect_fd, p + done, step, (off_t)(offset + (uint64_t)done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EFAULT) {
                        /* Android 16 VM_PFNMAP rpcmem DMA-BUF: switch to 4 MiB O_DIRECT bounce! */
                        use_bounce = true;
                        break;
                    }
                    break; /* transparent fallback to buffered fd (e.g. tmpfs EINVAL) */
                }
                if (r == 0) break;
                done += (size_t)r;
                if ((done & 4095u) != 0u) break;
            }
        }
        if (use_bounce && done < full_aligned && (done & 4095u) == 0u) {
            bool owned = false;
            size_t bcap = 0u;
            uint8_t *bounce = od_acquire_bounce(&owned, &bcap);
            if (bounce && bcap >= 4096u) {
                while (done < full_aligned) {
                    size_t step = full_aligned - done;
                    if (step > bcap) step = bcap;
                    step &= ~((size_t)4095u);
                    if (step == 0u) break;
                    ssize_t r = pread(f->odirect_fd, bounce, step, (off_t)(offset + (uint64_t)done));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (r == 0) break;
                    memcpy(p + done, bounce, (size_t)r);
                    done += (size_t)r;
                    if ((done & 4095u) != 0u) break;
                }
                od_release_bounce(bounce, owned);
            }
        }
    }
    if (done < bytes) {
        return pread_all(f->fd, offset + (uint64_t)done, p + done, bytes - done);
    }
    return Q4_IMG_OK;
}

int q4_img_file_verify_payload_sha256(const q4_img_file_t *f) {
    if (!f || f->fd < 0) return Q4_IMG_ERR_ARG;
    if (f->hdr.tensor_table_off < (uint64_t)sizeof(q4_img_header_t) ||
        f->hdr.tensor_table_off > f->hdr.total_file_bytes ||
        f->hdr.total_file_bytes > f->file_size) {
        return Q4_IMG_ERR_FORMAT;
    }
    /* Reject all-zero payload_sha256 digests */
    uint8_t any_nz = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        any_nz |= f->hdr.payload_sha256[i];
    }
    if (any_nz == 0u) return Q4_IMG_ERR_SHA256;

    const size_t chunk_sz = 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk_sz);
    if (!buf) return Q4_IMG_ERR_OOM;

    /* Authenticate the 4096-byte Q4IM header (with payload_sha256 zeroed) when
     * Q4_IMG_FLAG_HDR_AUTH_SHA256 is set (v3.0.1+ packs, #126). Stripping the
     * flag on a header-authenticated pack cannot downgrade because
     * SHA256(payload) != SHA256(hdr_zeroed || payload). Legacy v3.0.0 HF packs
     * verify payload_sha256 over [tensor_table_off .. total_file_bytes) while
     * full-file SHA-256 pinning covers all header bytes on download. */
    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);
    if ((f->hdr.flags & Q4_IMG_FLAG_HDR_AUTH_SHA256) != 0u) {
        uint8_t hdr_bytes[sizeof(q4_img_header_t)];
        memcpy(hdr_bytes, &f->hdr, sizeof(hdr_bytes));
        memset(hdr_bytes + offsetof(q4_img_header_t, payload_sha256), 0, 32u);
        q4_img_sha256_update(&ctx, hdr_bytes, sizeof(hdr_bytes));
    }

    uint64_t off = f->hdr.tensor_table_off;
    uint64_t rem = f->hdr.total_file_bytes - off;
    int rc = Q4_IMG_OK;
    while (rem > 0ULL) {
        size_t take = (rem > (uint64_t)chunk_sz) ? chunk_sz : (size_t)rem;
        rc = pread_all(f->fd, off, buf, take);
        if (rc != Q4_IMG_OK) break;
        q4_img_sha256_update(&ctx, buf, take);
        off += (uint64_t)take;
        rem -= (uint64_t)take;
    }
    free(buf);
    if (rc != Q4_IMG_OK) return rc;

    uint8_t got[32];
    q4_img_sha256_final(&ctx, got);
    /* Constant-time digest compare */
    uint8_t diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        diff |= (uint8_t)(got[i] ^ f->hdr.payload_sha256[i]);
    }
    return (diff == 0u) ? Q4_IMG_OK : Q4_IMG_ERR_SHA256;
}

int q4_img_file_open(const char *path,
                     bool verify_sha256,
                     bool allow_byom,
                     q4_img_file_t **out_file,
                     char *err_buf,
                     size_t err_cap) {
    if (out_file) *out_file = NULL;
    set_err(err_buf, err_cap, "");
    if (!path || !path[0] || !out_file) {
        set_err(err_buf, err_cap, "q4_img_file_open: invalid argument");
        return Q4_IMG_ERR_ARG;
    }

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        set_err(err_buf, err_cap, "q4_img_file_open: failed to open .q4img file");
        return Q4_IMG_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(q4_img_header_t)) {
        close(fd);
        set_err(err_buf, err_cap, "q4_img_file_open: file too small for 4096B Q4IM header");
        return Q4_IMG_ERR_FORMAT;
    }

    void *f_mem = NULL;
    if (posix_memalign(&f_mem, 4096u, sizeof(q4_img_file_t)) != 0 || !f_mem) {
        close(fd);
        set_err(err_buf, err_cap, "q4_img_file_open: out of memory");
        return Q4_IMG_ERR_OOM;
    }
    memset(f_mem, 0, sizeof(q4_img_file_t));
    q4_img_file_t *f = (q4_img_file_t *)f_mem;
    snprintf(f->path, sizeof(f->path), "%s", path);
    f->fd         = fd;
    f->odirect_fd = -1;
    f->file_size  = (uint64_t)st.st_size;

    if (pread_all(fd, 0ULL, &f->hdr, sizeof(f->hdr)) != Q4_IMG_OK) {
        set_err(err_buf, err_cap, "q4_img_file_open: failed to read 4096B Q4IM header");
        q4_img_file_close(f);
        return Q4_IMG_ERR_IO;
    }

    int hrc = q4_img_validate_header(&f->hdr, f->file_size, allow_byom, err_buf, err_cap);
    if (hrc != Q4_IMG_OK) {
        q4_img_file_close(f);
        return hrc;
    }
    f->commercial_ok = q4_img_license_is_commercial(&f->hdr);
    const uint64_t tbl_bytes = (uint64_t)f->hdr.tensor_count * (uint64_t)sizeof(q4_img_tensor_desc_t);

    if (f->hdr.tensor_count > 0u) {
        void *t_mem = NULL;
        if (posix_memalign(&t_mem, _Alignof(q4_img_tensor_desc_t), (size_t)tbl_bytes) != 0 || !t_mem) {
            set_err(err_buf, err_cap, "q4_img_file_open: OOM allocating tensor table");
            q4_img_file_close(f);
            return Q4_IMG_ERR_OOM;
        }
        memset(t_mem, 0, (size_t)tbl_bytes);
        f->tensors = (q4_img_tensor_desc_t *)t_mem;
        if (pread_all(fd, f->hdr.tensor_table_off, f->tensors, (size_t)tbl_bytes) != Q4_IMG_OK) {
            set_err(err_buf, err_cap, "q4_img_file_open: failed to read tensor descriptors");
            q4_img_file_close(f);
            return Q4_IMG_ERR_IO;
        }
        f->tensor_count = f->hdr.tensor_count;

        /* Validate every descriptor fits inside [data_off, total_file_bytes] and is 4096B aligned */
        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            if (q4_img_validate_tensor_desc(&f->hdr, &f->tensors[i]) != Q4_IMG_OK) {
                set_err(err_buf, err_cap, "q4_img_file_open: tensor descriptor offset/size out of bounds");
                q4_img_file_close(f);
                return Q4_IMG_ERR_FORMAT;
            }
        }
    }

    if (verify_sha256) {
        int src = q4_img_file_verify_payload_sha256(f);
        if (src != Q4_IMG_OK) {
            set_err(err_buf, err_cap, "q4_img_file_open: payload_sha256 verification failed");
            q4_img_file_close(f);
            return src;
        }
        f->sha256_verified = true;
    }

    /* Optional calibrated HexAnima x0->RGB preview projection matrix (validated by q4_img_validate_header) */
    if ((f->hdr.flags & Q4_IMG_FLAG_HAS_PREVIEW_PROJ) != 0u) {
        f->preview_proj = (float *)malloc(f->hdr.preview_proj_bytes);
        if (!f->preview_proj) {
            set_err(err_buf, err_cap, "q4_img_file_open: OOM allocating preview_proj");
            q4_img_file_close(f);
            return Q4_IMG_ERR_OOM;
        }
        if (pread_all(fd, f->hdr.preview_proj_off, f->preview_proj, f->hdr.preview_proj_bytes) != Q4_IMG_OK) {
            set_err(err_buf, err_cap, "q4_img_file_open: failed to read preview_proj");
            q4_img_file_close(f);
            return Q4_IMG_ERR_IO;
        }
        f->preview_proj_floats = f->hdr.preview_proj_bytes / (uint32_t)sizeof(float);
    }

    /* Optional VAE FP32 running_mean / running_var (AutoencoderKLFlux2; validated by q4_img_validate_header) */
    if ((f->hdr.flags & Q4_IMG_FLAG_HAS_VAE_BN) != 0u) {
        const size_t vec_bytes = (size_t)f->hdr.vae_bn_channels * sizeof(float);
        f->vae_bn_mean = (float *)malloc(vec_bytes);
        f->vae_bn_var  = (float *)malloc(vec_bytes);
        if (!f->vae_bn_mean || !f->vae_bn_var) {
            set_err(err_buf, err_cap, "q4_img_file_open: OOM allocating vae_bn");
            q4_img_file_close(f);
            return Q4_IMG_ERR_OOM;
        }
        if (pread_all(fd, f->hdr.vae_bn_off, f->vae_bn_mean, vec_bytes) != Q4_IMG_OK ||
            pread_all(fd, f->hdr.vae_bn_off + (uint64_t)vec_bytes, f->vae_bn_var, vec_bytes) != Q4_IMG_OK) {
            set_err(err_buf, err_cap, "q4_img_file_open: failed to read vae_bn");
            q4_img_file_close(f);
            return Q4_IMG_ERR_IO;
        }
    }

    /* Try opening an O_DIRECT handle for zero-page-cache UFS 4.1 streaming,
     * verifying inode identity to prevent path TOCTOU swaps. */
#if defined(O_DIRECT)
    int odfd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (odfd >= 0) {
        struct stat ost;
        if (fstat(odfd, &ost) == 0 &&
            ost.st_dev == st.st_dev &&
            ost.st_ino == st.st_ino &&
            ost.st_size == st.st_size) {
            f->odirect_fd = odfd;
            f->odirect_ok = true;
        } else {
            close(odfd);
        }
    }
#endif

    *out_file = f;
    return Q4_IMG_OK;
}

void q4_img_file_close(q4_img_file_t *f) {
    if (!f) return;
    if (f->odirect_fd >= 0) close(f->odirect_fd);
    if (f->fd >= 0) close(f->fd);
    free(f->tensors);
    free(f->preview_proj);
    free(f->vae_bn_mean);
    free(f->vae_bn_var);
    free(f);
}

const q4_img_tensor_desc_t *q4_img_file_find_tensor(const q4_img_file_t *f,
                                                    uint32_t role_id,
                                                    int16_t block_id) {
    if (!f || !f->tensors) return NULL;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        if (f->tensors[i].role_id == role_id && f->tensors[i].block_id == block_id) {
            return &f->tensors[i];
        }
    }
    return NULL;
}

/* =========================================================================
 * App-Private Verified-Pack Stamp Cache (#83)
 * ========================================================================= */

#define Q4_IMG_VSTAMP_MAGIC   0x53563451u /* "Q4VS" */
#define Q4_IMG_VSTAMP_VERSION 1u

typedef struct q4_img_verify_stamp {
    uint32_t magic;
    uint32_t version;
    uint64_t st_dev;
    uint64_t st_ino;
    uint64_t st_size;
    int64_t  mtim_sec;
    int64_t  mtim_nsec;
    uint8_t  hdr_sha256[32];
    uint8_t  stamp_sha256[32];
} q4_img_verify_stamp_t;

static _Atomic uint32_t g_vstamp_seq = 0u;

static bool vcache_path_is_forbidden_tmp(const char *path) {
    if (!path || !path[0]) return true;
    static const char *const k_bad[] = { "/tmp", "/var/tmp", "/data/local/tmp" };
    for (size_t i = 0u; i < sizeof(k_bad) / sizeof(k_bad[0]); i++) {
        const size_t n = strlen(k_bad[i]);
        if (strncmp(path, k_bad[i], n) == 0 && (path[n] == '\0' || path[n] == '/')) {
            return true;
        }
    }
    if (strstr(path, "/../") != NULL || strcmp(path, "..") == 0) return true;
    const size_t plen = strlen(path);
    if (plen >= 3u && strcmp(path + plen - 3u, "/..") == 0) return true;
    if (plen >= 3u && strncmp(path, "../", 3u) == 0) return true;
    return false;
}

static bool vcache_verify_private_dir(const char *dir, bool create_if_missing) {
    if (vcache_path_is_forbidden_tmp(dir)) return false;
    if (create_if_missing) {
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
            return false;
        }
    }
    struct stat st;
    if (lstat(dir, &st) != 0) return false;
    if (!S_ISDIR(st.st_mode)) return false;
    if (st.st_uid != getuid()) return false;
    if ((st.st_mode & 0022) != 0) return false;
    if (access(dir, R_OK | W_OK | X_OK) != 0) return false;
    return true;
}

bool q4_img_verify_cache_resolve_dir(const char *dit_path,
                                     char *out_dir,
                                     size_t out_cap,
                                     bool create_if_missing) {
    if (!out_dir || out_cap < 8u) return false;
    out_dir[0] = '\0';

    const char *env_dir = getenv("HARMONY_IMAGE_VERIFY_CACHE_DIR");
    if (env_dir && env_dir[0]) {
        if (!vcache_verify_private_dir(env_dir, create_if_missing)) return false;
        int n = snprintf(out_dir, out_cap, "%s", env_dir);
        return (n > 0 && (size_t)n < out_cap);
    }

    if (dit_path && dit_path[0]) {
        const char *slash = strrchr(dit_path, '/');
        if (slash && slash > dit_path) {
            const size_t plen = (size_t)(slash - dit_path);
            if (plen < 448u) {
                char parent[448];
                memcpy(parent, dit_path, plen);
                parent[plen] = '\0';
                if (vcache_verify_private_dir(parent, false)) {
                    char cand[512];
                    int n = snprintf(cand, sizeof(cand), "%s/.q4img_verify_cache", parent);
                    if (n > 0 && (size_t)n < sizeof(cand) &&
                        vcache_verify_private_dir(cand, create_if_missing)) {
                        int m = snprintf(out_dir, out_cap, "%s", cand);
                        return (m > 0 && (size_t)m < out_cap);
                    }
                }
            }
        }
    }
    return false;
}

static bool vcache_stamp_path(const char *cache_dir,
                              const char *pack_path,
                              char *out_path,
                              size_t out_cap) {
    if (!cache_dir || !pack_path || !out_path || out_cap < 64u) return false;
    uint8_t digest[32] = {0};
    q4_img_sha256_buf(pack_path, strlen(pack_path), digest);
    char hex[33];
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < 16u; i++) {
        hex[i * 2u + 0u] = k_hex[(digest[i] >> 4) & 0x0Fu];
        hex[i * 2u + 1u] = k_hex[digest[i] & 0x0Fu];
    }
    hex[32] = '\0';
    int n = snprintf(out_path, out_cap, "%s/v%u_%s.stamp",
                     cache_dir, Q4_IMG_VSTAMP_VERSION, hex);
    return (n > 0 && (size_t)n < out_cap);
}

static bool vcache_compute_fingerprint(const char *pack_path, q4_img_verify_stamp_t *out) {
    if (!pack_path || !pack_path[0] || !out) return false;
    memset(out, 0, sizeof(*out));
    int fd = open(pack_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)sizeof(q4_img_header_t)) {
        close(fd);
        return false;
    }
    uint8_t hdr_raw[sizeof(q4_img_header_t)];
    if (pread_all(fd, 0ULL, hdr_raw, sizeof(hdr_raw)) != Q4_IMG_OK) {
        close(fd);
        return false;
    }
    close(fd);

    out->magic     = Q4_IMG_VSTAMP_MAGIC;
    out->version   = Q4_IMG_VSTAMP_VERSION;
    out->st_dev    = (uint64_t)st.st_dev;
    out->st_ino    = (uint64_t)st.st_ino;
    out->st_size   = (uint64_t)st.st_size;
    out->mtim_sec  = (int64_t)st.st_mtim.tv_sec;
    out->mtim_nsec = (int64_t)st.st_mtim.tv_nsec;
    q4_img_sha256_buf(hdr_raw, sizeof(hdr_raw), out->hdr_sha256);
    q4_img_sha256_buf(out, offsetof(q4_img_verify_stamp_t, stamp_sha256), out->stamp_sha256);
    return true;
}

bool q4_img_verify_cache_check(const char *cache_dir, const char *pack_path) {
    if (!vcache_verify_private_dir(cache_dir, false)) return false;
    char spath[640];
    if (!vcache_stamp_path(cache_dir, pack_path, spath, sizeof(spath))) return false;

    q4_img_verify_stamp_t want;
    if (!vcache_compute_fingerprint(pack_path, &want)) return false;

    int fd = open(spath, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat sst;
    if (fstat(fd, &sst) != 0 ||
        !S_ISREG(sst.st_mode) ||
        sst.st_uid != getuid() ||
        (sst.st_mode & 0777) != 0600 ||
        sst.st_size != (off_t)sizeof(q4_img_verify_stamp_t)) {
        close(fd);
        return false;
    }
    q4_img_verify_stamp_t got;
    int rc = pread_all(fd, 0ULL, &got, sizeof(got));
    close(fd);
    if (rc != Q4_IMG_OK) return false;

    if (got.magic != Q4_IMG_VSTAMP_MAGIC || got.version != Q4_IMG_VSTAMP_VERSION) {
        return false;
    }
    uint8_t expect_self[32];
    q4_img_sha256_buf(&got, offsetof(q4_img_verify_stamp_t, stamp_sha256), expect_self);
    uint8_t diff = 0u;
    for (size_t i = 0u; i < 32u; i++) {
        diff |= (uint8_t)(got.stamp_sha256[i] ^ expect_self[i]);
        diff |= (uint8_t)(got.hdr_sha256[i]   ^ want.hdr_sha256[i]);
    }
    if (diff != 0u) return false;

    return (got.st_dev    == want.st_dev &&
            got.st_ino    == want.st_ino &&
            got.st_size   == want.st_size &&
            got.mtim_sec  == want.mtim_sec &&
            got.mtim_nsec == want.mtim_nsec);
}

bool q4_img_verify_cache_record(const char *cache_dir, const char *pack_path) {
    if (!vcache_verify_private_dir(cache_dir, true)) return false;
    char spath[640];
    if (!vcache_stamp_path(cache_dir, pack_path, spath, sizeof(spath))) return false;

    q4_img_verify_stamp_t stamp;
    if (!vcache_compute_fingerprint(pack_path, &stamp)) return false;

    const uint32_t seq = atomic_fetch_add_explicit(&g_vstamp_seq, 1u, memory_order_relaxed);
    char tpath[704];
    int n = snprintf(tpath, sizeof(tpath), "%s.tmp.%ld.%u", spath, (long)getpid(), seq);
    if (n <= 0 || (size_t)n >= sizeof(tpath)) return false;

    int fd = open(tpath, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    (void)fchmod(fd, 0600);

    const uint8_t *p = (const uint8_t *)&stamp;
    size_t written = 0u;
    bool ok = true;
    while (written < sizeof(stamp)) {
        ssize_t w = write(fd, p + written, sizeof(stamp) - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        written += (size_t)w;
    }
    if (close(fd) != 0) ok = false;
    if (!ok || rename(tpath, spath) != 0) {
        (void)unlink(tpath);
        return false;
    }
    return true;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
