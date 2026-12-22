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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * FIPS 180-4 SHA-256
 * ========================================================================= */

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
            sha256_transform(ctx->state, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len >= 64u) {
        sha256_transform(ctx->state, p);
        p += 64u;
        len -= 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

void q4_img_sha256_final(q4_img_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    if (!ctx || !out_digest) return;
    uint64_t total_bits = ctx->total_bytes * 8ULL;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        sha256_transform(ctx->state, ctx->buf);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (uint32_t i = 0u; i < 8u; i++) {
        ctx->buf[56u + i] = (uint8_t)((total_bits >> (56u - i * 8u)) & 0xFFu);
    }
    sha256_transform(ctx->state, ctx->buf);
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
    if ((hdr->flags & Q4_IMG_FLAG_COMMERCIAL_OK) == 0u) return false;
    char spdx[33];
    memcpy(spdx, hdr->license_spdx, 32u);
    spdx[32] = '\0';
    return (strcmp(spdx, "Apache-2.0") == 0 || strcmp(spdx, "MIT") == 0);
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
    if (f->hdr.tensor_table_off > f->hdr.total_file_bytes ||
        f->hdr.total_file_bytes > f->file_size) {
        return Q4_IMG_ERR_FORMAT;
    }
    const size_t chunk_sz = 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(chunk_sz);
    if (!buf) return Q4_IMG_ERR_OOM;

    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);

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

    if (f->hdr.magic != Q4_MAGIC_IMG ||
        f->hdr.version != Q4_IMG_FMT_VERSION ||
        f->hdr.header_bytes != (uint32_t)sizeof(q4_img_header_t)) {
        set_err(err_buf, err_cap, "q4_img_file_open: bad Q4IM magic, version, or header_bytes");
        q4_img_file_close(f);
        return Q4_IMG_ERR_FORMAT;
    }

    if (f->hdr.tensor_table_off < (uint64_t)sizeof(q4_img_header_t) ||
        (f->hdr.tensor_table_off & 4095ULL) != 0ULL ||
        f->hdr.data_off < (uint64_t)sizeof(q4_img_header_t) ||
        (f->hdr.data_off & 4095ULL) != 0ULL ||
        f->hdr.tensor_table_off > f->hdr.data_off ||
        f->hdr.total_file_bytes < f->hdr.data_off ||
        f->hdr.total_file_bytes > f->file_size ||
        f->hdr.tensor_count > 65536u) {
        set_err(err_buf, err_cap, "q4_img_file_open: invalid Q4IM offsets or tensor_count");
        q4_img_file_close(f);
        return Q4_IMG_ERR_FORMAT;
    }

    const uint64_t tbl_bytes = (uint64_t)f->hdr.tensor_count * (uint64_t)sizeof(q4_img_tensor_desc_t);
    if (f->hdr.tensor_table_off > f->hdr.data_off ||
        tbl_bytes > (f->hdr.data_off - f->hdr.tensor_table_off)) {
        set_err(err_buf, err_cap, "q4_img_file_open: tensor table overlaps data section");
        q4_img_file_close(f);
        return Q4_IMG_ERR_FORMAT;
    }

    f->commercial_ok = q4_img_license_is_commercial(&f->hdr);
    if (!f->commercial_ok && !allow_byom) {
        set_err(err_buf, err_cap,
                "q4_img_file_open: blocked by Play Store Commercial License Guard "
                "(requires Apache-2.0 or MIT with COMMERCIAL_OK=1, or explicit allow_byom)");
        q4_img_file_close(f);
        return Q4_IMG_ERR_LICENSE;
    }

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
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if ((td->file_offset & 4095ULL) != 0ULL ||
                td->file_offset < f->hdr.data_off ||
                td->file_offset > f->hdr.total_file_bytes ||
                td->byte_size > (f->hdr.total_file_bytes - td->file_offset)) {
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

    /* Optional calibrated HexAnima x0->RGB preview projection matrix */
    if ((f->hdr.flags & Q4_IMG_FLAG_HAS_PREVIEW_PROJ) != 0u &&
        f->hdr.preview_proj_bytes >= 12u &&
        (f->hdr.preview_proj_bytes % sizeof(float)) == 0u &&
        f->hdr.preview_proj_bytes <= 65536u &&
        f->hdr.preview_proj_off <= f->hdr.total_file_bytes &&
        (uint64_t)f->hdr.preview_proj_bytes <= (f->hdr.total_file_bytes - f->hdr.preview_proj_off)) {
        f->preview_proj = (float *)malloc(f->hdr.preview_proj_bytes);
        if (f->preview_proj &&
            pread_all(fd, f->hdr.preview_proj_off, f->preview_proj, f->hdr.preview_proj_bytes) == Q4_IMG_OK) {
            f->preview_proj_floats = f->hdr.preview_proj_bytes / (uint32_t)sizeof(float);
        } else {
            free(f->preview_proj);
            f->preview_proj = NULL;
        }
    }

    /* Optional VAE FP32 running_mean / running_var (AutoencoderKLFlux2) */
    if ((f->hdr.flags & Q4_IMG_FLAG_HAS_VAE_BN) != 0u &&
        f->hdr.vae_bn_channels > 0u &&
        f->hdr.vae_bn_channels <= 1024u) {
        size_t vec_bytes = (size_t)f->hdr.vae_bn_channels * sizeof(float);
        if (f->hdr.vae_bn_off <= f->hdr.total_file_bytes &&
            (uint64_t)(2u * vec_bytes) <= (f->hdr.total_file_bytes - f->hdr.vae_bn_off)) {
            f->vae_bn_mean = (float *)malloc(vec_bytes);
            f->vae_bn_var  = (float *)malloc(vec_bytes);
            if (f->vae_bn_mean && f->vae_bn_var &&
                pread_all(fd, f->hdr.vae_bn_off, f->vae_bn_mean, vec_bytes) == Q4_IMG_OK &&
                pread_all(fd, f->hdr.vae_bn_off + (uint64_t)vec_bytes, f->vae_bn_var, vec_bytes) == Q4_IMG_OK) {
                /* Loaded cleanly */
            } else {
                free(f->vae_bn_mean); f->vae_bn_mean = NULL;
                free(f->vae_bn_var);  f->vae_bn_var  = NULL;
            }
        }
    }

    /* Try opening an O_DIRECT handle for zero-page-cache UFS 4.1 streaming */
#if defined(O_DIRECT)
    int odfd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (odfd >= 0) {
        f->odirect_fd = odfd;
        f->odirect_ok = true;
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
