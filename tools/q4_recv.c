/*
 * q4_recv.c - Zero-dependency, resumable, SHA-256-verified fast LAN file receiver
 * for Android 16 ARM64 (SM8850) and Linux hosts.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Bypasses Wireless ADB TLS bottleneck (~5 MB/s) via parallel TCP streams,
 * 4KB-aligned buffers, crash-safe .q4part chunk bitmaps, per-chunk + full-file
 * SHA-256 verification, and streaming page-cache eviction (sync_file_range +
 * posix_fadvise(POSIX_FADV_DONTNEED)) so writing 40+ GB never triggers lmkd.
 *
 * Modes:
 *   q4_recv pull <host:port> <remote_name> <dest_path> [opts]   (HTTP/1.1 Range)
 *   q4_recv listen <port> <dest_dir> [opts]                     (raw binary TCP)
 *   q4_recv sha256 <path>                                       (cache-clean SHA-256)
 *   q4_recv selftest                                            (FIPS 180-4 KAT)
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* ------------------------------------------------------------------------- */
/* Constants & Wire Protocol                                                 */
/* ------------------------------------------------------------------------- */

#define Q4PART_MAGIC        0x54503451u /* "Q4PT" */
#define Q4PART_VERSION      1u

#define Q4FT_MAGIC          0x54463451u /* "Q4FT" */
#define Q4FT_VERSION        1u

#define Q4FT_OP_INIT        1u
#define Q4FT_OP_CHUNK       2u
#define Q4FT_OP_FINISH      3u
#define Q4FT_OP_SHUTDOWN    4u

#define Q4FT_ST_OK          0u
#define Q4FT_ST_ALREADY     1u
#define Q4FT_ST_AUTH_FAIL   2u
#define Q4FT_ST_BAD_REQ     3u
#define Q4FT_ST_BAD_HASH    4u
#define Q4FT_ST_IO_ERR      5u
#define Q4FT_ST_INCOMPLETE  6u

#define Q4_ALIGN_4K         4096u
#define Q4_MAX_STREAMS      16
#define Q4_MAX_TOKEN_LEN    128
#define Q4_MAX_NAME_LEN     255
#define Q4_MAX_SLOTS        8
#define Q4_IO_SLICE         (1u << 20) /* 1 MiB recv/hash slice */
#define Q4_MIN_CHUNK_BYTES  4096u
#define Q4_MAX_CHUNK_BYTES  (64u << 20)
#define Q4_MAX_NUM_CHUNKS   (1u << 24)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t total_size;
    uint32_t chunk_size;
    uint32_t num_chunks;
    uint32_t has_sha256;
    uint32_t reserved;
    uint8_t  expected_sha256[32];
} q4_part_hdr_t;

_Static_assert(sizeof(q4_part_hdr_t) == 64, "q4_part_hdr_t must be 64 bytes");

/* ------------------------------------------------------------------------- */
/* Minimal Portable Unrolled FIPS 180-4 SHA-256                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;
} sha256_ctx_t;

static const uint32_t SHA256_K[64] = {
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

static inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}

static inline void store_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline uint32_t load_le32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline uint64_t load_le64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static inline void store_le32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_be32(blk + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];

#define SHA_R(i, A, B, C, D, E, F, G, H) do { \
        uint32_t S1 = rotr32((E), 6) ^ rotr32((E), 11) ^ rotr32((E), 25); \
        uint32_t ch = ((E) & (F)) ^ ((~(E)) & (G)); \
        uint32_t t1 = (H) + S1 + ch + SHA256_K[(i)] + w[(i)]; \
        uint32_t S0 = rotr32((A), 2) ^ rotr32((A), 13) ^ rotr32((A), 22); \
        uint32_t maj = ((A) & (B)) ^ ((A) & (C)) ^ ((B) & (C)); \
        uint32_t t2 = S0 + maj; \
        (D) += t1; \
        (H) = t1 + t2; \
    } while (0)

    for (int i = 0; i < 64; i += 8) {
        SHA_R(i + 0, a, b, c, d, e, f, g, h);
        SHA_R(i + 1, h, a, b, c, d, e, f, g);
        SHA_R(i + 2, g, h, a, b, c, d, e, f);
        SHA_R(i + 3, f, g, h, a, b, c, d, e);
        SHA_R(i + 4, e, f, g, h, a, b, c, d);
        SHA_R(i + 5, d, e, f, g, h, a, b, c);
        SHA_R(i + 6, c, d, e, f, g, h, a, b);
        SHA_R(i + 7, b, c, d, e, f, g, h, a);
    }
#undef SHA_R

    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
    ctx->bitlen = 0;
    ctx->buflen = 0;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    if (len == 0) return;
    ctx->bitlen += (uint64_t)len * 8u;
    if (ctx->buflen > 0) {
        size_t take = 64 - ctx->buflen;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buflen, data, take);
        ctx->buflen += take;
        data += take;
        len -= take;
        if (ctx->buflen == 64) {
            sha256_transform(ctx, ctx->buf);
            ctx->buflen = 0;
        }
    }
    while (len >= 64) {
        sha256_transform(ctx, data);
        data += 64;
        len -= 64;
    }
    if (len > 0) {
        memcpy(ctx->buf, data, len);
        ctx->buflen = len;
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t out[32]) {
    size_t i = ctx->buflen;
    ctx->buf[i++] = 0x80u;
    if (i > 56) {
        memset(ctx->buf + i, 0, 64 - i);
        sha256_transform(ctx, ctx->buf);
        i = 0;
    }
    memset(ctx->buf + i, 0, 56 - i);
    uint64_t bl = ctx->bitlen;
    for (int j = 0; j < 8; ++j) {
        ctx->buf[63 - j] = (uint8_t)(bl >> (j * 8));
    }
    sha256_transform(ctx, ctx->buf);
    for (int j = 0; j < 8; ++j) {
        store_be32(out + j * 4, ctx->state[j]);
    }
}

static void sha256_to_hex(const uint8_t d[32], char hex[65]) {
    static const char lut[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex[i * 2]     = lut[d[i] >> 4];
        hex[i * 2 + 1] = lut[d[i] & 0x0fu];
    }
    hex[64] = '\0';
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool hex_to_sha256(const char *hex, uint8_t out[32]) {
    if (!hex || strlen(hex) != 64) return false;
    for (int i = 0; i < 32; ++i) {
        int hi = hex_val(hex[i * 2]);
        int lo = hex_val(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

static bool ct_eq_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

static bool ct_eq_str(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    size_t m = la < lb ? la : lb;
    uint8_t diff = (uint8_t)(la != lb);
    for (size_t i = 0; i < m; ++i) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0;
}

/* ------------------------------------------------------------------------- */
/* Utilities: Time, Path Validation, Page-Cache-Clean I/O                    */
/* ------------------------------------------------------------------------- */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void sleep_ms(unsigned ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000u;
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
}

static bool is_safe_http_field(const char *s, bool allow_space) {
    if (!s) return false;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p < 0x20u || *p == 0x7fu) return false;
        if (!allow_space && *p == ' ') return false;
    }
    return true;
}

static bool is_safe_basename(const char *name) {
    if (!name || !name[0]) return false;
    size_t len = strlen(name);
    if (len > Q4_MAX_NAME_LEN) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = (unsigned char)name[i];
        if (c == '/' || c == '\\' || c == '\0' || c < 0x20 || c == 0x7f) return false;
    }
    if (strstr(name, "..") != NULL) return false;
    return true;
}

static void mkdir_p_parent(const char *path) {
    char tmp[PATH_MAX];
    size_t n = strlen(path);
    if (n == 0 || n >= sizeof(tmp)) return;
    memcpy(tmp, path, n + 1);
    for (char *p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
}

static int pwrite_all(int fd, const uint8_t *buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, buf + done, len - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) {
            errno = EIO;
            return -1;
        }
        done += (size_t)w;
    }
    return 0;
}

static int pread_all(int fd, uint8_t *buf, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, buf + done, len - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            errno = EIO;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

/* Flush written region out of page cache so 40+ GB writes never bloat RAM. */
static void evict_written_range(int fd, uint64_t off, size_t len) {
    if (len == 0) return;
#if defined(__linux__)
    (void)sync_file_range(fd, (off64_t)off, (off64_t)len,
                          SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
#else
    (void)fd; (void)off; (void)len;
#endif
}

/* Write chunk: uses O_DIRECT fd for 4KB-aligned extents when enabled, buffered fd for unaligned tail. */
static int write_chunk_clean(int fd_buf, int fd_direct, const uint8_t *buf_4k,
                             size_t len, uint64_t off, bool use_direct) {
    if (len == 0) return 0;
    if (use_direct && fd_direct >= 0 && (off % Q4_ALIGN_4K) == 0) {
        size_t aligned = len & ~((size_t)Q4_ALIGN_4K - 1u);
        size_t tail = len - aligned;
        if (aligned > 0) {
            if (pwrite_all(fd_direct, buf_4k, aligned, off) != 0) return -1;
        }
        if (tail > 0) {
            if (pwrite_all(fd_buf, buf_4k + aligned, tail, off + aligned) != 0) return -1;
            evict_written_range(fd_buf, off + aligned, tail);
        }
        return 0;
    }
    if (pwrite_all(fd_buf, buf_4k, len, off) != 0) return -1;
    evict_written_range(fd_buf, off, len);
    return 0;
}

static int preallocate_file(int fd, uint64_t size) {
    struct stat st;
    if (fstat(fd, &st) == 0 && (uint64_t)st.st_size == size) return 0;
    if (size == 0) return ftruncate(fd, 0);
#if defined(__linux__)
    int rc = posix_fallocate(fd, 0, (off_t)size);
    if (rc == 0) return 0;
#endif
    return ftruncate(fd, (off_t)size);
}

static int sha256_file_clean(const char *path, uint64_t *out_size, uint8_t out[32], bool verbose) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        int e = errno; close(fd); errno = e; return -1;
    }
    uint64_t total = (uint64_t)st.st_size;
    if (out_size) *out_size = total;

#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
    const size_t bsz = 4u << 20;
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, Q4_ALIGN_4K, bsz) != 0) {
        close(fd); errno = ENOMEM; return -1;
    }
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    uint64_t off = 0, last_evict = 0;
    double t0 = now_sec(), t_last = t0;
    while (off < total) {
        size_t want = (total - off > bsz) ? bsz : (size_t)(total - off);
        ssize_t r = pread(fd, buf, want, (off_t)off);
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno; free(buf); close(fd); errno = e; return -1;
        }
        if (r == 0) break;
        sha256_update(&ctx, buf, (size_t)r);
        off += (uint64_t)r;
        if (off - last_evict >= (32u << 20)) {
#if defined(__linux__)
            (void)posix_fadvise(fd, (off_t)last_evict, (off_t)(off - last_evict),
                                POSIX_FADV_DONTNEED);
#endif
            last_evict = off;
            if (verbose) {
                double tn = now_sec();
                if (tn - t_last >= 2.0) {
                    double mbps = (double)off / (1048576.0 * (tn - t0 + 1e-9));
                    fprintf(stderr, "  [sha256] %5.1f%% (%.1f / %.1f MiB, %.1f MB/s)\n",
                            total ? 100.0 * (double)off / (double)total : 100.0,
                            (double)off / 1048576.0, (double)total / 1048576.0, mbps);
                    t_last = tn;
                }
            }
        }
    }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    free(buf);
    close(fd);
    if (off != total) {
        errno = EIO;
        return -1;
    }
    sha256_final(&ctx, out);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Socket Helpers                                                            */
/* ------------------------------------------------------------------------- */

static void tune_socket(int fd, int rcvbuf_mb, int timeout_s) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (rcvbuf_mb < 0) rcvbuf_mb = 0;
    if (rcvbuf_mb > 16) rcvbuf_mb = 16;
    int rcv = rcvbuf_mb * (1 << 20);
    if (rcv > 0) {
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &rcv, sizeof(rcv));
    }
    if (timeout_s > 0) {
        struct timeval tv;
        tv.tv_sec = timeout_s;
        tv.tv_usec = 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
}

static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t s = send(fd, p + done, len - done, MSG_NOSIGNAL);
        if (s < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (s == 0) {
            errno = EPIPE;
            return -1;
        }
        done += (size_t)s;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = recv(fd, p + done, len - done, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) {
            errno = ECONNRESET;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int tcp_connect_hostport(const char *host, const char *port, int rcvbuf_mb, int timeout_s) {
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo(host, port, &hints, &res);
    if (rc != 0 || !res) {
        fprintf(stderr, "[err] getaddrinfo(%s:%s): %s\n", host, port, gai_strerror(rc));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        tune_socket(fd, rcvbuf_mb, timeout_s);
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

/* ------------------------------------------------------------------------- */
/* Crash-Safe .q4part Chunk State                                            */
/* ------------------------------------------------------------------------- */

typedef struct {
    char           final_path[PATH_MAX];
    char           tmp_path[PATH_MAX];
    char           part_path[PATH_MAX];
    int            fd_buf;
    int            fd_direct;
    int            fd_part;
    bool           use_direct;
    q4_part_hdr_t  hdr;
    uint8_t       *bitmap;
    size_t         bitmap_bytes;
    uint32_t       done_chunks;
    uint64_t       done_bytes;
    bool           mu_init;
    pthread_mutex_t mu;
} q4_xfer_t;

static inline bool bmap_get(const uint8_t *bm, uint32_t idx) {
    return (bm[idx >> 3] & (uint8_t)(1u << (idx & 7u))) != 0;
}

static inline void bmap_set(uint8_t *bm, uint32_t idx) {
    bm[idx >> 3] |= (uint8_t)(1u << (idx & 7u));
}

static uint64_t chunk_byte_len(const q4_part_hdr_t *h, uint32_t idx) {
    uint64_t off = (uint64_t)idx * (uint64_t)h->chunk_size;
    if (off >= h->total_size) return 0;
    uint64_t rem = h->total_size - off;
    return rem > h->chunk_size ? (uint64_t)h->chunk_size : rem;
}

static void xfer_close(q4_xfer_t *x) {
    if (!x) return;
    if (x->fd_direct >= 0) { close(x->fd_direct); x->fd_direct = -1; }
    if (x->fd_buf >= 0)    { close(x->fd_buf);    x->fd_buf = -1; }
    if (x->fd_part >= 0)   { close(x->fd_part);   x->fd_part = -1; }
    free(x->bitmap);
    x->bitmap = NULL;
    if (x->mu_init) {
        pthread_mutex_destroy(&x->mu);
        x->mu_init = false;
    }
}

/* Returns: 0 = opened (check done_chunks for resume), 1 = final file already verified, -1 = error */
static int xfer_open_or_resume(q4_xfer_t *x, const char *final_path,
                               uint64_t total_size, uint32_t chunk_size,
                               bool has_sha256, const uint8_t expected_sha256[32],
                               bool use_direct, bool check_existing) {
    memset(x, 0, sizeof(*x));
    x->fd_buf = -1;
    x->fd_direct = -1;
    x->fd_part = -1;
    x->use_direct = use_direct;
    if (pthread_mutex_init(&x->mu, NULL) != 0) return -1;
    x->mu_init = true;

    if (chunk_size < Q4_MIN_CHUNK_BYTES || chunk_size > Q4_MAX_CHUNK_BYTES) {
        xfer_close(x);
        return -1;
    }
    if (snprintf(x->final_path, sizeof(x->final_path), "%s", final_path) >= (int)sizeof(x->final_path) ||
        snprintf(x->tmp_path, sizeof(x->tmp_path), "%s.q4tmp", final_path) >= (int)sizeof(x->tmp_path) ||
        snprintf(x->part_path, sizeof(x->part_path), "%s.q4part", final_path) >= (int)sizeof(x->part_path)) {
        xfer_close(x);
        return -1;
    }

    mkdir_p_parent(final_path);

    if (check_existing && has_sha256) {
        struct stat st;
        if (stat(final_path, &st) == 0 && S_ISREG(st.st_mode) && (uint64_t)st.st_size == total_size) {
            uint8_t got[32];
            fprintf(stderr, "[check] existing %s matches size (%" PRIu64 " B), verifying SHA-256...\n",
                    final_path, total_size);
            if (sha256_file_clean(final_path, NULL, got, true) == 0 &&
                ct_eq_bytes(got, expected_sha256, 32)) {
                (void)unlink(x->tmp_path);
                (void)unlink(x->part_path);
                xfer_close(x);
                return 1;
            }
            fprintf(stderr, "[check] existing %s SHA-256 mismatch, re-transferring via .q4tmp\n", final_path);
        }
    }

    uint64_t nc64 = total_size == 0 ? 0u : 1u + (total_size - 1u) / (uint64_t)chunk_size;
    if (nc64 > Q4_MAX_NUM_CHUNKS || nc64 > UINT32_MAX) {
        xfer_close(x);
        return -1;
    }
    uint32_t num_chunks = (uint32_t)nc64;
    size_t bm_bytes = ((size_t)num_chunks + 7u) / 8u;
    x->bitmap = (uint8_t *)calloc(bm_bytes ? bm_bytes : 1, 1);
    if (!x->bitmap) {
        xfer_close(x);
        return -1;
    }
    x->bitmap_bytes = bm_bytes;

    x->fd_buf = open(x->tmp_path, O_RDWR | O_CREAT, 0644);
    if (x->fd_buf < 0) {
        fprintf(stderr, "[err] open(%s): %s\n", x->tmp_path, strerror(errno));
        xfer_close(x);
        return -1;
    }
    if (use_direct) {
#ifdef O_DIRECT
        x->fd_direct = open(x->tmp_path, O_RDWR | O_DIRECT, 0644);
        if (x->fd_direct < 0) {
            fprintf(stderr, "[warn] O_DIRECT unavailable on %s (%s); falling back to buffered+DONTNEED\n",
                    x->tmp_path, strerror(errno));
            x->use_direct = false;
        }
#else
        x->use_direct = false;
#endif
    }

    bool resumed = false;
    struct stat st_tmp;
    if (fstat(x->fd_buf, &st_tmp) == 0 && (uint64_t)st_tmp.st_size == total_size) {
        int fp = open(x->part_path, O_RDWR);
        if (fp >= 0) {
            q4_part_hdr_t on_disk;
            struct stat st_p;
            if (fstat(fp, &st_p) == 0 &&
                (uint64_t)st_p.st_size == sizeof(q4_part_hdr_t) + bm_bytes &&
                pread_all(fp, (uint8_t *)&on_disk, sizeof(on_disk), 0) == 0 &&
                on_disk.magic == Q4PART_MAGIC &&
                on_disk.version == Q4PART_VERSION &&
                on_disk.total_size == total_size &&
                on_disk.chunk_size == chunk_size &&
                on_disk.num_chunks == num_chunks &&
                (!has_sha256 || !on_disk.has_sha256 ||
                 ct_eq_bytes(on_disk.expected_sha256, expected_sha256, 32))) {
                if (bm_bytes == 0 || pread_all(fp, x->bitmap, bm_bytes, sizeof(on_disk)) == 0) {
                    x->fd_part = fp;
                    x->hdr = on_disk;
                    if (has_sha256 && !x->hdr.has_sha256) {
                        x->hdr.has_sha256 = 1;
                        memcpy(x->hdr.expected_sha256, expected_sha256, 32);
                        (void)pwrite_all(fp, (const uint8_t *)&x->hdr, sizeof(x->hdr), 0);
                    }
                    resumed = true;
                } else {
                    close(fp);
                }
            } else {
                close(fp);
            }
        }
    }

    if (!resumed) {
        if (preallocate_file(x->fd_buf, total_size) != 0) {
            fprintf(stderr, "[err] preallocate(%s, %" PRIu64 "): %s\n",
                    x->tmp_path, total_size, strerror(errno));
            xfer_close(x);
            return -1;
        }
        memset(x->bitmap, 0, bm_bytes ? bm_bytes : 1);
        memset(&x->hdr, 0, sizeof(x->hdr));
        x->hdr.magic = Q4PART_MAGIC;
        x->hdr.version = Q4PART_VERSION;
        x->hdr.total_size = total_size;
        x->hdr.chunk_size = chunk_size;
        x->hdr.num_chunks = num_chunks;
        x->hdr.has_sha256 = has_sha256 ? 1u : 0u;
        if (has_sha256) memcpy(x->hdr.expected_sha256, expected_sha256, 32);

        x->fd_part = open(x->part_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (x->fd_part < 0) {
            fprintf(stderr, "[err] open(%s): %s\n", x->part_path, strerror(errno));
            xfer_close(x);
            return -1;
        }
        if (pwrite_all(x->fd_part, (const uint8_t *)&x->hdr, sizeof(x->hdr), 0) != 0 ||
            (bm_bytes > 0 && pwrite_all(x->fd_part, x->bitmap, bm_bytes, sizeof(x->hdr)) != 0)) {
            xfer_close(x);
            return -1;
        }
    }

    x->done_chunks = 0;
    x->done_bytes = 0;
    for (uint32_t i = 0; i < num_chunks; ++i) {
        if (bmap_get(x->bitmap, i)) {
            x->done_chunks++;
            x->done_bytes += chunk_byte_len(&x->hdr, i);
        }
    }
    return 0;
}

static int xfer_mark_chunk(q4_xfer_t *x, uint32_t idx, uint64_t len) {
    pthread_mutex_lock(&x->mu);
    int rc = 0;
    if (!bmap_get(x->bitmap, idx)) {
        uint32_t byte_i = idx >> 3;
        uint8_t next_byte = (uint8_t)(x->bitmap[byte_i] | (uint8_t)(1u << (idx & 7u)));
        rc = pwrite_all(x->fd_part, &next_byte, 1, sizeof(q4_part_hdr_t) + byte_i);
        if (rc == 0) {
            x->bitmap[byte_i] = next_byte;
            x->done_chunks++;
            x->done_bytes += len;
        }
    }
    pthread_mutex_unlock(&x->mu);
    return rc;
}

static int xfer_finalize(q4_xfer_t *x, bool verify_full, bool has_expected,
                         const uint8_t expected[32], uint8_t out_sha[32], bool verbose) {
    if (out_sha) memset(out_sha, 0, 32);
    if (x->done_chunks != x->hdr.num_chunks) {
        fprintf(stderr, "[err] incomplete transfer: %u / %u chunks\n",
                x->done_chunks, x->hdr.num_chunks);
        return -2;
    }
    (void)fsync(x->fd_buf);
    if (x->fd_part >= 0) (void)fsync(x->fd_part);
    if (x->fd_direct >= 0) { close(x->fd_direct); x->fd_direct = -1; }
    close(x->fd_buf); x->fd_buf = -1;
    close(x->fd_part); x->fd_part = -1;

    if (verify_full) {
        double t0 = now_sec();
        if (sha256_file_clean(x->tmp_path, NULL, out_sha, verbose) != 0) {
            fprintf(stderr, "[err] final sha256(%s): %s\n", x->tmp_path, strerror(errno));
            return -1;
        }
        double dt = now_sec() - t0;
        char hex_got[65];
        sha256_to_hex(out_sha, hex_got);
        if (has_expected && !ct_eq_bytes(out_sha, expected, 32)) {
            char hex_exp[65];
            sha256_to_hex(expected, hex_exp);
            fprintf(stderr, "[FAIL] SHA-256 mismatch!\n  expected: %s\n  got:      %s\n",
                    hex_exp, hex_got);
            return -3;
        }
        if (verbose) {
            double mbps = dt > 1e-6 ? ((double)x->hdr.total_size / 1048576.0) / dt : 0.0;
            fprintf(stderr, "[sha256] %s  (%.2fs, %.1f MB/s)%s\n",
                    hex_got, dt, mbps, has_expected ? " MATCH" : "");
        }
    }

    if (rename(x->tmp_path, x->final_path) != 0) {
        fprintf(stderr, "[err] rename(%s -> %s): %s\n",
                x->tmp_path, x->final_path, strerror(errno));
        return -1;
    }
    (void)unlink(x->part_path);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Mode 1: HTTP/1.1 Range Pull (`q4_recv pull`)                              */
/* ------------------------------------------------------------------------- */

typedef struct {
    int      status;
    int64_t  content_length;
    bool     has_file_sha;
    uint8_t  file_sha[32];
    bool     has_chunk_sha;
    uint8_t  chunk_sha[32];
    bool     conn_close;
    size_t   extra_len;
    uint8_t  extra[8192];
} http_resp_t;

static int http_read_headers(int fd, http_resp_t *r) {
    memset(r, 0, sizeof(*r));
    r->content_length = -1;
    char hdr[8192];
    size_t used = 0;
    char *end_hdr = NULL;

    while (used < sizeof(hdr) - 1) {
        ssize_t n = recv(fd, hdr + used, sizeof(hdr) - 1 - used, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        used += (size_t)n;
        hdr[used] = '\0';
        end_hdr = strstr(hdr, "\r\n\r\n");
        if (end_hdr) break;
    }
    if (!end_hdr) return -1;

    size_t hdr_bytes = (size_t)(end_hdr - hdr) + 4;
    size_t extra = used - hdr_bytes;
    if (extra > sizeof(r->extra)) return -1;
    if (extra > 0) {
        memcpy(r->extra, hdr + hdr_bytes, extra);
        r->extra_len = extra;
    }
    *end_hdr = '\0';

    /* Status line */
    char *line = hdr;
    char *crlf = strstr(line, "\r\n");
    if (crlf) *crlf = '\0';
    int maj = 0, min = 0, code = 0;
    if (sscanf(line, "HTTP/%d.%d %d", &maj, &min, &code) != 3) return -1;
    r->status = code;
    if (maj == 1 && min == 0) r->conn_close = true;

    while (crlf) {
        line = crlf + 2;
        crlf = strstr(line, "\r\n");
        if (crlf) *crlf = '\0';
        if (!*line) break;
        char *colon = strchr(line, ':');
        if (!colon) continue;
        *colon = '\0';
        char *val = colon + 1;
        while (*val == ' ' || *val == '\t') ++val;
        size_t vl = strlen(val);
        while (vl > 0 && (val[vl - 1] == ' ' || val[vl - 1] == '\t')) val[--vl] = '\0';

        if (strcasecmp(line, "Content-Length") == 0) {
            char *ep = NULL;
            long long cl = strtoll(val, &ep, 10);
            if (ep && *ep == '\0' && cl >= 0) r->content_length = (int64_t)cl;
        } else if (strcasecmp(line, "Connection") == 0) {
            if (strcasecmp(val, "close") == 0) r->conn_close = true;
        } else if (strcasecmp(line, "X-Q4-SHA256") == 0) {
            r->has_file_sha = hex_to_sha256(val, r->file_sha);
        } else if (strcasecmp(line, "X-Q4-Chunk-SHA256") == 0) {
            r->has_chunk_sha = hex_to_sha256(val, r->chunk_sha);
        }
    }
    return 0;
}

typedef struct {
    const char *host;
    const char *port;
    const char *remote_name;
    const char *token;
    int         rcvbuf_mb;
    int         timeout_s;
    int         retries;
    q4_xfer_t  *xfer;
    atomic_uint_fast32_t next_chunk;
    atomic_uint_fast64_t net_bytes;
    atomic_uint_fast32_t total_retries;
    atomic_int           failed;
    double               t_start;
    uint64_t             resumed_bytes;
} pull_shared_t;

static void *pull_worker(void *arg) {
    pull_shared_t *ps = (pull_shared_t *)arg;
    q4_xfer_t *x = ps->xfer;
    uint32_t csz = x->hdr.chunk_size;
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, Q4_ALIGN_4K, csz) != 0) {
        atomic_store(&ps->failed, 1);
        return NULL;
    }

    int sock = -1;
    while (!atomic_load(&ps->failed)) {
        uint32_t idx = (uint32_t)atomic_fetch_add(&ps->next_chunk, 1);
        if (idx >= x->hdr.num_chunks) break;

        pthread_mutex_lock(&x->mu);
        bool already = bmap_get(x->bitmap, idx);
        pthread_mutex_unlock(&x->mu);
        if (already) continue;

        uint64_t off = (uint64_t)idx * (uint64_t)csz;
        uint64_t len = chunk_byte_len(&x->hdr, idx);
        bool ok = false;

        for (int attempt = 0; attempt <= ps->retries && !atomic_load(&ps->failed); ++attempt) {
            if (attempt > 0) {
                atomic_fetch_add(&ps->total_retries, 1);
                unsigned wait_ms = (unsigned)(150u << (attempt > 5 ? 5 : attempt - 1));
                sleep_ms(wait_ms);
            }
            if (sock < 0) {
                sock = tcp_connect_hostport(ps->host, ps->port, ps->rcvbuf_mb, ps->timeout_s);
                if (sock < 0) continue;
            }

            char req[1024];
            if (!is_safe_http_field(ps->host, false) ||
                !is_safe_http_field(ps->port, false) ||
                (ps->token && !is_safe_http_field(ps->token, false))) {
                atomic_store(&ps->failed, 1);
                break;
            }
            int rn;
            if (ps->token && ps->token[0]) {
                rn = snprintf(req, sizeof(req),
                    "GET /files/%s HTTP/1.1\r\n"
                    "Host: %s:%s\r\n"
                    "Range: bytes=%" PRIu64 "-%" PRIu64 "\r\n"
                    "X-Q4-Token: %s\r\n"
                    "Connection: keep-alive\r\n\r\n",
                    ps->remote_name, ps->host, ps->port,
                    off, off + len - 1u, ps->token);
            } else {
                rn = snprintf(req, sizeof(req),
                    "GET /files/%s HTTP/1.1\r\n"
                    "Host: %s:%s\r\n"
                    "Range: bytes=%" PRIu64 "-%" PRIu64 "\r\n"
                    "Connection: keep-alive\r\n\r\n",
                    ps->remote_name, ps->host, ps->port,
                    off, off + len - 1u);
            }
            if (rn <= 0 || rn >= (int)sizeof(req)) {
                atomic_store(&ps->failed, 1);
                break;
            }

            if (send_all(sock, req, (size_t)rn) != 0) {
                close(sock); sock = -1; continue;
            }
            http_resp_t resp;
            if (http_read_headers(sock, &resp) != 0) {
                close(sock); sock = -1; continue;
            }
            if (resp.status == 401 || resp.status == 403 || resp.status == 404) {
                fprintf(stderr, "[err] HTTP %d fetching chunk %u\n", resp.status, idx);
                atomic_store(&ps->failed, 1);
                close(sock); sock = -1;
                break;
            }
            if ((resp.status != 206 && !(resp.status == 200 && off == 0 && len == x->hdr.total_size)) ||
                resp.content_length != (int64_t)len ||
                resp.extra_len > len) {
                close(sock); sock = -1; continue;
            }

            sha256_ctx_t cctx;
            if (resp.has_chunk_sha) sha256_init(&cctx);

            size_t got = 0;
            if (resp.extra_len > 0) {
                memcpy(buf, resp.extra, resp.extra_len);
                if (resp.has_chunk_sha) sha256_update(&cctx, buf, resp.extra_len);
                got = resp.extra_len;
                atomic_fetch_add(&ps->net_bytes, resp.extra_len);
            }

            bool io_ok = true;
            while (got < len) {
                size_t want = (len - got > Q4_IO_SLICE) ? Q4_IO_SLICE : (size_t)(len - got);
                ssize_t r = recv(sock, buf + got, want, 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    io_ok = false; break;
                }
                if (r == 0) { io_ok = false; break; }
                if (resp.has_chunk_sha) sha256_update(&cctx, buf + got, (size_t)r);
                got += (size_t)r;
                atomic_fetch_add(&ps->net_bytes, (uint64_t)r);
            }
            if (!io_ok || resp.conn_close) {
                close(sock); sock = -1;
            }
            if (!io_ok) continue;

            if (resp.has_chunk_sha) {
                uint8_t digest[32];
                sha256_final(&cctx, digest);
                if (!ct_eq_bytes(digest, resp.chunk_sha, 32)) {
                    fprintf(stderr, "[warn] chunk %u SHA-256 mismatch (attempt %d/%d), retrying\n",
                            idx, attempt + 1, ps->retries + 1);
                    if (sock >= 0) { close(sock); sock = -1; }
                    continue;
                }
            }

            if (write_chunk_clean(x->fd_buf, x->fd_direct, buf, (size_t)len, off, x->use_direct) != 0) {
                fprintf(stderr, "[err] write chunk %u @ %" PRIu64 ": %s\n",
                        idx, off, strerror(errno));
                atomic_store(&ps->failed, 1);
                break;
            }
            if (xfer_mark_chunk(x, idx, len) != 0) {
                fprintf(stderr, "[err] update .q4part chunk %u: %s\n", idx, strerror(errno));
                atomic_store(&ps->failed, 1);
                break;
            }
            ok = true;
            break;
        }
        if (!ok) {
            fprintf(stderr, "[err] chunk %u failed after %d retries\n", idx, ps->retries);
            atomic_store(&ps->failed, 1);
            break;
        }
    }

    if (sock >= 0) close(sock);
    free(buf);
    return NULL;
}

static int parse_hostport(const char *s, char *host, size_t hsz, char *port, size_t psz) {
    /* Strip optional http:// prefix */
    if (strncasecmp(s, "http://", 7) == 0) s += 7;
    const char *slash = strchr(s, '/');
    size_t slen = slash ? (size_t)(slash - s) : strlen(s);
    if (slen == 0 || slen >= hsz + psz) return -1;
    const char *colon = NULL;
    if (s[0] == '[') {
        const char *rb = memchr(s, ']', slen);
        if (!rb || (size_t)(rb - s) <= 1) return -1;
        size_t hl = (size_t)(rb - s - 1);
        if (hl >= hsz) return -1;
        memcpy(host, s + 1, hl); host[hl] = '\0';
        if ((size_t)(rb + 1 - s) < slen && rb[1] == ':') colon = rb + 1;
    } else {
        for (size_t i = slen; i > 0; --i) {
            if (s[i - 1] == ':') { colon = s + i - 1; break; }
        }
        size_t hl = colon ? (size_t)(colon - s) : slen;
        if (hl == 0 || hl >= hsz) return -1;
        memcpy(host, s, hl); host[hl] = '\0';
    }
    if (colon) {
        size_t pl = slen - (size_t)(colon + 1 - s);
        if (pl == 0 || pl >= psz) return -1;
        memcpy(port, colon + 1, pl); port[pl] = '\0';
    } else {
        snprintf(port, psz, "80");
    }
    return 0;
}

static int cmd_pull(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: q4_recv pull <host:port> <remote_name> <dest_path>\n"
            "  [--token <hex>] [--streams 1..16 (4)] [--chunk-mb 1..64 (8)]\n"
            "  [--sha256 <64-hex>] [--rcvbuf-mb 1..16 (4)] [--retries N (5)]\n"
            "  [--timeout-s N (30)] [--direct] [--skip-final-sha] [--quiet]\n");
        return 2;
    }
    const char *hostport = argv[0];
    const char *remote_name = argv[1];
    const char *dest_path = argv[2];
    if (!is_safe_basename(remote_name)) {
        fprintf(stderr, "[err] invalid remote_name: %s\n", remote_name);
        return 2;
    }

    const char *token = "";
    int streams = 4;
    int chunk_mb = 8;
    int rcvbuf_mb = 4;
    int retries = 5;
    int timeout_s = 30;
    bool use_direct = false;
    bool skip_final_sha = false;
    bool quiet = false;
    bool has_cli_sha = false;
    uint8_t cli_sha[32] = {0};

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) token = argv[++i];
        else if (strcmp(argv[i], "--streams") == 0 && i + 1 < argc) streams = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chunk-mb") == 0 && i + 1 < argc) chunk_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rcvbuf-mb") == 0 && i + 1 < argc) rcvbuf_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--retries") == 0 && i + 1 < argc) retries = atoi(argv[++i]);
        else if (strcmp(argv[i], "--timeout-s") == 0 && i + 1 < argc) timeout_s = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sha256") == 0 && i + 1 < argc) {
            if (!hex_to_sha256(argv[++i], cli_sha)) {
                fprintf(stderr, "[err] invalid --sha256 hex\n");
                return 2;
            }
            has_cli_sha = true;
        }
        else if (strcmp(argv[i], "--direct") == 0) use_direct = true;
        else if (strcmp(argv[i], "--skip-final-sha") == 0) skip_final_sha = true;
        else if (strcmp(argv[i], "--quiet") == 0) quiet = true;
        else { fprintf(stderr, "[err] unknown arg: %s\n", argv[i]); return 2; }
    }
    if (streams < 1) streams = 1;
    if (streams > Q4_MAX_STREAMS) streams = Q4_MAX_STREAMS;
    if (chunk_mb < 1) chunk_mb = 1;
    if (chunk_mb > 64) chunk_mb = 64;
    if (rcvbuf_mb < 1) rcvbuf_mb = 1;
    if (rcvbuf_mb > 16) rcvbuf_mb = 16;

    char host[256], port[32];
    if (parse_hostport(hostport, host, sizeof(host), port, sizeof(port)) != 0 ||
        !is_safe_http_field(host, false) || !is_safe_http_field(port, false)) {
        fprintf(stderr, "[err] bad host:port: %s\n", hostport);
        return 2;
    }
    if (!is_safe_http_field(token, false) || strlen(token) > Q4_MAX_TOKEN_LEN) {
        fprintf(stderr, "[err] invalid --token (control chars or length > %u)\n", Q4_MAX_TOKEN_LEN);
        return 2;
    }

    /* HEAD to query size and optional X-Q4-SHA256 */
    int hfd = tcp_connect_hostport(host, port, rcvbuf_mb, timeout_s);
    if (hfd < 0) {
        fprintf(stderr, "[err] connect(%s:%s): %s\n", host, port, strerror(errno));
        return 1;
    }
    char hreq[1024];
    int hrn = token[0]
        ? snprintf(hreq, sizeof(hreq),
                   "HEAD /files/%s HTTP/1.1\r\nHost: %s:%s\r\nX-Q4-Token: %s\r\nConnection: close\r\n\r\n",
                   remote_name, host, port, token)
        : snprintf(hreq, sizeof(hreq),
                   "HEAD /files/%s HTTP/1.1\r\nHost: %s:%s\r\nConnection: close\r\n\r\n",
                   remote_name, host, port);
    http_resp_t hresp;
    int hok = (hrn > 0 && hrn < (int)sizeof(hreq) &&
               send_all(hfd, hreq, (size_t)hrn) == 0 &&
               http_read_headers(hfd, &hresp) == 0);
    close(hfd);
    if (!hok || hresp.status != 200 || hresp.content_length < 0) {
        fprintf(stderr, "[err] HEAD /files/%s failed (ok=%d status=%d cl=%" PRId64 ")\n",
                remote_name, hok, hok ? hresp.status : -1, hok ? hresp.content_length : -1);
        return 1;
    }

    uint64_t total_size = (uint64_t)hresp.content_length;
    bool has_sha = has_cli_sha || hresp.has_file_sha;
    uint8_t exp_sha[32] = {0};
    if (has_cli_sha && hresp.has_file_sha && !ct_eq_bytes(cli_sha, hresp.file_sha, 32)) {
        fprintf(stderr, "[err] CLI --sha256 disagrees with server X-Q4-SHA256\n");
        return 1;
    }
    if (has_cli_sha) memcpy(exp_sha, cli_sha, 32);
    else if (hresp.has_file_sha) memcpy(exp_sha, hresp.file_sha, 32);

    uint32_t chunk_size = (uint32_t)chunk_mb << 20;
    q4_xfer_t xfer;
    int orc = xfer_open_or_resume(&xfer, dest_path, total_size, chunk_size,
                                  has_sha, exp_sha, use_direct, true);
    if (orc == 1) {
        fprintf(stderr, "[ok] %s already present & SHA-256 verified (%" PRIu64 " B)\n",
                dest_path, total_size);
        return 0;
    }
    if (orc < 0) return 1;

    uint64_t resumed_bytes = xfer.done_bytes;
    uint32_t rem_chunks = xfer.hdr.num_chunks - xfer.done_chunks;
    if (!quiet) {
        fprintf(stderr, "[pull] %s -> %s (%" PRIu64 " B, %u chunks x %d MiB, resumed %u chunks / %.1f MiB, streams=%d%s)\n",
                remote_name, dest_path, total_size, xfer.hdr.num_chunks, chunk_mb,
                xfer.done_chunks, (double)resumed_bytes / 1048576.0, streams,
                xfer.use_direct ? ", O_DIRECT" : ", DONTNEED");
    }

    pull_shared_t ps;
    memset(&ps, 0, sizeof(ps));
    ps.host = host; ps.port = port; ps.remote_name = remote_name; ps.token = token;
    ps.rcvbuf_mb = rcvbuf_mb; ps.timeout_s = timeout_s; ps.retries = retries;
    ps.xfer = &xfer;
    ps.resumed_bytes = resumed_bytes;
    ps.t_start = now_sec();
    atomic_init(&ps.next_chunk, 0);
    atomic_init(&ps.net_bytes, 0);
    atomic_init(&ps.total_retries, 0);
    atomic_init(&ps.failed, 0);

    int active_threads = (int)(rem_chunks < (uint32_t)streams ? rem_chunks : (uint32_t)streams);
    pthread_t th[Q4_MAX_STREAMS];
    for (int i = 0; i < active_threads; ++i) {
        if (pthread_create(&th[i], NULL, pull_worker, &ps) != 0) {
            atomic_store(&ps.failed, 1);
            active_threads = i;
            break;
        }
    }

    /* Progress loop while workers run */
    uint64_t prev_net = 0;
    double prev_t = ps.t_start;
    while (active_threads > 0 && !atomic_load(&ps.failed)) {
        pthread_mutex_lock(&xfer.mu);
        uint32_t dc = xfer.done_chunks;
        pthread_mutex_unlock(&xfer.mu);
        if (dc >= xfer.hdr.num_chunks) break;
        sleep_ms(50);
        if (!quiet) {
            double tn = now_sec();
            if (tn - prev_t >= 1.5) {
                uint64_t nb = atomic_load(&ps.net_bytes);
                double inst = (double)(nb - prev_net) / (1048576.0 * (tn - prev_t + 1e-9));
                double avg  = (double)nb / (1048576.0 * (tn - ps.t_start + 1e-9));
                uint64_t done_est = resumed_bytes + nb;
                if (done_est > total_size) done_est = total_size;
                double eta = avg > 0.01 ? ((double)(total_size - done_est) / 1048576.0) / avg : 0.0;
                fprintf(stderr, "  [pull] %5.1f%%  %.1f/%.1f MiB  inst=%.1f avg=%.1f MB/s  ETA=%.0fs  ret=%u\n",
                        total_size ? 100.0 * (double)done_est / (double)total_size : 100.0,
                        (double)done_est / 1048576.0, (double)total_size / 1048576.0,
                        inst, avg, eta, (unsigned)atomic_load(&ps.total_retries));
                prev_net = nb;
                prev_t = tn;
            }
        }
    }

    for (int i = 0; i < active_threads; ++i) pthread_join(th[i], NULL);

    double dt = now_sec() - ps.t_start;
    if (atomic_load(&ps.failed)) {
        xfer_close(&xfer);
        fprintf(stderr, "[FAIL] pull aborted (resume state preserved in %s.q4part)\n", dest_path);
        return 1;
    }

    uint64_t net_b = atomic_load(&ps.net_bytes);
    if (!quiet) {
        double mbps = dt > 1e-6 ? ((double)net_b / 1048576.0) / dt : 0.0;
        fprintf(stderr, "[xfer] fetched %" PRIu64 " B in %.2fs (%.1f MB/s, retries=%u)\n",
                net_b, dt, mbps, (unsigned)atomic_load(&ps.total_retries));
    }

    uint8_t got_sha[32] = {0};
    int frc = xfer_finalize(&xfer, !skip_final_sha, has_sha, exp_sha, got_sha, !quiet);
    xfer_close(&xfer);
    if (frc != 0) return 1;

    char hex[65];
    sha256_to_hex(got_sha, hex);
    printf("OK path=%s bytes=%" PRIu64 " net_bytes=%" PRIu64 " sec=%.3f mbps=%.2f sha256=%s\n",
           dest_path, total_size, net_b, dt,
           dt > 1e-6 ? ((double)net_b / 1048576.0) / dt : 0.0,
           skip_final_sha ? "skipped" : hex);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Mode 2: Raw Framed Binary TCP Listener (`q4_recv listen`)                 */
/* Bypasses Windows Firewall inbound restrictions completely!                */
/*                                                                           */
/* Request frame header (16 bytes LE):                                       */
/*   [0..3]  magic = Q4FT_MAGIC ("Q4FT")                                     */
/*   [4..5]  version = 1                                                     */
/*   [6..7]  op (1=INIT, 2=CHUNK, 3=FINISH, 4=SHUTDOWN)                      */
/*   [8..15] payload_len (uint64 LE, excluding 16B header)                   */
/* Response frame header (12 bytes LE):                                      */
/*   [0..3]  magic = Q4FT_MAGIC                                              */
/*   [4..7]  status (Q4FT_ST_*)                                              */
/*   [8..11] extra_len (uint32 LE)                                           */
/* ------------------------------------------------------------------------- */

typedef struct {
    bool       in_use;
    char       name[Q4_MAX_NAME_LEN + 1];
    q4_xfer_t *xfer;
    int        active_refs;
} file_slot_t;

typedef struct {
    const char      *dest_dir;
    const char      *token;
    bool             use_direct;
    bool             quiet;
    int              rcvbuf_mb;
    int              timeout_s;
    int              listen_fd;
    atomic_int       stop;
    atomic_int       active_conns;
    pthread_mutex_t  slots_mu;
    file_slot_t      slots[Q4_MAX_SLOTS];
} srv_ctx_t;

static bool xfer_params_match(const q4_xfer_t *x, uint64_t total_size,
                              uint32_t chunk_size, bool has_sha, const uint8_t sha[32]) {
    if (!x) return false;
    if (x->hdr.total_size != total_size || x->hdr.chunk_size != chunk_size) return false;
    if (has_sha != (x->hdr.has_sha256 != 0)) return false;
    if (has_sha && !ct_eq_bytes(x->hdr.expected_sha256, sha, 32)) return false;
    return true;
}

static volatile sig_atomic_t g_sig_stop = 0;
static void on_signal(int sig) { (void)sig; g_sig_stop = 1; }

static int send_resp(int fd, uint32_t status, const void *extra, uint32_t extra_len) {
    uint8_t h[12];
    store_le32(h + 0, Q4FT_MAGIC);
    store_le32(h + 4, status);
    store_le32(h + 8, extra_len);
    if (send_all(fd, h, sizeof(h)) != 0) return -1;
    if (extra_len > 0 && extra) return send_all(fd, extra, extra_len);
    return 0;
}

static file_slot_t *find_slot_locked(srv_ctx_t *srv, const char *name) {
    for (int i = 0; i < Q4_MAX_SLOTS; ++i) {
        if (srv->slots[i].in_use && strcmp(srv->slots[i].name, name) == 0)
            return &srv->slots[i];
    }
    return NULL;
}

typedef struct {
    srv_ctx_t *srv;
    int        cfd;
} conn_arg_t;

static void *srv_conn_thread(void *arg) {
    conn_arg_t *ca = (conn_arg_t *)arg;
    srv_ctx_t *srv = ca->srv;
    int cfd = ca->cfd;
    free(ca);

    tune_socket(cfd, srv->rcvbuf_mb, srv->timeout_s);

    uint8_t *chunk_buf = NULL;
    size_t chunk_cap = 0;

    while (!atomic_load(&srv->stop) && !g_sig_stop) {
        struct pollfd pfd;
        pfd.fd = cfd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int prc = poll(&pfd, 1, 200);
        if (prc == 0) continue;
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        uint8_t fh[16];
        ssize_t peek = recv(cfd, fh, 1, 0);
        if (peek == 0) break;
        if (peek < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (recv_all(cfd, fh + 1, 15) != 0) break;

        uint32_t magic = load_le32(fh + 0);
        uint16_t ver = (uint16_t)(fh[4] | ((uint16_t)fh[5] << 8));
        uint16_t op  = (uint16_t)(fh[6] | ((uint16_t)fh[7] << 8));
        uint64_t plen = load_le64(fh + 8);
        if (magic != Q4FT_MAGIC || ver != Q4FT_VERSION) {
            (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
            break;
        }

        if (op == Q4FT_OP_INIT) {
            /* Layout: total_size(8) chunk_size(4) has_sha(4) sha(32) tok_len(2) name_len(2) token name */
            if (plen < 52 || plen > 1024) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            uint8_t body[1024] = {0};
            if (recv_all(cfd, body, (size_t)plen) != 0) break;
            uint64_t total_size = load_le64(body + 0);
            uint32_t chunk_size = load_le32(body + 4 + 4);
            uint32_t has_sha    = load_le32(body + 12);
            const uint8_t *sha  = body + 16;
            uint16_t tok_len    = (uint16_t)(body[48] | ((uint16_t)body[49] << 8));
            uint16_t name_len   = (uint16_t)(body[50] | ((uint16_t)body[51] << 8));
            if ((uint64_t)(52u + tok_len + name_len) != plen ||
                tok_len > Q4_MAX_TOKEN_LEN || name_len == 0 || name_len > Q4_MAX_NAME_LEN) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            char tok[Q4_MAX_TOKEN_LEN + 1] = {0}, name[Q4_MAX_NAME_LEN + 1] = {0};
            memcpy(tok, body + 52, tok_len); tok[tok_len] = '\0';
            memcpy(name, body + 52 + tok_len, name_len); name[name_len] = '\0';

            if (srv->token[0] && !ct_eq_str(tok, srv->token)) {
                (void)send_resp(cfd, Q4FT_ST_AUTH_FAIL, NULL, 0);
                break;
            }
            if (!is_safe_basename(name) ||
                chunk_size < Q4_MIN_CHUNK_BYTES || chunk_size > Q4_MAX_CHUNK_BYTES) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            uint64_t nc_check = total_size == 0 ? 0u : 1u + (total_size - 1u) / (uint64_t)chunk_size;
            if (nc_check > Q4_MAX_NUM_CHUNKS) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }

            char full[PATH_MAX];
            if (snprintf(full, sizeof(full), "%s/%s", srv->dest_dir, name) >= (int)sizeof(full)) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }

            pthread_mutex_lock(&srv->slots_mu);
            file_slot_t *slot = find_slot_locked(srv, name);
            if (slot && !xfer_params_match(slot->xfer, total_size, chunk_size, has_sha != 0, sha)) {
                pthread_mutex_unlock(&srv->slots_mu);
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            int orc = 0;
            if (!slot) {
                for (int i = 0; i < Q4_MAX_SLOTS; ++i) {
                    if (!srv->slots[i].in_use) { slot = &srv->slots[i]; break; }
                }
                if (!slot) {
                    pthread_mutex_unlock(&srv->slots_mu);
                    (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0);
                    break;
                }
                pthread_mutex_unlock(&srv->slots_mu);
                q4_xfer_t *tmp_x = (q4_xfer_t *)calloc(1, sizeof(*tmp_x));
                if (!tmp_x) {
                    (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0);
                    break;
                }
                orc = xfer_open_or_resume(tmp_x, full, total_size, chunk_size,
                                          has_sha != 0, sha, srv->use_direct, true);
                if (orc == 1) {
                    free(tmp_x);
                    if (!srv->quiet) fprintf(stderr, "[srv] %s already verified, skipping\n", name);
                    if (send_resp(cfd, Q4FT_ST_ALREADY, NULL, 0) != 0) break;
                    continue;
                }
                if (orc < 0) {
                    free(tmp_x);
                    (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0);
                    break;
                }
                pthread_mutex_lock(&srv->slots_mu);
                file_slot_t *existing = find_slot_locked(srv, name);
                if (existing) {
                    xfer_close(tmp_x);
                    free(tmp_x);
                    if (!xfer_params_match(existing->xfer, total_size, chunk_size, has_sha != 0, sha)) {
                        pthread_mutex_unlock(&srv->slots_mu);
                        (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                        break;
                    }
                    slot = existing;
                } else {
                    slot = NULL;
                    for (int i = 0; i < Q4_MAX_SLOTS; ++i) {
                        if (!srv->slots[i].in_use) { slot = &srv->slots[i]; break; }
                    }
                    if (!slot) {
                        pthread_mutex_unlock(&srv->slots_mu);
                        xfer_close(tmp_x);
                        free(tmp_x);
                        (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0);
                        break;
                    }
                    slot->in_use = true;
                    snprintf(slot->name, sizeof(slot->name), "%s", name);
                    slot->xfer = tmp_x;
                    slot->active_refs = 0;
                    if (!srv->quiet) {
                        fprintf(stderr, "[srv] INIT %s (%" PRIu64 " B, %u chunks x %u B, resumed=%u)\n",
                                name, total_size, slot->xfer->hdr.num_chunks, chunk_size,
                                slot->xfer->done_chunks);
                    }
                }
            }

            /* Reply extra: num_chunks(4) done_chunks(4) bitmap[...] */
            pthread_mutex_lock(&slot->xfer->mu);
            uint32_t bm_len = (uint32_t)slot->xfer->bitmap_bytes;
            uint32_t rlen = 8u + bm_len;
            uint8_t *rbuf = (uint8_t *)malloc(rlen);
            if (rbuf) {
                store_le32(rbuf + 0, slot->xfer->hdr.num_chunks);
                store_le32(rbuf + 4, slot->xfer->done_chunks);
                if (bm_len > 0) memcpy(rbuf + 8, slot->xfer->bitmap, bm_len);
            }
            pthread_mutex_unlock(&slot->xfer->mu);
            pthread_mutex_unlock(&srv->slots_mu);

            if (!rbuf) { (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0); break; }
            int s = send_resp(cfd, Q4FT_ST_OK, rbuf, rlen);
            free(rbuf);
            if (s != 0) break;

        } else if (op == Q4FT_OP_CHUNK) {
            /* Fixed 52B meta: idx(4) len(4) off(8) sha(32) tok_len(2) name_len(2) + tok + name + raw_data(len) */
            if (plen < 52) { (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0); break; }
            uint8_t meta[52];
            if (recv_all(cfd, meta, 52) != 0) break;
            uint32_t idx      = load_le32(meta + 0);
            uint32_t clen     = load_le32(meta + 4);
            uint64_t off      = load_le64(meta + 8);
            const uint8_t *csha = meta + 16;
            uint16_t tok_len  = (uint16_t)(meta[48] | ((uint16_t)meta[49] << 8));
            uint16_t name_len = (uint16_t)(meta[50] | ((uint16_t)meta[51] << 8));
            if (tok_len > Q4_MAX_TOKEN_LEN || name_len == 0 || name_len > Q4_MAX_NAME_LEN ||
                clen > Q4_MAX_CHUNK_BYTES ||
                (uint64_t)(52u + tok_len + name_len) + clen != plen) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            char tn[Q4_MAX_TOKEN_LEN + Q4_MAX_NAME_LEN] = {0};
            if (recv_all(cfd, tn, tok_len + name_len) != 0) break;
            char tok[Q4_MAX_TOKEN_LEN + 1] = {0}, name[Q4_MAX_NAME_LEN + 1] = {0};
            memcpy(tok, tn, tok_len); tok[tok_len] = '\0';
            memcpy(name, tn + tok_len, name_len); name[name_len] = '\0';

            if (srv->token[0] && !ct_eq_str(tok, srv->token)) {
                (void)send_resp(cfd, Q4FT_ST_AUTH_FAIL, NULL, 0);
                break;
            }

            if (clen > chunk_cap) {
                free(chunk_buf);
                chunk_buf = NULL;
                chunk_cap = 0;
                size_t want_cap = (clen + Q4_ALIGN_4K - 1u) & ~((size_t)Q4_ALIGN_4K - 1u);
                if (want_cap == 0) want_cap = Q4_ALIGN_4K;
                if (posix_memalign((void **)&chunk_buf, Q4_ALIGN_4K, want_cap) != 0) {
                    (void)send_resp(cfd, Q4FT_ST_IO_ERR, NULL, 0);
                    break;
                }
                chunk_cap = want_cap;
            }

            sha256_ctx_t ctx;
            sha256_init(&ctx);
            size_t got = 0;
            bool recv_ok = true;
            while (got < clen) {
                size_t want = (clen - got > Q4_IO_SLICE) ? Q4_IO_SLICE : (clen - got);
                ssize_t r = recv(cfd, chunk_buf + got, want, 0);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    recv_ok = false; break;
                }
                if (r == 0) { recv_ok = false; break; }
                sha256_update(&ctx, chunk_buf + got, (size_t)r);
                got += (size_t)r;
            }
            if (!recv_ok) break;

            uint8_t digest[32];
            sha256_final(&ctx, digest);
            if (!ct_eq_bytes(digest, csha, 32)) {
                fprintf(stderr, "[srv] WARN bad chunk SHA-256 (%s #%u)\n", name, idx);
                if (send_resp(cfd, Q4FT_ST_BAD_HASH, NULL, 0) != 0) break;
                continue;
            }

            pthread_mutex_lock(&srv->slots_mu);
            file_slot_t *slot = find_slot_locked(srv, name);
            q4_xfer_t *x = (slot && slot->xfer) ? slot->xfer : NULL;
            if (x) slot->active_refs++;
            pthread_mutex_unlock(&srv->slots_mu);
            if (!x) {
                if (send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0) != 0) break;
                continue;
            }

            uint64_t exp_off = (uint64_t)idx * (uint64_t)x->hdr.chunk_size;
            uint64_t exp_len = chunk_byte_len(&x->hdr, idx);
            uint32_t st = Q4FT_ST_OK;
            if (idx >= x->hdr.num_chunks || off != exp_off || clen != exp_len) {
                st = Q4FT_ST_BAD_REQ;
            } else if (write_chunk_clean(x->fd_buf, x->fd_direct,
                                         chunk_buf, clen, off, x->use_direct) != 0 ||
                       xfer_mark_chunk(x, idx, clen) != 0) {
                st = Q4FT_ST_IO_ERR;
            }

            pthread_mutex_lock(&srv->slots_mu);
            slot->active_refs--;
            pthread_mutex_unlock(&srv->slots_mu);

            if (send_resp(cfd, st, NULL, 0) != 0) break;

        } else if (op == Q4FT_OP_FINISH) {
            /* verify_full(4) has_sha(4) sha(32) tok_len(2) name_len(2) tok name */
            if (plen < 44 || plen > 1024) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            uint8_t body[1024] = {0};
            if (recv_all(cfd, body, (size_t)plen) != 0) break;
            uint32_t verify_full = load_le32(body + 0);
            uint32_t has_sha     = load_le32(body + 4);
            const uint8_t *sha   = body + 8;
            uint16_t tok_len     = (uint16_t)(body[40] | ((uint16_t)body[41] << 8));
            uint16_t name_len    = (uint16_t)(body[42] | ((uint16_t)body[43] << 8));
            if ((uint64_t)(44u + tok_len + name_len) != plen ||
                tok_len > Q4_MAX_TOKEN_LEN || name_len == 0 || name_len > Q4_MAX_NAME_LEN) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            char tok[Q4_MAX_TOKEN_LEN + 1] = {0}, name[Q4_MAX_NAME_LEN + 1] = {0};
            memcpy(tok, body + 44, tok_len); tok[tok_len] = '\0';
            memcpy(name, body + 44 + tok_len, name_len); name[name_len] = '\0';

            if (srv->token[0] && !ct_eq_str(tok, srv->token)) {
                (void)send_resp(cfd, Q4FT_ST_AUTH_FAIL, NULL, 0);
                break;
            }

            /* Wait briefly for any active chunk writers on this slot to finish */
            file_slot_t *slot = NULL;
            q4_xfer_t *local_x = NULL;
            for (int w = 0; w < 200; ++w) {
                pthread_mutex_lock(&srv->slots_mu);
                slot = find_slot_locked(srv, name);
                if (!slot) { pthread_mutex_unlock(&srv->slots_mu); break; }
                if (slot->active_refs == 0) {
                    local_x = slot->xfer;
                    slot->xfer = NULL;
                    slot->in_use = false;
                    slot->name[0] = '\0';
                    pthread_mutex_unlock(&srv->slots_mu);
                    break;
                }
                pthread_mutex_unlock(&srv->slots_mu);
                sleep_ms(10);
            }
            if (!local_x) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                continue;
            }

            uint8_t got_sha[32] = {0};
            uint64_t final_sz = local_x->hdr.total_size;
            int frc = xfer_finalize(local_x, verify_full != 0, has_sha != 0, sha, got_sha, !srv->quiet);
            xfer_close(local_x);
            free(local_x);
            uint32_t st = Q4FT_ST_OK;
            if (frc == -2) st = Q4FT_ST_INCOMPLETE;
            else if (frc == -3) st = Q4FT_ST_BAD_HASH;
            else if (frc != 0) st = Q4FT_ST_IO_ERR;

            if (st == Q4FT_ST_OK && !srv->quiet) {
                char hx[65]; sha256_to_hex(got_sha, hx);
                fprintf(stderr, "[srv] DONE %s (%" PRIu64 " B) sha256=%s\n",
                        name, final_sz, verify_full ? hx : "skipped");
            }
            if (send_resp(cfd, st, got_sha, 32) != 0) break;

        } else if (op == Q4FT_OP_SHUTDOWN) {
            if (plen > Q4_MAX_TOKEN_LEN) {
                (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
                break;
            }
            char tok[Q4_MAX_TOKEN_LEN + 1] = {0};
            if (plen > 0 && recv_all(cfd, tok, (size_t)plen) != 0) break;
            tok[plen] = '\0';
            if (srv->token[0] && !ct_eq_str(tok, srv->token)) {
                (void)send_resp(cfd, Q4FT_ST_AUTH_FAIL, NULL, 0);
                break;
            }
            (void)send_resp(cfd, Q4FT_ST_OK, NULL, 0);
            atomic_store(&srv->stop, 1);
            shutdown(srv->listen_fd, SHUT_RDWR);
            break;
        } else {
            (void)send_resp(cfd, Q4FT_ST_BAD_REQ, NULL, 0);
            break;
        }
    }

    free(chunk_buf);
    close(cfd);
    atomic_fetch_sub(&srv->active_conns, 1);
    return NULL;
}

static int cmd_listen(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "Usage: q4_recv listen <port> <dest_dir>\n"
            "  [--bind 127.0.0.1] [--token <hex>] [--allow-unauth-lan]\n"
            "  [--rcvbuf-mb 1..16 (4)] [--timeout-s 60] [--direct] [--quiet]\n");
        return 2;
    }
    int port = atoi(argv[0]);
    const char *dest_dir = argv[1];
    const char *bind_ip = "127.0.0.1";
    const char *token = "";
    int rcvbuf_mb = 4;
    int timeout_s = 60;
    bool use_direct = false;
    bool quiet = false;
    bool allow_unauth_lan = false;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) bind_ip = argv[++i];
        else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) token = argv[++i];
        else if (strcmp(argv[i], "--rcvbuf-mb") == 0 && i + 1 < argc) rcvbuf_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--timeout-s") == 0 && i + 1 < argc) timeout_s = atoi(argv[++i]);
        else if (strcmp(argv[i], "--direct") == 0) use_direct = true;
        else if (strcmp(argv[i], "--quiet") == 0) quiet = true;
        else if (strcmp(argv[i], "--allow-unauth-lan") == 0) allow_unauth_lan = true;
        else { fprintf(stderr, "[err] unknown arg: %s\n", argv[i]); return 2; }
    }
    if (port <= 0 || port > 65535) {
        fprintf(stderr, "[err] invalid port: %d\n", port);
        return 2;
    }
    if (rcvbuf_mb < 1) rcvbuf_mb = 1;
    if (rcvbuf_mb > 16) rcvbuf_mb = 16;
    if (strcmp(bind_ip, "127.0.0.1") != 0 && !token[0] && !allow_unauth_lan) {
        fprintf(stderr,
                "[err] refusing unauthenticated non-loopback bind (%s); pass --token <hex> "
                "(or --allow-unauth-lan to explicitly opt in)\n", bind_ip);
        return 2;
    }

    /* Ensure dest_dir exists */
    char probe_p[PATH_MAX];
    snprintf(probe_p, sizeof(probe_p), "%s/.x", dest_dir);
    mkdir_p_parent(probe_p);
    (void)mkdir(dest_dir, 0755);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    int rcv = rcvbuf_mb * (1 << 20);
    (void)setsockopt(lfd, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));

    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, bind_ip, &sa.sin_addr) != 1) {
        fprintf(stderr, "[err] bad --bind IP: %s\n", bind_ip);
        close(lfd); return 2;
    }
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0) {
        fprintf(stderr, "[err] bind(%s:%d): %s\n", bind_ip, port, strerror(errno));
        close(lfd); return 1;
    }
    if (listen(lfd, 32) != 0) {
        perror("listen"); close(lfd); return 1;
    }

    struct sigaction sigact;
    memset(&sigact, 0, sizeof(sigact));
    sigact.sa_handler = on_signal;
    sigemptyset(&sigact.sa_mask);
    sigact.sa_flags = 0; /* NO SA_RESTART so SIGINT/SIGTERM interrupts accept/poll immediately */
    (void)sigaction(SIGINT, &sigact, NULL);
    (void)sigaction(SIGTERM, &sigact, NULL);
    signal(SIGPIPE, SIG_IGN);

    srv_ctx_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.dest_dir = dest_dir;
    srv.token = token;
    srv.use_direct = use_direct;
    srv.quiet = quiet;
    srv.rcvbuf_mb = rcvbuf_mb;
    srv.timeout_s = timeout_s;
    srv.listen_fd = lfd;
    atomic_init(&srv.stop, 0);
    atomic_init(&srv.active_conns, 0);
    pthread_mutex_init(&srv.slots_mu, NULL);

    printf("READY bind=%s port=%d dest=%s auth=%s io=%s\n",
           bind_ip, port, dest_dir, token[0] ? "on" : "off",
           use_direct ? "O_DIRECT" : "DONTNEED");
    fflush(stdout);

    while (!atomic_load(&srv.stop) && !g_sig_stop) {
        struct pollfd lpfd;
        lpfd.fd = lfd;
        lpfd.events = POLLIN;
        lpfd.revents = 0;
        int prc = poll(&lpfd, 1, 200);
        if (prc == 0) continue;
        if (prc < 0) {
            if (errno == EINTR) continue;
            if (atomic_load(&srv.stop) || g_sig_stop) break;
            sleep_ms(50);
            continue;
        }
        struct sockaddr_in peer;
        socklen_t plen = sizeof(peer);
        int cfd = accept(lfd, (struct sockaddr *)&peer, &plen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            if (atomic_load(&srv.stop) || g_sig_stop) break;
            sleep_ms(50);
            continue;
        }
        conn_arg_t *ca = (conn_arg_t *)malloc(sizeof(*ca));
        if (!ca) { close(cfd); continue; }
        ca->srv = &srv;
        ca->cfd = cfd;
        atomic_fetch_add(&srv.active_conns, 1);
        pthread_t tid;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&tid, &attr, srv_conn_thread, ca) != 0) {
            atomic_fetch_sub(&srv.active_conns, 1);
            free(ca);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }

    atomic_store(&srv.stop, 1);
    close(lfd);
    /* Wait until ALL connection worker threads have exited before closing slots or returning */
    while (atomic_load(&srv.active_conns) > 0) {
        sleep_ms(10);
    }
    pthread_mutex_lock(&srv.slots_mu);
    for (int i = 0; i < Q4_MAX_SLOTS; ++i) {
        if (srv.slots[i].in_use) {
            xfer_close(srv.slots[i].xfer);
            free(srv.slots[i].xfer);
            srv.slots[i].xfer = NULL;
            srv.slots[i].in_use = false;
        }
    }
    pthread_mutex_unlock(&srv.slots_mu);
    pthread_mutex_destroy(&srv.slots_mu);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Mode 3 & 4: `sha256` and `selftest`                                       */
/* ------------------------------------------------------------------------- */

static int cmd_sha256(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "Usage: q4_recv sha256 <file>...\n");
        return 2;
    }
    int rc = 0;
    for (int i = 0; i < argc; ++i) {
        uint8_t d[32];
        uint64_t sz = 0;
        if (sha256_file_clean(argv[i], &sz, d, false) != 0) {
            fprintf(stderr, "[err] %s: %s\n", argv[i], strerror(errno));
            rc = 1; continue;
        }
        char hex[65];
        sha256_to_hex(d, hex);
        printf("%s  %s\n", hex, argv[i]);
    }
    return rc;
}

static bool kat_check(const char *label, const uint8_t *msg, size_t len, const char *exp_hex) {
    sha256_ctx_t ctx;
    uint8_t d[32];
    char got[65];
    sha256_init(&ctx);
    sha256_update(&ctx, msg, len);
    sha256_final(&ctx, d);
    sha256_to_hex(d, got);
    if (strcmp(got, exp_hex) != 0) {
        fprintf(stderr, "[FAIL] KAT %s: got %s expected %s\n", label, got, exp_hex);
        return false;
    }
    return true;
}

static int cmd_selftest(void) {
    bool ok = true;
    ok &= kat_check("empty", (const uint8_t *)"", 0,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    ok &= kat_check("abc", (const uint8_t *)"abc", 3,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const char *two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    ok &= kat_check("two-block", (const uint8_t *)two, strlen(two),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    /* 1,000,000 x 'a' streamed in odd increments */
    sha256_ctx_t ctx;
    sha256_init(&ctx);
    uint8_t aa[1000];
    memset(aa, 'a', sizeof(aa));
    size_t rem = 1000000;
    size_t step = 137;
    while (rem > 0) {
        size_t take = rem < step ? rem : step;
        sha256_update(&ctx, aa, take);
        rem -= take;
        step = (step * 3u) % 997u + 1u;
    }
    uint8_t d[32]; char got[65];
    sha256_final(&ctx, d); sha256_to_hex(d, got);
    const char *exp_1m = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
    if (strcmp(got, exp_1m) != 0) {
        fprintf(stderr, "[FAIL] KAT 1M-a: got %s expected %s\n", got, exp_1m);
        ok = false;
    }

    /* Path safety unit checks */
    ok &= is_safe_basename("qwen4_iq3xxs.q4rm");
    ok &= !is_safe_basename("../evil");
    ok &= !is_safe_basename("a/b");
    ok &= !is_safe_basename("a\\b");
    ok &= !is_safe_basename("..");
    ok &= !is_safe_basename("");

    if (!ok) return 1;
    printf("SELFTEST PASS (4 FIPS 180-4 SHA-256 KATs + 6 path-safety checks)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
            "q4_recv - Fast resumable LAN file receiver (Apache-2.0)\n"
            "Subcommands:\n"
            "  pull <host:port> <remote_name> <dest_path> [opts]\n"
            "  listen <port> <dest_dir> [opts]\n"
            "  sha256 <file>...\n"
            "  selftest\n");
        return 2;
    }
    if (strcmp(argv[1], "pull") == 0)     return cmd_pull(argc - 2, argv + 2);
    if (strcmp(argv[1], "listen") == 0)   return cmd_listen(argc - 2, argv + 2);
    if (strcmp(argv[1], "sha256") == 0)   return cmd_sha256(argc - 2, argv + 2);
    if (strcmp(argv[1], "selftest") == 0) return cmd_selftest();
    fprintf(stderr, "[err] unknown subcommand: %s\n", argv[1]);
    return 2;
}
