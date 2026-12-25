/*
 * q4_fastrecv.c - Zero-dependency multi-stream raw-TCP file receiver for Android/Linux
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Usage:
 *   ./q4-fastrecv <out_path> <total_bytes> <base_port> <n_streams>
 *                 [--bind <ipv4>] [--token <32-hex>] [--allow-unauth-lan]
 *                 [--keep-partial <tmp_path>]
 *
 * Security & Atomicity:
 *   - Defaults to loopback bind (127.0.0.1); non-loopback binds require --token
 *     (unless --allow-unauth-lan is explicitly passed).
 *   - Writes into a sibling temporary file (<out_path>.q4fasttmp.<pid>), calls
 *     fsync(), and atomically rename()s into <out_path> ONLY when all streams
 *     verify cleanly with disjoint coverage of [0, total_bytes). On any error,
 *     the temporary file is unlinked without clobbering an existing <out_path>
 *     (unless --keep-partial <tmp_path> is passed for dual-link delta recovery).
 *
 * Protocol (per stream i on TCP port base_port + i):
 *   1. Sender connects outbound to receiver (avoids host inbound firewall).
 *   2. If --token <32-hex> is configured, sender first writes 20-byte auth prefix:
 *        char     magic[4] = "Q4FA";
 *        uint8_t  token[16]; // 128-bit session token (constant-time verified)
 *   3. Sender writes 16-byte little-endian header:
 *        uint64_t offset;  // byte offset into <out_path>
 *        uint64_t len;     // exact payload length for this stream
 *   4. Sender streams `len` raw bytes; receiver writes directly via pwrite(fd, buf, n, off)
 *      using 1 MiB aligned buffers.
 *   5. Receiver closes the stream socket after pwrite completes, verifies disjoint
 *      full coverage of [0, total_bytes), fsyncs and atomically renames into <out_path>,
 *      prints received bytes & MB/s, and exits 0 strictly on clean full completion.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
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
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

_Static_assert(sizeof(off_t) >= 8, "64-bit off_t required for >4 GiB files");

#define Q4_MAX_STREAMS        64u
#define Q4_RECV_BUF_BYTES     (1024u * 1024u)       /* 1 MiB pwrite buffer per stream */
#define Q4_SOCK_RCVBUF_BYTES  (8 * 1024 * 1024)     /* 8 MiB TCP SO_RCVBUF */
#define Q4_ACCEPT_TIMEOUT_MS  60000                 /* 60 s accept watchdog */
#define Q4_IO_TIMEOUT_SEC     60                    /* 60 s recv stall timeout */

static double now_monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t read_u64_le(const uint8_t b[8]) {
    return ((uint64_t)b[0] << 0)  |
           ((uint64_t)b[1] << 8)  |
           ((uint64_t)b[2] << 16) |
           ((uint64_t)b[3] << 24) |
           ((uint64_t)b[4] << 32) |
           ((uint64_t)b[5] << 40) |
           ((uint64_t)b[6] << 48) |
           ((uint64_t)b[7] << 56);
}

static int recv_exact(int fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, dst + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno ? errno : EIO;
        }
        if (r == 0) return EPIPE;
        got += (size_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const uint8_t *src, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, src + done, n - done, (off_t)(off + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

typedef struct {
    int             out_fd;
    uint64_t        total_bytes;
    bool            has_token;
    uint8_t         token[16];
    _Atomic int     any_started;
    pthread_mutex_t t_mu;
    double          t_first_accept;
} shared_ctx_t;

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool parse_token_hex16(const char *hex, uint8_t out[16]) {
    if (!hex || strlen(hex) != 32) return false;
    for (int i = 0; i < 16; ++i) {
        int hi = hex_nibble(hex[2 * i]);
        int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

static bool ct_eq16(const uint8_t a[16], const uint8_t b[16]) {
    uint8_t d = 0;
    for (int i = 0; i < 16; ++i) d |= (uint8_t)(a[i] ^ b[i]);
    return d == 0;
}

typedef struct {
    shared_ctx_t *ctx;
    uint32_t      stream_idx;
    uint16_t      port;
    int           listen_fd;
    uint64_t      hdr_offset;
    uint64_t      hdr_len;
    uint64_t      bytes_received;
    int           err;
    char          err_msg[160];
} stream_worker_t;

static void record_first_accept(shared_ctx_t *ctx) {
    if (atomic_exchange_explicit(&ctx->any_started, 1, memory_order_acq_rel) == 0) {
        pthread_mutex_lock(&ctx->t_mu);
        ctx->t_first_accept = now_monotonic_sec();
        pthread_mutex_unlock(&ctx->t_mu);
    }
}

static void *stream_worker_main(void *arg) {
    stream_worker_t *w = (stream_worker_t *)arg;
    shared_ctx_t *ctx = w->ctx;
    uint8_t *buf = NULL;
    int cfd = -1;

    if (posix_memalign((void **)&buf, 4096u, Q4_RECV_BUF_BYTES) != 0 || !buf) {
        w->err = ENOMEM;
        snprintf(w->err_msg, sizeof(w->err_msg), "stream %u: OOM allocating 1 MiB buffer", w->stream_idx);
        goto out;
    }

    struct pollfd pfd;
    pfd.fd = w->listen_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int prc;
    do {
        prc = poll(&pfd, 1, Q4_ACCEPT_TIMEOUT_MS);
    } while (prc < 0 && errno == EINTR);
    if (prc <= 0) {
        w->err = (prc == 0) ? ETIMEDOUT : errno;
        snprintf(w->err_msg, sizeof(w->err_msg),
                 "stream %u (port %u): accept %s",
                 w->stream_idx, (unsigned)w->port,
                 (prc == 0) ? "timed out" : strerror(w->err));
        goto out;
    }

    do {
        cfd = accept(w->listen_fd, NULL, NULL);
    } while (cfd < 0 && errno == EINTR);
    if (cfd < 0) {
        w->err = errno;
        snprintf(w->err_msg, sizeof(w->err_msg),
                 "stream %u (port %u): accept failed: %s",
                 w->stream_idx, (unsigned)w->port, strerror(w->err));
        goto out;
    }

    close(w->listen_fd);
    w->listen_fd = -1;
    record_first_accept(ctx);

    {
        int rcvbuf = Q4_SOCK_RCVBUF_BYTES;
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        int one = 1;
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(TCP_QUICKACK)
        (void)setsockopt(cfd, IPPROTO_TCP, TCP_QUICKACK, &one, sizeof(one));
#endif
        struct timeval tv;
        tv.tv_sec = Q4_IO_TIMEOUT_SEC;
        tv.tv_usec = 0;
        (void)setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }

    if (ctx->has_token) {
        uint8_t auth_hdr[20];
        if (recv_exact(cfd, auth_hdr, sizeof(auth_hdr)) != 0 ||
            memcmp(auth_hdr, "Q4FA", 4) != 0 ||
            !ct_eq16(auth_hdr + 4, ctx->token)) {
            w->err = EACCES;
            snprintf(w->err_msg, sizeof(w->err_msg),
                     "stream %u (port %u): authentication failed",
                     w->stream_idx, (unsigned)w->port);
            goto out;
        }
    }

    uint8_t hdr[16];
    int hdr_err = recv_exact(cfd, hdr, sizeof(hdr));
    if (hdr_err != 0) {
        w->err = hdr_err;
        snprintf(w->err_msg, sizeof(w->err_msg),
                 "stream %u (port %u): failed to read 16-byte header",
                 w->stream_idx, (unsigned)w->port);
        goto out;
    }

    uint64_t off = read_u64_le(hdr);
    uint64_t len = read_u64_le(hdr + 8);
    if (off > ctx->total_bytes || len > ctx->total_bytes - off) {
        w->err = EINVAL;
        snprintf(w->err_msg, sizeof(w->err_msg),
                 "stream %u: header range [off=%llu, len=%llu] exceeds total_bytes=%llu",
                 w->stream_idx, (unsigned long long)off,
                 (unsigned long long)len, (unsigned long long)ctx->total_bytes);
        goto out;
    }
    w->hdr_offset = off;
    w->hdr_len = len;

    uint64_t rem = len;
    uint64_t cur_off = off;
    while (rem > 0) {
        size_t want = (rem > (uint64_t)Q4_RECV_BUF_BYTES) ? (size_t)Q4_RECV_BUF_BYTES : (size_t)rem;
        size_t filled = 0;
        while (filled < want) {
            ssize_t got = recv(cfd, buf + filled, want - filled, 0);
            if (got < 0) {
                if (errno == EINTR) continue;
                w->err = errno;
                snprintf(w->err_msg, sizeof(w->err_msg),
                         "stream %u: recv error at +%llu/%llu: %s",
                         w->stream_idx, (unsigned long long)(w->bytes_received + filled),
                         (unsigned long long)len, strerror(w->err));
                goto out;
            }
            if (got == 0) {
                w->err = EPIPE;
                snprintf(w->err_msg, sizeof(w->err_msg),
                         "stream %u: unexpected EOF at %llu/%llu bytes",
                         w->stream_idx, (unsigned long long)(w->bytes_received + filled),
                         (unsigned long long)len);
                goto out;
            }
            filled += (size_t)got;
        }
        if (pwrite_all(ctx->out_fd, buf, filled, cur_off) != 0) {
            w->err = errno ? errno : EIO;
            snprintf(w->err_msg, sizeof(w->err_msg),
                     "stream %u: pwrite failed at off=%llu: %s",
                     w->stream_idx, (unsigned long long)cur_off, strerror(w->err));
            goto out;
        }
        cur_off += (uint64_t)filled;
        rem -= (uint64_t)filled;
        w->bytes_received += (uint64_t)filled;
    }

out:
    if (cfd >= 0) close(cfd);
    if (w->listen_fd >= 0) {
        close(w->listen_fd);
        w->listen_fd = -1;
    }
    free(buf);
    return NULL;
}

static int bind_listen_socket(const struct in_addr *bind_addr, uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    /* Set SO_RCVBUF before listen() so kernel negotiates TCP window scale for 4 MiB on SYN-ACK */
    int rcvbuf = Q4_SOCK_RCVBUF_BYTES;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr = *bind_addr;
    addr.sin_port = htons(port);

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    if (listen(fd, 4) != 0) {
        int saved = errno;
        close(fd);
        errno = saved;
        return -1;
    }
    return fd;
}

typedef struct {
    uint64_t off;
    uint64_t len;
} range_t;

static int cmp_range(const void *a, const void *b) {
    const range_t *ra = (const range_t *)a;
    const range_t *rb = (const range_t *)b;
    if (ra->off < rb->off) return -1;
    if (ra->off > rb->off) return 1;
    if (ra->len < rb->len) return -1;
    if (ra->len > rb->len) return 1;
    return 0;
}

static bool parse_u64(const char *s, uint64_t *out) {
    if (!s || !s[0] || s[0] == '-') return false;
    errno = 0;
    char *endp = NULL;
    unsigned long long v = strtoull(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0') return false;
    *out = (uint64_t)v;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
                "Usage: %s <out_path> <total_bytes> <base_port> <n_streams> "
                "[--bind <ipv4>] [--token <32-hex>] [--allow-unauth-lan] [--keep-partial <tmp_path>]\n",
                argv[0]);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);

    const char *out_path = argv[1];
    uint64_t total_bytes = 0, base_port_u64 = 0, n_streams_u64 = 0;
    if (!parse_u64(argv[2], &total_bytes) ||
        !parse_u64(argv[3], &base_port_u64) ||
        !parse_u64(argv[4], &n_streams_u64) ||
        n_streams_u64 < 1u || n_streams_u64 > Q4_MAX_STREAMS ||
        base_port_u64 < 1024u || base_port_u64 > 65535u ||
        base_port_u64 > 65535u - (n_streams_u64 - 1u)) {
        fprintf(stderr, "q4-fastrecv: invalid arguments (streams 1..%u, ports 1024..65535)\n",
                Q4_MAX_STREAMS);
        return 2;
    }

    const char *bind_ip = "127.0.0.1";
    const char *token_hex = NULL;
    const char *keep_partial_path = NULL;
    bool allow_unauth_lan = false;
    for (int i = 5; i < argc; ++i) {
        if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) {
            bind_ip = argv[++i];
        } else if (strcmp(argv[i], "--token") == 0 && i + 1 < argc) {
            token_hex = argv[++i];
        } else if (strcmp(argv[i], "--keep-partial") == 0 && i + 1 < argc) {
            keep_partial_path = argv[++i];
        } else if (strcmp(argv[i], "--allow-unauth-lan") == 0) {
            allow_unauth_lan = true;
        } else {
            fprintf(stderr, "q4-fastrecv: unknown or incomplete option: %s\n", argv[i]);
            return 2;
        }
    }

    struct in_addr bind_addr;
    if (inet_pton(AF_INET, bind_ip, &bind_addr) != 1) {
        fprintf(stderr, "q4-fastrecv: invalid --bind IPv4 address: %s\n", bind_ip);
        return 2;
    }

    uint8_t token_bytes[16] = {0};
    bool has_token = false;
    if (token_hex) {
        if (!parse_token_hex16(token_hex, token_bytes)) {
            fprintf(stderr, "q4-fastrecv: invalid --token (must be 32 hex chars)\n");
            return 2;
        }
        has_token = true;
    }
    if (strcmp(bind_ip, "127.0.0.1") != 0 && !has_token && !allow_unauth_lan) {
        fprintf(stderr,
                "q4-fastrecv: refusing unauthenticated non-loopback bind (%s); "
                "pass --token <32-hex> (or --allow-unauth-lan)\n",
                bind_ip);
        return 2;
    }

    const uint16_t base_port = (uint16_t)base_port_u64;
    const uint32_t n_streams = (uint32_t)n_streams_u64;

    char tmp_path[PATH_MAX];
    if (keep_partial_path) {
        if (snprintf(tmp_path, sizeof(tmp_path), "%s", keep_partial_path) >= (int)sizeof(tmp_path)) {
            fprintf(stderr, "q4-fastrecv: --keep-partial path too long\n");
            return 2;
        }
    } else {
        if (snprintf(tmp_path, sizeof(tmp_path), "%s.q4fasttmp.%ld", out_path, (long)getpid()) >= (int)sizeof(tmp_path)) {
            fprintf(stderr, "q4-fastrecv: output path too long\n");
            return 2;
        }
    }

    int open_flags = keep_partial_path ? (O_CREAT | O_RDWR | O_TRUNC) : (O_CREAT | O_EXCL | O_RDWR);
    int fd = open(tmp_path, open_flags, 0644);
    if (fd < 0) {
        fprintf(stderr, "q4-fastrecv: open('%s') failed: %s\n", tmp_path, strerror(errno));
        return 1;
    }

    if (total_bytes > 0) {
        if (ftruncate(fd, (off_t)total_bytes) != 0) {
            fprintf(stderr, "q4-fastrecv: ftruncate(%llu) failed: %s\n",
                    (unsigned long long)total_bytes, strerror(errno));
            close(fd);
            if (!keep_partial_path) (void)unlink(tmp_path);
            return 1;
        }
#if defined(__linux__) || defined(__ANDROID__)
        int fa_rc = posix_fallocate(fd, 0, (off_t)total_bytes);
        if (fa_rc == ENOSPC) {
            fprintf(stderr, "q4-fastrecv: posix_fallocate(%llu): no space left on device\n",
                    (unsigned long long)total_bytes);
            close(fd);
            if (!keep_partial_path) (void)unlink(tmp_path);
            return 1;
        }
        /* Ignore EOPNOTSUPP/EINVAL on filesystems without fallocate; ftruncate already sized fd */
#endif
    }

    shared_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.out_fd = fd;
    ctx.total_bytes = total_bytes;
    ctx.has_token = has_token;
    if (has_token) memcpy(ctx.token, token_bytes, sizeof(token_bytes));
    atomic_init(&ctx.any_started, 0);
    pthread_mutex_init(&ctx.t_mu, NULL);
    ctx.t_first_accept = now_monotonic_sec();

    stream_worker_t workers[Q4_MAX_STREAMS];
    pthread_t ths[Q4_MAX_STREAMS];
    memset(workers, 0, sizeof(workers));
    for (uint32_t i = 0; i < n_streams; i++) workers[i].listen_fd = -1;

    /* Bind and listen all ports BEFORE spawning threads so sender can connect immediately */
    for (uint32_t i = 0; i < n_streams; i++) {
        workers[i].ctx = &ctx;
        workers[i].stream_idx = i;
        workers[i].port = (uint16_t)(base_port + i);
        workers[i].listen_fd = bind_listen_socket(&bind_addr, workers[i].port);
        if (workers[i].listen_fd < 0) {
            fprintf(stderr, "q4-fastrecv: bind/listen %s:%u failed: %s\n",
                    bind_ip, (unsigned)workers[i].port, strerror(errno));
            for (uint32_t j = 0; j < i; j++) close(workers[j].listen_fd);
            pthread_mutex_destroy(&ctx.t_mu);
            close(fd);
            if (!keep_partial_path) (void)unlink(tmp_path);
            return 1;
        }
    }

    printf("READY bind=%s base_port=%u streams=%u total_bytes=%llu auth=%s\n",
           bind_ip, (unsigned)base_port, n_streams, (unsigned long long)total_bytes,
           has_token ? "on" : "off");
    fflush(stdout);

    uint32_t created = 0;
    for (uint32_t i = 0; i < n_streams; i++) {
        if (pthread_create(&ths[i], NULL, stream_worker_main, &workers[i]) != 0) {
            fprintf(stderr, "q4-fastrecv: pthread_create(%u) failed\n", i);
            workers[i].err = errno ? errno : EAGAIN;
            break;
        }
        created++;
    }

    for (uint32_t i = 0; i < created; i++) {
        pthread_join(ths[i], NULL);
    }
    for (uint32_t i = created; i < n_streams; i++) {
        if (workers[i].listen_fd >= 0) close(workers[i].listen_fd);
    }

    double t_end = now_monotonic_sec();
    double t_start;
    pthread_mutex_lock(&ctx.t_mu);
    t_start = ctx.t_first_accept;
    pthread_mutex_unlock(&ctx.t_mu);
    pthread_mutex_destroy(&ctx.t_mu);

    uint64_t total_got = 0;
    bool ok = (created == n_streams);
    range_t ranges[Q4_MAX_STREAMS];
    uint32_t n_ranges = 0;

    for (uint32_t i = 0; i < n_streams; i++) {
        total_got += workers[i].bytes_received;
        if (workers[i].err != 0) {
            ok = false;
            if (workers[i].err_msg[0]) {
                fprintf(stderr, "q4-fastrecv: %s\n", workers[i].err_msg);
            }
        } else if (workers[i].hdr_len > 0) {
            ranges[n_ranges].off = workers[i].hdr_offset;
            ranges[n_ranges].len = workers[i].hdr_len;
            n_ranges++;
        }
    }

    /* Verify exact disjoint byte-for-byte coverage of [0, total_bytes) */
    if (ok) {
        qsort(ranges, n_ranges, sizeof(range_t), cmp_range);
        uint64_t cursor = 0;
        for (uint32_t i = 0; i < n_ranges; i++) {
            if (ranges[i].off != cursor) {
                ok = false;
                fprintf(stderr,
                        "q4-fastrecv: coverage gap/overlap at cursor=%llu vs stream off=%llu\n",
                        (unsigned long long)cursor, (unsigned long long)ranges[i].off);
                break;
            }
            cursor += ranges[i].len;
        }
        if (ok && (cursor != total_bytes || total_got != total_bytes)) {
            ok = false;
            fprintf(stderr,
                    "q4-fastrecv: size mismatch: received=%llu covered=%llu expected=%llu\n",
                    (unsigned long long)total_got, (unsigned long long)cursor,
                    (unsigned long long)total_bytes);
        }
    }

    if (ok && fsync(fd) != 0) {
        ok = false;
        fprintf(stderr, "q4-fastrecv: fsync('%s') failed: %s\n", tmp_path, strerror(errno));
    }

    int close_rc = close(fd);
    if (close_rc != 0) {
        ok = false;
        fprintf(stderr, "q4-fastrecv: close('%s') failed: %s\n", tmp_path, strerror(errno));
    }

    if (ok) {
        if (rename(tmp_path, out_path) != 0) {
            ok = false;
            fprintf(stderr, "q4-fastrecv: rename('%s' -> '%s') failed: %s\n",
                    tmp_path, out_path, strerror(errno));
            if (!keep_partial_path) (void)unlink(tmp_path);
        }
    } else if (!keep_partial_path) {
        (void)unlink(tmp_path);
    }

    double elapsed = t_end - t_start;
    if (elapsed < 1e-6) elapsed = 1e-6;
    double mib_s = ((double)total_got / (1024.0 * 1024.0)) / elapsed;
    printf("q4-fastrecv: received %llu / %llu bytes in %.3f s (%.2f MB/s, %u streams)\n",
           (unsigned long long)total_got, (unsigned long long)total_bytes,
           elapsed, mib_s, n_streams);
    fflush(stdout);

    return ok ? 0 : 1;
}
