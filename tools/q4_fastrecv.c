/*
 * q4_fastrecv.c - Zero-dependency multi-stream raw-TCP file receiver for Android/Linux
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Usage:
 *   ./q4-fastrecv <out_path> <total_bytes> <base_port> <n_streams>
 *
 * Protocol (per stream i on TCP port base_port + i):
 *   1. Sender connects outbound to receiver (avoids host inbound firewall).
 *   2. Sender writes 16-byte little-endian header:
 *        uint64_t offset;  // byte offset into <out_path>
 *        uint64_t len;     // exact payload length for this stream
 *   3. Sender streams `len` raw bytes; receiver writes directly via pwrite(fd, buf, n, off)
 *      using 1 MiB aligned buffers (zero temp files, zero merge copy).
 *   4. Receiver closes the stream socket after pwrite completes, verifies disjoint
 *      full coverage of [0, total_bytes), prints received bytes & MB/s, and exits 0
 *      strictly when exact total_bytes were received cleanly.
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
            return -1;
        }
        if (r == 0) return -1;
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
    _Atomic int     any_started;
    pthread_mutex_t t_mu;
    double          t_first_accept;
} shared_ctx_t;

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

    uint8_t hdr[16];
    if (recv_exact(cfd, hdr, sizeof(hdr)) != 0) {
        w->err = errno ? errno : EPIPE;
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

static int bind_listen_socket(uint16_t port) {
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
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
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
    if (argc != 5) {
        fprintf(stderr, "Usage: %s <out_path> <total_bytes> <base_port> <n_streams>\n", argv[0]);
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);

    const char *out_path = argv[1];
    uint64_t total_bytes = 0, base_port_u64 = 0, n_streams_u64 = 0;
    if (!parse_u64(argv[2], &total_bytes) ||
        !parse_u64(argv[3], &base_port_u64) ||
        !parse_u64(argv[4], &n_streams_u64) ||
        n_streams_u64 < 1u || n_streams_u64 > Q4_MAX_STREAMS ||
        base_port_u64 < 1024u || base_port_u64 + n_streams_u64 - 1u > 65535u) {
        fprintf(stderr, "q4-fastrecv: invalid arguments (streams 1..%u, ports 1024..65535)\n",
                Q4_MAX_STREAMS);
        return 2;
    }

    const uint16_t base_port = (uint16_t)base_port_u64;
    const uint32_t n_streams = (uint32_t)n_streams_u64;

    int fd = open(out_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "q4-fastrecv: open('%s') failed: %s\n", out_path, strerror(errno));
        return 1;
    }

    if (total_bytes > 0) {
        if (ftruncate(fd, (off_t)total_bytes) != 0) {
            fprintf(stderr, "q4-fastrecv: ftruncate(%llu) failed: %s\n",
                    (unsigned long long)total_bytes, strerror(errno));
            close(fd);
            return 1;
        }
#if defined(__linux__) || defined(__ANDROID__)
        int fa_rc = posix_fallocate(fd, 0, (off_t)total_bytes);
        if (fa_rc == ENOSPC) {
            fprintf(stderr, "q4-fastrecv: posix_fallocate(%llu): no space left on device\n",
                    (unsigned long long)total_bytes);
            close(fd);
            return 1;
        }
        /* Ignore EOPNOTSUPP/EINVAL on filesystems without fallocate; ftruncate already sized fd */
#endif
    }

    shared_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.out_fd = fd;
    ctx.total_bytes = total_bytes;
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
        workers[i].listen_fd = bind_listen_socket(workers[i].port);
        if (workers[i].listen_fd < 0) {
            fprintf(stderr, "q4-fastrecv: bind/listen port %u failed: %s\n",
                    (unsigned)workers[i].port, strerror(errno));
            for (uint32_t j = 0; j < i; j++) close(workers[j].listen_fd);
            pthread_mutex_destroy(&ctx.t_mu);
            close(fd);
            return 1;
        }
    }

    printf("READY base_port=%u streams=%u total_bytes=%llu\n",
           (unsigned)base_port, n_streams, (unsigned long long)total_bytes);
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

    int close_rc = close(fd);

    uint64_t total_got = 0;
    bool ok = (created == n_streams) && (close_rc == 0);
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

    if (close_rc != 0) {
        fprintf(stderr, "q4-fastrecv: close('%s') failed: %s\n", out_path, strerror(errno));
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

    double elapsed = t_end - t_start;
    if (elapsed < 1e-6) elapsed = 1e-6;
    double mib_s = ((double)total_got / (1024.0 * 1024.0)) / elapsed;
    printf("q4-fastrecv: received %llu / %llu bytes in %.3f s (%.2f MB/s, %u streams)\n",
           (unsigned long long)total_got, (unsigned long long)total_bytes,
           elapsed, mib_s, n_streams);
    fflush(stdout);

    return ok ? 0 : 1;
}
