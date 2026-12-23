/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex_math.c — Bare-Metal ARM64 I8MM/SDOT/NEON Math, Mid-Core Pool,
 *                    HW SHA-256 & Zero-Malloc W4A8/Q8 GEMM/GEMV Engine
 */

#define _GNU_SOURCE
#include "q4_reflex.h"

#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/auxv.h>
#ifndef HWCAP_SHA2
#define HWCAP_SHA2    (1UL << 6)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM   (1UL << 13)
#endif
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static inline void rf_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

/* =========================================================================
 * 1. Timing, Sleep & Runtime CPU Capability Detection
 * ========================================================================= */

uint64_t q4_reflex_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

void q4_reflex_sleep_ns(uint64_t ns) {
    if (ns == 0ULL) return;
    struct timespec req, rem;
    req.tv_sec  = (time_t)(ns / 1000000000ULL);
    req.tv_nsec = (long)(ns % 1000000000ULL);
    while (nanosleep(&req, &rem) == -1 && errno == EINTR) {
        req = rem;
    }
}

const char *q4_reflex_backend_name(q4_reflex_backend_t b) {
    switch (b) {
        case Q4_RF_BACKEND_ARM64_I8MM: return "arm64_i8mm";
        case Q4_RF_BACKEND_ARM64_SDOT: return "arm64_sdot";
        default:                       return "cpu_scalar";
    }
}

#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
static pthread_once_t      g_rf_hwcap_once    = PTHREAD_ONCE_INIT;
static unsigned long       g_rf_hwcap1        = 0UL;
static unsigned long       g_rf_hwcap2        = 0UL;
static q4_reflex_backend_t g_rf_detected_be   = Q4_RF_BACKEND_SCALAR;
static bool                g_rf_has_hw_sha256 = false;

static void rf_init_hwcap_once(void) {
    g_rf_hwcap1 = getauxval(AT_HWCAP);
    g_rf_hwcap2 = getauxval(AT_HWCAP2);
    /* I8MM GEMM path shares SDOT GEMV kernels for M=1, so require BOTH I8MM and ASIMDDP. */
    if ((g_rf_hwcap2 & HWCAP2_I8MM) && (g_rf_hwcap1 & HWCAP_ASIMDDP)) {
        g_rf_detected_be = Q4_RF_BACKEND_ARM64_I8MM;
    } else if (g_rf_hwcap1 & HWCAP_ASIMDDP) {
        g_rf_detected_be = Q4_RF_BACKEND_ARM64_SDOT;
    } else {
        g_rf_detected_be = Q4_RF_BACKEND_SCALAR;
    }
    g_rf_has_hw_sha256 = (g_rf_hwcap1 & HWCAP_SHA2) != 0UL;
}
#endif

q4_reflex_backend_t q4_reflex_detect_backend(void) {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    pthread_once(&g_rf_hwcap_once, rf_init_hwcap_once);
    return g_rf_detected_be;
#else
    return Q4_RF_BACKEND_SCALAR;
#endif
}

bool q4_reflex_has_hw_sha256(void) {
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
    pthread_once(&g_rf_hwcap_once, rf_init_hwcap_once);
    return g_rf_has_hw_sha256;
#else
    return false;
#endif
}

static inline q4_reflex_backend_t rf_clamp_backend(q4_reflex_backend_t req) {
    const q4_reflex_backend_t max_be = q4_reflex_detect_backend();
    if ((int)req < (int)Q4_RF_BACKEND_SCALAR) return Q4_RF_BACKEND_SCALAR;
    if ((int)req > (int)max_be) return max_be;
    return req;
}

/* =========================================================================
 * 2. FIPS 180-4 SHA-256 (ARMv8-A HW Crypto Accelerated) & IEEE 802.3 CRC32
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

static void sha256_compress_scalar(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (uint32_t i = 0u; i < 16u; i++) {
        w[i] = ((uint32_t)block[i * 4u + 0u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u)  |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (uint32_t i = 16u; i < 64u; i++) {
        uint32_t s0 = rotr32(w[i - 15u], 7u)  ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = rotr32(w[i - 2u], 17u)  ^ rotr32(w[i - 2u], 19u)  ^ (w[i - 2u] >> 10u);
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

static void sha256_process_blocks(q4_rf_sha256_ctx_t *ctx, const uint8_t *data, size_t nblocks) {
    if (nblocks == 0u) return;
#if defined(__aarch64__)
    if (ctx->use_hw) {
        q4rf_sha256_blocks_arm64(ctx->state, data, nblocks, k_sha256_k);
        return;
    }
#endif
    for (size_t i = 0u; i < nblocks; i++) {
        sha256_compress_scalar(ctx->state, data + i * 64u);
    }
}

void q4_rf_sha256_init(q4_rf_sha256_ctx_t *ctx) {
    if (!ctx) return;
    ctx->state[0]    = 0x6a09e667u;
    ctx->state[1]    = 0xbb67ae85u;
    ctx->state[2]    = 0x3c6ef372u;
    ctx->state[3]    = 0xa54ff53au;
    ctx->state[4]    = 0x510e527fu;
    ctx->state[5]    = 0x9b05688cu;
    ctx->state[6]    = 0x1f83d9abu;
    ctx->state[7]    = 0x5be0cd19u;
    ctx->total_bytes = 0ULL;
    ctx->buf_len     = 0u;
    ctx->use_hw      = q4_reflex_has_hw_sha256();
}

void q4_rf_sha256_update(q4_rf_sha256_ctx_t *ctx, const void *data, size_t len) {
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
            sha256_process_blocks(ctx, ctx->buf, 1u);
            ctx->buf_len = 0u;
        }
    }
    if (len >= 64u) {
        const size_t nblk = len / 64u;
        sha256_process_blocks(ctx, p, nblk);
        p   += nblk * 64u;
        len -= nblk * 64u;
    }
    if (len > 0u) {
        memcpy(ctx->buf, p, len);
        ctx->buf_len = len;
    }
}

void q4_rf_sha256_final(q4_rf_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    if (!ctx || !out_digest) return;
    if (ctx->buf_len >= 64u) {
        memset(out_digest, 0, 32u);
        return;
    }
    const uint64_t bit_len = ctx->total_bytes * 8ULL;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        sha256_process_blocks(ctx, ctx->buf, 1u);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    sha256_process_blocks(ctx, ctx->buf, 1u);
    for (uint32_t i = 0u; i < 8u; i++) {
        out_digest[i * 4u + 0u] = (uint8_t)(ctx->state[i] >> 24u);
        out_digest[i * 4u + 1u] = (uint8_t)(ctx->state[i] >> 16u);
        out_digest[i * 4u + 2u] = (uint8_t)(ctx->state[i] >> 8u);
        out_digest[i * 4u + 3u] = (uint8_t)(ctx->state[i]);
    }
}

void q4_rf_sha256_buf(const void *data, size_t len, uint8_t out_digest[32], bool *out_hw_used) {
    q4_rf_sha256_ctx_t ctx;
    q4_rf_sha256_init(&ctx);
    if (out_hw_used) *out_hw_used = ctx.use_hw;
    q4_rf_sha256_update(&ctx, data, len);
    q4_rf_sha256_final(&ctx, out_digest);
}

static uint32_t       g_rf_crc32_tbl[256];
static pthread_once_t g_rf_crc32_once = PTHREAD_ONCE_INIT;

static void rf_init_crc32_tbl(void) {
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        g_rf_crc32_tbl[i] = c;
    }
}

uint32_t q4_rf_crc32(uint32_t crc_init, const void *data, size_t len) {
    pthread_once(&g_rf_crc32_once, rf_init_crc32_tbl);
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~crc_init;
    for (size_t i = 0u; i < len; i++) {
        crc = g_rf_crc32_tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8u);
    }
    return ~crc;
}

/* =========================================================================
 * 3. IEEE-754 Binary16 <-> Float32 Conversions
 * ========================================================================= */

float q4_rf_fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    const uint32_t exp  = (uint32_t)((h >> 10u) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 14u;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) { m <<= 1u; e--; }
            m &= 0x03FFu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t q4_rf_f32_to_fp16(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t  exp  = (int32_t)((bits >> 23u) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (((bits >> 23u) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t m = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((m + 0x00001000u) >> 13u));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t round_bias = 0x00000FFFu + ((mant >> 13u) & 1u);
    uint32_t res = ((uint32_t)exp << 10u) + ((mant + round_bias) >> 13u);
    if (res >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | res);
}

/* =========================================================================
 * 4. Mid-Core Pinned Hybrid Spin-Then-Park Thread Pool
 * ========================================================================= */

#define Q4_RF_MAX_THREADS  8u
#define Q4_RF_SPIN_ITERS   16384u

static uint64_t rf_online_cpu_mask(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n <= 0L) return 1ULL;
    if (n >= 64L) return ~0ULL;
    return (1ULL << (uint32_t)n) - 1ULL;
}

static uint64_t rf_resolve_core_mask(uint64_t req_mask) {
    const uint64_t online = rf_online_cpu_mask();
    if (req_mask == ~0ULL) return online;
    if (req_mask == 0ULL) {
        /* Default 2p-4p mid-core pinning [2..5] on 8-core Snapdragon SoCs */
        uint64_t mid = Q4_RF_DEFAULT_MID_CORE_MASK & online;
        if (mid != 0ULL && (online & (1ULL << 5u)) != 0ULL) {
            return mid;
        }
        return online;
    }
    uint64_t eff = req_mask & online;
    return (eff != 0ULL) ? eff : online;
}

static void rf_apply_thread_affinity(uint64_t mask) {
#if defined(__linux__) || defined(__ANDROID__)
    if (mask == 0ULL) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (uint32_t c = 0u; c < 64u && c < (uint32_t)CPU_SETSIZE; c++) {
        if ((mask & (1ULL << c)) != 0ULL) {
            CPU_SET((int)c, &set);
        }
    }
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)mask;
#endif
}

struct q4_rf_tpool {
    pthread_mutex_t   dispatch_mu;
    pthread_mutex_t   mu;
    pthread_cond_t    start_cv;
    pthread_cond_t    done_cv;
    pthread_t         ths[Q4_RF_MAX_THREADS];
    uint32_t          n_workers;

    _Atomic bool      stop;
    _Atomic uint64_t  gen;
    _Atomic uint32_t  done_cnt;
    _Atomic uint32_t  sleeping;
    _Atomic uint32_t  main_waiting;
    _Atomic uint64_t  affinity_mask;
    _Atomic uint32_t  affinity_gen;

    uint32_t          active_nt;
    q4_rf_par_fn      fn;
    void             *arg;
};

typedef struct rf_worker_arg {
    q4_rf_tpool_t *pool;
    uint32_t       tid;
} rf_worker_arg_t;

static void *rf_tpool_worker(void *p) {
    rf_worker_arg_t *wa = (rf_worker_arg_t *)p;
    q4_rf_tpool_t *pool = wa->pool;
    const uint32_t tid  = wa->tid;
    free(wa);

    uint32_t seen_aff = atomic_load_explicit(&pool->affinity_gen, memory_order_acquire);
    rf_apply_thread_affinity(atomic_load_explicit(&pool->affinity_mask, memory_order_acquire));

    uint64_t seen = 0ULL;
    for (;;) {
        uint64_t cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
        if (cur == seen) {
            uint32_t spins = 0u;
            while (cur == seen &&
                   !atomic_load_explicit(&pool->stop, memory_order_acquire) &&
                   spins < Q4_RF_SPIN_ITERS) {
                rf_cpu_relax();
                cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
                spins++;
            }
            if (cur == seen && !atomic_load_explicit(&pool->stop, memory_order_acquire)) {
                pthread_mutex_lock(&pool->mu);
                atomic_fetch_add_explicit(&pool->sleeping, 1u, memory_order_seq_cst);
                while (!atomic_load_explicit(&pool->stop, memory_order_seq_cst) &&
                       atomic_load_explicit(&pool->gen, memory_order_seq_cst) == seen) {
                    pthread_cond_wait(&pool->start_cv, &pool->mu);
                }
                atomic_fetch_sub_explicit(&pool->sleeping, 1u, memory_order_seq_cst);
                pthread_mutex_unlock(&pool->mu);
                cur = atomic_load_explicit(&pool->gen, memory_order_acquire);
            }
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) break;
        seen = cur;

        uint32_t ag = atomic_load_explicit(&pool->affinity_gen, memory_order_acquire);
        if (ag != seen_aff) {
            seen_aff = ag;
            rf_apply_thread_affinity(atomic_load_explicit(&pool->affinity_mask, memory_order_acquire));
        }

        if (tid < pool->active_nt && pool->fn) {
            pool->fn(pool->arg, tid, pool->active_nt);
        }

        const uint32_t prev = atomic_fetch_add_explicit(&pool->done_cnt, 1u, memory_order_seq_cst);
        if (prev + 1u >= pool->n_workers) {
            if (atomic_load_explicit(&pool->main_waiting, memory_order_seq_cst) != 0u) {
                pthread_mutex_lock(&pool->mu);
                pthread_cond_signal(&pool->done_cv);
                pthread_mutex_unlock(&pool->mu);
            }
        }
    }
    return NULL;
}

q4_rf_tpool_t *q4_rf_tpool_create(uint32_t num_threads,
                                  uint64_t core_affinity_mask,
                                  uint64_t *out_applied_mask) {
    if (num_threads == 0u) num_threads = Q4_RF_DEFAULT_THREADS;
    if (num_threads > Q4_RF_MAX_THREADS) num_threads = Q4_RF_MAX_THREADS;

    const uint64_t eff_mask = rf_resolve_core_mask(core_affinity_mask);
    if (out_applied_mask) *out_applied_mask = eff_mask;

    q4_rf_tpool_t *pool = (q4_rf_tpool_t *)calloc(1u, sizeof(*pool));
    if (!pool) return NULL;
    pthread_mutex_init(&pool->dispatch_mu, NULL);
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->start_cv, NULL);
    pthread_cond_init(&pool->done_cv, NULL);
    atomic_init(&pool->stop, false);
    atomic_init(&pool->gen, 0ULL);
    atomic_init(&pool->done_cnt, 0u);
    atomic_init(&pool->sleeping, 0u);
    atomic_init(&pool->main_waiting, 0u);
    atomic_init(&pool->affinity_mask, eff_mask);
    atomic_init(&pool->affinity_gen, 1u);

    /* Pin ONLY pool worker threads; never hijack the caller thread's CPU affinity. */
    const uint32_t nw = (num_threads > 1u) ? (num_threads - 1u) : 0u;
    for (uint32_t i = 0u; i < nw; i++) {
        rf_worker_arg_t *wa = (rf_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) break;
        wa->pool = pool;
        wa->tid  = i + 1u;
        if (pthread_create(&pool->ths[pool->n_workers], NULL, rf_tpool_worker, wa) != 0) {
            free(wa);
            break;
        }
        pool->n_workers++;
    }
    return pool;
}

void q4_rf_tpool_destroy(q4_rf_tpool_t *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    atomic_store_explicit(&pool->stop, true, memory_order_seq_cst);
    pthread_cond_broadcast(&pool->start_cv);
    pthread_mutex_unlock(&pool->mu);
    for (uint32_t i = 0u; i < pool->n_workers; i++) {
        pthread_join(pool->ths[i], NULL);
    }
    pthread_cond_destroy(&pool->done_cv);
    pthread_cond_destroy(&pool->start_cv);
    pthread_mutex_destroy(&pool->mu);
    pthread_mutex_destroy(&pool->dispatch_mu);
    free(pool);
}

uint32_t q4_rf_tpool_size(const q4_rf_tpool_t *pool) {
    return pool ? (pool->n_workers + 1u) : 1u;
}

int q4_rf_tpool_set_affinity(q4_rf_tpool_t *pool,
                             uint64_t core_affinity_mask,
                             uint64_t *out_applied_mask) {
    if (!pool) return Q4_RF_ERR_ARG;
    const uint64_t eff = rf_resolve_core_mask(core_affinity_mask);
    atomic_store_explicit(&pool->affinity_mask, eff, memory_order_release);
    atomic_fetch_add_explicit(&pool->affinity_gen, 1u, memory_order_release);
    /* Only worker threads adopt the updated affinity mask on dispatch; caller affinity untouched. */
    if (out_applied_mask) *out_applied_mask = eff;
    return Q4_RF_OK;
}

static void rf_tpool_wait_workers(q4_rf_tpool_t *pool) {
    uint32_t spins = 0u;
    while (atomic_load_explicit(&pool->done_cnt, memory_order_acquire) < pool->n_workers &&
           spins < Q4_RF_SPIN_ITERS) {
        rf_cpu_relax();
        spins++;
    }
    if (atomic_load_explicit(&pool->done_cnt, memory_order_acquire) < pool->n_workers) {
        pthread_mutex_lock(&pool->mu);
        atomic_store_explicit(&pool->main_waiting, 1u, memory_order_seq_cst);
        while (atomic_load_explicit(&pool->done_cnt, memory_order_seq_cst) < pool->n_workers) {
            pthread_cond_wait(&pool->done_cv, &pool->mu);
        }
        atomic_store_explicit(&pool->main_waiting, 0u, memory_order_seq_cst);
        pthread_mutex_unlock(&pool->mu);
    }
}

void q4_rf_tpool_run(q4_rf_tpool_t *pool, uint32_t n_tasks, q4_rf_par_fn fn, void *arg) {
    if (!fn || n_tasks == 0u) return;
    if (!pool || pool->n_workers == 0u || n_tasks <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    uint32_t nt = pool->n_workers + 1u;
    if (n_tasks < nt) nt = n_tasks;

    if (pthread_mutex_trylock(&pool->dispatch_mu) != 0) {
        fn(arg, 0u, 1u);
        return;
    }
    pool->fn        = fn;
    pool->arg       = arg;
    pool->active_nt = nt;
    atomic_store_explicit(&pool->done_cnt, 0u, memory_order_relaxed);

    const uint64_t next_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed) + 1ULL;
    atomic_store_explicit(&pool->gen, next_gen, memory_order_seq_cst);
    if (atomic_load_explicit(&pool->sleeping, memory_order_seq_cst) > 0u) {
        pthread_mutex_lock(&pool->mu);
        pthread_cond_broadcast(&pool->start_cv);
        pthread_mutex_unlock(&pool->mu);
    }

    fn(arg, 0u, nt);
    rf_tpool_wait_workers(pool);
    pthread_mutex_unlock(&pool->dispatch_mu);
}

/* =========================================================================
 * 5. Quantization Packers, Dequantizers & Pre-Allocated GEMM Scratch
 * ========================================================================= */

static inline int8_t rf_clamp_i8(int32_t v) {
    if (v < -127) return -127;
    if (v >  127) return  127;
    return (int8_t)v;
}

static inline uint8_t rf_clamp_u4(int32_t v) {
    if (v < 0)  return 0u;
    if (v > 15) return 15u;
    return (uint8_t)v;
}

static inline float rf_load_f32_unaligned(const uint8_t *p) {
    float v = 0.0f;
    memcpy(&v, p, sizeof(float));
    return v;
}

int q4_rf_quantize_q8_row(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst) {
    if (!w_f32 || !dst || rows == 0u || cols == 0u) return Q4_RF_ERR_ARG;
    int8_t  *q  = (int8_t *)dst;
    uint8_t *sb = dst + (size_t)rows * (size_t)cols;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *src = w_f32 + (size_t)r * cols;
        int8_t      *qr  = q + (size_t)r * cols;
        float amax = 0.0f;
        for (uint32_t c = 0u; c < cols; c++) {
            float a = fabsf(src[c]);
            if (a > amax) amax = a;
        }
        const float sc  = amax / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        memcpy(sb + (size_t)r * sizeof(float), &sc, sizeof(float));
        for (uint32_t c = 0u; c < cols; c++) {
            qr[c] = rf_clamp_i8((int32_t)lrintf(src[c] * inv));
        }
    }
    return Q4_RF_OK;
}

int q4_rf_quantize_w4_g64(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst) {
    if (!w_f32 || !dst || rows == 0u || cols == 0u || (cols & 63u) != 0u) {
        return Q4_RF_ERR_ARG;
    }
    const uint32_t ng = cols / 64u;
    uint8_t *out = dst;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *row = w_f32 + (size_t)r * cols;
        for (uint32_t g = 0u; g < ng; g++) {
            const float *src = row + (size_t)g * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            const uint16_t d16 = q4_rf_f32_to_fp16(amax / 7.0f);
            const float    df  = q4_rf_fp16_to_f32(d16);
            const float    inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            out[0] = (uint8_t)(d16 & 0xFFu);
            out[1] = (uint8_t)(d16 >> 8u);
            uint8_t *qs = out + 2u;
            for (uint32_t i = 0u; i < 32u; i++) {
                int32_t q0 = (int32_t)lrintf(src[i]       * inv) + 8;
                int32_t q1 = (int32_t)lrintf(src[i + 32u] * inv) + 8;
                qs[i] = (uint8_t)(rf_clamp_u4(q0) | (uint8_t)(rf_clamp_u4(q1) << 4u));
            }
            out += Q4_RF_W4_G64_BLK_BYTES;
        }
    }
    return Q4_RF_OK;
}

int q4_rf_quantize_q4_0(const float *w_f32, uint32_t rows, uint32_t cols, uint8_t *dst) {
    if (!w_f32 || !dst || rows == 0u || cols == 0u || (cols & 31u) != 0u) {
        return Q4_RF_ERR_ARG;
    }
    const uint32_t ng = cols / 32u;
    uint8_t *out = dst;
    for (uint32_t r = 0u; r < rows; r++) {
        const float *row = w_f32 + (size_t)r * cols;
        for (uint32_t g = 0u; g < ng; g++) {
            const float *src = row + (size_t)g * 32u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            const uint16_t d16 = q4_rf_f32_to_fp16(amax / 7.0f);
            const float    df  = q4_rf_fp16_to_f32(d16);
            const float    inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            out[0] = (uint8_t)(d16 & 0xFFu);
            out[1] = (uint8_t)(d16 >> 8u);
            uint8_t *qs = out + 2u;
            for (uint32_t i = 0u; i < 16u; i++) {
                int32_t q0 = (int32_t)lrintf(src[i]       * inv) + 8;
                int32_t q1 = (int32_t)lrintf(src[i + 16u] * inv) + 8;
                qs[i] = (uint8_t)(rf_clamp_u4(q0) | (uint8_t)(rf_clamp_u4(q1) << 4u));
            }
            out += Q4_RF_Q4_0_BLK_BYTES;
        }
    }
    return Q4_RF_OK;
}

int q4_rf_dequantize_row(uint32_t qtype, const uint8_t *w_data, uint32_t row,
                         uint32_t rows, uint32_t cols, float *out_f32) {
    if (!w_data || !out_f32 || row >= rows || cols == 0u) return Q4_RF_ERR_ARG;
    switch (qtype) {
        case Q4_RF_QT_F32: {
            const float *src = (const float *)w_data + (size_t)row * cols;
            memcpy(out_f32, src, (size_t)cols * sizeof(float));
            return Q4_RF_OK;
        }
        case Q4_RF_QT_F16: {
            const uint16_t *src = (const uint16_t *)w_data + (size_t)row * cols;
            for (uint32_t c = 0u; c < cols; c++) out_f32[c] = q4_rf_fp16_to_f32(src[c]);
            return Q4_RF_OK;
        }
        case Q4_RF_QT_Q8_ROW: {
            const int8_t  *q  = (const int8_t *)w_data + (size_t)row * cols;
            const uint8_t *sb = w_data + (size_t)rows * (size_t)cols;
            const float    s  = rf_load_f32_unaligned(sb + (size_t)row * sizeof(float));
            for (uint32_t c = 0u; c < cols; c++) out_f32[c] = (float)q[c] * s;
            return Q4_RF_OK;
        }
        case Q4_RF_QT_W4_G64: {
            if ((cols & 63u) != 0u) return Q4_RF_ERR_FORMAT;
            const uint32_t ng = cols / 64u;
            const uint8_t *p = w_data + (size_t)row * (size_t)ng * Q4_RF_W4_G64_BLK_BYTES;
            for (uint32_t g = 0u; g < ng; g++) {
                const uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
                const float d = q4_rf_fp16_to_f32(d16);
                const uint8_t *qs = p + 2u;
                float *dst = out_f32 + (size_t)g * 64u;
                for (uint32_t i = 0u; i < 32u; i++) {
                    dst[i]       = (float)((int)(qs[i] & 0x0Fu) - 8) * d;
                    dst[i + 32u] = (float)((int)(qs[i] >> 4u)   - 8) * d;
                }
                p += Q4_RF_W4_G64_BLK_BYTES;
            }
            return Q4_RF_OK;
        }
        case Q4_RF_QT_Q4_0: {
            if ((cols & 31u) != 0u) return Q4_RF_ERR_FORMAT;
            const uint32_t ng = cols / 32u;
            const uint8_t *p = w_data + (size_t)row * (size_t)ng * Q4_RF_Q4_0_BLK_BYTES;
            for (uint32_t g = 0u; g < ng; g++) {
                const uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
                const float d = q4_rf_fp16_to_f32(d16);
                const uint8_t *qs = p + 2u;
                float *dst = out_f32 + (size_t)g * 32u;
                for (uint32_t i = 0u; i < 16u; i++) {
                    dst[i]       = (float)((int)(qs[i] & 0x0Fu) - 8) * d;
                    dst[i + 16u] = (float)((int)(qs[i] >> 4u)   - 8) * d;
                }
                p += Q4_RF_Q4_0_BLK_BYTES;
            }
            return Q4_RF_OK;
        }
        default:
            return Q4_RF_ERR_UNSUP;
    }
}

int q4_rf_gemm_scratch_init(q4_rf_gemm_scratch_t *sc,
                            uint32_t max_threads,
                            uint32_t max_M,
                            uint32_t max_K) {
    if (!sc || max_M == 0u || max_K == 0u) return Q4_RF_ERR_ARG;
    memset(sc, 0, sizeof(*sc));
    if (max_threads == 0u) max_threads = 1u;
    if (max_threads > Q4_RF_MAX_THREADS) max_threads = Q4_RF_MAX_THREADS;

    const size_t k_pad   = ((size_t)max_K + 63u) & ~(size_t)63u;
    const size_t a_bytes = (size_t)max_M * k_pad;
    /* Worst-case scales: group-32 across all M rows */
    const size_t s_cnt   = (size_t)max_M * (k_pad / 32u + 1u);
    /* Per-thread scratch for 8x8 tile packing:
     * a_pack (8 * k_pad) + b_pack (8 * k_pad) + c_tile (64 floats = 256B) */
    const size_t t_stride = ((16u * k_pad + 512u) + 63u) & ~(size_t)63u;

    void *p_a = NULL, *p_s = NULL, *p_t = NULL;
    if (posix_memalign(&p_a, 64u, a_bytes) != 0 ||
        posix_memalign(&p_s, 64u, s_cnt * sizeof(float)) != 0 ||
        posix_memalign(&p_t, 64u, (size_t)max_threads * t_stride) != 0) {
        free(p_a); free(p_s); free(p_t);
        return Q4_RF_ERR_OOM;
    }
    sc->a_q8         = (int8_t *)p_a;
    sc->a_scales     = (float *)p_s;
    sc->a_q8_cap     = a_bytes;
    sc->a_scales_cap = s_cnt;
    sc->tile_bufs    = (int8_t *)p_t;
    sc->tile_stride  = t_stride;
    sc->max_threads  = max_threads;
    return Q4_RF_OK;
}

void q4_rf_gemm_scratch_free(q4_rf_gemm_scratch_t *sc) {
    if (!sc) return;
    free(sc->a_q8);
    free(sc->a_scales);
    free(sc->tile_bufs);
    memset(sc, 0, sizeof(*sc));
}

/* =========================================================================
 * 6. Zero-Malloc Quantized Linear Dispatcher (W4_G64 / Q4_0 / Q8_ROW / F16 / F32)
 * ========================================================================= */

static void quantize_act_rows_q8(const float *X, uint32_t M, uint32_t K, uint32_t K_pad,
                                 int8_t *out_q, float *out_sc) {
    for (uint32_t m = 0u; m < M; m++) {
        const float *src = X + (size_t)m * K;
        int8_t      *dst = out_q + (size_t)m * K_pad;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float a = fabsf(src[k]);
            if (a > amax) amax = a;
        }
        const float sc  = amax / 127.0f;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        out_sc[m] = sc;
        for (uint32_t k = 0u; k < K; k++) {
            dst[k] = rf_clamp_i8((int32_t)lrintf(src[k] * inv));
        }
        for (uint32_t k = K; k < K_pad; k++) dst[k] = 0;
    }
}

static void quantize_act_groups_q8(const float *X, uint32_t M, uint32_t K, uint32_t grp,
                                   int8_t *out_q, float *out_sc) {
    const uint32_t ng = K / grp;
    for (uint32_t m = 0u; m < M; m++) {
        const float *row = X + (size_t)m * K;
        int8_t      *qr  = out_q + (size_t)m * K;
        float       *sr  = out_sc + (size_t)m * ng;
        for (uint32_t g = 0u; g < ng; g++) {
            const float *src = row + (size_t)g * grp;
            int8_t      *dst = qr  + (size_t)g * grp;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < grp; i++) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            const float sc  = amax / 127.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sr[g] = sc;
            for (uint32_t i = 0u; i < grp; i++) {
                dst[i] = rf_clamp_i8((int32_t)lrintf(src[i] * inv));
            }
        }
    }
}

#if defined(__aarch64__)
/* Pack 8 rows x K_pad into SMMLA 2x8 layout: [K_pad/8][4][16B] */
static void rf_pack_tile_smmla(const int8_t *src, size_t row_stride, uint32_t n_valid,
                               uint32_t K_valid, uint32_t K_pad, int8_t *dst) {
    const uint32_t kb = K_pad / 8u;
    for (uint32_t b = 0u; b < kb; b++) {
        const uint32_t k0 = b * 8u;
        for (uint32_t p = 0u; p < 4u; p++) {
            int8_t *o = dst + ((size_t)b * 4u + p) * 16u;
            for (uint32_t r = 0u; r < 2u; r++) {
                const uint32_t row = p * 2u + r;
                if (row < n_valid) {
                    const int8_t *sr = src + (size_t)row * row_stride + k0;
                    for (uint32_t j = 0u; j < 8u; j++) {
                        o[r * 8u + j] = (k0 + j < K_valid) ? sr[j] : 0;
                    }
                } else {
                    memset(o + r * 8u, 0, 8u);
                }
            }
        }
    }
}

/* Pack 8 rows x K_pad into SDOT 4x4 layout: [K_pad/4][2][16B] */
static void rf_pack_tile_sdot(const int8_t *src, size_t row_stride, uint32_t n_valid,
                              uint32_t K_valid, uint32_t K_pad, int8_t *dst) {
    const uint32_t kb = K_pad / 4u;
    for (uint32_t b = 0u; b < kb; b++) {
        const uint32_t k0 = b * 4u;
        for (uint32_t p = 0u; p < 2u; p++) {
            int8_t *o = dst + ((size_t)b * 2u + p) * 16u;
            for (uint32_t r = 0u; r < 4u; r++) {
                const uint32_t row = p * 4u + r;
                if (row < n_valid) {
                    const int8_t *sr = src + (size_t)row * row_stride + k0;
                    for (uint32_t j = 0u; j < 4u; j++) {
                        o[r * 4u + j] = (k0 + j < K_valid) ? sr[j] : 0;
                    }
                } else {
                    memset(o + r * 4u, 0, 4u);
                }
            }
        }
    }
}

/* Unpack 8 rows of a single W4_G64 (grp=64) or Q4_0 (grp=32) group directly into int8[8, grp] */
static void rf_unpack_w4_group8(const uint8_t *w_base, size_t row_stride,
                                uint32_t n_valid, uint32_t grp, uint32_t g_idx,
                                int8_t *dst_8xgrp, float dst_sc8[8]) {
    const uint32_t half = grp / 2u;
    const size_t blk_sz = 2u + (size_t)half;
    for (uint32_t r = 0u; r < 8u; r++) {
        int8_t *dr = dst_8xgrp + (size_t)r * grp;
        if (r < n_valid) {
            const uint8_t *p = w_base + (size_t)r * row_stride + (size_t)g_idx * blk_sz;
            const uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
            dst_sc8[r] = q4_rf_fp16_to_f32(d16);
            const uint8_t *qs = p + 2u;
            for (uint32_t i = 0u; i < half; i++) {
                dr[i]        = (int8_t)((int)(qs[i] & 0x0Fu) - 8);
                dr[i + half] = (int8_t)((int)(qs[i] >> 4u)   - 8);
            }
        } else {
            dst_sc8[r] = 0.0f;
            memset(dr, 0, grp);
        }
    }
}

/* Baseline ARMv8.0-A NEON (vmull_s8 + vpadalq_s16) int8 dot product: 0 SDOT/I8MM/FP16 ops */
static inline int32_t rf_dot_i8_neon_v80(const int8_t *a, const int8_t *b, uint32_t K) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    uint32_t k = 0u;
    for (; k + 16u <= K; k += 16u) {
        const int8x16_t va = vld1q_s8(a + k);
        const int8x16_t vb = vld1q_s8(b + k);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(va),  vget_low_s8(vb)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(va), vget_high_s8(vb)));
    }
    int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; k < K; k++) {
        sum += (int32_t)a[k] * (int32_t)b[k];
    }
    return sum;
}

/* Baseline ARMv8.0-A NEON (vmull_s8 + vpadalq_s16) W4 nibble-group dot product
 * for half = 16 (Q4_0) or half = 32 (W4_G64) packed bytes. */
static inline int32_t rf_dot_w4_group_neon_v80(const uint8_t *qs,
                                               const int8_t *ag,
                                               uint32_t half) {
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int8x16_t  off8    = vdupq_n_s8(8);
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (uint32_t i = 0u; i < half; i += 16u) {
        const uint8x16_t packed = vld1q_u8(qs + i);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), off8);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off8);
        const int8x16_t a_lo = vld1q_s8(ag + i);
        const int8x16_t a_hi = vld1q_s8(ag + i + half);
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w_lo),  vget_low_s8(a_lo)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(w_lo), vget_high_s8(a_lo)));
        acc0 = vpadalq_s16(acc0, vmull_s8(vget_low_s8(w_hi),  vget_low_s8(a_hi)));
        acc1 = vpadalq_s16(acc1, vmull_s8(vget_high_s8(w_hi), vget_high_s8(a_hi)));
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}
#endif

typedef struct rf_lin_job {
    q4_reflex_backend_t   backend;
    q4_rf_gemm_scratch_t *scratch;
    const float          *X;
    uint32_t              qtype;
    const uint8_t        *W;
    float                *Y;
    uint32_t              M;
    uint32_t              N;
    uint32_t              K;
    uint32_t              K_pad;
    bool                  accum;
} rf_lin_job_t;

static void rf_linear_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const rf_lin_job_t *j = (const rf_lin_job_t *)arg;
    const uint32_t M = j->M, N = j->N, K = j->K;
    /* Clamp requested backend against runtime hardware capabilities to prevent SIGILL */
    const q4_reflex_backend_t eff_be = rf_clamp_backend(j->backend);
    (void)eff_be;

    /* Partition output rows [n0 .. n1) in multiples of 8 (or 4 for M=1) */
    const uint32_t gran = (M == 1u) ? 4u : 8u;
    const uint32_t n_blocks = (N + gran - 1u) / gran;
    const uint32_t b0 = (n_blocks * tid) / n_threads;
    const uint32_t b1 = (n_blocks * (tid + 1u)) / n_threads;
    const uint32_t n0 = b0 * gran;
    uint32_t       n1 = b1 * gran;
    if (n1 > N) n1 = N;
    if (n0 >= n1) return;

    if (j->qtype == Q4_RF_QT_F32) {
        const float *Wf = (const float *)j->W;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xr = j->X + (size_t)m * K;
            float       *yr = j->Y + (size_t)m * N;
            for (uint32_t n = n0; n < n1; n++) {
                const float *wr = Wf + (size_t)n * K;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < K; k++) acc += xr[k] * wr[k];
                yr[n] = j->accum ? (yr[n] + acc) : acc;
            }
        }
        return;
    }

    if (j->qtype == Q4_RF_QT_F16) {
        const uint16_t *Wh = (const uint16_t *)j->W;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xr = j->X + (size_t)m * K;
            float       *yr = j->Y + (size_t)m * N;
            for (uint32_t n = n0; n < n1; n++) {
                const uint16_t *wr = Wh + (size_t)n * K;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < K; k++) acc += xr[k] * q4_rf_fp16_to_f32(wr[k]);
                yr[n] = j->accum ? (yr[n] + acc) : acc;
            }
        }
        return;
    }

    if (j->qtype == Q4_RF_QT_Q8_ROW) {
        const int8_t  *Wq  = (const int8_t *)j->W;
        const uint8_t *Wsb = j->W + (size_t)N * (size_t)K;
        const int8_t  *Aq  = j->scratch->a_q8;
        const float   *As  = j->scratch->a_scales;

        if (M == 1u) {
            uint32_t n = n0;
#if defined(__aarch64__)
            if (eff_be >= Q4_RF_BACKEND_ARM64_SDOT && (K & 15u) == 0u) {
                const uint32_t kb16 = K / 16u;
                for (; n + 4u <= n1; n += 4u) {
                    float ws4[4];
                    memcpy(ws4, Wsb + (size_t)n * sizeof(float), sizeof(ws4));
                    q4rf_gemv_q8_sdot_aarch64(Wq + (size_t)n * K, (size_t)K,
                                              Aq, kb16, As[0], ws4,
                                              j->Y + n, j->accum ? 1u : 0u);
                }
            }
#endif
            for (; n < n1; n++) {
                const int8_t *wr = Wq + (size_t)n * K;
#if defined(__aarch64__)
                int32_t acc = rf_dot_i8_neon_v80(Aq, wr, K);
#else
                int32_t acc = 0;
                for (uint32_t k = 0u; k < K; k++) acc += (int32_t)Aq[k] * (int32_t)wr[k];
#endif
                const float ws_n = rf_load_f32_unaligned(Wsb + (size_t)n * sizeof(float));
                float v = (float)acc * (As[0] * ws_n);
                j->Y[n] = j->accum ? (j->Y[n] + v) : v;
            }
            return;
        }

        /* M >= 2: 8x8 tiled SMMLA / SDOT on ARM64, ARMv8.0-A NEON or exact scalar fallback */
#if defined(__aarch64__)
        if (eff_be >= Q4_RF_BACKEND_ARM64_SDOT) {
            const uint32_t kp = (eff_be == Q4_RF_BACKEND_ARM64_I8MM)
                              ? ((K + 7u) & ~7u) : ((K + 3u) & ~3u);
            const size_t tb_off = (size_t)(tid % j->scratch->max_threads) * j->scratch->tile_stride;
            int8_t *a_pk = j->scratch->tile_bufs + tb_off;
            int8_t *b_pk = a_pk + 8u * (size_t)kp;
            float   c_tile[64];
            float   a_sc8[8], b_sc8[8];

            for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
                const uint32_t mb = (m0 + 8u <= M) ? 8u : (M - m0);
                for (uint32_t r = 0u; r < 8u; r++) a_sc8[r] = (r < mb) ? As[m0 + r] : 0.0f;
                if (eff_be == Q4_RF_BACKEND_ARM64_I8MM) {
                    rf_pack_tile_smmla(Aq + (size_t)m0 * j->K_pad, j->K_pad, mb, K, kp, a_pk);
                } else {
                    rf_pack_tile_sdot(Aq + (size_t)m0 * j->K_pad, j->K_pad, mb, K, kp, a_pk);
                }
                for (uint32_t nn = n0; nn < n1; nn += 8u) {
                    const uint32_t nb = (nn + 8u <= n1) ? 8u : (n1 - nn);
                    for (uint32_t c = 0u; c < 8u; c++) {
                        b_sc8[c] = (c < nb) ? rf_load_f32_unaligned(Wsb + (size_t)(nn + c) * sizeof(float)) : 0.0f;
                    }
                    if (eff_be == Q4_RF_BACKEND_ARM64_I8MM) {
                        rf_pack_tile_smmla(Wq + (size_t)nn * K, K, nb, K, kp, b_pk);
                        q4rf_gemm_i8_smmla_aarch64(a_pk, b_pk, c_tile, kp / 8u, 8u, a_sc8, b_sc8, 0u);
                    } else {
                        rf_pack_tile_sdot(Wq + (size_t)nn * K, K, nb, K, kp, b_pk);
                        q4rf_gemm_i8_sdot_aarch64(a_pk, b_pk, c_tile, kp / 4u, 8u, a_sc8, b_sc8, 0u);
                    }
                    for (uint32_t r = 0u; r < mb; r++) {
                        float *dst = j->Y + (size_t)(m0 + r) * N + nn;
                        const float *src = c_tile + (size_t)r * 8u;
                        if (j->accum) {
                            for (uint32_t c = 0u; c < nb; c++) dst[c] += src[c];
                        } else {
                            memcpy(dst, src, (size_t)nb * sizeof(float));
                        }
                    }
                }
            }
            return;
        }
#endif
        for (uint32_t m = 0u; m < M; m++) {
            const int8_t *ar = Aq + (size_t)m * j->K_pad;
            const float   as = As[m];
            float        *yr = j->Y + (size_t)m * N;
            for (uint32_t n = n0; n < n1; n++) {
                const int8_t *wr = Wq + (size_t)n * K;
#if defined(__aarch64__)
                int32_t acc = rf_dot_i8_neon_v80(ar, wr, K);
#else
                int32_t acc = 0;
                for (uint32_t k = 0u; k < K; k++) acc += (int32_t)ar[k] * (int32_t)wr[k];
#endif
                const float ws_n = rf_load_f32_unaligned(Wsb + (size_t)n * sizeof(float));
                float v = (float)acc * (as * ws_n);
                yr[n] = j->accum ? (yr[n] + v) : v;
            }
        }
        return;
    }

    /* W4_G64 (grp=64, 34B/blk) and Q4_0 (grp=32, 18B/blk) */
    const bool     is_g64 = (j->qtype == Q4_RF_QT_W4_G64);
    const uint32_t grp    = is_g64 ? Q4_RF_W4_G64_GROUP     : Q4_RF_Q4_0_GROUP;
    const size_t   blk_sz = is_g64 ? Q4_RF_W4_G64_BLK_BYTES : Q4_RF_Q4_0_BLK_BYTES;
    const uint32_t half   = grp / 2u;
    const uint32_t ng     = K / grp;
    const size_t   rstr   = (size_t)ng * blk_sz;
    const int8_t  *Aq     = j->scratch->a_q8;
    const float   *As     = j->scratch->a_scales;

    if (M == 1u) {
        uint32_t n = n0;
#if defined(__aarch64__)
        if (eff_be >= Q4_RF_BACKEND_ARM64_SDOT) {
            if (is_g64) {
                for (; n + 4u <= n1; n += 4u) {
                    q4rf_gemv_w4g64_sdot_aarch64(j->W + (size_t)n * rstr, rstr,
                                                 Aq, As, ng, j->Y + n, j->accum ? 1u : 0u);
                }
            } else {
                for (; n + 4u <= n1; n += 4u) {
                    q4rf_gemv_q4_0_sdot_aarch64(j->W + (size_t)n * rstr, rstr,
                                                Aq, As, ng, j->Y + n, j->accum ? 1u : 0u);
                }
            }
        }
#endif
        for (; n < n1; n++) {
            const uint8_t *p = j->W + (size_t)n * rstr;
            float acc = 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                const uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
                const float    dw  = q4_rf_fp16_to_f32(d16);
                const uint8_t *qs  = p + 2u;
                const int8_t  *ag  = Aq + (size_t)g * grp;
#if defined(__aarch64__)
                int32_t isum = rf_dot_w4_group_neon_v80(qs, ag, half);
#else
                int32_t isum = 0;
                for (uint32_t i = 0u; i < half; i++) {
                    const int32_t w0 = (int32_t)(qs[i] & 0x0Fu) - 8;
                    const int32_t w1 = (int32_t)(qs[i] >> 4u)   - 8;
                    isum += w0 * (int32_t)ag[i] + w1 * (int32_t)ag[i + half];
                }
#endif
                acc += (float)isum * (dw * As[g]);
                p += blk_sz;
            }
            j->Y[n] = j->accum ? (j->Y[n] + acc) : acc;
        }
        return;
    }

    /* M >= 2: group-wise L1D-resident 8x8 SMMLA / SDOT on ARM64, ARMv8.0-A NEON or exact scalar fallback */
#if defined(__aarch64__)
    if (eff_be >= Q4_RF_BACKEND_ARM64_SDOT) {
        int8_t a_raw[8u * 64u];
        int8_t b_raw[8u * 64u];
        int8_t a_pk[8u * 64u];
        int8_t b_pk[8u * 64u];
        float  c_tile[64];
        float  a_sc8[8], b_sc8[8];

        for (uint32_t m0 = 0u; m0 < M; m0 += 8u) {
            const uint32_t mb = (m0 + 8u <= M) ? 8u : (M - m0);
            for (uint32_t nn = n0; nn < n1; nn += 8u) {
                const uint32_t nb = (nn + 8u <= n1) ? 8u : (n1 - nn);
                for (uint32_t g = 0u; g < ng; g++) {
                    for (uint32_t r = 0u; r < 8u; r++) {
                        if (r < mb) {
                            a_sc8[r] = As[(size_t)(m0 + r) * ng + g];
                            memcpy(a_raw + (size_t)r * grp,
                                   Aq + (size_t)(m0 + r) * K + (size_t)g * grp, grp);
                        } else {
                            a_sc8[r] = 0.0f;
                            memset(a_raw + (size_t)r * grp, 0, grp);
                        }
                    }
                    rf_unpack_w4_group8(j->W + (size_t)nn * rstr, rstr, nb, grp, g, b_raw, b_sc8);
                    const uint32_t do_acc = (g > 0u) ? 1u : 0u;
                    if (eff_be == Q4_RF_BACKEND_ARM64_I8MM) {
                        rf_pack_tile_smmla(a_raw, grp, 8u, grp, grp, a_pk);
                        rf_pack_tile_smmla(b_raw, grp, 8u, grp, grp, b_pk);
                        q4rf_gemm_i8_smmla_aarch64(a_pk, b_pk, c_tile, grp / 8u, 8u, a_sc8, b_sc8, do_acc);
                    } else {
                        rf_pack_tile_sdot(a_raw, grp, 8u, grp, grp, a_pk);
                        rf_pack_tile_sdot(b_raw, grp, 8u, grp, grp, b_pk);
                        q4rf_gemm_i8_sdot_aarch64(a_pk, b_pk, c_tile, grp / 4u, 8u, a_sc8, b_sc8, do_acc);
                    }
                }
                for (uint32_t r = 0u; r < mb; r++) {
                    float *dst = j->Y + (size_t)(m0 + r) * N + nn;
                    const float *src = c_tile + (size_t)r * 8u;
                    if (j->accum) {
                        for (uint32_t c = 0u; c < nb; c++) dst[c] += src[c];
                    } else {
                        memcpy(dst, src, (size_t)nb * sizeof(float));
                    }
                }
            }
        }
        return;
    }
#endif
    for (uint32_t m = 0u; m < M; m++) {
        const int8_t *ar = Aq + (size_t)m * K;
        const float  *sr = As + (size_t)m * ng;
        float        *yr = j->Y + (size_t)m * N;
        for (uint32_t n = n0; n < n1; n++) {
            const uint8_t *p = j->W + (size_t)n * rstr;
            float acc = 0.0f;
            for (uint32_t g = 0u; g < ng; g++) {
                const uint16_t d16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8u);
                const float    dw  = q4_rf_fp16_to_f32(d16);
                const uint8_t *qs  = p + 2u;
                const int8_t  *ag  = ar + (size_t)g * grp;
#if defined(__aarch64__)
                int32_t isum = rf_dot_w4_group_neon_v80(qs, ag, half);
#else
                int32_t isum = 0;
                for (uint32_t i = 0u; i < half; i++) {
                    const int32_t w0 = (int32_t)(qs[i] & 0x0Fu) - 8;
                    const int32_t w1 = (int32_t)(qs[i] >> 4u)   - 8;
                    isum += w0 * (int32_t)ag[i] + w1 * (int32_t)ag[i + half];
                }
#endif
                acc += (float)isum * (dw * sr[g]);
                p += blk_sz;
            }
            yr[n] = j->accum ? (yr[n] + acc) : acc;
        }
    }
}

int q4_rf_linear(q4_rf_tpool_t *pool,
                 q4_reflex_backend_t backend,
                 q4_rf_gemm_scratch_t *scratch,
                 const float *X,
                 uint32_t qtype,
                 const uint8_t *W,
                 float *Y,
                 uint32_t M,
                 uint32_t N,
                 uint32_t K,
                 bool accum) {
    if (!X || !W || !Y || M == 0u || N == 0u || K == 0u) return Q4_RF_ERR_ARG;

    q4_rf_gemm_scratch_t local_sc;
    bool own_sc = false;
    uint32_t k_pad = K;

    if (qtype == Q4_RF_QT_Q8_ROW || qtype == Q4_RF_QT_W4_G64 || qtype == Q4_RF_QT_Q4_0) {
        if (qtype == Q4_RF_QT_W4_G64 && (K & 63u) != 0u) return Q4_RF_ERR_FORMAT;
        if (qtype == Q4_RF_QT_Q4_0   && (K & 31u) != 0u) return Q4_RF_ERR_FORMAT;
        k_pad = (qtype == Q4_RF_QT_Q8_ROW) ? ((K + 15u) & ~15u) : K;
        const size_t need_a  = (size_t)M * (size_t)k_pad;
        const size_t need_sc = (qtype == Q4_RF_QT_Q8_ROW) ? (size_t)M
                             : (size_t)M * (size_t)(K / ((qtype == Q4_RF_QT_W4_G64) ? 64u : 32u));
        const size_t need_tb = (size_t)(16u * ((k_pad + 63u) & ~63u) + 512u);
        if (!scratch || scratch->a_q8_cap < need_a || scratch->a_scales_cap < need_sc ||
            scratch->tile_stride < need_tb) {
            int src = q4_rf_gemm_scratch_init(&local_sc, q4_rf_tpool_size(pool), M, k_pad);
            if (src != Q4_RF_OK) return src;
            scratch = &local_sc;
            own_sc  = true;
        }
        if (qtype == Q4_RF_QT_Q8_ROW) {
            quantize_act_rows_q8(X, M, K, k_pad, scratch->a_q8, scratch->a_scales);
        } else if (qtype == Q4_RF_QT_W4_G64) {
            quantize_act_groups_q8(X, M, K, 64u, scratch->a_q8, scratch->a_scales);
        } else {
            quantize_act_groups_q8(X, M, K, 32u, scratch->a_q8, scratch->a_scales);
        }
    }

    rf_lin_job_t job;
    job.backend = rf_clamp_backend(backend);
    job.scratch = scratch;
    job.X       = X;
    job.qtype   = qtype;
    job.W       = W;
    job.Y       = Y;
    job.M       = M;
    job.N       = N;
    job.K       = K;
    job.K_pad   = k_pad;
    job.accum   = accum;

    const uint32_t gran = (M == 1u) ? 4u : 8u;
    const uint32_t n_blocks = (N + gran - 1u) / gran;
    /* Avoid waking workers for tiny projections (e.g. hv=16 alpha/beta) */
    if (pool && n_blocks >= 4u && (uint64_t)M * (uint64_t)N * (uint64_t)K >= 65536ULL) {
        q4_rf_tpool_run(pool, n_blocks, rf_linear_worker, &job);
    } else {
        rf_linear_worker(&job, 0u, 1u);
    }

    if (own_sc) q4_rf_gemm_scratch_free(&local_sc);
    return Q4_RF_OK;
}

/* =========================================================================
 * 7. Neural Primitives & Exact FP32 Gated DeltaNet Step
 * ========================================================================= */

float q4_rf_sigmoid_scalar(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

float q4_rf_silu_scalar(float x) {
    return x * q4_rf_sigmoid_scalar(x);
}

float q4_rf_softplus_scalar(float x) {
    if (x > 20.0f)  return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

void q4_rf_rmsnorm(const float *x, const float *gamma, float *y,
                   uint32_t dim, float eps, bool plus_one) {
    if (!x || !y || dim == 0u) return;
    double ssq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double v = (double)x[i];
        ssq += v * v;
    }
    const float inv = (float)(1.0 / sqrt(ssq / (double)dim + (double)eps));
    if (gamma) {
        if (plus_one) {
            for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv * (1.0f + gamma[i]);
        } else {
            for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv * gamma[i];
        }
    } else {
        for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv;
    }
}

void q4_rf_l2norm(const float *x, float *y, uint32_t dim, float eps) {
    if (!x || !y || dim == 0u) return;
    double ssq = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        double v = (double)x[i];
        ssq += v * v;
    }
    const float inv = (float)(1.0 / sqrt(ssq + (double)eps));
    for (uint32_t i = 0u; i < dim; i++) y[i] = x[i] * inv;
}

void q4_rf_silu_mul(const float *gate, const float *up, float *out, uint32_t n) {
    if (!gate || !up || !out) return;
    for (uint32_t i = 0u; i < n; i++) {
        out[i] = q4_rf_silu_scalar(gate[i]) * up[i];
    }
}

void q4_rf_rope_neox_partial(float *x, uint32_t n_heads, uint32_t head_dim,
                             uint32_t rot_dim, uint32_t pos, float rope_theta) {
    if (!x || n_heads == 0u || head_dim == 0u || rot_dim < 2u) return;
    if (rot_dim > head_dim) rot_dim = head_dim;
    const uint32_t half = rot_dim / 2u;
    const double theta = (rope_theta > 1.0f) ? (double)rope_theta : 10000000.0;
    const double d_rot = (double)rot_dim;
    const double d_pos = (double)pos;

    for (uint32_t p = 0u; p < half; p++) {
        const double inv_f = pow(theta, -2.0 * (double)p / d_rot);
        const double ang   = d_pos * inv_f;
        const float  c     = (float)cos(ang);
        const float  s     = (float)sin(ang);
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *xh = x + (size_t)h * head_dim;
            const float a = xh[p];
            const float b = xh[p + half];
            xh[p]        = a * c - b * s;
            xh[p + half] = a * s + b * c;
        }
    }
}

/* =========================================================================
 * 7b. EG-A6 L1D-Cache-Blocked Tiled FP32 Gated DeltaNet Recurrence
 *     - Strictly FP32 S[hv, dk, dv] (NEVER FP16/BF16!)
 *     - DV_TILE = 16 floats (64 B = 1 cache line = 4 NEON float32x4_t regs)
 *     - DK_TILE = 32 rows   (2 KiB sub-blocks for cache blocking + prefetch)
 *     - T >= 2 & dk <= 256: packs each [dk, 16] strip (8 KiB @ dk=128) ONCE
 *       into contiguous 64B-aligned stack L1D tile, sweeps up to 64 tokens
 *       with zero set-associativity conflicts, then writes back ONCE!
 *     - Zero per-step heap allocations; parallel across hv heads via pool.
 * ========================================================================= */

#define Q4_RF_GDN_TILE_DV      16u
#define Q4_RF_GDN_TILE_DK      32u
#define Q4_RF_GDN_PACK_MAX_DK 256u
#define Q4_RF_GDN_T_BLK        64u

/* Full 16-column L1D-tiled GDN recurrence update (register-blocked NEON / C11) */
static inline void gdn_tile16_step_f32(float * restrict st,
                                       size_t stride,
                                       uint32_t dk,
                                       const float * restrict qh,
                                       const float * restrict kh,
                                       const float * restrict vh,
                                       float g_val,
                                       float beta,
                                       float * restrict oh) {
#if defined(__aarch64__)
    /* Pass 1: kv[0..15] = S[:, 0..15]^T @ k using 8 independent NEON FMA accumulators */
    float32x4_t kv0 = vdupq_n_f32(0.0f), kv1 = vdupq_n_f32(0.0f);
    float32x4_t kv2 = vdupq_n_f32(0.0f), kv3 = vdupq_n_f32(0.0f);
    float32x4_t kv4 = vdupq_n_f32(0.0f), kv5 = vdupq_n_f32(0.0f);
    float32x4_t kv6 = vdupq_n_f32(0.0f), kv7 = vdupq_n_f32(0.0f);

    uint32_t r = 0u;
    for (; r + 2u <= dk; r += 2u) {
        const float *s0 = st + (size_t)r * stride;
        const float *s1 = s0 + stride;
        if (stride > Q4_RF_GDN_TILE_DV && r + 4u < dk) {
            __builtin_prefetch(s0 + 4u * stride, 0, 1);
        }
        const float32x4_t vk0 = vdupq_n_f32(kh[r]);
        const float32x4_t vk1 = vdupq_n_f32(kh[r + 1u]);
        kv0 = vfmaq_f32(kv0, vld1q_f32(s0 +  0u), vk0);
        kv1 = vfmaq_f32(kv1, vld1q_f32(s0 +  4u), vk0);
        kv2 = vfmaq_f32(kv2, vld1q_f32(s0 +  8u), vk0);
        kv3 = vfmaq_f32(kv3, vld1q_f32(s0 + 12u), vk0);
        kv4 = vfmaq_f32(kv4, vld1q_f32(s1 +  0u), vk1);
        kv5 = vfmaq_f32(kv5, vld1q_f32(s1 +  4u), vk1);
        kv6 = vfmaq_f32(kv6, vld1q_f32(s1 +  8u), vk1);
        kv7 = vfmaq_f32(kv7, vld1q_f32(s1 + 12u), vk1);
    }
    if (r < dk) {
        const float *s0 = st + (size_t)r * stride;
        const float32x4_t vk0 = vdupq_n_f32(kh[r]);
        kv0 = vfmaq_f32(kv0, vld1q_f32(s0 +  0u), vk0);
        kv1 = vfmaq_f32(kv1, vld1q_f32(s0 +  4u), vk0);
        kv2 = vfmaq_f32(kv2, vld1q_f32(s0 +  8u), vk0);
        kv3 = vfmaq_f32(kv3, vld1q_f32(s0 + 12u), vk0);
    }
    kv0 = vaddq_f32(kv0, kv4);
    kv1 = vaddq_f32(kv1, kv5);
    kv2 = vaddq_f32(kv2, kv6);
    kv3 = vaddq_f32(kv3, kv7);

    /* Delta entirely in NEON registers: d = (v - g * kv) * beta */
    const float32x4_t vg = vdupq_n_f32(g_val);
    const float32x4_t vb = vdupq_n_f32(beta);
    const float32x4_t d0 = vmulq_f32(vfmsq_f32(vld1q_f32(vh +  0u), vg, kv0), vb);
    const float32x4_t d1 = vmulq_f32(vfmsq_f32(vld1q_f32(vh +  4u), vg, kv1), vb);
    const float32x4_t d2 = vmulq_f32(vfmsq_f32(vld1q_f32(vh +  8u), vg, kv2), vb);
    const float32x4_t d3 = vmulq_f32(vfmsq_f32(vld1q_f32(vh + 12u), vg, kv3), vb);

    /* Pass 2: Fused S = g * S + k * delta^T AND o = S^T @ q (entirely in L1D + regs!) */
    float32x4_t o0 = vdupq_n_f32(0.0f), o1 = vdupq_n_f32(0.0f);
    float32x4_t o2 = vdupq_n_f32(0.0f), o3 = vdupq_n_f32(0.0f);

    for (r = 0u; r < dk; r++) {
        float *sr = st + (size_t)r * stride;
        const float32x4_t vk = vdupq_n_f32(kh[r]);
        const float32x4_t vq = vdupq_n_f32(qh[r]);

        float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  0u), vg), vk, d0);
        float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  4u), vg), vk, d1);
        float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(sr +  8u), vg), vk, d2);
        float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(sr + 12u), vg), vk, d3);

        vst1q_f32(sr +  0u, s0);
        vst1q_f32(sr +  4u, s1);
        vst1q_f32(sr +  8u, s2);
        vst1q_f32(sr + 12u, s3);

        o0 = vfmaq_f32(o0, s0, vq);
        o1 = vfmaq_f32(o1, s1, vq);
        o2 = vfmaq_f32(o2, s2, vq);
        o3 = vfmaq_f32(o3, s3, vq);
    }

    vst1q_f32(oh +  0u, o0);
    vst1q_f32(oh +  4u, o1);
    vst1q_f32(oh +  8u, o2);
    vst1q_f32(oh + 12u, o3);
#elif defined(__GNUC__) || defined(__clang__)
    typedef float rf_v4f_t __attribute__((vector_size(16)));
    rf_v4f_t kv0 = { 0.0f, 0.0f, 0.0f, 0.0f }, kv1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    rf_v4f_t kv2 = { 0.0f, 0.0f, 0.0f, 0.0f }, kv3 = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* Pass 1: kv[0..15] = S[:, 0..15]^T @ k pinned in 4 SIMD registers (0 inner loop!) */
    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r];
        const rf_v4f_t vk = { kr, kr, kr, kr };
        const float * restrict sr = st + (size_t)r * stride;
        rf_v4f_t a0, a1, a2, a3;
        memcpy(&a0, sr +  0u, 16u);
        memcpy(&a1, sr +  4u, 16u);
        memcpy(&a2, sr +  8u, 16u);
        memcpy(&a3, sr + 12u, 16u);
        kv0 += a0 * vk;
        kv1 += a1 * vk;
        kv2 += a2 * vk;
        kv3 += a3 * vk;
    }

    const rf_v4f_t vg = { g_val, g_val, g_val, g_val };
    const rf_v4f_t vb = { beta, beta, beta, beta };
    rf_v4f_t v0, v1, v2, v3;
    memcpy(&v0, vh +  0u, 16u);
    memcpy(&v1, vh +  4u, 16u);
    memcpy(&v2, vh +  8u, 16u);
    memcpy(&v3, vh + 12u, 16u);
    const rf_v4f_t d0 = (v0 - vg * kv0) * vb;
    const rf_v4f_t d1 = (v1 - vg * kv1) * vb;
    const rf_v4f_t d2 = (v2 - vg * kv2) * vb;
    const rf_v4f_t d3 = (v3 - vg * kv3) * vb;

    rf_v4f_t o0 = { 0.0f, 0.0f, 0.0f, 0.0f }, o1 = { 0.0f, 0.0f, 0.0f, 0.0f };
    rf_v4f_t o2 = { 0.0f, 0.0f, 0.0f, 0.0f }, o3 = { 0.0f, 0.0f, 0.0f, 0.0f };

    /* Pass 2: Fused S = g * S + k * delta^T AND o = S^T @ q pinned in SIMD registers */
    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r], qr = qh[r];
        const rf_v4f_t vk = { kr, kr, kr, kr };
        const rf_v4f_t vq = { qr, qr, qr, qr };
        float * restrict sr = st + (size_t)r * stride;
        rf_v4f_t s0, s1, s2, s3;
        memcpy(&s0, sr +  0u, 16u);
        memcpy(&s1, sr +  4u, 16u);
        memcpy(&s2, sr +  8u, 16u);
        memcpy(&s3, sr + 12u, 16u);
        s0 = vg * s0 + vk * d0;
        s1 = vg * s1 + vk * d1;
        s2 = vg * s2 + vk * d2;
        s3 = vg * s3 + vk * d3;
        memcpy(sr +  0u, &s0, 16u);
        memcpy(sr +  4u, &s1, 16u);
        memcpy(sr +  8u, &s2, 16u);
        memcpy(sr + 12u, &s3, 16u);
        o0 += s0 * vq;
        o1 += s1 * vq;
        o2 += s2 * vq;
        o3 += s3 * vq;
    }

    memcpy(oh +  0u, &o0, 16u);
    memcpy(oh +  4u, &o1, 16u);
    memcpy(oh +  8u, &o2, 16u);
    memcpy(oh + 12u, &o3, 16u);
#else
    float kv[Q4_RF_GDN_TILE_DV] __attribute__((aligned(64)));
    float d[Q4_RF_GDN_TILE_DV]  __attribute__((aligned(64)));
    float o[Q4_RF_GDN_TILE_DV]  __attribute__((aligned(64)));
    for (uint32_t c = 0u; c < Q4_RF_GDN_TILE_DV; c++) kv[c] = 0.0f;

    /* Pass 1: kv[0..15] = S[:, 0..15]^T @ k (flat inner loop -> auto-vectorized SSE/AVX!) */
    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r];
        const float * restrict sr = st + (size_t)r * stride;
        for (uint32_t c = 0u; c < Q4_RF_GDN_TILE_DV; c++) {
            kv[c] += sr[c] * kr;
        }
    }

    for (uint32_t c = 0u; c < Q4_RF_GDN_TILE_DV; c++) {
        d[c] = (vh[c] - g_val * kv[c]) * beta;
        o[c] = 0.0f;
    }

    /* Pass 2: Fused S = g * S + k * delta^T and o = S^T @ q */
    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r];
        const float qr = qh[r];
        float * restrict sr = st + (size_t)r * stride;
        for (uint32_t c = 0u; c < Q4_RF_GDN_TILE_DV; c++) {
            const float sn = g_val * sr[c] + kr * d[c];
            sr[c] = sn;
            o[c] += sn * qr;
        }
    }

    for (uint32_t c = 0u; c < Q4_RF_GDN_TILE_DV; c++) oh[c] = o[c];
#endif
}

/* Tail strip kernel for arbitrary dv % 16 != 0 (1 <= tc <= 15) */
static inline void gdn_tile_tail_step_f32(float *st,
                                          size_t stride,
                                          uint32_t dk,
                                          uint32_t tc,
                                          const float *qh,
                                          const float *kh,
                                          const float *vh,
                                          float g_val,
                                          float beta,
                                          float *oh) {
    float kv[Q4_RF_GDN_TILE_DV];
    float d[Q4_RF_GDN_TILE_DV];
    float o[Q4_RF_GDN_TILE_DV];
    for (uint32_t c = 0u; c < tc; c++) kv[c] = 0.0f;

    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r];
        const float *sr = st + (size_t)r * stride;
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
        d[c] = (vh[c] - g_val * kv[c]) * beta;
        o[c] = 0.0f;
    }

    for (uint32_t r = 0u; r < dk; r++) {
        const float kr = kh[r];
        const float qr = qh[r];
        float *sr = st + (size_t)r * stride;
        uint32_t c = 0u;
#if defined(__aarch64__)
        const float32x4_t vg = vdupq_n_f32(g_val);
        const float32x4_t vk = vdupq_n_f32(kr);
        const float32x4_t vq = vdupq_n_f32(qr);
        for (; c + 4u <= tc; c += 4u) {
            float32x4_t vs = vfmaq_f32(vmulq_f32(vld1q_f32(sr + c), vg), vk, vld1q_f32(d + c));
            vst1q_f32(sr + c, vs);
            vst1q_f32(o + c, vfmaq_f32(vld1q_f32(o + c), vs, vq));
        }
#endif
        for (; c < tc; c++) {
            const float sn = g_val * sr[c] + kr * d[c];
            sr[c] = sn;
            o[c] += sn * qr;
        }
    }

    for (uint32_t c = 0u; c < tc; c++) oh[c] = o[c];
}

typedef struct rf_gdn_conv_job {
    float       *conv_hist;
    const float *qkv_in;
    const float *conv_w;
    float       *tmp_h;
    uint32_t     T;
    uint32_t     c_ssm;
    uint32_t     conv_k;
} rf_gdn_conv_job_t;

static void rf_gdn_conv_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const rf_gdn_conv_job_t *j = (const rf_gdn_conv_job_t *)arg;
    const uint32_t c_ssm = j->c_ssm;
    const uint32_t c0 = (uint32_t)(((uint64_t)c_ssm * (uint64_t)tid) / (uint64_t)n_threads);
    const uint32_t c1 = (uint32_t)(((uint64_t)c_ssm * (uint64_t)(tid + 1u)) / (uint64_t)n_threads);
    if (c0 >= c1) return;

    const uint32_t T = j->T;
    const uint32_t conv_k = j->conv_k;
    const uint32_t hist_taps = (conv_k > 1u) ? (conv_k - 1u) : 0u;

    if (!j->conv_w || conv_k == 0u) {
        for (uint32_t t = 0u; t < T; t++) {
            const float *xin = j->qkv_in + (size_t)t * c_ssm;
            float       *ho  = j->tmp_h  + (size_t)t * c_ssm;
            for (uint32_t c = c0; c < c1; c++) ho[c] = q4_rf_silu_scalar(xin[c]);
        }
        return;
    }

    if (conv_k == 4u && j->conv_hist) {
        /* Fast path for canonical conv_k == 4 (hist_taps == 3) */
        for (uint32_t t = 0u; t < T; t++) {
            const float *xin = j->qkv_in + (size_t)t * c_ssm;
            float       *ho  = j->tmp_h  + (size_t)t * c_ssm;
            for (uint32_t c = c0; c < c1; c++) {
                const float *cw = j->conv_w    + (size_t)c * 4u;
                float       *ch = j->conv_hist + (size_t)c * 3u;
                const float x_cur = xin[c];
                const float sum = cw[0] * ch[0] + cw[1] * ch[1] + cw[2] * ch[2] + cw[3] * x_cur;
                ho[c] = q4_rf_silu_scalar(sum);
                ch[0] = ch[1];
                ch[1] = ch[2];
                ch[2] = x_cur;
            }
        }
        return;
    }

    for (uint32_t t = 0u; t < T; t++) {
        const float *xin = j->qkv_in + (size_t)t * c_ssm;
        float       *ho  = j->tmp_h  + (size_t)t * c_ssm;
        for (uint32_t c = c0; c < c1; c++) {
            const float *cw = j->conv_w + (size_t)c * conv_k;
            float *ch = (hist_taps > 0u && j->conv_hist)
                      ? (j->conv_hist + (size_t)c * hist_taps) : NULL;
            float sum = 0.0f;
            if (ch) {
                for (uint32_t k = 0u; k < hist_taps; k++) sum += cw[k] * ch[k];
            }
            const float x_cur = xin[c];
            sum += cw[conv_k - 1u] * x_cur;
            ho[c] = q4_rf_silu_scalar(sum);
            if (ch) {
                for (uint32_t k = 0u; k + 1u < hist_taps; k++) ch[k] = ch[k + 1u];
                ch[hist_taps - 1u] = x_cur;
            }
        }
    }
}

typedef struct rf_gdn_l2_job {
    float   *tmp_h;
    uint32_t T;
    uint32_t hk;
    uint32_t dk;
    uint32_t c_ssm;
    float    eps;
} rf_gdn_l2_job_t;

static void rf_gdn_l2_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const rf_gdn_l2_job_t *j = (const rf_gdn_l2_job_t *)arg;
    const uint32_t total = j->T * j->hk;
    const uint32_t i0 = (total * tid) / n_threads;
    const uint32_t i1 = (total * (tid + 1u)) / n_threads;
    const uint32_t q_dim = j->hk * j->dk;
    for (uint32_t idx = i0; idx < i1; idx++) {
        const uint32_t t  = idx / j->hk;
        const uint32_t qh = idx % j->hk;
        float *ht = j->tmp_h + (size_t)t * j->c_ssm;
        q4_rf_l2norm(ht + (size_t)qh * j->dk, ht + (size_t)qh * j->dk, j->dk, j->eps);
        q4_rf_l2norm(ht + (size_t)q_dim + (size_t)qh * j->dk,
                     ht + (size_t)q_dim + (size_t)qh * j->dk, j->dk, j->eps);
    }
}

typedef struct rf_gdn_heads_job {
    float       *S_mat;
    const float *tmp_h;     /* [T, c_ssm] (post-conv + L2-norm Q/K + SiLU V) */
    const float *z_in;      /* [T, hv * dv] */
    const float *beta_raw;  /* [T, hv] */
    const float *alpha_raw; /* [T, hv] */
    const float *ssm_a;     /* [hv] */
    const float *dt_bias;   /* [hv] */
    const float *ssm_norm;  /* [dv] */
    float       *out_y;     /* [T, hv * dv] */
    uint32_t     T;
    uint32_t     hk;
    uint32_t     hv;
    uint32_t     dk;
    uint32_t     dv;
    uint32_t     c_ssm;
    float        eps;
    bool         gate_sigmoid;
    bool         pair_grouped;
} rf_gdn_heads_job_t;

static void rf_gdn_heads_worker(void *arg, uint32_t tid, uint32_t n_threads) {
    const rf_gdn_heads_job_t *j = (const rf_gdn_heads_job_t *)arg;
    const uint32_t vh0 = (j->hv * tid) / n_threads;
    const uint32_t vh1 = (j->hv * (tid + 1u)) / n_threads;
    if (vh0 >= vh1) return;

    const uint32_t T     = j->T;
    const uint32_t hk    = j->hk;
    const uint32_t hv    = j->hv;
    const uint32_t dk    = j->dk;
    const uint32_t dv    = j->dv;
    const uint32_t q_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const uint32_t c_ssm = j->c_ssm;
    const float inv_sqrt_dk = 1.0f / sqrtf((float)dk);
    const uint32_t v_per_k  = (hv >= hk && hk > 0u) ? (hv / hk) : 1u;

    /* 64B-aligned L1D-resident contiguous state tile [dk <= 256, 16] (8 KiB @ dk=128) */
    float s_tile[Q4_RF_GDN_PACK_MAX_DK * Q4_RF_GDN_TILE_DV] __attribute__((aligned(64)));
    float g_arr[Q4_RF_GDN_T_BLK];
    float beta_arr[Q4_RF_GDN_T_BLK];

    for (uint32_t vh = vh0; vh < vh1; vh++) {
        const uint32_t qh = j->pair_grouped ? (vh / v_per_k) : (vh % hk);
        const float ssm_a_h   = j->ssm_a[vh];
        const float dt_bias_h = j->dt_bias[vh];
        float *S = j->S_mat + (size_t)vh * (size_t)dk * (size_t)dv;

        for (uint32_t t_base = 0u; t_base < T; t_base += Q4_RF_GDN_T_BLK) {
            const uint32_t t_len = (t_base + Q4_RF_GDN_T_BLK <= T)
                                 ? Q4_RF_GDN_T_BLK : (T - t_base);

            /* Precompute per-token scalar gates ONCE across all DV strips */
            for (uint32_t dt = 0u; dt < t_len; dt++) {
                const uint32_t t = t_base + dt;
                const float a_in = j->alpha_raw[(size_t)t * hv + vh];
                const float b_in = j->beta_raw[(size_t)t * hv + vh];
                g_arr[dt]    = expf(ssm_a_h * q4_rf_softplus_scalar(a_in + dt_bias_h));
                beta_arr[dt] = q4_rf_sigmoid_scalar(b_in);
            }

            /* For multi-token chunks (t_len >= 2) & dk <= 256: pack each [dk, 16]
             * strip ONCE into contiguous L1D s_tile (0 L1D set-associativity conflicts!) */
            const bool use_pack = (t_len >= 2u && dk <= Q4_RF_GDN_PACK_MAX_DK);

            for (uint32_t c0 = 0u; c0 < dv; c0 += Q4_RF_GDN_TILE_DV) {
                const uint32_t tc = (c0 + Q4_RF_GDN_TILE_DV <= dv)
                                  ? Q4_RF_GDN_TILE_DV : (dv - c0);

                if (use_pack) {
                    /* Pack S[:, c0..c0+tc-1] ONCE into contiguous L1D s_tile (constant-size inline copy) */
                    if (tc == Q4_RF_GDN_TILE_DV) {
                        for (uint32_t r = 0u; r < dk; r++) {
                            memcpy(s_tile + (size_t)r * Q4_RF_GDN_TILE_DV,
                                   S + (size_t)r * dv + c0,
                                   Q4_RF_GDN_TILE_DV * sizeof(float));
                        }
                        for (uint32_t dt = 0u; dt < t_len; dt++) {
                            const uint32_t t  = t_base + dt;
                            const float *ht   = j->tmp_h + (size_t)t * c_ssm;
                            const float *qh_v = ht + (size_t)qh * dk;
                            const float *kh_v = ht + (size_t)q_dim + (size_t)qh * dk;
                            const float *vh_v = ht + (size_t)(2u * q_dim) + (size_t)vh * dv + c0;
                            float       *oh_v = j->out_y + (size_t)t * v_dim + (size_t)vh * dv + c0;
                            gdn_tile16_step_f32(s_tile, Q4_RF_GDN_TILE_DV, dk,
                                                qh_v, kh_v, vh_v, g_arr[dt], beta_arr[dt], oh_v);
                        }
                        for (uint32_t r = 0u; r < dk; r++) {
                            memcpy(S + (size_t)r * dv + c0,
                                   s_tile + (size_t)r * Q4_RF_GDN_TILE_DV,
                                   Q4_RF_GDN_TILE_DV * sizeof(float));
                        }
                    } else {
                        const size_t row_bytes = (size_t)tc * sizeof(float);
                        for (uint32_t r = 0u; r < dk; r++) {
                            memcpy(s_tile + (size_t)r * Q4_RF_GDN_TILE_DV,
                                   S + (size_t)r * dv + c0,
                                   row_bytes);
                        }
                        for (uint32_t dt = 0u; dt < t_len; dt++) {
                            const uint32_t t  = t_base + dt;
                            const float *ht   = j->tmp_h + (size_t)t * c_ssm;
                            const float *qh_v = ht + (size_t)qh * dk;
                            const float *kh_v = ht + (size_t)q_dim + (size_t)qh * dk;
                            const float *vh_v = ht + (size_t)(2u * q_dim) + (size_t)vh * dv + c0;
                            float       *oh_v = j->out_y + (size_t)t * v_dim + (size_t)vh * dv + c0;
                            gdn_tile_tail_step_f32(s_tile, Q4_RF_GDN_TILE_DV, dk, tc,
                                                   qh_v, kh_v, vh_v, g_arr[dt], beta_arr[dt], oh_v);
                        }
                        for (uint32_t r = 0u; r < dk; r++) {
                            memcpy(S + (size_t)r * dv + c0,
                                   s_tile + (size_t)r * Q4_RF_GDN_TILE_DV,
                                   row_bytes);
                        }
                    }
                } else {
                    /* Direct L1D-tiled in-place recurrence on S (T == 1 decode or dk > 256) */
                    float *S_strip = S + c0;
                    for (uint32_t dt = 0u; dt < t_len; dt++) {
                        const uint32_t t  = t_base + dt;
                        const float *ht   = j->tmp_h + (size_t)t * c_ssm;
                        const float *qh_v = ht + (size_t)qh * dk;
                        const float *kh_v = ht + (size_t)q_dim + (size_t)qh * dk;
                        const float *vh_v = ht + (size_t)(2u * q_dim) + (size_t)vh * dv + c0;
                        float       *oh_v = j->out_y + (size_t)t * v_dim + (size_t)vh * dv + c0;

                        if (tc == Q4_RF_GDN_TILE_DV) {
                            gdn_tile16_step_f32(S_strip, dv, dk,
                                                qh_v, kh_v, vh_v, g_arr[dt], beta_arr[dt], oh_v);
                        } else {
                            gdn_tile_tail_step_f32(S_strip, dv, dk, tc,
                                                   qh_v, kh_v, vh_v, g_arr[dt], beta_arr[dt], oh_v);
                        }
                    }
                }
            }

            /* Scale o by 1/sqrt(dk), RMSNorm(o, ssm_norm), multiply by SiLU(z) or sigmoid(z) */
            for (uint32_t dt = 0u; dt < t_len; dt++) {
                const uint32_t t  = t_base + dt;
                float       *yh   = j->out_y + (size_t)t * v_dim + (size_t)vh * dv;
                const float *zh   = j->z_in  + (size_t)t * v_dim + (size_t)vh * dv;
                double ssq = 0.0;
                for (uint32_t col = 0u; col < dv; col++) {
                    const float v = yh[col] * inv_sqrt_dk;
                    yh[col] = v;
                    ssq += (double)v * (double)v;
                }
                const float inv_rms = (float)(1.0 / sqrt(ssq / (double)dv + (double)j->eps));
                for (uint32_t col = 0u; col < dv; col++) {
                    const float gn = j->ssm_norm ? j->ssm_norm[col] : 1.0f;
                    const float zg = j->gate_sigmoid ? q4_rf_sigmoid_scalar(zh[col])
                                                     : q4_rf_silu_scalar(zh[col]);
                    yh[col] = yh[col] * inv_rms * gn * zg;
                }
            }
        }
    }
}

void q4_rf_gdn_chunk_f32(q4_rf_tpool_t *pool,
                         float *S_mat,
                         float *conv_hist,
                         const float *qkv_in,
                         const float *z_in,
                         const float *beta_raw,
                         const float *alpha_raw,
                         const float *conv_w,
                         const float *ssm_a,
                         const float *dt_bias,
                         const float *ssm_norm,
                         float *out_y,
                         float *tmp_h,
                         uint32_t T,
                         uint32_t hk,
                         uint32_t hv,
                         uint32_t dk,
                         uint32_t dv,
                         uint32_t conv_k,
                         float eps,
                         bool gate_sigmoid,
                         bool pair_grouped) {
    if (!S_mat || !qkv_in || !z_in || !beta_raw || !alpha_raw || !ssm_a || !dt_bias ||
        !out_y || !tmp_h || T == 0u || hk == 0u || hv == 0u || dk == 0u || dv == 0u) {
        return;
    }

    const uint32_t q_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const uint32_t c_ssm = 2u * q_dim + v_dim;

    /* 1. Depthwise causal Conv1d (kernel = conv_k) + SiLU + update conv_hist in-place */
    rf_gdn_conv_job_t cjob = { conv_hist, qkv_in, conv_w, tmp_h, T, c_ssm, conv_k };
    if (pool && T >= 2u && c_ssm >= 512u) {
        q4_rf_tpool_run(pool, c_ssm / 128u, rf_gdn_conv_worker, &cjob);
    } else {
        rf_gdn_conv_worker(&cjob, 0u, 1u);
    }

    /* 2. Per-head L2 norm on Q and K ONLY (V is unnormalized) */
    rf_gdn_l2_job_t ljob = { tmp_h, T, hk, dk, c_ssm, eps };
    if (pool && T * hk >= 32u) {
        q4_rf_tpool_run(pool, T * hk, rf_gdn_l2_worker, &ljob);
    } else {
        rf_gdn_l2_worker(&ljob, 0u, 1u);
    }

    /* 3. L1D-tiled FP32 delta-rule recurrence + gated per-head RMSNorm across hv heads */
    rf_gdn_heads_job_t hjob = {
        S_mat, tmp_h, z_in, beta_raw, alpha_raw, ssm_a, dt_bias, ssm_norm, out_y,
        T, hk, hv, dk, dv, c_ssm, eps, gate_sigmoid, pair_grouped
    };
    if (pool && hv >= 2u && (uint64_t)T * (uint64_t)hv * (uint64_t)dk * (uint64_t)dv >= 32768ULL) {
        q4_rf_tpool_run(pool, hv, rf_gdn_heads_worker, &hjob);
    } else {
        rf_gdn_heads_worker(&hjob, 0u, 1u);
    }
}

/* Exact Gated DeltaNet single-token step (delegates to L1D-tiled T=1 FP32 kernel) */
void q4_rf_gdn_step_f32(float *S_mat,
                        float *conv_hist,
                        const float *qkv_in,
                        const float *z_in,
                        const float *beta_raw,
                        const float *alpha_raw,
                        const float *conv_w,
                        const float *ssm_a,
                        const float *dt_bias,
                        const float *ssm_norm,
                        float *out_y,
                        float *tmp_h,
                        uint32_t hk,
                        uint32_t hv,
                        uint32_t dk,
                        uint32_t dv,
                        uint32_t conv_k,
                        float eps,
                        bool gate_sigmoid,
                        bool pair_grouped) {
    q4_rf_gdn_chunk_f32(NULL, S_mat, conv_hist, qkv_in, z_in, beta_raw, alpha_raw,
                        conv_w, ssm_a, dt_bias, ssm_norm, out_y, tmp_h,
                        1u, hk, hv, dk, dv, conv_k, eps, gate_sigmoid, pair_grouped);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
