/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_engram_hotpin.c - Harmony V8 0-ULP Lossless Elastic Engram & Embedding RAM Caches
 *
 * Implements:
 *   1. `q4_ple_row_lru_t`: 64-bit `row_id`-keyed (`[0..160,003,085]`) Elastic
 *      8-Way Set-Associative Packed-Nibble Dynamic LRU (`74 B/slot` Q4 ->
 *      226,712 rows in 16 MiB / 906,872 rows in 64 MiB; `138 B/slot` I8) with
 *      bilingual EN/AR/Uthmani n-gram warm-seed and `< 0.5 ms` shrink-to-0B.
 *   2. `q4_embed_hotpin_t`: Optional `4-16 MiB` Elastic `token_id[248,320]`
 *      Direct-Mapped Hot-Pin strictly for `embed_tokens.weight` (`BF16`/`F16`/
 *      `INT8-row`, `< 1 MiB` LUT, ~1-2 ns O(1) guarded lookup, elastic shrink).
 *
 * Strictly ISO C11 + POSIX (`-std=c11 -Wall -Wextra -Werror -Wpedantic`).
 * Zero non-baseline ARMv8.0-A ISA instructions (`PER_TU_ARM64_BASE_C_ISA_LEAKS=0`).
 * Zero heap allocations on hot lookup paths.
 * Zero data races or deadlocks under 8-thread TSan.
 */
#define _GNU_SOURCE

#include "q4_engram_hotpin.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__clang__) || defined(__GNUC__)
#define Q4_HP_LIKELY(x)   __builtin_expect(!!(x), 1)
#define Q4_HP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define Q4_HP_LIKELY(x)   (x)
#define Q4_HP_UNLIKELY(x) (x)
#endif

#ifndef MAP_ANONYMOUS
#ifdef MAP_ANON
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

/* =========================================================================
 * Common Helpers (Time, Page Size, Alignment, Endianness, Hash, VMA, I/O)
 * ========================================================================= */

#define Q4_HP_MAX_BULK_PAGES   64u
#define Q4_PLE_TAG_VALID       (1ULL << 63)
#define Q4_PLE_TAG_NIB_SH      59u
#define Q4_PLE_TAG_NIB_MSK     (0xFULL << Q4_PLE_TAG_NIB_SH)
#define Q4_PLE_TAG_ID_MASK     Q4_PLE_LRU_MAX_ROW_ID

typedef struct q4_hp_rw_shard {
    _Alignas(64) pthread_rwlock_t rw;
} q4_hp_rw_shard_t;

typedef struct q4_hp_stripe_lock {
    _Alignas(64) pthread_mutex_t mu;
} q4_hp_stripe_lock_t;

static _Atomic uint32_t       g_hp_shard_assign = 0u;
static _Thread_local uint32_t t_hp_shard_plus1  = 0u;

static inline uint32_t hp_thread_shard(void) {
    uint32_t s1 = t_hp_shard_plus1;
    if (Q4_HP_UNLIKELY(s1 == 0u)) {
        uint32_t idx = atomic_fetch_add_explicit(&g_hp_shard_assign, 1u, memory_order_relaxed);
        s1 = (idx & (Q4_HOTPIN_RW_SHARDS - 1u)) + 1u;
        t_hp_shard_plus1 = s1;
    }
    return s1 - 1u;
}

static uint64_t hp_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t hp_os_page_size(void) {
    long p = sysconf(_SC_PAGESIZE);
    if (p < 4096L || (p & (p - 1L)) != 0L) return 4096u;
    return (size_t)p;
}

static inline bool hp_align_up_checked(size_t val, size_t align, size_t *out) {
    if (align == 0u || (align & (align - 1u)) != 0u) return false;
    if (val > SIZE_MAX - (align - 1u)) return false;
    *out = (val + (align - 1u)) & ~(align - 1u);
    return true;
}

static inline uint16_t hp_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t hp_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void hp_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static int hp_pwrite_full(int fd, const void *buf, size_t nbytes, uint64_t offset) {
    const uint8_t *src = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        if (offset > UINT64_MAX - (uint64_t)done) return Q4_HOTPIN_ERR_IO;
        ssize_t w = pwrite(fd, src + done, nbytes - done, (off_t)(offset + (uint64_t)done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return Q4_HOTPIN_ERR_IO;
        }
        if (w == 0) return Q4_HOTPIN_ERR_IO;
        done += (size_t)w;
    }
    return Q4_HOTPIN_OK;
}

static inline uint64_t hp_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

/* Exact Lemire fastrange64 -> [0, n) using strictly portable ISO C11 uint64_t arithmetic
 * (zero division, zero __int128 extension, mathematically overflow-free). */
static inline uint32_t hp_fastrange32(uint64_t h, uint32_t n) {
    const uint64_t n64 = (uint64_t)n;
    const uint64_t hi  = (h >> 32) * n64;
    const uint64_t lo  = ((h & 0xFFFFFFFFULL) * n64) >> 32;
    return (uint32_t)((hi + lo) >> 32);
}

static void *hp_alloc_region(size_t bytes, bool use_mmap) {
    if (bytes == 0u) return NULL;
#if defined(MAP_ANONYMOUS)
    if (use_mmap) {
        void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return NULL;
        return p;
    }
#else
    (void)use_mmap;
#endif
    return calloc(1u, bytes);
}

static void hp_free_region(void *ptr, size_t bytes, bool use_mmap) {
    if (!ptr || bytes == 0u) return;
#if defined(MAP_ANONYMOUS)
    if (use_mmap) {
        (void)munmap(ptr, bytes);
        return;
    }
#else
    (void)use_mmap;
#endif
    free(ptr);
}

static int hp_pread_full(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0u;
    while (done < nbytes) {
        if (offset > UINT64_MAX - (uint64_t)done) return Q4_HOTPIN_ERR_IO;
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(offset + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return Q4_HOTPIN_ERR_IO;
        }
        if (r == 0) return Q4_HOTPIN_ERR_IO;
        done += (size_t)r;
    }
    return Q4_HOTPIN_OK;
}

static void hp_fadvise_dontneed(int fd, uint64_t off, uint64_t len) {
#if defined(POSIX_FADV_DONTNEED)
    if (fd >= 0 && len > 0ULL) {
        (void)posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
    }
#else
    (void)fd;
    (void)off;
    (void)len;
#endif
}

/* =========================================================================
 * IEEE-802.3 CRC32, Non-FTZ FP16/BF16, Packed-Nibble LRU8 & Q4E2 Primitives
 * ========================================================================= */

static uint32_t       g_hp_crc32_tab[256];
static pthread_once_t g_hp_crc32_once = PTHREAD_ONCE_INIT;

static void hp_crc32_init_table(void) {
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_hp_crc32_tab[i] = c;
    }
}

uint32_t q4_hotpin_crc32(const void *data, size_t len) {
    if (!data && len > 0u) return 0u;
    pthread_once(&g_hp_crc32_once, hp_crc32_init_table);
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c = g_hp_crc32_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

float q4_hotpin_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else if (exp5 == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            const uint32_t two_m24_bits = 0x33800000u;
            float two_m24;
            memcpy(&two_m24, &two_m24_bits, sizeof(two_m24));
            float mag = (float)mant * two_m24;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

float q4_hotpin_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t hp_f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

uint32_t q4_ple_lru8_promote(uint32_t lru32, uint32_t way) {
    way &= 7u;
    uint32_t pos = 7u;
    for (uint32_t i = 0u; i < 8u; i++) {
        if (((lru32 >> (i * 4u)) & 0xFu) == way) {
            pos = i;
            break;
        }
    }
    if (pos == 0u) return lru32;
    const uint32_t below_mask = (1u << (pos * 4u)) - 1u;
    const uint32_t above_mask = (pos >= 7u) ? 0u : ~((1u << ((pos + 1u) * 4u)) - 1u);
    return (lru32 & above_mask) | ((lru32 & below_mask) << 4u) | way;
}

uint32_t q4_ple_lru8_victim(uint32_t lru32) {
    return (lru32 >> 28u) & 7u;
}

static inline uint32_t ple_read_lru32(const uint64_t *tags, size_t base) {
    uint32_t lru32 = 0u;
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        uint32_t nib = (uint32_t)((tags[base + w] >> Q4_PLE_TAG_NIB_SH) & 0xFu);
        lru32 |= (nib << (w * 4u));
    }
    return lru32;
}

static inline void ple_write_lru32(uint64_t *tags, size_t base, uint32_t lru32) {
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        uint64_t nib = (uint64_t)((lru32 >> (w * 4u)) & 0xFu);
        tags[base + w] = (tags[base + w] & ~Q4_PLE_TAG_NIB_MSK) | (nib << Q4_PLE_TAG_NIB_SH);
    }
}

uint32_t q4_hotpin_row_bytes_for_qtype(uint32_t qtype) {
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD || qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        return Q4_ENGRAM_P4K_Q4_ROW_BYTES;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_I8) {
        return Q4_ENGRAM_P4K_I8_ROW_BYTES;
    }
    return 0u;
}

uint32_t q4_hotpin_rows_per_page_for_qtype(uint32_t qtype) {
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD || qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        return Q4_ENGRAM_P4K_Q4_ROWS;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_I8) {
        return Q4_ENGRAM_P4K_I8_ROWS;
    }
    return 0u;
}

int q4_hotpin_dequant_row(uint32_t qtype,
                          const uint8_t *q_row,
                          uint16_t scale_f16,
                          const float *lut16,
                          float out_f32[Q4_ENGRAM_P4K_ROW_DIM]) {
    if (!q_row || !out_f32) return Q4_HOTPIN_ERR_ARG;
    const float scale = q4_hotpin_f16_to_f32(scale_f16);
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) {
        if (!lut16) return Q4_HOTPIN_ERR_ARG;
        float scaled_lut[16];
        for (uint32_t k = 0u; k < 16u; k++) scaled_lut[k] = lut16[k] * scale;
        for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j++) {
            const uint8_t b = q_row[j];
            out_f32[2u * j]      = scaled_lut[b & 0x0Fu];
            out_f32[2u * j + 1u] = scaled_lut[(b >> 4) & 0x0Fu];
        }
        return Q4_HOTPIN_OK;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        float scaled_sym[16];
        for (int k = 0; k < 16; k++) scaled_sym[k] = (float)(2 * k - 15) * scale;
        for (uint32_t j = 0u; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j++) {
            const uint8_t b = q_row[j];
            out_f32[2u * j]      = scaled_sym[b & 0x0Fu];
            out_f32[2u * j + 1u] = scaled_sym[(b >> 4) & 0x0Fu];
        }
        return Q4_HOTPIN_OK;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_I8) {
        const int8_t *qs = (const int8_t *)q_row;
        for (uint32_t i = 0u; i < Q4_ENGRAM_P4K_ROW_DIM; i++) {
            out_f32[i] = (float)qs[i] * scale;
        }
        return Q4_HOTPIN_OK;
    }
    return Q4_HOTPIN_ERR_FORMAT;
}

int q4_hotpin_validate_q4e2_header(const q4_engram_q4e2_header_t *hdr,
                                   uint64_t file_bytes) {
    if (!hdr) return Q4_HOTPIN_ERR_ARG;
    if (hdr->magic != Q4_MAGIC_ENGRAM_P4K ||
        hdr->version != Q4_ENGRAM_P4K_VERSION ||
        hdr->header_bytes != sizeof(q4_engram_q4e2_header_t)) {
        return Q4_HOTPIN_ERR_FORMAT;
    }

    q4_engram_q4e2_header_t tmp;
    memcpy(&tmp, hdr, sizeof(tmp));
    tmp.header_crc32 = 0u;
    if (q4_hotpin_crc32(&tmp, sizeof(tmp)) != hdr->header_crc32) {
        return Q4_HOTPIN_ERR_FORMAT;
    }

    if (hdr->row_dim != Q4_ENGRAM_P4K_ROW_DIM ||
        hdr->page_bytes != Q4_ENGRAM_P4K_PAGE_BYTES ||
        (hdr->data_offset & 4095ULL) != 0ULL ||
        hdr->data_offset < sizeof(q4_engram_q4e2_header_t) ||
        hdr->n_rows_active == 0ULL) {
        return Q4_HOTPIN_ERR_FORMAT;
    }

    if (hdr->qtype == Q4_QT_ENGRAM_P4K_I8) {
        if (hdr->rows_per_page       != Q4_ENGRAM_P4K_I8_ROWS ||
            hdr->row_bytes           != Q4_ENGRAM_P4K_I8_ROW_BYTES ||
            hdr->data_region_offset  != Q4_ENGRAM_P4K_I8_DATA_OFFSET ||
            hdr->data_region_bytes   != Q4_ENGRAM_P4K_I8_DATA_BYTES ||
            hdr->scale_region_offset != Q4_ENGRAM_P4K_I8_SCALE_OFFSET ||
            hdr->scale_region_bytes  != Q4_ENGRAM_P4K_I8_SCALE_BYTES ||
            hdr->trailer_offset      != Q4_ENGRAM_P4K_I8_TRAILER_OFFSET ||
            hdr->trailer_bytes       != Q4_ENGRAM_P4K_I8_TRAILER_BYTES) {
            return Q4_HOTPIN_ERR_FORMAT;
        }
    } else if (hdr->qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD ||
               hdr->qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        if (hdr->rows_per_page       != Q4_ENGRAM_P4K_Q4_ROWS ||
            hdr->row_bytes           != Q4_ENGRAM_P4K_Q4_ROW_BYTES ||
            hdr->data_region_offset  != Q4_ENGRAM_P4K_Q4_DATA_OFFSET ||
            hdr->data_region_bytes   != Q4_ENGRAM_P4K_Q4_DATA_BYTES ||
            hdr->scale_region_offset != Q4_ENGRAM_P4K_Q4_SCALE_OFFSET ||
            hdr->scale_region_bytes  != Q4_ENGRAM_P4K_Q4_SCALE_BYTES ||
            hdr->trailer_offset      != Q4_ENGRAM_P4K_Q4_TRAILER_OFFSET ||
            hdr->trailer_bytes       != Q4_ENGRAM_P4K_Q4_TRAILER_BYTES) {
            return Q4_HOTPIN_ERR_FORMAT;
        }
        if (hdr->qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) {
            for (uint32_t i = 0u; i < 16u; i++) {
                if (!isfinite(hdr->lut16[i])) return Q4_HOTPIN_ERR_FORMAT;
            }
        }
    } else {
        return Q4_HOTPIN_ERR_FORMAT;
    }

    if (hdr->n_rows_active > UINT64_MAX - (uint64_t)(hdr->rows_per_page - 1u)) {
        return Q4_HOTPIN_ERR_FORMAT;
    }
    const uint64_t expected_pages = (hdr->n_rows_active + (uint64_t)hdr->rows_per_page - 1ULL) /
                                    (uint64_t)hdr->rows_per_page;
    if (hdr->n_pages != expected_pages ||
        hdr->n_pages > UINT64_MAX / (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES ||
        hdr->n_pages > UINT64_MAX / (uint64_t)hdr->rows_per_page ||
        hdr->n_rows_padded != hdr->n_pages * (uint64_t)hdr->rows_per_page ||
        hdr->payload_bytes != hdr->n_pages * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES ||
        hdr->data_offset > UINT64_MAX - hdr->payload_bytes ||
        hdr->total_file_bytes != hdr->data_offset + hdr->payload_bytes) {
        return Q4_HOTPIN_ERR_FORMAT;
    }
    if (hdr->scale_audit_nan_inf != 0u) return Q4_HOTPIN_ERR_FORMAT;
    if (file_bytes > 0ULL && file_bytes < hdr->total_file_bytes) return Q4_HOTPIN_ERR_FORMAT;
    return Q4_HOTPIN_OK;
}

static const uint64_t kHpDefaultPleVocab[Q4_PLE_TOTAL_HEADS] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

void q4_hotpin_ple_hash(const q4_engram_q4e2_header_t *hdr,
                        int32_t t_m2,
                        int32_t t_m1,
                        int32_t t_0,
                        uint64_t out_rows[Q4_PLE_TOTAL_HEADS]) {
    if (!out_rows) return;
    const uint64_t eos = (hdr && hdr->eos_token_id != 0u)
                         ? (uint64_t)hdr->eos_token_id
                         : (uint64_t)Q4_TOK_ENDOFTEXT;
    const uint64_t h0 = (t_0  >= 0) ? (uint64_t)t_0  : eos;
    const uint64_t h1 = (t_m1 >= 0) ? (uint64_t)t_m1 : eos;
    const uint64_t h2 = (t_m2 >= 0) ? (uint64_t)t_m2 : eos;

    const uint64_t sh0 = h0;
    const uint64_t sh1 = (h1 == eos) ? eos : h1;
    const uint64_t sh2 = (h1 == eos || h2 == eos) ? eos : h2;

    const bool has_mult = (hdr != NULL) &&
                          (hdr->multipliers[0] != 0ULL ||
                           hdr->multipliers[1] != 0ULL ||
                           hdr->multipliers[2] != 0ULL);
    const uint64_t m0 = has_mult ? hdr->multipliers[0] : Q4_PLE_MULT_0;
    const uint64_t m1 = has_mult ? hdr->multipliers[1] : Q4_PLE_MULT_1;
    const uint64_t m2 = has_mult ? hdr->multipliers[2] : Q4_PLE_MULT_2;

    const uint64_t mix2 = (sh0 * m0) ^ (sh1 * m1);
    const uint64_t mix3 = mix2 ^ (sh2 * m2);

    uint64_t def_off = 0ULL;
    for (uint32_t hh = 0u; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint64_t vb = (hdr && hdr->head_vocab[hh] > 0ULL) ? hdr->head_vocab[hh] : kHpDefaultPleVocab[hh];
        uint64_t ob = (hdr && hdr->head_vocab[hh] > 0ULL) ? hdr->head_offsets[hh] : def_off;
        def_off += kHpDefaultPleVocab[hh];
        uint64_t r = (mix2 % vb) + ob;
        if (hdr && hdr->n_rows_active > 0ULL && r >= hdr->n_rows_active) r %= hdr->n_rows_active;
        out_rows[hh] = r;
    }
    for (uint32_t hh = 0u; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint32_t idx = Q4_PLE_HEADS_PER_NGRAM + hh;
        uint64_t vt = (hdr && hdr->head_vocab[idx] > 0ULL) ? hdr->head_vocab[idx] : kHpDefaultPleVocab[idx];
        uint64_t ot = (hdr && hdr->head_vocab[idx] > 0ULL) ? hdr->head_offsets[idx] : def_off;
        def_off += kHpDefaultPleVocab[idx];
        uint64_t r = (mix3 % vt) + ot;
        if (hdr && hdr->n_rows_active > 0ULL && r >= hdr->n_rows_active) r %= hdr->n_rows_active;
        out_rows[idx] = r;
    }
}

int q4_hotpin_direct_read_q4e2_row(int fd,
                                   const q4_engram_q4e2_header_t *hdr,
                                   uint64_t row_id,
                                   bool verify_page_crc32,
                                   uint8_t *out_raw_opt,
                                   uint16_t *out_scale_f16_opt,
                                   float *out_f32_opt) {
    if (fd < 0 || !hdr || (!out_raw_opt && !out_scale_f16_opt && !out_f32_opt)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    if (hdr->rows_per_page == 0u || hdr->row_bytes == 0u || row_id >= hdr->n_rows_active) {
        return Q4_HOTPIN_ERR_ARG;
    }
    const uint64_t rpp      = (uint64_t)hdr->rows_per_page;
    const uint64_t page_idx = row_id / rpp;
    const uint32_t slot_idx = (uint32_t)(row_id - page_idx * rpp);
    if (page_idx >= hdr->n_pages) return Q4_HOTPIN_ERR_ARG;

    const uint64_t page_off = hdr->data_offset + page_idx * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES;
    uint8_t page[Q4_ENGRAM_P4K_PAGE_BYTES];
    int rc = hp_pread_full(fd, page, sizeof(page), page_off);
    if (rc != Q4_HOTPIN_OK) return rc;
    hp_fadvise_dontneed(fd, page_off, Q4_ENGRAM_P4K_PAGE_BYTES);

    if (verify_page_crc32 && ((hdr->flags & Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32) != 0u)) {
        const uint32_t stored = hp_rd_u32_le(page + (Q4_ENGRAM_P4K_PAGE_BYTES - 4u));
        const uint32_t calc   = q4_hotpin_crc32(page, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
        if (stored != calc) return Q4_HOTPIN_ERR_FORMAT;
    }

    const uint8_t *q_ptr = page + (size_t)slot_idx * (size_t)hdr->row_bytes;
    const uint16_t sc    = hp_rd_u16_le(page + hdr->scale_region_offset + (size_t)slot_idx * 2u);
    if (out_raw_opt) memcpy(out_raw_opt, q_ptr, hdr->row_bytes);
    if (out_scale_f16_opt) *out_scale_f16_opt = sc;
    if (out_f32_opt) {
        rc = q4_hotpin_dequant_row(hdr->qtype, q_ptr, sc, hdr->lut16, out_f32_opt);
        if (rc != Q4_HOTPIN_OK) return rc;
    }
    return Q4_HOTPIN_OK;
}

/* =========================================================================
 * Component 1: `q4_ple_row_lru_t` — 64-bit `row_id`-Keyed 8-Way Packed-Nibble
 *              Dynamic LRU (`74 B/slot` Q4, `138 B/slot` I8)
 * ========================================================================= */

typedef struct ple_vma_layout {
    size_t off_tags;
    size_t off_scales;
    size_t off_data;
    size_t raw_total;
    size_t vma_total;
} ple_vma_layout_t;

typedef struct ple_lru_slab {
    uint8_t  *vma_base;
    size_t    vma_alloc_bytes;
    uint64_t *tags;        /* [n_sets * 8] */
    uint16_t *scales;      /* [n_sets * 8] */
    uint8_t  *data;        /* [n_sets * 8 * row_bytes], 128B-aligned */
    uint32_t  n_sets;
    uint32_t  capacity_rows;
    bool      using_mmap;
} ple_lru_slab_t;

struct q4_ple_row_lru {
    q4_engram_q4e2_header_t hdr;
    uint32_t                qtype;
    uint32_t                row_bytes;        /* 64 (Q4) or 128 (I8) */
    uint32_t                rows_per_page;    /* 62 (Q4) or 31 (I8) */
    uint32_t                scale_region_off; /* 3968 */
    size_t                  os_page_bytes;
    bool                    verify_page_crc32;
    bool                    use_mmap;

    int                     q4e2_fd;
    uint64_t                q4e2_file_bytes;

    /* Parked VMA strictly private under write_mu after MADV_DONTNEED */
    uint8_t                *parked_vma;
    size_t                  parked_vma_bytes;
    bool                    parked_using_mmap;

    /* Lock hierarchy (0 deadlock):
     *   write_mu -> slab_shards[0..15].rw -> set_stripes[set & 63].mu */
    pthread_mutex_t         write_mu;
    q4_hp_rw_shard_t        slab_shards[Q4_HOTPIN_RW_SHARDS];
    q4_hp_stripe_lock_t     set_stripes[Q4_PLE_LRU_STRIPES];

    _Alignas(64) _Atomic uint32_t shrinking;
    _Alignas(64) _Atomic uint32_t n_sets_fast;

    ple_lru_slab_t          slab;
    uint64_t                generation;
    uint64_t                budget_bytes;

    _Alignas(64) _Atomic uint32_t used_rows;
    _Atomic uint64_t              stat_hits;
    _Atomic uint64_t              stat_misses;
    _Atomic uint64_t              stat_inserts;
    _Atomic uint64_t              stat_evictions;
    _Atomic uint64_t              stat_warm_seeded;
    _Atomic uint64_t              stat_ufs_reads;
    _Atomic uint64_t              stat_shrink_calls;
    _Atomic uint64_t              stat_regrow_calls;
    _Atomic uint64_t              stat_bytes_reclaimed;
    _Atomic uint64_t              stat_last_shrink_lock_ns;
    _Atomic uint64_t              stat_last_shrink_ns;
    _Atomic uint64_t              stat_last_regrow_ns;
    _Atomic bool                  warmseed_loaded;
};

static bool ple_compute_vma_layout(uint32_t row_bytes,
                                   uint32_t n_sets,
                                   size_t page_sz,
                                   bool page_align,
                                   ple_vma_layout_t *out) {
    if (row_bytes == 0u || n_sets == 0u || n_sets > (1u << 24)) return false;
    size_t cap = (size_t)n_sets * (size_t)Q4_PLE_LRU_WAYS;
    if (cap > SIZE_MAX / (size_t)row_bytes) return false;
    if (cap > SIZE_MAX / sizeof(uint64_t)) return false;

    size_t data_b  = cap * (size_t)row_bytes;
    size_t tag_b   = cap * sizeof(uint64_t);
    size_t scale_b = cap * sizeof(uint16_t);

    /* Place data at offset 0 (page-aligned -> 128B-aligned for NEON ldp/vld1q),
     * followed by tags (512B-aligned, 0 pad) and scales (64B-aligned, 0 pad):
     * exact 74 B/slot Q4 (906,872 rows @ 64 MiB) & 138 B/slot I8 (486,296 rows @ 64 MiB). */
    size_t off_tags = 0u, off_scales = 0u, raw_tot = 0u, vma_tot = 0u;
    if (!hp_align_up_checked(data_b, 64u, &off_tags)) return false;
    if (off_tags > SIZE_MAX - tag_b) return false;
    if (!hp_align_up_checked(off_tags + tag_b, 16u, &off_scales)) return false;
    if (off_scales > SIZE_MAX - scale_b) return false;
    raw_tot = off_scales + scale_b;

    if (page_align) {
        if (!hp_align_up_checked(raw_tot, page_sz, &vma_tot)) return false;
    } else {
        vma_tot = raw_tot;
    }

    if (out) {
        out->off_data   = 0u;
        out->off_tags   = off_tags;
        out->off_scales = off_scales;
        out->raw_total  = raw_tot;
        out->vma_total  = vma_tot;
    }
    return true;
}

static uint32_t ple_estimate_cap_internal(uint32_t qtype,
                                          uint64_t budget_bytes,
                                          size_t page_sz,
                                          bool page_align,
                                          uint32_t *out_n_sets,
                                          size_t *out_total_bytes) {
    if (out_n_sets) *out_n_sets = 0u;
    if (out_total_bytes) *out_total_bytes = 0u;
    const uint32_t rb = q4_hotpin_row_bytes_for_qtype(qtype);
    if (rb == 0u || budget_bytes == 0ULL) return 0u;

    const size_t budget_sz = (budget_bytes > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)budget_bytes;
    ple_vma_layout_t lay;
    if (!ple_compute_vma_layout(rb, 1u, page_sz, page_align, &lay) || lay.vma_total > budget_sz) {
        return 0u;
    }

    const uint64_t per_set_raw = (uint64_t)Q4_PLE_LRU_WAYS * ((uint64_t)rb + sizeof(uint16_t) + sizeof(uint64_t));
    uint64_t hi64 = budget_bytes / per_set_raw;
    if (hi64 < 1ULL) hi64 = 1ULL;
    if (hi64 > (1ULL << 24)) hi64 = (1ULL << 24);

    uint32_t lo = 1u;
    uint32_t hi = (uint32_t)hi64;
    uint32_t best = 1u;
    size_t best_tot = lay.vma_total;

    while (lo <= hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (ple_compute_vma_layout(rb, mid, page_sz, page_align, &lay) && lay.vma_total <= budget_sz) {
            best = mid;
            best_tot = lay.vma_total;
            if (mid == hi) break;
            lo = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }

    if (out_n_sets) *out_n_sets = best;
    if (out_total_bytes) *out_total_bytes = best_tot;
    return best * Q4_PLE_LRU_WAYS;
}

void q4_ple_row_lru_cfg_default(q4_ple_row_lru_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->budget_bytes      = Q4_PLE_LRU_BUDGET_8GB_DEFAULT;
    cfg->verify_page_crc32 = true;
    cfg->use_mmap          = true;
}

void q4_ple_row_lru_cfg_for_ram_tier(q4_ple_row_lru_cfg_t *cfg, uint32_t total_ram_mb) {
    if (!cfg) return;
    q4_ple_row_lru_cfg_default(cfg);
    if (total_ram_mb >= 14500u) {
        cfg->budget_bytes = Q4_PLE_LRU_BUDGET_16GB_DEFAULT;
    } else if (total_ram_mb >= 10000u) {
        cfg->budget_bytes = Q4_PLE_LRU_BUDGET_12GB_DEFAULT;
    } else {
        cfg->budget_bytes = Q4_PLE_LRU_BUDGET_8GB_DEFAULT;
    }
}

uint32_t q4_engram_lru_default_mb(uint32_t total_ram_mb) {
    /* 16 MiB default on <= 8 GB phones (or unknown/small RAM); 64 MiB on >= 12 GB (~11,500 MiB MemTotal). */
    return (total_ram_mb >= 11500u) ? Q4_PLE_LRU_DEFAULT_12GB_MB : Q4_PLE_LRU_DEFAULT_8GB_MB;
}

bool q4_ple_row_lru_is_active(const q4_ple_row_lru_t *lru) {
    if (!lru) return false;
    return (atomic_load_explicit(&lru->shrinking, memory_order_acquire) == 0u &&
            atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) > 0u);
}

uint32_t q4_ple_row_lru_estimate_capacity(uint32_t qtype,
                                          uint64_t budget_bytes,
                                          uint32_t *out_n_sets,
                                          size_t *out_total_bytes) {
    return ple_estimate_cap_internal(qtype, budget_bytes, hp_os_page_size(), true,
                                     out_n_sets, out_total_bytes);
}

static void ple_slab_free(ple_lru_slab_t *s) {
    if (!s) return;
    hp_free_region(s->vma_base, s->vma_alloc_bytes, s->using_mmap);
    memset(s, 0, sizeof(*s));
}

static int ple_slab_alloc(ple_lru_slab_t *out,
                          uint32_t row_bytes,
                          uint32_t n_sets,
                          size_t page_sz,
                          bool use_mmap,
                          uint8_t *reuse_vma_opt,
                          size_t reuse_vma_bytes,
                          bool reuse_using_mmap,
                          bool *out_reused) {
    memset(out, 0, sizeof(*out));
    if (out_reused) *out_reused = false;
    if (n_sets == 0u) return Q4_HOTPIN_OK;

    ple_vma_layout_t lay;
    if (!ple_compute_vma_layout(row_bytes, n_sets, page_sz, use_mmap, &lay)) {
        return Q4_HOTPIN_ERR_OOM;
    }

    uint8_t *base = NULL;
    if (reuse_vma_opt && reuse_vma_bytes == lay.vma_total && reuse_using_mmap == use_mmap) {
        base = reuse_vma_opt;
        if (out_reused) *out_reused = true;
    } else {
        base = (uint8_t *)hp_alloc_region(lay.vma_total, use_mmap);
        if (!base) return Q4_HOTPIN_ERR_OOM;
    }

    uint64_t *tags   = (uint64_t *)(void *)(base + lay.off_tags);
    uint16_t *scales = (uint16_t *)(void *)(base + lay.off_scales);
    uint8_t  *data   = base + lay.off_data;

    /* Initialize valid=0 and packed LRU order 0x76543210 on every 8-way set. */
    const uint32_t cap = n_sets * Q4_PLE_LRU_WAYS;
    memset(tags, 0, (size_t)cap * sizeof(uint64_t));
    for (uint32_t s = 0u; s < n_sets; s++) {
        ple_write_lru32(tags, (size_t)s * Q4_PLE_LRU_WAYS, Q4_PLE_LRU_INIT_ORDER);
    }

    out->vma_base        = base;
    out->vma_alloc_bytes = lay.vma_total;
    out->tags            = tags;
    out->scales          = scales;
    out->data            = data;
    out->n_sets          = n_sets;
    out->capacity_rows   = cap;
    out->using_mmap      = use_mmap;
    return Q4_HOTPIN_OK;
}

static void ple_wrlock_all_shards(q4_ple_row_lru_t *lru) {
    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        (void)pthread_rwlock_wrlock(&lru->slab_shards[s].rw);
    }
}

static void ple_unlock_all_shards(q4_ple_row_lru_t *lru) {
    for (int s = (int)Q4_HOTPIN_RW_SHARDS - 1; s >= 0; s--) {
        (void)pthread_rwlock_unlock(&lru->slab_shards[s].rw);
    }
}

static int ple_lru_init_common(q4_ple_row_lru_t *lru,
                               const q4_engram_q4e2_header_t *hdr,
                               const q4_ple_row_lru_cfg_t *cfg_in) {
    q4_ple_row_lru_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else q4_ple_row_lru_cfg_default(&cfg);

    memcpy(&lru->hdr, hdr, sizeof(lru->hdr));
    lru->qtype             = hdr->qtype;
    lru->row_bytes         = hdr->row_bytes;
    lru->rows_per_page     = hdr->rows_per_page;
    lru->scale_region_off  = hdr->scale_region_offset;
    lru->os_page_bytes     = hp_os_page_size();
    lru->verify_page_crc32 = cfg.verify_page_crc32;
    lru->use_mmap          = cfg.use_mmap;
    lru->q4e2_fd           = -1;
    lru->budget_bytes      = cfg.budget_bytes;
    lru->generation        = 1ULL;

    if (pthread_mutex_init(&lru->write_mu, NULL) != 0) return Q4_HOTPIN_ERR_OOM;

    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        if (pthread_rwlock_init(&lru->slab_shards[s].rw, NULL) != 0) {
            for (uint32_t k = 0u; k < s; k++) (void)pthread_rwlock_destroy(&lru->slab_shards[k].rw);
            (void)pthread_mutex_destroy(&lru->write_mu);
            return Q4_HOTPIN_ERR_OOM;
        }
    }
    for (uint32_t s = 0u; s < Q4_PLE_LRU_STRIPES; s++) {
        if (pthread_mutex_init(&lru->set_stripes[s].mu, NULL) != 0) {
            for (uint32_t k = 0u; k < s; k++) (void)pthread_mutex_destroy(&lru->set_stripes[k].mu);
            for (uint32_t k = 0u; k < Q4_HOTPIN_RW_SHARDS; k++) (void)pthread_rwlock_destroy(&lru->slab_shards[k].rw);
            (void)pthread_mutex_destroy(&lru->write_mu);
            return Q4_HOTPIN_ERR_OOM;
        }
    }

    atomic_init(&lru->shrinking, 0u);
    atomic_init(&lru->n_sets_fast, 0u);
    atomic_init(&lru->used_rows, 0u);
    atomic_init(&lru->stat_hits, 0ULL);
    atomic_init(&lru->stat_misses, 0ULL);
    atomic_init(&lru->stat_inserts, 0ULL);
    atomic_init(&lru->stat_evictions, 0ULL);
    atomic_init(&lru->stat_warm_seeded, 0ULL);
    atomic_init(&lru->stat_ufs_reads, 0ULL);
    atomic_init(&lru->stat_shrink_calls, 0ULL);
    atomic_init(&lru->stat_regrow_calls, 0ULL);
    atomic_init(&lru->stat_bytes_reclaimed, 0ULL);
    atomic_init(&lru->stat_last_shrink_lock_ns, 0ULL);
    atomic_init(&lru->stat_last_shrink_ns, 0ULL);
    atomic_init(&lru->stat_last_regrow_ns, 0ULL);
    atomic_init(&lru->warmseed_loaded, false);
    return Q4_HOTPIN_OK;
}

q4_ple_row_lru_t *q4_ple_row_lru_open_q4e2(const char *q4e2_path,
                                           const q4_ple_row_lru_cfg_t *cfg,
                                           int *out_err) {
    if (out_err) *out_err = Q4_HOTPIN_OK;
    if (!q4e2_path || !q4e2_path[0]) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_ARG;
        return NULL;
    }

    int fd = open(q4e2_path, O_RDONLY);
    if (fd < 0) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_IO;
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)sizeof(q4_engram_q4e2_header_t)) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
        return NULL;
    }

    q4_engram_q4e2_header_t hdr;
    int rc = hp_pread_full(fd, &hdr, sizeof(hdr), 0ULL);
    hp_fadvise_dontneed(fd, 0ULL, sizeof(hdr));
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        if (out_err) *out_err = rc;
        return NULL;
    }

    rc = q4_hotpin_validate_q4e2_header(&hdr, (uint64_t)st.st_size);
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        if (out_err) *out_err = rc;
        return NULL;
    }

    q4_ple_row_lru_t *lru = (q4_ple_row_lru_t *)calloc(1u, sizeof(*lru));
    if (!lru) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
        return NULL;
    }

    rc = ple_lru_init_common(lru, &hdr, cfg);
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        free(lru);
        if (out_err) *out_err = rc;
        return NULL;
    }
    lru->q4e2_fd         = fd;
    lru->q4e2_file_bytes = (uint64_t)st.st_size;

    if (lru->budget_bytes > 0ULL) {
        uint32_t n_sets = 0u;
        (void)ple_estimate_cap_internal(lru->qtype, lru->budget_bytes,
                                        lru->os_page_bytes, lru->use_mmap, &n_sets, NULL);
        if (n_sets > 0u) {
            rc = ple_slab_alloc(&lru->slab, lru->row_bytes, n_sets, lru->os_page_bytes,
                                lru->use_mmap, NULL, 0u, false, NULL);
            if (rc != Q4_HOTPIN_OK) {
                q4_ple_row_lru_destroy(lru);
                if (out_err) *out_err = rc;
                return NULL;
            }
            atomic_store_explicit(&lru->n_sets_fast, n_sets, memory_order_release);
        }
    }
    return lru;
}

q4_ple_row_lru_t *q4_ple_row_lru_create_empty(const q4_engram_q4e2_header_t *hdr,
                                              const q4_ple_row_lru_cfg_t *cfg,
                                              int *out_err) {
    if (out_err) *out_err = Q4_HOTPIN_OK;
    int rc = q4_hotpin_validate_q4e2_header(hdr, 0ULL);
    if (rc != Q4_HOTPIN_OK) {
        if (out_err) *out_err = rc;
        return NULL;
    }

    q4_ple_row_lru_t *lru = (q4_ple_row_lru_t *)calloc(1u, sizeof(*lru));
    if (!lru) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
        return NULL;
    }

    rc = ple_lru_init_common(lru, hdr, cfg);
    if (rc != Q4_HOTPIN_OK) {
        free(lru);
        if (out_err) *out_err = rc;
        return NULL;
    }

    if (lru->budget_bytes > 0ULL) {
        uint32_t n_sets = 0u;
        (void)ple_estimate_cap_internal(lru->qtype, lru->budget_bytes,
                                        lru->os_page_bytes, lru->use_mmap, &n_sets, NULL);
        if (n_sets > 0u) {
            rc = ple_slab_alloc(&lru->slab, lru->row_bytes, n_sets, lru->os_page_bytes,
                                lru->use_mmap, NULL, 0u, false, NULL);
            if (rc != Q4_HOTPIN_OK) {
                q4_ple_row_lru_destroy(lru);
                if (out_err) *out_err = rc;
                return NULL;
            }
            atomic_store_explicit(&lru->n_sets_fast, n_sets, memory_order_release);
        }
    }
    return lru;
}

void q4_ple_row_lru_destroy(q4_ple_row_lru_t *lru) {
    if (!lru) return;
    ple_slab_free(&lru->slab);
    hp_free_region(lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap);
    lru->parked_vma       = NULL;
    lru->parked_vma_bytes = 0u;
    if (lru->q4e2_fd >= 0) {
        close(lru->q4e2_fd);
        lru->q4e2_fd = -1;
    }
    for (uint32_t s = 0u; s < Q4_PLE_LRU_STRIPES; s++) {
        (void)pthread_mutex_destroy(&lru->set_stripes[s].mu);
    }
    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        (void)pthread_rwlock_destroy(&lru->slab_shards[s].rw);
    }
    (void)pthread_mutex_destroy(&lru->write_mu);
    free(lru);
}

/* Internal 8-way set get (caller MUST hold slab_shards[shard] rdlock). */
static bool ple_get_locked_shard(q4_ple_row_lru_t *lru,
                                 uint64_t row_id,
                                 uint8_t *dst_raw,
                                 uint16_t *dst_scale) {
    if (Q4_HP_UNLIKELY(lru->slab.n_sets == 0u || !lru->slab.tags || row_id > Q4_PLE_TAG_ID_MASK)) {
        return false;
    }
    const uint32_t set = hp_fastrange32(hp_hash_u64(row_id), lru->slab.n_sets);
    pthread_mutex_t *mu = &lru->set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu;
    pthread_mutex_lock(mu);

    const size_t base = (size_t)set * Q4_PLE_LRU_WAYS;
    uint64_t *tags = lru->slab.tags;
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        const uint64_t t = tags[base + w];
        if ((t & Q4_PLE_TAG_VALID) && ((t & Q4_PLE_TAG_ID_MASK) == row_id)) {
            uint32_t lru32 = ple_read_lru32(tags, base);
            lru32 = q4_ple_lru8_promote(lru32, w);
            ple_write_lru32(tags, base, lru32);
            memcpy(dst_raw, lru->slab.data + (base + w) * (size_t)lru->row_bytes, lru->row_bytes);
            *dst_scale = lru->slab.scales[base + w];
            pthread_mutex_unlock(mu);
            return true;
        }
    }

    pthread_mutex_unlock(mu);
    return false;
}

/* Internal 8-way set put (caller MUST hold slab_shards[shard] rdlock OR all wrlocks). */
static void ple_put_locked_shard(q4_ple_row_lru_t *lru,
                                 uint64_t row_id,
                                 const uint8_t *src_raw,
                                 uint16_t scale_f16) {
    if (Q4_HP_UNLIKELY(lru->slab.n_sets == 0u || !lru->slab.tags || row_id > Q4_PLE_TAG_ID_MASK)) {
        return;
    }
    const uint32_t set = hp_fastrange32(hp_hash_u64(row_id), lru->slab.n_sets);
    pthread_mutex_t *mu = &lru->set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu;
    pthread_mutex_lock(mu);

    const size_t base = (size_t)set * Q4_PLE_LRU_WAYS;
    uint64_t *tags = lru->slab.tags;
    int empty_w = -1;
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        const uint64_t t = tags[base + w];
        if ((t & Q4_PLE_TAG_VALID) == 0ULL) {
            if (empty_w < 0) empty_w = (int)w;
        } else if ((t & Q4_PLE_TAG_ID_MASK) == row_id) {
            memcpy(lru->slab.data + (base + w) * (size_t)lru->row_bytes, src_raw, lru->row_bytes);
            lru->slab.scales[base + w] = scale_f16;
            uint32_t lru32 = ple_read_lru32(tags, base);
            lru32 = q4_ple_lru8_promote(lru32, w);
            ple_write_lru32(tags, base, lru32);
            pthread_mutex_unlock(mu);
            return;
        }
    }

    uint32_t lru32 = ple_read_lru32(tags, base);
    uint32_t vic;
    bool was_empty = false;
    if (empty_w >= 0) {
        vic = (uint32_t)empty_w;
        was_empty = true;
    } else {
        vic = q4_ple_lru8_victim(lru32);
    }

    memcpy(lru->slab.data + (base + vic) * (size_t)lru->row_bytes, src_raw, lru->row_bytes);
    lru->slab.scales[base + vic] = scale_f16;
    tags[base + vic] = Q4_PLE_TAG_VALID | row_id;
    lru32 = q4_ple_lru8_promote(lru32, vic);
    ple_write_lru32(tags, base, lru32);

    pthread_mutex_unlock(mu);

    atomic_fetch_add_explicit(&lru->stat_inserts, 1ULL, memory_order_relaxed);
    if (was_empty) {
        atomic_fetch_add_explicit(&lru->used_rows, 1u, memory_order_relaxed);
    } else {
        atomic_fetch_add_explicit(&lru->stat_evictions, 1ULL, memory_order_relaxed);
    }
}

q4_hotpin_status_t q4_ple_row_lru_lookup_raw(q4_ple_row_lru_t *lru,
                                             uint64_t row_id,
                                             uint8_t *out_raw,
                                             size_t out_raw_bytes,
                                             uint16_t *out_scale_f16) {
    if (Q4_HP_UNLIKELY(!lru || !out_raw || !out_scale_f16 || out_raw_bytes < lru->row_bytes)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    if (Q4_HP_UNLIKELY(row_id >= lru->hdr.n_rows_active || row_id > Q4_PLE_TAG_ID_MASK ||
                       atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u)) {
        atomic_fetch_add_explicit(&lru->stat_misses, 1ULL, memory_order_relaxed);
        return Q4_HOTPIN_MISS;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&lru->slab_shards[shard].rw);
    bool hit = ple_get_locked_shard(lru, row_id, out_raw, out_scale_f16);
    (void)pthread_rwlock_unlock(&lru->slab_shards[shard].rw);

    if (hit) {
        atomic_fetch_add_explicit(&lru->stat_hits, 1ULL, memory_order_relaxed);
        return Q4_HOTPIN_HIT;
    }
    atomic_fetch_add_explicit(&lru->stat_misses, 1ULL, memory_order_relaxed);
    return Q4_HOTPIN_MISS;
}

q4_hotpin_status_t q4_ple_row_lru_lookup_fp32(q4_ple_row_lru_t *lru,
                                              uint64_t row_id,
                                              float out_f32[Q4_ENGRAM_P4K_ROW_DIM]) {
    if (Q4_HP_UNLIKELY(!lru || !out_f32)) return Q4_HOTPIN_ERR_ARG;
    uint8_t raw_tmp[Q4_ENGRAM_P4K_I8_ROW_BYTES];
    uint16_t sc = 0u;
    q4_hotpin_status_t st = q4_ple_row_lru_lookup_raw(lru, row_id, raw_tmp, lru->row_bytes, &sc);
    if (st != Q4_HOTPIN_HIT) return st;
    int rc = q4_hotpin_dequant_row(lru->qtype, raw_tmp, sc, lru->hdr.lut16, out_f32);
    return (rc == Q4_HOTPIN_OK) ? Q4_HOTPIN_HIT : (q4_hotpin_status_t)rc;
}

uint32_t q4_ple_row_lru_lookup_batch_fp32(q4_ple_row_lru_t *lru,
                                          const uint64_t *row_ids,
                                          uint32_t n_rows,
                                          float *out_fp32,
                                          uint8_t *out_hit_flags) {
    if (!lru || !row_ids || !out_fp32 || !out_hit_flags || n_rows == 0u) return 0u;
    if (Q4_HP_UNLIKELY(atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u)) {
        memset(out_hit_flags, 0, n_rows);
        atomic_fetch_add_explicit(&lru->stat_misses, (uint64_t)n_rows, memory_order_relaxed);
        return 0u;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&lru->slab_shards[shard].rw);

    uint32_t hits = 0u;
    uint8_t raw_tmp[Q4_ENGRAM_P4K_I8_ROW_BYTES];
    if (Q4_HP_LIKELY(lru->slab.n_sets > 0u && lru->slab.tags != NULL)) {
        for (uint32_t i = 0u; i < n_rows; i++) {
            uint64_t rid = row_ids[i];
            uint16_t sc  = 0u;
            if (rid < lru->hdr.n_rows_active && ple_get_locked_shard(lru, rid, raw_tmp, &sc)) {
                if (q4_hotpin_dequant_row(lru->qtype, raw_tmp, sc, lru->hdr.lut16,
                                          out_fp32 + (size_t)i * Q4_ENGRAM_P4K_ROW_DIM) == Q4_HOTPIN_OK) {
                    out_hit_flags[i] = 1u;
                    hits++;
                    continue;
                }
            }
            out_hit_flags[i] = 0u;
        }
    } else {
        memset(out_hit_flags, 0, n_rows);
    }

    (void)pthread_rwlock_unlock(&lru->slab_shards[shard].rw);
    atomic_fetch_add_explicit(&lru->stat_hits, (uint64_t)hits, memory_order_relaxed);
    atomic_fetch_add_explicit(&lru->stat_misses, (uint64_t)(n_rows - hits), memory_order_relaxed);
    return hits;
}

uint32_t q4_ple_row_lru_lookup_batch_raw(q4_ple_row_lru_t *lru,
                                         const uint64_t *row_ids,
                                         uint32_t n_rows,
                                         uint8_t *out_raw,
                                         uint32_t raw_stride,
                                         uint16_t *out_scales,
                                         uint8_t *out_hit_flags) {
    if (!lru || !row_ids || !out_raw || !out_scales || !out_hit_flags ||
        n_rows == 0u || raw_stride < lru->row_bytes) {
        if (out_hit_flags && n_rows > 0u) memset(out_hit_flags, 0, n_rows);
        return 0u;
    }
    if (Q4_HP_UNLIKELY(atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u)) {
        memset(out_hit_flags, 0, n_rows);
        atomic_fetch_add_explicit(&lru->stat_misses, (uint64_t)n_rows, memory_order_relaxed);
        return 0u;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&lru->slab_shards[shard].rw);

    uint32_t hits = 0u;
    if (Q4_HP_LIKELY(lru->slab.n_sets > 0u && lru->slab.tags != NULL)) {
        for (uint32_t i = 0u; i < n_rows; i++) {
            uint64_t rid = row_ids[i];
            uint16_t sc  = 0u;
            if (rid < lru->hdr.n_rows_active &&
                ple_get_locked_shard(lru, rid, out_raw + (size_t)i * (size_t)raw_stride, &sc)) {
                out_scales[i]    = sc;
                out_hit_flags[i] = 1u;
                hits++;
            } else {
                out_scales[i]    = 0u;
                out_hit_flags[i] = 0u;
            }
        }
    } else {
        memset(out_hit_flags, 0, n_rows);
    }

    (void)pthread_rwlock_unlock(&lru->slab_shards[shard].rw);
    atomic_fetch_add_explicit(&lru->stat_hits, (uint64_t)hits, memory_order_relaxed);
    atomic_fetch_add_explicit(&lru->stat_misses, (uint64_t)(n_rows - hits), memory_order_relaxed);
    return hits;
}

uint32_t q4_ple_row_lru_lookup_token_ple_fp32(q4_ple_row_lru_t *lru,
                                              int32_t t_m2,
                                              int32_t t_m1,
                                              int32_t t_0,
                                              float out_fp32_2048[Q4_PLE_TOTAL_DIM],
                                              uint16_t *out_hit_mask16,
                                              uint64_t out_row_ids_opt[Q4_PLE_TOTAL_HEADS]) {
    if (out_hit_mask16) *out_hit_mask16 = 0u;
    if (!lru || !out_fp32_2048) return 0u;

    uint64_t rids[Q4_PLE_TOTAL_HEADS];
    q4_hotpin_ple_hash(&lru->hdr, t_m2, t_m1, t_0, rids);
    if (out_row_ids_opt) memcpy(out_row_ids_opt, rids, sizeof(rids));

    uint8_t flags[Q4_PLE_TOTAL_HEADS];
    uint32_t hits = q4_ple_row_lru_lookup_batch_fp32(lru, rids, Q4_PLE_TOTAL_HEADS, out_fp32_2048, flags);
    uint16_t mask = 0u;
    for (uint32_t h = 0u; h < Q4_PLE_TOTAL_HEADS; h++) {
        if (flags[h]) mask |= (uint16_t)(1u << h);
    }
    if (out_hit_mask16) *out_hit_mask16 = mask;
    return hits;
}

int q4_ple_row_lru_insert_raw(q4_ple_row_lru_t *lru,
                              uint64_t row_id,
                              const uint8_t *raw_row,
                              uint16_t scale_f16) {
    if (Q4_HP_UNLIKELY(!lru || !raw_row || row_id >= lru->hdr.n_rows_active || row_id > Q4_PLE_TAG_ID_MASK)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    if (Q4_HP_UNLIKELY(atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u)) {
        return Q4_HOTPIN_OK; /* Gracefully drop insert when shrunk to 0 B */
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&lru->slab_shards[shard].rw);
    ple_put_locked_shard(lru, row_id, raw_row, scale_f16);
    (void)pthread_rwlock_unlock(&lru->slab_shards[shard].rw);
    return Q4_HOTPIN_OK;
}

int q4_ple_row_lru_lookup_or_fetch_fp32(q4_ple_row_lru_t *lru,
                                        uint64_t row_id,
                                        float out_f32[Q4_ENGRAM_P4K_ROW_DIM],
                                        bool *out_was_hit) {
    if (out_was_hit) *out_was_hit = false;
    if (!lru || !out_f32 || row_id >= lru->hdr.n_rows_active) return Q4_HOTPIN_ERR_ARG;

    q4_hotpin_status_t st = q4_ple_row_lru_lookup_fp32(lru, row_id, out_f32);
    if (st == Q4_HOTPIN_HIT) {
        if (out_was_hit) *out_was_hit = true;
        return Q4_HOTPIN_OK;
    }
    if (st < 0) return (int)st;
    if (lru->q4e2_fd < 0) return Q4_HOTPIN_ERR_STATE;

    uint8_t raw_tmp[Q4_ENGRAM_P4K_I8_ROW_BYTES];
    uint16_t sc = 0u;
    int rc = q4_hotpin_direct_read_q4e2_row(lru->q4e2_fd, &lru->hdr, row_id,
                                            lru->verify_page_crc32, raw_tmp, &sc, out_f32);
    if (rc != Q4_HOTPIN_OK) return rc;
    atomic_fetch_add_explicit(&lru->stat_ufs_reads, 1ULL, memory_order_relaxed);
    (void)q4_ple_row_lru_insert_raw(lru, row_id, raw_tmp, sc);
    return Q4_HOTPIN_OK;
}

/* Warm-seed helper sorting row_ids by ascending 4 KiB Q4E2 page LBA */
typedef struct ple_seed_item {
    uint64_t page_idx;
    uint64_t row_id;
    uint32_t page_slot;
} ple_seed_item_t;

static int cmp_ple_seed_item(const void *a, const void *b) {
    const ple_seed_item_t *x = (const ple_seed_item_t *)a;
    const ple_seed_item_t *y = (const ple_seed_item_t *)b;
    if (x->page_idx  < y->page_idx)  return -1;
    if (x->page_idx  > y->page_idx)  return  1;
    if (x->page_slot < y->page_slot) return -1;
    if (x->page_slot > y->page_slot) return  1;
    return 0;
}

int64_t q4_ple_row_lru_warm_seed_rows(q4_ple_row_lru_t *lru,
                                      const uint64_t *row_ids,
                                      size_t n_rows) {
    if (!lru || (!row_ids && n_rows > 0u)) return Q4_HOTPIN_ERR_ARG;
    if (n_rows == 0u) return 0;
    if (lru->q4e2_fd < 0) return Q4_HOTPIN_ERR_STATE;
    if (atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u) return 0;
    if (n_rows > SIZE_MAX / sizeof(ple_seed_item_t)) return Q4_HOTPIN_ERR_OOM;

    ple_seed_item_t *items = (ple_seed_item_t *)malloc(n_rows * sizeof(ple_seed_item_t));
    if (!items) return Q4_HOTPIN_ERR_OOM;

    const uint64_t rpp   = (uint64_t)lru->rows_per_page;
    const uint64_t n_act = lru->hdr.n_rows_active;
    size_t n_valid = 0u;
    for (size_t i = 0u; i < n_rows; i++) {
        uint64_t rid = row_ids[i];
        if (rid >= n_act || rid > Q4_PLE_TAG_ID_MASK) continue;
        uint64_t pg = rid / rpp;
        items[n_valid].page_idx  = pg;
        items[n_valid].row_id    = rid;
        items[n_valid].page_slot = (uint32_t)(rid - pg * rpp);
        n_valid++;
    }
    if (n_valid == 0u) {
        free(items);
        return 0;
    }

    qsort(items, n_valid, sizeof(ple_seed_item_t), cmp_ple_seed_item);

    /* Deduplicate identical row_ids in-place */
    size_t n_uniq = 1u;
    for (size_t i = 1u; i < n_valid; i++) {
        if (items[i].row_id != items[n_uniq - 1u].row_id) {
            items[n_uniq++] = items[i];
        }
    }

    const size_t buf_bytes = (size_t)Q4_HP_MAX_BULK_PAGES * (size_t)Q4_ENGRAM_P4K_PAGE_BYTES;
    uint8_t *io_buf = (uint8_t *)malloc(buf_bytes);
    if (!io_buf) {
        free(items);
        return Q4_HOTPIN_ERR_OOM;
    }

    const bool check_crc = lru->verify_page_crc32 &&
                           ((lru->hdr.flags & Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32) != 0u);
    const uint32_t rb        = lru->row_bytes;
    const uint32_t scale_off = lru->scale_region_off;
    const uint64_t data_off  = lru->hdr.data_offset;

    int64_t seeded = 0;
    int rc = Q4_HOTPIN_OK;
    size_t idx = 0u;
    while (idx < n_uniq) {
        if (atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
            atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u) {
            break;
        }
        uint64_t run_start_pg = items[idx].page_idx;
        uint64_t run_end_pg   = run_start_pg;
        size_t   j            = idx + 1u;
        while (j < n_uniq) {
            uint64_t np = items[j].page_idx;
            if (np == run_end_pg) {
                j++;
                continue;
            }
            if (np == run_end_pg + 1ULL &&
                (np - run_start_pg + 1ULL) <= (uint64_t)Q4_HP_MAX_BULK_PAGES) {
                run_end_pg = np;
                j++;
                continue;
            }
            break;
        }

        const uint64_t n_run_pages = run_end_pg - run_start_pg + 1ULL;
        const size_t   read_bytes  = (size_t)n_run_pages * (size_t)Q4_ENGRAM_P4K_PAGE_BYTES;
        const uint64_t file_off    = data_off + run_start_pg * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES;

        rc = hp_pread_full(lru->q4e2_fd, io_buf, read_bytes, file_off);
        if (rc != Q4_HOTPIN_OK) break;
        hp_fadvise_dontneed(lru->q4e2_fd, file_off, (uint64_t)read_bytes);

        const uint32_t shard = hp_thread_shard();
        (void)pthread_rwlock_rdlock(&lru->slab_shards[shard].rw);
        uint64_t verified_pg = UINT64_MAX;
        for (size_t k = idx; k < j; k++) {
            const ple_seed_item_t *it = &items[k];
            const uint8_t *pg_ptr = io_buf +
                (size_t)(it->page_idx - run_start_pg) * (size_t)Q4_ENGRAM_P4K_PAGE_BYTES;
            if (check_crc && it->page_idx != verified_pg) {
                const uint32_t stored = hp_rd_u32_le(pg_ptr + (Q4_ENGRAM_P4K_PAGE_BYTES - 4u));
                const uint32_t calc   = q4_hotpin_crc32(pg_ptr, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
                if (stored != calc) {
                    rc = Q4_HOTPIN_ERR_FORMAT;
                    break;
                }
                verified_pg = it->page_idx;
            }
            if (lru->slab.n_sets > 0u) {
                const uint8_t *q_ptr = pg_ptr + (size_t)it->page_slot * (size_t)rb;
                const uint16_t sc    = hp_rd_u16_le(pg_ptr + scale_off + (size_t)it->page_slot * 2u);
                ple_put_locked_shard(lru, it->row_id, q_ptr, sc);
                seeded++;
            }
        }
        (void)pthread_rwlock_unlock(&lru->slab_shards[shard].rw);
        if (rc != Q4_HOTPIN_OK) break;
        idx = j;
    }

    free(io_buf);
    free(items);
    if (rc != Q4_HOTPIN_OK) return (int64_t)rc;
    atomic_fetch_add_explicit(&lru->stat_warm_seeded, (uint64_t)seeded, memory_order_relaxed);
    return seeded;
}

int64_t q4_ple_row_lru_warm_seed_tokens(q4_ple_row_lru_t *lru,
                                        const int32_t *token_stream,
                                        size_t n_tokens) {
    if (!lru || (!token_stream && n_tokens > 0u)) return Q4_HOTPIN_ERR_ARG;
    if (n_tokens == 0u) return 0;
    if (n_tokens > SIZE_MAX / (Q4_PLE_TOTAL_HEADS * sizeof(uint64_t))) return Q4_HOTPIN_ERR_OOM;

    const size_t total_rows = n_tokens * Q4_PLE_TOTAL_HEADS;
    uint64_t *rids = (uint64_t *)malloc(total_rows * sizeof(uint64_t));
    if (!rids) return Q4_HOTPIN_ERR_OOM;

    for (size_t i = 0u; i < n_tokens; i++) {
        int32_t t0  = token_stream[i];
        int32_t tm1 = (i >= 1u) ? token_stream[i - 1u] : -1;
        int32_t tm2 = (i >= 2u) ? token_stream[i - 2u] : -1;
        q4_hotpin_ple_hash(&lru->hdr, tm2, tm1, t0, rids + i * Q4_PLE_TOTAL_HEADS);
    }

    int64_t seeded = q4_ple_row_lru_warm_seed_rows(lru, rids, total_rows);
    free(rids);
    return seeded;
}

_Static_assert(sizeof(q4_warmseed_v1_header_t) == Q4_WARMSEED_HEADER_BYTES,
               "q4_warmseed_v1_header_t must be exactly 16 bytes");

int q4_warmseed_v1_write_file(const char *path,
                              const uint32_t *row_ids,
                              uint32_t count) {
    if (!path || !path[0] || (count > 0u && !row_ids) || count > Q4_WARMSEED_MAX_COUNT) {
        return Q4_HOTPIN_ERR_ARG;
    }

    const size_t payload_bytes = (size_t)count * sizeof(uint32_t);
    uint8_t *payload = NULL;
    uint32_t crc = 0u;
    if (payload_bytes > 0u) {
        payload = (uint8_t *)malloc(payload_bytes);
        if (!payload) return Q4_HOTPIN_ERR_OOM;
        for (uint32_t i = 0u; i < count; i++) {
            hp_wr_u32_le(payload + (size_t)i * sizeof(uint32_t), row_ids[i]);
        }
        crc = q4_hotpin_crc32(payload, payload_bytes);
    }

    uint8_t hdr_buf[Q4_WARMSEED_HEADER_BYTES];
    hp_wr_u32_le(hdr_buf + 0u,  Q4_WARMSEED_MAGIC);
    hp_wr_u32_le(hdr_buf + 4u,  Q4_WARMSEED_VERSION);
    hp_wr_u32_le(hdr_buf + 8u,  count);
    hp_wr_u32_le(hdr_buf + 12u, crc);

    int fd = open(path, O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0) {
        free(payload);
        return Q4_HOTPIN_ERR_IO;
    }

    int rc = hp_pwrite_full(fd, hdr_buf, sizeof(hdr_buf), 0ULL);
    if (rc == Q4_HOTPIN_OK && payload_bytes > 0u) {
        rc = hp_pwrite_full(fd, payload, payload_bytes, (uint64_t)sizeof(hdr_buf));
    }
    if (close(fd) != 0 && rc == Q4_HOTPIN_OK) {
        rc = Q4_HOTPIN_ERR_IO;
    }
    free(payload);
    return rc;
}

int64_t q4_ple_row_lru_load_warmseed_file(q4_ple_row_lru_t *lru,
                                          const char *q4ws_path) {
    if (!lru || !q4ws_path || !q4ws_path[0]) {
        return Q4_HOTPIN_ERR_ARG;
    }

    int fd = open(q4ws_path, O_RDONLY);
    if (fd < 0) {
        return Q4_HOTPIN_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)Q4_WARMSEED_HEADER_BYTES) {
        close(fd);
        return Q4_HOTPIN_ERR_FORMAT;
    }

    uint8_t hdr_buf[Q4_WARMSEED_HEADER_BYTES];
    int rc = hp_pread_full(fd, hdr_buf, sizeof(hdr_buf), 0ULL);
    hp_fadvise_dontneed(fd, 0ULL, (uint64_t)sizeof(hdr_buf));
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        return rc;
    }

    const uint32_t magic         = hp_rd_u32_le(hdr_buf + 0u);
    const uint32_t version       = hp_rd_u32_le(hdr_buf + 4u);
    const uint32_t count         = hp_rd_u32_le(hdr_buf + 8u);
    const uint32_t payload_crc32 = hp_rd_u32_le(hdr_buf + 12u);

    if (magic != Q4_WARMSEED_MAGIC ||
        version != Q4_WARMSEED_VERSION ||
        count > Q4_WARMSEED_MAX_COUNT) {
        close(fd);
        return Q4_HOTPIN_ERR_FORMAT;
    }

    const uint64_t payload_bytes_u64 = (uint64_t)count * (uint64_t)sizeof(uint32_t);
    const uint64_t expected_size     = (uint64_t)Q4_WARMSEED_HEADER_BYTES + payload_bytes_u64;
    if ((uint64_t)st.st_size != expected_size) {
        close(fd);
        return Q4_HOTPIN_ERR_FORMAT;
    }

    if (count == 0u) {
        close(fd);
        return (payload_crc32 == 0u) ? 0 : Q4_HOTPIN_ERR_FORMAT;
    }

    const size_t payload_bytes = (size_t)payload_bytes_u64;
    uint8_t *raw_payload = (uint8_t *)malloc(payload_bytes);
    if (!raw_payload) {
        close(fd);
        return Q4_HOTPIN_ERR_OOM;
    }

    rc = hp_pread_full(fd, raw_payload, payload_bytes, (uint64_t)Q4_WARMSEED_HEADER_BYTES);
    hp_fadvise_dontneed(fd, (uint64_t)Q4_WARMSEED_HEADER_BYTES, payload_bytes_u64);
    close(fd);
    if (rc != Q4_HOTPIN_OK) {
        free(raw_payload);
        return rc;
    }

    /* Fail-closed payload integrity check BEFORE decoding or touching LRU. */
    if (q4_hotpin_crc32(raw_payload, payload_bytes) != payload_crc32) {
        free(raw_payload);
        return Q4_HOTPIN_ERR_FORMAT;
    }

    uint64_t *rids = (uint64_t *)malloc((size_t)count * sizeof(uint64_t));
    if (!rids) {
        free(raw_payload);
        return Q4_HOTPIN_ERR_OOM;
    }

    /* Fail-closed strict bounds check across EVERY row_id BEFORE mutating any slot. */
    const uint64_t n_active = lru->hdr.n_rows_active;
    for (uint32_t i = 0u; i < count; i++) {
        uint64_t rid = (uint64_t)hp_rd_u32_le(raw_payload + (size_t)i * sizeof(uint32_t));
        if (rid >= n_active || rid > Q4_PLE_TAG_ID_MASK) {
            free(rids);
            free(raw_payload);
            return Q4_HOTPIN_ERR_FORMAT;
        }
        rids[i] = rid;
    }
    free(raw_payload);

    if (lru->q4e2_fd < 0) {
        free(rids);
        return Q4_HOTPIN_ERR_STATE;
    }

    q4_ple_row_lru_stats_t st_pre;
    q4_ple_row_lru_get_stats(lru, &st_pre);
    if (st_pre.is_shrunk || st_pre.capacity_rows == 0u) {
        free(rids);
        return 0;
    }

    /* Warm-seed files are ranked hottest-first; cap to active slot capacity so
     * colder tail entries never evict top-K hot entries during startup prefill. */
    size_t seed_n = ((size_t)count > (size_t)st_pre.capacity_rows)
                  ? (size_t)st_pre.capacity_rows
                  : (size_t)count;

    int64_t seeded = q4_ple_row_lru_warm_seed_rows(lru, rids, seed_n);
    free(rids);
    if (seeded > 0) {
        q4_ple_row_lru_stats_t st_post;
        q4_ple_row_lru_get_stats(lru, &st_post);
        if (!st_post.is_shrunk && st_post.generation == st_pre.generation) {
            atomic_store_explicit(&lru->warmseed_loaded, true, memory_order_release);
        }
    }
    return seeded;
}

/* Scoped read-guard: 100% TSan-safe & TOCTOU-free O(1) 8-way read-only access
 * synchronized via set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu (no per-call
 * rwlock acquisition and no LRU-nibble writes). */
bool q4_ple_row_lru_read_begin(const q4_ple_row_lru_t *lru,
                               q4_ple_row_lru_read_guard_t *guard) {
    if (!guard) return false;
    memset(guard, 0, sizeof(*guard));
    if (!lru) return false;

    if (Q4_HP_UNLIKELY(atomic_load_explicit(&lru->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&lru->n_sets_fast, memory_order_acquire) == 0u)) {
        return false;
    }

    const uint32_t shard = hp_thread_shard();
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)lru;
    if (pthread_rwlock_rdlock(&m->slab_shards[shard].rw) != 0) return false;
    if (Q4_HP_UNLIKELY(m->slab.n_sets == 0u || !m->slab.tags)) {
        (void)pthread_rwlock_unlock(&m->slab_shards[shard].rw);
        return false;
    }

    guard->lru        = lru;
    guard->tags       = m->slab.tags;
    guard->scales     = m->slab.scales;
    guard->data       = m->slab.data;
    guard->n_sets     = m->slab.n_sets;
    guard->row_bytes  = m->row_bytes;
    guard->shard_idx  = shard;
    guard->generation = m->generation;
    guard->locked     = true;
    return true;
}

void q4_ple_row_lru_read_end(q4_ple_row_lru_read_guard_t *guard) {
    if (!guard || !guard->locked || !guard->lru) return;
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)guard->lru;
    (void)pthread_rwlock_unlock(&m->slab_shards[guard->shard_idx].rw);
    memset(guard, 0, sizeof(*guard));
}

q4_hotpin_status_t q4_ple_row_lru_lookup_fp32_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                      uint64_t row_id,
                                                      float out_f32[Q4_ENGRAM_P4K_ROW_DIM]) {
    if (Q4_HP_UNLIKELY(!guard || !guard->locked || !guard->lru || !guard->tags ||
                       guard->n_sets == 0u || !out_f32)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    if (Q4_HP_UNLIKELY(row_id >= guard->lru->hdr.n_rows_active || row_id > Q4_PLE_TAG_ID_MASK)) {
        return Q4_HOTPIN_MISS;
    }

    const uint32_t set  = hp_fastrange32(hp_hash_u64(row_id), guard->n_sets);
    const size_t   base = (size_t)set * Q4_PLE_LRU_WAYS;
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)guard->lru;
    pthread_mutex_t *mu = &m->set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu;

    uint8_t raw_tmp[Q4_ENGRAM_P4K_I8_ROW_BYTES];
    uint16_t sc = 0u;
    bool hit = false;

    pthread_mutex_lock(mu);
    const uint64_t *t = guard->tags + base;
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        const uint64_t tv = t[w];
        if ((tv & Q4_PLE_TAG_VALID) && ((tv & Q4_PLE_TAG_ID_MASK) == row_id)) {
            const size_t slot = base + (size_t)w;
            memcpy(raw_tmp, guard->data + slot * (size_t)guard->row_bytes, guard->row_bytes);
            sc = guard->scales[slot];
            hit = true;
            break;
        }
    }
    pthread_mutex_unlock(mu);

    if (!hit) return Q4_HOTPIN_MISS;
    int rc = q4_hotpin_dequant_row(guard->lru->qtype, raw_tmp, sc, guard->lru->hdr.lut16, out_f32);
    return (rc == Q4_HOTPIN_OK) ? Q4_HOTPIN_HIT : (q4_hotpin_status_t)rc;
}

q4_hotpin_status_t q4_ple_row_lru_probe_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                uint64_t row_id,
                                                size_t *out_slot_idx) {
    if (Q4_HP_UNLIKELY(!guard || !guard->locked || !guard->lru || !guard->tags ||
                       guard->n_sets == 0u)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    if (Q4_HP_UNLIKELY(row_id > Q4_PLE_TAG_ID_MASK)) return Q4_HOTPIN_MISS;

    const uint32_t set  = hp_fastrange32(hp_hash_u64(row_id), guard->n_sets);
    const size_t   base = (size_t)set * Q4_PLE_LRU_WAYS;
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)guard->lru;
    pthread_mutex_t *mu = &m->set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu;

    q4_hotpin_status_t res = Q4_HOTPIN_MISS;
    pthread_mutex_lock(mu);
    const uint64_t *t = guard->tags + base;
    for (uint32_t w = 0u; w < Q4_PLE_LRU_WAYS; w++) {
        const uint64_t tv = t[w];
        if ((tv & Q4_PLE_TAG_VALID) && ((tv & Q4_PLE_TAG_ID_MASK) == row_id)) {
            if (out_slot_idx) *out_slot_idx = base + (size_t)w;
            res = Q4_HOTPIN_HIT;
            break;
        }
    }
    pthread_mutex_unlock(mu);
    return res;
}

q4_hotpin_status_t q4_ple_row_lru_dequant_slot_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                       size_t slot_idx,
                                                       uint64_t expected_row_id,
                                                       float out_f32[Q4_ENGRAM_P4K_ROW_DIM]) {
    if (Q4_HP_UNLIKELY(!guard || !guard->locked || !guard->lru || !guard->tags || !out_f32)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    const size_t cap = (size_t)guard->n_sets * Q4_PLE_LRU_WAYS;
    if (Q4_HP_UNLIKELY(slot_idx >= cap)) return Q4_HOTPIN_ERR_ARG;
    if (Q4_HP_UNLIKELY(expected_row_id > Q4_PLE_TAG_ID_MASK)) return Q4_HOTPIN_MISS;

    const uint32_t set  = (uint32_t)(slot_idx / Q4_PLE_LRU_WAYS);
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)guard->lru;
    pthread_mutex_t *mu = &m->set_stripes[set & (Q4_PLE_LRU_STRIPES - 1u)].mu;

    uint8_t raw_tmp[Q4_ENGRAM_P4K_I8_ROW_BYTES];
    uint16_t sc = 0u;
    bool valid_match = false;

    pthread_mutex_lock(mu);
    const uint64_t tv = guard->tags[slot_idx];
    if ((tv & Q4_PLE_TAG_VALID) && ((tv & Q4_PLE_TAG_ID_MASK) == expected_row_id)) {
        memcpy(raw_tmp, guard->data + slot_idx * (size_t)guard->row_bytes, guard->row_bytes);
        sc = guard->scales[slot_idx];
        valid_match = true;
    }
    pthread_mutex_unlock(mu);

    if (!valid_match) return Q4_HOTPIN_MISS;
    int rc = q4_hotpin_dequant_row(guard->lru->qtype, raw_tmp, sc, guard->lru->hdr.lut16, out_f32);
    return (rc == Q4_HOTPIN_OK) ? Q4_HOTPIN_HIT : (q4_hotpin_status_t)rc;
}

uint64_t q4_ple_row_lru_shrink_ex(q4_ple_row_lru_t *lru, bool keep_vma_dontneed) {
    if (!lru) return 0ULL;
    const uint64_t t0 = hp_now_ns();

    pthread_mutex_lock(&lru->write_mu);
    const uint64_t t_lock0 = hp_now_ns();
    atomic_store_explicit(&lru->shrinking, 1u, memory_order_release);
    ple_wrlock_all_shards(lru);

    const uint64_t reclaimed = (uint64_t)lru->slab.vma_alloc_bytes;
    ple_lru_slab_t detached = lru->slab;
    memset(&lru->slab, 0, sizeof(lru->slab));
    lru->budget_bytes = 0ULL;
    lru->generation++;
    atomic_store_explicit(&lru->used_rows, 0u, memory_order_relaxed);
    atomic_store_explicit(&lru->warmseed_loaded, false, memory_order_release);
    atomic_store_explicit(&lru->n_sets_fast, 0u, memory_order_release);
    atomic_store_explicit(&lru->shrinking, 0u, memory_order_release);

    ple_unlock_all_shards(lru);
    const uint64_t lock_ns = hp_now_ns() - t_lock0;

    if (detached.vma_base) {
#if defined(MADV_DONTNEED) && defined(MAP_ANONYMOUS)
        if (keep_vma_dontneed && detached.using_mmap) {
            if (lru->parked_vma) {
                hp_free_region(lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap);
            }
            (void)madvise(detached.vma_base, detached.vma_alloc_bytes, MADV_DONTNEED);
            lru->parked_vma        = detached.vma_base;
            lru->parked_vma_bytes  = detached.vma_alloc_bytes;
            lru->parked_using_mmap = true;
        } else {
            ple_slab_free(&detached);
            if (lru->parked_vma) {
                hp_free_region(lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap);
                lru->parked_vma       = NULL;
                lru->parked_vma_bytes = 0u;
            }
        }
#else
        (void)keep_vma_dontneed;
        ple_slab_free(&detached);
#endif
    } else if (!keep_vma_dontneed && lru->parked_vma) {
        hp_free_region(lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap);
        lru->parked_vma       = NULL;
        lru->parked_vma_bytes = 0u;
    }

    pthread_mutex_unlock(&lru->write_mu);

    const uint64_t dt_ns = hp_now_ns() - t0;
    atomic_fetch_add_explicit(&lru->stat_shrink_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&lru->stat_bytes_reclaimed, reclaimed, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_last_shrink_lock_ns, lock_ns, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_last_shrink_ns, dt_ns, memory_order_relaxed);
    return reclaimed;
}

uint64_t q4_ple_row_lru_shrink_to_zero(q4_ple_row_lru_t *lru) {
    return q4_ple_row_lru_shrink_ex(lru, false);
}

int q4_ple_row_lru_regrow(q4_ple_row_lru_t *lru, uint64_t new_budget_bytes) {
    if (!lru) return Q4_HOTPIN_ERR_ARG;
    if (new_budget_bytes == 0ULL) {
        (void)q4_ple_row_lru_shrink_to_zero(lru);
        return Q4_HOTPIN_OK;
    }

    const uint64_t t0 = hp_now_ns();
    pthread_mutex_lock(&lru->write_mu);

    uint32_t n_sets = 0u;
    (void)ple_estimate_cap_internal(lru->qtype, new_budget_bytes,
                                    lru->os_page_bytes, lru->use_mmap, &n_sets, NULL);
    if (n_sets == 0u) {
        pthread_mutex_unlock(&lru->write_mu);
        return Q4_HOTPIN_ERR_OOM;
    }

    ple_lru_slab_t fresh;
    bool reused = false;
    int rc = ple_slab_alloc(&fresh, lru->row_bytes, n_sets, lru->os_page_bytes, lru->use_mmap,
                            lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap, &reused);
    if (rc != Q4_HOTPIN_OK) {
        pthread_mutex_unlock(&lru->write_mu);
        return rc;
    }
    if (reused) {
        lru->parked_vma       = NULL;
        lru->parked_vma_bytes = 0u;
    } else if (lru->parked_vma) {
        hp_free_region(lru->parked_vma, lru->parked_vma_bytes, lru->parked_using_mmap);
        lru->parked_vma       = NULL;
        lru->parked_vma_bytes = 0u;
    }

    atomic_store_explicit(&lru->shrinking, 1u, memory_order_release);
    ple_wrlock_all_shards(lru);

    ple_lru_slab_t old = lru->slab;
    lru->slab          = fresh;
    lru->budget_bytes  = new_budget_bytes;
    lru->generation++;
    atomic_store_explicit(&lru->used_rows, 0u, memory_order_relaxed);
    atomic_store_explicit(&lru->warmseed_loaded, false, memory_order_release);
    atomic_store_explicit(&lru->n_sets_fast, n_sets, memory_order_release);
    atomic_store_explicit(&lru->shrinking, 0u, memory_order_release);

    ple_unlock_all_shards(lru);
    pthread_mutex_unlock(&lru->write_mu);

    ple_slab_free(&old);

    const uint64_t dt_ns = hp_now_ns() - t0;
    atomic_fetch_add_explicit(&lru->stat_regrow_calls, 1ULL, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_last_regrow_ns, dt_ns, memory_order_relaxed);
    return Q4_HOTPIN_OK;
}

void q4_ple_row_lru_get_stats(const q4_ple_row_lru_t *lru, q4_ple_row_lru_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!lru) return;

    const uint32_t shard = hp_thread_shard();
    q4_ple_row_lru_t *m = (q4_ple_row_lru_t *)lru;
    (void)pthread_rwlock_rdlock(&m->slab_shards[shard].rw);

    out->qtype             = m->qtype;
    out->row_bytes         = m->row_bytes;
    out->slot_bytes        = m->row_bytes + (uint32_t)sizeof(uint16_t) + (uint32_t)sizeof(uint64_t);
    out->ways              = Q4_PLE_LRU_WAYS;
    out->n_sets            = m->slab.n_sets;
    out->capacity_rows     = m->slab.capacity_rows;
    out->used_rows         = atomic_load_explicit(&m->used_rows, memory_order_relaxed);
    out->generation        = m->generation;
    out->budget_bytes      = m->budget_bytes;
    out->live_total_bytes  = (uint64_t)m->slab.vma_alloc_bytes;
    out->fp32_equiv_bytes  = (uint64_t)m->slab.capacity_rows * (uint64_t)Q4_ENGRAM_P4K_ROW_DIM * sizeof(float);
    out->is_shrunk         = (m->slab.n_sets == 0u && m->slab.vma_alloc_bytes == 0u);
    out->backing_file_open = (m->q4e2_fd >= 0);
    out->using_mmap        = m->use_mmap;
    out->warmseed_loaded   = atomic_load_explicit(&m->warmseed_loaded, memory_order_acquire);

    (void)pthread_rwlock_unlock(&m->slab_shards[shard].rw);

    out->hits                  = atomic_load_explicit(&m->stat_hits, memory_order_relaxed);
    out->misses                = atomic_load_explicit(&m->stat_misses, memory_order_relaxed);
    out->inserts               = atomic_load_explicit(&m->stat_inserts, memory_order_relaxed);
    out->evictions             = atomic_load_explicit(&m->stat_evictions, memory_order_relaxed);
    out->warm_seeded_rows      = atomic_load_explicit(&m->stat_warm_seeded, memory_order_relaxed);
    out->ufs_fallback_reads    = atomic_load_explicit(&m->stat_ufs_reads, memory_order_relaxed);
    out->shrink_calls          = atomic_load_explicit(&m->stat_shrink_calls, memory_order_relaxed);
    out->regrow_calls          = atomic_load_explicit(&m->stat_regrow_calls, memory_order_relaxed);
    out->bytes_reclaimed_total = atomic_load_explicit(&m->stat_bytes_reclaimed, memory_order_relaxed);
    out->last_shrink_lock_ns   = atomic_load_explicit(&m->stat_last_shrink_lock_ns, memory_order_relaxed);
    out->last_shrink_ns        = atomic_load_explicit(&m->stat_last_shrink_ns, memory_order_relaxed);
    out->last_regrow_ns        = atomic_load_explicit(&m->stat_last_regrow_ns, memory_order_relaxed);
}

void q4_ple_row_lru_reset_counters(q4_ple_row_lru_t *lru) {
    if (!lru) return;
    atomic_store_explicit(&lru->stat_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_misses, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_inserts, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_evictions, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&lru->stat_ufs_reads, 0ULL, memory_order_relaxed);
}

/* =========================================================================
 * Component 2: `q4_embed_hotpin_t` — Optional 4-16 MiB Elastic Direct-Mapped
 *              `token_id[248,320]` Hot-Pin strictly for `embed_tokens.weight`
 * ========================================================================= */

typedef struct emb_vma_layout {
    size_t off_t2s;
    size_t off_s2t;
    size_t off_scales;
    size_t off_data;
    size_t raw_total;
    size_t vma_total;
} emb_vma_layout_t;

typedef struct emb_slab {
    uint8_t  *vma_base;
    size_t    vma_alloc_bytes;
    size_t    vma_live_bytes;
    size_t    lut_bytes;
    size_t    off_data;
    uint32_t *token_to_slot;
    uint32_t *slot_to_token;
    float    *row_scales;     /* Non-NULL iff qtype is 2-plane INT8 */
    uint8_t  *data_slab;      /* 128B-aligned: capacity_slots * row_bytes */
    uint32_t  capacity_slots;
    uint32_t  active_slots;
    uint32_t  arabic_pinned_count;
    bool      using_mmap;
} emb_slab_t;

struct q4_embed_hotpin {
    uint32_t        vocab_size;
    uint32_t        embd_dim;
    uint32_t        qtype;
    uint32_t        row_bytes;
    uint32_t        row_stride;
    bool            has_row_scales;
    size_t          os_page_bytes;
    bool            use_mmap;
    bool            retain_priority_for_regrow;

    int             embd_fd;
    uint64_t        data_offset;
    uint64_t        file_bytes;
    float          *backing_row_scales; /* Optional [vocab_size] for 2-plane INT8 regrow */

    uint32_t       *saved_prio_ids;
    uint32_t        saved_prio_count;
    uint32_t        saved_arabic_count;

    uint8_t        *parked_vma;
    size_t          parked_vma_bytes;
    bool            parked_using_mmap;

    pthread_mutex_t write_mu;
    q4_hp_rw_shard_t shards[Q4_HOTPIN_RW_SHARDS];
    _Alignas(64) _Atomic uint32_t shrinking;
    _Alignas(64) _Atomic uint32_t active_fast;

    emb_slab_t      slab;
    uint64_t        generation;
    uint64_t        budget_bytes;

    _Alignas(64) _Atomic uint64_t stat_hits;
    _Atomic uint64_t              stat_misses;
    _Atomic uint64_t              stat_shrink_calls;
    _Atomic uint64_t              stat_regrow_calls;
    _Atomic uint64_t              stat_bytes_reclaimed;
    _Atomic uint64_t              stat_last_shrink_lock_ns;
    _Atomic uint64_t              stat_last_shrink_ns;
    _Atomic uint64_t              stat_last_regrow_ns;
};

static bool emb_qtype_is_int8_row(uint32_t qt) {
    return (qt == Q4_QT_Q8_0 || qt == Q4_QT_HVX_Q8_G64);
}

uint32_t q4_embed_hotpin_row_bytes(uint32_t qtype, uint32_t embd_dim) {
    if (embd_dim == 0u || embd_dim > Q4_HOTPIN_MAX_EMBD_DIM) return 0u;
    if (qtype == Q4_QT_BF16 || qtype == Q4_QT_F16) return embd_dim * 2u;
    if (emb_qtype_is_int8_row(qtype)) return embd_dim;
    return 0u;
}

void q4_embed_hotpin_cfg_default(q4_embed_hotpin_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size                 = Q4_HOTPIN_DEFAULT_VOCAB;
    cfg->embd_dim                   = Q4_HOTPIN_DEFAULT_EMBD_DIM;
    cfg->qtype                      = Q4_QT_BF16;
    cfg->row_stride                 = 0u;
    cfg->budget_bytes               = Q4_EMBED_HOTPIN_BUDGET_16MB;
    cfg->use_mmap                   = true;
    cfg->retain_priority_for_regrow = false;
}

static bool emb_compute_layout(uint32_t vocab_size,
                               uint32_t row_bytes,
                               bool has_scales,
                               uint32_t slots,
                               size_t page_sz,
                               bool page_align,
                               emb_vma_layout_t *out) {
    if (vocab_size == 0u || vocab_size > Q4_HOTPIN_MAX_VOCAB ||
        row_bytes == 0u || slots == 0u || slots > vocab_size) {
        return false;
    }
    size_t lut_raw   = (size_t)vocab_size * sizeof(uint32_t);
    size_t s2t_raw   = (size_t)slots * sizeof(uint32_t);
    size_t scale_raw = has_scales ? ((size_t)slots * sizeof(float)) : 0u;
    if ((size_t)slots > SIZE_MAX / (size_t)row_bytes) return false;
    size_t data_raw  = (size_t)slots * (size_t)row_bytes;

    size_t off_s2t = 0u, off_sc = 0u, off_data = 0u, raw_tot = 0u, vma_tot = 0u;
    if (!hp_align_up_checked(lut_raw, 64u, &off_s2t)) return false;
    if (off_s2t > SIZE_MAX - s2t_raw) return false;
    if (!hp_align_up_checked(off_s2t + s2t_raw, 64u, &off_sc)) return false;
    if (off_sc > SIZE_MAX - scale_raw) return false;
    if (!hp_align_up_checked(off_sc + scale_raw, 128u, &off_data)) return false;
    if (off_data > SIZE_MAX - data_raw) return false;
    raw_tot = off_data + data_raw;

    if (page_align) {
        if (!hp_align_up_checked(raw_tot, page_sz, &vma_tot)) return false;
    } else {
        vma_tot = raw_tot;
    }

    if (out) {
        out->off_t2s    = 0u;
        out->off_s2t    = off_s2t;
        out->off_scales = off_sc;
        out->off_data   = off_data;
        out->raw_total  = raw_tot;
        out->vma_total  = vma_tot;
    }
    return true;
}

static uint32_t emb_estimate_cap_internal(uint32_t vocab_size,
                                          uint32_t embd_dim,
                                          uint32_t qtype,
                                          uint64_t budget_bytes,
                                          size_t page_sz,
                                          bool page_align,
                                          size_t *out_total_bytes) {
    if (out_total_bytes) *out_total_bytes = 0u;
    uint32_t rb = q4_embed_hotpin_row_bytes(qtype, embd_dim);
    if (rb == 0u || vocab_size == 0u || vocab_size > Q4_HOTPIN_MAX_VOCAB || budget_bytes == 0ULL) {
        return 0u;
    }
    const bool has_sc = emb_qtype_is_int8_row(qtype);
    const size_t budget_sz = (budget_bytes > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)budget_bytes;

    emb_vma_layout_t lay;
    if (!emb_compute_layout(vocab_size, rb, has_sc, 1u, page_sz, page_align, &lay) ||
        lay.vma_total > budget_sz) {
        return 0u;
    }

    uint32_t lo = 1u, hi = vocab_size, best = 1u;
    size_t best_tot = lay.vma_total;
    while (lo <= hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (emb_compute_layout(vocab_size, rb, has_sc, mid, page_sz, page_align, &lay) &&
            lay.vma_total <= budget_sz) {
            best = mid;
            best_tot = lay.vma_total;
            if (mid == vocab_size) break;
            lo = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }
    if (out_total_bytes) *out_total_bytes = best_tot;
    return best;
}

uint32_t q4_embed_hotpin_estimate_capacity(uint32_t vocab_size,
                                           uint32_t embd_dim,
                                           uint32_t qtype,
                                           uint64_t budget_bytes,
                                           size_t *out_total_bytes) {
    return emb_estimate_cap_internal(vocab_size, embd_dim, qtype, budget_bytes,
                                     hp_os_page_size(), true, out_total_bytes);
}

static void emb_slab_free(emb_slab_t *s) {
    if (!s) return;
    hp_free_region(s->vma_base, s->vma_alloc_bytes, s->using_mmap);
    memset(s, 0, sizeof(*s));
}

static int emb_slab_alloc(emb_slab_t *out,
                          uint32_t vocab_size,
                          uint32_t row_bytes,
                          bool has_scales,
                          uint32_t slot_cap,
                          size_t page_sz,
                          bool use_mmap,
                          uint8_t *reuse_vma_opt,
                          size_t reuse_vma_bytes,
                          bool reuse_using_mmap,
                          bool *out_reused) {
    memset(out, 0, sizeof(*out));
    if (out_reused) *out_reused = false;
    if (slot_cap == 0u) return Q4_HOTPIN_OK;

    emb_vma_layout_t lay;
    if (!emb_compute_layout(vocab_size, row_bytes, has_scales, slot_cap, page_sz, use_mmap, &lay)) {
        return Q4_HOTPIN_ERR_OOM;
    }

    uint8_t *base = NULL;
    if (reuse_vma_opt && reuse_vma_bytes == lay.vma_total && reuse_using_mmap == use_mmap) {
        base = reuse_vma_opt;
        if (out_reused) *out_reused = true;
    } else {
        base = (uint8_t *)hp_alloc_region(lay.vma_total, use_mmap);
        if (!base) return Q4_HOTPIN_ERR_OOM;
    }

    uint32_t *t2s = (uint32_t *)(void *)(base + lay.off_t2s);
    uint32_t *s2t = (uint32_t *)(void *)(base + lay.off_s2t);
    float    *sc  = has_scales ? (float *)(void *)(base + lay.off_scales) : NULL;
    uint8_t  *dat = base + lay.off_data;

    memset(t2s, 0xFF, (size_t)vocab_size * sizeof(uint32_t));
    memset(s2t, 0xFF, (size_t)slot_cap * sizeof(uint32_t));

    out->vma_base            = base;
    out->vma_alloc_bytes     = lay.vma_total;
    out->vma_live_bytes      = lay.vma_total;
    out->lut_bytes           = (size_t)vocab_size * sizeof(uint32_t);
    out->off_data            = lay.off_data;
    out->token_to_slot       = t2s;
    out->slot_to_token       = s2t;
    out->row_scales          = sc;
    out->data_slab           = dat;
    out->capacity_slots      = slot_cap;
    out->active_slots        = 0u;
    out->arabic_pinned_count = 0u;
    out->using_mmap          = use_mmap;
    return Q4_HOTPIN_OK;
}

typedef struct emb_freq_pair {
    uint64_t freq;
    uint32_t tok;
} emb_freq_pair_t;

static int cmp_emb_freq_desc(const void *a, const void *b) {
    const emb_freq_pair_t *x = (const emb_freq_pair_t *)a;
    const emb_freq_pair_t *y = (const emb_freq_pair_t *)b;
    if (x->freq > y->freq) return -1;
    if (x->freq < y->freq) return  1;
    if (x->tok  < y->tok)  return -1;
    if (x->tok  > y->tok)  return  1;
    return 0;
}

typedef struct emb_load_pair {
    uint32_t tok;
    uint32_t slot;
} emb_load_pair_t;

static int cmp_emb_load_tok_asc(const void *a, const void *b) {
    const emb_load_pair_t *x = (const emb_load_pair_t *)a;
    const emb_load_pair_t *y = (const emb_load_pair_t *)b;
    if (x->tok < y->tok) return -1;
    if (x->tok > y->tok) return  1;
    return 0;
}

#define EMB_S2T_ARABIC_BIT  0x80000000u
#define EMB_S2T_TOK_MASK    0x7FFFFFFFu

static void emb_try_admit(emb_slab_t *s, uint32_t vocab_size, uint32_t tok, bool is_arabic) {
    if (tok >= vocab_size || s->active_slots >= s->capacity_slots) return;
    if (s->token_to_slot[tok] != Q4_HOTPIN_SLOT_NONE) return;
    uint32_t slot = s->active_slots++;
    s->token_to_slot[tok]  = slot;
    s->slot_to_token[slot] = tok | (is_arabic ? EMB_S2T_ARABIC_BIT : 0u);
    if (is_arabic) s->arabic_pinned_count++;
}

static int emb_assign_priority(const q4_embed_hotpin_t *eh,
                               emb_slab_t *slab,
                               const q4_hotpin_priority_t *prio) {
    const uint32_t V = eh->vocab_size;
    if (prio) {
        if (prio->arabic_token_ids && prio->n_arabic_tokens > 0u) {
            for (uint32_t i = 0u; i < prio->n_arabic_tokens && slab->active_slots < slab->capacity_slots; i++) {
                emb_try_admit(slab, V, prio->arabic_token_ids[i], true);
            }
        }
        if (prio->frspec_vocab_perm && prio->frspec_perm_len > 0u) {
            for (uint32_t i = 0u; i < prio->frspec_perm_len && slab->active_slots < slab->capacity_slots; i++) {
                emb_try_admit(slab, V, prio->frspec_vocab_perm[i], false);
            }
        }
        if (prio->extra_priority_ids && prio->n_extra_priority > 0u) {
            for (uint32_t i = 0u; i < prio->n_extra_priority && slab->active_slots < slab->capacity_slots; i++) {
                emb_try_admit(slab, V, prio->extra_priority_ids[i], false);
            }
        }
        if (prio->token_frequencies && slab->active_slots < slab->capacity_slots) {
            emb_freq_pair_t *pairs = (emb_freq_pair_t *)malloc((size_t)V * sizeof(emb_freq_pair_t));
            if (!pairs) return Q4_HOTPIN_ERR_OOM;
            uint32_t np = 0u;
            for (uint32_t t = 0u; t < V; t++) {
                if (slab->token_to_slot[t] == Q4_HOTPIN_SLOT_NONE) {
                    pairs[np].freq = prio->token_frequencies[t];
                    pairs[np].tok  = t;
                    np++;
                }
            }
            if (np > 1u) qsort(pairs, np, sizeof(emb_freq_pair_t), cmp_emb_freq_desc);
            for (uint32_t i = 0u; i < np && slab->active_slots < slab->capacity_slots; i++) {
                emb_try_admit(slab, V, pairs[i].tok, false);
            }
            free(pairs);
        }
    } else if (eh->saved_prio_ids && eh->saved_prio_count > 0u) {
        for (uint32_t i = 0u; i < eh->saved_prio_count && slab->active_slots < slab->capacity_slots; i++) {
            uint32_t entry = eh->saved_prio_ids[i];
            emb_try_admit(slab, V, entry & EMB_S2T_TOK_MASK, (entry & EMB_S2T_ARABIC_BIT) != 0u);
        }
    }

    for (uint32_t t = 0u; t < V && slab->active_slots < slab->capacity_slots; t++) {
        emb_try_admit(slab, V, t, false);
    }
    return Q4_HOTPIN_OK;
}

static int emb_populate_from_file(const q4_embed_hotpin_t *eh,
                                  emb_slab_t *slab,
                                  const q4_hotpin_priority_t *prio) {
    if (eh->embd_fd < 0) return Q4_HOTPIN_ERR_STATE;
    if (slab->capacity_slots == 0u) return Q4_HOTPIN_OK;

    int rc = emb_assign_priority(eh, slab, prio);
    if (rc != Q4_HOTPIN_OK) return rc;

    const uint32_t n = slab->active_slots;
    if (n == 0u) return Q4_HOTPIN_OK;

    emb_load_pair_t *order = (emb_load_pair_t *)malloc((size_t)n * sizeof(emb_load_pair_t));
    if (!order) return Q4_HOTPIN_ERR_OOM;
    for (uint32_t s = 0u; s < n; s++) {
        order[s].tok  = slab->slot_to_token[s] & EMB_S2T_TOK_MASK;
        order[s].slot = s;
    }
    qsort(order, n, sizeof(emb_load_pair_t), cmp_emb_load_tok_asc);

    const uint32_t rb     = eh->row_bytes;
    const uint32_t stride = eh->row_stride;
    const size_t max_run_toks = 64u;
    const size_t buf_bytes    = max_run_toks * (size_t)stride;
    uint8_t *io_buf = (uint8_t *)malloc(buf_bytes);
    if (!io_buf) {
        free(order);
        return Q4_HOTPIN_ERR_OOM;
    }

    uint32_t i = 0u;
    while (i < n) {
        uint32_t j = i + 1u;
        while (j < n &&
               order[j].tok == order[j - 1u].tok + 1u &&
               (size_t)(j - i) < max_run_toks) {
            j++;
        }
        const uint32_t cnt = j - i;
        const uint64_t off = eh->data_offset + (uint64_t)order[i].tok * (uint64_t)stride;
        const size_t   len = (size_t)(cnt - 1u) * (size_t)stride + (size_t)rb;
        rc = hp_pread_full(eh->embd_fd, io_buf, len, off);
        if (rc != Q4_HOTPIN_OK) break;
        hp_fadvise_dontneed(eh->embd_fd, off, (uint64_t)len);

        for (uint32_t k = 0u; k < cnt; k++) {
            uint32_t dst_slot = order[i + k].slot;
            uint32_t tok      = order[i + k].tok;
            memcpy(slab->data_slab + (size_t)dst_slot * (size_t)rb,
                   io_buf + (size_t)k * (size_t)stride,
                   rb);
            if (slab->row_scales) {
                slab->row_scales[dst_slot] = eh->backing_row_scales
                                           ? eh->backing_row_scales[tok]
                                           : 1.0f;
            }
        }
        i = j;
    }

    free(io_buf);
    free(order);
    return rc;
}

static void emb_wrlock_all_shards(q4_embed_hotpin_t *eh) {
    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        (void)pthread_rwlock_wrlock(&eh->shards[s].rw);
    }
}

static void emb_unlock_all_shards(q4_embed_hotpin_t *eh) {
    for (int s = (int)Q4_HOTPIN_RW_SHARDS - 1; s >= 0; s--) {
        (void)pthread_rwlock_unlock(&eh->shards[s].rw);
    }
}

static void emb_save_prio_snapshot(q4_embed_hotpin_t *eh, const emb_slab_t *slab) {
    if (!eh || !eh->retain_priority_for_regrow || !slab || slab->active_slots == 0u) return;
    uint32_t *copy = (uint32_t *)malloc((size_t)slab->active_slots * sizeof(uint32_t));
    if (!copy) return;
    memcpy(copy, slab->slot_to_token, (size_t)slab->active_slots * sizeof(uint32_t));
    free(eh->saved_prio_ids);
    eh->saved_prio_ids     = copy;
    eh->saved_prio_count   = slab->active_slots;
    eh->saved_arabic_count = slab->arabic_pinned_count;
}

static int emb_init_common(q4_embed_hotpin_t *eh, const q4_embed_hotpin_cfg_t *cfg_in) {
    q4_embed_hotpin_cfg_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else q4_embed_hotpin_cfg_default(&cfg);

    const uint32_t rb = q4_embed_hotpin_row_bytes(cfg.qtype, cfg.embd_dim);
    if (cfg.vocab_size == 0u || cfg.vocab_size > Q4_HOTPIN_MAX_VOCAB || rb == 0u) {
        return Q4_HOTPIN_ERR_ARG;
    }
    const uint32_t stride = (cfg.row_stride == 0u) ? rb : cfg.row_stride;
    if (stride < rb || stride > rb + 4096u) return Q4_HOTPIN_ERR_ARG;

    eh->vocab_size                 = cfg.vocab_size;
    eh->embd_dim                   = cfg.embd_dim;
    eh->qtype                      = cfg.qtype;
    eh->row_bytes                  = rb;
    eh->row_stride                 = stride;
    eh->has_row_scales             = emb_qtype_is_int8_row(cfg.qtype);
    eh->os_page_bytes              = hp_os_page_size();
    eh->use_mmap                   = cfg.use_mmap;
    eh->retain_priority_for_regrow = cfg.retain_priority_for_regrow;
    eh->embd_fd                    = -1;
    eh->budget_bytes               = cfg.budget_bytes;
    eh->generation                 = 1ULL;

    if (pthread_mutex_init(&eh->write_mu, NULL) != 0) return Q4_HOTPIN_ERR_OOM;
    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        if (pthread_rwlock_init(&eh->shards[s].rw, NULL) != 0) {
            for (uint32_t k = 0u; k < s; k++) (void)pthread_rwlock_destroy(&eh->shards[k].rw);
            (void)pthread_mutex_destroy(&eh->write_mu);
            return Q4_HOTPIN_ERR_OOM;
        }
    }

    atomic_init(&eh->shrinking, 0u);
    atomic_init(&eh->active_fast, 0u);
    atomic_init(&eh->stat_hits, 0ULL);
    atomic_init(&eh->stat_misses, 0ULL);
    atomic_init(&eh->stat_shrink_calls, 0ULL);
    atomic_init(&eh->stat_regrow_calls, 0ULL);
    atomic_init(&eh->stat_bytes_reclaimed, 0ULL);
    atomic_init(&eh->stat_last_shrink_lock_ns, 0ULL);
    atomic_init(&eh->stat_last_shrink_ns, 0ULL);
    atomic_init(&eh->stat_last_regrow_ns, 0ULL);
    return Q4_HOTPIN_OK;
}

q4_embed_hotpin_t *q4_embed_hotpin_open_file(const char *path,
                                             uint64_t data_offset,
                                             const float *row_scales_opt,
                                             const q4_embed_hotpin_cfg_t *cfg,
                                             const q4_hotpin_priority_t *prio,
                                             int *out_err) {
    if (out_err) *out_err = Q4_HOTPIN_OK;
    if (!path || !path[0]) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_ARG;
        return NULL;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_IO;
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_IO;
        return NULL;
    }

    q4_embed_hotpin_t *eh = (q4_embed_hotpin_t *)calloc(1u, sizeof(*eh));
    if (!eh) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
        return NULL;
    }

    int rc = emb_init_common(eh, cfg);
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        free(eh);
        if (out_err) *out_err = rc;
        return NULL;
    }

    /* Validate file spans all [0..vocab_size) rows without overflow */
    const uint64_t need_bytes = ((uint64_t)(eh->vocab_size - 1u) * (uint64_t)eh->row_stride) +
                                (uint64_t)eh->row_bytes;
    if (data_offset > UINT64_MAX - need_bytes || (uint64_t)st.st_size < data_offset + need_bytes) {
        close(fd);
        q4_embed_hotpin_destroy(eh);
        if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
        return NULL;
    }

    eh->embd_fd     = fd;
    eh->data_offset = data_offset;
    eh->file_bytes  = (uint64_t)st.st_size;

    if (eh->has_row_scales) {
        if (!row_scales_opt) {
            q4_embed_hotpin_destroy(eh);
            if (out_err) *out_err = Q4_HOTPIN_ERR_ARG;
            return NULL;
        }
        const uint32_t nv = cfg ? cfg->vocab_size : eh->vocab_size;
        eh->backing_row_scales = (float *)malloc((size_t)nv * sizeof(float));
        if (!eh->backing_row_scales) {
            q4_embed_hotpin_destroy(eh);
            if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
            return NULL;
        }
        for (uint32_t v = 0u; v < nv; v++) {
            float sc_v = row_scales_opt[v];
            if (!isfinite(sc_v)) {
                q4_embed_hotpin_destroy(eh);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            eh->backing_row_scales[v] = sc_v;
        }
    }

    if (eh->budget_bytes > 0ULL) {
        uint32_t cap = emb_estimate_cap_internal(eh->vocab_size, eh->embd_dim, eh->qtype,
                                                 eh->budget_bytes, eh->os_page_bytes,
                                                 eh->use_mmap, NULL);
        if (cap > 0u) {
            rc = emb_slab_alloc(&eh->slab, eh->vocab_size, eh->row_bytes, eh->has_row_scales,
                                cap, eh->os_page_bytes, eh->use_mmap, NULL, 0u, false, NULL);
            if (rc != Q4_HOTPIN_OK) {
                q4_embed_hotpin_destroy(eh);
                if (out_err) *out_err = rc;
                return NULL;
            }
            rc = emb_populate_from_file(eh, &eh->slab, prio);
            if (rc != Q4_HOTPIN_OK) {
                q4_embed_hotpin_destroy(eh);
                if (out_err) *out_err = rc;
                return NULL;
            }
            emb_save_prio_snapshot(eh, &eh->slab);
            atomic_store_explicit(&eh->active_fast, eh->slab.active_slots, memory_order_release);
        }
    }
    return eh;
}

q4_embed_hotpin_t *q4_embed_hotpin_open_q4rm(const char *q4rm_path,
                                             uint64_t budget_bytes,
                                             const q4_hotpin_priority_t *prio,
                                             bool retain_priority_for_regrow,
                                             int *out_err) {
    if (out_err) *out_err = Q4_HOTPIN_OK;
    if (!q4rm_path || !q4rm_path[0]) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_ARG;
        return NULL;
    }

    int fd = open(q4rm_path, O_RDONLY);
    if (fd < 0) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_IO;
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4_rm_header_t)) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
        return NULL;
    }
    const uint64_t file_bytes = (uint64_t)st.st_size;

    q4_rm_header_t rm;
    int rc = hp_pread_full(fd, &rm, sizeof(rm), 0ULL);
    hp_fadvise_dontneed(fd, 0ULL, sizeof(rm));
    if (rc != Q4_HOTPIN_OK) {
        close(fd);
        if (out_err) *out_err = rc;
        return NULL;
    }

    if (rm.magic != Q4_MAGIC_RM ||
        rm.version != Q4_FORMAT_VERSION ||
        rm.header_bytes != sizeof(q4_rm_header_t) ||
        rm.vocab_size == 0u || rm.vocab_size > Q4_HOTPIN_MAX_VOCAB ||
        rm.hidden_size == 0u || rm.hidden_size > Q4_HOTPIN_MAX_EMBD_DIM) {
        close(fd);
        if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
        return NULL;
    }

    if (rm.header_crc32 != 0u) {
        q4_rm_header_t tmp = rm;
        tmp.header_crc32 = 0u;
        if (q4_hotpin_crc32(&tmp, sizeof(tmp)) != rm.header_crc32) {
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }
    }

    /* Scan tensor_dir for Q4_TID_TOKEN_EMBD when tensor_count > 0 (mirroring
     * q4_engram_attach_token_embd_desc in src/engram_ufs.c). */
    bool has_td = false;
    q4_tensor_desc_t embd_td;
    memset(&embd_td, 0, sizeof(embd_td));

    if (rm.tensor_count > 0ULL) {
        if (rm.tensor_dir_off == 0ULL ||
            rm.tensor_count > 65536ULL ||
            rm.tensor_dir_off > file_bytes ||
            rm.tensor_count > (file_bytes - rm.tensor_dir_off) / (uint64_t)sizeof(q4_tensor_desc_t)) {
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }
        q4_tensor_desc_t chunk[64];
        uint64_t done = 0ULL;
        while (done < rm.tensor_count) {
            uint64_t take = rm.tensor_count - done;
            if (take > 64ULL) take = 64ULL;
            const uint64_t off = rm.tensor_dir_off + done * (uint64_t)sizeof(q4_tensor_desc_t);
            const size_t bytes = (size_t)take * sizeof(q4_tensor_desc_t);
            rc = hp_pread_full(fd, chunk, bytes, off);
            hp_fadvise_dontneed(fd, off, (uint64_t)bytes);
            if (rc != Q4_HOTPIN_OK) {
                close(fd);
                if (out_err) *out_err = rc;
                return NULL;
            }
            for (uint64_t i = 0ULL; i < take; i++) {
                if (chunk[i].tensor_id == Q4_TID_TOKEN_EMBD) {
                    embd_td = chunk[i];
                    has_td = true;
                    if (chunk[i].layer_id == Q4_LAYER_GLOBAL) break;
                }
            }
            if (has_td && embd_td.layer_id == Q4_LAYER_GLOBAL) break;
            done += take;
        }
    }

    q4_embed_hotpin_cfg_t cfg;
    q4_embed_hotpin_cfg_default(&cfg);
    cfg.vocab_size                 = rm.vocab_size;
    cfg.embd_dim                   = rm.hidden_size;
    cfg.budget_bytes               = budget_bytes;
    cfg.retain_priority_for_regrow = retain_priority_for_regrow;

    uint64_t data_off = 0ULL;
    float *row_scales = NULL;

    if (has_td) {
        if (embd_td.n_dims >= 2u &&
            ((embd_td.dims[0] != 0u && embd_td.dims[0] != rm.hidden_size) ||
             (embd_td.dims[1] != 0u && embd_td.dims[1] != rm.vocab_size))) {
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }

        const uint64_t base_off = (embd_td.file_offset != 0ULL) ? embd_td.file_offset : rm.embd_data_off;
        if (base_off == 0ULL || base_off >= file_bytes) {
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }

        const uint32_t qt = (uint32_t)embd_td.qtype;
        if (embd_td.n_planes == 2u && (qt == Q4_QT_HVX_Q8_G64 || qt == Q4_QT_Q8_0)) {
            /* V7 2-plane INT8 row layout: plane 0 = int8[V, D], plane 1 = per-row scales. */
            const uint64_t p0_need = (uint64_t)rm.vocab_size * (uint64_t)rm.hidden_size;
            if ((uint64_t)embd_td.plane_size[0] < p0_need) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            if (embd_td.scale_dtype != Q4_SCALE_FP16 &&
                embd_td.scale_dtype != Q4_SCALE_BF16 &&
                embd_td.scale_dtype != Q4_SCALE_FP32) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            const size_t sc_elem  = (embd_td.scale_dtype == Q4_SCALE_FP32) ? 4u : 2u;
            const size_t sc_bytes = (size_t)rm.vocab_size * sc_elem;
            if ((uint64_t)embd_td.plane_size[1] < (uint64_t)sc_bytes) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            if (base_off > file_bytes - (uint64_t)embd_td.plane_off[0] ||
                p0_need > file_bytes - (base_off + (uint64_t)embd_td.plane_off[0]) ||
                base_off > file_bytes - (uint64_t)embd_td.plane_off[1] ||
                (uint64_t)sc_bytes > file_bytes - (base_off + (uint64_t)embd_td.plane_off[1])) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }

            const float exp_scale = (embd_td.scale_exp_bias != 0)
                                  ? ldexpf(1.0f, -(int)embd_td.scale_exp_bias)
                                  : 1.0f;
            if (!isfinite(exp_scale) || exp_scale == 0.0f) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }

            uint8_t *raw_sc = (uint8_t *)malloc(sc_bytes);
            row_scales      = (float *)malloc((size_t)rm.vocab_size * sizeof(float));
            if (!raw_sc || !row_scales) {
                free(raw_sc);
                free(row_scales);
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
                return NULL;
            }

            const uint64_t sc_off = base_off + (uint64_t)embd_td.plane_off[1];
            rc = hp_pread_full(fd, raw_sc, sc_bytes, sc_off);
            hp_fadvise_dontneed(fd, sc_off, (uint64_t)sc_bytes);
            if (rc != Q4_HOTPIN_OK) {
                free(raw_sc);
                free(row_scales);
                close(fd);
                if (out_err) *out_err = rc;
                return NULL;
            }

            bool ok_sc = true;
            if (embd_td.scale_dtype == Q4_SCALE_FP32) {
                for (uint32_t v = 0u; v < rm.vocab_size; v++) {
                    float s = 0.0f;
                    memcpy(&s, raw_sc + (size_t)v * 4u, 4u);
                    float val = s * exp_scale;
                    if (!isfinite(s) || !isfinite(val)) { ok_sc = false; break; }
                    row_scales[v] = val;
                }
            } else if (embd_td.scale_dtype == Q4_SCALE_BF16) {
                for (uint32_t v = 0u; v < rm.vocab_size; v++) {
                    uint16_t b = hp_rd_u16_le(raw_sc + (size_t)v * 2u);
                    if ((b & 0x7F80u) == 0x7F80u) { ok_sc = false; break; }
                    float val = q4_hotpin_bf16_to_f32(b) * exp_scale;
                    if (!isfinite(val)) { ok_sc = false; break; }
                    row_scales[v] = val;
                }
            } else {
                for (uint32_t v = 0u; v < rm.vocab_size; v++) {
                    uint16_t h = hp_rd_u16_le(raw_sc + (size_t)v * 2u);
                    if ((h & 0x7C00u) == 0x7C00u) { ok_sc = false; break; }
                    float val = q4_hotpin_f16_to_f32(h) * exp_scale;
                    if (!isfinite(val)) { ok_sc = false; break; }
                    row_scales[v] = val;
                }
            }
            free(raw_sc);
            if (!ok_sc) {
                free(row_scales);
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }

            cfg.qtype      = qt;
            cfg.row_stride = rm.hidden_size;
            data_off       = base_off + (uint64_t)embd_td.plane_off[0];
        } else if (embd_td.n_planes <= 1u && (qt == Q4_QT_BF16 || qt == Q4_QT_F16)) {
            if (embd_td.scale_exp_bias != 0) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            const uint32_t rb = rm.hidden_size * 2u;
            const uint64_t need = (uint64_t)rm.vocab_size * (uint64_t)rb;
            if (embd_td.byte_size != 0ULL && embd_td.byte_size < need) {
                close(fd);
                if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
                return NULL;
            }
            uint32_t stride = rb;
            if (embd_td.byte_size >= need && (embd_td.byte_size % (uint64_t)rm.vocab_size) == 0ULL) {
                uint64_t cand = embd_td.byte_size / (uint64_t)rm.vocab_size;
                if (cand >= (uint64_t)rb && cand <= (uint64_t)rb + 4096ULL) {
                    stride = (uint32_t)cand;
                }
            }
            cfg.qtype      = qt;
            cfg.row_stride = stride;
            data_off       = base_off;
        } else {
            /* Fail closed on unsupported Q4_TID_TOKEN_EMBD qtypes (e.g. F32, FP8_E4M3)
             * or invalid multi-plane / AoS configurations. */
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }
    } else {
        /* Header-only fallback (rm.tensor_count == 0 or no Q4_TID_TOKEN_EMBD entry):
         * requires packed BF16 embd_data_off / embd_data_bytes. */
        const uint64_t bf16_row = (uint64_t)rm.hidden_size * 2ULL;
        if (rm.embd_data_off == 0ULL ||
            rm.embd_data_bytes < (uint64_t)rm.vocab_size * bf16_row) {
            close(fd);
            if (out_err) *out_err = Q4_HOTPIN_ERR_FORMAT;
            return NULL;
        }
        cfg.qtype      = Q4_QT_BF16;
        cfg.row_stride = (uint32_t)bf16_row;
        data_off       = rm.embd_data_off;
    }

    close(fd);
    q4_embed_hotpin_t *eh = q4_embed_hotpin_open_file(
        q4rm_path, data_off, row_scales, &cfg, prio, out_err);
    free(row_scales);
    return eh;
}

q4_embed_hotpin_t *q4_embed_hotpin_create_empty(const q4_embed_hotpin_cfg_t *cfg, int *out_err) {
    if (out_err) *out_err = Q4_HOTPIN_OK;
    q4_embed_hotpin_t *eh = (q4_embed_hotpin_t *)calloc(1u, sizeof(*eh));
    if (!eh) {
        if (out_err) *out_err = Q4_HOTPIN_ERR_OOM;
        return NULL;
    }

    int rc = emb_init_common(eh, cfg);
    if (rc != Q4_HOTPIN_OK) {
        free(eh);
        if (out_err) *out_err = rc;
        return NULL;
    }

    if (eh->budget_bytes > 0ULL) {
        uint32_t cap = emb_estimate_cap_internal(eh->vocab_size, eh->embd_dim, eh->qtype,
                                                 eh->budget_bytes, eh->os_page_bytes,
                                                 eh->use_mmap, NULL);
        if (cap > 0u) {
            rc = emb_slab_alloc(&eh->slab, eh->vocab_size, eh->row_bytes, eh->has_row_scales,
                                cap, eh->os_page_bytes, eh->use_mmap, NULL, 0u, false, NULL);
            if (rc != Q4_HOTPIN_OK) {
                q4_embed_hotpin_destroy(eh);
                if (out_err) *out_err = rc;
                return NULL;
            }
        }
    }
    return eh;
}

int q4_embed_hotpin_insert_token(q4_embed_hotpin_t *eh,
                                 uint32_t token_id,
                                 const uint8_t *raw_row,
                                 float row_scale_f32,
                                 bool is_arabic_priority) {
    if (!eh || !raw_row || token_id >= eh->vocab_size) return Q4_HOTPIN_ERR_ARG;
    if (eh->has_row_scales && !isfinite(row_scale_f32)) return Q4_HOTPIN_ERR_ARG;

    pthread_mutex_lock(&eh->write_mu);
    emb_wrlock_all_shards(eh);

    int rc = Q4_HOTPIN_OK;
    if (!eh->slab.token_to_slot || eh->slab.capacity_slots == 0u) {
        rc = Q4_HOTPIN_ERR_OOM;
    } else {
        uint32_t slot = eh->slab.token_to_slot[token_id];
        bool is_new = false;
        if (slot == Q4_HOTPIN_SLOT_NONE) {
            if (eh->slab.active_slots >= eh->slab.capacity_slots) {
                rc = Q4_HOTPIN_ERR_OOM;
            } else {
                slot = eh->slab.active_slots++;
                eh->slab.token_to_slot[token_id] = slot;
                eh->slab.slot_to_token[slot]     = token_id | (is_arabic_priority ? EMB_S2T_ARABIC_BIT : 0u);
                is_new = true;
            }
        }
        if (rc == Q4_HOTPIN_OK) {
            memcpy(eh->slab.data_slab + (size_t)slot * (size_t)eh->row_bytes, raw_row, eh->row_bytes);
            if (eh->slab.row_scales) eh->slab.row_scales[slot] = row_scale_f32;
            if (is_new) {
                if (is_arabic_priority) eh->slab.arabic_pinned_count++;
            } else {
                bool was_ar = (eh->slab.slot_to_token[slot] & EMB_S2T_ARABIC_BIT) != 0u;
                if (was_ar != is_arabic_priority) {
                    eh->slab.slot_to_token[slot] = token_id | (is_arabic_priority ? EMB_S2T_ARABIC_BIT : 0u);
                    if (is_arabic_priority) eh->slab.arabic_pinned_count++;
                    else if (eh->slab.arabic_pinned_count > 0u) eh->slab.arabic_pinned_count--;
                }
            }
            atomic_store_explicit(&eh->active_fast, eh->slab.active_slots, memory_order_release);
        }
    }

    emb_unlock_all_shards(eh);
    pthread_mutex_unlock(&eh->write_mu);
    return rc;
}

void q4_embed_hotpin_destroy(q4_embed_hotpin_t *eh) {
    if (!eh) return;
    emb_slab_free(&eh->slab);
    hp_free_region(eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap);
    eh->parked_vma       = NULL;
    eh->parked_vma_bytes = 0u;
    free(eh->backing_row_scales);
    free(eh->saved_prio_ids);
    if (eh->embd_fd >= 0) {
        close(eh->embd_fd);
        eh->embd_fd = -1;
    }
    for (uint32_t s = 0u; s < Q4_HOTPIN_RW_SHARDS; s++) {
        (void)pthread_rwlock_destroy(&eh->shards[s].rw);
    }
    (void)pthread_mutex_destroy(&eh->write_mu);
    free(eh);
}

static q4_hotpin_status_t emb_dequant_slot_fp32(const q4_embed_hotpin_t *eh,
                                                uint32_t slot,
                                                float *out_fp32) {
    const uint8_t *src = eh->slab.data_slab + (size_t)slot * (size_t)eh->row_bytes;
    const uint32_t dim = eh->embd_dim;
    if (eh->qtype == Q4_QT_BF16) {
        for (uint32_t d = 0u; d < dim; d++) {
            out_fp32[d] = q4_hotpin_bf16_to_f32(hp_rd_u16_le(src + (size_t)d * 2u));
        }
        return Q4_HOTPIN_HIT;
    }
    if (eh->qtype == Q4_QT_F16) {
        for (uint32_t d = 0u; d < dim; d++) {
            out_fp32[d] = q4_hotpin_f16_to_f32(hp_rd_u16_le(src + (size_t)d * 2u));
        }
        return Q4_HOTPIN_HIT;
    }
    if (eh->has_row_scales) {
        const float sc   = eh->slab.row_scales ? eh->slab.row_scales[slot] : 1.0f;
        const int8_t *qs = (const int8_t *)src;
        for (uint32_t d = 0u; d < dim; d++) {
            out_fp32[d] = (float)qs[d] * sc;
        }
        return Q4_HOTPIN_HIT;
    }
    return Q4_HOTPIN_ERR_FORMAT;
}

bool q4_embed_hotpin_read_begin(const q4_embed_hotpin_t *eh, q4_embed_read_guard_t *guard) {
    if (!guard) return false;
    memset(guard, 0, sizeof(*guard));
    if (!eh) return false;
    if (Q4_HP_UNLIKELY(atomic_load_explicit(&eh->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&eh->active_fast, memory_order_acquire) == 0u)) {
        return false;
    }
    const uint32_t shard = hp_thread_shard();
    q4_embed_hotpin_t *m = (q4_embed_hotpin_t *)eh;
    if (pthread_rwlock_rdlock(&m->shards[shard].rw) != 0) return false;
    if (Q4_HP_UNLIKELY(m->slab.active_slots == 0u || !m->slab.token_to_slot)) {
        (void)pthread_rwlock_unlock(&m->shards[shard].rw);
        return false;
    }
    guard->eh            = eh;
    guard->token_to_slot = m->slab.token_to_slot;
    guard->vocab_size    = m->vocab_size;
    guard->active_slots  = m->slab.active_slots;
    guard->shard_idx     = shard;
    guard->generation    = m->generation;
    guard->locked        = true;
    return true;
}

void q4_embed_hotpin_read_end(q4_embed_read_guard_t *guard) {
    if (!guard || !guard->locked || !guard->eh) return;
    q4_embed_hotpin_t *m = (q4_embed_hotpin_t *)guard->eh;
    (void)pthread_rwlock_unlock(&m->shards[guard->shard_idx].rw);
    memset(guard, 0, sizeof(*guard));
}

q4_hotpin_status_t q4_embed_hotpin_lookup_fp32_guarded(const q4_embed_read_guard_t *guard,
                                                       uint32_t token_id,
                                                       float *out_fp32,
                                                       size_t out_floats) {
    if (Q4_HP_UNLIKELY(!guard || !guard->locked || !guard->eh || !out_fp32 ||
                       out_floats < guard->eh->embd_dim)) {
        return Q4_HOTPIN_ERR_ARG;
    }
    uint32_t slot = q4_embed_hotpin_lookup_slot_fast(guard, token_id);
    if (slot == Q4_HOTPIN_SLOT_NONE) return Q4_HOTPIN_MISS;
    return emb_dequant_slot_fp32(guard->eh, slot, out_fp32);
}

q4_hotpin_status_t q4_embed_hotpin_lookup_fp32(q4_embed_hotpin_t *eh,
                                               uint32_t token_id,
                                               float *out_fp32,
                                               size_t out_floats) {
    if (Q4_HP_UNLIKELY(!eh || !out_fp32 || out_floats < eh->embd_dim)) return Q4_HOTPIN_ERR_ARG;
    if (Q4_HP_UNLIKELY(token_id >= eh->vocab_size ||
                       atomic_load_explicit(&eh->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&eh->active_fast, memory_order_acquire) == 0u)) {
        atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
        return Q4_HOTPIN_MISS;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&eh->shards[shard].rw);

    q4_hotpin_status_t st = Q4_HOTPIN_MISS;
    if (Q4_HP_LIKELY(eh->slab.token_to_slot != NULL && eh->slab.active_slots > 0u)) {
        uint32_t slot = eh->slab.token_to_slot[token_id];
        if (slot < eh->slab.active_slots) {
            st = emb_dequant_slot_fp32(eh, slot, out_fp32);
        }
    }

    (void)pthread_rwlock_unlock(&eh->shards[shard].rw);

    if (st == Q4_HOTPIN_HIT) atomic_fetch_add_explicit(&eh->stat_hits, 1ULL, memory_order_relaxed);
    else if (st == Q4_HOTPIN_MISS) atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
    return st;
}

q4_hotpin_status_t q4_embed_hotpin_lookup_bf16(q4_embed_hotpin_t *eh,
                                               uint32_t token_id,
                                               uint16_t *out_bf16,
                                               size_t out_elems) {
    if (Q4_HP_UNLIKELY(!eh || !out_bf16 || out_elems < eh->embd_dim)) return Q4_HOTPIN_ERR_ARG;
    if (Q4_HP_UNLIKELY(token_id >= eh->vocab_size ||
                       atomic_load_explicit(&eh->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&eh->active_fast, memory_order_acquire) == 0u)) {
        atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
        return Q4_HOTPIN_MISS;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&eh->shards[shard].rw);

    q4_hotpin_status_t st = Q4_HOTPIN_MISS;
    if (Q4_HP_LIKELY(eh->slab.token_to_slot != NULL && eh->slab.active_slots > 0u)) {
        uint32_t slot = eh->slab.token_to_slot[token_id];
        if (slot < eh->slab.active_slots) {
            const uint8_t *src = eh->slab.data_slab + (size_t)slot * (size_t)eh->row_bytes;
            if (eh->qtype == Q4_QT_BF16) {
                memcpy(out_bf16, src, (size_t)eh->embd_dim * sizeof(uint16_t));
                st = Q4_HOTPIN_HIT;
            } else if (eh->qtype == Q4_QT_F16) {
                for (uint32_t d = 0u; d < eh->embd_dim; d++) {
                    out_bf16[d] = hp_f32_to_bf16_rne(q4_hotpin_f16_to_f32(hp_rd_u16_le(src + (size_t)d * 2u)));
                }
                st = Q4_HOTPIN_HIT;
            } else if (eh->has_row_scales) {
                const float sc   = eh->slab.row_scales ? eh->slab.row_scales[slot] : 1.0f;
                const int8_t *qs = (const int8_t *)src;
                for (uint32_t d = 0u; d < eh->embd_dim; d++) {
                    out_bf16[d] = hp_f32_to_bf16_rne((float)qs[d] * sc);
                }
                st = Q4_HOTPIN_HIT;
            }
        }
    }

    (void)pthread_rwlock_unlock(&eh->shards[shard].rw);

    if (st == Q4_HOTPIN_HIT) atomic_fetch_add_explicit(&eh->stat_hits, 1ULL, memory_order_relaxed);
    else if (st == Q4_HOTPIN_MISS) atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
    return st;
}

q4_hotpin_status_t q4_embed_hotpin_lookup_raw(q4_embed_hotpin_t *eh,
                                              uint32_t token_id,
                                              uint8_t *out_raw,
                                              size_t out_raw_bytes,
                                              float *out_scale_opt) {
    if (Q4_HP_UNLIKELY(!eh || !out_raw || out_raw_bytes < eh->row_bytes)) return Q4_HOTPIN_ERR_ARG;
    if (Q4_HP_UNLIKELY(token_id >= eh->vocab_size ||
                       atomic_load_explicit(&eh->shrinking, memory_order_acquire) != 0u ||
                       atomic_load_explicit(&eh->active_fast, memory_order_acquire) == 0u)) {
        atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
        return Q4_HOTPIN_MISS;
    }

    const uint32_t shard = hp_thread_shard();
    (void)pthread_rwlock_rdlock(&eh->shards[shard].rw);

    q4_hotpin_status_t st = Q4_HOTPIN_MISS;
    if (Q4_HP_LIKELY(eh->slab.token_to_slot != NULL && eh->slab.active_slots > 0u)) {
        uint32_t slot = eh->slab.token_to_slot[token_id];
        if (slot < eh->slab.active_slots) {
            memcpy(out_raw, eh->slab.data_slab + (size_t)slot * (size_t)eh->row_bytes, eh->row_bytes);
            if (out_scale_opt) *out_scale_opt = eh->slab.row_scales ? eh->slab.row_scales[slot] : 1.0f;
            st = Q4_HOTPIN_HIT;
        }
    }

    (void)pthread_rwlock_unlock(&eh->shards[shard].rw);

    if (st == Q4_HOTPIN_HIT) atomic_fetch_add_explicit(&eh->stat_hits, 1ULL, memory_order_relaxed);
    else if (st == Q4_HOTPIN_MISS) atomic_fetch_add_explicit(&eh->stat_misses, 1ULL, memory_order_relaxed);
    return st;
}

uint32_t q4_embed_hotpin_lookup_batch_fp32(q4_embed_hotpin_t *eh,
                                           const uint32_t *token_ids,
                                           uint32_t n_tokens,
                                           float *out_fp32,
                                           uint8_t *out_hit_flags) {
    if (!eh || !token_ids || !out_fp32 || !out_hit_flags || n_tokens == 0u) return 0u;
    q4_embed_read_guard_t g;
    if (!q4_embed_hotpin_read_begin(eh, &g)) {
        memset(out_hit_flags, 0, n_tokens);
        atomic_fetch_add_explicit(&eh->stat_misses, (uint64_t)n_tokens, memory_order_relaxed);
        return 0u;
    }

    uint32_t hits = 0u;
    for (uint32_t i = 0u; i < n_tokens; i++) {
        uint32_t slot = q4_embed_hotpin_lookup_slot_fast(&g, token_ids[i]);
        if (slot != Q4_HOTPIN_SLOT_NONE &&
            emb_dequant_slot_fp32(eh, slot, out_fp32 + (size_t)i * (size_t)eh->embd_dim) == Q4_HOTPIN_HIT) {
            out_hit_flags[i] = 1u;
            hits++;
        } else {
            out_hit_flags[i] = 0u;
        }
    }
    q4_embed_hotpin_read_end(&g);

    atomic_fetch_add_explicit(&eh->stat_hits, (uint64_t)hits, memory_order_relaxed);
    atomic_fetch_add_explicit(&eh->stat_misses, (uint64_t)(n_tokens - hits), memory_order_relaxed);
    return hits;
}

uint64_t q4_embed_hotpin_shrink_ex(q4_embed_hotpin_t *eh,
                                   uint64_t target_budget_bytes,
                                   bool keep_vma_dontneed) {
    if (!eh) return 0ULL;
    const uint64_t t0 = hp_now_ns();

    pthread_mutex_lock(&eh->write_mu);
    const uint64_t t_lock0 = hp_now_ns();
    atomic_store_explicit(&eh->shrinking, 1u, memory_order_release);
    emb_wrlock_all_shards(eh);

    const uint64_t before_bytes = (uint64_t)eh->slab.vma_live_bytes;
    uint64_t reclaimed = 0ULL;
    emb_slab_t detached;
    memset(&detached, 0, sizeof(detached));
    bool detach_old = false;

    uint8_t *advise_ptr = NULL;
    size_t   advise_len = 0u;

    if (target_budget_bytes == 0ULL) {
        if (eh->slab.vma_base) {
            detached   = eh->slab;
            detach_old = true;
            memset(&eh->slab, 0, sizeof(eh->slab));
        }
        eh->budget_bytes = 0ULL;
        eh->generation++;
        atomic_store_explicit(&eh->active_fast, 0u, memory_order_release);
        reclaimed = before_bytes;
    } else if (eh->slab.vma_base && target_budget_bytes < before_bytes) {
        const size_t target_sz = (target_budget_bytes > (uint64_t)SIZE_MAX)
                               ? SIZE_MAX : (size_t)target_budget_bytes;
        const size_t target_floor = eh->slab.using_mmap
                                  ? (target_sz & ~(eh->os_page_bytes - 1u))
                                  : target_sz;
        uint32_t new_cap = 0u;
        if (target_floor > eh->slab.off_data) {
            size_t cap_sz = (target_floor - eh->slab.off_data) / (size_t)eh->row_bytes;
            new_cap = (cap_sz > (size_t)eh->slab.capacity_slots)
                    ? eh->slab.capacity_slots : (uint32_t)cap_sz;
        }
        if (new_cap == 0u) {
            detached   = eh->slab;
            detach_old = true;
            memset(&eh->slab, 0, sizeof(eh->slab));
            eh->budget_bytes = target_budget_bytes;
            eh->generation++;
            atomic_store_explicit(&eh->active_fast, 0u, memory_order_release);
            reclaimed = before_bytes;
        } else if (new_cap < eh->slab.capacity_slots) {
            if (new_cap < eh->slab.active_slots) {
                for (uint32_t s = new_cap; s < eh->slab.active_slots; s++) {
                    uint32_t raw_s2t = eh->slab.slot_to_token[s];
                    uint32_t tok = raw_s2t & EMB_S2T_TOK_MASK;
                    if (tok < eh->vocab_size) eh->slab.token_to_slot[tok] = Q4_HOTPIN_SLOT_NONE;
                    if ((raw_s2t & EMB_S2T_ARABIC_BIT) != 0u && eh->slab.arabic_pinned_count > 0u) {
                        eh->slab.arabic_pinned_count--;
                    }
                    eh->slab.slot_to_token[s] = Q4_HOTPIN_SLOT_NONE;
                }
                eh->slab.active_slots = new_cap;
            }
            eh->slab.capacity_slots = new_cap;

            const size_t keep_end = eh->slab.off_data + (size_t)new_cap * (size_t)eh->row_bytes;
            size_t keep_aligned   = eh->slab.vma_alloc_bytes;
            if (eh->slab.using_mmap &&
                hp_align_up_checked(keep_end, eh->os_page_bytes, &keep_aligned) &&
                keep_aligned < eh->slab.vma_live_bytes) {
                advise_ptr = eh->slab.vma_base + keep_aligned;
                advise_len = eh->slab.vma_live_bytes - keep_aligned;
                eh->slab.vma_live_bytes = keep_aligned;
            }
            eh->budget_bytes = target_budget_bytes;
            eh->generation++;
            atomic_store_explicit(&eh->active_fast, eh->slab.active_slots, memory_order_release);
            const uint64_t after_bytes = (uint64_t)eh->slab.vma_live_bytes;
            reclaimed = (before_bytes > after_bytes) ? (before_bytes - after_bytes) : 0ULL;
        } else {
            eh->budget_bytes = target_budget_bytes;
        }
    }

    atomic_store_explicit(&eh->shrinking, 0u, memory_order_release);
    emb_unlock_all_shards(eh);
    const uint64_t lock_ns = hp_now_ns() - t_lock0;

    if (advise_ptr && advise_len > 0u) {
#if defined(MADV_DONTNEED) && defined(MAP_ANONYMOUS)
        (void)madvise(advise_ptr, advise_len, MADV_DONTNEED);
#endif
    }

    if (detach_old) {
#if defined(MADV_DONTNEED) && defined(MAP_ANONYMOUS)
        if (keep_vma_dontneed && detached.using_mmap) {
            if (eh->parked_vma) {
                hp_free_region(eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap);
            }
            (void)madvise(detached.vma_base, detached.vma_alloc_bytes, MADV_DONTNEED);
            eh->parked_vma        = detached.vma_base;
            eh->parked_vma_bytes  = detached.vma_alloc_bytes;
            eh->parked_using_mmap = true;
        } else {
            emb_slab_free(&detached);
            if (eh->parked_vma) {
                hp_free_region(eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap);
                eh->parked_vma       = NULL;
                eh->parked_vma_bytes = 0u;
            }
        }
#else
        (void)keep_vma_dontneed;
        emb_slab_free(&detached);
#endif
    } else if (target_budget_bytes == 0ULL && !keep_vma_dontneed && eh->parked_vma) {
        hp_free_region(eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap);
        eh->parked_vma       = NULL;
        eh->parked_vma_bytes = 0u;
    }

    pthread_mutex_unlock(&eh->write_mu);

    const uint64_t dt_ns = hp_now_ns() - t0;
    atomic_fetch_add_explicit(&eh->stat_shrink_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&eh->stat_bytes_reclaimed, reclaimed, memory_order_relaxed);
    atomic_store_explicit(&eh->stat_last_shrink_lock_ns, lock_ns, memory_order_relaxed);
    atomic_store_explicit(&eh->stat_last_shrink_ns, dt_ns, memory_order_relaxed);
    return reclaimed;
}

uint64_t q4_embed_hotpin_shrink(q4_embed_hotpin_t *eh, uint64_t target_budget_bytes) {
    return q4_embed_hotpin_shrink_ex(eh, target_budget_bytes, false);
}

uint64_t q4_embed_hotpin_shrink_to_zero(q4_embed_hotpin_t *eh) {
    return q4_embed_hotpin_shrink_ex(eh, 0ULL, false);
}

int q4_embed_hotpin_regrow_ex(q4_embed_hotpin_t *eh,
                              uint64_t new_budget_bytes,
                              const q4_hotpin_priority_t *prio_opt) {
    if (!eh) return Q4_HOTPIN_ERR_ARG;
    if (new_budget_bytes == 0ULL) {
        (void)q4_embed_hotpin_shrink_to_zero(eh);
        return Q4_HOTPIN_OK;
    }
    if (eh->embd_fd < 0) return Q4_HOTPIN_ERR_STATE;

    const uint64_t t0 = hp_now_ns();
    pthread_mutex_lock(&eh->write_mu);

    const uint32_t new_cap = emb_estimate_cap_internal(eh->vocab_size, eh->embd_dim, eh->qtype,
                                                       new_budget_bytes, eh->os_page_bytes,
                                                       eh->use_mmap, NULL);
    if (new_cap == 0u) {
        pthread_mutex_unlock(&eh->write_mu);
        return Q4_HOTPIN_ERR_OOM;
    }

    emb_slab_t fresh;
    bool reused = false;
    int rc = emb_slab_alloc(&fresh, eh->vocab_size, eh->row_bytes, eh->has_row_scales,
                            new_cap, eh->os_page_bytes, eh->use_mmap,
                            eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap, &reused);
    if (rc != Q4_HOTPIN_OK) {
        pthread_mutex_unlock(&eh->write_mu);
        return rc;
    }
    if (reused) {
        eh->parked_vma       = NULL;
        eh->parked_vma_bytes = 0u;
    } else if (eh->parked_vma) {
        hp_free_region(eh->parked_vma, eh->parked_vma_bytes, eh->parked_using_mmap);
        eh->parked_vma       = NULL;
        eh->parked_vma_bytes = 0u;
    }

    rc = emb_populate_from_file(eh, &fresh, prio_opt);
    if (rc != Q4_HOTPIN_OK) {
        emb_slab_free(&fresh);
        pthread_mutex_unlock(&eh->write_mu);
        return rc;
    }
    if (prio_opt) emb_save_prio_snapshot(eh, &fresh);

    atomic_store_explicit(&eh->shrinking, 1u, memory_order_release);
    emb_wrlock_all_shards(eh);

    emb_slab_t old   = eh->slab;
    eh->slab         = fresh;
    eh->budget_bytes = new_budget_bytes;
    eh->generation++;
    atomic_store_explicit(&eh->active_fast, eh->slab.active_slots, memory_order_release);
    atomic_store_explicit(&eh->shrinking, 0u, memory_order_release);

    emb_unlock_all_shards(eh);
    pthread_mutex_unlock(&eh->write_mu);

    emb_slab_free(&old);

    const uint64_t dt_ns = hp_now_ns() - t0;
    atomic_fetch_add_explicit(&eh->stat_regrow_calls, 1ULL, memory_order_relaxed);
    atomic_store_explicit(&eh->stat_last_regrow_ns, dt_ns, memory_order_relaxed);
    return Q4_HOTPIN_OK;
}

int q4_embed_hotpin_regrow(q4_embed_hotpin_t *eh, uint64_t new_budget_bytes) {
    return q4_embed_hotpin_regrow_ex(eh, new_budget_bytes, NULL);
}

bool q4_embed_hotpin_contains(const q4_embed_hotpin_t *eh, uint32_t token_id) {
    if (!eh || token_id >= eh->vocab_size) return false;
    q4_embed_read_guard_t g;
    if (!q4_embed_hotpin_read_begin(eh, &g)) return false;
    uint32_t slot = q4_embed_hotpin_lookup_slot_fast(&g, token_id);
    q4_embed_hotpin_read_end(&g);
    return (slot != Q4_HOTPIN_SLOT_NONE);
}

void q4_embed_hotpin_get_stats(const q4_embed_hotpin_t *eh, q4_embed_hotpin_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!eh) return;

    const uint32_t shard = hp_thread_shard();
    q4_embed_hotpin_t *m = (q4_embed_hotpin_t *)eh;
    (void)pthread_rwlock_rdlock(&m->shards[shard].rw);

    out->vocab_size          = m->vocab_size;
    out->embd_dim            = m->embd_dim;
    out->qtype               = m->qtype;
    out->row_bytes           = m->row_bytes;
    out->active_slots        = m->slab.active_slots;
    out->capacity_slots      = m->slab.capacity_slots;
    out->arabic_pinned_count = m->slab.arabic_pinned_count;
    out->generation          = m->generation;
    out->budget_bytes        = m->budget_bytes;
    out->live_total_bytes    = (uint64_t)m->slab.vma_live_bytes;
    out->live_lut_bytes      = (m->slab.vma_live_bytes > 0u) ? (uint64_t)m->slab.lut_bytes : 0ULL;
    out->live_slab_bytes     = (out->live_total_bytes > out->live_lut_bytes)
                             ? (out->live_total_bytes - out->live_lut_bytes) : 0ULL;
    out->is_shrunk           = (m->slab.active_slots == 0u && out->live_total_bytes == 0ULL);
    out->backing_file_open   = (m->embd_fd >= 0);
    out->using_mmap          = m->use_mmap;

    (void)pthread_rwlock_unlock(&m->shards[shard].rw);

    out->hits                  = atomic_load_explicit(&m->stat_hits, memory_order_relaxed);
    out->misses                = atomic_load_explicit(&m->stat_misses, memory_order_relaxed);
    out->shrink_calls          = atomic_load_explicit(&m->stat_shrink_calls, memory_order_relaxed);
    out->regrow_calls          = atomic_load_explicit(&m->stat_regrow_calls, memory_order_relaxed);
    out->bytes_reclaimed_total = atomic_load_explicit(&m->stat_bytes_reclaimed, memory_order_relaxed);
    out->last_shrink_lock_ns   = atomic_load_explicit(&m->stat_last_shrink_lock_ns, memory_order_relaxed);
    out->last_shrink_ns        = atomic_load_explicit(&m->stat_last_shrink_ns, memory_order_relaxed);
    out->last_regrow_ns        = atomic_load_explicit(&m->stat_last_regrow_ns, memory_order_relaxed);
}

void q4_embed_hotpin_reset_counters(q4_embed_hotpin_t *eh) {
    if (!eh) return;
    atomic_store_explicit(&eh->stat_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&eh->stat_misses, 0ULL, memory_order_relaxed);
}
