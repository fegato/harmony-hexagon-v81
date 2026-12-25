/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * engram_ufs.c - 0-RAM O_DIRECT multi-threaded UFS reader aligned to include/q4_format.h
 *
 * Reads:
 *   1. Qwen4 20.48B Engram/PLE table:
 *      - Legacy flat-row Q4E1 ("Q4EN", 4,096 B q4_engram_header_t):
 *        BF16 (256 B/row), FP16, F32, Q8_0 (136 B/row), IQ4_NL (72 B/row),
 *        Q4_0 (72 B/row), HVX_Q8_G64 (132 B/row), HVX_FP8_E4M3 (128 B/row + global_scale).
 *      - Wave-3 4 KiB super-page Q4E2 ("Q4E2" v2.0, 4,096 B q4_engram_q4e2_header_t):
 *        ENGRAM_P4K_I8 (70, 31 rows/4K, 0% straddle, 486K-row 64 MiB 4-way CLOCK LRU,
 *        ARMv8.4 NEON q4_engram_i8_row_to_fp32_neon), plus ENGRAM_P4K_Q4_LLOYD (71)
 *        and ENGRAM_P4K_Q4_SYM (72, 62 rows/4K, 906K-row 64 MiB CLOCK LRU).
 *   2. Qwen4 token_embd.weight inside .q4rm (970 MiB BF16, 4,096 B exact row!).
 *
 * Exact 64-bit Qwen4 PLE n-gram hashing (QWEN4_MATH_SPEC.md §4.1-4.2):
 *   - mult[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL }
 *   - 16 consecutive primes >= 10,000,000 (10000019 .. 10000339), sum = 160,003,086
 *   - EOS_ple = 248044 (<|endoftext|>) resets older context; 248046 (<|im_end|>) does NOT!
 *   - Pure 64-bit unsigned integer arithmetic (never cast via float!).
 *
 * Uses O_RDONLY | O_DIRECT with tiny per-worker 4KB-aligned scratch buffers
 * (zero Linux page-cache bloat; VmRSS for 41 GB Engram stays ~0 MB!).
 */
#define _GNU_SOURCE
#include "q4_engram_async.h"
#include "q4_engram_hotpin.h"
#include "q4_runtime.h"
#include "thermal_guard.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

static const uint64_t kDefaultPleMult[3] = {
    Q4_PLE_MULT_0, Q4_PLE_MULT_1, Q4_PLE_MULT_2
};

static const uint64_t kDefaultPleVocab[Q4_PLE_TOTAL_HEADS] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

static const int8_t kIQ4NLValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void q4_engram_default_params(uint64_t out_mult[3],
                              uint64_t out_vocab[Q4_PLE_TOTAL_HEADS],
                              uint64_t out_offsets[Q4_PLE_TOTAL_HEADS]) {
    if (out_mult) memcpy(out_mult, kDefaultPleMult, sizeof(kDefaultPleMult));
    uint64_t acc = 0;
    for (uint32_t i = 0; i < Q4_PLE_TOTAL_HEADS; i++) {
        if (out_vocab)   out_vocab[i]   = kDefaultPleVocab[i];
        if (out_offsets) out_offsets[i] = acc;
        acc += kDefaultPleVocab[i];
    }
}

static inline float fp16_to_fp32_scalar(uint16_t h) {
    /* Exact IEEE-754 binary16 -> binary32 (non-FTZ safe for normals, subnormals, zeros, Inf/NaN). */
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
            const uint32_t two_m24_bits = 0x33800000u; /* 2^-24 exact */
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

#if !defined(__aarch64__) || defined(Q4_NO_ASM)
void q4_engram_i8_row_to_fp32_neon(const int8_t *q128, uint16_t scale_f16, float *dst_f32) {
    const float scale = fp16_to_fp32_scalar(scale_f16);
    for (uint32_t i = 0; i < Q4_ENGRAM_P4K_ROW_DIM; i++) {
        dst_f32[i] = (float)q128[i] * scale;
    }
}

void q4_engram_q4_lloyd_row_to_fp32_neon(const uint8_t *q64, uint16_t scale_f16,
                                         const float *lut16, float *dst_f32) {
    const float scale = fp16_to_fp32_scalar(scale_f16);
    for (uint32_t j = 0; j < Q4_ENGRAM_P4K_Q4_ROW_BYTES; j++) {
        const uint8_t b = q64[j];
        dst_f32[2u * j]      = lut16[b & 0x0Fu] * scale;
        dst_f32[2u * j + 1u] = lut16[(b >> 4) & 0x0Fu] * scale;
    }
}
#endif

static inline uint16_t eng_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t eng_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint32_t       g_eng_crc32_tab[256];
static pthread_once_t g_eng_crc32_once = PTHREAD_ONCE_INIT;

static void eng_crc32_init(void) {
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        g_eng_crc32_tab[i] = c;
    }
}

/* IEEE 802.3 CRC32 matching engram_page4k_crc32 / zlib.crc32. */
static uint32_t eng_crc32(const void *data, size_t len) {
    pthread_once(&g_eng_crc32_once, eng_crc32_init);
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c = g_eng_crc32_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

static void dequant_q4e2_row_to_fp32(const uint8_t *q_ptr, uint16_t scale_f16,
                                     uint32_t qtype, const float *lut16, float *dst) {
    if (qtype == Q4_QT_ENGRAM_P4K_I8) {
        q4_engram_i8_row_to_fp32_neon((const int8_t *)q_ptr, scale_f16, dst);
        return;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD && lut16) {
        q4_engram_q4_lloyd_row_to_fp32_neon(q_ptr, scale_f16, lut16, dst);
        return;
    }
    if (qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        q4_engram_dequant_p4k_q4_sym_neon(q_ptr, scale_f16, dst);
        return;
    }
    memset(dst, 0, Q4_ENGRAM_P4K_ROW_DIM * sizeof(float));
}

static bool validate_q4e2_header(const q4_engram_q4e2_header_t *h, int fd) {
    if (!h) return false;
    if (h->magic != Q4_MAGIC_ENGRAM_P4K ||
        h->version != Q4_ENGRAM_P4K_VERSION ||
        h->header_bytes != sizeof(q4_engram_q4e2_header_t)) {
        return false;
    }
    q4_engram_q4e2_header_t tmp;
    memcpy(&tmp, h, sizeof(tmp));
    tmp.header_crc32 = 0u;
    if (eng_crc32(&tmp, sizeof(tmp)) != h->header_crc32) {
        return false;
    }
    if (h->row_dim != Q4_ENGRAM_P4K_ROW_DIM ||
        h->page_bytes != Q4_ENGRAM_P4K_PAGE_BYTES ||
        (h->data_offset & 4095ULL) != 0ULL ||
        h->data_offset < sizeof(q4_engram_q4e2_header_t) ||
        h->n_rows_active == 0ULL) {
        return false;
    }
    if (h->qtype == Q4_QT_ENGRAM_P4K_I8) {
        if (h->rows_per_page       != Q4_ENGRAM_P4K_I8_ROWS ||
            h->row_bytes           != Q4_ENGRAM_P4K_I8_ROW_BYTES ||
            h->data_region_offset  != Q4_ENGRAM_P4K_I8_DATA_OFFSET ||
            h->data_region_bytes   != Q4_ENGRAM_P4K_I8_DATA_BYTES ||
            h->scale_region_offset != Q4_ENGRAM_P4K_I8_SCALE_OFFSET ||
            h->scale_region_bytes  != Q4_ENGRAM_P4K_I8_SCALE_BYTES ||
            h->trailer_offset      != Q4_ENGRAM_P4K_I8_TRAILER_OFFSET ||
            h->trailer_bytes       != Q4_ENGRAM_P4K_I8_TRAILER_BYTES) {
            return false;
        }
    } else if (h->qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD || h->qtype == Q4_QT_ENGRAM_P4K_Q4_SYM) {
        if (h->rows_per_page       != Q4_ENGRAM_P4K_Q4_ROWS ||
            h->row_bytes           != Q4_ENGRAM_P4K_Q4_ROW_BYTES ||
            h->data_region_offset  != Q4_ENGRAM_P4K_Q4_DATA_OFFSET ||
            h->data_region_bytes   != Q4_ENGRAM_P4K_Q4_DATA_BYTES ||
            h->scale_region_offset != Q4_ENGRAM_P4K_Q4_SCALE_OFFSET ||
            h->scale_region_bytes  != Q4_ENGRAM_P4K_Q4_SCALE_BYTES ||
            h->trailer_offset      != Q4_ENGRAM_P4K_Q4_TRAILER_OFFSET ||
            h->trailer_bytes       != Q4_ENGRAM_P4K_Q4_TRAILER_BYTES) {
            return false;
        }
        if (h->qtype == Q4_QT_ENGRAM_P4K_Q4_LLOYD) {
            for (int li = 0; li < 16; li++) {
                if (!isfinite(h->lut16[li])) return false;
            }
        }
    } else {
        return false;
    }
    if (h->n_rows_active > UINT64_MAX - (uint64_t)(h->rows_per_page - 1u)) return false;
    const uint64_t expected_pages = (h->n_rows_active + (uint64_t)h->rows_per_page - 1ULL) /
                                    (uint64_t)h->rows_per_page;
    if (h->n_pages != expected_pages ||
        h->n_pages > UINT64_MAX / (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES ||
        h->n_rows_padded != h->n_pages * (uint64_t)h->rows_per_page ||
        h->payload_bytes != h->n_pages * (uint64_t)Q4_ENGRAM_P4K_PAGE_BYTES ||
        h->data_offset > UINT64_MAX - h->payload_bytes ||
        h->total_file_bytes != h->data_offset + h->payload_bytes) {
        return false;
    }
    if (h->scale_audit_nan_inf != 0u) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0 || (uint64_t)st.st_size < h->total_file_bytes) {
        return false;
    }
    return true;
}

_Static_assert(offsetof(q4_engram_q4e2_header_t, page_bytes) == 484u,
               "Q4E2 common prefix size mismatch");
_Static_assert(offsetof(q4_engram_header_t, reserved) == 484u,
               "Q4E1 common prefix size mismatch");

static inline float fp8_e4m3_to_fp32_scalar(uint8_t b) {
    /* OCP FP8 E4M3FN: bias=7, 0x7F/0xFF = NaN -> map NaN to 0 */
    uint32_t s = (b >> 7) & 1u;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    float v;
    if (e == 0) {
        v = ldexpf((float)m, -9); /* subnormal: m * 2^-3 * 2^-6 */
    } else if (e == 15 && m == 7) {
        v = 0.0f;
    } else {
        v = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -v : v;
}

static void dequant_row_to_fp32(const uint8_t *src, uint32_t qtype,
                                uint32_t dim, float global_scale, float *dst) {
    switch (qtype) {
        case Q4_QT_BF16:
            q4_bf16_to_fp32((const uint16_t *)src, dst, dim);
            break;
        case Q4_QT_F16: {
            const uint16_t *h = (const uint16_t *)src;
            for (uint32_t i = 0; i < dim; i++) dst[i] = fp16_to_fp32_scalar(h[i]);
            break;
        }
        case Q4_QT_F32:
            memcpy(dst, src, dim * sizeof(float));
            break;
        case Q4_QT_Q8_0:
            q4_engram_dequant_q8_0_neon(src, dim, dst);
            break;
        case Q4_QT_Q4_0:
            q4_engram_dequant_q4_0_neon(src, dim, dst);
            break;
        case Q4_QT_IQ4_NL: {
            uint32_t nb = dim / 32u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = src + b * 18u;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = fp16_to_fp32_scalar(dh);
                const uint8_t *qs = blk + 2;
                float *out = dst + b * 32u;
                for (int j = 0; j < 16; j++) {
                    out[j]      = d * (float)kIQ4NLValues[qs[j] & 0x0Fu];
                    out[j + 16] = d * (float)kIQ4NLValues[qs[j] >> 4];
                }
            }
            break;
        }
        case Q4_QT_HVX_Q8_G64:
            q4_engram_dequant_hvx_q8_g64_neon(src, dim, global_scale, dst);
            break;
        case Q4_QT_HVX_FP8_E4M3: {
            float gs = (global_scale > 0.0f) ? global_scale : 1.0f;
            for (uint32_t i = 0; i < dim; i++) dst[i] = fp8_e4m3_to_fp32_scalar(src[i]) * gs;
            break;
        }
        default:
            memset(dst, 0, dim * sizeof(float));
            break;
    }
}

bool q4_odirect_verify_fd(const char *path, int od_fd) {
    if (!path || !path[0] || od_fd < 0) return false;
    const size_t align = q4_page_align_bytes();
    struct stat st;
    if (fstat(od_fd, &st) != 0 || !S_ISREG(st.st_mode)) return false;
    int bfd = open(path, O_RDONLY);
    if (bfd < 0) return false;
    if (st.st_size < 4096) {
        close(bfd);
        return true;
    }
    const size_t blk = ((uint64_t)st.st_size >= (uint64_t)align) ? align : 4096u;
    const uint64_t mask = (uint64_t)(blk - 1u);
    off_t off = (off_t)(((uint64_t)(st.st_size / 2)) & ~mask);
    if ((uint64_t)off + (uint64_t)blk > (uint64_t)st.st_size) off = 0;

    void *obuf = NULL;
    uint8_t *bbuf = (uint8_t *)malloc(blk);
    bool ok = false;
    if (bbuf && posix_memalign(&obuf, align, blk) == 0 && obuf) {
        ssize_t r1 = pread(od_fd, obuf, blk, off);
        ssize_t r2 = pread(bfd, bbuf, blk, off);
        if (r1 == (ssize_t)blk && r2 == (ssize_t)blk && memcmp(obuf, bbuf, blk) == 0) {
            ok = true;
        }
    }
    free(obuf);
    free(bbuf);
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(bfd, off, (off_t)blk, POSIX_FADV_DONTNEED);
#endif
    close(bfd);
    return ok;
}

static int open_odirect(const char *path, bool *out_odirect) {
    *out_odirect = false;
#if O_DIRECT != 0
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        if (q4_odirect_verify_fd(path, fd)) {
            *out_odirect = true;
            return fd;
        }
        fprintf(stderr, "[engram_ufs] WARNING: O_DIRECT %zu-byte self-test mismatch on '%s' "
                "(Android FUSE/MediaProvider hazard); falling back to buffered+DONTNEED\n",
                q4_page_align_bytes(), path);
        close(fd);
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
        return -1;
    }
    if (errno == EINVAL || errno == EPERM || errno == ENOTSUP) {
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
    }
    return -1;
#else
    return open(path, O_RDONLY);
#endif
}

int q4_engram_verify_odirect_file(const char *path) {
    if (!path || !path[0]) return -1;
#if O_DIRECT != 0
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        bool ok = q4_odirect_verify_fd(path, fd);
        close(fd);
        return ok ? 1 : -1;
    }
    if (errno == EINVAL || errno == EPERM || errno == ENOTSUP) {
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
            close(fd);
            return 0;
        }
    }
    return -1;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    close(fd);
    return 0;
#endif
}

static ssize_t pread_aligned(int fd, bool o_direct,
                             uint64_t byte_off, uint32_t byte_len,
                             uint8_t *scratch, size_t scratch_cap,
                             const uint8_t **out_slice,
                             uint64_t *out_ufs_bytes) {
    if (byte_len == 0u || byte_off > UINT64_MAX - (uint64_t)byte_len ||
        byte_off > UINT64_MAX - 8191ULL) return -1;
    uint64_t a_off  = byte_off & ~4095ULL;
    size_t   in_off = (size_t)(byte_off - a_off);
    size_t   a_len  = (in_off + byte_len + 4095u) & ~4095u;
    if (a_len > scratch_cap) return -1;

    ssize_t got = pread(fd, scratch, a_len, (off_t)a_off);
    if (got < 0 || (size_t)got < in_off + byte_len) return -1;
#if defined(POSIX_FADV_DONTNEED)
    if (!o_direct) {
        (void)posix_fadvise(fd, (off_t)a_off, (off_t)a_len, POSIX_FADV_DONTNEED);
    }
#endif
    *out_slice = scratch + in_off;
    if (out_ufs_bytes) *out_ufs_bytes += (uint64_t)got;
    return (ssize_t)byte_len;
}

#define Q4_ENG_MAX_JOBS        8
#define Q4_ENG_JOB_INLINE_BASE 1024 /* #811: lock-free completed inline job IDs [1024..101024] */
#define Q4_ENG_INLINE_MAX_ROWS 256u /* #811: max rows eligible for calling-thread cache fast-path (K<=16) */
#define Q4_ENG_LRU_NONE        0xFFFFFFFFu

typedef struct eng_lru_entry {
    uint64_t row_id;
    uint32_t lru_prev;
    uint32_t lru_next;
    uint32_t hash_next;
    uint8_t  valid;
    uint8_t  pad[3];
} eng_lru_entry_t;

typedef struct eng_p4k_item {
    uint64_t page_idx;
    uint32_t slot_idx;
    uint32_t out_idx;
} eng_p4k_item_t;

typedef struct eng_p4k_group {
    uint64_t page_idx;
    uint32_t start;
    uint32_t count;
} eng_p4k_group_t;

static int cmp_eng_p4k_item(const void *a, const void *b) {
    const eng_p4k_item_t *x = (const eng_p4k_item_t *)a;
    const eng_p4k_item_t *y = (const eng_p4k_item_t *)b;
    if (x->page_idx < y->page_idx) return -1;
    if (x->page_idx > y->page_idx) return 1;
    if (x->slot_idx < y->slot_idx) return -1;
    if (x->slot_idx > y->slot_idx) return 1;
    return 0;
}

typedef struct eng_job {
    bool            active;
    bool            done;
    uint32_t        in_flight;      /* workers currently referencing this slot outside ctx->mu */
    _Atomic int     err;
    bool            use_cache;      /* true iff reading main Engram table w/ LRU/CLOCK enabled */
    bool            is_q4e2;        /* true iff reading Q4E2 4 KiB super-page container */
    bool            q4e2_page_crc32;/* verify trailing IEEE CRC32 on every 4K page read */
    uint32_t        q4e2_rpp;       /* 31 (I8) or 62 (Q4) */
    uint32_t        q4e2_scale_off; /* 3968 */
    const float    *q4e2_lut16;     /* Q4_LLOYD codebook pointer (inside ctx->q4e2_hdr) */
    uint64_t       *row_ids;        /* normalized input row IDs [n_rows] */
    size_t         *unique_indices; /* canonical output indices to fetch [n_unique] */
    size_t         *dup_src;        /* SIZE_MAX if unique, else canonical first idx [n_rows] */
    eng_p4k_item_t  *p4k_items;     /* #442: offset-sorted unique rows for Q4E2 prefill (K>=16) */
    eng_p4k_group_t *p4k_groups;    /* #442: grouped unique 4 KiB page reads (ascending LBA) */
    q4_engram_coalesced_run_t *p4k_runs; /* #1689 D6c: 16 KB-gap -> 128 KB coalesced O_DIRECT runs */
    size_t          n_rows;
    size_t          n_unique;
    size_t          n_work;         /* total work items: n_p4k_groups if p4k_groups!=NULL else n_unique */
    _Atomic size_t  next_idx;
    _Atomic size_t  completed;
    float          *out_fp32;
    uint8_t        *out_raw;
    int             fd;
    bool            o_direct;
    uint64_t        data_offset;
    uint64_t        num_rows_max;
    uint32_t        qtype;
    uint32_t        dim;
    uint32_t        row_bytes;
    uint32_t        row_stride;
    float           global_scale;
    const float    *row_scales;       /* Wave-12: optional per-row FP32 scales for 2-plane int8-row2048 embd */
    size_t          img_pad_save_tok; /* #260: SIZE_MAX or token idx with (248056,248056,248056) */
    size_t          vid_pad_save_tok; /* v47 F4: SIZE_MAX or token idx with (248057,248057,248057) */
    uint32_t        max_workers;      /* #401: 0 = all workers, >0 = restrict to tid < max_workers */
    uint64_t        submit_ns;        /* #401: submission timestamp for exact overlap accounting */
    uint64_t        done_ns;          /* #401: completion timestamp for exact overlap accounting */
} eng_job_t;

struct q4_engram_ctx {
    int                     fd;
    bool                    o_direct;
    bool                    is_q4e2;
    bool                    q4e2_page_crc32;
    q4_engram_header_t      hdr;
    q4_engram_q4e2_header_t q4e2_hdr;

    /* Optional attached token_embd.weight inside .q4rm (0-RAM O_DIRECT) */
    int                embd_fd;
    bool               embd_o_direct;
    uint64_t           embd_offset;
    uint32_t           embd_vocab;
    uint32_t           embd_dim;
    uint32_t           embd_qtype;
    uint32_t           embd_row_bytes;
    uint32_t           embd_row_stride;
    float              embd_scale;       /* Wave-12: 2^-scale_exp_bias for Q8_G64/FP8 (default 1.0f) */
    float             *embd_row_scales;  /* Wave-12: optional [embd_vocab] FP32 scales for 2-plane int8-row2048 */
    char              *embd_path_copy;   /* V8: backing file path for optional embed_tokens hot-pin */
    q4_embed_hotpin_t *embd_hotpin;      /* V8: optional elastic direct-mapped embed_tokens hot-pin */
    pthread_mutex_t    embd_mu;
    uint8_t           *embd_scratch;
    size_t             embd_scratch_size;

    /* #260: 1-entry cache for repeated (<|image_pad|>=248056)^3 interior PLE lookup (j>=2) */
    bool               img_pad_rids_valid;
    uint64_t           img_pad_rids[Q4_PLE_TOTAL_HEADS];
    bool               img_pad_val_valid;
    float              img_pad_val[Q4_PLE_TOTAL_DIM];

    /* v47 F4: 1-entry cache (8.1 KiB) for repeated (<|video_pad|>=248057)^3 interior PLE lookup */
    bool               vid_pad_rids_valid;
    uint64_t           vid_pad_rids[Q4_PLE_TOTAL_HEADS];
    bool               vid_pad_val_valid;
    float              vid_pad_val[Q4_PLE_TOTAL_DIM];

    /* Optional bounded raw-row cache (--engram-lru-mb / --engram-cache-mb, 0 = strict 0-RAM):
     *   - Q4E1 (!is_q4e2): exact doubly-linked LRU under cache_mu
     *   - Q4E2 (is_q4e2):  Harmony V8 live elastic 8-way packed-nibble PLE LRU (`q4_ple_row_lru_t`,
     *                      src/q4_engram_hotpin.c): single-VMA mmap, 74 B/slot Q4 / 138 B/slot I8,
     *                      Q4WS v1 warm-seed support, <0.5 ms shrink-to-0B, 0 TSan races! */
    pthread_mutex_t    cache_mu;
    eng_lru_entry_t   *lru_entries;
    uint8_t           *lru_data;
    uint32_t          *lru_buckets;
    uint32_t           lru_bucket_mask;
    uint32_t           lru_cap;
    uint32_t           lru_used;
    uint32_t           lru_head;
    uint32_t           lru_tail;
    uint32_t           lru_row_bytes;
    size_t             lru_alloc_bytes;

    q4_ple_row_lru_t  *ple_lru;            /* Immutable after open for Q4E2; self-synchronized */
    _Atomic uint64_t   stat_warmseed_rows; /* Rows pre-populated via Q4WS v1 warm-seed */
    _Atomic bool       warmseed_loaded;    /* True iff Q4WS v1 warm-seed is resident in ple_lru */

    int                num_threads;
    pthread_t          threads[Q4_MAX_IO_THREADS];
    uint8_t           *scratch[Q4_MAX_IO_THREADS];
    uint8_t           *coalesce_buf[Q4_MAX_IO_THREADS]; /* #1689 D6c: lazy 128 KiB aligned bounce buffer */
    size_t             scratch_size;
    pthread_mutex_t    mu;
    pthread_cond_t     cv_work;
    pthread_cond_t     cv_done;
    bool               stop;

    eng_job_t          jobs[Q4_ENG_MAX_JOBS];
    uint32_t           job_cursor;

    _Atomic uint64_t   stat_lookups;
    _Atomic uint64_t   stat_rows;
    _Atomic uint64_t   stat_ufs_bytes;
    _Atomic uint64_t   stat_wait_ns;
    _Atomic uint64_t   stat_dedup_saved;
    _Atomic uint64_t   stat_page_dedup_saved;
    _Atomic uint64_t   stat_coalesced_runs;
    _Atomic uint64_t   stat_coalesced_reads_saved;
    _Atomic uint64_t   stat_bonus_prefetches;
    _Atomic uint64_t   stat_cache_hits;
    _Atomic uint64_t   stat_cache_misses;
    _Atomic uint64_t   stat_inline_fast_jobs;
    q4_demand_priority_gate_t demand_gate; /* Non-spinning atomic + condvar demand-priority gate */
};

static inline uint64_t eng_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

uint32_t q4_engram_lru8_nibble_promote(uint32_t lru32, uint32_t way) {
    return q4_ple_lru8_promote(lru32, way);
}

uint32_t q4_engram_lru8_nibble_victim(uint32_t lru32) {
    return q4_ple_lru8_victim(lru32);
}

static inline void eng_lru_unlink(q4_engram_ctx_t *ctx, uint32_t id) {
    eng_lru_entry_t *e = &ctx->lru_entries[id];
    if (e->lru_prev != Q4_ENG_LRU_NONE) ctx->lru_entries[e->lru_prev].lru_next = e->lru_next;
    else ctx->lru_head = e->lru_next;
    if (e->lru_next != Q4_ENG_LRU_NONE) ctx->lru_entries[e->lru_next].lru_prev = e->lru_prev;
    else ctx->lru_tail = e->lru_prev;
    e->lru_prev = e->lru_next = Q4_ENG_LRU_NONE;
}

static inline void eng_lru_push_front(q4_engram_ctx_t *ctx, uint32_t id) {
    eng_lru_entry_t *e = &ctx->lru_entries[id];
    e->lru_prev = Q4_ENG_LRU_NONE;
    e->lru_next = ctx->lru_head;
    if (ctx->lru_head != Q4_ENG_LRU_NONE) ctx->lru_entries[ctx->lru_head].lru_prev = id;
    else ctx->lru_tail = id;
    ctx->lru_head = id;
}

static inline void eng_lru_hash_remove(q4_engram_ctx_t *ctx, uint32_t id) {
    uint32_t b = (uint32_t)(eng_hash_u64(ctx->lru_entries[id].row_id) & ctx->lru_bucket_mask);
    uint32_t *pp = &ctx->lru_buckets[b];
    while (*pp != Q4_ENG_LRU_NONE) {
        if (*pp == id) {
            *pp = ctx->lru_entries[id].hash_next;
            ctx->lru_entries[id].hash_next = Q4_ENG_LRU_NONE;
            return;
        }
        pp = &ctx->lru_entries[*pp].hash_next;
    }
}

static bool eng_lru_get(q4_engram_ctx_t *ctx, uint64_t row_id, uint8_t *dst_raw, uint32_t row_bytes) {
    pthread_mutex_lock(&ctx->cache_mu);
    if (ctx->lru_cap == 0 || row_bytes != ctx->lru_row_bytes) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return false;
    }
    uint32_t b = (uint32_t)(eng_hash_u64(row_id) & ctx->lru_bucket_mask);
    uint32_t cur = ctx->lru_buckets[b];
    while (cur != Q4_ENG_LRU_NONE) {
        if (ctx->lru_entries[cur].valid && ctx->lru_entries[cur].row_id == row_id) {
            memcpy(dst_raw, ctx->lru_data + (size_t)cur * row_bytes, row_bytes);
            if (cur != ctx->lru_head) {
                eng_lru_unlink(ctx, cur);
                eng_lru_push_front(ctx, cur);
            }
            pthread_mutex_unlock(&ctx->cache_mu);
            return true;
        }
        cur = ctx->lru_entries[cur].hash_next;
    }
    pthread_mutex_unlock(&ctx->cache_mu);
    return false;
}

static void eng_lru_put(q4_engram_ctx_t *ctx, uint64_t row_id, const uint8_t *src_raw, uint32_t row_bytes) {
    pthread_mutex_lock(&ctx->cache_mu);
    if (ctx->lru_cap == 0 || row_bytes != ctx->lru_row_bytes) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return;
    }
    uint32_t b = (uint32_t)(eng_hash_u64(row_id) & ctx->lru_bucket_mask);
    uint32_t cur = ctx->lru_buckets[b];
    while (cur != Q4_ENG_LRU_NONE) {
        if (ctx->lru_entries[cur].valid && ctx->lru_entries[cur].row_id == row_id) {
            if (cur != ctx->lru_head) {
                eng_lru_unlink(ctx, cur);
                eng_lru_push_front(ctx, cur);
            }
            pthread_mutex_unlock(&ctx->cache_mu);
            return;
        }
        cur = ctx->lru_entries[cur].hash_next;
    }
    uint32_t slot;
    if (ctx->lru_used < ctx->lru_cap) {
        slot = ctx->lru_used++;
    } else {
        slot = ctx->lru_tail;
        eng_lru_unlink(ctx, slot);
        eng_lru_hash_remove(ctx, slot);
    }
    eng_lru_entry_t *e = &ctx->lru_entries[slot];
    e->row_id    = row_id;
    e->valid     = 1;
    e->hash_next = ctx->lru_buckets[b];
    ctx->lru_buckets[b] = slot;
    memcpy(ctx->lru_data + (size_t)slot * row_bytes, src_raw, row_bytes);
    eng_lru_push_front(ctx, slot);
    pthread_mutex_unlock(&ctx->cache_mu);
}

typedef struct eng_worker_arg {
    q4_engram_ctx_t *ctx;
    int tid;
} eng_worker_arg_t;

static void *engram_worker_main(void *p) {
    eng_worker_arg_t *wa = (eng_worker_arg_t *)p;
    q4_engram_ctx_t *ctx = wa->ctx;
    const uint32_t my_tid = (uint32_t)wa->tid;
    uint8_t *scratch = ctx->scratch[wa->tid];
    size_t scap = ctx->scratch_size;
    free(wa);
    if (!scratch) return NULL;
    (void)q4_thread_pin_non_prime(true);

    for (;;) {
        eng_job_t *job = NULL;
        pthread_mutex_lock(&ctx->mu);
        for (;;) {
            eng_job_t *bg_job = NULL;
            for (int i = 0; i < Q4_ENG_MAX_JOBS; i++) {
                eng_job_t *j = &ctx->jobs[i];
                if (j->active && !j->done &&
                    (j->max_workers == 0u || my_tid < j->max_workers) &&
                    atomic_load_explicit(&j->next_idx, memory_order_relaxed) < j->n_work) {
                    if (j->max_workers == 0u) {
                        job = j;
                        break;
                    }
                    if (!bg_job) bg_job = j;
                }
            }
            if (!job) job = bg_job;
            if (job) {
                job->in_flight++;
                break;
            }
            if (ctx->stop) break;
            pthread_cond_wait(&ctx->cv_work, &ctx->mu);
        }
        pthread_mutex_unlock(&ctx->mu);
        if (!job && ctx->stop) break;
        if (!job) continue;

        const bool is_demand_job = (job->max_workers == 0u);
        if (is_demand_job) {
            q4_demand_gate_enter(&ctx->demand_gate);
        }

        for (;;) {
            if (!is_demand_job && q4_demand_gate_prefetch_should_yield(&ctx->demand_gate)) {
                (void)q4_demand_gate_wait_if_demand(&ctx->demand_gate, 5u);
            }
            size_t uidx = atomic_fetch_add_explicit(&job->next_idx, 1, memory_order_relaxed);
            if (uidx >= job->n_work) break;

            if (job->p4k_groups && job->p4k_runs) {
                /* #1689 D6c: 16 KB-gap -> 128 KB coalesced O_DIRECT multi-page Q4E2 read!
                 * Merges nearby unique 4 KiB pages (gap <= 16 KB, span <= 128 KB) into 1 pread(). */
                const q4_engram_coalesced_run_t *run = &job->p4k_runs[uidx];
                const uint32_t ng_run = (run->n_groups <= 32u) ? run->n_groups : 32u;
                uint64_t grp_hit_bits[32];
                uint8_t  grp_has_miss[32];
                uint32_t total_rows_run = 0u;
                uint32_t total_hits_run = 0u;
                uint32_t total_miss_run = 0u;
                uint32_t n_miss_grps    = 0u;
                uint32_t first_miss_k   = 32u;
                uint32_t last_miss_k    = 0u;

                for (uint32_t k = 0u; k < ng_run; k++) {
                    const eng_p4k_group_t *g = &job->p4k_groups[run->first_group + k];
                    uint64_t hbits = 0ULL;
                    uint32_t g_miss = 0u;
                    total_rows_run += g->count;
                    for (uint32_t m = 0u; m < g->count; m++) {
                        const eng_p4k_item_t *it = &job->p4k_items[g->start + m];
                        const size_t idx = (size_t)it->out_idx;
                        uint16_t sc = 0u;
                        if (job->use_cache && m < 64u && ctx->ple_lru &&
                            q4_ple_row_lru_lookup_raw(ctx->ple_lru, job->row_ids[idx], scratch, scap, &sc) == Q4_HOTPIN_HIT) {
                            hbits |= (1ULL << m);
                            total_hits_run++;
                            if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, scratch, job->row_bytes);
                            if (job->out_fp32) {
                                dequant_q4e2_row_to_fp32(scratch, sc, job->qtype,
                                                         job->q4e2_lut16, job->out_fp32 + idx * job->dim);
                            }
                        } else {
                            g_miss++;
                        }
                    }
                    grp_hit_bits[k] = hbits;
                    grp_has_miss[k] = (g_miss > 0u) ? 1u : 0u;
                    total_miss_run += g_miss;
                    if (g_miss > 0u) {
                        if (first_miss_k == 32u) first_miss_k = k;
                        last_miss_k = k;
                        n_miss_grps++;
                    }
                }
                if (total_hits_run > 0u) {
                    atomic_fetch_add_explicit(&ctx->stat_cache_hits, (uint64_t)total_hits_run, memory_order_relaxed);
                }
                if (n_miss_grps > 0u) {
                    if (job->use_cache && total_miss_run > 0u) {
                        atomic_fetch_add_explicit(&ctx->stat_cache_misses, (uint64_t)total_miss_run, memory_order_relaxed);
                    }
                    const uint64_t span_start = job->p4k_groups[run->first_group + first_miss_k].page_idx;
                    const uint64_t span_end   = job->p4k_groups[run->first_group + last_miss_k].page_idx;
                    const uint32_t span_pages = (uint32_t)(span_end - span_start + 1ULL);
                    const size_t   read_bytes = (size_t)span_pages * Q4_ENGRAM_P4K_PAGE_BYTES;
                    uint8_t *rbuf = scratch;
                    if (span_pages > 1u) {
                        if (!ctx->coalesce_buf[my_tid]) {
                            void *cb = NULL;
                            size_t pa = q4_page_align_bytes();
                            if (pa < Q4_ENGRAM_P4K_PAGE_BYTES) pa = Q4_ENGRAM_P4K_PAGE_BYTES;
                            if (posix_memalign(&cb, pa, Q4_ENGRAM_COALESCE_MAX_SPAN_BYTES) == 0 && cb) {
                                ctx->coalesce_buf[my_tid] = (uint8_t *)cb;
                            }
                        }
                        if (ctx->coalesce_buf[my_tid] && read_bytes <= Q4_ENGRAM_COALESCE_MAX_SPAN_BYTES) {
                            rbuf = ctx->coalesce_buf[my_tid];
                        } else {
                            rbuf = NULL;
                        }
                    }

                    bool span_ok = false;
                    uint8_t *miss_page_ptrs[32];
                    memset(miss_page_ptrs, 0, sizeof(miss_page_ptrs));
                    if (rbuf) {
                        uint64_t miss_pages[32];
                        uint8_t *miss_bufs[32];
                        size_t n_mp = 0u;
                        for (uint32_t k = first_miss_k; k <= last_miss_k; k++) {
                            if (!grp_has_miss[k]) continue;
                            const eng_p4k_group_t *g = &job->p4k_groups[run->first_group + k];
                            miss_pages[n_mp]  = g->page_idx;
                            miss_bufs[n_mp]   = rbuf + n_mp * Q4_ENGRAM_P4K_PAGE_BYTES;
                            miss_page_ptrs[k] = miss_bufs[n_mp];
                            n_mp++;
                        }
                        if (n_mp > 1u) {
                            uint8_t *gap_ptr = (n_mp < 32u) ? (rbuf + n_mp * Q4_ENGRAM_P4K_PAGE_BYTES) : NULL;
                            size_t   gap_cap = (n_mp < 32u) ? ((32u - n_mp) * Q4_ENGRAM_P4K_PAGE_BYTES) : 0u;
                            q4_engram_preadv_stats_t pv_st;
                            if (q4_engram_preadv_pages(
                                    job->fd, job->o_direct, job->data_offset,
                                    miss_pages, n_mp, miss_bufs, gap_ptr, gap_cap,
                                    Q4_ENGRAM_COALESCE_MAX_GAP_BYTES / Q4_ENGRAM_P4K_PAGE_BYTES,
                                    Q4_ENGRAM_COALESCE_MAX_SPAN_BYTES / Q4_ENGRAM_P4K_PAGE_BYTES,
                                    &pv_st) == Q4_ENGRAM_ASYNC_OK) {
                                span_ok = true;
                                atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, pv_st.bytes_read, memory_order_relaxed);
                                if (pv_st.pages_coalesced > 0ULL) {
                                    atomic_fetch_add_explicit(&ctx->stat_coalesced_runs, pv_st.syscalls, memory_order_relaxed);
                                    atomic_fetch_add_explicit(&ctx->stat_coalesced_reads_saved,
                                                              pv_st.pages_coalesced, memory_order_relaxed);
                                }
                            }
                        } else if (n_mp == 1u) {
                            const uint64_t span_off = job->data_offset + (span_start << 12);
                            ssize_t got = pread(job->fd, rbuf, read_bytes, (off_t)span_off);
                            if (got == (ssize_t)read_bytes) {
                                span_ok = true;
                                atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, (uint64_t)got, memory_order_relaxed);
#if defined(POSIX_FADV_DONTNEED)
                                if (!job->o_direct) {
                                    (void)posix_fadvise(job->fd, (off_t)span_off, (off_t)read_bytes, POSIX_FADV_DONTNEED);
                                }
#endif
                            }
                        }
                    }

                    for (uint32_t k = first_miss_k; k <= last_miss_k; k++) {
                        if (!grp_has_miss[k]) continue;
                        const eng_p4k_group_t *g = &job->p4k_groups[run->first_group + k];
                        const uint8_t *pg_ptr = NULL;
                        bool page_ok = false;
                        if (span_ok && miss_page_ptrs[k]) {
                            pg_ptr  = miss_page_ptrs[k];
                            page_ok = true;
                        } else if (scratch) {
                            /* Fallback to individual 4 KiB pread if coalesced bounce allocation failed */
                            const uint64_t poff = job->data_offset + (g->page_idx << 12);
                            ssize_t got = pread(job->fd, scratch, Q4_ENGRAM_P4K_PAGE_BYTES, (off_t)poff);
                            if (got == (ssize_t)Q4_ENGRAM_P4K_PAGE_BYTES) {
                                atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, (uint64_t)got, memory_order_relaxed);
                                pg_ptr  = scratch;
                                page_ok = true;
#if defined(POSIX_FADV_DONTNEED)
                                if (!job->o_direct) {
                                    (void)posix_fadvise(job->fd, (off_t)poff,
                                                        (off_t)Q4_ENGRAM_P4K_PAGE_BYTES, POSIX_FADV_DONTNEED);
                                }
#endif
                            }
                        }
                        if (page_ok && pg_ptr && job->q4e2_page_crc32) {
                            const uint32_t stored = eng_rd_u32_le(pg_ptr + (Q4_ENGRAM_P4K_PAGE_BYTES - 4u));
                            const uint32_t calc   = eng_crc32(pg_ptr, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
                            if (stored != calc) page_ok = false;
                        }
                        for (uint32_t m = 0u; m < g->count; m++) {
                            if (m < 64u && (grp_hit_bits[k] & (1ULL << m))) continue;
                            const eng_p4k_item_t *it = &job->p4k_items[g->start + m];
                            const size_t idx = (size_t)it->out_idx;
                            if (!page_ok || !pg_ptr) {
                                atomic_store_explicit(&job->err, -1, memory_order_release);
                                if (job->out_fp32) memset(job->out_fp32 + idx * job->dim, 0, job->dim * sizeof(float));
                                if (job->out_raw)  memset(job->out_raw + idx * job->row_bytes, 0, job->row_bytes);
                            } else {
                                const uint8_t *slice = pg_ptr + (size_t)it->slot_idx * (size_t)job->row_bytes;
                                const uint16_t sc    = eng_rd_u16_le(pg_ptr + job->q4e2_scale_off + ((size_t)it->slot_idx << 1));
                                if (job->use_cache && ctx->ple_lru) {
                                    (void)q4_ple_row_lru_insert_raw(ctx->ple_lru, job->row_ids[idx], slice, sc);
                                }
                                if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, slice, job->row_bytes);
                                if (job->out_fp32) {
                                    dequant_q4e2_row_to_fp32(slice, sc, job->qtype,
                                                             job->q4e2_lut16, job->out_fp32 + idx * job->dim);
                                }
                            }
                        }
                    }
                }
                atomic_fetch_add_explicit(&ctx->stat_rows, (uint64_t)total_rows_run, memory_order_relaxed);
                size_t done_cnt = atomic_fetch_add_explicit(&job->completed, 1, memory_order_release) + 1;
                if (done_cnt == job->n_work) {
                    uint64_t t_done = q4_now_ns();
                    pthread_mutex_lock(&ctx->mu);
                    job->done_ns = t_done;
                    job->done = true;
                    pthread_cond_broadcast(&ctx->cv_done);
                    pthread_mutex_unlock(&ctx->mu);
                }
                continue;
            }

            if (job->p4k_groups) {
                /* #442 (q4elite MIT): Q4E2 prefill (K>=16) offset-sorted 4 KiB page-grouped path.
                 * Each unique 4 KiB page is pread(O_DIRECT) AT MOST ONCE across all missed rows
                 * sharing that page, in strictly ascending LBA order! */
                const eng_p4k_group_t *g = &job->p4k_groups[uidx];
                uint64_t hit_bits = 0ULL;
                uint32_t n_hits = 0u, n_misses = 0u;
                for (uint32_t m = 0u; m < g->count; m++) {
                    const eng_p4k_item_t *it = &job->p4k_items[g->start + m];
                    const size_t idx = (size_t)it->out_idx;
                    uint16_t sc = 0u;
                    if (job->use_cache && m < 64u && ctx->ple_lru &&
                        q4_ple_row_lru_lookup_raw(ctx->ple_lru, job->row_ids[idx], scratch, scap, &sc) == Q4_HOTPIN_HIT) {
                        hit_bits |= (1ULL << m);
                        n_hits++;
                        if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, scratch, job->row_bytes);
                        if (job->out_fp32) {
                            dequant_q4e2_row_to_fp32(scratch, sc, job->qtype,
                                                     job->q4e2_lut16, job->out_fp32 + idx * job->dim);
                        }
                    } else {
                        n_misses++;
                    }
                }
                if (n_hits > 0u) {
                    atomic_fetch_add_explicit(&ctx->stat_cache_hits, (uint64_t)n_hits, memory_order_relaxed);
                }
                if (n_misses > 0u) {
                    if (job->use_cache) {
                        atomic_fetch_add_explicit(&ctx->stat_cache_misses, (uint64_t)n_misses, memory_order_relaxed);
                    }
                    const uint64_t page_off = job->data_offset + (g->page_idx << 12);
                    ssize_t got = pread(job->fd, scratch, Q4_ENGRAM_P4K_PAGE_BYTES, (off_t)page_off);
                    bool page_ok = (got == (ssize_t)Q4_ENGRAM_P4K_PAGE_BYTES);
                    if (page_ok) {
                        atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, (uint64_t)got, memory_order_relaxed);
#if defined(POSIX_FADV_DONTNEED)
                        if (!job->o_direct) {
                            (void)posix_fadvise(job->fd, (off_t)page_off,
                                                (off_t)Q4_ENGRAM_P4K_PAGE_BYTES, POSIX_FADV_DONTNEED);
                        }
#endif
                        if (job->q4e2_page_crc32) {
                            const uint32_t stored = eng_rd_u32_le(scratch + (Q4_ENGRAM_P4K_PAGE_BYTES - 4u));
                            const uint32_t calc   = eng_crc32(scratch, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
                            if (stored != calc) page_ok = false;
                        }
                    }
                    for (uint32_t m = 0u; m < g->count; m++) {
                        if (m < 64u && (hit_bits & (1ULL << m))) continue;
                        const eng_p4k_item_t *it = &job->p4k_items[g->start + m];
                        const size_t idx = (size_t)it->out_idx;
                        if (!page_ok) {
                            atomic_store_explicit(&job->err, -1, memory_order_release);
                            if (job->out_fp32) memset(job->out_fp32 + idx * job->dim, 0, job->dim * sizeof(float));
                            if (job->out_raw)  memset(job->out_raw + idx * job->row_bytes, 0, job->row_bytes);
                        } else {
                            const uint8_t *slice = scratch + (size_t)it->slot_idx * (size_t)job->row_bytes;
                            const uint16_t sc    = eng_rd_u16_le(scratch + job->q4e2_scale_off + ((size_t)it->slot_idx << 1));
                            if (job->use_cache && ctx->ple_lru) {
                                (void)q4_ple_row_lru_insert_raw(ctx->ple_lru, job->row_ids[idx], slice, sc);
                            }
                            if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, slice, job->row_bytes);
                            if (job->out_fp32) {
                                dequant_q4e2_row_to_fp32(slice, sc, job->qtype,
                                                         job->q4e2_lut16, job->out_fp32 + idx * job->dim);
                            }
                        }
                    }
                }
                atomic_fetch_add_explicit(&ctx->stat_rows, (uint64_t)g->count, memory_order_relaxed);
                size_t done_cnt = atomic_fetch_add_explicit(&job->completed, 1, memory_order_release) + 1;
                if (done_cnt == job->n_work) {
                    uint64_t t_done = q4_now_ns();
                    pthread_mutex_lock(&ctx->mu);
                    job->done_ns = t_done;
                    job->done = true;
                    pthread_cond_broadcast(&ctx->cv_done);
                    pthread_mutex_unlock(&ctx->mu);
                }
                continue;
            }

            size_t idx = job->unique_indices ? job->unique_indices[uidx] : uidx;
            uint64_t row = job->row_ids[idx];
            const uint8_t *slice = NULL;
            uint16_t q4e2_scale = 0u;
            uint64_t rb = 0;
            bool ok = false;

            if (job->is_q4e2) {
                if (job->use_cache && ctx->ple_lru &&
                    q4_ple_row_lru_lookup_raw(ctx->ple_lru, row, scratch, scap, &q4e2_scale) == Q4_HOTPIN_HIT) {
                    slice = scratch;
                    ok = true;
                    atomic_fetch_add_explicit(&ctx->stat_cache_hits, 1u, memory_order_relaxed);
                } else {
                    if (job->use_cache) {
                        atomic_fetch_add_explicit(&ctx->stat_cache_misses, 1u, memory_order_relaxed);
                    }
                    const uint64_t rpp      = (uint64_t)job->q4e2_rpp;
                    const uint64_t page_idx = row / rpp;
                    const uint32_t slot_idx = (uint32_t)(row - page_idx * rpp);
                    const uint64_t page_off = job->data_offset + (page_idx << 12);
                    ssize_t got = pread(job->fd, scratch, Q4_ENGRAM_P4K_PAGE_BYTES, (off_t)page_off);
                    if (got == (ssize_t)Q4_ENGRAM_P4K_PAGE_BYTES) {
                        rb = (uint64_t)got;
#if defined(POSIX_FADV_DONTNEED)
                        if (!job->o_direct) {
                            (void)posix_fadvise(job->fd, (off_t)page_off,
                                                (off_t)Q4_ENGRAM_P4K_PAGE_BYTES, POSIX_FADV_DONTNEED);
                        }
#endif
                        bool page_ok = true;
                        if (job->q4e2_page_crc32) {
                            const uint32_t stored = eng_rd_u32_le(scratch + (Q4_ENGRAM_P4K_PAGE_BYTES - 4u));
                            const uint32_t calc   = eng_crc32(scratch, Q4_ENGRAM_P4K_PAGE_BYTES - 4u);
                            if (stored != calc) page_ok = false;
                        }
                        if (page_ok) {
                            slice      = scratch + (size_t)slot_idx * (size_t)job->row_bytes;
                            q4e2_scale = eng_rd_u16_le(scratch + job->q4e2_scale_off + ((size_t)slot_idx << 1));
                            ok = true;
                            if (job->use_cache && ctx->ple_lru) {
                                (void)q4_ple_row_lru_insert_raw(ctx->ple_lru, row, slice, q4e2_scale);
                            }
                        }
                    }
                }
            } else if (job->use_cache && eng_lru_get(ctx, row, scratch, job->row_bytes)) {
                slice = scratch;
                ok = true;
                atomic_fetch_add_explicit(&ctx->stat_cache_hits, 1u, memory_order_relaxed);
            } else {
                if (job->use_cache) {
                    atomic_fetch_add_explicit(&ctx->stat_cache_misses, 1u, memory_order_relaxed);
                }
                uint64_t off = job->data_offset + row * (uint64_t)job->row_stride;
                ssize_t r = pread_aligned(job->fd, job->o_direct, off, job->row_bytes,
                                          scratch, scap, &slice, &rb);
                if (r >= 0) {
                    ok = true;
                    if (job->use_cache) eng_lru_put(ctx, row, slice, job->row_bytes);
                }
            }

            if (!ok) {
                atomic_store_explicit(&job->err, -1, memory_order_release);
                if (job->out_fp32) memset(job->out_fp32 + idx * job->dim, 0, job->dim * sizeof(float));
                if (job->out_raw)  memset(job->out_raw + idx * job->row_bytes, 0, job->row_bytes);
            } else {
                if (job->out_raw) memcpy(job->out_raw + idx * job->row_bytes, slice, job->row_bytes);
                if (job->out_fp32) {
                    if (job->is_q4e2) {
                        dequant_q4e2_row_to_fp32(slice, q4e2_scale, job->qtype,
                                                 job->q4e2_lut16, job->out_fp32 + idx * job->dim);
                    } else if (job->row_scales) {
                        const float rs = job->row_scales[row];
                        const int8_t *qs = (const int8_t *)slice;
                        float *dst_f = job->out_fp32 + idx * job->dim;
                        for (uint32_t d = 0u; d < job->dim; d++) dst_f[d] = rs * (float)qs[d];
                    } else {
                        dequant_row_to_fp32(slice, job->qtype, job->dim,
                                            job->global_scale, job->out_fp32 + idx * job->dim);
                    }
                }
            }
            if (rb > 0) atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, rb, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->stat_rows, 1u, memory_order_relaxed);

            size_t done_cnt = atomic_fetch_add_explicit(&job->completed, 1, memory_order_release) + 1;
            if (done_cnt == job->n_work) {
                uint64_t t_done = q4_now_ns();
                pthread_mutex_lock(&ctx->mu);
                job->done_ns = t_done;
                job->done = true;
                pthread_cond_broadcast(&ctx->cv_done);
                pthread_mutex_unlock(&ctx->mu);
            }
        }
        if (is_demand_job) {
            q4_demand_gate_exit(&ctx->demand_gate);
        }
        pthread_mutex_lock(&ctx->mu);
        if (job->in_flight > 0u) job->in_flight--;
        if (job->done && job->in_flight == 0u) {
            pthread_cond_broadcast(&ctx->cv_done);
        }
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}

static void fill_missing_ple_defaults(q4_engram_header_t *h) {
    if (h->eos_token_id == 0)   h->eos_token_id   = Q4_TOK_ENDOFTEXT;
    if (h->image_token_id == 0) h->image_token_id = Q4_TOK_IMAGE_PAD;
    if (h->max_ngram == 0)      h->max_ngram      = Q4_PLE_MAX_NGRAM;
    if (h->heads_per_ngram == 0) h->heads_per_ngram = Q4_PLE_HEADS_PER_NGRAM;
    if (h->multipliers[0] == 0 && h->multipliers[1] == 0 && h->multipliers[2] == 0) {
        h->multipliers[0] = Q4_PLE_MULT_0;
        h->multipliers[1] = Q4_PLE_MULT_1;
        h->multipliers[2] = Q4_PLE_MULT_2;
    }
    if (h->head_vocab[0] == 0) {
        uint64_t dummy_m[3];
        q4_engram_default_params(dummy_m, h->head_vocab, h->head_offsets);
        if (h->n_rows_active > 0 && h->n_rows_active < Q4_PLE_ROWS_ACTIVE) {
            /* Small synthetic test table: split evenly across 16 heads */
            uint64_t per = h->n_rows_active / Q4_PLE_TOTAL_HEADS;
            if (per == 0) per = 1;
            for (uint32_t i = 0; i < Q4_PLE_TOTAL_HEADS; i++) {
                h->head_vocab[i]   = per;
                h->head_offsets[i] = (uint64_t)i * per;
            }
        }
    }
}

q4_engram_ctx_t *q4_engram_open(const char *engram_path, int num_threads) {
    if (num_threads < 1) num_threads = 4;
    if (num_threads > (int)Q4_MAX_IO_THREADS) num_threads = (int)Q4_MAX_IO_THREADS;

    q4_engram_ctx_t *ctx = (q4_engram_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->fd = -1;
    ctx->embd_fd = -1;
    ctx->num_threads = num_threads;
    ctx->scratch_size = 16384u; /* >= 4KB BF16 token_embd row + 4KB straddle headroom */

    if (engram_path && engram_path[0]) {
        ctx->fd = open_odirect(engram_path, &ctx->o_direct);
        if (ctx->fd < 0) { free(ctx); return NULL; }

        void *hbuf = NULL;
        const size_t palign = q4_page_align_bytes();
        if (posix_memalign(&hbuf, palign, palign) != 0) {
            close(ctx->fd); free(ctx); return NULL;
        }
        ssize_t r = pread(ctx->fd, hbuf, 4096, 0);
        if (!ctx->o_direct && r > 0) {
            (void)q4_fadvise_dontneed(ctx->fd, 0ULL, (uint64_t)r);
        }
        if (r != 4096) {
            free(hbuf); close(ctx->fd); free(ctx); return NULL;
        }
        uint32_t magic = eng_rd_u32_le((const uint8_t *)hbuf);
        if (magic == Q4_MAGIC_ENGRAM) {
            memcpy(&ctx->hdr, hbuf, sizeof(ctx->hdr));
            free(hbuf);
            /* #129: Validate row_dim, row_bytes ceiling, and minimum raw bytes for qtype
             * so dequant_row_to_fp32() can never read past worker scratch buffers. */
            uint64_t min_row_bytes = 0ULL;
            bool qt_dim_ok = true;
            switch (ctx->hdr.qtype) {
                case Q4_QT_BF16:
                case Q4_QT_F16:
                    min_row_bytes = (uint64_t)ctx->hdr.row_dim * 2ULL;
                    break;
                case Q4_QT_F32:
                    min_row_bytes = (uint64_t)ctx->hdr.row_dim * 4ULL;
                    break;
                case Q4_QT_Q8_0:
                    qt_dim_ok = ((ctx->hdr.row_dim % 32u) == 0u);
                    min_row_bytes = (uint64_t)(ctx->hdr.row_dim / 32u) * 34ULL;
                    break;
                case Q4_QT_Q4_0:
                case Q4_QT_IQ4_NL:
                    qt_dim_ok = ((ctx->hdr.row_dim % 32u) == 0u);
                    min_row_bytes = (uint64_t)(ctx->hdr.row_dim / 32u) * 18ULL;
                    break;
                case Q4_QT_HVX_Q8_G64:
                    qt_dim_ok = ((ctx->hdr.row_dim % 64u) == 0u);
                    min_row_bytes = (uint64_t)(ctx->hdr.row_dim / 64u) * 66ULL;
                    break;
                case Q4_QT_HVX_FP8_E4M3:
                    min_row_bytes = (uint64_t)ctx->hdr.row_dim;
                    break;
                default:
                    min_row_bytes = 1ULL;
                    break;
            }
            if (ctx->hdr.magic != Q4_MAGIC_ENGRAM ||
                ctx->hdr.version != Q4_FORMAT_VERSION ||
                ctx->hdr.header_bytes != sizeof(q4_engram_header_t) ||
                ctx->hdr.row_dim == 0u ||
                ctx->hdr.row_dim > 65536u ||
                !qt_dim_ok ||
                ctx->hdr.row_bytes == 0u ||
                ctx->hdr.row_bytes > (16u * 1024u * 1024u) ||
                (uint64_t)ctx->hdr.row_bytes < min_row_bytes ||
                (ctx->hdr.data_offset & 4095ULL) != 0ULL) {
                close(ctx->fd); free(ctx); return NULL;
            }
        } else if (magic == Q4_MAGIC_ENGRAM_P4K) {
            memcpy(&ctx->q4e2_hdr, hbuf, sizeof(ctx->q4e2_hdr));
            free(hbuf);
            if (!validate_q4e2_header(&ctx->q4e2_hdr, ctx->fd)) {
                close(ctx->fd); free(ctx); return NULL;
            }
            ctx->is_q4e2         = true;
            ctx->q4e2_page_crc32 = ((ctx->q4e2_hdr.flags & Q4_ENGRAM_Q4E2_FLAG_PAGE_CRC32) != 0u);
            memset(&ctx->hdr, 0, sizeof(ctx->hdr));
            memcpy(&ctx->hdr, &ctx->q4e2_hdr, offsetof(q4_engram_q4e2_header_t, page_bytes));
            q4_ple_row_lru_cfg_t lcfg;
            q4_ple_row_lru_cfg_default(&lcfg);
            lcfg.budget_bytes      = 0ULL; /* Starts strict 0-RAM until q4_engram_set_cache_mb / enable_default_lru */
            lcfg.verify_page_crc32 = ctx->q4e2_page_crc32;
            lcfg.use_mmap          = true;
            int lerr = 0;
            ctx->ple_lru = q4_ple_row_lru_open_q4e2(engram_path, &lcfg, &lerr);
            if (!ctx->ple_lru) {
                close(ctx->fd);
                free(ctx);
                return NULL;
            }
        } else {
            free(hbuf); close(ctx->fd); free(ctx); return NULL;
        }
        fill_missing_ple_defaults(&ctx->hdr);
        size_t need = ((size_t)ctx->hdr.row_bytes + 8191u) & ~4095u;
        if (need > ctx->scratch_size) ctx->scratch_size = need;
    } else {
        fill_missing_ple_defaults(&ctx->hdr);
    }

    pthread_mutex_init(&ctx->mu, NULL);
    pthread_mutex_init(&ctx->cache_mu, NULL);
    pthread_mutex_init(&ctx->embd_mu, NULL);
    q4_demand_gate_init(&ctx->demand_gate);
    atomic_init(&ctx->stat_warmseed_rows, 0ULL);
    atomic_init(&ctx->warmseed_loaded, false);
    ctx->lru_head = Q4_ENG_LRU_NONE;
    ctx->lru_tail = Q4_ENG_LRU_NONE;
    pthread_cond_init(&ctx->cv_work, NULL);
    pthread_cond_init(&ctx->cv_done, NULL);

    const size_t palign = q4_page_align_bytes();
    if (ctx->scratch_size < palign) ctx->scratch_size = palign;
    for (int t = 0; t < num_threads; t++) {
        void *sb = NULL;
        if (posix_memalign(&sb, palign, ctx->scratch_size) != 0) {
            ctx->num_threads = t;
            q4_engram_close(ctx);
            return NULL;
        }
        ctx->scratch[t] = (uint8_t *)sb;
    }

    for (int t = 0; t < num_threads; t++) {
        eng_worker_arg_t *wa = (eng_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) { ctx->num_threads = t; q4_engram_close(ctx); return NULL; }
        wa->ctx = ctx; wa->tid = t;
        if (pthread_create(&ctx->threads[t], NULL, engram_worker_main, wa) != 0) {
            free(wa); ctx->num_threads = t; q4_engram_close(ctx); return NULL;
        }
    }
    return ctx;
}

int q4_engram_set_cache_mb(q4_engram_ctx_t *ctx, uint32_t cache_mb) {
    if (!ctx || cache_mb > Q4_PLE_LRU_MAX_BUDGET_MB) return -1;
    if (ctx->is_q4e2) {
        if (!ctx->ple_lru) return -1;
        if (cache_mb == 0u) {
            (void)q4_ple_row_lru_shrink_to_zero(ctx->ple_lru);
            atomic_store_explicit(&ctx->warmseed_loaded, false, memory_order_release);
            atomic_store_explicit(&ctx->stat_warmseed_rows, 0ULL, memory_order_relaxed);
            return 0;
        }
        int rc = q4_ple_row_lru_regrow(ctx->ple_lru, (uint64_t)cache_mb * 1024ULL * 1024ULL);
        if (rc != Q4_HOTPIN_OK) return -1;
        atomic_store_explicit(&ctx->warmseed_loaded, false, memory_order_release);
        atomic_store_explicit(&ctx->stat_warmseed_rows, 0ULL, memory_order_relaxed);
        return 0;
    }

    pthread_mutex_lock(&ctx->cache_mu);

    free(ctx->lru_entries); ctx->lru_entries = NULL;
    free(ctx->lru_data);    ctx->lru_data    = NULL;
    free(ctx->lru_buckets); ctx->lru_buckets = NULL;
    ctx->lru_cap = ctx->lru_used = ctx->lru_bucket_mask = ctx->lru_row_bytes = 0;
    ctx->lru_alloc_bytes = 0;
    ctx->lru_head = ctx->lru_tail = Q4_ENG_LRU_NONE;

    if (cache_mb == 0 || ctx->fd < 0 || ctx->hdr.row_bytes == 0) {
        pthread_mutex_unlock(&ctx->cache_mu);
        return 0;
    }
    uint32_t rb = ctx->hdr.row_bytes;
    uint64_t budget = (uint64_t)cache_mb * 1024ULL * 1024ULL;
    uint64_t per_slot = (uint64_t)rb + sizeof(eng_lru_entry_t) + 8ULL;
    uint64_t cap64 = budget / per_slot;
    if (cap64 < 64ULL) cap64 = 64ULL;
    if (cap64 > (1ULL << 26)) cap64 = (1ULL << 26);
    uint32_t cap = (uint32_t)cap64;

    uint32_t nb = 128u;
    while (nb < cap && nb < (1u << 26)) nb <<= 1;
    size_t ent_b = (size_t)cap * sizeof(eng_lru_entry_t);
    size_t dat_b = (size_t)cap * (size_t)rb;
    size_t bkt_b = (size_t)nb * sizeof(uint32_t);
    /* Shrink cap if rounding nb pushed slightly past requested budget */
    while (cap > 64u && (uint64_t)ent_b + dat_b + bkt_b > budget) {
        uint64_t rem = (budget > bkt_b) ? (budget - bkt_b) : 0ULL;
        uint32_t nc = (uint32_t)(rem / ((uint64_t)rb + sizeof(eng_lru_entry_t)));
        if (nc >= cap) nc = cap - 1u;
        cap = (nc < 64u) ? 64u : nc;
        ent_b = (size_t)cap * sizeof(eng_lru_entry_t);
        dat_b = (size_t)cap * (size_t)rb;
        break;
    }

    eng_lru_entry_t *ent = (eng_lru_entry_t *)calloc(cap, sizeof(eng_lru_entry_t));
    uint8_t         *dat = (uint8_t *)malloc(dat_b);
    uint32_t        *bkt = (uint32_t *)malloc(bkt_b);
    if (!ent || !dat || !bkt) {
        free(ent); free(dat); free(bkt);
        pthread_mutex_unlock(&ctx->cache_mu);
        return -1;
    }
    for (uint32_t i = 0; i < nb; i++) bkt[i] = Q4_ENG_LRU_NONE;
    for (uint32_t i = 0; i < cap; i++) {
        ent[i].lru_prev = ent[i].lru_next = ent[i].hash_next = Q4_ENG_LRU_NONE;
    }
    ctx->lru_entries     = ent;
    ctx->lru_data        = dat;
    ctx->lru_buckets     = bkt;
    ctx->lru_bucket_mask = nb - 1u;
    ctx->lru_cap         = cap;
    ctx->lru_row_bytes   = rb;
    ctx->lru_alloc_bytes = ent_b + dat_b + bkt_b;
    pthread_mutex_unlock(&ctx->cache_mu);
    return 0;
}

int q4_engram_attach_token_embd(q4_engram_ctx_t *ctx,
                                const char *path,
                                uint64_t data_offset,
                                uint32_t vocab_size,
                                uint32_t embd_dim,
                                uint32_t qtype,
                                uint32_t row_bytes,
                                uint32_t row_stride) {
    if (!ctx || !path || embd_dim == 0 || row_bytes == 0 ||
        row_bytes > (16u * 1024u * 1024u)) {
        return -1;
    }
    bool new_odirect = false;
    int new_fd = open_odirect(path, &new_odirect);
    if (new_fd < 0) return -1;

    const size_t palign = q4_page_align_bytes();
    size_t need = ((size_t)row_bytes + 8191u) & ~4095u;
    if (need < palign) need = palign;

    /* #129: Drain any active worker jobs referencing the old embd_fd before closing/freeing. */
    pthread_mutex_lock(&ctx->mu);
    for (;;) {
        bool busy = false;
        if (ctx->embd_fd >= 0) {
            for (int i = 0; i < Q4_ENG_MAX_JOBS; i++) {
                if (ctx->jobs[i].active && ctx->jobs[i].fd == ctx->embd_fd) {
                    busy = true;
                    break;
                }
            }
        }
        if (!busy) break;
        pthread_cond_wait(&ctx->cv_done, &ctx->mu);
    }
    pthread_mutex_unlock(&ctx->mu);

    pthread_mutex_lock(&ctx->embd_mu);
    if (need > ctx->embd_scratch_size) {
        void *sb = NULL;
        if (posix_memalign(&sb, palign, need) != 0 || !sb) {
            pthread_mutex_unlock(&ctx->embd_mu);
            close(new_fd);
            return -1;
        }
        free(ctx->embd_scratch);
        ctx->embd_scratch = (uint8_t *)sb;
        ctx->embd_scratch_size = need;
    }
    if (ctx->embd_fd >= 0) { close(ctx->embd_fd); ctx->embd_fd = -1; }
    if (ctx->embd_hotpin) {
        q4_embed_hotpin_destroy(ctx->embd_hotpin);
        ctx->embd_hotpin = NULL;
    }
    free(ctx->embd_path_copy);
    ctx->embd_path_copy = strdup(path);
    free(ctx->embd_row_scales);
    ctx->embd_row_scales = NULL;
    ctx->embd_fd         = new_fd;
    ctx->embd_o_direct   = new_odirect;
    ctx->embd_offset     = data_offset;
    ctx->embd_vocab      = vocab_size;
    ctx->embd_dim        = embd_dim;
    ctx->embd_qtype      = qtype;
    ctx->embd_row_bytes  = row_bytes;
    ctx->embd_row_stride = (row_stride >= row_bytes) ? row_stride : row_bytes;
    ctx->embd_scale      = 1.0f;
    pthread_mutex_unlock(&ctx->embd_mu);
    return 0;
}

static int embd_pread_buffered(const char *path, uint64_t off, uint8_t *dst, size_t nbytes) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    size_t done = 0u;
    while (done < nbytes) {
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (r == 0) {
            close(fd);
            return -1;
        }
        done += (size_t)r;
    }
    (void)q4_fadvise_dontneed(fd, off, (uint64_t)nbytes);
    close(fd);
    return 0;
}

int q4_engram_attach_token_embd_desc(q4_engram_ctx_t *ctx,
                                     const char *path,
                                     const q4_tensor_desc_t *td,
                                     uint64_t fallback_offset,
                                     uint32_t vocab_size,
                                     uint32_t embd_dim) {
    if (!ctx || !path || vocab_size == 0u || embd_dim == 0u) return -1;
    uint32_t qt = td ? (uint32_t)td->qtype : (uint32_t)Q4_QT_BF16;
    uint64_t base_off = (td && td->file_offset != 0ULL) ? td->file_offset : fallback_offset;
    float exp_scale = (td && td->scale_exp_bias != 0)
                      ? ldexpf(1.0f, -(int)td->scale_exp_bias)
                      : 1.0f;

    /* 2-plane int8-row2048 layout (Q4_QT_HVX_Q8_G64 / Q4_QT_Q8_0, n_planes == 2):
     *   plane 0 = int8[vocab_size][embd_dim] (exact 2,048 B/row -> 2 rows / 4 KiB page, 0% straddle!)
     *   plane 1 = per-row FP16 (scale_dtype==0) or FP32 (scale_dtype==1) scale table (<1 MiB RAM) */
    if (td && td->n_planes == 2u &&
        (qt == Q4_QT_HVX_Q8_G64 || qt == Q4_QT_Q8_0) &&
        (uint64_t)td->plane_size[0] >= (uint64_t)vocab_size * (uint64_t)embd_dim) {
        const bool f32_scales = (td->scale_dtype == Q4_SCALE_FP32);
        const size_t sc_elem = f32_scales ? 4u : 2u;
        const size_t sc_bytes = (size_t)vocab_size * sc_elem;
        if ((uint64_t)td->plane_size[1] < (uint64_t)sc_bytes) return -1;
        uint8_t *raw_sc = (uint8_t *)malloc(sc_bytes);
        float *row_sc = (float *)malloc((size_t)vocab_size * sizeof(float));
        if (!raw_sc || !row_sc) {
            free(raw_sc);
            free(row_sc);
            return -1;
        }
        if (embd_pread_buffered(path, base_off + (uint64_t)td->plane_off[1], raw_sc, sc_bytes) != 0) {
            free(raw_sc);
            free(row_sc);
            return -1;
        }
        bool ok_sc = true;
        if (f32_scales) {
            for (uint32_t v = 0u; v < vocab_size; v++) {
                float s = 0.0f;
                memcpy(&s, raw_sc + (size_t)v * 4u, 4u);
                if (!isfinite(s)) { ok_sc = false; break; }
                row_sc[v] = s * exp_scale;
            }
        } else {
            for (uint32_t v = 0u; v < vocab_size; v++) {
                uint16_t h = 0u;
                memcpy(&h, raw_sc + (size_t)v * 2u, 2u);
                if ((h & 0x7C00u) == 0x7C00u) { ok_sc = false; break; }
                row_sc[v] = fp16_to_fp32_scalar(h) * exp_scale;
            }
        }
        free(raw_sc);
        if (!ok_sc) {
            free(row_sc);
            return -1;
        }
        int rc = q4_engram_attach_token_embd(ctx, path, base_off + (uint64_t)td->plane_off[0],
                                             vocab_size, embd_dim, qt, embd_dim, embd_dim);
        if (rc != 0) {
            free(row_sc);
            return rc;
        }
        pthread_mutex_lock(&ctx->embd_mu);
        ctx->embd_row_scales = row_sc;
        ctx->embd_scale = exp_scale;
        pthread_mutex_unlock(&ctx->embd_mu);
        return 0;
    }

    /* Single-plane row-major layout: BF16 (4096 B), FP8_E4M3 (2048 B), Q8_0 (2176 B), HVX_Q8_G64 AoS (2112 B) */
    uint32_t rb = embd_dim * 2u;
    uint64_t raw = q4_qtype_raw_bytes((uint16_t)qt, embd_dim);
    if (raw > 0ULL) rb = (uint32_t)raw;
    uint32_t stride = rb;
    if (td && td->byte_size >= (uint64_t)vocab_size * (uint64_t)rb &&
        (td->byte_size % (uint64_t)vocab_size) == 0ULL) {
        uint64_t cand = td->byte_size / (uint64_t)vocab_size;
        if (cand >= (uint64_t)rb && cand <= (uint64_t)rb + 4096ULL) {
            stride = (uint32_t)cand;
        }
    }
    int rc = q4_engram_attach_token_embd(ctx, path, base_off, vocab_size, embd_dim, qt, rb, stride);
    if (rc == 0) {
        pthread_mutex_lock(&ctx->embd_mu);
        ctx->embd_scale = exp_scale;
        pthread_mutex_unlock(&ctx->embd_mu);
    }
    return rc;
}

void q4_engram_close(q4_engram_ctx_t *ctx) {
    if (!ctx) return;
    pthread_mutex_lock(&ctx->mu);
    ctx->stop = true;
    pthread_cond_broadcast(&ctx->cv_work);
    pthread_mutex_unlock(&ctx->mu);
    q4_demand_gate_wake_all(&ctx->demand_gate);
    for (int t = 0; t < ctx->num_threads; t++) {
        if (ctx->threads[t]) pthread_join(ctx->threads[t], NULL);
        free(ctx->scratch[t]);
        free(ctx->coalesce_buf[t]);
    }
    for (int i = 0; i < Q4_ENG_MAX_JOBS; i++) {
        free(ctx->jobs[i].row_ids);
        free(ctx->jobs[i].unique_indices);
        free(ctx->jobs[i].dup_src);
        free(ctx->jobs[i].p4k_items);
        free(ctx->jobs[i].p4k_groups);
        free(ctx->jobs[i].p4k_runs);
    }
    free(ctx->lru_entries);
    free(ctx->lru_data);
    free(ctx->lru_buckets);
    q4_ple_row_lru_destroy(ctx->ple_lru);
    ctx->ple_lru = NULL;
    q4_embed_hotpin_destroy(ctx->embd_hotpin);
    ctx->embd_hotpin = NULL;
    free(ctx->embd_path_copy);
    free(ctx->embd_scratch);
    free(ctx->embd_row_scales);
    pthread_mutex_destroy(&ctx->embd_mu);
    pthread_mutex_destroy(&ctx->cache_mu);
    pthread_mutex_destroy(&ctx->mu);
    pthread_cond_destroy(&ctx->cv_work);
    pthread_cond_destroy(&ctx->cv_done);
    q4_demand_gate_destroy(&ctx->demand_gate);
    if (ctx->fd >= 0) close(ctx->fd);
    if (ctx->embd_fd >= 0) close(ctx->embd_fd);
    free(ctx);
}

const q4_engram_header_t *q4_engram_header(const q4_engram_ctx_t *ctx) {
    return (ctx && ctx->fd >= 0) ? &ctx->hdr : NULL;
}

void q4_engram_set_hash_params(q4_engram_ctx_t *ctx,
                               const uint64_t mult[3],
                               const uint64_t vocab[Q4_PLE_TOTAL_HEADS],
                               const uint64_t offsets[Q4_PLE_TOTAL_HEADS],
                               uint32_t eos_token_id) {
    if (!ctx) return;
    if (mult) {
        ctx->hdr.multipliers[0] = mult[0];
        ctx->hdr.multipliers[1] = mult[1];
        ctx->hdr.multipliers[2] = mult[2];
    }
    if (vocab)   memcpy(ctx->hdr.head_vocab, vocab, sizeof(ctx->hdr.head_vocab));
    if (offsets) memcpy(ctx->hdr.head_offsets, offsets, sizeof(ctx->hdr.head_offsets));
    if (eos_token_id != 0) ctx->hdr.eos_token_id = eos_token_id;
    ctx->img_pad_rids_valid = false;
    ctx->img_pad_val_valid  = false;
    ctx->vid_pad_rids_valid = false;
    ctx->vid_pad_val_valid  = false;
}

/*
 * Exact Qwen4-35B-A3B Layer-1 Engram/PLE 64-bit hash (QWEN4_MATH_SPEC.md §4.2).
 * Only eos_id (248044, <|endoftext|>) resets older n-gram context; 248046 does NOT!
 * Products <= 248319 * 2.37e13 ~ 5.89e18 < 2^63 - 1 (zero overflow).
 */
void q4_engram_hash_token(const q4_engram_ctx_t *ctx,
                          int32_t t_m2, int32_t t_m1, int32_t t_0,
                          uint64_t out_rows[Q4_PLE_TOTAL_HEADS]) {
    uint64_t eos = (ctx && ctx->hdr.eos_token_id) ? (uint64_t)ctx->hdr.eos_token_id
                                                  : (uint64_t)Q4_TOK_ENDOFTEXT;
    uint64_t h0 = (t_0  >= 0) ? (uint64_t)t_0  : eos;
    uint64_t h1 = (t_m1 >= 0) ? (uint64_t)t_m1 : eos;
    uint64_t h2 = (t_m2 >= 0) ? (uint64_t)t_m2 : eos;

    uint64_t sh0 = h0;
    uint64_t sh1 = (h1 == eos) ? eos : h1;
    uint64_t sh2 = (h1 == eos || h2 == eos) ? eos : h2;

    const uint64_t m0 = ctx ? ctx->hdr.multipliers[0] : Q4_PLE_MULT_0;
    const uint64_t m1 = ctx ? ctx->hdr.multipliers[1] : Q4_PLE_MULT_1;
    const uint64_t m2 = ctx ? ctx->hdr.multipliers[2] : Q4_PLE_MULT_2;

    uint64_t mix2 = (sh0 * m0) ^ (sh1 * m1);
    uint64_t mix3 = mix2 ^ (sh2 * m2);

    uint64_t def_off = 0;
    for (uint32_t hh = 0; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint64_t vb = (ctx && ctx->hdr.head_vocab[hh] > 0) ? ctx->hdr.head_vocab[hh] : kDefaultPleVocab[hh];
        uint64_t ob = ctx ? ctx->hdr.head_offsets[hh] : def_off;
        def_off += kDefaultPleVocab[hh];
        out_rows[hh] = (mix2 % vb) + ob;
    }
    for (uint32_t hh = 0; hh < Q4_PLE_HEADS_PER_NGRAM; hh++) {
        uint32_t idx = Q4_PLE_HEADS_PER_NGRAM + hh;
        uint64_t vt = (ctx && ctx->hdr.head_vocab[idx] > 0) ? ctx->hdr.head_vocab[idx] : kDefaultPleVocab[idx];
        uint64_t ot = ctx ? ctx->hdr.head_offsets[idx] : def_off;
        def_off += kDefaultPleVocab[idx];
        out_rows[idx] = (mix3 % vt) + ot;
    }
}

/* #811: Calling-thread inline cache fast-path for decode/verify batches (n_rows <= 256).
 * Serves every CLOCK (Q4E2) / LRU (Q4E1) hit inline on the calling thread with zero heap
 * allocation and zero worker-pool wakeups. When all n_rows hit, returns true and caller
 * completes in <10 us without touching ctx->mu or pthread_cond_broadcast; on partial hit,
 * hit_mask records already-populated output indices so submit_rows_job dispatches ONLY misses! */
static bool eng_try_serve_cached_fast(q4_engram_ctx_t *ctx,
                                      uint64_t *rids,
                                      size_t n_rows,
                                      uint64_t max_r,
                                      float *out_fp32,
                                      uint8_t *out_raw,
                                      uint64_t hit_mask[4],
                                      size_t *out_n_hits,
                                      uint64_t *out_elapsed_ns) {
    if (out_n_hits) *out_n_hits = 0u;
    if (out_elapsed_ns) *out_elapsed_ns = 0ULL;
    hit_mask[0] = hit_mask[1] = hit_mask[2] = hit_mask[3] = 0ULL;
    if (!ctx || ctx->fd < 0 || !rids || n_rows == 0u || n_rows > Q4_ENG_INLINE_MAX_ROWS) return false;
    if (!out_fp32 && !out_raw) return false;

    const uint32_t rb = ctx->hdr.row_bytes;
    if (rb == 0u || rb > 512u) return false;

    const bool is_q4e2 = ctx->is_q4e2;
    bool use_cache = false;
    if (is_q4e2) {
        use_cache = (ctx->ple_lru != NULL &&
                     rb <= Q4_ENGRAM_P4K_I8_ROW_BYTES &&
                     q4_ple_row_lru_is_active(ctx->ple_lru));
    } else {
        pthread_mutex_lock(&ctx->cache_mu);
        use_cache = (ctx->lru_cap > 0u && rb == ctx->lru_row_bytes);
        pthread_mutex_unlock(&ctx->cache_mu);
    }
    if (!use_cache) return false;

    const uint64_t t0 = q4_now_ns();
    const uint32_t dim = ctx->hdr.row_dim;
    const uint32_t qt  = ctx->hdr.qtype;
    const float    gsc = ctx->hdr.global_scale;
    const float   *lut = is_q4e2 ? ctx->q4e2_hdr.lut16 : NULL;
    uint16_t seen_ht[512]; /* 512-entry open-addressed stack dedup table (n_rows <= 256 -> load <= 0.5) */
    memset(seen_ht, 0xFF, sizeof(seen_ht));
    size_t n_hit_total  = 0u;
    size_t n_hit_unique = 0u;
    size_t n_dedup_hits = 0u;

    if (is_q4e2) {
        /* Batched single-rdlock 8-way packed-nibble PLE LRU lookup (0 heap allocs, 0 pread on hit!). */
        uint64_t uniq_rids[Q4_ENG_INLINE_MAX_ROWS];
        uint16_t uniq_first[Q4_ENG_INLINE_MAX_ROWS];
        uint16_t dup_first[Q4_ENG_INLINE_MAX_ROWS];
        uint32_t n_uniq = 0u;

        for (size_t i = 0u; i < n_rows; i++) {
            uint64_t r = rids[i];
            if (max_r > 0ULL && r >= max_r) {
                r %= max_r;
                rids[i] = r;
            }
            uint32_t p = (uint32_t)(eng_hash_u64(r) & 511u);
            uint16_t prev = 0xFFFFu;
            while (seen_ht[p] != 0xFFFFu) {
                if (rids[seen_ht[p]] == r) { prev = seen_ht[p]; break; }
                p = (p + 1u) & 511u;
            }
            if (prev != 0xFFFFu) {
                dup_first[i] = prev;
            } else {
                seen_ht[p] = (uint16_t)i;
                dup_first[i] = 0xFFFFu;
                uniq_rids[n_uniq]  = r;
                uniq_first[n_uniq] = (uint16_t)i;
                n_uniq++;
            }
        }

        uint8_t  raw_chunk[32u * Q4_ENGRAM_P4K_I8_ROW_BYTES];
        uint16_t sc_chunk[32u];
        uint8_t  hit_chunk[32u];
        for (uint32_t off = 0u; off < n_uniq; off += 32u) {
            uint32_t cnt = n_uniq - off;
            if (cnt > 32u) cnt = 32u;
            (void)q4_ple_row_lru_lookup_batch_raw(
                ctx->ple_lru, uniq_rids + off, cnt,
                raw_chunk, rb, sc_chunk, hit_chunk);
            for (uint32_t k = 0u; k < cnt; k++) {
                if (!hit_chunk[k]) continue;
                const size_t i = (size_t)uniq_first[off + k];
                const uint8_t *rp = raw_chunk + (size_t)k * (size_t)rb;
                hit_mask[i >> 6] |= (1ULL << (i & 63u));
                n_hit_total++;
                n_hit_unique++;
                if (out_raw) memcpy(out_raw + i * (size_t)rb, rp, rb);
                if (out_fp32) {
                    dequant_q4e2_row_to_fp32(rp, sc_chunk[k], qt, lut, out_fp32 + i * (size_t)dim);
                }
            }
        }

        for (size_t i = 0u; i < n_rows; i++) {
            uint16_t prev = dup_first[i];
            if (prev != 0xFFFFu &&
                (hit_mask[prev >> 6] & (1ULL << (prev & 63u))) != 0ULL) {
                hit_mask[i >> 6] |= (1ULL << (i & 63u));
                n_hit_total++;
                n_dedup_hits++;
                if (out_raw) {
                    memcpy(out_raw + i * (size_t)rb, out_raw + (size_t)prev * (size_t)rb, rb);
                }
                if (out_fp32) {
                    memcpy(out_fp32 + i * (size_t)dim, out_fp32 + (size_t)prev * (size_t)dim,
                           (size_t)dim * sizeof(float));
                }
            }
        }
    } else {
        uint8_t raw_tmp[512];
        for (size_t i = 0u; i < n_rows; i++) {
            uint64_t r = rids[i];
            if (max_r > 0ULL && r >= max_r) {
                r %= max_r;
                rids[i] = r;
            }
            uint32_t p = (uint32_t)(eng_hash_u64(r) & 511u);
            uint16_t prev = 0xFFFFu;
            while (seen_ht[p] != 0xFFFFu) {
                if (rids[seen_ht[p]] == r) { prev = seen_ht[p]; break; }
                p = (p + 1u) & 511u;
            }
            if (prev != 0xFFFFu) {
                if ((hit_mask[prev >> 6] & (1ULL << (prev & 63u))) != 0ULL) {
                    hit_mask[i >> 6] |= (1ULL << (i & 63u));
                    n_hit_total++;
                    n_dedup_hits++;
                    if (out_raw) {
                        memcpy(out_raw + i * (size_t)rb, out_raw + (size_t)prev * (size_t)rb, rb);
                    }
                    if (out_fp32) {
                        memcpy(out_fp32 + i * (size_t)dim, out_fp32 + (size_t)prev * (size_t)dim,
                               (size_t)dim * sizeof(float));
                    }
                }
                continue;
            }
            seen_ht[p] = (uint16_t)i;

            if (eng_lru_get(ctx, r, raw_tmp, rb)) {
                hit_mask[i >> 6] |= (1ULL << (i & 63u));
                n_hit_total++;
                n_hit_unique++;
                if (out_raw) memcpy(out_raw + i * (size_t)rb, raw_tmp, rb);
                if (out_fp32) {
                    dequant_row_to_fp32(raw_tmp, qt, dim, gsc, out_fp32 + i * (size_t)dim);
                }
            }
        }
    }

    const uint64_t elapsed = q4_now_ns() - t0;
    if (n_hit_unique > 0u) {
        atomic_fetch_add_explicit(&ctx->stat_cache_hits, (uint64_t)n_hit_unique, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->stat_rows, (uint64_t)n_hit_unique, memory_order_relaxed);
    }
    if (n_dedup_hits > 0u) {
        atomic_fetch_add_explicit(&ctx->stat_dedup_saved, (uint64_t)n_dedup_hits, memory_order_relaxed);
    }
    if (out_n_hits) *out_n_hits = n_hit_total;
    if (out_elapsed_ns) *out_elapsed_ns = elapsed;
    if (n_hit_total == n_rows) {
        atomic_fetch_add_explicit(&ctx->stat_inline_fast_jobs, 1u, memory_order_relaxed);
        return true;
    }
    return false;
}

static inline int eng_encode_inline_job_id(uint64_t elapsed_ns) {
    uint64_t us = (elapsed_ns + 999ULL) / 1000ULL;
    if (us < 1ULL) us = 1ULL;
    if (us > 100000ULL) us = 100000ULL;
    return Q4_ENG_JOB_INLINE_BASE + (int)us;
}

/* #1689 D6c: Plan coalesced O_DIRECT multi-page runs over ascending 4 KiB Q4E2 page indices
 * (merges adjacent pages with gap <= max_gap_bytes up to total span <= max_span_bytes). */
size_t q4_engram_plan_coalesced_runs(const uint64_t *sorted_page_idxs,
                                     size_t n_pages,
                                     uint32_t max_gap_bytes,
                                     uint32_t max_span_bytes,
                                     q4_engram_coalesced_run_t *out_runs,
                                     size_t max_runs) {
    if (!sorted_page_idxs || n_pages == 0u) return 0u;
    const uint64_t max_gap_pages = (uint64_t)(max_gap_bytes / Q4_ENGRAM_P4K_PAGE_BYTES);
    uint64_t max_span_pages      = (uint64_t)(max_span_bytes / Q4_ENGRAM_P4K_PAGE_BYTES);
    if (max_span_pages < 1ULL) max_span_pages = 1ULL;
    if (max_span_pages > 32ULL) max_span_pages = 32ULL;

    size_t n_runs = 0u;
    size_t i = 0u;
    while (i < n_pages) {
        const uint64_t start_p = sorted_page_idxs[i];
        uint64_t last_p        = start_p;
        size_t   cnt           = 1u;
        while (i + cnt < n_pages && cnt < 32u) {
            const uint64_t next_p = sorted_page_idxs[i + cnt];
            if (next_p <= last_p) break;
            const uint64_t gap_p  = next_p - last_p - 1ULL;
            const uint64_t span_p = next_p - start_p + 1ULL;
            if (gap_p <= max_gap_pages && span_p <= max_span_pages) {
                last_p = next_p;
                cnt++;
            } else {
                break;
            }
        }
        if (out_runs && n_runs < max_runs) {
            out_runs[n_runs].start_page  = start_p;
            out_runs[n_runs].span_pages  = (uint32_t)(last_p - start_p + 1ULL);
            out_runs[n_runs].first_group = (uint32_t)i;
            out_runs[n_runs].n_groups    = (uint32_t)cnt;
        }
        n_runs++;
        i += cnt;
    }
    return n_runs;
}

static int submit_rows_job_masked(q4_engram_ctx_t *ctx,
                                  int fd, bool o_direct,
                                  uint64_t data_offset, uint64_t num_rows_max,
                                  uint32_t qtype, uint32_t dim,
                                  uint32_t row_bytes, uint32_t row_stride,
                                  float global_scale,
                                  uint64_t *owned_row_ids, size_t n_rows,
                                  const uint64_t *hit_mask,
                                  float *out_fp32, uint8_t *out_raw,
                                  uint32_t max_workers) {
    if (!ctx || fd < 0 || n_rows == 0 || (!out_fp32 && !out_raw)) {
        free(owned_row_ids);
        return -1;
    }

    /* Normalize row indices & run zero-persistent-RAM batch duplicate dedup (#72/#83):
     * every duplicate row ID inside a batch/prefill chunk is pread at most 1x, then
     * scatter-copied byte-identically inside q4_engram_wait().
     * When hit_mask != NULL (#811 mixed hit/miss), indices with hit_mask bit set were
     * already populated inline on the calling thread and are skipped completely! */
    for (size_t i = 0; i < n_rows; i++) {
        if (num_rows_max > 0 && owned_row_ids[i] >= num_rows_max) {
            owned_row_ids[i] %= num_rows_max;
        }
    }
    size_t *unique_indices = NULL;
    size_t *dup_src        = NULL;
    size_t  n_unique       = n_rows;
    if (n_rows > 1 || hit_mask != NULL) {
        size_t ht_cap = 16u;
        while (ht_cap < n_rows * 2u) ht_cap <<= 1;
        size_t ht_mask = ht_cap - 1u;
        size_t *ht = (size_t *)malloc(ht_cap * sizeof(size_t));
        size_t *ui = (size_t *)malloc(n_rows * sizeof(size_t));
        size_t *ds = (size_t *)malloc(n_rows * sizeof(size_t));
        if (ht && ui && ds) {
            for (size_t k = 0; k < ht_cap; k++) ht[k] = SIZE_MAX;
            size_t nu = 0;
            size_t n_rem = 0;
            for (size_t i = 0; i < n_rows; i++) {
                if (hit_mask && i < Q4_ENG_INLINE_MAX_ROWS &&
                    ((hit_mask[i >> 6] & (1ULL << (i & 63u))) != 0ULL)) {
                    ds[i] = SIZE_MAX;
                    continue;
                }
                n_rem++;
                uint64_t r = owned_row_ids[i];
                size_t p = (size_t)eng_hash_u64(r) & ht_mask;
                size_t found = SIZE_MAX;
                while (ht[p] != SIZE_MAX) {
                    if (owned_row_ids[ht[p]] == r) { found = ht[p]; break; }
                    p = (p + 1u) & ht_mask;
                }
                if (found != SIZE_MAX) {
                    ds[i] = found;
                } else {
                    ht[p] = i;
                    ds[i] = SIZE_MAX;
                    ui[nu++] = i;
                }
            }
            if (nu == 0u) {
                free(ht);
                free(ui);
                free(ds);
                free(owned_row_ids);
                return eng_encode_inline_job_id(1000ULL);
            }
            if (nu < n_rows || hit_mask != NULL) {
                unique_indices = ui;
                dup_src        = ds;
                n_unique       = nu;
                if (n_rem > nu) {
                    atomic_fetch_add_explicit(&ctx->stat_dedup_saved, (uint64_t)(n_rem - nu),
                                              memory_order_relaxed);
                }
            } else {
                free(ui);
                free(ds);
            }
        } else {
            free(ui);
            free(ds);
        }
        free(ht);
    }

    bool is_main_engram = (fd == ctx->fd && ctx->fd >= 0);
    bool is_q4e2 = (is_main_engram && ctx->is_q4e2);

    /* #442/#843 + batched preadv: For Q4E2 jobs (K >= 1 => n_rows >= 16), sort unique
     * row lookups by ascending 4 KiB page offset and group co-located/adjacent rows so
     * each 4 KiB page is read AT MOST ONCE and contiguous runs coalesce via preadv()! */
    eng_p4k_item_t  *p4k_items  = NULL;
    eng_p4k_group_t *p4k_groups = NULL;
    q4_engram_coalesced_run_t *p4k_runs = NULL;
    size_t           n_work     = n_unique;
    if (is_q4e2 && ctx->q4e2_hdr.rows_per_page > 0u &&
        n_rows >= (size_t)Q4_PLE_TOTAL_HEADS && n_unique > 1u) {
        const uint64_t rpp = (uint64_t)ctx->q4e2_hdr.rows_per_page;
        eng_p4k_item_t  *items  = (eng_p4k_item_t  *)malloc(n_unique * sizeof(eng_p4k_item_t));
        eng_p4k_group_t *groups = (eng_p4k_group_t *)malloc(n_unique * sizeof(eng_p4k_group_t));
        if (items && groups) {
            for (size_t u = 0u; u < n_unique; u++) {
                size_t idx = unique_indices ? unique_indices[u] : u;
                uint64_t r = owned_row_ids[idx];
                uint64_t pg = r / rpp;
                items[u].page_idx = pg;
                items[u].slot_idx = (uint32_t)(r - pg * rpp);
                items[u].out_idx  = (uint32_t)idx;
            }
            qsort(items, n_unique, sizeof(eng_p4k_item_t), cmp_eng_p4k_item);
            size_t ng = 0u;
            for (size_t u = 0u; u < n_unique; ) {
                uint64_t pg = items[u].page_idx;
                size_t st = u;
                while (u < n_unique && items[u].page_idx == pg) u++;
                groups[ng].page_idx = pg;
                groups[ng].start    = (uint32_t)st;
                groups[ng].count    = (uint32_t)(u - st);
                ng++;
            }
            p4k_items  = items;
            p4k_groups = groups;
            n_work     = ng;
            if (ng < n_unique) {
                atomic_fetch_add_explicit(&ctx->stat_page_dedup_saved, (uint64_t)(n_unique - ng),
                                          memory_order_relaxed);
            }
            /* #1689 D6c: Coalesce <=16 KB gaps up to 128 KB single O_DIRECT pread() */
            if (ng > 1u) {
                uint64_t *pg_list = (uint64_t *)malloc(ng * sizeof(uint64_t));
                q4_engram_coalesced_run_t *runs =
                    (q4_engram_coalesced_run_t *)malloc(ng * sizeof(q4_engram_coalesced_run_t));
                if (pg_list && runs) {
                    for (size_t g = 0u; g < ng; g++) pg_list[g] = groups[g].page_idx;
                    size_t nr = q4_engram_plan_coalesced_runs(
                        pg_list, ng,
                        Q4_ENGRAM_COALESCE_MAX_GAP_BYTES,
                        Q4_ENGRAM_COALESCE_MAX_SPAN_BYTES,
                        runs, ng);
                    if (nr > 0u && nr <= ng) {
                        p4k_runs = runs;
                        n_work   = nr;
                        runs     = NULL;
                    }
                }
                free(pg_list);
                free(runs);
            }
        } else {
            free(items);
            free(groups);
        }
    }

    bool use_cache = is_main_engram;
    if (use_cache) {
        if (is_q4e2) {
            use_cache = (ctx->ple_lru != NULL && q4_ple_row_lru_is_active(ctx->ple_lru));
        } else {
            pthread_mutex_lock(&ctx->cache_mu);
            use_cache = (ctx->lru_cap > 0 && row_bytes == ctx->lru_row_bytes);
            pthread_mutex_unlock(&ctx->cache_mu);
        }
    }

    pthread_mutex_lock(&ctx->mu);
    int slot = -1;
    for (int k = 0; k < Q4_ENG_MAX_JOBS; k++) {
        int c = (int)((ctx->job_cursor + (uint32_t)k) % Q4_ENG_MAX_JOBS);
        if (!ctx->jobs[c].active) { slot = c; break; }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&ctx->mu);
        free(owned_row_ids);
        free(unique_indices);
        free(dup_src);
        free(p4k_items);
        free(p4k_groups);
        free(p4k_runs);
        return -1;
    }
    ctx->job_cursor = (uint32_t)((slot + 1) % Q4_ENG_MAX_JOBS);

    eng_job_t *j = &ctx->jobs[slot];
    j->active          = true;
    j->done            = false;
    j->in_flight       = 0u;
    atomic_store_explicit(&j->err, 0, memory_order_relaxed);
    j->use_cache       = use_cache;
    j->is_q4e2         = is_q4e2;
    j->q4e2_page_crc32 = is_q4e2 ? ctx->q4e2_page_crc32 : false;
    j->q4e2_rpp        = is_q4e2 ? ctx->q4e2_hdr.rows_per_page : 0u;
    j->q4e2_scale_off  = is_q4e2 ? ctx->q4e2_hdr.scale_region_offset : 0u;
    j->q4e2_lut16      = is_q4e2 ? ctx->q4e2_hdr.lut16 : NULL;
    j->row_ids         = owned_row_ids;
    j->unique_indices  = unique_indices;
    j->dup_src         = dup_src;
    j->p4k_items       = p4k_items;
    j->p4k_groups      = p4k_groups;
    j->p4k_runs        = p4k_runs;
    j->n_rows          = n_rows;
    j->n_unique        = n_unique;
    j->n_work          = n_work;
    atomic_store_explicit(&j->next_idx, 0, memory_order_relaxed);
    atomic_store_explicit(&j->completed, 0, memory_order_relaxed);
    j->out_fp32         = out_fp32;
    j->out_raw          = out_raw;
    j->fd               = fd;
    j->o_direct         = o_direct;
    j->data_offset      = data_offset;
    j->num_rows_max     = num_rows_max;
    j->qtype            = qtype;
    j->dim              = dim;
    j->row_bytes        = row_bytes;
    j->row_stride       = row_stride;
    j->global_scale     = global_scale;
    j->row_scales       = (fd == ctx->embd_fd && ctx->embd_fd >= 0) ? ctx->embd_row_scales : NULL;
    j->img_pad_save_tok = SIZE_MAX;
    j->vid_pad_save_tok = SIZE_MAX;
    j->max_workers      = max_workers;
    j->submit_ns        = q4_now_ns();
    j->done_ns          = 0ULL;

    pthread_cond_broadcast(&ctx->cv_work);
    pthread_mutex_unlock(&ctx->mu);
    return slot;
}

int q4_engram_prefetch_async_ex(q4_engram_ctx_t *ctx,
                                const int32_t *hist_tokens,
                                size_t hist_len,
                                size_t start_idx,
                                size_t n_tok,
                                float *out_fp32,
                                uint8_t *out_raw,
                                uint32_t max_workers) {
    if (!ctx || ctx->fd < 0 || !hist_tokens || n_tok == 0 || (!out_fp32 && !out_raw)) return -1;
    size_t n_rows = n_tok * Q4_PLE_TOTAL_HEADS;
    uint64_t stack_rids[Q4_ENG_INLINE_MAX_ROWS];
    const bool use_stack = (n_rows <= Q4_ENG_INLINE_MAX_ROWS);
    uint64_t *rids = use_stack ? stack_rids : (uint64_t *)malloc(n_rows * sizeof(uint64_t));
    if (!rids) return -1;

    size_t first_img3 = SIZE_MAX;
    size_t n_img3 = 0u;
    size_t first_vid3 = SIZE_MAX;
    size_t n_vid3 = 0u;
    uint64_t local_img_rids[Q4_PLE_TOTAL_HEADS];
    uint64_t local_vid_rids[Q4_PLE_TOTAL_HEADS];
    bool have_local_img_rids = false;
    bool have_local_vid_rids = false;
    for (size_t i = 0; i < n_tok; i++) {
        size_t pos = start_idx + i;
        int32_t t0  = (pos < hist_len) ? hist_tokens[pos] : -1;
        int32_t tm1 = (pos >= 1 && pos - 1 < hist_len) ? hist_tokens[pos - 1] : -1;
        int32_t tm2 = (pos >= 2 && pos - 2 < hist_len) ? hist_tokens[pos - 2] : -1;
        /* #260 / v47 F4: hash 248056 & 248057 directly (NOT zeroed!), caching repeated
         * (248056)^3 and (248057)^3 interior lookups for j>=2. Guarded under ctx->mu (#129). */
        if (t0 == (int32_t)Q4_VIS_TOK_IMAGE_PAD &&
            tm1 == (int32_t)Q4_VIS_TOK_IMAGE_PAD &&
            tm2 == (int32_t)Q4_VIS_TOK_IMAGE_PAD) {
            if (!have_local_img_rids) {
                pthread_mutex_lock(&ctx->mu);
                if (!ctx->img_pad_rids_valid) {
                    q4_engram_hash_token(ctx, tm2, tm1, t0, ctx->img_pad_rids);
                    ctx->img_pad_rids_valid = true;
                }
                memcpy(local_img_rids, ctx->img_pad_rids, sizeof(local_img_rids));
                pthread_mutex_unlock(&ctx->mu);
                have_local_img_rids = true;
            }
            memcpy(rids + i * Q4_PLE_TOTAL_HEADS, local_img_rids, sizeof(local_img_rids));
            if (first_img3 == SIZE_MAX) first_img3 = i;
            n_img3++;
        } else if (t0 == (int32_t)Q4_VIS_TOK_VIDEO_PAD &&
                   tm1 == (int32_t)Q4_VIS_TOK_VIDEO_PAD &&
                   tm2 == (int32_t)Q4_VIS_TOK_VIDEO_PAD) {
            if (!have_local_vid_rids) {
                pthread_mutex_lock(&ctx->mu);
                if (!ctx->vid_pad_rids_valid) {
                    q4_engram_hash_token(ctx, tm2, tm1, t0, ctx->vid_pad_rids);
                    ctx->vid_pad_rids_valid = true;
                }
                memcpy(local_vid_rids, ctx->vid_pad_rids, sizeof(local_vid_rids));
                pthread_mutex_unlock(&ctx->mu);
                have_local_vid_rids = true;
            }
            memcpy(rids + i * Q4_PLE_TOTAL_HEADS, local_vid_rids, sizeof(local_vid_rids));
            if (first_vid3 == SIZE_MAX) first_vid3 = i;
            n_vid3++;
        } else {
            q4_engram_hash_token(ctx, tm2, tm1, t0, rids + i * Q4_PLE_TOTAL_HEADS);
        }
    }
    atomic_fetch_add_explicit(&ctx->stat_lookups, n_tok, memory_order_relaxed);
    const bool pad_dim_ok = ((size_t)ctx->hdr.row_dim * (size_t)Q4_PLE_TOTAL_HEADS == (size_t)Q4_PLE_TOTAL_DIM);
    if (pad_dim_ok && out_fp32 && !out_raw && (n_img3 == n_tok || n_vid3 == n_tok)) {
        const float *cached_pad_vec = NULL;
        pthread_mutex_lock(&ctx->mu);
        if (n_img3 == n_tok && ctx->img_pad_val_valid) {
            cached_pad_vec = ctx->img_pad_val;
        } else if (n_vid3 == n_tok && ctx->vid_pad_val_valid) {
            cached_pad_vec = ctx->vid_pad_val;
        }
        pthread_mutex_unlock(&ctx->mu);
        if (cached_pad_vec != NULL) {
            if (!use_stack) free(rids);
            for (size_t i = 0; i < n_tok; i++) {
                memcpy(out_fp32 + i * Q4_PLE_TOTAL_DIM, cached_pad_vec,
                       Q4_PLE_TOTAL_DIM * sizeof(float));
            }
            return eng_encode_inline_job_id(1000ULL);
        }
    }
    uint64_t max_r = ctx->is_q4e2 ? ctx->hdr.n_rows_active
                                  : (ctx->hdr.n_rows_padded ? ctx->hdr.n_rows_padded : ctx->hdr.n_rows_active);

    uint64_t hit_mask[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    size_t n_inline_hits = 0u;
    uint64_t inline_ns = 0ULL;
    if (use_stack && eng_try_serve_cached_fast(ctx, rids, n_rows, max_r, out_fp32, out_raw,
                                               hit_mask, &n_inline_hits, &inline_ns)) {
        if (pad_dim_ok && out_fp32 && !out_raw &&
            (first_img3 != SIZE_MAX || first_vid3 != SIZE_MAX)) {
            pthread_mutex_lock(&ctx->mu);
            if (first_img3 != SIZE_MAX && !ctx->img_pad_val_valid) {
                memcpy(ctx->img_pad_val, out_fp32 + first_img3 * Q4_PLE_TOTAL_DIM,
                       sizeof(ctx->img_pad_val));
                ctx->img_pad_val_valid = true;
            }
            if (first_vid3 != SIZE_MAX && !ctx->vid_pad_val_valid) {
                memcpy(ctx->vid_pad_val, out_fp32 + first_vid3 * Q4_PLE_TOTAL_DIM,
                       sizeof(ctx->vid_pad_val));
                ctx->vid_pad_val_valid = true;
            }
            pthread_mutex_unlock(&ctx->mu);
        }
        return eng_encode_inline_job_id(inline_ns);
    }

    uint64_t *owned_rids = rids;
    if (use_stack) {
        owned_rids = (uint64_t *)malloc(n_rows * sizeof(uint64_t));
        if (!owned_rids) return -1;
        memcpy(owned_rids, stack_rids, n_rows * sizeof(uint64_t));
    }
    int slot = submit_rows_job_masked(ctx, ctx->fd, ctx->o_direct,
                                      ctx->hdr.data_offset, max_r,
                                      ctx->hdr.qtype, ctx->hdr.row_dim,
                                      ctx->hdr.row_bytes, ctx->hdr.row_bytes,
                                      ctx->hdr.global_scale,
                                      owned_rids, n_rows,
                                      (n_inline_hits > 0u) ? hit_mask : NULL,
                                      out_fp32, out_raw, max_workers);
    if (slot >= 0 && slot < Q4_ENG_MAX_JOBS) {
        pthread_mutex_lock(&ctx->mu);
        ctx->jobs[slot].img_pad_save_tok = (!ctx->img_pad_val_valid && out_fp32 && !out_raw) ? first_img3 : SIZE_MAX;
        ctx->jobs[slot].vid_pad_save_tok = (!ctx->vid_pad_val_valid && out_fp32 && !out_raw) ? first_vid3 : SIZE_MAX;
        pthread_mutex_unlock(&ctx->mu);
    }
    return slot;
}

int q4_engram_prefetch_async(q4_engram_ctx_t *ctx,
                             const int32_t *hist_tokens,
                             size_t hist_len,
                             size_t start_idx,
                             size_t n_tok,
                             float *out_fp32,
                             uint8_t *out_raw) {
    return q4_engram_prefetch_async_ex(ctx, hist_tokens, hist_len, start_idx, n_tok,
                                       out_fp32, out_raw, 0u);
}

/* #1689 D6c: Early speculative bonus-token Engram prefetch (overlaps bonus PLE UFS/CLOCK read
 * with host draft/sampling setup before the next verify step begins!). */
int q4_engram_prefetch_bonus_async(q4_engram_ctx_t *ctx,
                                   int32_t t_m2,
                                   int32_t t_m1,
                                   int32_t bonus_tok,
                                   float *out_fp32,
                                   uint8_t *out_raw) {
    if (!ctx || ctx->fd < 0 || bonus_tok < 0 || (!out_fp32 && !out_raw)) return -1;
    int32_t win[3] = { t_m2, t_m1, bonus_tok };
    int jid = q4_engram_prefetch_async_ex(ctx, win, 3u, 2u, 1u, out_fp32, out_raw, 2u);
    if (jid >= 0) {
        atomic_fetch_add_explicit(&ctx->stat_bonus_prefetches, 1ULL, memory_order_relaxed);
    }
    return jid;
}

int q4_engram_wait_ex(q4_engram_ctx_t *ctx, int job_id,
                      uint64_t *out_work_ns, uint64_t *out_wait_ns) {
    if (out_work_ns) *out_work_ns = 0ULL;
    if (out_wait_ns) *out_wait_ns = 0ULL;
    if (!ctx || job_id < 0) return -1;
    if (job_id >= Q4_ENG_JOB_INLINE_BASE) {
        if (out_work_ns) *out_work_ns = (uint64_t)(job_id - Q4_ENG_JOB_INLINE_BASE) * 1000ULL;
        return 0;
    }
    if (job_id >= Q4_ENG_MAX_JOBS) return -1;
    uint64_t t0 = q4_now_ns();
    pthread_mutex_lock(&ctx->mu);
    eng_job_t *j = &ctx->jobs[job_id];
    if (!j->active) { pthread_mutex_unlock(&ctx->mu); return -1; }
    while (!j->done || j->in_flight > 0u) pthread_cond_wait(&ctx->cv_done, &ctx->mu);
    int err = atomic_load_explicit(&j->err, memory_order_acquire);
    uint64_t work_ns = (j->done_ns > j->submit_ns) ? (j->done_ns - j->submit_ns) : 0ULL;
    if (j->dup_src) {
        /* Scatter-copy deduplicated duplicate rows byte-identically from canonical slot */
        for (size_t i = 0; i < j->n_rows; i++) {
            size_t src = j->dup_src[i];
            if (src != SIZE_MAX) {
                if (j->out_raw) {
                    memcpy(j->out_raw + i * j->row_bytes,
                           j->out_raw + src * j->row_bytes, j->row_bytes);
                }
                if (j->out_fp32) {
                    memcpy(j->out_fp32 + i * j->dim,
                           j->out_fp32 + src * j->dim, (size_t)j->dim * sizeof(float));
                }
            }
        }
    }
    if (err == 0 && j->out_fp32 && !ctx->img_pad_val_valid &&
        j->img_pad_save_tok != SIZE_MAX &&
        (j->img_pad_save_tok + 1u) * Q4_PLE_TOTAL_HEADS <= j->n_rows &&
        j->dim * Q4_PLE_TOTAL_HEADS == Q4_PLE_TOTAL_DIM) {
        memcpy(ctx->img_pad_val,
               j->out_fp32 + j->img_pad_save_tok * Q4_PLE_TOTAL_DIM,
               sizeof(ctx->img_pad_val));
        ctx->img_pad_val_valid = true;
    }
    if (err == 0 && j->out_fp32 && !ctx->vid_pad_val_valid &&
        j->vid_pad_save_tok != SIZE_MAX &&
        (j->vid_pad_save_tok + 1u) * Q4_PLE_TOTAL_HEADS <= j->n_rows &&
        j->dim * Q4_PLE_TOTAL_HEADS == Q4_PLE_TOTAL_DIM) {
        memcpy(ctx->vid_pad_val,
               j->out_fp32 + j->vid_pad_save_tok * Q4_PLE_TOTAL_DIM,
               sizeof(ctx->vid_pad_val));
        ctx->vid_pad_val_valid = true;
    }
    j->img_pad_save_tok = SIZE_MAX;
    j->vid_pad_save_tok = SIZE_MAX;
    free(j->row_ids);
    free(j->unique_indices);
    free(j->dup_src);
    free(j->p4k_items);
    free(j->p4k_groups);
    free(j->p4k_runs);
    j->row_ids        = NULL;
    j->unique_indices = NULL;
    j->dup_src        = NULL;
    j->p4k_items      = NULL;
    j->p4k_groups     = NULL;
    j->p4k_runs       = NULL;
    j->active = false;
    j->done = false;
    pthread_mutex_unlock(&ctx->mu);
    uint64_t wait_ns = q4_now_ns() - t0;
    atomic_fetch_add_explicit(&ctx->stat_wait_ns, wait_ns, memory_order_relaxed);
    if (out_work_ns) *out_work_ns = work_ns;
    if (out_wait_ns) *out_wait_ns = wait_ns;
    return err;
}

int q4_engram_wait(q4_engram_ctx_t *ctx, int job_id) {
    return q4_engram_wait_ex(ctx, job_id, NULL, NULL);
}

bool q4_engram_job_is_ready(const q4_engram_ctx_t *ctx, int job_id) {
    if (!ctx || job_id < 0) return false;
    if (job_id >= Q4_ENG_JOB_INLINE_BASE) return true;
    if (job_id >= Q4_ENG_MAX_JOBS) return false;
    q4_engram_ctx_t *m = (q4_engram_ctx_t *)ctx;
    pthread_mutex_lock(&m->mu);
    bool rdy = (!m->jobs[job_id].active || m->jobs[job_id].done);
    pthread_mutex_unlock(&m->mu);
    return rdy;
}

int q4_engram_prefetch_rows_async(q4_engram_ctx_t *ctx,
                                  const uint64_t *row_ids,
                                  size_t n_rows,
                                  float *out_fp32,
                                  uint8_t *out_raw) {
    if (!ctx || ctx->fd < 0 || !row_ids || n_rows == 0u || (!out_fp32 && !out_raw)) return -1;
    uint64_t max_r = ctx->is_q4e2 ? ctx->hdr.n_rows_active
                                  : (ctx->hdr.n_rows_padded ? ctx->hdr.n_rows_padded : ctx->hdr.n_rows_active);
    uint64_t stack_rids[Q4_ENG_INLINE_MAX_ROWS];
    uint64_t hit_mask[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    size_t n_inline_hits = 0u;
    uint64_t inline_ns = 0ULL;
    if (n_rows <= Q4_ENG_INLINE_MAX_ROWS) {
        memcpy(stack_rids, row_ids, n_rows * sizeof(uint64_t));
        if (eng_try_serve_cached_fast(ctx, stack_rids, n_rows, max_r, out_fp32, out_raw,
                                      hit_mask, &n_inline_hits, &inline_ns)) {
            return eng_encode_inline_job_id(inline_ns);
        }
    }
    uint64_t *cp = (uint64_t *)malloc(n_rows * sizeof(uint64_t));
    if (!cp) return -1;
    memcpy(cp, (n_rows <= Q4_ENG_INLINE_MAX_ROWS) ? stack_rids : row_ids, n_rows * sizeof(uint64_t));
    return submit_rows_job_masked(ctx, ctx->fd, ctx->o_direct,
                                  ctx->hdr.data_offset, max_r,
                                  ctx->hdr.qtype, ctx->hdr.row_dim,
                                  ctx->hdr.row_bytes, ctx->hdr.row_bytes,
                                  ctx->hdr.global_scale,
                                  cp, n_rows,
                                  (n_inline_hits > 0u) ? hit_mask : NULL,
                                  out_fp32, out_raw, 0u);
}

int q4_engram_read_rows_sync(q4_engram_ctx_t *ctx,
                             const uint64_t *row_ids,
                             size_t n_rows,
                             float *out_fp32,
                             uint8_t *out_raw) {
    int jid = q4_engram_prefetch_rows_async(ctx, row_ids, n_rows, out_fp32, out_raw);
    if (jid < 0) return -1;
    return q4_engram_wait(ctx, jid);
}

int q4_engram_read_token_embd(q4_engram_ctx_t *ctx,
                              const int32_t *token_ids,
                              size_t n_tok,
                              float *out_fp32,
                              uint8_t *out_raw) {
    if (!ctx || ctx->embd_fd < 0 || !token_ids || n_tok == 0) return -1;
    if (n_tok == 1) {
        uint64_t t0 = q4_now_ns();
        uint64_t tid = (token_ids[0] >= 0 && (uint32_t)token_ids[0] < ctx->embd_vocab)
                       ? (uint64_t)token_ids[0] : 0ULL;
        uint64_t off = ctx->embd_offset + tid * (uint64_t)ctx->embd_row_stride;
        size_t need = ((size_t)ctx->embd_row_bytes + 8191u) & ~4095u;
        pthread_mutex_lock(&ctx->embd_mu);
        if (ctx->embd_hotpin) {
            const uint32_t tok_u32 = (uint32_t)tid;
            bool hp_hit = false;
            if (out_raw) {
                float row_sc = 1.0f;
                if (q4_embed_hotpin_lookup_raw(ctx->embd_hotpin, tok_u32, out_raw,
                                               ctx->embd_row_bytes, &row_sc) == Q4_HOTPIN_HIT) {
                    if (out_fp32) {
                        if (ctx->embd_row_scales) {
                            const int8_t *qs = (const int8_t *)out_raw;
                            for (uint32_t d = 0u; d < ctx->embd_dim; d++) {
                                out_fp32[d] = (float)qs[d] * row_sc;
                            }
                        } else {
                            dequant_row_to_fp32(out_raw, ctx->embd_qtype, ctx->embd_dim,
                                                ctx->embd_scale, out_fp32);
                        }
                    }
                    hp_hit = true;
                }
            } else if (out_fp32) {
                if (q4_embed_hotpin_lookup_fp32(ctx->embd_hotpin, tok_u32, out_fp32,
                                                ctx->embd_dim) == Q4_HOTPIN_HIT) {
                    hp_hit = true;
                }
            }
            if (hp_hit) {
                atomic_fetch_add_explicit(&ctx->stat_rows, 1, memory_order_relaxed);
                pthread_mutex_unlock(&ctx->embd_mu);
                atomic_fetch_add_explicit(&ctx->stat_wait_ns, q4_now_ns() - t0, memory_order_relaxed);
                return 0;
            }
        }
        uint8_t *sb = ctx->embd_scratch;
        size_t sb_sz = ctx->embd_scratch_size;
        bool owned_sb = false;
        if (!sb || sb_sz < need) {
            void *tmp = NULL;
            const size_t palign = q4_page_align_bytes();
            size_t alloc_sz = (need < palign) ? palign : need;
            if (posix_memalign(&tmp, palign, alloc_sz) != 0 || !tmp) {
                pthread_mutex_unlock(&ctx->embd_mu);
                return -1;
            }
            sb = (uint8_t *)tmp;
            sb_sz = alloc_sz;
            owned_sb = true;
        }
        const uint8_t *slice = NULL;
        uint64_t rb = 0;
        q4_demand_gate_enter(&ctx->demand_gate);
        ssize_t r = pread_aligned(ctx->embd_fd, ctx->embd_o_direct, off,
                                  ctx->embd_row_bytes, sb, sb_sz, &slice, &rb);
        q4_demand_gate_exit(&ctx->demand_gate);
        if (r >= 0) {
            if (out_raw) memcpy(out_raw, slice, ctx->embd_row_bytes);
            if (out_fp32) {
                if (ctx->embd_row_scales) {
                    const float rs = ctx->embd_row_scales[tid];
                    const int8_t *qs = (const int8_t *)slice;
                    for (uint32_t d = 0u; d < ctx->embd_dim; d++) out_fp32[d] = rs * (float)qs[d];
                } else {
                    dequant_row_to_fp32(slice, ctx->embd_qtype, ctx->embd_dim, ctx->embd_scale, out_fp32);
                }
            }
            atomic_fetch_add_explicit(&ctx->stat_ufs_bytes, rb, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->stat_rows, 1, memory_order_relaxed);
        }
        if (owned_sb) free(sb);
        pthread_mutex_unlock(&ctx->embd_mu);
        atomic_fetch_add_explicit(&ctx->stat_wait_ns, q4_now_ns() - t0, memory_order_relaxed);
        return (r >= 0) ? 0 : -1;
    }

    uint64_t *rids = (uint64_t *)malloc(n_tok * sizeof(uint64_t));
    if (!rids) return -1;
    for (size_t i = 0; i < n_tok; i++) {
        rids[i] = (token_ids[i] >= 0 && (uint32_t)token_ids[i] < ctx->embd_vocab)
                  ? (uint64_t)token_ids[i] : 0ULL;
    }

    uint64_t hit_mask[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    size_t n_hp_hits = 0u;
    if (n_tok <= Q4_ENG_INLINE_MAX_ROWS) {
        pthread_mutex_lock(&ctx->embd_mu);
        if (ctx->embd_hotpin) {
            for (size_t i = 0u; i < n_tok; i++) {
                const uint32_t tok_u32 = (uint32_t)rids[i];
                bool hp_hit = false;
                if (out_raw) {
                    uint8_t *dst_r = out_raw + i * (size_t)ctx->embd_row_bytes;
                    float row_sc = 1.0f;
                    if (q4_embed_hotpin_lookup_raw(ctx->embd_hotpin, tok_u32, dst_r,
                                                   ctx->embd_row_bytes, &row_sc) == Q4_HOTPIN_HIT) {
                        if (out_fp32) {
                            float *dst_f = out_fp32 + i * (size_t)ctx->embd_dim;
                            if (ctx->embd_row_scales) {
                                const int8_t *qs = (const int8_t *)dst_r;
                                for (uint32_t d = 0u; d < ctx->embd_dim; d++) {
                                    dst_f[d] = (float)qs[d] * row_sc;
                                }
                            } else {
                                dequant_row_to_fp32(dst_r, ctx->embd_qtype, ctx->embd_dim,
                                                    ctx->embd_scale, dst_f);
                            }
                        }
                        hp_hit = true;
                    }
                } else if (out_fp32) {
                    if (q4_embed_hotpin_lookup_fp32(ctx->embd_hotpin, tok_u32,
                                                    out_fp32 + i * (size_t)ctx->embd_dim,
                                                    ctx->embd_dim) == Q4_HOTPIN_HIT) {
                        hp_hit = true;
                    }
                }
                if (hp_hit) {
                    hit_mask[i >> 6] |= (1ULL << (i & 63u));
                    n_hp_hits++;
                }
            }
        }
        pthread_mutex_unlock(&ctx->embd_mu);
        if (n_hp_hits > 0u) {
            atomic_fetch_add_explicit(&ctx->stat_rows, (uint64_t)n_hp_hits, memory_order_relaxed);
            if (n_hp_hits == n_tok) {
                free(rids);
                return 0;
            }
        }
    }

    int jid = submit_rows_job_masked(ctx, ctx->embd_fd, ctx->embd_o_direct,
                                     ctx->embd_offset, ctx->embd_vocab,
                                     ctx->embd_qtype, ctx->embd_dim,
                                     ctx->embd_row_bytes, ctx->embd_row_stride,
                                     ctx->embd_scale, rids, n_tok,
                                     (n_hp_hits > 0u) ? hit_mask : NULL,
                                     out_fp32, out_raw, 0u);
    if (jid < 0) return -1;
    return q4_engram_wait(ctx, jid);
}

static inline uint16_t eng_fp32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

int q4_engram_read_token_embd_bf16(q4_engram_ctx_t *ctx,
                                   const int32_t *token_ids,
                                   size_t n_tok,
                                   uint16_t *out_bf16) {
    if (!ctx || ctx->embd_fd < 0 || !token_ids || !out_bf16 || n_tok == 0u) return -1;
    if (ctx->embd_dim == 0u) return -1;
    if (n_tok == 1u) {
        pthread_mutex_lock(&ctx->embd_mu);
        if (ctx->embd_hotpin) {
            uint32_t tok_u32 = (token_ids[0] >= 0 && (uint32_t)token_ids[0] < ctx->embd_vocab)
                             ? (uint32_t)token_ids[0] : 0u;
            if (q4_embed_hotpin_lookup_bf16(ctx->embd_hotpin, tok_u32,
                                            out_bf16, ctx->embd_dim) == Q4_HOTPIN_HIT) {
                atomic_fetch_add_explicit(&ctx->stat_rows, 1, memory_order_relaxed);
                pthread_mutex_unlock(&ctx->embd_mu);
                return 0;
            }
        }
        pthread_mutex_unlock(&ctx->embd_mu);
    }
    if (ctx->embd_qtype == Q4_QT_BF16 &&
        ctx->embd_row_bytes == ctx->embd_dim * sizeof(uint16_t) &&
        !ctx->embd_row_scales) {
        /* Direct 0-conversion O_DIRECT read of raw BF16 token_embd rows! */
        return q4_engram_read_token_embd(ctx, token_ids, n_tok, NULL, (uint8_t *)out_bf16);
    }
    const size_t total_el = n_tok * (size_t)ctx->embd_dim;
    float stack_buf[Q4_HIDDEN_SIZE];
    float *tmp;
    if (total_el <= Q4_HIDDEN_SIZE) {
        memset(stack_buf, 0, total_el * sizeof(float));
        tmp = stack_buf;
    } else {
        tmp = (float *)calloc(total_el, sizeof(float));
    }
    if (!tmp) return -1;
    int rc = q4_engram_read_token_embd(ctx, token_ids, n_tok, tmp, NULL);
    if (rc == 0) {
        for (size_t i = 0u; i < total_el; i++) {
            out_bf16[i] = eng_fp32_to_bf16_rne(tmp[i]);
        }
    }
    if (tmp != stack_buf) free(tmp);
    return rc;
}

uint32_t q4_engram_embd_dim(const q4_engram_ctx_t *ctx) {
    return (ctx && ctx->embd_fd >= 0) ? ctx->embd_dim : 0u;
}

uint32_t q4_engram_embd_vocab(const q4_engram_ctx_t *ctx) {
    return (ctx && ctx->embd_fd >= 0) ? ctx->embd_vocab : 0u;
}

void q4_engram_get_stats(const q4_engram_ctx_t *ctx, q4_engram_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    out->lookups              = atomic_load_explicit(&ctx->stat_lookups, memory_order_relaxed);
    out->rows_read            = atomic_load_explicit(&ctx->stat_rows, memory_order_relaxed);
    out->ufs_bytes_read       = atomic_load_explicit(&ctx->stat_ufs_bytes, memory_order_relaxed);
    out->total_wait_ns        = atomic_load_explicit(&ctx->stat_wait_ns, memory_order_relaxed);
    out->dedup_saved          = atomic_load_explicit(&ctx->stat_dedup_saved, memory_order_relaxed);
    out->page_dedup_saved     = atomic_load_explicit(&ctx->stat_page_dedup_saved, memory_order_relaxed);
    out->inline_fast_jobs     = atomic_load_explicit(&ctx->stat_inline_fast_jobs, memory_order_relaxed);
    out->coalesced_runs       = atomic_load_explicit(&ctx->stat_coalesced_runs, memory_order_relaxed);
    out->coalesced_reads_saved = atomic_load_explicit(&ctx->stat_coalesced_reads_saved, memory_order_relaxed);
    out->bonus_prefetches     = atomic_load_explicit(&ctx->stat_bonus_prefetches, memory_order_relaxed);
    out->cache_hits           = atomic_load_explicit(&ctx->stat_cache_hits, memory_order_relaxed);
    out->cache_misses         = atomic_load_explicit(&ctx->stat_cache_misses, memory_order_relaxed);
    if (ctx->is_q4e2) {
        if (ctx->ple_lru) {
            q4_ple_row_lru_stats_t ps;
            q4_ple_row_lru_get_stats(ctx->ple_lru, &ps);
            out->cache_entries = ps.used_rows;
            out->cache_cap     = ps.capacity_rows;
            out->cache_ram_mb  = (double)ps.live_total_bytes / (1024.0 * 1024.0);
            out->cache_ways    = (ps.capacity_rows > 0u) ? ps.ways : 1u;
        } else {
            out->cache_ways    = 1u;
        }
    } else {
        q4_engram_ctx_t *m = (q4_engram_ctx_t *)ctx;
        pthread_mutex_lock(&m->cache_mu);
        out->cache_entries    = ctx->lru_used;
        out->cache_cap        = ctx->lru_cap;
        out->cache_ram_mb     = (double)ctx->lru_alloc_bytes / (1024.0 * 1024.0);
        out->cache_ways       = 1u;
        pthread_mutex_unlock(&m->cache_mu);
    }
    out->o_direct_active      = ctx->o_direct;
    out->embd_o_direct_active = ctx->embd_o_direct;
    out->qtype                = ctx->hdr.qtype;
    out->num_threads          = (uint32_t)ctx->num_threads;
    out->scratch_ram_mb       = ((double)ctx->num_threads * (double)ctx->scratch_size) / (1024.0 * 1024.0);
}

void q4_engram_reset_turn_stats(q4_engram_ctx_t *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->stat_wait_ns, 0, memory_order_relaxed);
}

void q4_engram_get_demand_gate_stats(const q4_engram_ctx_t *ctx,
                                     q4_demand_gate_stats_t *out) {
    if (!out) return;
    if (!ctx) {
        memset(out, 0, sizeof(*out));
        return;
    }
    q4_demand_gate_get_stats(&ctx->demand_gate, out);
}

bool q4_engram_get_io_desc(const q4_engram_ctx_t *ctx, q4_engram_io_desc_t *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    if (!ctx || ctx->fd < 0) return false;
    out->fd                  = ctx->fd;
    out->o_direct            = ctx->o_direct;
    out->is_q4e2             = ctx->is_q4e2;
    out->q4e2_page_crc32     = ctx->is_q4e2 ? ctx->q4e2_page_crc32 : false;
    out->data_offset         = ctx->hdr.data_offset;
    out->n_rows_max          = ctx->is_q4e2
                             ? ctx->hdr.n_rows_active
                             : (ctx->hdr.n_rows_padded ? ctx->hdr.n_rows_padded : ctx->hdr.n_rows_active);
    out->qtype               = ctx->hdr.qtype;
    out->row_dim             = ctx->hdr.row_dim;
    out->row_bytes           = ctx->hdr.row_bytes;
    out->rows_per_page       = ctx->is_q4e2 ? ctx->q4e2_hdr.rows_per_page : 0u;
    out->scale_region_offset = ctx->is_q4e2 ? ctx->q4e2_hdr.scale_region_offset : 0u;
    out->global_scale        = ctx->hdr.global_scale;
    if (ctx->is_q4e2) {
        memcpy(out->lut16, ctx->q4e2_hdr.lut16, sizeof(out->lut16));
    }
    return true;
}

bool q4_engram_cache_probe_row(q4_engram_ctx_t *ctx, uint64_t row_id,
                               uint8_t *dst_raw, uint32_t dst_cap,
                               uint16_t *out_scale_f16) {
    if (out_scale_f16) *out_scale_f16 = 0u;
    if (!ctx || ctx->fd < 0 || !dst_raw || ctx->hdr.row_bytes == 0u ||
        dst_cap < ctx->hdr.row_bytes) {
        return false;
    }
    const uint32_t rb = ctx->hdr.row_bytes;
    if (ctx->is_q4e2) {
        if (!ctx->ple_lru || !q4_ple_row_lru_is_active(ctx->ple_lru)) return false;
        uint16_t sc = 0u;
        if (q4_ple_row_lru_lookup_raw(ctx->ple_lru, row_id, dst_raw, dst_cap, &sc) == Q4_HOTPIN_HIT) {
            if (out_scale_f16) *out_scale_f16 = sc;
            atomic_fetch_add_explicit(&ctx->stat_cache_hits, 1ULL, memory_order_relaxed);
            return true;
        }
        atomic_fetch_add_explicit(&ctx->stat_cache_misses, 1ULL, memory_order_relaxed);
        return false;
    }
    if (eng_lru_get(ctx, row_id, dst_raw, rb)) {
        atomic_fetch_add_explicit(&ctx->stat_cache_hits, 1ULL, memory_order_relaxed);
        return true;
    }
    return false;
}

uint32_t q4_engram_cache_probe_batch_raw(q4_engram_ctx_t *ctx,
                                         const uint64_t *row_ids,
                                         uint32_t n_rows,
                                         uint8_t *out_raw,
                                         uint32_t raw_stride,
                                         uint16_t *out_scales,
                                         uint8_t *out_hit_flags) {
    if (!out_hit_flags || n_rows == 0u) return 0u;
    if (!ctx || ctx->fd < 0 || !ctx->is_q4e2 || !ctx->ple_lru ||
        !row_ids || !out_raw || !out_scales ||
        raw_stride < ctx->hdr.row_bytes ||
        !q4_ple_row_lru_is_active(ctx->ple_lru)) {
        memset(out_hit_flags, 0, n_rows);
        return 0u;
    }
    uint32_t hits = q4_ple_row_lru_lookup_batch_raw(
        ctx->ple_lru, row_ids, n_rows, out_raw, raw_stride, out_scales, out_hit_flags);
    if (hits > 0u) {
        atomic_fetch_add_explicit(&ctx->stat_cache_hits, (uint64_t)hits, memory_order_relaxed);
    }
    if (hits < n_rows) {
        atomic_fetch_add_explicit(&ctx->stat_cache_misses, (uint64_t)(n_rows - hits), memory_order_relaxed);
    }
    return hits;
}

void q4_engram_cache_insert_row(q4_engram_ctx_t *ctx, uint64_t row_id,
                                const uint8_t *src_raw, uint16_t scale_f16,
                                uint32_t row_bytes) {
    if (!ctx || ctx->fd < 0 || !src_raw || row_bytes == 0u || row_bytes != ctx->hdr.row_bytes) {
        return;
    }
    if (ctx->is_q4e2) {
        if (ctx->ple_lru) {
            (void)q4_ple_row_lru_insert_raw(ctx->ple_lru, row_id, src_raw, scale_f16);
        }
        return;
    }
    eng_lru_put(ctx, row_id, src_raw, row_bytes);
}

int q4_engram_enable_default_lru(q4_engram_ctx_t *ctx, uint32_t total_ram_mb) {
    if (!ctx) return -1;
    return q4_engram_set_cache_mb(ctx, q4_engram_lru_default_mb(total_ram_mb));
}

int64_t q4_engram_load_warmseed_file(q4_engram_ctx_t *ctx, const char *q4ws_path) {
    if (!ctx || !q4ws_path || !q4ws_path[0]) return Q4_HOTPIN_ERR_ARG;
    if (!ctx->is_q4e2 || !ctx->ple_lru) return Q4_HOTPIN_ERR_STATE;

    int64_t seeded = q4_ple_row_lru_load_warmseed_file(ctx->ple_lru, q4ws_path);
    if (seeded < 0) return seeded;
    if (seeded > 0) {
        q4_ple_row_lru_stats_t ps;
        q4_ple_row_lru_get_stats(ctx->ple_lru, &ps);
        if (ps.warmseed_loaded && !ps.is_shrunk) {
            uint64_t prev = atomic_load_explicit(&ctx->stat_warmseed_rows, memory_order_relaxed);
            for (;;) {
                uint64_t next = (prev <= UINT64_MAX - (uint64_t)seeded)
                              ? (prev + (uint64_t)seeded) : UINT64_MAX;
                if (next > (uint64_t)ps.used_rows) next = (uint64_t)ps.used_rows;
                if (atomic_compare_exchange_weak_explicit(
                        &ctx->stat_warmseed_rows, &prev, next,
                        memory_order_relaxed, memory_order_relaxed)) {
                    break;
                }
            }
            atomic_store_explicit(&ctx->warmseed_loaded, true, memory_order_release);
        }
    }
    return seeded;
}

uint64_t q4_engram_shrink_lru_to_zero(q4_engram_ctx_t *ctx) {
    if (!ctx) return 0ULL;
    if (ctx->is_q4e2 && ctx->ple_lru) {
        uint64_t rec = q4_ple_row_lru_shrink_to_zero(ctx->ple_lru);
        atomic_store_explicit(&ctx->warmseed_loaded, false, memory_order_release);
        atomic_store_explicit(&ctx->stat_warmseed_rows, 0ULL, memory_order_relaxed);
        return rec;
    }
    q4_engram_stats_t st;
    q4_engram_get_stats(ctx, &st);
    uint64_t before = (uint64_t)(st.cache_ram_mb * 1024.0 * 1024.0);
    (void)q4_engram_set_cache_mb(ctx, 0u);
    return before;
}

void q4_engram_get_lru_stats(const q4_engram_ctx_t *ctx, q4_engram_lru_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;

    const uint64_t hits   = atomic_load_explicit(&ctx->stat_cache_hits, memory_order_relaxed);
    const uint64_t misses = atomic_load_explicit(&ctx->stat_cache_misses, memory_order_relaxed);
    out->hits     = hits;
    out->misses   = misses;
    out->hit_rate = (hits + misses > 0ULL) ? ((double)hits / (double)(hits + misses)) : 0.0;
    out->qtype    = ctx->hdr.qtype;

    if (ctx->is_q4e2 && ctx->ple_lru) {
        q4_ple_row_lru_stats_t ps;
        q4_ple_row_lru_get_stats(ctx->ple_lru, &ps);
        out->bytes_resident  = ps.live_total_bytes;
        out->capacity_rows   = ps.capacity_rows;
        out->used_rows       = ps.used_rows;
        out->ways            = (ps.capacity_rows > 0u) ? ps.ways : 0u;
        out->evictions       = ps.evictions;
        out->warmseed_loaded = ps.warmseed_loaded &&
                               atomic_load_explicit(&ctx->warmseed_loaded, memory_order_acquire);
        uint64_t ws_rows = out->warmseed_loaded
                         ? atomic_load_explicit(&ctx->stat_warmseed_rows, memory_order_relaxed)
                         : 0ULL;
        if (ws_rows > (uint64_t)ps.used_rows) ws_rows = (uint64_t)ps.used_rows;
        out->warmseed_rows = ws_rows;
    } else {
        q4_engram_ctx_t *m = (q4_engram_ctx_t *)ctx;
        pthread_mutex_lock(&m->cache_mu);
        out->bytes_resident = (uint64_t)ctx->lru_alloc_bytes;
        out->capacity_rows  = ctx->lru_cap;
        out->used_rows      = ctx->lru_used;
        out->ways           = (ctx->lru_cap > 0u) ? 1u : 0u;
        pthread_mutex_unlock(&m->cache_mu);
    }

    q4_engram_ctx_t *mc = (q4_engram_ctx_t *)ctx;
    pthread_mutex_lock(&mc->embd_mu);
    if (mc->embd_hotpin) {
        q4_embed_hotpin_stats_t es;
        q4_embed_hotpin_get_stats(mc->embd_hotpin, &es);
        out->embd_hits           = es.hits;
        out->embd_misses         = es.misses;
        out->embd_bytes_resident = es.live_total_bytes;
    }
    pthread_mutex_unlock(&mc->embd_mu);
}

q4_ple_row_lru_t *q4_engram_get_ple_lru(q4_engram_ctx_t *ctx) {
    return (ctx && ctx->is_q4e2) ? ctx->ple_lru : NULL;
}

int q4_engram_set_embed_hotpin_mb(q4_engram_ctx_t *ctx,
                                  uint32_t cache_mb,
                                  const q4_hotpin_priority_t *prio_opt) {
    if (!ctx || cache_mb > Q4_PLE_LRU_MAX_BUDGET_MB) return -1;
    pthread_mutex_lock(&ctx->embd_mu);
    if (cache_mb == 0u) {
        if (ctx->embd_hotpin) {
            q4_embed_hotpin_destroy(ctx->embd_hotpin);
            ctx->embd_hotpin = NULL;
        }
        pthread_mutex_unlock(&ctx->embd_mu);
        return 0;
    }
    if (ctx->embd_fd < 0 || !ctx->embd_path_copy || !ctx->embd_path_copy[0] ||
        ctx->embd_vocab == 0u || ctx->embd_dim == 0u) {
        pthread_mutex_unlock(&ctx->embd_mu);
        return -1;
    }

    const bool is_2plane_i8 = (ctx->embd_row_scales != NULL) &&
                              (ctx->embd_qtype == Q4_QT_HVX_Q8_G64 || ctx->embd_qtype == Q4_QT_Q8_0) &&
                              (ctx->embd_row_bytes == ctx->embd_dim);
    const bool is_16bit     = (ctx->embd_row_scales == NULL) &&
                              (ctx->embd_qtype == Q4_QT_BF16 || ctx->embd_qtype == Q4_QT_F16);
    if (!is_2plane_i8 && !is_16bit) {
        pthread_mutex_unlock(&ctx->embd_mu);
        return -1;
    }

    q4_embed_hotpin_cfg_t ecfg;
    q4_embed_hotpin_cfg_default(&ecfg);
    ecfg.vocab_size                 = ctx->embd_vocab;
    ecfg.embd_dim                   = ctx->embd_dim;
    ecfg.qtype                      = ctx->embd_qtype;
    ecfg.row_stride                 = ctx->embd_row_stride;
    ecfg.budget_bytes               = (uint64_t)cache_mb * 1024ULL * 1024ULL;
    ecfg.use_mmap                   = true;
    ecfg.retain_priority_for_regrow = true;

    int err = 0;
    q4_embed_hotpin_t *fresh = q4_embed_hotpin_open_file(
        ctx->embd_path_copy, ctx->embd_offset,
        is_2plane_i8 ? ctx->embd_row_scales : NULL,
        &ecfg, prio_opt, &err);
    if (!fresh || err != Q4_HOTPIN_OK) {
        if (fresh) q4_embed_hotpin_destroy(fresh);
        pthread_mutex_unlock(&ctx->embd_mu);
        return -1;
    }

    if (ctx->embd_hotpin) {
        q4_embed_hotpin_destroy(ctx->embd_hotpin);
    }
    ctx->embd_hotpin = fresh;
    pthread_mutex_unlock(&ctx->embd_mu);
    return 0;
}
