/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * src/q4_notes_mem.c — Zero-RAM-Overhead Bilingual Dynamic N-gram Editable User Memory
 *
 * Clean-room pure C11 implementation (libc + pthread only):
 *   - Packed UTF-8 text arena (zero per-string malloc overhead, volatile-zero scrub)
 *   - Compact 32-byte note slot table + open-addressed ID hash map
 *   - Delta-varint block-chained inverted index (word unigrams + UTF-8 char 3-grams)
 *     + paired exact-decrement 2-hash DF table (unigrams + bigrams + char 3-grams)
 *   - Exact BM25 + IDF scoring with field weights, exact subject boost, recency
 *     tie-break, and deterministic total ordering
 *   - Crash-safe CRC32 binary journal + atomic mode-0600 compaction (zero erased
 *     bytes remaining in RAM or on disk)
 *   - Thread-safe concurrent readers + atomic writers via pthread_rwlock_t
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_notes_mem.h"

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
 * Internal Constants & Limits
 * ========================================================================= */

#define Q4_FILE_HDR_BYTES       16u
#define Q4_REC_HDR_BYTES        28u
#define Q4_REC_CRC_BYTES         4u
#define Q4_REC_MIN_BYTES        (Q4_REC_HDR_BYTES + Q4_REC_CRC_BYTES)
#define Q4_REC_MAGIC_LE         0x524E3451u /* "Q4NR" */
#define Q4_FILE_MAGIC_LE        0x4D4E3451u /* "Q4NM" */
#define Q4_MAX_JOURNAL_LOAD     (256u * 1024u * 1024u)

#define Q4_OP_PUT               1u
#define Q4_OP_EDIT              2u
#define Q4_OP_ERASE             3u

#define Q4_SLOT_FLAG_ALIVE      0x8000u
#define Q4_SLOT_DOCLEN_MASK     0x7FFFu
#define Q4_IDMAP_EMPTY          0u
#define Q4_IDMAP_TOMB           0xFFFFFFFFu
#define Q4_SLOT_NONE            0xFFFFFFFFu

#define Q4_POST_BLK_DATA        16u
#define Q4_POST_BLK_NONE        0x00FFFFFFu
#define Q4_POST_NEXT_MASK       0x00FFFFFFu
#define Q4_POST_USED_SHIFT      24u

#define Q4_INIT_INV_UNI_CAP     1024u
#define Q4_INIT_INV_TRI_CAP     1024u
#define Q4_INIT_DF_CAP          4096u
#define Q4_LARGE_INV_UNI_CAP    2048u
#define Q4_LARGE_INV_TRI_CAP    2048u
#define Q4_LARGE_DF_CAP         16384u
#define Q4_SCALE_THRESHOLD      2500u

#define Q4_MAX_IDX_UNI          48u
#define Q4_MAX_IDX_BI           32u
#define Q4_MAX_IDX_TRI          28u

#define Q4_MAX_Q_UNI            64u
#define Q4_MAX_Q_BI             64u
#define Q4_MAX_Q_TRI            128u
#define Q4_MAX_WORD_CP          64u
#define Q4_RERANK_MIN_CANDS     128u

#define Q4_DOM_UNI              0x01u
#define Q4_DOM_BI               0x02u
#define Q4_DOM_TRI              0x03u
#define Q4_DOM_SUBJ             0x04u

/* =========================================================================
 * Internal Data Structures
 * ========================================================================= */

typedef struct q4_note_slot_s {
    uint64_t id;             /* unique note id (1..UINT64_MAX) */
    uint32_t rev_seq;        /* monotonic recency/edit sequence */
    uint32_t updated_sec;    /* unix epoch seconds */
    uint32_t subject_hash;   /* 32-bit hash of normalized subject */
    uint32_t text_off;       /* byte offset into text_arena (or next free slot if dead) */
    uint16_t subj_len;       /* UTF-8 byte length of subject */
    uint16_t body_len;       /* UTF-8 byte length of body */
    uint16_t tags_len;       /* UTF-8 byte length of tags */
    uint16_t doc_len_flags;  /* bit15 = ALIVE, bits0..14 = normalized token count */
} q4_note_slot_t;            /* 32 bytes */

typedef struct q4_post_blk_s {
    uint32_t hdr;                     /* bits0..23: next idx (0xFFFFFF=none), bits24..28: used */
    uint8_t  data[Q4_POST_BLK_DATA];  /* delta-varint stream */
} q4_post_blk_t;                      /* 20 bytes */

typedef struct q4_post_bucket_s {
    uint32_t head;
    uint32_t tail;
    uint32_t last_doc;
} q4_post_bucket_t;                   /* 12 bytes */

typedef struct q4_idx_features_s {
    uint64_t uni[Q4_MAX_IDX_UNI];
    uint64_t bi[Q4_MAX_IDX_BI];
    uint64_t tri[Q4_MAX_IDX_TRI];
    uint16_t n_uni;
    uint16_t n_bi;
    uint16_t n_tri;
    uint16_t doc_len;
    uint32_t subj_hash;
    uint64_t subj_first_uni;
    bool     has_subj_first_uni;
} q4_idx_features_t;

typedef struct q4_query_features_s {
    uint64_t uni[Q4_MAX_Q_UNI];
    double   uni_idf[Q4_MAX_Q_UNI];
    uint64_t bi[Q4_MAX_Q_BI];
    double   bi_idf[Q4_MAX_Q_BI];
    uint64_t tri[Q4_MAX_Q_TRI];
    double   tri_idf[Q4_MAX_Q_TRI];
    size_t   n_uni;
    size_t   n_bi;
    size_t   n_tri;
    char     norm_query[512];
    size_t   norm_query_len;
    uint32_t norm_query_hash;
} q4_query_features_t;

struct q4_notes_mem_s {
    pthread_mutex_t  wr_fair_mtx;
    bool             fair_mtx_inited;
    pthread_rwlock_t rwlock;
    bool             rwlock_inited;
    q4_notes_opts_t  opts;

    /* Journal state */
    char            *journal_path;
    int              journal_fd;
    uint64_t         journal_size;
    uint32_t         corrupt_tail_trimmed;
    uint32_t         compact_seq;
    uint32_t         dead_ops_since_compact;

    /* Note slots & ID map */
    q4_note_slot_t  *slots;
    uint32_t         slots_used;
    uint32_t         slots_cap;
    uint32_t         free_slot_head;
    uint32_t         live_notes;
    uint64_t         total_doc_len;
    uint64_t         next_id;
    uint32_t         rev_seq;

    uint32_t        *id_map;
    uint32_t         id_map_cap;
    uint32_t         id_map_used; /* live + tombstones */

    /* Contiguous UTF-8 text arena (subject || body || tags, no NULs) */
    uint8_t         *text_buf;
    size_t           text_used;
    size_t           text_cap;
    size_t           dead_text_bytes;

    /* Delta-varint inverted index */
    q4_post_bucket_t *inv_uni;
    uint32_t          inv_uni_cap;
    q4_post_bucket_t *inv_tri;
    uint32_t          inv_tri_cap;

    q4_post_blk_t    *post_blks;
    uint32_t          post_blks_used;
    uint32_t          post_blks_cap;
    uint32_t          post_blks_live;
    uint32_t          post_free_head;

    /* Paired exact-decrement 2-hash DF table */
    uint16_t         *df_tab[2];
    uint32_t          df_cap;
};

/* =========================================================================
 * Low-Level Utilities: Scrub, Endian, CRC32, Hashing
 * ========================================================================= */

static void q4_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) {
        return;
    }
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; i++) {
        p[i] = 0u;
    }
}

static void q4_secure_zero_cstr(char *s) {
    if (!s) {
        return;
    }
    volatile char *p = (volatile char *)s;
    while (*p != '\0') {
        *p = '\0';
        p++;
    }
}

static uint16_t q4_rd16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t q4_rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t q4_rd64_le(const uint8_t *p) {
    return ((uint64_t)q4_rd32_le(p)) | ((uint64_t)q4_rd32_le(p + 4) << 32);
}

static void q4_wr16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void q4_wr32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void q4_wr64_le(uint8_t *p, uint64_t v) {
    q4_wr32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    q4_wr32_le(p + 4, (uint32_t)(v >> 32));
}

static uint32_t q4_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static uint64_t q4_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t q4_hash64_bytes(uint8_t domain, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)domain;
    h *= 1099511628211ULL;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return q4_splitmix64(h);
}

static uint64_t q4_hash64_cps(uint8_t domain, const uint32_t *cps, size_t n) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)domain;
    h *= 1099511628211ULL;
    for (size_t i = 0u; i < n; i++) {
        uint32_t c = cps[i];
        h ^= (uint64_t)(c & 0xFFu);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((c >> 8) & 0xFFu);
        h *= 1099511628211ULL;
        h ^= (uint64_t)((c >> 16) & 0xFFu);
        h *= 1099511628211ULL;
    }
    return q4_splitmix64(h);
}

static uint64_t q4_hash64_bigram(uint64_t h1, uint64_t h2) {
    uint64_t mixed = h1 ^ q4_splitmix64(h2 ^ 0x517cc1b727220a95ULL) ^ ((uint64_t)Q4_DOM_BI << 56);
    return q4_splitmix64(mixed);
}

static uint64_t q4_hash64_trigram(uint32_t c0, uint32_t c1, uint32_t c2) {
    uint32_t tri[3];
    tri[0] = c0;
    tri[1] = c1;
    tri[2] = c2;
    return q4_hash64_cps(Q4_DOM_TRI, tri, 3u);
}

static uint32_t q4_next_rev(uint32_t cur, uint32_t explicit_rev) {
    if (explicit_rev != 0u) {
        return explicit_rev;
    }
    return (cur == UINT32_MAX) ? UINT32_MAX : (cur + 1u);
}

/* Writer-fair rwlock turnstile: prevents reader-preferring writer starvation on glibc */
static int q4_rdlock(q4_notes_mem_t *mem) {
    if (pthread_mutex_lock(&mem->wr_fair_mtx) != 0) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = pthread_rwlock_rdlock(&mem->rwlock);
    (void)pthread_mutex_unlock(&mem->wr_fair_mtx);
    return (rc == 0) ? Q4_NOTES_OK : Q4_NOTES_ERR_LOCK;
}

static int q4_wrlock(q4_notes_mem_t *mem) {
    if (pthread_mutex_lock(&mem->wr_fair_mtx) != 0) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = pthread_rwlock_wrlock(&mem->rwlock);
    (void)pthread_mutex_unlock(&mem->wr_fair_mtx);
    return (rc == 0) ? Q4_NOTES_OK : Q4_NOTES_ERR_LOCK;
}

static void q4_unlock(q4_notes_mem_t *mem) {
    (void)pthread_rwlock_unlock(&mem->rwlock);
}

static uint32_t q4_now_sec(void) {
    time_t t = time(NULL);
    if (t <= 0) {
        return 0u;
    }
    return (uint32_t)t;
}

static size_t q4_grow_cap(size_t cur, size_t need, size_t min_cap) {
    size_t cap = (cur < min_cap) ? min_cap : cur;
    while (cap < need) {
        size_t add = cap >> 2; /* 1.25x geometric growth to keep RAM headroom tight */
        if (add < 64u) {
            add = 64u;
        }
        if (cap > SIZE_MAX - add) {
            return need;
        }
        cap += add;
    }
    return cap;
}

/* =========================================================================
 * UTF-8 Safe Codec & Bilingual English + Arabic Normalization
 * ========================================================================= */

static bool q4_utf8_decode(const uint8_t *s, size_t len, size_t *pos, uint32_t *out_cp) {
    size_t i = *pos;
    if (i >= len) {
        *out_cp = 0u;
        return false;
    }
    uint8_t b0 = s[i];
    if (b0 < 0x80u) {
        *pos = i + 1u;
        *out_cp = (uint32_t)b0;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 1u < len && (s[i + 1u] & 0xC0u) == 0x80u) {
            *pos = i + 2u;
            *out_cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(s[i + 1u] & 0x3Fu);
            return true;
        }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 2u < len) {
            uint8_t b1 = s[i + 1u];
            uint8_t b2 = s[i + 2u];
            bool ok_b1 = false;
            if (b0 == 0xE0u) {
                ok_b1 = (b1 >= 0xA0u && b1 <= 0xBFu);
            } else if (b0 == 0xEDu) {
                ok_b1 = (b1 >= 0x80u && b1 <= 0x9Fu); /* reject UTF-16 surrogates */
            } else {
                ok_b1 = ((b1 & 0xC0u) == 0x80u);
            }
            if (ok_b1 && (b2 & 0xC0u) == 0x80u) {
                *pos = i + 3u;
                *out_cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                          (((uint32_t)(b1 & 0x3Fu)) << 6) |
                          (uint32_t)(b2 & 0x3Fu);
                return true;
            }
        }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 3u < len) {
            uint8_t b1 = s[i + 1u];
            uint8_t b2 = s[i + 2u];
            uint8_t b3 = s[i + 3u];
            bool ok_b1 = false;
            if (b0 == 0xF0u) {
                ok_b1 = (b1 >= 0x90u && b1 <= 0xBFu);
            } else if (b0 == 0xF4u) {
                ok_b1 = (b1 >= 0x80u && b1 <= 0x8Fu);
            } else {
                ok_b1 = ((b1 & 0xC0u) == 0x80u);
            }
            if (ok_b1 && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                *pos = i + 4u;
                *out_cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                          (((uint32_t)(b1 & 0x3Fu)) << 12) |
                          (((uint32_t)(b2 & 0x3Fu)) << 6) |
                          (uint32_t)(b3 & 0x3Fu);
                return true;
            }
        }
    }
    *pos = i + 1u;
    *out_cp = 0xFFFDu;
    return false;
}

static size_t q4_utf8_encode(uint32_t cp, uint8_t out[4]) {
    if (cp < 0x80u) {
        out[0] = (uint8_t)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (uint8_t)(0xF0u | (cp >> 18));
        out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    out[0] = 0xEFu;
    out[1] = 0xBFu;
    out[2] = 0xBDu;
    return 3u;
}

/* Arabic Tashkeel (U+064B..U+065F, U+0670) and Tatweel (U+0640) stripped inside words */
static bool q4_cp_is_arabic_strip(uint32_t cp) {
    return (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u || cp == 0x0640u;
}

static uint32_t q4_cp_normalize(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') {
        return cp + 32u;
    }
    if (cp == 0x0622u || cp == 0x0623u || cp == 0x0625u || cp == 0x0671u) {
        return 0x0627u; /* Alef forms -> ا */
    }
    if (cp == 0x0629u) {
        return 0x0647u; /* Ta-Marbuta ة -> ه */
    }
    if (cp == 0x0649u) {
        return 0x064Au; /* Alef-Maksura ى -> ي */
    }
    if (cp >= 0x0660u && cp <= 0x0669u) {
        return (uint32_t)'0' + (cp - 0x0660u); /* Arabic-Indic ٠-٩ -> 0-9 */
    }
    if (cp >= 0x06F0u && cp <= 0x06F9u) {
        return (uint32_t)'0' + (cp - 0x06F0u); /* Extended Arabic-Indic ۰-۹ -> 0-9 */
    }
    if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00DEu)) {
        return cp + 32u;
    }
    return cp;
}

static bool q4_cp_is_arabic_letter(uint32_t cp) {
    return (cp >= 0x0621u && cp <= 0x064Au) ||
           (cp >= 0x066Eu && cp <= 0x06D3u) ||
           (cp >= 0x06FAu && cp <= 0x06FFu) ||
           (cp >= 0x0750u && cp <= 0x077Fu) ||
           (cp >= 0x08A0u && cp <= 0x08FFu);
}

static bool q4_cp_is_word_char(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9')) {
        return true;
    }
    if (q4_cp_is_arabic_letter(cp)) {
        return true;
    }
    if ((cp >= 0x00C0u && cp <= 0x024Fu) ||
        (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0900u && cp <= 0x1FFFu) ||
        (cp >= 0x3040u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu)) {
        return true;
    }
    return false;
}

/* Light Arabic prefix stemmer (pure normalized codepoints, returns stem start offset or 0) */
static size_t q4_arabic_stem_offset(const uint32_t *w, size_t wlen) {
    if (wlen < 5u || !q4_cp_is_arabic_letter(w[0])) {
        return 0u;
    }
    /* 3-letter compound prefixes: وال / بال / فال / كال (len >= 6 -> stem >= 3) */
    if (wlen >= 6u && w[1] == 0x0627u && w[2] == 0x0644u &&
        (w[0] == 0x0648u || w[0] == 0x0628u || w[0] == 0x0641u || w[0] == 0x0643u)) {
        return 3u;
    }
    /* 2-letter prefixes: ال / لل (len >= 5 -> stem >= 3) */
    if ((w[0] == 0x0627u && w[1] == 0x0644u) ||
        (w[0] == 0x0644u && w[1] == 0x0644u)) {
        return 2u;
    }
    /* 1-letter proclitics: و / ب / ف / ل / ك (len >= 5 -> stem >= 4) */
    if (w[0] == 0x0648u || w[0] == 0x0628u || w[0] == 0x0641u ||
        w[0] == 0x0644u || w[0] == 0x0643u) {
        return 1u;
    }
    return 0u;
}

size_t q4_notes_normalize_utf8(const char *src, size_t src_len,
                               char *dst, size_t dst_cap) {
    if (!dst || dst_cap == 0u) {
        return 0u;
    }
    if (!src || src_len == 0u) {
        dst[0] = '\0';
        return 0u;
    }

    const uint8_t *in = (const uint8_t *)src;
    size_t pos = 0u;
    size_t out_len = 0u;
    size_t max_write = dst_cap - 1u;
    bool pending_space = false;
    bool wrote_any = false;

    while (pos < src_len) {
        uint32_t cp = 0u;
        bool valid = q4_utf8_decode(in, src_len, &pos, &cp);
        if (!valid) {
            if (wrote_any) {
                pending_space = true;
            }
            continue;
        }
        if (q4_cp_is_arabic_strip(cp)) {
            continue;
        }
        cp = q4_cp_normalize(cp);
        if (!q4_cp_is_word_char(cp)) {
            if (wrote_any) {
                pending_space = true;
            }
            continue;
        }
        uint8_t enc[4];
        size_t elen = q4_utf8_encode(cp, enc);
        size_t need = elen + (pending_space ? 1u : 0u);
        if (out_len + need > max_write) {
            break;
        }
        if (pending_space) {
            dst[out_len++] = ' ';
            pending_space = false;
        }
        memcpy(dst + out_len, enc, elen);
        out_len += elen;
        wrote_any = true;
    }
    dst[out_len] = '\0';
    return out_len;
}

/* =========================================================================
 * Feature Extraction Helpers (Deterministic, Zero Heap Allocation)
 * ========================================================================= */

static void q4_u64_set_add(uint64_t *arr, uint16_t *count, uint16_t cap, uint64_t val) {
    uint16_t n = *count;
    for (uint16_t i = 0u; i < n; i++) {
        if (arr[i] == val) {
            return;
        }
    }
    if (n < cap) {
        arr[n] = val;
        *count = (uint16_t)(n + 1u);
    }
}

static void q4_extract_field_features(const uint8_t *text,
                                      size_t len,
                                      bool is_subject,
                                      q4_idx_features_t *out) {
    uint32_t word[Q4_MAX_WORD_CP];
    size_t wlen = 0u;
    uint64_t prev_uni = 0u;
    bool has_prev = false;
    size_t pos = 0u;

    while (pos <= len) {
        uint32_t cp = 0u;
        bool is_end = (pos == len);
        bool is_word = false;

        if (!is_end) {
            bool valid = q4_utf8_decode(text, len, &pos, &cp);
            if (valid && q4_cp_is_arabic_strip(cp)) {
                continue;
            }
            if (valid) {
                cp = q4_cp_normalize(cp);
                is_word = q4_cp_is_word_char(cp);
            }
        }

        if (is_word) {
            if (wlen < Q4_MAX_WORD_CP) {
                word[wlen++] = cp;
            }
        } else if (wlen > 0u) {
            uint64_t h_uni = q4_hash64_cps(Q4_DOM_UNI, word, wlen);
            if (out->doc_len < Q4_SLOT_DOCLEN_MASK) {
                out->doc_len++;
            }
            if (is_subject && !out->has_subj_first_uni) {
                out->subj_first_uni = h_uni;
                out->has_subj_first_uni = true;
            }
            q4_u64_set_add(out->uni, &out->n_uni, Q4_MAX_IDX_UNI, h_uni);

            size_t stem_off = q4_arabic_stem_offset(word, wlen);
            if (stem_off > 0u && stem_off < wlen) {
                uint64_t h_stem = q4_hash64_cps(Q4_DOM_UNI, word + stem_off, wlen - stem_off);
                q4_u64_set_add(out->uni, &out->n_uni, Q4_MAX_IDX_UNI, h_stem);
            }

            if (has_prev) {
                uint64_t h_bi = q4_hash64_bigram(prev_uni, h_uni);
                q4_u64_set_add(out->bi, &out->n_bi, Q4_MAX_IDX_BI, h_bi);
            }
            prev_uni = h_uni;
            has_prev = true;

            if (wlen >= 3u) {
                for (size_t j = 0u; j + 2u < wlen; j++) {
                    uint64_t h_tri = q4_hash64_trigram(word[j], word[j + 1u], word[j + 2u]);
                    q4_u64_set_add(out->tri, &out->n_tri, Q4_MAX_IDX_TRI, h_tri);
                }
            }
            wlen = 0u;
        }
        if (is_end) {
            break;
        }
    }
}

static uint32_t q4_norm_subject_hash(const char *subj, size_t slen, size_t *out_norm_len) {
    char norm[512];
    size_t nlen = q4_notes_normalize_utf8(subj, slen, norm, sizeof(norm));
    if (out_norm_len) {
        *out_norm_len = nlen;
    }
    if (nlen == 0u) {
        return 0u;
    }
    uint64_t h = q4_hash64_bytes(Q4_DOM_SUBJ, norm, nlen);
    uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    return (h32 == 0u) ? 1u : h32;
}

static void q4_extract_index_features(const uint8_t *subj, size_t slen,
                                      const uint8_t *body, size_t blen,
                                      const uint8_t *tags, size_t tlen,
                                      q4_idx_features_t *out) {
    memset(out, 0, sizeof(*out));
    if (slen > 0u) {
        out->subj_hash = q4_norm_subject_hash((const char *)subj, slen, NULL);
        q4_extract_field_features(subj, slen, true, out);
    }
    if (tlen > 0u) {
        q4_extract_field_features(tags, tlen, false, out);
    }
    if (blen > 0u) {
        q4_extract_field_features(body, blen, false, out);
    }
}

/* =========================================================================
 * Paired 2-Hash Exact-Decrement DF Table
 * ========================================================================= */

static void q4_df_inc(q4_notes_mem_t *mem, uint64_t h) {
    uint32_t mask = mem->df_cap - 1u;
    uint32_t i0 = (uint32_t)h & mask;
    uint32_t i1 = (uint32_t)(h >> 32) & mask;
    if (mem->df_tab[0][i0] < 0xFFFFu) {
        mem->df_tab[0][i0]++;
    }
    if (mem->df_tab[1][i1] < 0xFFFFu) {
        mem->df_tab[1][i1]++;
    }
}

static void q4_df_dec(q4_notes_mem_t *mem, uint64_t h) {
    uint32_t mask = mem->df_cap - 1u;
    uint32_t i0 = (uint32_t)h & mask;
    uint32_t i1 = (uint32_t)(h >> 32) & mask;
    if (mem->df_tab[0][i0] > 0u) {
        mem->df_tab[0][i0]--;
    }
    if (mem->df_tab[1][i1] > 0u) {
        mem->df_tab[1][i1]--;
    }
}

static uint32_t q4_df_get(const q4_notes_mem_t *mem, uint64_t h) {
    uint32_t mask = mem->df_cap - 1u;
    uint32_t c0 = mem->df_tab[0][(uint32_t)h & mask];
    uint32_t c1 = mem->df_tab[1][(uint32_t)(h >> 32) & mask];
    uint32_t df = (c0 < c1) ? c0 : c1;
    if (df > mem->live_notes) {
        df = mem->live_notes;
    }
    return df;
}

static double q4_bm25_idf(uint32_t n_docs, uint32_t df) {
    if (n_docs == 0u) {
        return 0.0;
    }
    if (df > n_docs) {
        df = n_docs;
    }
    double num = (double)n_docs - (double)df + 0.5;
    double den = (double)df + 0.5;
    return log(1.0 + (num / den));
}

/* =========================================================================
 * Delta-Varint Block-Chained Inverted Index Pool
 * ========================================================================= */

static uint32_t q4_blk_next(const q4_post_blk_t *blk) {
    return blk->hdr & Q4_POST_NEXT_MASK;
}

static uint8_t q4_blk_used(const q4_post_blk_t *blk) {
    return (uint8_t)(blk->hdr >> Q4_POST_USED_SHIFT);
}

static void q4_blk_set(q4_post_blk_t *blk, uint32_t next, uint8_t used) {
    blk->hdr = (next & Q4_POST_NEXT_MASK) | ((uint32_t)used << Q4_POST_USED_SHIFT);
}

static int q4_post_alloc_blk(q4_notes_mem_t *mem, uint32_t *out_idx) {
    if (mem->post_free_head != Q4_POST_BLK_NONE && mem->post_free_head < mem->post_blks_used) {
        uint32_t idx = mem->post_free_head;
        mem->post_free_head = q4_blk_next(&mem->post_blks[idx]);
        q4_blk_set(&mem->post_blks[idx], Q4_POST_BLK_NONE, 0u);
        mem->post_blks_live++;
        *out_idx = idx;
        return Q4_NOTES_OK;
    }
    if (mem->post_blks_used >= Q4_POST_BLK_NONE) {
        return Q4_NOTES_ERR_NOMEM;
    }
    if (mem->post_blks_used == mem->post_blks_cap) {
        size_t new_cap = q4_grow_cap(mem->post_blks_cap, (size_t)mem->post_blks_used + 1u, 256u);
        if (new_cap > (size_t)Q4_POST_BLK_NONE) {
            new_cap = (size_t)Q4_POST_BLK_NONE;
        }
        if (new_cap <= mem->post_blks_cap) {
            return Q4_NOTES_ERR_NOMEM;
        }
        q4_post_blk_t *nb = (q4_post_blk_t *)realloc(mem->post_blks, new_cap * sizeof(q4_post_blk_t));
        if (!nb) {
            return Q4_NOTES_ERR_NOMEM;
        }
        mem->post_blks = nb;
        mem->post_blks_cap = (uint32_t)new_cap;
    }
    uint32_t idx = mem->post_blks_used++;
    q4_blk_set(&mem->post_blks[idx], Q4_POST_BLK_NONE, 0u);
    memset(mem->post_blks[idx].data, 0, Q4_POST_BLK_DATA);
    mem->post_blks_live++;
    *out_idx = idx;
    return Q4_NOTES_OK;
}

static void q4_post_free_chain(q4_notes_mem_t *mem, uint32_t head) {
    uint32_t cur = head;
    while (cur != Q4_POST_BLK_NONE && cur < mem->post_blks_used) {
        uint32_t nxt = q4_blk_next(&mem->post_blks[cur]);
        memset(mem->post_blks[cur].data, 0, Q4_POST_BLK_DATA);
        q4_blk_set(&mem->post_blks[cur], mem->post_free_head, 0u);
        mem->post_free_head = cur;
        if (mem->post_blks_live > 0u) {
            mem->post_blks_live--;
        }
        cur = nxt;
    }
}

static int q4_post_append_bytes(q4_notes_mem_t *mem,
                                q4_post_bucket_t *b,
                                const uint8_t *bytes,
                                size_t nbytes) {
    for (size_t i = 0u; i < nbytes; i++) {
        if (b->tail == Q4_POST_BLK_NONE || b->tail >= mem->post_blks_used ||
            q4_blk_used(&mem->post_blks[b->tail]) >= Q4_POST_BLK_DATA) {
            uint32_t nb = Q4_POST_BLK_NONE;
            int rc = q4_post_alloc_blk(mem, &nb);
            if (rc != Q4_NOTES_OK) {
                return rc;
            }
            if (b->head == Q4_POST_BLK_NONE || b->tail == Q4_POST_BLK_NONE ||
                b->tail >= mem->post_blks_used) {
                b->head = nb;
                b->tail = nb;
            } else {
                uint8_t prev_used = q4_blk_used(&mem->post_blks[b->tail]);
                q4_blk_set(&mem->post_blks[b->tail], nb, prev_used);
                b->tail = nb;
            }
        }
        if (b->tail >= mem->post_blks_used) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        q4_post_blk_t *tail = &mem->post_blks[b->tail];
        uint8_t used = q4_blk_used(tail);
        if (used >= Q4_POST_BLK_DATA) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        tail->data[used] = bytes[i];
        q4_blk_set(tail, q4_blk_next(tail), (uint8_t)(used + 1u));
    }
    return Q4_NOTES_OK;
}

static int q4_post_append_varint(q4_notes_mem_t *mem, q4_post_bucket_t *b, uint32_t val) {
    uint8_t enc[5];
    size_t n = 0u;
    while (val >= 0x80u) {
        enc[n++] = (uint8_t)((val & 0x7Fu) | 0x80u);
        val >>= 7;
    }
    enc[n++] = (uint8_t)val;
    return q4_post_append_bytes(mem, b, enc, n);
}

typedef struct q4_post_iter_s {
    const q4_post_blk_t *blks;
    uint32_t             n_blks;
    uint32_t             cur_blk;
    uint8_t              pos;
    uint32_t             prev_doc;
    bool                 started;
} q4_post_iter_t;

static void q4_post_iter_init(q4_post_iter_t *it,
                              const q4_notes_mem_t *mem,
                              const q4_post_bucket_t *b) {
    it->blks = mem->post_blks;
    it->n_blks = mem->post_blks_used;
    it->cur_blk = b->head;
    it->pos = 0u;
    it->prev_doc = 0u;
    it->started = false;
}

static bool q4_post_iter_next(q4_post_iter_t *it, uint32_t *out_doc) {
    uint32_t delta = 0u;
    unsigned shift = 0u;

    while (it->cur_blk != Q4_POST_BLK_NONE && it->cur_blk < it->n_blks) {
        const q4_post_blk_t *blk = &it->blks[it->cur_blk];
        uint8_t used = q4_blk_used(blk);
        if (used > Q4_POST_BLK_DATA) {
            used = Q4_POST_BLK_DATA;
        }
        while (it->pos < used) {
            uint8_t byte = blk->data[it->pos++];
            if (shift < 32u) {
                delta |= ((uint32_t)(byte & 0x7Fu)) << shift;
            }
            if ((byte & 0x80u) == 0u) {
                uint32_t doc = it->started ? (it->prev_doc + delta) : delta;
                it->prev_doc = doc;
                it->started = true;
                *out_doc = doc;
                return true;
            }
            shift += 7u;
        }
        it->cur_blk = q4_blk_next(blk);
        it->pos = 0u;
    }
    return false;
}

static int q4_post_decode_all(const q4_notes_mem_t *mem,
                              const q4_post_bucket_t *b,
                              uint32_t *stack_buf,
                              size_t stack_cap,
                              uint32_t **out_docs,
                              size_t *out_count) {
    uint32_t *docs = stack_buf;
    size_t cap = stack_cap;
    size_t count = 0u;

    q4_post_iter_t it;
    q4_post_iter_init(&it, mem, b);
    uint32_t doc = 0u;
    while (q4_post_iter_next(&it, &doc)) {
        if (count == cap) {
            size_t new_cap = cap * 2u;
            if (new_cap < 64u) {
                new_cap = 64u;
            }
            uint32_t *nd = NULL;
            if (docs == stack_buf) {
                nd = (uint32_t *)malloc(new_cap * sizeof(uint32_t));
                if (!nd) {
                    return Q4_NOTES_ERR_NOMEM;
                }
                memcpy(nd, stack_buf, count * sizeof(uint32_t));
            } else {
                nd = (uint32_t *)realloc(docs, new_cap * sizeof(uint32_t));
                if (!nd) {
                    free(docs);
                    return Q4_NOTES_ERR_NOMEM;
                }
            }
            docs = nd;
            cap = new_cap;
        }
        docs[count++] = doc;
    }
    *out_docs = docs;
    *out_count = count;
    return Q4_NOTES_OK;
}

static int q4_post_rewrite_sorted(q4_notes_mem_t *mem,
                                  q4_post_bucket_t *b,
                                  const uint32_t *docs,
                                  size_t count) {
    q4_post_bucket_t fresh;
    fresh.head = Q4_POST_BLK_NONE;
    fresh.tail = Q4_POST_BLK_NONE;
    fresh.last_doc = 0u;

    for (size_t i = 0u; i < count; i++) {
        uint32_t d = docs[i];
        uint32_t delta = (i == 0u) ? d : (d - docs[i - 1u]);
        int rc = q4_post_append_varint(mem, &fresh, delta);
        if (rc != Q4_NOTES_OK) {
            q4_post_free_chain(mem, fresh.head);
            return rc;
        }
        fresh.last_doc = d;
    }
    q4_post_free_chain(mem, b->head);
    *b = fresh;
    return Q4_NOTES_OK;
}

static int q4_post_bucket_add(q4_notes_mem_t *mem, q4_post_bucket_t *b, uint32_t doc_id) {
    if (b->head == Q4_POST_BLK_NONE) {
        int rc = q4_post_append_varint(mem, b, doc_id);
        if (rc == Q4_NOTES_OK) {
            b->last_doc = doc_id;
        }
        return rc;
    }
    if (doc_id == b->last_doc) {
        return Q4_NOTES_OK;
    }
    if (doc_id > b->last_doc) {
        uint32_t delta = doc_id - b->last_doc;
        int rc = q4_post_append_varint(mem, b, delta);
        if (rc == Q4_NOTES_OK) {
            b->last_doc = doc_id;
        }
        return rc;
    }

    /* Out-of-order insertion (reused slot_idx < last_doc): sorted rewrite */
    uint32_t stack_docs[256];
    uint32_t *docs = NULL;
    size_t count = 0u;
    int rc = q4_post_decode_all(mem, b, stack_docs, 256u, &docs, &count);
    if (rc != Q4_NOTES_OK) {
        return rc;
    }
    /* Binary search for doc_id */
    size_t lo = 0u;
    size_t hi = count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (docs[mid] < doc_id) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < count && docs[lo] == doc_id) {
        if (docs != stack_docs) {
            free(docs);
        }
        return Q4_NOTES_OK;
    }
    uint32_t stack_out[257];
    uint32_t *out_docs = stack_out;
    if (count + 1u > 257u) {
        out_docs = (uint32_t *)malloc((count + 1u) * sizeof(uint32_t));
        if (!out_docs) {
            if (docs != stack_docs) {
                free(docs);
            }
            return Q4_NOTES_ERR_NOMEM;
        }
    }
    if (lo > 0u) {
        memcpy(out_docs, docs, lo * sizeof(uint32_t));
    }
    out_docs[lo] = doc_id;
    if (lo < count) {
        memcpy(out_docs + lo + 1u, docs + lo, (count - lo) * sizeof(uint32_t));
    }
    rc = q4_post_rewrite_sorted(mem, b, out_docs, count + 1u);
    if (out_docs != stack_out) {
        free(out_docs);
    }
    if (docs != stack_docs) {
        free(docs);
    }
    return rc;
}

static int q4_post_bucket_remove(q4_notes_mem_t *mem, q4_post_bucket_t *b, uint32_t doc_id) {
    if (b->head == Q4_POST_BLK_NONE) {
        return Q4_NOTES_OK;
    }
    uint32_t stack_docs[256];
    uint32_t *docs = NULL;
    size_t count = 0u;
    int rc = q4_post_decode_all(mem, b, stack_docs, 256u, &docs, &count);
    if (rc != Q4_NOTES_OK) {
        return rc;
    }
    size_t write = 0u;
    bool removed = false;
    for (size_t i = 0u; i < count; i++) {
        if (docs[i] == doc_id) {
            removed = true;
            continue;
        }
        docs[write++] = docs[i];
    }
    if (removed) {
        rc = q4_post_rewrite_sorted(mem, b, docs, write);
    }
    if (docs != stack_docs) {
        free(docs);
    }
    return rc;
}

/* =========================================================================
 * ID -> Slot Open-Addressed Hash Map
 * ========================================================================= */

static int q4_idmap_rehash(q4_notes_mem_t *mem, uint32_t new_cap) {
    uint32_t *nmap = (uint32_t *)calloc(new_cap, sizeof(uint32_t));
    if (!nmap) {
        return Q4_NOTES_ERR_NOMEM;
    }
    uint32_t mask = new_cap - 1u;
    uint32_t used = 0u;
    for (uint32_t i = 0u; i < mem->slots_used; i++) {
        if ((mem->slots[i].doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        uint32_t idx = (uint32_t)q4_splitmix64(mem->slots[i].id) & mask;
        while (nmap[idx] != Q4_IDMAP_EMPTY) {
            idx = (idx + 1u) & mask;
        }
        nmap[idx] = i + 1u;
        used++;
    }
    free(mem->id_map);
    mem->id_map = nmap;
    mem->id_map_cap = new_cap;
    mem->id_map_used = used;
    return Q4_NOTES_OK;
}

static uint32_t q4_idmap_find(const q4_notes_mem_t *mem, uint64_t id) {
    if (mem->id_map_cap == 0u || id == 0u) {
        return Q4_SLOT_NONE;
    }
    uint32_t mask = mem->id_map_cap - 1u;
    uint32_t idx = (uint32_t)q4_splitmix64(id) & mask;
    for (uint32_t step = 0u; step < mem->id_map_cap; step++) {
        uint32_t entry = mem->id_map[idx];
        if (entry == Q4_IDMAP_EMPTY) {
            return Q4_SLOT_NONE;
        }
        if (entry != Q4_IDMAP_TOMB) {
            uint32_t slot_idx = entry - 1u;
            if (mem->slots[slot_idx].id == id &&
                (mem->slots[slot_idx].doc_len_flags & Q4_SLOT_FLAG_ALIVE) != 0u) {
                return slot_idx;
            }
        }
        idx = (idx + 1u) & mask;
    }
    return Q4_SLOT_NONE;
}

static int q4_idmap_insert(q4_notes_mem_t *mem, uint64_t id, uint32_t slot_idx) {
    if ((uint64_t)(mem->id_map_used + 1u) * 10u >= (uint64_t)mem->id_map_cap * 7u) {
        uint32_t new_cap = (mem->id_map_cap == 0u) ? 256u : mem->id_map_cap;
        while ((uint64_t)(mem->live_notes + 2u) * 10u >= (uint64_t)new_cap * 7u) {
            if (new_cap >= (1u << 28)) {
                return Q4_NOTES_ERR_NOMEM;
            }
            new_cap <<= 1;
        }
        int rc = q4_idmap_rehash(mem, new_cap);
        if (rc != Q4_NOTES_OK) {
            return rc;
        }
    }
    uint32_t mask = mem->id_map_cap - 1u;
    uint32_t idx = (uint32_t)q4_splitmix64(id) & mask;
    uint32_t first_tomb = Q4_SLOT_NONE;
    for (uint32_t step = 0u; step < mem->id_map_cap; step++) {
        uint32_t entry = mem->id_map[idx];
        if (entry == Q4_IDMAP_EMPTY) {
            if (first_tomb != Q4_SLOT_NONE) {
                mem->id_map[first_tomb] = slot_idx + 1u;
            } else {
                mem->id_map[idx] = slot_idx + 1u;
                mem->id_map_used++;
            }
            return Q4_NOTES_OK;
        }
        if (entry == Q4_IDMAP_TOMB) {
            if (first_tomb == Q4_SLOT_NONE) {
                first_tomb = idx;
            }
        } else if (mem->slots[entry - 1u].id == id) {
            mem->id_map[idx] = slot_idx + 1u;
            return Q4_NOTES_OK;
        }
        idx = (idx + 1u) & mask;
    }
    return Q4_NOTES_ERR_FULL;
}

static void q4_idmap_remove(q4_notes_mem_t *mem, uint64_t id) {
    if (mem->id_map_cap == 0u || id == 0u) {
        return;
    }
    uint32_t mask = mem->id_map_cap - 1u;
    uint32_t idx = (uint32_t)q4_splitmix64(id) & mask;
    for (uint32_t step = 0u; step < mem->id_map_cap; step++) {
        uint32_t entry = mem->id_map[idx];
        if (entry == Q4_IDMAP_EMPTY) {
            return;
        }
        if (entry != Q4_IDMAP_TOMB && mem->slots[entry - 1u].id == id) {
            mem->id_map[idx] = Q4_IDMAP_TOMB;
            return;
        }
        idx = (idx + 1u) & mask;
    }
}

/* =========================================================================
 * Index Add / Remove / Dynamic Scaling / Text Arena Compaction
 * ========================================================================= */

static int q4_index_add_features(q4_notes_mem_t *mem,
                                 uint32_t slot_idx,
                                 const q4_idx_features_t *f) {
    uint32_t uni_mask = mem->inv_uni_cap - 1u;
    uint32_t tri_mask = mem->inv_tri_cap - 1u;

    for (uint16_t i = 0u; i < f->n_uni; i++) {
        uint32_t b = (uint32_t)f->uni[i] & uni_mask;
        int rc = q4_post_bucket_add(mem, &mem->inv_uni[b], slot_idx);
        if (rc != Q4_NOTES_OK) {
            for (uint16_t k = 0u; k < i; k++) {
                (void)q4_post_bucket_remove(mem, &mem->inv_uni[(uint32_t)f->uni[k] & uni_mask], slot_idx);
            }
            return rc;
        }
    }
    for (uint16_t i = 0u; i < f->n_tri; i++) {
        uint32_t b = (uint32_t)f->tri[i] & tri_mask;
        int rc = q4_post_bucket_add(mem, &mem->inv_tri[b], slot_idx);
        if (rc != Q4_NOTES_OK) {
            for (uint16_t k = 0u; k < i; k++) {
                (void)q4_post_bucket_remove(mem, &mem->inv_tri[(uint32_t)f->tri[k] & tri_mask], slot_idx);
            }
            for (uint16_t k = 0u; k < f->n_uni; k++) {
                (void)q4_post_bucket_remove(mem, &mem->inv_uni[(uint32_t)f->uni[k] & uni_mask], slot_idx);
            }
            return rc;
        }
    }

    for (uint16_t i = 0u; i < f->n_uni; i++) {
        q4_df_inc(mem, f->uni[i]);
    }
    for (uint16_t i = 0u; i < f->n_bi; i++) {
        q4_df_inc(mem, f->bi[i]);
    }
    for (uint16_t i = 0u; i < f->n_tri; i++) {
        q4_df_inc(mem, f->tri[i]);
    }
    return Q4_NOTES_OK;
}

static void q4_slot_slices(const q4_notes_mem_t *mem,
                           const q4_note_slot_t *s,
                           const uint8_t **out_subj,
                           const uint8_t **out_body,
                           const uint8_t **out_tags) {
    size_t total = (size_t)s->subj_len + (size_t)s->body_len + (size_t)s->tags_len;
    if (!mem->text_buf || total == 0u) {
        *out_subj = NULL;
        *out_body = NULL;
        *out_tags = NULL;
        return;
    }
    const uint8_t *base = mem->text_buf + s->text_off;
    *out_subj = (s->subj_len > 0u) ? base : NULL;
    *out_body = (s->body_len > 0u) ? (base + s->subj_len) : NULL;
    *out_tags = (s->tags_len > 0u) ? (base + s->subj_len + s->body_len) : NULL;
}

static void q4_index_remove_slot(q4_notes_mem_t *mem, uint32_t slot_idx) {
    const q4_note_slot_t *s = &mem->slots[slot_idx];
    const uint8_t *subj = NULL;
    const uint8_t *body = NULL;
    const uint8_t *tags = NULL;
    q4_slot_slices(mem, s, &subj, &body, &tags);

    q4_idx_features_t f;
    q4_extract_index_features(subj, s->subj_len, body, s->body_len, tags, s->tags_len, &f);

    uint32_t uni_mask = mem->inv_uni_cap - 1u;
    uint32_t tri_mask = mem->inv_tri_cap - 1u;

    for (uint16_t i = 0u; i < f.n_uni; i++) {
        (void)q4_post_bucket_remove(mem, &mem->inv_uni[(uint32_t)f.uni[i] & uni_mask], slot_idx);
        q4_df_dec(mem, f.uni[i]);
    }
    for (uint16_t i = 0u; i < f.n_bi; i++) {
        q4_df_dec(mem, f.bi[i]);
    }
    for (uint16_t i = 0u; i < f.n_tri; i++) {
        (void)q4_post_bucket_remove(mem, &mem->inv_tri[(uint32_t)f.tri[i] & tri_mask], slot_idx);
        q4_df_dec(mem, f.tri[i]);
    }
}

static int q4_rebuild_index(q4_notes_mem_t *mem,
                            uint32_t new_uni_cap,
                            uint32_t new_tri_cap,
                            uint32_t new_df_cap) {
    q4_post_bucket_t *n_uni = (q4_post_bucket_t *)malloc(new_uni_cap * sizeof(q4_post_bucket_t));
    q4_post_bucket_t *n_tri = (q4_post_bucket_t *)malloc(new_tri_cap * sizeof(q4_post_bucket_t));
    uint16_t *n_df0 = (uint16_t *)calloc(new_df_cap, sizeof(uint16_t));
    uint16_t *n_df1 = (uint16_t *)calloc(new_df_cap, sizeof(uint16_t));
    if (!n_uni || !n_tri || !n_df0 || !n_df1) {
        free(n_uni);
        free(n_tri);
        free(n_df0);
        free(n_df1);
        return Q4_NOTES_ERR_NOMEM;
    }
    for (uint32_t i = 0u; i < new_uni_cap; i++) {
        n_uni[i].head = Q4_POST_BLK_NONE;
        n_uni[i].tail = Q4_POST_BLK_NONE;
        n_uni[i].last_doc = 0u;
    }
    for (uint32_t i = 0u; i < new_tri_cap; i++) {
        n_tri[i].head = Q4_POST_BLK_NONE;
        n_tri[i].tail = Q4_POST_BLK_NONE;
        n_tri[i].last_doc = 0u;
    }

    q4_post_bucket_t *old_uni = mem->inv_uni;
    q4_post_bucket_t *old_tri = mem->inv_tri;
    uint32_t old_uni_cap = mem->inv_uni_cap;
    uint32_t old_tri_cap = mem->inv_tri_cap;
    uint16_t *old_df0 = mem->df_tab[0];
    uint16_t *old_df1 = mem->df_tab[1];
    uint32_t old_df_cap = mem->df_cap;
    q4_post_blk_t *old_blks = mem->post_blks;
    uint32_t old_blks_used = mem->post_blks_used;
    uint32_t old_blks_cap = mem->post_blks_cap;
    uint32_t old_blks_live = mem->post_blks_live;
    uint32_t old_free_head = mem->post_free_head;

    mem->inv_uni = n_uni;
    mem->inv_uni_cap = new_uni_cap;
    mem->inv_tri = n_tri;
    mem->inv_tri_cap = new_tri_cap;
    mem->df_tab[0] = n_df0;
    mem->df_tab[1] = n_df1;
    mem->df_cap = new_df_cap;
    mem->post_blks = NULL;
    mem->post_blks_used = 0u;
    mem->post_blks_cap = 0u;
    mem->post_blks_live = 0u;
    mem->post_free_head = Q4_POST_BLK_NONE;

    for (uint32_t i = 0u; i < mem->slots_used; i++) {
        const q4_note_slot_t *s = &mem->slots[i];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        const uint8_t *subj = NULL;
        const uint8_t *body = NULL;
        const uint8_t *tags = NULL;
        q4_slot_slices(mem, s, &subj, &body, &tags);
        q4_idx_features_t f;
        q4_extract_index_features(subj, s->subj_len,
                                  body, s->body_len,
                                  tags, s->tags_len,
                                  &f);
        int rc = q4_index_add_features(mem, i, &f);
        if (rc != Q4_NOTES_OK) {
            free(mem->post_blks);
            free(n_uni);
            free(n_tri);
            free(n_df0);
            free(n_df1);
            mem->inv_uni = old_uni;
            mem->inv_uni_cap = old_uni_cap;
            mem->inv_tri = old_tri;
            mem->inv_tri_cap = old_tri_cap;
            mem->df_tab[0] = old_df0;
            mem->df_tab[1] = old_df1;
            mem->df_cap = old_df_cap;
            mem->post_blks = old_blks;
            mem->post_blks_used = old_blks_used;
            mem->post_blks_cap = old_blks_cap;
            mem->post_blks_live = old_blks_live;
            mem->post_free_head = old_free_head;
            return rc;
        }
    }

    free(old_blks);
    free(old_uni);
    free(old_tri);
    free(old_df0);
    free(old_df1);
    return Q4_NOTES_OK;
}

static int q4_compact_text_arena(q4_notes_mem_t *mem) {
    size_t live_bytes = 0u;
    for (uint32_t i = 0u; i < mem->slots_used; i++) {
        const q4_note_slot_t *s = &mem->slots[i];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) != 0u) {
            live_bytes += (size_t)s->subj_len + (size_t)s->body_len + (size_t)s->tags_len;
        }
    }
    if (live_bytes == 0u) {
        for (uint32_t i = 0u; i < mem->slots_used; i++) {
            if ((mem->slots[i].doc_len_flags & Q4_SLOT_FLAG_ALIVE) != 0u) {
                mem->slots[i].text_off = 0u;
            }
        }
        if (mem->text_buf) {
            q4_secure_zero(mem->text_buf, mem->text_cap);
            free(mem->text_buf);
            mem->text_buf = NULL;
        }
        mem->text_used = 0u;
        mem->text_cap = 0u;
        mem->dead_text_bytes = 0u;
        return Q4_NOTES_OK;
    }

    uint8_t *nbuf = (uint8_t *)malloc(live_bytes);
    if (!nbuf) {
        return Q4_NOTES_ERR_NOMEM;
    }
    size_t off = 0u;
    for (uint32_t i = 0u; i < mem->slots_used; i++) {
        q4_note_slot_t *s = &mem->slots[i];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        size_t total = (size_t)s->subj_len + (size_t)s->body_len + (size_t)s->tags_len;
        if (total > 0u) {
            memcpy(nbuf + off, mem->text_buf + s->text_off, total);
            s->text_off = (uint32_t)off;
            off += total;
        } else {
            s->text_off = 0u;
        }
    }
    if (mem->text_buf) {
        q4_secure_zero(mem->text_buf, mem->text_cap);
        free(mem->text_buf);
    }
    mem->text_buf = nbuf;
    mem->text_used = off;
    mem->text_cap = live_bytes;
    mem->dead_text_bytes = 0u;
    return Q4_NOTES_OK;
}

static int q4_arena_append(q4_notes_mem_t *mem,
                           const char *subj, size_t slen,
                           const char *body, size_t blen,
                           const char *tags, size_t tlen,
                           uint32_t *out_off) {
    size_t total = slen + blen + tlen;
    if (total == 0u) {
        *out_off = 0u;
        return Q4_NOTES_OK;
    }
    if (mem->dead_text_bytes > 65536u && mem->dead_text_bytes * 2u >= mem->text_used) {
        (void)q4_compact_text_arena(mem);
    }
    if (mem->text_used > (size_t)UINT32_MAX - total) {
        return Q4_NOTES_ERR_NOMEM;
    }
    if (mem->text_used + total > mem->text_cap) {
        size_t new_cap = q4_grow_cap(mem->text_cap, mem->text_used + total, 1024u);
        uint8_t *nbuf = (uint8_t *)malloc(new_cap);
        if (!nbuf) {
            return Q4_NOTES_ERR_NOMEM;
        }
        if (mem->text_buf && mem->text_used > 0u) {
            memcpy(nbuf, mem->text_buf, mem->text_used);
        }
        if (mem->text_buf) {
            q4_secure_zero(mem->text_buf, mem->text_cap);
            free(mem->text_buf);
        }
        mem->text_buf = nbuf;
        mem->text_cap = new_cap;
    }
    uint32_t off = (uint32_t)mem->text_used;
    uint8_t *dst = mem->text_buf + off;
    if (slen > 0u) {
        memcpy(dst, subj, slen);
        dst += slen;
    }
    if (blen > 0u) {
        memcpy(dst, body, blen);
        dst += blen;
    }
    if (tlen > 0u) {
        memcpy(dst, tags, tlen);
    }
    mem->text_used += total;
    *out_off = off;
    return Q4_NOTES_OK;
}

/* Find an existing live slot with identical normalized subject (for put upsert) */
static uint32_t q4_find_by_norm_subject(const q4_notes_mem_t *mem,
                                        const char *subj,
                                        size_t slen,
                                        const q4_idx_features_t *f) {
    if (slen == 0u || f->subj_hash == 0u || !f->has_subj_first_uni) {
        return Q4_SLOT_NONE;
    }
    char target_norm[512];
    size_t target_len = q4_notes_normalize_utf8(subj, slen, target_norm, sizeof(target_norm));
    if (target_len == 0u) {
        return Q4_SLOT_NONE;
    }
    uint32_t b_idx = (uint32_t)f->subj_first_uni & (mem->inv_uni_cap - 1u);
    q4_post_iter_t it;
    q4_post_iter_init(&it, mem, &mem->inv_uni[b_idx]);
    uint32_t slot_idx = 0u;
    while (q4_post_iter_next(&it, &slot_idx)) {
        if (slot_idx >= mem->slots_used) {
            continue;
        }
        const q4_note_slot_t *s = &mem->slots[slot_idx];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        if (s->subject_hash != f->subj_hash || s->subj_len == 0u || !mem->text_buf) {
            continue;
        }
        char cand_norm[512];
        size_t clen = q4_notes_normalize_utf8((const char *)(mem->text_buf + s->text_off),
                                              s->subj_len, cand_norm, sizeof(cand_norm));
        if (clen == target_len && memcmp(cand_norm, target_norm, target_len) == 0) {
            return slot_idx;
        }
    }
    return Q4_SLOT_NONE;
}

/* =========================================================================
 * Durable Binary Journal I/O, Replay & Atomic Compaction
 * ========================================================================= */

static int q4_write_all(int fd, const uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t n = write(fd, buf + done, len - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Q4_NOTES_ERR_IO;
        }
        if (n == 0) {
            return Q4_NOTES_ERR_IO;
        }
        done += (size_t)n;
    }
    return Q4_NOTES_OK;
}

static int q4_pread_all(int fd, uint8_t *buf, size_t len) {
    size_t done = 0u;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, (off_t)done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return Q4_NOTES_ERR_IO;
        }
        if (n == 0) {
            return Q4_NOTES_ERR_IO;
        }
        done += (size_t)n;
    }
    return Q4_NOTES_OK;
}

static void q4_build_file_hdr(uint8_t hdr[Q4_FILE_HDR_BYTES]) {
    hdr[0] = (uint8_t)Q4_NOTES_JOURNAL_MAGIC_0;
    hdr[1] = (uint8_t)Q4_NOTES_JOURNAL_MAGIC_1;
    hdr[2] = (uint8_t)Q4_NOTES_JOURNAL_MAGIC_2;
    hdr[3] = (uint8_t)Q4_NOTES_JOURNAL_MAGIC_3;
    q4_wr16_le(hdr + 4, (uint16_t)Q4_NOTES_JOURNAL_VERSION);
    q4_wr16_le(hdr + 6, 0u);
    q4_wr32_le(hdr + 8, 0u);
    uint32_t crc = q4_crc32_ieee(hdr, 12u);
    q4_wr32_le(hdr + 12, crc);
}

static int q4_journal_write_record_fd(int fd,
                                      uint8_t op,
                                      uint64_t id,
                                      uint32_t rev_seq,
                                      uint32_t updated_sec,
                                      const char *subj, uint16_t slen,
                                      const char *body, uint16_t blen,
                                      const char *tags, uint16_t tlen,
                                      size_t *out_written) {
    size_t payload = (size_t)slen + (size_t)blen + (size_t)tlen;
    size_t total = Q4_REC_HDR_BYTES + payload + Q4_REC_CRC_BYTES;
    uint8_t stack_buf[512];
    uint8_t *buf = stack_buf;
    if (total > sizeof(stack_buf)) {
        buf = (uint8_t *)malloc(total);
        if (!buf) {
            return Q4_NOTES_ERR_NOMEM;
        }
    }
    q4_wr32_le(buf + 0, Q4_REC_MAGIC_LE);
    buf[4] = op;
    buf[5] = 0u;
    q4_wr16_le(buf + 6, slen);
    q4_wr16_le(buf + 8, blen);
    q4_wr16_le(buf + 10, tlen);
    q4_wr64_le(buf + 12, id);
    q4_wr32_le(buf + 20, rev_seq);
    q4_wr32_le(buf + 24, updated_sec);

    uint8_t *p = buf + Q4_REC_HDR_BYTES;
    if (slen > 0u && subj) {
        memcpy(p, subj, slen);
        p += slen;
    }
    if (blen > 0u && body) {
        memcpy(p, body, blen);
        p += blen;
    }
    if (tlen > 0u && tags) {
        memcpy(p, tags, tlen);
        p += tlen;
    }
    uint32_t crc = q4_crc32_ieee(buf, Q4_REC_HDR_BYTES + payload);
    q4_wr32_le(p, crc);

    int rc = q4_write_all(fd, buf, total);
    q4_secure_zero(buf, total);
    if (buf != stack_buf) {
        free(buf);
    }
    if (rc == Q4_NOTES_OK && out_written) {
        *out_written = total;
    }
    return rc;
}

static void q4_fsync_parent_dir(const char *path) {
    if (!path || path[0] == '\0') {
        return;
    }
    const char *slash = strrchr(path, '/');
    char dir_buf[1024];
    const char *dir_path = ".";
    if (slash) {
        size_t dlen = (size_t)(slash - path);
        if (dlen == 0u) {
            dir_path = "/";
        } else if (dlen < sizeof(dir_buf)) {
            memcpy(dir_buf, path, dlen);
            dir_buf[dlen] = '\0';
            dir_path = dir_buf;
        }
    }
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void)fsync(dfd);
        (void)close(dfd);
    }
}

static int q4_compact_journal_locked(q4_notes_mem_t *mem) {
    if (!mem->journal_path || mem->journal_path[0] == '\0') {
        return Q4_NOTES_OK;
    }
    size_t plen = strlen(mem->journal_path);
    size_t tmp_cap = plen + 64u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) {
        return Q4_NOTES_ERR_NOMEM;
    }
    mem->compact_seq++;
    int n = snprintf(tmp_path, tmp_cap, "%s.tmp.%lu.%u",
                     mem->journal_path,
                     (unsigned long)getpid(),
                     mem->compact_seq);
    if (n <= 0 || (size_t)n >= tmp_cap) {
        free(tmp_path);
        return Q4_NOTES_ERR_INVAL;
    }

    int tfd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                   (mode_t)0600);
    if (tfd < 0) {
        free(tmp_path);
        return Q4_NOTES_ERR_IO;
    }
    (void)fchmod(tfd, (mode_t)0600);

    uint8_t hdr[Q4_FILE_HDR_BYTES];
    q4_build_file_hdr(hdr);
    int rc = q4_write_all(tfd, hdr, Q4_FILE_HDR_BYTES);
    uint64_t new_size = Q4_FILE_HDR_BYTES;

    for (uint32_t i = 0u; rc == Q4_NOTES_OK && i < mem->slots_used; i++) {
        const q4_note_slot_t *s = &mem->slots[i];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        const uint8_t *subj = NULL;
        const uint8_t *body = NULL;
        const uint8_t *tags = NULL;
        q4_slot_slices(mem, s, &subj, &body, &tags);
        size_t written = 0u;
        rc = q4_journal_write_record_fd(tfd, Q4_OP_PUT, s->id, s->rev_seq, s->updated_sec,
                                        (const char *)subj, s->subj_len,
                                        (const char *)body, s->body_len,
                                        (const char *)tags, s->tags_len,
                                        &written);
        if (rc == Q4_NOTES_OK) {
            new_size += (uint64_t)written;
        }
    }

    if (rc == Q4_NOTES_OK && fsync(tfd) != 0) {
        rc = Q4_NOTES_ERR_IO;
    }
    if (close(tfd) != 0 && rc == Q4_NOTES_OK) {
        rc = Q4_NOTES_ERR_IO;
    }
    if (rc != Q4_NOTES_OK) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return rc;
    }

    if (rename(tmp_path, mem->journal_path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return Q4_NOTES_ERR_IO;
    }
    free(tmp_path);
    q4_fsync_parent_dir(mem->journal_path);

    int new_fd = open(mem->journal_path, O_RDWR | O_NOFOLLOW | O_CLOEXEC);
    if (new_fd < 0) {
        return Q4_NOTES_ERR_IO;
    }
    if (lseek(new_fd, 0, SEEK_END) < 0) {
        (void)close(new_fd);
        return Q4_NOTES_ERR_IO;
    }
    if (mem->journal_fd >= 0) {
        (void)close(mem->journal_fd);
    }
    mem->journal_fd = new_fd;
    mem->journal_size = new_size;
    mem->dead_ops_since_compact = 0u;
    return Q4_NOTES_OK;
}

/* =========================================================================
 * Core Mutation Logic (Caller Holds Write Lock or Initializing)
 * ========================================================================= */

static int q4_apply_put_internal(q4_notes_mem_t *mem,
                                 uint64_t explicit_id,
                                 uint32_t explicit_rev,
                                 uint32_t explicit_sec,
                                 const char *subj, size_t slen,
                                 const char *body, size_t blen,
                                 const char *tags, size_t tlen,
                                 bool allow_upsert,
                                 bool write_journal,
                                 uint64_t *out_id) {
    if (slen > UINT16_MAX || blen > UINT16_MAX || tlen > UINT16_MAX) {
        return Q4_NOTES_ERR_TOO_LARGE;
    }
    size_t total = slen + blen + tlen;
    if (total > (size_t)mem->opts.max_note_bytes) {
        return Q4_NOTES_ERR_TOO_LARGE;
    }

    q4_idx_features_t f;
    q4_extract_index_features((const uint8_t *)subj, slen,
                              (const uint8_t *)body, blen,
                              (const uint8_t *)tags, tlen,
                              &f);

    uint32_t existing_slot = Q4_SLOT_NONE;
    if (explicit_id != 0u) {
        existing_slot = q4_idmap_find(mem, explicit_id);
    } else if (allow_upsert && !mem->opts.allow_duplicate_subjects && slen > 0u) {
        existing_slot = q4_find_by_norm_subject(mem, subj, slen, &f);
    }

    /* Update existing live note in-place */
    if (existing_slot != Q4_SLOT_NONE) {
        uint32_t new_off = 0u;
        int rc = q4_arena_append(mem, subj, slen, body, blen, tags, tlen, &new_off);
        if (rc != Q4_NOTES_OK) {
            return rc;
        }
        q4_note_slot_t *s = &mem->slots[existing_slot];
        uint32_t old_off = s->text_off;
        size_t old_total = (size_t)s->subj_len + (size_t)s->body_len + (size_t)s->tags_len;
        uint16_t old_doclen = (uint16_t)(s->doc_len_flags & Q4_SLOT_DOCLEN_MASK);

        q4_index_remove_slot(mem, existing_slot);
        if (old_total > 0u) {
            q4_secure_zero(mem->text_buf + old_off, old_total);
            mem->dead_text_bytes += old_total;
        }
        mem->total_doc_len -= (uint64_t)old_doclen;

        uint32_t next_rev = q4_next_rev(mem->rev_seq, explicit_rev);
        uint32_t next_sec = (explicit_sec != 0u) ? explicit_sec : q4_now_sec();

        s->rev_seq = next_rev;
        s->updated_sec = next_sec;
        s->subject_hash = f.subj_hash;
        s->text_off = new_off;
        s->subj_len = (uint16_t)slen;
        s->body_len = (uint16_t)blen;
        s->tags_len = (uint16_t)tlen;
        s->doc_len_flags = (uint16_t)(Q4_SLOT_FLAG_ALIVE | (f.doc_len & Q4_SLOT_DOCLEN_MASK));
        mem->total_doc_len += (uint64_t)f.doc_len;
        if (next_rev > mem->rev_seq) {
            mem->rev_seq = next_rev;
        }

        rc = q4_index_add_features(mem, existing_slot, &f);
        if (rc != Q4_NOTES_OK) {
            return rc;
        }
        mem->dead_ops_since_compact++;

        if (write_journal && mem->journal_fd >= 0) {
            size_t written = 0u;
            rc = q4_journal_write_record_fd(mem->journal_fd, Q4_OP_EDIT, s->id,
                                            s->rev_seq, s->updated_sec,
                                            subj, (uint16_t)slen,
                                            body, (uint16_t)blen,
                                            tags, (uint16_t)tlen,
                                            &written);
            if (rc != Q4_NOTES_OK) {
                return rc;
            }
            mem->journal_size += (uint64_t)written;
            if (mem->opts.sync_on_write && fsync(mem->journal_fd) != 0) {
                return Q4_NOTES_ERR_IO;
            }
            if (mem->opts.auto_compact_dead > 0u &&
                mem->dead_ops_since_compact >= mem->opts.auto_compact_dead) {
                (void)q4_compact_text_arena(mem);
                rc = q4_compact_journal_locked(mem);
                if (rc != Q4_NOTES_OK) {
                    return rc;
                }
            }
        }
        if (out_id) {
            *out_id = s->id;
        }
        return Q4_NOTES_OK;
    }

    /* Insert brand new note */
    if (mem->live_notes >= mem->opts.max_notes) {
        return Q4_NOTES_ERR_FULL;
    }

    uint32_t slot_idx = Q4_SLOT_NONE;
    bool reused = false;
    if (mem->free_slot_head != Q4_SLOT_NONE) {
        slot_idx = mem->free_slot_head;
        reused = true;
    } else {
        if (mem->slots_used == mem->slots_cap) {
            size_t new_cap = q4_grow_cap(mem->slots_cap, (size_t)mem->slots_used + 1u, 64u);
            if (new_cap > (size_t)mem->opts.max_notes) {
                new_cap = (size_t)mem->opts.max_notes;
            }
            if (new_cap <= mem->slots_cap) {
                return Q4_NOTES_ERR_FULL;
            }
            q4_note_slot_t *ns = (q4_note_slot_t *)realloc(mem->slots, new_cap * sizeof(q4_note_slot_t));
            if (!ns) {
                return Q4_NOTES_ERR_NOMEM;
            }
            mem->slots = ns;
            mem->slots_cap = (uint32_t)new_cap;
        }
        slot_idx = mem->slots_used;
    }

    uint32_t text_off = 0u;
    int rc = q4_arena_append(mem, subj, slen, body, blen, tags, tlen, &text_off);
    if (rc != Q4_NOTES_OK) {
        return rc;
    }

    uint64_t new_id = (explicit_id != 0u) ? explicit_id : mem->next_id;
    uint32_t next_rev = q4_next_rev(mem->rev_seq, explicit_rev);
    uint32_t next_sec = (explicit_sec != 0u) ? explicit_sec : q4_now_sec();

    uint32_t saved_free_next = reused ? mem->slots[slot_idx].text_off : Q4_SLOT_NONE;

    q4_note_slot_t *s = &mem->slots[slot_idx];
    s->id = new_id;
    s->rev_seq = next_rev;
    s->updated_sec = next_sec;
    s->subject_hash = f.subj_hash;
    s->text_off = text_off;
    s->subj_len = (uint16_t)slen;
    s->body_len = (uint16_t)blen;
    s->tags_len = (uint16_t)tlen;
    s->doc_len_flags = (uint16_t)(Q4_SLOT_FLAG_ALIVE | (f.doc_len & Q4_SLOT_DOCLEN_MASK));

    rc = q4_idmap_insert(mem, new_id, slot_idx);
    if (rc != Q4_NOTES_OK) {
        if (total > 0u) {
            q4_secure_zero(mem->text_buf + text_off, total);
            mem->dead_text_bytes += total;
        }
        s->doc_len_flags = 0u;
        s->text_off = saved_free_next;
        return rc;
    }

    rc = q4_index_add_features(mem, slot_idx, &f);
    if (rc != Q4_NOTES_OK) {
        q4_idmap_remove(mem, new_id);
        if (total > 0u) {
            q4_secure_zero(mem->text_buf + text_off, total);
            mem->dead_text_bytes += total;
        }
        s->doc_len_flags = 0u;
        s->text_off = saved_free_next;
        return rc;
    }

    if (reused) {
        mem->free_slot_head = saved_free_next;
    } else {
        mem->slots_used++;
    }
    mem->live_notes++;
    mem->total_doc_len += (uint64_t)f.doc_len;
    if (new_id >= mem->next_id && new_id < UINT64_MAX) {
        mem->next_id = new_id + 1u;
    }
    if (next_rev > mem->rev_seq) {
        mem->rev_seq = next_rev;
    }

    /* Scale index buckets once when crossing 2,500 notes for fast 10K queries */
    if (mem->live_notes > Q4_SCALE_THRESHOLD && mem->inv_uni_cap < Q4_LARGE_INV_UNI_CAP) {
        (void)q4_rebuild_index(mem, Q4_LARGE_INV_UNI_CAP, Q4_LARGE_INV_TRI_CAP, Q4_LARGE_DF_CAP);
    }

    if (write_journal && mem->journal_fd >= 0) {
        size_t written = 0u;
        rc = q4_journal_write_record_fd(mem->journal_fd, Q4_OP_PUT, new_id,
                                        next_rev, next_sec,
                                        subj, (uint16_t)slen,
                                        body, (uint16_t)blen,
                                        tags, (uint16_t)tlen,
                                        &written);
        if (rc != Q4_NOTES_OK) {
            return rc;
        }
        mem->journal_size += (uint64_t)written;
        if (mem->opts.sync_on_write && fsync(mem->journal_fd) != 0) {
            return Q4_NOTES_ERR_IO;
        }
    }

    if (out_id) {
        *out_id = new_id;
    }
    return Q4_NOTES_OK;
}

static int q4_apply_erase_internal(q4_notes_mem_t *mem,
                                   uint64_t id,
                                   uint32_t explicit_rev,
                                   uint32_t explicit_sec,
                                   bool write_journal) {
    uint32_t slot_idx = q4_idmap_find(mem, id);
    if (slot_idx == Q4_SLOT_NONE) {
        return Q4_NOTES_ERR_NOT_FOUND;
    }

    q4_note_slot_t *s = &mem->slots[slot_idx];
    size_t total = (size_t)s->subj_len + (size_t)s->body_len + (size_t)s->tags_len;
    uint16_t doclen = (uint16_t)(s->doc_len_flags & Q4_SLOT_DOCLEN_MASK);

    /* 1. Remove from live inverted index & decrement exact DF counts */
    q4_index_remove_slot(mem, slot_idx);

    /* 2. Remove from ID map */
    q4_idmap_remove(mem, id);

    /* 3. Volatile-zero overwrite in-memory note bytes & slot metadata */
    if (total > 0u) {
        q4_secure_zero(mem->text_buf + s->text_off, total);
        mem->dead_text_bytes += total;
    }
    q4_secure_zero(s, sizeof(*s));
    s->text_off = mem->free_slot_head;
    mem->free_slot_head = slot_idx;

    mem->live_notes--;
    mem->total_doc_len -= (uint64_t)doclen;
    uint32_t next_rev = q4_next_rev(mem->rev_seq, explicit_rev);
    uint32_t next_sec = (explicit_sec != 0u) ? explicit_sec : q4_now_sec();
    if (next_rev > mem->rev_seq) {
        mem->rev_seq = next_rev;
    }
    mem->dead_ops_since_compact++;

    /* 4. Persist ERASE or perform immediate atomic scrubbing compaction */
    if (write_journal && mem->journal_fd >= 0) {
        bool do_compact = mem->opts.compact_on_erase ||
                          (mem->opts.auto_compact_dead > 0u &&
                           mem->dead_ops_since_compact >= mem->opts.auto_compact_dead);
        if (do_compact) {
            int rc = q4_compact_text_arena(mem);
            if (rc != Q4_NOTES_OK) {
                return rc;
            }
            return q4_compact_journal_locked(mem);
        }
        size_t written = 0u;
        int rc = q4_journal_write_record_fd(mem->journal_fd, Q4_OP_ERASE, id,
                                            next_rev, next_sec,
                                            NULL, 0u, NULL, 0u, NULL, 0u,
                                            &written);
        if (rc != Q4_NOTES_OK) {
            return rc;
        }
        mem->journal_size += (uint64_t)written;
        if (mem->opts.sync_on_write && fsync(mem->journal_fd) != 0) {
            return Q4_NOTES_ERR_IO;
        }
    }
    return Q4_NOTES_OK;
}

/* =========================================================================
 * Crash-Safe Binary Journal Replay (Fail-Closed + Torn-Tail Recovery)
 * ========================================================================= */

static bool q4_is_torn_magic_prefix(const uint8_t *p, size_t rem) {
    static const uint8_t k_rec_magic[4] = { 'Q', '4', 'N', 'R' };
    bool all_zero = true;
    for (size_t i = 0u; i < rem; i++) {
        if (p[i] != 0u) {
            all_zero = false;
            break;
        }
    }
    if (all_zero) {
        return true;
    }
    size_t n = (rem < 4u) ? rem : 4u;
    return memcmp(p, k_rec_magic, n) == 0;
}

static int q4_replay_internal(q4_notes_mem_t *mem,
                              const uint8_t *data,
                              size_t len,
                              bool allow_torn_tail,
                              size_t *out_valid_end,
                              uint32_t *out_trimmed) {
    *out_valid_end = 0u;
    *out_trimmed = 0u;

    if (len < Q4_FILE_HDR_BYTES) {
        return Q4_NOTES_ERR_CORRUPT;
    }
    if (q4_rd32_le(data + 0) != Q4_FILE_MAGIC_LE) {
        return Q4_NOTES_ERR_CORRUPT;
    }
    uint16_t version = q4_rd16_le(data + 4);
    uint16_t flags = q4_rd16_le(data + 6);
    uint32_t reserved = q4_rd32_le(data + 8);
    uint32_t hdr_crc = q4_rd32_le(data + 12);
    if (version != Q4_NOTES_JOURNAL_VERSION || flags != 0u || reserved != 0u) {
        return Q4_NOTES_ERR_CORRUPT;
    }
    if (hdr_crc != q4_crc32_ieee(data, 12u)) {
        return Q4_NOTES_ERR_CORRUPT;
    }

    size_t off = Q4_FILE_HDR_BYTES;
    *out_valid_end = off;

    while (off < len) {
        size_t rem = len - off;
        const uint8_t *rec = data + off;

        if (rem < Q4_REC_MIN_BYTES) {
            if (allow_torn_tail && q4_is_torn_magic_prefix(rec, rem)) {
                *out_trimmed = 1u;
                return Q4_NOTES_OK;
            }
            return Q4_NOTES_ERR_CORRUPT;
        }

        uint32_t rmagic = q4_rd32_le(rec + 0);
        if (rmagic != Q4_REC_MAGIC_LE) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        uint8_t op = rec[4];
        uint8_t rflags = rec[5];
        uint16_t slen = q4_rd16_le(rec + 6);
        uint16_t blen = q4_rd16_le(rec + 8);
        uint16_t tlen = q4_rd16_le(rec + 10);
        uint64_t id = q4_rd64_le(rec + 12);
        uint32_t rev_seq = q4_rd32_le(rec + 20);
        uint32_t updated_sec = q4_rd32_le(rec + 24);

        if ((op != Q4_OP_PUT && op != Q4_OP_EDIT && op != Q4_OP_ERASE) ||
            rflags != 0u || id == 0u || id == UINT64_MAX || rev_seq == 0u) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        size_t payload = (size_t)slen + (size_t)blen + (size_t)tlen;
        if (op == Q4_OP_ERASE && payload != 0u) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        if (payload > (size_t)mem->opts.max_note_bytes) {
            return Q4_NOTES_ERR_CORRUPT;
        }
        size_t total_rec = Q4_REC_HDR_BYTES + payload + Q4_REC_CRC_BYTES;
        if (total_rec > rem) {
            if (allow_torn_tail) {
                *out_trimmed = 1u;
                return Q4_NOTES_OK;
            }
            return Q4_NOTES_ERR_CORRUPT;
        }

        uint32_t stored_crc = q4_rd32_le(rec + Q4_REC_HDR_BYTES + payload);
        uint32_t calc_crc = q4_crc32_ieee(rec, Q4_REC_HDR_BYTES + payload);
        if (stored_crc != calc_crc) {
            if (allow_torn_tail && total_rec == rem) {
                *out_trimmed = 1u;
                return Q4_NOTES_OK;
            }
            return Q4_NOTES_ERR_CORRUPT;
        }

        const char *subj = (const char *)(rec + Q4_REC_HDR_BYTES);
        const char *body = subj + slen;
        const char *tags = body + blen;
        int rc = Q4_NOTES_OK;

        if (op == Q4_OP_PUT) {
            rc = q4_apply_put_internal(mem, id, rev_seq, updated_sec,
                                       subj, slen, body, blen, tags, tlen,
                                       false, false, NULL);
        } else if (op == Q4_OP_EDIT) {
            if (q4_idmap_find(mem, id) == Q4_SLOT_NONE) {
                return Q4_NOTES_ERR_CORRUPT;
            }
            rc = q4_apply_put_internal(mem, id, rev_seq, updated_sec,
                                       subj, slen, body, blen, tags, tlen,
                                       false, false, NULL);
        } else {
            rc = q4_apply_erase_internal(mem, id, rev_seq, updated_sec, false);
            if (rc == Q4_NOTES_ERR_NOT_FOUND) {
                return Q4_NOTES_ERR_CORRUPT;
            }
        }
        if (rc != Q4_NOTES_OK) {
            return rc;
        }

        off += total_rec;
        *out_valid_end = off;
    }
    return Q4_NOTES_OK;
}

/* =========================================================================
 * Lifecycle API
 * ========================================================================= */

void q4_notes_default_opts(q4_notes_opts_t *opts) {
    if (!opts) {
        return;
    }
    memset(opts, 0, sizeof(*opts));
    opts->max_notes = Q4_NOTES_DEFAULT_MAX_NOTES;
    opts->max_note_bytes = Q4_NOTES_DEFAULT_MAX_NOTE_BYTES;
    opts->auto_compact_dead = 0u;
    opts->sync_on_write = true;
    opts->compact_on_erase = false;
    opts->allow_duplicate_subjects = false;
    opts->strict_replay = false;
    opts->bm25_k1 = Q4_NOTES_DEFAULT_BM25_K1;
    opts->bm25_b = Q4_NOTES_DEFAULT_BM25_B;
}

static void q4_normalize_opts(const q4_notes_opts_t *in, q4_notes_opts_t *out) {
    q4_notes_default_opts(out);
    if (!in) {
        return;
    }
    if (in->max_notes > 0u) {
        out->max_notes = (in->max_notes > 1048576u) ? 1048576u : in->max_notes;
    }
    if (in->max_note_bytes > 0u) {
        out->max_note_bytes = in->max_note_bytes;
    }
    if (out->max_note_bytes > 196605u) {
        out->max_note_bytes = 196605u; /* 3 * UINT16_MAX */
    }
    out->auto_compact_dead = in->auto_compact_dead;
    out->sync_on_write = in->sync_on_write;
    out->compact_on_erase = in->compact_on_erase;
    out->allow_duplicate_subjects = in->allow_duplicate_subjects;
    out->strict_replay = in->strict_replay;
    if (in->bm25_k1 > 0.0f && isfinite(in->bm25_k1)) {
        out->bm25_k1 = in->bm25_k1;
    }
    if (in->bm25_b >= 0.0f && in->bm25_b <= 1.0f && isfinite(in->bm25_b)) {
        out->bm25_b = in->bm25_b;
    }
}

int q4_notes_open_ex(const char *journal_path,
                     const q4_notes_opts_t *opts,
                     q4_notes_mem_t **out_mem) {
    if (!out_mem) {
        return Q4_NOTES_ERR_INVAL;
    }
    *out_mem = NULL;

    q4_notes_mem_t *mem = (q4_notes_mem_t *)calloc(1u, sizeof(q4_notes_mem_t));
    if (!mem) {
        return Q4_NOTES_ERR_NOMEM;
    }
    mem->journal_fd = -1;
    mem->free_slot_head = Q4_SLOT_NONE;
    mem->post_free_head = Q4_POST_BLK_NONE;
    mem->next_id = 1u;
    q4_normalize_opts(opts, &mem->opts);

    if (pthread_mutex_init(&mem->wr_fair_mtx, NULL) != 0) {
        free(mem);
        return Q4_NOTES_ERR_LOCK;
    }
    mem->fair_mtx_inited = true;

    if (pthread_rwlock_init(&mem->rwlock, NULL) != 0) {
        (void)pthread_mutex_destroy(&mem->wr_fair_mtx);
        free(mem);
        return Q4_NOTES_ERR_LOCK;
    }
    mem->rwlock_inited = true;

    mem->inv_uni_cap = Q4_INIT_INV_UNI_CAP;
    mem->inv_tri_cap = Q4_INIT_INV_TRI_CAP;
    mem->df_cap = Q4_INIT_DF_CAP;
    mem->inv_uni = (q4_post_bucket_t *)malloc(mem->inv_uni_cap * sizeof(q4_post_bucket_t));
    mem->inv_tri = (q4_post_bucket_t *)malloc(mem->inv_tri_cap * sizeof(q4_post_bucket_t));
    mem->df_tab[0] = (uint16_t *)calloc(mem->df_cap, sizeof(uint16_t));
    mem->df_tab[1] = (uint16_t *)calloc(mem->df_cap, sizeof(uint16_t));
    if (!mem->inv_uni || !mem->inv_tri || !mem->df_tab[0] || !mem->df_tab[1]) {
        q4_notes_close(mem);
        return Q4_NOTES_ERR_NOMEM;
    }
    for (uint32_t i = 0u; i < mem->inv_uni_cap; i++) {
        mem->inv_uni[i].head = Q4_POST_BLK_NONE;
        mem->inv_uni[i].tail = Q4_POST_BLK_NONE;
        mem->inv_uni[i].last_doc = 0u;
    }
    for (uint32_t i = 0u; i < mem->inv_tri_cap; i++) {
        mem->inv_tri[i].head = Q4_POST_BLK_NONE;
        mem->inv_tri[i].tail = Q4_POST_BLK_NONE;
        mem->inv_tri[i].last_doc = 0u;
    }

    if (journal_path && journal_path[0] != '\0') {
        size_t plen = strlen(journal_path);
        mem->journal_path = (char *)malloc(plen + 1u);
        if (!mem->journal_path) {
            q4_notes_close(mem);
            return Q4_NOTES_ERR_NOMEM;
        }
        memcpy(mem->journal_path, journal_path, plen + 1u);

        int fd = open(journal_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, (mode_t)0600);
        if (fd < 0) {
            q4_notes_close(mem);
            return Q4_NOTES_ERR_IO;
        }
        mem->journal_fd = fd;

        struct stat st;
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            q4_notes_close(mem);
            return Q4_NOTES_ERR_INVAL;
        }
        (void)fchmod(fd, (mode_t)0600);

        if (st.st_size < 0 || (uint64_t)st.st_size > Q4_MAX_JOURNAL_LOAD) {
            q4_notes_close(mem);
            return Q4_NOTES_ERR_CORRUPT;
        }

        if (st.st_size == 0) {
            uint8_t hdr[Q4_FILE_HDR_BYTES];
            q4_build_file_hdr(hdr);
            int rc = q4_write_all(fd, hdr, Q4_FILE_HDR_BYTES);
            if (rc != Q4_NOTES_OK) {
                q4_notes_close(mem);
                return rc;
            }
            if (mem->opts.sync_on_write && fsync(fd) != 0) {
                q4_notes_close(mem);
                return Q4_NOTES_ERR_IO;
            }
            mem->journal_size = Q4_FILE_HDR_BYTES;
        } else {
            size_t flen = (size_t)st.st_size;
            uint8_t *fbuf = (uint8_t *)malloc(flen);
            if (!fbuf) {
                q4_notes_close(mem);
                return Q4_NOTES_ERR_NOMEM;
            }
            int rc = q4_pread_all(fd, fbuf, flen);
            size_t valid_end = 0u;
            uint32_t trimmed = 0u;
            if (rc == Q4_NOTES_OK) {
                rc = q4_replay_internal(mem, fbuf, flen, !mem->opts.strict_replay,
                                        &valid_end, &trimmed);
            }
            q4_secure_zero(fbuf, flen);
            free(fbuf);
            if (rc != Q4_NOTES_OK) {
                q4_notes_close(mem);
                return rc;
            }
            if (trimmed) {
                if (ftruncate(fd, (off_t)valid_end) != 0) {
                    q4_notes_close(mem);
                    return Q4_NOTES_ERR_IO;
                }
                if (mem->opts.sync_on_write && fsync(fd) != 0) {
                    q4_notes_close(mem);
                    return Q4_NOTES_ERR_IO;
                }
                mem->corrupt_tail_trimmed = 1u;
            }
            if (lseek(fd, (off_t)valid_end, SEEK_SET) < 0) {
                q4_notes_close(mem);
                return Q4_NOTES_ERR_IO;
            }
            mem->journal_size = (uint64_t)valid_end;
        }
    }

    *out_mem = mem;
    return Q4_NOTES_OK;
}

q4_notes_mem_t *q4_notes_open(const char *journal_path, const q4_notes_opts_t *opts) {
    q4_notes_mem_t *mem = NULL;
    if (q4_notes_open_ex(journal_path, opts, &mem) != Q4_NOTES_OK) {
        return NULL;
    }
    return mem;
}

void q4_notes_close(q4_notes_mem_t *mem) {
    if (!mem) {
        return;
    }
    if (mem->journal_fd >= 0) {
        (void)close(mem->journal_fd);
        mem->journal_fd = -1;
    }
    free(mem->journal_path);

    if (mem->text_buf) {
        q4_secure_zero(mem->text_buf, mem->text_cap);
        free(mem->text_buf);
    }
    if (mem->slots) {
        q4_secure_zero(mem->slots, (size_t)mem->slots_cap * sizeof(q4_note_slot_t));
        free(mem->slots);
    }
    free(mem->id_map);
    free(mem->inv_uni);
    free(mem->inv_tri);
    if (mem->post_blks) {
        q4_secure_zero(mem->post_blks, (size_t)mem->post_blks_cap * sizeof(q4_post_blk_t));
        free(mem->post_blks);
    }
    free(mem->df_tab[0]);
    free(mem->df_tab[1]);

    if (mem->rwlock_inited) {
        (void)pthread_rwlock_destroy(&mem->rwlock);
        mem->rwlock_inited = false;
    }
    if (mem->fair_mtx_inited) {
        (void)pthread_mutex_destroy(&mem->wr_fair_mtx);
        mem->fair_mtx_inited = false;
    }
    q4_secure_zero(mem, sizeof(*mem));
    free(mem);
}

/* =========================================================================
 * Public CRUD & Compaction API (Write Locked)
 * ========================================================================= */

int q4_notes_put(q4_notes_mem_t *mem,
                 const char *subject,
                 const char *body,
                 const char *tags,
                 uint64_t *out_id) {
    if (!mem) {
        return Q4_NOTES_ERR_INVAL;
    }
    const char *s = subject ? subject : "";
    const char *b = body ? body : "";
    const char *t = tags ? tags : "";
    size_t slen = strlen(s);
    size_t blen = strlen(b);
    size_t tlen = strlen(t);

    if (q4_wrlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = q4_apply_put_internal(mem, 0u, 0u, 0u, s, slen, b, blen, t, tlen,
                                   true, true, out_id);
    q4_unlock(mem);
    return rc;
}

int q4_notes_edit(q4_notes_mem_t *mem,
                  uint64_t id,
                  const char *new_subject,
                  const char *new_body,
                  const char *new_tags) {
    if (!mem || id == 0u) {
        return Q4_NOTES_ERR_INVAL;
    }
    const char *s = new_subject ? new_subject : "";
    const char *b = new_body ? new_body : "";
    const char *t = new_tags ? new_tags : "";
    size_t slen = strlen(s);
    size_t blen = strlen(b);
    size_t tlen = strlen(t);

    if (q4_wrlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = Q4_NOTES_ERR_NOT_FOUND;
    if (q4_idmap_find(mem, id) != Q4_SLOT_NONE) {
        rc = q4_apply_put_internal(mem, id, 0u, 0u, s, slen, b, blen, t, tlen,
                                   false, true, NULL);
    }
    q4_unlock(mem);
    return rc;
}

int q4_notes_erase(q4_notes_mem_t *mem, uint64_t id) {
    if (!mem || id == 0u) {
        return Q4_NOTES_ERR_INVAL;
    }
    if (q4_wrlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = q4_apply_erase_internal(mem, id, 0u, 0u, true);
    q4_unlock(mem);
    return rc;
}

int q4_notes_compact(q4_notes_mem_t *mem) {
    if (!mem) {
        return Q4_NOTES_ERR_INVAL;
    }
    if (q4_wrlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = q4_compact_text_arena(mem);
    if (rc == Q4_NOTES_OK) {
        /* Compact posting pool if >25% dead blocks */
        if (mem->post_blks_used > 256u &&
            mem->post_blks_live * 4u < mem->post_blks_used * 3u) {
            (void)q4_rebuild_index(mem, mem->inv_uni_cap, mem->inv_tri_cap, mem->df_cap);
        }
        rc = q4_compact_journal_locked(mem);
    }
    q4_unlock(mem);
    return rc;
}

int q4_notes_replay_buffer(q4_notes_mem_t *mem, const uint8_t *data, size_t len) {
    if (!mem || !data) {
        return Q4_NOTES_ERR_INVAL;
    }
    if (q4_wrlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    size_t valid_end = 0u;
    uint32_t trimmed = 0u;
    int rc = q4_replay_internal(mem, data, len, !mem->opts.strict_replay,
                                &valid_end, &trimmed);
    if (rc == Q4_NOTES_OK && trimmed) {
        mem->corrupt_tail_trimmed = 1u;
    }
    q4_unlock(mem);
    return rc;
}

/* =========================================================================
 * Query Engine: Exact BM25 + IDF (Pure Read-Only Under Read Lock)
 * ========================================================================= */

static void q4_extract_query_features(const q4_notes_mem_t *mem,
                                      const char *query,
                                      size_t qlen,
                                      q4_query_features_t *qf) {
    memset(qf, 0, sizeof(*qf));
    qf->norm_query_len = q4_notes_normalize_utf8(query, qlen, qf->norm_query, sizeof(qf->norm_query));
    if (qf->norm_query_len > 0u) {
        uint64_t h = q4_hash64_bytes(Q4_DOM_SUBJ, qf->norm_query, qf->norm_query_len);
        uint32_t h32 = (uint32_t)(h ^ (h >> 32));
        qf->norm_query_hash = (h32 == 0u) ? 1u : h32;
    }

    const uint8_t *in = (const uint8_t *)query;
    uint32_t word[Q4_MAX_WORD_CP];
    size_t wlen = 0u;
    uint64_t prev_uni = 0u;
    bool has_prev = false;
    size_t pos = 0u;

    while (pos <= qlen) {
        uint32_t cp = 0u;
        bool is_end = (pos == qlen);
        bool is_word = false;

        if (!is_end) {
            bool valid = q4_utf8_decode(in, qlen, &pos, &cp);
            if (valid && q4_cp_is_arabic_strip(cp)) {
                continue;
            }
            if (valid) {
                cp = q4_cp_normalize(cp);
                is_word = q4_cp_is_word_char(cp);
            }
        }

        if (is_word) {
            if (wlen < Q4_MAX_WORD_CP) {
                word[wlen++] = cp;
            }
        } else if (wlen > 0u) {
            uint64_t h_uni = q4_hash64_cps(Q4_DOM_UNI, word, wlen);
            bool dup = false;
            for (size_t i = 0u; i < qf->n_uni; i++) {
                if (qf->uni[i] == h_uni) {
                    dup = true;
                    break;
                }
            }
            if (!dup && qf->n_uni < Q4_MAX_Q_UNI) {
                qf->uni[qf->n_uni] = h_uni;
                qf->uni_idf[qf->n_uni] = q4_bm25_idf(mem->live_notes, q4_df_get(mem, h_uni));
                qf->n_uni++;
            }

            size_t stem_off = q4_arabic_stem_offset(word, wlen);
            if (stem_off > 0u && stem_off < wlen) {
                uint64_t h_stem = q4_hash64_cps(Q4_DOM_UNI, word + stem_off, wlen - stem_off);
                bool sdup = false;
                for (size_t i = 0u; i < qf->n_uni; i++) {
                    if (qf->uni[i] == h_stem) {
                        sdup = true;
                        break;
                    }
                }
                if (!sdup && qf->n_uni < Q4_MAX_Q_UNI) {
                    qf->uni[qf->n_uni] = h_stem;
                    qf->uni_idf[qf->n_uni] = q4_bm25_idf(mem->live_notes, q4_df_get(mem, h_stem)) * 0.85;
                    qf->n_uni++;
                }
            }

            if (has_prev) {
                uint64_t h_bi = q4_hash64_bigram(prev_uni, h_uni);
                bool bdup = false;
                for (size_t i = 0u; i < qf->n_bi; i++) {
                    if (qf->bi[i] == h_bi) {
                        bdup = true;
                        break;
                    }
                }
                if (!bdup && qf->n_bi < Q4_MAX_Q_BI) {
                    qf->bi[qf->n_bi] = h_bi;
                    qf->bi_idf[qf->n_bi] = q4_bm25_idf(mem->live_notes, q4_df_get(mem, h_bi));
                    qf->n_bi++;
                }
            }
            prev_uni = h_uni;
            has_prev = true;

            if (wlen >= 3u) {
                for (size_t j = 0u; j + 2u < wlen; j++) {
                    uint64_t h_tri = q4_hash64_trigram(word[j], word[j + 1u], word[j + 2u]);
                    bool tdup = false;
                    for (size_t i = 0u; i < qf->n_tri; i++) {
                        if (qf->tri[i] == h_tri) {
                            tdup = true;
                            break;
                        }
                    }
                    if (!tdup && qf->n_tri < Q4_MAX_Q_TRI) {
                        qf->tri[qf->n_tri] = h_tri;
                        qf->tri_idf[qf->n_tri] = q4_bm25_idf(mem->live_notes, q4_df_get(mem, h_tri));
                        qf->n_tri++;
                    }
                }
            }
            wlen = 0u;
        }
        if (is_end) {
            break;
        }
    }
}

static void q4_accum_field_tf(const uint8_t *text,
                              size_t len,
                              double field_w,
                              const q4_query_features_t *qf,
                              double *uni_tf,
                              double *bi_tf,
                              double *tri_tf) {
    uint32_t word[Q4_MAX_WORD_CP];
    size_t wlen = 0u;
    uint64_t prev_uni = 0u;
    bool has_prev = false;
    size_t pos = 0u;

    while (pos <= len) {
        uint32_t cp = 0u;
        bool is_end = (pos == len);
        bool is_word = false;

        if (!is_end) {
            bool valid = q4_utf8_decode(text, len, &pos, &cp);
            if (valid && q4_cp_is_arabic_strip(cp)) {
                continue;
            }
            if (valid) {
                cp = q4_cp_normalize(cp);
                is_word = q4_cp_is_word_char(cp);
            }
        }

        if (is_word) {
            if (wlen < Q4_MAX_WORD_CP) {
                word[wlen++] = cp;
            }
        } else if (wlen > 0u) {
            uint64_t h_uni = q4_hash64_cps(Q4_DOM_UNI, word, wlen);
            for (size_t i = 0u; i < qf->n_uni; i++) {
                if (qf->uni[i] == h_uni) {
                    uni_tf[i] += field_w;
                    break;
                }
            }
            size_t stem_off = q4_arabic_stem_offset(word, wlen);
            if (stem_off > 0u && stem_off < wlen) {
                uint64_t h_stem = q4_hash64_cps(Q4_DOM_UNI, word + stem_off, wlen - stem_off);
                for (size_t i = 0u; i < qf->n_uni; i++) {
                    if (qf->uni[i] == h_stem) {
                        uni_tf[i] += field_w * 0.85;
                        break;
                    }
                }
            }
            if (has_prev) {
                uint64_t h_bi = q4_hash64_bigram(prev_uni, h_uni);
                for (size_t i = 0u; i < qf->n_bi; i++) {
                    if (qf->bi[i] == h_bi) {
                        bi_tf[i] += field_w;
                        break;
                    }
                }
            }
            prev_uni = h_uni;
            has_prev = true;

            if (wlen >= 3u) {
                for (size_t j = 0u; j + 2u < wlen; j++) {
                    uint64_t h_tri = q4_hash64_trigram(word[j], word[j + 1u], word[j + 2u]);
                    for (size_t i = 0u; i < qf->n_tri; i++) {
                        if (qf->tri[i] == h_tri) {
                            tri_tf[i] += field_w;
                            break;
                        }
                    }
                }
            }
            wlen = 0u;
        }
        if (is_end) {
            break;
        }
    }
}

static double q4_score_candidate(const q4_notes_mem_t *mem,
                                 const q4_note_slot_t *s,
                                 const q4_query_features_t *qf,
                                 double avgdl) {
    double uni_tf[Q4_MAX_Q_UNI];
    double bi_tf[Q4_MAX_Q_BI];
    double tri_tf[Q4_MAX_Q_TRI];
    if (qf->n_uni > 0u) {
        memset(uni_tf, 0, qf->n_uni * sizeof(double));
    }
    if (qf->n_bi > 0u) {
        memset(bi_tf, 0, qf->n_bi * sizeof(double));
    }
    if (qf->n_tri > 0u) {
        memset(tri_tf, 0, qf->n_tri * sizeof(double));
    }

    const uint8_t *subj = NULL;
    const uint8_t *body = NULL;
    const uint8_t *tags = NULL;
    q4_slot_slices(mem, s, &subj, &body, &tags);
    if (subj) {
        q4_accum_field_tf(subj, s->subj_len, 2.0, qf, uni_tf, bi_tf, tri_tf);
    }
    if (body) {
        q4_accum_field_tf(body, s->body_len, 1.0, qf, uni_tf, bi_tf, tri_tf);
    }
    if (tags) {
        q4_accum_field_tf(tags, s->tags_len, 1.5, qf, uni_tf, bi_tf, tri_tf);
    }

    double k1 = (double)mem->opts.bm25_k1;
    double b = (double)mem->opts.bm25_b;
    double dl = (double)(s->doc_len_flags & Q4_SLOT_DOCLEN_MASK);
    if (dl < 1.0) {
        dl = 1.0;
    }
    double norm_factor = k1 * (1.0 - b + b * (dl / avgdl));
    double score = 0.0;

    for (size_t i = 0u; i < qf->n_uni; i++) {
        if (uni_tf[i] > 0.0) {
            score += qf->uni_idf[i] * ((uni_tf[i] * (k1 + 1.0)) / (uni_tf[i] + norm_factor));
        }
    }
    for (size_t i = 0u; i < qf->n_bi; i++) {
        if (bi_tf[i] > 0.0) {
            score += 1.35 * qf->bi_idf[i] * ((bi_tf[i] * (k1 + 1.0)) / (bi_tf[i] + norm_factor));
        }
    }
    for (size_t i = 0u; i < qf->n_tri; i++) {
        if (tri_tf[i] > 0.0) {
            score += 0.35 * qf->tri_idf[i] * ((tri_tf[i] * (k1 + 1.0)) / (tri_tf[i] + norm_factor));
        }
    }

    /* Exact subject / key match boost */
    if (subj && s->subj_len > 0u && qf->norm_query_len > 0u) {
        char norm_subj[512];
        size_t nslen = q4_notes_normalize_utf8((const char *)subj, s->subj_len,
                                               norm_subj, sizeof(norm_subj));
        if (nslen > 0u) {
            if (nslen == qf->norm_query_len &&
                s->subject_hash == qf->norm_query_hash &&
                memcmp(norm_subj, qf->norm_query, nslen) == 0) {
                score += 10.0;
            } else if (nslen >= 3u && nslen < qf->norm_query_len &&
                       strstr(qf->norm_query, norm_subj) != NULL) {
                score += 3.5;
            } else if (qf->norm_query_len >= 2u && qf->norm_query_len < nslen &&
                       memcmp(norm_subj, qf->norm_query, qf->norm_query_len) == 0) {
                score += 1.5;
            }
        }
    }
    return score;
}

typedef struct q4_cand_s {
    uint32_t slot_idx;
    float    coarse;
} q4_cand_t;

static int q4_cmp_cand_desc(const void *a, const void *b) {
    const q4_cand_t *ca = (const q4_cand_t *)a;
    const q4_cand_t *cb = (const q4_cand_t *)b;
    if (ca->coarse > cb->coarse) {
        return -1;
    }
    if (ca->coarse < cb->coarse) {
        return 1;
    }
    return (ca->slot_idx < cb->slot_idx) ? -1 : ((ca->slot_idx > cb->slot_idx) ? 1 : 0);
}

static int q4_cmp_hit_desc(const void *a, const void *b) {
    const q4_notes_hit_t *ha = (const q4_notes_hit_t *)a;
    const q4_notes_hit_t *hb = (const q4_notes_hit_t *)b;
    double diff = ha->score - hb->score;
    if (diff > 1e-9) {
        return -1;
    }
    if (diff < -1e-9) {
        return 1;
    }
    /* Recency tie-break (most recent rev_seq first) */
    if (ha->rev_seq > hb->rev_seq) {
        return -1;
    }
    if (ha->rev_seq < hb->rev_seq) {
        return 1;
    }
    /* Deterministic final tie-break: ID ascending */
    if (ha->id < hb->id) {
        return -1;
    }
    if (ha->id > hb->id) {
        return 1;
    }
    return 0;
}

static int q4_query_locked(const q4_notes_mem_t *mem,
                           const char *query,
                           size_t top_k,
                           q4_notes_hit_t *out_hits,
                           size_t *out_count) {
    *out_count = 0u;
    if (top_k == 0u || mem->live_notes == 0u || mem->slots_used == 0u) {
        return Q4_NOTES_OK;
    }
    size_t qlen = strlen(query);
    if (qlen == 0u) {
        return Q4_NOTES_OK;
    }

    q4_query_features_t qf;
    q4_extract_query_features(mem, query, qlen, &qf);
    if (qf.n_uni == 0u && qf.n_tri == 0u) {
        return Q4_NOTES_OK;
    }

    /* Per-call local coarse accumulator (zero writes to shared mem -> TSan clean) */
    uint32_t nslots = mem->slots_used;
    float *coarse = (float *)calloc(nslots, sizeof(float));
    uint32_t *touched = (uint32_t *)malloc(nslots * sizeof(uint32_t));
    if (!coarse || !touched) {
        free(coarse);
        free(touched);
        return Q4_NOTES_ERR_NOMEM;
    }
    size_t n_touched = 0u;

    /* Deduplicate bucket visits across query features */
    uint32_t uni_mask = mem->inv_uni_cap - 1u;
    for (size_t i = 0u; i < qf.n_uni; i++) {
        uint32_t b_idx = (uint32_t)qf.uni[i] & uni_mask;
        float w = (float)(qf.uni_idf[i] * 2.5 + 0.1);
        q4_post_iter_t it;
        q4_post_iter_init(&it, mem, &mem->inv_uni[b_idx]);
        uint32_t slot_idx = 0u;
        while (q4_post_iter_next(&it, &slot_idx)) {
            if (slot_idx < nslots) {
                if (coarse[slot_idx] == 0.0f) {
                    touched[n_touched++] = slot_idx;
                }
                coarse[slot_idx] += w;
            }
        }
    }

    uint32_t tri_mask = mem->inv_tri_cap - 1u;
    for (size_t i = 0u; i < qf.n_tri; i++) {
        uint32_t b_idx = (uint32_t)qf.tri[i] & tri_mask;
        float w = (float)(qf.tri_idf[i] * 0.6 + 0.05);
        q4_post_iter_t it;
        q4_post_iter_init(&it, mem, &mem->inv_tri[b_idx]);
        uint32_t slot_idx = 0u;
        while (q4_post_iter_next(&it, &slot_idx)) {
            if (slot_idx < nslots) {
                if (coarse[slot_idx] == 0.0f) {
                    touched[n_touched++] = slot_idx;
                }
                coarse[slot_idx] += w;
            }
        }
    }

    if (n_touched == 0u) {
        free(coarse);
        free(touched);
        return Q4_NOTES_OK;
    }

    size_t eff_top_k = (top_k > n_touched) ? n_touched : top_k;
    size_t rerank_cap = Q4_RERANK_MIN_CANDS;
    if (eff_top_k > rerank_cap / 4u) {
        rerank_cap = (eff_top_k <= n_touched / 4u) ? (eff_top_k * 4u) : n_touched;
    }
    if (rerank_cap > n_touched) {
        rerank_cap = n_touched;
    }

    q4_cand_t *cands = (q4_cand_t *)malloc(n_touched * sizeof(q4_cand_t));
    if (!cands) {
        free(coarse);
        free(touched);
        return Q4_NOTES_ERR_NOMEM;
    }
    for (size_t i = 0u; i < n_touched; i++) {
        uint32_t sidx = touched[i];
        cands[i].slot_idx = sidx;
        cands[i].coarse = coarse[sidx];
    }
    free(coarse);
    free(touched);

    if (n_touched > rerank_cap) {
        qsort(cands, n_touched, sizeof(q4_cand_t), q4_cmp_cand_desc);
    }

    double avgdl = (mem->live_notes > 0u && mem->total_doc_len > 0u)
                       ? ((double)mem->total_doc_len / (double)mem->live_notes)
                       : 1.0;
    if (avgdl < 1.0) {
        avgdl = 1.0;
    }

    q4_notes_hit_t *hits = (q4_notes_hit_t *)malloc(rerank_cap * sizeof(q4_notes_hit_t));
    if (!hits) {
        free(cands);
        return Q4_NOTES_ERR_NOMEM;
    }
    size_t n_hits = 0u;

    for (size_t i = 0u; i < rerank_cap; i++) {
        uint32_t sidx = cands[i].slot_idx;
        const q4_note_slot_t *s = &mem->slots[sidx];
        if ((s->doc_len_flags & Q4_SLOT_FLAG_ALIVE) == 0u) {
            continue;
        }
        double score = q4_score_candidate(mem, s, &qf, avgdl);
        if (score > 0.0) {
            hits[n_hits].id = s->id;
            hits[n_hits].score = score;
            hits[n_hits].rev_seq = s->rev_seq;
            hits[n_hits].updated_sec = s->updated_sec;
            hits[n_hits].subj_len = s->subj_len;
            hits[n_hits].body_len = s->body_len;
            hits[n_hits].tags_len = s->tags_len;
            hits[n_hits]._pad = 0u;
            n_hits++;
        }
    }
    free(cands);

    if (n_hits > 1u) {
        qsort(hits, n_hits, sizeof(q4_notes_hit_t), q4_cmp_hit_desc);
    }
    size_t emit = (n_hits < top_k) ? n_hits : top_k;
    if (emit > 0u) {
        memcpy(out_hits, hits, emit * sizeof(q4_notes_hit_t));
    }
    *out_count = emit;
    free(hits);
    return Q4_NOTES_OK;
}

int q4_notes_query(q4_notes_mem_t *mem,
                   const char *query,
                   size_t top_k,
                   q4_notes_hit_t *out_hits,
                   size_t *out_count) {
    if (!mem || !query || !out_count || (top_k > 0u && !out_hits)) {
        return Q4_NOTES_ERR_INVAL;
    }
    if (q4_rdlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = q4_query_locked(mem, query, top_k, out_hits, out_count);
    q4_unlock(mem);
    return rc;
}

/* =========================================================================
 * Thread-Safe Copy-Out Get & Stats API
 * ========================================================================= */

static int q4_copy_slot_locked(const q4_notes_mem_t *mem,
                               uint32_t slot_idx,
                               q4_note_copy_t *out) {
    const q4_note_slot_t *s = &mem->slots[slot_idx];
    const uint8_t *s_subj = NULL;
    const uint8_t *s_body = NULL;
    const uint8_t *s_tags = NULL;
    q4_slot_slices(mem, s, &s_subj, &s_body, &s_tags);

    char *subj = (char *)malloc((size_t)s->subj_len + 1u);
    char *body = (char *)malloc((size_t)s->body_len + 1u);
    char *tags = (char *)malloc((size_t)s->tags_len + 1u);
    if (!subj || !body || !tags) {
        free(subj);
        free(body);
        free(tags);
        return Q4_NOTES_ERR_NOMEM;
    }
    if (s_subj && s->subj_len > 0u) {
        memcpy(subj, s_subj, s->subj_len);
    }
    subj[s->subj_len] = '\0';
    if (s_body && s->body_len > 0u) {
        memcpy(body, s_body, s->body_len);
    }
    body[s->body_len] = '\0';
    if (s_tags && s->tags_len > 0u) {
        memcpy(tags, s_tags, s->tags_len);
    }
    tags[s->tags_len] = '\0';

    out->id = s->id;
    out->rev_seq = s->rev_seq;
    out->updated_sec = s->updated_sec;
    out->subject = subj;
    out->body = body;
    out->tags = tags;
    return Q4_NOTES_OK;
}

int q4_notes_get(q4_notes_mem_t *mem, uint64_t id, q4_note_copy_t *out_note) {
    if (!mem || id == 0u || !out_note) {
        return Q4_NOTES_ERR_INVAL;
    }
    memset(out_note, 0, sizeof(*out_note));
    if (q4_rdlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = Q4_NOTES_ERR_NOT_FOUND;
    uint32_t slot_idx = q4_idmap_find(mem, id);
    if (slot_idx != Q4_SLOT_NONE) {
        rc = q4_copy_slot_locked(mem, slot_idx, out_note);
    }
    q4_unlock(mem);
    return rc;
}

void q4_notes_free_copy(q4_note_copy_t *note) {
    if (!note) {
        return;
    }
    if (note->subject) {
        q4_secure_zero_cstr(note->subject);
        free(note->subject);
    }
    if (note->body) {
        q4_secure_zero_cstr(note->body);
        free(note->body);
    }
    if (note->tags) {
        q4_secure_zero_cstr(note->tags);
        free(note->tags);
    }
    memset(note, 0, sizeof(*note));
}

int q4_notes_get_stats(q4_notes_mem_t *mem, q4_notes_stats_t *out_stats) {
    if (!mem || !out_stats) {
        return Q4_NOTES_ERR_INVAL;
    }
    memset(out_stats, 0, sizeof(*out_stats));
    if (q4_rdlock(mem) != Q4_NOTES_OK) {
        return Q4_NOTES_ERR_LOCK;
    }
    uint64_t bytes_text = (uint64_t)mem->text_cap;
    uint64_t bytes_slots = (uint64_t)mem->slots_cap * sizeof(q4_note_slot_t) +
                           (uint64_t)mem->id_map_cap * sizeof(uint32_t);
    uint64_t bytes_index = (uint64_t)mem->inv_uni_cap * sizeof(q4_post_bucket_t) +
                           (uint64_t)mem->inv_tri_cap * sizeof(q4_post_bucket_t) +
                           (uint64_t)mem->post_blks_cap * sizeof(q4_post_blk_t) +
                           (uint64_t)mem->df_cap * 2u * sizeof(uint16_t);
    uint64_t bytes_struct = (uint64_t)sizeof(q4_notes_mem_t) +
                            (mem->journal_path ? (uint64_t)(strlen(mem->journal_path) + 1u) : 0u);

    out_stats->live_notes = mem->live_notes;
    out_stats->total_slots = mem->slots_used;
    out_stats->rev_seq = mem->rev_seq;
    out_stats->corrupt_tail_trimmed = mem->corrupt_tail_trimmed;
    out_stats->live_post_blocks = mem->post_blks_live;
    out_stats->total_post_blocks = mem->post_blks_used;
    out_stats->ram_bytes_text = bytes_text;
    out_stats->ram_bytes_slots = bytes_slots;
    out_stats->ram_bytes_index = bytes_index;
    out_stats->ram_bytes_total = bytes_struct + bytes_text + bytes_slots + bytes_index;
    out_stats->dead_text_bytes = (uint64_t)mem->dead_text_bytes;
    out_stats->journal_bytes = mem->journal_size;
    q4_unlock(mem);
    return Q4_NOTES_OK;
}

/* =========================================================================
 * Bounded UTF-8-Safe Prompt Block Packer (<user_notes>...</user_notes>)
 * ========================================================================= */

/* Sanitize single-line UTF-8 field: replace CR/LF with space, escape '<'/'>' tag breakouts */
static size_t q4_sanitize_line_field(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0u) {
        return 0u;
    }
    const uint8_t *in = (const uint8_t *)src;
    size_t slen = strlen(src);
    size_t pos = 0u;
    size_t out = 0u;

    while (pos < slen) {
        uint32_t cp = 0u;
        bool valid = q4_utf8_decode(in, slen, &pos, &cp);
        if (!valid) {
            continue;
        }
        if (cp == '\r' || cp == '\n' || cp == '\t') {
            if (out + 1u > dst_cap) {
                break;
            }
            dst[out++] = ' ';
        } else if (cp == '<') {
            if (out + 4u > dst_cap) {
                break;
            }
            memcpy(dst + out, "&lt;", 4u);
            out += 4u;
        } else if (cp == '>') {
            if (out + 4u > dst_cap) {
                break;
            }
            memcpy(dst + out, "&gt;", 4u);
            out += 4u;
        } else {
            uint8_t enc[4];
            size_t elen = q4_utf8_encode(cp, enc);
            if (out + elen > dst_cap) {
                break;
            }
            memcpy(dst + out, enc, elen);
            out += elen;
        }
    }
    return out;
}

/* Returns largest valid UTF-8 prefix length <= limit (never splits a codepoint) */
static size_t q4_utf8_safe_prefix_len(const char *s, size_t len, size_t limit) {
    if (limit >= len) {
        return len;
    }
    const uint8_t *p = (const uint8_t *)s;
    size_t pos = 0u;
    size_t last_good = 0u;
    while (pos < len) {
        size_t next = pos;
        uint32_t cp = 0u;
        (void)q4_utf8_decode(p, len, &next, &cp);
        if (next > limit) {
            break;
        }
        last_good = next;
        pos = next;
    }
    return last_good;
}

static size_t q4_format_note_line(const q4_note_copy_t *note, char *buf, size_t cap) {
    if (cap < 4u) {
        return 0u;
    }
    size_t pos = 0u;
    buf[pos++] = '-';
    buf[pos++] = ' ';

    bool has_subj = (note->subject && note->subject[0] != '\0');
    bool has_body = (note->body && note->body[0] != '\0');
    bool has_tags = (note->tags && note->tags[0] != '\0');

    if (has_subj && pos + 3u < cap) {
        buf[pos++] = '[';
        pos += q4_sanitize_line_field(note->subject, buf + pos, cap - pos - 2u);
        if (pos < cap) {
            buf[pos++] = ']';
        }
        if (has_body && pos < cap) {
            buf[pos++] = ' ';
        }
    }
    if (has_body && pos < cap) {
        pos += q4_sanitize_line_field(note->body, buf + pos, cap - pos);
    }
    if (has_tags && pos + 9u < cap) {
        const char *pfx = " (tags: ";
        memcpy(buf + pos, pfx, 8u);
        pos += 8u;
        pos += q4_sanitize_line_field(note->tags, buf + pos, cap - pos - 1u);
        if (pos < cap) {
            buf[pos++] = ')';
        }
    }
    return pos;
}

int q4_notes_pack_prompt(q4_notes_mem_t *mem,
                         const char *query,
                         size_t top_k,
                         size_t max_bytes,
                         size_t max_tokens,
                         q4_notes_token_count_fn token_count_fn,
                         void *token_ctx,
                         char *out_buf,
                         size_t out_buf_cap,
                         size_t *out_len) {
    if (!mem || !query || !out_buf || out_buf_cap == 0u || !out_len) {
        return Q4_NOTES_ERR_INVAL;
    }
    *out_len = 0u;
    out_buf[0] = '\0';

    static const char k_open[] = "<user_notes>\n";
    static const char k_close[] = "</user_notes>";
    const size_t open_len = sizeof(k_open) - 1u;   /* 13 */
    const size_t close_len = sizeof(k_close) - 1u; /* 13 */

    size_t budget = max_bytes;
    if (budget > out_buf_cap - 1u) {
        budget = out_buf_cap - 1u;
    }
    if (budget > SIZE_MAX - 32u) {
        budget = SIZE_MAX - 32u;
    }
    if (top_k == 0u || budget <= open_len + close_len + 2u) {
        return Q4_NOTES_OK;
    }

    size_t eff_k = top_k;
    if (eff_k > (size_t)mem->opts.max_notes) {
        eff_k = (size_t)mem->opts.max_notes;
    }
    size_t max_lines_fit = (budget / 4u) + 1u;
    if (eff_k > max_lines_fit) {
        eff_k = max_lines_fit;
    }

    q4_notes_hit_t *hits = (q4_notes_hit_t *)malloc(eff_k * sizeof(q4_notes_hit_t));
    q4_note_copy_t *copies = (q4_note_copy_t *)calloc(eff_k, sizeof(q4_note_copy_t));
    if (!hits || !copies) {
        free(hits);
        free(copies);
        return Q4_NOTES_ERR_NOMEM;
    }

    /* Snapshot top-K notes under rdlock, then release rdlock before token_count_fn */
    size_t n_hits = 0u;
    size_t n_copies = 0u;
    if (q4_rdlock(mem) != Q4_NOTES_OK) {
        free(hits);
        free(copies);
        return Q4_NOTES_ERR_LOCK;
    }
    int rc = q4_query_locked(mem, query, eff_k, hits, &n_hits);
    if (rc == Q4_NOTES_OK) {
        for (size_t i = 0u; i < n_hits; i++) {
            uint32_t sidx = q4_idmap_find(mem, hits[i].id);
            if (sidx != Q4_SLOT_NONE) {
                rc = q4_copy_slot_locked(mem, sidx, &copies[n_copies]);
                if (rc != Q4_NOTES_OK) {
                    break;
                }
                n_copies++;
            }
        }
    }
    q4_unlock(mem);
    free(hits);

    if (rc != Q4_NOTES_OK || n_copies == 0u) {
        for (size_t i = 0u; i < n_copies; i++) {
            q4_notes_free_copy(&copies[i]);
        }
        free(copies);
        return rc;
    }

    /* Scratch working buffer sized to budget + 1 */
    char *work = (char *)malloc(budget + 1u);
    char *line = (char *)malloc(budget + 16u);
    if (!work || !line) {
        free(work);
        free(line);
        for (size_t i = 0u; i < n_copies; i++) {
            q4_notes_free_copy(&copies[i]);
        }
        free(copies);
        return Q4_NOTES_ERR_NOMEM;
    }

    memcpy(work, k_open, open_len);
    size_t cur = open_len;
    size_t packed_notes = 0u;

    for (size_t i = 0u; i < n_copies; i++) {
        size_t full_len = q4_format_note_line(&copies[i], line, budget + 16u);
        if (full_len == 0u) {
            continue;
        }
        size_t rem_payload = (budget > cur + close_len + 1u)
                                 ? (budget - cur - close_len - 1u)
                                 : 0u;
        if (rem_payload < 4u) {
            break;
        }

        size_t try_len = full_len;
        bool truncated = false;
        if (try_len > rem_payload) {
            if (rem_payload >= 7u) {
                try_len = q4_utf8_safe_prefix_len(line, full_len, rem_payload - 3u);
                truncated = true;
            } else {
                try_len = q4_utf8_safe_prefix_len(line, full_len, rem_payload);
            }
        }
        if (try_len < 3u) {
            break;
        }

        /* Fit within optional max_tokens callback via UTF-8-safe binary search */
        bool accepted = false;
        size_t final_len = try_len;
        bool final_trunc = truncated;

        while (true) {
            size_t cand = cur;
            memcpy(work + cand, line, final_len);
            cand += final_len;
            if (final_trunc && cand + 3u + 1u + close_len <= budget) {
                memcpy(work + cand, "...", 3u);
                cand += 3u;
            }
            work[cand++] = '\n';
            memcpy(work + cand, k_close, close_len);
            size_t total_len = cand + close_len;
            work[total_len] = '\0';

            if (!token_count_fn || max_tokens == 0u ||
                token_count_fn(work, total_len, token_ctx) <= max_tokens) {
                cur = cand;
                accepted = true;
                packed_notes++;
                break;
            }

            /* Shrink on UTF-8 boundary */
            if (final_len <= 4u) {
                break;
            }
            size_t next_limit = (final_len * 3u) / 4u;
            if (next_limit >= final_len) {
                next_limit = final_len - 1u;
            }
            size_t shrunk = q4_utf8_safe_prefix_len(line, full_len, next_limit);
            if (shrunk >= final_len) {
                shrunk = q4_utf8_safe_prefix_len(line, full_len, final_len - 1u);
            }
            if (shrunk < 3u) {
                break;
            }
            final_len = shrunk;
            final_trunc = true;
        }

        if (!accepted || final_trunc) {
            break;
        }
    }

    if (packed_notes > 0u) {
        memcpy(work + cur, k_close, close_len);
        size_t total_len = cur + close_len;
        work[total_len] = '\0';
        memcpy(out_buf, work, total_len + 1u);
        *out_len = total_len;
    } else {
        out_buf[0] = '\0';
        *out_len = 0u;
    }

    q4_secure_zero(work, budget + 1u);
    q4_secure_zero(line, budget + 16u);
    free(work);
    free(line);
    for (size_t i = 0u; i < n_copies; i++) {
        q4_notes_free_copy(&copies[i]);
    }
    free(copies);
    return Q4_NOTES_OK;
}
