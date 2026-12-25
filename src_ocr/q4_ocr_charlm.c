/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_charlm.c — Optional Phase-2 6-Gram Arabic Character LM Trailer Loader
 *                   (Q4CLM601) & Bounded CTC Prefix Beam Search Shallow Fusion
 *
 * Zero external dependencies (pure C11). Fail-closed header/bounds/SHA-256
 * validation guarantees zero OOB reads, zero infinite probe loops, and zero
 * heap leaks on corrupted, truncated, or adversarial trailers.
 */

#define _GNU_SOURCE
#include "q4_ocr.h"
#include "q4_ocr_charlm.h"

#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Q4CLM601 Trailer Handle, Strict Validation & O(1) Bounded Lookup
 * ========================================================================= */

struct q4_ocr_charlm6 {
    q4_ocr_charlm6_header_t hdr;
    const uint8_t          *keys_raw;  /* byte view into uint64_t[table_cap] */
    const int8_t           *vals_raw;  /* int8_t[table_cap] */
    uint64_t                neutral_mask[16]; /* 1024-bit bitmap for LM-neutral digit classes */
    int                     owned_fd;
    void                   *owned_map;
    size_t                  owned_map_size;
};

static bool charlm6_validate_header(const q4_ocr_charlm6_header_t *hdr,
                                    size_t len,
                                    uint32_t expected_n_classes) {
    if (!hdr || len < sizeof(*hdr) + Q4_OCR_CHARLM6_SHA256_BYTES) return false;
    if (memcmp(hdr->magic, Q4_OCR_CHARLM6_MAGIC, 8u) != 0) return false;
    if (hdr->version != Q4_OCR_CHARLM6_VERSION) return false;

    const uint32_t known_flags = Q4_OCR_CHARLM6_FLAG_BOS_PAD | Q4_OCR_CHARLM6_FLAG_SHA256;
    if ((hdr->flags & ~known_flags) != 0u) return false;
    if ((hdr->flags & Q4_OCR_CHARLM6_FLAG_SHA256) == 0u) return false;
    if (hdr->total_bytes != (uint64_t)len) return false;

    if (hdr->order == 0u || hdr->order > Q4_OCR_CHARLM6_MAX_ORDER) return false;
    if (hdr->vocab_size == 0u || hdr->vocab_size > Q4_OCR_CHARLM6_MAX_VOCAB) return false;
    if (expected_n_classes > 0u) {
        if (expected_n_classes < 2u || hdr->vocab_size + 1u != expected_n_classes) {
            return false;
        }
    }

    if (hdr->table_cap < Q4_OCR_CHARLM6_MIN_CAP || hdr->table_cap > Q4_OCR_CHARLM6_MAX_CAP) {
        return false;
    }
    if ((hdr->table_cap & (hdr->table_cap - 1u)) != 0u) return false;
    if (hdr->num_entries >= hdr->table_cap) return false;
    if (hdr->max_probe == 0u || hdr->max_probe > Q4_OCR_CHARLM6_MAX_PROBE ||
        hdr->max_probe > hdr->table_cap) {
        return false;
    }

    uint64_t count_sum = 0ULL;
    for (uint32_t i = 0u; i < Q4_OCR_CHARLM6_MAX_ORDER; i++) {
        if (i >= hdr->order && hdr->order_counts[i] != 0u) return false;
        count_sum += (uint64_t)hdr->order_counts[i];
    }
    if (count_sum != (uint64_t)hdr->num_entries) return false;

    if (!isfinite(hdr->logp_scale) || !(hdr->logp_scale > 0.0f) || hdr->logp_scale > 1.0f) {
        return false;
    }
    if (!isfinite(hdr->log_backoff) || hdr->log_backoff > 0.0f || hdr->log_backoff < -50.0f) {
        return false;
    }
    if (!isfinite(hdr->unk_logp) || hdr->unk_logp > 0.0f || hdr->unk_logp < -100.0f) {
        return false;
    }
    if (!isfinite(hdr->default_alpha) || hdr->default_alpha < 0.0f || hdr->default_alpha > 10.0f) {
        return false;
    }

    const uint64_t body_end   = hdr->total_bytes - (uint64_t)Q4_OCR_CHARLM6_SHA256_BYTES;
    const uint64_t keys_bytes = (uint64_t)hdr->table_cap * (uint64_t)sizeof(uint64_t);
    const uint64_t vals_bytes = (uint64_t)hdr->table_cap * (uint64_t)sizeof(int8_t);

    if (hdr->keys_offset < (uint64_t)sizeof(*hdr) || (hdr->keys_offset & 63ULL) != 0ULL) {
        return false;
    }
    if (hdr->vals_offset < (uint64_t)sizeof(*hdr) || (hdr->vals_offset & 63ULL) != 0ULL) {
        return false;
    }
    if (hdr->keys_offset > body_end || keys_bytes > body_end - hdr->keys_offset) {
        return false;
    }
    if (hdr->vals_offset > body_end || vals_bytes > body_end - hdr->vals_offset) {
        return false;
    }

    const uint64_t keys_end = hdr->keys_offset + keys_bytes;
    const uint64_t vals_end = hdr->vals_offset + vals_bytes;
    const bool non_overlap  = (keys_end <= hdr->vals_offset) || (vals_end <= hdr->keys_offset);
    if (!non_overlap) return false;

    return true;
}

int q4_ocr_charlm6_parse_mem(const uint8_t *data,
                             size_t len,
                             uint32_t expected_n_classes,
                             q4_ocr_charlm6_t **out_lm) {
    if (out_lm) *out_lm = NULL;
    if (!data || !out_lm) return Q4_OCR_ERR_ARG;
    if (len < sizeof(q4_ocr_charlm6_header_t) + Q4_OCR_CHARLM6_SHA256_BYTES) {
        return Q4_OCR_ERR_FORMAT;
    }

    q4_ocr_charlm6_header_t hdr;
    memcpy(&hdr, data, sizeof(hdr));
    if (!charlm6_validate_header(&hdr, len, expected_n_classes)) {
        return Q4_OCR_ERR_FORMAT;
    }

    const size_t body_end = len - Q4_OCR_CHARLM6_SHA256_BYTES;
    uint8_t digest[32];
    q4_ocr_sha256(data, body_end, digest);
    if (memcmp(digest, data + body_end, Q4_OCR_CHARLM6_SHA256_BYTES) != 0) {
        return Q4_OCR_ERR_FORMAT;
    }

    q4_ocr_charlm6_t *lm = (q4_ocr_charlm6_t *)calloc(1u, sizeof(*lm));
    if (!lm) return Q4_OCR_ERR_OOM;

    lm->hdr       = hdr;
    lm->keys_raw  = data + (size_t)hdr.keys_offset;
    lm->vals_raw  = (const int8_t *)(data + (size_t)hdr.vals_offset);
    lm->owned_fd  = -1;
    lm->owned_map = NULL;
    lm->owned_map_size = 0u;
    *out_lm = lm;
    return Q4_OCR_OK;
}

int q4_ocr_charlm6_load_file(const char *path,
                             uint32_t expected_n_classes,
                             q4_ocr_charlm6_t **out_lm) {
    if (out_lm) *out_lm = NULL;
    if (!path || !path[0] || !out_lm) return Q4_OCR_ERR_ARG;

    const int fd = open(path, O_RDONLY);
    if (fd < 0) return Q4_OCR_ERR_IO;

    struct stat st;
    if (fstat(fd, &st) != 0 ||
        st.st_size < (off_t)(sizeof(q4_ocr_charlm6_header_t) + Q4_OCR_CHARLM6_SHA256_BYTES)) {
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }

    /* Hard safety cap (~160 MB) against absurd sparse files */
    const uint64_t k_max_file = 160ULL * 1024ULL * 1024ULL;
    if ((uint64_t)st.st_size > k_max_file) {
        close(fd);
        return Q4_OCR_ERR_FORMAT;
    }

    const size_t fsize = (size_t)st.st_size;
    void *mp = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mp == MAP_FAILED || !mp) {
        close(fd);
        return Q4_OCR_ERR_IO;
    }

    q4_ocr_charlm6_t *lm = NULL;
    const int rc = q4_ocr_charlm6_parse_mem((const uint8_t *)mp, fsize, expected_n_classes, &lm);
    if (rc != Q4_OCR_OK || !lm) {
        munmap(mp, fsize);
        close(fd);
        return (rc != Q4_OCR_OK) ? rc : Q4_OCR_ERR_FORMAT;
    }

    lm->owned_fd       = fd;
    lm->owned_map      = mp;
    lm->owned_map_size = fsize;
    *out_lm = lm;
    return Q4_OCR_OK;
}

void q4_ocr_charlm6_free(q4_ocr_charlm6_t *lm) {
    if (!lm) return;
    if (lm->owned_map && lm->owned_map_size > 0u) {
        munmap(lm->owned_map, lm->owned_map_size);
    }
    if (lm->owned_fd >= 0) {
        close(lm->owned_fd);
    }
    free(lm);
}

bool q4_ocr_charlm6_get_header(const q4_ocr_charlm6_t *lm,
                               q4_ocr_charlm6_header_t *out_hdr) {
    if (!lm || !out_hdr) return false;
    *out_hdr = lm->hdr;
    return true;
}

static bool charlm6_glyph_is_digit(const char *utf8) {
    if (!utf8 || !utf8[0]) return false;
    const uint8_t b0 = (uint8_t)utf8[0];
    /* ASCII '0'..'9' */
    if (b0 >= (uint8_t)'0' && b0 <= (uint8_t)'9' && utf8[1] == '\0') return true;
    /* Arabic-Indic U+0660..U+0669 (UTF-8: D9 A0..A9) */
    if (b0 == 0xD9u && utf8[1] != '\0' && utf8[2] == '\0') {
        const uint8_t b1 = (uint8_t)utf8[1];
        if (b1 >= 0xA0u && b1 <= 0xA9u) return true;
    }
    /* Extended Arabic-Indic U+06F0..U+06F9 (UTF-8: DB B0..B9) */
    if (b0 == 0xDBu && utf8[1] != '\0' && utf8[2] == '\0') {
        const uint8_t b1 = (uint8_t)utf8[1];
        if (b1 >= 0xB0u && b1 <= 0xB9u) return true;
    }
    return false;
}

void q4_ocr_charlm6_set_neutral_digits_from_alphabet(q4_ocr_charlm6_t *lm,
                                                     const char *const *alphabet,
                                                     uint32_t n_alphabet) {
    if (!lm) return;
    memset(lm->neutral_mask, 0, sizeof(lm->neutral_mask));
    if (!alphabet || n_alphabet == 0u) return;
    for (uint32_t i = 0u; i < n_alphabet; i++) {
        const uint32_t cid = i + 1u;
        if (cid > lm->hdr.vocab_size || cid > Q4_OCR_CHARLM6_MAX_VOCAB) break;
        if (alphabet[i] && charlm6_glyph_is_digit(alphabet[i])) {
            lm->neutral_mask[cid >> 6] |= (1ULL << (cid & 63u));
        }
    }
}

bool q4_ocr_charlm6_is_class_neutral(const q4_ocr_charlm6_t *lm, uint16_t class_id) {
    if (!lm || class_id == 0u || class_id > Q4_OCR_CHARLM6_MAX_VOCAB) return false;
    return ((lm->neutral_mask[class_id >> 6] >> (class_id & 63u)) & 1ULL) != 0ULL;
}

static bool charlm6_lookup_key(const q4_ocr_charlm6_t *lm, uint64_t key, int8_t *out_q) {
    if (key == 0ULL) return false;
    const uint32_t mask = lm->hdr.table_cap - 1u;
    uint32_t idx = (uint32_t)q4_ocr_charlm6_hash64(key, lm->hdr.hash_seed) & mask;
    const uint32_t max_p = lm->hdr.max_probe;

    for (uint32_t p = 0u; p < max_p; p++) {
        uint64_t slot_key = 0ULL;
        memcpy(&slot_key, lm->keys_raw + (size_t)idx * sizeof(uint64_t), sizeof(uint64_t));
        if (slot_key == 0ULL) return false;
        if (slot_key == key) {
            *out_q = lm->vals_raw[idx];
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

float q4_ocr_charlm6_score_next(const q4_ocr_charlm6_t *lm,
                                const uint16_t *ctx,
                                uint32_t ctx_len,
                                uint16_t next_sym) {
    if (!lm) return 0.0f;
    if (next_sym == 0u || next_sym > lm->hdr.vocab_size) {
        return lm->hdr.unk_logp;
    }
    /* Numeral neutrality: all ASCII/Arabic-Indic digits share uniform -ln(10) so
     * acoustic CTC logits strictly govern numerals on invoices/tables/dates. */
    if (q4_ocr_charlm6_is_class_neutral(lm, next_sym)) {
        return Q4_OCR_CHARLM6_DIGIT_NEUTRAL_LOGP;
    }

    const uint32_t max_ord = lm->hdr.order;
    const bool bos_pad     = (lm->hdr.flags & Q4_OCR_CHARLM6_FLAG_BOS_PAD) != 0u;
    uint16_t win[Q4_OCR_CHARLM6_MAX_ORDER];
    uint32_t avail_ctx = 0u;

    if (bos_pad) {
        const uint32_t need_ctx = (max_ord > 1u) ? (max_ord - 1u) : 0u;
        const uint32_t use_ctx  = (ctx && ctx_len > 0u)
                                ? ((ctx_len < need_ctx) ? ctx_len : need_ctx)
                                : 0u;
        const uint32_t n_bos    = need_ctx - use_ctx;
        for (uint32_t i = 0u; i < n_bos; i++) win[i] = 0u;
        for (uint32_t i = 0u; i < use_ctx; i++) {
            const uint16_t s = ctx[ctx_len - use_ctx + i];
            const bool is_dig = q4_ocr_charlm6_is_class_neutral(lm, s);
            win[n_bos + i] = (!is_dig && s <= lm->hdr.vocab_size) ? s : 0u;
        }
        avail_ctx = need_ctx;
    } else if (ctx && ctx_len > 0u) {
        const uint32_t need_ctx = (max_ord > 1u) ? (max_ord - 1u) : 0u;
        const uint32_t use_ctx  = (ctx_len < need_ctx) ? ctx_len : need_ctx;
        for (uint32_t i = 0u; i < use_ctx; i++) {
            const uint16_t s = ctx[ctx_len - use_ctx + i];
            const bool is_dig = q4_ocr_charlm6_is_class_neutral(lm, s);
            win[i] = (!is_dig && s <= lm->hdr.vocab_size) ? s : 0u;
        }
        avail_ctx = use_ctx;
    }
    win[avail_ctx] = next_sym;

    const uint32_t start_ord = avail_ctx + 1u;
    uint32_t backoffs = 0u;
    for (uint32_t ord = start_ord; ord >= 1u; ord--) {
        const uint16_t *sub = &win[start_ord - ord];
        const uint64_t  key = q4_ocr_charlm6_pack_key(ord, sub);
        int8_t q = 0;
        if (charlm6_lookup_key(lm, key, &q)) {
            return q4_ocr_charlm6_dequant_logp(q, lm->hdr.logp_scale)
                 + (float)backoffs * lm->hdr.log_backoff;
        }
        backoffs++;
    }

    return lm->hdr.unk_logp + (float)backoffs * lm->hdr.log_backoff;
}

/* =========================================================================
 * 2. Bounded CTC Prefix Beam Search + CharLM6 Shallow Fusion (O(T * B * K))
 * ========================================================================= */

#define Q4_CTC_NEG_INF        (-1.0e30f)
#define Q4_CTC_HASH_BASIS     0xCBF29CE484222325ULL
#define Q4_CTC_HASH_PRIME     0x100000001B3ULL
#define Q4_CTC_CAND_HT_CAP    4096u /* > 3 * MAX_BEAM * (MAX_TOPK + 2) */

static inline float ctc_log_add(float a, float b) {
    if (a <= Q4_CTC_NEG_INF * 0.5f) return b;
    if (b <= Q4_CTC_NEG_INF * 0.5f) return a;
    if (a < b) {
        const float tmp = a;
        a = b;
        b = tmp;
    }
    const float diff = b - a;
    if (diff < -40.0f) return a;
    return a + log1pf(expf(diff));
}

typedef struct ctc_prefix_node {
    int32_t  parent;
    uint16_t sym;
    uint16_t len;
    float    peak_sum;
    uint64_t prefix_hash;
    uint16_t ctx[Q4_OCR_CHARLM6_MAX_ORDER - 1u]; /* last min(len, 5) symbols */
} ctc_prefix_node_t;

typedef struct ctc_beam_state {
    int32_t node_idx;
    float   log_p_b;
    float   log_p_nb;
    float   lm_score;
    float   total_score;
    float   last_p_max;
} ctc_beam_state_t;

typedef struct ctc_cand {
    int32_t  existing_node; /* >= 0 if already allocated in node pool, else -1 */
    int32_t  parent_node;   /* canonical parent node index (-1 for empty root) */
    uint16_t sym;           /* canonical last symbol (0 for empty root) */
    uint16_t len;           /* prefix length */
    uint64_t prefix_hash;
    float    log_p_b;
    float    log_p_nb;
    float    lm_score;
    float    total_score;
    float    peak_sum;
    float    last_p_max;
} ctc_cand_t;

static bool ctc_prefix_equal(const ctc_prefix_node_t *nodes,
                             int32_t pa, uint16_t sa,
                             int32_t pb, uint16_t sb,
                             uint16_t len) {
    if (len == 0u) return true;
    if (sa != sb) return false;
    while (pa != pb) {
        if (pa < 0 || pb < 0) return false;
        if (nodes[pa].sym != nodes[pb].sym) return false;
        pa = nodes[pa].parent;
        pb = nodes[pb].parent;
    }
    return true;
}

static uint32_t ctc_cand_find_or_insert(const ctc_prefix_node_t *nodes,
                                        ctc_cand_t *cands,
                                        uint32_t *n_cands,
                                        uint32_t max_cands,
                                        int32_t *ht_slots,
                                        uint16_t *ht_touched,
                                        uint32_t *n_touched,
                                        int32_t existing_node,
                                        int32_t parent_node,
                                        uint16_t sym,
                                        uint16_t len,
                                        uint64_t prefix_hash,
                                        float lm_score,
                                        float peak_sum) {
    const uint32_t mask = Q4_CTC_CAND_HT_CAP - 1u;
    uint32_t slot = (uint32_t)q4_ocr_charlm6_hash64(prefix_hash ^ ((uint64_t)len << 48), 0xA5A5u) & mask;

    for (uint32_t p = 0u; p < Q4_CTC_CAND_HT_CAP; p++) {
        const int32_t ci = ht_slots[slot];
        if (ci < 0) {
            if (*n_cands >= max_cands) return UINT32_MAX;
            const uint32_t idx = (*n_cands)++;
            cands[idx].existing_node = existing_node;
            cands[idx].parent_node   = parent_node;
            cands[idx].sym           = sym;
            cands[idx].len           = len;
            cands[idx].prefix_hash   = prefix_hash;
            cands[idx].log_p_b       = Q4_CTC_NEG_INF;
            cands[idx].log_p_nb      = Q4_CTC_NEG_INF;
            cands[idx].lm_score      = lm_score;
            cands[idx].total_score   = Q4_CTC_NEG_INF;
            cands[idx].peak_sum      = peak_sum;
            cands[idx].last_p_max    = 0.0f;
            ht_slots[slot]           = (int32_t)idx;
            ht_touched[(*n_touched)++] = (uint16_t)slot;
            return idx;
        }
        ctc_cand_t *c = &cands[ci];
        if (c->prefix_hash == prefix_hash && c->len == len &&
            ctc_prefix_equal(nodes, c->parent_node, c->sym, parent_node, sym, len)) {
            if (c->existing_node < 0 && existing_node >= 0) {
                c->existing_node = existing_node;
                c->parent_node   = parent_node;
            }
            return (uint32_t)ci;
        }
        slot = (slot + 1u) & mask;
    }
    return UINT32_MAX;
}

static bool ctc_cand_better(const ctc_cand_t *a, const ctc_cand_t *b) {
    if (a->total_score != b->total_score) return a->total_score > b->total_score;
    const float pa = ctc_log_add(a->log_p_b, a->log_p_nb);
    const float pb = ctc_log_add(b->log_p_b, b->log_p_nb);
    if (pa != pb) return pa > pb;
    if (a->len != b->len) return a->len < b->len;
    return a->prefix_hash < b->prefix_hash;
}

int q4_ocr_ctc_beam_search_charlm6(const float *logits,
                                   uint32_t valid_len,
                                   uint32_t n_classes,
                                   const q4_ocr_charlm6_t *lm_opt,
                                   const q4_ocr_beam_params_t *params_opt,
                                   uint16_t *out_ids,
                                   uint32_t out_cap,
                                   uint32_t *out_len,
                                   float *out_conf,
                                   float *out_score) {
    if (out_len)   *out_len   = 0u;
    if (out_conf)  *out_conf  = 0.0f;
    if (out_score) *out_score = 0.0f;

    if (!logits || !out_len || n_classes < 2u || n_classes - 1u > Q4_OCR_CHARLM6_MAX_VOCAB) {
        return Q4_OCR_ERR_ARG;
    }
    if (valid_len == 0u) {
        return Q4_OCR_OK;
    }
    if (valid_len > Q4_OCR_CHARLM6_MAX_SEQ_LEN) {
        return Q4_OCR_ERR_ARG;
    }
    if (out_cap > 0u && !out_ids) {
        return Q4_OCR_ERR_ARG;
    }
    if (lm_opt && lm_opt->hdr.vocab_size + 1u != n_classes) {
        return Q4_OCR_ERR_ARG;
    }

    float    alpha = lm_opt ? lm_opt->hdr.default_alpha : 0.0f;
    float    beta  = Q4_OCR_CHARLM6_DEFAULT_BETA;
    uint32_t B     = Q4_OCR_CHARLM6_DEFAULT_BEAM;
    uint32_t K     = Q4_OCR_CHARLM6_DEFAULT_TOPK;

    if (params_opt) {
        if (!isfinite(params_opt->alpha) || !isfinite(params_opt->beta)) {
            return Q4_OCR_ERR_ARG;
        }
        if (params_opt->alpha >= 0.0f) alpha = params_opt->alpha;
        beta = params_opt->beta;
        if (params_opt->beam_width > 0u) B = params_opt->beam_width;
        if (params_opt->top_k > 0u)      K = params_opt->top_k;
    }
    if (!lm_opt) alpha = 0.0f;
    if (B > Q4_OCR_CHARLM6_MAX_BEAM) B = Q4_OCR_CHARLM6_MAX_BEAM;
    if (K > Q4_OCR_CHARLM6_MAX_TOPK) K = Q4_OCR_CHARLM6_MAX_TOPK;
    if (K > n_classes - 1u)          K = n_classes - 1u;

    const size_t max_nodes = 1u + (size_t)valid_len * (size_t)B;
    const uint32_t max_cands = B * (K + 2u);
    if (max_cands >= Q4_CTC_CAND_HT_CAP) {
        return Q4_OCR_ERR_ARG;
    }

    ctc_prefix_node_t *nodes      = (ctc_prefix_node_t *)malloc(max_nodes * sizeof(*nodes));
    ctc_cand_t        *cands      = (ctc_cand_t *)malloc((size_t)max_cands * sizeof(*cands));
    float             *log_probs  = (float *)malloc((size_t)n_classes * sizeof(float));
    int32_t           *ht_slots   = (int32_t *)malloc(Q4_CTC_CAND_HT_CAP * sizeof(int32_t));
    uint16_t          *ht_touched = (uint16_t *)malloc(Q4_CTC_CAND_HT_CAP * sizeof(uint16_t));
    if (!nodes || !cands || !log_probs || !ht_slots || !ht_touched) {
        free(nodes);
        free(cands);
        free(log_probs);
        free(ht_slots);
        free(ht_touched);
        return Q4_OCR_ERR_OOM;
    }

    for (uint32_t i = 0u; i < Q4_CTC_CAND_HT_CAP; i++) ht_slots[i] = -1;

    /* Root node 0: empty prefix */
    nodes[0].parent      = -1;
    nodes[0].sym         = 0u;
    nodes[0].len         = 0u;
    nodes[0].peak_sum    = 0.0f;
    nodes[0].prefix_hash = Q4_CTC_HASH_BASIS;
    memset(nodes[0].ctx, 0, sizeof(nodes[0].ctx));
    size_t n_nodes = 1u;

    ctc_beam_state_t beams[Q4_OCR_CHARLM6_MAX_BEAM];
    beams[0].node_idx    = 0;
    beams[0].log_p_b     = 0.0f;
    beams[0].log_p_nb    = Q4_CTC_NEG_INF;
    beams[0].lm_score    = 0.0f;
    beams[0].total_score = 0.0f;
    beams[0].last_p_max  = 0.0f;
    uint32_t n_beams = 1u;

    uint16_t top_ids[Q4_OCR_CHARLM6_MAX_TOPK];
    float    top_lp[Q4_OCR_CHARLM6_MAX_TOPK];
    int rc = Q4_OCR_OK;

    for (uint32_t t = 0u; t < valid_len; t++) {
        const float *row = logits + (size_t)t * (size_t)n_classes;
        float mx = row[0];
        if (!isfinite(mx)) { rc = Q4_OCR_ERR_ARG; break; }
        for (uint32_t c = 1u; c < n_classes; c++) {
            const float v = row[c];
            if (!isfinite(v)) { rc = Q4_OCR_ERR_ARG; break; }
            if (v > mx) mx = v;
        }
        if (rc != Q4_OCR_OK) break;

        double sum_exp = 0.0;
        for (uint32_t c = 0u; c < n_classes; c++) {
            sum_exp += exp((double)(row[c] - mx));
        }
        if (!(sum_exp > 0.0) || !isfinite(sum_exp)) {
            rc = Q4_OCR_ERR_ARG;
            break;
        }
        const float lse = mx + (float)log(sum_exp);
        for (uint32_t c = 0u; c < n_classes; c++) {
            log_probs[c] = row[c] - lse;
        }

        /* Select top-K non-blank CTC classes (1 .. n_classes - 1) in O(C * K) */
        uint32_t n_top = 0u;
        for (uint32_t c = 1u; c < n_classes; c++) {
            const float lp = log_probs[c];
            if (n_top < K) {
                uint32_t pos = n_top++;
                while (pos > 0u && top_lp[pos - 1u] < lp) {
                    top_lp[pos]  = top_lp[pos - 1u];
                    top_ids[pos] = top_ids[pos - 1u];
                    pos--;
                }
                top_lp[pos]  = lp;
                top_ids[pos] = (uint16_t)c;
            } else if (lp > top_lp[K - 1u]) {
                uint32_t pos = K - 1u;
                while (pos > 0u && top_lp[pos - 1u] < lp) {
                    top_lp[pos]  = top_lp[pos - 1u];
                    top_ids[pos] = top_ids[pos - 1u];
                    pos--;
                }
                top_lp[pos]  = lp;
                top_ids[pos] = (uint16_t)c;
            }
        }

        const float lp_blank = log_probs[0];
        uint32_t n_cands   = 0u;
        uint32_t n_touched = 0u;

        for (uint32_t bi = 0u; bi < n_beams; bi++) {
            const ctc_beam_state_t  *bm   = &beams[bi];
            const ctc_prefix_node_t *nd   = &nodes[bm->node_idx];
            const float              p_all = ctc_log_add(bm->log_p_b, bm->log_p_nb);

            /* 1. Blank stay + same-symbol repeat stay on existing prefix */
            const uint32_t stay_ci = ctc_cand_find_or_insert(
                nodes, cands, &n_cands, max_cands,
                ht_slots, ht_touched, &n_touched,
                bm->node_idx, nd->parent, nd->sym, nd->len,
                nd->prefix_hash, bm->lm_score, nd->peak_sum);
            if (stay_ci == UINT32_MAX) { rc = Q4_OCR_ERR_OOM; break; }

            cands[stay_ci].log_p_b = ctc_log_add(cands[stay_ci].log_p_b, p_all + lp_blank);
            if (bm->last_p_max > cands[stay_ci].last_p_max) {
                cands[stay_ci].last_p_max = bm->last_p_max;
            }

            if (nd->sym != 0u && bm->log_p_nb > Q4_CTC_NEG_INF * 0.5f) {
                const float lp_rep = log_probs[nd->sym];
                const float pr_rep = expf(lp_rep);
                cands[stay_ci].log_p_nb = ctc_log_add(cands[stay_ci].log_p_nb,
                                                      bm->log_p_nb + lp_rep);
                if (pr_rep > cands[stay_ci].last_p_max) {
                    cands[stay_ci].last_p_max = pr_rep;
                }
            }

            /* 2. Extend prefix with top-K non-blank symbols */
            const uint32_t ctx_len = (nd->len < (Q4_OCR_CHARLM6_MAX_ORDER - 1u))
                                   ? (uint32_t)nd->len
                                   : (Q4_OCR_CHARLM6_MAX_ORDER - 1u);
            for (uint32_t ki = 0u; ki < n_top; ki++) {
                const uint16_t sym = top_ids[ki];
                const float    lp  = top_lp[ki];
                const float    src_lp = (sym == nd->sym) ? bm->log_p_b : p_all;
                if (src_lp <= Q4_CTC_NEG_INF * 0.5f) continue;

                const float lm_step = (lm_opt && alpha > 0.0f)
                                    ? (alpha * q4_ocr_charlm6_score_next(lm_opt, nd->ctx, ctx_len, sym))
                                    : 0.0f;
                const float new_lm   = bm->lm_score + lm_step + beta;
                const float new_psum = nd->peak_sum + bm->last_p_max;
                const uint64_t new_h = (nd->prefix_hash ^ (uint64_t)sym) * Q4_CTC_HASH_PRIME;
                const uint16_t new_l = (uint16_t)(nd->len + 1u);

                const uint32_t ext_ci = ctc_cand_find_or_insert(
                    nodes, cands, &n_cands, max_cands,
                    ht_slots, ht_touched, &n_touched,
                    -1, bm->node_idx, sym, new_l,
                    new_h, new_lm, new_psum);
                if (ext_ci == UINT32_MAX) { rc = Q4_OCR_ERR_OOM; break; }

                const float add_nb = src_lp + lp;
                const float prev_nb = cands[ext_ci].log_p_nb;
                cands[ext_ci].log_p_nb = ctc_log_add(prev_nb, add_nb);
                if (add_nb > prev_nb) {
                    cands[ext_ci].peak_sum = new_psum;
                }
                const float pr_sym = expf(lp);
                if (pr_sym > cands[ext_ci].last_p_max) {
                    cands[ext_ci].last_p_max = pr_sym;
                }
            }
            if (rc != Q4_OCR_OK) break;
        }

        /* Clear touched hash slots for next timestep */
        for (uint32_t i = 0u; i < n_touched; i++) {
            ht_slots[ht_touched[i]] = -1;
        }
        if (rc != Q4_OCR_OK) break;

        /* Score & select top-B candidates (deterministic partial selection) */
        for (uint32_t ci = 0u; ci < n_cands; ci++) {
            cands[ci].total_score = ctc_log_add(cands[ci].log_p_b, cands[ci].log_p_nb)
                                  + cands[ci].lm_score;
        }

        const uint32_t keep = (n_cands < B) ? n_cands : B;
        for (uint32_t i = 0u; i < keep; i++) {
            uint32_t best_j = i;
            for (uint32_t j = i + 1u; j < n_cands; j++) {
                if (ctc_cand_better(&cands[j], &cands[best_j])) {
                    best_j = j;
                }
            }
            if (best_j != i) {
                const ctc_cand_t tmp = cands[i];
                cands[i] = cands[best_j];
                cands[best_j] = tmp;
            }
        }

        /* Commit surviving top-B beams & allocate nodes only for new prefixes */
        n_beams = keep;
        for (uint32_t i = 0u; i < keep; i++) {
            const ctc_cand_t *c = &cands[i];
            int32_t nidx = c->existing_node;
            if (nidx < 0) {
                if (n_nodes >= max_nodes || c->parent_node < 0 ||
                    (size_t)c->parent_node >= n_nodes) {
                    rc = Q4_OCR_ERR_OOM;
                    break;
                }
                nidx = (int32_t)(n_nodes++);
                ctc_prefix_node_t *dst = &nodes[nidx];
                const ctc_prefix_node_t *par = &nodes[c->parent_node];
                dst->parent      = c->parent_node;
                dst->sym         = c->sym;
                dst->len         = c->len;
                dst->peak_sum    = c->peak_sum;
                dst->prefix_hash = c->prefix_hash;

                const uint32_t ctx_cap = Q4_OCR_CHARLM6_MAX_ORDER - 1u;
                const uint32_t p_clen  = (par->len < ctx_cap) ? (uint32_t)par->len : ctx_cap;
                if (p_clen < ctx_cap) {
                    for (uint32_t j = 0u; j < p_clen; j++) dst->ctx[j] = par->ctx[j];
                    dst->ctx[p_clen] = c->sym;
                    for (uint32_t j = p_clen + 1u; j < ctx_cap; j++) dst->ctx[j] = 0u;
                } else {
                    for (uint32_t j = 0u; j + 1u < ctx_cap; j++) dst->ctx[j] = par->ctx[j + 1u];
                    dst->ctx[ctx_cap - 1u] = c->sym;
                }
            }
            beams[i].node_idx    = nidx;
            beams[i].log_p_b     = c->log_p_b;
            beams[i].log_p_nb    = c->log_p_nb;
            beams[i].lm_score    = c->lm_score;
            beams[i].total_score = c->total_score;
            beams[i].last_p_max  = c->last_p_max;
        }
        if (rc != Q4_OCR_OK) break;
    }

    if (rc == Q4_OCR_OK && n_beams > 0u) {
        const ctc_beam_state_t  *best = &beams[0];
        const ctc_prefix_node_t *nd   = &nodes[best->node_idx];
        const uint32_t len = (uint32_t)nd->len;
        if (len > out_cap) {
            rc = Q4_OCR_ERR_ARG;
        } else {
            int32_t cur = best->node_idx;
            for (uint32_t pos = len; pos > 0u; pos--) {
                if (cur <= 0) { rc = Q4_OCR_ERR_FORMAT; break; }
                out_ids[pos - 1u] = nodes[cur].sym;
                cur = nodes[cur].parent;
            }
            if (rc == Q4_OCR_OK) {
                *out_len = len;
                if (out_conf) {
                    if (len > 0u) {
                        float mc = (nd->peak_sum + best->last_p_max) / (float)len;
                        if (mc < 0.0f) mc = 0.0f;
                        if (mc > 1.0f) mc = 1.0f;
                        *out_conf = mc;
                    } else {
                        *out_conf = 0.0f;
                    }
                }
                if (out_score) *out_score = best->total_score;
            }
        }
    }

    free(nodes);
    free(cands);
    free(log_probs);
    free(ht_slots);
    free(ht_touched);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
