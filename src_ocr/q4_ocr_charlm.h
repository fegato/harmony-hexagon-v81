/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_charlm.h — Optional Phase-2 6-Gram Arabic Character LM Binary Trailer
 *                   (Q4CLM601) & Bounded CTC Prefix Beam Search Shallow Fusion
 *
 * Strictly opt-in (default OFF in q4_ocr_opts_t & q4-ocr CLI) so existing
 * Q4OCR001 packs and the 0.069% CER greedy CTC path remain 100% bit-identical.
 */

#ifndef Q4_OCR_CHARLM_H
#define Q4_OCR_CHARLM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Q4CLM601 Binary Trailer / Section Format (64B-Aligned, Zero-Copy mmap)
 * ========================================================================= */

#define Q4_OCR_CHARLM6_MAGIC           "Q4CLM601"
#define Q4_OCR_CHARLM6_VERSION         1u
#define Q4_OCR_CHARLM6_SHA256_BYTES    32u

#define Q4_OCR_CHARLM6_MAX_ORDER       6u
#define Q4_OCR_CHARLM6_MAX_VOCAB       1023u
#define Q4_OCR_CHARLM6_MIN_CAP         16u
#define Q4_OCR_CHARLM6_MAX_CAP         (1u << 24) /* 16M slots (~144 MB safety cap) */
#define Q4_OCR_CHARLM6_MAX_PROBE       64u        /* Guaranteed O(1) bounded probe */

#define Q4_OCR_CHARLM6_MAX_BEAM        32u
#define Q4_OCR_CHARLM6_MAX_TOPK        32u
#define Q4_OCR_CHARLM6_MAX_SEQ_LEN     4096u      /* Max CTC timesteps per line */

#define Q4_OCR_CHARLM6_FLAG_BOS_PAD    (1u << 0)  /* Prepend BOS (0) context up to order-1 */
#define Q4_OCR_CHARLM6_FLAG_SHA256     (1u << 1)  /* Mandatory trailing 32B SHA-256 */

#define Q4_OCR_CHARLM6_DEFAULT_ALPHA      0.09f
#define Q4_OCR_CHARLM6_DEFAULT_BETA       0.0f
#define Q4_OCR_CHARLM6_DEFAULT_BEAM       8u
#define Q4_OCR_CHARLM6_DEFAULT_TOPK       8u
#define Q4_OCR_CHARLM6_DEFAULT_MEAN_THR   0.96f
#define Q4_OCR_CHARLM6_DEFAULT_MIN_THR    0.78f
#define Q4_OCR_CHARLM6_DIGIT_NEUTRAL_LOGP (-2.3025851f) /* -ln(10): uniform across 0..9 / ٠..٩ / ۰..۹ */

/* Fixed 128-byte little-endian header (naturally aligned, zero implicit padding).
 * Layout:
 *   [0 .. 127]                 q4_ocr_charlm6_header_t (128 B)
 *   [keys_offset ..]           64B-aligned uint64_t keys[table_cap]
 *   [vals_offset ..]           64B-aligned int8_t   q_logp[table_cap]
 *   [total_bytes - 32 ..]      SHA-256(trailer[0 .. total_bytes - 32))
 *
 * Lossless 64-bit n-gram key (1..6-gram Arabic characters + tashkeel, 0 collisions):
 *   bits [63:60] = order in [1..6] (0 reserved as empty-slot sentinel)
 *   bits [10*i + 9 : 10*i] = syms[i] (0 = BOS '^', 1..vocab_size = CTC class ID)
 *
 * Quantized int8 log-probability (natural log, strictly <= 0.0f):
 *   log_p = (q == 127) ? 0.0f : -((float)(127 - (int32_t)q) * logp_scale)
 */
typedef struct q4_ocr_charlm6_header {
    char     magic[8];          /*   0: "Q4CLM601" (not NUL-terminated) */
    uint32_t version;           /*   8: Q4_OCR_CHARLM6_VERSION (1) */
    uint32_t flags;             /*  12: Q4_OCR_CHARLM6_FLAG_* (SHA256 mandatory) */
    uint64_t total_bytes;       /*  16: exact trailer size including 32B SHA-256 */

    uint32_t order;             /*  24: max n-gram order in [1..6] */
    uint32_t vocab_size;        /*  28: alphabet count (n_classes - 1), [1..1023] */
    uint32_t table_cap;         /*  32: power-of-2 hash capacity [16..MAX_CAP] */
    uint32_t num_entries;       /*  36: populated entries (strictly < table_cap) */
    uint32_t max_probe;         /*  40: bounded linear probe steps [1..64], <= table_cap */
    uint32_t hash_seed;         /*  44: SplitMix64 seed */

    float    logp_scale;        /*  48: > 0 && <= 1.0 (e.g. 0.0625f -> [-15.9375, 0]) */
    float    log_backoff;       /*  52: stupid-backoff penalty <= 0 (e.g. ln(0.4)) */
    float    unk_logp;          /*  56: unigram fallback log-prob <= 0 */
    float    default_alpha;     /*  60: recommended LM shallow-fusion weight >= 0 */

    uint64_t keys_offset;       /*  64: 64B-aligned byte offset of keys[table_cap] */
    uint64_t vals_offset;       /*  72: 64B-aligned byte offset of q_logp[table_cap] */
    uint32_t order_counts[6];   /*  80: per-order counts (1..6); sum == num_entries */
    uint8_t  reserved[24];      /* 104: zero-filled */
} q4_ocr_charlm6_header_t;

_Static_assert(sizeof(q4_ocr_charlm6_header_t) == 128,
               "q4_ocr_charlm6_header_t must be 128 bytes");

/* Deterministic lossless key packer, SplitMix64 mixer, and int8 log-prob codec */
static inline uint64_t q4_ocr_charlm6_pack_key(uint32_t order, const uint16_t *syms) {
    if (order == 0u || order > Q4_OCR_CHARLM6_MAX_ORDER || !syms) return 0ULL;
    uint64_t key = ((uint64_t)order) << 60;
    for (uint32_t i = 0u; i < order; i++) {
        key |= ((uint64_t)(syms[i] & 0x3FFu)) << (i * 10u);
    }
    return key;
}

static inline uint64_t q4_ocr_charlm6_hash64(uint64_t x, uint32_t seed) {
    x ^= (uint64_t)seed * 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline int8_t q4_ocr_charlm6_quantize_logp(float logp, float logp_scale) {
    if (logp >= 0.0f) return (int8_t)127;
    if (!(logp_scale > 0.0f)) return (int8_t)-128;
    const float steps_f = (-logp) / logp_scale;
    if (!(steps_f >= 0.0f)) return (int8_t)127;
    if (steps_f >= 255.0f) return (int8_t)-128;
    const int32_t steps = (int32_t)(steps_f + 0.5f);
    int32_t q = 127 - steps;
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

static inline float q4_ocr_charlm6_dequant_logp(int8_t q, float logp_scale) {
    if (q == (int8_t)127) return 0.0f;
    return -((float)(127 - (int32_t)q) * logp_scale);
}

/* =========================================================================
 * 2. Runtime Handle, Lookup & Bounded CTC Prefix Beam Search API
 * ========================================================================= */

typedef struct q4_ocr_charlm6 q4_ocr_charlm6_t;

typedef struct q4_ocr_beam_params {
    float    alpha;       /* LM shallow-fusion weight (>= 0.0f; < 0.0f => trailer default) */
    float    beta;        /* Character insertion bonus (typically 0.0f) */
    uint32_t beam_width;  /* Active beams B (1..Q4_OCR_CHARLM6_MAX_BEAM, 0 => 8) */
    uint32_t top_k;       /* Top-K non-blank CTC candidates per frame (1..MAX_TOPK, 0 => 8) */
} q4_ocr_beam_params_t;

/* Parse & SHA-256 verify a Q4CLM601 trailer inside caller-owned memory (zero-copy).
 * Caller must keep [data, data + len) alive until q4_ocr_charlm6_free().
 * When expected_n_classes > 0, requires hdr.vocab_size + 1 == expected_n_classes. */
int  q4_ocr_charlm6_parse_mem(const uint8_t *data,
                              size_t len,
                              uint32_t expected_n_classes,
                              q4_ocr_charlm6_t **out_lm);

/* Load & SHA-256 verify a standalone Q4CLM601 trailer file via read-only mmap. */
int  q4_ocr_charlm6_load_file(const char *path,
                              uint32_t expected_n_classes,
                              q4_ocr_charlm6_t **out_lm);

void q4_ocr_charlm6_free(q4_ocr_charlm6_t *lm);

bool q4_ocr_charlm6_get_header(const q4_ocr_charlm6_t *lm,
                               q4_ocr_charlm6_header_t *out_hdr);

/* Mark ASCII (0..9), Arabic-Indic (U+0660..U+0669), and Extended Arabic-Indic
 * (U+06F0..U+06F9) numeral classes from the model alphabet as LM-neutral so
 * CharLM6 shallow fusion never swaps numerals on degraded invoice/table scans. */
void q4_ocr_charlm6_set_neutral_digits_from_alphabet(q4_ocr_charlm6_t *lm,
                                                     const char *const *alphabet,
                                                     uint32_t n_alphabet);
bool q4_ocr_charlm6_is_class_neutral(const q4_ocr_charlm6_t *lm, uint16_t class_id);

/* Score natural log P_LM(next_sym | ctx[0..ctx_len-1]) via longest-order match
 * with stupid backoff. Returns 0.0f if lm == NULL. */
float q4_ocr_charlm6_score_next(const q4_ocr_charlm6_t *lm,
                                const uint16_t *ctx,
                                uint32_t ctx_len,
                                uint16_t next_sym);

/* Bounded CTC prefix beam search + optional CharLM6 shallow fusion over logits[T, C].
 * Fast O(T * (C + B * K)) over top-K non-blank CTC classes per timestep. */
int q4_ocr_ctc_beam_search_charlm6(const float *logits,
                                   uint32_t valid_len,
                                   uint32_t n_classes,
                                   const q4_ocr_charlm6_t *lm_opt,
                                   const q4_ocr_beam_params_t *params_opt,
                                   uint16_t *out_ids,
                                   uint32_t out_cap,
                                   uint32_t *out_len,
                                   float *out_conf,
                                   float *out_score);

#ifdef __cplusplus
}
#endif

#endif /* Q4_OCR_CHARLM_H */
