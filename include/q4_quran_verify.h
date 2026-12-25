/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_quran_verify.h - Harmony V8 100%-Offline Canonical Hafs Uthmani Quran
 *                     Verification, Alignment & Lookup Engine (Pure ISO C11)
 *
 * Binary pack format: HQUR v1 (`.q4qr`, built by tools/build_quran_canonical_db.py
 * strictly from permissive Tanzil Uthmani XML, CC BY 3.0, verbatim + attribution
 * to https://tanzil.net). Zero external libraries (self-contained clean-room
 * RFC 1950/1951 zlib inflater + SHA-256 verification).
 *
 * Core capabilities:
 *   1. Fail-closed SHA-256 + Adler-32 + bounds-checked HQUR v1 loader (< 5 ms).
 *   2. Immutable in-memory dual-skeleton (Uthmani + Imla'ei) 3-gram & 2-gram
 *      inverted index (100% thread-safe lock-free concurrent reads after open).
 *   3. q4_quran_verify_text(): aligns OCR or LLM-quoted Arabic text via anchor
 *      voting + banded edit-distance DP, enforces strict base-letter similarity
 *      and runner-up ambiguity margins (failing closed with NOT_QURAN or
 *      AMBIGUOUS on non-Quran / repeated unanchored phrases), and returns:
 *        - 100.000% verbatim canonical Uthmani text from the verified pack
 *        - Exact (surah, ayah_start..ayah_end, word_start..word_end, madani_page, juz)
 *        - Exact per-word / per-harakah / per-waqf diff list
 *   4. O(1) canonical surah:ayah / range lookup & dual-skeleton BM25 (b=0.24)
 *      offline Arabic search across all 6,236 ayahs.
 */
#ifndef Q4_QURAN_VERIFY_H
#define Q4_QURAN_VERIFY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Limits
 * ========================================================================= */

#define Q4_HQUR_MAGIC_LE            0x52555148u /* "HQUR" */
#define Q4_HQUR_VERSION             1u
#define Q4_HQUR_FLAG_ZLIB           0x0001u
#define Q4_HQUR_HEADER_BYTES        64u
#define Q4_HQUR_MAX_RAW_BYTES       (16u * 1024u * 1024u)
#define Q4_HQUR_MAX_FILE_BYTES      (16u * 1024u * 1024u)

#define Q4_QURAN_VERIFY_MAX_DIFFS   256u
#define Q4_QURAN_VERIFY_TOKEN_CAP   128u

/* Optional verification flags */
#define Q4_QURAN_VERIFY_FLAG_NONE        0u
#define Q4_QURAN_VERIFY_FLAG_IGNORE_WAQF (1u << 0) /* Ignore missing/different Waqf in diff count */

/* =========================================================================
 * Verdicts & Diff Classifications
 * ========================================================================= */

typedef enum q4_quran_verify_verdict {
    Q4_QURAN_VERIFY_NOT_QURAN          = 0, /* Fail-closed: input is not Quran / below threshold */
    Q4_QURAN_VERIFY_AMBIGUOUS          = 1, /* Fail-closed: multiple equally-likely verse spans */
    Q4_QURAN_VERIFY_EXACT_MATCH        = 2, /* 100.000% word, letter, harakah & waqf exact match */
    Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF = 3  /* Verified Quran span with >= 1 exact diff item */
} q4_quran_verify_verdict_t;

typedef enum q4_quran_diff_kind {
    Q4_QURAN_DIFF_NONE         = 0,
    Q4_QURAN_DIFF_LETTER       = 1, /* Consonant / base-letter mismatch (e.g. ٱلسَّمَٰتِ -> ٱلسَّمَٰوَٰتِ) */
    Q4_QURAN_DIFF_HARAKAH      = 2, /* Diacritic / harakah / maddah / shadda / sukun mismatch */
    Q4_QURAN_DIFF_WAQF         = 3, /* Missing or wrong Waqf pause sign */
    Q4_QURAN_DIFF_MISSING_WORD = 4, /* Canonical word omitted in observed input */
    Q4_QURAN_DIFF_EXTRA_WORD   = 5  /* Spurious extra word inserted in observed input */
} q4_quran_diff_kind_t;

/* =========================================================================
 * Metadata, Lookup, Search & Verification Result Structs
 * ========================================================================= */

typedef struct q4_quran_surah_meta {
    uint16_t surah_num;        /* 1..114 */
    uint16_t ayah_count;       /* Exact canonical ayah count */
    uint32_t first_ayah_idx;   /* 0-based index into DB ayah array */
    uint8_t  revelation_place; /* 0 = Meccan, 1 = Medinan */
    uint8_t  bismillah_pre;    /* 0 for Surah 1 and 9; 1 for all others */
    uint8_t  revelation_order; /* 1..114 */
    uint16_t start_page;       /* 1..604 */
    uint16_t end_page;         /* 1..604 */
    char     name_en[24];      /* NUL-terminated English transliteration */
    char     name_ar[24];      /* NUL-terminated UTF-8 Arabic Surah name */
} q4_quran_surah_meta_t;

typedef struct q4_quran_ayah_view {
    uint16_t    surah;
    uint16_t    ayah;
    uint16_t    madani_page;
    uint8_t     juz;
    bool        has_sajdah;
    const char *text;      /* Pointer into immutable DB memory (valid while DB open) */
    size_t      text_len;
} q4_quran_ayah_view_t;

typedef struct q4_quran_word_diff {
    uint32_t             word_index;                         /* 1-based canonical word index in span */
    uint16_t             surah;                              /* Surah of canonical word */
    uint16_t             ayah;                               /* Ayah of canonical word */
    uint16_t             word_in_ayah;                       /* 1-based word index within ayah */
    q4_quran_diff_kind_t kind;
    char                 observed[Q4_QURAN_VERIFY_TOKEN_CAP];  /* Observed token (empty if missing) */
    char                 canonical[Q4_QURAN_VERIFY_TOKEN_CAP]; /* Exact canonical token (empty if extra) */
} q4_quran_word_diff_t;

typedef struct q4_quran_verify_result {
    q4_quran_verify_verdict_t verdict;
    bool                      verified;             /* true iff EXACT_MATCH or MISMATCH_WITH_DIFF */
    uint16_t                  surah;
    uint16_t                  surah_end;
    uint16_t                  ayah_start;
    uint16_t                  ayah_end;
    uint32_t                  word_start;           /* 1-based word index in ayah_start */
    uint32_t                  word_end;             /* 1-based word index in ayah_end */
    uint16_t                  madani_page;          /* Madani page of ayah_start */
    uint8_t                   juz;                  /* Juz of ayah_start */
    bool                      has_sajdah;           /* True if any matched ayah carries Sajdah */
    float                     base_similarity;      /* Skeleton similarity [0.0 .. 1.0] */
    uint32_t                  matched_words;
    uint32_t                  observed_word_count;
    uint32_t                  canonical_word_count;
    uint32_t                  candidate_count;      /* Number of close candidates (>1 => AMBIGUOUS) */

    char                     *canonical_text;       /* Heap-allocated verbatim canonical Uthmani UTF-8 */
    size_t                    canonical_text_len;

    q4_quran_word_diff_t     *diffs;                /* Heap-allocated array of diffs */
    size_t                    diff_count;
} q4_quran_verify_result_t;

typedef struct q4_quran_search_hit {
    uint16_t surah;
    uint16_t ayah;
    uint16_t madani_page;
    uint8_t  juz;
    bool     has_sajdah;
    float    score;
} q4_quran_search_hit_t;

typedef struct q4_quran_db_stats {
    uint16_t surah_count;
    uint32_t ayah_count;
    uint32_t word_count;
    uint16_t page_count;
    uint16_t sajdah_count;
    uint16_t juz_count;
    uint8_t  raw_payload_sha256[32];
} q4_quran_db_stats_t;

typedef struct q4_quran_db q4_quran_db_t;

/* =========================================================================
 * Core Pure-C11 Verifier & Lookup API
 * ========================================================================= */

/* Open and SHA-256-verify an HQUR v1 pack from disk or memory.
 * Returns non-NULL immutable thread-safe DB handle, or NULL on any error. */
q4_quran_db_t *q4_quran_db_open(const char *path);
q4_quran_db_t *q4_quran_db_open_memory(const uint8_t *pack_bytes, size_t pack_len);
void           q4_quran_db_close(q4_quran_db_t *db);

/* Pack metadata & CC BY 3.0 attribution accessors (thread-safe). */
void        q4_quran_db_get_stats(const q4_quran_db_t *db, q4_quran_db_stats_t *out);
const char *q4_quran_db_attribution(const q4_quran_db_t *db);
int         q4_quran_db_get_surah(const q4_quran_db_t *db, uint16_t surah, q4_quran_surah_meta_t *out);

/* O(1) canonical lookup by (surah, ayah). Returns 0 on success, -1 if not found. */
int q4_quran_db_lookup_ayah(const q4_quran_db_t *db,
                            uint16_t surah,
                            uint16_t ayah,
                            q4_quran_ayah_view_t *out);

/* Offline Arabic/Uthmani/Imla'ei dual-skeleton BM25 (b=0.24) search.
 * Returns 0 on success, -1 on invalid args. */
int q4_quran_db_search(const q4_quran_db_t *db,
                       const char *query_utf8,
                       size_t query_len,
                       size_t top_k,
                       q4_quran_search_hit_t *out_hits,
                       size_t *out_count);

/* Initialize / release verification result container. */
void q4_quran_verify_result_init(q4_quran_verify_result_t *res);
void q4_quran_verify_result_free(q4_quran_verify_result_t *res);

/* Align and verify observed Arabic/OCR/LLM text against canonical Hafs Uthmani.
 * Returns 0 on success (inspect out->verdict), -1 on invalid args or OOM,
 * or -2 fail-closed if input exceeds the 512-word verification limit
 * (in which case out->verdict == Q4_QURAN_VERIFY_NOT_QURAN, out->verified == false). */
int q4_quran_verify_text(const q4_quran_db_t *db,
                         const char *utf8_text,
                         size_t utf8_len,
                         uint32_t flags,
                         q4_quran_verify_result_t *out);

/* String helpers for verdicts & diff kinds (always return non-NULL static strings). */
const char *q4_quran_verify_verdict_str(q4_quran_verify_verdict_t verdict);
const char *q4_quran_diff_kind_str(q4_quran_diff_kind_t kind);

/* =========================================================================
 * Harmony V8 HTTP Endpoint Integration (implemented in src/q4_v8_endpoints.c)
 * ========================================================================= */

struct q4_v8_endpoints;
struct q4_v8_ep_resp;

/* Configure canonical HQUR v1 pack path or in-memory pack on q4_v8_endpoints_t.
 * Thread-safe; lazy-loaded on first verify/lookup call when set by path. */
int  q4_v8_endpoints_set_quran_db(struct q4_v8_endpoints *ep, const char *quran_db_path);
int  q4_v8_endpoints_set_quran_db_memory(struct q4_v8_endpoints *ep,
                                         const uint8_t *pack_bytes,
                                         size_t pack_len);
void q4_v8_endpoints_apply_quran_env(struct q4_v8_endpoints *ep);

/* Parse optional `--quran-db <path>` CLI argument cleanly (returns 1 if found,
 * 0 if absent, -1 if `--quran-db` is missing its path argument). */
int  q4_v8_endpoints_parse_quran_cli_arg(int argc, char **argv, const char **out_quran_db_path);

/* POST /v1/harmony/quran/verify
 * Input JSON: {"text":"<arabic utf8>", "ignore_waqf":false, "include_tajweed":false}
 * Output JSON: verdict, verified, surah, ayah_start/end, word_start/end, madani_page,
 *              juz, canonical_text, diffs[], attribution (plus optional tajweed). */
int q4_v8_ep_handle_quran_verify(struct q4_v8_endpoints *ep,
                                 const char *req_body,
                                 size_t req_len,
                                 struct q4_v8_ep_resp *out);

/* GET/POST /v1/harmony/quran/lookup
 * Supports ?ref=2:255 | ?ref=2:255-256 | ?surah=2&ayah=255 | ?q=<arabic>&top_k=5
 * or JSON {"ref":"2:255"} | {"surah":2,"ayah":255,"ayah_end":256} | {"query":"...","top_k":5}. */
int q4_v8_ep_handle_quran_lookup(struct q4_v8_endpoints *ep,
                                 const char *query_str,
                                 const char *req_body,
                                 size_t req_len,
                                 struct q4_v8_ep_resp *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_QURAN_VERIFY_H */
