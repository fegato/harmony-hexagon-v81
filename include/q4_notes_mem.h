/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_notes_mem.h — Zero-RAM-Overhead Bilingual Dynamic N-gram Editable User Memory
 *
 * Clean-room pure C11 modular library for 8 GB mobile devices (zero embedding
 * model RAM; < 2 MiB total RAM for 10,000 mixed EN+AR user notes; zero external
 * dependencies beyond libc + pthread):
 *   1. UTF-8 safe bilingual English + Arabic normalizer:
 *      - Lowercases ASCII ('A'-'Z' -> 'a'-'z') and Latin-1 uppercase.
 *      - Strips Arabic Tashkeel (U+064B..U+065F, U+0670) and Tatweel (U+0640).
 *      - Normalizes Alef forms (U+0622/0623/0625/0671 -> U+0627),
 *        Ta-Marbuta (U+0629 -> U+0647), Alef-Maksura (U+0649 -> U+064A),
 *        and Arabic-Indic / Extended digits (U+0660..0669, U+06F0..06F9 -> 0-9).
 *   2. Compact delta-varint inverted index over normalized word unigrams +
 *      UTF-8 character 3-grams (Arabic morphological prefix/suffix/root recall)
 *      with exact BM25 + IDF scoring across unigrams, bigrams, and char 3-grams,
 *      exact subject/key match boost, recency tie-break, and deterministic order.
 *   3. Full editable CRUD (put/edit/erase) + crash-safe CRC32 binary journal +
 *      true scrubbing erasure (volatile-zero in-memory strings before free and
 *      atomic temp+fsync+rename mode-0600 journal compaction removing all erased
 *      text from disk).
 *   4. Thread-safe concurrent readers + atomic writers via pthread_rwlock_t.
 *   5. Bounded UTF-8-safe prompt block packer (<user_notes>...</user_notes>)
 *      strictly enforcing max_bytes (never splitting a UTF-8 codepoint) and
 *      optional token_count_fn max_tokens callback.
 */

#ifndef Q4_NOTES_MEM_H
#define Q4_NOTES_MEM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Error Codes
 * ========================================================================= */

#define Q4_NOTES_DEFAULT_MAX_NOTES       65536u
#define Q4_NOTES_DEFAULT_MAX_NOTE_BYTES  16384u
#define Q4_NOTES_DEFAULT_BM25_K1         1.2f
#define Q4_NOTES_DEFAULT_BM25_B          0.75f

#define Q4_NOTES_JOURNAL_MAGIC_0         'Q'
#define Q4_NOTES_JOURNAL_MAGIC_1         '4'
#define Q4_NOTES_JOURNAL_MAGIC_2         'N'
#define Q4_NOTES_JOURNAL_MAGIC_3         'M'
#define Q4_NOTES_JOURNAL_VERSION         1u

typedef enum q4_notes_err_e {
    Q4_NOTES_OK            =  0,
    Q4_NOTES_ERR_INVAL     = -1,
    Q4_NOTES_ERR_NOMEM     = -2,
    Q4_NOTES_ERR_NOT_FOUND = -3,
    Q4_NOTES_ERR_FULL      = -4,
    Q4_NOTES_ERR_TOO_LARGE = -5,
    Q4_NOTES_ERR_IO        = -6,
    Q4_NOTES_ERR_CORRUPT   = -7,
    Q4_NOTES_ERR_LOCK      = -8
} q4_notes_err_t;

/* =========================================================================
 * Configuration & Public Structures
 * ========================================================================= */

typedef struct q4_notes_mem_s q4_notes_mem_t;

typedef struct q4_notes_opts_s {
    uint32_t max_notes;              /* 0 -> Q4_NOTES_DEFAULT_MAX_NOTES */
    uint32_t max_note_bytes;         /* 0 -> Q4_NOTES_DEFAULT_MAX_NOTE_BYTES */
    uint32_t auto_compact_dead;      /* auto-compact after N erases/edits (0 = off) */
    bool     sync_on_write;          /* fsync journal after every mutation */
    bool     compact_on_erase;       /* immediately compact journal on erase() */
    bool     allow_duplicate_subjects; /* false -> put() upserts matching normalized subject */
    bool     strict_replay;          /* true -> reject torn tail instead of trimming */
    float    bm25_k1;                /* <= 0 -> Q4_NOTES_DEFAULT_BM25_K1 */
    float    bm25_b;                 /* < 0  -> Q4_NOTES_DEFAULT_BM25_B */
} q4_notes_opts_t;

typedef struct q4_notes_hit_s {
    uint64_t id;
    double   score;
    uint32_t rev_seq;
    uint32_t updated_sec;
    uint16_t subj_len;
    uint16_t body_len;
    uint16_t tags_len;
    uint16_t _pad;
} q4_notes_hit_t;

typedef struct q4_note_copy_s {
    uint64_t id;
    uint32_t rev_seq;
    uint32_t updated_sec;
    char    *subject;                /* NUL-terminated copy; free via q4_notes_free_copy() */
    char    *body;                   /* NUL-terminated copy; free via q4_notes_free_copy() */
    char    *tags;                   /* NUL-terminated copy; free via q4_notes_free_copy() */
} q4_note_copy_t;

typedef struct q4_notes_stats_s {
    uint32_t live_notes;
    uint32_t total_slots;
    uint32_t rev_seq;
    uint32_t corrupt_tail_trimmed;   /* 1 if a torn tail record was recovered/trimmed on open */
    uint32_t live_post_blocks;
    uint32_t total_post_blocks;
    uint64_t ram_bytes_total;        /* exact total heap bytes owned by q4_notes_mem_t */
    uint64_t ram_bytes_text;         /* packed UTF-8 text arena bytes */
    uint64_t ram_bytes_slots;        /* slot table + id_map bytes */
    uint64_t ram_bytes_index;        /* inverted buckets + posting blocks + DF table bytes */
    uint64_t dead_text_bytes;        /* scrubbed dead bytes awaiting arena compaction */
    uint64_t journal_bytes;          /* current on-disk journal size (0 if in-memory only) */
} q4_notes_stats_t;

/* Optional caller-supplied token counter callback for q4_notes_pack_prompt(). */
typedef size_t (*q4_notes_token_count_fn)(const char *utf8, size_t len, void *user_ctx);

/* =========================================================================
 * Lifecycle API
 * ========================================================================= */

void q4_notes_default_opts(q4_notes_opts_t *opts);

/*
 * Open or create a durable notes store backed by journal_path (or purely
 * in-memory if journal_path == NULL or journal_path[0] == '\0').
 * Returns NULL on error (use q4_notes_open_ex() to inspect exact q4_notes_err_t).
 */
q4_notes_mem_t *q4_notes_open(const char *journal_path, const q4_notes_opts_t *opts);

int q4_notes_open_ex(const char *journal_path,
                     const q4_notes_opts_t *opts,
                     q4_notes_mem_t **out_mem);

/* Scrubs all in-memory note strings (volatile memset), closes journal, frees all RAM. */
void q4_notes_close(q4_notes_mem_t *mem);

/* =========================================================================
 * Editable CRUD & Atomic Compaction API (Thread-Safe: Write Lock)
 * ========================================================================= */

/*
 * Add a new note or update an existing live note whose normalized subject
 * matches (unless opts->allow_duplicate_subjects == true or subject is empty).
 * subject/body/tags may be NULL (treated as "").
 * out_id is write-only (may be NULL) and receives the assigned/updated note ID.
 */
int q4_notes_put(q4_notes_mem_t *mem,
                 const char *subject,
                 const char *body,
                 const char *tags,
                 uint64_t *out_id);

/*
 * Edit an existing live note by ID. Updates subject/body/tags, scrubs old
 * in-memory bytes, updates inverted index & exact DF counts, and journals record.
 */
int q4_notes_edit(q4_notes_mem_t *mem,
                  uint64_t id,
                  const char *new_subject,
                  const char *new_body,
                  const char *new_tags);

/*
 * True erasure: removes note from live inverted index, decrements exact DF
 * counts, volatile-zero overwrites in-memory text bytes, and journals ERASE
 * (or immediately compacts journal if opts->compact_on_erase == true).
 */
int q4_notes_erase(q4_notes_mem_t *mem, uint64_t id);

/*
 * Compacts in-memory text arena (volatile-zeroing old buffer before free) and
 * atomically rewrites the on-disk journal (temp file + mode 0600 + fsync +
 * rename + parent-dir fsync) containing ONLY live notes so zero erased bytes
 * remain anywhere on disk.
 */
int q4_notes_compact(q4_notes_mem_t *mem);

/* =========================================================================
 * Query, Lookup, Packing & Diagnostics API (Thread-Safe: Read Lock)
 * ========================================================================= */

int q4_notes_get(q4_notes_mem_t *mem, uint64_t id, q4_note_copy_t *out_note);

/* Scrubs and frees strings allocated inside q4_note_copy_t. */
void q4_notes_free_copy(q4_note_copy_t *note);

int q4_notes_query(q4_notes_mem_t *mem,
                   const char *query,
                   size_t top_k,
                   q4_notes_hit_t *out_hits,
                   size_t *out_count);

/*
 * Retrieves top-K relevant notes for query and packs a deterministic
 * "<user_notes>\n...\n</user_notes>" UTF-8 block into out_buf, strictly
 * respecting max_bytes (never splitting a multi-byte UTF-8 codepoint) and
 * optional token_count_fn <= max_tokens.
 */
int q4_notes_pack_prompt(q4_notes_mem_t *mem,
                         const char *query,
                         size_t top_k,
                         size_t max_bytes,
                         size_t max_tokens,
                         q4_notes_token_count_fn token_count_fn,
                         void *token_ctx,
                         char *out_buf,
                         size_t out_buf_cap,
                         size_t *out_len);

int q4_notes_get_stats(q4_notes_mem_t *mem, q4_notes_stats_t *out_stats);

/* =========================================================================
 * UTF-8 Bilingual Normalization & Journal Replay Utilities
 * ========================================================================= */

/*
 * Normalizes UTF-8 text (ASCII lowercase, Arabic Tashkeel/Tatweel removal,
 * Alef/Ta-Marbuta/Alef-Maksura & Arabic-Indic digit normalization, whitespace
 * collapsing). Always NUL-terminates when dst_cap > 0; returns written length
 * excluding NUL. Never splits a UTF-8 codepoint.
 */
size_t q4_notes_normalize_utf8(const char *src, size_t src_len,
                               char *dst, size_t dst_cap);

/*
 * Fail-closed binary journal buffer replay into an existing (typically empty)
 * in-memory q4_notes_mem_t instance. Validates header/record magic, version,
 * bounds, and per-record CRC32.
 */
int q4_notes_replay_buffer(q4_notes_mem_t *mem, const uint8_t *data, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* Q4_NOTES_MEM_H */
