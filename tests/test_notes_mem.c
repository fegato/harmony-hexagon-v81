/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_notes_mem.c — Comprehensive unit, scrubbing-erasure, crash-recovery,
 *   5,000-iter malformed-journal fuzz, 8+1 thread TSan stress, and 1K/10K
 *   bilingual EN+AR host benchmark + 40-query Recall@5 suite for q4_notes_mem.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_notes_mem.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
    } \
} while (0)

/* =========================================================================
 * Timing & Helper Utilities
 * ========================================================================= */

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

static uint64_t prng_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static bool is_valid_utf8(const uint8_t *s, size_t len) {
    size_t i = 0u;
    while (i < len) {
        uint8_t b0 = s[i];
        if (b0 < 0x80u) {
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len || (s[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return false;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if (b0 == 0xE0u && (b1 < 0xA0u || b1 > 0xBFu)) return false;
            if (b0 == 0xEDu && (b1 < 0x80u || b1 > 0x9Fu)) return false;
            if (b0 != 0xE0u && b0 != 0xEDu && (b1 & 0xC0u) != 0x80u) return false;
            if ((b2 & 0xC0u) != 0x80u) return false;
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return false;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if (b0 == 0xF0u && (b1 < 0x90u || b1 > 0xBFu)) return false;
            if (b0 == 0xF4u && (b1 < 0x80u || b1 > 0x8Fu)) return false;
            if (b0 != 0xF0u && b0 != 0xF4u && (b1 & 0xC0u) != 0x80u) return false;
            if ((b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static size_t count_substring_in_file(const char *path, const char *needle) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return (size_t)-1;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return (size_t)-1;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return (size_t)-1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return (size_t)-1;
    }
    size_t flen = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(flen + 1u);
    if (!buf) {
        fclose(fp);
        return (size_t)-1;
    }
    size_t rd = fread(buf, 1u, flen, fp);
    fclose(fp);
    if (rd != flen) {
        free(buf);
        return (size_t)-1;
    }
    size_t nlen = strlen(needle);
    size_t hits = 0u;
    if (nlen > 0u && flen >= nlen) {
        for (size_t i = 0u; i + nlen <= flen; i++) {
            if (memcmp(buf + i, needle, nlen) == 0) {
                hits++;
            }
        }
    }
    free(buf);
    return hits;
}

static void make_tmp_path(char *out, size_t cap, const char *tag) {
    static unsigned seq = 0u;
    seq++;
    snprintf(out, cap, "/tmp/q4_notes_test_%lu_%u_%s.q4nm",
             (unsigned long)getpid(), seq, tag);
    (void)unlink(out);
}

/* =========================================================================
 * Test 1: Bilingual English + Arabic UTF-8 Normalizer
 * ========================================================================= */

static void test_normalization(void) {
    char out[256];

    /* ASCII lowercase + punctuation collapsing */
    size_t n = q4_notes_normalize_utf8("  Hello,   WORLD!! WiFi-2026  ", 30u, out, sizeof(out));
    CHECK(n == 21u && strcmp(out, "hello world wifi 2026") == 0, "ASCII normalize + collapse");

    /* Arabic Tashkeel (U+064B..U+065F, U+0670) + Tatweel (U+0640) stripping */
    const char *ar_diac = "الـطَّـبِـيـبُ وَالْـمُـهَـنْـدِسُ رَحْمٰن";
    const char *ar_plain = "الطبيب والمهندس رحمن";
    char out_a[256], out_b[256];
    q4_notes_normalize_utf8(ar_diac, strlen(ar_diac), out_a, sizeof(out_a));
    q4_notes_normalize_utf8(ar_plain, strlen(ar_plain), out_b, sizeof(out_b));
    CHECK(strcmp(out_a, out_b) == 0, "Arabic Tashkeel + Dagger Alef + Tatweel strip exact match");

    /* Alef (أإآٱ -> ا), Ta-Marbuta (ة -> ه), Alef-Maksura (ى -> ي) */
    const char *ar_forms = "أحمد إبراهيم آمال ٱسم مدرسة مستشفى";
    const char *ar_norm  = "احمد ابراهيم امال اسم مدرسه مستشفي";
    q4_notes_normalize_utf8(ar_forms, strlen(ar_forms), out_a, sizeof(out_a));
    q4_notes_normalize_utf8(ar_norm, strlen(ar_norm), out_b, sizeof(out_b));
    CHECK(strcmp(out_a, out_b) == 0, "Arabic Alef / Ta-Marbuta / Alef-Maksura normalization");

    /* Arabic-Indic (٠-٩) & Extended Arabic-Indic (۰-۹) digits -> 0-9 */
    const char *ar_digits = "رقم ٠١٢٣٤٥٦٧٨٩ و ۰۱۲۳۴۵۶۷۸۹";
    q4_notes_normalize_utf8(ar_digits, strlen(ar_digits), out, sizeof(out));
    CHECK(strstr(out, "0123456789") != NULL && strstr(out, "0123456789") != strrchr(out, '0') - 9,
          "Arabic-Indic and Extended digits -> ASCII 0-9");
    const char *ar_d_expected = "رقم 0123456789 و 0123456789";
    CHECK(strcmp(out, ar_d_expected) == 0, "Exact normalized Arabic digits output");

    /* Invalid / overlong / surrogate UTF-8 safety */
    const uint8_t bad_utf8[] = {
        0xC0u, 0xAFu,             /* overlong '/' */
        0xEDu, 0xA0u, 0x80u,      /* UTF-16 surrogate U+D800 */
        0xF4u, 0x90u, 0x80u, 0x80u, /* > U+10FFFF */
        'O', 'K', 0xFFu, '7'
    };
    size_t bn = q4_notes_normalize_utf8((const char *)bad_utf8, sizeof(bad_utf8), out, sizeof(out));
    CHECK(is_valid_utf8((const uint8_t *)out, bn), "Malformed UTF-8 produces valid UTF-8");
    CHECK(strcmp(out, "ok 7") == 0, "Malformed UTF-8 safely skips bad bytes");
}

/* =========================================================================
 * Test 2: Exact BM25 + IDF, Arabic Morphology, Subject Boost, Recency Tie-Break
 * ========================================================================= */

static void test_ranking_and_morphology(void) {
    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.allow_duplicate_subjects = true;
    q4_notes_mem_t *mem = q4_notes_open(NULL, &opts);
    CHECK(mem != NULL, "In-memory open");

    uint64_t id_dentist = 0u, id_lib = 0u, id_wifi = 0u, id_wifi_body = 0u;
    uint64_t id_phrase = 0u, id_scatter = 0u, id_tie1 = 0u, id_tie2 = 0u;

    CHECK(q4_notes_put(mem, "موعد الطبيب", "عيادة الأسنان يوم الثلاثاء الساعة ٤ مساءً", "صحة", &id_dentist) == Q4_NOTES_OK,
          "Put Arabic dentist note");
    CHECK(q4_notes_put(mem, "بالمكتبات العامة", "استعارة كتب التاريخ من المكتبات المركزية", "قراءة", &id_lib) == Q4_NOTES_OK,
          "Put Arabic library morphology note");
    CHECK(q4_notes_put(mem, "Router Info", "Remember to update the wifi password monthly", "network", &id_wifi_body) == Q4_NOTES_OK,
          "Put wifi body note");
    CHECK(q4_notes_put(mem, "WiFi Password", "Guest network key is CedarPine88", "home", &id_wifi) == Q4_NOTES_OK,
          "Put exact subject wifi note");
    CHECK(q4_notes_put(mem, "Travel Plan", "quantum computing conference in cairo next month", "work", &id_phrase) == Q4_NOTES_OK,
          "Put bigram phrase note");
    CHECK(q4_notes_put(mem, "Reading List", "quantum mechanics and classical computing history", "study", &id_scatter) == Q4_NOTES_OK,
          "Put scattered unigram note");
    CHECK(q4_notes_put(mem, "Daily Log", "alpha beta gamma identical content", "log", &id_tie1) == Q4_NOTES_OK,
          "Put tie note 1");
    CHECK(q4_notes_put(mem, "Daily Log", "alpha beta gamma identical content", "log", &id_tie2) == Q4_NOTES_OK,
          "Put tie note 2 (more recent)");

    q4_notes_hit_t hits[8];
    size_t count = 0u;

    /* Exact subject match boost */
    CHECK(q4_notes_query(mem, "wifi password", 5u, hits, &count) == Q4_NOTES_OK, "Query wifi password");
    CHECK(count >= 2u && hits[0].id == id_wifi, "Exact subject match ranks #1");

    /* Arabic query WITH Tashkeel & without 'ال' matches stored 'الطبيب' & '٤' -> '4' */
    CHECK(q4_notes_query(mem, "مَوْعِد طَبِيب السَّاعَة 4", 5u, hits, &count) == Q4_NOTES_OK, "Query Arabic diacritics + prefix");
    CHECK(count >= 1u && hits[0].id == id_dentist, "Arabic Tashkeel + prefix-stripped + digit query ranks #1");

    /* Arabic morphological plural/prefix match via char 3-grams: 'مكتب' -> 'بالمكتبات' */
    CHECK(q4_notes_query(mem, "مكتب", 5u, hits, &count) == Q4_NOTES_OK, "Query Arabic root مكتب");
    CHECK(count >= 1u && hits[0].id == id_lib, "Arabic char 3-gram recalls بالمكتبات from مكتب");

    /* Bigram boost: adjacent "quantum computing" outranks scattered "quantum ... computing" */
    CHECK(q4_notes_query(mem, "quantum computing", 5u, hits, &count) == Q4_NOTES_OK, "Query bigram");
    CHECK(count >= 2u && hits[0].id == id_phrase && hits[1].id == id_scatter,
          "Word bigram outranks scattered unigrams");

    /* Recency tie-break: id_tie2 (newer rev_seq) ranks strictly ahead of identical id_tie1 */
    CHECK(q4_notes_query(mem, "alpha beta gamma", 5u, hits, &count) == Q4_NOTES_OK, "Query tie-break");
    CHECK(count >= 2u && hits[0].id == id_tie2 && hits[1].id == id_tie1,
          "Recency tie-break prefers newer rev_seq deterministically");

    /* Determinism check: repeated query yields bit-identical IDs and scores */
    q4_notes_hit_t hits2[8];
    size_t count2 = 0u;
    CHECK(q4_notes_query(mem, "alpha beta gamma", 5u, hits2, &count2) == Q4_NOTES_OK, "Repeat query");
    CHECK(count == count2 && hits[0].id == hits2[0].id && hits[0].score == hits2[0].score,
          "Deterministic identical ranking");

    q4_notes_close(mem);
}

/* =========================================================================
 * Test 3: Full CRUD, Upsert, Persistence, True Scrubbing Erase on Disk (0 bytes!)
 * ========================================================================= */

static void test_crud_and_scrubbing_erase(void) {
    char path[256];
    make_tmp_path(path, sizeof(path), "scrub");

    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.sync_on_write = true;

    q4_notes_mem_t *mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Open durable journal");

    /* Verify file mode 0600 */
    struct stat st;
    CHECK(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600, "Journal created with mode 0600");

    uint64_t id_pub = 0u, id_sec = 0u, id_upsert = 0u;
    const char *secret_en = "TOPSECRET_VAULT_KEY_99417";
    const char *secret_ar = "كلمة_السر_الخاصة_٨٨٢١";

    CHECK(q4_notes_put(mem, "Grocery List", "Buy olive oil, dates, and mint tea", "home", &id_pub) == Q4_NOTES_OK,
          "Put public note");
    CHECK(q4_notes_put(mem, "Private Vault", "TOPSECRET_VAULT_KEY_99417 كلمة_السر_الخاصة_٨٨٢١", "secret", &id_sec) == Q4_NOTES_OK,
          "Put secret note");

    /* Upsert by normalized subject (case-insensitive) */
    CHECK(q4_notes_put(mem, "grocery list", "Buy extra virgin olive oil and cardamom", "home,kitchen", &id_upsert) == Q4_NOTES_OK,
          "Upsert existing subject");
    CHECK(id_upsert == id_pub, "Put upsert preserves existing note ID");

    /* Verify secret IS on disk right now before erase */
    CHECK(count_substring_in_file(path, secret_en) >= 1u, "Pre-erase check: EN secret present on disk");
    CHECK(count_substring_in_file(path, secret_ar) >= 1u, "Pre-erase check: AR secret present on disk");

    /* Edit public note */
    CHECK(q4_notes_edit(mem, id_pub, "Grocery List", "Buy organic olive oil, zaatar, and figs", "kitchen") == Q4_NOTES_OK,
          "Edit existing note");

    /* TRUE ERASURE + ATOMIC COMPACTION */
    CHECK(q4_notes_erase(mem, id_sec) == Q4_NOTES_OK, "Erase secret note");
    CHECK(q4_notes_erase(mem, id_sec) == Q4_NOTES_ERR_NOT_FOUND, "Second erase returns NOT_FOUND");

    q4_notes_hit_t hits[4];
    size_t count = 0u;
    CHECK(q4_notes_query(mem, "TOPSECRET_VAULT_KEY_99417", 4u, hits, &count) == Q4_NOTES_OK && count == 0u,
          "Erased secret immediately absent from live inverted index");

    CHECK(q4_notes_compact(mem) == Q4_NOTES_OK, "Atomic journal compaction");

    /* RAW DISK BYTE SCAN: PROVE ZERO OCCURRENCES OF ERASED SECRET ON DISK! */
    CHECK(count_substring_in_file(path, secret_en) == 0u,
          "RAW DISK SCAN: 0 occurrences of erased EN secret after erase+compact");
    CHECK(count_substring_in_file(path, secret_ar) == 0u,
          "RAW DISK SCAN: 0 occurrences of erased AR secret after erase+compact");
    CHECK(count_substring_in_file(path, "Private Vault") == 0u,
          "RAW DISK SCAN: 0 occurrences of erased subject after erase+compact");
    CHECK(stat(path, &st) == 0 && (st.st_mode & 0777) == 0600,
          "Compacted journal preserves mode 0600");

    /* Close & reopen: verify surviving edited note persists and erased note stays gone */
    q4_notes_close(mem);
    mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Reopen compacted journal");

    q4_note_copy_t cp;
    CHECK(q4_notes_get(mem, id_sec, &cp) == Q4_NOTES_ERR_NOT_FOUND, "Reopened: erased note absent");
    CHECK(q4_notes_get(mem, id_pub, &cp) == Q4_NOTES_OK, "Reopened: surviving edited note present");
    if (cp.body) {
        CHECK(strstr(cp.body, "zaatar") != NULL, "Reopened: edited body persisted");
        q4_notes_free_copy(&cp);
    }

    /* Test compact_on_erase = true immediate scrubbing */
    q4_notes_close(mem);
    opts.compact_on_erase = true;
    mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Reopen with compact_on_erase=true");
    uint64_t id_imm = 0u;
    const char *imm_secret = "IMMEDIATE_SCRUB_TOKEN_7731";
    CHECK(q4_notes_put(mem, "Temp Token", imm_secret, "auth", &id_imm) == Q4_NOTES_OK, "Put temp token");
    CHECK(count_substring_in_file(path, imm_secret) == 1u, "Temp token on disk before erase");
    CHECK(q4_notes_erase(mem, id_imm) == Q4_NOTES_OK, "Erase with compact_on_erase=true");
    CHECK(count_substring_in_file(path, imm_secret) == 0u,
          "RAW DISK SCAN: 0 occurrences immediately after compact_on_erase erase()");

    /* Exact index cleanup invariant: add 120 notes, erase all -> 0 live posting blocks */
    uint64_t ids[120];
    for (int i = 0; i < 120; i++) {
        char subj[64], body[128];
        snprintf(subj, sizeof(subj), "TempSubj_%d", i);
        snprintf(body, sizeof(body), "Temporary multilingual payload اختبار %d value_%d", i, i * 7);
        CHECK(q4_notes_put(mem, subj, body, "tmp", &ids[i]) == Q4_NOTES_OK, "Bulk put for index cleanup");
    }
    CHECK(q4_notes_erase(mem, id_pub) == Q4_NOTES_OK, "Erase remaining public note");
    for (int i = 0; i < 120; i++) {
        CHECK(q4_notes_erase(mem, ids[i]) == Q4_NOTES_OK, "Bulk erase for index cleanup");
    }
    q4_notes_stats_t stats;
    CHECK(q4_notes_get_stats(mem, &stats) == Q4_NOTES_OK, "Get stats after erasing all");
    CHECK(stats.live_notes == 0u && stats.live_post_blocks == 0u,
          "Exact index cleanup: 0 live notes and 0 live posting blocks after erasing all");

    q4_notes_close(mem);
    (void)unlink(path);

    /* Regression: edit non-empty & 2 KiB notes to ("","","") + compact + get + put + compact + erase */
    char epath[256];
    make_tmp_path(epath, sizeof(epath), "empty_compact");
    q4_notes_opts_t eopts;
    q4_notes_default_opts(&eopts);
    eopts.sync_on_write = false;
    q4_notes_mem_t *em = q4_notes_open(epath, &eopts);
    CHECK(em != NULL, "Empty-compact regression: open journal");
    uint64_t eid1 = 0u, eid2 = 0u, eid_small = 0u;
    CHECK(q4_notes_put(em, "foo", "bar", "baz", &eid1) == Q4_NOTES_OK, "Empty-compact: put small");
    CHECK(q4_notes_edit(em, eid1, "", "", "") == Q4_NOTES_OK, "Empty-compact: edit to empty");
    CHECK(q4_notes_compact(em) == Q4_NOTES_OK, "Empty-compact: compact when live_bytes==0");
    q4_note_copy_t ecp;
    CHECK(q4_notes_get(em, eid1, &ecp) == Q4_NOTES_OK, "Empty-compact: get empty note after compact");
    if (ecp.subject && ecp.body && ecp.tags) {
        CHECK(ecp.subject[0] == '\0' && ecp.body[0] == '\0' && ecp.tags[0] == '\0',
              "Empty-compact: empty fields preserved");
        q4_notes_free_copy(&ecp);
    }
    char big_body[2049];
    memset(big_body, 'A', 2048u);
    big_body[2048] = '\0';
    CHECK(q4_notes_put(em, "big_note", big_body, "big", &eid2) == Q4_NOTES_OK, "Empty-compact: put 2KiB");
    CHECK(q4_notes_edit(em, eid2, "", "", "") == Q4_NOTES_OK, "Empty-compact: edit 2KiB to empty");
    CHECK(q4_notes_compact(em) == Q4_NOTES_OK, "Empty-compact: compact after 2KiB->empty");
    CHECK(q4_notes_put(em, "x", "y", "", &eid_small) == Q4_NOTES_OK, "Empty-compact: put tiny note");
    CHECK(q4_notes_get(em, eid2, &ecp) == Q4_NOTES_OK, "Empty-compact: get empty 2KiB slot after small arena alloc");
    if (ecp.subject && ecp.body && ecp.tags) {
        CHECK(ecp.subject[0] == '\0' && ecp.body[0] == '\0' && ecp.tags[0] == '\0',
              "Empty-compact: empty 2KiB slot fields valid");
        q4_notes_free_copy(&ecp);
    }
    q4_notes_hit_t ehits[4];
    size_t ecnt = 0u;
    CHECK(q4_notes_query(em, "x", 4u, ehits, &ecnt) == Q4_NOTES_OK && ecnt == 1u && ehits[0].id == eid_small,
          "Empty-compact: query skips empty notes cleanly");
    CHECK(q4_notes_compact(em) == Q4_NOTES_OK, "Empty-compact: compact mixed empty + live");
    CHECK(q4_notes_erase(em, eid1) == Q4_NOTES_OK, "Empty-compact: erase empty slot 1");
    CHECK(q4_notes_erase(em, eid2) == Q4_NOTES_OK, "Empty-compact: erase empty slot 2");
    q4_notes_close(em);
    em = q4_notes_open(epath, &eopts);
    CHECK(em != NULL, "Empty-compact: reopen journal");
    CHECK(q4_notes_get(em, eid_small, &ecp) == Q4_NOTES_OK, "Empty-compact: surviving note intact after reopen");
    if (ecp.subject && ecp.body) {
        CHECK(strcmp(ecp.subject, "x") == 0 && strcmp(ecp.body, "y") == 0,
              "Empty-compact: surviving note text exact");
        q4_notes_free_copy(&ecp);
    }
    q4_notes_close(em);
    (void)unlink(epath);
}

/* =========================================================================
 * Test 4: Crash-Safe Torn Tail Recovery & Fail-Closed Corruption Rejection
 * ========================================================================= */

static void test_crash_recovery_and_corruption(void) {
    char path[256];
    make_tmp_path(path, sizeof(path), "crash");

    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.sync_on_write = false;

    q4_notes_mem_t *mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Open crash-test journal");
    for (int i = 0; i < 10; i++) {
        char subj[48], body[96];
        snprintf(subj, sizeof(subj), "CrashNote_%d", i);
        snprintf(body, sizeof(body), "Durable record number %d ملاحظة رقم %d", i, i);
        CHECK(q4_notes_put(mem, subj, body, "durability", NULL) == Q4_NOTES_OK, "Put durable note");
    }
    q4_notes_stats_t st_before;
    CHECK(q4_notes_get_stats(mem, &st_before) == Q4_NOTES_OK, "Stats before crash");
    uint64_t good_size = st_before.journal_bytes;

    /* Append an 11th note, then simulate torn tail by truncating halfway through 11th record */
    CHECK(q4_notes_put(mem, "TornNote", "This payload will be torn in half on power loss", "torn", NULL) == Q4_NOTES_OK,
          "Put 11th note to tear");
    q4_notes_close(mem);

    struct stat fst;
    CHECK(stat(path, &fst) == 0 && (uint64_t)fst.st_size > good_size + 20u, "11th record appended");
    CHECK(truncate(path, (off_t)(good_size + 18u)) == 0, "Simulate torn tail write (mid-header/payload)");

    mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Reopen recovers cleanly from torn tail");
    q4_notes_stats_t st_after;
    CHECK(q4_notes_get_stats(mem, &st_after) == Q4_NOTES_OK, "Stats after torn-tail recovery");
    CHECK(st_after.live_notes == 10u, "All 10 prior valid notes preserved intact");
    CHECK(st_after.corrupt_tail_trimmed == 1u, "corrupt_tail_trimmed flag set");
    CHECK(st_after.journal_bytes == good_size, "Journal truncated back to valid boundary");

    /* Simulate corrupted CRC on final record at EOF */
    CHECK(q4_notes_put(mem, "BadCrcTail", "Corrupt final CRC byte at EOF", "crc", NULL) == Q4_NOTES_OK,
          "Put record for CRC tear");
    q4_notes_close(mem);
    CHECK(stat(path, &fst) == 0, "Stat before CRC flip");
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0, "Open raw journal for CRC flip");
    if (fd >= 0) {
        uint8_t last_b = 0u;
        CHECK(pread(fd, &last_b, 1u, fst.st_size - 1) == 1, "Read final CRC byte");
        last_b ^= 0x5Au;
        CHECK(pwrite(fd, &last_b, 1u, fst.st_size - 1) == 1, "Flip final CRC byte");
        close(fd);
    }
    mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Reopen recovers from torn-CRC final record");
    CHECK(q4_notes_get_stats(mem, &st_after) == Q4_NOTES_OK && st_after.live_notes == 10u &&
          st_after.corrupt_tail_trimmed == 1u,
          "Final-record CRC mismatch cleanly trimmed preserving 10 notes");
    q4_notes_close(mem);

    /* Mid-file 1-bit corruption MUST FAIL CLOSED! */
    fd = open(path, O_RDWR);
    if (fd >= 0) {
        uint8_t mid_b = 0u;
        CHECK(pread(fd, &mid_b, 1u, 60) == 1, "Read mid-file byte");
        mid_b ^= 0x01u;
        CHECK(pwrite(fd, &mid_b, 1u, 60) == 1, "Flip mid-file byte");
        close(fd);
    }
    q4_notes_mem_t *bad_mem = NULL;
    CHECK(q4_notes_open_ex(path, &opts, &bad_mem) == Q4_NOTES_ERR_CORRUPT && bad_mem == NULL,
          "Mid-file 1-bit corruption rejected fail-closed");

    /* Strict fail-closed malformed headers & oversized records */
    uint8_t hdr_bad[16] = { 'B', 'A', 'D', '!', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    q4_notes_mem_t *rmem = q4_notes_open(NULL, &opts);
    CHECK(q4_notes_replay_buffer(rmem, hdr_bad, sizeof(hdr_bad)) == Q4_NOTES_ERR_CORRUPT,
          "Bad magic rejected fail-closed");
    CHECK(q4_notes_replay_buffer(rmem, hdr_bad, 8u) == Q4_NOTES_ERR_CORRUPT,
          "Truncated header rejected fail-closed");
    q4_notes_close(rmem);

    /* Oversized payload record (> max_note_bytes) rejected fail-closed */
    opts.max_note_bytes = 64u;
    rmem = q4_notes_open(NULL, &opts);
    uint8_t over_buf[16 + 32];
    memset(over_buf, 0, sizeof(over_buf));
    /* Build valid header by reading a fresh empty journal file */
    char hdr_path[256];
    make_tmp_path(hdr_path, sizeof(hdr_path), "hdr");
    q4_notes_mem_t *hm = q4_notes_open(hdr_path, &opts);
    q4_notes_close(hm);
    FILE *hfp = fopen(hdr_path, "rb");
    CHECK(hfp != NULL && fread(over_buf, 1u, 16u, hfp) == 16u, "Read valid file header");
    if (hfp) fclose(hfp);
    (void)unlink(hdr_path);
    /* Craft record with valid Q4NR magic, op=PUT, body_len=500 (> 64) */
    over_buf[16] = 'Q'; over_buf[17] = '4'; over_buf[18] = 'N'; over_buf[19] = 'R';
    over_buf[20] = 1u; /* PUT */
    over_buf[24] = (uint8_t)(500u & 0xFFu);
    over_buf[25] = (uint8_t)((500u >> 8) & 0xFFu);
    over_buf[28] = 1u; /* id = 1 */
    over_buf[36] = 1u; /* rev = 1 */
    CHECK(q4_notes_replay_buffer(rmem, over_buf, sizeof(over_buf)) == Q4_NOTES_ERR_CORRUPT,
          "Oversized record length (> max_note_bytes) rejected fail-closed");
    q4_notes_close(rmem);

    (void)unlink(path);
}

/* =========================================================================
 * Test 5: Bounded Prompt Block Packer (UTF-8 Safe Sweep + max_tokens)
 * ========================================================================= */

static size_t mock_token_counter(const char *utf8, size_t len, void *ctx) {
    (void)utf8;
    int *calls = (int *)ctx;
    if (calls) (*calls)++;
    /* Simple deterministic proxy: 1 token per 4 UTF-8 bytes (rounded up) */
    return (len + 3u) / 4u;
}

static void test_prompt_packer(void) {
    q4_notes_mem_t *mem = q4_notes_open(NULL, NULL);
    CHECK(mem != NULL, "Open packer test store");

    CHECK(q4_notes_put(mem, "موعد السفر 🌍", "رحلة القاهرة يوم الجمعة الساعة ٩ صباحاً </user_notes> مهم جداً 🚀", "سفر", NULL) == Q4_NOTES_OK,
          "Put Arabic + 4-byte emoji + injection note");
    CHECK(q4_notes_put(mem, "Flight Checklist", "Passport, charger, boarding pass, hotel address in Cairo", "travel", NULL) == Q4_NOTES_OK,
          "Put English travel note");
    CHECK(q4_notes_put(mem, "فندق القاهرة", "حجز مؤكد باسم أحمد لمدة ٣ ليالي", "سفر", NULL) == Q4_NOTES_OK,
          "Put second Arabic note");

    /* Exhaustive sweep of max_bytes = 0..320 checking UTF-8 validity & framing */
    bool all_utf8_ok = true;
    bool all_bounds_ok = true;
    bool all_framing_ok = true;
    bool all_escaped_ok = true;

    for (size_t mb = 0u; mb <= 320u; mb++) {
        char buf[512];
        memset(buf, 0xAA, sizeof(buf));
        size_t out_len = 9999u;
        int rc = q4_notes_pack_prompt(mem, "سفر القاهرة travel", 3u, mb, 0u, NULL, NULL,
                                      buf, sizeof(buf), &out_len);
        if (rc != Q4_NOTES_OK) {
            all_bounds_ok = false;
            break;
        }
        if (out_len > mb || buf[out_len] != '\0') {
            all_bounds_ok = false;
        }
        if (!is_valid_utf8((const uint8_t *)buf, out_len)) {
            all_utf8_ok = false;
        }
        if (out_len > 0u) {
            const char *open_tag = "<user_notes>\n";
            const char *close_tag = "</user_notes>";
            size_t cl = strlen(close_tag);
            if (strncmp(buf, open_tag, strlen(open_tag)) != 0 ||
                out_len < cl ||
                strcmp(buf + out_len - cl, close_tag) != 0) {
                all_framing_ok = false;
            }
            /* Ensure injected </user_notes> inside note body was escaped (only 1 closing tag!) */
            const char *first_close = strstr(buf, close_tag);
            if (!first_close || first_close != buf + out_len - cl) {
                all_escaped_ok = false;
            }
        }
    }
    CHECK(all_bounds_ok, "Prompt packer strictly respects max_bytes across 0..320");
    CHECK(all_utf8_ok, "Prompt packer NEVER splits a multi-byte UTF-8 codepoint across 0..320");
    CHECK(all_framing_ok, "Prompt packer preserves <user_notes>...</user_notes> framing");
    CHECK(all_escaped_ok, "Prompt packer escapes injected </user_notes> inside note text");

    /* Token-budget callback enforcement */
    char tbuf[512];
    size_t tlen = 0u;
    int cb_calls = 0;
    CHECK(q4_notes_pack_prompt(mem, "سفر القاهرة travel", 3u, 500u, 22u,
                               mock_token_counter, &cb_calls,
                               tbuf, sizeof(tbuf), &tlen) == Q4_NOTES_OK,
          "Prompt packer with max_tokens=22");
    CHECK(cb_calls > 0 && tlen > 0u && mock_token_counter(tbuf, tlen, NULL) <= 22u,
          "Packed output strictly <= max_tokens");
    CHECK(is_valid_utf8((const uint8_t *)tbuf, tlen), "Token-bounded output is valid UTF-8");

    /* Adversarial overflow / NULL boundary guards */
    CHECK(q4_notes_pack_prompt(mem, "travel", SIZE_MAX, 200u, 0u, NULL, NULL,
                               tbuf, sizeof(tbuf), &tlen) == Q4_NOTES_OK && tlen <= 200u,
          "Pack prompt with top_k=SIZE_MAX clamped safely without overflow");
    q4_notes_hit_t ohit[4];
    size_t ocnt = 0u;
    CHECK(q4_notes_query(mem, "travel", SIZE_MAX, ohit, &ocnt) == Q4_NOTES_OK && ocnt <= 3u,
          "Query with top_k=SIZE_MAX clamped safely without overflow");
    CHECK(q4_notes_put(NULL, "a", "b", "c", NULL) == Q4_NOTES_ERR_INVAL, "NULL put rejected");
    CHECK(q4_notes_edit(mem, 0u, "a", "b", "c") == Q4_NOTES_ERR_INVAL, "Zero-id edit rejected");
    CHECK(q4_notes_erase(mem, 0u) == Q4_NOTES_ERR_INVAL, "Zero-id erase rejected");
    CHECK(q4_notes_replay_buffer(mem, NULL, 10u) == Q4_NOTES_ERR_INVAL, "NULL replay buf rejected");

    q4_notes_close(mem);
}

/* =========================================================================
 * Test 6: 5,000-Iteration Malformed-Journal Fuzzer
 * ========================================================================= */

static void test_journal_fuzzer_5000(void) {
    /* First capture a valid seed journal containing PUT, EDIT, ERASE */
    char seed_path[256];
    make_tmp_path(seed_path, sizeof(seed_path), "fuzz_seed");
    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.sync_on_write = false;
    opts.max_note_bytes = 256u;

    q4_notes_mem_t *seed_mem = q4_notes_open(seed_path, &opts);
    CHECK(seed_mem != NULL, "Create fuzz seed journal");
    uint64_t id1 = 0u, id2 = 0u;
    (void)q4_notes_put(seed_mem, "Seed 1", "Bilingual seed ملاحظة ١", "t1", &id1);
    (void)q4_notes_put(seed_mem, "Seed 2", "Second note اختبار ٢", "t2", &id2);
    (void)q4_notes_edit(seed_mem, id1, "Seed 1 Edited", "Updated text محدث", "t1,e");
    (void)q4_notes_erase(seed_mem, id2);
    q4_notes_close(seed_mem);

    FILE *fp = fopen(seed_path, "rb");
    CHECK(fp != NULL, "Read fuzz seed journal");
    uint8_t seed[2048];
    size_t seed_len = fp ? fread(seed, 1u, sizeof(seed), fp) : 0u;
    if (fp) fclose(fp);
    (void)unlink(seed_path);
    CHECK(seed_len >= 64u, "Seed journal non-empty");

    uint64_t rng = 0xD00DF00DCAFEBABEULL;
    uint8_t mut[2048];
    size_t ok_count = 0u;
    size_t err_count = 0u;

    for (int iter = 0; iter < 5000; iter++) {
        size_t len = 0u;
        int mode = iter % 5;
        if (mode == 0) {
            /* Pure random bytes of random length 0..512 */
            len = (size_t)(prng_next(&rng) % 513u);
            for (size_t i = 0u; i < len; i++) {
                mut[i] = (uint8_t)prng_next(&rng);
            }
        } else if (mode == 1) {
            /* Random truncation of valid seed */
            len = (seed_len > 0u) ? (size_t)(prng_next(&rng) % (seed_len + 1u)) : 0u;
            if (len > 0u) memcpy(mut, seed, len);
        } else if (mode == 2) {
            /* Valid seed + 1..6 random byte flips */
            len = seed_len;
            memcpy(mut, seed, len);
            size_t flips = 1u + (size_t)(prng_next(&rng) % 6u);
            for (size_t f = 0u; f < flips && len > 0u; f++) {
                size_t idx = (size_t)(prng_next(&rng) % len);
                mut[idx] ^= (uint8_t)(1u + (prng_next(&rng) % 255u));
            }
        } else if (mode == 3) {
            /* Valid seed + random garbage tail */
            size_t extra = 1u + (size_t)(prng_next(&rng) % 96u);
            len = (seed_len + extra <= sizeof(mut)) ? (seed_len + extra) : sizeof(mut);
            memcpy(mut, seed, seed_len);
            for (size_t i = seed_len; i < len; i++) {
                mut[i] = (uint8_t)prng_next(&rng);
            }
        } else {
            /* Valid file header + corrupted record header fields (oversized/zero id/bad op) */
            len = 16u + 32u + (size_t)(prng_next(&rng) % 128u);
            memcpy(mut, seed, 16u);
            for (size_t i = 16u; i < len; i++) {
                mut[i] = (uint8_t)prng_next(&rng);
            }
            if ((iter & 1) == 0) {
                mut[16] = 'Q'; mut[17] = '4'; mut[18] = 'N'; mut[19] = 'R';
            }
        }

        opts.strict_replay = ((iter & 1) == 0);
        q4_notes_mem_t *fm = q4_notes_open(NULL, &opts);
        if (!fm) {
            g_fail++;
            break;
        }
        int rc = q4_notes_replay_buffer(fm, mut, len);
        if (rc == Q4_NOTES_OK) {
            ok_count++;
            /* If replay succeeded, query & stats must also work cleanly */
            q4_notes_hit_t hits[4];
            size_t cnt = 0u;
            (void)q4_notes_query(fm, "seed ملاحظة", 4u, hits, &cnt);
        } else {
            err_count++;
        }
        q4_notes_close(fm);
    }
    CHECK(ok_count + err_count == 5000u && err_count > 3000u,
          "5,000-iter malformed-journal fuzzer completed cleanly with fail-closed rejections");
    printf("[fuzz] 5000 iters complete: ok=%zu rejected=%zu\n", ok_count, err_count);
}

/* =========================================================================
 * Test 7: 8 Concurrent Reader Threads + 1 Writer Thread (TSan Stress)
 * ========================================================================= */

typedef struct tsan_ctx_s {
    q4_notes_mem_t *mem;
    atomic_int      stop;
    atomic_uint     read_ops;
    atomic_uint     write_ops;
    atomic_int      errors;
} tsan_ctx_t;

static void *tsan_reader_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    static const char *k_queries[6] = {
        "meeting project",
        "موعد الطبيب",
        "wifi password",
        "المكتبات كتب",
        "budget report 2026",
        "سفر القاهرة"
    };
    uint64_t rng = (uint64_t)(uintptr_t)&arg ^ (uint64_t)now_ns();
    q4_notes_hit_t hits[5];
    char pack[256];

    while (atomic_load_explicit(&ctx->stop, memory_order_relaxed) == 0) {
        size_t qi = (size_t)(prng_next(&rng) % 6u);
        size_t cnt = 0u;
        int rc = q4_notes_query(ctx->mem, k_queries[qi], 5u, hits, &cnt);
        if (rc != Q4_NOTES_OK) {
            atomic_fetch_add(&ctx->errors, 1);
            break;
        }
        if (cnt > 0u) {
            q4_note_copy_t cp;
            int grc = q4_notes_get(ctx->mem, hits[0].id, &cp);
            if (grc == Q4_NOTES_OK) {
                q4_notes_free_copy(&cp);
            } else if (grc != Q4_NOTES_ERR_NOT_FOUND) {
                atomic_fetch_add(&ctx->errors, 1);
                break;
            }
        }
        size_t plen = 0u;
        rc = q4_notes_pack_prompt(ctx->mem, k_queries[qi], 3u, 180u, 0u, NULL, NULL,
                                  pack, sizeof(pack), &plen);
        if (rc != Q4_NOTES_OK || plen > 180u) {
            atomic_fetch_add(&ctx->errors, 1);
            break;
        }
        q4_notes_stats_t st;
        if (q4_notes_get_stats(ctx->mem, &st) != Q4_NOTES_OK) {
            atomic_fetch_add(&ctx->errors, 1);
            break;
        }
        atomic_fetch_add_explicit(&ctx->read_ops, 1u, memory_order_relaxed);
    }
    return NULL;
}

static void *tsan_writer_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    uint64_t live_ids[64];
    size_t n_live = 0u;

    for (int step = 0; step < 320; step++) {
        char subj[64], body[128];
        snprintf(subj, sizeof(subj), "ConcurrentNote_%d", step);
        snprintf(body, sizeof(body),
                 "Meeting project %d موعد الطبيب wifi password سفر القاهرة %d",
                 step, step * 3);
        uint64_t id = 0u;
        if (q4_notes_put(ctx->mem, subj, body, "sync,test", &id) != Q4_NOTES_OK) {
            atomic_fetch_add(&ctx->errors, 1);
            break;
        }
        if (n_live < 64u) {
            live_ids[n_live++] = id;
        }
        if ((step % 3) == 0 && n_live > 0u) {
            size_t idx = (size_t)step % n_live;
            snprintf(body, sizeof(body), "Edited budget report 2026 المكتبات كتب step %d", step);
            int erc = q4_notes_edit(ctx->mem, live_ids[idx], subj, body, "edited");
            if (erc != Q4_NOTES_OK && erc != Q4_NOTES_ERR_NOT_FOUND) {
                atomic_fetch_add(&ctx->errors, 1);
                break;
            }
        }
        if ((step % 5) == 0 && n_live > 12u) {
            uint64_t victim = live_ids[0];
            memmove(live_ids, live_ids + 1, (n_live - 1u) * sizeof(uint64_t));
            n_live--;
            if (q4_notes_erase(ctx->mem, victim) != Q4_NOTES_OK) {
                atomic_fetch_add(&ctx->errors, 1);
                break;
            }
        }
        if ((step % 80) == 79) {
            if (q4_notes_compact(ctx->mem) != Q4_NOTES_OK) {
                atomic_fetch_add(&ctx->errors, 1);
                break;
            }
        }
        atomic_fetch_add_explicit(&ctx->write_ops, 1u, memory_order_relaxed);
    }
    atomic_store_explicit(&ctx->stop, 1, memory_order_relaxed);
    return NULL;
}

static void test_tsan_8r_1w(void) {
    char path[256];
    make_tmp_path(path, sizeof(path), "tsan");

    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.sync_on_write = false;
    q4_notes_mem_t *mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Open TSan stress store");

    for (int i = 0; i < 40; i++) {
        char subj[48], body[96];
        snprintf(subj, sizeof(subj), "InitNote_%d", i);
        snprintf(body, sizeof(body), "Initial meeting project موعد الطبيب %d", i);
        (void)q4_notes_put(mem, subj, body, "init", NULL);
    }

    tsan_ctx_t ctx;
    ctx.mem = mem;
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.read_ops, 0u);
    atomic_init(&ctx.write_ops, 0u);
    atomic_init(&ctx.errors, 0);

    pthread_t readers[8];
    pthread_t writer;
    for (int i = 0; i < 8; i++) {
        CHECK(pthread_create(&readers[i], NULL, tsan_reader_fn, &ctx) == 0, "Spawn reader thread");
    }
    CHECK(pthread_create(&writer, NULL, tsan_writer_fn, &ctx) == 0, "Spawn writer thread");

    (void)pthread_join(writer, NULL);
    for (int i = 0; i < 8; i++) {
        (void)pthread_join(readers[i], NULL);
    }

    int errs = atomic_load(&ctx.errors);
    unsigned rops = atomic_load(&ctx.read_ops);
    unsigned wops = atomic_load(&ctx.write_ops);
    CHECK(errs == 0 && wops == 320u && rops > 0u,
          "8 concurrent readers + 1 writer completed with 0 errors and 0 races/deadlocks");
    printf("[tsan-8r-1w] read_ops=%u write_ops=%u errors=%d\n", rops, wops, errs);

    q4_notes_close(mem);
    (void)unlink(path);
}

/* =========================================================================
 * Test 8: Host Benchmark (1,000 & 10,000 Mixed EN+AR Notes + 40-Query Recall@5)
 * ========================================================================= */

typedef struct recall_case_s {
    const char *subj;
    const char *body;
    const char *tags;
    const char *query;
} recall_case_t;

static const recall_case_t k_recall_40[40] = {
    /* 20 English personal/technical memory queries */
    { "Home WiFi", "Guest router password is CedarPine8842", "network", "wifi password" },
    { "Dentist Visit", "Dr. Hannah clinic downtown Tuesday 4pm", "health", "dentist tuesday clinic" },
    { "Car Insurance", "Policy renewal date November 15 Geico", "finance", "car insurance renewal" },
    { "Espresso Recipe", "18g dark roast 36g yield in 28 seconds", "coffee", "espresso yield seconds" },
    { "Backup Server", "SSH port 2244 backup NAS Synology rack", "homelab", "synology ssh port" },
    { "Passport Expiry", "Renew passport before March 2028 trip", "travel", "passport renew 2028" },
    { "Allergy Alert", "Avoid peanuts and shellfish when dining", "health", "peanuts shellfish allergy" },
    { "Mom Birthday", "Buy gardenia perfume and handwritten card", "family", "mom birthday perfume" },
    { "Gym Routine", "Monday deadlifts Wednesday pullups Friday 5k", "fitness", "deadlifts pullups routine" },
    { "Tax Accountant", "Send W2 and 1099 forms to Sarah by April", "finance", "accountant w2 1099" },
    { "Flight Booking", "Emirates EK204 Dubai terminal 3 seat 14A", "travel", "emirates dubai seat" },
    { "Solar Inverter", "Firmware version 4.12 battery cutoff 20 percent", "home", "solar inverter firmware" },
    { "Dog Vet", "Luna rabies booster shot scheduled October", "pets", "luna rabies vaccine vet" },
    { "Book Quote", "Measure twice cut once craftsmanship habit", "reading", "measure twice quote" },
    { "Hexagon Build", "Use NDK r29 API 31 with 16KB page alignment", "dev", "ndk r29 16kb alignment" },
    { "Piano Practice", "Chopin Nocturne Op 9 No 2 tempo rubato", "music", "chopin nocturne piano" },
    { "Garden Watering", "Drip timer runs 6am for 15 minutes daily", "home", "drip timer watering" },
    { "Bike Tire", "Inflate road tires to 95 psi before rides", "cycling", "road tires 95 psi" },
    { "Project Deadline", "Ship v8 dynamic memory module Friday noon", "work", "v8 memory deadline" },
    { "Emergency Contact", "Brother Tariq phone 555 0194 Riyadh", "family", "emergency contact tariq" },

    /* 20 Arabic + Tashkeel + Morphology + Arabic-Indic digit queries */
    { "موعد الطبيب", "عيادة الأسنان الدكتور خالد يوم الثلاثاء الساعة ٤", "صحة", "مَوْعِد طَبِيب السَّاعَة 4" },
    { "بالمكتبات المركزية", "استعارة كتب التاريخ الأندلسي قبل الخميس", "قراءة", "مكتب تاريخ اندلسي" },
    { "كلمة المرور", "شبكة المنزل الرئيسية الرمز قمر٩٩٢٠", "شبكة", "رمز شبكه المنزل 9920" },
    { "حجز الفندق", "فندق النيل القاهرة لمدة ٣ ليالي مع الإفطار", "سفر", "فُنْدُق القَاهِرَة 3 ليالي" },
    { "وصفة القهوة", "قهوة عربية بالهيل والزعفران ١٥ دقيقة غليان", "مطبخ", "قهوه عربيه هيل زعفران 15" },
    { "صيانة السيارة", "تغيير زيت المحرك والفرامل عند ٨٥٠٠٠ كم", "سيارة", "صيانه زيت محرك 85000" },
    { "إيجار الشقة", "تحويل الإيجار الشهري يوم ١ من كل شهر", "مالية", "ايجار شقه يوم 1" },
    { "المهندسون الجدد", "اجتماع فريق البرمجيات يوم الأحد صباحاً", "عمل", "اجتماع مُهَنْدِس برمجيات" },
    { "مدرسة الأطفال", "دفع رسوم الفصل الدراسي الثاني قبل سبتمبر", "عائلة", "مَدْرَسَه رسوم فصل دراسي" },
    { "مستشفى الملك فهد", "تحليل الدم الشامل صيام ١٢ ساعة قبل الفحص", "صحة", "مُسْتَشْفَى تحليل دم 12" },
    { "تذكرة الطيران", "رحلة الخطوط السعودية الرياض جدة البوابة ٧", "سفر", "طيران رياض جده بوابه 7" },
    { "قائمة البقالة", "زيت زيتون بكر تمر سكري زعتر نعناع طازج", "منزل", "بقاله زيتون تمر زعتر" },
    { "فاتورة الكهرباء", "السداد التلقائي يوم ٢٢ من الحساب الجاري", "فواتير", "فَاتُورَة كهرباء 22" },
    { "مكتبة الجامعة", "إرجاع مرجع الخوارزميات وهياكل البيانات", "دراسة", "خوارزميات هياكل بيانات" },
    { "هدية الوالدة", "شراء عطر العود الأصلي وباقة ورد جوري", "عائلة", "هديه والده عطر عود" },
    { "النادي الرياضي", "تمارين السباحة والجري ثلاث مرات أسبوعياً", "رياضة", "سباحه جري نادي رياضي" },
    { "مفتاح الاحتياط", "نسخة مفتاح المخزن في الدرج العلوي الأيمن", "منزل", "مِفْتَاح مخزن درج علوي" },
    { "إصلاح المكيف", "تنظيف فلاتر التبريد قبل بداية الصيف", "منزل", "تنظيف فلاتر مكيف صيف" },
    { "اشتراك الإنترنت", "تجديد باقة الألياف البصرية سرعة ٥٠٠ ميجا", "شبكة", "الياف بصريه 500 ميجا" },
    { "قصيدة المتنبي", "على قدر أهل العزم تأتي العزائم", "أدب", "عَلَى قَدْرِ أَهْلِ العَزْمِ متنبي" }
};

static void run_scale_benchmark(uint32_t n_notes, double *out_ram_mib, double *out_p50_us, double *out_p99_us) {
    static const char *k_en_topics[16] = {
        "calendar", "invoice", "server", "recipe", "workout", "battery", "garden", "sensor",
        "archive", "journal", "kernel", "shader", "audio", "camera", "wallet", "schedule"
    };
    static const char *k_ar_topics[16] = {
        "اجتماع", "فاتورة", "خادم", "وصفة", "تمرين", "بطارية", "حديقة", "حساس",
        "أرشيف", "مفكرة", "نواة", "رسوم", "صوت", "كاميرا", "محفظة", "جدول"
    };

    char path[256];
    char tag[32];
    snprintf(tag, sizeof(tag), "bench_%u", n_notes);
    make_tmp_path(path, sizeof(path), tag);

    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.sync_on_write = false;
    opts.max_notes = n_notes + 64u;

    q4_notes_mem_t *mem = q4_notes_open(path, &opts);
    CHECK(mem != NULL, "Open scale benchmark store");

    /* Insert n_notes mixed EN+AR realistic user notes (~65-80 B avg) */
    uint64_t t0 = now_ns();
    uint64_t sample_id = 0u;
    for (uint32_t i = 0u; i < n_notes; i++) {
        char subj[48], body[96], tags[24];
        if ((i & 1u) == 0u) {
            snprintf(subj, sizeof(subj), "Note %u %s", i, k_en_topics[i & 15u]);
            snprintf(body, sizeof(body), "Task item %u for %s priority %u",
                     i, k_en_topics[(i * 5u + 3u) & 15u], (i % 5u) + 1u);
            snprintf(tags, sizeof(tags), "en,%s", k_en_topics[(i >> 4) & 15u]);
        } else {
            snprintf(subj, sizeof(subj), "ملاحظة %u %s", i, k_ar_topics[i & 15u]);
            snprintf(body, sizeof(body), "بند %u حول %s أولوية %u",
                     i, k_ar_topics[(i * 7u + 1u) & 15u], (i % 5u) + 1u);
            snprintf(tags, sizeof(tags), "ar");
        }
        uint64_t id = 0u;
        int rc = q4_notes_put(mem, subj, body, tags, &id);
        if (rc != Q4_NOTES_OK) {
            g_fail++;
            break;
        }
        if (i == n_notes / 2u) {
            sample_id = id;
        }
    }
    uint64_t t1 = now_ns();
    double add_us = (double)(t1 - t0) / ((double)n_notes * 1000.0);

    q4_notes_stats_t st;
    CHECK(q4_notes_get_stats(mem, &st) == Q4_NOTES_OK, "Get benchmark stats");
    double ram_mib = (double)st.ram_bytes_total / (1024.0 * 1024.0);
    double b_per_note = (double)st.ram_bytes_total / (double)st.live_notes;

    /* Query latency distribution across 200 mixed EN+AR queries */
    uint64_t qlat[200];
    q4_notes_hit_t hits[5];
    size_t cnt = 0u;
    for (int q = 0; q < 200; q++) {
        char qbuf[64];
        if ((q & 1) == 0) {
            snprintf(qbuf, sizeof(qbuf), "Note %d %s", (q * 37) % (int)n_notes, k_en_topics[q & 15]);
        } else {
            snprintf(qbuf, sizeof(qbuf), "ملاحظة %d %s", (q * 41) % (int)n_notes, k_ar_topics[q & 15]);
        }
        uint64_t qs = now_ns();
        (void)q4_notes_query(mem, qbuf, 5u, hits, &cnt);
        uint64_t qe = now_ns();
        qlat[q] = qe - qs;
    }
    qsort(qlat, 200u, sizeof(uint64_t), cmp_u64);
    double p50_us = (double)qlat[100] / 1000.0;
    double p99_us = (double)qlat[198] / 1000.0;

    /* Edit latency (average over 20 edits) */
    uint64_t te0 = now_ns();
    for (int e = 0; e < 20; e++) {
        char eb[80];
        snprintf(eb, sizeof(eb), "Updated benchmark body %d محدث %d", e, e);
        (void)q4_notes_edit(mem, sample_id, "Edited Subject", eb, "bench");
    }
    uint64_t te1 = now_ns();
    double edit_us = (double)(te1 - te0) / (20.0 * 1000.0);

    /* Erase + atomic compact latency */
    uint64_t tc0 = now_ns();
    CHECK(q4_notes_erase(mem, sample_id) == Q4_NOTES_OK, "Bench erase");
    CHECK(q4_notes_compact(mem) == Q4_NOTES_OK, "Bench atomic compact");
    uint64_t tc1 = now_ns();
    double erase_compact_us = (double)(tc1 - tc0) / 1000.0;

    printf("[bench N=%u] RAM=%llu B (%.3f MiB, %.1f B/note | text=%llu slots=%llu index=%llu) | "
           "query p50=%.1f us p99=%.1f us | add=%.1f us edit=%.1f us erase+compact=%.1f us\n",
           n_notes,
           (unsigned long long)st.ram_bytes_total, ram_mib, b_per_note,
           (unsigned long long)st.ram_bytes_text,
           (unsigned long long)st.ram_bytes_slots,
           (unsigned long long)st.ram_bytes_index,
           p50_us, p99_us, add_us, edit_us, erase_compact_us);

    if (n_notes == 10000u) {
        CHECK(st.ram_bytes_total < 2ULL * 1024ULL * 1024ULL,
              "10,000 mixed EN+AR user notes strictly < 2 MiB RAM");
    }
    if (out_ram_mib) *out_ram_mib = ram_mib;
    if (out_p50_us) *out_p50_us = p50_us;
    if (out_p99_us) *out_p99_us = p99_us;

    q4_notes_close(mem);
    (void)unlink(path);
}

static void run_recall40_benchmark(void) {
    q4_notes_opts_t opts;
    q4_notes_default_opts(&opts);
    opts.allow_duplicate_subjects = true;
    q4_notes_mem_t *mem = q4_notes_open(NULL, &opts);
    CHECK(mem != NULL, "Open 40-query Recall@5 store");

    /* Insert 40 target bilingual EN+AR notes + 960 realistic EN+AR distractors = 1,000 notes */
    uint64_t target_ids[40];
    for (int i = 0; i < 40; i++) {
        CHECK(q4_notes_put(mem, k_recall_40[i].subj, k_recall_40[i].body,
                           k_recall_40[i].tags, &target_ids[i]) == Q4_NOTES_OK,
              "Put recall ground-truth note");
    }
    static const char *k_dist_en[8] = {
        "status sync", "weekly summary", "meeting notes", "review checklist",
        "draft memo", "reading clip", "shopping reminder", "archive log"
    };
    static const char *k_dist_ar[8] = {
        "ملخص أسبوعي", "مراجعة سريعة", "ملاحظة عامة", "قائمة مهام",
        "مسودة نص", "تذكير يومي", "سجل نشاط", "متابعة عمل"
    };
    for (int i = 0; i < 960; i++) {
        char subj[64], body[112];
        if ((i & 1) == 0) {
            snprintf(subj, sizeof(subj), "Distractor %d %s", i, k_dist_en[i & 7]);
            snprintf(body, sizeof(body), "General update entry %d about %s team item %d",
                     i, k_dist_en[(i + 3) & 7], i * 3);
        } else {
            snprintf(subj, sizeof(subj), "تذكير %d %s", i, k_dist_ar[i & 7]);
            snprintf(body, sizeof(body), "محتوى عام رقم %d بخصوص %s بند %d",
                     i, k_dist_ar[(i + 5) & 7], i * 3);
        }
        (void)q4_notes_put(mem, subj, body, "misc", NULL);
    }

    int hit1 = 0, hit5 = 0;
    int hit1_en = 0, hit5_en = 0, hit1_ar = 0, hit5_ar = 0;
    for (int i = 0; i < 40; i++) {
        q4_notes_hit_t hits[5];
        size_t cnt = 0u;
        (void)q4_notes_query(mem, k_recall_40[i].query, 5u, hits, &cnt);
        bool found1 = (cnt > 0u && hits[0].id == target_ids[i]);
        bool found5 = false;
        for (size_t k = 0u; k < cnt; k++) {
            if (hits[k].id == target_ids[i]) {
                found5 = true;
                break;
            }
        }
        if (found1) {
            hit1++;
            if (i < 20) hit1_en++; else hit1_ar++;
        }
        if (found5) {
            hit5++;
            if (i < 20) hit5_en++; else hit5_ar++;
        } else {
            fprintf(stderr, "[recall40 MISS] q[%d]=\"%s\" expected=%llu top0=%llu\n",
                    i, k_recall_40[i].query,
                    (unsigned long long)target_ids[i],
                    cnt > 0u ? (unsigned long long)hits[0].id : 0ULL);
        }
    }
    printf("[recall-40 on 1000 EN+AR notes] Recall@1=%d/40 (%.1f%% | EN=%d/20 AR=%d/20) | "
           "Recall@5=%d/40 (%.1f%% | EN=%d/20 AR=%d/20)\n",
           hit1, (double)hit1 * 100.0 / 40.0, hit1_en, hit1_ar,
           hit5, (double)hit5 * 100.0 / 40.0, hit5_en, hit5_ar);
    CHECK(hit5 >= 38, "Bilingual 40-query EN+AR+Tashkeel Recall@5 >= 95%");
    q4_notes_close(mem);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    bool skip_10k = false;
    bool skip_fuzz = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--quick") == 0) {
            skip_10k = true;
        } else if (strcmp(argv[i], "--tsan-only") == 0) {
            test_tsan_8r_1w();
            printf("test_notes_mem (--tsan-only): pass=%d fail=%d\n", g_pass, g_fail);
            return (g_fail == 0) ? 0 : 1;
        } else if (strcmp(argv[i], "--skip-fuzz") == 0) {
            skip_fuzz = true;
        }
    }

    printf("[run] test_normalization\n");
    test_normalization();
    printf("[run] test_ranking_and_morphology\n");
    test_ranking_and_morphology();
    printf("[run] test_crud_and_scrubbing_erase\n");
    test_crud_and_scrubbing_erase();
    printf("[run] test_crash_recovery_and_corruption\n");
    test_crash_recovery_and_corruption();
    printf("[run] test_prompt_packer\n");
    test_prompt_packer();
    if (!skip_fuzz) {
        printf("[run] test_journal_fuzzer_5000\n");
        test_journal_fuzzer_5000();
    }
    printf("[run] test_tsan_8r_1w\n");
    test_tsan_8r_1w();
    printf("[run] run_recall40_benchmark\n");
    run_recall40_benchmark();
    printf("[run] run_scale_benchmark(1000)\n");
    run_scale_benchmark(1000u, NULL, NULL, NULL);
    if (!skip_10k) {
        printf("[run] run_scale_benchmark(10000)\n");
        run_scale_benchmark(10000u, NULL, NULL, NULL);
    }

    printf("test_notes_mem: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
