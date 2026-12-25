/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * tests/test_salient_kv.c - Comprehensive Unit, Benchmark, Concurrency (TSan),
 *                           and 5,000-Iter Adversarial Fuzzer for q4_salient_kv
 *
 * Covers:
 *   1. Exact O(1) memory budget proof across 4k..128k (<= 18.77 MiB QSA KV).
 *   2. Regime-3 ambient noise gate: 100% shedding on random/base64/hex/minified
 *      floods, 0.00% false shedding on EN/AR/Tashkeel/Quran/JSON/C/Python +
 *      isolated UUID/hash flanking protection, and < 5 ms CPU for 64 KiB.
 *   3. Bilingual EN+AR UTF-8 normalizer & malformed UTF-8 hardening.
 *   4. 144 B (1,152-bit) Bloom filter: 0/500 (0.00%) unseen-decoy FPR, exact
 *      >50% saturation fuse, and decoupled FAST_O1 / TARGETED_FETCH /
 *      GLOBAL_ESCALATE routing (0 false escalations, 0 silent false passes).
 *   5. Free GDN ||delta_t||_2 value-prediction residual spike capture + NaN/Inf.
 *   6. Incremental O(delta) apply_diff(): 1-char code logic flip (>= vs >,
 *      return True vs return False), Arabic legal clause edit parity, pure
 *      noise diff invariance, and >= 10x speedup over full re-scan on 32k-64k.
 *   7. Fail-closed CRC32 snapshot ("Q4SK") round-trip & tamper rejection.
 *   8. 6-thread concurrent reader/writer TSan torture test.
 *   9. 5,000-iteration malformed/overflow/UTF-8 fuzzer (ASan+LSan+UBSan clean).
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_salient_kv.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define SKV_UNDER_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define SKV_UNDER_SANITIZER 1
#endif
#endif
#ifndef SKV_UNDER_SANITIZER
#define SKV_UNDER_SANITIZER 0
#endif

static int g_pass = 0;
static int g_fail = 0;

#define SKV_CHECK(cond, msg) do {                                           \
    if (cond) {                                                             \
        g_pass++;                                                           \
    } else {                                                                \
        g_fail++;                                                           \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
    }                                                                       \
} while (0)

static double skv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    *st = x;
    return x * 2685821657736338717ULL;
}

static void fill_random_bytes(uint8_t *buf, size_t n, uint64_t seed) {
    uint64_t st = seed;
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = (uint8_t)(rng_next(&st) >> 56u);
    }
}

static void fill_random_base64(char *buf, size_t n, bool wrap_76, uint64_t seed) {
    static const char k_b64[65] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint64_t st = seed;
    size_t col = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (wrap_76 && col == 76u) {
            buf[i] = '\n';
            col = 0u;
        } else {
            buf[i] = k_b64[rng_next(&st) & 63u];
            col++;
        }
    }
}

static void fill_random_hex(char *buf, size_t n, bool wrap_64, uint64_t seed) {
    static const char k_hex[17] = "0123456789abcdef";
    uint64_t st = seed;
    size_t col = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (wrap_64 && col == 64u) {
            buf[i] = '\n';
            col = 0u;
        } else {
            buf[i] = k_hex[rng_next(&st) & 15u];
            col++;
        }
    }
}

typedef struct str_builder {
    char  *data;
    size_t len;
    size_t cap;
} str_builder_t;

static void sb_init(str_builder_t *sb, size_t cap) {
    sb->cap = (cap < 256u) ? 256u : cap;
    sb->data = (char *)malloc(sb->cap);
    sb->len = 0u;
    if (sb->data) sb->data[0] = '\0';
}

static void sb_append_n(str_builder_t *sb, const char *s, size_t n) {
    if (!sb->data || !s || n == 0u) return;
    if (sb->len + n + 1u > sb->cap) {
        size_t ncap = sb->cap * 2u;
        while (ncap < sb->len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(sb->data, ncap);
        if (!nb) return;
        sb->data = nb;
        sb->cap = ncap;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

static void sb_append(str_builder_t *sb, const char *s) {
    sb_append_n(sb, s, strlen(s));
}

static void sb_free(str_builder_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0u;
    sb->cap = 0u;
}

/* =========================================================================
 * Test 1: Exact O(1) Memory Budget Proof (4k -> 128k <= 18.77 MiB)
 * ========================================================================= */

static void test_o1_memory_budget_proof(void) {
    printf("--- [Test 1] Exact O(1) Memory Budget Proof (4k -> 128k <= 18.77 MiB) ---\n");
    static const uint32_t k_lens[5] = { 4096u, 16384u, 32768u, 65536u, 131072u };
    uint64_t ref_bytes = 0ULL;

    for (size_t i = 0u; i < 5u; ++i) {
        q4_skv_budget_cfg_t bcfg;
        q4_skv_budget_plan_t plan;
        q4_skv_budget_cfg_qwen4_default(&bcfg, k_lens[i]);
        SKV_CHECK(q4_skv_plan_budget(&bcfg, &plan) == 0, "q4_skv_plan_budget valid");
        if (i == 0u) {
            ref_bytes = plan.total_o1_qsa_kv_bytes;
        }
        SKV_CHECK(plan.total_o1_qsa_kv_bytes == ref_bytes, "O(1) QSA KV bytes constant across 4k..128k");
        SKV_CHECK(plan.total_o1_qsa_kv_bytes == 19677184ULL, "Exact 19,677,184 B (18.765625 MiB)");
        SKV_CHECK(plan.total_o1_qsa_kv_mib <= 18.77, "Flat <= 18.77 MiB QSA KV");
        SKV_CHECK(plan.k8v4_backing_bytes == 16384000ULL, "15.625 MiB K8V4_G64 backing");
        SKV_CHECK(plan.allotrope_fp16_sidecar_bytes == 3276800ULL, "3.125 MiB Allotrope FP16 sidecar");
        SKV_CHECK(plan.r4_indexer_bytes == 0ULL, "0 B R=4 indexer via <= 2051 dense bypass");
        SKV_CHECK(plan.ufs_kv_decode_bytes_per_step == 0ULL, "0 B/step UFS decode KV read");
        SKV_CHECK(plan.dense_bypass_active, "Dense bypass active");
        SKV_CHECK(plan.fits_8gb_32mib_cap, "Fits under 8 GB 32 MiB QSA KV cap");
        printf("  ctx=%6u tok | O(1)=%6.3f MiB (%llu B) | FullFP16=%5.3f GiB | savings=%6.2fx\n",
               k_lens[i], plan.total_o1_qsa_kv_mib,
               (unsigned long long)plan.total_o1_qsa_kv_bytes,
               plan.full_fp16_qsa_kv_gib, plan.compression_ratio_vs_fp16);
    }

    /* Also verify 4-KV-head general scaling (1.25->5.00 GiB full FP16 at 32k..128k) */
    q4_skv_budget_cfg_t cfg4h;
    q4_skv_budget_plan_t plan4h;
    q4_skv_budget_cfg_qwen4_default(&cfg4h, 131072u);
    cfg4h.kv_heads = 4u;
    SKV_CHECK(q4_skv_plan_budget(&cfg4h, &plan4h) == 0, "4-KV-head budget plan succeeds");
    SKV_CHECK(plan4h.full_fp16_qsa_kv_gib >= 4.99 && plan4h.full_fp16_qsa_kv_gib <= 5.01,
              "4-KV-head 128k full FP16 = 5.00 GiB");

    /* Verify RAM-tier presets */
    q4_skv_config_t tier_cfg;
    uint32_t th8 = 0u, th12 = 0u, th16 = 0u;
    q4_skv_config_for_ram_tier(&tier_cfg, 8192u, &th8);
    q4_skv_config_for_ram_tier(&tier_cfg, 12288u, &th12);
    q4_skv_config_for_ram_tier(&tier_cfg, 16384u, &th16);
    SKV_CHECK(th8 == 4096u && th12 == 8192u && th16 == 32768u, "8/12/16 GB tier thresholds");

    /* Fail-closed invalid budget args */
    q4_skv_budget_cfg_t bad = cfg4h;
    bad.head_dim = 100u; /* Not multiple of 64 */
    SKV_CHECK(q4_skv_plan_budget(&bad, &plan4h) == -1, "Reject non-64-aligned head_dim");
    bad = cfg4h;
    bad.metadata_bytes = 32u; /* Smaller than 144 B Bloom */
    SKV_CHECK(q4_skv_plan_budget(&bad, &plan4h) == -1, "Reject metadata < 144 B Bloom");

    /* Live end-to-end O(1) active token cap proof on 4k, 16k, 32k, 64k, 128k token docs */
    static const char k_filler[] =
        "The regional operations committee reviews scheduled telemetry logs across standard "
        "service clusters every Monday morning and archives routine status reports cleanly.\n";
    for (size_t i = 0u; i < 5u; ++i) {
        uint32_t target_toks = k_lens[i];
        /* ~21 tokens per filler line */
        uint32_t reps = (target_toks / 21u) + 8u;
        str_builder_t sb;
        sb_init(&sb, (size_t)reps * sizeof(k_filler) + 1024u);
        for (uint32_t r = 0u; r < reps; ++r) {
            if (r == reps / 2u) {
                sb_append(&sb, "POLICY-9412: Maximum settlement threshold is 485000 USD.\n");
            } else {
                sb_append(&sb, k_filler);
            }
        }
        q4_skv_config_t cfg;
        q4_skv_config_default(&cfg);
        q4_skv_selection_t *sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));
        SKV_CHECK(sel != NULL, "alloc selection");
        if (sel) {
            int rc = q4_skv_select_spans(sb.data, sb.len, NULL, 0u, NULL, &cfg, sel);
            SKV_CHECK(rc == 0, "select_spans succeeded across 4k..128k");
            SKV_CHECK(sel->total_doc_tokens >= target_toks, "doc reached target token length");
            SKV_CHECK(sel->active_token_count <= Q4_SKV_DEFAULT_BUDGET_TOKS,
                      "O(1) active_token_count strictly <= 2,048");
            free(sel);
        }
        sb_free(&sb);
    }
}

/* =========================================================================
 * Test 2: Regime-3 Ambient Noise Gate (100% Noise Shed + 0.00% Clean False Shed)
 * ========================================================================= */

static void test_regime3_noise_gate(void) {
    printf("--- [Test 2] Regime-3 Ambient Noise Gate (100%% Shed / 0.00%% False Shed / <5ms 64KiB) ---\n");
    q4_skv_noise_cfg_t ncfg;
    q4_skv_noise_cfg_default(&ncfg);

    /* 2a. 64 KiB uniform random binary flood -> 100% shed & < 5 ms CPU */
    const size_t sz64k = 65536u;
    uint8_t *rnd64 = (uint8_t *)malloc(sz64k);
    size_t mask_sz = q4_skv_noise_mask_bytes(sz64k, ncfg.chunk_bytes);
    uint8_t *mask = (uint8_t *)malloc(mask_sz);
    q4_skv_noise_stats_t st;
    fill_random_bytes(rnd64, sz64k, 0xCAFEBABE12345678ULL);

    double t0 = skv_now_ms();
    int rc = q4_skv_noise_gate_scan(rnd64, sz64k, &ncfg, mask, mask_sz, &st);
    double dt_ms = skv_now_ms() - t0;
    printf("  64 KiB random flood: shed=%u/%u chunks (%.2f%%), time=%.3f ms, eff_bpb=%.2f\n",
           st.shed_chunks, st.num_chunks, (double)st.shed_ratio * 100.0, dt_ms, (double)st.mean_eff_bpb);
    SKV_CHECK(rc == 0, "64 KiB random scan rc==0");
    SKV_CHECK(st.shed_chunks == st.num_chunks, "100% random binary flood shed");
    SKV_CHECK(dt_ms < (SKV_UNDER_SANITIZER ? 150.0 : 5.0),
              "64 KiB noise gate < 5 ms CPU (uninstrumented)");

    /* 2b. 64 KiB Base64 flood (contiguous + 76-col wrapped) -> 100% shed */
    char *b64 = (char *)malloc(sz64k);
    fill_random_base64(b64, sz64k, false, 0x1122334455667788ULL);
    t0 = skv_now_ms();
    rc = q4_skv_noise_gate_scan((const uint8_t *)b64, sz64k, &ncfg, mask, mask_sz, &st);
    dt_ms = skv_now_ms() - t0;
    printf("  64 KiB Base64 flood: shed=%u/%u chunks (%.2f%%), time=%.3f ms\n",
           st.shed_chunks, st.num_chunks, (double)st.shed_ratio * 100.0, dt_ms);
    SKV_CHECK(rc == 0 && st.shed_chunks == st.num_chunks, "100% contiguous Base64 flood shed");
    SKV_CHECK(dt_ms < (SKV_UNDER_SANITIZER ? 150.0 : 5.0),
              "64 KiB Base64 noise gate < 5 ms CPU (uninstrumented)");

    fill_random_base64(b64, sz64k, true, 0x8877665544332211ULL);
    rc = q4_skv_noise_gate_scan((const uint8_t *)b64, sz64k, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == st.num_chunks, "100% 76-col MIME Base64 flood shed");

    /* 2c. 32 KiB sustained hex & lockfile SHA-256 hash flood -> 100% shed */
    const size_t sz32k = 32768u;
    char *hex32 = (char *)malloc(sz32k);
    fill_random_hex(hex32, sz32k, true, 0xABCDEF0123456789ULL);
    rc = q4_skv_noise_gate_scan((const uint8_t *)hex32, sz32k, &ncfg, mask, mask_sz, &st);
    printf("  32 KiB Hex flood:    shed=%u/%u chunks (%.2f%%)\n",
           st.shed_chunks, st.num_chunks, (double)st.shed_ratio * 100.0);
    SKV_CHECK(rc == 0 && st.shed_chunks == st.num_chunks, "100% sustained hex flood shed");

    str_builder_t lock_sb;
    sb_init(&lock_sb, 16384u);
    uint64_t lst = 0x55AA33CC11997755ULL;
    for (int line = 0; line < 80; ++line) {
        char hbuf[65];
        fill_random_hex(hbuf, 64u, false, rng_next(&lst));
        hbuf[64] = '\0';
        char lbuf[128];
        snprintf(lbuf, sizeof(lbuf), "pkg_%03d sha256=%s\n", line, hbuf);
        sb_append(&lock_sb, lbuf);
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)lock_sb.data, lock_sb.len, &ncfg, mask, mask_sz, &st);
    printf("  Lockfile hash flood: shed=%u/%u chunks (%.2f%%)\n",
           st.shed_chunks, st.num_chunks, (double)st.shed_ratio * 100.0);
    SKV_CHECK(rc == 0 && st.shed_chunks == st.num_chunks, "100% lockfile SHA-256 hash flood shed");
    sb_free(&lock_sb);

    /* 2d. Minified high-entropy line flood -> 100% shed */
    char *min_line = (char *)malloc(8192u);
    uint64_t mst = 0x9988776655443322ULL;
    static const char k_min_alpha[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_!$%^&*()[]{}<>:;.,/+-=?~@#";
    const size_t min_alpha_len = sizeof(k_min_alpha) - 1u;
    for (size_t i = 0u; i < 8192u; ++i) {
        min_line[i] = k_min_alpha[rng_next(&mst) % min_alpha_len];
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)min_line, 8192u, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == st.num_chunks, "100% minified high-entropy flood shed");
    free(min_line);

    /* 2e. 0.00% FALSE SHEDDING on Clean Corpora: EN, AR, AR+Tashkeel, Quran Uthmani, JSON, C, Python */
    /* English prose + isolated UUID & SHA-256 hash protected by 16/64 flanking guard */
    str_builder_t en_sb;
    sb_init(&en_sb, 8192u);
    for (int i = 0; i < 20; ++i) {
        sb_append(&en_sb,
            "On-device inference requires bounded working memory so mobile applications remain "
            "responsive during long-document reading and structured code review. ");
        if (i == 10) {
            sb_append(&en_sb,
                "Audit record 550e8400-e29b-41d4-a716-446655440000 verified with digest "
                "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 cleanly. ");
        }
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)en_sb.data, en_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on English prose + isolated UUID/SHA256");
    /* Also test tiny short tail (60 bytes) */
    rc = q4_skv_noise_gate_scan((const uint8_t *)en_sb.data, 60u, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on 60 B short English tail");
    sb_free(&en_sb);

    /* Arabic prose WITHOUT Tashkeel */
    str_builder_t ar_sb;
    sb_init(&ar_sb, 8192u);
    for (int i = 0; i < 16; ++i) {
        sb_append(&ar_sb,
            "تنص المادة الرابعة عشرة من العقد على التزام الطرف الثاني بحماية البيانات المحلية "
            "وعدم نقل السجلات الحساسة خارج الهاتف المحمول تحت أي ظرف دون تفويض خطي مسبق.\n");
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)ar_sb.data, ar_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on Arabic without Tashkeel");
    sb_free(&ar_sb);

    /* Arabic prose WITH full Tashkeel */
    str_builder_t art_sb;
    sb_init(&art_sb, 8192u);
    for (int i = 0; i < 16; ++i) {
        sb_append(&art_sb,
            "يَجِبُ عَلَى المُطَوِّرِ أَنْ يَضْمَنَ دِقَّةَ الحِسَابَاتِ وَاسْتِقْرَارَ الذَّاكِرَةِ "
            "فِي الهَوَاتِفِ الذَّكِيَّةِ دُونَ تَفْرِيطٍ بِالْجَوْدَةِ اللُّغَوِيَّةِ أَوِ الأَمَانِ.\n");
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)art_sb.data, art_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on Arabic with Tashkeel");
    sb_free(&art_sb);

    /* Quranic Uthmani UTF-8 (Al-Fatihah + Al-Ikhlas + Uthmani dagger Alef, Alef Wasla, marks) */
    str_builder_t qur_sb;
    sb_init(&qur_sb, 8192u);
    for (int i = 0; i < 12; ++i) {
        sb_append(&qur_sb,
            "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝١ "
            "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ ۝٢ "
            "ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝٣ "
            "مَـٰلِكِ يَوْمِ ٱلدِّينِ ۝٤ "
            "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ ۝٥ "
            "ٱهْدِنَا ٱلصِّرَٰطَ ٱلْمُسْتَقِيمَ ۝٦\n");
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)qur_sb.data, qur_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on Quranic Uthmani UTF-8");
    sb_free(&qur_sb);

    /* Real JSON configuration (including compact single-line JSON & isolated token) */
    str_builder_t json_sb;
    sb_init(&json_sb, 8192u);
    sb_append(&json_sb, "{\"service\":\"harmony-mobile\",\"version\":\"8.0\",\"nodes\":[");
    for (int i = 0; i < 30; ++i) {
        char item[256];
        snprintf(item, sizeof(item),
                 "%s{\"id\":\"node-%02d\",\"region\":\"eu-west\",\"quota_mb\":2048,"
                 "\"enabled\":true,\"checksum\":\"a1b2c3d4e5f60718293a4b5c6d7e8f90\"}",
                 (i > 0) ? "," : "", i);
        sb_append(&json_sb, item);
    }
    sb_append(&json_sb, "]}\n");
    rc = q4_skv_noise_gate_scan((const uint8_t *)json_sb.data, json_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on compact JSON config");
    sb_free(&json_sb);

    /* Real C11 + Python source code */
    str_builder_t code_sb;
    sb_init(&code_sb, 8192u);
    for (int i = 0; i < 12; ++i) {
        sb_append(&code_sb,
            "static uint32_t clamp_budget(uint32_t req, uint32_t cap) {\n"
            "    if (req >= cap) return cap;\n"
            "    return (req == 0u) ? 16u : req;\n"
            "}\n"
            "def validate_policy(amount: int, ceiling: int, signed: bool) -> bool:\n"
            "    if amount <= ceiling and signed:\n"
            "        return True\n"
            "    return False\n");
    }
    rc = q4_skv_noise_gate_scan((const uint8_t *)code_sb.data, code_sb.len, &ncfg, mask, mask_sz, &st);
    SKV_CHECK(rc == 0 && st.shed_chunks == 0u, "0.00% false shedding on C11 & Python source code");
    sb_free(&code_sb);

    /* Mixed doc: clean header + 8 KiB Base64 dump + clean footer -> clean 100% kept, dump >95% shed */
    str_builder_t mix_sb;
    sb_init(&mix_sb, 16384u);
    for (int i = 0; i < 12; ++i) {
        sb_append(&mix_sb, "Header paragraph describing clean architecture invariants and budgets.\n");
    }
    size_t hdr_end = mix_sb.len;
    char *dump8k = (char *)malloc(8192u);
    fill_random_base64(dump8k, 8192u, false, 0x13579BDF2468ACE0ULL);
    sb_append_n(&mix_sb, dump8k, 8192u);
    sb_append(&mix_sb, "\n");
    size_t ftr_start = mix_sb.len;
    for (int i = 0; i < 12; ++i) {
        sb_append(&mix_sb, "Footer summary confirming deterministic verification results.\n");
    }
    free(dump8k);

    size_t mix_msz = q4_skv_noise_mask_bytes(mix_sb.len, ncfg.chunk_bytes);
    uint8_t *mix_mask = (uint8_t *)malloc(mix_msz);
    rc = q4_skv_noise_gate_scan((const uint8_t *)mix_sb.data, mix_sb.len, &ncfg, mix_mask, mix_msz, &st);
    SKV_CHECK(rc == 0, "Mixed doc noise gate rc==0");
    /* Verify 0 chunks inside clean header or clean footer were shed */
    uint32_t false_hdr = 0u, false_ftr = 0u;
    for (uint32_t c = 0u; c < st.num_chunks; ++c) {
        size_t cs = (size_t)c * ncfg.chunk_bytes;
        size_t ce = cs + ncfg.chunk_bytes;
        if (ce <= hdr_end && q4_skv_chunk_is_shed(mix_mask, c)) false_hdr++;
        if (cs >= ftr_start && q4_skv_chunk_is_shed(mix_mask, c)) false_ftr++;
    }
    SKV_CHECK(false_hdr == 0u && false_ftr == 0u, "Mixed doc: 0% false shed on clean header & footer");
    SKV_CHECK(st.shed_bytes >= 7800u, "Mixed doc: >95% of embedded 8 KiB Base64 flood shed");

    /* Verify compact helper copies clean bytes cleanly */
    uint8_t *comp = (uint8_t *)malloc(mix_sb.len + 1u);
    size_t comp_len = 0u;
    rc = q4_skv_noise_gate_compact((const uint8_t *)mix_sb.data, mix_sb.len, mix_mask,
                                   ncfg.chunk_bytes, comp, mix_sb.len, &comp_len);
    comp[comp_len] = '\0';
    SKV_CHECK(rc == 0 && comp_len < mix_sb.len - 7500u, "Compact dropped >7.5 KiB noise");
    SKV_CHECK(strstr((const char *)comp, "Header paragraph") != NULL &&
              strstr((const char *)comp, "Footer summary") != NULL,
              "Compact preserved clean header & footer verbatim");

    free(comp);
    free(mix_mask);
    sb_free(&mix_sb);
    free(hex32);
    free(b64);
    free(mask);
    free(rnd64);
}

/* =========================================================================
 * Test 3: Bilingual EN+AR Normalizer
 * ========================================================================= */

static void test_bilingual_normalizer(void) {
    printf("--- [Test 3] Bilingual EN+AR+Code UTF-8 Normalizer ---\n");
    char n1[64], n2[64];

    /* Arabic Tashkeel + Tatweel + Alef + Ta-Marbuta equivalence */
    const char *ar_v1 = "الإتِّفَاقِيَّةُ";
    const char *ar_v2 = "الاتفاقيه";
    size_t l1 = q4_skv_normalize_symbol(ar_v1, strlen(ar_v1), n1, sizeof(n1));
    size_t l2 = q4_skv_normalize_symbol(ar_v2, strlen(ar_v2), n2, sizeof(n2));
    SKV_CHECK(l1 > 0u && l1 == l2 && memcmp(n1, n2, l1) == 0,
              "Arabic Tashkeel + Alef Hamza + Ta-Marbuta normalize identically");

    /* Quranic Alef Wasla + Dagger Alef + Tatweel */
    const char *q_v1 = "ٱلرَّحْمَـٰنِ";
    const char *q_v2 = "الرحمن";
    l1 = q4_skv_normalize_symbol(q_v1, strlen(q_v1), n1, sizeof(n1));
    l2 = q4_skv_normalize_symbol(q_v2, strlen(q_v2), n2, sizeof(n2));
    SKV_CHECK(l1 > 0u && l1 == l2 && memcmp(n1, n2, l1) == 0,
              "Quranic Alef Wasla + Tatweel + Dagger Alef normalize identically");

    /* Eastern-Arabic & Extended Arabic-Indic digits + thousands separator -> ASCII */
    const char *d_ar = "٢٥٠٬٠٠٠";
    const char *d_fa = "۲۵۰۰۰۰";
    l1 = q4_skv_normalize_symbol(d_ar, strlen(d_ar), n1, sizeof(n1));
    l2 = q4_skv_normalize_symbol(d_fa, strlen(d_fa), n2, sizeof(n2));
    SKV_CHECK(l1 == 6u && strcmp(n1, "250000") == 0, "Eastern-Arabic digits + sep -> 250000");
    SKV_CHECK(l2 == 6u && strcmp(n2, "250000") == 0, "Extended Arabic-Indic digits -> 250000");

    /* ASCII lowercasing */
    l1 = q4_skv_normalize_symbol("VerifyAccess_99B", 16u, n1, sizeof(n1));
    SKV_CHECK(l1 == 16u && strcmp(n1, "verifyaccess_99b") == 0, "ASCII code identifier lowercased");

    /* Malformed UTF-8 safety (overlong, surrogate U+D800, >U+10FFFF, truncated) */
    const uint8_t bad_utf8[] = { 0xC0u, 0xAFu, 0xEDu, 0xA0u, 0x80u, 'O', 'K', 0xF4u, 0x90u, 0x80u, 0x80u, 0xE2u };
    l1 = q4_skv_normalize_symbol((const char *)bad_utf8, sizeof(bad_utf8), n1, sizeof(n1));
    SKV_CHECK(l1 == 2u && strcmp(n1, "ok") == 0, "Malformed UTF-8 safely skipped without OOB");
}

/* =========================================================================
 * Test 4: 144 B Bloom 0.00% FPR (0/500) + Decoupled Targeted Fetch vs Global Escalation
 * ========================================================================= */

static void test_bloom_and_decoupled_spill(void) {
    printf("--- [Test 4] 144 B Bloom 0/500 Decoy FPR & Decoupled Spill Routing ---\n");
    q4_skv_bloom_t bl;
    q4_skv_bloom_init(&bl);
    SKV_CHECK(sizeof(bl.bits) == 144u, "Bloom bitset is exact 144 B (1,152 bits)");

    /* Insert 24 bilingual EN + AR + Code symbols */
    for (int i = 0; i < 20; ++i) {
        char sym[64];
        snprintf(sym, sizeof(sym), "EVICTED_SYM_%04d_X9", i);
        SKV_CHECK(q4_skv_bloom_insert_symbol(&bl, sym, strlen(sym)), "Bloom insert EN/code sym");
    }
    const char *ar_syms[4] = {
        "المُعَاهَدَة", "التَّعْوِيض", "السَّقْف", "التَّفْوِيض"
    };
    const char *ar_queries[4] = {
        "المعاهده", "التعويض", "السقف", "التفويض"
    };
    for (int i = 0; i < 4; ++i) {
        SKV_CHECK(q4_skv_bloom_insert_symbol(&bl, ar_syms[i], strlen(ar_syms[i])),
                  "Bloom insert Arabic Tashkeel sym");
    }
    SKV_CHECK(!q4_skv_bloom_is_saturated(&bl), "24 symbols well below 50% saturation fuse");

    /* 100% recall on all 24 inserted symbols (including normalized Arabic variants!) */
    for (int i = 0; i < 20; ++i) {
        char sym[64];
        snprintf(sym, sizeof(sym), "evicted_sym_%04d_x9", i);
        SKV_CHECK(q4_skv_bloom_contains_symbol(&bl, sym, strlen(sym)), "Bloom recall EN/code sym");
    }
    for (int i = 0; i < 4; ++i) {
        SKV_CHECK(q4_skv_bloom_contains_symbol(&bl, ar_queries[i], strlen(ar_queries[i])),
                  "Bloom recall normalized Arabic symbol");
    }

    /* 500 unseen decoys -> assert 0/500 (0.00% FPR!) */
    uint32_t decoy_fp = 0u;
    for (int i = 0; i < 500; ++i) {
        char dec[64];
        snprintf(dec, sizeof(dec), "UNSEEN_DECOY_PROBE_%05d_Z", i);
        if (q4_skv_bloom_contains_symbol(&bl, dec, strlen(dec))) {
            decoy_fp++;
        }
    }
    printf("  144 B Bloom (24 inserted, fill=%.1f%%): unseen-decoy FPR = %u/500 (%.2f%%)\n",
           (double)q4_skv_bloom_fill_ratio(&bl) * 100.0, decoy_fp, (double)decoy_fp / 5.0);
    SKV_CHECK(decoy_fp == 0u, "0.00% unseen-decoy Bloom FPR (0/500)");

    /* Saturation fuse: verify exact > 576 bits (> 50%) trigger */
    bool tripped_at_right_point = false;
    for (int i = 0; i < 600; ++i) {
        char ov[64];
        snprintf(ov, sizeof(ov), "SAT_OVERFLOW_ITEM_%05d", i);
        (void)q4_skv_bloom_insert_symbol(&bl, ov, strlen(ov));
        if (bl.bit_popcount <= 576u) {
            SKV_CHECK(!q4_skv_bloom_is_saturated(&bl), "Not saturated at <= 50% fill");
        } else {
            SKV_CHECK(q4_skv_bloom_is_saturated(&bl), "Saturated immediately at > 50% fill");
            tripped_at_right_point = true;
            break;
        }
    }
    SKV_CHECK(tripped_at_right_point, "Saturation fuse tripped cleanly past 50%");

    /* Engine 3-way routing test */
    /* Case A: Normal 16k-token doc with 8 buried needles (all fit in O(1) register) -> 0 false escalations! */
    static const char k_bg[] =
        "Routine telemetry status note confirming normal background operation across nominal nodes.\n";
    str_builder_t doc_a;
    sb_init(&doc_a, 131072u);
    for (int i = 0; i < 900; ++i) {
        if (i % 100 == 50 && i < 850) {
            char ndl[128];
            snprintf(ndl, sizeof(ndl), "NEEDLE-%02d: Authorization key KRX-%04d-99Q expires 2029.\n",
                     i / 100, 1000 + i);
            sb_append(&doc_a, ndl);
        } else {
            sb_append(&doc_a, k_bg);
        }
    }
    q4_skv_config_t cfg_a;
    q4_skv_config_default(&cfg_a);
    q4_skv_engine_t *eng_a = q4_skv_engine_create(&cfg_a);
    SKV_CHECK(eng_a != NULL && q4_skv_ingest(eng_a, doc_a.data, doc_a.len, NULL) == 0,
              "Case A 16k doc ingest");
    uint32_t fast_o1_ok = 0u;
    for (int k = 0; k < 8; ++k) {
        char q[64];
        snprintf(q, sizeof(q), "What is key KRX-%04d-99Q?", 1000 + k * 100 + 50);
        q4_skv_spill_query_result_t qres;
        SKV_CHECK(q4_skv_query_spill(eng_a, q, strlen(q), &qres) == 0, "Case A query_spill rc==0");
        if (qres.route == Q4_SKV_ROUTE_FAST_O1 && qres.active_register_hits > 0u) {
            fast_o1_ok++;
        }
    }
    SKV_CHECK(fast_o1_ok == 8u, "Case A: 8/8 retained needles served via FAST_O1 (0 false escalations!)");
    q4_skv_engine_destroy(eng_a);
    sb_free(&doc_a);

    /* Case B: Controlled eviction -> kept => FAST_O1, evicted => TARGETED_FETCH w/ exact [byte_start, byte_end) */
    q4_skv_config_t cfg_b;
    q4_skv_config_default(&cfg_b);
    cfg_b.max_salient_tokens = 256u;
    cfg_b.sink_tokens        = 16u;
    cfg_b.recent_tokens      = 32u;
    cfg_b.max_spans          = 6u;
    cfg_b.max_span_toks      = 24u;
    cfg_b.max_merge_toks     = 32u;

    str_builder_t doc_b;
    sb_init(&doc_b, 65536u);
    sb_append(&doc_b, "System header initializing document register cleanly.\n");
    for (int i = 0; i < 40; ++i) {
        for (int pad = 0; pad < 5; ++pad) sb_append(&doc_b, k_bg);
        char cl[160];
        if (i == 35) {
            snprintf(cl, sizeof(cl),
                     "بند %d: يُحظر تجاوز سقف ٣٥٠٬٠٠٠ ريال لعقد الحوسبة السحابية المرجعي ARCL-3599.\n", i);
        } else {
            snprintf(cl, sizeof(cl),
                     "Clause %02d identifier EVREC-%04d-Z7 sets threshold %d USD.\n",
                     i, 5000 + i, 10000 + i * 500);
        }
        sb_append(&doc_b, cl);
    }
    for (int pad = 0; pad < 6; ++pad) sb_append(&doc_b, k_bg);

    q4_skv_engine_t *eng_b = q4_skv_engine_create(&cfg_b);
    SKV_CHECK(eng_b != NULL && q4_skv_ingest(eng_b, doc_b.data, doc_b.len, NULL) == 0,
              "Case B controlled-eviction ingest");
    q4_skv_engine_stats_t stb;
    (void)q4_skv_get_stats(eng_b, &stb);
    printf("  Case B (budget=256): doc_tok=%u active=%u spans=%u spill_dir=%u bloom_fill=%.1f%%\n",
           stb.doc_tokens, stb.active_tokens, stb.num_spans, stb.spill_dir_count,
           (double)stb.bloom_fill_ratio * 100.0);
    SKV_CHECK(stb.active_tokens <= 256u, "Case B active_tokens <= 256");
    SKV_CHECK(!stb.bloom_saturated && !stb.spill_dir_overflowed, "Case B Bloom below saturation");

    /* Find at least one kept EVREC and one evicted EVREC and verify decoupled routes! */
    uint32_t saw_fast = 0u, saw_targeted = 0u, targeted_slice_ok = 0u;
    for (int i = 0; i < 40; ++i) {
        if (i == 35) continue;
        char sym[32];
        snprintf(sym, sizeof(sym), "EVREC-%04d-Z7", 5000 + i);
        q4_skv_spill_query_result_t qres;
        SKV_CHECK(q4_skv_query_spill(eng_b, sym, strlen(sym), &qres) == 0, "Case B query rc==0");
        if (q4_skv_active_contains_symbol(eng_b, sym, strlen(sym))) {
            if (qres.route == Q4_SKV_ROUTE_FAST_O1) saw_fast++;
        } else {
            /* Evicted symbol MUST NOT silently pass as FAST_O1! */
            SKV_CHECK(qres.route == Q4_SKV_ROUTE_TARGETED_FETCH,
                      "Evicted symbol routed to TARGETED_FETCH (0 silent false passes)");
            if (qres.route == Q4_SKV_ROUTE_TARGETED_FETCH && qres.fetch_span_count > 0u) {
                saw_targeted++;
                char slice[512];
                size_t slen = 0u;
                int rrc = q4_skv_read_doc_slice(eng_b,
                                                qres.fetch_spans[0].byte_start,
                                                qres.fetch_spans[0].byte_end,
                                                slice, sizeof(slice), &slen);
                if (rrc == 0 && strstr(slice, sym) != NULL) {
                    targeted_slice_ok++;
                }
            }
        }
    }
    SKV_CHECK(saw_fast > 0u && saw_targeted > 0u && targeted_slice_ok == saw_targeted,
              "Case B: decoupled FAST_O1 + exact [byte_start,byte_end) TARGETED_FETCH recovery");
    q4_skv_engine_destroy(eng_b);
    sb_free(&doc_b);

    /* Case C: Extreme overload (> 50% Bloom saturation / spill overflow) -> GLOBAL_ESCALATE (0 silent passes) */
    str_builder_t doc_c;
    sb_init(&doc_c, 131072u);
    for (int i = 0; i < 450; ++i) {
        char line[128];
        snprintf(line, sizeof(line), "UniqueSecretAlpha_%04d_Beta_%04d_Gamma_%04d value %d.\n",
                 i, i + 1000, i + 2000, i * 17);
        sb_append(&doc_c, line);
    }
    q4_skv_engine_t *eng_c = q4_skv_engine_create(&cfg_b);
    SKV_CHECK(eng_c != NULL && q4_skv_ingest(eng_c, doc_c.data, doc_c.len, NULL) == 0,
              "Case C overload ingest");
    q4_skv_engine_stats_t stc;
    (void)q4_skv_get_stats(eng_c, &stc);
    SKV_CHECK(stc.bloom_saturated || stc.spill_dir_overflowed, "Case C tripped saturation/overflow fuse");
    q4_skv_spill_query_result_t qres_c;
    const char *q_ov = "UniqueSecretAlpha_0225_Beta_1225_Gamma_2225";
    SKV_CHECK(q4_skv_query_spill(eng_c, q_ov, strlen(q_ov), &qres_c) == 0, "Case C query rc==0");
    SKV_CHECK(qres_c.route == Q4_SKV_ROUTE_GLOBAL_ESCALATE,
              "Case C saturated/overflowed -> GLOBAL_ESCALATE (0 silent false passes!)");
    q4_skv_engine_destroy(eng_c);
    sb_free(&doc_c);
}

/* =========================================================================
 * Test 5: Free GDN ||delta_t||_2 Spike Capture + Non-Finite Guard
 * ========================================================================= */

static void test_gdn_delta_spike_capture(void) {
    printf("--- [Test 5] Free GDN ||delta_t||_2 Value-Prediction Residual Spike Capture ---\n");
    /* Purely uniform repeated prose with zero unique lexical cues */
    static const char k_uni[] =
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu.\n";
    str_builder_t sb;
    sb_init(&sb, 65536u);
    for (int i = 0; i < 400; ++i) {
        sb_append(&sb, k_uni);
    }

    uint32_t ntok = 0u;
    SKV_CHECK(q4_skv_tokenize_utf8(sb.data, sb.len, NULL, 0u, &ntok) == 0 && ntok > 4000u,
              "Uniform prose > 4,000 tokens");

    float *gdn = (float *)malloc((size_t)ntok * sizeof(float));
    float *qsa = (float *)malloc((size_t)ntok * sizeof(float));
    for (uint32_t t = 0u; t < ntok; ++t) {
        gdn[t] = 0.40f + 0.02f * (float)(t & 7u);
        qsa[t] = 0.10f;
    }
    /* Inject sharp GDN ||delta_t||_2 surprise spike at 47% depth + NaN/Inf poison elsewhere */
    const uint32_t spike_tok = (ntok * 47u) / 100u;
    gdn[spike_tok - 1u] = 9.5f;
    gdn[spike_tok]      = 14.2f;
    gdn[spike_tok + 1u] = 10.8f;
    gdn[200u]           = NAN;
    gdn[201u]           = INFINITY;
    gdn[202u]           = -5.0f;
    qsa[spike_tok]      = 6.0f;

    q4_skv_config_t cfg;
    q4_skv_config_default(&cfg);
    cfg.max_salient_tokens = 512u;
    cfg.sink_tokens        = 32u;
    cfg.recent_tokens      = 64u;
    cfg.max_spans          = 8u;

    q4_skv_signals_t sig;
    memset(&sig, 0, sizeof(sig));
    sig.gdn_delta_l2   = gdn;
    sig.qsa_attn_score = qsa;
    sig.n_tokens       = ntok;

    q4_skv_selection_t *sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));
    SKV_CHECK(q4_skv_select_spans(sb.data, sb.len, NULL, 0u, &sig, &cfg, sel) == 0,
              "select_spans with GDN ||delta_t||_2 + NaN/Inf succeeded");
    SKV_CHECK(sel->active_token_count <= 512u, "GDN selection respects O(1) budget");

    bool captured_spike = false;
    bool all_finite = true;
    for (uint32_t s = 0u; s < sel->num_spans; ++s) {
        if (!isfinite(sel->spans[s].score) || !isfinite(sel->spans[s].gdn_peak)) {
            all_finite = false;
        }
        if (sel->spans[s].tok_start <= spike_tok && spike_tok < sel->spans[s].tok_end &&
            sel->spans[s].gdn_peak >= 14.0f) {
            captured_spike = true;
        }
    }
    SKV_CHECK(all_finite, "Zero NaN/Inf scores after NaN/Inf/neg signal injection");
    SKV_CHECK(captured_spike, "GDN ||delta_t||_2 residual spike captured verbatim into salient span");

    free(sel);
    free(qsa);
    free(gdn);
    sb_free(&sb);
}

/* =========================================================================
 * Test 6: Incremental apply_diff() — 1-Char Code Flip, Arabic Clause Parity, >= 10x Speedup
 * ========================================================================= */

static void test_incremental_diff_parity_and_speedup(void) {
    printf("--- [Test 6] Incremental O(delta) apply_diff(): 1-Char Flip, Arabic Parity & >=10x Speedup ---\n");
    static const char k_pad[] =
        "The maintenance ledger records routine diagnostic heartbeats across worker partitions "
        "and archives operational metrics in chronological sequence without modification.\n";

    str_builder_t sb;
    sb_init(&sb, 524288u);
    sb_append(&sb, "Document Header: Harmony V8 Policy & Code Repository Specification.\n\n");

    /* Embed 4 KiB Base64 noise region at ~15% depth */
    for (int i = 0; i < 300; ++i) sb_append(&sb, k_pad);
    size_t noise_pos = sb.len;
    char *b64_4k = (char *)malloc(4096u);
    fill_random_base64(b64_4k, 4096u, false, 0xCAFE112233445566ULL);
    sb_append_n(&sb, b64_4k, 4096u);
    sb_append(&sb, "\n\n");
    free(b64_4k);

    for (int i = 0; i < 650; ++i) sb_append(&sb, k_pad);

    /* Plant Python authorization logic at ~50% depth */
    size_t code_pos = sb.len;
    const char *orig_code =
        "def authorize_wire_transfer(balance, limit_cap, mfa_verified):\n"
        "    if balance >= limit_cap and mfa_verified:\n"
        "        return True\n"
        "    return False\n\n";
    sb_append(&sb, orig_code);

    for (int i = 0; i < 500; ++i) sb_append(&sb, k_pad);

    /* Plant Arabic legal clause at ~75% depth */
    size_t ar_pos = sb.len;
    const char *orig_ar =
        "المادة ١٤: لا يجوز تجاوز سقف ٢٥٠٬٠٠٠ ريال سعودي ما لم يصدر تفويض خطي معتمد.\n\n";
    sb_append(&sb, orig_ar);

    for (int i = 0; i < 450; ++i) sb_append(&sb, k_pad);
    sb_append(&sb, "Document Footer: End of verified specification record.\n");

    q4_skv_config_t cfg;
    q4_skv_config_default(&cfg);
    q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
    SKV_CHECK(eng != NULL, "Create diff engine");

    double t0 = skv_now_ms();
    SKV_CHECK(q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0, "Full ingest 40k+ tok doc");
    double full_ingest_ms = skv_now_ms() - t0;

    q4_skv_engine_stats_t st0;
    (void)q4_skv_get_stats(eng, &st0);
    SKV_CHECK(st0.doc_tokens >= 32000u, "Diff benchmark doc >= 32k tokens");
    SKV_CHECK(st0.active_tokens <= Q4_SKV_DEFAULT_BUDGET_TOKS, "Active tokens <= 2,048");

    char *act_buf = (char *)malloc(65536u);
    size_t act_len = 0u;
    SKV_CHECK(q4_skv_extract_active_text(eng, act_buf, 65536u, &act_len) == 0, "Extract initial active text");
    SKV_CHECK(strstr(act_buf, "balance >= limit_cap") != NULL, "Initial active register holds '>='");
    SKV_CHECK(strstr(act_buf, "٢٥٠٬٠٠٠") != NULL, "Initial active register holds Arabic ٢٥٠٬٠٠٠ clause");

    /* 6a. 1-character logic flip: ">=" -> ">" */
    const char *ge_ptr = strstr(sb.data + code_pos, ">=");
    SKV_CHECK(ge_ptr != NULL, "Locate '>=' offset");
    size_t ge_off = (size_t)(ge_ptr - sb.data);

    q4_skv_diff_result_t dres;
    double dt0 = skv_now_ms();
    SKV_CHECK(q4_skv_apply_diff(eng, ge_off, ge_off + 2u, ">", 1u, &dres) == 0,
              "apply_diff 1-char '>=' -> '>'");
    double diff_ms = skv_now_ms() - dt0;
    printf("  32k+ doc (%u tok, %zu B): full_ingest=%.2f ms, apply_diff=%.3f ms (%.1fx speedup), prefix_reuse=%u tok\n",
           st0.doc_tokens, sb.len, full_ingest_ms, diff_ms,
           full_ingest_ms / (diff_ms > 1e-4 ? diff_ms : 1e-4), dres.prefix_reusable_tokens);
    SKV_CHECK(dres.prefix_reusable_tokens > st0.doc_tokens / 3u,
              "Exact QSA/GDN prefix reuse reported past 33% of doc");
    SKV_CHECK(dres.rescanned_bytes < sb.len / 20u, "O(delta) rescanned < 5% of doc bytes");
    SKV_CHECK(full_ingest_ms / (diff_ms > 1e-4 ? diff_ms : 1e-4) >= 10.0,
              "apply_diff >= 10x faster than full re-scan");

    SKV_CHECK(q4_skv_extract_active_text(eng, act_buf, 65536u, &act_len) == 0, "Extract post-flip text");
    SKV_CHECK(strstr(act_buf, "balance > limit_cap") != NULL, "Post-diff active register has flipped '>'");
    SKV_CHECK(strstr(act_buf, "balance >= limit_cap") == NULL, "Stale '>=' evicted cleanly");

    /* Sync shadow string for full-ingest parity check */
    memmove(sb.data + ge_off + 1u, sb.data + ge_off + 2u, sb.len - (ge_off + 2u) + 1u);
    sb.data[ge_off] = '>';
    sb.len -= 1u;
    ar_pos -= 1u;

    /* 6b. Boolean logic flip: "return True" -> "return False" */
    const char *rt_ptr = strstr(sb.data + code_pos, "return True");
    SKV_CHECK(rt_ptr != NULL, "Locate 'return True'");
    size_t rt_off = (size_t)(rt_ptr - sb.data);
    SKV_CHECK(q4_skv_apply_diff(eng, rt_off, rt_off + 11u, "return False", 12u, &dres) == 0,
              "apply_diff 'return True' -> 'return False'");
    SKV_CHECK(q4_skv_extract_active_text(eng, act_buf, 65536u, &act_len) == 0, "Extract post-bool text");
    SKV_CHECK(strstr(act_buf, "return True") == NULL && strstr(act_buf, "return False") != NULL,
              "Boolean logic flip parity verified in active register");

    /* Update shadow string */
    str_builder_t sb2;
    sb_init(&sb2, sb.len + 16u);
    sb_append_n(&sb2, sb.data, rt_off);
    sb_append(&sb2, "return False");
    sb_append_n(&sb2, sb.data + rt_off + 11u, sb.len - (rt_off + 11u));
    ar_pos += 1u;

    /* 6c. Arabic legal clause edit: "٢٥٠٬٠٠٠" -> "١٠٠٬٠٠٠" */
    const char *old_amt = "٢٥٠٬٠٠٠";
    const char *new_amt = "١٠٠٬٠٠٠";
    const char *ar_ptr = strstr(sb2.data + ar_pos - 16u, old_amt);
    SKV_CHECK(ar_ptr != NULL, "Locate Arabic amount ٢٥٠٬٠٠٠");
    size_t amt_off = (size_t)(ar_ptr - sb2.data);
    SKV_CHECK(q4_skv_apply_diff(eng, amt_off, amt_off + strlen(old_amt),
                                new_amt, strlen(new_amt), &dres) == 0,
              "apply_diff Arabic legal clause amount edit");
    SKV_CHECK(q4_skv_extract_active_text(eng, act_buf, 65536u, &act_len) == 0, "Extract post-AR text");
    SKV_CHECK(strstr(act_buf, new_amt) != NULL && strstr(act_buf, old_amt) == NULL,
              "Arabic legal clause edit reflected verbatim (stale amount gone)");

    /* Full from-scratch parity comparison on final edited doc */
    str_builder_t sb3;
    sb_init(&sb3, sb2.len + 16u);
    sb_append_n(&sb3, sb2.data, amt_off);
    sb_append(&sb3, new_amt);
    sb_append_n(&sb3, sb2.data + amt_off + strlen(old_amt), sb2.len - (amt_off + strlen(old_amt)));

    q4_skv_engine_t *eng_ref = q4_skv_engine_create(&cfg);
    SKV_CHECK(eng_ref != NULL && q4_skv_ingest(eng_ref, sb3.data, sb3.len, NULL) == 0,
              "Full re-ingest parity reference");
    char *ref_buf = (char *)malloc(65536u);
    size_t ref_len = 0u;
    SKV_CHECK(q4_skv_extract_active_text(eng_ref, ref_buf, 65536u, &ref_len) == 0, "Extract ref text");
    SKV_CHECK(strstr(ref_buf, "balance > limit_cap") != NULL &&
              strstr(ref_buf, "return False") != NULL &&
              strstr(ref_buf, new_amt) != NULL,
              "Incremental apply_diff matches full re-ingest on code flip + Arabic clause parity");

    /* 6d. Pure noise-only edit inside embedded 4 KiB Base64 block */
    SKV_CHECK(q4_skv_apply_diff(eng, noise_pos + 1024u, noise_pos + 1056u,
                                "QkFTRTY0Tk9JU0VFRElUQkxPQ0sxMjM0", 32u, &dres) == 0,
              "apply_diff pure noise edit");
    SKV_CHECK(dres.noise_only_edit, "Pure noise edit flagged noise_only_edit==true");

    /* 6e. No-op edit */
    SKV_CHECK(q4_skv_apply_diff(eng, 0u, 8u, "Document", 8u, &dres) == 0 && dres.noop_edit,
              "No-op edit returns noop_edit==true");

    /* 6f. 128k-token scale O(delta) diff speedup benchmark */
    {
        str_builder_t sb128;
        sb_init(&sb128, 1200000u);
        sb_append(&sb128, "Header 128k context scaling benchmark.\n");
        size_t mid_off = 0u;
        for (int i = 0; i < 6600; ++i) {
            if (i == 3300) {
                mid_off = sb128.len;
                sb_append(&sb128, "if retry_count >= 5: return False\n");
            } else {
                sb_append(&sb128, k_pad);
            }
        }
        q4_skv_engine_t *eng128 = q4_skv_engine_create(&cfg);
        double f0 = skv_now_ms();
        int irc = q4_skv_ingest(eng128, sb128.data, sb128.len, NULL);
        double f128_ms = skv_now_ms() - f0;
        q4_skv_engine_stats_t s128;
        (void)q4_skv_get_stats(eng128, &s128);
        SKV_CHECK(irc == 0 && s128.doc_tokens >= 128000u, "128k-token doc ingested");
        SKV_CHECK(s128.active_tokens <= Q4_SKV_DEFAULT_BUDGET_TOKS, "128k active tokens <= 2,048");

        const char *ge128 = strstr(sb128.data + mid_off, ">=");
        size_t off128 = (size_t)(ge128 - sb128.data);
        q4_skv_diff_result_t dr128;
        double d0 = skv_now_ms();
        int drc = q4_skv_apply_diff(eng128, off128, off128 + 2u, ">", 1u, &dr128);
        double d128_ms = skv_now_ms() - d0;
        double sp128 = f128_ms / (d128_ms > 1e-4 ? d128_ms : 1e-4);
        printf("  128k doc (%u tok, %zu B): full_ingest=%.2f ms, apply_diff=%.3f ms (%.1fx speedup), prefix_reuse=%u tok\n",
               s128.doc_tokens, sb128.len, f128_ms, d128_ms, sp128, dr128.prefix_reusable_tokens);
        SKV_CHECK(drc == 0 && sp128 >= 10.0, "128k apply_diff >= 10x faster than full re-scan");
        SKV_CHECK(dr128.prefix_reusable_tokens > 60000u, "128k exact prefix reuse > 60k tokens");
        q4_skv_engine_destroy(eng128);
        sb_free(&sb128);
    }

    free(ref_buf);
    free(act_buf);
    q4_skv_engine_destroy(eng_ref);
    q4_skv_engine_destroy(eng);
    sb_free(&sb3);
    sb_free(&sb2);
    sb_free(&sb);
}

/* =========================================================================
 * Test 7: Fail-Closed CRC32 Snapshot Serialization ("Q4SK")
 * ========================================================================= */

static void test_snapshot_fail_closed(void) {
    printf("--- [Test 7] Fail-Closed CRC32 Snapshot Serialization (Q4SK) ---\n");
    q4_skv_config_t cfg;
    q4_skv_config_default(&cfg);
    cfg.max_salient_tokens = 256u;
    cfg.sink_tokens = 16u;
    cfg.recent_tokens = 32u;
    cfg.max_spans = 4u;

    str_builder_t sb;
    sb_init(&sb, 32768u);
    for (int i = 0; i < 30; ++i) {
        char line[128];
        snprintf(line, sizeof(line), "Record SNAPKEY_%04d tracks quota %d USD reliably.\n", i, 500 + i);
        sb_append(&sb, line);
    }

    q4_skv_engine_t *e1 = q4_skv_engine_create(&cfg);
    q4_skv_engine_t *e2 = q4_skv_engine_create(&cfg);
    SKV_CHECK(q4_skv_ingest(e1, sb.data, sb.len, NULL) == 0, "Snapshot source ingest");

    size_t need = q4_skv_snapshot_size(e1);
    uint8_t *buf = (uint8_t *)malloc(need + 8u);
    size_t written = 0u;
    SKV_CHECK(q4_skv_snapshot_save(e1, buf, need, &written) == 0 && written == need,
              "Snapshot save exact bytes");
    SKV_CHECK(q4_skv_snapshot_load(e2, buf, written) == 0, "Snapshot clean load");

    q4_skv_bloom_t b1, b2;
    (void)q4_skv_get_bloom(e1, &b1);
    (void)q4_skv_get_bloom(e2, &b2);
    SKV_CHECK(memcmp(&b1, &b2, sizeof(b1)) == 0, "Snapshot Bloom bit-identical");

    /* Tamper tests: magic, header CRC, payload bit-flip, truncation, trailing byte */
    uint8_t *bad = (uint8_t *)malloc(written + 4u);
    memcpy(bad, buf, written);
    bad[0] ^= 0x01u;
    SKV_CHECK(q4_skv_snapshot_load(e2, bad, written) == -1, "Reject corrupted magic");

    memcpy(bad, buf, written);
    bad[written - 1u] ^= 0x80u;
    SKV_CHECK(q4_skv_snapshot_load(e2, bad, written) == -1, "Reject payload CRC tamper");

    SKV_CHECK(q4_skv_snapshot_load(e2, buf, written - 1u) == -1, "Reject truncated snapshot");

    memcpy(bad, buf, written);
    bad[written] = 0xAAu;
    SKV_CHECK(q4_skv_snapshot_load(e2, bad, written + 1u) == -1, "Reject trailing garbage");

    /* Verify e2 state stayed uncorrupted after all failed loads */
    q4_skv_bloom_t b2_after;
    (void)q4_skv_get_bloom(e2, &b2_after);
    SKV_CHECK(memcmp(&b1, &b2_after, sizeof(b1)) == 0, "Failed loads leave engine state untouched");

    free(bad);
    free(buf);
    q4_skv_engine_destroy(e2);
    q4_skv_engine_destroy(e1);
    sb_free(&sb);
}

/* =========================================================================
 * Test 8: Thread-Safe Concurrent Reader/Writer TSan Stress (6 Threads)
 * ========================================================================= */

typedef struct tsan_ctx {
    q4_skv_engine_t *eng;
    _Atomic int      stop;
    _Atomic uint64_t reader_ops;
    _Atomic uint64_t writer_ops;
    _Atomic int      errors;
} tsan_ctx_t;

static void *tsan_reader_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    static const char *const k_qs[4] = {
        "Check KEY_0010 threshold",
        "السقف المالي لعقد المادة",
        "authorize_transfer balance",
        "UNSEEN_TSAN_PROBE_9999"
    };
    uint32_t iter = 0u;
    char tmp[1024];
    while (!atomic_load_explicit(&ctx->stop, memory_order_acquire) && iter < 400u) {
        const char *q = k_qs[iter & 3u];
        q4_skv_spill_query_result_t qres;
        if (q4_skv_query_spill(ctx->eng, q, strlen(q), &qres) != 0) {
            atomic_fetch_add(&ctx->errors, 1);
        }
        q4_skv_engine_stats_t st;
        if (q4_skv_get_stats(ctx->eng, &st) != 0) {
            atomic_fetch_add(&ctx->errors, 1);
        }
        q4_skv_span_t spans[Q4_SKV_MAX_SPANS + 2u];
        uint32_t nsp = 0u;
        if (q4_skv_get_spans(ctx->eng, spans, Q4_SKV_MAX_SPANS + 2u, &nsp) != 0) {
            atomic_fetch_add(&ctx->errors, 1);
        }
        (void)q4_skv_active_contains_symbol(ctx->eng, "KEY_0010", 8u);
        size_t w = 0u;
        (void)q4_skv_read_doc_slice(ctx->eng, 0u, 16u, tmp, sizeof(tmp), &w);
        atomic_fetch_add_explicit(&ctx->reader_ops, 1ULL, memory_order_relaxed);
        iter++;
    }
    return NULL;
}

static void *tsan_writer_fn(void *arg) {
    tsan_ctx_t *ctx = (tsan_ctx_t *)arg;
    for (uint32_t i = 0u; i < 40u; ++i) {
        q4_skv_diff_result_t dres;
        const char *patch = ((i & 1u) == 0u) ? "LIMIT_8800" : "LIMIT_9900";
        if (q4_skv_apply_diff(ctx->eng, 128u, 138u, patch, 10u, &dres) != 0) {
            atomic_fetch_add(&ctx->errors, 1);
        }
        atomic_fetch_add_explicit(&ctx->writer_ops, 1ULL, memory_order_relaxed);
    }
    return NULL;
}

static void test_tsan_concurrent_rw(void) {
    printf("--- [Test 8] Thread-Safe Concurrent Reader/Writer Stress (6 Threads) ---\n");
    str_builder_t sb;
    sb_init(&sb, 32768u);
    sb_append(&sb, "Header prefix for concurrent TSan rwlock verification across threads. ");
    sb_append(&sb, "Target mutable window starts cleanly right around here: LIMIT_7700 and continues.\n");
    for (int i = 0; i < 120; ++i) {
        char ln[128];
        snprintf(ln, sizeof(ln), "Routine worker entry %04d with symbol KEY_%04d and العربية.\n", i, i);
        sb_append(&sb, ln);
    }

    q4_skv_config_t cfg;
    q4_skv_config_default(&cfg);
    q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
    SKV_CHECK(eng != NULL && q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0, "TSan initial ingest");

    tsan_ctx_t ctx;
    ctx.eng = eng;
    atomic_init(&ctx.stop, 0);
    atomic_init(&ctx.reader_ops, 0ULL);
    atomic_init(&ctx.writer_ops, 0ULL);
    atomic_init(&ctx.errors, 0);

    pthread_t readers[4];
    pthread_t writers[2];
    for (int i = 0; i < 4; ++i) pthread_create(&readers[i], NULL, tsan_reader_fn, &ctx);
    for (int i = 0; i < 2; ++i) pthread_create(&writers[i], NULL, tsan_writer_fn, &ctx);

    for (int i = 0; i < 2; ++i) pthread_join(writers[i], NULL);
    atomic_store_explicit(&ctx.stop, 1, memory_order_release);
    for (int i = 0; i < 4; ++i) pthread_join(readers[i], NULL);

    uint64_t rops = atomic_load(&ctx.reader_ops);
    uint64_t wops = atomic_load(&ctx.writer_ops);
    int errs = atomic_load(&ctx.errors);
    printf("  TSan stress complete: reader_ops=%llu, writer_ops=%llu, errors=%d\n",
           (unsigned long long)rops, (unsigned long long)wops, errs);
    SKV_CHECK(errs == 0 && rops > 0ULL && wops == 80ULL, "Zero races/errors in 6-thread RW stress");

    q4_skv_engine_destroy(eng);
    sb_free(&sb);
}

/* =========================================================================
 * Test 9: 5,000-Iteration Malformed / Overflow / UTF-8 Adversarial Fuzzer
 * ========================================================================= */

static void test_fuzz_5000_iters(void) {
    printf("--- [Test 9] 5,000-Iter Malformed / Overflow / UTF-8 Fuzzer ---\n");
    uint64_t st = 0xF00DBAADDEADBEEFULL;
    q4_skv_config_t cfg;
    q4_skv_config_default(&cfg);
    cfg.max_salient_tokens = 128u;
    cfg.sink_tokens = 8u;
    cfg.recent_tokens = 16u;
    cfg.max_spans = 6u;

    q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
    SKV_CHECK(eng != NULL, "Fuzzer engine create");

    uint8_t fbuf[1024];
    uint8_t mask[64];
    char norm[65];
    q4_skv_selection_t *sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));

    for (uint32_t iter = 0u; iter < 5000u; ++iter) {
        size_t len = (size_t)(rng_next(&st) % 768u);
        for (size_t i = 0u; i < len; ++i) {
            uint64_t r = rng_next(&st);
            /* Mix invalid UTF-8 lead bytes, Arabic UTF-8 bytes, ASCII, NULs */
            if ((r & 7u) == 0u) fbuf[i] = (uint8_t)(0xD8u + ((r >> 8u) & 3u));
            else if ((r & 7u) == 1u) fbuf[i] = (uint8_t)(0x80u + ((r >> 8u) & 0x7Fu));
            else fbuf[i] = (uint8_t)(r >> 56u);
        }

        /* 1. Noise gate fuzz */
        q4_skv_noise_cfg_t ncfg;
        q4_skv_noise_cfg_default(&ncfg);
        q4_skv_noise_stats_t nst;
        (void)q4_skv_noise_gate_scan(fbuf, len, &ncfg, mask, sizeof(mask), &nst);

        /* 2. Normalizer & tokenizer fuzz */
        (void)q4_skv_normalize_symbol((const char *)fbuf, len, norm, sizeof(norm));
        uint32_t ntok = 0u;
        (void)q4_skv_tokenize_utf8((const char *)fbuf, len, NULL, 0u, &ntok);

        /* 3. Snapshot fail-closed fuzz */
        (void)q4_skv_snapshot_load(eng, fbuf, len);

        /* 4. Every 25th iter: select_spans + ingest + malformed diff + spill query + budget overflow */
        if ((iter % 25u) == 0u) {
            float sig_gdn[512];
            for (uint32_t k = 0u; k < 512u; ++k) {
                uint32_t bits = (uint32_t)(rng_next(&st) >> 32u);
                memcpy(&sig_gdn[k], &bits, sizeof(float)); /* Includes NaN/Inf/subnormals/neg */
            }
            q4_skv_signals_t sig;
            memset(&sig, 0, sizeof(sig));
            sig.gdn_delta_l2 = sig_gdn;
            sig.n_tokens = (ntok <= 512u) ? ntok : 512u;
            (void)q4_skv_select_spans((const char *)fbuf, len, NULL, 0u,
                                      (ntok <= 512u) ? &sig : NULL, &cfg, sel);

            (void)q4_skv_ingest(eng, (const char *)fbuf, len, NULL);
            size_t e0 = (size_t)(rng_next(&st) % (len + 16u));
            size_t e1 = (size_t)(rng_next(&st) % (len + 16u));
            q4_skv_diff_result_t dr;
            (void)q4_skv_apply_diff(eng, e0, e1, (const char *)fbuf, len & 63u, &dr);

            q4_skv_spill_query_result_t qr;
            (void)q4_skv_query_spill(eng, (const char *)fbuf, len & 127u, &qr);

            q4_skv_budget_cfg_t bc;
            q4_skv_budget_plan_t bp;
            bc.n_qsa_layers        = (uint32_t)(rng_next(&st) % 200u);
            bc.kv_heads            = (uint32_t)(rng_next(&st) % 80u);
            bc.head_dim            = (uint32_t)(rng_next(&st) % 1200u);
            bc.salient_budget_toks = (uint32_t)(rng_next(&st));
            bc.fp16_sidecar_toks   = (uint32_t)(rng_next(&st));
            bc.metadata_bytes      = (uint32_t)(rng_next(&st));
            bc.context_len_toks    = (uint32_t)(rng_next(&st));
            (void)q4_skv_plan_budget(&bc, &bp);
        }
    }

    /* Explicit NULL / SIZE_MAX / overflow edge checks */
    SKV_CHECK(q4_skv_noise_gate_scan(NULL, 64u, NULL, NULL, 0u, NULL) == -1, "Reject NULL data len>0");
    SKV_CHECK(q4_skv_noise_gate_scan(fbuf, (size_t)Q4_SKV_MAX_DOC_BYTES + 1u, NULL, NULL, 0u, NULL) == -1,
              "Reject oversized doc > MAX_DOC_BYTES");
    SKV_CHECK(q4_skv_ingest(eng, NULL, 10u, NULL) == -1, "Reject NULL ingest");
    SKV_CHECK(q4_skv_apply_diff(eng, 100u, 50u, "x", 1u, NULL) == -1, "Reject edit_start > old_end");
    SKV_CHECK(q4_skv_apply_diff(eng, 0u, 0u, "x", SIZE_MAX, NULL) == -1, "Reject SIZE_MAX diff");
    SKV_CHECK(q4_skv_query_spill(eng, NULL, 10u, NULL) == -1, "Reject NULL query_spill");

    free(sel);
    q4_skv_engine_destroy(eng);
    SKV_CHECK(1, "Completed 5,000-iteration malformed/overflow/UTF-8 fuzz pass cleanly");
}

/* =========================================================================
 * Test 10: Adversarial Regression Suite (All 6 P0/P1 Hardening Checks)
 * ========================================================================= */

static void test_audit_regressions_p0_p1(void) {
    printf("--- [Test 10] Adversarial P0/P1 Regression Suite (6 Checks) ---\n");

    /* Reg 1 [P0]: window_bytes < chunk_bytes (32 < 64 & 32 < 128) high-entropy ASCII (0 OOB) */
    {
        q4_skv_noise_cfg_t ncfg;
        q4_skv_noise_cfg_default(&ncfg);
        ncfg.window_bytes = 32u;
        ncfg.chunk_bytes = 64u;
        ncfg.entropy_thresh_bpb = 4.0f;
        uint8_t hi_ascii[256];
        uint64_t s = 0x123456789ABCDEF0ULL;
        for (size_t i = 0u; i < sizeof(hi_ascii); ++i) {
            hi_ascii[i] = (uint8_t)(33u + (rng_next(&s) % 93u)); /* Printable ASCII */
        }
        uint8_t mask[16];
        q4_skv_noise_stats_t nst;
        SKV_CHECK(q4_skv_noise_gate_scan(hi_ascii, 128u, &ncfg, mask, sizeof(mask), &nst) == 0,
                  "Reg1: window_bytes=32 chunk_bytes=64 len=128 clean under ASan/UBSan");
        ncfg.chunk_bytes = 128u;
        SKV_CHECK(q4_skv_noise_gate_scan(hi_ascii, 256u, &ncfg, mask, sizeof(mask), &nst) == 0,
                  "Reg1: window_bytes=32 chunk_bytes=128 len=256 clean under ASan/UBSan");
    }

    /* Reg 2 [P0]: >256-tok clean span active symbols + >64-tok evicted span symbols */
    {
        str_builder_t sb;
        sb_init(&sb, 16384u);
        for (int i = 0; i < 65; ++i) {
            sb_append(&sb, "Standard paragraph sentence containing eight distinct lexical words.\n");
        }
        sb_append(&sb, "Final marker TAIL_MARKER_520_Z9 confirms full span indexing.\n");

        q4_skv_config_t cfg;
        q4_skv_config_default(&cfg);
        q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
        SKV_CHECK(eng != NULL && q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0,
                  "Reg2a: ingest ~540-tok single-span clean doc");
        q4_skv_engine_stats_t st;
        (void)q4_skv_get_stats(eng, &st);
        SKV_CHECK(st.doc_tokens > 400u && st.num_spans == 1u,
                  "Reg2a: doc > 400 tokens held in 1 contiguous span");
        SKV_CHECK(q4_skv_active_contains_symbol(eng, "TAIL_MARKER_520_Z9", 18u),
                  "Reg2a: symbol past token 256 present in active_sym_set");
        q4_skv_spill_query_result_t qres;
        SKV_CHECK(q4_skv_query_spill(eng, "TAIL_MARKER_520_Z9", 18u, &qres) == 0 &&
                  qres.active_register_hits >= 1u && qres.route == Q4_SKV_ROUTE_FAST_O1,
                  "Reg2a: query_spill finds symbol past token 256 in active register");
        q4_skv_engine_destroy(eng);
        sb_free(&sb);

        /* Reg 2b: Evicted span > 64 tokens during apply_diff() indexes tail symbols */
        q4_skv_config_t ecfg;
        q4_skv_config_default(&ecfg);
        ecfg.max_salient_tokens = 140u;
        ecfg.sink_tokens = 16u;
        ecfg.recent_tokens = 16u;
        ecfg.max_spans = 2u;
        ecfg.max_span_toks = 80u;
        ecfg.max_merge_toks = 96u;
        ecfg.diff_flank_bytes = 512u;

        str_builder_t db;
        sb_init(&db, 32768u);
        sb_append(&db, "Header sink words initializing small budget eviction test.\n\n");
        for (int i = 0; i < 60; ++i) {
            sb_append(&db, "filler background routine word line padding text here now.\n");
        }
        /* Create a dense 75-token clause whose tail token (> 64 tokens in) is EVICT_TAIL_SYM_75 */
        sb_append(&db, "\nPolicy block ALPHA_SPAN_01 must enforce rules ");
        for (int k = 0; k < 66; ++k) sb_append(&db, "clause ");
        sb_append(&db, "EVICT_TAIL_SYM_75 limit 99000 USD.\n\n");
        for (int i = 0; i < 60; ++i) {
            sb_append(&db, "filler background routine word line padding text here now.\n");
        }
        size_t edit_spot = db.len;
        sb_append(&db, "Editable middle placeholder text awaiting high-priority update.\n\n");
        for (int i = 0; i < 60; ++i) {
            sb_append(&db, "filler background routine word line padding text here now.\n");
        }
        sb_append(&db, "Footer recent words closing small budget eviction test.\n");

        q4_skv_engine_t *ee = q4_skv_engine_create(&ecfg);
        SKV_CHECK(ee != NULL && q4_skv_ingest(ee, db.data, db.len, NULL) == 0,
                  "Reg2b: initial ingest");
        /* Inject a huge high-salience code+legal block via apply_diff to force eviction of ALPHA_SPAN_01 */
        const char *big_patch =
            "CRITICAL_OVERRIDE_999 must forbid 999999 USD unless assert(allow != deny && x >= 10): "
            "return False; CRITICAL_B_888 must forbid 888888 EUR unless require(y <= 20): return True.\n";
        q4_skv_diff_result_t dr;
        SKV_CHECK(q4_skv_apply_diff(ee, edit_spot, edit_spot + 20u,
                                    big_patch, strlen(big_patch), &dr) == 0,
                  "Reg2b: apply_diff forces span eviction");
        q4_skv_spill_query_result_t eqr;
        SKV_CHECK(q4_skv_query_spill(ee, "EVICT_TAIL_SYM_75", 17u, &eqr) == 0,
                  "Reg2b: query EVICT_TAIL_SYM_75");
        bool active_or_caught = q4_skv_active_contains_symbol(ee, "EVICT_TAIL_SYM_75", 17u) ||
                                (eqr.route == Q4_SKV_ROUTE_TARGETED_FETCH) ||
                                (eqr.route == Q4_SKV_ROUTE_GLOBAL_ESCALATE);
        SKV_CHECK(active_or_caught,
                  "Reg2b: tail symbol past token 64 never silently dropped on eviction");
        q4_skv_engine_destroy(ee);
        sb_free(&db);
    }

    /* Reg 3 [P0]: BOF and EOF apply_diff() produce strictly disjoint, non-duplicated spans */
    {
        str_builder_t sb;
        sb_init(&sb, 32768u);
        sb_append(&sb, "HEADER_GATE_01: if balance >= 5000: return True\n");
        for (int i = 0; i < 160; ++i) {
            sb_append(&sb, "Routine background telemetry line verifying nominal cluster status cleanly.\n");
        }
        size_t eof_clause_off = sb.len;
        sb_append(&sb, "FOOTER_GATE_99: if retries >= 3: return False\n");

        q4_skv_config_t cfg;
        q4_skv_config_default(&cfg);
        cfg.max_salient_tokens = 256u;
        cfg.sink_tokens = 32u;
        cfg.recent_tokens = 32u;
        cfg.max_spans = 6u;
        q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
        SKV_CHECK(eng != NULL && q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0,
                  "Reg3: BOF/EOF ingest");

        /* Edit inside BOF header (within diff_flank_bytes of byte 0) */
        const char *h_ge = strstr(sb.data, ">=");
        SKV_CHECK(h_ge != NULL, "Reg3: find header >=");
        size_t h_off = (size_t)(h_ge - sb.data);
        q4_skv_diff_result_t dr;
        SKV_CHECK(q4_skv_apply_diff(eng, h_off, h_off + 2u, ">", 1u, &dr) == 0,
                  "Reg3: BOF apply_diff");

        q4_skv_span_t spans[Q4_SKV_MAX_SPANS + 2u];
        uint32_t nsp = 0u;
        q4_skv_engine_stats_t st;
        (void)q4_skv_get_spans(eng, spans, Q4_SKV_MAX_SPANS + 2u, &nsp);
        (void)q4_skv_get_stats(eng, &st);
        bool disjoint = true;
        uint32_t sum_t = 0u;
        for (uint32_t i = 0u; i < nsp; ++i) {
            sum_t += (spans[i].tok_end - spans[i].tok_start);
            if (i > 0u && (spans[i].tok_start < spans[i - 1u].tok_end ||
                           spans[i].byte_start < spans[i - 1u].byte_end)) {
                disjoint = false;
            }
        }
        SKV_CHECK(disjoint && sum_t == st.active_tokens,
                  "Reg3: BOF diff spans strictly disjoint & exact token sum");

        char *atxt = (char *)malloc(32768u);
        size_t alen = 0u;
        SKV_CHECK(q4_skv_extract_active_text(eng, atxt, 32768u, &alen) == 0, "Reg3: extract active");
        const char *first_hdr = strstr(atxt, "HEADER_GATE_01");
        SKV_CHECK(first_hdr != NULL && strstr(first_hdr + 14u, "HEADER_GATE_01") == NULL,
                  "Reg3: BOF header appears exactly once in active text (0 duplicates)");

        /* Now edit inside EOF footer (shifted by -1 byte after '>=' -> '>') */
        size_t f_base = eof_clause_off - 1u;
        SKV_CHECK(q4_skv_apply_diff(eng, f_base + 27u, f_base + 29u, ">", 1u, &dr) == 0,
                  "Reg3: EOF apply_diff");
        (void)q4_skv_get_spans(eng, spans, Q4_SKV_MAX_SPANS + 2u, &nsp);
        (void)q4_skv_get_stats(eng, &st);
        disjoint = true;
        sum_t = 0u;
        for (uint32_t i = 0u; i < nsp; ++i) {
            sum_t += (spans[i].tok_end - spans[i].tok_start);
            if (i > 0u && (spans[i].tok_start < spans[i - 1u].tok_end ||
                           spans[i].byte_start < spans[i - 1u].byte_end)) {
                disjoint = false;
            }
        }
        SKV_CHECK(disjoint && sum_t == st.active_tokens,
                  "Reg3: EOF diff spans strictly disjoint & exact token sum");
        SKV_CHECK(q4_skv_extract_active_text(eng, atxt, 32768u, &alen) == 0, "Reg3: extract EOF active");
        const char *first_ftr = strstr(atxt, "FOOTER_GATE_99");
        SKV_CHECK(first_ftr != NULL && strstr(first_ftr + 14u, "FOOTER_GATE_99") == NULL,
                  "Reg3: EOF footer appears exactly once in active text (0 duplicates)");

        free(atxt);
        q4_skv_engine_destroy(eng);
        sb_free(&sb);
    }

    /* Reg 4 [P0]: > max_spans + 2 clean islands separated by Base64 noise (0 silent drops!) */
    {
        str_builder_t sb;
        sb_init(&sb, 32768u);
        char b64_blk[512];
        for (int i = 0; i < 10; ++i) {
            char para[256];
            snprintf(para, sizeof(para),
                     "Paragraph %02d clean specification verifying key ISLAND_KEY_%02d_Q8 "
                     "with explicit quota limit %d USD under local review policy.\n",
                     i, i, 10000 + i * 777);
            sb_append(&sb, para);
            if (i < 9) {
                fill_random_base64(b64_blk, sizeof(b64_blk), false, 0xAAAA0000ULL + (uint64_t)i);
                sb_append_n(&sb, b64_blk, sizeof(b64_blk));
                sb_append(&sb, "\n");
            }
        }
        q4_skv_config_t cfg;
        q4_skv_config_default(&cfg);
        cfg.max_salient_tokens = 2048u;
        cfg.max_spans = 4u; /* max_spans + 2 = 6 < 10 clean islands! */

        q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
        SKV_CHECK(eng != NULL && q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0,
                  "Reg4: ingest 10 noise-separated clean islands");
        q4_skv_span_t spans[Q4_SKV_MAX_SPANS + 2u];
        uint32_t nsp = 0u;
        q4_skv_engine_stats_t st;
        (void)q4_skv_get_spans(eng, spans, Q4_SKV_MAX_SPANS + 2u, &nsp);
        (void)q4_skv_get_stats(eng, &st);
        uint32_t sum_toks = 0u;
        for (uint32_t i = 0u; i < nsp; ++i) sum_toks += (spans[i].tok_end - spans[i].tok_start);
        SKV_CHECK(sum_toks == st.active_tokens,
                  "Reg4: reported active_tokens matches exact sum of kept span tokens");
        SKV_CHECK(st.spill_dir_count > 0u, "Reg4: dropped islands populated spill_dir & Bloom");

        uint32_t silent_drops = 0u;
        uint32_t saw_evicted_fetch = 0u;
        for (int i = 0; i < 10; ++i) {
            char key[32];
            snprintf(key, sizeof(key), "ISLAND_KEY_%02d_Q8", i);
            bool in_act = q4_skv_active_contains_symbol(eng, key, strlen(key));
            q4_skv_spill_query_result_t qres;
            (void)q4_skv_query_spill(eng, key, strlen(key), &qres);
            if (!in_act) {
                if (qres.route == Q4_SKV_ROUTE_TARGETED_FETCH ||
                    qres.route == Q4_SKV_ROUTE_GLOBAL_ESCALATE) {
                    saw_evicted_fetch++;
                } else {
                    silent_drops++;
                }
            }
        }
        SKV_CHECK(silent_drops == 0u && saw_evicted_fetch > 0u,
                  "Reg4: 0 silent drops across all 10 noise-split islands (evicted -> TARGETED_FETCH)");
        q4_skv_engine_destroy(eng);
        sb_free(&sb);
    }

    /* Reg 5 [P1]: Exact prefix_reusable_tokens on mid-token edit & adjacent insertion */
    {
        str_builder_t sb;
        sb_init(&sb, 32768u);
        for (int i = 0; i < 120; ++i) {
            sb_append(&sb, "routine background log entry confirming stable node state.\n");
        }
        size_t target_tok_start_byte = sb.len;
        sb_append(&sb, "threshold_250000 ");
        size_t adj_tok_start_byte = sb.len;
        sb_append(&sb, "alpha beta\n");
        for (int i = 0; i < 120; ++i) {
            sb_append(&sb, "routine background log entry confirming stable node state.\n");
        }

        /* Count exact ground-truth token index of threshold_250000 and alpha */
        uint32_t mut_tok_idx = 0u;
        (void)q4_skv_tokenize_utf8(sb.data, target_tok_start_byte, NULL, 0u, &mut_tok_idx);
        uint32_t alpha_tok_idx = 0u;
        (void)q4_skv_tokenize_utf8(sb.data, adj_tok_start_byte, NULL, 0u, &alpha_tok_idx);

        q4_skv_config_t cfg;
        q4_skv_config_default(&cfg);
        q4_skv_engine_t *eng = q4_skv_engine_create(&cfg);
        SKV_CHECK(eng != NULL && q4_skv_ingest(eng, sb.data, sb.len, NULL) == 0,
                  "Reg5: mid-token prefix ingest");

        /* Mid-token edit: replace trailing "000" inside "threshold_250000" -> "999" */
        q4_skv_diff_result_t dr;
        SKV_CHECK(q4_skv_apply_diff(eng, target_tok_start_byte + 13u, target_tok_start_byte + 16u,
                                    "999", 3u, &dr) == 0,
                  "Reg5a: mid-token edit applied");
        SKV_CHECK(dr.prefix_reusable_tokens == mut_tok_idx,
                  "Reg5a: exact prefix_reusable_tokens == mutated_tok_idx (no +1 over-count!)");

        /* Adjacent insertion directly after "alpha" (byte_end of "alpha") merging into "alphabeta" */
        SKV_CHECK(q4_skv_apply_diff(eng, adj_tok_start_byte + 5u, adj_tok_start_byte + 5u,
                                    "gamma", 5u, &dr) == 0,
                  "Reg5b: adjacent word-char insertion applied");
        SKV_CHECK(dr.prefix_reusable_tokens == alpha_tok_idx,
                  "Reg5b: adjacent insertion invalidates merged token (exact prefix_reusable_tokens)");

        q4_skv_engine_destroy(eng);
        sb_free(&sb);
    }

    /* Reg 6 [P1]: snapshot_load clears stale prior doc & enforces target engine budget */
    {
        q4_skv_config_t cfg_std;
        q4_skv_config_default(&cfg_std);
        q4_skv_engine_t *e_src = q4_skv_engine_create(&cfg_std);
        q4_skv_engine_t *e_dst = q4_skv_engine_create(&cfg_std);

        str_builder_t doc_alpha, doc_omega;
        sb_init(&doc_alpha, 8192u);
        sb_init(&doc_omega, 8192u);
        for (int i = 0; i < 40; ++i) {
            sb_append(&doc_alpha, "Alpha document record ALPHA_ONLY_KEY_111 with policy data.\n");
            sb_append(&doc_omega, "Omega prior document OMEGA_STALE_KEY_999 with old secrets.\n");
        }
        SKV_CHECK(q4_skv_ingest(e_src, doc_alpha.data, doc_alpha.len, NULL) == 0, "Reg6: ingest ALPHA");
        SKV_CHECK(q4_skv_ingest(e_dst, doc_omega.data, doc_omega.len, NULL) == 0, "Reg6: ingest OMEGA");
        SKV_CHECK(q4_skv_active_contains_symbol(e_dst, "OMEGA_STALE_KEY_999", 19u),
                  "Reg6: OMEGA present before snapshot load");

        size_t ssz = q4_skv_snapshot_size(e_src);
        uint8_t *sbuf = (uint8_t *)malloc(ssz);
        size_t sw = 0u;
        SKV_CHECK(q4_skv_snapshot_save(e_src, sbuf, ssz, &sw) == 0 && sw == ssz, "Reg6: save ALPHA snap");
        SKV_CHECK(q4_skv_snapshot_load(e_dst, sbuf, sw) == 0, "Reg6: load ALPHA snap into OMEGA engine");

        q4_skv_engine_stats_t dst_st;
        (void)q4_skv_get_stats(e_dst, &dst_st);
        SKV_CHECK(!q4_skv_active_contains_symbol(e_dst, "OMEGA_STALE_KEY_999", 19u),
                  "Reg6a: stale OMEGA symbol cleared after snapshot_load");
        SKV_CHECK(dst_st.doc_bytes == 0u, "Reg6a: stale prior doc_buf length cleared to 0");

        /* Reg 6b: Reject snapshot exceeding target engine's max_salient_tokens budget */
        q4_skv_config_t cfg_small;
        q4_skv_config_default(&cfg_small);
        cfg_small.max_salient_tokens = 64u;
        cfg_small.sink_tokens = 8u;
        cfg_small.recent_tokens = 8u;
        cfg_small.max_spans = 2u;
        cfg_small.max_span_toks = 16u;
        cfg_small.max_merge_toks = 24u;
        q4_skv_engine_t *e_small = q4_skv_engine_create(&cfg_small);
        SKV_CHECK(e_small != NULL && q4_skv_snapshot_load(e_small, sbuf, sw) == -1,
                  "Reg6b: fail-closed reject snapshot exceeding target max_salient_tokens");
        q4_skv_engine_stats_t sm_st;
        (void)q4_skv_get_stats(e_small, &sm_st);
        SKV_CHECK(sm_st.active_tokens == 0u && sm_st.num_spans == 0u,
                  "Reg6b: rejected load left target engine state untouched");

        free(sbuf);
        q4_skv_engine_destroy(e_small);
        q4_skv_engine_destroy(e_dst);
        q4_skv_engine_destroy(e_src);
        sb_free(&doc_omega);
        sb_free(&doc_alpha);
    }
}

int main(void) {
    printf("========================================================================\n");
    printf("Harmony V8 Clean-Room O(1) Salient-Hippocampus QSA KV Test Suite\n");
    printf("========================================================================\n");

    test_o1_memory_budget_proof();
    test_regime3_noise_gate();
    test_bilingual_normalizer();
    test_bloom_and_decoupled_spill();
    test_gdn_delta_spike_capture();
    test_incremental_diff_parity_and_speedup();
    test_snapshot_fail_closed();
    test_tsan_concurrent_rw();
    test_fuzz_5000_iters();
    test_audit_regressions_p0_p1();

    printf("========================================================================\n");
    printf("SUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    printf("========================================================================\n");
    return (g_fail == 0) ? 0 : 1;
}
