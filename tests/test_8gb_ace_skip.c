/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_8gb_ace_skip.c - Standalone C11 + ASan/LSan/UBSan verification suite
 *                       for Harmony V7 8 GB Cold-Miss-Only ACE + Watch-Your-Norms
 *                       Eq. 4 (`token_alpha`) UFS Accelerator.
 *
 * Verifies:
 *   1. Exact 20 KiB (40x256x2 B) Q4AC v1 container ABI, IEEE 802.3 CRC32,
 *      IEEE-754 binary16 round-trip, and serialize/load (buffer & file).
 *   2. Fail-closed Q4AC parsing on truncation, trailing bytes, bad magic,
 *      bad version/shape/flags, bad header/payload CRC32, re-CRC'd NaN/Inf/neg
 *      FP16 GSP, re-CRC'd protected_top_r < 4, and non-zero reserved bytes.
 *   3. RAM-hit invariance (0% skip on 16 GB ram_resident_mode, 0% skip on
 *      100% cached evals, and RAM-resident rank-7 experts never skipped).
 *   4. Top-4 protection invariant (ranks 0..3 never skipped, even if uncached
 *      with tiny GSP and scrambled input slot order).
 *   5. High-entropy & Arabic protection (H(p) > entropy_guard_thresh, low
 *      top-4 cumulative mass, borderline tightening band, explicit Arabic /
 *      NO_SKIP token flags).
 *   6. Exact Watch-Your-Norms Eq. 4 `token_alpha` norm preservation (<= 1e-6)
 *      and 1:1 parity against dsp/moe_fused.c:3972-3982, plus NaN/0 fail-safe.
 *   7. Zipf-Mandelbrot 8 GB routing trace simulation (1,024 MiB hot ring,
 *      592 KiB fq1p5 cold tail, 15% high-entropy Arabic tokens, 10,240 evals)
 *      confirming telemetry conservation, ~35% cold UFS savings, and 0 invariant
 *      violations.
 *   8. Optional `--q4ac <path>` cross-language check against Python calibrator.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_8gb_ace_skip.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static void wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void recrc_q4ac_blob(uint8_t *blob) {
    uint32_t p_crc = q4_ace_crc32_ieee(blob + Q4_ACE_HEADER_BYTES, Q4_ACE_GSP_PAYLOAD_BYTES);
    wr_u32_le(blob + 28u, p_crc);
    wr_u32_le(blob + 24u, 0u);
    uint32_t h_crc = q4_ace_crc32_ieee(blob, Q4_ACE_HEADER_BYTES);
    wr_u32_le(blob + 24u, h_crc);
}

/* Deterministic SplitMix64 PRNG for Zipf-Mandelbrot routing trace simulation */
static uint64_t sm64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double sm64_u01(uint64_t *st) {
    return (double)(sm64_next(st) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---- Test 1: Q4AC ABI, CRC32 standard vector, FP16, serialize/load ---- */
static void test_abi_crc_fp16_roundtrip(void) {
    CHECK(sizeof(q4_ace_file_hdr_t) == 256u, "Q4AC header is exact 256 B");
    CHECK(Q4_ACE_GSP_PAYLOAD_BYTES == 20480u, "Q4AC GSP payload is exact 20 KiB");
    CHECK(Q4_ACE_FILE_BYTES == 20736u, "Q4AC total file is exact 20,736 B");

    const uint8_t check_str[9] = { '1','2','3','4','5','6','7','8','9' };
    CHECK(q4_ace_crc32_ieee(check_str, 9u) == 0xCBF43926u,
          "IEEE 802.3 CRC32 standard vector ('123456789' == 0xCBF43926)");

    /* IEEE-754 binary16 round-trip across normals, subnormals, zero */
    const float samples[] = { 0.0f, 1.0f, 0.5f, 0.25f, 1.5f, 2.0f, 65504.0f, 6.103515625e-5f, 1.0e-5f };
    for (size_t i = 0u; i < sizeof(samples) / sizeof(samples[0]); i++) {
        uint16_t h = q4_ace_f32_to_fp16(samples[i]);
        float rt = q4_ace_fp16_to_f32(h);
        float tol = (samples[i] > 1.0f) ? (samples[i] * 1.0e-3f) : 1.0e-5f;
        CHECK(isfinite(rt) && fabsf(rt - samples[i]) <= tol, "FP16 round-trip accuracy");
    }
    CHECK(q4_ace_f32_to_fp16(1.0f) == 0x3C00u, "FP16(1.0f) == 0x3C00");
    CHECK(q4_ace_fp16_to_f32(0x3C00u) == 1.0f, "FP16_to_f32(0x3C00) == 1.0f");
    CHECK(isnan(q4_ace_fp16_to_f32(0x7E00u)), "FP16 qNaN decodes to NaN");
    CHECK(isinf(q4_ace_fp16_to_f32(0x7C00u)), "FP16 +Inf decodes to Inf");

    q4_ace_ctx_t ctx;
    CHECK(q4_ace_ctx_init_uniform(&ctx, NULL) == Q4_ACE_OK, "init_uniform succeeds");
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        CHECK(q4_ace_set_layer_thresh(&ctx, l, 0.04f + 0.001f * (float)l) == Q4_ACE_OK,
              "set_layer_thresh valid");
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            float v = 0.5f + 0.005f * (float)((l * 13u + e) & 255u);
            CHECK(q4_ace_set_gsp_f32(&ctx, l, e, v) == Q4_ACE_OK, "set_gsp_f32 valid");
        }
    }

    uint8_t *blob = (uint8_t *)malloc(Q4_ACE_FILE_BYTES);
    CHECK(blob != NULL, "alloc serialize buffer");
    if (!blob) return;

    CHECK(q4_ace_ctx_serialize_buf(&ctx, blob, Q4_ACE_FILE_BYTES) == Q4_ACE_OK,
          "serialize_buf succeeds");
    CHECK(blob[0] == 'Q' && blob[1] == '4' && blob[2] == 'A' && blob[3] == 'C',
          "Q4AC ASCII magic bytes");

    q4_ace_ctx_t loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(q4_ace_ctx_load_buf(&loaded, blob, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_OK,
          "load_buf succeeds");
    CHECK(loaded.initialized && loaded.has_layer_thresh, "loaded ctx flags intact");
    bool exact_match = true;
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        if (fabsf(loaded.layer_thresh[l] - ctx.layer_thresh[l]) > 1e-7f) exact_match = false;
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            if (loaded.gsp_raw[l][e] != ctx.gsp_raw[l][e]) exact_match = false;
        }
    }
    CHECK(exact_match, "buffer serialize -> load_buf is bit-exact across 40x256 GSP + 40 thresholds");

    /* Disk file round-trip */
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/test_q4ac_rt_%ld.q4ac", (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    CHECK(fp != NULL, "open tmp q4ac for write");
    if (fp) {
        CHECK(fwrite(blob, 1u, Q4_ACE_FILE_BYTES, fp) == Q4_ACE_FILE_BYTES, "write full q4ac");
        fclose(fp);
        q4_ace_ctx_t file_ctx;
        CHECK(q4_ace_ctx_load_file(&file_ctx, tmp_path, NULL) == Q4_ACE_OK,
              "load_file round-trip succeeds");
        CHECK(file_ctx.gsp_raw[17][203] == ctx.gsp_raw[17][203], "file load GSP spot-check");
        (void)unlink(tmp_path);
    }

    /* UQ16 encoding round-trip */
    ctx.gsp_encoding = Q4_ACE_ENC_UQ16;
    ctx.gsp_q16_scale = 2.0f;
    CHECK(q4_ace_set_gsp_f32(&ctx, 5u, 12u, 1.25f) == Q4_ACE_OK, "set_gsp_f32 UQ16");
    CHECK(q4_ace_ctx_serialize_buf(&ctx, blob, Q4_ACE_FILE_BYTES) == Q4_ACE_OK,
          "serialize UQ16 succeeds");
    q4_ace_ctx_t uq_loaded;
    CHECK(q4_ace_ctx_load_buf(&uq_loaded, blob, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_OK,
          "load UQ16 succeeds");
    CHECK(fabsf(q4_ace_get_gsp(&uq_loaded, 5u, 12u) - 1.25f) < 1.0e-4f, "UQ16 value matches");

    /* Reject serialize_buf when target_cold_skip_frac or UQ16 scale is invalid */
    q4_ace_ctx_t bad_ser = ctx;
    bad_ser.target_cold_skip_frac = 0.75f;
    CHECK(q4_ace_ctx_serialize_buf(&bad_ser, blob, Q4_ACE_FILE_BYTES) == Q4_ACE_ERR_INVALID_ARG,
          "serialize_buf rejects out-of-range target_cold_skip_frac");
    bad_ser = ctx;
    bad_ser.gsp_encoding = Q4_ACE_ENC_UQ16;
    bad_ser.gsp_q16_scale = 0.0f;
    CHECK(q4_ace_ctx_serialize_buf(&bad_ser, blob, Q4_ACE_FILE_BYTES) == Q4_ACE_ERR_INVALID_ARG,
          "serialize_buf rejects non-positive UQ16 scale");

    free(blob);
}

/* ---- Test 2: Fail-closed Q4AC corruption & malformed input handling ---- */
static void test_fail_closed_q4ac_parser(void) {
    q4_ace_ctx_t base;
    CHECK(q4_ace_ctx_init_uniform(&base, NULL) == Q4_ACE_OK, "init base for fuzz tests");
    uint8_t *valid = (uint8_t *)malloc(Q4_ACE_FILE_BYTES + 4u);
    uint8_t *mut   = (uint8_t *)malloc(Q4_ACE_FILE_BYTES + 4u);
    CHECK(valid != NULL && mut != NULL, "alloc corruption buffers");
    if (!valid || !mut) {
        free(valid);
        free(mut);
        return;
    }
    CHECK(q4_ace_ctx_serialize_buf(&base, valid, Q4_ACE_FILE_BYTES) == Q4_ACE_OK, "serialize base");

    q4_ace_ctx_t probe;
    memset(&probe, 0, sizeof(probe));

    /* Truncation and trailing garbage */
    CHECK(q4_ace_ctx_load_buf(&probe, valid, Q4_ACE_FILE_BYTES - 1u, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject truncated blob (-1 B)");
    CHECK(q4_ace_ctx_load_buf(&probe, valid, 128u, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject short header-only blob");
    valid[Q4_ACE_FILE_BYTES] = 0u;
    CHECK(q4_ace_ctx_load_buf(&probe, valid, Q4_ACE_FILE_BYTES + 1u, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject oversized blob (+1 trailing byte)");
    CHECK(!probe.initialized, "failed load leaves destination ctx uninitialized");

    /* Corrupt magic */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    mut[0] ^= 0xFFu;
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject bad magic");

    /* Corrupt payload CRC32 without updating CRC */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    mut[Q4_ACE_HEADER_BYTES + 1337u] ^= 0x01u;
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject 1-bit payload flip (CRC32 mismatch)");

    /* Corrupt header CRC32 without updating CRC */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    mut[36] ^= 0x01u;
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject 1-bit header flip (CRC32 mismatch)");

    /* Re-CRC'd NaN, +Inf, -1.0, -0.0 FP16 entries MUST still fail closed */
    const uint16_t bad_fp16s[] = { 0x7E00u, 0x7C00u, 0xBC00u, 0x8000u, 0xFE01u };
    for (size_t i = 0u; i < sizeof(bad_fp16s) / sizeof(bad_fp16s[0]); i++) {
        memcpy(mut, valid, Q4_ACE_FILE_BYTES);
        wr_u16_le(mut + Q4_ACE_HEADER_BYTES + 200u, bad_fp16s[i]);
        recrc_q4ac_blob(mut);
        CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
              "reject re-CRC'd NaN/Inf/negative FP16 GSP entry");
    }

    /* Re-CRC'd wrong shape (39 layers) */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    wr_u16_le(mut + 16u, 39u);
    recrc_q4ac_blob(mut);
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject wrong n_layers != 40");

    /* Re-CRC'd protected_top_r < 4 */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    mut[22u] = 3u;
    recrc_q4ac_blob(mut);
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject protected_top_r < 4");

    /* Re-CRC'd NaN default_score_thresh */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    wr_u32_le(mut + 36u, 0x7FC00000u);
    recrc_q4ac_blob(mut);
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject NaN header float");

    /* Re-CRC'd non-zero reserved0 */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    wr_u32_le(mut + 60u, 1u);
    recrc_q4ac_blob(mut);
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject non-zero reserved0");

    /* Re-CRC'd missing HAS_CRC32 flag */
    memcpy(mut, valid, Q4_ACE_FILE_BYTES);
    wr_u32_le(mut + 12u, Q4_ACE_FLAG_GSP_FP16);
    recrc_q4ac_blob(mut);
    CHECK(q4_ace_ctx_load_buf(&probe, mut, Q4_ACE_FILE_BYTES, NULL) == Q4_ACE_ERR_BAD_MAGIC,
          "reject missing HAS_CRC32 flag");

    free(valid);
    free(mut);
}

/* ---- Test 3: RAM-hit invariance (16 GB & 100% cache hit = 0% skips) ---- */
static void test_ram_hit_invariance(void) {
    q4_ace_cfg_t cfg;
    q4_ace_cfg_default(&cfg);
    cfg.default_score_thresh = 0.50f; /* Very aggressive threshold to stress invariance */

    const uint16_t eids[8]  = { 10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u };
    const float    probs[8] = { 0.45f, 0.25f, 0.14f, 0.09f, 0.03f, 0.02f, 0.015f, 0.005f };

    /* Case A: 16 GB ram_resident_mode == true, even with is_cached == false */
    cfg.ram_resident_mode = true;
    q4_ace_ctx_t ctx_16g;
    CHECK(q4_ace_ctx_init_uniform(&ctx_16g, &cfg) == Q4_ACE_OK, "init 16GB ctx");
    const bool all_cold[8] = { false, false, false, false, false, false, false, false };
    q4_ace_decision_t dec;
    CHECK(q4_ace_select_cold_misses(&ctx_16g, 0u, eids, probs, all_cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "16GB select ok");
    CHECK(dec.n_skipped == 0u && dec.n_kept == 8u && dec.keep_mask == 0xFFu &&
          dec.token_alpha == 1.0f && dec.guard_reason == Q4_ACE_GUARD_RAM_RESIDENT,
          "16GB ram_resident_mode guarantees 0 skips & alpha==1.0");

    /* Case B: 8 GB active mode, all 8 routed experts RAM-resident -> 0 skips */
    cfg.ram_resident_mode = false;
    q4_ace_ctx_t ctx_8g;
    CHECK(q4_ace_ctx_init_uniform(&ctx_8g, &cfg) == Q4_ACE_OK, "init 8GB ctx");
    const bool all_hot[8] = { true, true, true, true, true, true, true, true };
    CHECK(q4_ace_select_cold_misses(&ctx_8g, 3u, eids, probs, all_hot, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "100% cached select ok");
    CHECK(dec.n_skipped == 0u && dec.n_kept == 8u && dec.n_ram_hits == 8u &&
          dec.ufs_bytes_saved == 0ULL && dec.token_alpha == 1.0f &&
          dec.guard_reason == Q4_ACE_GUARD_ALL_CACHED,
          "100% RAM-cached eval guarantees 0 skips & alpha==1.0");

    /* Case C: Mixed — rank 7 (tiny prob 0.005) is RAM-cached, rank 5 & 6 are cold misses */
    const bool mix_cached[8] = { true, true, true, true, true, false, false, true };
    CHECK(q4_ace_select_cold_misses(&ctx_8g, 3u, eids, probs, mix_cached, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "mixed cached select ok");
    CHECK((dec.keep_mask & (1u << 7)) != 0u, "RAM-cached rank-7 expert MUST NEVER be skipped");
    CHECK(dec.n_skipped == 2u && (dec.skip_mask == ((1u << 5) | (1u << 6))),
          "only uncached cold misses (slots 5, 6) are skipped");
    CHECK(dec.ufs_bytes_saved == 2ULL * Q4_ACE_DEFAULT_COLD_EXPERT_BYTES,
          "exact 2x cold expert UFS bytes saved");
}

/* ---- Test 4: Top-4 protection invariant (even scrambled & uncached) ---- */
static void test_top4_never_skipped(void) {
    q4_ace_cfg_t cfg;
    q4_ace_cfg_default(&cfg);
    cfg.default_score_thresh = 100.0f; /* Huge threshold: tries to skip everything eligible */
    cfg.min_kept_mass_ratio  = 0.50f;
    cfg.max_skips_per_layer  = 4u;

    q4_ace_ctx_t ctx;
    CHECK(q4_ace_ctx_init_uniform(&ctx, &cfg) == Q4_ACE_OK, "init top4 stress ctx");
    for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
        (void)q4_ace_set_gsp_f32(&ctx, 7u, e, 0.001f);
    }

    /* Deliberately scrambled order! True top-4 are slots {6, 2, 0, 4} */
    const uint16_t eids[8]  = { 12u, 99u, 5u, 88u, 33u, 77u, 1u, 66u };
    const float    probs[8] = { 0.16f, 0.03f, 0.24f, 0.02f, 0.11f, 0.015f, 0.41f, 0.015f };
    const bool     cold[8]  = { false, false, false, false, false, false, false, false };

    q4_ace_decision_t dec;
    CHECK(q4_ace_select_cold_misses(&ctx, 7u, eids, probs, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "scrambled top4 select ok");
    const uint32_t top4_expected_mask = (1u << 6) | (1u << 2) | (1u << 0) | (1u << 4);
    CHECK((dec.keep_mask & top4_expected_mask) == top4_expected_mask,
          "ALL true top-4 experts kept despite scrambled order & tiny GSP");
    CHECK(dec.n_kept == 4u && dec.n_skipped == 4u,
          "only true ranks 4..7 skipped under max_skips=4");

    /* Attempt to configure protected_top_r < 4 MUST be rejected fail-closed */
    cfg.protected_top_r = 3u;
    q4_ace_ctx_t bad_ctx;
    CHECK(q4_ace_ctx_init_uniform(&bad_ctx, &cfg) == Q4_ACE_ERR_INVALID_ARG,
          "protected_top_r < 4 rejected fail-closed");
}

/* ---- Test 5: High-entropy & Arabic router protection ---- */
static void test_entropy_and_arabic_guards(void) {
    q4_ace_cfg_t cfg;
    q4_ace_cfg_default(&cfg);
    cfg.default_score_thresh = 0.20f;
    q4_ace_ctx_t ctx;
    CHECK(q4_ace_ctx_init_uniform(&ctx, &cfg) == Q4_ACE_OK, "init guard ctx");

    const uint16_t eids[8] = { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u };
    const bool     cold[8] = { false, false, false, false, false, false, false, false };
    q4_ace_decision_t dec;

    /* A. High-entropy near-uniform Arabic/uncertain routing (H ≈ 2.065 > 1.98) */
    const float flat_p[8] = { 0.16f, 0.15f, 0.14f, 0.13f, 0.12f, 0.11f, 0.10f, 0.09f };
    CHECK(q4_ace_select_cold_misses(&ctx, 2u, eids, flat_p, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "high-entropy eval ok");
    CHECK(dec.router_entropy_nats > cfg.entropy_guard_thresh, "H(flat) > 1.98 nats");
    CHECK(dec.n_skipped == 0u && dec.token_alpha == 1.0f &&
          dec.guard_reason == Q4_ACE_GUARD_HIGH_ENTROPY,
          "high-entropy guard disables skipping completely");

    /* B. Moderate entropy but low top-4 mass (< 0.65) -> top4 mass guard fires */
    cfg.entropy_guard_thresh = 2.075f; /* Raise H guard to isolate top-4 mass guard */
    cfg.entropy_tighten_nats = 2.070f;
    CHECK(q4_ace_ctx_init_uniform(&ctx, &cfg) == Q4_ACE_OK, "re-init for top4 mass test");
    CHECK(q4_ace_select_cold_misses(&ctx, 2u, eids, flat_p, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "low top4 mass eval ok");
    CHECK(dec.top4_mass_ratio < 0.65f && dec.n_skipped == 0u &&
          dec.guard_reason == Q4_ACE_GUARD_LOW_TOP4_MASS,
          "top4_mass_guard_min (< 0.65) disables skipping");

    /* C. Explicit Arabic token protection on a sharp distribution */
    q4_ace_cfg_default(&cfg);
    cfg.default_score_thresh = 0.20f;
    CHECK(q4_ace_ctx_init_uniform(&ctx, &cfg) == Q4_ACE_OK, "re-init for Arabic flag test");
    const float sharp_p[8] = { 0.42f, 0.22f, 0.14f, 0.10f, 0.04f, 0.03f, 0.03f, 0.02f };
    CHECK(q4_ace_select_cold_misses(&ctx, 2u, eids, sharp_p, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_ARABIC_PROTECT, &dec) == Q4_ACE_OK,
          "Arabic hard-disable eval ok");
    CHECK(dec.n_skipped == 0u && dec.token_alpha == 1.0f &&
          dec.guard_reason == Q4_ACE_GUARD_ARABIC_PROTECTED,
          "Arabic token flag disables skipping in default hard-protect mode");

    /* D. Borderline entropy tightening band (1.88 < H <= 1.98 -> max_skips tightened to <= 1) */
    const float mid_p[8] = { 0.27f, 0.18f, 0.14f, 0.11f, 0.09f, 0.08f, 0.07f, 0.06f };
    CHECK(q4_ace_select_cold_misses(&ctx, 2u, eids, mid_p, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "borderline entropy eval ok");
    CHECK(dec.router_entropy_nats > cfg.entropy_tighten_nats &&
          dec.router_entropy_nats <= cfg.entropy_guard_thresh,
          "mid_p falls inside tightening band (1.88, 1.98]");
    CHECK(dec.guard_reason == Q4_ACE_GUARD_ENTROPY_TIGHTENED &&
          dec.effective_thresh < cfg.default_score_thresh &&
          dec.n_skipped <= 1u,
          "borderline entropy band tightens threshold and caps skips to <= 1");

    q4_ace_stats_t st;
    q4_ace_get_stats(&ctx, &st);
    CHECK(st.entropy_guard_overrides >= 2ULL && st.arabic_guard_overrides >= 1ULL,
          "guard override telemetry counters accurately incremented");
}

/* ---- Test 6: Exact Watch-Your-Norms Eq. 4 token_alpha parity (<= 1e-6) ---- */
static void test_watch_your_norms_eq4_parity(void) {
    /* Raw unnormalized softmax-like top-8 probabilities (sum < 1.0, realistic!) */
    const float raw_p[8] = { 0.192f, 0.131f, 0.088f, 0.064f, 0.031f, 0.022f, 0.017f, 0.011f };
    const float scales[3] = { 1.0f, 1.5f, 2.25f };

    for (size_t si = 0u; si < 3u; si++) {
        const float r_scale = scales[si];

        /* 1. Contiguous k=4 prefix: MUST match dsp/moe_fused.c:3972-3982 verbatim! */
        float dsp_ref[8] = { 0.0f };
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < 8u; k++) wsum += raw_p[k];
        if (wsum < 1.0e-8f) wsum = 1.0e-8f;
        float inv_w = r_scale / wsum;
        for (uint32_t k = 0u; k < 4u; k++) dsp_ref[k] = raw_p[k] * inv_w;

        float ace_w[8] = { 0.0f };
        float alpha = q4_ace_apply_token_alpha(raw_p, 8u, 0x0Fu, r_scale, ace_w);

        float max_err = 0.0f;
        float sum_ace = 0.0f;
        float sum_kept_p = 0.0f;
        for (uint32_t k = 0u; k < 8u; k++) {
            float err = fabsf(ace_w[k] - dsp_ref[k]);
            if (err > max_err) max_err = err;
            sum_ace += ace_w[k];
            if (k < 4u) sum_kept_p += raw_p[k];
        }
        CHECK(max_err <= 1.0e-6f, "Eq. 4 prefix k=4 parity vs dsp/moe_fused.c <= 1e-6");
        CHECK(fabsf(alpha - (sum_kept_p / wsum)) <= 1.0e-6f, "token_alpha exact mass ratio");
        CHECK(fabsf(sum_ace - r_scale * alpha) <= 1.0e-6f, "sum(w_cal) == r_scale * token_alpha");

        /* 2. Non-contiguous cold-miss subset {0,1,2,3,4,6} (skipping slots 5 and 7):
         *    verify w_naive[i] * token_alpha == w_cal[i] (<= 1e-6) and NO overshoot! */
        const uint32_t mask_nc = 0xFFu & ~((1u << 5) | (1u << 7));
        float w_cal_nc[8] = { 0.0f };
        float alpha_nc = q4_ace_apply_token_alpha(raw_p, 8u, mask_nc, r_scale, w_cal_nc);

        float sum_kept_nc = 0.0f;
        for (uint32_t k = 0u; k < 8u; k++) {
            if ((mask_nc & (1u << k)) != 0u) sum_kept_nc += raw_p[k];
        }
        float max_id_err = 0.0f;
        float sum_cal_nc = 0.0f;
        for (uint32_t k = 0u; k < 8u; k++) {
            if ((mask_nc & (1u << k)) != 0u) {
                float w_naive = raw_p[k] * (r_scale / sum_kept_nc);
                float rescaled = w_naive * alpha_nc;
                float err = fabsf(rescaled - w_cal_nc[k]);
                if (err > max_id_err) max_id_err = err;
            } else {
                CHECK(w_cal_nc[k] == 0.0f, "skipped slot weight is exact 0.0f");
            }
            sum_cal_nc += w_cal_nc[k];
        }
        CHECK(max_id_err <= 1.0e-6f, "w_naive * token_alpha == w_cal identity <= 1e-6");
        CHECK(sum_cal_nc <= r_scale + 1.0e-6f, "Eq. 4 prevents renormalization norm overshoot");

        /* 3. Scale invariance: multiplying raw_p by 17.3 gives identical weights & alpha */
        float scaled_p[8];
        for (uint32_t k = 0u; k < 8u; k++) scaled_p[k] = raw_p[k] * 17.3f;
        float w_scaled[8] = { 0.0f };
        float alpha_scaled = q4_ace_apply_token_alpha(scaled_p, 8u, mask_nc, r_scale, w_scaled);
        CHECK(fabsf(alpha_scaled - alpha_nc) <= 1.0e-6f, "token_alpha scale-invariant");
        for (uint32_t k = 0u; k < 8u; k++) {
            CHECK(fabsf(w_scaled[k] - w_cal_nc[k]) <= 1.0e-6f, "w_cal scale-invariant");
        }
    }

    /* 4. NaN probability fail-safe in q4_ace_select_cold_misses */
    q4_ace_ctx_t ctx;
    CHECK(q4_ace_ctx_init_uniform(&ctx, NULL) == Q4_ACE_OK, "init nan test ctx");
    const uint16_t eids[8] = { 0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u };
    const bool     cold[8] = { false, false, false, false, false, false, false, false };
    float bad_p[8] = { 0.3f, 0.2f, 0.1f, 0.1f, NAN, 0.1f, 0.1f, 0.1f };
    q4_ace_decision_t dec;
    CHECK(q4_ace_select_cold_misses(&ctx, 0u, eids, bad_p, cold, NULL, 8u, 1.0f,
                                    Q4_ACE_TOK_FLAG_NONE, &dec) == Q4_ACE_OK,
          "NaN router_probs fail-safe returns Q4_OK");
    CHECK(dec.n_skipped == 0u && dec.n_kept == 8u &&
          dec.guard_reason == Q4_ACE_GUARD_INVALID_PROBS &&
          dec.token_alpha == 1.0f,
          "NaN router_probs falls back safely to keep-all uniform weights");
}

/* ---- Test 7: Realistic Zipf-Mandelbrot 8 GB UFS byte-saving simulation ---- */
static void test_zipf_8gb_ufs_simulation(void) {
    /* Model 1,024 MiB hot T1 ring (~1,771 fq1p5 experts across 40L ≈ 44 hot/layer) */
    const uint32_t hot_per_layer = 44u;
    const uint32_t n_tokens = 256u; /* 256 * 40 = 10,240 token-layer evals */

    double zipf_cdf[Q4_ACE_NUM_EXPERTS];
    double acc = 0.0;
    for (uint32_t r = 0u; r < Q4_ACE_NUM_EXPERTS; r++) {
        acc += 1.0 / pow((double)r + 2.7, 1.08);
        zipf_cdf[r] = acc;
    }
    for (uint32_t r = 0u; r < Q4_ACE_NUM_EXPERTS; r++) zipf_cdf[r] /= acc;

    uint64_t rng = 0x20261225A55A1234ULL;
    q4_ace_cfg_t cfg;
    q4_ace_cfg_default(&cfg);
    cfg.default_score_thresh = 0.068f;
    cfg.entropy_guard_thresh = 1.98f;
    cfg.entropy_tighten_nats = 1.88f;
    cfg.min_kept_mass_ratio  = 0.85f;
    cfg.max_skips_per_layer  = 3u;

    q4_ace_ctx_t ctx;
    CHECK(q4_ace_ctx_init_uniform(&ctx, &cfg) == Q4_ACE_OK, "init Zipf sim ctx");

    /* Populate per-layer varied GSP norms (median ~1.0) */
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            float base = (e < hot_per_layer) ? 1.15f : 0.85f;
            float g = base * (0.70f + 0.60f * (float)sm64_u01(&rng));
            (void)q4_ace_set_gsp_f32(&ctx, l, e, g);
        }
    }

    uint64_t ram_hit_skips = 0ULL;
    uint64_t top4_skips = 0ULL;
    float min_alpha = 1.0f;
    double alpha_sum = 0.0;
    const float base_decay[8] = { 0.34f, 0.22f, 0.14f, 0.10f, 0.068f, 0.052f, 0.044f, 0.036f };

    for (uint32_t t = 0u; t < n_tokens; t++) {
        bool is_arabic = (sm64_u01(&rng) < 0.15);
        uint32_t tflags = is_arabic ? Q4_ACE_TOK_FLAG_ARABIC_PROTECT : Q4_ACE_TOK_FLAG_NONE;
        for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
            uint16_t eids[8];
            bool     cached[8];
            float    probs[8];
            bool     used[Q4_ACE_NUM_EXPERTS];
            memset(used, 0, sizeof(used));

            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t pick = 0u;
                do {
                    double u = sm64_u01(&rng);
                    uint32_t lo = 0u, hi = Q4_ACE_NUM_EXPERTS - 1u;
                    while (lo < hi) {
                        uint32_t mid = (lo + hi) >> 1;
                        if (zipf_cdf[mid] < u) lo = mid + 1u;
                        else hi = mid;
                    }
                    pick = lo;
                } while (used[pick]);
                used[pick] = true;
                eids[k] = (uint16_t)pick;
                cached[k] = (pick < hot_per_layer);
                if (is_arabic) {
                    probs[k] = 0.09f + 0.09f * (float)sm64_u01(&rng);
                } else {
                    probs[k] = base_decay[k] * (0.78f + 0.44f * (float)sm64_u01(&rng));
                }
            }
            /* Sort probs descending so slot 0..3 == rank 0..3 for clean invariant check */
            for (uint32_t i = 0u; i < 8u; i++) {
                for (uint32_t j = i + 1u; j < 8u; j++) {
                    if (probs[j] > probs[i]) {
                        float tp = probs[i]; probs[i] = probs[j]; probs[j] = tp;
                    }
                }
            }

            q4_ace_decision_t dec;
            int rc = q4_ace_select_cold_misses(&ctx, l, eids, probs, cached, NULL, 8u, 1.0f,
                                               tflags, &dec);
            if (rc != Q4_ACE_OK) {
                g_fail++;
                return;
            }
            for (uint32_t k = 0u; k < 8u; k++) {
                bool kept = ((dec.keep_mask & (1u << k)) != 0u);
                if (cached[k] && !kept) ram_hit_skips++;
                if (k < 4u && !kept) top4_skips++;
            }
            if (dec.token_alpha < min_alpha) min_alpha = dec.token_alpha;
            alpha_sum += (double)dec.token_alpha;
        }
    }

    q4_ace_stats_t st;
    q4_ace_get_stats(&ctx, &st);
    const uint64_t expected_evals = (uint64_t)n_tokens * Q4_ACE_NUM_LAYERS;
    const double cold_ufs_saved_pct = (st.total_cold_bytes_seen > 0ULL)
                                    ? (100.0 * (double)st.ufs_bytes_saved / (double)st.total_cold_bytes_seen)
                                    : 0.0;

    printf("[zipf-sim] evals=%llu ram_hits=%llu cold_kept=%llu cold_skipped=%llu "
           "ufs_saved=%.2f%% (%.2f MiB) min_alpha=%.4f mean_alpha=%.4f overrides=%llu\n",
           (unsigned long long)st.total_evals,
           (unsigned long long)st.ram_hits,
           (unsigned long long)st.cold_kept,
           (unsigned long long)st.cold_skipped,
           cold_ufs_saved_pct,
           (double)st.ufs_bytes_saved / (1024.0 * 1024.0),
           min_alpha,
           alpha_sum / (double)expected_evals,
           (unsigned long long)st.entropy_guard_overrides);

    CHECK(ram_hit_skips == 0ULL, "Zipf sim: ZERO RAM-resident hits ever skipped");
    CHECK(top4_skips == 0ULL, "Zipf sim: ZERO rank 0..3 top-4 experts ever skipped");
    CHECK(st.total_evals == expected_evals, "telemetry total_evals exact");
    CHECK(st.ram_hits + st.cold_kept + st.cold_skipped == expected_evals * 8ULL,
          "telemetry expert conservation (hits + cold_kept + cold_skipped == evals*8)");
    CHECK(st.ufs_bytes_saved == st.cold_skipped * (uint64_t)Q4_ACE_DEFAULT_COLD_EXPERT_BYTES,
          "telemetry ufs_bytes_saved exact byte accounting");
    CHECK(cold_ufs_saved_pct >= 20.0 && cold_ufs_saved_pct <= 45.0,
          "Zipf sim achieves meaningful 20%-45% cold-miss UFS byte savings");
    CHECK(min_alpha >= 0.85f - 1.0e-5f, "Eq. 4 token_alpha stays >= 0.85 floor on all evals");
    CHECK(st.entropy_guard_overrides > 0ULL && st.arabic_guard_overrides > 0ULL,
          "Arabic & entropy guards actively protected uncertain/Arabic tokens");

    q4_ace_reset_stats(&ctx);
    q4_ace_get_stats(&ctx, &st);
    CHECK(st.total_evals == 0ULL && st.ufs_bytes_saved == 0ULL, "reset_stats zeroes all counters");
}

/* ---- Optional Test 8: Cross-language load of Python-emitted Q4AC file ---- */
static void test_cross_lang_q4ac_file(const char *path) {
    q4_ace_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    CHECK(q4_ace_ctx_load_file(&ctx, path, NULL) == Q4_ACE_OK,
          "C11 loader accepts Python-emitted Q4AC v1 binary (CRC32 + FP16 + 40x256)");
    CHECK(ctx.initialized && ctx.n_layers == 40u && ctx.n_experts == 256u &&
          ctx.has_layer_thresh,
          "Python-emitted Q4AC metadata verified in C11");
    float g0 = q4_ace_get_gsp(&ctx, 0u, 0u);
    float g39 = q4_ace_get_gsp(&ctx, 39u, 255u);
    CHECK(isfinite(g0) && g0 > 0.0f && isfinite(g39) && g39 > 0.0f,
          "Python-emitted FP16 GSP entries decode cleanly to positive finite FP32");
}

int main(int argc, char **argv) {
    printf("=== Harmony V7 8 GB Cold-Miss-Only ACE + token_alpha Test Suite ===\n");
    test_abi_crc_fp16_roundtrip();
    test_fail_closed_q4ac_parser();
    test_ram_hit_invariance();
    test_top4_never_skipped();
    test_entropy_and_arabic_guards();
    test_watch_your_norms_eq4_parity();
    test_zipf_8gb_ufs_simulation();
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--q4ac") == 0) {
            test_cross_lang_q4ac_file(argv[i + 1]);
        }
    }
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
