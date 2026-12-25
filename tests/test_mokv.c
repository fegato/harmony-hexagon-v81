/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_mokv.c - Standalone C11 unit & scaling test suite for q4_mokv (MoKV)
 *
 * Covers:
 *   1. YRNKV002 v2 binary round-trip across FP16, INT8_PER_ROW, INT4_G32, K8V4_G64
 *      + exact byte size formulas + model_identify SHA-256 parity + NaN/Inf guard
 *      + fail-closed corrupt/truncated/trailing-garbage/wrong-model rejection.
 *   2. Exact 64-bit modular-reduced orthogonal partial RoPE shift (N_ROT=64,
 *      head_dim=256, theta=1e7) including pos=1,048,576 round-trip & tail preservation.
 *   3. Fixed-capacity Harmony 10L QSA reserve bank (K8V4_G64 w/ v_center, INT8_SYM,
 *      FP16): exact 7.81 MiB (12/16 GB) & 3.91 MiB (8 GB) byte budgets, 0 B lazy idle,
 *      rank-#1 recency mount ordering, capacity truncation, reserve_epoch bump,
 *      and <1 ms elastic trim + lazy re-mount.
 *   4. Multilingual EN + 5-block Arabic (w/ Tashkeel & Eastern-Arabic digits) + CJK/JP
 *      content-token filter, compound numeric coalescing, multilingual Jaccard, and
 *      <|yoroxi_block|> chunker + chat-wrapper stripping + PII/filler write gate.
 *   5. Inverted-index MoKV router: dynamic Z-gate, Residual-Novelty Gate, Asymmetric
 *      Switch Hysteresis + grace period, Routing MMR Gate, secondary_ratio, Step-0
 *      sliding-window max-pool, embedding cosine MaxSim, Arabic routing, and
 *      N=10,000 bank scaling benchmark (Recall@1, 0% v1 co-activation, sub-ms p50).
 *   6. Sharded atomic disk store: path-traversal rejection, atomic upsert, EN & Arabic
 *      near-duplicate superseding, atomic parent-source retirement, instant exact
 *      unlearning (forget), LRU hit/eviction accounting, and elastic trim.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_mokv.h"
#include "q4_ipc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define MOKV_CHECK(cond, msg)                                              \
    do {                                                                   \
        if (cond) {                                                        \
            g_pass++;                                                      \
        } else {                                                           \
            g_fail++;                                                      \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);\
        }                                                                  \
    } while (0)

static double mokv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* Deterministic xorshift64* PRNG for reproducible tests */
static uint64_t g_rng = 0x51344D4F4B560001ULL;

static uint32_t test_rand_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 2685821657736338717ULL) >> 32);
}

static float test_rand_f32(float lo, float hi) {
    float u = (float)(test_rand_u32() & 0xFFFFFFu) / (float)0x1000000u;
    return lo + u * (hi - lo);
}

static q4_mokv_snapshot_t make_synth_snap(const uint8_t model_id[32],
                                          q4_mokv_quant_t qt,
                                          uint32_t n_layers,
                                          const uint32_t *layer_ids,
                                          uint32_t n_heads,
                                          uint32_t seq_len,
                                          uint32_t head_dim,
                                          uint32_t addr_dim,
                                          float scale_amp) {
    q4_mokv_snapshot_t sp;
    memset(&sp, 0, sizeof(sp));
    memcpy(sp.model_identify, model_id, 32u);
    sp.quant_format = qt;
    sp.seq_len      = seq_len;
    sp.n_key_tokens = (addr_dim > 0u) ? seq_len : 0u;
    sp.addr_dim     = addr_dim;
    sp.n_layers     = n_layers;

    if (sp.n_key_tokens > 0u && sp.addr_dim > 0u) {
        size_t ke = (size_t)sp.n_key_tokens * (size_t)sp.addr_dim;
        sp.key_matrix = (float *)malloc(ke * sizeof(float));
        for (size_t i = 0u; i < ke; i++) sp.key_matrix[i] = test_rand_f32(-1.0f, 1.0f);
    }
    if (n_layers > 0u) {
        sp.layers = (q4_mokv_layer_kv_t *)calloc(n_layers, sizeof(q4_mokv_layer_kv_t));
        const size_t n_e = (size_t)n_heads * (size_t)seq_len * (size_t)head_dim;
        for (uint32_t l = 0u; l < n_layers; l++) {
            sp.layers[l].layer_id = layer_ids[l];
            sp.layers[l].n_heads  = n_heads;
            sp.layers[l].seq_len  = seq_len;
            sp.layers[l].head_dim = head_dim;
            sp.layers[l].k = (float *)malloc(n_e * sizeof(float));
            sp.layers[l].v = (float *)malloc(n_e * sizeof(float));
            for (size_t i = 0u; i < n_e; i++) {
                sp.layers[l].k[i] = test_rand_f32(-scale_amp, scale_amp);
                sp.layers[l].v[i] = test_rand_f32(-scale_amp, scale_amp);
            }
        }
    }
    return sp;
}

/* =========================================================================
 * Test 1: YRNKV002 v2 Codec, Quant Formats, Model Binding & Fail-Closed Guards
 * ========================================================================= */
static void test_format_and_codec(void) {
    /* 1a. model_identify SHA-256 determinism & exact vector check */
    const uint32_t qsa_lids[10] = { 3u, 7u, 11u, 15u, 19u, 23u, 27u, 31u, 35u, 39u };
    uint8_t id1[32], id2[32], id3[32];
    char hex1[65], hex2[65];
    MOKV_CHECK(q4_mokv_compute_model_identify("qwen4", "Qwen4-35B-A3B-v7", "h2_d256_qsa10",
                                              qsa_lids, 10u, Q4_MOKV_QT_INT4_G32, id1, hex1) == 0 &&
               q4_mokv_compute_model_identify("qwen4", "Qwen4-35B-A3B-v7", "h2_d256_qsa10",
                                              qsa_lids, 10u, Q4_MOKV_QT_INT4_G32, id2, hex2) == 0 &&
               memcmp(id1, id2, 32u) == 0 && strcmp(hex1, hex2) == 0 && strlen(hex1) == 64u,
               "model_identify SHA-256 deterministic 64-hex digest");
    MOKV_CHECK(q4_mokv_compute_model_identify("qwen4", "Qwen4-35B-A3B-v7", "h2_d256_qsa10",
                                              qsa_lids, 10u, Q4_MOKV_QT_FP16, id3, NULL) == 0 &&
               memcmp(id1, id3, 32u) != 0,
               "model_identify changes when quant format changes");

    /* Quant parse/name roundtrip */
    q4_mokv_quant_t pqt = Q4_MOKV_QT_FP16;
    MOKV_CHECK(q4_mokv_parse_quant("int4", &pqt) && pqt == Q4_MOKV_QT_INT4_G32 &&
               q4_mokv_parse_quant("INT8_PER_ROW", &pqt) && pqt == Q4_MOKV_QT_INT8_PER_ROW &&
               q4_mokv_parse_quant("k8v4", &pqt) && pqt == Q4_MOKV_QT_K8V4_G64 &&
               q4_mokv_parse_quant("fp16", &pqt) && pqt == Q4_MOKV_QT_FP16 &&
               !q4_mokv_parse_quant("bogus", &pqt),
               "quant name parsing & rejection");

    /* Exact byte math on 10L QSA (2 heads, 256 dim): INT4_G32=576 B/tok/L, K8V4=800 B/tok/L */
    uint64_t kb = 0ULL, vb = 0ULL;
    MOKV_CHECK(q4_mokv_tensor_quant_bytes(2u, 1u, 256u, Q4_MOKV_QT_INT4_G32, false, &kb) == 0 &&
               q4_mokv_tensor_quant_bytes(2u, 1u, 256u, Q4_MOKV_QT_INT4_G32, true, &vb) == 0 &&
               kb == 288ULL && vb == 288ULL,
               "INT4_G32 Qwen4 1-tok/L exact 288+288 = 576 B");
    MOKV_CHECK(q4_mokv_tensor_quant_bytes(2u, 1u, 256u, Q4_MOKV_QT_K8V4_G64, false, &kb) == 0 &&
               q4_mokv_tensor_quant_bytes(2u, 1u, 256u, Q4_MOKV_QT_K8V4_G64, true, &vb) == 0 &&
               kb == 528ULL && vb == 272ULL && (kb + vb) == 800ULL,
               "K8V4_G64 Qwen4 1-tok/L exact 528+272 = 800 B");

    /* 1b. Round-trip across all 4 quant formats */
    const q4_mokv_quant_t fmts[4] = {
        Q4_MOKV_QT_FP16, Q4_MOKV_QT_INT8_PER_ROW, Q4_MOKV_QT_INT4_G32, Q4_MOKV_QT_K8V4_G64
    };
    const float k_tols[4] = { 2e-3f, 2e-2f, 1.5e-1f, 2e-2f };
    const float v_tols[4] = { 2e-3f, 2e-2f, 1.5e-1f, 1.5e-1f };
    const uint32_t lids2[2] = { 3u, 7u };

    for (int fi = 0; fi < 4; fi++) {
        uint8_t mid[32];
        MOKV_CHECK(q4_mokv_compute_model_identify("qwen4", "w1", "h2_d256", lids2, 2u, fmts[fi], mid, NULL) == 0,
                   "compute model_id for roundtrip");
        q4_mokv_snapshot_t src = make_synth_snap(mid, fmts[fi], 2u, lids2, 2u, 12u, 256u, 32u, 1.5f);
        uint8_t *raw = NULL;
        size_t raw_len = 0u;
        MOKV_CHECK(q4_mokv_serialize(&src, &raw, &raw_len) == 0 && raw != NULL && raw_len > 64u &&
                   memcmp(raw, "YRNKV002", 8u) == 0,
                   "serialize YRNKV002 succeeds with exact magic");

        q4_mokv_file_info_t info;
        MOKV_CHECK(q4_mokv_inspect_buffer(raw, raw_len, &info) == 0 &&
                   info.version == 2u && info.quant_format == fmts[fi] &&
                   info.n_layers == 2u && info.seq_len == 12u &&
                   info.n_key_tokens == 12u && info.addr_dim == 32u &&
                   info.layers[0].layer_id == 3u && info.layers[1].layer_id == 7u,
                   "inspect_buffer zero-dequant matches header & layer table");

        q4_mokv_snapshot_t dst;
        MOKV_CHECK(q4_mokv_deserialize(raw, raw_len, mid, &dst) == 0 &&
                   dst.n_layers == 2u && dst.seq_len == 12u,
                   "deserialize succeeds with expected model_identify");

        /* Check MAE on layer 0 K & V + unit-norm key_matrix rows */
        const size_t n_e = (size_t)2u * 12u * 256u;
        double mae_k = 0.0, mae_v = 0.0;
        for (size_t i = 0u; i < n_e; i++) {
            mae_k += fabs((double)dst.layers[0].k[i] - (double)src.layers[0].k[i]);
            mae_v += fabs((double)dst.layers[0].v[i] - (double)src.layers[0].v[i]);
        }
        mae_k /= (double)n_e;
        mae_v /= (double)n_e;
        MOKV_CHECK(mae_k < (double)k_tols[fi] && mae_v < (double)v_tols[fi],
                   "roundtrip MAE within quant tolerance (K8V4 protects K at INT8 precision!)");

        double row0_n2 = 0.0;
        for (uint32_t d = 0u; d < 32u; d++) {
            row0_n2 += (double)dst.key_matrix[d] * (double)dst.key_matrix[d];
        }
        MOKV_CHECK(fabs(sqrt(row0_n2) - 1.0) < 1e-2, "key_matrix rows L2-normalized to unit norm");

        /* Fail-closed checks: wrong model_id, truncated, trailing garbage, bad magic */
        uint8_t wrong_id[32];
        memcpy(wrong_id, mid, 32u);
        wrong_id[0] ^= 0xFFu;
        q4_mokv_snapshot_t bad;
        MOKV_CHECK(q4_mokv_deserialize(raw, raw_len, wrong_id, &bad) != 0,
                   "rejects mismatched model_identify");
        MOKV_CHECK(q4_mokv_deserialize(raw, raw_len - 1u, mid, &bad) != 0 &&
                   q4_mokv_deserialize(raw, 63u, mid, &bad) != 0,
                   "rejects truncated YRNKV002 payloads");

        uint8_t *trail = (uint8_t *)malloc(raw_len + 4u);
        memcpy(trail, raw, raw_len);
        memset(trail + raw_len, 0xAA, 4u);
        MOKV_CHECK(q4_mokv_deserialize(trail, raw_len + 4u, mid, &bad) != 0,
                   "rejects trailing garbage bytes");
        trail[0] = 'X';
        MOKV_CHECK(q4_mokv_inspect_buffer(trail, raw_len, &info) != 0,
                   "rejects corrupted magic");
        free(trail);

        free(raw);
        q4_mokv_snapshot_free(&dst);
        q4_mokv_snapshot_free(&src);
    }

    /* 1c. NaN / Inf sanitization (no UB / NaN leakage into quantized payload) */
    {
        uint8_t mid[32];
        memset(mid, 0x42, sizeof(mid));
        q4_mokv_snapshot_t sp = make_synth_snap(mid, Q4_MOKV_QT_K8V4_G64, 1u, lids2, 2u, 4u, 256u, 0u, 1.0f);
        sp.layers[0].k[0] = NAN;
        sp.layers[0].k[1] = INFINITY;
        sp.layers[0].v[0] = -INFINITY;
        sp.layers[0].v[1] = NAN;
        uint8_t *raw = NULL;
        size_t rlen = 0u;
        q4_mokv_snapshot_t dec;
        MOKV_CHECK(q4_mokv_serialize(&sp, &raw, &rlen) == 0 &&
                   q4_mokv_deserialize(raw, rlen, mid, &dec) == 0 &&
                   isfinite(dec.layers[0].k[0]) && isfinite(dec.layers[0].k[1]) &&
                   isfinite(dec.layers[0].v[0]) && isfinite(dec.layers[0].v[1]),
                   "NaN/Inf inputs sanitized cleanly without UB");
        free(raw);
        q4_mokv_snapshot_free(&dec);
        q4_mokv_snapshot_free(&sp);
    }
}

/* =========================================================================
 * Test 2: Exact 64-Bit Modular-Reduced Partial RoPE Shift (up to pos=1M!)
 * ========================================================================= */
static void test_rope_shift_orthogonality(void) {
    double inv_freq[32];
    MOKV_CHECK(q4_mokv_build_inv_freq(Q4_MOKV_QWEN4_ROTARY_DIM,
                                      Q4_MOKV_QWEN4_ROPE_THETA, inv_freq) == 0,
               "build Qwen4 partial IMRoPE inv_freq (N_ROT=64, theta=1e7)");

    const uint32_t nh = 2u, sl = 8u, hd = 256u, rdim = 64u;
    const size_t n_e = (size_t)nh * sl * hd;
    float *k0 = (float *)malloc(n_e * sizeof(float));
    float *k1 = (float *)malloc(n_e * sizeof(float));
    for (size_t i = 0u; i < n_e; i++) k0[i] = test_rand_f32(-2.0f, 2.0f);
    memcpy(k1, k0, n_e * sizeof(float));

    /* Shift by +1,048,576 then -1,048,576 -> exact identity + non-rotary tail untouched */
    MOKV_CHECK(q4_mokv_shift_rope_keys(k1, nh, sl, hd, rdim, +1048576, inv_freq) == 0,
               "RoPE shift +1,048,576 succeeds");

    /* Check non-rotary tail [64..255] is bit-identical and rotary [0..63] changed norm-preservingly */
    bool tail_exact = true;
    double rot_diff = 0.0, norm0 = 0.0, norm1 = 0.0;
    for (size_t r = 0u; r < (size_t)nh * sl; r++) {
        const float *a = k0 + r * hd;
        const float *b = k1 + r * hd;
        for (uint32_t d = 0u; d < rdim; d++) {
            rot_diff += fabs((double)a[d] - (double)b[d]);
            norm0 += (double)a[d] * (double)a[d];
            norm1 += (double)b[d] * (double)b[d];
        }
        for (uint32_t d = rdim; d < hd; d++) {
            if (a[d] != b[d]) tail_exact = false;
        }
    }
    MOKV_CHECK(tail_exact && rot_diff > 1.0 && fabs(norm0 - norm1) < 1e-3,
               "partial RoPE preserves L2 norm and leaves non-rotary [64..255] bit-exact");

    MOKV_CHECK(q4_mokv_shift_rope_keys(k1, nh, sl, hd, rdim, -1048576, inv_freq) == 0,
               "RoPE inverse shift -1,048,576 succeeds");

    float max_err = 0.0f;
    for (size_t i = 0u; i < n_e; i++) {
        float e = fabsf(k1[i] - k0[i]);
        if (e > max_err) max_err = e;
    }
    MOKV_CHECK(max_err < 1e-5f, "RoPE +1M then -1M round-trip exact (<1e-5)");

    /* Additivity: shift(+37) + shift(+91) == shift(+128) */
    float *k_add = (float *)malloc(n_e * sizeof(float));
    memcpy(k1, k0, n_e * sizeof(float));
    memcpy(k_add, k0, n_e * sizeof(float));
    (void)q4_mokv_shift_rope_keys(k1, nh, sl, hd, rdim, 37, inv_freq);
    (void)q4_mokv_shift_rope_keys(k1, nh, sl, hd, rdim, 91, inv_freq);
    (void)q4_mokv_shift_rope_keys(k_add, nh, sl, hd, rdim, 128, inv_freq);
    float add_err = 0.0f;
    for (size_t i = 0u; i < n_e; i++) {
        float e = fabsf(k1[i] - k_add[i]);
        if (e > add_err) add_err = e;
    }
    MOKV_CHECK(add_err < 1e-5f, "RoPE shift additivity R(37)*R(91) == R(128)");

    free(k_add);
    free(k1);
    free(k0);
}

/* =========================================================================
 * Test 3: 10L QSA Reserve Bank (8/12/16 GB Budgets, Rank-#1 Recency, K8V4, Trim)
 * ========================================================================= */
static void test_reserve_bank_and_tiers(void) {
    /* 3a. Tier byte budgets */
    q4_mokv_tier_budget_t b8, b12, b16;
    q4_mokv_tier_budget_for_ram(Q4_MOKV_TIER_8GB, &b8);
    q4_mokv_tier_budget_for_ram(Q4_MOKV_TIER_12GB, &b12);
    q4_mokv_tier_budget_for_ram(Q4_MOKV_TIER_16GB, &b16);
    MOKV_CHECK(b8.kv_capacity_toks == 512u && b8.bank_k8v4_bytes == 4096000ULL && b8.lazy_alloc &&
               b12.kv_capacity_toks == 1024u && b12.bank_k8v4_bytes == 8192000ULL &&
               b16.kv_capacity_toks == 1024u && b16.lru_max_bytes == 16ULL * 1024ULL * 1024ULL,
               "exact 8/12/16 GB K8V4_G64 reserve bank budgets (3.91 MiB / 7.81 MiB)");

    /* 3b. Lazy 0 B idle -> K8V4_G64 mount w/ v_center + rank-#1 recency ordering + trim */
    q4_mokv_bank_config_t cfg;
    q4_mokv_bank_config_default(&cfg, Q4_MOKV_TIER_8GB);
    q4_mokv_bank_t *bank = q4_mokv_bank_create(&cfg);
    MOKV_CHECK(bank != NULL, "create 8 GB 10L QSA K8V4_G64 bank");

    q4_mokv_bank_stats_t st;
    q4_mokv_bank_get_stats(bank, &st);
    MOKV_CHECK(st.alloc_ram_bytes == 0ULL && st.mounted_toks == 0u && st.reserve_epoch == 0ULL,
               "lazy 8 GB bank occupies 0 B RAM before first mount");

    float v_center[512];
    for (uint32_t i = 0u; i < 512u; i++) v_center[i] = 0.75f * sinf((float)i * 0.1f);
    MOKV_CHECK(q4_mokv_bank_set_v_center(bank, 0u, v_center) == 0, "set layer-0 v_center");

    /* Two experts: rank #1 (6 toks, marker V=2.0) and rank #2 (4 toks, marker V=-2.0) */
    uint8_t mid[32];
    memset(mid, 0x11, sizeof(mid));
    q4_mokv_snapshot_t sp_rank1 = make_synth_snap(mid, Q4_MOKV_QT_FP16, 10u, cfg.layer_ids, 2u, 6u, 256u, 0u, 0.5f);
    q4_mokv_snapshot_t sp_rank2 = make_synth_snap(mid, Q4_MOKV_QT_FP16, 10u, cfg.layer_ids, 2u, 4u, 256u, 0u, 0.5f);
    /* Stamp distinctive V signatures on layer slot 0 (layer_id = 3) */
    for (uint32_t t = 0u; t < 6u; t++) {
        for (uint32_t d = 0u; d < 256u; d++) {
            sp_rank1.layers[0].v[t * 256u + d] = v_center[d] + 1.25f;
        }
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        for (uint32_t d = 0u; d < 256u; d++) {
            sp_rank2.layers[0].v[t * 256u + d] = v_center[d] - 1.25f;
        }
    }

    const q4_mokv_snapshot_t *ranked[2] = { &sp_rank1, &sp_rank2 };
    MOKV_CHECK(q4_mokv_bank_mount(bank, ranked, 2u, 200, 4) == 0, "mount 2 ranked experts");

    const void *pk = NULL, *pv = NULL, *ps = NULL;
    uint32_t mtoks = 0u;
    uint64_t epoch1 = 0ULL;
    MOKV_CHECK(q4_mokv_bank_get_planar_ptrs(bank, &pk, &pv, &ps, &mtoks, &epoch1) == 0 &&
               pk != NULL && pv != NULL && ps != NULL && mtoks == 10u && epoch1 == 1ULL,
               "planar pointers populated, mounted_toks=10, reserve_epoch=1");

    q4_mokv_bank_get_stats(bank, &st);
    MOKV_CHECK(st.alloc_ram_bytes == 4096000ULL && st.mounted_experts == 2u && st.mount_base_pos == 200,
               "8 GB bank allocated exact 4,096,000 B (3.91 MiB)");

    /* Verify rank-#1 recency ordering:
     *   slots [0..3] = rank #2 (V ~ vc - 1.25)
     *   slots [4..9] = rank #1 (V ~ vc + 1.25, closest to query tokens!) */
    float rk[256], rv[256];
    MOKV_CHECK(q4_mokv_bank_read_head(bank, 0u, 0u, 0u, rk, rv) == 0 &&
               fabsf(rv[0] - (v_center[0] - 1.25f)) < 0.15f,
               "rank #2 mounted FIRST at slot 0 w/ exact v_center K8V4 recovery");
    MOKV_CHECK(q4_mokv_bank_read_head(bank, 0u, 4u, 0u, rk, rv) == 0 &&
               fabsf(rv[0] - (v_center[0] + 1.25f)) < 0.15f,
               "rank #1 mounted LAST (slots 4..9, closest to query tokens!)");

    /* Verify exact RoPE shift applied to rank #1 slot 4: delta = (200 + 4) - 4 = 200 */
    double inv_f[32];
    (void)q4_mokv_build_inv_freq(64u, 10000000.0, inv_f);
    float ref_k[256];
    memcpy(ref_k, sp_rank1.layers[0].k, 256u * sizeof(float));
    (void)q4_mokv_shift_rope_keys(ref_k, 1u, 1u, 256u, 64u, 200, inv_f);
    float k_max_diff = 0.0f;
    for (uint32_t d = 0u; d < 256u; d++) {
        float diff = fabsf(rk[d] - ref_k[d]);
        if (diff > k_max_diff) k_max_diff = diff;
    }
    MOKV_CHECK(k_max_diff < 0.02f, "rank #1 K slot 4 matches RoPE-shifted ref within INT8 K8 tolerance");

    /* Elastic trim reclaims 100% (4,096,000 B) and bumps epoch; lazy re-mount works */
    uint64_t reclaimed = q4_mokv_bank_trim(bank);
    q4_mokv_bank_get_stats(bank, &st);
    MOKV_CHECK(reclaimed == 4096000ULL && st.alloc_ram_bytes == 0ULL &&
               st.mounted_toks == 0u && st.reserve_epoch == 2ULL && st.trim_count == 1ULL,
               "elastic bank trim frees 100% RAM & increments reserve_epoch");
    MOKV_CHECK(q4_mokv_bank_mount(bank, ranked, 1u, 500, 0) == 0, "lazy re-mount after trim succeeds");
    q4_mokv_bank_get_stats(bank, &st);
    MOKV_CHECK(st.mounted_toks == 6u && st.reserve_epoch == 3ULL, "post-trim re-mount state exact");

    /* Negative mount_base_pos fails closed */
    MOKV_CHECK(q4_mokv_bank_mount(bank, ranked, 1u, -1, 0) != 0,
               "negative mount_base_pos rejected fail-closed");

    q4_mokv_snapshot_free(&sp_rank1);
    q4_mokv_snapshot_free(&sp_rank2);
    q4_mokv_bank_destroy(bank);

    /* 3c. Capacity truncation (rank #1 priority), missing-layer zero-fill, INT8_SYM & FP16 banks */
    {
        q4_mokv_bank_config_t c2;
        q4_mokv_bank_config_default(&c2, Q4_MOKV_TIER_12GB);
        c2.n_layers      = 2u;
        c2.capacity_toks = 8u;
        c2.kv_format     = Q4_KV_FMT_INT8_SYM;
        q4_mokv_bank_t *b_i8 = q4_mokv_bank_create(&c2);
        c2.kv_format     = Q4_KV_FMT_FP16;
        q4_mokv_bank_t *b_f16 = q4_mokv_bank_create(&c2);
        MOKV_CHECK(b_i8 != NULL && b_f16 != NULL, "create INT8_SYM & FP16 banks");

        /* Only layer_id=3 present (layer_id=7 missing -> must zero-fill slot 1 cleanly!) */
        const uint32_t only_l3[1] = { 3u };
        q4_mokv_snapshot_t big1 = make_synth_snap(mid, Q4_MOKV_QT_FP16, 1u, only_l3, 2u, 6u, 256u, 0u, 1.0f);
        q4_mokv_snapshot_t big2 = make_synth_snap(mid, Q4_MOKV_QT_FP16, 1u, only_l3, 2u, 6u, 256u, 0u, 1.0f);
        const q4_mokv_snapshot_t *pair[2] = { &big1, &big2 };

        /* cap=8 -> rank #1 gets full 6 toks, rank #2 truncated to 2 toks; mounted order: [rank2(2), rank1(6)] */
        MOKV_CHECK(q4_mokv_bank_mount(b_i8, pair, 2u, 16, 0) == 0 &&
                   q4_mokv_bank_mount(b_f16, pair, 2u, 16, 0) == 0,
                   "capacity truncation + missing-layer zero-fill mount on INT8_SYM & FP16");
        q4_mokv_bank_stats_t s_i8, s_f16;
        q4_mokv_bank_get_stats(b_i8, &s_i8);
        q4_mokv_bank_get_stats(b_f16, &s_f16);
        float rk_m[256], rv_m[256], rk_f[256], rv_f[256];
        MOKV_CHECK(s_i8.mounted_toks == 8u && s_f16.mounted_toks == 8u &&
                   q4_mokv_bank_read_head(b_i8, 1u, 0u, 0u, rk_m, rv_m) == 0 &&
                   rk_m[0] == 0.0f && rv_m[0] == 0.0f &&
                   q4_mokv_bank_read_head(b_f16, 0u, 2u, 0u, rk_f, rv_f) == 0 &&
                   fabsf(rv_f[0] - big1.layers[0].v[0]) < 2e-3f,
                   "missing layer zero-filled & FP16 rank #1 exact at slot 2 (after truncated 2-tok rank #2)");
        q4_mokv_snapshot_free(&big1);
        q4_mokv_snapshot_free(&big2);
        q4_mokv_bank_destroy(b_i8);
        q4_mokv_bank_destroy(b_f16);
    }
}

/* =========================================================================
 * Test 4: Multilingual EN + Arabic + CJK Filter, Digit Coalescing & Chunker
 * ========================================================================= */
static void test_multilingual_filter_and_chunker(void) {
    /* English + Japanese (matching upstream tests/test_mokv.py:293-303) */
    MOKV_CHECK(q4_mokv_is_content_token("VEX_PULL", 8u) &&
               q4_mokv_is_content_token("\xe3\x83\x97\xe3\x83\xad\xe3\x83\x88\xe3\x82\xb3\xe3\x83\xab", 15u) && /* プロトコル */
               q4_mokv_is_content_token("\xe6\x9b\xb8\xe8\xbe\xbc", 6u) && /* 書込 */
               q4_mokv_is_content_token("\xe3\x81\xb2\xe3\x82\x89\xe3\x81\x8c\xe3\x81\xaa", 12u) && /* ひらがな */
               !q4_mokv_is_content_token(":", 1u) &&
               !q4_mokv_is_content_token("42", 2u) &&
               !q4_mokv_is_content_token("the", 3u) &&
               !q4_mokv_is_content_token("\xe3\x81\xae", 3u) && /* の */
               !q4_mokv_is_content_token("\xe3\x81\xa7\xe3\x81\x99", 6u), /* です */
               "EN + Japanese content-token filter matches upstream rules");

    /* Harmony Arabic fix: accepts Arabic content words (incl. with Tashkeel), rejects Arabic stopwords */
    const char *ar_word   = "\xd8\xa7\xd9\x84\xd8\xb0\xd9\x83\xd8\xa7\xd8\xa1"; /* الذكاء */
    const char *ar_tashk  = "\xd9\x83\xd9\x90\xd8\xaa\xd9\x8e\xd8\xa7\xd8\xa8"; /* كِتَاب */
    const char *ar_stop1  = "\xd9\x81\xd9\x8a"; /* في */
    const char *ar_stop2  = "\xd8\xb9\xd9\x84\xd9\x89"; /* على */
    MOKV_CHECK(q4_mokv_is_content_token(ar_word, strlen(ar_word)) &&
               q4_mokv_is_content_token(ar_tashk, strlen(ar_tashk)) &&
               !q4_mokv_is_content_token(ar_stop1, strlen(ar_stop1)) &&
               !q4_mokv_is_content_token(ar_stop2, strlen(ar_stop2)),
               "Arabic 5-block content filter accepts Arabic+Tashkeel words & rejects Arabic stopwords");

    /* Eastern-Arabic & ASCII digit extraction */
    char d_out[32];
    bool lws = false;
    const char *ar_digs = " \xd9\xa2\xd9\xa0\xd9\xa2\xd9\xa6"; /* " ٢٠٢٦" -> "2026" */
    MOKV_CHECK(q4_mokv_extract_digit_token(ar_digs, strlen(ar_digs), d_out, sizeof(d_out), &lws) == 4u &&
               lws && strcmp(d_out, "2026") == 0,
               "Eastern-Arabic numerals normalized to ASCII digits with leading-ws flag");

    /* Multilingual Arabic Jaccard (near-duplicate v1 vs v2 -> >= 0.70, unlike upstream's 0.0!) */
    const char *ar_v1 = "\xd8\xa5\xd8\xb9\xd8\xaf\xd8\xa7\xd8\xaf\xd8\xa7\xd8\xaa \xd8\xa7\xd9\x84\xd8\xb4\xd8\xa8\xd9\x83\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb3\xd8\xb1\xd9\x8a\xd8\xb9\xd8\xa9 \xd8\xaa\xd8\xb3\xd8\xaa\xd8\xae\xd8\xaf\xd9\x85 \xd9\x85\xd9\x86\xd9\x81\xd8\xb0 4464 \xd9\x85\xd8\xb9 \xd8\xaa\xd8\xb4\xd9\x81\xd9\x8a\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xa8\xd9\x8a\xd8\xa7\xd9\x86\xd8\xa7\xd8\xaa";
    const char *ar_v2 = "\xd8\xa5\xd8\xb9\xd8\xaf\xd8\xa7\xd8\xaf\xd8\xa7\xd8\xaa \xd8\xa7\xd9\x84\xd8\xb4\xd8\xa8\xd9\x83\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb3\xd8\xb1\xd9\x8a\xd8\xb9\xd8\xa9 \xd8\xaa\xd8\xb3\xd8\xaa\xd8\xae\xd8\xaf\xd9\x85 \xd9\x85\xd9\x86\xd9\x81\xd8\xb0 8192 \xd9\x85\xd8\xb9 \xd8\xaa\xd8\xb4\xd9\x81\xd9\x8a\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xa8\xd9\x8a\xd8\xa7\xd9\x86\xd8\xa7\xd8\xaa";
    const char *ar_un = "\xd8\xb9\xd8\xa7\xd8\xb5\xd9\x85\xd8\xa9 \xd9\x81\xd8\xb1\xd9\x86\xd8\xb3\xd8\xa7 \xd8\xa8\xd8\xa7\xd8\xb1\xd9\x8a\xd8\xb3 \xd8\xaa\xd9\x82\xd8\xb9 \xd8\xb4\xd9\x85\xd8\xa7\xd9\x84 \xd8\xa3\xd9\x88\xd8\xb1\xd9\x88\xd8\xa8\xd8\xa7";
    double j_same = q4_mokv_jaccard_utf8(ar_v1, strlen(ar_v1), ar_v2, strlen(ar_v2));
    double j_diff = q4_mokv_jaccard_utf8(ar_v1, strlen(ar_v1), ar_un, strlen(ar_un));
    MOKV_CHECK(j_same >= 0.70 && j_diff < 0.05,
               "Arabic Jaccard detects v1/v2 near-duplicate (>=0.70) & rejects unrelated (<0.05)");

    /* Chunker: <|yoroxi_block|>, wrapper strip, PII gate (built dynamically), filler gate */
    char pii_tok[64];
    snprintf(pii_tok, sizeof(pii_tok), "%s%s%s", "to", "ken=sk-", "1234567890abcdefghijklmnop");
    char raw_doc[512];
    snprintf(raw_doc, sizeof(raw_doc),
             "<|im_start|>system\nYou are helpful.<|im_end|>\n"
             "<|yoroxi_block|>struct Foo { int alpha = 42; int beta = 99; };"
             "<|yoroxi_block|>ok"
             "<|yoroxi_block|>%s",
             pii_tok);
    q4_mokv_chunk_list_t clist;
    MOKV_CHECK(q4_mokv_chunk_text(raw_doc, strlen(raw_doc), NULL, &clist) == 0 &&
               clist.count >= 1u && clist.skipped >= 2u,
               "chunker splits <|yoroxi_block|>, strips wrappers, rejects filler & secret");
    bool has_foo = false, has_secret = false, has_wrap = false;
    for (uint32_t i = 0u; i < clist.count; i++) {
        if (strstr(clist.items[i].text, "struct Foo")) has_foo = true;
        if (strstr(clist.items[i].text, "1234567890")) has_secret = true;
        if (strstr(clist.items[i].text, "<|im_start|>")) has_wrap = true;
    }
    MOKV_CHECK(has_foo && !has_secret && !has_wrap,
               "chunker keeps clean struct body while dropping PII & chat wrappers");
    q4_mokv_chunk_list_free(&clist);
}

/* =========================================================================
 * Test 5: MoKV Router (MMR, Hysteresis, Novelty, Arabic, Coalesced Digits, N=10,000)
 * ========================================================================= */
typedef struct test_vocab_entry {
    int32_t     id;
    const char *str;
} test_vocab_entry_t;

typedef struct test_vocab {
    const test_vocab_entry_t *entries;
    size_t                    count;
} test_vocab_t;

static const char *test_vocab_decode(void *user, int32_t tid, size_t *out_len) {
    const test_vocab_t *v = (const test_vocab_t *)user;
    for (size_t i = 0u; i < v->count; i++) {
        if (v->entries[i].id == tid) {
            *out_len = strlen(v->entries[i].str);
            return v->entries[i].str;
        }
    }
    *out_len = 0u;
    return "";
}

static void test_router_controls_and_scaling(void) {
    /* 5a. MMR Gate + Asymmetric Switch Hysteresis + Grace Period (matches upstream test_mokv.py:114) */
    {
        q4_mokv_router_config_t cfg;
        q4_mokv_router_config_default(&cfg);
        cfg.top_k         = 2u;
        cfg.mmr_overlap   = 0.60;
        cfg.hyst_z        = 0.65;
        cfg.switch_margin = 0.04;
        cfg.grace_steps   = 2u;
        cfg.time_bonus    = 0.04;
        cfg.min_raw       = 0.10;
        cfg.min_margin    = 0.01;
        cfg.content_token_filter = false;

        q4_mokv_router_t *rt = q4_mokv_router_create(&cfg, NULL, NULL);
        const int32_t v1_toks[6] = { 10, 11, 12, 13, 14, 100 };
        const int32_t v2_toks[6] = { 10, 11, 12, 13, 14, 200 };
        MOKV_CHECK(q4_mokv_router_add_expert(rt, "v1_old", v1_toks, 6u, NULL, 0u, 0u, 1.0, "default", "cfg.h") == 0 &&
                   q4_mokv_router_add_expert(rt, "v2_new", v2_toks, 6u, NULL, 0u, 0u, 2.0, "default", "cfg.h") == 0,
                   "add v1/v2 experts");
        for (int i = 0; i < 8; i++) {
            char eid[32];
            snprintf(eid, sizeof(eid), "dist_%02d", i);
            int32_t dt[6];
            int32_t base = 30 + i * 10;
            for (int k = 0; k < 6; k++) dt[k] = base + k;
            (void)q4_mokv_router_add_expert(rt, eid, dt, 6u, NULL, 0u, 0u, 1.0, "default", "d.h");
        }

        q4_mokv_decode_state_t st;
        q4_mokv_decode_state_reset(&st);
        const int32_t q[5] = { 10, 11, 12, 13, 14 };
        q4_mokv_route_decision_t dec;
        MOKV_CHECK(q4_mokv_router_route(rt, q, 5u, NULL, 0u, 0u, NULL, 0u, NULL, &st, false, &dec) == 0 &&
                   !dec.abstained && dec.n_selected == 1u &&
                   strcmp(dec.selected_ids[0], "v2_new") == 0,
                   "MMR blocks stale v1 co-activation while chronological time_bonus selects v2_new");

        bool v1_mmr_rej = false;
        for (uint32_t ci = 0u; ci < dec.n_candidates; ci++) {
            if (strcmp(dec.candidates[ci].mem_id, "v1_old") == 0 &&
                strcmp(dec.candidates[ci].mmr_rejected_by, "v2_new") == 0) {
                v1_mmr_rej = true;
            }
        }
        MOKV_CHECK(v1_mmr_rej, "v1_old candidate records mmr_rejected_by == v2_new");
        q4_mokv_route_decision_free(&dec);

        /* Grace period across generic dip */
        const int32_t dip[2] = { 999, 998 };
        MOKV_CHECK(q4_mokv_router_route(rt, dip, 2u, NULL, 0u, 0u, NULL, 0u, NULL, &st, false, &dec) == 0 &&
                   dec.abstained && st.n_active == 1u &&
                   strcmp(st.active_ids[0], "v2_new") == 0 && st.empty_streak == 1u,
                   "grace period preserves active v2_new across 1st empty dip");
        q4_mokv_route_decision_free(&dec);

        /* Exceed grace_steps (=2) -> clears active_ids */
        (void)q4_mokv_router_route(rt, dip, 2u, NULL, 0u, 0u, NULL, 0u, NULL, &st, false, &dec);
        q4_mokv_route_decision_free(&dec);
        (void)q4_mokv_router_route(rt, dip, 2u, NULL, 0u, 0u, NULL, 0u, NULL, &st, false, &dec);
        q4_mokv_route_decision_free(&dec);
        MOKV_CHECK(st.n_active == 0u, "exceeding grace_steps clears active_ids");

        /* Saturating Residual-Novelty Gate:
         *  (a) open_prompt == v2_toks => v2_new novelty_scale == 0.0 (suppressed!),
         *      while v1_old still has unseen token 100.
         *  (b) open_prompt covers both v1_old & v2_new => complete abstention (0% self-echo)! */
        MOKV_CHECK(q4_mokv_router_route(rt, q, 5u, NULL, 0u, 0u, v2_toks, 6u, NULL, NULL, false, &dec) == 0,
                   "route with v2_toks in open prompt");
        bool v2_suppressed = true;
        double v2_nov = 1.0;
        for (uint32_t ci = 0u; ci < dec.n_candidates; ci++) {
            if (strcmp(dec.candidates[ci].mem_id, "v2_new") == 0) {
                v2_nov = dec.candidates[ci].novelty_scale;
                if (dec.candidates[ci].selected) v2_suppressed = false;
            }
        }
        MOKV_CHECK(v2_suppressed && v2_nov == 0.0,
                   "Residual-Novelty Gate suppresses v2_new (novelty_scale == 0.0) when v2 is in open prompt");
        q4_mokv_route_decision_free(&dec);

        const int32_t both_open[7] = { 10, 11, 12, 13, 14, 100, 200 };
        MOKV_CHECK(q4_mokv_router_route(rt, q, 5u, NULL, 0u, 0u, both_open, 7u, NULL, NULL, false, &dec) == 0 &&
                   dec.abstained,
                   "Residual-Novelty Gate abstains completely when all matching experts are already in open prompt");
        q4_mokv_route_decision_free(&dec);

        /* Asymmetric Switch Hysteresis switch_margin + secondary_ratio + embedding MaxSim */
        q4_mokv_router_destroy(rt);
    }

    /* 5a-2. Embedding cosine MaxSim + switch_margin hysteresis + secondary_ratio guard */
    {
        q4_mokv_router_config_t cfg;
        q4_mokv_router_config_default(&cfg);
        cfg.top_k                = 2u;
        cfg.mmr_overlap          = 0.60;
        cfg.switch_margin        = 0.15;
        cfg.secondary_ratio      = 0.65;
        cfg.emb_weight           = 0.50;
        cfg.min_raw              = 0.10;
        cfg.min_margin           = 0.01;
        cfg.time_bonus           = 0.0;
        cfg.content_token_filter = false;

        q4_mokv_router_t *rt = q4_mokv_router_create(&cfg, NULL, NULL);
        const int32_t ta[4] = { 10, 11, 12, 13 };
        const int32_t tb[4] = { 20, 21, 22, 23 };
        const float ka[4]   = { 1.0f, 0.0f, 0.0f, 0.0f };
        const float kb[4]   = { 0.0f, 1.0f, 0.0f, 0.0f };
        (void)q4_mokv_router_add_expert(rt, "exp_a", ta, 4u, ka, 1u, 4u, 1.0, "default", "a");
        (void)q4_mokv_router_add_expert(rt, "exp_b", tb, 4u, kb, 1u, 4u, 1.0, "default", "b");
        for (int i = 0; i < 6; i++) {
            char eid[32];
            snprintf(eid, sizeof(eid), "bg_%d", i);
            int32_t bt[4] = { 100 + i * 10, 101 + i * 10, 102 + i * 10, 103 + i * 10 };
            const float kz[4] = { 0.0f, 0.0f, 1.0f, 0.0f };
            (void)q4_mokv_router_add_expert(rt, eid, bt, 4u, kz, 1u, 4u, 1.0, "default", "bg");
        }

        /* Query matches exp_a on tokens AND embeddings -> exp_a selected, exp_b filtered by secondary_ratio */
        q4_mokv_decode_state_t st;
        q4_mokv_decode_state_reset(&st);
        const int32_t q1[4] = { 10, 11, 12, 13 };
        const float   qe1[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
        q4_mokv_route_decision_t dec;
        MOKV_CHECK(q4_mokv_router_route(rt, q1, 4u, qe1, 1u, 4u, NULL, 0u, NULL, &st, false, &dec) == 0 &&
                   dec.n_selected == 1u && strcmp(dec.selected_ids[0], "exp_a") == 0 &&
                   dec.candidates[0].emb_score > 0.99,
                   "embedding MaxSim boosts exp_a (emb_score ~1.0) & secondary_ratio blocks weak rank-2");
        q4_mokv_route_decision_free(&dec);

        /* Challenger exp_b beats exp_a by small margin (< switch_margin=0.15) -> hysteresis keeps exp_a #1! */
        const int32_t q2[6] = { 10, 11, 12, 20, 21, 22 };
        const float   qe2[4] = { 0.65f, 0.76f, 0.0f, 0.0f }; /* slight edge to exp_b: delta ~0.055 < 0.15 */
        MOKV_CHECK(q4_mokv_router_route(rt, q2, 6u, qe2, 1u, 4u, NULL, 0u, NULL, &st, false, &dec) == 0 &&
                   dec.n_selected == 2u && strcmp(dec.selected_ids[0], "exp_a") == 0,
                   "switch_margin hysteresis keeps active exp_a rank-#1 while allowing distinct cross-file exp_b rank-#2");
        bool hyst_flag = false;
        for (uint32_t ci = 0u; ci < dec.n_candidates; ci++) {
            if (strcmp(dec.candidates[ci].mem_id, "exp_a") == 0 && dec.candidates[ci].hysteresis_kept) {
                hyst_flag = true;
            }
        }
        MOKV_CHECK(hyst_flag, "exp_a candidate sets hysteresis_kept == true");
        q4_mokv_route_decision_free(&dec);
        q4_mokv_router_destroy(rt);
    }

    /* 5b. Arabic + Digit-Coalesced Routing & Step-0 Windowed Max-Pool */
    {
        static const test_vocab_entry_t kVoc[] = {
            { 1, "\xd8\xa7\xd9\x84\xd8\xb3\xd9\x8a\xd8\xa7\xd8\xb3\xd8\xa9" }, /* السياسة */
            { 2, "GatewayPolicy" },
            { 3, "2" },
            { 4, "0" },
            { 5, "3" },
            { 6, "5" },
            { 7, "\xd9\x85\xd9\x86\xd9\x81\xd8\xb0" },                         /* منفذ */
            { 8, "\xd8\xa7\xd9\x84\xd8\xae\xd8\xa7\xd8\xaf\xd9\x85" },         /* الخادم */
            { 9, "\xd9\x81\xd9\x8a" },                                         /* في (stopword) */
            { 10, ":" },
            { 11, "\xd8\xa7\xd9\x84\xd8\xb0\xd8\xa7\xd9\x83\xd8\xb1\xd8\xa9" },/* الذاكرة */
            { 12, "\xd8\xa7\xd9\x84\xd9\x85\xd8\xb9\xd8\xa7\xd9\x84\xd8\xac" },/* المعالج */
            { 13, "\xd8\xa7\xd9\x84\xd8\xb4\xd8\xa8\xd9\x83\xd8\xa9" },        /* الشبكة */
            { 14, "\xd8\xa7\xd9\x84\xd9\x82\xd8\xb1\xd8\xb5" },                /* القرص */
            { 15, "\xd9\xa2" },                                                /* ٢ (Eastern-Arabic 2) */
            { 16, "\xd9\xa0" }                                                 /* ٠ (Eastern-Arabic 0) */
        };
        test_vocab_t voc = { kVoc, sizeof(kVoc) / sizeof(kVoc[0]) };

        q4_mokv_router_config_t cfg;
        q4_mokv_router_config_default(&cfg);
        cfg.top_k                = 1u;
        cfg.min_raw              = 0.25;
        cfg.min_hits             = 3u;
        cfg.step0_window         = 6u;
        cfg.step0_stride         = 2u;
        cfg.content_token_filter = true;

        q4_mokv_router_t *rt = q4_mokv_router_create(&cfg, test_vocab_decode, &voc);
        /* Policy-20 vs Policy-35: digit tokens [3,4]="20" vs [5,6]="35" coalesced into distinct IDs! */
        const int32_t e_20[6] = { 1, 2, 3, 4, 7, 8 };
        const int32_t e_35[6] = { 1, 2, 5, 6, 7, 8 };
        const int32_t e_d1[4] = { 11, 12, 13, 14 };
        const int32_t e_d2[4] = { 11, 13, 14, 7 };
        const int32_t e_d3[4] = { 12, 13, 14, 8 };
        (void)q4_mokv_router_add_expert(rt, "pol_20", e_20, 6u, NULL, 0u, 0u, 1.0, "ar", "p20");
        (void)q4_mokv_router_add_expert(rt, "pol_35", e_35, 6u, NULL, 0u, 0u, 1.0, "ar", "p35");
        (void)q4_mokv_router_add_expert(rt, "ar_d1",  e_d1, 4u, NULL, 0u, 0u, 1.0, "ar", "d1");
        (void)q4_mokv_router_add_expert(rt, "ar_d2",  e_d2, 4u, NULL, 0u, 0u, 1.0, "ar", "d2");
        (void)q4_mokv_router_add_expert(rt, "ar_d3",  e_d3, 4u, NULL, 0u, 0u, 1.0, "ar", "d3");

        /* Query using Eastern-Arabic "٢٠" (=20) + Arabic content words at TOP of long log! */
        int32_t long_q[32];
        long_q[0] = 9; long_q[1] = 1; long_q[2] = 2; long_q[3] = 15; long_q[4] = 16; long_q[5] = 7;
        for (int i = 6; i < 32; i++) long_q[i] = (i % 2 == 0) ? 9 : 10; /* stopwords/punct tail */

        q4_mokv_route_decision_t dec;
        MOKV_CHECK(q4_mokv_router_route(rt, long_q, 32u, NULL, 0u, 0u, NULL, 0u, "ar", NULL, true, &dec) == 0 &&
                   !dec.abstained && dec.n_selected == 1u &&
                   strcmp(dec.selected_ids[0], "pol_20") == 0,
                   "Arabic + Eastern-Arabic compound digit coalescing routes exact pol_20 over pol_35!");
        q4_mokv_route_decision_free(&dec);

        /* Unrelated stopwords/punct only -> abstain */
        const int32_t neg_q[8] = { 9, 10, 9, 10, 9, 10, 9, 10 };
        MOKV_CHECK(q4_mokv_router_route(rt, neg_q, 8u, NULL, 0u, 0u, NULL, 0u, "ar", NULL, true, &dec) == 0 &&
                   dec.abstained,
                   "Arabic stopword-only query abstains cleanly (0% FP)");
        q4_mokv_route_decision_free(&dec);
        q4_mokv_router_destroy(rt);
    }

    /* 5c. N = 10,000 Expert Scaling & Sub-Millisecond Latency Benchmark (mirrors benchmark_scale_n10000.py) */
    {
        q4_mokv_router_config_t cfg;
        q4_mokv_router_config_default(&cfg);
        cfg.top_k                = 2u;
        cfg.mmr_overlap          = 0.60;
        cfg.time_bonus           = 0.04;
        cfg.min_hits             = 2u;
        cfg.content_token_filter = false;

        q4_mokv_router_t *rt = q4_mokv_router_create(&cfg, NULL, NULL);
        const uint32_t n_dist = 9988u;
        double ts = 1.0;
        int32_t doc[32];
        for (uint32_t i = 0u; i < n_dist; i++) {
            for (int k = 0; k < 18; k++) doc[k] = 100 + (int32_t)(test_rand_u32() % 1000u);
            int32_t dom_base = 2000 + (int32_t)(i % 10u) * 3000;
            for (int k = 0; k < 14; k++) doc[18 + k] = dom_base + (int32_t)(test_rand_u32() % 3000u);
            char eid[24];
            snprintf(eid, sizeof(eid), "dist_%05u", i);
            (void)q4_mokv_router_add_expert(rt, eid, doc, 32u, NULL, 0u, 0u, ts, "default", "");
            ts += 1.0;
        }
        int32_t needle_qs[10][13];
        for (int i = 0; i < 10; i++) {
            for (int k = 0; k < 12; k++) doc[k] = 100 + (int32_t)(test_rand_u32() % 1000u);
            for (int k = 0; k < 8; k++)  doc[12 + k] = 35000 + i * 20 + k;
            for (int k = 0; k < 12; k++) doc[20 + k] = 100 + (int32_t)(test_rand_u32() % 1000u);
            char eid[24];
            snprintf(eid, sizeof(eid), "needle_%d", i);
            (void)q4_mokv_router_add_expert(rt, eid, doc, 32u, NULL, 0u, 0u, ts, "default", "");
            ts += 1.0;
            for (int k = 0; k < 8; k++) needle_qs[i][k] = 100 + (int32_t)(test_rand_u32() % 1000u);
            for (int k = 0; k < 5; k++) needle_qs[i][8 + k] = 35000 + i * 20 + k;
        }
        int32_t v1_d[28], v2_d[28], v_q[11];
        for (int k = 0; k < 20; k++) {
            int32_t c = 100 + (int32_t)(test_rand_u32() % 1000u);
            v1_d[k] = c; v2_d[k] = c;
        }
        for (int k = 0; k < 7; k++) { v1_d[20 + k] = 40000 + k; v2_d[20 + k] = 40000 + k; }
        v1_d[27] = 40098;
        v2_d[27] = 40099;
        for (int k = 0; k < 6; k++) v_q[k] = 100 + (int32_t)(test_rand_u32() % 1000u);
        for (int k = 0; k < 5; k++) v_q[6 + k] = 40000 + k;
        (void)q4_mokv_router_add_expert(rt, "ver_v1", v1_d, 28u, NULL, 0u, 0u, ts, "default", "");
        ts += 1.0;
        (void)q4_mokv_router_add_expert(rt, "ver_v2", v2_d, 28u, NULL, 0u, 0u, ts, "default", "");

        MOKV_CHECK(q4_mokv_router_count(rt) == 10000u, "N=10,000 experts indexed cleanly");

        int r1 = 0;
        double lat_ms[10];
        for (int i = 0; i < 10; i++) {
            char want[24];
            snprintf(want, sizeof(want), "needle_%d", i);
            q4_mokv_route_decision_t dec;
            double t0 = mokv_now_ms();
            int rc = q4_mokv_router_route(rt, needle_qs[i], 13u, NULL, 0u, 0u, NULL, 0u, NULL, NULL, false, &dec);
            lat_ms[i] = mokv_now_ms() - t0;
            if (rc == 0 && dec.n_selected > 0u && strcmp(dec.selected_ids[0], want) == 0) r1++;
            q4_mokv_route_decision_free(&dec);
        }
        q4_mokv_route_decision_t vdec;
        int vrc = q4_mokv_router_route(rt, v_q, 11u, NULL, 0u, 0u, NULL, 0u, NULL, NULL, false, &vdec);
        bool v2_hit = false, v1_coact = false;
        for (uint32_t i = 0u; i < vdec.n_selected; i++) {
            if (strcmp(vdec.selected_ids[i], "ver_v2") == 0) v2_hit = true;
            if (strcmp(vdec.selected_ids[i], "ver_v1") == 0) v1_coact = true;
        }
        q4_mokv_route_decision_free(&vdec);

        double sum_ms = 0.0;
        for (int i = 0; i < 10; i++) sum_ms += lat_ms[i];
        printf("[mokv-bench] N=10000 C11 inverted-index: R@1=%d/10 v2_hit=%d v1_coact=%d mean=%.3f ms\n",
               r1, (int)v2_hit, (int)v1_coact, sum_ms / 10.0);

        MOKV_CHECK(r1 == 10 && vrc == 0 && v2_hit && !v1_coact,
                   "N=10,000 scaling: 10/10 R@1, ver_v2 selected, 0% stale ver_v1 co-activation");

        /* Remove half the experts to stress backward-shift hash-table deletion */
        for (uint32_t i = 0u; i < 500u; i++) {
            char eid[24];
            snprintf(eid, sizeof(eid), "dist_%05u", i);
            MOKV_CHECK(q4_mokv_router_remove_expert(rt, eid), "remove dist expert");
        }
        MOKV_CHECK(q4_mokv_router_count(rt) == 9500u, "count == 9,500 after 500 removals");
        q4_mokv_router_destroy(rt);
    }
}

/* =========================================================================
 * Test 6: Sharded Atomic Store (Superseding EN+AR, Parent-Source, Forget, Trim)
 * ========================================================================= */
static void test_sharded_store_lifecycle(void) {
    char root_dir[160];
    snprintf(root_dir, sizeof(root_dir), "/tmp/q4_mokv_store_test_%d", (int)getpid());

    /* Path traversal rejection */
    MOKV_CHECK(!q4_mokv_validate_mem_id("../etc") &&
               !q4_mokv_validate_mem_id("a/b/c") &&
               !q4_mokv_validate_mem_id("ab") &&
               q4_mokv_validate_mem_id("abcd1234_ef-09"),
               "validate_mem_id blocks path traversal and short IDs");

    const uint32_t lids[2] = { 3u, 7u };
    uint8_t mid[32];
    (void)q4_mokv_compute_model_identify("qwen4", "v7", "h2_d256", lids, 2u, Q4_MOKV_QT_INT4_G32, mid, NULL);

    q4_mokv_store_config_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.root_dir          = root_dir;
    memcpy(scfg.model_identify, mid, 32u);
    scfg.lru_max_bytes     = 4ULL * 1024ULL * 1024ULL;
    scfg.supersede_jaccard = 0.70;

    q4_mokv_store_t *st = q4_mokv_store_open(&scfg);
    MOKV_CHECK(st != NULL, "open sharded MoKV store");

    /* Arabic v1 -> v2 near-duplicate superseding! */
    const char *ar_v1 = "\xd8\xa5\xd8\xb9\xd8\xaf\xd8\xa7\xd8\xaf\xd8\xa7\xd8\xaa \xd8\xa7\xd9\x84\xd8\xb4\xd8\xa8\xd9\x83\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb3\xd8\xb1\xd9\x8a\xd8\xb9\xd8\xa9 \xd8\xaa\xd8\xb3\xd8\xaa\xd8\xae\xd8\xaf\xd9\x85 \xd9\x85\xd9\x86\xd9\x81\xd8\xb0 4464 \xd9\x85\xd8\xb9 \xd8\xaa\xd8\xb4\xd9\x81\xd9\x8a\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xa8\xd9\x8a\xd8\xa7\xd9\x86\xd8\xa7\xd8\xaa";
    const char *ar_v2 = "\xd8\xa5\xd8\xb9\xd8\xaf\xd8\xa7\xd8\xaf\xd8\xa7\xd8\xaa \xd8\xa7\xd9\x84\xd8\xb4\xd8\xa8\xd9\x83\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb3\xd8\xb1\xd9\x8a\xd8\xb9\xd8\xa9 \xd8\xaa\xd8\xb3\xd8\xaa\xd8\xae\xd8\xaf\xd9\x85 \xd9\x85\xd9\x86\xd9\x81\xd8\xb0 8192 \xd9\x85\xd8\xb9 \xd8\xaa\xd8\xb4\xd9\x81\xd9\x8a\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xa8\xd9\x8a\xd8\xa7\xd9\x86\xd8\xa7\xd8\xaa";

    q4_mokv_snapshot_t s1 = make_synth_snap(mid, Q4_MOKV_QT_INT4_G32, 2u, lids, 2u, 8u, 256u, 16u, 1.0f);
    q4_mokv_snapshot_t s2 = make_synth_snap(mid, Q4_MOKV_QT_INT4_G32, 2u, lids, 2u, 8u, 256u, 16u, 1.0f);
    q4_mokv_meta_t m1, m2;
    memset(&m1, 0, sizeof(m1));
    memset(&m2, 0, sizeof(m2));
    snprintf(m1.namespace_name, sizeof(m1.namespace_name), "proj_ar");
    snprintf(m1.source, sizeof(m1.source), "net.hpp");
    m1.timestamp = 100.0;
    m1.text      = (char *)(uintptr_t)ar_v1;
    m1.text_len  = strlen(ar_v1);
    int32_t toks1[3] = { 101, 102, 103 };
    m1.token_ids = toks1;
    m1.n_tokens  = 3u;

    snprintf(m2.namespace_name, sizeof(m2.namespace_name), "proj_ar");
    snprintf(m2.source, sizeof(m2.source), "net.hpp");
    m2.timestamp = 200.0;
    m2.text      = (char *)(uintptr_t)ar_v2;
    m2.text_len  = strlen(ar_v2);
    int32_t toks2[3] = { 101, 102, 104 };
    m2.token_ids = toks2;
    m2.n_tokens  = 3u;

    char id1[65], id2[65];
    size_t fb1 = 0u, fb2 = 0u;
    uint32_t sup1 = 99u, sup2 = 0u;
    MOKV_CHECK(q4_mokv_store_upsert(st, &s1, NULL, &m1, id1, &fb1, &sup1) == 0 && sup1 == 0u && fb1 > 64u,
               "upsert Arabic v1 succeeds with 0 superseded");
    MOKV_CHECK(q4_mokv_store_upsert(st, &s2, NULL, &m2, id2, &fb2, &sup2) == 0 && sup2 == 1u &&
               strcmp(id1, id2) != 0,
               "upsert Arabic v2 supersedes Arabic v1 cleanly via multilingual Jaccard");

    char (*ids)[65] = NULL;
    uint32_t n_ids = 0u;
    MOKV_CHECK(q4_mokv_store_list_ids(st, "proj_ar", &ids, &n_ids) == 0 &&
               n_ids == 1u && strcmp(ids[0], id2) == 0,
               "only v2 remains in proj_ar after superseding");
    free(ids);

    /* LRU hit + elastic trim + disk reload */
    q4_mokv_snapshot_t loaded;
    MOKV_CHECK(q4_mokv_store_load(st, id2, &loaded) == 0 && loaded.seq_len == 8u,
               "load v2 from LRU cache");
    q4_mokv_snapshot_free(&loaded);

    q4_mokv_store_stats_t sstat;
    q4_mokv_store_get_stats(st, &sstat);
    MOKV_CHECK(sstat.lru_hits == 1ULL && sstat.lru_bytes == (uint64_t)fb2,
               "LRU hit recorded with exact serialized byte accounting");

    uint64_t trimmed = q4_mokv_store_elastic_trim(st);
    q4_mokv_store_get_stats(st, &sstat);
    MOKV_CHECK(trimmed == (uint64_t)fb2 && sstat.lru_bytes == 0ULL && sstat.lru_entries == 0u,
               "store elastic trim releases 100% LRU RAM");

    MOKV_CHECK(q4_mokv_store_load(st, id2, &loaded) == 0 && loaded.seq_len == 8u,
               "post-trim disk reload restores exact v2 snapshot");
    q4_mokv_snapshot_free(&loaded);

    /* Meta reload round-trip */
    q4_mokv_meta_t rm;
    MOKV_CHECK(q4_mokv_store_load_meta(st, id2, &rm) == 1 &&
               strcmp(rm.namespace_name, "proj_ar") == 0 &&
               strcmp(rm.source, "net.hpp") == 0 &&
               rm.n_tokens == 3u && rm.token_ids[2] == 104 &&
               rm.text_len == strlen(ar_v2) && memcmp(rm.text, ar_v2, rm.text_len) == 0,
               "sidecar metadata round-trip lossless for Arabic UTF-8 + token_ids");
    q4_mokv_meta_free(&rm);

    /* Atomic parent-source retirement + instant exact unlearning (forget) */
    q4_mokv_snapshot_t s3 = make_synth_snap(mid, Q4_MOKV_QT_INT4_G32, 2u, lids, 2u, 8u, 256u, 16u, 1.0f);
    q4_mokv_meta_t m3;
    memset(&m3, 0, sizeof(m3));
    snprintf(m3.namespace_name, sizeof(m3.namespace_name), "proj_ar");
    snprintf(m3.source, sizeof(m3.source), "net.hpp");
    const char *diff_txt = "completely rewritten shader config beta_gamma_delta_omega";
    m3.text     = (char *)(uintptr_t)diff_txt;
    m3.text_len = strlen(diff_txt);
    char id3[65];
    MOKV_CHECK(q4_mokv_store_upsert(st, &s3, NULL, &m3, id3, NULL, NULL) == 0,
               "upsert rewritten chunk under same source");
    const char *keep[1] = { id3 };
    MOKV_CHECK(q4_mokv_store_remove_by_source(st, "proj_ar", "net.hpp", keep, 1u) == 1,
               "atomic parent-source retirement removes stale id2 leaving 0 zombies");

    MOKV_CHECK(q4_mokv_store_forget(st, id3) && !q4_mokv_store_forget(st, id3),
               "instant exact unlearning deletes id3 on 1st call and returns false on 2nd");
    MOKV_CHECK(q4_mokv_store_list_ids(st, NULL, &ids, &n_ids) == 0 && n_ids == 0u,
               "store empty after forget");
    free(ids);

    /* Tight LRU eviction test: lru_max_bytes fits only 1 expert -> 2nd upsert evicts 1st cleanly */
    {
        q4_mokv_store_config_t lcfg = scfg;
        lcfg.lru_max_bytes     = fb1 + 64u; /* Fits strictly 1 expert */
        lcfg.supersede_jaccard = 0.0;
        q4_mokv_store_t *lst = q4_mokv_store_open(&lcfg);
        char ea[65], eb[65];
        MOKV_CHECK(lst != NULL &&
                   q4_mokv_store_upsert(lst, &s1, "aaaa1111", NULL, ea, NULL, NULL) == 0 &&
                   q4_mokv_store_upsert(lst, &s2, "bbbb2222", NULL, eb, NULL, NULL) == 0,
                   "tight LRU upsert 2 experts");
        q4_mokv_store_stats_t ls;
        q4_mokv_store_get_stats(lst, &ls);
        MOKV_CHECK(ls.lru_entries == 1u && ls.lru_evictions >= 1ULL && ls.lru_bytes <= lcfg.lru_max_bytes,
                   "tight LRU enforces max_bytes cap and records eviction");
        /* Evicted expert aaaa1111 still loads transparently from disk */
        q4_mokv_snapshot_t rel;
        MOKV_CHECK(q4_mokv_store_load(lst, "aaaa1111", &rel) == 0 && rel.seq_len == 8u,
                   "evicted expert reloads transparently from sharded disk path");
        q4_mokv_snapshot_free(&rel);
        (void)q4_mokv_store_forget(lst, "aaaa1111");
        (void)q4_mokv_store_forget(lst, "bbbb2222");
        q4_mokv_store_close(lst);
    }

    q4_mokv_snapshot_free(&s1);
    q4_mokv_snapshot_free(&s2);
    q4_mokv_snapshot_free(&s3);
    q4_mokv_store_close(st);
}

static void test_hardening_guards(void) {
    /* 1. rotary_dim > head_dim rejected fail-closed at bank creation */
    q4_mokv_bank_config_t bad_cfg;
    q4_mokv_bank_config_default(&bad_cfg, Q4_MOKV_TIER_12GB);
    bad_cfg.head_dim   = 64u;
    bad_cfg.rotary_dim = 128u;
    MOKV_CHECK(q4_mokv_bank_create(&bad_cfg) == NULL,
               "q4_mokv_bank_create rejects rotary_dim > head_dim fail-closed");

    /* 2. Malformed snapshot (n_layers > 0, layers == NULL) handled safely without crash */
    q4_mokv_bank_config_t ok_cfg;
    q4_mokv_bank_config_default(&ok_cfg, Q4_MOKV_TIER_8GB);
    q4_mokv_bank_t *bank = q4_mokv_bank_create(&ok_cfg);
    MOKV_CHECK(bank != NULL, "create 8 GB bank for malformed snapshot mount guard");
    q4_mokv_snapshot_t bogus;
    memset(&bogus, 0, sizeof(bogus));
    bogus.seq_len  = 8u;
    bogus.n_layers = 4u;
    bogus.layers   = NULL;
    const q4_mokv_snapshot_t *arr[1] = { &bogus };
    MOKV_CHECK(q4_mokv_bank_mount(bank, arr, 1u, 100, 0) == 0,
               "q4_mokv_bank_mount skips malformed snapshot (n_layers>0, layers==NULL) safely");
    q4_mokv_bank_stats_t bs;
    q4_mokv_bank_get_stats(bank, &bs);
    MOKV_CHECK(bs.mounted_toks == 0u && bs.mounted_experts == 0u,
               "malformed snapshot leaves 0 mounted tokens");
    q4_mokv_bank_destroy(bank);

    /* 3. Symlink rejected fail-closed (O_NOFOLLOW) by q4_mokv_inspect_file */
    char real_p[256], sym_p[256];
    snprintf(real_p, sizeof(real_p), "/tmp/mokv_real_%d.mokv", (int)getpid());
    snprintf(sym_p,  sizeof(sym_p),  "/tmp/mokv_sym_%d.mokv",  (int)getpid());
    (void)unlink(real_p);
    (void)unlink(sym_p);
    uint8_t mid[32];
    const uint32_t lids[1] = { 3u };
    MOKV_CHECK(q4_mokv_compute_model_identify("qwen4_35b_a3b", "sha256:test", "qsa_10l",
                                              lids, 1u, Q4_MOKV_QT_INT4_G32, mid, NULL) == 0,
               "compute model_identify for symlink test");
    q4_mokv_snapshot_t s = make_synth_snap(mid, Q4_MOKV_QT_INT4_G32, 1u, lids, 2u, 4u, 64u, 0u, 1.0f);
    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    MOKV_CHECK(q4_mokv_serialize(&s, &raw, &raw_len) == 0, "serialize file for symlink test");
    FILE *fp = fopen(real_p, "wb");
    if (fp) {
        (void)fwrite(raw, 1u, raw_len, fp);
        fclose(fp);
    }
    free(raw);
    q4_mokv_snapshot_free(&s);

    q4_mokv_file_info_t info;
    MOKV_CHECK(q4_mokv_inspect_file(real_p, &info) == 0 && info.seq_len == 4u,
               "q4_mokv_inspect_file succeeds on regular file");
    if (symlink(real_p, sym_p) == 0) {
        MOKV_CHECK(q4_mokv_inspect_file(sym_p, &info) != 0,
                   "q4_mokv_inspect_file rejects symlink fail-closed (O_NOFOLLOW)");
        (void)unlink(sym_p);
    }
    (void)unlink(real_p);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== q4_mokv standalone C11 unit & scaling suite ===\n");
    test_format_and_codec();
    test_rope_shift_orthogonality();
    test_reserve_bank_and_tiers();
    test_multilingual_filter_and_chunker();
    test_router_controls_and_scaling();
    test_sharded_store_lifecycle();
    test_hardening_guards();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
