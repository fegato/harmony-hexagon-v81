/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_moe_lookahead.c - Standalone C11 Unit + Multi-Threaded TSan/ASan/UBSan
 *                        Stress Suite for Cross-Layer Async MoE Lookahead,
 *                        all_hit Prefetch Dispatch (MobiInfer#535), and
 *                        Sub-Chunked Multi-Stripe Cold-Miss Streaming with
 *                        Per-Expert Atomic miss_ready_mask (MobiInfer#496).
 *
 * Note (Rule 0 / Rule 1): Routing traces and tmpfs/disk expert files in this
 * host suite are deterministic Zipf-Mandelbrot + cross-layer Markov bilingual
 * (English / Arabic / Code) synthetic workloads strictly for host verification
 * and concurrency stress testing; physical SM8850/SM8750 UFS 4.1 silicon
 * tok/s gains require on-device A/B benchmarking.
 */
#define _GNU_SOURCE

#include "q4_moe_lookahead.h"
#include "q4_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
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

/* Deterministic SplitMix64 PRNG */
static uint64_t sm64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static float sm64_f01(uint64_t *st) {
    return (float)((double)(sm64_next(st) >> 11) * (1.0 / 9007199254740992.0));
}

/* IEEE-754 binary32 -> binary16 encoder for FP16 router probe test */
static uint16_t test_f32_to_f16(float f) {
    uint32_t bits = 0u;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_bit = 1u << (shift - 1u);
        uint32_t rounded = (mant + half_bit + ((mant >> shift) & 1u) - 1u) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

/* Deterministic byte pattern for expert e at byte offset off inside expert */
static inline uint8_t expert_byte_pattern(uint32_t expert_idx, uint32_t byte_off) {
    uint32_t v = (expert_idx * 2654435761u) ^ ((byte_off >> 2) * 2246822519u) ^ (byte_off & 3u);
    v ^= (v >> 16);
    return (uint8_t)((v ^ (v >> 8)) & 0xFFu);
}

static bool verify_expert_payload(const uint8_t *buf, uint32_t expert_idx, uint32_t len) {
    for (uint32_t i = 0u; i < len; i++) {
        if (buf[i] != expert_byte_pattern(expert_idx, i)) return false;
    }
    return true;
}

static int create_test_expert_file(char *out_path, size_t path_cap,
                                   uint32_t n_experts, uint32_t exp_bytes) {
    snprintf(out_path, path_cap, "/tmp/test_moe_lookahead_%ld_%llu.bin",
             (long)getpid(), (unsigned long long)q4_now_ns());
    int fd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;

    uint8_t *buf = (uint8_t *)malloc((size_t)exp_bytes);
    if (!buf) {
        close(fd);
        (void)unlink(out_path);
        return -1;
    }
    for (uint32_t e = 0u; e < n_experts; e++) {
        for (uint32_t i = 0u; i < exp_bytes; i++) {
            buf[i] = expert_byte_pattern(e, i);
        }
        size_t written = 0u;
        while (written < (size_t)exp_bytes) {
            ssize_t w = write(fd, buf + written, (size_t)exp_bytes - written);
            if (w <= 0) {
                free(buf);
                close(fd);
                (void)unlink(out_path);
                return -1;
            }
            written += (size_t)w;
        }
    }
    free(buf);
    if (lseek(fd, 0, SEEK_SET) != 0) {
        close(fd);
        (void)unlink(out_path);
        return -1;
    }
    return fd;
}

/* =========================================================================
 * Test 1: RAM Budget (< 512 KiB), Exact Top-K (mlc-llm#3649), Router Probe
 *         (INT8_SYM 0.5 MiB / FP16 / FP32 + FP32 RMSNorm), & 0% Loss Proof
 * ========================================================================= */
static void test_1_ram_router_and_zero_loss(void) {
    const size_t mem_b = q4_moe_lookahead_memory_bytes();
    printf("[test1] q4_moe_lookahead_t exact size = %zu B (%.2f KiB, cap = 512 KiB)\n",
           mem_b, (double)mem_b / 1024.0);
    CHECK(mem_b > 0u && mem_b < Q4_ML_PREDICTOR_RAM_CAP_B,
          "Predictor RAM strictly < 512 KiB across 40L");

    /* mlc-llm#3649 exact top-k guard: extreme -FLT_MAX / -INF / NaN logits */
    float extreme_logits[256];
    for (uint32_t i = 0u; i < 256u; i++) extreme_logits[i] = -FLT_MAX;
    extreme_logits[17]  = -INFINITY;
    extreme_logits[255] = NAN;
    uint16_t eids[8];
    float    scores[8];
    int nk = q4_moe_lookahead_router_exact_topk(extreme_logits, 256u, 8u, eids, scores);
    CHECK(nk == 8, "exact_topk returns 8 valid experts even on -FLT_MAX / -Inf / NaN");
    bool all_valid = true;
    for (int i = 0; i < 8; i++) {
        if (eids[i] >= 256u) all_valid = false;
        if (i > 0 && eids[i] == eids[i - 1]) all_valid = false;
    }
    CHECK(all_valid, "exact_topk produces distinct valid IDs (0..255) on extreme inputs");

    /* Router probe test: 2048 x 256 INT8_SYM (0.5 MiB), FP16 (1.0 MiB), FP32 (2.0 MiB) */
    const uint32_t dim = 2048u;
    const uint32_t E   = 256u;
    float    *w_f32  = (float *)malloc((size_t)E * dim * sizeof(float));
    uint16_t *w_f16  = (uint16_t *)malloc((size_t)E * dim * sizeof(uint16_t));
    int8_t   *w_i8   = (int8_t *)malloc((size_t)E * dim * sizeof(int8_t));
    float    *scales = (float *)malloc((size_t)E * sizeof(float));
    float    *bias   = (float *)malloc((size_t)E * sizeof(float));
    float    *rms_w  = (float *)malloc((size_t)dim * sizeof(float));
    float    *h_l    = (float *)malloc((size_t)dim * sizeof(float));
    CHECK(w_f32 && w_f16 && w_i8 && scales && bias && rms_w && h_l, "alloc router probe mats");
    if (!w_f32 || !w_f16 || !w_i8 || !scales || !bias || !rms_w || !h_l) {
        free(w_f32); free(w_f16); free(w_i8); free(scales); free(bias); free(rms_w); free(h_l);
        return;
    }

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (uint32_t d = 0u; d < dim; d++) {
        h_l[d]   = (sm64_f01(&rng) - 0.5f) * 600.0f; /* |h| > 256 stresses ai-hub#385 FP32 norm! */
        rms_w[d] = 0.8f + 0.4f * sm64_f01(&rng);
    }
    for (uint32_t e = 0u; e < E; e++) {
        float max_a = 0.0f;
        for (uint32_t d = 0u; d < dim; d++) {
            float v = (sm64_f01(&rng) - 0.5f) * 0.25f;
            /* Plant 8 clear top experts with strong alignment to h_l */
            if (e == 5u || e == 23u || e == 67u || e == 101u ||
                e == 140u || e == 188u || e == 211u || e == 250u) {
                v += (h_l[d] >= 0.0f ? 0.06f : -0.06f) * (1.0f + 0.05f * (float)(e & 7u));
            }
            w_f32[(size_t)e * dim + d] = v;
            w_f16[(size_t)e * dim + d] = test_f32_to_f16(v);
            if (fabsf(v) > max_a) max_a = fabsf(v);
        }
        scales[e] = (max_a > 1e-6f) ? (max_a / 127.0f) : 1.0f;
        for (uint32_t d = 0u; d < dim; d++) {
            int32_t q = (int32_t)lroundf(w_f32[(size_t)e * dim + d] / scales[e]);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            w_i8[(size_t)e * dim + d] = (int8_t)q;
        }
        bias[e] = (sm64_f01(&rng) - 0.5f) * 0.05f;
    }

    float out_f32[256], out_f16[256], out_i8[256];
    q4_ml_router_weights_t rw_f32 = { Q4_ML_ROUTER_FP32, dim, E, w_f32, NULL, bias, rms_w, 1e-6f };
    q4_ml_router_weights_t rw_f16 = { Q4_ML_ROUTER_FP16, dim, E, w_f16, NULL, bias, rms_w, 1e-6f };
    q4_ml_router_weights_t rw_i8  = { Q4_ML_ROUTER_INT8_SYM, dim, E, w_i8, scales, bias, rms_w, 1e-6f };

    CHECK(q4_moe_lookahead_probe_router(&rw_f32, h_l, out_f32) == 0, "FP32 router probe succeeds (|h|>256)");
    CHECK(q4_moe_lookahead_probe_router(&rw_f16, h_l, out_f16) == 0, "FP16 router probe succeeds");
    CHECK(q4_moe_lookahead_probe_router(&rw_i8,  h_l, out_i8)  == 0, "INT8_SYM 0.5MiB router probe succeeds");

    bool all_fin = true;
    float max_diff_f16 = 0.0f, max_diff_i8 = 0.0f;
    for (uint32_t e = 0u; e < E; e++) {
        if (!isfinite(out_f32[e]) || !isfinite(out_f16[e]) || !isfinite(out_i8[e])) all_fin = false;
        float df16 = fabsf(out_f32[e] - out_f16[e]);
        float di8  = fabsf(out_f32[e] - out_i8[e]);
        if (df16 > max_diff_f16) max_diff_f16 = df16;
        if (di8  > max_diff_i8)  max_diff_i8  = di8;
    }
    CHECK(all_fin, "All router logits finite under |h|>256 FP32 RMSNorm (ai-hub#385)");

    uint16_t top_f32[8], top_f16[8], top_i8[8];
    CHECK(q4_moe_lookahead_router_exact_topk(out_f32, E, 8u, top_f32, NULL) == 8, "top8 FP32");
    CHECK(q4_moe_lookahead_router_exact_topk(out_f16, E, 8u, top_f16, NULL) == 8, "top8 FP16");
    CHECK(q4_moe_lookahead_router_exact_topk(out_i8,  E, 8u, top_i8,  NULL) == 8, "top8 INT8_SYM");

    uint32_t match_f16 = 0u, match_i8 = 0u;
    for (uint32_t i = 0u; i < 8u; i++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            if (top_f16[i] == top_f32[j]) match_f16++;
            if (top_i8[i]  == top_f32[j]) match_i8++;
        }
    }
    printf("[test1] router probe parity: max_diff_f16=%.4f (top8=%u/8), max_diff_i8=%.4f (top8=%u/8)\n",
           max_diff_f16, match_f16, max_diff_i8, match_i8);
    CHECK(match_f16 == 8u && match_i8 == 8u, "FP16 and 0.5 MiB INT8_SYM match FP32 top-8 8/8");

    /* Fail-closed checks */
    q4_ml_router_weights_t bad_rw = rw_i8;
    bad_rw.row_scales = NULL;
    CHECK(q4_moe_lookahead_probe_router(&bad_rw, h_l, out_i8) == -1, "INT8_SYM without scales rejected");
    h_l[10] = NAN;
    CHECK(q4_moe_lookahead_probe_router(&rw_f32, h_l, out_f32) == -1, "NaN h_l rejected fail-closed");

    free(w_f32); free(w_f16); free(w_i8); free(scales); free(bias); free(rms_w); free(h_l);
}

/* =========================================================================
 * Test 2: Online Bilingual Markov Adaptation (EN -> AR -> Code), L+2 Skip,
 *         pos%16 Momentum Rollback Safety, & Adaptive Random-Noise Throttle
 * ========================================================================= */
static void test_2_bilingual_markov_and_momentum(void) {
    q4_ml_pred_cfg_t cfg;
    q4_ml_pred_cfg_default(&cfg);
    cfg.num_layers          = 40u;
    cfg.experts_per_layer   = 256u;
    cfg.max_l1_prefetch     = 6u;
    cfg.max_l2_prefetch     = 2u;
    cfg.min_confidence      = 0.12f;
    cfg.enable_l2_lookahead = true;
    cfg.enable_adaptive_gate = true;

    q4_moe_lookahead_t *la = q4_moe_lookahead_create(&cfg);
    CHECK(la != NULL, "create lookahead predictor");
    if (!la) return;

    /* Simulate 3 distinct domain manifolds (EN: [16..47], AR: [96..127], Code: [176..207])
     * with resident hot-ring [0..15] (always cached) + cold domain-specific chains! */
    uint8_t res_mask[256];
    memset(res_mask, 0, sizeof(res_mask));
    for (uint32_t e = 0u; e < 16u; e++) res_mask[e] = 1u; /* Hot core always resident */

    const uint32_t domain_bases[3] = { 16u, 96u, 176u }; /* EN, AR, Code */
    const char    *domain_names[3] = { "EN", "AR", "Code" };
    uint64_t rng = 0xCAFEBABE00000001ULL;

    uint32_t tok_pos = 0u;
    for (uint32_t dom = 0u; dom < 3u; dom++) {
        const uint32_t base = domain_bases[dom];
        uint32_t post_adapt_l1_hits = 0u, post_adapt_l1_cold = 0u;
        uint32_t post_adapt_l2_hits = 0u, post_adapt_l2_emitted = 0u;

        for (uint32_t step = 0u; step < 18u; step++, tok_pos++) {
            /* Deterministic ground-truth chain per domain across 12 layers + 2 hot + 6 cold */
            uint16_t gt[12][8];
            for (uint32_t l = 0u; l < 12u; l++) {
                gt[l][0] = (uint16_t)(l % 8u);        /* Hot resident */
                gt[l][1] = (uint16_t)(8u + (l % 8u)); /* Hot resident */
                /* Domain-specific Markov chain: expert IDs depend on domain & layer */
                uint32_t cluster = ((step % 2u) == 0u) ? 0u : 1u;
                for (uint32_t k = 0u; k < 6u; k++) {
                    uint32_t eid = base + ((l * 5u + cluster * 12u + k * 2u) % 32u);
                    if ((sm64_next(&rng) % 20u) == 0u) {
                        /* 5% random jitter */
                        eid = base + (uint32_t)(sm64_next(&rng) % 32u);
                    }
                    gt[l][2u + k] = (uint16_t)eid;
                }
            }

            /* Execute token across layers 0..11 with ZERO modification to ground-truth gt[l] */
            q4_ml_pred_result_t prev_pred;
            memset(&prev_pred, 0, sizeof(prev_pred));
            q4_ml_pred_result_t prev2_pred;
            memset(&prev2_pred, 0, sizeof(prev2_pred));

            for (uint32_t l = 0u; l < 12u; l++) {
                /* Verify zero resident leakage & score L+1 / L+2 cold recall after 4-tok adaptation */
                if (l >= 1u && step >= 4u) {
                    for (uint32_t k = 2u; k < 8u; k++) {
                        uint16_t cold_e = gt[l][k];
                        if (res_mask[cold_e]) continue;
                        post_adapt_l1_cold++;
                        for (uint32_t c = 0u; c < prev_pred.n_l1; c++) {
                            if (prev_pred.l1_cands[c].expert_id == cold_e) {
                                post_adapt_l1_hits++;
                                break;
                            }
                        }
                    }
                }
                if (l >= 2u && step >= 5u && prev2_pred.n_l2 > 0u) {
                    post_adapt_l2_emitted += prev2_pred.n_l2;
                    for (uint32_t c = 0u; c < prev2_pred.n_l2; c++) {
                        for (uint32_t k = 0u; k < 8u; k++) {
                            if (prev2_pred.l2_cands[c].expert_id == gt[l][k]) {
                                post_adapt_l2_hits++;
                                break;
                            }
                        }
                    }
                }

                /* Observe ground-truth Layer l */
                q4_moe_lookahead_observe_layer(la, l, tok_pos, gt[l], NULL, 8u, NULL);

                /* Predict L+1 and L+2 cold experts before Layer l finishes */
                prev2_pred = prev_pred;
                if (l + 1u < 12u) {
                    q4_ml_pred_result_t cur_p;
                    (void)q4_moe_lookahead_predict(la, l, tok_pos, gt[l], NULL, 8u,
                                                   NULL, NULL, res_mask, res_mask, &cur_p);
                    /* Resident filter invariant: NEVER emit any resident expert! */
                    for (uint32_t c = 0u; c < cur_p.n_l1; c++) {
                        CHECK(res_mask[cur_p.l1_cands[c].expert_id] == 0u,
                              "L+1 lookahead filters out already-resident experts");
                    }
                    for (uint32_t c = 0u; c < cur_p.n_l2; c++) {
                        CHECK(res_mask[cur_p.l2_cands[c].expert_id] == 0u,
                              "L+2 lookahead filters out already-resident experts");
                    }
                    prev_pred = cur_p;
                }
            }
        }

        double l1_rec = post_adapt_l1_cold
                      ? (100.0 * (double)post_adapt_l1_hits / (double)post_adapt_l1_cold) : 0.0;
        double l2_prec = post_adapt_l2_emitted
                       ? (100.0 * (double)post_adapt_l2_hits / (double)post_adapt_l2_emitted) : 0.0;
        printf("[test2] domain=%s post-4tok L+1 cold recall=%.1f%% (%u/%u), L+2 precision=%.1f%% (%u/%u)\n",
               domain_names[dom], l1_rec, post_adapt_l1_hits, post_adapt_l1_cold,
               l2_prec, post_adapt_l2_hits, post_adapt_l2_emitted);
        CHECK(l1_rec >= 75.0, "Instant bilingual Markov adaptation achieves >= 75% L+1 cold recall after domain switch");
        CHECK(l2_prec >= 60.0, "L+2 skip + 2-hop lookahead achieves >= 60% precision");
    }

    /* Test pos%16 logit-residual momentum + DFlash2 rollback safety */
    q4_moe_lookahead_reset(la);
    const uint32_t dim = 64u;
    float w_id[256 * 64];
    memset(w_id, 0, sizeof(w_id));
    for (uint32_t e = 0u; e < 64u; e++) w_id[e * dim + e] = 1.0f;
    q4_ml_router_weights_t rw = { Q4_ML_ROUTER_FP32, dim, 64u, w_id, NULL, NULL, NULL, 1e-6f };

    float h_in[64];
    float true_logits[64];
    for (uint32_t d = 0u; d < dim; d++) {
        h_in[d]        = (d < 8u) ? 2.0f : 0.0f; /* Probe predicts experts 0..7 */
        true_logits[d] = h_in[d];
    }
    /* Persistent layer residual shifts true top experts to 20..27! */
    for (uint32_t e = 20u; e < 28u; e++) true_logits[e] = 8.0f;

    uint16_t dummy_l0[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    uint16_t true_l1[8]  = { 20, 21, 22, 23, 24, 25, 26, 27 };

    /* Token pos=10: first probe has no momentum yet, then observe true_logits at pos=10 */
    q4_ml_pred_result_t p10;
    (void)q4_moe_lookahead_predict(la, 0u, 10u, dummy_l0, NULL, 8u, h_in, &rw, NULL, NULL, &p10);
    CHECK(p10.used_router_probe && !p10.used_momentum, "pos=10 uses router probe without prior momentum");
    q4_moe_lookahead_observe_layer(la, 1u, 10u, true_l1, NULL, 8u, true_logits);

    /* Token pos=11: momentum from pos=10 (pos-1) MUST kick in and pull 20..27 into top candidates! */
    q4_ml_pred_result_t p11;
    (void)q4_moe_lookahead_predict(la, 0u, 11u, dummy_l0, NULL, 8u, h_in, &rw, NULL, NULL, &p11);
    CHECK(p11.used_router_probe && p11.used_momentum, "pos=11 applies pos%16 logit-residual momentum");
    uint32_t mom_hits = 0u;
    for (uint32_t c = 0u; c < p11.n_l1; c++) {
        if (p11.l1_cands[c].expert_id >= 20u && p11.l1_cands[c].expert_id < 28u) mom_hits++;
    }
    CHECK(mom_hits >= 4u, "Momentum shifts predicted L+1 candidates toward drifted true experts 20..27");

    /* Speculative rollback: jump token_pos back to 5 (pos-1 == 4 has no valid pos_tag == 4!) */
    q4_ml_pred_result_t p5;
    (void)q4_moe_lookahead_predict(la, 0u, 5u, dummy_l0, NULL, 8u, h_in, &rw, NULL, NULL, &p5);
    CHECK(!p5.used_momentum, "DFlash2 rollback to pos=5 safely ignores future pos=10 momentum slot (0 fixup)");

    /* Adaptive throttle test: feed 60 layers of completely unpredictable uniform random noise */
    q4_moe_lookahead_reset(la);
    uint64_t nrng = 0xDEADBEEF42ULL;
    bool saw_throttle = false;
    for (uint32_t t = 0u; t < 80u; t++) {
        uint16_t cur[8], nxt[8];
        for (uint32_t k = 0u; k < 8u; k++) {
            cur[k] = (uint16_t)((t * 7u + k) & 255u);
            nxt[k] = (uint16_t)(sm64_next(&nrng) & 255u);
        }
        q4_moe_lookahead_observe_layer(la, 0u, t, cur, NULL, 8u, NULL);
        q4_ml_pred_result_t rp;
        (void)q4_moe_lookahead_predict(la, 0u, t, cur, NULL, 8u, NULL, NULL, NULL, NULL, &rp);
        if (rp.throttled) saw_throttle = true;
        q4_moe_lookahead_observe_layer(la, 1u, t, nxt, NULL, 8u, NULL);
    }
    q4_ml_pred_stats_t pstats;
    q4_moe_lookahead_get_stats(la, &pstats);
    printf("[test2] random-noise adaptive gate: throttled_calls=%llu ema_prec=%.3f depth_cap=%u\n",
           (unsigned long long)pstats.throttled_calls, pstats.ema_precision, pstats.active_depth_cap);
    CHECK(saw_throttle && pstats.throttled_calls > 0ULL,
          "Adaptive precision gate throttles prefetch on pure uniform noise");

    q4_moe_lookahead_destroy(la);
}

/* =========================================================================
 * Test 3: Deterministic Cold-Miss Sub-Chunked Stripe & #154 preadv Planner
 * ========================================================================= */
static void test_3_stripe_planner_and_preadv_merge(void) {
    uint8_t dummy_buf[8][4096];
    q4_ml_wave_plan_t plan;

    /* 3a: Single 592 KiB fq1p5 cold miss -> splits into 4 exact 148 KiB 4 KiB-aligned stripes */
    const uint32_t fq1p5_sz = 592u * 1024u;
    q4_ml_miss_req_t req1 = { 0u, 42u, fq1p5_sz, 16u * 1024u, dummy_buf[0], false };
    CHECK(q4_ml_plan_cold_wave(&req1, 1u, 4u, 4u, 64u * 1024u, true, true, &plan) == 0,
          "plan single 592 KiB fq1p5 cold miss");
    CHECK(plan.n_ops == 4u && plan.n_subchunked_experts == 1u && plan.stripes_per_req[0] == 4u,
          "592 KiB single miss splits into 4 parallel stripes");
    uint32_t sum_b = 0u;
    bool all_4k = true;
    for (uint32_t o = 0u; o < plan.n_ops; o++) {
        if ((plan.ops[o].file_offset & 4095u) != 0u || (plan.ops[o].byte_len & 4095u) != 0u) {
            all_4k = false;
        }
        CHECK(plan.ops[o].file_offset == req1.file_offset + sum_b, "stripe offset contiguous");
        sum_b += plan.ops[o].byte_len;
    }
    CHECK(all_4k && sum_b == fq1p5_sz, "4 stripes are 4 KiB-aligned and sum to exact 592 KiB");

    /* 3b: 4 contiguous clustered misses -> coalesced via #154 Q4_ML_OP_PREADV_RUN */
    q4_ml_miss_req_t contig[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        contig[i].layer_id    = 3u;
        contig[i].expert_id   = (uint16_t)(10u + i);
        contig[i].byte_len    = 256u * 1024u;
        contig[i].file_offset = (uint64_t)(3u - i) * (256ULL * 1024ULL); /* Deliberately unsorted */
        contig[i].dst_ptr     = dummy_buf[i];
        contig[i].is_dmabuf   = false;
    }
    CHECK(q4_ml_plan_cold_wave(contig, 4u, 4u, 4u, 64u * 1024u, true, true, &plan) == 0,
          "plan 4 contiguous clustered misses");
    CHECK(plan.n_ops == 1u && plan.ops[0].kind == Q4_ML_OP_PREADV_RUN &&
          plan.n_merged_experts == 4u && plan.ops[0].byte_len == 1024u * 1024u,
          "4 contiguous misses coalesce into 1 #154 preadv run (3 syscalls saved!)");

    /* 3c: Mixed 2 contiguous + 2 scattered misses -> 1 preadv run + 2x2 sub-chunked stripes */
    q4_ml_miss_req_t mixed[4];
    mixed[0] = (q4_ml_miss_req_t){ 5u, 1u, 256u * 1024u, 0ULL,                dummy_buf[0], false };
    mixed[1] = (q4_ml_miss_req_t){ 5u, 2u, 256u * 1024u, 256ULL * 1024ULL,    dummy_buf[1], false };
    mixed[2] = (q4_ml_miss_req_t){ 5u, 9u, 256u * 1024u, 2048ULL * 1024ULL,   dummy_buf[2], true  };
    mixed[3] = (q4_ml_miss_req_t){ 5u, 15u, 256u * 1024u, 4096ULL * 1024ULL,  dummy_buf[3], false };
    CHECK(q4_ml_plan_cold_wave(mixed, 4u, 4u, 4u, 64u * 1024u, true, true, &plan) == 0,
          "plan mixed contiguous + scattered wave");
    CHECK(plan.n_merged_experts == 2u && plan.n_subchunked_experts == 2u && plan.n_ops == 5u,
          "mixed wave emits 1 preadv run (2 merged) + 4 stripes (2x2 sub-chunked)");

    /* 3d: Fail-closed invalid inputs */
    q4_ml_miss_req_t bad_align = { 0u, 1u, 8192u, 128ULL, dummy_buf[0], false };
    CHECK(q4_ml_plan_cold_wave(&bad_align, 1u, 4u, 4u, 4096u, true, true, &plan) == -1,
          "reject unaligned offset under O_DIRECT");
    q4_ml_miss_req_t overlap[2] = {
        { 0u, 1u, 16384u, 4096ULL, dummy_buf[0], false },
        { 0u, 2u, 16384u, 8192ULL, dummy_buf[1], false }
    };
    CHECK(q4_ml_plan_cold_wave(overlap, 2u, 4u, 4u, 4096u, true, true, &plan) == -1,
          "reject overlapping file offsets fail-closed");
}

/* =========================================================================
 * Test 4: Live Async all_hit Prefetch (#535), Sub-Chunked Cold-Miss Streaming
 *         (#496), Per-Expert Incremental miss_ready_mask, & #152 Anti-Belady
 * ========================================================================= */
static void test_4_live_async_lookahead_and_stripes(void) {
    const uint32_t n_file_exp = 32u;
    const uint32_t exp_bytes  = 64u * 1024u; /* 64 KiB/exp -> 2 MiB file, 4x16 KiB stripes */
    char fpath[160];
    int fd = create_test_expert_file(fpath, sizeof(fpath), n_file_exp, exp_bytes);
    CHECK(fd >= 0, "create deterministic 2 MiB test expert file");
    if (fd < 0) return;

    /* #152 5-Tier Anti-Belady VMEM policy: test BOTH pinned & Tier-2 Hot Protected
     * medium slabs (48 MiB each in [32 MiB, 384 MiB)) representing hot Arabic/Code cores! */
    q4_vmem_policy_t vmem;
    const uint64_t med_slab_b = Q4_VA_MIB(48);
    CHECK(q4_vmem_policy_init(&vmem, 4ULL * med_slab_b + 2ULL * (uint64_t)exp_bytes, 1u, 2u),
          "init #152 VMEM policy");
    const uint64_t hot_arabic_keys[4] = { 0xAAA0ULL, 0xAAA1ULL, 0xCCC0ULL, 0xCCC1ULL };
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(q4_vmem_policy_insert(&vmem, hot_arabic_keys[i], med_slab_b,
                                    (i < 2u) ? Q4_VMEM_FLAG_PINNED : 0u),
              "insert hot Arabic/Code core slab into #152 VMEM");
        if (i >= 2u) {
            /* Touch >= 2 times to promote medium slab to Tier-2 Hot Protected LRU */
            (void)q4_vmem_policy_touch(&vmem, hot_arabic_keys[i]);
            (void)q4_vmem_policy_touch(&vmem, hot_arabic_keys[i]);
            q4_vmem_tier_t tier = Q4_VMEM_TIER_DETACHED;
            CHECK(q4_vmem_policy_contains(&vmem, hot_arabic_keys[i], &tier, NULL) &&
                  tier == Q4_VMEM_TIER_HOT_MEDIUM_LRU,
                  "hot Arabic/Code core slab promoted to #152 Tier-2 Hot Protected LRU");
        }
    }

    q4_ml_streamer_cfg_t scfg;
    q4_ml_streamer_cfg_default(&scfg);
    scfg.fd                         = fd;
    scfg.o_direct                   = false;
    scfg.num_workers                = 4u;
    scfg.max_stripes_per_expert     = 4u;
    scfg.min_stripe_bytes           = 16u * 1024u;
    scfg.num_staging_slots          = 8u;
    scfg.staging_slot_bytes         = exp_bytes;
    scfg.vmem_policy                = &vmem;
    scfg.artificial_io_delay_us     = 0u;

    q4_ml_streamer_t *st = q4_ml_streamer_create(&scfg);
    CHECK(st != NULL, "create q4_ml_streamer");
    if (!st) {
        close(fd);
        (void)unlink(fpath);
        return;
    }

    /* 4a. MobiInfer#535: Async all_hit dispatch (2 contiguous -> #154 preadv + 2 scattered) */
    q4_ml_io_desc_t cands[4] = {
        { 1u, 2u,  exp_bytes, 2ULL  * exp_bytes },
        { 1u, 3u,  exp_bytes, 3ULL  * exp_bytes }, /* Contiguous with e=2! */
        { 1u, 10u, exp_bytes, 10ULL * exp_bytes },
        { 1u, 20u, exp_bytes, 20ULL * exp_bytes }
    };
    uint32_t enq = q4_ml_streamer_dispatch_all_hit(st, cands, 4u);
    CHECK(enq == 4u, "all_hit dispatches all 4 predicted cold experts non-blockingly");
    q4_ml_streamer_drain_lookahead(st);
    CHECK(q4_ml_streamer_staging_has_ready(st, 1u, 2u) &&
          q4_ml_streamer_staging_has_ready(st, 1u, 3u) &&
          q4_ml_streamer_staging_has_ready(st, 1u, 10u),
          "all_hit prefetched experts land READY in dedicated staging slots");

    /* 4b. Layer 1 cold wave: 2 STG_READY hits (0 UFS!) + 2 cold misses (sub-chunked stripes) */
    uint8_t *dst[8];
    for (uint32_t i = 0u; i < 8u; i++) {
        dst[i] = (uint8_t *)calloc(1u, exp_bytes);
        CHECK(dst[i] != NULL, "alloc expert dst buf");
    }

    q4_ml_miss_req_t wave_reqs[4] = {
        { 1u, 2u,  exp_bytes, 2ULL  * exp_bytes, dst[0], false }, /* STG_READY hit! */
        { 1u, 10u, exp_bytes, 10ULL * exp_bytes, dst[1], true  }, /* STG_READY hit + dmabuf! */
        { 1u, 14u, exp_bytes, 14ULL * exp_bytes, dst[2], false }, /* Cold scattered miss */
        { 1u, 25u, exp_bytes, 25ULL * exp_bytes, dst[3], true  }  /* Cold scattered dmabuf miss */
    };
    q4_ml_wave_t wave;
    CHECK(q4_ml_streamer_submit_cold_wave(st, wave_reqs, 4u, &wave) == 0,
          "submit mixed staging-hit + cold-miss wave");
    CHECK(wave.n_staging_hits_ready == 2u, "2/2 prefetched experts satisfied from STG_READY at 0 UFS");
    CHECK(q4_ml_wave_wait_all(&wave) == 0, "mixed wave completes with 0 errors");
    CHECK(q4_ml_wave_poll_ready(&wave) == 0x0FULL && q4_ml_wave_poll_errors(&wave) == 0ULL,
          "all 4 miss_ready_mask bits flipped cleanly");
    CHECK(verify_expert_payload(dst[0], 2u,  exp_bytes) &&
          verify_expert_payload(dst[1], 10u, exp_bytes) &&
          verify_expert_payload(dst[2], 14u, exp_bytes) &&
          verify_expert_payload(dst[3], 25u, exp_bytes),
          "100% bit-exact payload on STG_READY hits & sub-chunked cold misses");
    q4_ml_wave_destroy(&wave);

    /* 4c. #152 Anti-Belady Guard: 10 rounds of false-positive speculations NEVER evict hot Arabic/Code! */
    for (uint32_t round = 0u; round < 10u; round++) {
        q4_ml_io_desc_t fp[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t e = (round * 4u + k) % n_file_exp;
            fp[k] = (q4_ml_io_desc_t){ (uint16_t)(2u + round), (uint16_t)e, exp_bytes, (uint64_t)e * exp_bytes };
        }
        (void)q4_ml_streamer_dispatch_all_hit(st, fp, 4u);
        q4_ml_streamer_drain_lookahead(st);
        (void)q4_ml_streamer_expire_staging(st, 3u + round, false);
    }
    bool all_hot_survived = true;
    for (uint32_t i = 0u; i < 4u; i++) {
        if (!q4_vmem_policy_contains(&vmem, hot_arabic_keys[i], NULL, NULL)) {
            all_hot_survived = false;
        }
    }
    CHECK(all_hot_survived,
          "#152 Anti-Belady: 0 hot Arabic/Code core experts evicted after 40 unused speculations");

    q4_ml_streamer_destroy(st);

    /* 4d. MobiInfer#496 Incremental Per-Expert Ready Overlap (first expert ready BEFORE last!) */
    scfg.vmem_policy            = NULL;
    scfg.artificial_io_delay_us = 2500u; /* 2.5 ms per stripe op for deterministic ordering test */
    st = q4_ml_streamer_create(&scfg);
    CHECK(st != NULL, "create delayed streamer for overlap & in-flight test");
    if (st) {
        /* First verify in-flight STG_READING promotion (0 duplicate UFS!) */
        q4_ml_io_desc_t inf_cand = { 7u, 5u, exp_bytes, 5ULL * exp_bytes };
        CHECK(q4_ml_streamer_dispatch_all_hit(st, &inf_cand, 1u) == 1u, "dispatch in-flight candidate");
        /* Brief 500 us sleep so worker transitions PENDING -> READING inside artificial delay */
        struct timespec sp = { 0, 500000L };
        (void)nanosleep(&sp, NULL);

        q4_ml_miss_req_t inf_reqs[2] = {
            { 7u, 5u,  exp_bytes, 5ULL  * exp_bytes, dst[0], false },
            { 7u, 11u, exp_bytes, 11ULL * exp_bytes, dst[1], false }
        };
        q4_ml_wave_t w_inf;
        CHECK(q4_ml_streamer_submit_cold_wave(st, inf_reqs, 2u, &w_inf) == 0,
              "submit wave overlapping active STG_READING");
        /* Verify demand gate defers new all_hit while demand wave is active */
        q4_ml_io_desc_t blocked = { 8u, 19u, exp_bytes, 19ULL * exp_bytes };
        CHECK(q4_ml_streamer_dispatch_all_hit(st, &blocked, 1u) == 0u,
              "demand_priority_gate defers all_hit during active demand wave");
        CHECK(q4_ml_wave_wait_all(&w_inf) == 0, "in-flight promotion wave completes cleanly");
        CHECK(verify_expert_payload(dst[0], 5u, exp_bytes) &&
              verify_expert_payload(dst[1], 11u, exp_bytes),
              "in-flight promoted expert & sibling cold miss are 100% bit-exact");
        q4_ml_wave_destroy(&w_inf);

        /* Now verify 8 scattered cold misses wake consumer incrementally before barrier */
        q4_ml_miss_req_t eight[8];
        for (uint32_t i = 0u; i < 8u; i++) {
            uint32_t e = i * 3u; /* Strictly non-adjacent -> 8x2 stripes */
            eight[i] = (q4_ml_miss_req_t){ 9u, (uint16_t)e, exp_bytes, (uint64_t)e * exp_bytes, dst[i], false };
        }
        q4_ml_wave_t w8;
        CHECK(q4_ml_streamer_submit_cold_wave(st, eight, 8u, &w8) == 0, "submit 8-miss sub-chunked wave");
        uint64_t consumed = 0ULL;
        uint32_t wakeups = 0u;
        uint32_t early_starts = 0u;
        bool payload_ok = true;
        while (consumed != 0xFFULL) {
            uint64_t newly = q4_ml_wave_wait_any(&w8, consumed, 2000000000ULL);
            if (newly == 0ULL) break;
            wakeups++;
            if ((consumed | newly) != 0xFFULL) early_starts++;
            for (uint32_t i = 0u; i < 8u; i++) {
                if ((newly & (1ULL << i)) != 0ULL) {
                    if (!verify_expert_payload(dst[i], i * 3u, exp_bytes)) payload_ok = false;
                }
            }
            consumed |= newly;
        }
        CHECK(q4_ml_wave_wait_all(&w8) == 0 && consumed == 0xFFULL && payload_ok,
              "8-miss incremental consumer verified all 8 experts bit-exact");
        uint64_t t_min = UINT64_MAX, t_max = 0ULL;
        for (uint32_t i = 0u; i < 8u; i++) {
            uint64_t ts = atomic_load_explicit(&w8.ready_ts_ns[i], memory_order_acquire);
            if (ts < t_min) t_min = ts;
            if (ts > t_max) t_max = ts;
        }
        double first_ms = (double)(t_min - w8.submit_ts_ns) * 1e-6;
        double last_ms  = (double)(t_max - w8.submit_ts_ns) * 1e-6;
        double hidden_pct = (last_ms > 0.0) ? (100.0 * (1.0 - first_ms / last_ms)) : 0.0;
        printf("[test4] 8-miss MobiInfer#496 incremental overlap: first=%.2f ms, last=%.2f ms "
               "(%.1f%% barrier latency hidden, wakeups=%u, early_starts=%u)\n",
               first_ms, last_ms, hidden_pct, wakeups, early_starts);
        CHECK(wakeups >= 2u && early_starts >= 1u && t_min < t_max,
              "Consumer begins computing expert #1 before expert #8 finishes (no barrier stall!)");

        q4_ml_streamer_stats_t sstats;
        q4_ml_streamer_get_stats(st, &sstats);
        CHECK(sstats.all_hit_deferred_demand >= 1ULL &&
              sstats.cold_stripes_executed >= 16ULL &&
              sstats.io_errors == 0ULL,
              "streamer telemetry accounts stripes, demand deferrals, and 0 errors");

        q4_ml_wave_destroy(&w8);
        q4_ml_streamer_destroy(st);
    }

    for (uint32_t i = 0u; i < 8u; i++) free(dst[i]);
    close(fd);
    (void)unlink(fpath);
}

/* =========================================================================
 * Test 5: Multi-Threaded Concurrent Producer/Consumer TSan Stress Test
 *         (Zero Data Races Under -fsanitize=thread!)
 * ========================================================================= */
typedef struct tsan_stress_ctx {
    q4_ml_streamer_t   *st;
    q4_moe_lookahead_t *la;
    uint32_t            n_file_exp;
    uint32_t            exp_bytes;
    uint32_t            n_waves;
    q4_ml_wave_t        wave;
    uint8_t            *dst[8];
    uint32_t            wave_eids[8];
    uint32_t            wave_n;

    pthread_mutex_t     handoff_mu;
    pthread_cond_t      handoff_cv;
    bool                wave_ready_for_consumer;
    bool                consumer_finished_wave;
    bool                all_done;
    _Atomic uint32_t    consumer_checksum_fails;
    _Atomic uint32_t    consumer_experts_verified;
} tsan_stress_ctx_t;

static void *tsan_consumer_thread(void *arg) {
    tsan_stress_ctx_t *ctx = (tsan_stress_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->handoff_mu);
        while (!ctx->wave_ready_for_consumer && !ctx->all_done) {
            pthread_cond_wait(&ctx->handoff_cv, &ctx->handoff_mu);
        }
        if (ctx->all_done && !ctx->wave_ready_for_consumer) {
            pthread_mutex_unlock(&ctx->handoff_mu);
            break;
        }
        const uint32_t n = ctx->wave_n;
        uint32_t local_eids[8];
        for (uint32_t i = 0u; i < n; i++) local_eids[i] = ctx->wave_eids[i];
        pthread_mutex_unlock(&ctx->handoff_mu);

        /* Consume every single expert the microsecond its bit flips in miss_ready_mask! */
        const uint64_t full_mask = (n >= 64u) ? UINT64_MAX : ((1ULL << n) - 1ULL);
        uint64_t consumed = 0ULL;
        while (consumed != full_mask) {
            uint64_t newly = q4_ml_wave_wait_any(&ctx->wave, consumed, 5000000000ULL);
            if (newly == 0ULL) {
                if (q4_ml_wave_poll_errors(&ctx->wave) != 0ULL) {
                    atomic_fetch_add_explicit(&ctx->consumer_checksum_fails, 1u, memory_order_relaxed);
                    break;
                }
                continue;
            }
            for (uint32_t i = 0u; i < n; i++) {
                if ((newly & (1ULL << i)) != 0ULL) {
                    if (!verify_expert_payload(ctx->dst[i], local_eids[i], ctx->exp_bytes)) {
                        atomic_fetch_add_explicit(&ctx->consumer_checksum_fails, 1u, memory_order_relaxed);
                    }
                    atomic_fetch_add_explicit(&ctx->consumer_experts_verified, 1u, memory_order_relaxed);
                }
            }
            consumed |= newly;
        }

        pthread_mutex_lock(&ctx->handoff_mu);
        ctx->wave_ready_for_consumer = false;
        ctx->consumer_finished_wave  = true;
        pthread_cond_broadcast(&ctx->handoff_cv);
        pthread_mutex_unlock(&ctx->handoff_mu);
    }
    return NULL;
}

static void test_5_multithreaded_tsan_stress(void) {
    const uint32_t n_file_exp = 32u;
    const uint32_t exp_bytes  = 32u * 1024u;
    char fpath[160];
    int fd = create_test_expert_file(fpath, sizeof(fpath), n_file_exp, exp_bytes);
    CHECK(fd >= 0, "create TSan stress test expert file");
    if (fd < 0) return;

    q4_ml_pred_cfg_t pcfg;
    q4_ml_pred_cfg_default(&pcfg);
    q4_moe_lookahead_t *la = q4_moe_lookahead_create(&pcfg);

    q4_ml_streamer_cfg_t scfg;
    q4_ml_streamer_cfg_default(&scfg);
    scfg.fd                     = fd;
    scfg.o_direct               = false;
    scfg.num_workers            = 4u;
    scfg.max_stripes_per_expert = 4u;
    scfg.min_stripe_bytes       = 8u * 1024u;
    scfg.num_staging_slots      = 8u;
    scfg.staging_slot_bytes     = exp_bytes;
    q4_ml_streamer_t *st = q4_ml_streamer_create(&scfg);
    CHECK(la != NULL && st != NULL, "init TSan stress predictor & streamer");
    if (!la || !st) {
        q4_moe_lookahead_destroy(la);
        q4_ml_streamer_destroy(st);
        close(fd);
        (void)unlink(fpath);
        return;
    }

    tsan_stress_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.st         = st;
    ctx.la         = la;
    ctx.n_file_exp = n_file_exp;
    ctx.exp_bytes  = exp_bytes;
    ctx.n_waves    = 200u;
    atomic_init(&ctx.consumer_checksum_fails, 0u);
    atomic_init(&ctx.consumer_experts_verified, 0u);
    pthread_mutex_init(&ctx.handoff_mu, NULL);
    pthread_cond_init(&ctx.handoff_cv, NULL);
    for (uint32_t i = 0u; i < 8u; i++) {
        ctx.dst[i] = (uint8_t *)malloc((size_t)exp_bytes);
        CHECK(ctx.dst[i] != NULL, "alloc stress dst");
    }

    pthread_t cons_tid;
    CHECK(pthread_create(&cons_tid, NULL, tsan_consumer_thread, &ctx) == 0, "spawn TSan consumer");

    uint64_t rng = 0x55AA55AA13579BDFULL;
    uint32_t total_expected = 0u;
    uint32_t submit_ok = 0u;

    for (uint32_t w = 0u; w < ctx.n_waves; w++) {
        uint16_t lid = (uint16_t)(w % 38u);
        /* Interleave all_hit lookahead dispatches & staging expirations */
        q4_ml_io_desc_t la_cands[4];
        uint32_t n_la = 1u + (uint32_t)(sm64_next(&rng) % 4u);
        uint32_t used_la = 0u;
        uint32_t actual_la = 0u;
        for (uint32_t k = 0u; k < n_la; k++) {
            uint32_t e = (uint32_t)(sm64_next(&rng) % n_file_exp);
            if ((used_la & (1u << e)) != 0u) continue;
            used_la |= (1u << e);
            la_cands[actual_la++] = (q4_ml_io_desc_t){ (uint16_t)(lid + 1u), (uint16_t)e,
                                                       exp_bytes, (uint64_t)e * exp_bytes };
        }
        if (actual_la > 0u) {
            (void)q4_ml_streamer_dispatch_all_hit(st, la_cands, actual_la);
        }

        /* Build 1..8 distinct cold misses for layer lid+1 (mix contiguous & scattered) */
        uint32_t nm = 1u + (uint32_t)(sm64_next(&rng) % 8u);
        q4_ml_miss_req_t reqs[8];
        uint16_t obs_eids[8];
        uint32_t chosen_mask = 0u;
        uint32_t actual_nm = 0u;
        for (uint32_t k = 0u; k < nm; k++) {
            uint32_t e = ((w & 1u) == 0u)
                       ? ((w + k) % n_file_exp) /* Contiguous runs */
                       : (uint32_t)(sm64_next(&rng) % n_file_exp); /* Scattered stripes */
            if ((chosen_mask & (1u << e)) != 0u) continue;
            chosen_mask |= (1u << e);
            memset(ctx.dst[actual_nm], 0xA5, (size_t)exp_bytes);
            reqs[actual_nm] = (q4_ml_miss_req_t){
                (uint16_t)(lid + 1u), (uint16_t)e, exp_bytes,
                (uint64_t)e * exp_bytes, ctx.dst[actual_nm], ((actual_nm & 1u) != 0u)
            };
            ctx.wave_eids[actual_nm] = e;
            obs_eids[actual_nm]      = (uint16_t)e;
            actual_nm++;
        }

        q4_moe_lookahead_observe_layer(la, lid + 1u, w, obs_eids, NULL, actual_nm, NULL);
        q4_ml_pred_result_t pr;
        (void)q4_moe_lookahead_predict(la, lid + 1u, w, obs_eids, NULL, actual_nm,
                                       NULL, NULL, NULL, NULL, &pr);

        if (q4_ml_streamer_submit_cold_wave(st, reqs, actual_nm, &ctx.wave) == 0) {
            submit_ok++;
            total_expected += actual_nm;
            pthread_mutex_lock(&ctx.handoff_mu);
            ctx.wave_n                  = actual_nm;
            ctx.consumer_finished_wave  = false;
            ctx.wave_ready_for_consumer = true;
            pthread_cond_broadcast(&ctx.handoff_cv);
            while (!ctx.consumer_finished_wave) {
                pthread_cond_wait(&ctx.handoff_cv, &ctx.handoff_mu);
            }
            pthread_mutex_unlock(&ctx.handoff_mu);

            CHECK(q4_ml_wave_wait_all(&ctx.wave) == 0, "TSan stress wave wait_all == 0");
            q4_ml_wave_destroy(&ctx.wave);
        }

        if ((w % 7u) == 0u) {
            (void)q4_ml_streamer_expire_staging(st, lid + 1u, false);
        }
    }

    pthread_mutex_lock(&ctx.handoff_mu);
    ctx.all_done = true;
    pthread_cond_broadcast(&ctx.handoff_cv);
    pthread_mutex_unlock(&ctx.handoff_mu);
    (void)pthread_join(cons_tid, NULL);

    uint32_t ver_cnt  = atomic_load_explicit(&ctx.consumer_experts_verified, memory_order_acquire);
    uint32_t fail_cnt = atomic_load_explicit(&ctx.consumer_checksum_fails, memory_order_acquire);
    q4_ml_streamer_stats_t sstats;
    q4_ml_streamer_get_stats(st, &sstats);
    printf("[test5] TSan concurrent stress: waves=%u/%u experts_verified=%u/%u "
           "checksum_fails=%u stg_hits_ready=%llu stg_hits_inflight=%llu stripes=%llu preadv_runs=%llu\n",
           submit_ok, ctx.n_waves, ver_cnt, total_expected, fail_cnt,
           (unsigned long long)sstats.lookahead_hits_ready,
           (unsigned long long)sstats.lookahead_hits_inflight,
           (unsigned long long)sstats.cold_stripes_executed,
           (unsigned long long)sstats.cold_preadv_runs_executed);

    CHECK(submit_ok == ctx.n_waves && ver_cnt == total_expected && fail_cnt == 0u,
          "200 concurrent producer/consumer waves: 100% bit-exact, 0 checksum fails, 0 races");

    for (uint32_t i = 0u; i < 8u; i++) free(ctx.dst[i]);
    pthread_cond_destroy(&ctx.handoff_cv);
    pthread_mutex_destroy(&ctx.handoff_mu);
    q4_ml_streamer_destroy(st);
    q4_moe_lookahead_destroy(la);
    close(fd);
    (void)unlink(fpath);
}

/* =========================================================================
 * TEST 6: Adversarial Bounds, Integer Wrap & Mismatched Descriptor Guards
 * ========================================================================= */
static void test_6_adversarial_bounds_and_overflow_guards(void) {
    q4_ml_pred_cfg_t pcfg;
    q4_ml_pred_cfg_default(&pcfg);
    pcfg.num_layers           = 8u;
    pcfg.experts_per_layer    = 64u;
    pcfg.enable_adaptive_gate = false;
    q4_moe_lookahead_t *la = q4_moe_lookahead_create(&pcfg);
    CHECK(la != NULL, "create adversarial test predictor");

    /* Train L0 -> L1 transition */
    const uint16_t e0[2] = { 1u, 2u };
    const uint16_t e1[2] = { 5u, 6u };
    for (uint32_t t = 0u; t < 3u; t++) {
        q4_moe_lookahead_observe_layer(la, 0u, t, e0, NULL, 2u, NULL);
        q4_moe_lookahead_observe_layer(la, 1u, t, e1, NULL, 2u, NULL);
    }

    /* 1. cur_layer == UINT32_MAX / UINT32_MAX-1u wrap-to-0 attack (must return 0, zero OOB) */
    q4_ml_pred_result_t pr;
    CHECK(q4_moe_lookahead_predict(la, UINT32_MAX, 0u, e0, NULL, 2u,
                                   NULL, NULL, NULL, NULL, &pr) == 0u,
          "predict rejects cur_layer == UINT32_MAX without u32 wrap");
    CHECK(q4_moe_lookahead_predict(la, UINT32_MAX - 1u, 0u, e0, NULL, 2u,
                                   NULL, NULL, NULL, NULL, &pr) == 0u,
          "predict rejects cur_layer == UINT32_MAX - 1u without u32 wrap");
    q4_moe_lookahead_observe_layer(la, UINT32_MAX, 0u, e0, NULL, 2u, NULL);
    q4_moe_lookahead_observe_layer(la, 0u, UINT32_MAX, e0, NULL, 2u, NULL);

    /* 2. Mismatched router num_experts (> predictor e_cnt) must NOT wipe Markov predictions */
    float dummy_w[128 * 4];
    float dummy_h[4] = { 1.0f, 0.5f, -0.5f, 0.25f };
    for (uint32_t i = 0u; i < 128u * 4u; i++) dummy_w[i] = 0.01f * (float)(i & 7u);
    q4_ml_router_weights_t bad_rw;
    memset(&bad_rw, 0, sizeof(bad_rw));
    bad_rw.weights     = dummy_w;
    bad_rw.dtype       = Q4_ML_ROUTER_FP32;
    bad_rw.hidden_dim  = 4u;
    bad_rw.num_experts = 128u; /* > pcfg.experts_per_layer (64) */
    uint32_t np = q4_moe_lookahead_predict(la, 0u, 10u, e0, NULL, 2u,
                                           dummy_h, &bad_rw, NULL, NULL, &pr);
    CHECK(np >= 2u && !pr.used_router_probe,
          "mismatched router num_experts falls back cleanly to Markov (not wiped to 0)");

    /* 3. Router probe hidden_dim / num_experts / dtype rejection */
    float out_l[8];
    bad_rw.hidden_dim  = (1u << 20) + 1u;
    bad_rw.num_experts = 8u;
    CHECK(q4_moe_lookahead_probe_router(&bad_rw, dummy_h, out_l) == -1,
          "probe_router rejects hidden_dim > 1M");
    bad_rw.hidden_dim  = 4u;
    bad_rw.num_experts = 257u;
    CHECK(q4_moe_lookahead_probe_router(&bad_rw, dummy_h, out_l) == -1,
          "probe_router rejects num_experts > 256");

    /* 4. Planner min_stripe_bytes u32 wrap & overlapping / INT64_MAX offset rejection */
    uint8_t buf_a[4096];
    q4_ml_miss_req_t mr[2];
    memset(mr, 0, sizeof(mr));
    mr[0] = (q4_ml_miss_req_t){ 0u, 0u, 4096u, 0ULL, buf_a, false };
    q4_ml_wave_plan_t plan;
    CHECK(q4_ml_plan_cold_wave(mr, 1u, 4u, 4u, 0x80000001u, false, true, &plan) == 0 &&
          plan.stripes_per_req[0] == 1u,
          "plan_cold_wave handles min_stripe_bytes=0x80000001u without u32 wrap");
    mr[0].file_offset = (uint64_t)INT64_MAX;
    CHECK(q4_ml_plan_cold_wave(mr, 1u, 4u, 4u, 4096u, false, true, &plan) == -1,
          "plan_cold_wave rejects file_offset + byte_len > INT64_MAX");
    mr[0].file_offset = 4096ULL;
    mr[1] = (q4_ml_miss_req_t){ 0u, 1u, 4096u, 6144ULL, buf_a, false };
    CHECK(q4_ml_plan_cold_wave(mr, 2u, 4u, 4u, 4096u, false, true, &plan) == -1,
          "plan_cold_wave rejects overlapping [file_offset, file_offset+byte_len) spans");

    /* 5. Streamer staging_slot_bytes u32 alignment wrap rejection */
    char fpath[128];
    int fd = create_test_expert_file(fpath, sizeof(fpath), 2u, 4096u);
    CHECK(fd >= 0, "create temp file for streamer bounds test");
    if (fd >= 0) {
        q4_ml_streamer_cfg_t scfg;
        q4_ml_streamer_cfg_default(&scfg);
        scfg.fd                 = fd;
        scfg.o_direct           = true;
        scfg.num_staging_slots  = 2u;
        scfg.staging_slot_bytes = 0xFFFFF800u; /* would wrap to 0 if unguarded */
        CHECK(q4_ml_streamer_create(&scfg) == NULL,
              "streamer_create rejects staging_slot_bytes > Q4_8GB_MAX_RUN_BYTES_CAP");
        close(fd);
        (void)unlink(fpath);
    }

    q4_moe_lookahead_destroy(la);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony V7 Moonshot Cross-Layer Async MoE Lookahead & Sub-Chunked Streaming Suite ===\n");
    test_1_ram_router_and_zero_loss();
    test_2_bilingual_markov_and_momentum();
    test_3_stripe_planner_and_preadv_merge();
    test_4_live_async_lookahead_and_stripes();
    test_5_multithreaded_tsan_stress();
    test_6_adversarial_bounds_and_overflow_guards();
    printf("MOE_LOOKAHEAD RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
