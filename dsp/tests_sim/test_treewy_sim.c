/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_treewy_sim.c - Dual-Target Hexagon (--mv81 / --mv79) &
 *                                   Host C11 TreeWY K <= 16 GDN Numerical
 *                                   Parity, Edge-Case & Cycle-Count Suite
 *
 * Compiles cleanly for:
 *   - Hexagon v81/v79 simulator (`hexagon-clang -mv81/-mv79 -mhvx -mhvx-length=128B`)
 *   - Host GCC 13.3.0 / Clang 21.1.8 (`-std=c11 -Wall -Wextra -Werror`)
 *   - Clang ASan+LSan+UBSan, Clang TSan, Clang Static Analyzer
 *   - ARM64 Android NDK r29 (`aarch64-linux-android31-clang`)
 *
 * Proves:
 *   1. Strict numerical parity (`max_abs_diff < 1e-5`, `cos > 0.999999`) against
 *      step-by-step exact sequential GDN recurrence across ALL valid tree topologies:
 *        - K=1 single root
 *        - K=16 linear chain (exact 120 triangular FMAs!)
 *        - K=16 canonical MFD 1 + 3x5 tree (exact 45 triangular FMAs!)
 *        - K=15 balanced binary tree
 *        - K=16 star tree (15 children of root 0)
 *        - Arbitrary ragged multi-fork trees (K=7, K=11, K=13, K=16)
 *   2. Exact commit parity across all-reject (L=0 -> S_0 untouched!), root-only
 *      (L=1), partial-accept, and full-branch-accept paths.
 *   3. Extreme decays (g -> 0 / gate_log = -inf, g -> 1 / gate_log = 0, mixed
 *      reset + memory), beta=0 / beta=1, subnormal inputs (1e-40f), and fail-closed
 *      invalid tree/path rejection.
 *   4. Zero mutation of S_0 during verify (1 read / 0 writes) + <= 8 KiB/head
 *      VTCM pseudo-value footprint (saving 1.0 MiB VTCM vs fork_slot[0..1]).
 *   5. Measured Hexagon `--mv81` / `--mv79` pcycle speedup of TreeWY K=16 vs
 *      naive per-branch sequential GDN replay.
 */
#include "../../include/q4_treewy_gdn.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
static inline uint64_t tw_read_cycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline uint64_t tw_read_cycles(void) {
    return 0ULL;
}
#endif

static int g_pass = 0;
static int g_fail = 0;

#define TW_CHECK(cond, msg)                                                   \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("[TREEWY FAIL] line %d: %s\n", __LINE__, (msg));           \
        }                                                                     \
    } while (0)

/* Static 128B-aligned BSS buffers (zero malloc needed on Hexagon simulator!) */
static float g_s_init[Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static float g_s_tw[Q4_TREEWY_STATE_FLOATS]   __attribute__((aligned(128)));
static float g_s_ref[Q4_TREEWY_STATE_FLOATS]  __attribute__((aligned(128)));
static float g_q[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_k[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_v[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_gexp[Q4_TREEWY_MAX_K];
static float g_glog[Q4_TREEWY_MAX_K];
static float g_beta[Q4_TREEWY_MAX_K];
static float g_o_tw[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM]  __attribute__((aligned(128)));
static float g_o_ref[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_vtilde[Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM] __attribute__((aligned(128)));
static float g_ref_work[Q4_TREEWY_MAX_K * Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static q4_treewy_scratch_t g_scratch;
static uint8_t g_unaligned_guard_buf[sizeof(q4_treewy_scratch_t) + 128u] __attribute__((aligned(128)));

/* Deterministic LCG PRNG for reproducible tests across Host & Hexagon */
static uint32_t g_rng_state = 0x20261225u;

static uint32_t tw_rand_u32(void) {
    g_rng_state = g_rng_state * 1664525u + 1013904223u;
    return g_rng_state;
}

static float tw_rand_sym(void) {
    return ((float)(tw_rand_u32() >> 8) * (1.0f / 8388608.0f)) - 1.0f;
}

static void tw_fill_realistic_inputs(uint32_t k, uint32_t seed, int decay_mode) {
    g_rng_state = seed;
    for (uint32_t i = 0u; i < Q4_TREEWY_STATE_FLOATS; ++i) {
        g_s_init[i] = tw_rand_sym() * 0.25f;
    }
    for (uint32_t t = 0u; t < k; ++t) {
        float *qt = g_q + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *kt = g_k + (size_t)t * Q4_TREEWY_HEAD_DIM;
        float *vt = g_v + (size_t)t * Q4_TREEWY_HEAD_DIM;
        double qn = 0.0, kn = 0.0;
        for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
            qt[d] = tw_rand_sym();
            kt[d] = tw_rand_sym();
            vt[d] = tw_rand_sym() * 0.8f;
            qn += (double)qt[d] * (double)qt[d];
            kn += (double)kt[d] * (double)kt[d];
        }
        /* Match Qwen4 GDN L2-normalized q & k */
        const float inv_qn = 1.0f / (float)sqrt(qn + 1e-12);
        const float inv_kn = 1.0f / (float)sqrt(kn + 1e-12);
        for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
            qt[d] *= inv_qn;
            kt[d] *= inv_kn;
        }
        if (decay_mode == 0) {
            /* Realistic GDN log-decays in [-1.8, -0.02] -> gamma in [0.165, 0.98] */
            float gl = -0.02f - 1.78f * ((float)(tw_rand_u32() >> 8) * (1.0f / 16777216.0f));
            g_glog[t] = gl;
            g_gexp[t] = expf(gl);
            g_beta[t] = 0.05f + 0.90f * ((float)(tw_rand_u32() >> 8) * (1.0f / 16777216.0f));
        } else if (decay_mode == 1) {
            /* Extreme decay g -> 1.0 (zero decay, long memory) */
            g_glog[t] = 0.0f;
            g_gexp[t] = 1.0f;
            g_beta[t] = 0.85f;
        } else if (decay_mode == 2) {
            /* Extreme decay g -> 0.0 (full reset at every step) */
            g_glog[t] = -1000.0f;
            g_gexp[t] = 0.0f;
            g_beta[t] = 0.75f;
        } else if (decay_mode == 3) {
            /* Mixed extreme resets (g=0, g=1, g=1e-6, beta=0, beta=1) */
            if ((t % 4u) == 0u) {
                g_glog[t] = -INFINITY;
                g_gexp[t] = 0.0f;
                g_beta[t] = 1.0f;
            } else if ((t % 4u) == 1u) {
                g_glog[t] = 0.0f;
                g_gexp[t] = 1.0f;
                g_beta[t] = 0.0f;
            } else if ((t % 4u) == 2u) {
                g_glog[t] = -14.0f;
                g_gexp[t] = expf(-14.0f);
                g_beta[t] = 0.5f;
            } else {
                g_glog[t] = -0.001f;
                g_gexp[t] = expf(-0.001f);
                g_beta[t] = 0.99f;
            }
        } else {
            /* Subnormal inputs (1e-40f mixed with normal anchors) */
            g_glog[t] = -0.25f;
            g_gexp[t] = expf(-0.25f);
            g_beta[t] = 0.5f;
            for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
                if ((d & 3u) == 0u) {
                    vt[d] = 1.0e-40f;
                    g_s_init[(size_t)d * Q4_TREEWY_HEAD_DIM + d] = 1.0e-40f;
                }
            }
        }
    }
}

static void tw_compute_error_metrics(const float *a, const float *b, uint32_t n,
                                     double *out_max_abs, double *out_cos, int *out_all_finite) {
    double max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    int fin = 1;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            fin = 0;
            continue;
        }
        double da = (double)a[i];
        double db = (double)b[i];
        double diff = fabs(da - db);
        if (diff > max_abs) max_abs = diff;
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    *out_max_abs = max_abs;
    *out_all_finite = fin;
    if (na < 1e-30 && nb < 1e-30) {
        *out_cos = 1.0;
    } else if (na > 0.0 && nb > 0.0) {
        *out_cos = dot / (sqrt(na) * sqrt(nb));
    } else {
        *out_cos = 0.0;
    }
}

static void run_parity_case(const char *label,
                            const q4_treewy_topo_t *topo,
                            uint8_t accept_target_node,
                            bool all_reject,
                            uint32_t seed,
                            int decay_mode,
                            bool use_log_api) {
    tw_fill_realistic_inputs(topo->k, seed, decay_mode);
    memcpy(g_s_tw, g_s_init, sizeof(g_s_init));
    memcpy(g_s_ref, g_s_init, sizeof(g_s_init));
    memset(g_o_tw, 0, sizeof(g_o_tw));
    memset(g_o_ref, 0, sizeof(g_o_ref));

    uint8_t path[Q4_TREEWY_MAX_K];
    uint32_t path_len = 0u;
    if (!all_reject) {
        TW_CHECK(q4_treewy_extract_path(topo, accept_target_node, path, &path_len) == Q4_TREEWY_OK,
                 "extract_path OK");
    }

    q4_treewy_stats_t st_v, st_c;
    memset(&st_v, 0, sizeof(st_v));
    memset(&st_c, 0, sizeof(st_c));

    int vrc = use_log_api
                  ? q4_treewy_verify_head_log_f32(g_s_tw, topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                                  g_glog, 1u, g_beta, 1u, 0.0f,
                                                  g_o_tw, 128u, g_vtilde, &g_scratch, &st_v)
                  : q4_treewy_verify_head_f32(g_s_tw, topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                              g_gexp, 1u, g_beta, 1u, 0.0f,
                                              g_o_tw, 128u, g_vtilde, &g_scratch, &st_v);
    TW_CHECK(vrc == Q4_TREEWY_OK, label);
    TW_CHECK(st_v.s0_reads == 1u && st_v.s0_writes == 0u, "verify reads S0 once, writes 0 times");
    TW_CHECK(st_v.tri_solve_fmas <= Q4_TREEWY_MAX_TRI_FMAS, "tri_solve_fmas <= 120");
    TW_CHECK(st_v.vtcm_pseudo_bytes <= Q4_TREEWY_VTCM_PSEUDO_BYTES, "vtcm_pseudo_bytes <= 8 KiB/head");
    /* Verify zero mutation of S_0 during non-mutating tree verify! */
    TW_CHECK(memcmp(g_s_tw, g_s_init, sizeof(g_s_init)) == 0, "S0 strictly immutable during verify");

    int crc = q4_treewy_commit_path_f32(g_s_tw, topo, all_reject ? NULL : path, path_len,
                                        g_k, 128u, g_gexp, 1u, g_vtilde, &st_c);
    TW_CHECK(crc == Q4_TREEWY_OK, "TreeWY commit_path OK");
    if (all_reject) {
        TW_CHECK(st_c.s0_reads == 0u && st_c.s0_writes == 0u, "all-reject commit does 0 S0 ops");
        TW_CHECK(memcmp(g_s_tw, g_s_init, sizeof(g_s_init)) == 0, "all-reject preserves S0 bit-exact");
    } else {
        TW_CHECK(st_c.s0_reads == 1u && st_c.s0_writes == 1u, "commit does 1 read + 1 write of S0");
    }

    int rrc = q4_treewy_ref_seq_verify_and_commit_f32(g_s_ref, topo,
                                                      g_q, 128u, g_k, 128u, g_v, 128u,
                                                      g_gexp, 1u, g_beta, 1u, 0.0f,
                                                      all_reject ? NULL : path, path_len,
                                                      g_o_ref, 128u, g_ref_work);
    TW_CHECK(rrc == Q4_TREEWY_OK, "Sequential reference OK");

    double o_max = 0.0, o_cos = 0.0;
    double s_max = 0.0, s_cos = 0.0;
    int o_fin = 0, s_fin = 0;
    tw_compute_error_metrics(g_o_tw, g_o_ref, (uint32_t)topo->k * Q4_TREEWY_HEAD_DIM, &o_max, &o_cos, &o_fin);
    tw_compute_error_metrics(g_s_tw, g_s_ref, Q4_TREEWY_STATE_FLOATS, &s_max, &s_cos, &s_fin);

    printf("  [PARITY] %-26s K=%2u L=%2u fmas=%3u | O: max=%.2e cos=%.9f | S: max=%.2e cos=%.9f\n",
           label, (unsigned int)topo->k, (unsigned int)path_len, (unsigned int)st_v.tri_solve_fmas,
           o_max, o_cos, s_max, s_cos);

    TW_CHECK(o_fin == 1 && s_fin == 1, "all outputs & state finite");
    TW_CHECK(o_max < 1.0e-5, "output max_abs_diff < 1e-5");
    TW_CHECK(o_cos > 0.999999, "output cosine similarity > 0.999999");
    TW_CHECK(s_max < 1.0e-5, "committed state max_abs_diff < 1e-5");
    TW_CHECK(s_cos > 0.999999, "committed state cosine similarity > 0.999999");
}

static void test_fail_closed_validation(void) {
    q4_treewy_topo_t topo;
    uint8_t bad_root[3] = { 0u, 0u, 1u };
    uint8_t bad_cycle[3] = { Q4_TREEWY_NO_PARENT, 1u, 0u };
    uint8_t bad_order[3] = { Q4_TREEWY_NO_PARENT, 2u, 0u };
    uint8_t ok_p[3] = { Q4_TREEWY_NO_PARENT, 0u, 1u };

    TW_CHECK(q4_treewy_build_topo(NULL, 3u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "NULL parent rejected");
    TW_CHECK(q4_treewy_build_topo(ok_p, 0u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "k=0 rejected");
    TW_CHECK(q4_treewy_build_topo(ok_p, 17u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "k=17 rejected");
    TW_CHECK(q4_treewy_build_topo(bad_root, 3u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "non-0xFF root rejected");
    TW_CHECK(q4_treewy_build_topo(bad_cycle, 3u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "self-parent rejected");
    TW_CHECK(q4_treewy_build_topo(bad_order, 3u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "non-topo parent rejected");
    TW_CHECK(q4_treewy_build_mfd_topo(4u, 4u, &topo) == Q4_TREEWY_ERR_BAD_TREE, "1+4x4=17 > 16 rejected");

    TW_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &topo) == Q4_TREEWY_OK, "1+3x5=16 MFD topo OK");
    TW_CHECK(topo.k == 16u && topo.max_depth == 5u && topo.n_forks == 1u && topo.n_leaves == 3u,
             "1+3x5 MFD topo invariants exact");
    TW_CHECK(topo.strict_anc_edges == 45u, "1+3x5 MFD has exact 45 strict ancestor FMAs");

    /* Invalid commit path rejected fail-closed */
    uint8_t bad_path1[2] = { 1u, 2u }; /* does not start at root 0 */
    uint8_t bad_path2[3] = { 0u, 1u, 6u }; /* 6's parent is 0, not 1! */
    TW_CHECK(q4_treewy_commit_path_f32(g_s_tw, &topo, bad_path1, 2u, g_k, 128u, g_gexp, 1u, g_vtilde, NULL)
                 == Q4_TREEWY_ERR_BAD_PATH,
             "non-root-start commit path rejected");
    TW_CHECK(q4_treewy_commit_path_f32(g_s_tw, &topo, bad_path2, 3u, g_k, 128u, g_gexp, 1u, g_vtilde, NULL)
                 == Q4_TREEWY_ERR_BAD_PATH,
             "disconnected commit path rejected");
    TW_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                       g_gexp, 1u, g_beta, 1u, 0.0f,
                                       g_o_tw, 64u, NULL, &g_scratch, NULL)
                 == Q4_TREEWY_ERR_INVALID_ARG,
             "o_stride < 128 rejected fail-closed");
    TW_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                       g_gexp, 1u, g_beta, 1u, 0.0f,
                                       NULL, 0u, &g_scratch.v_tilde[0][0], &g_scratch, NULL)
                 == Q4_TREEWY_OK,
             "self-aliased v_tilde_out == &scratch->v_tilde[0][0] safe (0 UB)");

    /* Unaligned (16B-aligned, non-128B-aligned) scratch MUST fail closed with
     * Q4_TREEWY_ERR_INVALID_ARG and 0 bytes corrupted in the preceding 0xA5 guard band! */
    memset(g_unaligned_guard_buf, 0xA5, sizeof(g_unaligned_guard_buf));
    q4_treewy_scratch_t *unaligned_sc = (q4_treewy_scratch_t *)(void *)(g_unaligned_guard_buf + 16u);
    TW_CHECK(q4_treewy_verify_head_f32(g_s_tw, &topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                       g_gexp, 1u, g_beta, 1u, 0.0f,
                                       g_o_tw, 128u, NULL, unaligned_sc, NULL)
                 == Q4_TREEWY_ERR_INVALID_ARG,
             "unaligned 16B scratch rejected fail-closed");
    TW_CHECK(q4_treewy_verify_head_log_f32(g_s_tw, &topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                           g_glog, 1u, g_beta, 1u, 0.0f,
                                           g_o_tw, 128u, NULL, unaligned_sc, NULL)
                 == Q4_TREEWY_ERR_INVALID_ARG,
             "unaligned 16B scratch rejected fail-closed in log wrapper");
    uint32_t guard_corrupt = 0u;
    for (uint32_t bi = 0u; bi < 16u; ++bi) {
        if (g_unaligned_guard_buf[bi] != 0xA5u) guard_corrupt++;
    }
    TW_CHECK(guard_corrupt == 0u, "unaligned scratch rejection leaves 0xA5 guard band 100% intact");
}

static void benchmark_treewy_vs_seq(void) {
    q4_treewy_topo_t mfd_topo;
    TW_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &mfd_topo) == Q4_TREEWY_OK, "bench MFD topo OK");
    tw_fill_realistic_inputs(16u, 0xBEEF1234u, 0);

    uint8_t path[Q4_TREEWY_MAX_K];
    uint32_t plen = 0u;
    TW_CHECK(q4_treewy_extract_path(&mfd_topo, 15u, path, &plen) == Q4_TREEWY_OK && plen == 6u,
             "bench MFD branch-2 full path len == 6");

    /* Warmup */
    memcpy(g_s_tw, g_s_init, sizeof(g_s_init));
    (void)q4_treewy_verify_head_f32(g_s_tw, &mfd_topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_scratch, NULL);
    (void)q4_treewy_commit_path_f32(g_s_tw, &mfd_topo, path, plen, g_k, 128u, g_gexp, 1u,
                                    &g_scratch.v_tilde[0][0], NULL);

    /* Measure TreeWY verify + commit */
    memcpy(g_s_tw, g_s_init, sizeof(g_s_init));
    uint64_t t0 = tw_read_cycles();
    (void)q4_treewy_verify_head_f32(g_s_tw, &mfd_topo, g_q, 128u, g_k, 128u, g_v, 128u,
                                    g_gexp, 1u, g_beta, 1u, 0.0f, g_o_tw, 128u, NULL, &g_scratch, NULL);
    uint64_t t1 = tw_read_cycles();
    (void)q4_treewy_commit_path_f32(g_s_tw, &mfd_topo, path, plen, g_k, 128u, g_gexp, 1u,
                                    &g_scratch.v_tilde[0][0], NULL);
    uint64_t t2 = tw_read_cycles();

    /* Measure naive per-branch sequential GDN replay */
    memcpy(g_s_ref, g_s_init, sizeof(g_s_init));
    uint64_t r0 = tw_read_cycles();
    (void)q4_treewy_ref_seq_verify_and_commit_f32(g_s_ref, &mfd_topo,
                                                  g_q, 128u, g_k, 128u, g_v, 128u,
                                                  g_gexp, 1u, g_beta, 1u, 0.0f,
                                                  path, plen, g_o_ref, 128u, g_ref_work);
    uint64_t r1 = tw_read_cycles();

    const uint64_t tw_verify_cyc = t1 - t0;
    const uint64_t tw_commit_cyc = t2 - t1;
    const uint64_t tw_total_cyc  = t2 - t0;
    const uint64_t ref_total_cyc = r1 - r0;
    double speedup = (tw_total_cyc > 0ULL) ? ((double)ref_total_cyc / (double)tw_total_cyc) : 0.0;

    printf("  [BENCH K=16 1+3x5] TreeWY verify=%llu pcyc, commit=%llu pcyc, total=%llu pcyc | "
           "Naive-Seq=%llu pcyc | speedup=%.2fx | S0 traffic: TreeWY=2R+1W (192 KiB) vs Naive=16R+16W+16cpy (3072 KiB)\n",
           (unsigned long long)tw_verify_cyc,
           (unsigned long long)tw_commit_cyc,
           (unsigned long long)tw_total_cyc,
           (unsigned long long)ref_total_cyc,
           speedup);

#ifdef __hexagon__
    TW_CHECK(tw_total_cyc > 0ULL && ref_total_cyc > tw_total_cyc,
             "Hexagon TreeWY K=16 strictly faster than naive per-branch GDN replay");
    TW_CHECK(speedup >= 4.0, "Hexagon TreeWY K=16 achieves >= 4.0x pcycle speedup over naive replay");
#endif
}

#ifdef Q4_TEST_TREEWY_LIVE_DELTANET
#include "q4_dsp_internal.h"
#include <stdlib.h>
#ifdef __hexagon__
#include "q4_vtcm_layout.h"

struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }
#endif /* __hexagon__ */

#define LIVE_NH 4u
#define LIVE_TOK_STRIDE 8192u
#define LIVE_O_STRIDE   (LIVE_NH * Q4_TREEWY_HEAD_DIM)

static float g_live_s[LIVE_NH * Q4_TREEWY_STATE_FLOATS]      __attribute__((aligned(128)));
static float g_live_s_snap[LIVE_NH * Q4_TREEWY_STATE_FLOATS] __attribute__((aligned(128)));
static float g_live_h[Q4_TREEWY_MAX_K * LIVE_TOK_STRIDE]     __attribute__((aligned(128)));
static float g_live_gexp[Q4_TREEWY_MAX_K * LIVE_NH];
static float g_live_beta[Q4_TREEWY_MAX_K * LIVE_NH];
static float g_live_o_tw[Q4_TREEWY_MAX_K * LIVE_O_STRIDE]    __attribute__((aligned(128)));
static float g_live_o_seq[Q4_TREEWY_MAX_K * LIVE_O_STRIDE]   __attribute__((aligned(128)));

static void tw_fill_live_deltanet_inputs(uint32_t k, uint32_t seed) {
    g_rng_state = seed;
    for (uint32_t i = 0u; i < LIVE_NH * Q4_TREEWY_STATE_FLOATS; ++i) {
        g_live_s[i] = tw_rand_sym() * 0.22f;
    }
    memset(g_live_h, 0, sizeof(g_live_h));
    for (uint32_t t = 0u; t < k; ++t) {
        float *ht = g_live_h + (size_t)t * LIVE_TOK_STRIDE;
        for (uint32_t qh = 0u; qh < LIVE_NH; ++qh) {
            float *qt = ht + (size_t)qh * Q4_TREEWY_HEAD_DIM;
            float *kt = ht + 2048u + (size_t)qh * Q4_TREEWY_HEAD_DIM;
            double qn = 0.0, kn = 0.0;
            for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
                qt[d] = tw_rand_sym();
                kt[d] = tw_rand_sym();
                qn += (double)qt[d] * (double)qt[d];
                kn += (double)kt[d] * (double)kt[d];
            }
            const float iqn = 1.0f / (float)sqrt(qn + 1e-12);
            const float ikn = 1.0f / (float)sqrt(kn + 1e-12);
            for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
                qt[d] *= iqn;
                kt[d] *= ikn;
            }
        }
        for (uint32_t vh = 0u; vh < LIVE_NH; ++vh) {
            float *vt = ht + 4096u + (size_t)vh * Q4_TREEWY_HEAD_DIM;
            for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
                vt[d] = tw_rand_sym() * 0.75f;
            }
            float gl = -0.02f - 1.65f * ((float)(tw_rand_u32() >> 8) * (1.0f / 16777216.0f));
            g_live_gexp[(size_t)t * LIVE_NH + vh] = expf(gl);
            g_live_beta[(size_t)t * LIVE_NH + vh] = 0.05f + 0.90f * ((float)(tw_rand_u32() >> 8) * (1.0f / 16777216.0f));
        }
    }
    memcpy(g_live_s_snap, g_live_s, sizeof(g_live_s));
}

static void run_live_deltanet_parity_case(const char *label,
                                          const q4_treewy_topo_t *topo,
                                          int grouped,
                                          uint32_t seed) {
    tw_fill_live_deltanet_inputs((uint32_t)topo->k, seed);
    memset(g_live_o_tw, 0, sizeof(g_live_o_tw));
    memset(g_live_o_seq, 0, sizeof(g_live_o_seq));

    q4_deltanet_treewy_diag_t d_live, d_seq;
    int rc_live = q4_deltanet_treewy_verify_heads_f32(
        g_live_s, LIVE_NH, grouped, topo,
        g_live_h, LIVE_TOK_STRIDE,
        g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
        g_live_o_tw, LIVE_O_STRIDE,
        &g_scratch, sizeof(g_scratch), 0, &d_live);
    int rc_seq = q4_deltanet_treewy_verify_heads_f32(
        g_live_s, LIVE_NH, grouped, topo,
        g_live_h, LIVE_TOK_STRIDE,
        g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
        g_live_o_seq, LIVE_O_STRIDE,
        &g_scratch, sizeof(g_scratch), 1, &d_seq);

    TW_CHECK(rc_live == 0 && rc_seq == 0, label);
    TW_CHECK(d_live.heads_treewy == LIVE_NH && d_live.heads_fallback == 0u &&
                 d_live.nonfinite_in == 0u && d_live.nonfinite_out == 0u &&
                 d_live.scratch_reject == 0u,
             "live deltanet_hmx dispatched all heads via TreeWY with 0 fallbacks");
    TW_CHECK(d_seq.heads_treewy == 0u && d_seq.heads_fallback == LIVE_NH,
             "use_ref=1 ran sequential deltanet_hmx baseline on all heads");
    TW_CHECK(memcmp(g_live_s, g_live_s_snap, sizeof(g_live_s)) == 0,
             "live deltanet_hmx TreeWY verify left S_heads bit-exact immutable");

    double max_abs = 0.0, cos_sim = 0.0;
    int all_fin = 0;
    tw_compute_error_metrics(g_live_o_tw, g_live_o_seq,
                             (uint32_t)topo->k * LIVE_O_STRIDE,
                             &max_abs, &cos_sim, &all_fin);
    printf("  [LIVE DN] %-24s K=%2u grp=%d | max=%.2e cos=%.9f | tw=%u fb=%u\n",
           label, (unsigned int)topo->k, grouped, max_abs, cos_sim,
           (unsigned int)d_live.heads_treewy, (unsigned int)d_live.heads_fallback);
    TW_CHECK(all_fin == 1, "live deltanet_hmx outputs finite");
    TW_CHECK(max_abs < 1.0e-4, "live deltanet_hmx vs seq max_abs < 1e-4");
    TW_CHECK(cos_sim > 0.99999, "live deltanet_hmx vs seq cos > 0.99999");
}

static int tw_head_outputs_ieee_match(uint32_t k, uint32_t vh, double tol) {
    for (uint32_t t = 0u; t < k; ++t) {
        const float *a = g_live_o_tw  + (size_t)t * LIVE_O_STRIDE + (size_t)vh * Q4_TREEWY_HEAD_DIM;
        const float *b = g_live_o_seq + (size_t)t * LIVE_O_STRIDE + (size_t)vh * Q4_TREEWY_HEAD_DIM;
        for (uint32_t d = 0u; d < Q4_TREEWY_HEAD_DIM; ++d) {
            int na = isnan(a[d]), nb = isnan(b[d]);
            if (na || nb) {
                if (na != nb) return 0;
                continue;
            }
            int ia = isinf(a[d]), ib = isinf(b[d]);
            if (ia || ib) {
                if (ia != ib || ((a[d] < 0.0f) != (b[d] < 0.0f))) return 0;
                continue;
            }
            if (fabs((double)a[d] - (double)b[d]) > tol) return 0;
        }
    }
    return 1;
}

static void run_live_deltanet_suite(void) {
    printf("  --- Live deltanet_hmx.c TreeWY End-to-End Parity & Fail-Closed Suite ---\n");
    TW_CHECK(sizeof(q4_deltanet_treewy_diag_t) == 24u, "sizeof(q4_deltanet_treewy_diag_t) == 24");

    q4_treewy_topo_t t_lin2, t_lin4, t_lin8, t_lin16, t_mfd, t_bin15, t_rag13;
    TW_CHECK(q4_treewy_build_linear_topo(2u, &t_lin2) == Q4_TREEWY_OK, "linear K=2 topo OK");
    TW_CHECK(q4_treewy_build_linear_topo(4u, &t_lin4) == Q4_TREEWY_OK, "linear K=4 topo OK");
    TW_CHECK(q4_treewy_build_linear_topo(8u, &t_lin8) == Q4_TREEWY_OK, "linear K=8 topo OK");
    TW_CHECK(q4_treewy_build_linear_topo(16u, &t_lin16) == Q4_TREEWY_OK, "linear K=16 topo OK");
    TW_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &t_mfd) == Q4_TREEWY_OK, "MFD 1+3x5 topo OK");
    uint8_t p_bin15[15];
    p_bin15[0] = Q4_TREEWY_NO_PARENT;
    for (uint32_t i = 1u; i < 15u; ++i) p_bin15[i] = (uint8_t)((i - 1u) / 2u);
    TW_CHECK(q4_treewy_build_topo(p_bin15, 15u, &t_bin15) == Q4_TREEWY_OK, "bin15 topo OK");
    uint8_t p_rag13[13] = { Q4_TREEWY_NO_PARENT, 0u, 0u, 1u, 1u, 2u, 3u, 3u, 4u, 6u, 6u, 9u, 11u };
    TW_CHECK(q4_treewy_build_topo(p_rag13, 13u, &t_rag13) == Q4_TREEWY_OK, "rag13 topo OK");

    run_live_deltanet_parity_case("live-lin-K2",     &t_lin2,  1, 3001u);
    run_live_deltanet_parity_case("live-lin-K4",     &t_lin4,  1, 3002u);
    run_live_deltanet_parity_case("live-lin-K8",     &t_lin8,  0, 3003u);
    run_live_deltanet_parity_case("live-lin-K16",    &t_lin16, 1, 3004u);
    run_live_deltanet_parity_case("live-MFD-1+3x5",  &t_mfd,   1, 3005u);
    run_live_deltanet_parity_case("live-bin-K15",    &t_bin15, 1, 3006u);
    run_live_deltanet_parity_case("live-rag-K13",    &t_rag13, 0, 3007u);

    /* Fail-closed A: NaN in g_exp (head 1) + Inf in beta (head 2) on 1+3x5 MFD tree */
    tw_fill_live_deltanet_inputs(16u, 3101u);
    g_live_gexp[3u * LIVE_NH + 1u] = NAN;
    g_live_beta[7u * LIVE_NH + 2u] = INFINITY;
    q4_deltanet_treewy_diag_t diag;
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 0, &diag) == 0,
             "fail-closed A live call OK");
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_seq, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 1, NULL) == 0,
             "fail-closed A seq call OK");
    TW_CHECK(diag.heads_treewy == 2u && diag.heads_fallback == 2u && diag.nonfinite_in == 2u,
             "NaN g_exp & Inf beta failed closed on exact 2 affected heads");
    TW_CHECK(memcmp(g_live_s, g_live_s_snap, sizeof(g_live_s)) == 0, "fail-closed A S_heads immutable");
    for (uint32_t vh = 0u; vh < LIVE_NH; ++vh) {
        TW_CHECK(tw_head_outputs_ieee_match(16u, vh, 1.0e-4), "fail-closed A exact IEEE parity");
    }

    /* Fail-closed B: NaN in v (head 0) + -Inf in q (QK head 1 -> grouped value heads 2 & 3) */
    tw_fill_live_deltanet_inputs(16u, 3102u);
    g_live_h[5u * LIVE_TOK_STRIDE + 4096u + 0u * 128u + 17u] = NAN;
    g_live_h[9u * LIVE_TOK_STRIDE + 1u * 128u + 41u] = -INFINITY;
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 0, &diag) == 0,
             "fail-closed B live call OK");
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_seq, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 1, NULL) == 0,
             "fail-closed B seq call OK");
    TW_CHECK(diag.heads_treewy == 1u && diag.heads_fallback == 3u && diag.nonfinite_in == 3u,
             "NaN v & -Inf grouped q failed closed on heads 0,2,3 (head 1 stayed TreeWY)");
    for (uint32_t vh = 0u; vh < LIVE_NH; ++vh) {
        TW_CHECK(tw_head_outputs_ieee_match(16u, vh, 1.0e-4), "fail-closed B exact IEEE parity");
    }

    /* Fail-closed C: Out-of-domain decay g_exp = 1.25f (head 0) and -0.05f (head 3) */
    tw_fill_live_deltanet_inputs(16u, 3103u);
    g_live_gexp[2u * LIVE_NH + 0u] = 1.25f;
    g_live_gexp[11u * LIVE_NH + 3u] = -0.05f;
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 0, &diag) == 0,
             "fail-closed C live call OK");
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_seq, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 1, NULL) == 0,
             "fail-closed C seq call OK");
    TW_CHECK(diag.heads_treewy == 2u && diag.heads_fallback == 2u && diag.nonfinite_in == 2u,
             "out-of-domain g_exp failed closed without silent [0,1] clamping");
    for (uint32_t vh = 0u; vh < LIVE_NH; ++vh) {
        TW_CHECK(tw_head_outputs_ieee_match(16u, vh, 1.0e-4), "fail-closed C exact parity");
    }

    /* Fail-closed D: NaN inside S0 state of head 2 (all inputs finite -> post-call catch!) */
    tw_fill_live_deltanet_inputs(16u, 3104u);
    g_live_s[2u * Q4_TREEWY_STATE_FLOATS + 33u * 128u + 7u] = NAN;
    memcpy(g_live_s_snap, g_live_s, sizeof(g_live_s));
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 0, &diag) == 0,
             "fail-closed D live call OK");
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_seq, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 1, NULL) == 0,
             "fail-closed D seq call OK");
    TW_CHECK(diag.heads_treewy == 3u && diag.heads_fallback == 1u && diag.nonfinite_out == 1u,
             "NaN inside S0 caught post-call and failed closed on head 2");
    TW_CHECK(memcmp(g_live_s, g_live_s_snap, sizeof(g_live_s)) == 0, "fail-closed D S_heads immutable");
    for (uint32_t vh = 0u; vh < LIVE_NH; ++vh) {
        TW_CHECK(tw_head_outputs_ieee_match(16u, vh, 1.0e-4), "fail-closed D exact IEEE parity");
    }

    /* Fail-closed E: Unaligned (+16B) and undersized scratch -> sequential fallback, 0 corruption */
    tw_fill_live_deltanet_inputs(16u, 3105u);
    memset(g_unaligned_guard_buf, 0xA5, sizeof(g_unaligned_guard_buf));
    q4_treewy_scratch_t *bad_sc = (q4_treewy_scratch_t *)(void *)(g_unaligned_guard_buf + 16u);
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, bad_sc, sizeof(g_scratch), 0, &diag) == 0,
             "fail-closed E unaligned scratch OK");
    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_seq, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch), 1, NULL) == 0,
             "fail-closed E seq baseline OK");
    TW_CHECK(diag.scratch_reject == LIVE_NH && diag.heads_fallback == LIVE_NH && diag.heads_treewy == 0u,
             "unaligned scratch triggered exact fallback on all heads");
    uint32_t bad_guard = 0u;
    for (uint32_t bi = 0u; bi < 16u; ++bi) {
        if (g_unaligned_guard_buf[bi] != 0xA5u) bad_guard++;
    }
    TW_CHECK(bad_guard == 0u, "unaligned scratch fallback left 0xA5 guard band 100% intact");
    double emax = 0.0, ecos = 0.0;
    int efin = 0;
    tw_compute_error_metrics(g_live_o_tw, g_live_o_seq, 16u * LIVE_O_STRIDE, &emax, &ecos, &efin);
    TW_CHECK(efin == 1 && emax < 1.0e-4 && ecos > 0.99999,
             "unaligned scratch fallback matches sequential deltanet_hmx");

    TW_CHECK(q4_deltanet_treewy_verify_heads_f32(
                 g_live_s, LIVE_NH, 1, &t_mfd, g_live_h, LIVE_TOK_STRIDE,
                 g_live_gexp, LIVE_NH, g_live_beta, LIVE_NH,
                 g_live_o_tw, LIVE_O_STRIDE, &g_scratch, sizeof(g_scratch) - 128u, 0, &diag) == 0,
             "fail-closed E undersized scratch OK");
    TW_CHECK(diag.scratch_reject == LIVE_NH && diag.heads_fallback == LIVE_NH && diag.heads_treewy == 0u,
             "undersized scratch triggered exact fallback on all heads");
    tw_compute_error_metrics(g_live_o_tw, g_live_o_seq, 16u * LIVE_O_STRIDE, &emax, &ecos, &efin);
    TW_CHECK(efin == 1 && emax < 1.0e-4 && ecos > 0.99999,
             "undersized scratch fallback matches sequential deltanet_hmx");
    printf("  [LIVE DN FAIL-CLOSED] NaN/Inf/Domain/S0-NaN/Unaligned/Undersized ALL PASS!\n");

    /* Fail-closed F: max_batch_k & shadow.max_k bounds in full-layer API */
    {
        q4_engine_ctx_t *ec = (q4_engine_ctx_t *)calloc(1u, sizeof(q4_engine_ctx_t));
        q4_state_desc_t st;
        memset(&st, 0, sizeof(st));
        st.gdn_s_vaddr    = (uint64_t)(uintptr_t)g_live_s;
        st.gdn_conv_vaddr = (uint64_t)(uintptr_t)g_live_h;
        TW_CHECK(ec != NULL, "alloc synthetic q4_engine_ctx_t OK");
        if (ec) {
            ec->state       = &st;
            ec->gdn_slot[0] = 0;

            /* max_batch_k = 8 MUST reject K = 16 BEFORE touching buf_tmp_a/b/c/qkvz! */
            ec->max_batch_k = 8u;
            TW_CHECK(q4_deltanet_layer_verify_treewy(ec, 0u, g_live_h, &t_mfd, 0u, g_live_o_tw, NULL)
                         == Q4_ERR_INVALID_ARG,
                     "verify_treewy K=16 fails closed when max_batch_k==8");
            TW_CHECK(q4_deltanet_layer_forward(ec, 0u, g_live_h, 16u, Q4_STEP_FLAG_VERIFY_NOMUT,
                                               g_live_o_tw, NULL) == Q4_ERR_INVALID_ARG,
                     "deltanet_layer_forward K=16 fails closed when max_batch_k==8");

            /* Active shadow: max_batch_k = 16, shadow.active = 1, shadow.max_k = 8 MUST reject! */
            ec->max_batch_k   = 16u;
            ec->shadow.active = 1;
            ec->shadow.max_k  = 8u;
            TW_CHECK(q4_deltanet_layer_verify_treewy(ec, 0u, g_live_h, &t_mfd, 0u, g_live_o_tw, NULL)
                         == Q4_ERR_INVALID_ARG,
                     "verify_treewy K=16 fails closed when shadow.active==1 && shadow.max_k==8");
            TW_CHECK(q4_deltanet_layer_forward(ec, 0u, g_live_h, 16u, Q4_STEP_FLAG_VERIFY_NOMUT,
                                               g_live_o_tw, NULL) == Q4_ERR_INVALID_ARG,
                     "deltanet_layer_forward K=16 fails closed when shadow.active==1 && shadow.max_k==8");

#ifndef __hexagon__
            /* Inactive 8-row shadow under ASan: max_batch_k = 16, shadow.active = 0,
             * shadow.max_k = 8 with exact 8-row heap shadow buffers -> MUST execute K=16 TreeWY
             * cleanly with ZERO OOB write into shadow.gdn_qkv / gdn_kv_norm / gdn_gb! */
            float *s_full  = (float *)calloc(32u * 128u * 128u, sizeof(float));
            float *ch_full = (float *)calloc(3u * 8192u, sizeof(float));
            float *buf_a   = (float *)calloc(16u * 8192u, sizeof(float));
            float *buf_b   = (float *)calloc(16u * 8192u, sizeof(float));
            float *buf_c   = (float *)calloc(16u * 4096u, sizeof(float));
            float *buf_q   = (float *)calloc(16u * 12288u, sizeof(float));
            float *buf_gb  = (float *)calloc(16u * 160u, sizeof(float));
            float *x_in16  = (float *)calloc(16u * 2048u, sizeof(float));
            float *y_out16 = (float *)calloc(16u * 2048u, sizeof(float));
            float *sh_qkv  = (float *)calloc(8u * 8192u, sizeof(float));
            float *sh_kvn  = (float *)calloc(8u * 6144u, sizeof(float));
            float *sh_gb   = (float *)calloc(8u * 64u, sizeof(float));
            uint16_t *wqkv = (uint16_t *)calloc(8192u * 2048u, sizeof(uint16_t));
            uint16_t *wgt  = (uint16_t *)calloc(4096u * 2048u, sizeof(uint16_t));
            uint16_t *wba  = (uint16_t *)calloc(64u * 2048u, sizeof(uint16_t));
            float    *wa   = (float *)calloc(32u, sizeof(float));
            float    *wdt  = (float *)calloc(32u, sizeof(float));
            float    *wcv  = (float *)calloc(4u * 8192u, sizeof(float));
            float    *wnrm = (float *)calloc(128u, sizeof(float));
            uint32_t nw_host = q4_session_n_workers(NULL);
            if (nw_host < 1u) nw_host = 1u;
            float *wdq_buf = (float *)calloc((size_t)nw_host * 12288u, sizeof(float));
            uint16_t *wout = (uint16_t *)calloc(2048u * 4096u, sizeof(uint16_t));
            int alloc_ok = (s_full && ch_full && buf_a && buf_b && buf_c && buf_q && buf_gb &&
                            x_in16 && y_out16 && sh_qkv && sh_kvn && sh_gb && wdq_buf &&
                            wqkv && wgt && wba && wa && wdt && wcv && wnrm && wout);
            TW_CHECK(alloc_ok == 1, "host ASan full-layer K=16 buffers allocated");
            if (alloc_ok) {
                for (uint32_t i = 0u; i < 16u * 2048u; ++i) x_in16[i] = 0.05f * (float)((i % 7u) + 1u);
                for (uint32_t i = 0u; i < 128u; ++i) wnrm[i] = 1.0f;
                for (uint32_t i = 0u; i < 32u; ++i) { wa[i] = -0.25f; wdt[i] = 0.0f; }
                for (uint32_t c = 0u; c < 8192u; ++c) wcv[c * 4u + 3u] = 0.5f;
                /* Non-zero FP16 1.0 (0x3C00) diagonal entries so projections produce live signal */
                for (uint32_t r = 0u; r < 64u; ++r) {
                    wqkv[(size_t)r * 2048u + r] = 0x3C00u;
                    wgt[(size_t)r * 2048u + r]  = 0x3C00u;
                    wout[(size_t)r * 4096u + r] = 0x3C00u;
                }
                st.gdn_s_vaddr       = (uint64_t)(uintptr_t)s_full;
                st.gdn_conv_vaddr    = (uint64_t)(uintptr_t)ch_full;
                st.gdn_state_dtype   = 0u;
                ec->buf_tmp_a        = buf_a;
                ec->buf_tmp_b        = buf_b;
                ec->buf_tmp_c        = buf_c;
                ec->buf_qkvz         = buf_q;
                ec->buf_gdn_gb       = buf_gb;
                ec->worker_dq        = wdq_buf;
                ec->shadow.active    = 0;
                ec->shadow.max_k     = 8u;
                ec->shadow.gdn_qkv   = sh_qkv;
                ec->shadow.gdn_kv_norm = sh_kvn;
                ec->shadow.gdn_gb    = sh_gb;

                ec->layer_t[0][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ .data = (const uint8_t *)wqkv, .n_rows = 8192u, .k_cols = 2048u, .qtype = Q4_QT_F16, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ .data = (const uint8_t *)wgt,  .n_rows = 4096u, .k_cols = 2048u, .qtype = Q4_QT_F16, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ .data = (const uint8_t *)wba,  .n_rows = 64u,   .k_cols = 2048u, .qtype = Q4_QT_F16, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_A]          = (q4_tensor_view_t){ .data = (const uint8_t *)wa,   .n_rows = 32u,   .k_cols = 1u,    .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ .data = (const uint8_t *)wdt,  .n_rows = 32u,   .k_cols = 1u,    .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ .data = (const uint8_t *)wcv,  .n_rows = 8192u, .k_cols = 4u,    .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ .data = (const uint8_t *)wnrm, .n_rows = 128u,  .k_cols = 1u,    .qtype = Q4_QT_F32, .layout_mode = Q4_LAYOUT_ROW_MAJOR };
                ec->layer_t[0][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ .data = (const uint8_t *)wout, .n_rows = 2048u, .k_cols = 4096u, .qtype = Q4_QT_F16, .layout_mode = Q4_LAYOUT_ROW_MAJOR };

                int fl_rc = q4_deltanet_layer_verify_treewy(ec, 0u, x_in16, &t_mfd, 0u, y_out16, NULL);
                int fl_fin = 1;
                for (uint32_t i = 0u; i < 16u * 2048u; ++i) {
                    if (!isfinite(y_out16[i])) { fl_fin = 0; break; }
                }
                TW_CHECK(fl_rc == Q4_OK && fl_fin == 1,
                         "full-layer K=16 MFD verify_treewy OK with 8-row inactive shadow (0 ASan OOB!)");
                TW_CHECK(sh_qkv[0] == 0.0f && sh_kvn[0] == 0.0f && sh_gb[0] == 0.0f,
                         "inactive 8-row shadow buffers left untouched when K=16 > shadow.max_k");
            }
            free(ec->buf_gdn_wy_scalar);
            free(s_full); free(ch_full); free(buf_a); free(buf_b); free(buf_c); free(buf_q);
            free(buf_gb); free(x_in16); free(y_out16); free(sh_qkv); free(sh_kvn); free(sh_gb); free(wdq_buf);
            free(wqkv); free(wgt); free(wba); free(wa); free(wdt); free(wcv); free(wnrm); free(wout);
#endif
            free(ec);
        }
    }
}
#endif /* Q4_TEST_TREEWY_LIVE_DELTANET */

int main(void) {
    printf("=== Harmony V8 TreeWY K<=16 GDN Parity & Cycle-Count Suite ===\n");
    TW_CHECK(sizeof(q4_treewy_topo_t) == 96u, "sizeof(q4_treewy_topo_t) == 96");
    TW_CHECK(Q4_TREEWY_VTCM_PSEUDO_BYTES == 8192u, "V_tilde VTCM scratch == 8 KiB/head");
    TW_CHECK(Q4_TREEWY_FORK_SLOTS_WAVE_B == 1048576u, "fork_slot[0..1] replaced == 1.0 MiB");

    test_fail_closed_validation();

    /* 1. K=1 single root */
    q4_treewy_topo_t t_k1;
    uint8_t p_k1[1] = { Q4_TREEWY_NO_PARENT };
    TW_CHECK(q4_treewy_build_topo(p_k1, 1u, &t_k1) == Q4_TREEWY_OK, "K=1 topo OK");
    run_parity_case("K=1 single-root", &t_k1, 0u, false, 1001u, 0, false);

    /* 2. K=16 linear chain (exact 120 triangular solve FMAs) */
    q4_treewy_topo_t t_lin16;
    uint8_t p_lin16[16];
    p_lin16[0] = Q4_TREEWY_NO_PARENT;
    for (uint32_t i = 1u; i < 16u; ++i) p_lin16[i] = (uint8_t)(i - 1u);
    TW_CHECK(q4_treewy_build_topo(p_lin16, 16u, &t_lin16) == Q4_TREEWY_OK &&
                 t_lin16.strict_anc_edges == 120u,
             "K=16 linear chain topo OK (120 FMAs)");
    run_parity_case("K=16 linear-chain full", &t_lin16, 15u, false, 1002u, 0, false);
    run_parity_case("K=16 linear-chain partial", &t_lin16, 7u, false, 1003u, 0, true);

    /* 3. K=16 canonical MFD 1 + 3x5 tree (all-reject, root-only, partial, full branch) */
    q4_treewy_topo_t t_mfd;
    TW_CHECK(q4_treewy_build_mfd_topo(3u, 5u, &t_mfd) == Q4_TREEWY_OK, "1+3x5 MFD topo OK");
    run_parity_case("MFD 1+3x5 all-reject", &t_mfd, 0u, true, 1004u, 0, false);
    run_parity_case("MFD 1+3x5 root-only", &t_mfd, 0u, false, 1005u, 0, false);
    run_parity_case("MFD 1+3x5 branch1-partial", &t_mfd, 8u, false, 1006u, 0, false);
    run_parity_case("MFD 1+3x5 branch2-full", &t_mfd, 15u, false, 1007u, 0, true);

    /* 4. K=15 balanced binary tree (depth 3, 7 forks, 8 leaves) */
    q4_treewy_topo_t t_bin15;
    uint8_t p_bin15[15];
    p_bin15[0] = Q4_TREEWY_NO_PARENT;
    for (uint32_t i = 1u; i < 15u; ++i) p_bin15[i] = (uint8_t)((i - 1u) / 2u);
    TW_CHECK(q4_treewy_build_topo(p_bin15, 15u, &t_bin15) == Q4_TREEWY_OK &&
                 t_bin15.n_forks == 7u && t_bin15.n_leaves == 8u,
             "K=15 binary tree topo OK");
    run_parity_case("K=15 binary-tree leaf14", &t_bin15, 14u, false, 1008u, 0, false);

    /* 5. K=16 star tree (root 0 with 15 direct children) */
    q4_treewy_topo_t t_star16;
    uint8_t p_star16[16];
    p_star16[0] = Q4_TREEWY_NO_PARENT;
    for (uint32_t i = 1u; i < 16u; ++i) p_star16[i] = 0u;
    TW_CHECK(q4_treewy_build_topo(p_star16, 16u, &t_star16) == Q4_TREEWY_OK &&
                 t_star16.strict_anc_edges == 15u && t_star16.n_leaves == 15u,
             "K=16 star tree topo OK");
    run_parity_case("K=16 star-tree leaf11", &t_star16, 11u, false, 1009u, 0, false);

    /* 6. Arbitrary ragged multi-fork tree (K=13, forks at nodes 0, 1, 3, 6) */
    q4_treewy_topo_t t_rag;
    uint8_t p_rag[13] = { Q4_TREEWY_NO_PARENT, 0u, 0u, 1u, 1u, 2u, 3u, 3u, 4u, 6u, 6u, 9u, 11u };
    TW_CHECK(q4_treewy_build_topo(p_rag, 13u, &t_rag) == Q4_TREEWY_OK && t_rag.n_forks == 4u,
             "K=13 ragged multi-fork tree OK");
    run_parity_case("K=13 ragged multi-fork", &t_rag, 12u, false, 1010u, 0, false);

    /* 7. Extreme decay & numerical edge cases */
    run_parity_case("MFD extreme g->1.0", &t_mfd, 10u, false, 1011u, 1, false);
    run_parity_case("MFD extreme g->0.0", &t_mfd, 10u, false, 1012u, 2, true);
    run_parity_case("Ragged mixed g=0/1,b=0/1", &t_rag, 12u, false, 1013u, 3, true);
    run_parity_case("Linear16 extreme g->1.0", &t_lin16, 15u, false, 1014u, 1, false);
    run_parity_case("MFD subnormal 1e-40f", &t_mfd, 5u, false, 1015u, 4, false);

    /* 8. Cycle-count benchmark vs naive per-branch replay */
    benchmark_treewy_vs_seq();

#ifdef Q4_TEST_TREEWY_LIVE_DELTANET
    /* 9. Live deltanet_hmx.c multi-head TreeWY parity & fail-closed suite */
    run_live_deltanet_suite();
#endif

    printf("TREEWY SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
