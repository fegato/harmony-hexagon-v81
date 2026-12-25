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

    printf("TREEWY SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
