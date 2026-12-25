/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * include/q4_treewy_gdn.h - Harmony V8 TreeWY (arXiv:2608.20961) Exact K <= 16
 *                           Gated DeltaNet Tree Verification & Single-Pass
 *                           Rank-L Commit Interface
 *
 * Strictly valid ISO C11 (zero dynamic allocations, zero external dependencies
 * beyond standard C11 headers; binary-identical across LP64 ARM64/x86-64 hosts
 * and ILP32 Hexagon v79/v81/v85 cDSP).
 *
 * Mathematical Equivalence (0.000% distortion vs sequential GDN recurrence):
 *   For any ancestor-closed rooted tree T = {0, ..., K-1} (1 <= K <= 16) with
 *   parent[0] = 0xFF and parent[i] < i for i >= 1, per-node decay gamma_i in
 *   [0, 1], step size beta_i, and initial head state S_0 in R^{128 x 128}:
 *
 *     dec_root[i] = prod_{u in path(0 -> i)} gamma_u
 *     dec[i][j]   = prod_{u in path(j -> i) \ {j}} gamma_u  (1 if i == j, 0 if j !<=_T i)
 *     A_T[i][j]   = beta_i * dec[i][j] * <k_i, k_j>         (if j <_T i, else 0)
 *
 *   1. Exact unit-lower-triangular forward solve (<= 120 vector FMAs/head):
 *        (I + A_T) W = diag(beta * dec_root) K
 *        (I + A_T) U = diag(beta) V
 *   2. Single-read, zero-write sweep over S_0 (64 KiB read ONCE, 0 writes!):
 *        V_tilde = U - W S_0                 (<= 8 KiB/head VTCM vs 128 KiB fork_slot[0..1]!)
 *        O_i     = scale * (dec_root[i] * (q_i^T S_0)
 *                           + sum_{j <=_T i} dec[i][j] * <q_i, k_j> * V_tilde_j)
 *   3. Single-pass rank-L_acc commit along accepted path P = [p_0=0, ..., p_{L-1}=a]:
 *        S_new   = dec_root[a] * S_0 + sum_{s=0}^{L-1} (dec[a][p_s] * k_{p_s}) V_tilde_{p_s}^T
 *
 * VTCM Memory Savings:
 *   Replaces fork_slot[0..1] (2 x 512 KiB = 1.0 MiB VTCM across an 8-head wave)
 *   with <= 8 KiB/head V_tilde (64 KiB across an 8-head wave -> frees ~960 KiB..1.0 MiB VTCM).
 */
#ifndef Q4_TREEWY_GDN_H
#define Q4_TREEWY_GDN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define Q4_TREEWY_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_TREEWY_ALIGNAS(n)               alignas(n)
extern "C" {
#else
#define Q4_TREEWY_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_TREEWY_ALIGNAS(n)               _Alignas(n)
#endif

/* =========================================================================
 * 1. Constants & Status Codes
 * ========================================================================= */

#define Q4_TREEWY_MAX_K               16u          /* Exact HMX M=16 cliff (e.g. 1 + 3x5 MFD) */
#define Q4_TREEWY_HEAD_DIM            128u         /* Qwen4-35B-A3B GDN d_k = d_v = 128 */
#define Q4_TREEWY_STATE_FLOATS        (Q4_TREEWY_HEAD_DIM * Q4_TREEWY_HEAD_DIM) /* 16,384 */
#define Q4_TREEWY_STATE_BYTES         (Q4_TREEWY_STATE_FLOATS * 4u)             /* 64 KiB */
#define Q4_TREEWY_VTCM_PSEUDO_BYTES   (Q4_TREEWY_MAX_K * Q4_TREEWY_HEAD_DIM * 4u) /* 8 KiB/head */
#define Q4_TREEWY_FORK_SLOTS_WAVE_B   (2u * 8u * Q4_TREEWY_STATE_BYTES)         /* 1.0 MiB saved */
#define Q4_TREEWY_MAX_TRI_FMAS        120u         /* K*(K-1)/2 = 16*15/2 = 120 max FMAs/head */
#define Q4_TREEWY_NO_PARENT           0xFFu
#define Q4_TREEWY_SCALE_DEFAULT       0.08838834764831845f /* 1 / sqrt(128) */

#define Q4_TREEWY_OK                  0
#define Q4_TREEWY_ERR_INVALID_ARG     (-1)
#define Q4_TREEWY_ERR_BAD_TREE        (-2)
#define Q4_TREEWY_ERR_BAD_PATH        (-3)
#define Q4_TREEWY_ERR_NONFINITE       (-4)

/* Non-breaking Q4_OP_PING capability bit advertised by libq4_dsp_skel (disjoint from bits 0..26). */
#ifndef Q4_DSP_CAP_TREEWY_GDN
#define Q4_DSP_CAP_TREEWY_GDN         (1u << 27)
#endif

/* =========================================================================
 * 2. ABI-Fixed Tree Topology, Per-Worker Scratch & Telemetry Structures
 * ========================================================================= */

typedef struct q4_treewy_topo_s {
    uint8_t  k;                                /* @0   Active node count (1..16) */
    uint8_t  max_depth;                        /* @1   Max root-to-leaf depth (0..15) */
    uint8_t  n_forks;                          /* @2   Number of nodes with out_deg >= 2 */
    uint8_t  n_leaves;                         /* @3   Number of nodes with out_deg == 0 */
    uint16_t strict_anc_edges;                 /* @4   Count of (i, j) with j <_T i (<= 120) */
    uint16_t reserved0;                        /* @6   Explicit pad */
    uint8_t  parent[Q4_TREEWY_MAX_K];          /* @8   parent[0]=0xFF; parent[i]<i for i<k */
    uint8_t  depth[Q4_TREEWY_MAX_K];           /* @24  depth[0]=0; depth[i]=depth[parent[i]]+1 */
    uint8_t  out_deg[Q4_TREEWY_MAX_K];         /* @40  Direct child count of node i */
    uint16_t anc_mask[Q4_TREEWY_MAX_K];        /* @56  Bit j set iff j <=_T i (self + ancestors) */
    uint8_t  pad[8];                           /* @88..95 */
} q4_treewy_topo_t;

Q4_TREEWY_STATIC_ASSERT(sizeof(q4_treewy_topo_t) == 96u,
                        "q4_treewy_topo_t must be exact 96 bytes (LP64/ILP32 ABI parity)");

typedef struct q4_treewy_stats_s {
    uint32_t k;                  /* Verified tree size K in [1..16] */
    uint32_t tri_solve_fmas;     /* Exact strict-ancestor triangular solve steps (<= 120) */
    uint32_t s0_reads;           /* Exact number of full 64 KiB S_0 reads (1 for verify, 1 for commit) */
    uint32_t s0_writes;          /* Exact number of full 64 KiB S_0 writes (0 for verify, 1 for commit) */
    uint32_t vtcm_pseudo_bytes;  /* Persistent V_tilde scratch bytes (k * 128 * 4 <= 8192 B) */
    uint32_t accept_len;         /* Committed path length (populated by commit) */
} q4_treewy_stats_t;

Q4_TREEWY_STATIC_ASSERT(sizeof(q4_treewy_stats_t) == 24u,
                        "q4_treewy_stats_t must be exact 24 bytes");

/* Caller-owned 128B-aligned per-worker scratch workspace (zero malloc, zero huge C stack frames!).
 * Only `v_tilde[k][128]` (<= 8 KiB/head) is retained between verify and commit. */
typedef struct q4_treewy_scratch_s {
    Q4_TREEWY_ALIGNAS(128) float v_tilde[Q4_TREEWY_MAX_K][Q4_TREEWY_HEAD_DIM];  /* 8 KiB */
    Q4_TREEWY_ALIGNAS(128) float w_mat[Q4_TREEWY_MAX_K][Q4_TREEWY_HEAD_DIM];    /* 8 KiB */
    Q4_TREEWY_ALIGNAS(128) float q_scaled[Q4_TREEWY_MAX_K][Q4_TREEWY_HEAD_DIM]; /* 8 KiB */
    Q4_TREEWY_ALIGNAS(128) float k_buf[Q4_TREEWY_MAX_K][Q4_TREEWY_HEAD_DIM];    /* 8 KiB */
    Q4_TREEWY_ALIGNAS(128) float o_buf[Q4_TREEWY_MAX_K][Q4_TREEWY_HEAD_DIM];    /* 8 KiB */
    float dec_root[Q4_TREEWY_MAX_K];
    float dec_ij[Q4_TREEWY_MAX_K][Q4_TREEWY_MAX_K];
    float a_mat[Q4_TREEWY_MAX_K][Q4_TREEWY_MAX_K];
    float qk_w[Q4_TREEWY_MAX_K][Q4_TREEWY_MAX_K];
} q4_treewy_scratch_t;

/* =========================================================================
 * 3. Tree Topology Builders & Validators
 * ========================================================================= */

/* Validate parent[0..k-1] fail-closed (1 <= k <= 16, parent[0] == 0xFF, parent[i] < i)
 * and populate depth[], out_deg[], anc_mask[], strict_anc_edges, max_depth, n_forks, n_leaves. */
int q4_treewy_build_topo(const uint8_t *parent, uint32_t k, q4_treewy_topo_t *out_topo);

/* Build a symmetric M-branch x depth-d MFD tree rooted at node 0 (K = 1 + M*d <= 16).
 * Canonical MFD layout: M=3, d=5 -> K=16 (node 0 = anchor; branch m = slots 1+m*d .. (m+1)*d). */
int q4_treewy_build_mfd_topo(uint32_t n_branches, uint32_t branch_depth, q4_treewy_topo_t *out_topo);

/* Build a linear-chain topology of length k in [1..16] (parent[0]=0xFF, parent[i]=i-1). */
int q4_treewy_build_linear_topo(uint32_t k, q4_treewy_topo_t *out_topo);

/* Extract exact root-to-node path [0, ..., node_idx] in root-first order. */
int q4_treewy_extract_path(const q4_treewy_topo_t *topo,
                           uint8_t node_idx,
                           uint8_t out_path[Q4_TREEWY_MAX_K],
                           uint32_t *out_len);

/* =========================================================================
 * 4. TreeWY Exact K <= 16 GDN Tree Verification & Rank-L Commit API
 * ========================================================================= */

/* Non-mutating TreeWY tree verification for one 128x128 GDN value head:
 *   - Reads `S0` (64 KiB) EXACTLY ONCE and performs ZERO writes to `S0`.
 *   - Computes ALL K <= 16 node outputs into `o_out` (if non-NULL; row stride `o_stride` floats).
 *   - Writes exact pseudo-values `V_tilde[0..K-1]` (K * 128 floats <= 8 KiB) into `scratch->v_tilde`
 *     and optionally copies them into `v_tilde_out` (if non-NULL, contiguous [K, 128]).
 *   - Input strides (`q_stride`, `k_stride`, `v_stride`, `g_stride`, `b_stride`, `o_stride`) are
 *     in float elements between consecutive tree nodes t and t+1 (0 defaults to 128 for vectors,
 *     1 for scalars).
 *   - `scratch` MUST be 128-byte aligned (fails closed with Q4_TREEWY_ERR_INVALID_ARG
 *     otherwise so Hexagon HVX aligned vmem accesses can never mask/corrupt memory).
 *   - `g_exp[t * g_stride]` is the multiplicative decay gamma_t in [0, 1] (matches dn_head_step_f32).
 *   - `out_scale` <= 0.0f defaults to Q4_TREEWY_SCALE_DEFAULT (1 / sqrt(128)). */
int q4_treewy_verify_head_f32(const float *S0,
                              const q4_treewy_topo_t *topo,
                              const float *q, uint32_t q_stride,
                              const float *k, uint32_t k_stride,
                              const float *v, uint32_t v_stride,
                              const float *g_exp, uint32_t g_stride,
                              const float *beta, uint32_t b_stride,
                              float out_scale,
                              float *o_out, uint32_t o_stride,
                              float *v_tilde_out,
                              q4_treewy_scratch_t *scratch,
                              q4_treewy_stats_t *out_stats);

/* Convenience wrapper accepting log-decays `gate_log` (<= 0, including -inf -> gamma=0)
 * instead of multiplicative `g_exp`. */
int q4_treewy_verify_head_log_f32(const float *S0,
                                  const q4_treewy_topo_t *topo,
                                  const float *q, uint32_t q_stride,
                                  const float *k, uint32_t k_stride,
                                  const float *v, uint32_t v_stride,
                                  const float *gate_log, uint32_t g_stride,
                                  const float *beta, uint32_t b_stride,
                                  float out_scale,
                                  float *o_out, uint32_t o_stride,
                                  float *v_tilde_out,
                                  q4_treewy_scratch_t *scratch,
                                  q4_treewy_stats_t *out_stats);

/* Exact single-pass rank-L_acc commit along accepted path `accept_path[0..accept_len-1]`:
 *   - `accept_len == 0`: clean no-op (all-reject: S untouched, 0 reads / 0 writes).
 *   - `1 <= accept_len <= topo->k`: validates `accept_path[0] == 0` and exact parent chain,
 *     then updates `S` in-place via ONE read + ONE write pass over the 64 KiB head state:
 *       S <- dec_root(a) * S + sum_{s=0}^{L-1} (dec(a, p_s) * k_{p_s}) * v_tilde_{p_s}^T
 *   - `v_tilde` is the [K, 128] (<= 8 KiB) pseudo-value matrix computed by `q4_treewy_verify_head_f32`
 *     (e.g., `&scratch->v_tilde[0][0]` or caller's saved `v_tilde_out`). */
int q4_treewy_commit_path_f32(float *S,
                              const q4_treewy_topo_t *topo,
                              const uint8_t *accept_path,
                              uint32_t accept_len,
                              const float *k, uint32_t k_stride,
                              const float *g_exp, uint32_t g_stride,
                              const float *v_tilde,
                              q4_treewy_stats_t *out_stats);

/* =========================================================================
 * 5. Exact Step-by-Step Sequential Reference (Parity & Speedup Baseline)
 * ========================================================================= */

/* Exact per-node sequential GDN recurrence (matching dsp/deltanet_hmx.c:dn_head_step_f32
 * line-for-line) with explicit branch state replay. Used to prove numerical parity
 * (max_abs_diff < 1e-5, cos > 0.999999) and measure Hexagon pcycle speedup of TreeWY.
 * `state_work` must hold at least `topo->k * 16384` floats (K x 64 KiB) to store per-node
 * states along all branches cleanly without fork-depth limits. */
int q4_treewy_ref_seq_verify_and_commit_f32(float *S_inout,
                                            const q4_treewy_topo_t *topo,
                                            const float *q, uint32_t q_stride,
                                            const float *k, uint32_t k_stride,
                                            const float *v, uint32_t v_stride,
                                            const float *g_exp, uint32_t g_stride,
                                            const float *beta, uint32_t b_stride,
                                            float out_scale,
                                            const uint8_t *accept_path,
                                            uint32_t accept_len,
                                            float *o_out, uint32_t o_stride,
                                            float *state_work);

/* =========================================================================
 * 6. Live deltanet_hmx.c Multi-Head TreeWY Dispatch & Fail-Closed Diagnostics
 * ========================================================================= */

typedef struct q4_deltanet_treewy_diag_s {
    uint32_t heads_treewy;    /* Heads executed via live TreeWY (1R/0W of S_0) */
    uint32_t heads_fallback;  /* Heads failed closed to exact sequential deltanet_hmx */
    uint32_t nonfinite_in;    /* Heads rejected pre-call on NaN/Inf or out-of-range decay */
    uint32_t nonfinite_out;   /* Heads rejected post-call on NaN/Inf output or V_tilde */
    uint32_t scratch_reject;  /* Calls rejected for NULL, unaligned (<128B), or undersized scratch */
    uint32_t scratch_bytes;   /* Aligned scratch stride used per worker */
} q4_deltanet_treewy_diag_t;

Q4_TREEWY_STATIC_ASSERT(sizeof(q4_deltanet_treewy_diag_t) == 24u,
                        "q4_deltanet_treewy_diag_t must be exact 24 bytes");

/* Live multi-head GDN TreeWY verifier (implemented in dsp/deltanet_hmx.c):
 *   - Non-mutating across all `n_heads_v` (1..32) value heads of `S_heads[n_heads_v, 128, 128]`.
 *   - Enforces 128-byte scratch alignment, exact scratch byte budget, and pre/post NaN/Inf
 *     finiteness checks; on ANY failure (or `use_ref != 0`), fails closed cleanly to exact
 *     sequential `deltanet_hmx` recurrence so zero silent corruption is possible.
 *   - `h_norm` has layout [K, tok_stride] with q at [0..2047], k at [2048..4095], v at [4096..8191].
 *   - `g_exp` and `beta` have layout [K, g_stride] / [K, b_stride] (>= n_heads_v per token).
 *   - `o_out` has layout [K, o_stride] (>= n_heads_v * 128 floats per token). */
int q4_deltanet_treewy_verify_heads_f32(const float *S_heads,
                                        uint32_t n_heads_v,
                                        int grouped_heads,
                                        const q4_treewy_topo_t *topo,
                                        const float *h_norm,
                                        uint32_t tok_stride,
                                        const float *g_exp,
                                        uint32_t g_stride,
                                        const float *beta,
                                        uint32_t b_stride,
                                        float *o_out,
                                        uint32_t o_stride,
                                        q4_treewy_scratch_t *scratch,
                                        size_t scratch_bytes,
                                        int use_ref,
                                        q4_deltanet_treewy_diag_t *out_diag);

/* Forward declarations for engine-level full-layer TreeWY entrypoint (defined in dsp/deltanet_hmx.c). */
struct q4_engine_ctx_s;
struct q4_prof_s;

/* Full-layer GDN non-mutating K=2..16 TreeWY verification entrypoint (supports linear chains
 * and arbitrary rooted trees such as 1+3x5 MFD). Fails closed on invalid topo/batch_k/shadow
 * bounds and falls back to exact sequential deltanet_hmx per head on NaN/Inf or bad scratch. */
int q4_deltanet_layer_verify_treewy(struct q4_engine_ctx_s *ctx,
                                    uint32_t layer_id,
                                    const float *x_in,
                                    const q4_treewy_topo_t *topo,
                                    uint32_t step_flags,
                                    float *y_out,
                                    struct q4_prof_s *prof);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TREEWY_GDN_H */
