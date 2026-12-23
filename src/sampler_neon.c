/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * sampler_neon.c - 248K-vocab ARM64 NEON direct-logits Top-K + fused penalties
 *
 * Clean-room C11 + ARMv8.2-A NEON implementation:
 *   - Uses strictly base ARMv8.2-A NEON intrinsics (no i8mm/SVE required) so both
 *     q4-npu (-march=armv8.4-a+...) and libharmony_engine.so (-march=armv8.2-a+...)
 *     compile with 0 warnings.
 *   - Exact set-partition theorem: let P be the <=256 unique recent penalized tokens
 *     and U = {0..V-1} \ P. Then TopK(U u P) == TopK(TopK(U) u P) and
 *     argmax(U u P) == max(argmax(U), argmax(P)) with strict (val DESC, id ASC)
 *     canonical tie-breaking!
 *   - Bulk pass over U runs 16-wide (4x4 float32x4_t) vmaxnmq_f32 + vcgtq_f32
 *     block-skip, touching the min-heap only on the rare blocks exceeding thresh.
 */
#include "sampler_neon.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_HAVE_SAMPLER_NEON 1
#else
#define Q4_HAVE_SAMPLER_NEON 0
#endif

#define Q4_PEN_MAX_UNIQ  256u
#define Q4_PEN_HT_SIZE   512u
#define Q4_PEN_HT_MASK   (Q4_PEN_HT_SIZE - 1u)

typedef struct pen_table {
    size_t   n_uniq;
    int32_t  ids[Q4_PEN_MAX_UNIQ];
    uint32_t counts[Q4_PEN_MAX_UNIQ];
    float    vals[Q4_PEN_MAX_UNIQ];
    int32_t  ht_id[Q4_PEN_HT_SIZE];   /* -1 = empty */
    uint16_t ht_idx[Q4_PEN_HT_SIZE];  /* index into ids[] */
    uint64_t bloom[8];                /* 512-bit L1 bloom filter (1 cache line) */
} pen_table_t;

static inline uint32_t pen_hash(int32_t id) {
    uint32_t x = (uint32_t)id;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

static inline float apply_penalty_scalar(float v, uint32_t cnt,
                                         float rep_pen, float pres_pen, float freq_pen) {
    if (isnan(v)) return -FLT_MAX;
    if (rep_pen != 1.0f && rep_pen > 0.0f) {
        v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
    }
    if (pres_pen != 0.0f) {
        v -= pres_pen;
    }
    if (freq_pen != 0.0f) {
        v -= freq_pen * (float)cnt;
    }
    return isnan(v) ? -FLT_MAX : v;
}

static inline bool penalty_cfg_active(const q4_neon_penalty_cfg_t *pcfg,
                                      const int32_t *recent, size_t n_recent) {
    if (!pcfg || !recent || n_recent == 0u) return false;
    bool has_rep  = (pcfg->repetition_penalty != 1.0f && pcfg->repetition_penalty > 0.0f);
    bool has_pres = (pcfg->presence_penalty != 0.0f);
    bool has_freq = (pcfg->frequency_penalty != 0.0f);
    return has_rep || has_pres || has_freq;
}

static void pen_table_build(pen_table_t *pt,
                            const float *logits, size_t vocab,
                            const q4_neon_penalty_cfg_t *pcfg,
                            const int32_t *recent, size_t n_recent) {
    pt->n_uniq = 0u;
    memset(pt->bloom, 0, sizeof(pt->bloom));
    for (size_t i = 0u; i < Q4_PEN_HT_SIZE; i++) pt->ht_id[i] = -1;

    if (!penalty_cfg_active(pcfg, recent, n_recent)) return;

    size_t start = 0u;
    if (pcfg->rep_window > 0 && n_recent > (size_t)pcfg->rep_window) {
        start = n_recent - (size_t)pcfg->rep_window;
    }

    /* Iterate newest-to-oldest so the Q4_PEN_MAX_UNIQ (256) cap always retains
     * the 256 most recent unique tokens while keeping exact counts across [start, n_recent). */
    for (size_t i = n_recent; i-- > start; ) {
        int32_t id = recent[i];
        if (id < 0 || (size_t)id >= vocab) continue;
        uint32_t h = pen_hash(id) & Q4_PEN_HT_MASK;
        while (pt->ht_id[h] != -1 && pt->ht_id[h] != id) {
            h = (h + 1u) & Q4_PEN_HT_MASK;
        }
        if (pt->ht_id[h] == id) {
            pt->counts[pt->ht_idx[h]]++;
        } else if (pt->n_uniq < Q4_PEN_MAX_UNIQ) {
            uint16_t idx = (uint16_t)pt->n_uniq++;
            pt->ids[idx]    = id;
            pt->counts[idx] = 1u;
            pt->ht_id[h]    = id;
            pt->ht_idx[h]   = idx;
            uint32_t b = pen_hash(id) & 511u;
            pt->bloom[b >> 6u] |= (1ULL << (b & 63u));
        }
    }

    for (size_t j = 0u; j < pt->n_uniq; j++) {
        pt->vals[j] = apply_penalty_scalar(logits[pt->ids[j]], pt->counts[j],
                                           pcfg->repetition_penalty,
                                           pcfg->presence_penalty,
                                           pcfg->frequency_penalty);
    }
}

static inline bool pen_table_contains(const pen_table_t *pt, int32_t id) {
    uint32_t b = pen_hash(id) & 511u;
    if (((pt->bloom[b >> 6u] >> (b & 63u)) & 1ULL) == 0ULL) return false;
    uint32_t h = pen_hash(id) & Q4_PEN_HT_MASK;
    while (pt->ht_id[h] != -1) {
        if (pt->ht_id[h] == id) return true;
        h = (h + 1u) & Q4_PEN_HT_MASK;
    }
    return false;
}

/* Min-heap comparator: returns true if `a` is WORSE than `b` under canonical (val DESC, id ASC).
 * Putting the WORST of the top-K at heap[0] guarantees exact canonical tie-breaking! */
static inline bool cand_is_worse(q4_neon_cand_t a, q4_neon_cand_t b) {
    return (a.val < b.val) || (a.val == b.val && a.id > b.id);
}

static inline bool cand_is_better(float val, int32_t id, q4_neon_cand_t cur) {
    return (val > cur.val) || (val == cur.val && id < cur.id);
}

static inline void heap_sift_down(q4_neon_cand_t *h, size_t n, size_t idx) {
    for (;;) {
        size_t l = idx * 2u + 1u;
        size_t r = l + 1u;
        size_t w = idx;
        if (l < n && cand_is_worse(h[l], h[w])) w = l;
        if (r < n && cand_is_worse(h[r], h[w])) w = r;
        if (w == idx) break;
        q4_neon_cand_t tmp = h[idx];
        h[idx] = h[w];
        h[w] = tmp;
        idx = w;
    }
}

static int cmp_neon_cand_desc(const void *pa, const void *pb) {
    const q4_neon_cand_t *a = (const q4_neon_cand_t *)pa;
    const q4_neon_cand_t *b = (const q4_neon_cand_t *)pb;
    if (a->val > b->val) return -1;
    if (a->val < b->val) return 1;
    return (a->id < b->id) ? -1 : ((a->id > b->id) ? 1 : 0);
}

static inline void heap_push_or_replace(q4_neon_cand_t *heap, size_t k,
                                        size_t *fill, bool *heapified,
                                        float *thresh, float v, int32_t id) {
    if (*fill < k) {
        heap[*fill].val = v;
        heap[*fill].id  = id;
        (*fill)++;
        if (*fill == k) {
            for (size_t hi = k / 2u; hi > 0u; hi--) heap_sift_down(heap, k, hi - 1u);
            *thresh    = heap[0].val;
            *heapified = true;
        }
    } else if (cand_is_better(v, id, heap[0])) {
        heap[0].val = v;
        heap[0].id  = id;
        heap_sift_down(heap, k, 0u);
        *thresh = heap[0].val;
    }
}

/* ============================================================================
 * 1. Exact Canonical NaN-Safe Argmax (NEON 16-wide + scalar fallback)
 * ============================================================================ */
int32_t q4_sampler_neon_argmax(const float *logits, size_t vocab) {
    if (!logits || vocab == 0u) return 0;

    float   best_v  = -FLT_MAX;
    int32_t best_id = 0;
    size_t  i       = 0u;
    bool    has_valid = false;

#if Q4_HAVE_SAMPLER_NEON
    /* Track global running max across 16 floats/iter using vmaxnmq_f32 (NaN-safe!) */
    if (vocab >= 16u) {
        /* Seed with first non-NaN if available, else -FLT_MAX */
        float32x4_t vbest = vdupq_n_f32(-FLT_MAX);
        for (; i + 16u <= vocab; i += 16u) {
            float32x4_t v0 = vld1q_f32(logits + i);
            float32x4_t v1 = vld1q_f32(logits + i + 4u);
            float32x4_t v2 = vld1q_f32(logits + i + 8u);
            float32x4_t v3 = vld1q_f32(logits + i + 12u);
            float32x4_t m01 = vmaxnmq_f32(v0, v1);
            float32x4_t m23 = vmaxnmq_f32(v2, v3);
            float32x4_t mall = vmaxnmq_f32(m01, m23);
            /* Strict > comparison: because i increases monotonically, exact ties keep
             * the earlier smaller id (matching scalar `v > best_v`)! */
            uint32x4_t gt = vcgtq_f32(mall, vbest);
            if (!has_valid || vmaxvq_u32(gt) != 0u) {
                for (size_t j = 0u; j < 16u; j++) {
                    float v = logits[i + j];
                    if (isnan(v)) continue;
                    if (!has_valid || v > best_v) {
                        best_v    = v;
                        best_id   = (int32_t)(i + j);
                        has_valid = true;
                    }
                }
                if (has_valid) vbest = vdupq_n_f32(best_v);
            }
        }
    }
#else
    /* 4x-unrolled auto-vectorizable block skip on x86_64 host */
    for (; i + 16u <= vocab; i += 16u) {
        float bmax = best_v;
        bool any_gt = !has_valid;
        for (size_t j = 0u; j < 16u; j++) {
            float v = logits[i + j];
            if (v > bmax) { any_gt = true; break; }
        }
        if (any_gt) {
            for (size_t j = 0u; j < 16u; j++) {
                float v = logits[i + j];
                if (isnan(v)) continue;
                if (!has_valid || v > best_v) {
                    best_v    = v;
                    best_id   = (int32_t)(i + j);
                    has_valid = true;
                }
            }
        }
    }
#endif

    for (; i < vocab; i++) {
        float v = logits[i];
        if (isnan(v)) continue;
        if (!has_valid || v > best_v) {
            best_v    = v;
            best_id   = (int32_t)i;
            has_valid = true;
        }
    }
    return best_id;
}

/* ============================================================================
 * 2. Exact Canonical Penalized Argmax: argmax(U u P) == max(argmax(U), argmax(P))
 * ============================================================================ */
static bool argmax_unpenalized_scan(const float *logits, size_t vocab,
                                    const pen_table_t *pt,
                                    float *out_val, int32_t *out_id) {
    float   best_v    = -FLT_MAX;
    int32_t best_id   = 0;
    bool    has_valid = false;
    size_t  i         = 0u;

#if Q4_HAVE_SAMPLER_NEON
    if (vocab >= 16u) {
        float32x4_t vbest = vdupq_n_f32(-FLT_MAX);
        for (; i + 16u <= vocab; i += 16u) {
            float32x4_t v0 = vld1q_f32(logits + i);
            float32x4_t v1 = vld1q_f32(logits + i + 4u);
            float32x4_t v2 = vld1q_f32(logits + i + 8u);
            float32x4_t v3 = vld1q_f32(logits + i + 12u);
            float32x4_t mall = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
            if (!has_valid || vmaxvq_u32(vcgtq_f32(mall, vbest)) != 0u) {
                for (size_t j = 0u; j < 16u; j++) {
                    int32_t id = (int32_t)(i + j);
                    float v = logits[id];
                    if (isnan(v)) v = -FLT_MAX;
                    if (has_valid && v <= best_v) continue;
                    if (pen_table_contains(pt, id)) continue;
                    best_v    = v;
                    best_id   = id;
                    has_valid = true;
                }
                if (has_valid) vbest = vdupq_n_f32(best_v);
            }
        }
    }
#endif
    for (; i < vocab; i++) {
        int32_t id = (int32_t)i;
        float v = logits[i];
        if (isnan(v)) v = -FLT_MAX;
        if (has_valid && v <= best_v) continue;
        if (pen_table_contains(pt, id)) continue;
        best_v    = v;
        best_id   = id;
        has_valid = true;
    }
    *out_val = best_v;
    *out_id  = best_id;
    return has_valid;
}

int32_t q4_sampler_neon_argmax_penalized(const float *logits,
                                         size_t vocab,
                                         const q4_neon_penalty_cfg_t *pcfg,
                                         const int32_t *recent,
                                         size_t n_recent) {
    if (!logits || vocab == 0u) return 0;
    if (!penalty_cfg_active(pcfg, recent, n_recent)) {
        return q4_sampler_neon_argmax(logits, vocab);
    }

    pen_table_t pt;
    pen_table_build(&pt, logits, vocab, pcfg, recent, n_recent);
    if (pt.n_uniq == 0u) {
        return q4_sampler_neon_argmax(logits, vocab);
    }

    /* Fast path (~95%+): raw argmax is NOT penalized -> it IS exact argmax(U)! */
    int32_t raw_best_id = q4_sampler_neon_argmax(logits, vocab);
    float   u_val       = -FLT_MAX;
    int32_t u_id        = 0;
    bool    has_u       = false;

    if (!pen_table_contains(&pt, raw_best_id)) {
        float rv = logits[raw_best_id];
        u_val = isnan(rv) ? -FLT_MAX : rv;
        u_id  = raw_best_id;
        has_u = true;
    } else {
        has_u = argmax_unpenalized_scan(logits, vocab, &pt, &u_val, &u_id);
    }

    q4_neon_cand_t best;
    if (has_u) {
        best.val = u_val;
        best.id  = u_id;
    } else {
        best.val = pt.vals[0];
        best.id  = pt.ids[0];
    }
    for (size_t j = 0u; j < pt.n_uniq; j++) {
        if (cand_is_better(pt.vals[j], pt.ids[j], best)) {
            best.val = pt.vals[j];
            best.id  = pt.ids[j];
        }
    }
    return best.id;
}

/* ============================================================================
 * 3. Single-Pass NEON Direct-Logits Top-K + Penalty Fusion
 * ============================================================================ */
size_t q4_sampler_neon_topk_fused(const float *logits,
                                  size_t vocab,
                                  size_t k,
                                  const q4_neon_penalty_cfg_t *pcfg,
                                  const int32_t *recent,
                                  size_t n_recent,
                                  q4_neon_cand_t *out_cands) {
    if (!logits || vocab == 0u || k == 0u || !out_cands) return 0u;
    if (k > vocab) k = vocab;

    pen_table_t pt;
    const bool use_pen = penalty_cfg_active(pcfg, recent, n_recent);
    if (use_pen) {
        pen_table_build(&pt, logits, vocab, pcfg, recent, n_recent);
    } else {
        pt.n_uniq = 0u;
    }
    const bool has_pen = (pt.n_uniq > 0u);

    if (k == 1u) {
        int32_t id = has_pen
                   ? q4_sampler_neon_argmax_penalized(logits, vocab, pcfg, recent, n_recent)
                   : q4_sampler_neon_argmax(logits, vocab);
        float v = logits[id];
        if (has_pen && pen_table_contains(&pt, id)) {
            for (size_t j = 0u; j < pt.n_uniq; j++) {
                if (pt.ids[j] == id) { v = pt.vals[j]; break; }
            }
        } else if (isnan(v)) {
            v = -FLT_MAX;
        }
        out_cands[0].val = v;
        out_cands[0].id  = id;
        return 1u;
    }

    if (k == vocab) {
        for (size_t i = 0u; i < vocab; i++) {
            float v = logits[i];
            if (isnan(v)) v = -FLT_MAX;
            out_cands[i].val = v;
            out_cands[i].id  = (int32_t)i;
        }
        if (has_pen) {
            for (size_t j = 0u; j < pt.n_uniq; j++) {
                out_cands[pt.ids[j]].val = pt.vals[j];
            }
        }
        qsort(out_cands, vocab, sizeof(q4_neon_cand_t), cmp_neon_cand_desc);
        return vocab;
    }

    /* Phase A: Exact TopK(U) via single-pass 16-wide NEON threshold block-skip */
    size_t fill      = 0u;
    bool   heapified = false;
    float  thresh    = -FLT_MAX;
    size_t i         = 0u;

    /* Fill initial k unpenalized entries sequentially */
    while (i < vocab && fill < k) {
        int32_t id = (int32_t)i++;
        if (has_pen && pen_table_contains(&pt, id)) continue;
        float v = logits[id];
        if (isnan(v)) v = -FLT_MAX;
        heap_push_or_replace(out_cands, k, &fill, &heapified, &thresh, v, id);
    }

    /* Bulk 16-wide scan over remaining U (id strictly increasing -> strict v > thresh is exact!) */
#if Q4_HAVE_SAMPLER_NEON
    if (heapified && i + 16u <= vocab) {
        float32x4_t vthresh = vdupq_n_f32(thresh);
        for (; i + 16u <= vocab; i += 16u) {
            float32x4_t v0 = vld1q_f32(logits + i);
            float32x4_t v1 = vld1q_f32(logits + i + 4u);
            float32x4_t v2 = vld1q_f32(logits + i + 8u);
            float32x4_t v3 = vld1q_f32(logits + i + 12u);
            float32x4_t mall = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
            if (vmaxvq_u32(vcgtq_f32(mall, vthresh)) == 0u) continue;
            for (size_t j = 0u; j < 16u; j++) {
                int32_t id = (int32_t)(i + j);
                float v = logits[id];
                if (v > thresh) {
                    if (has_pen && pen_table_contains(&pt, id)) continue;
                    out_cands[0].val = v;
                    out_cands[0].id  = id;
                    heap_sift_down(out_cands, k, 0u);
                    thresh = out_cands[0].val;
                }
            }
            vthresh = vdupq_n_f32(thresh);
        }
    }
#else
    if (heapified) {
        for (; i + 16u <= vocab; i += 16u) {
            const float *p = logits + i;
            /* NaN-safe IEEE-754 maxNum reduction (matches ARM64 vmaxnmq_f32):
             * skips 16 floats cleanly when no finite lane exceeds thresh. */
            float m0 = fmaxf(p[0], p[1]);
            float m1 = fmaxf(p[2], p[3]);
            float m2 = fmaxf(p[4], p[5]);
            float m3 = fmaxf(p[6], p[7]);
            float m4 = fmaxf(p[8], p[9]);
            float m5 = fmaxf(p[10], p[11]);
            float m6 = fmaxf(p[12], p[13]);
            float m7 = fmaxf(p[14], p[15]);
            float t0 = fmaxf(m0, m1);
            float t1 = fmaxf(m2, m3);
            float t2 = fmaxf(m4, m5);
            float t3 = fmaxf(m6, m7);
            float b0 = fmaxf(t0, t1);
            float b1 = fmaxf(t2, t3);
            float bm = fmaxf(b0, b1);
            if (!(bm > thresh)) continue;
            for (size_t j = 0u; j < 16u; j++) {
                int32_t id = (int32_t)(i + j);
                float v = p[j];
                if (v > thresh) {
                    if (has_pen && pen_table_contains(&pt, id)) continue;
                    out_cands[0].val = v;
                    out_cands[0].id  = id;
                    heap_sift_down(out_cands, k, 0u);
                    thresh = out_cands[0].val;
                }
            }
        }
    }
#endif

    for (; i < vocab; i++) {
        int32_t id = (int32_t)i;
        float v = logits[i];
        if (isnan(v)) v = -FLT_MAX;
        if (heapified) {
            if (v > thresh) {
                if (has_pen && pen_table_contains(&pt, id)) continue;
                out_cands[0].val = v;
                out_cands[0].id  = id;
                heap_sift_down(out_cands, k, 0u);
                thresh = out_cands[0].val;
            }
        } else {
            if (has_pen && pen_table_contains(&pt, id)) continue;
            heap_push_or_replace(out_cands, k, &fill, &heapified, &thresh, v, id);
        }
    }

    /* Phase B: Exact O(n_uniq) merge of penalized set P using canonical (val DESC, id ASC) */
    if (has_pen) {
        for (size_t j = 0u; j < pt.n_uniq; j++) {
            heap_push_or_replace(out_cands, k, &fill, &heapified, &thresh,
                                 pt.vals[j], pt.ids[j]);
        }
    }

    qsort(out_cands, fill, sizeof(q4_neon_cand_t), cmp_neon_cand_desc);
    return fill;
}

/* ============================================================================
 * 4. Dynamic-Threshold Full-Vocab Pre-Filter (top_k == 0 fast path)
 * ============================================================================ */
size_t q4_sampler_neon_filter_above(const float *logits,
                                    size_t vocab,
                                    float margin_below_max,
                                    const q4_neon_penalty_cfg_t *pcfg,
                                    const int32_t *recent,
                                    size_t n_recent,
                                    q4_neon_cand_t *out_cands,
                                    size_t out_cap,
                                    float *out_max_logit) {
    if (!logits || vocab == 0u || !out_cands || out_cap == 0u) return 0u;

    pen_table_t pt;
    const bool use_pen = penalty_cfg_active(pcfg, recent, n_recent);
    if (use_pen) {
        pen_table_build(&pt, logits, vocab, pcfg, recent, n_recent);
    } else {
        pt.n_uniq = 0u;
    }
    const bool has_pen = (pt.n_uniq > 0u);

    int32_t max_id = has_pen
                   ? q4_sampler_neon_argmax_penalized(logits, vocab, pcfg, recent, n_recent)
                   : q4_sampler_neon_argmax(logits, vocab);
    float max_l = logits[max_id];
    if (has_pen && pen_table_contains(&pt, max_id)) {
        for (size_t j = 0u; j < pt.n_uniq; j++) {
            if (pt.ids[j] == max_id) { max_l = pt.vals[j]; break; }
        }
    } else if (isnan(max_l)) {
        max_l = -FLT_MAX;
    }
    if (out_max_logit) *out_max_logit = max_l;

    const float cutoff = (margin_below_max >= 0.0f) ? (max_l - margin_below_max) : -FLT_MAX;
    size_t n = 0u;
    size_t i = 0u;

#if Q4_HAVE_SAMPLER_NEON
    if (vocab >= 16u) {
        float32x4_t vcut = vdupq_n_f32(cutoff);
        for (; i + 16u <= vocab; i += 16u) {
            float32x4_t v0 = vld1q_f32(logits + i);
            float32x4_t v1 = vld1q_f32(logits + i + 4u);
            float32x4_t v2 = vld1q_f32(logits + i + 8u);
            float32x4_t v3 = vld1q_f32(logits + i + 12u);
            float32x4_t mall = vmaxnmq_f32(vmaxnmq_f32(v0, v1), vmaxnmq_f32(v2, v3));
            if (vmaxvq_u32(vcgeq_f32(mall, vcut)) == 0u) continue;
            for (size_t j = 0u; j < 16u; j++) {
                int32_t id = (int32_t)(i + j);
                float v = logits[id];
                if (isnan(v) || v < cutoff) continue;
                if (has_pen && pen_table_contains(&pt, id)) continue;
                if (n >= out_cap) return (size_t)-1;
                out_cands[n].val = v;
                out_cands[n].id  = id;
                n++;
            }
        }
    }
#endif
    for (; i < vocab; i++) {
        int32_t id = (int32_t)i;
        float v = logits[i];
        if (isnan(v) || v < cutoff) continue;
        if (has_pen && pen_table_contains(&pt, id)) continue;
        if (n >= out_cap) return (size_t)-1;
        out_cands[n].val = v;
        out_cands[n].id  = id;
        n++;
    }

    if (has_pen) {
        for (size_t j = 0u; j < pt.n_uniq; j++) {
            if (pt.vals[j] >= cutoff) {
                if (n >= out_cap) return (size_t)-1;
                out_cands[n].val = pt.vals[j];
                out_cands[n].id  = pt.ids[j];
                n++;
            }
        }
    }

    if (n == 0u) {
        out_cands[0].val = max_l;
        out_cands[0].id  = max_id;
        return 1u;
    }
    qsort(out_cands, n, sizeof(q4_neon_cand_t), cmp_neon_cand_desc);
    return n;
}

/* ============================================================================
 * 5. Batched Multi-Row Speculative Verify Top-K (B=1..8 rows)
 * ============================================================================ */
void q4_sampler_neon_topk_batch(const float *logits_batch,
                                size_t n_rows,
                                size_t vocab,
                                size_t k,
                                const q4_neon_penalty_cfg_t *pcfg,
                                const int32_t *recent,
                                size_t n_recent,
                                q4_neon_cand_t *out_cands_batch,
                                size_t *out_counts) {
    if (!logits_batch || !out_cands_batch || n_rows == 0u || vocab == 0u || k == 0u) return;
    const size_t stride_k = (k < vocab) ? k : vocab;
    for (size_t r = 0u; r < n_rows; r++) {
        size_t got = q4_sampler_neon_topk_fused(logits_batch + r * vocab,
                                                vocab, stride_k,
                                                pcfg, recent, n_recent,
                                                out_cands_batch + r * stride_k);
        if (out_counts) out_counts[r] = got;
    }
}
