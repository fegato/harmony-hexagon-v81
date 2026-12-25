/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_allotrope_kv.c - Page-Wise Mixed-Precision KV Cache & Composable Attention
 *
 * Implements:
 *   - Allotrope (arXiv:2612.14202 §5.1-§5.3) Policy Abstraction, Unified Slab
 *     Sizing W(S) (Eq. 2-3), and Composable Mixed-Attention with exact Cascade
 *     online-softmax LSE merge (Eq. 4).
 *   - vLLM PR #75099 single-budget accounting (backing + native sidecar + VPT
 *     + workspace), write-through permanent compressed backing, O(1) zero-copy
 *     demotion, and fair multi-request round-robin sidecar allocation.
 *   - Harmony 10L QSA extensions: exact bit-for-bit K8V4_G64 + kv_v_center and
 *     INT8_SYM g=64 codecs (non-FTZ FP16, NaN-safe finite guards), attention-sink
 *     page pinning, DFlash2/Astra-Tree transactional rollback & token remap, and
 *     fail-closed IEEE CRC32 prefix snapshots ("Q4AL").
 */

#include "q4_allotrope_kv.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Helpers: Overflow-Safe Math, Non-FTZ IEEE FP16, IEEE CRC32
 * ========================================================================= */

static inline bool allo_is_pow2_u32(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline bool allo_is_pow2_u64(uint64_t x) {
    return x != 0ULL && (x & (x - 1ULL)) == 0ULL;
}

static inline bool allo_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool allo_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool allo_align_up_u64(uint64_t v, uint64_t align, uint64_t *out) {
    if (align == 0ULL) return false;
    uint64_t rem = v % align;
    if (rem == 0ULL) {
        *out = v;
        return true;
    }
    return allo_add_u64(v, align - rem, out);
}

static inline int32_t allo_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline float allo_sanitize_f32(float x) {
    return isfinite(x) ? x : 0.0f;
}

/* Exact non-FTZ IEEE-754 binary16 <-> binary32 converters (match q4_dsp_internal.h). */
static inline float allo_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f = 0.0f;
            memcpy(&scale_f, &scale_u, sizeof(scale_f));
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t allo_f32_to_f16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp8 = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp8 == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    int32_t exp = (int32_t)exp8 - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        const uint32_t rb    = 1u << (shift - 1u);
        uint32_t m           = mant >> shift;
        const uint32_t rem   = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m         = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

/* Pure IEEE 802.3 CRC32 (matches q4_kv_snapshot_crc32 / zlib crc32). */
static uint32_t allo_crc32_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = ~crc;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        }
    }
    return ~c;
}

uint32_t q4_allotrope_crc32(const void *data, size_t len) {
    if (!data || len == 0u) return 0u;
    return allo_crc32_update(0u, data, len);
}

/* =========================================================================
 * Format Registry & Precision DAG (Allotrope §5.1)
 * ========================================================================= */

const char *q4_allotrope_fmt_name(q4_allotrope_fmt_t fmt) {
    switch (fmt) {
        case Q4_ALLO_FMT_FP16:     return "fp16";
        case Q4_ALLO_FMT_INT8_SYM: return "int8_sym";
        case Q4_ALLO_FMT_K8V4_G64: return "k8v4_g64";
        case Q4_ALLO_FMT_K4V4_G64: return "k4v4_g64";
        default:                   return "unknown";
    }
}

uint32_t q4_allotrope_fmt_precision_rank(q4_allotrope_fmt_t fmt) {
    switch (fmt) {
        case Q4_ALLO_FMT_FP16:     return 3u;
        case Q4_ALLO_FMT_INT8_SYM: return 2u;
        case Q4_ALLO_FMT_K8V4_G64: return 1u;
        case Q4_ALLO_FMT_K4V4_G64: return 0u;
        default:                   return 0u;
    }
}

bool q4_allotrope_dag_can_convert(q4_allotrope_fmt_t src_fmt, q4_allotrope_fmt_t dst_fmt) {
    if ((uint32_t)src_fmt >= (uint32_t)Q4_ALLO_FMT_COUNT ||
        (uint32_t)dst_fmt >= (uint32_t)Q4_ALLO_FMT_COUNT) {
        return false;
    }
    return q4_allotrope_fmt_precision_rank(src_fmt) >= q4_allotrope_fmt_precision_rank(dst_fmt);
}

static bool allo_geom_valid(uint32_t kv_heads, uint32_t head_dim) {
    if (kv_heads == 0u || kv_heads > Q4_ALLOTROPE_MAX_KV_HEADS) return false;
    if (head_dim < Q4_ALLOTROPE_GROUP_SIZE || head_dim > Q4_ALLOTROPE_MAX_HEAD_DIM) return false;
    if ((head_dim % Q4_ALLOTROPE_GROUP_SIZE) != 0u) return false;
    return true;
}

static bool allo_page_tokens_valid(uint32_t page_tokens) {
    if (page_tokens < 4u || page_tokens > Q4_ALLOTROPE_MAX_PAGE_TOKS) return false;
    if ((page_tokens % 4u) != 0u) return false; /* Multiple of QSA R=4 block ratio */
    return allo_is_pow2_u32(page_tokens);
}

int q4_allotrope_fmt_strides(q4_allotrope_fmt_t fmt,
                             uint32_t kv_heads,
                             uint32_t head_dim,
                             uint32_t *out_k_bpt,
                             uint32_t *out_v_bpt,
                             uint32_t *out_s_bpt) {
    if (!allo_geom_valid(kv_heads, head_dim)) return -1;
    const uint32_t kv_dim  = kv_heads * head_dim;
    const uint32_t n_grps  = kv_dim / Q4_ALLOTROPE_GROUP_SIZE;
    uint32_t kb = 0u, vb = 0u, sb = 0u;
    switch (fmt) {
        case Q4_ALLO_FMT_FP16:
            kb = kv_dim * 2u;
            vb = kv_dim * 2u;
            sb = 0u;
            break;
        case Q4_ALLO_FMT_INT8_SYM:
            kb = kv_dim;
            vb = kv_dim;
            sb = n_grps * 2u * 2u; /* K + V FP16 scales */
            break;
        case Q4_ALLO_FMT_K8V4_G64:
            kb = kv_dim;
            vb = kv_dim / 2u;
            sb = n_grps * 2u * 2u; /* K + V FP16 scales */
            break;
        case Q4_ALLO_FMT_K4V4_G64:
            kb = kv_dim / 2u;
            vb = kv_dim / 2u;
            sb = n_grps * 2u * 2u; /* K + V FP16 scales */
            break;
        default:
            return -1;
    }
    if (out_k_bpt) *out_k_bpt = kb;
    if (out_v_bpt) *out_v_bpt = vb;
    if (out_s_bpt) *out_s_bpt = sb;
    return 0;
}

uint32_t q4_allotrope_fmt_bytes_per_tok_layer(q4_allotrope_fmt_t fmt,
                                              uint32_t kv_heads,
                                              uint32_t head_dim) {
    uint32_t kb = 0u, vb = 0u, sb = 0u;
    if (q4_allotrope_fmt_strides(fmt, kv_heads, head_dim, &kb, &vb, &sb) != 0) return 0u;
    return kb + vb + sb;
}

uint64_t q4_allotrope_fmt_page_bytes(q4_allotrope_fmt_t fmt,
                                     uint32_t n_layers,
                                     uint32_t page_tokens,
                                     uint32_t kv_heads,
                                     uint32_t head_dim) {
    if (n_layers == 0u || n_layers > Q4_ALLOTROPE_MAX_LAYERS || !allo_page_tokens_valid(page_tokens)) {
        return 0ULL;
    }
    const uint32_t bpt = q4_allotrope_fmt_bytes_per_tok_layer(fmt, kv_heads, head_dim);
    if (bpt == 0u) return 0ULL;
    uint64_t lp = 0ULL, tot = 0ULL;
    if (!allo_mul_u64((uint64_t)page_tokens, (uint64_t)bpt, &lp)) return 0ULL;
    if (!allo_mul_u64((uint64_t)n_layers, lp, &tot)) return 0ULL;
    return tot;
}

/* =========================================================================
 * Exact Single-Arena Layout & Single-Budget Planner (Allotrope §5.2 + vLLM #75099)
 * ========================================================================= */

typedef struct allo_arena_layout {
    uint64_t off_bak;
    uint64_t packed_bytes;
    uint64_t packed_padding_bytes;
    uint64_t off_nat;
    uint64_t native_bytes;
    uint64_t off_vpt;
    uint64_t off_map;
    uint64_t off_lfree;
    uint64_t off_nfree;
    uint64_t off_keep;
    uint64_t off_seq_blks;
    uint64_t per_seq_bytes;
    uint64_t off_vc;
    uint64_t off_rk;
    uint64_t off_rv;
    uint64_t metadata_bytes;
    uint64_t arena_bytes;
} allo_arena_layout_t;

/* Single source of truth for every byte allocated inside kv->arena so that
 * kv->arena_bytes + workspace_bytes == plan.total_bytes <= cfg.budget_bytes ALWAYS. */
static bool allo_compute_arena_layout(uint32_t n_layers,
                                      uint32_t page_tokens,
                                      uint32_t kv_heads,
                                      uint32_t head_dim,
                                      uint32_t max_seqs,
                                      uint32_t num_logical_pages,
                                      uint32_t num_native_slots,
                                      q4_allotrope_fmt_t backing_fmt,
                                      q4_allotrope_fmt_t native_fmt,
                                      uint32_t packed_alignment,
                                      allo_arena_layout_t *out) {
    if (!out || num_logical_pages < 2u || max_seqs == 0u || max_seqs > Q4_ALLOTROPE_MAX_SEQS) {
        return false;
    }
    if (packed_alignment == 0u || !allo_is_pow2_u32(packed_alignment)) return false;

    const uint64_t backing_pg = q4_allotrope_fmt_page_bytes(
        backing_fmt, n_layers, page_tokens, kv_heads, head_dim);
    const uint64_t native_pg = q4_allotrope_fmt_page_bytes(
        native_fmt, n_layers, page_tokens, kv_heads, head_dim);
    if (backing_pg == 0ULL || native_pg == 0ULL) return false;

    const uint32_t usable = num_logical_pages - 1u;
    const uint64_t kv_dim = (uint64_t)kv_heads * (uint64_t)head_dim;
    const uint64_t bak_align = (packed_alignment > 64u) ? (uint64_t)packed_alignment : 64ULL;

    allo_arena_layout_t ly;
    memset(&ly, 0, sizeof(ly));
    ly.off_bak = 0ULL;

    uint64_t off = 0ULL, next = 0ULL, sz = 0ULL;
    if (!allo_mul_u64((uint64_t)num_logical_pages, backing_pg, &ly.packed_bytes) ||
        !allo_align_up_u64(ly.packed_bytes, bak_align, &off)) {
        return false;
    }
    ly.packed_padding_bytes = off - ly.packed_bytes;

    ly.off_nat = off;
    if (!allo_mul_u64((uint64_t)num_native_slots, native_pg, &ly.native_bytes) ||
        !allo_add_u64(off, ly.native_bytes, &next) ||
        !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_vpt = off;
    if (!allo_mul_u64((uint64_t)num_logical_pages, (uint64_t)sizeof(q4_allotrope_vpt_entry_t), &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_map = off;
    if (!allo_mul_u64((uint64_t)num_logical_pages, (uint64_t)sizeof(int32_t), &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_lfree = off;
    if (!allo_mul_u64((uint64_t)usable, (uint64_t)sizeof(uint32_t), &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_nfree = off;
    if (!allo_mul_u64((uint64_t)num_native_slots, (uint64_t)sizeof(uint32_t), &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_keep = off;
    sz = ((uint64_t)num_logical_pages + 7ULL) / 8ULL;
    if (!allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_seq_blks = off;
    if (!allo_mul_u64((uint64_t)usable, (uint64_t)sizeof(uint32_t), &ly.per_seq_bytes) ||
        !allo_mul_u64((uint64_t)max_seqs, ly.per_seq_bytes, &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_vc = off;
    uint64_t vc_elems = 0ULL;
    if (!allo_mul_u64((uint64_t)n_layers, kv_dim, &vc_elems) ||
        !allo_mul_u64(vc_elems, (uint64_t)sizeof(float), &sz) ||
        !allo_add_u64(off, sz, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    uint64_t rscr_b = 0ULL;
    if (!allo_mul_u64(kv_dim, (uint64_t)sizeof(float), &rscr_b)) return false;

    ly.off_rk = off;
    if (!allo_add_u64(off, rscr_b, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.off_rv = off;
    if (!allo_add_u64(off, rscr_b, &next) || !allo_align_up_u64(next, 64ULL, &off)) {
        return false;
    }

    ly.arena_bytes    = off;
    ly.metadata_bytes = ly.arena_bytes - (ly.packed_bytes + ly.packed_padding_bytes + ly.native_bytes);
    *out = ly;
    return true;
}

static int allo_plan_budget_ex(uint64_t budget_bytes,
                               uint32_t n_layers,
                               uint32_t page_tokens,
                               uint32_t kv_heads,
                               uint32_t head_dim,
                               uint32_t max_seqs,
                               q4_allotrope_fmt_t backing_fmt,
                               q4_allotrope_fmt_t native_fmt,
                               uint32_t num_native_slots,
                               uint64_t workspace_bytes,
                               uint32_t packed_alignment,
                               q4_allotrope_budget_plan_t *out_plan,
                               allo_arena_layout_t *out_layout) {
    if (!out_plan) return -1;
    memset(out_plan, 0, sizeof(*out_plan));

    if (max_seqs == 0u || max_seqs > Q4_ALLOTROPE_MAX_SEQS) return -1;
    if (packed_alignment == 0u || !allo_is_pow2_u32(packed_alignment)) return -1;
    if (num_native_slots > 0u && !q4_allotrope_dag_can_convert(native_fmt, backing_fmt)) {
        return -1;
    }

    const uint64_t backing_pg = q4_allotrope_fmt_page_bytes(
        backing_fmt, n_layers, page_tokens, kv_heads, head_dim);
    const uint64_t native_pg = q4_allotrope_fmt_page_bytes(
        native_fmt, n_layers, page_tokens, kv_heads, head_dim);
    if (backing_pg == 0ULL || native_pg == 0ULL) return -1;
    if (budget_bytes <= workspace_bytes) return -1;

    const uint64_t arena_cap = budget_bytes - workspace_bytes;
    uint64_t hi_u64 = arena_cap / backing_pg;
    if (hi_u64 > (uint64_t)(UINT32_MAX / page_tokens)) {
        hi_u64 = (uint64_t)(UINT32_MAX / page_tokens);
    }
    if (hi_u64 < 2ULL) return -1;

    /* Binary search for exact maximum num_logical_pages fitting arena_bytes <= arena_cap. */
    uint32_t lo = 2u;
    uint32_t hi = (uint32_t)hi_u64;
    uint32_t best = 0u;
    allo_arena_layout_t best_ly;
    memset(&best_ly, 0, sizeof(best_ly));

    while (lo <= hi) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        allo_arena_layout_t ly;
        if (allo_compute_arena_layout(n_layers, page_tokens, kv_heads, head_dim, max_seqs,
                                      mid, num_native_slots, backing_fmt, native_fmt,
                                      packed_alignment, &ly) &&
            ly.arena_bytes <= arena_cap) {
            best    = mid;
            best_ly = ly;
            if (mid == UINT32_MAX) break;
            lo = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }

    if (best < 2u || num_native_slots >= best) return -1;

    const uint32_t usable = best - 1u;
    uint64_t max_toks_u64 = 0ULL;
    if (!allo_mul_u64((uint64_t)usable, (uint64_t)page_tokens, &max_toks_u64) ||
        max_toks_u64 > (uint64_t)UINT32_MAX) {
        return -1;
    }

    uint64_t total_b = 0ULL;
    if (!allo_add_u64(best_ly.arena_bytes, workspace_bytes, &total_b) || total_b > budget_bytes) {
        return -1;
    }

    /* Compute pure-FP16 baseline usable tokens inside the same budget for capacity gain ratio. */
    const uint64_t fp16_pg = q4_allotrope_fmt_page_bytes(
        Q4_ALLO_FMT_FP16, n_layers, page_tokens, kv_heads, head_dim);
    double gain = 1.0;
    if (fp16_pg > 0ULL) {
        uint64_t fp16_hi = arena_cap / fp16_pg;
        if (fp16_hi > (uint64_t)(UINT32_MAX / page_tokens)) {
            fp16_hi = (uint64_t)(UINT32_MAX / page_tokens);
        }
        uint32_t f_lo = 2u, f_hi = (uint32_t)fp16_hi, f_best = 0u;
        while (f_lo <= f_hi) {
            uint32_t f_mid = f_lo + (f_hi - f_lo) / 2u;
            allo_arena_layout_t fly;
            if (allo_compute_arena_layout(n_layers, page_tokens, kv_heads, head_dim, max_seqs,
                                          f_mid, 0u, Q4_ALLO_FMT_FP16, Q4_ALLO_FMT_FP16,
                                          packed_alignment, &fly) &&
                fly.arena_bytes <= arena_cap) {
                f_best = f_mid;
                if (f_mid == UINT32_MAX) break;
                f_lo = f_mid + 1u;
            } else {
                if (f_mid == 0u) break;
                f_hi = f_mid - 1u;
            }
        }
        if (f_best > 1u) {
            const double fp16_usable_toks = (double)(f_best - 1u) * (double)page_tokens;
            gain = (double)max_toks_u64 / fp16_usable_toks;
        }
    }

    out_plan->num_logical_pages     = best;
    out_plan->usable_logical_pages  = usable;
    out_plan->max_logical_tokens    = (uint32_t)max_toks_u64;
    out_plan->num_native_slots      = num_native_slots;
    out_plan->page_tokens           = page_tokens;
    out_plan->backing_page_bytes    = backing_pg;
    out_plan->native_page_bytes     = native_pg;
    out_plan->packed_bytes          = best_ly.packed_bytes;
    out_plan->native_bytes          = best_ly.native_bytes;
    out_plan->metadata_bytes        = best_ly.metadata_bytes;
    out_plan->workspace_bytes       = workspace_bytes;
    out_plan->packed_padding_bytes  = best_ly.packed_padding_bytes;
    out_plan->total_bytes           = total_b;
    out_plan->capacity_gain_vs_fp16 = gain;
    if (out_layout) *out_layout = best_ly;
    return 0;
}

int q4_allotrope_plan_budget(uint64_t budget_bytes,
                             uint32_t n_layers,
                             uint32_t page_tokens,
                             uint32_t kv_heads,
                             uint32_t head_dim,
                             q4_allotrope_fmt_t backing_fmt,
                             q4_allotrope_fmt_t native_fmt,
                             uint32_t num_native_slots,
                             uint64_t workspace_bytes,
                             uint32_t packed_alignment,
                             q4_allotrope_budget_plan_t *out_plan) {
    /* Plan conservatively for Q4_ALLOTROPE_MAX_SEQS so any valid cfg.max_seqs fits inside total_bytes! */
    return allo_plan_budget_ex(budget_bytes, n_layers, page_tokens, kv_heads, head_dim,
                               Q4_ALLOTROPE_MAX_SEQS, backing_fmt, native_fmt,
                               num_native_slots, workspace_bytes, packed_alignment,
                               out_plan, NULL);
}

static uint64_t allo_eval_slab_waste(uint64_t M,
                                     uint64_t S,
                                     const uint64_t *page_sizes,
                                     uint32_t n_formats) {
    uint64_t max_tail = 0ULL;
    for (uint32_t f = 0u; f < n_formats; f++) {
        uint64_t r = S % page_sizes[f];
        if (r > max_tail) max_tail = r;
    }
    const uint64_t n_slabs  = M / S;
    const uint64_t pool_rem = M % S;
    uint64_t tail_tot = 0ULL;
    if (!allo_mul_u64(n_slabs, max_tail, &tail_tot)) return UINT64_MAX;
    uint64_t strand = 0ULL;
    if (!allo_mul_u64((uint64_t)(n_formats - 1u), S, &strand)) return UINT64_MAX;
    uint64_t w = 0ULL;
    if (!allo_add_u64(pool_rem, tail_tot, &w)) return UINT64_MAX;
    if (!allo_add_u64(w, strand, &w)) return UINT64_MAX;
    return w;
}

uint64_t q4_allotrope_select_slab_size(uint64_t pool_bytes,
                                       const uint64_t *page_sizes,
                                       uint32_t n_formats,
                                       uint64_t align_bytes,
                                       uint64_t *out_waste_bytes) {
    if (out_waste_bytes) *out_waste_bytes = 0ULL;
    if (!page_sizes || n_formats == 0u || n_formats > 16u || pool_bytes == 0ULL) return 0ULL;
    if (align_bytes == 0ULL || !allo_is_pow2_u64(align_bytes)) align_bytes = 4096ULL;

    uint64_t max_p = 0ULL;
    for (uint32_t f = 0u; f < n_formats; f++) {
        if (page_sizes[f] == 0ULL) return 0ULL;
        if (page_sizes[f] > max_p) max_p = page_sizes[f];
    }
    uint64_t s_min = 0ULL;
    if (!allo_align_up_u64(max_p, align_bytes, &s_min) || s_min > pool_bytes) return 0ULL;

    uint64_t best_s = s_min;
    uint64_t best_w = allo_eval_slab_waste(pool_bytes, s_min, page_sizes, n_formats);

    /* 1. Evaluate exact aligned multiples of each format's page size (zero-tail candidates). */
    for (uint32_t f = 0u; f < n_formats; f++) {
        const uint64_t pf = page_sizes[f];
        for (uint64_t mult = 1ULL; mult <= 256ULL; mult++) {
            uint64_t raw = 0ULL, cand = 0ULL;
            if (!allo_mul_u64(pf, mult, &raw)) break;
            if (!allo_align_up_u64(raw, align_bytes, &cand)) break;
            if (cand < s_min) continue;
            if (cand > pool_bytes) break;
            uint64_t w = allo_eval_slab_waste(pool_bytes, cand, page_sizes, n_formats);
            if (w < best_w || (w == best_w && cand < best_s)) {
                best_w = w;
                best_s = cand;
            }
        }
    }

    /* 2. Evaluate uniform aligned divisors of M (zero pool-remainder candidates). */
    for (uint64_t k = 1ULL; k <= 512ULL; k++) {
        uint64_t cand = (pool_bytes / k) & ~(align_bytes - 1ULL);
        if (cand < s_min) break;
        uint64_t w = allo_eval_slab_waste(pool_bytes, cand, page_sizes, n_formats);
        if (w < best_w || (w == best_w && cand < best_s)) {
            best_w = w;
            best_s = cand;
        }
    }

    if (out_waste_bytes) *out_waste_bytes = best_w;
    return best_s;
}

void q4_allotrope_config_default(q4_allotrope_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers          = Q4_ALLOTROPE_QSA_LAYERS;
    cfg->kv_heads          = Q4_ALLOTROPE_KV_HEADS;
    cfg->head_dim          = Q4_ALLOTROPE_HEAD_DIM;
    cfg->page_tokens       = Q4_ALLOTROPE_DEFAULT_PAGE_TOKS;
    cfg->max_seqs          = 4u;
    cfg->backing_fmt       = Q4_ALLO_FMT_K8V4_G64;
    cfg->native_fmt        = Q4_ALLO_FMT_FP16;
    cfg->num_native_slots  = 10u; /* 2 sink (32 tok) + 8 recent (128 tok) = 3.125 MiB @ 10L FP16 */
    cfg->budget_bytes      = 36ULL * 1024ULL * 1024ULL; /* Fits 4K ctx inside 8 GB phone KV budget */
    cfg->max_logical_pages = 0u;
    cfg->workspace_bytes   = 0ULL;
    cfg->packed_alignment  = 4096u;
    cfg->policy.sink_pages_per_seq     = 2u;
    cfg->policy.recent_tokens_per_seq  = 128u;
    cfg->policy.attn_hot_pages_per_seq = 0u;
    cfg->policy.spec_runway_slots      = 1u;
    cfg->policy.fair_interleave        = true;
}

/* =========================================================================
 * Bit-Exact Harmony KV Codecs (1:1 Parity with dsp/qsa_attn.c)
 * ========================================================================= */

static void allo_encode_tok(q4_allotrope_fmt_t fmt,
                            uint32_t kv_dim,
                            const float *k_f32,
                            const float *v_f32,
                            const float *v_center,
                            uint8_t *k_dst,
                            uint8_t *v_dst,
                            uint8_t *s_dst) {
    const uint32_t n_grps = kv_dim / Q4_ALLOTROPE_GROUP_SIZE;
    if (fmt == Q4_ALLO_FMT_FP16) {
        uint16_t *kd = (uint16_t *)(void *)k_dst;
        uint16_t *vd = (uint16_t *)(void *)v_dst;
        for (uint32_t i = 0u; i < kv_dim; i++) {
            kd[i] = allo_f32_to_f16(allo_sanitize_f32(k_f32[i]));
            vd[i] = allo_f32_to_f16(allo_sanitize_f32(v_f32[i]));
        }
        return;
    }

    if (!s_dst) return;
    uint16_t *sd = (uint16_t *)(void *)s_dst;
    if (fmt == Q4_ALLO_FMT_INT8_SYM) {
        int8_t *kd = (int8_t *)(void *)k_dst;
        int8_t *vd = (int8_t *)(void *)v_dst;
        for (uint32_t g = 0u; g < n_grps; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                const float fk = fabsf(allo_sanitize_f32(k_f32[idx]));
                const float fv = fabsf(allo_sanitize_f32(v_f32[idx]));
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            const uint16_t sk16 = allo_f32_to_f16(ak / 127.0f);
            const uint16_t sv16 = allo_f32_to_f16(av / 127.0f);
            sd[g]          = sk16;
            sd[n_grps + g] = sv16;
            const float sk = allo_f16_to_f32(sk16);
            const float sv = allo_f16_to_f32(sv16);
            const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                const float fk = allo_sanitize_f32(k_f32[idx]);
                const float fv = allo_sanitize_f32(v_f32[idx]);
                float qkf = fk * ik;
                if (qkf > 127.0f) qkf = 127.0f; else if (qkf < -127.0f) qkf = -127.0f;
                float qvf = fv * iv;
                if (qvf > 127.0f) qvf = 127.0f; else if (qvf < -127.0f) qvf = -127.0f;
                kd[idx] = (int8_t)allo_clamp_i32((int32_t)lrintf(qkf), -127, 127);
                vd[idx] = (int8_t)allo_clamp_i32((int32_t)lrintf(qvf), -127, 127);
            }
        }
        return;
    }

    if (fmt == Q4_ALLO_FMT_K8V4_G64) {
        int8_t  *kd = (int8_t *)(void *)k_dst;
        uint8_t *vd = v_dst;
        for (uint32_t g = 0u; g < n_grps; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                const float fk = fabsf(allo_sanitize_f32(k_f32[idx]));
                const float vc = allo_sanitize_f32(allo_sanitize_f32(v_f32[idx]) - (v_center ? v_center[idx] : 0.0f));
                const float fv = fabsf(vc);
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            const uint16_t sk16 = allo_f32_to_f16(ak / 127.0f);
            const uint16_t sv16 = allo_f32_to_f16(av / 7.5f);
            sd[g]          = sk16;
            sd[n_grps + g] = sv16;
            const float sk = allo_f16_to_f32(sk16);
            const float sv = allo_f16_to_f32(sv16);
            const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                const float fk = allo_sanitize_f32(k_f32[idx]);
                float qkf = fk * ik;
                if (qkf > 127.0f) qkf = 127.0f; else if (qkf < -127.0f) qkf = -127.0f;
                kd[idx] = (int8_t)allo_clamp_i32((int32_t)lrintf(qkf), -127, 127);
            }
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE / 2u; i++) {
                const uint32_t i0 = g * Q4_ALLOTROPE_GROUP_SIZE + 2u * i;
                const uint32_t i1 = i0 + 1u;
                const float v0 = allo_sanitize_f32(allo_sanitize_f32(v_f32[i0]) - (v_center ? v_center[i0] : 0.0f));
                const float v1 = allo_sanitize_f32(allo_sanitize_f32(v_f32[i1]) - (v_center ? v_center[i1] : 0.0f));
                float q0f = v0 * iv + 7.5f;
                if (q0f > 15.0f) q0f = 15.0f; else if (q0f < 0.0f) q0f = 0.0f;
                float q1f = v1 * iv + 7.5f;
                if (q1f > 15.0f) q1f = 15.0f; else if (q1f < 0.0f) q1f = 0.0f;
                const uint8_t q0 = (uint8_t)allo_clamp_i32((int32_t)lrintf(q0f), 0, 15);
                const uint8_t q1 = (uint8_t)allo_clamp_i32((int32_t)lrintf(q1f), 0, 15);
                vd[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i] = (uint8_t)(q0 | (uint8_t)(q1 << 4));
            }
        }
        return;
    }

    /* Q4_ALLO_FMT_K4V4_G64 (opt-in mid-riser INT4 K & V) */
    uint8_t *kd = k_dst;
    uint8_t *vd = v_dst;
    for (uint32_t g = 0u; g < n_grps; g++) {
        float ak = 0.0f, av = 0.0f;
        for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
            const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
            const float fk = fabsf(allo_sanitize_f32(k_f32[idx]));
            const float vc = allo_sanitize_f32(allo_sanitize_f32(v_f32[idx]) - (v_center ? v_center[idx] : 0.0f));
            const float fv = fabsf(vc);
            if (fk > ak) ak = fk;
            if (fv > av) av = fv;
        }
        const uint16_t sk16 = allo_f32_to_f16(ak / 7.5f);
        const uint16_t sv16 = allo_f32_to_f16(av / 7.5f);
        sd[g]          = sk16;
        sd[n_grps + g] = sv16;
        const float sk = allo_f16_to_f32(sk16);
        const float sv = allo_f16_to_f32(sv16);
        const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
        const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
        for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE / 2u; i++) {
            const uint32_t i0 = g * Q4_ALLOTROPE_GROUP_SIZE + 2u * i;
            const uint32_t i1 = i0 + 1u;
            const float k0 = allo_sanitize_f32(k_f32[i0]);
            const float k1 = allo_sanitize_f32(k_f32[i1]);
            float qk0f = k0 * ik + 7.5f;
            if (qk0f > 15.0f) qk0f = 15.0f; else if (qk0f < 0.0f) qk0f = 0.0f;
            float qk1f = k1 * ik + 7.5f;
            if (qk1f > 15.0f) qk1f = 15.0f; else if (qk1f < 0.0f) qk1f = 0.0f;
            const uint8_t qk0 = (uint8_t)allo_clamp_i32((int32_t)lrintf(qk0f), 0, 15);
            const uint8_t qk1 = (uint8_t)allo_clamp_i32((int32_t)lrintf(qk1f), 0, 15);
            kd[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i] = (uint8_t)(qk0 | (uint8_t)(qk1 << 4));

            const float v0 = allo_sanitize_f32(allo_sanitize_f32(v_f32[i0]) - (v_center ? v_center[i0] : 0.0f));
            const float v1 = allo_sanitize_f32(allo_sanitize_f32(v_f32[i1]) - (v_center ? v_center[i1] : 0.0f));
            float qv0f = v0 * iv + 7.5f;
            if (qv0f > 15.0f) qv0f = 15.0f; else if (qv0f < 0.0f) qv0f = 0.0f;
            float qv1f = v1 * iv + 7.5f;
            if (qv1f > 15.0f) qv1f = 15.0f; else if (qv1f < 0.0f) qv1f = 0.0f;
            const uint8_t qv0 = (uint8_t)allo_clamp_i32((int32_t)lrintf(qv0f), 0, 15);
            const uint8_t qv1 = (uint8_t)allo_clamp_i32((int32_t)lrintf(qv1f), 0, 15);
            vd[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i] = (uint8_t)(qv0 | (uint8_t)(qv1 << 4));
        }
    }
}

static void allo_decode_head(q4_allotrope_fmt_t fmt,
                             uint32_t kv_heads,
                             uint32_t head_dim,
                             uint32_t kh,
                             const float *v_center,
                             const uint8_t *k_src,
                             const uint8_t *v_src,
                             const uint8_t *s_src,
                             float *k_out,
                             float *v_out) {
    const uint32_t hoff       = kh * head_dim;
    const uint32_t grps_head  = head_dim / Q4_ALLOTROPE_GROUP_SIZE;
    const uint32_t total_grps = kv_heads * grps_head;

    if (fmt == Q4_ALLO_FMT_FP16) {
        const uint16_t *ks = (const uint16_t *)(const void *)k_src + hoff;
        const uint16_t *vs = (const uint16_t *)(const void *)v_src + hoff;
        for (uint32_t i = 0u; i < head_dim; i++) {
            k_out[i] = allo_f16_to_f32(ks[i]);
            v_out[i] = allo_f16_to_f32(vs[i]);
        }
        return;
    }

    if (!s_src) {
        memset(k_out, 0, (size_t)head_dim * sizeof(float));
        memset(v_out, 0, (size_t)head_dim * sizeof(float));
        return;
    }
    const uint16_t *ss = (const uint16_t *)(const void *)s_src;
    if (fmt == Q4_ALLO_FMT_INT8_SYM) {
        const int8_t *ks = (const int8_t *)(const void *)k_src + hoff;
        const int8_t *vs = (const int8_t *)(const void *)v_src + hoff;
        for (uint32_t g = 0u; g < grps_head; g++) {
            const float sk = allo_f16_to_f32(ss[kh * grps_head + g]);
            const float sv = allo_f16_to_f32(ss[total_grps + kh * grps_head + g]);
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                k_out[idx] = (float)ks[idx] * sk;
                v_out[idx] = (float)vs[idx] * sv;
            }
        }
        return;
    }

    const float *vc = v_center ? (v_center + hoff) : NULL;
    if (fmt == Q4_ALLO_FMT_K8V4_G64) {
        const int8_t  *ks = (const int8_t *)(const void *)k_src + hoff;
        const uint8_t *vs = v_src + kh * (head_dim / 2u);
        for (uint32_t g = 0u; g < grps_head; g++) {
            const float sk      = allo_f16_to_f32(ss[kh * grps_head + g]);
            const float sv_half = 0.5f * allo_f16_to_f32(ss[total_grps + kh * grps_head + g]);
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE; i++) {
                const uint32_t idx = g * Q4_ALLOTROPE_GROUP_SIZE + i;
                k_out[idx] = (float)ks[idx] * sk;
            }
            for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE / 2u; i++) {
                const uint8_t b    = vs[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i];
                const int32_t q0   = (int32_t)(b & 0x0Fu);
                const int32_t q1   = (int32_t)(b >> 4);
                const uint32_t i0  = g * Q4_ALLOTROPE_GROUP_SIZE + 2u * i;
                v_out[i0]      = (float)(2 * q0 - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
                v_out[i0 + 1u] = (float)(2 * q1 - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
            }
        }
        return;
    }

    /* Q4_ALLO_FMT_K4V4_G64 */
    const uint8_t *ks = k_src + kh * (head_dim / 2u);
    const uint8_t *vs = v_src + kh * (head_dim / 2u);
    for (uint32_t g = 0u; g < grps_head; g++) {
        const float sk_half = 0.5f * allo_f16_to_f32(ss[kh * grps_head + g]);
        const float sv_half = 0.5f * allo_f16_to_f32(ss[total_grps + kh * grps_head + g]);
        for (uint32_t i = 0u; i < Q4_ALLOTROPE_GROUP_SIZE / 2u; i++) {
            const uint8_t bk  = ks[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i];
            const uint8_t bv  = vs[g * (Q4_ALLOTROPE_GROUP_SIZE / 2u) + i];
            const uint32_t i0 = g * Q4_ALLOTROPE_GROUP_SIZE + 2u * i;
            k_out[i0]      = (float)(2 * (int32_t)(bk & 0x0Fu) - 15) * sk_half;
            k_out[i0 + 1u] = (float)(2 * (int32_t)(bk >> 4)    - 15) * sk_half;
            v_out[i0]      = (float)(2 * (int32_t)(bv & 0x0Fu) - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
            v_out[i0 + 1u] = (float)(2 * (int32_t)(bv >> 4)    - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
        }
    }
}

/* =========================================================================
 * Internal Pool Structures (Zero Hot-Path Malloc)
 * ========================================================================= */

typedef struct allo_seq_state {
    bool      active;
    uint32_t  seq_len;
    uint32_t  n_pages;
    uint32_t  max_pages;       /* Capacity of block_ids[] (= usable_logical_pages) */
    uint32_t *block_ids;       /* Pre-allocated slice in pool arena */
    /* Speculative transaction state (DFlash2 / Astra-Tree rollback) */
    bool      spec_active;
    uint32_t  spec_base_seq_len;
    uint32_t  spec_base_n_pages;
} allo_seq_state_t;

struct q4_allotrope_kv {
    q4_allotrope_config_t      cfg;
    q4_allotrope_budget_plan_t plan;

    uint32_t kv_dim;
    uint32_t bak_k_bpt, bak_v_bpt, bak_s_bpt, bak_tok_bytes;
    uint32_t nat_k_bpt, nat_v_bpt, nat_s_bpt, nat_tok_bytes;
    size_t   bak_layer_pg_bytes;
    size_t   bak_page_bytes;
    size_t   nat_layer_pg_bytes;
    size_t   nat_page_bytes;

    /* Single contiguous pre-allocated pool (0 hot-path heap allocations!) */
    uint8_t                  *arena;
    size_t                    arena_bytes;
    uint8_t                  *backing_base;
    uint8_t                  *native_base;
    q4_allotrope_vpt_entry_t *vpt;
    int32_t                  *native_slot_by_block;
    uint32_t                 *logical_free_stack;
    uint32_t                  logical_free_top;
    uint32_t                 *native_free_stack;
    uint32_t                  native_free_top;
    uint8_t                  *rebalance_keep_bitmap; /* Pre-allocated scratch for rebalance */

    /* Optional per-layer V-center[n_layers * kv_dim] + valid bitmask */
    float                    *v_center;
    uint64_t                  v_center_mask;
    /* Pre-allocated zero-malloc scratch for Astra-Tree token remap (avoids large stack arrays). */
    float                    *remap_k_scratch;
    float                    *remap_v_scratch;

    allo_seq_state_t          seqs[Q4_ALLOTROPE_MAX_SEQS];
    uint32_t                  active_seqs;
    uint32_t                  epoch_seq;

    /* Cumulative telemetry */
    uint64_t stat_total_writes;
    uint64_t stat_native_write_throughs;
    uint64_t stat_native_admissions;
    uint64_t stat_native_demotions;
    uint64_t stat_spec_begins;
    uint64_t stat_spec_commits;
    uint64_t stat_spec_rollbacks;
    uint64_t stat_attn_native_tokens;
    uint64_t stat_attn_backing_tokens;
};

/* Helper: locate token (k, v, s) pointers inside backing or native storage. */
static inline void allo_backing_tok_ptrs(const q4_allotrope_kv_t *kv,
                                         uint32_t block_id,
                                         uint32_t layer,
                                         uint32_t tok_in_page,
                                         uint8_t **k_out,
                                         uint8_t **v_out,
                                         uint8_t **s_out) {
    uint8_t *lbase = kv->backing_base +
                     (size_t)block_id * kv->bak_page_bytes +
                     (size_t)layer * kv->bak_layer_pg_bytes;
    const size_t k_plane = (size_t)kv->cfg.page_tokens * kv->bak_k_bpt;
    const size_t v_plane = (size_t)kv->cfg.page_tokens * kv->bak_v_bpt;
    *k_out = lbase + (size_t)tok_in_page * kv->bak_k_bpt;
    *v_out = lbase + k_plane + (size_t)tok_in_page * kv->bak_v_bpt;
    *s_out = (kv->bak_s_bpt > 0u)
                 ? (lbase + k_plane + v_plane + (size_t)tok_in_page * kv->bak_s_bpt)
                 : NULL;
}

static inline void allo_native_tok_ptrs(const q4_allotrope_kv_t *kv,
                                        uint32_t native_slot,
                                        uint32_t layer,
                                        uint32_t tok_in_page,
                                        uint8_t **k_out,
                                        uint8_t **v_out,
                                        uint8_t **s_out) {
    uint8_t *lbase = kv->native_base +
                     (size_t)native_slot * kv->nat_page_bytes +
                     (size_t)layer * kv->nat_layer_pg_bytes;
    const size_t k_plane = (size_t)kv->cfg.page_tokens * kv->nat_k_bpt;
    const size_t v_plane = (size_t)kv->cfg.page_tokens * kv->nat_v_bpt;
    *k_out = lbase + (size_t)tok_in_page * kv->nat_k_bpt;
    *v_out = lbase + k_plane + (size_t)tok_in_page * kv->nat_v_bpt;
    *s_out = (kv->nat_s_bpt > 0u)
                 ? (lbase + k_plane + v_plane + (size_t)tok_in_page * kv->nat_s_bpt)
                 : NULL;
}

static inline void allo_zero_tok_slot(q4_allotrope_kv_t *kv,
                                      uint32_t block_id,
                                      uint32_t tok_in_page) {
    const int32_t nslot = kv->native_slot_by_block[block_id];
    for (uint32_t l = 0u; l < kv->cfg.n_layers; l++) {
        uint8_t *kp = NULL, *vp = NULL, *sp = NULL;
        allo_backing_tok_ptrs(kv, block_id, l, tok_in_page, &kp, &vp, &sp);
        memset(kp, 0, kv->bak_k_bpt);
        memset(vp, 0, kv->bak_v_bpt);
        if (sp && kv->bak_s_bpt > 0u) memset(sp, 0, kv->bak_s_bpt);
        if (nslot >= 0) {
            uint8_t *nkp = NULL, *nvp = NULL, *nsp = NULL;
            allo_native_tok_ptrs(kv, (uint32_t)nslot, l, tok_in_page, &nkp, &nvp, &nsp);
            memset(nkp, 0, kv->nat_k_bpt);
            memset(nvp, 0, kv->nat_v_bpt);
            if (nsp && kv->nat_s_bpt > 0u) memset(nsp, 0, kv->nat_s_bpt);
        }
    }
}

/* =========================================================================
 * O(1) Native Slot Release & Logical Block Free / Alloc
 * ========================================================================= */

static void allo_demote_block_native(q4_allotrope_kv_t *kv, uint32_t bid, bool count_demotion) {
    if (bid == Q4_ALLOTROPE_NULL_BLOCK || bid >= kv->plan.num_logical_pages) return;
    int32_t slot = kv->native_slot_by_block[bid];
    if (slot < 0) return;
    kv->native_slot_by_block[bid] = Q4_ALLOTROPE_INVALID_SLOT;
    kv->vpt[bid].native_slot      = Q4_ALLOTROPE_INVALID_SLOT;
    kv->vpt[bid].fmt              = (uint8_t)kv->cfg.backing_fmt;
    if (kv->native_free_top < kv->plan.num_native_slots) {
        kv->native_free_stack[kv->native_free_top++] = (uint32_t)slot;
    }
    if (count_demotion) kv->stat_native_demotions++;
}

static bool allo_any_spec_active(const q4_allotrope_kv_t *kv) {
    for (uint32_t s = 0u; s < kv->cfg.max_seqs; s++) {
        if (kv->seqs[s].active && kv->seqs[s].spec_active) return true;
    }
    return false;
}

static uint32_t allo_effective_runway(const q4_allotrope_kv_t *kv) {
    const uint32_t req = kv->cfg.policy.spec_runway_slots;
    if (req == 0u || kv->plan.num_native_slots < 2u) return 0u;
    if (req >= kv->plan.num_native_slots) return kv->plan.num_native_slots - 1u;
    return req;
}

/* Evict one lowest-priority evictable native page in O(N_blocks) (tiny: <= 4K entries).
 * NEVER evicts sink-pinned pages; during active speculation, NEVER evicts committed pages. */
static bool allo_evict_one_native_victim(q4_allotrope_kv_t *kv,
                                         uint32_t exclude_bid,
                                         bool allow_evict_committed) {
    uint32_t best_bid = Q4_ALLOTROPE_NULL_BLOCK;
    uint32_t best_dist = 0u;
    bool     best_is_hot = true;
    float    best_score = FLT_MAX;

    for (uint32_t bid = 1u; bid < kv->plan.num_logical_pages; bid++) {
        if (bid == exclude_bid) continue;
        if (kv->native_slot_by_block[bid] < 0) continue;
        const q4_allotrope_vpt_entry_t *e = &kv->vpt[bid];
        if ((e->flags & Q4_ALLO_PAGE_IN_USE) == 0u) continue;
        if ((e->flags & Q4_ALLO_PAGE_SINK_PINNED) != 0u) continue;
        if (!allow_evict_committed && (e->flags & Q4_ALLO_PAGE_SPEC_TENTATIVE) == 0u) {
            continue;
        }
        const uint32_t sid = e->seq_id;
        uint32_t dist = UINT32_MAX;
        if (sid < kv->cfg.max_seqs && kv->seqs[sid].active &&
            kv->seqs[sid].n_pages > e->seq_page_idx) {
            dist = (kv->seqs[sid].n_pages - 1u) - e->seq_page_idx;
        }
        const bool is_hot = (e->flags & Q4_ALLO_PAGE_ATTN_HOT) != 0u;
        bool better = false;
        if (best_bid == Q4_ALLOTROPE_NULL_BLOCK) {
            better = true;
        } else if (!is_hot && best_is_hot) {
            better = true; /* Prefer evicting non-hot before attention-hot */
        } else if (is_hot == best_is_hot) {
            if (dist > best_dist) {
                better = true; /* Farthest from current tip (least recent) */
            } else if (dist == best_dist && e->attn_score < best_score) {
                better = true;
            }
        }
        if (better) {
            best_bid    = bid;
            best_dist   = dist;
            best_is_hot = is_hot;
            best_score  = e->attn_score;
        }
    }

    if (best_bid == Q4_ALLOTROPE_NULL_BLOCK) return false;
    allo_demote_block_native(kv, best_bid, true);
    return true;
}

static bool allo_try_admit_native(q4_allotrope_kv_t *kv,
                                  uint32_t bid,
                                  bool is_sink,
                                  bool is_spec_tentative) {
    if (kv->plan.num_native_slots == 0u) return false;
    if (kv->native_slot_by_block[bid] >= 0) return true;

    const bool spec_active = allo_any_spec_active(kv);
    const uint32_t runway  = allo_effective_runway(kv);

    /* Non-speculative writes keep spec_runway_slots free when possible (except sink pins). */
    if (!is_spec_tentative && !is_sink && kv->native_free_top <= runway) {
        if (!allo_evict_one_native_victim(kv, bid, !spec_active)) {
            if (kv->native_free_top == 0u) return false;
        }
    }

    if (kv->native_free_top == 0u) {
        /* During speculation, never evict a committed page so rollback stays exact! */
        if (is_spec_tentative && !is_sink) return false;
        if (!allo_evict_one_native_victim(kv, bid, !spec_active)) {
            return false;
        }
    }

    if (kv->native_free_top == 0u) return false;
    const uint32_t slot = kv->native_free_stack[--kv->native_free_top];
    kv->native_slot_by_block[bid] = (int32_t)slot;
    kv->vpt[bid].native_slot      = (int32_t)slot;
    kv->vpt[bid].fmt              = (uint8_t)kv->cfg.native_fmt;
    memset(kv->native_base + (size_t)slot * kv->nat_page_bytes, 0, kv->nat_page_bytes);
    kv->stat_native_admissions++;
    return true;
}

static uint32_t allo_alloc_logical_block(q4_allotrope_kv_t *kv,
                                         uint32_t seq_id,
                                         uint32_t seq_page_idx,
                                         bool is_spec_tentative) {
    if (kv->logical_free_top == 0u) return Q4_ALLOTROPE_NULL_BLOCK;
    const uint32_t bid = kv->logical_free_stack[--kv->logical_free_top];
    kv->epoch_seq++;
    if (kv->epoch_seq == 0u) kv->epoch_seq = 1u;

    q4_allotrope_vpt_entry_t *e = &kv->vpt[bid];
    e->fmt          = (uint8_t)kv->cfg.backing_fmt;
    e->flags        = (uint8_t)(Q4_ALLO_PAGE_IN_USE | Q4_ALLO_PAGE_UNWRITTEN |
                                (is_spec_tentative ? Q4_ALLO_PAGE_SPEC_TENTATIVE : 0u));
    if (seq_page_idx < kv->cfg.policy.sink_pages_per_seq) {
        e->flags |= Q4_ALLO_PAGE_SINK_PINNED;
    }
    e->seq_id       = (uint16_t)seq_id;
    e->seq_page_idx = seq_page_idx;
    e->epoch        = kv->epoch_seq;
    e->native_slot  = Q4_ALLOTROPE_INVALID_SLOT;
    e->attn_score   = 0.0f;
    kv->native_slot_by_block[bid] = Q4_ALLOTROPE_INVALID_SLOT;
    memset(kv->backing_base + (size_t)bid * kv->bak_page_bytes, 0, kv->bak_page_bytes);
    return bid;
}

static void allo_free_logical_block(q4_allotrope_kv_t *kv, uint32_t bid) {
    if (bid == Q4_ALLOTROPE_NULL_BLOCK || bid >= kv->plan.num_logical_pages) return;
    allo_demote_block_native(kv, bid, false);
    kv->epoch_seq++;
    if (kv->epoch_seq == 0u) kv->epoch_seq = 1u;
    q4_allotrope_vpt_entry_t *e = &kv->vpt[bid];
    e->fmt          = (uint8_t)kv->cfg.backing_fmt;
    e->flags        = 0u;
    e->seq_id       = 0u;
    e->seq_page_idx = 0u;
    e->epoch        = kv->epoch_seq;
    e->native_slot  = Q4_ALLOTROPE_INVALID_SLOT;
    e->attn_score   = 0.0f;
    if (kv->logical_free_top < kv->plan.usable_logical_pages) {
        kv->logical_free_stack[kv->logical_free_top++] = bid;
    }
}

/* =========================================================================
 * Create / Destroy / Reset / V-Center
 * ========================================================================= */

q4_allotrope_kv_t *q4_allotrope_kv_create(const q4_allotrope_config_t *cfg) {
    q4_allotrope_config_t local;
    if (cfg) {
        local = *cfg;
    } else {
        q4_allotrope_config_default(&local);
    }

    if (local.n_layers == 0u || local.n_layers > Q4_ALLOTROPE_MAX_LAYERS) return NULL;
    if (!allo_geom_valid(local.kv_heads, local.head_dim)) return NULL;
    if (!allo_page_tokens_valid(local.page_tokens)) return NULL;
    if (local.max_seqs == 0u || local.max_seqs > Q4_ALLOTROPE_MAX_SEQS) return NULL;
    if (local.packed_alignment == 0u) local.packed_alignment = 4096u;
    if (!allo_is_pow2_u32(local.packed_alignment)) return NULL;
    if (local.num_native_slots > 0u &&
        !q4_allotrope_dag_can_convert(local.native_fmt, local.backing_fmt)) {
        return NULL;
    }

    q4_allotrope_budget_plan_t plan;
    allo_arena_layout_t ly;
    memset(&ly, 0, sizeof(ly));
    if (local.budget_bytes > 0ULL) {
        if (allo_plan_budget_ex(local.budget_bytes,
                                local.n_layers,
                                local.page_tokens,
                                local.kv_heads,
                                local.head_dim,
                                local.max_seqs,
                                local.backing_fmt,
                                local.native_fmt,
                                local.num_native_slots,
                                local.workspace_bytes,
                                local.packed_alignment,
                                &plan,
                                &ly) != 0) {
            return NULL;
        }
        if (ly.arena_bytes > plan.total_bytes || plan.total_bytes > local.budget_bytes) {
            return NULL;
        }
    } else {
        if (local.max_logical_pages < 2u || local.num_native_slots >= local.max_logical_pages) {
            return NULL;
        }
        if (!allo_compute_arena_layout(local.n_layers,
                                       local.page_tokens,
                                       local.kv_heads,
                                       local.head_dim,
                                       local.max_seqs,
                                       local.max_logical_pages,
                                       local.num_native_slots,
                                       local.backing_fmt,
                                       local.native_fmt,
                                       local.packed_alignment,
                                       &ly)) {
            return NULL;
        }
        uint64_t tot = 0ULL, max_t64 = 0ULL;
        const uint32_t usable = local.max_logical_pages - 1u;
        if (!allo_add_u64(ly.arena_bytes, local.workspace_bytes, &tot) ||
            !allo_mul_u64((uint64_t)usable, (uint64_t)local.page_tokens, &max_t64) ||
            max_t64 > (uint64_t)UINT32_MAX) {
            return NULL;
        }
        memset(&plan, 0, sizeof(plan));
        plan.num_logical_pages     = local.max_logical_pages;
        plan.usable_logical_pages  = usable;
        plan.max_logical_tokens    = (uint32_t)max_t64;
        plan.num_native_slots      = local.num_native_slots;
        plan.page_tokens           = local.page_tokens;
        plan.backing_page_bytes    = q4_allotrope_fmt_page_bytes(
            local.backing_fmt, local.n_layers, local.page_tokens, local.kv_heads, local.head_dim);
        plan.native_page_bytes     = q4_allotrope_fmt_page_bytes(
            local.native_fmt, local.n_layers, local.page_tokens, local.kv_heads, local.head_dim);
        plan.packed_bytes          = ly.packed_bytes;
        plan.native_bytes          = ly.native_bytes;
        plan.metadata_bytes        = ly.metadata_bytes;
        plan.workspace_bytes       = local.workspace_bytes;
        plan.packed_padding_bytes  = ly.packed_padding_bytes;
        plan.total_bytes           = tot;
        plan.capacity_gain_vs_fp16 = 1.0;
    }

    if (ly.arena_bytes > (uint64_t)SIZE_MAX) return NULL;

    q4_allotrope_kv_t *kv = (q4_allotrope_kv_t *)calloc(1u, sizeof(*kv));
    if (!kv) return NULL;
    kv->cfg    = local;
    kv->plan   = plan;
    kv->kv_dim = local.kv_heads * local.head_dim;

    (void)q4_allotrope_fmt_strides(local.backing_fmt, local.kv_heads, local.head_dim,
                                   &kv->bak_k_bpt, &kv->bak_v_bpt, &kv->bak_s_bpt);
    (void)q4_allotrope_fmt_strides(local.native_fmt, local.kv_heads, local.head_dim,
                                   &kv->nat_k_bpt, &kv->nat_v_bpt, &kv->nat_s_bpt);
    kv->bak_tok_bytes      = kv->bak_k_bpt + kv->bak_v_bpt + kv->bak_s_bpt;
    kv->nat_tok_bytes      = kv->nat_k_bpt + kv->nat_v_bpt + kv->nat_s_bpt;
    kv->bak_layer_pg_bytes = (size_t)local.page_tokens * kv->bak_tok_bytes;
    kv->bak_page_bytes     = (size_t)local.n_layers * kv->bak_layer_pg_bytes;
    kv->nat_layer_pg_bytes = (size_t)local.page_tokens * kv->nat_tok_bytes;
    kv->nat_page_bytes     = (size_t)local.n_layers * kv->nat_layer_pg_bytes;

    kv->arena = (uint8_t *)calloc(1u, (size_t)ly.arena_bytes);
    if (!kv->arena) {
        free(kv);
        return NULL;
    }
    kv->arena_bytes           = (size_t)ly.arena_bytes;
    kv->backing_base          = kv->arena + ly.off_bak;
    kv->native_base           = (plan.native_bytes > 0ULL) ? (kv->arena + ly.off_nat) : NULL;
    kv->vpt                   = (q4_allotrope_vpt_entry_t *)(void *)(kv->arena + ly.off_vpt);
    kv->native_slot_by_block  = (int32_t *)(void *)(kv->arena + ly.off_map);
    kv->logical_free_stack    = (uint32_t *)(void *)(kv->arena + ly.off_lfree);
    kv->native_free_stack     = (plan.num_native_slots > 0u)
                                    ? (uint32_t *)(void *)(kv->arena + ly.off_nfree)
                                    : NULL;
    kv->rebalance_keep_bitmap = kv->arena + ly.off_keep;
    kv->v_center              = (float *)(void *)(kv->arena + ly.off_vc);
    kv->remap_k_scratch       = (float *)(void *)(kv->arena + ly.off_rk);
    kv->remap_v_scratch       = (float *)(void *)(kv->arena + ly.off_rv);

    for (uint32_t s = 0u; s < local.max_seqs; s++) {
        kv->seqs[s].max_pages = plan.usable_logical_pages;
        kv->seqs[s].block_ids = (uint32_t *)(void *)(kv->arena + ly.off_seq_blks + (uint64_t)s * ly.per_seq_bytes);
    }

    q4_allotrope_kv_reset(kv);
    return kv;
}

void q4_allotrope_kv_destroy(q4_allotrope_kv_t *kv) {
    if (!kv) return;
    free(kv->arena);
    free(kv);
}

void q4_allotrope_kv_reset(q4_allotrope_kv_t *kv) {
    if (!kv) return;
    kv->epoch_seq++;
    if (kv->epoch_seq == 0u) kv->epoch_seq = 1u;

    for (uint32_t bid = 0u; bid < kv->plan.num_logical_pages; bid++) {
        kv->vpt[bid].fmt          = (uint8_t)kv->cfg.backing_fmt;
        kv->vpt[bid].flags        = 0u;
        kv->vpt[bid].seq_id       = 0u;
        kv->vpt[bid].seq_page_idx = 0u;
        kv->vpt[bid].epoch        = kv->epoch_seq;
        kv->vpt[bid].native_slot  = Q4_ALLOTROPE_INVALID_SLOT;
        kv->vpt[bid].attn_score   = 0.0f;
        kv->native_slot_by_block[bid] = Q4_ALLOTROPE_INVALID_SLOT;
    }

    /* Logical block 0 is permanently reserved as the null block; push N-1..1 so 1 pops first. */
    kv->logical_free_top = 0u;
    for (uint32_t i = kv->plan.num_logical_pages - 1u; i >= 1u; i--) {
        kv->logical_free_stack[kv->logical_free_top++] = i;
    }

    kv->native_free_top = 0u;
    for (uint32_t i = kv->plan.num_native_slots; i > 0u; i--) {
        kv->native_free_stack[kv->native_free_top++] = i - 1u;
    }

    for (uint32_t s = 0u; s < kv->cfg.max_seqs; s++) {
        kv->seqs[s].active            = false;
        kv->seqs[s].seq_len           = 0u;
        kv->seqs[s].n_pages           = 0u;
        kv->seqs[s].spec_active       = false;
        kv->seqs[s].spec_base_seq_len = 0u;
        kv->seqs[s].spec_base_n_pages = 0u;
    }
    kv->active_seqs = 0u;
}

int q4_allotrope_kv_set_v_center(q4_allotrope_kv_t *kv,
                                 uint32_t layer,
                                 const float *v_center) {
    if (!kv || !v_center || layer >= kv->cfg.n_layers) return -1;
    float *dst = kv->v_center + (size_t)layer * kv->kv_dim;
    for (uint32_t i = 0u; i < kv->kv_dim; i++) {
        dst[i] = allo_sanitize_f32(v_center[i]);
    }
    kv->v_center_mask |= (1ULL << layer);
    return 0;
}

static inline const float *allo_layer_v_center(const q4_allotrope_kv_t *kv, uint32_t layer) {
    if ((kv->v_center_mask & (1ULL << layer)) == 0ULL) return NULL;
    return kv->v_center + (size_t)layer * kv->kv_dim;
}

/* =========================================================================
 * Sequence Management & Observe / Convert / Policy Rebalance
 * ========================================================================= */

int q4_allotrope_kv_seq_alloc(q4_allotrope_kv_t *kv, uint32_t *out_seq_id) {
    if (!kv || !out_seq_id) return -1;
    for (uint32_t s = 0u; s < kv->cfg.max_seqs; s++) {
        if (!kv->seqs[s].active) {
            kv->seqs[s].active            = true;
            kv->seqs[s].seq_len           = 0u;
            kv->seqs[s].n_pages           = 0u;
            kv->seqs[s].spec_active       = false;
            kv->seqs[s].spec_base_seq_len = 0u;
            kv->seqs[s].spec_base_n_pages = 0u;
            kv->active_seqs++;
            *out_seq_id = s;
            return 0;
        }
    }
    return -1;
}

int q4_allotrope_kv_seq_free(q4_allotrope_kv_t *kv, uint32_t seq_id) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    for (uint32_t p = 0u; p < seq->n_pages; p++) {
        allo_free_logical_block(kv, seq->block_ids[p]);
        seq->block_ids[p] = Q4_ALLOTROPE_NULL_BLOCK;
    }
    seq->active            = false;
    seq->seq_len           = 0u;
    seq->n_pages           = 0u;
    seq->spec_active       = false;
    seq->spec_base_seq_len = 0u;
    seq->spec_base_n_pages = 0u;
    if (kv->active_seqs > 0u) kv->active_seqs--;
    return 0;
}

uint32_t q4_allotrope_kv_seq_len(const q4_allotrope_kv_t *kv, uint32_t seq_id) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return 0u;
    return kv->seqs[seq_id].seq_len;
}

uint32_t q4_allotrope_kv_seq_page_count(const q4_allotrope_kv_t *kv, uint32_t seq_id) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return 0u;
    return kv->seqs[seq_id].n_pages;
}

uint32_t q4_allotrope_kv_seq_block_id(const q4_allotrope_kv_t *kv,
                                      uint32_t seq_id,
                                      uint32_t seq_page_idx) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) {
        return Q4_ALLOTROPE_NULL_BLOCK;
    }
    if (seq_page_idx >= kv->seqs[seq_id].n_pages) return Q4_ALLOTROPE_NULL_BLOCK;
    return kv->seqs[seq_id].block_ids[seq_page_idx];
}

const int32_t *q4_allotrope_kv_native_slot_table(const q4_allotrope_kv_t *kv,
                                                 uint32_t *out_num_blocks) {
    if (out_num_blocks) *out_num_blocks = kv ? kv->plan.num_logical_pages : 0u;
    return kv ? kv->native_slot_by_block : NULL;
}

int q4_allotrope_kv_get_vpt(const q4_allotrope_kv_t *kv,
                            uint32_t block_id,
                            q4_allotrope_vpt_entry_t *out_entry) {
    if (!kv || !out_entry || block_id >= kv->plan.num_logical_pages) return -1;
    *out_entry = kv->vpt[block_id];
    return 0;
}

int q4_allotrope_kv_observe_attn(q4_allotrope_kv_t *kv,
                                 uint32_t seq_id,
                                 const float *page_scores,
                                 uint32_t n_pages) {
    if (!kv || !page_scores || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    const uint32_t lim = (n_pages < seq->n_pages) ? n_pages : seq->n_pages;
    for (uint32_t p = 0u; p < lim; p++) {
        const uint32_t bid = seq->block_ids[p];
        if (bid == Q4_ALLOTROPE_NULL_BLOCK || bid >= kv->plan.num_logical_pages) continue;
        const float s = allo_sanitize_f32(page_scores[p]);
        const float cur = kv->vpt[bid].attn_score;
        /* Exponential moving average (0.5/0.5) once initialized */
        kv->vpt[bid].attn_score = (cur > 0.0f) ? (0.5f * cur + 0.5f * s) : s;
        kv->vpt[bid].flags &= (uint8_t)~Q4_ALLO_PAGE_ATTN_HOT;
    }
    /* Immediately tag top attn_hot_pages_per_seq non-sink native pages for online eviction protection. */
    const uint32_t hot_quota = kv->cfg.policy.attn_hot_pages_per_seq;
    for (uint32_t h = 0u; h < hot_quota; h++) {
        uint32_t best_bid   = Q4_ALLOTROPE_NULL_BLOCK;
        float    best_score = 0.0f;
        for (uint32_t p = 0u; p < seq->n_pages; p++) {
            const uint32_t bid = seq->block_ids[p];
            if (bid == Q4_ALLOTROPE_NULL_BLOCK || kv->native_slot_by_block[bid] < 0) continue;
            if ((kv->vpt[bid].flags & (Q4_ALLO_PAGE_SINK_PINNED | Q4_ALLO_PAGE_ATTN_HOT)) != 0u) {
                continue;
            }
            if (kv->vpt[bid].attn_score > best_score) {
                best_score = kv->vpt[bid].attn_score;
                best_bid   = bid;
            }
        }
        if (best_bid == Q4_ALLOTROPE_NULL_BLOCK) break;
        kv->vpt[best_bid].flags |= Q4_ALLO_PAGE_ATTN_HOT;
    }
    return 0;
}

int q4_allotrope_kv_convert_block(q4_allotrope_kv_t *kv,
                                  uint32_t block_id,
                                  q4_allotrope_fmt_t target_fmt) {
    if (!kv || block_id == Q4_ALLOTROPE_NULL_BLOCK || block_id >= kv->plan.num_logical_pages) {
        return -1;
    }
    q4_allotrope_vpt_entry_t *e = &kv->vpt[block_id];
    if ((e->flags & Q4_ALLO_PAGE_IN_USE) == 0u) return -1;

    const q4_allotrope_fmt_t cur_fmt = (q4_allotrope_fmt_t)e->fmt;
    if (cur_fmt == target_fmt) return 0;

    /* Enforce Allotrope §5.1 one-way monotonic precision DAG (never promote lossy backing!). */
    if (!q4_allotrope_dag_can_convert(cur_fmt, target_fmt)) return -1;
    if (target_fmt != kv->cfg.backing_fmt) return -1;

    /* Do not silently strip a sink pin unless caller explicitly converts it; clear pin on explicit convert. */
    e->flags &= (uint8_t)~(Q4_ALLO_PAGE_SINK_PINNED | Q4_ALLO_PAGE_ATTN_HOT);
    allo_demote_block_native(kv, block_id, true);
    return 0;
}

static inline void allo_bitmap_set(uint8_t *bm, uint32_t bit) {
    bm[bit >> 3] |= (uint8_t)(1u << (bit & 7u));
}

static inline bool allo_bitmap_get(const uint8_t *bm, uint32_t bit) {
    return (bm[bit >> 3] & (uint8_t)(1u << (bit & 7u))) != 0u;
}

uint32_t q4_allotrope_kv_policy_rebalance(q4_allotrope_kv_t *kv) {
    if (!kv || kv->plan.num_native_slots == 0u) return 0u;
    if (allo_any_spec_active(kv)) return 0u; /* Defer demotions until commit/rollback! */

    const size_t bm_bytes = ((size_t)kv->plan.num_logical_pages + 7u) / 8u;
    memset(kv->rebalance_keep_bitmap, 0, bm_bytes);

    /* Clear transient ATTN_HOT flags before re-selecting. */
    for (uint32_t bid = 1u; bid < kv->plan.num_logical_pages; bid++) {
        kv->vpt[bid].flags &= (uint8_t)~Q4_ALLO_PAGE_ATTN_HOT;
    }

    const uint32_t runway = allo_effective_runway(kv);
    const uint32_t keep_budget = (kv->plan.num_native_slots > runway)
                                     ? (kv->plan.num_native_slots - runway)
                                     : kv->plan.num_native_slots;
    uint32_t kept = 0u;

    /* Pass 1: Pin sink pages across active sequences (interleaved round-robin if fair_interleave). */
    const uint32_t sink_p = kv->cfg.policy.sink_pages_per_seq;
    for (uint32_t r = 0u; r < sink_p && kept < keep_budget; r++) {
        for (uint32_t s = 0u; s < kv->cfg.max_seqs && kept < keep_budget; s++) {
            const allo_seq_state_t *seq = &kv->seqs[s];
            if (!seq->active || r >= seq->n_pages) continue;
            const uint32_t bid = seq->block_ids[r];
            if (bid == Q4_ALLOTROPE_NULL_BLOCK || kv->native_slot_by_block[bid] < 0) continue;
            if (!allo_bitmap_get(kv->rebalance_keep_bitmap, bid)) {
                allo_bitmap_set(kv->rebalance_keep_bitmap, bid);
                kv->vpt[bid].flags |= Q4_ALLO_PAGE_SINK_PINNED;
                kept++;
            }
        }
    }

    /* Pass 2: Rolling recent pages across active sequences (newest-first, round-robin interleaved). */
    const uint32_t recent_pages =
        (kv->cfg.policy.recent_tokens_per_seq > 0u)
            ? ((kv->cfg.policy.recent_tokens_per_seq + kv->cfg.page_tokens - 1u) / kv->cfg.page_tokens)
            : 0u;
    if (kv->cfg.policy.fair_interleave) {
        for (uint32_t dist = 0u; dist < recent_pages && kept < keep_budget; dist++) {
            for (uint32_t s = 0u; s < kv->cfg.max_seqs && kept < keep_budget; s++) {
                const allo_seq_state_t *seq = &kv->seqs[s];
                if (!seq->active || seq->n_pages == 0u || dist >= seq->n_pages) continue;
                const uint32_t pidx = seq->n_pages - 1u - dist;
                const uint32_t bid  = seq->block_ids[pidx];
                if (bid == Q4_ALLOTROPE_NULL_BLOCK || kv->native_slot_by_block[bid] < 0) continue;
                if (!allo_bitmap_get(kv->rebalance_keep_bitmap, bid)) {
                    allo_bitmap_set(kv->rebalance_keep_bitmap, bid);
                    kept++;
                }
            }
        }
    } else {
        for (uint32_t s = 0u; s < kv->cfg.max_seqs && kept < keep_budget; s++) {
            const allo_seq_state_t *seq = &kv->seqs[s];
            if (!seq->active || seq->n_pages == 0u) continue;
            for (uint32_t dist = 0u; dist < recent_pages && dist < seq->n_pages && kept < keep_budget; dist++) {
                const uint32_t pidx = seq->n_pages - 1u - dist;
                const uint32_t bid  = seq->block_ids[pidx];
                if (bid == Q4_ALLOTROPE_NULL_BLOCK || kv->native_slot_by_block[bid] < 0) continue;
                if (!allo_bitmap_get(kv->rebalance_keep_bitmap, bid)) {
                    allo_bitmap_set(kv->rebalance_keep_bitmap, bid);
                    kept++;
                }
            }
        }
    }

    /* Pass 3: Optional top attention-scored native pages per sequence (Allotrope observe() signal). */
    const uint32_t hot_quota = kv->cfg.policy.attn_hot_pages_per_seq;
    for (uint32_t h = 0u; h < hot_quota && kept < keep_budget; h++) {
        for (uint32_t s = 0u; s < kv->cfg.max_seqs && kept < keep_budget; s++) {
            const allo_seq_state_t *seq = &kv->seqs[s];
            if (!seq->active || seq->n_pages == 0u) continue;
            uint32_t best_bid   = Q4_ALLOTROPE_NULL_BLOCK;
            float    best_score = 0.0f;
            for (uint32_t p = 0u; p < seq->n_pages; p++) {
                const uint32_t bid = seq->block_ids[p];
                if (bid == Q4_ALLOTROPE_NULL_BLOCK || kv->native_slot_by_block[bid] < 0) continue;
                if (allo_bitmap_get(kv->rebalance_keep_bitmap, bid)) continue;
                if (kv->vpt[bid].attn_score > best_score) {
                    best_score = kv->vpt[bid].attn_score;
                    best_bid   = bid;
                }
            }
            if (best_bid != Q4_ALLOTROPE_NULL_BLOCK) {
                allo_bitmap_set(kv->rebalance_keep_bitmap, best_bid);
                kv->vpt[best_bid].flags |= Q4_ALLO_PAGE_ATTN_HOT;
                kept++;
            }
        }
    }

    /* Demote every resident native page not in the keep bitmap (O(1) zero-copy!). */
    uint32_t demoted = 0u;
    for (uint32_t bid = 1u; bid < kv->plan.num_logical_pages; bid++) {
        if (kv->native_slot_by_block[bid] < 0) continue;
        if (!allo_bitmap_get(kv->rebalance_keep_bitmap, bid)) {
            allo_demote_block_native(kv, bid, true);
            demoted++;
        }
    }
    return demoted;
}

/* =========================================================================
 * Token Write-Through & Read
 * ========================================================================= */

int q4_allotrope_kv_write_token(q4_allotrope_kv_t *kv,
                                uint32_t seq_id,
                                uint32_t layer,
                                uint32_t pos,
                                const float *k_f32,
                                const float *v_f32) {
    if (!kv || !k_f32 || !v_f32) return -1;
    if (seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (layer >= kv->cfg.n_layers) return -1;

    allo_seq_state_t *seq = &kv->seqs[seq_id];
    /* Fail closed: speculative writes MUST NEVER overwrite committed prefix tokens! */
    if (seq->spec_active && pos < seq->spec_base_seq_len) return -1;

    const uint32_t pidx   = pos / kv->cfg.page_tokens;
    const uint32_t tinp   = pos % kv->cfg.page_tokens;
    if (pidx >= seq->max_pages) return -1;

    /* Atomic multi-page capacity pre-check BEFORE mutating seq->block_ids[] (prevents partial OOM leaks!). */
    if (pidx >= seq->n_pages) {
        const uint32_t need_pages = (pidx + 1u) - seq->n_pages;
        if (need_pages > kv->logical_free_top) return -1;
    }

    /* Lazily allocate logical pages up to pidx (supports multi-layer writes at same pos). */
    const uint32_t orig_n_pages = seq->n_pages;
    while (seq->n_pages <= pidx) {
        const uint32_t new_pidx = seq->n_pages;
        const uint32_t bid = allo_alloc_logical_block(kv, seq_id, new_pidx, seq->spec_active);
        if (bid == Q4_ALLOTROPE_NULL_BLOCK) {
            for (uint32_t p = orig_n_pages; p < seq->n_pages; p++) {
                allo_free_logical_block(kv, seq->block_ids[p]);
                seq->block_ids[p] = Q4_ALLOTROPE_NULL_BLOCK;
            }
            seq->n_pages = orig_n_pages;
            return -1;
        }
        seq->block_ids[new_pidx] = bid;
        seq->n_pages++;
    }

    const uint32_t bid = seq->block_ids[pidx];
    q4_allotrope_vpt_entry_t *e = &kv->vpt[bid];

    /* Only fresh/unwritten pages can acquire a native sidecar slot (one-way precision DAG!). */
    if ((e->flags & Q4_ALLO_PAGE_UNWRITTEN) != 0u) {
        e->flags &= (uint8_t)~Q4_ALLO_PAGE_UNWRITTEN;
        const bool is_sink = (pidx < kv->cfg.policy.sink_pages_per_seq);
        const bool want_recent = (kv->cfg.policy.recent_tokens_per_seq > 0u);
        if (kv->plan.num_native_slots > 0u && (is_sink || want_recent)) {
            (void)allo_try_admit_native(kv, bid, is_sink, seq->spec_active);
        }
    }

    const float *vc = allo_layer_v_center(kv, layer);

    /* 1. Always write permanent compressed backing. */
    uint8_t *kp = NULL, *vp = NULL, *sp = NULL;
    allo_backing_tok_ptrs(kv, bid, layer, tinp, &kp, &vp, &sp);
    allo_encode_tok(kv->cfg.backing_fmt, kv->kv_dim, k_f32, v_f32, vc, kp, vp, sp);
    kv->stat_total_writes++;

    /* 2. Write through to native sidecar iff this page currently owns a native slot. */
    const int32_t nslot = kv->native_slot_by_block[bid];
    if (nslot >= 0) {
        uint8_t *nkp = NULL, *nvp = NULL, *nsp = NULL;
        allo_native_tok_ptrs(kv, (uint32_t)nslot, layer, tinp, &nkp, &nvp, &nsp);
        allo_encode_tok(kv->cfg.native_fmt, kv->kv_dim, k_f32, v_f32, vc, nkp, nvp, nsp);
        kv->stat_native_write_throughs++;
    }

    if (pos + 1u > seq->seq_len) seq->seq_len = pos + 1u;
    return 0;
}

int q4_allotrope_kv_read_token_head(const q4_allotrope_kv_t *kv,
                                    uint32_t seq_id,
                                    uint32_t layer,
                                    uint32_t pos,
                                    uint32_t kh,
                                    float *k_out,
                                    float *v_out,
                                    bool *out_used_native) {
    if (out_used_native) *out_used_native = false;
    if (!kv || !k_out || !v_out) return -1;
    if (seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (layer >= kv->cfg.n_layers || kh >= kv->cfg.kv_heads) return -1;
    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (pos >= seq->seq_len) return -1;

    const uint32_t pidx = pos / kv->cfg.page_tokens;
    const uint32_t tinp = pos % kv->cfg.page_tokens;
    if (pidx >= seq->n_pages) return -1;
    const uint32_t bid = seq->block_ids[pidx];
    if (bid == Q4_ALLOTROPE_NULL_BLOCK) return -1;

    const float *vc = allo_layer_v_center(kv, layer);
    const int32_t nslot = kv->native_slot_by_block[bid];
    if (nslot >= 0) {
        uint8_t *nkp = NULL, *nvp = NULL, *nsp = NULL;
        allo_native_tok_ptrs(kv, (uint32_t)nslot, layer, tinp, &nkp, &nvp, &nsp);
        allo_decode_head(kv->cfg.native_fmt, kv->cfg.kv_heads, kv->cfg.head_dim,
                         kh, vc, nkp, nvp, nsp, k_out, v_out);
        if (out_used_native) *out_used_native = true;
        return 0;
    }

    uint8_t *kp = NULL, *vp = NULL, *sp = NULL;
    allo_backing_tok_ptrs(kv, bid, layer, tinp, &kp, &vp, &sp);
    allo_decode_head(kv->cfg.backing_fmt, kv->cfg.kv_heads, kv->cfg.head_dim,
                     kh, vc, kp, vp, sp, k_out, v_out);
    return 0;
}

int q4_allotrope_kv_read_backing_head(const q4_allotrope_kv_t *kv,
                                      uint32_t seq_id,
                                      uint32_t layer,
                                      uint32_t pos,
                                      uint32_t kh,
                                      float *k_out,
                                      float *v_out) {
    if (!kv || !k_out || !v_out) return -1;
    if (seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (layer >= kv->cfg.n_layers || kh >= kv->cfg.kv_heads) return -1;
    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (pos >= seq->seq_len) return -1;

    const uint32_t pidx = pos / kv->cfg.page_tokens;
    const uint32_t tinp = pos % kv->cfg.page_tokens;
    if (pidx >= seq->n_pages) return -1;
    const uint32_t bid = seq->block_ids[pidx];
    if (bid == Q4_ALLOTROPE_NULL_BLOCK) return -1;

    uint8_t *kp = NULL, *vp = NULL, *sp = NULL;
    allo_backing_tok_ptrs(kv, bid, layer, tinp, &kp, &vp, &sp);
    allo_decode_head(kv->cfg.backing_fmt, kv->cfg.kv_heads, kv->cfg.head_dim,
                     kh, allo_layer_v_center(kv, layer), kp, vp, sp, k_out, v_out);
    return 0;
}

/* =========================================================================
 * Composable Mixed-Precision GQA Attention + Cascade LSE Merge (§5.3 Eq. 4)
 * ========================================================================= */

static void allo_online_softmax_step(const float *q,
                                     const float *k,
                                     const float *v,
                                     uint32_t head_dim,
                                     float attn_scale,
                                     float *io_acc,
                                     float *io_max,
                                     float *io_sum) {
    double dot = 0.0;
    for (uint32_t d = 0u; d < head_dim; d++) {
        dot += (double)allo_sanitize_f32(q[d]) * (double)k[d];
    }
    const float score = (float)(dot * (double)attn_scale);
    if (*io_sum == 0.0f) {
        *io_max = score;
        *io_sum = 1.0f;
        for (uint32_t d = 0u; d < head_dim; d++) io_acc[d] = v[d];
        return;
    }
    if (score > *io_max) {
        const float alpha = expf(*io_max - score);
        *io_sum = (*io_sum) * alpha + 1.0f;
        *io_max = score;
        for (uint32_t d = 0u; d < head_dim; d++) {
            io_acc[d] = io_acc[d] * alpha + v[d];
        }
    } else {
        const float w = expf(score - *io_max);
        *io_sum += w;
        for (uint32_t d = 0u; d < head_dim; d++) {
            io_acc[d] += w * v[d];
        }
    }
}

/* Cascade LSE merge (Allotrope §5.3 Eq. 4):
 *   O = (exp(lse_a - m)*O_a + exp(lse_b - m)*O_b) / (exp(lse_a - m) + exp(lse_b - m)) */
static void allo_cascade_lse_merge(const float *o_nat,
                                   float lse_nat,
                                   bool has_nat,
                                   const float *o_bak,
                                   float lse_bak,
                                   bool has_bak,
                                   uint32_t head_dim,
                                   float *out) {
    if (has_nat && !has_bak) {
        memcpy(out, o_nat, (size_t)head_dim * sizeof(float));
        return;
    }
    if (!has_nat && has_bak) {
        memcpy(out, o_bak, (size_t)head_dim * sizeof(float));
        return;
    }
    if (!has_nat && !has_bak) {
        memset(out, 0, (size_t)head_dim * sizeof(float));
        return;
    }
    const float m     = (lse_nat > lse_bak) ? lse_nat : lse_bak;
    const float w_nat = expf(lse_nat - m);
    const float w_bak = expf(lse_bak - m);
    const float denom = w_nat + w_bak;
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float c_nat = w_nat * inv_d;
    const float c_bak = w_bak * inv_d;
    for (uint32_t d = 0u; d < head_dim; d++) {
        out[d] = o_nat[d] * c_nat + o_bak[d] * c_bak;
    }
}

int q4_allotrope_kv_attend_gqa(q4_allotrope_kv_t *kv,
                               uint32_t seq_id,
                               uint32_t layer,
                               const float *q_f32,
                               const uint32_t *sel_positions,
                               uint32_t n_sel,
                               uint32_t q_heads,
                               float attn_scale,
                               float *out_f32,
                               q4_allotrope_attn_stats_t *out_attn_stats) {
    if (out_attn_stats) memset(out_attn_stats, 0, sizeof(*out_attn_stats));
    if (!kv || !q_f32 || !out_f32) return -1;
    if (seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (layer >= kv->cfg.n_layers) return -1;
    if (q_heads == 0u || (q_heads % kv->cfg.kv_heads) != 0u) return -1;
    if (!(attn_scale > 0.0f) || !isfinite(attn_scale)) return -1;

    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    const uint32_t head_dim     = kv->cfg.head_dim;
    const uint32_t gqa_group    = q_heads / kv->cfg.kv_heads;
    const uint32_t n_vis        = sel_positions ? n_sel : seq->seq_len;

    if (n_vis == 0u) {
        memset(out_f32, 0, (size_t)q_heads * head_dim * sizeof(float));
        return 0;
    }

    /* Validate all selected positions before running attention. */
    if (sel_positions) {
        for (uint32_t i = 0u; i < n_vis; i++) {
            if (sel_positions[i] >= seq->seq_len) return -1;
        }
    }

    float k_tmp[Q4_ALLOTROPE_MAX_HEAD_DIM];
    float v_tmp[Q4_ALLOTROPE_MAX_HEAD_DIM];
    float acc_nat[Q4_ALLOTROPE_MAX_HEAD_DIM];
    float acc_bak[Q4_ALLOTROPE_MAX_HEAD_DIM];

    uint32_t nat_toks_counted = 0u;
    uint32_t bak_toks_counted = 0u;

    for (uint32_t qh = 0u; qh < q_heads; qh++) {
        const uint32_t kh  = qh / gqa_group;
        const float   *q_h = q_f32 + (size_t)qh * head_dim;
        float         *o_h = out_f32 + (size_t)qh * head_dim;

        float max_nat = -FLT_MAX, sum_nat = 0.0f;
        float max_bak = -FLT_MAX, sum_bak = 0.0f;
        memset(acc_nat, 0, (size_t)head_dim * sizeof(float));
        memset(acc_bak, 0, (size_t)head_dim * sizeof(float));

        /* Partition 1 (Native Sidecar Consumer) & Partition 2 (Compressed Backing Consumer). */
        for (uint32_t i = 0u; i < n_vis; i++) {
            const uint32_t pos  = sel_positions ? sel_positions[i] : i;
            const uint32_t pidx = pos / kv->cfg.page_tokens;
            const uint32_t tinp = pos % kv->cfg.page_tokens;
            const uint32_t bid  = seq->block_ids[pidx];
            const int32_t nslot = kv->native_slot_by_block[bid];

            if (nslot >= 0) {
                uint8_t *nkp = NULL, *nvp = NULL, *nsp = NULL;
                allo_native_tok_ptrs(kv, (uint32_t)nslot, layer, tinp, &nkp, &nvp, &nsp);
                allo_decode_head(kv->cfg.native_fmt, kv->cfg.kv_heads, head_dim,
                                 kh, allo_layer_v_center(kv, layer), nkp, nvp, nsp, k_tmp, v_tmp);
                allo_online_softmax_step(q_h, k_tmp, v_tmp, head_dim, attn_scale,
                                         acc_nat, &max_nat, &sum_nat);
                if (qh == 0u) nat_toks_counted++;
            } else {
                uint8_t *kp = NULL, *vp = NULL, *sp = NULL;
                allo_backing_tok_ptrs(kv, bid, layer, tinp, &kp, &vp, &sp);
                allo_decode_head(kv->cfg.backing_fmt, kv->cfg.kv_heads, head_dim,
                                 kh, allo_layer_v_center(kv, layer), kp, vp, sp, k_tmp, v_tmp);
                allo_online_softmax_step(q_h, k_tmp, v_tmp, head_dim, attn_scale,
                                         acc_bak, &max_bak, &sum_bak);
                if (qh == 0u) bak_toks_counted++;
            }
        }

        const bool has_nat = (sum_nat > 0.0f);
        const bool has_bak = (sum_bak > 0.0f);
        float lse_nat = -FLT_MAX;
        float lse_bak = -FLT_MAX;
        if (has_nat) {
            const float inv = 1.0f / sum_nat;
            for (uint32_t d = 0u; d < head_dim; d++) acc_nat[d] *= inv;
            lse_nat = max_nat + logf(sum_nat);
        }
        if (has_bak) {
            const float inv = 1.0f / sum_bak;
            for (uint32_t d = 0u; d < head_dim; d++) acc_bak[d] *= inv;
            lse_bak = max_bak + logf(sum_bak);
        }

        allo_cascade_lse_merge(acc_nat, lse_nat, has_nat,
                               acc_bak, lse_bak, has_bak,
                               head_dim, o_h);
    }

    kv->stat_attn_native_tokens  += nat_toks_counted;
    kv->stat_attn_backing_tokens += bak_toks_counted;
    if (out_attn_stats) {
        out_attn_stats->total_tokens   = n_vis;
        out_attn_stats->native_tokens  = nat_toks_counted;
        out_attn_stats->backing_tokens = bak_toks_counted;
        out_attn_stats->native_ratio   = (double)nat_toks_counted / (double)n_vis;
    }
    return 0;
}

/* =========================================================================
 * DFlash2 / Astra-Tree Transactional Rollback, Rewind & Token Remap
 * ========================================================================= */

int q4_allotrope_kv_begin_spec(q4_allotrope_kv_t *kv, uint32_t seq_id) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (seq->spec_active) return -1; /* Nested transactions disallowed */
    seq->spec_active       = true;
    seq->spec_base_seq_len = seq->seq_len;
    seq->spec_base_n_pages = seq->n_pages;
    kv->stat_spec_begins++;
    return 0;
}

static void allo_truncate_seq_to(q4_allotrope_kv_t *kv, uint32_t seq_id, uint32_t new_seq_len) {
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    const uint32_t old_len   = seq->seq_len;
    const uint32_t keep_pgs  = (new_seq_len > 0u)
                                   ? ((new_seq_len + kv->cfg.page_tokens - 1u) / kv->cfg.page_tokens)
                                   : 0u;
    /* Free trailing pages beyond keep_pgs (reclaiming both logical blocks & native slots!). */
    for (uint32_t p = keep_pgs; p < seq->n_pages; p++) {
        allo_free_logical_block(kv, seq->block_ids[p]);
        seq->block_ids[p] = Q4_ALLOTROPE_NULL_BLOCK;
    }
    seq->n_pages = keep_pgs;

    /* Zero truncated tail tokens inside the boundary page (if partially truncated). */
    if (keep_pgs > 0u && new_seq_len < old_len) {
        const uint32_t b_pidx  = keep_pgs - 1u;
        const uint32_t b_bid   = seq->block_ids[b_pidx];
        const uint32_t start_t = new_seq_len % kv->cfg.page_tokens;
        if (start_t > 0u) {
            for (uint32_t t = start_t; t < kv->cfg.page_tokens; t++) {
                allo_zero_tok_slot(kv, b_bid, t);
            }
        }
    }
    seq->seq_len = new_seq_len;
}

int q4_allotrope_kv_commit_spec(q4_allotrope_kv_t *kv, uint32_t seq_id, uint32_t n_keep) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (!seq->spec_active) return -1;

    const uint32_t written_spec = (seq->seq_len >= seq->spec_base_seq_len)
                                      ? (seq->seq_len - seq->spec_base_seq_len)
                                      : 0u;
    if (n_keep > written_spec) return -1;

    const uint32_t target_len = seq->spec_base_seq_len + n_keep;
    allo_truncate_seq_to(kv, seq_id, target_len);

    /* Clear speculative-tentative flag on all kept pages. */
    for (uint32_t p = 0u; p < seq->n_pages; p++) {
        kv->vpt[seq->block_ids[p]].flags &= (uint8_t)~Q4_ALLO_PAGE_SPEC_TENTATIVE;
    }
    seq->spec_active       = false;
    seq->spec_base_seq_len = 0u;
    seq->spec_base_n_pages = 0u;
    kv->stat_spec_commits++;

    (void)q4_allotrope_kv_policy_rebalance(kv);
    return 0;
}

int q4_allotrope_kv_rollback_spec(q4_allotrope_kv_t *kv, uint32_t seq_id) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (!seq->spec_active) return -1;

    allo_truncate_seq_to(kv, seq_id, seq->spec_base_seq_len);
    for (uint32_t p = 0u; p < seq->n_pages; p++) {
        kv->vpt[seq->block_ids[p]].flags &= (uint8_t)~Q4_ALLO_PAGE_SPEC_TENTATIVE;
    }
    seq->spec_active       = false;
    seq->spec_base_seq_len = 0u;
    seq->spec_base_n_pages = 0u;
    kv->stat_spec_rollbacks++;
    return 0;
}

int q4_allotrope_kv_rewind(q4_allotrope_kv_t *kv, uint32_t seq_id, uint32_t new_seq_len) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    if (seq->spec_active || new_seq_len > seq->seq_len) return -1;
    allo_truncate_seq_to(kv, seq_id, new_seq_len);
    return 0;
}

int q4_allotrope_kv_remap_token(q4_allotrope_kv_t *kv,
                                uint32_t seq_id,
                                uint32_t dst_pos,
                                uint32_t src_pos) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    allo_seq_state_t *seq = &kv->seqs[seq_id];
    /* Fail closed: speculative remap MUST NEVER overwrite committed prefix tokens! */
    if (seq->spec_active && dst_pos < seq->spec_base_seq_len) return -1;
    if (src_pos >= seq->seq_len || dst_pos >= seq->seq_len) return -1;
    if (dst_pos == src_pos) return 0;

    const uint32_t s_bid  = seq->block_ids[src_pos / kv->cfg.page_tokens];
    const uint32_t s_tinp = src_pos % kv->cfg.page_tokens;
    const uint32_t d_bid  = seq->block_ids[dst_pos / kv->cfg.page_tokens];
    const uint32_t d_tinp = dst_pos % kv->cfg.page_tokens;
    const int32_t  s_ns   = kv->native_slot_by_block[s_bid];
    const int32_t  d_ns   = kv->native_slot_by_block[d_bid];

    float *k_tmp = kv->remap_k_scratch;
    float *v_tmp = kv->remap_v_scratch;

    for (uint32_t l = 0u; l < kv->cfg.n_layers; l++) {
        uint8_t *sk = NULL, *sv = NULL, *ss = NULL;
        uint8_t *dk = NULL, *dv = NULL, *ds = NULL;
        allo_backing_tok_ptrs(kv, s_bid, l, s_tinp, &sk, &sv, &ss);
        allo_backing_tok_ptrs(kv, d_bid, l, d_tinp, &dk, &dv, &ds);
        memcpy(dk, sk, kv->bak_k_bpt);
        memcpy(dv, sv, kv->bak_v_bpt);
        if (ds && ss && kv->bak_s_bpt > 0u) memcpy(ds, ss, kv->bak_s_bpt);

        if (d_ns >= 0) {
            uint8_t *dnk = NULL, *dnv = NULL, *dns = NULL;
            allo_native_tok_ptrs(kv, (uint32_t)d_ns, l, d_tinp, &dnk, &dnv, &dns);
            if (s_ns >= 0) {
                uint8_t *snk = NULL, *snv = NULL, *sns = NULL;
                allo_native_tok_ptrs(kv, (uint32_t)s_ns, l, s_tinp, &snk, &snv, &sns);
                memcpy(dnk, snk, kv->nat_k_bpt);
                memcpy(dnv, snv, kv->nat_v_bpt);
                if (dns && sns && kv->nat_s_bpt > 0u) memcpy(dns, sns, kv->nat_s_bpt);
            } else {
                const float *vc = allo_layer_v_center(kv, l);
                for (uint32_t kh = 0u; kh < kv->cfg.kv_heads; kh++) {
                    allo_decode_head(kv->cfg.backing_fmt, kv->cfg.kv_heads, kv->cfg.head_dim,
                                     kh, vc, sk, sv, ss,
                                     k_tmp + (size_t)kh * kv->cfg.head_dim,
                                     v_tmp + (size_t)kh * kv->cfg.head_dim);
                }
                allo_encode_tok(kv->cfg.native_fmt, kv->kv_dim, k_tmp, v_tmp, vc, dnk, dnv, dns);
            }
        }
    }
    return 0;
}

/* =========================================================================
 * Fail-Closed CRC32 Prefix Snapshot Serialization ("Q4AL")
 * ========================================================================= */

typedef struct allo_snap_hdr {
    uint32_t magic;            /* @0  Q4_ALLOTROPE_SNAP_MAGIC ("Q4AL") */
    uint32_t version;          /* @4  Q4_ALLOTROPE_SNAP_VER (1) */
    uint32_t n_layers;         /* @8  */
    uint32_t kv_heads;         /* @12 */
    uint32_t head_dim;         /* @16 */
    uint32_t page_tokens;      /* @20 */
    uint32_t seq_len;          /* @24 */
    uint32_t n_pages;          /* @28 */
    uint32_t n_native_saved;   /* @32 */
    uint8_t  backing_fmt;      /* @36 */
    uint8_t  native_fmt;       /* @37 */
    uint16_t flags;            /* @38 */
    uint64_t payload_bytes;    /* @40 */
    uint32_t payload_crc32;    /* @48 */
    uint32_t header_crc32;     /* @52 CRC32 over bytes [0..52) */
    uint32_t reserved[2];      /* @56..63 */
} allo_snap_hdr_t;

_Static_assert(sizeof(allo_snap_hdr_t) == 64u, "allo_snap_hdr_t must be 64 bytes");

typedef struct allo_snap_nat_rec {
    uint32_t seq_page_idx;
    uint32_t flags;
} allo_snap_nat_rec_t;

_Static_assert(sizeof(allo_snap_nat_rec_t) == 8u, "allo_snap_nat_rec_t must be 8 bytes");

size_t q4_allotrope_kv_snapshot_size(const q4_allotrope_kv_t *kv,
                                     uint32_t seq_id,
                                     bool include_native) {
    if (!kv || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return 0u;
    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    uint32_t n_nat = 0u;
    if (include_native) {
        for (uint32_t p = 0u; p < seq->n_pages; p++) {
            if (kv->native_slot_by_block[seq->block_ids[p]] >= 0) n_nat++;
        }
    }
    uint64_t bak_b = 0ULL, nat_rec_b = 0ULL, nat_data_b = 0ULL, pay = 0ULL, tot = 0ULL;
    if (!allo_mul_u64((uint64_t)seq->n_pages, (uint64_t)kv->bak_page_bytes, &bak_b) ||
        !allo_mul_u64((uint64_t)n_nat, (uint64_t)sizeof(allo_snap_nat_rec_t), &nat_rec_b) ||
        !allo_mul_u64((uint64_t)n_nat, (uint64_t)kv->nat_page_bytes, &nat_data_b) ||
        !allo_add_u64(bak_b, nat_rec_b, &pay) ||
        !allo_add_u64(pay, nat_data_b, &pay) ||
        !allo_add_u64((uint64_t)sizeof(allo_snap_hdr_t), pay, &tot) ||
        tot > (uint64_t)SIZE_MAX) {
        return 0u;
    }
    return (size_t)tot;
}

int q4_allotrope_kv_snapshot_save(const q4_allotrope_kv_t *kv,
                                  uint32_t seq_id,
                                  bool include_native,
                                  uint8_t *out_buf,
                                  size_t out_cap,
                                  size_t *out_written) {
    if (out_written) *out_written = 0u;
    if (!kv || !out_buf || seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (kv->seqs[seq_id].spec_active) return -1;

    const size_t need = q4_allotrope_kv_snapshot_size(kv, seq_id, include_native);
    if (need < sizeof(allo_snap_hdr_t) || out_cap < need) return -1;

    const allo_seq_state_t *seq = &kv->seqs[seq_id];
    uint8_t *p_cur = out_buf + sizeof(allo_snap_hdr_t);

    /* 1. Backing pages [0 .. n_pages - 1]. */
    for (uint32_t p = 0u; p < seq->n_pages; p++) {
        const uint32_t bid = seq->block_ids[p];
        memcpy(p_cur, kv->backing_base + (size_t)bid * kv->bak_page_bytes, kv->bak_page_bytes);
        p_cur += kv->bak_page_bytes;
    }

    /* 2. Optional native sidecar records + pages. */
    uint32_t n_nat = 0u;
    if (include_native) {
        for (uint32_t p = 0u; p < seq->n_pages; p++) {
            const uint32_t bid = seq->block_ids[p];
            const int32_t nslot = kv->native_slot_by_block[bid];
            if (nslot < 0) continue;
            allo_snap_nat_rec_t rec;
            rec.seq_page_idx = p;
            rec.flags        = (uint32_t)(kv->vpt[bid].flags & Q4_ALLO_PAGE_SINK_PINNED);
            memcpy(p_cur, &rec, sizeof(rec));
            p_cur += sizeof(rec);
            memcpy(p_cur, kv->native_base + (size_t)nslot * kv->nat_page_bytes, kv->nat_page_bytes);
            p_cur += kv->nat_page_bytes;
            n_nat++;
        }
    }

    const size_t pay_len = need - sizeof(allo_snap_hdr_t);
    allo_snap_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = Q4_ALLOTROPE_SNAP_MAGIC;
    hdr.version        = Q4_ALLOTROPE_SNAP_VER;
    hdr.n_layers       = kv->cfg.n_layers;
    hdr.kv_heads       = kv->cfg.kv_heads;
    hdr.head_dim       = kv->cfg.head_dim;
    hdr.page_tokens    = kv->cfg.page_tokens;
    hdr.seq_len        = seq->seq_len;
    hdr.n_pages        = seq->n_pages;
    hdr.n_native_saved = n_nat;
    hdr.backing_fmt    = (uint8_t)kv->cfg.backing_fmt;
    hdr.native_fmt     = (uint8_t)kv->cfg.native_fmt;
    hdr.flags          = include_native ? 1u : 0u;
    hdr.payload_bytes  = (uint64_t)pay_len;
    hdr.payload_crc32  = (pay_len > 0u) ? q4_allotrope_crc32(out_buf + sizeof(hdr), pay_len) : 0u;
    hdr.header_crc32   = q4_allotrope_crc32(&hdr, offsetof(allo_snap_hdr_t, header_crc32));
    memcpy(out_buf, &hdr, sizeof(hdr));

    if (out_written) *out_written = need;
    return 0;
}

int q4_allotrope_kv_snapshot_load(q4_allotrope_kv_t *kv,
                                  uint32_t seq_id,
                                  const uint8_t *buf,
                                  size_t buf_len) {
    if (!kv || !buf || buf_len < sizeof(allo_snap_hdr_t)) return -1;
    if (seq_id >= kv->cfg.max_seqs || !kv->seqs[seq_id].active) return -1;
    if (kv->seqs[seq_id].spec_active) return -1;

    /* Fail-closed header validation BEFORE mutating seq_id! */
    allo_snap_hdr_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != Q4_ALLOTROPE_SNAP_MAGIC || hdr.version != Q4_ALLOTROPE_SNAP_VER) return -1;
    const uint32_t expect_hcrc = q4_allotrope_crc32(&hdr, offsetof(allo_snap_hdr_t, header_crc32));
    if (hdr.header_crc32 != expect_hcrc) return -1;

    if (hdr.n_layers != kv->cfg.n_layers ||
        hdr.kv_heads != kv->cfg.kv_heads ||
        hdr.head_dim != kv->cfg.head_dim ||
        hdr.page_tokens != kv->cfg.page_tokens ||
        hdr.backing_fmt != (uint8_t)kv->cfg.backing_fmt) {
        return -1;
    }
    if (hdr.n_native_saved > 0u && hdr.native_fmt != (uint8_t)kv->cfg.native_fmt) return -1;
    if (hdr.n_native_saved > hdr.n_pages) return -1;

    const uint32_t expect_pages =
        (hdr.seq_len > 0u) ? ((hdr.seq_len + hdr.page_tokens - 1u) / hdr.page_tokens) : 0u;
    if (hdr.n_pages != expect_pages) return -1;

    /* Verify exact overflow-safe payload length and CRC32. */
    uint64_t bak_b = 0ULL, nat_rec_b = 0ULL, nat_data_b = 0ULL, pay = 0ULL;
    if (!allo_mul_u64((uint64_t)hdr.n_pages, (uint64_t)kv->bak_page_bytes, &bak_b) ||
        !allo_mul_u64((uint64_t)hdr.n_native_saved, (uint64_t)sizeof(allo_snap_nat_rec_t), &nat_rec_b) ||
        !allo_mul_u64((uint64_t)hdr.n_native_saved, (uint64_t)kv->nat_page_bytes, &nat_data_b) ||
        !allo_add_u64(bak_b, nat_rec_b, &pay) ||
        !allo_add_u64(pay, nat_data_b, &pay) ||
        pay != hdr.payload_bytes ||
        pay > (uint64_t)(buf_len - sizeof(allo_snap_hdr_t)) ||
        (size_t)pay != buf_len - sizeof(allo_snap_hdr_t)) {
        return -1;
    }
    const uint32_t expect_pcrc =
        (pay > 0ULL) ? q4_allotrope_crc32(buf + sizeof(hdr), (size_t)pay) : 0u;
    if (hdr.payload_crc32 != expect_pcrc) return -1;

    /* Pre-validate strictly ascending native record indices & block capacity BEFORE mutating! */
    const uint8_t *nat_scan = buf + sizeof(hdr) + (size_t)bak_b;
    for (uint32_t i = 0u; i < hdr.n_native_saved; i++) {
        allo_snap_nat_rec_t rec;
        memcpy(&rec, nat_scan, sizeof(rec));
        if (rec.seq_page_idx >= hdr.n_pages) return -1;
        if (i > 0u) {
            allo_snap_nat_rec_t prev;
            memcpy(&prev, nat_scan - (sizeof(rec) + kv->nat_page_bytes), sizeof(prev));
            if (rec.seq_page_idx <= prev.seq_page_idx) return -1;
        }
        nat_scan += sizeof(rec) + kv->nat_page_bytes;
    }

    allo_seq_state_t *seq = &kv->seqs[seq_id];
    const uint32_t avail_blks = kv->logical_free_top + seq->n_pages;
    if (hdr.n_pages > avail_blks || hdr.n_pages > seq->max_pages) return -1;

    /* Release existing pages of seq_id and populate restored pages cleanly. */
    allo_truncate_seq_to(kv, seq_id, 0u);
    const uint8_t *p_cur = buf + sizeof(hdr);
    for (uint32_t p = 0u; p < hdr.n_pages; p++) {
        const uint32_t bid = allo_alloc_logical_block(kv, seq_id, p, false);
        if (bid == Q4_ALLOTROPE_NULL_BLOCK) {
            allo_truncate_seq_to(kv, seq_id, 0u);
            return -1;
        }
        kv->vpt[bid].flags &= (uint8_t)~Q4_ALLO_PAGE_UNWRITTEN;
        memcpy(kv->backing_base + (size_t)bid * kv->bak_page_bytes, p_cur, kv->bak_page_bytes);
        p_cur += kv->bak_page_bytes;
        seq->block_ids[p] = bid;
        seq->n_pages++;
    }
    seq->seq_len = hdr.seq_len;

    /* Restore saved native sidecar pages up to available sidecar capacity (graceful fallback!). */
    for (uint32_t i = 0u; i < hdr.n_native_saved; i++) {
        allo_snap_nat_rec_t rec;
        memcpy(&rec, p_cur, sizeof(rec));
        p_cur += sizeof(rec);
        const uint32_t bid  = seq->block_ids[rec.seq_page_idx];
        const bool is_sink  = (rec.flags & Q4_ALLO_PAGE_SINK_PINNED) != 0u ||
                              (rec.seq_page_idx < kv->cfg.policy.sink_pages_per_seq);
        if (kv->plan.num_native_slots > 0u && allo_try_admit_native(kv, bid, is_sink, false)) {
            const int32_t nslot = kv->native_slot_by_block[bid];
            if (nslot >= 0) {
                memcpy(kv->native_base + (size_t)nslot * kv->nat_page_bytes,
                       p_cur, kv->nat_page_bytes);
            }
        }
        p_cur += kv->nat_page_bytes;
    }

    return 0;
}

/* =========================================================================
 * Telemetry & Plan Inspection
 * ========================================================================= */

void q4_allotrope_kv_get_stats(const q4_allotrope_kv_t *kv, q4_allotrope_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!kv) return;

    uint32_t sink_pinned = 0u;
    for (uint32_t bid = 1u; bid < kv->plan.num_logical_pages; bid++) {
        if ((kv->vpt[bid].flags & Q4_ALLO_PAGE_IN_USE) != 0u &&
            (kv->vpt[bid].flags & Q4_ALLO_PAGE_SINK_PINNED) != 0u &&
            kv->native_slot_by_block[bid] >= 0) {
            sink_pinned++;
        }
    }

    out->num_logical_pages     = kv->plan.num_logical_pages;
    out->used_logical_pages    = kv->plan.usable_logical_pages - kv->logical_free_top;
    out->num_native_slots      = kv->plan.num_native_slots;
    out->used_native_slots     = kv->plan.num_native_slots - kv->native_free_top;
    out->sink_pinned_pages     = sink_pinned;
    out->active_seqs           = kv->active_seqs;
    out->arena_bytes           = (uint64_t)kv->arena_bytes;
    out->total_writes          = kv->stat_total_writes;
    out->native_write_throughs = kv->stat_native_write_throughs;
    out->native_admissions     = kv->stat_native_admissions;
    out->native_demotions      = kv->stat_native_demotions;
    out->spec_begins           = kv->stat_spec_begins;
    out->spec_commits          = kv->stat_spec_commits;
    out->spec_rollbacks        = kv->stat_spec_rollbacks;
    out->attn_native_tokens    = kv->stat_attn_native_tokens;
    out->attn_backing_tokens   = kv->stat_attn_backing_tokens;
}

void q4_allotrope_kv_get_plan(const q4_allotrope_kv_t *kv, q4_allotrope_budget_plan_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!kv) return;
    *out = kv->plan;
}
