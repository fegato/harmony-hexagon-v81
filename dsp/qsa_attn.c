/* SPDX-License-Identifier: Apache-2.0 */
/* qsa_attn.c - Exact Qwen Sparse Attention (QSA) for 10 trunk layers (L % 4 == 3)
 * plus Dec 7 2026 MTP block (L == 40, slot 10).
 *
 * Features & 1M-Context Safety (#41):
 *   - Interleaved attn_q [16, 2, 256] (per-head Q | gate, sigmoid output gate)
 *   - Partial IMRoPE (N_ROT=64, theta=1e7, Cody-Waite double modular angle reduction!)
 *   - 64-bit byte offsets everywhere (zero 32-bit overflow past 4 GiB at 1M ctx!)
 *   - All 4 KV cache formats:
 *       Q4_KV_FMT_FP16     (0): FP16 K & V
 *       Q4_KV_FMT_INT8_SYM (1): INT8 g=64 K & V + FP16 scales
 *       Q4_KV_FMT_BF16     (2): BF16 K & V
 *       Q4_KV_FMT_K8V4_G64 (3): K=INT8 g=64 (RoPE[0..63] isolated!), V=INT4 g=64
 *                               mid-riser centered by optional Q4_TID_KV_V_CENTER[512]
 *   - Optional host_kv_store_fn / host_kv_load_fn hooks for dynamic paged KV + UFS spill
 *   - Lazy-growing R=4 block indexer (ix_pooled grows on demand up to 1M/4+1 blocks),
 *     FP16-rounded incoming ki, ix_dead at pos=0, +1e9f unfinished tail priority,
 *     width = min(n_kv, 2048 + (n_kv % 4)), lowest-index tie-break
 *   - Parallel 16-head Flash online softmax (GQA 8:1, scale = 0.0625f)
 */
#include "q4_dsp_internal.h"
#include "qsa_moonshot_hvx.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static inline void *qsa_alloc_128(size_t bytes) {
#ifdef __hexagon__
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    return memalign(128u, sz ? sz : 128u);
#else
    return malloc(bytes ? bytes : 1u);
#endif
}

static inline void qsa_f32_to_bf16_128(uint16_t *dst, const float *src) {
    for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
        dst[d] = q4_f32_to_bf16_bits(src[d]);
    }
}

static inline float qsa_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline int qsa_norm_p1(const q4_engine_ctx_t *ctx, const q4_tensor_view_t *tv) {
    return ((tv && (tv->flags & Q4_TFLAG_NORM_PLUS_ONE)) ||
            (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
}

static inline int32_t qsa_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* =========================================================================
 * KV Cache Store / Load (64-bit offsets; all 4 formats + paged-KV hooks)
 * ========================================================================= */

static void qsa_kv_ptrs(const q4_state_desc_t *st, uint32_t slot,
                        uint64_t *k_base, uint64_t *v_base, uint64_t *s_base,
                        uint32_t *layer_off_idx) {
    if (slot == Q4_QSA_LAYERS) {
        *k_base = st->mtp_k_vaddr;
        *v_base = st->mtp_v_vaddr;
        *s_base = st->mtp_kv_scale_vaddr;
        *layer_off_idx = 0u;
    } else {
        *k_base = st->qsa_k_vaddr;
        *v_base = st->qsa_v_vaddr;
        *s_base = st->qsa_kv_scale_vaddr;
        *layer_off_idx = slot;
    }
}

/* =========================================================================
 * Wave-9 Pillar 1: True 1M NPU QSA KV Paging ("4KVP" Hot Ring + Gather Arena
 * + miss_mb KV_EVICT/KV_FETCH + v81+ EXT_VA40 Indexer uDMA)
 * ========================================================================= */

static inline const q4_kv_paging_desc_t *qsa_get_kvp(const q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->state || ctx->state->qsa_k_idx_pending == 0ULL) return NULL;
    const q4_kv_paging_desc_t *kvp =
        (const q4_kv_paging_desc_t *)(uintptr_t)ctx->state->qsa_k_idx_pending;
    if (kvp->magic != Q4_KV_PAGING_MAGIC || kvp->version != Q4_KV_PAGING_VER) return NULL;
    if (kvp->ring_cap_toks < 256u || (kvp->ring_cap_toks & 63u) != 0u) return NULL;
    if (kvp->logical_max_ctx < kvp->ring_cap_toks) return NULL;
    return kvp;
}

static inline uint32_t qsa_kvp_hot_pages(const q4_kv_paging_desc_t *kvp) {
    uint32_t rp = kvp->ring_cap_toks >> 6;
    uint32_t rw = (kvp->verify_runway_toks >= 64u) ? (kvp->verify_runway_toks >> 6) : 1u;
    if (rw >= rp) rw = 1u;
    return rp - rw;
}

static inline void qsa_kv_fmt_bpt(uint32_t kv_fmt, uint32_t *kbpt, uint32_t *vbpt, uint32_t *sbpt) {
    if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
        *kbpt = 512u; *vbpt = 256u; *sbpt = 32u;
    } else if (kv_fmt == Q4_KV_FMT_INT8_SYM) {
        *kbpt = 512u; *vbpt = 512u; *sbpt = 32u;
    } else {
        *kbpt = 1024u; *vbpt = 1024u; *sbpt = 0u;
    }
}

static inline int qsa_kvp_ext40_idx_active(const q4_engine_ctx_t *ctx,
                                           const q4_kv_paging_desc_t *kvp) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (!ctx || !kvp || !(kvp->flags & Q4_KVP_FLAG_EXT40_IDX)) return 0;
    if (kvp->idx_ext40_vaddr == 0ULL || kvp->idx_layer_stride_b < 512ULL || kvp->idx_cap_blocks < 2u) {
        return 0;
    }
    q4_vtcm_arena_t *vtcm = ctx->sess ? q4_session_vtcm(ctx->sess) : NULL;
    q4_dma_ctx_t    *dma  = ctx->sess ? q4_session_dma(ctx->sess)  : NULL;
    if (!vtcm || !dma || !dma->udma_enabled || !vtcm->qsa.idx_scratch ||
        vtcm->qsa.idx_bytes < 512u * 1024u) {
        return 0;
    }
    return 1;
#else
    (void)ctx; (void)kvp;
    return 0;
#endif
}

static __attribute__((noinline)) int qsa_kvp_mb_roundtrip(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t n_misses, uint32_t n_hits,
    uint32_t batch_k, uint32_t req_flags) {
    q4_miss_mailbox_t *mb = ctx ? ctx->miss_mb : NULL;
    if (!mb) return Q4_ERR_MISS_IO_FAIL;

    for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
        __atomic_store_n(&mb->host_ready_bitmap[w],   0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb->host_offload_bitmap[w], 0ULL, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&mb->host_err_count, 0u, __ATOMIC_RELAXED);
    if ((req_flags & Q4_MB_FLAG_KV_FETCH) && n_misses > 0u) {
        size_t eb = (size_t)n_misses * sizeof(uint32_t);
        if (eb > sizeof(mb->entries)) eb = sizeof(mb->entries);
        q4_dcache_flush_inv(&mb->entries[0], eb);
    }
    q4_dcache_flush_inv(&mb->host_ack_seq, Q4_IPC_CACHELINE);

    mb->layer_id  = slot;
    mb->n_misses  = n_misses;
    mb->n_hits    = n_hits;
    mb->batch_k   = batch_k;
    mb->req_flags = req_flags;

    uint64_t req_seq = mb->dsp_req_seq + 1ULL;
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    __atomic_store_n(&mb->dsp_req_seq, req_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);

    if (ctx->host_kv_mb_fn) {
        int hrc = ctx->host_kv_mb_fn(ctx->host_kv_mb_user, mb);
        if (hrc != Q4_OK) return hrc;
        return (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u)
             ? Q4_ERR_MISS_IO_FAIL : Q4_OK;
    }

    const uint64_t wd_limit = q4_session_watchdog_limit(ctx->sess);
    const uint64_t wd_start = q4_read_pcycles();
    uint32_t spins = 0u;
    for (;;) {
        q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
        if (__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE) == req_seq) {
            break;
        }
        if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
            return Q4_ERR_MISS_IO_FAIL;
        }
        if (q4_session_abort_requested(ctx->sess)) {
            return Q4_ERR_WATCHDOG;
        }
        if ((++spins & 0xFFFu) == 0u) {
            uint64_t now = q4_read_pcycles();
            if (now > wd_start && (now - wd_start) > wd_limit) {
                return Q4_ERR_WATCHDOG;
            }
        }
#ifdef __hexagon__
        __asm__ volatile("pause(#32)" ::: "memory");
#endif
    }
    return (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u)
         ? Q4_ERR_MISS_IO_FAIL : Q4_OK;
}

static __attribute__((noinline)) int qsa_kvp_evict_to(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t target_evicted) {
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (!kvp || slot > Q4_QSA_LAYERS) return Q4_OK;
    if (target_evicted <= ctx->qsa_evicted_pages[slot]) return Q4_OK;
    const uint32_t ring_pages = kvp->ring_cap_toks >> 6;

    const q4_state_desc_t *st = ctx->state;
    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    uint32_t kbpt, vbpt, sbpt;
    qsa_kv_fmt_bpt(st->kv_format, &kbpt, &vbpt, &sbpt);

    while (ctx->qsa_evicted_pages[slot] < target_evicted) {
        const uint32_t lp    = ctx->qsa_evicted_pages[slot];
        const uint32_t rpage = lp % ring_pages;
        const uint64_t tok0  = (uint64_t)lidx * (uint64_t)kvp->ring_cap_toks + (uint64_t)rpage * 64ULL;
        if (kb && kbpt) q4_dcache_clean((const void *)(uintptr_t)(kb + tok0 * (uint64_t)kbpt), 64u * kbpt);
        if (vb && vbpt) q4_dcache_clean((const void *)(uintptr_t)(vb + tok0 * (uint64_t)vbpt), 64u * vbpt);
        if (sb && sbpt) q4_dcache_clean((const void *)(uintptr_t)(sb + tok0 * (uint64_t)sbpt), 64u * sbpt);

        const uint32_t ev_bk = (64u << 16) | rpage;
        int rc = qsa_kvp_mb_roundtrip(ctx, slot, 1u, lp, ev_bk, Q4_MB_FLAG_KV_EVICT);
        if (rc != Q4_OK) return rc;
        ctx->qsa_evicted_pages[slot] = lp + 1u;
    }
    return Q4_OK;
}

static __attribute__((noinline)) int qsa_kvp_evict_if_needed(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t end_pos) {
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (!kvp || slot > Q4_QSA_LAYERS) return Q4_OK;
    const uint32_t hot_pages  = qsa_kvp_hot_pages(kvp);
    const uint32_t need_pages = (end_pos + 63u) >> 6;
    if (need_pages <= ctx->qsa_evicted_pages[slot] + hot_pages) return Q4_OK;
    return qsa_kvp_evict_to(ctx, slot, need_pages - hot_pages);
}

static __attribute__((noinline)) int qsa_kvp_fetch_blocks_chunked(
    q4_engine_ctx_t *ctx, uint32_t slot, const q4_kv_paging_desc_t *kvp,
    const uint32_t *cold_blks, uint32_t n_cold) {
    if (n_cold == 0u) return Q4_OK;
    if (!kvp || !ctx->miss_mb) return Q4_ERR_MISS_IO_FAIL;
    if (n_cold > kvp->gather_cap_blocks) return Q4_ERR_CTX_OVERFLOW;

    for (uint32_t off = 0u; off < n_cold; off += 2048u) {
        uint32_t cnt = (off + 2048u <= n_cold) ? 2048u : (n_cold - off);
        memcpy(ctx->miss_mb->entries, cold_blks + off, (size_t)cnt * sizeof(uint32_t));
        int rc = qsa_kvp_mb_roundtrip(ctx, slot, cnt, off, 0u, Q4_MB_FLAG_KV_FETCH);
        if (rc != Q4_OK) return rc;
    }
    uint32_t kbpt, vbpt, sbpt;
    qsa_kv_fmt_bpt(ctx->state->kv_format, &kbpt, &vbpt, &sbpt);
    const size_t n_tok = (size_t)n_cold * 4u;
    if (kvp->gather_k_vaddr && kbpt) {
        q4_dcache_invalidate((const void *)(uintptr_t)kvp->gather_k_vaddr, n_tok * kbpt);
    }
    if (kvp->gather_v_vaddr && vbpt) {
        q4_dcache_invalidate((const void *)(uintptr_t)kvp->gather_v_vaddr, n_tok * vbpt);
    }
    if (kvp->gather_s_vaddr && sbpt) {
        q4_dcache_invalidate((const void *)(uintptr_t)kvp->gather_s_vaddr, n_tok * sbpt);
    }
    return Q4_OK;
}

static __attribute__((noinline)) int qsa_kvp_prepare_sel_cold(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t *sel_buf, uint32_t n_sel) {
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (!kvp || slot > Q4_QSA_LAYERS || ctx->qsa_evicted_pages[slot] == 0u || n_sel == 0u) {
        return Q4_OK;
    }
    const uint32_t ring_min_pos = ctx->qsa_evicted_pages[slot] * 64u;
    uint32_t *cold_blks = (uint32_t *)ctx->worker_dq;
    if (!cold_blks) return Q4_ERR_INTERNAL;
    uint32_t n_cold = 0u;
    for (uint32_t m = 0u; m < n_sel; m++) {
        uint32_t cell = sel_buf[m];
        if (cell >= ring_min_pos) continue;
        uint32_t blk = cell >> 2;
        if (n_cold == 0u || cold_blks[n_cold - 1u] != blk) {
            if (n_cold >= kvp->gather_cap_blocks || n_cold >= 12288u) return Q4_ERR_CTX_OVERFLOW;
            cold_blks[n_cold++] = blk;
        }
        uint32_t gslot = n_cold - 1u;
        sel_buf[m] = Q4_KV_GATHER_TAG | (gslot * 4u + (cell & 3u));
    }
    if (n_cold == 0u) return Q4_OK;
    return qsa_kvp_fetch_blocks_chunked(ctx, slot, kvp, cold_blks, n_cold);
}

/* =========================================================================
 * Wave 2A-3a (EG-B9 GO_FP16_TAIL): Rolling FP16 Recent-Token KV Tail (W=128)
 *   - 2.50 MiB ring (10 QSA layers x 128 tokens x 1024 fp16 [K0,K1,V0,V1])
 *     + 10 KiB epoch|pos tags; lazily allocated ONLY on Q4_KV_FMT_K8V4_G64.
 *   - Graceful NULL / OOM / Q4_STEP_FLAG_REF_C_KERNELS fallback to K8V4.
 *   - Exact invalidation on reset, sync-state(dir=1), Q4PC restore, agent
 *     switch, rollback (n_keep==0 or pos_start rewind), and tree compaction.
 * ========================================================================= */
void q4_qsa_fp16_tail_invalidate_all(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    ctx->qsa_fp16_tail_epoch++;
    if (ctx->qsa_fp16_tail_epoch == 0u) {
        ctx->qsa_fp16_tail_epoch = 1u;
        if (ctx->qsa_fp16_tail_tags) {
            memset(ctx->qsa_fp16_tail_tags, 0,
                   (size_t)Q4_QSA_LAYERS * Q4_QSA_FP16_TAIL_W * sizeof(uint64_t));
        }
    }
    memset(ctx->qsa_fp16_tail_high_pos, 0, sizeof(ctx->qsa_fp16_tail_high_pos));
}

void q4_qsa_fp16_tail_invalidate_from(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t min_pos) {
    if (!ctx || slot >= Q4_QSA_LAYERS) return;
    if (ctx->qsa_fp16_tail_tags && ctx->qsa_fp16_tail_epoch != 0u) {
        const uint64_t ep = (uint64_t)ctx->qsa_fp16_tail_epoch;
        uint64_t *tags = ctx->qsa_fp16_tail_tags + (size_t)slot * Q4_QSA_FP16_TAIL_W;
        for (uint32_t r = 0u; r < Q4_QSA_FP16_TAIL_W; r++) {
            uint64_t tg = __atomic_load_n(&tags[r], __ATOMIC_RELAXED);
            if ((tg >> 32) == ep && (uint32_t)tg >= min_pos) {
                __atomic_store_n(&tags[r], 0ULL, __ATOMIC_RELAXED);
            }
        }
    }
    if (ctx->qsa_fp16_tail_high_pos[slot] > min_pos) {
        ctx->qsa_fp16_tail_high_pos[slot] = min_pos;
    }
}

void q4_qsa_fp16_tail_invalidate_all_from(q4_engine_ctx_t *ctx, uint32_t min_pos) {
    if (!ctx) return;
    for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) {
        q4_qsa_fp16_tail_invalidate_from(ctx, s, min_pos);
    }
}

static __attribute__((noinline)) int qsa_ensure_fp16_tail(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->state || ctx->state->kv_format != Q4_KV_FMT_K8V4_G64 ||
        ctx->qsa_fp16_tail_alloc_failed ||
        ctx->agent_rt.active_slot_id != Q4_AGENT_SLOT_NONE) {
        return 0;
    }
    if (ctx->qsa_fp16_tail && ctx->qsa_fp16_tail_tags) {
        if (ctx->qsa_fp16_tail_epoch == 0u) ctx->qsa_fp16_tail_epoch = 1u;
        return 1;
    }
    const size_t data_b = (size_t)Q4_QSA_LAYERS * Q4_QSA_FP16_TAIL_W * 1024u * sizeof(uint16_t);
    const size_t tags_b = (size_t)Q4_QSA_LAYERS * Q4_QSA_FP16_TAIL_W * sizeof(uint64_t);
    uint16_t *data = (uint16_t *)qsa_alloc_128(data_b);
    uint64_t *tags = data ? (uint64_t *)qsa_alloc_128(tags_b) : NULL;
    if (!data || !tags) {
        free(data);
        free(tags);
        ctx->qsa_fp16_tail_alloc_failed = 1u;
        return 0;
    }
    memset(tags, 0, tags_b);
    ctx->qsa_fp16_tail      = data;
    ctx->qsa_fp16_tail_tags = tags;
    if (ctx->qsa_fp16_tail_epoch == 0u) ctx->qsa_fp16_tail_epoch = 1u;
    return 1;
}

static inline int qsa_fp16_tail_has(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos) {
    if (slot >= Q4_QSA_LAYERS || (pos & Q4_KV_GATHER_TAG) != 0u ||
        !ctx->qsa_fp16_tail || !ctx->qsa_fp16_tail_tags || ctx->qsa_fp16_tail_epoch == 0u ||
        ctx->host_kv_load_fn != NULL ||
        ctx->agent_rt.active_slot_id != Q4_AGENT_SLOT_NONE) {
        return 0;
    }
    const uint64_t want = ((uint64_t)ctx->qsa_fp16_tail_epoch << 32) | (uint64_t)pos;
    const uint64_t got  = __atomic_load_n(
        &ctx->qsa_fp16_tail_tags[(size_t)slot * Q4_QSA_FP16_TAIL_W + (pos & (Q4_QSA_FP16_TAIL_W - 1u))],
        __ATOMIC_ACQUIRE);
    return (got == want) ? 1 : 0;
}

static inline void qsa_fp16_tail_load_head_unchecked(const q4_engine_ctx_t *ctx, uint32_t slot,
                                                     uint32_t pos, uint32_t kh,
                                                     float *k_out, float *v_out) {
    const uint32_t ring = pos & (Q4_QSA_FP16_TAIL_W - 1u);
    const uint16_t *ent = ctx->qsa_fp16_tail + ((size_t)slot * Q4_QSA_FP16_TAIL_W + ring) * 1024u;
    const uint16_t *ks  = ent + (size_t)kh * 256u;
    const uint16_t *vs  = ent + 512u + (size_t)kh * 256u;
#ifdef __hexagon__
    if ((((uintptr_t)k_out | (uintptr_t)v_out) & 127u) == 0u) {
        q4_hvx_f16_to_f32_v81(ks, k_out, 256u);
        q4_hvx_f16_to_f32_v81(vs, v_out, 256u);
        return;
    }
#endif
    for (uint32_t i = 0u; i < 256u; i++) {
        k_out[i] = q4_f16_to_f32_bits(ks[i]);
        v_out[i] = q4_f16_to_f32_bits(vs[i]);
    }
}

static inline void qsa_fp16_tail_store_tok(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                                           const float *k_512, const float *v_512,
                                           uint32_t tail_min_pos, int use_ref, int allow_alloc) {
    if (slot >= Q4_QSA_LAYERS || ctx->host_kv_store_fn != NULL) return;
    const uint32_t ring = pos & (Q4_QSA_FP16_TAIL_W - 1u);
    if (use_ref) {
        if (ctx->qsa_fp16_tail_tags) {
            __atomic_store_n(&ctx->qsa_fp16_tail_tags[(size_t)slot * Q4_QSA_FP16_TAIL_W + ring],
                             0ULL, __ATOMIC_RELEASE);
        }
        return;
    }
    if (pos < tail_min_pos) return;
    if (allow_alloc && !qsa_ensure_fp16_tail(ctx)) return;
    if (!ctx->qsa_fp16_tail || !ctx->qsa_fp16_tail_tags || ctx->qsa_fp16_tail_epoch == 0u) return;

    uint16_t *ent = ctx->qsa_fp16_tail + ((size_t)slot * Q4_QSA_FP16_TAIL_W + ring) * 1024u;
#ifdef __hexagon__
    if ((((uintptr_t)k_512 | (uintptr_t)v_512) & 127u) == 0u) {
        q4_hvx_f32_to_f16_v81(k_512, ent,        512u);
        q4_hvx_f32_to_f16_v81(v_512, ent + 512u, 512u);
    } else
#endif
    {
        for (uint32_t i = 0u; i < 512u; i++) {
            ent[i]        = q4_f32_to_f16_bits(k_512[i]);
            ent[512u + i] = q4_f32_to_f16_bits(v_512[i]);
        }
    }
    const uint64_t tag = ((uint64_t)ctx->qsa_fp16_tail_epoch << 32) | (uint64_t)pos;
    __atomic_store_n(&ctx->qsa_fp16_tail_tags[(size_t)slot * Q4_QSA_FP16_TAIL_W + ring],
                     tag, __ATOMIC_RELEASE);
}

static inline void qsa_fp16_tail_copy_slot(q4_engine_ctx_t *ctx, uint32_t slot,
                                           uint32_t dst_pos, uint32_t src_pos) {
    if (slot >= Q4_QSA_LAYERS || !ctx->qsa_fp16_tail || !ctx->qsa_fp16_tail_tags ||
        ctx->qsa_fp16_tail_epoch == 0u || dst_pos == src_pos) {
        return;
    }
    const uint64_t ep   = (uint64_t)ctx->qsa_fp16_tail_epoch;
    uint64_t *tags      = ctx->qsa_fp16_tail_tags + (size_t)slot * Q4_QSA_FP16_TAIL_W;
    const uint32_t s_r  = src_pos & (Q4_QSA_FP16_TAIL_W - 1u);
    const uint32_t d_r  = dst_pos & (Q4_QSA_FP16_TAIL_W - 1u);
    if (__atomic_load_n(&tags[s_r], __ATOMIC_ACQUIRE) == ((ep << 32) | (uint64_t)src_pos)) {
        uint16_t *dst_e = ctx->qsa_fp16_tail + ((size_t)slot * Q4_QSA_FP16_TAIL_W + d_r) * 1024u;
        const uint16_t *src_e = ctx->qsa_fp16_tail + ((size_t)slot * Q4_QSA_FP16_TAIL_W + s_r) * 1024u;
        memcpy(dst_e, src_e, 1024u * sizeof(uint16_t));
        __atomic_store_n(&tags[d_r], (ep << 32) | (uint64_t)dst_pos, __ATOMIC_RELEASE);
    } else {
        __atomic_store_n(&tags[d_r], 0ULL, __ATOMIC_RELEASE);
    }
}

/* BUG-6 (llama.cpp#35241): branch-free, qf32-free IEEE-754 non-finite (NaN / +/-Inf) detector
 * for Hexagon HVX KV quantization guard (routes any NaN/Inf group to exact scalar propagation). */
#ifdef __hexagon__
static __attribute__((noinline)) int qsa_has_nonfinite_512(const float *x) {
    uint32_t bad = 0u;
    for (uint32_t i = 0u; i < 512u; i++) {
        uint32_t w;
        memcpy(&w, x + i, sizeof(w));
        bad |= ((w & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    }
    return (int)bad;
}
#endif

static int qsa_kv_store_ex(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                           const float *k_512, const float *v_512, const float *v_center,
                           int use_ref, uint32_t tail_min_pos, int allow_tail_alloc) {
    (void)use_ref;
    if (ctx->host_kv_store_fn) {
        return ctx->host_kv_store_fn(ctx->host_kv_user, slot, pos, k_512, v_512);
    }
    const q4_state_desc_t *st = ctx->state;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const uint32_t max_pos = kvp ? kvp->logical_max_ctx : st->max_ctx_len;
    if (pos >= max_pos) return Q4_ERR_CTX_OVERFLOW;

    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb) return Q4_ERR_NOT_INIT;

    const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    const uint32_t store_pos   = kvp ? (pos % kvp->ring_cap_toks) : pos;
    const uint64_t tok_idx     = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)store_pos;
    if (st->kv_format == Q4_KV_FMT_FP16) {
        uint16_t *kd = (uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL);
        uint16_t *vd = (uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL);
        for (uint32_t i = 0u; i < 512u; i++) {
            kd[i] = q4_f32_to_f16_bits(k_512[i]);
            vd[i] = q4_f32_to_f16_bits(v_512[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_BF16) {
        uint16_t *kd = (uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL);
        uint16_t *vd = (uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref) {
            q4_hvx_f32_to_bf16_512_v81(k_512, kd);
            q4_hvx_f32_to_bf16_512_v81(v_512, vd);
        } else
#endif
        for (uint32_t i = 0u; i < 512u; i++) {
            kd[i] = q4_f32_to_bf16_bits(k_512[i]);
            vd[i] = q4_f32_to_bf16_bits(v_512[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        if (!sb) return Q4_ERR_NOT_INIT;
        int8_t   *kd = (int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
        int8_t   *vd = (int8_t   *)(uintptr_t)(vb + tok_idx * 512ULL);
        uint16_t *sd = (uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL); /* [0..7]=K, [8..15]=V */
#ifdef __hexagon__
        if (!use_ref && __builtin_expect(!qsa_has_nonfinite_512(k_512) &&
                                         !qsa_has_nonfinite_512(v_512), 1)) {
            float ak8[8] __attribute__((aligned(8)));
            float av8[8] __attribute__((aligned(8)));
            float sk8[8] __attribute__((aligned(8)));
            float sv8[8] __attribute__((aligned(8)));
            q4_hvx_kv_amax8_f32_v81(k_512, NULL, NULL, ak8);
            q4_hvx_kv_amax8_f32_v81(v_512, NULL, NULL, av8);
            for (uint32_t g = 0u; g < 8u; g++) {
                uint16_t sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                uint16_t sv16 = q4_f32_to_f16_bits(av8[g] / 127.0f);
                sd[g]      = sk16;
                sd[8u + g] = sv16;
                sk8[g] = q4_f16_to_f32_bits(sk16);
                sv8[g] = q4_f16_to_f32_bits(sv16);
            }
            q4_hvx_kv_quant_k8_512_v81(k_512, sk8, kd);
            q4_hvx_kv_quant_k8_512_v81(v_512, sv8, vd);
        } else
#endif
        for (uint32_t g = 0u; g < 8u; g++) {
            float ak = 0.0f, av = 0.0f;
            int k_nan = 0, k_inf = 0, v_nan = 0, v_inf = 0;
            for (uint32_t i = 0u; i < 64u; i++) {
                float kv = k_512[g * 64u + i];
                float vv = v_512[g * 64u + i];
                if (isnan(kv))      k_nan = 1;
                else if (isinf(kv)) k_inf = 1;
                else {
                    float fk = fabsf(kv);
                    if (fk > ak) ak = fk;
                }
                if (isnan(vv))      v_nan = 1;
                else if (isinf(vv)) v_inf = 1;
                else {
                    float fv = fabsf(vv);
                    if (fv > av) av = fv;
                }
            }
            if (k_nan) {
                sd[g] = 0x7E00u; /* FP16 qNaN: propagate NaN, never mask to 0 or UB lrintf(NaN) */
                memset(kd + g * 64u, 1, 64u);
            } else if (k_inf) {
                sd[g] = 0x7C00u; /* FP16 +Inf */
                for (uint32_t i = 0u; i < 64u; i++) {
                    float kv = k_512[g * 64u + i];
                    kd[g * 64u + i] = isinf(kv) ? (int8_t)((kv < 0.0f) ? -127 : 127) : (int8_t)0;
                }
            } else {
                uint16_t sk16 = q4_f32_to_f16_bits(ak / 127.0f);
                sd[g] = sk16;
                float sk = q4_f16_to_f32_bits(sk16);
                float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    kd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(k_512[g * 64u + i] * ik), -127, 127);
                }
            }
            if (v_nan) {
                sd[8u + g] = 0x7E00u;
                memset(vd + g * 64u, 1, 64u);
            } else if (v_inf) {
                sd[8u + g] = 0x7C00u;
                for (uint32_t i = 0u; i < 64u; i++) {
                    float vv = v_512[g * 64u + i];
                    vd[g * 64u + i] = isinf(vv) ? (int8_t)((vv < 0.0f) ? -127 : 127) : (int8_t)0;
                }
            } else {
                uint16_t sv16 = q4_f32_to_f16_bits(av / 127.0f);
                sd[8u + g] = sv16;
                float sv = q4_f16_to_f32_bits(sv16);
                float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    vd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(v_512[g * 64u + i] * iv), -127, 127);
                }
            }
        }
    } else if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        /* 1M-context K8V4_G64: K=INT8 g=64 (group 0 = RoPE[0..63] isolated!),
         * V=INT4 g=64 mid-riser (2q-15)*(s/2) centered by optional kv_v_center[512]. */
        if (!sb) return Q4_ERR_NOT_INIT;
        int8_t   *kd = (int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
        uint8_t  *vd = (uint8_t  *)(uintptr_t)(vb + tok_idx * 256ULL);
        uint16_t *sd = (uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref && __builtin_expect(!qsa_has_nonfinite_512(k_512) &&
                                         !qsa_has_nonfinite_512(v_512) &&
                                         (!v_center || !qsa_has_nonfinite_512(v_center)), 1)) {
            /* Issue #81: direct v_center in HVX registers -> 0 B vc_tmp[512] stack alloc! */
            float ak8[8] __attribute__((aligned(8)));
            float av8[8] __attribute__((aligned(8)));
            float sk8[8] __attribute__((aligned(8)));
            float sv8[8] __attribute__((aligned(8)));
            q4_hvx_kv_amax8_f32_v81(k_512, NULL, NULL, ak8);
            q4_hvx_kv_amax8_f32_v81(v_512, v_center, NULL, av8);
            for (uint32_t g = 0u; g < 8u; g++) {
                uint16_t sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                uint16_t sv16 = q4_f32_to_f16_bits(av8[g] / 7.5f);
                sd[g]      = sk16;
                sd[8u + g] = sv16;
                sk8[g] = q4_f16_to_f32_bits(sk16);
                sv8[g] = q4_f16_to_f32_bits(sv16);
            }
            q4_hvx_kv_quant_k8_512_v81(k_512, sk8, kd);
            q4_hvx_kv_quant_v4_512_v81(v_512, v_center, sv8, vd);
        } else
#endif
        for (uint32_t g = 0u; g < 8u; g++) {
            float ak = 0.0f, av = 0.0f;
            int k_nan = 0, k_inf = 0, v_nan = 0, v_inf = 0;
            for (uint32_t i = 0u; i < 64u; i++) {
                uint32_t idx = g * 64u + i;
                float kv = k_512[idx];
                float vc = v_512[idx] - (v_center ? v_center[idx] : 0.0f);
                if (isnan(kv))      k_nan = 1;
                else if (isinf(kv)) k_inf = 1;
                else {
                    float fk = fabsf(kv);
                    if (fk > ak) ak = fk;
                }
                if (isnan(vc))      v_nan = 1;
                else if (isinf(vc)) v_inf = 1;
                else {
                    float fv = fabsf(vc);
                    if (fv > av) av = fv;
                }
            }
            if (k_nan) {
                sd[g] = 0x7E00u; /* FP16 qNaN: propagate NaN, never mask to 0 or UB lrintf(NaN) */
                memset(kd + g * 64u, 1, 64u);
            } else if (k_inf) {
                sd[g] = 0x7C00u;
                for (uint32_t i = 0u; i < 64u; i++) {
                    float kv = k_512[g * 64u + i];
                    kd[g * 64u + i] = isinf(kv) ? (int8_t)((kv < 0.0f) ? -127 : 127) : (int8_t)0;
                }
            } else {
                uint16_t sk16 = q4_f32_to_f16_bits(ak / 127.0f);
                sd[g] = sk16;
                float sk = q4_f16_to_f32_bits(sk16);
                float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    kd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(k_512[g * 64u + i] * ik), -127, 127);
                }
            }
            if (v_nan) {
                sd[8u + g] = 0x7E00u;
                memset(vd + g * 32u, 0x88, 32u); /* q=8 -> (2*8-15)=+1 != 0 -> dequant = NaN */
            } else if (v_inf) {
                sd[8u + g] = 0x7C00u;
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint32_t i0 = g * 64u + 2u * i;
                    uint32_t i1 = i0 + 1u;
                    float v0 = v_512[i0] - (v_center ? v_center[i0] : 0.0f);
                    float v1 = v_512[i1] - (v_center ? v_center[i1] : 0.0f);
                    uint8_t q0 = isinf(v0) ? (uint8_t)((v0 < 0.0f) ? 0u : 15u) : 7u;
                    uint8_t q1 = isinf(v1) ? (uint8_t)((v1 < 0.0f) ? 0u : 15u) : 7u;
                    vd[g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
                }
            } else {
                uint16_t sv16 = q4_f32_to_f16_bits(av / 7.5f);
                sd[8u + g] = sv16;
                float sv = q4_f16_to_f32_bits(sv16);
                float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint32_t i0 = g * 64u + 2u * i;
                    uint32_t i1 = i0 + 1u;
                    float v0 = v_512[i0] - (v_center ? v_center[i0] : 0.0f);
                    float v1 = v_512[i1] - (v_center ? v_center[i1] : 0.0f);
                    uint8_t q0 = (uint8_t)qsa_clamp_i32((int32_t)lrintf(v0 * iv + 7.5f), 0, 15);
                    uint8_t q1 = (uint8_t)qsa_clamp_i32((int32_t)lrintf(v1 * iv + 7.5f), 0, 15);
                    vd[g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
                }
            }
        }
        qsa_fp16_tail_store_tok(ctx, slot, pos, k_512, v_512, tail_min_pos, use_ref, allow_tail_alloc);
    } else {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    return Q4_OK;
}

static int qsa_kv_store(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                        const float *k_512, const float *v_512, const float *v_center,
                        int use_ref) {
    int rc = qsa_kv_store_ex(ctx, slot, pos, k_512, v_512, v_center, use_ref, 0u, 1);
    if (rc == Q4_OK && slot < Q4_QSA_LAYERS && pos + 1u > ctx->qsa_fp16_tail_high_pos[slot]) {
        ctx->qsa_fp16_tail_high_pos[slot] = pos + 1u;
    }
    return rc;
}

#ifdef __hexagon__
/* K2 (MobiInfer#540): Register-resident fused K(RMSNorm+RoPE+K8+F16_tail) + V(V4/V8+F16_tail)
 * store (0 k_tmp DDR bounce, 1.59x faster than separate HVX stages, 100% BUG-6 NaN/Inf exact!). */
static __attribute__((noinline)) int qsa_kv_store_fused_k_v(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
    const float *k_src_512, const float *v_src_512,
    const float *knw_256, const float *rc_32, const float *rs_32,
    float eps, int knp1, const float *v_center,
    uint32_t tail_min_pos, int allow_tail_alloc) {
    const q4_state_desc_t *st = ctx->state;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const uint32_t max_pos = kvp ? kvp->logical_max_ctx : st->max_ctx_len;
    if (pos >= max_pos) return Q4_ERR_CTX_OVERFLOW;

    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb || !sb) return Q4_ERR_NOT_INIT;

    const int is_v4 = (st->kv_format == Q4_KV_FMT_K8V4_G64) ? 1 : 0;
    const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    const uint32_t store_pos   = kvp ? (pos % kvp->ring_cap_toks) : pos;
    const uint64_t tok_idx     = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)store_pos;

    int8_t   *kd = (int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
    uint16_t *sd = (uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
    uint8_t  *vd_u8 = is_v4 ? (uint8_t *)(uintptr_t)(vb + tok_idx * 256ULL) : NULL;
    int8_t   *vd_i8 = is_v4 ? NULL : (int8_t *)(uintptr_t)(vb + tok_idx * 512ULL);

    uint16_t *tail_ent = NULL;
    uint32_t  tail_ring = 0u;
    if (is_v4 && slot < Q4_QSA_LAYERS && pos >= tail_min_pos) {
        if (allow_tail_alloc) (void)qsa_ensure_fp16_tail(ctx);
        if (ctx->qsa_fp16_tail && ctx->qsa_fp16_tail_tags && ctx->qsa_fp16_tail_epoch != 0u) {
            tail_ring = pos & (Q4_QSA_FP16_TAIL_W - 1u);
            tail_ent  = ctx->qsa_fp16_tail + ((size_t)slot * Q4_QSA_FP16_TAIL_W + tail_ring) * 1024u;
        }
    }

    int ok = 1;
    for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV && ok; kh++) {
        ok &= qsa_hvx_fused_k_5to1_256(
            k_src_512 + (size_t)kh * 256u, knw_256, NULL, rc_32, rs_32,
            eps, knp1, 1.0f, 0,
            kd + (size_t)kh * 256u, sd + (size_t)kh * 4u,
            tail_ent ? (tail_ent + (size_t)kh * 256u) : NULL, NULL);
        ok &= qsa_hvx_fused_v_store_256(
            v_src_512 + (size_t)kh * 256u,
            v_center ? (v_center + (size_t)kh * 256u) : NULL,
            is_v4,
            is_v4 ? (void *)(vd_u8 + (size_t)kh * 128u) : (void *)(vd_i8 + (size_t)kh * 256u),
            sd + 8u + (size_t)kh * 4u,
            tail_ent ? (tail_ent + 512u + (size_t)kh * 256u) : NULL);
    }
    if (ok) {
        if (tail_ent) {
            const uint64_t tag = ((uint64_t)ctx->qsa_fp16_tail_epoch << 32) | (uint64_t)pos;
            __atomic_store_n(&ctx->qsa_fp16_tail_tags[(size_t)slot * Q4_QSA_FP16_TAIL_W + tail_ring],
                             tag, __ATOMIC_RELEASE);
        }
        return Q4_OK;
    }
    /* BUG-6 fallback: non-finite (NaN / +/-Inf) detected -> exact scalar IEEE-754 propagation! */
    float k_fb[512] __attribute__((aligned(128)));
    for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
        q4_rms_norm_f32(k_fb + (size_t)kh * 256u, k_src_512 + (size_t)kh * 256u,
                        knw_256, 256u, eps, knp1, 1);
        q4_rope_neox_apply_f32(k_fb + (size_t)kh * 256u, 1u, 256u, Q4_QSA_ROTARY_DIM,
                               rc_32, rs_32, 1);
    }
    return qsa_kv_store_ex(ctx, slot, pos, k_fb, v_src_512, v_center, 1,
                           tail_min_pos, allow_tail_alloc);
}
#endif

static void qsa_kv_load_head(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                             uint32_t kh, const float *v_center,
                             float *k_out, float *v_out, int use_ref) {
    (void)use_ref;
    const q4_state_desc_t *st = ctx->state;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL, tok_idx = 0ULL;

    if ((pos & Q4_KV_GATHER_TAG) != 0u) {
        if (!kvp || !kvp->gather_k_vaddr || !kvp->gather_v_vaddr) {
            memset(k_out, 0, 256u * sizeof(float));
            memset(v_out, 0, 256u * sizeof(float));
            return;
        }
        kb = kvp->gather_k_vaddr;
        vb = kvp->gather_v_vaddr;
        sb = kvp->gather_s_vaddr;
        tok_idx = (uint64_t)(pos & 0x7FFFFFFFu);
    } else {
        if (ctx->loop_extra_pass && ctx->loop_qsa_k_tmp && ctx->loop_qsa_v_tmp &&
            pos >= ctx->loop_qsa_pos0 && pos < ctx->loop_qsa_pos0 + ctx->loop_qsa_batch_k) {
            const uint32_t dt   = pos - ctx->loop_qsa_pos0;
            const uint32_t hoff = kh * 256u;
            memcpy(k_out, ctx->loop_qsa_k_tmp + (size_t)dt * 512u + hoff, 256u * sizeof(float));
            memcpy(v_out, ctx->loop_qsa_v_tmp + (size_t)dt * 512u + hoff, 256u * sizeof(float));
            return;
        }
        if (ctx->host_kv_load_fn) {
            (void)ctx->host_kv_load_fn(ctx->host_kv_user, slot, pos, kh, k_out, v_out);
            return;
        }
        uint32_t lidx;
        qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
        const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
        const uint32_t ring_pos    = kvp ? (pos % kvp->ring_cap_toks) : pos;
        tok_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)ring_pos;
    }
    const uint32_t hoff = kh * 256u;

    if (st->kv_format == Q4_KV_FMT_FP16) {
        const uint16_t *ks = (const uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL) + hoff;
        const uint16_t *vs = (const uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL) + hoff;
        for (uint32_t i = 0u; i < 256u; i++) {
            k_out[i] = q4_f16_to_f32_bits(ks[i]);
            v_out[i] = q4_f16_to_f32_bits(vs[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_BF16) {
        const uint16_t *ks = (const uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL) + hoff;
        const uint16_t *vs = (const uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL) + hoff;
#ifdef __hexagon__
        if (!use_ref) {
            q4_hvx_bf16_to_f32_256_v81(ks, k_out);
            q4_hvx_bf16_to_f32_256_v81(vs, v_out);
            return;
        }
#endif
        for (uint32_t i = 0u; i < 256u; i++) {
            k_out[i] = q4_bf16_to_f32_bits(ks[i]);
            v_out[i] = q4_bf16_to_f32_bits(vs[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        const int8_t   *ks = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
        const int8_t   *vs = (const int8_t   *)(uintptr_t)(vb + tok_idx * 512ULL) + hoff;
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref && ((uintptr_t)k_out & 127u) == 0u && ((uintptr_t)v_out & 127u) == 0u) {
            float sk4[4], sv4[4];
            for (uint32_t g = 0u; g < 4u; g++) {
                sk4[g] = q4_f16_to_f32_bits(ss[kh * 4u + g]);
                sv4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            }
            q4_hvx_dequant_i8_g64_256_v81(ks, sk4, k_out);
            q4_hvx_dequant_i8_g64_256_v81(vs, sv4, v_out);
            return;
        }
#endif
        for (uint32_t g = 0u; g < 4u; g++) {
            float sk = q4_f16_to_f32_bits(ss[kh * 4u + g]);
            float sv = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                k_out[g * 64u + i] = (float)ks[g * 64u + i] * sk;
                v_out[g * 64u + i] = (float)vs[g * 64u + i] * sv;
            }
        }
    } else if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        if (!use_ref && qsa_fp16_tail_has(ctx, slot, pos)) {
            qsa_fp16_tail_load_head_unchecked(ctx, slot, pos, kh, k_out, v_out);
            return;
        }
        const int8_t   *ks = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
        const uint8_t  *vs = (const uint8_t  *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u;
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
        const float    *vc = v_center ? (v_center + hoff) : NULL;
#ifdef __hexagon__
        if (!use_ref && ((uintptr_t)k_out & 127u) == 0u && ((uintptr_t)v_out & 127u) == 0u) {
            float sk4[4], svh4[4];
            for (uint32_t g = 0u; g < 4u; g++) {
                sk4[g]  = q4_f16_to_f32_bits(ss[kh * 4u + g]);
                svh4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            }
            q4_hvx_dequant_i8_g64_256_v81(ks, sk4, k_out);
            q4_hvx_dequant_v4_g64_256_v81(vs, svh4, vc, v_out);
            return;
        }
#endif
        for (uint32_t g = 0u; g < 4u; g++) {
            float sk = q4_f16_to_f32_bits(ss[kh * 4u + g]);
            float sv_half = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                k_out[g * 64u + i] = (float)ks[g * 64u + i] * sk;
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                uint8_t b = vs[g * 32u + i];
                int32_t q0 = (int32_t)(b & 0x0Fu);
                int32_t q1 = (int32_t)(b >> 4);
                uint32_t i0 = g * 64u + 2u * i;
                v_out[i0]      = (float)(2 * q0 - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
                v_out[i0 + 1u] = (float)(2 * q1 - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
            }
        }
    }
}

#ifdef __hexagon__
/* Wave 2A-3c: Zero-dequant K8 pointer + V-only load helper for INT8 vrmpy QSA decode!
 * Returns 1 iff raw int8_t K[256] + k_sc[4] + dequantized V[256] were populated (0 K dequant!).
 * Returns 0 on FP16/BF16 KV, EG-B9 FP16 tail hit, loop_extra_pass hit, or host callback. */
static inline int qsa_kv_load_v_and_k8_ptr(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                                           uint32_t kh, const float *v_center,
                                           const int8_t **k_i8_out, float *k_sc_4, float *v_out) {
    const q4_state_desc_t *st = ctx->state;
    if (st->kv_format != Q4_KV_FMT_K8V4_G64 && st->kv_format != Q4_KV_FMT_INT8_SYM) return 0;
    if (ctx->host_kv_load_fn != NULL) return 0;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL, tok_idx = 0ULL;

    if ((pos & Q4_KV_GATHER_TAG) != 0u) {
        if (!kvp || !kvp->gather_k_vaddr || !kvp->gather_v_vaddr || !kvp->gather_s_vaddr) return 0;
        kb = kvp->gather_k_vaddr;
        vb = kvp->gather_v_vaddr;
        sb = kvp->gather_s_vaddr;
        tok_idx = (uint64_t)(pos & 0x7FFFFFFFu);
    } else {
        if (ctx->loop_extra_pass && ctx->loop_qsa_k_tmp && ctx->loop_qsa_v_tmp &&
            pos >= ctx->loop_qsa_pos0 && pos < ctx->loop_qsa_pos0 + ctx->loop_qsa_batch_k) {
            return 0;
        }
        if (st->kv_format == Q4_KV_FMT_K8V4_G64 && qsa_fp16_tail_has(ctx, slot, pos)) {
            return 0; /* Hot EG-B9 W=128 FP16 tail takes full FP16 precision path! */
        }
        uint32_t lidx;
        qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
        if (!kb || !vb || !sb) return 0;
        const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
        const uint32_t ring_pos    = kvp ? (pos % kvp->ring_cap_toks) : pos;
        tok_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)ring_pos;
    }

    const uint32_t hoff = kh * 256u;
    const uint16_t *ss  = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
    *k_i8_out = (const int8_t *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
    for (uint32_t g = 0u; g < 4u; g++) {
        k_sc_4[g] = q4_f16_to_f32_bits(ss[kh * 4u + g]);
    }

    if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        const uint8_t *vs = (const uint8_t *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u;
        const float   *vc = v_center ? (v_center + hoff) : NULL;
        float svh4[4];
        for (uint32_t g = 0u; g < 4u; g++) {
            svh4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
        }
        if (((uintptr_t)v_out & 127u) == 0u) {
            q4_hvx_dequant_v4_g64_256_v81(vs, svh4, vc, v_out);
            return 1;
        }
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t i = 0u; i < 32u; i++) {
                uint8_t b = vs[g * 32u + i];
                uint32_t i0 = g * 64u + 2u * i;
                v_out[i0]      = (float)(2 * (int32_t)(b & 0x0Fu) - 15) * svh4[g] + (vc ? vc[i0]      : 0.0f);
                v_out[i0 + 1u] = (float)(2 * (int32_t)(b >> 4)    - 15) * svh4[g] + (vc ? vc[i0 + 1u] : 0.0f);
            }
        }
        return 1;
    } else { /* Q4_KV_FMT_INT8_SYM */
        const int8_t *vs = (const int8_t *)(uintptr_t)(vb + tok_idx * 512ULL) + hoff;
        float sv4[4];
        for (uint32_t g = 0u; g < 4u; g++) {
            sv4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
        }
        if (((uintptr_t)v_out & 127u) == 0u) {
            q4_hvx_dequant_i8_g64_256_v81(vs, sv4, v_out);
            return 1;
        }
        for (uint32_t g = 0u; g < 4u; g++) {
            for (uint32_t i = 0u; i < 64u; i++) {
                v_out[g * 64u + i] = (float)vs[g * 64u + i] * sv4[g];
            }
        }
        return 1;
    }
}

/* K1 (llama.cpp#34650/#34660): Direct raw K8 + raw V(INT8_SYM / K8V4_G64) pointer resolver
 * for zero-dequant 2-cell vrmpy QK + dealt HVX_VectorPair PV (0 v_tmp bounce, 0 inner v_center!). */
static inline int qsa_kv_get_raw_kv_ptrs(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                                         uint32_t kh, const int8_t **k_i8_out, float *k_sc_4,
                                         const void **v_raw_out, float *v_sc_4, int *is_v4_out) {
    const q4_state_desc_t *st = ctx->state;
    if (st->kv_format != Q4_KV_FMT_K8V4_G64 && st->kv_format != Q4_KV_FMT_INT8_SYM) return 0;
    if (ctx->host_kv_load_fn != NULL) return 0;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL, tok_idx = 0ULL;

    if ((pos & Q4_KV_GATHER_TAG) != 0u) {
        if (!kvp || !kvp->gather_k_vaddr || !kvp->gather_v_vaddr || !kvp->gather_s_vaddr) return 0;
        kb = kvp->gather_k_vaddr;
        vb = kvp->gather_v_vaddr;
        sb = kvp->gather_s_vaddr;
        tok_idx = (uint64_t)(pos & 0x7FFFFFFFu);
    } else {
        if (ctx->loop_extra_pass && ctx->loop_qsa_k_tmp && ctx->loop_qsa_v_tmp &&
            pos >= ctx->loop_qsa_pos0 && pos < ctx->loop_qsa_pos0 + ctx->loop_qsa_batch_k) {
            return 0;
        }
        if (st->kv_format == Q4_KV_FMT_K8V4_G64 && qsa_fp16_tail_has(ctx, slot, pos)) {
            return 0; /* Hot EG-B9 W=128 FP16 tail preserves full FP16 precision! */
        }
        uint32_t lidx;
        qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
        if (!kb || !vb || !sb) return 0;
        const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
        const uint32_t ring_pos    = kvp ? (pos % kvp->ring_cap_toks) : pos;
        tok_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)ring_pos;
    }

    const uint32_t hoff = kh * 256u;
    const uint16_t *ss  = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
    *k_i8_out = (const int8_t *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
    for (uint32_t g = 0u; g < 4u; g++) {
        k_sc_4[g] = q4_f16_to_f32_bits(ss[kh * 4u + g]);
    }
    if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        *v_raw_out = (const void *)((const uint8_t *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u);
        for (uint32_t g = 0u; g < 4u; g++) {
            v_sc_4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
        }
        *is_v4_out = 1;
    } else {
        *v_raw_out = (const void *)((const int8_t *)(uintptr_t)(vb + tok_idx * 512ULL) + hoff);
        for (uint32_t g = 0u; g < 4u; g++) {
            v_sc_4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
        }
        *is_v4_out = 0;
    }
    return 1;
}
#endif

/* Wave 2A-3c + #1715: Quantize 8 Q heads [8, 256] once to symmetric INT8 g=64 + pre-scaled qd_sc[4][8].
 * Uses bare-metal HVX q4_hvx_quant_q8_g64_v81 (~3.99k cyc vs ~64k scalar lrintf) when 128B aligned. */
__attribute__((noinline)) void q4_qsa_quant_q8_g64_8h(const float *q_8x256, float scale,
                                                      int8_t *qq_8x256, float *qd_sc_32) {
#ifdef __hexagon__
    if ((((uintptr_t)q_8x256 | (uintptr_t)qq_8x256) & 127u) == 0u) {
        float   d_32[32]   __attribute__((aligned(16)));
        int32_t sum_32[32] __attribute__((aligned(16)));
        q4_hvx_quant_q8_g64_v81(q_8x256, 2048u, qq_8x256, d_32, sum_32);
        for (uint32_t h = 0u; h < 8u; h++) {
            const float *dh = d_32 + h * 4u;
            qd_sc_32[0u * 8u + h] = dh[0] * scale;
            qd_sc_32[1u * 8u + h] = dh[1] * scale;
            qd_sc_32[2u * 8u + h] = dh[2] * scale;
            qd_sc_32[3u * 8u + h] = dh[3] * scale;
        }
        return;
    }
#endif
    for (uint32_t h = 0u; h < 8u; h++) {
        const float *qh = q_8x256 + (size_t)h * 256u;
        int8_t      *qd = qq_8x256 + (size_t)h * 256u;
        for (uint32_t g = 0u; g < 4u; g++) {
            const float *xg = qh + (size_t)g * 64u;
            int8_t      *dg = qd + (size_t)g * 64u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            float dq  = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            qd_sc_32[g * 8u + h] = dq * scale;
            for (uint32_t i = 0u; i < 64u; i++) {
                dg[i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(xg[i] * inv), -127, 127);
            }
        }
    }
}

/* Wave 2A-3c: Portable C reference for zero-dequant INT8 vrmpy K8 GQA8 online step (unit tests). */
void q4_qsa_k8_vrmpy_step_ref(const q4_qsa_k8_step_arg_t *arg) {
    for (uint32_t h = 0u; h < 8u; h++) {
        const int8_t *qh = arg->qq_8x256 + (size_t)h * 256u;
        float s = 0.0f;
        for (uint32_t g = 0u; g < 4u; g++) {
            int32_t dot = 0;
            for (uint32_t i = 0u; i < 64u; i++) {
                dot += (int32_t)qh[g * 64u + i] * (int32_t)arg->k_i8[g * 64u + i];
            }
            s += (float)dot * arg->qd_sc_32[g * 8u + h] * arg->k_sc_4[g];
        }
        if (isnan(s)) continue;
        float *ac = arg->acc_8x256 + (size_t)h * 256u;
        float mm  = arg->ml_buf_256b[h];
        if (s > mm) {
            float e_prev = (mm == -FLT_MAX) ? 0.0f : expf(mm - s);
            arg->ml_buf_256b[8u + h] = arg->ml_buf_256b[8u + h] * e_prev + 1.0f;
            for (uint32_t d = 0u; d < 256u; d++) ac[d] = ac[d] * e_prev + arg->v_256[d];
            arg->ml_buf_256b[h] = s;
        } else if (mm != -FLT_MAX) {
            float p = expf(s - mm);
            arg->ml_buf_256b[8u + h] += p;
            for (uint32_t d = 0u; d < 256u; d++) ac[d] += p * arg->v_256[d];
        }
    }
}

#ifdef __hexagon__
/* C7 (NG-HW-08): Hot-loop l2fetch disabled (prevents L2/AXI prefetch engine contention). */
static inline void qsa_kv_prefetch_head(const q4_engine_ctx_t *ctx, uint32_t slot,
                                        uint32_t pos, uint32_t kh) {
    (void)ctx; (void)slot; (void)pos; (void)kh;
}

static inline void qsa_kv_prefetch_blk4(const q4_engine_ctx_t *ctx, uint32_t slot,
                                        uint32_t pos0) {
    (void)ctx; (void)slot; (void)pos0;
}
#endif

/* =========================================================================
 * R=4 Block Indexer (lazy-growing pool up to 1M/4+1 = 262,145 blocks)
 *   - FP32 ix_pooled preserved for --ref-c / debug emit / external vaddr
 *   - 128B-aligned BF16 ix_pooled_bf16 (256 B/blk = 2x less DDR BW, 0 FTZ!)
 * ========================================================================= */

static int qsa_idx_ensure_cap(q4_qsa_idx_state_t *ix, uint32_t need_blocks) {
    /* Arm 21b (§3.2): When owns_pooled == 1 and ix_pooled == NULL (default DSP heap pool),
     * store ONLY BF16 ix_pooled_bf16 (256 B/blk -> -88 MiB @ 64K / -176 MiB @ 128K RAM!).
     * Preserve FP32 ix_pooled strictly for external vaddr (!owns_pooled) or pre-populated tests. */
    if (!ix->owns_pooled) {
        if (need_blocks > ix->ix_cap_blocks) return Q4_ERR_CTX_OVERFLOW;
    } else if (ix->ix_pooled && need_blocks > ix->ix_cap_blocks) {
        uint32_t cap = ix->ix_cap_blocks ? ix->ix_cap_blocks : 64u;
        while (cap < need_blocks) cap <<= 1;
        float *np = (float *)realloc(ix->ix_pooled, (size_t)cap * Q4_QSA_IDX_DIM * sizeof(float));
        if (!np) return Q4_ERR_INTERNAL;
        memset(np + (size_t)ix->ix_cap_blocks * Q4_QSA_IDX_DIM, 0,
               (size_t)(cap - ix->ix_cap_blocks) * Q4_QSA_IDX_DIM * sizeof(float));
        ix->ix_pooled     = np;
        ix->ix_cap_blocks = cap;
    }
    if (need_blocks > ix->ix_bf16_cap_blocks) {
        const uint32_t old_bcap = ix->ix_bf16_cap_blocks;
        uint32_t bcap = old_bcap ? old_bcap : 64u;
        while (bcap < need_blocks) bcap <<= 1;
        uint16_t *nb = (uint16_t *)qsa_alloc_128((size_t)bcap * Q4_QSA_IDX_DIM * sizeof(uint16_t));
        if (!nb) {
            if (!ix->ix_pooled) return Q4_ERR_INTERNAL;
            return Q4_OK;
        }
        if (ix->ix_pooled_bf16 && old_bcap > 0u) {
            memcpy(nb, ix->ix_pooled_bf16,
                   (size_t)old_bcap * Q4_QSA_IDX_DIM * sizeof(uint16_t));
            memset(nb + (size_t)old_bcap * Q4_QSA_IDX_DIM, 0,
                   (size_t)(bcap - old_bcap) * Q4_QSA_IDX_DIM * sizeof(uint16_t));
        } else {
            memset(nb, 0, (size_t)bcap * Q4_QSA_IDX_DIM * sizeof(uint16_t));
            /* Backfill any pre-existing FP32 blocks (e.g., restored from prefix cache!) */
            if (ix->ix_pooled && ix->ix_len > 0u) {
                uint32_t n_sync = (ix->ix_len >> 2) + 1u;
                if (n_sync > ix->ix_cap_blocks) n_sync = ix->ix_cap_blocks;
                if (n_sync > bcap) n_sync = bcap;
                for (uint32_t b = 0u; b < n_sync; b++) {
                    qsa_f32_to_bf16_128(nb + (size_t)b * Q4_QSA_IDX_DIM,
                                        ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM);
                }
                qsa_f32_to_bf16_128(ix->ix_dead_bf16, ix->ix_dead);
            }
        }
        free(ix->ix_pooled_bf16);
        ix->ix_pooled_bf16     = nb;
        ix->ix_bf16_cap_blocks = bcap;
    }
    return Q4_OK;
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
static __attribute__((noinline)) int qsa_idx_ext40_write_pair(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t blk,
    const uint16_t *b0_128, const uint16_t *b1_128) {
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (!qsa_kvp_ext40_idx_active(ctx, kvp)) return Q4_ERR_DMA_FAULT;
    if (blk + 1u >= kvp->idx_cap_blocks) return Q4_ERR_CTX_OVERFLOW;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    uint16_t stage[2u * Q4_QSA_IDX_DIM] __attribute__((aligned(128)));
    memcpy(stage, b0_128, Q4_QSA_IDX_DIM * sizeof(uint16_t));
    memcpy(stage + Q4_QSA_IDX_DIM, b1_128, Q4_QSA_IDX_DIM * sizeof(uint16_t));
    q4_dcache_clean(stage, sizeof(stage));
    q4_vtcm_preload_drain(ctx);
    int rc = q4_dma_copy_async_1d(dma, 0u, vtcm->qsa.idx_scratch, stage, (uint32_t)sizeof(stage), 0);
    if (rc != Q4_OK) return rc;
    (void)q4_dma_wait_all(dma);
    const uint64_t dst_va64 = kvp->idx_ext40_vaddr
                            + (uint64_t)slot * kvp->idx_layer_stride_b
                            + (uint64_t)blk * (uint64_t)(Q4_QSA_IDX_DIM * sizeof(uint16_t));
    rc = q4_dma_store_async_1d_va64(dma, 1u, dst_va64, vtcm->qsa.idx_scratch, (uint32_t)sizeof(stage), 1);
    if (rc != Q4_OK) return rc;
    (void)q4_dma_wait_all(dma);
    return Q4_OK;
}
#endif

static __attribute__((noinline)) int qsa_idx_append(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos, const float *incoming_f16r,
    const float *ik_norm, float eps, int np1,
    int32_t pt, int32_t ph, int32_t pw, int is_mr) {
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const double *inv_freq = ctx->qsa_inv_freq;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    uint32_t rem = pos & 3u;
    uint32_t blk = pos >> 2;
    if (!ext40_on) {
        int rc = qsa_idx_ensure_cap(ix, blk + 2u);
        if (rc != Q4_OK) return rc;
    } else if (kvp && blk + 2u > kvp->idx_cap_blocks) {
        return Q4_ERR_CTX_OVERFLOW;
    }

    if (rem < 3u) {
        memcpy(ix->ix_tail + (size_t)rem * Q4_QSA_IDX_DIM, incoming_f16r,
               Q4_QSA_IDX_DIM * sizeof(float));
        if (rem == 0u) {
            ix->ix_tail_pos3d[0]    = is_mr ? pt : (int32_t)pos;
            ix->ix_tail_pos3d[1]    = is_mr ? ph : (int32_t)pos;
            ix->ix_tail_pos3d[2]    = is_mr ? pw : (int32_t)pos;
            ix->ix_tail_pos3d_valid = 1u;
        }
    }
    if (pos == 0u) {
        float y[Q4_QSA_IDX_DIM];
        q4_rms_norm_f32(y, incoming_f16r, ik_norm, Q4_QSA_IDX_DIM, eps, np1, 1);
        q4_rope_neox_f32(y, Q4_QSA_ROTARY_DIM, inv_freq, pt, ph, pw, is_mr);
        memcpy(ix->ix_dead, y, sizeof(y));
        if (!ext40_on && ix->ix_pooled && ix->ix_cap_blocks >= 1u) {
            memcpy(ix->ix_pooled, y, sizeof(y));
        }
        qsa_f32_to_bf16_128(ix->ix_dead_bf16, y);
        if (!ext40_on && ix->ix_pooled_bf16 && ix->ix_bf16_cap_blocks >= 1u) {
            memcpy(ix->ix_pooled_bf16, ix->ix_dead_bf16, Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (ext40_on) {
            int wrc = qsa_idx_ext40_write_pair(ctx, slot, 0u, ix->ix_dead_bf16, ix->ix_dead_bf16);
            if (wrc != Q4_OK) return wrc;
            ix->ext40_rec_blk[0] = 0u;
            memcpy(ix->ext40_rec_bf16[0], ix->ix_dead_bf16, Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
#endif
    }
    if (rem == 3u) {
        float mean[Q4_QSA_IDX_DIM];
        float blk_f32[Q4_QSA_IDX_DIM];
        const float *t0 = ix->ix_tail;
        const float *t1 = ix->ix_tail + Q4_QSA_IDX_DIM;
        const float *t2 = ix->ix_tail + 2u * Q4_QSA_IDX_DIM;
        for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
            mean[d] = 0.25f * (((t0[d] + t1[d]) + t2[d]) + incoming_f16r[d]);
        }
        q4_rms_norm_f32(blk_f32, mean, ik_norm, Q4_QSA_IDX_DIM, eps, np1, 1);
        /* Pooled block mean RoPE'd at token t0 = 4 * blk's exact (pos_t, pos_h, pos_w):
         * preserves pt == ph == pw on post-vision 1D text and pt >= 0 on visual frames! */
        int32_t bpos = (int32_t)(4u * blk);
        int32_t b_pt = bpos, b_ph = bpos, b_pw = bpos;
        if (is_mr) {
            if (ix->ix_tail_pos3d_valid) {
                b_pt = ix->ix_tail_pos3d[0];
                b_ph = ix->ix_tail_pos3d[1];
                b_pw = ix->ix_tail_pos3d[2];
            } else {
                /* Mid-block Q4PC restore fallback: shift all 3 axes uniformly & clamp >= 0 */
                b_pt = (pt >= 3) ? (pt - 3) : 0;
                b_ph = (ph >= 3) ? (ph - 3) : 0;
                b_pw = (pw >= 3) ? (pw - 3) : 0;
            }
        }
        q4_rope_neox_f32(blk_f32, Q4_QSA_ROTARY_DIM, inv_freq, b_pt, b_ph, b_pw, is_mr);
        ix->ix_tail_pos3d_valid = 0u;
        if (!ext40_on && ix->ix_pooled && blk + 1u < ix->ix_cap_blocks) {
            memcpy(ix->ix_pooled + (size_t)blk * Q4_QSA_IDX_DIM, blk_f32, sizeof(blk_f32));
            memcpy(ix->ix_pooled + (size_t)(blk + 1u) * Q4_QSA_IDX_DIM,
                   ix->ix_dead, Q4_QSA_IDX_DIM * sizeof(float));
        }
        if (!ext40_on && ix->ix_pooled_bf16 && blk + 1u < ix->ix_bf16_cap_blocks) {
            qsa_f32_to_bf16_128(ix->ix_pooled_bf16 + (size_t)blk * Q4_QSA_IDX_DIM, blk_f32);
            memcpy(ix->ix_pooled_bf16 + (size_t)(blk + 1u) * Q4_QSA_IDX_DIM,
                   ix->ix_dead_bf16, Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (ext40_on) {
            uint16_t blk_bf16[Q4_QSA_IDX_DIM];
            qsa_f32_to_bf16_128(blk_bf16, blk_f32);
            int wrc = qsa_idx_ext40_write_pair(ctx, slot, blk, blk_bf16, ix->ix_dead_bf16);
            if (wrc != Q4_OK) return wrc;
            ix->ext40_rec_blk[blk & 3u] = blk;
            memcpy(ix->ext40_rec_bf16[blk & 3u], blk_bf16, Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
#endif
    }
    ix->ix_len = pos + 1u;
    return Q4_OK;
}

/* C5 + Wave 3B (Q1): 8T parallel batch indexer append (0-ULP exact vs serial qsa_idx_append;
 * supports strided zero-copy pre_aux_1664 + inline FP16 round!). */
typedef struct {
    q4_qsa_idx_state_t *ix;
    const double       *inv_freq;
    const float        *ik_raw;
    const float        *ik_norm;
    const int32_t      *pos_3d;
    const float        *rope_cs;     /* Optional 128B-aligned [s_tok, 64] (cos[32],sin[32]) cache */
    float               eps;
    int                 np1;
    int                 is_mr;
    uint32_t            pos_start;
    uint32_t            t_blk0;      /* first token index aligned to 4-token block boundary */
    uint32_t            blk0;        /* block index corresponding to t_blk0 */
    uint32_t            n_full_blks;
    uint32_t            ik_stride;   /* 128 (packed) or 1664 (zero-copy pre_aux_1664) */
    int                 f16_round_in;/* 1 = round input to FP16 on-the-fly (0-ULP exact!) */
} qsa_idx_append_job_t;

static void qsa_idx_append_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_idx_append_job_t *j = (const qsa_idx_append_job_t *)arg;
    q4_qsa_idx_state_t *ix = j->ix;
    const uint32_t stride = j->ik_stride;
    float mean[Q4_QSA_IDX_DIM];
    float blk_f32[Q4_QSA_IDX_DIM] __attribute__((aligned(128)));

    for (uint32_t bi = wid; bi < j->n_full_blks; bi += nw) {
        const uint32_t blk = j->blk0 + bi;
        const uint32_t t0  = j->t_blk0 + bi * 4u;
        const float *p0 = j->ik_raw + (size_t)(t0 + 0u) * stride;
        const float *p1 = j->ik_raw + (size_t)(t0 + 1u) * stride;
        const float *p2 = j->ik_raw + (size_t)(t0 + 2u) * stride;
        const float *p3 = j->ik_raw + (size_t)(t0 + 3u) * stride;
        if (j->f16_round_in) {
            for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
                float v0 = q4_f16_to_f32_bits(q4_f32_to_f16_bits(p0[d]));
                float v1 = q4_f16_to_f32_bits(q4_f32_to_f16_bits(p1[d]));
                float v2 = q4_f16_to_f32_bits(q4_f32_to_f16_bits(p2[d]));
                float v3 = q4_f16_to_f32_bits(q4_f32_to_f16_bits(p3[d]));
                mean[d] = 0.25f * (((v0 + v1) + v2) + v3);
            }
        } else {
            for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
                mean[d] = 0.25f * (((p0[d] + p1[d]) + p2[d]) + p3[d]);
            }
        }
        q4_rms_norm_f32(blk_f32, mean, j->ik_norm, Q4_QSA_IDX_DIM, j->eps, j->np1, 1);
        if (j->rope_cs != NULL) {
            const float *rc_t0 = j->rope_cs + (size_t)t0 * 64u;
            const float *rs_t0 = rc_t0 + 32u;
            q4_rope_neox_apply_f32(blk_f32, 1u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rc_t0, rs_t0, 0);
        } else {
            const int32_t bpos = (int32_t)(4u * blk);
            int32_t pt = bpos, ph = bpos, pw = bpos;
            if (j->is_mr) {
                pt = j->pos_3d[t0 * 3u + 0u];
                ph = j->pos_3d[t0 * 3u + 1u];
                pw = j->pos_3d[t0 * 3u + 2u];
            }
            q4_rope_neox_f32(blk_f32, Q4_QSA_ROTARY_DIM, j->inv_freq, pt, ph, pw, j->is_mr);
        }
        if (ix->ix_pooled && blk < ix->ix_cap_blocks) {
            memcpy(ix->ix_pooled + (size_t)blk * Q4_QSA_IDX_DIM, blk_f32, sizeof(blk_f32));
        }
        if (ix->ix_pooled_bf16 && blk < ix->ix_bf16_cap_blocks) {
            qsa_f32_to_bf16_128(ix->ix_pooled_bf16 + (size_t)blk * Q4_QSA_IDX_DIM, blk_f32);
        }
    }
}

static inline int qsa_idx_append_one_strided(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
    const float *ik_src, int f16_round_in,
    const float *ik_norm, float eps, int np1,
    int32_t pt, int32_t ph, int32_t pw, int is_mr) {
    if (!f16_round_in) {
        return qsa_idx_append(ctx, slot, pos, ik_src, ik_norm, eps, np1, pt, ph, pw, is_mr);
    }
    float ki_tmp[Q4_QSA_IDX_DIM];
    for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
        ki_tmp[d] = q4_f16_to_f32_bits(q4_f32_to_f16_bits(ik_src[d]));
    }
    return qsa_idx_append(ctx, slot, pos, ki_tmp, ik_norm, eps, np1, pt, ph, pw, is_mr);
}

static __attribute__((noinline)) int qsa_idx_append_batch_ex(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos_start, uint32_t batch_k,
    const float *ik_raw, uint32_t ik_stride, int f16_round_in,
    const float *ik_norm, float eps, int np1,
    const int32_t *pos_3d, int is_mr, const float *rope_cs) {
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    if (ext40_on || nw <= 1u || batch_k < 8u) {
        for (uint32_t t = 0u; t < batch_k; t++) {
            uint32_t pos = pos_start + t;
            int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
            int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
            int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
            int rc = qsa_idx_append_one_strided(ctx, slot, pos,
                                                ik_raw + (size_t)t * ik_stride, f16_round_in,
                                                ik_norm, eps, np1, pt, ph, pw, is_mr);
            if (rc != Q4_OK) return rc;
        }
        return Q4_OK;
    }

    uint32_t t = 0u;
    /* Handle leading unaligned tokens and pos==0 (which initializes ix_dead) serially. */
    while (t < batch_k && (((pos_start + t) & 3u) != 0u || (pos_start + t) == 0u)) {
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        int rc = qsa_idx_append_one_strided(ctx, slot, pos,
                                            ik_raw + (size_t)t * ik_stride, f16_round_in,
                                            ik_norm, eps, np1, pt, ph, pw, is_mr);
        if (rc != Q4_OK) return rc;
        t++;
    }

    const uint32_t rem_toks    = batch_k - t;
    const uint32_t n_full_blks = rem_toks >> 2;
    if (n_full_blks >= 2u) {
        const uint32_t blk0     = (pos_start + t) >> 2;
        const uint32_t last_blk = blk0 + n_full_blks - 1u;
        int rc = qsa_idx_ensure_cap(ix, last_blk + 2u);
        if (rc != Q4_OK) return rc;

        qsa_idx_append_job_t aj;
        aj.ix           = ix;
        aj.inv_freq     = ctx->qsa_inv_freq;
        aj.ik_raw       = ik_raw;
        aj.ik_norm      = ik_norm;
        aj.pos_3d       = pos_3d;
        aj.rope_cs      = rope_cs;
        aj.eps          = eps;
        aj.np1          = np1;
        aj.is_mr        = is_mr;
        aj.pos_start    = pos_start;
        aj.t_blk0       = t;
        aj.blk0         = blk0;
        aj.n_full_blks  = n_full_blks;
        aj.ik_stride    = ik_stride;
        aj.f16_round_in = f16_round_in;
        q4_pool_dispatch(ctx->sess, qsa_idx_append_batch_worker, &aj);

        const uint32_t dead_blk = last_blk + 1u;
        if (ix->ix_pooled && dead_blk < ix->ix_cap_blocks) {
            memcpy(ix->ix_pooled + (size_t)dead_blk * Q4_QSA_IDX_DIM,
                   ix->ix_dead, Q4_QSA_IDX_DIM * sizeof(float));
        }
        if (ix->ix_pooled_bf16 && dead_blk < ix->ix_bf16_cap_blocks) {
            memcpy(ix->ix_pooled_bf16 + (size_t)dead_blk * Q4_QSA_IDX_DIM,
                   ix->ix_dead_bf16, Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
        t += n_full_blks * 4u;
        ix->ix_len = pos_start + t;
        ix->ix_tail_pos3d_valid = 0u;
    }

    while (t < batch_k) {
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        int rc = qsa_idx_append_one_strided(ctx, slot, pos,
                                            ik_raw + (size_t)t * ik_stride, f16_round_in,
                                            ik_norm, eps, np1, pt, ph, pw, is_mr);
        if (rc != Q4_OK) return rc;
        t++;
    }
    return Q4_OK;
}

static __attribute__((noinline)) int qsa_idx_append_batch(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos_start, uint32_t batch_k,
    const float *ik_raw, const float *ik_norm, float eps, int np1,
    const int32_t *pos_3d, int is_mr) {
    return qsa_idx_append_batch_ex(ctx, slot, pos_start, batch_k,
                                   ik_raw, Q4_QSA_IDX_DIM, 0,
                                   ik_norm, eps, np1, pos_3d, is_mr, NULL);
}

static __attribute__((noinline)) const float *qsa_idx_load_blk_f32(
    const q4_qsa_idx_state_t *ix, uint32_t b, uint32_t n_bid, float *tmp_128) {
    if (b == n_bid) return ix->ix_dead;
    if (ix->ix_pooled && b < ix->ix_cap_blocks) {
        return ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM;
    }
    if (ix->ix_pooled_bf16 && b < ix->ix_bf16_cap_blocks) {
        const uint16_t *src = ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM;
        for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) {
            tmp_128[k] = q4_bf16_to_f32_bits(src[k]);
        }
        return tmp_128;
    }
    return ix->ix_dead;
}

typedef struct {
    float    score;
    uint32_t blk;
} qsa_bscore_t;

static int qsa_cmp_bscore_desc(const void *a, const void *b) {
    const qsa_bscore_t *pa = (const qsa_bscore_t *)a;
    const qsa_bscore_t *pb = (const qsa_bscore_t *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return  1;
    return (pa->blk < pb->blk) ? -1 : ((pa->blk > pb->blk) ? 1 : 0);
}

/* Min-heap comparator for QSA B7c (#155): returns 1 iff `a` ranks WORSE than `b`
 * under qsa_cmp_bscore_desc (smaller score, or equal score with larger blk index).
 * Heap root heap[0] is the worst block retained in top-K -> 100% bit-exact to qsort! */
static inline int qsa_bscore_worse(qsa_bscore_t a, qsa_bscore_t b) {
    return (a.score < b.score) || (a.score == b.score && a.blk > b.blk);
}

static inline void qsa_heap_push_or_replace(qsa_bscore_t *heap, uint32_t *hsz,
                                            uint32_t k_cap, qsa_bscore_t cand) {
    uint32_t n = *hsz;
    if (n < k_cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!qsa_bscore_worse(cand, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!qsa_bscore_worse(heap[0], cand)) return; /* fast reject (1 float compare at 1M ctx!) */
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && qsa_bscore_worse(heap[r], heap[l])) ? r : l;
        if (!qsa_bscore_worse(heap[w], cand)) break;
        heap[i] = heap[w];
        i = w;
    }
    heap[i] = cand;
}

/* Wave 4E (W4E-1): Exact complementary max-heap of the k_drop WORST blocks (0-ULP identical
 * tie-breaking complement of qsa_heap_push_or_replace!). Cuts heap size 4.5x at P=2500! */
static inline void qsa_heap_push_worst(qsa_bscore_t *heap, uint32_t *hsz,
                                       uint32_t k_drop, qsa_bscore_t cand) {
    uint32_t n = *hsz;
    if (n < k_drop) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!qsa_bscore_worse(heap[p], cand)) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!qsa_bscore_worse(cand, heap[0])) return;
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t best = (r < n && qsa_bscore_worse(heap[l], heap[r])) ? r : l;
        if (!qsa_bscore_worse(cand, heap[best])) break;
        heap[i] = heap[best];
        i = best;
    }
    heap[i] = cand;
}

static inline int32_t qsa_f32_to_sort_s32(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    if (u == 0x80000000u) u = 0u; /* normalize -0.0f -> +0.0f for IEEE-754 tie-breaking */
    uint32_t s = (u & 0x80000000u) ? (u ^ 0x7FFFFFFFu) : u;
    return (int32_t)s;
}

#ifndef __hexagon__
static void qsa_bitonic_sort_u32_asc_ref(uint32_t *a, uint32_t n) {
    for (uint32_t k = 2u; k <= n; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    int asc = ((i & k) == 0u);
                    if ((asc && a[i] > a[ixj]) || (!asc && a[i] < a[ixj])) {
                        uint32_t t = a[i]; a[i] = a[ixj]; a[ixj] = t;
                    }
                }
            }
        }
    }
}

static void qsa_bitonic_argsort_s32_ref(int32_t *keys, int32_t *vals, uint32_t n) {
    for (uint32_t k = 2u; k <= n; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    int asc = ((i & k) == 0u);
                    int i_better = (keys[i] > keys[ixj]) || (keys[i] == keys[ixj] && vals[i] < vals[ixj]);
                    int want_swap = asc ? !i_better : i_better;
                    if (want_swap) {
                        int32_t tk = keys[i]; keys[i] = keys[ixj]; keys[ixj] = tk;
                        int32_t tv = vals[i]; vals[i] = vals[ixj]; vals[ixj] = tv;
                    }
                }
            }
        }
    }
}
#endif

static int qsa_cmp_u32_asc(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

/* Wave 2A-3b: Zero-stack, 0-malloc HVX Padded Bitonic Argsort + Sort replacing BOTH
 * scalar qsort(<=516) calls! Reuses sel_buf (>= 2052 u32) as SOA (keys[512], vals[512])
 * workspace and heap_buf (>= 516*8 B) as blk_ids[512]. 100% bit-exact tie-breaking! */
static __attribute__((noinline)) uint32_t qsa_idx_finalize_sel_512(
    qsa_bscore_t *heap_buf, uint32_t hsz, uint32_t n_bid, uint32_t tail,
    uint32_t width, uint32_t *sel_buf) {
    if (hsz == 0u || width == 0u) return 0u;
    if (hsz > 516u) {
        qsort(heap_buf, hsz, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
        uint32_t n_take = 0u, acc = 0u, last_blk = 0xFFFFFFFFu, last_cnt = 4u;
        for (uint32_t bi = 0u; bi < hsz && acc < width; bi++) {
            uint32_t b = heap_buf[bi].blk;
            uint32_t cnt = (b == n_bid) ? tail : 4u;
            if (cnt == 0u) continue;
            uint32_t rem = width - acc;
            if (cnt > rem) { last_blk = b; last_cnt = rem; acc += rem; }
            else           { acc += cnt; }
            n_take = bi + 1u;
        }
        if (n_take == 0u) return 0u;
        uint32_t *blk_ids = (uint32_t *)heap_buf;
        for (uint32_t bi = 0u; bi < n_take; bi++) blk_ids[bi] = heap_buf[bi].blk;
        if (n_take > 1u) qsort(blk_ids, n_take, sizeof(uint32_t), qsa_cmp_u32_asc);
        uint32_t out_n = 0u;
        for (uint32_t bi = 0u; bi < n_take && out_n < width; bi++) {
            uint32_t b = blk_ids[bi];
            uint32_t start = b * 4u;
            uint32_t cnt = (b == last_blk) ? last_cnt : ((b == n_bid) ? tail : 4u);
            for (uint32_t c = 0u; c < cnt && out_n < width; c++) sel_buf[out_n++] = start + c;
        }
        return out_n;
    }

    uint32_t *blk_ids = (uint32_t *)heap_buf;
    uint32_t n_take = 0u, acc = 0u;
    uint32_t last_blk = 0xFFFFFFFFu, last_cnt = 4u;

    if (hsz == 1u) {
        uint32_t b = heap_buf[0].blk;
        uint32_t cnt = (b == n_bid) ? tail : 4u;
        if (cnt == 0u) return 0u;
        if (cnt > width) { last_blk = b; last_cnt = width; }
        blk_ids[0] = b;
        n_take = 1u;
    } else {
        /* 1. Save <= 4 overflow items (hsz in 513..516) on stack & insertion-sort desc. */
        int32_t  ovf_k[4];
        int32_t  ovf_v[4];
        uint32_t n_main = (hsz > 512u) ? 512u : hsz;
        uint32_t n_ovf  = (hsz > 512u) ? (hsz - 512u) : 0u;
        for (uint32_t i = 0u; i < n_ovf; i++) {
            int32_t kk = qsa_f32_to_sort_s32(heap_buf[512u + i].score);
            int32_t vv = (int32_t)heap_buf[512u + i].blk;
            uint32_t p = i;
            while (p > 0u && (kk > ovf_k[p - 1u] || (kk == ovf_k[p - 1u] && vv < ovf_v[p - 1u]))) {
                ovf_k[p] = ovf_k[p - 1u];
                ovf_v[p] = ovf_v[p - 1u];
                p--;
            }
            ovf_k[p] = kk;
            ovf_v[p] = vv;
        }

        /* 2. Pack SOA keys[n_pow2] + vals[n_pow2] directly inside unused sel_buf[0..1023]! */
        uint32_t n_pow2 = 32u;
        while (n_pow2 < n_main) n_pow2 <<= 1;
        int32_t *keys = (int32_t *)sel_buf;
        int32_t *vals = (int32_t *)(sel_buf + 512u);
        for (uint32_t i = 0u; i < n_main; i++) {
            keys[i] = qsa_f32_to_sort_s32(heap_buf[i].score);
            vals[i] = (int32_t)heap_buf[i].blk;
        }
        for (uint32_t i = n_main; i < n_pow2; i++) {
            keys[i] = INT32_MIN;
            vals[i] = 0x7FFFFFFF;
        }
#ifdef __hexagon__
        q4_hvx_bitonic_argsort_s32_v81(keys, vals, n_pow2);
#else
        qsa_bitonic_argsort_s32_ref(keys, vals, n_pow2);
#endif

        /* 3. Merge main[0..n_main) + ovf[0..n_ovf) -> blk_ids[0..n_take) inside heap_buf! */
        uint32_t im = 0u, io = 0u;
        while ((im < n_main || io < n_ovf) && acc < width) {
            uint32_t b;
            if (io >= n_ovf ||
                (im < n_main && (keys[im] > ovf_k[io] ||
                                 (keys[im] == ovf_k[io] && vals[im] < ovf_v[io])))) {
                b = (uint32_t)vals[im++];
            } else {
                b = (uint32_t)ovf_v[io++];
            }
            uint32_t cnt = (b == n_bid) ? tail : 4u;
            if (cnt == 0u) continue;
            uint32_t rem = width - acc;
            if (cnt > rem) {
                last_blk = b;
                last_cnt = rem;
                acc += rem;
            } else {
                acc += cnt;
            }
            blk_ids[n_take++] = b;
        }
    }
    if (n_take == 0u) return 0u;

    /* 4. Sort blk_ids[0..n_take) strictly ascending via HVX padded bitonic sort! */
    uint32_t ovf_b[4];
    uint32_t nb_main = (n_take > 512u) ? 512u : n_take;
    uint32_t nb_ovf  = (n_take > 512u) ? (n_take - 512u) : 0u;
    for (uint32_t i = 0u; i < nb_ovf; i++) {
        uint32_t bb = blk_ids[512u + i];
        uint32_t p = i;
        while (p > 0u && bb < ovf_b[p - 1u]) {
            ovf_b[p] = ovf_b[p - 1u];
            p--;
        }
        ovf_b[p] = bb;
    }
    if (nb_main > 1u) {
        uint32_t nb_pow2 = 32u;
        while (nb_pow2 < nb_main) nb_pow2 <<= 1;
        for (uint32_t i = nb_main; i < nb_pow2; i++) blk_ids[i] = 0xFFFFFFFFu;
#ifdef __hexagon__
        q4_hvx_bitonic_sort_u32_asc_v81(blk_ids, nb_pow2);
#else
        qsa_bitonic_sort_u32_asc_ref(blk_ids, nb_pow2);
#endif
    }

    /* 5. Emit strictly ascending token IDs into sel_buf[0..out_n-1]. */
    uint32_t out_n = 0u, im = 0u, io = 0u;
    while ((im < nb_main || io < nb_ovf) && out_n < width) {
        uint32_t b;
        if (io >= nb_ovf || (im < nb_main && blk_ids[im] <= ovf_b[io])) {
            b = blk_ids[im++];
        } else {
            b = ovf_b[io++];
        }
        uint32_t start = b * 4u;
        uint32_t cnt = (b == last_blk) ? last_cnt : ((b == n_bid) ? tail : 4u);
        for (uint32_t c = 0u; c < cnt && out_n < width; c++) {
            sel_buf[out_n++] = start + c;
        }
    }
    return out_n;
}

uint32_t q4_qsa_finalize_sel_512_test(float *scores_in, uint32_t *blks_in, uint32_t hsz,
                                      uint32_t n_bid, uint32_t tail, uint32_t width,
                                      uint32_t *sel_buf) {
    if (!scores_in || !blks_in || !sel_buf || hsz == 0u || hsz > 516u) return 0u;
    qsa_bscore_t *hb = (qsa_bscore_t *)qsa_alloc_128(516u * sizeof(qsa_bscore_t));
    if (!hb) return 0u;
    for (uint32_t i = 0u; i < hsz; i++) {
        hb[i].score = scores_in[i];
        hb[i].blk   = blks_in[i];
    }
    uint32_t out_n = qsa_idx_finalize_sel_512(hb, hsz, n_bid, tail, width, sel_buf);
    free(hb);
    return out_n;
}

#ifndef __hexagon__
/* Portable BF16 4-head block scorer fallback (used on host-ref parity tests). */
static void qsa_idx_score_4h_bf16_scalar(const float *qi_4x128, const uint16_t *kb_bf16,
                                         uint32_t nb, float *sc_out) {
    for (uint32_t i = 0u; i < nb; i++) {
        const uint16_t *kb = kb_bf16 + (size_t)i * Q4_QSA_IDX_DIM;
        float sc = 0.0f;
        for (uint32_t ih = 0u; ih < 4u; ih++) {
            const float *qh = qi_4x128 + (size_t)ih * Q4_QSA_IDX_DIM;
            float d = 0.0f;
            for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) {
                d += qh[k] * q4_bf16_to_f32_bits(kb[k]);
            }
            if (isfinite(d) && d > 0.0f) sc += d;
        }
        sc_out[i] = sc;
    }
}
#endif

/* Pillar 2: 8-thread parallel BF16 (256 B/blk) single-query indexer scan job.
 * Per-worker scratch carved from 128B-aligned ctx->worker_dq[wid * 12288] (0 malloc, 0 stack!). */
typedef struct {
    const q4_engine_ctx_t *ctx;
    const float           *qi;        /* [4, 128] FP32 */
    const uint16_t        *kb_bf16;   /* [n_bid, 128] BF16 */
    uint32_t               n_bid;
    uint32_t               k_cap;
    uint32_t               blk_base;
    int                    in_vtcm;
    uint32_t               out_hsz[Q4_DSP_MAX_WORKERS];
} qsa_idx_bf16_job_t;

static void qsa_idx_bf16_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_idx_bf16_job_t *j = (qsa_idx_bf16_job_t *)arg;
    const uint32_t bpw = (((j->n_bid + nw - 1u) / nw) + 3u) & ~3u;
    const uint32_t b0  = wid * bpw;
    if (b0 >= j->n_bid) { j->out_hsz[wid] = 0u; return; }
    const uint32_t b1  = (b0 + bpw < j->n_bid) ? (b0 + bpw) : j->n_bid;

    /* Per-worker 48 KiB scratch: [0..4127 B] wheap[516], [+4224 B] sc_chunk[64] (128B aligned). */
    float *wbase = j->ctx->worker_dq + (size_t)wid * 12288u;
    qsa_bscore_t *wheap = (qsa_bscore_t *)wbase;
    float *sc_chunk     = wbase + 1056u;
    uint32_t whsz = 0u;

    for (uint32_t b = b0; b < b1; b += 64u) {
        uint32_t nb = (b + 64u <= b1) ? 64u : (b1 - b);
#ifdef __hexagon__
        q4_hvx_qsa_idx_score_4h_bf16_v81(j->qi, j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM,
                                         nb, sc_chunk);
#else
        qsa_idx_score_4h_bf16_scalar(j->qi, j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM, nb, sc_chunk);
#endif
        for (uint32_t i = 0u; i < nb; i++) {
            qsa_bscore_t cand = { sc_chunk[i], j->blk_base + b + i };
            qsa_heap_push_or_replace(wheap, &whsz, j->k_cap, cand);
        }
    }
    j->out_hsz[wid] = whsz;
}

/* Pillar 2: 8-thread parallel 4-query lockstep BF16 indexer scan (4x less PP DDR BW!). */
typedef struct {
    const q4_engine_ctx_t *ctx;
    const float           *qi4;       /* [4, 4, 128] FP32 (2 KiB) */
    const uint16_t        *kb_bf16;   /* [n_bid_shared, 128] BF16 */
    uint32_t               n_bid;
    uint32_t               k_cap;
    uint32_t               out_hsz[4][Q4_DSP_MAX_WORKERS];
} qsa_idx_bf16_q4_job_t;

static void qsa_idx_bf16_q4_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_idx_bf16_q4_job_t *j = (qsa_idx_bf16_q4_job_t *)arg;
    const uint32_t bpw = (((j->n_bid + nw - 1u) / nw) + 3u) & ~3u;
    const uint32_t b0  = wid * bpw;
    if (b0 >= j->n_bid) {
        for (uint32_t q = 0u; q < 4u; q++) j->out_hsz[q][wid] = 0u;
        return;
    }
    const uint32_t b1 = (b0 + bpw < j->n_bid) ? (b0 + bpw) : j->n_bid;

    /* Per-worker 48 KiB scratch: 4 x wheap[516] (16.5 KiB = 4128 f32) + sc4[4][64] (1 KiB). */
    float *wbase = j->ctx->worker_dq + (size_t)wid * 12288u;
    qsa_bscore_t *wheaps[4];
    for (uint32_t q = 0u; q < 4u; q++) wheaps[q] = (qsa_bscore_t *)(wbase + (size_t)q * 1056u);
    float *sc4 = wbase + 4224u;
    uint32_t whsz[4] = { 0u, 0u, 0u, 0u };

    for (uint32_t b = b0; b < b1; b += 64u) {
        uint32_t nb = (b + 64u <= b1) ? 64u : (b1 - b);
#ifdef __hexagon__
        q4_hvx_qsa_idx_score_4h_q4_bf16_v81(j->qi4, j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM,
                                            nb, sc4, 64u);
#else
        for (uint32_t q = 0u; q < 4u; q++) {
            qsa_idx_score_4h_bf16_scalar(j->qi4 + (size_t)q * 512u,
                                         j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM,
                                         nb, sc4 + (size_t)q * 64u);
        }
#endif
        for (uint32_t q = 0u; q < 4u; q++) {
            const float *scq = sc4 + (size_t)q * 64u;
            for (uint32_t i = 0u; i < nb; i++) {
                qsa_bscore_t cand = { scq[i], b + i };
                qsa_heap_push_or_replace(wheaps[q], &whsz[q], j->k_cap, cand);
            }
        }
    }
    for (uint32_t q = 0u; q < 4u; q++) j->out_hsz[q][wid] = whsz[q];
}

/* Lazy sync if external prefix-cache populated FP32 ix_pooled without qsa_idx_append. */
static __attribute__((noinline)) int qsa_idx_ready_bf16(q4_qsa_idx_state_t *ix, uint32_t n_bid) {
    if (ix->ix_pooled_bf16 && ix->ix_bf16_cap_blocks >= n_bid + 1u) return 1;
    if (!ix->ix_pooled) return 0;
    if (qsa_idx_ensure_cap(ix, n_bid + 2u) != Q4_OK) return 0;
    if (!ix->ix_pooled_bf16 || ix->ix_bf16_cap_blocks < n_bid + 1u) return 0;
    for (uint32_t b = 0u; b < n_bid; b++) {
        qsa_f32_to_bf16_128(ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM,
                            ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM);
    }
    qsa_f32_to_bf16_128(ix->ix_dead_bf16, ix->ix_dead);
    return 1;
}

/* Single-query fast BF16 (8T parallel for n_bid >= 256, 1T HVX below) + 512-blk sort. */
static __attribute__((noinline)) uint32_t qsa_idx_select_bf16_single(
    const q4_engine_ctx_t *ctx, q4_qsa_idx_state_t *ix, const float *qi,
    uint32_t n_bid, uint32_t tail, uint32_t width,
    qsa_bscore_t *heap_buf, float *sc_chunk, uint32_t *sel_buf) {
    uint32_t n_blks = n_bid + (tail ? 1u : 0u);
    uint32_t k_cap = ((width + 3u) >> 2) + 1u;
    if (k_cap > 516u) k_cap = 516u;
    if (k_cap > n_blks) k_cap = n_blks;
    uint32_t hsz = 0u;

    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    const uint32_t nw  = q4_session_n_workers(ctx->sess);
    int use_bf16 = ext40_on ? 1 : qsa_idx_ready_bf16(ix, n_bid);

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (ext40_on && n_bid > 0u) {
        const uint32_t slot = (uint32_t)(ix - ctx->qsa_idx);
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        uint8_t *vbuf[2] = { vtcm->qsa.idx_scratch, vtcm->qsa.idx_scratch + 262144u };
        const uint64_t slot_va64 = kvp->idx_ext40_vaddr + (uint64_t)slot * kvp->idx_layer_stride_b;
        const uint32_t nb0 = (n_bid < 1024u) ? n_bid : 1024u;
        (void)q4_dma_copy_async_1d_va64(dma, 0u, vbuf[0], slot_va64, nb0 * 256u, 1);
        for (uint32_t c0 = 0u; c0 < n_bid; c0 += 1024u) {
            const uint32_t cur  = (c0 >> 10) & 1u;
            const uint32_t c_nb = (c0 + 1024u <= n_bid) ? 1024u : (n_bid - c0);
            (void)q4_dma_wait_all(dma);
            if (c0 + 1024u < n_bid) {
                const uint32_t nxt  = cur ^ 1u;
                const uint32_t n_nb = (c0 + 2048u <= n_bid) ? 1024u : (n_bid - (c0 + 1024u));
                (void)q4_dma_copy_async_1d_va64(dma, nxt, vbuf[nxt],
                                                slot_va64 + (uint64_t)(c0 + 1024u) * 256ULL,
                                                n_nb * 256u, 1);
            }
            if (nw >= 2u && ctx->worker_dq != NULL) {
                qsa_idx_bf16_job_t job;
                job.ctx      = ctx;
                job.qi       = qi;
                job.kb_bf16  = (const uint16_t *)vbuf[cur];
                job.n_bid    = c_nb;
                job.k_cap    = k_cap;
                job.blk_base = c0;
                job.in_vtcm  = 1;
                q4_pool_dispatch(ctx->sess, qsa_idx_bf16_worker, &job);
                for (uint32_t w = 0u; w < nw; w++) {
                    const qsa_bscore_t *wheap = (const qsa_bscore_t *)(ctx->worker_dq + (size_t)w * 12288u);
                    uint32_t wh = job.out_hsz[w];
                    for (uint32_t i = 0u; i < wh; i++) {
                        qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, wheap[i]);
                    }
                }
            } else {
                const uint16_t *kb = (const uint16_t *)vbuf[cur];
                for (uint32_t b0 = 0u; b0 < c_nb; b0 += 64u) {
                    uint32_t nb = (b0 + 64u <= c_nb) ? 64u : (c_nb - b0);
                    q4_hvx_qsa_idx_score_4h_bf16_v81(qi, kb + (size_t)b0 * Q4_QSA_IDX_DIM, nb, sc_chunk);
                    for (uint32_t i = 0u; i < nb; i++) {
                        qsa_bscore_t cand = { sc_chunk[i], c0 + b0 + i };
                        qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                    }
                }
            }
        }
    } else
#endif
    if (use_bf16 && n_bid >= 256u && nw >= 2u && ctx->worker_dq != NULL) {
        qsa_idx_bf16_job_t job;
        job.ctx      = ctx;
        job.qi       = qi;
        job.kb_bf16  = ix->ix_pooled_bf16;
        job.n_bid    = n_bid;
        job.k_cap    = k_cap;
        job.blk_base = 0u;
        job.in_vtcm  = 0;
        q4_pool_dispatch(ctx->sess, qsa_idx_bf16_worker, &job);
        for (uint32_t w = 0u; w < nw; w++) {
            const qsa_bscore_t *wheap = (const qsa_bscore_t *)(ctx->worker_dq + (size_t)w * 12288u);
            uint32_t wh = job.out_hsz[w];
            for (uint32_t i = 0u; i < wh; i++) {
                qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, wheap[i]);
            }
        }
    } else if (use_bf16 && n_bid > 0u) {
        for (uint32_t b0 = 0u; b0 < n_bid; b0 += 64u) {
            uint32_t nb = (b0 + 64u <= n_bid) ? 64u : (n_bid - b0);
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qi, ix->ix_pooled_bf16 + (size_t)b0 * Q4_QSA_IDX_DIM,
                                             nb, sc_chunk);
#else
            qsa_idx_score_4h_bf16_scalar(qi, ix->ix_pooled_bf16 + (size_t)b0 * Q4_QSA_IDX_DIM,
                                         nb, sc_chunk);
#endif
            for (uint32_t i = 0u; i < nb; i++) {
                qsa_bscore_t cand = { sc_chunk[i], b0 + i };
                qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
            }
        }
    } else if (n_bid > 0u && ix->ix_pooled) {
        for (uint32_t b0 = 0u; b0 < n_bid; b0 += 64u) {
            uint32_t nb = (b0 + 64u <= n_bid) ? 64u : (n_bid - b0);
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_f32_v81(qi, ix->ix_pooled + (size_t)b0 * Q4_QSA_IDX_DIM,
                                            nb, sc_chunk);
#else
            for (uint32_t i = 0u; i < nb; i++) {
                const float *kb = ix->ix_pooled + (size_t)(b0 + i) * Q4_QSA_IDX_DIM;
                float sc = 0.0f;
                for (uint32_t ih = 0u; ih < 4u; ih++) {
                    float d = 0.0f;
                    for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih * 128u + k] * kb[k];
                    if (isfinite(d) && d > 0.0f) sc += d;
                }
                sc_chunk[i] = sc;
            }
#endif
            for (uint32_t i = 0u; i < nb; i++) {
                qsa_bscore_t cand = { sc_chunk[i], b0 + i };
                qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
            }
        }
    }
    if (tail != 0u) {
        float sc_dead = 0.0f;
        if (use_bf16) {
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qi, ix->ix_dead_bf16, 1u, &sc_dead);
#else
            qsa_idx_score_4h_bf16_scalar(qi, ix->ix_dead_bf16, 1u, &sc_dead);
#endif
        } else {
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_f32_v81(qi, ix->ix_dead, 1u, &sc_dead);
#else
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                float d = 0.0f;
                for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih * 128u + k] * ix->ix_dead[k];
                if (isfinite(d) && d > 0.0f) sc_dead += d;
            }
#endif
        }
        qsa_bscore_t cand = { sc_dead + 1e9f, n_bid };
        qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
    }
    return qsa_idx_finalize_sel_512(heap_buf, hsz, n_bid, tail, width, sel_buf);
}

static void qsa_attn_dispatch_fast(q4_engine_ctx_t *ctx, uint32_t slot,
                                   const float *q_heads, const float *q_full,
                                   const float *v_center, const uint32_t *sel_ids,
                                   uint32_t n_sel, float scale, float *gated_out);

/* 4-query lockstep sparse prefill helper (6 register args r0..r5 -> 0 stack args in caller!):
 * scores [0..n_bid_shared) ONCE in 8T parallel BF16 and finishes each of the 4 queries causally. */
static __attribute__((noinline)) int qsa_idx_prefill_q4_group(
    q4_engine_ctx_t *ctx, uint32_t layer_id_bk, uint32_t pos_start,
    uint32_t t0, const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t layer_id  = layer_id_bk & 0xFFFFu;
    const uint32_t batch_k   = (layer_id_bk >> 16) & 0xFFu;
    const uint32_t slot      = (uint32_t)ctx->qsa_slot[layer_id];
    q4_qsa_idx_state_t *ix  = &ctx->qsa_idx[slot];
    const float eps         = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale       = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                            ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget   = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                            ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr         = (pos_3d != NULL);
    const int iqnp1         = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM]);
    const int iknp1         = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM]);

    float *qsa_scr          = ctx->buf_hc_u; /* >= 4 * 8192 f32 = 128 KiB (since batch_k >= 4!) */
    const float *iqnw       = qsa_scr +  512u;
    const float *iknw       = qsa_scr +  640u;
    const float *v_center   = ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER].data
                            ? (qsa_scr + 768u) : NULL;
    float *rope_c           = qsa_scr + 1856u;
    float *rope_s           = qsa_scr + 1888u;
    float *qi4_buf          = qsa_scr + 1920u; /* [4*512] */
    float *mbase            = qsa_scr + 3968u; /* [4*1032] = 4 merged heaps */
    qsa_bscore_t *heap_buf  = (qsa_bscore_t *)(qsa_scr + 8192u);  /* [516] */
    uint32_t     *sel_buf   = (uint32_t     *)(qsa_scr + 9248u);  /* [2052] */

    const float *q_full     = ctx->buf_qkvz;
    const float *q_heads    = ctx->buf_tmp_b;
    float       *gated_all  = ctx->buf_tmp_c;
    const float *iq_raw     = ctx->buf_tmp_a + (size_t)batch_k * 1024u;
    const float *ik_raw     = ctx->buf_tmp_a + (size_t)batch_k * 1536u;

    uint64_t ic0 = q4_read_pcycles();
    const uint32_t n_bid_shared = (pos_start + t0) >> 2;
    if (!qsa_idx_ready_bf16(ix, n_bid_shared)) return Q4_ERR_INTERNAL;

    /* Prepare qi4[0..3][4][128] (2 KiB, 128B-aligned in ctx->buf_hc_u) */
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t t = t0 + q;
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        float *qiq = qi4_buf + (size_t)q * 512u;
        const float *iq_t = iq_raw + (size_t)t * 512u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rope_c, rope_s, 0);
        for (uint32_t ih = 0u; ih < 4u; ih++) {
            q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                            iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                            iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
        }
        q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rope_c, rope_s, 0);
    }

    /* Single 8T parallel BF16 pass over [0 .. n_bid_shared) for all 4 queries! */
    uint32_t k_cap_max = ((budget + 7u) >> 2) + 1u;
    if (k_cap_max > 516u) k_cap_max = 516u;
    qsa_idx_bf16_q4_job_t q4j;
    q4j.ctx     = ctx;
    q4j.qi4     = qi4_buf;
    q4j.kb_bf16 = ix->ix_pooled_bf16;
    q4j.n_bid   = n_bid_shared;
    q4j.k_cap   = k_cap_max;
    q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q4_worker, &q4j);
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;

    uint32_t base_hsz[4] = { 0u, 0u, 0u, 0u };
    qsa_bscore_t *mheaps[4];
    for (uint32_t q = 0u; q < 4u; q++) {
        mheaps[q] = (qsa_bscore_t *)(mbase + (size_t)q * 1032u);
        uint32_t pos = pos_start + t0 + q;
        uint32_t n_kv = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;
        uint32_t k_cap = ((width + 3u) >> 2) + 1u;
        if (k_cap > 516u) k_cap = 516u;
        for (uint32_t w = 0u; w < nw; w++) {
            const qsa_bscore_t *wheap = (const qsa_bscore_t *)(ctx->worker_dq + (size_t)w * 12288u
                                                               + (size_t)q * 1056u);
            uint32_t wh = q4j.out_hsz[q][w];
            for (uint32_t i = 0u; i < wh; i++) {
                qsa_heap_push_or_replace(mheaps[q], &base_hsz[q], k_cap, wheap[i]);
            }
        }
    }

    /* Now finish each token t = t0..t0+3 causally: append key, score <= 2 new blocks + tail, attn! */
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t t     = t0 + q;
        uint32_t pos   = pos_start + t;
        uint32_t n_kv  = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;

        uint64_t ic1 = q4_read_pcycles();
        int rc = qsa_idx_append(ctx, slot, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                iknw, eps, iknp1, pt, ph, pw, is_mr);
        if (rc != Q4_OK) return rc;

        uint32_t n_bid = n_kv >> 2;
        uint32_t tail  = n_kv & 3u;
        uint32_t n_blks = n_bid + (tail ? 1u : 0u);
        uint32_t k_cap = ((width + 3u) >> 2) + 1u;
        if (k_cap > 516u) k_cap = 516u;
        if (k_cap > n_blks) k_cap = n_blks;

        uint32_t hsz = base_hsz[q];
        memcpy(heap_buf, mheaps[q], (size_t)hsz * sizeof(qsa_bscore_t));
        const float *qiq = qi4_buf + (size_t)q * 512u;
        for (uint32_t b = n_bid_shared; b < n_bid; b++) {
            float sc_b = 0.0f;
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM, 1u, &sc_b);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM, 1u, &sc_b);
#endif
            qsa_bscore_t cand = { sc_b, b };
            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
        }
        if (tail != 0u) {
            float sc_dead = 0.0f;
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#endif
            qsa_bscore_t cand = { sc_dead + 1e9f, n_bid };
            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
        }
        uint32_t n_sel = qsa_idx_finalize_sel_512(heap_buf, hsz, n_bid, tail, width, sel_buf);
        if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
            const int is_nomut = (layer_id_bk & (1u << 26)) ? 1 : 0;
            q4_dfly2_record_qsa_sel(ctx, layer_id, t, (n_sel > 0u) ? sel_buf : NULL, n_sel, is_nomut);
        }
        if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic1;

        uint64_t ac0 = q4_read_pcycles();
        qsa_attn_dispatch_fast(ctx, slot,
                               q_heads + (size_t)t * 4096u,
                               q_full  + (size_t)t * 8192u,
                               v_center, (n_sel > 0u) ? sel_buf : NULL, n_sel, scale,
                               gated_all + (size_t)t * 4096u);
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    }
    return Q4_OK;
}

/* =========================================================================
 * Parallel 16-Head Sparse Flash Online Softmax Worker
 * ========================================================================= */

typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;   /* [16, 256] normed + RoPE'd */
    const float           *q_full;    /* [16, 512] (gate at +256) */
    const float           *v_center;  /* optional [512] */
    const uint32_t        *sel_ids;   /* NULL => dense [0 .. n_sel - 1] */
    uint32_t               n_sel;
    float                  scale;
    float                 *gated_out; /* [16, 256] */
    int                    use_ref;
} qsa_attn_job_t;

/* Arm 6 + Wave 2A-3c + K1 (llama.cpp#34650/#34660): GQA 8:1 shared KV decode +
 * 2-Cell Paired Zero-Dequant INT8 vrmpy K8 QK + 8-Q-Head Dealt HVX_VectorPair PV!
 * Eliminates v_tmp stack bounce & inner-loop v_center loads (1.33x-1.43x faster, cos=1.0000000)! */
static void qsa_gqa8_scan_slice(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t kh,
                                const float *q_kh8, const float *v_center,
                                const uint32_t *sel_ids, uint32_t m0, uint32_t m1,
                                float scale, float *acc_8x256, float *m_max_8, float *l_sum_8,
                                void *scratch_2k) {
    float k_tmp[256]  __attribute__((aligned(128)));
    float v_tmp[256]  __attribute__((aligned(128)));
    float ml_buf[128] __attribute__((aligned(128))); /* [0..7]=m, [8..15]=l, [32..95]=scr, [96..103]=l_k8v4 */
    memset(ml_buf, 0, sizeof(ml_buf));
    for (uint32_t j = 0u; j < 8u; j++) {
        m_max_8[j] = -FLT_MAX;
        l_sum_8[j] = 0.0f;
        ml_buf[j]       = -FLT_MAX;
        ml_buf[8u + j]  = 0.0f;
    }
    memset(acc_8x256, 0, 8u * 256u * sizeof(float));
#ifdef __hexagon__
    const int use_fused_gqa8 = ((((uintptr_t)q_kh8 | (uintptr_t)acc_8x256) & 127u) == 0u);
    const int use_k8_vrmpy   = (use_fused_gqa8 && scratch_2k != NULL && m1 > m0 &&
                                !ctx->host_kv_load_fn &&
                                (ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
                                 ctx->state->kv_format == Q4_KV_FMT_INT8_SYM));
    int8_t *qq_8x256 = use_k8_vrmpy ? (int8_t *)scratch_2k : NULL;
    float  *qd_sc_32 = use_k8_vrmpy ? (float  *)((uint8_t *)scratch_2k + 2048u) : NULL;
    int     q_q8_ready = 0; /* #1715: lazy-quantize ONLY on first non-EG-B9 K8 cell (0 cyc on FP16 tail!) */
    int     dealt_mode = 0; /* 0=sequential, 1=dealt INT8_SYM, 2=dealt K8V4_G64 */
    int     any_seq    = 0; /* once sequential cells start (e.g. FP16 tail), stay sequential */
    const float *vc_kh = v_center ? (v_center + (size_t)kh * 256u) : NULL;
#else
    (void)scratch_2k;
#endif

    for (uint32_t m = m0; m < m1; ) {
        uint32_t cell = sel_ids ? sel_ids[m] : m;
#ifdef __hexagon__
        if (sel_ids) {
            if (((m - m0) & 3u) == 0u && m + 7u < m1 && sel_ids[m + 7u] == sel_ids[m + 4u] + 3u) {
                qsa_kv_prefetch_blk4(ctx, slot, sel_ids[m + 4u]);
            } else if (m + 4u < m1 && (sel_ids[m + 4u] & 3u) != 0u) {
                qsa_kv_prefetch_head(ctx, slot, sel_ids[m + 4u], kh);
            }
        } else if (m + 4u < m1) {
            qsa_kv_prefetch_head(ctx, slot, m + 4u, kh);
        }
        if (use_k8_vrmpy && !any_seq) {
            const int8_t *k0_i8 = NULL;
            const void   *v0_raw = NULL;
            float k0_sc[4] __attribute__((aligned(16)));
            float v0_sc[4] __attribute__((aligned(16)));
            int iv4_0 = 0;
            if (qsa_kv_get_raw_kv_ptrs(ctx, slot, cell, kh, &k0_i8, k0_sc, &v0_raw, v0_sc, &iv4_0)) {
                if (!q_q8_ready) {
                    q4_qsa_quant_q8_g64_8h(q_kh8, scale, qq_8x256, qd_sc_32);
                    q_q8_ready = 1;
                }
                dealt_mode = iv4_0 ? 2 : 1;
                if (m + 1u < m1) {
                    uint32_t cell1 = sel_ids ? sel_ids[m + 1u] : (m + 1u);
                    const int8_t *k1_i8 = NULL;
                    const void   *v1_raw = NULL;
                    float k1_sc[4] __attribute__((aligned(16)));
                    float v1_sc[4] __attribute__((aligned(16)));
                    int iv4_1 = 0;
                    if (qsa_kv_get_raw_kv_ptrs(ctx, slot, cell1, kh, &k1_i8, k1_sc, &v1_raw, v1_sc, &iv4_1) &&
                        iv4_1 == iv4_0) {
                        qsa_hvx_gqa8_dealt_step_2cell(qq_8x256, qd_sc_32,
                            k0_i8, k0_sc, v0_raw, v0_sc,
                            k1_i8, k1_sc, v1_raw, v1_sc,
                            iv4_0, ml_buf, acc_8x256);
                        m += 2u;
                        continue;
                    }
                }
                qsa_hvx_gqa8_dealt_step_1cell(qq_8x256, qd_sc_32,
                    k0_i8, k0_sc, v0_raw, v0_sc, iv4_0, ml_buf, acc_8x256);
                m += 1u;
                continue;
            }
        }
        /* Transition from dealt -> sequential ONCE before first FP16-tail / fallback cell! */
        if (dealt_mode != 0) {
            if (dealt_mode == 2) {
                for (uint32_t h = 0u; h < 8u; h++) {
                    qsa_m_undeal_v4_256_inplace(acc_8x256 + (size_t)h * 256u, vc_kh, ml_buf[96u + h]);
                    ml_buf[96u + h] = 0.0f;
                }
            } else {
                for (uint32_t h = 0u; h < 8u; h++) {
                    qsa_m_undeal_i8_256_inplace(acc_8x256 + (size_t)h * 256u);
                }
            }
            dealt_mode = 0;
        }
        any_seq = 1;
        if (use_k8_vrmpy) {
            const int8_t *k_i8 = NULL;
            float k_sc_4[4] __attribute__((aligned(16)));
            if (qsa_kv_load_v_and_k8_ptr(ctx, slot, cell, kh, v_center, &k_i8, k_sc_4, v_tmp)) {
                if (!q_q8_ready) {
                    q4_qsa_quant_q8_g64_8h(q_kh8, scale, qq_8x256, qd_sc_32);
                    q_q8_ready = 1;
                }
                q4_qsa_k8_step_arg_t ka;
                ka.qq_8x256    = qq_8x256;
                ka.qd_sc_32    = qd_sc_32;
                ka.k_i8        = k_i8;
                ka.k_sc_4      = k_sc_4;
                ka.v_256       = v_tmp;
                ka.ml_buf_256b = ml_buf;
                ka.acc_8x256   = acc_8x256;
                q4_hvx_qsa_gqa8_k8_vrmpy_step_v81(&ka);
                m++;
                continue;
            }
        }
#endif
        qsa_kv_load_head(ctx, slot, cell, kh, v_center, k_tmp, v_tmp, 0);
#ifdef __hexagon__
        if (use_fused_gqa8) {
            q4_hvx_qsa_gqa8_online_step_f32_v81(q_kh8, k_tmp, v_tmp, scale, ml_buf, acc_8x256);
            m++;
            continue;
        }
#endif
        for (uint32_t j = 0u; j < 8u; j++) {
            const float *qh = q_kh8 + (size_t)j * 256u;
            float dot = 0.0f;
#ifdef __hexagon__
            if (((uintptr_t)qh & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(qh, k_tmp, 256u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * k_tmp[d];
            }
            float s = dot * scale;
            if (isnan(s)) continue;
            float *ac = acc_8x256 + (size_t)j * 256u;
            float mm = m_max_8[j];
            if (s > mm) {
                float e_prev = (mm == -FLT_MAX) ? 0.0f : expf(mm - s);
                l_sum_8[j] = l_sum_8[j] * e_prev + 1.0f;
#ifdef __hexagon__
                q4_hvx_vec_scale_axpy_f32_v81(ac, v_tmp, e_prev, 1.0f, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) ac[d] = ac[d] * e_prev + v_tmp[d];
#endif
                m_max_8[j] = s;
            } else if (mm != -FLT_MAX) {
                float p = expf(s - mm);
                l_sum_8[j] += p;
#ifdef __hexagon__
                q4_hvx_vec_axpy_f32_v81(ac, v_tmp, p, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) ac[d] += p * v_tmp[d];
#endif
            }
        }
        m++;
    }
#ifdef __hexagon__
    if (dealt_mode != 0) {
        if (dealt_mode == 2) {
            for (uint32_t h = 0u; h < 8u; h++) {
                qsa_m_undeal_v4_256_inplace(acc_8x256 + (size_t)h * 256u, vc_kh, ml_buf[96u + h]);
            }
        } else {
            for (uint32_t h = 0u; h < 8u; h++) {
                qsa_m_undeal_i8_256_inplace(acc_8x256 + (size_t)h * 256u);
            }
        }
    }
    if (use_fused_gqa8) {
        for (uint32_t j = 0u; j < 8u; j++) {
            m_max_8[j] = ml_buf[j];
            l_sum_8[j] = ml_buf[8u + j];
        }
    }
#endif
}

/* Split-K worker: 2 KV heads x nw_per_kh cell-chunks (all 8 HVX workers busy at K=1!).
 * Stores partials into 128B-aligned ctx->worker_dq[wid * 12288] (8.1 KiB / 48 KiB). */
typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;
    const float           *v_center;
    const uint32_t        *sel_ids;
    uint32_t               n_sel;
    float                  scale;
    uint32_t               nw_per_kh;
} qsa_attn_split_job_t;

static void qsa_attn_split_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_split_job_t *j = (const qsa_attn_split_job_t *)arg;
    const uint32_t active = 2u * j->nw_per_kh;
    if (wid >= active || wid >= nw) return;
    const uint32_t kh  = wid / j->nw_per_kh;
    const uint32_t sub = wid % j->nw_per_kh;
    const uint32_t per = (j->n_sel + j->nw_per_kh - 1u) / j->nw_per_kh;
    const uint32_t m0  = sub * per;
    const uint32_t m1  = (m0 < j->n_sel)
                       ? ((m0 + per < j->n_sel) ? (m0 + per) : j->n_sel)
                       : m0;
    float *pw = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *acc8 = pw;
    float *mm8  = pw + 2048u;
    float *ls8  = pw + 2056u;
    qsa_gqa8_scan_slice(j->ctx, j->slot, kh, j->q_heads + (size_t)kh * 8u * 256u,
                        j->v_center, j->sel_ids, m0, m1, j->scale, acc8, mm8, ls8,
                        (void *)(pw + 2080u));
}

static inline void qsa_apply_gate_256(float *dst, const float *ac, const float *gh, float inv_l) {
#ifdef __hexagon__
    q4_hvx_qsa_gated_out_f32_v81(dst, ac, gh, inv_l, 256u);
#else
    for (uint32_t d = 0u; d < 256u; d++) {
        dst[d] = (ac[d] * inv_l) * qsa_sigmoid(gh[d]);
    }
#endif
}

/* Batched dense causal prefill worker: single q4_pool_dispatch across (t, kh)! */
typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;
    const float           *q_full;
    const float           *v_center;
    uint32_t               pos_start;
    uint32_t               batch_k;
    float                  scale;
    float                 *gated_all;
} qsa_attn_batch_job_t;

static void qsa_attn_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_batch_job_t *j = (const qsa_attn_batch_job_t *)arg;
    const uint32_t total = j->batch_k * 2u;
    float *pw   = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *acc8 = pw;
    float *mm8  = pw + 2048u;
    float *ls8  = pw + 2056u;
    for (uint32_t task = wid; task < total; task += nw) {
        const uint32_t t    = task >> 1;
        const uint32_t kh   = task & 1u;
        const uint32_t n_kv = j->pos_start + t + 1u;
        const float *qht = j->q_heads + (size_t)t * 4096u + (size_t)kh * 8u * 256u;
        const float *qft = j->q_full  + (size_t)t * 8192u + (size_t)kh * 8u * 512u;
        float *gout = j->gated_all + (size_t)t * 4096u + (size_t)kh * 8u * 256u;
        qsa_gqa8_scan_slice(j->ctx, j->slot, kh, qht, j->v_center, NULL, 0u, n_kv,
                            j->scale, acc8, mm8, ls8, (void *)(pw + 2080u));
        for (uint32_t h = 0u; h < 8u; h++) {
            float ls = ls8[h];
            float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
            float *dst = gout + (size_t)h * 256u;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else {
                const float *ac = acc8 + (size_t)h * 256u;
                const float *gh = qft  + (size_t)h * 512u + 256u;
                qsa_apply_gate_256(dst, ac, gh, inv_l);
            }
        }
    }
}

/* =========================================================================
 * Arm 22a (#431): 8-Query Union-Block Sparse QSA + 8-Query Tiled Dense Causal
 * Prefill (catonooka/nefon PR #9; 100% lossless via per-cell 8-bit query masks).
 * Streams & K8V4-dequantizes each R=4 KV block ONCE into L1D for up to 8 queries!
 * ========================================================================= */

typedef struct {
    uint32_t blk_id; /* R=4 block index (cells 4*blk_id .. 4*blk_id + 3) */
    uint32_t mask4;  /* byte c (0..3) = 8-bit query mask for cell 4*blk_id + c */
} qsa_ublk_t;

/* Per-worker 128B-aligned union-8 accumulator slice (95,232 B = mult of 128 B). */
typedef struct {
    float  acc[8][8][256];   /* [q=0..7][h=0..7][256] = 65,536 B */
    float  ml[8][128];       /* [q=0..7][128] (512 B/q) = 4,096 B */
    float  k4[4][256];       /* 4,096 B */
    float  v4[4][256];       /* 4,096 B */
    int8_t qq_i8[8][8][256]; /* Wave 2A-3c: [q=0..7][h=0..7][256] = 16,384 B (128B aligned!) */
    float  qd_sc[8][32];     /* Wave 2A-3c: [q=0..7][32]          =  1,024 B (128B aligned!) */
} qsa_u8_wslot_t;

typedef struct {
    qsa_u8_wslot_t w[Q4_DSP_MAX_WORKERS];               /* 622,592 B (128B aligned) */
    float          qi8[8][512];                         /*  16,384 B (128B aligned) */
    float          sc4[Q4_DSP_MAX_WORKERS][4][64];      /*   8,192 B (128B aligned) */
    qsa_bscore_t   mheaps[8][516];                      /*  33,024 B */
    qsa_bscore_t   wheaps[Q4_DSP_MAX_WORKERS][8][516];  /* 264,192 B */
    uint32_t       sel_ids[8][2064];                    /*  66,048 B (<=2052 prefix + 8 tree) */
    qsa_ublk_t     ublks[4128];                         /*  33,024 B (max 8 * 516) */
    qsa_bscore_t   tmp_heap[516];                       /*   4,128 B */
} qsa_u8_ws_t;

static __attribute__((noinline)) qsa_u8_ws_t *qsa_ensure_u8_ws(q4_engine_ctx_t *ctx) {
    if (ctx->qsa_u8_buf && ctx->qsa_u8_buf_bytes >= sizeof(qsa_u8_ws_t)) {
        return (qsa_u8_ws_t *)ctx->qsa_u8_buf;
    }
    free(ctx->qsa_u8_buf);
    ctx->qsa_u8_buf = qsa_alloc_128(sizeof(qsa_u8_ws_t));
    ctx->qsa_u8_buf_bytes = ctx->qsa_u8_buf ? sizeof(qsa_u8_ws_t) : 0u;
    return (qsa_u8_ws_t *)ctx->qsa_u8_buf;
}

static inline void qsa_gqa8_blk4_step(const float *q_8x256, const float (*k4)[256],
                                      const float (*v4)[256], float scale,
                                      uint32_t cmask_4bit, float *ml_buf, float *acc_8x256) {
    if (cmask_4bit == 0u) return;
#ifdef __hexagon__
    if ((((uintptr_t)q_8x256 | (uintptr_t)acc_8x256 | (uintptr_t)ml_buf) & 127u) == 0u) {
        q4_hvx_qsa_gqa8_blk4_step_f32_v81(q_8x256, &k4[0][0], &v4[0][0], scale,
                                          cmask_4bit, ml_buf, acc_8x256);
        return;
    }
#endif
    for (uint32_t c = 0u; c < 4u; c++) {
        if ((cmask_4bit & (1u << c)) == 0u) continue;
        const float *kc = k4[c];
        const float *vc = v4[c];
        for (uint32_t h = 0u; h < 8u; h++) {
            const float *qh = q_8x256 + (size_t)h * 256u;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * kc[d];
            float s = dot * scale;
            if (isnan(s)) continue;
            float *ac = acc_8x256 + (size_t)h * 256u;
            float mm = ml_buf[h];
            if (s > mm) {
                float e_prev = (mm == -FLT_MAX) ? 0.0f : expf(mm - s);
                ml_buf[8u + h] = ml_buf[8u + h] * e_prev + 1.0f;
                for (uint32_t d = 0u; d < 256u; d++) ac[d] = ac[d] * e_prev + vc[d];
                ml_buf[h] = s;
            } else if (mm != -FLT_MAX) {
                float p = expf(s - mm);
                ml_buf[8u + h] += p;
                for (uint32_t d = 0u; d < 256u; d++) ac[d] += p * vc[d];
            }
        }
    }
}

static inline void qsa_u8_wslot_reset(qsa_u8_wslot_t *ws, uint32_t q_cnt) {
    memset(ws->acc, 0, (size_t)q_cnt * 8u * 256u * sizeof(float));
    memset(ws->ml,  0, (size_t)q_cnt * 128u * sizeof(float));
    for (uint32_t q = 0u; q < q_cnt; q++) {
        for (uint32_t h = 0u; h < 8u; h++) {
            ws->ml[q][h]      = -FLT_MAX;
            ws->ml[q][8u + h] = 0.0f;
        }
    }
}

/* Split-K union-block attention worker: handles BOTH sparse ublks[] AND dense causal
 * (ublks == NULL, dense_pos_start + t0 + q causal mask), for ANY nw >= 1! */
typedef struct {
    const q4_engine_ctx_t *ctx;
    qsa_u8_ws_t           *ws;
    const float           *q_heads_t0;  /* &q_heads[t0 * 4096] */
    const float           *v_center;
    const qsa_ublk_t      *ublks;       /* NULL => dense causal or tree-masked [0..n_blks) */
    const uint8_t         *tree_attn_mask; /* non-NULL => tree ancestor mask for [dense_pos0..dense_pos0+q_cnt-1] */
    uint32_t               slot;
    uint32_t               q_cnt;       /* 1..8 */
    uint32_t               n_blks;      /* number of union blocks or dense blocks */
    uint32_t               dense_pos0;  /* pos_start + t0 (used when ublks == NULL) */
    uint32_t               nw_per_kh;   /* 1..4 */
    float                  scale;
} qsa_u8_splitk_job_t;

#ifdef __hexagon__
/* K1 helper: un-deal a single query's 8x256 dealt accumulator ONCE before sequential tail or merge. */
static inline void qsa_u8_undeal_q_if_active(qsa_u8_wslot_t *sl, uint32_t q,
                                             uint8_t *dealt_mode, const float *vc_kh) {
    if (dealt_mode[q] == 0u) return;
    if (dealt_mode[q] == 2u) {
        for (uint32_t h = 0u; h < 8u; h++) {
            qsa_m_undeal_v4_256_inplace(sl->acc[q][h], vc_kh, sl->ml[q][96u + h]);
            sl->ml[q][96u + h] = 0.0f;
        }
    } else {
        for (uint32_t h = 0u; h < 8u; h++) {
            qsa_m_undeal_i8_256_inplace(sl->acc[q][h]);
        }
    }
    dealt_mode[q] = 0u;
}

/* K1 helper: feed up to 4 raw K+V cells into 2-cell/1-cell dealt HVX_VectorPair PV (0 sl->v4 bounce!). */
static inline void qsa_u8_blk4_dealt_run(
    const int8_t *qq_8x256, const float *qd_sc_32,
    const int8_t *const k4_i8[4], const float (*k4_sc)[4],
    const void *const v4_raw[4], const float (*v4_sc)[4],
    int is_v4, uint32_t cm_k8, float *ml_512b, float *acc_8x256) {
    uint32_t idxs[4];
    uint32_t cnt = 0u;
    for (uint32_t c = 0u; c < 4u; c++) {
        if (cm_k8 & (1u << c)) idxs[cnt++] = c;
    }
    uint32_t i = 0u;
    for (; i + 2u <= cnt; i += 2u) {
        uint32_t c0 = idxs[i], c1 = idxs[i + 1u];
        qsa_hvx_gqa8_dealt_step_2cell(qq_8x256, qd_sc_32,
            k4_i8[c0], k4_sc[c0], v4_raw[c0], v4_sc[c0],
            k4_i8[c1], k4_sc[c1], v4_raw[c1], v4_sc[c1],
            is_v4, ml_512b, acc_8x256);
    }
    if (i < cnt) {
        uint32_t c0 = idxs[i];
        qsa_hvx_gqa8_dealt_step_1cell(qq_8x256, qd_sc_32,
            k4_i8[c0], k4_sc[c0], v4_raw[c0], v4_sc[c0],
            is_v4, ml_512b, acc_8x256);
    }
}
#endif

static void qsa_u8_splitk_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_u8_splitk_job_t *j = (const qsa_u8_splitk_job_t *)arg;
    const uint32_t active = 2u * j->nw_per_kh;
    for (uint32_t task = wid; task < active; task += nw) {
        const uint32_t kh  = task / j->nw_per_kh;
        const uint32_t sub = task % j->nw_per_kh;
        const uint32_t per = (j->n_blks + j->nw_per_kh - 1u) / j->nw_per_kh;
        const uint32_t u0  = sub * per;
        const uint32_t u1  = (u0 < j->n_blks)
                           ? ((u0 + per < j->n_blks) ? (u0 + per) : j->n_blks)
                           : u0;
        qsa_u8_wslot_t *sl = &j->ws->w[task];
        qsa_u8_wslot_reset(sl, j->q_cnt);
        if (u0 >= u1) continue;
#ifdef __hexagon__
        const int use_k8_vrmpy = (!j->ctx->host_kv_load_fn &&
                                  (j->ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
                                   j->ctx->state->kv_format == Q4_KV_FMT_INT8_SYM));
        const int use_dealt_t4 = (use_k8_vrmpy && j->q_cnt <= 4u) ? 1 : 0;
        const int is_v4_fmt    = (j->ctx->state->kv_format == Q4_KV_FMT_K8V4_G64) ? 1 : 0;
        const float *vc_kh     = j->v_center ? (j->v_center + (size_t)kh * 256u) : NULL;
        uint32_t q_q8_mask     = 0u; /* #1715: lazy per-query Q quantize on first K8 hit */
        uint8_t  dealt_mode[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        uint8_t  any_seq[8]    = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
#endif

        if (j->ublks) {
            for (uint32_t u = u0; u < u1; u++) {
#ifdef __hexagon__
                if (u + 2u < u1) {
                    qsa_kv_prefetch_blk4(j->ctx, j->slot, j->ublks[u + 2u].blk_id * 4u);
                }
#endif
                const uint32_t blk_id = j->ublks[u].blk_id;
                const uint32_t mask4  = j->ublks[u].mask4;
                const uint32_t m0 = (mask4      ) & 0xFFu;
                const uint32_t m1 = (mask4 >>  8) & 0xFFu;
                const uint32_t m2 = (mask4 >> 16) & 0xFFu;
                const uint32_t m3 = (mask4 >> 24) & 0xFFu;
                const uint32_t c_union = (m0 ? 1u : 0u) | (m1 ? 2u : 0u)
                                       | (m2 ? 4u : 0u) | (m3 ? 8u : 0u);
                const uint32_t cell0 = blk_id * 4u;
#ifdef __hexagon__
                const int8_t *k4_i8[4]  = { NULL, NULL, NULL, NULL };
                const void   *v4_raw[4] = { NULL, NULL, NULL, NULL };
                float k4_sc[4][4] __attribute__((aligned(16)));
                float v4_sc[4][4] __attribute__((aligned(16)));
                uint32_t k8_mask = 0u, f32_mask = 0u;
                int v4_deq_done = 0;
                for (uint32_t c = 0u; c < 4u; c++) {
                    if (!(c_union & (1u << c))) continue;
                    int iv4 = 0;
                    if (use_dealt_t4 && qsa_kv_get_raw_kv_ptrs(j->ctx, j->slot, cell0 + c, kh,
                                                               &k4_i8[c], k4_sc[c],
                                                               &v4_raw[c], v4_sc[c], &iv4)) {
                        k8_mask |= (1u << c);
                    } else if (!use_dealt_t4 && use_k8_vrmpy &&
                               qsa_kv_load_v_and_k8_ptr(j->ctx, j->slot, cell0 + c, kh,
                                                        j->v_center, &k4_i8[c], k4_sc[c],
                                                        sl->v4[c])) {
                        k8_mask |= (1u << c);
                        v4_deq_done = 1;
                    } else {
                        qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                         sl->k4[c], sl->v4[c], 0);
                        f32_mask |= (1u << c);
                    }
                }
#else
                for (uint32_t c = 0u; c < 4u; c++) {
                    if (c_union & (1u << c)) {
                        qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                         sl->k4[c], sl->v4[c], 0);
                    }
                }
#endif
                for (uint32_t q = 0u; q < j->q_cnt; q++) {
                    uint32_t cmask = ((m0 >> q) & 1u)
                                   | (((m1 >> q) & 1u) << 1)
                                   | (((m2 >> q) & 1u) << 2)
                                   | (((m3 >> q) & 1u) << 3);
                    if (cmask == 0u) continue;
#ifdef __hexagon__
                    const uint32_t cm_k8  = cmask & k8_mask;
                    const uint32_t cm_f32 = cmask & f32_mask;
                    if (cm_k8) {
                        if (!(q_q8_mask & (1u << q))) {
                            const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                            q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                            q_q8_mask |= (1u << q);
                        }
                        if (use_dealt_t4 && !any_seq[q]) {
                            dealt_mode[q] = is_v4_fmt ? 2u : 1u;
                            qsa_u8_blk4_dealt_run(&sl->qq_i8[q][0][0], sl->qd_sc[q],
                                                  k4_i8, k4_sc, v4_raw, v4_sc, is_v4_fmt,
                                                  cm_k8, sl->ml[q], &sl->acc[q][0][0]);
                        } else {
                            if (use_dealt_t4 && !v4_deq_done) {
                                for (uint32_t c = 0u; c < 4u; c++) {
                                    if (k8_mask & (1u << c)) {
                                        if (is_v4_fmt) q4_hvx_dequant_v4_g64_256_v81((const uint8_t *)v4_raw[c], v4_sc[c], vc_kh, sl->v4[c]);
                                        else           q4_hvx_dequant_i8_g64_256_v81((const int8_t *)v4_raw[c], v4_sc[c], sl->v4[c]);
                                    }
                                }
                                v4_deq_done = 1;
                            }
                            q4_qsa_k8_blk4_arg_t ba;
                            ba.qq_8x256    = &sl->qq_i8[q][0][0];
                            ba.qd_sc_32    = sl->qd_sc[q];
                            ba.k4_i8[0]    = k4_i8[0];
                            ba.k4_i8[1]    = k4_i8[1];
                            ba.k4_i8[2]    = k4_i8[2];
                            ba.k4_i8[3]    = k4_i8[3];
                            ba.k4_sc_16    = &k4_sc[0][0];
                            ba.v4_256      = &sl->v4[0][0];
                            ba.ml_buf_512b = sl->ml[q];
                            ba.acc_8x256   = &sl->acc[q][0][0];
                            ba.cmask_4bit  = cm_k8;
                            q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                        }
                    }
                    if (cm_f32) {
                        qsa_u8_undeal_q_if_active(sl, q, dealt_mode, vc_kh);
                        any_seq[q] = 1u;
                        const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                        qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cm_f32,
                                           sl->ml[q], &sl->acc[q][0][0]);
                    }
#else
                    const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                    qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cmask,
                                       sl->ml[q], &sl->acc[q][0][0]);
#endif
                }
            }
#ifdef __hexagon__
            for (uint32_t q = 0u; q < j->q_cnt; q++) {
                qsa_u8_undeal_q_if_active(sl, q, dealt_mode, vc_kh);
            }
#endif
        } else {
            const uint32_t max_n_kv = j->dense_pos0 + j->q_cnt;
            for (uint32_t b = u0; b < u1; b++) {
#ifdef __hexagon__
                if (b + 2u < u1) {
                    qsa_kv_prefetch_blk4(j->ctx, j->slot, (b + 2u) * 4u);
                }
#endif
                const uint32_t cell0 = b * 4u;
                uint32_t c_union = (cell0 + 4u <= max_n_kv)
                                 ? 0xFu : ((1u << (max_n_kv - cell0)) - 1u);
#ifdef __hexagon__
                const int8_t *k4_i8[4] = { NULL, NULL, NULL, NULL };
                float k4_sc[4][4] __attribute__((aligned(16)));
                uint32_t k8_mask = 0u, f32_mask = 0u;
                for (uint32_t c = 0u; c < 4u; c++) {
                    if (!(c_union & (1u << c))) continue;
                    if (use_k8_vrmpy && qsa_kv_load_v_and_k8_ptr(j->ctx, j->slot, cell0 + c, kh,
                                                                 j->v_center, &k4_i8[c], k4_sc[c],
                                                                 sl->v4[c])) {
                        k8_mask |= (1u << c);
                    } else {
                        qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                         sl->k4[c], sl->v4[c], 0);
                        f32_mask |= (1u << c);
                    }
                }
#else
                for (uint32_t c = 0u; c < 4u; c++) {
                    if (c_union & (1u << c)) {
                        qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                         sl->k4[c], sl->v4[c], 0);
                    }
                }
#endif
                if (!j->tree_attn_mask) {
                    for (uint32_t q = 0u; q < j->q_cnt; q++) {
                        uint32_t n_kv_q = j->dense_pos0 + q + 1u;
                        if (cell0 >= n_kv_q) continue;
                        uint32_t cmask = (cell0 + 4u <= n_kv_q)
                                       ? 0xFu : ((1u << (n_kv_q - cell0)) - 1u);
#ifdef __hexagon__
                        const uint32_t cm_k8  = cmask & k8_mask;
                        const uint32_t cm_f32 = cmask & f32_mask;
                        if (cm_k8) {
                            if (!(q_q8_mask & (1u << q))) {
                                const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                                q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                                q_q8_mask |= (1u << q);
                            }
                            q4_qsa_k8_blk4_arg_t ba;
                            ba.qq_8x256    = &sl->qq_i8[q][0][0];
                            ba.qd_sc_32    = sl->qd_sc[q];
                            ba.k4_i8[0]    = k4_i8[0];
                            ba.k4_i8[1]    = k4_i8[1];
                            ba.k4_i8[2]    = k4_i8[2];
                            ba.k4_i8[3]    = k4_i8[3];
                            ba.k4_sc_16    = &k4_sc[0][0];
                            ba.v4_256      = &sl->v4[0][0];
                            ba.ml_buf_512b = sl->ml[q];
                            ba.acc_8x256   = &sl->acc[q][0][0];
                            ba.cmask_4bit  = cm_k8;
                            q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                        }
                        if (cm_f32) {
                            const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                            qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cm_f32,
                                               sl->ml[q], &sl->acc[q][0][0]);
                        }
#else
                        const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                        qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cmask,
                                           sl->ml[q], &sl->acc[q][0][0]);
#endif
                    }
                } else {
                    const uint32_t pos_start = j->dense_pos0;
                    if (cell0 + 4u <= pos_start) {
                        for (uint32_t q = 0u; q < j->q_cnt; q++) {
#ifdef __hexagon__
                            if (k8_mask) {
                                if (!(q_q8_mask & (1u << q))) {
                                    const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                                    q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                                    q_q8_mask |= (1u << q);
                                }
                                q4_qsa_k8_blk4_arg_t ba;
                                ba.qq_8x256    = &sl->qq_i8[q][0][0];
                                ba.qd_sc_32    = sl->qd_sc[q];
                                ba.k4_i8[0]    = k4_i8[0];
                                ba.k4_i8[1]    = k4_i8[1];
                                ba.k4_i8[2]    = k4_i8[2];
                                ba.k4_i8[3]    = k4_i8[3];
                                ba.k4_sc_16    = &k4_sc[0][0];
                                ba.v4_256      = &sl->v4[0][0];
                                ba.ml_buf_512b = sl->ml[q];
                                ba.acc_8x256   = &sl->acc[q][0][0];
                                ba.cmask_4bit  = k8_mask;
                                q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                            }
                            if (f32_mask) {
                                const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                                qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, f32_mask,
                                                   sl->ml[q], &sl->acc[q][0][0]);
                            }
#else
                            const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                            qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, 0xFu,
                                               sl->ml[q], &sl->acc[q][0][0]);
#endif
                        }
                    } else {
                        for (uint32_t q = 0u; q < j->q_cnt; q++) {
                            const uint32_t amask = (uint32_t)j->tree_attn_mask[q] & ((1u << (q + 1u)) - 1u);
                            uint32_t cmask = 0u;
                            for (uint32_t c = 0u; c < 4u; c++) {
                                const uint32_t cell = cell0 + c;
                                if (cell < pos_start) {
                                    cmask |= (1u << c);
                                } else if (cell < max_n_kv) {
                                    const uint32_t jj = cell - pos_start;
                                    if ((amask >> jj) & 1u) cmask |= (1u << c);
                                }
                            }
                            if (cmask == 0u) continue;
#ifdef __hexagon__
                            const uint32_t cm_k8  = cmask & k8_mask;
                            const uint32_t cm_f32 = cmask & f32_mask;
                            if (cm_k8) {
                                if (!(q_q8_mask & (1u << q))) {
                                    const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                                    q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                                    q_q8_mask |= (1u << q);
                                }
                                q4_qsa_k8_blk4_arg_t ba;
                                ba.qq_8x256    = &sl->qq_i8[q][0][0];
                                ba.qd_sc_32    = sl->qd_sc[q];
                                ba.k4_i8[0]    = k4_i8[0];
                                ba.k4_i8[1]    = k4_i8[1];
                                ba.k4_i8[2]    = k4_i8[2];
                                ba.k4_i8[3]    = k4_i8[3];
                                ba.k4_sc_16    = &k4_sc[0][0];
                                ba.v4_256      = &sl->v4[0][0];
                                ba.ml_buf_512b = sl->ml[q];
                                ba.acc_8x256   = &sl->acc[q][0][0];
                                ba.cmask_4bit  = cm_k8;
                                q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                            }
                            if (cm_f32) {
                                const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                                qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cm_f32,
                                                   sl->ml[q], &sl->acc[q][0][0]);
                            }
#else
                            const float *qh = j->q_heads_t0 + (size_t)q * 4096u + (size_t)kh * 2048u;
                            qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cmask,
                                               sl->ml[q], &sl->acc[q][0][0]);
#endif
                        }
                    }
                }
            }
        }
    }
}

/* Exact associative merge + sigmoid output gate across nw_per_kh split-K chunks for q_cnt queries. */
static __attribute__((noinline)) void qsa_u8_merge_and_gate(
    const qsa_u8_ws_t *ws, const float *q_full_t0, float *gated_t0,
    uint32_t q_cnt, uint32_t nw_per_kh) {
    float merged[256] __attribute__((aligned(128)));
    for (uint32_t q = 0u; q < q_cnt; q++) {
        const float *qfq = q_full_t0 + (size_t)q * 8192u;
        float       *goq = gated_t0  + (size_t)q * 4096u;
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            for (uint32_t h = 0u; h < 8u; h++) {
                const uint32_t gh_idx = kh * 8u + h;
                const float *gh = qfq + (size_t)gh_idx * 512u + 256u;
                float *dst      = goq + (size_t)gh_idx * 256u;
                if (nw_per_kh == 1u) {
                    const qsa_u8_wslot_t *sl = &ws->w[kh];
                    float ls = sl->ml[q][8u + h];
                    float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                    if (inv_l == 0.0f) {
                        memset(dst, 0, 256u * sizeof(float));
                    } else {
                        qsa_apply_gate_256(dst, sl->acc[q][h], gh, inv_l);
                    }
                    continue;
                }
                float gm = -FLT_MAX;
                for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                    const qsa_u8_wslot_t *sl = &ws->w[kh * nw_per_kh + sub];
                    float mm = sl->ml[q][h];
                    float ls = sl->ml[q][8u + h];
                    if (ls > 0.0f && mm > gm) gm = mm;
                }
                if (gm == -FLT_MAX) {
                    memset(dst, 0, 256u * sizeof(float));
                    continue;
                }
                float gl = 0.0f;
                memset(merged, 0, sizeof(merged));
                for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                    const qsa_u8_wslot_t *sl = &ws->w[kh * nw_per_kh + sub];
                    float mm = sl->ml[q][h];
                    float ls = sl->ml[q][8u + h];
                    if (ls <= 0.0f || mm == -FLT_MAX) continue;
                    float w = (mm == gm) ? 1.0f : expf(mm - gm);
                    gl += ls * w;
#ifdef __hexagon__
                    q4_hvx_vec_axpy_f32_v81(merged, sl->acc[q][h], w, 256u);
#else
                    for (uint32_t d = 0u; d < 256u; d++) merged[d] += w * sl->acc[q][h][d];
#endif
                }
                float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else {
                    qsa_apply_gate_256(dst, merged, gh, inv_l);
                }
            }
        }
    }
}

/* Direct (tile, kh) 8-query tiled dense causal prefill worker (when n_tiles*2 >= nw, 0 merge!). */
typedef struct {
    const q4_engine_ctx_t *ctx;
    qsa_u8_ws_t           *ws;
    const float           *q_heads;
    const float           *q_full;
    const float           *v_center;
    float                 *gated_all;
    uint32_t               slot;
    uint32_t               pos_start;
    uint32_t               batch_k;
    float                  scale;
} qsa_u8_dense_tile_job_t;

static void qsa_u8_dense_tile_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_u8_dense_tile_job_t *j = (const qsa_u8_dense_tile_job_t *)arg;
    const uint32_t n_tiles = (j->batch_k + 7u) >> 3;
    const uint32_t total   = n_tiles * 2u;
    qsa_u8_wslot_t *sl     = &j->ws->w[wid];

    for (uint32_t task = wid; task < total; task += nw) {
        const uint32_t tile  = task >> 1;
        const uint32_t kh    = task & 1u;
        const uint32_t t0    = tile * 8u;
        const uint32_t q_cnt = (t0 + 8u <= j->batch_k) ? 8u : (j->batch_k - t0);
        const uint32_t pos0  = j->pos_start + t0;
        const uint32_t max_n_kv = pos0 + q_cnt;
        const uint32_t n_blks   = (max_n_kv + 3u) >> 2;

        qsa_u8_wslot_reset(sl, q_cnt);
#ifdef __hexagon__
        const int use_k8_vrmpy = (!j->ctx->host_kv_load_fn &&
                                  (j->ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
                                   j->ctx->state->kv_format == Q4_KV_FMT_INT8_SYM));
        uint32_t q_q8_mask = 0u; /* #1715: lazy per-query Q quantize on first K8 hit */
#endif
        for (uint32_t b = 0u; b < n_blks; b++) {
#ifdef __hexagon__
            if (b + 2u < n_blks) {
                qsa_kv_prefetch_blk4(j->ctx, j->slot, (b + 2u) * 4u);
            }
#endif
            const uint32_t cell0 = b * 4u;
            uint32_t c_union = (cell0 + 4u <= max_n_kv)
                             ? 0xFu : ((1u << (max_n_kv - cell0)) - 1u);
#ifdef __hexagon__
            const int8_t *k4_i8[4] = { NULL, NULL, NULL, NULL };
            float k4_sc[4][4] __attribute__((aligned(16)));
            uint32_t k8_mask = 0u, f32_mask = 0u;
            for (uint32_t c = 0u; c < 4u; c++) {
                if (!(c_union & (1u << c))) continue;
                if (use_k8_vrmpy && qsa_kv_load_v_and_k8_ptr(j->ctx, j->slot, cell0 + c, kh,
                                                             j->v_center, &k4_i8[c], k4_sc[c],
                                                             sl->v4[c])) {
                    k8_mask |= (1u << c);
                } else {
                    qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                     sl->k4[c], sl->v4[c], 0);
                    f32_mask |= (1u << c);
                }
            }
#else
            for (uint32_t c = 0u; c < 4u; c++) {
                if (c_union & (1u << c)) {
                    qsa_kv_load_head(j->ctx, j->slot, cell0 + c, kh, j->v_center,
                                     sl->k4[c], sl->v4[c], 0);
                }
            }
#endif
            for (uint32_t q = 0u; q < q_cnt; q++) {
                uint32_t n_kv_q = pos0 + q + 1u;
                if (cell0 >= n_kv_q) continue;
                uint32_t cmask = (cell0 + 4u <= n_kv_q)
                               ? 0xFu : ((1u << (n_kv_q - cell0)) - 1u);
#ifdef __hexagon__
                const uint32_t cm_k8  = cmask & k8_mask;
                const uint32_t cm_f32 = cmask & f32_mask;
                if (cm_k8) {
                    if (!(q_q8_mask & (1u << q))) {
                        const float *qh = j->q_heads + (size_t)(t0 + q) * 4096u + (size_t)kh * 2048u;
                        q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                        q_q8_mask |= (1u << q);
                    }
                    q4_qsa_k8_blk4_arg_t ba;
                    ba.qq_8x256    = &sl->qq_i8[q][0][0];
                    ba.qd_sc_32    = sl->qd_sc[q];
                    ba.k4_i8[0]    = k4_i8[0];
                    ba.k4_i8[1]    = k4_i8[1];
                    ba.k4_i8[2]    = k4_i8[2];
                    ba.k4_i8[3]    = k4_i8[3];
                    ba.k4_sc_16    = &k4_sc[0][0];
                    ba.v4_256      = &sl->v4[0][0];
                    ba.ml_buf_512b = sl->ml[q];
                    ba.acc_8x256   = &sl->acc[q][0][0];
                    ba.cmask_4bit  = cm_k8;
                    q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                }
                if (cm_f32) {
                    const float *qh = j->q_heads + (size_t)(t0 + q) * 4096u + (size_t)kh * 2048u;
                    qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cm_f32,
                                       sl->ml[q], &sl->acc[q][0][0]);
                }
#else
                const float *qh = j->q_heads + (size_t)(t0 + q) * 4096u + (size_t)kh * 2048u;
                qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cmask,
                                   sl->ml[q], &sl->acc[q][0][0]);
#endif
            }
        }
        for (uint32_t q = 0u; q < q_cnt; q++) {
            const float *qft = j->q_full    + (size_t)(t0 + q) * 8192u + (size_t)kh * 8u * 512u;
            float       *got = j->gated_all + (size_t)(t0 + q) * 4096u + (size_t)kh * 2048u;
            for (uint32_t h = 0u; h < 8u; h++) {
                float ls = sl->ml[q][8u + h];
                float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                float *dst = got + (size_t)h * 256u;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else {
                    const float *gh = qft + (size_t)h * 512u + 256u;
                    qsa_apply_gate_256(dst, sl->acc[q][h], gh, inv_l);
                }
            }
        }
    }
}

/* =========================================================================
 * Wave-11B (BS-S2): 8-Thread-Parallel Hybrid U8xS8 + FP16 HMX QSA FlashAttention
 *   (C2_HYB_U8_AM — 7.31x 1T / ~8.5-9.5x 8T vs HVX FP32, cos >= 0.999998!)
 *
 *   - Supports BOTH dense causal prefill (K >= 16, pos_end <= 2048, K8V4_G64/INT8_SYM)
 *     AND sparse union-8 prefill (pos_end > 2048 / 4KVP cold-gathered blocks!).
 *   - Single persistent q4_pool_dispatch across all nw HVX workers + Thread-9 HMX:
 *       * Phase 1: HMX_QK(kt) [Thread 9] || HVX_O_ACC(kt-1) [all 8 HVX workers]
 *       * Phase 2: HVX_QK_EPI + Vectorized Online Softmax + P_PACK [all 8 HVX workers]
 *       * Phase 3: HMX_PV(kt) [Thread 9] || HVX_KV_PREP(kt+1) [all 8 HVX workers]
 *   - 0 B extra VTCM (slices vtcm->hmx_a2), 0 B extra permanent heap (reuses ws->w
 *     + worker_dq + in-place gated_all accumulation), 0 scalar VTCM reads/writes!
 *   - 0 stack bloat in q4_qsa_layer_forward (all entrypoints noinline <= 6 reg args).
 * ========================================================================= */

/* Wave 4E (W4E-1 / llama.cpp#34959): Exact R=4 lossless dense ceiling!
 * width(n_kv) = min(n_kv, min(budget, 2048) + (n_kv & 3)), capped at 2052.
 * Whenever n_kv <= dense_exact_max (n_pool = n_kv >> 2 <= top_k_blocks = min(budget,2048) >> 2),
 * 100% of tokens are selected with ZERO pruning -> bypass indexer completely (0-ULP exact!).
 * For default budget = 2048 (512 blocks): dense_exact_max = 2051! */
static inline uint32_t qsa_dense_exact_max_nkv(uint32_t budget) {
    const uint32_t b = (budget > 2048u) ? 2048u : budget;
    return ((b >> 2) << 2) + 3u;
}

typedef struct {
    const uint64_t *slab_mask;   /* [batch_k * mask_stride] exact 64-bit KV mask per query & tile */
    const uint8_t  *qt_active;   /* [n_qt    * mask_stride] non-zero iff any of 8 queries active */
    const uint16_t *act_kts;     /* [n_act_kt] physical KV tile IDs (skips dead KV tiles) */
    uint32_t        n_act_kt;
    uint32_t        mask_stride; /* n_kv_tot */
    uint32_t        max_n_kv;    /* total causal KV tokens (pos_start + s_tok) */
    /* D3 (llama.cpp#34018): TileWeave Br<=64 packed sparse cell stream (when tw_qmask64 != NULL) */
    const uint64_t *tw_qmask64;  /* [n_sparse_cells] exact 64-bit query mask per packed cell */
    const uint8_t  *tw_qt_active;/* [n_kt * 8] non-zero iff (kt, qt) has any active query */
} qsa_sparse_slab_t;

typedef struct qsa_hmx_pipe_s qsa_hmx_pipe_t;

typedef struct {
    const qsa_hmx_pipe_t *p;
    uint32_t              kt;
    uint32_t              slot;
    int                   parity;          /* -1 = all tiles, 0 = Half A (qt even), 1 = Half B (qt odd) */
} qsa_hmx_cb_arg_t;

struct __attribute__((aligned(64))) qsa_hmx_pipe_s {
    const q4_engine_ctx_t *ctx;
    const float           *q_heads;        /* [batch_k, 4096] */
    const float           *q_full;         /* [batch_k, 8192] */
    const uint16_t        *gate_f16;       /* Wave 3D (W3D-2b): optional compact [batch_k, 4096] FP16 gate! */
    const float           *v_center;       /* optional [512] */
    float                 *gated_all;      /* [batch_k, 4096] final gated output */
    float                 *o_acc_buf;      /* [batch_k, 4096] VTCM O_acc (W4C-Q2) or gated_all fallback */
    /* KV cache backing descriptors (for fast direct dense or gather sparse loads) */
    uint64_t               kb;
    uint64_t               vb;
    uint64_t               sb;
    const q4_kv_paging_desc_t *kvp;
    uint32_t               kv_fmt;         /* Q4_KV_FMT_K8V4_G64 or Q4_KV_FMT_INT8_SYM */
    uint32_t               stride_toks;
    uint32_t               lidx;
    /* Sparse cell list (NULL in dense causal or slab-masked sparse mode) */
    const uint32_t        *sparse_pos;     /* [n_kv_cells] logical or Q4_KV_GATHER_TAG pos */
    const uint8_t         *sparse_qmask;   /* [n_kv_cells] 8-bit mask for q=0..7 */
    /* D3 (llama.cpp#34018): TileWeave Br<=64 sparse cell masks & per-(kt,qt) skip flags */
    const uint64_t        *sparse_qmask64;     /* [n_kv_cells] 64-bit mask for q=0..63 or NULL */
    const uint8_t         *sparse_tw_qt_active;/* [n_kv * 8] non-zero iff (kt, qt) active or NULL */
    /* Wave 4E (W4E-1): Slab-wide sparse bitmask mode (slab_k up to 192/256, K_acc=256, 1x prepack!) */
    const uint64_t        *sparse_slab_mask;   /* [batch_k * sparse_mask_stride] or NULL */
    const uint8_t         *sparse_qt_active;   /* [n_qt    * sparse_mask_stride] or NULL */
    const uint16_t        *sparse_act_kts;     /* [n_kv] physical kt list (NULL => 0..n_kv-1) */
    uint32_t               sparse_mask_stride; /* n_kv_tot */
    uint32_t               n_kv_cells;     /* total KV cells (max_kv dense/slab-sp or n_sparse_cells) */
    uint32_t               n_kv;           /* loop steps: n_act_kt or (n_kv_cells + 63) >> 6 */
    uint32_t               pos_start;
    uint32_t               batch_k;        /* 1..256 (dense K_acc=256) or 1..128 (G=64) or 8 (sparse) */
    uint32_t               n_qt;           /* (batch_k + 7) >> 3 (1..32) */
    uint32_t               n_tiles_tot;    /* 2 * n_qt (2..64) */
    uint32_t               scale_bits;
    float                  scale;
    int                    is_sparse;
    int                    use_nop;
    int                    use_k256;       /* Wave 3D (W3D-2a): 1 = single-drain K_acc=256 QK! */
    uint32_t               kv_tile_bytes;  /* 100 KiB (K_acc=256) or 104 KiB (G=64) */
#define QSA_HMX_KV_TILE_BYTES      (104u * 1024u) /* G=64: 16K*2 K_wgt + 4K*2 K_bias + 32K*2 V_crot */
#define QSA_HMX_KV_TILE_K256_BYTES (100u * 1024u) /* K=256: 16K*2 K_wgt + 1K*2 K_bias + 2K pad + 32K*2 V_crot */

    /* VTCM pointers (2 KiB aligned; pure HVX vmem / HMX mxmem ONLY!) */
    uint8_t               *q_crot_u8;          /* [n_tiles_tot * 16 KiB] (<= 1,024 KiB) */
    uint8_t               *kv_bank_base[2];    /* [2] contiguous 100/104 KiB VTCM KV banks */
    uint8_t               *kv_k_wgt[2][2];     /* [slot][kh]: 16 KiB each (+0K, +16K) */
    uint8_t               *kv_k_bias[2][2];    /* [slot][kh]: 1 KiB (K256) or 4 KiB (G64) */
    uint8_t               *kv_v_crot[2][2];    /* [slot][kh]: 32 KiB each (+36K/+68K or +40K/+72K) */
    uint8_t               *s_out_vtcm;         /* [n_tiles_tot * 8 KiB (K256) or 32 KiB (G64)] */
    uint8_t               *o_out_vtcm;         /* [n_tiles_tot * 32 KiB] (<= 2,048 KiB) */
    uint8_t               *p_crot_vtcm;        /* [n_tiles_tot *  8 KiB] (<=   512 KiB) */
    const void            *bias_id;            /* 256 B FP16 identity bias */
    /* Wave 3B (Q2) / Wave 3D (W3D-2a): 1x pre-packed KV croton DDR cache (<= 3.13 MiB in buf_qkvz!) */
    const uint8_t         *kv_prepacked;       /* [n_kv_tot * kv_tile_bytes] contiguous KV banks */
    const float           *kv_prepacked_sc_w;  /* [n_kv_tot * 128 (K256) or 512 (G64)] f32 sc_w_eff */
    const float           *kv_prepacked_sc_v;  /* [n_kv_tot * 2] f32 sc_v */
    q4_dma_ctx_t          *dma;                /* uDMA handle for prepacked KV -> VTCM */
    int                    use_udma_kv;        /* 1 if wid==0 uDMA copies kv_bank */
    /* L1D/L2 DDR scratch pointers (carved from ws->w 608 KiB; 0 extra heap!) */
    float                 *v_f32_tile;     /* [2][64][256] (aliases q_u8_tmp during q_prep!) */
    uint8_t               *q_u8_tmp;       /* [Q4_DSP_MAX_WORKERS][64][256] (128 KiB) */
    uint16_t              *v_f16_tile;     /* [2][64][256] (64 KiB) */
    float                 *sx_q;           /* [n_tiles_tot * 64 * (1 or 4)] (<= 32 KiB) */
    float                 *m_state;        /* [n_tiles_tot * 64]            (<= 16 KiB) */
    float                 *l_state;        /* [n_tiles_tot * 64]            (<= 16 KiB) */
    float                 *alpha;          /* [n_tiles_tot * 64]            (<= 16 KiB) */
    float                 *beta;           /* [n_tiles_tot * 64]            (<= 16 KiB) */
    float                 *sc_w_eff;       /* [2][2][4][64]                 (    4 KiB) */
    float                 *v_row_amax;     /* [2][64]                       (  512 B)   */
    float                  sc_v[2][2];     /* [slot][kh] */
    int                    hmx_err;
    qsa_hmx_cb_arg_t       qk_arg;
    qsa_hmx_cb_arg_t       pv_arg;
    q4_submk_barrier_t     bar;
};

static inline uint32_t qsa_bs2_f32_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4u);
    return u;
}

static inline uint32_t qsa_bs2_phys_kt(const qsa_hmx_pipe_t *p, uint32_t step) {
    return p->sparse_act_kts ? (uint32_t)p->sparse_act_kts[step] : step;
}

static inline uint32_t qsa_bs2_tile_active(const qsa_hmx_pipe_t *p, uint32_t ti, uint32_t step) {
    if (p->sparse_tw_qt_active != NULL) {
        return p->sparse_tw_qt_active[(size_t)step * 8u + (ti >> 1)] ? 1u : 0u;
    }
    if (p->sparse_qt_active != NULL) {
        const uint32_t kt = qsa_bs2_phys_kt(p, step);
        return p->sparse_qt_active[(size_t)(ti >> 1) * p->sparse_mask_stride + kt] ? 1u : 0u;
    }
    if (p->is_sparse) return 1u;
    const uint32_t kt    = qsa_bs2_phys_kt(p, step);
    const uint32_t qt    = ti >> 1;
    const uint32_t t0    = qt * 8u;
    const uint32_t q_cnt = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
    const uint32_t pos0  = p->pos_start + t0;
    return (kt * 64u < pos0 + q_cnt) ? 1u : 0u;
}

static inline void qsa_bs2_resolve_cell(const qsa_hmx_pipe_t *p, uint32_t cell_pos,
                                        uint64_t *kb_o, uint64_t *vb_o,
                                        uint64_t *sb_o, uint64_t *tok_o) {
    if ((cell_pos & Q4_KV_GATHER_TAG) != 0u) {
        *kb_o  = p->kvp ? p->kvp->gather_k_vaddr : 0ULL;
        *vb_o  = p->kvp ? p->kvp->gather_v_vaddr : 0ULL;
        *sb_o  = p->kvp ? p->kvp->gather_s_vaddr : 0ULL;
        *tok_o = (uint64_t)(cell_pos & 0x7FFFFFFFu);
    } else {
        uint32_t rp = p->kvp ? (cell_pos % p->kvp->ring_cap_toks) : cell_pos;
        *kb_o  = p->kb;
        *vb_o  = p->vb;
        *sb_o  = p->sb;
        *tok_o = (uint64_t)p->lidx * (uint64_t)p->stride_toks + (uint64_t)rp;
    }
}

#ifndef __hexagon__
/* Portable C11 bit-accurate equivalents of the BS-S2 HVX/HMX primitives for host-ref 8T/6T/1T tests. */
static void qsa_bs2_host_quant_u8_row(const float *src, uint32_t ng, uint8_t *dst_u8, float *sx_out) {
    if (!src) {
        memset(dst_u8, 128, (size_t)ng * 64u);
        for (uint32_t g = 0u; g < ng; g++) sx_out[g] = 0.0f;
        return;
    }
    for (uint32_t g = 0u; g < ng; g++) {
        const float *xg = src + (size_t)g * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 64u; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float sx  = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sx_out[g] = sx;
        for (uint32_t i = 0u; i < 64u; i++) {
            int32_t q = (int32_t)lrintf(xg[i] * inv);
            if (q >  127) q =  127;
            if (q < -127) q = -127; /* u8 >= 1 NG-ISA-12 clamp */
            dst_u8[g * 64u + i] = (uint8_t)(q + 128);
        }
    }
}

static uint32_t qsa_bs2_host_shift_p(uint32_t l1_w) {
    uint32_t mag = l1_w << 7;
    if (mag == 0u) return 0u;
    uint32_t lz = (uint32_t)__builtin_clz(mag);
    return (lz < 17u) ? (17u - lz) : 0u;
}

static void qsa_bs2_host_pack_k32_and_bias(const int8_t *src_r0, uint32_t row_stride,
                                           uint8_t *dst_w2k, uint32_t *dst_bias_512b,
                                           float *sc_eff_32, const uint32_t *h32, float scale) {
    int8_t *wout = (int8_t *)dst_w2k;
    for (uint32_t c = 0u; c < 32u; c++) {
        const int8_t *row = src_r0 + (size_t)c * row_stride;
        uint32_t l1 = 0u;
        for (uint32_t k = 0u; k < 64u; k++) {
            int8_t v = row[k];
            wout[c * 64u + k] = v;
            l1 += (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
        }
        uint32_t p = qsa_bs2_host_shift_p(l1);
        dst_bias_512b[c] = p;
        sc_eff_32[c] = q4_f16_to_f32_bits((uint16_t)h32[c]) * scale * (float)(1u << p);
    }
}

static void qsa_bs2_host_gemm_qk_64x64(const uint8_t *q_u8_64x256, const uint8_t *k_wgt_16k,
                                       uint8_t *s_out_32k, const uint8_t *k_bias_4k) {
    uint16_t *sout = (uint16_t *)s_out_32k; /* [4 groups][64 rows][64 cols] = 32 KiB */
    for (uint32_t g = 0u; g < 4u; g++) {
        const int8_t   *kw_l = (const int8_t   *)(k_wgt_16k + (size_t)g * 4096u);
        const int8_t   *kw_r = (const int8_t   *)(k_wgt_16k + (size_t)g * 4096u + 2048u);
        const uint32_t *bp_l = (const uint32_t *)(k_bias_4k + (size_t)g * 1024u);
        const uint32_t *bp_r = (const uint32_t *)(k_bias_4k + (size_t)g * 1024u + 512u);
        uint16_t *sg = sout + (size_t)g * 4096u;
        for (uint32_t r = 0u; r < 64u; r++) {
            const uint8_t *qr = q_u8_64x256 + (size_t)r * 256u + (size_t)g * 64u;
            for (uint32_t c = 0u; c < 64u; c++) {
                const int8_t *kc = (c < 32u) ? (kw_l + (size_t)c * 64u) : (kw_r + (size_t)(c - 32u) * 64u);
                uint32_t p = (c < 32u) ? bp_l[c] : bp_r[c - 32u];
                int32_t dot = 0;
                for (uint32_t k = 0u; k < 64u; k++) dot += ((int32_t)qr[k] - 128) * (int32_t)kc[k];
                int32_t hr = (p > 0u) ? (1 << (p - 1u)) : 0;
                int32_t v  = ((dot + hr) >> p) + 32768;
                if (v < 0) v = 0;
                if (v > 65535) v = 65535;
                sg[r * 64u + c] = (uint16_t)v;
            }
        }
    }
}

static void qsa_bs2_host_quant_u8_row_k256(const float *src, uint8_t *dst_u8, float *sx_out) {
    if (!src) {
        memset(dst_u8, 128, 256u);
        *sx_out = 0.0f;
        return;
    }
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 256u; i++) {
        float a = fabsf(src[i]);
        if (a > amax) amax = a;
    }
    float sx  = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *sx_out = sx;
    for (uint32_t i = 0u; i < 256u; i++) {
        int32_t q = (int32_t)lrintf(src[i] * inv);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        dst_u8[i] = (uint8_t)(q + 128);
    }
}

static void qsa_bs2_host_pack_k32_k256_and_bias(const int8_t *src_r0, uint32_t row_stride,
                                                uint8_t *dst_w8k, uint32_t *dst_bias_512b,
                                                float *sc_eff_32, const uint32_t *sr_h32, float scale) {
    int8_t *wout = (int8_t *)dst_w8k;
    for (uint32_t c = 0u; c < 32u; c++) {
        const int8_t *row = src_r0 + (size_t)c * row_stride;
        float s4[4];
        float smax = 0.0f;
        for (uint32_t g = 0u; g < 4u; g++) {
            s4[g] = q4_f16_to_f32_bits((uint16_t)sr_h32[g * 32u + c]);
            if (s4[g] > smax) smax = s4[g];
        }
        uint32_t l1 = 0u;
        for (uint32_t g = 0u; g < 4u; g++) {
            int32_t rq = (smax > 0.0f) ? (int32_t)lrintf((s4[g] / smax) * 32768.0f) : 0;
            if (rq > 32767) rq = 32767;
            if (rq < 0)     rq = 0;
            int exact_one = (smax > 0.0f && s4[g] >= smax * 0.99995f) ? 1 : 0;
            for (uint32_t k = 0u; k < 64u; k++) {
                int32_t v = (int32_t)row[g * 64u + k];
                if (!exact_one) {
                    v = (v * rq + (v >= 0 ? 16384 : -16384)) / 32768;
                    if (v >  127) v =  127;
                    if (v < -127) v = -127;
                }
                wout[c * 256u + g * 64u + k] = (int8_t)v;
                l1 += (uint32_t)(v < 0 ? -v : v);
            }
        }
        uint32_t p = qsa_bs2_host_shift_p(l1);
        dst_bias_512b[c] = p;
        sc_eff_32[c] = smax * scale * (float)(1u << p);
    }
}

static void qsa_bs2_host_gemm_qk_64x64_k256(const uint8_t *q_u8_64x256, const uint8_t *k_wgt_16k,
                                            uint8_t *s_out_8k, const uint8_t *k_bias_1k) {
    uint16_t *sout = (uint16_t *)s_out_8k; /* [64 rows][64 cols] = 8 KiB */
    const int8_t   *kw_l = (const int8_t   *)(k_wgt_16k + 0u);
    const int8_t   *kw_r = (const int8_t   *)(k_wgt_16k + 8192u);
    const uint32_t *bp_l = (const uint32_t *)(k_bias_1k + 0u);
    const uint32_t *bp_r = (const uint32_t *)(k_bias_1k + 512u);
    for (uint32_t r = 0u; r < 64u; r++) {
        const uint8_t *qr = q_u8_64x256 + (size_t)r * 256u;
        for (uint32_t c = 0u; c < 64u; c++) {
            const int8_t *kc = (c < 32u) ? (kw_l + (size_t)c * 256u) : (kw_r + (size_t)(c - 32u) * 256u);
            uint32_t p = (c < 32u) ? bp_l[c] : bp_r[c - 32u];
            int32_t dot = 0;
            for (uint32_t k = 0u; k < 256u; k++) dot += ((int32_t)qr[k] - 128) * (int32_t)kc[k];
            int32_t hr = (p > 0u) ? (1 << (p - 1u)) : 0;
            int32_t v  = ((dot + hr) >> p) + 32768;
            if (v < 0) v = 0;
            if (v > 65535) v = 65535;
            sout[r * 64u + c] = (uint16_t)v;
        }
    }
}

static void qsa_bs2_host_gemm_pv_32x256(const uint16_t *p_f16_32x64, const uint16_t *v_f16_64x256,
                                        uint16_t *o_f16_32x256) {
    for (uint32_t r = 0u; r < 32u; r++) {
        const uint16_t *pr = p_f16_32x64 + (size_t)r * 64u;
        uint16_t *orow = o_f16_32x256 + (size_t)r * 256u;
        for (uint32_t d = 0u; d < 256u; d++) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 64u; k++) {
                acc += q4_f16_to_f32_bits(pr[k]) * q4_f16_to_f32_bits(v_f16_64x256[k * 256u + d]);
            }
            orow[d] = q4_f32_to_f16_bits(acc);
        }
    }
}
#endif

/* Pure-HMX Thread-9 callback: batched Q*K^T (U8xS8 K_acc=256 or G=64) across active tiles!
 * ZERO HVX instructions inside this callback on Hexagon! */
static void qsa_hmx_qk_cb(void *arg) {
    const qsa_hmx_cb_arg_t *a = (const qsa_hmx_cb_arg_t *)arg;
    const qsa_hmx_pipe_t   *p = a->p;
    const uint32_t kt   = a->kt;
    const uint32_t slot = a->slot;
    const int parity    = a->parity;
    for (uint32_t ti = 0u; ti < p->n_tiles_tot; ti++) {
        if (parity >= 0 && (int)((ti >> 1) & 1u) != parity) continue;
        if (!qsa_bs2_tile_active(p, ti, kt)) continue;
        const uint32_t kh = ti & 1u;
        if (p->use_k256) {
#ifdef __hexagon__
            if (p->use_nop) {
                q4_hmx_gemm_64x64_k_u8s8_dual_nop_v81(
                    p->q_crot_u8 + (size_t)ti * 16384u,
                    p->kv_k_wgt[slot][kh],
                    p->s_out_vtcm + (size_t)ti * 8192u,
                    p->kv_k_bias[slot][kh], 256u);
            } else {
                q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                    p->q_crot_u8 + (size_t)ti * 16384u,
                    p->kv_k_wgt[slot][kh],
                    p->s_out_vtcm + (size_t)ti * 8192u,
                    p->kv_k_bias[slot][kh], 256u);
            }
#else
            qsa_bs2_host_gemm_qk_64x64_k256(
                p->q_crot_u8 + (size_t)ti * 16384u,
                p->kv_k_wgt[slot][kh],
                p->s_out_vtcm + (size_t)ti * 8192u,
                p->kv_k_bias[slot][kh]);
#endif
        } else {
#ifdef __hexagon__
            if (p->use_nop) {
                q4_hmx_gemm_64x64_g64_u8s8_dual_nop_v81(
                    p->q_crot_u8 + (size_t)ti * 16384u,
                    p->kv_k_wgt[slot][kh],
                    p->s_out_vtcm + (size_t)ti * 32768u,
                    p->kv_k_bias[slot][kh], 4u);
            } else {
                q4_hmx_gemm_64x64_g64_u8s8_dual_v81(
                    p->q_crot_u8 + (size_t)ti * 16384u,
                    p->kv_k_wgt[slot][kh],
                    p->s_out_vtcm + (size_t)ti * 32768u,
                    p->kv_k_bias[slot][kh], 4u);
            }
#else
            qsa_bs2_host_gemm_qk_64x64(
                p->q_crot_u8 + (size_t)ti * 16384u,
                p->kv_k_wgt[slot][kh],
                p->s_out_vtcm + (size_t)ti * 32768u,
                p->kv_k_bias[slot][kh]);
#endif
        }
    }
}

/* Pure-HMX Thread-9 callback: batched P*V (FP16 K=64) across ALL active (kh, qt) tiles!
 * ZERO HVX instructions inside this callback on Hexagon! */
static void qsa_hmx_pv_cb(void *arg) {
    const qsa_hmx_cb_arg_t *a = (const qsa_hmx_cb_arg_t *)arg;
    const qsa_hmx_pipe_t   *p = a->p;
    const uint32_t kt   = a->kt;
    const uint32_t slot = a->slot;
    const int parity    = a->parity;
    for (uint32_t ti = 0u; ti < p->n_tiles_tot; ti++) {
        if (parity >= 0 && (int)((ti >> 1) & 1u) != parity) continue;
        if (!qsa_bs2_tile_active(p, ti, kt)) continue;
        const uint32_t kh     = ti & 1u;
        const uint32_t qt     = ti >> 1;
        const uint32_t t0     = qt * 8u;
        const uint32_t q_cnt  = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
        const uint32_t n_rows = q_cnt * 8u;
        const uint32_t n_h    = (n_rows > 32u) ? 2u : 1u;
#ifdef __hexagon__
        const uint8_t  *v_crot = p->kv_v_crot[slot][kh];
        const uint8_t  *p_crot = p->p_crot_vtcm + (size_t)ti * 8192u;
        uint8_t        *o_out  = p->o_out_vtcm  + (size_t)ti * 32768u;
        /* C5: Fuse 16x q4_hmx_gemm_32xK_hf_v81 -> 1x q4_hmx_gemm_grid_hf_v81 (3.38x fewer packets!). */
        const uint32_t dims_pack = (n_h & 0xFFu) | (8u << 8) | (2u << 16);
        const uint32_t out_pack  = 8u | (1u << 8) | ((uint32_t)(p->use_nop & 1) << 16);
        q4_hmx_gemm_grid_hf_v81(p_crot, v_crot, o_out, p->bias_id, dims_pack, out_pack);
#else
        const uint16_t *v_f16 = (const uint16_t *)p->kv_v_crot[slot][kh];
        for (uint32_t half = 0u; half < n_h; half++) {
            const uint16_t *p_f16 = (const uint16_t *)(p->p_crot_vtcm + (size_t)ti * 8192u + (size_t)half * 4096u);
            uint16_t       *o_f16 = (uint16_t       *)(p->o_out_vtcm  + (size_t)ti * 32768u + (size_t)half * 16384u);
            qsa_bs2_host_gemm_pv_32x256(p_f16, v_f16, o_f16);
        }
#endif
    }
}

/* 8T parallel Q quantization & U8 croton pack (runs ONCE per layer into pinned VTCM!). */
static void qsa_hmx_q_prep_slice(qsa_hmx_pipe_t *p, uint32_t wid, uint32_t nw) {
    uint8_t *qu8 = p->q_u8_tmp + (size_t)wid * 16384u; /* [64][256] in DDR */
    for (uint32_t ti = wid; ti < p->n_tiles_tot; ti += nw) {
        const uint32_t kh     = ti & 1u;
        const uint32_t qt     = ti >> 1;
        const uint32_t t0     = qt * 8u;
        const uint32_t q_cnt  = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
        const uint32_t n_rows = q_cnt * 8u;
        const uint32_t gr0    = ti * 64u;
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint32_t t = t0 + (r >> 3);
            const uint32_t h = kh * 8u + (r & 7u);
            const float *qh  = p->q_heads + (size_t)t * 4096u + (size_t)h * 256u;
            if (p->use_k256) {
#ifdef __hexagon__
                q4_hmx_quant_act_u8_nosum_v81(qh, 256u, qu8 + (size_t)r * 256u,
                                              p->sx_q + (size_t)(gr0 + r));
#else
                qsa_bs2_host_quant_u8_row_k256(qh, qu8 + (size_t)r * 256u,
                                               p->sx_q + (size_t)(gr0 + r));
#endif
            } else {
#ifdef __hexagon__
                q4_hmx_quant_act_u8_row_v81(qh, 4u, qu8 + (size_t)r * 256u,
                                            p->sx_q + (size_t)(gr0 + r) * 4u);
#else
                qsa_bs2_host_quant_u8_row(qh, 4u, qu8 + (size_t)r * 256u,
                                          p->sx_q + (size_t)(gr0 + r) * 4u);
#endif
            }
            p->m_state[gr0 + r] = -FLT_MAX;
            p->l_state[gr0 + r] = 0.0f;
            p->alpha[gr0 + r]   = 1.0f;
            p->beta[gr0 + r]    = 0.0f;
        }
        for (uint32_t r = n_rows; r < 64u; r++) {
            if (p->use_k256) {
                memset(qu8 + (size_t)r * 256u, 128, 256u);
                p->sx_q[gr0 + r] = 0.0f;
            } else {
#ifdef __hexagon__
                q4_hmx_quant_act_u8_row_v81(NULL, 4u, qu8 + (size_t)r * 256u,
                                            p->sx_q + (size_t)(gr0 + r) * 4u);
#else
                qsa_bs2_host_quant_u8_row(NULL, 4u, qu8 + (size_t)r * 256u,
                                          p->sx_q + (size_t)(gr0 + r) * 4u);
#endif
            }
            p->m_state[gr0 + r] = -FLT_MAX;
            p->l_state[gr0 + r] = 0.0f;
            p->alpha[gr0 + r]   = 1.0f;
            p->beta[gr0 + r]    = 0.0f;
        }
#ifdef __hexagon__
        q4_hmx_pack_act_64xK_u8_v81(qu8, p->q_crot_u8 + (size_t)ti * 16384u, 256u);
#else
        memcpy(p->q_crot_u8 + (size_t)ti * 16384u, qu8, 16384u);
#endif
    }
}

/* 8T parallel KV tile prep into kv_slot[slot]: packs K S8 crotons + hi/lo bias AND
 * dequantizes V -> tile-scaled FP16 -> V crotons for BOTH KV heads simultaneously! */
static int qsa_hmx_kv_prep_slice(qsa_hmx_pipe_t *p, uint32_t kt, uint32_t slot,
                                 uint32_t wid, uint32_t nw,
                                 uint32_t n_other, uint32_t *seq_io) {
    const uint32_t kv0    = kt * 64u;
    const uint32_t kv_cnt = (kv0 + 64u <= p->n_kv_cells) ? 64u : (p->n_kv_cells - kv0);
    uint8_t  *wl1     = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    int8_t   *k_sub   = (int8_t   *)(wl1 +    0u); /* 2,048 B */
#ifdef __hexagon__
    int32_t  *sum_tmp = (int32_t  *)(wl1 + 2048u); /*   128 B */
    uint32_t *l1_tmp  = (uint32_t *)(wl1 + 2176u); /*   128 B */
#endif
    uint32_t *h32_tmp = (uint32_t *)(wl1 + 2304u); /*   128 B */

    /* Check if dense contiguous full 64-token slice (zero-copy strided K pack!). */
    int dense_contig = 0;
    const int8_t   *k_contig_base = NULL;
    const uint16_t *s_contig_base = NULL;
    if (!p->is_sparse && kv_cnt == 64u) {
        uint32_t rp = p->kvp ? (kv0 % p->kvp->ring_cap_toks) : kv0;
        if (rp + 64u <= p->stride_toks) {
            uint64_t tok0 = (uint64_t)p->lidx * (uint64_t)p->stride_toks + (uint64_t)rp;
            const int8_t *kp = (const int8_t *)(uintptr_t)(p->kb + tok0 * 512ULL);
            if (((uintptr_t)kp & 63u) == 0u) {
                dense_contig  = 1;
                k_contig_base = kp;
                s_contig_base = (const uint16_t *)(uintptr_t)(p->sb + tok0 * 32ULL);
            }
        }
    }

    /* Sub-stage 1A: 16-way parallel K S8 croton + hi/lo bias pack (2 kh x 4 groups x 2 halves). */
    for (uint32_t task = wid; task < 16u; task += nw) {
        const uint32_t kh   = task >> 3;
        const uint32_t g    = (task >> 1) & 3u;
        const uint32_t half = task & 1u;
        uint8_t  *dst_w   = p->kv_k_wgt[slot][kh]  + (size_t)g * 4096u + (size_t)half * 2048u;
        uint32_t *dst_b   = (uint32_t *)(p->kv_k_bias[slot][kh] + (size_t)g * 1024u + (size_t)half * 512u);
        float    *dst_sc  = p->sc_w_eff + ((((size_t)slot * 2u + kh) * 4u + g) * 64u) + (size_t)half * 32u;

        if (dense_contig) {
            const int8_t   *src_r0 = k_contig_base + (size_t)(half * 32u) * 512u + (size_t)kh * 256u + (size_t)g * 64u;
            const uint16_t *ss_r0  = s_contig_base + (size_t)(half * 32u) * 16u  + (size_t)kh * 4u + g;
            for (uint32_t c = 0u; c < 32u; c++) {
                h32_tmp[c] = (uint32_t)ss_r0[c * 16u];
            }
#ifdef __hexagon__
            q4_hmx_pack_wgt_32x64_s8_strided_v81(src_r0, 512u, dst_w, sum_tmp, l1_tmp);
            q4_hmx_fill_i8_bias_hilo_v81(dst_b, sum_tmp, l1_tmp, dst_sc, h32_tmp, p->scale_bits);
#else
            qsa_bs2_host_pack_k32_and_bias(src_r0, 512u, dst_w, dst_b, dst_sc, h32_tmp, p->scale);
#endif
        } else {
            for (uint32_t c = 0u; c < 32u; c++) {
                const uint32_t j = half * 32u + c;
                if (j < kv_cnt) {
                    uint32_t cpos = p->is_sparse ? p->sparse_pos[kv0 + j] : (kv0 + j);
                    uint64_t kb, vb, sb, tok_idx;
                    qsa_bs2_resolve_cell(p, cpos, &kb, &vb, &sb, &tok_idx);
                    const int8_t   *ks = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL) + kh * 256u + g * 64u;
                    const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 32ULL);
                    memcpy(k_sub + (size_t)c * 64u, ks, 64u);
                    h32_tmp[c] = (uint32_t)ss[kh * 4u + g];
                } else {
                    memset(k_sub + (size_t)c * 64u, 0, 64u);
                    h32_tmp[c] = 0u;
                }
            }
#ifdef __hexagon__
            q4_hmx_pack_wgt_32x64_s8_v81(k_sub, dst_w, sum_tmp, l1_tmp);
            q4_hmx_fill_i8_bias_hilo_v81(dst_b, sum_tmp, l1_tmp, dst_sc, h32_tmp, p->scale_bits);
#else
            qsa_bs2_host_pack_k32_and_bias(k_sub, 64u, dst_w, dst_b, dst_sc, h32_tmp, p->scale);
#endif
        }
    }

    /* Sub-stage 1B: 2*kv_cnt-way parallel V dequant -> v_f32_tile + per-row amax. */
    const uint32_t v_tasks = 2u * kv_cnt;
    for (uint32_t vt = wid; vt < v_tasks; vt += nw) {
        const uint32_t kh   = (vt < kv_cnt) ? 0u : 1u;
        const uint32_t j    = (vt < kv_cnt) ? vt : (vt - kv_cnt);
        const uint32_t cpos = p->is_sparse ? p->sparse_pos[kv0 + j] : (kv0 + j);
        uint64_t kb, vb, sb, tok_idx;
        qsa_bs2_resolve_cell(p, cpos, &kb, &vb, &sb, &tok_idx);
        float *v_dst = p->v_f32_tile + ((size_t)kh * 64u + j) * 256u;
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 32ULL);
        if (p->kv_fmt == Q4_KV_FMT_K8V4_G64) {
            const uint8_t *vs = (const uint8_t *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u;
            const float   *vc = p->v_center ? (p->v_center + kh * 256u) : NULL;
            float svh4[4];
            for (uint32_t g = 0u; g < 4u; g++) {
                svh4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            }
#ifdef __hexagon__
            q4_hvx_dequant_v4_g64_256_v81(vs, svh4, vc, v_dst);
#else
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t i = 0u; i < 32u; i++) {
                    uint8_t b = vs[g * 32u + i];
                    uint32_t i0 = g * 64u + 2u * i;
                    v_dst[i0]      = (float)(2 * (int32_t)(b & 0x0Fu) - 15) * svh4[g] + (vc ? vc[i0]      : 0.0f);
                    v_dst[i0 + 1u] = (float)(2 * (int32_t)(b >> 4)    - 15) * svh4[g] + (vc ? vc[i0 + 1u] : 0.0f);
                }
            }
#endif
        } else { /* Q4_KV_FMT_INT8_SYM */
            const int8_t *vs = (const int8_t *)(uintptr_t)(vb + tok_idx * 512ULL) + kh * 256u;
            float sv4[4];
            for (uint32_t g = 0u; g < 4u; g++) sv4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
#ifdef __hexagon__
            q4_hvx_dequant_i8_g64_256_v81(vs, sv4, v_dst);
#else
            for (uint32_t g = 0u; g < 4u; g++) {
                for (uint32_t i = 0u; i < 64u; i++) v_dst[g * 64u + i] = (float)vs[g * 64u + i] * sv4[g];
            }
#endif
        }
#ifdef __hexagon__
        p->v_row_amax[kh * 64u + j] = q4_hvx_amax_f32_v81(v_dst, 256u);
#else
        float am = 0.0f;
        for (uint32_t d = 0u; d < 256u; d++) {
            float a = fabsf(v_dst[d]);
            if (a > am) am = a;
        }
        p->v_row_amax[kh * 64u + j] = am;
#endif
    }

    if (q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return Q4_ERR_WATCHDOG;

    /* Sub-stage 2: Compute per-kh tile V scale & convert V -> FP16 in parallel across 128 rows! */
    float sc_v[2], inv_sc_v[2];
    for (uint32_t kh = 0u; kh < 2u; kh++) {
        float am = 0.0f;
        const float *ra = p->v_row_amax + (size_t)kh * 64u;
        for (uint32_t j = 0u; j < kv_cnt; j++) {
            if (ra[j] > am) am = ra[j];
        }
        if (am > 1e-12f) {
            sc_v[kh]     = am * 0.25f;
            inv_sc_v[kh] = 1.0f / sc_v[kh];
        } else {
            sc_v[kh]     = 1.0f;
            inv_sc_v[kh] = 0.0f;
        }
    }
    if (wid == 0u) {
        p->sc_v[slot][0] = sc_v[0];
        p->sc_v[slot][1] = sc_v[1];
    }
    for (uint32_t vt = wid; vt < 128u; vt += nw) {
        const uint32_t kh = vt >> 6;
        const uint32_t j  = vt & 63u;
        uint16_t *dst16 = p->v_f16_tile + ((size_t)kh * 64u + j) * 256u;
        if (j < kv_cnt) {
            const float *src32 = p->v_f32_tile + ((size_t)kh * 64u + j) * 256u;
#ifdef __hexagon__
            q4_hvx_f32_to_f16_scale_256_v81(src32, dst16, inv_sc_v[kh]);
#else
            float inv = inv_sc_v[kh];
            for (uint32_t d = 0u; d < 256u; d++) dst16[d] = q4_f32_to_f16_bits(src32[d] * inv);
#endif
        } else {
            memset(dst16, 0, 256u * sizeof(uint16_t));
        }
    }

    if (q4_submk_barrier(&p->bar, wid, n_other, seq_io) != Q4_OK) return Q4_ERR_WATCHDOG;

    /* Sub-stage 3: 8-way parallel FP16 V croton pack (2 kh x 4 D-chunks -> exact 1:1 on 8T!). */
    for (uint32_t task = wid; task < 8u; task += nw) {
        const uint32_t kh = task >> 2;
        const uint32_t c  = task & 3u;
#ifdef __hexagon__
        q4_hmx_pack_col_Kx64_hf_v81(
            p->v_f16_tile + (size_t)kh * 64u * 256u + (size_t)c * 64u,
            p->kv_v_crot[slot][kh] + (size_t)c * 8192u, 64u, 256u);
#else
        /* Host-ref: copy 64x64 chunk directly into [64][256] FP16 V buffer. */
        uint16_t *vd = (uint16_t *)p->kv_v_crot[slot][kh];
        const uint16_t *vs = p->v_f16_tile + (size_t)kh * 64u * 256u;
        for (uint32_t j = 0u; j < 64u; j++) {
            memcpy(vd + (size_t)j * 256u + (size_t)c * 64u,
                   vs + (size_t)j * 256u + (size_t)c * 64u,
                   64u * sizeof(uint16_t));
        }
#endif
    }
    return Q4_OK;
}

/* 8T parallel QK epilogue + vectorized HVX online softmax + P FP16 croton pack!
 * Wave 3B (Q3) + Wave 3D (W3D-2a): Single fused ASM call (K_acc=256 or G=64) per tile,
 * supporting split-tile parity (Half A / Half B) for HMX||HVX overlap! */
static void qsa_hmx_qk_epi_sm_pack_slice_p(qsa_hmx_pipe_t *p, uint32_t step, uint32_t slot,
                                           int parity, uint32_t wid, uint32_t nw) {
    const uint32_t kt     = qsa_bs2_phys_kt(p, step);
    const uint32_t kv0    = kt * 64u;
    const uint32_t kv_cnt = (kv0 + 64u <= p->n_kv_cells) ? 64u : (p->n_kv_cells - kv0);
#ifndef __hexagon__
    uint8_t  *wl1       = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u);
    float    (*scores)[64] = (float    (*)[64])(wl1 +     0u); /* 16,384 B */
    uint16_t (*p_f16)[64]  = (uint16_t (*)[64])(wl1 + 16384u); /*  8,192 B */
    float    *p_f32_row = (float *)(wl1 + 24576u);             /*    256 B */
    float    *m_blk_arr = (float *)(wl1 + 24832u);             /*    256 B */
    float    *diff_arr  = (float *)(wl1 + 25088u);             /*    256 B */
    float    *exp_arr   = (float *)(wl1 + 25344u);             /*    256 B */
#endif
    const uint32_t n_iter = (parity < 0) ? p->n_tiles_tot
                          : ((parity == 0) ? (((p->n_qt + 1u) >> 1) * 2u)
                                           : ((p->n_qt >> 1) * 2u));

    for (uint32_t idx = wid; idx < n_iter; idx += nw) {
        const uint32_t ti = (parity < 0) ? idx
                          : ((idx & ~1u) * 2u + ((uint32_t)parity << 1) + (idx & 1u));
        if (!qsa_bs2_tile_active(p, ti, step)) continue;
        const uint32_t kh     = ti & 1u;
        const uint32_t qt     = ti >> 1;
        const uint32_t t0     = qt * 8u;
        const uint32_t q_cnt  = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
        const uint32_t n_rows = q_cnt * 8u;
        const uint32_t pos0   = p->pos_start + t0;
        const uint32_t gr0    = ti * 64u;
        const uint8_t *s_out  = p->s_out_vtcm + (size_t)ti * (p->use_k256 ? 8192u : 32768u);
        const float   *sc_w0  = p->use_k256
                              ? (p->kv_prepacked_sc_w + ((size_t)kt * 2u + kh) * 64u)
                              : (p->kv_prepacked_sc_w
                                 ? (p->kv_prepacked_sc_w + ((size_t)kt * 2u + kh) * 256u)
                                 : (p->sc_w_eff + (((size_t)slot * 2u + kh) * 4u) * 64u));

        uint64_t q_mask64[8] __attribute__((aligned(8)));
        if (p->sparse_slab_mask != NULL) {
            const uint64_t *sm = p->sparse_slab_mask + (size_t)t0 * p->sparse_mask_stride + kt;
            for (uint32_t qi = 0u; qi < q_cnt; qi++) {
                q_mask64[qi] = sm[(size_t)qi * p->sparse_mask_stride];
            }
        } else if (p->sparse_qmask64 != NULL) {
            /* D3 (TileWeave Br<=64): exact 64-bit per-cell query mask -> per-query 64-cell mask! */
            const uint64_t *qm64 = p->sparse_qmask64 + kv0;
            for (uint32_t qi = 0u; qi < q_cnt; qi++) {
                uint64_t m64 = 0ULL;
                const uint64_t bit = 1ULL << (t0 + qi);
                for (uint32_t j = 0u; j < kv_cnt; j++) {
                    if (qm64[j] & bit) m64 |= (1ULL << j);
                }
                q_mask64[qi] = m64;
            }
        } else if (!p->is_sparse) {
            for (uint32_t qi = 0u; qi < q_cnt; qi++) {
                uint32_t q_pos = pos0 + qi;
                if (kv0 > q_pos) {
                    q_mask64[qi] = 0ULL;
                } else {
                    uint32_t clim = (q_pos - kv0) + 1u;
                    uint32_t vc   = (clim < kv_cnt) ? clim : kv_cnt;
                    q_mask64[qi]  = (vc >= 64u) ? ~0ULL : ((1ULL << vc) - 1ULL);
                }
            }
        } else {
            const uint8_t *qm = p->sparse_qmask + kv0;
            for (uint32_t qi = 0u; qi < q_cnt; qi++) {
                uint64_t m64 = 0ULL;
                const uint8_t bit = (uint8_t)(1u << qi);
                for (uint32_t j = 0u; j < kv_cnt; j++) {
                    if (qm[j] & bit) m64 |= (1ULL << j);
                }
                q_mask64[qi] = m64;
            }
        }
        for (uint32_t qi = q_cnt; qi < 8u; qi++) q_mask64[qi] = 0ULL;

#ifdef __hexagon__
        q4_qsa_sm4_arg_t sma;
        sma.s_out    = s_out;
        sma.p_crot   = p->p_crot_vtcm + (size_t)ti * 8192u;
        sma.sc_w0    = sc_w0;
        sma.sx_q     = p->use_k256 ? (p->sx_q + gr0) : (p->sx_q + (size_t)gr0 * 4u);
        sma.m_state  = p->m_state + gr0;
        sma.l_state  = p->l_state + gr0;
        sma.alpha    = p->alpha + gr0;
        sma.beta     = p->beta + gr0;
        sma.q_mask64 = q_mask64;
        sma.n_quads  = (n_rows > 32u) ? 16u : 8u;
        sma.qv       = n_rows;
        /* K3 (MobiInfer#522): Direct interleaved S->P + paired vlut16 exp2_f16_le0_x2! */
        if (p->use_k256) {
            qsa_hvx_sm4_packp_vlut16_k256(&sma);
        } else {
            qsa_hvx_sm4_packp_vlut16_g64(&sma);
        }
#else
        /* 1. Exact 16-bit U8xS8 epilogue -> L1D scores[n_rows][64] */
        const uint16_t *su = (const uint16_t *)s_out;
        if (p->use_k256) {
            for (uint32_t r = 0u; r < n_rows; r++) {
                const float sxr = p->sx_q[gr0 + r];
                for (uint32_t c = 0u; c < 64u; c++) {
                    int32_t v = (int32_t)su[(size_t)r * 64u + c] - 32768;
                    scores[r][c] = (float)v * (sc_w0[c] * sxr);
                }
            }
        } else {
            for (uint32_t r = 0u; r < n_rows; r++) {
                const float *sxr = p->sx_q + (size_t)(gr0 + r) * 4u;
                for (uint32_t c = 0u; c < 64u; c++) {
                    float acc = 0.0f;
                    for (uint32_t g = 0u; g < 4u; g++) {
                        int32_t v = (int32_t)su[(size_t)g * 4096u + (size_t)r * 64u + c] - 32768;
                        acc += (float)v * (sc_w0[(size_t)g * 64u + c] * sxr[g]);
                    }
                    scores[r][c] = acc;
                }
            }
        }

        /* 2. Mask invalid entries via unified q_mask64[qi], find per-row m_blk, compute exp(diff). */
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint32_t qi = r >> 3;
            const uint64_t m64 = q_mask64[qi];
            if (m64 == 0ULL) {
                m_blk_arr[r] = -FLT_MAX;
                diff_arr[r]  = 0.0f;
                p->alpha[gr0 + r] = 1.0f;
                p->beta[gr0 + r]  = 0.0f;
                memset(p_f16[r], 0, 64u * sizeof(uint16_t));
                continue;
            }
            if (m64 != ~0ULL) {
                for (uint32_t j = 0u; j < 64u; j++) {
                    if (((m64 >> j) & 1ULL) == 0ULL) scores[r][j] = -1e30f;
                }
            }
            float mb = scores[r][0];
            for (uint32_t j = 1u; j < 64u; j++) if (scores[r][j] > mb) mb = scores[r][j];
            m_blk_arr[r] = mb;
            float mo = p->m_state[gr0 + r];
            float df;
            if (mb > mo) {
                df = (mo > -1e29f) ? (mo - mb) : -100.0f;
            } else {
                df = mb - mo;
            }
            diff_arr[r] = (df < -100.0f) ? -100.0f : df;
        }
        for (uint32_t r = n_rows; r < 64u; r++) diff_arr[r] = 0.0f;

        for (uint32_t r = 0u; r < n_rows; r++) {
            exp_arr[r] = (diff_arr[r] <= -87.33f) ? 0.0f : expf(diff_arr[r]);
        }

        /* 3. Finish online softmax rows + convert P_local -> FP16 */
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint32_t qi = r >> 3;
            const uint64_t m64 = q_mask64[qi];
            if (m64 == 0ULL) continue;
            const uint32_t gr = gr0 + r;
            float mb = m_blk_arr[r];
            float mo = p->m_state[gr];
            float mn, a, b;
            if (mb > mo) {
                mn = mb;
                a  = (mo > -1e29f) ? exp_arr[r] : 0.0f;
                b  = 1.0f;
            } else {
                mn = mo;
                a  = 1.0f;
                b  = exp_arr[r];
            }
            for (uint32_t j = 0u; j < 64u; j++) {
                float d = scores[r][j] - mb;
                p_f32_row[j] = (d <= -87.33f) ? 0.0f : expf(d);
            }
            if (m64 != ~0ULL) {
                for (uint32_t j = 0u; j < 64u; j++) {
                    if (((m64 >> j) & 1ULL) == 0ULL) p_f32_row[j] = 0.0f;
                }
            }
            float l_blk = 0.0f;
            for (uint32_t j = 0u; j < 64u; j++) {
                l_blk += p_f32_row[j];
                p_f16[r][j] = q4_f32_to_f16_bits(p_f32_row[j]);
            }
            p->m_state[gr] = mn;
            p->l_state[gr] = p->l_state[gr] * a + b * l_blk;
            p->alpha[gr]   = a;
            p->beta[gr]    = b;
        }

        const uint32_t pad_end = (n_rows > 32u) ? 64u : 32u;
        for (uint32_t r = n_rows; r < pad_end; r++) {
            memset(p_f16[r], 0, 64u * sizeof(uint16_t));
        }
        memcpy(p->p_crot_vtcm + (size_t)ti * 8192u, &p_f16[0][0], (size_t)pad_end * 64u * sizeof(uint16_t));
#endif
    }
}

/* 8T parallel direct-VTCM O unpack + online rescale/accumulate into gated_all (overlaps HMX_QK(kt+1)!).
 * Wave 3B (Q3) + Wave 3D (W3D-2a): Supports split-tile parity (Half A / Half B)! */
static void qsa_hmx_o_acc_slice_p(qsa_hmx_pipe_t *p, uint32_t step, uint32_t slot,
                                  int parity, uint32_t wid, uint32_t nw) {
    const uint32_t kt = qsa_bs2_phys_kt(p, step);
    uint16_t *o_f16 = (uint16_t *)(p->ctx->worker_dq + (size_t)wid * 12288u); /* [32][256] = 16 KiB */
    const int o_aligned = (((uintptr_t)p->o_acc_buf & 127u) == 0u) ? 1 : 0;
    const uint32_t n_iter = (parity < 0) ? p->n_tiles_tot
                          : ((parity == 0) ? (((p->n_qt + 1u) >> 1) * 2u)
                                           : ((p->n_qt >> 1) * 2u));
    for (uint32_t idx = wid; idx < n_iter; idx += nw) {
        const uint32_t ti = (parity < 0) ? idx
                          : ((idx & ~1u) * 2u + ((uint32_t)parity << 1) + (idx & 1u));
        if (!qsa_bs2_tile_active(p, ti, step)) continue;
        const uint32_t kh     = ti & 1u;
        const uint32_t qt     = ti >> 1;
        const uint32_t t0     = qt * 8u;
        const uint32_t q_cnt  = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
        const uint32_t n_rows = q_cnt * 8u;
        const uint32_t gr0    = ti * 64u;
        const float    sc_v   = p->kv_prepacked_sc_v
                              ? p->kv_prepacked_sc_v[(size_t)kt * 2u + kh]
                              : p->sc_v[slot][kh];
        const uint32_t n_h    = (n_rows > 32u) ? 2u : 1u;

        for (uint32_t half = 0u; half < n_h; half++) {
            const uint32_t r_base = half * 32u;
            const uint32_t r_cnt  = (n_rows - r_base > 32u) ? 32u : (n_rows - r_base);
            const uint8_t *o_out  = p->o_out_vtcm + (size_t)ti * 32768u + (size_t)half * 16384u;
#ifdef __hexagon__
            if (o_aligned) {
                q4_hvx_qsa_oacc_slice_v81(
                    o_out,
                    p->o_acc_buf + (size_t)(t0 + half * 4u) * 4096u + (size_t)(kh * 8u) * 256u,
                    p->alpha + gr0 + r_base,
                    p->beta  + gr0 + r_base,
                    r_cnt >> 1,
                    sc_v);
                continue;
            }
            for (uint32_t c = 0u; c < 4u; c++) {
                q4_hmx_unpack_out_32x64_hf_v81(o_out + (size_t)c * 4096u,
                                               o_f16 + (size_t)c * 64u, 256u);
            }
#else
            (void)o_aligned;
            memcpy(o_f16, o_out, 32u * 256u * sizeof(uint16_t));
#endif
            for (uint32_t lr = 0u; lr < r_cnt; lr++) {
                const uint32_t r  = r_base + lr;
                const uint32_t gr = gr0 + r;
                const float a = p->alpha[gr];
                const float b = p->beta[gr];
                if (a == 1.0f && b == 0.0f) continue;
                const uint32_t t  = t0 + (r >> 3);
                const uint32_t h  = kh * 8u + (r & 7u);
                float *o_row = p->o_acc_buf + (size_t)t * 4096u + (size_t)h * 256u;
                if (a == 0.0f) {
                    memset(o_row, 0, 256u * sizeof(float));
                } else if (a != 1.0f) {
#ifdef __hexagon__
                    q4_hvx_vec_scale_f32_v81(o_row, a, 256u);
#else
                    for (uint32_t d = 0u; d < 256u; d++) o_row[d] *= a;
#endif
                }
                if (b != 0.0f) {
                    const float rs = b * sc_v;
#ifdef __hexagon__
                    q4_hvx_f16_to_f32_scale_acc_256_v81(o_row, o_f16 + (size_t)lr * 256u, rs);
#else
                    const uint16_t *orow = o_f16 + (size_t)lr * 256u;
                    for (uint32_t d = 0u; d < 256u; d++) {
                        o_row[d] += q4_f16_to_f32_bits(orow[d]) * rs;
                    }
#endif
                }
            }
        }
    }
}

/* 8T parallel final 1/l normalization + in-place sigmoid output gate! */
static void qsa_hmx_norm_gate_slice(qsa_hmx_pipe_t *p, uint32_t wid, uint32_t nw) {
    for (uint32_t ti = wid; ti < p->n_tiles_tot; ti += nw) {
        const uint32_t kh     = ti & 1u;
        const uint32_t qt     = ti >> 1;
        const uint32_t t0     = qt * 8u;
        const uint32_t q_cnt  = (t0 + 8u <= p->batch_k) ? 8u : (p->batch_k - t0);
        const uint32_t n_rows = q_cnt * 8u;
        const uint32_t gr0    = ti * 64u;
        for (uint32_t r = 0u; r < n_rows; r++) {
            const uint32_t t  = t0 + (r >> 3);
            const uint32_t h  = kh * 8u + (r & 7u);
            const float *acc = p->o_acc_buf + (size_t)t * 4096u + (size_t)h * 256u;
            float       *dst = p->gated_all + (size_t)t * 4096u + (size_t)h * 256u;
            float ls   = p->l_state[gr0 + r];
            float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else if (p->gate_f16 != NULL) {
                const uint16_t *gh16 = p->gate_f16 + (size_t)t * 4096u + (size_t)h * 256u;
#ifdef __hexagon__
                q4_hvx_qsa_gated_out_f16g_v81(dst, acc, gh16, inv_l, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) {
                    dst[d] = (acc[d] * inv_l) * qsa_sigmoid(q4_f16_to_f32_bits(gh16[d]));
                }
#endif
            } else {
                const float *gh = p->q_full + (size_t)t * 8192u + (size_t)h * 512u + 256u;
                qsa_apply_gate_256(dst, acc, gh, inv_l);
            }
        }
    }
}

/* Wave 3B (Q2) / Wave 3D (W3D-2a): Copy pre-packed KV tile into VTCM kv_bank[slot] (8T HVX fallback). */
static inline void qsa_hmx_kv_copy_prepacked_hvx(qsa_hmx_pipe_t *p, uint32_t kt, uint32_t slot,
                                                 uint32_t wid, uint32_t nw) {
    const uint32_t total_vecs = p->kv_tile_bytes >> 7;
    const uint32_t v0 = (total_vecs * wid) / nw;
    const uint32_t v1 = (total_vecs * (wid + 1u)) / nw;
    if (v1 <= v0) return;
    const uint8_t *src = p->kv_prepacked + (size_t)kt * p->kv_tile_bytes + (size_t)v0 * 128u;
    uint8_t       *dst = p->kv_bank_base[slot] + (size_t)v0 * 128u;
#ifdef __hexagon__
    q4_hvx_memcpy_128b_v81(dst, src, v1 - v0);
#else
    memcpy(dst, src, (size_t)(v1 - v0) * 128u);
#endif
}

static void qsa_hmx_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_hmx_pipe_t *p = (qsa_hmx_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    /* Prologue: 8T Q prep (overlapped with step=0 uDMA if pre-packed!) -> KV prep(phys0, slot=0) */
    if (p->kv_prepacked != NULL && p->n_kv > 0u) {
        const uint32_t phys0 = qsa_bs2_phys_kt(p, 0u);
#ifdef __hexagon__
        int dma0_ok = 0;
        if (p->use_udma_kv && wid == 0u) {
            dma0_ok = (q4_dma_copy_async_1d(p->dma, 0u, p->kv_bank_base[0],
                                            p->kv_prepacked + (size_t)phys0 * p->kv_tile_bytes,
                                            p->kv_tile_bytes, 0) == Q4_OK);
        }
#endif
        qsa_hmx_q_prep_slice(p, wid, nw);
#ifdef __hexagon__
        if (p->use_udma_kv) {
            if (wid == 0u) {
                if (dma0_ok) {
                    (void)q4_dma_wait_all(p->dma);
                } else {
                    q4_hvx_memcpy_128b_v81(p->kv_bank_base[0],
                                           p->kv_prepacked + (size_t)phys0 * p->kv_tile_bytes,
                                           p->kv_tile_bytes >> 7);
                }
            }
        } else {
            qsa_hmx_kv_copy_prepacked_hvx(p, phys0, 0u, wid, nw);
        }
#else
        qsa_hmx_kv_copy_prepacked_hvx(p, phys0, 0u, wid, nw);
#endif
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    } else {
        qsa_hmx_q_prep_slice(p, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (p->n_kv == 0u) {
            qsa_hmx_norm_gate_slice(p, wid, nw);
            return;
        }
        const uint32_t phys0 = qsa_bs2_phys_kt(p, 0u);
        if (qsa_hmx_kv_prep_slice(p, phys0, 0u, wid, nw, n_other, &seq) != Q4_OK) return;
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    const int use_split = (p->use_k256 && p->kv_prepacked != NULL && p->n_qt >= 2u) ? 1 : 0;
    if (use_split) {
        /* Wave 3D (W3D-2a): Interleaved Split-Tile HMX||HVX Overlap (0 serial HVX phases!):
         *   Step 1: HMX_QK(kt, A) || HVX_O_ACC(kt-1, B)
         *   Step 2: HMX_QK(kt, B) || HVX_SM4(kt, A)
         *   Step 3: HMX_PV(kt, A) || HVX_SM4(kt, B)
         *   Step 4: HMX_PV(kt, B) || HVX_O_ACC(kt, A) || uDMA(kt+1 -> nxt) */
        for (uint32_t kt = 0u; kt < p->n_kv; kt++) {
            const uint32_t cur = kt & 1u;
            const uint32_t nxt = cur ^ 1u;
            int sub_rc = Q4_OK;

            /* Step 1: HMX_QK(A) || HVX_O_ACC(kt-1, B) */
            if (wid == 0u) {
                p->qk_arg.p = p; p->qk_arg.kt = kt; p->qk_arg.slot = cur; p->qk_arg.parity = 0;
#ifdef __hexagon__
                sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_qk_cb, &p->qk_arg);
#else
                qsa_hmx_qk_cb(&p->qk_arg);
#endif
            }
            if (kt > 0u) {
                qsa_hmx_o_acc_slice_p(p, kt - 1u, nxt, 1, wid, nw);
            }
            if (wid == 0u) {
#ifdef __hexagon__
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#else
                (void)sub_rc;
#endif
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* Step 2: HMX_QK(B) || HVX_SM4(A) */
            sub_rc = Q4_OK;
            if (wid == 0u) {
                p->qk_arg.p = p; p->qk_arg.kt = kt; p->qk_arg.slot = cur; p->qk_arg.parity = 1;
#ifdef __hexagon__
                sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_qk_cb, &p->qk_arg);
#else
                qsa_hmx_qk_cb(&p->qk_arg);
#endif
            }
            qsa_hmx_qk_epi_sm_pack_slice_p(p, kt, cur, 0, wid, nw);
            if (wid == 0u) {
#ifdef __hexagon__
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#else
                (void)sub_rc;
#endif
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* Step 3: HMX_PV(A) || HVX_SM4(B) */
            sub_rc = Q4_OK;
            if (wid == 0u) {
                p->pv_arg.p = p; p->pv_arg.kt = kt; p->pv_arg.slot = cur; p->pv_arg.parity = 0;
#ifdef __hexagon__
                sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_pv_cb, &p->pv_arg);
#else
                qsa_hmx_pv_cb(&p->pv_arg);
#endif
            }
            qsa_hmx_qk_epi_sm_pack_slice_p(p, kt, cur, 1, wid, nw);
            if (wid == 0u) {
#ifdef __hexagon__
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#else
                (void)sub_rc;
#endif
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* Step 4: HMX_PV(B) || HVX_O_ACC(A) || uDMA(phys(kt+1) -> nxt) */
#ifdef __hexagon__
            sub_rc = Q4_OK;
            int dma_nxt_ok = 0;
#endif
            const uint32_t phys_nxt = (kt + 1u < p->n_kv) ? qsa_bs2_phys_kt(p, kt + 1u) : 0u;
            if (wid == 0u) {
                p->pv_arg.p = p; p->pv_arg.kt = kt; p->pv_arg.slot = cur; p->pv_arg.parity = 1;
#ifdef __hexagon__
                sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_pv_cb, &p->pv_arg);
                if (p->use_udma_kv && (kt + 1u < p->n_kv)) {
                    dma_nxt_ok = (q4_dma_copy_async_1d(
                        p->dma, nxt, p->kv_bank_base[nxt],
                        p->kv_prepacked + (size_t)phys_nxt * p->kv_tile_bytes,
                        p->kv_tile_bytes, 0) == Q4_OK);
                }
#else
                qsa_hmx_pv_cb(&p->pv_arg);
#endif
            }
            qsa_hmx_o_acc_slice_p(p, kt, cur, 0, wid, nw);
            if (kt + 1u < p->n_kv) {
#ifdef __hexagon__
                if (!p->use_udma_kv) {
                    qsa_hmx_kv_copy_prepacked_hvx(p, phys_nxt, nxt, wid, nw);
                } else if (wid == 0u && !dma_nxt_ok) {
                    q4_hvx_memcpy_128b_v81(
                        p->kv_bank_base[nxt],
                        p->kv_prepacked + (size_t)phys_nxt * p->kv_tile_bytes,
                        p->kv_tile_bytes >> 7);
                }
#else
                qsa_hmx_kv_copy_prepacked_hvx(p, phys_nxt, nxt, wid, nw);
#endif
            }
            if (wid == 0u) {
#ifdef __hexagon__
                int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
                if (dma_nxt_ok) (void)q4_dma_wait_all(p->dma);
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#endif
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        }
        /* Epilogue: drain final O_ACC(n_kv - 1, B) -> barrier -> 8T norm + gate! */
        qsa_hmx_o_acc_slice_p(p, p->n_kv - 1u, (p->n_kv - 1u) & 1u, 1, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        qsa_hmx_norm_gate_slice(p, wid, nw);
        return;
    }

    for (uint32_t kt = 0u; kt < p->n_kv; kt++) {
        const uint32_t cur  = kt & 1u;
        const uint32_t nxt  = cur ^ 1u;
        int sub_rc = Q4_OK;

        /* Phase 1: HMX_QK(kt, cur) [Thread 9] || HVX_O_ACC(kt-1, prev=nxt) [all 8 HVX workers] */
        if (wid == 0u) {
            p->qk_arg.p    = p;
            p->qk_arg.kt   = kt;
            p->qk_arg.slot = cur;
            p->qk_arg.parity = -1;
#ifdef __hexagon__
            sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_qk_cb, &p->qk_arg);
#else
            qsa_hmx_qk_cb(&p->qk_arg);
#endif
        }
        if (kt > 0u) {
            qsa_hmx_o_acc_slice_p(p, kt - 1u, nxt, -1, wid, nw);
        }
        if (wid == 0u) {
#ifdef __hexagon__
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#else
            (void)sub_rc;
#endif
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

        /* Phase 2: HVX_QK_EPI + Vectorized Online Softmax + P_PACK(kt, cur) [all 8 HVX workers] */
        qsa_hmx_qk_epi_sm_pack_slice_p(p, kt, cur, -1, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

        /* Phase 3: HMX_PV(kt, cur) [Thread 9] || uDMA/HVX KV load or live KV prep(phys(kt+1), nxt) */
#ifdef __hexagon__
        sub_rc = Q4_OK;
        int dma_nxt_ok = 0;
#endif
        const uint32_t phys_nxt = (kt + 1u < p->n_kv) ? qsa_bs2_phys_kt(p, kt + 1u) : 0u;
        if (wid == 0u) {
            p->pv_arg.p    = p;
            p->pv_arg.kt   = kt;
            p->pv_arg.slot = cur;
            p->pv_arg.parity = -1;
#ifdef __hexagon__
            sub_rc = q4_session_hmx_submit(p->ctx->sess, qsa_hmx_pv_cb, &p->pv_arg);
            if (p->kv_prepacked != NULL && p->use_udma_kv && (kt + 1u < p->n_kv)) {
                dma_nxt_ok = (q4_dma_copy_async_1d(
                    p->dma, nxt, p->kv_bank_base[nxt],
                    p->kv_prepacked + (size_t)phys_nxt * p->kv_tile_bytes,
                    p->kv_tile_bytes, 0) == Q4_OK);
            }
#else
            qsa_hmx_pv_cb(&p->pv_arg);
#endif
        }
        if (kt + 1u < p->n_kv) {
            if (p->kv_prepacked != NULL) {
#ifdef __hexagon__
                if (!p->use_udma_kv) {
                    qsa_hmx_kv_copy_prepacked_hvx(p, phys_nxt, nxt, wid, nw);
                } else if (wid == 0u && !dma_nxt_ok) {
                    q4_hvx_memcpy_128b_v81(
                        p->kv_bank_base[nxt],
                        p->kv_prepacked + (size_t)phys_nxt * p->kv_tile_bytes,
                        p->kv_tile_bytes >> 7);
                }
#else
                qsa_hmx_kv_copy_prepacked_hvx(p, phys_nxt, nxt, wid, nw);
#endif
            } else {
                if (qsa_hmx_kv_prep_slice(p, phys_nxt, nxt, wid, nw, n_other, &seq) != Q4_OK) {
                    if (wid == 0u) {
#ifdef __hexagon__
                        if (sub_rc == Q4_OK) (void)q4_session_hmx_wait(p->ctx->sess);
#endif
                    }
                    return;
                }
            }
        }
        if (wid == 0u) {
#ifdef __hexagon__
            int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
            if (dma_nxt_ok) (void)q4_dma_wait_all(p->dma);
            if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#endif
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
    }

    /* Epilogue: drain final O_ACC(n_kv - 1) -> barrier -> 8T norm + sigmoid gate! */
    qsa_hmx_o_acc_slice_p(p, p->n_kv - 1u, (p->n_kv - 1u) & 1u, -1, wid, nw);
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    qsa_hmx_norm_gate_slice(p, wid, nw);
}

static void qsa_hmx_init_pipe_ddr(qsa_hmx_pipe_t *p, qsa_u8_ws_t *ws) {
    uint8_t *ddr    = (uint8_t *)ws->w; /* 622,592 B (608 KiB), 128B aligned */
    p->v_f32_tile   = (float    *)(ddr +      0u); /* 128 KiB */
    p->q_u8_tmp     = (uint8_t  *)(ddr +      0u); /* 128 KiB (disjoint in time: q_prep only!) */
    p->v_f16_tile   = (uint16_t *)(ddr + 131072u); /*  64 KiB */
    p->sx_q         = (float    *)(ddr + 196608u); /*  32 KiB */
    p->m_state      = (float    *)(ddr + 229376u); /*  16 KiB (up to 64 tiles = 4096 rows!) */
    p->l_state      = (float    *)(ddr + 245760u); /*  16 KiB */
    p->alpha        = (float    *)(ddr + 262144u); /*  16 KiB */
    p->beta         = (float    *)(ddr + 278528u); /*  16 KiB */
    p->sc_w_eff     = (float    *)(ddr + 294912u); /*   4 KiB */
    p->v_row_amax   = (float    *)(ddr + 299008u); /* 512 B   */
}

/* #894 / C5 / Wave 3B: 4 MiB VTCM TLB page-safe layout planner for QSA BS-S2 HMX FlashAttention
 * (guarantees 0 HMX buffers cross a 4 MiB VTCM TLB page boundary with >= 8 KiB tail guard!). */
static inline size_t qsa_hmx_vtcm_sec_off_ex(size_t off, size_t sec_bytes,
                                             size_t align, size_t tail_guard,
                                             uintptr_t base_va) {
    const uintptr_t page_sz = 4u * 1024u * 1024u;
    uintptr_t va = (base_va + off + (align - 1u)) & ~(align - 1u);
    const uintptr_t in_page = va & (page_sz - 1u);
    if (in_page + sec_bytes + tail_guard > page_sz) {
        va = (va + (page_sz - 1u)) & ~(page_sz - 1u);
    }
    return (size_t)(va - base_va);
}

typedef struct {
    size_t off_q_crot;
    size_t off_kv_bank[2];
    size_t off_s_out;
    size_t off_o_out;
    size_t off_p_crot;
    size_t off_o_acc;
    int    has_o_acc;
    int    valid;
} qsa_hmx_vtcm_layout_t;

static int qsa_hmx_plan_vtcm_ex(qsa_hmx_vtcm_layout_t *L, uintptr_t base_va,
                                size_t budget_bytes, uint32_t n_tiles_tot, int use_k256) {
    memset(L, 0, sizeof(*L));
    const uint32_t max_tiles = use_k256 ? 64u : 32u;
    if (n_tiles_tot == 0u || n_tiles_tot > max_tiles) return 0;
    const size_t q_bytes  = (size_t)n_tiles_tot * 16384u;
    const size_t kv_bytes = use_k256 ? QSA_HMX_KV_TILE_K256_BYTES : QSA_HMX_KV_TILE_BYTES;
    const size_t s_bytes  = (size_t)n_tiles_tot * (use_k256 ? 8192u : 32768u);
    const size_t o_bytes  = (size_t)n_tiles_tot * 32768u;
    const size_t p_bytes  = (size_t)n_tiles_tot * 8192u;
    const size_t guard_8k = 8192u;
    size_t off = 0u;
    off = qsa_hmx_vtcm_sec_off_ex(off, q_bytes, 4096u, guard_8k, base_va);
    L->off_q_crot = off; off += q_bytes;
    for (uint32_t s = 0u; s < 2u; ++s) {
        off = qsa_hmx_vtcm_sec_off_ex(off, kv_bytes, 4096u, guard_8k, base_va);
        L->off_kv_bank[s] = off; off += kv_bytes;
    }
    off = qsa_hmx_vtcm_sec_off_ex(off, s_bytes, 2048u, guard_8k, base_va);
    L->off_s_out = off; off += s_bytes;
    off = qsa_hmx_vtcm_sec_off_ex(off, o_bytes, 2048u, guard_8k, base_va);
    L->off_o_out = off; off += o_bytes;
    off = qsa_hmx_vtcm_sec_off_ex(off, p_bytes, 2048u, guard_8k, base_va);
    L->off_p_crot = off; off += p_bytes;
    if (off > budget_bytes) return 0;
    /* Wave 4C (W4C-Q2): Optional HVX-only VTCM FP32 O_acc [n_qt*8, 4096] (n_tiles_tot * 64 KiB).
     * Eliminates 11.5 GB DDR R/W across causal KV tiles with 0-ULP FP32 exactness! */
    const size_t oa_off   = (off + 127u) & ~(size_t)127u;
    const size_t oa_bytes = (size_t)n_tiles_tot * 65536u;
    if (oa_off + oa_bytes <= budget_bytes) {
        L->off_o_acc = oa_off;
        L->has_o_acc = 1;
    }
    L->valid = 1;
    return 1;
}

#ifndef __hexagon__
int q4_qsa_hmx_plan_vtcm_verify_ex(uintptr_t base_va, size_t budget_bytes,
                                   uint32_t n_tiles_tot, int use_k256) {
    qsa_hmx_vtcm_layout_t L;
    if (!qsa_hmx_plan_vtcm_ex(&L, base_va, budget_bytes, n_tiles_tot, use_k256) || !L.valid) return 0;
    const uintptr_t page_sz = 4u * 1024u * 1024u;
    const size_t kv_bytes   = use_k256 ? QSA_HMX_KV_TILE_K256_BYTES : QSA_HMX_KV_TILE_BYTES;
    const size_t s_bytes    = (size_t)n_tiles_tot * (use_k256 ? 8192u : 32768u);
    const size_t offs[6] = { L.off_q_crot, L.off_kv_bank[0], L.off_kv_bank[1],
                             L.off_s_out, L.off_o_out, L.off_p_crot };
    const size_t lens[6] = {
        (size_t)n_tiles_tot * 16384u, kv_bytes, kv_bytes,
        s_bytes, (size_t)n_tiles_tot * 32768u, (size_t)n_tiles_tot * 8192u
    };
    const size_t aligns[6] = { 4096u, 4096u, 4096u, 2048u, 2048u, 2048u };
    for (uint32_t i = 0u; i < 6u; ++i) {
        uintptr_t va = base_va + offs[i];
        if ((va & (aligns[i] - 1u)) != 0u) return 0;
        if (offs[i] + lens[i] > budget_bytes) return 0;
        if ((va & (page_sz - 1u)) + lens[i] + 8192u > page_sz) return 0;
        if (i + 1u < 6u && offs[i] + lens[i] > offs[i + 1u]) return 0;
    }
    if (L.has_o_acc) {
        const size_t oa_bytes = (size_t)n_tiles_tot * 65536u;
        if ((L.off_o_acc & 127u) != 0u) return 0;
        if (L.off_o_acc < offs[5] + lens[5]) return 0;
        if (L.off_o_acc + oa_bytes > budget_bytes) return 0;
    }
    return 1;
}

int q4_qsa_hmx_plan_vtcm_verify(uintptr_t base_va, size_t budget_bytes, uint32_t n_tiles_tot) {
    return q4_qsa_hmx_plan_vtcm_verify_ex(base_va, budget_bytes, n_tiles_tot, 0);
}
#endif

/* Wave 3B (Q2) + Wave 3D (W3D-2a): Zero-barrier 8T 1x KV croton pre-pack across ALL n_kv_tot tiles
 * into idle ctx->buf_qkvz. When use_k256=1, rescales K per-256 (0 KV cache ABI change!) for
 * single-drain K_acc=256 QK (100 KiB/tile, 4x smaller s_out & sc_w)! */
typedef struct {
    q4_engine_ctx_t           *ctx;
    qsa_u8_ws_t               *ws;
    const float               *v_center;
    const q4_kv_paging_desc_t *kvp;
    uint64_t                   kb;
    uint64_t                   vb;
    uint64_t                   sb;
    uint32_t                   kv_fmt;
    uint32_t                   stride_toks;
    uint32_t                   lidx;
    uint32_t                   n_kv_cells;
    uint32_t                   n_kv_tot;
    uint32_t                   scale_bits;
    float                      scale;
    int                        use_k256;
    uint8_t                   *dst_banks; /* [n_kv_tot * (100 or 104 KiB)] */
    float                     *dst_sc_w;  /* [n_kv_tot * (128 or 512)] f32 */
    float                     *dst_sc_v;  /* [n_kv_tot * 2] f32 */
} qsa_hmx_prepack_kv_job_t;

static void qsa_hmx_prepack_kv_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_hmx_prepack_kv_job_t *j = (const qsa_hmx_prepack_kv_job_t *)arg;
    float    *v_f32_kh = (float *)((uint8_t *)j->ws->w + (size_t)wid * 65536u); /* 64 KiB/worker */
    uint8_t  *wl1      = (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u); /* 48 KiB L1D */
    uint16_t *v_f16_kh = (uint16_t *)(wl1 +     0u); /* 32,768 B (Step 2 ONLY!) */
    int8_t   *k_sub    = (int8_t   *)(wl1 + 32768u); /*  2,048 B */
#ifdef __hexagon__
    int32_t  *sum_tmp  = (int32_t  *)(wl1 + 34816u); /*    128 B */
    uint32_t *l1_tmp   = (uint32_t *)(wl1 + 34944u); /*    128 B */
#endif
    uint32_t *h32_tmp  = (uint32_t *)(wl1 + 35072u); /*    128 B */
    /* Step 1 K_acc=256 L1D scratch (disjoint in time from v_f16_kh in Step 2!): */
    int8_t   *k_256    = (int8_t   *)(wl1 +     0u); /*  8,192 B [32][256] */
#ifdef __hexagon__
    int8_t   *w_blk    = (int8_t   *)(wl1 +  8192u); /*  4,096 B [2][32][64] */
    float    *sc_f32   = (float    *)(wl1 + 12288u); /*    128 B [32] */
    int16_t  *r_q15    = (int16_t  *)(wl1 + 12416u); /*    256 B [4][32] */
    float    *tmp_f    = (float    *)(wl1 + 12672u); /*    512 B [4][32] */
#endif
    uint32_t *sr_h32   = (uint32_t *)(wl1 + 13184u); /*    512 B [4][32] */
    const uint32_t tile_bytes = j->use_k256 ? QSA_HMX_KV_TILE_K256_BYTES : QSA_HMX_KV_TILE_BYTES;

    for (uint32_t kt = wid; kt < j->n_kv_tot; kt += nw) {
        const uint32_t kv0    = kt * 64u;
        const uint32_t kv_cnt = (kv0 + 64u <= j->n_kv_cells) ? 64u : (j->n_kv_cells - kv0);
        uint8_t *bank  = j->dst_banks + (size_t)kt * tile_bytes;
        float   *sc_w  = j->dst_sc_w  + (size_t)kt * (j->use_k256 ? 128u : 512u);
        float   *sc_v  = j->dst_sc_v  + (size_t)kt * 2u;

        int dense_contig = 0;
        const int8_t   *k_contig_base = NULL;
        const uint16_t *s_contig_base = NULL;
        if (kv_cnt == 64u) {
            uint32_t rp = j->kvp ? (kv0 % j->kvp->ring_cap_toks) : kv0;
            if (rp + 64u <= j->stride_toks) {
                uint64_t tok0 = (uint64_t)j->lidx * (uint64_t)j->stride_toks + (uint64_t)rp;
                const int8_t *kp = (const int8_t *)(uintptr_t)(j->kb + tok0 * 512ULL);
                const uintptr_t amask = j->use_k256 ? 127u : 63u;
                if (((uintptr_t)kp & amask) == 0u) {
                    dense_contig  = 1;
                    k_contig_base = kp;
                    s_contig_base = (const uint16_t *)(uintptr_t)(j->sb + tok0 * 32ULL);
                }
            }
        }

        /* 1. Pack K S8 crotons + hi/lo bias + sc_w_eff */
        if (j->use_k256) {
            for (uint32_t task = 0u; task < 4u; task++) {
                const uint32_t kh   = task >> 1;
                const uint32_t half = task & 1u;
                uint8_t  *dst_w  = bank + (size_t)kh * 16384u + (size_t)half * 8192u;
                uint32_t *dst_b  = (uint32_t *)(bank + 32768u + (size_t)kh * 1024u + (size_t)half * 512u);
                float    *dst_sc = sc_w + (size_t)kh * 64u + (size_t)half * 32u;

                if (dense_contig) {
                    const int8_t   *src_r0 = k_contig_base + (size_t)(half * 32u) * 512u + (size_t)kh * 256u;
                    const uint16_t *ss_r0  = s_contig_base + (size_t)(half * 32u) * 16u  + (size_t)kh * 4u;
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint16_t *ssc = ss_r0 + (size_t)c * 16u;
                        sr_h32[0u * 32u + c] = (uint32_t)ssc[0];
                        sr_h32[1u * 32u + c] = (uint32_t)ssc[1];
                        sr_h32[2u * 32u + c] = (uint32_t)ssc[2];
                        sr_h32[3u * 32u + c] = (uint32_t)ssc[3];
                    }
#ifdef __hexagon__
                    q4_hvx_sr_blk_ratios_q15_v81(sr_h32, 4u, j->scale_bits, sc_f32, r_q15, tmp_f);
                    memset(sum_tmp, 0, 128u);
                    memset(l1_tmp,  0, 128u);
                    for (uint32_t gl = 0u; gl < 4u; gl += 2u) {
                        q4_hvx_t32_q8_rescale_32x128_strided_v81(
                            src_r0 + (size_t)gl * 64u, 512u,
                            r_q15 + (size_t)gl * 32u, r_q15 + (size_t)(gl + 1u) * 32u,
                            w_blk, w_blk + 2048u);
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk,         dst_w + (size_t)gl * 2048u,        sum_tmp, l1_tmp);
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk + 2048u, dst_w + (size_t)(gl + 1u) * 2048u, sum_tmp, l1_tmp);
                    }
                    q4_hmx_fill_i8_bias_hilo_f32sc_v81(dst_b, sum_tmp, l1_tmp, dst_sc, sc_f32);
#else
                    qsa_bs2_host_pack_k32_k256_and_bias(src_r0, 512u, dst_w, dst_b, dst_sc, sr_h32, j->scale);
#endif
                } else {
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint32_t idx = half * 32u + c;
                        if (idx < kv_cnt) {
                            uint32_t rp = j->kvp ? ((kv0 + idx) % j->kvp->ring_cap_toks) : (kv0 + idx);
                            uint64_t tok_idx = (uint64_t)j->lidx * (uint64_t)j->stride_toks + (uint64_t)rp;
                            const int8_t   *ks = (const int8_t   *)(uintptr_t)(j->kb + tok_idx * 512ULL) + kh * 256u;
                            const uint16_t *ss = (const uint16_t *)(uintptr_t)(j->sb + tok_idx * 32ULL) + kh * 4u;
                            memcpy(k_256 + (size_t)c * 256u, ks, 256u);
                            sr_h32[0u * 32u + c] = (uint32_t)ss[0];
                            sr_h32[1u * 32u + c] = (uint32_t)ss[1];
                            sr_h32[2u * 32u + c] = (uint32_t)ss[2];
                            sr_h32[3u * 32u + c] = (uint32_t)ss[3];
                        } else {
                            memset(k_256 + (size_t)c * 256u, 0, 256u);
                            sr_h32[0u * 32u + c] = 0u;
                            sr_h32[1u * 32u + c] = 0u;
                            sr_h32[2u * 32u + c] = 0u;
                            sr_h32[3u * 32u + c] = 0u;
                        }
                    }
#ifdef __hexagon__
                    q4_hvx_sr_blk_ratios_q15_v81(sr_h32, 4u, j->scale_bits, sc_f32, r_q15, tmp_f);
                    memset(sum_tmp, 0, 128u);
                    memset(l1_tmp,  0, 128u);
                    for (uint32_t gl = 0u; gl < 4u; gl += 2u) {
                        q4_hvx_t32_q8_rescale_32x128_strided_v81(
                            k_256 + (size_t)gl * 64u, 256u,
                            r_q15 + (size_t)gl * 32u, r_q15 + (size_t)(gl + 1u) * 32u,
                            w_blk, w_blk + 2048u);
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk,         dst_w + (size_t)gl * 2048u,        sum_tmp, l1_tmp);
                        q4_hmx_pack_wgt_32x64_s8_acc_v81(w_blk + 2048u, dst_w + (size_t)(gl + 1u) * 2048u, sum_tmp, l1_tmp);
                    }
                    q4_hmx_fill_i8_bias_hilo_f32sc_v81(dst_b, sum_tmp, l1_tmp, dst_sc, sc_f32);
#else
                    qsa_bs2_host_pack_k32_k256_and_bias(k_256, 256u, dst_w, dst_b, dst_sc, sr_h32, j->scale);
#endif
                }
            }
        } else {
            for (uint32_t task = 0u; task < 16u; task++) {
                const uint32_t kh   = task >> 3;
                const uint32_t g    = (task >> 1) & 3u;
                const uint32_t half = task & 1u;
                uint8_t  *dst_w  = bank + (size_t)kh * 16384u + (size_t)g * 4096u + (size_t)half * 2048u;
                uint32_t *dst_b  = (uint32_t *)(bank + 32768u + (size_t)kh * 4096u + (size_t)g * 1024u + (size_t)half * 512u);
                float    *dst_sc = sc_w + ((size_t)kh * 4u + g) * 64u + (size_t)half * 32u;

                if (dense_contig) {
                    const int8_t   *src_r0 = k_contig_base + (size_t)(half * 32u) * 512u + (size_t)kh * 256u + (size_t)g * 64u;
                    const uint16_t *ss_r0  = s_contig_base + (size_t)(half * 32u) * 16u  + (size_t)kh * 4u + g;
                    for (uint32_t c = 0u; c < 32u; c++) h32_tmp[c] = (uint32_t)ss_r0[c * 16u];
#ifdef __hexagon__
                    q4_hmx_pack_wgt_32x64_s8_strided_v81(src_r0, 512u, dst_w, sum_tmp, l1_tmp);
                    q4_hmx_fill_i8_bias_hilo_v81(dst_b, sum_tmp, l1_tmp, dst_sc, h32_tmp, j->scale_bits);
#else
                    qsa_bs2_host_pack_k32_and_bias(src_r0, 512u, dst_w, dst_b, dst_sc, h32_tmp, j->scale);
#endif
                } else {
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint32_t idx = half * 32u + c;
                        if (idx < kv_cnt) {
                            uint32_t rp = j->kvp ? ((kv0 + idx) % j->kvp->ring_cap_toks) : (kv0 + idx);
                            uint64_t tok_idx = (uint64_t)j->lidx * (uint64_t)j->stride_toks + (uint64_t)rp;
                            const int8_t   *ks = (const int8_t   *)(uintptr_t)(j->kb + tok_idx * 512ULL) + kh * 256u + g * 64u;
                            const uint16_t *ss = (const uint16_t *)(uintptr_t)(j->sb + tok_idx * 32ULL);
                            memcpy(k_sub + (size_t)c * 64u, ks, 64u);
                            h32_tmp[c] = (uint32_t)ss[kh * 4u + g];
                        } else {
                            memset(k_sub + (size_t)c * 64u, 0, 64u);
                            h32_tmp[c] = 0u;
                        }
                    }
#ifdef __hexagon__
                    q4_hmx_pack_wgt_32x64_s8_v81(k_sub, dst_w, sum_tmp, l1_tmp);
                    q4_hmx_fill_i8_bias_hilo_v81(dst_b, sum_tmp, l1_tmp, dst_sc, h32_tmp, j->scale_bits);
#else
                    qsa_bs2_host_pack_k32_and_bias(k_sub, 64u, dst_w, dst_b, dst_sc, h32_tmp, j->scale);
#endif
                }
            }
        }

        /* 2. Per-KV-head V dequant -> tile FP16 scale -> V croton pack (+40K, +72K) */
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            float am = 0.0f;
            for (uint32_t idx = 0u; idx < kv_cnt; idx++) {
                uint32_t rp = j->kvp ? ((kv0 + idx) % j->kvp->ring_cap_toks) : (kv0 + idx);
                uint64_t tok_idx = (uint64_t)j->lidx * (uint64_t)j->stride_toks + (uint64_t)rp;
                float *v_dst = v_f32_kh + (size_t)idx * 256u;
                const uint16_t *ss = (const uint16_t *)(uintptr_t)(j->sb + tok_idx * 32ULL);
                if (j->kv_fmt == Q4_KV_FMT_K8V4_G64) {
                    const uint8_t *vs = (const uint8_t *)(uintptr_t)(j->vb + tok_idx * 256ULL) + kh * 128u;
                    const float   *vc = j->v_center ? (j->v_center + kh * 256u) : NULL;
                    float svh4[4];
                    for (uint32_t g = 0u; g < 4u; g++) svh4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
#ifdef __hexagon__
                    q4_hvx_dequant_v4_g64_256_v81(vs, svh4, vc, v_dst);
#else
                    for (uint32_t g = 0u; g < 4u; g++) {
                        for (uint32_t i = 0u; i < 32u; i++) {
                            uint8_t b = vs[g * 32u + i];
                            uint32_t i0 = g * 64u + 2u * i;
                            v_dst[i0]      = (float)(2 * (int32_t)(b & 0x0Fu) - 15) * svh4[g] + (vc ? vc[i0]      : 0.0f);
                            v_dst[i0 + 1u] = (float)(2 * (int32_t)(b >> 4)    - 15) * svh4[g] + (vc ? vc[i0 + 1u] : 0.0f);
                        }
                    }
#endif
                } else {
                    const int8_t *vs = (const int8_t *)(uintptr_t)(j->vb + tok_idx * 512ULL) + kh * 256u;
                    float sv4[4];
                    for (uint32_t g = 0u; g < 4u; g++) sv4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
#ifdef __hexagon__
                    q4_hvx_dequant_i8_g64_256_v81(vs, sv4, v_dst);
#else
                    for (uint32_t g = 0u; g < 4u; g++) {
                        for (uint32_t i = 0u; i < 64u; i++) v_dst[g * 64u + i] = (float)vs[g * 64u + i] * sv4[g];
                    }
#endif
                }
#ifdef __hexagon__
                float ra = q4_hvx_amax_f32_v81(v_dst, 256u);
#else
                float ra = 0.0f;
                for (uint32_t d = 0u; d < 256u; d++) {
                    float a = fabsf(v_dst[d]);
                    if (a > ra) ra = a;
                }
#endif
                if (ra > am) am = ra;
            }
            float sv_kh  = (am > 1e-12f) ? (am * 0.25f) : 1.0f;
            float inv_sv = (am > 1e-12f) ? (1.0f / sv_kh) : 0.0f;
            sc_v[kh] = sv_kh;
            for (uint32_t idx = 0u; idx < kv_cnt; idx++) {
                const float *src32 = v_f32_kh + (size_t)idx * 256u;
                uint16_t    *dst16 = v_f16_kh + (size_t)idx * 256u;
#ifdef __hexagon__
                q4_hvx_f32_to_f16_scale_256_v81(src32, dst16, inv_sv);
#else
                for (uint32_t d = 0u; d < 256u; d++) dst16[d] = q4_f32_to_f16_bits(src32[d] * inv_sv);
#endif
            }
            if (kv_cnt < 64u) {
                memset(v_f16_kh + (size_t)kv_cnt * 256u, 0, (size_t)(64u - kv_cnt) * 256u * sizeof(uint16_t));
            }
            uint8_t *v_crot_dst = bank + (j->use_k256 ? 36864u : 40960u) + (size_t)kh * 32768u;
#ifdef __hexagon__
            for (uint32_t c = 0u; c < 4u; c++) {
                q4_hmx_pack_col_Kx64_hf_v81(v_f16_kh + (size_t)c * 64u,
                                            v_crot_dst + (size_t)c * 8192u, 64u, 256u);
            }
#else
            memcpy(v_crot_dst, v_f16_kh, 64u * 256u * sizeof(uint16_t));
#endif
        }
#ifdef __hexagon__
        /* Clean L1D+L2 to DDR while keeping hot in L2 so uDMA (bypass_l2=0) is 100% coherent! */
        q4_dcache_clean(bank, tile_bytes);
#endif
    }
}

static __attribute__((noinline)) int qsa_hmx_prepack_kv_all(
    q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot,
    const float *v_center, uint32_t n_kv_cells, float scale,
    int use_k256, uint8_t *dst_banks, float *dst_sc_w, float *dst_sc_v) {
    if (!ctx || !ws || !ctx->state || !ctx->worker_dq || !dst_banks || !dst_sc_w || !dst_sc_v) {
        return Q4_ERR_INVALID_ARG;
    }
    const q4_state_desc_t *st = ctx->state;
    if (st->kv_format != Q4_KV_FMT_K8V4_G64 && st->kv_format != Q4_KV_FMT_INT8_SYM) {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb || !sb) return Q4_ERR_NOT_INIT;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const uint32_t n_kv_tot = (n_kv_cells + 63u) >> 6;
    if (n_kv_tot == 0u) return Q4_OK;

    qsa_hmx_prepack_kv_job_t pj;
    pj.ctx         = ctx;
    pj.ws          = ws;
    pj.v_center    = v_center;
    pj.kvp         = kvp;
    pj.kb          = kb;
    pj.vb          = vb;
    pj.sb          = sb;
    pj.kv_fmt      = st->kv_format;
    pj.stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    pj.lidx        = lidx;
    pj.n_kv_cells  = n_kv_cells;
    pj.n_kv_tot    = n_kv_tot;
    pj.scale_bits  = qsa_bs2_f32_bits(scale);
    pj.scale       = scale;
    pj.use_k256    = use_k256;
    pj.dst_banks   = dst_banks;
    pj.dst_sc_w    = dst_sc_w;
    pj.dst_sc_v    = dst_sc_v;
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    if (nw > 1u && nw <= 9u && n_kv_tot > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_hmx_prepack_kv_worker, &pj);
    } else {
        qsa_hmx_prepack_kv_worker(&pj, 0u, 1u);
    }
    return Q4_OK;
}

#ifdef __hexagon__
typedef struct {
    const void *act;
    const void *wgt;
    void       *out;
    const void *bias;
} qsa_hmx_st_arg_t;

static void qsa_hmx_st_u8_cb(void *arg) {
    const qsa_hmx_st_arg_t *a = (const qsa_hmx_st_arg_t *)arg;
    q4_hmx_gemm_64x64_g64_u8s8_dual_v81(a->act, a->wgt, a->out, a->bias, 1u);
}

static void qsa_hmx_st_hf_cb(void *arg) {
    const qsa_hmx_st_arg_t *a = (const qsa_hmx_st_arg_t *)arg;
    q4_hmx_gemm_grid_hf_v81(a->act, a->wgt, a->out, a->bias,
                            1u | (1u << 8) | (2u << 16), 1u | (1u << 8));
}

/* One-time < 5 us live-silicon self-test verifying BOTH 64-row U8xS8 dual-drain
 * AND grid FP16 HMX via Thread 9 inside 4 MiB TLB-safe VTCM before enabling BS-S2! */
static __attribute__((noinline)) int qsa_hmx_selftest_vtcm(q4_engine_ctx_t *ctx,
                                                           q4_vtcm_arena_t *vtcm,
                                                           qsa_u8_ws_t *ws) {
    qsa_hmx_vtcm_layout_t sl;
    if (!vtcm->overlay_base ||
        !qsa_hmx_plan_vtcm_ex(&sl, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes, 1u, 0)) {
        return Q4_ERR_HMX_LOCK;
    }
    uint8_t *v_act  = vtcm->overlay_base + sl.off_q_crot;
    uint8_t *v_kv   = vtcm->overlay_base + sl.off_kv_bank[0];
    uint8_t *v_s    = vtcm->overlay_base + sl.off_s_out;
    uint8_t *v_o    = vtcm->overlay_base + sl.off_o_out;
    uint8_t *v_p    = vtcm->overlay_base + sl.off_p_crot;

    uint8_t *ddr = (uint8_t *)ws->w;
    uint8_t  *q_u8  = ddr;                       /* 64 x 128 = 8,192 B */
    int8_t   *k_s8  = (int8_t   *)(ddr + 8192u); /* 32 x 64 = 2,048 B */
    int32_t  *sum32 = (int32_t  *)(ddr + 10240u);
    uint32_t *l132  = (uint32_t *)(ddr + 10368u);
    uint32_t *h32   = (uint32_t *)(ddr + 10496u);
    float    *sc_w  = (float    *)(ddr + 10624u); /* 64 floats */
    float    *sx    = (float    *)(ddr + 10880u); /* 4 floats */
    float    *y_out = (float    *)(ddr + 11008u); /* 4 x 32 floats */

    /* Test 1: 64x64 U8 (q=130 => +2) x 64x32 S8 (w=+3) => dot = 64 * 2 * 3 = 384 */
    memset(q_u8, 130, 64u * 128u);
    memset(k_s8, 3,   32u * 64u);
    for (uint32_t c = 0u; c < 32u; c++) h32[c] = 0x3C00u; /* FP16 1.0 */
    for (uint32_t i = 0u; i < 4u; i++)  sx[i]  = 1.0f;
    q4_hmx_pack_act_64xK_u8_v81(q_u8, v_act, 128u);
    q4_hmx_pack_wgt_32x64_s8_v81(k_s8, v_kv, sum32, l132);
    q4_hmx_pack_wgt_32x64_s8_v81(k_s8, v_kv + 2048u, sum32, l132);
    q4_hmx_fill_i8_bias_hilo_v81((uint32_t *)(v_kv + 4096u),
                                 sum32, l132, sc_w, h32, 0x3F800000u);
    q4_hmx_fill_i8_bias_hilo_v81((uint32_t *)(v_kv + 4608u),
                                 sum32, l132, sc_w + 32u, h32, 0x3F800000u);

    qsa_hmx_st_arg_t a1 = { v_act, v_kv, v_s, v_kv + 4096u };
    if (q4_session_hmx_submit(ctx->sess, qsa_hmx_st_u8_cb, &a1) != Q4_OK) return Q4_ERR_HMX_LOCK;
    if (q4_session_hmx_wait(ctx->sess) != Q4_OK) return Q4_ERR_HMX_LOCK;

    const float *sx_p[4] = { sx, sx, sx, sx };
    float *y_p[4] = { y_out, y_out + 32u, y_out + 64u, y_out + 96u };
    q4_hmx_epi_u8s8_quad_half_f32_v81(v_s, sc_w, sx_p, y_p, 1u);
    if (fabsf(y_out[0] - 384.0f) > 1e-2f || fabsf(y_out[127] - 384.0f) > 1e-2f) {
        return Q4_ERR_HMX_LOCK;
    }

    /* Test 2: 32x64 FP16 (0.5f) x 64x64 FP16 (1.0f) via grid_hf => dot = 32.0f (0x5000) */
    uint16_t *p16 = (uint16_t *)(ddr + 16384u); /* 32 x 64 */
    uint16_t *v16 = (uint16_t *)(ddr + 20480u); /* 64 x 64 */
    uint16_t *o16 = (uint16_t *)(ddr + 28672u); /* 32 x 64 */
    for (uint32_t i = 0u; i < 32u * 64u; i++) p16[i] = 0x3800u; /* 0.5f */
    for (uint32_t i = 0u; i < 64u * 64u; i++) v16[i] = 0x3C00u; /* 1.0f */
    q4_hmx_pack_row_32xK_hf_v81(p16, v_p, 64u);
    q4_hmx_pack_col_Kx64_hf_v81(v16, v_kv, 64u, 64u);
    qsa_hmx_st_arg_t a2 = { v_p, v_kv, v_o, vtcm->hmx_bias_id };
    if (q4_session_hmx_submit(ctx->sess, qsa_hmx_st_hf_cb, &a2) != Q4_OK) return Q4_ERR_HMX_LOCK;
    if (q4_session_hmx_wait(ctx->sess) != Q4_OK) return Q4_ERR_HMX_LOCK;
    q4_hmx_unpack_out_32x64_hf_v81(v_o, o16, 64u);
    if (o16[0] != 0x5000u || o16[31u * 64u + 31u] != 0x5000u) {
        return Q4_ERR_HMX_LOCK;
    }
    return Q4_OK;
}

static int qsa_attn_hmx_run_core_sp(q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot,
                                    const float *q_heads, const float *q_full,
                                    const uint16_t *gate_f16,
                                    const float *v_center, float *gated_all,
                                    uint32_t pos_start, uint32_t batch_k, float scale,
                                    const uint32_t *sparse_pos, const uint8_t *sparse_qmask,
                                    uint32_t n_sparse_cells,
                                    const uint8_t *kv_prepacked,
                                    const float *kv_prepacked_sc_w,
                                    const float *kv_prepacked_sc_v,
                                    const qsa_sparse_slab_t *sp_slab,
                                    int use_k256, uint32_t step_flags) {
    const int k256_ok = (use_k256 && sparse_pos == NULL && kv_prepacked != NULL &&
                         kv_prepacked_sc_w != NULL && kv_prepacked_sc_v != NULL) ? 1 : 0;
    const uint32_t max_bk = k256_ok ? 256u : Q4_MAX_BATCH_K;
    if (!ctx || !ws || !ctx->state || !ctx->worker_dq || batch_k == 0u || batch_k > max_bk) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return Q4_ERR_HMX_LOCK;
    }
    if (ctx->host_kv_load_fn || ctx->loop_extra_pass || ctx->dma_busy_moe) {
        return Q4_ERR_HMX_LOCK;
    }
    if (ctx->hmx_qsa_verified < 0 || !q4_session_hmx_available(ctx->sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    const q4_state_desc_t *st = ctx->state;
    if (st->kv_format != Q4_KV_FMT_K8V4_G64 && st->kv_format != Q4_KV_FMT_INT8_SYM) {
        return Q4_ERR_HMX_LOCK;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->hmx_a2.ready || !vtcm->hmx_bias_id) {
        return Q4_ERR_HMX_LOCK;
    }

    q4_vtcm_preload_drain(ctx);
    if (ctx->hmx_qsa_verified == 0) {
        if (qsa_hmx_selftest_vtcm(ctx, vtcm, ws) == Q4_OK) {
            ctx->hmx_qsa_verified = 1;
        } else {
            ctx->hmx_qsa_verified = -1;
            return Q4_ERR_HMX_LOCK;
        }
    }

    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb || !sb) return Q4_ERR_NOT_INIT;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);

    qsa_hmx_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx                = ctx;
    pipe.q_heads            = q_heads;
    pipe.q_full             = q_full;
    pipe.gate_f16           = gate_f16;
    pipe.v_center           = v_center;
    pipe.gated_all          = gated_all;
    pipe.kb                 = kb;
    pipe.vb                 = vb;
    pipe.sb                 = sb;
    pipe.kvp                = kvp;
    pipe.kv_fmt             = st->kv_format;
    pipe.stride_toks        = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    pipe.lidx               = lidx;
    pipe.is_sparse          = (sparse_pos != NULL) ? 1 : 0;
    pipe.sparse_pos         = sparse_pos;
    pipe.sparse_qmask       = sparse_qmask;
    if (sp_slab != NULL && sp_slab->tw_qmask64 != NULL) {
        pipe.is_sparse           = 1;
        pipe.sparse_qmask64      = sp_slab->tw_qmask64;
        pipe.sparse_tw_qt_active = sp_slab->tw_qt_active;
        pipe.n_kv_cells          = n_sparse_cells;
        pipe.n_kv                = (n_sparse_cells + 63u) >> 6;
    } else if (sp_slab != NULL) {
        pipe.is_sparse          = 0;
        pipe.sparse_slab_mask   = sp_slab->slab_mask;
        pipe.sparse_qt_active   = sp_slab->qt_active;
        pipe.sparse_act_kts     = sp_slab->act_kts;
        pipe.sparse_mask_stride = sp_slab->mask_stride;
        pipe.n_kv_cells         = sp_slab->max_n_kv;
        pipe.n_kv               = sp_slab->n_act_kt;
    } else {
        pipe.n_kv_cells         = pipe.is_sparse ? n_sparse_cells : (pos_start + batch_k);
        pipe.n_kv               = (pipe.n_kv_cells + 63u) >> 6;
    }
    pipe.pos_start          = pos_start;
    pipe.batch_k            = batch_k;
    pipe.n_qt               = (batch_k + 7u) >> 3;
    pipe.n_tiles_tot        = 2u * pipe.n_qt;
    pipe.scale              = scale;
    pipe.scale_bits         = qsa_bs2_f32_bits(scale);
    pipe.use_nop            = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    pipe.use_k256           = k256_ok;
    pipe.kv_tile_bytes      = k256_ok ? QSA_HMX_KV_TILE_K256_BYTES : QSA_HMX_KV_TILE_BYTES;
    pipe.kv_prepacked       = (!pipe.is_sparse) ? kv_prepacked : NULL;
    pipe.kv_prepacked_sc_w  = (!pipe.is_sparse) ? kv_prepacked_sc_w : NULL;
    pipe.kv_prepacked_sc_v  = (!pipe.is_sparse) ? kv_prepacked_sc_v : NULL;
    pipe.dma                = q4_session_dma(ctx->sess);
    pipe.use_udma_kv        = (pipe.kv_prepacked != NULL && pipe.dma != NULL && pipe.dma->udma_enabled) ? 1 : 0;
    pipe.hmx_err            = Q4_OK;

    /* #894 / C5 / Wave 3D: 4 MiB VTCM TLB page-safe planner inside vtcm->overlay_base! */
    qsa_hmx_vtcm_layout_t vlay;
    if (!vtcm->overlay_base ||
        !qsa_hmx_plan_vtcm_ex(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes,
                              pipe.n_tiles_tot, k256_ok)) {
        return Q4_ERR_HMX_LOCK;
    }
    pipe.q_crot_u8    = vtcm->overlay_base + vlay.off_q_crot;
    for (uint32_t s = 0u; s < 2u; s++) {
        uint8_t *kvb = vtcm->overlay_base + vlay.off_kv_bank[s];
        pipe.kv_bank_base[s] = kvb;
        pipe.kv_k_wgt[s][0]  = kvb +   0u * 1024u;     /* 16 KiB */
        pipe.kv_k_wgt[s][1]  = kvb +  16u * 1024u;     /* 16 KiB */
        if (k256_ok) {
            pipe.kv_k_bias[s][0] = kvb + 32u * 1024u;  /*  1 KiB */
            pipe.kv_k_bias[s][1] = kvb + 33u * 1024u;  /*  1 KiB (+2 KiB pad -> 36K!) */
            pipe.kv_v_crot[s][0] = kvb + 36u * 1024u;  /* 32 KiB */
            pipe.kv_v_crot[s][1] = kvb + 68u * 1024u;  /* 32 KiB (100 KiB contiguous!) */
        } else {
            pipe.kv_k_bias[s][0] = kvb + 32u * 1024u;  /*  4 KiB */
            pipe.kv_k_bias[s][1] = kvb + 36u * 1024u;  /*  4 KiB */
            pipe.kv_v_crot[s][0] = kvb + 40u * 1024u;  /* 32 KiB */
            pipe.kv_v_crot[s][1] = kvb + 72u * 1024u;  /* 32 KiB (104 KiB contiguous!) */
        }
    }
    pipe.s_out_vtcm   = vtcm->overlay_base + vlay.off_s_out;
    pipe.o_out_vtcm   = vtcm->overlay_base + vlay.off_o_out;
    pipe.p_crot_vtcm  = vtcm->overlay_base + vlay.off_p_crot;
    pipe.o_acc_buf    = vlay.has_o_acc ? (float *)(vtcm->overlay_base + vlay.off_o_acc) : gated_all;
    pipe.bias_id      = vtcm->hmx_bias_id;

    qsa_hmx_init_pipe_ddr(&pipe, ws);
    q4_submk_barrier_init(&pipe.bar);
    q4_pool_dispatch(ctx->sess, qsa_hmx_pipe_worker, &pipe);
    int berr = __atomic_load_n(&pipe.bar.err_code, __ATOMIC_ACQUIRE);
    if (pipe.hmx_err != Q4_OK) return pipe.hmx_err;
    return berr;
}

static int qsa_attn_hmx_run_core(q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot,
                                 const float *q_heads, const float *q_full,
                                 const float *v_center, float *gated_all,
                                 uint32_t pos_start, uint32_t batch_k, float scale,
                                 const uint32_t *sparse_pos, const uint8_t *sparse_qmask,
                                 uint32_t n_sparse_cells, uint32_t step_flags) {
    return qsa_attn_hmx_run_core_sp(ctx, ws, slot, q_heads, q_full, NULL, v_center, gated_all,
                                    pos_start, batch_k, scale, sparse_pos, sparse_qmask,
                                    n_sparse_cells, NULL, NULL, NULL, NULL, 0, step_flags);
}
#else
static int qsa_attn_hmx_run_core_host_sp(q4_engine_ctx_t *ctx, uint32_t slot,
                                         const float *q_heads, const float *q_full,
                                         const uint16_t *gate_f16,
                                         const float *v_center, uint32_t pos_start,
                                         uint32_t batch_k, float scale,
                                         const uint32_t *sparse_cell_pos,
                                         const uint8_t  *sparse_cell_qmask,
                                         uint32_t n_sparse_cells,
                                         const uint8_t *kv_prepacked,
                                         const float *kv_prepacked_sc_w,
                                         const float *kv_prepacked_sc_v,
                                         const qsa_sparse_slab_t *sp_slab,
                                         int use_k256,
                                         float *gated_all_out) {
    const int k256_ok = (use_k256 && sparse_cell_pos == NULL && kv_prepacked != NULL &&
                         kv_prepacked_sc_w != NULL && kv_prepacked_sc_v != NULL) ? 1 : 0;
    const uint32_t max_bk = k256_ok ? 256u : Q4_MAX_BATCH_K;
    if (!ctx || !ctx->state || !ctx->worker_dq || !q_heads || (!q_full && !gate_f16) || !gated_all_out) {
        return Q4_ERR_INVALID_ARG;
    }
    if (batch_k == 0u || batch_k > max_bk) return Q4_ERR_INVALID_ARG;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    const q4_state_desc_t *st = ctx->state;
    if (st->kv_format != Q4_KV_FMT_K8V4_G64 && st->kv_format != Q4_KV_FMT_INT8_SYM) {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb || !sb) return Q4_ERR_NOT_INIT;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);

    const uint32_t n_qt = (batch_k + 7u) >> 3;
    const uint32_t n_tiles_tot = 2u * n_qt;
    const size_t q_b  = (size_t)n_tiles_tot * 16384u;
    const size_t kv_b = k256_ok ? QSA_HMX_KV_TILE_K256_BYTES : QSA_HMX_KV_TILE_BYTES;
    const size_t s_b  = (size_t)n_tiles_tot * (k256_ok ? 8192u : 32768u);
    const size_t o_b  = (size_t)n_tiles_tot * 32768u;
    const size_t p_b  = (size_t)n_tiles_tot * 8192u;
    uint8_t *vsim = (uint8_t *)qsa_alloc_128(q_b + 2u * kv_b + s_b + o_b + p_b + 16384u);
    if (!vsim) return Q4_ERR_INTERNAL;

    qsa_hmx_pipe_t pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.ctx                = ctx;
    pipe.q_heads            = q_heads;
    pipe.q_full             = q_full;
    pipe.gate_f16           = gate_f16;
    pipe.v_center           = v_center;
    pipe.gated_all          = gated_all_out;
    pipe.o_acc_buf          = gated_all_out;
    pipe.kb                 = kb;
    pipe.vb                 = vb;
    pipe.sb                 = sb;
    pipe.kvp                = kvp;
    pipe.kv_fmt             = st->kv_format;
    pipe.stride_toks        = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    pipe.lidx               = lidx;
    pipe.is_sparse          = (sparse_cell_pos != NULL) ? 1 : 0;
    pipe.sparse_pos         = sparse_cell_pos;
    pipe.sparse_qmask       = sparse_cell_qmask;
    if (sp_slab != NULL && sp_slab->tw_qmask64 != NULL) {
        pipe.is_sparse           = 1;
        pipe.sparse_qmask64      = sp_slab->tw_qmask64;
        pipe.sparse_tw_qt_active = sp_slab->tw_qt_active;
        pipe.n_kv_cells          = n_sparse_cells;
        pipe.n_kv                = (n_sparse_cells + 63u) >> 6;
    } else if (sp_slab != NULL) {
        pipe.is_sparse          = 0;
        pipe.sparse_slab_mask   = sp_slab->slab_mask;
        pipe.sparse_qt_active   = sp_slab->qt_active;
        pipe.sparse_act_kts     = sp_slab->act_kts;
        pipe.sparse_mask_stride = sp_slab->mask_stride;
        pipe.n_kv_cells         = sp_slab->max_n_kv;
        pipe.n_kv               = sp_slab->n_act_kt;
    } else {
        pipe.n_kv_cells         = pipe.is_sparse ? n_sparse_cells : (pos_start + batch_k);
        pipe.n_kv               = (pipe.n_kv_cells + 63u) >> 6;
    }
    pipe.pos_start          = pos_start;
    pipe.batch_k            = batch_k;
    pipe.n_qt               = n_qt;
    pipe.n_tiles_tot        = n_tiles_tot;
    pipe.scale              = scale;
    pipe.scale_bits         = qsa_bs2_f32_bits(scale);
    pipe.use_k256           = k256_ok;
    pipe.kv_tile_bytes      = (uint32_t)kv_b;
    pipe.kv_prepacked       = (!pipe.is_sparse) ? kv_prepacked : NULL;
    pipe.kv_prepacked_sc_w  = (!pipe.is_sparse) ? kv_prepacked_sc_w : NULL;
    pipe.kv_prepacked_sc_v  = (!pipe.is_sparse) ? kv_prepacked_sc_v : NULL;
    pipe.hmx_err            = Q4_OK;

    size_t voff = 0u;
    pipe.q_crot_u8 = vsim + voff; voff += q_b;
    for (uint32_t s = 0u; s < 2u; s++) {
        uint8_t *kvb = vsim + voff; voff += kv_b;
        pipe.kv_bank_base[s] = kvb;
        pipe.kv_k_wgt[s][0]  = kvb +  0u * 1024u;
        pipe.kv_k_wgt[s][1]  = kvb + 16u * 1024u;
        if (k256_ok) {
            pipe.kv_k_bias[s][0] = kvb + 32u * 1024u;
            pipe.kv_k_bias[s][1] = kvb + 33u * 1024u;
            pipe.kv_v_crot[s][0] = kvb + 36u * 1024u;
            pipe.kv_v_crot[s][1] = kvb + 68u * 1024u;
        } else {
            pipe.kv_k_bias[s][0] = kvb + 32u * 1024u;
            pipe.kv_k_bias[s][1] = kvb + 36u * 1024u;
            pipe.kv_v_crot[s][0] = kvb + 40u * 1024u;
            pipe.kv_v_crot[s][1] = kvb + 72u * 1024u;
        }
    }
    pipe.s_out_vtcm  = vsim + voff; voff += s_b;
    pipe.o_out_vtcm  = vsim + voff; voff += o_b;
    pipe.p_crot_vtcm = vsim + voff;
    pipe.bias_id     = NULL;

    qsa_hmx_init_pipe_ddr(&pipe, ws);
    q4_submk_barrier_init(&pipe.bar);
    q4_pool_dispatch(ctx->sess, qsa_hmx_pipe_worker, &pipe);
    int berr = __atomic_load_n(&pipe.bar.err_code, __ATOMIC_ACQUIRE);
    free(vsim);
    if (pipe.hmx_err != Q4_OK) return pipe.hmx_err;
    return berr;
}

static int qsa_attn_hmx_run_core_host_ex(q4_engine_ctx_t *ctx, uint32_t slot,
                                         const float *q_heads, const float *q_full,
                                         const uint16_t *gate_f16,
                                         const float *v_center, uint32_t pos_start,
                                         uint32_t batch_k, float scale,
                                         const uint32_t *sparse_cell_pos,
                                         const uint8_t  *sparse_cell_qmask,
                                         uint32_t n_sparse_cells,
                                         const uint8_t *kv_prepacked,
                                         const float *kv_prepacked_sc_w,
                                         const float *kv_prepacked_sc_v,
                                         int use_k256,
                                         float *gated_all_out) {
    return qsa_attn_hmx_run_core_host_sp(ctx, slot, q_heads, q_full, gate_f16, v_center, pos_start,
                                         batch_k, scale, sparse_cell_pos, sparse_cell_qmask,
                                         n_sparse_cells, kv_prepacked, kv_prepacked_sc_w,
                                         kv_prepacked_sc_v, NULL, use_k256, gated_all_out);
}

/* Host-ref verification hook exercising the exact 8T/6T/1T BS-S2 HMX pipeline! */
int q4_qsa_bs_s2_host_verify(q4_engine_ctx_t *ctx, uint32_t slot,
                             const float *q_heads, const float *q_full,
                             const float *v_center, uint32_t pos_start,
                             uint32_t batch_k, float scale,
                             const uint32_t *sparse_cell_pos,
                             const uint8_t  *sparse_cell_qmask,
                             uint32_t n_sparse_cells,
                             float *gated_all_out) {
    return qsa_attn_hmx_run_core_host_ex(ctx, slot, q_heads, q_full, NULL, v_center, pos_start,
                                         batch_k, scale, sparse_cell_pos, sparse_cell_qmask,
                                         n_sparse_cells, NULL, NULL, NULL, 0, gated_all_out);
}

/* Wave 3B (Q2): Host-ref verifier for 1x pre-packed KV croton HMX across multi-slab QSA! */
int q4_qsa_bs_s2_host_verify_prepacked(q4_engine_ctx_t *ctx, uint32_t slot,
                                       const float *q_heads, const float *q_full,
                                       const float *v_center, uint32_t pos_start,
                                       uint32_t s_tok, float scale,
                                       float *gated_all_out) {
    if (!ctx || !ctx->state || !ctx->worker_dq || !q_heads || !q_full || !gated_all_out || s_tok == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    const uint32_t max_n_kv = pos_start + s_tok;
    const uint32_t n_kv_tot = (max_n_kv + 63u) >> 6;
    const size_t banks_b = (size_t)n_kv_tot * QSA_HMX_KV_TILE_BYTES;
    const size_t scw_b   = ((size_t)n_kv_tot * 512u * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t scv_b   = ((size_t)n_kv_tot * 2u * sizeof(float) + 127u) & ~(size_t)127u;
    uint8_t *buf = (uint8_t *)qsa_alloc_128(banks_b + scw_b + scv_b);
    if (!buf) return Q4_ERR_INTERNAL;
    float *sc_w = (float *)(buf + banks_b);
    float *sc_v = (float *)(buf + banks_b + scw_b);
    int rc = qsa_hmx_prepack_kv_all(ctx, ws, slot, v_center, max_n_kv, scale, 0, buf, sc_w, sc_v);
    if (rc == Q4_OK) {
        const uint32_t slab_k = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                              ? ctx->max_batch_k : Q4_MAX_BATCH_K;
        for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
            const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
            rc = qsa_attn_hmx_run_core_host_ex(ctx, slot,
                                               q_heads + (size_t)t0 * 4096u,
                                               q_full  + (size_t)t0 * 8192u,
                                               NULL, v_center, pos_start + t0, bk, scale,
                                               NULL, NULL, 0u,
                                               buf, sc_w, sc_v, 0,
                                               gated_all_out + (size_t)t0 * 4096u);
            if (rc != Q4_OK) break;
        }
    }
    free(buf);
    return rc;
}

/* Wave 3D (W3D-2a/2b): Host-ref verifier for K_acc=256 + slab_k=256 + split-tile + FP16 gate! */
int q4_qsa_bs_s2_host_verify_k256(q4_engine_ctx_t *ctx, uint32_t slot,
                                  const float *q_heads, const float *q_full,
                                  const float *v_center, uint32_t pos_start,
                                  uint32_t s_tok, float scale,
                                  float *gated_all_out) {
    if (!ctx || !ctx->state || !ctx->worker_dq || !q_heads || !q_full || !gated_all_out || s_tok == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    const uint32_t max_n_kv = pos_start + s_tok;
    const uint32_t n_kv_tot = (max_n_kv + 63u) >> 6;
    const size_t banks_b = (size_t)n_kv_tot * QSA_HMX_KV_TILE_K256_BYTES;
    const size_t scw_b   = ((size_t)n_kv_tot * 128u * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t scv_b   = ((size_t)n_kv_tot * 2u * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t gate_b  = 256u * 4096u * sizeof(uint16_t);
    uint8_t *buf = (uint8_t *)qsa_alloc_128(banks_b + scw_b + scv_b + gate_b);
    if (!buf) return Q4_ERR_INTERNAL;
    float    *sc_w = (float    *)(buf + banks_b);
    float    *sc_v = (float    *)(buf + banks_b + scw_b);
    uint16_t *g16  = (uint16_t *)(buf + banks_b + scw_b + scv_b);
    int rc = qsa_hmx_prepack_kv_all(ctx, ws, slot, v_center, max_n_kv, scale, 1, buf, sc_w, sc_v);
    if (rc == Q4_OK) {
        const uint32_t slab_k = 256u;
        for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
            const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
            const float *pq = q_full + (size_t)t0 * 8192u;
            for (uint32_t t = 0u; t < bk; t++) {
                for (uint32_t h = 0u; h < Q4_QSA_HEADS_Q; h++) {
                    const float *gs = pq + (size_t)t * 8192u + (size_t)h * 512u + 256u;
                    uint16_t    *gd = g16 + (size_t)t * 4096u + (size_t)h * 256u;
                    for (uint32_t d = 0u; d < 256u; d++) gd[d] = q4_f32_to_f16_bits(gs[d]);
                }
            }
            rc = qsa_attn_hmx_run_core_host_ex(ctx, slot,
                                               q_heads + (size_t)t0 * 4096u, pq, g16,
                                               v_center, pos_start + t0, bk, scale,
                                               NULL, NULL, 0u,
                                               buf, sc_w, sc_v, 1,
                                               gated_all_out + (size_t)t0 * 4096u);
            if (rc != Q4_OK) break;
        }
    }
    free(buf);
    return rc;
}

/* Forward declaration for host-ref W4E-1 sparse slab verifier (defined below). */
static __attribute__((noinline)) void qsa_idx_build_slab_masks(
    q4_engine_ctx_t *ctx, q4_qsa_idx_state_t *ix,
    const float *pre_aux_slab, uint32_t aux_stride, uint32_t iq_off,
    const float *iqnw, float eps, int iqnp1,
    uint32_t pos_start, const int32_t *pos_3d_slab, const float *rope_cs_slab, int is_mr,
    uint32_t bk, uint32_t budget, uint32_t n_kv_tot,
    uint64_t *slab_mask, uint8_t *qt_active, uint16_t *act_kts, uint32_t *out_n_act_kt);

/* Wave 4E (W4E-1): Host-ref verifier for batched sparse slab indexer + K_acc=256 HMX! */
int q4_qsa_w4e1_host_verify_sparse(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                   const float *pre_q, const float *pre_aux_1664,
                                   uint32_t pos_start, uint32_t s_tok,
                                   float *gated_all_out) {
    if (!ctx || !ctx->state || !ctx->worker_dq || !pre_q || !pre_aux_1664 || !gated_all_out ||
        layer_id >= Q4_MAX_LAYERS_TOTAL || s_tok == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const int8_t slot_i = ctx->qsa_slot[layer_id];
    if (slot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t slot = (uint32_t)slot_i;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;

    const q4_tensor_view_t *w_qn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q_NORM];
    const q4_tensor_view_t *w_kn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_K_NORM];
    const q4_tensor_view_t *w_iqn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM];
    const q4_tensor_view_t *w_ik  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_PROJ];
    const q4_tensor_view_t *w_ikn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM];
    const q4_tensor_view_t *w_vc  = &ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER];
    const float eps    = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale  = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                       ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    float qnw[256], knw[256], iqnw[128], iknw[128], vc_buf[512];
    q4_tensor_load_f32(w_qn,  qnw,  256u);
    q4_tensor_load_f32(w_kn,  knw,  256u);
    q4_tensor_load_f32(w_iqn, iqnw, 128u);
    const float *v_center = NULL;
    if (w_vc->data) { q4_tensor_load_f32(w_vc, vc_buf, 512u); v_center = vc_buf; }
    const int qnp1  = qsa_norm_p1(ctx, w_qn);
    const int knp1  = qsa_norm_p1(ctx, w_kn);
    const int iqnp1 = qsa_norm_p1(ctx, w_iqn);

    /* 1. K RMSNorm+RoPE+KV store for all s_tok tokens */
    float rc_buf[32], rs_buf[32], k_tmp[512];
    for (uint32_t t = 0u; t < s_tok; t++) {
        const uint32_t pos = pos_start + t;
        const int32_t  ip  = (int32_t)pos;
        const float   *aux = pre_aux_1664 + (size_t)t * 1664u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, ip, ip, ip, 0, rc_buf, rs_buf, 0);
        for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
            q4_rms_norm_f32(k_tmp + (size_t)kh * 256u, aux + (size_t)kh * 256u, knw, 256u, eps, knp1, 0);
            q4_rope_neox_apply_f32(k_tmp + (size_t)kh * 256u, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_buf, rs_buf, 0);
        }
        int rc_s = qsa_kv_store(ctx, slot, pos, k_tmp, aux + 512u, v_center, 0);
        if (rc_s != Q4_OK) return rc_s;
    }
    /* 2. Causal R=4 indexer K append */
    if (w_ik->data && w_ikn->data) {
        q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
        int rc_ix = qsa_idx_append_batch_ex(ctx, slot, pos_start, s_tok,
                                            pre_aux_1664 + 1536u, 1664u, 1,
                                            iknw, eps, qsa_norm_p1(ctx, w_ikn), NULL, 0, NULL);
        if (rc_ix != Q4_OK) return rc_ix;
    }
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const uint32_t max_n_kv = pos_start + s_tok;
    if (!qsa_idx_ready_bf16(ix, max_n_kv >> 2)) return Q4_ERR_INTERNAL;

    const uint32_t n_kv_tot = (max_n_kv + 63u) >> 6;
    const uint32_t slab_k   = 192u;
    const size_t banks_b    = (size_t)n_kv_tot * QSA_HMX_KV_TILE_K256_BYTES;
    const size_t scw_b      = ((size_t)n_kv_tot * 128u * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t scv_b      = ((size_t)n_kv_tot * 2u * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t gate_b     = (size_t)slab_k * 4096u * sizeof(uint16_t);
    const size_t qh_b       = (size_t)slab_k * 4096u * sizeof(float);
    const size_t mask_b     = ((size_t)slab_k * n_kv_tot * sizeof(uint64_t) + 127u) & ~(size_t)127u;
    const size_t qta_b      = ((size_t)((slab_k + 7u) >> 3) * n_kv_tot + 127u) & ~(size_t)127u;
    const size_t akt_b      = ((size_t)n_kv_tot * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    uint8_t *buf = (uint8_t *)qsa_alloc_128(banks_b + scw_b + scv_b + gate_b + qh_b + mask_b + qta_b + akt_b);
    if (!buf) return Q4_ERR_INTERNAL;
    float    *sc_w      = (float    *)(buf + banks_b);
    float    *sc_v      = (float    *)(buf + banks_b + scw_b);
    uint16_t *g16       = (uint16_t *)(buf + banks_b + scw_b + scv_b);
    float    *qh_buf    = (float    *)(buf + banks_b + scw_b + scv_b + gate_b);
    uint64_t *slab_mask = (uint64_t *)(buf + banks_b + scw_b + scv_b + gate_b + qh_b);
    uint8_t  *qt_active = (uint8_t  *)(buf + banks_b + scw_b + scv_b + gate_b + qh_b + mask_b);
    uint16_t *act_kts   = (uint16_t *)(buf + banks_b + scw_b + scv_b + gate_b + qh_b + mask_b + qta_b);

    int rc = qsa_hmx_prepack_kv_all(ctx, ws, slot, v_center, max_n_kv, scale, 1, buf, sc_w, sc_v);
    if (rc == Q4_OK) {
        const uint32_t dense_max = qsa_dense_exact_max_nkv(budget);
        for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
            const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
            const float *pq = pre_q + (size_t)t0 * 8192u;
            for (uint32_t t = 0u; t < bk; t++) {
                const int32_t ip = (int32_t)(pos_start + t0 + t);
                q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, ip, ip, ip, 0, rc_buf, rs_buf, 0);
                for (uint32_t h = 0u; h < Q4_QSA_HEADS_Q; h++) {
                    const float *src = pq + (size_t)t * 8192u + (size_t)h * 512u;
                    float       *dst = qh_buf + (size_t)t * 4096u + (size_t)h * 256u;
                    q4_rms_norm_f32(dst, src, qnw, 256u, eps, qnp1, 0);
                    q4_rope_neox_apply_f32(dst, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_buf, rs_buf, 0);
                    uint16_t *gd = g16 + (size_t)t * 4096u + (size_t)h * 256u;
                    for (uint32_t d = 0u; d < 256u; d++) gd[d] = q4_f32_to_f16_bits(src[256u + d]);
                }
            }
            qsa_sparse_slab_t sp;
            memset(&sp, 0, sizeof(sp));
            const qsa_sparse_slab_t *sp_ptr = NULL;
            if (pos_start + t0 + bk > dense_max) {
                uint32_t n_act = 0u;
                qsa_idx_build_slab_masks(ctx, ix, pre_aux_1664 + (size_t)t0 * 1664u,
                                         1664u, 1024u, iqnw, eps, iqnp1,
                                         pos_start + t0, NULL, NULL, 0,
                                         bk, budget, n_kv_tot,
                                         slab_mask, qt_active, act_kts, &n_act);
                sp.slab_mask   = slab_mask;
                sp.qt_active   = qt_active;
                sp.act_kts     = act_kts;
                sp.n_act_kt    = n_act;
                sp.mask_stride = n_kv_tot;
                sp.max_n_kv    = max_n_kv;
                sp_ptr         = &sp;
            }
            rc = qsa_attn_hmx_run_core_host_sp(ctx, slot, qh_buf, pq, g16,
                                               v_center, pos_start + t0, bk, scale,
                                               NULL, NULL, 0u,
                                               buf, sc_w, sc_v, sp_ptr, 1,
                                               gated_all_out + (size_t)t0 * 4096u);
            if (rc != Q4_OK) break;
        }
    }
    free(buf);
    return rc;
}
#endif

/* 6 register args (r0..r5) -> 0 stack args in q4_qsa_layer_forward! */
static __attribute__((noinline)) int qsa_attn_hmx_dense_run(
    q4_engine_ctx_t *ctx, uint32_t slot_bk, uint32_t pos_start,
    float scale, const float *v_center, uint32_t step_flags) {
#ifdef __hexagon__
    const uint32_t slot    = slot_bk & 0xFFFFu;
    const uint32_t batch_k = slot_bk >> 16;
    if (batch_k < 16u || batch_k > Q4_MAX_BATCH_K) return Q4_ERR_HMX_LOCK;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    return qsa_attn_hmx_run_core(ctx, ws, slot, ctx->buf_tmp_b, ctx->buf_qkvz,
                                 v_center, ctx->buf_tmp_c, pos_start, batch_k, scale,
                                 NULL, NULL, 0u, step_flags);
#else
    (void)ctx; (void)slot_bk; (void)pos_start; (void)scale; (void)v_center; (void)step_flags;
    return Q4_ERR_HMX_LOCK;
#endif
}

/* Sparse top-512 union-8 HMX FlashAttention runner (called from qsa_prefill_union8_group). */
static __attribute__((noinline)) int qsa_attn_hmx_sparse_run(
    q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot, uint32_t t0,
    uint32_t n_ublk, float scale, const float *v_center, uint32_t step_flags) {
#ifdef __hexagon__
    if (n_ublk == 0u || n_ublk > 4128u) return Q4_ERR_HMX_LOCK;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || !(step_flags & Q4_STEP_FLAG_USE_HMX)) {
        return Q4_ERR_HMX_LOCK;
    }
    if (ctx->hmx_qsa_verified < 0 || !q4_session_hmx_available(ctx->sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    uint8_t  *ddr     = (uint8_t  *)ws->w;
    /* Must start strictly past qsa_hmx_init_pipe_ddr() end (v_row_amax ends at 299,520 B)! */
    uint32_t *sp_pos  = (uint32_t *)(ddr + 327680u); /* [16512] = 66,048 B */
    uint8_t  *sp_mask = (uint8_t  *)(ddr + 393728u); /* [16512] = 16,512 B (end = 410,240 <= 622,592!) */
    uint32_t n_cells  = 0u;
    for (uint32_t u = 0u; u < n_ublk; u++) {
        const uint32_t blk_id = ws->ublks[u].blk_id;
        const uint32_t mask4  = ws->ublks[u].mask4;
        const uint32_t cell0  = blk_id << 2;
        for (uint32_t c = 0u; c < 4u; c++) {
            uint8_t qm = (uint8_t)((mask4 >> (c * 8u)) & 0xFFu);
            if (qm == 0u) continue;
            sp_pos[n_cells]  = cell0 + c;
            sp_mask[n_cells] = qm;
            n_cells++;
        }
    }
    return qsa_attn_hmx_run_core(ctx, ws, slot,
                                 ctx->buf_tmp_b + (size_t)t0 * 4096u,
                                 ctx->buf_qkvz  + (size_t)t0 * 8192u,
                                 v_center,
                                 ctx->buf_tmp_c + (size_t)t0 * 4096u,
                                 0u, 8u, scale,
                                 sp_pos, sp_mask, n_cells, step_flags);
#else
    (void)ctx; (void)ws; (void)slot; (void)t0; (void)n_ublk;
    (void)scale; (void)v_center; (void)step_flags;
    return Q4_ERR_HMX_LOCK;
#endif
}

/* Zero-copy parameterized union-8 dense QSA runner (shared by standard & full-s_tok paths). */
static __attribute__((noinline)) int qsa_attn_batch_union8_run_ex(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t batch_k, uint32_t pos_start,
    float scale, const float *v_center,
    const float *q_heads, const float *q_full, float *gated_all) {
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    const uint32_t nw      = q4_session_n_workers(ctx->sess);
    const uint32_t n_tiles = (batch_k + 7u) >> 3;

    if (n_tiles * 2u >= nw) {
        qsa_u8_dense_tile_job_t dj;
        dj.ctx       = ctx;
        dj.ws        = ws;
        dj.q_heads   = q_heads;
        dj.q_full    = q_full;
        dj.v_center  = v_center;
        dj.gated_all = gated_all;
        dj.slot      = slot;
        dj.pos_start = pos_start;
        dj.batch_k   = batch_k;
        dj.scale     = scale;
        q4_pool_dispatch(ctx->sess, qsa_u8_dense_tile_worker, &dj);
        return Q4_OK;
    }
    /* Small batch_k (8..24 on 8T): split-K across all 8 workers per 8-query tile! */
    for (uint32_t tile = 0u; tile < n_tiles; tile++) {
        const uint32_t t0       = tile * 8u;
        const uint32_t q_cnt    = (t0 + 8u <= batch_k) ? 8u : (batch_k - t0);
        const uint32_t pos0     = pos_start + t0;
        const uint32_t n_blks   = (pos0 + q_cnt + 3u) >> 2;
        uint32_t nw_per_kh = (nw >= 4u && n_blks >= 8u) ? (nw >> 1) : 1u;
        if (nw_per_kh > 4u) nw_per_kh = 4u;

        qsa_u8_splitk_job_t sj;
        sj.ctx            = ctx;
        sj.ws             = ws;
        sj.q_heads_t0     = q_heads + (size_t)t0 * 4096u;
        sj.v_center       = v_center;
        sj.ublks          = NULL;
        sj.tree_attn_mask = NULL;
        sj.slot           = slot;
        sj.q_cnt      = q_cnt;
        sj.n_blks     = n_blks;
        sj.dense_pos0 = pos0;
        sj.nw_per_kh  = nw_per_kh;
        sj.scale      = scale;
        q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
        qsa_u8_merge_and_gate(ws,
                              q_full    + (size_t)t0 * 8192u,
                              gated_all + (size_t)t0 * 4096u,
                              q_cnt, nw_per_kh);
    }
    return Q4_OK;
}

/* 5 register args (r0..r4) -> 0 stack args in q4_qsa_layer_forward! */
static __attribute__((noinline)) int qsa_attn_batch_union8_run(
    q4_engine_ctx_t *ctx, uint32_t slot_bk, uint32_t pos_start,
    float scale, const float *v_center) {
    return qsa_attn_batch_union8_run_ex(ctx, slot_bk & 0xFFFFu, slot_bk >> 16,
                                        pos_start, scale, v_center,
                                        ctx->buf_tmp_b, ctx->buf_qkvz, ctx->buf_tmp_c);
}

/* 8-query lockstep BF16 indexer scan worker: reads each 16 KiB BF16 tile ONCE for all 8 queries! */
typedef struct {
    qsa_u8_ws_t    *ws;
    const uint16_t *kb_bf16;
    uint32_t        n_bid;
    uint32_t        k_cap;
    uint32_t        blk_base;
    int             in_vtcm;
    uint32_t        n_q;      /* 0 => 8 queries; 1..8 => score only [0..n_q-1] */
    uint32_t        out_hsz[8][Q4_DSP_MAX_WORKERS];
} qsa_idx_bf16_q8_job_t;

static void qsa_idx_bf16_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_idx_bf16_q8_job_t *j = (qsa_idx_bf16_q8_job_t *)arg;
    const uint32_t nq = (j->n_q > 0u && j->n_q <= 8u) ? j->n_q : 8u;
    const uint32_t bpw = (((j->n_bid + nw - 1u) / nw) + 3u) & ~3u;
    const uint32_t b0  = wid * bpw;
    if (b0 >= j->n_bid) {
        for (uint32_t q = 0u; q < 8u; q++) j->out_hsz[q][wid] = 0u;
        return;
    }
    const uint32_t b1 = (b0 + bpw < j->n_bid) ? (b0 + bpw) : j->n_bid;
    float *sc4 = &j->ws->sc4[wid][0][0];
    uint32_t whsz[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    const uint32_t n_halves = (nq + 3u) >> 2;

    for (uint32_t b = b0; b < b1; b += 64u) {
        uint32_t nb = (b + 64u <= b1) ? 64u : (b1 - b);
        const uint16_t *kb_tile = j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM;
        for (uint32_t half = 0u; half < n_halves; half++) {
            const uint32_t q_base = half * 4u;
            const uint32_t q_rem  = (q_base + 4u <= nq) ? 4u : (nq - q_base);
            const float *qi_half = j->ws->qi8[q_base];
#ifdef __hexagon__
            /* kb_tile <= 16 KiB stays L1D-resident across q_rem queries (1.40x faster than q4_bf16_v81)! */
            for (uint32_t q = 0u; q < q_rem; q++) {
                q4_hvx_qsa_idx_score_4h_bf16_v81(qi_half + (size_t)q * 512u, kb_tile, nb,
                                                 sc4 + (size_t)q * 64u);
            }
#else
            for (uint32_t q = 0u; q < q_rem; q++) {
                qsa_idx_score_4h_bf16_scalar(qi_half + (size_t)q * 512u, kb_tile, nb,
                                             sc4 + (size_t)q * 64u);
            }
#endif
            for (uint32_t q = 0u; q < q_rem; q++) {
                const float *scq = sc4 + (size_t)q * 64u;
                qsa_bscore_t *wh = j->ws->wheaps[wid][q_base + q];
                for (uint32_t i = 0u; i < nb; i++) {
                    qsa_bscore_t cand = { scq[i], j->blk_base + b + i };
                    qsa_heap_push_or_replace(wh, &whsz[q_base + q], j->k_cap, cand);
                }
            }
        }
    }
    for (uint32_t q = 0u; q < 8u; q++) j->out_hsz[q][wid] = whsz[q];
}

static __attribute__((noinline)) int qsa_kvp_prepare_ublks_cold(
    q4_engine_ctx_t *ctx, uint32_t slot, qsa_ublk_t *ublks, uint32_t n_ublk) {
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (!kvp || slot > Q4_QSA_LAYERS || ctx->qsa_evicted_pages[slot] == 0u || n_ublk == 0u) {
        return Q4_OK;
    }
    const uint32_t ring_min_pos = ctx->qsa_evicted_pages[slot] * 64u;
    uint32_t *cold_blks = (uint32_t *)ctx->worker_dq;
    if (!cold_blks) return Q4_ERR_INTERNAL;
    uint32_t n_cold = 0u;
    for (uint32_t u = 0u; u < n_ublk; u++) {
        uint32_t blk = ublks[u].blk_id;
        if (blk * 4u >= ring_min_pos) continue;
        if (n_cold >= kvp->gather_cap_blocks || n_cold >= 12288u) return Q4_ERR_CTX_OVERFLOW;
        cold_blks[n_cold] = blk;
        ublks[u].blk_id = (Q4_KV_GATHER_TAG >> 2) | n_cold;
        n_cold++;
    }
    if (n_cold == 0u) return Q4_OK;
    return qsa_kvp_fetch_blocks_chunked(ctx, slot, kvp, cold_blks, n_cold);
}

/* Wave 2B-3C (llama.cpp#34959): Exact 2-way sorted block union with per-cell 2-bit query
 * bitmasks (bits c*8+0 and c*8+1 in mask4 -> 100% lossless & L1D-resident 24 KiB/worker!). */
static __attribute__((noinline)) uint32_t qsa_build_union2_blocks(
    qsa_u8_ws_t *ws, uint32_t q_base, uint32_t n0, uint32_t n1) {
    const uint32_t *s0 = ws->sel_ids[q_base];
    const uint32_t *s1 = ws->sel_ids[q_base + 1u];
    uint32_t i0 = 0u, i1 = 0u, n_ublk = 0u;
    while (i0 < n0 || i1 < n1) {
        const uint32_t b0 = (i0 < n0) ? (s0[i0] >> 2) : 0xFFFFFFFFu;
        const uint32_t b1 = (i1 < n1) ? (s1[i1] >> 2) : 0xFFFFFFFFu;
        const uint32_t min_blk = (b0 < b1) ? b0 : b1;
        uint32_t mask4 = 0u;
        while (i0 < n0 && (s0[i0] >> 2) == min_blk) {
            mask4 |= (1u << ((s0[i0] & 3u) * 8u));
            i0++;
        }
        while (i1 < n1 && (s1[i1] >> 2) == min_blk) {
            mask4 |= (1u << ((s1[i1] & 3u) * 8u + 1u));
            i1++;
        }
        if (n_ublk < 4128u) {
            ws->ublks[n_ublk].blk_id = min_blk;
            ws->ublks[n_ublk].mask4  = mask4;
            n_ublk++;
        }
    }
    return n_ublk;
}

static __attribute__((noinline)) int qsa_attn_sparse_union2_pair(
    q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot,
    const float *q_heads_pair, const float *q_full_pair,
    const float *v_center, float scale,
    uint32_t q_base, uint32_t n0, uint32_t n1,
    float *gated_pair) {
    const uint32_t n_ublk = qsa_build_union2_blocks(ws, q_base, n0, n1);
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (kvp && ctx->qsa_evicted_pages[slot] > 0u) {
        int rcf = qsa_kvp_prepare_ublks_cold(ctx, slot, ws->ublks, n_ublk);
        if (rcf != Q4_OK) return rcf;
    }
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t nw_per_kh = (nw >= 4u && n_ublk >= 8u) ? (nw >> 1) : 1u;
    if (nw_per_kh > 4u) nw_per_kh = 4u;
    qsa_u8_splitk_job_t sj;
    sj.ctx            = ctx;
    sj.ws             = ws;
    sj.q_heads_t0     = q_heads_pair;
    sj.v_center       = v_center;
    sj.ublks          = ws->ublks;
    sj.tree_attn_mask = NULL;
    sj.slot           = slot;
    sj.q_cnt          = 2u;
    sj.n_blks         = n_ublk;
    sj.dense_pos0     = 0u;
    sj.nw_per_kh      = nw_per_kh;
    sj.scale          = scale;
    q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
    qsa_u8_merge_and_gate(ws, q_full_pair, gated_pair, 2u, nw_per_kh);
    return Q4_OK;
}

/* Exact 8-way sorted block union with per-cell 8-bit query bitmasks (100% lossless!). */
static __attribute__((noinline)) uint32_t qsa_build_union8_blocks(
    qsa_u8_ws_t *ws, const uint32_t n_sel[8]) {
    uint32_t idx[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t n_ublk = 0u;
    for (;;) {
        uint32_t min_blk = 0xFFFFFFFFu;
        for (uint32_t q = 0u; q < 8u; q++) {
            if (idx[q] < n_sel[q]) {
                uint32_t b = ws->sel_ids[q][idx[q]] >> 2;
                if (b < min_blk) min_blk = b;
            }
        }
        if (min_blk == 0xFFFFFFFFu) break;
        uint32_t mask4 = 0u;
        for (uint32_t q = 0u; q < 8u; q++) {
            while (idx[q] < n_sel[q] && (ws->sel_ids[q][idx[q]] >> 2) == min_blk) {
                uint32_t c = ws->sel_ids[q][idx[q]] & 3u;
                mask4 |= (1u << (c * 8u + q));
                idx[q]++;
            }
        }
        if (n_ublk < 4128u) {
            ws->ublks[n_ublk].blk_id = min_blk;
            ws->ublks[n_ublk].mask4  = mask4;
            n_ublk++;
        }
    }
    return n_ublk;
}

/* 8-Query Union-Block Sparse QSA Prefill (6 register args r0..r5 -> 0 stack args in caller!).
 * 1) 8T BF16 indexer scans [0..n_bid_shared) ONCE for all 8 queries (2x less idx DDR vs q4).
 * 2) Causal per-query append + exact top-512 finalize for q=0..7.
 * 3) Exact deduplicated sorted union of R=4 KV blocks with per-cell 8-bit masks.
 * 4) Single 8T split-K pass reading + K8V4-dequantizing each unique KV block ONCE! */
static __attribute__((noinline)) int qsa_prefill_union8_group(
    q4_engine_ctx_t *ctx, uint32_t layer_id_bk, uint32_t pos_start,
    uint32_t t0, const int32_t *pos_3d, q4_prof_t *prof) {
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;

    const uint32_t layer_id  = layer_id_bk & 0xFFFFu;
    const uint32_t batch_k   = (layer_id_bk >> 16) & 0xFFu;
    const uint32_t hmx_flags = ((layer_id_bk & (1u << 24)) ? Q4_STEP_FLAG_USE_HMX : 0u)
                             | ((layer_id_bk & (1u << 25)) ? Q4_STEP_FLAG_NOP_PERTURB : 0u);
    const uint32_t slot      = (uint32_t)ctx->qsa_slot[layer_id];
    q4_qsa_idx_state_t *ix  = &ctx->qsa_idx[slot];
    const float eps         = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale       = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                            ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget   = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                            ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr         = (pos_3d != NULL);
    const int iqnp1         = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM]);
    const int iknp1         = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM]);

    float *qsa_scr          = ctx->buf_hc_u;
    const float *iqnw       = qsa_scr +  512u;
    const float *iknw       = qsa_scr +  640u;
    const float *v_center   = ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER].data
                            ? (qsa_scr + 768u) : NULL;
    float *rope_c           = qsa_scr + 1856u;
    float *rope_s           = qsa_scr + 1888u;
    const float *iq_raw     = ctx->buf_tmp_a + (size_t)batch_k * 1024u;
    const float *ik_raw     = ctx->buf_tmp_a + (size_t)batch_k * 1536u;

    uint64_t ic0 = q4_read_pcycles();
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    const uint32_t n_bid_shared = (pos_start + t0) >> 2;
    if (!ext40_on && !qsa_idx_ready_bf16(ix, n_bid_shared)) return Q4_ERR_INTERNAL;

    /* 1. Prepare qi8[0..7][4][128] */
    for (uint32_t q = 0u; q < 8u; q++) {
        uint32_t t   = t0 + q;
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        float *qiq = ws->qi8[q];
        const float *iq_t = iq_raw + (size_t)t * 512u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rope_c, rope_s, 0);
        for (uint32_t ih = 0u; ih < 4u; ih++) {
            q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                            iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                            iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
        }
        q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rope_c, rope_s, 0);
    }

    /* 2. Single 8T BF16 pass over [0 .. n_bid_shared) for all 8 queries */
    uint32_t k_cap_max = ((budget + 7u) >> 2) + 1u;
    if (k_cap_max > 516u) k_cap_max = 516u;
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t mhsz[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    qsa_idx_bf16_q8_job_t q8j;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (ext40_on && n_bid_shared > 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        uint8_t *vbuf[2] = { vtcm->qsa.idx_scratch, vtcm->qsa.idx_scratch + 262144u };
        const uint64_t slot_va64 = kvp->idx_ext40_vaddr + (uint64_t)slot * kvp->idx_layer_stride_b;
        const uint32_t nb0 = (n_bid_shared < 1024u) ? n_bid_shared : 1024u;
        q4_vtcm_preload_drain(ctx);
        (void)q4_dma_copy_async_1d_va64(dma, 0u, vbuf[0], slot_va64, nb0 * 256u, 1);
        for (uint32_t c0 = 0u; c0 < n_bid_shared; c0 += 1024u) {
            const uint32_t cur  = (c0 >> 10) & 1u;
            const uint32_t c_nb = (c0 + 1024u <= n_bid_shared) ? 1024u : (n_bid_shared - c0);
            (void)q4_dma_wait_all(dma);
            if (c0 + 1024u < n_bid_shared) {
                const uint32_t nxt  = cur ^ 1u;
                const uint32_t n_nb = (c0 + 2048u <= n_bid_shared) ? 1024u : (n_bid_shared - (c0 + 1024u));
                (void)q4_dma_copy_async_1d_va64(dma, nxt, vbuf[nxt],
                                                slot_va64 + (uint64_t)(c0 + 1024u) * 256ULL,
                                                n_nb * 256u, 1);
            }
            q8j.ws       = ws;
            q8j.kb_bf16  = (const uint16_t *)vbuf[cur];
            q8j.n_bid    = c_nb;
            q8j.k_cap    = k_cap_max;
            q8j.blk_base = c0;
            q8j.in_vtcm  = 1;
            q8j.n_q      = 8u;
            q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
            for (uint32_t q = 0u; q < 8u; q++) {
                for (uint32_t w = 0u; w < nw; w++) {
                    const qsa_bscore_t *wheap = ws->wheaps[w][q];
                    uint32_t wh = q8j.out_hsz[q][w];
                    for (uint32_t i = 0u; i < wh; i++) {
                        qsa_heap_push_or_replace(ws->mheaps[q], &mhsz[q], k_cap_max, wheap[i]);
                    }
                }
            }
        }
    } else
#endif
    {
        q8j.ws       = ws;
        q8j.kb_bf16  = ix->ix_pooled_bf16;
        q8j.n_bid    = n_bid_shared;
        q8j.k_cap    = k_cap_max;
        q8j.blk_base = 0u;
        q8j.in_vtcm  = 0;
        q8j.n_q      = 8u;
        q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
    }

    /* Merge worker heaps + finish causal append & top-512 selection for q = 0..7 */
    uint32_t n_sel[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (uint32_t q = 0u; q < 8u; q++) {
        uint32_t t     = t0 + q;
        uint32_t pos   = pos_start + t;
        uint32_t n_kv  = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;

        int rc = qsa_idx_append(ctx, slot, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                iknw, eps, iknp1, pt, ph, pw, is_mr);
        if (rc != Q4_OK) return rc;

        uint32_t n_bid  = n_kv >> 2;
        uint32_t tail   = n_kv & 3u;
        uint32_t n_blks = n_bid + (tail ? 1u : 0u);
        uint32_t k_cap  = ((width + 3u) >> 2) + 1u;
        if (k_cap > 516u) k_cap = 516u;
        if (k_cap > n_blks) k_cap = n_blks;

        uint32_t hsz = 0u;
        if (ext40_on) {
            for (uint32_t i = 0u; i < mhsz[q]; i++) {
                qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, ws->mheaps[q][i]);
            }
        } else {
            for (uint32_t w = 0u; w < nw; w++) {
                const qsa_bscore_t *wheap = ws->wheaps[w][q];
                uint32_t wh = q8j.out_hsz[q][w];
                for (uint32_t i = 0u; i < wh; i++) {
                    qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, wheap[i]);
                }
            }
        }
        const float *qiq = ws->qi8[q];
        for (uint32_t b = n_bid_shared; b < n_bid; b++) {
            float sc_b = 0.0f;
            const uint16_t *kb_ptr = (ext40_on && ix->ext40_rec_blk[b & 3u] == b)
                                   ? ix->ext40_rec_bf16[b & 3u]
                                   : (ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM);
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, kb_ptr, 1u, &sc_b);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, kb_ptr, 1u, &sc_b);
#endif
            qsa_bscore_t cand = { sc_b, b };
            qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, cand);
        }
        if (tail != 0u) {
            float sc_dead = 0.0f;
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#endif
            qsa_bscore_t cand = { sc_dead + 1e9f, n_bid };
            qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, cand);
        }
        n_sel[q] = qsa_idx_finalize_sel_512(ws->tmp_heap, hsz, n_bid, tail, width, ws->sel_ids[q]);
        if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
            const int is_nomut = (layer_id_bk & (1u << 26)) ? 1 : 0;
            q4_dfly2_record_qsa_sel(ctx, layer_id, t0 + q, ws->sel_ids[q], n_sel[q], is_nomut);
        }
    }
    uint32_t n_ublk = qsa_build_union8_blocks(ws, n_sel);
    if (kvp && ctx->qsa_evicted_pages[slot] > 0u) {
        int rcf = qsa_kvp_prepare_ublks_cold(ctx, slot, ws->ublks, n_ublk);
        if (rcf != Q4_OK) return rcf;
    }
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;

    /* 3. Wave-11B BS-S2 8T HMX FlashAttention for prefill (K >= 16), else depth-gated
     *    Wave 2B-3C (llama.cpp#34959) L1D-resident union-2 (n_kv >= 8192) or 8T union-8! */
    uint64_t ac0 = q4_read_pcycles();
    const int deep_u2_ok = ((pos_start + t0 + 8u) >= 8192u) ? 1 : 0;
    if (batch_k >= 16u && (hmx_flags & Q4_STEP_FLAG_USE_HMX) &&
        (!deep_u2_ok || n_ublk <= 1536u) &&
        qsa_attn_hmx_sparse_run(ctx, ws, slot, t0, n_ublk, scale, v_center, hmx_flags) == Q4_OK) {
        /* Completed via Wave-11B BS-S2 8T HMX sparse FlashAttention! */
    } else if (deep_u2_ok) {
        /* Depth-gated union-2 (n_kv >= 8192): 4 L1D-resident 2-query pairs (24 KiB/worker)! */
        for (uint32_t qp = 0u; qp < 8u; qp += 2u) {
            int rc2 = qsa_attn_sparse_union2_pair(
                ctx, ws, slot,
                ctx->buf_tmp_b + (size_t)(t0 + qp) * 4096u,
                ctx->buf_qkvz  + (size_t)(t0 + qp) * 8192u,
                v_center, scale, qp, n_sel[qp], n_sel[qp + 1u],
                ctx->buf_tmp_c + (size_t)(t0 + qp) * 4096u);
            if (rc2 != Q4_OK) return rc2;
        }
    } else {
        uint32_t nw_per_kh = (nw >= 4u && n_ublk >= 8u) ? (nw >> 1) : 1u;
        if (nw_per_kh > 4u) nw_per_kh = 4u;
        qsa_u8_splitk_job_t sj;
        sj.ctx            = ctx;
        sj.ws             = ws;
        sj.q_heads_t0     = ctx->buf_tmp_b + (size_t)t0 * 4096u;
        sj.v_center       = v_center;
        sj.ublks          = ws->ublks;
        sj.tree_attn_mask = NULL;
        sj.slot           = slot;
        sj.q_cnt          = 8u;
        sj.n_blks         = n_ublk;
        sj.dense_pos0     = pos_start + t0;
        sj.nw_per_kh      = nw_per_kh;
        sj.scale          = scale;
        q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
        qsa_u8_merge_and_gate(ws,
                              ctx->buf_qkvz  + (size_t)t0 * 8192u,
                              ctx->buf_tmp_c + (size_t)t0 * 4096u,
                              8u, nw_per_kh);
    }
    if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    return Q4_OK;
}

/* =========================================================================
 * D3 (llama.cpp#34018): TileWeave Br=64 Sparse QSA Prefill +
 * K1 (llama.cpp#34650/#34660): Batched T<=4 Split-KV Sparse QSA Decode!
 *
 *   - Dynamic right-sized DDR workspace embedded after qsa_u8_ws_t inside
 *     ctx->qsa_u8_buf (0 new fields in q4_engine_ctx_t, 0 leaks on destroy,
 *     0 B overhead during decode, <= 4.4 MiB fixed ceiling out to 1M ctx!).
 *   - O(1) generation-tagged hash union + >=96-pool dense/sparse reuse split
 *     + 2-pass 8-bit radix sort strictly in L1D/L2 DDR (NEVER scalar VTCM!).
 *   - Wave-11B HMX FlashAttention (G=64 + vlut16 K3 + VTCM o_acc) skipping
 *     every inactive (kt, qt) pair, with exact 8T HVX Dealt fallback!
 *   - 0.000% intelligence loss (permutation-invariant exact sparse softmax,
 *     cos >= 0.99999 vs --ref-c across 1D/3D M-RoPE, 4KVP cold gather,
 *     arbitrary budget, and partial tails!).
 * ========================================================================= */

#define QSA_TW64_MAGIC       0x54573634u /* "TW64" */
#define QSA_TW64_MAX_Q       64u
#define QSA_TW64_MAX_U       33024u      /* 64 * 516 worst-case disjoint R=4 blocks */
#define QSA_TW64_POOL_THRESH 96u         /* >=96-pool dense/sparse reuse split threshold */

typedef struct {
    uint32_t   magic;
    uint32_t   ht_cap;                   /* power-of-2 in [2048..131072], load <= 0.50 */
    uint32_t   max_u;                    /* max distinct R=4 blocks [1024..33024] */
    uint32_t   max_cells;                /* max_u * 4 */
    uint32_t   max_kt;                   /* (max_cells + 63) >> 6 */
    uint16_t   gen;                      /* O(1) generation tag (wraps cleanly at 0xFFFF) */
    uint16_t   _pad;
    uint16_t  *ht_gen;                   /* [ht_cap] */
    uint32_t  *ht_key;                   /* [ht_cap] */
    uint16_t  *ht_val;                   /* [ht_cap] */
    uint32_t  *u_blk;                    /* [max_u] */
    uint64_t (*u_cmask)[4];              /* [max_u][4] exact 64-bit mask per cell in R=4 blk */
    uint16_t  *u_key;                    /* [max_u] 16-bit pool|locality radix key */
    uint16_t  *ord_a;                    /* [max_u] radix sort ping */
    uint16_t  *ord_b;                    /* [max_u] radix sort pong */
    uint32_t  *cell_pos;                 /* [max_cells] logical or Q4_KV_GATHER_TAG pos */
    uint64_t  *cell_qmask64;             /* [max_cells] exact 64-bit query mask */
    uint8_t   *qt_active;                /* [max_kt * 8] per-(kt, qt) active flag */
    uint32_t (*sel_ids)[2056];           /* [64][2056] per-query exact selected tokens */
    uint32_t   n_sel[QSA_TW64_MAX_Q];
} qsa_tw64_ws_hdr_t;

static __attribute__((noinline)) qsa_tw64_ws_hdr_t *qsa_ensure_tw64_ws(
    q4_engine_ctx_t *ctx, uint32_t n_blks_hint, qsa_u8_ws_t **ws_out) {
    const size_t u8_pad  = (sizeof(qsa_u8_ws_t) + 127u) & ~(size_t)127u;
    const size_t hdr_pad = (sizeof(qsa_tw64_ws_hdr_t) + 127u) & ~(size_t)127u;
    uint32_t want_u = (n_blks_hint < 1024u) ? 1024u
                    : ((n_blks_hint > QSA_TW64_MAX_U) ? QSA_TW64_MAX_U : n_blks_hint);
    uint32_t want_ht = 2048u;
    while (want_ht < want_u * 2u && want_ht < 131072u) want_ht <<= 1;

    if (ctx->qsa_u8_buf && ctx->qsa_u8_buf_bytes >= u8_pad + hdr_pad) {
        qsa_tw64_ws_hdr_t *cur = (qsa_tw64_ws_hdr_t *)((uint8_t *)ctx->qsa_u8_buf + u8_pad);
        if (cur->magic == QSA_TW64_MAGIC && cur->max_u >= want_u && cur->ht_cap >= want_ht) {
            if (ws_out) *ws_out = (qsa_u8_ws_t *)ctx->qsa_u8_buf;
            return cur;
        }
    }

    const uint32_t max_cells = want_u * 4u;
    const uint32_t max_kt    = (max_cells + 63u) >> 6;
    const size_t sz_ht_gen   = ((size_t)want_ht   * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    const size_t sz_ht_key   = ((size_t)want_ht   * sizeof(uint32_t) + 127u) & ~(size_t)127u;
    const size_t sz_ht_val   = ((size_t)want_ht   * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    const size_t sz_u_blk    = ((size_t)want_u    * sizeof(uint32_t) + 127u) & ~(size_t)127u;
    const size_t sz_u_cmask  = ((size_t)want_u    * 4u * sizeof(uint64_t) + 127u) & ~(size_t)127u;
    const size_t sz_u_key    = ((size_t)want_u    * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    const size_t sz_ord      = ((size_t)want_u    * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    const size_t sz_cpos     = ((size_t)max_cells * sizeof(uint32_t) + 127u) & ~(size_t)127u;
    const size_t sz_cqmask   = ((size_t)max_cells * sizeof(uint64_t) + 127u) & ~(size_t)127u;
    const size_t sz_qta      = ((size_t)max_kt * 8u + 127u) & ~(size_t)127u;
    const size_t sz_sel      = ((size_t)QSA_TW64_MAX_Q * 2056u * sizeof(uint32_t) + 127u) & ~(size_t)127u;
    const size_t total_bytes = u8_pad + hdr_pad + sz_ht_gen + sz_ht_key + sz_ht_val
                             + sz_u_blk + sz_u_cmask + sz_u_key + 2u * sz_ord
                             + sz_cpos + sz_cqmask + sz_qta + sz_sel;

    if (total_bytes < u8_pad + hdr_pad) {
        if (ws_out) *ws_out = NULL;
        return NULL;
    }
    uint8_t *buf = (uint8_t *)qsa_alloc_128(total_bytes);
    if (!buf) {
        if (ws_out) *ws_out = NULL;
        return NULL;
    }
    free(ctx->qsa_u8_buf);
    ctx->qsa_u8_buf       = buf;
    ctx->qsa_u8_buf_bytes = total_bytes;

    qsa_tw64_ws_hdr_t *tw = (qsa_tw64_ws_hdr_t *)(buf + u8_pad);
    memset(tw, 0, sizeof(*tw));
    size_t off = u8_pad + hdr_pad;
    tw->magic        = QSA_TW64_MAGIC;
    tw->ht_cap       = want_ht;
    tw->max_u        = want_u;
    tw->max_cells    = max_cells;
    tw->max_kt       = max_kt;
    tw->gen          = 0u;
    tw->ht_gen       = (uint16_t  *)(buf + off); off += sz_ht_gen;
    tw->ht_key       = (uint32_t  *)(buf + off); off += sz_ht_key;
    tw->ht_val       = (uint16_t  *)(buf + off); off += sz_ht_val;
    tw->u_blk        = (uint32_t  *)(buf + off); off += sz_u_blk;
    tw->u_cmask      = (uint64_t (*)[4])(buf + off); off += sz_u_cmask;
    tw->u_key        = (uint16_t  *)(buf + off); off += sz_u_key;
    tw->ord_a        = (uint16_t  *)(buf + off); off += sz_ord;
    tw->ord_b        = (uint16_t  *)(buf + off); off += sz_ord;
    tw->cell_pos     = (uint32_t  *)(buf + off); off += sz_cpos;
    tw->cell_qmask64 = (uint64_t  *)(buf + off); off += sz_cqmask;
    tw->qt_active    = (uint8_t   *)(buf + off); off += sz_qta;
    tw->sel_ids      = (uint32_t (*)[2056])(buf + off);
    memset(tw->ht_gen, 0, sz_ht_gen);
    if (ws_out) *ws_out = (qsa_u8_ws_t *)buf;
    return tw;
}

typedef struct {
    uint32_t n_u;
    uint32_t n_dense_pool;
    uint32_t n_sparse_pool;
    uint32_t n_cells;
    uint32_t n_kt;
    uint32_t active_qt_kt;
    uint32_t total_qt_kt;
} qsa_tw64_plan_t;

/* O(1) generation-tagged hash union + >=96-pool dense/sparse split + 2-pass 8-bit radix sort
 * strictly in L1D/L2 DDR (ZERO VTCM touches!). Packs 64-cell TileWeave KV tiles & qt_active. */
static __attribute__((noinline)) int qsa_tw64_build_plan(
    q4_engine_ctx_t *ctx, uint32_t slot, qsa_tw64_ws_hdr_t *tw,
    uint32_t q_cnt, qsa_tw64_plan_t *out_plan) {
    memset(out_plan, 0, sizeof(*out_plan));
    if (q_cnt == 0u || q_cnt > QSA_TW64_MAX_Q) return Q4_ERR_INVALID_ARG;

    /* 1. Bump 16-bit generation tag (O(1) reset; only zeroes ht_gen once every 65,535 tiles!) */
    uint16_t gen = (uint16_t)(tw->gen + 1u);
    if (gen == 0u) {
        memset(tw->ht_gen, 0, (size_t)tw->ht_cap * sizeof(uint16_t));
        gen = 1u;
    }
    tw->gen = gen;

    const uint32_t ht_mask = tw->ht_cap - 1u;
    uint16_t *ht_gen = tw->ht_gen;
    uint32_t *ht_key = tw->ht_key;
    uint16_t *ht_val = tw->ht_val;
    uint32_t *u_blk  = tw->u_blk;
    uint64_t (*u_cmask)[4] = tw->u_cmask;
    uint32_t n_u = 0u;

    for (uint32_t q = 0u; q < q_cnt; q++) {
        const uint64_t  qbit = 1ULL << q;
        const uint32_t *sels = tw->sel_ids[q];
        const uint32_t  ns   = tw->n_sel[q];
        uint32_t prev_blk = 0xFFFFFFFFu;
        uint32_t prev_u   = 0u;
        for (uint32_t i = 0u; i < ns; i++) {
            const uint32_t pos = sels[i];
            const uint32_t blk = pos >> 2;
            const uint32_t c   = pos & 3u;
            uint32_t u;
            if (blk == prev_blk) {
                u = prev_u;
            } else {
                uint32_t sl = (blk * 2654435761u) & ht_mask;
                for (;;) {
                    if (ht_gen[sl] != gen) {
                        if (n_u >= tw->max_u) return Q4_ERR_CTX_OVERFLOW;
                        u = n_u++;
                        ht_gen[sl] = gen;
                        ht_key[sl] = blk;
                        ht_val[sl] = (uint16_t)u;
                        u_blk[u]      = blk;
                        u_cmask[u][0] = 0ULL;
                        u_cmask[u][1] = 0ULL;
                        u_cmask[u][2] = 0ULL;
                        u_cmask[u][3] = 0ULL;
                        break;
                    }
                    if (ht_key[sl] == blk) {
                        u = (uint32_t)ht_val[sl];
                        break;
                    }
                    sl = (sl + 1u) & ht_mask;
                }
                prev_blk = blk;
                prev_u   = u;
            }
            u_cmask[u][c] |= qbit;
        }
    }
    if (n_u == 0u) return Q4_OK;

    /* 2. >=96-pool dense/sparse reuse split + 16-bit cluster|locality radix keys */
    const uint32_t n_qt = (q_cnt + 7u) >> 3;
    const uint32_t dense_thresh = (n_qt >= 4u) ? (n_qt >> 1) : 2u;
    const int use_pool_split = (n_u >= QSA_TW64_POOL_THRESH && n_qt >= 2u) ? 1 : 0;
    uint16_t *u_key = tw->u_key;
    uint16_t *ord_a = tw->ord_a;
    uint16_t *ord_b = tw->ord_b;
    uint32_t n_dense_pool = 0u, n_sparse_pool = 0u;

    for (uint32_t u = 0u; u < n_u; u++) {
        ord_a[u] = (uint16_t)u;
        const uint64_t bmask = u_cmask[u][0] | u_cmask[u][1] | u_cmask[u][2] | u_cmask[u][3];
        uint32_t qt_mask = 0u;
        for (uint32_t qt = 0u; qt < n_qt; qt++) {
            if (((bmask >> (qt * 8u)) & 0xFFULL) != 0ULL) qt_mask |= (1u << qt);
        }
        const uint32_t pop_qt = (uint32_t)__builtin_popcount(qt_mask);
        if (pop_qt >= dense_thresh) n_dense_pool++;
        else                        n_sparse_pool++;

        if (use_pool_split) {
            uint8_t hi;
            if (pop_qt >= dense_thresh) {
                hi = 0u; /* Dense-reuse pool: shared by >= 50% of query tiles -> pack first! */
            } else if (pop_qt == 1u) {
                hi = (uint8_t)(1u + (uint32_t)__builtin_ctz(qt_mask)); /* 1..8: pure 1-qt clusters */
            } else if (pop_qt == 2u) {
                uint32_t lo_b = (uint32_t)__builtin_ctz(qt_mask);
                uint32_t hi_b = 31u - (uint32_t)__builtin_clz(qt_mask);
                hi = (uint8_t)(9u + (lo_b << 3) + hi_b);               /* 9..72: exact 2-qt pairs */
            } else {
                hi = (uint8_t)(73u + (qt_mask & 0x7Fu));               /* 73..200: 3-qt clusters */
            }
            const uint8_t lo = (uint8_t)((u_blk[u] >> 2) & 0xFFu);     /* DDR cache-line locality */
            u_key[u] = (uint16_t)(((uint16_t)hi << 8) | (uint16_t)lo);
        } else {
            u_key[u] = (uint16_t)(u_blk[u] & 0xFFFFu);
        }
    }

    /* 3. Exact 2-pass 8-bit radix sort strictly in L1D/L2 DDR (1 KiB stack histogram!) */
    uint32_t cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (uint32_t i = 0u; i < n_u; i++) cnt[u_key[ord_a[i]] & 0xFFu]++;
    uint32_t acc = 0u;
    for (uint32_t b = 0u; b < 256u; b++) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
    for (uint32_t i = 0u; i < n_u; i++) {
        uint16_t id = ord_a[i];
        ord_b[cnt[u_key[id] & 0xFFu]++] = id;
    }
    memset(cnt, 0, sizeof(cnt));
    for (uint32_t i = 0u; i < n_u; i++) cnt[(u_key[ord_b[i]] >> 8) & 0xFFu]++;
    acc = 0u;
    for (uint32_t b = 0u; b < 256u; b++) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
    for (uint32_t i = 0u; i < n_u; i++) {
        uint16_t id = ord_b[i];
        ord_a[cnt[(u_key[id] >> 8) & 0xFFu]++] = id;
    }

    /* 4. Optional 4KVP cold-block gather when ring_min_pos > 0 */
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    if (kvp && slot <= Q4_QSA_LAYERS && ctx->qsa_evicted_pages[slot] > 0u) {
        const uint32_t ring_min_pos = ctx->qsa_evicted_pages[slot] * 64u;
        uint32_t *cold_blks = (uint32_t *)ctx->worker_dq;
        if (!cold_blks) return Q4_ERR_INTERNAL;
        uint32_t n_cold = 0u;
        for (uint32_t i = 0u; i < n_u; i++) {
            uint32_t u   = (uint32_t)ord_a[i];
            uint32_t blk = u_blk[u];
            if (blk * 4u >= ring_min_pos) continue;
            if (n_cold >= kvp->gather_cap_blocks || n_cold >= 12288u) return Q4_ERR_CTX_OVERFLOW;
            cold_blks[n_cold] = blk;
            u_blk[u] = (Q4_KV_GATHER_TAG >> 2) | n_cold;
            n_cold++;
        }
        if (n_cold > 0u) {
            int rcf = qsa_kvp_fetch_blocks_chunked(ctx, slot, kvp, cold_blks, n_cold);
            if (rcf != Q4_OK) return rcf;
        }
    }

    /* 5. Pack sorted TileWeave 64-cell KV stream + exact per-(kt, qt) active bitmap */
    uint32_t *cpos  = tw->cell_pos;
    uint64_t *cq64  = tw->cell_qmask64;
    uint32_t n_cells = 0u;
    for (uint32_t i = 0u; i < n_u; i++) {
        const uint32_t u     = (uint32_t)ord_a[i];
        const uint32_t cell0 = u_blk[u] << 2;
        for (uint32_t c = 0u; c < 4u; c++) {
            const uint64_t m64 = u_cmask[u][c];
            if (m64 == 0ULL) continue;
            cpos[n_cells] = cell0 + c;
            cq64[n_cells] = m64;
            n_cells++;
        }
    }
    const uint32_t n_kt = (n_cells + 63u) >> 6;
    uint8_t *qta = tw->qt_active;
    uint32_t act_pairs = 0u;
    for (uint32_t kt = 0u; kt < n_kt; kt++) {
        const uint32_t kv0 = kt * 64u;
        const uint32_t kv1 = (kv0 + 64u <= n_cells) ? (kv0 + 64u) : n_cells;
        uint64_t kt_u = 0ULL;
        for (uint32_t j = kv0; j < kv1; j++) kt_u |= cq64[j];
        for (uint32_t qt = 0u; qt < 8u; qt++) {
            const uint8_t a = (qt < n_qt && ((kt_u >> (qt * 8u)) & 0xFFULL) != 0ULL) ? 1u : 0u;
            qta[(size_t)kt * 8u + qt] = a;
            act_pairs += (uint32_t)a;
        }
    }

    out_plan->n_u           = n_u;
    out_plan->n_dense_pool  = n_dense_pool;
    out_plan->n_sparse_pool = n_sparse_pool;
    out_plan->n_cells       = n_cells;
    out_plan->n_kt          = n_kt;
    out_plan->active_qt_kt  = act_pairs;
    out_plan->total_qt_kt   = n_kt * n_qt;
    return Q4_OK;
}

/* 8T parallel BF16 indexer worker for TileWeave Br <= 64 (4 queries/chunk, 16 chunks/8T = 2/worker!). */
typedef struct {
    q4_engine_ctx_t   *ctx;
    qsa_tw64_ws_hdr_t *tw;
    const uint16_t    *kb_bf16;
    const float       *iq_base;      /* pre_aux_slab or iq_raw + t0*512 */
    const float       *iqnw;
    const int32_t     *pos_3d_sub;
    const float       *rope_cs_sub;  /* optional [q_cnt, 64] (cos, sin) cache */
    uint32_t           iq_stride;    /* 512 (iq_raw) or 1664 (pre_aux_1664) */
    uint32_t           iq_off;       /* 0   (iq_raw) or 1024 (pre_aux_1664) */
    uint32_t           pos_start;
    uint32_t           q_cnt;
    uint32_t           budget;
    uint32_t           dense_max;
    float              eps;
    int                iqnp1;
    int                is_mr;
} qsa_tw64_idx_job_t;

static void qsa_tw64_idx_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_tw64_idx_job_t *j = (const qsa_tw64_idx_job_t *)arg;
    const uint32_t n_q4 = (j->q_cnt + 3u) >> 2;
    uint8_t *wl1 = (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u); /* 49,152 B */
    float        *qi4     = (float        *)(wl1 +     0u); /* [4][512] =  8,192 B */
    uint8_t      *heap_b0 = (uint8_t      *)(wl1 +  8192u); /* 4 x 4224 = 16,896 B */
    float        *sc4     = (float        *)(wl1 + 25088u); /* [4][64]  =  1,024 B */
    float        *rc      = (float        *)(wl1 + 26112u); /* [32]     =    128 B */
    float        *rs      = (float        *)(wl1 + 26240u); /* [32]     =    128 B */
    qsa_bscore_t *heaps[4];
    for (uint32_t q = 0u; q < 4u; q++) heaps[q] = (qsa_bscore_t *)(heap_b0 + (size_t)q * 4224u);

    const uint32_t fast_mult4 = ((j->budget & 3u) == 0u && j->budget <= 2048u) ? 1u : 0u;
    const uint32_t top_k_blks = j->budget >> 2;

    for (uint32_t g = wid; g < n_q4; g += nw) {
        const uint32_t qb     = g * 4u;
        const uint32_t qg_cnt = (qb + 4u <= j->q_cnt) ? 4u : (j->q_cnt - qb);
        uint32_t is_sp[4]   = { 0u, 0u, 0u, 0u };
        uint32_t drop_m[4]  = { 0u, 0u, 0u, 0u };
        uint32_t n_bid_q[4] = { 0u, 0u, 0u, 0u };
        uint32_t tail_q[4]  = { 0u, 0u, 0u, 0u };
        uint32_t width_q[4] = { 0u, 0u, 0u, 0u };
        uint32_t k_cap_q[4] = { 0u, 0u, 0u, 0u };
        uint32_t hsz[4]     = { 0u, 0u, 0u, 0u };
        uint32_t any_sp     = 0u;
        uint32_t n_bid_max  = 0u;

        for (uint32_t q = 0u; q < 4u; q++) {
            float *qiq = qi4 + (size_t)q * 512u;
            if (q >= qg_cnt) {
                memset(qiq, 0, 512u * sizeof(float));
                continue;
            }
            const uint32_t pos  = j->pos_start + qb + q;
            const uint32_t n_kv = pos + 1u;
            if (n_kv <= j->dense_max) {
                uint32_t *dst = j->tw->sel_ids[qb + q];
                for (uint32_t p = 0u; p < n_kv; p++) dst[p] = p;
                j->tw->n_sel[qb + q] = n_kv;
                memset(qiq, 0, 512u * sizeof(float));
                continue;
            }
            is_sp[q] = 1u;
            any_sp   = 1u;
            const uint32_t nb_q = n_kv >> 2;
            const uint32_t tl_q = n_kv & 3u;
            uint32_t wq = j->budget + tl_q;
            if (wq > n_kv) wq = n_kv;
            if (wq > 2052u) wq = 2052u;
            n_bid_q[q] = nb_q;
            tail_q[q]  = tl_q;
            width_q[q] = wq;
            if (fast_mult4 && nb_q > top_k_blks) {
                const uint32_t n_drop = nb_q - top_k_blks;
                if (n_drop < top_k_blks) {
                    drop_m[q]  = 1u;
                    k_cap_q[q] = n_drop;
                } else {
                    drop_m[q]  = 0u;
                    k_cap_q[q] = top_k_blks;
                }
            } else {
                const uint32_t nblks = nb_q + (tl_q ? 1u : 0u);
                uint32_t kcap = ((wq + 3u) >> 2) + 1u;
                if (kcap > 516u)  kcap = 516u;
                if (kcap > nblks) kcap = nblks;
                k_cap_q[q] = kcap;
            }
            if (nb_q > n_bid_max) n_bid_max = nb_q;

            const float *iq_t = j->iq_base + (size_t)(qb + q) * j->iq_stride + j->iq_off;
            const float *rc_use = rc, *rs_use = rs;
            if (j->rope_cs_sub != NULL) {
                rc_use = j->rope_cs_sub + (size_t)(qb + q) * 64u;
                rs_use = rc_use + 32u;
            } else {
                const int32_t pt = j->is_mr ? j->pos_3d_sub[(size_t)(qb + q) * 3u + 0u] : (int32_t)pos;
                const int32_t ph = j->is_mr ? j->pos_3d_sub[(size_t)(qb + q) * 3u + 1u] : (int32_t)pos;
                const int32_t pw = j->is_mr ? j->pos_3d_sub[(size_t)(qb + q) * 3u + 2u] : (int32_t)pos;
                q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, j->ctx->qsa_inv_freq,
                                        pt, ph, pw, j->is_mr, rc, rs, 0);
            }
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                                iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                                j->iqnw, Q4_QSA_IDX_DIM, j->eps, j->iqnp1, 1);
            }
            q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rc_use, rs_use, 0);
        }
        if (!any_sp) continue;

        for (uint32_t b = 0u; b < n_bid_max; b += 64u) {
            const uint32_t nb = (b + 64u <= n_bid_max) ? 64u : (n_bid_max - b);
            const uint16_t *kb_tile = j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM;
#ifdef __hexagon__
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (is_sp[q]) {
                    q4_hvx_qsa_idx_score_4h_bf16_v81(qi4 + (size_t)q * 512u, kb_tile, nb,
                                                     sc4 + (size_t)q * 64u);
                }
            }
#else
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (is_sp[q]) {
                    qsa_idx_score_4h_bf16_scalar(qi4 + (size_t)q * 512u, kb_tile, nb,
                                                 sc4 + (size_t)q * 64u);
                }
            }
#endif
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (!is_sp[q] || b >= n_bid_q[q]) continue;
                const uint32_t nb_q = (b + nb <= n_bid_q[q]) ? nb : (n_bid_q[q] - b);
                const float   *scq  = sc4 + (size_t)q * 64u;
                qsa_bscore_t  *wh   = heaps[q];
                uint32_t       kc   = k_cap_q[q];
                uint32_t       hs   = hsz[q];
                if (drop_m[q]) {
                    for (uint32_t i = 0u; i < nb_q; i++) {
                        qsa_bscore_t cand = { scq[i], b + i };
                        qsa_heap_push_worst(wh, &hs, kc, cand);
                    }
                } else {
                    for (uint32_t i = 0u; i < nb_q; i++) {
                        qsa_bscore_t cand = { scq[i], b + i };
                        qsa_heap_push_or_replace(wh, &hs, kc, cand);
                    }
                }
                hsz[q] = hs;
            }
        }

        for (uint32_t q = 0u; q < qg_cnt; q++) {
            if (!is_sp[q]) continue;
            uint32_t *dst = j->tw->sel_ids[qb + q];
            if (fast_mult4 && drop_m[q]) {
                /* Emit complement of dropped worst blocks in exact ascending order! */
                const qsa_bscore_t *wh = heaps[q];
                const uint32_t hs = hsz[q];
                uint8_t drop_bits[128]; /* max nb_q in drop_m mode <= 2 * 512 = 1024 blks -> 128 B! */
                const uint32_t nb_q = n_bid_q[q];
                const uint32_t n_bytes = (nb_q + 7u) >> 3;
                memset(drop_bits, 0, (n_bytes <= 128u) ? n_bytes : 128u);
                for (uint32_t i = 0u; i < hs; i++) {
                    const uint32_t blk = wh[i].blk;
                    if ((blk >> 3) < 128u) drop_bits[blk >> 3] |= (uint8_t)(1u << (blk & 7u));
                }
                uint32_t out_n = 0u;
                for (uint32_t blk = 0u; blk < nb_q; blk++) {
                    if ((drop_bits[blk >> 3] & (uint8_t)(1u << (blk & 7u))) == 0u) {
                        const uint32_t p0 = blk << 2;
                        dst[out_n++] = p0 + 0u; dst[out_n++] = p0 + 1u;
                        dst[out_n++] = p0 + 2u; dst[out_n++] = p0 + 3u;
                    }
                }
                for (uint32_t c = 0u; c < tail_q[q]; c++) dst[out_n++] = (nb_q << 2) + c;
                j->tw->n_sel[qb + q] = out_n;
            } else {
                if (tail_q[q] != 0u) {
                    qsa_bscore_t cand = { 1e9f, n_bid_q[q] };
                    qsa_heap_push_or_replace(heaps[q], &hsz[q], k_cap_q[q] + (fast_mult4 ? 1u : 0u), cand);
                }
                j->tw->n_sel[qb + q] = qsa_idx_finalize_sel_512(
                    heaps[q], hsz[q], n_bid_q[q], tail_q[q], width_q[q], dst);
            }
        }
    }
}

/* 8T parallel HVX TileWeave fallback worker (used when HMX is off, FP16/BF16 KV, or host-ref). */
typedef struct {
    const q4_engine_ctx_t   *ctx;
    qsa_u8_ws_t             *ws;
    const qsa_tw64_ws_hdr_t *tw;
    const float             *q_heads;
    const float             *q_full;
    const uint16_t          *gate_f16;
    const float             *v_center;
    float                   *gated_all;
    uint32_t                 slot;
    uint32_t                 q_cnt;
    uint32_t                 n_cells;
    uint32_t                 n_kt;
    float                    scale;
} qsa_tw64_hvx_job_t;

static void qsa_tw64_hvx_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_tw64_hvx_job_t *j = (const qsa_tw64_hvx_job_t *)arg;
    const uint32_t n_qt    = (j->q_cnt + 7u) >> 3;
    const uint32_t n_tiles = 2u * n_qt;
    qsa_u8_wslot_t *sl     = &j->ws->w[wid];
#ifdef __hexagon__
    const int use_k8_vrmpy = (!j->ctx->host_kv_load_fn &&
                              (j->ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
                               j->ctx->state->kv_format == Q4_KV_FMT_INT8_SYM));
#endif

    for (uint32_t task = wid; task < n_tiles; task += nw) {
        const uint32_t qt     = task >> 1;
        const uint32_t kh     = task & 1u;
        const uint32_t qt_off = qt * 8u;
        const uint32_t sub_q  = (qt_off + 8u <= j->q_cnt) ? 8u : (j->q_cnt - qt_off);
        qsa_u8_wslot_reset(sl, sub_q);
#ifdef __hexagon__
        uint32_t q_q8_mask = 0u;
#endif
        for (uint32_t kt = 0u; kt < j->n_kt; kt++) {
            if (!j->tw->qt_active[(size_t)kt * 8u + qt]) continue;
            const uint32_t kv0 = kt * 64u;
            const uint32_t kv1 = (kv0 + 64u <= j->n_cells) ? (kv0 + 64u) : j->n_cells;
            uint32_t grp_pos[4];
            uint8_t  grp_m8[4];
            uint32_t gcnt = 0u;
            for (uint32_t ci = kv0; ci <= kv1; ci++) {
                if (ci < kv1) {
                    const uint8_t m8 = (uint8_t)((j->tw->cell_qmask64[ci] >> qt_off) & 0xFFULL);
                    if (m8 != 0u) {
                        grp_pos[gcnt] = j->tw->cell_pos[ci];
                        grp_m8[gcnt]  = m8;
                        gcnt++;
                    }
                }
                if (gcnt == 4u || (ci == kv1 && gcnt > 0u)) {
#ifdef __hexagon__
                    const int8_t *k4_i8[4] = { NULL, NULL, NULL, NULL };
                    float k4_sc[4][4] __attribute__((aligned(16)));
                    uint32_t k8_mask = 0u, f32_mask = 0u;
                    for (uint32_t c = 0u; c < gcnt; c++) {
                        if (use_k8_vrmpy && qsa_kv_load_v_and_k8_ptr(j->ctx, j->slot, grp_pos[c], kh,
                                                                     j->v_center, &k4_i8[c], k4_sc[c],
                                                                     sl->v4[c])) {
                            k8_mask |= (1u << c);
                        } else {
                            qsa_kv_load_head(j->ctx, j->slot, grp_pos[c], kh, j->v_center,
                                             sl->k4[c], sl->v4[c], 0);
                            f32_mask |= (1u << c);
                        }
                    }
#else
                    for (uint32_t c = 0u; c < gcnt; c++) {
                        qsa_kv_load_head(j->ctx, j->slot, grp_pos[c], kh, j->v_center,
                                         sl->k4[c], sl->v4[c], 0);
                    }
#endif
                    for (uint32_t q = 0u; q < sub_q; q++) {
                        uint32_t cmask = 0u;
                        for (uint32_t c = 0u; c < gcnt; c++) {
                            if ((grp_m8[c] >> q) & 1u) cmask |= (1u << c);
                        }
                        if (cmask == 0u) continue;
#ifdef __hexagon__
                        const uint32_t cm_k8  = cmask & k8_mask;
                        const uint32_t cm_f32 = cmask & f32_mask;
                        if (cm_k8) {
                            if (!(q_q8_mask & (1u << q))) {
                                const float *qh = j->q_heads + (size_t)(qt_off + q) * 4096u + (size_t)kh * 2048u;
                                q4_qsa_quant_q8_g64_8h(qh, j->scale, &sl->qq_i8[q][0][0], sl->qd_sc[q]);
                                q_q8_mask |= (1u << q);
                            }
                            q4_qsa_k8_blk4_arg_t ba;
                            ba.qq_8x256    = &sl->qq_i8[q][0][0];
                            ba.qd_sc_32    = sl->qd_sc[q];
                            ba.k4_i8[0]    = k4_i8[0];
                            ba.k4_i8[1]    = k4_i8[1];
                            ba.k4_i8[2]    = k4_i8[2];
                            ba.k4_i8[3]    = k4_i8[3];
                            ba.k4_sc_16    = &k4_sc[0][0];
                            ba.v4_256      = &sl->v4[0][0];
                            ba.ml_buf_512b = sl->ml[q];
                            ba.acc_8x256   = &sl->acc[q][0][0];
                            ba.cmask_4bit  = cm_k8;
                            q4_hvx_qsa_gqa8_k8_blk4_vrmpy_step_v81(&ba);
                        }
                        if (cm_f32) {
                            const float *qh = j->q_heads + (size_t)(qt_off + q) * 4096u + (size_t)kh * 2048u;
                            qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cm_f32,
                                               sl->ml[q], &sl->acc[q][0][0]);
                        }
#else
                        const float *qh = j->q_heads + (size_t)(qt_off + q) * 4096u + (size_t)kh * 2048u;
                        qsa_gqa8_blk4_step(qh, sl->k4, sl->v4, j->scale, cmask,
                                           sl->ml[q], &sl->acc[q][0][0]);
#endif
                    }
                    gcnt = 0u;
                }
            }
        }
        /* Finalize normalization + sigmoid output gate for all sub_q queries in this (qt, kh) tile */
        for (uint32_t q = 0u; q < sub_q; q++) {
            float *got = j->gated_all + (size_t)(qt_off + q) * 4096u + (size_t)kh * 2048u;
            for (uint32_t h = 0u; h < 8u; h++) {
                float ls = sl->ml[q][8u + h];
                float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                float *dst = got + (size_t)h * 256u;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else if (j->gate_f16 != NULL) {
                    const uint16_t *gh16 = j->gate_f16 + (size_t)(qt_off + q) * 4096u
                                         + (size_t)(kh * 8u + h) * 256u;
#ifdef __hexagon__
                    q4_hvx_qsa_gated_out_f16g_v81(dst, sl->acc[q][h], gh16, inv_l, 256u);
#else
                    for (uint32_t d = 0u; d < 256u; d++) {
                        dst[d] = (sl->acc[q][h][d] * inv_l) * qsa_sigmoid(q4_f16_to_f32_bits(gh16[d]));
                    }
#endif
                } else {
                    const float *gh = j->q_full + (size_t)(qt_off + q) * 8192u
                                    + (size_t)(kh * 8u + h) * 512u + 256u;
                    qsa_apply_gate_256(dst, sl->acc[q][h], gh, inv_l);
                }
            }
        }
    }
}

/* Execute TileWeave Br <= 64 attention: Wave-11B HMX (G=64 + vlut16 K3 + VTCM o_acc) with 8T HVX fallback! */
static __attribute__((noinline)) int qsa_tw64_exec_attn(
    q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, const qsa_tw64_ws_hdr_t *tw,
    const qsa_tw64_plan_t *plan, uint32_t slot, uint32_t q_cnt,
    const float *q_heads, const float *q_full, const uint16_t *gate_f16,
    const float *v_center, float scale, uint32_t step_flags, float *gated_all) {
    if (plan->n_cells == 0u) {
        memset(gated_all, 0, (size_t)q_cnt * 4096u * sizeof(float));
        return Q4_OK;
    }
#ifdef __hexagon__
    if ((step_flags & Q4_STEP_FLAG_USE_HMX) && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        q_cnt >= 8u && plan->n_cells > 0u) {
        qsa_sparse_slab_t tw_sp;
        memset(&tw_sp, 0, sizeof(tw_sp));
        tw_sp.tw_qmask64   = tw->cell_qmask64;
        tw_sp.tw_qt_active = tw->qt_active;
        if (qsa_attn_hmx_run_core_sp(ctx, ws, slot, q_heads, q_full, gate_f16,
                                     v_center, gated_all, 0u, q_cnt, scale,
                                     tw->cell_pos, NULL, plan->n_cells,
                                     NULL, NULL, NULL, &tw_sp, 0, step_flags) == Q4_OK) {
            return Q4_OK;
        }
    }
#else
    (void)step_flags;
#endif
    qsa_tw64_hvx_job_t hj;
    hj.ctx       = ctx;
    hj.ws        = ws;
    hj.tw        = tw;
    hj.q_heads   = q_heads;
    hj.q_full    = q_full;
    hj.gate_f16  = gate_f16;
    hj.v_center  = v_center;
    hj.gated_all = gated_all;
    hj.slot      = slot;
    hj.q_cnt     = q_cnt;
    hj.n_cells   = plan->n_cells;
    hj.n_kt      = plan->n_kt;
    hj.scale     = scale;
    if (q4_session_n_workers(ctx->sess) > 1u && ((q_cnt + 7u) >> 3) * 2u > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_tw64_hvx_worker, &hj);
    } else {
        qsa_tw64_hvx_worker(&hj, 0u, 1u);
    }
    return Q4_OK;
}

/* D3 entry for q4_qsa_layer_impl (<= 6 reg args -> 0 stack bloat!): runs Br in [8..64] TileWeave! */
static __attribute__((noinline)) int qsa_prefill_tileweave64_group(
    q4_engine_ctx_t *ctx, uint32_t layer_id_bk, uint32_t pos_start,
    uint32_t t0_qcnt, const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t layer_id  = layer_id_bk & 0xFFFFu;
    const uint32_t batch_k   = (layer_id_bk >> 16) & 0xFFu;
    const uint32_t hmx_flags = ((layer_id_bk & (1u << 24)) ? Q4_STEP_FLAG_USE_HMX : 0u)
                             | ((layer_id_bk & (1u << 25)) ? Q4_STEP_FLAG_NOP_PERTURB : 0u);
    const int      is_nomut  = (layer_id_bk & (1u << 26)) ? 1 : 0;
    const uint32_t t0        = t0_qcnt & 0xFFFFu;
    const uint32_t q_cnt     = (t0_qcnt >> 16) & 0xFFu;
    if (q_cnt == 0u || q_cnt > QSA_TW64_MAX_Q) return Q4_ERR_INVALID_ARG;

    const uint32_t slot      = (uint32_t)ctx->qsa_slot[layer_id];
    q4_qsa_idx_state_t *ix   = &ctx->qsa_idx[slot];
    const float eps          = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale        = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                             ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget    = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                             ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr          = (pos_3d != NULL);
    const int iqnp1          = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM]);
    const int iknp1          = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM]);

    float *qsa_scr           = ctx->buf_hc_u;
    const float *iqnw        = qsa_scr + 512u;
    const float *iknw        = qsa_scr + 640u;
    const float *v_center    = ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER].data
                             ? (qsa_scr + 768u) : NULL;
    const float *iq_raw      = ctx->buf_tmp_a + (size_t)batch_k * 1024u;
    const float *ik_raw      = ctx->buf_tmp_a + (size_t)batch_k * 1536u;

    const uint32_t max_n_kv  = pos_start + t0 + q_cnt;
    const uint32_t n_blks_h  = (max_n_kv + 3u) >> 2;
    qsa_u8_ws_t *ws = NULL;
    qsa_tw64_ws_hdr_t *tw = qsa_ensure_tw64_ws(ctx, n_blks_h, &ws);
    if (!tw || !ws) return 1; /* Pre-mutation decline (0 state touched -> safe fallback!) */
    if (ctx->loop_extra_pass && !qsa_idx_ready_bf16(ix, max_n_kv >> 2)) return 1;

    uint64_t ic0 = q4_read_pcycles();
    if (!ctx->loop_extra_pass) {
        int rc_a = qsa_idx_append_batch(ctx, slot, pos_start + t0, q_cnt,
                                        ik_raw + (size_t)t0 * Q4_QSA_IDX_DIM,
                                        iknw, eps, iknp1,
                                        pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL, is_mr);
        if (rc_a != Q4_OK) return rc_a;
    }
    if (!qsa_idx_ready_bf16(ix, max_n_kv >> 2)) return Q4_ERR_INTERNAL;

    qsa_tw64_idx_job_t ij;
    ij.ctx         = ctx;
    ij.tw          = tw;
    ij.kb_bf16     = ix->ix_pooled_bf16;
    ij.iq_base     = iq_raw + (size_t)t0 * 512u;
    ij.iqnw        = iqnw;
    ij.pos_3d_sub  = pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL;
    ij.rope_cs_sub = NULL;
    ij.iq_stride   = 512u;
    ij.iq_off      = 0u;
    ij.pos_start   = pos_start + t0;
    ij.q_cnt       = q_cnt;
    ij.budget      = budget;
    ij.dense_max   = qsa_dense_exact_max_nkv(budget);
    ij.eps         = eps;
    ij.iqnp1       = iqnp1;
    ij.is_mr       = is_mr;
    if (q4_session_n_workers(ctx->sess) > 1u && ((q_cnt + 3u) >> 2) > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_tw64_idx_worker, &ij);
    } else {
        qsa_tw64_idx_worker(&ij, 0u, 1u);
    }

    qsa_tw64_plan_t plan;
    int rcp = qsa_tw64_build_plan(ctx, slot, tw, q_cnt, &plan);
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
    if (rcp != Q4_OK) return rcp;

    if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
        for (uint32_t q = 0u; q < q_cnt; q++) {
            q4_dfly2_record_qsa_sel(ctx, layer_id, t0 + q, tw->sel_ids[q], tw->n_sel[q], is_nomut);
        }
    }

    uint64_t ac0 = q4_read_pcycles();
    int rca = qsa_tw64_exec_attn(ctx, ws, tw, &plan, slot, q_cnt,
                                 ctx->buf_tmp_b + (size_t)t0 * 4096u,
                                 ctx->buf_qkvz  + (size_t)t0 * 8192u,
                                 NULL, v_center, scale, hmx_flags,
                                 ctx->buf_tmp_c + (size_t)t0 * 4096u);
    if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    return rca;
}

/* K1 (llama.cpp#34650/#34660): Exact N-way sorted block union for T in [2..7] split-KV sparse decode! */
static __attribute__((noinline)) uint32_t qsa_build_union_n_blocks(
    qsa_u8_ws_t *ws, const uint32_t *n_sel, uint32_t q_cnt) {
    uint32_t idx[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    uint32_t n_ublk = 0u;
    for (;;) {
        uint32_t min_blk = 0xFFFFFFFFu;
        for (uint32_t q = 0u; q < q_cnt; q++) {
            if (idx[q] < n_sel[q]) {
                uint32_t b = ws->sel_ids[q][idx[q]] >> 2;
                if (b < min_blk) min_blk = b;
            }
        }
        if (min_blk == 0xFFFFFFFFu) break;
        uint32_t mask4 = 0u;
        for (uint32_t q = 0u; q < q_cnt; q++) {
            while (idx[q] < n_sel[q] && (ws->sel_ids[q][idx[q]] >> 2) == min_blk) {
                uint32_t c = ws->sel_ids[q][idx[q]] & 3u;
                mask4 |= (1u << (c * 8u + q));
                idx[q]++;
            }
        }
        if (n_ublk < 4128u) {
            ws->ublks[n_ublk].blk_id = min_blk;
            ws->ublks[n_ublk].mask4  = mask4;
            n_ublk++;
        }
    }
    return n_ublk;
}

/* K1 Batched T<=4 Split-KV Sparse QSA Decode (1x 8T BF16 idx + 1x 8T Split-KV dealt HVX PV!).
 * Replaces 4x serial qsa_attn_dispatch_fast barriers in qsa_idx_prefill_q4_group and accelerates T=2..4! */
static __attribute__((noinline)) int qsa_decode_splitkv_t4_sparse(
    q4_engine_ctx_t *ctx, uint32_t layer_id_bk, uint32_t pos_start,
    uint32_t t0_qcnt, const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t layer_id = layer_id_bk & 0xFFFFu;
    const uint32_t batch_k  = (layer_id_bk >> 16) & 0xFFu;
    const int      is_nomut = (layer_id_bk & (1u << 26)) ? 1 : 0;
    const uint32_t t0       = t0_qcnt & 0xFFFFu;
    const uint32_t q_cnt    = (t0_qcnt >> 16) & 0xFFu;
    if (q_cnt < 2u || q_cnt > 4u) return 1; /* Pre-mutation decline */

    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return 1; /* Pre-mutation decline (0 state touched -> safe fallback!) */

    const uint32_t slot    = (uint32_t)ctx->qsa_slot[layer_id];
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const float eps        = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale      = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                           ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget  = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                           ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr        = (pos_3d != NULL);
    const int iqnp1        = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM]);
    const int iknp1        = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM]);

    float *qsa_scr         = ctx->buf_hc_u;
    const float *iqnw      = qsa_scr + 512u;
    const float *iknw      = qsa_scr + 640u;
    const float *v_center  = ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER].data
                           ? (qsa_scr + 768u) : NULL;
    float *rope_c          = qsa_scr + 1856u;
    float *rope_s          = qsa_scr + 1888u;
    const float *iq_raw    = ctx->buf_tmp_a + (size_t)batch_k * 1024u;
    const float *ik_raw    = ctx->buf_tmp_a + (size_t)batch_k * 1536u;

    uint64_t ic0 = q4_read_pcycles();
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    const uint32_t n_bid_shared = (pos_start + t0) >> 2;
    if (!ext40_on && !qsa_idx_ready_bf16(ix, n_bid_shared)) return 1; /* Pre-mutation decline */

    for (uint32_t q = 0u; q < q_cnt; q++) {
        uint32_t t   = t0 + q;
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        float *qiq = ws->qi8[q];
        const float *iq_t = iq_raw + (size_t)t * 512u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rope_c, rope_s, 0);
        for (uint32_t ih = 0u; ih < 4u; ih++) {
            q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                            iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                            iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
        }
        q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rope_c, rope_s, 0);
    }
    for (uint32_t q = q_cnt; q < 8u; q++) memset(ws->qi8[q], 0, 512u * sizeof(float));

    uint32_t k_cap_max = ((budget + 7u) >> 2) + 1u;
    if (k_cap_max > 516u) k_cap_max = 516u;
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t mhsz[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    qsa_idx_bf16_q8_job_t q8j;
    memset(&q8j, 0, sizeof(q8j));
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    if (ext40_on && n_bid_shared > 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        uint8_t *vbuf[2] = { vtcm->qsa.idx_scratch, vtcm->qsa.idx_scratch + 262144u };
        const uint64_t slot_va64 = kvp->idx_ext40_vaddr + (uint64_t)slot * kvp->idx_layer_stride_b;
        const uint32_t nb0 = (n_bid_shared < 1024u) ? n_bid_shared : 1024u;
        q4_vtcm_preload_drain(ctx);
        (void)q4_dma_copy_async_1d_va64(dma, 0u, vbuf[0], slot_va64, nb0 * 256u, 1);
        for (uint32_t c0 = 0u; c0 < n_bid_shared; c0 += 1024u) {
            const uint32_t cur  = (c0 >> 10) & 1u;
            const uint32_t c_nb = (c0 + 1024u <= n_bid_shared) ? 1024u : (n_bid_shared - c0);
            (void)q4_dma_wait_all(dma);
            if (c0 + 1024u < n_bid_shared) {
                const uint32_t nxt  = cur ^ 1u;
                const uint32_t n_nb = (c0 + 2048u <= n_bid_shared) ? 1024u : (n_bid_shared - (c0 + 1024u));
                (void)q4_dma_copy_async_1d_va64(dma, nxt, vbuf[nxt],
                                                slot_va64 + (uint64_t)(c0 + 1024u) * 256ULL,
                                                n_nb * 256u, 1);
            }
            q8j.ws = ws; q8j.kb_bf16 = (const uint16_t *)vbuf[cur];
            q8j.n_bid = c_nb; q8j.k_cap = k_cap_max; q8j.blk_base = c0; q8j.in_vtcm = 1; q8j.n_q = q_cnt;
            q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
            for (uint32_t q = 0u; q < q_cnt; q++) {
                for (uint32_t w = 0u; w < nw; w++) {
                    const qsa_bscore_t *wheap = ws->wheaps[w][q];
                    uint32_t wh = q8j.out_hsz[q][w];
                    for (uint32_t i = 0u; i < wh; i++) {
                        qsa_heap_push_or_replace(ws->mheaps[q], &mhsz[q], k_cap_max, wheap[i]);
                    }
                }
            }
        }
    } else
#endif
    if (n_bid_shared > 0u) {
        q8j.ws = ws; q8j.kb_bf16 = ix->ix_pooled_bf16;
        q8j.n_bid = n_bid_shared; q8j.k_cap = k_cap_max; q8j.blk_base = 0u; q8j.in_vtcm = 0; q8j.n_q = q_cnt;
        q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
    }

    uint32_t n_sel[4] = { 0u, 0u, 0u, 0u };
    for (uint32_t q = 0u; q < q_cnt; q++) {
        uint32_t t     = t0 + q;
        uint32_t pos   = pos_start + t;
        uint32_t n_kv  = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        if (!ctx->loop_extra_pass) {
            int rc = qsa_idx_append(ctx, slot, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                    iknw, eps, iknp1, pt, ph, pw, is_mr);
            if (rc != Q4_OK) return rc;
        }
        uint32_t n_bid  = n_kv >> 2;
        uint32_t tail   = n_kv & 3u;
        uint32_t n_blks = n_bid + (tail ? 1u : 0u);
        uint32_t k_cap  = ((width + 3u) >> 2) + 1u;
        if (k_cap > 516u) k_cap = 516u;
        if (k_cap > n_blks) k_cap = n_blks;

        uint32_t hsz = 0u;
        if (ext40_on) {
            for (uint32_t i = 0u; i < mhsz[q]; i++) {
                qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, ws->mheaps[q][i]);
            }
        } else {
            for (uint32_t w = 0u; w < nw; w++) {
                const qsa_bscore_t *wheap = ws->wheaps[w][q];
                uint32_t wh = q8j.out_hsz[q][w];
                for (uint32_t i = 0u; i < wh; i++) {
                    qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, wheap[i]);
                }
            }
        }
        const float *qiq = ws->qi8[q];
        for (uint32_t b = n_bid_shared; b < n_bid; b++) {
            float sc_b = 0.0f;
            const uint16_t *kb_ptr = (ext40_on && ix->ext40_rec_blk[b & 3u] == b)
                                   ? ix->ext40_rec_bf16[b & 3u]
                                   : (ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM);
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, kb_ptr, 1u, &sc_b);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, kb_ptr, 1u, &sc_b);
#endif
            qsa_bscore_t cand = { sc_b, b };
            qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, cand);
        }
        if (tail != 0u) {
            float sc_dead = 0.0f;
#ifdef __hexagon__
            q4_hvx_qsa_idx_score_4h_bf16_v81(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#else
            qsa_idx_score_4h_bf16_scalar(qiq, ix->ix_dead_bf16, 1u, &sc_dead);
#endif
            qsa_bscore_t cand = { sc_dead + 1e9f, n_bid };
            qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, cand);
        }
        n_sel[q] = qsa_idx_finalize_sel_512(ws->tmp_heap, hsz, n_bid, tail, width, ws->sel_ids[q]);
    }
    uint32_t n_ublk = qsa_build_union_n_blocks(ws, n_sel, q_cnt);
    if (kvp && ctx->qsa_evicted_pages[slot] > 0u) {
        int rcf = qsa_kvp_prepare_ublks_cold(ctx, slot, ws->ublks, n_ublk);
        if (rcf != Q4_OK) return rcf;
    }
    if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
        for (uint32_t q = 0u; q < q_cnt; q++) {
            q4_dfly2_record_qsa_sel(ctx, layer_id, t0 + q, ws->sel_ids[q], n_sel[q], is_nomut);
        }
    }
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;

    uint64_t ac0 = q4_read_pcycles();
    uint32_t nw_per_kh = (nw >= 4u && n_ublk >= 8u) ? (nw >> 1) : 1u;
    if (nw_per_kh > 4u) nw_per_kh = 4u;
    qsa_u8_splitk_job_t sj;
    sj.ctx            = ctx;
    sj.ws             = ws;
    sj.q_heads_t0     = ctx->buf_tmp_b + (size_t)t0 * 4096u;
    sj.v_center       = v_center;
    sj.ublks          = ws->ublks;
    sj.tree_attn_mask = NULL;
    sj.slot           = slot;
    sj.q_cnt          = q_cnt;
    sj.n_blks         = n_ublk;
    sj.dense_pos0     = pos_start + t0;
    sj.nw_per_kh      = nw_per_kh;
    sj.scale          = scale;
    q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
    qsa_u8_merge_and_gate(ws,
                          ctx->buf_qkvz  + (size_t)t0 * 8192u,
                          ctx->buf_tmp_c + (size_t)t0 * 4096u,
                          q_cnt, nw_per_kh);
    if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    return Q4_OK;
}

#ifndef __hexagon__
/* Host-ref verifier for TileWeave Br=64 (O(1) gen-tagged hash union + 2-pass radix sort +
 * >=96-pool dense/sparse split + simulated HMX / HVX parity)! */
int q4_qsa_tileweave64_host_verify(
    q4_engine_ctx_t *ctx, uint32_t layer_id,
    const float *pre_q, const float *pre_aux_1664,
    uint32_t pos_start, uint32_t batch_k, const int32_t *pos_3d,
    int use_hmx_sim, float *gated_all_out,
    qsa_tw64_verify_stats_t *out_stats) {
    if (!ctx || !ctx->state || !ctx->worker_dq || !pre_q || !pre_aux_1664 || !gated_all_out ||
        layer_id >= Q4_MAX_LAYERS_TOTAL || batch_k == 0u || batch_k > QSA_TW64_MAX_Q) {
        return Q4_ERR_INVALID_ARG;
    }
    const int8_t slot_i = ctx->qsa_slot[layer_id];
    if (slot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t slot = (uint32_t)slot_i;

    const q4_tensor_view_t *w_qn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q_NORM];
    const q4_tensor_view_t *w_kn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_K_NORM];
    const q4_tensor_view_t *w_iqn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM];
    const q4_tensor_view_t *w_ik  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_PROJ];
    const q4_tensor_view_t *w_ikn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM];
    const q4_tensor_view_t *w_vc  = &ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER];
    const float eps    = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale  = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                       ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr    = (pos_3d != NULL) ? 1 : 0;
    float qnw[256], knw[256], iqnw[128], iknw[128], vc_buf[512];
    q4_tensor_load_f32(w_qn,  qnw,  256u);
    q4_tensor_load_f32(w_kn,  knw,  256u);
    q4_tensor_load_f32(w_iqn, iqnw, 128u);
    const float *v_center = NULL;
    if (w_vc->data) { q4_tensor_load_f32(w_vc, vc_buf, 512u); v_center = vc_buf; }
    const int qnp1  = qsa_norm_p1(ctx, w_qn);
    const int knp1  = qsa_norm_p1(ctx, w_kn);
    const int iqnp1 = qsa_norm_p1(ctx, w_iqn);

    float *qh_buf = (float *)qsa_alloc_128((size_t)batch_k * 4096u * sizeof(float));
    if (!qh_buf) return Q4_ERR_INTERNAL;
    float rc_buf[32], rs_buf[32], k_tmp[512];
    for (uint32_t t = 0u; t < batch_k; t++) {
        const uint32_t pos = pos_start + t;
        const int32_t pt = is_mr ? pos_3d[(size_t)t * 3u + 0u] : (int32_t)pos;
        const int32_t ph = is_mr ? pos_3d[(size_t)t * 3u + 1u] : (int32_t)pos;
        const int32_t pw = is_mr ? pos_3d[(size_t)t * 3u + 2u] : (int32_t)pos;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr, rc_buf, rs_buf, 0);
        const float *aux = pre_aux_1664 + (size_t)t * 1664u;
        for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
            q4_rms_norm_f32(k_tmp + (size_t)kh * 256u, aux + (size_t)kh * 256u, knw, 256u, eps, knp1, 0);
            q4_rope_neox_apply_f32(k_tmp + (size_t)kh * 256u, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_buf, rs_buf, 0);
        }
        int rc_s = qsa_kv_store(ctx, slot, pos, k_tmp, aux + 512u, v_center, 0);
        if (rc_s != Q4_OK) { free(qh_buf); return rc_s; }
        const float *pq = pre_q + (size_t)t * 8192u;
        for (uint32_t h = 0u; h < Q4_QSA_HEADS_Q; h++) {
            float *dst = qh_buf + (size_t)t * 4096u + (size_t)h * 256u;
            q4_rms_norm_f32(dst, pq + (size_t)h * 512u, qnw, 256u, eps, qnp1, 0);
            q4_rope_neox_apply_f32(dst, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_buf, rs_buf, 0);
        }
    }
    if (w_ik->data && w_ikn->data) {
        q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
        int rc_ix = qsa_idx_append_batch_ex(ctx, slot, pos_start, batch_k,
                                            pre_aux_1664 + 1536u, 1664u, 1,
                                            iknw, eps, qsa_norm_p1(ctx, w_ikn), pos_3d, is_mr, NULL);
        if (rc_ix != Q4_OK) { free(qh_buf); return rc_ix; }
    }
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const uint32_t max_n_kv = pos_start + batch_k;
    if (!qsa_idx_ready_bf16(ix, max_n_kv >> 2)) { free(qh_buf); return Q4_ERR_INTERNAL; }

    qsa_u8_ws_t *ws = NULL;
    qsa_tw64_ws_hdr_t *tw = qsa_ensure_tw64_ws(ctx, (max_n_kv + 3u) >> 2, &ws);
    if (!tw || !ws) { free(qh_buf); return Q4_ERR_INTERNAL; }

    qsa_tw64_idx_job_t ij;
    ij.ctx = ctx; ij.tw = tw; ij.kb_bf16 = ix->ix_pooled_bf16;
    ij.iq_base = pre_aux_1664; ij.iqnw = iqnw; ij.pos_3d_sub = pos_3d;
    ij.rope_cs_sub = NULL; ij.iq_stride = 1664u; ij.iq_off = 1024u;
    ij.pos_start = pos_start; ij.q_cnt = batch_k; ij.budget = budget;
    ij.dense_max = qsa_dense_exact_max_nkv(budget); ij.eps = eps;
    ij.iqnp1 = iqnp1; ij.is_mr = is_mr;
    qsa_tw64_idx_worker(&ij, 0u, 1u);

    qsa_tw64_plan_t plan;
    int rcp = qsa_tw64_build_plan(ctx, slot, tw, batch_k, &plan);
    if (rcp != Q4_OK) { free(qh_buf); return rcp; }
    if (out_stats) {
        out_stats->n_unique_blks      = plan.n_u;
        out_stats->n_dense_pool       = plan.n_dense_pool;
        out_stats->n_sparse_pool      = plan.n_sparse_pool;
        out_stats->n_cells            = plan.n_cells;
        out_stats->n_kv_tiles         = plan.n_kt;
        out_stats->active_qt_kt_pairs = plan.active_qt_kt;
        out_stats->total_qt_kt_pairs  = plan.total_qt_kt;
        out_stats->gen_after          = tw->gen;
    }

    int rc;
    if (use_hmx_sim) {
        qsa_sparse_slab_t tw_sp;
        memset(&tw_sp, 0, sizeof(tw_sp));
        tw_sp.tw_qmask64   = tw->cell_qmask64;
        tw_sp.tw_qt_active = tw->qt_active;
        rc = qsa_attn_hmx_run_core_host_sp(ctx, slot, qh_buf, pre_q, NULL, v_center,
                                           0u, batch_k, scale,
                                           tw->cell_pos, NULL, plan.n_cells,
                                           NULL, NULL, NULL, &tw_sp, 0, gated_all_out);
    } else {
        rc = qsa_tw64_exec_attn(ctx, ws, tw, &plan, slot, batch_k,
                                qh_buf, pre_q, NULL, v_center, scale, 0u, gated_all_out);
    }
    free(qh_buf);
    return rc;
}
#endif

/* Wave 1K/150 BUG-2: Tree-Masked Union-8 Dense QSA Attention (K <= 8).
 * Reads prefix KV cells [0..pos_start) ONCE across all K tree queries and applies exact
 * per-query ancestor masks ctx->tree.attn_mask[0..K-1] to tree suffix [pos_start..pos_start+K-1]! */
static __attribute__((noinline)) int qsa_attn_tree_dense_union8_run(
    q4_engine_ctx_t *ctx, uint32_t slot_bk, uint32_t pos_start,
    float scale, const float *v_center) {
    const uint32_t slot    = slot_bk & 0xFFFFu;
    const uint32_t batch_k = slot_bk >> 16;
    if (batch_k == 0u || batch_k > 8u) return Q4_ERR_INVALID_ARG;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    const uint32_t nw      = q4_session_n_workers(ctx->sess);
    const uint32_t n_blks  = (pos_start + batch_k + 3u) >> 2;
    uint32_t nw_per_kh     = (nw >= 4u && n_blks >= 8u) ? (nw >> 1) : 1u;
    if (nw_per_kh > 4u) nw_per_kh = 4u;

    qsa_u8_splitk_job_t sj;
    sj.ctx            = ctx;
    sj.ws             = ws;
    sj.q_heads_t0     = ctx->buf_tmp_b;
    sj.v_center       = v_center;
    sj.ublks          = NULL;
    sj.tree_attn_mask = ctx->tree.attn_mask;
    sj.slot           = slot;
    sj.q_cnt          = batch_k;
    sj.n_blks         = n_blks;
    sj.dense_pos0     = pos_start;
    sj.nw_per_kh      = nw_per_kh;
    sj.scale          = scale;
    q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
    qsa_u8_merge_and_gate(ws, ctx->buf_qkvz, ctx->buf_tmp_c, batch_k, nw_per_kh);
    return Q4_OK;
}

/* Wave 1K/150 BUG-2: Tree-Masked Union-8 Sparse QSA Attention (pos_start > budget, K <= 8).
 * 1) Single 8T BF16 indexer pass over shared prefix [0..pos_start) for all K tree queries.
 * 2) Exact top-512 prefix finalize + exact ancestor tree suffix [pos_start..pos_start+K-1].
 * 3) Exact deduplicated sorted union of R=4 KV blocks with per-cell 8-bit masks.
 * 4) Single 8T split-K pass reading + K8V4-dequantizing each unique KV block ONCE! */
static __attribute__((noinline)) int qsa_attn_tree_sparse_union8_run(
    q4_engine_ctx_t *ctx, uint32_t layer_id_bk, uint32_t pos_start,
    const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t layer_id = layer_id_bk & 0xFFFFu;
    const uint32_t batch_k  = (layer_id_bk >> 16) & 0xFFu;
    if (batch_k == 0u || batch_k > 8u) return Q4_ERR_INVALID_ARG;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;

    const uint32_t slot = (uint32_t)ctx->qsa_slot[layer_id];
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const float eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale   = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                        ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr     = (pos_3d != NULL);
    const int iqnp1     = qsa_norm_p1(ctx, &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM]);

    float *qsa_scr        = ctx->buf_hc_u;
    const float *iqnw     = qsa_scr + 512u;
    const float *v_center = ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER].data
                          ? (qsa_scr + 768u) : NULL;
    float *rope_c         = qsa_scr + 1856u;
    float *rope_s         = qsa_scr + 1888u;
    const float *iq_raw   = ctx->buf_tmp_a + (size_t)batch_k * 1024u;

    uint64_t ic0 = q4_read_pcycles();
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    const uint32_t n_bid_c  = pos_start >> 2;
    const uint32_t tail_c   = pos_start & 3u;
    const uint32_t n_blks_c = n_bid_c + (tail_c ? 1u : 0u);
    if (!ext40_on && !qsa_idx_ready_bf16(ix, n_bid_c)) return Q4_ERR_INTERNAL;

    uint32_t width_c = budget + tail_c;
    if (width_c > pos_start) width_c = pos_start;
    if (width_c > 2052u) width_c = 2052u;
    uint32_t k_cap = ((width_c + 3u) >> 2) + 1u;
    if (k_cap > 516u) k_cap = 516u;
    if (k_cap > n_blks_c) k_cap = n_blks_c;

    /* 1. Prepare qi8[0..batch_k-1][4][128] using each tree node's exact depth position! */
    for (uint32_t q = 0u; q < batch_k; q++) {
        const uint32_t pos = pos_start + (uint32_t)ctx->tree.depth[q];
        const int32_t pt = is_mr ? pos_3d[q * 3u + 0u] : (int32_t)pos;
        const int32_t ph = is_mr ? pos_3d[q * 3u + 1u] : (int32_t)pos;
        const int32_t pw = is_mr ? pos_3d[q * 3u + 2u] : (int32_t)pos;
        float *qiq = ws->qi8[q];
        const float *iq_t = iq_raw + (size_t)q * 512u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rope_c, rope_s, 0);
        for (uint32_t ih = 0u; ih < 4u; ih++) {
            q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                            iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                            iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
        }
        q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rope_c, rope_s, 0);
    }
    for (uint32_t q = batch_k; q < 8u; q++) {
        memset(ws->qi8[q], 0, 512u * sizeof(float));
    }

    /* 2. Single 8T BF16 indexer pass over [0..n_bid_c) for all K tree queries */
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t mhsz[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    qsa_idx_bf16_q8_job_t q8j;
    memset(&q8j, 0, sizeof(q8j));
    if (n_bid_c > 0u && k_cap > 0u) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        if (ext40_on) {
            q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
            q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
            uint8_t *vbuf[2] = { vtcm->qsa.idx_scratch, vtcm->qsa.idx_scratch + 262144u };
            const uint64_t slot_va64 = kvp->idx_ext40_vaddr + (uint64_t)slot * kvp->idx_layer_stride_b;
            const uint32_t nb0 = (n_bid_c < 1024u) ? n_bid_c : 1024u;
            q4_vtcm_preload_drain(ctx);
            (void)q4_dma_copy_async_1d_va64(dma, 0u, vbuf[0], slot_va64, nb0 * 256u, 1);
            for (uint32_t c0 = 0u; c0 < n_bid_c; c0 += 1024u) {
                const uint32_t cur  = (c0 >> 10) & 1u;
                const uint32_t c_nb = (c0 + 1024u <= n_bid_c) ? 1024u : (n_bid_c - c0);
                (void)q4_dma_wait_all(dma);
                if (c0 + 1024u < n_bid_c) {
                    const uint32_t nxt  = cur ^ 1u;
                    const uint32_t n_nb = (c0 + 2048u <= n_bid_c) ? 1024u : (n_bid_c - (c0 + 1024u));
                    (void)q4_dma_copy_async_1d_va64(dma, nxt, vbuf[nxt],
                                                    slot_va64 + (uint64_t)(c0 + 1024u) * 256ULL,
                                                    n_nb * 256u, 1);
                }
                q8j.ws       = ws;
                q8j.kb_bf16  = (const uint16_t *)vbuf[cur];
                q8j.n_bid    = c_nb;
                q8j.k_cap    = k_cap;
                q8j.blk_base = c0;
                q8j.in_vtcm  = 1;
                q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
                for (uint32_t q = 0u; q < batch_k; q++) {
                    for (uint32_t w = 0u; w < nw; w++) {
                        const qsa_bscore_t *wheap = ws->wheaps[w][q];
                        uint32_t wh = q8j.out_hsz[q][w];
                        for (uint32_t i = 0u; i < wh; i++) {
                            qsa_heap_push_or_replace(ws->mheaps[q], &mhsz[q], k_cap, wheap[i]);
                        }
                    }
                }
            }
        } else
#endif
        {
            q8j.ws       = ws;
            q8j.kb_bf16  = ix->ix_pooled_bf16;
            q8j.n_bid    = n_bid_c;
            q8j.k_cap    = k_cap;
            q8j.blk_base = 0u;
            q8j.in_vtcm  = 0;
            q4_pool_dispatch(ctx->sess, qsa_idx_bf16_q8_worker, &q8j);
        }
    }

    /* 3. Finalize prefix top-512 + append exact ancestor tree suffix for q = 0..batch_k-1 */
    uint32_t n_sel[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    for (uint32_t q = 0u; q < batch_k; q++) {
        uint32_t out_n = 0u;
        if (n_blks_c > 0u && k_cap > 0u) {
            uint32_t hsz = 0u;
            if (ext40_on) {
                for (uint32_t i = 0u; i < mhsz[q]; i++) {
                    qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, ws->mheaps[q][i]);
                }
            } else if (n_bid_c > 0u) {
                for (uint32_t w = 0u; w < nw; w++) {
                    const qsa_bscore_t *wheap = ws->wheaps[w][q];
                    uint32_t wh = q8j.out_hsz[q][w];
                    for (uint32_t i = 0u; i < wh; i++) {
                        qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, wheap[i]);
                    }
                }
            }
            if (tail_c != 0u) {
                float sc_dead = 0.0f;
#ifdef __hexagon__
                q4_hvx_qsa_idx_score_4h_bf16_v81(ws->qi8[q], ix->ix_dead_bf16, 1u, &sc_dead);
#else
                qsa_idx_score_4h_bf16_scalar(ws->qi8[q], ix->ix_dead_bf16, 1u, &sc_dead);
#endif
                qsa_bscore_t cand = { sc_dead + 1e9f, n_bid_c };
                qsa_heap_push_or_replace(ws->tmp_heap, &hsz, k_cap, cand);
            }
            out_n = qsa_idx_finalize_sel_512(ws->tmp_heap, hsz, n_bid_c, tail_c, width_c, ws->sel_ids[q]);
        }
        const uint8_t amask = ctx->tree.attn_mask[q];
        for (uint32_t j = 0u; j <= q; j++) {
            if ((amask >> j) & 1u) {
                ws->sel_ids[q][out_n++] = pos_start + j;
            }
        }
        n_sel[q] = out_n;
        if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
            const int is_nomut = (layer_id_bk & (1u << 26)) ? 1 : 0;
            q4_dfly2_record_qsa_sel(ctx, layer_id, q, ws->sel_ids[q], out_n, is_nomut);
        }
    }

    uint32_t n_ublk = qsa_build_union8_blocks(ws, n_sel);
    if (kvp && ctx->qsa_evicted_pages[slot] > 0u) {
        int rcf = qsa_kvp_prepare_ublks_cold(ctx, slot, ws->ublks, n_ublk);
        if (rcf != Q4_OK) return rcf;
    }
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;

    /* 4. Single 8T split-K union-block attention pass (1x KV read + K8V4 dequant!) */
    uint64_t ac0 = q4_read_pcycles();
    uint32_t nw_per_kh = (nw >= 4u && n_ublk >= 8u) ? (nw >> 1) : 1u;
    if (nw_per_kh > 4u) nw_per_kh = 4u;
    qsa_u8_splitk_job_t sj;
    sj.ctx            = ctx;
    sj.ws             = ws;
    sj.q_heads_t0     = ctx->buf_tmp_b;
    sj.v_center       = v_center;
    sj.ublks          = ws->ublks;
    sj.tree_attn_mask = NULL;
    sj.slot           = slot;
    sj.q_cnt          = batch_k;
    sj.n_blks         = n_ublk;
    sj.dense_pos0     = pos_start;
    sj.nw_per_kh      = nw_per_kh;
    sj.scale          = scale;
    q4_pool_dispatch(ctx->sess, qsa_u8_splitk_worker, &sj);
    qsa_u8_merge_and_gate(ws, ctx->buf_qkvz, ctx->buf_tmp_c, batch_k, nw_per_kh);
    if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    return Q4_OK;
}


static void qsa_attn_dispatch_fast(q4_engine_ctx_t *ctx, uint32_t slot,
                                   const float *q_heads, const float *q_full,
                                   const float *v_center, const uint32_t *sel_ids,
                                   uint32_t n_sel, float scale, float *gated_out) {
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t nw_per_kh = 1u;
    if (nw >= 4u && n_sel >= 16u) {
        nw_per_kh = nw >> 1;
        if (nw_per_kh > 4u) nw_per_kh = 4u;
        if (nw_per_kh > (n_sel >> 3)) nw_per_kh = (n_sel >= 16u) ? (n_sel >> 3) : 1u;
        if (nw_per_kh < 1u) nw_per_kh = 1u;
    }
    qsa_attn_split_job_t sj;
    sj.ctx = ctx; sj.slot = slot; sj.q_heads = q_heads; sj.v_center = v_center;
    sj.sel_ids = sel_ids; sj.n_sel = n_sel; sj.scale = scale; sj.nw_per_kh = nw_per_kh;
    q4_pool_dispatch(ctx->sess, qsa_attn_split_worker, &sj);

    /* Exact associative online-softmax merge across nw_per_kh chunks per head. */
    float merged[256] __attribute__((aligned(128)));
    for (uint32_t kh = 0u; kh < 2u; kh++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            const uint32_t h = kh * 8u + j;
            const float *gh = q_full + (size_t)h * 512u + 256u;
            float *dst = gated_out + (size_t)h * 256u;
            if (nw_per_kh == 1u) {
                const float *pw = ctx->worker_dq + (size_t)kh * 12288u;
                float ls = pw[2056u + j];
                float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else {
                    const float *ac = pw + (size_t)j * 256u;
                    qsa_apply_gate_256(dst, ac, gh, inv_l);
                }
                continue;
            }
            float gm = -FLT_MAX;
            for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                const float *pw = ctx->worker_dq + (size_t)(kh * nw_per_kh + sub) * 12288u;
                float mm = pw[2048u + j];
                float ls = pw[2056u + j];
                if (ls > 0.0f && mm > gm) gm = mm;
            }
            if (gm == -FLT_MAX) {
                memset(dst, 0, 256u * sizeof(float));
                continue;
            }
            float gl = 0.0f;
            memset(merged, 0, sizeof(merged));
            for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                const float *pw = ctx->worker_dq + (size_t)(kh * nw_per_kh + sub) * 12288u;
                float mm = pw[2048u + j];
                float ls = pw[2056u + j];
                if (ls <= 0.0f || mm == -FLT_MAX) continue;
                float w = (mm == gm) ? 1.0f : expf(mm - gm);
                gl += ls * w;
                const float *ac = pw + (size_t)j * 256u;
#ifdef __hexagon__
                q4_hvx_vec_axpy_f32_v81(merged, ac, w, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) merged[d] += w * ac[d];
#endif
            }
            float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else {
                qsa_apply_gate_256(dst, merged, gh, inv_l);
            }
        }
    }
}

static void qsa_attn_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_job_t *j = (const qsa_attn_job_t *)arg;
    const uint32_t per = (Q4_QSA_HEADS_Q + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_QSA_HEADS_Q) return;
    const uint32_t h1 = (h0 + per < Q4_QSA_HEADS_Q) ? (h0 + per) : Q4_QSA_HEADS_Q;

    float k_tmp[256] __attribute__((aligned(128)));
    float v_tmp[256] __attribute__((aligned(128)));
    float acc[256]   __attribute__((aligned(128)));

    for (uint32_t h = h0; h < h1; h++) {
        const uint32_t kh = h >> 3; /* GQA 8:1 */
        const float *qh = j->q_heads + (size_t)h * 256u;
        const float *gh = j->q_full  + (size_t)h * 512u + 256u;
        float m_max = -FLT_MAX;
        float l_sum = 0.0f;
        memset(acc, 0, sizeof(acc));

        for (uint32_t m = 0u; m < j->n_sel; m++) {
            uint32_t cell = j->sel_ids ? j->sel_ids[m] : m;
            qsa_kv_load_head(j->ctx, j->slot, cell, kh, j->v_center, k_tmp, v_tmp, j->use_ref);
            float dot = 0.0f;
#ifdef __hexagon__
            if (!j->use_ref && ((uintptr_t)qh & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(qh, k_tmp, 256u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * k_tmp[d];
            }
            float s = dot * j->scale;
            if (isnan(s)) continue; /* B4: skip NaN tile score instead of poisoning softmax */
            if (s > m_max) {
                float e_prev = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - s);
                l_sum = l_sum * e_prev + 1.0f;
                for (uint32_t d = 0u; d < 256u; d++) acc[d] = acc[d] * e_prev + v_tmp[d];
                m_max = s;
            } else if (m_max != -FLT_MAX) {
                float p = expf(s - m_max);
                l_sum += p;
                for (uint32_t d = 0u; d < 256u; d++) acc[d] += p * v_tmp[d];
            }
        }
        /* B4: guard empty-tile / zero / non-finite denominator against 0/0 NaN */
        float inv_l = (j->n_sel > 0u && l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        float *dst = j->gated_out + (size_t)h * 256u;
        if (inv_l == 0.0f) {
            memset(dst, 0, 256u * sizeof(float));
        } else {
#ifdef __hexagon__
            if (!j->use_ref) {
                q4_hvx_qsa_gated_out_f32_v81(dst, acc, gh, inv_l, 256u);
            } else
#endif
            for (uint32_t d = 0u; d < 256u; d++) {
                dst[d] = (acc[d] * inv_l) * qsa_sigmoid(gh[d]);
            }
        }
    }
}

/* Arm 21b (§3.2): 8-thread register-fused QSA Q/K RMSNorm-256 + NeoX RoPE-64 + KV store!
 * Out-of-line helper keeps q4_qsa_layer_forward stack frame strictly <= 512 B. */
typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *q_full;
    float           *q_heads;
    float           *k_raw;
    const float     *v_raw;
    const float     *qnw;
    const float     *knw;
    const float     *v_center;
    const float     *rope_cs; /* [batch_k, 64]: first 32 cos, next 32 sin */
    uint32_t         slot;
    uint32_t         pos_start;
    uint32_t         batch_k;
    uint32_t         tail_min_pos;
    float            eps;
    int              qnp1;
    int              knp1;
    int              use_ref;
    int              fuse_kv;
    int              err_rc;
} qsa_qk_norm_rope_job_t;

static void qsa_qk_norm_rope_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_qk_norm_rope_job_t *j = (qsa_qk_norm_rope_job_t *)arg;
#ifdef __hexagon__
    if (j->fuse_kv) {
        /* K2 (MobiInfer#540): 17 tasks/tok = 16 Q heads + 1 fused K(RMSNorm+RoPE+K8)+V(V4/V8)+F16_tail!
         * Eliminates 2nd q4_pool_dispatch barrier AND k_raw DDR writeback/reload! */
        const uint32_t stride_h = Q4_QSA_HEADS_Q + 1u;
        const uint32_t total    = j->batch_k * stride_h;
        for (uint32_t task = wid; task < total; task += nw) {
            const uint32_t t  = task / stride_h;
            const uint32_t hi = task - t * stride_h;
            const float *rc = j->rope_cs + (size_t)t * 64u;
            const float *rs = rc + 32u;
            if (hi < Q4_QSA_HEADS_Q) {
                const float *src = j->q_full  + (size_t)t * 8192u + (size_t)hi * 512u;
                float       *dst = j->q_heads + (size_t)t * 4096u + (size_t)hi * 256u;
                if (j->qnp1) q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(dst, src, j->qnw, rc, rs, j->eps);
                else         q4_hvx_rmsnorm_neox_rope_256_f32_v81(dst, src, j->qnw, rc, rs, j->eps);
            } else {
                int rc_st = qsa_kv_store_fused_k_v(
                    j->ctx, j->slot, j->pos_start + t,
                    j->k_raw + (size_t)t * 512u,
                    j->v_raw + (size_t)t * 512u,
                    j->knw, rc, rs, j->eps, j->knp1, j->v_center,
                    j->tail_min_pos, 0);
                if (rc_st != Q4_OK) {
                    int expected = Q4_OK;
                    __atomic_compare_exchange_n(&j->err_rc, &expected, rc_st, 0,
                                                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
                }
            }
        }
        return;
    }
#endif
    const uint32_t total = j->batch_k * (Q4_QSA_HEADS_Q + Q4_QSA_HEADS_KV);
    for (uint32_t task = wid; task < total; task += nw) {
        const uint32_t t  = task / (Q4_QSA_HEADS_Q + Q4_QSA_HEADS_KV);
        const uint32_t hi = task - t * (Q4_QSA_HEADS_Q + Q4_QSA_HEADS_KV);
        const float *rc = j->rope_cs + (size_t)t * 64u;
        const float *rs = rc + 32u;
        if (hi < Q4_QSA_HEADS_Q) {
            const float *src = j->q_full  + (size_t)t * 8192u + (size_t)hi * 512u;
            float       *dst = j->q_heads + (size_t)t * 4096u + (size_t)hi * 256u;
#ifdef __hexagon__
            if (!j->use_ref) {
                if (j->qnp1) q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(dst, src, j->qnw, rc, rs, j->eps);
                else         q4_hvx_rmsnorm_neox_rope_256_f32_v81(dst, src, j->qnw, rc, rs, j->eps);
                continue;
            }
#endif
            q4_rms_norm_f32(dst, src, j->qnw, 256u, j->eps, j->qnp1, j->use_ref);
            q4_rope_neox_apply_f32(dst, 1u, 256u, Q4_QSA_ROTARY_DIM, rc, rs, j->use_ref);
        } else {
            const uint32_t kh = hi - Q4_QSA_HEADS_Q;
            float *dk = j->k_raw + (size_t)t * 512u + (size_t)kh * 256u;
#ifdef __hexagon__
            if (!j->use_ref) {
                if (j->knp1) q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(dk, dk, j->knw, rc, rs, j->eps);
                else         q4_hvx_rmsnorm_neox_rope_256_f32_v81(dk, dk, j->knw, rc, rs, j->eps);
                continue;
            }
#endif
            q4_rms_norm_f32(dk, dk, j->knw, 256u, j->eps, j->knp1, j->use_ref);
            q4_rope_neox_apply_f32(dk, 1u, 256u, Q4_QSA_ROTARY_DIM, rc, rs, j->use_ref);
        }
    }
}

/* Wave 3B (Q1): 8T parallel qsa_kv_store (4-token contiguous slices -> 0 false sharing!). */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         slot;
    uint32_t         pos_start;
    uint32_t         batch_k;
    uint32_t         tail_min_pos;
    const float     *k_raw;
    const float     *v_raw;
    const float     *v_center;
    int              use_ref;
    int              err_rc;
} qsa_kv_store_batch_job_t;

static void qsa_kv_store_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_kv_store_batch_job_t *j = (qsa_kv_store_batch_job_t *)arg;
    const uint32_t tpw = (((j->batch_k + nw - 1u) / nw) + 3u) & ~3u;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->batch_k) return;
    const uint32_t t1  = (t0 + tpw < j->batch_k) ? (t0 + tpw) : j->batch_k;
    for (uint32_t t = t0; t < t1; t++) {
        int rc = qsa_kv_store_ex(j->ctx, j->slot, j->pos_start + t,
                                 j->k_raw + (size_t)t * 512u,
                                 j->v_raw + (size_t)t * 512u,
                                 j->v_center, j->use_ref, j->tail_min_pos, 0);
        if (rc != Q4_OK) {
            int expected = Q4_OK;
            __atomic_compare_exchange_n(&j->err_rc, &expected, rc, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            return;
        }
    }
}

static __attribute__((noinline)) int qsa_qk_norm_rope_kv_run(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t batch_k,
    uint32_t pos_start, const int32_t *pos_3d, const uint8_t *tree_depth,
    const float *q_full, float *q_heads, float *k_raw, const float *v_raw,
    const float *qnw, const float *knw, const float *v_center,
    float *rope_cs_buf, float eps, int qnp1, int knp1, int use_ref) {
    const int is_mr = (pos_3d != NULL);
    for (uint32_t t = 0u; t < batch_k; t++) {
        uint32_t pos = tree_depth ? (pos_start + (uint32_t)tree_depth[t]) : (pos_start + t);
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
        float *rc = rope_cs_buf + (size_t)t * 64u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rc, rc + 32u, use_ref);
    }
    const uint32_t end_pos = pos_start + batch_k;
    int can_fuse_kv = 0;
#ifdef __hexagon__
    if (!use_ref && !ctx->loop_extra_pass && !ctx->host_kv_store_fn &&
        (ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
         ctx->state->kv_format == Q4_KV_FMT_INT8_SYM)) {
        if (slot < Q4_QSA_LAYERS) (void)qsa_ensure_fp16_tail(ctx);
        can_fuse_kv = 1;
    }
#endif
    qsa_qk_norm_rope_job_t qj;
    qj.ctx          = ctx;
    qj.q_full       = q_full;
    qj.q_heads      = q_heads;
    qj.k_raw        = k_raw;
    qj.v_raw        = v_raw;
    qj.qnw          = qnw;
    qj.knw          = knw;
    qj.v_center     = v_center;
    qj.rope_cs      = rope_cs_buf;
    qj.slot         = slot;
    qj.pos_start    = pos_start;
    qj.batch_k      = batch_k;
    qj.tail_min_pos = (end_pos > Q4_QSA_FP16_TAIL_W) ? (end_pos - Q4_QSA_FP16_TAIL_W) : 0u;
    qj.eps          = eps;
    qj.qnp1         = qnp1;
    qj.knp1         = knp1;
    qj.use_ref      = use_ref;
    qj.fuse_kv      = can_fuse_kv;
    qj.err_rc       = Q4_OK;
    if (!use_ref && q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_qk_norm_rope_worker, &qj);
    } else {
        qsa_qk_norm_rope_worker(&qj, 0u, 1u);
    }
    if (can_fuse_kv) {
        if (qj.err_rc == Q4_OK && slot < Q4_QSA_LAYERS &&
            end_pos > ctx->qsa_fp16_tail_high_pos[slot]) {
            ctx->qsa_fp16_tail_high_pos[slot] = end_pos;
        }
        return qj.err_rc;
    }
    if (ctx->loop_extra_pass) {
        ctx->loop_qsa_k_tmp   = k_raw;
        ctx->loop_qsa_v_tmp   = v_raw;
        ctx->loop_qsa_pos0    = pos_start;
        ctx->loop_qsa_batch_k = batch_k;
        return Q4_OK;
    }
    if (!ctx->host_kv_store_fn && !use_ref && batch_k > 1u &&
        q4_session_n_workers(ctx->sess) > 1u) {
        if (slot < Q4_QSA_LAYERS) (void)qsa_ensure_fp16_tail(ctx);
        qsa_kv_store_batch_job_t kj;
        kj.ctx          = ctx;
        kj.slot         = slot;
        kj.pos_start    = pos_start;
        kj.batch_k      = batch_k;
        kj.tail_min_pos = (end_pos > Q4_QSA_FP16_TAIL_W) ? (end_pos - Q4_QSA_FP16_TAIL_W) : 0u;
        kj.k_raw        = k_raw;
        kj.v_raw        = v_raw;
        kj.v_center     = v_center;
        kj.use_ref      = use_ref;
        kj.err_rc       = Q4_OK;
        q4_pool_dispatch(ctx->sess, qsa_kv_store_batch_worker, &kj);
        if (kj.err_rc == Q4_OK && slot < Q4_QSA_LAYERS &&
            end_pos > ctx->qsa_fp16_tail_high_pos[slot]) {
            ctx->qsa_fp16_tail_high_pos[slot] = end_pos;
        }
        return kj.err_rc;
    }
    for (uint32_t t = 0u; t < batch_k; t++) {
        int rc = qsa_kv_store(ctx, slot, pos_start + t,
                              k_raw + (size_t)t * 512u,
                              v_raw + (size_t)t * 512u,
                              v_center, use_ref);
        if (rc != Q4_OK) return rc;
    }
    return Q4_OK;
}

/* #1037: 8T parallel HVX NT-source copy/de-interleave for OP=16(DENSE_BATCHED) QSA! */
typedef struct {
    const float *pre_q;
    const float *pre_aux;
    float       *q_full;
    float       *k_raw;
    float       *v_raw;
    float       *iq_raw;
    float       *ik_raw;
    uint32_t     batch_k;
    int          use_hvx_nt;
} qsa_dense_copy_job_t;

static void qsa_dense_copy_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_dense_copy_job_t *j = (const qsa_dense_copy_job_t *)arg;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        const float *sq = j->pre_q   + (size_t)t * 8192u;
        const float *sa = j->pre_aux + (size_t)t * 1664u;
        float       *dq = j->q_full  + (size_t)t * 8192u;
        float       *dk = j->k_raw   + (size_t)t * 512u;
        float       *dv = j->v_raw   + (size_t)t * 512u;
        float       *di = j->iq_raw  + (size_t)t * 512u;
        float       *dx = j->ik_raw  + (size_t)t * 128u;
#ifdef __hexagon__
        if (j->use_hvx_nt) {
            q4_hvx_memcpy_128b_nt_src_v81(dq, sq,         256u);
            q4_hvx_memcpy_128b_nt_src_v81(dk, sa +    0u,  16u);
            q4_hvx_memcpy_128b_nt_src_v81(dv, sa +  512u,  16u);
            q4_hvx_memcpy_128b_nt_src_v81(di, sa + 1024u,  16u);
            q4_hvx_memcpy_128b_nt_src_v81(dx, sa + 1536u,   4u);
            continue;
        }
#endif
        memcpy(dq, sq,         8192u * sizeof(float));
        memcpy(dk, sa +    0u,  512u * sizeof(float));
        memcpy(dv, sa +  512u,  512u * sizeof(float));
        memcpy(di, sa + 1024u,  512u * sizeof(float));
        memcpy(dx, sa + 1536u,  128u * sizeof(float));
    }
}

/* =========================================================================
 * QSA Layer Forward (Trunk layers 3,7,..,39 & MTP layer 40)
 * ========================================================================= */

static int q4_qsa_layer_impl(q4_engine_ctx_t *ctx, uint32_t layer_id,
                             const float *x_in,
                             const float *pre_q, const float *pre_aux_1664,
                             uint32_t batch_k, uint32_t pos_start, const int32_t *pos_3d,
                             uint32_t step_flags, float *y_out, float *o_gated_out,
                             q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_MAX_LAYERS_TOTAL || batch_k == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (pre_q != NULL) {
        if (!pre_aux_1664 || !o_gated_out || batch_k > ctx->max_batch_k) {
            return Q4_ERR_INVALID_ARG;
        }
    } else if (!x_in || !y_out) {
        return Q4_ERR_INVALID_ARG;
    }
    int8_t slot_i = ctx->qsa_slot[layer_id];
    if (slot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t slot = (uint32_t)slot_i;

    const q4_tensor_view_t *w_q   = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q];
    const q4_tensor_view_t *w_k   = &ctx->layer_t[layer_id][Q4_TID_ATTN_K];
    const q4_tensor_view_t *w_v   = &ctx->layer_t[layer_id][Q4_TID_ATTN_V];
    const q4_tensor_view_t *w_qn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q_NORM];
    const q4_tensor_view_t *w_kn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_K_NORM];
    const q4_tensor_view_t *w_o   = &ctx->layer_t[layer_id][Q4_TID_ATTN_OUTPUT];
    const q4_tensor_view_t *w_iq  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_PROJ];
    const q4_tensor_view_t *w_ik  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_PROJ];
    const q4_tensor_view_t *w_iqn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM];
    const q4_tensor_view_t *w_ikn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM];
    const q4_tensor_view_t *w_vc  = &ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER];

    if (!ctx->buf_hc_u) return Q4_ERR_NOT_INIT;
    if (!pre_q && (!w_q->data || !w_k->data || !w_v->data)) return Q4_ERR_NOT_INIT;
    if (!o_gated_out && !w_o->data) return Q4_ERR_NOT_INIT;

    if (x_in) {
        q4_dbg_emit(ctx, 0u, layer_id, "qsa_in",
                    x_in + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                    Q4_HIDDEN_SIZE * sizeof(float));
    }

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int nomut   = ((step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) && slot < Q4_QSA_LAYERS) ? 1 : 0;
    if (!ctx->loop_extra_pass && slot < Q4_QSA_LAYERS &&
        pos_start < ctx->qsa_fp16_tail_high_pos[slot]) {
        q4_qsa_fp16_tail_invalidate_from(ctx, slot, pos_start);
    }
    const int tree_active = (ctx->tree.active && nomut && !ctx->loop_extra_pass &&
                             batch_k == (uint32_t)ctx->tree.k && batch_k <= 8u) ? 1 : 0;
    if (ctx->state->qsa_k_idx_pending != 0ULL) {
        q4_dcache_invalidate((const void *)(uintptr_t)ctx->state->qsa_k_idx_pending,
                             sizeof(q4_kv_paging_desc_t));
    }
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    /* Arm 28a (K=128): Pre-evict oldest ring pages BEFORE KV write whenever batch_k exceeds
     * verify_runway_toks (64), preventing physical ring wraparound over live hot tokens! */
    if (kvp && !nomut && !ctx->loop_extra_pass && slot <= Q4_QSA_LAYERS) {
        const uint32_t ring_pages = kvp->ring_cap_toks >> 6;
        const uint32_t need_pages = (pos_start + batch_k + 63u) >> 6;
        if (need_pages > ctx->qsa_evicted_pages[slot] + ring_pages) {
            int rce0 = qsa_kvp_evict_to(ctx, slot, need_pages - ring_pages);
            if (rce0 != Q4_OK) return rce0;
        }
    }
    const uint32_t ring_min_pos = (kvp && slot <= Q4_QSA_LAYERS)
                                ? (ctx->qsa_evicted_pages[slot] * 64u) : 0u;
    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                      ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr = (pos_3d != NULL);

    /* 1. Projections: q_full[K, 8192], k[K, 512], v[K, 512] */
    uint64_t c0 = q4_read_pcycles();
    float *q_full = ctx->buf_qkvz;  /* [K, 8192] */
    float *k_raw  = ctx->buf_tmp_a; /* [K, 512] */
    float *v_raw  = ctx->buf_tmp_a + (size_t)batch_k * 512u; /* [K, 512] */
    float *iq_raw = ctx->buf_tmp_a + (size_t)batch_k * 1024u; /* [K, 512] */
    float *ik_raw = ctx->buf_tmp_a + (size_t)batch_k * 1536u; /* [K, 128] */

#ifdef __hexagon__
    /* Arm 21b (§3.2): Single FWHT+Q8(x_in) reused across ALL 5 projections (w_q/w_k/w_v/w_ik/w_iq),
     * consuming any pre-kicked w_q uDMA AND overlapping whole-tensor uDMA of w_k/w_v! */
    int did_qkv_fast = 0;
    const int8_t  *xq_shared = NULL;
    const float   *xd_shared = NULL;
    const int32_t *xs_shared = NULL;
    if (!pre_q && !use_ref && !ctx->dma_busy_moe && batch_k < 16u &&
        batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf &&
        w_q->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_k->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_v->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        ((uintptr_t)w_k->data & 127u) == 0u &&
        ((uintptr_t)w_v->data & 127u) == 0u &&
        w_q->k_cols == w_k->k_cols && w_q->k_cols == w_v->k_cols &&
        w_q->fwht_block_size == w_k->fwht_block_size &&
        w_q->fwht_block_size == w_v->fwht_block_size &&
        w_q->fwht_seed == w_k->fwht_seed && w_q->fwht_seed == w_v->fwht_seed &&
        (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
        (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (w_v->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        size_t kb = ((512u + 31u) >> 5) * q4_tile32_bytes(w_k->qtype, w_k->k_cols);
        size_t vb = ((512u + 31u) >> 5) * q4_tile32_bytes(w_v->qtype, w_v->k_cols);
        if (vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            kb > 0u && kb <= (size_t)vtcm->moe.expert_buf_bytes &&
            vb > 0u && vb <= (size_t)vtcm->moe.expert_buf_bytes) {
            /* Quantize x_in ONCE (overlapping any pre-kicked w_q uDMA from q4_engine.c!) */
            q4_prepare_act_t32_g64(ctx, w_q, x_in, batch_k, step_flags,
                                   &xq_shared, &xd_shared, &xs_shared, 0);
            q4_linear_t32_prequant_f32(ctx, w_q, 0u, 8192u,
                                       xq_shared, xd_shared, xs_shared,
                                       batch_k, step_flags, q_full, 8192u);
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0], w_k->data, (uint32_t)kb, 1) == Q4_OK) {
                (void)q4_dma_wait_all(dma);
                int v_ok = (q4_dma_copy_async_1d(dma, 1u, vtcm->moe.expert_buf[1], w_v->data, (uint32_t)vb, 1) == Q4_OK);
                q4_linear_vtcm_t32_prequant(ctx, w_k, vtcm->moe.expert_buf[0], 512u,
                                            xq_shared, xd_shared, xs_shared, batch_k, step_flags, k_raw, 512u);
                if (v_ok) {
                    (void)q4_dma_wait_all(dma);
                    q4_linear_vtcm_t32_prequant(ctx, w_v, vtcm->moe.expert_buf[1], 512u,
                                                xq_shared, xd_shared, xs_shared, batch_k, step_flags, v_raw, 512u);
                } else {
                    q4_linear_vtcm_t32_prequant(ctx, w_v, w_v->data, 512u,
                                                xq_shared, xd_shared, xs_shared, batch_k, step_flags, v_raw, 512u);
                }
                did_qkv_fast = 1;
            } else {
                q4_linear_t32_prequant_f32(ctx, w_k, 0u, 512u,
                                           xq_shared, xd_shared, xs_shared,
                                           batch_k, step_flags, k_raw, 512u);
                q4_linear_t32_prequant_f32(ctx, w_v, 0u, 512u,
                                           xq_shared, xd_shared, xs_shared,
                                           batch_k, step_flags, v_raw, 512u);
                did_qkv_fast = 1;
            }
        }
    }
#endif
    if (pre_q) {
        /* Wave-13C (#1037): 8T parallel HVX NT-read copy of pre_q [K, 8192] & pre_aux_1664 [K, 1664].
         * After this dispatch, pre_q & pre_aux_1664 are never read again (o_gated_out aliasing-safe!). */
        qsa_dense_copy_job_t cj;
        cj.pre_q      = pre_q;
        cj.pre_aux    = pre_aux_1664;
        cj.q_full     = q_full;
        cj.k_raw      = k_raw;
        cj.v_raw      = v_raw;
        cj.iq_raw     = iq_raw;
        cj.ik_raw     = ik_raw;
        cj.batch_k    = batch_k;
        cj.use_hvx_nt = (!use_ref &&
                         (((uintptr_t)q_full | (uintptr_t)pre_q | (uintptr_t)pre_aux_1664 |
                           (uintptr_t)k_raw | (uintptr_t)v_raw | (uintptr_t)iq_raw |
                           (uintptr_t)ik_raw) & 127u) == 0u) ? 1 : 0;
        if (batch_k > 1u && q4_session_n_workers(ctx->sess) > 1u) {
            q4_pool_dispatch(ctx->sess, qsa_dense_copy_worker, &cj);
        } else {
            qsa_dense_copy_worker(&cj, 0u, 1u);
        }
    } else
#ifdef __hexagon__
    if (!did_qkv_fast)
#endif
    {
        if (batch_k >= 4u) {
            const q4_tensor_view_t *w_qkv_arr[3] = { w_q, w_k, w_v };
            const uint32_t          r_qkv_arr[3] = { 8192u, 512u, 512u };
            float                  *y_qkv_arr[3] = { q_full, k_raw, v_raw };
            const uint32_t          s_qkv_arr[3] = { 8192u, 512u, 512u };
            q4_linear_multi_shared_x(ctx, 3u, w_qkv_arr, r_qkv_arr, y_qkv_arr, s_qkv_arr,
                                     x_in, batch_k, step_flags);
        } else {
            q4_linear_f32(ctx, w_q, x_in, batch_k, 0u, 8192u, step_flags, q_full, 8192u);
            q4_linear_f32(ctx, w_k, x_in, batch_k, 0u, 512u,  step_flags, k_raw,  512u);
            q4_linear_f32(ctx, w_v, x_in, batch_k, 0u, 512u,  step_flags, v_raw,  512u);
        }
    }

    /* #363: Carve 128B-aligned scratch from dead ctx->buf_hc_u (>= K * 32 KiB, 128B-aligned)
     * instead of allocating local arrays on the FastRPC ring thread stack (<= 512 B frame!). */
    float *qsa_scr     = ctx->buf_hc_u;
    float *qnw         = qsa_scr +    0u; /* [256]   1024 B */
    float *knw         = qsa_scr +  256u; /* [256]   1024 B */
    float *iqnw        = qsa_scr +  512u; /* [128]    512 B */
    float *iknw        = qsa_scr +  640u; /* [128]    512 B */
    float *vcenter_buf = qsa_scr +  768u; /* [512]   2048 B */
    float *qi_buf      = qsa_scr + 1280u; /* [4*128] 2048 B */
    float *sc_chunk    = qsa_scr + 1792u; /* [64]     256 B */
    float *rope_c      = qsa_scr + 1856u; /* [32]     128 B */
    float *rope_s      = qsa_scr + 1888u; /* [32]     128 B */
    float *rope_cs_all = qsa_scr + 1920u; /* [K*64] (also reused as 128-f32 BF16 decode tmp!) */
    const float *v_center = NULL;
    q4_tensor_load_f32(w_qn, qnw, 256u);
    q4_tensor_load_f32(w_kn, knw, 256u);
    if (w_vc->data) {
        q4_tensor_load_f32(w_vc, vcenter_buf, 512u);
        v_center = vcenter_buf;
    }

    int qnp1 = qsa_norm_p1(ctx, w_qn);
    int knp1 = qsa_norm_p1(ctx, w_kn);
    float *q_heads = ctx->buf_tmp_b; /* [K, 4096] */

    {
        int rc_qk = qsa_qk_norm_rope_kv_run(ctx, slot, batch_k, pos_start, pos_3d,
                                            tree_active ? ctx->tree.depth : NULL,
                                            q_full, q_heads, k_raw, v_raw,
                                            qnw, knw, v_center, rope_cs_all,
                                            eps, qnp1, knp1, use_ref);
        if (rc_qk != Q4_OK) return rc_qk;
    }
    if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - c0;

    /* 2. R=4 Block Indexer append (+ snapshot if non-mutating verify).
     * Arm 23a + Wave 4E (W4E-1 / llama.cpp#34959): Exact R=4 lossless dense ceiling
     * (dense_max = ((min(budget,2048) >> 2) << 2) + 3 = 2051 for budget=2048!) bypasses
     * w_iq projection, w_iqn load, qi norm/RoPE, and BF16 indexer block scoring completely
     * while STILL appending K_idx causally so later > dense_max turns stay 100% lossless! */
    c0 = q4_read_pcycles();
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const int has_idx_k = (w_ik->data && w_ikn->data);
    const int has_idx   = (has_idx_k && w_iq->data && w_iqn->data);
    int iqnp1 = 0, iknp1 = 0;
    const uint32_t max_n_kv  = pos_start + batch_k;
    const uint32_t dense_max = qsa_dense_exact_max_nkv(budget);
    int need_scores = (max_n_kv > dense_max) || (tree_active && pos_start > budget) ||
                      (ctx->dbg.on_tensor != NULL) ||
                      (ctx->dbg.buf && ctx->dbg.point == Q4_DBG_QSA_IDX_TOPK);

    if (has_idx_k) {
        if (!ctx->loop_extra_pass) {
            q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
            iknp1 = qsa_norm_p1(ctx, w_ikn);
            if (!pre_q) {
#ifdef __hexagon__
                if (did_qkv_fast && xq_shared && w_ik->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                    w_ik->k_cols == w_k->k_cols &&
                    w_ik->fwht_block_size == w_k->fwht_block_size &&
                    w_ik->fwht_seed == w_k->fwht_seed &&
                    (w_ik->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
                        (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
                    ((uintptr_t)w_ik->data & 127u) == 0u) {
                    q4_linear_vtcm_t32_prequant(ctx, w_ik, w_ik->data, Q4_QSA_IDX_DIM,
                                                xq_shared, xd_shared, xs_shared,
                                                batch_k, step_flags, ik_raw, Q4_QSA_IDX_DIM);
                } else
#endif
                {
                    q4_linear_f32(ctx, w_ik, x_in, batch_k, 0u, Q4_QSA_IDX_DIM, step_flags, ik_raw, Q4_QSA_IDX_DIM);
#ifdef __hexagon__
                    xq_shared = NULL; /* q4_linear_f32 may overwrite ctx->act_q8_buf */
#endif
                }
            }
        }
        if (need_scores && has_idx) {
            q4_tensor_load_f32(w_iqn, iqnw, Q4_QSA_IDX_DIM);
            iqnp1 = qsa_norm_p1(ctx, w_iqn);
            if (!pre_q) {
#ifdef __hexagon__
                if (did_qkv_fast && xq_shared && w_iq->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                    w_iq->k_cols == w_k->k_cols &&
                    w_iq->fwht_block_size == w_k->fwht_block_size &&
                    w_iq->fwht_seed == w_k->fwht_seed &&
                    (w_iq->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
                        (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
                    ((uintptr_t)w_iq->data & 127u) == 0u) {
                    q4_linear_t32_prequant_f32(ctx, w_iq, 0u, 512u,
                                               xq_shared, xd_shared, xs_shared,
                                               batch_k, step_flags, iq_raw, 512u);
                } else
#endif
                {
                    q4_linear_f32(ctx, w_iq, x_in, batch_k, 0u, 512u, step_flags, iq_raw, 512u);
                }
            }
        }
        if (!ctx->loop_extra_pass) {
            if (nomut) {
                memcpy(ix->snap_tail, ix->ix_tail, sizeof(ix->ix_tail));
                memcpy(ix->snap_dead, ix->ix_dead, sizeof(ix->ix_dead));
                memcpy(ix->snap_dead_bf16, ix->ix_dead_bf16, sizeof(ix->ix_dead_bf16));
                memcpy(ix->snap_tail_pos3d, ix->ix_tail_pos3d, sizeof(ix->ix_tail_pos3d));
                ix->snap_tail_pos3d_valid = ix->ix_tail_pos3d_valid;
                ix->snap_len = ix->ix_len;
                if (ctx->shadow.qsa_pos3d) {
                    ctx->shadow.qsa_is_mr = (uint8_t)(is_mr ? 1u : 0u);
                    if (is_mr && batch_k <= ctx->shadow.max_k) {
                        memcpy(ctx->shadow.qsa_pos3d, pos_3d,
                               (size_t)batch_k * 3u * sizeof(int32_t));
                    }
                }
            }
            for (uint32_t t = 0u; t < batch_k; t++) {
                float *ki = ik_raw + (size_t)t * Q4_QSA_IDX_DIM;
                for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
                    ki[d] = q4_f16_to_f32_bits(q4_f32_to_f16_bits(ki[d]));
                }
                if (nomut && ctx->shadow.qsa_ki) {
                    memcpy(ctx->shadow.qsa_ki
                               + ((size_t)slot * ctx->shadow.max_k + t) * Q4_QSA_IDX_DIM,
                           ki, Q4_QSA_IDX_DIM * sizeof(float));
                }
            }
        }
    }
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - c0;

    /* 3. Per-token causal indexer append + sparse selection + 16-head Flash online softmax */
    float *gated_all = ctx->buf_tmp_c; /* [K, 4096] */
    int sel_owned = 0;
    uint32_t     *sel_buf  = NULL;
    qsa_bscore_t *heap_buf = NULL;
    uint32_t      sel_cap  = 2064u;
    if (tree_active || (has_idx && max_n_kv > dense_max) || ring_min_pos > 0u) {
        if (tree_active && !has_idx && pos_start + 8u > sel_cap) {
            sel_cap  = pos_start + 8u;
            sel_buf  = (uint32_t *)qsa_alloc_128((size_t)sel_cap * sizeof(uint32_t));
            heap_buf = (qsa_bscore_t *)qsa_alloc_128(516u * sizeof(qsa_bscore_t));
            if (!sel_buf || !heap_buf) {
                free(sel_buf);
                free(heap_buf);
                return Q4_ERR_INTERNAL;
            }
            sel_owned = 1;
        } else if (ctx->qsa_sel_buf && ctx->qsa_heap_buf) {
            sel_buf  = ctx->qsa_sel_buf;
            heap_buf = (qsa_bscore_t *)ctx->qsa_heap_buf;
        } else {
            sel_buf  = (uint32_t *)qsa_alloc_128((size_t)sel_cap * sizeof(uint32_t));
            heap_buf = (qsa_bscore_t *)qsa_alloc_128(516u * sizeof(qsa_bscore_t));
            if (!sel_buf || !heap_buf) {
                free(sel_buf);
                free(heap_buf);
                return Q4_ERR_INTERNAL;
            }
            sel_owned = 1;
        }
    }
    /* Arm 6 + Arm 22a + Arm 23a + Wave 4E (W4E-1 / llama.cpp#34959): ALL lossless short-window
     * (max_n_kv <= dense_max = 2051 for budget=2048, !need_scores) batches bypass indexer scoring
     * completely and route straight into HMX FlashAttention / Arm 22a dense causal QSA!
     * Wave-14C-2: Tree verify bypasses linear union8/batch-attn to apply exact ancestor mask! */
    const int use_fast_batch_attn = (!tree_active && !use_ref && batch_k >= 1u && max_n_kv <= dense_max &&
                                     !need_scores && ring_min_pos == 0u && ctx->worker_dq != NULL);
    int tree_u8_done = 0;
    if (tree_active && !use_ref && batch_k >= 1u && batch_k <= 8u &&
        !ctx->dbg.on_tensor && !ctx->dbg.buf && ctx->worker_dq != NULL) {
        if ((!has_idx || pos_start <= budget) && ring_min_pos == 0u) {
            uint64_t ac0 = q4_read_pcycles();
            if (qsa_attn_tree_dense_union8_run(ctx, (batch_k << 16) | (slot & 0xFFFFu),
                                               pos_start, scale, v_center) == Q4_OK) {
                tree_u8_done = 1;
            }
            if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
        } else if (has_idx && pos_start > budget &&
                   (!kvp || ring_min_pos == 0u || kvp->gather_cap_blocks >= 4096u)) {
            uint32_t tu8_tag = ((batch_k & 0xFFu) << 16) | (layer_id & 0xFFFFu)
                             | (nomut ? (1u << 26) : 0u);
            if (qsa_attn_tree_sparse_union8_run(ctx, tu8_tag, pos_start, pos_3d, prof) == Q4_OK) {
                tree_u8_done = 1;
            }
        }
    }
    if (tree_u8_done) {
        /* Completed via Wave 1K/150 BUG-2 Tree-Masked Union-8 QSA! */
    } else if (use_fast_batch_attn) {
        if (has_idx_k && !ctx->loop_extra_pass) {
            uint64_t ic0 = q4_read_pcycles();
            int rc = qsa_idx_append_batch(ctx, slot, pos_start, batch_k,
                                          ik_raw, iknw, eps, iknp1, pos_3d, is_mr);
            if (rc != Q4_OK) { if (sel_owned) { free(sel_buf); free(heap_buf); } return rc; }
            if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
        }
        uint64_t ac0 = q4_read_pcycles();
        if (batch_k >= 16u && (step_flags & Q4_STEP_FLAG_USE_HMX) &&
            qsa_attn_hmx_dense_run(ctx, (batch_k << 16) | (slot & 0xFFFFu),
                                   pos_start, scale, v_center, step_flags) == Q4_OK) {
            /* Completed via Wave-11B BS-S2 8T HMX FlashAttention! */
        } else if (qsa_attn_batch_union8_run(ctx, (batch_k << 16) | (slot & 0xFFFFu),
                                             pos_start, scale, v_center) == Q4_OK) {
            /* Completed via Arm 22a/23a tiled R=4 blk4 dense causal QSA! */
        } else if (batch_k >= 4u) {
            qsa_attn_batch_job_t bjob;
            bjob.ctx = ctx; bjob.slot = slot; bjob.q_heads = q_heads; bjob.q_full = q_full;
            bjob.v_center = v_center; bjob.pos_start = pos_start; bjob.batch_k = batch_k;
            bjob.scale = scale; bjob.gated_all = gated_all;
            q4_pool_dispatch(ctx->sess, qsa_attn_batch_worker, &bjob);
        } else {
            for (uint32_t t = 0u; t < batch_k; t++) {
                qsa_attn_dispatch_fast(ctx, slot,
                                       q_heads + (size_t)t * 4096u,
                                       q_full  + (size_t)t * 8192u,
                                       v_center, NULL, pos_start + t + 1u, scale,
                                       gated_all + (size_t)t * 4096u);
            }
        }
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    } else
    for (uint32_t t = 0u; t < batch_k; t++) {
        /* Wave 4E (W4E-1): Dense/sparse boundary split! For any prefix of >=4 tokens whose n_kv
         * <= dense_max (0-ULP exact lossless bypass), run batched dense HMX/union8 + batch K_idx! */
        if (!tree_active && !use_ref && !ctx->dbg.on_tensor && !ctx->dbg.buf &&
            ring_min_pos == 0u && ctx->worker_dq != NULL &&
            (pos_start + t + 4u) <= dense_max && (batch_k - t) >= 4u) {
            uint32_t n_dense = dense_max - (pos_start + t);
            if (n_dense > batch_k - t) n_dense = batch_k - t;
            if (has_idx_k && !ctx->loop_extra_pass) {
                uint64_t ic0 = q4_read_pcycles();
                int rc = qsa_idx_append_batch(ctx, slot, pos_start + t, n_dense,
                                              ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                              iknw, eps, iknp1,
                                              pos_3d ? (pos_3d + (size_t)t * 3u) : NULL, is_mr);
                if (rc != Q4_OK) { if (sel_owned) { free(sel_buf); free(heap_buf); } return rc; }
                if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
            }
            uint64_t ac0 = q4_read_pcycles();
            int dense_done = 0;
#ifdef __hexagon__
            if (n_dense >= 16u && (step_flags & Q4_STEP_FLAG_USE_HMX)) {
                qsa_u8_ws_t *ws_d = qsa_ensure_u8_ws(ctx);
                if (ws_d && qsa_attn_hmx_run_core(ctx, ws_d, slot,
                                                  q_heads   + (size_t)t * 4096u,
                                                  q_full    + (size_t)t * 8192u,
                                                  v_center,
                                                  gated_all + (size_t)t * 4096u,
                                                  pos_start + t, n_dense, scale,
                                                  NULL, NULL, 0u, step_flags) == Q4_OK) {
                    dense_done = 1;
                }
            }
#endif
            if (!dense_done) {
                int rc_u = qsa_attn_batch_union8_run_ex(ctx, slot, n_dense, pos_start + t,
                                                        scale, v_center,
                                                        q_heads   + (size_t)t * 4096u,
                                                        q_full    + (size_t)t * 8192u,
                                                        gated_all + (size_t)t * 4096u);
                if (rc_u != Q4_OK) { if (sel_owned) { free(sel_buf); free(heap_buf); } return rc_u; }
            }
            if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
            t += n_dense - 1u;
            continue;
        }
        /* D3 (llama.cpp#34018): TileWeave Br=64 Sparse QSA Prefill (O(1) gen-tagged hash union +
         * 2-pass DDR radix sort + >=96-pool dense/sparse split + Wave-11B HMX vlut16 / 8T HVX!). */
        if (!tree_active && !use_ref && has_idx && t + 8u <= batch_k && !ctx->dbg.on_tensor && !ctx->dbg.buf &&
            (!kvp || ring_min_pos == 0u || kvp->gather_cap_blocks >= 4096u) &&
            !qsa_kvp_ext40_idx_active(ctx, kvp) &&
            (pos_start + t + 1u) > budget + ((pos_start + t + 1u) & 3u) &&
            ((pos_start + t) >> 2) >= 256u) {
            const uint32_t q_tw = (batch_k - t > QSA_TW64_MAX_Q) ? QSA_TW64_MAX_Q : (batch_k - t);
            uint32_t tw_tag = ((batch_k & 0xFFu) << 16) | (layer_id & 0xFFFFu)
                            | ((step_flags & Q4_STEP_FLAG_USE_HMX)     ? (1u << 24) : 0u)
                            | ((step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? (1u << 25) : 0u)
                            | (nomut ? (1u << 26) : 0u);
            int rc_tw = qsa_prefill_tileweave64_group(ctx, tw_tag, pos_start,
                                                      (q_tw << 16) | (t & 0xFFFFu),
                                                      pos_3d, prof);
            if (rc_tw == Q4_OK) {
                t += q_tw - 1u;
                continue;
            }
            if (rc_tw < 0) {
                if (sel_owned) { free(sel_buf); free(heap_buf); }
                return rc_tw;
            }
        }
        /* Arm 22a (#431) fallback (ext40 1M uDMA or pre-mutation decline): 8-Query Union-Block Sparse QSA */
        if (!tree_active && !use_ref && has_idx && t + 8u <= batch_k && !ctx->dbg.on_tensor && !ctx->dbg.buf &&
            (!kvp || ring_min_pos == 0u || kvp->gather_cap_blocks >= 4096u) &&
            (pos_start + t + 1u) > budget + ((pos_start + t + 1u) & 3u) &&
            ((pos_start + t) >> 2) >= 256u) {
            uint32_t u8_tag = ((batch_k & 0xFFu) << 16) | (layer_id & 0xFFFFu)
                            | ((step_flags & Q4_STEP_FLAG_USE_HMX)     ? (1u << 24) : 0u)
                            | ((step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? (1u << 25) : 0u)
                            | (nomut ? (1u << 26) : 0u);
            int rc_u8 = qsa_prefill_union8_group(
                ctx, u8_tag, pos_start, t, pos_3d, prof);
            if (rc_u8 == Q4_OK) {
                t += 7u;
                continue;
            }
        }
        /* K1 (llama.cpp#34650/#34660): Batched T<=4 Split-KV Sparse QSA Decode (1x 8T BF16 idx +
         * 1x 8T Split-KV dealt HVX_VectorPair PV, sharing KV loads across T=2..4 queries!). */
        if (!tree_active && !use_ref && has_idx && t + 2u <= batch_k && !ctx->dbg.on_tensor && !ctx->dbg.buf &&
            (!kvp || ring_min_pos == 0u || kvp->gather_cap_blocks >= 4096u) &&
            ctx->worker_dq != NULL &&
            (pos_start + t + 1u) > budget + ((pos_start + t + 1u) & 3u) &&
            ((pos_start + t) >> 2) >= 256u) {
            const uint32_t q_t4 = (batch_k - t >= 4u) ? 4u : (batch_k - t);
            uint32_t t4_tag = ((batch_k & 0xFFu) << 16) | (layer_id & 0xFFFFu)
                            | (nomut ? (1u << 26) : 0u);
            int rc_t4 = qsa_decode_splitkv_t4_sparse(ctx, t4_tag, pos_start,
                                                     (q_t4 << 16) | (t & 0xFFFFu),
                                                     pos_3d, prof);
            if (rc_t4 == Q4_OK) {
                t += q_t4 - 1u;
                continue;
            }
            if (rc_t4 < 0) {
                if (sel_owned) { free(sel_buf); free(heap_buf); }
                return rc_t4;
            }
        }
        /* Pillar 2 fallback: 4-query lockstep sparse prefill */
        if (!tree_active && !use_ref && has_idx && t + 4u <= batch_k && !ctx->dbg.on_tensor && !ctx->dbg.buf &&
            ring_min_pos == 0u && !qsa_kvp_ext40_idx_active(ctx, kvp) &&
            ctx->worker_dq != NULL && q4_session_n_workers(ctx->sess) >= 2u &&
            (pos_start + t + 1u) > budget + ((pos_start + t + 1u) & 3u) &&
            ((pos_start + t) >> 2) >= 256u) {
            uint32_t q4_tag = ((batch_k & 0xFFu) << 16) | (layer_id & 0xFFFFu)
                            | (nomut ? (1u << 26) : 0u);
            int rc_q4 = qsa_idx_prefill_q4_group(
                ctx, q4_tag, pos_start, t, pos_3d, prof);
            if (rc_q4 == Q4_OK) {
                t += 3u;
                continue;
            }
        }
        const uint32_t pos = tree_active ? (pos_start + (uint32_t)ctx->tree.depth[t]) : (pos_start + t);
        uint32_t n_kv  = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;

        if (!tree_active && has_idx_k && !ctx->loop_extra_pass) {
            int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
            int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
            int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
            int rc = qsa_idx_append(ctx, slot, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                    iknw, eps, iknp1, pt, ph, pw, is_mr);
            if (rc != Q4_OK) { if (sel_owned) { free(sel_buf); free(heap_buf); } return rc; }
        }

        const uint32_t *sel_ids = NULL;
        uint32_t n_sel = n_kv;

        if (tree_active) {
            uint32_t out_n = 0u;
            if (has_idx && pos_start > budget) {
                uint64_t ic0 = q4_read_pcycles();
                int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
                int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
                int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
                float (*qi)[Q4_QSA_IDX_DIM] = (float (*)[Q4_QSA_IDX_DIM])qi_buf;
                const float *iq_t = iq_raw + (size_t)t * 512u;
                q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                        rope_c, rope_s, use_ref);
                for (uint32_t ih = 0u; ih < 4u; ih++) {
                    q4_rms_norm_f32(qi[ih], iq_t + ih * Q4_QSA_IDX_DIM, iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
                }
                q4_rope_neox_apply_f32(&qi[0][0], 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM,
                                       rope_c, rope_s, use_ref);
                const uint32_t n_bid_c  = pos_start >> 2;
                const uint32_t tail_c   = pos_start & 3u;
                const uint32_t n_blks_c = n_bid_c + (tail_c ? 1u : 0u);
                uint32_t width_c = budget + tail_c;
                if (width_c > pos_start) width_c = pos_start;
                if (width_c > 2052u) width_c = 2052u;
                if (n_blks_c > 0u) {
                    if (!use_ref) {
                        out_n = qsa_idx_select_bf16_single(ctx, ix, qi[0], n_bid_c, tail_c, width_c,
                                                           heap_buf, sc_chunk, sel_buf);
                    } else {
                        uint32_t k_cap = ((width_c + 3u) >> 2) + 1u;
                        if (k_cap > 516u) k_cap = 516u;
                        if (k_cap > n_blks_c) k_cap = n_blks_c;
                        uint32_t hsz = 0u;
                        for (uint32_t b = 0u; b < n_blks_c; b++) {
                            const float *kb = qsa_idx_load_blk_f32(ix, b, n_bid_c, rope_cs_all);
                            float sc = 0.0f;
                            for (uint32_t ih = 0u; ih < 4u; ih++) {
                                float d = 0.0f;
                                for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih][k] * kb[k];
                                if (isfinite(d) && d > 0.0f) sc += d;
                            }
                            if (b == n_bid_c && tail_c != 0u) sc += 1e9f;
                            qsa_bscore_t cand = { sc, b };
                            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                        }
                        out_n = qsa_idx_finalize_sel_512(heap_buf, hsz, n_bid_c, tail_c, width_c, sel_buf);
                    }
                }
                if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
            } else {
                for (uint32_t p = 0u; p < pos_start; p++) sel_buf[out_n++] = p;
            }
            const uint8_t amask = ctx->tree.attn_mask[t];
            for (uint32_t j = 0u; j <= t; j++) {
                if ((amask >> j) & 1u) {
                    sel_buf[out_n++] = pos_start + j;
                }
            }
            sel_ids = sel_buf;
            n_sel   = out_n;
            goto qsa_idx_done;
        }

        if (has_idx && (n_kv > width || (t + 1u == batch_k && need_scores))) {
            uint64_t ic0 = q4_read_pcycles();
            int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
            int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
            int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
            float (*qi)[Q4_QSA_IDX_DIM] = (float (*)[Q4_QSA_IDX_DIM])qi_buf;
            const float *iq_t = iq_raw + (size_t)t * 512u;
            q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                    rope_c, rope_s, use_ref);
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                q4_rms_norm_f32(qi[ih], iq_t + ih * Q4_QSA_IDX_DIM, iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
            }
            q4_rope_neox_apply_f32(&qi[0][0], 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM,
                                   rope_c, rope_s, use_ref);
            uint32_t n_bid = n_kv >> 2;
            uint32_t tail  = n_kv & 3u;
            uint32_t n_blks = n_bid + (tail ? 1u : 0u);
            if (n_blks == 0u) {
                sel_ids = NULL;
                n_sel   = 0u;
                goto qsa_idx_done;
            }
            if (n_kv > width) {
                uint32_t out_n = 0u;
                uint32_t n_bid_avail = n_bid;
                if (ctx->loop_extra_pass && (ix->ix_len >> 2) < n_bid_avail) {
                    n_bid_avail = ix->ix_len >> 2;
                }
                if (!use_ref && n_bid_avail == n_bid) {
                    /* Pillar 2 (ik_llama.cpp#3128): 8T BF16 (256 B/blk) + 512-blk ascending sort! */
                    out_n = qsa_idx_select_bf16_single(ctx, ix, qi[0], n_bid, tail, width,
                                                       heap_buf, sc_chunk, sel_buf);
                } else {
                    /* Exact FP32 scalar reference path (--ref-c) or read-only verify replay tail */
                    uint32_t k_cap = ((width + 3u) >> 2) + 1u;
                    if (k_cap > 516u) k_cap = 516u;
                    if (k_cap > n_blks) k_cap = n_blks;
                    uint32_t hsz = 0u;
                    for (uint32_t b = 0u; b < n_blks; b++) {
                        float sc = 0.0f;
                        if (b >= n_bid_avail) {
                            sc = 1e9f;
                        } else {
                            const float *kb = qsa_idx_load_blk_f32(ix, b, n_bid, rope_cs_all);
                            for (uint32_t ih = 0u; ih < 4u; ih++) {
                                float d = 0.0f;
                                for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih][k] * kb[k];
                                if (isfinite(d) && d > 0.0f) sc += d; /* ReLU, NO 1/sqrt(128)! B4 NaN guard */
                            }
                            if (b == n_bid && tail != 0u) sc += 1e9f;
                        }
                        qsa_bscore_t cand = { sc, b };
                        qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                    }
                    out_n = qsa_idx_finalize_sel_512(heap_buf, hsz, n_bid, tail, width, sel_buf);
                }
                sel_ids = (out_n > 0u) ? sel_buf : NULL;
                n_sel   = out_n;
            } else if (t + 1u == batch_k && (ctx->dbg.on_tensor || ctx->dbg.buf)) {
                /* Debug emit path (n_kv <= width <= 2052 -> n_blks <= 513). */
                float   *dbg_sc = (float *)malloc((size_t)n_kv * sizeof(float));
                int32_t *dbg_ix = (int32_t *)malloc((size_t)n_kv * sizeof(int32_t));
                if (dbg_sc && dbg_ix) {
                    for (uint32_t b = 0u; b < n_blks; b++) {
                        const float *kb = qsa_idx_load_blk_f32(ix, b, n_bid, rope_cs_all);
                        float sc = 0.0f;
                        for (uint32_t ih = 0u; ih < 4u; ih++) {
                            float d = 0.0f;
                            for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih][k] * kb[k];
                            if (isfinite(d) && d > 0.0f) sc += d;
                        }
                        if (b == n_bid && tail != 0u) sc += 1e9f;
                        uint32_t start = b * 4u;
                        uint32_t cnt   = (b == n_bid && tail != 0u) ? tail : 4u;
                        for (uint32_t c = 0u; c < cnt && start + c < n_kv; c++) {
                            dbg_sc[start + c] = sc;
                            dbg_ix[start + c] = (int32_t)(start + c);
                        }
                    }
                    q4_dbg_emit(ctx, 0u, layer_id, "qsa_indexer_scores",
                                dbg_sc, (size_t)n_kv * sizeof(float));
                    q4_dbg_emit(ctx, Q4_DBG_QSA_IDX_TOPK, layer_id, "qsa_indexer_idx",
                                dbg_ix, (size_t)n_kv * sizeof(int32_t));
                }
                free(dbg_sc);
                free(dbg_ix);
            }
            if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
        }
qsa_idx_done: ;

        if (kvp && ring_min_pos > 0u) {
            if (!sel_ids) {
                if (!sel_buf || n_sel > sel_cap) {
                    if (sel_owned) { free(heap_buf); free(sel_buf); }
                    return Q4_ERR_CTX_OVERFLOW;
                }
                for (uint32_t m = 0u; m < n_sel; m++) sel_buf[m] = m;
                sel_ids = sel_buf;
            }
            int rcf = qsa_kvp_prepare_sel_cold(ctx, slot, sel_buf, n_sel);
            if (rcf != Q4_OK) {
                if (sel_owned) { free(heap_buf); free(sel_buf); }
                return rcf;
            }
        }

        if (ctx->dfly2.loaded && !ctx->loop_extra_pass) {
            q4_dfly2_record_qsa_sel(ctx, layer_id, t, sel_ids, n_sel, nomut);
        }

        uint64_t ac0 = q4_read_pcycles();
        if (!use_ref && ctx->worker_dq != NULL && q4_session_n_workers(ctx->sess) >= 2u) {
            qsa_attn_dispatch_fast(ctx, slot,
                                   q_heads + (size_t)t * 4096u,
                                   q_full  + (size_t)t * 8192u,
                                   v_center, sel_ids, n_sel, scale,
                                   gated_all + (size_t)t * 4096u);
        } else {
            qsa_attn_job_t ajob;
            ajob.ctx       = ctx;
            ajob.slot      = slot;
            ajob.q_heads   = q_heads + (size_t)t * 4096u;
            ajob.q_full    = q_full  + (size_t)t * 8192u;
            ajob.v_center  = v_center;
            ajob.sel_ids   = sel_ids;
            ajob.n_sel     = n_sel;
            ajob.scale     = scale;
            ajob.gated_out = gated_all + (size_t)t * 4096u;
            ajob.use_ref   = use_ref;
            q4_pool_dispatch(ctx->sess, qsa_attn_worker, &ajob);
        }
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    }
    if (sel_owned) {
        free(heap_buf);
        free(sel_buf);
    }

    if (ctx->loop_extra_pass) {
        ctx->loop_qsa_k_tmp   = NULL;
        ctx->loop_qsa_v_tmp   = NULL;
        ctx->loop_qsa_batch_k = 0u;
    }

    /* Restore indexer snapshot on non-mutating verify */
    if (nomut && !ctx->loop_extra_pass && has_idx_k) {
        memcpy(ix->ix_tail, ix->snap_tail, sizeof(ix->ix_tail));
        memcpy(ix->ix_dead, ix->snap_dead, sizeof(ix->ix_dead));
        memcpy(ix->ix_dead_bf16, ix->snap_dead_bf16, sizeof(ix->ix_dead_bf16));
        memcpy(ix->ix_tail_pos3d, ix->snap_tail_pos3d, sizeof(ix->ix_tail_pos3d));
        ix->ix_tail_pos3d_valid = ix->snap_tail_pos3d_valid;
        ix->ix_len = ix->snap_len;
    }

    /* Wave-9 Pillar 1: Evict oldest 64-tok ring pages strictly on committed (!nomut) steps! */
    if (kvp && !nomut && !ctx->loop_extra_pass) {
        int rce = qsa_kvp_evict_if_needed(ctx, slot, pos_start + batch_k);
        if (rce != Q4_OK) return rce;
    }

    /* Wave-13C causal-only return: write o_gated_out [K, 4096] & skip w_o (aliasing-safe!). */
    if (o_gated_out != NULL) {
        memcpy(o_gated_out, gated_all, (size_t)batch_k * 4096u * sizeof(float));
        return Q4_OK;
    }

    /* 4. Output projection: y_out[K, 2048] = attn_output @ gated_attn_flat */
    c0 = q4_read_pcycles();
    q4_linear_f32(ctx, w_o, gated_all, batch_k, 0u, Q4_HIDDEN_SIZE, step_flags, y_out, Q4_HIDDEN_SIZE);
    if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, Q4_DBG_POST_QSA, layer_id, "qsa_out",
                y_out + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));
    return Q4_OK;
}

int q4_qsa_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                         const float *x_in, uint32_t batch_k,
                         uint32_t pos_start, const int32_t *pos_3d,
                         uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    return q4_qsa_layer_impl(ctx, layer_id, x_in, NULL, NULL,
                             batch_k, pos_start, pos_3d, step_flags, y_out, NULL, prof);
}

/* Wave 3B + V7 Wave-13C: Zero-copy full-s_tok 1D & 3D M-RoPE QSA workers & driver (s_tok <= 2048):
 *   - 8T fused K RMSNorm+RoPE + KV store + 1x (cos, sin) cache in dead ctx->buf_out (+0 B RAM!)
 *   - 8T strided qsa_idx_append_batch_ex directly from pre_aux_1664 + 1536 reusing 1x RoPE cache!
 *   - 8T 1x KV croton pre-pack into idle ctx->buf_qkvz (<= 3.31 MiB; 16.5x less KV prep!)
 *   - Per-slab 8T Q RMSNorm+RoPE + sparse slab indexer reusing 1x RoPE cache (0 duplicate sincos)! */
typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         slot;
    uint32_t         pos_start;
    uint32_t         s_tok;
    uint32_t         tail_min_pos;
    const float     *pre_aux_1664;
    const float     *knw;
    const float     *v_center;
    const int32_t   *pos_3d;
    float           *rope_cs_all; /* Optional 128B-aligned [s_tok, 64] (cos[32],sin[32]) cache */
    float            eps;
    int              knp1;
    int              is_mr;
    int              err_rc;
} qsa_full_stok_kv_job_t;

static void qsa_full_stok_kv_worker(void *arg, uint32_t wid, uint32_t nw) {
    qsa_full_stok_kv_job_t *j = (qsa_full_stok_kv_job_t *)arg;
    const uint32_t tpw = (((j->s_tok + nw - 1u) / nw) + 3u) & ~3u;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->s_tok) return;
    const uint32_t t1  = (t0 + tpw < j->s_tok) ? (t0 + tpw) : j->s_tok;
    float *k_tmp = j->ctx->worker_dq + (size_t)wid * 12288u; /* 128B-aligned [512] */
    float *rc    = k_tmp + 512u;                             /* 128B-aligned [32] */
    float *rs    = k_tmp + 544u;                             /* 128B-aligned [32] */

    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t pos = j->pos_start + t;
        const int32_t  pt  = j->is_mr ? j->pos_3d[(size_t)t * 3u + 0u] : (int32_t)pos;
        const int32_t  ph  = j->is_mr ? j->pos_3d[(size_t)t * 3u + 1u] : (int32_t)pos;
        const int32_t  pw  = j->is_mr ? j->pos_3d[(size_t)t * 3u + 2u] : (int32_t)pos;
        const float   *aux = j->pre_aux_1664 + (size_t)t * 1664u;
        float *rc_tok = j->rope_cs_all ? (j->rope_cs_all + (size_t)t * 64u)       : rc;
        float *rs_tok = j->rope_cs_all ? (j->rope_cs_all + (size_t)t * 64u + 32u) : rs;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, j->ctx->qsa_inv_freq,
                                pt, ph, pw, j->is_mr, rc_tok, rs_tok, 0);
        int rc_st = Q4_OK;
#ifdef __hexagon__
        if (!j->ctx->host_kv_store_fn &&
            (j->ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
             j->ctx->state->kv_format == Q4_KV_FMT_INT8_SYM)) {
            rc_st = qsa_kv_store_fused_k_v(j->ctx, j->slot, pos, aux, aux + 512u,
                                           j->knw, rc_tok, rs_tok, j->eps, j->knp1,
                                           j->v_center, j->tail_min_pos, 0);
        } else
#endif
        {
            for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
                const float *ks = aux + (size_t)kh * 256u;
                float       *kd = k_tmp + (size_t)kh * 256u;
#ifdef __hexagon__
                if (j->knp1) q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(kd, ks, j->knw, rc_tok, rs_tok, j->eps);
                else         q4_hvx_rmsnorm_neox_rope_256_f32_v81(kd, ks, j->knw, rc_tok, rs_tok, j->eps);
#else
                q4_rms_norm_f32(kd, ks, j->knw, 256u, j->eps, j->knp1, 0);
                q4_rope_neox_apply_f32(kd, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_tok, rs_tok, 0);
#endif
            }
            rc_st = qsa_kv_store_ex(j->ctx, j->slot, pos, k_tmp, aux + 512u, j->v_center,
                                    0, j->tail_min_pos, 0);
        }
        if (rc_st != Q4_OK) {
            int expected = Q4_OK;
            __atomic_compare_exchange_n(&j->err_rc, &expected, rc_st, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
            return;
        }
    }
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *pre_q_slab;
    float           *q_heads;
    uint16_t        *gate_f16;   /* Wave 3D (W3D-2b): optional compact [bk, 4096] FP16 gate! */
    const float     *qnw;
    const int32_t   *pos_3d_slab;
    const float     *rope_cs_slab; /* Optional 128B-aligned [bk, 64] (cos[32],sin[32]) cache */
    uint32_t         pos_start;
    uint32_t         bk;
    float            eps;
    int              qnp1;
    int              is_mr;
} qsa_full_stok_q_job_t;

static void qsa_full_stok_q_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_full_stok_q_job_t *j = (const qsa_full_stok_q_job_t *)arg;
    float *wl1 = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *rc  = wl1;        /* 128B-aligned [32] */
    float *rs  = wl1 + 32u;  /* 128B-aligned [32] */
    for (uint32_t t = wid; t < j->bk; t += nw) {
        const float *rc_use = rc;
        const float *rs_use = rs;
        if (j->rope_cs_slab != NULL) {
            rc_use = j->rope_cs_slab + (size_t)t * 64u;
            rs_use = rc_use + 32u;
        } else {
            const uint32_t pos = j->pos_start + t;
            const int32_t  pt  = j->is_mr ? j->pos_3d_slab[(size_t)t * 3u + 0u] : (int32_t)pos;
            const int32_t  ph  = j->is_mr ? j->pos_3d_slab[(size_t)t * 3u + 1u] : (int32_t)pos;
            const int32_t  pw  = j->is_mr ? j->pos_3d_slab[(size_t)t * 3u + 2u] : (int32_t)pos;
            q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, j->ctx->qsa_inv_freq,
                                    pt, ph, pw, j->is_mr, rc, rs, 0);
        }
        const float *sq = j->pre_q_slab + (size_t)t * 8192u;
        float       *dq = j->q_heads    + (size_t)t * 4096u;
        uint16_t    *dg = j->gate_f16   ? (j->gate_f16 + (size_t)t * 4096u) : NULL;
        for (uint32_t h = 0u; h < Q4_QSA_HEADS_Q; h++) {
            const float *src = sq + (size_t)h * 512u;
            float       *dst = dq + (size_t)h * 256u;
#ifdef __hexagon__
            if (j->qnp1) q4_hvx_rmsnorm_p1_neox_rope_256_f32_v81(dst, src, j->qnw, rc_use, rs_use, j->eps);
            else         q4_hvx_rmsnorm_neox_rope_256_f32_v81(dst, src, j->qnw, rc_use, rs_use, j->eps);
            if (dg) {
                q4_hvx_f32_to_f16_v81(src + 256u, dg + (size_t)h * 256u, 256u);
            }
#else
            q4_rms_norm_f32(dst, src, j->qnw, 256u, j->eps, j->qnp1, 0);
            q4_rope_neox_apply_f32(dst, 1u, 256u, Q4_QSA_ROTARY_DIM, rc_use, rs_use, 0);
            if (dg) {
                uint16_t *ghd = dg + (size_t)h * 256u;
                for (uint32_t d = 0u; d < 256u; d++) ghd[d] = q4_f32_to_f16_bits(src[256u + d]);
            }
#endif
        }
    }
}

typedef struct {
    float       *dst;
    const float *src;
    uint32_t     n_vecs;
} qsa_copy_128b_job_t;

static void qsa_copy_128b_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_copy_128b_job_t *j = (const qsa_copy_128b_job_t *)arg;
    const uint32_t v0 = (j->n_vecs * wid) / nw;
    const uint32_t v1 = (j->n_vecs * (wid + 1u)) / nw;
    if (v1 <= v0) return;
#ifdef __hexagon__
    q4_hvx_memcpy_128b_v81(j->dst + (size_t)v0 * 32u, j->src + (size_t)v0 * 32u, v1 - v0);
#else
    memcpy(j->dst + (size_t)v0 * 32u, j->src + (size_t)v0 * 32u, (size_t)(v1 - v0) * 128u);
#endif
}

/* Wave 4E (W4E-1): 8T Parallel 4-Query-Grouped Sparse Slab Indexer (0 malloc, 0 T0 merge!)
 *   - Per-worker L1D scratch carved from worker_dq[wid*12288] (34,688 B <= 49,152 B, 128B aligned).
 *   - Uses q4_hvx_qsa_idx_score_4h_q4_bf16_v81 (4 queries per 256B BF16 key load!).
 *   - Queries with n_kv <= dense_max (2051 for budget=2048) bypass scoring with 0-ULP exact masks! */
typedef struct {
    q4_engine_ctx_t    *ctx;
    const uint16_t     *kb_bf16;
    const float        *pre_aux_slab;
    const float        *iqnw;
    const int32_t      *pos_3d_slab;
    const float        *rope_cs_slab; /* Optional 128B-aligned [bk, 64] (cos[32],sin[32]) cache */
    uint64_t           *slab_mask;
    uint32_t            aux_stride;
    uint32_t            iq_off;
    uint32_t            pos_start;
    uint32_t            bk;
    uint32_t            budget;
    uint32_t            dense_max;
    uint32_t            n_kv_tot;
    float               eps;
    int                 iqnp1;
    int                 is_mr;
} qsa_idx_slab_job_t;

static void qsa_idx_slab_select_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_idx_slab_job_t *j = (const qsa_idx_slab_job_t *)arg;
    const uint32_t n_q4 = (j->bk + 3u) >> 2;
    uint8_t *wl1 = (uint8_t *)(j->ctx->worker_dq + (size_t)wid * 12288u); /* 49,152 B */
    float        *qi4     = (float        *)(wl1 +     0u); /* [4][512] =  8,192 B */
    uint8_t      *heap_b0 = (uint8_t      *)(wl1 +  8192u); /* 4 x 4,224 B = 16,896 B */
    float        *sc4     = (float        *)(wl1 + 25088u); /* [4][64]  =  1,024 B */
    uint32_t     *sel_tmp = (uint32_t     *)(wl1 + 26112u); /* [2052]   =  8,208 B */
    float        *rc      = (float        *)(wl1 + 34432u); /* [32]     =    128 B */
    float        *rs      = (float        *)(wl1 + 34560u); /* [32]     =    128 B */
    qsa_bscore_t *heaps[4];
    for (uint32_t q = 0u; q < 4u; q++) {
        heaps[q] = (qsa_bscore_t *)(heap_b0 + (size_t)q * 4224u);
    }

    const uint32_t fast_mult4 = ((j->budget & 3u) == 0u && j->budget <= 2048u) ? 1u : 0u;
    const uint32_t top_k_blks = j->budget >> 2;

    for (uint32_t g = wid; g < n_q4; g += nw) {
        const uint32_t t_base = g * 4u;
        const uint32_t qg_cnt = (t_base + 4u <= j->bk) ? 4u : (j->bk - t_base);
        uint32_t is_sp[4]    = { 0u, 0u, 0u, 0u };
        uint32_t drop_m[4]   = { 0u, 0u, 0u, 0u };
        uint32_t n_bid_q[4]  = { 0u, 0u, 0u, 0u };
        uint32_t tail_q[4]   = { 0u, 0u, 0u, 0u };
        uint32_t width_q[4]  = { 0u, 0u, 0u, 0u };
        uint32_t k_cap_q[4]  = { 0u, 0u, 0u, 0u };
        uint32_t hsz[4]      = { 0u, 0u, 0u, 0u };
        uint32_t any_sp      = 0u;
        uint32_t n_bid_max   = 0u;

        for (uint32_t q = 0u; q < 4u; q++) {
            float *qiq = qi4 + (size_t)q * 512u;
            if (q >= qg_cnt) {
                memset(qiq, 0, 512u * sizeof(float));
                continue;
            }
            const uint32_t pos  = j->pos_start + t_base + q;
            const uint32_t n_kv = pos + 1u;
            if (n_kv <= j->dense_max) {
                uint64_t *m_row = j->slab_mask + (size_t)(t_base + q) * j->n_kv_tot;
                memset(m_row, 0, (size_t)j->n_kv_tot * sizeof(uint64_t));
                const uint32_t full_kt = n_kv >> 6;
                const uint32_t rem_b   = n_kv & 63u;
                for (uint32_t kt = 0u; kt < full_kt; kt++) m_row[kt] = ~0ULL;
                if (rem_b != 0u) m_row[full_kt] = (1ULL << rem_b) - 1ULL;
                memset(qiq, 0, 512u * sizeof(float));
                continue;
            }
            is_sp[q] = 1u;
            any_sp   = 1u;
            const uint32_t nb_q = n_kv >> 2;
            const uint32_t tl_q = n_kv & 3u;
            uint32_t wq = j->budget + tl_q;
            if (wq > n_kv) wq = n_kv;
            if (wq > 2052u) wq = 2052u;
            n_bid_q[q] = nb_q;
            tail_q[q]  = tl_q;
            width_q[q] = wq;
            if (fast_mult4 && nb_q > top_k_blks) {
                const uint32_t n_drop = nb_q - top_k_blks;
                if (n_drop < top_k_blks) {
                    drop_m[q]  = 1u;
                    k_cap_q[q] = n_drop;
                } else {
                    drop_m[q]  = 0u;
                    k_cap_q[q] = top_k_blks;
                }
            } else {
                const uint32_t nblks = nb_q + (tl_q ? 1u : 0u);
                uint32_t kcap = ((wq + 3u) >> 2) + 1u;
                if (kcap > 516u)  kcap = 516u;
                if (kcap > nblks) kcap = nblks;
                k_cap_q[q] = kcap;
            }
            if (nb_q > n_bid_max) n_bid_max = nb_q;

            const float *iq_t = j->pre_aux_slab + (size_t)(t_base + q) * j->aux_stride + j->iq_off;
            const float *rc_use = rc;
            const float *rs_use = rs;
            if (j->rope_cs_slab != NULL) {
                rc_use = j->rope_cs_slab + (size_t)(t_base + q) * 64u;
                rs_use = rc_use + 32u;
            } else {
                const int32_t pt = j->is_mr ? j->pos_3d_slab[(size_t)(t_base + q) * 3u + 0u] : (int32_t)pos;
                const int32_t ph = j->is_mr ? j->pos_3d_slab[(size_t)(t_base + q) * 3u + 1u] : (int32_t)pos;
                const int32_t pw = j->is_mr ? j->pos_3d_slab[(size_t)(t_base + q) * 3u + 2u] : (int32_t)pos;
                q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, j->ctx->qsa_inv_freq,
                                        pt, ph, pw, j->is_mr, rc, rs, 0);
            }
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                q4_rms_norm_f32(qiq + (size_t)ih * Q4_QSA_IDX_DIM,
                                iq_t + (size_t)ih * Q4_QSA_IDX_DIM,
                                j->iqnw, Q4_QSA_IDX_DIM, j->eps, j->iqnp1, 0);
            }
            q4_rope_neox_apply_f32(qiq, 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM, rc_use, rs_use, 0);
        }
        if (!any_sp) continue;

        for (uint32_t b = 0u; b < n_bid_max; b += 64u) {
            const uint32_t nb = (b + 64u <= n_bid_max) ? 64u : (n_bid_max - b);
            const uint16_t *kb_tile = j->kb_bf16 + (size_t)b * Q4_QSA_IDX_DIM;
#ifdef __hexagon__
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (is_sp[q]) {
                    q4_hvx_qsa_idx_score_4h_bf16_v81(qi4 + (size_t)q * 512u, kb_tile, nb,
                                                     sc4 + (size_t)q * 64u);
                }
            }
#else
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (is_sp[q]) {
                    qsa_idx_score_4h_bf16_scalar(qi4 + (size_t)q * 512u, kb_tile, nb,
                                                 sc4 + (size_t)q * 64u);
                }
            }
#endif
            for (uint32_t q = 0u; q < qg_cnt; q++) {
                if (!is_sp[q] || b >= n_bid_q[q]) continue;
                const uint32_t nb_q = (b + nb <= n_bid_q[q]) ? nb : (n_bid_q[q] - b);
                const float   *scq  = sc4 + (size_t)q * 64u;
                qsa_bscore_t  *wh   = heaps[q];
                uint32_t       kc   = k_cap_q[q];
                uint32_t       hs   = hsz[q];
                if (drop_m[q]) {
                    for (uint32_t i = 0u; i < nb_q; i++) {
                        qsa_bscore_t cand = { scq[i], b + i };
                        qsa_heap_push_worst(wh, &hs, kc, cand);
                    }
                } else {
                    for (uint32_t i = 0u; i < nb_q; i++) {
                        qsa_bscore_t cand = { scq[i], b + i };
                        qsa_heap_push_or_replace(wh, &hs, kc, cand);
                    }
                }
                hsz[q] = hs;
            }
        }

        for (uint32_t q = 0u; q < qg_cnt; q++) {
            if (!is_sp[q]) continue;
            uint64_t *m_row = j->slab_mask + (size_t)(t_base + q) * j->n_kv_tot;
            if (fast_mult4) {
                /* Zero-qsort direct 4-bit block nibble bitmask scatter (0-ULP bit-exact!). */
                const qsa_bscore_t *wh = heaps[q];
                const uint32_t hs = hsz[q];
                if (drop_m[q]) {
                    const uint32_t n_kv = j->pos_start + t_base + q + 1u;
                    memset(m_row, 0, (size_t)j->n_kv_tot * sizeof(uint64_t));
                    const uint32_t full_kt = n_kv >> 6;
                    const uint32_t rem_b   = n_kv & 63u;
                    for (uint32_t kt = 0u; kt < full_kt; kt++) m_row[kt] = ~0ULL;
                    if (rem_b != 0u) m_row[full_kt] = (1ULL << rem_b) - 1ULL;
                    for (uint32_t i = 0u; i < hs; i++) {
                        const uint32_t blk = wh[i].blk;
                        m_row[blk >> 4] &= ~(0xFULL << ((blk & 15u) << 2));
                    }
                } else {
                    memset(m_row, 0, (size_t)j->n_kv_tot * sizeof(uint64_t));
                    for (uint32_t i = 0u; i < hs; i++) {
                        const uint32_t blk = wh[i].blk;
                        m_row[blk >> 4] |= (0xFULL << ((blk & 15u) << 2));
                    }
                    if (tail_q[q] != 0u) {
                        const uint32_t tb = n_bid_q[q];
                        m_row[tb >> 4] |= (((1ULL << tail_q[q]) - 1ULL) << ((tb & 15u) << 2));
                    }
                }
            } else {
                if (tail_q[q] != 0u) {
                    qsa_bscore_t cand = { 1e9f, n_bid_q[q] };
                    qsa_heap_push_or_replace(heaps[q], &hsz[q], k_cap_q[q], cand);
                }
                const uint32_t out_n = qsa_idx_finalize_sel_512(heaps[q], hsz[q],
                                                                n_bid_q[q], tail_q[q],
                                                                width_q[q], sel_tmp);
                memset(m_row, 0, (size_t)j->n_kv_tot * sizeof(uint64_t));
                for (uint32_t m = 0u; m < out_n; m++) {
                    const uint32_t tok = sel_tmp[m];
                    m_row[tok >> 6] |= (1ULL << (tok & 63u));
                }
            }
        }
    }
}

static __attribute__((noinline)) void qsa_idx_build_slab_masks(
    q4_engine_ctx_t *ctx, q4_qsa_idx_state_t *ix,
    const float *pre_aux_slab, uint32_t aux_stride, uint32_t iq_off,
    const float *iqnw, float eps, int iqnp1,
    uint32_t pos_start, const int32_t *pos_3d_slab, const float *rope_cs_slab, int is_mr,
    uint32_t bk, uint32_t budget, uint32_t n_kv_tot,
    uint64_t *slab_mask, uint8_t *qt_active, uint16_t *act_kts, uint32_t *out_n_act_kt) {
    qsa_idx_slab_job_t sj;
    sj.ctx          = ctx;
    sj.kb_bf16      = ix->ix_pooled_bf16;
    sj.pre_aux_slab = pre_aux_slab;
    sj.iqnw         = iqnw;
    sj.pos_3d_slab  = pos_3d_slab;
    sj.rope_cs_slab = rope_cs_slab;
    sj.slab_mask    = slab_mask;
    sj.aux_stride   = aux_stride;
    sj.iq_off       = iq_off;
    sj.pos_start    = pos_start;
    sj.bk           = bk;
    sj.budget       = budget;
    sj.dense_max    = qsa_dense_exact_max_nkv(budget);
    sj.n_kv_tot     = n_kv_tot;
    sj.eps          = eps;
    sj.iqnp1        = iqnp1;
    sj.is_mr        = is_mr;
    const uint32_t nw   = q4_session_n_workers(ctx->sess);
    const uint32_t n_q4 = (bk + 3u) >> 2;
    if (nw > 1u && n_q4 > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_idx_slab_select_worker, &sj);
    } else {
        qsa_idx_slab_select_worker(&sj, 0u, 1u);
    }
    /* Compact per-(qt, kt) active flags and list of non-empty physical KV tiles. */
    const uint32_t n_qt = (bk + 7u) >> 3;
    uint32_t n_act = 0u;
    for (uint32_t kt = 0u; kt < n_kv_tot; kt++) {
        uint64_t kt_any = 0ULL;
        for (uint32_t qt = 0u; qt < n_qt; qt++) {
            const uint32_t t0 = qt * 8u;
            const uint32_t q_cnt = (t0 + 8u <= bk) ? 8u : (bk - t0);
            uint64_t u = 0ULL;
            const uint64_t *sm = slab_mask + (size_t)t0 * n_kv_tot + kt;
            for (uint32_t qi = 0u; qi < q_cnt; qi++) {
                u |= sm[(size_t)qi * n_kv_tot];
            }
            const uint8_t a = (u != 0ULL) ? 1u : 0u;
            qt_active[(size_t)qt * n_kv_tot + kt] = a;
            kt_any |= u;
        }
        if (kt_any != 0ULL) {
            act_kts[n_act++] = (uint16_t)kt;
        }
    }
    *out_n_act_kt = n_act;
}

#ifdef __hexagon__
static __attribute__((noinline)) void qsa_attn_sparse_mask_fallback(
    q4_engine_ctx_t *ctx, qsa_u8_ws_t *ws, uint32_t slot,
    const float *q_heads, const float *q_full, const float *v_center,
    float scale, uint32_t bk, uint32_t n_kv_tot,
    const uint64_t *slab_mask, float *slab_out) {
    /* Wave 2B-3C (llama.cpp#34959): Depth-gated union-2 at n_kv >= 8192 (n_kv_tot >= 128)
     * halves K/V gather DDR loads vs 1-query while preserving exact per-query causal masks! */
    if (ws != NULL && n_kv_tot >= 128u && bk >= 2u) {
        uint32_t t = 0u;
        for (; t + 2u <= bk; t += 2u) {
            uint32_t n_sel2[2] = { 0u, 0u };
            for (uint32_t q = 0u; q < 2u; q++) {
                const uint64_t *m_row = slab_mask + (size_t)(t + q) * n_kv_tot;
                uint32_t *dst_ids = ws->sel_ids[q];
                uint32_t ns = 0u;
                for (uint32_t kt = 0u; kt < n_kv_tot; kt++) {
                    uint64_t m = m_row[kt];
                    const uint32_t base = kt * 64u;
                    while (m != 0ULL && ns < 2052u) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(m);
                        dst_ids[ns++] = base + bit;
                        m &= (m - 1ULL);
                    }
                }
                n_sel2[q] = ns;
            }
            (void)qsa_attn_sparse_union2_pair(
                ctx, ws, slot,
                q_heads  + (size_t)t * 4096u,
                q_full   + (size_t)t * 8192u,
                v_center, scale, 0u, n_sel2[0], n_sel2[1],
                slab_out + (size_t)t * 4096u);
        }
        if (t < bk) {
            uint32_t *sel_ids = ws->sel_ids[0];
            const uint64_t *m_row = slab_mask + (size_t)t * n_kv_tot;
            uint32_t n_sel = 0u;
            for (uint32_t kt = 0u; kt < n_kv_tot; kt++) {
                uint64_t m = m_row[kt];
                const uint32_t base = kt * 64u;
                while (m != 0ULL && n_sel < 2052u) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(m);
                    sel_ids[n_sel++] = base + bit;
                    m &= (m - 1ULL);
                }
            }
            qsa_attn_dispatch_fast(ctx, slot,
                                   q_heads  + (size_t)t * 4096u,
                                   q_full   + (size_t)t * 8192u,
                                   v_center, sel_ids, n_sel, scale,
                                   slab_out + (size_t)t * 4096u);
        }
        return;
    }
    uint32_t *sel_ids = ws ? ws->sel_ids[0] : ctx->qsa_sel_buf;
    for (uint32_t t = 0u; t < bk; t++) {
        const uint64_t *m_row = slab_mask + (size_t)t * n_kv_tot;
        uint32_t n_sel = 0u;
        for (uint32_t kt = 0u; kt < n_kv_tot; kt++) {
            uint64_t m = m_row[kt];
            const uint32_t base = kt * 64u;
            while (m != 0ULL && n_sel < 2052u) {
                uint32_t bit = (uint32_t)__builtin_ctzll(m);
                sel_ids[n_sel++] = base + bit;
                m &= (m - 1ULL);
            }
        }
        qsa_attn_dispatch_fast(ctx, slot,
                               q_heads  + (size_t)t * 4096u,
                               q_full   + (size_t)t * 8192u,
                               v_center, sel_ids, n_sel, scale,
                               slab_out + (size_t)t * 4096u);
    }
}
#else
/* Wave 2B-3C host-ref verifier for depth-gated union-2 sparse attention! */
int q4_qsa_w2b3_host_verify_union2(q4_engine_ctx_t *ctx, uint32_t slot,
                                   const float *q_heads_pair, const float *q_full_pair,
                                   const float *v_center, float scale,
                                   const uint32_t *sel0, uint32_t n0,
                                   const uint32_t *sel1, uint32_t n1,
                                   float *gated_pair_out, uint32_t *out_n_ublk) {
    if (!ctx || !q_heads_pair || !q_full_pair || !gated_pair_out || !sel0 || !sel1 ||
        n0 > 2052u || n1 > 2052u) {
        return Q4_ERR_INVALID_ARG;
    }
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    if (!ws) return Q4_ERR_INTERNAL;
    memcpy(ws->sel_ids[0], sel0, (size_t)n0 * sizeof(uint32_t));
    memcpy(ws->sel_ids[1], sel1, (size_t)n1 * sizeof(uint32_t));
    if (out_n_ublk) *out_n_ublk = qsa_build_union2_blocks(ws, 0u, n0, n1);
    return qsa_attn_sparse_union2_pair(ctx, ws, slot, q_heads_pair, q_full_pair,
                                       v_center, scale, 0u, n0, n1, gated_pair_out);
}
#endif

static __attribute__((noinline)) int qsa_layer_causal_full_stok(
    q4_engine_ctx_t *ctx, uint32_t layer_id,
    const float *pre_q, const float *pre_aux_1664,
    uint32_t s_tok, uint32_t pos_start, const int32_t *pos_3d,
    uint32_t step_flags, float *o_gated_out, q4_prof_t *prof) {
    const int8_t slot_i = ctx->qsa_slot[layer_id];
    if (slot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t slot = (uint32_t)slot_i;
    const uint32_t slab_k = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                          ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const uint32_t max_n_kv  = pos_start + s_tok;
    const uint32_t dense_max = qsa_dense_exact_max_nkv(budget);
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int is_mr   = (pos_3d != NULL) ? 1 : 0;

    if (ctx->state->qsa_k_idx_pending != 0ULL) {
        q4_dcache_invalidate((const void *)(uintptr_t)ctx->state->qsa_k_idx_pending,
                             sizeof(q4_kv_paging_desc_t));
    }
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const uint32_t ring_min_pos = (kvp && slot <= Q4_QSA_LAYERS)
                                ? (ctx->qsa_evicted_pages[slot] * 64u) : 0u;
    const int aligned_io = ((((uintptr_t)pre_q | (uintptr_t)pre_aux_1664 |
                              (uintptr_t)o_gated_out) & 127u) == 0u) ? 1 : 0;

    /* Verify slab-safe aliasing: writing o_gated_out[t0..t0+bk) must never overwrite unread
     * future pre_q[(t0+bk)..s_tok) (always true when o_gated_out == pre_q or disjoint!). */
    int safe_alias = 1;
    const uintptr_t pq_end = (uintptr_t)(pre_q + (size_t)s_tok * 8192u);
    for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
        const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
        if (t0 + bk < s_tok) {
            const uintptr_t og_lo = (uintptr_t)(o_gated_out + (size_t)t0 * 4096u);
            const uintptr_t og_hi = (uintptr_t)(o_gated_out + (size_t)(t0 + bk) * 4096u);
            const uintptr_t fut_pq = (uintptr_t)(pre_q + (size_t)(t0 + bk) * 8192u);
            if (og_lo < pq_end && fut_pq < og_hi) {
                safe_alias = 0;
                break;
            }
        }
    }

    const q4_tensor_view_t *w_qn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q_NORM];
    const q4_tensor_view_t *w_kn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_K_NORM];
    const q4_tensor_view_t *w_iq  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_PROJ];
    const q4_tensor_view_t *w_iqn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM];
    const q4_tensor_view_t *w_ik  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_PROJ];
    const q4_tensor_view_t *w_ikn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM];
    const q4_tensor_view_t *w_vc  = &ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER];

    const int has_idx_k   = (w_ik->data && w_ikn->data) ? 1 : 0;
    const int has_idx     = (has_idx_k && w_iq->data && w_iqn->data) ? 1 : 0;
    const int need_sparse = (has_idx && max_n_kv > dense_max) ? 1 : 0;

    const int base_fast_ok = (!use_ref && aligned_io && safe_alias &&
                              ring_min_pos == 0u &&
                              !ctx->host_kv_store_fn && !ctx->host_kv_load_fn &&
                              !ctx->loop_extra_pass &&
                              !ctx->dbg.on_tensor && !ctx->dbg.buf &&
                              ctx->buf_hc_u != NULL && ctx->buf_tmp_b != NULL &&
                              ctx->buf_tmp_c != NULL && ctx->worker_dq != NULL) ? 1 : 0;

    int can_fast_full = (base_fast_ok && !need_sparse) ? 1 : 0;
#ifdef __hexagon__
    const uint32_t n_kv_tot_chk = (max_n_kv + 63u) >> 6;
    if (base_fast_ok && need_sparse &&
        (ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
         ctx->state->kv_format == Q4_KV_FMT_INT8_SYM) &&
        !qsa_kvp_ext40_idx_active(ctx, kvp) &&
        s_tok >= 16u && n_kv_tot_chk > 0u) {
        /* D3 (TileWeave Br=64) handles ANY long-context sparse P (5K -> 115K+ -> 1M) at fixed
         * <= 4.4 MiB DDR even when 1x KV prepack exceeds 10 MiB buf_qkvz! */
        can_fast_full = 1;
    }
#endif

    if (!can_fast_full) {
        /* Sparse fallback (host-ref / non-HMX / ext40 / extreme P), --ref-c, or debug: chunked loop! */
        for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
            const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
            const int32_t *p3_sub = pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL;
            int rc = q4_qsa_layer_impl(ctx, layer_id, NULL,
                                       pre_q + (size_t)t0 * 8192u,
                                       pre_aux_1664 + (size_t)t0 * 1664u,
                                       bk, pos_start + t0, p3_sub, step_flags,
                                       NULL, o_gated_out + (size_t)t0 * 4096u, prof);
            if (rc != Q4_OK) return rc;
        }
        return Q4_OK;
    }

    /* Pre-evict oldest ring pages if kvp active */
    if (kvp && slot <= Q4_QSA_LAYERS) {
        const uint32_t ring_pages = kvp->ring_cap_toks >> 6;
        const uint32_t need_pages = (max_n_kv + 63u) >> 6;
        if (need_pages > ctx->qsa_evicted_pages[slot] + ring_pages) {
            int rce0 = qsa_kvp_evict_to(ctx, slot, need_pages - ring_pages);
            if (rce0 != Q4_OK) return rce0;
            /* If eviction moved ring_min_pos > 0, fall back to cold-capable chunked path. */
            if (ctx->qsa_evicted_pages[slot] > 0u) {
                for (uint32_t t0 = 0u; t0 < s_tok; t0 += slab_k) {
                    const uint32_t bk = (s_tok - t0 > slab_k) ? slab_k : (s_tok - t0);
                    const int32_t *p3_sub = pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL;
                    int rc = q4_qsa_layer_impl(ctx, layer_id, NULL,
                                               pre_q + (size_t)t0 * 8192u,
                                               pre_aux_1664 + (size_t)t0 * 1664u,
                                               bk, pos_start + t0, p3_sub, step_flags,
                                               NULL, o_gated_out + (size_t)t0 * 4096u, prof);
                    if (rc != Q4_OK) return rc;
                }
                return Q4_OK;
            }
        }
    }

    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                      ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;

    float *qsa_scr     = ctx->buf_hc_u;
    float *qnw         = qsa_scr +   0u; /* [256] */
    float *knw         = qsa_scr + 256u; /* [256] */
    float *iqnw        = qsa_scr + 512u; /* [128] */
    float *iknw        = qsa_scr + 640u; /* [128] */
    float *vcenter_buf = qsa_scr + 768u; /* [512] */
    const float *v_center = NULL;
    q4_tensor_load_f32(w_qn, qnw, 256u);
    q4_tensor_load_f32(w_kn, knw, 256u);
    if (w_vc->data) {
        q4_tensor_load_f32(w_vc, vcenter_buf, 512u);
        v_center = vcenter_buf;
    }
    const int qnp1 = qsa_norm_p1(ctx, w_qn);
    const int knp1 = qsa_norm_p1(ctx, w_kn);
    const uint32_t nw = q4_session_n_workers(ctx->sess);
#ifdef __hexagon__
    int iqnp1 = 0;
    if (need_sparse) {
        q4_tensor_load_f32(w_iqn, iqnw, Q4_QSA_IDX_DIM);
        iqnp1 = qsa_norm_p1(ctx, w_iqn);
    }
#else
    (void)iqnw;
#endif

    /* Carve 128B-aligned 1x RoPE (cos[32], sin[32]) cache [s_tok, 64] (<= 512 KiB) from
     * dead ctx->buf_out (+0 B RAM; unlike ctx->buf_R which stays live in q4_agent_mb_run_layer,
     * ctx->buf_out is dead across all q4_qsa_layer_causal_batched callers!). */
    float *rope_cs_all = NULL;
    if (ctx->buf_out != NULL && ((uintptr_t)ctx->buf_out & 127u) == 0u &&
        (size_t)ctx->max_batch_k * 2048u >= (size_t)s_tok * 64u) {
        const uintptr_t r0 = (uintptr_t)ctx->buf_out;
        const uintptr_t r1 = r0 + (size_t)s_tok * 64u * sizeof(float);
        const uintptr_t p0 = (uintptr_t)pre_q;
        const uintptr_t p1 = (uintptr_t)(pre_q + (size_t)s_tok * 8192u);
        const uintptr_t a0 = (uintptr_t)pre_aux_1664;
        const uintptr_t a1 = (uintptr_t)(pre_aux_1664 + (size_t)s_tok * 1664u);
        const uintptr_t o0 = (uintptr_t)o_gated_out;
        const uintptr_t o1 = (uintptr_t)(o_gated_out + (size_t)s_tok * 4096u);
        const uintptr_t m0 = (uintptr_t)pos_3d;
        const uintptr_t m1 = pos_3d ? (uintptr_t)(pos_3d + (size_t)s_tok * 3u) : 0u;
        if (!(r0 < p1 && p0 < r1) && !(r0 < a1 && a0 < r1) && !(r0 < o1 && o0 < r1) &&
            (!pos_3d || !(r0 < m1 && m0 < r1))) {
            rope_cs_all = ctx->buf_out;
        }
    }

    /* 1. Single 8T pass: K RMSNorm + NeoX/3D M-RoPE + KV store + 1x (cos,sin) cache for ALL s_tok tokens! */
    if (slot < Q4_QSA_LAYERS) {
        if (pos_start < ctx->qsa_fp16_tail_high_pos[slot]) {
            q4_qsa_fp16_tail_invalidate_from(ctx, slot, pos_start);
        }
        (void)qsa_ensure_fp16_tail(ctx);
    }
    uint64_t c0 = q4_read_pcycles();
    qsa_full_stok_kv_job_t kvj;
    kvj.ctx          = ctx;
    kvj.slot         = slot;
    kvj.pos_start    = pos_start;
    kvj.s_tok        = s_tok;
    kvj.tail_min_pos = (max_n_kv > Q4_QSA_FP16_TAIL_W) ? (max_n_kv - Q4_QSA_FP16_TAIL_W) : 0u;
    kvj.pre_aux_1664 = pre_aux_1664;
    kvj.knw          = knw;
    kvj.v_center     = v_center;
    kvj.pos_3d       = pos_3d;
    kvj.rope_cs_all  = rope_cs_all;
    kvj.eps          = eps;
    kvj.knp1         = knp1;
    kvj.is_mr        = is_mr;
    kvj.err_rc       = Q4_OK;
    if (nw > 1u && s_tok > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_full_stok_kv_worker, &kvj);
    } else {
        qsa_full_stok_kv_worker(&kvj, 0u, 1u);
    }
    if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - c0;
    if (kvj.err_rc != Q4_OK) return kvj.err_rc;
    if (slot < Q4_QSA_LAYERS && max_n_kv > ctx->qsa_fp16_tail_high_pos[slot]) {
        ctx->qsa_fp16_tail_high_pos[slot] = max_n_kv;
    }

    /* 2. Single 8T pass: Causal R=4 indexer K append directly from pre_aux_1664 + 1536! */
    if (has_idx_k) {
        uint64_t ic0 = q4_read_pcycles();
        q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
        const int iknp1 = qsa_norm_p1(ctx, w_ikn);
        int rc_ix = qsa_idx_append_batch_ex(ctx, slot, pos_start, s_tok,
                                            pre_aux_1664 + 1536u, 1664u, 1,
                                            iknw, eps, iknp1, pos_3d, is_mr, rope_cs_all);
        if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
        if (rc_ix != Q4_OK) return rc_ix;
    }

    /* 3. Wave 3D (W3D-2a/2b) + Wave 4E (W4E-1): 1x K_acc=256 KV croton pre-pack + optional
     *    sparse slab bitmasks + compact FP16 gate inside idle ctx->buf_qkvz (10.00 MiB)! */
#ifdef __hexagon__
    uint8_t  *kv_pre_banks = NULL;
    float    *kv_pre_sc_w  = NULL;
    float    *kv_pre_sc_v  = NULL;
    uint16_t *gate_f16_buf = NULL;
    uint64_t *sp_slab_mask = NULL;
    uint8_t  *sp_qt_active = NULL;
    uint16_t *sp_act_kts   = NULL;
    int       use_tw64_sp  = 0;
    uint32_t  hmx_slab_k   = slab_k;
    qsa_u8_ws_t *ws = qsa_ensure_u8_ws(ctx);
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const uint32_t n_kv_tot = (max_n_kv + 63u) >> 6;
    if (need_sparse && !qsa_idx_ready_bf16(ix, max_n_kv >> 2)) return Q4_ERR_INTERNAL;
    const int want_hmx = ((step_flags & Q4_STEP_FLAG_USE_HMX) != 0u &&
                          ws != NULL &&
                          (ctx->state->kv_format == Q4_KV_FMT_K8V4_G64 ||
                           ctx->state->kv_format == Q4_KV_FMT_INT8_SYM) &&
                          s_tok >= 16u && n_kv_tot > 0u) ? 1 : 0;
    if (want_hmx && ctx->buf_qkvz != NULL) {
        const size_t banks_b = (size_t)n_kv_tot * QSA_HMX_KV_TILE_K256_BYTES;
        const size_t scw_b   = ((size_t)n_kv_tot * 128u * sizeof(float) + 127u) & ~(size_t)127u;
        const size_t scv_b   = ((size_t)n_kv_tot * 2u * sizeof(float) + 127u) & ~(size_t)127u;
        const size_t need_b  = banks_b + scw_b + scv_b;
        const size_t pool_b  = ctx->buf_qkvz_pool_elems * sizeof(float);
        /* Wave 4C (W4C-Q2): Prefer slab_k=192 (48 tiles: exact 8T balance 24/8=3!) when VTCM
         * fits full 3.00 MiB FP32 o_acc_buf (0 DDR O_acc R/W across all KV tiles!). */
        q4_vtcm_arena_t *vtcm_q = q4_session_vtcm(ctx->sess);
        qsa_hmx_vtcm_layout_t vchk;
        const int vtcm_oa192 = (vtcm_q && vtcm_q->overlay_base &&
                                qsa_hmx_plan_vtcm_ex(&vchk, (uintptr_t)vtcm_q->overlay_base,
                                                     vtcm_q->overlay_bytes, 48u, 1) &&
                                vchk.has_o_acc) ? 1 : 0;
        const uint32_t cand_sk = (slab_k >= 128u && s_tok > 128u) ? (vtcm_oa192 ? 192u : 256u) : slab_k;
        const size_t sp_mask_b = need_sparse ? (((size_t)cand_sk * n_kv_tot * sizeof(uint64_t) + 127u) & ~(size_t)127u) : 0u;
        const size_t sp_qta_b  = need_sparse ? (((size_t)((cand_sk + 7u) >> 3) * n_kv_tot + 127u) & ~(size_t)127u) : 0u;
        const size_t sp_akt_b  = need_sparse ? (((size_t)n_kv_tot * sizeof(uint16_t) + 127u) & ~(size_t)127u) : 0u;
        const size_t sp_meta_b = sp_mask_b + sp_qta_b + sp_akt_b;
        const size_t gate_b    = (size_t)cand_sk * 4096u * sizeof(uint16_t);
        const size_t tot_b     = (need_b + sp_meta_b + gate_b <= pool_b)
                               ? (need_b + sp_meta_b + gate_b) : (need_b + sp_meta_b);
        /* Verify buf_qkvz does not alias pre_q, o_gated_out, or (if sparse) pre_aux_1664. */
        const uintptr_t qv0 = (uintptr_t)ctx->buf_qkvz;
        const uintptr_t qv1 = qv0 + (tot_b <= pool_b ? tot_b : pool_b);
        const uintptr_t p0  = (uintptr_t)pre_q;
        const uintptr_t p1  = (uintptr_t)(pre_q + (size_t)s_tok * 8192u);
        const uintptr_t a0  = (uintptr_t)pre_aux_1664;
        const uintptr_t a1  = (uintptr_t)(pre_aux_1664 + (size_t)s_tok * 1664u);
        const uintptr_t o0  = (uintptr_t)o_gated_out;
        const uintptr_t o1  = (uintptr_t)(o_gated_out + (size_t)s_tok * 4096u);
        const int no_alias  = !(qv0 < p1 && p0 < qv1) && !(qv0 < o1 && o0 < qv1) &&
                              (!need_sparse || !(qv0 < a1 && a0 < qv1));
        if (need_b + sp_meta_b <= pool_b && no_alias) {
            uint64_t pc0 = q4_read_pcycles();
            uint8_t *base = (uint8_t *)ctx->buf_qkvz;
            if (qsa_hmx_prepack_kv_all(ctx, ws, slot, v_center, max_n_kv, scale, 1,
                                       base,
                                       (float *)(base + banks_b),
                                       (float *)(base + banks_b + scw_b)) == Q4_OK) {
                kv_pre_banks = base;
                kv_pre_sc_w  = (float *)(base + banks_b);
                kv_pre_sc_v  = (float *)(base + banks_b + scw_b);
                hmx_slab_k   = cand_sk;
                if (need_sparse) {
                    sp_slab_mask = (uint64_t *)(base + need_b);
                    sp_qt_active = (uint8_t  *)(base + need_b + sp_mask_b);
                    sp_act_kts   = (uint16_t *)(base + need_b + sp_mask_b + sp_qta_b);
                }
                if (need_b + sp_meta_b + gate_b <= pool_b) {
                    gate_f16_buf = (uint16_t *)(base + need_b + sp_meta_b);
                }
            }
            if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - pc0;
        }
        if (need_sparse && sp_slab_mask == NULL) {
            /* D3 (TileWeave Br=64): P > 5120 (out to 115K+..1M!) — pack ONLY active R=4 cells
             * into 64-cell TileWeave tiles at constant <= 4.4 MiB DDR instead of sparse 64-tok
             * physical tiles! Compact 512 KiB FP16 gate fits inside idle buf_qkvz when non-aliased. */
            use_tw64_sp = 1;
            hmx_slab_k  = (slab_k < QSA_TW64_MAX_Q) ? slab_k : QSA_TW64_MAX_Q;
            const size_t gb64 = (size_t)hmx_slab_k * 4096u * sizeof(uint16_t);
            const uintptr_t g1 = qv0 + gb64;
            if (gb64 <= pool_b &&
                !(qv0 < p1 && p0 < g1) && !(qv0 < o1 && o0 < g1) && !(qv0 < a1 && a0 < g1)) {
                gate_f16_buf = (uint16_t *)ctx->buf_qkvz;
            }
        }
    } else if (need_sparse) {
        use_tw64_sp = 1;
        hmx_slab_k  = (slab_k < QSA_TW64_MAX_Q) ? slab_k : QSA_TW64_MAX_Q;
    }
#else
    const uint32_t hmx_slab_k = slab_k;
#endif

    /* 4. Slab loop (slab_k = 192/256 for K_acc=256 HMX, else <= 128):
     *    zero-copy pre_q -> 8T Q norm+RoPE (+ FP16 gate) -> optional 8T sparse slab indexer
     *    -> split-tile HMX FlashAttention! */
    for (uint32_t t0 = 0u; t0 < s_tok; ) {
        uint32_t bk = (s_tok - t0 > hmx_slab_k) ? hmx_slab_k : (s_tok - t0);
        const float *pq_slab = pre_q + (size_t)t0 * 8192u;
        float       *og_slab = o_gated_out + (size_t)t0 * 4096u;
        uintptr_t og_lo = (uintptr_t)og_slab;
        uintptr_t og_hi = (uintptr_t)(og_slab + (size_t)bk * 4096u);
        uintptr_t pq_lo = (uintptr_t)pq_slab;
        int direct_og   = !(og_lo < pq_end && pq_lo < og_hi);
        if (!direct_og && bk > slab_k) {
            bk = slab_k;
            og_hi = (uintptr_t)(og_slab + (size_t)bk * 4096u);
            direct_og = !(og_lo < pq_end && pq_lo < og_hi);
        }
        float *slab_out = direct_og ? og_slab : ctx->buf_tmp_c;

        uint64_t qc0 = q4_read_pcycles();
        const int32_t *p3_slab = pos_3d      ? (pos_3d      + (size_t)t0 * 3u)  : NULL;
        const float   *rc_slab = rope_cs_all ? (rope_cs_all + (size_t)t0 * 64u) : NULL;
        qsa_full_stok_q_job_t qj;
        qj.ctx          = ctx;
        qj.pre_q_slab   = pq_slab;
        qj.q_heads      = ctx->buf_tmp_b;
#ifdef __hexagon__
        qj.gate_f16     = gate_f16_buf;
#else
        qj.gate_f16     = NULL;
#endif
        qj.qnw          = qnw;
        qj.pos_3d_slab  = p3_slab;
        qj.rope_cs_slab = rc_slab;
        qj.pos_start    = pos_start + t0;
        qj.bk           = bk;
        qj.eps          = eps;
        qj.qnp1         = qnp1;
        qj.is_mr        = is_mr;
        if (nw > 1u && bk > 1u) {
            q4_pool_dispatch(ctx->sess, qsa_full_stok_q_worker, &qj);
        } else {
            qsa_full_stok_q_worker(&qj, 0u, 1u);
        }
        if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - qc0;

#ifdef __hexagon__
        qsa_sparse_slab_t sp_slab;
        memset(&sp_slab, 0, sizeof(sp_slab));
        const qsa_sparse_slab_t *sp_ptr = NULL;
        const int slab_is_tw64   = (use_tw64_sp && (pos_start + t0 + bk) > dense_max) ? 1 : 0;
        const int slab_is_sparse = (!slab_is_tw64 && need_sparse && sp_slab_mask != NULL &&
                                    (pos_start + t0 + bk) > dense_max) ? 1 : 0;
        if (slab_is_tw64) {
            uint64_t ic0 = q4_read_pcycles();
            qsa_tw64_ws_hdr_t *tw = qsa_ensure_tw64_ws(ctx, (pos_start + t0 + bk + 3u) >> 2, &ws);
            if (!tw || !ws) return Q4_ERR_INTERNAL;
            qsa_tw64_idx_job_t ij;
            ij.ctx = ctx; ij.tw = tw; ij.kb_bf16 = ix->ix_pooled_bf16;
            ij.iq_base = pre_aux_1664 + (size_t)t0 * 1664u;
            ij.iqnw = iqnw; ij.pos_3d_sub = p3_slab; ij.rope_cs_sub = rc_slab;
            ij.iq_stride = 1664u; ij.iq_off = 1024u;
            ij.pos_start = pos_start + t0; ij.q_cnt = bk;
            ij.budget = budget; ij.dense_max = dense_max;
            ij.eps = eps; ij.iqnp1 = iqnp1; ij.is_mr = is_mr;
            if (nw > 1u && ((bk + 3u) >> 2) > 1u) {
                q4_pool_dispatch(ctx->sess, qsa_tw64_idx_worker, &ij);
            } else {
                qsa_tw64_idx_worker(&ij, 0u, 1u);
            }
            qsa_tw64_plan_t plan;
            int rcp = qsa_tw64_build_plan(ctx, slot, tw, bk, &plan);
            if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
            if (rcp != Q4_OK) return rcp;

            uint64_t ac0_tw = q4_read_pcycles();
            int rca = qsa_tw64_exec_attn(ctx, ws, tw, &plan, slot, bk,
                                         ctx->buf_tmp_b, pq_slab, gate_f16_buf,
                                         v_center, scale, step_flags, slab_out);
            if (rcp == Q4_OK && rca != Q4_OK) return rca;
            if (!direct_og) {
                const uint32_t n_vecs = (bk * 4096u) >> 5;
                qsa_copy_128b_job_t cj = { og_slab, slab_out, n_vecs };
                if (nw > 1u && n_vecs >= nw) q4_pool_dispatch(ctx->sess, qsa_copy_128b_worker, &cj);
                else                         qsa_copy_128b_worker(&cj, 0u, 1u);
            }
            if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0_tw;
            t0 += bk;
            continue;
        }
        if (slab_is_sparse) {
            uint64_t ic0 = q4_read_pcycles();
            uint32_t n_act_kt = 0u;
            qsa_idx_build_slab_masks(ctx, ix, pre_aux_1664 + (size_t)t0 * 1664u,
                                     1664u, 1024u, iqnw, eps, iqnp1,
                                     pos_start + t0, p3_slab, rc_slab, is_mr,
                                     bk, budget, n_kv_tot,
                                     sp_slab_mask, sp_qt_active, sp_act_kts, &n_act_kt);
            sp_slab.slab_mask   = sp_slab_mask;
            sp_slab.qt_active   = sp_qt_active;
            sp_slab.act_kts     = sp_act_kts;
            sp_slab.n_act_kt    = n_act_kt;
            sp_slab.mask_stride = n_kv_tot;
            sp_slab.max_n_kv    = max_n_kv;
            sp_ptr              = &sp_slab;
            if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
        }
#endif

        uint64_t ac0 = q4_read_pcycles();
        int hmx_done = 0;
#ifdef __hexagon__
        if ((bk >= 16u || slab_is_sparse) && (step_flags & Q4_STEP_FLAG_USE_HMX) && ws != NULL) {
            if (qsa_attn_hmx_run_core_sp(ctx, ws, slot, ctx->buf_tmp_b, pq_slab, gate_f16_buf,
                                         v_center, slab_out, pos_start + t0, bk, scale,
                                         NULL, NULL, 0u,
                                         kv_pre_banks, kv_pre_sc_w, kv_pre_sc_v,
                                         sp_ptr, (kv_pre_banks != NULL) ? 1 : 0,
                                         step_flags) == Q4_OK) {
                hmx_done = 1;
            }
        }
#endif
        if (!hmx_done) {
#ifdef __hexagon__
            if (slab_is_sparse) {
                qsa_attn_sparse_mask_fallback(ctx, ws, slot, ctx->buf_tmp_b, pq_slab,
                                              v_center, scale, bk, n_kv_tot,
                                              sp_slab_mask, slab_out);
            } else
#endif
            {
                /* If bk > slab_k and HMX declined, run union8 dense in <= slab_k chunks! */
                for (uint32_t sub = 0u; sub < bk; sub += slab_k) {
                    const uint32_t sbk = (bk - sub > slab_k) ? slab_k : (bk - sub);
                    int rc_u8 = qsa_attn_batch_union8_run_ex(ctx, slot, sbk, pos_start + t0 + sub,
                                                             scale, v_center,
                                                             ctx->buf_tmp_b + (size_t)sub * 4096u,
                                                             pq_slab + (size_t)sub * 8192u,
                                                             slab_out + (size_t)sub * 4096u);
                    if (rc_u8 != Q4_OK) return rc_u8;
                }
            }
        }
        if (!direct_og) {
            const uint32_t n_vecs = (bk * 4096u) >> 5; /* 128 x 128B vectors/token */
            qsa_copy_128b_job_t cj = { og_slab, slab_out, n_vecs };
            if (nw > 1u && n_vecs >= nw) {
                q4_pool_dispatch(ctx->sess, qsa_copy_128b_worker, &cj);
            } else {
                qsa_copy_128b_worker(&cj, 0u, 1u);
            }
        }
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
        t0 += bk;
    }

    if (kvp) {
        int rce = qsa_kvp_evict_if_needed(ctx, slot, max_n_kv);
        if (rce != Q4_OK) return rce;
    }
    return Q4_OK;
}

int q4_qsa_layer_causal_batched(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                const float *pre_q, const float *pre_aux_1664,
                                uint32_t batch_k, uint32_t pos_start, const int32_t *pos_3d,
                                uint32_t step_flags, float *o_gated_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || !pre_q || !pre_aux_1664 || !o_gated_out ||
        layer_id >= Q4_MAX_LAYERS_TOTAL || batch_k == 0u || batch_k > Q4_TWO_PASS_MAX_STOK) {
        return Q4_ERR_INVALID_ARG;
    }
    const int nomut = (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) ? 1 : 0;
    if (!nomut && !ctx->loop_extra_pass &&
        (batch_k > ctx->max_batch_k ||
         (batch_k >= 16u && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS)))) {
        return qsa_layer_causal_full_stok(ctx, layer_id, pre_q, pre_aux_1664,
                                          batch_k, pos_start, pos_3d, step_flags, o_gated_out, prof);
    }
    if (batch_k > ctx->max_batch_k) return Q4_ERR_INVALID_ARG;
    return q4_qsa_layer_impl(ctx, layer_id, NULL, pre_q, pre_aux_1664,
                             batch_k, pos_start, pos_3d, step_flags, NULL, o_gated_out, prof);
}

/* Wave-14C-2: In-place forward KV slot compaction for winning tree path (dst_pos <= src_pos). */
static __attribute__((noinline)) int qsa_kv_copy_slot(
    q4_engine_ctx_t *ctx, uint32_t slot, uint32_t dst_pos, uint32_t src_pos) {
    if (dst_pos == src_pos) return Q4_OK;
    if (ctx->host_kv_store_fn && ctx->host_kv_load_fn) {
        float *kv_tmp = ctx->buf_tmp_b ? ctx->buf_tmp_b : ctx->worker_dq;
        float *kv_alloc = NULL;
        if (!kv_tmp) {
            kv_alloc = (float *)malloc(1024u * sizeof(float));
            if (!kv_alloc) return Q4_ERR_INTERNAL;
            kv_tmp = kv_alloc;
        }
        float *k_512 = kv_tmp;
        float *v_512 = kv_tmp + 512u;
        int rc = Q4_OK;
        for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
            rc = ctx->host_kv_load_fn(ctx->host_kv_user, slot, src_pos, kh,
                                      k_512 + (size_t)kh * 256u, v_512 + (size_t)kh * 256u);
            if (rc != Q4_OK) break;
        }
        if (rc == Q4_OK) {
            rc = ctx->host_kv_store_fn(ctx->host_kv_user, slot, dst_pos, k_512, v_512);
        }
        free(kv_alloc);
        return rc;
    }
    const q4_state_desc_t *st = ctx->state;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const uint32_t max_pos = kvp ? kvp->logical_max_ctx : st->max_ctx_len;
    if (dst_pos >= max_pos || src_pos >= max_pos) return Q4_ERR_CTX_OVERFLOW;

    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb) return Q4_ERR_NOT_INIT;

    uint32_t kbpt, vbpt, sbpt;
    qsa_kv_fmt_bpt(st->kv_format, &kbpt, &vbpt, &sbpt);
    const uint32_t stride_toks = kvp ? kvp->ring_cap_toks : st->max_ctx_len;
    const uint32_t d_slot = kvp ? (dst_pos % kvp->ring_cap_toks) : dst_pos;
    const uint32_t s_slot = kvp ? (src_pos % kvp->ring_cap_toks) : src_pos;
    if (d_slot == s_slot) return Q4_OK;
    const uint64_t d_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)d_slot;
    const uint64_t s_idx = (uint64_t)lidx * (uint64_t)stride_toks + (uint64_t)s_slot;
    if (kb && kbpt) {
        memcpy((void *)(uintptr_t)(kb + d_idx * (uint64_t)kbpt),
               (const void *)(uintptr_t)(kb + s_idx * (uint64_t)kbpt), kbpt);
    }
    if (vb && vbpt) {
        memcpy((void *)(uintptr_t)(vb + d_idx * (uint64_t)vbpt),
               (const void *)(uintptr_t)(vb + s_idx * (uint64_t)vbpt), vbpt);
    }
    if (sb && sbpt) {
        memcpy((void *)(uintptr_t)(sb + d_idx * (uint64_t)sbpt),
               (const void *)(uintptr_t)(sb + s_idx * (uint64_t)sbpt), sbpt);
    }
    qsa_fp16_tail_copy_slot(ctx, slot, dst_pos, src_pos);
    return Q4_OK;
}

int q4_qsa_commit_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path) {
    if (!ctx || !ctx->shadow.active || n_keep > ctx->shadow.batch_k) return Q4_ERR_INVALID_ARG;
    const float eps = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const uint64_t qmask = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;

    for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; l++) {
        if (!q4_layer_is_qsa(qmask, l)) continue;
        uint32_t slot = (uint32_t)ctx->qsa_slot[l];
        if (win_path && n_keep > 0u && ctx->layer_t[l][Q4_TID_ATTN_Q].data) {
            /* Forward in-place compaction (i <= win_path[i] guaranteed -> 0 clobber!). */
            for (uint32_t i = 0u; i < n_keep; i++) {
                const uint32_t src = (uint32_t)win_path[i];
                if (src != i) {
                    int rcc = qsa_kv_copy_slot(ctx, slot,
                                               ctx->shadow.pos_start + i,
                                               ctx->shadow.pos_start + src);
                    if (rcc != Q4_OK) return rcc;
                }
            }
        }
        q4_qsa_fp16_tail_invalidate_from(ctx, slot, ctx->shadow.pos_start + n_keep);
        const q4_tensor_view_t *w_ikn = &ctx->layer_t[l][Q4_TID_INDEXER_K_NORM];
        if (w_ikn->data && ctx->shadow.qsa_ki) {
            float iknw[Q4_QSA_IDX_DIM];
            q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
            int iknp1 = qsa_norm_p1(ctx, w_ikn);
            const int commit_mr = (ctx->shadow.qsa_is_mr && ctx->shadow.qsa_pos3d) ? 1 : 0;
            for (uint32_t t = 0u; t < n_keep; t++) {
                const uint32_t pos = ctx->shadow.pos_start + t;
                const uint32_t ti  = win_path ? (uint32_t)win_path[t] : t;
                const float *ki = ctx->shadow.qsa_ki
                                  + ((size_t)slot * ctx->shadow.max_k + ti) * Q4_QSA_IDX_DIM;
                int32_t pt = commit_mr ? ctx->shadow.qsa_pos3d[ti * 3u + 0u] : (int32_t)pos;
                int32_t ph = commit_mr ? ctx->shadow.qsa_pos3d[ti * 3u + 1u] : (int32_t)pos;
                int32_t pw = commit_mr ? ctx->shadow.qsa_pos3d[ti * 3u + 2u] : (int32_t)pos;
                int rc = qsa_idx_append(ctx, slot, pos, ki, iknw, eps, iknp1,
                                        pt, ph, pw, commit_mr);
                if (rc != Q4_OK) return rc;
            }
        }
        if (n_keep > 0u && ctx->layer_t[l][Q4_TID_ATTN_Q].data) {
            int rce = qsa_kvp_evict_if_needed(ctx, slot, ctx->shadow.pos_start + n_keep);
            if (rce != Q4_OK) return rce;
        }
    }
    return Q4_OK;
}

int q4_qsa_commit(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    return q4_qsa_commit_ex(ctx, n_keep, NULL);
}

/* =========================================================================
 * BS-S1 / Wave-15B Whole-State Q4PC Prefix Cache: Q4IX v2 BF16 Pack / v1+v2 Unpack
 * Layout:
 *   Header (16 B): { magic=0x58493451 ("Q4IX"), ver=2 (or legacy 1), n_slots=11,
 *                    flags(bit0=has_r_mtp, bit1=bf16_pooled) }
 *   Optional r_mtp (32,768 B if flags & 1): float[8192]
 *   11 slots, each: { uint32_t ix_len, n_blks, pad0, pad1;
 *                     float ix_dead[128]; float ix_tail[3*128];
 *                     uint16_t ix_pooled_bf16[n_blks*128] (ver=2, 256 B/blk) OR
 *                     float    ix_pooled[n_blks*128]      (ver=1, 512 B/blk); }
 * ========================================================================= */
typedef struct {
    uint32_t magic;
    uint32_t ver;
    uint32_t n_slots;
    uint32_t flags;
} q4_sync_idx_hdr_t;

typedef struct {
    uint32_t ix_len;
    uint32_t n_blks;
    uint32_t pad0;
    uint32_t pad1;
} q4_sync_idx_slot_hdr_t;

static __attribute__((noinline)) void qsa_bf16_to_f32_128(float *dst, const uint16_t *src) {
    for (uint32_t i = 0u; i < Q4_QSA_IDX_DIM; i++) {
        dst[i] = q4_bf16_to_f32_bits(src[i]);
    }
}

size_t q4_qsa_idx_pack_state(q4_engine_ctx_t *ctx, uint8_t *dst, size_t cap) {
    if (!ctx || !dst || cap < sizeof(q4_sync_idx_hdr_t)) return 0u;
    const uint32_t n_slots = Q4_QSA_LAYERS + 1u;
    const int has_rmtp = (ctx->buf_r_mtp != NULL) ? 1 : 0;
    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    (void)kvp; (void)ext40_on;

    /* Wave-15B: Pack compact Q4IX v2 BF16 (256 B/blk -> up to 27.7K toks inside 17 MiB!). */
    const size_t blk_f32_b  = (size_t)Q4_QSA_IDX_DIM * sizeof(float);
    const size_t blk_bf16_b = (size_t)Q4_QSA_IDX_DIM * sizeof(uint16_t);
    uint64_t need = (uint64_t)sizeof(q4_sync_idx_hdr_t)
                  + (has_rmtp ? ((uint64_t)8192u * sizeof(float)) : 0ULL);
    for (uint32_t s = 0u; s < n_slots; s++) {
        const uint64_t nb  = (uint64_t)(ctx->qsa_idx[s].ix_len >> 2);
        const uint64_t add = (uint64_t)sizeof(q4_sync_idx_slot_hdr_t)
                           + 4ULL * (uint64_t)blk_f32_b
                           + nb * (uint64_t)blk_bf16_b;
        if (add > (uint64_t)cap || need > (uint64_t)cap - add) return 0u;
        need += add;
    }

    size_t pos = 0u;
    q4_sync_idx_hdr_t hdr;
    hdr.magic   = Q4_SYNC_IDX_MAGIC;
    hdr.ver     = Q4_SYNC_IDX_VER_BF16;
    hdr.n_slots = n_slots;
    hdr.flags   = (has_rmtp ? Q4_SYNC_IDX_FLAG_RMTP : 0u) | Q4_SYNC_IDX_FLAG_BF16;
    memcpy(dst + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);

    if (has_rmtp) {
        memcpy(dst + pos, ctx->buf_r_mtp, 8192u * sizeof(float));
        pos += 8192u * sizeof(float);
    }

    for (uint32_t s = 0u; s < n_slots; s++) {
        const q4_qsa_idx_state_t *ix = &ctx->qsa_idx[s];
        const uint32_t nb = ix->ix_len >> 2;
        q4_sync_idx_slot_hdr_t sh;
        sh.ix_len = ix->ix_len;
        sh.n_blks = nb;
        sh.pad0   = 0u;
        sh.pad1   = 0u;
        /* BUG-4: Losslessly pack unfinished R=4 block's 3D M-RoPE start pos (1+21+21+21 = 64 bits)
         * into (pad0, pad1) with 0 B wire delta & 100% backward compat (legacy pad0=pad1=0 -> invalid). */
        if (ix->ix_tail_pos3d_valid && (ix->ix_len & 3u) != 0u) {
            const int32_t pt = ix->ix_tail_pos3d[0];
            const int32_t ph = ix->ix_tail_pos3d[1];
            const int32_t pw = ix->ix_tail_pos3d[2];
            if (pt >= 0 && ph >= 0 && pw >= 0 &&
                pt <= 0x1FFFFF && ph <= 0x1FFFFF && pw <= 0x1FFFFF) {
                const uint64_t packed = 1ULL
                                      | (((uint64_t)(uint32_t)pt & 0x1FFFFFULL) << 1)
                                      | (((uint64_t)(uint32_t)ph & 0x1FFFFFULL) << 22)
                                      | (((uint64_t)(uint32_t)pw & 0x1FFFFFULL) << 43);
                sh.pad0 = (uint32_t)(packed & 0xFFFFFFFFULL);
                sh.pad1 = (uint32_t)(packed >> 32);
            }
        }
        memcpy(dst + pos, &sh, sizeof(sh));
        pos += sizeof(sh);
        memcpy(dst + pos, ix->ix_dead, blk_f32_b);
        pos += blk_f32_b;
        memcpy(dst + pos, ix->ix_tail, 3u * blk_f32_b);
        pos += 3u * blk_f32_b;

        if (nb > 0u) {
            if (ix->ix_pooled && nb <= ix->ix_cap_blocks) {
                for (uint32_t b = 0u; b < nb; b++) {
                    uint16_t btmp[Q4_QSA_IDX_DIM];
                    qsa_f32_to_bf16_128(btmp, ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM);
                    memcpy(dst + pos + (size_t)b * blk_bf16_b, btmp, blk_bf16_b);
                }
            } else if (ix->ix_pooled_bf16 && nb <= ix->ix_bf16_cap_blocks) {
                memcpy(dst + pos, ix->ix_pooled_bf16, (size_t)nb * blk_bf16_b);
            }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            else if (ext40_on && kvp && nb <= kvp->idx_cap_blocks && ctx->worker_dq) {
                q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
                uint16_t *ddr_bf16 = (uint16_t *)ctx->worker_dq; /* 48 KiB = 192 BF16 blocks */
                const uint32_t max_cb = 128u; /* 32 KiB per chunk */
                q4_vtcm_preload_drain(ctx);
                for (uint32_t b0 = 0u; b0 < nb; b0 += max_cb) {
                    const uint32_t cb = (nb - b0 > max_cb) ? max_cb : (nb - b0);
                    const uint32_t cbytes = cb * (uint32_t)blk_bf16_b;
                    const uint64_t src_va64 = kvp->idx_ext40_vaddr
                                            + (uint64_t)s * kvp->idx_layer_stride_b
                                            + (uint64_t)b0 * (uint64_t)blk_bf16_b;
                    if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->qsa.idx_scratch, src_va64, cbytes, 1) == Q4_OK) {
                        (void)q4_dma_wait_all(dma);
                        q4_dcache_invalidate(ddr_bf16, cbytes);
                        if (q4_dma_copy_async_1d(dma, 1u, ddr_bf16, vtcm->qsa.idx_scratch, cbytes, 0) == Q4_OK) {
                            (void)q4_dma_wait_all(dma);
                            q4_dcache_invalidate(ddr_bf16, cbytes);
                            memcpy(dst + pos + (size_t)b0 * blk_bf16_b, ddr_bf16, cbytes);
                        } else {
                            memset(dst + pos + (size_t)b0 * blk_bf16_b, 0, cbytes);
                        }
                    } else {
                        memset(dst + pos + (size_t)b0 * blk_bf16_b, 0, cbytes);
                    }
                }
            }
#endif
            else {
                memset(dst + pos, 0, (size_t)nb * blk_bf16_b);
            }
            pos += (size_t)nb * blk_bf16_b;
        }
    }
    return pos;
}

int q4_qsa_idx_unpack_state(q4_engine_ctx_t *ctx, const uint8_t *src, size_t len) {
    if (!ctx || !src || len < sizeof(q4_sync_idx_hdr_t)) return Q4_ERR_INVALID_ARG;
    q4_sync_idx_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4_SYNC_IDX_MAGIC ||
        (hdr.ver != Q4_SYNC_IDX_VER && hdr.ver != Q4_SYNC_IDX_VER_BF16) ||
        hdr.n_slots != (Q4_QSA_LAYERS + 1u)) {
        return Q4_ERR_BAD_MAGIC;
    }

    const int    is_bf16    = (hdr.ver == Q4_SYNC_IDX_VER_BF16) ? 1 : 0;
    const size_t blk_f32_b  = (size_t)Q4_QSA_IDX_DIM * sizeof(float);
    const size_t blk_bf16_b = (size_t)Q4_QSA_IDX_DIM * sizeof(uint16_t);
    const size_t blk_wire_b = is_bf16 ? blk_bf16_b : blk_f32_b;

    size_t pos = sizeof(hdr);
    if (hdr.flags & Q4_SYNC_IDX_FLAG_RMTP) {
        if (len - pos < 8192u * sizeof(float)) return Q4_ERR_INVALID_ARG;
        if (ctx->buf_r_mtp) {
            memcpy(ctx->buf_r_mtp, src + pos, 8192u * sizeof(float));
        }
        pos += 8192u * sizeof(float);
    }

    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    (void)kvp; (void)ext40_on;

    for (uint32_t s = 0u; s < hdr.n_slots; s++) {
        const size_t min_slot = sizeof(q4_sync_idx_slot_hdr_t) + 4u * blk_f32_b;
        if (len - pos < min_slot) return Q4_ERR_INVALID_ARG;
        q4_sync_idx_slot_hdr_t sh;
        memcpy(&sh, src + pos, sizeof(sh));
        pos += sizeof(sh);

        if (sh.n_blks != (sh.ix_len >> 2)) return Q4_ERR_INVALID_ARG;
        const uint64_t pooled_b64 = (uint64_t)sh.n_blks * (uint64_t)blk_wire_b;
        if (pooled_b64 > (uint64_t)(len - pos - 4u * blk_f32_b)) {
            return Q4_ERR_INVALID_ARG;
        }
        const size_t pooled_b = (size_t)pooled_b64;

        q4_qsa_idx_state_t *ix = &ctx->qsa_idx[s];
        ix->ix_len   = sh.ix_len;
        ix->snap_len = 0u;
        memset(ix->ix_tail_pos3d, 0, sizeof(ix->ix_tail_pos3d));
        ix->ix_tail_pos3d_valid = 0u;
        if ((sh.pad0 & 1u) != 0u && (sh.ix_len & 3u) != 0u) {
            const uint64_t packed = (uint64_t)sh.pad0 | ((uint64_t)sh.pad1 << 32);
            ix->ix_tail_pos3d[0]    = (int32_t)((packed >> 1)  & 0x1FFFFFULL);
            ix->ix_tail_pos3d[1]    = (int32_t)((packed >> 22) & 0x1FFFFFULL);
            ix->ix_tail_pos3d[2]    = (int32_t)((packed >> 43) & 0x1FFFFFULL);
            ix->ix_tail_pos3d_valid = 1u;
        }
        memset(ix->snap_tail_pos3d, 0, sizeof(ix->snap_tail_pos3d));
        ix->snap_tail_pos3d_valid = 0u;
        memcpy(ix->ix_dead, src + pos, blk_f32_b);
        pos += blk_f32_b;
        memcpy(ix->ix_tail, src + pos, 3u * blk_f32_b);
        pos += 3u * blk_f32_b;
        qsa_f32_to_bf16_128(ix->ix_dead_bf16, ix->ix_dead);
        for (uint32_t r = 0u; r < 4u; r++) ix->ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;

        if (sh.ix_len > 0u) {
            const uint8_t *p_src = src + pos;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            if (ext40_on && kvp) {
                if (sh.n_blks + 1u > kvp->idx_cap_blocks) return Q4_ERR_CTX_OVERFLOW;
                if (!ctx->worker_dq) return Q4_ERR_INTERNAL;
                q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
                uint16_t *ddr_bf16 = (uint16_t *)ctx->worker_dq;
                const uint32_t tot_w = sh.n_blks + 1u; /* blocks [0..n_blks-1] + dead at n_blks */
                const uint32_t max_cb = 128u;
                q4_vtcm_preload_drain(ctx);
                for (uint32_t b0 = 0u; b0 < tot_w; b0 += max_cb) {
                    const uint32_t cb = (tot_w - b0 > max_cb) ? max_cb : (tot_w - b0);
                    for (uint32_t j = 0u; j < cb; j++) {
                        const uint32_t bi = b0 + j;
                        uint16_t *dst_b = ddr_bf16 + (size_t)j * Q4_QSA_IDX_DIM;
                        if (bi < sh.n_blks) {
                            if (is_bf16) {
                                memcpy(dst_b, p_src + (size_t)bi * blk_bf16_b, blk_bf16_b);
                            } else {
                                float ftmp[Q4_QSA_IDX_DIM];
                                memcpy(ftmp, p_src + (size_t)bi * blk_f32_b, blk_f32_b);
                                qsa_f32_to_bf16_128(dst_b, ftmp);
                            }
                        } else {
                            memcpy(dst_b, ix->ix_dead_bf16, blk_bf16_b);
                        }
                        if (bi + 4u >= tot_w) {
                            const uint32_t rslot = bi & 3u;
                            ix->ext40_rec_blk[rslot] = bi;
                            memcpy(ix->ext40_rec_bf16[rslot], dst_b, blk_bf16_b);
                        }
                    }
                    const uint32_t cbytes = cb * (uint32_t)blk_bf16_b;
                    q4_dcache_clean(ddr_bf16, cbytes);
                    int drc = q4_dma_copy_async_1d(dma, 0u, vtcm->qsa.idx_scratch, ddr_bf16, cbytes, 0);
                    if (drc != Q4_OK) return drc;
                    (void)q4_dma_wait_all(dma);
                    const uint64_t dst_va64 = kvp->idx_ext40_vaddr
                                            + (uint64_t)s * kvp->idx_layer_stride_b
                                            + (uint64_t)b0 * (uint64_t)blk_bf16_b;
                    drc = q4_dma_store_async_1d_va64(dma, 1u, dst_va64, vtcm->qsa.idx_scratch, cbytes, 1);
                    if (drc != Q4_OK) return drc;
                    (void)q4_dma_wait_all(dma);
                }
            } else
#endif
            {
                int crc = qsa_idx_ensure_cap(ix, sh.n_blks + 1u);
                if (crc != Q4_OK) return crc;
                if (ix->ix_pooled && sh.n_blks + 1u <= ix->ix_cap_blocks) {
                    if (is_bf16) {
                        for (uint32_t b = 0u; b < sh.n_blks; b++) {
                            uint16_t btmp[Q4_QSA_IDX_DIM];
                            memcpy(btmp, p_src + (size_t)b * blk_bf16_b, blk_bf16_b);
                            qsa_bf16_to_f32_128(ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM, btmp);
                        }
                    } else if (pooled_b > 0u) {
                        memcpy(ix->ix_pooled, p_src, pooled_b);
                    }
                    memcpy(ix->ix_pooled + (size_t)sh.n_blks * Q4_QSA_IDX_DIM,
                           ix->ix_dead, blk_f32_b);
                }
                if (ix->ix_pooled_bf16 && sh.n_blks + 1u <= ix->ix_bf16_cap_blocks) {
                    if (is_bf16) {
                        if (pooled_b > 0u) memcpy(ix->ix_pooled_bf16, p_src, pooled_b);
                    } else {
                        for (uint32_t b = 0u; b < sh.n_blks; b++) {
                            float ftmp[Q4_QSA_IDX_DIM];
                            memcpy(ftmp, p_src + (size_t)b * blk_f32_b, blk_f32_b);
                            qsa_f32_to_bf16_128(ix->ix_pooled_bf16 + (size_t)b * Q4_QSA_IDX_DIM, ftmp);
                        }
                    }
                    memcpy(ix->ix_pooled_bf16 + (size_t)sh.n_blks * Q4_QSA_IDX_DIM,
                           ix->ix_dead_bf16, blk_bf16_b);
                }
            }
        }
        pos += pooled_b;
    }
    return Q4_OK;
}

/* =========================================================================
 * v2.0 BS-S1 (Q4_OP_Q4PC_SLOT_OP = 29): Compact QSA Pending-Tail State
 *   Packs/unpacks ONLY mutable pending tail state across all 11 QSA slots
 *   (ix_len, ix_dead, ix_tail[3]) + optional buf_r_mtp (32 KiB) — 0 B copy
 *   of already-committed append-only ix_pooled[0..(ix_len>>2)-1]!
 * ========================================================================= */
#define Q4_PC_QPEND_MAGIC 0x50513451u /* "Q4QP" */

typedef struct {
    uint32_t magic;
    uint32_t n_slots;
    uint32_t flags;   /* bit0 = has_rmtp */
    uint32_t rsv;
} q4_pc_qpend_hdr_t;

typedef struct {
    uint32_t ix_len;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} q4_pc_qpend_slot_t;

size_t q4_qsa_idx_pending_bytes(const q4_engine_ctx_t *ctx) {
    if (!ctx) return 0u;
    const uint32_t n_slots = Q4_QSA_LAYERS + 1u;
    const size_t blk_f32_b = (size_t)Q4_QSA_IDX_DIM * sizeof(float);
    size_t need = sizeof(q4_pc_qpend_hdr_t)
                + (ctx->buf_r_mtp ? (8192u * sizeof(float)) : 0u)
                + (size_t)n_slots * (sizeof(q4_pc_qpend_slot_t) + 4u * blk_f32_b);
    return (need + 127u) & ~(size_t)127u;
}

size_t q4_qsa_idx_pack_pending(const q4_engine_ctx_t *ctx, uint8_t *dst, size_t cap) {
    if (!ctx || !dst) return 0u;
    const size_t need = q4_qsa_idx_pending_bytes(ctx);
    if (need == 0u || cap < need) return 0u;
    const uint32_t n_slots = Q4_QSA_LAYERS + 1u;
    const int has_rmtp = (ctx->buf_r_mtp != NULL) ? 1 : 0;
    const size_t blk_f32_b = (size_t)Q4_QSA_IDX_DIM * sizeof(float);
    size_t pos = 0u;
    q4_pc_qpend_hdr_t hdr;
    hdr.magic   = Q4_PC_QPEND_MAGIC;
    hdr.n_slots = n_slots;
    hdr.flags   = has_rmtp ? 1u : 0u;
    hdr.rsv     = 0u;
    /* BUG-4: Bit s of hdr.rsv marks valid 3D M-RoPE tail start pos packed in slot pad0..pad2! */
    for (uint32_t s = 0u; s < n_slots && s < 32u; s++) {
        const q4_qsa_idx_state_t *ix = &ctx->qsa_idx[s];
        if (ix->ix_tail_pos3d_valid && (ix->ix_len & 3u) != 0u) {
            hdr.rsv |= (1u << s);
        }
    }
    memcpy(dst + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);
    if (has_rmtp) {
        memcpy(dst + pos, ctx->buf_r_mtp, 8192u * sizeof(float));
        pos += 8192u * sizeof(float);
    }
    for (uint32_t s = 0u; s < n_slots; s++) {
        const q4_qsa_idx_state_t *ix = &ctx->qsa_idx[s];
        q4_pc_qpend_slot_t sh;
        sh.ix_len = ix->ix_len;
        if (s < 32u && (hdr.rsv & (1u << s)) != 0u) {
            sh.pad0 = (uint32_t)ix->ix_tail_pos3d[0];
            sh.pad1 = (uint32_t)ix->ix_tail_pos3d[1];
            sh.pad2 = (uint32_t)ix->ix_tail_pos3d[2];
        } else {
            sh.pad0 = 0u;
            sh.pad1 = 0u;
            sh.pad2 = 0u;
        }
        memcpy(dst + pos, &sh, sizeof(sh));
        pos += sizeof(sh);
        memcpy(dst + pos, ix->ix_dead, blk_f32_b);
        pos += blk_f32_b;
        memcpy(dst + pos, ix->ix_tail, 3u * blk_f32_b);
        pos += 3u * blk_f32_b;
    }
    if (pos < need) memset(dst + pos, 0, need - pos);
    return need;
}

int q4_qsa_idx_unpack_pending(q4_engine_ctx_t *ctx, const uint8_t *src, size_t len) {
    if (!ctx || !src || len < sizeof(q4_pc_qpend_hdr_t)) return Q4_ERR_INVALID_ARG;
    q4_pc_qpend_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4_PC_QPEND_MAGIC || hdr.n_slots != (Q4_QSA_LAYERS + 1u)) {
        return Q4_ERR_BAD_MAGIC;
    }
    const size_t blk_f32_b  = (size_t)Q4_QSA_IDX_DIM * sizeof(float);
    const size_t blk_bf16_b = (size_t)Q4_QSA_IDX_DIM * sizeof(uint16_t);
    const int has_rmtp = (hdr.flags & 1u) ? 1 : 0;
    const size_t min_need = sizeof(hdr)
                          + (has_rmtp ? (8192u * sizeof(float)) : 0u)
                          + (size_t)hdr.n_slots * (sizeof(q4_pc_qpend_slot_t) + 4u * blk_f32_b);
    if (len < min_need) return Q4_ERR_INVALID_ARG;

    size_t pos = sizeof(hdr);
    if (has_rmtp) {
        if (ctx->buf_r_mtp) {
            memcpy(ctx->buf_r_mtp, src + pos, 8192u * sizeof(float));
        }
        pos += 8192u * sizeof(float);
    }

    const q4_kv_paging_desc_t *kvp = qsa_get_kvp(ctx);
    const int ext40_on = qsa_kvp_ext40_idx_active(ctx, kvp);
    (void)kvp; (void)ext40_on;

    for (uint32_t s = 0u; s < hdr.n_slots; s++) {
        q4_pc_qpend_slot_t sh;
        memcpy(&sh, src + pos, sizeof(sh));
        pos += sizeof(sh);
        q4_qsa_idx_state_t *ix = &ctx->qsa_idx[s];
        ix->ix_len   = sh.ix_len;
        ix->snap_len = 0u;
        memset(ix->ix_tail_pos3d, 0, sizeof(ix->ix_tail_pos3d));
        ix->ix_tail_pos3d_valid = 0u;
        if (s < 32u && ((hdr.rsv >> s) & 1u) != 0u && (sh.ix_len & 3u) != 0u) {
            ix->ix_tail_pos3d[0]    = (int32_t)sh.pad0;
            ix->ix_tail_pos3d[1]    = (int32_t)sh.pad1;
            ix->ix_tail_pos3d[2]    = (int32_t)sh.pad2;
            ix->ix_tail_pos3d_valid = 1u;
        }
        memset(ix->snap_tail_pos3d, 0, sizeof(ix->snap_tail_pos3d));
        ix->snap_tail_pos3d_valid = 0u;
        memcpy(ix->ix_dead, src + pos, blk_f32_b);
        pos += blk_f32_b;
        memcpy(ix->ix_tail, src + pos, 3u * blk_f32_b);
        pos += 3u * blk_f32_b;
        qsa_f32_to_bf16_128(ix->ix_dead_bf16, ix->ix_dead);
        memset(ix->snap_dead_bf16, 0, sizeof(ix->snap_dead_bf16));
        for (uint32_t r = 0u; r < 4u; r++) ix->ext40_rec_blk[r] = 0xFFFFFFFFu;
        ctx->qsa_evicted_pages[s] = 0u;

        /* Restore the single pending sentinel block at nb = ix_len >> 2. */
        const uint32_t nb = ix->ix_len >> 2;
        if (ix->ix_len > 0u) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
            if (ext40_on && kvp && nb < kvp->idx_cap_blocks && ctx->worker_dq) {
                q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
                uint16_t *ddr_bf16 = (uint16_t *)ctx->worker_dq;
                memcpy(ddr_bf16, ix->ix_dead_bf16, blk_bf16_b);
                q4_dcache_clean(ddr_bf16, blk_bf16_b);
                int drc = q4_dma_copy_async_1d(dma, 0u, vtcm->qsa.idx_scratch,
                                               ddr_bf16, (uint32_t)blk_bf16_b, 0);
                if (drc != Q4_OK) return drc;
                (void)q4_dma_wait_all(dma);
                const uint64_t dst_va64 = kvp->idx_ext40_vaddr
                                        + (uint64_t)s * kvp->idx_layer_stride_b
                                        + (uint64_t)nb * (uint64_t)blk_bf16_b;
                drc = q4_dma_store_async_1d_va64(dma, 1u, dst_va64,
                                                 vtcm->qsa.idx_scratch, (uint32_t)blk_bf16_b, 1);
                if (drc != Q4_OK) return drc;
                (void)q4_dma_wait_all(dma);
                const uint32_t rslot = nb & 3u;
                ix->ext40_rec_blk[rslot] = nb;
                memcpy(ix->ext40_rec_bf16[rslot], ix->ix_dead_bf16, blk_bf16_b);
            } else
#endif
            {
                if (ix->ix_pooled && nb < ix->ix_cap_blocks) {
                    memcpy(ix->ix_pooled + (size_t)nb * Q4_QSA_IDX_DIM, ix->ix_dead, blk_f32_b);
                }
                if (ix->ix_pooled_bf16 && nb < ix->ix_bf16_cap_blocks) {
                    memcpy(ix->ix_pooled_bf16 + (size_t)nb * Q4_QSA_IDX_DIM,
                           ix->ix_dead_bf16, blk_bf16_b);
                }
            }
        }
    }
    return Q4_OK;
}

/* =========================================================================
 * EG-B5 DFly2 Shared Target QSA KV Reader & GQA-8:1 Cross-Attention (D=256)
 * ========================================================================= */

void q4_qsa_kv_load_head_pub(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                             uint32_t kh, const float *v_center,
                             float *k_out, float *v_out, int use_ref) {
    qsa_kv_load_head(ctx, slot, pos, kh, v_center, k_out, v_out, use_ref);
}

typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;    /* [q_cnt, 16, 256] */
    uint32_t               q_cnt;      /* 1..8 */
    const float           *v_center;
    const uint32_t        *sel_ids;    /* NULL => [0..n_ctx-1] */
    uint32_t               n_ctx;
    const float           *k_local;    /* optional [n_local, 2, 256] */
    const float           *v_local;    /* optional [n_local, 2, 256] */
    uint32_t               n_local;    /* 0..8 */
    float                  scale;
    int                    use_ref;
    float                 *out_heads;  /* [q_cnt, 16, 256] */
} qsa_dfly2_xattn_job_t;

static void qsa_dfly2_merge_local_kv(const qsa_dfly2_xattn_job_t *j, uint32_t kh,
                                     const float *qh8, float *acc8, float *mm8, float *ls8) {
    if (!j->k_local || !j->v_local || j->n_local == 0u) return;
    for (uint32_t m = 0u; m < j->n_local; m++) {
        const float *kl = j->k_local + ((size_t)m * 2u + kh) * 256u;
        const float *vl = j->v_local + ((size_t)m * 2u + kh) * 256u;
        for (uint32_t h = 0u; h < 8u; h++) {
            const float *qh = qh8 + (size_t)h * 256u;
            float dot = 0.0f;
#ifdef __hexagon__
            if (!j->use_ref && (((uintptr_t)qh | (uintptr_t)kl) & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(qh, kl, 256u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * kl[d];
            }
            const float s = dot * j->scale;
            if (isnan(s)) continue;
            float *ac = acc8 + (size_t)h * 256u;
            const float mm = mm8[h];
            if (s > mm) {
                const float ep = (mm == -FLT_MAX) ? 0.0f : expf(mm - s);
                ls8[h] = ls8[h] * ep + 1.0f;
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)ac | (uintptr_t)vl) & 127u) == 0u) {
                    q4_hvx_vec_scale_axpy_f32_v81(ac, vl, ep, 1.0f, 256u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 256u; d++) ac[d] = ac[d] * ep + vl[d];
                }
                mm8[h] = s;
            } else if (mm != -FLT_MAX) {
                const float p = expf(s - mm);
                ls8[h] += p;
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)ac | (uintptr_t)vl) & 127u) == 0u) {
                    q4_hvx_vec_scale_axpy_f32_v81(ac, vl, 1.0f, p, 256u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 256u; d++) ac[d] += p * vl[d];
                }
            }
        }
    }
}

/* Split-K 8-thread worker for q_cnt == 1 Stage-C cross-attention: splits [0..n_ctx)
 * across w_per_kh = nw/2 workers per KV head (4x utilization vs 2-worker split!). */
static void qsa_dfly2_xattn_splitk_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_dfly2_xattn_job_t *j = (const qsa_dfly2_xattn_job_t *)arg;
    const uint32_t w_per_kh = nw >> 1;
    if (w_per_kh == 0u || wid >= 2u * w_per_kh || wid >= Q4_DSP_MAX_WORKERS || !j->ctx->worker_dq) {
        return;
    }
    const uint32_t kh  = wid / w_per_kh;
    const uint32_t sub = wid - kh * w_per_kh;
    const uint32_t m0  = (uint32_t)(((uint64_t)j->n_ctx * sub) / w_per_kh);
    const uint32_t m1  = (uint32_t)(((uint64_t)j->n_ctx * (sub + 1u)) / w_per_kh);
    float *pw   = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *acc8 = pw;
    float *mm8  = pw + 2048u;
    float *ls8  = pw + 2056u;
    void  *scr2 = (void *)(pw + 2080u);
    const float *qh8 = j->q_heads + (size_t)kh * 2048u;

    if (m1 > m0) {
        qsa_gqa8_scan_slice(j->ctx, j->slot, kh, qh8, j->v_center,
                            j->sel_ids, m0, m1, j->scale,
                            acc8, mm8, ls8, j->use_ref ? NULL : scr2);
    } else {
        memset(acc8, 0, 2048u * sizeof(float));
        for (uint32_t h = 0u; h < 8u; h++) { mm8[h] = -FLT_MAX; ls8[h] = 0.0f; }
    }
    if (sub == 0u) {
        qsa_dfly2_merge_local_kv(j, kh, qh8, acc8, mm8, ls8);
    }
}

static void qsa_dfly2_xattn_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_dfly2_xattn_job_t *j = (const qsa_dfly2_xattn_job_t *)arg;
    const uint32_t total = j->q_cnt * 2u;
    float *pw = (j->ctx->worker_dq && wid < Q4_DSP_MAX_WORKERS)
              ? (j->ctx->worker_dq + (size_t)wid * 12288u) : NULL;
    float *acc8 = pw ? pw : NULL;
    float *mm8  = pw ? (pw + 2048u) : NULL;
    float *ls8  = pw ? (pw + 2056u) : NULL;
    void  *scr2 = pw ? (void *)(pw + 2080u) : NULL;
    float *fallback_buf = NULL;
    if (!pw) {
        fallback_buf = (float *)qsa_alloc_128((2048u + 16u) * sizeof(float));
        if (!fallback_buf) return;
        acc8 = fallback_buf;
        mm8  = fallback_buf + 2048u;
        ls8  = fallback_buf + 2056u;
    }

    for (uint32_t task = wid; task < total; task += nw) {
        const uint32_t q  = task >> 1;
        const uint32_t kh = task & 1u;
        const float *qh8  = j->q_heads + (size_t)q * 4096u + (size_t)kh * 2048u;
        float       *oh8  = j->out_heads + (size_t)q * 4096u + (size_t)kh * 2048u;

        if (j->n_ctx > 0u) {
            qsa_gqa8_scan_slice(j->ctx, j->slot, kh, qh8, j->v_center,
                                j->sel_ids, 0u, j->n_ctx, j->scale,
                                acc8, mm8, ls8, j->use_ref ? NULL : scr2);
        } else {
            memset(acc8, 0, 2048u * sizeof(float));
            for (uint32_t h = 0u; h < 8u; h++) {
                mm8[h] = -FLT_MAX;
                ls8[h] = 0.0f;
            }
        }

        /* Merge optional local intra-block KV pairs [0..n_local-1] via exact online softmax! */
        qsa_dfly2_merge_local_kv(j, kh, qh8, acc8, mm8, ls8);

        for (uint32_t h = 0u; h < 8u; h++) {
            float *dst = oh8 + (size_t)h * 256u;
            const float *ac = acc8 + (size_t)h * 256u;
            const float ls = ls8[h];
            const float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else {
#ifdef __hexagon__
                if (!j->use_ref && (((uintptr_t)dst | (uintptr_t)ac) & 127u) == 0u) {
                    q4_hvx_scale_copy_nt_f32_v81(dst, ac, inv_l, 256u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 256u; d++) dst[d] = ac[d] * inv_l;
                }
            }
        }
    }
    free(fallback_buf);
}

void q4_qsa_cross_attn_gqa8(q4_engine_ctx_t *ctx, uint32_t slot,
                            const float *q_heads, uint32_t q_cnt,
                            const float *v_center,
                            const uint32_t *sel_ids, uint32_t n_ctx,
                            const float *k_local, const float *v_local, uint32_t n_local,
                            float scale, int use_ref, float *out_heads) {
    if (!ctx || !q_heads || !out_heads || q_cnt == 0u) return;
    qsa_dfly2_xattn_job_t job;
    job.ctx       = ctx;
    job.slot      = slot;
    job.q_heads   = q_heads;
    job.q_cnt     = q_cnt;
    job.v_center  = v_center;
    job.sel_ids   = sel_ids;
    job.n_ctx     = n_ctx;
    job.k_local   = k_local;
    job.v_local   = v_local;
    job.n_local   = n_local;
    job.scale     = scale;
    job.use_ref   = use_ref;
    job.out_heads = out_heads;
    const uint32_t nw = ctx->sess ? q4_session_n_workers(ctx->sess) : 1u;
    if (q_cnt == 1u && n_ctx >= 64u && nw >= 4u && nw <= Q4_DSP_MAX_WORKERS && ctx->worker_dq) {
        const uint32_t w_per_kh = nw >> 1;
        q4_pool_dispatch(ctx->sess, qsa_dfly2_xattn_splitk_worker, &job);
        for (uint32_t kh = 0u; kh < 2u; kh++) {
            float *oh8 = out_heads + (size_t)kh * 2048u;
            for (uint32_t h = 0u; h < 8u; h++) {
                float gm = -FLT_MAX;
                for (uint32_t sub = 0u; sub < w_per_kh; sub++) {
                    const uint32_t wid = kh * w_per_kh + sub;
                    const float m_s = ctx->worker_dq[(size_t)wid * 12288u + 2048u + h];
                    if (m_s > gm) gm = m_s;
                }
                float *dst = oh8 + (size_t)h * 256u;
                memset(dst, 0, 256u * sizeof(float));
                if (gm == -FLT_MAX) continue;
                float gl = 0.0f;
                for (uint32_t sub = 0u; sub < w_per_kh; sub++) {
                    const uint32_t wid = kh * w_per_kh + sub;
                    const float *pw = ctx->worker_dq + (size_t)wid * 12288u;
                    const float m_s = pw[2048u + h];
                    const float l_s = pw[2056u + h];
                    if (m_s == -FLT_MAX || l_s <= 0.0f) continue;
                    const float w = expf(m_s - gm);
                    gl += w * l_s;
                    const float *ac = pw + (size_t)h * 256u;
#ifdef __hexagon__
                    if (!use_ref && (((uintptr_t)dst | (uintptr_t)ac) & 127u) == 0u) {
                        q4_hvx_vec_axpy_f32_v81(dst, ac, w, 256u);
                    } else
#endif
                    {
                        for (uint32_t d = 0u; d < 256u; d++) dst[d] += w * ac[d];
                    }
                }
                const float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else {
#ifdef __hexagon__
                    if (!use_ref && ((uintptr_t)dst & 127u) == 0u) {
                        q4_hvx_vec_scale_f32_v81(dst, inv_l, 256u);
                    } else
#endif
                    {
                        for (uint32_t d = 0u; d < 256u; d++) dst[d] *= inv_l;
                    }
                }
            }
        }
        return;
    }
    if (ctx->sess && nw > 1u && q_cnt * 2u > 1u) {
        q4_pool_dispatch(ctx->sess, qsa_dfly2_xattn_worker, &job);
    } else {
        qsa_dfly2_xattn_worker(&job, 0u, 1u);
    }
}
