/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * prefix_cache.c - Whole-state prefix checkpointing w/ interior pre-<think> anchor
 *
 * Implements NVIDIA/hyperflare-inference whole-state caching (#72/#83) for hybrid
 * DeltaNet + QSA + Layer-1 Engram/PLE architectures:
 *   - Persists exact {KV cache + 30 GDN recurrent S + 30 GDN causal conv +
 *     blk.1 dilated-3 PLE conv + Engram 3-gram hash window + optional MTP/DFlash2 aux}.
 *   - Keyed by exact SHA-256 of int32_t token prefix AND verified token-by-token
 *     against stored prefix array on load (zero hash-collision risk!).
 *   - Supports interior pre-<think> anchors (tokens[pos] == Q4_TOK_THINK_START) so
 *     multi-turn conversations that strip historical <think>...</think> blocks still
 *     hit the cached pre-reasoning state instead of recomputing from token 0!
 *   - Atomic write via temporary file + rename(), FIPS 180-4 SHA-256 payload integrity
 *     check, and bounded LRU eviction on disk.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_runtime.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#endif

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#define PC_V2_IO_CHUNK (1024u * 1024u) /* 1 MiB 4 KiB-aligned O_DIRECT streaming scratch */

typedef struct q4_pc_hdr {
    uint32_t magic;                 /* Q4_MAGIC_PREFIX_CACHE ("Q4PC") */
    uint32_t version;               /* Q4_PREFIX_CACHE_VER */
    uint32_t header_bytes;          /* 4096 */
    uint32_t anchor_kind;           /* q4_pc_anchor_kind_t */
    uint32_t n_tokens;
    uint32_t kv_format;
    uint32_t gdn_state_dtype;
    uint32_t seq_len;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    uint32_t reserved0;
    int32_t  ngram_window[3];       /* [t_{n-3}, t_{n-2}, t_{n-1}], -1 if OOB */
    int32_t  reserved1;
    uint64_t kv_bytes;
    uint64_t gdn_s_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t ple_conv_bytes;
    uint64_t aux_bytes;
    uint64_t created_ns;
    uint8_t  model_fp_sha256[32];
    uint8_t  prefix_sha256[32];
    uint8_t  payload_sha256[32];    /* SHA-256 over 6 x 32B section SHA-256 digests */
    uint32_t has_rng;               /* B11 (#134): 1 if rng_state[0..3] valid */
    uint32_t rng_pad;
    uint64_t rng_state[4];          /* B11 (#134): xoshiro256** sampler PRNG snapshot */
    uint8_t  moe_top_k;             /* @248 (#379): 0 => legacy 8, else 1..16 */
    uint8_t  moe_k_train;           /* @249 (#379): 0 => legacy 8, else 1..16 */
    uint8_t  moe_norm_cal;          /* @250 (#379): Q4_MOE_CAL_OFF (0) | TOKEN_ALPHA (1) */
    uint8_t  reserved[4096 - 251];
} q4_pc_hdr_t;

_Static_assert(sizeof(q4_pc_hdr_t) == 4096, "q4_pc_hdr_t must be 4096 bytes");
_Static_assert(offsetof(q4_pc_hdr_t, moe_top_k) == 248, "q4_pc_hdr_t moe_top_k offset must be 248");
_Static_assert(offsetof(q4_pc_hdr_t, moe_k_train) == 249, "q4_pc_hdr_t moe_k_train offset must be 249");
_Static_assert(offsetof(q4_pc_hdr_t, moe_norm_cal) == 250, "q4_pc_hdr_t moe_norm_cal offset must be 250");

typedef struct pc_index_entry {
    char     path[640];
    uint8_t  prefix_sha256[32];
    uint32_t n_tokens;
    uint8_t  anchor_kind;
    uint64_t file_bytes;
    uint64_t last_used_ns;
} pc_index_entry_t;

/* #638: Bounded in-RAM LRU slot (deep-cloned state; 0-byte-diff parity vs disk .q4pc!) */
typedef struct pc_ram_entry {
    uint8_t           model_fp_sha256[32];
    uint8_t           prefix_sha256[32];
    uint8_t           moe_top_k;
    uint8_t           moe_k_train;
    uint8_t           moe_norm_cal;
    uint8_t           anchor_kind;
    uint32_t          n_tokens;
    int32_t          *tokens;
    q4_prefix_state_t state;
    uint64_t          ram_bytes;
    uint64_t          gdn_q8_saved_bytes;
    uint64_t          last_used_ns;
} pc_ram_entry_t;

struct q4_prefix_cache {
    char              dir[512];
    uint8_t           model_fp[32];
    uint8_t           moe_top_k;
    uint8_t           moe_k_train;
    uint8_t           moe_norm_cal;
    uint32_t          max_entries;
    pc_index_entry_t *entries;
    uint32_t          n_entries;
    uint32_t          cap_entries;
    uint64_t          total_disk_bytes;
    pc_ram_entry_t    ram[Q4_PREFIX_CACHE_MAX_RAM_SLOTS];
    uint32_t          n_ram_entries;
    uint32_t          ram_max_slots;
    double            ram_min_avail_mb;
    uint64_t          total_ram_bytes;
    uint64_t          stat_lookups;
    uint64_t          stat_hits;
    uint64_t          stat_pre_think_hits;
    uint64_t          stat_saves;
    uint64_t          stat_pre_think_saves;
    uint64_t          stat_ram_hits;
    uint64_t          stat_ram_evictions;
    uint64_t          stat_system_saves;
    uint64_t          stat_system_hits;
    /* Wave-15B (v1.0.0): .q4state v2 UFS persistence + byte-budgeted LRU + RAM-only mode */
    bool              state_v2_mode;
    bool              ram_only_mode;
    uint64_t          max_disk_bytes;
    uint64_t          stat_disk_evictions;
    /* EG-B8 (#1669): Opt-in q8_0 GDN state compaction for inactive B>=4 RAM snapshots */
    q4_gdn_state_q8_mode_t gdn_q8_mode;
    uint64_t          stat_gdn_q8_compactions;
    uint64_t          stat_gdn_q8_bytes_saved;
    /* #1718 EG-B10 (vllm#75424): Dual-anchor coarse + fine prefix checkpointing */
    uint32_t          coarse_stride;
    uint64_t          stat_coarse_saves;
    uint64_t          stat_coarse_hits;
    /* #1689 D6c (nefon v0.5.1): 4-slot DFlash2 warm sliding KV ring LRU cache (~10 MiB/slot) */
    q4_df2_kv_ring_cache_t *df2_ring_cache;
    uint64_t          last_ts_ns;
    pthread_mutex_t   mu;
};

static inline uint64_t pc_next_ts_locked(q4_prefix_cache_t *pc) {
    uint64_t ts = q4_now_ns();
    if (ts <= pc->last_ts_ns) ts = pc->last_ts_ns + 1ULL;
    pc->last_ts_ns = ts;
    return ts;
}

static inline uint64_t pc_align_up_4k(uint64_t v) {
    return (v + (uint64_t)(Q4_STATE_V2_ALIGN - 1u)) & ~((uint64_t)(Q4_STATE_V2_ALIGN - 1u));
}

/* Overflow-safe checkpoint header size validation against actual file size BEFORE malloc/mmap (#99). */
static bool pc_hdr_sizes_fit_file(const q4_pc_hdr_t *h, uint64_t fsize,
                                  bool exact_match, bool is_v2) {
    if (!h || fsize < (uint64_t)sizeof(q4_pc_hdr_t)) return false;
    if (h->n_tokens > 2097152u) return false;
    const uint64_t tok_b = (uint64_t)h->n_tokens * sizeof(int32_t);
    const uint64_t secs[6] = {
        tok_b, h->kv_bytes, h->gdn_s_bytes,
        h->gdn_conv_bytes, h->ple_conv_bytes, h->aux_bytes
    };
    uint64_t need = (uint64_t)sizeof(q4_pc_hdr_t);
    for (int i = 0; i < 6; i++) {
        if (secs[i] > fsize || need > fsize - secs[i]) return false;
        need += secs[i];
    }
    if (is_v2) {
        if (need > UINT64_MAX - (uint64_t)(Q4_STATE_V2_ALIGN - 1u)) return false;
        const uint64_t aligned = pc_align_up_4k(need);
        return exact_match ? (aligned == fsize) : (aligned <= fsize);
    }
    return exact_match ? (need == fsize) : (need <= fsize);
}

static inline bool pc_hdr_magic_ok(const q4_pc_hdr_t *h, bool *out_is_v2) {
    if (!h || h->header_bytes != sizeof(q4_pc_hdr_t)) return false;
    if (h->magic == Q4_MAGIC_PREFIX_CACHE && h->version == Q4_PREFIX_CACHE_VER) {
        if (out_is_v2) *out_is_v2 = false;
        return true;
    }
    if (h->magic == Q4_MAGIC_STATE_V2 && h->version == Q4_STATE_V2_VER) {
        if (out_is_v2) *out_is_v2 = true;
        return true;
    }
    return false;
}

const char *q4_pc_anchor_kind_to_str(uint8_t kind) {
    if (kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK)  return "prethink";
    if (kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)     return "system";
    if (kind == (uint8_t)Q4_PC_ANCHOR_POST_THINK) return "postthink";
    if (kind == (uint8_t)Q4_PC_ANCHOR_COARSE)     return "coarse";
    return "exact";
}

void q4_prefix_state_free(q4_prefix_state_t *st) {
    if (!st) return;
    free(st->kv_data);
    free(st->gdn_s_data);
    free(st->gdn_conv_data);
    free(st->ple_conv_data);
    free(st->aux_data);
    memset(st, 0, sizeof(*st));
    st->ngram_window[0] = st->ngram_window[1] = st->ngram_window[2] = -1;
}

/* ============================================================================
 * EG-B8 (#1669): Symmetric Per-Block q8_0 GDN State Compaction
 *   - 16 B header ("Q8GD", ver=1, block_elems=64, n_floats) + 68 B/block
 *     (4 B FP32 scale + 64 B int8_t) -> 16,711,696 B (15.94 MiB) for 60 MiB FP32!
 *   - Strictly host-side snapshot compaction for inactive multi-agent slots (B>=4)
 *     and RAM prefix cache entries; active on-DSP state & B=1 stay exact FP32!
 *   - ARM64 NEON fast path + bit-exact portable C11 fallback + NaN/Inf/subnormal guard.
 * ========================================================================== */
typedef struct q4_gdn_q8_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t block_elems;
    uint64_t n_floats;
} q4_gdn_q8_hdr_t;

_Static_assert(sizeof(q4_gdn_q8_hdr_t) == Q4_GDN_Q8_HDR_BYTES,
               "q4_gdn_q8_hdr_t must be 16 bytes");

q4_gdn_state_q8_mode_t q4_parse_gdn_state_q8_mode(const char *s, q4_gdn_state_q8_mode_t def_val) {
    if (!s || !s[0]) return def_val;
    while (*s == ' ' || *s == '\t') s++;
    if (strcmp(s, "0") == 0 || strcasecmp(s, "off") == 0 ||
        strcasecmp(s, "false") == 0 || strcasecmp(s, "no") == 0 ||
        strcasecmp(s, "fp32") == 0) {
        return Q4_GDN_Q8_OFF;
    }
    if (strcmp(s, "1") == 0 || strcasecmp(s, "on") == 0 ||
        strcasecmp(s, "true") == 0 || strcasecmp(s, "yes") == 0 ||
        strcasecmp(s, "q8") == 0 || strcasecmp(s, "q8_0") == 0) {
        return Q4_GDN_Q8_ON;
    }
    if (strcasecmp(s, "auto") == 0) {
        return Q4_GDN_Q8_AUTO;
    }
    return def_val;
}

const char *q4_gdn_state_q8_mode_name(q4_gdn_state_q8_mode_t mode) {
    switch (mode) {
        case Q4_GDN_Q8_AUTO: return "auto";
        case Q4_GDN_Q8_OFF:  return "off";
        case Q4_GDN_Q8_ON:   return "on";
        default:             return "auto";
    }
}

bool q4_gdn_state_q8_should_compact(q4_gdn_state_q8_mode_t mode, uint32_t multi_slot_count) {
    if (mode == Q4_GDN_Q8_OFF) return false;
    if (mode == Q4_GDN_Q8_ON)  return true;
    return multi_slot_count >= Q4_GDN_Q8_AUTO_MIN_SLOTS;
}

size_t q4_gdn_state_q8_0_packed_bytes(size_t n_floats) {
    if (n_floats == 0u) return 0u;
    const size_t n_blocks = (n_floats - 1u) / (size_t)Q4_GDN_Q8_BLOCK_ELEMS + 1u;
    if (n_blocks > (SIZE_MAX - (size_t)Q4_GDN_Q8_HDR_BYTES) / (size_t)Q4_GDN_Q8_BLOCK_BYTES) {
        return 0u;
    }
    return (size_t)Q4_GDN_Q8_HDR_BYTES + n_blocks * (size_t)Q4_GDN_Q8_BLOCK_BYTES;
}

int q4_gdn_state_q8_0_peek_n_floats(const uint8_t *src, size_t src_bytes, size_t *out_n_floats) {
    if (out_n_floats) *out_n_floats = 0u;
    if (!src || src_bytes < (size_t)Q4_GDN_Q8_HDR_BYTES) return -1;
    q4_gdn_q8_hdr_t hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q4_GDN_Q8_MAGIC ||
        hdr.version != (uint16_t)Q4_GDN_Q8_VERSION ||
        hdr.block_elems != (uint16_t)Q4_GDN_Q8_BLOCK_ELEMS ||
        hdr.n_floats == 0ULL ||
        hdr.n_floats > (uint64_t)SIZE_MAX) {
        return -1;
    }
    const size_t n_f = (size_t)hdr.n_floats;
    const size_t expect = q4_gdn_state_q8_0_packed_bytes(n_f);
    if (expect == 0u || src_bytes != expect) return -1;
    if (out_n_floats) *out_n_floats = n_f;
    return 0;
}

static inline float gdn_q8_safe_scale(float amax) {
    if (!(amax > 0.0f) || !isfinite(amax)) return 0.0f;
    double s_d = (double)amax / 127.0;
    float scale = (float)s_d;
    if (!isfinite(scale) || !(scale > 0.0f)) return 0.0f;
    /* Guarantee 127.0f * scale never rounds past FLT_MAX to +Inf on unpack */
    if ((double)scale * 127.0 > (double)FLT_MAX) {
        scale = nextafterf(scale, 0.0f);
    }
    return scale;
}

static void gdn_q8_pack_block_scalar(const float *s, size_t bn, uint8_t *blk) {
    int8_t *qdst = (int8_t *)(blk + 4u);
    float amax = 0.0f;
    for (size_t k = 0u; k < bn; k++) {
        float v = s[k];
        if (isfinite(v)) {
            float av = fabsf(v);
            if (av > amax) amax = av;
        }
    }
    float scale = gdn_q8_safe_scale(amax);
    if (!(scale > 0.0f)) {
        float zero = 0.0f;
        memcpy(blk, &zero, sizeof(zero));
        memset(qdst, 0, Q4_GDN_Q8_BLOCK_ELEMS);
        return;
    }
    memcpy(blk, &scale, sizeof(scale));
    if (amax >= 1e-30f) {
        const float inv = (float)(1.0 / (double)scale);
        for (size_t k = 0u; k < bn; k++) {
            float v = isfinite(s[k]) ? s[k] : 0.0f;
            float sc = v * inv;
            if (sc > 127.0f) sc = 127.0f;
            else if (sc < -127.0f) sc = -127.0f;
            qdst[k] = (int8_t)(int)roundf(sc);
        }
    } else {
        /* Exact double-precision path for tiny subnormals (<1e-30f) where 1.0f/scale may overflow FP32 */
        const double inv_d = 1.0 / (double)scale;
        for (size_t k = 0u; k < bn; k++) {
            double v = isfinite(s[k]) ? (double)s[k] : 0.0;
            double sc = v * inv_d;
            if (sc > 127.0) sc = 127.0;
            else if (sc < -127.0) sc = -127.0;
            qdst[k] = (int8_t)(int)round(sc);
        }
    }
    if (bn < (size_t)Q4_GDN_Q8_BLOCK_ELEMS) {
        memset(qdst + bn, 0, (size_t)Q4_GDN_Q8_BLOCK_ELEMS - bn);
    }
}

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
static inline float32x4_t gdn_q8_neon_sanitize(float32x4_t v, uint32x4_t exp_mask, float32x4_t vzero) {
    uint32x4_t nonfin = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
    return vbslq_f32(nonfin, vzero, v);
}

static void gdn_q8_pack_block64_neon(const float *s, uint8_t *blk) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero   = vdupq_n_f32(0.0f);
    float32x4_t vmax0 = vzero, vmax1 = vzero, vmax2 = vzero, vmax3 = vzero;
    for (size_t g = 0u; g < 64u; g += 16u) {
        float32x4_t v0 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 0u),  exp_mask, vzero);
        float32x4_t v1 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 4u),  exp_mask, vzero);
        float32x4_t v2 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 8u),  exp_mask, vzero);
        float32x4_t v3 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 12u), exp_mask, vzero);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
        vmax2 = vmaxq_f32(vmax2, vabsq_f32(v2));
        vmax3 = vmaxq_f32(vmax3, vabsq_f32(v3));
    }
    float32x4_t vmax = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
    float amax = vmaxvq_f32(vmax);
    int8_t *qdst = (int8_t *)(blk + 4u);
    if (!(amax > 0.0f)) {
        float zero = 0.0f;
        memcpy(blk, &zero, sizeof(zero));
        memset(qdst, 0, Q4_GDN_Q8_BLOCK_ELEMS);
        return;
    }
    if (amax < 1e-30f) {
        gdn_q8_pack_block_scalar(s, Q4_GDN_Q8_BLOCK_ELEMS, blk);
        return;
    }
    float scale = gdn_q8_safe_scale(amax);
    if (!(scale > 0.0f)) {
        float zero = 0.0f;
        memcpy(blk, &zero, sizeof(zero));
        memset(qdst, 0, Q4_GDN_Q8_BLOCK_ELEMS);
        return;
    }
    memcpy(blk, &scale, sizeof(scale));
    const float inv = (float)(1.0 / (double)scale);
    const float32x4_t vinv = vdupq_n_f32(inv);
    const float32x4_t vlo  = vdupq_n_f32(-127.0f);
    const float32x4_t vhi  = vdupq_n_f32(127.0f);
    for (size_t g = 0u; g < 64u; g += 16u) {
        float32x4_t v0 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 0u),  exp_mask, vzero);
        float32x4_t v1 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 4u),  exp_mask, vzero);
        float32x4_t v2 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 8u),  exp_mask, vzero);
        float32x4_t v3 = gdn_q8_neon_sanitize(vld1q_f32(s + g + 12u), exp_mask, vzero);
        int32x4_t i0 = vcvtaq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v0, vinv), vlo), vhi));
        int32x4_t i1 = vcvtaq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v1, vinv), vlo), vhi));
        int32x4_t i2 = vcvtaq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v2, vinv), vlo), vhi));
        int32x4_t i3 = vcvtaq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v3, vinv), vlo), vhi));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        int8x16_t b03 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
        vst1q_s8(qdst + g, b03);
    }
}

static void gdn_q8_unpack_block64_neon(const int8_t *qsrc, float scale, float *dst) {
    const float32x4_t vs = vdupq_n_f32(scale);
    for (size_t g = 0u; g < 64u; g += 16u) {
        int8x16_t q    = vld1q_s8(qsrc + g);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(q));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(q));
        vst1q_f32(dst + g + 0u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vs));
        vst1q_f32(dst + g + 4u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
        vst1q_f32(dst + g + 8u,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vs));
        vst1q_f32(dst + g + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
    }
}
#endif

int q4_gdn_state_pack_q8_0(const float *src,
                           size_t n_floats,
                           uint8_t *dst,
                           size_t dst_cap,
                           size_t *out_bytes) {
    if (out_bytes) *out_bytes = 0u;
    if (!src || !dst || n_floats == 0u) return -1;
    const size_t need = q4_gdn_state_q8_0_packed_bytes(n_floats);
    if (need == 0u || dst_cap < need) return -1;

    q4_gdn_q8_hdr_t hdr;
    hdr.magic       = Q4_GDN_Q8_MAGIC;
    hdr.version     = (uint16_t)Q4_GDN_Q8_VERSION;
    hdr.block_elems = (uint16_t)Q4_GDN_Q8_BLOCK_ELEMS;
    hdr.n_floats    = (uint64_t)n_floats;
    memcpy(dst, &hdr, sizeof(hdr));

    const size_t n_blocks = (n_floats - 1u) / (size_t)Q4_GDN_Q8_BLOCK_ELEMS + 1u;
    for (size_t b = 0u; b < n_blocks; b++) {
        const size_t off = b * (size_t)Q4_GDN_Q8_BLOCK_ELEMS;
        const size_t rem = n_floats - off;
        const size_t bn  = (rem >= (size_t)Q4_GDN_Q8_BLOCK_ELEMS) ? (size_t)Q4_GDN_Q8_BLOCK_ELEMS : rem;
        uint8_t *blk = dst + (size_t)Q4_GDN_Q8_HDR_BYTES + b * (size_t)Q4_GDN_Q8_BLOCK_BYTES;
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
        if (bn == (size_t)Q4_GDN_Q8_BLOCK_ELEMS) {
            gdn_q8_pack_block64_neon(src + off, blk);
            continue;
        }
#endif
        gdn_q8_pack_block_scalar(src + off, bn, blk);
    }
    if (out_bytes) *out_bytes = need;
    return 0;
}

int q4_gdn_state_unpack_q8_0(const uint8_t *src,
                             size_t src_bytes,
                             float *dst,
                             size_t n_floats) {
    if (!src || !dst || n_floats == 0u) return -1;
    size_t hdr_n = 0u;
    if (q4_gdn_state_q8_0_peek_n_floats(src, src_bytes, &hdr_n) != 0 || hdr_n != n_floats) {
        return -1;
    }

    const size_t n_blocks = (n_floats - 1u) / (size_t)Q4_GDN_Q8_BLOCK_ELEMS + 1u;
    for (size_t b = 0u; b < n_blocks; b++) {
        const size_t off = b * (size_t)Q4_GDN_Q8_BLOCK_ELEMS;
        const size_t rem = n_floats - off;
        const size_t bn  = (rem >= (size_t)Q4_GDN_Q8_BLOCK_ELEMS) ? (size_t)Q4_GDN_Q8_BLOCK_ELEMS : rem;
        const uint8_t *blk = src + (size_t)Q4_GDN_Q8_HDR_BYTES + b * (size_t)Q4_GDN_Q8_BLOCK_BYTES;
        float scale = 0.0f;
        memcpy(&scale, blk, sizeof(scale));
        if (!isfinite(scale) || !(scale > 0.0f)) {
            memset(dst + off, 0, bn * sizeof(float));
            continue;
        }
        const int8_t *qsrc = (const int8_t *)(blk + 4u);
        const bool safe_fast = ((double)scale * 128.0 <= (double)FLT_MAX);
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
        if (bn == (size_t)Q4_GDN_Q8_BLOCK_ELEMS && safe_fast) {
            gdn_q8_unpack_block64_neon(qsrc, scale, dst + off);
            continue;
        }
#endif
        if (safe_fast) {
            for (size_t k = 0u; k < bn; k++) {
                dst[off + k] = (float)qsrc[k] * scale;
            }
        } else {
            for (size_t k = 0u; k < bn; k++) {
                int qv = (int)qsrc[k];
                if (qv < -127) qv = -127;
                float v = (float)qv * scale;
                dst[off + k] = isfinite(v) ? v : 0.0f;
            }
        }
    }
    return 0;
}

int q4_prefix_state_compact_gdn_q8_0(q4_prefix_state_t *st, uint64_t *out_bytes_saved) {
    if (out_bytes_saved) *out_bytes_saved = 0ULL;
    if (!st) return -1;
    if (st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_FP32 ||
        !st->gdn_s_data || st->gdn_s_bytes == 0ULL) {
        return 0;
    }
    if ((st->gdn_s_bytes % (uint64_t)sizeof(float)) != 0ULL) return -1;
    const size_t n_floats = (size_t)(st->gdn_s_bytes / (uint64_t)sizeof(float));
    const size_t packed_b = q4_gdn_state_q8_0_packed_bytes(n_floats);
    if (packed_b == 0u || (uint64_t)packed_b >= st->gdn_s_bytes) {
        return 0; /* Tiny synthetic buffer (<24 floats): keep exact FP32 */
    }
    uint8_t *buf = (uint8_t *)malloc(packed_b);
    if (!buf) return -1;
    size_t written = 0u;
    if (q4_gdn_state_pack_q8_0((const float *)(const void *)st->gdn_s_data,
                               n_floats, buf, packed_b, &written) != 0) {
        free(buf);
        return -1;
    }
    const uint64_t saved = st->gdn_s_bytes - (uint64_t)written;
    free(st->gdn_s_data);
    st->gdn_s_data      = buf;
    st->gdn_s_bytes     = (uint64_t)written;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_Q8_0;
    if (out_bytes_saved) *out_bytes_saved = saved;
    return 0;
}

int q4_prefix_state_expand_gdn_fp32(q4_prefix_state_t *st) {
    if (!st) return -1;
    if (st->gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32) return 0;
    if (st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_Q8_0) return -1;
    if (!st->gdn_s_data || st->gdn_s_bytes == 0ULL) return -1;
    size_t n_floats = 0u;
    if (q4_gdn_state_q8_0_peek_n_floats(st->gdn_s_data, (size_t)st->gdn_s_bytes, &n_floats) != 0) {
        return -1;
    }
    if (n_floats > SIZE_MAX / sizeof(float)) return -1;
    const size_t fp32_b = n_floats * sizeof(float);
    uint8_t *buf = (uint8_t *)malloc(fp32_b);
    if (!buf) return -1;
    if (q4_gdn_state_unpack_q8_0(st->gdn_s_data, (size_t)st->gdn_s_bytes,
                                 (float *)(void *)buf, n_floats) != 0) {
        free(buf);
        return -1;
    }
    free(st->gdn_s_data);
    st->gdn_s_data      = buf;
    st->gdn_s_bytes     = (uint64_t)fp32_b;
    st->gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
    return 0;
}

uint32_t q4_prefix_collect_anchors_ex(const int32_t *tokens, uint32_t n_tok,
                                      int32_t tok_think_open,
                                      int32_t tok_think_close,
                                      bool include_post_think,
                                      bool include_full_end,
                                      uint32_t *out_lens, uint8_t *out_kinds,
                                      uint32_t max_anchors) {
    if (!tokens || n_tok == 0u || !out_lens || !out_kinds || max_anchors == 0u) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i < n_tok && cnt < max_anchors; i++) {
        if (tok_think_open >= 0 && i >= 1u && tokens[i] == tok_think_open) {
            if (cnt == 0u || out_lens[cnt - 1u] != i) {
                out_lens[cnt]  = i;
                out_kinds[cnt] = (uint8_t)Q4_PC_ANCHOR_PRE_THINK;
                cnt++;
            }
        }
        if (include_post_think && tok_think_close >= 0 && tokens[i] == tok_think_close &&
            i + 1u < n_tok && cnt < max_anchors) {
            uint32_t post_pos = i + 1u;
            if (cnt == 0u || out_lens[cnt - 1u] != post_pos) {
                out_lens[cnt]  = post_pos;
                out_kinds[cnt] = (uint8_t)Q4_PC_ANCHOR_POST_THINK;
                cnt++;
            }
        }
    }
    if (include_full_end && cnt < max_anchors) {
        if (cnt == 0u || out_lens[cnt - 1u] != n_tok) {
            out_lens[cnt]  = n_tok;
            out_kinds[cnt] = (uint8_t)Q4_PC_ANCHOR_EXACT;
            cnt++;
        }
    }
    return cnt;
}

uint32_t q4_prefix_collect_anchors(const int32_t *tokens, uint32_t n_tok,
                                   int32_t tok_think_open,
                                   bool include_full_end,
                                   uint32_t *out_lens, uint8_t *out_kinds,
                                   uint32_t max_anchors) {
    return q4_prefix_collect_anchors_ex(tokens, n_tok, tok_think_open, -1, false,
                                        include_full_end, out_lens, out_kinds, max_anchors);
}

uint32_t q4_prefix_strip_think_spans(const int32_t *tokens, uint32_t n_tok,
                                     int32_t tok_think_open,
                                     int32_t tok_think_close,
                                     int32_t *out_tokens,
                                     uint32_t out_cap) {
    if (!tokens || n_tok == 0u || !out_tokens || out_cap == 0u) return 0u;
    uint32_t out_n = 0u;
    bool skipping = false;
    for (uint32_t i = 0u; i < n_tok && out_n < out_cap; i++) {
        if (!skipping) {
            if (tok_think_open >= 0 && tokens[i] == tok_think_open) {
                /* Only strip closed <think>...</think> spans; preserve trailing open <think> prompt! */
                bool has_close = false;
                if (tok_think_close >= 0) {
                    for (uint32_t j = i + 1u; j < n_tok; j++) {
                        if (tokens[j] == tok_think_close) { has_close = true; break; }
                    }
                }
                if (has_close) {
                    skipping = true;
                    continue;
                }
            }
            out_tokens[out_n++] = tokens[i];
        } else {
            if (tok_think_close >= 0 && tokens[i] == tok_think_close) {
                skipping = false;
            }
        }
    }
    return out_n;
}

uint32_t q4_prefix_find_system_boundary(const int32_t *tokens, uint32_t n_tok,
                                        int32_t tok_im_start,
                                        uint32_t n_system_blocks,
                                        uint32_t min_sys_toks) {
    if (!tokens || n_tok == 0u || tok_im_start < 0 || n_system_blocks == 0u) return 0u;
    if (tokens[0] != tok_im_start) return 0u;
    uint32_t blocks_done = 0u;
    for (uint32_t i = 1u; i < n_tok; i++) {
        if (tokens[i] == tok_im_start) {
            blocks_done++;
            if (blocks_done == n_system_blocks) {
                return (i >= min_sys_toks && i < n_tok) ? i : 0u;
            }
        }
    }
    return 0u;
}

uint32_t q4_prefix_insert_anchor(uint32_t *lens, uint8_t *kinds,
                                 uint32_t cnt, uint32_t max_anchors,
                                 uint32_t anchor_len, uint8_t anchor_kind) {
    if (!lens || !kinds || max_anchors == 0u || anchor_len == 0u) return cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (lens[i] == anchor_len) {
            if (anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM &&
                kinds[i] == (uint8_t)Q4_PC_ANCHOR_EXACT) {
                kinds[i] = anchor_kind;
            }
            return cnt;
        }
    }
    if (cnt >= max_anchors) return cnt;
    uint32_t ins = 0u;
    while (ins < cnt && lens[ins] < anchor_len) ins++;
    if (ins < cnt) {
        memmove(lens  + ins + 1u, lens  + ins, (size_t)(cnt - ins) * sizeof(lens[0]));
        memmove(kinds + ins + 1u, kinds + ins, (size_t)(cnt - ins) * sizeof(kinds[0]));
    }
    lens[ins]  = anchor_len;
    kinds[ins] = anchor_kind;
    return cnt + 1u;
}

uint32_t q4_parse_prefix_coarse_stride_env(const char *env_val, uint32_t default_stride) {
    if (!env_val || !env_val[0]) return default_stride;
    while (*env_val == ' ' || *env_val == '\t') env_val++;
    if (!env_val[0]) return default_stride;
    if (strcmp(env_val, "0") == 0 || strcasecmp(env_val, "off") == 0 ||
        strcasecmp(env_val, "false") == 0 || strcasecmp(env_val, "no") == 0) {
        return 0u;
    }
    if (env_val[0] == '-') return default_stride;
    char *endp = NULL;
    unsigned long v = strtoul(env_val, &endp, 10);
    if (!endp || *endp != '\0') return default_stride;
    if (v == 0ul) return 0u;
    if (v < (unsigned long)Q4_PREFIX_COARSE_STRIDE_MIN) v = (unsigned long)Q4_PREFIX_COARSE_STRIDE_MIN;
    if (v > (unsigned long)Q4_PREFIX_COARSE_STRIDE_MAX) v = (unsigned long)Q4_PREFIX_COARSE_STRIDE_MAX;
    return (uint32_t)v;
}

uint32_t q4_prefix_plan_coarse_anchor(uint32_t n_tok, uint32_t coarse_stride) {
    if (coarse_stride == 0u || coarse_stride == UINT32_MAX) return 0u;
    uint32_t stride = coarse_stride;
    if (stride < Q4_PREFIX_COARSE_STRIDE_MIN) stride = Q4_PREFIX_COARSE_STRIDE_MIN;
    if (stride > Q4_PREFIX_COARSE_STRIDE_MAX) stride = Q4_PREFIX_COARSE_STRIDE_MAX;
    if (n_tok <= stride) return 0u;
    return ((n_tok - 1u) / stride) * stride;
}

uint32_t q4_prefix_insert_coarse_anchor(uint32_t *lens, uint8_t *kinds,
                                        uint32_t cnt, uint32_t max_anchors,
                                        uint32_t n_tok, uint32_t coarse_stride) {
    uint32_t cpos = q4_prefix_plan_coarse_anchor(n_tok, coarse_stride);
    if (cpos == 0u || cpos >= n_tok) return cnt;
    return q4_prefix_insert_anchor(lens, kinds, cnt, max_anchors, cpos, (uint8_t)Q4_PC_ANCHOR_COARSE);
}

bool q4_prefix_tokens_have_visual_pad(const int32_t *tokens, uint32_t n_tokens) {
    if (!tokens || n_tokens == 0u) return false;
    for (uint32_t i = 0u; i < n_tokens; i++) {
        if (tokens[i] == Q4_VIS_TOK_IMAGE_PAD || tokens[i] == Q4_VIS_TOK_VIDEO_PAD) {
            return true;
        }
    }
    return false;
}

static void compute_payload_digest(const int32_t *tokens, uint32_t n_tokens,
                                   const q4_prefix_state_t *st,
                                   uint8_t out_digest[32]) {
    uint8_t sec[6 * 32];
    const uint8_t empty = 0u;
    q4_sha256((tokens && n_tokens) ? (const void *)tokens : &empty,
              (size_t)n_tokens * sizeof(int32_t), sec + 0 * 32);
    q4_sha256((st->kv_data && st->kv_bytes) ? (const void *)st->kv_data : &empty,
              (size_t)st->kv_bytes, sec + 1 * 32);
    q4_sha256((st->gdn_s_data && st->gdn_s_bytes) ? (const void *)st->gdn_s_data : &empty,
              (size_t)st->gdn_s_bytes, sec + 2 * 32);
    q4_sha256((st->gdn_conv_data && st->gdn_conv_bytes) ? (const void *)st->gdn_conv_data : &empty,
              (size_t)st->gdn_conv_bytes, sec + 3 * 32);
    q4_sha256((st->ple_conv_data && st->ple_conv_bytes) ? (const void *)st->ple_conv_data : &empty,
              (size_t)st->ple_conv_bytes, sec + 4 * 32);
    q4_sha256((st->aux_data && st->aux_bytes) ? (const void *)st->aux_data : &empty,
              (size_t)st->aux_bytes, sec + 5 * 32);
    q4_sha256(sec, sizeof(sec), out_digest);
}

static int ensure_dir_recursive(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = write(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static void index_evict_budget_locked(q4_prefix_cache_t *pc) {
    while (pc->max_entries > 0u && pc->n_entries > pc->max_entries) {
        uint32_t vic = 0u;
        for (uint32_t i = 1u; i < pc->n_entries; i++) {
            if (pc->entries[i].last_used_ns < pc->entries[vic].last_used_ns) vic = i;
        }
        (void)unlink(pc->entries[vic].path);
        if (pc->total_disk_bytes >= pc->entries[vic].file_bytes) {
            pc->total_disk_bytes -= pc->entries[vic].file_bytes;
        } else {
            pc->total_disk_bytes = 0ULL;
        }
        pc->entries[vic] = pc->entries[--pc->n_entries];
        pc->stat_disk_evictions++;
    }
    while (pc->max_disk_bytes > 0ULL &&
           pc->total_disk_bytes > pc->max_disk_bytes &&
           pc->n_entries > 1u) {
        uint32_t vic = 0u;
        for (uint32_t i = 1u; i < pc->n_entries; i++) {
            if (pc->entries[i].last_used_ns < pc->entries[vic].last_used_ns) vic = i;
        }
        (void)unlink(pc->entries[vic].path);
        if (pc->total_disk_bytes >= pc->entries[vic].file_bytes) {
            pc->total_disk_bytes -= pc->entries[vic].file_bytes;
        } else {
            pc->total_disk_bytes = 0ULL;
        }
        pc->entries[vic] = pc->entries[--pc->n_entries];
        pc->stat_disk_evictions++;
    }
}

static int index_add_or_update(q4_prefix_cache_t *pc, const pc_index_entry_t *ne) {
    for (uint32_t i = 0; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens == ne->n_tokens &&
            memcmp(pc->entries[i].prefix_sha256, ne->prefix_sha256, 32) == 0) {
            if (strcmp(pc->entries[i].path, ne->path) != 0) {
                (void)unlink(pc->entries[i].path);
            }
            if (pc->total_disk_bytes >= pc->entries[i].file_bytes) {
                pc->total_disk_bytes -= pc->entries[i].file_bytes;
            } else {
                pc->total_disk_bytes = 0ULL;
            }
            pc->entries[i] = *ne;
            pc->total_disk_bytes += ne->file_bytes;
            index_evict_budget_locked(pc);
            return 0;
        }
    }
    if (pc->n_entries >= pc->cap_entries) {
        uint32_t nc = pc->cap_entries ? (pc->cap_entries * 2u) : 16u;
        pc_index_entry_t *arr = (pc_index_entry_t *)realloc(pc->entries, (size_t)nc * sizeof(*arr));
        if (!arr) return -1;
        pc->entries = arr;
        pc->cap_entries = nc;
    }
    pc->entries[pc->n_entries++] = *ne;
    pc->total_disk_bytes += ne->file_bytes;
    index_evict_budget_locked(pc);
    return 0;
}

typedef struct pc_seg_view {
    const uint8_t *ptr;
    size_t         len;
} pc_seg_view_t;

static int pc_write_v2_stream_fd(int fd, uint8_t *stage, size_t stage_cap,
                                 const pc_seg_view_t *segs, size_t n_segs,
                                 size_t zero_pad_bytes) {
    size_t fill = 0u;
    for (size_t s = 0u; s < n_segs; s++) {
        const uint8_t *src = segs[s].ptr;
        size_t rem = segs[s].len;
        while (rem > 0u) {
            size_t take = stage_cap - fill;
            if (take > rem) take = rem;
            memcpy(stage + fill, src, take);
            fill += take;
            src  += take;
            rem  -= take;
            if (fill == stage_cap) {
                if (write_all_fd(fd, stage, stage_cap) != 0) return -1;
                fill = 0u;
            }
        }
    }
    while (zero_pad_bytes > 0u) {
        size_t take = stage_cap - fill;
        if (take > zero_pad_bytes) take = zero_pad_bytes;
        memset(stage + fill, 0, take);
        fill += take;
        zero_pad_bytes -= take;
        if (fill == stage_cap) {
            if (write_all_fd(fd, stage, stage_cap) != 0) return -1;
            fill = 0u;
        }
    }
    if (fill > 0u) {
        if (write_all_fd(fd, stage, fill) != 0) return -1;
    }
    return 0;
}

static int pc_write_v2_odirect(const char *tmp_path,
                               const q4_pc_hdr_t *h,
                               const int32_t *tokens, uint32_t n_tokens,
                               const q4_prefix_state_t *state,
                               uint64_t *out_file_bytes) {
    const uint64_t raw_len = (uint64_t)sizeof(*h)
                           + (uint64_t)n_tokens * sizeof(int32_t)
                           + state->kv_bytes + state->gdn_s_bytes
                           + state->gdn_conv_bytes + state->ple_conv_bytes
                           + state->aux_bytes;
    const uint64_t aligned_len = pc_align_up_4k(raw_len);
    const size_t   pad_bytes   = (size_t)(aligned_len - raw_len);

    void *raw_stage = NULL;
    size_t align = q4_page_align_bytes();
    if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
    if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) return -1;
    uint8_t *stage = (uint8_t *)raw_stage;

    pc_seg_view_t segs[7];
    size_t ns = 0u;
    segs[ns++] = (pc_seg_view_t){ (const uint8_t *)h, sizeof(*h) };
    if (n_tokens > 0u && tokens) {
        segs[ns++] = (pc_seg_view_t){ (const uint8_t *)tokens, (size_t)n_tokens * sizeof(int32_t) };
    }
    if (state->kv_bytes)       segs[ns++] = (pc_seg_view_t){ state->kv_data,       (size_t)state->kv_bytes };
    if (state->gdn_s_bytes)    segs[ns++] = (pc_seg_view_t){ state->gdn_s_data,    (size_t)state->gdn_s_bytes };
    if (state->gdn_conv_bytes) segs[ns++] = (pc_seg_view_t){ state->gdn_conv_data, (size_t)state->gdn_conv_bytes };
    if (state->ple_conv_bytes) segs[ns++] = (pc_seg_view_t){ state->ple_conv_data, (size_t)state->ple_conv_bytes };
    if (state->aux_bytes)      segs[ns++] = (pc_seg_view_t){ state->aux_data,      (size_t)state->aux_bytes };

    bool used_odirect = false;
    int fd = -1;
#if O_DIRECT != 0
    fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC | O_DIRECT, 0600);
    if (fd >= 0) used_odirect = true;
#endif
    if (fd < 0) {
        fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) { free(stage); return -1; }
    }

    int rc = pc_write_v2_stream_fd(fd, stage, PC_V2_IO_CHUNK, segs, ns, pad_bytes);
    if (rc != 0 && used_odirect) {
        /* Some virtual/overlay filesystems accept open(O_DIRECT) then EINVAL on write -> buffered fallback */
        close(fd);
        used_odirect = false;
        fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd >= 0) {
            rc = pc_write_v2_stream_fd(fd, stage, PC_V2_IO_CHUNK, segs, ns, pad_bytes);
        }
    }
    if (fd >= 0) {
        if (rc == 0) {
            (void)fdatasync(fd);
#ifdef POSIX_FADV_DONTNEED
            if (!used_odirect) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        close(fd);
    }
    free(stage);
    if (rc != 0) return -1;
    if (out_file_bytes) *out_file_bytes = aligned_len;
    return 0;
}

typedef struct pc_od_reader {
    int      fd;
    bool     used_odirect;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    size_t   valid;
} pc_od_reader_t;

static int pc_od_read_exact(pc_od_reader_t *r, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    size_t done = 0u;
    while (done < len) {
        if (r->pos < r->valid) {
            size_t avail = r->valid - r->pos;
            size_t take  = len - done;
            if (take > avail) take = avail;
            memcpy(out + done, r->buf + r->pos, take);
            r->pos += take;
            done   += take;
            continue;
        }
        r->pos = 0u;
        r->valid = 0u;
        ssize_t n = read(r->fd, r->buf, r->cap);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        r->valid = (size_t)n;
    }
    return 0;
}

static uint8_t *pc_od_alloc_and_read(pc_od_reader_t *r, uint64_t bytes) {
    if (bytes == 0ULL) return NULL;
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return NULL;
    if (pc_od_read_exact(r, buf, (size_t)bytes) != 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

static bool has_suffix(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

void q4_prefix_apply_moe_fp(const uint8_t base_fp_in[256],
                            uint8_t moe_top_k,
                            uint8_t moe_k_train,
                            uint8_t moe_norm_cal,
                            uint8_t out_sha256[32]) {
    if (!base_fp_in || !out_sha256) return;
    uint8_t r = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t k = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t c = moe_norm_cal;
    if (r == (uint8_t)Q4_TOP_K_EXPERTS && k == (uint8_t)Q4_TOP_K_EXPERTS && c == Q4_MOE_CAL_OFF) {
        /* Exact legacy hash for stock (8, 8, off) -> zero on-disk cache invalidation! */
        q4_sha256(base_fp_in, 256u, out_sha256);
        return;
    }
    uint8_t ext[256u + 16u];
    memcpy(ext, base_fp_in, 256u);
    ext[256u + 0u] = 'Q';
    ext[256u + 1u] = '4';
    ext[256u + 2u] = 'M';
    ext[256u + 3u] = 'K';
    uint32_t vr = (uint32_t)r;
    uint32_t vk = (uint32_t)k;
    uint32_t vc = (uint32_t)c;
    memcpy(ext + 256u + 4u,  &vr, 4u);
    memcpy(ext + 256u + 8u,  &vk, 4u);
    memcpy(ext + 256u + 12u, &vc, 4u);
    q4_sha256(ext, sizeof(ext), out_sha256);
}

void q4_prefix_mix_dense_overlay_fp(uint8_t base_fp_in[256],
                                    const uint8_t overlay_sha256[32]) {
    if (!base_fp_in || !overlay_sha256) return;
    base_fp_in[144] = 'Q';
    base_fp_in[145] = '4';
    base_fp_in[146] = 'S';
    base_fp_in[147] = 'C';
    memcpy(base_fp_in + 148, overlay_sha256, 32u);
}

static bool pc_hdr_matches_moe_vals(const q4_pc_hdr_t *h,
                                    uint8_t moe_top_k,
                                    uint8_t moe_k_train,
                                    uint8_t moe_norm_cal) {
    uint8_t hr = h->moe_top_k ? h->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hk = h->moe_k_train ? h->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hc = h->moe_norm_cal;
    return (hr == moe_top_k && hk == moe_k_train && hc == moe_norm_cal);
}

static bool pc_hdr_matches_moe(const q4_pc_hdr_t *h, const q4_prefix_cache_t *pc) {
    return pc_hdr_matches_moe_vals(h, pc->moe_top_k, pc->moe_k_train, pc->moe_norm_cal);
}

static uint32_t pc_find_disk_entry_locked(const q4_prefix_cache_t *pc,
                                          uint32_t n_tokens,
                                          const uint8_t prefix_sha256[32]) {
    for (uint32_t i = 0u; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens == n_tokens &&
            memcmp(pc->entries[i].prefix_sha256, prefix_sha256, 32u) == 0) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool pc_ram_entry_matches_ctx(const pc_ram_entry_t *re, const q4_prefix_cache_t *pc) {
    return memcmp(re->model_fp_sha256, pc->model_fp, 32u) == 0 &&
           re->moe_top_k    == pc->moe_top_k &&
           re->moe_k_train  == pc->moe_k_train &&
           re->moe_norm_cal == pc->moe_norm_cal;
}

static uint64_t gdn_q8_saved_for_state(const q4_prefix_state_t *st) {
    if (!st || st->gdn_state_dtype != Q4_GDN_STATE_DTYPE_Q8_0 ||
        !st->gdn_s_data || st->gdn_s_bytes == 0ULL) {
        return 0ULL;
    }
    size_t n_f = 0u;
    if (q4_gdn_state_q8_0_peek_n_floats(st->gdn_s_data, (size_t)st->gdn_s_bytes, &n_f) != 0) {
        return 0ULL;
    }
    const uint64_t raw_b = (uint64_t)n_f * (uint64_t)sizeof(float);
    return (raw_b > st->gdn_s_bytes) ? (raw_b - st->gdn_s_bytes) : 0ULL;
}

static int pc_state_clone_ex(const q4_prefix_state_t *src,
                             q4_prefix_state_t *dst,
                             bool compact_gdn_q8,
                             uint64_t *out_saved_bytes) {
    if (out_saved_bytes) *out_saved_bytes = 0ULL;
    if (!src || !dst) return -1;
    memset(dst, 0, sizeof(*dst));
    dst->kv_format       = src->kv_format;
    dst->gdn_state_dtype = src->gdn_state_dtype;
    dst->seq_len         = src->seq_len;
    dst->mtp_seq_len     = src->mtp_seq_len;
    dst->df_ctx_len      = src->df_ctx_len;
    dst->df_epoch        = src->df_epoch;
    memcpy(dst->ngram_window, src->ngram_window, sizeof(dst->ngram_window));
    dst->has_rng         = src->has_rng;
    memcpy(dst->rng_state, src->rng_state, sizeof(dst->rng_state));
    dst->moe_top_k       = src->moe_top_k;
    dst->moe_k_train     = src->moe_k_train;
    dst->moe_norm_cal    = src->moe_norm_cal;
    dst->kv_bytes        = src->kv_bytes;
    dst->gdn_s_bytes     = src->gdn_s_bytes;
    dst->gdn_conv_bytes  = src->gdn_conv_bytes;
    dst->ple_conv_bytes  = src->ple_conv_bytes;
    dst->aux_bytes       = src->aux_bytes;

    if (src->kv_bytes) {
        if (!src->kv_data) goto oom;
        dst->kv_data = (uint8_t *)malloc((size_t)src->kv_bytes);
        if (!dst->kv_data) goto oom;
        memcpy(dst->kv_data, src->kv_data, (size_t)src->kv_bytes);
    }
    if (src->gdn_s_bytes) {
        if (!src->gdn_s_data) goto oom;
        bool did_compact = false;
        if (compact_gdn_q8 &&
            src->gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
            (src->gdn_s_bytes % (uint64_t)sizeof(float)) == 0ULL) {
            const size_t n_f = (size_t)(src->gdn_s_bytes / (uint64_t)sizeof(float));
            const size_t pb  = q4_gdn_state_q8_0_packed_bytes(n_f);
            if (pb > 0u && (uint64_t)pb < src->gdn_s_bytes) {
                dst->gdn_s_data = (uint8_t *)malloc(pb);
                if (!dst->gdn_s_data) goto oom;
                size_t written = 0u;
                if (q4_gdn_state_pack_q8_0((const float *)(const void *)src->gdn_s_data,
                                           n_f, dst->gdn_s_data, pb, &written) != 0) {
                    goto oom;
                }
                dst->gdn_s_bytes     = (uint64_t)written;
                dst->gdn_state_dtype = Q4_GDN_STATE_DTYPE_Q8_0;
                if (out_saved_bytes) *out_saved_bytes = src->gdn_s_bytes - (uint64_t)written;
                did_compact = true;
            }
        }
        if (!did_compact) {
            dst->gdn_s_data = (uint8_t *)malloc((size_t)src->gdn_s_bytes);
            if (!dst->gdn_s_data) goto oom;
            memcpy(dst->gdn_s_data, src->gdn_s_data, (size_t)src->gdn_s_bytes);
        }
    }
    if (src->gdn_conv_bytes) {
        if (!src->gdn_conv_data) goto oom;
        dst->gdn_conv_data = (uint8_t *)malloc((size_t)src->gdn_conv_bytes);
        if (!dst->gdn_conv_data) goto oom;
        memcpy(dst->gdn_conv_data, src->gdn_conv_data, (size_t)src->gdn_conv_bytes);
    }
    if (src->ple_conv_bytes) {
        if (!src->ple_conv_data) goto oom;
        dst->ple_conv_data = (uint8_t *)malloc((size_t)src->ple_conv_bytes);
        if (!dst->ple_conv_data) goto oom;
        memcpy(dst->ple_conv_data, src->ple_conv_data, (size_t)src->ple_conv_bytes);
    }
    if (src->aux_bytes) {
        if (!src->aux_data) goto oom;
        dst->aux_data = (uint8_t *)malloc((size_t)src->aux_bytes);
        if (!dst->aux_data) goto oom;
        memcpy(dst->aux_data, src->aux_data, (size_t)src->aux_bytes);
    }
    return 0;
oom:
    q4_prefix_state_free(dst);
    return -1;
}

static int pc_state_clone(const q4_prefix_state_t *src, q4_prefix_state_t *dst) {
    return pc_state_clone_ex(src, dst, false, NULL);
}

static void ram_free_slot_locked(q4_prefix_cache_t *pc, uint32_t idx, bool count_evict) {
    if (pc->n_ram_entries > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
        pc->n_ram_entries = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    }
    if (idx >= pc->n_ram_entries) return;
    pc_ram_entry_t *re = &pc->ram[idx];
    free(re->tokens);
    q4_prefix_state_free(&re->state);
    if (pc->total_ram_bytes >= re->ram_bytes) pc->total_ram_bytes -= re->ram_bytes;
    else pc->total_ram_bytes = 0ULL;
    if (count_evict) pc->stat_ram_evictions++;
    uint32_t last = --pc->n_ram_entries;
    if (idx < last) {
        pc->ram[idx] = pc->ram[last];
    }
    memset(&pc->ram[last], 0, sizeof(pc->ram[last]));
}

static uint32_t ram_evict_all_locked(q4_prefix_cache_t *pc, bool count_evict) {
    uint32_t n = pc->n_ram_entries;
    while (pc->n_ram_entries > 0u) {
        ram_free_slot_locked(pc, pc->n_ram_entries - 1u, count_evict);
    }
    return n;
}

static bool ram_mem_pressure_evict_locked(q4_prefix_cache_t *pc) {
    if (pc->ram_min_avail_mb <= 0.0) return false;
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    if (si.mem_avail_mb > 0.0 && si.mem_avail_mb < pc->ram_min_avail_mb) {
        (void)ram_evict_all_locked(pc, true);
        return true;
    }
    return false;
}

/* #643: Two-tier L0/L1 eviction policy for ram_max_slots >= 2:
 * Keep Q4_PC_ANCHOR_SYSTEM sticky in L0 while rotating non-SYSTEM turn anchors in L1+. */
static uint32_t ram_pick_victim_locked(const q4_prefix_cache_t *pc, uint8_t incoming_kind) {
    if (pc->ram_max_slots >= 2u && incoming_kind != (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
        uint32_t non_sys_vic = UINT32_MAX;
        for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
            if (pc->ram[i].anchor_kind != (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
                if (non_sys_vic == UINT32_MAX ||
                    pc->ram[i].last_used_ns < pc->ram[non_sys_vic].last_used_ns) {
                    non_sys_vic = i;
                }
            }
        }
        if (non_sys_vic != UINT32_MAX) return non_sys_vic;
    }
    uint32_t vic = 0u;
    for (uint32_t i = 1u; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].last_used_ns < pc->ram[vic].last_used_ns) vic = i;
    }
    return vic;
}

static bool ram_has_close_prethink_sibling_locked(const q4_prefix_cache_t *pc,
                                                  const int32_t *tokens,
                                                  uint32_t n_tokens) {
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        const pc_ram_entry_t *re = &pc->ram[i];
        if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->n_tokens > 0u && re->n_tokens < n_tokens &&
            (n_tokens - re->n_tokens) <= 4u &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)re->n_tokens * sizeof(int32_t)) == 0) {
            return true;
        }
    }
    return false;
}

static bool pc_should_compact_anchor(q4_gdn_state_q8_mode_t mode,
                                     uint32_t ram_max_slots,
                                     uint8_t anchor_kind) {
    if (mode == Q4_GDN_Q8_OFF) return false;
    /* #1718 EG-B10: Coarse shared-prefix checkpoints ALWAYS compact GDN S via EG-B8 q8_0
     * (~15.94 MiB vs 60 MiB) unless explicitly forced off (--no-gdn-state-q8)!
     * Normal fine anchors at B=1 remain exact FP32 (0-byte diff on non-sibling decode). */
    if (anchor_kind == (uint8_t)Q4_PC_ANCHOR_COARSE) return true;
    return q4_gdn_state_q8_should_compact(mode, ram_max_slots);
}

static void ram_put_common_locked(q4_prefix_cache_t *pc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  const uint8_t prefix_sha256[32],
                                  uint8_t anchor_kind,
                                  const q4_prefix_state_t *src_const,
                                  q4_prefix_state_t *src_move,
                                  uint64_t now_ns) {
    const q4_prefix_state_t *state = src_move ? (const q4_prefix_state_t *)src_move : src_const;
    if (!pc || pc->ram_max_slots == 0u || !tokens || n_tokens == 0u || !state) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }
    if (ram_mem_pressure_evict_locked(pc)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    const uint64_t entry_bytes = (uint64_t)n_tokens * sizeof(int32_t)
                               + state->kv_bytes + state->gdn_s_bytes
                               + state->gdn_conv_bytes + state->ple_conv_bytes
                               + state->aux_bytes;
    /* Sanity cap: refuse caching any single entry > 512 MiB in RAM */
    if (entry_bytes > (512ULL << 20)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    /* Check if identical key already resides in RAM LRU -> refresh in place */
    int32_t exist = -1;
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == n_tokens &&
            memcmp(re->prefix_sha256, prefix_sha256, 32u) == 0 &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            exist = (int32_t)i;
            break;
        }
    }

    /* #643: When RAM is full, never let a trailing EXACT anchor within <=4 tokens evict its
     * own PRE_THINK sibling (or L0 SYSTEM anchor), since same-prompt hits use PRE_THINK! */
    if (exist < 0 && pc->n_ram_entries >= pc->ram_max_slots &&
        anchor_kind == (uint8_t)Q4_PC_ANCHOR_EXACT &&
        ram_has_close_prethink_sibling_locked(pc, tokens, n_tokens)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    int32_t *tok_copy = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_copy) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }
    memcpy(tok_copy, tokens, (size_t)n_tokens * sizeof(int32_t));

    const bool do_compact = pc_should_compact_anchor(pc->gdn_q8_mode, pc->ram_max_slots, anchor_kind);
    uint64_t q8_saved = 0ULL;
    q4_prefix_state_t st_owned;
    if (src_move) {
        st_owned = *src_move;
        memset(src_move, 0, sizeof(*src_move));
        src_move->ngram_window[0] = src_move->ngram_window[1] = src_move->ngram_window[2] = -1;
        if (do_compact) {
            (void)q4_prefix_state_compact_gdn_q8_0(&st_owned, &q8_saved);
        }
    } else if (pc_state_clone_ex(src_const, &st_owned, do_compact, &q8_saved) != 0) {
        free(tok_copy);
        return;
    }
    const uint64_t stored_bytes = (uint64_t)n_tokens * sizeof(int32_t)
                                + st_owned.kv_bytes + st_owned.gdn_s_bytes
                                + st_owned.gdn_conv_bytes + st_owned.ple_conv_bytes
                                + st_owned.aux_bytes;
    if (q8_saved > 0ULL) {
        pc->stat_gdn_q8_compactions++;
        pc->stat_gdn_q8_bytes_saved += q8_saved;
    }
    const uint64_t live_saved = (q8_saved > 0ULL) ? q8_saved : gdn_q8_saved_for_state(&st_owned);

    if (exist >= 0) {
        ram_free_slot_locked(pc, (uint32_t)exist, false);
    } else {
        while (pc->n_ram_entries >= pc->ram_max_slots && pc->n_ram_entries > 0u) {
            uint32_t vic = ram_pick_victim_locked(pc, anchor_kind);
            ram_free_slot_locked(pc, vic, true);
        }
    }

    pc_ram_entry_t *dst = &pc->ram[pc->n_ram_entries++];
    memset(dst, 0, sizeof(*dst));
    memcpy(dst->model_fp_sha256, pc->model_fp, 32u);
    memcpy(dst->prefix_sha256, prefix_sha256, 32u);
    dst->moe_top_k          = pc->moe_top_k;
    dst->moe_k_train        = pc->moe_k_train;
    dst->moe_norm_cal       = pc->moe_norm_cal;
    dst->anchor_kind        = anchor_kind;
    dst->n_tokens           = n_tokens;
    dst->tokens             = tok_copy;
    dst->state              = st_owned;
    dst->ram_bytes          = stored_bytes;
    dst->gdn_q8_saved_bytes = live_saved;
    dst->last_used_ns       = now_ns ? now_ns : q4_now_ns();
    pc->total_ram_bytes    += stored_bytes;
}

static void ram_compact_existing_locked(q4_prefix_cache_t *pc) {
    if (!pc || pc->gdn_q8_mode == Q4_GDN_Q8_OFF) return;
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (!pc_should_compact_anchor(pc->gdn_q8_mode, pc->ram_max_slots, re->anchor_kind)) continue;
        uint64_t saved = 0ULL;
        if (re->state.gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
            q4_prefix_state_compact_gdn_q8_0(&re->state, &saved) == 0 &&
            saved > 0ULL) {
            if (re->ram_bytes >= saved) re->ram_bytes -= saved;
            else re->ram_bytes = 0ULL;
            if (pc->total_ram_bytes >= saved) pc->total_ram_bytes -= saved;
            else pc->total_ram_bytes = 0ULL;
            re->gdn_q8_saved_bytes = saved;
            pc->stat_gdn_q8_compactions++;
            pc->stat_gdn_q8_bytes_saved += saved;
        }
    }
}

uint32_t q4_prefix_select_default_ram_slots(bool serve_mode,
                                            bool explicit_set,
                                            uint32_t requested_slots,
                                            double mem_total_mb,
                                            double mem_avail_mb) {
    if (explicit_set) {
        return (requested_slots > Q4_PREFIX_CACHE_MAX_RAM_SLOTS)
             ? Q4_PREFIX_CACHE_MAX_RAM_SLOTS : requested_slots;
    }
    if (serve_mode &&
        mem_total_mb >= Q4_PREFIX_RAM_MIN_TOTAL_MB &&
        mem_avail_mb >= Q4_PREFIX_RAM_MIN_AVAIL_MB) {
        return 2u;
    }
    return 0u;
}

void q4_prefix_cache_set_ram_slots(q4_prefix_cache_t *pc, uint32_t max_ram_slots) {
    if (!pc) return;
    if (max_ram_slots > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
        max_ram_slots = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    }
    pthread_mutex_lock(&pc->mu);
    if (pc->n_ram_entries > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
        pc->n_ram_entries = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    }
    pc->ram_max_slots = max_ram_slots;
    while (pc->n_ram_entries > pc->ram_max_slots && pc->n_ram_entries > 0u) {
        uint32_t vic = ram_pick_victim_locked(pc, (uint8_t)Q4_PC_ANCHOR_EXACT);
        ram_free_slot_locked(pc, vic, true);
    }
    ram_compact_existing_locked(pc);
    pthread_mutex_unlock(&pc->mu);
}

void q4_prefix_cache_set_gdn_q8_mode(q4_prefix_cache_t *pc, q4_gdn_state_q8_mode_t mode) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->gdn_q8_mode = mode;
    ram_compact_existing_locked(pc);
    pthread_mutex_unlock(&pc->mu);
}

q4_gdn_state_q8_mode_t q4_prefix_cache_get_gdn_q8_mode(const q4_prefix_cache_t *pc) {
    if (!pc) return Q4_GDN_Q8_AUTO;
    q4_prefix_cache_t *m = (q4_prefix_cache_t *)pc;
    pthread_mutex_lock(&m->mu);
    q4_gdn_state_q8_mode_t mode = pc->gdn_q8_mode;
    pthread_mutex_unlock(&m->mu);
    return mode;
}

void q4_prefix_cache_set_coarse_stride(q4_prefix_cache_t *pc, uint32_t stride) {
    if (!pc) return;
    uint32_t eff = stride;
    if (eff == UINT32_MAX) {
        eff = 0u;
    } else if (eff > 0u) {
        if (eff < Q4_PREFIX_COARSE_STRIDE_MIN) eff = Q4_PREFIX_COARSE_STRIDE_MIN;
        if (eff > Q4_PREFIX_COARSE_STRIDE_MAX) eff = Q4_PREFIX_COARSE_STRIDE_MAX;
    }
    pthread_mutex_lock(&pc->mu);
    pc->coarse_stride = eff;
    pthread_mutex_unlock(&pc->mu);
}

uint32_t q4_prefix_cache_get_coarse_stride(const q4_prefix_cache_t *pc) {
    if (!pc) return Q4_PREFIX_COARSE_STRIDE_DEFAULT;
    q4_prefix_cache_t *m = (q4_prefix_cache_t *)pc;
    pthread_mutex_lock(&m->mu);
    uint32_t s = pc->coarse_stride;
    pthread_mutex_unlock(&m->mu);
    return s;
}

void q4_prefix_cache_set_mem_guard_mb(q4_prefix_cache_t *pc, double min_avail_mb) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->ram_min_avail_mb = (min_avail_mb > 0.0) ? min_avail_mb : 0.0;
    pthread_mutex_unlock(&pc->mu);
}

uint32_t q4_prefix_cache_check_mem_pressure(q4_prefix_cache_t *pc, double mem_avail_mb) {
    if (!pc) return 0u;
    double avail = mem_avail_mb;
    if (avail < 0.0) {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        avail = si.mem_avail_mb;
    }
    uint32_t evicted = 0u;
    pthread_mutex_lock(&pc->mu);
    double thresh = (pc->ram_min_avail_mb > 0.0) ? pc->ram_min_avail_mb : Q4_PREFIX_RAM_MIN_AVAIL_MB;
    if (avail >= 0.0 && avail < thresh && pc->n_ram_entries > 0u) {
        evicted = ram_evict_all_locked(pc, true);
    }
    pthread_mutex_unlock(&pc->mu);
    return evicted;
}

uint32_t q4_prefix_cache_evict_ram_selective(q4_prefix_cache_t *pc,
                                             bool keep_system,
                                             uint64_t *out_bytes_freed) {
    if (out_bytes_freed) *out_bytes_freed = 0ULL;
    if (!pc) return 0u;
    uint32_t evicted = 0u;
    uint64_t freed = 0ULL;
    pthread_mutex_lock(&pc->mu);
    uint32_t i = 0u;
    while (i < pc->n_ram_entries) {
        if (keep_system && pc->ram[i].anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
            i++;
            continue;
        }
        freed += pc->ram[i].ram_bytes;
        ram_free_slot_locked(pc, i, true);
        evicted++;
    }
    pthread_mutex_unlock(&pc->mu);
    if (out_bytes_freed) *out_bytes_freed = freed;
    return evicted;
}

void q4_prefix_cache_set_moe_routing(q4_prefix_cache_t *pc,
                                     uint8_t moe_top_k,
                                     uint8_t moe_k_train,
                                     uint8_t moe_norm_cal) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->moe_top_k    = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train  = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal = moe_norm_cal;
    for (uint32_t i = pc->n_ram_entries; i > 0u; i--) {
        if (!pc_ram_entry_matches_ctx(&pc->ram[i - 1u], pc)) {
            ram_free_slot_locked(pc, i - 1u, true);
        }
    }
    pthread_mutex_unlock(&pc->mu);
}

static q4_prefix_cache_t *pc_open_common(const char *dir_path,
                                         const uint8_t model_fp_sha256[32],
                                         uint32_t max_entries,
                                         uint32_t max_disk_mb,
                                         bool state_v2_mode,
                                         uint8_t moe_top_k,
                                         uint8_t moe_k_train,
                                         uint8_t moe_norm_cal) {
    if (!dir_path || !dir_path[0]) return NULL;
    if (ensure_dir_recursive(dir_path) != 0) return NULL;

    q4_prefix_cache_t *pc = (q4_prefix_cache_t *)calloc(1, sizeof(*pc));
    if (!pc) return NULL;
    snprintf(pc->dir, sizeof(pc->dir), "%s", dir_path);
    size_t dl = strlen(pc->dir);
    while (dl > 1 && pc->dir[dl - 1] == '/') pc->dir[--dl] = '\0';
    if (model_fp_sha256) memcpy(pc->model_fp, model_fp_sha256, 32);
    pc->moe_top_k        = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train      = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal     = moe_norm_cal;
    pc->max_entries      = max_entries ? max_entries : (state_v2_mode ? 64u : 32u);
    pc->state_v2_mode    = state_v2_mode;
    pc->ram_only_mode    = false;
    pc->max_disk_bytes   = (max_disk_mb > 0u) ? ((uint64_t)max_disk_mb * 1024ULL * 1024ULL) : 0ULL;
    pc->ram_max_slots    = 0u;
    pc->ram_min_avail_mb = Q4_PREFIX_RAM_MIN_AVAIL_MB;
    pc->coarse_stride    = Q4_PREFIX_COARSE_STRIDE_DEFAULT;
    pc->df2_ring_cache   = q4_df2_ring_cache_create(Q4_DF2_KV_RING_SLOTS, Q4_DF2_KV_RING_DEF_MAX_BYTES);
    pthread_mutex_init(&pc->mu, NULL);

    /* Index existing matching .q4pc / .q4state checkpoint files across restarts (and unlink orphan *.tmp) */
    DIR *dp = opendir(pc->dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strstr(de->d_name, ".q4pc.tmp.") != NULL ||
                strstr(de->d_name, ".q4state.tmp.") != NULL ||
                has_suffix(de->d_name, ".tmp")) {
                char tfp[640];
                int twn = snprintf(tfp, sizeof(tfp), "%s/%s", pc->dir, de->d_name);
                if (twn > 0 && (size_t)twn < sizeof(tfp)) {
                    struct stat tst;
                    if (stat(tfp, &tst) == 0 && S_ISREG(tst.st_mode)) {
                        (void)unlink(tfp);
                    }
                }
                continue;
            }
            const bool is_q4pc    = has_suffix(de->d_name, ".q4pc");
            const bool is_q4state = has_suffix(de->d_name, ".q4state");
            if (!is_q4pc && !is_q4state) continue;
            if (state_v2_mode && !is_q4state) continue;
            if (!state_v2_mode && !is_q4pc) continue;

            char fp[640];
            int wn = snprintf(fp, sizeof(fp), "%s/%s", pc->dir, de->d_name);
            if (wn <= 0 || (size_t)wn >= sizeof(fp)) continue;
            struct stat st;
            if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
                continue;
            }
            int fd = open(fp, O_RDONLY);
            if (fd < 0) continue;
            q4_pc_hdr_t h;
            bool hdr_v2 = false;
            bool ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                      pc_hdr_magic_ok(&h, &hdr_v2) &&
                      (hdr_v2 == state_v2_mode) &&
                      h.n_tokens > 0 &&
                      memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                      pc_hdr_matches_moe(&h, pc);
            close(fd);
            if (!ok) continue;

            if (!pc_hdr_sizes_fit_file(&h, (uint64_t)st.st_size, true, hdr_v2)) continue;

            pc_index_entry_t ie;
            memset(&ie, 0, sizeof(ie));
            snprintf(ie.path, sizeof(ie.path), "%s", fp);
            memcpy(ie.prefix_sha256, h.prefix_sha256, 32);
            ie.n_tokens     = h.n_tokens;
            ie.anchor_kind  = (uint8_t)h.anchor_kind;
            ie.file_bytes   = (uint64_t)st.st_size;
            ie.last_used_ns = h.created_ns ? h.created_ns : pc_next_ts_locked(pc);
            if (ie.last_used_ns > pc->last_ts_ns) pc->last_ts_ns = ie.last_used_ns;
            (void)index_add_or_update(pc, &ie);
        }
        closedir(dp);
    }
    return pc;
}

q4_prefix_cache_t *q4_prefix_cache_open_ex(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal) {
    return pc_open_common(dir_path, model_fp_sha256, max_entries, 0u, false,
                          moe_top_k, moe_k_train, moe_norm_cal);
}

q4_prefix_cache_t *q4_prefix_cache_open_v2(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint32_t max_disk_mb,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal) {
    return pc_open_common(dir_path, model_fp_sha256, max_entries,
                          max_disk_mb ? max_disk_mb : Q4_STATE_CACHE_DEF_MB, true,
                          moe_top_k, moe_k_train, moe_norm_cal);
}

q4_prefix_cache_t *q4_prefix_cache_open_ram_only(const uint8_t model_fp_sha256[32],
                                                 uint32_t max_ram_slots,
                                                 uint8_t moe_top_k,
                                                 uint8_t moe_k_train,
                                                 uint8_t moe_norm_cal) {
    q4_prefix_cache_t *pc = (q4_prefix_cache_t *)calloc(1, sizeof(*pc));
    if (!pc) return NULL;
    if (model_fp_sha256) memcpy(pc->model_fp, model_fp_sha256, 32);
    pc->moe_top_k        = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train      = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal     = moe_norm_cal;
    pc->max_entries      = 0u;
    pc->state_v2_mode    = false;
    pc->ram_only_mode    = true;
    pc->max_disk_bytes   = 0ULL;
    uint32_t rs          = max_ram_slots ? max_ram_slots : 2u;
    if (rs > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) rs = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    pc->ram_max_slots    = rs;
    pc->ram_min_avail_mb = Q4_PREFIX_RAM_MIN_AVAIL_MB;
    pc->coarse_stride    = Q4_PREFIX_COARSE_STRIDE_DEFAULT;
    pc->df2_ring_cache   = q4_df2_ring_cache_create(Q4_DF2_KV_RING_SLOTS, Q4_DF2_KV_RING_DEF_MAX_BYTES);
    pthread_mutex_init(&pc->mu, NULL);
    return pc;
}

void q4_prefix_cache_set_max_disk_mb(q4_prefix_cache_t *pc, uint32_t max_disk_mb) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->max_disk_bytes = (max_disk_mb > 0u) ? ((uint64_t)max_disk_mb * 1024ULL * 1024ULL) : 0ULL;
    if (pc->max_disk_bytes > 0ULL) index_evict_budget_locked(pc);
    pthread_mutex_unlock(&pc->mu);
}

q4_prefix_cache_t *q4_prefix_cache_open(const char *dir_path,
                                        const uint8_t model_fp_sha256[32],
                                        uint32_t max_entries) {
    return q4_prefix_cache_open_ex(dir_path, model_fp_sha256, max_entries,
                                   (uint8_t)Q4_TOP_K_EXPERTS, (uint8_t)Q4_TOP_K_EXPERTS, Q4_MOE_CAL_OFF);
}

void q4_prefix_cache_close(q4_prefix_cache_t *pc) {
    if (!pc) return;
    (void)ram_evict_all_locked(pc, false);
    q4_df2_ring_cache_destroy(pc->df2_ring_cache);
    pc->df2_ring_cache = NULL;
    free(pc->entries);
    pthread_mutex_destroy(&pc->mu);
    free(pc);
}

static int pc_save_impl(q4_prefix_cache_t *pc,
                        const int32_t *tokens, uint32_t n_tokens,
                        q4_pc_anchor_kind_t anchor_kind,
                        const q4_prefix_state_t *state_const,
                        q4_prefix_state_t *state_move,
                        bool ram_only_override) {
    const q4_prefix_state_t *state = state_move ? (const q4_prefix_state_t *)state_move : state_const;
    if (!pc || !tokens || n_tokens == 0 || !state) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }
    /* #432 (nefon PR #8): never persist prefixes containing visual pad IDs (248056/248057)
     * because identical pad token IDs carry different pixel embeddings across turns. */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }
    if ((state->kv_bytes && !state->kv_data) ||
        (state->gdn_s_bytes && !state->gdn_s_data) ||
        (state->gdn_conv_bytes && !state->gdn_conv_data) ||
        (state->ple_conv_bytes && !state->ple_conv_data) ||
        (state->aux_bytes && !state->aux_data)) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

    const bool skip_disk = ram_only_override || pc->ram_only_mode || pc->dir[0] == '\0';
    uint8_t prefix_sha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), prefix_sha);

    /* #1689 D6c (nefon v0.5.1): Warm-cache DFlash2 sliding KV ring alongside prefix snapshot */
    if (pc->df2_ring_cache && state->df_ctx_len > 0u && state->aux_data && state->aux_bytes > 0ULL) {
        (void)q4_df2_ring_cache_put(pc->df2_ring_cache, prefix_sha, n_tokens,
                                    state->df_ctx_len, state->df_epoch,
                                    state->aux_data, (size_t)state->aux_bytes);
    }

    int32_t norm_ng[3];
    norm_ng[0] = (n_tokens >= 3u) ? tokens[n_tokens - 3u] : state->ngram_window[0];
    norm_ng[1] = (n_tokens >= 2u) ? tokens[n_tokens - 2u] : state->ngram_window[1];
    norm_ng[2] = tokens[n_tokens - 1u];

    uint8_t sr = state->moe_top_k ? state->moe_top_k : pc->moe_top_k;
    uint8_t sk = state->moe_k_train ? state->moe_k_train : pc->moe_k_train;
    uint8_t sc = state->moe_top_k ? state->moe_norm_cal : pc->moe_norm_cal;

    if (skip_disk) {
        /* Wave-15B RAM-only L1 save (0 B flash wear for POST /api/prewarm & RAM-only caches!) */
        pthread_mutex_lock(&pc->mu);
        uint64_t ts = pc_next_ts_locked(pc);
        if (pc->ram_max_slots > 0u) {
            if (state_move) {
                memcpy(state_move->ngram_window, norm_ng, sizeof(norm_ng));
                state_move->moe_top_k    = sr ? sr : (uint8_t)Q4_TOP_K_EXPERTS;
                state_move->moe_k_train  = sk ? sk : (uint8_t)Q4_TOP_K_EXPERTS;
                state_move->moe_norm_cal = sc;
                ram_put_common_locked(pc, tokens, n_tokens, prefix_sha,
                                      (uint8_t)anchor_kind, NULL, state_move, ts);
            } else {
                q4_prefix_state_t norm_st = *state;
                memcpy(norm_st.ngram_window, norm_ng, sizeof(norm_ng));
                norm_st.moe_top_k    = sr ? sr : (uint8_t)Q4_TOP_K_EXPERTS;
                norm_st.moe_k_train  = sk ? sk : (uint8_t)Q4_TOP_K_EXPERTS;
                norm_st.moe_norm_cal = sc;
                ram_put_common_locked(pc, tokens, n_tokens, prefix_sha,
                                      (uint8_t)anchor_kind, &norm_st, NULL, ts);
            }
        } else if (state_move) {
            q4_prefix_state_free(state_move);
        }
        pc->stat_saves++;
        if (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_saves++;
        if (anchor_kind == Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_saves++;
        if (anchor_kind == Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_saves++;
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    /* #1718 EG-B10: Persist Q4_PC_ANCHOR_COARSE snapshots with EG-B8 q8_0 GDN (~15.94 MiB vs 60 MiB)
     * on BOTH disk and RAM unless caller explicitly forced --no-gdn-state-q8 (Q4_GDN_Q8_OFF). */
    uint64_t disk_q8_saved = 0ULL;
    uint8_t *tmp_q8_gdn    = NULL;
    q4_prefix_state_t disk_st_view = *state;
    const q4_prefix_state_t *disk_state = state;
    if (anchor_kind == Q4_PC_ANCHOR_COARSE &&
        pc->gdn_q8_mode != Q4_GDN_Q8_OFF &&
        state->gdn_state_dtype == Q4_GDN_STATE_DTYPE_FP32 &&
        state->gdn_s_data && state->gdn_s_bytes > 0ULL &&
        (state->gdn_s_bytes % (uint64_t)sizeof(float)) == 0ULL) {
        if (state_move) {
            (void)q4_prefix_state_compact_gdn_q8_0(state_move, &disk_q8_saved);
            disk_state = state_move;
        } else {
            const size_t n_f = (size_t)(state->gdn_s_bytes / (uint64_t)sizeof(float));
            const size_t pb  = q4_gdn_state_q8_0_packed_bytes(n_f);
            if (pb > 0u && (uint64_t)pb < state->gdn_s_bytes) {
                tmp_q8_gdn = (uint8_t *)malloc(pb);
                size_t written = 0u;
                if (tmp_q8_gdn &&
                    q4_gdn_state_pack_q8_0((const float *)(const void *)state->gdn_s_data,
                                           n_f, tmp_q8_gdn, pb, &written) == 0) {
                    disk_st_view.gdn_s_data      = tmp_q8_gdn;
                    disk_st_view.gdn_s_bytes     = (uint64_t)written;
                    disk_st_view.gdn_state_dtype = Q4_GDN_STATE_DTYPE_Q8_0;
                    disk_q8_saved                = state->gdn_s_bytes - (uint64_t)written;
                    disk_state                   = &disk_st_view;
                } else {
                    free(tmp_q8_gdn);
                    tmp_q8_gdn = NULL;
                }
            }
        }
    }

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = pc->state_v2_mode ? Q4_MAGIC_STATE_V2 : Q4_MAGIC_PREFIX_CACHE;
    h.version         = pc->state_v2_mode ? Q4_STATE_V2_VER   : Q4_PREFIX_CACHE_VER;
    h.header_bytes    = sizeof(q4_pc_hdr_t);
    h.anchor_kind     = (uint32_t)anchor_kind;
    h.n_tokens        = n_tokens;
    h.kv_format       = disk_state->kv_format;
    h.gdn_state_dtype = disk_state->gdn_state_dtype;
    h.seq_len         = disk_state->seq_len;
    h.mtp_seq_len     = disk_state->mtp_seq_len;
    h.df_ctx_len      = disk_state->df_ctx_len;
    h.df_epoch        = disk_state->df_epoch;
    h.reserved0       = pc->state_v2_mode ? Q4_STATE_V2_ALIGN : 0u;
    memcpy(h.ngram_window, norm_ng, sizeof(norm_ng));
    h.has_rng         = disk_state->has_rng ? 1u : 0u;
    if (disk_state->has_rng) memcpy(h.rng_state, disk_state->rng_state, sizeof(h.rng_state));
    if (sr == (uint8_t)Q4_TOP_K_EXPERTS && sk == (uint8_t)Q4_TOP_K_EXPERTS && sc == Q4_MOE_CAL_OFF) {
        h.moe_top_k = 0u; h.moe_k_train = 0u; h.moe_norm_cal = 0u;
    } else {
        h.moe_top_k = sr; h.moe_k_train = sk; h.moe_norm_cal = sc;
    }
    h.kv_bytes        = disk_state->kv_bytes;
    h.gdn_s_bytes     = disk_state->gdn_s_bytes;
    h.gdn_conv_bytes  = disk_state->gdn_conv_bytes;
    h.ple_conv_bytes  = disk_state->ple_conv_bytes;
    h.aux_bytes       = disk_state->aux_bytes;
    pthread_mutex_lock(&pc->mu);
    h.created_ns      = pc_next_ts_locked(pc);
    pthread_mutex_unlock(&pc->mu);
    memcpy(h.model_fp_sha256, pc->model_fp, 32);
    memcpy(h.prefix_sha256, prefix_sha, 32);
    compute_payload_digest(tokens, n_tokens, disk_state, h.payload_sha256);

    static const char hx[] = "0123456789abcdef";
    char hex16[17];
    for (int i = 0; i < 8; i++) {
        hex16[i * 2]     = hx[(h.prefix_sha256[i] >> 4) & 0xFu];
        hex16[i * 2 + 1] = hx[h.prefix_sha256[i] & 0xFu];
    }
    hex16[16] = '\0';

    char final_path[640], tmp_path[672];
    const char *tag = q4_pc_anchor_kind_to_str((uint8_t)anchor_kind);
    const char *ext = pc->state_v2_mode ? "q4state" : "q4pc";
    int fn;
    if (h.moe_top_k == 0u && h.moe_k_train == 0u && h.moe_norm_cal == 0u) {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s.%s",
                      pc->dir, hex16, n_tokens, tag, ext);
    } else {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s_k%u_%u_c%u.%s",
                      pc->dir, hex16, n_tokens, tag,
                      (unsigned)h.moe_top_k, (unsigned)h.moe_k_train, (unsigned)h.moe_norm_cal, ext);
    }
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu",
                      final_path, (int)getpid(), (unsigned long long)(h.created_ns & 0xFFFFu));
    if (fn <= 0 || (size_t)fn >= sizeof(final_path) || tn <= 0 || (size_t)tn >= sizeof(tmp_path)) {
        free(tmp_q8_gdn);
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

    uint64_t fsz = 0ULL;
    int rc = 0;
    if (pc->state_v2_mode) {
        rc = pc_write_v2_odirect(tmp_path, &h, tokens, n_tokens, disk_state, &fsz);
    } else {
        int fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) {
            free(tmp_q8_gdn);
            if (state_move) q4_prefix_state_free(state_move);
            return -1;
        }
        rc = write_all_fd(fd, &h, sizeof(h));
        if (rc == 0) rc = write_all_fd(fd, tokens, (size_t)n_tokens * sizeof(int32_t));
        if (rc == 0 && disk_state->kv_bytes)       rc = write_all_fd(fd, disk_state->kv_data, (size_t)disk_state->kv_bytes);
        if (rc == 0 && disk_state->gdn_s_bytes)    rc = write_all_fd(fd, disk_state->gdn_s_data, (size_t)disk_state->gdn_s_bytes);
        if (rc == 0 && disk_state->gdn_conv_bytes) rc = write_all_fd(fd, disk_state->gdn_conv_data, (size_t)disk_state->gdn_conv_bytes);
        if (rc == 0 && disk_state->ple_conv_bytes) rc = write_all_fd(fd, disk_state->ple_conv_data, (size_t)disk_state->ple_conv_bytes);
        if (rc == 0 && disk_state->aux_bytes)      rc = write_all_fd(fd, disk_state->aux_data, (size_t)disk_state->aux_bytes);
        close(fd);
        fsz = sizeof(q4_pc_hdr_t) + (uint64_t)n_tokens * sizeof(int32_t)
            + disk_state->kv_bytes + disk_state->gdn_s_bytes + disk_state->gdn_conv_bytes
            + disk_state->ple_conv_bytes + disk_state->aux_bytes;
    }
    if (rc != 0 || rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_q8_gdn);
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

    pthread_mutex_lock(&pc->mu);
    if (disk_q8_saved > 0ULL) {
        pc->stat_gdn_q8_compactions++;
        pc->stat_gdn_q8_bytes_saved += disk_q8_saved;
    }
    pc_index_entry_t ie;
    memset(&ie, 0, sizeof(ie));
    snprintf(ie.path, sizeof(ie.path), "%s", final_path);
    memcpy(ie.prefix_sha256, h.prefix_sha256, 32);
    ie.n_tokens     = n_tokens;
    ie.anchor_kind  = (uint8_t)anchor_kind;
    ie.file_bytes   = fsz;
    ie.last_used_ns = h.created_ns;
    int irc = index_add_or_update(pc, &ie);
    if (irc == 0 && pc->ram_max_slots > 0u) {
        if (state_move) {
            memcpy(state_move->ngram_window, h.ngram_window, sizeof(state_move->ngram_window));
            state_move->moe_top_k    = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
            state_move->moe_k_train  = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
            state_move->moe_norm_cal = h.moe_norm_cal;
            ram_put_common_locked(pc, tokens, n_tokens, h.prefix_sha256,
                                  (uint8_t)anchor_kind, NULL, state_move, h.created_ns);
        } else {
            q4_prefix_state_t norm_st = *disk_state;
            memcpy(norm_st.ngram_window, h.ngram_window, sizeof(norm_st.ngram_window));
            norm_st.moe_top_k    = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
            norm_st.moe_k_train  = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
            norm_st.moe_norm_cal = h.moe_norm_cal;
            ram_put_common_locked(pc, tokens, n_tokens, h.prefix_sha256,
                                  (uint8_t)anchor_kind, &norm_st, NULL, h.created_ns);
        }
    } else if (state_move) {
        q4_prefix_state_free(state_move);
    }
    free(tmp_q8_gdn);
    pc->stat_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_saves++;
    pthread_mutex_unlock(&pc->mu);
    return irc;
}

int q4_prefix_cache_save(q4_prefix_cache_t *pc,
                         const int32_t *tokens, uint32_t n_tokens,
                         q4_pc_anchor_kind_t anchor_kind,
                         const q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, state, NULL, false);
}

int q4_prefix_cache_save_move(q4_prefix_cache_t *pc,
                              const int32_t *tokens, uint32_t n_tokens,
                              q4_pc_anchor_kind_t anchor_kind,
                              q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, NULL, state, false);
}

int q4_prefix_cache_save_ram_only(q4_prefix_cache_t *pc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  q4_pc_anchor_kind_t anchor_kind,
                                  const q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, state, NULL, true);
}

int q4_prefix_cache_save_move_ram_only(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       q4_pc_anchor_kind_t anchor_kind,
                                       q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, NULL, state, true);
}

bool q4_prefix_cache_has_exact(q4_prefix_cache_t *pc,
                               const int32_t *tokens, uint32_t n_tokens) {
    if (!pc || !tokens || n_tokens == 0u) return false;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return false;

    uint8_t want_sha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), want_sha);

    bool found = false;
    pthread_mutex_lock(&pc->mu);
    uint64_t now = pc_next_ts_locked(pc);
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == n_tokens &&
            memcmp(re->prefix_sha256, want_sha, 32u) == 0 &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            re->last_used_ns = now;
            found = true;
            break;
        }
    }
    if (!found) {
        for (uint32_t i = 0u; i < pc->n_entries; i++) {
            pc_index_entry_t *ie = &pc->entries[i];
            if (ie->n_tokens == n_tokens &&
                memcmp(ie->prefix_sha256, want_sha, 32u) == 0) {
                ie->last_used_ns = now;
                found = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&pc->mu);
    return found;
}

typedef struct pc_cand {
    uint32_t idx;
    uint32_t n_tokens;
    uint8_t  is_ram;
} pc_cand_t;

static int cmp_cand_asc(const void *pa, const void *pb) {
    const pc_cand_t *a = (const pc_cand_t *)pa;
    const pc_cand_t *b = (const pc_cand_t *)pb;
    if (a->n_tokens < b->n_tokens) return -1;
    if (a->n_tokens > b->n_tokens) return 1;
    return 0;
}

uint32_t q4_prefix_cache_peek_best_len(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       uint32_t max_match_len) {
    if (!pc || !tokens || n_tokens == 0u) return 0u;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0u;
    uint32_t cap_len = (max_match_len > 0u && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&pc->mu);
    if (pc->n_entries == 0u && pc->n_ram_entries == 0u) {
        pthread_mutex_unlock(&pc->mu);
        return 0u;
    }
    uint32_t max_cands = pc->n_entries + pc->n_ram_entries;
    pc_cand_t *cands = (pc_cand_t *)malloc((size_t)max_cands * sizeof(pc_cand_t));
    if (!cands) {
        pthread_mutex_unlock(&pc->mu);
        return 0u;
    }
    uint32_t nc = 0u;
    for (uint32_t i = 0u; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens > 0u && pc->entries[i].n_tokens <= cap_len) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->entries[i].n_tokens;
            cands[nc].is_ram   = 0u;
            nc++;
        }
    }
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].n_tokens > 0u && pc->ram[i].n_tokens <= cap_len &&
            pc_ram_entry_matches_ctx(&pc->ram[i], pc)) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->ram[i].n_tokens;
            cands[nc].is_ram   = 1u;
            nc++;
        }
    }
    if (nc > 1u) qsort(cands, nc, sizeof(pc_cand_t), cmp_cand_asc);

    q4_sha256_ctx_t sh;
    q4_sha256_init(&sh);
    uint32_t hashed_toks = 0u;
    uint8_t  cur_hash[32] = {0};
    uint32_t best_len = 0u;

    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t c_ntok = cands[c].n_tokens;
        if (c_ntok > hashed_toks) {
            q4_sha256_update(&sh, tokens + hashed_toks,
                             (size_t)(c_ntok - hashed_toks) * sizeof(int32_t));
            hashed_toks = c_ntok;
            q4_sha256_final(&sh, cur_hash);
        }
        if (cands[c].is_ram) {
            const pc_ram_entry_t *re = &pc->ram[cands[c].idx];
            if (memcmp(cur_hash, re->prefix_sha256, 32u) == 0 &&
                re->tokens != NULL &&
                memcmp(re->tokens, tokens, (size_t)c_ntok * sizeof(int32_t)) == 0 &&
                c_ntok > best_len) {
                best_len = c_ntok;
            }
        } else {
            const pc_index_entry_t *ie = &pc->entries[cands[c].idx];
            if (memcmp(cur_hash, ie->prefix_sha256, 32u) == 0 &&
                ie->n_tokens > best_len) {
                best_len = ie->n_tokens;
            }
        }
    }
    free(cands);
    pthread_mutex_unlock(&pc->mu);
    return best_len;
}

bool q4_prefix_cache_note_live_hit(q4_prefix_cache_t *pc,
                                   const int32_t *tokens, uint32_t matched_len) {
    if (!pc || !tokens || matched_len == 0u) return false;
    if (q4_prefix_tokens_have_visual_pad(tokens, matched_len)) return false;
    uint8_t psha[32];
    q4_sha256(tokens, (size_t)matched_len * sizeof(int32_t), psha);
    bool touched = false;
    pthread_mutex_lock(&pc->mu);
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == matched_len &&
            pc_ram_entry_matches_ctx(re, pc) &&
            memcmp(re->prefix_sha256, psha, 32u) == 0 &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)matched_len * sizeof(int32_t)) == 0) {
            re->last_used_ns = q4_now_ns();
            pc->stat_lookups++;
            pc->stat_hits++;
            pc->stat_ram_hits++;
            if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
            else if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) pc->stat_system_hits++;
            else if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_COARSE) pc->stat_coarse_hits++;
            touched = true;
            break;
        }
    }
    pthread_mutex_unlock(&pc->mu);
    return touched;
}

static uint8_t *alloc_and_read(int fd, uint64_t bytes) {
    if (bytes == 0) return NULL;
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return NULL;
    if (read_all_fd(fd, buf, (size_t)bytes) != 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

static int pc_load_best_impl(q4_prefix_cache_t *pc,
                             const int32_t *tokens, uint32_t n_tokens,
                             uint32_t max_match_len,
                             q4_prefix_state_t *out_state,
                             q4_prefix_visit_fn visit_fn,
                             void *visit_user,
                             uint32_t *out_matched_len,
                             uint8_t *out_anchor_kind,
                             bool *out_from_ram) {
    if (out_matched_len) *out_matched_len = 0;
    if (out_anchor_kind) *out_anchor_kind = 0;
    if (out_from_ram)    *out_from_ram    = false;
    if (!pc || !tokens || n_tokens == 0 || (!out_state && !visit_fn)) return -1;
    if (out_state) {
        memset(out_state, 0, sizeof(*out_state));
        out_state->ngram_window[0] = out_state->ngram_window[1] = out_state->ngram_window[2] = -1;
    }
    /* #432 (nefon PR #8): cleanly bypass prefix-cache lookup on visual prompts */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;

    uint32_t cap_len = (max_match_len > 0 && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&pc->mu);
    pc->stat_lookups++;
    if (pc->n_ram_entries > 0u) {
        (void)ram_mem_pressure_evict_locked(pc);
    }
    if (pc->n_entries == 0 && pc->n_ram_entries == 0) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    uint32_t max_cands = pc->n_entries + pc->n_ram_entries;
    pc_cand_t *cands = (pc_cand_t *)malloc((size_t)max_cands * sizeof(pc_cand_t));
    if (!cands) { pthread_mutex_unlock(&pc->mu); return -1; }
    uint32_t nc = 0;
    for (uint32_t i = 0; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens > 0 && pc->entries[i].n_tokens <= cap_len) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->entries[i].n_tokens;
            cands[nc].is_ram   = 0u;
            nc++;
        }
    }
    for (uint32_t i = 0; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].n_tokens > 0 && pc->ram[i].n_tokens <= cap_len &&
            pc_ram_entry_matches_ctx(&pc->ram[i], pc)) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->ram[i].n_tokens;
            cands[nc].is_ram   = 1u;
            nc++;
        }
    }
    /* #155/#156 B6c O(n) streaming SHA-256 fix: sort unique lengths ascending and
     * hash tokens in ONE linear pass (copying ctx to finalize at each distinct length),
     * keeping longest-match semantics (eliminates 53.19x O(M*n) re-hashing!). */
    if (nc > 1) qsort(cands, nc, sizeof(pc_cand_t), cmp_cand_asc);

    q4_sha256_ctx_t sh;
    q4_sha256_init(&sh);
    uint32_t hashed_toks = 0;
    uint8_t  cur_hash[32] = {0};
    uint32_t disk_match_len = 0u;
    uint8_t  disk_match_hash[32] = {0};
    char     match_path[640] = {0};
    uint32_t match_idx = UINT32_MAX;
    uint32_t ram_match_idx = UINT32_MAX;
    uint32_t ram_match_len = 0u;

    for (uint32_t c = 0; c < nc; c++) {
        uint32_t c_ntok = cands[c].n_tokens;
        if (c_ntok > hashed_toks) {
            q4_sha256_update(&sh, tokens + hashed_toks,
                             (size_t)(c_ntok - hashed_toks) * sizeof(int32_t));
            hashed_toks = c_ntok;
            q4_sha256_final(&sh, cur_hash);
        }
        if (cands[c].is_ram) {
            pc_ram_entry_t *re = &pc->ram[cands[c].idx];
            if (memcmp(cur_hash, re->prefix_sha256, 32) == 0 &&
                re->tokens != NULL &&
                memcmp(re->tokens, tokens, (size_t)c_ntok * sizeof(int32_t)) == 0 &&
                (ram_match_idx == UINT32_MAX || c_ntok > ram_match_len)) {
                ram_match_idx = cands[c].idx;
                ram_match_len = c_ntok;
            }
        } else {
            pc_index_entry_t *ie = &pc->entries[cands[c].idx];
            if (memcmp(cur_hash, ie->prefix_sha256, 32) == 0 &&
                (match_idx == UINT32_MAX || ie->n_tokens > disk_match_len)) {
                snprintf(match_path, sizeof(match_path), "%s", ie->path);
                match_idx      = cands[c].idx;
                disk_match_len = ie->n_tokens;
                memcpy(disk_match_hash, cur_hash, 32);
            }
        }
    }
    free(cands);

    /* Fast path (#638/#643): if longest matching prefix is resident in RAM LRU -> 0 UFS reads,
     * 0 C SHA-256, and (with visit_fn) 0 malloc / 0 intermediate 78 MiB clone! */
    if (ram_match_idx != UINT32_MAX && ram_match_len >= disk_match_len) {
        pc_ram_entry_t *re = &pc->ram[ram_match_idx];
        uint32_t m_ntok = re->n_tokens;
        uint8_t  m_kind = re->anchor_kind;
        if (visit_fn) {
            int vrc = visit_fn(visit_user, &re->state, m_ntok, m_kind, true);
            if (vrc == 0) {
                uint64_t now = pc_next_ts_locked(pc);
                re->last_used_ns = now;
                if (match_idx != UINT32_MAX && disk_match_len == ram_match_len) {
                    pc->entries[match_idx].last_used_ns = now;
                }
                pc->stat_hits++;
                pc->stat_ram_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_hits++;
                pthread_mutex_unlock(&pc->mu);
                if (out_matched_len) *out_matched_len = m_ntok;
                if (out_anchor_kind) *out_anchor_kind = m_kind;
                if (out_from_ram)    *out_from_ram    = true;
                return 1;
            }
            pthread_mutex_unlock(&pc->mu);
            return 0;
        } else {
            q4_prefix_state_t cloned;
            if (pc_state_clone(&re->state, &cloned) == 0) {
                uint8_t m_sha[32];
                memcpy(m_sha, re->prefix_sha256, 32u);
                uint64_t now = pc_next_ts_locked(pc);
                re->last_used_ns = now;
                if (match_idx != UINT32_MAX && disk_match_len == ram_match_len) {
                    pc->entries[match_idx].last_used_ns = now;
                }
                pc->stat_hits++;
                pc->stat_ram_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_hits++;
                pthread_mutex_unlock(&pc->mu);
                /* #1689 D6c (nefon v0.5.1): Rehydrate warm DFlash2 KV ring from 4-slot LRU if absent */
                if (pc->df2_ring_cache && (cloned.df_ctx_len == 0u || !cloned.aux_data || cloned.aux_bytes == 0ULL)) {
                    size_t ring_sz = 0u;
                    uint32_t df_ctx = 0u, df_ep = 0u;
                    if (q4_df2_ring_cache_get(pc->df2_ring_cache, m_sha, m_ntok,
                                              &df_ctx, &df_ep, NULL, 0u, &ring_sz) == 1 && ring_sz > 0u) {
                        uint8_t *rbuf = (uint8_t *)malloc(ring_sz);
                        if (rbuf) {
                            if (q4_df2_ring_cache_get(pc->df2_ring_cache, m_sha, m_ntok,
                                                      &df_ctx, &df_ep, rbuf, ring_sz, &ring_sz) == 1) {
                                free(cloned.aux_data);
                                cloned.aux_data   = rbuf;
                                cloned.aux_bytes  = (uint64_t)ring_sz;
                                cloned.df_ctx_len = df_ctx;
                                cloned.df_epoch   = df_ep;
                            } else {
                                free(rbuf);
                            }
                        }
                    }
                }
                *out_state = cloned;
                if (out_matched_len) *out_matched_len = m_ntok;
                if (out_anchor_kind) *out_anchor_kind = m_kind;
                if (out_from_ram)    *out_from_ram    = true;
                return 1;
            }
        }
    }

    if (match_idx == UINT32_MAX) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    const uint32_t match_len       = disk_match_len;
    const uint8_t *match_hash      = disk_match_hash;
    const bool     state_v2_mode   = pc->state_v2_mode;
    const uint32_t snap_ram_slots  = pc->ram_max_slots;
    const uint8_t  snap_moe_top_k  = pc->moe_top_k;
    const uint8_t  snap_moe_ktrain = pc->moe_k_train;
    const uint8_t  snap_moe_cal    = pc->moe_norm_cal;
    uint8_t        snap_model_fp[32];
    memcpy(snap_model_fp, pc->model_fp, 32u);

    q4_pc_hdr_t h;
    int32_t *stored_toks = NULL;
    q4_prefix_state_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    bool data_ok = false;

    if (state_v2_mode) {
        int init_fd = -1;
        bool init_odirect = false;
#if O_DIRECT != 0
        init_fd = open(match_path, O_RDONLY | O_DIRECT);
        if (init_fd >= 0) init_odirect = true;
#endif
        if (init_fd < 0) {
            init_fd = open(match_path, O_RDONLY);
            init_odirect = false;
        }
        pthread_mutex_unlock(&pc->mu);
        if (init_fd < 0) return 0;

        void *raw_stage = NULL;
        size_t align = q4_page_align_bytes();
        if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
        if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) {
            close(init_fd);
            return 0;
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            pc_od_reader_t r;
            memset(&r, 0, sizeof(r));
            r.fd  = -1;
            r.buf = (uint8_t *)raw_stage;
            r.cap = PC_V2_IO_CHUNK;
            if (attempt == 0) {
                r.fd           = init_fd;
                r.used_odirect = init_odirect;
                init_fd        = -1;
            } else {
                r.fd = open(match_path, O_RDONLY);
                r.used_odirect = false;
                if (r.fd < 0) break;
            }
            struct stat vst;
            if (fstat(r.fd, &vst) != 0 || !S_ISREG(vst.st_mode) ||
                vst.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
                close(r.fd);
                break;
            }
            bool hdr_v2 = false;
            int hrc = pc_od_read_exact(&r, &h, sizeof(h));
            if (hrc != 0) {
                bool retry_buf = r.used_odirect;
                close(r.fd);
                if (retry_buf && attempt == 0) continue;
                break;
            }
            bool hdr_ok = pc_hdr_magic_ok(&h, &hdr_v2) && hdr_v2 &&
                          h.n_tokens == match_len &&
                          pc_hdr_sizes_fit_file(&h, (uint64_t)vst.st_size, false, true) &&
                          memcmp(h.model_fp_sha256, snap_model_fp, 32) == 0 &&
                          memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                          pc_hdr_matches_moe_vals(&h, snap_moe_top_k, snap_moe_ktrain, snap_moe_cal);
            if (!hdr_ok) {
                close(r.fd);
                break;
            }
            stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
            if (!stored_toks ||
                pc_od_read_exact(&r, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0 ||
                memcmp(stored_toks, tokens, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
            tmp.kv_format       = h.kv_format;
            tmp.gdn_state_dtype = h.gdn_state_dtype;
            tmp.seq_len         = h.seq_len;
            tmp.mtp_seq_len     = h.mtp_seq_len;
            tmp.df_ctx_len      = h.df_ctx_len;
            tmp.df_epoch        = h.df_epoch;
            memcpy(tmp.ngram_window, h.ngram_window, sizeof(tmp.ngram_window));
            tmp.has_rng         = (h.has_rng != 0u);
            if (tmp.has_rng) memcpy(tmp.rng_state, h.rng_state, sizeof(tmp.rng_state));
            tmp.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
            tmp.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
            tmp.moe_norm_cal    = h.moe_norm_cal;
            tmp.kv_bytes        = h.kv_bytes;
            tmp.gdn_s_bytes     = h.gdn_s_bytes;
            tmp.gdn_conv_bytes  = h.gdn_conv_bytes;
            tmp.ple_conv_bytes  = h.ple_conv_bytes;
            tmp.aux_bytes       = h.aux_bytes;

            data_ok = true;
            if (h.kv_bytes)                { tmp.kv_data       = pc_od_alloc_and_read(&r, h.kv_bytes);       if (!tmp.kv_data) data_ok = false; }
            if (data_ok && h.gdn_s_bytes)  { tmp.gdn_s_data    = pc_od_alloc_and_read(&r, h.gdn_s_bytes);    if (!tmp.gdn_s_data) data_ok = false; }
            if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = pc_od_alloc_and_read(&r, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
            if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = pc_od_alloc_and_read(&r, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
            if (data_ok && h.aux_bytes)    { tmp.aux_data      = pc_od_alloc_and_read(&r, h.aux_bytes);      if (!tmp.aux_data) data_ok = false; }
#ifdef POSIX_FADV_DONTNEED
            if (!r.used_odirect) (void)posix_fadvise(r.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(r.fd);
            break;
        }
        free(raw_stage);
    } else {
        int fd = open(match_path, O_RDONLY);
        pthread_mutex_unlock(&pc->mu);
        if (fd < 0) {
            return 0;
        }
        /* v2.0 BS-S1: Zero-copy mmap(MAP_PRIVATE) + MADV_SEQUENTIAL visitor read for v1 .q4pc
         * when not promoting into RAM LRU (eliminates ~80-150 MiB malloc + double copy!). */
        if (visit_fn != NULL && snap_ram_slots == 0u) {
            struct stat mst;
            if (fstat(fd, &mst) == 0 && S_ISREG(mst.st_mode) &&
                mst.st_size >= (off_t)sizeof(q4_pc_hdr_t)) {
                size_t map_sz = (size_t)mst.st_size;
                void *mapped = mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
                if (mapped != MAP_FAILED) {
                    close(fd);
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, map_sz, MADV_SEQUENTIAL);
#endif
                    const uint8_t *base = (const uint8_t *)mapped;
                    memcpy(&h, base, sizeof(h));
                    bool hdr_v2 = false;
                    uint64_t tok_bytes = (uint64_t)h.n_tokens * sizeof(int32_t);
                    bool hdr_ok = pc_hdr_magic_ok(&h, &hdr_v2) && !hdr_v2 &&
                                  h.n_tokens == match_len &&
                                  pc_hdr_sizes_fit_file(&h, (uint64_t)map_sz, true, false) &&
                                  memcmp(h.model_fp_sha256, snap_model_fp, 32) == 0 &&
                                  memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                                  pc_hdr_matches_moe_vals(&h, snap_moe_top_k, snap_moe_ktrain, snap_moe_cal);
                    if (hdr_ok) {
                        const int32_t *mtoks = (const int32_t *)(base + sizeof(h));
                        if (memcmp(mtoks, tokens, (size_t)tok_bytes) == 0) {
                            q4_prefix_state_t view;
                            memset(&view, 0, sizeof(view));
                            view.kv_format       = h.kv_format;
                            view.gdn_state_dtype = h.gdn_state_dtype;
                            view.seq_len         = h.seq_len;
                            view.mtp_seq_len     = h.mtp_seq_len;
                            view.df_ctx_len      = h.df_ctx_len;
                            view.df_epoch        = h.df_epoch;
                            memcpy(view.ngram_window, h.ngram_window, sizeof(view.ngram_window));
                            view.has_rng         = (h.has_rng != 0u);
                            if (view.has_rng) memcpy(view.rng_state, h.rng_state, sizeof(view.rng_state));
                            view.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
                            view.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
                            view.moe_norm_cal    = h.moe_norm_cal;
                            uint64_t off = (uint64_t)sizeof(h) + tok_bytes;
                            if (h.kv_bytes)       { view.kv_data       = (uint8_t *)(uintptr_t)(base + off); view.kv_bytes       = h.kv_bytes;       off += h.kv_bytes; }
                            if (h.gdn_s_bytes)    { view.gdn_s_data    = (uint8_t *)(uintptr_t)(base + off); view.gdn_s_bytes    = h.gdn_s_bytes;    off += h.gdn_s_bytes; }
                            if (h.gdn_conv_bytes) { view.gdn_conv_data = (uint8_t *)(uintptr_t)(base + off); view.gdn_conv_bytes = h.gdn_conv_bytes; off += h.gdn_conv_bytes; }
                            if (h.ple_conv_bytes) { view.ple_conv_data = (uint8_t *)(uintptr_t)(base + off); view.ple_conv_bytes = h.ple_conv_bytes; off += h.ple_conv_bytes; }
                            if (h.aux_bytes)      { view.aux_data      = (uint8_t *)(uintptr_t)(base + off); view.aux_bytes      = h.aux_bytes; }
                            uint8_t got_dig[32];
                            compute_payload_digest(mtoks, h.n_tokens, &view, got_dig);
                            if (memcmp(got_dig, h.payload_sha256, 32) == 0) {
                                int vrc = visit_fn(visit_user, &view, h.n_tokens, (uint8_t)h.anchor_kind, false);
                                (void)munmap(mapped, map_sz);
                                if (vrc != 0) {
                                    return 0;
                                }
                                pthread_mutex_lock(&pc->mu);
                                uint32_t cur_idx = pc_find_disk_entry_locked(pc, match_len, match_hash);
                                if (cur_idx != UINT32_MAX) {
                                    pc->entries[cur_idx].last_used_ns = pc_next_ts_locked(pc);
                                }
                                pc->stat_hits++;
                                if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                                if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                                if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_hits++;
                                pthread_mutex_unlock(&pc->mu);
                                if (out_matched_len) *out_matched_len = h.n_tokens;
                                if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
                                if (out_from_ram)    *out_from_ram    = false;
                                return 1;
                            }
                        }
                    }
                    (void)munmap(mapped, map_sz);
                    return 0;
                }
                /* mmap failed -> fall through with already-open fd to portable read() path */
            }
        }
        struct stat bst;
        if (fstat(fd, &bst) != 0 || !S_ISREG(bst.st_mode) ||
            bst.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
            close(fd);
            return 0;
        }
        bool hdr_v2 = false;
        bool hdr_ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                      pc_hdr_magic_ok(&h, &hdr_v2) && !hdr_v2 &&
                      h.n_tokens == match_len &&
                      pc_hdr_sizes_fit_file(&h, (uint64_t)bst.st_size, false, false) &&
                      memcmp(h.model_fp_sha256, snap_model_fp, 32) == 0 &&
                      memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                      pc_hdr_matches_moe_vals(&h, snap_moe_top_k, snap_moe_ktrain, snap_moe_cal);
        if (!hdr_ok) {
            close(fd);
            return 0;
        }
        /* Byte-exact token array verification (immune to hash collisions!) */
        stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
        if (!stored_toks ||
            read_all_fd(fd, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0 ||
            memcmp(stored_toks, tokens, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
            free(stored_toks);
            close(fd);
            return 0;
        }

        tmp.kv_format       = h.kv_format;
        tmp.gdn_state_dtype = h.gdn_state_dtype;
        tmp.seq_len         = h.seq_len;
        tmp.mtp_seq_len     = h.mtp_seq_len;
        tmp.df_ctx_len      = h.df_ctx_len;
        tmp.df_epoch        = h.df_epoch;
        memcpy(tmp.ngram_window, h.ngram_window, sizeof(tmp.ngram_window));
        tmp.has_rng         = (h.has_rng != 0u);
        if (tmp.has_rng) memcpy(tmp.rng_state, h.rng_state, sizeof(tmp.rng_state));
        tmp.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
        tmp.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
        tmp.moe_norm_cal    = h.moe_norm_cal;
        tmp.kv_bytes        = h.kv_bytes;
        tmp.gdn_s_bytes     = h.gdn_s_bytes;
        tmp.gdn_conv_bytes  = h.gdn_conv_bytes;
        tmp.ple_conv_bytes  = h.ple_conv_bytes;
        tmp.aux_bytes       = h.aux_bytes;

        data_ok = true;
        if (h.kv_bytes)       { tmp.kv_data       = alloc_and_read(fd, h.kv_bytes);       if (!tmp.kv_data) data_ok = false; }
        if (data_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = alloc_and_read(fd, h.gdn_s_bytes);    if (!tmp.gdn_s_data) data_ok = false; }
        if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = alloc_and_read(fd, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
        if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = alloc_and_read(fd, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
        if (data_ok && h.aux_bytes)      { tmp.aux_data      = alloc_and_read(fd, h.aux_bytes);      if (!tmp.aux_data) data_ok = false; }
        close(fd);
    }

    if (data_ok) {
        uint8_t got_dig[32];
        compute_payload_digest(stored_toks, h.n_tokens, &tmp, got_dig);
        if (memcmp(got_dig, h.payload_sha256, 32) != 0) data_ok = false;
    }
    free(stored_toks);

    if (!data_ok) {
        q4_prefix_state_free(&tmp);
        return 0;
    }

    if (visit_fn) {
        int vrc = visit_fn(visit_user, &tmp, h.n_tokens, (uint8_t)h.anchor_kind, false);
        if (vrc != 0) {
            q4_prefix_state_free(&tmp);
            return 0;
        }
        pthread_mutex_lock(&pc->mu);
        uint64_t now_hit = pc_next_ts_locked(pc);
        uint32_t cur_idx = pc_find_disk_entry_locked(pc, match_len, match_hash);
        if (cur_idx != UINT32_MAX) {
            pc->entries[cur_idx].last_used_ns = now_hit;
        }
        if (pc->ram_max_slots > 0u && pc_hdr_matches_moe(&h, pc)) {
            /* Zero-copy move promotion into RAM LRU after visitor finishes! */
            ram_put_common_locked(pc, tokens, h.n_tokens, h.prefix_sha256,
                                  (uint8_t)h.anchor_kind, NULL, &tmp, now_hit);
        } else {
            q4_prefix_state_free(&tmp);
        }
        pc->stat_hits++;
        if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
        if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
        if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_hits++;
        pthread_mutex_unlock(&pc->mu);
        if (out_matched_len) *out_matched_len = h.n_tokens;
        if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
        if (out_from_ram)    *out_from_ram    = false;
        return 1;
    }

    pthread_mutex_lock(&pc->mu);
    uint64_t now_hit = pc_next_ts_locked(pc);
    uint32_t cur_idx = pc_find_disk_entry_locked(pc, match_len, match_hash);
    if (cur_idx != UINT32_MAX) {
        pc->entries[cur_idx].last_used_ns = now_hit;
    }
    if (pc->ram_max_slots > 0u && pc_hdr_matches_moe(&h, pc)) {
        ram_put_common_locked(pc, tokens, h.n_tokens, h.prefix_sha256,
                              (uint8_t)h.anchor_kind, &tmp, NULL, now_hit);
    }
    pc->stat_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_COARSE)    pc->stat_coarse_hits++;
    pthread_mutex_unlock(&pc->mu);

    /* #1689 D6c (nefon v0.5.1): Rehydrate warm DFlash2 KV ring from 4-slot LRU if absent on disk */
    if (pc->df2_ring_cache && (tmp.df_ctx_len == 0u || !tmp.aux_data || tmp.aux_bytes == 0ULL)) {
        size_t ring_sz = 0u;
        uint32_t df_ctx = 0u, df_ep = 0u;
        if (q4_df2_ring_cache_get(pc->df2_ring_cache, h.prefix_sha256, h.n_tokens,
                                  &df_ctx, &df_ep, NULL, 0u, &ring_sz) == 1 && ring_sz > 0u) {
            uint8_t *rbuf = (uint8_t *)malloc(ring_sz);
            if (rbuf) {
                if (q4_df2_ring_cache_get(pc->df2_ring_cache, h.prefix_sha256, h.n_tokens,
                                          &df_ctx, &df_ep, rbuf, ring_sz, &ring_sz) == 1) {
                    free(tmp.aux_data);
                    tmp.aux_data   = rbuf;
                    tmp.aux_bytes  = (uint64_t)ring_sz;
                    tmp.df_ctx_len = df_ctx;
                    tmp.df_epoch   = df_ep;
                } else {
                    free(rbuf);
                }
            }
        }
    }

    *out_state = tmp;
    if (out_matched_len) *out_matched_len = h.n_tokens;
    if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
    if (out_from_ram)    *out_from_ram    = false;
    return 1;
}

int q4_prefix_cache_load_best(q4_prefix_cache_t *pc,
                              const int32_t *tokens, uint32_t n_tokens,
                              uint32_t max_match_len,
                              q4_prefix_state_t *out_state,
                              uint32_t *out_matched_len,
                              uint8_t *out_anchor_kind) {
    return pc_load_best_impl(pc, tokens, n_tokens, max_match_len,
                             out_state, NULL, NULL,
                             out_matched_len, out_anchor_kind, NULL);
}

int q4_prefix_cache_load_best_cb(q4_prefix_cache_t *pc,
                                 const int32_t *tokens, uint32_t n_tokens,
                                 uint32_t max_match_len,
                                 q4_prefix_visit_fn visit_fn,
                                 void *visit_user,
                                 uint32_t *out_matched_len,
                                 uint8_t *out_anchor_kind,
                                 bool *out_from_ram) {
    return pc_load_best_impl(pc, tokens, n_tokens, max_match_len,
                             NULL, visit_fn, visit_user,
                             out_matched_len, out_anchor_kind, out_from_ram);
}

void q4_prefix_cache_get_stats(const q4_prefix_cache_t *pc, q4_prefix_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pc) return;
    q4_prefix_cache_t *m = (q4_prefix_cache_t *)pc;
    pthread_mutex_lock(&m->mu);
    out->entries          = pc->n_entries;
    out->max_entries      = pc->max_entries;
    out->total_disk_bytes = pc->total_disk_bytes;
    out->lookups          = pc->stat_lookups;
    out->hits             = pc->stat_hits;
    out->pre_think_hits   = pc->stat_pre_think_hits;
    out->saves            = pc->stat_saves;
    out->pre_think_saves  = pc->stat_pre_think_saves;
    out->ram_entries      = pc->n_ram_entries;
    out->ram_max_slots    = pc->ram_max_slots;
    out->ram_bytes        = pc->total_ram_bytes;
    out->ram_hits         = pc->stat_ram_hits;
    out->ram_evictions    = pc->stat_ram_evictions;
    out->system_saves     = pc->stat_system_saves;
    out->system_hits      = pc->stat_system_hits;
    out->max_disk_bytes          = pc->max_disk_bytes;
    out->disk_evictions          = pc->stat_disk_evictions;
    out->state_v2_mode           = pc->state_v2_mode;
    out->ram_only_mode           = pc->ram_only_mode;
    out->gdn_q8_mode             = (uint32_t)pc->gdn_q8_mode;
    out->gdn_q8_compactions      = pc->stat_gdn_q8_compactions;
    out->gdn_q8_bytes_saved      = pc->stat_gdn_q8_bytes_saved;
    out->coarse_saves            = pc->stat_coarse_saves;
    out->coarse_hits             = pc->stat_coarse_hits;
    out->coarse_stride           = pc->coarse_stride;
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].state.gdn_state_dtype == Q4_GDN_STATE_DTYPE_Q8_0) {
            out->ram_gdn_q8_entries++;
            out->ram_gdn_q8_saved_bytes += pc->ram[i].gdn_q8_saved_bytes;
        }
    }
    pthread_mutex_unlock(&m->mu);
}

/* ============================================================================
 * #1047 Phase A: Standalone .q4state v2 Atomic Spill & Verified Restore
 * Reuses q4_pc_hdr_t (Q4_MAGIC_STATE_V2, 4096 B), 1 MiB O_DIRECT chunking,
 * and FIPS 180-4 SHA-256 verification without requiring a prefix cache dir.
 * ============================================================================ */
int q4_state_file_write_atomic_ex(const char *path,
                                  const uint8_t model_fp_sha256[32],
                                  const int32_t *tokens, uint32_t n_tokens,
                                  const q4_prefix_state_t *st,
                                  uint64_t *out_file_bytes) {
    if (out_file_bytes) *out_file_bytes = 0ULL;
    if (!path || !path[0] || !model_fp_sha256 || !st) return -1;
    if (n_tokens > 0u && !tokens) return -1;
    if ((st->kv_bytes       && !st->kv_data) ||
        (st->gdn_s_bytes    && !st->gdn_s_data) ||
        (st->gdn_conv_bytes && !st->gdn_conv_data) ||
        (st->ple_conv_bytes && !st->ple_conv_data) ||
        (st->aux_bytes      && !st->aux_data)) {
        return -1;
    }

    /* Ensure parent directory exists if path contains a directory prefix. */
    const char *slash = strrchr(path, '/');
    if (slash && slash > path) {
        size_t dlen = (size_t)(slash - path);
        if (dlen < 512u) {
            char dirbuf[512];
            memcpy(dirbuf, path, dlen);
            dirbuf[dlen] = '\0';
            if (ensure_dir_recursive(dirbuf) != 0) return -1;
        }
    }

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = Q4_MAGIC_STATE_V2;
    h.version         = Q4_STATE_V2_VER;
    h.header_bytes    = (uint32_t)sizeof(q4_pc_hdr_t);
    h.anchor_kind     = (uint32_t)Q4_PC_ANCHOR_EXACT;
    h.n_tokens        = n_tokens;
    h.kv_format       = st->kv_format;
    h.gdn_state_dtype = st->gdn_state_dtype;
    h.seq_len         = st->seq_len;
    h.mtp_seq_len     = st->mtp_seq_len;
    h.df_ctx_len      = st->df_ctx_len;
    h.df_epoch        = st->df_epoch;
    memcpy(h.ngram_window, st->ngram_window, sizeof(h.ngram_window));
    h.has_rng         = st->has_rng ? 1u : 0u;
    if (st->has_rng) memcpy(h.rng_state, st->rng_state, sizeof(h.rng_state));
    h.moe_top_k       = st->moe_top_k ? st->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    h.moe_k_train     = st->moe_k_train ? st->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    h.moe_norm_cal    = st->moe_norm_cal;
    h.kv_bytes        = st->kv_bytes;
    h.gdn_s_bytes     = st->gdn_s_bytes;
    h.gdn_conv_bytes  = st->gdn_conv_bytes;
    h.ple_conv_bytes  = st->ple_conv_bytes;
    h.aux_bytes       = st->aux_bytes;
    memcpy(h.model_fp_sha256, model_fp_sha256, 32u);

    const uint8_t empty = 0u;
    q4_sha256((tokens && n_tokens > 0u) ? (const void *)tokens : &empty,
              (size_t)n_tokens * sizeof(int32_t), h.prefix_sha256);
    compute_payload_digest(tokens, n_tokens, st, h.payload_sha256);

    static _Atomic uint64_t g_state_tmp_seq = 0ULL;
    const uint64_t tseq = atomic_fetch_add_explicit(&g_state_tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
    const size_t path_len = strlen(path);
    const size_t tmp_cap  = path_len + 80u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) return -1;
    int tn = snprintf(tmp_path, tmp_cap, "%s.tmp.%ld.%llu.%llu",
                      path, (long)getpid(), (unsigned long long)q4_now_ns(),
                      (unsigned long long)tseq);
    if (tn <= 0 || (size_t)tn >= tmp_cap) {
        free(tmp_path);
        return -1;
    }

    uint64_t fbytes = 0ULL;
    if (pc_write_v2_odirect(tmp_path, &h, tokens, n_tokens, st, &fbytes) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    if (out_file_bytes) *out_file_bytes = fbytes;
    return 0;
}

int q4_state_file_write_atomic(const char *path,
                               const uint8_t model_fp_sha256[32],
                               const int32_t *tokens, uint32_t n_tokens,
                               const q4_prefix_state_t *st) {
    return q4_state_file_write_atomic_ex(path, model_fp_sha256, tokens, n_tokens, st, NULL);
}

int q4_state_file_read_verified(const char *path,
                                const uint8_t model_fp_sha256[32],
                                q4_prefix_state_t *out_st,
                                int32_t **out_tokens,
                                uint32_t *out_n_tokens) {
    if (out_st)       memset(out_st, 0, sizeof(*out_st));
    if (out_tokens)   *out_tokens   = NULL;
    if (out_n_tokens) *out_n_tokens = 0u;
    if (!path || !path[0] || !out_st) return -1;

    void *raw_stage = NULL;
    size_t align = q4_page_align_bytes();
    if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
    if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) return -1;

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    int32_t *stored_toks = NULL;
    q4_prefix_state_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    bool data_ok = false;

    for (int attempt = 0; attempt < 2; attempt++) {
        pc_od_reader_t r;
        memset(&r, 0, sizeof(r));
        r.fd  = -1;
        r.buf = (uint8_t *)raw_stage;
        r.cap = PC_V2_IO_CHUNK;
#if O_DIRECT != 0
        if (attempt == 0) {
            r.fd = open(path, O_RDONLY | O_DIRECT);
            if (r.fd >= 0) r.used_odirect = true;
        }
#endif
        if (r.fd < 0) {
            r.fd = open(path, O_RDONLY);
            r.used_odirect = false;
            if (r.fd < 0) break;
        }

        struct stat st_stat;
        if (fstat(r.fd, &st_stat) != 0 || st_stat.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
            close(r.fd);
            break;
        }
        const uint64_t fsize = (uint64_t)st_stat.st_size;

        int hrc = pc_od_read_exact(&r, &h, sizeof(h));
        if (hrc != 0) {
            bool retry_buf = r.used_odirect;
            close(r.fd);
            if (retry_buf && attempt == 0) continue;
            break;
        }

        bool is_v2 = false;
        bool hdr_ok = pc_hdr_magic_ok(&h, &is_v2) && is_v2;
        if (hdr_ok && model_fp_sha256) {
            if (memcmp(h.model_fp_sha256, model_fp_sha256, 32u) != 0) hdr_ok = false;
        }
        if (hdr_ok && h.n_tokens > 2097152u) hdr_ok = false;

        /* Overflow-safe bounds check against actual file size BEFORE allocating! */
        if (hdr_ok) {
            const uint64_t tok_b = (uint64_t)h.n_tokens * sizeof(int32_t);
            const uint64_t s[6]  = {
                tok_b, h.kv_bytes, h.gdn_s_bytes,
                h.gdn_conv_bytes, h.ple_conv_bytes, h.aux_bytes
            };
            uint64_t need = (uint64_t)sizeof(q4_pc_hdr_t);
            for (int i = 0; i < 6; i++) {
                if (s[i] > fsize || need > fsize - s[i]) { hdr_ok = false; break; }
                need += s[i];
            }
        }
        if (!hdr_ok) {
            close(r.fd);
            break;
        }

        if (h.n_tokens > 0u) {
            stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
            if (!stored_toks ||
                pc_od_read_exact(&r, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
        }

        /* Verify token-prefix digest before allocating large state payload buffers */
        {
            uint8_t got_pre[32];
            const uint8_t empty = 0u;
            q4_sha256((stored_toks && h.n_tokens > 0u) ? (const void *)stored_toks : &empty,
                      (size_t)h.n_tokens * sizeof(int32_t), got_pre);
            if (memcmp(got_pre, h.prefix_sha256, 32u) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
        }

        tmp.kv_format       = h.kv_format;
        tmp.gdn_state_dtype = h.gdn_state_dtype;
        tmp.seq_len         = h.seq_len;
        tmp.mtp_seq_len     = h.mtp_seq_len;
        tmp.df_ctx_len      = h.df_ctx_len;
        tmp.df_epoch        = h.df_epoch;
        memcpy(tmp.ngram_window, h.ngram_window, sizeof(tmp.ngram_window));
        tmp.has_rng         = (h.has_rng != 0u);
        if (tmp.has_rng) memcpy(tmp.rng_state, h.rng_state, sizeof(tmp.rng_state));
        tmp.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
        tmp.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
        tmp.moe_norm_cal    = h.moe_norm_cal;
        tmp.kv_bytes        = h.kv_bytes;
        tmp.gdn_s_bytes     = h.gdn_s_bytes;
        tmp.gdn_conv_bytes  = h.gdn_conv_bytes;
        tmp.ple_conv_bytes  = h.ple_conv_bytes;
        tmp.aux_bytes       = h.aux_bytes;

        data_ok = true;
        if (h.kv_bytes)                  { tmp.kv_data       = pc_od_alloc_and_read(&r, h.kv_bytes);       if (!tmp.kv_data)       data_ok = false; }
        if (data_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = pc_od_alloc_and_read(&r, h.gdn_s_bytes);    if (!tmp.gdn_s_data)    data_ok = false; }
        if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = pc_od_alloc_and_read(&r, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
        if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = pc_od_alloc_and_read(&r, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
        if (data_ok && h.aux_bytes)      { tmp.aux_data      = pc_od_alloc_and_read(&r, h.aux_bytes);      if (!tmp.aux_data)      data_ok = false; }
#ifdef POSIX_FADV_DONTNEED
        if (!r.used_odirect) (void)posix_fadvise(r.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(r.fd);
        break;
    }
    free(raw_stage);

    if (data_ok) {
        uint8_t got_dig[32];
        compute_payload_digest(stored_toks, h.n_tokens, &tmp, got_dig);
        if (memcmp(got_dig, h.payload_sha256, 32u) != 0) data_ok = false;
    }

    if (!data_ok) {
        free(stored_toks);
        q4_prefix_state_free(&tmp);
        return -1;
    }

    *out_st = tmp;
    if (out_tokens) {
        *out_tokens = stored_toks;
    } else {
        free(stored_toks);
    }
    if (out_n_tokens) *out_n_tokens = h.n_tokens;
    return 0;
}

/* ============================================================================
 * v2.1 W4B-3 (#1381): Unified Radix .q4pc Prefix Tree + Append-Only LSC
 * ============================================================================ */

#define RPC_QSA_LAYERS   10u
#define RPC_HASH_BUCKETS 1024u

typedef struct rpc_qsa_page {
    uint8_t               page_sha[32]; /* Prefix-chained SHA-256(prev_sha || toks[64] || fmt) */
    int32_t               toks[Q4_RADIX_PAGE_TOKS];
    uint32_t              kv_format;
    uint64_t              data_bytes;   /* 10 * 64 * (kb + vb + sb), or 0 for custom raw KV */
    uint8_t              *data;
    uint32_t              refcount;
    uint32_t              ro_pin_count; /* #1630 EG-A8: active cross-slot read-only borrows */
    struct rpc_qsa_page  *hash_next;
} rpc_qsa_page_t;

typedef struct rpc_ckpt {
    uint8_t  anchor_kind;
    uint32_t kv_format;
    uint32_t gdn_state_dtype;
    uint32_t seq_len;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    int32_t  ngram_window[3];
    bool     has_rng;
    uint64_t rng_state[4];
    uint8_t  moe_top_k;
    uint8_t  moe_k_train;
    uint8_t  moe_norm_cal;
    bool     kv_tail_is_raw; /* true if state->kv_bytes did not match standard 10-layer QSA layout */
    uint8_t *kv_tail_data;   /* Sub-64 remainder across 10 layers + MTP KV (or full raw KV) */
    uint64_t kv_tail_bytes;
    uint8_t *gdn_s_data;
    uint64_t gdn_s_bytes;
    uint8_t *gdn_conv_data;
    uint64_t gdn_conv_bytes;
    uint8_t *ple_conv_data;
    uint64_t ple_conv_bytes;
    uint8_t *aux_data;
    uint64_t aux_bytes;
    uint64_t recurrent_bytes;
    uint64_t last_used_ns;
} rpc_ckpt_t;

typedef struct rpc_node {
    struct rpc_node  *parent;
    struct rpc_node **children;
    uint32_t          n_children;
    uint32_t          cap_children;
    rpc_qsa_page_t   *page;          /* Non-NULL for full 64-tok edge; NULL for root or sub-64 tail */
    uint8_t           chain_sha[32]; /* 0 at root; page->page_sha on page nodes */
    int32_t          *tail_toks;     /* Non-NULL only for sub-64 remainder leaf */
    uint32_t          tail_len;      /* 1..63 for tail leaf, 0 otherwise */
    uint32_t          depth_toks;    /* Total tokens from root to this node */
    bool              has_ckpt;
    rpc_ckpt_t        ckpt;
} rpc_node_t;

struct q4_radix_pc {
    uint8_t           model_fp[32];
    uint64_t          max_ram_bytes;
    rpc_node_t       *root;
    rpc_qsa_page_t   *page_buckets[RPC_HASH_BUCKETS];
    uint32_t          unique_qsa_pages;
    uint32_t          total_page_refs;
    uint32_t          checkpoints;
    uint32_t          nodes;
    uint64_t          qsa_pages_bytes;
    uint64_t          recurrent_bytes;
    uint64_t          dedup_saved_bytes;
    uint64_t          lookups;
    uint64_t          hits;
    uint64_t          evictions;
    uint32_t          active_ro_views;
    uint64_t          ro_shares;
    uint64_t          last_ts_ns;
    pthread_mutex_t   mu;
};

static inline uint64_t rpc_next_ts_locked(q4_radix_pc_t *rpc) {
    uint64_t ts = q4_now_ns();
    if (ts <= rpc->last_ts_ns) ts = rpc->last_ts_ns + 1ULL;
    rpc->last_ts_ns = ts;
    return ts;
}

static inline uint32_t rpc_sha_bucket(const uint8_t sha[32]) {
    uint32_t h = 0u;
    memcpy(&h, sha, sizeof(h));
    return h & (RPC_HASH_BUCKETS - 1u);
}

static void rpc_kv_bpt(uint32_t kv_fmt, uint64_t *out_kb, uint64_t *out_vb, uint64_t *out_sb) {
    if (kv_fmt == Q4_KV_FMT_K8V4_G64) {
        *out_kb = 512u; *out_vb = 256u; *out_sb = 32u;
    } else if (kv_fmt == Q4_KV_FMT_INT8_SYM) {
        *out_kb = 512u; *out_vb = 512u; *out_sb = 32u;
    } else {
        *out_kb = 1024u; *out_vb = 1024u; *out_sb = 0u;
    }
}

static void rpc_compute_page_sha(const uint8_t prev_sha[32],
                                 const int32_t toks[Q4_RADIX_PAGE_TOKS],
                                 uint32_t kv_fmt,
                                 uint32_t is_std,
                                 uint8_t out_sha[32]) {
    uint8_t buf[32 + Q4_RADIX_PAGE_TOKS * sizeof(int32_t) + 8];
    memcpy(buf, prev_sha, 32u);
    memcpy(buf + 32u, toks, Q4_RADIX_PAGE_TOKS * sizeof(int32_t));
    memcpy(buf + 32u + Q4_RADIX_PAGE_TOKS * sizeof(int32_t), &kv_fmt, 4u);
    memcpy(buf + 36u + Q4_RADIX_PAGE_TOKS * sizeof(int32_t), &is_std, 4u);
    q4_sha256(buf, sizeof(buf), out_sha);
}

static void rpc_ckpt_free(rpc_ckpt_t *ck) {
    if (!ck) return;
    free(ck->kv_tail_data);
    free(ck->gdn_s_data);
    free(ck->gdn_conv_data);
    free(ck->ple_conv_data);
    free(ck->aux_data);
    memset(ck, 0, sizeof(*ck));
}

static uint8_t *rpc_clone_bytes(const uint8_t *src, uint64_t n) {
    if (!src || n == 0ULL) return NULL;
    uint8_t *p = (uint8_t *)malloc((size_t)n);
    if (p) memcpy(p, src, (size_t)n);
    return p;
}

static rpc_qsa_page_t *rpc_page_find_locked(const q4_radix_pc_t *rpc,
                                            const uint8_t page_sha[32],
                                            const int32_t toks[Q4_RADIX_PAGE_TOKS],
                                            uint32_t kv_fmt) {
    const uint32_t b = rpc_sha_bucket(page_sha);
    for (rpc_qsa_page_t *p = rpc->page_buckets[b]; p != NULL; p = p->hash_next) {
        if (p->kv_format == kv_fmt &&
            memcmp(p->page_sha, page_sha, 32u) == 0 &&
            memcmp(p->toks, toks, Q4_RADIX_PAGE_TOKS * sizeof(int32_t)) == 0) {
            return p;
        }
    }
    return NULL;
}

static rpc_qsa_page_t *rpc_page_acquire_locked(q4_radix_pc_t *rpc,
                                               const uint8_t prev_sha[32],
                                               const int32_t toks[Q4_RADIX_PAGE_TOKS],
                                               uint32_t kv_fmt,
                                               bool is_std,
                                               const uint8_t *src_kv,
                                               uint32_t src_seq_len,
                                               uint32_t page_idx,
                                               bool count_dedup) {
    uint8_t sha[32];
    rpc_compute_page_sha(prev_sha, toks, kv_fmt, is_std ? 1u : 0u, sha);
    rpc_qsa_page_t *pg = rpc_page_find_locked(rpc, sha, toks, kv_fmt);
    if (pg) {
        pg->refcount++;
        rpc->total_page_refs++;
        if (count_dedup) rpc->dedup_saved_bytes += pg->data_bytes;
        return pg;
    }

    pg = (rpc_qsa_page_t *)calloc(1, sizeof(*pg));
    if (!pg) return NULL;
    memcpy(pg->page_sha, sha, 32u);
    memcpy(pg->toks, toks, Q4_RADIX_PAGE_TOKS * sizeof(int32_t));
    pg->kv_format = kv_fmt;

    if (is_std && src_kv) {
        uint64_t kb = 0u, vb = 0u, sb = 0u;
        rpc_kv_bpt(kv_fmt, &kb, &vb, &sb);
        const uint64_t bpt = kb + vb + sb;
        const uint64_t pbytes = (uint64_t)RPC_QSA_LAYERS * (uint64_t)Q4_RADIX_PAGE_TOKS * bpt;
        pg->data = (uint8_t *)malloc((size_t)pbytes);
        if (!pg->data) {
            free(pg);
            return NULL;
        }
        pg->data_bytes = pbytes;
        const uint64_t tok_off = (uint64_t)page_idx * (uint64_t)Q4_RADIX_PAGE_TOKS;
        const uint64_t l_stride = (uint64_t)src_seq_len * bpt;
        uint8_t *dst = pg->data;
        for (uint32_t l = 0u; l < RPC_QSA_LAYERS; l++) {
            const uint8_t *l_base = src_kv + (uint64_t)l * l_stride;
            const uint64_t k_len = (uint64_t)Q4_RADIX_PAGE_TOKS * kb;
            const uint64_t v_len = (uint64_t)Q4_RADIX_PAGE_TOKS * vb;
            const uint64_t s_len = (uint64_t)Q4_RADIX_PAGE_TOKS * sb;
            memcpy(dst, l_base + tok_off * kb, (size_t)k_len);
            dst += k_len;
            memcpy(dst, l_base + (uint64_t)src_seq_len * kb + tok_off * vb, (size_t)v_len);
            dst += v_len;
            if (sb > 0u) {
                memcpy(dst,
                       l_base + (uint64_t)src_seq_len * (kb + vb) + tok_off * sb,
                       (size_t)s_len);
                dst += s_len;
            }
        }
    }

    pg->refcount = 1u;
    const uint32_t b = rpc_sha_bucket(sha);
    pg->hash_next = rpc->page_buckets[b];
    rpc->page_buckets[b] = pg;
    rpc->unique_qsa_pages++;
    rpc->total_page_refs++;
    rpc->qsa_pages_bytes += pg->data_bytes;
    return pg;
}

static void rpc_page_release_locked(q4_radix_pc_t *rpc, rpc_qsa_page_t *pg) {
    if (!rpc || !pg) return;
    if (rpc->total_page_refs > 0u) rpc->total_page_refs--;
    if (pg->refcount > 1u) {
        pg->refcount--;
        return;
    }
    const uint32_t b = rpc_sha_bucket(pg->page_sha);
    rpc_qsa_page_t **pp = &rpc->page_buckets[b];
    while (*pp) {
        if (*pp == pg) {
            *pp = pg->hash_next;
            break;
        }
        pp = &(*pp)->hash_next;
    }
    if (rpc->unique_qsa_pages > 0u) rpc->unique_qsa_pages--;
    if (rpc->qsa_pages_bytes >= pg->data_bytes) rpc->qsa_pages_bytes -= pg->data_bytes;
    else rpc->qsa_pages_bytes = 0ULL;
    free(pg->data);
    free(pg);
}

static rpc_node_t *rpc_node_alloc(q4_radix_pc_t *rpc, rpc_node_t *parent, uint32_t depth_toks) {
    rpc_node_t *n = (rpc_node_t *)calloc(1, sizeof(*n));
    if (!n) return NULL;
    n->parent = parent;
    n->depth_toks = depth_toks;
    rpc->nodes++;
    return n;
}

static bool rpc_node_add_child(rpc_node_t *parent, rpc_node_t *child) {
    if (parent->n_children >= parent->cap_children) {
        uint32_t nc = parent->cap_children ? (parent->cap_children * 2u) : 4u;
        rpc_node_t **arr = (rpc_node_t **)realloc(parent->children, (size_t)nc * sizeof(*arr));
        if (!arr) return false;
        parent->children = arr;
        parent->cap_children = nc;
    }
    parent->children[parent->n_children++] = child;
    return true;
}

static void rpc_node_remove_child(rpc_node_t *parent, rpc_node_t *child) {
    if (!parent) return;
    for (uint32_t i = 0u; i < parent->n_children; i++) {
        if (parent->children[i] == child) {
            parent->children[i] = parent->children[parent->n_children - 1u];
            parent->n_children--;
            return;
        }
    }
}

/* Release checkpoint on node, decrementing 1 page ref per ancestor page, and prune empty branches. */
static void rpc_drop_ckpt_and_prune_locked(q4_radix_pc_t *rpc, rpc_node_t *node) {
    if (!rpc || !node || !node->has_ckpt) return;
    if (rpc->recurrent_bytes >= node->ckpt.recurrent_bytes) {
        rpc->recurrent_bytes -= node->ckpt.recurrent_bytes;
    } else {
        rpc->recurrent_bytes = 0ULL;
    }
    rpc_ckpt_free(&node->ckpt);
    node->has_ckpt = false;
    if (rpc->checkpoints > 0u) rpc->checkpoints--;

    /* Collect ancestor pages before pruning nodes */
    rpc_node_t *cur = node;
    while (cur && cur != rpc->root) {
        rpc_node_t *par = cur->parent;
        if (cur->page) {
            rpc_qsa_page_t *pg = cur->page;
            bool will_free = (pg->refcount <= 1u);
            rpc_page_release_locked(rpc, pg);
            if (will_free) cur->page = NULL;
        }
        if (!cur->has_ckpt && cur->n_children == 0u) {
            rpc_node_remove_child(par, cur);
            free(cur->children);
            free(cur->tail_toks);
            free(cur);
            if (rpc->nodes > 0u) rpc->nodes--;
        }
        cur = par;
    }
}

/* #1630 EG-A8 (ik_llama#3215): LCP & shared-prefix-utility-aware bounded-RAM eviction.
 * Strongly prefers evicting unpinned leaf checkpoints with smallest shared-prefix utility
 * (reclaiming unique leaf pages first!) before touching high-fanout shared ancestor pages. */
typedef struct rpc_evict_cand {
    rpc_node_t *node;
    uint32_t    descendant_ckpts;  /* 0 = leaf checkpoint; >0 = shared interior ancestor */
    uint32_t    ro_pinned;         /* 1 if any ancestor page is pinned by active RO view */
    uint32_t    is_system;         /* 1 if Q4_PC_ANCHOR_SYSTEM */
    uint32_t    shared_lcp_pages;  /* ancestor pages with refcount >= 2 */
    uint32_t    shared_fanout;     /* sum(refcount - 1) across ancestor pages */
    uint64_t    last_used_ns;
} rpc_evict_cand_t;

static bool rpc_evict_cand_better(const rpc_evict_cand_t *cand, const rpc_evict_cand_t *best) {
    if (!best->node) return true;
    /* 1. Evict leaves (descendant_ckpts==0) before interior ancestors; lower fanout first */
    const bool c_leaf = (cand->descendant_ckpts == 0u);
    const bool b_leaf = (best->descendant_ckpts == 0u);
    if (c_leaf != b_leaf) return c_leaf;
    if (cand->descendant_ckpts != best->descendant_ckpts) {
        return cand->descendant_ckpts < best->descendant_ckpts;
    }
    /* 2. Prefer unpinned checkpoints over actively RO-shared checkpoints */
    if (cand->ro_pinned != best->ro_pinned) return cand->ro_pinned < best->ro_pinned;
    /* 3. Protect SYSTEM anchors when non-SYSTEM alternatives exist in same tier */
    if (cand->is_system != best->is_system) return cand->is_system < best->is_system;
    /* 4. Smallest shared LCP utility (evict isolated zero-shared leaves before shared branches!) */
    if (cand->shared_lcp_pages != best->shared_lcp_pages) {
        return cand->shared_lcp_pages < best->shared_lcp_pages;
    }
    if (cand->shared_fanout != best->shared_fanout) {
        return cand->shared_fanout < best->shared_fanout;
    }
    /* 5. Strict LRU tie-breaker */
    return cand->last_used_ns < best->last_used_ns;
}

static uint32_t rpc_find_lcp_victim_rec(const q4_radix_pc_t *rpc,
                                        rpc_node_t *n,
                                        const rpc_node_t *skip,
                                        rpc_evict_cand_t *best) {
    if (!n) return 0u;
    uint32_t desc_ckpts = 0u;
    for (uint32_t i = 0u; i < n->n_children; i++) {
        desc_ckpts += rpc_find_lcp_victim_rec(rpc, n->children[i], skip, best);
    }
    if (n->has_ckpt && n != skip) {
        rpc_evict_cand_t cand;
        memset(&cand, 0, sizeof(cand));
        cand.node             = n;
        cand.descendant_ckpts = desc_ckpts;
        cand.is_system        = (n->ckpt.anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) ? 1u : 0u;
        cand.last_used_ns     = n->ckpt.last_used_ns;
        for (const rpc_node_t *w = n; w && w != rpc->root; w = w->parent) {
            if (w->page) {
                if (w->page->ro_pin_count > 0u) cand.ro_pinned = 1u;
                if (w->page->refcount >= 2u) {
                    cand.shared_lcp_pages++;
                    cand.shared_fanout += (w->page->refcount - 1u);
                }
            }
        }
        if (rpc_evict_cand_better(&cand, best)) {
            *best = cand;
        }
    }
    return desc_ckpts + (n->has_ckpt ? 1u : 0u);
}

static void rpc_evict_to_budget_locked(q4_radix_pc_t *rpc, const rpc_node_t *keep_node) {
    if (!rpc || rpc->max_ram_bytes == 0ULL) return;
    while ((rpc->qsa_pages_bytes + rpc->recurrent_bytes) > rpc->max_ram_bytes) {
        rpc_evict_cand_t best;
        memset(&best, 0, sizeof(best));
        (void)rpc_find_lcp_victim_rec(rpc, rpc->root, keep_node, &best);
        if (!best.node) break;
        rpc_drop_ckpt_and_prune_locked(rpc, best.node);
        rpc->evictions++;
    }
}

static void rpc_destroy_tree_rec(q4_radix_pc_t *rpc, rpc_node_t *n) {
    if (!n) return;
    for (uint32_t i = 0u; i < n->n_children; i++) {
        rpc_destroy_tree_rec(rpc, n->children[i]);
    }
    if (n->has_ckpt) rpc_ckpt_free(&n->ckpt);
    free(n->children);
    free(n->tail_toks);
    free(n);
    (void)rpc;
}

q4_radix_pc_t *q4_radix_pc_create(const uint8_t model_fp_sha256[32], uint64_t max_ram_bytes) {
    q4_radix_pc_t *rpc = (q4_radix_pc_t *)calloc(1, sizeof(*rpc));
    if (!rpc) return NULL;
    if (model_fp_sha256) memcpy(rpc->model_fp, model_fp_sha256, 32u);
    rpc->max_ram_bytes = max_ram_bytes;
    pthread_mutex_init(&rpc->mu, NULL);
    rpc->root = rpc_node_alloc(rpc, NULL, 0u);
    if (!rpc->root) {
        pthread_mutex_destroy(&rpc->mu);
        free(rpc);
        return NULL;
    }
    return rpc;
}

void q4_radix_pc_destroy(q4_radix_pc_t *rpc) {
    if (!rpc) return;
    rpc_destroy_tree_rec(rpc, rpc->root);
    for (uint32_t b = 0u; b < RPC_HASH_BUCKETS; b++) {
        rpc_qsa_page_t *p = rpc->page_buckets[b];
        while (p) {
            rpc_qsa_page_t *nx = p->hash_next;
            free(p->data);
            free(p);
            p = nx;
        }
    }
    pthread_mutex_destroy(&rpc->mu);
    free(rpc);
}

int q4_radix_pc_insert(q4_radix_pc_t *rpc,
                       const int32_t *tokens, uint32_t n_tokens,
                       uint8_t anchor_kind,
                       const q4_prefix_state_t *state) {
    if (!rpc || !tokens || n_tokens == 0u || !state) return -1;

    uint64_t kb = 0u, vb = 0u, sb = 0u;
    rpc_kv_bpt(state->kv_format, &kb, &vb, &sb);
    const uint64_t bpt = kb + vb + sb;
    const uint32_t seq_len = state->seq_len ? state->seq_len : n_tokens;
    const uint64_t expected_main_kv = (uint64_t)RPC_QSA_LAYERS * (uint64_t)seq_len * bpt;
    const uint64_t expected_mtp_kv  = (uint64_t)state->mtp_seq_len * bpt;
    const bool is_std_kv = (state->kv_data != NULL &&
                            seq_len == n_tokens &&
                            state->kv_bytes == expected_main_kv + expected_mtp_kv);

    const uint32_t n_full_pages = n_tokens / Q4_RADIX_PAGE_TOKS;
    const uint32_t rem_toks     = n_tokens % Q4_RADIX_PAGE_TOKS;

    /* Prepare checkpoint buffers outside lock for OOM safety */
    rpc_ckpt_t ck;
    memset(&ck, 0, sizeof(ck));
    ck.anchor_kind     = anchor_kind;
    ck.kv_format       = state->kv_format;
    ck.gdn_state_dtype = state->gdn_state_dtype;
    ck.seq_len         = state->seq_len;
    ck.mtp_seq_len     = state->mtp_seq_len;
    ck.df_ctx_len      = state->df_ctx_len;
    ck.df_epoch        = state->df_epoch;
    memcpy(ck.ngram_window, state->ngram_window, sizeof(ck.ngram_window));
    ck.has_rng         = state->has_rng;
    if (ck.has_rng) memcpy(ck.rng_state, state->rng_state, sizeof(ck.rng_state));
    ck.moe_top_k       = state->moe_top_k ? state->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    ck.moe_k_train     = state->moe_k_train ? state->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    ck.moe_norm_cal    = state->moe_norm_cal;

    if (is_std_kv) {
        ck.kv_tail_is_raw = false;
        const uint64_t rem_bytes = (uint64_t)RPC_QSA_LAYERS * (uint64_t)rem_toks * bpt;
        const uint64_t tail_tot  = rem_bytes + expected_mtp_kv;
        if (tail_tot > 0ULL) {
            ck.kv_tail_data = (uint8_t *)malloc((size_t)tail_tot);
            if (!ck.kv_tail_data) return -1;
            ck.kv_tail_bytes = tail_tot;
            uint8_t *dst = ck.kv_tail_data;
            if (rem_toks > 0u) {
                const uint64_t tok_off  = (uint64_t)n_full_pages * (uint64_t)Q4_RADIX_PAGE_TOKS;
                const uint64_t l_stride = (uint64_t)seq_len * bpt;
                for (uint32_t l = 0u; l < RPC_QSA_LAYERS; l++) {
                    const uint8_t *l_base = state->kv_data + (uint64_t)l * l_stride;
                    memcpy(dst, l_base + tok_off * kb, (size_t)((uint64_t)rem_toks * kb));
                    dst += (uint64_t)rem_toks * kb;
                    memcpy(dst, l_base + (uint64_t)seq_len * kb + tok_off * vb,
                           (size_t)((uint64_t)rem_toks * vb));
                    dst += (uint64_t)rem_toks * vb;
                    if (sb > 0u) {
                        memcpy(dst, l_base + (uint64_t)seq_len * (kb + vb) + tok_off * sb,
                               (size_t)((uint64_t)rem_toks * sb));
                        dst += (uint64_t)rem_toks * sb;
                    }
                }
            }
            if (expected_mtp_kv > 0ULL) {
                memcpy(dst, state->kv_data + expected_main_kv, (size_t)expected_mtp_kv);
            }
        }
    } else {
        /* Non-standard or recurrent-only (kv_data == NULL, kv_bytes == 0) state:
         * ALWAYS mark kv_tail_is_raw = true so reassembly never tries to read NULL page->data! */
        ck.kv_tail_is_raw = true;
        if (state->kv_data && state->kv_bytes > 0ULL) {
            ck.kv_tail_data  = rpc_clone_bytes(state->kv_data, state->kv_bytes);
            if (!ck.kv_tail_data) return -1;
            ck.kv_tail_bytes = state->kv_bytes;
        }
    }

    if (state->gdn_s_data && state->gdn_s_bytes > 0ULL) {
        ck.gdn_s_data  = rpc_clone_bytes(state->gdn_s_data, state->gdn_s_bytes);
        ck.gdn_s_bytes = state->gdn_s_bytes;
        if (!ck.gdn_s_data) { rpc_ckpt_free(&ck); return -1; }
    }
    if (state->gdn_conv_data && state->gdn_conv_bytes > 0ULL) {
        ck.gdn_conv_data  = rpc_clone_bytes(state->gdn_conv_data, state->gdn_conv_bytes);
        ck.gdn_conv_bytes = state->gdn_conv_bytes;
        if (!ck.gdn_conv_data) { rpc_ckpt_free(&ck); return -1; }
    }
    if (state->ple_conv_data && state->ple_conv_bytes > 0ULL) {
        ck.ple_conv_data  = rpc_clone_bytes(state->ple_conv_data, state->ple_conv_bytes);
        ck.ple_conv_bytes = state->ple_conv_bytes;
        if (!ck.ple_conv_data) { rpc_ckpt_free(&ck); return -1; }
    }
    if (state->aux_data && state->aux_bytes > 0ULL) {
        ck.aux_data  = rpc_clone_bytes(state->aux_data, state->aux_bytes);
        ck.aux_bytes = state->aux_bytes;
        if (!ck.aux_data) { rpc_ckpt_free(&ck); return -1; }
    }
    ck.recurrent_bytes = ck.kv_tail_bytes + ck.gdn_s_bytes + ck.gdn_conv_bytes +
                         ck.ple_conv_bytes + ck.aux_bytes;

    pthread_mutex_lock(&rpc->mu);

    /* Walk / create full 64-tok page spine */
    rpc_node_t *cur = rpc->root;
    rpc_node_t **path_nodes = n_full_pages ? (rpc_node_t **)calloc(n_full_pages, sizeof(*path_nodes)) : NULL;
    if (n_full_pages > 0u && !path_nodes) {
        pthread_mutex_unlock(&rpc->mu);
        rpc_ckpt_free(&ck);
        return -1;
    }

    uint32_t acquired_pages = 0u;
    for (uint32_t p = 0u; p < n_full_pages; p++) {
        const int32_t *ptoks = tokens + (size_t)p * Q4_RADIX_PAGE_TOKS;
        uint8_t psha[32];
        rpc_compute_page_sha(cur->chain_sha, ptoks, state->kv_format, is_std_kv ? 1u : 0u, psha);

        rpc_node_t *child = NULL;
        for (uint32_t ci = 0u; ci < cur->n_children; ci++) {
            rpc_node_t *c = cur->children[ci];
            if (c->page && c->page->kv_format == state->kv_format &&
                memcmp(c->chain_sha, psha, 32u) == 0 &&
                memcmp(c->page->toks, ptoks, Q4_RADIX_PAGE_TOKS * sizeof(int32_t)) == 0) {
                child = c;
                break;
            }
        }

        rpc_qsa_page_t *pg = rpc_page_acquire_locked(rpc, cur->chain_sha, ptoks,
                                                     state->kv_format, is_std_kv,
                                                     state->kv_data, seq_len, p, true);
        if (!pg) goto fail_rollback;

        if (!child) {
            child = rpc_node_alloc(rpc, cur, (p + 1u) * Q4_RADIX_PAGE_TOKS);
            if (!child || !rpc_node_add_child(cur, child)) {
                if (child) { free(child); if (rpc->nodes > 0u) rpc->nodes--; }
                rpc_page_release_locked(rpc, pg);
                goto fail_rollback;
            }
            child->page = pg;
            memcpy(child->chain_sha, pg->page_sha, 32u);
        } else {
            child->page = pg;
        }
        path_nodes[acquired_pages++] = child;
        cur = child;
    }

    /* Optional sub-64 remainder tail node */
    if (rem_toks > 0u) {
        const int32_t *rtoks = tokens + (size_t)n_full_pages * Q4_RADIX_PAGE_TOKS;
        rpc_node_t *tail_child = NULL;
        for (uint32_t ci = 0u; ci < cur->n_children; ci++) {
            rpc_node_t *c = cur->children[ci];
            if (!c->page && c->tail_len == rem_toks &&
                memcmp(c->tail_toks, rtoks, (size_t)rem_toks * sizeof(int32_t)) == 0) {
                tail_child = c;
                break;
            }
        }
        if (!tail_child) {
            tail_child = rpc_node_alloc(rpc, cur, n_tokens);
            int32_t *tcopy = tail_child ? (int32_t *)malloc((size_t)rem_toks * sizeof(int32_t)) : NULL;
            if (!tail_child || !tcopy || !rpc_node_add_child(cur, tail_child)) {
                free(tcopy);
                if (tail_child) { free(tail_child); if (rpc->nodes > 0u) rpc->nodes--; }
                goto fail_rollback;
            }
            memcpy(tcopy, rtoks, (size_t)rem_toks * sizeof(int32_t));
            tail_child->tail_toks = tcopy;
            tail_child->tail_len  = rem_toks;
        }
        cur = tail_child;
    }

    /* If overwriting an existing checkpoint at the exact same node, drop old checkpoint & its refs */
    if (cur->has_ckpt) {
        if (rpc->recurrent_bytes >= cur->ckpt.recurrent_bytes) {
            rpc->recurrent_bytes -= cur->ckpt.recurrent_bytes;
        } else {
            rpc->recurrent_bytes = 0ULL;
        }
        rpc_ckpt_free(&cur->ckpt);
        cur->has_ckpt = false;
        if (rpc->checkpoints > 0u) rpc->checkpoints--;
        /* Release old checkpoint's page refs along path_nodes (undoing double refcount) */
        for (uint32_t p = 0u; p < acquired_pages; p++) {
            if (path_nodes[p]->page) {
                if (rpc->dedup_saved_bytes >= path_nodes[p]->page->data_bytes) {
                    rpc->dedup_saved_bytes -= path_nodes[p]->page->data_bytes;
                }
                rpc_page_release_locked(rpc, path_nodes[p]->page);
            }
        }
    }

    ck.last_used_ns = rpc_next_ts_locked(rpc);
    cur->ckpt       = ck;
    cur->has_ckpt   = true;
    rpc->checkpoints++;
    rpc->recurrent_bytes += ck.recurrent_bytes;

    rpc_evict_to_budget_locked(rpc, cur);

    free(path_nodes);
    pthread_mutex_unlock(&rpc->mu);
    return 0;

fail_rollback:
    for (uint32_t i = acquired_pages; i > 0u; i--) {
        rpc_node_t *pn = path_nodes[i - 1u];
        if (pn->page) {
            bool wf = (pn->page->refcount <= 1u);
            rpc_page_release_locked(rpc, pn->page);
            if (wf) pn->page = NULL;
        }
        if (!pn->has_ckpt && pn->n_children == 0u) {
            rpc_node_remove_child(pn->parent, pn);
            free(pn->children);
            free(pn->tail_toks);
            free(pn);
            if (rpc->nodes > 0u) rpc->nodes--;
        }
    }
    free(path_nodes);
    pthread_mutex_unlock(&rpc->mu);
    rpc_ckpt_free(&ck);
    return -1;
}

static bool rpc_reassemble_state_locked(const q4_radix_pc_t *rpc,
                                        const rpc_node_t *best_ckpt,
                                        q4_prefix_state_t *out_state) {
    q4_prefix_state_t out;
    memset(&out, 0, sizeof(out));
    const rpc_ckpt_t *ck = &best_ckpt->ckpt;
    out.kv_format       = ck->kv_format;
    out.gdn_state_dtype = ck->gdn_state_dtype;
    out.seq_len         = ck->seq_len;
    out.mtp_seq_len     = ck->mtp_seq_len;
    out.df_ctx_len      = ck->df_ctx_len;
    out.df_epoch        = ck->df_epoch;
    memcpy(out.ngram_window, ck->ngram_window, sizeof(out.ngram_window));
    out.has_rng         = ck->has_rng;
    if (out.has_rng) memcpy(out.rng_state, ck->rng_state, sizeof(out.rng_state));
    out.moe_top_k       = ck->moe_top_k;
    out.moe_k_train     = ck->moe_k_train;
    out.moe_norm_cal    = ck->moe_norm_cal;

    bool ok = true;
    if (ck->kv_tail_is_raw) {
        if (ck->kv_tail_data && ck->kv_tail_bytes > 0ULL) {
            out.kv_data  = rpc_clone_bytes(ck->kv_tail_data, ck->kv_tail_bytes);
            out.kv_bytes = ck->kv_tail_bytes;
            if (!out.kv_data) ok = false;
        }
    } else {
        uint64_t kb = 0u, vb = 0u, sb = 0u;
        rpc_kv_bpt(ck->kv_format, &kb, &vb, &sb);
        const uint64_t bpt = kb + vb + sb;
        const uint32_t seq_len = ck->seq_len ? ck->seq_len : best_ckpt->depth_toks;
        const uint32_t n_full  = best_ckpt->depth_toks / Q4_RADIX_PAGE_TOKS;
        const uint32_t rem_t   = best_ckpt->depth_toks % Q4_RADIX_PAGE_TOKS;
        const uint64_t main_b  = (uint64_t)RPC_QSA_LAYERS * (uint64_t)seq_len * bpt;
        const uint64_t mtp_b   = (uint64_t)ck->mtp_seq_len * bpt;
        const uint64_t tot_kv  = main_b + mtp_b;

        /* Collect ancestor page pointers from root -> best_ckpt */
        rpc_qsa_page_t **pgs = n_full ? (rpc_qsa_page_t **)calloc(n_full, sizeof(*pgs)) : NULL;
        if (n_full > 0u && !pgs) {
            ok = false;
        } else {
            const rpc_node_t *walk = best_ckpt->page ? best_ckpt : best_ckpt->parent;
            uint32_t idx = n_full;
            while (walk && walk != rpc->root && idx > 0u) {
                if (walk->page) pgs[--idx] = walk->page;
                walk = walk->parent;
            }
            if (idx != 0u) {
                ok = false;
            } else if (tot_kv > 0ULL) {
                out.kv_data = (uint8_t *)malloc((size_t)tot_kv);
                if (!out.kv_data) {
                    ok = false;
                } else {
                    out.kv_bytes = tot_kv;
                    const uint64_t l_stride = (uint64_t)seq_len * bpt;
                    for (uint32_t p = 0u; p < n_full; p++) {
                        if (!pgs[p] || !pgs[p]->data) {
                            ok = false;
                            break;
                        }
                        const uint8_t *src = pgs[p]->data;
                        const uint64_t tok_off = (uint64_t)p * (uint64_t)Q4_RADIX_PAGE_TOKS;
                        for (uint32_t l = 0u; l < RPC_QSA_LAYERS; l++) {
                            uint8_t *l_base = out.kv_data + (uint64_t)l * l_stride;
                            const uint64_t k_len = (uint64_t)Q4_RADIX_PAGE_TOKS * kb;
                            const uint64_t v_len = (uint64_t)Q4_RADIX_PAGE_TOKS * vb;
                            const uint64_t s_len = (uint64_t)Q4_RADIX_PAGE_TOKS * sb;
                            memcpy(l_base + tok_off * kb, src, (size_t)k_len);
                            src += k_len;
                            memcpy(l_base + (uint64_t)seq_len * kb + tok_off * vb, src, (size_t)v_len);
                            src += v_len;
                            if (sb > 0u) {
                                memcpy(l_base + (uint64_t)seq_len * (kb + vb) + tok_off * sb,
                                       src, (size_t)s_len);
                                src += s_len;
                            }
                        }
                    }
                    const uint8_t *tsrc = ck->kv_tail_data;
                    if (rem_t > 0u && tsrc) {
                        const uint64_t tok_off = (uint64_t)n_full * (uint64_t)Q4_RADIX_PAGE_TOKS;
                        for (uint32_t l = 0u; l < RPC_QSA_LAYERS; l++) {
                            uint8_t *l_base = out.kv_data + (uint64_t)l * l_stride;
                            memcpy(l_base + tok_off * kb, tsrc, (size_t)((uint64_t)rem_t * kb));
                            tsrc += (uint64_t)rem_t * kb;
                            memcpy(l_base + (uint64_t)seq_len * kb + tok_off * vb,
                                   tsrc, (size_t)((uint64_t)rem_t * vb));
                            tsrc += (uint64_t)rem_t * vb;
                            if (sb > 0u) {
                                memcpy(l_base + (uint64_t)seq_len * (kb + vb) + tok_off * sb,
                                       tsrc, (size_t)((uint64_t)rem_t * sb));
                                tsrc += (uint64_t)rem_t * sb;
                            }
                        }
                    }
                    if (mtp_b > 0ULL && tsrc) {
                        memcpy(out.kv_data + main_b, tsrc, (size_t)mtp_b);
                    }
                }
            }
        }
        free(pgs);
    }

    if (ok && ck->gdn_s_data && ck->gdn_s_bytes > 0ULL) {
        out.gdn_s_data  = rpc_clone_bytes(ck->gdn_s_data, ck->gdn_s_bytes);
        out.gdn_s_bytes = ck->gdn_s_bytes;
        if (!out.gdn_s_data) ok = false;
    }
    if (ok && ck->gdn_conv_data && ck->gdn_conv_bytes > 0ULL) {
        out.gdn_conv_data  = rpc_clone_bytes(ck->gdn_conv_data, ck->gdn_conv_bytes);
        out.gdn_conv_bytes = ck->gdn_conv_bytes;
        if (!out.gdn_conv_data) ok = false;
    }
    if (ok && ck->ple_conv_data && ck->ple_conv_bytes > 0ULL) {
        out.ple_conv_data  = rpc_clone_bytes(ck->ple_conv_data, ck->ple_conv_bytes);
        out.ple_conv_bytes = ck->ple_conv_bytes;
        if (!out.ple_conv_data) ok = false;
    }
    if (ok && ck->aux_data && ck->aux_bytes > 0ULL) {
        out.aux_data  = rpc_clone_bytes(ck->aux_data, ck->aux_bytes);
        out.aux_bytes = ck->aux_bytes;
        if (!out.aux_data) ok = false;
    }

    if (!ok) {
        q4_prefix_state_free(&out);
        return false;
    }
    *out_state = out;
    return true;
}

/* Explore all matching sibling page branches (distinct kv_format / is_std_kv) so
 * shallow siblings never shadow deeper checkpoints (#121). */
static void rpc_dfs_find_best_locked(rpc_node_t *cur,
                                     const int32_t *tokens,
                                     uint32_t limit,
                                     uint32_t max_full_pages,
                                     uint32_t cur_page,
                                     rpc_node_t **best_ckpt,
                                     rpc_node_t **best_deep_page,
                                     uint32_t *best_pages) {
    /* 1. Check sub-64 tail children directly under `cur` */
    if (cur->depth_toks < limit) {
        const uint32_t rem_avail = limit - cur->depth_toks;
        const int32_t *rtoks = tokens + cur->depth_toks;
        for (uint32_t ci = 0u; ci < cur->n_children; ci++) {
            rpc_node_t *c = cur->children[ci];
            if (!c->page && c->has_ckpt && c->tail_len > 0u &&
                c->tail_len <= rem_avail && c->depth_toks <= limit) {
                if (memcmp(c->tail_toks, rtoks, (size_t)c->tail_len * sizeof(int32_t)) == 0) {
                    if (!*best_ckpt || c->depth_toks > (*best_ckpt)->depth_toks) {
                        *best_ckpt = c;
                    }
                }
            }
        }
    }

    /* 2. Explore ALL full-page sibling children whose 64 tokens match `ptoks` */
    if (cur_page >= max_full_pages) return;
    const int32_t *ptoks = tokens + (size_t)cur_page * Q4_RADIX_PAGE_TOKS;
    for (uint32_t ci = 0u; ci < cur->n_children; ci++) {
        rpc_node_t *c = cur->children[ci];
        if (!c->page) continue;
        if (memcmp(c->page->toks, ptoks, Q4_RADIX_PAGE_TOKS * sizeof(int32_t)) != 0) continue;
        const uint32_t next_pages = cur_page + 1u;
        if (next_pages > *best_pages) {
            *best_pages = next_pages;
            if (best_deep_page) *best_deep_page = c;
        }
        if (c->has_ckpt && c->depth_toks <= limit) {
            if (!*best_ckpt || c->depth_toks > (*best_ckpt)->depth_toks) {
                *best_ckpt = c;
            }
        }
        rpc_dfs_find_best_locked(c, tokens, limit, max_full_pages, next_pages,
                                 best_ckpt, best_deep_page, best_pages);
    }
}

int q4_radix_pc_lookup_best(q4_radix_pc_t *rpc,
                            const int32_t *tokens, uint32_t n_tokens,
                            uint32_t max_match_len,
                            q4_prefix_state_t *out_state,
                            uint32_t *out_matched_len,
                            uint8_t *out_anchor_kind,
                            uint32_t *out_shared_pages_matched) {
    if (out_matched_len)          *out_matched_len          = 0u;
    if (out_anchor_kind)          *out_anchor_kind          = 0u;
    if (out_shared_pages_matched) *out_shared_pages_matched = 0u;
    if (!rpc || !tokens || n_tokens == 0u) return -1;

    uint32_t limit = (max_match_len > 0u && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&rpc->mu);
    rpc->lookups++;

    rpc_node_t *best_ckpt = NULL;
    uint32_t pages_matched = 0u;
    const uint32_t max_full_pages = limit / Q4_RADIX_PAGE_TOKS;
    rpc_dfs_find_best_locked(rpc->root, tokens, limit, max_full_pages, 0u,
                             &best_ckpt, NULL, &pages_matched);

    if (out_shared_pages_matched) *out_shared_pages_matched = pages_matched;
    if (!best_ckpt) {
        pthread_mutex_unlock(&rpc->mu);
        return 0;
    }

    best_ckpt->ckpt.last_used_ns = rpc_next_ts_locked(rpc);
    rpc->hits++;
    if (out_matched_len) *out_matched_len = best_ckpt->depth_toks;
    if (out_anchor_kind) *out_anchor_kind = best_ckpt->ckpt.anchor_kind;

    if (!out_state) {
        pthread_mutex_unlock(&rpc->mu);
        return 1;
    }

    q4_prefix_state_t out;
    bool ok = rpc_reassemble_state_locked(rpc, best_ckpt, &out);
    pthread_mutex_unlock(&rpc->mu);
    if (!ok) return -1;
    *out_state = out;
    return 1;
}

/* #1630 EG-A8 (llama.cpp#32358): Cross-slot read-only pinned QSA prefix view (0-copy KV!). */
int q4_radix_pc_acquire_ro_view(q4_radix_pc_t *rpc,
                                uint32_t slot_id,
                                const int32_t *tokens, uint32_t n_tokens,
                                uint32_t max_match_len,
                                q4_radix_ro_view_t *out_view) {
    if (out_view) memset(out_view, 0, sizeof(*out_view));
    if (!rpc || !tokens || n_tokens == 0u || !out_view) return -1;

    const uint32_t limit = (max_match_len > 0u && max_match_len < n_tokens) ? max_match_len : n_tokens;
    const uint32_t max_full_pages = limit / Q4_RADIX_PAGE_TOKS;

    pthread_mutex_lock(&rpc->mu);
    rpc->lookups++;

    rpc_node_t *best_ckpt = NULL;
    rpc_node_t *best_deep_page = NULL;
    uint32_t best_pages = 0u;
    rpc_dfs_find_best_locked(rpc->root, tokens, limit, max_full_pages, 0u,
                             &best_ckpt, &best_deep_page, &best_pages);

    /* Prefer the deepest matched page spine (or best_ckpt's page spine when deeper) */
    rpc_node_t *spine_leaf = best_deep_page;
    uint32_t n_pages = best_pages;
    if (best_ckpt) {
        rpc_node_t *ck_page = best_ckpt->page ? best_ckpt : best_ckpt->parent;
        uint32_t ck_pages = (ck_page && ck_page != rpc->root) ? (ck_page->depth_toks / Q4_RADIX_PAGE_TOKS) : 0u;
        if (ck_pages >= n_pages && ck_page && ck_page != rpc->root) {
            spine_leaf = ck_page;
            n_pages = ck_pages;
        }
    }

    if (n_pages == 0u && !best_ckpt) {
        pthread_mutex_unlock(&rpc->mu);
        return 0;
    }

    rpc_qsa_page_t **matched_pgs = NULL;
    if (n_pages > 0u) {
        matched_pgs = (rpc_qsa_page_t **)calloc(n_pages, sizeof(*matched_pgs));
        if (!matched_pgs) {
            pthread_mutex_unlock(&rpc->mu);
            return -1;
        }
        rpc_node_t *walk = spine_leaf;
        uint32_t idx = n_pages;
        while (walk && walk != rpc->root && idx > 0u) {
            if (walk->page) matched_pgs[--idx] = walk->page;
            walk = walk->parent;
        }
        if (idx != 0u) {
            free(matched_pgs);
            pthread_mutex_unlock(&rpc->mu);
            return -1;
        }
    }

    q4_radix_ro_page_ref_t *refs = NULL;
    if (n_pages > 0u) {
        refs = (q4_radix_ro_page_ref_t *)calloc(n_pages, sizeof(*refs));
        if (!refs) {
            free(matched_pgs);
            pthread_mutex_unlock(&rpc->mu);
            return -1;
        }
        for (uint32_t p = 0u; p < n_pages; p++) {
            rpc_qsa_page_t *pg = matched_pgs[p];
            pg->refcount++;
            pg->ro_pin_count++;
            rpc->total_page_refs++;
            refs[p].data       = pg->data;
            refs[p].data_bytes = pg->data_bytes;
            refs[p].kv_format  = pg->kv_format;
            memcpy(refs[p].page_sha, pg->page_sha, 32u);
        }
    } else {
        free(matched_pgs);
        matched_pgs = NULL;
    }

    if (best_ckpt) {
        best_ckpt->ckpt.last_used_ns = rpc_next_ts_locked(rpc);
    }
    rpc->hits++;
    rpc->active_ro_views++;
    rpc->ro_shares++;

    out_view->slot_id        = slot_id;
    out_view->matched_tokens = best_ckpt ? best_ckpt->depth_toks : 0u;
    out_view->lcp_tokens     = n_pages * Q4_RADIX_PAGE_TOKS;
    out_view->anchor_kind    = best_ckpt ? best_ckpt->ckpt.anchor_kind : 0u;
    out_view->n_pages        = n_pages;
    out_view->pages          = refs;
    out_view->_internal_pages = (void *)matched_pgs;
    out_view->_owner         = rpc;
    out_view->has_ckpt       = (best_ckpt != NULL);

    pthread_mutex_unlock(&rpc->mu);
    return 1;
}

void q4_radix_pc_release_ro_view(q4_radix_ro_view_t *view) {
    if (!view || !view->_owner) {
        if (view) memset(view, 0, sizeof(*view));
        return;
    }
    q4_radix_pc_t *rpc = view->_owner;
    rpc_qsa_page_t **pgs = (rpc_qsa_page_t **)view->_internal_pages;

    pthread_mutex_lock(&rpc->mu);
    if (pgs) {
        for (uint32_t p = 0u; p < view->n_pages; p++) {
            rpc_qsa_page_t *pg = pgs[p];
            if (pg) {
                if (pg->ro_pin_count > 0u) pg->ro_pin_count--;
                rpc_page_release_locked(rpc, pg);
            }
        }
    }
    if (rpc->active_ro_views > 0u) rpc->active_ro_views--;
    pthread_mutex_unlock(&rpc->mu);

    free(view->pages);
    free(pgs);
    memset(view, 0, sizeof(*view));
}

int q4_radix_pc_lookup_shared_ro_cb(q4_radix_pc_t *rpc,
                                    uint32_t slot_id,
                                    const int32_t *tokens, uint32_t n_tokens,
                                    uint32_t max_match_len,
                                    q4_prefix_visit_fn visit_fn,
                                    void *visit_user,
                                    uint32_t *out_matched_len,
                                    uint32_t *out_shared_pages_matched) {
    (void)slot_id;
    if (out_matched_len)          *out_matched_len          = 0u;
    if (out_shared_pages_matched) *out_shared_pages_matched = 0u;
    if (!rpc || !tokens || n_tokens == 0u || !visit_fn) return -1;

    q4_prefix_state_t st;
    memset(&st, 0, sizeof(st));
    uint32_t mlen = 0u, sp = 0u;
    uint8_t akind = 0u;
    int rc = q4_radix_pc_lookup_best(rpc, tokens, n_tokens, max_match_len, &st, &mlen, &akind, &sp);
    if (out_shared_pages_matched) *out_shared_pages_matched = sp;
    if (rc <= 0) return rc;

    int vrc = visit_fn(visit_user, &st, mlen, akind, true);
    q4_prefix_state_free(&st);
    if (vrc != 0) return 0;

    pthread_mutex_lock(&rpc->mu);
    rpc->ro_shares++;
    pthread_mutex_unlock(&rpc->mu);

    if (out_matched_len) *out_matched_len = mlen;
    return 1;
}

static void rpc_collect_above_rec(rpc_node_t *n, uint32_t keep_len,
                                  rpc_node_t ***io_list, uint32_t *io_cnt, uint32_t *io_cap) {
    if (!n) return;
    for (uint32_t i = 0u; i < n->n_children; i++) {
        rpc_collect_above_rec(n->children[i], keep_len, io_list, io_cnt, io_cap);
    }
    if (n->has_ckpt && n->depth_toks > keep_len) {
        if (*io_cnt >= *io_cap) {
            uint32_t nc = *io_cap ? (*io_cap * 2u) : 16u;
            rpc_node_t **nl = (rpc_node_t **)realloc(*io_list, (size_t)nc * sizeof(*nl));
            if (!nl) return;
            *io_list = nl;
            *io_cap  = nc;
        }
        (*io_list)[(*io_cnt)++] = n;
    }
}

uint32_t q4_radix_pc_invalidate_above_pos(q4_radix_pc_t *rpc, uint32_t keep_prefix_len) {
    if (!rpc) return 0u;
    pthread_mutex_lock(&rpc->mu);
    rpc_node_t **victims = NULL;
    uint32_t n_victims = 0u, cap = 0u;
    rpc_collect_above_rec(rpc->root, keep_prefix_len, &victims, &n_victims, &cap);
    for (uint32_t i = 0u; i < n_victims; i++) {
        rpc_drop_ckpt_and_prune_locked(rpc, victims[i]);
    }
    free(victims);
    pthread_mutex_unlock(&rpc->mu);
    return n_victims;
}

void q4_radix_pc_get_stats(const q4_radix_pc_t *rpc, q4_radix_pc_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!rpc) return;
    pthread_mutex_lock((pthread_mutex_t *)&rpc->mu);
    out->unique_qsa_pages  = rpc->unique_qsa_pages;
    out->total_page_refs   = rpc->total_page_refs;
    out->checkpoints       = rpc->checkpoints;
    out->nodes             = rpc->nodes;
    out->qsa_pages_bytes   = rpc->qsa_pages_bytes;
    out->recurrent_bytes   = rpc->recurrent_bytes;
    out->dedup_saved_bytes = rpc->dedup_saved_bytes;
    out->lookups           = rpc->lookups;
    out->hits              = rpc->hits;
    out->evictions         = rpc->evictions;
    out->active_ro_views   = rpc->active_ro_views;
    out->ro_shares         = rpc->ro_shares;
    pthread_mutex_unlock((pthread_mutex_t *)&rpc->mu);
}

/* ============================================================================
 * Append-Only CRC32-Verified Log-Structured Context (LSC) Store (W4B-3)
 * ============================================================================ */

#define LSC_REC_MAGIC 0x43524C51u /* "QLRC" */

typedef struct lsc_file_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t reserved[14];
} lsc_file_hdr_t;
_Static_assert(sizeof(lsc_file_hdr_t) == 64, "lsc_file_hdr_t must be 64 bytes");

typedef struct lsc_rec_hdr {
    uint32_t rec_magic;
    uint32_t kind;
    uint32_t epoch_id;
    uint32_t record_idx;
    uint32_t role_len;
    uint32_t text_len;
    uint32_t n_tokens;
    uint32_t reserved;
    uint32_t crc32;
} lsc_rec_hdr_t;
_Static_assert(sizeof(lsc_rec_hdr_t) == 36, "lsc_rec_hdr_t must be 36 bytes");

typedef struct lsc_mem_rec {
    uint32_t record_idx;
    uint32_t epoch_id;
    uint8_t  kind;
    char    *role;
    char    *text;
    size_t   text_len;
    int32_t *tokens;
    uint32_t n_tokens;
} lsc_mem_rec_t;

struct q4_lsc {
    char           path[640];
    int            fd;
    uint64_t       log_bytes;
    uint32_t       epoch_id;
    uint32_t       active_start_idx;
    uint32_t       ocr_pages;
    uint32_t       compactions;
    uint32_t       torn_tails_recovered;
    bool           needs_reprefill;
    lsc_mem_rec_t *recs;
    uint32_t       n_recs;
    uint32_t       cap_recs;
    pthread_mutex_t mu;
};

static uint32_t lsc_crc32_update(uint32_t crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    crc = ~crc;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1u) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return ~crc;
}

static int lsc_write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int lsc_read_exact_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0u;
    while (off < n) {
        ssize_t r = read(fd, p + off, n - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        off += (size_t)r;
    }
    return 0;
}

static void lsc_mem_rec_free(lsc_mem_rec_t *r) {
    if (!r) return;
    free(r->role);
    free(r->text);
    free(r->tokens);
    memset(r, 0, sizeof(*r));
}

static bool lsc_push_mem_rec(q4_lsc_t *lsc, const lsc_mem_rec_t *r) {
    if (lsc->n_recs >= lsc->cap_recs) {
        uint32_t nc = lsc->cap_recs ? (lsc->cap_recs * 2u) : 32u;
        lsc_mem_rec_t *nr = (lsc_mem_rec_t *)realloc(lsc->recs, (size_t)nc * sizeof(*nr));
        if (!nr) return false;
        lsc->recs = nr;
        lsc->cap_recs = nc;
    }
    lsc->recs[lsc->n_recs++] = *r;
    return true;
}

q4_lsc_t *q4_lsc_open(const char *path) {
    if (!path || !path[0]) return NULL;
    int fd = open(path, O_RDWR | O_CREAT, 0644);
    if (fd < 0) return NULL;

    q4_lsc_t *lsc = (q4_lsc_t *)calloc(1, sizeof(*lsc));
    if (!lsc) {
        close(fd);
        return NULL;
    }
    snprintf(lsc->path, sizeof(lsc->path), "%s", path);
    lsc->fd = fd;
    pthread_mutex_init(&lsc->mu, NULL);

    struct stat st;
    if (fstat(fd, &st) != 0) {
        q4_lsc_close(lsc);
        return NULL;
    }
    const uint64_t fsize = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;

    bool init_fresh = (fsize == 0ULL);
    if (!init_fresh) {
        lsc_file_hdr_t fhdr;
        if (fsize < sizeof(fhdr) ||
            lseek(fd, 0, SEEK_SET) != 0 ||
            lsc_read_exact_fd(fd, &fhdr, sizeof(fhdr)) != 0 ||
            fhdr.magic != Q4_MAGIC_LSC || fhdr.version != Q4_LSC_VER) {
            lsc->torn_tails_recovered++;
            init_fresh = true;
        }
    }

    if (init_fresh) {
        lsc_file_hdr_t fhdr;
        memset(&fhdr, 0, sizeof(fhdr));
        fhdr.magic   = Q4_MAGIC_LSC;
        fhdr.version = Q4_LSC_VER;
        if (ftruncate(fd, 0) != 0 ||
            lseek(fd, 0, SEEK_SET) != 0 ||
            lsc_write_all_fd(fd, &fhdr, sizeof(fhdr)) != 0) {
            q4_lsc_close(lsc);
            return NULL;
        }
        (void)fdatasync(fd);
        lsc->log_bytes = sizeof(fhdr);
        return lsc;
    }

    /* Replay CRC32-verified append-only records & cleanly truncate any torn tail */
    uint64_t valid_off = sizeof(lsc_file_hdr_t);
    bool torn = false;
    while (valid_off < fsize) {
        if (fsize - valid_off < sizeof(lsc_rec_hdr_t)) {
            torn = true;
            break;
        }
        lsc_rec_hdr_t rh;
        if (lsc_read_exact_fd(fd, &rh, sizeof(rh)) != 0 ||
            rh.rec_magic != LSC_REC_MAGIC ||
            rh.role_len > 256u ||
            rh.text_len > (16u * 1024u * 1024u) ||
            rh.n_tokens > (2u * 1024u * 1024u)) {
            torn = true;
            break;
        }
        const uint64_t payload_bytes = (uint64_t)rh.role_len +
                                       (uint64_t)rh.text_len +
                                       (uint64_t)rh.n_tokens * sizeof(int32_t);
        if (payload_bytes > (fsize - valid_off - sizeof(rh))) {
            torn = true;
            break;
        }

        char *role = (char *)malloc((size_t)rh.role_len + 1u);
        char *text = (char *)malloc((size_t)rh.text_len + 1u);
        int32_t *toks = rh.n_tokens ? (int32_t *)malloc((size_t)rh.n_tokens * sizeof(int32_t)) : NULL;
        if (!role || !text || (rh.n_tokens && !toks)) {
            free(role); free(text); free(toks);
            q4_lsc_close(lsc);
            return NULL;
        }
        bool io_ok = true;
        if (rh.role_len > 0u && lsc_read_exact_fd(fd, role, rh.role_len) != 0) io_ok = false;
        if (io_ok && rh.text_len > 0u && lsc_read_exact_fd(fd, text, rh.text_len) != 0) io_ok = false;
        if (io_ok && rh.n_tokens > 0u &&
            lsc_read_exact_fd(fd, toks, (size_t)rh.n_tokens * sizeof(int32_t)) != 0) io_ok = false;
        role[rh.role_len] = '\0';
        text[rh.text_len] = '\0';

        uint32_t crc = 0u;
        if (io_ok) {
            crc = lsc_crc32_update(crc, &rh, sizeof(rh) - sizeof(rh.crc32));
            if (rh.role_len > 0u) crc = lsc_crc32_update(crc, role, rh.role_len);
            if (rh.text_len > 0u) crc = lsc_crc32_update(crc, text, rh.text_len);
            if (rh.n_tokens > 0u) crc = lsc_crc32_update(crc, toks, (size_t)rh.n_tokens * sizeof(int32_t));
        }
        if (!io_ok || crc != rh.crc32) {
            free(role); free(text); free(toks);
            torn = true;
            break;
        }

        lsc_mem_rec_t mr;
        memset(&mr, 0, sizeof(mr));
        mr.record_idx = lsc->n_recs;
        mr.epoch_id   = rh.epoch_id;
        mr.kind       = (uint8_t)rh.kind;
        mr.role       = role;
        mr.text       = text;
        mr.text_len   = rh.text_len;
        mr.tokens     = toks;
        mr.n_tokens   = rh.n_tokens;
        if (!lsc_push_mem_rec(lsc, &mr)) {
            lsc_mem_rec_free(&mr);
            q4_lsc_close(lsc);
            return NULL;
        }

        if (rh.epoch_id > lsc->epoch_id) lsc->epoch_id = rh.epoch_id;
        if (rh.kind == (uint32_t)Q4_LSC_REC_OCR_PAGE) lsc->ocr_pages++;
        if (rh.kind == (uint32_t)Q4_LSC_REC_COMPACT) {
            lsc->compactions++;
            lsc->active_start_idx = mr.record_idx;
        }
        valid_off += sizeof(rh) + payload_bytes;
    }

    if (torn) {
        if (ftruncate(fd, (off_t)valid_off) != 0) { /* best-effort tail trim */ }
        (void)fdatasync(fd);
        lsc->torn_tails_recovered++;
    }
    (void)lseek(fd, (off_t)valid_off, SEEK_SET);
    lsc->log_bytes = valid_off;
    return lsc;
}

void q4_lsc_close(q4_lsc_t *lsc) {
    if (!lsc) return;
    if (lsc->fd >= 0) close(lsc->fd);
    for (uint32_t i = 0u; i < lsc->n_recs; i++) {
        lsc_mem_rec_free(&lsc->recs[i]);
    }
    free(lsc->recs);
    pthread_mutex_destroy(&lsc->mu);
    free(lsc);
}

static int lsc_append_locked(q4_lsc_t *lsc,
                             q4_lsc_record_kind_t kind,
                             uint32_t epoch_id,
                             const char *role_or_tag,
                             const char *text_utf8, size_t text_len,
                             const int32_t *tokens, uint32_t n_tokens) {
    const char *role = role_or_tag ? role_or_tag : "";
    size_t role_len = strlen(role);
    if (role_len > 256u) role_len = 256u;
    if (!text_utf8) text_len = 0u;
    if (!tokens) n_tokens = 0u;

    /* Enforce the exact same limits as q4_lsc_open() upfront so records are never
     * written only to self-truncate the log and delete subsequent history on reopen (#121). */
    if (text_len > (16u * 1024u * 1024u) || n_tokens > (2u * 1024u * 1024u)) {
        return -1;
    }

    /* Pre-allocate in-memory record and recs[] slot BEFORE writing to disk so OOM
     * can never leave an orphaned record on disk past lsc->log_bytes. */
    lsc_mem_rec_t mr;
    memset(&mr, 0, sizeof(mr));
    mr.record_idx = lsc->n_recs;
    mr.epoch_id   = epoch_id;
    mr.kind       = (uint8_t)kind;
    mr.role       = (char *)malloc(role_len + 1u);
    mr.text       = (char *)malloc(text_len + 1u);
    mr.tokens     = n_tokens ? (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t)) : NULL;
    if (!mr.role || !mr.text || (n_tokens && !mr.tokens)) {
        lsc_mem_rec_free(&mr);
        return -1;
    }
    if (lsc->n_recs >= lsc->cap_recs) {
        uint32_t nc = lsc->cap_recs ? (lsc->cap_recs * 2u) : 16u;
        lsc_mem_rec_t *nr = (lsc_mem_rec_t *)realloc(lsc->recs, (size_t)nc * sizeof(*nr));
        if (!nr) {
            lsc_mem_rec_free(&mr);
            return -1;
        }
        lsc->recs     = nr;
        lsc->cap_recs = nc;
    }
    if (role_len > 0u) memcpy(mr.role, role, role_len);
    mr.role[role_len] = '\0';
    if (text_len > 0u) memcpy(mr.text, text_utf8, text_len);
    mr.text[text_len] = '\0';
    mr.text_len = text_len;
    if (n_tokens > 0u) memcpy(mr.tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    mr.n_tokens = n_tokens;

    lsc_rec_hdr_t rh;
    memset(&rh, 0, sizeof(rh));
    rh.rec_magic  = LSC_REC_MAGIC;
    rh.kind       = (uint32_t)kind;
    rh.epoch_id   = epoch_id;
    rh.record_idx = lsc->n_recs;
    rh.role_len   = (uint32_t)role_len;
    rh.text_len   = (uint32_t)text_len;
    rh.n_tokens   = n_tokens;

    uint32_t crc = 0u;
    crc = lsc_crc32_update(crc, &rh, sizeof(rh) - sizeof(rh.crc32));
    if (role_len > 0u) crc = lsc_crc32_update(crc, role, role_len);
    if (text_len > 0u) crc = lsc_crc32_update(crc, text_utf8, text_len);
    if (n_tokens > 0u) crc = lsc_crc32_update(crc, tokens, (size_t)n_tokens * sizeof(int32_t));
    rh.crc32 = crc;

    if (lseek(lsc->fd, (off_t)lsc->log_bytes, SEEK_SET) < 0 ||
        lsc_write_all_fd(lsc->fd, &rh, sizeof(rh)) != 0 ||
        (role_len > 0u && lsc_write_all_fd(lsc->fd, role, role_len) != 0) ||
        (text_len > 0u && lsc_write_all_fd(lsc->fd, text_utf8, text_len) != 0) ||
        (n_tokens > 0u && lsc_write_all_fd(lsc->fd, tokens, (size_t)n_tokens * sizeof(int32_t)) != 0)) {
        if (ftruncate(lsc->fd, (off_t)lsc->log_bytes) != 0) { /* best-effort rollback */ }
        (void)fdatasync(lsc->fd);
        lsc_mem_rec_free(&mr);
        return -1;
    }
    (void)fdatasync(lsc->fd);

    lsc->recs[lsc->n_recs++] = mr;
    lsc->log_bytes += (uint64_t)sizeof(rh) + (uint64_t)role_len +
                      (uint64_t)text_len + (uint64_t)n_tokens * sizeof(int32_t);
    if (kind == Q4_LSC_REC_OCR_PAGE) lsc->ocr_pages++;
    return 0;
}

int q4_lsc_append(q4_lsc_t *lsc,
                  q4_lsc_record_kind_t kind,
                  const char *role_or_tag,
                  const char *text_utf8, size_t text_len,
                  const int32_t *tokens, uint32_t n_tokens) {
    if (!lsc) return -1;
    pthread_mutex_lock(&lsc->mu);
    int rc = lsc_append_locked(lsc, kind, lsc->epoch_id, role_or_tag,
                               text_utf8, text_len, tokens, n_tokens);
    pthread_mutex_unlock(&lsc->mu);
    return rc;
}

static int lsc_build_active_locked(const q4_lsc_t *lsc,
                                   int32_t **out_tokens,
                                   uint32_t *out_n_tokens) {
    uint64_t total = 0ULL;
    for (uint32_t i = lsc->active_start_idx; i < lsc->n_recs; i++) {
        total += lsc->recs[i].n_tokens;
    }
    if (total == 0ULL) {
        *out_tokens   = NULL;
        *out_n_tokens = 0u;
        return 0;
    }
    int32_t *buf = (int32_t *)malloc((size_t)total * sizeof(int32_t));
    if (!buf) return -1;
    uint64_t pos = 0ULL;
    for (uint32_t i = lsc->active_start_idx; i < lsc->n_recs; i++) {
        if (lsc->recs[i].n_tokens > 0u) {
            memcpy(buf + pos, lsc->recs[i].tokens, (size_t)lsc->recs[i].n_tokens * sizeof(int32_t));
            pos += lsc->recs[i].n_tokens;
        }
    }
    *out_tokens   = buf;
    *out_n_tokens = (uint32_t)total;
    return 0;
}

int q4_lsc_build_active_tokens(const q4_lsc_t *lsc,
                               int32_t **out_tokens,
                               uint32_t *out_n_tokens) {
    if (out_tokens)   *out_tokens   = NULL;
    if (out_n_tokens) *out_n_tokens = 0u;
    if (!lsc || !out_tokens || !out_n_tokens) return -1;
    pthread_mutex_lock((pthread_mutex_t *)&lsc->mu);
    int rc = lsc_build_active_locked(lsc, out_tokens, out_n_tokens);
    pthread_mutex_unlock((pthread_mutex_t *)&lsc->mu);
    return rc;
}

int q4_lsc_compact(q4_lsc_t *lsc,
                   const int32_t *pinned_sys_tokens, uint32_t n_sys_tokens,
                   const char *summary_utf8, size_t summary_len,
                   const int32_t *summary_tokens, uint32_t n_summary_tokens,
                   uint32_t keep_tail_tokens,
                   int32_t **out_reprefill_tokens,
                   uint32_t *out_n_reprefill_tokens) {
    if (out_reprefill_tokens)   *out_reprefill_tokens   = NULL;
    if (out_n_reprefill_tokens) *out_n_reprefill_tokens = 0u;
    if (!lsc) return -1;

    pthread_mutex_lock(&lsc->mu);
    int32_t *cur_active = NULL;
    uint32_t cur_n = 0u;
    if (lsc_build_active_locked(lsc, &cur_active, &cur_n) != 0) {
        pthread_mutex_unlock(&lsc->mu);
        return -1;
    }

    const uint32_t tail_n = cur_active ? ((keep_tail_tokens < cur_n) ? keep_tail_tokens : cur_n) : 0u;
    const uint32_t sys_n  = pinned_sys_tokens ? n_sys_tokens : 0u;
    const uint32_t sum_n  = summary_tokens ? n_summary_tokens : 0u;
    const uint64_t new_n  = (uint64_t)sys_n + (uint64_t)sum_n + (uint64_t)tail_n;
    if (summary_len > (16u * 1024u * 1024u) || new_n > (2u * 1024u * 1024u)) {
        free(cur_active);
        pthread_mutex_unlock(&lsc->mu);
        return -1;
    }

    int32_t *merged = new_n ? (int32_t *)malloc((size_t)new_n * sizeof(int32_t)) : NULL;
    if (new_n > 0ULL && !merged) {
        free(cur_active);
        pthread_mutex_unlock(&lsc->mu);
        return -1;
    }
    if (merged) {
        uint64_t off = 0ULL;
        if (sys_n > 0u) {
            memcpy(merged + off, pinned_sys_tokens, (size_t)sys_n * sizeof(int32_t));
            off += sys_n;
        }
        if (sum_n > 0u) {
            memcpy(merged + off, summary_tokens, (size_t)sum_n * sizeof(int32_t));
            off += sum_n;
        }
        if (tail_n > 0u && cur_active) {
            memcpy(merged + off, cur_active + (cur_n - tail_n), (size_t)tail_n * sizeof(int32_t));
        }
    }
    free(cur_active);

    const uint32_t next_epoch = lsc->epoch_id + 1u;
    const uint32_t new_rec_idx = lsc->n_recs;
    int rc = lsc_append_locked(lsc, Q4_LSC_REC_COMPACT, next_epoch, "compact",
                               summary_utf8, summary_len, merged, (uint32_t)new_n);
    if (rc != 0) {
        free(merged);
        pthread_mutex_unlock(&lsc->mu);
        return -1;
    }

    lsc->epoch_id         = next_epoch;
    lsc->active_start_idx = new_rec_idx;
    lsc->compactions++;
    lsc->needs_reprefill  = true;

    pthread_mutex_unlock(&lsc->mu);
    if (out_reprefill_tokens) {
        *out_reprefill_tokens = merged;
    } else {
        free(merged);
    }
    if (out_n_reprefill_tokens) *out_n_reprefill_tokens = (uint32_t)new_n;
    return 0;
}

void q4_lsc_mark_reprefilled(q4_lsc_t *lsc) {
    if (!lsc) return;
    pthread_mutex_lock(&lsc->mu);
    lsc->needs_reprefill = false;
    pthread_mutex_unlock(&lsc->mu);
}

static inline uint8_t lsc_ascii_lower(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ? (uint8_t)(c + 32u) : c;
}

static inline bool lsc_is_word_char(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c >= 0x80u;
}

static bool lsc_contains_ci(const char *hay, size_t hay_len, const char *ndl, size_t ndl_len) {
    if (!hay || !ndl || ndl_len == 0u || ndl_len > hay_len) return false;
    const size_t lim = hay_len - ndl_len;
    for (size_t i = 0u; i <= lim; i++) {
        size_t j = 0u;
        while (j < ndl_len &&
               lsc_ascii_lower((uint8_t)hay[i + j]) == lsc_ascii_lower((uint8_t)ndl[j])) {
            j++;
        }
        if (j == ndl_len) return true;
    }
    return false;
}

uint32_t q4_lsc_search(const q4_lsc_t *lsc,
                       const char *query_utf8,
                       const int32_t *query_tokens, uint32_t n_query_tokens,
                       q4_lsc_search_hit_t *out_hits, uint32_t max_hits) {
    if (!lsc || !out_hits || max_hits == 0u) return 0u;
    const size_t qlen = (query_utf8 && query_utf8[0]) ? strlen(query_utf8) : 0u;
    if (qlen == 0u && (!query_tokens || n_query_tokens == 0u)) return 0u;

    /* Extract up to 16 query words for case-insensitive lexical scoring */
    const char *w_ptr[16];
    size_t      w_len[16];
    uint32_t    n_words = 0u;
    for (size_t i = 0u; i < qlen && n_words < 16u; ) {
        while (i < qlen && !lsc_is_word_char((uint8_t)query_utf8[i])) i++;
        size_t start = i;
        while (i < qlen && lsc_is_word_char((uint8_t)query_utf8[i])) i++;
        if (i - start >= 2u) {
            w_ptr[n_words] = query_utf8 + start;
            w_len[n_words] = i - start;
            n_words++;
        }
    }

    pthread_mutex_lock((pthread_mutex_t *)&lsc->mu);
    uint32_t found = 0u;
    for (uint32_t i = 0u; i < lsc->n_recs; i++) {
        const lsc_mem_rec_t *r = &lsc->recs[i];
        float score = 0.0f;

        if (qlen > 0u && r->text_len > 0u) {
            if (lsc_contains_ci(r->text, r->text_len, query_utf8, qlen)) {
                score += 4.0f;
            }
            for (uint32_t wi = 0u; wi < n_words; wi++) {
                if (lsc_contains_ci(r->text, r->text_len, w_ptr[wi], w_len[wi])) {
                    score += 1.5f;
                }
            }
        }

        if (query_tokens && n_query_tokens > 0u && r->n_tokens > 0u) {
            uint32_t tok_hits = 0u;
            for (uint32_t qi = 0u; qi < n_query_tokens; qi++) {
                const int32_t qt = query_tokens[qi];
                bool dup = false;
                for (uint32_t pj = 0u; pj < qi; pj++) {
                    if (query_tokens[pj] == qt) { dup = true; break; }
                }
                if (dup) continue;
                for (uint32_t ri = 0u; ri < r->n_tokens; ri++) {
                    if (r->tokens[ri] == qt) {
                        tok_hits++;
                        break;
                    }
                }
            }
            score += (float)tok_hits;
        }

        if (score <= 0.0f) continue;

        q4_lsc_search_hit_t cand;
        cand.record_idx = r->record_idx;
        cand.epoch_id   = r->epoch_id;
        cand.kind       = r->kind;
        cand.n_tokens   = r->n_tokens;
        cand.score      = score;

        /* Insertion into top-max_hits descending by (score, record_idx) */
        uint32_t pos = found;
        if (pos < max_hits) {
            found++;
        } else {
            const q4_lsc_search_hit_t *last = &out_hits[max_hits - 1u];
            if (cand.score < last->score ||
                (cand.score == last->score && cand.record_idx < last->record_idx)) {
                continue;
            }
            pos = max_hits - 1u;
        }
        while (pos > 0u) {
            const q4_lsc_search_hit_t *prev = &out_hits[pos - 1u];
            if (cand.score > prev->score ||
                (cand.score == prev->score && cand.record_idx > prev->record_idx)) {
                out_hits[pos] = out_hits[pos - 1u];
                pos--;
            } else {
                break;
            }
        }
        out_hits[pos] = cand;
    }
    pthread_mutex_unlock((pthread_mutex_t *)&lsc->mu);
    return found;
}

void q4_lsc_get_stats(const q4_lsc_t *lsc, q4_lsc_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!lsc) return;
    pthread_mutex_lock((pthread_mutex_t *)&lsc->mu);
    out->epoch_id             = lsc->epoch_id;
    out->total_records        = lsc->n_recs;
    out->ocr_pages            = lsc->ocr_pages;
    out->compactions          = lsc->compactions;
    out->torn_tails_recovered = lsc->torn_tails_recovered;
    out->log_bytes            = lsc->log_bytes;
    out->needs_reprefill      = lsc->needs_reprefill;
    if (lsc->active_start_idx < lsc->n_recs) {
        out->active_epoch_records = lsc->n_recs - lsc->active_start_idx;
        uint32_t toks = 0u;
        for (uint32_t i = lsc->active_start_idx; i < lsc->n_recs; i++) {
            toks += lsc->recs[i].n_tokens;
        }
        out->active_epoch_tokens = toks;
    }
    pthread_mutex_unlock((pthread_mutex_t *)&lsc->mu);
}

/* ============================================================================
 * #1689 D6c (nefon v0.5.1): 4-Slot DFlash2 Warm Sliding KV Ring LRU Cache
 *   - Persists up to 4 warm DFlash2 sliding KV rings (~10 MiB/slot, 48 MiB cap)
 *     in host RAM keyed by exact prefix SHA-256 + n_tokens so multi-turn Q4PC
 *     cache hits skip cold DFlash2 KV rebuild on Turn 2+!
 * ============================================================================ */
typedef struct df2_ring_slot {
    bool     used;
    uint8_t  prefix_sha256[32];
    uint32_t n_tokens;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    uint8_t *data;
    size_t   bytes;
    uint64_t last_used_ns;
} df2_ring_slot_t;

struct q4_df2_kv_ring_cache {
    df2_ring_slot_t *slots;
    uint32_t         max_slots;
    uint32_t         entries;
    size_t           max_bytes;
    size_t           total_bytes;
    uint64_t         last_ts_ns;
    uint64_t         stat_puts;
    uint64_t         stat_hits;
    uint64_t         stat_misses;
    uint64_t         stat_evictions;
    pthread_mutex_t  mu;
};

static uint64_t df2_ring_next_ts_locked(q4_df2_kv_ring_cache_t *c) {
    uint64_t ts = q4_now_ns();
    if (ts <= c->last_ts_ns) ts = c->last_ts_ns + 1ULL;
    c->last_ts_ns = ts;
    return ts;
}

static void df2_ring_evict_slot_locked(q4_df2_kv_ring_cache_t *c, uint32_t idx, bool count_evict) {
    df2_ring_slot_t *s = &c->slots[idx];
    if (!s->used) return;
    free(s->data);
    if (c->total_bytes >= s->bytes) c->total_bytes -= s->bytes;
    else                            c->total_bytes  = 0u;
    memset(s, 0, sizeof(*s));
    if (c->entries > 0u) c->entries--;
    if (count_evict) c->stat_evictions++;
}

static int df2_ring_lru_victim_locked(const q4_df2_kv_ring_cache_t *c) {
    int vic = -1;
    uint64_t best_ts = UINT64_MAX;
    for (uint32_t i = 0u; i < c->max_slots; i++) {
        if (c->slots[i].used && c->slots[i].last_used_ns < best_ts) {
            best_ts = c->slots[i].last_used_ns;
            vic     = (int)i;
        }
    }
    return vic;
}

q4_df2_kv_ring_cache_t *q4_df2_ring_cache_create(uint32_t max_slots, size_t max_total_bytes) {
    if (max_slots == 0u) max_slots = Q4_DF2_KV_RING_SLOTS;
    if (max_slots > 16u) max_slots = 16u;
    if (max_total_bytes == 0u) max_total_bytes = (size_t)Q4_DF2_KV_RING_DEF_MAX_BYTES;
    q4_df2_kv_ring_cache_t *c = (q4_df2_kv_ring_cache_t *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->slots = (df2_ring_slot_t *)calloc(max_slots, sizeof(df2_ring_slot_t));
    if (!c->slots) {
        free(c);
        return NULL;
    }
    c->max_slots = max_slots;
    c->max_bytes = max_total_bytes;
    pthread_mutex_init(&c->mu, NULL);
    return c;
}

void q4_df2_ring_cache_destroy(q4_df2_kv_ring_cache_t *c) {
    if (!c) return;
    for (uint32_t i = 0u; i < c->max_slots; i++) {
        free(c->slots[i].data);
    }
    free(c->slots);
    pthread_mutex_destroy(&c->mu);
    free(c);
}

int q4_df2_ring_cache_put(q4_df2_kv_ring_cache_t *c,
                          const uint8_t prefix_sha256[32],
                          uint32_t n_tokens,
                          uint32_t df_ctx_len,
                          uint32_t df_epoch,
                          const void *ring_data,
                          size_t ring_bytes) {
    if (!c || !prefix_sha256 || !ring_data || ring_bytes == 0u || n_tokens == 0u) return -1;
    if (ring_bytes > c->max_bytes) return -1;

    uint8_t *copy = (uint8_t *)malloc(ring_bytes);
    if (!copy) return -1;
    memcpy(copy, ring_data, ring_bytes);

    pthread_mutex_lock(&c->mu);
    int slot = -1;
    for (uint32_t i = 0u; i < c->max_slots; i++) {
        if (c->slots[i].used && c->slots[i].n_tokens == n_tokens &&
            memcmp(c->slots[i].prefix_sha256, prefix_sha256, 32u) == 0) {
            slot = (int)i;
            df2_ring_evict_slot_locked(c, (uint32_t)slot, false);
            break;
        }
    }
    while (c->entries >= c->max_slots || (c->total_bytes + ring_bytes > c->max_bytes && c->entries > 0u)) {
        int vic = df2_ring_lru_victim_locked(c);
        if (vic < 0) break;
        df2_ring_evict_slot_locked(c, (uint32_t)vic, true);
    }
    if (slot < 0) {
        for (uint32_t i = 0u; i < c->max_slots; i++) {
            if (!c->slots[i].used) { slot = (int)i; break; }
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&c->mu);
        free(copy);
        return -1;
    }
    df2_ring_slot_t *s = &c->slots[slot];
    s->used         = true;
    memcpy(s->prefix_sha256, prefix_sha256, 32u);
    s->n_tokens     = n_tokens;
    s->df_ctx_len   = df_ctx_len;
    s->df_epoch     = df_epoch;
    s->data         = copy;
    s->bytes        = ring_bytes;
    s->last_used_ns = df2_ring_next_ts_locked(c);
    c->entries++;
    c->total_bytes += ring_bytes;
    c->stat_puts++;
    pthread_mutex_unlock(&c->mu);
    return 0;
}

int q4_df2_ring_cache_get(q4_df2_kv_ring_cache_t *c,
                          const uint8_t prefix_sha256[32],
                          uint32_t n_tokens,
                          uint32_t *out_df_ctx_len,
                          uint32_t *out_df_epoch,
                          void *dst_buf,
                          size_t dst_cap,
                          size_t *out_ring_bytes) {
    if (out_df_ctx_len) *out_df_ctx_len = 0u;
    if (out_df_epoch)   *out_df_epoch   = 0u;
    if (out_ring_bytes) *out_ring_bytes = 0u;
    if (!c || !prefix_sha256 || n_tokens == 0u) return -1;

    pthread_mutex_lock(&c->mu);
    for (uint32_t i = 0u; i < c->max_slots; i++) {
        df2_ring_slot_t *s = &c->slots[i];
        if (s->used && s->n_tokens == n_tokens &&
            memcmp(s->prefix_sha256, prefix_sha256, 32u) == 0) {
            if (out_df_ctx_len) *out_df_ctx_len = s->df_ctx_len;
            if (out_df_epoch)   *out_df_epoch   = s->df_epoch;
            if (out_ring_bytes) *out_ring_bytes = s->bytes;
            if (dst_buf == NULL) {
                /* Size query probe (no copy, no double-count on hit stats) */
                pthread_mutex_unlock(&c->mu);
                return 1;
            }
            if (dst_cap < s->bytes) {
                pthread_mutex_unlock(&c->mu);
                return -1;
            }
            memcpy(dst_buf, s->data, s->bytes);
            s->last_used_ns = df2_ring_next_ts_locked(c);
            c->stat_hits++;
            pthread_mutex_unlock(&c->mu);
            return 1;
        }
    }
    if (dst_buf != NULL) c->stat_misses++;
    pthread_mutex_unlock(&c->mu);
    return 0;
}

void q4_df2_ring_cache_get_stats(const q4_df2_kv_ring_cache_t *c,
                                 q4_df2_ring_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    q4_df2_kv_ring_cache_t *m = (q4_df2_kv_ring_cache_t *)c;
    pthread_mutex_lock(&m->mu);
    out->entries     = c->entries;
    out->max_slots   = c->max_slots;
    out->total_bytes = (uint64_t)c->total_bytes;
    out->max_bytes   = (uint64_t)c->max_bytes;
    out->puts        = c->stat_puts;
    out->hits        = c->stat_hits;
    out->misses      = c->stat_misses;
    out->evictions   = c->stat_evictions;
    pthread_mutex_unlock(&m->mu);
}

int q4_prefix_cache_save_df2_ring(q4_prefix_cache_t *pc,
                                  const int32_t *tokens,
                                  uint32_t n_tokens,
                                  uint32_t df_ctx_len,
                                  uint32_t df_epoch,
                                  const void *ring_data,
                                  size_t ring_bytes) {
    if (!pc || !pc->df2_ring_cache || !tokens || n_tokens == 0u || !ring_data || ring_bytes == 0u) {
        return -1;
    }
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return -1;
    uint8_t psha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), psha);
    return q4_df2_ring_cache_put(pc->df2_ring_cache, psha, n_tokens,
                                 df_ctx_len, df_epoch, ring_data, ring_bytes);
}

int q4_prefix_cache_restore_df2_ring(q4_prefix_cache_t *pc,
                                     const int32_t *tokens,
                                     uint32_t n_tokens,
                                     uint32_t *out_df_ctx_len,
                                     uint32_t *out_df_epoch,
                                     void *dst_buf,
                                     size_t dst_cap,
                                     size_t *out_ring_bytes) {
    if (out_df_ctx_len) *out_df_ctx_len = 0u;
    if (out_df_epoch)   *out_df_epoch   = 0u;
    if (out_ring_bytes) *out_ring_bytes = 0u;
    if (!pc || !pc->df2_ring_cache || !tokens || n_tokens == 0u) return -1;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;
    uint8_t psha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), psha);
    return q4_df2_ring_cache_get(pc->df2_ring_cache, psha, n_tokens,
                                 out_df_ctx_len, out_df_epoch,
                                 dst_buf, dst_cap, out_ring_bytes);
}

void q4_prefix_cache_df2_ring_stats(const q4_prefix_cache_t *pc,
                                    q4_df2_ring_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pc || !pc->df2_ring_cache) return;
    q4_df2_ring_cache_get_stats(pc->df2_ring_cache, out);
}
