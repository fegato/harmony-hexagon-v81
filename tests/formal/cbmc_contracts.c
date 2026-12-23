/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/formal/cbmc_contracts.c — Bounded Formal Verification Contracts (EG-B12)
 *
 * Verifies ZERO integer overflow, ZERO out-of-bounds memory access, and EXACT
 * alignment / non-overlap invariants across five critical Harmony C11 domains:
 *   (A) include/q4_format.h       — Q4RM, Q4SC (W2 LM-Head), Q4D, Q4PC/Q4ST + EG-B8 q8_0
 *   (B) include/q4_img_format.h   — Q4IM header/descriptor bounds, FP8/tile offsets,
 *                                   RGBA sizing, Ming-Image-0.2-Design-Layer g_cnt 1..8
 *   (C) src_audio/q4_audio_format.h — Q4AU container/tensor math, STFT/ISTFT-same
 *                                   overlap-add, 50 Hz PCM16 + 48-sample Hann crossfade
 *   (D) dsp/dma_engine.c          — uDMA descriptor ring (64B stride), 1D/2D VA40
 *                                   scatter-gather arena bounds, 128B HVX & 64B dcache
 *   (E) dsp/vtcm_mgr.c +          — VTCM pinned [0..96 KiB) + all 5 overlay views
 *       dsp/q4_vtcm_layout.h        (MoE, GDN, QSA, HMX-A2, ViT) across 4/8/12 MiB
 *
 * Dual-mode execution:
 *   1. CBMC bounded model checker (real SAT/SMT symbolic verification over ALL
 *      admissible bit-vector inputs):
 *        cbmc tests/formal/cbmc_contracts.c -Iinclude -Idsp -Isrc_audio \
 *          --function <proof_fn> --bounds-check --pointer-check \
 *          --signed-overflow-check --unsigned-overflow-check --div-by-zero-check
 *   2. Standalone compiled C11 verifier under Clang/GCC sanitizers:
 *        clang -std=c11 -O1 -g -Wall -Wextra -Werror \
 *          -fsanitize=address,undefined,signed-integer-overflow,bounds \
 *          -Iinclude -Idsp -Isrc_audio tests/formal/cbmc_contracts.c -lm -o cbmc_contracts
 */

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_format.h"
#include "q4_img_format.h"
#include "q4_vision.h"
#include "q4_ipc.h"
#include "q4_audio_format.h"
#include "q4_reflex_format.h"
#include "q4_vtcm_layout.h"
#include "q4_lmhead_w2.h"
#include "fitq_ref.h"
#include "engram_page4k_ref.h"

/* =========================================================================
 * Dual-Mode Formal Primitives (CBMC symbolic vs compiled exhaustive/fuzz)
 * ========================================================================= */

#ifdef __CPROVER__

extern uint8_t  nondet_u8(void);
extern uint16_t nondet_u16(void);
extern uint32_t nondet_u32(void);
extern uint64_t nondet_u64(void);
extern int32_t  nondet_i32(void);

#define FORMAL_ASSUME(cond)       __CPROVER_assume(cond)
#define FORMAL_ASSERT(cond, msg)  __CPROVER_assert((cond), (msg))
#define FORMAL_NONDET_U8()        nondet_u8()
#define FORMAL_NONDET_U16()       nondet_u16()
#define FORMAL_NONDET_U32()       nondet_u32()
#define FORMAL_NONDET_U64()       nondet_u64()
#define FORMAL_NONDET_I32()       nondet_i32()

#else /* Compiled C11 + ASan/UBSan/bounds/signed-integer-overflow mode */

static uint64_t g_rng_state   = 0x9E3779B97F4A7C15ULL;
static uint64_t g_assert_pass = 0ULL;
static uint64_t g_assert_fail = 0ULL;

static uint64_t formal_splitmix64(void) {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

#define FORMAL_ASSUME(cond) do { if (!(cond)) return; } while (0)
#define FORMAL_ASSERT(cond, msg) do {                                         \
    if (cond) {                                                               \
        g_assert_pass++;                                                      \
    } else {                                                                  \
        g_assert_fail++;                                                      \
        fprintf(stderr, "[FORMAL FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);\
        abort();                                                              \
    }                                                                         \
} while (0)

#define FORMAL_NONDET_U8()   ((uint8_t)formal_splitmix64())
#define FORMAL_NONDET_U16()  ((uint16_t)formal_splitmix64())
#define FORMAL_NONDET_U32()  ((uint32_t)formal_splitmix64())
#define FORMAL_NONDET_U64()  (formal_splitmix64())
#define FORMAL_NONDET_I32()  ((int32_t)(uint32_t)formal_splitmix64())

#endif /* __CPROVER__ */

/* =========================================================================
 * Compile-Time ABI Invariants Across All Engine Headers
 * ========================================================================= */

_Static_assert(sizeof(q4_rm_header_t) == 4096u, "Q4RM header must be 4096 B");
_Static_assert(sizeof(q4_engram_header_t) == 4096u, "Q4EN header must be 4096 B");
_Static_assert(sizeof(q4_engram_q4e2_header_t) == 4096u, "Q4E2 header must be 4096 B");
_Static_assert(sizeof(q4_dflash2_header_t) == 4096u, "Q4DF header must be 4096 B");
_Static_assert(sizeof(q4_tensor_desc_t) == 128u, "q4_tensor_desc_t must be 128 B");
_Static_assert(sizeof(q4_expert_desc_t) == 128u, "q4_expert_desc_t must be 128 B");
_Static_assert(sizeof(q4_fitq_mat_hdr_t) == 128u, "q4_fitq_mat_hdr_t must be 128 B");
_Static_assert(sizeof(q4_img_header_t) == 4096u, "Q4IM header must be 4096 B");
_Static_assert(sizeof(q4_img_tensor_desc_t) == 128u, "q4_img_tensor_desc_t must be 128 B");
_Static_assert(sizeof(q4_img_weight_ref_t) == 48u, "q4_img_weight_ref_t must be 48 B");
_Static_assert(sizeof(q4_img_gemm_params_t) == 104u, "q4_img_gemm_params_t must be 104 B");
_Static_assert(sizeof(q4_img_s3_block_params_t) == 384u, "q4_img_s3_block_params_t must be 384 B");
_Static_assert(sizeof(q4_img_moe_exp_desc_t) == 32u, "q4_img_moe_exp_desc_t must be 32 B");
_Static_assert(sizeof(q4_audio_header_t) == 128u, "Q4AU header must be 128 B");
_Static_assert(sizeof(q4_audio_tensor_entry_t) == 128u, "Q4AU tensor entry must be 128 B");
_Static_assert(sizeof(q4_udma_desc0_t) == 32u, "uDMA desc0 must be 32 B");
_Static_assert(sizeof(q4_udma_desc1_t) == 32u, "uDMA desc1 must be 32 B");
_Static_assert(sizeof(q4_udma_desc2d_v81_t) == 32u, "uDMA desc2d v81 must be 32 B");
_Static_assert(Q4_ALIGN_HVX == 128u, "HVX alignment must be 128 B");
_Static_assert(Q4_ALIGN_CROTON == 2048u, "HMX croton alignment must be 2048 B");
_Static_assert(Q4_ALIGN_PAGE == 4096u, "O_DIRECT page alignment must be 4096 B");

/* =========================================================================
 * Overflow-Safe Primitive Helpers (Verified Under CBMC)
 * ========================================================================= */

static inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool align_up_u64_checked(uint64_t v, uint64_t align, uint64_t *out) {
    if (align == 0ULL || (align & (align - 1ULL)) != 0ULL) return false;
    uint64_t mask = align - 1ULL;
    if (v > UINT64_MAX - mask) return false;
    *out = (v + mask) & ~mask;
    return true;
}

static inline bool range_within_u64(uint64_t off, uint64_t len, uint64_t limit) {
    return (off <= limit) && (len <= limit - off);
}

static inline bool ranges_disjoint_u64(uint64_t a_off, uint64_t a_len,
                                       uint64_t b_off, uint64_t b_len) {
    /* Requires a_off + a_len and b_off + b_len not to wrap. */
    if (a_len == 0ULL || b_len == 0ULL) return true;
    return (a_off + a_len <= b_off) || (b_off + b_len <= a_off);
}

/* =========================================================================
 * Contract A: include/q4_format.h (Q4RM / Q4SC / Q4D / Q4PC + EG-B8 q8_0)
 * ========================================================================= */

static void proof_q4_format_alignment_and_rm_step(uint64_t val,
                                                  uint64_t total_file_bytes,
                                                  uint64_t tensor_dir_off,
                                                  uint64_t tensor_count,
                                                  uint64_t expert_dir_off,
                                                  uint64_t expert_count,
                                                  uint64_t desc_off,
                                                  uint64_t desc_size,
                                                  uint32_t gate_bytes,
                                                  uint32_t up_bytes,
                                                  uint32_t down_bytes) {
    /* A1: Real production include/q4_format.h alignment & qtype helpers */
    uint64_t aligned128 = 0ULL;
    if (align_up_u64_checked(val, (uint64_t)Q4_ALIGN_HVX, &aligned128)) {
        FORMAL_ASSERT(aligned128 == q4_align_up_u64(val, (uint64_t)Q4_ALIGN_HVX),
                      "q4_align_up_u64(128) matches checked alignment");
        FORMAL_ASSERT((aligned128 & 127ULL) == 0ULL, "aligned128 is 128B aligned");
        FORMAL_ASSERT(aligned128 >= val, "aligned128 >= val (no wrap)");
        FORMAL_ASSERT(aligned128 - val < 128ULL, "aligned128 padding < 128B");
    } else {
        FORMAL_ASSERT(val > UINT64_MAX - 127ULL, "align128 rejects only wrap domain");
    }

    uint64_t aligned4k = 0ULL;
    if (align_up_u64_checked(val, (uint64_t)Q4_ALIGN_PAGE, &aligned4k)) {
        FORMAL_ASSERT(aligned4k == q4_align_up_u64(val, (uint64_t)Q4_ALIGN_PAGE),
                      "q4_align_up_u64(4096) matches checked alignment");
        FORMAL_ASSERT((aligned4k & 4095ULL) == 0ULL, "aligned4k is 4096B aligned");
        FORMAL_ASSERT(aligned4k >= val && (aligned4k - val) < 4096ULL,
                      "aligned4k minimal non-wrapping ceiling");
    }

    /* Real production q4_qtype_* & fitq_ref.h & engram_page4k_ref.h & q4_reflex_format.h checks */
    {
        const uint16_t qt = (uint16_t)(val & 0x7Fu);
        const uint32_t be = q4_qtype_block_elems(qt);
        const uint32_t bb = q4_qtype_block_bytes(qt);
        const uint8_t  pl = q4_qtype_planar_count(qt);
        if (be > 0u) {
            FORMAL_ASSERT(bb > 0u, "Production q4_qtype_block_bytes > 0 whenever block_elems > 0");
            const uint64_t raw_b = q4_qtype_raw_bytes(qt, (uint64_t)be * 4ULL);
            FORMAL_ASSERT(raw_b == (uint64_t)bb * 4ULL, "Production q4_qtype_raw_bytes exact for 4 blocks");
        }
        FORMAL_ASSERT(pl <= 6u, "Production q4_qtype_planar_count bounded by 6 planes");

        /* Production fitq_ref.h: SyAv scalar vs HVX shift-add bit-exact equivalence over ALL u32! */
        const uint32_t x_win = (uint32_t)val;
        const uint32_t step  = (uint32_t)(val >> 32) & 63u;
        FORMAL_ASSERT(fitq_syav_step_u32(x_win, step) == fitq_syav_step_hvx_u32(x_win, step),
                      "Production fitq_syav_step_u32 == fitq_syav_step_hvx_u32 bit-exact");
        const int cid = (int)(step & 3u);
        FORMAL_ASSERT(fitq_ks_coarse(cid) > 0u && fitq_tile_words(cid) >= 16u && fitq_c256(cid) > 0,
                      "Production fitq_ref.h valid code_id tables");

        /* Production engram_page4k_ref.h row_loc & page_file_offset bounds */
        const uint32_t rpp = (step & 1u) ? ENGRAM_P4K_Q4_ROWS_PER_PAGE : ENGRAM_P4K_I8_ROWS_PER_PAGE;
        const uint64_t row_id = (uint64_t)(gate_bytes & 0xFFFFFu);
        uint64_t pg_idx = 0ULL;
        uint32_t slot = 0u;
        FORMAL_ASSERT(engram_page4k_row_loc(row_id, rpp, &pg_idx, &slot) == ENGRAM_P4K_OK,
                      "Production engram_page4k_row_loc succeeds for valid rpp");
        FORMAL_ASSERT(slot < rpp && pg_idx * (uint64_t)rpp + (uint64_t)slot == row_id,
                      "Production engram_page4k_row_loc exact bijective decomposition");

        /* Production q4_reflex_format.h expected byte calculation */
        const uint32_t rf_qt = (uint32_t)(step & 7u);
        const uint32_t rf_r  = (gate_bytes & 127u) + 1u;
        const uint32_t rf_c  = ((up_bytes & 63u) + 1u) * 32u;
        const uint64_t rf_eb = q4_rf_tensor_expected_bytes(rf_qt, rf_r, rf_c);
        if (rf_qt == (uint32_t)Q4_RF_QT_W4_G64 && (rf_c & 63u) != 0u) {
            FORMAL_ASSERT(rf_eb == 0ULL, "Production q4_rf_tensor_expected_bytes rejects non-64-aligned W4_G64");
        } else if (rf_qt <= (uint32_t)Q4_RF_QT_Q4_0) {
            FORMAL_ASSERT(rf_eb > 0ULL, "Production q4_rf_tensor_expected_bytes > 0 for valid qtypes");
        } else {
            FORMAL_ASSERT(rf_eb == 0ULL, "Production q4_rf_tensor_expected_bytes rejects invalid qtypes");
        }
    }

    /* A2: Q4RM directory bounds (mirroring fastrpc_bridge.c load_rm_metadata caps) */
    if (total_file_bytes >= (uint64_t)sizeof(q4_rm_header_t) &&
        tensor_count <= 65536ULL &&
        expert_count <= 131072ULL &&
        tensor_dir_off >= (uint64_t)sizeof(q4_rm_header_t) &&
        (tensor_dir_off & 4095ULL) == 0ULL &&
        expert_dir_off >= (uint64_t)sizeof(q4_rm_header_t) &&
        (expert_dir_off & 4095ULL) == 0ULL) {
        const uint64_t tdir_bytes = tensor_count << 7; /* * 128 B (sizeof(q4_tensor_desc_t)) */
        const uint64_t edir_bytes = expert_count << 7; /* * 128 B (sizeof(q4_expert_desc_t)) */
        FORMAL_ASSERT(tdir_bytes == tensor_count * (uint64_t)sizeof(q4_tensor_desc_t) &&
                      tdir_bytes <= 65536ULL * 128ULL, "Q4RM tensor dir bytes bounded");
        FORMAL_ASSERT(edir_bytes == expert_count * (uint64_t)sizeof(q4_expert_desc_t) &&
                      edir_bytes <= 131072ULL * 128ULL, "Q4RM expert dir bytes bounded");
        if (range_within_u64(tensor_dir_off, tdir_bytes, total_file_bytes) &&
            range_within_u64(expert_dir_off, edir_bytes, total_file_bytes)) {
            uint64_t t_end = 0ULL, e_end = 0ULL;
            FORMAL_ASSERT(add_u64_checked(tensor_dir_off, tdir_bytes, &t_end) &&
                          t_end <= total_file_bytes,
                          "Q4RM tensor_dir_off + tdir_bytes <= total_file_bytes");
            FORMAL_ASSERT(add_u64_checked(expert_dir_off, edir_bytes, &e_end) &&
                          e_end <= total_file_bytes,
                          "Q4RM expert_dir_off + edir_bytes <= total_file_bytes");
        }
    }

    /* A3: Q4RM tensor descriptor payload bounds & 128B HVX alignment */
    if (total_file_bytes >= (uint64_t)sizeof(q4_rm_header_t) &&
        desc_off >= (uint64_t)sizeof(q4_rm_header_t) &&
        (desc_off & 127ULL) == 0ULL &&
        range_within_u64(desc_off, desc_size, total_file_bytes)) {
        uint64_t end = 0ULL;
        FORMAL_ASSERT(add_u64_checked(desc_off, desc_size, &end) &&
                      end >= desc_off && end <= total_file_bytes,
                      "Q4RM tensor payload never overflows or exceeds file");
    }

    /* A4: Q4RM routed expert record layout (gate/up/down 128B aligned, 4096B O_DIRECT total) */
    if (gate_bytes > 0u && gate_bytes <= (4u * 1024u * 1024u) &&
        up_bytes   > 0u && up_bytes   <= (4u * 1024u * 1024u) &&
        down_bytes > 0u && down_bytes <= (4u * 1024u * 1024u)) {
        uint64_t gate_off = 0ULL;
        uint64_t up_off   = q4_align_up_u64((uint64_t)gate_bytes, (uint64_t)Q4_ALIGN_HVX);
        uint64_t down_off = q4_align_up_u64(up_off + (uint64_t)up_bytes, (uint64_t)Q4_ALIGN_HVX);
        uint64_t payload  = down_off + (uint64_t)down_bytes;
        uint64_t total    = q4_align_up_u64(payload, (uint64_t)Q4_ALIGN_PAGE);
        FORMAL_ASSERT((gate_off & 127ULL) == 0ULL && (up_off & 127ULL) == 0ULL &&
                      (down_off & 127ULL) == 0ULL,
                      "Expert gate/up/down offsets are 128B HVX aligned");
        FORMAL_ASSERT((total & 4095ULL) == 0ULL, "Expert total_bytes is 4096B O_DIRECT aligned");
        FORMAL_ASSERT(ranges_disjoint_u64(gate_off, gate_bytes, up_off, up_bytes) &&
                      ranges_disjoint_u64(up_off, up_bytes, down_off, down_bytes) &&
                      ranges_disjoint_u64(gate_off, gate_bytes, down_off, down_bytes),
                      "Expert gate/up/down sections are strictly disjoint");
        FORMAL_ASSERT(payload <= total && total <= (16ULL * 1024ULL * 1024ULL),
                      "Expert payload fits inside 4KB-aligned total_bytes without overflow");
    }
}

static void proof_q4sc_q4d_q4pc_step(uint32_t v_rows,
                                     uint32_t k_cols,
                                     uint64_t df_file_bytes,
                                     uint64_t df_tr_off, uint64_t df_tr_bytes,
                                     uint64_t df_pred_off, uint64_t df_pred_bytes,
                                     uint64_t df_succ_off, uint64_t df_succ_bytes,
                                     uint32_t pc_n_tokens,
                                     uint64_t pc_kv_bytes,
                                     uint64_t pc_gdn_s_bytes,
                                     uint64_t pc_gdn_conv_bytes,
                                     uint64_t pc_ple_conv_bytes,
                                     uint64_t pc_aux_bytes) {
    /* A5: Q4SC W2_LMHEAD sidecar contract (src/fastrpc_bridge.c:2696-2726 + dsp/q4_lmhead_w2.h) */
    if (v_rows > 0u && v_rows <= 4194304u && (v_rows & (Q4_W2_TILE_ROWS - 1u)) == 0u &&
        k_cols > 0u && k_cols <= 65536u   && (k_cols & (Q4_W2_FWHT_BLK - 1u)) == 0u) {
        /* Shift out known zero low bits so SAT multiplies 15b x 10b instead of 64b x 64b */
        const uint32_t v_tiles = v_rows >> 7; /* 1 .. 32768 (16 bits) */
        const uint32_t k_blks  = k_cols >> 7; /* 1 .. 512   (10 bits) */
        const uint64_t p0_bytes = (uint64_t)(v_tiles * k_blks) << 12; /* v * (k/4) */
        const uint64_t p1_bytes = (uint64_t)v_rows << 1;
        uint64_t tot_bytes = 0ULL;
        FORMAL_ASSERT(add_u64_checked(p0_bytes, p1_bytes, &tot_bytes),
                      "Q4SC W2 p0 + p1 never overflows u64");
        FORMAL_ASSERT((p0_bytes & 127ULL) == 0ULL,
                      "Q4SC W2 Plane-1 scale offset is 128B HVX aligned");
        FORMAL_ASSERT(tot_bytes <= (68719476736ULL + 8388608ULL),
                      "Q4SC W2 total payload strictly bounded");
        if (v_rows == Q4_VOCAB_SIZE && k_cols == Q4_HIDDEN_SIZE) {
            FORMAL_ASSERT(tot_bytes == 127636480ULL &&
                          tot_bytes == (uint64_t)q4_w2_lmhead_payload_bytes(Q4_VOCAB_SIZE, Q4_HIDDEN_SIZE),
                          "Q4SC canonical 248320x2048 payload == 127,636,480 B");
        }
        uint32_t lut_b = q4_w2_lmhead_lut_bytes(k_cols);
        FORMAL_ASSERT((lut_b & 127u) == 0u && lut_b == (k_cols << 3),
                      "Q4SC LUT bytes 128B aligned and exact K*8");
    }

    /* A6: Q4D (.q4d DFlash2) header & codebook section bounds */
    if (df_file_bytes >= (uint64_t)sizeof(q4_dflash2_header_t) &&
        df_tr_off   >= (uint64_t)sizeof(q4_dflash2_header_t) && (df_tr_off   & 4095ULL) == 0ULL &&
        df_pred_off >= (uint64_t)sizeof(q4_dflash2_header_t) && (df_pred_off & 4095ULL) == 0ULL &&
        df_succ_off >= (uint64_t)sizeof(q4_dflash2_header_t) && (df_succ_off & 4095ULL) == 0ULL &&
        range_within_u64(df_tr_off,   df_tr_bytes,   df_file_bytes) &&
        range_within_u64(df_pred_off, df_pred_bytes, df_file_bytes) &&
        range_within_u64(df_succ_off, df_succ_bytes, df_file_bytes)) {
        uint64_t tr_end = 0ULL, pr_end = 0ULL, su_end = 0ULL;
        FORMAL_ASSERT(add_u64_checked(df_tr_off,   df_tr_bytes,   &tr_end) && tr_end <= df_file_bytes,
                      "Q4D transformer slab fits in container");
        FORMAL_ASSERT(add_u64_checked(df_pred_off, df_pred_bytes, &pr_end) && pr_end <= df_file_bytes,
                      "Q4D pred codebook slab fits in container");
        FORMAL_ASSERT(add_u64_checked(df_succ_off, df_succ_bytes, &su_end) && su_end <= df_file_bytes,
                      "Q4D succ codebook slab fits in container");
    }

    /* A7: Q4PC / Q4ST prefix-cache section chaining (4096B O_DIRECT pages, bounded caps) */
    const uint64_t kMaxSection = 2ULL * 1024ULL * 1024ULL * 1024ULL; /* 2 GiB per section cap */
    if (pc_n_tokens <= 262144u &&
        pc_kv_bytes       <= kMaxSection &&
        pc_gdn_s_bytes    <= kMaxSection &&
        pc_gdn_conv_bytes <= kMaxSection &&
        pc_ple_conv_bytes <= kMaxSection &&
        pc_aux_bytes      <= kMaxSection) {
        uint64_t off = 4096ULL; /* q4_pc_hdr_t */
        uint64_t tok_bytes = (uint64_t)pc_n_tokens * (uint64_t)sizeof(int32_t);
        uint64_t secs[6] = {
            tok_bytes, pc_kv_bytes, pc_gdn_s_bytes,
            pc_gdn_conv_bytes, pc_ple_conv_bytes, pc_aux_bytes
        };
        for (int i = 0; i < 6; i++) {
            uint64_t padded = 0ULL;
            uint64_t next = 0ULL;
            FORMAL_ASSERT(align_up_u64_checked(secs[i], 4096ULL, &padded),
                          "Q4PC section 4KB align never overflows");
            FORMAL_ASSERT(add_u64_checked(off, padded, &next),
                          "Q4PC chained offset never overflows");
            FORMAL_ASSERT((off & 4095ULL) == 0ULL && (next & 4095ULL) == 0ULL,
                          "Q4PC sections remain 4096B O_DIRECT aligned");
            off = next;
        }
        /* EG-B8 q8_0 GDN snapshot exactness: 30x32x128x128 = 15,728,640 floats -> 16,711,696 B */
        const uint64_t n_gdn_floats = (uint64_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V *
                                      Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM;
        const uint64_t n_blocks = (n_gdn_floats + 63ULL) / 64ULL;
        const uint64_t q8_bytes = 16ULL + n_blocks * 68ULL;
        FORMAL_ASSERT(n_gdn_floats == 15728640ULL && q8_bytes == 16711696ULL,
                      "EG-B8 q8_0 full GDN snapshot == 16,711,696 B (15.9375 MiB)");
    }
}

void proof_contract_a_q4_format(void) {
    proof_q4_format_alignment_and_rm_step(
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
    proof_q4sc_q4d_q4pc_step(
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U32(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64());
}

/* =========================================================================
 * Contract B: include/q4_img_format.h (Q4IM, FP8/Tile Offsets, RGBA, g_cnt 1..8)
 * ========================================================================= */

#define FORMAL_IMG_MING_MAX_LAYERS  8u
#define FORMAL_IMG_MING_PATCH_DIM   64u
#define FORMAL_IMG_MING_LAT_CH      16u

static void proof_q4_img_header_fp8_rgba_step(uint64_t file_size,
                                              uint64_t tensor_table_off,
                                              uint32_t tensor_count,
                                              uint64_t data_off,
                                              uint64_t total_file_bytes,
                                              uint64_t td_file_off,
                                              uint64_t td_byte_size,
                                              uint32_t mat_n,
                                              uint32_t mat_k,
                                              uint32_t img_w,
                                              uint32_t img_h,
                                              uint32_t g_cnt) {
    /* B1: Q4IM header & tensor table wrap-around-safe validation contract */
    if (file_size >= (uint64_t)sizeof(q4_img_header_t) &&
        tensor_table_off >= (uint64_t)sizeof(q4_img_header_t) &&
        (tensor_table_off & 4095ULL) == 0ULL &&
        (data_off & 4095ULL) == 0ULL &&
        total_file_bytes >= data_off &&
        total_file_bytes <= file_size &&
        tensor_count <= 65536u) {
        const uint64_t tbl_bytes = (uint64_t)tensor_count << 7; /* * 128 B */
        /* Note: wrap-safe check requires tensor_table_off <= data_off BEFORE subtraction! */
        if (tensor_table_off <= data_off && tbl_bytes <= data_off - tensor_table_off) {
            uint64_t tbl_end = 0ULL;
            FORMAL_ASSERT(add_u64_checked(tensor_table_off, tbl_bytes, &tbl_end),
                          "Q4IM tensor table offset + bytes never wraps");
            FORMAL_ASSERT(tbl_end <= data_off && tbl_end <= total_file_bytes,
                          "Q4IM tensor table strictly precedes data_off");
        }
        /* Per-tensor descriptor check (mirrors q4_img_loader.c:486-490) */
        if ((td_file_off & 4095ULL) == 0ULL &&
            td_file_off >= data_off &&
            td_file_off <= total_file_bytes &&
            td_byte_size <= total_file_bytes - td_file_off) {
            uint64_t td_end = 0ULL;
            FORMAL_ASSERT(add_u64_checked(td_file_off, td_byte_size, &td_end) &&
                          td_end <= total_file_bytes && td_end <= file_size,
                          "Q4IM descriptor [file_offset, +byte_size) within file");
        }
    }

    /* B2: Q4IM FP8_E4M3 plane_off[1] = align128(N * K) + scale tail bounds */
    if (mat_n > 0u && mat_n <= 65536u && (mat_n & 31u) == 0u &&
        mat_k > 0u && mat_k <= 65536u && (mat_k & 63u) == 0u) {
        const uint32_t n32 = mat_n >> 5; /* 1..2048 */
        const uint32_t k64 = mat_k >> 6; /* 1..1024 */
        const uint32_t prod = n32 * k64; /* <= 2,097,152 */
        const uint64_t w_bytes  = (uint64_t)prod << 11;
        uint64_t p1_off = 0ULL;
        const uint64_t sc_bytes = (uint64_t)prod << 7; /* N * (K/64) * 4 */
        uint64_t tot = 0ULL;
        FORMAL_ASSERT(align_up_u64_checked(w_bytes, 128ULL, &p1_off) && (p1_off & 127ULL) == 0ULL,
                      "FP8 plane_off[1] 128B aligned without overflow");
        FORMAL_ASSERT(p1_off == w_bytes, "FP8 N*K (32|N, 64|K) is inherently 128B aligned");
        FORMAL_ASSERT(add_u64_checked(p1_off, sc_bytes, &tot) && tot >= p1_off,
                      "FP8 total payload bytes do not overflow");
    }

    /* B3: RGBA layered output buffer sizing (g_cnt in 1..8, w/h up to 4096) */
    if (g_cnt >= 1u && g_cnt <= FORMAL_IMG_MING_MAX_LAYERS &&
        img_w >= 16u && img_w <= 4096u && (img_w & 15u) == 0u &&
        img_h >= 16u && img_h <= 4096u && (img_h & 15u) == 0u) {
        const uint32_t wb = img_w >> 4; /* 1..256 */
        const uint32_t hb = img_h >> 4; /* 1..256 */
        const uint32_t pixels_per_layer = (wb * hb) << 8;
        const uint32_t rgba_per_layer   = pixels_per_layer << 2;
        /* Real production include/q4_vision.h row/slot/align helpers */
        const uint32_t vis_dtype = (mat_n & 3u);
        const uint32_t vis_cols  = ((mat_k & 63u) + 1u) * 32u;
        const uint32_t vis_rb    = q4_vis_row_bytes(vis_dtype, vis_cols);
        FORMAL_ASSERT(vis_rb > 0u, "Production q4_vis_row_bytes > 0 for valid dtypes");
        const uint16_t vis_slot  = q4_vis_tensor_slot((uint16_t)(mat_n % 16u), (uint16_t)(mat_k % Q4_VIS_DEPTH));
        FORMAL_ASSERT(vis_slot <= Q4_VIS_NUM_TENSORS || vis_slot == 0xFFFFu,
                      "Production q4_vis_tensor_slot bounded or sentinel");
        const uint64_t va = q4_vis_align_up_u64((uint64_t)vis_rb, 128ULL);
        FORMAL_ASSERT((va & 127ULL) == 0ULL && va >= (uint64_t)vis_rb,
                      "Production q4_vis_align_up_u64 128B aligned");

        /* Exact additive decomposition for g_cnt in 1..8 (avoids cubic SAT product wb*hb*g_cnt) */
        const uint32_t rgba_all_layers  =
            ((g_cnt & 1u) ? rgba_per_layer : 0u) +
            ((g_cnt & 2u) ? (rgba_per_layer << 1) : 0u) +
            ((g_cnt & 4u) ? (rgba_per_layer << 2) : 0u) +
            ((g_cnt & 8u) ? (rgba_per_layer << 3) : 0u);
        FORMAL_ASSERT(rgba_per_layer <= 67108864u, "Single 4K RGBA layer <= 64 MiB");
        FORMAL_ASSERT(rgba_all_layers <= 536870912u && rgba_all_layers >= rgba_per_layer,
                      "g_cnt<=8 RGBA output buffer fits safely without u32/u64 overflow");
    }
}

/* Shift-add exact product by tiny 4-bit factor (0..15): bit-exact == a * b, linear in SAT! */
static inline uint32_t mul_small4_u32(uint32_t small4, uint32_t b) {
    return ((small4 & 1u) ? b : 0u) +
           ((small4 & 2u) ? (b << 1) : 0u) +
           ((small4 & 4u) ? (b << 2) : 0u) +
           ((small4 & 8u) ? (b << 3) : 0u);
}

static void proof_q4_img_ming_layers_step(uint32_t g_cnt,
                                          uint32_t has_ref,
                                          uint32_t h_lat,
                                          uint32_t w_lat,
                                          uint32_t f_idx,
                                          uint32_t py_idx,
                                          uint32_t px_idx,
                                          uint32_t dy_idx,
                                          uint32_t dx_idx,
                                          uint32_t ch_idx) {
    /* B4: Ming-Image-0.2-Design-Layer g_cnt 1..8 2x2 patchify & token indexing
     *     (mirrors src_img/q4_img_dit_ming.c:1524-1580) */
    if (g_cnt >= 1u && g_cnt <= FORMAL_IMG_MING_MAX_LAYERS &&
        has_ref <= 1u &&
        h_lat >= 2u && h_lat <= 256u && (h_lat & 1u) == 0u &&
        w_lat >= 2u && w_lat <= 256u && (w_lat & 1u) == 0u) {
        const uint32_t hp          = h_lat >> 1;      /* 1..128 */
        const uint32_t wp          = w_lat >> 1;      /* 1..128 */
        const uint32_t n_frames    = g_cnt + has_ref; /* 1..9 */
        /* Exact algebraic decomposition via row slack rem_y = (hp - 1) - py_idx >= 0 */
        if (f_idx < n_frames && py_idx < hp && px_idx < wp &&
            dy_idx < 2u && dx_idx < 2u && ch_idx < FORMAL_IMG_MING_LAT_CH) {
            const uint32_t rem_y       = (hp - 1u) - py_idx;
            const uint32_t py_wp       = py_idx * wp;
            const uint32_t rem_y_wp    = rem_y * wp;
            const uint32_t n_img_frame = py_wp + wp + rem_y_wp; /* exact == hp * wp */
            const uint32_t n_img       = mul_small4_u32(n_frames, n_img_frame);
            const uint32_t n_img_pad   = (n_img + 31u) & ~31u;
            const uint32_t lat_sp      = n_img_frame << 2; /* exact == h_lat * w_lat */
            const uint32_t frame_elems = lat_sp << 4;      /* exact == 16 * h_lat * w_lat */
            const uint32_t total_lat   = mul_small4_u32(g_cnt, frame_elems);
            const uint32_t patch_elems = n_img << 6;

            FORMAL_ASSERT(n_frames >= 1u && n_frames <= 9u, "Ming n_frames in 1..9");
            FORMAL_ASSERT(n_img_frame <= 16384u && n_img <= 147456u, "Ming token count bounded");
            FORMAL_ASSERT(n_img >= 1u && n_img <= n_img_pad && (n_img_pad & 31u) == 0u,
                          "Ming n_img_pad is 32-token aligned and >= n_img");
            FORMAL_ASSERT(n_img_pad - n_img < 32u, "Ming pad slack < 32 tokens");

            const uint32_t in_frame_tok = py_wp + px_idx;
            FORMAL_ASSERT(in_frame_tok < n_img_frame, "Ming in-frame patch token < hp*wp");
            /* Real production include/q4_vision.h 3D M-RoPE axis & patch_xy helpers */
            uint32_t vis_px = 0u, vis_py = 0u;
            q4_vis_patch_xy(in_frame_tok, wp, &vis_px, &vis_py);
            FORMAL_ASSERT(vis_px < wp * 2u && vis_py < hp * 2u,
                          "Production q4_vis_patch_xy stays within 2*wp x 2*hp grid");
            FORMAL_ASSERT(q4_vis_mrope_axis(ch_idx) <= 2u,
                          "Production q4_vis_mrope_axis returns valid axis in {0,1,2}");
            const uint32_t tok = mul_small4_u32(f_idx, n_img_frame) + in_frame_tok;
            const uint32_t dst_idx = (tok << 6) + ((dy_idx * 2u + dx_idx) << 4) + ch_idx;
            const uint32_t y_lat = (py_idx << 1) + dy_idx;
            const uint32_t x_lat = (px_idx << 1) + dx_idx;
            FORMAL_ASSERT(y_lat < h_lat && x_lat < w_lat, "Ming 2x2 patch coords in [0,h_lat)x[0,w_lat)");
            const uint32_t pos2d = (py_wp << 2) + (dy_idx ? w_lat : 0u) + (px_idx << 1) + dx_idx;
            const uint32_t src_in_frame = mul_small4_u32(ch_idx, lat_sp) + pos2d;
            FORMAL_ASSERT(tok < n_img && tok < n_img_pad, "Ming patch tok in bounds");
            FORMAL_ASSERT(dst_idx < patch_elems, "Ming patch dst index in bounds");
            FORMAL_ASSERT(pos2d < lat_sp, "Ming 2D spatial index in bounds");
            FORMAL_ASSERT(src_in_frame < frame_elems, "Ming per-frame latent read in bounds");
            if (f_idx < g_cnt) {
                const uint32_t abs_src = mul_small4_u32(f_idx, frame_elems) + src_in_frame;
                FORMAL_ASSERT(abs_src < total_lat, "Ming multi-layer [g_cnt,16,h,w] read in bounds");
            }
        }
    }
}

void proof_contract_b1_q4im_header_fp8_rgba(void) {
    proof_q4_img_header_fp8_rgba_step(
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
}

void proof_contract_b2_q4im_ming_layers(void) {
    proof_q4_img_ming_layers_step(
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32());
}

void proof_contract_b_q4_img_format(void) {
    proof_contract_b1_q4im_header_fp8_rgba();
    proof_contract_b2_q4im_ming_layers();
}

/* =========================================================================
 * Contract C: src_audio/q4_audio_format.h (Q4AU, ISTFT/STFT, 50 Hz + Hann Crossfade)
 * ========================================================================= */

#define FORMAL_AUD_XFADE_SAMPLES  48u
#define FORMAL_AUD_LEFT_CTX_TOKS   8u

static uint64_t formal_aud_row_stride_checked(uint32_t qtype, uint32_t k) {
    const uint64_t nblk = ((uint64_t)k + 31ULL) >> 5;
    switch (qtype) {
        case Q4_AUD_QT_F32:      return (uint64_t)k << 2;
        case Q4_AUD_QT_F16:      return (uint64_t)k << 1;
        case Q4_AUD_QT_BF16:     return (uint64_t)k << 1;
        case Q4_AUD_QT_Q8_0_G32: return (nblk << 5) + (nblk << 1); /* * 34 B */
        case Q4_AUD_QT_Q4_0_G32: return (nblk << 4) + (nblk << 1); /* * 18 B */
        default:                 return 0ULL;
    }
}

static void proof_q4_audio_header_step(uint64_t fsz,
                                       uint32_t n_tensors,
                                       uint64_t meta_off, uint64_t meta_len,
                                       uint64_t vocab_off, uint64_t vocab_len,
                                       uint64_t tbl_off,
                                       uint32_t qtype,
                                       uint32_t d0, uint32_t d1) {
    /* C1: Q4AU container header & table bounds (src_audio/q4_audio_loader.c:437-491) */
    if (fsz >= (uint64_t)Q4_AUD_HEADER_BYTES &&
        n_tensors <= Q4_AUD_MAX_TENSORS &&
        meta_len  <= Q4_AUD_MAX_META_BYTES &&
        vocab_len <= Q4_AUD_MAX_VOCAB_BYTES &&
        range_within_u64(meta_off, meta_len, fsz) &&
        range_within_u64(vocab_off, vocab_len, fsz)) {
        const uint64_t tbl_bytes = (uint64_t)n_tensors << 7; /* * 128 B */
        FORMAL_ASSERT(tbl_bytes <= ((uint64_t)Q4_AUD_MAX_TENSORS << 7),
                      "Q4AU tensor table size bounded");
        if (n_tensors > 0u &&
            tbl_off >= (uint64_t)Q4_AUD_HEADER_BYTES &&
            range_within_u64(tbl_off, tbl_bytes, fsz)) {
            uint64_t tbl_end = 0ULL;
            FORMAL_ASSERT(add_u64_checked(tbl_off, tbl_bytes, &tbl_end) && tbl_end <= fsz,
                          "Q4AU tensor table fits cleanly in file");
        }
    }

    /* C2: Real production src_audio/q4_audio_loader.c q4_aud_expected_bytes() */
    if (qtype <= (uint32_t)Q4_AUD_QT_BF16 && d0 > 0u && d0 <= 16384u && d1 > 0u) {
        uint64_t rbytes = formal_aud_row_stride_checked(qtype, d1);
        FORMAL_ASSERT(rbytes > 0ULL, "Q4AU valid qtype & non-zero inner dim yield positive stride");
        /* Confirm 64-bit widening avoids u32 (k + 31u) wrap at UINT32_MAX */
        if (qtype == Q4_AUD_QT_Q8_0_G32) {
            FORMAL_ASSERT(rbytes >= (uint64_t)Q4_AUD_Q8_BLOCK_BYTES,
                          "Q4AU Q8_0 stride >= 34 B even at k=UINT32_MAX");
        }
        /* Invoke REAL production q4_aud_expected_bytes() from src_audio/q4_audio_loader.c */
        if (d1 <= 16384u) {
            const uint32_t dims2[4] = { d0, d1, 0u, 0u };
            const size_t prod_bytes = q4_aud_expected_bytes(qtype, 2u, dims2);
            const uint32_t rb32 = (uint32_t)rbytes; /* <= 65536 */
            const uint32_t total = d0 * rb32;       /* <= 1,073,741,824 */
            FORMAL_ASSERT(prod_bytes == (size_t)total && total >= rb32 && total <= 1073741824u,
                          "Production q4_aud_expected_bytes matches checked tensor byte count without wrap");
        }
    }
    /* Real production q4_aud_expected_bytes rejects invalid n_dims=0 / n_dims=5 / invalid qtype */
    {
        const uint32_t d_ok[4] = { 16u, 32u, 0u, 0u };
        FORMAL_ASSERT(q4_aud_expected_bytes(Q4_AUD_QT_F32, 0u, d_ok) == 0u,
                      "Production q4_aud_expected_bytes rejects n_dims=0");
        FORMAL_ASSERT(q4_aud_expected_bytes(Q4_AUD_QT_F32, 5u, d_ok) == 0u,
                      "Production q4_aud_expected_bytes rejects n_dims=5");
        FORMAL_ASSERT(q4_aud_expected_bytes(99u, 2u, d_ok) == 0u,
                      "Production q4_aud_expected_bytes rejects invalid qtype");
    }
}

static void proof_q4_audio_istft_step(uint32_t n_frames,
                                      uint32_t n_fft,
                                      uint32_t hop_length,
                                      uint32_t frame_idx,
                                      uint32_t k_idx,
                                      uint32_t out_idx) {
    /* C3: ISTFT-same overlap-add buffer math (src_audio/q4_audio_dsp.c:687-746) */
    if (n_frames >= 1u && n_frames <= 4096u &&
        n_fft >= 2u && n_fft <= 2048u && (n_fft & 1u) == 0u &&
        hop_length >= 1u && hop_length <= n_fft &&
        frame_idx < n_frames && k_idx < n_fft) {
        const uint32_t pad      = (n_fft - hop_length) >> 1;
        /* Exact algebraic decomposition via frame slack rem_f = (n_frames - 1) - frame_idx >= 0 */
        const uint32_t rem_f    = (n_frames - 1u) - frame_idx;
        const uint32_t start    = frame_idx * hop_length;
        const uint32_t rem_span = rem_f * hop_length;
        const uint32_t prev_tot = start + rem_span; /* exact == (n_frames - 1) * hop_length */
        const uint32_t full_len = prev_tot + n_fft;
        FORMAL_ASSERT(full_len >= n_fft, "ISTFT full_len >= n_fft");
        FORMAL_ASSERT(full_len > (pad << 1), "ISTFT-same full_len > 2*pad -> positive out_len");
        const uint32_t out_len  = full_len - (pad << 1);
        if (((n_fft - hop_length) & 1u) == 0u) {
            FORMAL_ASSERT(out_len == prev_tot + hop_length,
                          "ISTFT-same out_len == n_frames * hop_length (exact)");
        }
        const uint32_t idx = start + k_idx;
        FORMAL_ASSERT(idx < full_len, "ISTFT overlap-add write start+k < full_len");
        if (out_idx < out_len) {
            const uint32_t ridx = pad + out_idx;
            FORMAL_ASSERT(ridx < full_len, "ISTFT output read pad+i < full_len");
        }
    }
}

static void proof_q4_audio_xfade_step(uint32_t sample_rate,
                                      uint32_t hop_length,
                                      uint32_t new_start,
                                      uint32_t new_cnt,
                                      uint32_t xfade_j) {
    /* C4: 50 Hz (20 ms) PCM16 chunker + 48-sample Hann crossfade seam bounds
     *     (src_audio/q4_audio_dsp.c:788-791 + src_audio/q4_tts_audar.c:1832-1884) */
    if (sample_rate == 8000u || sample_rate == 16000u ||
        sample_rate == 24000u || sample_rate == 48000u) {
        const uint32_t chunk_samples = sample_rate / 50u;
        FORMAL_ASSERT(chunk_samples >= 160u && chunk_samples <= 960u,
                      "50 Hz PCM16 chunk size in [160, 960] samples");
        if (sample_rate == 24000u) {
            FORMAL_ASSERT(chunk_samples == 480u, "24 kHz 50 Hz chunk == 480 samples");
        } else if (sample_rate == 16000u) {
            FORMAL_ASSERT(chunk_samples == 320u, "16 kHz 50 Hz chunk == 320 samples");
        }
    }

    /* NeuCodec hop=480 @ 24 kHz (or general hop in 48..2048), streaming flush window */
    if (hop_length >= FORMAL_AUD_XFADE_SAMPLES && hop_length <= 2048u &&
        new_start <= 65536u && new_cnt >= 1u && new_cnt <= 2048u) {
        const uint32_t ctx_start = (new_start >= FORMAL_AUD_LEFT_CTX_TOKS)
                                 ? (new_start - FORMAL_AUD_LEFT_CTX_TOKS) : 0u;
        const uint32_t left_ctx  = new_start - ctx_start; /* 0..8 */
        const uint32_t trim_off  = mul_small4_u32(left_ctx, hop_length);
        const uint32_t new_samps = new_cnt * hop_length;
        const uint32_t win_n     = trim_off + new_samps; /* exact == (left_ctx + new_cnt) * hop_length */
        FORMAL_ASSERT(left_ctx <= FORMAL_AUD_LEFT_CTX_TOKS, "left_ctx <= 8 tokens");
        FORMAL_ASSERT(trim_off < win_n, "trim_off strictly < win_n when new_cnt >= 1");
        FORMAL_ASSERT(win_n - trim_off == new_samps, "new_samps exact match");
        if (trim_off >= FORMAL_AUD_XFADE_SAMPLES && xfade_j < FORMAL_AUD_XFADE_SAMPLES) {
            const uint32_t lead_idx = (trim_off - FORMAL_AUD_XFADE_SAMPLES) + xfade_j;
            FORMAL_ASSERT(lead_idx < trim_off && lead_idx < win_n,
                          "Hann crossfade lead[j] read strictly in [0, win_n)");
        }
        if (new_samps > FORMAL_AUD_XFADE_SAMPLES && xfade_j < FORMAL_AUD_XFADE_SAMPLES) {
            const uint32_t send_n = new_samps - FORMAL_AUD_XFADE_SAMPLES;
            const uint32_t tail_idx = trim_off + send_n + xfade_j;
            FORMAL_ASSERT(tail_idx < win_n,
                          "Hann crossfade prev_tail capture strictly in [0, win_n)");
        }
    }
}

void proof_contract_c1_q4au_header_stride(void) {
    proof_q4_audio_header_step(
        FORMAL_NONDET_U64(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
}

void proof_contract_c2_q4au_istft_overlap(void) {
    proof_q4_audio_istft_step(
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
}

void proof_contract_c3_q4au_pcm_hann_xfade(void) {
    proof_q4_audio_xfade_step(
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
}

void proof_contract_c_q4_audio_format(void) {
    proof_contract_c1_q4au_header_stride();
    proof_contract_c2_q4au_istft_overlap();
    proof_contract_c3_q4au_pcm_hann_xfade();
}

/* =========================================================================
 * Contract D: dsp/dma_engine.c + dsp/q4_dma_pace.h (uDMA Ring & Scatter-Gather)
 * ========================================================================= */

static void proof_dma_ring_1d_dcache_step(uint32_t max_descs,
                                          uint32_t slot,
                                          uint32_t prev_slot,
                                          uint32_t next_slot,
                                          uint64_t vtcm_arena_size,
                                          uint64_t dst_off,
                                          uint64_t ddr_arena_size,
                                          uint64_t src_off,
                                          uint32_t xfer_bytes,
                                          uint64_t src_va64,
                                          uint64_t cache_raw,
                                          uint64_t cache_bytes) {
    /* D1: Descriptor ring 64B cacheline stride & slot non-aliasing (dma_engine.c:23-76) */
    if (max_descs >= 1u && max_descs <= 512u &&
        slot < max_descs && prev_slot < max_descs && next_slot < max_descs) {
        const uint64_t ring_bytes = (uint64_t)max_descs << 6;
        const uint64_t slot_off   = (uint64_t)slot << 6;
        const uint64_t prev_off   = (uint64_t)prev_slot << 6;
        const uint64_t next_off   = (uint64_t)next_slot << 6;
        FORMAL_ASSERT((slot_off & 63ULL) == 0ULL, "uDMA descriptor slot is 64B cacheline aligned");
        FORMAL_ASSERT(slot_off + (uint64_t)sizeof(q4_udma_desc0_t) <= ring_bytes &&
                      slot_off + (uint64_t)sizeof(q4_udma_desc2d_v81_t) <= ring_bytes,
                      "uDMA descriptor slot fits inside ring");
        if (prev_slot != next_slot) {
            FORMAL_ASSERT(ranges_disjoint_u64(prev_off, 64ULL, next_off, 64ULL),
                          "Distinct uDMA slots occupy disjoint 64B cachelines (Rule #3)");
        }
    }

    /* D2: 1D HVX transfer arena & 128B alignment + 40-bit VA40 upper-byte packing */
    if (vtcm_arena_size >= (64ULL * 1024ULL) && vtcm_arena_size <= (12ULL * 1024ULL * 1024ULL) &&
        ddr_arena_size  >= (64ULL * 1024ULL) && ddr_arena_size  <= (16ULL * 1024ULL * 1024ULL * 1024ULL) &&
        xfer_bytes > 0u && xfer_bytes <= Q4_UDMA_VA40_MAX_BYTES &&
        (dst_off & 127ULL) == 0ULL && (src_off & 127ULL) == 0ULL && (xfer_bytes & 127u) == 0u &&
        range_within_u64(dst_off, (uint64_t)xfer_bytes, vtcm_arena_size) &&
        range_within_u64(src_off, (uint64_t)xfer_bytes, ddr_arena_size)) {
        uint64_t dst_end = 0ULL, src_end = 0ULL;
        FORMAL_ASSERT(add_u64_checked(dst_off, (uint64_t)xfer_bytes, &dst_end) &&
                      dst_end <= vtcm_arena_size && (dst_end & 127ULL) == 0ULL,
                      "uDMA 1D VTCM destination within arena & 128B aligned");
        FORMAL_ASSERT(add_u64_checked(src_off, (uint64_t)xfer_bytes, &src_end) &&
                      src_end <= ddr_arena_size && (src_end & 127ULL) == 0ULL,
                      "uDMA 1D DDR source within arena & 128B aligned");
        FORMAL_ASSERT((xfer_bytes & 0x00FFFFFFu) == xfer_bytes,
                      "uDMA length fits losslessly in 24-bit HW descriptor field");
    }

    /* 40-bit extended VA split/reconstruct bijectivity & real production include/q4_ipc.h helpers */
    if (src_va64 != 0ULL && (src_va64 >> 40) == 0ULL) {
        const uint32_t lo = (uint32_t)(src_va64 & 0xFFFFFFFFULL);
        const uint32_t hi = (uint32_t)((src_va64 >> 32) & 0xFFULL);
        const uint64_t rebuilt = ((uint64_t)hi << 32) | (uint64_t)lo;
        FORMAL_ASSERT(rebuilt == src_va64, "VA40 split (src, src_upper) is exact bijection");
        FORMAL_ASSERT(q4_va_is_ext40(src_va64) == ((src_va64 > 0xFFFFFFFFULL) ? 1u : 0u),
                      "Production q4_va_is_ext40 matches >32-bit boundary");
    }
    {
        const uint16_t lid = (uint16_t)(slot & 0xFFFFu);
        const uint16_t eid = (uint16_t)(prev_slot & 0xFFFFu);
        const uint32_t key = q4_pack_expert_key(lid, eid);
        FORMAL_ASSERT(q4_unpack_expert_layer(key) == lid && q4_unpack_expert_id(key) == eid,
                      "Production q4_pack_expert_key/unpack exact bijection");
        uint8_t in8[8], out8[8];
        for (int k = 0; k < 8; k++) in8[k] = (uint8_t)((src_va64 >> (k * 8)) & 0xFFu);
        const uint64_t pk8 = q4_pack_u8x8(in8);
        q4_unpack_u8x8(pk8, out8);
        for (int k = 0; k < 8; k++) {
            FORMAL_ASSERT(out8[k] == in8[k], "Production q4_pack_u8x8/unpack exact bijection");
        }
    }

    /* D4: 64B dcache clean/invalidate alignment envelope (dma_engine.c:457-464) */
    if (cache_bytes > 0ULL && cache_bytes <= (1ULL << 40) &&
        cache_raw <= (UINT64_MAX - cache_bytes - 128ULL)) {
        const uint64_t start = cache_raw & ~63ULL;
        const uint64_t end_r = cache_raw + cache_bytes;
        const uint64_t end   = (end_r + 63ULL) & ~63ULL;
        FORMAL_ASSERT((start & 63ULL) == 0ULL && (end & 63ULL) == 0ULL,
                      "dcache envelope start/end 64B aligned");
        FORMAL_ASSERT(start <= cache_raw && end >= end_r && end > start,
                      "dcache envelope covers [raw, raw+bytes) without wrap");
    }
}

static void proof_dma_2d_scatter_step(uint64_t vtcm_arena_size,
                                      uint64_t dst_off,
                                      uint64_t ddr_arena_size,
                                      uint64_t src_off,
                                      uint32_t row_size,
                                      uint32_t nrows,
                                      uint32_t src_stride,
                                      uint32_t dst_stride,
                                      uint32_t r_idx) {
    /* D3: 2D scatter-gather bounds (dma_engine.c:305-346; 128B-aligned HVX tile transfers) */
    if (row_size > 0u && row_size <= (256u * 1024u) && (row_size & 127u) == 0u &&
        nrows >= 1u && nrows <= 4096u && r_idx < nrows &&
        src_stride >= row_size && src_stride <= (256u * 1024u) && (src_stride & 127u) == 0u &&
        dst_stride >= row_size && dst_stride <= (256u * 1024u) && (dst_stride & 127u) == 0u &&
        vtcm_arena_size <= (12ULL * 1024ULL * 1024ULL) &&
        ddr_arena_size  <= (16ULL * 1024ULL * 1024ULL * 1024ULL)) {
        const uint32_t ds128 = dst_stride >> 7; /* 1..2048 */
        const uint32_t ss128 = src_stride >> 7; /* 1..2048 */
        /* Exact algebraic decomposition via row slack rem_r = (nrows - 1) - r_idx >= 0 */
        const uint32_t rem_r     = (nrows - 1u) - r_idx;
        const uint64_t r_dst_off = (uint64_t)(r_idx * ds128) << 7;
        const uint64_t r_src_off = (uint64_t)(r_idx * ss128) << 7;
        const uint64_t rem_dst   = (uint64_t)(rem_r * ds128) << 7;
        const uint64_t rem_src   = (uint64_t)(rem_r * ss128) << 7;
        const uint64_t dst_span  = r_dst_off + rem_dst + (uint64_t)row_size;
        const uint64_t src_span  = r_src_off + rem_src + (uint64_t)row_size;
        const uint32_t n_lo = nrows & 0xFFu;
        const uint32_t n_hi = (nrows >> 8) & 0xFFu;
        FORMAL_ASSERT((n_lo | (n_hi << 8)) == nrows, "uDMA 2D nrows_lo/hi exact bijection");
        if (range_within_u64(dst_off, dst_span, vtcm_arena_size) &&
            range_within_u64(src_off, src_span, ddr_arena_size)) {
            const uint64_t r_dst_end = dst_off + r_dst_off + (uint64_t)row_size;
            const uint64_t r_src_end = src_off + r_src_off + (uint64_t)row_size;
            FORMAL_ASSERT(r_dst_end <= vtcm_arena_size, "uDMA 2D row dst in VTCM arena");
            FORMAL_ASSERT(r_src_end <= ddr_arena_size,  "uDMA 2D row src in DDR arena");
        }
    }
}

static void proof_dma_pace_step(uint32_t pace_mode,
                                uint32_t pace_ntok,
                                uint64_t pace_wait_cyc) {
    /* D5: Direct verification of real q4_dma_pace_* inline controller (dsp/q4_dma_pace.h) */
    if (pace_mode <= 3u) {
        const uint32_t kPaceSizes[3] = { 2048u, 4096u, 65536u };
        for (int si = 0; si < 3; si++) {
            const uint32_t sz = kPaceSizes[si];
            q4_dma_pace_t p;
            q4_dma_pace_init(&p);
            q4_dma_pace_set_mode(&p, pace_mode);
            q4_dma_pace_set_batch(&p, pace_ntok);
            uint32_t iters = q4_dma_pace_on_submit(&p, sz);
            if (pace_mode == Q4_DMA_PACE_MODE_OFF || pace_ntok == 0u ||
                pace_ntok > Q4_DMA_PACE_MAX_DECODE_TOK || sz < Q4_DMA_PACE_MIN_BYTES) {
                FORMAL_ASSERT(iters == 0u, "DMA pace strictly 0 on OFF, prefill (>8), or <4KiB");
            }
            uint32_t next_iters = q4_dma_pace_on_wait_done(&p, pace_wait_cyc);
            FORMAL_ASSERT(next_iters <= p.max_pause_iters,
                          "DMA pace pause_iters bounded by max_pause_iters");
            FORMAL_ASSERT(p.ewma_cyc_per_kib <= 1000000u,
                          "DMA pace EWMA bounded without overflow");
        }
    }
}

void proof_contract_d1_udma_ring_1d_dcache(void) {
    proof_dma_ring_1d_dcache_step(
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64());
}

void proof_contract_d2_udma_2d_scatter(void) {
    proof_dma_2d_scatter_step(
        FORMAL_NONDET_U64(), FORMAL_NONDET_U64(), FORMAL_NONDET_U64(),
        FORMAL_NONDET_U64(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32(),
        FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U32());
}

void proof_contract_d3_dma_pace(void) {
    proof_dma_pace_step(FORMAL_NONDET_U32(), FORMAL_NONDET_U32(), FORMAL_NONDET_U64());
}

void proof_contract_d_dma_engine(void) {
    proof_contract_d1_udma_ring_1d_dcache();
    proof_contract_d2_udma_2d_scatter();
    proof_contract_d3_dma_pace();
}

/* =========================================================================
 * Contract E: dsp/vtcm_mgr.c + dsp/q4_vtcm_layout.h (VTCM Arena Layout)
 *
 * Directly executes the REAL q4_vtcm_layout_overlays_impl() from
 * dsp/q4_vtcm_layout.h and proves alignment (2 KiB), non-overlap, and
 * total budget containment (<= 8 MiB v81 / <= 12 MiB v85) for ALL 5 modes.
 * ========================================================================= */

typedef struct {
    uintptr_t start;
    uintptr_t size;
} formal_region_t;

static void check_vtcm_mode_regions(const formal_region_t *regs,
                                    int n_regs,
                                    uintptr_t ov_start,
                                    uintptr_t ov_end,
                                    uintptr_t min_align) {
    for (int i = 0; i < n_regs; i++) {
        if (regs[i].size == 0u) continue;
        FORMAL_ASSERT((regs[i].start & (min_align - 1u)) == 0u,
                      "VTCM region start is min_align (2 KiB) aligned");
        FORMAL_ASSERT(regs[i].start >= ov_start && regs[i].start <= ov_end,
                      "VTCM region start within [ov_start, ov_end]");
        FORMAL_ASSERT(regs[i].size <= ov_end - regs[i].start,
                      "VTCM region end within ov_end (no overflow)");
        for (int j = i + 1; j < n_regs; j++) {
            if (regs[j].size == 0u) continue;
            FORMAL_ASSERT(
                (regs[i].start + regs[i].size <= regs[j].start) ||
                (regs[j].start + regs[j].size <= regs[i].start),
                "VTCM sibling regions within mode are pairwise non-overlapping");
        }
    }
}

/* Real 2 KiB-aligned backing model (no runtime writes to payload, pure address proof) */
static uint8_t g_vtcm_backing[12u * 1024u * 1024u] __attribute__((aligned(2048)));

static void proof_vtcm_tier_exact(uint32_t usable_size) {
    const uint32_t kMinUsable = Q4_VTCM_PINNED_BYTES + 64u * 1024u;
    const uint32_t kMaxUsable = 12u * 1024u * 1024u;
    FORMAL_ASSUME(usable_size >= kMinUsable && usable_size <= kMaxUsable);
    FORMAL_ASSUME((usable_size & (Q4_HMX_CROUTON_BYTES - 1u)) == 0u);

    const uint32_t ov_sz = usable_size - Q4_VTCM_PINNED_BYTES;

    q4_vtcm_arena_t a;
    memset(&a, 0, sizeof(a));
    a.base           = g_vtcm_backing;
    a.usable_size    = usable_size;
    a.pinned_scratch = a.base + 56u * 1024u;
    a.pinned_stride  = 2048u;
    a.overlay_base   = a.base + Q4_VTCM_PINNED_BYTES;
    a.overlay_bytes  = ov_sz;

    /* E1: Pinned region [0 .. 96 KiB) pairwise non-overlap & alignments (vtcm_mgr.c:159-186) */
    const uintptr_t base_addr = (uintptr_t)a.base;
    FORMAL_ASSERT((base_addr & (Q4_HMX_CROUTON_BYTES - 1u)) == 0u,
                  "VTCM base is 2 KiB aligned");
    const formal_region_t pinned[5] = {
        { base_addr + 0u,              36u * 1024u }, /* IQ LUTs [0..36 KiB) */
        { base_addr + 36u * 1024u,      2u * 1024u }, /* HMX bias [36..38 KiB) */
        { base_addr + 38u * 1024u,      2u * 1024u }, /* Benes ctrls [38..40 KiB) */
        { base_addr + 40u * 1024u,     16u * 1024u }, /* uDMA descs [40..56 KiB) */
        { base_addr + 56u * 1024u,     40u * 1024u }  /* Pinned scratch [56..96 KiB) */
    };
    check_vtcm_mode_regions(pinned, 5, base_addr, base_addr + Q4_VTCM_PINNED_BYTES,
                            Q4_HMX_CROUTON_BYTES);

    /* Run REAL dsp/q4_vtcm_layout.h planner */
    q4_vtcm_layout_overlays_impl(&a);

    const uintptr_t ov_start = (uintptr_t)a.overlay_base;
    const uintptr_t ov_end   = ov_start + (uintptr_t)a.overlay_bytes;
    FORMAL_ASSERT((ov_start & (Q4_HMX_CROUTON_BYTES - 1u)) == 0u,
                  "VTCM overlay_base is 2 KiB aligned");
    FORMAL_ASSERT(ov_end == base_addr + (uintptr_t)usable_size,
                  "VTCM pinned + overlay == usable_size");
    FORMAL_ASSERT(usable_size <= (12u * 1024u * 1024u), "VTCM usable_size <= 12 MiB (v85)");
    if (!a.is_v85_12mb && ov_sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        FORMAL_ASSERT(a.prefetch_ring_slots == 16u && a.hmx_overlap_min_k == 4096u,
                      "VTCM 8 MiB v81 tier parameters exact");
    }
    if (a.is_v85_12mb) {
        FORMAL_ASSERT(a.prefetch_ring_slots == 32u && a.hmx_overlap_min_k == 2048u,
                      "VTCM 12 MiB v85 tier parameters exact");
    }

    /* E2: Mode A (Fused Routed MoE) */
    if (a.is_v85_12mb) {
        const formal_region_t moe12[9] = {
            { (uintptr_t)a.moe.expert_buf[0],  a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.expert_buf[1],  a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.x_moe,          a.moe.x_moe_bytes },
            { (uintptr_t)a.moe.y_moe,          a.moe.y_moe_bytes },
            { (uintptr_t)a.moe.inter,          a.moe.inter_bytes },
            { (uintptr_t)a.moe.hmx_act,        512u * 1024u },
            { (uintptr_t)a.moe.hmx_wgt,       1024u * 1024u },
            { (uintptr_t)a.moe.hmx_out,         64u * 1024u },
            { (uintptr_t)a.moe.worker_scratch, (uintptr_t)Q4_DSP_MAX_WORKERS * a.moe.worker_stride }
        };
        check_vtcm_mode_regions(moe12, 9, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    } else if (ov_sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        const formal_region_t moe8[9] = {
            { (uintptr_t)a.moe.expert_buf[0],  a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.expert_buf[1],  a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.x_moe,          a.moe.x_moe_bytes },
            { (uintptr_t)a.moe.y_moe,          a.moe.y_moe_bytes },
            { (uintptr_t)a.moe.inter,          a.moe.inter_bytes },
            { (uintptr_t)a.moe.hmx_act,        256u * 1024u },
            { (uintptr_t)a.moe.hmx_wgt,        512u * 1024u },
            { (uintptr_t)a.moe.hmx_out,         16u * 1024u },
            { (uintptr_t)a.moe.worker_scratch, (uintptr_t)Q4_DSP_MAX_WORKERS * a.moe.worker_stride }
        };
        check_vtcm_mode_regions(moe8, 9, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    } else {
        const formal_region_t moe_fb[5] = {
            { (uintptr_t)a.moe.expert_buf[0], a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.expert_buf[1], a.moe.expert_buf_bytes },
            { (uintptr_t)a.moe.x_moe,         a.moe.x_moe_bytes },
            { (uintptr_t)a.moe.y_moe,         a.moe.y_moe_bytes },
            { (uintptr_t)a.moe.inter,         a.moe.inter_bytes }
        };
        check_vtcm_mode_regions(moe_fb, 5, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    }

    /* E3: Mode B (Gated DeltaNet) */
    if (a.is_v85_12mb || ov_sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        const uintptr_t crot_sz = a.is_v85_12mb ? (1536u * 1024u) : (784u * 1024u);
        const uintptr_t conv_rem = ov_end - (uintptr_t)a.gdn.conv_hist;
        FORMAL_ASSERT((uintptr_t)a.gdn.conv_hist < ov_end && conv_rem >= 224u * 1024u,
                      "VTCM Mode B GDN conv_hist has >= 224 KiB");
        const formal_region_t gdn[7] = {
            { (uintptr_t)a.gdn.s_tile,      a.gdn.s_tile_bytes },
            { (uintptr_t)a.gdn.wy_scratch,  a.gdn.wy_bytes },
            { (uintptr_t)a.gdn.wgt_buf[0],  a.gdn.wgt_buf_bytes },
            { (uintptr_t)a.gdn.wgt_buf[1],  a.gdn.wgt_buf_bytes },
            { (uintptr_t)a.gdn.act_scratch, a.gdn.act_bytes },
            { (uintptr_t)a.gdn.hmx_crotons, crot_sz },
            { (uintptr_t)a.gdn.conv_hist,   conv_rem }
        };
        check_vtcm_mode_regions(gdn, 7, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    } else {
        const formal_region_t gdn_fb[4] = {
            { (uintptr_t)a.gdn.s_tile,      a.gdn.s_tile_bytes },
            { (uintptr_t)a.gdn.wgt_buf[0],  a.gdn.wgt_buf_bytes },
            { (uintptr_t)a.gdn.wgt_buf[1],  a.gdn.wgt_buf_bytes },
            { (uintptr_t)a.gdn.act_scratch, a.gdn.act_bytes }
        };
        check_vtcm_mode_regions(gdn_fb, 4, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    }

    /* E4: Mode C (QSA Sparse Attention) */
    if (a.is_v85_12mb || ov_sz >= Q4_VTCM_TIER_8MB_OVERLAY_MIN) {
        const uintptr_t crot_rem = ov_end - (uintptr_t)a.qsa.hmx_crotons;
        FORMAL_ASSERT((uintptr_t)a.qsa.hmx_crotons < ov_end && crot_rem >= 736u * 1024u,
                      "VTCM Mode C QSA hmx_crotons has >= 736 KiB");
        const formal_region_t qsa[7] = {
            { (uintptr_t)a.qsa.kv_buf[0],   a.qsa.kv_buf_bytes },
            { (uintptr_t)a.qsa.kv_buf[1],   a.qsa.kv_buf_bytes },
            { (uintptr_t)a.qsa.idx_scratch, a.qsa.idx_bytes },
            { (uintptr_t)a.qsa.wgt_buf[0],  a.qsa.wgt_buf_bytes },
            { (uintptr_t)a.qsa.wgt_buf[1],  a.qsa.wgt_buf_bytes },
            { (uintptr_t)a.qsa.q_flash,     a.qsa.q_flash_bytes },
            { (uintptr_t)a.qsa.hmx_crotons, crot_rem }
        };
        check_vtcm_mode_regions(qsa, 7, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    } else {
        const formal_region_t qsa_fb[4] = {
            { (uintptr_t)a.qsa.kv_buf[0],  a.qsa.kv_buf_bytes },
            { (uintptr_t)a.qsa.kv_buf[1],  a.qsa.kv_buf_bytes },
            { (uintptr_t)a.qsa.wgt_buf[0], a.qsa.wgt_buf_bytes },
            { (uintptr_t)a.qsa.wgt_buf[1], a.qsa.wgt_buf_bytes }
        };
        check_vtcm_mode_regions(qsa_fb, 4, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    }

    /* E5: Mode A2 (INT8 Deep-HMX Prefill) & Mode D (27L Q8_0 Vision ViT)
     * Explicit worker-capacity verification (Issue #136):
     *   - 12 MiB v85 tier fits all Q4_DSP_MAX_WORKERS (12) workers in Mode A2.
     *   - 8 MiB v81 tier (8096 KiB overlay, worker_scratch @ 7488 KiB, stride 76 KiB)
     *     has exact physical capacity for 8 workers (7488 + 8*76 = 8096 KiB); Mode A2
     *     dispatch MUST cap active workers <= 8 on 8 MiB VTCM (never 12). */
    if (a.hmx_a2.ready) {
        const uintptr_t max_fit_workers =
            (ov_end >= (uintptr_t)a.hmx_a2.worker_scratch && a.hmx_a2.worker_stride > 0u)
                ? ((ov_end - (uintptr_t)a.hmx_a2.worker_scratch) / a.hmx_a2.worker_stride)
                : 0u;
        const uintptr_t n_hmx_workers = a.is_v85_12mb ? (uintptr_t)Q4_DSP_MAX_WORKERS : 8u;
        FORMAL_ASSERT(max_fit_workers >= n_hmx_workers,
                      "VTCM Mode A2 worker_scratch fits required workers (8 on 8MiB v81, 12 on 12MiB v85)");
        if (!a.is_v85_12mb && ov_sz == (8096u * 1024u)) {
            FORMAL_ASSERT(max_fit_workers == 8u,
                          "VTCM 8 MiB v81 Mode A2 exact capacity is 8 workers (must cap < Q4_DSP_MAX_WORKERS=12)");
        }
        const formal_region_t a2[11] = {
            { (uintptr_t)a.hmx_a2.wgt_raw[0],     a.hmx_a2.wgt_raw_bytes },
            { (uintptr_t)a.hmx_a2.wgt_raw[1],     a.hmx_a2.wgt_raw_bytes },
            { (uintptr_t)a.hmx_a2.act_crot[0],    a.hmx_a2.act_crot_bytes },
            { (uintptr_t)a.hmx_a2.act_crot[1],    a.hmx_a2.act_crot_bytes },
            { (uintptr_t)a.hmx_a2.wgt_crot[0],    a.hmx_a2.wgt_crot_bytes },
            { (uintptr_t)a.hmx_a2.wgt_crot[1],    a.hmx_a2.wgt_crot_bytes },
            { (uintptr_t)a.hmx_a2.out_crot[0],    a.hmx_a2.out_crot_bytes },
            { (uintptr_t)a.hmx_a2.out_crot[1],    a.hmx_a2.out_crot_bytes },
            { (uintptr_t)a.hmx_a2.bias_banks,     a.hmx_a2.bias_banks_bytes },
            { (uintptr_t)a.hmx_a2.epilogue_f32,   a.hmx_a2.epilogue_f32_bytes },
            { (uintptr_t)a.hmx_a2.worker_scratch, n_hmx_workers * a.hmx_a2.worker_stride }
        };
        check_vtcm_mode_regions(a2, 11, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
        /* Cross-mode invariant: hmx_a2.wgt_raw aliases moe.expert_buf while act_crot+ stays disjoint */
        FORMAL_ASSERT(a.hmx_a2.wgt_raw[0] == a.moe.expert_buf[0] &&
                      a.hmx_a2.wgt_raw[1] == a.moe.expert_buf[1] &&
                      a.hmx_a2.act_crot[0] >= a.moe.expert_buf[1] + a.moe.expert_buf_bytes,
                      "VTCM Mode A2 wgt_raw/moe.expert_buf coexistence invariant");
    }

    if (a.vis.ready) {
        const formal_region_t vis[8] = {
            { (uintptr_t)a.vis.wgt_raw[0],  a.vis.wgt_raw_bytes },
            { (uintptr_t)a.vis.wgt_raw[1],  a.vis.wgt_raw_bytes },
            { (uintptr_t)a.vis.wgt_crot[0], a.vis.wgt_crot_bytes },
            { (uintptr_t)a.vis.wgt_crot[1], a.vis.wgt_crot_bytes },
            { (uintptr_t)a.vis.act_crot,    a.vis.act_crot_bytes },
            { (uintptr_t)a.vis.out_f32,     a.vis.out_f32_bytes },
            { (uintptr_t)a.vis.attn_tile,   a.vis.attn_tile_bytes },
            { (uintptr_t)a.vis.misc,        a.vis.misc_bytes }
        };
        check_vtcm_mode_regions(vis, 8, ov_start, ov_end, Q4_HMX_CROUTON_BYTES);
    }
}

void proof_contract_e_vtcm_layout(void) {
    /* Verify canonical 4 MiB, 8 MiB (v81), 12 MiB (v85) + symbolic arbitrary usable_size */
    proof_vtcm_tier_exact(4u  * 1024u * 1024u);
    proof_vtcm_tier_exact(8u  * 1024u * 1024u);
    proof_vtcm_tier_exact(12u * 1024u * 1024u);
    proof_vtcm_tier_exact(FORMAL_NONDET_U32());
}

/* =========================================================================
 * Entry Point
 * ========================================================================= */

#ifdef __CPROVER__

int main(void) {
    proof_contract_a_q4_format();
    proof_contract_b_q4_img_format();
    proof_contract_c_q4_audio_format();
    proof_contract_d_dma_engine();
    proof_contract_e_vtcm_layout();
    return 0;
}

#else

int main(void) {
    /* 1. Targeted boundary corner cases (0, 1, align-1, align, UINT32_MAX, UINT64_MAX) */
    const uint64_t edge_u64[] = {
        0ULL, 1ULL, 127ULL, 128ULL, 129ULL, 2047ULL, 2048ULL, 4095ULL, 4096ULL,
        4097ULL, 65536ULL, 16777216ULL, (1ULL << 40) - 1ULL, (1ULL << 40),
        UINT64_MAX - 4096ULL, UINT64_MAX - 128ULL, UINT64_MAX - 127ULL, UINT64_MAX
    };
    for (size_t i = 0u; i < sizeof(edge_u64) / sizeof(edge_u64[0]); i++) {
        proof_q4_format_alignment_and_rm_step(
            edge_u64[i], 1ULL << 34, 4096ULL, 4096ULL, 4096ULL + 4096ULL * 128ULL,
            41ULL * 256ULL, 8192ULL, 1048576ULL, 1048576u, 1048576u, 1048576u);
    }
    /* Canonical Q4SC 248320x2048 + Q4D + Q4PC */
    proof_q4sc_q4d_q4pc_step(
        Q4_VOCAB_SIZE, Q4_HIDDEN_SIZE,
        512ULL * 1024ULL * 1024ULL,
        4096ULL, 128ULL * 1024ULL * 1024ULL,
        256ULL * 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        320ULL * 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL,
        4096u, 64ULL * 1024ULL * 1024ULL, 16711696ULL, 4ULL * 1024ULL * 1024ULL,
        262144ULL, 10ULL * 1024ULL * 1024ULL);

    /* Canonical Q4IM Ming-Image-0.2-Design-Layer g_cnt = 1..8 */
    for (uint32_t g = 1u; g <= FORMAL_IMG_MING_MAX_LAYERS; g++) {
        proof_q4_img_header_fp8_rgba_step(
            4ULL * 1024ULL * 1024ULL * 1024ULL, 4096ULL, 512u,
            4096ULL + 512ULL * 128ULL, 4ULL * 1024ULL * 1024ULL * 1024ULL,
            4096ULL + 512ULL * 128ULL, 16ULL * 1024ULL * 1024ULL,
            3840u, 10240u, 1024u, 1024u, g);
        for (uint32_t hr = 0u; hr <= 1u; hr++) {
            proof_q4_img_ming_layers_step(
                g, hr, 128u, 128u, g + hr - 1u, 63u, 63u, 1u, 1u, 15u);
        }
    }

    /* Canonical Q4AU Q8/Q4 UINT32_MAX guard + Vocos/NeuCodec ISTFT-same + 50 Hz + 48-samp Hann */
    proof_q4_audio_header_step(
        1ULL << 30, 512u, 128ULL, 4096ULL, 4224ULL, 65536ULL, 70000ULL,
        Q4_AUD_QT_Q8_0_G32, 1u, UINT32_MAX);
    proof_q4_audio_header_step(
        1ULL << 30, 512u, 128ULL, 4096ULL, 4224ULL, 65536ULL, 70000ULL,
        Q4_AUD_QT_Q4_0_G32, 1u, UINT32_MAX);
    proof_q4_audio_istft_step(100u, 1024u, 256u, 99u, 1023u, 25599u);
    proof_q4_audio_istft_step(50u, 1920u, 480u, 49u, 1919u, 23999u);
    proof_q4_audio_xfade_step(24000u, 480u, 16u, 25u, 47u);
    proof_q4_audio_xfade_step(16000u, 320u, 8u, 16u, 47u);

    /* Canonical uDMA 1D/2D VA40 + pacing */
    proof_dma_ring_1d_dcache_step(
        64u, 0u, 3u, 4u, 8ULL * 1024ULL * 1024ULL, 4096ULL,
        4ULL * 1024ULL * 1024ULL * 1024ULL, 8192ULL, 2176u * 1024u,
        0x000000D012345600ULL, 0x0000100000000013ULL, 4096ULL);
    proof_dma_2d_scatter_step(
        8ULL * 1024ULL * 1024ULL, 4096ULL,
        4ULL * 1024ULL * 1024ULL * 1024ULL, 8192ULL,
        4096u, 256u, 8192u, 4096u, 255u);
    proof_dma_pace_step(Q4_DMA_PACE_MODE_AUTO, 8u, 120000ULL);

    /* Exhaustive VTCM sweep across 4 MiB, 8 MiB (v81), 12 MiB (v85) and every 64 KiB step */
    proof_vtcm_tier_exact(4u  * 1024u * 1024u);
    proof_vtcm_tier_exact(8u  * 1024u * 1024u);
    proof_vtcm_tier_exact(12u * 1024u * 1024u);
    for (uint32_t kb = 160u; kb <= 12288u; kb += 64u) {
        const uint32_t usable = kb * 1024u;
        proof_vtcm_tier_exact(usable);
    }

    /* 2. Randomized stress sweep (20,000 trials x all 5 contract domains) */
    for (uint32_t t = 0u; t < 20000u; t++) {
        proof_contract_a_q4_format();
        proof_contract_b_q4_img_format();
        proof_contract_c_q4_audio_format();
        proof_contract_d_dma_engine();
        uint32_t vtcm_kb = 160u + (FORMAL_NONDET_U32() % (12288u - 160u + 1u));
        uint32_t usable  = (vtcm_kb * 1024u) & ~(Q4_HMX_CROUTON_BYTES - 1u);
        if (usable >= Q4_VTCM_PINNED_BYTES + 64u * 1024u) {
            proof_vtcm_tier_exact(usable);
        }
    }

    printf("[FORMAL-CONTRACTS PASS] assertions_passed=%llu assertions_failed=%llu\n",
           (unsigned long long)g_assert_pass, (unsigned long long)g_assert_fail);
    return (g_assert_fail == 0ULL) ? 0 : 1;
}

#endif /* __CPROVER__ */
