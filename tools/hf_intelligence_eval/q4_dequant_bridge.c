/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_dequant_bridge.c — OpenMP-accelerated exact host C11 bridge for dequantizing
 * shipped Harmony .q4rm (TILE32, FITQ32, P12B, GGML, F16/BF16/F32) and .q4e2
 * (4 KiB super-page Engram Q4/I8) weights into exact unrotated FP32 matrices.
 *
 * Compiles directly against verbatim dsp/q4_dequant_ref.c, dsp/q4_iq_tables.c,
 * hw_quant/v4/fitq_ref.h, and hw_quant/engram/engram_page4k_ref.h so evaluation
 * exercises the exact shipped codec mathematics with zero reimplementation.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "q4_dsp_internal.h"
#include "fitq_ref.h"
#include "engram_page4k_ref.h"

static inline uint16_t bridge_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline int bridge_is_pow2_u32(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int bridge_range_within(size_t off, size_t len, size_t limit) {
    return off <= limit && len <= limit - off;
}

static void bridge_fwht_inplace(float *x, uint32_t blk, uint32_t n_blocks) {
    if (blk <= 1u || !bridge_is_pow2_u32(blk)) return;
    const float inv = 1.0f / sqrtf((float)blk);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    float u = p[i + j];
                    float v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

/* Row-contiguous column-wise FWHT on [n_rows, n_cols]:
 * Bit-identical butterfly order to applying bridge_fwht_inplace per column,
 * with zero malloc, zero transpose, and stride-1 SIMD vectorization over n_cols. */
static void bridge_fwht_cols_contiguous(float *out, uint32_t n_rows, uint32_t n_cols, uint32_t blk) {
    if (blk <= 1u || !bridge_is_pow2_u32(blk) || (n_rows % blk) != 0u) return;
    const float inv = 1.0f / sqrtf((float)blk);
    const uint32_t n_blk = n_rows / blk;
    for (uint32_t rb = 0u; rb < n_blk; ++rb) {
        const uint32_t r_off = rb * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    float *ru = out + (size_t)(r_off + i + j) * n_cols;
                    float *rv = out + (size_t)(r_off + i + j + h) * n_cols;
                    for (uint32_t c = 0u; c < n_cols; ++c) {
                        float u = ru[c];
                        float v = rv[c];
                        ru[c] = u + v;
                        rv[c] = u - v;
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) {
            float *r = out + (size_t)(r_off + i) * n_cols;
            for (uint32_t c = 0u; c < n_cols; ++c) r[c] *= inv;
        }
    }
}

static void bridge_apply_bitmask_signs(float *x, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    uint32_t *xu = (uint32_t *)x;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((bits[i >> 3] >> (i & 7u)) & 1u) {
            xu[i] ^= 0x80000000u;
        }
    }
}

static inline uint64_t bridge_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline float bridge_rudin_shapiro_sign(uint32_t i) {
    return (__builtin_popcount(i & (i >> 1)) & 1) ? -1.0f : 1.0f;
}

/* Exact tile-once FITQ32 matrix dequant (bit-identical to q4_dequant_row_ref).
 * If max_bytes > 0, enforces strict bounds checks on header, tiles, srow, and sign masks. */
static int dequant_fitq32_impl(
    const uint8_t *base,
    size_t max_bytes,
    uint32_t n_rows,
    uint32_t n_cols,
    float *out,
    int parallel_inner
) {
    if (max_bytes > 0u && max_bytes < sizeof(q4_fitq_mat_hdr_t)) return Q4_ERR_INVALID_ARG;
    q4_fitq_mat_hdr_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != Q4_FITQ_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
    if (hdr.n_rows != n_rows || hdr.n_cols != n_cols) return Q4_ERR_INVALID_ARG;
    const uint32_t nw = fitq_tile_words((int)hdr.code_id);
    if (nw == 0u || (n_cols & 15u) != 0u) return Q4_ERR_INVALID_ARG;

    /* FWHT block sizes MUST be 0, 1, or a power of two dividing the dimension */
    if (hdr.rot_in > 1u) {
        if (!bridge_is_pow2_u32(hdr.rot_in) || (n_cols % hdr.rot_in) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr.rot_out > 1u) {
        if (!bridge_is_pow2_u32(hdr.rot_out) || (n_rows % hdr.rot_out) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint32_t n_kt = n_cols >> 4;
    const uint32_t n_rg = (n_rows + 15u) >> 4;
    const uint32_t n_bands = (n_rows + 511u) >> 9;
    const size_t tiles_bytes = (size_t)n_bands * (size_t)n_kt * (size_t)nw * 32u * sizeof(uint32_t);
    const size_t srow_bytes  = (size_t)n_rows * 2u;
    const size_t insign_bytes = ((size_t)n_cols + 7u) >> 3;
    const size_t outsign_bytes = ((size_t)n_rows + 7u) >> 3;

    if (hdr.tiles_off < sizeof(hdr) || (hdr.tiles_off & 3u) != 0u || hdr.srow_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ_FLAG_IN_SIGNS) && hdr.insign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) && hdr.outsign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (max_bytes > 0u) {
        if (!bridge_range_within((size_t)hdr.tiles_off, tiles_bytes, max_bytes) ||
            !bridge_range_within((size_t)hdr.srow_off, srow_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ_FLAG_IN_SIGNS) &&
            !bridge_range_within((size_t)hdr.insign_off, insign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) &&
            !bridge_range_within((size_t)hdr.outsign_off, outsign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint8_t *in_signs  = (hdr.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (base + hdr.insign_off)  : NULL;
    const uint8_t *out_signs = (hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (base + hdr.outsign_off) : NULL;
    const uint32_t *tiles_base = (const uint32_t *)(base + hdr.tiles_off);
    const uint8_t *srow_base   = base + hdr.srow_off;
    const int32_t c256         = hdr.c256;
    const int code_id          = (int)hdr.code_id;

    #pragma omp parallel for schedule(static) if(parallel_inner)
    for (uint32_t rg = 0u; rg < n_rg; ++rg) {
        const uint32_t row0 = rg << 4;
        const uint32_t n_r  = (row0 + 16u <= n_rows) ? 16u : (n_rows - row0);
        const uint32_t band = rg >> 5;
        const uint32_t lane = rg & 31u;
        const uint32_t *bt  = tiles_base + (size_t)band * n_kt * nw * 32u;

        float sc[16] = {0};
        for (uint32_t r = 0u; r < n_r; ++r) {
            const float sr = q4_f16_to_f32_bits(bridge_rd_u16(srow_base + (size_t)(row0 + r) * 2u));
            sc[r] = hdr.unit_f32 * sr * (1.0f / 256.0f);
        }

        uint8_t tile_u8[256] = {0};
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            fitq_decode_tile32_lane(bt + (size_t)kt * nw * 32u, lane, code_id, tile_u8, NULL);
            const uint32_t col0 = kt << 4;
            for (uint32_t r = 0u; r < n_r; ++r) {
                float *dst = out + (size_t)(row0 + r) * n_cols + col0;
                const uint8_t *src = tile_u8 + (size_t)r * 16u;
                const float scr = sc[r];
                for (uint32_t c = 0u; c < 16u; ++c) {
                    dst[c] = (float)(256 * (int32_t)src[c] - c256) * scr;
                }
            }
        }

        if (hdr.rot_in > 1u && (n_cols % hdr.rot_in) == 0u) {
            const uint32_t n_in_blk = n_cols / hdr.rot_in;
            for (uint32_t r = 0u; r < n_r; ++r) {
                float *row = out + (size_t)(row0 + r) * n_cols;
                bridge_fwht_inplace(row, hdr.rot_in, n_in_blk);
                if (in_signs) bridge_apply_bitmask_signs(row, in_signs, n_cols);
            }
        } else if (in_signs) {
            for (uint32_t r = 0u; r < n_r; ++r) {
                bridge_apply_bitmask_signs(out + (size_t)(row0 + r) * n_cols, in_signs, n_cols);
            }
        }
    }

    if (hdr.rot_out > 1u && (n_rows % hdr.rot_out) == 0u) {
        if (parallel_inner) {
            const uint32_t n_blk = n_rows / hdr.rot_out;
            const float inv = 1.0f / sqrtf((float)hdr.rot_out);
            #pragma omp parallel for schedule(static)
            for (uint32_t rb = 0u; rb < n_blk; ++rb) {
                const uint32_t r_off = rb * hdr.rot_out;
                for (uint32_t h = 1u; h < hdr.rot_out; h <<= 1) {
                    for (uint32_t i = 0u; i < hdr.rot_out; i += (h << 1)) {
                        for (uint32_t j = 0u; j < h; ++j) {
                            float *ru = out + (size_t)(r_off + i + j) * n_cols;
                            float *rv = out + (size_t)(r_off + i + j + h) * n_cols;
                            for (uint32_t c = 0u; c < n_cols; ++c) {
                                float u = ru[c];
                                float v = rv[c];
                                ru[c] = u + v;
                                rv[c] = u - v;
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < hdr.rot_out; ++i) {
                    float *r = out + (size_t)(r_off + i) * n_cols;
                    for (uint32_t c = 0u; c < n_cols; ++c) r[c] *= inv;
                }
            }
        } else {
            bridge_fwht_cols_contiguous(out, n_rows, n_cols, hdr.rot_out);
        }
    }

    if (out_signs) {
        #pragma omp parallel for schedule(static) if(parallel_inner)
        for (uint32_t r = 0u; r < n_rows; ++r) {
            if ((out_signs[r >> 3] >> (r & 7u)) & 1u) {
                float *row = out + (size_t)r * n_cols;
                for (uint32_t c = 0u; c < n_cols; ++c) row[c] = -row[c];
            }
        }
    }
    return Q4_OK;
}

static int dequant_matrix_impl(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    size_t max_bytes,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out,
    int parallel_inner
) {
    if (!base || !out || n_rows == 0u || n_cols == 0u) return Q4_ERR_INVALID_ARG;

    if (layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        return dequant_fitq32_impl(base, max_bytes, n_rows, n_cols, out, parallel_inner);
    }

    float signs[128];
    int use_signs = 0;
    if (fwht_block_size > 0u) {
        if (fwht_block_size != 32u && fwht_block_size != 64u && fwht_block_size != 128u) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((n_cols % fwht_block_size) != 0u) return Q4_ERR_INVALID_ARG;
        if (sign_mode == 2u) {
            for (uint32_t i = 0u; i < fwht_block_size; ++i) signs[i] = bridge_rudin_shapiro_sign(i);
            use_signs = 1;
        } else if (sign_mode == 1u && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
            for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                uint64_t mask = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
                signs[i] = ((mask >> (i & 63u)) & 1ULL) ? -1.0f : 1.0f;
            }
            use_signs = 1;
        } else if (sign_mode == 1u && fwht_seed != 0u) {
            uint64_t st = (uint64_t)fwht_seed;
            for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                signs[i] = (bridge_splitmix64(&st) & 1ULL) ? -1.0f : 1.0f;
            }
            use_signs = 1;
        }
    }

    int err = 0;
    #pragma omp parallel for schedule(static) reduction(|:err) if(parallel_inner)
    for (uint32_t r = 0u; r < n_rows; ++r) {
        float *row = out + (size_t)r * n_cols;
        int rc = q4_dequant_row_ref(qtype, layout_mode, qmode, scale_exp_bias,
                                    base, plane_off, r, n_cols, row);
        if (rc != Q4_OK) {
            err = rc;
            continue;
        }
        if (fwht_block_size > 0u) {
            bridge_fwht_inplace(row, fwht_block_size, n_cols / fwht_block_size);
            if (use_signs) {
                for (uint32_t off = 0u; off < n_cols; off += fwht_block_size) {
                    for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                        row[off + i] *= signs[i];
                    }
                }
            }
        }
    }
    return err;
}

int q4_bridge_dequant_matrix_bounded(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    size_t max_bytes,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out
) {
    if (max_bytes == 0u) return Q4_ERR_INVALID_ARG;
    return dequant_matrix_impl(qtype, layout_mode, qmode, scale_exp_bias, base, max_bytes,
                               plane_off, n_rows, n_cols, fwht_block_size, sign_mode,
                               fwht_seed, out, 1);
}

int q4_bridge_dequant_matrix(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out
) {
    return dequant_matrix_impl(qtype, layout_mode, qmode, scale_exp_bias, base, 0u, plane_off,
                               n_rows, n_cols, fwht_block_size, sign_mode, fwht_seed, out, 1);
}

typedef struct {
    uint64_t file_offset;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_plane_off[5];
    uint32_t up_plane_off[5];
    uint32_t down_plane_off[5];
    uint32_t flags;
    uint32_t fwht_seed;
    uint16_t gate_qtype;
    uint16_t up_qtype;
    uint16_t down_qtype;
    uint16_t fwht_block_size;
    uint8_t  layout_mode;
    int8_t   scale_exp_bias;
    uint8_t  _pad[2];
} bridge_expert_spec_t;

int q4_bridge_dequant_layer_experts(
    const uint8_t *file_base,
    const bridge_expert_spec_t *specs,
    uint32_t n_experts,
    uint32_t hidden_size,
    uint32_t moe_inter,
    float *gate_up_out,
    float *down_out
) {
    if (!file_base || !specs || !gate_up_out || !down_out || n_experts == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const size_t gu_stride = (size_t)2u * moe_inter * hidden_size;
    const size_t half_gu   = (size_t)moe_inter * hidden_size;
    const size_t dn_stride = (size_t)hidden_size * moe_inter;

    int err = 0;
    #pragma omp parallel for schedule(dynamic, 2) reduction(|:err)
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const bridge_expert_spec_t *s = &specs[e];
        const uint8_t *ebase = file_base + s->file_offset;
        const uint32_t qmode = s->flags & Q4_QMODE_MASK;
        uint32_t sign_mode = 0u;
        if (s->flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) sign_mode = 2u;
        else if (s->flags & Q4_EFLAG_FWHT_SIGNS)    sign_mode = 1u;
        const uint16_t fwht_gu = (s->flags & Q4_EFLAG_FWHT_GATE_UP) ? s->fwht_block_size : 0u;
        const uint16_t fwht_dn = (s->flags & Q4_EFLAG_FWHT_DOWN)    ? s->fwht_block_size : 0u;

        float *gu_dst = gate_up_out + (size_t)e * gu_stride;
        float *dn_dst = down_out    + (size_t)e * dn_stride;

        int rc1 = dequant_matrix_impl(
            s->gate_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->gate_off, 0u, s->gate_plane_off, moe_inter, hidden_size,
            fwht_gu, sign_mode, s->fwht_seed, gu_dst, 0);
        int rc2 = dequant_matrix_impl(
            s->up_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->up_off, 0u, s->up_plane_off, moe_inter, hidden_size,
            fwht_gu, sign_mode, s->fwht_seed, gu_dst + half_gu, 0);
        int rc3 = dequant_matrix_impl(
            s->down_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->down_off, 0u, s->down_plane_off, hidden_size, moe_inter,
            fwht_dn, sign_mode, s->fwht_seed, dn_dst, 0);
        if (rc1 != Q4_OK) err |= rc1;
        if (rc2 != Q4_OK) err |= rc2;
        if (rc3 != Q4_OK) err |= rc3;
    }
    return err;
}

int q4_bridge_validate_q4e2_hdr(const uint8_t *hdr_bytes) {
    return engram_page4k_validate_header((const q4_engram_page4k_header_t *)hdr_bytes);
}

int q4_bridge_dequant_q4e2_rows(
    int fd,
    const uint8_t *hdr_bytes,
    const uint64_t *row_ids,
    uint32_t n_rows,
    float *out
) {
    if (fd < 0 || !hdr_bytes || !row_ids || !out) return ENGRAM_P4K_ERR_INVALID_ARG;
    const q4_engram_page4k_header_t *hdr = (const q4_engram_page4k_header_t *)hdr_bytes;
    const uint32_t rpp = hdr->rows_per_page;
    int err = 0;

    #pragma omp parallel for schedule(static) reduction(|:err)
    for (uint32_t i = 0u; i < n_rows; ++i) {
        uint8_t page[ENGRAM_PAGE4K_BYTES];
        uint64_t page_idx = 0ULL;
        uint32_t slot = 0u;
        engram_page4k_row_loc(row_ids[i], rpp, &page_idx, &slot);
        uint64_t foff = engram_page4k_page_file_offset(hdr, page_idx);
        ssize_t nread = pread(fd, page, ENGRAM_PAGE4K_BYTES, (off_t)foff);
        if (nread != (ssize_t)ENGRAM_PAGE4K_BYTES) {
            err = ENGRAM_P4K_ERR_INVALID_ARG;
            continue;
        }
        int rc = engram_page4k_dequant_row(hdr, page, slot, out + (size_t)i * ENGRAM_PAGE4K_ROW_DIM);
        if (rc != ENGRAM_P4K_OK) err = rc;
    }
    return err;
}
