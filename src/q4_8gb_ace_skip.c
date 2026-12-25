/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_ace_skip.c - Harmony V7 8 GB Cold-Miss-Only ACE + Watch-Your-Norms
 *                     Eq. 4 (`token_alpha`) UFS Accelerator Implementation
 *
 * Strictly valid ISO C11, zero hot-path allocations, zero UB, fail-closed Q4AC
 * container parser, and bit-exact Watch-Your-Norms Eq. 4 parity with
 * dsp/moe_fused.c:3854-3982.
 */
#include "q4_8gb_ace_skip.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. IEEE 802.3 CRC32 & Little-Endian Serialization Helpers
 * ========================================================================= */

uint32_t q4_ace_crc32_ieee(const uint8_t *data, size_t len) {
    if (!data && len > 0u) return 0u;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t mask = (c & 1u) ? 0xFFFFFFFFu : 0u;
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~c;
}

static uint32_t ace_header_crc32(const uint8_t hdr_bytes[Q4_ACE_HEADER_BYTES]) {
    uint8_t tmp[Q4_ACE_HEADER_BYTES];
    memcpy(tmp, hdr_bytes, Q4_ACE_HEADER_BYTES);
    /* Zero header_crc32 field at bytes [24..27] before checksumming */
    tmp[24] = 0u;
    tmp[25] = 0u;
    tmp[26] = 0u;
    tmp[27] = 0u;
    return q4_ace_crc32_ieee(tmp, Q4_ACE_HEADER_BYTES);
}

static uint16_t ace_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t ace_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static float ace_rd_f32_le(const uint8_t *p) {
    uint32_t u = ace_rd_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void ace_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void ace_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void ace_wr_f32_le(uint8_t *p, float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    ace_wr_u32_le(p, u);
}

/* =========================================================================
 * 2. Exact IEEE-754 Binary16 <-> Binary32 Conversions
 * ========================================================================= */

uint16_t q4_ace_f32_to_fp16(float x) {
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp_raw = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp_raw == 0xFFu) {
        if (mant != 0u) {
            /* Quiet NaN preserving non-zero payload */
            uint32_t qnan = (mant >> 13);
            if (qnan == 0u) qnan = 1u;
            return (uint16_t)(sign | 0x7E00u | qnan);
        }
        return (uint16_t)(sign | 0x7C00u);
    }

    int32_t exp = (int32_t)exp_raw - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half = 1u << (shift - 1u);
        uint32_t lsb = (mant >> shift) & 1u;
        uint32_t rounded = (mant + half - 1u + lsb) >> shift;
        return (uint16_t)(sign | rounded);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }

    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if ((rounded & 0x00800000u) != 0u) {
        rounded = 0u;
        exp += 1;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

float q4_ace_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t out_u = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            out_u = sign;
        } else {
            /* Normalize binary16 subnormal into binary32 normal */
            uint32_t e32 = 127u - 14u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                e32--;
            }
            mant &= 0x03FFu;
            out_u = sign | (e32 << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        if (mant == 0u) {
            out_u = sign | 0x7F800000u; /* +/-Inf */
        } else {
            out_u = sign | 0x7FC00000u | (mant << 13); /* qNaN */
        }
    } else {
        uint32_t e32 = exp + (127u - 15u);
        out_u = sign | (e32 << 23) | (mant << 13);
    }

    float f = 0.0f;
    memcpy(&f, &out_u, sizeof(f));
    return f;
}

static bool ace_fp16_is_valid_nonneg_finite(uint16_t h) {
    /* Reject sign bit (negative or -0.0) and exp==31 (NaN / Inf) */
    if ((h & 0x8000u) != 0u) return false;
    if ((h & 0x7C00u) == 0x7C00u) return false;
    return true;
}

/* =========================================================================
 * 3. Configuration Validation & Telemetry Helpers
 * ========================================================================= */

void q4_ace_cfg_default(q4_ace_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled                   = true;
    cfg->ram_resident_mode         = false;
    cfg->arabic_hard_disable       = true;
    cfg->protected_top_r           = (uint8_t)Q4_ACE_PROTECTED_TOP_R;
    cfg->max_skips_per_layer       = (uint8_t)Q4_ACE_DEFAULT_MAX_SKIPS;
    cfg->default_cold_expert_bytes = Q4_ACE_DEFAULT_COLD_EXPERT_BYTES;
    cfg->default_score_thresh      = Q4_ACE_DEFAULT_SCORE_THRESH;
    cfg->entropy_guard_thresh      = Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS;
    cfg->entropy_tighten_nats      = Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS;
    cfg->top4_mass_guard_min       = Q4_ACE_DEFAULT_TOP4_MASS_MIN;
    cfg->min_kept_mass_ratio       = Q4_ACE_DEFAULT_MIN_KEPT_MASS;
    cfg->arabic_entropy_scale      = Q4_ACE_DEFAULT_ARABIC_ENT_SCALE;
}

static bool ace_cfg_valid(const q4_ace_cfg_t *cfg) {
    if (!cfg) return false;
    /* Hard safety floor: ranks 0..3 must NEVER be skippable */
    if (cfg->protected_top_r < Q4_ACE_PROTECTED_TOP_R ||
        cfg->protected_top_r > Q4_ACE_DEFAULT_TOP_K) {
        return false;
    }
    if (cfg->max_skips_per_layer > Q4_ACE_MAX_ALLOWED_SKIPS) {
        return false;
    }
    if (!isfinite(cfg->default_score_thresh) || cfg->default_score_thresh < 0.0f) {
        return false;
    }
    if (!isfinite(cfg->entropy_guard_thresh) || cfg->entropy_guard_thresh <= 0.0f) {
        return false;
    }
    if (!isfinite(cfg->entropy_tighten_nats) || cfg->entropy_tighten_nats < 0.0f) {
        return false;
    }
    if (!isfinite(cfg->top4_mass_guard_min) ||
        cfg->top4_mass_guard_min < 0.0f || cfg->top4_mass_guard_min > 1.0f) {
        return false;
    }
    if (!isfinite(cfg->min_kept_mass_ratio) ||
        cfg->min_kept_mass_ratio < 0.5f || cfg->min_kept_mass_ratio > 1.0f) {
        return false;
    }
    if (!isfinite(cfg->arabic_entropy_scale) ||
        cfg->arabic_entropy_scale <= 0.0f || cfg->arabic_entropy_scale > 1.0f) {
        return false;
    }
    return true;
}

static void ace_zero_stats_internal(q4_ace_ctx_t *ctx) {
    atomic_store_explicit(&ctx->st_total_evals, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_ram_hits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_cold_kept, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_cold_skipped, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_ufs_bytes_saved, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_total_cold_bytes_seen, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_entropy_guard_overrides, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_top4_mass_guard_overrides, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ctx->st_arabic_guard_overrides, 0ULL, memory_order_relaxed);
}

void q4_ace_reset_stats(q4_ace_ctx_t *ctx) {
    if (!ctx) return;
    ace_zero_stats_internal(ctx);
}

void q4_ace_get_stats(const q4_ace_ctx_t *ctx, q4_ace_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ctx) return;
    out->total_evals               = atomic_load_explicit(&ctx->st_total_evals, memory_order_relaxed);
    out->ram_hits                  = atomic_load_explicit(&ctx->st_ram_hits, memory_order_relaxed);
    out->cold_kept                 = atomic_load_explicit(&ctx->st_cold_kept, memory_order_relaxed);
    out->cold_skipped              = atomic_load_explicit(&ctx->st_cold_skipped, memory_order_relaxed);
    out->ufs_bytes_saved           = atomic_load_explicit(&ctx->st_ufs_bytes_saved, memory_order_relaxed);
    out->total_cold_bytes_seen     = atomic_load_explicit(&ctx->st_total_cold_bytes_seen, memory_order_relaxed);
    out->entropy_guard_overrides   = atomic_load_explicit(&ctx->st_entropy_guard_overrides, memory_order_relaxed);
    out->top4_mass_guard_overrides = atomic_load_explicit(&ctx->st_top4_mass_guard_overrides, memory_order_relaxed);
    out->arabic_guard_overrides    = atomic_load_explicit(&ctx->st_arabic_guard_overrides, memory_order_relaxed);
}

/* =========================================================================
 * 4. Context Initialization, Q4AC Parsing & Serialization
 * ========================================================================= */

int q4_ace_ctx_init_uniform(q4_ace_ctx_t *ctx, const q4_ace_cfg_t *cfg) {
    if (!ctx) return Q4_ACE_ERR_INVALID_ARG;
    q4_ace_cfg_t effective_cfg;
    if (cfg) {
        effective_cfg = *cfg;
    } else {
        q4_ace_cfg_default(&effective_cfg);
    }
    if (!ace_cfg_valid(&effective_cfg)) {
        return Q4_ACE_ERR_INVALID_ARG;
    }

    memset(ctx, 0, sizeof(*ctx));
    ctx->initialized           = true;
    ctx->n_layers              = (uint16_t)Q4_ACE_NUM_LAYERS;
    ctx->n_experts             = (uint16_t)Q4_ACE_NUM_EXPERTS;
    ctx->gsp_encoding          = (uint16_t)Q4_ACE_ENC_FP16;
    ctx->has_layer_thresh      = false;
    ctx->gsp_q16_scale         = 1.0f;
    ctx->target_cold_skip_frac = Q4_ACE_DEFAULT_TARGET_COLD_SKIP;
    ctx->cfg                   = effective_cfg;

    const uint16_t one_fp16 = q4_ace_f32_to_fp16(1.0f);
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        ctx->layer_thresh[l] = effective_cfg.default_score_thresh;
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            ctx->gsp_raw[l][e] = one_fp16;
        }
    }
    ace_zero_stats_internal(ctx);
    return Q4_ACE_OK;
}

int q4_ace_ctx_load_buf(q4_ace_ctx_t *ctx,
                        const uint8_t *buf, size_t len,
                        const q4_ace_cfg_t *cfg_override) {
    if (!ctx || !buf) return Q4_ACE_ERR_INVALID_ARG;
    /* Fail-closed exact size check: reject truncated OR oversized blobs */
    if (len != (size_t)Q4_ACE_FILE_BYTES) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    /* Validate optional override config before mutating ctx */
    if (cfg_override && !ace_cfg_valid(cfg_override)) {
        return Q4_ACE_ERR_INVALID_ARG;
    }

    const uint32_t magic               = ace_rd_u32_le(buf + 0u);
    const uint32_t version             = ace_rd_u32_le(buf + 4u);
    const uint32_t header_bytes        = ace_rd_u32_le(buf + 8u);
    const uint32_t flags               = ace_rd_u32_le(buf + 12u);
    const uint16_t n_layers            = ace_rd_u16_le(buf + 16u);
    const uint16_t n_experts           = ace_rd_u16_le(buf + 18u);
    const uint16_t gsp_encoding        = ace_rd_u16_le(buf + 20u);
    const uint8_t  protected_top_r     = buf[22u];
    const uint8_t  max_skips_per_layer = buf[23u];
    const uint32_t header_crc32        = ace_rd_u32_le(buf + 24u);
    const uint32_t payload_crc32       = ace_rd_u32_le(buf + 28u);
    const uint32_t payload_bytes       = ace_rd_u32_le(buf + 32u);
    const float    default_score_th    = ace_rd_f32_le(buf + 36u);
    const float    entropy_guard_th    = ace_rd_f32_le(buf + 40u);
    const float    min_kept_mass       = ace_rd_f32_le(buf + 44u);
    const float    target_cold_skip    = ace_rd_f32_le(buf + 48u);
    const float    gsp_q16_scale       = ace_rd_f32_le(buf + 52u);
    const float    top4_mass_min       = ace_rd_f32_le(buf + 56u);

    if (magic != Q4_MAGIC_ACE) return Q4_ACE_ERR_BAD_MAGIC;
    if (version != Q4_ACE_VERSION_V1) return Q4_ACE_ERR_BAD_MAGIC;
    if (header_bytes != Q4_ACE_HEADER_BYTES) return Q4_ACE_ERR_BAD_MAGIC;
    if ((flags & ~Q4_ACE_KNOWN_FLAGS) != 0u) return Q4_ACE_ERR_BAD_MAGIC;
    if ((flags & Q4_ACE_FLAG_HAS_CRC32) == 0u) return Q4_ACE_ERR_BAD_MAGIC;
    if (n_layers != Q4_ACE_NUM_LAYERS || n_experts != Q4_ACE_NUM_EXPERTS) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }
    if (payload_bytes != Q4_ACE_GSP_PAYLOAD_BYTES) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    if (gsp_encoding == Q4_ACE_ENC_FP16) {
        if ((flags & Q4_ACE_FLAG_GSP_FP16) == 0u || (flags & Q4_ACE_FLAG_GSP_UQ16) != 0u) {
            return Q4_ACE_ERR_BAD_MAGIC;
        }
    } else if (gsp_encoding == Q4_ACE_ENC_UQ16) {
        if ((flags & Q4_ACE_FLAG_GSP_UQ16) == 0u || (flags & Q4_ACE_FLAG_GSP_FP16) != 0u) {
            return Q4_ACE_ERR_BAD_MAGIC;
        }
    } else {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    if (protected_top_r < Q4_ACE_PROTECTED_TOP_R || protected_top_r > Q4_ACE_DEFAULT_TOP_K) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }
    if (max_skips_per_layer > Q4_ACE_MAX_ALLOWED_SKIPS) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    /* Validate header and payload IEEE 802.3 CRC32 */
    if (ace_header_crc32(buf) != header_crc32) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }
    const uint8_t *payload = buf + Q4_ACE_HEADER_BYTES;
    if (q4_ace_crc32_ieee(payload, Q4_ACE_GSP_PAYLOAD_BYTES) != payload_crc32) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    /* Validate every header float for finiteness and valid domain */
    if (!isfinite(default_score_th) || default_score_th < 0.0f) return Q4_ACE_ERR_BAD_MAGIC;
    if (!isfinite(entropy_guard_th) || entropy_guard_th <= 0.0f) return Q4_ACE_ERR_BAD_MAGIC;
    if (!isfinite(min_kept_mass) || min_kept_mass < 0.5f || min_kept_mass > 1.0f) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }
    if (!isfinite(target_cold_skip) || target_cold_skip < 0.0f || target_cold_skip > 0.5f) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }
    if (!isfinite(gsp_q16_scale) || gsp_q16_scale <= 0.0f) return Q4_ACE_ERR_BAD_MAGIC;
    if (!isfinite(top4_mass_min) || top4_mass_min < 0.0f || top4_mass_min > 1.0f) {
        return Q4_ACE_ERR_BAD_MAGIC;
    }

    /* Validate reserved0 is strictly zero */
    for (uint32_t r = 0u; r < 9u; r++) {
        if (ace_rd_u32_le(buf + 60u + r * 4u) != 0u) {
            return Q4_ACE_ERR_BAD_MAGIC;
        }
    }

    /* Validate all 40 per-layer thresholds before committing */
    float parsed_thresh[Q4_ACE_NUM_LAYERS];
    const bool has_lt = ((flags & Q4_ACE_FLAG_HAS_LAYER_THRESH) != 0u);
    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        float th = ace_rd_f32_le(buf + 96u + l * 4u);
        if (!isfinite(th) || th < 0.0f) {
            return Q4_ACE_ERR_BAD_MAGIC;
        }
        parsed_thresh[l] = has_lt ? th : default_score_th;
    }

    /* Validate every single one of the 10,240 GSP entries (fail-closed on NaN/Inf/neg) */
    if (gsp_encoding == Q4_ACE_ENC_FP16) {
        for (uint32_t i = 0u; i < Q4_ACE_GSP_ENTRIES; i++) {
            uint16_t raw = ace_rd_u16_le(payload + (size_t)i * 2u);
            if (!ace_fp16_is_valid_nonneg_finite(raw)) {
                return Q4_ACE_ERR_BAD_MAGIC;
            }
        }
    }

    /* All checks passed: commit cleanly into ctx */
    memset(ctx, 0, sizeof(*ctx));
    ctx->initialized           = true;
    ctx->n_layers              = n_layers;
    ctx->n_experts             = n_experts;
    ctx->gsp_encoding          = gsp_encoding;
    ctx->has_layer_thresh      = has_lt;
    ctx->gsp_q16_scale         = gsp_q16_scale;
    ctx->target_cold_skip_frac = target_cold_skip;

    if (cfg_override) {
        ctx->cfg = *cfg_override;
    } else {
        q4_ace_cfg_default(&ctx->cfg);
        ctx->cfg.protected_top_r      = protected_top_r;
        ctx->cfg.max_skips_per_layer  = max_skips_per_layer;
        ctx->cfg.default_score_thresh = default_score_th;
        ctx->cfg.entropy_guard_thresh = entropy_guard_th;
        ctx->cfg.min_kept_mass_ratio  = min_kept_mass;
        ctx->cfg.top4_mass_guard_min  = top4_mass_min;
        /* Keep tightening band safely below header entropy guard */
        if (ctx->cfg.entropy_tighten_nats >= entropy_guard_th) {
            ctx->cfg.entropy_tighten_nats = entropy_guard_th * 0.95f;
        }
    }

    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        ctx->layer_thresh[l] = parsed_thresh[l];
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            size_t idx = (size_t)l * Q4_ACE_NUM_EXPERTS + (size_t)e;
            ctx->gsp_raw[l][e] = ace_rd_u16_le(payload + idx * 2u);
        }
    }
    ace_zero_stats_internal(ctx);
    return Q4_ACE_OK;
}

int q4_ace_ctx_load_file(q4_ace_ctx_t *ctx,
                         const char *path,
                         const q4_ace_cfg_t *cfg_override) {
    if (!ctx || !path || path[0] == '\0') return Q4_ACE_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_ACE_ERR_IO;

    /* Read Q4_ACE_FILE_BYTES + 1 to detect both truncation and trailing garbage */
    uint8_t *buf = (uint8_t *)malloc((size_t)Q4_ACE_FILE_BYTES + 1u);
    if (!buf) {
        fclose(fp);
        return Q4_ACE_ERR_INTERNAL;
    }
    size_t nread = fread(buf, 1u, (size_t)Q4_ACE_FILE_BYTES + 1u, fp);
    int ferr = ferror(fp);
    fclose(fp);

    int rc = Q4_ACE_ERR_IO;
    if (!ferr) {
        rc = q4_ace_ctx_load_buf(ctx, buf, nread, cfg_override);
    }
    free(buf);
    return rc;
}

int q4_ace_ctx_serialize_buf(const q4_ace_ctx_t *ctx,
                             uint8_t *out_buf, size_t out_cap) {
    if (!ctx || !out_buf) return Q4_ACE_ERR_INVALID_ARG;
    if (!ctx->initialized) return Q4_ACE_ERR_NOT_INIT;
    if (out_cap < (size_t)Q4_ACE_FILE_BYTES) return Q4_ACE_ERR_INVALID_ARG;
    if (!ace_cfg_valid(&ctx->cfg)) return Q4_ACE_ERR_INVALID_ARG;
    if (!isfinite(ctx->target_cold_skip_frac) ||
        ctx->target_cold_skip_frac < 0.0f || ctx->target_cold_skip_frac > 0.5f) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    if (ctx->gsp_encoding == Q4_ACE_ENC_UQ16 &&
        (!isfinite(ctx->gsp_q16_scale) || ctx->gsp_q16_scale <= 0.0f)) {
        return Q4_ACE_ERR_INVALID_ARG;
    }

    memset(out_buf, 0, Q4_ACE_HEADER_BYTES);
    uint8_t *payload = out_buf + Q4_ACE_HEADER_BYTES;

    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        for (uint32_t e = 0u; e < Q4_ACE_NUM_EXPERTS; e++) {
            uint16_t raw = ctx->gsp_raw[l][e];
            if (ctx->gsp_encoding == Q4_ACE_ENC_FP16 &&
                !ace_fp16_is_valid_nonneg_finite(raw)) {
                return Q4_ACE_ERR_INVALID_ARG;
            }
            size_t idx = (size_t)l * Q4_ACE_NUM_EXPERTS + (size_t)e;
            ace_wr_u16_le(payload + idx * 2u, raw);
        }
    }

    uint32_t flags = Q4_ACE_FLAG_HAS_CRC32;
    if (ctx->has_layer_thresh) flags |= Q4_ACE_FLAG_HAS_LAYER_THRESH;
    if (ctx->gsp_encoding == Q4_ACE_ENC_FP16) {
        flags |= Q4_ACE_FLAG_GSP_FP16;
    } else if (ctx->gsp_encoding == Q4_ACE_ENC_UQ16) {
        flags |= Q4_ACE_FLAG_GSP_UQ16;
    } else {
        return Q4_ACE_ERR_INVALID_ARG;
    }

    const uint32_t payload_crc = q4_ace_crc32_ieee(payload, Q4_ACE_GSP_PAYLOAD_BYTES);

    ace_wr_u32_le(out_buf + 0u,  Q4_MAGIC_ACE);
    ace_wr_u32_le(out_buf + 4u,  Q4_ACE_VERSION_V1);
    ace_wr_u32_le(out_buf + 8u,  Q4_ACE_HEADER_BYTES);
    ace_wr_u32_le(out_buf + 12u, flags);
    ace_wr_u16_le(out_buf + 16u, (uint16_t)Q4_ACE_NUM_LAYERS);
    ace_wr_u16_le(out_buf + 18u, (uint16_t)Q4_ACE_NUM_EXPERTS);
    ace_wr_u16_le(out_buf + 20u, ctx->gsp_encoding);
    out_buf[22u] = ctx->cfg.protected_top_r;
    out_buf[23u] = ctx->cfg.max_skips_per_layer;
    ace_wr_u32_le(out_buf + 24u, 0u);
    ace_wr_u32_le(out_buf + 28u, payload_crc);
    ace_wr_u32_le(out_buf + 32u, Q4_ACE_GSP_PAYLOAD_BYTES);
    ace_wr_f32_le(out_buf + 36u, ctx->cfg.default_score_thresh);
    ace_wr_f32_le(out_buf + 40u, ctx->cfg.entropy_guard_thresh);
    ace_wr_f32_le(out_buf + 44u, ctx->cfg.min_kept_mass_ratio);
    ace_wr_f32_le(out_buf + 48u, ctx->target_cold_skip_frac);
    ace_wr_f32_le(out_buf + 52u, (ctx->gsp_q16_scale > 0.0f) ? ctx->gsp_q16_scale : 1.0f);
    ace_wr_f32_le(out_buf + 56u, ctx->cfg.top4_mass_guard_min);

    for (uint32_t l = 0u; l < Q4_ACE_NUM_LAYERS; l++) {
        float th = ctx->has_layer_thresh ? ctx->layer_thresh[l] : ctx->cfg.default_score_thresh;
        if (!isfinite(th) || th < 0.0f) return Q4_ACE_ERR_INVALID_ARG;
        ace_wr_f32_le(out_buf + 96u + l * 4u, th);
    }

    const uint32_t hdr_crc = ace_header_crc32(out_buf);
    ace_wr_u32_le(out_buf + 24u, hdr_crc);
    return Q4_ACE_OK;
}

float q4_ace_get_gsp(const q4_ace_ctx_t *ctx,
                     uint32_t layer_id, uint32_t expert_id) {
    if (!ctx || !ctx->initialized) return 0.0f;
    if (layer_id >= Q4_ACE_NUM_LAYERS || expert_id >= Q4_ACE_NUM_EXPERTS) return 0.0f;
    const uint16_t raw = ctx->gsp_raw[layer_id][expert_id];
    if (ctx->gsp_encoding == Q4_ACE_ENC_UQ16) {
        return ((float)raw / 65535.0f) * ctx->gsp_q16_scale;
    }
    return q4_ace_fp16_to_f32(raw);
}

int q4_ace_set_gsp_f32(q4_ace_ctx_t *ctx,
                       uint32_t layer_id, uint32_t expert_id,
                       float gsp_val) {
    if (!ctx || !ctx->initialized) return Q4_ACE_ERR_NOT_INIT;
    if (layer_id >= Q4_ACE_NUM_LAYERS || expert_id >= Q4_ACE_NUM_EXPERTS) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    if (!isfinite(gsp_val) || gsp_val < 0.0f) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    if (ctx->gsp_encoding == Q4_ACE_ENC_UQ16) {
        if (!isfinite(ctx->gsp_q16_scale) || ctx->gsp_q16_scale <= 0.0f) {
            return Q4_ACE_ERR_INVALID_ARG;
        }
        float norm = gsp_val / ctx->gsp_q16_scale;
        if (norm > 1.0f) norm = 1.0f;
        uint32_t q = (uint32_t)(norm * 65535.0f + 0.5f);
        if (q > 65535u) q = 65535u;
        ctx->gsp_raw[layer_id][expert_id] = (uint16_t)q;
        return Q4_ACE_OK;
    }
    uint16_t h = q4_ace_f32_to_fp16(gsp_val);
    if (!ace_fp16_is_valid_nonneg_finite(h)) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    ctx->gsp_raw[layer_id][expert_id] = h;
    return Q4_ACE_OK;
}

int q4_ace_set_layer_thresh(q4_ace_ctx_t *ctx,
                            uint32_t layer_id, float thresh) {
    if (!ctx || !ctx->initialized) return Q4_ACE_ERR_NOT_INIT;
    if (layer_id >= Q4_ACE_NUM_LAYERS || !isfinite(thresh) || thresh < 0.0f) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    ctx->layer_thresh[layer_id] = thresh;
    ctx->has_layer_thresh = true;
    return Q4_ACE_OK;
}

/* =========================================================================
 * 5. Exact Watch-Your-Norms Eq. 4 (`token_alpha`, dsp/moe_fused.c:3854-3982)
 * ========================================================================= */

float q4_ace_apply_token_alpha(const float *router_probs,
                               uint32_t top_k,
                               uint32_t keep_mask,
                               float r_scale,
                               float *out_weights) {
    if (!router_probs || !out_weights || top_k == 0u || top_k > Q4_ACE_MAX_TOP_K) {
        return 0.0f;
    }
    const float scale = (isfinite(r_scale) && r_scale > 0.0f) ? r_scale : 1.0f;
    const uint32_t full_mask = (top_k == 32u) ? 0xFFFFFFFFu : ((1u << top_k) - 1u);
    const uint32_t eff_mask = keep_mask & full_mask;

    float sum_all = 0.0f;
    float sum_kept = 0.0f;
    for (uint32_t i = 0u; i < top_k; i++) {
        float p = (isfinite(router_probs[i]) && router_probs[i] > 0.0f) ? router_probs[i] : 0.0f;
        sum_all += p;
        if ((eff_mask & (1u << i)) != 0u) {
            sum_kept += p;
        }
    }

    /* Exact Watch Your Norms Eq. 4 floor matching dsp/moe_fused.c:3975 */
    float denom = sum_all;
    if (denom < Q4_ACE_EQ4_DENOM_FLOOR) denom = Q4_ACE_EQ4_DENOM_FLOOR;
    const float inv_w = scale / denom;

    for (uint32_t i = 0u; i < top_k; i++) {
        if ((eff_mask & (1u << i)) != 0u) {
            float p = (isfinite(router_probs[i]) && router_probs[i] > 0.0f) ? router_probs[i] : 0.0f;
            out_weights[i] = p * inv_w;
        } else {
            out_weights[i] = 0.0f;
        }
    }

    if (eff_mask == full_mask) {
        return 1.0f;
    }
    float alpha = sum_kept / denom;
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;
    return alpha;
}

/* =========================================================================
 * 6. Cold-Miss-Only ACE Selection Kernel
 * ========================================================================= */

typedef struct ace_candidate {
    uint32_t slot_idx;
    uint32_t rank;
    uint16_t expert_id;
    float    prob_norm;
    float    score;
    uint32_t bytes;
} ace_candidate_t;

int q4_ace_select_cold_misses(q4_ace_ctx_t *ctx,
                              uint32_t layer_id,
                              const uint16_t *expert_ids,
                              const float *router_probs,
                              const bool *is_cached,
                              const uint32_t *expert_bytes,
                              uint32_t top_k,
                              float r_scale,
                              uint32_t token_flags,
                              q4_ace_decision_t *out) {
    if (!ctx || !expert_ids || !router_probs || !is_cached || !out) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    if (!ctx->initialized) return Q4_ACE_ERR_NOT_INIT;
    if (layer_id >= Q4_ACE_NUM_LAYERS || top_k == 0u || top_k > Q4_ACE_MAX_TOP_K) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    if (!isfinite(r_scale) || r_scale < 0.0f) {
        return Q4_ACE_ERR_INVALID_ARG;
    }
    const float scale = (r_scale > 0.0f) ? r_scale : 1.0f;

    memset(out, 0, sizeof(*out));
    const uint32_t full_mask = (1u << top_k) - 1u;

    /* Validate expert IDs and check probability sanity */
    bool probs_valid = true;
    float sum_all = 0.0f;
    uint32_t n_ram_hits = 0u;
    uint64_t total_cold_bytes = 0ULL;
    const uint32_t def_bytes = (ctx->cfg.default_cold_expert_bytes > 0u)
                             ? ctx->cfg.default_cold_expert_bytes
                             : Q4_ACE_DEFAULT_COLD_EXPERT_BYTES;

    for (uint32_t i = 0u; i < top_k; i++) {
        if (expert_ids[i] >= Q4_ACE_NUM_EXPERTS) {
            return Q4_ACE_ERR_INVALID_ARG;
        }
        float p = router_probs[i];
        if (!isfinite(p) || p < 0.0f) {
            probs_valid = false;
        } else {
            sum_all += p;
        }
        if (is_cached[i]) {
            n_ram_hits++;
        } else {
            uint32_t eb = expert_bytes ? expert_bytes[i] : def_bytes;
            total_cold_bytes += (uint64_t)eb;
        }
    }

    const uint32_t n_cold_total = top_k - n_ram_hits;
    atomic_fetch_add_explicit(&ctx->st_total_evals, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->st_ram_hits, (uint64_t)n_ram_hits, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->st_total_cold_bytes_seen, total_cold_bytes, memory_order_relaxed);

    /* Sort indices descending by probability (tie-break by lower expert_id, dsp/moe_fused.c:3958) */
    uint32_t order[Q4_ACE_MAX_TOP_K];
    for (uint32_t i = 0u; i < top_k; i++) order[i] = i;
    if (probs_valid) {
        for (uint32_t i = 1u; i < top_k; i++) {
            uint32_t cur = order[i];
            float p_cur = router_probs[cur];
            uint16_t id_cur = expert_ids[cur];
            uint32_t pos = i;
            while (pos > 0u) {
                uint32_t prev = order[pos - 1u];
                float p_prev = router_probs[prev];
                uint16_t id_prev = expert_ids[prev];
                if (p_cur > p_prev || (p_cur == p_prev && id_cur < id_prev)) {
                    order[pos] = prev;
                    pos--;
                } else {
                    break;
                }
            }
            order[pos] = cur;
        }
    }

    /* Fail-safe keep-all path for invalid/degenerate probabilities */
    if (!probs_valid || sum_all <= 1.0e-30f) {
        out->keep_mask    = full_mask;
        out->skip_mask    = 0u;
        out->n_kept       = top_k;
        out->n_skipped    = 0u;
        out->n_ram_hits   = n_ram_hits;
        out->n_cold_kept  = n_cold_total;
        out->guard_reason = (uint32_t)Q4_ACE_GUARD_INVALID_PROBS;
        out->token_alpha  = 1.0f;
        out->l2_norm_ratio = 1.0f;
        const float w_uni = scale / (float)top_k;
        for (uint32_t i = 0u; i < top_k; i++) {
            out->calibrated_weights[i] = w_uni;
            out->kept_expert_ids[i]    = expert_ids[order[i]];
            out->kept_weights[i]       = w_uni;
        }
        atomic_fetch_add_explicit(&ctx->st_cold_kept, (uint64_t)n_cold_total, memory_order_relaxed);
        return Q4_ACE_OK;
    }

    /* Compute normalized top-k probabilities, Shannon entropy H(q), and top-4 mass */
    float q_norm[Q4_ACE_MAX_TOP_K];
    const float inv_sum = 1.0f / sum_all;
    float entropy_nats = 0.0f;
    float top4_mass = 0.0f;
    const uint32_t prot_r = (ctx->cfg.protected_top_r >= Q4_ACE_PROTECTED_TOP_R)
                          ? (uint32_t)ctx->cfg.protected_top_r
                          : Q4_ACE_PROTECTED_TOP_R;

    for (uint32_t r = 0u; r < top_k; r++) {
        uint32_t idx = order[r];
        float qr = router_probs[idx] * inv_sum;
        q_norm[idx] = qr;
        if (qr > 0.0f) {
            entropy_nats -= qr * logf(qr);
        }
        if (r < prot_r) {
            top4_mass += qr;
        }
    }
    if (entropy_nats < 0.0f) entropy_nats = 0.0f;
    const float max_ent = (top_k > 1u) ? logf((float)top_k) : 1.0f;
    const float entropy_norm = (top_k > 1u && max_ent > 0.0f) ? (entropy_nats / max_ent) : 0.0f;

    out->router_entropy_nats = entropy_nats;
    out->router_entropy_norm = entropy_norm;
    out->top4_mass_ratio     = top4_mass;
    out->n_ram_hits          = n_ram_hits;

    float base_thresh = ctx->has_layer_thresh
                      ? ctx->layer_thresh[layer_id]
                      : ctx->cfg.default_score_thresh;
    float effective_thresh = base_thresh;
    uint32_t max_skips_eff = (uint32_t)ctx->cfg.max_skips_per_layer;
    if (max_skips_eff > Q4_ACE_MAX_ALLOWED_SKIPS) {
        max_skips_eff = Q4_ACE_MAX_ALLOWED_SKIPS;
    }

    uint32_t guard_reason = (uint32_t)Q4_ACE_GUARD_NONE;
    bool skip_allowed = true;

    /* Guard 1: Master disable or 16 GB RAM-resident invariant */
    if (!ctx->cfg.enabled) {
        skip_allowed = false;
        guard_reason = (uint32_t)Q4_ACE_GUARD_DISABLED;
    } else if (ctx->cfg.ram_resident_mode) {
        skip_allowed = false;
        guard_reason = (uint32_t)Q4_ACE_GUARD_RAM_RESIDENT;
    } else if (n_cold_total == 0u) {
        /* 100% RAM cache hit -> 0 cold misses -> 0 skips */
        skip_allowed = false;
        guard_reason = (uint32_t)Q4_ACE_GUARD_ALL_CACHED;
    } else if ((token_flags & Q4_ACE_TOK_FLAG_NO_SKIP) != 0u ||
               (((token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) != 0u) &&
                ctx->cfg.arabic_hard_disable)) {
        /* Explicit Arabic / NO_SKIP protection */
        skip_allowed = false;
        guard_reason = (uint32_t)Q4_ACE_GUARD_ARABIC_PROTECTED;
        atomic_fetch_add_explicit(&ctx->st_arabic_guard_overrides, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->st_entropy_guard_overrides, 1ULL, memory_order_relaxed);
    } else {
        float ent_guard = ctx->cfg.entropy_guard_thresh;
        float ent_tight = ctx->cfg.entropy_tighten_nats;
        bool arabic_soft = ((token_flags & Q4_ACE_TOK_FLAG_ARABIC_PROTECT) != 0u) &&
                           !ctx->cfg.arabic_hard_disable;
        if (arabic_soft) {
            ent_guard *= ctx->cfg.arabic_entropy_scale;
            ent_tight *= ctx->cfg.arabic_entropy_scale;
            effective_thresh *= 0.5f;
            if (max_skips_eff > 1u) max_skips_eff = 1u;
        }

        /* Guard 2: High-entropy router uncertainty -> disable skipping */
        if (entropy_nats > ent_guard) {
            skip_allowed = false;
            guard_reason = (uint32_t)Q4_ACE_GUARD_HIGH_ENTROPY;
            atomic_fetch_add_explicit(&ctx->st_entropy_guard_overrides, 1ULL, memory_order_relaxed);
            if (arabic_soft) {
                atomic_fetch_add_explicit(&ctx->st_arabic_guard_overrides, 1ULL, memory_order_relaxed);
            }
        } else if (top4_mass < ctx->cfg.top4_mass_guard_min) {
            /* Guard 3: Dispersed top-4 mass -> disable skipping */
            skip_allowed = false;
            guard_reason = (uint32_t)Q4_ACE_GUARD_LOW_TOP4_MASS;
            atomic_fetch_add_explicit(&ctx->st_top4_mass_guard_overrides, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->st_entropy_guard_overrides, 1ULL, memory_order_relaxed);
        } else if (ent_tight > 0.0f && ent_tight < ent_guard && entropy_nats > ent_tight) {
            /* Guard 4: Linear threshold tightening in borderline entropy band */
            float frac = (ent_guard - entropy_nats) / (ent_guard - ent_tight);
            if (frac < 0.0f) frac = 0.0f;
            if (frac > 1.0f) frac = 1.0f;
            effective_thresh *= frac;
            if (max_skips_eff > 1u) max_skips_eff = 1u;
            guard_reason = (uint32_t)Q4_ACE_GUARD_ENTROPY_TIGHTENED;
            atomic_fetch_add_explicit(&ctx->st_entropy_guard_overrides, 1ULL, memory_order_relaxed);
        } else if (arabic_soft) {
            guard_reason = (uint32_t)Q4_ACE_GUARD_ARABIC_PROTECTED;
            atomic_fetch_add_explicit(&ctx->st_arabic_guard_overrides, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&ctx->st_entropy_guard_overrides, 1ULL, memory_order_relaxed);
        }
    }

    uint32_t keep_mask = full_mask;
    uint32_t n_skipped = 0u;
    uint64_t bytes_saved = 0ULL;

    /* Evaluate ONLY uncached cold-miss candidates strictly at rank >= prot_r (ranks 4..7) */
    if (skip_allowed && max_skips_eff > 0u && top_k > prot_r && effective_thresh > 0.0f) {
        ace_candidate_t cands[Q4_ACE_MAX_TOP_K];
        uint32_t n_cands = 0u;

        for (uint32_t r = prot_r; r < top_k; r++) {
            uint32_t idx = order[r];
            /* HARD INVARIANT: NEVER skip RAM-resident hot experts! */
            if (is_cached[idx]) continue;
            uint16_t eid = expert_ids[idx];
            float gsp = q4_ace_get_gsp(ctx, layer_id, (uint32_t)eid);
            float score = q_norm[idx] * gsp;
            cands[n_cands].slot_idx  = idx;
            cands[n_cands].rank      = r;
            cands[n_cands].expert_id = eid;
            cands[n_cands].prob_norm = q_norm[idx];
            cands[n_cands].score     = score;
            cands[n_cands].bytes     = expert_bytes ? expert_bytes[idx] : def_bytes;
            n_cands++;
        }

        /* Sort eligible cold-miss candidates ascending by ACE contribution score */
        for (uint32_t i = 1u; i < n_cands; i++) {
            ace_candidate_t key = cands[i];
            uint32_t pos = i;
            while (pos > 0u) {
                const ace_candidate_t *prev = &cands[pos - 1u];
                bool less = (key.score < prev->score) ||
                            (key.score == prev->score && key.rank > prev->rank) ||
                            (key.score == prev->score && key.rank == prev->rank &&
                             key.expert_id > prev->expert_id);
                if (less) {
                    cands[pos] = *prev;
                    pos--;
                } else {
                    break;
                }
            }
            cands[pos] = key;
        }

        float kept_mass = 1.0f;
        for (uint32_t c = 0u; c < n_cands && n_skipped < max_skips_eff; c++) {
            if (cands[c].score >= effective_thresh) {
                break;
            }
            float next_mass = kept_mass - cands[c].prob_norm;
            /* Respect Watch-Your-Norms kept-mass guardrail */
            if (next_mass + 1.0e-6f < ctx->cfg.min_kept_mass_ratio) {
                continue;
            }
            keep_mask &= ~(1u << cands[c].slot_idx);
            kept_mass = next_mass;
            n_skipped++;
            bytes_saved += (uint64_t)cands[c].bytes;
        }
    }

    /* Compute exact Watch-Your-Norms Eq. 4 calibrated weights (dsp/moe_fused.c:3972-3982) */
    const float token_alpha = q4_ace_apply_token_alpha(router_probs, top_k, keep_mask,
                                                       scale, out->calibrated_weights);

    /* Diagnostic L2 norm ratio + compacted kept_expert_ids / kept_weights */
    float denom = sum_all;
    if (denom < Q4_ACE_EQ4_DENOM_FLOOR) denom = Q4_ACE_EQ4_DENOM_FLOOR;
    const float inv_w = scale / denom;
    float sum_w_all_sq = 0.0f;
    float sum_w_kept_sq = 0.0f;
    uint32_t n_kept = 0u;

    for (uint32_t r = 0u; r < top_k; r++) {
        uint32_t idx = order[r];
        float w_full = router_probs[idx] * inv_w;
        sum_w_all_sq += w_full * w_full;
        if ((keep_mask & (1u << idx)) != 0u) {
            float wc = out->calibrated_weights[idx];
            sum_w_kept_sq += wc * wc;
            out->kept_expert_ids[n_kept] = expert_ids[idx];
            out->kept_weights[n_kept]    = wc;
            n_kept++;
        }
    }

    const uint32_t n_cold_kept = n_cold_total - n_skipped;
    out->keep_mask        = keep_mask;
    out->skip_mask        = full_mask & (~keep_mask);
    out->n_kept           = n_kept;
    out->n_skipped        = n_skipped;
    out->n_cold_kept      = n_cold_kept;
    out->ufs_bytes_saved  = bytes_saved;
    out->guard_reason     = guard_reason;
    out->token_alpha      = token_alpha;
    out->effective_thresh = effective_thresh;
    out->l2_norm_ratio    = (sum_w_all_sq > 0.0f) ? sqrtf(sum_w_kept_sq / sum_w_all_sq) : 1.0f;

    atomic_fetch_add_explicit(&ctx->st_cold_kept, (uint64_t)n_cold_kept, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->st_cold_skipped, (uint64_t)n_skipped, memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->st_ufs_bytes_saved, bytes_saved, memory_order_relaxed);
    return Q4_ACE_OK;
}
