/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_flux2k_v8.c — Harmony V8 FLUX.2-klein-4B Universal 8 GB / 16 GB
 *                      Host C11 Planner, n_txt Pad-Trim, 4D mRoPE, and
 *                      Q4_HMX_CROTON_V2 (Q4C2) Verifier / Reference Evaluator.
 *
 * Base ARMv8.0-A ISA strictly enforced on aarch64 (zero dotprod/i8mm/fullfp16 leaks).
 */

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_img_flux2k_v8.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Scalar Helpers (Pure ISO C11, Zero Unaligned UB)
 * ========================================================================= */

static inline float v8_f16_to_f32(uint16_t h) {
    return q4_img_flux2k_v8_f16_to_f32(h);
}

static inline float v8_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float v8_read_svd_u16(const uint8_t *p, uint16_t svd_qtype) {
    uint16_t bits = 0u;
    memcpy(&bits, p, sizeof(bits));
    return (svd_qtype == (uint16_t)Q4_QT_BF16) ? v8_bf16_to_f32(bits) : v8_f16_to_f32(bits);
}

static inline float v8_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void v8_fwht64_apply_row(float *dst, const float *src, uint32_t K,
                                uint32_t seed, int inverse) {
    const uint64_t sign_lo = (seed == Q4_FWHT_SEED_CANONICAL) ? Q4_FWHT_SIGN_LO : 0ULL;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if (!inverse && ((sign_lo >> i) & 1ULL)) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j];
                    float b = buf[base + j + step];
                    buf[base + j]        = a + b;
                    buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = buf[i] * 0.125f;
            if (inverse && ((sign_lo >> i) & 1ULL)) v = -v;
            dst[k0 + i] = v;
        }
    }
}

static uint64_t v8_mat_bytes_analytical(uint32_t N, uint32_t K, int is_s8_chained, uint32_t svd_rank) {
    if (is_s8_chained) {
        uint32_t kt = (K <= 4096u) ? K : 3072u;
        if (K % kt != 0u) kt = 1024u;
        uint64_t units = (uint64_t)(N / 64u) * (uint64_t)(K / kt);
        return 128ULL + units * ((uint64_t)64u * kt + 1024ULL + 256ULL);
    }
    uint64_t units = (uint64_t)(N / 64u) * (uint64_t)(K / 64u);
    uint64_t w4_b  = 128ULL + units * (2048ULL + 256ULL);
    uint64_t svd_b = ((uint64_t)N * svd_rank + (uint64_t)svd_rank * K) * 2ULL;
    return w4_b + svd_b;
}

/* =========================================================================
 * 1. Universal 8 GB / 16 GB Memory-Tier Planner
 * ========================================================================= */

uint32_t q4_img_flux2k_v8_compute_trim_ntxt(uint32_t active_tok,
                                            uint32_t min_ntxt,
                                            uint32_t max_ntxt) {
    if (min_ntxt == 0u) min_ntxt = 32u;
    if (max_ntxt < min_ntxt) max_ntxt = min_ntxt;
    if (active_tok == 0u) return min_ntxt;
    uint32_t aligned = (active_tok + 31u) & ~31u;
    if (aligned < min_ntxt) aligned = min_ntxt;
    if (aligned > max_ntxt) aligned = max_ntxt;
    return aligned;
}

int q4_img_flux2k_v8_plan_memory(uint32_t ram_total_mib,
                                 q4_img_flux2k_v8_profile_t profile,
                                 uint32_t img_h,
                                 uint32_t img_w,
                                 uint32_t active_txt_tok,
                                 uint32_t n_ref_images,
                                 q4_img_flux2k_v8_mem_plan_t *out_plan) {
    if (!out_plan) return Q4_ERR_INVALID_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (ram_total_mib < 4096u || img_h < 64u || img_w < 64u ||
        (img_h & 15u) != 0u || (img_w & 15u) != 0u || img_h > 4096u || img_w > 4096u ||
        n_ref_images > 8u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (profile != Q4_IMG_FLUX2K_V8_PROF_UNIVERSAL_8GB &&
        profile != Q4_IMG_FLUX2K_V8_PROF_PRO_16GB) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t H   = 3072u;
    const uint32_t MLP = 9216u;
    const uint32_t r   = 32u;
    const int is_pro   = (profile == Q4_IMG_FLUX2K_V8_PROF_PRO_16GB) ? 1 : 0;

    /* 9 pinned BF16 globals (matches pack_flux2_klein_v8.py exactly) */
    const uint64_t dit_global_b = (
        (uint64_t)H * 128ULL + (uint64_t)H * 7680ULL + (uint64_t)H * 256ULL +
        (uint64_t)H * H + (uint64_t)(6u * H + 6u * H + 3u * H + 2u * H) * H +
        128ULL * H
    ) * 2ULL;

    uint64_t dit_blk_b = 0ULL;
    for (uint32_t b = 0u; b < 5u; b++) {
        int a_s8 = is_pro ? 1 : 0;
        int f_s8 = (is_pro && b == 0u) ? 1 : 0;
        dit_blk_b += 2ULL * (
            v8_mat_bytes_analytical(3u * H, H, a_s8, r) +
            v8_mat_bytes_analytical(H, H, a_s8, r) +
            v8_mat_bytes_analytical(2u * MLP, H, f_s8, r) +
            v8_mat_bytes_analytical(H, MLP, f_s8, r)
        );
    }
    for (uint32_t b = 0u; b < 20u; b++) {
        int s_s8 = (is_pro && b == 19u) ? 1 : 0;
        dit_blk_b += v8_mat_bytes_analytical(3u * H + 2u * MLP, H, s_s8, r) +
                     v8_mat_bytes_analytical(H, H + MLP, s_s8, r);
    }
    const uint64_t dit_total_b = dit_global_b + dit_blk_b;

    /* 27-layer Qwen3-4B TE: W4_G64_CROT + O_DIRECT embed_tokens (Q8 for 8GB, BF16 for Pro) */
    const uint64_t te_layer_b =
        v8_mat_bytes_analytical(4096u, 2560u, 0, 0u) +
        2ULL * v8_mat_bytes_analytical(1024u, 2560u, 0, 0u) +
        v8_mat_bytes_analytical(2560u, 4096u, 0, 0u) +
        2ULL * v8_mat_bytes_analytical(9728u, 2560u, 0, 0u) +
        v8_mat_bytes_analytical(2560u, 9728u, 0, 0u);
    const uint64_t vocab = 151936ULL;
    const uint64_t te_embed_b = is_pro
                              ? (vocab * 2560ULL * 2ULL)
                              : ((vocab * 2560ULL * 33ULL) / 32ULL);
    const uint64_t te_total_b  = 27ULL * te_layer_b + te_embed_b;
    const uint64_t vae_total_b = 246ULL * 1024ULL * 1024ULL; /* ~0.24 GiB */

    const uint64_t mib = 1024ULL * 1024ULL;
    const uint32_t dit_mib = (uint32_t)((dit_total_b + mib - 1ULL) / mib);
    const uint32_t te_mib  = (uint32_t)((te_total_b  + mib - 1ULL) / mib);
    const uint32_t vae_mib = (uint32_t)((vae_total_b + mib - 1ULL) / mib);

    /* Largest single double-block weight footprint for 2-slab streaming */
    const uint64_t max_dbl_b = 2ULL * (
        v8_mat_bytes_analytical(3u * H, H, is_pro ? 1 : 0, r) +
        v8_mat_bytes_analytical(H, H, is_pro ? 1 : 0, r) +
        v8_mat_bytes_analytical(2u * MLP, H, 0, r) +
        v8_mat_bytes_analytical(H, MLP, 0, r)
    );

    const uint32_t img_hp = img_h >> 4;
    const uint32_t img_wp = img_w >> 4;
    const uint32_t img_tok = img_hp * img_wp;
    const uint32_t ref_tok = n_ref_images * img_tok;
    const uint32_t n_txt_trim = q4_img_flux2k_v8_compute_trim_ntxt(active_txt_tok, 32u, 512u);
    /* DiT keeps full n_txt=512 by default (Flux2Transformer2DModel uses <|endoftext|>
     * pad tokens as learned attention sinks; trimming is lossless for Qwen3-4B TE only). */
    const uint32_t tot_tok = 512u + img_tok + ref_tok;

    /* Activation/scratch scaling with sequence length (~246 MiB @ 1536 tok, scales linearly) */
    const uint32_t act_mib = 180u + (uint32_t)(((uint64_t)tot_tok * 64ULL) / 1024ULL);

    /* Choose resident mode only when >= 12 GiB RAM and dit + act + 2048 reserve fits cleanly */
    const uint32_t lmkd_res = 2048u;
    const uint32_t resident_peak = dit_mib + act_mib + 420u;
    const uint32_t stream_peak   = (uint32_t)(((2ULL * max_dbl_b + mib - 1ULL) / mib)) +
                                   act_mib + 160u + 1075u;

    q4_img_flux2k_v8_mem_mode_t mode = Q4_IMG_FLUX2K_V8_MEM_STREAM_2SLAB;
    uint32_t peak_mib = stream_peak;
    if (ram_total_mib >= 12288u && (resident_peak + lmkd_res) <= ram_total_mib) {
        mode = Q4_IMG_FLUX2K_V8_MEM_RESIDENT_16GB;
        peak_mib = resident_peak;
    }

    out_plan->profile            = profile;
    out_plan->mem_mode           = mode;
    out_plan->ram_total_mib      = ram_total_mib;
    out_plan->lmkd_reserve_mib   = lmkd_res;
    out_plan->dit_disk_mib       = dit_mib;
    out_plan->te_27l_disk_mib    = te_mib;
    out_plan->vae_disk_mib       = vae_mib;
    out_plan->total_download_mib = dit_mib + te_mib + vae_mib;
    out_plan->peak_ram_mib       = peak_mib;
    out_plan->n_txt_full         = 512u;
    out_plan->n_txt_trimmed      = n_txt_trim;
    out_plan->img_tokens         = img_tok;
    out_plan->ref_tokens         = ref_tok;
    out_plan->total_seq_tokens   = tot_tok;
    out_plan->fits_lmkd_budget   = (peak_mib + lmkd_res <= ram_total_mib) ? 1u : 0u;
    out_plan->fits_8gb_ceiling   = (peak_mib < 2560u) ? 1u : 0u;
    return Q4_OK;
}

/* =========================================================================
 * 2. Exact n_txt Pad-Trim & 4D Interleaved mRoPE Builder
 * ========================================================================= */

int q4_img_flux2k_v8_trim_prompt_embeds(float *dst,
                                        uint32_t dst_cap_tokens,
                                        const float *src,
                                        uint32_t full_n_txt,
                                        uint32_t active_tok,
                                        uint32_t embed_dim,
                                        uint32_t *out_trimmed_n_txt) {
    if (!dst || !src || !out_trimmed_n_txt || full_n_txt == 0u || embed_dim == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (active_tok > full_n_txt) return Q4_ERR_INVALID_ARG;
    const uint32_t trimmed = q4_img_flux2k_v8_compute_trim_ntxt(active_tok, 32u, full_n_txt);
    if (trimmed > dst_cap_tokens) return Q4_ERR_INVALID_ARG;

    /* Overflow-safe byte size check */
    const uint64_t row_bytes64 = (uint64_t)embed_dim * (uint64_t)sizeof(float);
    if (row_bytes64 > (uint64_t)SIZE_MAX / (uint64_t)trimmed) return Q4_ERR_INVALID_ARG;

    if (active_tok > 0u) {
        memmove(dst, src, (size_t)((uint64_t)active_tok * row_bytes64));
    }
    if (trimmed > active_tok) {
        memset(dst + (size_t)active_tok * embed_dim, 0,
               (size_t)((uint64_t)(trimmed - active_tok) * row_bytes64));
    }
    *out_trimmed_n_txt = trimmed;
    return Q4_OK;
}

int q4_img_flux2k_v8_build_mrope_4d(uint32_t n_txt,
                                    uint32_t img_hp,
                                    uint32_t img_wp,
                                    const q4_img_flux2k_ref_grid_t *refs,
                                    uint32_t n_refs,
                                    float theta,
                                    float *cos_out,
                                    float *sin_out,
                                    uint32_t max_tokens,
                                    uint32_t *out_n_tokens) {
    if (!cos_out || !sin_out || !out_n_tokens) return Q4_ERR_INVALID_ARG;
    if (img_hp == 0u || img_wp == 0u || (n_refs > 0u && !refs)) return Q4_ERR_INVALID_ARG;
    if (!isfinite(theta)) return Q4_ERR_INVALID_ARG;
    if (theta <= 0.0f) theta = 2000.0f;

    if (n_txt > max_tokens) return Q4_ERR_INVALID_ARG;
    uint64_t total64 = (uint64_t)n_txt;
    const uint64_t img_tok64 = (uint64_t)img_hp * (uint64_t)img_wp;
    if (img_tok64 > (uint64_t)max_tokens - total64) return Q4_ERR_INVALID_ARG;
    total64 += img_tok64;
    for (uint32_t r = 0u; r < n_refs; r++) {
        if (refs[r].h_patches == 0u || refs[r].w_patches == 0u) return Q4_ERR_INVALID_ARG;
        const uint64_t r_tok64 = (uint64_t)refs[r].h_patches * (uint64_t)refs[r].w_patches;
        if (r_tok64 > (uint64_t)max_tokens - total64) return Q4_ERR_INVALID_ARG;
        total64 += r_tok64;
    }
    if (total64 == 0ULL) return Q4_ERR_INVALID_ARG;

    /* 4 axes x 32 dims = 128 head_dim => 16 complex pairs per axis (64 total) */
    double inv_freq[16];
    const double log_theta = log((double)theta);
    for (uint32_t p = 0u; p < 16u; p++) {
        inv_freq[p] = exp(-((double)(2u * p) / 32.0) * log_theta);
    }

    uint32_t tok = 0u;
    /* 1. Text tokens: pos = (0, 0, 0, l) */
    for (uint32_t l = 0u; l < n_txt; l++, tok++) {
        float *co = cos_out + (size_t)tok * 64u;
        float *so = sin_out + (size_t)tok * 64u;
        for (uint32_t p = 0u; p < 48u; p++) {
            co[p] = 1.0f;
            so[p] = 0.0f;
        }
        for (uint32_t p = 0u; p < 16u; p++) {
            double ang = (double)l * inv_freq[p];
            co[48u + p] = (float)cos(ang);
            so[48u + p] = (float)sin(ang);
        }
    }

    /* 2. Target image patches: pos = (0, y, x, 0) */
    for (uint32_t y = 0u; y < img_hp; y++) {
        for (uint32_t x = 0u; x < img_wp; x++, tok++) {
            float *co = cos_out + (size_t)tok * 64u;
            float *so = sin_out + (size_t)tok * 64u;
            for (uint32_t p = 0u; p < 16u; p++) {
                double ay = (double)y * inv_freq[p];
                double ax = (double)x * inv_freq[p];
                co[0u  + p] = 1.0f;            so[0u  + p] = 0.0f;
                co[16u + p] = (float)cos(ay);  so[16u + p] = (float)sin(ay);
                co[32u + p] = (float)cos(ax);  so[32u + p] = (float)sin(ax);
                co[48u + p] = 1.0f;            so[48u + p] = 0.0f;
            }
        }
    }

    /* 3. Multi-ref / Arabic glyph conditioning slots: pos = (10 + 10*r, y, x, 0) */
    for (uint32_t r = 0u; r < n_refs; r++) {
        const uint32_t t_id = (refs[r].axis0_id != 0u) ? refs[r].axis0_id : (10u + 10u * r);
        for (uint32_t y = 0u; y < refs[r].h_patches; y++) {
            for (uint32_t x = 0u; x < refs[r].w_patches; x++, tok++) {
                float *co = cos_out + (size_t)tok * 64u;
                float *so = sin_out + (size_t)tok * 64u;
                for (uint32_t p = 0u; p < 16u; p++) {
                    double at = (double)t_id * inv_freq[p];
                    double ay = (double)y * inv_freq[p];
                    double ax = (double)x * inv_freq[p];
                    co[0u  + p] = (float)cos(at);  so[0u  + p] = (float)sin(at);
                    co[16u + p] = (float)cos(ay);  so[16u + p] = (float)sin(ay);
                    co[32u + p] = (float)cos(ax);  so[32u + p] = (float)sin(ax);
                    co[48u + p] = 1.0f;            so[48u + p] = 0.0f;
                }
            }
        }
    }

    *out_n_tokens = tok;
    return Q4_OK;
}

/* =========================================================================
 * 3. IEEE 802.3 CRC32 & Fail-Closed Q4C2 Verifier / Dequantizer / Ref GEMM
 * ========================================================================= */

uint32_t q4_img_flux2k_v8_crc32(const uint8_t *data, size_t len) {
    if (!data && len > 0u) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

int q4_img_flux2k_v8_verify_cv2_blob(const uint8_t *blob,
                                     size_t blob_bytes,
                                     q4_hmx_cv2_hdr_t *out_hdr) {
    if (!blob || blob_bytes < Q4_HMX_CV2_HDR_BYTES) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t hdr;
    memcpy(&hdr, blob, sizeof(hdr));
    if (q4_hmx_cv2_validate_hdr(&hdr, (uint64_t)blob_bytes) != 0) {
        return Q4_ERR_INVALID_ARG;
    }

    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_CRC32) != 0u) {
        uint32_t calc = q4_img_flux2k_v8_crc32(blob + Q4_HMX_CV2_HDR_BYTES,
                                               (size_t)hdr.total_bytes - Q4_HMX_CV2_HDR_BYTES);
        if (calc != hdr.crc32_payload) return Q4_ERR_INVALID_ARG;
    }

    const uint64_t n_units = (uint64_t)hdr.n_blk64 * (uint64_t)hdr.n_k_chunks;

    /* Validate precomputed bias_hilo exponent shift & ib invariants */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *bp = blob + hdr.bias_off + (size_t)(u * Q4_HMX_CV2_BIAS_HILO_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                const uint8_t *hp = bp + (size_t)half * 512u;
                for (uint32_t c = 0u; c < 32u; c++) {
                    uint32_t exp_hi = 0u, ib_hi = 0u, exp_lo = 0u, ib_lo = 0u;
                    memcpy(&exp_hi, hp + 0u   + (size_t)c * 4u, 4u);
                    memcpy(&ib_hi,  hp + 128u + (size_t)c * 4u, 4u);
                    memcpy(&exp_lo, hp + 256u + (size_t)c * 4u, 4u);
                    memcpy(&ib_lo,  hp + 384u + (size_t)c * 4u, 4u);
                    if ((exp_hi & 0x3FFu) != 0u || (exp_hi >> 10) > 16u) {
                        return Q4_ERR_INVALID_ARG;
                    }
                    uint32_t p_sh = 16u - (exp_hi >> 10);
                    if (exp_lo != ((24u - p_sh) << 10) || ib_hi != ib_lo) {
                        return Q4_ERR_INVALID_ARG;
                    }
                }
            }
        }
    }

    /* Validate finite FP32 sc_eff sidecar */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *sp = blob + hdr.sceff_off + (size_t)(u * Q4_HMX_CV2_SCEFF_BYTES);
            for (uint32_t c = 0u; c < 64u; c++) {
                float sc_v = 0.0f;
                memcpy(&sc_v, sp + (size_t)c * 4u, 4u);
                if (!isfinite(sc_v)) return Q4_ERR_INVALID_ARG;
            }
        }
    }

    /* Validate finite FP32 s_row in raw stats sidecar */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *stp = blob + hdr.stats_off + (size_t)(u * Q4_HMX_CV2_STATS_BYTES) + 512u;
            for (uint32_t c = 0u; c < 64u; c++) {
                float sr_v = 0.0f;
                memcpy(&sr_v, stp + (size_t)c * 4u, 4u);
                if (!isfinite(sr_v)) return Q4_ERR_INVALID_ARG;
            }
        }
    }

    /* Validate finite FP16/BF16 weights in companion SVD factors */
    if ((hdr.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u && hdr.svd_rank > 0u) {
        const size_t a_cnt = (size_t)hdr.n_rows * (size_t)hdr.svd_rank;
        const size_t b_cnt = (size_t)hdr.svd_rank * (size_t)hdr.k_cols;
        const uint8_t *ap = blob + hdr.svd_a_off;
        const uint8_t *bp = blob + hdr.svd_b_off;
        for (size_t i = 0u; i < a_cnt; i++) {
            if (!isfinite(v8_read_svd_u16(ap + i * 2u, hdr.svd_qtype))) return Q4_ERR_INVALID_ARG;
        }
        for (size_t i = 0u; i < b_cnt; i++) {
            if (!isfinite(v8_read_svd_u16(bp + i * 2u, hdr.svd_qtype))) return Q4_ERR_INVALID_ARG;
        }
    }

    /* Non-FTZ FP16 scale audit for W4_G64_CROT compact metadata */
    if (hdr.fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT &&
        (hdr.flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0u) {
        for (uint64_t u = 0ULL; u < n_units; u++) {
            const uint8_t *mp = blob + hdr.sceff_off + (size_t)(u * Q4_HMX_CV2_W4_META_BYTES);
            for (uint32_t c = 0u; c < 64u; c++) {
                uint16_t s16 = 0u;
                memcpy(&s16, mp + (size_t)c * 2u, 2u);
                uint32_t exp5 = (s16 >> 10) & 0x1Fu;
                uint32_t man  = s16 & 0x03FFu;
                if (exp5 == 31u || (exp5 == 0u && man != 0u)) {
                    return Q4_ERR_INVALID_ARG; /* NaN / Inf / subnormal rejected! */
                }
            }
        }
    }

    if (out_hdr) *out_hdr = hdr;
    return Q4_OK;
}

int q4_img_flux2k_v8_dequant_cv2(const uint8_t *blob,
                                 size_t blob_bytes,
                                 float *w_out_f32,
                                 size_t w_out_elems) {
    if (!w_out_f32) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;

    const uint64_t elems64 = (uint64_t)h.n_rows * (uint64_t)h.k_cols;
    if (elems64 > (uint64_t)w_out_elems) return Q4_ERR_INVALID_ARG;

    const uint32_t N = h.n_rows;
    const uint32_t K = h.k_cols;
    const float inv_sh = v8_exp2_neg_bias(h.scale_exp_bias);
    const int use_fwht = ((h.flags & Q4_HMX_CV2_FLAG_FWHT64) != 0u) ? 1 : 0;

    float *row_tmp = use_fwht ? (float *)calloc((size_t)K, sizeof(float)) : NULL;
    if (use_fwht && !row_tmp) return Q4_ERR_INTERNAL;
    memset(w_out_f32, 0, (size_t)elems64 * sizeof(float));

    for (uint32_t b = 0u; b < h.n_blk64; b++) {
        for (uint32_t lc = 0u; lc < 64u; lc++) {
            const uint32_t row  = b * 64u + lc;
            const uint32_t half = lc >> 5;
            const uint32_t c32  = lc & 31u;
            float *dst_row = use_fwht ? row_tmp : (w_out_f32 + (size_t)row * K);

            if (h.fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
                const uint32_t kt = h.k_tile;
                const uint32_t ng = kt >> 6;
                const size_t half_b = (size_t)32u * kt;
                for (uint32_t ki = 0u; ki < h.n_k_chunks; ki++) {
                    const uint32_t unit = b * h.n_k_chunks + ki;
                    const int8_t *w_h = (const int8_t *)(blob + h.wgt_off +
                                        (size_t)unit * h.blk_wgt_stride + (size_t)half * half_b);
                    float s_row = 1.0f;
                    if ((h.flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        memcpy(&s_row, blob + h.stats_off + (size_t)unit * Q4_HMX_CV2_STATS_BYTES +
                               512u + (size_t)lc * 4u, 4u);
                    } else if ((h.flags & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) ==
                               (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) {
                        float sc_eff = 0.0f;
                        uint32_t exp_hi = 0u;
                        memcpy(&sc_eff, blob + h.sceff_off + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES +
                               (size_t)lc * 4u, 4u);
                        memcpy(&exp_hi, blob + h.bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                               (size_t)half * 512u + (size_t)c32 * 4u, 4u);
                        uint32_t e_hi = exp_hi >> 10;
                        if (e_hi > 16u) { free(row_tmp); return Q4_ERR_INVALID_ARG; }
                        uint32_t p_sh = 16u - e_hi;
                        s_row = sc_eff * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t g = 0u; g < ng; g++) {
                        const int8_t *cg = w_h + (size_t)g * 2048u;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            dst_row[ki * kt + g * 64u + k] =
                                (float)cg[q4_hmx_cv2_s8_crot_idx(c32, k)] * s_row;
                        }
                    }
                }
            } else if (h.fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
                for (uint32_t g = 0u; g < h.n_k_chunks; g++) {
                    const uint32_t unit = b * h.n_k_chunks + g;
                    const int8_t *cg = (const int8_t *)(blob + h.wgt_off +
                                       (size_t)unit * 4096u + (size_t)half * 2048u);
                    float s_g = 1.0f;
                    if ((h.flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
                        memcpy(&s_g, blob + h.stats_off + (size_t)unit * Q4_HMX_CV2_STATS_BYTES +
                               512u + (size_t)lc * 4u, 4u);
                    } else {
                        float sc_eff = 0.0f;
                        uint32_t exp_hi = 0u;
                        memcpy(&sc_eff, blob + h.sceff_off + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES +
                               (size_t)lc * 4u, 4u);
                        memcpy(&exp_hi, blob + h.bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES +
                               (size_t)half * 512u + (size_t)c32 * 4u, 4u);
                        uint32_t e_hi = exp_hi >> 10;
                        if (e_hi > 16u) { free(row_tmp); return Q4_ERR_INVALID_ARG; }
                        uint32_t p_sh = 16u - e_hi;
                        s_g = sc_eff * ldexpf(1.0f, -(int)p_sh);
                    }
                    for (uint32_t k = 0u; k < 64u; k++) {
                        dst_row[g * 64u + k] = (float)cg[q4_hmx_cv2_s8_crot_idx(c32, k)] * s_g;
                    }
                }
            } else { /* Q4_HMX_CV2_FMT_W4_G64_CROT */
                for (uint32_t g = 0u; g < h.n_k_chunks; g++) {
                    const uint32_t unit = b * h.n_k_chunks + g;
                    const uint8_t *wh = blob + h.wgt_off + (size_t)unit * 2048u + (size_t)half * 1024u;
                    uint16_t s16 = 0u;
                    memcpy(&s16, blob + h.sceff_off + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES +
                           (size_t)lc * 2u, 2u);
                    float s_g = v8_f16_to_f32(s16) * inv_sh;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        uint32_t idx  = q4_hmx_cv2_s8_crot_idx(c32, k);
                        uint32_t k4   = idx >> 7;
                        uint32_t lane = idx & 127u;
                        uint8_t  pk   = wh[(size_t)(k4 >> 1) * 128u + lane];
                        uint32_t q4   = (k4 & 1u) ? ((uint32_t)pk >> 4) : ((uint32_t)pk & 0x0Fu);
                        int32_t  s8   = (int32_t)(q4 * 2u) - 15;
                        dst_row[g * 64u + k] = (float)s8 * s_g;
                    }
                }
            }

            if (use_fwht) {
                v8_fwht64_apply_row(w_out_f32 + (size_t)row * K, row_tmp, K, h.fwht_seed, 1);
            }
        }
    }

    if ((h.flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u && h.svd_rank > 0u) {
        const uint32_t r = h.svd_rank;
        const uint8_t *a_base = blob + h.svd_a_off;
        const uint8_t *b_base = blob + h.svd_b_off;
        for (uint32_t n = 0u; n < N; n++) {
            float *wr = w_out_f32 + (size_t)n * K;
            for (uint32_t j = 0u; j < r; j++) {
                float a_nj = v8_read_svd_u16(a_base + ((size_t)n * r + j) * 2u, h.svd_qtype);
                const uint8_t *bj = b_base + ((size_t)j * K) * 2u;
                for (uint32_t k = 0u; k < K; k++) {
                    wr[k] += a_nj * v8_read_svd_u16(bj + (size_t)k * 2u, h.svd_qtype);
                }
            }
        }
    }

    free(row_tmp);
    return Q4_OK;
}

int q4_img_flux2k_v8_gemm_cv2_ref(const uint8_t *blob,
                                  size_t blob_bytes,
                                  const float *X,
                                  float *Y,
                                  const float *bias,
                                  uint32_t M,
                                  uint32_t y_stride,
                                  int accum,
                                  float epi_mul) {
    if (!X || !Y || M == 0u) return Q4_ERR_INVALID_ARG;
    q4_hmx_cv2_hdr_t h;
    int vrc = q4_img_flux2k_v8_verify_cv2_blob(blob, blob_bytes, &h);
    if (vrc != Q4_OK) return vrc;

    const uint32_t N = h.n_rows;
    const uint32_t K = h.k_cols;
    const uint32_t ys = (y_stride != 0u) ? y_stride : N;
    if (ys < N) return Q4_ERR_INVALID_ARG;
    const float mul = (epi_mul != 0.0f) ? epi_mul : 1.0f;

    const size_t w_elems = (size_t)N * (size_t)K;
    float *W = (float *)calloc(w_elems, sizeof(float));
    if (!W) return Q4_ERR_INTERNAL;
    int drc = q4_img_flux2k_v8_dequant_cv2(blob, blob_bytes, W, w_elems);
    if (drc != Q4_OK) { free(W); return drc; }

    for (uint32_t m = 0u; m < M; m++) {
        const float *xm = X + (size_t)m * K;
        float       *ym = Y + (size_t)m * ys;
        for (uint32_t n = 0u; n < N; n++) {
            const float *wn = W + (size_t)n * K;
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                acc += (double)xm[k] * (double)wn[k];
            }
            float val = (float)acc * mul + (bias ? bias[n] : 0.0f);
            ym[n] = accum ? (ym[n] + val) : val;
        }
    }

    free(W);
    return Q4_OK;
}

/* =========================================================================
 * 4. Rule-2 Analytical Cost & FLOP Accounting
 * ========================================================================= */

static double v8_dit_4step_tflops(uint32_t img_tokens, uint32_t ref_tokens, uint32_t n_txt) {
    const double H   = 3072.0;
    const double MLP = 9216.0;
    const double dbl_params_per_stream = 3.0 * H * H + H * H + 2.0 * MLP * H + H * MLP;
    const double sgl_params            = (3.0 * H + 2.0 * MLP) * H + H * (H + MLP);
    const double n_vis = (double)(img_tokens + ref_tokens);
    const double n_tot = n_vis + (double)n_txt;
    const double gemm_step = 5.0 * 2.0 * n_tot * dbl_params_per_stream +
                             20.0 * 2.0 * n_tot * sgl_params;
    const double attn_step = 25.0 * 4.0 * n_tot * n_tot * H;
    return 4.0 * (gemm_step + attn_step) / 1.0e12;
}

int q4_img_flux2k_v8_estimate_cost(const q4_img_flux2k_v8_mem_plan_t *plan,
                                   q4_img_flux2k_v8_cost_t *out_cost) {
    if (!plan || !out_cost || plan->total_download_mib == 0u) return Q4_ERR_INVALID_ARG;
    memset(out_cost, 0, sizeof(*out_cost));

    const double tf_full = v8_dit_4step_tflops(plan->img_tokens, plan->ref_tokens, plan->n_txt_full);
    const double tf_trim = v8_dit_4step_tflops(plan->img_tokens, plan->ref_tokens, plan->n_txt_trimmed);
    out_cost->dit_4step_tflops_full      = tf_full;
    out_cost->dit_4step_tflops_trimmed   = tf_trim;
    out_cost->trim_flop_savings_pct      = (tf_full > 0.0) ? (100.0 * (1.0 - tf_trim / tf_full)) : 0.0;
    out_cost->dit_wgt_read_gib_per_step  = (double)plan->dit_disk_mib / 1024.0;
    /* Legacy FP8 DiT weight read: ~3.876B params -> ~3.61 GiB/step */
    out_cost->fp8_wgt_read_gib_per_step  = 3.61;
    out_cost->ming_size_reduction_x      = 16.05 / ((double)plan->total_download_mib / 1024.0);
    return Q4_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
