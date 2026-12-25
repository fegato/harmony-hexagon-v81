/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_flux2k_v8.h — Harmony V8 FLUX.2-klein-4B Universal 8 GB / 16 GB
 *                      Host C11 Planner, n_txt Pad-Trim, 4D mRoPE, and
 *                      Q4_HMX_CROTON_V2 (Q4C2) Verifier / Reference Evaluator.
 *
 * Strictly ISO C11 (zero new DT_NEEDED dependencies).
 */

#ifndef Q4_IMG_FLUX2K_V8_H
#define Q4_IMG_FLUX2K_V8_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "q4_format.h"
#include "q4_ipc.h"
#include "q4_img_format.h"
#include "q4_hmx_crouton_v2.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Pure ISO C11 IEEE-754 binary16 <-> float32 bit converters (0 fullfp16 ISA ops) */
static inline float q4_img_flux2k_v8_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t q4_img_flux2k_v8_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (uint32_t)(1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (exp == 143 && mant != 0u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7BFFu);
    }
    uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    if (rounded >= 0x00800000u) {
        rounded = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

/* =========================================================================
 * V8 Universal 8 GB / 16 GB Profile & Memory-Tier Planner
 * ========================================================================= */

typedef enum q4_img_flux2k_v8_profile_e {
    Q4_IMG_FLUX2K_V8_PROF_UNIVERSAL_8GB = 0, /* ~4.1 GiB total: W4_G64+SVD-r32 + 27L W4 TE + VAE */
    Q4_IMG_FLUX2K_V8_PROF_PRO_16GB      = 1  /* ~4.9 GiB total: S8_CHAINED Attn/Edge + W4+SVD FFN */
} q4_img_flux2k_v8_profile_t;

typedef enum q4_img_flux2k_v8_mem_mode_e {
    Q4_IMG_FLUX2K_V8_MEM_STREAM_2SLAB   = 0, /* 8 GB Path-A: 2-slab O_DIRECT dma40 (< 2.5 GiB peak) */
    Q4_IMG_FLUX2K_V8_MEM_RESIDENT_16GB  = 1  /* 16 GB Path-B: resident DiT + sequential TE/VAE */
} q4_img_flux2k_v8_mem_mode_t;

typedef struct q4_img_flux2k_v8_mem_plan_s {
    q4_img_flux2k_v8_profile_t  profile;
    q4_img_flux2k_v8_mem_mode_t mem_mode;
    uint32_t ram_total_mib;
    uint32_t lmkd_reserve_mib;      /* >= 2048 MiB Android lmkd safety reserve */
    uint32_t dit_disk_mib;          /* FLUX.2-klein-4B DiT Q4C2 disk footprint */
    uint32_t te_27l_disk_mib;       /* 27-layer Qwen3-4B TE disk footprint */
    uint32_t vae_disk_mib;          /* AutoencoderKLFlux2 / WanVAE disk footprint */
    uint32_t total_download_mib;    /* Total V8 bundle download (~4200 MiB = ~4.1 GiB) */
    uint32_t peak_ram_mib;          /* Estimated peak process RSS + ION/DMA slabs */
    uint32_t n_txt_full;            /* Canonical DiT n_txt (512 default — Flux2 uses pad sinks!) */
    uint32_t n_txt_trimmed;         /* Lossless TE active-token span (align32 in [32,512]) */
    uint32_t img_tokens;            /* (img_h/16) * (img_w/16) */
    uint32_t ref_tokens;            /* Multi-ref conditioning tokens (n_ref * img_tokens) */
    uint32_t total_seq_tokens;      /* DiT default sequence: 512 + img_tokens + ref_tokens */
    uint32_t fits_lmkd_budget;      /* 1 if peak_ram_mib + lmkd_reserve_mib <= ram_total_mib */
    uint32_t fits_8gb_ceiling;      /* 1 if peak_ram_mib < 2560 MiB (2.5 GiB) */
} q4_img_flux2k_v8_mem_plan_t;

/* Plan V8 execution tier & memory footprint for 8 GB / 16 GB devices (Rule #2).
 * Returns Q4_OK on valid parameters, or negative q4_status_t on invalid arguments. */
int q4_img_flux2k_v8_plan_memory(uint32_t ram_total_mib,
                                 q4_img_flux2k_v8_profile_t profile,
                                 uint32_t img_h,
                                 uint32_t img_w,
                                 uint32_t active_txt_tok,
                                 uint32_t n_ref_images,
                                 q4_img_flux2k_v8_mem_plan_t *out_plan);

/* =========================================================================
 * Exact n_txt Pad-Trim & 4D Interleaved mRoPE (Multi-Ref + Arabic Glyph)
 * ========================================================================= */

/* Compute align32(active_tok) clamped to [min_ntxt, max_ntxt]. */
uint32_t q4_img_flux2k_v8_compute_trim_ntxt(uint32_t active_tok,
                                            uint32_t min_ntxt,
                                            uint32_t max_ntxt);

/* Trim [full_n_txt, embed_dim] FP32 embeddings -> [trimmed_n_txt, embed_dim]:
 *   - Copies [0 .. active_tok) bit-exact (0-ULP memcpy) and zero-pads tail.
 *   - Lossless for Qwen3-4B TE active-token slicing; DiT MUST keep n_txt=512
 *     by default (Flux2Transformer2DModel has no text attn mask and uses
 *     <|endoftext|> pad tokens as learned attention sinks; DiT trim is opt-in lossy). */
int q4_img_flux2k_v8_trim_prompt_embeds(float *dst,
                                        uint32_t dst_cap_tokens,
                                        const float *src,
                                        uint32_t full_n_txt,
                                        uint32_t active_tok,
                                        uint32_t embed_dim,
                                        uint32_t *out_trimmed_n_txt);

typedef struct q4_img_flux2k_ref_grid_s {
    uint32_t h_patches; /* Height in 16x16 patches (H/16) */
    uint32_t w_patches; /* Width in 16x16 patches (W/16) */
    uint32_t axis0_id;  /* 0 => auto 10 + 10*r, else explicit (e.g. 10, 20, 30) */
} q4_img_flux2k_ref_grid_t;

/* Build exact FLUX.2-klein-4B 4D interleaved mRoPE cos/sin tables:
 *   - axes_dims = [32, 32, 32, 32] (head_dim = 128, 64 complex pairs per token)
 *   - theta = 2000.0 (pass <= 0.0f for canonical 2000.0f)
 *   - Sequence order: [txt (0,0,0,l)] || [img (0,y,x,0)] || [ref_r (10+10r,y,x,0)]
 *   - Writes cos_out[n_tot * 64] and sin_out[n_tot * 64]. */
int q4_img_flux2k_v8_build_mrope_4d(uint32_t n_txt,
                                    uint32_t img_hp,
                                    uint32_t img_wp,
                                    const q4_img_flux2k_ref_grid_t *refs,
                                    uint32_t n_refs,
                                    float theta,
                                    float *cos_out,
                                    float *sin_out,
                                    uint32_t max_tokens,
                                    uint32_t *out_n_tokens);

/* =========================================================================
 * Fail-Closed Q4_HMX_CROTON_V2 (Q4C2) Verifier, Dequantizer & Reference GEMM
 * ========================================================================= */

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32 bit-for-bit). */
uint32_t q4_img_flux2k_v8_crc32(const uint8_t *data, size_t len);

/* Fail-closed verification of a Q4C2 blob: header invariants, bounds, CRC32 (if set),
 * and non-FTZ FP16 scale audit (zero NaN/Inf/subnormals). */
int q4_img_flux2k_v8_verify_cv2_blob(const uint8_t *blob,
                                     size_t blob_bytes,
                                     q4_hmx_cv2_hdr_t *out_hdr);

/* Dequantize a verified Q4C2 blob into row-major FP32 W[N, K] (including inverse
 * FWHT-64 rotation when FLAG_FWHT64 is set, and fused SVD A@B when FLAG_HAS_SVD is set). */
int q4_img_flux2k_v8_dequant_cv2(const uint8_t *blob,
                                 size_t blob_bytes,
                                 float *w_out_f32,
                                 size_t w_out_elems);

/* Exact FP64-accumulated portable C11 reference GEMM:
 *   Y[M, N] = epi_mul * (X[M, K] @ W_cv2[N, K]^T) + bias[N] (or += if accum != 0). */
int q4_img_flux2k_v8_gemm_cv2_ref(const uint8_t *blob,
                                  size_t blob_bytes,
                                  const float *X,
                                  float *Y,
                                  const float *bias,
                                  uint32_t M,
                                  uint32_t y_stride,
                                  int accum,
                                  float epi_mul);

/* =========================================================================
 * Rule-2 Analytical Cost & FLOP Accounting Helper
 * ========================================================================= */

typedef struct q4_img_flux2k_v8_cost_s {
    double dit_4step_tflops_full;      /* 4-step DiT TFLOPs with full n_txt=512 */
    double dit_4step_tflops_trimmed;   /* 4-step DiT TFLOPs with trimmed n_txt */
    double trim_flop_savings_pct;      /* Exact % FLOP reduction from pad-trim */
    double dit_wgt_read_gib_per_step;  /* Weight DDR read per step (Q4C2 vs FP8) */
    double fp8_wgt_read_gib_per_step;  /* Legacy FP8 weight DDR read per step */
    double ming_size_reduction_x;      /* 16.05 GiB Ming / V8 total download */
} q4_img_flux2k_v8_cost_t;

int q4_img_flux2k_v8_estimate_cost(const q4_img_flux2k_v8_mem_plan_t *plan,
                                   q4_img_flux2k_v8_cost_t *out_cost);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_FLUX2K_V8_H */
