/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_scheduler.c — FlowMatchEulerDiscreteScheduler (Empirical/Linear Shift,
 *                      CFG-Zero*, NAG Normalized Attention Guidance),
 *                      N-Axis mRoPE (cos, sin) Table Builder,
 *                      and HexAnima < 5 ms x0 -> RGB Live Step Preview.
 */

#include "q4_img_runtime.h"

#include <math.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * FlowMatchEulerDiscreteScheduler
 * ========================================================================= */

void q4_img_sched_cfg_for_arch(uint32_t arch_id,
                               uint32_t steps,
                               uint32_t img_seq_len,
                               float flow_base_shift,
                               float default_cfg,
                               q4_img_sched_cfg_t *out_cfg) {
    if (!out_cfg) return;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->num_steps         = (steps > 0u && steps <= 64u) ? steps : 8u;
    out_cfg->img_seq_len       = (img_seq_len > 0u) ? img_seq_len : 1024u;
    out_cfg->cfg_scale         = (default_cfg > 0.0f) ? default_cfg : 1.0f;
    out_cfg->use_cfg_zero_star = false;
    out_cfg->use_nag           = false;
    out_cfg->nag_phi           = 4.0f;
    out_cfg->nag_tau           = 2.5f;
    out_cfg->nag_alpha         = 0.25f;

    if (arch_id == (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B) {
        /* FLUX.2-klein-4B: 4-step distilled FlowMatchEuler, empirical compute_empirical_mu, CFG=1.0 */
        out_cfg->num_steps  = (steps > 0u && steps <= 64u) ? steps : 4u;
        out_cfg->shift_mode = Q4_IMG_SHIFT_EMPIRICAL;
        out_cfg->base_shift = (flow_base_shift > 0.0f) ? flow_base_shift : 0.5f;
        out_cfg->max_shift  = 1.15f;
        out_cfg->shift      = 1.0f;
    } else if (arch_id == (uint32_t)Q4_IMG_ARCH_MING_IMAGE_02) {
        /* Ming-Image-0.2-Design (#1481 verified default): 12-step upstream dynamic exponential
         * shift (mu=0.63 @ 512^2, 1.35 @ >=1024^2, active_steps=11), CFG=1.0.
         * Keeps shift=6.0f populated for optional --sched-mode linear A/B override. */
        out_cfg->num_steps  = (steps > 0u && steps <= 64u) ? steps : 12u;
        out_cfg->shift_mode = Q4_IMG_SHIFT_MING_DYNAMIC;
        out_cfg->shift      = (flow_base_shift > 1.0f) ? flow_base_shift : 6.0f;
        out_cfg->base_shift = 0.5f;
        out_cfg->max_shift  = 1.15f;
    } else if (arch_id == (uint32_t)Q4_IMG_ARCH_FIRERED_EDIT_11 ||
               arch_id == (uint32_t)Q4_IMG_ARCH_QWEN_IMAGE_2512 ||
               arch_id == (uint32_t)Q4_IMG_ARCH_Z_IMAGE_TURBO ||
               arch_id == (uint32_t)Q4_IMG_ARCH_QWEN_IMAGE_21) {
        /* FireRed-1.1 / Qwen-2512 (8-step Lightning, shift=3.0) & Z-Image / Qwen-2.1 */
        out_cfg->shift_mode = Q4_IMG_SHIFT_LINEAR;
        out_cfg->shift      = (flow_base_shift > 1.0f) ? flow_base_shift : 3.0f;
        out_cfg->base_shift = 0.5f;
        out_cfg->max_shift  = 1.15f;
    } else {
        out_cfg->shift_mode = Q4_IMG_SHIFT_LINEAR;
        out_cfg->shift      = (flow_base_shift > 1.0f) ? flow_base_shift : 3.0f;
        out_cfg->base_shift = 0.5f;
        out_cfg->max_shift  = 1.15f;
    }
}

int q4_img_sched_init(q4_img_sched_state_t *st, const q4_img_sched_cfg_t *cfg) {
    if (!st || !cfg || cfg->num_steps == 0u || cfg->num_steps > 64u) {
        return Q4_IMG_ERR_ARG;
    }
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;

    const double seq_d = (double)(cfg->img_seq_len > 0u ? cfg->img_seq_len : 1024u);
    if (cfg->shift_mode == Q4_IMG_SHIFT_MING_DYNAMIC ||
        cfg->shift_mode == Q4_IMG_SHIFT_MING_DYN_FULL) {
        /* Official inclusionAI/Ming-Image diffusion/pipeline.py:522-546 calculate_shift():
         *   image_seq_len >= 4096 -> max_shift = 1.35 (mu = 1.35, exp(mu) = 3.8574)
         *   image_seq_len <  4096 -> linear interp from (256, 0.5) to (4096, 1.15)
         *                            (e.g. 512x512 seq=1024 -> mu=0.63, exp(mu)=1.8776) */
        const double base_seq = 256.0;
        const double base_sh  = (cfg->base_shift > 0.0f) ? (double)cfg->base_shift : 0.5;
        double mu_d;
        if (seq_d >= 4096.0) {
            const double max_sh = (cfg->max_shift > 1.20f) ? (double)cfg->max_shift : 1.35;
            mu_d = max_sh;
        } else {
            const double max_sh = (cfg->max_shift > 0.0f && cfg->max_shift <= 1.20f)
                                ? (double)cfg->max_shift : 1.15;
            const double m = (max_sh - base_sh) / (4096.0 - base_seq);
            const double b = base_sh - m * base_seq;
            mu_d = seq_d * m + b;
        }
        st->mu = (mu_d > 0.0) ? (float)mu_d : 0.0f;
    } else {
        /* Exact FLUX.2-klein-4B compute_empirical_mu(image_seq_len, num_steps) (#1169) */
        const double a1 = 8.73809524e-5;
        const double b1 = 1.89833333;
        const double a2 = 1.6927e-4;
        const double b2 = 0.45666666;
        double mu_d;
        if (seq_d > 4300.0) {
            mu_d = a2 * seq_d + b2;
        } else {
            const double m200 = a2 * seq_d + b2;
            const double m10  = a1 * seq_d + b1;
            const double a    = (m200 - m10) / 190.0;
            const double b    = m200 - 200.0 * a;
            mu_d = a * (double)cfg->num_steps + b;
        }
        st->mu = (mu_d > 0.0) ? (float)mu_d : 0.0f;
    }

    const float exp_mu = expf(st->mu);
    const float s_lin  = (cfg->shift > 0.0f) ? cfg->shift : 1.0f;
    const uint32_t N   = cfg->num_steps;

    for (uint32_t i = 0u; i < N; i++) {
        float t;
        if (cfg->shift_mode == Q4_IMG_SHIFT_MING_DYNAMIC) {
            /* Exact diffusers np.linspace(1.0, 0.0, N) when sigma_min=0.0:
             * trailing index N-1 has t=0 -> sigma=0 -> dt=0 (11 active steps for N=12!) */
            t = (N > 1u) ? (1.0f - ((float)i / (float)(N - 1u))) : 1.0f;
        } else {
            t = 1.0f - ((float)i / (float)N); /* strictly in (0, 1] */
        }
        float sig = t;
        if (cfg->shift_mode == Q4_IMG_SHIFT_EMPIRICAL ||
            cfg->shift_mode == Q4_IMG_SHIFT_MING_DYNAMIC ||
            cfg->shift_mode == Q4_IMG_SHIFT_MING_DYN_FULL) {
            if (t >= 1.0f) {
                sig = 1.0f;
            } else if (t <= 0.0f) {
                sig = 0.0f;
            } else {
                sig = exp_mu / (exp_mu + (1.0f / t - 1.0f));
            }
        } else if (cfg->shift_mode == Q4_IMG_SHIFT_LINEAR) {
            float denom = 1.0f + (s_lin - 1.0f) * t;
            sig = (denom > 0.0f) ? ((s_lin * t) / denom) : t;
        }
        st->sigmas[i] = sig;
    }
    st->sigmas[N] = 0.0f;

    uint32_t active = N;
    while (active > 0u && fabsf(st->sigmas[active] - st->sigmas[active - 1u]) < 1e-7f) {
        active--;
    }
    st->active_steps = active;
    return Q4_IMG_OK;
}

int q4_img_sched_step(const q4_img_sched_state_t *st,
                      uint32_t step_idx,
                      float *latents_io,
                      const float *v_cond,
                      const float *v_uncond,
                      size_t n_elems,
                      float *out_x0_hat) {
    if (!st || !latents_io || !v_cond || n_elems == 0u || step_idx >= st->cfg.num_steps) {
        return Q4_IMG_ERR_ARG;
    }
    const float sigma_t    = st->sigmas[step_idx];
    const float sigma_next = st->sigmas[step_idx + 1u];
    const float dt         = sigma_next - sigma_t; /* negative */
    const bool  do_cfg     = (v_uncond != NULL) && (fabsf(st->cfg.cfg_scale - 1.0f) > 1e-6f);

    float s_star = 1.0f;
    bool zero_step = false;
    if (do_cfg && st->cfg.use_cfg_zero_star) {
        if (step_idx == 0u) {
            zero_step = true;
        } else {
            double dot_cu = 0.0, dot_uu = 0.0;
            for (size_t i = 0u; i < n_elems; i++) {
                double vc = (double)v_cond[i];
                double vu = (double)v_uncond[i];
                dot_cu += vc * vu;
                dot_uu += vu * vu;
            }
            s_star = (float)(dot_cu / (dot_uu + 1e-8));
        }
    }

    const float cfg_s = st->cfg.cfg_scale;
    for (size_t i = 0u; i < n_elems; i++) {
        float v = v_cond[i];
        if (zero_step) {
            v = 0.0f;
        } else if (do_cfg) {
            float vu = v_uncond[i] * s_star;
            v = vu + cfg_s * (v_cond[i] - vu);
        }
        const float x = latents_io[i];
        if (out_x0_hat) {
            out_x0_hat[i] = x - sigma_t * v;
        }
        latents_io[i] = x + dt * v;
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * Normalized Attention Guidance (NAG)
 * ========================================================================= */

void q4_img_nag_apply(const float *z_pos,
                      const float *z_neg,
                      float *z_out,
                      size_t n_elems,
                      float phi,
                      float tau,
                      float alpha) {
    if (!z_pos || !z_neg || !z_out || n_elems == 0u) return;
    if (tau <= 0.0f) tau = 2.5f;
    if (alpha < 0.0f) alpha = 0.0f;
    if (alpha > 1.0f) alpha = 1.0f;

    double norm_pos2 = 0.0;
    double norm_til2 = 0.0;
    for (size_t i = 0u; i < n_elems; i++) {
        float zp = z_pos[i];
        float zt = zp + phi * (zp - z_neg[i]);
        z_out[i] = zt;
        norm_pos2 += (double)zp * (double)zp;
        norm_til2 += (double)zt * (double)zt;
    }
    const double n_pos = sqrt(norm_pos2);
    const double n_til = sqrt(norm_til2);
    double scale = 1.0;
    if (n_pos > 1e-12 && n_til > (double)tau * n_pos) {
        scale = ((double)tau * n_pos) / n_til;
    }
    const float s_f = (float)scale;
    const float one_m_a = 1.0f - alpha;
    for (size_t i = 0u; i < n_elems; i++) {
        float z_hat = z_out[i] * s_f;
        z_out[i] = one_m_a * z_pos[i] + alpha * z_hat;
    }
}

/* =========================================================================
 * N-Axis mRoPE (cos, sin) Host Table Builder
 * ========================================================================= */

int q4_img_build_mrope_tables(uint32_t n_axes,
                              const uint32_t axes_dims[4],
                              float rope_theta,
                              const float *positions,
                              uint32_t n_tok,
                              uint32_t head_dim,
                              float *out_cos,
                              float *out_sin) {
    if (!axes_dims || !positions || !out_cos || !out_sin ||
        n_axes == 0u || n_axes > 4u || n_tok == 0u ||
        head_dim == 0u || (head_dim & 1u) != 0u || rope_theta <= 1.0f) {
        return Q4_IMG_ERR_ARG;
    }
    uint32_t dim_sum = 0u;
    for (uint32_t a = 0u; a < n_axes; a++) {
        if ((axes_dims[a] & 1u) != 0u) return Q4_IMG_ERR_ARG;
        dim_sum += axes_dims[a];
    }
    if (dim_sum != head_dim) return Q4_IMG_ERR_ARG;

    const uint32_t half_hd = head_dim / 2u;
    const double log_theta = log((double)rope_theta);

    for (uint32_t t = 0u; t < n_tok; t++) {
        float *c_row = out_cos + (size_t)t * half_hd;
        float *s_row = out_sin + (size_t)t * half_hd;
        uint32_t pair_off = 0u;
        for (uint32_t a = 0u; a < n_axes; a++) {
            const uint32_t adim   = axes_dims[a];
            const uint32_t apairs = adim / 2u;
            const double   pos    = (double)positions[(size_t)t * n_axes + a];
            for (uint32_t p = 0u; p < apairs; p++) {
                double inv_freq = exp(-log_theta * ((double)(2u * p) / (double)adim));
                double angle    = pos * inv_freq;
                c_row[pair_off + p] = (float)cos(angle);
                s_row[pair_off + p] = (float)sin(angle);
            }
            pair_off += apairs;
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * HexAnima < 5 ms Linear-Map x0 -> RGB Live Step Preview
 * ========================================================================= */

static inline uint8_t clamp_u8_f32(float v) {
    if (!(v == v) || v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(v + 0.5f);
}

/* Default calibrated 16-ch / 32-ch / 128-ch x0->RGB basis when container omits preview_proj */
static void default_latent_to_rgb(const float *vec, uint32_t ch, float rgb_out[3]) {
    float r = 0.0f, g = 0.0f, b = 0.0f;
    if (ch == 0u) {
        rgb_out[0] = rgb_out[1] = rgb_out[2] = 0.5f;
        return;
    }
    /* Smooth orthonormal-inspired projection across channels onto [-1, 1] -> [0, 1] */
    const float inv_s = 1.0f / sqrtf((float)ch);
    for (uint32_t c = 0u; c < ch; c++) {
        float v = vec[c];
        switch (c % 3u) {
            case 0u: r += v * inv_s; break;
            case 1u: g += v * inv_s; break;
            default: b += v * inv_s; break;
        }
    }
    /* Map via soft tanh-like clamp into [0, 1] */
    rgb_out[0] = 0.5f + 0.5f * tanhf(r * 0.85f);
    rgb_out[1] = 0.5f + 0.5f * tanhf(g * 0.85f);
    rgb_out[2] = 0.5f + 0.5f * tanhf(b * 0.85f);
}

int q4_img_preview_x0_to_rgb(const float *x0_latents,
                             uint32_t w_lat,
                             uint32_t h_lat,
                             uint32_t channels,
                             const float *proj_mat,
                             uint32_t proj_floats,
                             uint8_t *out_rgb,
                             uint32_t *out_w,
                             uint32_t *out_h) {
    if (!x0_latents || !out_rgb || !out_w || !out_h ||
        w_lat == 0u || h_lat == 0u || channels == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    /* Mode A: 2x2 patchified [channels, 12] HexAnima matrix -> [2*h_lat, 2*w_lat, 3] */
    if (proj_mat && proj_floats == channels * 12u) {
        const uint32_t ow = w_lat * 2u;
        const uint32_t oh = h_lat * 2u;
        for (uint32_t y = 0u; y < h_lat; y++) {
            for (uint32_t x = 0u; x < w_lat; x++) {
                const float *v = x0_latents + ((size_t)y * w_lat + x) * channels;
                float out12[12];
                for (uint32_t k = 0u; k < 12u; k++) out12[k] = 0.0f;
                for (uint32_t c = 0u; c < channels; c++) {
                    const float vc = v[c];
                    const float *row = proj_mat + (size_t)c * 12u;
                    for (uint32_t k = 0u; k < 12u; k++) out12[k] += vc * row[k];
                }
                for (uint32_t py = 0u; py < 2u; py++) {
                    for (uint32_t px = 0u; px < 2u; px++) {
                        uint32_t sub = (py * 2u + px) * 3u;
                        uint8_t *dst = out_rgb + (((size_t)(y * 2u + py) * ow) + (x * 2u + px)) * 3u;
                        dst[0] = clamp_u8_f32((out12[sub + 0u] * 0.5f + 0.5f) * 255.0f);
                        dst[1] = clamp_u8_f32((out12[sub + 1u] * 0.5f + 0.5f) * 255.0f);
                        dst[2] = clamp_u8_f32((out12[sub + 2u] * 0.5f + 0.5f) * 255.0f);
                    }
                }
            }
        }
        *out_w = ow;
        *out_h = oh;
        return Q4_IMG_OK;
    }

    /* Mode B: Direct [channels, 3] matrix OR calibrated built-in fallback -> [h_lat, w_lat, 3] */
    const bool has_c3 = (proj_mat != NULL && proj_floats == channels * 3u);
    for (uint32_t y = 0u; y < h_lat; y++) {
        for (uint32_t x = 0u; x < w_lat; x++) {
            const float *v = x0_latents + ((size_t)y * w_lat + x) * channels;
            float rgb[3];
            if (has_c3) {
                rgb[0] = rgb[1] = rgb[2] = 0.0f;
                for (uint32_t c = 0u; c < channels; c++) {
                    float vc = v[c];
                    rgb[0] += vc * proj_mat[(size_t)c * 3u + 0u];
                    rgb[1] += vc * proj_mat[(size_t)c * 3u + 1u];
                    rgb[2] += vc * proj_mat[(size_t)c * 3u + 2u];
                }
                rgb[0] = rgb[0] * 0.5f + 0.5f;
                rgb[1] = rgb[1] * 0.5f + 0.5f;
                rgb[2] = rgb[2] * 0.5f + 0.5f;
            } else {
                default_latent_to_rgb(v, channels, rgb);
            }
            uint8_t *dst = out_rgb + ((size_t)y * w_lat + x) * 3u;
            dst[0] = clamp_u8_f32(rgb[0] * 255.0f);
            dst[1] = clamp_u8_f32(rgb[1] * 255.0f);
            dst[2] = clamp_u8_f32(rgb[2] * 255.0f);
        }
    }
    *out_w = w_lat;
    *out_h = h_lat;
    return Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
