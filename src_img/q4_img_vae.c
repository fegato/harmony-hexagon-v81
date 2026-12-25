/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_vae.c — 2D Last-Temporal-Tap Still-Image WanVAE (sd.cpp#2600),
 *                AutoencoderKLFlux2 128-ch BN Unpatchify, Strict FP32 GroupNorm
 *                (sd.cpp#2043 overflow guard), 256x256 Feathered Tiling,
 *                and Zero-Dependency RFC 2083 PNG Encoder/Decoder w/ IPTC iTXt.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Strict FP32 Two-Pass Chan-Shifted GroupNorm (sd.cpp#2043 overflow guard)
 * ========================================================================= */

int q4_img_fp32_groupnorm(const float *x,
                          float *y,
                          uint32_t c,
                          uint32_t h,
                          uint32_t w,
                          uint32_t num_groups,
                          const float *gamma,
                          const float *beta,
                          float eps) {
    if (!x || !y || c == 0u || h == 0u || w == 0u ||
        num_groups == 0u || (c % num_groups) != 0u) {
        return Q4_IMG_ERR_ARG;
    }
    if (eps <= 0.0f) eps = 1e-6f;
    const uint32_t c_per_g = c / num_groups;
    const size_t   spatial = (size_t)h * (size_t)w;
    const size_t   g_elems = (size_t)c_per_g * spatial;

    for (uint32_t g = 0u; g < num_groups; g++) {
        const uint32_t c0 = g * c_per_g;
        const float *gx = x + (size_t)c0 * spatial;
        const double x_ref = (double)gx[0]; /* Chan-shift anchor avoids cancellation at +-1e5! */
        double sum_d = 0.0;
        for (size_t i = 0u; i < g_elems; i++) {
            sum_d += (double)gx[i] - x_ref;
        }
        const double mean = x_ref + sum_d / (double)g_elems;

        double var_sum = 0.0;
        for (size_t i = 0u; i < g_elems; i++) {
            double d = (double)gx[i] - mean;
            var_sum += d * d;
        }
        const double inv_std = 1.0 / sqrt(var_sum / (double)g_elems + (double)eps);

        for (uint32_t lc = 0u; lc < c_per_g; lc++) {
            const uint32_t ch = c0 + lc;
            const double gm = gamma ? (double)gamma[ch] : 1.0;
            const double bt = beta  ? (double)beta[ch]  : 0.0;
            const float *cx = x + (size_t)ch * spatial;
            float       *cy = y + (size_t)ch * spatial;
            for (size_t p = 0u; p < spatial; p++) {
                double n = ((double)cx[p] - mean) * inv_std;
                cy[p] = (float)(n * gm + bt);
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 2. sd.cpp#2600: 2D Last-Temporal-Tap Still-Image WanVAE Conv vs 3D Ref
 * ========================================================================= */

int q4_img_wan_conv2d_last_tap(const float *x,
                               const float *w_3d,
                               const float *bias,
                               const float *residual,
                               float *y,
                               uint32_t c_in,
                               uint32_t c_out,
                               uint32_t h,
                               uint32_t w,
                               uint32_t k_t,
                               uint32_t k_h,
                               uint32_t k_w,
                               uint32_t pad_h,
                               uint32_t pad_w) {
    if (!x || !w_3d || !y || c_in == 0u || c_out == 0u || h == 0u || w == 0u ||
        k_t == 0u || k_h == 0u || k_w == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t spatial   = (size_t)h * (size_t)w;
    const size_t kh_kw     = (size_t)k_h * (size_t)k_w;
    const size_t kt_kh_kw  = (size_t)k_t * kh_kw;
    const size_t last_t    = (size_t)(k_t - 1u);

    for (uint32_t co = 0u; co < c_out; co++) {
        const float b_val = bias ? bias[co] : 0.0f;
        float       *yo   = y + (size_t)co * spatial;
        const float *ro   = residual ? (residual + (size_t)co * spatial) : NULL;

        for (uint32_t oy = 0u; oy < h; oy++) {
            for (uint32_t ox = 0u; ox < w; ox++) {
                float acc = b_val;
                for (uint32_t ci = 0u; ci < c_in; ci++) {
                    const float *xi = x + (size_t)ci * spatial;
                    /* Only temporal slice t = k_t - 1 multiplies x[t=0]; taps 0..k_t-2 hit causal zeros! */
                    const float *w2d = w_3d + (((size_t)co * c_in + ci) * kt_kh_kw) + last_t * kh_kw;
                    for (uint32_t ky = 0u; ky < k_h; ky++) {
                        int32_t iy = (int32_t)oy + (int32_t)ky - (int32_t)pad_h;
                        if (iy < 0 || (uint32_t)iy >= h) continue;
                        const float *xrow = xi + (size_t)iy * w;
                        const float *wrow = w2d + (size_t)ky * k_w;
                        for (uint32_t kx = 0u; kx < k_w; kx++) {
                            int32_t ix = (int32_t)ox + (int32_t)kx - (int32_t)pad_w;
                            if (ix < 0 || (uint32_t)ix >= w) continue;
                            acc += xrow[ix] * wrow[kx];
                        }
                    }
                }
                const size_t idx = (size_t)oy * w + ox;
                yo[idx] = ro ? (acc + ro[idx]) : acc;
            }
        }
    }
    return Q4_IMG_OK;
}

int q4_img_wan_conv3d_causal_ref(const float *x,
                                 const float *w_3d,
                                 const float *bias,
                                 const float *residual,
                                 float *y,
                                 uint32_t c_in,
                                 uint32_t c_out,
                                 uint32_t h,
                                 uint32_t w,
                                 uint32_t k_t,
                                 uint32_t k_h,
                                 uint32_t k_w,
                                 uint32_t pad_h,
                                 uint32_t pad_w) {
    if (!x || !w_3d || !y || c_in == 0u || c_out == 0u || h == 0u || w == 0u ||
        k_t == 0u || k_h == 0u || k_w == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t spatial  = (size_t)h * (size_t)w;
    const size_t kh_kw    = (size_t)k_h * (size_t)k_w;
    const size_t kt_kh_kw = (size_t)k_t * kh_kw;

    /* T = 1 still image with causal temporal zero prefix of length (k_t - 1) */
    for (uint32_t co = 0u; co < c_out; co++) {
        const float b_val = bias ? bias[co] : 0.0f;
        float       *yo   = y + (size_t)co * spatial;
        const float *ro   = residual ? (residual + (size_t)co * spatial) : NULL;

        for (uint32_t oy = 0u; oy < h; oy++) {
            for (uint32_t ox = 0u; ox < w; ox++) {
                float acc = b_val;
                for (uint32_t ci = 0u; ci < c_in; ci++) {
                    const float *xi = x + (size_t)ci * spatial;
                    const float *wci = w_3d + ((size_t)co * c_in + ci) * kt_kh_kw;
                    for (uint32_t kt_i = 0u; kt_i < k_t; kt_i++) {
                        /* Causal temporal index for ot = 0: it = 0 + kt_i - (k_t - 1) */
                        int32_t it = (int32_t)kt_i - (int32_t)(k_t - 1u);
                        if (it != 0) continue; /* Causal zero pad for it < 0 */
                        const float *w2d = wci + (size_t)kt_i * kh_kw;
                        for (uint32_t ky = 0u; ky < k_h; ky++) {
                            int32_t iy = (int32_t)oy + (int32_t)ky - (int32_t)pad_h;
                            if (iy < 0 || (uint32_t)iy >= h) continue;
                            for (uint32_t kx = 0u; kx < k_w; kx++) {
                                int32_t ix = (int32_t)ox + (int32_t)kx - (int32_t)pad_w;
                                if (ix < 0 || (uint32_t)ix >= w) continue;
                                acc += xi[(size_t)iy * w + (size_t)ix] * w2d[(size_t)ky * k_w + kx];
                            }
                        }
                    }
                }
                const size_t idx = (size_t)oy * w + ox;
                yo[idx] = ro ? (acc + ro[idx]) : acc;
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 3. AutoencoderKLFlux2 128-ch FP32 BN Denorm + 2x2 Unpatchify
 * ========================================================================= */

int q4_img_flux2_bn_unpatchify(const float *x_128,
                               const float *bn_mean,
                               const float *bn_var,
                               float eps,
                               uint32_t h,
                               uint32_t w,
                               float *out_32) {
    if (!x_128 || !out_32 || h == 0u || w == 0u) return Q4_IMG_ERR_ARG;
    if (eps <= 0.0f) eps = 1e-4f;

    float std_v[128];
    float mean_v[128];
    for (uint32_t c = 0u; c < 128u; c++) {
        float vr = bn_var ? bn_var[c] : 1.0f;
        if (vr < 0.0f) vr = 0.0f;
        std_v[c]  = sqrtf(vr + eps);
        mean_v[c] = bn_mean ? bn_mean[c] : 0.0f;
    }

    const size_t in_sp  = (size_t)h * (size_t)w;
    const uint32_t oh   = h * 2u;
    const uint32_t ow   = w * 2u;
    const size_t out_sp = (size_t)oh * (size_t)ow;

    /* Exact Diffusers AutoencoderKLFlux2 layout (#1169 Bug #1):
     * x_128.view(32, 2, 2, h, w) -> ic = oc * 4 + py * 2 + px -> out[oc, y*2+py, x*2+px] */
    for (uint32_t oc = 0u; oc < 32u; oc++) {
        float *dst = out_32 + (size_t)oc * out_sp;
        for (uint32_t py = 0u; py < 2u; py++) {
            for (uint32_t px = 0u; px < 2u; px++) {
                const uint32_t p_idx = py * 2u + px;
                const uint32_t ic = oc * 4u + p_idx;
                const float sc = std_v[ic];
                const float mn = mean_v[ic];
                const float *src = x_128 + (size_t)ic * in_sp;
                for (uint32_t y = 0u; y < h; y++) {
                    for (uint32_t x = 0u; x < w; x++) {
                        float val = src[(size_t)y * w + x] * sc + mn;
                        dst[(size_t)(y * 2u + py) * ow + (size_t)(x * 2u + px)] = val;
                    }
                }
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 4. 256x256 Feathered Tile Stitcher (Exact Unit-Sum Ramp Normalization)
 * ========================================================================= */

static float feather_1d(uint32_t pos, uint32_t len, uint32_t ov, bool is_first, bool is_last) {
    float w = 1.0f;
    if (!is_first && ov > 0u && pos < ov) {
        float r = ((float)pos + 0.5f) / (float)ov;
        if (r < w) w = r;
    }
    if (!is_last && ov > 0u && pos + ov >= len) {
        uint32_t dist = len - 1u - pos;
        float r = ((float)dist + 0.5f) / (float)ov;
        if (r < w) w = r;
    }
    return (w > 1e-4f) ? w : 1e-4f;
}

int q4_img_vae_decode_tiled(const float *latents_chw,
                            uint32_t c,
                            uint32_t h_lat,
                            uint32_t w_lat,
                            const q4_img_vae_tile_params_t *tp,
                            q4_img_vae_tile_fn tile_fn,
                            void *user,
                            float *out_rgb_f32) {
    if (!latents_chw || !tp || !tile_fn || !out_rgb_f32 ||
        c == 0u || h_lat == 0u || w_lat == 0u || tp->scale_factor == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t sf     = tp->scale_factor;
    const uint32_t out_h  = h_lat * sf;
    const uint32_t out_w  = w_lat * sf;
    uint32_t tile_lat     = (tp->tile_px >= sf) ? (tp->tile_px / sf) : h_lat;
    uint32_t ov_lat       = tp->overlap_px / sf;
    if (tile_lat == 0u) tile_lat = 1u;
    if (ov_lat >= tile_lat) ov_lat = (tile_lat > 1u) ? (tile_lat / 2u) : 0u;
    const uint32_t stride_lat = (tile_lat > ov_lat) ? (tile_lat - ov_lat) : 1u;

    const size_t out_sp = (size_t)out_h * (size_t)out_w;
    memset(out_rgb_f32, 0, 3u * out_sp * sizeof(float));
    float *w_acc = (float *)calloc(out_sp, sizeof(float));
    if (!w_acc) return Q4_IMG_ERR_OOM;

    const size_t max_t_lat = (size_t)c * tile_lat * tile_lat;
    const size_t max_t_rgb = (size_t)3u * (tile_lat * sf) * (tile_lat * sf);
    float *tile_in  = (float *)malloc(max_t_lat * sizeof(float));
    float *tile_out = (float *)malloc(max_t_rgb * sizeof(float));
    if (!tile_in || !tile_out) {
        free(tile_in);
        free(tile_out);
        free(w_acc);
        return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    const size_t lat_sp = (size_t)h_lat * (size_t)w_lat;

    for (uint32_t ly0 = 0u; ly0 < h_lat && rc == Q4_IMG_OK; ) {
        uint32_t ly1 = ly0 + tile_lat;
        if (ly1 > h_lat) {
            ly1 = h_lat;
            ly0 = (h_lat > tile_lat) ? (h_lat - tile_lat) : 0u;
        }
        const uint32_t lh = ly1 - ly0;
        const bool y_first = (ly0 == 0u);
        const bool y_last  = (ly1 == h_lat);

        for (uint32_t lx0 = 0u; lx0 < w_lat && rc == Q4_IMG_OK; ) {
            uint32_t lx1 = lx0 + tile_lat;
            if (lx1 > w_lat) {
                lx1 = w_lat;
                lx0 = (w_lat > tile_lat) ? (w_lat - tile_lat) : 0u;
            }
            const uint32_t lw = lx1 - lx0;
            const bool x_first = (lx0 == 0u);
            const bool x_last  = (lx1 == w_lat);

            for (uint32_t ch = 0u; ch < c; ch++) {
                const float *src_ch = latents_chw + (size_t)ch * lat_sp;
                float       *dst_ch = tile_in + (size_t)ch * lh * lw;
                for (uint32_t r = 0u; r < lh; r++) {
                    memcpy(dst_ch + (size_t)r * lw, src_ch + (size_t)(ly0 + r) * w_lat + lx0,
                           (size_t)lw * sizeof(float));
                }
            }

            const uint32_t th = lh * sf;
            const uint32_t tw = lw * sf;
            const uint32_t ov_px = ov_lat * sf;
            rc = tile_fn(tile_in, c, lh, lw, tile_out, th, tw, user);
            if (rc != Q4_IMG_OK) break;

            const uint32_t oy0 = ly0 * sf;
            const uint32_t ox0 = lx0 * sf;
            const size_t tsp   = (size_t)th * (size_t)tw;
            for (uint32_t ty = 0u; ty < th; ty++) {
                const float wy = feather_1d(ty, th, ov_px, y_first, y_last);
                const size_t dst_row = (size_t)(oy0 + ty) * out_w + ox0;
                const size_t src_row = (size_t)ty * tw;
                for (uint32_t tx = 0u; tx < tw; tx++) {
                    const float wt = wy * feather_1d(tx, tw, ov_px, x_first, x_last);
                    const size_t di = dst_row + tx;
                    const size_t si = src_row + tx;
                    out_rgb_f32[0u * out_sp + di] += tile_out[0u * tsp + si] * wt;
                    out_rgb_f32[1u * out_sp + di] += tile_out[1u * tsp + si] * wt;
                    out_rgb_f32[2u * out_sp + di] += tile_out[2u * tsp + si] * wt;
                    w_acc[di] += wt;
                }
            }

            if (x_last) break;
            lx0 += stride_lat;
        }
        if (y_last) break;
        ly0 += stride_lat;
    }

    if (rc == Q4_IMG_OK) {
        for (size_t i = 0u; i < out_sp; i++) {
            float inv = (w_acc[i] > 1e-12f) ? (1.0f / w_acc[i]) : 1.0f;
            out_rgb_f32[0u * out_sp + i] *= inv;
            out_rgb_f32[1u * out_sp + i] *= inv;
            out_rgb_f32[2u * out_sp + i] *= inv;
        }
    }

    free(tile_in);
    free(tile_out);
    free(w_acc);
    return rc;
}

int q4_img_vae_decode_tiled_rgba(const float *latents_chw,
                                 uint32_t c,
                                 uint32_t h_lat,
                                 uint32_t w_lat,
                                 const q4_img_vae_tile_params_t *tp,
                                 q4_img_vae_tile_rgba_fn tile_fn,
                                 void *user,
                                 float *out_rgba_f32) {
    if (!latents_chw || !tp || !tile_fn || !out_rgba_f32 ||
        c == 0u || h_lat == 0u || w_lat == 0u || tp->scale_factor == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t sf     = tp->scale_factor;
    const uint32_t out_h  = h_lat * sf;
    const uint32_t out_w  = w_lat * sf;
    uint32_t tile_lat     = (tp->tile_px >= sf) ? (tp->tile_px / sf) : h_lat;
    uint32_t ov_lat       = tp->overlap_px / sf;
    if (tile_lat == 0u) tile_lat = 1u;
    if (ov_lat >= tile_lat) ov_lat = (tile_lat > 1u) ? (tile_lat / 2u) : 0u;
    const uint32_t stride_lat = (tile_lat > ov_lat) ? (tile_lat - ov_lat) : 1u;

    const size_t out_sp = (size_t)out_h * (size_t)out_w;
    memset(out_rgba_f32, 0, 4u * out_sp * sizeof(float));
    float *w_acc = (float *)calloc(out_sp, sizeof(float));
    if (!w_acc) return Q4_IMG_ERR_OOM;

    const size_t max_t_lat  = (size_t)c * tile_lat * tile_lat;
    const size_t max_t_rgba = (size_t)4u * (tile_lat * sf) * (tile_lat * sf);
    float *tile_in  = (float *)malloc(max_t_lat * sizeof(float));
    float *tile_out = (float *)malloc(max_t_rgba * sizeof(float));
    if (!tile_in || !tile_out) {
        free(tile_in);
        free(tile_out);
        free(w_acc);
        return Q4_IMG_ERR_OOM;
    }

    int rc = Q4_IMG_OK;
    const size_t lat_sp = (size_t)h_lat * (size_t)w_lat;

    for (uint32_t ly0 = 0u; ly0 < h_lat && rc == Q4_IMG_OK; ) {
        uint32_t ly1 = ly0 + tile_lat;
        if (ly1 > h_lat) {
            ly1 = h_lat;
            ly0 = (h_lat > tile_lat) ? (h_lat - tile_lat) : 0u;
        }
        const uint32_t lh = ly1 - ly0;
        const bool y_first = (ly0 == 0u);
        const bool y_last  = (ly1 == h_lat);

        for (uint32_t lx0 = 0u; lx0 < w_lat && rc == Q4_IMG_OK; ) {
            uint32_t lx1 = lx0 + tile_lat;
            if (lx1 > w_lat) {
                lx1 = w_lat;
                lx0 = (w_lat > tile_lat) ? (w_lat - tile_lat) : 0u;
            }
            const uint32_t lw = lx1 - lx0;
            const bool x_first = (lx0 == 0u);
            const bool x_last  = (lx1 == w_lat);

            for (uint32_t ch = 0u; ch < c; ch++) {
                const float *src_ch = latents_chw + (size_t)ch * lat_sp;
                float       *dst_ch = tile_in + (size_t)ch * lh * lw;
                for (uint32_t r = 0u; r < lh; r++) {
                    memcpy(dst_ch + (size_t)r * lw, src_ch + (size_t)(ly0 + r) * w_lat + lx0,
                           (size_t)lw * sizeof(float));
                }
            }

            const uint32_t th = lh * sf;
            const uint32_t tw = lw * sf;
            const uint32_t ov_px = ov_lat * sf;
            rc = tile_fn(tile_in, c, lh, lw, tile_out, user);
            if (rc != Q4_IMG_OK) break;

            const uint32_t oy0 = ly0 * sf;
            const uint32_t ox0 = lx0 * sf;
            const size_t tsp   = (size_t)th * (size_t)tw;
            for (uint32_t ty = 0u; ty < th; ty++) {
                const float wy = feather_1d(ty, th, ov_px, y_first, y_last);
                const size_t dst_row = (size_t)(oy0 + ty) * out_w + ox0;
                const size_t src_row = (size_t)ty * tw;
                for (uint32_t tx = 0u; tx < tw; tx++) {
                    const float wt = wy * feather_1d(tx, tw, ov_px, x_first, x_last);
                    const size_t di = dst_row + tx;
                    const size_t si = src_row + tx;
                    out_rgba_f32[0u * out_sp + di] += tile_out[0u * tsp + si] * wt;
                    out_rgba_f32[1u * out_sp + di] += tile_out[1u * tsp + si] * wt;
                    out_rgba_f32[2u * out_sp + di] += tile_out[2u * tsp + si] * wt;
                    out_rgba_f32[3u * out_sp + di] += tile_out[3u * tsp + si] * wt;
                    w_acc[di] += wt;
                }
            }

            if (x_last) break;
            lx0 += stride_lat;
        }
        if (y_last) break;
        ly0 += stride_lat;
    }

    if (rc == Q4_IMG_OK) {
        for (size_t i = 0u; i < out_sp; i++) {
            float inv = (w_acc[i] > 1e-12f) ? (1.0f / w_acc[i]) : 1.0f;
            out_rgba_f32[0u * out_sp + i] *= inv;
            out_rgba_f32[1u * out_sp + i] *= inv;
            out_rgba_f32[2u * out_sp + i] *= inv;
            out_rgba_f32[3u * out_sp + i] *= inv;
        }
    }

    free(tile_in);
    free(tile_out);
    free(w_acc);
    return rc;
}

/* =========================================================================
 * 5. Real 110-Tensor AutoencoderKLQwenImage (WanVAE) 2D-Tap Decoder (Gate P3)
 * ========================================================================= */

#define Q4_WAN_VAE_SCALING_FACTOR 8.0064f

typedef struct wan_conv_w {
    uint16_t *w_bf16;   /* compact 2D last-tap [c_out, c_in * k_h * k_w] */
    float    *b_f32;    /* [c_out] */
    uint32_t  c_out;
    uint32_t  c_in;
    uint32_t  k_h;
    uint32_t  k_w;
} wan_conv_w_t;

typedef struct wan_resnet_w {
    float       *norm1_g;     /* [c_in] */
    wan_conv_w_t conv1;       /* c_in -> c_out, 3x3 */
    float       *norm2_g;     /* [c_out] */
    wan_conv_w_t conv2;       /* c_out -> c_out, 3x3 */
    bool         has_shortcut;
    wan_conv_w_t shortcut;    /* optional c_in -> c_out, 1x1 */
} wan_resnet_w_t;

typedef struct wan_attn_w {
    float       *norm_g;      /* [384] */
    wan_conv_w_t to_qkv;      /* 384 -> 1152, 1x1 */
    wan_conv_w_t proj;        /* 384 -> 384,  1x1 */
} wan_attn_w_t;

typedef struct wan_decoder {
    wan_conv_w_t   post_quant;    /* 16  -> 16,  1x1 */
    wan_conv_w_t   conv_in;       /* 16  -> 384, 3x3 */
    wan_resnet_w_t mid_res0;      /* 384 -> 384 */
    wan_attn_w_t   mid_attn0;     /* 384 -> 384 */
    wan_resnet_w_t mid_res1;      /* 384 -> 384 */
    wan_resnet_w_t up0_res[3];    /* 384 -> 384 */
    wan_conv_w_t   up0_resample;  /* 384 -> 192, 3x3 */
    wan_resnet_w_t up1_res[3];    /* res0: 192->384 w/ shortcut; res1..2: 384->384 */
    wan_conv_w_t   up1_resample;  /* 384 -> 192, 3x3 */
    wan_resnet_w_t up2_res[3];    /* 192 -> 192 */
    wan_conv_w_t   up2_resample;  /* 192 -> 96,  3x3 */
    wan_resnet_w_t up3_res[3];    /* 96  -> 96 */
    float         *norm_out_g;    /* [96] */
    wan_conv_w_t   conv_out;      /* 96  -> 4 (RGBA), 3x3 */
} wan_decoder_t;

static void wan_conv_free(wan_conv_w_t *c) {
    if (!c) return;
    free(c->w_bf16);
    free(c->b_f32);
    memset(c, 0, sizeof(*c));
}

static void wan_resnet_free(wan_resnet_w_t *r) {
    if (!r) return;
    free(r->norm1_g);
    free(r->norm2_g);
    wan_conv_free(&r->conv1);
    wan_conv_free(&r->conv2);
    wan_conv_free(&r->shortcut);
    memset(r, 0, sizeof(*r));
}

static void wan_decoder_free(wan_decoder_t *d) {
    if (!d) return;
    wan_conv_free(&d->post_quant);
    wan_conv_free(&d->conv_in);
    wan_resnet_free(&d->mid_res0);
    free(d->mid_attn0.norm_g);
    wan_conv_free(&d->mid_attn0.to_qkv);
    wan_conv_free(&d->mid_attn0.proj);
    wan_resnet_free(&d->mid_res1);
    for (int i = 0; i < 3; i++) {
        wan_resnet_free(&d->up0_res[i]);
        wan_resnet_free(&d->up1_res[i]);
        wan_resnet_free(&d->up2_res[i]);
        wan_resnet_free(&d->up3_res[i]);
    }
    wan_conv_free(&d->up0_resample);
    wan_conv_free(&d->up1_resample);
    wan_conv_free(&d->up2_resample);
    free(d->norm_out_g);
    wan_conv_free(&d->conv_out);
    free(d);
}

static int wan_load_vec_bf16_as_f32(const q4_img_file_t *f, uint32_t idx,
                                    uint32_t expected_len, float **out_f32) {
    *out_f32 = NULL;
    if (!f || idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != expected_len ||
        td->byte_size != (uint64_t)expected_len * sizeof(uint16_t)) {
        return Q4_IMG_ERR_FORMAT;
    }
    uint16_t *tmp = (uint16_t *)malloc((size_t)expected_len * sizeof(uint16_t));
    float    *dst = (float *)malloc((size_t)expected_len * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return Q4_IMG_ERR_OOM; }
    int rc = q4_img_file_read_exact(f, td->file_offset, tmp, (size_t)expected_len * sizeof(uint16_t));
    if (rc != Q4_IMG_OK) { free(tmp); free(dst); return rc; }
    for (uint32_t i = 0u; i < expected_len; i++) dst[i] = q4_img_bf16_to_f32(tmp[i]);
    free(tmp);
    *out_f32 = dst;
    return Q4_IMG_OK;
}

static int wan_load_conv(const q4_img_file_t *f, uint32_t b_idx, uint32_t w_idx,
                         uint32_t c_out, uint32_t c_in,
                         uint32_t k_t, uint32_t k_h, uint32_t k_w,
                         wan_conv_w_t *out) {
    memset(out, 0, sizeof(*out));
    if (!f || w_idx >= f->tensor_count || b_idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *tw = &f->tensors[w_idx];
    const uint64_t expected_elems = (uint64_t)c_out * c_in * k_t * k_h * k_w;
    if (tw->qtype != (uint16_t)Q4_QT_BF16 ||
        tw->dims[0] != c_out || tw->dims[1] != c_in * k_t ||
        tw->dims[2] != k_h || tw->dims[3] != k_w ||
        tw->byte_size != expected_elems * sizeof(uint16_t)) {
        return Q4_IMG_ERR_FORMAT;
    }
    int rc = wan_load_vec_bf16_as_f32(f, b_idx, c_out, &out->b_f32);
    if (rc != Q4_IMG_OK) return rc;

    const size_t kh_kw   = (size_t)k_h * (size_t)k_w;
    const size_t k2d     = (size_t)c_in * kh_kw;
    uint16_t *w2d = (uint16_t *)malloc((size_t)c_out * k2d * sizeof(uint16_t));
    if (!w2d) { wan_conv_free(out); return Q4_IMG_ERR_OOM; }

    if (k_t == 1u) {
        rc = q4_img_file_read_exact(f, tw->file_offset, w2d, (size_t)c_out * k2d * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(w2d); wan_conv_free(out); return rc; }
    } else {
        /* sd.cpp#2600: Extract exact last temporal tap (t = k_t - 1) for T=1 still images! */
        uint16_t *raw3d = (uint16_t *)malloc((size_t)expected_elems * sizeof(uint16_t));
        if (!raw3d) { free(w2d); wan_conv_free(out); return Q4_IMG_ERR_OOM; }
        rc = q4_img_file_read_exact(f, tw->file_offset, raw3d, (size_t)expected_elems * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(raw3d); free(w2d); wan_conv_free(out); return rc; }
        const size_t kt_kh_kw = (size_t)k_t * kh_kw;
        const size_t last_t   = (size_t)(k_t - 1u);
        for (uint32_t co = 0u; co < c_out; co++) {
            for (uint32_t ci = 0u; ci < c_in; ci++) {
                const uint16_t *src = raw3d + ((size_t)co * c_in + ci) * kt_kh_kw + last_t * kh_kw;
                uint16_t       *dst = w2d   + ((size_t)co * c_in + ci) * kh_kw;
                memcpy(dst, src, kh_kw * sizeof(uint16_t));
            }
        }
        free(raw3d);
    }

    out->w_bf16 = w2d;
    out->c_out  = c_out;
    out->c_in   = c_in;
    out->k_h    = k_h;
    out->k_w    = k_w;
    return Q4_IMG_OK;
}

static int wan_load_resnet(const q4_img_file_t *f, uint32_t base_idx,
                           uint32_t c_in, uint32_t c_out, bool has_shortcut,
                           wan_resnet_w_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_shortcut = has_shortcut;
    int rc = wan_load_conv(f, base_idx + 0u, base_idx + 1u, c_out, c_in, 3u, 3u, 3u, &out->conv1);
    if (rc != Q4_IMG_OK) return rc;
    rc = wan_load_conv(f, base_idx + 2u, base_idx + 3u, c_out, c_out, 3u, 3u, 3u, &out->conv2);
    if (rc != Q4_IMG_OK) { wan_resnet_free(out); return rc; }
    uint32_t norm_off = 4u;
    if (has_shortcut) {
        rc = wan_load_conv(f, base_idx + 4u, base_idx + 5u, c_out, c_in, 1u, 1u, 1u, &out->shortcut);
        if (rc != Q4_IMG_OK) { wan_resnet_free(out); return rc; }
        norm_off = 6u;
    }
    rc = wan_load_vec_bf16_as_f32(f, base_idx + norm_off + 0u, c_in, &out->norm1_g);
    if (rc != Q4_IMG_OK) { wan_resnet_free(out); return rc; }
    rc = wan_load_vec_bf16_as_f32(f, base_idx + norm_off + 1u, c_out, &out->norm2_g);
    if (rc != Q4_IMG_OK) { wan_resnet_free(out); return rc; }
    return Q4_IMG_OK;
}

static bool wan_vae_file_has_full_decoder(const q4_img_file_t *f) {
    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN || f->tensor_count < 146u) {
        return false;
    }
    return (f->tensors[0].qtype == (uint16_t)Q4_QT_BF16 && f->tensors[0].dims[0] == 384u &&
            f->tensors[3].qtype == (uint16_t)Q4_QT_BF16 && f->tensors[3].dims[0] == 4u &&
            f->tensors[11].qtype == (uint16_t)Q4_QT_BF16 && f->tensors[11].dims[0] == 16u);
}

static int wan_decoder_load(const q4_img_file_t *f, wan_decoder_t **out_dec) {
    *out_dec = NULL;
    if (!wan_vae_file_has_full_decoder(f)) return Q4_IMG_ERR_FORMAT;
    wan_decoder_t *d = (wan_decoder_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;

    int rc = Q4_IMG_OK;
    if ((rc = wan_load_conv(f, 10u, 11u,  16u,  16u, 1u, 1u, 1u, &d->post_quant))   != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f,  0u,  1u, 384u,  16u, 3u, 3u, 3u, &d->conv_in))      != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 19u, 384u, 384u, false, &d->mid_res0))             != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_vec_bf16_as_f32(f, 14u, 384u, &d->mid_attn0.norm_g))         != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 15u, 16u, 384u, 384u, 1u, 1u, 1u, &d->mid_attn0.proj))   != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 17u, 18u, 1152u, 384u, 1u, 1u, 1u, &d->mid_attn0.to_qkv)) != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 64u, 384u, 384u, false, &d->mid_res1))             != Q4_IMG_OK) goto fail;

    /* up_blocks.0 (384 -> 384, resample -> 192; skip time_conv [45..46] for T=1!) */
    if ((rc = wan_load_resnet(f, 25u, 384u, 384u, false, &d->up0_res[0]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 31u, 384u, 384u, false, &d->up0_res[1]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 37u, 384u, 384u, false, &d->up0_res[2]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 43u, 44u, 192u, 384u, 1u, 3u, 3u, &d->up0_resample)) != Q4_IMG_OK) goto fail;

    /* up_blocks.1 (res0: 192->384 + shortcut; res1..2: 384->384; resample -> 192; skip time_conv [92..93]!) */
    if ((rc = wan_load_resnet(f, 70u, 192u, 384u, true,  &d->up1_res[0]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 78u, 384u, 384u, false, &d->up1_res[1]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 84u, 384u, 384u, false, &d->up1_res[2]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 90u, 91u, 192u, 384u, 1u, 3u, 3u, &d->up1_resample)) != Q4_IMG_OK) goto fail;

    /* up_blocks.2 (192 -> 192, resample -> 96) */
    if ((rc = wan_load_resnet(f, 106u, 192u, 192u, false, &d->up2_res[0]))          != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 112u, 192u, 192u, false, &d->up2_res[1]))          != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 118u, 192u, 192u, false, &d->up2_res[2]))          != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 124u, 125u, 96u, 192u, 1u, 3u, 3u, &d->up2_resample)) != Q4_IMG_OK) goto fail;

    /* up_blocks.3 (96 -> 96, no upsampler) */
    if ((rc = wan_load_resnet(f, 128u, 96u, 96u, false, &d->up3_res[0]))            != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 134u, 96u, 96u, false, &d->up3_res[1]))            != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 140u, 96u, 96u, false, &d->up3_res[2]))            != Q4_IMG_OK) goto fail;

    /* norm_out + conv_out (96 -> 4 RGBA) */
    if ((rc = wan_load_vec_bf16_as_f32(f, 4u, 96u, &d->norm_out_g))                 != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 2u, 3u, 4u, 96u, 3u, 3u, 3u, &d->conv_out))          != Q4_IMG_OK) goto fail;

    *out_dec = d;
    return Q4_IMG_OK;

fail:
    wan_decoder_free(d);
    return rc;
}

/* Exact AutoencoderKLQwenImage WanRMS_norm: F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma.
 * Cache-tiled in 64-pixel horizontal blocks (c outer, pixel inner) to eliminate 2^18/2^20 B
 * power-of-2 L1D set aliasing at 256x256 and 512x512! */
typedef struct wan_rms_job {
    const float *x;
    const float *gamma;
    float       *y;
    uint32_t     C;
    size_t       sp;
    double       sqrt_c;
} wan_rms_job_t;

static void wan_rms_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_rms_job_t *j = (const wan_rms_job_t *)arg;
    const size_t sp = j->sp;
    const size_t p0 = (sp * tid) / nt;
    const size_t p1 = (sp * (tid + 1u)) / nt;
    q4_arm64_wan_rmsnorm_chw_f32(j->x, j->gamma, j->y, j->C, sp, p0, p1);
}

static void wan_rmsnorm_chw(const float *x, const float *gamma, float *y,
                            uint32_t C, uint32_t H, uint32_t W) {
    const size_t sp = (size_t)H * (size_t)W;
    wan_rms_job_t job = { x, gamma, y, C, sp, sqrt((double)C) };
    q4_img_parallel_run((sp >= 256u) ? 8u : 1u, wan_rms_worker, &job);
}

typedef struct wan_im2col_job {
    const float *x_chw;
    float       *x_col;
    uint32_t     C_in;
    uint32_t     K;
    uint32_t     H;
    uint32_t     W;
    size_t       sp;
    size_t       p0;
    uint32_t     mc;
    bool         is_1x1;
} wan_im2col_job_t;

static void wan_im2col_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_im2col_job_t *j = (const wan_im2col_job_t *)arg;
    const uint32_t m0 = (uint32_t)(((uint64_t)j->mc * tid) / nt);
    const uint32_t m1 = (uint32_t)(((uint64_t)j->mc * (tid + 1u)) / nt);
    if (m0 >= m1) return;
    const uint32_t C_in = j->C_in, K = j->K, H = j->H, W = j->W;
    const size_t sp = j->sp, p0 = j->p0;

    if (j->is_1x1) {
        /* Cache-tiled 32-pixel strips: ci outer, pixel inner -> zero L1D set aliasing */
        for (uint32_t mb = m0; mb < m1; mb += 32u) {
            const uint32_t n = (mb + 32u <= m1) ? 32u : (m1 - mb);
            const size_t pos0 = p0 + mb;
            for (uint32_t ci = 0u; ci < C_in; ci++) {
                const float *xp = j->x_chw + (size_t)ci * sp + pos0;
                float *dst = j->x_col + (size_t)mb * K + ci;
                for (uint32_t k = 0u; k < n; k++) {
                    dst[(size_t)k * K] = xp[k];
                }
            }
        }
        return;
    }

    /* 3x3 im2col: row-aligned contiguous horizontal strips with ci outer + branchless interior */
    uint32_t m = m0;
    while (m < m1) {
        const size_t pos = p0 + m;
        const uint32_t oy = (uint32_t)(pos / W);
        const uint32_t ox = (uint32_t)(pos % W);
        uint32_t rem_row = W - ox;
        uint32_t rem_m   = m1 - m;
        uint32_t seg     = (rem_row < rem_m) ? rem_row : rem_m;
        if (seg > 16u) seg = 16u;

        const bool interior = (oy > 0u && oy + 1u < H && ox > 0u && ox + seg < W);
        if (interior) {
            const size_t r0_off = (size_t)(oy - 1u) * W + ox;
            const size_t r1_off = (size_t)(oy + 0u) * W + ox;
            const size_t r2_off = (size_t)(oy + 1u) * W + ox;
            for (uint32_t ci = 0u; ci < C_in; ci++) {
                const float *xc = j->x_chw + (size_t)ci * sp;
                float *dc = j->x_col + (size_t)m * K + (size_t)ci * 9u;
                q4_arm64_im2col_3x3_f32(xc + r0_off, xc + r1_off, xc + r2_off, dc, K, seg);
            }
        } else {
            memset(j->x_col + (size_t)m * K, 0, (size_t)seg * K * sizeof(float));
            for (uint32_t ci = 0u; ci < C_in; ci++) {
                const float *xc = j->x_chw + (size_t)ci * sp;
                float *dc_base = j->x_col + (size_t)m * K + (size_t)ci * 9u;
                for (int32_t ky = 0; ky < 3; ky++) {
                    const int32_t iy = (int32_t)oy + ky - 1;
                    if (iy < 0 || iy >= (int32_t)H) continue;
                    const float *xrow = xc + (size_t)iy * W;
                    for (uint32_t k = 0u; k < seg; k++) {
                        float *drow = dc_base + (size_t)k * K + (size_t)ky * 3u;
                        const int32_t xk = (int32_t)(ox + k);
                        if (xk > 0)            drow[0] = xrow[xk - 1];
                        drow[1] = xrow[xk];
                        if (xk + 1 < (int32_t)W) drow[2] = xrow[xk + 1];
                    }
                }
            }
        }
        m += seg;
    }
}

typedef struct wan_scatter_job {
    const float *y_blk;
    const float *res_chw;
    float       *y_chw;
    uint32_t     C_out;
    size_t       sp;
    size_t       p0;
    uint32_t     mc;
} wan_scatter_job_t;

static void wan_scatter_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_scatter_job_t *j = (const wan_scatter_job_t *)arg;
    const uint32_t C_out = j->C_out, mc = j->mc;
    const size_t sp = j->sp, p0 = j->p0;
    const uint32_t c0 = (uint32_t)(((uint64_t)C_out * tid) / nt);
    const uint32_t c1 = (uint32_t)(((uint64_t)C_out * (tid + 1u)) / nt);
    if (c0 >= c1) return;
    const float *res_c0 = j->res_chw ? (j->res_chw + (size_t)c0 * sp + p0) : NULL;
    q4_arm64_scatter_add_f32(j->y_blk + c0, res_c0, j->y_chw + (size_t)c0 * sp + p0,
                             C_out, sp, c1 - c0, mc);
}

/* Chunked cache-tiled parallel im2col + persistent RPCMEM Hexagon HMX BF16 GEMM (or 8T CPU SGEMM) */
static int wan_conv2d_run(q4_img_fastrpc_t *rpc,
                          const wan_conv_w_t *cw,
                          const float *x_chw,
                          const float *res_chw,
                          float *y_chw,
                          uint32_t H,
                          uint32_t W,
                          q4_img_vae_timing_t *tm) {
    const uint32_t C_in  = cw->c_in;
    const uint32_t C_out = cw->c_out;
    const uint32_t K     = C_in * cw->k_h * cw->k_w;
    const size_t   sp    = (size_t)H * (size_t)W;

    /* Check if Hexagon HMX BF16 offload is active & aligned (using persistent RPCMEM scratch!) */
    bool     use_dsp  = false;
    void    *dsp_w_h  = NULL;
    uint64_t dsp_w_va = 0ULL;
    bool     dsp_w_40 = false;
    void    *dsp_io_h = NULL;
    uint64_t dsp_io_va = 0ULL;
    bool     dsp_io_40 = false;

    uint32_t M_chunk = (sp > 512u) ? 512u : (uint32_t)sp;
    size_t x_al = 0u, y_al = 0u, b_al = 0u;
    const size_t w_bf16_bytes = (size_t)C_out * K * sizeof(uint16_t);
    if (rpc && (C_out & 31u) == 0u && (K & 31u) == 0u) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        if (caps.dsp_active) {
            size_t t_m = (28u * 1024u * 1024u) / ((size_t)K * sizeof(float));
            if (t_m > 8192u) t_m = 8192u;
            if (t_m > 64u)   t_m &= ~(size_t)63u;
            if (t_m < 256u)  t_m = 256u;
            if (t_m > sp)    t_m = sp;
            const uint32_t dsp_m = (uint32_t)t_m;
            const size_t xa = ((size_t)dsp_m * K * sizeof(float) + 4095u) & ~(size_t)4095u;
            const size_t ya = ((size_t)dsp_m * C_out * sizeof(float) + 4095u) & ~(size_t)4095u;
            const size_t ba = cw->b_f32 ? (((size_t)C_out * sizeof(float) + 4095u) & ~(size_t)4095u) : 0u;

            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_WEIGHT, w_bf16_bytes, false,
                                           &dsp_w_h, &dsp_w_va, &dsp_w_40) == Q4_IMG_OK &&
                dsp_w_h && dsp_w_va != 0ULL && !dsp_w_40 &&
                q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, xa + ya + ba, false,
                                           &dsp_io_h, &dsp_io_va, &dsp_io_40) == Q4_IMG_OK &&
                dsp_io_h && dsp_io_va != 0ULL && !dsp_io_40) {
                memcpy(dsp_w_h, cw->w_bf16, w_bf16_bytes);
                if (cw->b_f32) memcpy((uint8_t *)dsp_io_h + xa + ya, cw->b_f32, (size_t)C_out * sizeof(float));
                M_chunk = dsp_m;
                x_al    = xa;
                y_al    = ya;
                b_al    = ba;
                use_dsp = true;
            }
        }
    }

    float *w_f32      = NULL;
    float *heap_x_col = NULL;
    float *heap_y_blk = NULL;
    float *x_col      = NULL;
    float *y_blk      = NULL;

    if (use_dsp) {
        x_col = (float *)dsp_io_h;
        y_blk = (float *)((uint8_t *)dsp_io_h + x_al);
    } else {
        w_f32      = (float *)malloc((size_t)C_out * K * sizeof(float));
        heap_x_col = (float *)malloc((size_t)M_chunk * K * sizeof(float));
        heap_y_blk = (float *)malloc((size_t)M_chunk * C_out * sizeof(float));
        if (!w_f32 || !heap_x_col || !heap_y_blk) {
            free(w_f32); free(heap_x_col); free(heap_y_blk);
            return Q4_IMG_ERR_OOM;
        }
        const size_t nw = (size_t)C_out * K;
        for (size_t i = 0u; i < nw; i++) w_f32[i] = q4_img_bf16_to_f32(cw->w_bf16[i]);
        x_col = heap_x_col;
        y_blk = heap_y_blk;
    }

    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    if (use_dsp) {
        gp.w.base_va64   = dsp_w_va;
        gp.w.bias_va64   = (cw->b_f32 && b_al > 0u) ? (dsp_io_va + x_al + y_al) : 0ULL;
        gp.w.n_rows      = C_out;
        gp.w.k_cols      = K;
        gp.w.qtype       = (uint16_t)Q4_QT_BF16;
        gp.w.layout_mode = (uint8_t)Q4_LAYOUT_ROW_MAJOR;
        gp.x_va          = dsp_io_va;
        gp.y_va          = dsp_io_va + x_al;
        gp.y_stride      = C_out;
    }

    const bool is_1x1 = (cw->k_h == 1u && cw->k_w == 1u);
    for (size_t p0 = 0u; p0 < sp; p0 += M_chunk) {
        const uint32_t mc = (uint32_t)((p0 + M_chunk <= sp) ? M_chunk : (sp - p0));
        const uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
        wan_im2col_job_t ij = { x_chw, x_col, C_in, K, H, W, sp, p0, mc, is_1x1 };
        q4_img_parallel_run((mc >= 64u) ? 8u : 1u, wan_im2col_worker, &ij);
        const uint64_t t1 = tm ? q4_img_now_ns() : 0ULL;

        if (use_dsp) {
            gp.m_tokens = mc;
            uint64_t pc = 0ULL;
            int grc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
            if (grc == Q4_IMG_ERR_PREEMPTED || grc == Q4_IMG_ERR_YIELDED) {
                free(heap_x_col);
                free(heap_y_blk);
                free(w_f32);
                return grc;
            }
            if (grc != Q4_IMG_OK) {
                /* Seamless CPU fallback on DSP error */
                use_dsp = false;
                w_f32 = (float *)malloc((size_t)C_out * K * sizeof(float));
                if (!w_f32) {
                    free(heap_x_col); free(heap_y_blk);
                    return Q4_IMG_ERR_OOM;
                }
                for (size_t i = 0u; i < (size_t)C_out * K; i++) w_f32[i] = q4_img_bf16_to_f32(cw->w_bf16[i]);
                q4_img_gemm_f32_mt(x_col, w_f32, cw->b_f32, y_blk, mc, C_out, K, C_out, false);
            }
        } else {
            q4_img_gemm_f32_mt(x_col, w_f32, cw->b_f32, y_blk, mc, C_out, K, C_out, false);
        }
        const uint64_t t2 = tm ? q4_img_now_ns() : 0ULL;

        wan_scatter_job_t sj = { y_blk, res_chw, y_chw, C_out, sp, p0, mc };
        q4_img_parallel_run((C_out >= 16u && mc >= 64u) ? 8u : 1u, wan_scatter_worker, &sj);
        const uint64_t t3 = tm ? q4_img_now_ns() : 0ULL;

        if (tm) {
            tm->im2col_ms += (double)(t1 - t0) * 1e-6;
            tm->gemm_ms   += (double)(t2 - t1) * 1e-6;
            tm->other_ms  += (double)(t3 - t2) * 1e-6;
        }
    }

    free(heap_x_col);
    free(heap_y_blk);
    free(w_f32);
    return Q4_IMG_OK;
}

static int wan_resnet_run(q4_img_fastrpc_t *rpc, const wan_resnet_w_t *r,
                          const float *x_in, float *y_out, uint32_t H, uint32_t W,
                          q4_img_vae_timing_t *tm) {
    const uint32_t ci = r->conv1.c_in;
    const uint32_t co = r->conv1.c_out;
    const size_t   sp = (size_t)H * (size_t)W;

    /* Phased scratch allocation: peak is max(ci+co, 2*co) instead of ci+3*co (-33%..-50% RAM!). */
    float *tmp_in  = (float *)malloc((size_t)ci * sp * sizeof(float));
    float *tmp_mid = (float *)malloc((size_t)co * sp * sizeof(float));
    if (!tmp_in || !tmp_mid) {
        free(tmp_in); free(tmp_mid);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(x_in, r->norm1_g, tmp_in, ci, H, W);
    q4_img_silu_inplace(tmp_in, (size_t)ci * sp);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &r->conv1, tmp_in, NULL, tmp_mid, H, W, tm);
    free(tmp_in);
    if (rc != Q4_IMG_OK) { free(tmp_mid); return rc; }

    float *tmp_n2 = (float *)malloc((size_t)co * sp * sizeof(float));
    if (!tmp_n2) { free(tmp_mid); return Q4_IMG_ERR_OOM; }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(tmp_mid, r->norm2_g, tmp_n2, co, H, W);
    free(tmp_mid);
    q4_img_silu_inplace(tmp_n2, (size_t)co * sp);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    float *sc_buf = NULL;
    const float *res_ptr = x_in;
    if (r->has_shortcut) {
        sc_buf = (float *)malloc((size_t)co * sp * sizeof(float));
        if (!sc_buf) { free(tmp_n2); return Q4_IMG_ERR_OOM; }
        rc = wan_conv2d_run(rpc, &r->shortcut, x_in, NULL, sc_buf, H, W, tm);
        if (rc != Q4_IMG_OK) { free(tmp_n2); free(sc_buf); return rc; }
        res_ptr = sc_buf;
    }
    rc = wan_conv2d_run(rpc, &r->conv2, tmp_n2, res_ptr, y_out, H, W, tm);
    free(tmp_n2);
    free(sc_buf);
    return rc;
}

/* 8-thread query-parallel single-head spatial self-attention for mid_block.attentions.0
 * (eliminates single-thread bottleneck at 512x512 S=4096 and 1024x1024 S=16384!) */
typedef struct wan_mid_attn_job {
    const float *Q;
    const float *K;
    const float *V;
    float       *O;
    size_t       S;
    uint32_t     C;
    float        scale;
} wan_mid_attn_job_t;

static void wan_mid_attn_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_mid_attn_job_t *j = (const wan_mid_attn_job_t *)arg;
    const size_t S = j->S;
    const uint32_t C = j->C;
    const size_t q0 = (S * tid) / nt;
    const size_t q1 = (S * (tid + 1u)) / nt;
    if (q0 >= q1) return;
    float *scores = (float *)malloc(S * sizeof(float));
    if (!scores) return;

    for (size_t qi = q0; qi < q1; qi++) {
        const float *qh = j->Q + qi * C;
        float       *oh = j->O + qi * C;
        float max_s = -1e30f;
        for (size_t ki = 0u; ki < S; ki++) {
            const float *kh = j->K + ki * C;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < C; d++) dot += qh[d] * kh[d];
            float s = dot * j->scale;
            scores[ki] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        for (size_t ki = 0u; ki < S; ki++) {
            float e = expf(scores[ki] - max_s);
            scores[ki] = e;
            sum_e += (double)e;
        }
        const float inv_e = (sum_e > 1e-30) ? (float)(1.0 / sum_e) : 0.0f;
        memset(oh, 0, (size_t)C * sizeof(float));
        for (size_t ki = 0u; ki < S; ki++) {
            const float w = scores[ki] * inv_e;
            const float *vh = j->V + ki * C;
            for (uint32_t d = 0u; d < C; d++) oh[d] += w * vh[d];
        }
    }
    free(scores);
}

static int wan_mid_attn_run(q4_img_fastrpc_t *rpc, const wan_attn_w_t *a,
                            float *x_io, uint32_t H, uint32_t W,
                            q4_img_vae_timing_t *tm) {
    const uint32_t C = 384u;
    const size_t   S = (size_t)H * (size_t)W;
    float *h    = (float *)malloc((size_t)C * S * sizeof(float));
    float *qkv  = (float *)malloc((size_t)(3u * C) * S * sizeof(float));
    float *Q    = (float *)malloc(S * C * sizeof(float));
    float *K    = (float *)malloc(S * C * sizeof(float));
    float *V    = (float *)malloc(S * C * sizeof(float));
    float *O    = (float *)malloc(S * C * sizeof(float));
    float *o_ch = (float *)malloc((size_t)C * S * sizeof(float));
    if (!h || !qkv || !Q || !K || !V || !O || !o_ch) {
        free(h); free(qkv); free(Q); free(K); free(V); free(O); free(o_ch);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(x_io, a->norm_g, h, C, H, W);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &a->to_qkv, h, NULL, qkv, H, W, tm);
    free(h);
    if (rc != Q4_IMG_OK) { free(qkv); free(Q); free(K); free(V); free(O); free(o_ch); return rc; }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    for (uint32_t c = 0u; c < C; c++) {
        const float *sq = qkv + (size_t)(0u * C + c) * S;
        const float *sk = qkv + (size_t)(1u * C + c) * S;
        const float *sv = qkv + (size_t)(2u * C + c) * S;
        for (size_t p = 0u; p < S; p++) {
            Q[p * C + c] = sq[p];
            K[p * C + c] = sk[p];
            V[p * C + c] = sv[p];
        }
    }
    free(qkv);

    wan_mid_attn_job_t maj = { Q, K, V, O, S, C, 1.0f / sqrtf((float)C) };
    q4_img_parallel_run((S >= 64u) ? 8u : 1u, wan_mid_attn_worker, &maj);
    free(Q); free(K); free(V);

    for (uint32_t c = 0u; c < C; c++) {
        float *dst = o_ch + (size_t)c * S;
        for (size_t p = 0u; p < S; p++) dst[p] = O[p * C + c];
    }
    free(O);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    rc = wan_conv2d_run(rpc, &a->proj, o_ch, x_io, x_io, H, W, tm);
    free(o_ch);
    return rc;
}

typedef struct wan_up2x_job {
    const float *x_in;
    float       *up;
    uint32_t     C_in;
    uint32_t     H;
    uint32_t     W;
    size_t       sp1;
    size_t       sp2;
} wan_up2x_job_t;

static void wan_up2x_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_up2x_job_t *j = (const wan_up2x_job_t *)arg;
    const uint32_t c0 = (uint32_t)(((uint64_t)j->C_in * tid) / nt);
    const uint32_t c1 = (uint32_t)(((uint64_t)j->C_in * (tid + 1u)) / nt);
    const uint32_t H = j->H, W = j->W, W2 = W * 2u;
    for (uint32_t c = c0; c < c1; c++) {
        const float *src = j->x_in + (size_t)c * j->sp1;
        float       *dst = j->up   + (size_t)c * j->sp2;
        for (uint32_t iy = 0u; iy < H; iy++) {
            const float *srow = src + (size_t)iy * W;
            float *d0 = dst + (size_t)(iy * 2u + 0u) * W2;
            float *d1 = dst + (size_t)(iy * 2u + 1u) * W2;
            for (uint32_t ix = 0u; ix < W; ix++) {
                const float v = srow[ix];
                d0[ix * 2u + 0u] = v;
                d0[ix * 2u + 1u] = v;
                d1[ix * 2u + 0u] = v;
                d1[ix * 2u + 1u] = v;
            }
        }
    }
}

static int wan_upsample_2x_and_resample(q4_img_fastrpc_t *rpc, const wan_conv_w_t *resamp,
                                        const float *x_in, uint32_t C_in, uint32_t H, uint32_t W,
                                        float **out_buf, q4_img_vae_timing_t *tm) {
    *out_buf = NULL;
    const uint32_t H2 = H * 2u, W2 = W * 2u;
    const size_t sp1 = (size_t)H * W;
    const size_t sp2 = (size_t)H2 * W2;

    float *up = (float *)malloc((size_t)C_in * sp2 * sizeof(float));
    float *y  = (float *)malloc((size_t)resamp->c_out * sp2 * sizeof(float));
    if (!up || !y) { free(up); free(y); return Q4_IMG_ERR_OOM; }

    const uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_up2x_job_t uj = { x_in, up, C_in, H, W, sp1, sp2 };
    q4_img_parallel_run((C_in >= 16u) ? 8u : 1u, wan_up2x_worker, &uj);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, resamp, up, NULL, y, H2, W2, tm);
    free(up);
    if (rc != Q4_IMG_OK) { free(y); return rc; }
    *out_buf = y;
    return Q4_IMG_OK;
}

static int wan_decoder_run_tile_rgba(const wan_decoder_t *d,
                                     q4_img_fastrpc_t *rpc,
                                     const float *latents_chw,
                                     uint32_t lh,
                                     uint32_t lw,
                                     bool divide_by_scaling_factor,
                                     bool clamp_neg1_pos1,
                                     float *out_rgba_f32,
                                     q4_img_vae_timing_t *tm) {
    uint32_t H = lh, W = lw;
    const size_t sp0 = (size_t)H * W;
    float *z = (float *)malloc(16u * sp0 * sizeof(float));
    float *p = (float *)malloc(16u * sp0 * sizeof(float));
    if (!z || !p) { free(z); free(p); return Q4_IMG_ERR_OOM; }
    if (divide_by_scaling_factor) {
        const float inv_s = 1.0f / Q4_WAN_VAE_SCALING_FACTOR;
        for (size_t i = 0u; i < 16u * sp0; i++) z[i] = latents_chw[i] * inv_s;
    } else {
        memcpy(z, latents_chw, 16u * sp0 * sizeof(float));
    }

    int rc = wan_conv2d_run(rpc, &d->post_quant, z, NULL, p, H, W, tm);
    free(z);
    if (rc != Q4_IMG_OK) { free(p); return rc; }

    float *cur = (float *)malloc(384u * sp0 * sizeof(float));
    float *nxt = (float *)malloc(384u * sp0 * sizeof(float));
    if (!cur || !nxt) { free(p); free(cur); free(nxt); return Q4_IMG_ERR_OOM; }

    rc = wan_conv2d_run(rpc, &d->conv_in, p, NULL, cur, H, W, tm);
    free(p);
    if (rc != Q4_IMG_OK) { free(cur); free(nxt); return rc; }

    /* mid_block: res0 -> attn0 -> res1 */
    if ((rc = wan_resnet_run(rpc, &d->mid_res0, cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    { float *sw = cur; cur = nxt; nxt = sw; }
    if ((rc = wan_mid_attn_run(rpc, &d->mid_attn0, cur, H, W, tm))   != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    if ((rc = wan_resnet_run(rpc, &d->mid_res1, cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    { float *sw = cur; cur = nxt; nxt = sw; }

    /* up_blocks.0: 3 resnets (384) -> 2x upsample + resample (384 -> 192) */
    for (int i = 0; i < 3; i++) {
        if ((rc = wan_resnet_run(rpc, &d->up0_res[i], cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }
    free(nxt);
    nxt = NULL;
    float *up0 = NULL;
    rc = wan_upsample_2x_and_resample(rpc, &d->up0_resample, cur, 384u, H, W, &up0, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H *= 2u; W *= 2u;
    cur = up0; /* [192, H, W] */

    /* up_blocks.1: res0 (192->384 w/ shortcut), res1..2 (384->384) -> 2x + resample (384->192) */
    const size_t sp1 = (size_t)H * W;
    nxt = (float *)malloc(384u * sp1 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    rc = wan_resnet_run(rpc, &d->up1_res[0], cur, nxt, H, W, tm);
    free(cur);
    if (rc != Q4_IMG_OK) { free(nxt); return rc; }
    cur = nxt; /* [384, H, W] */
    nxt = (float *)malloc(384u * sp1 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    for (int i = 1; i < 3; i++) {
        if ((rc = wan_resnet_run(rpc, &d->up1_res[i], cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }
    free(nxt);
    nxt = NULL;
    float *up1 = NULL;
    rc = wan_upsample_2x_and_resample(rpc, &d->up1_resample, cur, 384u, H, W, &up1, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H *= 2u; W *= 2u;
    cur = up1; /* [192, H, W] */

    /* up_blocks.2: 3 resnets (192->192) -> 2x + resample (192->96) */
    const size_t sp2 = (size_t)H * W;
    nxt = (float *)malloc(192u * sp2 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    for (int i = 0; i < 3; i++) {
        if ((rc = wan_resnet_run(rpc, &d->up2_res[i], cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }
    free(nxt);
    nxt = NULL;
    float *up2 = NULL;
    rc = wan_upsample_2x_and_resample(rpc, &d->up2_resample, cur, 192u, H, W, &up2, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H *= 2u; W *= 2u;
    cur = up2; /* [96, H, W] */

    /* up_blocks.3: 3 resnets (96->96) */
    const size_t sp3 = (size_t)H * W;
    nxt = (float *)malloc(96u * sp3 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    for (int i = 0; i < 3; i++) {
        if ((rc = wan_resnet_run(rpc, &d->up3_res[i], cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }

    /* decoder.norm_out -> SiLU -> decoder.conv_out (96 -> 4 RGBA) */
    const uint64_t tn0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(cur, d->norm_out_g, nxt, 96u, H, W);
    free(cur);
    q4_img_silu_inplace(nxt, 96u * sp3);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - tn0) * 1e-6;
    rc = wan_conv2d_run(rpc, &d->conv_out, nxt, NULL, out_rgba_f32, H, W, tm);
    free(nxt);
    if (rc != Q4_IMG_OK) return rc;

    if (clamp_neg1_pos1) {
        const size_t n4 = 4u * sp3;
        for (size_t i = 0u; i < n4; i++) {
            float v = out_rgba_f32[i];
            if (!(v == v)) v = 0.0f;
            else if (v < -1.0f) v = -1.0f;
            else if (v >  1.0f) v =  1.0f;
            out_rgba_f32[i] = v;
        }
    }
    return Q4_IMG_OK;
}

typedef struct wan_cpu_tile_ctx {
    const wan_decoder_t *dec;
    q4_img_fastrpc_t    *rpc;
    bool                 divide_by_scaling_factor;
    bool                 clamp_neg1_pos1;
    q4_img_vae_timing_t *tm;
} wan_cpu_tile_ctx_t;

static int wan_cpu_tile_cb(const float *tile_lat,
                           uint32_t c_ch,
                           uint32_t th,
                           uint32_t tw,
                           float *tile_rgba_chw,
                           void *user) {
    (void)c_ch;
    wan_cpu_tile_ctx_t *ctx = (wan_cpu_tile_ctx_t *)user;
    return wan_decoder_run_tile_rgba(ctx->dec, ctx->rpc, tile_lat, th, tw,
                                     ctx->divide_by_scaling_factor,
                                     ctx->clamp_neg1_pos1,
                                     tile_rgba_chw, ctx->tm);
}

int q4_img_wan_vae_decode_rgba_f32_ex(const q4_img_file_t *vae_file,
                                      q4_img_fastrpc_t *rpc,
                                      const float *latents_chw,
                                      uint32_t h_lat,
                                      uint32_t w_lat,
                                      bool divide_by_scaling_factor,
                                      bool clamp_neg1_pos1,
                                      float *out_rgba_f32,
                                      q4_img_vae_timing_t *out_timing) {
    if (out_timing) memset(out_timing, 0, sizeof(*out_timing));
    if (!vae_file || !latents_chw || !out_rgba_f32 || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    wan_decoder_t *dec = NULL;
    int rc = wan_decoder_load(vae_file, &dec);
    if (rc != Q4_IMG_OK) return rc;

    const size_t   sp0          = (size_t)h_lat * (size_t)w_lat;
    const uint64_t est_peak_b   = 4ULL * 6144ULL * (uint64_t)sp0 * sizeof(float);
    const uint64_t avail_b      = q4_img_mem_available_bytes();
    const bool     prefer_tiled = ((h_lat > 64u || w_lat > 64u) &&
                                   avail_b > 0ULL &&
                                   avail_b < est_peak_b + (512ULL * 1024ULL * 1024ULL));
    if (!prefer_tiled) {
        rc = wan_decoder_run_tile_rgba(dec, rpc, latents_chw, h_lat, w_lat,
                                       divide_by_scaling_factor, clamp_neg1_pos1,
                                       out_rgba_f32, out_timing);
    } else {
        rc = Q4_IMG_ERR_OOM;
    }
    if ((prefer_tiled || rc == Q4_IMG_ERR_OOM) && (h_lat > 32u || w_lat > 32u)) {
        const uint32_t tile_px = (h_lat > 64u || w_lat > 64u) ? 512u : 256u;
        const uint32_t ov_px   = (tile_px >= 512u) ? 64u : 32u;
        q4_img_vae_tile_params_t tp = { tile_px, ov_px, 8u };
        wan_cpu_tile_ctx_t tctx = { dec, rpc, divide_by_scaling_factor, clamp_neg1_pos1, out_timing };
        rc = q4_img_vae_decode_tiled_rgba(latents_chw, 16u, h_lat, w_lat, &tp,
                                          wan_cpu_tile_cb, &tctx, out_rgba_f32);
    }
    q4_img_fastrpc_release_scratch(rpc);
    wan_decoder_free(dec);
    return rc;
}

int q4_img_wan_vae_decode_rgba_f32(const q4_img_file_t *vae_file,
                                   q4_img_fastrpc_t *rpc,
                                   const float *latents_chw,
                                   uint32_t h_lat,
                                   uint32_t w_lat,
                                   bool divide_by_scaling_factor,
                                   bool clamp_neg1_pos1,
                                   float *out_rgba_f32) {
    return q4_img_wan_vae_decode_rgba_f32_ex(vae_file, rpc, latents_chw, h_lat, w_lat,
                                             divide_by_scaling_factor, clamp_neg1_pos1,
                                             out_rgba_f32, NULL);
}

/* =========================================================================
 * 4b. Real 86-Tensor 4-Channel AutoencoderKLQwenImage (WanVAE) Encoder
 *     Uses the exact 86 encoder tensors already packed in qwen_wan_vae_bf16.q4img
 *     (194 total tensors: 108 decoder + 86 encoder; scaling_factor = 8.0064).
 * ========================================================================= */

typedef struct wan_encoder {
    wan_conv_w_t   conv_in;       /* 4   -> 96,  3x3 (idx 5..6) */
    wan_resnet_w_t down0_res[2];  /* 96  -> 96       (idx 47..52, 94..99) */
    wan_conv_w_t   down0_ds;      /* 96  -> 96,  3x3 stride=2 ZeroPad(0,1,0,1) (idx 126..127) */
    wan_resnet_w_t down1_res[2];  /* 96->192 w/sc, 192->192 (idx 146..153, 154..159) */
    wan_conv_w_t   down1_ds;      /* 192 -> 192, 3x3 stride=2 (idx 160..161; skip time_conv T=1) */
    wan_resnet_w_t down2_res[2];  /* 192->384 w/sc, 384->384 (idx 164..171, 172..177) */
    wan_conv_w_t   down2_ds;      /* 384 -> 384, 3x3 stride=2 (idx 178..179; skip time_conv T=1) */
    wan_resnet_w_t down3_res[2];  /* 384 -> 384      (idx 182..187, 188..193) */
    wan_resnet_w_t mid_res0;      /* 384 -> 384      (idx 58..63) */
    wan_attn_w_t   mid_attn0;     /* 384 -> 384      (idx 53..57) */
    wan_resnet_w_t mid_res1;      /* 384 -> 384      (idx 100..105) */
    float         *norm_out_g;    /* [384]           (idx 9) */
    wan_conv_w_t   conv_out;      /* 384 -> 32,  3x3 (idx 7..8) */
    wan_conv_w_t   quant_conv;    /* 32  -> 32,  1x1 (idx 12..13) */
} wan_encoder_t;

static void wan_encoder_free(wan_encoder_t *e) {
    if (!e) return;
    wan_conv_free(&e->conv_in);
    for (int i = 0; i < 2; i++) {
        wan_resnet_free(&e->down0_res[i]);
        wan_resnet_free(&e->down1_res[i]);
        wan_resnet_free(&e->down2_res[i]);
        wan_resnet_free(&e->down3_res[i]);
    }
    wan_conv_free(&e->down0_ds);
    wan_conv_free(&e->down1_ds);
    wan_conv_free(&e->down2_ds);
    wan_resnet_free(&e->mid_res0);
    free(e->mid_attn0.norm_g);
    wan_conv_free(&e->mid_attn0.to_qkv);
    wan_conv_free(&e->mid_attn0.proj);
    wan_resnet_free(&e->mid_res1);
    free(e->norm_out_g);
    wan_conv_free(&e->conv_out);
    wan_conv_free(&e->quant_conv);
    free(e);
}

bool q4_img_wan_vae_file_has_encoder(const q4_img_file_t *f) {
    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN || f->tensor_count < 194u) {
        return false;
    }
    return (f->tensors[6].qtype  == (uint16_t)Q4_QT_BF16 &&
            f->tensors[6].dims[0] == 96u && f->tensors[6].dims[1] == 12u &&
            f->tensors[8].qtype  == (uint16_t)Q4_QT_BF16 &&
            f->tensors[8].dims[0] == 32u && f->tensors[8].dims[1] == 1152u &&
            f->tensors[13].qtype == (uint16_t)Q4_QT_BF16 &&
            f->tensors[13].dims[0] == 32u && f->tensors[13].dims[1] == 32u);
}

static int wan_encoder_load(const q4_img_file_t *f, wan_encoder_t **out_enc) {
    *out_enc = NULL;
    if (!q4_img_wan_vae_file_has_encoder(f)) return Q4_IMG_ERR_FORMAT;
    wan_encoder_t *e = (wan_encoder_t *)calloc(1u, sizeof(*e));
    if (!e) return Q4_IMG_ERR_OOM;

    int rc = Q4_IMG_OK;
    if ((rc = wan_load_conv(f, 5u, 6u, 96u, 4u, 3u, 3u, 3u, &e->conv_in))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 47u, 96u, 96u, false, &e->down0_res[0]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 94u, 96u, 96u, false, &e->down0_res[1]))           != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 126u, 127u, 96u, 96u, 1u, 3u, 3u, &e->down0_ds))     != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_resnet(f, 146u, 96u, 192u, true,  &e->down1_res[0]))         != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 154u, 192u, 192u, false, &e->down1_res[1]))        != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 160u, 161u, 192u, 192u, 1u, 3u, 3u, &e->down1_ds))   != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_resnet(f, 164u, 192u, 384u, true,  &e->down2_res[0]))        != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 172u, 384u, 384u, false, &e->down2_res[1]))        != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 178u, 179u, 384u, 384u, 1u, 3u, 3u, &e->down2_ds))   != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_resnet(f, 182u, 384u, 384u, false, &e->down3_res[0]))        != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 188u, 384u, 384u, false, &e->down3_res[1]))        != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_resnet(f, 58u, 384u, 384u, false, &e->mid_res0))             != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_vec_bf16_as_f32(f, 53u, 384u, &e->mid_attn0.norm_g))         != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 54u, 55u, 384u, 384u, 1u, 1u, 1u, &e->mid_attn0.proj))   != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 56u, 57u, 1152u, 384u, 1u, 1u, 1u, &e->mid_attn0.to_qkv)) != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_resnet(f, 100u, 384u, 384u, false, &e->mid_res1))            != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_vec_bf16_as_f32(f, 9u, 384u, &e->norm_out_g))                != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 7u, 8u, 32u, 384u, 3u, 3u, 3u, &e->conv_out))        != Q4_IMG_OK) goto fail;
    if ((rc = wan_load_conv(f, 12u, 13u, 32u, 32u, 1u, 1u, 1u, &e->quant_conv))     != Q4_IMG_OK) goto fail;

    *out_enc = e;
    return Q4_IMG_OK;

fail:
    wan_encoder_free(e);
    return rc;
}

/* Exact QwenImageResample downsample2d/downsample3d spatial step:
 *   ZeroPad2d((left=0, right=1, top=0, bottom=1)) + Conv2d(C, C, 3x3, stride=(2,2)) */
typedef struct wan_ds_im2col_job {
    const float *x_chw;
    float       *x_col;
    uint32_t     C_in;
    uint32_t     K;
    uint32_t     H_in;
    uint32_t     W_in;
    uint32_t     W_out;
    size_t       sp_in;
    size_t       p0;
    uint32_t     mc;
} wan_ds_im2col_job_t;

static void wan_ds_im2col_worker(void *arg, uint32_t tid, uint32_t nt) {
    const wan_ds_im2col_job_t *j = (const wan_ds_im2col_job_t *)arg;
    const uint32_t m0 = (uint32_t)(((uint64_t)j->mc * tid) / nt);
    const uint32_t m1 = (uint32_t)(((uint64_t)j->mc * (tid + 1u)) / nt);
    if (m0 >= m1) return;

    const uint32_t C_in = j->C_in, K = j->K;
    const uint32_t H_in = j->H_in, W_in = j->W_in, W_out = j->W_out;
    const size_t sp_in = j->sp_in, p0 = j->p0;

    for (uint32_t m = m0; m < m1; m++) {
        const size_t pos = p0 + m;
        const uint32_t oy = (uint32_t)(pos / W_out);
        const uint32_t ox = (uint32_t)(pos % W_out);
        const uint32_t iy0 = oy * 2u;
        const uint32_t ix0 = ox * 2u;
        float *dst_row = j->x_col + (size_t)m * K;
        for (uint32_t ci = 0u; ci < C_in; ci++) {
            const float *xc = j->x_chw + (size_t)ci * sp_in;
            float *dc = dst_row + (size_t)ci * 9u;
            for (uint32_t ky = 0u; ky < 3u; ky++) {
                const uint32_t iy = iy0 + ky;
                if (iy >= H_in) {
                    dc[ky * 3u + 0u] = 0.0f;
                    dc[ky * 3u + 1u] = 0.0f;
                    dc[ky * 3u + 2u] = 0.0f;
                } else {
                    const float *xrow = xc + (size_t)iy * W_in;
                    dc[ky * 3u + 0u] = (ix0 + 0u < W_in) ? xrow[ix0 + 0u] : 0.0f;
                    dc[ky * 3u + 1u] = (ix0 + 1u < W_in) ? xrow[ix0 + 1u] : 0.0f;
                    dc[ky * 3u + 2u] = (ix0 + 2u < W_in) ? xrow[ix0 + 2u] : 0.0f;
                }
            }
        }
    }
}

static int wan_downsample_2x_conv(q4_img_fastrpc_t *rpc,
                                  const wan_conv_w_t *cw,
                                  const float *x_chw,
                                  uint32_t H_in,
                                  uint32_t W_in,
                                  float **out_buf,
                                  q4_img_vae_timing_t *tm) {
    *out_buf = NULL;
    if ((H_in & 1u) != 0u || (W_in & 1u) != 0u || H_in < 2u || W_in < 2u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t H_out = H_in / 2u;
    const uint32_t W_out = W_in / 2u;
    const uint32_t C_in  = cw->c_in;
    const uint32_t C_out = cw->c_out;
    const uint32_t K     = C_in * 9u;
    const size_t   sp_in = (size_t)H_in * (size_t)W_in;
    const size_t   sp_o  = (size_t)H_out * (size_t)W_out;

    float *y_chw = (float *)malloc((size_t)C_out * sp_o * sizeof(float));
    if (!y_chw) return Q4_IMG_ERR_OOM;

    /* Reuse Hexagon HMX BF16 GEMM when aligned & active, else 8T CPU SGEMM */
    bool     use_dsp  = false;
    void    *dsp_w_h  = NULL, *dsp_io_h = NULL;
    uint64_t dsp_w_va = 0ULL,  dsp_io_va = 0ULL;
    bool     dsp_w_40 = false, dsp_io_40 = false;
    uint32_t M_chunk  = (sp_o > 512u) ? 512u : (uint32_t)sp_o;
    size_t   x_al = 0u, y_al = 0u, b_al = 0u;
    const size_t w_bf16_bytes = (size_t)C_out * K * sizeof(uint16_t);
    if (rpc && (C_out & 31u) == 0u && (K & 31u) == 0u) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        if (caps.dsp_active) {
            size_t t_m = (28u * 1024u * 1024u) / ((size_t)K * sizeof(float));
            if (t_m > 8192u) t_m = 8192u;
            if (t_m > 64u)   t_m &= ~(size_t)63u;
            if (t_m < 256u)  t_m = 256u;
            if (t_m > sp_o)  t_m = sp_o;
            const uint32_t dsp_m = (uint32_t)t_m;
            const size_t xa = ((size_t)dsp_m * K * sizeof(float) + 4095u) & ~(size_t)4095u;
            const size_t ya = ((size_t)dsp_m * C_out * sizeof(float) + 4095u) & ~(size_t)4095u;
            const size_t ba = cw->b_f32 ? (((size_t)C_out * sizeof(float) + 4095u) & ~(size_t)4095u) : 0u;
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_WEIGHT, w_bf16_bytes, false,
                                           &dsp_w_h, &dsp_w_va, &dsp_w_40) == Q4_IMG_OK &&
                dsp_w_h && dsp_w_va != 0ULL && !dsp_w_40 &&
                q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, xa + ya + ba, false,
                                           &dsp_io_h, &dsp_io_va, &dsp_io_40) == Q4_IMG_OK &&
                dsp_io_h && dsp_io_va != 0ULL && !dsp_io_40) {
                memcpy(dsp_w_h, cw->w_bf16, w_bf16_bytes);
                if (cw->b_f32) memcpy((uint8_t *)dsp_io_h + xa + ya, cw->b_f32, (size_t)C_out * sizeof(float));
                M_chunk = dsp_m; x_al = xa; y_al = ya; b_al = ba; use_dsp = true;
            }
        }
    }

    float *w_f32 = NULL, *heap_xc = NULL, *heap_yb = NULL, *x_col = NULL, *y_blk = NULL;
    if (use_dsp) {
        x_col = (float *)dsp_io_h;
        y_blk = (float *)((uint8_t *)dsp_io_h + x_al);
    } else {
        w_f32   = (float *)malloc((size_t)C_out * K * sizeof(float));
        heap_xc = (float *)malloc((size_t)M_chunk * K * sizeof(float));
        heap_yb = (float *)malloc((size_t)M_chunk * C_out * sizeof(float));
        if (!w_f32 || !heap_xc || !heap_yb) {
            free(w_f32); free(heap_xc); free(heap_yb); free(y_chw);
            return Q4_IMG_ERR_OOM;
        }
        const size_t nw = (size_t)C_out * K;
        for (size_t i = 0u; i < nw; i++) w_f32[i] = q4_img_bf16_to_f32(cw->w_bf16[i]);
        x_col = heap_xc;
        y_blk = heap_yb;
    }

    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    if (use_dsp) {
        gp.w.base_va64   = dsp_w_va;
        gp.w.bias_va64   = (cw->b_f32 && b_al > 0u) ? (dsp_io_va + x_al + y_al) : 0ULL;
        gp.w.n_rows      = C_out;
        gp.w.k_cols      = K;
        gp.w.qtype       = (uint16_t)Q4_QT_BF16;
        gp.w.layout_mode = (uint8_t)Q4_LAYOUT_ROW_MAJOR;
        gp.x_va          = dsp_io_va;
        gp.y_va          = dsp_io_va + x_al;
        gp.y_stride      = C_out;
    }

    for (size_t p0 = 0u; p0 < sp_o; p0 += M_chunk) {
        const uint32_t mc = (uint32_t)((p0 + M_chunk <= sp_o) ? M_chunk : (sp_o - p0));
        const uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
        wan_ds_im2col_job_t dj = { x_chw, x_col, C_in, K, H_in, W_in, W_out, sp_in, p0, mc };
        q4_img_parallel_run((mc >= 64u) ? 8u : 1u, wan_ds_im2col_worker, &dj);
        const uint64_t t1 = tm ? q4_img_now_ns() : 0ULL;

        if (use_dsp) {
            gp.m_tokens = mc;
            uint64_t pc = 0ULL;
            int grc = q4_img_fastrpc_gemm(rpc, &gp, &pc);
            if (grc == Q4_IMG_ERR_PREEMPTED || grc == Q4_IMG_ERR_YIELDED) {
                free(w_f32); free(heap_xc); free(heap_yb); free(y_chw);
                return grc;
            }
            if (grc != Q4_IMG_OK) {
                /* Fallback cleanly to CPU SGEMM for remaining chunks */
                use_dsp = false;
                w_f32 = (float *)malloc((size_t)C_out * K * sizeof(float));
                if (!w_f32) { free(heap_xc); free(heap_yb); free(y_chw); return Q4_IMG_ERR_OOM; }
                for (size_t i = 0u; i < (size_t)C_out * K; i++) w_f32[i] = q4_img_bf16_to_f32(cw->w_bf16[i]);
                q4_img_gemm_f32_mt(x_col, w_f32, cw->b_f32, y_blk, mc, C_out, K, C_out, false);
            }
        } else {
            q4_img_gemm_f32_mt(x_col, w_f32, cw->b_f32, y_blk, mc, C_out, K, C_out, false);
        }
        const uint64_t t2 = tm ? q4_img_now_ns() : 0ULL;
        wan_scatter_job_t sj = { y_blk, NULL, y_chw, C_out, sp_o, p0, mc };
        q4_img_parallel_run((C_out >= 16u && mc >= 32u) ? 8u : 1u, wan_scatter_worker, &sj);
        const uint64_t t3 = tm ? q4_img_now_ns() : 0ULL;
        if (tm) {
            tm->im2col_ms += (double)(t1 - t0) * 1e-6;
            tm->gemm_ms   += (double)(t2 - t1) * 1e-6;
            tm->other_ms  += (double)(t3 - t2) * 1e-6;
        }
    }

    free(w_f32);
    free(heap_xc);
    free(heap_yb);
    *out_buf = y_chw;
    return Q4_IMG_OK;
}

static int wan_encoder_run_rgba(const wan_encoder_t *e,
                                q4_img_fastrpc_t *rpc,
                                const float *rgba_chw_neg1_1,
                                uint32_t img_h,
                                uint32_t img_w,
                                bool multiply_by_scaling_factor,
                                float *out_latents_chw,
                                q4_img_vae_timing_t *tm) {
    uint32_t H = img_h, W = img_w;
    const size_t sp0 = (size_t)H * (size_t)W;
    float *cur = (float *)malloc(96u * sp0 * sizeof(float));
    float *nxt = (float *)malloc(96u * sp0 * sizeof(float));
    if (!cur || !nxt) { free(cur); free(nxt); return Q4_IMG_ERR_OOM; }

    /* 1. conv_in: 4 -> 96 */
    int rc = wan_conv2d_run(rpc, &e->conv_in, rgba_chw_neg1_1, NULL, cur, H, W, tm);
    if (rc != Q4_IMG_OK) { free(cur); free(nxt); return rc; }

    /* 2. down_blocks.0..1 (96 -> 96) + down_blocks.2 downsample2d (H/2, W/2) */
    for (int i = 0; i < 2; i++) {
        rc = wan_resnet_run(rpc, &e->down0_res[i], cur, nxt, H, W, tm);
        if (rc != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }
    free(nxt); nxt = NULL;
    float *ds0 = NULL;
    rc = wan_downsample_2x_conv(rpc, &e->down0_ds, cur, H, W, &ds0, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H /= 2u; W /= 2u;
    cur = ds0; /* [96, H/2, W/2] */

    /* 3. down_blocks.3 (96 -> 192 w/ shortcut) + down_blocks.4 (192 -> 192) + down_blocks.5 ds */
    const size_t sp1 = (size_t)H * (size_t)W;
    nxt = (float *)malloc(192u * sp1 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    rc = wan_resnet_run(rpc, &e->down1_res[0], cur, nxt, H, W, tm);
    free(cur);
    if (rc != Q4_IMG_OK) { free(nxt); return rc; }
    cur = nxt; /* [192, H/2, W/2] */
    nxt = (float *)malloc(192u * sp1 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    rc = wan_resnet_run(rpc, &e->down1_res[1], cur, nxt, H, W, tm);
    free(cur);
    if (rc != Q4_IMG_OK) { free(nxt); return rc; }
    cur = nxt; nxt = NULL;
    float *ds1 = NULL;
    rc = wan_downsample_2x_conv(rpc, &e->down1_ds, cur, H, W, &ds1, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H /= 2u; W /= 2u;
    cur = ds1; /* [192, H/4, W/4] */

    /* 4. down_blocks.6 (192 -> 384 w/ shortcut) + down_blocks.7 (384 -> 384) + down_blocks.8 ds */
    const size_t sp2 = (size_t)H * (size_t)W;
    nxt = (float *)malloc(384u * sp2 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    rc = wan_resnet_run(rpc, &e->down2_res[0], cur, nxt, H, W, tm);
    free(cur);
    if (rc != Q4_IMG_OK) { free(nxt); return rc; }
    cur = nxt;
    nxt = (float *)malloc(384u * sp2 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    rc = wan_resnet_run(rpc, &e->down2_res[1], cur, nxt, H, W, tm);
    free(cur);
    if (rc != Q4_IMG_OK) { free(nxt); return rc; }
    cur = nxt; nxt = NULL;
    float *ds2 = NULL;
    rc = wan_downsample_2x_conv(rpc, &e->down2_ds, cur, H, W, &ds2, tm);
    free(cur);
    if (rc != Q4_IMG_OK) return rc;
    H /= 2u; W /= 2u;
    cur = ds2; /* [384, H/8, W/8] */

    /* 5. down_blocks.9..10 (384 -> 384) + mid_block (res0 -> attn0 -> res1) */
    const size_t sp3 = (size_t)H * (size_t)W;
    nxt = (float *)malloc(384u * sp3 * sizeof(float));
    if (!nxt) { free(cur); return Q4_IMG_ERR_OOM; }
    for (int i = 0; i < 2; i++) {
        rc = wan_resnet_run(rpc, &e->down3_res[i], cur, nxt, H, W, tm);
        if (rc != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
        float *sw = cur; cur = nxt; nxt = sw;
    }
    if ((rc = wan_resnet_run(rpc, &e->mid_res0, cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    { float *sw = cur; cur = nxt; nxt = sw; }
    if ((rc = wan_mid_attn_run(rpc, &e->mid_attn0, cur, H, W, tm))   != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    if ((rc = wan_resnet_run(rpc, &e->mid_res1, cur, nxt, H, W, tm)) != Q4_IMG_OK) { free(cur); free(nxt); return rc; }
    { float *sw = cur; cur = nxt; nxt = sw; }

    /* 6. encoder.norm_out -> SiLU -> encoder.conv_out (384 -> 32) -> quant_conv (32 -> 32) */
    const uint64_t tn0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(cur, e->norm_out_g, nxt, 384u, H, W);
    free(cur);
    q4_img_silu_inplace(nxt, 384u * sp3);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - tn0) * 1e-6;

    float *z32a = (float *)malloc(32u * sp3 * sizeof(float));
    float *z32b = (float *)malloc(32u * sp3 * sizeof(float));
    if (!z32a || !z32b) { free(nxt); free(z32a); free(z32b); return Q4_IMG_ERR_OOM; }

    rc = wan_conv2d_run(rpc, &e->conv_out, nxt, NULL, z32a, H, W, tm);
    free(nxt);
    if (rc == Q4_IMG_OK) {
        rc = wan_conv2d_run(rpc, &e->quant_conv, z32a, NULL, z32b, H, W, tm);
    }
    free(z32a);
    if (rc != Q4_IMG_OK) { free(z32b); return rc; }

    /* 7. DiagonalGaussianDistribution.mode() = first 16 mean channels, * scaling_factor (8.0064) */
    const float sc = multiply_by_scaling_factor ? Q4_WAN_VAE_SCALING_FACTOR : 1.0f;
    const size_t n16 = 16u * sp3;
    for (size_t i = 0u; i < n16; i++) {
        out_latents_chw[i] = z32b[i] * sc;
    }
    free(z32b);
    return Q4_IMG_OK;
}

int q4_img_wan_vae_encode_rgba_f32_ex(const q4_img_file_t *vae_file,
                                      q4_img_fastrpc_t *rpc,
                                      const float *rgba_chw_neg1_1,
                                      uint32_t img_h,
                                      uint32_t img_w,
                                      bool multiply_by_scaling_factor,
                                      float *out_latents_chw,
                                      q4_img_vae_timing_t *out_timing) {
    if (out_timing) memset(out_timing, 0, sizeof(*out_timing));
    if (!vae_file || !rgba_chw_neg1_1 || !out_latents_chw ||
        img_h < 8u || img_w < 8u || (img_h & 7u) != 0u || (img_w & 7u) != 0u) {
        return Q4_IMG_ERR_ARG;
    }
    wan_encoder_t *enc = NULL;
    int rc = wan_encoder_load(vae_file, &enc);
    if (rc != Q4_IMG_OK) return rc;
    rc = wan_encoder_run_rgba(enc, rpc, rgba_chw_neg1_1, img_h, img_w,
                              multiply_by_scaling_factor, out_latents_chw, out_timing);
    q4_img_fastrpc_release_scratch(rpc);
    wan_encoder_free(enc);
    return rc;
}

/* Bilinear resize RGBA u8 [in_h, in_w, 4] -> normalized [-1, 1] CHW [4, out_h, out_w] */
static void resize_rgba_u8_to_chw_f32(const uint8_t *rgba_u8,
                                      uint32_t in_w,
                                      uint32_t in_h,
                                      uint32_t out_w,
                                      uint32_t out_h,
                                      float *out_chw) {
    const size_t sp_out = (size_t)out_h * (size_t)out_w;
    const float sy = (float)in_h / (float)out_h;
    const float sx = (float)in_w / (float)out_w;
    for (uint32_t oy = 0u; oy < out_h; oy++) {
        float fy = ((float)oy + 0.5f) * sy - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > (float)(in_h - 1u)) fy = (float)(in_h - 1u);
        uint32_t y0 = (uint32_t)fy;
        uint32_t y1 = (y0 + 1u < in_h) ? (y0 + 1u) : y0;
        float wy = fy - (float)y0;
        for (uint32_t ox = 0u; ox < out_w; ox++) {
            float fx = ((float)ox + 0.5f) * sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            if (fx > (float)(in_w - 1u)) fx = (float)(in_w - 1u);
            uint32_t x0 = (uint32_t)fx;
            uint32_t x1 = (x0 + 1u < in_w) ? (x0 + 1u) : x0;
            float wx = fx - (float)x0;
            const uint8_t *p00 = rgba_u8 + ((size_t)y0 * in_w + x0) * 4u;
            const uint8_t *p01 = rgba_u8 + ((size_t)y0 * in_w + x1) * 4u;
            const uint8_t *p10 = rgba_u8 + ((size_t)y1 * in_w + x0) * 4u;
            const uint8_t *p11 = rgba_u8 + ((size_t)y1 * in_w + x1) * 4u;
            const size_t oidx = (size_t)oy * out_w + ox;
            for (uint32_t c = 0u; c < 4u; c++) {
                float top = (float)p00[c] * (1.0f - wx) + (float)p01[c] * wx;
                float bot = (float)p10[c] * (1.0f - wx) + (float)p11[c] * wx;
                float v   = top * (1.0f - wy) + bot * wy;
                out_chw[(size_t)c * sp_out + oidx] = (v / 127.5f) - 1.0f;
            }
        }
    }
}

int q4_img_vae_encode_rgba_u8(const q4_img_file_t *vae_file,
                              q4_img_fastrpc_t *rpc,
                              const uint8_t *rgba_u8,
                              uint32_t in_w,
                              uint32_t in_h,
                              uint32_t w_lat,
                              uint32_t h_lat,
                              float *out_latents_chw,
                              q4_img_vae_timing_t *out_timing) {
    if (!rgba_u8 || !out_latents_chw || in_w == 0u || in_h == 0u || w_lat == 0u || h_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t img_w = w_lat * 8u;
    const uint32_t img_h = h_lat * 8u;
    if (q4_img_wan_vae_file_has_encoder(vae_file)) {
        float *chw = (float *)malloc(4u * (size_t)img_h * (size_t)img_w * sizeof(float));
        if (!chw) return Q4_IMG_ERR_OOM;
        resize_rgba_u8_to_chw_f32(rgba_u8, in_w, in_h, img_w, img_h, chw);
        int rc = q4_img_wan_vae_encode_rgba_f32_ex(vae_file, rpc, chw, img_h, img_w,
                                                   true, out_latents_chw, out_timing);
        free(chw);
        return rc;
    }
    /* Fallback box-average when no 194-tensor WanVAE container is provided */
    const size_t sp_lat = (size_t)h_lat * (size_t)w_lat;
    for (uint32_t ly = 0u; ly < h_lat; ly++) {
        uint32_t y0 = (uint32_t)(((uint64_t)ly * in_h) / h_lat);
        uint32_t y1 = (uint32_t)(((uint64_t)(ly + 1u) * in_h) / h_lat);
        if (y1 <= y0) y1 = y0 + 1u;
        if (y1 > in_h) y1 = in_h;
        for (uint32_t lx = 0u; lx < w_lat; lx++) {
            uint32_t x0 = (uint32_t)(((uint64_t)lx * in_w) / w_lat);
            uint32_t x1 = (uint32_t)(((uint64_t)(lx + 1u) * in_w) / w_lat);
            if (x1 <= x0) x1 = x0 + 1u;
            if (x1 > in_w) x1 = in_w;
            float avg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            uint32_t cnt = 0u;
            for (uint32_t py = y0; py < y1; py++) {
                for (uint32_t px = x0; px < x1; px++) {
                    const uint8_t *p = rgba_u8 + ((size_t)py * in_w + px) * 4u;
                    for (uint32_t c = 0u; c < 4u; c++) avg[c] += ((float)p[c] / 127.5f) - 1.0f;
                    cnt++;
                }
            }
            if (cnt > 0u) {
                for (uint32_t c = 0u; c < 4u; c++) avg[c] /= (float)cnt;
            }
            const size_t oidx = (size_t)ly * w_lat + lx;
            for (uint32_t c = 0u; c < 16u; c++) {
                out_latents_chw[(size_t)c * sp_lat + oidx] = avg[c & 3u];
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 5b. Real AutoencoderKLFlux2 Decoder (Full [128,256,512,512] & Small
 *     [96,192,384,384] FLUX.2-small-decoder via Dynamic Shape Dispatch!)
 * ========================================================================= */

static bool flux2_td_is_1d(const q4_img_file_t *f, uint32_t idx, uint32_t len) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    return (td->qtype == (uint16_t)Q4_QT_BF16 && td->dims[0] == len && td->dims[1] == 0u &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static bool flux2_td_is_conv(const q4_img_file_t *f, uint32_t idx,
                             uint32_t co, uint32_t ci, uint32_t kh, uint32_t kw) {
    if (!f || idx >= f->tensor_count) return false;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[0] != co || td->dims[1] != ci) return false;
    bool k_ok = (td->dims[2] == kh && td->dims[3] == kw);
    if (!k_ok && kh == 1u && kw == 1u && td->dims[2] == 0u && td->dims[3] == 0u) k_ok = true;
    return k_ok && (td->byte_size == (uint64_t)co * ci * kh * kw * sizeof(uint16_t));
}

static bool flux2_find_blk_range(const q4_img_file_t *f, int16_t bid,
                                 uint32_t *out_begin, uint32_t *out_end) {
    bool found = false;
    uint32_t b = 0u, e = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        if (f->tensors[i].block_id == bid &&
            f->tensors[i].role_id == (uint32_t)Q4_IMG_ROLE_VAE_GENERIC) {
            if (!found) { b = i; found = true; }
            e = i + 1u;
        }
    }
    if (!found) return false;
    *out_begin = b;
    *out_end   = e;
    return true;
}

static bool flux2_parse_resnet_at(const q4_img_file_t *f, uint32_t *io_p, uint32_t blk_end,
                                  uint32_t c_in, uint32_t c_out,
                                  q4_img_flux2_vae_resnet_idx_t *out) {
    uint32_t p = *io_p;
    const bool has_sc = (c_in != c_out);
    const uint32_t need = has_sc ? 10u : 8u;
    if (p + need > blk_end) return false;
    if (!flux2_td_is_1d(f, p + 0u, c_out) ||
        !flux2_td_is_conv(f, p + 1u, c_out, c_in, 3u, 3u) ||
        !flux2_td_is_1d(f, p + 2u, c_out) ||
        !flux2_td_is_conv(f, p + 3u, c_out, c_out, 3u, 3u)) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->conv1_b = p + 0u; out->conv1_w = p + 1u;
    out->conv2_b = p + 2u; out->conv2_w = p + 3u;
    out->c_in    = c_in;   out->c_out   = c_out;
    out->has_shortcut = has_sc;
    uint32_t no = 4u;
    if (has_sc) {
        if (!flux2_td_is_1d(f, p + 4u, c_out) ||
            !flux2_td_is_conv(f, p + 5u, c_out, c_in, 1u, 1u)) {
            return false;
        }
        out->sc_b = p + 4u; out->sc_w = p + 5u;
        no = 6u;
    }
    if (!flux2_td_is_1d(f, p + no + 0u, c_in) ||
        !flux2_td_is_1d(f, p + no + 1u, c_in) ||
        !flux2_td_is_1d(f, p + no + 2u, c_out) ||
        !flux2_td_is_1d(f, p + no + 3u, c_out)) {
        return false;
    }
    out->norm1_b = p + no + 0u; out->norm1_w = p + no + 1u;
    out->norm2_b = p + no + 2u; out->norm2_w = p + no + 3u;
    *io_p = p + need;
    return true;
}

bool q4_img_flux2_vae_parse_layout(const q4_img_file_t *vae_file,
                                   q4_img_flux2_vae_layout_t *out) {
    if (!vae_file || !out) return false;
    memset(out, 0, sizeof(*out));
    if (vae_file->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_VAE_FLUX2 || vae_file->tensor_count < 110u) {
        return false;
    }

    uint32_t bn1_s, bn1_e, b0_s, b0_e, b1_s, b1_e, b2_s, b2_e, b3_s, b3_e;
    if (!flux2_find_blk_range(vae_file, -1, &bn1_s, &bn1_e) ||
        !flux2_find_blk_range(vae_file,  0, &b0_s,  &b0_e)  ||
        !flux2_find_blk_range(vae_file,  1, &b1_s,  &b1_e)  ||
        !flux2_find_blk_range(vae_file,  2, &b2_s,  &b2_e)  ||
        !flux2_find_blk_range(vae_file,  3, &b3_s,  &b3_e)) {
        return false;
    }
    if (bn1_s + 6u > bn1_e) return false;

    /* block_id == -1: decoder.conv_in, decoder.conv_norm_out, decoder.conv_out, [post_quant_conv] */
    const uint32_t C3 = vae_file->tensors[bn1_s + 1u].dims[0];
    const uint32_t C0 = vae_file->tensors[bn1_s + 2u].dims[0];
    if (C3 < 32u || (C3 % 32u) != 0u || C0 < 32u || (C0 % 32u) != 0u) return false;
    if (!flux2_td_is_1d(vae_file,   bn1_s + 0u, C3) ||
        !flux2_td_is_conv(vae_file, bn1_s + 1u, C3, 32u, 3u, 3u) ||
        !flux2_td_is_1d(vae_file,   bn1_s + 2u, C0) ||
        !flux2_td_is_1d(vae_file,   bn1_s + 3u, C0) ||
        !flux2_td_is_1d(vae_file,   bn1_s + 4u, 3u) ||
        !flux2_td_is_conv(vae_file, bn1_s + 5u, 3u, C0, 3u, 3u)) {
        return false;
    }
    out->conv_in_b  = bn1_s + 0u; out->conv_in_w  = bn1_s + 1u;
    out->norm_out_b = bn1_s + 2u; out->norm_out_w = bn1_s + 3u;
    out->conv_out_b = bn1_s + 4u; out->conv_out_w = bn1_s + 5u;

    for (uint32_t i = bn1_s + 6u; i < bn1_e; i++) {
        if (i > bn1_s &&
            flux2_td_is_1d(vae_file, i - 1u, 32u) &&
            flux2_td_is_conv(vae_file, i, 32u, 32u, 1u, 1u)) {
            out->has_post_quant = true;
            out->post_q_b = i - 1u;
            out->post_q_w = i;
            break;
        }
    }

    /* block_id == 0: mid_attn (10) -> mid_r[0] -> up_blocks.0.resnets[0..R-1] -> up_blocks.0.upsampler */
    uint32_t p = b0_s;
    if (p + 10u > b0_e) return false;
    if (!flux2_td_is_1d(vae_file,   p + 0u, C3) ||
        !flux2_td_is_1d(vae_file,   p + 1u, C3) ||
        !flux2_td_is_1d(vae_file,   p + 2u, C3) ||
        !flux2_td_is_conv(vae_file, p + 3u, C3, C3, 1u, 1u) ||
        !flux2_td_is_1d(vae_file,   p + 4u, C3) ||
        !flux2_td_is_conv(vae_file, p + 5u, C3, C3, 1u, 1u) ||
        !flux2_td_is_1d(vae_file,   p + 6u, C3) ||
        !flux2_td_is_conv(vae_file, p + 7u, C3, C3, 1u, 1u) ||
        !flux2_td_is_1d(vae_file,   p + 8u, C3) ||
        !flux2_td_is_conv(vae_file, p + 9u, C3, C3, 1u, 1u)) {
        return false;
    }
    out->mid_gn_b  = p + 0u; out->mid_gn_w  = p + 1u;
    out->mid_k_b   = p + 2u; out->mid_k_w   = p + 3u;
    out->mid_out_b = p + 4u; out->mid_out_w = p + 5u;
    out->mid_q_b   = p + 6u; out->mid_q_w   = p + 7u;
    out->mid_v_b   = p + 8u; out->mid_v_w   = p + 9u;
    p += 10u;

    if (!flux2_parse_resnet_at(vae_file, &p, b0_e, C3, C3, &out->mid_r[0])) return false;

    uint32_t R = 0u;
    while (R < 4u && p + 10u <= b0_e) {
        uint32_t p_try = p;
        q4_img_flux2_vae_resnet_idx_t tmp;
        if (!flux2_parse_resnet_at(vae_file, &p_try, b0_e, C3, C3, &tmp)) break;
        out->up_r[0][R++] = tmp;
        p = p_try;
    }
    if (R < 2u || p + 2u > b0_e ||
        !flux2_td_is_1d(vae_file, p + 0u, C3) ||
        !flux2_td_is_conv(vae_file, p + 1u, C3, C3, 3u, 3u)) {
        return false;
    }
    out->n_resnets   = R;
    out->up_conv_b[0] = p + 0u;
    out->up_conv_w[0] = p + 1u;

    /* block_id == 1: mid_r[1] -> up_blocks.1.resnets[0..R-1] -> up_blocks.1.upsampler */
    p = b1_s;
    if (!flux2_parse_resnet_at(vae_file, &p, b1_e, C3, C3, &out->mid_r[1])) return false;
    if (p + 2u > b1_e) return false;
    const uint32_t C2 = vae_file->tensors[p + 1u].dims[0];
    if (C2 < 32u || (C2 % 32u) != 0u) return false;
    if (!flux2_parse_resnet_at(vae_file, &p, b1_e, C3, C2, &out->up_r[1][0])) return false;
    for (uint32_t r = 1u; r < R; r++) {
        if (!flux2_parse_resnet_at(vae_file, &p, b1_e, C2, C2, &out->up_r[1][r])) return false;
    }
    if (p + 2u > b1_e ||
        !flux2_td_is_1d(vae_file, p + 0u, C2) ||
        !flux2_td_is_conv(vae_file, p + 1u, C2, C2, 3u, 3u)) {
        return false;
    }
    out->up_conv_b[1] = p + 0u;
    out->up_conv_w[1] = p + 1u;

    /* block_id == 2: up_blocks.2.resnets[0..R-1] -> up_blocks.2.upsampler */
    p = b2_s;
    if (p + 2u > b2_e) return false;
    const uint32_t C1 = vae_file->tensors[p + 1u].dims[0];
    if (C1 < 32u || (C1 % 32u) != 0u) return false;
    if (!flux2_parse_resnet_at(vae_file, &p, b2_e, C2, C1, &out->up_r[2][0])) return false;
    for (uint32_t r = 1u; r < R; r++) {
        if (!flux2_parse_resnet_at(vae_file, &p, b2_e, C1, C1, &out->up_r[2][r])) return false;
    }
    if (p + 2u > b2_e ||
        !flux2_td_is_1d(vae_file, p + 0u, C1) ||
        !flux2_td_is_conv(vae_file, p + 1u, C1, C1, 3u, 3u)) {
        return false;
    }
    out->up_conv_b[2] = p + 0u;
    out->up_conv_w[2] = p + 1u;

    /* block_id == 3: up_blocks.3.resnets[0..R-1] (no upsampler) */
    p = b3_s;
    if (!flux2_parse_resnet_at(vae_file, &p, b3_e, C1, C0, &out->up_r[3][0])) return false;
    for (uint32_t r = 1u; r < R; r++) {
        if (!flux2_parse_resnet_at(vae_file, &p, b3_e, C0, C0, &out->up_r[3][r])) return false;
    }

    out->c_stage[0] = C0;
    out->c_stage[1] = C1;
    out->c_stage[2] = C2;
    out->c_stage[3] = C3;
    return true;
}

bool q4_img_flux2_vae_file_valid(const q4_img_file_t *vae_file) {
    q4_img_flux2_vae_layout_t L;
    return q4_img_flux2_vae_parse_layout(vae_file, &L);
}

typedef struct flux2_resnet_w {
    wan_conv_w_t conv1;
    wan_conv_w_t conv2;
    bool         has_shortcut;
    wan_conv_w_t shortcut;
    float       *norm1_g;
    float       *norm1_b;
    float       *norm2_g;
    float       *norm2_b;
} flux2_resnet_w_t;

typedef struct flux2_decoder {
    q4_img_flux2_vae_layout_t L;
    wan_conv_w_t              post_quant;
    wan_conv_w_t              conv_in;
    float                    *mid_gn_g;
    float                    *mid_gn_b;
    wan_conv_w_t              mid_q;
    wan_conv_w_t              mid_k;
    wan_conv_w_t              mid_v;
    wan_conv_w_t              mid_out;
    flux2_resnet_w_t          mid_r[2];
    flux2_resnet_w_t          up_r[4][4];
    wan_conv_w_t              up_conv[3];
    float                    *norm_out_g;
    float                    *norm_out_b;
    wan_conv_w_t              conv_out;
} flux2_decoder_t;

static void flux2_resnet_free(flux2_resnet_w_t *r) {
    wan_conv_free(&r->conv1);
    wan_conv_free(&r->conv2);
    wan_conv_free(&r->shortcut);
    free(r->norm1_g); free(r->norm1_b);
    free(r->norm2_g); free(r->norm2_b);
    memset(r, 0, sizeof(*r));
}

static void flux2_decoder_free(flux2_decoder_t *d) {
    if (!d) return;
    wan_conv_free(&d->post_quant);
    wan_conv_free(&d->conv_in);
    free(d->mid_gn_g); free(d->mid_gn_b);
    wan_conv_free(&d->mid_q); wan_conv_free(&d->mid_k);
    wan_conv_free(&d->mid_v); wan_conv_free(&d->mid_out);
    flux2_resnet_free(&d->mid_r[0]);
    flux2_resnet_free(&d->mid_r[1]);
    for (uint32_t s = 0u; s < 4u; s++) {
        for (uint32_t r = 0u; r < 4u; r++) flux2_resnet_free(&d->up_r[s][r]);
    }
    for (uint32_t s = 0u; s < 3u; s++) wan_conv_free(&d->up_conv[s]);
    free(d->norm_out_g); free(d->norm_out_b);
    wan_conv_free(&d->conv_out);
    free(d);
}

static int flux2_load_conv2d(const q4_img_file_t *f, uint32_t b_idx, uint32_t w_idx,
                             uint32_t c_out, uint32_t c_in, uint32_t k_h, uint32_t k_w,
                             wan_conv_w_t *out) {
    memset(out, 0, sizeof(*out));
    if (!flux2_td_is_1d(f, b_idx, c_out) || !flux2_td_is_conv(f, w_idx, c_out, c_in, k_h, k_w)) {
        return Q4_IMG_ERR_FORMAT;
    }
    int rc = wan_load_vec_bf16_as_f32(f, b_idx, c_out, &out->b_f32);
    if (rc != Q4_IMG_OK) return rc;
    const size_t n_el = (size_t)c_out * c_in * k_h * k_w;
    uint16_t *w2d = (uint16_t *)malloc(n_el * sizeof(uint16_t));
    if (!w2d) { wan_conv_free(out); return Q4_IMG_ERR_OOM; }
    rc = q4_img_file_read_exact(f, f->tensors[w_idx].file_offset, w2d, n_el * sizeof(uint16_t));
    if (rc != Q4_IMG_OK) { free(w2d); wan_conv_free(out); return rc; }
    out->w_bf16 = w2d;
    out->c_out  = c_out;
    out->c_in   = c_in;
    out->k_h    = k_h;
    out->k_w    = k_w;
    return Q4_IMG_OK;
}

static int flux2_load_resnet(const q4_img_file_t *f,
                             const q4_img_flux2_vae_resnet_idx_t *ri,
                             flux2_resnet_w_t *out) {
    memset(out, 0, sizeof(*out));
    out->has_shortcut = ri->has_shortcut;
    int rc = flux2_load_conv2d(f, ri->conv1_b, ri->conv1_w, ri->c_out, ri->c_in, 3u, 3u, &out->conv1);
    if (rc != Q4_IMG_OK) return rc;
    rc = flux2_load_conv2d(f, ri->conv2_b, ri->conv2_w, ri->c_out, ri->c_out, 3u, 3u, &out->conv2);
    if (rc != Q4_IMG_OK) { flux2_resnet_free(out); return rc; }
    if (ri->has_shortcut) {
        rc = flux2_load_conv2d(f, ri->sc_b, ri->sc_w, ri->c_out, ri->c_in, 1u, 1u, &out->shortcut);
        if (rc != Q4_IMG_OK) { flux2_resnet_free(out); return rc; }
    }
    if ((rc = wan_load_vec_bf16_as_f32(f, ri->norm1_b, ri->c_in,  &out->norm1_b)) != Q4_IMG_OK ||
        (rc = wan_load_vec_bf16_as_f32(f, ri->norm1_w, ri->c_in,  &out->norm1_g)) != Q4_IMG_OK ||
        (rc = wan_load_vec_bf16_as_f32(f, ri->norm2_b, ri->c_out, &out->norm2_b)) != Q4_IMG_OK ||
        (rc = wan_load_vec_bf16_as_f32(f, ri->norm2_w, ri->c_out, &out->norm2_g)) != Q4_IMG_OK) {
        flux2_resnet_free(out);
        return rc;
    }
    return Q4_IMG_OK;
}

static int flux2_decoder_load(const q4_img_file_t *f, flux2_decoder_t **out_dec) {
    *out_dec = NULL;
    q4_img_flux2_vae_layout_t L;
    if (!q4_img_flux2_vae_parse_layout(f, &L)) return Q4_IMG_ERR_FORMAT;

    flux2_decoder_t *d = (flux2_decoder_t *)calloc(1u, sizeof(*d));
    if (!d) return Q4_IMG_ERR_OOM;
    d->L = L;

    const uint32_t C0 = L.c_stage[0], C1 = L.c_stage[1], C2 = L.c_stage[2], C3 = L.c_stage[3];
    int rc = Q4_IMG_OK;
    if (L.has_post_quant) {
        if ((rc = flux2_load_conv2d(f, L.post_q_b, L.post_q_w, 32u, 32u, 1u, 1u, &d->post_quant)) != Q4_IMG_OK) goto fail;
    }
    if ((rc = flux2_load_conv2d(f, L.conv_in_b, L.conv_in_w, C3, 32u, 3u, 3u, &d->conv_in)) != Q4_IMG_OK) goto fail;

    if ((rc = wan_load_vec_bf16_as_f32(f, L.mid_gn_b, C3, &d->mid_gn_b)) != Q4_IMG_OK ||
        (rc = wan_load_vec_bf16_as_f32(f, L.mid_gn_w, C3, &d->mid_gn_g)) != Q4_IMG_OK ||
        (rc = flux2_load_conv2d(f, L.mid_q_b,   L.mid_q_w,   C3, C3, 1u, 1u, &d->mid_q))   != Q4_IMG_OK ||
        (rc = flux2_load_conv2d(f, L.mid_k_b,   L.mid_k_w,   C3, C3, 1u, 1u, &d->mid_k))   != Q4_IMG_OK ||
        (rc = flux2_load_conv2d(f, L.mid_v_b,   L.mid_v_w,   C3, C3, 1u, 1u, &d->mid_v))   != Q4_IMG_OK ||
        (rc = flux2_load_conv2d(f, L.mid_out_b, L.mid_out_w, C3, C3, 1u, 1u, &d->mid_out)) != Q4_IMG_OK) {
        goto fail;
    }

    if ((rc = flux2_load_resnet(f, &L.mid_r[0], &d->mid_r[0])) != Q4_IMG_OK) goto fail;
    if ((rc = flux2_load_resnet(f, &L.mid_r[1], &d->mid_r[1])) != Q4_IMG_OK) goto fail;

    const uint32_t up_c[3] = { C3, C2, C1 };
    for (uint32_t s = 0u; s < 4u; s++) {
        for (uint32_t r = 0u; r < L.n_resnets; r++) {
            if ((rc = flux2_load_resnet(f, &L.up_r[s][r], &d->up_r[s][r])) != Q4_IMG_OK) goto fail;
        }
        if (s < 3u) {
            if ((rc = flux2_load_conv2d(f, L.up_conv_b[s], L.up_conv_w[s],
                                        up_c[s], up_c[s], 3u, 3u, &d->up_conv[s])) != Q4_IMG_OK) goto fail;
        }
    }

    if ((rc = wan_load_vec_bf16_as_f32(f, L.norm_out_b, C0, &d->norm_out_b)) != Q4_IMG_OK ||
        (rc = wan_load_vec_bf16_as_f32(f, L.norm_out_w, C0, &d->norm_out_g)) != Q4_IMG_OK ||
        (rc = flux2_load_conv2d(f, L.conv_out_b, L.conv_out_w, 3u, C0, 3u, 3u, &d->conv_out)) != Q4_IMG_OK) {
        goto fail;
    }

    *out_dec = d;
    return Q4_IMG_OK;

fail:
    flux2_decoder_free(d);
    return rc;
}

/* Strict FP32/FP64 GroupNorm(num_groups=32, eps=1e-6) + optional SiLU (8T parallel over groups) */
typedef struct flux2_gn32_job {
    const float *x;
    const float *gamma;
    const float *beta;
    float       *y;
    uint32_t     C;
    size_t       sp;
    bool         do_silu;
} flux2_gn32_job_t;

static void flux2_gn32_worker(void *arg, uint32_t tid, uint32_t nt) {
    const flux2_gn32_job_t *j = (const flux2_gn32_job_t *)arg;
    const uint32_t g0 = (32u * tid) / nt;
    const uint32_t g1 = (32u * (tid + 1u)) / nt;
    const uint32_t Gc = j->C / 32u;
    const size_t   sp = j->sp;
    const double   inv_n = 1.0 / ((double)Gc * (double)sp);

    for (uint32_t g = g0; g < g1; g++) {
        const uint32_t c_start = g * Gc;
        double sum = 0.0;
        for (uint32_t ci = 0u; ci < Gc; ci++) {
            const float *xp = j->x + (size_t)(c_start + ci) * sp;
            for (size_t p = 0u; p < sp; p++) sum += (double)xp[p];
        }
        const double mean = sum * inv_n;
        double var_sum = 0.0;
        for (uint32_t ci = 0u; ci < Gc; ci++) {
            const float *xp = j->x + (size_t)(c_start + ci) * sp;
            for (size_t p = 0u; p < sp; p++) {
                const double d = (double)xp[p] - mean;
                var_sum += d * d;
            }
        }
        const float inv_std = 1.0f / sqrtf((float)(var_sum * inv_n) + 1e-6f);
        for (uint32_t ci = 0u; ci < Gc; ci++) {
            const uint32_t c = c_start + ci;
            const float sc = inv_std * j->gamma[c];
            const float bi = j->beta[c] - (float)mean * sc;
            const float *xp = j->x + (size_t)c * sp;
            float       *yp = j->y + (size_t)c * sp;
            for (size_t p = 0u; p < sp; p++) yp[p] = xp[p] * sc + bi;
            if (j->do_silu) q4_arm64_silu_f32(yp, sp);
        }
    }
}

static void flux2_groupnorm32_chw(const float *x, const float *gamma, const float *beta,
                                  float *y, uint32_t C, uint32_t H, uint32_t W, bool do_silu) {
    const size_t sp = (size_t)H * (size_t)W;
    flux2_gn32_job_t job = { x, gamma, beta, y, C, sp, do_silu };
    q4_img_parallel_run((sp >= 64u) ? 8u : 1u, flux2_gn32_worker, &job);
}

static int flux2_resnet_run(q4_img_fastrpc_t *rpc, const flux2_resnet_w_t *r,
                            const float *x_in, float *y_out, uint32_t H, uint32_t W,
                            q4_img_vae_timing_t *tm) {
    const uint32_t ci = r->conv1.c_in;
    const uint32_t co = r->conv1.c_out;
    const size_t   sp = (size_t)H * (size_t)W;

    /* Phased scratch allocation: peak is max(ci+co, 2*co) instead of ci+3*co (-33%..-50% RAM!). */
    float *tmp_in  = (float *)malloc((size_t)ci * sp * sizeof(float));
    float *tmp_mid = (float *)malloc((size_t)co * sp * sizeof(float));
    if (!tmp_in || !tmp_mid) {
        free(tmp_in); free(tmp_mid);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    flux2_groupnorm32_chw(x_in, r->norm1_g, r->norm1_b, tmp_in, ci, H, W, true);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &r->conv1, tmp_in, NULL, tmp_mid, H, W, tm);
    free(tmp_in);
    if (rc != Q4_IMG_OK) { free(tmp_mid); return rc; }

    float *tmp_n2 = (float *)malloc((size_t)co * sp * sizeof(float));
    if (!tmp_n2) { free(tmp_mid); return Q4_IMG_ERR_OOM; }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    flux2_groupnorm32_chw(tmp_mid, r->norm2_g, r->norm2_b, tmp_n2, co, H, W, true);
    free(tmp_mid);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    float *sc_buf = NULL;
    const float *res_ptr = x_in;
    if (r->has_shortcut) {
        sc_buf = (float *)malloc((size_t)co * sp * sizeof(float));
        if (!sc_buf) { free(tmp_n2); return Q4_IMG_ERR_OOM; }
        rc = wan_conv2d_run(rpc, &r->shortcut, x_in, NULL, sc_buf, H, W, tm);
        if (rc != Q4_IMG_OK) { free(tmp_n2); free(sc_buf); return rc; }
        res_ptr = sc_buf;
    }
    rc = wan_conv2d_run(rpc, &r->conv2, tmp_n2, res_ptr, y_out, H, W, tm);
    free(tmp_n2);
    free(sc_buf);
    return rc;
}

static int flux2_mid_attn_run(q4_img_fastrpc_t *rpc, const flux2_decoder_t *d,
                              float *x_io, uint32_t H, uint32_t W,
                              q4_img_vae_timing_t *tm) {
    const uint32_t C = d->L.c_stage[3];
    const size_t   S = (size_t)H * (size_t)W;
    float *h     = (float *)malloc((size_t)C * S * sizeof(float));
    float *q_chw = (float *)malloc((size_t)C * S * sizeof(float));
    float *k_chw = (float *)malloc((size_t)C * S * sizeof(float));
    float *v_chw = (float *)malloc((size_t)C * S * sizeof(float));
    float *Q     = (float *)malloc(S * C * sizeof(float));
    float *K     = (float *)malloc(S * C * sizeof(float));
    float *V     = (float *)malloc(S * C * sizeof(float));
    float *O     = (float *)malloc(S * C * sizeof(float));
    if (!h || !q_chw || !k_chw || !v_chw || !Q || !K || !V || !O) {
        free(h); free(q_chw); free(k_chw); free(v_chw);
        free(Q); free(K); free(V); free(O);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    flux2_groupnorm32_chw(x_io, d->mid_gn_g, d->mid_gn_b, h, C, H, W, false);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &d->mid_q, h, NULL, q_chw, H, W, tm);
    if (rc == Q4_IMG_OK) rc = wan_conv2d_run(rpc, &d->mid_k, h, NULL, k_chw, H, W, tm);
    if (rc == Q4_IMG_OK) rc = wan_conv2d_run(rpc, &d->mid_v, h, NULL, v_chw, H, W, tm);
    free(h);
    if (rc != Q4_IMG_OK) {
        free(q_chw); free(k_chw); free(v_chw); free(Q); free(K); free(V); free(O);
        return rc;
    }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    for (uint32_t c = 0u; c < C; c++) {
        const float *sq = q_chw + (size_t)c * S;
        const float *sk = k_chw + (size_t)c * S;
        const float *sv = v_chw + (size_t)c * S;
        for (size_t p = 0u; p < S; p++) {
            Q[p * C + c] = sq[p];
            K[p * C + c] = sk[p];
            V[p * C + c] = sv[p];
        }
    }
    free(q_chw); free(k_chw); free(v_chw);

    wan_mid_attn_job_t maj = { Q, K, V, O, S, C, 1.0f / sqrtf((float)C) };
    q4_img_parallel_run((S >= 64u) ? 8u : 1u, wan_mid_attn_worker, &maj);
    free(Q); free(K); free(V);

    float *o_chw = (float *)malloc((size_t)C * S * sizeof(float));
    if (!o_chw) { free(O); return Q4_IMG_ERR_OOM; }
    for (uint32_t c = 0u; c < C; c++) {
        float *dst = o_chw + (size_t)c * S;
        for (size_t p = 0u; p < S; p++) dst[p] = O[p * C + c];
    }
    free(O);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    rc = wan_conv2d_run(rpc, &d->mid_out, o_chw, x_io, x_io, H, W, tm);
    free(o_chw);
    return rc;
}

int q4_img_flux2_vae_decode_rgb_f32_ex(const q4_img_file_t *vae_file,
                                       q4_img_fastrpc_t *rpc,
                                       const float *latents_chw,
                                       uint32_t h_lat,
                                       uint32_t w_lat,
                                       bool apply_bn_unpatchify,
                                       bool clamp_neg1_pos1,
                                       float *out_rgb_f32,
                                       q4_img_vae_timing_t *out_timing) {
    if (out_timing) memset(out_timing, 0, sizeof(*out_timing));
    if (!vae_file || !latents_chw || !out_rgb_f32 || h_lat == 0u || w_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    flux2_decoder_t *d = NULL;
    int rc = flux2_decoder_load(vae_file, &d);
    if (rc != Q4_IMG_OK) return rc;

    const uint32_t C0 = d->L.c_stage[0], C1 = d->L.c_stage[1];
    const uint32_t C2 = d->L.c_stage[2], C3 = d->L.c_stage[3];
    const uint32_t up_c[4] = { C3, C2, C1, C0 };

    uint32_t H = apply_bn_unpatchify ? (h_lat * 2u) : h_lat;
    uint32_t W = apply_bn_unpatchify ? (w_lat * 2u) : w_lat;
    const size_t sp0 = (size_t)H * (size_t)W;

    float *z32 = (float *)malloc(32u * sp0 * sizeof(float));
    if (!z32) { flux2_decoder_free(d); return Q4_IMG_ERR_OOM; }

    if (apply_bn_unpatchify) {
        rc = q4_img_flux2_bn_unpatchify(latents_chw, vae_file->vae_bn_mean, vae_file->vae_bn_var,
                                        1e-4f, h_lat, w_lat, z32);
        if (rc != Q4_IMG_OK) { free(z32); flux2_decoder_free(d); return rc; }
    } else {
        memcpy(z32, latents_chw, 32u * sp0 * sizeof(float));
    }

    /* Optional post_quant_conv (32 -> 32, 1x1) */
    float *z_post = z32;
    if (d->L.has_post_quant) {
        z_post = (float *)malloc(32u * sp0 * sizeof(float));
        if (!z_post) { free(z32); flux2_decoder_free(d); return Q4_IMG_ERR_OOM; }
        rc = wan_conv2d_run(rpc, &d->post_quant, z32, NULL, z_post, H, W, out_timing);
        free(z32);
        if (rc != Q4_IMG_OK) { free(z_post); flux2_decoder_free(d); return rc; }
    }

    /* decoder.conv_in (32 -> C3, 3x3) */
    float *cur = (float *)malloc((size_t)C3 * sp0 * sizeof(float));
    float *nxt = (float *)malloc((size_t)C3 * sp0 * sizeof(float));
    if (!cur || !nxt) {
        free(z_post); free(cur); free(nxt); flux2_decoder_free(d);
        return Q4_IMG_ERR_OOM;
    }
    rc = wan_conv2d_run(rpc, &d->conv_in, z_post, NULL, cur, H, W, out_timing);
    free(z_post);
    if (rc != Q4_IMG_OK) { free(cur); free(nxt); flux2_decoder_free(d); return rc; }

    /* mid_block: res0 -> spatial attn -> res1 */
    if ((rc = flux2_resnet_run(rpc, &d->mid_r[0], cur, nxt, H, W, out_timing)) != Q4_IMG_OK) goto cleanup;
    { float *sw = cur; cur = nxt; nxt = sw; }
    if ((rc = flux2_mid_attn_run(rpc, d, cur, H, W, out_timing)) != Q4_IMG_OK) goto cleanup;
    if ((rc = flux2_resnet_run(rpc, &d->mid_r[1], cur, nxt, H, W, out_timing)) != Q4_IMG_OK) goto cleanup;
    { float *sw = cur; cur = nxt; nxt = sw; }

    /* 4 UpDecoderBlock2D stages: C3 -> C2 -> C1 -> C0 */
    for (uint32_t s = 0u; s < 4u; s++) {
        const uint32_t cs = up_c[s];
        const size_t   sp = (size_t)H * (size_t)W;
        if (!nxt) {
            nxt = (float *)malloc((size_t)cs * sp * sizeof(float));
            if (!nxt) { rc = Q4_IMG_ERR_OOM; goto cleanup; }
        }
        /* First resnet may change channel count (up_r[s][0]: c_in -> cs) */
        if (d->up_r[s][0].conv1.c_in != cs) {
            float *out0 = (float *)malloc((size_t)cs * sp * sizeof(float));
            if (!out0) { rc = Q4_IMG_ERR_OOM; goto cleanup; }
            rc = flux2_resnet_run(rpc, &d->up_r[s][0], cur, out0, H, W, out_timing);
            free(cur); cur = out0;
            free(nxt); nxt = NULL;
            if (rc != Q4_IMG_OK) goto cleanup;
            nxt = (float *)malloc((size_t)cs * sp * sizeof(float));
            if (!nxt) { rc = Q4_IMG_ERR_OOM; goto cleanup; }
        } else {
            rc = flux2_resnet_run(rpc, &d->up_r[s][0], cur, nxt, H, W, out_timing);
            if (rc != Q4_IMG_OK) goto cleanup;
            float *sw = cur; cur = nxt; nxt = sw;
        }

        for (uint32_t r = 1u; r < d->L.n_resnets; r++) {
            rc = flux2_resnet_run(rpc, &d->up_r[s][r], cur, nxt, H, W, out_timing);
            if (rc != Q4_IMG_OK) goto cleanup;
            float *sw = cur; cur = nxt; nxt = sw;
        }

        if (s < 3u) {
            free(nxt); nxt = NULL;
            float *up_out = NULL;
            rc = wan_upsample_2x_and_resample(rpc, &d->up_conv[s], cur, cs, H, W, &up_out, out_timing);
            free(cur); cur = up_out;
            if (rc != Q4_IMG_OK) goto cleanup;
            H *= 2u; W *= 2u;
        }
    }

    /* conv_norm_out (GroupNorm32) -> SiLU -> conv_out (C0 -> 3 RGB) */
    {
        const size_t sp_out = (size_t)H * (size_t)W;
        const uint64_t tn0 = out_timing ? q4_img_now_ns() : 0ULL;
        flux2_groupnorm32_chw(cur, d->norm_out_g, d->norm_out_b, nxt, C0, H, W, true);
        free(cur); cur = NULL;
        if (out_timing) out_timing->other_ms += (double)(q4_img_now_ns() - tn0) * 1e-6;
        rc = wan_conv2d_run(rpc, &d->conv_out, nxt, NULL, out_rgb_f32, H, W, out_timing);
        free(nxt); nxt = NULL;
        if (rc == Q4_IMG_OK && clamp_neg1_pos1) {
            const size_t n3 = 3u * sp_out;
            for (size_t i = 0u; i < n3; i++) {
                float v = out_rgb_f32[i];
                if (!(v == v)) v = 0.0f;
                else if (v < -1.0f) v = -1.0f;
                else if (v >  1.0f) v =  1.0f;
                out_rgb_f32[i] = v;
            }
        }
    }

cleanup:
    free(cur);
    free(nxt);
    q4_img_fastrpc_release_scratch(rpc);
    flux2_decoder_free(d);
    return rc;
}

/* =========================================================================
 * 6. Built-In VAE Decode / Encode (Real WanVAE + Synthetic Unit Fallback)
 * ========================================================================= */

typedef struct builtin_vae_ctx {
    const q4_img_file_t *vae_file;
    q4_img_fastrpc_t    *rpc;
    wan_decoder_t       *wan_dec;
    bool                 is_flux2_bn;
    uint32_t             groups;
} builtin_vae_ctx_t;

static int wan_vae_tile_decode_cb(const float *tile_lat,
                                  uint32_t c,
                                  uint32_t lh,
                                  uint32_t lw,
                                  float *tile_rgb_f32,
                                  uint32_t oh,
                                  uint32_t ow,
                                  void *user) {
    const builtin_vae_ctx_t *vc = (const builtin_vae_ctx_t *)user;
    if (!vc || !vc->wan_dec || c != 16u || oh != lh * 8u || ow != lw * 8u) {
        return Q4_IMG_ERR_ARG;
    }
    const size_t osp = (size_t)oh * (size_t)ow;
    float *rgba = (float *)malloc(4u * osp * sizeof(float));
    if (!rgba) return Q4_IMG_ERR_OOM;
    int rc = wan_decoder_run_tile_rgba(vc->wan_dec, vc->rpc, tile_lat, lh, lw,
                                       true, true, rgba, NULL);
    if (rc == Q4_IMG_OK) {
        /* Map RGB channels 0..2 from [-1, 1] -> [0, 1] for feathered tile stitcher */
        for (uint32_t ch = 0u; ch < 3u; ch++) {
            const float *src = rgba + (size_t)ch * osp;
            float       *dst = tile_rgb_f32 + (size_t)ch * osp;
            for (size_t i = 0u; i < osp; i++) dst[i] = (src[i] + 1.0f) * 0.5f;
        }
    }
    free(rgba);
    return rc;
}

static int builtin_vae_tile_decode(const float *tile_lat,
                                   uint32_t c,
                                   uint32_t lh,
                                   uint32_t lw,
                                   float *tile_rgb_f32,
                                   uint32_t oh,
                                   uint32_t ow,
                                   void *user) {
    const builtin_vae_ctx_t *vc = (const builtin_vae_ctx_t *)user;
    const size_t lsp = (size_t)lh * (size_t)lw;
    float *gn_buf = (float *)malloc((size_t)c * lsp * sizeof(float));
    if (!gn_buf) return Q4_IMG_ERR_OOM;

    uint32_t groups = (vc && vc->groups > 0u && (c % vc->groups) == 0u) ? vc->groups : 1u;
    int rc = q4_img_fp32_groupnorm(tile_lat, gn_buf, c, lh, lw, groups, NULL, NULL, 1e-6f);
    if (rc != Q4_IMG_OK) {
        free(gn_buf);
        return rc;
    }

    /* Smooth FP32 residual + bilinear upsample to [3, oh, ow] in [0, 1] */
    const float inv_c = 1.0f / sqrtf((float)(c > 0u ? c : 1u));
    float *low_rgb = (float *)calloc(3u * lsp, sizeof(float));
    if (!low_rgb) {
        free(gn_buf);
        return Q4_IMG_ERR_OOM;
    }
    for (size_t p = 0u; p < lsp; p++) {
        float acc[3] = { 0.0f, 0.0f, 0.0f };
        for (uint32_t ch = 0u; ch < c; ch++) {
            /* FP32 residual accumulation: normalized + raw latent skip */
            float v = 0.5f * gn_buf[(size_t)ch * lsp + p] + 0.5f * tile_lat[(size_t)ch * lsp + p];
            acc[ch % 3u] += v * inv_c;
        }
        low_rgb[0u * lsp + p] = 0.5f + 0.5f * tanhf(acc[0] * 0.85f);
        low_rgb[1u * lsp + p] = 0.5f + 0.5f * tanhf(acc[1] * 0.85f);
        low_rgb[2u * lsp + p] = 0.5f + 0.5f * tanhf(acc[2] * 0.85f);
    }
    free(gn_buf);

    if (lh == 0u || lw == 0u || oh == 0u || ow == 0u) {
        free(low_rgb);
        return Q4_IMG_ERR_ARG;
    }
    const size_t osp = (size_t)oh * (size_t)ow;
    for (uint32_t ch = 0u; ch < 3u; ch++) {
        const float *src = low_rgb + (size_t)ch * lsp;
        float       *dst = tile_rgb_f32 + (size_t)ch * osp;
        for (uint32_t oy = 0u; oy < oh; oy++) {
            float fy = (oh > 1u) ? ((float)oy * (float)(lh - 1u) / (float)(oh - 1u)) : 0.0f;
            uint32_t y0 = (fy >= 0.0f) ? (uint32_t)fy : 0u;
            if (y0 >= lh) y0 = lh - 1u;
            uint32_t y1 = (y0 + 1u < lh) ? (y0 + 1u) : (lh - 1u);
            float wy = fy - (float)y0;
            for (uint32_t ox = 0u; ox < ow; ox++) {
                float fx = (ow > 1u) ? ((float)ox * (float)(lw - 1u) / (float)(ow - 1u)) : 0.0f;
                uint32_t x0 = (fx >= 0.0f) ? (uint32_t)fx : 0u;
                if (x0 >= lw) x0 = lw - 1u;
                uint32_t x1 = (x0 + 1u < lw) ? (x0 + 1u) : (lw - 1u);
                float wx = fx - (float)x0;
                float v00 = src[(size_t)y0 * lw + x0];
                float v01 = src[(size_t)y0 * lw + x1];
                float v10 = src[(size_t)y1 * lw + x0];
                float v11 = src[(size_t)y1 * lw + x1];
                float top = v00 + (v01 - v00) * wx;
                float bot = v10 + (v11 - v10) * wx;
                dst[(size_t)oy * ow + ox] = top + (bot - top) * wy;
            }
        }
    }
    free(low_rgb);
    return Q4_IMG_OK;
}

int q4_img_vae_decode_image_ex(const q4_img_file_t *vae_file,
                               q4_img_fastrpc_t *rpc,
                               const float *latents_hwc,
                               uint32_t w_lat,
                               uint32_t h_lat,
                               uint32_t c_lat,
                               uint32_t out_w,
                               uint32_t out_h,
                               uint8_t *out_rgb_u8) {
    if (!latents_hwc || !out_rgb_u8 || w_lat == 0u || h_lat == 0u ||
        c_lat == 0u || out_w == 0u || out_h == 0u) {
        return Q4_IMG_ERR_ARG;
    }

    /* Convert HWC -> CHW */
    const size_t lsp = (size_t)h_lat * (size_t)w_lat;
    float *chw = (float *)malloc((size_t)c_lat * lsp * sizeof(float));
    if (!chw) return Q4_IMG_ERR_OOM;
    for (uint32_t y = 0u; y < h_lat; y++) {
        for (uint32_t x = 0u; x < w_lat; x++) {
            const float *src = latents_hwc + ((size_t)y * w_lat + x) * c_lat;
            const size_t idx = (size_t)y * w_lat + x;
            for (uint32_t c = 0u; c < c_lat; c++) {
                chw[(size_t)c * lsp + idx] = src[c];
            }
        }
    }

    if (c_lat == 128u && vae_file && q4_img_flux2_vae_file_valid(vae_file)) {
        const uint32_t dec_h = h_lat * 16u;
        const uint32_t dec_w = w_lat * 16u;
        const size_t   dsp   = (size_t)dec_h * (size_t)dec_w;
        float *rgb_f32 = (float *)malloc(3u * dsp * sizeof(float));
        if (!rgb_f32) { free(chw); return Q4_IMG_ERR_OOM; }
        int rc = q4_img_flux2_vae_decode_rgb_f32_ex(vae_file, rpc, chw, h_lat, w_lat,
                                                    true, true, rgb_f32, NULL);
        free(chw);
        if (rc != Q4_IMG_OK) { free(rgb_f32); return rc; }
        for (uint32_t y = 0u; y < out_h; y++) {
            uint32_t sy = (dec_h == out_h) ? y : (uint32_t)(((uint64_t)y * dec_h) / out_h);
            if (sy >= dec_h) sy = dec_h - 1u;
            for (uint32_t x = 0u; x < out_w; x++) {
                uint32_t sx = (dec_w == out_w) ? x : (uint32_t)(((uint64_t)x * dec_w) / out_w);
                if (sx >= dec_w) sx = dec_w - 1u;
                const size_t si = (size_t)sy * dec_w + sx;
                uint8_t *dst = out_rgb_u8 + ((size_t)y * out_w + x) * 3u;
                for (uint32_t ch = 0u; ch < 3u; ch++) {
                    float v = (rgb_f32[(size_t)ch * dsp + si] * 0.5f + 0.5f) * 255.0f;
                    if (!(v == v) || v <= 0.0f) dst[ch] = 0u;
                    else if (v >= 255.0f)       dst[ch] = 255u;
                    else                        dst[ch] = (uint8_t)(v + 0.5f);
                }
            }
        }
        free(rgb_f32);
        return Q4_IMG_OK;
    }

    float *work_chw = chw;
    uint32_t work_c = c_lat, work_h = h_lat, work_w = w_lat;
    bool flux2_unpatched = false;
    if (c_lat == 128u && vae_file && vae_file->hdr.arch_id == (uint32_t)Q4_IMG_ARCH_VAE_FLUX2) {
        float *u32 = (float *)malloc((size_t)32u * (h_lat * 2u) * (w_lat * 2u) * sizeof(float));
        if (!u32) { free(chw); return Q4_IMG_ERR_OOM; }
        int brc = q4_img_flux2_bn_unpatchify(chw, vae_file->vae_bn_mean, vae_file->vae_bn_var,
                                             1e-4f, h_lat, w_lat, u32);
        free(chw);
        if (brc != Q4_IMG_OK) { free(u32); return brc; }
        work_chw = u32;
        work_c   = 32u;
        work_h   = h_lat * 2u;
        work_w   = w_lat * 2u;
        flux2_unpatched = true;
    }

    uint32_t sf = (out_w >= work_w && (out_w % work_w) == 0u &&
                   out_h >= work_h && (out_h % work_h) == 0u &&
                   (out_w / work_w) == (out_h / work_h))
                ? (out_w / work_w) : 8u;
    const uint32_t dec_h = work_h * sf;
    const uint32_t dec_w = work_w * sf;
    float *rgb_f32 = (float *)malloc((size_t)3u * dec_h * dec_w * sizeof(float));
    if (!rgb_f32) {
        free(work_chw);
        return Q4_IMG_ERR_OOM;
    }

    q4_img_vae_tile_params_t tp;
    tp.tile_px      = 256u;
    tp.overlap_px   = 32u;
    tp.scale_factor = sf;

    builtin_vae_ctx_t vc;
    memset(&vc, 0, sizeof(vc));
    vc.vae_file    = vae_file;
    vc.rpc         = rpc;
    vc.is_flux2_bn = flux2_unpatched;
    vc.groups      = (work_c >= 32u && (work_c % 32u) == 0u) ? 32u
                   : ((work_c % 8u) == 0u ? 8u : ((work_c % 4u) == 0u ? 4u : 1u));

    q4_img_vae_tile_fn tile_cb = builtin_vae_tile_decode;
    if (sf == 8u && work_c == 16u && wan_vae_file_has_full_decoder(vae_file)) {
        int lrc = wan_decoder_load(vae_file, &vc.wan_dec);
        if (lrc != Q4_IMG_OK) {
            free(work_chw);
            free(rgb_f32);
            return lrc;
        }
        tile_cb = wan_vae_tile_decode_cb;
    }

    int rc = q4_img_vae_decode_tiled(work_chw, work_c, work_h, work_w, &tp,
                                     tile_cb, &vc, rgb_f32);
    wan_decoder_free(vc.wan_dec);
    free(work_chw);
    if (rc != Q4_IMG_OK) {
        free(rgb_f32);
        return rc;
    }

    const size_t dsp = (size_t)dec_h * (size_t)dec_w;
    for (uint32_t y = 0u; y < out_h; y++) {
        uint32_t sy = (dec_h == out_h) ? y : (uint32_t)(((uint64_t)y * dec_h) / out_h);
        if (sy >= dec_h) sy = dec_h - 1u;
        for (uint32_t x = 0u; x < out_w; x++) {
            uint32_t sx = (dec_w == out_w) ? x : (uint32_t)(((uint64_t)x * dec_w) / out_w);
            if (sx >= dec_w) sx = dec_w - 1u;
            const size_t si = (size_t)sy * dec_w + sx;
            uint8_t *dst = out_rgb_u8 + ((size_t)y * out_w + x) * 3u;
            for (uint32_t ch = 0u; ch < 3u; ch++) {
                float v = rgb_f32[(size_t)ch * dsp + si] * 255.0f;
                if (!(v == v) || v <= 0.0f) dst[ch] = 0u;
                else if (v >= 255.0f)       dst[ch] = 255u;
                else                        dst[ch] = (uint8_t)(v + 0.5f);
            }
        }
    }
    free(rgb_f32);
    return Q4_IMG_OK;
}

int q4_img_vae_decode_image(const q4_img_file_t *vae_file,
                            const float *latents_hwc,
                            uint32_t w_lat,
                            uint32_t h_lat,
                            uint32_t c_lat,
                            uint32_t out_w,
                            uint32_t out_h,
                            uint8_t *out_rgb_u8) {
    return q4_img_vae_decode_image_ex(vae_file, NULL, latents_hwc, w_lat, h_lat, c_lat,
                                      out_w, out_h, out_rgb_u8);
}

int q4_img_vae_encode_image(const q4_img_file_t *vae_file,
                            const uint8_t *rgb_u8,
                            uint32_t in_w,
                            uint32_t in_h,
                            uint32_t w_lat,
                            uint32_t h_lat,
                            uint32_t c_lat,
                            float *out_latents_hwc) {
    if (!rgb_u8 || !out_latents_hwc || in_w == 0u || in_h == 0u ||
        w_lat == 0u || h_lat == 0u || c_lat == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    /* Real 4-channel WanVAE Encoder whenever a full 194-tensor WanVAE container is provided */
    if (c_lat == 16u && q4_img_wan_vae_file_has_encoder(vae_file)) {
        const size_t sp_in  = (size_t)in_h * (size_t)in_w;
        const size_t sp_lat = (size_t)h_lat * (size_t)w_lat;
        uint8_t *rgba_u8 = (uint8_t *)malloc(sp_in * 4u);
        float   *lat_chw = (float   *)malloc(16u * sp_lat * sizeof(float));
        if (!rgba_u8 || !lat_chw) { free(rgba_u8); free(lat_chw); return Q4_IMG_ERR_OOM; }
        for (size_t i = 0u; i < sp_in; i++) {
            rgba_u8[i * 4u + 0u] = rgb_u8[i * 3u + 0u];
            rgba_u8[i * 4u + 1u] = rgb_u8[i * 3u + 1u];
            rgba_u8[i * 4u + 2u] = rgb_u8[i * 3u + 2u];
            rgba_u8[i * 4u + 3u] = 255u;
        }
        int rc = q4_img_vae_encode_rgba_u8(vae_file, NULL, rgba_u8, in_w, in_h,
                                           w_lat, h_lat, lat_chw, NULL);
        free(rgba_u8);
        if (rc == Q4_IMG_OK) {
            for (size_t pos = 0u; pos < sp_lat; pos++) {
                float *dst = out_latents_hwc + pos * 16u;
                for (uint32_t c = 0u; c < 16u; c++) dst[c] = lat_chw[(size_t)c * sp_lat + pos];
            }
        }
        free(lat_chw);
        return rc;
    }
    for (uint32_t ly = 0u; ly < h_lat; ly++) {
        uint32_t y0 = (uint32_t)(((uint64_t)ly * in_h) / h_lat);
        uint32_t y1 = (uint32_t)(((uint64_t)(ly + 1u) * in_h) / h_lat);
        if (y1 <= y0) y1 = y0 + 1u;
        if (y1 > in_h) y1 = in_h;
        for (uint32_t lx = 0u; lx < w_lat; lx++) {
            uint32_t x0 = (uint32_t)(((uint64_t)lx * in_w) / w_lat);
            uint32_t x1 = (uint32_t)(((uint64_t)(lx + 1u) * in_w) / w_lat);
            if (x1 <= x0) x1 = x0 + 1u;
            if (x1 > in_w) x1 = in_w;

            float avg[3] = { 0.0f, 0.0f, 0.0f };
            uint32_t cnt = 0u;
            for (uint32_t py = y0; py < y1; py++) {
                for (uint32_t px = x0; px < x1; px++) {
                    const uint8_t *p = rgb_u8 + ((size_t)py * in_w + px) * 3u;
                    avg[0] += ((float)p[0] / 127.5f) - 1.0f;
                    avg[1] += ((float)p[1] / 127.5f) - 1.0f;
                    avg[2] += ((float)p[2] / 127.5f) - 1.0f;
                    cnt++;
                }
            }
            if (cnt > 0u) {
                avg[0] /= (float)cnt;
                avg[1] /= (float)cnt;
                avg[2] /= (float)cnt;
            }
            float *dst = out_latents_hwc + ((size_t)ly * w_lat + lx) * c_lat;
            for (uint32_t c = 0u; c < c_lat; c++) {
                dst[c] = avg[c % 3u];
            }
        }
    }
    return Q4_IMG_OK;
}

/* =========================================================================
 * 6. Pure-C Minimal RFC 2083 PNG Encoder & Decoder (CRC32 + IPTC iTXt)
 * ========================================================================= */

static void put_be32(uint8_t out[4], uint32_t v) {
    out[0] = (uint8_t)((v >> 24u) & 0xFFu);
    out[1] = (uint8_t)((v >> 16u) & 0xFFu);
    out[2] = (uint8_t)((v >> 8u) & 0xFFu);
    out[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t get_be32(const uint8_t in[4]) {
    return ((uint32_t)in[0] << 24u) | ((uint32_t)in[1] << 16u) |
           ((uint32_t)in[2] << 8u) | (uint32_t)in[3];
}

static int write_png_chunk(FILE *fp, const char type[4], const uint8_t *data, uint32_t len) {
    uint8_t hdr[8];
    put_be32(hdr, len);
    memcpy(hdr + 4u, type, 4u);
    if (fwrite(hdr, 1u, 8u, fp) != 8u) return Q4_IMG_ERR_IO;
    if (len > 0u && fwrite(data, 1u, len, fp) != len) return Q4_IMG_ERR_IO;

    uint32_t crc = q4_img_crc32(0u, (const uint8_t *)type, 4u);
    if (len > 0u) crc = q4_img_crc32(crc, data, len);
    uint8_t crc_b[4];
    put_be32(crc_b, crc);
    if (fwrite(crc_b, 1u, 4u, fp) != 4u) return Q4_IMG_ERR_IO;
    return Q4_IMG_OK;
}

static uint32_t adler32_update(uint32_t adler, const uint8_t *buf, size_t len) {
    uint32_t s1 = adler & 0xFFFFu;
    uint32_t s2 = (adler >> 16u) & 0xFFFFu;
    for (size_t i = 0u; i < len; i++) {
        s1 = (s1 + (uint32_t)buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16u) | s1;
}

static uint8_t png_paeth_pred(uint8_t a, uint8_t b, uint8_t c) {
    const int p  = (int)a + (int)b - (int)c;
    const int pa = abs(p - (int)a);
    const int pb = abs(p - (int)b);
    const int pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

/* Pure-C11 RFC 1951 Fixed-Huffman LZ77 Hash-Chain DEFLATE Encoder (#110, zero -lz) */
typedef struct png_bw {
    uint8_t *dst;
    size_t   cap;
    size_t   pos;
    uint32_t bitbuf;
    uint32_t bitcnt;
    bool     overflow;
} png_bw_t;

static inline void png_bw_put_bits(png_bw_t *bw, uint32_t val, uint32_t nbits) {
    bw->bitbuf |= (val << bw->bitcnt);
    bw->bitcnt += nbits;
    while (bw->bitcnt >= 8u) {
        if (bw->pos >= bw->cap) {
            bw->overflow = true;
            bw->bitcnt   = 0u;
            bw->bitbuf   = 0u;
            return;
        }
        bw->dst[bw->pos++] = (uint8_t)(bw->bitbuf & 0xFFu);
        bw->bitbuf >>= 8u;
        bw->bitcnt  -= 8u;
    }
}

static inline void png_bw_put_huff(png_bw_t *bw, uint32_t code_msb, uint32_t nbits) {
    uint32_t rev = 0u;
    for (uint32_t i = 0u; i < nbits; i++) {
        rev = (rev << 1u) | ((code_msb >> i) & 1u);
    }
    png_bw_put_bits(bw, rev, nbits);
}

static inline void png_bw_put_lit(png_bw_t *bw, uint32_t sym) {
    if (sym <= 143u)      png_bw_put_huff(bw, 48u + sym, 8u);
    else if (sym <= 255u) png_bw_put_huff(bw, 400u + (sym - 144u), 9u);
    else if (sym <= 279u) png_bw_put_huff(bw, sym - 256u, 7u);
    else                  png_bw_put_huff(bw, 192u + (sym - 280u), 8u);
}

static inline uint32_t png_lz_hash3(const uint8_t *p) {
    return ((((uint32_t)p[0] << 10u) ^ ((uint32_t)p[1] << 5u) ^ (uint32_t)p[2]) * 2654435761u) >> 17u;
}

static bool png_deflate_fixed_lz77(const uint8_t *src, size_t len,
                                   uint8_t *dst, size_t cap, size_t *out_len) {
    static const uint16_t k_len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t k_len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t k_dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t k_dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };

    const uint32_t k_hash_sz = 32768u;
    const uint32_t k_win_sz  = 32768u;
    const uint32_t k_win_msk = k_win_sz - 1u;
    int32_t *head = (int32_t *)malloc((size_t)k_hash_sz * sizeof(int32_t));
    int32_t *prev = (int32_t *)malloc((size_t)k_win_sz  * sizeof(int32_t));
    if (!head || !prev) { free(head); free(prev); return false; }
    for (uint32_t i = 0u; i < k_hash_sz; i++) head[i] = -1;
    for (uint32_t i = 0u; i < k_win_sz;  i++) prev[i] = -1;

    png_bw_t bw = { dst, cap, 0u, 0u, 0u, false };
    png_bw_put_bits(&bw, 1u, 1u); /* BFINAL = 1 */
    png_bw_put_bits(&bw, 1u, 2u); /* BTYPE  = 01 (fixed Huffman) */

    size_t pos = 0u;
    while (pos < len && !bw.overflow) {
        uint32_t best_len  = 0u;
        uint32_t best_dist = 0u;

        if (pos + 3u <= len) {
            const uint32_t h = png_lz_hash3(src + pos) & (k_hash_sz - 1u);
            int32_t cand = head[h];
            prev[pos & k_win_msk] = cand;
            head[h] = (int32_t)pos;

            const size_t max_match = (len - pos < 258u) ? (len - pos) : 258u;
            uint32_t chain_lim = 32u;
            while (cand >= 0 && chain_lim-- > 0u) {
                const size_t cpos = (size_t)cand;
                if (pos <= cpos || (pos - cpos) > k_win_sz) break;
                if (best_len < (uint32_t)max_match &&
                    src[cpos + best_len] == src[pos + best_len] &&
                    src[cpos] == src[pos] && src[cpos + 1u] == src[pos + 1u] &&
                    src[cpos + 2u] == src[pos + 2u]) {
                    uint32_t ml = 3u;
                    while (ml < (uint32_t)max_match && src[cpos + ml] == src[pos + ml]) {
                        ml++;
                    }
                    if (ml > best_len) {
                        best_len  = ml;
                        best_dist = (uint32_t)(pos - cpos);
                        if (best_len >= 64u || best_len >= (uint32_t)max_match) break;
                    }
                }
                int32_t next_c = prev[cpos & k_win_msk];
                if (next_c >= cand) break;
                cand = next_c;
            }
        }

        if (best_len >= 3u) {
            uint32_t li = 28u;
            if (best_len < 258u) {
                li = 0u;
                while (li < 28u && k_len_base[li + 1u] <= best_len) li++;
            }
            png_bw_put_lit(&bw, 257u + li);
            if (k_len_extra[li] > 0u) {
                png_bw_put_bits(&bw, best_len - (uint32_t)k_len_base[li], k_len_extra[li]);
            }

            uint32_t di = 0u;
            while (di < 29u && k_dist_base[di + 1u] <= best_dist) di++;
            png_bw_put_huff(&bw, di, 5u);
            if (k_dist_extra[di] > 0u) {
                png_bw_put_bits(&bw, best_dist - (uint32_t)k_dist_base[di], k_dist_extra[di]);
            }

            /* Insert skipped positions into hash chains for richer subsequent matches */
            for (uint32_t step = 1u; step < best_len; step++) {
                const size_t ip = pos + step;
                if (ip + 3u <= len) {
                    const uint32_t ih = png_lz_hash3(src + ip) & (k_hash_sz - 1u);
                    prev[ip & k_win_msk] = head[ih];
                    head[ih] = (int32_t)ip;
                }
            }
            pos += best_len;
        } else {
            png_bw_put_lit(&bw, (uint32_t)src[pos]);
            pos++;
        }
    }

    if (!bw.overflow) {
        png_bw_put_lit(&bw, 256u); /* End-of-block */
        if (bw.bitcnt > 0u) {
            if (bw.pos >= bw.cap) bw.overflow = true;
            else bw.dst[bw.pos++] = (uint8_t)(bw.bitbuf & 0xFFu);
        }
    }
    free(head);
    free(prev);
    if (bw.overflow) return false;
    *out_len = bw.pos;
    return true;
}

typedef struct png_filter_job {
    const uint8_t *px_u8;
    uint8_t       *raw;
    uint32_t       height;
    size_t         bpp;
    size_t         stride;
    size_t         row_bytes;
    _Atomic int    err;
} png_filter_job_t;

static void png_filter_worker(void *arg, uint32_t tid, uint32_t nt) {
    png_filter_job_t *j = (png_filter_job_t *)arg;
    if (!j || !j->px_u8 || !j->raw || j->stride == 0u) return;
    const uint32_t y0 = (uint32_t)(((uint64_t)j->height * tid) / nt);
    const uint32_t y1 = (uint32_t)(((uint64_t)j->height * (tid + 1u)) / nt);
    if (y0 >= y1) return;
    const size_t bpp       = j->bpp;
    const size_t stride    = j->stride;
    const size_t row_bytes = j->row_bytes;
    uint8_t *cand = (uint8_t *)malloc(stride * 3u);
    if (!cand) {
        atomic_store_explicit(&j->err, Q4_IMG_ERR_OOM, memory_order_relaxed);
        return;
    }
    uint8_t *c_sub   = cand;
    uint8_t *c_up    = cand + stride;
    uint8_t *c_paeth = cand + 2u * stride;

    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *cur  = j->px_u8 + (size_t)y * stride;
        const uint8_t *prev = (y > 0u) ? (j->px_u8 + (size_t)(y - 1u) * stride) : NULL;
        uint8_t *dst        = j->raw + (size_t)y * row_bytes;

        uint64_t score_none = 0ULL, score_sub = 0ULL, score_up = UINT64_MAX, score_paeth = 0ULL;
        for (size_t i = 0u; i < stride; i++) {
            const uint8_t x = cur[i];
            const uint8_t a = (i >= bpp) ? cur[i - bpp] : 0u;
            const uint8_t b = prev ? prev[i] : 0u;
            const uint8_t c = (prev && i >= bpp) ? prev[i - bpp] : 0u;

            const int8_t vn = (int8_t)x;
            score_none += (uint64_t)(vn < 0 ? -(int)vn : (int)vn);

            const uint8_t fs = (uint8_t)(x - a);
            c_sub[i] = fs;
            const int8_t vs = (int8_t)fs;
            score_sub += (uint64_t)(vs < 0 ? -(int)vs : (int)vs);

            const uint8_t fp = (uint8_t)(x - png_paeth_pred(a, b, c));
            c_paeth[i] = fp;
            const int8_t vp = (int8_t)fp;
            score_paeth += (uint64_t)(vp < 0 ? -(int)vp : (int)vp);
        }
        if (prev) {
            score_up = 0ULL;
            for (size_t i = 0u; i < stride; i++) {
                const uint8_t fu = (uint8_t)(cur[i] - prev[i]);
                c_up[i] = fu;
                const int8_t vu = (int8_t)fu;
                score_up += (uint64_t)(vu < 0 ? -(int)vu : (int)vu);
            }
        }

        uint8_t best_flt = 0u;
        uint64_t best_sc = score_none;
        const uint8_t *best_src = cur;
        if (score_sub < best_sc)   { best_sc = score_sub;   best_flt = 1u; best_src = c_sub; }
        if (score_up < best_sc)    { best_sc = score_up;    best_flt = 2u; best_src = c_up; }
        if (score_paeth < best_sc) { best_flt = 4u; best_src = c_paeth; }
        dst[0] = best_flt;
        memcpy(dst + 1u, best_src, stride);
    }
    free(cand);
}

static int write_png_common(const char *path,
                            const uint8_t *px_u8,
                            uint32_t width,
                            uint32_t height,
                            uint32_t channels,
                            const char *model_label_opt) {
    if (!path || !path[0] || !px_u8 || width == 0u || height == 0u ||
        width > 16384u || height > 16384u || (channels != 3u && channels != 4u)) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t bpp       = (size_t)channels;
    const size_t stride    = (size_t)width * bpp;
    const size_t row_bytes = 1u + stride;
    const size_t raw_bytes = row_bytes * (size_t)height;
    uint8_t *raw = (uint8_t *)malloc(raw_bytes);
    if (!raw) {
        return Q4_IMG_ERR_OOM;
    }

    /* Row-parallel bit-exact adaptive PNG filtering (None / Sub / Up / Paeth) */
    png_filter_job_t fjob = { px_u8, raw, height, bpp, stride, row_bytes, 0 };
    atomic_init(&fjob.err, Q4_IMG_OK);
    q4_img_parallel_run((height >= 64u) ? 8u : 1u, png_filter_worker, &fjob);
    const int ferr = atomic_load_explicit(&fjob.err, memory_order_relaxed);
    if (ferr != Q4_IMG_OK) {
        free(raw);
        return ferr;
    }

    /* Pack RFC 1950 zlib stream with pure-C11 fixed-Huffman LZ77 DEFLATE
     * and automatic fallback to stored blocks if incompressible. */
    const size_t max_blk    = 65535u;
    const size_t n_blks     = (raw_bytes + max_blk - 1u) / max_blk;
    const size_t stored_len = raw_bytes + n_blks * 5u;
    const size_t z_cap      = 2u + stored_len + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(z_cap);
    if (!zbuf) {
        free(raw);
        return Q4_IMG_ERR_OOM;
    }

    size_t zpos     = 0u;
    size_t comp_len = 0u;
    if (png_deflate_fixed_lz77(raw, raw_bytes, zbuf + 2u, stored_len, &comp_len) &&
        comp_len < stored_len) {
        zbuf[0] = 0x78u; /* CMF: DEFLATE, 32K window */
        zbuf[1] = 0x9Cu; /* FLG: default compression, FCHECK passes (0x789C % 31 == 0) */
        zpos    = 2u + comp_len;
    } else {
        zbuf[zpos++] = 0x78u;
        zbuf[zpos++] = 0x01u;
        size_t off = 0u;
        while (off < raw_bytes) {
            size_t take = raw_bytes - off;
            if (take > max_blk) take = max_blk;
            const bool is_final = (off + take >= raw_bytes);
            uint16_t len16  = (uint16_t)take;
            uint16_t nlen16 = (uint16_t)(~len16);
            zbuf[zpos++] = is_final ? 0x01u : 0x00u; /* BFINAL | BTYPE=00 (stored) */
            zbuf[zpos++] = (uint8_t)(len16 & 0xFFu);
            zbuf[zpos++] = (uint8_t)((len16 >> 8u) & 0xFFu);
            zbuf[zpos++] = (uint8_t)(nlen16 & 0xFFu);
            zbuf[zpos++] = (uint8_t)((nlen16 >> 8u) & 0xFFu);
            memcpy(zbuf + zpos, raw + off, take);
            zpos += take;
            off  += take;
        }
    }

    const uint32_t adler = adler32_update(1u, raw, raw_bytes);
    put_be32(zbuf + zpos, adler);
    zpos += 4u;
    free(raw);

    char tmp_path[640];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path, (long)getpid());
    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        free(zbuf);
        return Q4_IMG_ERR_IO;
    }

    static const uint8_t k_png_sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    int rc = (fwrite(k_png_sig, 1u, 8u, fp) == 8u) ? Q4_IMG_OK : Q4_IMG_ERR_IO;

    if (rc == Q4_IMG_OK) {
        uint8_t ihdr[13];
        put_be32(ihdr + 0u, width);
        put_be32(ihdr + 4u, height);
        ihdr[8]  = 8u;                           /* bit depth */
        ihdr[9]  = (channels == 4u) ? 6u : 2u;   /* color type: 6=RGBA, 2=RGB */
        ihdr[10] = 0u;                           /* compression */
        ihdr[11] = 0u;                           /* filter */
        ihdr[12] = 0u;                           /* interlace */
        rc = write_png_chunk(fp, "IHDR", ihdr, 13u);
    }

    /* Optional IPTC trainedAlgorithmicMedia XMP iTXt chunk */
    if (rc == Q4_IMG_OK && model_label_opt && model_label_opt[0]) {
        char safe_lbl[96];
        size_t j = 0u;
        for (size_t i = 0u; model_label_opt[i] && j + 1u < sizeof(safe_lbl); i++) {
            char c = model_label_opt[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ' ') {
                safe_lbl[j++] = c;
            }
        }
        safe_lbl[j] = '\0';
        char xmp[768];
        int xn = snprintf(
            xmp, sizeof(xmp),
            "<?xpacket begin=\"\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>"
            "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">"
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
            "<rdf:Description rdf:about=\"\" "
            "xmlns:iptcExt=\"http://iptc.org/std/Iptc4xmpExt/2008-02-29/\" "
            "xmlns:xmp=\"http://ns.adobe.com/xap/1.0/\" "
            "iptcExt:DigitalSourceType=\"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia\" "
            "xmp:CreatorTool=\"Harmony (%s)\"/>"
            "</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>",
            safe_lbl[0] ? safe_lbl : "Harmony-Image");
        if (xn > 0 && (size_t)xn < sizeof(xmp)) {
            static const char k_kw[] = "XML:com.adobe.xmp";
            const size_t kw_len = sizeof(k_kw) - 1u;
            const size_t itxt_len = kw_len + 5u + (size_t)xn;
            uint8_t *itxt = (uint8_t *)malloc(itxt_len);
            if (itxt) {
                memcpy(itxt, k_kw, kw_len);
                itxt[kw_len + 0u] = 0u;
                itxt[kw_len + 1u] = 0u;
                itxt[kw_len + 2u] = 0u;
                itxt[kw_len + 3u] = 0u;
                itxt[kw_len + 4u] = 0u;
                memcpy(itxt + kw_len + 5u, xmp, (size_t)xn);
                rc = write_png_chunk(fp, "iTXt", itxt, (uint32_t)itxt_len);
                free(itxt);
            }
        }
    }

    if (rc == Q4_IMG_OK) {
        rc = write_png_chunk(fp, "IDAT", zbuf, (uint32_t)zpos);
    }
    if (rc == Q4_IMG_OK) {
        rc = write_png_chunk(fp, "IEND", NULL, 0u);
    }

    if (rc == Q4_IMG_OK) {
        if (fflush(fp) != 0 || fsync(fileno(fp)) != 0) rc = Q4_IMG_ERR_IO;
    }
    if (fclose(fp) != 0 && rc == Q4_IMG_OK) rc = Q4_IMG_ERR_IO;
    free(zbuf);

    if (rc == Q4_IMG_OK) {
        if (rename(tmp_path, path) != 0) {
            (void)unlink(tmp_path);
            return Q4_IMG_ERR_IO;
        }
    } else {
        (void)unlink(tmp_path);
    }
    return rc;
}

int q4_img_write_png_rgb(const char *path,
                         const uint8_t *rgb_u8,
                         uint32_t width,
                         uint32_t height,
                         const char *model_label_opt) {
    return write_png_common(path, rgb_u8, width, height, 3u, model_label_opt);
}

int q4_img_write_png_rgba(const char *path,
                          const uint8_t *rgba_u8,
                          uint32_t width,
                          uint32_t height,
                          const char *model_label_opt) {
    return write_png_common(path, rgba_u8, width, height, 4u, model_label_opt);
}

/* =========================================================================
 * Minimal Zero-Dependency RFC 1950 / RFC 1951 DEFLATE Inflate + PNG Unfilter
 *   Supports stored (btype=0), fixed Huffman (btype=1), dynamic Huffman (btype=2)
 *   and all 5 PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth).
 * ========================================================================= */

typedef struct png_br {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    uint32_t       bitcnt;
} png_br_t;

static bool png_br_read(png_br_t *br, uint32_t nbits, uint32_t *out) {
    if (nbits == 0u) { *out = 0u; return true; }
    while (br->bitcnt < nbits && br->pos < br->len) {
        br->bitbuf |= ((uint32_t)br->src[br->pos++]) << br->bitcnt;
        br->bitcnt += 8u;
    }
    if (br->bitcnt < nbits) return false;
    *out = br->bitbuf & ((1u << nbits) - 1u);
    br->bitbuf >>= nbits;
    br->bitcnt -= nbits;
    return true;
}

static void png_br_align_byte(png_br_t *br) {
    const uint32_t drop = br->bitcnt & 7u;
    br->bitbuf >>= drop;
    br->bitcnt -= drop;
    /* Rewind whole buffered bytes back into stream so stored blocks read contiguously */
    const size_t whole = (size_t)(br->bitcnt / 8u);
    br->pos    -= whole;
    br->bitbuf  = 0u;
    br->bitcnt  = 0u;
}

typedef struct png_huff {
    uint16_t count[16];
    uint16_t sym[288];
} png_huff_t;

static bool png_huff_build(png_huff_t *h, const uint8_t *lens, uint32_t n_syms) {
    memset(h->count, 0, sizeof(h->count));
    for (uint32_t i = 0u; i < n_syms; i++) {
        if (lens[i] > 15u) return false;
        h->count[lens[i]]++;
    }
    h->count[0] = 0u;
    int32_t left = 1;
    for (int len = 1; len <= 15; len++) {
        left = (left << 1) - (int32_t)h->count[len];
        if (left < 0) return false;
    }
    uint16_t offs[16];
    offs[1] = 0u;
    for (int len = 1; len < 15; len++) {
        offs[len + 1] = (uint16_t)(offs[len] + h->count[len]);
    }
    for (uint32_t s = 0u; s < n_syms; s++) {
        if (lens[s] > 0u) {
            h->sym[offs[lens[s]]++] = (uint16_t)s;
        }
    }
    return true;
}

static bool png_huff_decode(png_br_t *br, const png_huff_t *h, uint32_t *out_sym) {
    int32_t code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        uint32_t b = 0u;
        if (!png_br_read(br, 1u, &b)) return false;
        code |= (int32_t)b;
        const int32_t cnt = (int32_t)h->count[len];
        if (code - cnt < first) {
            *out_sym = (uint32_t)h->sym[index + (code - first)];
            return true;
        }
        index += cnt;
        first += cnt;
        first <<= 1;
        code  <<= 1;
    }
    return false;
}

static int png_zlib_inflate_exact(const uint8_t *zdata, size_t zlen,
                                  uint8_t *out, size_t need_raw) {
    if (!zdata || !out || zlen < 6u) return Q4_IMG_ERR_FORMAT;
    /* Validate RFC 1950 zlib header: CM=8, CINFO<=7, FCHECK%31==0, FDICT=0 */
    const uint8_t cmf = zdata[0], flg = zdata[1];
    if ((cmf & 0x0Fu) != 8u || (cmf >> 4u) > 7u ||
        ((((uint32_t)cmf << 8u) | (uint32_t)flg) % 31u) != 0u ||
        (flg & 0x20u) != 0u) {
        return Q4_IMG_ERR_FORMAT;
    }

    static const uint16_t k_len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t k_len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t k_dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
    };
    static const uint8_t k_dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const uint8_t k_cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    png_br_t br = { zdata, zlen - 4u, 2u, 0u, 0u };
    size_t rp = 0u;
    uint32_t bfinal = 0u;

    while (!bfinal) {
        uint32_t btype = 0u;
        if (!png_br_read(&br, 1u, &bfinal) || !png_br_read(&br, 2u, &btype)) {
            return Q4_IMG_ERR_FORMAT;
        }
        if (btype == 0u) {
            /* Stored uncompressed block */
            png_br_align_byte(&br);
            if (br.pos + 4u > br.len) return Q4_IMG_ERR_FORMAT;
            const uint16_t len16  = (uint16_t)br.src[br.pos] | ((uint16_t)br.src[br.pos + 1u] << 8u);
            const uint16_t nlen16 = (uint16_t)br.src[br.pos + 2u] | ((uint16_t)br.src[br.pos + 3u] << 8u);
            br.pos += 4u;
            if ((uint16_t)(len16 ^ 0xFFFFu) != nlen16 ||
                br.pos + len16 > br.len || rp + len16 > need_raw) {
                return Q4_IMG_ERR_FORMAT;
            }
            memcpy(out + rp, br.src + br.pos, len16);
            br.pos += len16;
            rp     += len16;
        } else if (btype == 1u || btype == 2u) {
            png_huff_t lit_h, dist_h;
            if (btype == 1u) {
                uint8_t ll[288], dl[32];
                for (int i = 0;   i < 144; i++) ll[i] = 8u;
                for (int i = 144; i < 256; i++) ll[i] = 9u;
                for (int i = 256; i < 280; i++) ll[i] = 7u;
                for (int i = 280; i < 288; i++) ll[i] = 8u;
                for (int i = 0;   i < 32;  i++) dl[i] = 5u;
                if (!png_huff_build(&lit_h, ll, 288u) || !png_huff_build(&dist_h, dl, 32u)) {
                    return Q4_IMG_ERR_FORMAT;
                }
            } else {
                uint32_t hlit = 0u, hdist = 0u, hclen = 0u;
                if (!png_br_read(&br, 5u, &hlit) || !png_br_read(&br, 5u, &hdist) ||
                    !png_br_read(&br, 4u, &hclen)) {
                    return Q4_IMG_ERR_FORMAT;
                }
                hlit  += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u || hclen > 19u) return Q4_IMG_ERR_FORMAT;

                uint8_t clen[19];
                memset(clen, 0, sizeof(clen));
                for (uint32_t i = 0u; i < hclen; i++) {
                    uint32_t v = 0u;
                    if (!png_br_read(&br, 3u, &v)) return Q4_IMG_ERR_FORMAT;
                    clen[k_cl_order[i]] = (uint8_t)v;
                }
                png_huff_t cl_h;
                if (!png_huff_build(&cl_h, clen, 19u)) return Q4_IMG_ERR_FORMAT;

                uint8_t all_l[320];
                const uint32_t total_l = hlit + hdist;
                uint32_t idx = 0u;
                while (idx < total_l) {
                    uint32_t sym = 0u;
                    if (!png_huff_decode(&br, &cl_h, &sym)) return Q4_IMG_ERR_FORMAT;
                    if (sym < 16u) {
                        all_l[idx++] = (uint8_t)sym;
                    } else {
                        uint32_t rep = 0u, extra = 0u;
                        uint8_t  val = 0u;
                        if (sym == 16u) {
                            if (idx == 0u || !png_br_read(&br, 2u, &extra)) return Q4_IMG_ERR_FORMAT;
                            val = all_l[idx - 1u];
                            rep = 3u + extra;
                        } else if (sym == 17u) {
                            if (!png_br_read(&br, 3u, &extra)) return Q4_IMG_ERR_FORMAT;
                            rep = 3u + extra;
                        } else if (sym == 18u) {
                            if (!png_br_read(&br, 7u, &extra)) return Q4_IMG_ERR_FORMAT;
                            rep = 11u + extra;
                        } else {
                            return Q4_IMG_ERR_FORMAT;
                        }
                        if (idx + rep > total_l) return Q4_IMG_ERR_FORMAT;
                        while (rep--) all_l[idx++] = val;
                    }
                }
                if (all_l[256] == 0u ||
                    !png_huff_build(&lit_h, all_l, hlit) ||
                    !png_huff_build(&dist_h, all_l + hlit, hdist)) {
                    return Q4_IMG_ERR_FORMAT;
                }
            }

            for (;;) {
                uint32_t sym = 0u;
                if (!png_huff_decode(&br, &lit_h, &sym)) return Q4_IMG_ERR_FORMAT;
                if (sym < 256u) {
                    if (rp >= need_raw) return Q4_IMG_ERR_FORMAT;
                    out[rp++] = (uint8_t)sym;
                } else if (sym == 256u) {
                    break;
                } else if (sym <= 285u) {
                    const uint32_t li = sym - 257u;
                    uint32_t lex = 0u;
                    if (!png_br_read(&br, k_len_extra[li], &lex)) return Q4_IMG_ERR_FORMAT;
                    const uint32_t copy_len = (uint32_t)k_len_base[li] + lex;

                    uint32_t dsym = 0u, dex = 0u;
                    if (!png_huff_decode(&br, &dist_h, &dsym) || dsym >= 30u ||
                        !png_br_read(&br, k_dist_extra[dsym], &dex)) {
                        return Q4_IMG_ERR_FORMAT;
                    }
                    const uint32_t dist = (uint32_t)k_dist_base[dsym] + dex;
                    if (dist == 0u || (size_t)dist > rp || rp + copy_len > need_raw) {
                        return Q4_IMG_ERR_FORMAT;
                    }
                    for (uint32_t k = 0u; k < copy_len; k++) {
                        out[rp + k] = out[rp - dist + k];
                    }
                    rp += copy_len;
                } else {
                    return Q4_IMG_ERR_FORMAT;
                }
            }
        } else {
            return Q4_IMG_ERR_FORMAT;
        }
    }

    if (rp != need_raw) return Q4_IMG_ERR_FORMAT;
    png_br_align_byte(&br);
    if (br.pos + 4u > zlen) return Q4_IMG_ERR_FORMAT;
    const uint32_t want_adler = get_be32(zdata + br.pos);
    const uint32_t calc_adler = adler32_update(1u, out, need_raw);
    if (want_adler != calc_adler) return Q4_IMG_ERR_FORMAT;
    return Q4_IMG_OK;
}

#define Q4_IMG_PNG_MAX_PIXELS 64000000ULL

static bool png_unfilter_pass(uint8_t *pass_raw, uint32_t ph, size_t bpp_bytes, size_t rb) {
    const size_t row_bytes = 1u + rb;
    for (uint32_t y = 0u; y < ph; y++) {
        uint8_t *srow = pass_raw + (size_t)y * row_bytes;
        const uint8_t flt = srow[0];
        uint8_t *cur  = srow + 1u;
        const uint8_t *prev = (y > 0u) ? (pass_raw + (size_t)(y - 1u) * row_bytes + 1u) : NULL;
        if (flt == 0u) {
            /* None */
        } else if (flt == 1u) {
            for (size_t i = bpp_bytes; i < rb; i++) {
                cur[i] = (uint8_t)(cur[i] + cur[i - bpp_bytes]);
            }
        } else if (flt == 2u) {
            if (prev) {
                for (size_t i = 0u; i < rb; i++) cur[i] = (uint8_t)(cur[i] + prev[i]);
            }
        } else if (flt == 3u) {
            for (size_t i = 0u; i < rb; i++) {
                const uint32_t a = (i >= bpp_bytes) ? cur[i - bpp_bytes] : 0u;
                const uint32_t b = prev ? prev[i] : 0u;
                cur[i] = (uint8_t)(cur[i] + ((a + b) >> 1u));
            }
        } else if (flt == 4u) {
            for (size_t i = 0u; i < rb; i++) {
                const uint8_t a = (i >= bpp_bytes) ? cur[i - bpp_bytes] : 0u;
                const uint8_t b = prev ? prev[i] : 0u;
                const uint8_t c = (prev && i >= bpp_bytes) ? prev[i - bpp_bytes] : 0u;
                cur[i] = (uint8_t)(cur[i] + png_paeth_pred(a, b, c));
            }
        } else {
            return false;
        }
    }
    return true;
}

static void png_put_pixel_rgba(uint8_t dst_rgba[4],
                               const uint8_t *row,
                               uint32_t px,
                               uint8_t ctype,
                               uint8_t bit_depth,
                               const uint8_t pal[256][3],
                               const uint8_t pal_a[256],
                               uint32_t pal_n,
                               bool has_trns,
                               uint16_t trns_gray,
                               const uint16_t trns_rgb[3]) {
    uint8_t r = 0u, g = 0u, b = 0u, a = 255u;
    if (bit_depth == 8u) {
        if (ctype == 0u) {
            r = g = b = row[px];
            if (has_trns && (uint16_t)r == trns_gray) a = 0u;
        } else if (ctype == 2u) {
            r = row[3u * px + 0u];
            g = row[3u * px + 1u];
            b = row[3u * px + 2u];
            if (has_trns && (uint16_t)r == trns_rgb[0] &&
                (uint16_t)g == trns_rgb[1] && (uint16_t)b == trns_rgb[2]) {
                a = 0u;
            }
        } else if (ctype == 3u) {
            const uint8_t idx = row[px];
            if (idx < pal_n) {
                r = pal[idx][0]; g = pal[idx][1]; b = pal[idx][2];
                a = pal_a[idx];
            } else {
                a = 0u;
            }
        } else if (ctype == 4u) {
            r = g = b = row[2u * px + 0u];
            a = row[2u * px + 1u];
        } else if (ctype == 6u) {
            r = row[4u * px + 0u];
            g = row[4u * px + 1u];
            b = row[4u * px + 2u];
            a = row[4u * px + 3u];
        }
    } else if (bit_depth == 16u) {
        if (ctype == 0u) {
            const uint16_t g16 = ((uint16_t)row[2u * px] << 8u) | row[2u * px + 1u];
            r = g = b = (uint8_t)(g16 >> 8u);
            if (has_trns && g16 == trns_gray) a = 0u;
        } else if (ctype == 2u) {
            const uint16_t r16 = ((uint16_t)row[6u * px + 0u] << 8u) | row[6u * px + 1u];
            const uint16_t g16 = ((uint16_t)row[6u * px + 2u] << 8u) | row[6u * px + 3u];
            const uint16_t b16 = ((uint16_t)row[6u * px + 4u] << 8u) | row[6u * px + 5u];
            r = (uint8_t)(r16 >> 8u);
            g = (uint8_t)(g16 >> 8u);
            b = (uint8_t)(b16 >> 8u);
            if (has_trns && r16 == trns_rgb[0] && g16 == trns_rgb[1] && b16 == trns_rgb[2]) {
                a = 0u;
            }
        } else if (ctype == 4u) {
            r = g = b = row[4u * px + 0u];
            a = row[4u * px + 2u];
        } else if (ctype == 6u) {
            r = row[8u * px + 0u];
            g = row[8u * px + 2u];
            b = row[8u * px + 4u];
            a = row[8u * px + 6u];
        }
    } else {
        /* 1 / 2 / 4-bit grayscale or palette-indexed */
        const uint32_t ppb   = 8u / (uint32_t)bit_depth;
        const uint32_t shift = (ppb - 1u - (px % ppb)) * (uint32_t)bit_depth;
        const uint32_t mask  = (1u << (uint32_t)bit_depth) - 1u;
        const uint32_t val   = ((uint32_t)row[px / ppb] >> shift) & mask;
        if (ctype == 3u) {
            if (val < pal_n) {
                r = pal[val][0]; g = pal[val][1]; b = pal[val][2];
                a = pal_a[val];
            } else {
                a = 0u;
            }
        } else {
            r = g = b = (uint8_t)((val * 255u) / mask);
            if (has_trns && (uint16_t)val == trns_gray) a = 0u;
        }
    }
    dst_rgba[0] = r;
    dst_rgba[1] = g;
    dst_rgba[2] = b;
    dst_rgba[3] = a;
}

int q4_img_read_png_rgba(const char *path,
                         uint8_t **out_rgba_u8,
                         uint32_t *out_w,
                         uint32_t *out_h,
                         bool *out_has_alpha) {
    if (out_rgba_u8)   *out_rgba_u8   = NULL;
    if (out_w)         *out_w         = 0u;
    if (out_h)         *out_h         = 0u;
    if (out_has_alpha) *out_has_alpha = false;
    if (!path || !path[0] || !out_rgba_u8 || !out_w || !out_h) return Q4_IMG_ERR_ARG;

    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    long fsz = ftell(fp);
    if (fsz < 33L || fsz > 128L * 1024L * 1024L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }

    uint8_t *file_buf = (uint8_t *)malloc((size_t)fsz);
    if (!file_buf) { fclose(fp); return Q4_IMG_ERR_OOM; }
    if (fread(file_buf, 1u, (size_t)fsz, fp) != (size_t)fsz) {
        free(file_buf);
        fclose(fp);
        return Q4_IMG_ERR_IO;
    }
    fclose(fp);

    static const uint8_t k_png_sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    if (memcmp(file_buf, k_png_sig, 8u) != 0) {
        free(file_buf);
        return Q4_IMG_ERR_FORMAT;
    }

    uint32_t width = 0u, height = 0u, pal_n = 0u;
    uint8_t  bit_depth = 0u, color_type = 0u, interlace = 0u;
    bool     has_ihdr = false, has_iend = false, has_trns = false;
    uint8_t  pal[256][3];
    uint8_t  pal_a[256];
    uint16_t trns_gray = 0u;
    uint16_t trns_rgb[3] = { 0u, 0u, 0u };
    memset(pal, 0, sizeof(pal));
    memset(pal_a, 255, sizeof(pal_a));

    uint8_t *idat_cat = NULL;
    size_t   idat_len = 0u, idat_cap = 0u;

    size_t pos = 8u;
    while (pos + 12u <= (size_t)fsz) {
        uint32_t clen = get_be32(file_buf + pos);
        const uint8_t *ctype = file_buf + pos + 4u;
        if ((uint64_t)pos + 12ULL + (uint64_t)clen > (uint64_t)fsz) {
            free(idat_cat); free(file_buf);
            return Q4_IMG_ERR_FORMAT;
        }
        const uint8_t *cdata = file_buf + pos + 8u;
        uint32_t stored_crc  = get_be32(cdata + clen);
        uint32_t calc_crc    = q4_img_crc32(0u, ctype, 4u + (size_t)clen);
        if (stored_crc != calc_crc) {
            free(idat_cat); free(file_buf);
            return Q4_IMG_ERR_FORMAT;
        }
        if (memcmp(ctype, "IHDR", 4u) == 0) {
            if (clen != 13u) { free(idat_cat); free(file_buf); return Q4_IMG_ERR_FORMAT; }
            width      = get_be32(cdata + 0u);
            height     = get_be32(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            interlace  = cdata[12];
            if (cdata[10] != 0u || cdata[11] != 0u || interlace > 1u ||
                width == 0u || height == 0u || width > 16384u || height > 16384u ||
                (uint64_t)width * (uint64_t)height > Q4_IMG_PNG_MAX_PIXELS) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            if (bit_depth != 1u && bit_depth != 2u && bit_depth != 4u &&
                bit_depth != 8u && bit_depth != 16u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            if (color_type != 0u && color_type != 2u && color_type != 3u &&
                color_type != 4u && color_type != 6u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            if (bit_depth < 8u && color_type != 0u && color_type != 3u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            if (bit_depth == 16u && color_type == 3u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            has_ihdr = true;
        } else if (memcmp(ctype, "PLTE", 4u) == 0) {
            if (clen < 3u || (clen % 3u) != 0u || clen > 768u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            pal_n = clen / 3u;
            for (uint32_t i = 0u; i < pal_n; i++) {
                pal[i][0] = cdata[3u * i + 0u];
                pal[i][1] = cdata[3u * i + 1u];
                pal[i][2] = cdata[3u * i + 2u];
            }
        } else if (memcmp(ctype, "tRNS", 4u) == 0 && has_ihdr) {
            if (color_type == 3u) {
                const uint32_t n = (clen <= 256u) ? clen : 256u;
                for (uint32_t i = 0u; i < n; i++) pal_a[i] = cdata[i];
                if (n > 0u) has_trns = true;
            } else if (color_type == 0u && clen == 2u) {
                trns_gray = ((uint16_t)cdata[0] << 8u) | (uint16_t)cdata[1];
                has_trns  = true;
            } else if (color_type == 2u && clen == 6u) {
                trns_rgb[0] = ((uint16_t)cdata[0] << 8u) | (uint16_t)cdata[1];
                trns_rgb[1] = ((uint16_t)cdata[2] << 8u) | (uint16_t)cdata[3];
                trns_rgb[2] = ((uint16_t)cdata[4] << 8u) | (uint16_t)cdata[5];
                has_trns    = true;
            }
        } else if (memcmp(ctype, "IDAT", 4u) == 0 && clen > 0u) {
            if ((uint64_t)idat_len + (uint64_t)clen > 128ULL * 1024ULL * 1024ULL) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            if (idat_len + clen > idat_cap) {
                size_t ncap = (idat_cap == 0u) ? (clen + 64u) : (idat_cap * 2u + clen);
                uint8_t *nb = (uint8_t *)realloc(idat_cat, ncap);
                if (!nb) { free(idat_cat); free(file_buf); return Q4_IMG_ERR_OOM; }
                idat_cat = nb;
                idat_cap = ncap;
            }
            memcpy(idat_cat + idat_len, cdata, clen);
            idat_len += clen;
        } else if (memcmp(ctype, "IEND", 4u) == 0) {
            has_iend = true;
            break;
        }
        pos += 12u + (size_t)clen;
    }
    free(file_buf);

    if (!has_ihdr || !has_iend || !idat_cat || idat_len < 6u ||
        (color_type == 3u && pal_n == 0u) ||
        (uint64_t)width * (uint64_t)height > Q4_IMG_PNG_MAX_PIXELS) {
        free(idat_cat);
        return Q4_IMG_ERR_FORMAT;
    }

    const uint32_t ch = (color_type == 6u) ? 4u : (color_type == 2u) ? 3u :
                        (color_type == 4u) ? 2u : 1u;
    const uint32_t bpp_bits  = ch * (uint32_t)bit_depth;
    const size_t   bpp_bytes = (size_t)((bpp_bits + 7u) / 8u);

    static const uint32_t a7_x0[7] = { 0u, 4u, 0u, 2u, 0u, 1u, 0u };
    static const uint32_t a7_y0[7] = { 0u, 0u, 4u, 0u, 2u, 0u, 1u };
    static const uint32_t a7_dx[7] = { 8u, 8u, 4u, 4u, 2u, 2u, 1u };
    static const uint32_t a7_dy[7] = { 8u, 8u, 8u, 4u, 4u, 2u, 2u };

    uint64_t need_raw_u64 = 0ULL;
    if (interlace == 0u) {
        const uint64_t rb = ((uint64_t)width * (uint64_t)bpp_bits + 7ULL) / 8ULL;
        need_raw_u64 = (uint64_t)height * (1ULL + rb);
    } else {
        for (int p = 0; p < 7; p++) {
            const uint32_t pw = (width  > a7_x0[p]) ? ((width  - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            const uint32_t ph = (height > a7_y0[p]) ? ((height - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (pw > 0u && ph > 0u) {
                const uint64_t rb = ((uint64_t)pw * (uint64_t)bpp_bits + 7ULL) / 8ULL;
                need_raw_u64 += (uint64_t)ph * (1ULL + rb);
            }
        }
    }
    const uint64_t max_raw_cap = Q4_IMG_PNG_MAX_PIXELS * 8ULL + 4ULL * 1024ULL * 1024ULL;
    if (need_raw_u64 == 0ULL || need_raw_u64 > max_raw_cap || need_raw_u64 > (uint64_t)SIZE_MAX) {
        free(idat_cat);
        return Q4_IMG_ERR_FORMAT;
    }
    const size_t need_raw = (size_t)need_raw_u64;
    uint8_t *raw = (uint8_t *)malloc(need_raw);
    if (!raw) { free(idat_cat); return Q4_IMG_ERR_OOM; }

    int zrc = png_zlib_inflate_exact(idat_cat, idat_len, raw, need_raw);
    free(idat_cat);
    if (zrc != Q4_IMG_OK) {
        free(raw);
        return zrc;
    }

    uint8_t *rgba = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
    if (!rgba) { free(raw); return Q4_IMG_ERR_OOM; }

    if (interlace == 0u) {
        const size_t rb = (size_t)(((uint64_t)width * (uint64_t)bpp_bits + 7ULL) / 8ULL);
        const size_t row_bytes = 1u + rb;
        if (!png_unfilter_pass(raw, height, bpp_bytes, rb)) {
            free(raw); free(rgba);
            return Q4_IMG_ERR_FORMAT;
        }
        for (uint32_t y = 0u; y < height; y++) {
            const uint8_t *src = raw + (size_t)y * row_bytes + 1u;
            uint8_t       *dst = rgba + (size_t)y * (size_t)width * 4u;
            if (bit_depth == 8u && color_type == 6u) {
                memcpy(dst, src, (size_t)width * 4u);
            } else {
                for (uint32_t x = 0u; x < width; x++) {
                    png_put_pixel_rgba(dst + (size_t)x * 4u, src, x, color_type, bit_depth,
                                       pal, pal_a, pal_n, has_trns, trns_gray, trns_rgb);
                }
            }
        }
    } else {
        size_t off = 0u;
        for (int p = 0; p < 7; p++) {
            const uint32_t pw = (width  > a7_x0[p]) ? ((width  - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            const uint32_t ph = (height > a7_y0[p]) ? ((height - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (pw == 0u || ph == 0u) continue;
            const size_t rb = (size_t)(((uint64_t)pw * (uint64_t)bpp_bits + 7ULL) / 8ULL);
            const size_t row_bytes = 1u + rb;
            const size_t pass_bytes = (size_t)ph * row_bytes;
            if (off + pass_bytes > need_raw ||
                !png_unfilter_pass(raw + off, ph, bpp_bytes, rb)) {
                free(raw); free(rgba);
                return Q4_IMG_ERR_FORMAT;
            }
            for (uint32_t y = 0u; y < ph; y++) {
                const uint8_t *src = raw + off + (size_t)y * row_bytes + 1u;
                const uint32_t dy  = a7_y0[p] + y * a7_dy[p];
                for (uint32_t x = 0u; x < pw; x++) {
                    const uint32_t dx = a7_x0[p] + x * a7_dx[p];
                    png_put_pixel_rgba(rgba + ((size_t)dy * (size_t)width + dx) * 4u,
                                       src, x, color_type, bit_depth,
                                       pal, pal_a, pal_n, has_trns, trns_gray, trns_rgb);
                }
            }
            off += pass_bytes;
        }
    }
    free(raw);
    *out_rgba_u8 = rgba;
    *out_w       = width;
    *out_h       = height;
    if (out_has_alpha) *out_has_alpha = (color_type == 6u || color_type == 4u || has_trns);
    return Q4_IMG_OK;
}

int q4_img_read_png_rgb(const char *path,
                        uint8_t **out_rgb_u8,
                        uint32_t *out_w,
                        uint32_t *out_h) {
    if (out_rgb_u8) *out_rgb_u8 = NULL;
    if (out_w) *out_w = 0u;
    if (out_h) *out_h = 0u;
    if (!path || !path[0] || !out_rgb_u8 || !out_w || !out_h) return Q4_IMG_ERR_ARG;

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    int rc = q4_img_read_png_rgba(path, &rgba, &w, &h, NULL);
    if (rc != Q4_IMG_OK) return rc;

    /* Alpha-composite RGBA over white (#110) so transparent cutouts don't turn solid black */
    const size_t npix = (size_t)w * (size_t)h;
    uint8_t *rgb = (uint8_t *)malloc(npix * 3u);
    if (!rgb) { free(rgba); return Q4_IMG_ERR_OOM; }
    for (size_t i = 0u; i < npix; i++) {
        const uint32_t r = rgba[i * 4u + 0u];
        const uint32_t g = rgba[i * 4u + 1u];
        const uint32_t b = rgba[i * 4u + 2u];
        const uint32_t a = rgba[i * 4u + 3u];
        if (a == 255u) {
            rgb[i * 3u + 0u] = (uint8_t)r;
            rgb[i * 3u + 1u] = (uint8_t)g;
            rgb[i * 3u + 2u] = (uint8_t)b;
        } else {
            const uint32_t inv_a = 255u - a;
            rgb[i * 3u + 0u] = (uint8_t)((r * a + 255u * inv_a + 127u) / 255u);
            rgb[i * 3u + 1u] = (uint8_t)((g * a + 255u * inv_a + 127u) / 255u);
            rgb[i * 3u + 2u] = (uint8_t)((b * a + 255u * inv_a + 127u) / 255u);
        }
    }
    free(rgba);
    *out_rgb_u8 = rgb;
    *out_w      = w;
    *out_h      = h;
    return Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
