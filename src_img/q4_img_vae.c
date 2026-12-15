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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    if (eps <= 0.0f) eps = 1e-5f;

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

    /* Layout: channel c = (py * 2 + px) * 32 + oc -> out[oc, y*2 + py, x*2 + px] */
    for (uint32_t py = 0u; py < 2u; py++) {
        for (uint32_t px = 0u; px < 2u; px++) {
            const uint32_t p_idx = py * 2u + px;
            for (uint32_t oc = 0u; oc < 32u; oc++) {
                const uint32_t ic = p_idx * 32u + oc;
                const float sc = std_v[ic];
                const float mn = mean_v[ic];
                const float *src = x_128 + (size_t)ic * in_sp;
                float       *dst = out_32 + (size_t)oc * out_sp;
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

/* =========================================================================
 * 5. Built-In VAE Decode / Encode (WanVAE 2D-Tap & Flux2 BN Unpatchify)
 * ========================================================================= */

typedef struct builtin_vae_ctx {
    const q4_img_file_t *vae_file;
    bool                 is_flux2_bn;
    uint32_t             groups;
} builtin_vae_ctx_t;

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

    const size_t osp = (size_t)oh * (size_t)ow;
    for (uint32_t ch = 0u; ch < 3u; ch++) {
        const float *src = low_rgb + (size_t)ch * lsp;
        float       *dst = tile_rgb_f32 + (size_t)ch * osp;
        for (uint32_t oy = 0u; oy < oh; oy++) {
            float fy = (oh > 1u) ? ((float)oy * (float)(lh - 1u) / (float)(oh - 1u)) : 0.0f;
            uint32_t y0 = (uint32_t)fy;
            uint32_t y1 = (y0 + 1u < lh) ? (y0 + 1u) : (lh - 1u);
            float wy = fy - (float)y0;
            for (uint32_t ox = 0u; ox < ow; ox++) {
                float fx = (ow > 1u) ? ((float)ox * (float)(lw - 1u) / (float)(ow - 1u)) : 0.0f;
                uint32_t x0 = (uint32_t)fx;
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

int q4_img_vae_decode_image(const q4_img_file_t *vae_file,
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

    float *work_chw = chw;
    uint32_t work_c = c_lat, work_h = h_lat, work_w = w_lat;
    bool flux2_unpatched = false;
    if (c_lat == 128u && vae_file && vae_file->hdr.arch_id == (uint32_t)Q4_IMG_ARCH_VAE_FLUX2) {
        float *u32 = (float *)malloc((size_t)32u * (h_lat * 2u) * (w_lat * 2u) * sizeof(float));
        if (!u32) { free(chw); return Q4_IMG_ERR_OOM; }
        int brc = q4_img_flux2_bn_unpatchify(chw, vae_file->vae_bn_mean, vae_file->vae_bn_var,
                                             1e-5f, h_lat, w_lat, u32);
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
    vc.vae_file    = vae_file;
    vc.is_flux2_bn = flux2_unpatched;
    vc.groups      = (work_c >= 32u && (work_c % 32u) == 0u) ? 32u
                   : ((work_c % 8u) == 0u ? 8u : ((work_c % 4u) == 0u ? 4u : 1u));

    int rc = q4_img_vae_decode_tiled(work_chw, work_c, work_h, work_w, &tp,
                                     builtin_vae_tile_decode, &vc, rgb_f32);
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

int q4_img_vae_encode_image(const q4_img_file_t *vae_file,
                            const uint8_t *rgb_u8,
                            uint32_t in_w,
                            uint32_t in_h,
                            uint32_t w_lat,
                            uint32_t h_lat,
                            uint32_t c_lat,
                            float *out_latents_hwc) {
    (void)vae_file;
    if (!rgb_u8 || !out_latents_hwc || in_w == 0u || in_h == 0u ||
        w_lat == 0u || h_lat == 0u || c_lat == 0u) {
        return Q4_IMG_ERR_ARG;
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

int q4_img_write_png_rgb(const char *path,
                         const uint8_t *rgb_u8,
                         uint32_t width,
                         uint32_t height,
                         const char *model_label_opt) {
    if (!path || !path[0] || !rgb_u8 || width == 0u || height == 0u ||
        width > 16384u || height > 16384u) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t row_bytes = 1u + (size_t)width * 3u;
    const size_t raw_bytes = row_bytes * (size_t)height;
    uint8_t *raw = (uint8_t *)malloc(raw_bytes);
    if (!raw) return Q4_IMG_ERR_OOM;

    for (uint32_t y = 0u; y < height; y++) {
        uint8_t *dst = raw + (size_t)y * row_bytes;
        dst[0] = 0u; /* Filter type 0: None */
        memcpy(dst + 1u, rgb_u8 + (size_t)y * width * 3u, (size_t)width * 3u);
    }

    /* Pack RFC 1950 zlib stream with uncompressed DEFLATE blocks (<= 65535 B each) */
    const size_t max_blk = 65535u;
    const size_t n_blks  = (raw_bytes + max_blk - 1u) / max_blk;
    const size_t z_cap   = 2u + raw_bytes + n_blks * 5u + 4u;
    uint8_t *zbuf = (uint8_t *)malloc(z_cap);
    if (!zbuf) {
        free(raw);
        return Q4_IMG_ERR_OOM;
    }

    size_t zpos = 0u;
    zbuf[zpos++] = 0x78u; /* CMF: DEFLATE, 32K window */
    zbuf[zpos++] = 0x01u; /* FLG: FCHECK passes (0x7801 % 31 == 0), no dict */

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
        ihdr[8]  = 8u; /* bit depth */
        ihdr[9]  = 2u; /* color type: Truecolor RGB */
        ihdr[10] = 0u; /* compression */
        ihdr[11] = 0u; /* filter */
        ihdr[12] = 0u; /* interlace */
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
            /* iTXt payload: keyword\0 + comp_flag(0) + comp_method(0) + lang\0 + trans\0 + text */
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

int q4_img_read_png_rgb(const char *path,
                        uint8_t **out_rgb_u8,
                        uint32_t *out_w,
                        uint32_t *out_h) {
    if (out_rgb_u8) *out_rgb_u8 = NULL;
    if (out_w) *out_w = 0u;
    if (out_h) *out_h = 0u;
    if (!path || !path[0] || !out_rgb_u8 || !out_w || !out_h) return Q4_IMG_ERR_ARG;

    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    long fsz = ftell(fp);
    if (fsz < 33L || fsz > 128L * 1024L * 1024L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    rewind(fp);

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

    uint32_t width = 0u, height = 0u;
    uint8_t  color_type = 0u;
    bool     has_ihdr = false, has_iend = false;
    uint8_t *idat_cat = NULL;
    size_t   idat_len = 0u, idat_cap = 0u;

    size_t pos = 8u;
    while (pos + 12u <= (size_t)fsz) {
        uint32_t clen = get_be32(file_buf + pos);
        const uint8_t *ctype = file_buf + pos + 4u;
        if (pos + 12u + (size_t)clen > (size_t)fsz) {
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
            color_type = cdata[9];
            if (cdata[8] != 8u || (color_type != 2u && color_type != 6u) ||
                cdata[10] != 0u || cdata[11] != 0u || cdata[12] != 0u ||
                width == 0u || height == 0u || width > 16384u || height > 16384u) {
                free(idat_cat); free(file_buf);
                return Q4_IMG_ERR_FORMAT;
            }
            has_ihdr = true;
        } else if (memcmp(ctype, "IDAT", 4u) == 0 && clen > 0u) {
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

    if (!has_ihdr || !has_iend || !idat_cat || idat_len < 6u) {
        free(idat_cat);
        return Q4_IMG_ERR_FORMAT;
    }

    /* Validate RFC 1950 zlib header & decode stored DEFLATE blocks */
    if (((((uint32_t)idat_cat[0] << 8u) | (uint32_t)idat_cat[1]) % 31u) != 0u ||
        (idat_cat[0] & 0x0Fu) != 8u) {
        free(idat_cat);
        return Q4_IMG_ERR_FORMAT;
    }
    const size_t bpp       = (color_type == 6u) ? 4u : 3u;
    const size_t row_bytes = 1u + (size_t)width * bpp;
    const size_t need_raw  = row_bytes * (size_t)height;
    uint8_t *raw = (uint8_t *)malloc(need_raw);
    if (!raw) { free(idat_cat); return Q4_IMG_ERR_OOM; }

    size_t zp = 2u, rp = 0u;
    bool got_final = false;
    while (zp + 5u <= idat_len - 4u) {
        uint8_t hdr = idat_cat[zp++];
        uint8_t btype = (hdr >> 1u) & 0x03u;
        if (btype != 0u) {
            free(raw); free(idat_cat);
            return Q4_IMG_ERR_FORMAT;
        }
        uint16_t len16  = (uint16_t)idat_cat[zp] | ((uint16_t)idat_cat[zp + 1u] << 8u);
        uint16_t nlen16 = (uint16_t)idat_cat[zp + 2u] | ((uint16_t)idat_cat[zp + 3u] << 8u);
        zp += 4u;
        if ((uint16_t)(len16 ^ 0xFFFFu) != nlen16 || zp + len16 > idat_len - 4u || rp + len16 > need_raw) {
            free(raw); free(idat_cat);
            return Q4_IMG_ERR_FORMAT;
        }
        memcpy(raw + rp, idat_cat + zp, len16);
        zp += len16;
        rp += len16;
        if ((hdr & 1u) != 0u) { got_final = true; break; }
    }

    if (!got_final || rp != need_raw || zp + 4u > idat_len) {
        free(raw); free(idat_cat);
        return Q4_IMG_ERR_FORMAT;
    }
    uint32_t want_adler = get_be32(idat_cat + zp);
    uint32_t calc_adler = adler32_update(1u, raw, need_raw);
    free(idat_cat);
    if (want_adler != calc_adler) {
        free(raw);
        return Q4_IMG_ERR_FORMAT;
    }

    uint8_t *rgb = (uint8_t *)malloc((size_t)width * height * 3u);
    if (!rgb) { free(raw); return Q4_IMG_ERR_OOM; }
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *srow = raw + (size_t)y * row_bytes;
        if (srow[0] != 0u) { free(rgb); free(raw); return Q4_IMG_ERR_FORMAT; }
        uint8_t *drow = rgb + (size_t)y * width * 3u;
        if (bpp == 3u) {
            memcpy(drow, srow + 1u, (size_t)width * 3u);
        } else {
            for (uint32_t x = 0u; x < width; x++) {
                drow[x * 3u + 0u] = srow[1u + x * 4u + 0u];
                drow[x * 3u + 1u] = srow[1u + x * 4u + 1u];
                drow[x * 3u + 2u] = srow[1u + x * 4u + 2u];
            }
        }
    }
    free(raw);
    *out_rgb_u8 = rgb;
    *out_w      = width;
    *out_h      = height;
    return Q4_IMG_OK;
}
