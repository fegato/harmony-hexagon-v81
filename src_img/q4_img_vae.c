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
            if (q4_img_fastrpc_gemm(rpc, &gp, &pc) != Q4_IMG_OK) {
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

    float *tmp_in  = (float *)malloc((size_t)ci * sp * sizeof(float));
    float *tmp_mid = (float *)malloc((size_t)co * sp * sizeof(float));
    float *tmp_n2  = (float *)malloc((size_t)co * sp * sizeof(float));
    float *sc_buf  = r->has_shortcut ? (float *)malloc((size_t)co * sp * sizeof(float)) : NULL;
    if (!tmp_in || !tmp_mid || !tmp_n2 || (r->has_shortcut && !sc_buf)) {
        free(tmp_in); free(tmp_mid); free(tmp_n2); free(sc_buf);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(x_in, r->norm1_g, tmp_in, ci, H, W);
    q4_img_silu_inplace(tmp_in, (size_t)ci * sp);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &r->conv1, tmp_in, NULL, tmp_mid, H, W, tm);
    free(tmp_in);
    if (rc != Q4_IMG_OK) { free(tmp_mid); free(tmp_n2); free(sc_buf); return rc; }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    wan_rmsnorm_chw(tmp_mid, r->norm2_g, tmp_n2, co, H, W);
    free(tmp_mid);
    q4_img_silu_inplace(tmp_n2, (size_t)co * sp);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    const float *res_ptr = x_in;
    if (r->has_shortcut) {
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
    rc = wan_decoder_run_tile_rgba(dec, rpc, latents_chw, h_lat, w_lat,
                                   divide_by_scaling_factor, clamp_neg1_pos1,
                                   out_rgba_f32, out_timing);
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

    float *tmp_in  = (float *)malloc((size_t)ci * sp * sizeof(float));
    float *tmp_mid = (float *)malloc((size_t)co * sp * sizeof(float));
    float *tmp_n2  = (float *)malloc((size_t)co * sp * sizeof(float));
    float *sc_buf  = r->has_shortcut ? (float *)malloc((size_t)co * sp * sizeof(float)) : NULL;
    if (!tmp_in || !tmp_mid || !tmp_n2 || (r->has_shortcut && !sc_buf)) {
        free(tmp_in); free(tmp_mid); free(tmp_n2); free(sc_buf);
        return Q4_IMG_ERR_OOM;
    }

    uint64_t t0 = tm ? q4_img_now_ns() : 0ULL;
    flux2_groupnorm32_chw(x_in, r->norm1_g, r->norm1_b, tmp_in, ci, H, W, true);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    int rc = wan_conv2d_run(rpc, &r->conv1, tmp_in, NULL, tmp_mid, H, W, tm);
    free(tmp_in);
    if (rc != Q4_IMG_OK) { free(tmp_mid); free(tmp_n2); free(sc_buf); return rc; }

    t0 = tm ? q4_img_now_ns() : 0ULL;
    flux2_groupnorm32_chw(tmp_mid, r->norm2_g, r->norm2_b, tmp_n2, co, H, W, true);
    free(tmp_mid);
    if (tm) tm->other_ms += (double)(q4_img_now_ns() - t0) * 1e-6;

    const float *res_ptr = x_in;
    if (r->has_shortcut) {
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
