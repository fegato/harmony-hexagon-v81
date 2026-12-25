/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_tokcache.c — Token-Selective Edge & Arabic-Typography-Protected
 *                     Residual Caching for Diffusion Transformers (Ming / FLUX.2)
 */

#define _GNU_SOURCE
#include "q4_img_tokcache.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* Match q4_img_runtime.h return codes cleanly without pulling heavy runtime headers */
#define TOKCACHE_OK       0
#define TOKCACHE_ERR_ARG (-1)
#define TOKCACHE_ERR_OOM (-6)

static bool tokcache_mul_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) return false;
    *out = a * b;
    return true;
}

void q4_img_tokcache_cfg_default(q4_img_tokcache_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled                 = false; /* Strictly OFF by default! */
    cfg->warmup_steps            = 4u;
    cfg->tail_steps              = 2u;
    cfg->max_consec_hits         = 1u;
    cfg->halo_radius             = 1u;
    cfg->edge_grad_thresh        = 0.12f;
    cfg->subpatch_var_thresh     = 0.08f;
    cfg->tok_rel_l1_thresh       = 0.08f;
    cfg->max_edge_ratio          = 0.65f;
    cfg->min_cache_ratio         = 0.15f;
    cfg->allow_ref_edit_with_roi = false;
}

int q4_img_tokcache_state_init(q4_img_tokcache_state_t *st,
                               uint32_t hp,
                               uint32_t wp,
                               uint32_t dim) {
    if (!st || hp == 0u || wp == 0u || dim == 0u) return TOKCACHE_ERR_ARG;
    size_t n_tok_sz = 0u, n_el = 0u, f_bytes = 0u;
    if (!tokcache_mul_sz((size_t)hp, (size_t)wp, &n_tok_sz) ||
        n_tok_sz > (size_t)UINT32_MAX ||
        !tokcache_mul_sz(n_tok_sz, (size_t)dim, &n_el) ||
        !tokcache_mul_sz(n_el, sizeof(float), &f_bytes)) {
        return TOKCACHE_ERR_ARG;
    }

    memset(st, 0, sizeof(*st));
    st->hp        = hp;
    st->wp        = wp;
    st->n_img_tok = (uint32_t)n_tok_sz;
    st->dim       = dim;

    st->prev_delta0    = (float    *)calloc(n_el, sizeof(float));
    st->cached_res1_29 = (float    *)calloc(n_el, sizeof(float));
    st->res1_29_deriv  = (float    *)calloc(n_el, sizeof(float));
    st->edge_mask      = (uint8_t  *)calloc(n_tok_sz, sizeof(uint8_t));
    st->tok_action     = (uint8_t  *)calloc(n_tok_sz, sizeof(uint8_t));
    st->active_indices = (uint32_t *)calloc(n_tok_sz, sizeof(uint32_t));
    st->reuse_indices  = (uint32_t *)calloc(n_tok_sz, sizeof(uint32_t));
    if (!st->prev_delta0 || !st->cached_res1_29 || !st->res1_29_deriv ||
        !st->edge_mask || !st->tok_action || !st->active_indices || !st->reuse_indices) {
        q4_img_tokcache_state_free(st);
        return TOKCACHE_ERR_OOM;
    }
    return TOKCACHE_OK;
}

void q4_img_tokcache_state_reset(q4_img_tokcache_state_t *st) {
    if (!st) return;
    st->last_full_step        = 0u;
    st->consec_hits           = 0u;
    st->hits_total            = 0u;
    st->tokens_reused_total   = 0ULL;
    st->tokens_computed_total = 0ULL;
    st->prev_valid            = false;
    st->has_deriv             = false;
    st->n_active              = 0u;
    st->n_reuse               = 0u;
    if (st->edge_mask && st->n_img_tok > 0u) {
        memset(st->edge_mask, 0, (size_t)st->n_img_tok);
    }
    if (st->tok_action && st->n_img_tok > 0u) {
        memset(st->tok_action, 0, (size_t)st->n_img_tok);
    }
}

void q4_img_tokcache_state_free(q4_img_tokcache_state_t *st) {
    if (!st) return;
    free(st->prev_delta0);
    free(st->cached_res1_29);
    free(st->res1_29_deriv);
    free(st->edge_mask);
    free(st->tok_action);
    free(st->active_indices);
    free(st->reuse_indices);
    memset(st, 0, sizeof(*st));
}

static void tokcache_dilate_halo(uint8_t *mask,
                                 uint32_t hp,
                                 uint32_t wp,
                                 uint32_t radius) {
    if (!mask || hp == 0u || wp == 0u || radius == 0u) return;
    if (radius > 2u) radius = 2u;
    const int r = (int)radius;
    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++) {
            const uint8_t m = mask[(size_t)py * wp + px];
            if ((m & (Q4_IMG_TOKCACHE_EDGE_CORE | Q4_IMG_TOKCACHE_EDGE_ROI)) == 0u) continue;
            const int y0 = ((int)py - r < 0) ? 0 : ((int)py - r);
            const int y1 = ((int)py + r >= (int)hp) ? ((int)hp - 1) : ((int)py + r);
            const int x0 = ((int)px - r < 0) ? 0 : ((int)px - r);
            const int x1 = ((int)px + r >= (int)wp) ? ((int)wp - 1) : ((int)px + r);
            for (int ny = y0; ny <= y1; ny++) {
                for (int nx = x0; nx <= x1; nx++) {
                    if (ny == (int)py && nx == (int)px) continue;
                    mask[(size_t)ny * wp + (size_t)nx] |= Q4_IMG_TOKCACHE_EDGE_HALO;
                }
            }
        }
    }
}

static void tokcache_count_mask(const uint8_t *mask,
                                uint32_t n_tok,
                                uint32_t *out_n_core,
                                uint32_t *out_n_halo) {
    uint32_t nc = 0u, nh = 0u;
    for (uint32_t i = 0u; i < n_tok; i++) {
        if ((mask[i] & (Q4_IMG_TOKCACHE_EDGE_CORE | Q4_IMG_TOKCACHE_EDGE_ROI)) != 0u) nc++;
        else if ((mask[i] & Q4_IMG_TOKCACHE_EDGE_HALO) != 0u) nh++;
    }
    if (out_n_core) *out_n_core = nc;
    if (out_n_halo) *out_n_halo = nh;
}

int q4_img_tokcache_build_edge_mask_latent(const float *latents_chw,
                                           uint32_t c_lat,
                                           uint32_t h_lat,
                                           uint32_t w_lat,
                                           const uint8_t *caller_roi_patch_mask,
                                           const q4_img_tokcache_cfg_t *cfg,
                                           bool or_into_existing,
                                           uint8_t *out_edge_mask,
                                           uint32_t *out_n_core,
                                           uint32_t *out_n_halo) {
    if (!latents_chw || !cfg || !out_edge_mask ||
        c_lat == 0u || h_lat == 0u || w_lat == 0u ||
        (h_lat & 1u) != 0u || (w_lat & 1u) != 0u) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t hp = h_lat >> 1u;
    const uint32_t wp = w_lat >> 1u;
    size_t n_tok_sz = 0u, sp_sz = 0u, mean_el = 0u, mean_bytes = 0u, tok_f_bytes = 0u;
    if (!tokcache_mul_sz((size_t)hp, (size_t)wp, &n_tok_sz) ||
        n_tok_sz == 0u || n_tok_sz > (size_t)UINT32_MAX ||
        !tokcache_mul_sz((size_t)h_lat, (size_t)w_lat, &sp_sz) ||
        !tokcache_mul_sz(n_tok_sz, (size_t)c_lat, &mean_el) ||
        !tokcache_mul_sz(mean_el, sizeof(float), &mean_bytes) ||
        !tokcache_mul_sz(n_tok_sz, sizeof(float), &tok_f_bytes)) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t n_tok = (uint32_t)n_tok_sz;
    if (!or_into_existing) {
        memset(out_edge_mask, 0, n_tok_sz);
    }

    float *patch_mean = (float *)calloc(mean_el, sizeof(float));
    float *patch_l1   = (float *)calloc(n_tok_sz, sizeof(float));
    float *patch_sub  = (float *)calloc(n_tok_sz, sizeof(float));
    if (!patch_mean || !patch_l1 || !patch_sub) {
        free(patch_mean);
        free(patch_l1);
        free(patch_sub);
        return TOKCACHE_ERR_OOM;
    }

    /* Pass 1: compute per-patch mean vector [C], L1 norm, and 2x2 sub-pixel contrast.
     * Intra-patch 2x2 contrast detects single-dot Arabic diacritics (nuqat/tashkeel)
     * and thin glyph strokes even when fully contained inside one 2x2 latent patch! */
    double global_l1_sum = 0.0;
    size_t tok_idx = 0u;
    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++, tok_idx++) {
            if (tok_idx >= n_tok_sz) break;
            const size_t p00 = (size_t)(py * 2u + 0u) * w_lat + (size_t)(px * 2u + 0u);
            const size_t p01 = p00 + 1u;
            const size_t p10 = p00 + w_lat;
            const size_t p11 = p10 + 1u;
            const size_t pm_base = tok_idx * (size_t)c_lat;
            double l1 = 0.0;
            double sub_dev = 0.0;
            bool nonfinite = false;
            for (uint32_t c = 0u; c < c_lat; c++) {
                const size_t pm_i = pm_base + (size_t)c;
                if (pm_i >= mean_el) break;
                const float *ch = latents_chw + (size_t)c * sp_sz;
                const float v00 = ch[p00];
                const float v01 = ch[p01];
                const float v10 = ch[p10];
                const float v11 = ch[p11];
                if (!isfinite(v00) || !isfinite(v01) || !isfinite(v10) || !isfinite(v11)) {
                    nonfinite = true;
                    patch_mean[pm_i] = 0.0f;
                    continue;
                }
                const float m = 0.25f * ((v00 + v01) + (v10 + v11));
                patch_mean[pm_i] = m;
                l1 += fabs((double)m);
                /* Max sub-pixel deviation from patch mean across the 4 sub-pixels */
                const double d00 = fabs((double)v00 - (double)m);
                const double d01 = fabs((double)v01 - (double)m);
                const double d10 = fabs((double)v10 - (double)m);
                const double d11 = fabs((double)v11 - (double)m);
                double dmax = (d00 > d01) ? d00 : d01;
                if (d10 > dmax) dmax = d10;
                if (d11 > dmax) dmax = d11;
                sub_dev += dmax;
            }
            patch_l1[tok_idx]  = (float)l1;
            patch_sub[tok_idx] = (float)sub_dev;
            global_l1_sum += l1;
            if (nonfinite) {
                /* Fail-closed: non-finite patch is always protected for exact compute */
                out_edge_mask[tok_idx] |= Q4_IMG_TOKCACHE_EDGE_CORE;
            }
        }
    }

    const double mean_l1 = (n_tok > 0u) ? (global_l1_sum / (double)n_tok) : 0.0;
    const double norm_floor = (mean_l1 > 1.0e-3) ? (0.25 * mean_l1) : 1.0e-3;
    const float g_thr = (isfinite(cfg->edge_grad_thresh) && cfg->edge_grad_thresh > 0.0f)
                      ? cfg->edge_grad_thresh : 0.12f;
    const float s_thr = (isfinite(cfg->subpatch_var_thresh) && cfg->subpatch_var_thresh > 0.0f)
                      ? cfg->subpatch_var_thresh : 0.08f;

    /* Pass 2: 8-neighbor spatial gradient + intra-patch sub-pixel contrast + caller ROI */
    static const int k_dy[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
    static const int k_dx[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
    tok_idx = 0u;
    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++, tok_idx++) {
            if (tok_idx >= n_tok_sz) break;
            if (caller_roi_patch_mask && caller_roi_patch_mask[tok_idx] != 0u) {
                out_edge_mask[tok_idx] |= Q4_IMG_TOKCACHE_EDGE_ROI;
            }
            const double denom = ((double)patch_l1[tok_idx] > norm_floor)
                               ? (double)patch_l1[tok_idx] : norm_floor;
            if ((double)patch_sub[tok_idx] >= (double)s_thr * denom) {
                out_edge_mask[tok_idx] |= Q4_IMG_TOKCACHE_EDGE_CORE;
                continue;
            }
            const size_t pm_base = tok_idx * (size_t)c_lat;
            double max_grad = 0.0;
            for (int k = 0; k < 8; k++) {
                const int ny = (int)py + k_dy[k];
                const int nx = (int)px + k_dx[k];
                if (ny < 0 || ny >= (int)hp || nx < 0 || nx >= (int)wp) continue;
                const size_t ntok = (size_t)ny * (size_t)wp + (size_t)nx;
                if (ntok >= n_tok_sz) continue;
                const size_t nm_base = ntok * (size_t)c_lat;
                double diff_l1 = 0.0;
                for (uint32_t c = 0u; c < c_lat; c++) {
                    const size_t pi = pm_base + (size_t)c;
                    const size_t ni = nm_base + (size_t)c;
                    if (pi >= mean_el || ni >= mean_el) break;
                    diff_l1 += fabs((double)patch_mean[pi] - (double)patch_mean[ni]);
                }
                const double nden = ((double)patch_l1[ntok] > denom)
                                  ? (double)patch_l1[ntok] : denom;
                const double rel = diff_l1 / nden;
                if (rel > max_grad) max_grad = rel;
            }
            if (max_grad >= (double)g_thr) {
                out_edge_mask[tok_idx] |= Q4_IMG_TOKCACHE_EDGE_CORE;
            }
        }
    }

    tokcache_dilate_halo(out_edge_mask, hp, wp, cfg->halo_radius);
    tokcache_count_mask(out_edge_mask, n_tok, out_n_core, out_n_halo);

    free(patch_mean);
    free(patch_l1);
    free(patch_sub);
    return TOKCACHE_OK;
}

int q4_img_tokcache_build_edge_mask_features(const float *feat_tok_d,
                                             uint32_t hp,
                                             uint32_t wp,
                                             uint32_t dim,
                                             const uint8_t *caller_roi_patch_mask,
                                             const q4_img_tokcache_cfg_t *cfg,
                                             bool or_into_existing,
                                             uint8_t *out_edge_mask,
                                             uint32_t *out_n_core,
                                             uint32_t *out_n_halo) {
    if (!feat_tok_d || !cfg || !out_edge_mask || hp == 0u || wp == 0u || dim == 0u) {
        return TOKCACHE_ERR_ARG;
    }
    size_t n_tok_sz = 0u, tok_f_bytes = 0u;
    if (!tokcache_mul_sz((size_t)hp, (size_t)wp, &n_tok_sz) ||
        n_tok_sz == 0u || n_tok_sz > (size_t)UINT32_MAX ||
        !tokcache_mul_sz(n_tok_sz, sizeof(float), &tok_f_bytes)) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t n_tok = (uint32_t)n_tok_sz;
    if (!or_into_existing) {
        memset(out_edge_mask, 0, n_tok_sz);
    }

    float *tok_l1 = (float *)calloc(n_tok_sz, sizeof(float));
    if (!tok_l1) return TOKCACHE_ERR_OOM;

    double global_l1_sum = 0.0;
    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *row = feat_tok_d + (size_t)t * dim;
        double l1 = 0.0;
        bool nonfinite = false;
        for (uint32_t d = 0u; d < dim; d++) {
            const float v = row[d];
            if (!isfinite(v)) { nonfinite = true; continue; }
            l1 += fabs((double)v);
        }
        tok_l1[t] = (float)l1;
        global_l1_sum += l1;
        if (nonfinite) out_edge_mask[t] |= Q4_IMG_TOKCACHE_EDGE_CORE;
    }

    const double mean_l1 = (n_tok > 0u) ? (global_l1_sum / (double)n_tok) : 0.0;
    const double norm_floor = (mean_l1 > 1.0e-3) ? (0.25 * mean_l1) : 1.0e-3;
    const float g_thr = (isfinite(cfg->edge_grad_thresh) && cfg->edge_grad_thresh > 0.0f)
                      ? cfg->edge_grad_thresh : 0.12f;

    static const int k_dy[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
    static const int k_dx[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++) {
            const uint32_t tok = py * wp + px;
            if (caller_roi_patch_mask && caller_roi_patch_mask[tok] != 0u) {
                out_edge_mask[tok] |= Q4_IMG_TOKCACHE_EDGE_ROI;
            }
            const float *row = feat_tok_d + (size_t)tok * dim;
            const double denom = ((double)tok_l1[tok] > norm_floor)
                               ? (double)tok_l1[tok] : norm_floor;
            double max_grad = 0.0;
            for (int k = 0; k < 8; k++) {
                const int ny = (int)py + k_dy[k];
                const int nx = (int)px + k_dx[k];
                if (ny < 0 || ny >= (int)hp || nx < 0 || nx >= (int)wp) continue;
                const uint32_t ntok = (uint32_t)ny * wp + (uint32_t)nx;
                const float *nrow = feat_tok_d + (size_t)ntok * dim;
                double diff_l1 = 0.0;
                for (uint32_t d = 0u; d < dim; d++) {
                    if (isfinite(row[d]) && isfinite(nrow[d])) {
                        diff_l1 += fabs((double)row[d] - (double)nrow[d]);
                    }
                }
                const double nden = ((double)tok_l1[ntok] > denom)
                                  ? (double)tok_l1[ntok] : denom;
                const double rel = diff_l1 / nden;
                if (rel > max_grad) max_grad = rel;
            }
            if (max_grad >= (double)g_thr) {
                out_edge_mask[tok] |= Q4_IMG_TOKCACHE_EDGE_CORE;
            }
        }
    }

    tokcache_dilate_halo(out_edge_mask, hp, wp, cfg->halo_radius);
    tokcache_count_mask(out_edge_mask, n_tok, out_n_core, out_n_halo);

    free(tok_l1);
    return TOKCACHE_OK;
}

static void tokcache_fill_all_compute(q4_img_tokcache_state_t *st,
                                      q4_img_tokcache_plan_t *plan,
                                      q4_img_tokcache_reason_t reason) {
    const uint32_t n = st->n_img_tok;
    for (uint32_t i = 0u; i < n; i++) {
        st->tok_action[i]     = (uint8_t)Q4_IMG_TOKCACHE_COMPUTE;
        st->active_indices[i] = i;
    }
    st->n_active = n;
    st->n_reuse  = 0u;
    if (plan) {
        plan->use_selective = false;
        plan->reason        = reason;
        plan->n_img_tok     = n;
        plan->n_active      = n;
        plan->n_reuse       = 0u;
        plan->cache_ratio   = 0.0f;
    }
}

int q4_img_tokcache_plan_step(q4_img_tokcache_state_t *st,
                              const q4_img_tokcache_cfg_t *cfg,
                              const float *u_pre0,
                              const float *u_post0,
                              const uint8_t *edge_mask,
                              uint32_t step_idx,
                              uint32_t total_steps,
                              bool has_ref_image,
                              q4_img_tokcache_plan_t *out_plan) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (!st || !cfg || !u_pre0 || !u_post0 ||
        st->n_img_tok == 0u || st->dim == 0u ||
        !st->prev_delta0 || !st->tok_action ||
        !st->active_indices || !st->reuse_indices) {
        if (out_plan) out_plan->reason = Q4_IMG_TOKCACHE_REASON_BAD_ARGS;
        return TOKCACHE_ERR_ARG;
    }

    const uint32_t n_tok = st->n_img_tok;
    const uint32_t D     = st->dim;
    const uint8_t *emask = edge_mask ? edge_mask : st->edge_mask;

    if (!cfg->enabled ||
        !isfinite(cfg->tok_rel_l1_thresh) || !(cfg->tok_rel_l1_thresh > 0.0f) ||
        !isfinite(cfg->max_edge_ratio) ||
        !isfinite(cfg->min_cache_ratio)) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_DISABLED);
        return TOKCACHE_OK;
    }
    if (has_ref_image && !cfg->allow_ref_edit_with_roi) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_REF_UNPROTECTED);
        return TOKCACHE_OK;
    }
    if (step_idx < cfg->warmup_steps) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_WARMUP);
        return TOKCACHE_OK;
    }
    if (total_steps <= cfg->tail_steps || step_idx + cfg->tail_steps >= total_steps) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_TAIL);
        return TOKCACHE_OK;
    }
    if (!st->prev_valid || step_idx <= st->last_full_step) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_NO_PREV_STATE);
        return TOKCACHE_OK;
    }
    if (st->consec_hits >= cfg->max_consec_hits) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_MAX_CONSEC);
        return TOKCACHE_OK;
    }

    uint32_t n_act = 0u, n_reu = 0u;
    uint32_t n_core = 0u, n_halo = 0u, n_roi = 0u, n_drift = 0u;
    double sum_reuse_rel = 0.0, max_reuse_rel = 0.0;

    for (uint32_t t = 0u; t < n_tok; t++) {
        const float *pre  = u_pre0  + (size_t)t * D;
        const float *post = u_post0 + (size_t)t * D;
        const float *prev = st->prev_delta0 + (size_t)t * D;
        const float *cres = st->cached_res1_29 + (size_t)t * D;
        const float *dres = st->res1_29_deriv + (size_t)t * D;

        double diff_l1 = 0.0;
        double ref_l1  = 0.0;
        for (uint32_t d = 0u; d < D; d++) {
            const float v_pre  = pre[d];
            const float v_post = post[d];
            const float v_prev = prev[d];
            if (!isfinite(v_pre) || !isfinite(v_post) || !isfinite(v_prev) ||
                !isfinite(cres[d]) || (st->has_deriv && !isfinite(dres[d]))) {
                tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_NONFINITE_INPUT);
                return TOKCACHE_OK;
            }
            const double cur_d = (double)v_post - (double)v_pre;
            diff_l1 += fabs(cur_d - (double)v_prev);
            ref_l1  += fabs((double)v_prev);
        }

        const uint8_t eb = emask ? emask[t] : 0u;
        if (eb != 0u) {
            if ((eb & Q4_IMG_TOKCACHE_EDGE_ROI) != 0u)       n_roi++;
            else if ((eb & Q4_IMG_TOKCACHE_EDGE_CORE) != 0u) n_core++;
            else                                             n_halo++;
            st->tok_action[t]          = (uint8_t)Q4_IMG_TOKCACHE_COMPUTE;
            st->active_indices[n_act++] = t;
            continue;
        }

        const double rel_l1 = diff_l1 / (ref_l1 + 1.0e-6);
        if (rel_l1 < (double)cfg->tok_rel_l1_thresh) {
            st->tok_action[t]         = (uint8_t)Q4_IMG_TOKCACHE_REUSE;
            st->reuse_indices[n_reu++] = t;
            sum_reuse_rel += rel_l1;
            if (rel_l1 > max_reuse_rel) max_reuse_rel = rel_l1;
        } else {
            n_drift++;
            st->tok_action[t]          = (uint8_t)Q4_IMG_TOKCACHE_COMPUTE;
            st->active_indices[n_act++] = t;
        }
    }

    const uint32_t n_edge_tot = n_core + n_halo + n_roi;
    const float edge_ratio    = (float)n_edge_tot / (float)n_tok;
    const float cache_ratio   = (float)n_reu / (float)n_tok;

    if (out_plan) {
        out_plan->n_img_tok         = n_tok;
        out_plan->n_edge_core       = n_core;
        out_plan->n_edge_halo       = n_halo;
        out_plan->n_roi_protected   = n_roi;
        out_plan->n_drift_protected = n_drift;
        out_plan->edge_ratio        = edge_ratio;
        out_plan->cache_ratio       = cache_ratio;
        out_plan->mean_reuse_rel_l1 = (n_reu > 0u) ? (float)(sum_reuse_rel / (double)n_reu) : 0.0f;
        out_plan->max_reuse_rel_l1  = (float)max_reuse_rel;
    }

    if (cfg->max_edge_ratio > 0.0f && edge_ratio > cfg->max_edge_ratio) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_EDGE_RATIO_HIGH);
        return TOKCACHE_OK;
    }
    if (n_reu == 0u || (cfg->min_cache_ratio > 0.0f && cache_ratio < cfg->min_cache_ratio)) {
        tokcache_fill_all_compute(st, out_plan, Q4_IMG_TOKCACHE_REASON_LOW_CACHE_RATIO);
        return TOKCACHE_OK;
    }

    st->n_active = n_act;
    st->n_reuse  = n_reu;
    if (out_plan) {
        out_plan->use_selective = true;
        out_plan->reason        = Q4_IMG_TOKCACHE_REASON_OK_SELECTIVE;
        out_plan->n_active      = n_act;
        out_plan->n_reuse       = n_reu;
    }
    return TOKCACHE_OK;
}

int q4_img_tokcache_gather_active(const q4_img_tokcache_state_t *st,
                                  const float *u_full,
                                  const float *cos_full,
                                  const float *sin_full,
                                  const uint8_t *mask_full,
                                  uint32_t n_img_pad,
                                  uint32_t n_cap_pad,
                                  uint32_t rope_half_dim,
                                  float *u_compact,
                                  float *cos_compact,
                                  float *sin_compact,
                                  uint8_t *mask_compact,
                                  uint32_t *out_n_active_img_pad,
                                  uint32_t *out_n_compact_tot) {
    if (!st || !u_full || !cos_full || !sin_full ||
        !u_compact || !cos_compact || !sin_compact ||
        !out_n_active_img_pad || !out_n_compact_tot ||
        st->n_img_tok == 0u || st->dim == 0u ||
        n_img_pad < st->n_img_tok || rope_half_dim == 0u) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t D         = st->dim;
    const uint32_t n_act     = st->n_active;
    const uint32_t n_act_pad = (n_act + 31u) & ~31u;
    const uint32_t n_tot     = n_act_pad + n_cap_pad;

    /* Gather active image tokens preserving exact 3D mRoPE (cos, sin) and valid mask */
    for (uint32_t ai = 0u; ai < n_act; ai++) {
        const uint32_t src_t = st->active_indices[ai];
        if (src_t >= st->n_img_tok) return TOKCACHE_ERR_ARG;
        memcpy(u_compact   + (size_t)ai * D,
               u_full      + (size_t)src_t * D,
               (size_t)D * sizeof(float));
        memcpy(cos_compact + (size_t)ai * rope_half_dim,
               cos_full    + (size_t)src_t * rope_half_dim,
               (size_t)rope_half_dim * sizeof(float));
        memcpy(sin_compact + (size_t)ai * rope_half_dim,
               sin_full    + (size_t)src_t * rope_half_dim,
               (size_t)rope_half_dim * sizeof(float));
        if (mask_compact) {
            mask_compact[ai] = mask_full ? mask_full[src_t] : 1u;
        }
    }

    /* Zero-fill mult-32 inner padding slots [n_act..n_act_pad-1] with mask=0 */
    if (n_act_pad > n_act) {
        const uint32_t pad = n_act_pad - n_act;
        memset(u_compact   + (size_t)n_act * D,             0, (size_t)pad * D * sizeof(float));
        memset(cos_compact + (size_t)n_act * rope_half_dim, 0, (size_t)pad * rope_half_dim * sizeof(float));
        memset(sin_compact + (size_t)n_act * rope_half_dim, 0, (size_t)pad * rope_half_dim * sizeof(float));
        if (mask_compact) {
            memset(mask_compact + n_act, 0, (size_t)pad);
        }
    }

    /* Append caption tokens verbatim at [n_act_pad .. n_act_pad + n_cap_pad - 1] */
    if (n_cap_pad > 0u) {
        memcpy(u_compact   + (size_t)n_act_pad * D,
               u_full      + (size_t)n_img_pad * D,
               (size_t)n_cap_pad * D * sizeof(float));
        memcpy(cos_compact + (size_t)n_act_pad * rope_half_dim,
               cos_full    + (size_t)n_img_pad * rope_half_dim,
               (size_t)n_cap_pad * rope_half_dim * sizeof(float));
        memcpy(sin_compact + (size_t)n_act_pad * rope_half_dim,
               sin_full    + (size_t)n_img_pad * rope_half_dim,
               (size_t)n_cap_pad * rope_half_dim * sizeof(float));
        if (mask_compact) {
            if (mask_full) {
                memcpy(mask_compact + n_act_pad, mask_full + n_img_pad, (size_t)n_cap_pad);
            } else {
                memset(mask_compact + n_act_pad, 1, (size_t)n_cap_pad);
            }
        }
    }

    *out_n_active_img_pad = n_act_pad;
    *out_n_compact_tot    = n_tot;
    return TOKCACHE_OK;
}

static void tokcache_apply_taylor_reuse_tokens(q4_img_tokcache_state_t *st,
                                               const float *u_post0,
                                               uint32_t step_idx,
                                               float *u_out) {
    const uint32_t D = st->dim;
    const float dt = (step_idx >= st->last_full_step)
                   ? (float)(step_idx - st->last_full_step) : 0.0f;
    const bool use_deriv = (st->has_deriv && dt > 0.0f);
    for (uint32_t ri = 0u; ri < st->n_reuse; ri++) {
        const uint32_t t = st->reuse_indices[ri];
        const float *post = u_post0 + (size_t)t * D;
        const float *cres = st->cached_res1_29 + (size_t)t * D;
        const float *dres = st->res1_29_deriv  + (size_t)t * D;
        float *dst = u_out + (size_t)t * D;
        if (use_deriv) {
            for (uint32_t d = 0u; d < D; d++) {
                float v = post[d] + cres[d] + dt * dres[d];
                dst[d] = isfinite(v) ? v : post[d];
            }
        } else {
            for (uint32_t d = 0u; d < D; d++) {
                float v = post[d] + cres[d];
                dst[d] = isfinite(v) ? v : post[d];
            }
        }
    }
}

int q4_img_tokcache_scatter_and_reuse(q4_img_tokcache_state_t *st,
                                      const float *u_post0,
                                      const float *u_compact_out,
                                      uint32_t step_idx,
                                      float *u_full_out) {
    if (!st || !u_post0 || (st->n_active > 0u && !u_compact_out) || !u_full_out ||
        st->n_img_tok == 0u || st->dim == 0u) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t D = st->dim;
    /* Scatter exact computed active tokens verbatim into their exact grid slots */
    for (uint32_t ai = 0u; ai < st->n_active; ai++) {
        const uint32_t t = st->active_indices[ai];
        if (t >= st->n_img_tok) return TOKCACHE_ERR_ARG;
        memcpy(u_full_out    + (size_t)t * D,
               u_compact_out + (size_t)ai * D,
               (size_t)D * sizeof(float));
    }
    /* Apply TaylorSeer-O1 ONLY to converged flat-background REUSE tokens */
    tokcache_apply_taylor_reuse_tokens(st, u_post0, step_idx, u_full_out);
    st->consec_hits++;
    st->hits_total++;
    st->tokens_computed_total += (uint64_t)st->n_active;
    st->tokens_reused_total   += (uint64_t)st->n_reuse;
    return TOKCACHE_OK;
}

int q4_img_tokcache_apply_protected_blend(q4_img_tokcache_state_t *st,
                                          const float *u_post0,
                                          const float *u_exact_full,
                                          uint32_t step_idx,
                                          float *u_out) {
    if (!st || !u_post0 || !u_exact_full || !u_out ||
        st->n_img_tok == 0u || st->dim == 0u) {
        return TOKCACHE_ERR_ARG;
    }
    const uint32_t D = st->dim;
    /* Preserve 100% of COMPUTE (Arabic glyph/edge/halo/drifting) tokens bit-exact! */
    for (uint32_t ai = 0u; ai < st->n_active; ai++) {
        const uint32_t t = st->active_indices[ai];
        if (t >= st->n_img_tok) return TOKCACHE_ERR_ARG;
        if (u_out != u_exact_full) {
            memcpy(u_out        + (size_t)t * D,
                   u_exact_full + (size_t)t * D,
                   (size_t)D * sizeof(float));
        }
    }
    /* Apply TaylorSeer-O1 ONLY to converged flat-background REUSE tokens */
    tokcache_apply_taylor_reuse_tokens(st, u_post0, step_idx, u_out);
    st->consec_hits++;
    st->hits_total++;
    st->tokens_computed_total += (uint64_t)st->n_active;
    st->tokens_reused_total   += (uint64_t)st->n_reuse;
    return TOKCACHE_OK;
}

int q4_img_tokcache_update_full(q4_img_tokcache_state_t *st,
                                const float *u_pre0,
                                const float *u_post0,
                                const float *u_final,
                                uint32_t step_idx) {
    if (!st || !u_pre0 || !u_post0 || !u_final ||
        st->n_img_tok == 0u || st->dim == 0u ||
        !st->prev_delta0 || !st->cached_res1_29 || !st->res1_29_deriv) {
        return TOKCACHE_ERR_ARG;
    }
    const size_t n_el = (size_t)st->n_img_tok * (size_t)st->dim;
    const bool can_deriv = (st->prev_valid && step_idx > st->last_full_step);
    const float inv_gap  = can_deriv ? (1.0f / (float)(step_idx - st->last_full_step)) : 0.0f;

    for (size_t i = 0u; i < n_el; i++) {
        const float d0  = u_post0[i] - u_pre0[i];
        const float res = u_final[i] - u_post0[i];
        if (!isfinite(d0) || !isfinite(res)) {
            st->prev_valid  = false;
            st->has_deriv   = false;
            st->consec_hits = 0u;
            return TOKCACHE_OK;
        }
        if (can_deriv) {
            const float dv = (res - st->cached_res1_29[i]) * inv_gap;
            st->res1_29_deriv[i] = isfinite(dv) ? dv : 0.0f;
        } else {
            st->res1_29_deriv[i] = 0.0f;
        }
        st->prev_delta0[i]    = d0;
        st->cached_res1_29[i] = res;
    }

    st->last_full_step         = step_idx;
    st->prev_valid             = true;
    st->has_deriv              = can_deriv;
    st->consec_hits            = 0u;
    st->tokens_computed_total += (uint64_t)st->n_img_tok;
    return TOKCACHE_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
