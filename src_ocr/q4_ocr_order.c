/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_order.c — Exact RTL Arabic Page Reading Order
 *
 * 1:1 port of Waraqa `order.rs` (Apache-2.0):
 *   - Two-page spread detection & right-page-first split (`split_spread`)
 *   - 3-stage multi-column detection (direct clustering, paired-row fallback,
 *     staggered gutter-valley fallback)
 *   - Spanning & gutter heading detection (ignoring tiny speckles < 1.2 * hm)
 *   - Right-to-left column emission, top-to-bottom within each column.
 */

#include "q4_ocr.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static float box_w(q4_ocr_box_t b)  { return (b.x1 > b.x0) ? (b.x1 - b.x0) : 0.0f; }
static float box_h(q4_ocr_box_t b)  { return (b.y1 > b.y0) ? (b.y1 - b.y0) : 0.0f; }
static float box_cx(q4_ocr_box_t b) { return 0.5f * (b.x0 + b.x1); }
static float box_cy(q4_ocr_box_t b) { return 0.5f * (b.y0 + b.y1); }

static int cmp_f32(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
}

static float percentile_sorted(const float *sorted, uint32_t n, float p) {
    if (n == 0u) return 0.0f;
    if (n == 1u) return sorted[0];
    const float idx  = (p / 100.0f) * (float)(n - 1u);
    const uint32_t lo = (uint32_t)floorf(idx);
    const uint32_t hi = (uint32_t)ceilf(idx);
    const float frac  = idx - (float)lo;
    return sorted[lo] * (1.0f - frac) + sorted[hi] * frac;
}

static float median_line_height(const q4_ocr_box_t *boxes, uint32_t n) {
    if (n == 0u) return 1.0f;
    float *hs = (float *)malloc((size_t)n * sizeof(float));
    if (!hs) return 1.0f;
    for (uint32_t i = 0u; i < n; i++) hs[i] = box_h(boxes[i]);
    qsort(hs, n, sizeof(float), cmp_f32);
    float med = (n & 1u) ? hs[n / 2u] : (0.5f * (hs[n / 2u - 1u] + hs[n / 2u]));
    free(hs);
    return (med > 1.0f) ? med : 1.0f;
}

static q4_ocr_box_t union_ids(const uint32_t *ids, uint32_t n, const q4_ocr_box_t *boxes) {
    q4_ocr_box_t acc = boxes[ids[0]];
    for (uint32_t i = 1u; i < n; i++) {
        q4_ocr_box_t b = boxes[ids[i]];
        if (b.x0 < acc.x0) acc.x0 = b.x0;
        if (b.y0 < acc.y0) acc.y0 = b.y0;
        if (b.x1 > acc.x1) acc.x1 = b.x1;
        if (b.y1 > acc.y1) acc.y1 = b.y1;
    }
    return acc;
}

/* Simple insertion/merge sort helpers avoiding global state for qsort */
static void sort_ids_by_x0(uint32_t *ids, uint32_t n, const q4_ocr_box_t *boxes) {
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = ids[i];
        float kx = boxes[key].x0;
        uint32_t j = i;
        while (j > 0u && boxes[ids[j - 1u]].x0 > kx) {
            ids[j] = ids[j - 1u];
            j--;
        }
        ids[j] = key;
    }
}

static void sort_ids_by_cy(uint32_t *ids, uint32_t n, const q4_ocr_box_t *boxes) {
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = ids[i];
        float ky = box_cy(boxes[key]);
        uint32_t j = i;
        while (j > 0u && box_cy(boxes[ids[j - 1u]]) > ky) {
            ids[j] = ids[j - 1u];
            j--;
        }
        ids[j] = key;
    }
}

static void sort_ids_by_cy_x1desc(uint32_t *ids, uint32_t n, const q4_ocr_box_t *boxes) {
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t key = ids[i];
        float kcy = box_cy(boxes[key]);
        float kx1 = boxes[key].x1;
        uint32_t j = i;
        while (j > 0u) {
            float pcy = box_cy(boxes[ids[j - 1u]]);
            float px1 = boxes[ids[j - 1u]].x1;
            if (pcy > kcy || (pcy == kcy && px1 < kx1)) {
                ids[j] = ids[j - 1u];
                j--;
            } else {
                break;
            }
        }
        ids[j] = key;
    }
}

/* Estimate small consistent horizontal row tilt (dy/dx) across multi-cell rows
 * so slightly tilted tables (waraqa#21-#24) stay row-aligned without affecting
 * upright layouts. Returns 0.0f when fewer than 2 consistent pairs agree. */
static float estimate_row_slope(const uint32_t *ids, uint32_t n,
                                const q4_ocr_box_t *boxes, float hm) {
    if (n < 4u || hm <= 0.0f) return 0.0f;
    float *slopes = (float *)malloc((size_t)n * sizeof(float));
    if (!slopes) return 0.0f;
    uint32_t ns = 0u;

    for (uint32_t i = 0u; i < n; i++) {
        const q4_ocr_box_t a = boxes[ids[i]];
        const float acx = box_cx(a);
        const float acy = box_cy(a);
        float best_dy = 1.25f * hm;
        float best_s  = 0.0f;
        bool  found   = false;
        for (uint32_t j = 0u; j < n; j++) {
            if (j == i) continue;
            const q4_ocr_box_t b = boxes[ids[j]];
            if (b.x0 <= a.x1 + 0.1f * hm) continue; /* strictly to the right */
            const float dx = box_cx(b) - acx;
            if (dx < 2.0f * hm) continue;
            const float dy = box_cy(b) - acy;
            const float ady = fabsf(dy);
            const float s = dy / dx;
            if (ady <= best_dy && fabsf(s) <= 0.14f) {
                best_dy = ady;
                best_s  = s;
                found   = true;
            }
        }
        if (found) slopes[ns++] = best_s;
    }

    if (ns < 2u) { free(slopes); return 0.0f; }
    qsort(slopes, ns, sizeof(float), cmp_f32);
    const float med = (ns & 1u) ? slopes[ns / 2u] : (0.5f * (slopes[ns / 2u - 1u] + slopes[ns / 2u]));
    uint32_t agree = 0u;
    for (uint32_t i = 0u; i < ns; i++) {
        if (fabsf(slopes[i] - med) <= 0.025f) agree++;
    }
    free(slopes);
    if (agree < 2u || agree * 2u < ns || fabsf(med) < 0.008f) return 0.0f;
    return med;
}

static float box_cy_deskew(q4_ocr_box_t b, float slope, float ref_x) {
    return box_cy(b) - slope * (box_cx(b) - ref_x);
}

/* Row-first RTL ordering: group boxes into horizontal row bands whose vertical
 * centers (compensated for small consistent table tilt) stay within 0.5 * hm,
 * then order each row band right-to-left (x1 desc). */
static void sort_ids_row_first_rtl(uint32_t *ids, uint32_t n,
                                   const q4_ocr_box_t *boxes, float hm) {
    if (n <= 1u) return;
    const float slope = estimate_row_slope(ids, n, boxes, hm);
    const q4_ocr_box_t ub = union_ids(ids, n, boxes);
    const float ref_x = box_cx(ub);

    for (uint32_t i = 1u; i < n; i++) {
        const uint32_t key = ids[i];
        const float kcy = box_cy_deskew(boxes[key], slope, ref_x);
        const float kx1 = boxes[key].x1;
        uint32_t j = i;
        while (j > 0u) {
            const uint32_t prev = ids[j - 1u];
            const float pcy = box_cy_deskew(boxes[prev], slope, ref_x);
            const float px1 = boxes[prev].x1;
            if (pcy > kcy || (pcy == kcy && px1 < kx1)) {
                ids[j] = prev;
                j--;
            } else {
                break;
            }
        }
        ids[j] = key;
    }

    const float row_tol = 0.5f * hm;
    for (uint32_t i = 0u; i < n; ) {
        float sum_cy = box_cy_deskew(boxes[ids[i]], slope, ref_x);
        uint32_t cnt = 1u;
        uint32_t j   = i + 1u;
        while (j < n) {
            const float cy = box_cy_deskew(boxes[ids[j]], slope, ref_x);
            if (fabsf(cy - (sum_cy / (float)cnt)) <= row_tol) {
                sum_cy += cy;
                cnt++;
                j++;
            } else {
                break;
            }
        }
        /* Sort row [i..j) strictly right-to-left (descending x1, tie-break cx desc) */
        for (uint32_t a = i + 1u; a < j; a++) {
            const uint32_t key = ids[a];
            const float kx1 = boxes[key].x1;
            const float kcx = box_cx(boxes[key]);
            uint32_t b = a;
            while (b > i) {
                const uint32_t prev = ids[b - 1u];
                const float px1 = boxes[prev].x1;
                const float pcx = box_cx(boxes[prev]);
                if (px1 < kx1 || (px1 == kx1 && pcx < kcx)) {
                    ids[b] = prev;
                    b--;
                } else {
                    break;
                }
            }
            ids[b] = key;
        }
        i = j;
    }
}

typedef struct col_group {
    float     x1;
    uint32_t *ids;
    uint32_t  len;
    uint32_t  cap;
} col_group_t;

static void col_groups_free(col_group_t *gs, uint32_t ng) {
    if (!gs) return;
    for (uint32_t i = 0u; i < ng; i++) free(gs[i].ids);
    free(gs);
}

static bool col_group_push(col_group_t *g, uint32_t id) {
    if (g->len == g->cap) {
        uint32_t nc = g->cap ? (g->cap * 2u) : 8u;
        uint32_t *p = (uint32_t *)realloc(g->ids, (size_t)nc * sizeof(uint32_t));
        if (!p) return false;
        g->ids = p;
        g->cap = nc;
    }
    g->ids[g->len++] = id;
    return true;
}

static col_group_t *cluster_columns(const uint32_t *ids, uint32_t n,
                                    const q4_ocr_box_t *boxes, float hm,
                                    uint32_t *out_ng) {
    *out_ng = 0u;
    if (n == 0u) return NULL;
    uint32_t *sorted = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    col_group_t *gs  = (col_group_t *)calloc((size_t)n, sizeof(col_group_t));
    if (!sorted || !gs) { free(sorted); free(gs); return NULL; }
    memcpy(sorted, ids, (size_t)n * sizeof(uint32_t));
    sort_ids_by_x0(sorted, n, boxes);

    uint32_t ng = 0u;
    for (uint32_t k = 0u; k < n; k++) {
        const uint32_t id = sorted[k];
        const q4_ocr_box_t b = boxes[id];
        if (ng > 0u && b.x0 <= gs[ng - 1u].x1 - 0.4f * hm) {
            if (!col_group_push(&gs[ng - 1u], id)) { free(sorted); col_groups_free(gs, ng); return NULL; }
            if (b.x1 > gs[ng - 1u].x1) gs[ng - 1u].x1 = b.x1;
        } else {
            gs[ng].x1 = b.x1;
            if (!col_group_push(&gs[ng], id)) { free(sorted); col_groups_free(gs, ng + 1u); return NULL; }
            ng++;
        }
    }
    free(sorted);

    /* Sort groups right-to-left (descending x1) */
    for (uint32_t i = 1u; i < ng; i++) {
        col_group_t key = gs[i];
        uint32_t j = i;
        while (j > 0u && gs[j - 1u].x1 < key.x1) {
            gs[j] = gs[j - 1u];
            j--;
        }
        gs[j] = key;
    }
    *out_ng = ng;
    return gs;
}

static bool split_spread(const q4_ocr_box_t *boxes, uint32_t n, float width, float height,
                         float hm,
                         uint32_t **out_right, uint32_t *out_nr,
                         uint32_t **out_left, uint32_t *out_nl) {
    if (width < 1.1f * height || n < 6u) return false;
    const uint32_t w_int = (uint32_t)width + 1u;
    uint32_t *cover = (uint32_t *)calloc((size_t)w_int, sizeof(uint32_t));
    float    *cys   = (float *)malloc((size_t)n * sizeof(float));
    if (!cover || !cys) { free(cover); free(cys); return false; }

    for (uint32_t i = 0u; i < n; i++) cys[i] = box_cy(boxes[i]);
    qsort(cys, n, sizeof(float), cmp_f32);
    const float y_lo = percentile_sorted(cys, n, 5.0f);
    const float y_hi = percentile_sorted(cys, n, 95.0f);
    free(cys);

    for (uint32_t i = 0u; i < n; i++) {
        const q4_ocr_box_t b = boxes[i];
        const float c = box_cy(b);
        if (box_w(b) < 0.6f * width && c >= y_lo && c <= y_hi) {
            uint32_t s = (b.x0 > 0.0f) ? (uint32_t)b.x0 : 0u;
            if (s >= w_int) s = w_int - 1u;
            uint32_t e = ((b.x1 > 0.0f) ? (uint32_t)b.x1 : 0u) + 1u;
            if (e > w_int) e = w_int;
            for (uint32_t x = s; x < e; x++) cover[x]++;
        }
    }

    uint32_t allowed = (uint32_t)floorf(0.04f * (float)n);
    if (allowed < 1u) allowed = 1u;
    const uint32_t x_start = (uint32_t)(0.35f * width);
    uint32_t x_end = (uint32_t)(0.65f * width);
    if (x_end > w_int) x_end = w_int;

    uint32_t best_run = 0u, run = 0u, gutter = 0u;
    bool have_gutter = false;
    for (uint32_t x = x_start; x < x_end; x++) {
        if (cover[x] <= allowed) run++;
        else run = 0u;
        if (run > best_run) {
            best_run    = run;
            gutter      = x - run / 2u;
            have_gutter = true;
        }
    }
    free(cover);
    if (!have_gutter || (float)best_run < 0.01f * width) return false;

    const float g = (float)gutter;
    uint32_t left_only = 0u, right_only = 0u, body_cross = 0u, tot_cross = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const q4_ocr_box_t b = boxes[i];
        if (b.x0 < g && b.x1 > g) {
            tot_cross++;
            float c = box_cy(b);
            if (c >= y_lo && c <= y_hi) body_cross++;
        } else if (box_w(b) < 0.6f * width) {
            if (b.x1 <= g) left_only++;
            else if (b.x0 >= g) right_only++;
        }
    }
    if (left_only < 2u || right_only < 2u || body_cross > allowed || tot_cross * 4u >= n) {
        return false;
    }

    uint32_t *right = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *left  = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!right || !left) { free(right); free(left); return false; }
    uint32_t nr = 0u, nl = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (box_cx(boxes[i]) >= g) right[nr++] = i;
        else                       left[nl++]  = i;
    }

    /* Do not falsely split a landscape table (including tilted or merged-header
     * tables) or narrow key-value price sheet as a two-page book spread
     * (waraqa#11/#21-#24). */
    {
        uint32_t *all = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        if (all) {
            for (uint32_t i = 0u; i < n; i++) all[i] = i;
            const float slope = estimate_row_slope(all, n, boxes, hm);
            const q4_ocr_box_t ub = union_ids(all, n, boxes);
            const float ref_x = box_cx(ub);
            const float span_w = (box_w(ub) > 1.0f) ? box_w(ub) : width;

            for (uint32_t i = 1u; i < n; i++) {
                const uint32_t key = all[i];
                const float kcy = box_cy_deskew(boxes[key], slope, ref_x);
                uint32_t j = i;
                while (j > 0u && box_cy_deskew(boxes[all[j - 1u]], slope, ref_x) > kcy) {
                    all[j] = all[j - 1u];
                    j--;
                }
                all[j] = key;
            }
            uint32_t paired_boxes = 0u, n_multi_rows = 0u, n_wide_rows = 0u, non_span_n = 0u;
            for (uint32_t i = 0u; i < n; ) {
                float sum_cy = box_cy_deskew(boxes[all[i]], slope, ref_x);
                uint32_t cnt = 1u, j = i + 1u;
                while (j < n && fabsf(box_cy_deskew(boxes[all[j]], slope, ref_x) - (sum_cy / (float)cnt)) <= 0.5f * hm) {
                    sum_cy += box_cy_deskew(boxes[all[j]], slope, ref_x);
                    cnt++;
                    j++;
                }
                if (cnt >= 2u) {
                    paired_boxes += cnt;
                    non_span_n   += cnt;
                    n_multi_rows++;
                    if (cnt >= 3u) n_wide_rows++;
                } else if (box_w(boxes[all[i]]) <= 0.72f * span_w) {
                    non_span_n++;
                }
                i = j;
            }
            free(all);
            const float denom = (non_span_n > 0u) ? (float)non_span_n : (float)n;
            const float paired_frac = (float)paired_boxes / denom;
            if ((n_wide_rows >= 2u && paired_frac >= 0.55f) ||
                (n_wide_rows >= 1u && n_multi_rows >= 3u && paired_frac >= 0.65f)) {
                free(right); free(left);
                return false;
            }
            if (n_multi_rows >= 2u && paired_frac >= 0.65f && nr > 0u && nl > 0u) {
                float *rw = (float *)malloc((size_t)nr * sizeof(float));
                float *lw = (float *)malloc((size_t)nl * sizeof(float));
                if (rw && lw) {
                    for (uint32_t i = 0u; i < nr; i++) rw[i] = box_w(boxes[right[i]]);
                    for (uint32_t i = 0u; i < nl; i++) lw[i] = box_w(boxes[left[i]]);
                    qsort(rw, nr, sizeof(float), cmp_f32);
                    qsort(lw, nl, sizeof(float), cmp_f32);
                    const float mr = (nr & 1u) ? rw[nr / 2u] : 0.5f * (rw[nr / 2u - 1u] + rw[nr / 2u]);
                    const float ml = (nl & 1u) ? lw[nl / 2u] : 0.5f * (lw[nl / 2u - 1u] + lw[nl / 2u]);
                    const float min_mw = (mr < ml) ? mr : ml;
                    const float max_mw = (mr > ml) ? mr : ml;
                    free(rw); free(lw);
                    if (min_mw < 5.5f * hm && (min_mw < 0.24f * width || min_mw < 0.48f * max_mw)) {
                        free(right); free(left);
                        return false;
                    }
                } else {
                    free(rw); free(lw);
                }
            }
        }
    }

    *out_right = right; *out_nr = nr;
    *out_left  = left;  *out_nl = nl;
    return true;
}

static uint32_t emit_row_first(const uint32_t *band, uint32_t n,
                               const q4_ocr_box_t *boxes, float hm,
                               uint32_t *dst) {
    if (n == 0u) return 0u;
    memcpy(dst, band, (size_t)n * sizeof(uint32_t));
    sort_ids_row_first_rtl(dst, n, boxes, hm);
    return n;
}

static uint32_t emit_band(const uint32_t *band, uint32_t n,
                          const q4_ocr_box_t *boxes, float hm,
                          uint32_t *dst) {
    uint32_t ng = 0u;
    col_group_t *cols = cluster_columns(band, n, boxes, hm, &ng);
    if (!cols) return 0u;
    uint32_t pos = 0u;
    for (uint32_t c = 0u; c < ng; c++) {
        sort_ids_row_first_rtl(cols[c].ids, cols[c].len, boxes, hm);
        for (uint32_t k = 0u; k < cols[c].len; k++) dst[pos++] = cols[c].ids[k];
    }
    col_groups_free(cols, ng);
    return pos;
}

/* Distinguish tabular layouts (3+ column tables, tilted tables, merged-cell
 * tables, or narrow-cell 2-col key/value tables with aligned rows) from
 * multi-column book prose (waraqa#21-#24). */
static bool is_tabular_layout(const uint32_t *ids, uint32_t n,
                              const q4_ocr_box_t *boxes,
                              const q4_ocr_box_t *cb, uint32_t n_cb,
                              float span_w, float hm) {
    if (n < 4u || n_cb < 2u) return false;
    uint32_t *ord = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!ord) return false;
    memcpy(ord, ids, (size_t)n * sizeof(uint32_t));

    const float slope = estimate_row_slope(ids, n, boxes, hm);
    const q4_ocr_box_t ub = union_ids(ids, n, boxes);
    const float ref_x = box_cx(ub);

    for (uint32_t i = 1u; i < n; i++) {
        const uint32_t key = ord[i];
        const float kcy = box_cy_deskew(boxes[key], slope, ref_x);
        uint32_t j = i;
        while (j > 0u && box_cy_deskew(boxes[ord[j - 1u]], slope, ref_x) > kcy) {
            ord[j] = ord[j - 1u];
            j--;
        }
        ord[j] = key;
    }

    const float row_tol = 0.5f * hm;
    uint32_t paired_boxes = 0u;
    uint32_t non_span_n   = 0u;
    uint32_t n_multi_rows = 0u;
    uint32_t n_wide_rows  = 0u;
    for (uint32_t i = 0u; i < n; ) {
        float sum_cy = box_cy_deskew(boxes[ord[i]], slope, ref_x);
        uint32_t cnt = 1u;
        uint32_t j   = i + 1u;
        while (j < n && fabsf(box_cy_deskew(boxes[ord[j]], slope, ref_x) - (sum_cy / (float)cnt)) <= row_tol) {
            sum_cy += box_cy_deskew(boxes[ord[j]], slope, ref_x);
            cnt++;
            j++;
        }
        if (cnt >= 2u) {
            paired_boxes += cnt;
            non_span_n   += cnt;
            n_multi_rows++;
            if (cnt >= 3u) n_wide_rows++;
        } else if (box_w(boxes[ord[i]]) <= 0.72f * span_w) {
            non_span_n++;
        }
        i = j;
    }
    free(ord);

    const float denom = (non_span_n > 0u) ? (float)non_span_n : (float)n;
    const float paired_frac = (float)paired_boxes / denom;
    if (n_cb >= 3u) {
        return (n_wide_rows >= 2u && paired_frac >= 0.55f) ||
               (n_wide_rows >= 1u && n_multi_rows >= 3u && paired_frac >= 0.65f);
    }

    /* n_cb == 2: check for 2-column key-value / price table (narrow value col + aligned rows) */
    if (n_multi_rows < 2u || paired_frac < 0.65f) return false;
    float *col_w[2] = { NULL, NULL };
    uint32_t col_n[2] = { 0u, 0u };
    col_w[0] = (float *)malloc((size_t)n * sizeof(float));
    col_w[1] = (float *)malloc((size_t)n * sizeof(float));
    if (!col_w[0] || !col_w[1]) {
        free(col_w[0]); free(col_w[1]);
        return false;
    }
    for (uint32_t k = 0u; k < n; k++) {
        const q4_ocr_box_t b = boxes[ids[k]];
        int hit = -1;
        uint32_t hits = 0u;
        for (uint32_t c = 0u; c < 2u; c++) {
            const float ox1 = (b.x1 < cb[c].x1) ? b.x1 : cb[c].x1;
            const float ox0 = (b.x0 > cb[c].x0) ? b.x0 : cb[c].x0;
            if (ox1 - ox0 > 0.2f * hm) { hit = (int)c; hits++; }
        }
        if (hits == 1u && hit >= 0) {
            col_w[hit][col_n[hit]++] = box_w(b);
        }
    }
    float med[2] = { 0.0f, 0.0f };
    for (uint32_t c = 0u; c < 2u; c++) {
        if (col_n[c] > 0u) {
            qsort(col_w[c], col_n[c], sizeof(float), cmp_f32);
            med[c] = (col_n[c] & 1u) ? col_w[c][col_n[c] / 2u]
                                     : 0.5f * (col_w[c][col_n[c] / 2u - 1u] + col_w[c][col_n[c] / 2u]);
        }
    }
    free(col_w[0]);
    free(col_w[1]);
    if (med[0] <= 0.0f || med[1] <= 0.0f) return false;
    const float min_mw = (med[0] < med[1]) ? med[0] : med[1];
    const float max_mw = (med[0] > med[1]) ? med[0] : med[1];
    if (min_mw < 5.5f * hm && (min_mw < 0.24f * span_w || min_mw < 0.48f * max_mw)) {
        return true;
    }
    return false;
}

static q4_ocr_box_t *detect_columns(const uint32_t *cands, uint32_t nc,
                                    const q4_ocr_box_t *boxes, float hm,
                                    uint32_t *out_nb) {
    *out_nb = 0u;
    uint32_t ng = 0u;
    col_group_t *raw = cluster_columns(cands, nc, boxes, hm, &ng);
    if (!raw) return NULL;

    /* Filter to columns with >= 2 lines */
    uint32_t *keep_idx = (uint32_t *)malloc((size_t)(ng + 1u) * sizeof(uint32_t));
    if (!keep_idx) { col_groups_free(raw, ng); return NULL; }
    uint32_t nk = 0u;
    for (uint32_t i = 0u; i < ng; i++) {
        if (raw[i].len >= 2u) keep_idx[nk++] = i;
    }

    if (nk >= 3u) {
        uint32_t *filt = (uint32_t *)malloc((size_t)nk * sizeof(uint32_t));
        uint32_t nf = 0u;
        if (filt) {
            for (uint32_t a = 0u; a < nk; a++) {
                const col_group_t *ca = &raw[keep_idx[a]];
                bool shares = false;
                for (uint32_t p = 0u; p < ca->len && !shares; p++) {
                    q4_ocr_box_t bi = boxes[ca->ids[p]];
                    for (uint32_t b = 0u; b < nk && !shares; b++) {
                        if (b == a) continue;
                        const col_group_t *cb = &raw[keep_idx[b]];
                        for (uint32_t q = 0u; q < cb->len; q++) {
                            q4_ocr_box_t bj = boxes[cb->ids[q]];
                            if (bi.y0 < bj.y1 && bi.y1 > bj.y0) { shares = true; break; }
                        }
                    }
                }
                if (shares) filt[nf++] = keep_idx[a];
            }
            if (nf >= 2u) {
                memcpy(keep_idx, filt, (size_t)nf * sizeof(uint32_t));
                nk = nf;
            }
            free(filt);
        }
    }

    if (nk < 2u) {
        free(keep_idx);
        col_groups_free(raw, ng);
        return NULL;
    }

    q4_ocr_box_t *bounds = (q4_ocr_box_t *)malloc((size_t)nk * sizeof(q4_ocr_box_t));
    if (!bounds) { free(keep_idx); col_groups_free(raw, ng); return NULL; }
    for (uint32_t i = 0u; i < nk; i++) {
        const col_group_t *cg = &raw[keep_idx[i]];
        bounds[i] = union_ids(cg->ids, cg->len, boxes);
    }
    free(keep_idx);
    col_groups_free(raw, ng);

    bool side_by_side = false;
    for (uint32_t a = 0u; a < nk && !side_by_side; a++) {
        for (uint32_t b = a + 1u; b < nk; b++) {
            const float y0 = (bounds[a].y0 > bounds[b].y0) ? bounds[a].y0 : bounds[b].y0;
            const float y1 = (bounds[a].y1 < bounds[b].y1) ? bounds[a].y1 : bounds[b].y1;
            if (y0 < y1) { side_by_side = true; break; }
        }
    }
    if (!side_by_side) {
        free(bounds);
        return NULL;
    }
    *out_nb = nk;
    return bounds;
}

static q4_ocr_box_t *detect_gutter_valley(const uint32_t *narrow, uint32_t nn,
                                          const q4_ocr_box_t *boxes,
                                          q4_ocr_box_t part_bounds, float hm,
                                          uint32_t *out_nb) {
    *out_nb = 0u;
    if (nn < 4u) return NULL;
    const float span_w = (box_w(part_bounds) > 1.0f) ? box_w(part_bounds) : 1.0f;
    const float lo = part_bounds.x0 + 0.25f * span_w;
    const float hi = part_bounds.x1 - 0.25f * span_w;
    if (hi <= lo) return NULL;

    float *stops = (float *)malloc((size_t)(nn * 2u + 2u) * sizeof(float));
    if (!stops) return NULL;
    uint32_t ns = 0u;
    stops[ns++] = lo;
    stops[ns++] = hi;
    for (uint32_t k = 0u; k < nn; k++) {
        q4_ocr_box_t b = boxes[narrow[k]];
        if (b.x0 > lo && b.x0 < hi) stops[ns++] = b.x0;
        if (b.x1 > lo && b.x1 < hi) stops[ns++] = b.x1;
    }
    qsort(stops, ns, sizeof(float), cmp_f32);

    typedef struct gv_run { float a, b; uint32_t c; } gv_run_t;
    gv_run_t *runs = (gv_run_t *)malloc((size_t)ns * sizeof(gv_run_t));
    if (!runs) { free(stops); return NULL; }
    uint32_t nr = 0u;
    for (uint32_t i = 0u; i + 1u < ns; i++) {
        const float a = stops[i], b = stops[i + 1u];
        if (b - a <= 1e-6f) continue;
        const float mid = 0.5f * (a + b);
        uint32_t cnt = 0u;
        for (uint32_t k = 0u; k < nn; k++) {
            q4_ocr_box_t bx = boxes[narrow[k]];
            if (bx.x0 < mid && mid < bx.x1) cnt++;
        }
        if (nr > 0u && runs[nr - 1u].c == cnt) {
            runs[nr - 1u].b = b;
        } else {
            runs[nr].a = a; runs[nr].b = b; runs[nr].c = cnt;
            nr++;
        }
    }
    free(stops);
    if (nr == 0u) { free(runs); return NULL; }

    uint32_t min_c = runs[0].c;
    for (uint32_t i = 1u; i < nr; i++) {
        if (runs[i].c < min_c) min_c = runs[i].c;
    }
    float best_w = -1.0f, gx = 0.0f;
    for (uint32_t i = 0u; i < nr; i++) {
        if (runs[i].c == min_c && (runs[i].b - runs[i].a) > best_w) {
            best_w = runs[i].b - runs[i].a;
            gx     = 0.5f * (runs[i].a + runs[i].b);
        }
    }
    free(runs);

    uint32_t *left_s  = (uint32_t *)malloc((size_t)nn * sizeof(uint32_t));
    uint32_t *right_s = (uint32_t *)malloc((size_t)nn * sizeof(uint32_t));
    if (!left_s || !right_s) { free(left_s); free(right_s); return NULL; }
    uint32_t nl = 0u, nri = 0u, cross = 0u;
    for (uint32_t k = 0u; k < nn; k++) {
        const uint32_t id = narrow[k];
        const q4_ocr_box_t b = boxes[id];
        const bool fl = (b.x1 <= gx + 0.2f * hm);
        const bool fr = (b.x0 >= gx - 0.2f * hm);
        if (fl && !fr) left_s[nl++] = id;
        else if (fr && !fl) right_s[nri++] = id;
        else cross++;
    }

    const uint32_t min_side = (nl < nri) ? nl : nri;
    if (nl < 2u || nri < 2u || cross >= min_side) {
        free(left_s); free(right_s);
        return NULL;
    }
    const q4_ocr_box_t lb = union_ids(left_s, nl, boxes);
    const q4_ocr_box_t rb = union_ids(right_s, nri, boxes);
    free(left_s); free(right_s);

    const bool sep = (lb.x1 < rb.x0 - 0.4f * hm);
    const float y0 = (lb.y0 > rb.y0) ? lb.y0 : rb.y0;
    const float y1 = (lb.y1 < rb.y1) ? lb.y1 : rb.y1;
    if (!sep || !(y0 < y1)) return NULL;

    q4_ocr_box_t *res = (q4_ocr_box_t *)malloc(2u * sizeof(q4_ocr_box_t));
    if (!res) return NULL;
    res[0] = rb;
    res[1] = lb;
    *out_nb = 2u;
    return res;
}

static uint32_t order_page_part(const uint32_t *ids, uint32_t n,
                                const q4_ocr_box_t *boxes, float hm,
                                uint32_t *dst) {
    if (n == 0u) return 0u;
    if (n < 3u) return emit_row_first(ids, n, boxes, hm, dst);

    const q4_ocr_box_t pb = union_ids(ids, n, boxes);
    const float span_w = (box_w(pb) > 1.0f) ? box_w(pb) : 1.0f;

    uint32_t *narrow = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!narrow) return emit_row_first(ids, n, boxes, hm, dst);
    uint32_t nn = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (box_w(boxes[ids[i]]) < 0.58f * span_w) narrow[nn++] = ids[i];
    }

    /* Stage 1: direct clustering */
    uint32_t n_cb = 0u;
    q4_ocr_box_t *cb = detect_columns(narrow, nn, boxes, hm, &n_cb);

    /* Stage 2: paired-row fallback */
    if (n_cb == 0u && nn >= 2u) {
        uint32_t *ns = (uint32_t *)malloc((size_t)nn * sizeof(uint32_t));
        uint32_t *paired = (uint32_t *)malloc((size_t)nn * sizeof(uint32_t));
        if (ns && paired) {
            memcpy(ns, narrow, (size_t)nn * sizeof(uint32_t));
            sort_ids_by_cy(ns, nn, boxes);
            uint32_t np = 0u;
            for (uint32_t i = 0u; i < nn; ) {
                const float rcy = box_cy(boxes[ns[i]]);
                uint32_t j = i + 1u;
                while (j < nn && fabsf(box_cy(boxes[ns[j]]) - rcy) < 0.5f * hm) j++;
                if (j - i >= 2u) {
                    for (uint32_t k = i; k < j; k++) paired[np++] = ns[k];
                }
                i = j;
            }
            cb = detect_columns(paired, np, boxes, hm, &n_cb);
        }
        free(ns);
        free(paired);
    }

    /* Stage 3: gutter-valley fallback */
    if (n_cb == 0u) {
        cb = detect_gutter_valley(narrow, nn, boxes, pb, hm, &n_cb);
    }
    free(narrow);

    if (n_cb < 2u || is_tabular_layout(ids, n, boxes, cb, n_cb, span_w, hm)) {
        free(cb);
        return emit_row_first(ids, n, boxes, hm, dst);
    }

    /* Compute inter-column gutters from x0-sorted columns */
    q4_ocr_box_t *sc = (q4_ocr_box_t *)malloc((size_t)n_cb * sizeof(q4_ocr_box_t));
    float *gx0 = (float *)malloc((size_t)n_cb * sizeof(float));
    float *gx1 = (float *)malloc((size_t)n_cb * sizeof(float));
    uint32_t n_gut = 0u;
    if (sc && gx0 && gx1) {
        memcpy(sc, cb, (size_t)n_cb * sizeof(q4_ocr_box_t));
        for (uint32_t i = 1u; i < n_cb; i++) {
            q4_ocr_box_t key = sc[i];
            uint32_t j = i;
            while (j > 0u && sc[j - 1u].x0 > key.x0) { sc[j] = sc[j - 1u]; j--; }
            sc[j] = key;
        }
        for (uint32_t i = 0u; i + 1u < n_cb; i++) {
            if (sc[i + 1u].x0 > sc[i].x1) {
                gx0[n_gut] = sc[i].x1;
                gx1[n_gut] = sc[i + 1u].x0;
                n_gut++;
            }
        }
    }
    free(sc);

    /* Identify spanning / isolated gutter headings */
    uint32_t *spanning = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint8_t  *is_span  = (uint8_t *)calloc((size_t)n, 1u);
    uint32_t  n_span   = 0u;
    if (!spanning || !is_span) {
        free(cb);
        free(gx0);
        free(gx1);
        free(spanning);
        free(is_span);
        return 0u;
    }
    for (uint32_t idx = 0u; idx < n; idx++) {
        const uint32_t id = ids[idx];
        const q4_ocr_box_t eb = boxes[id];
        uint32_t overlaps = 0u;
        for (uint32_t c = 0u; c < n_cb; c++) {
            const float ox1 = (eb.x1 < cb[c].x1) ? eb.x1 : cb[c].x1;
            const float ox0 = (eb.x0 > cb[c].x0) ? eb.x0 : cb[c].x0;
            if (ox1 - ox0 > 0.2f * hm) overlaps++;
        }
        bool sp = (overlaps >= 2u);
        if (!sp) {
            const float cx = box_cx(eb);
            bool in_gut = false;
            for (uint32_t g = 0u; g < n_gut; g++) {
                if (gx0[g] <= cx && cx <= gx1[g]) { in_gut = true; break; }
            }
            if (in_gut && box_w(eb) >= 1.2f * hm) {
                bool shares_y = false;
                for (uint32_t j = 0u; j < n; j++) {
                    if (ids[j] == id) continue;
                    q4_ocr_box_t ob = boxes[ids[j]];
                    const float ym0 = (ob.y0 > eb.y0) ? ob.y0 : eb.y0;
                    const float ym1 = (ob.y1 < eb.y1) ? ob.y1 : eb.y1;
                    if (ym0 < ym1 || fabsf(box_cy(ob) - box_cy(eb)) < 0.5f * hm) {
                        shares_y = true;
                        break;
                    }
                }
                if (!shares_y) sp = true;
            }
        }
        if (sp) {
            spanning[n_span++] = id;
            is_span[idx]       = 1u;
        }
    }
    free(cb);
    free(gx0);
    free(gx1);

    if (n_span == 0u) {
        free(spanning);
        free(is_span);
        return emit_band(ids, n, boxes, hm, dst);
    }

    sort_ids_by_cy_x1desc(spanning, n_span, boxes);

    uint32_t *rem    = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *before = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *after  = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    if (!rem || !before || !after) {
        free(spanning);
        free(is_span);
        free(rem);
        free(before);
        free(after);
        return 0u;
    }
    uint32_t  n_rem  = 0u;
    for (uint32_t idx = 0u; idx < n; idx++) {
        if (!is_span[idx]) rem[n_rem++] = ids[idx];
    }
    free(is_span);

    uint32_t pos = 0u;
    bool ok = true;
    for (uint32_t s = 0u; s < n_span && ok; s++) {
        const float sy = box_cy(boxes[spanning[s]]);
        uint32_t nb = 0u, na = 0u;
        for (uint32_t k = 0u; k < n_rem; k++) {
            if (box_cy(boxes[rem[k]]) < sy) before[nb++] = rem[k];
            else                            after[na++]  = rem[k];
        }
        if (nb > 0u) {
            const uint32_t w_b = emit_band(before, nb, boxes, hm, dst + pos);
            if (w_b != nb) { ok = false; break; }
            pos += w_b;
        }
        dst[pos++] = spanning[s];
        memcpy(rem, after, (size_t)na * sizeof(uint32_t));
        n_rem = na;
    }
    if (ok && n_rem > 0u) {
        const uint32_t w_r = emit_band(rem, n_rem, boxes, hm, dst + pos);
        if (w_r != n_rem) ok = false;
        else pos += w_r;
    }

    free(spanning);
    free(rem);
    free(before);
    free(after);
    return ok ? pos : 0u;
}

int q4_ocr_order_lines(const q4_ocr_box_t *boxes,
                       uint32_t n_boxes,
                       float page_w,
                       float page_h,
                       uint32_t *out_order) {
    if (!out_order) return Q4_OCR_ERR_ARG;
    if (n_boxes == 0u) return Q4_OCR_OK;
    if (!boxes) return Q4_OCR_ERR_ARG;

    const float hm = median_line_height(boxes, n_boxes);
    uint32_t *right = NULL, *left = NULL;
    uint32_t  nr = 0u, nl = 0u;
    if (split_spread(boxes, n_boxes, page_w, page_h, hm, &right, &nr, &left, &nl)) {
        const uint32_t pr = order_page_part(right, nr, boxes, hm, out_order);
        const uint32_t pl = (pr == nr) ? order_page_part(left, nl, boxes, hm, out_order + pr) : 0u;
        free(right);
        free(left);
        if (pr != nr || pl != nl || (pr + pl) != n_boxes) return Q4_OCR_ERR_OOM;
        return Q4_OCR_OK;
    }
    uint32_t *all = (uint32_t *)malloc((size_t)n_boxes * sizeof(uint32_t));
    if (!all) return Q4_OCR_ERR_OOM;
    for (uint32_t i = 0u; i < n_boxes; i++) all[i] = i;
    const uint32_t wrote = order_page_part(all, n_boxes, boxes, hm, out_order);
    free(all);
    return (wrote == n_boxes) ? Q4_OCR_OK : Q4_OCR_ERR_OOM;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
