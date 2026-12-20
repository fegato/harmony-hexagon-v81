/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_dbnet.c — Zero-Dependency DBNet Probability Map Post-Processing
 *
 * Implements exact PaddleOCR PP-OCRv5 / Waraqa `text_lines.py` DBNet decoding
 * without OpenCV or pyclipper:
 *   - 8-connected component extraction on `(prob > threshold)`
 *   - Andrew's monotone chain convex hull + Rotating Calipers minimum-area rect
 *   - Exact polygon scanline fill mean score (`box_threshold`)
 *   - Exact DBNet outward polygon unclip (`distance = area * unclip_ratio / perim`)
 *   - Axis-aligned bounding boxes scaled cleanly to original page coordinates.
 */

#include "q4_ocr.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

void q4_ocr_db_settings_default(q4_ocr_db_settings_t *s) {
    if (!s) return;
    s->long_side      = 960u;
    s->threshold      = 0.3f;
    s->box_threshold  = 0.6f;
    s->unclip_ratio   = 1.5f;
    s->max_candidates = 1000u;
    s->min_size       = 3.0f;
}

typedef struct pt2f { float x, y; } pt2f_t;

static int cmp_pt2f(const void *a, const void *b) {
    const pt2f_t *pa = (const pt2f_t *)a, *pb = (const pt2f_t *)b;
    if (pa->x != pb->x) return (pa->x < pb->x) ? -1 : 1;
    if (pa->y != pb->y) return (pa->y < pb->y) ? -1 : 1;
    return 0;
}

static float cross2(pt2f_t o, pt2f_t a, pt2f_t b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

/* Andrew's monotone chain convex hull (CCW order) */
static uint32_t convex_hull(pt2f_t *pts, uint32_t n, pt2f_t *hull) {
    if (n <= 1u) {
        if (n == 1u) hull[0] = pts[0];
        return n;
    }
    qsort(pts, n, sizeof(pt2f_t), cmp_pt2f);
    uint32_t k = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        while (k >= 2u && cross2(hull[k - 2u], hull[k - 1u], pts[i]) <= 0.0f) k--;
        hull[k++] = pts[i];
    }
    const uint32_t t = k + 1u;
    for (uint32_t i = n - 1u; i > 0u; i--) {
        while (k >= t && cross2(hull[k - 2u], hull[k - 1u], pts[i - 1u]) <= 0.0f) k--;
        hull[k++] = pts[i - 1u];
    }
    return (k > 1u) ? (k - 1u) : k;
}

/* Exact minimum-area bounding rectangle of convex hull (`cv2.minAreaRect` parity) */
static void min_area_rect_hull(const pt2f_t *hull, uint32_t nh,
                               pt2f_t out_quad[4], float *out_w, float *out_h) {
    if (nh == 0u) {
        memset(out_quad, 0, 4u * sizeof(pt2f_t));
        *out_w = 0.0f; *out_h = 0.0f;
        return;
    }
    if (nh <= 2u) {
        float x0 = hull[0].x, y0 = hull[0].y, x1 = hull[0].x, y1 = hull[0].y;
        for (uint32_t i = 1u; i < nh; i++) {
            if (hull[i].x < x0) x0 = hull[i].x;
            if (hull[i].y < y0) y0 = hull[i].y;
            if (hull[i].x > x1) x1 = hull[i].x;
            if (hull[i].y > y1) y1 = hull[i].y;
        }
        out_quad[0] = (pt2f_t){ x0, y0 };
        out_quad[1] = (pt2f_t){ x1, y0 };
        out_quad[2] = (pt2f_t){ x1, y1 };
        out_quad[3] = (pt2f_t){ x0, y1 };
        *out_w = x1 - x0;
        *out_h = y1 - y0;
        return;
    }

    float best_area = 1e30f;
    float best_w = 0.0f, best_h = 0.0f;
    pt2f_t best_q[4];
    memset(best_q, 0, sizeof(best_q));

    for (uint32_t i = 0u; i < nh; i++) {
        const pt2f_t p0 = hull[i];
        const pt2f_t p1 = hull[(i + 1u) % nh];
        const float ex = p1.x - p0.x;
        const float ey = p1.y - p0.y;
        const float elen = hypotf(ex, ey);
        if (elen < 1e-6f) continue;
        const float ux = ex / elen, uy = ey / elen;
        const float vx = -uy,       vy = ux;

        float min_u = 1e30f, max_u = -1e30f;
        float min_v = 1e30f, max_v = -1e30f;
        for (uint32_t j = 0u; j < nh; j++) {
            const float u = hull[j].x * ux + hull[j].y * uy;
            const float v = hull[j].x * vx + hull[j].y * vy;
            if (u < min_u) min_u = u;
            if (u > max_u) max_u = u;
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        const float rw = max_u - min_u;
        const float rh = max_v - min_v;
        const float area = rw * rh;
        if (area < best_area) {
            best_area = area;
            best_w = rw;
            best_h = rh;
            best_q[0] = (pt2f_t){ min_u * ux + min_v * vx, min_u * uy + min_v * vy };
            best_q[1] = (pt2f_t){ max_u * ux + min_v * vx, max_u * uy + min_v * vy };
            best_q[2] = (pt2f_t){ max_u * ux + max_v * vx, max_u * uy + max_v * vy };
            best_q[3] = (pt2f_t){ min_u * ux + max_v * vx, min_u * uy + max_v * vy };
        }
    }
    memcpy(out_quad, best_q, sizeof(best_q));
    *out_w = best_w;
    *out_h = best_h;
}

/* Order quad corners clockwise: TL, TR, BR, BL (matching text_lines.py _mini_box) */
static void order_quad_cw(pt2f_t q[4]) {
    /* Sort by x ascending */
    for (int i = 1; i < 4; i++) {
        pt2f_t key = q[i];
        int j = i - 1;
        while (j >= 0 && q[j].x > key.x) { q[j + 1] = q[j]; j--; }
        q[j + 1] = key;
    }
    pt2f_t tl = (q[1].y > q[0].y) ? q[0] : q[1];
    pt2f_t bl = (q[1].y > q[0].y) ? q[1] : q[0];
    pt2f_t tr = (q[3].y > q[2].y) ? q[2] : q[3];
    pt2f_t br = (q[3].y > q[2].y) ? q[3] : q[2];
    q[0] = tl; q[1] = tr; q[2] = br; q[3] = bl;
}

/* Exact mean probability inside convex quad (matching cv2.fillPoly + cv2.mean) */
static float quad_mean_score(const float *prob, uint32_t w, uint32_t h, const pt2f_t q[4]) {
    float minx = q[0].x, maxx = q[0].x, miny = q[0].y, maxy = q[0].y;
    for (int i = 1; i < 4; i++) {
        if (q[i].x < minx) minx = q[i].x;
        if (q[i].x > maxx) maxx = q[i].x;
        if (q[i].y < miny) miny = q[i].y;
        if (q[i].y > maxy) maxy = q[i].y;
    }
    int32_t x0 = (int32_t)floorf(minx); if (x0 < 0) x0 = 0; if (x0 >= (int32_t)w) x0 = (int32_t)w - 1;
    int32_t x1 = (int32_t)ceilf(maxx);  if (x1 < 0) x1 = 0; if (x1 >= (int32_t)w) x1 = (int32_t)w - 1;
    int32_t y0 = (int32_t)floorf(miny); if (y0 < 0) y0 = 0; if (y0 >= (int32_t)h) y0 = (int32_t)h - 1;
    int32_t y1 = (int32_t)ceilf(maxy);  if (y1 < 0) y1 = 0; if (y1 >= (int32_t)h) y1 = (int32_t)h - 1;

    /* Determine winding sign of quad */
    float signed_area = 0.0f;
    for (int i = 0; i < 4; i++) {
        const pt2f_t a = q[i], b = q[(i + 1) & 3];
        signed_area += (a.x * b.y - b.x * a.y);
    }
    const float sgn = (signed_area >= 0.0f) ? 1.0f : -1.0f;

    double sum = 0.0;
    uint64_t cnt = 0ULL;
    for (int32_t y = y0; y <= y1; y++) {
        for (int32_t x = x0; x <= x1; x++) {
            const pt2f_t p = { (float)x, (float)y };
            bool inside = true;
            for (int e = 0; e < 4; e++) {
                if (sgn * cross2(q[e], q[(e + 1) & 3], p) < -1e-4f) {
                    inside = false;
                    break;
                }
            }
            if (inside) {
                sum += (double)prob[(size_t)y * w + (size_t)x];
                cnt++;
            }
        }
    }
    return (cnt > 0ULL) ? (float)(sum / (double)cnt) : 0.0f;
}

/* Exact outward offset of a rectangle by `distance = area * ratio / perimeter`.
 * For an oriented rectangle, pyclipper JT_ROUND offset followed by minAreaRect
 * simply expands BOTH width and height symmetrically by `2 * distance` along
 * the rectangle's own orthogonal axes! */
static void unclip_rect_quad(const pt2f_t q_in[4], float unclip_ratio,
                             pt2f_t q_out[4], float *out_short_side) {
    /* Edge vectors along width (0->1) and height (0->3) */
    const float wx = q_in[1].x - q_in[0].x;
    const float wy = q_in[1].y - q_in[0].y;
    const float hx = q_in[3].x - q_in[0].x;
    const float hy = q_in[3].y - q_in[0].y;
    const float wlen = hypotf(wx, wy);
    const float hlen = hypotf(hx, hy);
    const float perim = 2.0f * (wlen + hlen);
    if (perim < 1e-6f || wlen < 1e-6f || hlen < 1e-6f) {
        memcpy(q_out, q_in, 4u * sizeof(pt2f_t));
        *out_short_side = (wlen < hlen) ? wlen : hlen;
        return;
    }
    const float dist = (wlen * hlen) * unclip_ratio / perim;
    const float ux = (wx / wlen) * dist, uy = (wy / wlen) * dist;
    const float vx = (hx / hlen) * dist, vy = (hy / hlen) * dist;

    q_out[0] = (pt2f_t){ q_in[0].x - ux - vx, q_in[0].y - uy - vy };
    q_out[1] = (pt2f_t){ q_in[1].x + ux - vx, q_in[1].y + uy - vy };
    q_out[2] = (pt2f_t){ q_in[2].x + ux + vx, q_in[2].y + uy + vy };
    q_out[3] = (pt2f_t){ q_in[3].x - ux + vx, q_in[3].y - uy + vy };

    const float nw = wlen + 2.0f * dist;
    const float nh = hlen + 2.0f * dist;
    *out_short_side = (nw < nh) ? nw : nh;
}

int q4_ocr_db_boxes_from_map(const float *prob,
                             uint32_t map_w,
                             uint32_t map_h,
                             uint32_t orig_w,
                             uint32_t orig_h,
                             const q4_ocr_db_settings_t *settings,
                             q4_ocr_box_t **out_boxes,
                             uint32_t *out_n_boxes) {
    if (out_boxes)   *out_boxes   = NULL;
    if (out_n_boxes) *out_n_boxes = 0u;
    if (!prob || map_w == 0u || map_h == 0u || orig_w == 0u || orig_h == 0u ||
        !out_boxes || !out_n_boxes) {
        return Q4_OCR_ERR_ARG;
    }

    q4_ocr_db_settings_t def;
    q4_ocr_db_settings_default(&def);
    const q4_ocr_db_settings_t *s = settings ? settings : &def;

    const size_t n = (size_t)map_w * map_h;
    uint8_t  *vis = (uint8_t *)calloc(n, 1u);
    uint32_t *q   = (uint32_t *)malloc(n * sizeof(uint32_t));
    pt2f_t   *pts = (pt2f_t *)malloc(n * sizeof(pt2f_t));
    pt2f_t   *hul = (pt2f_t *)malloc((n + 2u) * sizeof(pt2f_t));
    if (!vis || !q || !pts || !hul) {
        free(vis); free(q); free(pts); free(hul);
        return Q4_OCR_ERR_OOM;
    }

    uint32_t cap = 64u, nb = 0u, cand = 0u;
    q4_ocr_box_t *boxes = (q4_ocr_box_t *)malloc((size_t)cap * sizeof(q4_ocr_box_t));
    if (!boxes) { free(vis); free(q); free(pts); free(hul); return Q4_OCR_ERR_OOM; }

    const float sx = (float)orig_w / (float)map_w;
    const float sy = (float)orig_h / (float)map_h;
    static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

    for (size_t i = 0u; i < n && cand < s->max_candidates; i++) {
        if (vis[i] || prob[i] <= s->threshold) continue;
        cand++;

        /* 8-connected BFS collecting boundary pixels (faster hull!) */
        size_t head = 0u, tail = 0u;
        uint32_t n_bpts = 0u;
        q[tail++] = (uint32_t)i;
        vis[i]    = 1u;

        while (head < tail) {
            const uint32_t cur = q[head++];
            const uint32_t cy  = cur / map_w;
            const uint32_t cx  = cur % map_w;
            bool is_edge = (cx == 0u || cy == 0u || cx + 1u == map_w || cy + 1u == map_h);
            for (int d = 0; d < 8; d++) {
                const int nx = (int)cx + dx[d];
                const int ny = (int)cy + dy[d];
                if (nx < 0 || ny < 0 || nx >= (int)map_w || ny >= (int)map_h) continue;
                const size_t ni = (size_t)ny * map_w + (size_t)nx;
                if (prob[ni] > s->threshold) {
                    if (!vis[ni]) {
                        vis[ni] = 1u;
                        q[tail++] = (uint32_t)ni;
                    }
                } else {
                    is_edge = true;
                }
            }
            if (is_edge) {
                pts[n_bpts].x = (float)cx;
                pts[n_bpts].y = (float)cy;
                n_bpts++;
            }
        }

        if (tail < 4u || n_bpts < 3u) continue;
        const uint32_t nh = convex_hull(pts, n_bpts, hul);
        pt2f_t quad[4];
        float rw = 0.0f, rh = 0.0f;
        min_area_rect_hull(hul, nh, quad, &rw, &rh);
        const float short_side = (rw < rh) ? rw : rh;
        if (short_side < s->min_size) continue;

        order_quad_cw(quad);
        if (quad_mean_score(prob, map_w, map_h, quad) < s->box_threshold) continue;

        pt2f_t exp_q[4];
        float exp_short = 0.0f;
        unclip_rect_quad(quad, s->unclip_ratio, exp_q, &exp_short);
        if (exp_short < s->min_size + 2.0f) continue;

        float bx0 = 1e30f, by0 = 1e30f, bx1 = -1e30f, by1 = -1e30f;
        for (int k = 0; k < 4; k++) {
            float px = rintf(exp_q[k].x * sx);
            float py = rintf(exp_q[k].y * sy);
            if (px < 0.0f) px = 0.0f;
            if (px > (float)orig_w) px = (float)orig_w;
            if (py < 0.0f) py = 0.0f;
            if (py > (float)orig_h) py = (float)orig_h;
            if (px < bx0) bx0 = px;
            if (px > bx1) bx1 = px;
            if (py < by0) by0 = py;
            if (py > by1) by1 = py;
        }
        if (bx1 - bx0 < 2.0f || by1 - by0 < 2.0f) continue;

        if (nb == cap) {
            cap *= 2u;
            q4_ocr_box_t *nbuf = (q4_ocr_box_t *)realloc(boxes, (size_t)cap * sizeof(q4_ocr_box_t));
            if (!nbuf) { free(boxes); free(vis); free(q); free(pts); free(hul); return Q4_OCR_ERR_OOM; }
            boxes = nbuf;
        }
        boxes[nb++] = (q4_ocr_box_t){ bx0, by0, bx1, by1 };
    }

    free(vis); free(q); free(pts); free(hul);
    *out_boxes   = boxes;
    *out_n_boxes = nb;
    return Q4_OCR_OK;
}
