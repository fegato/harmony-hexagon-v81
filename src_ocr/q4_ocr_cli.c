/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_cli.c — Standalone CLI & Benchmark Runner for Bare-Metal Waraqa v1 OCR
 *
 * Usage:
 *   q4-ocr --model waraqa_v1_q8.q4ocr --image page.png [--threads 4] [--runs 3]
 *          [--line] [--no-orient] [--json]
 */

#include "q4_ocr.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model <waraqa_v1_q8.q4ocr> --image <file.png> [options]\n"
            "  --threads <N>   Worker threads (default 4, 1..8)\n"
            "  --runs <N>      Benchmark iterations (default 1)\n"
            "  --line          Recognize single cropped line instead of full page\n"
            "  --no-orient     Disable 90/270-degree auto-orientation\n"
            "  --json          Print JSON output (matching JNI contract)\n",
            prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *image_path = NULL;
    int32_t     threads    = 4;
    int32_t     runs       = 1;
    bool        line_mode  = false;
    bool        auto_ori   = true;
    bool        json_out   = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) {
            image_path = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = (int32_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = (int32_t)atoi(argv[++i]);
            if (runs < 1) runs = 1;
        } else if (strcmp(argv[i], "--line") == 0) {
            line_mode = true;
        } else if (strcmp(argv[i], "--no-orient") == 0) {
            auto_ori = false;
        } else if (strcmp(argv[i], "--json") == 0) {
            json_out = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!model_path || !image_path) {
        print_usage(argv[0]);
        return 2;
    }

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    int rc = q4_ocr_decode_png_file(image_path, &rgba, &w, &h);
    if (rc != Q4_OCR_OK || !rgba) {
        fprintf(stderr, "[q4-ocr] failed to decode PNG '%s' (rc=%d)\n", image_path, rc);
        return 1;
    }

    const uint64_t ti0 = q4_ocr_now_ns();
    q4_ocr_engine_t *eng = NULL;
    rc = q4_ocr_init(model_path, threads, &eng);
    const double init_ms = (double)(q4_ocr_now_ns() - ti0) * 1e-6;
    if (rc != Q4_OCR_OK || !eng) {
        fprintf(stderr, "[q4-ocr] failed to load '%s' (rc=%d)\n", model_path, rc);
        free(rgba);
        return 1;
    }

    q4_ocr_profile_t prof;
    q4_ocr_get_last_profile(eng, &prof);
    fprintf(stderr,
            "[q4-ocr] loaded '%s' in %.2f ms (sha=%.2f pack=%.2f backend=%s threads=%d image=%ux%u)\n",
            model_path, init_ms, prof.init_sha_ms, prof.init_pack_ms,
            q4_ocr_backend_name(q4_ocr_detect_cpu_backend()),
            threads, w, h);

    if (line_mode) {
        q4_ocr_line_result_t res;
        memset(&res, 0, sizeof(res));
        double elapsed = 0.0, best_ms = 1e30;
        for (int r = 0; r < runs; r++) {
            q4_ocr_line_result_free(&res);
            rc = q4_ocr_recognize_line_rgba(eng, rgba, w, h, &res, &elapsed);
            if (rc != Q4_OCR_OK) break;
            if (elapsed < best_ms) best_ms = elapsed;
        }
        if (rc != Q4_OCR_OK) {
            fprintf(stderr, "[q4-ocr] recognize_line failed (rc=%d)\n", rc);
        } else if (json_out) {
            char *js = q4_ocr_format_line_json(&res, elapsed,
                                               q4_ocr_backend_name(q4_ocr_detect_cpu_backend()));
            if (js) { printf("%s\n", js); free(js); }
        } else {
            fprintf(stderr, "[q4-ocr] line_ms=%.2f (best=%.2f) conf=%.4f\n",
                    elapsed, best_ms, res.conf);
            printf("%s\n", res.text ? res.text : "");
        }
        q4_ocr_line_result_free(&res);
    } else {
        q4_ocr_page_result_t page;
        memset(&page, 0, sizeof(page));
        double best_ms = 1e30;
        for (int r = 0; r < runs; r++) {
            q4_ocr_page_result_free(&page);
            rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, auto_ori, &page);
            if (rc != Q4_OCR_OK) break;
            if (page.elapsed_ms < best_ms) best_ms = page.elapsed_ms;
        }
        if (rc != Q4_OCR_OK) {
            fprintf(stderr, "[q4-ocr] recognize_page failed (rc=%d)\n", rc);
        } else if (json_out) {
            char *js = q4_ocr_format_page_json(&page);
            if (js) { printf("%s\n", js); free(js); }
        } else {
            q4_ocr_get_last_profile(eng, &prof);
            fprintf(stderr,
                    "[q4-ocr] page_ms=%.2f (best=%.2f) db_ms=%.2f db_post_ms=%.2f cc_ms=%.2f "
                    "stem_ms=%.2f xformer_ms=%.2f n_lines=%u rot=%d backend=%s\n",
                    page.elapsed_ms, best_ms, prof.db_ms, prof.db_post_ms, prof.cc_ms,
                    prof.stem_ms, prof.xformer_ms, page.n_lines, page.rotation,
                    page.backend ? page.backend : "unknown");
            printf("%s\n", page.text ? page.text : "");
        }
        q4_ocr_page_result_free(&page);
    }

    q4_ocr_destroy(eng);
    free(rgba);
    return (rc == Q4_OCR_OK) ? 0 : 1;
}
