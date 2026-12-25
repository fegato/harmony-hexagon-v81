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

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model <waraqa_v1_q8.q4ocr> --image <file.png> [options]\n"
            "  --threads <N>        Worker threads (default 4, 1..8)\n"
            "  --runs <N>           Benchmark iterations (default 1)\n"
            "  --line               Recognize single cropped line instead of full page\n"
            "  --no-orient          Disable 90/180/270-degree auto-orientation\n"
            "  --dsp                Prefer Hexagon v81/v79 HMX Reader regardless of line count\n"
            "  --no-dsp             Disable Hexagon HMX Reader (force ARM64 CPU Reader)\n"
            "  --dsp-min-lines <N>  Auto-route Reader to Hexagon HMX when lines >= N (default 4)\n"
            "  --dsp-fp16           Use FP16 FlashAttention on DSP instead of SageAttention INT8 QK\n"
            "  --dsp-lib-dir <dir>  Optional directory containing libq4_img_skel[_v79].so\n"
            "  --uthmani-to-imlai   Opt-in Uthmani -> Imla'i script normalization (default OFF)\n"
            "  --charlm             Opt-in Phase-2 CharLM6 CTC beam search rescorer (default OFF)\n"
            "  --charlm-path <file> Optional standalone Q4CLM601 CharLM6 trailer file (implies --charlm)\n"
            "  --charlm-alpha <f>   CharLM6 shallow-fusion weight (default 0.09, range 0..10)\n"
            "  --charlm-beta <f>    CharLM6 character insertion bonus (default 0.0, range -10..10)\n"
            "  --charlm-beam <N>    CTC prefix beam width (default 8, range 1..32)\n"
            "  --charlm-topk <K>    Top-K non-blank CTC classes per frame (default 8, range 1..32)\n"
            "  --charlm-always      Disable confidence gating when --charlm is enabled\n"
            "  --pdf-out <path.pdf> Export searchable stacked-diacritic Arabic PDF 1.4 (waraqa#26)\n"
            "  --json               Print JSON output (matching JNI contract)\n",
            prog);
}

int main(int argc, char **argv) {
    q4_ocr_cli_cfg_t cfg;
    if (q4_ocr_parse_cli_args(argc, argv, &cfg) != Q4_OCR_OK) {
        fprintf(stderr, "Invalid command-line argument\n");
        print_usage(argv[0]);
        return 2;
    }
    if (cfg.show_help) {
        print_usage(argv[0]);
        return 0;
    }
    if (!cfg.model_path || !cfg.image_path) {
        print_usage(argv[0]);
        return 2;
    }

    /* Read raw image file bytes so we support PNG & baseline JPEG (+ lossless JPEG PDF passthrough!) */
    uint8_t *file_bytes = NULL;
    size_t   file_len   = 0u;
    {
        FILE *fp = fopen(cfg.image_path, "rb");
        if (!fp) {
            fprintf(stderr, "[q4-ocr] failed to open '%s'\n", cfg.image_path);
            return 1;
        }
        if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 1; }
        long fsz = ftell(fp);
        if (fsz <= 0 || fsz > (long)(128L * 1024L * 1024L)) { fclose(fp); return 1; }
        if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return 1; }
        file_bytes = (uint8_t *)malloc((size_t)fsz);
        if (!file_bytes) { fclose(fp); return 1; }
        file_len = fread(file_bytes, 1u, (size_t)fsz, fp);
        fclose(fp);
        if (file_len != (size_t)fsz) { free(file_bytes); return 1; }
    }

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    bool input_is_jpeg = (file_len >= 4u && file_bytes[0] == 0xFFu && file_bytes[1] == 0xD8u);
    int rc = input_is_jpeg
           ? q4_ocr_decode_jpeg_mem(file_bytes, file_len, &rgba, &w, &h)
           : q4_ocr_decode_png_mem(file_bytes, file_len, &rgba, &w, &h);
    if (rc != Q4_OCR_OK || !rgba) {
        fprintf(stderr, "[q4-ocr] failed to decode image '%s' (rc=%d)\n", cfg.image_path, rc);
        free(file_bytes);
        free(rgba);
        return 1;
    }

    q4_ocr_opts_t opts;
    q4_ocr_opts_default(&opts);
    opts.num_threads       = cfg.threads;
    opts.dsp_mode          = cfg.dsp_mode;
    opts.dsp_min_lines     = cfg.dsp_min_lines;
    opts.dsp_use_fp16_attn = cfg.dsp_use_fp16_attn;
    opts.dsp_lib_dir       = cfg.dsp_lib_dir;
    opts.normalize_uthmani = cfg.normalize_uthmani;
    opts.enable_charlm     = cfg.enable_charlm;
    opts.charlm_path       = cfg.charlm_path;
    opts.charlm_alpha      = cfg.charlm_alpha;
    opts.charlm_beta       = cfg.charlm_beta;
    opts.charlm_beam_width = cfg.charlm_beam_width;
    opts.charlm_top_k      = cfg.charlm_top_k;
    if (cfg.charlm_always) {
        opts.charlm_conf_mean_thr = 1.0f;
        opts.charlm_conf_min_thr  = 1.0f;
    }

    const uint64_t ti0 = q4_ocr_now_ns();
    q4_ocr_engine_t *eng = NULL;
    rc = q4_ocr_init_ex(cfg.model_path, &opts, &eng);
    const double init_ms = (double)(q4_ocr_now_ns() - ti0) * 1e-6;
    if (rc != Q4_OCR_OK || !eng) {
        fprintf(stderr, "[q4-ocr] failed to load '%s' (rc=%d)\n", cfg.model_path, rc);
        free(file_bytes);
        free(rgba);
        return 1;
    }

    q4_ocr_profile_t prof;
    q4_ocr_stats_t   stats;
    q4_ocr_get_last_profile(eng, &prof);
    fprintf(stderr,
            "[q4-ocr] loaded '%s' in %.2f ms (sha=%.2f pack=%.2f cpu=%s threads=%d dsp_mode=%d min_lines=%u image=%ux%u)\n",
            cfg.model_path, init_ms, prof.init_sha_ms, prof.init_pack_ms,
            q4_ocr_backend_name(q4_ocr_detect_cpu_backend()),
            cfg.threads, (int)cfg.dsp_mode, cfg.dsp_min_lines, w, h);

    if (cfg.line_mode) {
        q4_ocr_line_result_t res;
        memset(&res, 0, sizeof(res));
        double elapsed = 0.0, best_ms = 1e30;
        for (int r = 0; r < cfg.runs; r++) {
            q4_ocr_line_result_free(&res);
            rc = q4_ocr_recognize_line_rgba(eng, rgba, w, h, &res, &elapsed);
            if (rc != Q4_OCR_OK) break;
            if (elapsed < best_ms) best_ms = elapsed;
        }
        q4_ocr_get_last_stats(eng, &stats);
        if (rc != Q4_OCR_OK) {
            fprintf(stderr, "[q4-ocr] recognize_line failed (rc=%d)\n", rc);
        } else if (cfg.json_out) {
            char *js = q4_ocr_format_line_json(&res, elapsed,
                                               stats.read_backend ? stats.read_backend
                                                                  : q4_ocr_backend_name(q4_ocr_detect_cpu_backend()));
            if (js) { printf("%s\n", js); free(js); }
        } else {
            fprintf(stderr,
                    "[q4-ocr] line_ms=%.2f (best=%.2f) read_ms=%.2f conf=%.4f read_backend=%s dsp_pcycles=%llu\n",
                    elapsed, best_ms, stats.read_ms, res.conf,
                    stats.read_backend ? stats.read_backend : "unknown",
                    (unsigned long long)stats.dsp_pcycles);
            printf("%s\n", res.text ? res.text : "");
        }
        q4_ocr_line_result_free(&res);
    } else {
        q4_ocr_page_result_t page;
        memset(&page, 0, sizeof(page));
        double best_ms = 1e30;
        for (int r = 0; r < cfg.runs; r++) {
            q4_ocr_page_result_free(&page);
            rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, cfg.auto_orient, &page);
            if (rc != Q4_OCR_OK) break;
            if (page.elapsed_ms < best_ms) best_ms = page.elapsed_ms;
        }
        q4_ocr_get_last_profile(eng, &prof);
        q4_ocr_get_last_stats(eng, &stats);
        if (rc != Q4_OCR_OK) {
            fprintf(stderr, "[q4-ocr] recognize_page failed (rc=%d)\n", rc);
        } else {
            if (cfg.pdf_out_path && cfg.pdf_out_path[0]) {
                int prc = input_is_jpeg
                        ? q4_ocr_export_searchable_pdf(&page, file_bytes, file_len,
                                                       (int)w, (int)h, cfg.pdf_out_path)
                        : q4_ocr_export_searchable_pdf(&page, rgba, (size_t)w * (size_t)h * 4u,
                                                       (int)w, (int)h, cfg.pdf_out_path);
                if (prc != Q4_OCR_OK) {
                    fprintf(stderr, "[q4-ocr] PDF export failed '%s' (rc=%d)\n",
                            cfg.pdf_out_path, prc);
                    rc = prc;
                } else {
                    fprintf(stderr, "[q4-ocr] exported searchable PDF -> %s\n", cfg.pdf_out_path);
                }
            }
            if (cfg.json_out) {
                char *js = q4_ocr_format_page_json(&page);
                if (js) { printf("%s\n", js); free(js); }
            } else {
                fprintf(stderr,
                        "[q4-ocr] page_ms=%.2f (best=%.2f) detect_ms=%.2f read_ms=%.2f "
                        "(db=%.2f db_post=%.2f cc=%.2f stem=%.2f xformer=%.2f) "
                        "n_lines=%u rot=%d read_backend=%s dsp_pcycles=%llu dsp_buckets=%u fallbacks=%u\n",
                        page.elapsed_ms, best_ms, stats.detect_ms, stats.read_ms,
                        prof.db_ms, prof.db_post_ms, prof.cc_ms, prof.stem_ms, prof.xformer_ms,
                        page.n_lines, page.rotation,
                        stats.read_backend ? stats.read_backend : "unknown",
                        (unsigned long long)stats.dsp_pcycles,
                        stats.n_dsp_buckets, stats.n_dsp_fallbacks);
                printf("%s\n", page.text ? page.text : "");
            }
        }
        q4_ocr_page_result_free(&page);
    }

    q4_ocr_destroy(eng);
    free(file_bytes);
    free(rgba);
    return (rc == Q4_OCR_OK) ? 0 : 1;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
