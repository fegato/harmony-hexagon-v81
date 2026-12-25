/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_cli.c — Standalone CLI & Benchmark Runner for Harmony Bare-Metal OCR
 *
 * Auto-dispatches on container magic:
 *   - Q4VLOCR v1 ("Q4VO", .q4vlocr / .q4vo): Nuqta-Arabic-OCR-0.8B, OvisOCR3,
 *     LightOnOCR-3-0.8B with lazy 0-byte ViT unmap & automatic 15-line Mushaf
 *     vertical strip-tiling (height > 1.35 * width or --tile-mushaf).
 *   - Legacy Waraqa v1 ("Q4OCR001", .q4ocr): ARM64 I8MM/SDOT + optional Hexagon HMX.
 *
 * Usage:
 *   q4-ocr --model <model.q4vlocr|waraqa.q4ocr> --image <page.png|jpg|rgba>
 *          [--tile-mushaf] [--auto-tile|--no-auto-tile] [--max-tokens 1024]
 *          [--verify-crc32] [--rgba-size WxH] [--threads 4] [--runs 1]
 *          [--pdf-out out.pdf] [--json] [--bench]
 */

#include "q4_ocr.h"
#include "q4_vlocr.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static uint32_t cli_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) | ((uint32_t)p[3] << 24u);
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model <model.q4vlocr|waraqa.q4ocr> --image <file.png|jpg|rgba> [options]\n"
            "  --threads <N>        Worker threads (default 4, 1..8)\n"
            "  --runs <N>           Benchmark iterations (default 1)\n"
            "  --bench              Print benchmark latency, throughput & RSS summary to stderr\n"
            "  --json               Print structured JSON output (matching JNI contract)\n"
            "  --pdf-out <path.pdf> Export searchable stacked-diacritic Arabic PDF 1.4\n"
            "  --uthmani-to-imlai   Opt-in Uthmani -> Imla'i script normalization (default OFF)\n"
            "  --rgba-size <WxH>    Dimensions for raw headerless .rgba image input\n"
            "  --width <W>          Width for raw headerless .rgba image input\n"
            "  --height <H>         Height for raw headerless .rgba image input\n"
            "\nQ4VLOCR v1 (\"Q4VO\" — Nuqta-0.8B / OvisOCR3 / LightOnOCR-3) options:\n"
            "  --tile-mushaf        Force Mushaf vertical strip-tiling (15-line Uthmani mode)\n"
            "  --auto-tile          Auto-tile tall pages when height > 1.35 * width (default ON)\n"
            "  --no-auto-tile       Disable automatic tall-page strip-tiling\n"
            "  --max-tokens <N>     Maximum generated tokens per pass/strip (default 1024, 1..32768)\n"
            "  --verify-crc32       Enforce per-tensor IEEE CRC32 check on open (fail-closed)\n"
            "  --max-pixels <N>     Override ViT img_max_pixels budget\n"
            "  --max-ctx <N>        Override LLM max_context_len\n"
            "\nLegacy Waraqa v1 (\"Q4OCR001\") options:\n"
            "  --line               Recognize single cropped line instead of full page\n"
            "  --no-orient          Disable 90/180/270-degree auto-orientation\n"
            "  --dsp                Prefer Hexagon v81/v79 HMX Reader regardless of line count\n"
            "  --no-dsp             Disable Hexagon HMX Reader (force ARM64 CPU Reader)\n"
            "  --dsp-min-lines <N>  Auto-route Reader to Hexagon HMX when lines >= N (default 4)\n"
            "  --dsp-fp16           Use FP16 FlashAttention on DSP instead of SageAttention INT8 QK\n"
            "  --dsp-lib-dir <dir>  Optional directory containing libq4_img_skel[_v79].so\n"
            "  --charlm             Opt-in Phase-2 CharLM6 CTC beam search rescorer (default OFF)\n"
            "  --charlm-path <file> Optional standalone Q4CLM601 CharLM6 trailer file (implies --charlm)\n"
            "  --charlm-alpha <f>   CharLM6 shallow-fusion weight (default 0.09, range 0..10)\n"
            "  --charlm-beta <f>    CharLM6 character insertion bonus (default 0.0, range -10..10)\n"
            "  --charlm-beam <N>    CTC prefix beam width (default 8, range 1..32)\n"
            "  --charlm-topk <K>    Top-K non-blank CTC classes per frame (default 8, range 1..32)\n"
            "  --charlm-always      Disable confidence gating when --charlm is enabled\n",
            prog);
}

static int decode_cli_image(const uint8_t *file_bytes,
                            size_t file_len,
                            const q4_ocr_cli_cfg_t *cfg,
                            uint8_t **out_rgba,
                            uint32_t *out_w,
                            uint32_t *out_h,
                            bool *out_is_jpeg) {
    static const uint8_t k_png_sig[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
    *out_rgba    = NULL;
    *out_w       = 0u;
    *out_h       = 0u;
    *out_is_jpeg = false;

    if (!file_bytes || file_len == 0u || !cfg) return Q4_OCR_ERR_ARG;

    /* 1. Explicit raw headerless .rgba (--rgba-size WxH or --width/--height) MUST win
     * before magic sniffing so parchment #FFD8xx or ASCII "RGBA" top-left pixels are
     * never misclassified as JPEG or headered RGBA! */
    if (cfg->rgba_width > 0u && cfg->rgba_height > 0u) {
        uint64_t need = 0ULL;
        if (!q4_vlocr_validate_rgba_dims((int64_t)cfg->rgba_width, (int64_t)cfg->rgba_height,
                                         (int64_t)file_len, 8192u, &need)) {
            return Q4_OCR_ERR_FORMAT;
        }
        uint8_t *buf = (uint8_t *)malloc((size_t)need);
        if (!buf) return Q4_OCR_ERR_OOM;
        memcpy(buf, file_bytes, (size_t)need);
        *out_rgba = buf;
        *out_w    = cfg->rgba_width;
        *out_h    = cfg->rgba_height;
        return Q4_OCR_OK;
    }

    /* 2. PNG */
    if (file_len >= 8u && memcmp(file_bytes, k_png_sig, 8u) == 0) {
        return q4_ocr_decode_png_mem(file_bytes, file_len, out_rgba, out_w, out_h);
    }

    /* 3. JPEG */
    if (file_len >= 4u && file_bytes[0] == 0xFFu && file_bytes[1] == 0xD8u) {
        *out_is_jpeg = true;
        return q4_ocr_decode_jpeg_mem(file_bytes, file_len, out_rgba, out_w, out_h);
    }

    /* 4. Self-describing "RGBA" headered file: "RGBA" + u32_le w + u32_le h + raw RGBA bytes */
    if (file_len >= 12u && memcmp(file_bytes, "RGBA", 4u) == 0) {
        const uint32_t rw = cli_rd_u32_le(file_bytes + 4u);
        const uint32_t rh = cli_rd_u32_le(file_bytes + 8u);
        uint64_t need = 0ULL;
        if (q4_vlocr_validate_rgba_dims((int64_t)rw, (int64_t)rh,
                                        (int64_t)(file_len - 12u), 8192u, &need)) {
            uint8_t *buf = (uint8_t *)malloc((size_t)need);
            if (!buf) return Q4_OCR_ERR_OOM;
            memcpy(buf, file_bytes + 12u, (size_t)need);
            *out_rgba = buf;
            *out_w    = rw;
            *out_h    = rh;
            return Q4_OCR_OK;
        }
        return Q4_OCR_ERR_FORMAT;
    }

    return Q4_OCR_ERR_FORMAT;
}

static int run_vlocr_cli(const q4_ocr_cli_cfg_t *cfg,
                         const uint8_t *file_bytes,
                         size_t file_len,
                         bool input_is_jpeg,
                         const uint8_t *rgba,
                         uint32_t w,
                         uint32_t h) {
    q4_vlocr_opts_t vopts;
    q4_vlocr_opts_default(&vopts);
    vopts.num_threads         = (cfg->threads > 0) ? (uint32_t)cfg->threads : 0u;
    vopts.max_context_len     = cfg->max_ctx;
    vopts.img_max_pixels      = cfg->max_pixels;
    vopts.verify_sha256       = true;
    vopts.verify_tensor_crc32 = cfg->verify_crc32;

    const uint64_t ti0 = q4_ocr_now_ns();
    q4_vlocr_engine_t *eng = NULL;
    int rc = q4_vlocr_open(cfg->model_path, &vopts, &eng);
    const double init_ms = (double)(q4_ocr_now_ns() - ti0) * 1e-6;
    if (rc != Q4_VLOCR_OK || !eng) {
        fprintf(stderr, "[q4-ocr] failed to open Q4VLOCR '%s' (rc=%d)\n", cfg->model_path, rc);
        return 1;
    }

    q4_vlocr_header_t hdr;
    q4_vlocr_get_header(eng, &hdr);
    if (cfg->max_pixels > 0u) {
        hdr.img_max_pixels = cfg->max_pixels;
    }
    q4_vlocr_stats_t open_st;
    q4_vlocr_get_stats(eng, &open_st);

    const bool auto_tall = cfg->auto_tile && !cfg->line_mode && q4_vlocr_should_auto_tile(w, h);
    const bool use_tiled = cfg->tile_mushaf || auto_tall;

    q4_vlocr_strip_opts_t sopts;
    q4_vlocr_strip_opts_for_page(&hdr, w, h, cfg->tile_mushaf, 0u, &sopts);

    q4_vlocr_gen_opts_t gopts;
    q4_vlocr_gen_opts_default(&gopts);
    if (cfg->max_tokens > 0u) gopts.max_new_tokens = cfg->max_tokens;

    fprintf(stderr,
            "[q4-ocr] loaded Q4VLOCR '%s' in %.2f ms (family=%s arch=%.32s layers=%u[%uGDN+%uGQA] "
            "vit_rss=%lluB llm_map=%.2fMiB sha256=%d crc32=%d image=%ux%u mode=%s)\n",
            cfg->model_path, init_ms, q4_vlocr_family_name(hdr.model_family), hdr.arch_name,
            (unsigned int)hdr.llm_num_layers,
            (unsigned int)open_st.gdn_layers,
            (unsigned int)open_st.gqa_layers,
            (unsigned long long)open_st.vit_mapped_bytes,
            (double)open_st.llm_mapped_bytes / (1024.0 * 1024.0),
            open_st.sha256_verified ? 1 : 0,
            cfg->verify_crc32 ? 1 : 0,
            (unsigned int)w, (unsigned int)h,
            use_tiled ? "mushaf-tiled" : "single-pass");

    q4_vlocr_result_t res;
    memset(&res, 0, sizeof(res));
    double last_ms = 0.0;
    double best_ms = 1e30;
    double sum_ms  = 0.0;

    for (int r = 0; r < cfg->runs; r++) {
        q4_vlocr_result_free(&res);
        const uint64_t tr0 = q4_ocr_now_ns();
        rc = use_tiled
           ? q4_vlocr_recognize_tiled_rgba(eng, rgba, w, h, &sopts,
                                           NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &res)
           : q4_vlocr_recognize_rgba(eng, rgba, w, h,
                                     NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &res);
        last_ms = (double)(q4_ocr_now_ns() - tr0) * 1e-6;
        if (rc != Q4_VLOCR_OK) break;
        if (last_ms < best_ms) best_ms = last_ms;
        sum_ms += last_ms;
    }

    if (rc != Q4_VLOCR_OK) {
        fprintf(stderr, "[q4-ocr] Q4VLOCR recognize failed (rc=%d)\n", rc);
        q4_vlocr_result_free(&res);
        q4_vlocr_close(eng);
        return 1;
    }

    /* Preserve NFC-safe Uthmani verbatim by default; normalize ONLY if explicitly requested */
    if (cfg->normalize_uthmani && res.text && res.text[0]) {
        char *norm = q4_ocr_normalize_uthmani_to_imlai(res.text);
        if (norm) {
            free(res.text);
            res.text = norm;
        }
    }

    if (cfg->pdf_out_path && cfg->pdf_out_path[0]) {
        const uint8_t *img_ptr = input_is_jpeg ? file_bytes : rgba;
        const size_t   img_len = input_is_jpeg ? file_len : ((size_t)w * (size_t)h * 4u);
        int prc = q4_vlocr_export_searchable_pdf(res.text ? res.text : "",
                                                 img_ptr, img_len,
                                                 (int)w, (int)h, cfg->pdf_out_path);
        if (prc != Q4_OCR_OK) {
            fprintf(stderr, "[q4-ocr] PDF export failed '%s' (rc=%d)\n", cfg->pdf_out_path, prc);
            rc = prc;
        } else {
            fprintf(stderr, "[q4-ocr] exported searchable PDF -> %s\n", cfg->pdf_out_path);
        }
    }

    const uint64_t rss_bytes = q4_vlocr_process_rss_bytes();
    const uint32_t tile_cnt  = (res.stats.n_strips > 0u) ? res.stats.n_strips : 1u;

    if (cfg->bench_mode) {
        const double avg_ms = sum_ms / (double)((cfg->runs > 0) ? cfg->runs : 1);
        const double tok_s  = (res.stats.decode_ms > 0.0)
                            ? ((double)res.n_tokens * 1000.0 / res.stats.decode_ms)
                            : 0.0;
        fprintf(stderr,
                "[q4-ocr] bench runs=%d best_ms=%.2f avg_ms=%.2f vit_ms=%.2f prefill_ms=%.2f "
                "decode_ms=%.2f tokens=%u decode_tok_s=%.2f tiles=%u vit_mapped_bytes=%llu "
                "vit_unmaps=%u rss_mib=%.2f\n",
                cfg->runs, best_ms, avg_ms,
                res.stats.vit_ms, res.stats.prefill_ms, res.stats.decode_ms,
                (unsigned int)res.n_tokens, tok_s,
                (unsigned int)tile_cnt,
                (unsigned long long)res.stats.vit_mapped_bytes,
                (unsigned int)res.stats.vit_unmap_count,
                (double)rss_bytes / (1024.0 * 1024.0));
    }

    if (cfg->json_out) {
        char *js = q4_vlocr_format_result_json(eng, &res, w, h, last_ms);
        if (!js) {
            fprintf(stderr, "[q4-ocr] failed to format Q4VLOCR JSON\n");
            rc = Q4_VLOCR_ERR_OOM;
        } else {
            printf("%s\n", js);
            free(js);
        }
    } else {
        q4_vlocr_uthmani_counts_t uc;
        q4_vlocr_count_uthmani_marks(res.text ? res.text : "", &uc);
        fprintf(stderr,
                "[q4-ocr] vlocr_ms=%.2f (best=%.2f) vit_ms=%.2f prefill_ms=%.2f decode_ms=%.2f "
                "tiles=%u tokens=%u vit_mapped=%lluB vit_unmaps=%u rss_mib=%.2f "
                "uthmani(tashkeel=%u dagger=%u wasla=%u waqf=%u ayah=%u)\n",
                last_ms, best_ms, res.stats.vit_ms, res.stats.prefill_ms, res.stats.decode_ms,
                (unsigned int)tile_cnt, (unsigned int)res.n_tokens,
                (unsigned long long)res.stats.vit_mapped_bytes,
                (unsigned int)res.stats.vit_unmap_count,
                (double)rss_bytes / (1024.0 * 1024.0),
                (unsigned int)uc.tashkeel, (unsigned int)uc.dagger_alif,
                (unsigned int)uc.alif_wasla, (unsigned int)uc.waqf_marks,
                (unsigned int)uc.end_of_ayah);
        printf("%s\n", res.text ? res.text : "");
    }

    q4_vlocr_result_free(&res);
    q4_vlocr_close(eng);
    return (rc == Q4_VLOCR_OK) ? 0 : 1;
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

    /* Read raw image file bytes so we support PNG, baseline JPEG & RGBA (+ lossless JPEG PDF!) */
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
    bool input_is_jpeg = false;
    int rc = decode_cli_image(file_bytes, file_len, &cfg, &rgba, &w, &h, &input_is_jpeg);
    if (rc != Q4_OCR_OK || !rgba) {
        fprintf(stderr, "[q4-ocr] failed to decode image '%s' (rc=%d)\n", cfg.image_path, rc);
        free(file_bytes);
        free(rgba);
        return 1;
    }

    /* Auto-detect Q4VLOCR v1 ("Q4VO") vs legacy Waraqa v1 ("Q4OCR001") magic */
    q4_vlocr_container_kind_t kind = Q4_VLOCR_CONTAINER_UNKNOWN;
    rc = q4_vlocr_probe_file_magic(cfg.model_path, &kind);
    if (rc != Q4_VLOCR_OK) {
        fprintf(stderr, "[q4-ocr] failed to open model '%s' (rc=%d)\n", cfg.model_path, rc);
        free(file_bytes);
        free(rgba);
        return 1;
    }

    if (kind == Q4_VLOCR_CONTAINER_VLOCR) {
        int vrc = run_vlocr_cli(&cfg, file_bytes, file_len, input_is_jpeg, rgba, w, h);
        free(file_bytes);
        free(rgba);
        return vrc;
    }

    if (kind != Q4_VLOCR_CONTAINER_WARAQA) {
        fprintf(stderr, "[q4-ocr] unrecognized model container magic in '%s' (expected Q4VO or Q4OCR001)\n",
                cfg.model_path);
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
