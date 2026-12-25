/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_dsp.c — Hybrid Hexagon v81/v79 HMX FastRPC Bridge & Width-Bucketing
 *                Planner for Bare-Metal Waraqa Arabic OCR Reader.
 *
 * Design:
 *   - Dynamically loads libcdsprpc.so via dlopen() on Android ARM64 (0 vendor
 *     DT_NEEDED, 0 RUNPATH/RPATH, 0 changes to frozen 6 JNI exports!).
 *   - Lazily opens libq4_img_skel.so / libq4_img_skel_v79.so and uploads all
 *     Reader Q8/FP32 weights into a single 128B-aligned 32-bit T1 RPCMEM arena.
 *   - Reuses a growable 32-bit T1 RPCMEM IO+scratch buffer across pages with
 *     exact scratch-size parity to dsp_img/img_ocr_reader.c.
 *   - Handles Q4_OCR_ERR_PREEMPTED (-14) and any DSP unavailability fail-closed
 *     so callers transparently fall back to ARM64 I8MM/SDOT CPU Reader.
 */

#define _GNU_SOURCE
#include "q4_ocr_dsp.h"
#include "q4_img_ocr.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#if defined(__has_include)
#  if __has_include(<linux/dma-buf.h>)
#    include <linux/dma-buf.h>
#    define Q4_OCR_HAVE_DMABUF_IOCTL 1
#  endif
#endif

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
#include "remote.h"
#include "rpcmem.h"
#include "q4_img_dsp.h"
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* Compile-time ABI lock against dsp_img/q4_img_ocr.h */
_Static_assert(sizeof(q4_img_ocr_enc_layer_t) == 256, "256B q4_img_ocr_enc_layer_t");
_Static_assert(sizeof(q4_img_ocr_reader_params_t) == 456, "456B q4_img_ocr_reader_params_t");

/* =========================================================================
 * 1. Exact Scratch Formula & Width-Bucketing Planner (Host + Android)
 * ========================================================================= */

static inline size_t ocr_dsp_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static void ocr_dsp_resolve_stem_c(const uint32_t stem_c_opt[8], uint32_t out_c[8]) {
    static const uint32_t k_def[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    for (uint32_t i = 0u; i < 8u; i++) {
        out_c[i] = (stem_c_opt && stem_c_opt[i] != 0u) ? stem_c_opt[i] : k_def[i];
    }
}

/* Exact 1:1 parity with dsp_img/img_ocr_reader.c:q4_img_ocr_reader_scratch_bytes() */
size_t q4_ocr_dsp_scratch_bytes(uint32_t batch_lines, uint32_t line_height,
                                uint32_t w_pad, uint32_t d_model, uint32_t ffn_dim,
                                const uint32_t stem_c_opt[8]) {
    if (batch_lines == 0u || line_height < 8u || (line_height & 7u) != 0u ||
        w_pad < 4u || (w_pad & 3u) != 0u || d_model == 0u || ffn_dim == 0u) {
        return 0u;
    }
    uint32_t sc[8];
    ocr_dsp_resolve_stem_c(stem_c_opt, sc);

    const uint32_t T  = w_pad >> 2;
    const size_t   BT = (size_t)batch_lines * (size_t)T;
    const uint32_t h1 = line_height >> 1, w1 = w_pad >> 1;
    const uint32_t h2 = line_height >> 2, w2 = w_pad >> 2;
    const uint32_t h3 = line_height >> 3, w3 = w_pad >> 2;
    const size_t   fdim = (size_t)sc[7] * (size_t)h3;

    size_t persist = ocr_dsp_align128(BT * d_model * sizeof(float))
                   + ocr_dsp_align128(BT * d_model * sizeof(float))
                   + ocr_dsp_align128((size_t)9u * d_model * sizeof(float))
                   + ocr_dsp_align128((size_t)d_model * sizeof(float));

    size_t max_fm = (size_t)sc[0] * h1 * w1;
    size_t fm1 = (size_t)sc[1] * h1 * w1; if (fm1 > max_fm) max_fm = fm1;
    size_t fm2 = (size_t)sc[2] * h2 * w2; if (fm2 > max_fm) max_fm = fm2;
    size_t fm3 = (size_t)sc[3] * h2 * w2; if (fm3 > max_fm) max_fm = fm3;
    size_t fm4 = (size_t)sc[4] * h2 * w2; if (fm4 > max_fm) max_fm = fm4;
    size_t fm5 = (size_t)sc[5] * h3 * w3; if (fm5 > max_fm) max_fm = fm5;
    size_t fm6 = (size_t)sc[6] * h3 * w3; if (fm6 > max_fm) max_fm = fm6;
    size_t fm7 = (size_t)sc[7] * h3 * w3; if (fm7 > max_fm) max_fm = fm7;
    const size_t fm_bytes = ocr_dsp_align128(max_fm * sizeof(float));

    size_t w_nhwc_bytes = ocr_dsp_align128((size_t)9u * ((sc[0] + 31u) & ~31u) * sizeof(float));
    for (uint32_t i = 1u; i < 8u; i++) {
        const uint32_t c_in     = sc[i - 1u];
        const uint32_t c_out    = sc[i];
        const uint32_t n_pad64  = (c_out + 63u) & ~63u;
        const uint32_t k_pad128 = (c_in * 9u + 127u) & ~127u;
        w_nhwc_bytes += ocr_dsp_align128((size_t)n_pad64 * (size_t)k_pad128);
    }
    const size_t phase_a = ocr_dsp_align128(BT * fdim * sizeof(float))
                         + 2u * fm_bytes + w_nhwc_bytes;

    const size_t qkv_bytes = 3u * ocr_dsp_align128(BT * d_model * sizeof(float));
    const size_t ff_bytes  = ocr_dsp_align128(BT * ffn_dim * sizeof(float));
    const size_t phase_b   = (qkv_bytes > ff_bytes) ? qkv_bytes : ff_bytes;

    return persist + ((phase_a > phase_b) ? phase_a : phase_b) + 1024u;
}

bool q4_ocr_dsp_plan_io_layout(uint32_t batch_lines,
                               uint32_t line_height,
                               uint32_t w_pad,
                               uint32_t d_model,
                               uint32_t ffn_dim,
                               uint32_t n_classes,
                               const uint32_t stem_c_opt[8],
                               q4_ocr_dsp_io_layout_t *out_layout) {
    if (!out_layout) return false;
    memset(out_layout, 0, sizeof(*out_layout));
    if (n_classes == 0u) return false;

    const size_t scr_bytes = q4_ocr_dsp_scratch_bytes(batch_lines, line_height, w_pad,
                                                      d_model, ffn_dim, stem_c_opt);
    if (scr_bytes == 0u) return false;

    const uint32_t T        = w_pad >> 2;
    const size_t   ink_off  = 0u;
    const size_t   ink_b    = ocr_dsp_align128((size_t)batch_lines * line_height * w_pad * sizeof(float));
    const size_t   vl_off   = ink_off + ink_b;
    const size_t   vl_b     = ocr_dsp_align128((size_t)batch_lines * sizeof(uint32_t));
    const size_t   log_off  = vl_off + vl_b;
    const size_t   log_b    = ocr_dsp_align128((size_t)batch_lines * T * n_classes * sizeof(float));
    const size_t   scr_off  = log_off + log_b;
    const size_t   scr_b    = ocr_dsp_align128(scr_bytes);

    out_layout->ink_off    = ink_off;
    out_layout->ink_bytes  = ink_b;
    out_layout->vl_off     = vl_off;
    out_layout->vl_bytes   = vl_b;
    out_layout->log_off    = log_off;
    out_layout->log_bytes  = log_b;
    out_layout->scr_off    = scr_off;
    out_layout->scr_bytes  = scr_bytes;
    out_layout->total_need = scr_off + scr_b + 256u;
    return true;
}

uint32_t q4_ocr_plan_width_buckets(const uint32_t *widths, uint32_t n_lines,
                                   uint32_t pad_right, uint32_t line_height,
                                   uint32_t d_model, uint32_t ffn_dim,
                                   const uint32_t stem_c_opt[8],
                                   size_t max_scratch_bytes,
                                   uint32_t *out_order,
                                   q4_ocr_width_bucket_t *out_buckets,
                                   uint32_t max_buckets) {
    if (!widths || n_lines == 0u || !out_order || !out_buckets || max_buckets == 0u) {
        return 0u;
    }
    if (max_scratch_bytes == 0u) max_scratch_bytes = Q4_OCR_DSP_MAX_SCRATCH_BYTES;

    uint32_t *pw = (uint32_t *)malloc((size_t)n_lines * sizeof(uint32_t));
    if (!pw) return 0u;

    for (uint32_t i = 0u; i < n_lines; i++) {
        uint32_t w = widths[i] + pad_right;
        if (w < 4u) w = 4u;
        pw[i] = ((w + 3u) / 4u) * 4u;
        out_order[i] = i;
    }

    /* Stable insertion sort ascending by padded width (tie-break original index) */
    for (uint32_t i = 1u; i < n_lines; i++) {
        const uint32_t key = out_order[i];
        const uint32_t kw  = pw[key];
        uint32_t j = i;
        while (j > 0u && pw[out_order[j - 1u]] > kw) {
            out_order[j] = out_order[j - 1u];
            j--;
        }
        out_order[j] = key;
    }

    uint32_t nb = 0u;
    uint32_t pos = 0u;
    const uint32_t k_max_batch = 32u;

    while (pos < n_lines && nb < max_buckets) {
        const uint32_t min_w = pw[out_order[pos]];
        uint32_t end = pos + 1u;
        uint32_t cur_w = min_w;
        size_t   cur_scr = q4_ocr_dsp_scratch_bytes(1u, line_height, cur_w, d_model, ffn_dim, stem_c_opt);
        if (cur_scr == 0u || cur_scr > max_scratch_bytes) {
            free(pw);
            return 0u;
        }

        /* Never bypass hard caps (k_max_batch and max_scratch_bytes) even on is_last_slot (#128).
         * On is_last_slot, only the soft padding-overhead heuristic is relaxed. */
        const bool is_last_slot = (nb + 1u == max_buckets);
        while (end < n_lines) {
            const uint32_t cand_cnt = end - pos + 1u;
            if (cand_cnt > k_max_batch) break;
            const uint32_t cand_w   = pw[out_order[end]];
            const size_t   cand_scr = q4_ocr_dsp_scratch_bytes(cand_cnt, line_height, cand_w,
                                                               d_model, ffn_dim, stem_c_opt);
            if (cand_scr == 0u || cand_scr > max_scratch_bytes) break;
            if (!is_last_slot) {
                /* Avoid padding short captions (>65% overhead and >=128 px gap) to full lines */
                if ((cand_w - min_w) >= 128u && (uint64_t)cand_w * 100u > (uint64_t)min_w * 165u) {
                    break;
                }
            }
            cur_w   = cand_w;
            cur_scr = cand_scr;
            end++;
        }

        out_buckets[nb].start         = pos;
        out_buckets[nb].count         = end - pos;
        out_buckets[nb].w_pad         = cur_w;
        out_buckets[nb].scratch_bytes = cur_scr;
        nb++;
        pos = end;
    }

    free(pw);
    if (pos < n_lines) {
        /* Remaining lines cannot fit within max_buckets without violating k_max_batch/max_scratch_bytes */
        return 0u;
    }
    return nb;
}

/* =========================================================================
 * 2. Shared CLI Argument Parser (used by q4_ocr_cli.c & test_ocr_unit.c)
 * ========================================================================= */

static bool ocr_parse_cli_float(const char *s, float lo, float hi, float *out_v) {
    if (!s || !s[0] || !out_v) return false;
    errno = 0;
    char *endp = NULL;
    const float v = strtof(s, &endp);
    if (errno != 0 || !endp || endp == s || *endp != '\0' || !isfinite(v) || v < lo || v > hi) {
        return false;
    }
    *out_v = v;
    return true;
}

static bool ocr_parse_cli_u32(const char *s, uint32_t lo, uint32_t hi, uint32_t *out_v) {
    if (!s || !s[0] || !out_v) return false;
    errno = 0;
    char *endp = NULL;
    const long v = strtol(s, &endp, 10);
    if (errno != 0 || !endp || endp == s || *endp != '\0' || v < (long)lo || v > (long)hi) {
        return false;
    }
    *out_v = (uint32_t)v;
    return true;
}

static bool ocr_parse_cli_wxh(const char *s, uint32_t lo, uint32_t hi,
                              uint32_t *out_w, uint32_t *out_h) {
    if (!s || !s[0] || !out_w || !out_h) return false;
    const char *sep = strchr(s, 'x');
    if (!sep) sep = strchr(s, 'X');
    if (!sep || sep == s || sep[1] == '\0') return false;
    const size_t wlen = (size_t)(sep - s);
    if (wlen >= 16u) return false;
    char wbuf[16];
    memcpy(wbuf, s, wlen);
    wbuf[wlen] = '\0';
    uint32_t w = 0u, h = 0u;
    if (!ocr_parse_cli_u32(wbuf, lo, hi, &w) || !ocr_parse_cli_u32(sep + 1, lo, hi, &h)) {
        return false;
    }
    *out_w = w;
    *out_h = h;
    return true;
}

int q4_ocr_parse_cli_args(int argc, char **argv, q4_ocr_cli_cfg_t *out_cfg) {
    if (!out_cfg) return Q4_OCR_ERR_ARG;
    memset(out_cfg, 0, sizeof(*out_cfg));
    out_cfg->threads           = 4;
    out_cfg->runs              = 1;
    out_cfg->auto_orient       = true;
    out_cfg->dsp_mode          = Q4_OCR_DSP_AUTO;
    out_cfg->dsp_min_lines     = Q4_OCR_DSP_DEFAULT_MIN_LINES;
    out_cfg->dsp_use_fp16_attn = false;
    out_cfg->enable_charlm     = false;
    out_cfg->charlm_path       = NULL;
    out_cfg->charlm_alpha      = Q4_OCR_CHARLM6_DEFAULT_ALPHA;
    out_cfg->charlm_beta       = Q4_OCR_CHARLM6_DEFAULT_BETA;
    out_cfg->charlm_beam_width = Q4_OCR_CHARLM6_DEFAULT_BEAM;
    out_cfg->charlm_top_k      = Q4_OCR_CHARLM6_DEFAULT_TOPK;
    out_cfg->charlm_always     = false;
    out_cfg->tile_mushaf       = false;
    out_cfg->auto_tile         = true;
    out_cfg->max_tokens        = 1024u;
    out_cfg->verify_crc32      = false;
    out_cfg->bench_mode        = false;
    out_cfg->rgba_width        = 0u;
    out_cfg->rgba_height       = 0u;
    out_cfg->max_pixels        = 0u;
    out_cfg->max_ctx           = 0u;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--model") == 0 && i + 1 < argc) {
            out_cfg->model_path = argv[++i];
        } else if (strcmp(a, "--image") == 0 && i + 1 < argc) {
            out_cfg->image_path = argv[++i];
        } else if (strcmp(a, "--threads") == 0 && i + 1 < argc) {
            out_cfg->threads = (int32_t)atoi(argv[++i]);
        } else if (strcmp(a, "--runs") == 0 && i + 1 < argc) {
            out_cfg->runs = (int32_t)atoi(argv[++i]);
            if (out_cfg->runs < 1) out_cfg->runs = 1;
        } else if (strcmp(a, "--line") == 0) {
            out_cfg->line_mode = true;
        } else if (strcmp(a, "--no-orient") == 0) {
            out_cfg->auto_orient = false;
        } else if (strcmp(a, "--json") == 0) {
            out_cfg->json_out = true;
        } else if (strcmp(a, "--dsp") == 0) {
            out_cfg->dsp_mode = Q4_OCR_DSP_ON;
        } else if (strcmp(a, "--no-dsp") == 0) {
            out_cfg->dsp_mode = Q4_OCR_DSP_OFF;
        } else if (strcmp(a, "--dsp-min-lines") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 1) v = 1;
            out_cfg->dsp_min_lines = (uint32_t)v;
        } else if (strcmp(a, "--dsp-fp16") == 0) {
            out_cfg->dsp_use_fp16_attn = true;
        } else if (strcmp(a, "--dsp-lib-dir") == 0 && i + 1 < argc) {
            out_cfg->dsp_lib_dir = argv[++i];
        } else if (strcmp(a, "--uthmani-to-imlai") == 0) {
            out_cfg->normalize_uthmani = true;
        } else if (strcmp(a, "--pdf-out") == 0 && i + 1 < argc) {
            out_cfg->pdf_out_path = argv[++i];
        } else if (strcmp(a, "--charlm") == 0) {
            out_cfg->enable_charlm = true;
        } else if (strcmp(a, "--charlm-always") == 0) {
            out_cfg->enable_charlm = true;
            out_cfg->charlm_always = true;
        } else if (strcmp(a, "--charlm-path") == 0 && i + 1 < argc) {
            out_cfg->charlm_path   = argv[++i];
            out_cfg->enable_charlm = true;
        } else if (strcmp(a, "--charlm-alpha") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_float(argv[++i], 0.0f, 10.0f, &out_cfg->charlm_alpha)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-beta") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_float(argv[++i], -10.0f, 10.0f, &out_cfg->charlm_beta)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-beam") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, Q4_OCR_CHARLM6_MAX_BEAM, &out_cfg->charlm_beam_width)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--charlm-topk") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, Q4_OCR_CHARLM6_MAX_TOPK, &out_cfg->charlm_top_k)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--tile-mushaf") == 0) {
            out_cfg->tile_mushaf = true;
        } else if (strcmp(a, "--auto-tile") == 0) {
            out_cfg->auto_tile = true;
        } else if (strcmp(a, "--no-auto-tile") == 0) {
            out_cfg->auto_tile = false;
        } else if (strcmp(a, "--max-tokens") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 32768u, &out_cfg->max_tokens)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--verify-crc32") == 0) {
            out_cfg->verify_crc32 = true;
        } else if (strcmp(a, "--bench") == 0) {
            out_cfg->bench_mode = true;
        } else if (strcmp(a, "--rgba-size") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_wxh(argv[++i], 1u, 8192u,
                                   &out_cfg->rgba_width, &out_cfg->rgba_height)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--width") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 8192u, &out_cfg->rgba_width)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--height") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 1u, 8192u, &out_cfg->rgba_height)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--max-pixels") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 64u, 33554432u, &out_cfg->max_pixels)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "--max-ctx") == 0 && i + 1 < argc) {
            if (!ocr_parse_cli_u32(argv[++i], 16u, 32768u, &out_cfg->max_ctx)) {
                return Q4_OCR_ERR_ARG;
            }
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            out_cfg->show_help = true;
            return Q4_OCR_OK;
        } else {
            return Q4_OCR_ERR_ARG;
        }
    }
    return Q4_OCR_OK;
}

void q4_ocr_resolve_jni_opts(int32_t num_threads,
                             const char *dsp_lib_dir_opt,
                             bool explicit_ex,
                             q4_ocr_opts_t *out_opts) {
    if (!out_opts) return;
    q4_ocr_opts_default(out_opts);
    out_opts->num_threads = num_threads;

    if (explicit_ex) {
        if (dsp_lib_dir_opt && dsp_lib_dir_opt[0]) {
            out_opts->dsp_mode    = Q4_OCR_DSP_AUTO;
            out_opts->dsp_lib_dir = dsp_lib_dir_opt;
        } else {
            /* Explicit empty/NULL dspLibDir in nativeInitEx opts into CPU-only mode */
            out_opts->dsp_mode    = Q4_OCR_DSP_OFF;
            out_opts->dsp_lib_dir = NULL;
        }
    } else {
        /* Legacy frozen nativeInit(path, numThreads): honor optional env opt-in/override
         * and fail closed to ARM64 I8MM/SDOT CPU if CDSP/VTCM or skel is unavailable. */
        const char *env_dir = getenv("HARMONY_OCR_DSP_LIB_DIR");
        if (env_dir && env_dir[0]) {
            out_opts->dsp_lib_dir = env_dir;
            out_opts->dsp_mode    = Q4_OCR_DSP_AUTO;
        }
    }

    const char *env_mode = getenv("HARMONY_OCR_DSP_MODE");
    if (env_mode && env_mode[0]) {
        if (strcmp(env_mode, "off") == 0 || strcmp(env_mode, "0") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_OFF;
        } else if (strcmp(env_mode, "on") == 0 || strcmp(env_mode, "1") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_ON;
        } else if (strcmp(env_mode, "auto") == 0) {
            out_opts->dsp_mode = Q4_OCR_DSP_AUTO;
        }
    }

    const char *env_min = getenv("HARMONY_OCR_DSP_MIN_LINES");
    if (env_min && env_min[0]) {
        int v = atoi(env_min);
        if (v >= 1 && v <= 256) out_opts->dsp_min_lines = (uint32_t)v;
    }
}

/* =========================================================================
 * 3. Hexagon Arch Policy, Non-Latching DSP Library Path & FastRPC dlopen Shim
 * ========================================================================= */

static pthread_mutex_t g_ocr_dsp_env_mu      = PTHREAD_MUTEX_INITIALIZER;
static bool            g_ocr_dsp_has_sys_dir = false;
static bool            g_ocr_dsp_has_app_dir = false;
static char            g_ocr_dsp_app_dir[512];

static bool ocr_dsp_path_contains_entry(const char *list, const char *entry) {
    if (!list || !list[0] || !entry || !entry[0]) return false;
    const size_t elen = strlen(entry);
    const char *p = list;
    while (*p) {
        const char *sep = strchr(p, ';');
        const size_t tlen = sep ? (size_t)(sep - p) : strlen(p);
        if (tlen == elen && memcmp(p, entry, elen) == 0) return true;
        if (!sep) break;
        p = sep + 1;
    }
    return false;
}

static void ocr_prepend_dsp_env_var(const char *var, const char *dir, const char *fallback) {
    const char *cur = getenv(var);
    char buf[1024];
    if (dir && dir[0]) {
        if (cur && cur[0]) {
            if (ocr_dsp_path_contains_entry(cur, dir)) return; /* already present; avoid mutating environ */
            snprintf(buf, sizeof(buf), "%s;%s", dir, cur);
        } else {
            snprintf(buf, sizeof(buf), "%s;%s", dir, fallback);
        }
        (void)setenv(var, buf, 1);
    } else if (!cur || !cur[0]) {
        (void)setenv(var, fallback, 0);
    }
}

void q4_ocr_dsp_configure_paths(const char *dsp_lib_dir) {
    const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    const bool has_new_app = (dsp_lib_dir && dsp_lib_dir[0] != '\0');
    pthread_mutex_lock(&g_ocr_dsp_env_mu);
    const bool need_sys = !g_ocr_dsp_has_sys_dir;
    const bool need_app = has_new_app &&
                          (!g_ocr_dsp_has_app_dir || strcmp(g_ocr_dsp_app_dir, dsp_lib_dir) != 0);
    if (need_sys || need_app) {
        char saved_cdsp[1024];
        char saved_adsp[1024];
        saved_cdsp[0] = '\0';
        saved_adsp[0] = '\0';
        const char *cur_cdsp = getenv("CDSP_LIBRARY_PATH");
        if (cur_cdsp && cur_cdsp[0]) snprintf(saved_cdsp, sizeof(saved_cdsp), "%s", cur_cdsp);
        const char *cur_adsp = getenv("ADSP_LIBRARY_PATH");
        if (cur_adsp && cur_adsp[0]) snprintf(saved_adsp, sizeof(saved_adsp), "%s", cur_adsp);
        const char *fb_cdsp = saved_adsp[0] ? saved_adsp : sys_paths;
        const char *fb_adsp = saved_cdsp[0] ? saved_cdsp : sys_paths;
        const char *dir = has_new_app ? dsp_lib_dir : NULL;
        ocr_prepend_dsp_env_var("CDSP_LIBRARY_PATH", dir, fb_cdsp);
        ocr_prepend_dsp_env_var("ADSP_LIBRARY_PATH", dir, fb_adsp);
        g_ocr_dsp_has_sys_dir = true;
        if (has_new_app) {
            snprintf(g_ocr_dsp_app_dir, sizeof(g_ocr_dsp_app_dir), "%s", dsp_lib_dir);
            g_ocr_dsp_has_app_dir = true;
        }
    }
    pthread_mutex_unlock(&g_ocr_dsp_env_mu);
}

uint32_t q4_ocr_dsp_normalize_arch_hex(uint32_t arch_raw) {
    if (arch_raw == 0u) return 0u;
    if (arch_raw < 96u) {
        /* Plain decimal Hexagon arch revision (e.g. 73, 75, 79, 81, 83, 85) -> BCD hex */
        return ((arch_raw / 10u) << 4u) | (arch_raw % 10u);
    }
    /* FastRPC BCD/hex ARCH_VER (e.g. 0x60, 0x73/0x8073, 0x79/0x8079, 0x81/0x8081, 0x85/0x8085) */
    return arch_raw & 0xFFu;
}

bool q4_ocr_dsp_arch_supported(uint32_t arch_raw) {
    if (arch_raw == 0u) return true; /* unknown pre-probe: defer to skel get_caps */
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(arch_raw);
    return (hex >= 0x79u);
}

const char *q4_ocr_dsp_arch_backend_label(uint32_t arch_raw) {
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(arch_raw);
    if (hex >= 0x85u) return "hexagon_v85_hmx";
    if (hex >= 0x81u) return "hexagon_v81_hmx";
    return "hexagon_v79_hmx";
}

size_t q4_ocr_dsp_select_uris(uint32_t probed_arch, const char *out_uris[4]) {
    static const char k_uri_v85[] =
        "file:///libq4_img_skel_v85.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    static const char k_uri_v81[] =
        "file:///libq4_img_skel.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    static const char k_uri_v79[] =
        "file:///libq4_img_skel_v79.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
    static const char k_uri_def[] = q4_img_dsp_URI "&_dom=cdsp";
#else
    static const char k_uri_def[] =
        "file:///libq4_img_skel.so?q4_img_dsp_skel_handle_invoke&_dom=cdsp";
#endif
    if (!out_uris) return 0u;
    const uint32_t hex = q4_ocr_dsp_normalize_arch_hex(probed_arch);
    if (hex != 0u && hex < 0x79u) return 0u;

    if (hex >= 0x85u) {
        out_uris[0] = k_uri_v85;
        out_uris[1] = k_uri_v81;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    if (hex == 0x79u) {
        out_uris[0] = k_uri_v79;
        out_uris[1] = k_uri_v81;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    if (hex >= 0x81u) {
        out_uris[0] = k_uri_v81;
        out_uris[1] = k_uri_v79;
        out_uris[2] = k_uri_def;
        return 3u;
    }
    out_uris[0] = k_uri_v81;
    out_uris[1] = k_uri_v79;
    out_uris[2] = k_uri_v85;
    out_uris[3] = k_uri_def;
    return 4u;
}

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)

typedef int   (*pfn_ocr_h64_open)(const char *, remote_handle64 *);
typedef int   (*pfn_ocr_h64_invoke)(remote_handle64, uint32_t, remote_arg *);
typedef int   (*pfn_ocr_h64_close)(remote_handle64);
typedef int   (*pfn_ocr_h64_control)(remote_handle64, uint32_t, void *, uint32_t);
typedef int   (*pfn_ocr_h_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_ocr_sess_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_ocr_fastrpc_mmap)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int   (*pfn_ocr_fastrpc_munmap)(int, int, void *, size_t);
typedef void *(*pfn_ocr_rpcmem_alloc2)(int, uint32, size_t);
typedef void  (*pfn_ocr_rpcmem_free)(void *);
typedef int   (*pfn_ocr_rpcmem_to_fd)(void *);

typedef struct ocr_fastrpc_dl_tbl {
    void                  *dl_handle;
    bool                   ready;
    pfn_ocr_h64_open       h64_open;
    pfn_ocr_h64_invoke     h64_invoke;
    pfn_ocr_h64_close      h64_close;
    pfn_ocr_h64_control    h64_control;
    pfn_ocr_h_control      h_control;
    pfn_ocr_sess_control   sess_control;
    pfn_ocr_fastrpc_mmap   frpc_mmap;
    pfn_ocr_fastrpc_munmap frpc_munmap;
    pfn_ocr_rpcmem_alloc2  mem_alloc2;
    pfn_ocr_rpcmem_free    mem_free;
    pfn_ocr_rpcmem_to_fd   mem_to_fd;
} ocr_fastrpc_dl_tbl_t;

static pthread_once_t       g_ocr_dl_once = PTHREAD_ONCE_INIT;
static ocr_fastrpc_dl_tbl_t g_ocr_dl;

static void ocr_fastrpc_dl_load_once(void) {
    /* Soname-first per Android 16 SP-HAL public.libraries.txt policy */
    void *h = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        g_ocr_dl.ready = false;
        return;
    }
    g_ocr_dl.h64_open     = (pfn_ocr_h64_open)(uintptr_t)dlsym(h, "remote_handle64_open");
    g_ocr_dl.h64_invoke   = (pfn_ocr_h64_invoke)(uintptr_t)dlsym(h, "remote_handle64_invoke");
    g_ocr_dl.h64_close    = (pfn_ocr_h64_close)(uintptr_t)dlsym(h, "remote_handle64_close");
    g_ocr_dl.h64_control  = (pfn_ocr_h64_control)(uintptr_t)dlsym(h, "remote_handle64_control");
    g_ocr_dl.h_control    = (pfn_ocr_h_control)(uintptr_t)dlsym(h, "remote_handle_control");
    g_ocr_dl.sess_control = (pfn_ocr_sess_control)(uintptr_t)dlsym(h, "remote_session_control");
    g_ocr_dl.frpc_mmap    = (pfn_ocr_fastrpc_mmap)(uintptr_t)dlsym(h, "fastrpc_mmap");
    g_ocr_dl.frpc_munmap  = (pfn_ocr_fastrpc_munmap)(uintptr_t)dlsym(h, "fastrpc_munmap");
    g_ocr_dl.mem_alloc2   = (pfn_ocr_rpcmem_alloc2)(uintptr_t)dlsym(h, "rpcmem_alloc2");
    g_ocr_dl.mem_free     = (pfn_ocr_rpcmem_free)(uintptr_t)dlsym(h, "rpcmem_free");
    g_ocr_dl.mem_to_fd    = (pfn_ocr_rpcmem_to_fd)(uintptr_t)dlsym(h, "rpcmem_to_fd");

    if (g_ocr_dl.h64_open && g_ocr_dl.h64_invoke && g_ocr_dl.h64_close &&
        g_ocr_dl.h64_control && g_ocr_dl.h_control && g_ocr_dl.sess_control &&
        g_ocr_dl.frpc_mmap && g_ocr_dl.frpc_munmap &&
        g_ocr_dl.mem_alloc2 && g_ocr_dl.mem_free && g_ocr_dl.mem_to_fd) {
        g_ocr_dl.dl_handle = h;
        g_ocr_dl.ready     = true;
    } else {
        dlclose(h);
        g_ocr_dl.dl_handle = NULL;
        g_ocr_dl.ready     = false;
    }
}

static bool ocr_fastrpc_dl_available(void) {
    pthread_once(&g_ocr_dl_once, ocr_fastrpc_dl_load_once);
    return g_ocr_dl.ready;
}

/* Local bindings for dsp_img/build/q4_img_dsp_stub.c (hidden via harmony_ocr_jni.map) */
int remote_handle64_open(const char *name, remote_handle64 *ph) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.h64_open(name, ph);
}
int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.h64_invoke(h, dwScalars, pra);
}
int remote_handle64_close(remote_handle64 h) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.h64_close(h);
}
int remote_handle64_control(remote_handle64 h, uint32_t req, void *data, uint32_t datalen) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.h64_control(h, req, data, datalen);
}
int remote_handle_control(uint32_t req, void *data, uint32_t datalen) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.h_control(req, data, datalen);
}
int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.sess_control(req, data, datalen);
}
int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.frpc_mmap(domain, fd, addr, offset, length, flags);
}
int fastrpc_munmap(int domain, int fd, void *addr, size_t length) {
    if (!ocr_fastrpc_dl_available()) return -1;
    return g_ocr_dl.frpc_munmap(domain, fd, addr, length);
}
void *rpcmem_alloc2(int heapid, uint32 flags, size_t size) {
    if (!ocr_fastrpc_dl_available()) return NULL;
    return g_ocr_dl.mem_alloc2(heapid, flags, size);
}
void rpcmem_free(void *po) {
    if (!ocr_fastrpc_dl_available() || !po) return;
    g_ocr_dl.mem_free(po);
}
int rpcmem_to_fd(void *po) {
    if (!ocr_fastrpc_dl_available() || !po) return -1;
    return g_ocr_dl.mem_to_fd(po);
}

static void ocr_dmabuf_sync(int32_t fd, uint64_t flags) {
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd >= 0) {
        struct dma_buf_sync s;
        s.flags = flags;
        while (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &s) != 0 && errno == EINTR) {}
    }
#else
    (void)fd;
    (void)flags;
#endif
}

#endif /* __ANDROID__ && Q4_OCR_HAVE_DSP_STUB */

/* =========================================================================
 * 4. Session-Cached RPCMEM Weight Arena & Growable IO+Scratch Executor
 * ========================================================================= */

typedef struct ocr_rpc_buf {
    void    *host_ptr;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap_bytes;
} ocr_rpc_buf_t;

struct q4_ocr_dsp_ctx {
    q4_ocr_opts_t              opts;
    char                      *dsp_lib_dir_copy;
    char                       backend_name[32];
    bool                       init_attempted;
    bool                       ready;
    bool                       use_fp16_attn;
    q4_img_ocr_reader_params_t base_params;
    ocr_rpc_buf_t              w_arena;
    ocr_rpc_buf_t              io_arena;
    float                     *host_logits;
    size_t                     host_logits_cap;

    /* Host unit-test mock runner (NULL in production) */
    q4_ocr_dsp_mock_fn         mock_fn;
    void                      *mock_ctx;
    float                     *mock_ink;
    size_t                     mock_ink_cap;
    float                     *mock_logits;
    size_t                     mock_logits_cap;
    uint32_t                   mock_line_height;
    uint32_t                   mock_n_classes;

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
    remote_handle64            handle;
    bool                       handle_open;
    uint32_t                   arch_rev;
#endif
};

static bool ocr_model_dsp_compatible(const q4_ocr_dsp_model_view_t *m) {
    if (!m) return false;
    if (m->line_height < 8u || (m->line_height & 7u) != 0u) return false;
    if (m->d_model == 0u || (m->d_model & 127u) != 0u) return false;
    if (m->n_heads == 0u || (m->d_model % m->n_heads) != 0u) return false;
    const uint32_t hd = m->d_model / m->n_heads;
    if (hd != 64u && hd != 128u) return false;
    if (m->n_layers == 0u || m->n_layers > Q4_IMG_OCR_MAX_LAYERS) return false;
    if (m->ffn_dim == 0u || (m->ffn_dim & 63u) != 0u) return false;
    if (m->n_classes == 0u) return false;
    if (m->stem_c[4] != m->stem_c[2] || m->stem_c[7] != m->stem_c[5]) return false;
    if (!m->stem0_w || !m->pos_w_9c || !m->layers) return false;
    for (uint32_t i = 1u; i < 8u; i++) {
        if (!m->stem_q_w[i] || !m->stem_q_sc[i]) return false;
    }
    return true;
}

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)

static void ocr_rpc_buf_free(q4_ocr_dsp_ctx_t *dsp, ocr_rpc_buf_t *b) {
    if (!b || !b->host_ptr) return;
    if (b->fd >= 0 && ocr_fastrpc_dl_available()) {
        const size_t aligned = (b->cap_bytes + 4095u) & ~(size_t)4095u;
        if (dsp && dsp->handle_open) {
            int32 urc = 0;
            (void)q4_img_dsp_unmap_fd_va(dsp->handle, (int32)b->fd, &urc);
        }
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, (int)b->fd, b->host_ptr, aligned);
        rpcmem_free(b->host_ptr);
    }
    memset(b, 0, sizeof(*b));
    b->fd = -1;
}

static int ocr_rpc_buf_alloc_t1(q4_ocr_dsp_ctx_t *dsp, size_t bytes, ocr_rpc_buf_t *out) {
    memset(out, 0, sizeof(*out));
    out->fd = -1;
    if (!dsp || !dsp->handle_open || bytes == 0u || !ocr_fastrpc_dl_available()) {
        return Q4_OCR_ERR_UNSUP;
    }
    const size_t aligned = (bytes + 4095u) & ~(size_t)4095u;
#ifdef RPCMEM_FLAG_CACHED
    const uint32 rflags = RPCMEM_FLAG_CACHED;
#else
    const uint32 rflags = RPCMEM_DEFAULT_FLAGS;
#endif
    void *ptr = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, rflags, aligned);
    if (!ptr) return Q4_OCR_ERR_OOM;
    int fd = rpcmem_to_fd(ptr);
    if (fd < 0) {
        rpcmem_free(ptr);
        return Q4_OCR_ERR_UNSUP;
    }
    /* Strictly 32-bit T1 DSP VA (FASTRPC_MAP_FD) as required by ILP32 img_ocr_reader.c */
    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, aligned, FASTRPC_MAP_FD) != 0) {
        rpcmem_free(ptr);
        return Q4_OCR_ERR_UNSUP;
    }
    int32  mrc = -1;
    uint64 dva = 0ULL, dpa = 0ULL;
    if (q4_img_dsp_map_fd_va(dsp->handle, (int32)fd, &mrc, &dva, &dpa) != 0 ||
        mrc != 0 || dva == 0ULL || (dva >> 32) != 0ULL) {
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, ptr, aligned);
        rpcmem_free(ptr);
        return Q4_OCR_ERR_UNSUP;
    }
    out->host_ptr  = ptr;
    out->fd        = (int32_t)fd;
    out->dsp_va    = (uint64_t)dva;
    out->cap_bytes = aligned;
    return Q4_OCR_OK;
}

typedef struct ocr_arena_writer {
    uint8_t *host;
    uint64_t va;
    size_t   off;
    size_t   cap;
} ocr_arena_writer_t;

static uint64_t arena_put(ocr_arena_writer_t *w, const void *src, size_t bytes) {
    if (!src || bytes == 0u) return 0ULL;
    const size_t pos = ocr_dsp_align128(w->off);
    w->off = pos + bytes;
    if (w->host && pos + bytes <= w->cap) {
        memcpy(w->host + pos, src, bytes);
        return w->va + (uint64_t)pos;
    }
    return 0ULL;
}

static void arena_put_mat(ocr_arena_writer_t *w,
                          const q4_ocr_dsp_tensor_t *t,
                          const float *bias,
                          q4_img_weight_ref_t *out_ref,
                          uint64_t *out_sc_va) {
    const size_t elem_b = t->is_q8 ? 1u : sizeof(float);
    const size_t data_b = (size_t)t->n_rows * (size_t)t->k_cols * elem_b;
    const size_t row_b  = (size_t)t->n_rows * sizeof(float);
    const uint64_t dva  = arena_put(w, t->data, data_b);
    const uint64_t sva  = t->is_q8 ? arena_put(w, t->scales, row_b) : 0ULL;
    const uint64_t bva  = bias ? arena_put(w, bias, row_b) : 0ULL;
    if (out_ref) {
        memset(out_ref, 0, sizeof(*out_ref));
        out_ref->base_va64   = dva;
        out_ref->bias_va64   = bva;
        out_ref->n_rows      = t->n_rows;
        out_ref->k_cols      = t->k_cols;
        out_ref->qtype       = t->is_q8 ? (uint16_t)Q4_QT_HVX_Q8_G64 : (uint16_t)Q4_QT_F32;
        out_ref->layout_mode = (uint8_t)Q4_LAYOUT_ROW_MAJOR;
    }
    if (out_sc_va) *out_sc_va = sva;
}

static int ocr_dsp_pack_weights(ocr_arena_writer_t *w,
                                const q4_ocr_dsp_model_view_t *m,
                                q4_img_ocr_reader_params_t *p) {
    const uint32_t D = m->d_model;
    const size_t d_bytes = (size_t)D * sizeof(float);

    if (p) {
        memset(p, 0, sizeof(*p));
        p->line_height = m->line_height;
        p->d_model     = D;
        p->n_heads     = m->n_heads;
        p->n_layers    = m->n_layers;
        p->ffn_dim     = m->ffn_dim;
        p->n_classes   = m->n_classes;
        p->ln_eps      = (m->ln_eps > 0.0f) ? m->ln_eps : 1.0e-5f;
        for (uint32_t i = 0u; i < 8u; i++) p->stem_c[i] = m->stem_c[i];
    }

    /* Stage 1: Stem conv 0 (FP32) + convs 1..7 (Q8_ROW) */
    uint64_t s0w = arena_put(w, m->stem0_w, (size_t)m->stem_c[0] * 9u * sizeof(float));
    uint64_t s0b = arena_put(w, m->stem0_b, (size_t)m->stem_c[0] * sizeof(float));
    if (p) {
        p->stem_w_va[0]  = s0w;
        p->stem_sc_va[0] = 0ULL;
        p->stem_b_va[0]  = s0b;
    }
    for (uint32_t i = 1u; i < 8u; i++) {
        const size_t wb = (size_t)m->stem_c[i] * (size_t)m->stem_c[i - 1u] * 9u;
        const size_t rb = (size_t)m->stem_c[i] * sizeof(float);
        uint64_t wva = arena_put(w, m->stem_q_w[i], wb);
        uint64_t sva = arena_put(w, m->stem_q_sc[i], rb);
        uint64_t bva = arena_put(w, m->stem_q_b[i], rb);
        if (p) {
            p->stem_w_va[i]  = wva;
            p->stem_sc_va[i] = sva;
            p->stem_b_va[i]  = bva;
        }
    }

    /* Stage 2: proj + pos (pre-transposed [9, D] FP32) */
    arena_put_mat(w, &m->proj_w, m->proj_b, p ? &p->w_proj : NULL, p ? &p->proj_sc_va : NULL);
    uint64_t pw_va = arena_put(w, m->pos_w_9c, (size_t)9u * d_bytes);
    uint64_t pb_va = arena_put(w, m->pos_b, d_bytes);
    if (p) {
        p->pos_w_va = pw_va;
        p->pos_b_va = pb_va;
    }

    /* Stage 3: Reserve layers_va[n_layers] table inside arena and fill per-layer weights */
    const size_t layers_pos = ocr_dsp_align128(w->off);
    const size_t layers_sz  = (size_t)m->n_layers * sizeof(q4_img_ocr_enc_layer_t);
    w->off = layers_pos + layers_sz;
    q4_img_ocr_enc_layer_t *l_dst = (w->host && layers_pos + layers_sz <= w->cap)
                                  ? (q4_img_ocr_enc_layer_t *)(w->host + layers_pos)
                                  : NULL;
    if (p && l_dst) {
        memset(l_dst, 0, layers_sz);
        p->layers_va = w->va + (uint64_t)layers_pos;
    }
    for (uint32_t l = 0u; l < m->n_layers; l++) {
        const q4_ocr_dsp_enc_layer_t *src = &m->layers[l];
        q4_img_ocr_enc_layer_t       *el  = l_dst ? &l_dst[l] : NULL;
        uint64_t n1w = arena_put(w, src->norm1_w, d_bytes);
        uint64_t n1b = arena_put(w, src->norm1_b, d_bytes);
        uint64_t n2w = arena_put(w, src->norm2_w, d_bytes);
        uint64_t n2b = arena_put(w, src->norm2_b, d_bytes);
        if (el) {
            el->norm1_w_va = n1w;
            el->norm1_b_va = n1b;
            el->norm2_w_va = n2w;
            el->norm2_b_va = n2b;
        }
        arena_put_mat(w, &src->in_proj_w,  src->in_proj_b,  el ? &el->w_in_proj  : NULL, el ? &el->in_proj_sc_va  : NULL);
        arena_put_mat(w, &src->out_proj_w, src->out_proj_b, el ? &el->w_out_proj : NULL, el ? &el->out_proj_sc_va : NULL);
        arena_put_mat(w, &src->lin1_w,     src->lin1_b,     el ? &el->w_lin1     : NULL, el ? &el->lin1_sc_va     : NULL);
        arena_put_mat(w, &src->lin2_w,     src->lin2_b,     el ? &el->w_lin2     : NULL, el ? &el->lin2_sc_va     : NULL);
    }

    /* Stage 4: Final LayerNorm + CTC Head */
    uint64_t nw_va = arena_put(w, m->norm_w, d_bytes);
    uint64_t nb_va = arena_put(w, m->norm_b, d_bytes);
    if (p) {
        p->norm_w_va = nw_va;
        p->norm_b_va = nb_va;
    }
    arena_put_mat(w, &m->head_w, m->head_b, p ? &p->w_head : NULL, p ? &p->head_sc_va : NULL);
    return Q4_OCR_OK;
}

#endif /* __ANDROID__ && Q4_OCR_HAVE_DSP_STUB */

q4_ocr_dsp_ctx_t *q4_ocr_dsp_create(const q4_ocr_opts_t *opts) {
    q4_ocr_dsp_ctx_t *dsp = (q4_ocr_dsp_ctx_t *)calloc(1u, sizeof(*dsp));
    if (!dsp) return NULL;
    if (opts) {
        dsp->opts = *opts;
    } else {
        q4_ocr_opts_default(&dsp->opts);
    }
    dsp->use_fp16_attn = dsp->opts.dsp_use_fp16_attn;
    dsp->w_arena.fd    = -1;
    dsp->io_arena.fd   = -1;
    if (dsp->opts.dsp_lib_dir && dsp->opts.dsp_lib_dir[0]) {
        const size_t n = strlen(dsp->opts.dsp_lib_dir);
        dsp->dsp_lib_dir_copy = (char *)malloc(n + 1u);
        if (!dsp->dsp_lib_dir_copy) {
            free(dsp);
            return NULL;
        }
        memcpy(dsp->dsp_lib_dir_copy, dsp->opts.dsp_lib_dir, n + 1u);
        dsp->opts.dsp_lib_dir = dsp->dsp_lib_dir_copy;
    } else {
        dsp->opts.dsp_lib_dir = NULL;
    }
    snprintf(dsp->backend_name, sizeof(dsp->backend_name), "cpu_scalar");
    return dsp;
}

void q4_ocr_dsp_destroy(q4_ocr_dsp_ctx_t *dsp) {
    if (!dsp) return;
#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
    ocr_rpc_buf_free(dsp, &dsp->io_arena);
    ocr_rpc_buf_free(dsp, &dsp->w_arena);
    if (dsp->handle_open) {
        (void)q4_img_dsp_close(dsp->handle);
        dsp->handle_open = false;
    }
#endif
    free(dsp->host_logits);
    free(dsp->mock_ink);
    free(dsp->mock_logits);
    free(dsp->dsp_lib_dir_copy);
    free(dsp);
}

void q4_ocr_dsp_set_mock(q4_ocr_dsp_ctx_t *dsp,
                         q4_ocr_dsp_mock_fn fn,
                         void *ctx,
                         const char *mock_backend_name) {
    if (!dsp) return;
    dsp->mock_fn  = fn;
    dsp->mock_ctx = ctx;
    if (fn) {
        snprintf(dsp->backend_name, sizeof(dsp->backend_name), "%s",
                 (mock_backend_name && mock_backend_name[0]) ? mock_backend_name : "hexagon_mock_hmx");
    }
}

const char *q4_ocr_dsp_backend_name(const q4_ocr_dsp_ctx_t *dsp) {
    return (dsp && dsp->backend_name[0]) ? dsp->backend_name : "cpu_scalar";
}

bool q4_ocr_dsp_prepare(q4_ocr_dsp_ctx_t *dsp, const q4_ocr_dsp_model_view_t *model) {
    if (!dsp || !model || dsp->opts.dsp_mode == Q4_OCR_DSP_OFF) return false;
    if (!ocr_model_dsp_compatible(model)) return false;

    if (dsp->mock_fn) {
        dsp->mock_line_height = model->line_height;
        dsp->mock_n_classes   = model->n_classes;
        return true;
    }

    if (dsp->ready) return true;
    if (dsp->init_attempted) return false;
    dsp->init_attempted = true;

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
    if (!ocr_fastrpc_dl_available()) return false;
    q4_ocr_dsp_configure_paths(dsp->opts.dsp_lib_dir);

    /* Probe real CDSP ARCH_VER before opening any skeleton; fail closed on < v79! */
    uint32_t probed_arch = 0u;
#if defined(DSPRPC_GET_DSP_INFO) && defined(ARCH_VER)
    {
        fastrpc_capability cap;
        memset(&cap, 0, sizeof(cap));
        cap.domain       = CDSP_DOMAIN_ID;
        cap.attribute_ID = ARCH_VER;
        if (remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == 0 &&
            cap.capability != 0u) {
            probed_arch = cap.capability;
        }
    }
#endif
    if (probed_arch != 0u && !q4_ocr_dsp_arch_supported(probed_arch)) {
        return false;
    }

    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    const char *uris[4];
    const size_t n_uris = q4_ocr_dsp_select_uris(probed_arch, uris);
    for (size_t i = 0u; i < n_uris; i++) {
        remote_handle64 h = (remote_handle64)-1;
        if (q4_img_dsp_open(uris[i], &h) == 0 && h != (remote_handle64)-1) {
            uint32 abi = 0u, arch = 0u, hwt = 0u, hvx = 0u, hmx = 0u, vtcm = 0u, clk = 0u;
            int32  prc = 0, hrc = 0;
            if (q4_img_dsp_get_caps(h, &abi, &arch, &hwt, &hvx, &hmx, &vtcm, &clk, &prc, &hrc) == 0 &&
                hmx > 0u && vtcm > 0u) {
                const uint32_t probe_hex = q4_ocr_dsp_normalize_arch_hex(probed_arch);
                const uint32_t caps_hex  = q4_ocr_dsp_normalize_arch_hex(arch);
                /* Preserve real probed v85 silicon arch even if forward-compat v81 skel reports 0x81 */
                const uint32_t eff_hex   = (probe_hex > caps_hex) ? probe_hex : caps_hex;
                if (eff_hex != 0u && eff_hex < 0x79u) {
                    (void)q4_img_dsp_close(h);
                    continue;
                }
                dsp->handle      = h;
                dsp->handle_open = true;
                dsp->arch_rev    = (eff_hex != 0u) ? eff_hex : arch;
                snprintf(dsp->backend_name, sizeof(dsp->backend_name), "%s",
                         q4_ocr_dsp_arch_backend_label(dsp->arch_rev));
                break;
            }
            (void)q4_img_dsp_close(h);
        }
    }
    if (!dsp->handle_open) return false;

    /* Pass 1: compute exact 128B-aligned weight arena size */
    ocr_arena_writer_t measure = { NULL, 0ULL, 0u, 0u };
    (void)ocr_dsp_pack_weights(&measure, model, NULL);
    const size_t need_bytes = ocr_dsp_align128(measure.off) + 256u;
    if (ocr_rpc_buf_alloc_t1(dsp, need_bytes, &dsp->w_arena) != Q4_OCR_OK) {
        (void)q4_img_dsp_close(dsp->handle);
        dsp->handle_open = false;
        return false;
    }

    /* Pass 2: copy all Reader weights & populate base_params with 32-bit T1 DSP VAs
     * strictly inside a matched DMA_BUF_SYNC_START/END | WRITE bracket. */
    const size_t align_lead = (size_t)((128u - (dsp->w_arena.dsp_va & 127u)) & 127u);
    ocr_arena_writer_t wr = {
        (uint8_t *)dsp->w_arena.host_ptr + align_lead,
        dsp->w_arena.dsp_va + (uint64_t)align_lead,
        0u,
        dsp->w_arena.cap_bytes - align_lead
    };
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->w_arena.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
#endif
    (void)ocr_dsp_pack_weights(&wr, model, &dsp->base_params);
    dsp->base_params.flags = Q4_IMG_OCR_FLAG_POS_W_9C |
                             (dsp->use_fp16_attn ? 0u : Q4_IMG_OP_FLAG_SAGE_INT8_QK);
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->w_arena.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
#endif
    dsp->ready = true;
    return true;
#else
    return false;
#endif
}

int q4_ocr_dsp_run_bucket(q4_ocr_dsp_ctx_t *dsp,
                          float *const *inks,
                          const uint32_t *widths,
                          const uint32_t *bucket_ids,
                          uint32_t batch_lines,
                          uint32_t w_pad,
                          const float **out_logits,
                          uint32_t *out_valid_lens,
                          uint64_t *out_pcycles) {
    if (out_logits)  *out_logits  = NULL;
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!dsp || !inks || !widths || !bucket_ids || !out_logits || !out_valid_lens ||
        batch_lines == 0u || w_pad < 4u || (w_pad & 3u) != 0u) {
        return Q4_OCR_ERR_ARG;
    }

    const uint32_t T = w_pad >> 2;
    for (uint32_t b = 0u; b < batch_lines; b++) {
        uint32_t vl = (widths[bucket_ids[b]] + 3u) / 4u;
        if (vl == 0u) vl = 1u;
        if (vl > T)   vl = T;
        out_valid_lens[b] = vl;
    }

    /* Host unit-test mock execution path */
    if (dsp->mock_fn) {
        const uint32_t H  = dsp->mock_line_height;
        const uint32_t NC = dsp->mock_n_classes;
        const size_t ink_elems = (size_t)batch_lines * H * w_pad;
        const size_t log_elems = (size_t)batch_lines * T * NC;
        if (ink_elems > dsp->mock_ink_cap) {
            float *ni = (float *)realloc(dsp->mock_ink, ink_elems * sizeof(float));
            if (!ni) return Q4_OCR_ERR_OOM;
            dsp->mock_ink     = ni;
            dsp->mock_ink_cap = ink_elems;
        }
        if (log_elems > dsp->mock_logits_cap) {
            float *nl = (float *)realloc(dsp->mock_logits, log_elems * sizeof(float));
            if (!nl) return Q4_OCR_ERR_OOM;
            dsp->mock_logits     = nl;
            dsp->mock_logits_cap = log_elems;
        }
        memset(dsp->mock_ink, 0, ink_elems * sizeof(float));
        for (uint32_t b = 0u; b < batch_lines; b++) {
            const uint32_t id = bucket_ids[b];
            const uint32_t w  = (widths[id] < w_pad) ? widths[id] : w_pad;
            float *dst_b = dsp->mock_ink + (size_t)b * H * w_pad;
            for (uint32_t y = 0u; y < H; y++) {
                memcpy(dst_b + (size_t)y * w_pad, inks[id] + (size_t)y * widths[id],
                       (size_t)w * sizeof(float));
            }
        }
        uint64_t pc = 0ULL;
        int rc = dsp->mock_fn(dsp->mock_ctx, dsp->mock_ink, out_valid_lens,
                              batch_lines, H, w_pad, NC, dsp->mock_logits, &pc);
        if (rc != Q4_OCR_OK) return rc;
        *out_logits = dsp->mock_logits;
        if (out_pcycles) *out_pcycles = pc;
        return Q4_OCR_OK;
    }

#if defined(__ANDROID__) && defined(Q4_OCR_HAVE_DSP_STUB)
    if (!dsp->ready || !dsp->handle_open) return Q4_OCR_ERR_UNSUP;

    const uint32_t H   = dsp->base_params.line_height;
    const uint32_t D   = dsp->base_params.d_model;
    const uint32_t FFN = dsp->base_params.ffn_dim;
    const uint32_t NC  = dsp->base_params.n_classes;
    q4_ocr_dsp_io_layout_t lo;
    if (!q4_ocr_dsp_plan_io_layout(batch_lines, H, w_pad, D, FFN, NC,
                                   dsp->base_params.stem_c, &lo)) {
        return Q4_OCR_ERR_ARG;
    }

    if (!dsp->io_arena.host_ptr || dsp->io_arena.cap_bytes < lo.total_need) {
        ocr_rpc_buf_free(dsp, &dsp->io_arena);
        int arc = ocr_rpc_buf_alloc_t1(dsp, lo.total_need, &dsp->io_arena);
        if (arc != Q4_OCR_OK) return arc;
    }

    const size_t lead = (size_t)((128u - (dsp->io_arena.dsp_va & 127u)) & 127u);
    uint8_t       *h_base = (uint8_t *)dsp->io_arena.host_ptr + lead;
    const uint64_t v_base = dsp->io_arena.dsp_va + (uint64_t)lead;

    float    *ink_dst = (float    *)(h_base + lo.ink_off);
    uint32_t *vl_dst  = (uint32_t *)(h_base + lo.vl_off);
    float    *log_dst = (float    *)(h_base + lo.log_off);

    /* Use DMA_BUF_SYNC_RW (DMA_BIDIRECTIONAL -> DC CIVAC clean+invalidate on ARM64)
     * so reusing a larger io_arena with shifted log_off/scr_off leaves ZERO stale
     * ARM64 CPU cachelines resident while Hexagon DSP writes DDR. */
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->io_arena.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW);
#endif
    memset(ink_dst, 0, (size_t)batch_lines * H * w_pad * sizeof(float));
    for (uint32_t b = 0u; b < batch_lines; b++) {
        const uint32_t id = bucket_ids[b];
        const uint32_t w  = (widths[id] < w_pad) ? widths[id] : w_pad;
        float *dst_b = ink_dst + (size_t)b * H * w_pad;
        for (uint32_t y = 0u; y < H; y++) {
            memcpy(dst_b + (size_t)y * w_pad, inks[id] + (size_t)y * widths[id],
                   (size_t)w * sizeof(float));
        }
        vl_dst[b] = out_valid_lens[b];
    }
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->io_arena.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
#endif

    q4_img_ocr_reader_params_t p = dsp->base_params;
    p.ink_va        = v_base + (uint64_t)lo.ink_off;
    p.valid_lens_va = v_base + (uint64_t)lo.vl_off;
    p.logits_va     = v_base + (uint64_t)lo.log_off;
    p.scratch_va    = v_base + (uint64_t)lo.scr_off;
    p.scratch_bytes = (uint64_t)lo.scr_bytes;
    p.batch_lines   = batch_lines;
    p.w_pad         = w_pad;

    int32  st = -1;
    uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_ocr_reader_run(dsp->handle,
                                            (const unsigned char *)&p,
                                            (int)sizeof(p), &st, &pc);
    if (r != 0) return Q4_OCR_ERR_UNSUP;
    if (st != 0) return (int)st; /* Preserves Q4_OCR_ERR_PREEMPTED (-14), Q4_ERR_OOM_VTCM (-5) */

    /* Read logits strictly INSIDE matched DMA_BUF_SYNC_START/END | READ bracket into a
     * private host buffer so caller never dereferences raw cached DMA-BUF memory. */
    const size_t log_elems = (size_t)batch_lines * T * NC;
    if (log_elems > dsp->host_logits_cap) {
        float *nl = (float *)realloc(dsp->host_logits, log_elems * sizeof(float));
        if (!nl) return Q4_OCR_ERR_OOM;
        dsp->host_logits     = nl;
        dsp->host_logits_cap = log_elems;
    }
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->io_arena.fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
#endif
    memcpy(dsp->host_logits, log_dst, log_elems * sizeof(float));
#if defined(Q4_OCR_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    ocr_dmabuf_sync(dsp->io_arena.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
#endif
    *out_logits = dsp->host_logits;
    if (out_pcycles) *out_pcycles = (uint64_t)pc;
    return Q4_OCR_OK;
#else
    return Q4_OCR_ERR_UNSUP;
#endif
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
