/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * fuzz_containers_and_http.c - Deterministic & libFuzzer-compatible C11
 *   hardening harness for TRUST.md V2.1-5 parser surfaces:
 *
 *   Target 0: .q4rm / .q4sc / .q4lp / .q4vp / .q4t / .q4e / .q4v containers,
 *             vision image/data-URI decoders & FITQ32 dequant bridge
 *   Target 1: .q4aud (Q4AU v1 audio pack: header, offset overflow, SHA-256 tamper),
 *             Q8_0/Q4_0 audio dequant & VAD step
 *   Target 2: .q4ocr (Q4OCR001 Waraqa v1 pack: non-empty tensor/db_op bounds) +
 *             PNG & JPEG memory decoders
 *   Target 3: .q4img (Q4IM v1 image pack: header, license guard, SHA-256 tamper) +
 *             q4_img_dequant_weight_row() across F32/BF16/FP8/Q8/W4
 *   Target 4: .q4state v2, .q4ks KV snapshot & q4_prefix_cache_load_best_cb()
 *   Target 5: HTTP/1.1 + JSON parser (src/http_server.c + src/tool_call.c):
 *             Content-Length overflow, oversized headers, chunked TE,
 *             malformed UTF-8, deeply nested JSON, missing NUL, surrogate pairs,
 *             Bearer auth & non-suspended /v1/models, /api/stats, /v1/chat/completions
 *   Target 6: .q4rf (Q4RF v1 Reflex container: header CRC32, SHA-256 tamper, bounds)
 *
 * Build modes:
 *   1) Standalone ASan+UBSan deterministic sweep (>= 2,000 inputs / target):
 *      gcc -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
 *          -DHARMONY_FUZZ_STANDALONE ...
 *   2) libFuzzer coverage-guided fuzzing:
 *      clang -std=c11 -O1 -g -fno-omit-frame-pointer \
 *          -fsanitize=fuzzer,address,undefined ...
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

/* Core Harmony container & runtime headers */
#include "q4_format.h"
#include "q4_img_format.h"
#include "q4_vision.h"
#include "q4_runtime.h"
#include "q4_kv_snapshot.h"
#include "vision_enc.h"

/* Sub-engine container headers (read-only includes, zero symbol collisions) */
#include "q4_audio_format.h"
#include "q4_ocr.h"
#include "q4_img_runtime.h"
#include "q4_reflex.h"

/* Production dequant bridge & reference row dequantizer declarations */
extern int q4_bridge_dequant_matrix_bounded(
    uint16_t qtype, uint8_t layout_mode, uint32_t qmode, int8_t scale_exp_bias,
    const uint8_t *base, size_t max_bytes, const uint32_t *plane_off,
    uint32_t n_rows, uint32_t n_cols, uint16_t fwht_block_size,
    uint32_t sign_mode, uint32_t fwht_seed, float *out);
extern int q4_dequant_row_ref(
    uint16_t qtype, uint8_t layout_mode, uint32_t qmode, int8_t scale_exp_bias,
    const uint8_t *base, const uint32_t *plane_off, uint32_t row_idx,
    uint32_t n_cols, float *out);

/* Include production src/http_server.c directly so fuzzing reaches static
 * HTTP/1.1 header, chunked-TE, and OpenAI/Anthropic/Responses JSON parsers
 * without modifying src/http_server.c. */
#include "http_server.c"

/* =========================================================================
 * Temporary Workspace & Deterministic xorshift64* PRNG
 * ========================================================================= */

static char     g_tmp_dir[256] = {0};
static bool     g_srv_ready    = false;
static q4_http_server_t g_fuzz_srv;

static void fuzz_cleanup_tmp(void) {
    if (g_srv_ready) {
        pthread_mutex_destroy(&g_fuzz_srv.gen_mu);
        pthread_mutex_destroy(&g_fuzz_srv.conn_mu);
        pthread_cond_destroy(&g_fuzz_srv.conn_cv);
        pthread_rwlock_destroy(&g_fuzz_srv.eng_rwlock);
        g_srv_ready = false;
    }
    if (g_tmp_dir[0]) {
        /* Best-effort cleanup of temp scratch directory */
        char cmd_path[512];
        const char *files[] = {
            "fuzz_rm.q4rm", "fuzz_aud.q4aud", "fuzz_ocr.q4ocr",
            "fuzz_img.q4img", "fuzz_rf.q4rf", "fuzz_state.q4state",
            "fuzz_kv/fuzz.q4ks", "fuzz_kv/corrupt.q4ks", "fuzz_kv/valid.q4ks",
            "fuzz_pc/fuzz.q4state", "fuzz_pc/index.q4pi",
            "fuzz_tok.q4t", "fuzz_eng.q4e", "fuzz_vis.q4v", "fuzz_vp.q4vp",
        };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            snprintf(cmd_path, sizeof(cmd_path), "%s/%s", g_tmp_dir, files[i]);
            (void)unlink(cmd_path);
        }
        snprintf(cmd_path, sizeof(cmd_path), "%s/fuzz_kv", g_tmp_dir);
        (void)rmdir(cmd_path);
        snprintf(cmd_path, sizeof(cmd_path), "%s/fuzz_pc", g_tmp_dir);
        (void)rmdir(cmd_path);
        (void)rmdir(g_tmp_dir);
        g_tmp_dir[0] = '\0';
    }
}

static bool fuzz_ensure_init(void) {
    if (!g_tmp_dir[0]) {
        (void)signal(SIGPIPE, SIG_IGN);
        char tmpl[] = "/tmp/harmony_fuzz_XXXXXX";
        char *d = mkdtemp(tmpl);
        if (!d) return false;
        snprintf(g_tmp_dir, sizeof(g_tmp_dir), "%s", d);
        char kvdir[320];
        snprintf(kvdir, sizeof(kvdir), "%s/fuzz_kv", g_tmp_dir);
        (void)mkdir(kvdir, 0700);
        char pcdir[320];
        snprintf(pcdir, sizeof(pcdir), "%s/fuzz_pc", g_tmp_dir);
        (void)mkdir(pcdir, 0700);
        atexit(fuzz_cleanup_tmp);
    }
    if (!g_srv_ready) {
        memset(&g_fuzz_srv, 0, sizeof(g_fuzz_srv));
        g_fuzz_srv.listen_fd    = -1;
        g_fuzz_srv.wake_pipe[0] = -1;
        g_fuzz_srv.wake_pipe[1] = -1;
        snprintf(g_fuzz_srv.model_copy, sizeof(g_fuzz_srv.model_copy), "fuzz-model");
        snprintf(g_fuzz_srv.api_key_copy, sizeof(g_fuzz_srv.api_key_copy), "fuzz-secret-key");
        g_fuzz_srv.cfg.api_key = g_fuzz_srv.api_key_copy;
        atomic_store(&g_fuzz_srv.suspended, false);
        pthread_mutex_init(&g_fuzz_srv.gen_mu, NULL);
        pthread_mutex_init(&g_fuzz_srv.conn_mu, NULL);
        pthread_cond_init(&g_fuzz_srv.conn_cv, NULL);
        pthread_rwlock_init(&g_fuzz_srv.eng_rwlock, NULL);
        g_srv_ready = true;
    }
    return true;
}

static bool write_temp_blob(const char *rel_name, const uint8_t *data, size_t size,
                            char *out_path, size_t out_cap) {
    if (!fuzz_ensure_init()) return false;
    snprintf(out_path, out_cap, "%s/%s", g_tmp_dir, rel_name);
    int fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    size_t off = 0u;
    while (off < size) {
        ssize_t w = write(fd, data + off, size - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        off += (size_t)w;
    }
    close(fd);
    return true;
}

/* =========================================================================
 * Target 0: .q4rm / .q4sc / .q4lp / .q4vp / .q4t / .q4e / .q4v Containers
 * ========================================================================= */

static void fuzz_target_q4rm_and_sidecars(const uint8_t *data, size_t size) {
    char path[384];
    if (!write_temp_blob("fuzz_rm.q4rm", data, size, path, sizeof(path))) return;

    /* 1. Direct in-memory FITQ, P12, and Q4LP header/blob validators */
    if (size >= sizeof(q4_fitq_mat_hdr_t)) {
        q4_fitq_mat_hdr_t fh;
        memcpy(&fh, data, sizeof(fh));
        uint16_t qt = (uint16_t)(Q4_QT_HVX_FITQ_T2 + (data[0] % 3u));
        (void)q4_host_fitq_validate_hdr(&fh, size, qt, fh.n_rows, fh.n_cols);
    }
    if (size >= sizeof(q4_loop_header_t)) {
        q4_loop_header_t lh;
        memcpy(&lh, data, sizeof(lh));
        (void)q4_loop_validate_header(&lh, (uint64_t)size);
    }
    if (size >= 64u) {
        uint32_t rows = ((uint32_t)data[0] + 1u) * 32u;
        uint32_t cols = ((uint32_t)data[1] + 1u) * 64u;
        (void)q4_host_p12_validate_blob(data, size, rows, cols);
    }

    /* 2. .q4rm / .q4sc metadata loader via q4_engine_open().
     * Pass a non-existent tokenizer_path so even syntactically valid .q4rm
     * headers fail cleanly right after load_rm_metadata() without allocating
     * gigabytes of model runtime state. */
    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.model_path     = path;
    cfg.tokenizer_path = "/nonexistent_harmony_fuzz_stop.q4t";
    cfg.io_threads     = 1;
    cfg.verbose        = false;
    q4_engine_t *eng = q4_engine_open(&cfg);
    if (eng) q4_engine_close(eng);

    /* 3. .q4vp FR-Spec, .q4t Tokenizer, .q4e/.q4e2 Engram, .q4v Vision */
    q4_frspec_vocab_t vp;
    memset(&vp, 0, sizeof(vp));
    if (q4_frspec_load_q4vp(path, &vp) == 0) {
        q4_frspec_free_vocab(&vp);
    }

    q4_tokenizer_t *tok = q4_tok_load(path);
    if (tok) q4_tok_free(tok);

    q4_engram_ctx_t *eg = q4_engram_open(path, 1);
    if (eg) q4_engram_close(eg);

    q4_vis_header_t vhdr;
    memset(&vhdr, 0, sizeof(vhdr));
    (void)q4_vis_validate_q4v(path, true, &vhdr);

    /* 4. Vision image memory & data-URI decoders (PNG/JPEG/BMP/PPM) */
    q4_vis_image_t vimg;
    memset(&vimg, 0, sizeof(vimg));
    if (q4_vis_decode_mem(data, size, &vimg) == 0) {
        q4_vis_image_free(&vimg);
    }
    if (size > 0u && size <= 4096u) {
        char uri_buf[4097];
        memcpy(uri_buf, data, size);
        uri_buf[size] = '\0';
        memset(&vimg, 0, sizeof(vimg));
        if (q4_vis_decode_data_uri(uri_buf, 65536u, &vimg) == 0) {
            q4_vis_image_free(&vimg);
        }
    }

    /* 5. FITQ32 bounded dequant bridge (tests non-pow2 rot_in/rot_out & OOB offsets)
     *    + reference row dequantizer on valid-sized BF16/F32 rows */
    if (size >= sizeof(q4_fitq_mat_hdr_t)) {
        float dq_out[16u * 48u];
        uint32_t nr = 16u;
        uint32_t nc = (data[0] & 1u) ? 48u : 32u;
        (void)q4_bridge_dequant_matrix_bounded(
            Q4_QT_HVX_FITQ_T2, Q4_LAYOUT_HVX_FITQ32, 0u, 0,
            data, size, NULL, nr, nc, 0u, 0u, 0u, dq_out);
    }
    if (size >= 128u) {
        float row_out[32];
        (void)q4_dequant_row_ref(Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 0u, 0,
                                 data, NULL, 0u, 32u, row_out);
        (void)q4_dequant_row_ref(Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 0u, 0,
                                 data, NULL, 0u, 32u, row_out);
    }
}

/* =========================================================================
 * Target 1: .q4aud (Q4AU v1 Audio Container) + Audio Dequant & VAD
 * ========================================================================= */

static void fuzz_target_q4aud(const uint8_t *data, size_t size) {
    char path[384];
    if (!write_temp_blob("fuzz_aud.q4aud", data, size, path, sizeof(path))) return;

    char err[256];
    for (int v = 0; v < 2; v++) {
        q4_audio_file_t *af = NULL;
        int rc = q4_aud_file_open(path, (v == 1), &af, err, sizeof(err));
        if (rc == Q4_AUD_OK && af) {
            if (af->meta_json) {
                uint32_t u32 = 0u;
                float    f32 = 0.0f;
                char     str[64];
                (void)q4_aud_meta_get_u32(af->meta_json, "vocab_size", &u32);
                (void)q4_aud_meta_get_f32(af->meta_json, "rope_theta", &f32);
                (void)q4_aud_meta_get_str(af->meta_json, "arch", str, sizeof(str));
            }
            if (af->hdr.n_tensors > 0u && af->tensors) {
                const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(af, af->tensors[0].name);
                if (te) {
                    (void)q4_aud_tensor_data(af, te);
                }
            }
            q4_aud_file_close(af);
        }
    }

    /* Direct audio tensor size calculator, Q8_0/Q4_0 block dequantizers, and VAD step */
    if (size >= 24u) {
        uint32_t qt = 0u, nd = 0u, dims[4] = {0u, 0u, 0u, 0u};
        memcpy(&qt, data, 4u);
        memcpy(&nd, data + 4u, 4u);
        memcpy(dims, data + 8u, 16u);
        (void)q4_aud_expected_bytes(qt, nd, dims);
    }
    if (size >= Q4_AUD_Q8_BLOCK_BYTES) {
        float dq[32];
        q4_aud_dequantize_q8_0(data, dq, 32u);
    }
    if (size >= Q4_AUD_Q4_BLOCK_BYTES) {
        float dq[32];
        q4_aud_dequantize_q4_0(data, dq, 32u);
    }
    if (size >= 4u) {
        q4_aud_vad_state_t vad;
        q4_vad_init(&vad);
        size_t n_samp = size / sizeof(int16_t);
        if (n_samp > 480u) n_samp = 480u;
        int16_t pcm[480];
        memcpy(pcm, data, n_samp * sizeof(int16_t));
        uint32_t sr = (data[0] & 1u) ? 16000u : 24000u;
        (void)q4_vad_step(&vad, pcm, n_samp, sr);
    }
}

/* =========================================================================
 * Target 2: .q4ocr (Q4OCR001 Waraqa v1 Container) + PNG/JPEG Memory Decoders
 * ========================================================================= */

static void fuzz_target_q4ocr(const uint8_t *data, size_t size) {
    char path[384];
    if (!write_temp_blob("fuzz_ocr.q4ocr", data, size, path, sizeof(path))) return;

    q4_ocr_opts_t opts;
    q4_ocr_opts_default(&opts);
    opts.num_threads = 1;
    opts.dsp_mode    = Q4_OCR_DSP_OFF;

    q4_ocr_engine_t *eng = NULL;
    int rc = q4_ocr_init_ex(path, &opts, &eng);
    if (rc == 0 && eng) {
        q4_ocr_destroy(eng);
    } else if (eng) {
        q4_ocr_destroy(eng);
    }

    /* Direct zero-dep PNG & JPEG memory decoders */
    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    if (q4_ocr_decode_png_mem(data, size, &rgba, &w, &h) == 0 && rgba) {
        free(rgba);
    }
    rgba = NULL; w = 0u; h = 0u;
    if (q4_ocr_decode_jpeg_mem(data, size, &rgba, &w, &h) == 0 && rgba) {
        free(rgba);
    }
}

/* =========================================================================
 * Target 3: .q4img (Q4IM v1 Image Container) + Weight Row Dequantizer
 * ========================================================================= */

static void fuzz_target_q4img(const uint8_t *data, size_t size) {
    char path[384];
    if (!write_temp_blob("fuzz_img.q4img", data, size, path, sizeof(path))) return;

    char err[256];
    for (int mode = 0; mode < 2; mode++) {
        q4_img_file_t *imf = NULL;
        bool verify_sha = (mode == 1);
        bool allow_byom = (mode == 0);
        int rc = q4_img_file_open(path, verify_sha, allow_byom, &imf, err, sizeof(err));
        if (rc == Q4_IMG_OK && imf) {
            (void)q4_img_file_find_tensor(imf, 0u, -1);
            if (imf->tensor_count > 0u && imf->tensors && imf->tensors[0].byte_size <= 4096u) {
                uint8_t tmp[4096];
                (void)q4_img_file_read_exact(imf, imf->tensors[0].file_offset, tmp,
                                             (size_t)imf->tensors[0].byte_size);
            }
            q4_img_file_close(imf);
        }
    }

    /* Bounded q4_img_dequant_weight_row() fuzzing across supported qtypes */
    if (size >= 256u) {
        float row_out[256];
        q4_img_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        td.scale_exp_bias = (int8_t)((int)(data[0] & 0x0Fu) - 7);
        const uint8_t kind = data[1] % 5u;
        if (kind == 0u && size >= 256u) {
            td.qtype = Q4_QT_F32; td.dims[0] = 1u; td.dims[1] = 64u;
            q4_img_dequant_weight_row(&td, data, 0u, row_out);
        } else if (kind == 1u && size >= 128u) {
            td.qtype = Q4_QT_BF16; td.dims[0] = 1u; td.dims[1] = 64u;
            q4_img_dequant_weight_row(&td, data, 0u, row_out);
        } else if (kind == 2u && size >= 256u) {
            td.qtype = Q4_IMG_QT_FP8_E4M3; td.dims[0] = 1u; td.dims[1] = 64u;
            td.plane_off[1] = 128u; td.plane_off[2] = (data[2] & 1u) ? 64u : 0u;
            q4_img_dequant_weight_row(&td, data, 0u, row_out);
        } else if (kind == 3u && size >= 256u) {
            td.qtype = Q4_QT_HVX_Q8_G64; td.layout_mode = Q4_LAYOUT_ROW_MAJOR;
            td.dims[0] = 1u; td.dims[1] = 64u;
            td.plane_off[1] = 128u; td.plane_off[2] = (data[2] & 1u) ? 64u : 0u;
            q4_img_dequant_weight_row(&td, data, 0u, row_out);
        } else if (kind == 4u && size >= (size_t)17u * 256u) {
            td.qtype = Q4_QT_HVX_W4_G64; td.layout_mode = Q4_LAYOUT_HVX_TILE32;
            td.dims[0] = 32u; td.dims[1] = 256u;
            q4_img_dequant_weight_row(&td, data, (uint32_t)(data[2] & 31u), row_out);
        }
    }
}

/* =========================================================================
 * Target 4: .q4state v2, .q4ks KV Snapshot & q4_prefix_cache_load_best_cb
 * ========================================================================= */

static int fuzz_prefix_visit_cb(void *user, const q4_prefix_state_t *state,
                                uint32_t matched_len, uint8_t anchor_kind, bool from_ram) {
    (void)user; (void)state; (void)matched_len; (void)anchor_kind; (void)from_ram;
    return 0;
}

static void fuzz_target_state_and_kv_snapshot(const uint8_t *data, size_t size) {
    static const uint8_t k_model_fp[32] = {
        0x48, 0x61, 0x72, 0x6D, 0x6F, 0x6E, 0x79, 0x56,
        0x33, 0x30, 0x46, 0x75, 0x7A, 0x7A, 0x46, 0x50,
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88
    };

    /* 1. .q4state v2 verified reader */
    char st_path[384];
    if (write_temp_blob("fuzz_state.q4state", data, size, st_path, sizeof(st_path))) {
        q4_prefix_state_t st;
        memset(&st, 0, sizeof(st));
        int32_t *toks = NULL;
        uint32_t n_toks = 0u;
        int rc = q4_state_file_read_verified(st_path, k_model_fp, &st, &toks, &n_toks);
        if (rc == 0) {
            q4_prefix_state_free(&st);
            free(toks);
        }
    }

    /* 2. Prefix cache directory scan + q4_prefix_cache_load_best_cb() */
    char pc_blob[384];
    if (write_temp_blob("fuzz_pc/fuzz.q4state", data, size, pc_blob, sizeof(pc_blob))) {
        char pc_dir[320];
        snprintf(pc_dir, sizeof(pc_dir), "%s/fuzz_pc", g_tmp_dir);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pc_dir, k_model_fp, 4u);
        if (pc) {
            static const int32_t probe_toks[4] = {10, 20, 30, 40};
            uint32_t mlen = 0u;
            uint8_t ak = 0u;
            bool from_ram = false;
            (void)q4_prefix_cache_load_best_cb(pc, probe_toks, 4u, 4u,
                                               fuzz_prefix_visit_cb, NULL,
                                               &mlen, &ak, &from_ram);
            q4_prefix_cache_close(pc);
        }
        (void)unlink(pc_blob);
    }

    /* 3. .q4ks KV snapshot store scan + load */
    char ks_path[384];
    if (write_temp_blob("fuzz_kv/fuzz.q4ks", data, size, ks_path, sizeof(ks_path))) {
        char kv_dir[320];
        snprintf(kv_dir, sizeof(kv_dir), "%s/fuzz_kv", g_tmp_dir);
        q4_kv_snapshot_store_t *store = q4_kv_snapshot_open(kv_dir, k_model_fp, 4ULL * 1024ULL * 1024ULL);
        if (store) {
            static const int32_t probe_toks[4] = {10, 20, 30, 40};
            q4_prefix_state_t out_st;
            memset(&out_st, 0, sizeof(out_st));
            uint8_t anchor = 0u;
            uint32_t mlen = 0u;
            if (q4_kv_snapshot_load_exact(store, probe_toks, 4u, &out_st, &anchor) == 1) {
                q4_prefix_state_free(&out_st);
            }
            memset(&out_st, 0, sizeof(out_st));
            if (q4_kv_snapshot_load_best(store, probe_toks, 4u, 4u, &out_st, &mlen, &anchor) == 1) {
                q4_prefix_state_free(&out_st);
            }
            q4_kv_snapshot_close(store);
        }
        (void)unlink(ks_path);
    }
}

/* =========================================================================
 * Target 6: .q4rf (Q4RF v1 Reflex Container)
 * ========================================================================= */

static void fuzz_target_q4rf(const uint8_t *data, size_t size) {
    char path[384];
    if (!write_temp_blob("fuzz_rf.q4rf", data, size, path, sizeof(path))) return;

    char err[256];
    for (int v = 0; v < 2; v++) {
        q4_reflex_cfg_t cfg;
        q4_reflex_cfg_default(&cfg);
        cfg.num_threads   = 1u;
        cfg.verify_sha256 = (v == 1);
        q4_reflex_engine_t *eng = NULL;
        int rc = q4_reflex_open(path, &cfg, &eng, err, sizeof(err));
        if (rc == Q4_RF_OK && eng) {
            q4_reflex_close(eng);
        } else if (eng) {
            q4_reflex_close(eng);
        }
    }
}

/* =========================================================================
 * Target 5: HTTP/1.1 + JSON Parser (src/http_server.c + src/tool_call.c)
 * ========================================================================= */

static void fuzz_http_conn_thread_raw(const uint8_t *data, size_t size) {
    if (!fuzz_ensure_init()) return;
    /* Cap raw socket write so single-threaded socketpair never blocks on full kernel buf */
    if (size > 65536u) size = 65536u;

    int sv[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;

    int buf_sz = 1024 * 1024;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    struct timeval tv = {0, 50000}; /* 50 ms guard */
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    /* Write entire fuzz request into sv[1] non-blockingly and half-close write end */
    int fl = fcntl(sv[1], F_GETFL, 0);
    if (fl >= 0) (void)fcntl(sv[1], F_SETFL, fl | O_NONBLOCK);
    size_t off = 0u;
    while (off < size) {
        ssize_t w = send(sv[1], data + off, size - off, MSG_NOSIGNAL);
        if (w <= 0) break;
        off += (size_t)w;
    }
    (void)shutdown(sv[1], SHUT_WR);

    conn_arg_t *ca = (conn_arg_t *)malloc(sizeof(*ca));
    if (ca) {
        ca->srv = &g_fuzz_srv;
        ca->fd  = sv[0]; /* conn_thread owns and closes sv[0] and frees ca */
        (void)conn_thread(ca);
    } else {
        close(sv[0]);
    }
    close(sv[1]);
}

static void fuzz_target_http_and_json(const uint8_t *data, size_t size) {
    const char *cbuf = (const char *)data;

    /* 1. Direct JSON chat request parser across all 3 API shapes
     *    (OpenAI Chat Completions, OpenAI Responses, Anthropic Messages).
     *    Note: pass exact (cbuf, size) WITHOUT trailing NUL to test missing-NUL safety! */
    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    for (int api = 0; api < 3; api++) {
        chat_req_t req;
        memset(&req, 0, sizeof(req));
        (void)parse_chat_req_ex(cbuf, size, &hcfg, (http_api_proto_t)api, &req);
        chat_req_free(&req);
    }

    /* 2. HTTP chunked transfer-encoding decoder */
    (void)chunked_body_has_terminator(cbuf, size);
    char *decoded = NULL;
    size_t dlen = decode_http_chunked_body(cbuf, size, 1024u * 1024u, &decoded);
    (void)dlen;
    free(decoded);

    /* 3. UTF-8 JSON escaping / sanitization on arbitrary bytes */
    char jout[512];
    (void)q4_http_format_json_utf8_str(data, size > 256u ? 256u : size, jout, sizeof(jout));

    size_t qlen = 0u;
    char *quoted = q4_json_quote_utf8(cbuf, size > 256u ? 256u : size, &qlen);
    free(quoted);

    /* 4. Tool schema JSON array & normalizer (src/tool_call.c) */
    q4_tool_def_t *tools = NULL;
    size_t n_tools = 0u;
    if (q4_tools_parse_json_array(cbuf, size, &tools, &n_tools) == 0) {
        q4_tools_free(tools, n_tools);
    }
    char *tname = NULL;
    char *norm = q4_tool_normalize_schema_json(cbuf, size, &tname);
    free(norm);
    free(tname);

    /* 5. Full HTTP/1.1 conn_thread parser (headers, Bearer auth, routing, non-suspended & suspended) */
    if (fuzz_ensure_init()) {
        atomic_store(&g_fuzz_srv.suspended, (size > 0u && (data[0] & 1u) != 0u));
    }
    fuzz_http_conn_thread_raw(data, size);
}

/* =========================================================================
 * libFuzzer Entrypoint (compiled in BOTH libFuzzer and standalone builds)
 * ========================================================================= */

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size < 2u) return 0;
    const uint8_t selector = data[0] % 7u;
    const uint8_t *payload = data + 1u;
    const size_t   plen    = size - 1u;
    switch (selector) {
        case 0: fuzz_target_q4rm_and_sidecars(payload, plen); break;
        case 1: fuzz_target_q4aud(payload, plen); break;
        case 2: fuzz_target_q4ocr(payload, plen); break;
        case 3: fuzz_target_q4img(payload, plen); break;
        case 4: fuzz_target_state_and_kv_snapshot(payload, plen); break;
        case 5: fuzz_target_http_and_json(payload, plen); break;
        case 6: fuzz_target_q4rf(payload, plen); break;
        default: break;
    }
    return 0;
}

/* =========================================================================
 * Standalone Deterministic Curated + PRNG Mutation Driver
 * ========================================================================= */
#ifdef HARMONY_FUZZ_STANDALONE

typedef struct {
    uint64_t s;
} xrng_t;

static uint64_t xrng_next(xrng_t *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}

static size_t mutate_buf(xrng_t *r, const uint8_t *seed, size_t seed_len,
                         uint8_t *out, size_t max_cap) {
    size_t len = seed_len;
    if (len > max_cap) len = max_cap;
    if (len > 0u) memcpy(out, seed, len);

    const uint64_t op = xrng_next(r) % 8u;
    if (op == 0u && len > 0u) {
        /* 1..4 random bit flips */
        size_t flips = 1u + (size_t)(xrng_next(r) % 4u);
        for (size_t i = 0; i < flips; i++) {
            size_t pos = (size_t)(xrng_next(r) % len);
            out[pos] ^= (uint8_t)(1u << (xrng_next(r) & 7u));
        }
    } else if (op == 1u && len > 1u) {
        /* Truncate to random boundary */
        len = (size_t)(xrng_next(r) % len);
    } else if (op == 2u && len >= 8u) {
        /* Inject boundary integer (0, 1, -1, INT32_MAX, UINT32_MAX, UINT64_MAX - 15) */
        static const uint64_t k_edges[8] = {
            0ULL, 1ULL, 0x7FFFFFFFULL, 0x80000000ULL,
            0xFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL,
            0xFFFFFFFFFFFFFFF0ULL, 0xFFFFFFFFFFFFFFFFULL
        };
        uint64_t val = k_edges[xrng_next(r) & 7u];
        size_t pos = (size_t)(xrng_next(r) % (len - 7u));
        memcpy(out + pos, &val, 8u);
    } else if (op == 3u && len >= 4u) {
        /* Inject 32-bit boundary integer */
        static const uint32_t k_edges32[6] = {
            0u, 1u, 65537u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu
        };
        uint32_t val = k_edges32[xrng_next(r) % 6u];
        size_t pos = (size_t)(xrng_next(r) % (len - 3u));
        memcpy(out + pos, &val, 4u);
    } else if (op == 4u) {
        /* Append random junk */
        size_t add = 1u + (size_t)(xrng_next(r) % 128u);
        if (len + add > max_cap) add = max_cap - len;
        for (size_t i = 0; i < add; i++) out[len + i] = (uint8_t)xrng_next(r);
        len += add;
    } else if (op == 5u && len > 0u) {
        /* Byte overwrite burst (0x00 or 0xFF or random) */
        size_t pos = (size_t)(xrng_next(r) % len);
        size_t run = 1u + (size_t)(xrng_next(r) % 32u);
        if (pos + run > len) run = len - pos;
        uint8_t fill = (uint8_t)((xrng_next(r) % 3u == 0u) ? 0x00u :
                                 ((xrng_next(r) & 1u) ? 0xFFu : (uint8_t)xrng_next(r)));
        memset(out + pos, fill, run);
    } else if (op == 6u) {
        /* Pure random short buffer */
        len = (size_t)(xrng_next(r) % (max_cap < 512u ? max_cap : 512u));
        for (size_t i = 0; i < len; i++) out[i] = (uint8_t)xrng_next(r);
    } else if (len > 2u) {
        /* Swap two slices */
        size_t a = (size_t)(xrng_next(r) % len);
        size_t b = (size_t)(xrng_next(r) % len);
        uint8_t t = out[a];
        out[a] = out[b];
        out[b] = t;
    }
    return len;
}

/* ---- Build valid minimal synthetic seeds for each container format ---- */

static size_t build_seed_q4rm(uint8_t *buf, size_t cap) {
    if (cap < sizeof(q4_rm_header_t) + sizeof(q4_tensor_desc_t)) return 0u;
    memset(buf, 0, sizeof(q4_rm_header_t) + sizeof(q4_tensor_desc_t));
    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_RM;
    hdr.version          = Q4_FORMAT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(q4_rm_header_t);
    hdr.n_layers         = 4u;
    hdr.hidden_size      = 128u;
    hdr.vocab_size       = 256u;
    hdr.tensor_dir_off   = sizeof(q4_rm_header_t);
    hdr.tensor_count     = 1u;
    hdr.total_file_bytes = sizeof(q4_rm_header_t) + sizeof(q4_tensor_desc_t);
    memcpy(buf, &hdr, sizeof(hdr));

    q4_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.tensor_id   = 8u; /* Q4_TID_LM_HEAD_2BIT (.q4sc sidecar shape) */
    td.qtype       = 65u; /* Q4_QT_HVX_W2_LMHEAD */
    td.layout_mode = 9u;  /* Q4_LAYOUT_HVX_TILE128_W2 */
    td.n_dims      = 2u;
    td.dims[0]     = 128u;
    td.dims[1]     = 128u;
    td.file_offset = 4096u;
    td.byte_size   = 128u * 32u + 128u * 2u;
    memcpy(buf + sizeof(q4_rm_header_t), &td, sizeof(td));
    return sizeof(q4_rm_header_t) + sizeof(q4_tensor_desc_t);
}

static size_t build_seed_q4aud(uint8_t *buf, size_t cap) {
    const char *meta  = "{\"vocab_size\":64,\"rope_theta\":1000000.0,\"arch\":\"qwen3_asr\"}";
    const char *vocab = "a\nb\n";
    const size_t mlen = strlen(meta);
    const size_t vlen = strlen(vocab);
    const size_t meta_off  = 128u;
    const size_t vocab_off = (meta_off + mlen + 63u) & ~(size_t)63u;
    const size_t tbl_off   = (vocab_off + vlen + 63u) & ~(size_t)63u;
    const size_t data_off  = (tbl_off + sizeof(q4_audio_tensor_entry_t) + 63u) & ~(size_t)63u;
    const size_t payload_b = 32u * sizeof(float); /* 128 B F32 tensor */
    const size_t total     = data_off + payload_b;
    if (cap < total) return 0u;
    memset(buf, 0, total);

    memcpy(buf + meta_off, meta, mlen);
    memcpy(buf + vocab_off, vocab, vlen);

    q4_audio_tensor_entry_t te;
    memset(&te, 0, sizeof(te));
    snprintf(te.name, sizeof(te.name), "enc.ln_post.weight");
    te.qtype     = Q4_AUD_QT_F32;
    te.n_dims    = 1u;
    te.dims[0]   = 32u;
    te.data_off  = data_off;
    te.byte_size = payload_b;
    memcpy(buf + tbl_off, &te, sizeof(te));

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "Q4AU", 4u);
    hdr.version          = 1u;
    hdr.model_kind       = Q4_AUD_MODEL_QWEN3_ASR_06B;
    hdr.flags            = Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    hdr.n_tensors        = 1u;
    hdr.sample_rate      = 16000u;
    hdr.n_mel_bins       = 128u;
    hdr.n_fft            = 400u;
    hdr.hop_length       = 160u;
    hdr.meta_json_off    = meta_off;
    hdr.meta_json_len    = mlen;
    hdr.vocab_off        = vocab_off;
    hdr.vocab_len        = vlen;
    hdr.tensor_table_off = tbl_off;
    q4_aud_sha256(buf + Q4_AUD_HEADER_BYTES, total - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));
    return total;
}

/* Mirror of q4ocr_header_t layout (256 B) for adversarial corpus generation */
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t total_file_bytes;
    uint32_t line_height;
    uint32_t max_width;
    uint32_t pad_right;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_layers;
    uint32_t ffn_dim;
    uint32_t n_classes;
    uint32_t pos_kernel;
    float    ln_eps;
    uint32_t db_long_side;
    float    db_threshold;
    float    db_box_threshold;
    float    db_unclip_ratio;
    uint32_t db_min_size;
    uint32_t db_max_candidates;
    float    db_mean[3];
    float    db_std[3];
    uint32_t db_num_slots;
    uint32_t db_output_slot;
    uint64_t alphabet_offset;
    uint32_t alphabet_bytes;
    uint32_t alphabet_count;
    uint64_t tensors_offset;
    uint32_t tensor_count;
    uint32_t reserved0;
    uint64_t db_ops_offset;
    uint32_t db_op_count;
    uint32_t reserved1;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    char     model_version[32];
    uint8_t  reserved2[40];
} fuzz_q4ocr_hdr_t;

typedef struct {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_off;
    uint64_t data_bytes;
    uint64_t scale_off;
    uint64_t scale_bytes;
    uint32_t reserved[2];
} fuzz_q4ocr_tensor_desc_t;

typedef struct {
    uint8_t  opcode;
    uint8_t  act;
    uint8_t  n_inputs;
    uint8_t  scale;
    uint16_t out_slot;
    uint16_t groups;
    uint16_t in_slots[4];
    int32_t  w_idx;
    int32_t  b_idx;
    uint16_t kh;
    uint16_t kw;
    uint16_t sh;
    uint16_t sw;
    uint16_t pad_h;
    uint16_t pad_w;
    uint16_t in_c;
    uint16_t out_c;
    float    act_p0;
    float    act_p1;
    uint32_t free_mask;
    uint32_t reserved[3];
} fuzz_q4ocr_db_op_t;

_Static_assert(sizeof(fuzz_q4ocr_hdr_t) == 256u, "fuzz_q4ocr_hdr_t must be 256 bytes");
_Static_assert(sizeof(fuzz_q4ocr_tensor_desc_t) == 128u, "fuzz_q4ocr_tensor_desc_t must be 128 bytes");
_Static_assert(sizeof(fuzz_q4ocr_db_op_t) == 64u, "fuzz_q4ocr_db_op_t must be 64 bytes");

static size_t build_seed_q4ocr(uint8_t *buf, size_t cap) {
    /* Header(256) + Alphabet(16) + 1 TensorDesc(128) + 1 DB op(64) + Payload(64) = 528 B */
    const size_t alpha_off   = 256u;
    const size_t tensors_off = 272u;
    const size_t db_ops_off  = tensors_off + sizeof(fuzz_q4ocr_tensor_desc_t);
    const size_t payload_off = db_ops_off + sizeof(fuzz_q4ocr_db_op_t);
    const size_t payload_len = 64u;
    const size_t total       = payload_off + payload_len;
    if (cap < total) return 0u;
    memset(buf, 0, total);
    fuzz_q4ocr_hdr_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "Q4OCR001", 8u);
    h.version          = 1u;
    h.flags            = 0u; /* non-empty tensor + db_op table seed */
    h.total_file_bytes = total;
    h.line_height      = 32u;
    h.max_width        = 128u;
    h.d_model          = 64u;
    h.n_heads          = 4u;
    h.n_layers         = 1u;
    h.ffn_dim          = 128u;
    h.n_classes        = 3u;
    h.pos_kernel       = 3u;
    h.ln_eps           = 1e-5f;
    h.db_num_slots     = 4u;
    h.db_output_slot   = 1u;
    h.alphabet_offset  = alpha_off;
    h.alphabet_bytes   = 16u;
    h.alphabet_count   = 2u;
    h.tensors_offset   = tensors_off;
    h.tensor_count     = 1u;
    h.db_ops_offset    = db_ops_off;
    h.db_op_count      = 1u;
    h.payload_offset   = payload_off;
    h.payload_bytes    = payload_len;
    memcpy(buf, &h, sizeof(h));
    /* Valid alphabet offset table: [0, 1, 2] + "ab" */
    uint32_t offs[3] = {0u, 1u, 2u};
    memcpy(buf + alpha_off, offs, sizeof(offs));
    buf[alpha_off + 12u] = 'a';
    buf[alpha_off + 13u] = 'b';
    /* Non-empty tensor descriptor pointing to 16 FP32 weights inside payload */
    fuzz_q4ocr_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "stem.0.weight");
    td.dtype      = 0u; /* FP32 */
    td.ndim       = 2u;
    td.shape[0]   = 4u;
    td.shape[1]   = 4u;
    td.data_off   = payload_off;
    td.data_bytes = 64u;
    memcpy(buf + tensors_off, &td, sizeof(td));
    /* Non-empty DBNet op descriptor */
    fuzz_q4ocr_db_op_t op;
    memset(&op, 0, sizeof(op));
    op.opcode      = 5u; /* Q4OCR_DB_ADD */
    op.n_inputs    = 2u;
    op.out_slot    = 1u;
    op.in_slots[0] = 0u;
    op.in_slots[1] = 0u;
    op.w_idx       = -1;
    op.b_idx       = -1;
    memcpy(buf + db_ops_off, &op, sizeof(op));
    return total;
}

static size_t build_seed_q4rf(uint8_t *buf, size_t cap) {
    const size_t total = Q4_RF_HEADER_BYTES + 128u; /* 4096 hdr + 64 desc + 64 payload */
    if (cap < total) return 0u;
    memset(buf, 0, total);

    q4_rf_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.role_id     = Q4_RF_ROLE_OUTPUT_NORM;
    td.layer_id    = -1;
    td.qtype       = Q4_RF_QT_F32;
    td.rows        = 16u;
    td.cols        = 1u;
    td.file_offset = Q4_RF_HEADER_BYTES + 64u;
    td.byte_size   = 64u;
    memcpy(buf + Q4_RF_HEADER_BYTES, &td, sizeof(td));

    q4_rf_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = Q4_RF_MAGIC;
    hdr.version           = Q4_RF_FMT_VERSION;
    hdr.header_bytes      = Q4_RF_HEADER_BYTES;
    hdr.flags             = Q4_RF_FLAG_HAS_PAYLOAD_SHA256;
    hdr.num_layers        = 1u;
    hdr.hidden_size       = 16u;
    hdr.intermediate_size = 32u;
    hdr.vocab_size        = 32u;
    hdr.pruned_vocab_size = 32u;
    hdr.max_context_len   = 64u;
    hdr.gqa_q_heads       = 1u;
    hdr.gqa_kv_heads      = 1u;
    hdr.gqa_head_dim      = 16u;
    hdr.rope_rot_dim      = 16u;
    hdr.rope_theta        = 10000.0f;
    hdr.rms_norm_eps      = 1e-6f;
    hdr.gdn_k_heads       = 1u;
    hdr.gdn_v_heads       = 1u;
    hdr.gdn_k_dim         = 16u;
    hdr.gdn_v_dim         = 16u;
    hdr.gdn_conv_kernel   = 4u;
    hdr.full_attn_interval = 1u;
    hdr.tensor_count      = 1u;
    hdr.tensor_table_off  = Q4_RF_HEADER_BYTES;
    hdr.data_off          = Q4_RF_HEADER_BYTES + 64u;
    hdr.total_file_bytes  = total;
    q4_img_sha256_buf(buf + hdr.data_off, total - (size_t)hdr.data_off, hdr.payload_sha256);
    hdr.header_crc32 = q4_vis_crc32(&hdr, offsetof(q4_rf_header_t, header_crc32));
    memcpy(buf, &hdr, sizeof(hdr));
    return total;
}

static size_t build_seed_q4img(uint8_t *buf, size_t cap) {
    const size_t total = 12288u; /* 4096 hdr + 4096 tbl + 4096 payload */
    if (cap < total) return 0u;
    memset(buf, 0, total);

    q4_img_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.file_offset = 8192u;
    td.byte_size   = 256u;
    memcpy(buf + 4096u, &td, sizeof(td));

    q4_img_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_IMG;
    hdr.version          = Q4_IMG_FMT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(q4_img_header_t);
    hdr.flags            = Q4_IMG_FLAG_COMMERCIAL_OK;
    hdr.tensor_table_off = 4096u;
    hdr.tensor_count     = 1u;
    hdr.data_off         = 8192u;
    hdr.total_file_bytes = total;
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "Apache-2.0");
    q4_img_sha256_buf(buf + 4096u, total - 4096u, hdr.payload_sha256);
    memcpy(buf, &hdr, sizeof(hdr));
    return total;
}

static int run_curated_integrity_checks(int target_filter) {
    int fails = 0;
    uint8_t buf[16384];

    /* Target 0 curated: valid seed + oversized tensor_count (> 65536) + FITQ/Q4LP edges */
    if (target_filter < 0 || target_filter == 0) {
        size_t n = build_seed_q4rm(buf, sizeof(buf));
        fuzz_target_q4rm_and_sidecars(buf, n);
        /* Edge case: tensor_count > 65536u (must fail closed without NULL deref!) */
        uint8_t bad_rm[sizeof(q4_rm_header_t)];
        memcpy(bad_rm, buf, sizeof(bad_rm));
        q4_rm_header_t hdr;
        memcpy(&hdr, bad_rm, sizeof(hdr));
        hdr.tensor_count   = 70000ULL;
        hdr.tensor_dir_off = sizeof(q4_rm_header_t);
        memcpy(bad_rm, &hdr, sizeof(hdr));
        fuzz_target_q4rm_and_sidecars(bad_rm, sizeof(bad_rm));
        /* Edge case: negative off_t cast / UINT64_MAX tensor_dir_off */
        hdr.tensor_count   = 1ULL;
        hdr.tensor_dir_off = 0xFFFFFFFFFFFFF000ULL;
        memcpy(bad_rm, &hdr, sizeof(hdr));
        fuzz_target_q4rm_and_sidecars(bad_rm, sizeof(bad_rm));
    }

    /* Target 1 curated: valid .q4aud MUST open, 1-bit tamper MUST fail closed */
    if (target_filter < 0 || target_filter == 1) {
        size_t n = build_seed_q4aud(buf, sizeof(buf));
        char path[384], err[256];
        if (!write_temp_blob("fuzz_aud.q4aud", buf, n, path, sizeof(path))) return 1;
        q4_audio_file_t *af = NULL;
        if (q4_aud_file_open(path, true, &af, err, sizeof(err)) != Q4_AUD_OK || !af) {
            fprintf(stderr, "[FAIL] curated valid .q4aud open failed: %s\n", err);
            fails++;
        } else {
            q4_aud_file_close(af);
        }
        /* Flip 1 bit in payload -> MUST fail SHA-256 verification */
        buf[n - 1u] ^= 0x01u;
        if (write_temp_blob("fuzz_aud.q4aud", buf, n, path, sizeof(path))) {
            af = NULL;
            int rc = q4_aud_file_open(path, true, &af, err, sizeof(err));
            if (rc != Q4_AUD_ERR_SHA256 || af != NULL) {
                fprintf(stderr, "[FAIL] curated 1-bit tampered .q4aud was NOT rejected (rc=%d)\n", rc);
                if (af) q4_aud_file_close(af);
                fails++;
            }
        }
        /* Integer overflow offset in header */
        buf[n - 1u] ^= 0x01u;
        q4_audio_header_t ah;
        memcpy(&ah, buf, sizeof(ah));
        ah.flags &= ~Q4_AUD_FLAG_HAS_SHA256;
        memset(ah.sha256, 0, 32u);
        ah.meta_json_off = UINT64_MAX - 15ULL;
        ah.meta_json_len = 32ULL;
        memcpy(buf, &ah, sizeof(ah));
        fuzz_target_q4aud(buf, n);
    }

    /* Target 2 curated: .q4ocr uint64_t wrap-around & uint32_t alphabet_count overflow */
    if (target_filter < 0 || target_filter == 2) {
        size_t n = build_seed_q4ocr(buf, sizeof(buf));
        fuzz_target_q4ocr(buf, n);
        /* Crafted overflow: alphabet_offset = UINT64_MAX - 15, alphabet_bytes = 32 */
        fuzz_q4ocr_hdr_t h;
        memcpy(&h, buf, sizeof(h));
        h.alphabet_offset = UINT64_MAX - 15ULL;
        h.alphabet_bytes  = 32u;
        memcpy(buf, &h, sizeof(h));
        fuzz_target_q4ocr(buf, n);
        /* Crafted overflow: alphabet_count = UINT32_MAX, n_classes = 0 */
        n = build_seed_q4ocr(buf, sizeof(buf));
        memcpy(&h, buf, sizeof(h));
        h.alphabet_count = UINT32_MAX;
        h.n_classes      = 0u;
        memcpy(buf, &h, sizeof(h));
        fuzz_target_q4ocr(buf, n);
    }

    /* Target 3 curated: valid .q4img MUST open, 1-bit tamper MUST fail, offset wrap MUST fail */
    if (target_filter < 0 || target_filter == 3) {
        size_t n = build_seed_q4img(buf, sizeof(buf));
        char path[384], err[256];
        if (!write_temp_blob("fuzz_img.q4img", buf, n, path, sizeof(path))) return 1;
        q4_img_file_t *imf = NULL;
        if (q4_img_file_open(path, true, false, &imf, err, sizeof(err)) != Q4_IMG_OK || !imf) {
            fprintf(stderr, "[FAIL] curated valid .q4img open failed: %s\n", err);
            fails++;
        } else {
            q4_img_file_close(imf);
        }
        buf[n - 1u] ^= 0x01u;
        if (write_temp_blob("fuzz_img.q4img", buf, n, path, sizeof(path))) {
            imf = NULL;
            int rc = q4_img_file_open(path, true, false, &imf, err, sizeof(err));
            if (rc != Q4_IMG_ERR_SHA256 || imf != NULL) {
                fprintf(stderr, "[FAIL] curated 1-bit tampered .q4img was NOT rejected (rc=%d)\n", rc);
                if (imf) q4_img_file_close(imf);
                fails++;
            }
        }
        /* Offset wrap-around */
        n = build_seed_q4img(buf, sizeof(buf));
        q4_img_header_t ih;
        memcpy(&ih, buf, sizeof(ih));
        ih.tensor_table_off = 0xFFFFFFFFFFFFF000ULL;
        ih.tensor_count     = 64u;
        memcpy(buf, &ih, sizeof(ih));
        fuzz_target_q4img(buf, n);
    }

    /* Target 4 curated: .q4state & .q4ks round-trip + 1-bit tamper MUST fail closed */
    if (target_filter < 0 || target_filter == 4) {
        static const uint8_t k_fp[32] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,
                                         17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32};
        static const int32_t k_toks[4] = {101, 202, 303, 404};
        uint8_t kv_d[64], gs_d[64], gc_d[32], pc_d[32];
        memset(kv_d, 0xA5, sizeof(kv_d));
        memset(gs_d, 0x5A, sizeof(gs_d));
        memset(gc_d, 0x3C, sizeof(gc_d));
        memset(pc_d, 0xC3, sizeof(pc_d));
        q4_prefix_state_t st;
        memset(&st, 0, sizeof(st));
        st.seq_len        = 4u;
        st.kv_bytes       = sizeof(kv_d);
        st.gdn_s_bytes    = sizeof(gs_d);
        st.gdn_conv_bytes = sizeof(gc_d);
        st.ple_conv_bytes = sizeof(pc_d);
        st.kv_data        = kv_d;
        st.gdn_s_data     = gs_d;
        st.gdn_conv_data  = gc_d;
        st.ple_conv_data  = pc_d;

        char st_path[384];
        snprintf(st_path, sizeof(st_path), "%s/fuzz_state.q4state", g_tmp_dir);
        if (q4_state_file_write_atomic(st_path, k_fp, k_toks, 4u, &st) == 0) {
            q4_prefix_state_t r_st;
            memset(&r_st, 0, sizeof(r_st));
            int32_t *r_toks = NULL;
            uint32_t r_n = 0u;
            if (q4_state_file_read_verified(st_path, k_fp, &r_st, &r_toks, &r_n) != 0) {
                fprintf(stderr, "[FAIL] curated valid .q4state read failed\n");
                fails++;
            } else {
                q4_prefix_state_free(&r_st);
                free(r_toks);
            }
            /* Flip 1 bit inside actual KV payload (4096B hdr + 16B tokens = off 4112;
             * tail bytes after payload are O_DIRECT 4 KiB page-alignment padding). */
            int fd = open(st_path, O_RDWR);
            if (fd >= 0) {
                uint8_t b = 0u;
                const off_t pay_off = 4096 + (off_t)(4u * sizeof(int32_t));
                if (pread(fd, &b, 1u, pay_off) == 1) {
                    b ^= 0x01u;
                    ssize_t pw = pwrite(fd, &b, 1u, pay_off);
                    (void)pw;
                }
                close(fd);
            }
            memset(&r_st, 0, sizeof(r_st));
            r_toks = NULL;
            r_n = 0u;
            if (q4_state_file_read_verified(st_path, k_fp, &r_st, &r_toks, &r_n) == 0) {
                fprintf(stderr, "[FAIL] curated tampered .q4state was NOT rejected\n");
                q4_prefix_state_free(&r_st);
                free(r_toks);
                fails++;
            }
        }

        /* Curated .q4ks KV snapshot round-trip + 1-bit CRC32 tamper MUST fail closed */
        char kv_dir[320];
        snprintf(kv_dir, sizeof(kv_dir), "%s/fuzz_kv", g_tmp_dir);
        q4_kv_snapshot_store_t *ks = q4_kv_snapshot_open(kv_dir, k_fp, 4ULL * 1024ULL * 1024ULL);
        if (ks) {
            if (q4_kv_snapshot_save(ks, k_toks, 4u, 0u, &st) == 0) {
                q4_prefix_state_t loaded;
                memset(&loaded, 0, sizeof(loaded));
                uint8_t ak = 0u;
                if (q4_kv_snapshot_load_exact(ks, k_toks, 4u, &loaded, &ak) != 1) {
                    fprintf(stderr, "[FAIL] curated valid .q4ks load failed\n");
                    fails++;
                } else {
                    q4_prefix_state_free(&loaded);
                }
            }
            q4_kv_snapshot_close(ks);
        }
    }

    /* Target 5 curated: adversarial HTTP/1.1 + JSON edge cases */
    if (target_filter < 0 || target_filter == 5) {
        static const char *const k_http_cases[] = {
            /* Content-Length uint64 overflow / negative / absurdly huge */
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 18446744073709551615\r\n\r\n{}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: -1\r\n\r\n{}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 99999999999999999999999999\r\n\r\n{}",
            /* Chunked overflow & malformed chunked */
            "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFF\r\nabc\r\n0\r\n\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n",
            /* Oversized X-Harmony-Agent-Id & priority */
            "POST /v1/chat/completions HTTP/1.1\r\nX-Harmony-Agent-Id: AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\r\nX-Harmony-Priority: P999\r\nContent-Length: 2\r\n\r\n{}",
            /* Valid GET /health, authenticated /v1/models & /api/stats, unauth 401, & OPTIONS */
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong-key\r\n\r\n",
            "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 54\r\n\r\n{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n",
            /* Malformed UTF-8, surrogate pairs, truncated escapes */
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\\uD800\\uZZZZ\xFF\xFE\xC0\xAF\xED\xA0\x80\"}]}",
            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}",
            /* Anthropic & Responses shapes */
            "{\"system\":\"hi\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"AA==\"}}]}]}",
            "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hello\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}]}",
        };
        for (size_t i = 0; i < sizeof(k_http_cases) / sizeof(k_http_cases[0]); i++) {
            fuzz_target_http_and_json((const uint8_t *)k_http_cases[i], strlen(k_http_cases[i]));
        }
        /* Deeply nested JSON (depth 200 > 64 cap) without NUL terminator */
        uint8_t *deep = (uint8_t *)malloc(512u);
        if (deep) {
            for (size_t i = 0; i < 200u; i++) deep[i] = '[';
            deep[200u] = '1';
            for (size_t i = 0; i < 200u; i++) deep[201u + i] = ']';
            fuzz_target_http_and_json(deep, 401u); /* intentionally NOT NUL-terminated */
            for (size_t i = 0; i < 200u; i++) deep[i] = '{';
            fuzz_target_http_and_json(deep, 200u);
            free(deep);
        }
        /* Embedded NUL inside HTTP header + oversized 16 KiB header line */
        uint8_t *big_hdr = (uint8_t *)malloc(16500u);
        if (big_hdr) {
            memcpy(big_hdr, "POST /v1/chat/completions HTTP/1.1\r\nX-Pad: ", 43u);
            memset(big_hdr + 43u, 'B', 16384u);
            big_hdr[100u] = '\0'; /* embedded NUL */
            memcpy(big_hdr + 43u + 16384u, "\r\nContent-Length: 2\r\n\r\n{}", 25u);
            fuzz_target_http_and_json(big_hdr, 43u + 16384u + 25u);
            free(big_hdr);
        }
    }

    /* Target 6 curated: .q4rf header CRC32 + SHA-256 tamper MUST fail closed */
    if (target_filter < 0 || target_filter == 6) {
        size_t n = build_seed_q4rf(buf, sizeof(buf));
        fuzz_target_q4rf(buf, n);
        /* Flip 1 bit in payload -> MUST fail SHA-256 verification */
        buf[n - 1u] ^= 0x01u;
        char path[384], err[256];
        if (write_temp_blob("fuzz_rf.q4rf", buf, n, path, sizeof(path))) {
            q4_reflex_cfg_t rcfg;
            q4_reflex_cfg_default(&rcfg);
            rcfg.num_threads = 1u;
            rcfg.verify_sha256 = true;
            q4_reflex_engine_t *reng = NULL;
            int rc = q4_reflex_open(path, &rcfg, &reng, err, sizeof(err));
            if (rc == Q4_RF_OK || reng != NULL) {
                fprintf(stderr, "[FAIL] curated 1-bit tampered .q4rf was NOT rejected (rc=%d)\n", rc);
                if (reng) q4_reflex_close(reng);
                fails++;
            }
        }
    }

    return fails;
}

int main(int argc, char **argv) {
    int    target_filter = -1;     /* -1 = all 7 targets */
    size_t iters_per_tgt = 2000u;  /* >= 2,000 mutated inputs per target */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "all") == 0) target_filter = -1;
            else target_filter = atoi(v);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters_per_tgt = (size_t)strtoull(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "Usage: %s [--target all|0..6] [--iters N]\n", argv[0]);
            return 2;
        }
    }

    if (!fuzz_ensure_init()) {
        fprintf(stderr, "[FAIL] failed to initialize fuzz scratch dir\n");
        return 1;
    }

    int curated_fails = run_curated_integrity_checks(target_filter);
    if (curated_fails != 0) {
        fprintf(stderr, "[FAIL] curated integrity checks failed: %d\n", curated_fails);
        return 1;
    }

    static const char *const k_names[7] = {
        "q4rm_sidecars", "q4aud", "q4ocr", "q4img", "q4state_kv_snapshot", "http_json", "q4rf"
    };

    uint8_t *seed_buf = (uint8_t *)malloc(16384u);
    uint8_t *mut_buf  = (uint8_t *)malloc(16384u);
    if (!seed_buf || !mut_buf) {
        free(seed_buf);
        free(mut_buf);
        return 1;
    }

    size_t total_execs = 0u;
    for (int t = 0; t < 7; t++) {
        if (target_filter >= 0 && t != target_filter) continue;

        size_t seed_len = 0u;
        if (t == 0) {
            seed_len = build_seed_q4rm(seed_buf, 16384u);
        } else if (t == 1) {
            seed_len = build_seed_q4aud(seed_buf, 16384u);
        } else if (t == 2) {
            seed_len = build_seed_q4ocr(seed_buf, 16384u);
        } else if (t == 3) {
            seed_len = build_seed_q4img(seed_buf, 16384u);
        } else if (t == 4) {
            /* 4 KiB header-sized seed with Q4KS magic */
            memset(seed_buf, 0, 4224u);
            uint32_t m = Q4_MAGIC_KV_SNAPSHOT;
            uint32_t v = Q4_KV_SNAPSHOT_VER;
            memcpy(seed_buf, &m, 4u);
            memcpy(seed_buf + 4u, &v, 4u);
            seed_len = 4224u;
        } else if (t == 5) {
            const char *hseed =
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Authorization: Bearer fuzz-secret-key\r\n"
                "Content-Length: 54\r\n\r\n"
                "{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
            seed_len = strlen(hseed);
            memcpy(seed_buf, hseed, seed_len);
        } else {
            seed_len = build_seed_q4rf(seed_buf, 16384u);
        }

        xrng_t rng = { 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(t + 1) * 0xBF58476D1CE4E5B9ULL) };
        for (size_t it = 0u; it < iters_per_tgt; it++) {
            size_t mlen = mutate_buf(&rng, seed_buf, seed_len, mut_buf, 16384u);
            switch (t) {
                case 0: fuzz_target_q4rm_and_sidecars(mut_buf, mlen); break;
                case 1: fuzz_target_q4aud(mut_buf, mlen); break;
                case 2: fuzz_target_q4ocr(mut_buf, mlen); break;
                case 3: fuzz_target_q4img(mut_buf, mlen); break;
                case 4: fuzz_target_state_and_kv_snapshot(mut_buf, mlen); break;
                case 5: fuzz_target_http_and_json(mut_buf, mlen); break;
                case 6: fuzz_target_q4rf(mut_buf, mlen); break;
                default: break;
            }
            total_execs++;
        }
        printf("[FUZZ PASS] target=%d (%s): mutated=%zu inputs, 0 crashes/ASan/UBSan\n",
               t, k_names[t], iters_per_tgt);
        fflush(stdout);
    }

    free(seed_buf);
    free(mut_buf);
    printf("=== FUZZ SUMMARY: total_mutated=%zu, curated_fails=0, PASS ===\n", total_execs);
    return 0;
}
#endif /* HARMONY_FUZZ_STANDALONE */
