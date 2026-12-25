/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * fuzz_containers_and_http.c - Deep Deterministic & libFuzzer-compatible C11
 *   adversarial fuzzing harness across ALL 5 Harmony pillars & TRUST.md V2.1-5
 *   parser surfaces (10 specialized targets):
 *
 *   Target 0: .q4rm / .q4sc / .q4lp / .q4vp / .q4t / .q4e / .q4v / .q4ve
 *             containers, FITQ32 bounded dequant bridge & row dequant ref
 *   Target 1: .q4aud (Q4AU v1 audio containers across Qwen3-ASR / Cohere2 /
 *             SILMA / Audar+NeuCodec), q4_asr_open / q4_tts_open vocab & JSON
 *             parsers, Q8_0/Q4_0 audio dequant & VAD step
 *   Target 2: .q4ocr (Q4OCR001 Waraqa v1 pack: non-empty alphabet/tensor/db_op
 *             bounds) + OCR PNG/JPEG memory decoders & JPEG header parser
 *   Target 3: .q4img (Q4IM v1 image pack: header, license guard, SHA-256 tamper),
 *             Flux2 VAE layout parser, mRoPE table builder & weight dequantizer
 *   Target 4: Prefix-cache & state binary readers (src/prefix_cache.c +
 *             src/q4_kv_snapshot.c): .q4pc v1 (mmap visitor + RAM promotion),
 *             .q4state v2 (directory cache + standalone O_DIRECT verified reader),
 *             .q4ks KV snapshot, .q4lsc append-only log, & Q8GD GDN Q8 unpack
 *   Target 5: Authenticated HTTP/1.1 + SSE + JSON + Tool-Call parsers
 *             (src/http_server.c + src/tool_call.c): Bearer / x-api-key auth on
 *             exact non-NUL slices, Host/Origin DNS-rebinding checks, framing &
 *             chunked-TE state machine, OpenAI chat/completions/embeddings/
 *             responses/models, Anthropic messages, /api/v1/agents/{id}/cancel
 *             (live agent pool), /api/trim, /api/prewarm, /v1/harmony/shrink,
 *             SSE framing across all 3 protocols, malformed UTF-8 & tool-call
 *             schema/XML streaming detector
 *   Target 6: .q4rf (Q4RF v1 Reflex container: header CRC32, payload SHA-256,
 *             pruned vocab map, tensor table & dimension overflow bounds)
 *   Target 7: Image / Vision Decoders across ALL 3 engines:
 *             src/vision_enc.c (PNG, Baseline/Progressive/CMYK/EXIF JPEG, BMP,
 *             PNM P2/P3/P5/P6, Base64 data URI), src_img/q4_img_vae.c (strict
 *             CRC32 + Adler-32 RGBA/RGB PNG decoder), and src_ocr/q4_ocr_img.c +
 *             src_ocr/q4_ocr_pdf.c (OCR PNG/JPEG decoders), including 0-byte
 *             IDAT/DEFLATE chunks, truncated headers, extreme dims & bad CRCs
 *   Target 8: DFlash2 (.q4d Q4DF) & DFly2 (.q4d Q4DY AKTOR_5L & SHISUIKI_HC3_4L)
 *             container loaders: host load_dflash2_header / load_dfly2_header /
 *             q4_dfly2_validate_header AND DSP-ref q4_dfly2_load (dsp/spec_dfly2.c)
 *   Target 9: Audio WAV RIFF/PCM/Float32/Extensible parser (src_audio/q4_audio_dsp.c)
 *             + resampler, STFT, Whisper/Cohere/Vocos log-Mel & VAD step
 *
 * Build modes:
 *   1) Standalone ASan+UBSan deterministic sweep:
 *      clang -std=c11 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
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
#include <math.h>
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

/* Core Harmony container, runtime & DSP-ref headers */
#include "q4_format.h"
#include "q4_img_format.h"
#include "q4_vision.h"
#include "q4_runtime.h"
#include "q4_dsp_internal.h"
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
 * HTTP/1.1 header, Bearer auth, framing, chunked-TE, SSE, and OpenAI /
 * Anthropic / Responses JSON parsers without duplicating logic. */
#include "http_server.c"

/* =========================================================================
 * Temporary Workspace, Persistent Contexts & Deterministic Helpers
 * ========================================================================= */

#define FUZZ_NUM_TARGETS 10

static char              g_tmp_dir[256]    = {0};
static char              g_valid_rm_path[384] = {0};
static bool              g_srv_ready       = false;
static q4_http_server_t  g_fuzz_srv;
static q4_engine_ctx_t  *g_dfly2_ctx       = NULL;

static const uint8_t k_fuzz_model_fp[32] = {
    0x48, 0x61, 0x72, 0x6D, 0x6F, 0x6E, 0x79, 0x56,
    0x33, 0x30, 0x46, 0x75, 0x7A, 0x7A, 0x46, 0x50,
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88
};
static const int32_t k_fuzz_probe_toks[4] = { 10, 20, 30, 40 };

static size_t build_seed_q4rm(uint8_t *buf, size_t cap);
static bool   write_temp_blob(const char *rel_name, const uint8_t *data, size_t size,
                              char *out_path, size_t out_cap);

static void fuzz_cleanup_tmp(void) {
    if (g_dfly2_ctx) {
        q4_dfly2_unload(g_dfly2_ctx);
        free(g_dfly2_ctx);
        g_dfly2_ctx = NULL;
    }
    if (g_srv_ready) {
        if (g_fuzz_srv.agent_pool) {
            q4_agent_pool_destroy(g_fuzz_srv.agent_pool);
            g_fuzz_srv.agent_pool = NULL;
        }
        pthread_mutex_destroy(&g_fuzz_srv.gen_mu);
        pthread_mutex_destroy(&g_fuzz_srv.conn_mu);
        pthread_cond_destroy(&g_fuzz_srv.conn_cv);
        pthread_rwlock_destroy(&g_fuzz_srv.eng_rwlock);
        g_srv_ready = false;
    }
    if (g_tmp_dir[0]) {
        char p[512];
        const char *files[] = {
            "fuzz_rm.q4rm", "fuzz_rm_valid.q4rm",
            "fuzz_aud.q4aud", "fuzz_wav.wav",
            "fuzz_ocr.q4ocr", "fuzz_img.q4img",
            "fuzz_img.png", "fuzz_rf.q4rf",
            "fuzz_df.q4d", "fuzz_dy.q4d",
            "fuzz_state.q4state", "fuzz_lsc.q4lsc",
            "fuzz_kv/fuzz.q4ks", "fuzz_kv/corrupt.q4ks", "fuzz_kv/valid.q4ks",
            "fuzz_pc_v1/fuzz.q4pc", "fuzz_pc_v2/fuzz.q4state",
            "fuzz_tok.q4t", "fuzz_eng.q4e", "fuzz_vis.q4v", "fuzz_ve.q4ve", "fuzz_vp.q4vp",
        };
        for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
            snprintf(p, sizeof(p), "%s/%s", g_tmp_dir, files[i]);
            (void)unlink(p);
        }
        const char *dirs[] = { "fuzz_kv", "fuzz_pc_v1", "fuzz_pc_v2" };
        for (size_t i = 0; i < sizeof(dirs) / sizeof(dirs[0]); i++) {
            snprintf(p, sizeof(p), "%s/%s", g_tmp_dir, dirs[i]);
            (void)rmdir(p);
        }
        (void)rmdir(g_tmp_dir);
        g_tmp_dir[0] = '\0';
    }
}

static bool write_raw_file(const char *path, const uint8_t *data, size_t size) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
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

static bool fuzz_ensure_init(void) {
    if (!g_tmp_dir[0]) {
        (void)signal(SIGPIPE, SIG_IGN);
        char tmpl[] = "/tmp/harmony_fuzz_XXXXXX";
        char *d = mkdtemp(tmpl);
        if (!d) return false;
        snprintf(g_tmp_dir, sizeof(g_tmp_dir), "%s", d);
        const char *subdirs[] = { "fuzz_kv", "fuzz_pc_v1", "fuzz_pc_v2" };
        for (size_t i = 0; i < sizeof(subdirs) / sizeof(subdirs[0]); i++) {
            char sd[320];
            snprintf(sd, sizeof(sd), "%s/%s", g_tmp_dir, subdirs[i]);
            (void)mkdir(sd, 0700);
        }
        atexit(fuzz_cleanup_tmp);
    }
    if (!g_valid_rm_path[0]) {
        uint8_t rm_buf[8192];
        size_t rm_n = build_seed_q4rm(rm_buf, sizeof(rm_buf));
        if (rm_n > 0u) {
            snprintf(g_valid_rm_path, sizeof(g_valid_rm_path), "%s/fuzz_rm_valid.q4rm", g_tmp_dir);
            if (!write_raw_file(g_valid_rm_path, rm_buf, rm_n)) {
                g_valid_rm_path[0] = '\0';
            }
        }
    }
    if (!g_dfly2_ctx) {
        g_dfly2_ctx = (q4_engine_ctx_t *)calloc(1u, sizeof(q4_engine_ctx_t));
        if (!g_dfly2_ctx) return false;
    }
    if (!g_srv_ready) {
        memset(&g_fuzz_srv, 0, sizeof(g_fuzz_srv));
        g_fuzz_srv.listen_fd    = -1;
        g_fuzz_srv.wake_pipe[0] = -1;
        g_fuzz_srv.wake_pipe[1] = -1;
        snprintf(g_fuzz_srv.host_copy, sizeof(g_fuzz_srv.host_copy), "127.0.0.1");
        snprintf(g_fuzz_srv.model_copy, sizeof(g_fuzz_srv.model_copy), "fuzz-model-\"q4\"");
        snprintf(g_fuzz_srv.api_key_copy, sizeof(g_fuzz_srv.api_key_copy), "fuzz-secret-key");
        g_fuzz_srv.cfg.api_key = g_fuzz_srv.api_key_copy;
        atomic_store(&g_fuzz_srv.suspended, false);
        pthread_mutex_init(&g_fuzz_srv.gen_mu, NULL);
        pthread_mutex_init(&g_fuzz_srv.conn_mu, NULL);
        pthread_cond_init(&g_fuzz_srv.conn_cv, NULL);
        pthread_rwlock_init(&g_fuzz_srv.eng_rwlock, NULL);
        g_fuzz_srv.agent_pool = q4_agent_pool_create(4u, NULL);
        if (g_fuzz_srv.agent_pool) {
            uint32_t s1 = 0u, s2 = 0u;
            (void)q4_agent_pool_register_or_get(g_fuzz_srv.agent_pool, "agent-alpha",
                                                Q4_AGENT_PRIO_P0_USER_VOICE, &s1);
            (void)q4_agent_pool_register_or_get(g_fuzz_srv.agent_pool, "bg-worker-1",
                                                Q4_AGENT_PRIO_P2_BACKGROUND, &s2);
        }
        g_srv_ready = true;
    }
    return true;
}

static bool write_temp_blob(const char *rel_name, const uint8_t *data, size_t size,
                            char *out_path, size_t out_cap) {
    if (!fuzz_ensure_init()) return false;
    snprintf(out_path, out_cap, "%s/%s", g_tmp_dir, rel_name);
    return write_raw_file(out_path, data, size);
}

/* Allocate an exact-sized heap slice WITHOUT a trailing NUL so ASan catches
 * any 1-byte over-read past `size` in string/JSON/HTTP parsers! */
static uint8_t *alloc_exact_slice(const uint8_t *data, size_t size) {
    uint8_t *p = (uint8_t *)malloc(size > 0u ? size : 1u);
    if (!p) return NULL;
    if (size > 0u && data) memcpy(p, data, size);
    return p;
}

/* Endianness & checksum helpers for seed construction & CRC repair */
static inline void put_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFFu);
}

static inline void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >> 8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static inline uint32_t get_be32_u(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

static inline void put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)(v >> 24);
}

static uint32_t fuzz_adler32(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0u; i < len; i++) {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

static uint32_t fuzz_crc32_ieee(const void *data, size_t len) {
    return q4_vis_crc32(data, len);
}

static uint32_t fuzz_dfly2_hdr_crc32(const uint8_t *hdr4096) {
    uint8_t tmp[Q4DY_HEADER_BYTES];
    memcpy(tmp, hdr4096, sizeof(tmp));
    memset(tmp + 24u, 0, 4u);
    return q4_vis_crc32(tmp, sizeof(tmp));
}

/* =========================================================================
 * Target 0: .q4rm / .q4sc / .q4lp / .q4vp / .q4t / .q4e / .q4v / .q4ve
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
     * Pass a non-existent tokenizer_path so valid .q4rm headers fail cleanly
     * right after load_rm_metadata() without allocating gigabytes of state. */
    q4_engine_config_t cfg;
    q4_engine_config_default(&cfg);
    cfg.model_path     = path;
    cfg.tokenizer_path = "/nonexistent_harmony_fuzz_stop.q4t";
    cfg.io_threads     = 1;
    cfg.verbose        = false;
    q4_engine_t *eng = q4_engine_open(&cfg);
    if (eng) q4_engine_close(eng);

    /* 3. .q4vp FR-Spec, .q4t Tokenizer, .q4e/.q4e2 Engram, .q4v & .q4ve Vision */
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

    q4_vis_emb_t vemb;
    memset(&vemb, 0, sizeof(vemb));
    if (q4_vis_load_q4ve(path, &vemb) == 0) {
        q4_vis_emb_free(&vemb);
    }

    /* 4. FITQ32 bounded dequant bridge + reference row dequantizer */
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
 * Target 1: .q4aud (Q4AU v1 Audio Container, ASR/TTS Openers, Dequant & VAD)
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

    /* Exercise full ASR & TTS engine container/vocab/meta openers (Qwen3-ASR,
     * Cohere2, SILMA TTS, Audar+NeuCodec BPE & voice JSON parsers). */
    q4_asr_ctx_t *asr = NULL;
    if (q4_asr_open(path, false, 1, &asr, err, sizeof(err)) == Q4_AUD_OK && asr) {
        q4_asr_close(asr);
    }
    q4_tts_ctx_t *tts = NULL;
    if (q4_tts_open(path, false, 1, &tts, err, sizeof(err)) == Q4_AUD_OK && tts) {
        q4_tts_close(tts);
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
 * Target 2: .q4ocr (Q4OCR001 Waraqa v1 Container) + OCR PNG/JPEG Decoders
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

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u, nc = 0u;
    if (q4_ocr_decode_png_mem(data, size, &rgba, &w, &h) == 0 && rgba) {
        free(rgba);
    }
    (void)q4_ocr_parse_jpeg_header(data, size, &w, &h, &nc);
    rgba = NULL; w = 0u; h = 0u;
    if (q4_ocr_decode_jpeg_mem(data, size, &rgba, &w, &h) == 0 && rgba) {
        free(rgba);
    }
}

/* =========================================================================
 * Target 3: .q4img (Q4IM v1 Image Container) + Flux2 VAE Layout + Dequant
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
            (void)q4_img_flux2_vae_file_valid(imf);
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

    /* Bounded mRoPE table builder fuzzing (NaN/Inf/extreme positions & axes) */
    if (size >= 32u) {
        uint32_t n_axes = (uint32_t)(data[0] % 5u);
        uint32_t axes[4] = {
            (uint32_t)(data[1] & 15u) * 2u,
            (uint32_t)(data[2] & 15u) * 2u,
            (uint32_t)(data[3] & 15u) * 2u,
            (uint32_t)(data[4] & 15u) * 2u
        };
        float theta = 0.0f;
        memcpy(&theta, data + 8u, 4u);
        float pos_f[16];
        memset(pos_f, 0, sizeof(pos_f));
        size_t pcopy = (size - 12u < sizeof(pos_f)) ? (size - 12u) : sizeof(pos_f);
        memcpy(pos_f, data + 12u, pcopy);
        float cos_o[4u * 32u], sin_o[4u * 32u];
        uint32_t hd = (uint32_t)(data[5] & 3u) * 16u;
        if (hd > 64u) hd = 64u;
        (void)q4_img_build_mrope_tables(n_axes, axes, theta, pos_f, 4u, hd, cos_o, sin_o);
    }
}

/* =========================================================================
 * Target 4: .q4pc v1, .q4state v2, .q4ks, .q4lsc & Q8GD Binary Readers
 * ========================================================================= */

static int fuzz_prefix_visit_cb(void *user, const q4_prefix_state_t *state,
                                uint32_t matched_len, uint8_t anchor_kind, bool from_ram) {
    (void)user; (void)state; (void)matched_len; (void)anchor_kind; (void)from_ram;
    return 0;
}

static void fuzz_target_state_and_kv_snapshot(const uint8_t *data, size_t size) {
    uint32_t m = 0u;
    if (size >= 4u) memcpy(&m, data, 4u);
    const bool known_magic = (m == Q4_MAGIC_PREFIX_CACHE || m == Q4_MAGIC_STATE_V2 ||
                              (size >= 4u && memcmp(data, "Q4KS", 4u) == 0) ||
                              (size >= 4u && memcmp(data, "Q4LS", 4u) == 0));
    const unsigned bucket = (unsigned)((size + (size > 0u ? (size_t)data[0] : 0u)) % 5u);

    /* 1. Standalone .q4state v2 verified O_DIRECT/buffered reader */
    if ((known_magic && m == Q4_MAGIC_STATE_V2) || (!known_magic && bucket == 0u)) {
        char st_path[384];
        if (write_temp_blob("fuzz_state.q4state", data, size, st_path, sizeof(st_path))) {
            q4_prefix_state_t st;
            memset(&st, 0, sizeof(st));
            int32_t *toks = NULL;
            uint32_t n_toks = 0u;
            int rc = q4_state_file_read_verified(st_path, k_fuzz_model_fp, &st, &toks, &n_toks);
            if (rc == 0) {
                q4_prefix_state_free(&st);
                free(toks);
            }
        }
    }

    /* 2. .q4pc v1 directory cache (BOTH zero-copy mmap visitor ram_slots=0 AND
     *    buffered read + RAM promotion ram_slots=2) — using the real .q4pc suffix! */
    if ((known_magic && m == Q4_MAGIC_PREFIX_CACHE) || (!known_magic && bucket == 1u)) {
        char pc_v1_blob[384];
        if (write_temp_blob("fuzz_pc_v1/fuzz.q4pc", data, size, pc_v1_blob, sizeof(pc_v1_blob))) {
            char pc_dir[320];
            snprintf(pc_dir, sizeof(pc_dir), "%s/fuzz_pc_v1", g_tmp_dir);
            for (int ram_s = 0; ram_s <= 2; ram_s += 2) {
                q4_prefix_cache_t *pc = q4_prefix_cache_open(pc_dir, k_fuzz_model_fp, 4u);
                if (pc) {
                    q4_prefix_cache_set_ram_slots(pc, (uint32_t)ram_s);
                    uint32_t mlen = 0u;
                    uint8_t ak = 0u;
                    bool from_ram = false;
                    (void)q4_prefix_cache_load_best_cb(pc, k_fuzz_probe_toks, 4u, 4u,
                                                       fuzz_prefix_visit_cb, NULL,
                                                       &mlen, &ak, &from_ram);
                    q4_prefix_state_t loaded;
                    memset(&loaded, 0, sizeof(loaded));
                    if (q4_prefix_cache_load_best(pc, k_fuzz_probe_toks, 4u, 4u,
                                                  &loaded, &mlen, &ak) == 1) {
                        q4_prefix_state_free(&loaded);
                    }
                    q4_prefix_cache_close(pc);
                }
            }
            (void)unlink(pc_v1_blob);
        }
    }

    /* 3. .q4state v2 directory cache (q4_prefix_cache_open_v2 + O_DIRECT reader) */
    if ((known_magic && m == Q4_MAGIC_STATE_V2) || (!known_magic && bucket == 2u)) {
        char pc_v2_blob[384];
        if (write_temp_blob("fuzz_pc_v2/fuzz.q4state", data, size, pc_v2_blob, sizeof(pc_v2_blob))) {
            char pc_dir[320];
            snprintf(pc_dir, sizeof(pc_dir), "%s/fuzz_pc_v2", g_tmp_dir);
            q4_prefix_cache_t *pc2 = q4_prefix_cache_open_v2(pc_dir, k_fuzz_model_fp, 4u, 16u,
                                                             (uint8_t)Q4_TOP_K_EXPERTS,
                                                             (uint8_t)Q4_TOP_K_EXPERTS,
                                                             Q4_MOE_CAL_OFF);
            if (pc2) {
                uint32_t mlen = 0u;
                uint8_t ak = 0u;
                bool from_ram = false;
                (void)q4_prefix_cache_load_best_cb(pc2, k_fuzz_probe_toks, 4u, 4u,
                                                   fuzz_prefix_visit_cb, NULL,
                                                   &mlen, &ak, &from_ram);
                q4_prefix_cache_close(pc2);
            }
            (void)unlink(pc_v2_blob);
        }
    }

    /* 4. .q4ks KV snapshot store scan + load */
    if ((known_magic && size >= 4u && memcmp(data, "Q4KS", 4u) == 0) || (!known_magic && bucket == 3u)) {
        char ks_path[384];
        if (write_temp_blob("fuzz_kv/fuzz.q4ks", data, size, ks_path, sizeof(ks_path))) {
            char kv_dir[320];
            snprintf(kv_dir, sizeof(kv_dir), "%s/fuzz_kv", g_tmp_dir);
            q4_kv_snapshot_store_t *store = q4_kv_snapshot_open(kv_dir, k_fuzz_model_fp, 4ULL * 1024ULL * 1024ULL);
            if (store) {
                q4_prefix_state_t out_st;
                memset(&out_st, 0, sizeof(out_st));
                uint8_t anchor = 0u;
                uint32_t mlen = 0u;
                if (q4_kv_snapshot_load_exact(store, k_fuzz_probe_toks, 4u, &out_st, &anchor) == 1) {
                    q4_prefix_state_free(&out_st);
                }
                memset(&out_st, 0, sizeof(out_st));
                if (q4_kv_snapshot_load_best(store, k_fuzz_probe_toks, 4u, 4u, &out_st, &mlen, &anchor) == 1) {
                    q4_prefix_state_free(&out_st);
                }
                q4_kv_snapshot_close(store);
            }
            (void)unlink(ks_path);
        }
    }

    /* 5. Append-only .q4lsc binary log replay + torn-tail recovery + lexical search */
    if ((known_magic && size >= 4u && memcmp(data, "Q4LS", 4u) == 0) || (!known_magic && bucket == 4u)) {
        char lsc_path[384];
        if (write_temp_blob("fuzz_lsc.q4lsc", data, size, lsc_path, sizeof(lsc_path))) {
            q4_lsc_t *lsc = q4_lsc_open(lsc_path);
            if (lsc) {
                int32_t *act = NULL;
                uint32_t n_act = 0u;
                if (q4_lsc_build_active_tokens(lsc, &act, &n_act) == 0) {
                    free(act);
                }
                q4_lsc_search_hit_t hits[4];
                (void)q4_lsc_search(lsc, "harmony fuzz", k_fuzz_probe_toks, 2u, hits, 4u);
                q4_lsc_stats_t lst;
                q4_lsc_get_stats(lsc, &lst);
                q4_lsc_close(lsc);
            }
            (void)unlink(lsc_path);
        }
    }

    /* 6. Q8GD GDN q8_0 binary snapshot header & unpack validator (pure in-memory) */
    size_t n_floats = 0u;
    if (q4_gdn_state_q8_0_peek_n_floats(data, size, &n_floats) == 0 &&
        n_floats > 0u && n_floats <= 4096u) {
        float *dst = (float *)malloc(n_floats * sizeof(float));
        if (dst) {
            (void)q4_gdn_state_unpack_q8_0(data, size, dst, n_floats);
            free(dst);
        }
    }
}

/* =========================================================================
 * Target 5: Authenticated HTTP/1.1 + SSE + JSON + Tool-Call Parsers
 * ========================================================================= */

static void fuzz_http_conn_thread_raw(const uint8_t *data, size_t size) {
    if (!fuzz_ensure_init()) return;
    /* Cap raw socket write so single-threaded socketpair never blocks on kernel buf */
    if (size > 131072u) size = 131072u;

    int sv[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;

    int buf_sz = 1024 * 1024;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    struct timeval tv = {0, 50000}; /* 50 ms guard */
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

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

static void fuzz_http_sse_framing(const uint8_t *data, size_t size) {
    int sv[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return;
    int buf_sz = 262144;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
    (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    int fl = fcntl(sv[0], F_GETFL, 0);
    if (fl >= 0) (void)fcntl(sv[0], F_SETFL, fl | O_NONBLOCK);
    fl = fcntl(sv[1], F_GETFL, 0);
    if (fl >= 0) (void)fcntl(sv[1], F_SETFL, fl | O_NONBLOCK);

    const size_t chunk_n = (size > 256u) ? 256u : size;
    const char *txt = (const char *)data;

    for (int proto = 0; proto < 3; proto++) {
        sse_cb_ctx_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.fd      = sv[0];
        sc.ok      = true;
        sc.stream  = true;
        sc.proto   = (http_api_proto_t)proto;
        sc.req_seq = 1ULL;
        sc.created = 1765065600L;
        sc.model   = "fuzz-model";
        sc.backend = "cpu-ref";
        snprintf(sc.id, sizeof(sc.id), "chatcmpl-fuzz");
        sc.anth_open_block_idx = -1;

        q4_turn_timings_t tm;
        memset(&tm, 0, sizeof(tm));
        tm.prompt_tokens = 12u;
        tm.prompt_s      = 0.015;
        tm.gen_tokens    = 4u;
        tm.gen_s         = 0.025;
        (void)chat_token_cb(&sc, 100, 3, txt, chunk_n, &tm);
        (void)chat_token_cb(&sc, 101, 1, txt, chunk_n, &tm);
        (void)chat_token_cb(&sc, 102, 2, txt, chunk_n, &tm);

        q4_tool_evt_t ev;
        memset(&ev, 0, sizeof(ev));
        ev.kind       = Q4_TEVT_CALL_OPEN;
        ev.call_index = 0u;
        ev.name       = "fuzz_fn";
        ev.text       = txt;
        ev.text_len   = chunk_n;
        http_tool_evt_cb(&sc, &ev);
        ev.kind = Q4_TEVT_ARGS_DELTA;
        http_tool_evt_cb(&sc, &ev);
        ev.kind = Q4_TEVT_CALL_DONE;
        http_tool_evt_cb(&sc, &ev);

        if (proto == PROTO_ANTHROPIC_MESSAGES) anth_close_open_block(&sc);
        if (proto == PROTO_OPENAI_RESPONSES) {
            resp_close_open_items(&sc);
            sbuf_t robj = {0};
            append_responses_object_json(&robj, &sc, "fuzz-model", Q4_FINISH_STOP,
                                         NULL, 0u, 4, 2u, &tm, 0u);
            sbuf_free(&robj);
        }
        sbuf_free(&sc.acc_content);
        sbuf_free(&sc.acc_reason);
        sbuf_free(&sc.acc_logprobs);
        sbuf_free(&sc.resp_cur_fc_args);

        /* Drain peer end so socketpair buffer never fills up */
        uint8_t drain[4096];
        while (recv(sv[1], drain, sizeof(drain), MSG_DONTWAIT) > 0) {}
    }

    close(sv[0]);
    close(sv[1]);
}

static void fuzz_target_http_and_json(const uint8_t *data, size_t size) {
    /* Exact non-NUL-terminated heap slice so ASan flags ANY over-read past `size`! */
    uint8_t *exact = alloc_exact_slice(data, size);
    if (!exact) return;
    const char *cbuf = (const char *)exact;

    /* 1. Direct Bearer auth, Host/Origin, and framing header parsers on exact slice */
    if (fuzz_ensure_init()) {
        (void)check_bearer_auth(cbuf, cbuf + size, g_fuzz_srv.api_key_copy);
        char cors_out[256];
        (void)http_validate_host_and_origin(&g_fuzz_srv, cbuf, cbuf + size,
                                            cors_out, sizeof(cors_out));
        size_t parsed_cl = 0u;
        bool   parsed_chk = false;
        (void)http_parse_framing_headers(cbuf, cbuf + size, 64u * 1024u * 1024u,
                                         &parsed_cl, &parsed_chk);
    }

    /* 2. Direct JSON chat request parser across all 3 API shapes + tool reorder +
     *    prewarm parser + controls + image URI extractor (NO trailing NUL!) */
    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    for (int api = 0; api < 3; api++) {
        chat_req_t req;
        memset(&req, 0, sizeof(req));
        if (parse_chat_req_ex(cbuf, size, &hcfg, (http_api_proto_t)api, &req)) {
            reorder_owned_tool_msgs(req.msgs, req.n_msgs);
        }
        chat_req_free(&req);
    }

    prewarm_req_t pr;
    memset(&pr, 0, sizeof(pr));
    (void)parse_prewarm_req(cbuf, size, &hcfg, &pr);
    prewarm_req_free(&pr);

    q4_http_chat_controls_t ctrls;
    (void)q4_http_parse_chat_controls(cbuf, size, &hcfg, &ctrls);

    char **img_uris = NULL;
    size_t n_uris = 0u;
    char  *concat_txt = NULL;
    if (q4_http_extract_image_uris(cbuf, size, &img_uris, &n_uris, &concat_txt) == 0) {
        for (size_t i = 0u; i < n_uris; i++) free(img_uris[i]);
        free(img_uris);
        free(concat_txt);
    }

    /* 3. HTTP chunked transfer-encoding decoder */
    (void)chunked_body_has_terminator(cbuf, size);
    char *decoded = NULL;
    size_t dlen = decode_http_chunked_body(cbuf, size, 1024u * 1024u, &decoded);
    (void)dlen;
    free(decoded);

    /* 4. UTF-8 JSON escaping / sanitization on arbitrary bytes */
    char jout[512];
    (void)q4_http_format_json_utf8_str(exact, size > 256u ? 256u : size, jout, sizeof(jout));

    size_t qlen = 0u;
    char *quoted = q4_json_quote_utf8(cbuf, size > 256u ? 256u : size, &qlen);
    free(quoted);

    /* 5. Tool schema JSON array, normalizer, XML formatter & streaming tool detector */
    q4_tool_def_t *tools = NULL;
    size_t n_tools = 0u;
    if (q4_tools_parse_json_array(cbuf, size, &tools, &n_tools) == 0) {
        q4_tools_free(tools, n_tools);
    }
    char *tname = NULL;
    char *norm = q4_tool_normalize_schema_json(cbuf, size, &tname);
    free(norm);
    free(tname);

    if (size <= 2048u) {
        /* q4_tool_format_call_xml_body takes a NUL-terminated C string (no len param) */
        char *zarg = (char *)malloc(size + 1u);
        if (zarg) {
            if (size > 0u) memcpy(zarg, cbuf, size);
            zarg[size] = '\0';
            size_t xml_len = 0u;
            char *xml = q4_tool_format_call_xml_body("fuzz_fn", zarg, &xml_len);
            free(xml);
            free(zarg);
        }

        q4_tool_detector_cfg_t dcfg;
        q4_tool_detector_cfg_default(&dcfg);
        q4_tool_detector_t *det = q4_tool_detector_create(&dcfg);
        if (det) {
            /* Stream in variable-sized slices to hit chunk-boundary state transitions */
            size_t pos = 0u;
            int32_t tid = 100;
            while (pos < size) {
                size_t step = 1u + ((size_t)exact[pos] & 7u);
                if (step > size - pos) step = size - pos;
                if (!q4_tool_detector_push_token(det, tid++, 2, cbuf + pos, step)) break;
                pos += step;
            }
            q4_tool_detector_finish(det, (size & 1u) != 0u);
            q4_tool_detector_destroy(det);
        }
    }

    /* 6. Direct SSE framing across OpenAI Chat, Anthropic Messages, OpenAI Responses */
    if (size > 0u) {
        fuzz_http_sse_framing(exact, size);
    }

    /* 7. Full HTTP/1.1 conn_thread parser (headers, Bearer auth, routing, cancel, chunked) */
    if (fuzz_ensure_init()) {
        atomic_store(&g_fuzz_srv.suspended, (size > 0u && (exact[0] & 0x03u) == 0x03u));
    }
    fuzz_http_conn_thread_raw(exact, size);

    free(exact);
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
        cfg.use_mmap      = (v == 0);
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
 * Target 7: Dedicated Deep Image/Vision Decoders (vision_enc + q4_img_vae + q4_ocr_img/pdf)
 * ========================================================================= */

static void fuzz_target_image_decoders(const uint8_t *data, size_t size) {
    /* 1. src/vision_enc.c: PNG, Baseline/Progressive/CMYK/EXIF JPEG, BMP, PNM, Data URI */
    q4_vis_image_t vimg;
    memset(&vimg, 0, sizeof(vimg));
    if (q4_vis_decode_mem(data, size, &vimg) == 0) {
        q4_vis_image_free(&vimg);
    }

    if (size > 0u && size <= 8192u) {
        char *uri_buf = (char *)malloc(size + 1u);
        if (uri_buf) {
            memcpy(uri_buf, data, size);
            uri_buf[size] = '\0';
            memset(&vimg, 0, sizeof(vimg));
            if (q4_vis_decode_data_uri(uri_buf, 65536u, &vimg) == 0) {
                q4_vis_image_free(&vimg);
            }
            free(uri_buf);
        }
        uint8_t *b64_out = NULL;
        size_t   b64_len = 0u;
        if (q4_vis_base64_decode((const char *)data, size, &b64_out, &b64_len, 65536u) == 0) {
            free(b64_out);
        }
    }

    /* 2. src_img/q4_img_vae.c: strict RFC 2083 CRC32 + Adler-32 RGBA & RGB PNG decoders */
    char png_path[384];
    if (write_temp_blob("fuzz_img.png", data, size, png_path, sizeof(png_path))) {
        uint8_t *rgba = NULL;
        uint32_t w = 0u, h = 0u;
        bool has_a = false;
        if (q4_img_read_png_rgba(png_path, &rgba, &w, &h, &has_a) == Q4_IMG_OK && rgba) {
            free(rgba);
        }
        uint8_t *rgb = NULL;
        w = 0u; h = 0u;
        if (q4_img_read_png_rgb(png_path, &rgb, &w, &h) == Q4_IMG_OK && rgb) {
            free(rgb);
        }
    }

    /* 3. src_ocr/q4_ocr_img.c + q4_ocr_pdf.c: OCR PNG & JPEG decoders + JPEG header parser */
    uint8_t *ocr_rgba = NULL;
    uint32_t ow = 0u, oh = 0u, onc = 0u;
    if (q4_ocr_decode_png_mem(data, size, &ocr_rgba, &ow, &oh) == Q4_OCR_OK && ocr_rgba) {
        free(ocr_rgba);
    }
    (void)q4_ocr_parse_jpeg_header(data, size, &ow, &oh, &onc);
    ocr_rgba = NULL; ow = 0u; oh = 0u;
    if (q4_ocr_decode_jpeg_mem(data, size, &ocr_rgba, &ow, &oh) == Q4_OCR_OK && ocr_rgba) {
        free(ocr_rgba);
    }
}

/* =========================================================================
 * Target 8: DFlash2 (.q4d Q4DF) & DFly2 (.q4d Q4DY) Container Loaders
 * ========================================================================= */

static void fuzz_target_dflash2_and_dfly2(const uint8_t *data, size_t size) {
    if (!fuzz_ensure_init()) return;

    /* 1. Host DFly2 header validator (src/fastrpc_bridge.c) */
    if (size >= Q4DY_HEADER_BYTES) {
        q4_dfly2_host_hdr_t h;
        memcpy(&h, data, sizeof(h));
        (void)q4_dfly2_validate_header(&h, (uint64_t)size);
    }

    /* 2. Direct DSP-ref DFly2 container loader (dsp/spec_dfly2.c):
     *    exercises full header, ScaleAudit, CRC32, tensor dir, K_ZERO_PADDED_256,
     *    FITQ/P12 validation, required tensor checks & arena layout. */
    if (g_dfly2_ctx) {
        for (int v = 0; v < 2; v++) {
            uint64_t flags = (v == 1) ? Q4_DFLY2_LOAD_VERIFY_CRC : 0ULL;
            (void)q4_dfly2_load(g_dfly2_ctx, data, size, flags);
            q4_dfly2_unload(g_dfly2_ctx);
        }
    }

    /* 3. Host q4_engine_open() with valid .q4rm + fuzzed dflash2_path (.q4d Q4DF)
     *    and dfly2_path (.q4d Q4DY), bailing cleanly at missing tokenizer_path. */
    char df_path[384];
    if (g_valid_rm_path[0] && write_temp_blob("fuzz_df.q4d", data, size, df_path, sizeof(df_path))) {
        q4_engine_config_t cfg;
        q4_engine_config_default(&cfg);
        cfg.model_path     = g_valid_rm_path;
        cfg.dflash2_path   = df_path;
        cfg.tokenizer_path = "/nonexistent_harmony_fuzz_stop.q4t";
        cfg.io_threads     = 1;
        cfg.verbose        = false;
        q4_engine_t *eng = q4_engine_open(&cfg);
        if (eng) q4_engine_close(eng);

        q4_engine_config_default(&cfg);
        cfg.model_path     = g_valid_rm_path;
        cfg.dfly2_path     = df_path;
        cfg.tokenizer_path = "/nonexistent_harmony_fuzz_stop.q4t";
        cfg.io_threads     = 1;
        cfg.verbose        = false;
        eng = q4_engine_open(&cfg);
        if (eng) q4_engine_close(eng);
    }
}

/* =========================================================================
 * Target 9: Audio WAV RIFF/PCM/Float32/Extensible Parser + Audio DSP Front-End
 * ========================================================================= */

static void fuzz_target_wav_and_audio_dsp(const uint8_t *data, size_t size) {
    char wav_path[384];
    if (!write_temp_blob("fuzz_wav.wav", data, size, wav_path, sizeof(wav_path))) return;

    q4_aud_wav_t wav;
    memset(&wav, 0, sizeof(wav));
    if (q4_aud_wav_read_mono(wav_path, &wav) == Q4_AUD_OK && wav.samples) {
        /* Cap DSP work on tiny/moderate decoded clips so 50k+ fuzzing stays fast */
        const size_t n_use = (wav.n_samples <= 1024u) ? wav.n_samples : 1024u;
        if (n_use > 0u) {
            /* Resampler (both 3:2 fast FIR and general Hann-sinc) */
            float *rs = NULL;
            size_t rn = 0u;
            uint32_t dst_sr = (wav.sample_rate == 24000u) ? 16000u : 24000u;
            if (q4_aud_resample_linear(wav.samples, n_use, wav.sample_rate, dst_sr, &rs, &rn) == Q4_AUD_OK) {
                free(rs);
            }

            /* STFT + log-Mel front-ends */
            float *re = NULL, *im = NULL;
            uint32_t nf = 0u;
            if (q4_aud_stft(wav.samples, n_use, 64u, 32u, true, &re, &im, &nf) == Q4_AUD_OK) {
                free(re);
                free(im);
            }

            if (n_use >= 16u && n_use <= 512u) {
                float *mel = NULL;
                uint32_t mnf = 0u;
                if (q4_aud_mel_whisper_128(wav.samples, n_use, 16000u, 400u, 160u, 128u, &mel, &mnf) == Q4_AUD_OK) {
                    free(mel);
                }
                mel = NULL; mnf = 0u;
                if (q4_aud_mel_cohere_128(wav.samples, n_use, 16000u, 512u, 400u, 160u,
                                          128u, 0.97f, NULL, NULL, &mel, &mnf) == Q4_AUD_OK) {
                    free(mel);
                }
            }
        }
        free(wav.samples);
    }
}

/* =========================================================================
 * libFuzzer Entrypoint (compiled in BOTH libFuzzer and standalone builds)
 * ========================================================================= */

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!data || size < 2u) return 0;
    const uint8_t selector = data[0] % FUZZ_NUM_TARGETS;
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
        case 7: fuzz_target_image_decoders(payload, plen); break;
        case 8: fuzz_target_dflash2_and_dfly2(payload, plen); break;
        case 9: fuzz_target_wav_and_audio_dsp(payload, plen); break;
        default: break;
    }
    return 0;
}

/* =========================================================================
 * Valid Minimal Seed Builders (used by BOTH curated checks & standalone driver)
 * ========================================================================= */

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
    td.tensor_id   = 8u;  /* Q4_TID_LM_HEAD_2BIT (.q4sc sidecar shape) */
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

static size_t build_seed_q4ve(uint8_t *buf, size_t cap) {
    const size_t data_b = 4u * 8u * sizeof(float); /* 128 B */
    const size_t total  = sizeof(q4_vis_emb_hdr_t) + data_b;
    if (cap < total) return 0u;
    memset(buf, 0, total);
    float *fp = (float *)(buf + sizeof(q4_vis_emb_hdr_t));
    for (size_t i = 0u; i < 32u; i++) fp[i] = 0.25f * (float)i;
    q4_vis_emb_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic      = Q4_VIS_EMB_MAGIC;
    h.version    = Q4_VIS_VERSION;
    h.dtype      = Q4_VDT_F32;
    h.n_tokens   = 4u;
    h.grid_t     = 1u;
    h.grid_y     = 2u;
    h.grid_x     = 2u;
    h.out_dim    = 8u;
    h.src_w      = 64u;
    h.src_h      = 64u;
    h.resized_w  = 64u;
    h.resized_h  = 64u;
    h.data_bytes = data_b;
    h.data_crc32 = q4_vis_crc32(fp, data_b);
    memcpy(buf, &h, sizeof(h));
    return total;
}

static size_t build_seed_q4aud_kind(uint8_t *buf, size_t cap, uint32_t model_kind,
                                    const char *meta_opt, const char *vocab_opt) {
    const char *meta = meta_opt ? meta_opt :
        (model_kind == Q4_AUD_MODEL_COHERE_ASR2
            ? "{\"vocab_size\":16,\"enc_dim\":32,\"dec_dim\":32,\"enc_layers\":1,\"dec_layers\":1,\"lang_ids\":{\"en\":1,\"ar\":2}}"
            : (model_kind == Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS
                ? "{\"vocab_size\":16,\"dit_dim\":32,\"dit_layers\":1,\"text_dim\":16}"
                : (model_kind == Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC
                    ? "{\"llm_vocab_size\":32,\"llm_layers\":1,\"llm_hidden\":16,\"codec_dim\":16,\"codec_layers\":1,\"voices\":[{\"name\":\"v0\",\"ref_text\":\"hi\",\"ref_codes\":[1,2]}]}"
                    : "{\"vocab_size\":16,\"rope_theta\":1000000.0,\"arch\":\"qwen3_asr\"}")));
    const char *vocab = vocab_opt ? vocab_opt :
        (model_kind == Q4_AUD_MODEL_QWEN3_ASR_06B
            ? "[\"a\",\"b\",\"\\u0120hi\"]"
            : (model_kind == Q4_AUD_MODEL_COHERE_ASR2
                ? "{\"a\":0,\"b\":1}"
                : "a\nb\n \n"));
    const size_t mlen = strlen(meta);
    const size_t vlen = strlen(vocab);
    const size_t meta_off  = Q4_AUD_HEADER_BYTES;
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
    hdr.model_kind       = model_kind;
    hdr.flags            = Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    hdr.n_tensors        = 1u;
    hdr.sample_rate      = (model_kind == Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS ||
                            model_kind == Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC) ? 24000u : 16000u;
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

static size_t build_seed_q4aud(uint8_t *buf, size_t cap) {
    return build_seed_q4aud_kind(buf, cap, Q4_AUD_MODEL_QWEN3_ASR_06B, NULL, NULL);
}

/* Build valid minimal WAV buffer (PCM 8/16/24/32, Float32, or Extensible 0xFFFE) */
static size_t build_seed_wav(uint8_t *buf, size_t cap, uint16_t audio_fmt, uint16_t n_ch,
                             uint32_t sr, uint16_t bps, uint32_t n_frames, bool with_junk) {
    const bool extensible = (audio_fmt == 0xFFFEu);
    const uint32_t fmt_sz = extensible ? 40u : 16u;
    const uint32_t junk_sz = with_junk ? 5u : 0u; /* odd size to test RIFF word-alignment padding */
    const uint32_t junk_total = with_junk ? (8u + junk_sz + (junk_sz & 1u)) : 0u;
    const uint32_t bytes_per_samp = bps / 8u;
    const uint32_t data_sz = n_frames * n_ch * bytes_per_samp;
    const size_t total = 12u + 8u + fmt_sz + junk_total + 8u + data_sz;
    if (cap < total) return 0u;
    memset(buf, 0, total);

    size_t p = 0u;
    memcpy(buf + p, "RIFF", 4u); p += 4u;
    put_le32(buf + p, (uint32_t)(total - 8u)); p += 4u;
    memcpy(buf + p, "WAVE", 4u); p += 4u;

    if (with_junk) {
        memcpy(buf + p, "JUNK", 4u); p += 4u;
        put_le32(buf + p, junk_sz); p += 4u;
        memcpy(buf + p, "12345", junk_sz); p += junk_sz;
        if (junk_sz & 1u) buf[p++] = 0u;
    }

    memcpy(buf + p, "fmt ", 4u); p += 4u;
    put_le32(buf + p, fmt_sz); p += 4u;
    put_le16(buf + p + 0u, audio_fmt);
    put_le16(buf + p + 2u, n_ch);
    put_le32(buf + p + 4u, sr);
    put_le32(buf + p + 8u, sr * n_ch * bytes_per_samp);
    put_le16(buf + p + 12u, (uint16_t)(n_ch * bytes_per_samp));
    put_le16(buf + p + 14u, bps);
    if (extensible) {
        put_le16(buf + p + 16u, 22u);
        put_le16(buf + p + 18u, bps);
        put_le16(buf + p + 24u, (bps == 32u) ? 3u : 1u);
    }
    p += fmt_sz;

    memcpy(buf + p, "data", 4u); p += 4u;
    put_le32(buf + p, data_sz); p += 4u;
    for (uint32_t i = 0u; i < n_frames * n_ch; i++) {
        if (audio_fmt == 3u || (extensible && bps == 32u)) {
            float v = 0.25f * sinf(0.1f * (float)i);
            memcpy(buf + p, &v, 4u);
            p += 4u;
        } else if (bps == 16u) {
            int16_t s = (int16_t)(4000.0f * sinf(0.1f * (float)i));
            put_le16(buf + p, (uint16_t)s);
            p += 2u;
        } else if (bps == 8u) {
            buf[p++] = (uint8_t)(128u + (i & 31u));
        } else if (bps == 24u) {
            buf[p++] = (uint8_t)(i & 0xFFu);
            buf[p++] = (uint8_t)((i * 7u) & 0xFFu);
            buf[p++] = 0x10u;
        } else if (bps == 32u) {
            put_le32(buf + p, (uint32_t)(i * 100000u));
            p += 4u;
        }
    }
    return total;
}

/* Append a PNG chunk (length + 4CC + data + IEEE CRC32) */
static bool png_append_chunk(uint8_t *buf, size_t cap, size_t *io_pos,
                             const char type[4], const uint8_t *cdata, size_t clen) {
    if (*io_pos + 12u + clen > cap) return false;
    put_be32(buf + *io_pos, (uint32_t)clen);
    memcpy(buf + *io_pos + 4u, type, 4u);
    if (clen > 0u && cdata) memcpy(buf + *io_pos + 8u, cdata, clen);
    uint32_t crc = fuzz_crc32_ieee(buf + *io_pos + 4u, 4u + clen);
    put_be32(buf + *io_pos + 8u + clen, crc);
    *io_pos += 12u + clen;
    return true;
}

/* Build valid minimal PNG across color types (0/2/3/4/6), bit depths (1/8/16),
 * Adam7 interlace, optional 0-byte IDAT prefix, and optional 0-byte stored DEFLATE block. */
static size_t build_seed_png(uint8_t *buf, size_t cap, uint32_t w, uint32_t h,
                             uint8_t ctype, uint8_t bit_depth, uint8_t interlace,
                             bool prepend_empty_idat, bool prepend_empty_deflate_blk) {
    static const uint8_t k_sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (cap < 128u || w == 0u || h == 0u || w > 32u || h > 32u) return 0u;
    size_t pos = 0u;
    memcpy(buf, k_sig, 8u);
    pos = 8u;

    uint8_t ihdr[13];
    put_be32(ihdr + 0u, w);
    put_be32(ihdr + 4u, h);
    ihdr[8]  = bit_depth;
    ihdr[9]  = ctype;
    ihdr[10] = 0u;
    ihdr[11] = 0u;
    ihdr[12] = interlace;
    if (!png_append_chunk(buf, cap, &pos, "IHDR", ihdr, 13u)) return 0u;

    if (ctype == 3u) {
        uint8_t plte[12] = { 255,0,0, 0,255,0, 0,0,255, 255,255,255 };
        uint8_t trns[4]  = { 255, 128, 64, 0 };
        if (!png_append_chunk(buf, cap, &pos, "PLTE", plte, sizeof(plte))) return 0u;
        if (!png_append_chunk(buf, cap, &pos, "tRNS", trns, sizeof(trns))) return 0u;
    }

    const uint32_t ch = (ctype == 6u) ? 4u : (ctype == 2u) ? 3u : (ctype == 4u) ? 2u : 1u;
    const uint32_t bpp_bits = ch * bit_depth;
    uint8_t raw[4096];
    size_t raw_len = 0u;
    if (interlace == 0u) {
        size_t rb = ((size_t)w * bpp_bits + 7u) / 8u;
        raw_len = (size_t)h * (1u + rb);
        if (raw_len > sizeof(raw)) return 0u;
        memset(raw, 0, raw_len);
        for (uint32_t y = 0u; y < h; y++) {
            raw[y * (1u + rb)] = (uint8_t)(y % 5u); /* exercise all 5 PNG filters 0..4 */
            for (size_t x = 0u; x < rb; x++) {
                raw[y * (1u + rb) + 1u + x] = (uint8_t)((x * 17u + y * 31u) & 0xFFu);
            }
        }
    } else {
        static const uint32_t a7_x0[7] = {0,4,0,2,0,1,0}, a7_y0[7] = {0,0,4,0,2,0,1};
        static const uint32_t a7_dx[7] = {8,8,4,4,2,2,1}, a7_dy[7] = {8,8,8,4,4,2,2};
        for (int p = 0; p < 7; p++) {
            uint32_t pw = (w > a7_x0[p]) ? ((w - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            uint32_t ph = (h > a7_y0[p]) ? ((h - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (!pw || !ph) continue;
            size_t rb = ((size_t)pw * bpp_bits + 7u) / 8u;
            if (raw_len + (size_t)ph * (1u + rb) > sizeof(raw)) return 0u;
            memset(raw + raw_len, 0, (size_t)ph * (1u + rb));
            raw_len += (size_t)ph * (1u + rb);
        }
    }

    /* Pack zlib stream with optional leading 0-byte stored block + final stored block */
    uint8_t zbuf[4200];
    size_t zlen = 0u;
    zbuf[zlen++] = 0x78u;
    zbuf[zlen++] = 0x01u;
    if (prepend_empty_deflate_blk) {
        zbuf[zlen++] = 0x00u; /* BFINAL=0, BTYPE=00 (stored), LEN=0, NLEN=0xFFFF */
        zbuf[zlen++] = 0x00u; zbuf[zlen++] = 0x00u;
        zbuf[zlen++] = 0xFFu; zbuf[zlen++] = 0xFFu;
    }
    zbuf[zlen++] = 0x01u; /* BFINAL=1, BTYPE=00 */
    put_le16(zbuf + zlen, (uint16_t)raw_len); zlen += 2u;
    put_le16(zbuf + zlen, (uint16_t)(~raw_len)); zlen += 2u;
    memcpy(zbuf + zlen, raw, raw_len); zlen += raw_len;
    put_be32(zbuf + zlen, fuzz_adler32(raw, raw_len)); zlen += 4u;

    if (prepend_empty_idat) {
        if (!png_append_chunk(buf, cap, &pos, "IDAT", NULL, 0u)) return 0u;
    }
    if (!png_append_chunk(buf, cap, &pos, "IDAT", zbuf, zlen)) return 0u;
    if (!png_append_chunk(buf, cap, &pos, "IEND", NULL, 0u)) return 0u;
    return pos;
}

/* Recompute PNG chunk CRC32s in-place so mutated PNGs penetrate into DEFLATE/unfilter */
static void repair_png_crcs(uint8_t *buf, size_t len) {
    static const uint8_t k_sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (len < 20u || memcmp(buf, k_sig, 8u) != 0) return;
    size_t pos = 8u;
    while (pos + 12u <= len) {
        uint32_t clen = get_be32_u(buf + pos);
        if ((uint64_t)pos + 12ULL + (uint64_t)clen > (uint64_t)len) break;
        uint32_t crc = fuzz_crc32_ieee(buf + pos + 4u, 4u + (size_t)clen);
        put_be32(buf + pos + 8u + clen, crc);
        pos += 12u + (size_t)clen;
    }
}

/* Build valid minimal Baseline SOF0 JPEG (1-comp gray or 3-comp YCbCr, optional
 * EXIF APP1 Orientation, optional 16-bit DQT + large DC accumulation stress test). */
static size_t build_seed_jpeg(uint8_t *buf, size_t cap, uint8_t ncomp, bool with_exif,
                              bool stress_16bit_dqt_dc) {
    size_t p = 0u;
    if (cap < 2048u) return 0u;
    /* SOI */
    buf[p++] = 0xFFu; buf[p++] = 0xD8u;

    /* Optional EXIF APP1 (little-endian TIFF Orientation = 6) */
    if (with_exif) {
        static const uint8_t k_exif[] = {
            0xFF, 0xE1, 0x00, 0x22,
            'E','x','i','f',0,0,
            'I','I', 0x2A,0x00, 0x08,0x00,0x00,0x00,
            0x01,0x00,
            0x12,0x01, 0x03,0x00, 0x01,0x00,0x00,0x00, 0x06,0x00,0x00,0x00,
            0x00,0x00,0x00,0x00
        };
        memcpy(buf + p, k_exif, sizeof(k_exif));
        p += sizeof(k_exif);
    }

    /* DQT (8-bit table 0, or 16-bit table 0 with qt[0]=65535 for DC overflow test) */
    buf[p++] = 0xFFu; buf[p++] = 0xDBu;
    if (stress_16bit_dqt_dc) {
        put_be16(buf + p, 2u + 1u + 128u); p += 2u;
        buf[p++] = 0x10u; /* pq=1 (16-bit), tq=0 */
        for (int i = 0; i < 64; i++) { put_be16(buf + p, 65535u); p += 2u; }
    } else {
        put_be16(buf + p, 2u + 1u + 64u); p += 2u;
        buf[p++] = 0x00u; /* pq=0 (8-bit), tq=0 */
        for (int i = 0; i < 64; i++) buf[p++] = 1u;
    }

    /* SOF0 */
    const uint16_t W = stress_16bit_dqt_dc ? 256u : 8u;
    const uint16_t H = 8u;
    buf[p++] = 0xFFu; buf[p++] = 0xC0u;
    put_be16(buf + p, (uint16_t)(8u + 3u * ncomp)); p += 2u;
    buf[p++] = 8u; /* precision */
    put_be16(buf + p, H); p += 2u;
    put_be16(buf + p, W); p += 2u;
    buf[p++] = ncomp;
    for (uint8_t c = 0u; c < ncomp; c++) {
        buf[p++] = (uint8_t)(c + 1u);
        buf[p++] = 0x11u; /* 1x1 sampling */
        buf[p++] = 0u;    /* tq=0 */
    }

    /* DHT DC table 0: 1-bit code 0 -> cat 0 (or cat 11 for stress_16bit_dqt_dc) */
    buf[p++] = 0xFFu; buf[p++] = 0xC4u;
    put_be16(buf + p, 2u + 1u + 16u + 1u); p += 2u;
    buf[p++] = 0x00u; /* tc=0 (DC), th=0 */
    memset(buf + p, 0, 16u);
    buf[p] = 1u; /* 1 symbol of bit-length 1 (code 0) */
    p += 16u;
    buf[p++] = stress_16bit_dqt_dc ? 11u : 0u;

    /* DHT AC table 0: 1-bit code 0 -> 0x00 (EOB) */
    buf[p++] = 0xFFu; buf[p++] = 0xC4u;
    put_be16(buf + p, 2u + 1u + 16u + 1u); p += 2u;
    buf[p++] = 0x10u; /* tc=1 (AC), th=0 */
    memset(buf + p, 0, 16u);
    buf[p] = 1u;
    p += 16u;
    buf[p++] = 0x00u;

    /* SOS */
    buf[p++] = 0xFFu; buf[p++] = 0xDAu;
    put_be16(buf + p, (uint16_t)(6u + 2u * ncomp)); p += 2u;
    buf[p++] = ncomp;
    for (uint8_t c = 0u; c < ncomp; c++) {
        buf[p++] = (uint8_t)(c + 1u);
        buf[p++] = 0x00u; /* td=0, ta=0 */
    }
    buf[p++] = 0u; buf[p++] = 63u; buf[p++] = 0u;

    /* Entropy-coded data */
    if (stress_16bit_dqt_dc) {
        /* 32 MCUs x (DC code '0' + 11 bits '11111111111' (+2047) + AC EOB '0') = 13 bits/MCU */
        uint32_t bitbuf = 0u;
        int nbits = 0;
        for (int m = 0; m < 32; m++) {
            uint32_t sym = 0x0FFEu; /* 0, 11 ones, 0 = 13 bits */
            for (int b = 12; b >= 0; b--) {
                bitbuf = (bitbuf << 1) | ((sym >> b) & 1u);
                nbits++;
                if (nbits == 8) {
                    uint8_t outb = (uint8_t)(bitbuf & 0xFFu);
                    buf[p++] = outb;
                    if (outb == 0xFFu) buf[p++] = 0x00u; /* JPEG byte stuffing */
                    bitbuf = 0u; nbits = 0;
                }
            }
        }
        if (nbits > 0) {
            uint8_t outb = (uint8_t)((bitbuf << (8 - nbits)) & 0xFFu);
            buf[p++] = outb;
            if (outb == 0xFFu) buf[p++] = 0x00u;
        }
    } else {
        /* All-zero bits decode cleanly as DC diff=0 + AC EOB for 1..3 components */
        buf[p++] = 0x00u;
        buf[p++] = 0x00u;
    }

    /* EOI */
    buf[p++] = 0xFFu; buf[p++] = 0xD9u;
    return p;
}

static size_t build_seed_bmp(uint8_t *buf, size_t cap, uint16_t bpp, bool top_down) {
    const uint32_t w = 4u, h = 4u;
    const uint32_t pal_bytes = (bpp == 8u) ? (4u * 4u) : 0u;
    const uint32_t stride = (((w * bpp + 31u) / 32u) * 4u);
    const uint32_t pix_off = 54u + pal_bytes;
    const size_t total = pix_off + stride * h;
    if (cap < total) return 0u;
    memset(buf, 0, total);
    buf[0] = 'B'; buf[1] = 'M';
    put_le32(buf + 2u, (uint32_t)total);
    put_le32(buf + 10u, pix_off);
    put_le32(buf + 14u, 40u);
    put_le32(buf + 18u, w);
    put_le32(buf + 22u, top_down ? (uint32_t)(-(int32_t)h) : h);
    put_le16(buf + 26u, 1u);
    put_le16(buf + 28u, bpp);
    put_le32(buf + 30u, 0u);
    for (size_t i = 54u; i < total; i++) buf[i] = (uint8_t)(i & 3u);
    return total;
}

static size_t build_seed_pnm(uint8_t *buf, size_t cap, char kind, uint32_t maxv) {
    int n = 0;
    if (kind == '6') {
        n = snprintf((char *)buf, cap, "P6\n# fuzz\n2 2 %u\n", maxv);
        if (n <= 0 || (size_t)n + 24u > cap) return 0u;
        size_t pbytes = (maxv > 255u) ? 24u : 12u;
        memset(buf + n, 0x7Fu, pbytes);
        return (size_t)n + pbytes;
    } else if (kind == '5') {
        n = snprintf((char *)buf, cap, "P5 2 2 %u\n", maxv);
        if (n <= 0 || (size_t)n + 8u > cap) return 0u;
        size_t pbytes = (maxv > 255u) ? 8u : 4u;
        memset(buf + n, 0x40u, pbytes);
        return (size_t)n + pbytes;
    } else if (kind == '3') {
        n = snprintf((char *)buf, cap, "P3\n2 2 %u\n10 20 30 40 50 60 70 80 90 100 110 120\n", maxv);
        return (n > 0 && (size_t)n < cap) ? (size_t)n : 0u;
    } else {
        n = snprintf((char *)buf, cap, "P2\n2 2 %u\n10 20 30 40\n", maxv);
        return (n > 0 && (size_t)n < cap) ? (size_t)n : 0u;
    }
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
    h.flags            = 0u;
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
    uint32_t offs[3] = {0u, 1u, 2u};
    memcpy(buf + alpha_off, offs, sizeof(offs));
    buf[alpha_off + 12u] = 'a';
    buf[alpha_off + 13u] = 'b';
    fuzz_q4ocr_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    snprintf(td.name, sizeof(td.name), "stem.0.weight");
    td.dtype      = 0u;
    td.ndim       = 2u;
    td.shape[0]   = 4u;
    td.shape[1]   = 4u;
    td.data_off   = payload_off;
    td.data_bytes = 64u;
    memcpy(buf + tensors_off, &td, sizeof(td));
    fuzz_q4ocr_db_op_t op;
    memset(&op, 0, sizeof(op));
    op.opcode      = 5u;
    op.n_inputs    = 2u;
    op.out_slot    = 1u;
    op.in_slots[0] = 0u;
    op.in_slots[1] = 0u;
    op.w_idx       = -1;
    op.b_idx       = -1;
    memcpy(buf + db_ops_off, &op, sizeof(op));
    return total;
}

static size_t build_seed_q4rf(uint8_t *buf, size_t cap, bool with_vmap) {
    /* Header(4096) + optional pruned vmap(64) + 2 TensorDescs(128) + Payload(256) */
    const size_t vmap_off = Q4_RF_HEADER_BYTES;
    const size_t vmap_len = with_vmap ? (16u * sizeof(uint32_t)) : 0u;
    const size_t tbl_off  = vmap_off + vmap_len;
    const size_t tbl_len  = 2u * sizeof(q4_rf_tensor_desc_t);
    const size_t data_off = tbl_off + tbl_len;
    const size_t pay_emb  = 16u * 16u * sizeof(float); /* 1024 B token_embd [16, 16] F32 */
    const size_t pay_norm = 16u * sizeof(float);       /* 64 B output_norm [16, 1] F32 */
    const size_t total    = data_off + pay_emb + pay_norm;
    if (cap < total) return 0u;
    memset(buf, 0, total);

    if (with_vmap) {
        uint32_t *vm = (uint32_t *)(buf + vmap_off);
        for (uint32_t i = 0u; i < 16u; i++) vm[i] = i;
    }

    q4_rf_tensor_desc_t tds[2];
    memset(tds, 0, sizeof(tds));
    tds[0].role_id     = Q4_RF_ROLE_TOKEN_EMBD;
    tds[0].layer_id    = -1;
    tds[0].qtype       = Q4_RF_QT_F32;
    tds[0].rows        = 16u;
    tds[0].cols        = 16u;
    tds[0].file_offset = data_off;
    tds[0].byte_size   = pay_emb;
    tds[0].crc32       = q4_vis_crc32(buf + data_off, pay_emb);

    tds[1].role_id     = Q4_RF_ROLE_OUTPUT_NORM;
    tds[1].layer_id    = -1;
    tds[1].qtype       = Q4_RF_QT_F32;
    tds[1].rows        = 16u;
    tds[1].cols        = 1u;
    tds[1].file_offset = data_off + pay_emb;
    tds[1].byte_size   = pay_norm;
    tds[1].crc32       = q4_vis_crc32(buf + data_off + pay_emb, pay_norm);
    memcpy(buf + tbl_off, tds, sizeof(tds));

    q4_rf_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic              = Q4_RF_MAGIC;
    hdr.version            = Q4_RF_FMT_VERSION;
    hdr.header_bytes       = Q4_RF_HEADER_BYTES;
    hdr.flags              = Q4_RF_FLAG_HAS_PAYLOAD_SHA256 | Q4_RF_FLAG_TIED_EMBED |
                             (with_vmap ? Q4_RF_FLAG_PRUNED_VOCAB_MAP : 0u);
    hdr.num_layers         = 1u;
    hdr.hidden_size        = 16u;
    hdr.intermediate_size  = 32u;
    hdr.vocab_size         = 32u;
    hdr.pruned_vocab_size  = 16u;
    hdr.max_context_len    = 64u;
    hdr.gqa_q_heads        = 1u;
    hdr.gqa_kv_heads       = 1u;
    hdr.gqa_head_dim       = 16u;
    hdr.rope_rot_dim       = 16u;
    hdr.rope_theta         = 10000.0f;
    hdr.rms_norm_eps       = 1e-6f;
    hdr.gdn_k_heads        = 1u;
    hdr.gdn_v_heads        = 1u;
    hdr.gdn_k_dim          = 16u;
    hdr.gdn_v_dim          = 16u;
    hdr.gdn_conv_kernel    = 4u;
    hdr.full_attn_interval = 1u;
    hdr.tensor_count       = 2u;
    hdr.tensor_table_off   = tbl_off;
    hdr.vocab_map_off      = with_vmap ? vmap_off : 0u;
    hdr.data_off           = data_off;
    hdr.total_file_bytes   = total;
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

static size_t build_seed_q4df(uint8_t *buf, size_t cap) {
    const size_t total = sizeof(q4_dflash2_header_t) + sizeof(q4_tensor_desc_t) + 256u;
    if (cap < total) return 0u;
    memset(buf, 0, total);

    q4_dflash2_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic                  = Q4_MAGIC_DFLASH2;
    h.version                = Q4_FORMAT_VERSION;
    h.header_bytes           = (uint32_t)sizeof(q4_dflash2_header_t);
    h.total_file_bytes       = total;
    h.n_layers               = 5u;
    h.hidden_size            = 2048u;
    h.intermediate_size      = 6144u;
    h.n_heads_q              = 16u;
    h.n_heads_kv             = 2u;
    h.head_dim               = 128u;
    h.rotary_dim             = 128u;
    h.sliding_window         = 2048u;
    h.ring_capacity          = 2064u;
    h.block_size             = 8u;
    h.n_draft_tokens         = 7u;
    h.vocab_size             = 248320u;
    h.draft_vocab_size       = 248320u;
    h.rope_theta             = 10000000.0;
    h.rms_norm_eps           = 1e-6f;
    h.attn_scale             = 0.08838835f;
    h.output_multiplier      = 1.0f;
    h.tensor_dir_off         = sizeof(q4_dflash2_header_t);
    h.tensor_count           = 1u;
    h.transformer_data_off   = sizeof(q4_dflash2_header_t) + sizeof(q4_tensor_desc_t);
    h.transformer_data_bytes = 256u;
    memcpy(buf, &h, sizeof(h));

    q4_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.tensor_id   = 100u;
    td.qtype       = Q4_QT_F32;
    td.n_dims      = 1u;
    td.dims[0]     = 64u;
    td.file_offset = h.transformer_data_off;
    td.byte_size   = 256u;
    memcpy(buf + h.tensor_dir_off, &td, sizeof(td));
    return total;
}

static size_t build_seed_q4dy(uint8_t *buf, size_t cap, uint32_t variant_id) {
    const size_t dir_off  = Q4DY_HEADER_BYTES;
    const size_t data_off = dir_off + sizeof(q4_tensor_desc_t);
    const size_t data_len = 64u * sizeof(float); /* 256 B F32 ctrl vector */
    const size_t total    = (data_off + data_len + 4095u) & ~(size_t)4095u;
    if (cap < total) return 0u;
    memset(buf, 0, total);

    float *fp = (float *)(buf + data_off);
    for (size_t i = 0u; i < 64u; i++) fp[i] = 1.0f;

    q4_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.tensor_id   = (variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L)
                   ? Q4_TID_DY_STAGE_A_PRE_NORM_E
                   : Q4_TID_DY_MTP_ENORM;
    td.layer_id    = Q4_LAYER_GLOBAL;
    td.qtype       = Q4_QT_F32;
    td.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    td.n_dims      = 1u;
    td.dims[0]     = 64u;
    td.file_offset = data_off;
    td.byte_size   = data_len;
    td.crc32       = q4_vis_crc32(fp, data_len);
    memcpy(buf + dir_off, &td, sizeof(td));

    q4_dfly2_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic                 = Q4_MAGIC_DFLY2;
    h.version               = Q4DY_FORMAT_VERSION;
    h.header_bytes          = Q4DY_HEADER_BYTES;
    h.flags                 = Q4DY_FLAG_HAS_CRC32;
    h.total_file_bytes      = total;
    h.variant_id            = variant_id;
    h.n_layers              = (variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) ? 4u : 5u;
    h.hidden_size           = 64u;
    h.intermediate_size     = 128u;
    h.correction_inter_size = 128u;
    h.n_heads_q             = 4u;
    h.n_heads_kv            = 2u;
    h.head_dim              = 16u;
    h.rotary_dim            = 16u;
    h.hc_count              = (variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) ? 3u : 1u;
    h.hc_lowrank            = (variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) ? 32u : 0u;
    h.stage_a_rank          = (variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) ? 32u : 0u;
    h.block_size            = Q4_DFLY2_BLOCK_SIZE;
    h.n_draft_tokens        = Q4_DFLY2_MAX_DRAFT;
    h.vocab_size            = 256u;
    h.n_qsa_kv_layers       = h.n_layers;
    h.rope_theta            = 10000000.0;
    h.rms_norm_eps          = 1e-6f;
    h.attn_scale            = 0.25f;
    h.tensor_dir_off        = dir_off;
    h.tensor_count          = 1u;
    h.payload_crc32         = q4_vis_crc32(buf + Q4DY_HEADER_BYTES, total - Q4DY_HEADER_BYTES);
    memcpy(buf, &h, sizeof(h));
    uint32_t hcrc = fuzz_dfly2_hdr_crc32(buf);
    memcpy(buf + 24u, &hcrc, 4u);
    return total;
}

/* Build valid minimal .q4pc v1 or .q4state v2 seed using production writer */
static size_t build_seed_q4pc_or_state(uint8_t *buf, size_t cap, bool is_v2) {
    if (!fuzz_ensure_init()) return 0u;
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

    char path[384];
    if (is_v2) {
        snprintf(path, sizeof(path), "%s/fuzz_state.q4state", g_tmp_dir);
        if (q4_state_file_write_atomic(path, k_fuzz_model_fp, k_fuzz_probe_toks, 4u, &st) != 0) {
            return 0u;
        }
    } else {
        /* Build v1 .q4pc via q4_prefix_cache_save into a scratch dir */
        char dir[320];
        snprintf(dir, sizeof(dir), "%s/fuzz_pc_v1", g_tmp_dir);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(dir, k_fuzz_model_fp, 4u);
        if (!pc) return 0u;
        int rc = q4_prefix_cache_save(pc, k_fuzz_probe_toks, 4u, Q4_PC_ANCHOR_EXACT, &st);
        q4_prefix_cache_close(pc);
        if (rc != 0) return 0u;
        /* Locate the saved .q4pc file */
        uint8_t psha[32];
        q4_sha256(k_fuzz_probe_toks, 4u * sizeof(int32_t), psha);
        static const char hx[] = "0123456789abcdef";
        char hex16[17];
        for (int i = 0; i < 8; i++) {
            hex16[i * 2]     = hx[(psha[i] >> 4) & 0xFu];
            hex16[i * 2 + 1] = hx[psha[i] & 0xFu];
        }
        hex16[16] = '\0';
        snprintf(path, sizeof(path), "%s/%s_4_exact.q4pc", dir, hex16);
    }

    FILE *fp = fopen(path, "rb");
    if (!fp) return 0u;
    size_t got = fread(buf, 1u, cap, fp);
    fclose(fp);
    (void)unlink(path);
    return got;
}

static size_t build_seed_q4lsc(uint8_t *buf, size_t cap) {
    if (!fuzz_ensure_init()) return 0u;
    char path[384];
    snprintf(path, sizeof(path), "%s/fuzz_lsc.q4lsc", g_tmp_dir);
    (void)unlink(path);
    q4_lsc_t *lsc = q4_lsc_open(path);
    if (!lsc) return 0u;
    const char *txt = "harmony adversarial fuzz seed";
    (void)q4_lsc_append(lsc, Q4_LSC_REC_TURN, "user", txt, strlen(txt), k_fuzz_probe_toks, 4u);
    (void)q4_lsc_append(lsc, Q4_LSC_REC_OCR_PAGE, "page1", "ok", 2u, k_fuzz_probe_toks, 2u);
    q4_lsc_close(lsc);
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0u;
    size_t got = fread(buf, 1u, cap, fp);
    fclose(fp);
    (void)unlink(path);
    return got;
}

static size_t build_seed_q8gd(uint8_t *buf, size_t cap) {
    float src[64];
    for (size_t i = 0u; i < 64u; i++) src[i] = (float)i * 0.125f - 4.0f;
    size_t out_b = 0u;
    if (q4_gdn_state_pack_q8_0(src, 64u, buf, cap, &out_b) != 0) return 0u;
    return out_b;
}

/* =========================================================================
 * Curated Deterministic Adversarial Integrity & Edge-Case Checks
 * ========================================================================= */

static int run_curated_integrity_checks(int target_filter) {
    int fails = 0;
    uint8_t buf[16384];

    /* Target 0 curated: .q4rm + oversized tensor_count + .q4ve integer-overflow guard */
    if (target_filter < 0 || target_filter == 0) {
        size_t n = build_seed_q4rm(buf, sizeof(buf));
        fuzz_target_q4rm_and_sidecars(buf, n);
        uint8_t bad_rm[sizeof(q4_rm_header_t)];
        memcpy(bad_rm, buf, sizeof(bad_rm));
        q4_rm_header_t hdr;
        memcpy(&hdr, bad_rm, sizeof(hdr));
        hdr.tensor_count   = 70000ULL;
        hdr.tensor_dir_off = sizeof(q4_rm_header_t);
        memcpy(bad_rm, &hdr, sizeof(hdr));
        fuzz_target_q4rm_and_sidecars(bad_rm, sizeof(bad_rm));
        hdr.tensor_count   = 1ULL;
        hdr.tensor_dir_off = 0xFFFFFFFFFFFFF000ULL;
        memcpy(bad_rm, &hdr, sizeof(hdr));
        fuzz_target_q4rm_and_sidecars(bad_rm, sizeof(bad_rm));

        /* Valid .q4ve + crafted uint64 multiplication wraparound (0x80000000 * 0x80000000 * 4 == 0) */
        n = build_seed_q4ve(buf, sizeof(buf));
        fuzz_target_q4rm_and_sidecars(buf, n);
        q4_vis_emb_hdr_t vh;
        memset(&vh, 0, sizeof(vh));
        vh.magic      = Q4_VIS_EMB_MAGIC;
        vh.version    = Q4_VIS_VERSION;
        vh.dtype      = Q4_VDT_F32;
        vh.n_tokens   = 0x80000000u;
        vh.out_dim    = 0x80000000u;
        vh.data_bytes = 0ULL;
        char ve_path[384];
        if (write_temp_blob("fuzz_ve.q4ve", (const uint8_t *)&vh, sizeof(vh), ve_path, sizeof(ve_path))) {
            q4_vis_emb_t ve;
            memset(&ve, 0, sizeof(ve));
            if (q4_vis_load_q4ve(ve_path, &ve) == 0) {
                fprintf(stderr, "[FAIL] curated overflow .q4ve (0x80000000*0x80000000*4==0) was NOT rejected!\n");
                q4_vis_emb_free(&ve);
                fails++;
            }
        }
    }

    /* Target 1 curated: valid .q4aud MUST open, 1-bit tamper MUST fail, extreme vocab_size MUST fail cleanly */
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
        /* Extreme vocab_size in meta_json (must NOT attempt multi-GB calloc!) */
        for (uint32_t k = 1u; k <= 4u; k++) {
            n = build_seed_q4aud_kind(buf, sizeof(buf), k,
                                      "{\"vocab_size\":4294967295,\"llm_vocab_size\":4294967295,\"codec_n_fft\":16,\"codec_hop\":65536}",
                                      "a\nb\n");
            fuzz_target_q4aud(buf, n);
        }
        /* Integer overflow offset in header */
        n = build_seed_q4aud(buf, sizeof(buf));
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
        fuzz_q4ocr_hdr_t h;
        memcpy(&h, buf, sizeof(h));
        h.alphabet_offset = UINT64_MAX - 15ULL;
        h.alphabet_bytes  = 32u;
        memcpy(buf, &h, sizeof(h));
        fuzz_target_q4ocr(buf, n);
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
        n = build_seed_q4img(buf, sizeof(buf));
        q4_img_header_t ih;
        memcpy(&ih, buf, sizeof(ih));
        ih.tensor_table_off = 0xFFFFFFFFFFFFF000ULL;
        ih.tensor_count     = 64u;
        memcpy(buf, &ih, sizeof(ih));
        fuzz_target_q4img(buf, n);
    }

    /* Target 4 curated: .q4pc v1 + .q4state v2 + .q4ks + .q4lsc + Q8GD round-trip & 1-bit tamper */
    if (target_filter < 0 || target_filter == 4) {
        size_t n_v1 = build_seed_q4pc_or_state(buf, sizeof(buf), false);
        if (n_v1 == 0u) {
            fprintf(stderr, "[FAIL] curated valid .q4pc v1 seed build failed\n");
            fails++;
        } else {
            fuzz_target_state_and_kv_snapshot(buf, n_v1);
            /* 1-bit payload tamper in .q4pc v1 MUST be rejected by load_best_cb */
            buf[n_v1 - 1u] ^= 0x01u;
            char pc1[384];
            if (write_temp_blob("fuzz_pc_v1/fuzz.q4pc", buf, n_v1, pc1, sizeof(pc1))) {
                char pdir[320];
                snprintf(pdir, sizeof(pdir), "%s/fuzz_pc_v1", g_tmp_dir);
                q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, k_fuzz_model_fp, 4u);
                if (pc) {
                    uint32_t ml = 0u; uint8_t ak = 0u; bool fr = false;
                    if (q4_prefix_cache_load_best_cb(pc, k_fuzz_probe_toks, 4u, 4u,
                                                     fuzz_prefix_visit_cb, NULL, &ml, &ak, &fr) == 1) {
                        fprintf(stderr, "[FAIL] curated 1-bit tampered .q4pc v1 was NOT rejected\n");
                        fails++;
                    }
                    q4_prefix_cache_close(pc);
                }
                (void)unlink(pc1);
            }
        }

        size_t n_v2 = build_seed_q4pc_or_state(buf, sizeof(buf), true);
        if (n_v2 == 0u) {
            fprintf(stderr, "[FAIL] curated valid .q4state v2 seed build failed\n");
            fails++;
        } else {
            fuzz_target_state_and_kv_snapshot(buf, n_v2);
            /* Flip 1 bit inside actual KV payload (4096 hdr + 16 tokens = off 4112) */
            buf[4096u + 16u] ^= 0x01u;
            char st_path[384];
            if (write_temp_blob("fuzz_state.q4state", buf, n_v2, st_path, sizeof(st_path))) {
                q4_prefix_state_t r_st;
                memset(&r_st, 0, sizeof(r_st));
                int32_t *r_toks = NULL;
                uint32_t r_n = 0u;
                if (q4_state_file_read_verified(st_path, k_fuzz_model_fp, &r_st, &r_toks, &r_n) == 0) {
                    fprintf(stderr, "[FAIL] curated tampered .q4state v2 was NOT rejected\n");
                    q4_prefix_state_free(&r_st);
                    free(r_toks);
                    fails++;
                }
            }
        }

        size_t n_lsc = build_seed_q4lsc(buf, sizeof(buf));
        if (n_lsc > 0u) {
            fuzz_target_state_and_kv_snapshot(buf, n_lsc);
            /* Torn tail (truncate 5 bytes) MUST recover cleanly */
            if (n_lsc > 5u) fuzz_target_state_and_kv_snapshot(buf, n_lsc - 5u);
        }
        size_t n_q8 = build_seed_q8gd(buf, sizeof(buf));
        if (n_q8 > 0u) {
            fuzz_target_state_and_kv_snapshot(buf, n_q8);
            /* NaN/Inf scale in Q8GD block */
            uint32_t nan_bits = 0x7FC00000u;
            memcpy(buf + 16u, &nan_bits, 4u);
            fuzz_target_state_and_kv_snapshot(buf, n_q8);
        }
    }

    /* Target 5 curated: adversarial HTTP/1.1 + Bearer + SSE + JSON + Tool-Call edge cases */
    if (target_filter < 0 || target_filter == 5) {
        static const char *const k_http_cases[] = {
            /* Content-Length uint64 overflow / negative / absurdly huge / conflicting TE+CL */
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 18446744073709551615\r\n\r\n{}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: -1\r\n\r\n{}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 99999999999999999999999999\r\n\r\n{}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            /* Chunked overflow, extensions, trailers, embedded 0\r\n\r\n, malformed chunked */
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFF\r\nabc\r\n0\r\n\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n5;ext=1\r\nhello\r\n0;fin=1\r\nX-Trailer: ok\r\n\r\n",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhelloXX0\r\n\r\n",
            /* Bearer / x-api-key edge cases (whitespace, partial prefix, empty, exact, wrong) */
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer   fuzz-secret-key  \r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: fuzz-secret-key\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer wrong-key\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Basic Zm9vOmJhcg==\r\n\r\n",
            /* Host & Origin DNS-rebinding & IPv6 checks */
            "GET /v1/models HTTP/1.1\r\nHost: evil.attacker.test\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: [::1]:8080\r\nOrigin: http://[::1]:8080\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.test\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            /* OpenAI chat / completions / embeddings / responses / Anthropic messages / models / stats / cancel / trim / shrink / prewarm */
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "GET /api/v1/agents HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
            "POST /api/v1/agents/agent-alpha/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 0\r\n\r\n",
            "POST /api/v1/agents/background/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 0\r\n\r\n",
            "POST /api/v1/agents/nonexistent\"\\\x01/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 0\r\n\r\n",
            "POST /api/abort HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 0\r\n\r\n",
            "POST /api/trim HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 20\r\n\r\n{\"level\":\"critical\"}",
            "POST /v1/harmony/shrink HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 20\r\n\r\n{\"action\":\"reclaim\"}",
            "POST /api/prewarm HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 43\r\n\r\n{\"draft_text\":\"hello\",\"priority\":\"typing\"}",
            "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 35\r\n\r\n{\"model\":\"qwen4\",\"prompt\":\"hello\"}",
            "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 34\r\n\r\n{\"model\":\"qwen4\",\"input\":\"hello\"}",
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nX-Harmony-Agent-Id: agent-alpha\r\nX-Harmony-Priority: P1\r\nContent-Length: 54\r\n\r\n{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 48\r\n\r\n{\"model\":\"qwen4\",\"input\":\"hello\",\"stream\":true}",
            "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 62\r\n\r\n{\"system\":\"sys\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            /* Malformed UTF-8, surrogate pairs, truncated escapes, tool-call XML/JSON */
            "{\"messages\":[{\"role\":\"user\",\"content\":\"\\uD800\\uZZZZ\xFF\xFE\xC0\xAF\xED\xA0\x80\"}]}",
            "{\"messages\":[{\"role\":\"assistant\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":1}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\",\"content\":\"ok\"}]}",
            "<tool_call><function=get_weather><parameter=city>Cairo</parameter><parameter=bad>\xFF\xFE</parameter></function></tool_call>",
            "[{\"type\":\"function\",\"function\":{\"name\":\"search\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]",
            "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hello\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}]}",
        };
        for (size_t i = 0; i < sizeof(k_http_cases) / sizeof(k_http_cases[0]); i++) {
            fuzz_target_http_and_json((const uint8_t *)k_http_cases[i], strlen(k_http_cases[i]));
        }
        /* Direct non-NUL-terminated Bearer header (tests check_bearer_auth bounds!) */
        {
            const char *auth_hdr = "Authorization: Bearer fuzz-secret-key";
            fuzz_target_http_and_json((const uint8_t *)auth_hdr, strlen(auth_hdr));
        }
        /* Deeply nested JSON (depth 200 > 64 cap) without NUL terminator */
        uint8_t *deep = (uint8_t *)malloc(512u);
        if (deep) {
            for (size_t i = 0; i < 200u; i++) deep[i] = '[';
            deep[200u] = '1';
            for (size_t i = 0; i < 200u; i++) deep[201u + i] = ']';
            fuzz_target_http_and_json(deep, 401u);
            for (size_t i = 0; i < 200u; i++) deep[i] = '{';
            fuzz_target_http_and_json(deep, 200u);
            free(deep);
        }
        /* Oversized > 64 KiB HTTP header (must cleanly return 431) + embedded NUL */
        uint8_t *big_hdr = (uint8_t *)malloc(70000u);
        if (big_hdr) {
            memcpy(big_hdr, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: ", 60u);
            memset(big_hdr + 60u, 'B', 66000u);
            memcpy(big_hdr + 66060u, "\r\nContent-Length: 2\r\n\r\n{}", 25u);
            fuzz_target_http_and_json(big_hdr, 66085u);
            big_hdr[80u] = '\0'; /* embedded NUL inside header */
            fuzz_target_http_and_json(big_hdr, 200u);
            free(big_hdr);
        }
    }

    /* Target 6 curated: .q4rf header CRC32 + SHA-256 tamper + extreme dimension overflow */
    if (target_filter < 0 || target_filter == 6) {
        size_t n = build_seed_q4rf(buf, sizeof(buf), true);
        fuzz_target_q4rf(buf, n);
        /* 1-bit payload tamper MUST fail SHA-256 verification */
        buf[n - 1u] ^= 0x01u;
        char path[384], err[256];
        if (write_temp_blob("fuzz_rf.q4rf", buf, n, path, sizeof(path))) {
            q4_reflex_cfg_t rcfg;
            q4_reflex_cfg_default(&rcfg);
            rcfg.num_threads   = 1u;
            rcfg.verify_sha256 = true;
            q4_reflex_engine_t *reng = NULL;
            int rc = q4_reflex_open(path, &rcfg, &reng, err, sizeof(err));
            if (rc == Q4_RF_OK || reng != NULL) {
                fprintf(stderr, "[FAIL] curated 1-bit tampered .q4rf was NOT rejected (rc=%d)\n", rc);
                if (reng) q4_reflex_close(reng);
                fails++;
            }
        }
        /* Extreme dimension wraparound (HK*DK uint32 wrap & huge vocab_size with valid CRC32!) */
        n = build_seed_q4rf(buf, sizeof(buf), true);
        q4_rf_header_t rh;
        memcpy(&rh, buf, sizeof(rh));
        rh.gdn_k_heads = 0x10000000u;
        rh.gdn_v_heads = 0x10000000u;
        rh.gdn_k_dim   = 16u;
        rh.vocab_size  = 0x40000000u;
        rh.header_crc32 = q4_vis_crc32(&rh, offsetof(q4_rf_header_t, header_crc32));
        memcpy(buf, &rh, sizeof(rh));
        fuzz_target_q4rf(buf, n);
    }

    /* Target 7 curated: 0-byte IDAT chunk, 0-byte stored DEFLATE block, truncated headers,
     * extreme dims, bad CRCs, bad Adler-32, oversubscribed Huffman, 16-bit DQT JPEG DC overflow */
    if (target_filter < 0 || target_filter == 7) {
        /* 7a. 0-byte IDAT chunk BEFORE valid IDAT (RFC 2083 valid!) across ALL 3 PNG decoders */
        size_t n_zidat = build_seed_png(buf, sizeof(buf), 4u, 4u, 6u, 8u, 0u, true, false);
        fuzz_target_image_decoders(buf, n_zidat);

        /* 7b. 0-byte stored DEFLATE block BEFORE valid stored block across ALL 3 PNG decoders */
        size_t n_zdef = build_seed_png(buf, sizeof(buf), 4u, 4u, 2u, 8u, 0u, false, true);
        fuzz_target_image_decoders(buf, n_zdef);

        /* 7c. PNG with ONLY a 0-byte IDAT chunk (must fail cleanly without UB) */
        {
            static const uint8_t k_sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
            size_t p = 8u;
            memcpy(buf, k_sig, 8u);
            uint8_t ihdr[13] = { 0,0,0,2, 0,0,0,2, 8, 2, 0, 0, 0 };
            (void)png_append_chunk(buf, sizeof(buf), &p, "IHDR", ihdr, 13u);
            (void)png_append_chunk(buf, sizeof(buf), &p, "IDAT", NULL, 0u);
            (void)png_append_chunk(buf, sizeof(buf), &p, "IEND", NULL, 0u);
            fuzz_target_image_decoders(buf, p);
        }

        /* 7d. Valid PNG + 1-bit bad CRC32 MUST be rejected by strict CRC decoders (img_vae & ocr) */
        size_t n_png = build_seed_png(buf, sizeof(buf), 4u, 4u, 6u, 8u, 0u, false, false);
        fuzz_target_image_decoders(buf, n_png);
        buf[29u] ^= 0x01u; /* flip 1 bit in IHDR CRC32 */
        char ppath[384];
        if (write_temp_blob("fuzz_img.png", buf, n_png, ppath, sizeof(ppath))) {
            uint8_t *rgba = NULL; uint32_t w = 0u, h = 0u;
            if (q4_img_read_png_rgba(ppath, &rgba, &w, &h, NULL) == Q4_IMG_OK) {
                fprintf(stderr, "[FAIL] curated bad-CRC PNG was NOT rejected by q4_img_read_png_rgba\n");
                free(rgba);
                fails++;
            }
            if (q4_ocr_decode_png_mem(buf, n_png, &rgba, &w, &h) == Q4_OCR_OK) {
                fprintf(stderr, "[FAIL] curated bad-CRC PNG was NOT rejected by q4_ocr_decode_png_mem\n");
                free(rgba);
                fails++;
            }
        }

        /* 7e. Truncated PNG headers at EVERY byte offset 0..64 */
        n_png = build_seed_png(buf, sizeof(buf), 4u, 4u, 3u, 8u, 1u, false, false);
        for (size_t cut = 0u; cut <= 64u && cut <= n_png; cut++) {
            fuzz_target_image_decoders(buf, cut);
        }

        /* 7f. Extreme PNG dimensions (0, 65535, 0xFFFFFFFF, > MAX_PIXELS) with valid CRCs */
        static const uint32_t k_bad_dims[5][2] = {
            { 0u, 16u }, { 16u, 0u }, { 0xFFFFFFFFu, 2u }, { 16385u, 16385u }, { 8001u, 8001u }
        };
        for (size_t d = 0u; d < 5u; d++) {
            n_png = build_seed_png(buf, sizeof(buf), 2u, 2u, 6u, 8u, 0u, false, false);
            put_be32(buf + 16u, k_bad_dims[d][0]);
            put_be32(buf + 20u, k_bad_dims[d][1]);
            repair_png_crcs(buf, n_png);
            fuzz_target_image_decoders(buf, n_png);
        }

        /* 7g. Valid JPEG + EXIF + 16-bit DQT DC-overflow adversarial JPEG + truncations */
        size_t n_jpg = build_seed_jpeg(buf, sizeof(buf), 3u, true, false);
        fuzz_target_image_decoders(buf, n_jpg);
        for (size_t cut = 0u; cut <= 48u && cut <= n_jpg; cut++) {
            fuzz_target_image_decoders(buf, cut);
        }
        size_t n_jpg_ovf = build_seed_jpeg(buf, sizeof(buf), 1u, false, true);
        fuzz_target_image_decoders(buf, n_jpg_ovf);

        /* 7h. BMP (8/24/32-bit, top-down, INT32_MIN height) & PNM (P2/P3/P5/P6, extreme maxval) */
        size_t n_bmp = build_seed_bmp(buf, sizeof(buf), 24u, true);
        fuzz_target_image_decoders(buf, n_bmp);
        put_le32(buf + 22u, 0x80000000u); /* INT32_MIN height */
        fuzz_target_image_decoders(buf, n_bmp);
        const char pnm_kinds[4] = { '2', '3', '5', '6' };
        for (int k = 0; k < 4; k++) {
            size_t n_pnm = build_seed_pnm(buf, sizeof(buf), pnm_kinds[k], (k & 1) ? 65535u : 255u);
            fuzz_target_image_decoders(buf, n_pnm);
        }
        const char *bad_pnm = "P6 999999 999999 65536\n";
        fuzz_target_image_decoders((const uint8_t *)bad_pnm, strlen(bad_pnm));
    }

    /* Target 8 curated: DFlash2 Q4DF & DFly2 Q4DY (AKTOR + SHISUIKI) + CRC tamper + ScaleAudit */
    if (target_filter < 0 || target_filter == 8) {
        size_t n_df = build_seed_q4df(buf, sizeof(buf));
        fuzz_target_dflash2_and_dfly2(buf, n_df);

        for (uint32_t vid = 1u; vid <= 2u; vid++) {
            size_t n_dy = build_seed_q4dy(buf, sizeof(buf), vid);
            fuzz_target_dflash2_and_dfly2(buf, n_dy);

            /* Valid header MUST pass q4_dfly2_validate_header */
            q4_dfly2_host_hdr_t hh;
            memcpy(&hh, buf, sizeof(hh));
            if (q4_dfly2_validate_header(&hh, (uint64_t)n_dy) != Q4_OK) {
                fprintf(stderr, "[FAIL] curated valid Q4DY (variant=%u) header failed validation\n", vid);
                fails++;
            }
            /* Flip 1 bit in header -> MUST fail CRC32 */
            buf[100u] ^= 0x01u;
            memcpy(&hh, buf, sizeof(hh));
            if (q4_dfly2_validate_header(&hh, (uint64_t)n_dy) == Q4_OK) {
                fprintf(stderr, "[FAIL] curated tampered Q4DY (variant=%u) header was NOT rejected\n", vid);
                fails++;
            }
            /* Non-FTZ ScaleAudit sa_nan != 0 with valid CRC32 -> MUST fail closed */
            buf[100u] ^= 0x01u;
            uint32_t one = 1u;
            memcpy(buf + 536u, &one, 4u); /* sa_nan = 1 */
            uint32_t hcrc = fuzz_dfly2_hdr_crc32(buf);
            memcpy(buf + 24u, &hcrc, 4u);
            memcpy(&hh, buf, sizeof(hh));
            if (q4_dfly2_validate_header(&hh, (uint64_t)n_dy) == Q4_OK) {
                fprintf(stderr, "[FAIL] curated Q4DY with sa_nan=1 was NOT rejected\n");
                fails++;
            }
        }
    }

    /* Target 9 curated: WAV PCM8/16/24/32, Float32 (with NaN/Inf), Extensible, odd JUNK, truncated */
    if (target_filter < 0 || target_filter == 9) {
        static const uint16_t k_fmts[6] = { 1u, 1u, 1u, 1u, 3u, 0xFFFEu };
        static const uint16_t k_bps[6]  = { 8u, 16u, 24u, 32u, 32u, 16u };
        static const uint16_t k_chs[6]  = { 1u, 2u, 4u, 1u, 2u, 2u };
        for (int i = 0; i < 6; i++) {
            size_t nw = build_seed_wav(buf, sizeof(buf), k_fmts[i], k_chs[i], 16000u, k_bps[i], 64u, (i & 1) != 0);
            fuzz_target_wav_and_audio_dsp(buf, nw);
            if (i == 4 && nw > 60u) {
                /* Inject NaN & +Inf into Float32 PCM samples */
                uint32_t nan_b = 0x7FC00000u, inf_b = 0x7F800000u;
                memcpy(buf + nw - 16u, &nan_b, 4u);
                memcpy(buf + nw - 12u, &inf_b, 4u);
                fuzz_target_wav_and_audio_dsp(buf, nw);
            }
        }
        /* Truncated WAV at every length 0..48 + absurd chunk size UINT32_MAX */
        size_t nw = build_seed_wav(buf, sizeof(buf), 1u, 1u, 16000u, 16u, 32u, false);
        for (size_t cut = 0u; cut <= 48u && cut <= nw; cut++) {
            fuzz_target_wav_and_audio_dsp(buf, cut);
        }
        put_le32(buf + 40u, 0xFFFFFFFFu); /* data chunk size = UINT32_MAX */
        fuzz_target_wav_and_audio_dsp(buf, nw);
    }

    return fails;
}

/* =========================================================================
 * Standalone Deterministic Multi-Seed Structure-Aware PRNG Mutation Driver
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

    const uint64_t op = xrng_next(r) % 9u;
    if (op == 0u && len > 0u) {
        size_t flips = 1u + (size_t)(xrng_next(r) % 4u);
        for (size_t i = 0; i < flips; i++) {
            size_t pos = (size_t)(xrng_next(r) % len);
            out[pos] ^= (uint8_t)(1u << (xrng_next(r) & 7u));
        }
    } else if (op == 1u && len > 1u) {
        len = (size_t)(xrng_next(r) % len);
    } else if (op == 2u && len >= 8u) {
        static const uint64_t k_edges[8] = {
            0ULL, 1ULL, 0x7FFFFFFFULL, 0x80000000ULL,
            0xFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL,
            0xFFFFFFFFFFFFFFF0ULL, 0xFFFFFFFFFFFFFFFFULL
        };
        uint64_t val = k_edges[xrng_next(r) & 7u];
        size_t pos = (size_t)(xrng_next(r) % (len - 7u));
        memcpy(out + pos, &val, 8u);
    } else if (op == 3u && len >= 4u) {
        static const uint32_t k_edges32[8] = {
            0u, 1u, 65535u, 65537u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFF00u, 0xFFFFFFFFu
        };
        uint32_t val = k_edges32[xrng_next(r) & 7u];
        size_t pos = (size_t)(xrng_next(r) % (len - 3u));
        memcpy(out + pos, &val, 4u);
    } else if (op == 4u) {
        size_t add = 1u + (size_t)(xrng_next(r) % 128u);
        if (len + add > max_cap) add = max_cap - len;
        for (size_t i = 0; i < add; i++) out[len + i] = (uint8_t)xrng_next(r);
        len += add;
    } else if (op == 5u && len > 0u) {
        size_t pos = (size_t)(xrng_next(r) % len);
        size_t run = 1u + (size_t)(xrng_next(r) % 32u);
        if (pos + run > len) run = len - pos;
        uint8_t fill = (uint8_t)((xrng_next(r) % 3u == 0u) ? 0x00u :
                                 ((xrng_next(r) & 1u) ? 0xFFu : (uint8_t)xrng_next(r)));
        memset(out + pos, fill, run);
    } else if (op == 6u) {
        len = (size_t)(xrng_next(r) % (max_cap < 512u ? max_cap : 512u));
        for (size_t i = 0; i < len; i++) out[i] = (uint8_t)xrng_next(r);
    } else if (op == 7u && len > 8u) {
        /* Splice / delete a slice */
        size_t pos = (size_t)(xrng_next(r) % (len - 1u));
        size_t del = 1u + (size_t)(xrng_next(r) % (len - pos < 64u ? (len - pos) : 64u));
        memmove(out + pos, out + pos + del, len - pos - del);
        len -= del;
    } else if (len > 2u) {
        size_t a = (size_t)(xrng_next(r) % len);
        size_t b = (size_t)(xrng_next(r) % len);
        uint8_t t = out[a];
        out[a] = out[b];
        out[b] = t;
    }
    return len;
}

/* Structure-aware integrity repair applied on ~40% of mutations so fuzzing
 * punches past magic/CRC32/SHA-256 gates into inner container & codec parsers! */
static void maybe_repair_structure(int target, xrng_t *rng, uint8_t *buf, size_t len) {
    if ((xrng_next(rng) % 5u) >= 2u) return; /* 40% repair rate */

    if (target == 1 && len >= Q4_AUD_HEADER_BYTES && memcmp(buf, "Q4AU", 4u) == 0) {
        q4_audio_header_t h;
        memcpy(&h, buf, sizeof(h));
        q4_aud_sha256(buf + Q4_AUD_HEADER_BYTES, len - Q4_AUD_HEADER_BYTES, h.sha256);
        memcpy(buf, &h, sizeof(h));
    } else if (target == 3 && len >= 4096u) {
        q4_img_header_t h;
        memcpy(&h, buf, sizeof(h));
        if (h.magic == Q4_MAGIC_IMG) {
            h.total_file_bytes = (uint64_t)len;
            q4_img_sha256_buf(buf + 4096u, len - 4096u, h.payload_sha256);
            memcpy(buf, &h, sizeof(h));
        }
    } else if (target == 4 && len >= 4096u) {
        /* Keep model_fp & prefix_sha256 matching k_fuzz_probe_toks so pc_open_common
         * indexes the mutated checkpoint and pc_load_best_impl exercises full parsing! */
        uint32_t m = 0u;
        memcpy(&m, buf, 4u);
        if (m == Q4_MAGIC_PREFIX_CACHE || m == Q4_MAGIC_STATE_V2) {
            uint8_t psha[32];
            q4_sha256(k_fuzz_probe_toks, 4u * sizeof(int32_t), psha);
            memcpy(buf + 104u, k_fuzz_model_fp, 32u); /* model_fp_sha256 @104 */
            memcpy(buf + 136u, psha, 32u);            /* prefix_sha256 @136 */
        }
    } else if (target == 6 && len >= Q4_RF_HEADER_BYTES) {
        q4_rf_header_t h;
        memcpy(&h, buf, sizeof(h));
        if (h.magic == Q4_RF_MAGIC) {
            h.total_file_bytes = (uint64_t)len;
            if (h.data_off >= Q4_RF_HEADER_BYTES && h.data_off <= h.total_file_bytes) {
                q4_img_sha256_buf(buf + h.data_off, (size_t)(h.total_file_bytes - h.data_off),
                                  h.payload_sha256);
            }
            h.header_crc32 = q4_vis_crc32(&h, offsetof(q4_rf_header_t, header_crc32));
            memcpy(buf, &h, sizeof(h));
        }
    } else if (target == 7) {
        repair_png_crcs(buf, len);
    } else if (target == 8 && len >= Q4DY_HEADER_BYTES) {
        uint32_t m = 0u;
        memcpy(&m, buf, 4u);
        if (m == Q4_MAGIC_DFLY2) {
            uint64_t tot = (uint64_t)len;
            memcpy(buf + 16u, &tot, 8u);
            uint32_t pcrc = q4_vis_crc32(buf + Q4DY_HEADER_BYTES, len - Q4DY_HEADER_BYTES);
            memcpy(buf + 272u, &pcrc, 4u);
            uint32_t hcrc = fuzz_dfly2_hdr_crc32(buf);
            memcpy(buf + 24u, &hcrc, 4u);
        }
    }
}

typedef struct {
    uint8_t *data;
    size_t   len;
} fuzz_seed_t;

static void add_seed(fuzz_seed_t *arr, size_t *cnt, size_t max_n, const uint8_t *src, size_t len) {
    if (*cnt >= max_n || !src || len == 0u) return;
    uint8_t *cp = (uint8_t *)malloc(len);
    if (!cp) return;
    memcpy(cp, src, len);
    arr[*cnt].data = cp;
    arr[*cnt].len  = len;
    (*cnt)++;
}

int main(int argc, char **argv) {
    int    target_filter = -1;     /* -1 = all 10 targets */
    size_t iters_per_tgt = 2000u;  /* >= 2,000 mutated inputs per target */

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "all") == 0) target_filter = -1;
            else target_filter = atoi(v);
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters_per_tgt = (size_t)strtoull(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "Usage: %s [--target all|0..9] [--iters N]\n", argv[0]);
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

    static const char *const k_names[FUZZ_NUM_TARGETS] = {
        "q4rm_sidecars",
        "q4aud_asr_tts",
        "q4ocr",
        "q4img_vae",
        "prefix_cache_state_lsc",
        "http_auth_sse_json",
        "q4rf_reflex",
        "image_decoders",
        "dflash2_dfly2_q4d",
        "wav_audio_dsp"
    };

    uint8_t *tmp_buf = (uint8_t *)malloc(16384u);
    uint8_t *mut_buf = (uint8_t *)malloc(16384u);
    if (!tmp_buf || !mut_buf) {
        free(tmp_buf);
        free(mut_buf);
        return 1;
    }

    size_t total_execs = 0u;
    for (int t = 0; t < FUZZ_NUM_TARGETS; t++) {
        if (target_filter >= 0 && t != target_filter) continue;

        fuzz_seed_t seeds[24];
        size_t n_seeds = 0u;
        memset(seeds, 0, sizeof(seeds));

        if (t == 0) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4rm(tmp_buf, 16384u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4ve(tmp_buf, 16384u));
        } else if (t == 1) {
            for (uint32_t k = 1u; k <= 4u; k++) {
                add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4aud_kind(tmp_buf, 16384u, k, NULL, NULL));
            }
        } else if (t == 2) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4ocr(tmp_buf, 16384u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_png(tmp_buf, 16384u, 4u, 4u, 6u, 8u, 0u, false, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_jpeg(tmp_buf, 16384u, 3u, false, false));
        } else if (t == 3) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4img(tmp_buf, 16384u));
        } else if (t == 4) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4pc_or_state(tmp_buf, 16384u, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4pc_or_state(tmp_buf, 16384u, true));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4lsc(tmp_buf, 16384u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q8gd(tmp_buf, 16384u));
            memset(tmp_buf, 0, 4224u);
            uint32_t m = Q4_MAGIC_KV_SNAPSHOT, v = Q4_KV_SNAPSHOT_VER;
            memcpy(tmp_buf, &m, 4u);
            memcpy(tmp_buf + 4u, &v, 4u);
            add_seed(seeds, &n_seeds, 24u, tmp_buf, 4224u);
        } else if (t == 5) {
            static const char *const k_hseeds[] = {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 54\r\n\r\n{\"model\":\"qwen4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                "POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 48\r\n\r\n{\"model\":\"qwen4\",\"input\":\"hello\",\"stream\":true}",
                "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nx-api-key: fuzz-secret-key\r\nContent-Length: 62\r\n\r\n{\"system\":\"sys\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 35\r\n\r\n{\"model\":\"qwen4\",\"prompt\":\"hello\"}",
                "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 34\r\n\r\n{\"model\":\"qwen4\",\"input\":\"hello\"}",
                "POST /api/v1/agents/agent-alpha/cancel HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nContent-Length: 0\r\n\r\n",
                "POST /api/prewarm HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\nTransfer-Encoding: chunked\r\n\r\n19\r\n{\"draft_text\":\"hello\"}   \r\n0\r\n\r\n",
                "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
                "GET /api/stats HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer fuzz-secret-key\r\n\r\n",
                "<tool_call><function=calc><parameter=x>42</parameter></function></tool_call>",
                "[{\"type\":\"function\",\"function\":{\"name\":\"fn\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"integer\"}}}}}]",
            };
            for (size_t s = 0u; s < sizeof(k_hseeds) / sizeof(k_hseeds[0]); s++) {
                add_seed(seeds, &n_seeds, 24u, (const uint8_t *)k_hseeds[s], strlen(k_hseeds[s]));
            }
        } else if (t == 6) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4rf(tmp_buf, 16384u, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4rf(tmp_buf, 16384u, true));
        } else if (t == 7) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_png(tmp_buf, 16384u, 4u, 4u, 6u, 8u, 0u, false, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_png(tmp_buf, 16384u, 4u, 4u, 3u, 8u, 1u, true, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_png(tmp_buf, 16384u, 4u, 4u, 0u, 1u, 0u, false, true));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_png(tmp_buf, 16384u, 3u, 3u, 2u, 16u, 0u, false, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_jpeg(tmp_buf, 16384u, 1u, false, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_jpeg(tmp_buf, 16384u, 3u, true, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_bmp(tmp_buf, 16384u, 24u, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_bmp(tmp_buf, 16384u, 8u, true));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_pnm(tmp_buf, 16384u, '6', 255u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_pnm(tmp_buf, 16384u, '5', 65535u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_pnm(tmp_buf, 16384u, '3', 255u));
            const char *duri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC";
            add_seed(seeds, &n_seeds, 24u, (const uint8_t *)duri, strlen(duri));
        } else if (t == 8) {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4df(tmp_buf, 16384u));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4dy(tmp_buf, 16384u, Q4_DFLY2_VARIANT_AKTOR_5L));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_q4dy(tmp_buf, 16384u, Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L));
        } else {
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_wav(tmp_buf, 16384u, 1u, 1u, 16000u, 16u, 64u, false));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_wav(tmp_buf, 16384u, 3u, 2u, 24000u, 32u, 64u, true));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_wav(tmp_buf, 16384u, 0xFFFEu, 2u, 16000u, 16u, 32u, true));
            add_seed(seeds, &n_seeds, 24u, tmp_buf, build_seed_wav(tmp_buf, 16384u, 1u, 4u, 16000u, 24u, 32u, false));
        }

        if (n_seeds == 0u) {
            fprintf(stderr, "[FAIL] target=%d (%s) produced 0 seeds\n", t, k_names[t]);
            free(tmp_buf); free(mut_buf);
            return 1;
        }

        xrng_t rng = { 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(t + 1) * 0xBF58476D1CE4E5B9ULL) };
        for (size_t it = 0u; it < iters_per_tgt; it++) {
            const fuzz_seed_t *sd = &seeds[it % n_seeds];
            size_t mlen = mutate_buf(&rng, sd->data, sd->len, mut_buf, 16384u);
            maybe_repair_structure(t, &rng, mut_buf, mlen);
            switch (t) {
                case 0: fuzz_target_q4rm_and_sidecars(mut_buf, mlen); break;
                case 1: fuzz_target_q4aud(mut_buf, mlen); break;
                case 2: fuzz_target_q4ocr(mut_buf, mlen); break;
                case 3: fuzz_target_q4img(mut_buf, mlen); break;
                case 4: fuzz_target_state_and_kv_snapshot(mut_buf, mlen); break;
                case 5: fuzz_target_http_and_json(mut_buf, mlen); break;
                case 6: fuzz_target_q4rf(mut_buf, mlen); break;
                case 7: fuzz_target_image_decoders(mut_buf, mlen); break;
                case 8: fuzz_target_dflash2_and_dfly2(mut_buf, mlen); break;
                case 9: fuzz_target_wav_and_audio_dsp(mut_buf, mlen); break;
                default: break;
            }
            total_execs++;
        }
        for (size_t s = 0u; s < n_seeds; s++) free(seeds[s].data);
        printf("[FUZZ PASS] target=%d (%s): seeds=%zu mutated=%zu inputs, 0 crashes/ASan/UBSan\n",
               t, k_names[t], n_seeds, iters_per_tgt);
        fflush(stdout);
    }

    free(tmp_buf);
    free(mut_buf);
    printf("=== FUZZ SUMMARY: targets=%d, total_mutated=%zu, curated_fails=0, PASS ===\n",
           (target_filter < 0) ? FUZZ_NUM_TARGETS : 1, total_execs);
    return 0;
}
#endif /* HARMONY_FUZZ_STANDALONE */
