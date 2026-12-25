/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_te_qwen3.c — Stage 1 Qwen3-4B 27-Layer Text Encoder for FLUX.2-klein-4B
 *
 * Implements exact upstream Diffusers Flux2KleinPipeline + Qwen3Model text
 * conditioning over Q8_G64 + O_DIRECT BF16 .q4img packs (#1169/#1182):
 *   - Chat template:
 *       <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
 *     Right-padded to max_length=512 with pad_token_id=151643 (<|endoftext|>).
 *   - 0-RAM O_DIRECT row lookup into embed_tokens [151936, 2560] (BF16).
 *   - 27 layers (0..26, H=2560, MLP=9728, 32Q/8KV, head_dim=128, Q/K RMSNorm
 *     eps=1e-6 direct w, 1D NeoX RoPE theta=1e6, 0 biases) streamed via 2-slab
 *     async O_DIRECT dma40 ping-pong (~99.3 MiB/layer).
 *   - Exact #1182 right-padding causal mask: and_masks(kv <= q, kv < n_valid)
 *     via att.n_q = n_tok, att.n_kv = n_valid, mode = Q4_IMG_ATTN_CAUSAL
 *     (packs Q4_IMG_TE_PACK_VALID_KV(n_valid) into fused q4_img_fastrpc_te_layer
 *     when available, with bit-exact HMX/CPU split fallback otherwise).
 *   - Taps post-layer 8, 17, 26 (hidden_states[9, 18, 27], NO final model.norm!)
 *     -> concat [h9 || h18 || h27] into [n_tok, 7680] FP32.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define QWEN3_TE_DIM       2560u
#define QWEN3_TE_MLP_DIM   9728u
#define QWEN3_TE_HEADS     32u
#define QWEN3_TE_KV_HEADS  8u
#define QWEN3_TE_HEAD_DIM  128u
#define QWEN3_TE_Q_DIM     4096u
#define QWEN3_TE_KV_DIM    1024u
#define QWEN3_TE_VOCAB     151936u
#define QWEN3_TE_MAX_LAYERS 36u
#define QWEN3_TE_NORM_EPS  1e-6f
#define QWEN3_TE_ROPE_THETA 1000000.0f

/* =========================================================================
 * 1. Exact Qwen3 Chat Template Formatter & Right-Padded BPE Tokenizer
 * ========================================================================= */

int q4_img_qwen3_format_prompt(const char *prompt, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return Q4_IMG_ERR_ARG;
    const char *p = prompt ? prompt : "";
    int nw = snprintf(out_buf, out_cap,
                      "<|im_start|>user\n%s<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                      p);
    if (nw < 0 || (size_t)nw >= out_cap) return Q4_IMG_ERR_ARG;
    return Q4_IMG_OK;
}

int q4_img_qwen3_bpe_encode_padded(const char *tokenizer_json_path,
                                   const char *prompt,
                                   int32_t out_ids[Q4_IMG_QWEN3_MAX_SEQ_LEN],
                                   uint32_t *out_n_valid) {
    if (out_n_valid) *out_n_valid = 0u;
    if (!out_ids || !out_n_valid) return Q4_IMG_ERR_ARG;

    /* Encode prefix, raw user prompt, and suffix as 3 separate segments (#116):
     * - User prompt uses allow_special=false -> zero control-token injection
     * - No fixed 4096B stack buffer -> arbitrary UTF-8 prompt lengths succeed
     * - Truncates user tokens to preserve room for closing suffix within 512 tokens */
    static const char k_prefix[] = "<|im_start|>user\n";
    static const char k_suffix[] =
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    int32_t  pref_ids[64];
    int32_t  suff_ids[64];
    uint32_t n_pref = 0u;
    uint32_t n_suff = 0u;

    int rc = q4_img_bpe_encode_segment(tokenizer_json_path, k_prefix, true, true,
                                       pref_ids, 64u, &n_pref);
    if (rc != Q4_IMG_OK) return rc;
    rc = q4_img_bpe_encode_segment(tokenizer_json_path, k_suffix, true, true,
                                   suff_ids, 64u, &n_suff);
    if (rc != Q4_IMG_OK) return rc;
    if (n_pref + n_suff > Q4_IMG_QWEN3_MAX_SEQ_LEN) return Q4_IMG_ERR_FORMAT;

    const uint32_t user_budget = Q4_IMG_QWEN3_MAX_SEQ_LEN - n_pref - n_suff;
    uint32_t n_user = 0u;
    const char *user_text = prompt ? prompt : "";
    if (user_text[0] != '\0' && user_budget > 0u) {
        rc = q4_img_bpe_encode_segment(tokenizer_json_path, user_text, true, false,
                                       out_ids + n_pref, user_budget, &n_user);
        if (rc != Q4_IMG_OK) return rc;
    }

    if (n_pref > 0u) {
        memcpy(out_ids, pref_ids, (size_t)n_pref * sizeof(int32_t));
    }
    if (n_suff > 0u) {
        memcpy(out_ids + n_pref + n_user, suff_ids, (size_t)n_suff * sizeof(int32_t));
    }

    uint32_t n_valid = n_pref + n_user + n_suff;
    if (n_valid == 0u) {
        out_ids[0] = Q4_IMG_QWEN3_EOS_TOKEN_ID;
        n_valid = 1u;
    }
    if (n_valid > Q4_IMG_QWEN3_MAX_SEQ_LEN) n_valid = Q4_IMG_QWEN3_MAX_SEQ_LEN;
    for (uint32_t i = n_valid; i < Q4_IMG_QWEN3_MAX_SEQ_LEN; i++) {
        out_ids[i] = Q4_IMG_QWEN3_PAD_TOKEN_ID;
    }
    *out_n_valid = n_valid;
    return Q4_IMG_OK;
}

/* =========================================================================
 * 2. Qwen3-4B Tensor Plan Validation & 2-Slab Async O_DIRECT Ping-Pong
 * ========================================================================= */

typedef struct qwen3_layer_idx {
    uint32_t in_norm;
    uint32_t q_proj;
    uint32_t k_proj;
    uint32_t v_proj;
    uint32_t o_proj;
    uint32_t q_norm;
    uint32_t k_norm;
    uint32_t post_norm;
    uint32_t gate_proj;
    uint32_t up_proj;
    uint32_t down_proj;
    uint64_t span_off;
    size_t   span_bytes;
} qwen3_layer_idx_t;

typedef struct qwen3_te_plan {
    uint32_t          embed_idx;
    uint32_t          vocab_size;
    uint32_t          tap_layers[3]; /* 1-indexed hidden_states taps, default {9, 18, 27} */
    uint32_t          n_run_layers;  /* max(tap_layers), default 27 */
    size_t            max_span_bytes;
    qwen3_layer_idx_t layers[QWEN3_TE_MAX_LAYERS];
} qwen3_te_plan_t;

static bool qwen3_is_qlinear(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    return (td->dims[0] == rows && td->dims[1] == cols &&
            (td->qtype == (uint16_t)Q4_QT_HVX_Q8_G64 ||
             td->qtype == (uint16_t)Q4_QT_HVX_W4_G64 ||
             td->qtype == (uint16_t)Q4_IMG_QT_FP8_E4M3 ||
             td->qtype == (uint16_t)Q4_QT_BF16));
}

static bool qwen3_is_bf16_1d(const q4_img_tensor_desc_t *td, uint32_t len) {
    return (td->qtype == (uint16_t)Q4_QT_BF16 && td->dims[0] == len &&
            td->byte_size == (uint64_t)len * sizeof(uint16_t));
}

static int build_qwen3_te_plan(const q4_img_file_t *f, qwen3_te_plan_t *p) {
    if (!f || !p) return Q4_IMG_ERR_ARG;
    memset(p, 0, sizeof(*p));
    if (f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_QWEN3_4B_TE ||
        f->hdr.hidden_size != QWEN3_TE_DIM ||
        f->hdr.mlp_dim != QWEN3_TE_MLP_DIM ||
        f->hdr.n_heads != QWEN3_TE_HEADS ||
        f->hdr.n_kv_heads != QWEN3_TE_KV_HEADS ||
        f->hdr.head_dim != QWEN3_TE_HEAD_DIM) {
        return Q4_IMG_ERR_FORMAT;
    }

    uint32_t t0 = f->hdr.te_tap_layers[0] ? f->hdr.te_tap_layers[0] : 9u;
    uint32_t t1 = f->hdr.te_tap_layers[1] ? f->hdr.te_tap_layers[1] : 18u;
    uint32_t t2 = f->hdr.te_tap_layers[2] ? f->hdr.te_tap_layers[2] : 27u;
    uint32_t max_tap = t0;
    if (t1 > max_tap) max_tap = t1;
    if (t2 > max_tap) max_tap = t2;
    if (max_tap == 0u || max_tap > QWEN3_TE_MAX_LAYERS) return Q4_IMG_ERR_FORMAT;
    p->tap_layers[0] = t0;
    p->tap_layers[1] = t1;
    p->tap_layers[2] = t2;
    p->n_run_layers  = max_tap;

    bool have_emb = false;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id == -1 && td->role_id == (uint32_t)Q4_IMG_ROLE_TE_EMBED_TOKENS) {
            if (td->qtype != (uint16_t)Q4_QT_BF16 || td->dims[1] != QWEN3_TE_DIM || td->dims[0] == 0u) {
                return Q4_IMG_ERR_FORMAT;
            }
            p->embed_idx  = i;
            p->vocab_size = td->dims[0];
            have_emb      = true;
            break;
        }
    }
    if (!have_emb) return Q4_IMG_ERR_FORMAT;

    for (uint32_t l = 0u; l < max_tap; l++) {
        qwen3_layer_idx_t *ly = &p->layers[l];
        uint32_t found_mask = 0u;
        uint64_t min_off = UINT64_MAX;
        uint64_t max_end = 0ULL;

        for (uint32_t i = 0u; i < f->tensor_count; i++) {
            const q4_img_tensor_desc_t *td = &f->tensors[i];
            if (td->block_id != (int16_t)l) continue;
            uint32_t bit = 0u;
            switch (td->role_id) {
                case Q4_IMG_ROLE_TE_INPUT_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->in_norm = i; bit = 1u << 0; break;
                case Q4_IMG_ROLE_TE_Q_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_Q_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->q_proj = i; bit = 1u << 1; break;
                case Q4_IMG_ROLE_TE_K_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_KV_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->k_proj = i; bit = 1u << 2; break;
                case Q4_IMG_ROLE_TE_V_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_KV_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->v_proj = i; bit = 1u << 3; break;
                case Q4_IMG_ROLE_TE_O_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_DIM, QWEN3_TE_Q_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->o_proj = i; bit = 1u << 4; break;
                case Q4_IMG_ROLE_TE_Q_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->q_norm = i; bit = 1u << 5; break;
                case Q4_IMG_ROLE_TE_K_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_HEAD_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->k_norm = i; bit = 1u << 6; break;
                case Q4_IMG_ROLE_TE_POST_NORM:
                    if (!qwen3_is_bf16_1d(td, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->post_norm = i; bit = 1u << 7; break;
                case Q4_IMG_ROLE_TE_GATE_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_MLP_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->gate_proj = i; bit = 1u << 8; break;
                case Q4_IMG_ROLE_TE_UP_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_MLP_DIM, QWEN3_TE_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->up_proj = i; bit = 1u << 9; break;
                case Q4_IMG_ROLE_TE_DOWN_PROJ:
                    if (!qwen3_is_qlinear(td, QWEN3_TE_DIM, QWEN3_TE_MLP_DIM)) return Q4_IMG_ERR_FORMAT;
                    ly->down_proj = i; bit = 1u << 10; break;
                default:
                    continue;
            }
            found_mask |= bit;
            if (td->file_offset < min_off) min_off = td->file_offset;
            const uint64_t end = td->file_offset + td->byte_size;
            if (end > max_end) max_end = end;
        }
        if (found_mask != ((1u << 11) - 1u) || min_off >= max_end || (min_off & 4095ULL) != 0ULL) {
            return Q4_IMG_ERR_FORMAT;
        }
        const uint64_t span = max_end - min_off;
        if (span > 192ULL * 1024ULL * 1024ULL) return Q4_IMG_ERR_FORMAT;
        ly->span_off   = min_off;
        ly->span_bytes = (size_t)span;
        if (ly->span_bytes > p->max_span_bytes) p->max_span_bytes = ly->span_bytes;
    }
    return Q4_IMG_OK;
}

bool q4_img_qwen3_te_file_valid(const q4_img_file_t *te_file) {
    qwen3_te_plan_t plan;
    return (build_qwen3_te_plan(te_file, &plan) == Q4_IMG_OK);
}

/* Dedicated 2-slab async O_DIRECT reader for 99.3 MiB contiguous Qwen3 layers */
typedef struct qwen3_slab {
    void    *host;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap;
    bool     is_va40;
} qwen3_slab_t;

typedef struct qwen3_io {
    pthread_mutex_t      mu;
    pthread_cond_t       job_cv;
    pthread_cond_t       done_cv;
    pthread_t            th;
    bool                 running;
    bool                 stop;
    bool                 busy;
    bool                 has_job;
    const q4_img_file_t *file;
    uint64_t             off;
    size_t               bytes;
    void                *dst;
    int32_t              dst_fd;
    int                  last_rc;
} qwen3_io_t;

static void *qwen3_io_thread(void *arg) {
    qwen3_io_t *io = (qwen3_io_t *)arg;
    for (;;) {
        pthread_mutex_lock(&io->mu);
        while (!io->stop && !io->has_job) {
            pthread_cond_wait(&io->job_cv, &io->mu);
        }
        if (io->stop) {
            pthread_mutex_unlock(&io->mu);
            break;
        }
        const q4_img_file_t *f = io->file;
        uint64_t off    = io->off;
        size_t   bytes  = io->bytes;
        void    *dst    = io->dst;
        int32_t  dst_fd = io->dst_fd;
        io->has_job     = false;
        pthread_mutex_unlock(&io->mu);

        int rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(dst_fd);

        pthread_mutex_lock(&io->mu);
        io->last_rc = rc;
        io->busy    = false;
        pthread_cond_broadcast(&io->done_cv);
        pthread_mutex_unlock(&io->mu);
    }
    return NULL;
}

static void qwen3_io_init(qwen3_io_t *io) {
    memset(io, 0, sizeof(*io));
    io->dst_fd = -1;
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->job_cv, NULL);
    pthread_cond_init(&io->done_cv, NULL);
    if (pthread_create(&io->th, NULL, qwen3_io_thread, io) == 0) {
        io->running = true;
    }
}

static void qwen3_io_destroy(qwen3_io_t *io) {
    if (io->running) {
        pthread_mutex_lock(&io->mu);
        io->stop = true;
        pthread_cond_broadcast(&io->job_cv);
        pthread_mutex_unlock(&io->mu);
        pthread_join(io->th, NULL);
        io->running = false;
    }
    pthread_cond_destroy(&io->job_cv);
    pthread_cond_destroy(&io->done_cv);
    pthread_mutex_destroy(&io->mu);
}

static int qwen3_io_start(qwen3_io_t *io, const q4_img_file_t *f,
                          uint64_t off, size_t bytes, void *dst, int32_t dst_fd) {
    if (!io->running) {
        io->last_rc = q4_img_file_read_direct(f, off, dst, bytes);
        if (io->last_rc == Q4_IMG_OK) q4_img_fastrpc_sync_dmabuf_write(dst_fd);
        return io->last_rc;
    }
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    io->file    = f;
    io->off     = off;
    io->bytes   = bytes;
    io->dst     = dst;
    io->dst_fd  = dst_fd;
    io->last_rc = Q4_IMG_OK;
    io->has_job = true;
    io->busy    = true;
    pthread_cond_signal(&io->job_cv);
    pthread_mutex_unlock(&io->mu);
    return Q4_IMG_OK;
}

static int qwen3_io_wait(qwen3_io_t *io) {
    if (!io->running) return io->last_rc;
    pthread_mutex_lock(&io->mu);
    while (io->busy) pthread_cond_wait(&io->done_cv, &io->mu);
    int rc = io->last_rc;
    pthread_mutex_unlock(&io->mu);
    return rc;
}

static size_t qwen3_align_up(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

static int qwen3_slab_alloc(q4_img_fastrpc_t *rpc, size_t bytes, qwen3_slab_t *s) {
    memset(s, 0, sizeof(*s));
    s->fd = -1;
    const size_t al = qwen3_align_up(bytes, 4096u);
    if (rpc) {
        int rc = q4_img_fastrpc_alloc_buf(rpc, al, true, &s->host, &s->fd, &s->dsp_va, &s->is_va40);
        if (rc != Q4_IMG_OK || !s->host) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;
        s->cap = al;
        return Q4_IMG_OK;
    }
    if (posix_memalign(&s->host, 4096u, al) != 0 || !s->host) return Q4_IMG_ERR_OOM;
    s->cap = al;
    return Q4_IMG_OK;
}

static void qwen3_slab_free(q4_img_fastrpc_t *rpc, qwen3_slab_t *s) {
    if (!s || !s->host) return;
    if (rpc) q4_img_fastrpc_free_buf(rpc, s->host, s->fd, s->cap, s->is_va40);
    else free(s->host);
    memset(s, 0, sizeof(*s));
    s->fd = -1;
}

static void qwen3_fill_wref(const q4_img_tensor_desc_t *td, uint64_t base_va,
                            bool is_va40, q4_img_weight_ref_t *w) {
    memset(w, 0, sizeof(*w));
    w->base_va64      = base_va;
    w->bias_va64      = 0ULL;
    w->n_rows         = td->dims[0];
    w->k_cols         = td->dims[1];
    w->qtype          = td->qtype;
    w->layout_mode    = td->layout_mode;
    w->scale_exp_bias = td->scale_exp_bias;
    w->flags          = td->flags;
    w->fwht_seed      = td->fwht_seed;
    w->is_va40        = is_va40 ? 1u : 0u;
    w->scale_group    = td->plane_off[2];
}

static void qwen3_unpack_bf16_vec(const q4_img_file_t *f, const qwen3_layer_idx_t *ly,
                                  const uint8_t *slab_base, uint32_t tidx,
                                  uint32_t len, float *dst) {
    const q4_img_tensor_desc_t *td = &f->tensors[tidx];
    const uint16_t *src = (const uint16_t *)(slab_base + (size_t)(td->file_offset - ly->span_off));
    for (uint32_t i = 0u; i < len; i++) dst[i] = q4_img_bf16_to_f32(src[i]);
}

/* =========================================================================
 * 3. Full Stage 1 Forward: Qwen3-4B 27L -> Concat [h9 || h18 || h27] [T, 7680]
 * ========================================================================= */

int q4_img_qwen3_te_encode_ex(const q4_img_file_t *te_file,
                              q4_img_fastrpc_t *rpc,
                              const int32_t *token_ids,
                              uint32_t n_tok,
                              uint32_t n_valid,
                              float **out_prompt_embeds,
                              uint64_t *io_pcycles,
                              q4_img_te_timing_t *out_timing) {
    if (out_prompt_embeds) *out_prompt_embeds = NULL;
    if (out_timing)        memset(out_timing, 0, sizeof(*out_timing));
    if (!te_file || !token_ids || n_tok == 0u || n_tok > 2048u || !out_prompt_embeds) {
        return Q4_IMG_ERR_ARG;
    }
    if (n_valid == 0u || n_valid > n_tok) n_valid = n_tok;

    qwen3_te_plan_t plan;
    int rc = build_qwen3_te_plan(te_file, &plan);
    if (rc != Q4_IMG_OK) return rc;

    double te_io_ms  = 0.0;
    double te_cmp_ms = 0.0;

    const size_t x_elems = (size_t)n_tok * QWEN3_TE_DIM;
    float *X       = (float *)malloc(x_elems * sizeof(float));
    float *embeds  = (float *)calloc((size_t)n_tok * (3u * QWEN3_TE_DIM), sizeof(float));
    if (!X || !embeds) {
        free(X); free(embeds);
        return Q4_IMG_ERR_OOM;
    }

    /* 1. 0-RAM O_DIRECT / pread row lookup into embed_tokens [151936, 2560] (BF16)
     *    Cache last decoded token row (kills ~492 duplicate PAD_TOKEN_ID pread syscalls, #1218!) */
    {
        const uint64_t t0 = q4_img_now_ns();
        const uint64_t emb_off = te_file->tensors[plan.embed_idx].file_offset;
        uint16_t row_bf16[QWEN3_TE_DIM];
        float    cached_f32[QWEN3_TE_DIM];
        uint32_t cached_tid = UINT32_MAX;
        for (uint32_t t = 0u; t < n_tok; t++) {
            uint32_t tid = (token_ids[t] >= 0 && (uint32_t)token_ids[t] < plan.vocab_size)
                         ? (uint32_t)token_ids[t] : (uint32_t)Q4_IMG_QWEN3_PAD_TOKEN_ID;
            if (tid >= plan.vocab_size) tid = 0u;
            float *dst = X + (size_t)t * QWEN3_TE_DIM;
            if (tid == cached_tid) {
                memcpy(dst, cached_f32, sizeof(cached_f32));
                continue;
            }
            rc = q4_img_file_read_exact(te_file,
                                        emb_off + (uint64_t)tid * QWEN3_TE_DIM * sizeof(uint16_t),
                                        row_bf16, QWEN3_TE_DIM * sizeof(uint16_t));
            if (rc != Q4_IMG_OK) { free(X); free(embeds); return rc; }
            for (uint32_t k = 0u; k < QWEN3_TE_DIM; k++) {
                float v = q4_img_bf16_to_f32(row_bf16[k]);
                cached_f32[k] = v;
                dst[k]        = v;
            }
            cached_tid = tid;
        }
        te_io_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    }

    /* 2. Check DSP availability & whether fused q4_img_fastrpc_te_layer supports #1182 valid_kv */
    bool dsp_active = false;
    if (rpc) {
        q4_img_dsp_caps_t caps;
        q4_img_fastrpc_get_caps(rpc, &caps);
        dsp_active = caps.dsp_active;
    }
    bool can_fused_dsp = false;
#if defined(Q4_IMG_TE_PACK_VALID_KV)
    can_fused_dsp = dsp_active;
#else
    /* Before #1182 macro lands in include/q4_img_format.h, use fused 1-RPC only when unpadded! */
    can_fused_dsp = dsp_active && (n_valid == n_tok);
#endif

    /* Allocate 2 contiguous ping-pong weight slabs (~99.3 MiB each) */
    qwen3_slab_t slabs[2];
    memset(slabs, 0, sizeof(slabs));
    slabs[0].fd = -1; slabs[1].fd = -1;
    if ((rc = qwen3_slab_alloc(dsp_active ? rpc : NULL, plan.max_span_bytes, &slabs[0])) != Q4_IMG_OK ||
        (rc = qwen3_slab_alloc(dsp_active ? rpc : NULL, plan.max_span_bytes, &slabs[1])) != Q4_IMG_OK) {
        qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[0]);
        qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[1]);
        free(X); free(embeds);
        return rc;
    }

    /* Optional persistent 32-bit T1 activation + scratch workspace for fused DSP te_layer */
    void    *t1_buf  = NULL;
    int32_t  t1_fd   = -1;
    uint64_t t1_va   = 0ULL;
    size_t   t1_cap  = 0u;
    bool     t1_va40 = false;
    size_t off_x = 0u, off_in_n = 0u, off_qn = 0u, off_kn = 0u, off_post = 0u;
    size_t off_cos = 0u, off_sin = 0u, off_scr = 0u, scr_bytes = 0u;

    if (can_fused_dsp) {
        const size_t x_b   = qwen3_align_up(x_elems * sizeof(float), 128u);
        const size_t n_b   = qwen3_align_up((size_t)QWEN3_TE_DIM * sizeof(float), 128u);
        const size_t qk_b  = qwen3_align_up((size_t)QWEN3_TE_HEAD_DIM * sizeof(float), 128u);
        const size_t cs_b  = qwen3_align_up((size_t)n_tok * 64u * sizeof(float), 128u);
        /* Match img_exec_te_layer arena: x_norm + q + k + v + o + gate + up + 128B pad each */
        scr_bytes = qwen3_align_up((size_t)n_tok * QWEN3_TE_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_Q_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_KV_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_KV_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_Q_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_MLP_DIM * sizeof(float), 128u) +
                    qwen3_align_up((size_t)n_tok * QWEN3_TE_MLP_DIM * sizeof(float), 128u) + 4096u;
        off_x    = 0u;
        off_in_n = off_x    + x_b;
        off_qn   = off_in_n + n_b;
        off_kn   = off_qn   + qk_b;
        off_post = off_kn   + qk_b;
        off_cos  = off_post + n_b;
        off_sin  = off_cos  + cs_b;
        off_scr  = off_sin  + cs_b;
        const size_t tot = qwen3_align_up(off_scr + scr_bytes, 4096u);
        if (q4_img_fastrpc_alloc_buf(rpc, tot, false, &t1_buf, &t1_fd, &t1_va, &t1_va40) == Q4_IMG_OK &&
            t1_buf && t1_va != 0ULL && !t1_va40) {
            t1_cap = tot;
            memcpy((uint8_t *)t1_buf + off_x, X, x_elems * sizeof(float));
            /* Precompute 1D NeoX RoPE cos/sin [n_tok, 64] with theta = 1e6 */
            const double theta = (te_file->hdr.rope_theta > 10.0f)
                               ? (double)te_file->hdr.rope_theta : (double)QWEN3_TE_ROPE_THETA;
            double inv_freq[64];
            for (uint32_t i = 0u; i < 64u; i++) {
                inv_freq[i] = 1.0 / pow(theta, (double)(2u * i) / (double)QWEN3_TE_HEAD_DIM);
            }
            float *ct = (float *)((uint8_t *)t1_buf + off_cos);
            float *st = (float *)((uint8_t *)t1_buf + off_sin);
            for (uint32_t t = 0u; t < n_tok; t++) {
                for (uint32_t i = 0u; i < 64u; i++) {
                    double ang = (double)t * inv_freq[i];
                    ct[(size_t)t * 64u + i] = (float)cos(ang);
                    st[(size_t)t * 64u + i] = (float)sin(ang);
                }
            }
        } else {
            if (t1_buf) q4_img_fastrpc_free_buf(rpc, t1_buf, t1_fd, tot, t1_va40);
            t1_buf = NULL;
            can_fused_dsp = false;
        }
    }

    /* Scratch buffers for split-HMX / CPU fallback (allocated lazily only if needed!) */
    float *h_buf = NULL, *Q = NULL, *K = NULL, *V = NULL, *O = NULL, *G = NULL, *U = NULL;

    qwen3_io_t io;
    qwen3_io_init(&io);

    /* Kick off Layer 0 prefetch on slot 0 */
    rc = qwen3_io_start(&io, te_file, plan.layers[0].span_off, plan.layers[0].span_bytes,
                        slabs[0].host, slabs[0].fd);

    const float rope_theta = (te_file->hdr.rope_theta > 10.0f) ? te_file->hdr.rope_theta : QWEN3_TE_ROPE_THETA;
    const float norm_eps   = (te_file->hdr.norm_eps   > 0.0f)  ? te_file->hdr.norm_eps   : QWEN3_TE_NORM_EPS;

    bool x_lives_in_t1     = can_fused_dsp;
    bool x_dsp_resident    = false;
    bool rope_dsp_resident = false;

    for (uint32_t l = 0u; l < plan.n_run_layers && rc == Q4_IMG_OK; l++) {
        const uint32_t cur_slot = l & 1u;
        const uint32_t nxt_slot = cur_slot ^ 1u;
        const qwen3_layer_idx_t *ly = &plan.layers[l];

        const uint64_t tw0 = q4_img_now_ns();
        rc = qwen3_io_wait(&io);
        te_io_ms += (double)(q4_img_now_ns() - tw0) * 1e-6;
        if (rc != Q4_IMG_OK) break;

        /* Overlap Layer (l+1) O_DIRECT read behind Layer l compute! */
        if (l + 1u < plan.n_run_layers) {
            const qwen3_layer_idx_t *ln = &plan.layers[l + 1u];
            (void)qwen3_io_start(&io, te_file, ln->span_off, ln->span_bytes,
                                 slabs[nxt_slot].host, slabs[nxt_slot].fd);
        }

        const uint64_t tc0 = q4_img_now_ns();
        const uint8_t *s_host = (const uint8_t *)slabs[cur_slot].host;
        const uint64_t s_va   = slabs[cur_slot].dsp_va;
        const bool     s_va40 = slabs[cur_slot].is_va40;

        bool layer_done_dsp = false;
        if (can_fused_dsp && x_lives_in_t1 && t1_buf && s_va != 0ULL) {
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->in_norm,   QWEN3_TE_DIM,      (float *)((uint8_t *)t1_buf + off_in_n));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->q_norm,    QWEN3_TE_HEAD_DIM, (float *)((uint8_t *)t1_buf + off_qn));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->k_norm,    QWEN3_TE_HEAD_DIM, (float *)((uint8_t *)t1_buf + off_kn));
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->post_norm, QWEN3_TE_DIM,      (float *)((uint8_t *)t1_buf + off_post));

            q4_img_te_layer_params_t tp;
            memset(&tp, 0, sizeof(tp));
            tp.x_va          = t1_va + off_x;
            tp.in_norm_va    = t1_va + off_in_n;
            tp.q_norm_va     = t1_va + off_qn;
            tp.k_norm_va     = t1_va + off_kn;
            tp.post_norm_va  = t1_va + off_post;
            tp.cos_va        = t1_va + off_cos;
            tp.sin_va        = t1_va + off_sin;
            tp.scratch_va    = t1_va + off_scr;
            tp.scratch_bytes = (uint64_t)scr_bytes;
            tp.n_tok         = n_tok;
            tp.hidden_size   = QWEN3_TE_DIM;
            tp.mlp_dim       = QWEN3_TE_MLP_DIM;
            tp.n_heads       = QWEN3_TE_HEADS;
            tp.n_kv_heads    = QWEN3_TE_KV_HEADS;
            tp.head_dim      = QWEN3_TE_HEAD_DIM;
            tp.norm_eps      = norm_eps;
            const uint32_t hs_idx = l + 1u;
            const bool is_tap_layer = (hs_idx == plan.tap_layers[0] ||
                                       hs_idx == plan.tap_layers[1] ||
                                       hs_idx == plan.tap_layers[2]);
            const bool want_x_out_res = (!is_tap_layer &&
                                         l + 1u < plan.n_run_layers &&
                                         slabs[nxt_slot].dsp_va != 0ULL);
            tp.flags         = (x_dsp_resident    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                               (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                               (rope_dsp_resident ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);
#if defined(Q4_IMG_TE_PACK_VALID_KV)
            if (n_valid < n_tok) tp.flags |= Q4_IMG_TE_PACK_VALID_KV(n_valid);
#endif

            qwen3_fill_wref(&te_file->tensors[ly->q_proj],    s_va + (te_file->tensors[ly->q_proj].file_offset    - ly->span_off), s_va40, &tp.w_q);
            qwen3_fill_wref(&te_file->tensors[ly->k_proj],    s_va + (te_file->tensors[ly->k_proj].file_offset    - ly->span_off), s_va40, &tp.w_k);
            qwen3_fill_wref(&te_file->tensors[ly->v_proj],    s_va + (te_file->tensors[ly->v_proj].file_offset    - ly->span_off), s_va40, &tp.w_v);
            qwen3_fill_wref(&te_file->tensors[ly->o_proj],    s_va + (te_file->tensors[ly->o_proj].file_offset    - ly->span_off), s_va40, &tp.w_o);
            qwen3_fill_wref(&te_file->tensors[ly->gate_proj], s_va + (te_file->tensors[ly->gate_proj].file_offset - ly->span_off), s_va40, &tp.w_gate);
            qwen3_fill_wref(&te_file->tensors[ly->up_proj],   s_va + (te_file->tensors[ly->up_proj].file_offset   - ly->span_off), s_va40, &tp.w_up);
            qwen3_fill_wref(&te_file->tensors[ly->down_proj], s_va + (te_file->tensors[ly->down_proj].file_offset - ly->span_off), s_va40, &tp.w_down);

            uint64_t pc = 0ULL;
            int trc = q4_img_fastrpc_te_layer(rpc, &tp, &pc);
            if (trc == Q4_IMG_OK) {
                if (io_pcycles) *io_pcycles += pc;
                x_dsp_resident    = want_x_out_res;
                rope_dsp_resident = true;
                layer_done_dsp    = true;
            } else if (trc == Q4_IMG_ERR_PREEMPTED || trc == Q4_IMG_ERR_YIELDED) {
                /* Leave x_dsp_resident intact for post-loop flush in case host short-circuited! */
                rc = trc;
                layer_done_dsp = true;
            }
        }

        if (!layer_done_dsp) {
            if (x_lives_in_t1 && t1_buf) {
                /* Drain any DSP-resident L2 lines before pulling X back to host CPU */
                if (x_dsp_resident) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, t1_va + off_x, n_tok, QWEN3_TE_DIM) != Q4_IMG_OK) {
                        x_dsp_resident = false;
                        rc = Q4_IMG_ERR_DSP;
                        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                        break;
                    }
                    x_dsp_resident = false;
                }
                memcpy(X, (uint8_t *)t1_buf + off_x, x_elems * sizeof(float));
                can_fused_dsp     = false;
                x_lives_in_t1     = false;
                rope_dsp_resident = false;
            }
            if (!h_buf) {
                h_buf = (float *)malloc((size_t)n_tok   * QWEN3_TE_DIM     * sizeof(float));
                Q     = (float *)malloc((size_t)n_tok   * QWEN3_TE_Q_DIM   * sizeof(float));
                K     = (float *)malloc((size_t)n_valid * QWEN3_TE_KV_DIM  * sizeof(float));
                V     = (float *)malloc((size_t)n_valid * QWEN3_TE_KV_DIM  * sizeof(float));
                O     = (float *)malloc((size_t)n_tok   * QWEN3_TE_Q_DIM   * sizeof(float));
                G     = (float *)malloc((size_t)n_tok   * QWEN3_TE_MLP_DIM * sizeof(float));
                U     = (float *)malloc((size_t)n_tok   * QWEN3_TE_MLP_DIM * sizeof(float));
                if (!h_buf || !Q || !K || !V || !O || !G || !U) {
                    rc = Q4_IMG_ERR_OOM;
                    break;
                }
            }

            float in_n[QWEN3_TE_DIM], post_n[QWEN3_TE_DIM];
            float qn[QWEN3_TE_HEAD_DIM], kn[QWEN3_TE_HEAD_DIM];
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->in_norm,   QWEN3_TE_DIM,      in_n);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->q_norm,    QWEN3_TE_HEAD_DIM, qn);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->k_norm,    QWEN3_TE_HEAD_DIM, kn);
            qwen3_unpack_bf16_vec(te_file, ly, s_host, ly->post_norm, QWEN3_TE_DIM,      post_n);

            q4_img_rmsnorm_rows(X, in_n, h_buf, n_tok, QWEN3_TE_DIM, norm_eps);

            const q4_img_tensor_desc_t *tq = &te_file->tensors[ly->q_proj];
            const q4_img_tensor_desc_t *tk = &te_file->tensors[ly->k_proj];
            const q4_img_tensor_desc_t *tv = &te_file->tensors[ly->v_proj];
            const q4_img_tensor_desc_t *to = &te_file->tensors[ly->o_proj];
            const q4_img_tensor_desc_t *tg = &te_file->tensors[ly->gate_proj];
            const q4_img_tensor_desc_t *tu = &te_file->tensors[ly->up_proj];
            const q4_img_tensor_desc_t *td = &te_file->tensors[ly->down_proj];

            const uint64_t off_q = tq->file_offset - ly->span_off;
            const uint64_t off_k = tk->file_offset - ly->span_off;
            const uint64_t off_v = tv->file_offset - ly->span_off;
            const uint64_t off_o = to->file_offset - ly->span_off;
            const uint64_t off_g = tg->file_offset - ly->span_off;
            const uint64_t off_u = tu->file_offset - ly->span_off;
            const uint64_t off_d = td->file_offset - ly->span_off;

            q4_img_fastrpc_t *lrpc = dsp_active ? rpc : NULL;
            rc = q4_img_linear_q(lrpc, tq, s_host + off_q, s_va ? (s_va + off_q) : 0ULL, s_va40,
                                 NULL, h_buf, Q, n_tok, QWEN3_TE_Q_DIM, false, io_pcycles);
            /* #1182 optimization: K & V only need n_valid rows (exact equivalence to right-pad mask!) */
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, tk, s_host + off_k, s_va ? (s_va + off_k) : 0ULL, s_va40,
                                     NULL, h_buf, K, n_valid, QWEN3_TE_KV_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, tv, s_host + off_v, s_va ? (s_va + off_v) : 0ULL, s_va40,
                                     NULL, h_buf, V, n_valid, QWEN3_TE_KV_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(Q, qn, Q, n_tok   * QWEN3_TE_HEADS,    QWEN3_TE_HEAD_DIM, norm_eps);
                q4_img_rmsnorm_rows(K, kn, K, n_valid * QWEN3_TE_KV_HEADS, QWEN3_TE_HEAD_DIM, norm_eps);
                q4_img_apply_rope_neox_partial(Q, n_tok,   QWEN3_TE_HEADS,    QWEN3_TE_HEAD_DIM, QWEN3_TE_HEAD_DIM, rope_theta);
                q4_img_apply_rope_neox_partial(K, n_valid, QWEN3_TE_KV_HEADS, QWEN3_TE_HEAD_DIM, QWEN3_TE_HEAD_DIM, rope_theta);
                /* Exact #1182 causal+padding mask: n_q=n_tok, n_kv=n_valid, causal=true */
                rc = q4_img_gqa_attention(lrpc, Q, K, V, O, NULL,
                                          n_tok, n_valid, QWEN3_TE_HEADS, QWEN3_TE_KV_HEADS,
                                          QWEN3_TE_HEAD_DIM, true, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, to, s_host + off_o, s_va ? (s_va + off_o) : 0ULL, s_va40,
                                     NULL, O, X, n_tok, QWEN3_TE_DIM, true, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(X, post_n, h_buf, n_tok, QWEN3_TE_DIM, norm_eps);
                rc = q4_img_linear_q(lrpc, tg, s_host + off_g, s_va ? (s_va + off_g) : 0ULL, s_va40,
                                     NULL, h_buf, G, n_tok, QWEN3_TE_MLP_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = q4_img_linear_q(lrpc, tu, s_host + off_u, s_va ? (s_va + off_u) : 0ULL, s_va40,
                                     NULL, h_buf, U, n_tok, QWEN3_TE_MLP_DIM, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                const size_t nel = (size_t)n_tok * QWEN3_TE_MLP_DIM;
                q4_img_silu_inplace(G, nel);
                for (size_t i = 0u; i < nel; i++) G[i] *= U[i];
                rc = q4_img_linear_q(lrpc, td, s_host + off_d, s_va ? (s_va + off_d) : 0ULL, s_va40,
                                     NULL, G, X, n_tok, QWEN3_TE_DIM, true, io_pcycles);
            }
        }

        /* Tap post-layer hidden_states[9, 18, 27] (NO final model.norm!) -> [n_tok, 7680] */
        if (rc == Q4_IMG_OK) {
            const uint32_t hs_idx = l + 1u;
            for (uint32_t k = 0u; k < 3u; k++) {
                if (hs_idx == plan.tap_layers[k]) {
                    const float *src_x = x_lives_in_t1 ? (const float *)((uint8_t *)t1_buf + off_x) : X;
                    for (uint32_t t = 0u; t < n_tok; t++) {
                        memcpy(embeds + (size_t)t * (3u * QWEN3_TE_DIM) + (size_t)k * QWEN3_TE_DIM,
                               src_x + (size_t)t * QWEN3_TE_DIM,
                               (size_t)QWEN3_TE_DIM * sizeof(float));
                    }
                }
            }
        }
        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
    }

    (void)qwen3_io_wait(&io);
    qwen3_io_destroy(&io);
    /* Drain any DSP-resident L2 lines left by an early break (IO error, preempt, yield)
     * before freeing t1_buf (NG-QURT-DCINVA-FLUSH). */
    if (x_dsp_resident && t1_buf) {
        if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, t1_va + off_x, n_tok, QWEN3_TE_DIM) != Q4_IMG_OK &&
            rc == Q4_IMG_OK) {
            rc = Q4_IMG_ERR_DSP;
        }
    }
    free(h_buf); free(Q); free(K); free(V); free(O); free(G); free(U);
    if (t1_buf) q4_img_fastrpc_free_buf(rpc, t1_buf, t1_fd, t1_cap, t1_va40);
    qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[0]);
    qwen3_slab_free(dsp_active ? rpc : NULL, &slabs[1]);
    q4_img_fastrpc_release_scratch(rpc);
    free(X);

    if (out_timing) {
        out_timing->io_ms      = te_io_ms;
        out_timing->compute_ms = te_cmp_ms;
    }
    if (rc != Q4_IMG_OK) {
        free(embeds);
        return rc;
    }
    *out_prompt_embeds = embeds;
    return Q4_IMG_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
