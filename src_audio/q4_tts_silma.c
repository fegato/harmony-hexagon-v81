/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_tts_silma.c — Offline Bilingual (AR+Tashkeel + EN) SILMA TTS v1 (F5-TTS DiT)
 *                  + Vocos 24 kHz ConvNeXt/ISTFTHead Neural Vocoder Runtime
 *                  + Unified q4_audio_engine_t API.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_tts_supertonic3.h"

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct q4_tts_cfg_s {
    uint32_t sample_rate;
    uint32_t n_mel_bins;
    uint32_t n_fft;
    uint32_t hop_length;
    /* SILMA F5-TTS DiT */
    uint32_t dit_layers;
    uint32_t dit_dim;
    uint32_t dit_heads;
    uint32_t dit_ff_mult;
    uint32_t text_dim;
    uint32_t text_conv_layers;
    uint32_t vocab_size;
    float    rope_theta;
    /* Vocos 24 kHz */
    uint32_t vocos_layers;
    uint32_t vocos_dim;
    uint32_t vocos_inter;
    uint32_t default_steps;
} q4_tts_cfg_t;

typedef struct q4_tts_vocab_s {
    char   **chars; /* UTF-8 char string per token ID */
    uint32_t count;
} q4_tts_vocab_t;

struct q4_tts_ctx_s {
    uint32_t            model_kind;
    q4_audio_file_t    *file;
    q4_tts_cfg_t        cfg;
    q4_tts_vocab_t      vocab;
    q4_tts_audar_ctx_t *audar; /* non-NULL when model_kind == Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC */
    q4_tts_st3_ctx_t   *st3;   /* non-NULL when model_kind == Q4_AUD_MODEL_SUPERTONIC3 */
    int                 n_threads;
    _Atomic bool        abort_requested;
    _Atomic uint32_t    st3_last_chunks;
    _Atomic bool        st3_last_aborted;
};

/* =========================================================================
 * 1. UTF-8 Character Vocab (Preserving Arabic Letters + Tashkeel Diacritics)
 * ========================================================================= */

static void tts_vocab_free(q4_tts_vocab_t *v) {
    if (!v) return;
    if (v->chars) {
        for (uint32_t i = 0u; i < v->count; i++) free(v->chars[i]);
        free(v->chars);
    }
    v->chars = NULL;
    v->count = 0u;
}

static size_t utf8_next_char(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        if (out_cp) *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            if (out_cp) *out_cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2u;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            if (out_cp) {
                *out_cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                          (((uint32_t)(b1 & 0x3Fu)) << 6)  |
                          (uint32_t)(b2 & 0x3Fu);
            }
            return 3u;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            if (out_cp) {
                *out_cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                          (((uint32_t)(b1 & 0x3Fu)) << 12) |
                          (((uint32_t)(b2 & 0x3Fu)) << 6)  |
                          (uint32_t)(b3 & 0x3Fu);
            }
            return 4u;
        }
    }
    if (out_cp) *out_cp = b0;
    return 1u;
}

static int tts_vocab_load(const uint8_t *buf, size_t len, uint32_t vocab_size, q4_tts_vocab_t *out) {
    memset(out, 0, sizeof(*out));
    if (vocab_size > 1048576u) return Q4_AUD_ERR_FORMAT;
    if (!buf || len == 0u || vocab_size == 0u) return Q4_AUD_OK;

    out->chars = (char **)calloc(vocab_size, sizeof(char *));
    if (!out->chars) return Q4_AUD_ERR_OOM;
    out->count = vocab_size;

    const char *p = (const char *)buf;
    const char *end = p + len;
    uint32_t id = 0u;
    while (p < end && id < vocab_size) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        size_t l = nl ? (size_t)(nl - p) : (size_t)(end - p);
        if (l > 0u && p[l - 1u] == '\r') l--;
        char *cp = (char *)malloc(l + 1u);
        if (!cp) { tts_vocab_free(out); return Q4_AUD_ERR_OOM; }
        if (l > 0u) memcpy(cp, p, l);
        cp[l] = '\0';
        out->chars[id++] = cp;
        if (!nl) break;
        p = nl + 1;
    }
    return Q4_AUD_OK;
}

static bool silma_is_space_cp(uint32_t cp) {
    return (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
            cp == 0x00A0u || cp == 0x202Fu || cp == 0x3000u ||
            (cp >= 0x2000u && cp <= 0x200Au));
}

static uint32_t tts_tokenize_utf8(const q4_tts_ctx_t *ctx,
                                  const char *utf8_text,
                                  uint32_t *out_ids,
                                  uint32_t max_ids) {
    if (!ctx || !utf8_text || !out_ids || max_ids == 0u) return 0u;
    const size_t len = strlen(utf8_text);
    uint32_t space_tok = 0u;
    bool has_space_tok = false;
    if (ctx->vocab.chars && ctx->vocab.count > 0u) {
        for (uint32_t i = 0u; i < ctx->vocab.count; i++) {
            if (ctx->vocab.chars[i] && strcmp(ctx->vocab.chars[i], " ") == 0) {
                space_tok = i;
                has_space_tok = true;
                break;
            }
        }
    }
    size_t pos = 0u;
    uint32_t n = 0u;
    while (pos < len && n < max_ids) {
        uint32_t cp = 0u;
        const size_t clen = utf8_next_char(utf8_text, len, pos, &cp);
        uint32_t tok = 0u;
        bool matched = false;
        if (ctx->vocab.chars && ctx->vocab.count > 0u) {
            for (uint32_t i = 0u; i < ctx->vocab.count; i++) {
                if (ctx->vocab.chars[i] &&
                    strlen(ctx->vocab.chars[i]) == clen &&
                    memcmp(ctx->vocab.chars[i], utf8_text + pos, clen) == 0) {
                    tok = i;
                    matched = true;
                    break;
                }
            }
        }
        if (matched) {
            out_ids[n++] = tok;
        } else if (silma_is_space_cp(cp)) {
            /* Map unknown whitespace cleanly to space/pad (never modulo-hash OOV symbols!) */
            out_ids[n++] = has_space_tok ? space_tok : 0u;
        }
        pos += clen;
    }
    return n;
}

/* =========================================================================
 * 2. Shared Conv1d / ConvNeXt-1D & Tensor Helper Primitives
 * ========================================================================= */

static int tts_load_vec(const q4_audio_file_t *f, const char *name, uint32_t dim, float **out_v) {
    *out_v = NULL;
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te) return Q4_AUD_ERR_NOTFOUND;
    float *v = (float *)malloc((size_t)dim * sizeof(float));
    if (!v) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_tensor_to_f32(f, te, v, dim);
    if (rc != Q4_AUD_OK) { free(v); return rc; }
    *out_v = v;
    return Q4_AUD_OK;
}

/* 1D Convolution on [T, C_in] -> [T, C_out] (supports full & depthwise groups=C_in) */
static int run_conv1d_tc(const q4_audio_file_t *f,
                         const q4_audio_tensor_entry_t *w_te,
                         const q4_audio_tensor_entry_t *b_te,
                         const float *x_tc, /* [T, C_in] */
                         float *y_tc,       /* [T, C_out] */
                         uint32_t T,
                         uint32_t C_in,
                         uint32_t C_out) {
    /* w_te shape: [C_out, C_in/groups, K] */
    if (!w_te || w_te->n_dims != 3u || w_te->dims[0] != C_out) return Q4_AUD_ERR_FORMAT;
    const uint32_t c_per_g = w_te->dims[1];
    const uint32_t K       = w_te->dims[2];
    const bool depthwise   = (c_per_g == 1u && C_out == C_in);
    if (!depthwise && c_per_g != C_in) return Q4_AUD_ERR_FORMAT;

    const size_t w_elems = (size_t)C_out * c_per_g * K;
    float *wf = (float *)malloc(w_elems * sizeof(float));
    float *bf = b_te ? (float *)malloc((size_t)C_out * sizeof(float)) : NULL;
    if (!wf || (b_te && !bf)) { free(wf); free(bf); return Q4_AUD_ERR_OOM; }
    int rc = q4_aud_tensor_to_f32(f, w_te, wf, w_elems);
    if (rc == Q4_AUD_OK && b_te) rc = q4_aud_tensor_to_f32(f, b_te, bf, C_out);
    if (rc != Q4_AUD_OK) { free(wf); free(bf); return rc; }

    const int32_t pad = (int32_t)(K / 2u);
    if (depthwise) {
        for (uint32_t t = 0u; t < T; t++) {
            float *yt = y_tc + (size_t)t * C_out;
            for (uint32_t c = 0u; c < C_out; c++) {
                double acc = bf ? (double)bf[c] : 0.0;
                const float *wc = wf + (size_t)c * K;
                for (uint32_t k = 0u; k < K; k++) {
                    int32_t it = (int32_t)t + (int32_t)k - pad;
                    if (it < 0 || it >= (int32_t)T) continue;
                    acc += (double)x_tc[(size_t)it * C_in + c] * (double)wc[k];
                }
                yt[c] = (float)acc;
            }
        }
    } else {
        for (uint32_t t = 0u; t < T; t++) {
            float *yt = y_tc + (size_t)t * C_out;
            for (uint32_t co = 0u; co < C_out; co++) {
                double acc = bf ? (double)bf[co] : 0.0;
                const float *wco = wf + (size_t)co * C_in * K;
                for (uint32_t k = 0u; k < K; k++) {
                    int32_t it = (int32_t)t + (int32_t)k - pad;
                    if (it < 0 || it >= (int32_t)T) continue;
                    const float *xt = x_tc + (size_t)it * C_in;
                    for (uint32_t ci = 0u; ci < C_in; ci++) {
                        acc += (double)xt[ci] * (double)wco[(size_t)ci * K + k];
                    }
                }
                yt[co] = (float)acc;
            }
        }
    }
    free(wf); free(bf);
    return Q4_AUD_OK;
}

/* ConvNeXt-1D block used by both F5-TTS TextEmbed (4L) and Vocos 24kHz (8L) */
static int run_convnext_1d_block(const q4_audio_file_t *f,
                                 const char *prefix,
                                 uint32_t layer_idx,
                                 float *x_tc, /* [T, dim] updated in-place */
                                 uint32_t T,
                                 uint32_t dim,
                                 uint32_t inter_dim,
                                 int n_threads) {
    char n_dw[64], n_db[64], n_nw[64], n_nb[64], n_p1w[64], n_p1b[64], n_p2w[64], n_p2b[64], n_gm[64];
    snprintf(n_dw,  sizeof(n_dw),  "%s.%u.dwconv.weight", prefix, layer_idx);
    snprintf(n_db,  sizeof(n_db),  "%s.%u.dwconv.bias",   prefix, layer_idx);
    snprintf(n_nw,  sizeof(n_nw),  "%s.%u.norm.weight",   prefix, layer_idx);
    snprintf(n_nb,  sizeof(n_nb),  "%s.%u.norm.bias",     prefix, layer_idx);
    snprintf(n_p1w, sizeof(n_p1w), "%s.%u.pw1.weight",    prefix, layer_idx);
    snprintf(n_p1b, sizeof(n_p1b), "%s.%u.pw1.bias",      prefix, layer_idx);
    snprintf(n_p2w, sizeof(n_p2w), "%s.%u.pw2.weight",    prefix, layer_idx);
    snprintf(n_p2b, sizeof(n_p2b), "%s.%u.pw2.bias",      prefix, layer_idx);
    snprintf(n_gm,  sizeof(n_gm),  "%s.%u.gamma",         prefix, layer_idx);

    const q4_audio_tensor_entry_t *dw  = q4_aud_find_tensor(f, n_dw);
    const q4_audio_tensor_entry_t *p1w = q4_aud_find_tensor(f, n_p1w);
    const q4_audio_tensor_entry_t *p2w = q4_aud_find_tensor(f, n_p2w);
    if (!dw || !p1w || !p2w) return Q4_AUD_ERR_NOTFOUND;

    const uint32_t mid = p1w->dims[0];
    (void)inter_dim;
    float *h1 = (float *)malloc((size_t)T * dim * sizeof(float));
    float *h2 = (float *)malloc((size_t)T * dim * sizeof(float));
    float *hm = (float *)malloc((size_t)T * mid * sizeof(float));
    if (!h1 || !h2 || !hm) { free(h1); free(h2); free(hm); return Q4_AUD_ERR_OOM; }

    int rc = run_conv1d_tc(f, dw, q4_aud_find_tensor(f, n_db), x_tc, h1, T, dim, dim);
    if (rc == Q4_AUD_OK) {
        float *nw = NULL, *nb = NULL;
        (void)tts_load_vec(f, n_nw, dim, &nw);
        (void)tts_load_vec(f, n_nb, dim, &nb);
        q4_aud_layernorm(h1, nw, nb, h2, T, dim, 1e-6f);
        free(nw); free(nb);
        rc = q4_aud_linear_tensor(f, p1w, q4_aud_find_tensor(f, n_p1b), h2, hm, T, n_threads);
    }
    if (rc == Q4_AUD_OK) {
        q4_aud_gelu_inplace(hm, (size_t)T * mid);
        rc = q4_aud_linear_tensor(f, p2w, q4_aud_find_tensor(f, n_p2b), hm, h1, T, n_threads);
    }
    if (rc == Q4_AUD_OK) {
        float *gm = NULL;
        (void)tts_load_vec(f, n_gm, dim, &gm);
        for (uint32_t t = 0u; t < T; t++) {
            float *xt = x_tc + (size_t)t * dim;
            const float *dt = h1 + (size_t)t * dim;
            for (uint32_t d = 0u; d < dim; d++) {
                xt[d] += gm ? (dt[d] * gm[d]) : dt[d];
            }
        }
        free(gm);
    }
    free(h1); free(h2); free(hm);
    return rc;
}

/* =========================================================================
 * 3. F5-TTS DiT Forward Step v(x_t, t, text_emb) -> [T, n_mel]
 * ========================================================================= */

static void sinusoidal_time_emb(float t_val, float *out, uint32_t dim) {
    const uint32_t half = dim / 2u;
    const double log_max = (half > 1u) ? (log(10000.0) / (double)(half - 1u)) : 0.0;
    for (uint32_t j = 0u; j < half; j++) {
        const double ang = (double)t_val * 1000.0 * exp(-log_max * (double)j);
        out[j]        = (float)sin(ang);
        out[j + half] = (float)cos(ang);
    }
    if ((dim & 1u) != 0u) out[dim - 1u] = 0.0f;
}

static void adaln_modulate(const float *x, const float *shift, const float *scale,
                           float *y, uint32_t T, uint32_t D) {
    q4_aud_layernorm(x, NULL, NULL, y, T, D, 1e-6f);
    for (uint32_t t = 0u; t < T; t++) {
        float *yt = y + (size_t)t * D;
        for (uint32_t d = 0u; d < D; d++) {
            yt[d] = yt[d] * (1.0f + scale[d]) + shift[d];
        }
    }
}

static int run_f5_dit_velocity(const q4_tts_ctx_t *ctx,
                               const float *x_mel,    /* [T, n_mel] */
                               const float *text_emb, /* [T, text_dim] */
                               uint32_t T,
                               float t_scalar,
                               float *out_vel) {      /* [T, n_mel] */
    const q4_audio_file_t *f = ctx->file;
    const q4_tts_cfg_t *c = &ctx->cfg;
    const uint32_t M  = c->n_mel_bins;
    const uint32_t TD = c->text_dim;
    const uint32_t D  = c->dit_dim;
    const uint32_t nh = (c->dit_heads > 0u && (D % c->dit_heads) == 0u) ? c->dit_heads : 1u;
    const uint32_t hd = D / nh;
    const uint32_t ff = D * (c->dit_ff_mult > 0u ? c->dit_ff_mult : 2u);

    /* 1. Concatenate [x_mel (M), zeros_cond (M), text_emb (TD)] -> dit.input_proj -> [T, D] */
    const q4_audio_tensor_entry_t *ip_w = q4_aud_find_tensor(f, "dit.input_proj.weight");
    const q4_audio_tensor_entry_t *ip_b = q4_aud_find_tensor(f, "dit.input_proj.bias");
    if (!ip_w) return Q4_AUD_ERR_NOTFOUND;
    const uint32_t in_dim = ip_w->dims[1];

    float *cat_in = (float *)calloc((size_t)T * in_dim, sizeof(float));
    float *h      = (float *)malloc((size_t)T * D * sizeof(float));
    float *t_emb  = (float *)calloc((size_t)D, sizeof(float));
    float *t_silu = (float *)malloc((size_t)D * sizeof(float));
    if (!cat_in || !h || !t_emb || !t_silu) {
        free(cat_in); free(h); free(t_emb); free(t_silu);
        return Q4_AUD_ERR_OOM;
    }

    for (uint32_t t = 0u; t < T; t++) {
        float *dst = cat_in + (size_t)t * in_dim;
        const uint32_t m_cp = (M < in_dim) ? M : in_dim;
        memcpy(dst, x_mel + (size_t)t * M, m_cp * sizeof(float));
        /* Support both [x_mel, text_emb] (M+TD) and [x_mel, cond_mel, text_emb] (2*M+TD) */
        const uint32_t t_off = (in_dim >= 2u * M + TD) ? (2u * M) : M;
        if (t_off + TD <= in_dim) {
            memcpy(dst + t_off, text_emb + (size_t)t * TD, TD * sizeof(float));
        }
    }

    int rc = q4_aud_linear_tensor(f, ip_w, ip_b, cat_in, h, T, ctx->n_threads);
    free(cat_in);
    if (rc != Q4_AUD_OK) { free(h); free(t_emb); free(t_silu); return rc; }

    /* 2. Timestep embedding MLP */
    const q4_audio_tensor_entry_t *tm1_w = q4_aud_find_tensor(f, "dit.time_mlp.fc1.weight");
    const q4_audio_tensor_entry_t *tm2_w = q4_aud_find_tensor(f, "dit.time_mlp.fc2.weight");
    if (tm1_w && tm2_w) {
        const uint32_t sin_d = tm1_w->dims[1];
        const uint32_t mid_d = tm1_w->dims[0];
        float *sin_v = (float *)malloc((size_t)sin_d * sizeof(float));
        float *mid_v = (float *)malloc((size_t)mid_d * sizeof(float));
        if (!sin_v || !mid_v) { free(sin_v); free(mid_v); free(h); free(t_emb); free(t_silu); return Q4_AUD_ERR_OOM; }
        sinusoidal_time_emb(t_scalar, sin_v, sin_d);
        rc = q4_aud_linear_tensor(f, tm1_w, q4_aud_find_tensor(f, "dit.time_mlp.fc1.bias"), sin_v, mid_v, 1u, 1);
        if (rc == Q4_AUD_OK) {
            q4_aud_silu_inplace(mid_v, mid_d);
            rc = q4_aud_linear_tensor(f, tm2_w, q4_aud_find_tensor(f, "dit.time_mlp.fc2.bias"), mid_v, t_emb, 1u, 1);
        }
        free(sin_v); free(mid_v);
    } else {
        sinusoidal_time_emb(t_scalar, t_emb, D);
    }
    if (rc != Q4_AUD_OK) { free(h); free(t_emb); free(t_silu); return rc; }
    memcpy(t_silu, t_emb, (size_t)D * sizeof(float));
    q4_aud_silu_inplace(t_silu, D);

    /* 3. DiT Transformer Blocks (AdaLN-Zero + NeoX RoPE + Bidirectional MHA + GELU FFN) */
    float *mod6   = (float *)calloc((size_t)6u * D, sizeof(float));
    float *h_mod  = (float *)malloc((size_t)T * D * sizeof(float));
    float *Q      = (float *)malloc((size_t)T * D * sizeof(float));
    float *K      = (float *)malloc((size_t)T * D * sizeof(float));
    float *V      = (float *)malloc((size_t)T * D * sizeof(float));
    float *O      = (float *)malloc((size_t)T * D * sizeof(float));
    float *proj   = (float *)malloc((size_t)T * D * sizeof(float));
    float *ff_buf = (float *)malloc((size_t)T * ff * sizeof(float));
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    if (!mod6 || !h_mod || !Q || !K || !V || !O || !proj || !ff_buf || !scores) {
        free(h); free(t_emb); free(t_silu); free(mod6); free(h_mod);
        free(Q); free(K); free(V); free(O); free(proj); free(ff_buf); free(scores);
        return Q4_AUD_ERR_OOM;
    }

    const float attn_scale = 1.0f / sqrtf((float)hd);
    for (uint32_t l = 0u; l < c->dit_layers && rc == Q4_AUD_OK; l++) {
        char n_aw[64], n_ab[64], n_qw[64], n_qb[64], n_kw[64], n_kb[64], n_vw[64], n_vb[64];
        char n_ow[64], n_ob[64], n_f1w[64], n_f1b[64], n_f2w[64], n_f2b[64];
        snprintf(n_aw,  sizeof(n_aw),  "dit.layers.%u.adaln.weight",  l);
        snprintf(n_ab,  sizeof(n_ab),  "dit.layers.%u.adaln.bias",    l);
        snprintf(n_qw,  sizeof(n_qw),  "dit.layers.%u.q_proj.weight", l);
        snprintf(n_qb,  sizeof(n_qb),  "dit.layers.%u.q_proj.bias",   l);
        snprintf(n_kw,  sizeof(n_kw),  "dit.layers.%u.k_proj.weight", l);
        snprintf(n_kb,  sizeof(n_kb),  "dit.layers.%u.k_proj.bias",   l);
        snprintf(n_vw,  sizeof(n_vw),  "dit.layers.%u.v_proj.weight", l);
        snprintf(n_vb,  sizeof(n_vb),  "dit.layers.%u.v_proj.bias",   l);
        snprintf(n_ow,  sizeof(n_ow),  "dit.layers.%u.o_proj.weight", l);
        snprintf(n_ob,  sizeof(n_ob),  "dit.layers.%u.o_proj.bias",   l);
        snprintf(n_f1w, sizeof(n_f1w), "dit.layers.%u.ff1.weight",    l);
        snprintf(n_f1b, sizeof(n_f1b), "dit.layers.%u.ff1.bias",      l);
        snprintf(n_f2w, sizeof(n_f2w), "dit.layers.%u.ff2.weight",    l);
        snprintf(n_f2b, sizeof(n_f2b), "dit.layers.%u.ff2.bias",      l);

        const q4_audio_tensor_entry_t *aw = q4_aud_find_tensor(f, n_aw);
        if (aw && aw->dims[0] == 6u * D) {
            rc = q4_aud_linear_tensor(f, aw, q4_aud_find_tensor(f, n_ab), t_silu, mod6, 1u, 1);
            if (rc != Q4_AUD_OK) break;
        } else {
            memset(mod6, 0, (size_t)6u * D * sizeof(float));
            for (uint32_t d = 0u; d < D; d++) {
                mod6[2u * D + d] = 1.0f; /* gate_msa = 1 */
                mod6[5u * D + d] = 1.0f; /* gate_mlp = 1 */
            }
        }
        const float *sh_msa = mod6 + 0u * D;
        const float *sc_msa = mod6 + 1u * D;
        const float *gt_msa = mod6 + 2u * D;
        const float *sh_mlp = mod6 + 3u * D;
        const float *sc_mlp = mod6 + 4u * D;
        const float *gt_mlp = mod6 + 5u * D;

        adaln_modulate(h, sh_msa, sc_msa, h_mod, T, D);

        const q4_audio_tensor_entry_t *qw = q4_aud_find_tensor(f, n_qw);
        const q4_audio_tensor_entry_t *kw = q4_aud_find_tensor(f, n_kw);
        const q4_audio_tensor_entry_t *vw = q4_aud_find_tensor(f, n_vw);
        const q4_audio_tensor_entry_t *ow = q4_aud_find_tensor(f, n_ow);
        if (!qw || !kw || !vw || !ow) { rc = Q4_AUD_ERR_NOTFOUND; break; }

        rc = q4_aud_linear_tensor(f, qw, q4_aud_find_tensor(f, n_qb), h_mod, Q, T, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, kw, q4_aud_find_tensor(f, n_kb), h_mod, K, T, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, vw, q4_aud_find_tensor(f, n_vb), h_mod, V, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        q4_aud_apply_rope_neox(Q, T, 0u, nh, hd, c->rope_theta);
        q4_aud_apply_rope_neox(K, T, 0u, nh, hd, c->rope_theta);

        for (uint32_t head = 0u; head < nh; head++) {
            for (uint32_t qi = 0u; qi < T; qi++) {
                const float *qh = Q + (size_t)qi * D + (size_t)head * hd;
                for (uint32_t ki = 0u; ki < T; ki++) {
                    const float *kh = K + (size_t)ki * D + (size_t)head * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kh[d];
                    scores[ki] = dot * attn_scale;
                }
                q4_aud_softmax_inplace(scores, T);
                float *oh = O + (size_t)qi * D + (size_t)head * hd;
                memset(oh, 0, hd * sizeof(float));
                for (uint32_t ki = 0u; ki < T; ki++) {
                    const float w = scores[ki];
                    const float *vh = V + (size_t)ki * D + (size_t)head * hd;
                    for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vh[d];
                }
            }
        }
        rc = q4_aud_linear_tensor(f, ow, q4_aud_find_tensor(f, n_ob), O, proj, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t d = 0u; d < D; d++) h[(size_t)t * D + d] += gt_msa[d] * proj[(size_t)t * D + d];
        }

        adaln_modulate(h, sh_mlp, sc_mlp, h_mod, T, D);
        const q4_audio_tensor_entry_t *f1w = q4_aud_find_tensor(f, n_f1w);
        const q4_audio_tensor_entry_t *f2w = q4_aud_find_tensor(f, n_f2w);
        if (!f1w || !f2w) { rc = Q4_AUD_ERR_NOTFOUND; break; }
        rc = q4_aud_linear_tensor(f, f1w, q4_aud_find_tensor(f, n_f1b), h_mod, ff_buf, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        q4_aud_gelu_inplace(ff_buf, (size_t)T * ff);
        rc = q4_aud_linear_tensor(f, f2w, q4_aud_find_tensor(f, n_f2b), ff_buf, proj, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t d = 0u; d < D; d++) h[(size_t)t * D + d] += gt_mlp[d] * proj[(size_t)t * D + d];
        }
    }

    free(Q); free(K); free(V); free(O); free(proj); free(ff_buf); free(scores);

    /* 4. Final AdaLN + linear projection -> [T, n_mel] */
    if (rc == Q4_AUD_OK) {
        const q4_audio_tensor_entry_t *faw = q4_aud_find_tensor(f, "dit.final_adaln.weight");
        if (faw && faw->dims[0] == 2u * D) {
            rc = q4_aud_linear_tensor(f, faw, q4_aud_find_tensor(f, "dit.final_adaln.bias"), t_silu, mod6, 1u, 1);
            if (rc == Q4_AUD_OK) adaln_modulate(h, mod6, mod6 + D, h_mod, T, D);
        } else {
            q4_aud_layernorm(h, NULL, NULL, h_mod, T, D, 1e-6f);
        }
        const q4_audio_tensor_entry_t *fpw = q4_aud_find_tensor(f, "dit.final_proj.weight");
        if (!fpw) {
            rc = Q4_AUD_ERR_NOTFOUND;
        } else if (rc == Q4_AUD_OK) {
            rc = q4_aud_linear_tensor(f, fpw, q4_aud_find_tensor(f, "dit.final_proj.bias"),
                                      h_mod, out_vel, T, ctx->n_threads);
        }
    }

    free(h); free(t_emb); free(t_silu); free(mod6); free(h_mod);
    return rc;
}

/* =========================================================================
 * 4. Vocos 24 kHz Backbone (8L ConvNeXt) + ISTFTHead -> PCM Waveform
 * ========================================================================= */

static int run_vocos_vocoder(const q4_tts_ctx_t *ctx,
                             const float *mel_tc, /* [T, n_mel] */
                             uint32_t T,
                             float **out_pcm,
                             size_t *out_n_samples) {
    const q4_audio_file_t *f = ctx->file;
    const q4_tts_cfg_t *c = &ctx->cfg;
    const uint32_t M    = c->n_mel_bins;
    const uint32_t Vdim = c->vocos_dim;
    const uint32_t Vint = c->vocos_inter;
    const uint32_t n_bins = c->n_fft / 2u + 1u;

    const q4_audio_tensor_entry_t *ew = q4_aud_find_tensor(f, "vocos.embed.weight");
    const q4_audio_tensor_entry_t *hw = q4_aud_find_tensor(f, "vocos.head.weight");
    if (!ew || !hw) return Q4_AUD_ERR_NOTFOUND;

    float *h = (float *)malloc((size_t)T * Vdim * sizeof(float));
    if (!h) return Q4_AUD_ERR_OOM;

    /* 1. vocos.embed Conv1d(n_mel -> Vdim, k=7, pad=3) + vocos.norm */
    int rc = run_conv1d_tc(f, ew, q4_aud_find_tensor(f, "vocos.embed.bias"), mel_tc, h, T, M, Vdim);
    if (rc == Q4_AUD_OK) {
        float *nw = NULL, *nb = NULL;
        (void)tts_load_vec(f, "vocos.norm.weight", Vdim, &nw);
        (void)tts_load_vec(f, "vocos.norm.bias",   Vdim, &nb);
        q4_aud_layernorm(h, nw, nb, h, T, Vdim, 1e-6f);
        free(nw); free(nb);
    }

    /* 2. 8L Vocos ConvNeXt blocks */
    for (uint32_t l = 0u; l < c->vocos_layers && rc == Q4_AUD_OK; l++) {
        rc = run_convnext_1d_block(f, "vocos.layers", l, h, T, Vdim, Vint, ctx->n_threads);
    }
    if (rc != Q4_AUD_OK) { free(h); return rc; }

    /* 3. vocos.final_norm -> vocos.head (Vdim -> 2 * n_bins = n_fft + 2) */
    float *fnw = NULL, *fnb = NULL;
    (void)tts_load_vec(f, "vocos.final_norm.weight", Vdim, &fnw);
    (void)tts_load_vec(f, "vocos.final_norm.bias",   Vdim, &fnb);
    q4_aud_layernorm(h, fnw, fnb, h, T, Vdim, 1e-6f);
    free(fnw); free(fnb);

    const uint32_t head_out = 2u * n_bins;
    float *mp = (float *)malloc((size_t)T * head_out * sizeof(float));
    float *re = (float *)malloc((size_t)T * n_bins * sizeof(float));
    float *im = (float *)malloc((size_t)T * n_bins * sizeof(float));
    if (!mp || !re || !im) { free(h); free(mp); free(re); free(im); return Q4_AUD_ERR_OOM; }

    rc = q4_aud_linear_tensor(f, hw, q4_aud_find_tensor(f, "vocos.head.bias"), h, mp, T, ctx->n_threads);
    free(h);
    if (rc != Q4_AUD_OK) { free(mp); free(re); free(im); return rc; }

    /* 4. ISTFTHead: mag = min(exp(mp[0..n_bins-1]), 100), phase = mp[n_bins..2*n_bins-1] */
    for (uint32_t t = 0u; t < T; t++) {
        const float *src = mp + (size_t)t * head_out;
        float *dr = re + (size_t)t * n_bins;
        float *di = im + (size_t)t * n_bins;
        for (uint32_t k = 0u; k < n_bins; k++) {
            float log_m = src[k];
            if (log_m > 4.60517f) log_m = 4.60517f; /* clip exp <= 100.0 */
            if (log_m < -20.0f)   log_m = -20.0f;
            const float mag = expf(log_m);
            const float ph  = src[n_bins + k];
            dr[k] = mag * cosf(ph);
            di[k] = mag * sinf(ph);
        }
    }
    free(mp);

    rc = q4_aud_istft(re, im, T, c->n_fft, c->hop_length, true, 0u, out_pcm, out_n_samples);
    free(re); free(im);
    if (rc != Q4_AUD_OK) return rc;

    /* Soft peak limiter so PCM16 never clips harshly */
    float peak = 0.0f;
    for (size_t i = 0u; i < *out_n_samples; i++) {
        float a = fabsf((*out_pcm)[i]);
        if (a > peak) peak = a;
    }
    if (peak > 0.98f) {
        const float gain = 0.95f / peak;
        for (size_t i = 0u; i < *out_n_samples; i++) (*out_pcm)[i] *= gain;
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 5. Deterministic SplitMix64 + Box-Muller Gaussian Initial Noise
 * ========================================================================= */

static uint64_t splitmix64_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void fill_gaussian(float *dst, size_t n, uint64_t seed) {
    uint64_t st = seed ^ 0x517CC1B727220A95ULL;
    size_t i = 0u;
    while (i < n) {
        double u1 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(splitmix64_next(&st) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        if (u1 < 1e-12) u1 = 1e-12;
        double r = sqrt(-2.0 * log(u1));
        double th = 2.0 * M_PI * u2;
        dst[i++] = (float)(r * cos(th));
        if (i < n) dst[i++] = (float)(r * sin(th));
    }
}

/* =========================================================================
 * 6. Public SILMA TTS + Vocos Open / Synthesize / Close API
 * ========================================================================= */

static uint32_t tts_peek_q4au_model_kind(const char *path) {
    if (!path || !path[0]) return 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0u;
    q4_audio_header_t hdr;
    const size_t nr = fread(&hdr, 1u, sizeof(hdr), fp);
    fclose(fp);
    if (nr != sizeof(hdr)) return 0u;
    if (hdr.magic[0] != Q4_AUD_MAGIC_0 || hdr.magic[1] != Q4_AUD_MAGIC_1 ||
        hdr.magic[2] != Q4_AUD_MAGIC_2 || hdr.magic[3] != Q4_AUD_MAGIC_3 ||
        hdr.version != Q4_AUD_FORMAT_VERSION) {
        return 0u;
    }
    return hdr.model_kind;
}

static bool st3_utf8_has_arabic(const char *s) {
    if (!s) return false;
    const size_t len = strlen(s);
    size_t pos = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = utf8_next_char(s, len, pos, &cp);
        if (adv == 0u) break;
        pos += adv;
        if ((cp >= 0x0600u && cp <= 0x06FFu) ||
            (cp >= 0x0750u && cp <= 0x077Fu) ||
            (cp >= 0xFB50u && cp <= 0xFDFFu) ||
            (cp >= 0xFE70u && cp <= 0xFEFFu)) {
            return true;
        }
    }
    return false;
}

static int st3_build_params_from_hint(const char *utf8_text,
                                      const char *lang_hint_opt,
                                      float speed,
                                      uint32_t ode_steps,
                                      uint32_t target_sample_rate,
                                      char lang_buf[16],
                                      char voice_buf[16],
                                      q4_tts_st3_params_t *out_p) {
    q4_tts_supertonic3_default_params(out_p);
    snprintf(lang_buf, 16u, "%s", st3_utf8_has_arabic(utf8_text) ? "ar" : "na");
    snprintf(voice_buf, 16u, "M1");
    out_p->lang  = lang_buf;
    out_p->voice = voice_buf;
    out_p->steps = (ode_steps > 0u) ? ode_steps : Q4_ST3_DEFAULT_STEPS;
    if (out_p->steps > Q4_ST3_MAX_STEPS) out_p->steps = Q4_ST3_MAX_STEPS;

    if (isfinite(speed) && speed > 0.0f) {
        float s = speed;
        if (s < Q4_ST3_MIN_SPEED) s = Q4_ST3_MIN_SPEED;
        if (s > Q4_ST3_MAX_SPEED) s = Q4_ST3_MAX_SPEED;
        out_p->speed = s;
    } else {
        out_p->speed = Q4_ST3_DEFAULT_SPEED;
    }
    out_p->target_sample_rate = (target_sample_rate >= 8000u) ? target_sample_rate : 0u;

    if (!lang_hint_opt || !lang_hint_opt[0]) return Q4_AUD_OK;

    const char *p = lang_hint_opt;
    bool first_tok = true;
    while (*p) {
        while (*p == ';' || *p == ',' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        const char *start = p;
        while (*p && *p != ';' && *p != ',') p++;
        const char *end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) end--;
        const size_t tlen = (size_t)(end - start);
        if (tlen == 0u) continue;

        const char *eq = (const char *)memchr(start, '=', tlen);
        if (!eq && first_tok) {
            char ltok[16];
            const size_t cp_n = (tlen < sizeof(ltok) - 1u) ? tlen : (sizeof(ltok) - 1u);
            for (size_t i = 0u; i < cp_n; i++) {
                ltok[i] = (char)tolower((unsigned char)start[i]);
            }
            ltok[cp_n] = '\0';
            if (strcmp(ltok, "auto") == 0) {
                snprintf(lang_buf, 16u, "%s", st3_utf8_has_arabic(utf8_text) ? "ar" : "na");
            } else if (strcmp(ltok, "ar-en") == 0 || strcmp(ltok, "en-ar") == 0) {
                snprintf(lang_buf, 16u, "ar");
            } else if (q4_tts_supertonic3_is_lang_supported(ltok)) {
                snprintf(lang_buf, 16u, "%s", ltok);
            } else {
                return Q4_AUD_ERR_UNSUP;
            }
        } else if (eq) {
            const size_t klen = (size_t)(eq - start);
            const char *val   = eq + 1;
            const size_t vlen = (size_t)(end - val);
            if ((klen == 5u && strncmp(start, "voice", 5u) == 0) ||
                (klen == 5u && strncmp(start, "style", 5u) == 0)) {
                if (vlen > 0u && vlen < 16u) {
                    memcpy(voice_buf, val, vlen);
                    voice_buf[vlen] = '\0';
                    out_p->voice = voice_buf;
                }
            } else if (klen == 4u && strncmp(start, "lang", 4u) == 0 && vlen > 0u && vlen < 16u) {
                char ltok[16];
                for (size_t i = 0u; i < vlen; i++) ltok[i] = (char)tolower((unsigned char)val[i]);
                ltok[vlen] = '\0';
                if (strcmp(ltok, "auto") == 0) {
                    snprintf(lang_buf, 16u, "%s", st3_utf8_has_arabic(utf8_text) ? "ar" : "na");
                } else if (q4_tts_supertonic3_is_lang_supported(ltok)) {
                    snprintf(lang_buf, 16u, "%s", ltok);
                } else {
                    return Q4_AUD_ERR_UNSUP;
                }
            } else if (klen == 5u && strncmp(start, "steps", 5u) == 0 && ode_steps == 0u && vlen > 0u) {
                unsigned long sv = strtoul(val, NULL, 10);
                if (sv >= 1UL && sv <= (unsigned long)Q4_ST3_MAX_STEPS) {
                    out_p->steps = (uint32_t)sv;
                }
            } else if (klen == 4u && strncmp(start, "seed", 4u) == 0 && vlen > 0u) {
                out_p->seed = (uint64_t)strtoull(val, NULL, 10);
            }
        }
        first_tok = false;
    }
    return Q4_AUD_OK;
}

typedef struct st3_stream_wrap_s {
    q4_pcm_chunk_cb_t inner_cb;
    void             *inner_user;
    uint32_t          chunks;
} st3_stream_wrap_t;

static bool st3_stream_wrap_cb(const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate,
                               bool is_final,
                               void *user) {
    st3_stream_wrap_t *w = (st3_stream_wrap_t *)user;
    w->chunks++;
    return w->inner_cb(pcm16, n_samples, sample_rate, is_final, w->inner_user);
}

int q4_tts_open(const char *q4aud_path, bool verify_sha256, int n_threads,
                q4_tts_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !out_ctx) return Q4_AUD_ERR_ARG;

    /* Fast auto-detect for Supertonic-3 (model_kind = 5) without double-hashing 102.6 MiB */
    if (tts_peek_q4au_model_kind(q4aud_path) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3) {
        q4_tts_st3_ctx_t *st3 = NULL;
        const int nt = (n_threads > 0) ? n_threads : 4;
        int src = q4_tts_supertonic3_open(q4aud_path, verify_sha256, nt, &st3, err_buf, err_cap);
        if (src != Q4_AUD_OK) return src;
        q4_tts_ctx_t *ctx = (q4_tts_ctx_t *)calloc(1u, sizeof(*ctx));
        if (!ctx) {
            q4_tts_supertonic3_close(st3);
            return Q4_AUD_ERR_OOM;
        }
        q4_tts_st3_geom_t g;
        memset(&g, 0, sizeof(g));
        (void)q4_tts_supertonic3_get_geom(st3, &g);
        ctx->model_kind        = (uint32_t)Q4_AUD_MODEL_SUPERTONIC3;
        ctx->st3               = st3;
        ctx->n_threads         = nt;
        ctx->cfg.sample_rate   = g.sample_rate ? g.sample_rate : Q4_ST3_SAMPLE_RATE;
        ctx->cfg.default_steps = Q4_ST3_DEFAULT_STEPS;
        atomic_init(&ctx->abort_requested, false);
        atomic_init(&ctx->st3_last_chunks, 0u);
        atomic_init(&ctx->st3_last_aborted, false);
        *out_ctx = ctx;
        return Q4_AUD_OK;
    }

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS &&
        f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC) {
        q4_aud_file_close(f);
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap,
                     "q4_tts_open: expected TTS model_kind=2 (SILMA), 4 (Audar+NeuCodec), or 5 (Supertonic-3)");
        }
        return Q4_AUD_ERR_FORMAT;
    }

    q4_tts_ctx_t *ctx = (q4_tts_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) { q4_aud_file_close(f); return Q4_AUD_ERR_OOM; }
    ctx->model_kind = f->hdr.model_kind;
    ctx->file       = f;
    ctx->n_threads  = (n_threads > 0) ? n_threads : 4;

    if (f->hdr.model_kind == (uint32_t)Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC) {
        ctx->cfg.sample_rate = f->hdr.sample_rate ? f->hdr.sample_rate : 24000u;
        rc = q4_tts_audar_open_from_file(f, ctx->n_threads, &ctx->audar, err_buf, err_cap);
        if (rc != Q4_AUD_OK) {
            q4_aud_file_close(f);
            free(ctx);
            return rc;
        }
        *out_ctx = ctx;
        return Q4_AUD_OK;
    }

    q4_tts_cfg_t *c = &ctx->cfg;
    c->sample_rate      = f->hdr.sample_rate ? f->hdr.sample_rate : 24000u;
    c->n_mel_bins       = f->hdr.n_mel_bins  ? f->hdr.n_mel_bins  : 100u;
    c->n_fft            = f->hdr.n_fft       ? f->hdr.n_fft       : 1024u;
    c->hop_length       = f->hdr.hop_length  ? f->hdr.hop_length  : 256u;
    c->dit_layers       = 18u;
    c->dit_dim          = 768u;
    c->dit_heads        = 12u;
    c->dit_ff_mult      = 2u;
    c->text_dim         = 512u;
    c->text_conv_layers = 4u;
    c->vocab_size       = 256u;
    c->rope_theta       = 10000.0f;
    c->vocos_layers     = 8u;
    c->vocos_dim        = 512u;
    c->vocos_inter      = 1536u;
    c->default_steps    = Q4_AUD_TTS_CONV_DEFAULT_STEPS; /* 10-step conversational Sway default */

    if (f->meta_json) {
        (void)q4_aud_meta_get_u32(f->meta_json, "dit_layers",       &c->dit_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "dit_dim",          &c->dit_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "dit_heads",        &c->dit_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dit_ff_mult",      &c->dit_ff_mult);
        (void)q4_aud_meta_get_u32(f->meta_json, "text_dim",         &c->text_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "text_conv_layers", &c->text_conv_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocab_size",       &c->vocab_size);
        (void)q4_aud_meta_get_f32(f->meta_json, "rope_theta",       &c->rope_theta);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocos_layers",     &c->vocos_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocos_dim",        &c->vocos_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocos_inter",      &c->vocos_inter);
        (void)q4_aud_meta_get_u32(f->meta_json, "default_steps",    &c->default_steps);
    }

    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, "dit.text_embed.weight");
    if (te && te->n_dims >= 2u) {
        c->vocab_size = te->dims[0];
        c->text_dim   = te->dims[1];
    }

    if (c->vocab_size > 1048576u || c->dit_layers > 256u || c->vocos_layers > 256u ||
        c->n_fft > 65536u || c->n_mel_bins > 4096u || c->hop_length > 65536u) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "q4_tts_open: invalid model dimensions");
        q4_tts_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    rc = tts_vocab_load(f->vocab_buf, f->vocab_len, c->vocab_size, &ctx->vocab);
    if (rc != Q4_AUD_OK) { q4_tts_close(ctx); return rc; }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

void q4_tts_close(q4_tts_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->st3) {
        q4_tts_supertonic3_close(ctx->st3);
        ctx->st3  = NULL;
        ctx->file = NULL;
    } else if (ctx->audar) {
        q4_tts_audar_close(ctx->audar);
        ctx->audar = NULL;
        ctx->file  = NULL; /* closed by audar_close */
    } else {
        tts_vocab_free(&ctx->vocab);
        q4_aud_file_close(ctx->file);
    }
    free(ctx);
}

const char *q4_tts_model_name(const q4_tts_ctx_t *ctx) {
    if (!ctx) return "Audar-TTS-V1-Flash+NeuCodec-24kHz";
    if (ctx->st3)   return q4_tts_supertonic3_model_name(ctx->st3);
    if (ctx->audar) return "Audar-TTS-V1-Flash+NeuCodec-24kHz";
    return "SILMA-TTS-v1+Vocos-24kHz";
}

uint32_t q4_tts_get_model_kind(const q4_tts_ctx_t *ctx) {
    return ctx ? ctx->model_kind : (uint32_t)Q4_AUD_MODEL_UNKNOWN;
}

uint32_t q4_tts_get_sample_rate(const q4_tts_ctx_t *ctx) {
    if (!ctx) return 24000u;
    if (ctx->cfg.sample_rate > 0u) return ctx->cfg.sample_rate;
    return ctx->st3 ? Q4_ST3_SAMPLE_RATE : 24000u;
}

void q4_tts_request_abort(q4_tts_ctx_t *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->abort_requested, true, memory_order_release);
    if (ctx->audar) q4_tts_audar_request_abort(ctx->audar);
    if (ctx->st3)   q4_tts_supertonic3_request_abort(ctx->st3);
}

void q4_tts_set_step_hook(q4_tts_ctx_t *ctx, q4_tts_step_hook_t hook, void *user) {
    if (!ctx) return;
    if (ctx->audar) q4_tts_audar_set_step_hook(ctx->audar, hook, user);
}

void q4_tts_set_stream_async(q4_tts_ctx_t *ctx, bool enable) {
    if (!ctx) return;
    if (ctx->audar) q4_tts_audar_set_stream_async(ctx->audar, enable);
}

bool q4_tts_get_last_stream_info(const q4_tts_ctx_t *ctx,
                                 uint32_t *out_ttfa_codes,
                                 uint32_t *out_total_codes,
                                 uint32_t *out_n_flushes,
                                 bool *out_aborted) {
    if (!ctx) return false;
    if (ctx->st3) {
        const uint32_t ch = atomic_load_explicit(&ctx->st3_last_chunks, memory_order_acquire);
        const bool     ab = atomic_load_explicit(&ctx->st3_last_aborted, memory_order_acquire);
        if (out_ttfa_codes)  *out_ttfa_codes  = (ch > 0u) ? 1u : 0u;
        if (out_total_codes) *out_total_codes = ch;
        if (out_n_flushes)   *out_n_flushes   = ch;
        if (out_aborted)     *out_aborted     = ab;
        return true;
    }
    if (!ctx->audar) return false;
    return q4_tts_audar_get_last_stream_info(ctx->audar, out_ttfa_codes,
                                             out_total_codes, out_n_flushes, out_aborted);
}

void q4_tts_set_prefix_cache_dir(q4_tts_ctx_t *ctx, const char *dir_or_null) {
    if (!ctx || !ctx->audar) return;
    q4_tts_audar_set_prefix_cache_dir(ctx->audar, dir_or_null);
}

bool q4_tts_get_last_prefix_source(const q4_tts_ctx_t *ctx, int *out_source) {
    if (!ctx || !ctx->audar) return false;
    return q4_tts_audar_get_last_prefix_source(ctx->audar, out_source);
}

/* F5-TTS Sway Sampling ODE schedule (s = -1.0f):
 *   t_sway = t + s * (cos(pi/2 * t) - 1 + t)  for t in [0, 1]
 *   For s = -1.0f: t_sway = 1 - cos(pi/2 * t), strictly monotone 0 -> 1. */
float q4_tts_sway_time(float t, float sway_coef) {
    if (t <= 0.0f) return 0.0f;
    if (t >= 1.0f) return 1.0f;
    float ts = t + sway_coef * (cosf((float)M_PI * 0.5f * t) - 1.0f + t);
    if (ts < 0.0f) ts = 0.0f;
    if (ts > 1.0f) ts = 1.0f;
    return ts;
}

static int tts_synthesize_f32_core(q4_tts_ctx_t *ctx,
                                   const char *utf8_text,
                                   const char *lang_hint_opt,
                                   float speed,
                                   uint32_t ode_steps,
                                   bool use_midpoint,
                                   bool *out_aborted,
                                   float **out_pcm_f32,
                                   size_t *out_n_pcm,
                                   uint32_t *out_sr,
                                   uint32_t *out_frames,
                                   uint32_t *out_steps) {
    (void)lang_hint_opt;
    if (out_aborted) *out_aborted = false;
    *out_pcm_f32 = NULL;
    *out_n_pcm   = 0u;
    *out_sr      = 0u;
    if (ctx->audar) {
        /* For Audar+NeuCodec, ode_steps==0 => default cap, use_midpoint==true => greedy deterministic */
        return q4_tts_audar_synthesize_f32(ctx->audar, utf8_text, lang_hint_opt, speed,
                                           ode_steps, use_midpoint,
                                           out_pcm_f32, out_n_pcm, out_sr, out_frames, out_steps);
    }
    const q4_tts_cfg_t *c = &ctx->cfg;

    if (!(speed > 0.0f) || speed < 0.25f) speed = (speed <= 0.0f) ? 1.0f : 0.25f;
    if (speed > 3.0f) speed = 3.0f;
    const uint32_t steps = (ode_steps > 0u && ode_steps <= 64u)
                         ? ode_steps
                         : Q4_AUD_TTS_CONV_DEFAULT_STEPS;

    /* 1. Tokenize UTF-8 Arabic (incl. Tashkeel) + English text */
    uint32_t tok_ids[1024];
    const uint32_t n_tok = tts_tokenize_utf8(ctx, utf8_text, tok_ids, 1024u);
    if (n_tok == 0u) return Q4_AUD_ERR_ARG;

    /* Duration heuristic (~6 frames per char @ 24 kHz / hop=256 = 93.75 fps), scaled by 1/speed */
    uint32_t T = (uint32_t)llround(((double)n_tok * 6.0) / (double)speed);
    if (T < 16u)   T = 16u;
    if (T > 2048u) T = 2048u;

    /* 2. Build text embedding sequence [T, text_dim] + 4L ConvNeXt refinement */
    const q4_audio_tensor_entry_t *emb_te = q4_aud_find_tensor(ctx->file, "dit.text_embed.weight");
    if (!emb_te) return Q4_AUD_ERR_NOTFOUND;

    float *text_emb = (float *)calloc((size_t)T * c->text_dim, sizeof(float));
    if (!text_emb) return Q4_AUD_ERR_OOM;

    for (uint32_t t = 0u; t < T; t++) {
        const uint32_t tid = (t < n_tok) ? tok_ids[t] : 0u;
        int rc = q4_aud_tensor_row_to_f32(ctx->file, emb_te, tid,
                                          text_emb + (size_t)t * c->text_dim, c->text_dim);
        if (rc != Q4_AUD_OK) { free(text_emb); return rc; }
    }
    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->text_conv_layers && rc == Q4_AUD_OK; l++) {
        rc = run_convnext_1d_block(ctx->file, "dit.text_conv", l,
                                   text_emb, T, c->text_dim, c->text_dim * 2u, ctx->n_threads);
    }
    if (rc != Q4_AUD_OK) { free(text_emb); return rc; }

    /* 3. F5-TTS Flow-Matching ODE Solver with Sway Sampling (s = -1.0f, t: 0 -> 1) */
    const size_t mel_elems = (size_t)T * c->n_mel_bins;
    float *x_mel = (float *)malloc(mel_elems * sizeof(float));
    float *v1    = (float *)malloc(mel_elems * sizeof(float));
    float *x_mid = use_midpoint ? (float *)malloc(mel_elems * sizeof(float)) : NULL;
    float *v2    = use_midpoint ? (float *)malloc(mel_elems * sizeof(float)) : NULL;
    if (!x_mel || !v1 || (use_midpoint && (!x_mid || !v2))) {
        free(text_emb); free(x_mel); free(v1); free(x_mid); free(v2);
        return Q4_AUD_ERR_OOM;
    }

    uint64_t seed = 1469598103934665603ULL;
    for (uint32_t i = 0u; i < n_tok; i++) {
        seed ^= (uint64_t)tok_ids[i];
        seed *= 1099511628211ULL;
    }
    fill_gaussian(x_mel, mel_elems, seed);

    bool aborted = false;
    for (uint32_t s = 0u; s < steps && rc == Q4_AUD_OK; s++) {
        if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            aborted = true;
            break;
        }
        const float u0 = (float)s / (float)steps;
        const float u1 = (float)(s + 1u) / (float)steps;
        const float ts0 = q4_tts_sway_time(u0, Q4_AUD_TTS_SWAY_COEF);
        const float ts1 = q4_tts_sway_time(u1, Q4_AUD_TTS_SWAY_COEF);
        const float dt  = ts1 - ts0;
        rc = run_f5_dit_velocity(ctx, x_mel, text_emb, T, ts0, v1);
        if (rc != Q4_AUD_OK) break;
        if (use_midpoint) {
            for (size_t i = 0u; i < mel_elems; i++) x_mid[i] = x_mel[i] + 0.5f * dt * v1[i];
            rc = run_f5_dit_velocity(ctx, x_mid, text_emb, T, 0.5f * (ts0 + ts1), v2);
            if (rc != Q4_AUD_OK) break;
            for (size_t i = 0u; i < mel_elems; i++) x_mel[i] += dt * v2[i];
        } else {
            for (size_t i = 0u; i < mel_elems; i++) x_mel[i] += dt * v1[i];
        }
    }
    free(text_emb); free(v1); free(x_mid); free(v2);
    if (rc != Q4_AUD_OK) { free(x_mel); return rc; }
    if (aborted || atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
        /* Never run Vocos on unintegrated Gaussian noise after barge-in abort! */
        free(x_mel);
        if (out_aborted) *out_aborted = true;
        *out_sr = c->sample_rate;
        return Q4_AUD_ERR_ABORT;
    }

    /* 4. Vocos 24 kHz ConvNeXt + ISTFTHead -> mono FP32 waveform */
    float *pcm = NULL;
    size_t n_pcm = 0u;
    rc = run_vocos_vocoder(ctx, x_mel, T, &pcm, &n_pcm);
    free(x_mel);
    if (rc != Q4_AUD_OK) return rc;

    *out_pcm_f32 = pcm;
    *out_n_pcm   = n_pcm;
    *out_sr      = c->sample_rate;
    if (out_frames) *out_frames = T;
    if (out_steps)  *out_steps  = steps;
    return Q4_AUD_OK;
}

int q4_tts_synthesize_pcm16(q4_tts_ctx_t *ctx,
                            const char *utf8_text,
                            const char *lang_hint_opt,
                            float speed,
                            uint32_t ode_steps,
                            bool use_midpoint,
                            uint32_t target_sample_rate,
                            int16_t **out_pcm16,
                            size_t *out_n_samples,
                            uint32_t *out_sample_rate,
                            q4_tts_stats_t *out_stats) {
    if (out_pcm16)       *out_pcm16       = NULL;
    if (out_n_samples)   *out_n_samples   = 0u;
    if (out_sample_rate) *out_sample_rate = 0u;
    if (out_stats)       memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx || !utf8_text || !utf8_text[0] || !out_pcm16 || !out_n_samples) {
        return Q4_AUD_ERR_ARG;
    }
    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    if (ctx->st3) {
        char lang_buf[16], voice_buf[16];
        q4_tts_st3_params_t p;
        int prc = st3_build_params_from_hint(utf8_text, lang_hint_opt, speed, ode_steps,
                                             target_sample_rate, lang_buf, voice_buf, &p);
        if (prc != Q4_AUD_OK) return prc;
        uint32_t local_sr = 0u;
        int rc = q4_tts_supertonic3_synthesize_pcm16(ctx->st3, utf8_text, &p,
                                                     out_pcm16, out_n_samples, &local_sr, out_stats);
        if (rc == Q4_AUD_OK && out_sample_rate) *out_sample_rate = local_sr;
        return rc;
    }
    const uint64_t t0 = q4_aud_now_ns();

    float *pcm_f32 = NULL;
    size_t n_pcm   = 0u;
    uint32_t sr    = 0u, T = 0u, steps_used = 0u;
    bool aborted   = false;
    int rc = tts_synthesize_f32_core(ctx, utf8_text, lang_hint_opt, speed,
                                     ode_steps, use_midpoint, &aborted,
                                     &pcm_f32, &n_pcm, &sr, &T, &steps_used);
    if (rc != Q4_AUD_OK) return rc;

    /* Optional matched-rate 3:2 low-pass anti-aliased resampling (e.g. 24 kHz -> 16 kHz
     * for Android 15/16 speakerphone hardware AEC phase alignment!) */
    uint32_t final_sr = sr;
    if (target_sample_rate >= 4000u && target_sample_rate != sr) {
        float *rs = NULL;
        size_t rn = 0u;
        rc = q4_aud_resample_linear(pcm_f32, n_pcm, sr, target_sample_rate, &rs, &rn);
        free(pcm_f32);
        if (rc != Q4_AUD_OK) return rc;
        pcm_f32  = rs;
        n_pcm    = rn;
        final_sr = target_sample_rate;
    }

    int16_t *pcm16 = (int16_t *)malloc(n_pcm * sizeof(int16_t));
    if (!pcm16) { free(pcm_f32); return Q4_AUD_ERR_OOM; }
    for (size_t i = 0u; i < n_pcm; i++) {
        float v = pcm_f32[i];
        if (!isfinite(v)) v = 0.0f;
        if (v < -1.0f) v = -1.0f;
        if (v >  1.0f) v =  1.0f;
        long q = lrintf(v * 32767.0f);
        if (q < -32768L) q = -32768L;
        if (q >  32767L) q =  32767L;
        pcm16[i] = (int16_t)q;
    }
    free(pcm_f32);

    *out_pcm16     = pcm16;
    *out_n_samples = n_pcm;
    if (out_sample_rate) *out_sample_rate = final_sr;

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    const double audio_sec  = (double)n_pcm / (double)final_sr;
    if (out_stats) {
        out_stats->audio_sec   = audio_sec;
        out_stats->elapsed_ms  = elapsed_ms;
        out_stats->rtf         = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
        out_stats->n_frames    = T;
        out_stats->n_steps     = steps_used;
        out_stats->sample_rate = final_sr;
    }
    return Q4_AUD_OK;
}

int q4_tts_synthesize_pcm16_stream(q4_tts_ctx_t *ctx,
                                   const char *utf8_text,
                                   const char *lang_hint_opt,
                                   float speed,
                                   uint32_t ode_steps,
                                   bool use_midpoint,
                                   uint32_t target_sample_rate,
                                   q4_pcm_chunk_cb_t cb,
                                   void *user,
                                   q4_tts_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx || !utf8_text || !utf8_text[0] || !cb) {
        return Q4_AUD_ERR_ARG;
    }
    const uint64_t t0 = q4_aud_now_ns();

    size_t emitted = 0u;
    uint32_t final_sr = 0u, T = 0u, steps_used = 0u;
    bool cancelled = false;
    int rc = Q4_AUD_OK;

    if (ctx->st3) {
        char lang_buf[16], voice_buf[16];
        q4_tts_st3_params_t p;
        int prc = st3_build_params_from_hint(utf8_text, lang_hint_opt, speed, ode_steps,
                                             target_sample_rate, lang_buf, voice_buf, &p);
        if (prc != Q4_AUD_OK) return prc;
        atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
        st3_stream_wrap_t wrap = { cb, user, 0u };
        int src = q4_tts_supertonic3_synthesize_stream(ctx->st3, utf8_text, &p,
                                                       st3_stream_wrap_cb, &wrap, out_stats);
        atomic_store_explicit(&ctx->st3_last_chunks, wrap.chunks, memory_order_release);
        if (src == Q4_AUD_ERR_ABORT) {
            atomic_store_explicit(&ctx->st3_last_aborted, true, memory_order_release);
            return Q4_AUD_OK; /* Match Audar & SILMA graceful barge-in abort contract */
        }
        atomic_store_explicit(&ctx->st3_last_aborted, false, memory_order_release);
        return src;
    }

    if (ctx->audar) {
        rc = q4_tts_audar_synthesize_stream(ctx->audar, utf8_text, lang_hint_opt, speed,
                                            ode_steps, use_midpoint, target_sample_rate,
                                            cb, user, &emitted, &final_sr, &T, &steps_used,
                                            &cancelled);
        if (rc != Q4_AUD_OK) return rc;
    } else {
        atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
        float *pcm_f32 = NULL;
        size_t n_pcm   = 0u;
        uint32_t sr    = 0u;
        bool aborted   = false;
        rc = tts_synthesize_f32_core(ctx, utf8_text, lang_hint_opt, speed,
                                     ode_steps, use_midpoint, &aborted,
                                     &pcm_f32, &n_pcm, &sr, &T, &steps_used);
        if (rc == Q4_AUD_ERR_ABORT || aborted) {
            cancelled = true;
            final_sr  = (target_sample_rate >= 4000u) ? target_sample_rate : sr;
        } else if (rc != Q4_AUD_OK) {
            return rc;
        } else {
            if (!atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                rc = q4_aud_stream_f32_pcm16_50hz(pcm_f32, n_pcm, sr, target_sample_rate,
                                                  cb, user, &emitted, &final_sr, &cancelled);
            } else {
                cancelled = true;
                final_sr  = (target_sample_rate >= 4000u) ? target_sample_rate : sr;
            }
            free(pcm_f32);
            if (rc != Q4_AUD_OK) return rc;
        }
    }

    (void)cancelled;
    const double elapsed_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    const double audio_sec  = (final_sr > 0u) ? ((double)emitted / (double)final_sr) : 0.0;
    if (out_stats) {
        out_stats->audio_sec   = audio_sec;
        out_stats->elapsed_ms  = elapsed_ms;
        out_stats->rtf         = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
        out_stats->n_frames    = T;
        out_stats->n_steps     = steps_used;
        out_stats->sample_rate = final_sr;
    }
    return Q4_AUD_OK;
}

int q4_tts_synthesize_to_wav(q4_tts_ctx_t *ctx,
                             const char *utf8_text,
                             const char *lang_hint_opt,
                             const char *out_wav_path,
                             float speed,
                             uint32_t ode_steps,
                             bool use_midpoint,
                             q4_tts_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ctx || !utf8_text || !utf8_text[0] || !out_wav_path || !out_wav_path[0]) {
        return Q4_AUD_ERR_ARG;
    }
    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    if (ctx->st3) {
        char lang_buf[16], voice_buf[16];
        q4_tts_st3_params_t p;
        int prc = st3_build_params_from_hint(utf8_text, lang_hint_opt, speed, ode_steps,
                                             0u, lang_buf, voice_buf, &p);
        if (prc != Q4_AUD_OK) return prc;
        return q4_tts_supertonic3_synthesize_to_wav(ctx->st3, utf8_text, &p,
                                                    out_wav_path, out_stats);
    }
    const uint64_t t0 = q4_aud_now_ns();

    float *pcm = NULL;
    size_t n_pcm = 0u;
    uint32_t sr = 0u, T = 0u, steps_used = 0u;
    bool aborted = false;
    int rc = tts_synthesize_f32_core(ctx, utf8_text, lang_hint_opt, speed,
                                     ode_steps, use_midpoint, &aborted,
                                     &pcm, &n_pcm, &sr, &T, &steps_used);
    if (rc != Q4_AUD_OK) return rc;

    rc = q4_aud_wav_write_pcm16(out_wav_path, pcm, n_pcm, sr);
    free(pcm);
    if (rc != Q4_AUD_OK) return rc;

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    const double audio_sec  = (double)n_pcm / (double)sr;
    if (out_stats) {
        out_stats->audio_sec   = audio_sec;
        out_stats->elapsed_ms  = elapsed_ms;
        out_stats->rtf         = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
        out_stats->n_frames    = T;
        out_stats->n_steps     = steps_used;
        out_stats->sample_rate = sr;
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 7. Unified q4_audio_engine_t Lifecycle, Session VAD & Capabilities JSON
 * ========================================================================= */

int q4_audio_engine_open(const char *asr_path_opt,
                         const char *tts_path_opt,
                         bool verify_sha256,
                         int n_threads,
                         q4_audio_engine_t **out_eng,
                         char *err_buf,
                         size_t err_cap) {
    if (out_eng) *out_eng = NULL;
    if (!out_eng) return Q4_AUD_ERR_ARG;

    q4_audio_engine_t *eng = (q4_audio_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) return Q4_AUD_ERR_OOM;
    eng->n_threads = (n_threads > 0) ? n_threads : 4;
    q4_vad_init(&eng->vad);

    pthread_mutex_t *mu = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
    if (!mu) { free(eng); return Q4_AUD_ERR_OOM; }
    pthread_mutex_init(mu, NULL);
    eng->vad_mutex = mu;

    if (asr_path_opt && asr_path_opt[0]) {
        int rc = q4_asr_open(asr_path_opt, verify_sha256, eng->n_threads, &eng->asr, err_buf, err_cap);
        if (rc != Q4_AUD_OK) { q4_audio_engine_close(eng); return rc; }
    }
    if (tts_path_opt && tts_path_opt[0]) {
        int rc = q4_tts_open(tts_path_opt, verify_sha256, eng->n_threads, &eng->tts, err_buf, err_cap);
        if (rc != Q4_AUD_OK) { q4_audio_engine_close(eng); return rc; }
    }
    *out_eng = eng;
    return Q4_AUD_OK;
}

void q4_audio_engine_close(q4_audio_engine_t *eng) {
    if (!eng) return;
    q4_asr_close(eng->asr);
    q4_tts_close(eng->tts);
    q4_aud_scratch_release();
    if (eng->vad_mutex) {
        pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
        pthread_mutex_destroy(mu);
        free(mu);
    }
    free(eng);
}

float q4_audio_engine_vad_step(q4_audio_engine_t *eng,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate) {
    if (!eng || !pcm16 || n_samples == 0u) return 0.0f;
    pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
    if (mu) pthread_mutex_lock(mu);
    float prob = q4_vad_step(&eng->vad, pcm16, n_samples, sample_rate);
    if (mu) pthread_mutex_unlock(mu);
    return prob;
}

void q4_audio_engine_vad_reset(q4_audio_engine_t *eng) {
    if (!eng) return;
    pthread_mutex_t *mu = (pthread_mutex_t *)eng->vad_mutex;
    if (mu) pthread_mutex_lock(mu);
    q4_vad_reset(&eng->vad);
    if (mu) pthread_mutex_unlock(mu);
}

void q4_audio_engine_tts_abort(q4_audio_engine_t *eng) {
    if (!eng || !eng->tts) return;
    q4_tts_request_abort(eng->tts);
}

int q4_audio_engine_get_capabilities_json(const q4_audio_engine_t *eng,
                                          char *out_json,
                                          size_t cap) {
    if (!out_json || cap == 0u) return Q4_AUD_ERR_ARG;
    const bool has_asr = (eng && eng->asr != NULL);
    const bool has_tts = (eng && eng->tts != NULL);
    const int  n_th    = eng ? eng->n_threads : 4;
#if defined(__aarch64__)
    const unsigned long hc1 = getauxval(AT_HWCAP);
    const unsigned long hc2 = getauxval(AT_HWCAP2);
    const bool has_sdot    = ((hc1 & HWCAP_ASIMDDP) != 0UL);
    const bool has_i8mm    = ((hc2 & HWCAP2_I8MM)   != 0UL) && has_sdot;
    const bool has_svei8mm = ((hc1 & (1UL << 22))   != 0UL) &&
                             ((hc2 & (1UL << 9))    != 0UL) && has_i8mm;
    const char *abi        = "arm64-v8a";
    const char *backend    = has_svei8mm ? "arm64_svei8mm_smmla"
                           : (has_i8mm ? "arm64_i8mm_smmla"
                           : (has_sdot ? "arm64_neon_sdot" : "arm64_neon"));
    const char *neon       = "true";
    const char *sdot       = has_sdot ? "true" : "false";
    const char *i8mm       = has_i8mm ? "true" : "false";
    const char *svei8mm    = has_svei8mm ? "true" : "false";
#else
    const char *abi        = "host-cpu";
    const char *backend    = "host_cpu";
    const char *neon       = "false";
    const char *sdot       = "false";
    const char *i8mm       = "false";
    const char *svei8mm    = "false";
#endif
    const char    *asr_model = q4_asr_model_name(eng ? eng->asr : NULL);
    const char    *tts_model = q4_tts_model_name(eng ? eng->tts : NULL);
    const uint32_t tts_sr    = (eng && eng->tts) ? q4_tts_get_sample_rate(eng->tts) : 24000u;
    int n = snprintf(out_json, cap,
                     "{\"engine\":\"harmony-audio\",\"format\":\"Q4AU\",\"version\":%u,"
                     "\"native_loaded\":true,\"backend\":\"%s\",\"abi\":\"%s\","
                     "\"neon\":%s,\"sdot\":%s,\"i8mm\":%s,\"svei8mm\":%s,\"q5_0_4x4\":true,\"threads\":%d,"
                     "\"asr_ready\":%s,\"tts_ready\":%s,"
                     "\"full_duplex_vad\":true,\"sway_sampling\":true,\"jni_exports\":11,"
                     "\"supertonic3\":true,\"smart_turn_v3\":true,\"eager_duplex\":true,\"default_steps_st3\":%u,"
                     "\"streaming_pcm_50hz\":true,\"async_tts_pipeline\":true,"
                     "\"streaming_asr\":true,\"timestamped_segments\":true,"
                     "\"sample_rate_asr\":16000,\"sample_rate_tts\":%u,\"aec_matched_rate\":16000,"
                     "\"asr_model\":\"%s\",\"tts_model\":\"%s\","
                     "\"languages\":[\"ar\",\"en\"],\"tashkeel\":true}",
                     Q4_AUD_FORMAT_VERSION, backend, abi, neon, sdot, i8mm, svei8mm, n_th,
                     has_asr ? "true" : "false", has_tts ? "true" : "false",
                     Q4_ST3_DEFAULT_STEPS, tts_sr, asr_model, tts_model);
    if (n > 0 && (size_t)n < cap) return Q4_AUD_OK;
    /* Graceful compact fallback if caller passed a tight legacy 512-byte buffer */
    n = snprintf(out_json, cap,
                 "{\"engine\":\"harmony-audio\",\"format\":\"Q4AU\",\"version\":%u,"
                 "\"native_loaded\":true,\"backend\":\"%s\",\"abi\":\"%s\","
                 "\"neon\":%s,\"sdot\":%s,\"i8mm\":%s,\"threads\":%d,"
                 "\"asr_ready\":%s,\"tts_ready\":%s,"
                 "\"full_duplex_vad\":true,\"sway_sampling\":true,\"jni_exports\":11,"
                 "\"sample_rate_asr\":16000,\"sample_rate_tts\":%u,\"aec_matched_rate\":16000,"
                 "\"asr_model\":\"%s\",\"tts_model\":\"%s\","
                 "\"languages\":[\"ar\",\"en\"],\"tashkeel\":true}",
                 Q4_AUD_FORMAT_VERSION, backend, abi, neon, sdot, i8mm, n_th,
                 has_asr ? "true" : "false", has_tts ? "true" : "false", tts_sr, asr_model, tts_model);
    return (n > 0 && (size_t)n < cap) ? Q4_AUD_OK : Q4_AUD_ERR_ARG;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
