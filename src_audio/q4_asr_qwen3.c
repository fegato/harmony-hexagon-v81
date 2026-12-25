/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_asr_qwen3.c — Offline Bilingual (AR+EN) Qwen3-ASR-0.6B Bare-Metal Runtime
 *
 * Pipeline:
 *   WAV -> 16 kHz mono -> 128-bin Whisper/Qwen3 log-Mel ->
 *   AuT Conv2D stem + 18L Transformer Audio Encoder (d=896, 14h, ffn=3584, GELU) ->
 *   Audio-to-LLM projector (out=1024) ->
 *   28L Qwen3-0.6B causal GQA + Q/K-norm + RoPE + SwiGLU KV-cached Decoder ->
 *   UTF-8 Arabic / English / code-switching transcript + language tag + RTF.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef struct q4_asr_cfg_s {
    uint32_t sample_rate;
    uint32_t n_mel_bins;
    uint32_t n_fft;
    uint32_t hop_length;
    /* AuT Encoder */
    uint32_t enc_layers;
    uint32_t enc_d_model;
    uint32_t enc_heads;
    uint32_t enc_ffn;
    /* Qwen3 Decoder */
    uint32_t dec_layers;
    uint32_t dec_hidden;
    uint32_t dec_inter;
    uint32_t dec_heads;
    uint32_t dec_kv_heads;
    uint32_t dec_head_dim;
    uint32_t vocab_size;
    float    rope_theta;
    float    rms_eps;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t max_new_tokens;
} q4_asr_cfg_t;

typedef struct q4_asr_vocab_s {
    char   **pieces;
    uint32_t count;
} q4_asr_vocab_t;

struct q4_asr_ctx_s {
    uint32_t              model_kind;
    q4_audio_file_t      *file;
    q4_asr_cfg_t          cfg;
    q4_asr_vocab_t        vocab;
    q4_asr_cohere2_ctx_t *cohere2; /* non-NULL when model_kind == Q4_AUD_MODEL_COHERE_ASR2 */
    int                   n_threads;
};

/* =========================================================================
 * 1. UTF-8 Vocab Table Loader (supports line-delimited & JSON array/object)
 * ========================================================================= */

static void asr_vocab_free(q4_asr_vocab_t *v) {
    if (!v) return;
    if (v->pieces) {
        for (uint32_t i = 0u; i < v->count; i++) free(v->pieces[i]);
        free(v->pieces);
    }
    v->pieces = NULL;
    v->count  = 0u;
}

static char *decode_piece_utf8(const char *src, size_t len) {
    /* Convert GPT-2 byte-level space (U+0120: 0xC4 0xA0) -> ' ' and U+010A -> '\n' */
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    size_t j = 0u;
    for (size_t i = 0u; i < len; ) {
        const uint8_t b0 = (uint8_t)src[i];
        if (b0 == 0xC4u && i + 1u < len && (uint8_t)src[i + 1u] == 0xA0u) {
            out[j++] = ' ';
            i += 2u;
        } else if (b0 == 0xC4u && i + 1u < len && (uint8_t)src[i + 1u] == 0x8Au) {
            out[j++] = '\n';
            i += 2u;
        } else {
            out[j++] = src[i++];
        }
    }
    out[j] = '\0';
    return out;
}

static size_t parse_json_str_token(const char *p, const char *end, char *dst, size_t cap) {
    /* p points at opening '"'; returns bytes consumed including closing '"' (0 on fail) */
    if (!p || p >= end || *p != '"') return 0u;
    const char *start = p;
    p++;
    size_t n = 0u;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'u' && p + 4 <= end) {
                unsigned int cp = 0u;
                for (int k = 0; k < 4; k++) {
                    char h = p[k];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (unsigned int)(h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (unsigned int)(h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (unsigned int)(h - 'A' + 10);
                }
                p += 4;
                if (cp < 0x80u && n + 1u < cap) {
                    dst[n++] = (char)cp;
                } else if (cp < 0x800u && n + 2u < cap) {
                    dst[n++] = (char)(0xC0u | (cp >> 6));
                    dst[n++] = (char)(0x80u | (cp & 0x3Fu));
                } else if (n + 3u < cap) {
                    dst[n++] = (char)(0xE0u | (cp >> 12));
                    dst[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                    dst[n++] = (char)(0x80u | (cp & 0x3Fu));
                }
                continue;
            }
            if (n + 1u < cap) dst[n++] = c;
        } else {
            if (n + 1u < cap) dst[n++] = *p;
            p++;
        }
    }
    if (p >= end || *p != '"') return 0u;
    dst[n] = '\0';
    return (size_t)((p + 1) - start);
}

static int asr_vocab_load(const uint8_t *buf, size_t len, uint32_t vocab_size, q4_asr_vocab_t *out) {
    memset(out, 0, sizeof(*out));
    if (vocab_size > 1048576u) return Q4_AUD_ERR_FORMAT;
    if (!buf || len == 0u || vocab_size == 0u) return Q4_AUD_OK;

    out->pieces = (char **)calloc(vocab_size, sizeof(char *));
    if (!out->pieces) return Q4_AUD_ERR_OOM;
    out->count = vocab_size;

    const char *p = (const char *)buf;
    const char *end = p + len;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;

    char tmp[512] = {0};
    if (p < end && *p == '[') {
        /* JSON array: ["tok0", "tok1", ...] */
        p++;
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            while (p < end && *p != '"' && *p != ']') p++;
            if (p >= end || *p == ']') break;
            size_t adv = parse_json_str_token(p, end, tmp, sizeof(tmp));
            if (adv == 0u) break;
            out->pieces[id++] = decode_piece_utf8(tmp, strlen(tmp));
            p += adv;
        }
    } else if (p < end && *p == '{') {
        /* JSON object: {"token": id, ...} */
        p++;
        while (p < end) {
            while (p < end && *p != '"' && *p != '}') p++;
            if (p >= end || *p == '}') break;
            size_t adv = parse_json_str_token(p, end, tmp, sizeof(tmp));
            if (adv == 0u) break;
            p += adv;
            while (p < end && *p != ':' && *p != '}') p++;
            if (p >= end || *p == '}') break;
            p++;
            while (p < end && !isdigit((unsigned char)*p) && *p != '}') p++;
            if (p >= end || *p == '}') break;
            unsigned long id = 0UL;
            const char *num_start = p;
            while (p < end && isdigit((unsigned char)*p)) {
                if (id <= (ULONG_MAX - 9UL) / 10UL) {
                    id = id * 10UL + (unsigned long)(*p - '0');
                } else {
                    id = ULONG_MAX;
                }
                p++;
            }
            if (p > num_start) {
                if (id < (unsigned long)vocab_size) {
                    free(out->pieces[id]);
                    out->pieces[id] = decode_piece_utf8(tmp, strlen(tmp));
                }
            } else {
                p++;
            }
        }
    } else {
        /* Newline-delimited UTF-8 token list (one token per line, id = line index) */
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            size_t l = nl ? (size_t)(nl - p) : (size_t)(end - p);
            if (l > 0u && p[l - 1u] == '\r') l--;
            out->pieces[id++] = decode_piece_utf8(p, l);
            if (!nl) break;
            p = nl + 1;
        }
    }
    return Q4_AUD_OK;
}

/* =========================================================================
 * 2. AuT Audio Encoder (Conv2D stem + Bidirectional Transformer + Projector)
 * ========================================================================= */

static int run_conv2d_s2_gelu(const q4_audio_file_t *f,
                              const q4_audio_tensor_entry_t *w_te,
                              const q4_audio_tensor_entry_t *b_te,
                              const float *x_in, /* [C_in, H_in, W_in] */
                              uint32_t C_in, uint32_t H_in, uint32_t W_in,
                              float **out_y,
                              uint32_t *out_C, uint32_t *out_H, uint32_t *out_W) {
    /* w_te shape: [C_out, C_in, kH, kW] */
    if (!w_te || w_te->n_dims != 4u || w_te->dims[1] != C_in) return Q4_AUD_ERR_FORMAT;
    const uint32_t C_out = w_te->dims[0];
    const uint32_t kH    = w_te->dims[2];
    const uint32_t kW    = w_te->dims[3];
    const uint32_t padH  = kH / 2u;
    const uint32_t padW  = kW / 2u;
    const uint32_t H_out = (H_in + 2u * padH - kH) / 2u + 1u;
    const uint32_t W_out = (W_in + 2u * padW - kW) / 2u + 1u;

    const size_t w_elems = (size_t)C_out * C_in * kH * kW;
    float *wf = (float *)malloc(w_elems * sizeof(float));
    float *bf = b_te ? (float *)malloc((size_t)C_out * sizeof(float)) : NULL;
    float *y  = (float *)malloc((size_t)C_out * H_out * W_out * sizeof(float));
    if (!wf || (b_te && !bf) || !y) {
        free(wf); free(bf); free(y);
        return Q4_AUD_ERR_OOM;
    }
    int rc = q4_aud_tensor_to_f32(f, w_te, wf, w_elems);
    if (rc == Q4_AUD_OK && b_te) rc = q4_aud_tensor_to_f32(f, b_te, bf, C_out);
    if (rc != Q4_AUD_OK) { free(wf); free(bf); free(y); return rc; }

    for (uint32_t co = 0u; co < C_out; co++) {
        const float bval = bf ? bf[co] : 0.0f;
        for (uint32_t oh = 0u; oh < H_out; oh++) {
            for (uint32_t ow = 0u; ow < W_out; ow++) {
                double acc = (double)bval;
                for (uint32_t ci = 0u; ci < C_in; ci++) {
                    const float *xc = x_in + (size_t)ci * H_in * W_in;
                    const float *wc = wf + ((size_t)co * C_in + ci) * kH * kW;
                    for (uint32_t kh = 0u; kh < kH; kh++) {
                        int32_t ih = (int32_t)(oh * 2u + kh) - (int32_t)padH;
                        if (ih < 0 || ih >= (int32_t)H_in) continue;
                        for (uint32_t kw = 0u; kw < kW; kw++) {
                            int32_t iw = (int32_t)(ow * 2u + kw) - (int32_t)padW;
                            if (iw < 0 || iw >= (int32_t)W_in) continue;
                            acc += (double)xc[(size_t)ih * W_in + (size_t)iw] *
                                   (double)wc[(size_t)kh * kW + kw];
                        }
                    }
                }
                y[((size_t)co * H_out + oh) * W_out + ow] = (float)acc;
            }
        }
    }
    q4_aud_gelu_inplace(y, (size_t)C_out * H_out * W_out);
    free(wf); free(bf);
    *out_y = y;
    *out_C = C_out;
    *out_H = H_out;
    *out_W = W_out;
    return Q4_AUD_OK;
}

static int load_vec_f32(const q4_audio_file_t *f, const char *name, uint32_t dim, float **out_v) {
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

static int run_aut_encoder(const q4_asr_ctx_t *ctx,
                           const float *mel, /* [n_mel, n_frames] */
                           uint32_t n_frames,
                           float **out_audio_emb, /* [T_enc, dec_hidden] */
                           uint32_t *out_T_enc) {
    const q4_audio_file_t *f = ctx->file;
    const q4_asr_cfg_t *c = &ctx->cfg;
    *out_audio_emb = NULL;
    *out_T_enc = 0u;

    /* 1. Conv2D stem (1..3 stride-2 3x3 convs + GELU) */
    uint32_t cur_C = 1u, cur_H = c->n_mel_bins, cur_W = n_frames;
    float *cur = (float *)malloc((size_t)cur_H * cur_W * sizeof(float));
    if (!cur) return Q4_AUD_ERR_OOM;
    memcpy(cur, mel, (size_t)cur_H * cur_W * sizeof(float));

    for (uint32_t ci = 0u; ci < 3u; ci++) {
        char wn[64], bn[64];
        snprintf(wn, sizeof(wn), "enc.conv%u.weight", ci);
        snprintf(bn, sizeof(bn), "enc.conv%u.bias", ci);
        const q4_audio_tensor_entry_t *w_te = q4_aud_find_tensor(f, wn);
        if (!w_te) break;
        const q4_audio_tensor_entry_t *b_te = q4_aud_find_tensor(f, bn);
        float *nxt = NULL;
        uint32_t nC = 0u, nH = 0u, nW = 0u;
        int rc = run_conv2d_s2_gelu(f, w_te, b_te, cur, cur_C, cur_H, cur_W, &nxt, &nC, &nH, &nW);
        free(cur);
        if (rc != Q4_AUD_OK) return rc;
        cur = nxt; cur_C = nC; cur_H = nH; cur_W = nW;
    }

    /* Transpose [cur_C, cur_H, T_enc] -> [T_enc, cur_C * cur_H] */
    const uint32_t T_enc = cur_W;
    const uint32_t feat_dim = cur_C * cur_H;
    float *flat = (float *)malloc((size_t)T_enc * feat_dim * sizeof(float));
    if (!flat) { free(cur); return Q4_AUD_ERR_OOM; }
    for (uint32_t t = 0u; t < T_enc; t++) {
        float *dst = flat + (size_t)t * feat_dim;
        for (uint32_t ch = 0u; ch < cur_C; ch++) {
            for (uint32_t fr = 0u; fr < cur_H; fr++) {
                dst[(size_t)ch * cur_H + fr] = cur[((size_t)ch * cur_H + fr) * T_enc + t];
            }
        }
    }
    free(cur);

    /* Project flattened conv features to [T_enc, enc_d_model] */
    const uint32_t D = c->enc_d_model;
    float *h = (float *)malloc((size_t)T_enc * D * sizeof(float));
    if (!h) { free(flat); return Q4_AUD_ERR_OOM; }
    const q4_audio_tensor_entry_t *co_w = q4_aud_find_tensor(f, "enc.conv_out.weight");
    const q4_audio_tensor_entry_t *co_b = q4_aud_find_tensor(f, "enc.conv_out.bias");
    if (co_w && co_w->dims[0] == D && co_w->dims[1] == feat_dim) {
        int rc = q4_aud_linear_tensor(f, co_w, co_b, flat, h, T_enc, ctx->n_threads);
        free(flat);
        if (rc != Q4_AUD_OK) { free(h); return rc; }
    } else {
        /* Fallback copy/pad if mini model matches directly */
        memset(h, 0, (size_t)T_enc * D * sizeof(float));
        const uint32_t copy_d = (feat_dim < D) ? feat_dim : D;
        for (uint32_t t = 0u; t < T_enc; t++) {
            memcpy(h + (size_t)t * D, flat + (size_t)t * feat_dim, copy_d * sizeof(float));
        }
        free(flat);
    }

    /* Add sinusoidal positional encoding (Whisper/AuT standard) */
    const uint32_t half_d = D / 2u;
    const double log_ts = (half_d > 1u) ? (log(10000.0) / (double)(half_d - 1u)) : 0.0;
    for (uint32_t t = 0u; t < T_enc; t++) {
        float *ht = h + (size_t)t * D;
        for (uint32_t j = 0u; j < half_d; j++) {
            const double inv = exp(-log_ts * (double)j);
            const double ang = (double)t * inv;
            ht[j]          += (float)sin(ang);
            ht[j + half_d] += (float)cos(ang);
        }
    }

    /* 2. AuT Transformer Encoder Layers (Bidirectional MHA + GELU FFN) */
    const uint32_t nh = (c->enc_heads > 0u && (D % c->enc_heads) == 0u) ? c->enc_heads : 1u;
    const uint32_t hd = D / nh;
    const uint32_t ffn = c->enc_ffn;
    float *h_norm = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *Q      = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *K      = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *V      = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *O      = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *proj   = (float *)malloc((size_t)T_enc * D * sizeof(float));
    float *ff_buf = (float *)malloc((size_t)T_enc * ffn * sizeof(float));
    float *scores = (float *)malloc((size_t)T_enc * sizeof(float));
    if (!h_norm || !Q || !K || !V || !O || !proj || !ff_buf || !scores) {
        free(h); free(h_norm); free(Q); free(K); free(V); free(O); free(proj); free(ff_buf); free(scores);
        return Q4_AUD_ERR_OOM;
    }

    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->enc_layers && rc == Q4_AUD_OK; l++) {
        char n_ln1w[64], n_ln1b[64], n_qw[64], n_qb[64], n_kw[64], n_kb[64], n_vw[64], n_vb[64];
        char n_ow[64], n_ob[64], n_ln2w[64], n_ln2b[64], n_f1w[64], n_f1b[64], n_f2w[64], n_f2b[64];
        snprintf(n_ln1w, sizeof(n_ln1w), "enc.layers.%u.ln1.weight", l);
        snprintf(n_ln1b, sizeof(n_ln1b), "enc.layers.%u.ln1.bias", l);
        snprintf(n_qw,   sizeof(n_qw),   "enc.layers.%u.q_proj.weight", l);
        snprintf(n_qb,   sizeof(n_qb),   "enc.layers.%u.q_proj.bias", l);
        snprintf(n_kw,   sizeof(n_kw),   "enc.layers.%u.k_proj.weight", l);
        snprintf(n_kb,   sizeof(n_kb),   "enc.layers.%u.k_proj.bias", l);
        snprintf(n_vw,   sizeof(n_vw),   "enc.layers.%u.v_proj.weight", l);
        snprintf(n_vb,   sizeof(n_vb),   "enc.layers.%u.v_proj.bias", l);
        snprintf(n_ow,   sizeof(n_ow),   "enc.layers.%u.o_proj.weight", l);
        snprintf(n_ob,   sizeof(n_ob),   "enc.layers.%u.o_proj.bias", l);
        snprintf(n_ln2w, sizeof(n_ln2w), "enc.layers.%u.ln2.weight", l);
        snprintf(n_ln2b, sizeof(n_ln2b), "enc.layers.%u.ln2.bias", l);
        snprintf(n_f1w,  sizeof(n_f1w),  "enc.layers.%u.fc1.weight", l);
        snprintf(n_f1b,  sizeof(n_f1b),  "enc.layers.%u.fc1.bias", l);
        snprintf(n_f2w,  sizeof(n_f2w),  "enc.layers.%u.fc2.weight", l);
        snprintf(n_f2b,  sizeof(n_f2b),  "enc.layers.%u.fc2.bias", l);

        float *ln1w = NULL, *ln1b = NULL, *ln2w = NULL, *ln2b = NULL;
        (void)load_vec_f32(f, n_ln1w, D, &ln1w);
        (void)load_vec_f32(f, n_ln1b, D, &ln1b);
        q4_aud_layernorm(h, ln1w, ln1b, h_norm, T_enc, D, 1e-5f);
        free(ln1w); free(ln1b);

        const q4_audio_tensor_entry_t *qw = q4_aud_find_tensor(f, n_qw);
        const q4_audio_tensor_entry_t *kw = q4_aud_find_tensor(f, n_kw);
        const q4_audio_tensor_entry_t *vw = q4_aud_find_tensor(f, n_vw);
        const q4_audio_tensor_entry_t *ow = q4_aud_find_tensor(f, n_ow);
        if (!qw || !kw || !vw || !ow) { rc = Q4_AUD_ERR_NOTFOUND; break; }
        rc = q4_aud_linear_tensor(f, qw, q4_aud_find_tensor(f, n_qb), h_norm, Q, T_enc, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, kw, q4_aud_find_tensor(f, n_kb), h_norm, K, T_enc, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, vw, q4_aud_find_tensor(f, n_vb), h_norm, V, T_enc, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        /* Multi-head bidirectional self-attention */
        const float scale = 1.0f / sqrtf((float)hd);
        for (uint32_t head = 0u; head < nh; head++) {
            for (uint32_t qi = 0u; qi < T_enc; qi++) {
                const float *qh = Q + (size_t)qi * D + (size_t)head * hd;
                for (uint32_t ki = 0u; ki < T_enc; ki++) {
                    const float *kh = K + (size_t)ki * D + (size_t)head * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kh[d];
                    scores[ki] = dot * scale;
                }
                q4_aud_softmax_inplace(scores, T_enc);
                float *oh = O + (size_t)qi * D + (size_t)head * hd;
                memset(oh, 0, hd * sizeof(float));
                for (uint32_t ki = 0u; ki < T_enc; ki++) {
                    const float w = scores[ki];
                    const float *vh = V + (size_t)ki * D + (size_t)head * hd;
                    for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vh[d];
                }
            }
        }
        rc = q4_aud_linear_tensor(f, ow, q4_aud_find_tensor(f, n_ob), O, proj, T_enc, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (size_t i = 0u; i < (size_t)T_enc * D; i++) h[i] += proj[i];

        (void)load_vec_f32(f, n_ln2w, D, &ln2w);
        (void)load_vec_f32(f, n_ln2b, D, &ln2b);
        q4_aud_layernorm(h, ln2w, ln2b, h_norm, T_enc, D, 1e-5f);
        free(ln2w); free(ln2b);

        const q4_audio_tensor_entry_t *f1w = q4_aud_find_tensor(f, n_f1w);
        const q4_audio_tensor_entry_t *f2w = q4_aud_find_tensor(f, n_f2w);
        if (!f1w || !f2w) { rc = Q4_AUD_ERR_NOTFOUND; break; }
        rc = q4_aud_linear_tensor(f, f1w, q4_aud_find_tensor(f, n_f1b), h_norm, ff_buf, T_enc, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        q4_aud_gelu_inplace(ff_buf, (size_t)T_enc * ffn);
        rc = q4_aud_linear_tensor(f, f2w, q4_aud_find_tensor(f, n_f2b), ff_buf, proj, T_enc, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (size_t i = 0u; i < (size_t)T_enc * D; i++) h[i] += proj[i];
    }

    free(Q); free(K); free(V); free(O); free(proj); free(ff_buf); free(scores);
    if (rc != Q4_AUD_OK) { free(h); free(h_norm); return rc; }

    /* 3. Post-LayerNorm + Audio-to-LLM Projector -> [T_enc, dec_hidden] */
    float *lnpw = NULL, *lnpb = NULL;
    (void)load_vec_f32(f, "enc.ln_post.weight", D, &lnpw);
    (void)load_vec_f32(f, "enc.ln_post.bias", D, &lnpb);
    q4_aud_layernorm(h, lnpw, lnpb, h_norm, T_enc, D, 1e-5f);
    free(lnpw); free(lnpb);
    free(h);

    const uint32_t Hdec = c->dec_hidden;
    float *out = (float *)malloc((size_t)T_enc * Hdec * sizeof(float));
    if (!out) { free(h_norm); return Q4_AUD_ERR_OOM; }

    const q4_audio_tensor_entry_t *p1w = q4_aud_find_tensor(f, "enc.proj1.weight");
    const q4_audio_tensor_entry_t *p2w = q4_aud_find_tensor(f, "enc.proj2.weight");
    const q4_audio_tensor_entry_t *pw  = q4_aud_find_tensor(f, "enc.proj.weight");
    if (p1w && p2w) {
        const uint32_t mid = p1w->dims[0];
        float *pm = (float *)malloc((size_t)T_enc * mid * sizeof(float));
        if (!pm) { free(h_norm); free(out); return Q4_AUD_ERR_OOM; }
        rc = q4_aud_linear_tensor(f, p1w, q4_aud_find_tensor(f, "enc.proj1.bias"), h_norm, pm, T_enc, ctx->n_threads);
        if (rc == Q4_AUD_OK) {
            q4_aud_gelu_inplace(pm, (size_t)T_enc * mid);
            rc = q4_aud_linear_tensor(f, p2w, q4_aud_find_tensor(f, "enc.proj2.bias"), pm, out, T_enc, ctx->n_threads);
        }
        free(pm);
    } else if (pw) {
        rc = q4_aud_linear_tensor(f, pw, q4_aud_find_tensor(f, "enc.proj.bias"), h_norm, out, T_enc, ctx->n_threads);
    } else {
        memset(out, 0, (size_t)T_enc * Hdec * sizeof(float));
        const uint32_t cd = (D < Hdec) ? D : Hdec;
        for (uint32_t t = 0u; t < T_enc; t++) memcpy(out + (size_t)t * Hdec, h_norm + (size_t)t * D, cd * sizeof(float));
    }
    free(h_norm);
    if (rc != Q4_AUD_OK) { free(out); return rc; }

    *out_audio_emb = out;
    *out_T_enc     = T_enc;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 3. Qwen3-0.6B Causal GQA + RoPE + SwiGLU KV-Cached Decoder
 * ========================================================================= */

typedef struct q3_kv_cache_s {
    float   *k; /* [n_layers, max_seq, n_kv_heads * head_dim] */
    float   *v;
    uint32_t n_layers;
    uint32_t max_seq;
    uint32_t kv_dim;
    uint32_t cur_len;
} q3_kv_cache_t;

static int q3_decoder_step(const q4_asr_ctx_t *ctx,
                           q3_kv_cache_t *kv,
                           float *x_hidden, /* [dec_hidden] in-place updated */
                           uint32_t pos) {
    const q4_audio_file_t *f = ctx->file;
    const q4_asr_cfg_t *c = &ctx->cfg;
    const uint32_t H    = c->dec_hidden;
    const uint32_t I    = c->dec_inter;
    const uint32_t nq   = c->dec_heads;
    const uint32_t nkv  = c->dec_kv_heads;
    const uint32_t hd   = c->dec_head_dim;
    const uint32_t qdim = nq * hd;
    const uint32_t kdim = nkv * hd;
    const uint32_t grp  = (nkv > 0u) ? (nq / nkv) : 1u;

    float *xn   = (float *)malloc((size_t)H * sizeof(float));
    float *q    = (float *)malloc((size_t)qdim * sizeof(float));
    float *k    = (float *)malloc((size_t)kdim * sizeof(float));
    float *v    = (float *)malloc((size_t)kdim * sizeof(float));
    float *attn = (float *)malloc((size_t)qdim * sizeof(float));
    float *proj = (float *)malloc((size_t)H * sizeof(float));
    float *gate = (float *)malloc((size_t)I * sizeof(float));
    float *up   = (float *)malloc((size_t)I * sizeof(float));
    float *sc   = (float *)malloc((size_t)(pos + 1u) * sizeof(float));
    if (!xn || !q || !k || !v || !attn || !proj || !gate || !up || !sc) {
        free(xn); free(q); free(k); free(v); free(attn); free(proj); free(gate); free(up); free(sc);
        return Q4_AUD_ERR_OOM;
    }

    int rc = Q4_AUD_OK;
    const float inv_sqrt_hd = 1.0f / sqrtf((float)hd);

    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        char nm[64];
        float *in_norm = NULL, *post_norm = NULL, *qn_w = NULL, *kn_w = NULL;

        snprintf(nm, sizeof(nm), "dec.layers.%u.input_norm.weight", l);
        (void)load_vec_f32(f, nm, H, &in_norm);
        q4_aud_rmsnorm(x_hidden, in_norm, xn, 1u, H, c->rms_eps);
        free(in_norm);

        snprintf(nm, sizeof(nm), "dec.layers.%u.q_proj.weight", l);
        const q4_audio_tensor_entry_t *qw = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "dec.layers.%u.k_proj.weight", l);
        const q4_audio_tensor_entry_t *kw = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "dec.layers.%u.v_proj.weight", l);
        const q4_audio_tensor_entry_t *vw = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "dec.layers.%u.o_proj.weight", l);
        const q4_audio_tensor_entry_t *ow = q4_aud_find_tensor(f, nm);
        if (!qw || !kw || !vw || !ow) { rc = Q4_AUD_ERR_NOTFOUND; break; }

        rc = q4_aud_linear_tensor(f, qw, NULL, xn, q, 1u, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, kw, NULL, xn, k, 1u, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, vw, NULL, xn, v, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        /* Qwen3 optional per-head q_norm & k_norm RMSNorm */
        snprintf(nm, sizeof(nm), "dec.layers.%u.q_norm.weight", l);
        if (load_vec_f32(f, nm, hd, &qn_w) == Q4_AUD_OK) {
            q4_aud_rmsnorm(q, qn_w, q, nq, hd, c->rms_eps);
            free(qn_w);
        }
        snprintf(nm, sizeof(nm), "dec.layers.%u.k_norm.weight", l);
        if (load_vec_f32(f, nm, hd, &kn_w) == Q4_AUD_OK) {
            q4_aud_rmsnorm(k, kn_w, k, nkv, hd, c->rms_eps);
            free(kn_w);
        }

        q4_aud_apply_rope_neox(q, 1u, pos, nq, hd, c->rope_theta);
        q4_aud_apply_rope_neox(k, 1u, pos, nkv, hd, c->rope_theta);

        /* Append K, V to KV cache at position pos */
        const size_t layer_stride = (size_t)kv->max_seq * kdim;
        float *k_layer = kv->k + (size_t)l * layer_stride;
        float *v_layer = kv->v + (size_t)l * layer_stride;
        memcpy(k_layer + (size_t)pos * kdim, k, kdim * sizeof(float));
        memcpy(v_layer + (size_t)pos * kdim, v, kdim * sizeof(float));

        /* Causal GQA over 0..pos */
        const uint32_t seq_len = pos + 1u;
        for (uint32_t h = 0u; h < nq; h++) {
            const uint32_t kvh = (grp > 0u) ? (h / grp) : 0u;
            const float *qh = q + (size_t)h * hd;
            for (uint32_t t = 0u; t < seq_len; t++) {
                const float *kt = k_layer + (size_t)t * kdim + (size_t)kvh * hd;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kt[d];
                sc[t] = dot * inv_sqrt_hd;
            }
            q4_aud_softmax_inplace(sc, seq_len);
            float *oh = attn + (size_t)h * hd;
            memset(oh, 0, hd * sizeof(float));
            for (uint32_t t = 0u; t < seq_len; t++) {
                const float w = sc[t];
                const float *vt = v_layer + (size_t)t * kdim + (size_t)kvh * hd;
                for (uint32_t d = 0u; d < hd; d++) oh[d] += w * vt[d];
            }
        }
        rc = q4_aud_linear_tensor(f, ow, NULL, attn, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t d = 0u; d < H; d++) x_hidden[d] += proj[d];

        /* Post-RMSNorm + SwiGLU FFN */
        snprintf(nm, sizeof(nm), "dec.layers.%u.post_norm.weight", l);
        (void)load_vec_f32(f, nm, H, &post_norm);
        q4_aud_rmsnorm(x_hidden, post_norm, xn, 1u, H, c->rms_eps);
        free(post_norm);

        snprintf(nm, sizeof(nm), "dec.layers.%u.gate_proj.weight", l);
        const q4_audio_tensor_entry_t *gw = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "dec.layers.%u.up_proj.weight", l);
        const q4_audio_tensor_entry_t *uw = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "dec.layers.%u.down_proj.weight", l);
        const q4_audio_tensor_entry_t *dw = q4_aud_find_tensor(f, nm);
        if (!gw || !uw || !dw) { rc = Q4_AUD_ERR_NOTFOUND; break; }

        rc = q4_aud_linear_tensor(f, gw, NULL, xn, gate, 1u, ctx->n_threads);
        if (rc == Q4_AUD_OK) rc = q4_aud_linear_tensor(f, uw, NULL, xn, up, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        q4_aud_silu_inplace(gate, I);
        for (uint32_t d = 0u; d < I; d++) gate[d] *= up[d];
        rc = q4_aud_linear_tensor(f, dw, NULL, gate, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        for (uint32_t d = 0u; d < H; d++) x_hidden[d] += proj[d];
    }

    free(xn); free(q); free(k); free(v); free(attn); free(proj); free(gate); free(up); free(sc);
    return rc;
}

static void detect_bilingual_lang(const char *utf8, const char *hint, char out_lang[16]) {
    size_t ar = 0u, lat = 0u;
    if (utf8) {
        const uint8_t *p = (const uint8_t *)utf8;
        while (*p) {
            if (*p < 0x80u) {
                if ((*p >= 'A' && *p <= 'Z') || (*p >= 'a' && *p <= 'z')) lat++;
                p++;
            } else if ((*p & 0xE0u) == 0xC0u && p[1] != 0u) {
                uint32_t cp = (((uint32_t)(p[0] & 0x1Fu)) << 6) | (uint32_t)(p[1] & 0x3Fu);
                if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu)) ar++;
                p += 2;
            } else if ((*p & 0xF0u) == 0xE0u && p[1] != 0u && p[2] != 0u) {
                p += 3;
            } else if ((*p & 0xF8u) == 0xF0u && p[1] != 0u && p[2] != 0u && p[3] != 0u) {
                p += 4;
            } else {
                p++;
            }
        }
    }
    if (ar > 0u && lat > 0u) {
        snprintf(out_lang, 16u, "ar-en");
    } else if (ar > 0u) {
        snprintf(out_lang, 16u, "ar");
    } else if (lat > 0u) {
        snprintf(out_lang, 16u, "en");
    } else if (hint && hint[0] && strcmp(hint, "auto") != 0) {
        size_t n = 0u;
        for (const char *hp = hint; *hp && *hp != ',' && n < 15u; hp++) {
            const unsigned char ch = (unsigned char)*hp;
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
                out_lang[n++] = (char)ch;
            } else {
                break;
            }
        }
        out_lang[n] = '\0';
        if (n == 0u) snprintf(out_lang, 16u, "auto");
    } else {
        snprintf(out_lang, 16u, "auto");
    }
}

/* =========================================================================
 * 4. Public Qwen3-ASR Open / Transcribe / Close API
 * ========================================================================= */

int q4_asr_open(const char *q4aud_path, bool verify_sha256, int n_threads,
                q4_asr_ctx_t **out_ctx, char *err_buf, size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!q4aud_path || !out_ctx) return Q4_AUD_ERR_ARG;

    q4_audio_file_t *f = NULL;
    int rc = q4_aud_file_open(q4aud_path, verify_sha256, &f, err_buf, err_cap);
    if (rc != Q4_AUD_OK) return rc;
    if (f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_QWEN3_ASR_06B &&
        f->hdr.model_kind != (uint32_t)Q4_AUD_MODEL_COHERE_ASR2) {
        q4_aud_file_close(f);
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_asr_open: expected ASR model_kind=1 (Qwen3) or 3 (Cohere2)");
        }
        return Q4_AUD_ERR_FORMAT;
    }

    q4_asr_ctx_t *ctx = (q4_asr_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) { q4_aud_file_close(f); return Q4_AUD_ERR_OOM; }
    ctx->model_kind = f->hdr.model_kind;
    ctx->file       = f;
    ctx->n_threads  = (n_threads > 0) ? n_threads : 4;

    if (f->hdr.model_kind == (uint32_t)Q4_AUD_MODEL_COHERE_ASR2) {
        ctx->cfg.sample_rate = f->hdr.sample_rate ? f->hdr.sample_rate : 16000u;
        rc = q4_asr_cohere2_open_from_file(f, ctx->n_threads, &ctx->cohere2, err_buf, err_cap);
        if (rc != Q4_AUD_OK) {
            ctx->file = NULL; /* cohere2_open_from_file leaves ownership on failure? clean up below */
            q4_aud_file_close(f);
            free(ctx);
            return rc;
        }
        *out_ctx = ctx;
        return Q4_AUD_OK;
    }

    /* Populate canonical Qwen3-ASR-0.6B defaults, overridden by meta_json & tensor shapes */
    q4_asr_cfg_t *c = &ctx->cfg;
    c->sample_rate    = f->hdr.sample_rate ? f->hdr.sample_rate : 16000u;
    c->n_mel_bins     = f->hdr.n_mel_bins  ? f->hdr.n_mel_bins  : 128u;
    c->n_fft          = f->hdr.n_fft       ? f->hdr.n_fft       : 400u;
    c->hop_length     = f->hdr.hop_length  ? f->hdr.hop_length  : 160u;
    c->enc_layers     = 18u;
    c->enc_d_model    = 896u;
    c->enc_heads      = 14u;
    c->enc_ffn        = 3584u;
    c->dec_layers     = 28u;
    c->dec_hidden     = 1024u;
    c->dec_inter      = 3072u;
    c->dec_heads      = 16u;
    c->dec_kv_heads   = 8u;
    c->dec_head_dim   = 128u;
    c->vocab_size     = 151936u;
    c->rope_theta     = 1000000.0f;
    c->rms_eps        = 1e-6f;
    c->bos_id         = 1u;
    c->eos_id         = 2u;
    c->max_new_tokens = 256u;

    if (f->meta_json) {
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_layers",     &c->enc_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_d_model",    &c->enc_d_model);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_heads",      &c->enc_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_ffn",        &c->enc_ffn);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_layers",     &c->dec_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_hidden",     &c->dec_hidden);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_inter",      &c->dec_inter);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_heads",      &c->dec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_kv_heads",   &c->dec_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_head_dim",   &c->dec_head_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocab_size",     &c->vocab_size);
        (void)q4_aud_meta_get_f32(f->meta_json, "rope_theta",     &c->rope_theta);
        (void)q4_aud_meta_get_f32(f->meta_json, "rms_eps",        &c->rms_eps);
        (void)q4_aud_meta_get_u32(f->meta_json, "bos_id",         &c->bos_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "eos_id",         &c->eos_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "max_new_tokens", &c->max_new_tokens);
    }

    const q4_audio_tensor_entry_t *emb = q4_aud_find_tensor(f, "dec.embed_tokens.weight");
    if (emb && emb->n_dims >= 2u) {
        c->vocab_size = emb->dims[0];
        c->dec_hidden = emb->dims[1];
    }
    if (c->vocab_size > 1048576u || c->enc_layers > 256u || c->dec_layers > 256u ||
        c->n_fft > 65536u || c->n_mel_bins > 4096u || c->hop_length > 65536u) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "q4_asr_open: invalid model dimensions");
        q4_asr_close(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    if (c->dec_heads == 0u) c->dec_heads = 1u;
    if (c->dec_kv_heads == 0u || c->dec_kv_heads > c->dec_heads) c->dec_kv_heads = c->dec_heads;
    if (c->dec_head_dim == 0u) c->dec_head_dim = c->dec_hidden / c->dec_heads;

    rc = asr_vocab_load(f->vocab_buf, f->vocab_len, c->vocab_size, &ctx->vocab);
    if (rc != Q4_AUD_OK) {
        q4_asr_close(ctx);
        return rc;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

void q4_asr_close(q4_asr_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->cohere2) {
        q4_asr_cohere2_close(ctx->cohere2);
        ctx->cohere2 = NULL;
        ctx->file    = NULL; /* closed by cohere2_close */
    } else {
        asr_vocab_free(&ctx->vocab);
        q4_aud_file_close(ctx->file);
    }
    free(ctx);
}

const char *q4_asr_model_name(const q4_asr_ctx_t *ctx) {
    if (!ctx) return "Cohere-Transcribe-2.0-Nano";
    if (ctx->cohere2) return q4_asr_cohere2_model_name(ctx->cohere2);
    return "Qwen3-ASR-0.6B";
}

bool q4_asr_get_cohere2_geom(const q4_asr_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom) {
    if (!ctx || !ctx->cohere2 || !out_geom) return false;
    return q4_asr_cohere2_get_geom(ctx->cohere2, out_geom);
}

void q4_asr_result_free(q4_asr_result_t *res) {
    if (!res) return;
    free(res->text);
    if (res->segments) {
        for (uint32_t i = 0u; i < res->n_segments; i++) {
            free(res->segments[i].text);
        }
        free(res->segments);
    }
    memset(res, 0, sizeof(*res));
}

static uint32_t asr_cdf_mass_to_ms(const double *cdf,
                                   size_t n_frames,
                                   uint32_t dur_ms,
                                   double target_mass,
                                   bool is_end) {
    if (n_frames == 0u || dur_ms == 0u) return 0u;
    const double total = cdf[n_frames];
    if (total <= 1e-12) return is_end ? dur_ms : 0u;

    if (!is_end && target_mass <= 1e-12) {
        for (size_t f = 0u; f < n_frames; f++) {
            if (cdf[f + 1u] > cdf[f] + 1e-12) {
                uint32_t ms = (uint32_t)llround(((double)f / (double)n_frames) * (double)dur_ms);
                return (ms <= dur_ms) ? ms : dur_ms;
            }
        }
        return 0u;
    }
    if (is_end && target_mass >= total - 1e-12) {
        for (size_t f = n_frames; f > 0u; f--) {
            if (cdf[f] > cdf[f - 1u] + 1e-12) {
                uint32_t ms = (uint32_t)llround(((double)f / (double)n_frames) * (double)dur_ms);
                return (ms <= dur_ms) ? ms : dur_ms;
            }
        }
        return dur_ms;
    }

    for (size_t f = 0u; f < n_frames; f++) {
        const double dm = cdf[f + 1u] - cdf[f];
        if (dm <= 1e-12) continue;
        if (target_mass <= cdf[f + 1u] + 1e-12) {
            double sub = (target_mass - cdf[f]) / dm;
            if (sub < 0.0) sub = 0.0;
            if (sub > 1.0) sub = 1.0;
            uint32_t ms = (uint32_t)llround((((double)f + sub) / (double)n_frames) * (double)dur_ms);
            return (ms <= dur_ms) ? ms : dur_ms;
        }
    }
    return dur_ms;
}

static uint32_t asr_count_utf8_codepoints(const char *s, size_t len) {
    uint32_t cp = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (((uint8_t)s[i] & 0xC0u) != 0x80u) cp++;
    }
    return (cp > 0u) ? cp : 1u;
}

int q4_asr_build_vad_segments(const float *pcm,
                              size_t n_samples,
                              uint32_t sample_rate,
                              uint32_t offset_ms,
                              const char *text,
                              q4_asr_segment_t **out_segments,
                              uint32_t *out_n_segments) {
    if (!out_segments || !out_n_segments) return Q4_AUD_ERR_ARG;
    *out_segments   = NULL;
    *out_n_segments = 0u;
    if (!text || !text[0] || !pcm || n_samples == 0u || sample_rate < 4000u) {
        return Q4_AUD_OK;
    }

    /* Pass 1: count whitespace-delimited UTF-8 words */
    uint32_t n_words = 0u;
    for (const char *p = text; *p; ) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        n_words++;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
    }
    if (n_words == 0u) return Q4_AUD_OK;

    q4_asr_segment_t *segs = (q4_asr_segment_t *)calloc(n_words, sizeof(*segs));
    double *word_w = (double *)malloc((size_t)n_words * sizeof(double));
    if (!segs || !word_w) {
        free(segs); free(word_w);
        return Q4_AUD_ERR_OOM;
    }

    /* Pass 2: extract UTF-8 word texts and codepoint weights */
    double total_w = 0.0;
    uint32_t wi = 0u;
    for (const char *p = text; *p && wi < n_words; ) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
        if (!*p) break;
        const char *ws = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') p++;
        const size_t wlen = (size_t)(p - ws);
        segs[wi].text = (char *)malloc(wlen + 1u);
        if (!segs[wi].text) {
            for (uint32_t k = 0u; k < wi; k++) free(segs[k].text);
            free(segs); free(word_w);
            return Q4_AUD_ERR_OOM;
        }
        memcpy(segs[wi].text, ws, wlen);
        segs[wi].text[wlen] = '\0';
        word_w[wi] = (double)asr_count_utf8_codepoints(ws, wlen);
        total_w += word_w[wi];
        wi++;
    }

    const uint32_t dur_ms = (uint32_t)llround(((double)n_samples * 1000.0) / (double)sample_rate);
    size_t hop = (size_t)(sample_rate / 50u); /* 20 ms frame */
    if (hop == 0u) hop = 1u;
    if (hop > 4096u) hop = 4096u;
    const size_t n_frames = (n_samples + hop - 1u) / hop;

    float  *rms_buf = (float  *)malloc(n_frames * sizeof(float));
    float  *vad_buf = (float  *)malloc(n_frames * sizeof(float));
    float  *act_buf = (float  *)malloc(n_frames * sizeof(float));
    double *cdf     = (double *)malloc((n_frames + 1u) * sizeof(double));
    if (!rms_buf || !vad_buf || !act_buf || !cdf) {
        free(rms_buf); free(vad_buf); free(act_buf); free(cdf);
        for (uint32_t k = 0u; k < n_words; k++) free(segs[k].text);
        free(segs); free(word_w);
        return Q4_AUD_ERR_OOM;
    }

    q4_aud_vad_state_t vad;
    q4_vad_init(&vad);
    int16_t f16[4096];
    float max_rms = 0.0f;

    for (size_t f = 0u; f < n_frames; f++) {
        const size_t s0   = f * hop;
        const size_t flen = (s0 + hop <= n_samples) ? hop : (n_samples - s0);
        double sum_sq = 0.0;
        for (size_t i = 0u; i < flen; i++) {
            float v = pcm[s0 + i];
            if (!isfinite(v)) v = 0.0f;
            sum_sq += (double)v * (double)v;
            if (v < -1.0f) v = -1.0f;
            if (v >  1.0f) v =  1.0f;
            f16[i] = (int16_t)lrintf(v * 32767.0f);
        }
        const float rms = (flen > 0u) ? (float)sqrt(sum_sq / (double)flen) : 0.0f;
        rms_buf[f] = rms;
        if (rms > max_rms) max_rms = rms;
        vad_buf[f] = q4_vad_step(&vad, f16, flen, sample_rate);
    }

    cdf[0] = 0.0;
    for (size_t f = 0u; f < n_frames; f++) {
        const float e_norm = (max_rms > 1e-5f) ? fminf(1.0f, rms_buf[f] / max_rms) : 0.0f;
        const float a = (vad_buf[f] > e_norm) ? vad_buf[f] : e_norm;
        act_buf[f] = a;
        /* Require actual acoustic energy (e_norm >= 0.08) so VAD hangover tail does not bleed into trailing silence */
        const bool is_active = (e_norm >= 0.18f) || (e_norm >= 0.08f && vad_buf[f] >= 0.35f);
        const double w = is_active ? (0.25 + 0.75 * (double)a) : 0.0;
        cdf[f + 1u] = cdf[f] + w;
    }

    bool has_speech_mass = (cdf[n_frames] > 1e-6);
    if (!has_speech_mass) {
        for (size_t f = 0u; f < n_frames; f++) cdf[f + 1u] = (double)(f + 1u);
    }
    const double total_mass = cdf[n_frames];

    double cum_w = 0.0;
    uint32_t prev_end = 0u;
    for (uint32_t k = 0u; k < n_words; k++) {
        const double m0 = (total_w > 0.0) ? ((cum_w / total_w) * total_mass) : 0.0;
        cum_w += word_w[k];
        const double m1 = (total_w > 0.0) ? ((cum_w / total_w) * total_mass) : total_mass;

        uint32_t s_ms = asr_cdf_mass_to_ms(cdf, n_frames, dur_ms, m0, false);
        uint32_t e_ms = asr_cdf_mass_to_ms(cdf, n_frames, dur_ms, m1, true);
        if (s_ms < prev_end) s_ms = prev_end;
        if (s_ms > dur_ms)   s_ms = dur_ms;
        if (e_ms < s_ms)     e_ms = s_ms;
        if (e_ms > dur_ms)   e_ms = dur_ms;
        prev_end = e_ms;

        /* Mean activity inside [s_ms, e_ms] -> bounded confidence [0.50 .. 0.95] */
        size_t f0 = (dur_ms > 0u) ? (size_t)(((uint64_t)s_ms * (uint64_t)n_frames) / (uint64_t)dur_ms) : 0u;
        size_t f1 = (dur_ms > 0u) ? (size_t)(((uint64_t)e_ms * (uint64_t)n_frames + (uint64_t)dur_ms - 1u) / (uint64_t)dur_ms) : n_frames;
        if (f0 >= n_frames) f0 = n_frames - 1u;
        if (f1 <= f0)       f1 = f0 + 1u;
        if (f1 > n_frames)  f1 = n_frames;
        double a_sum = 0.0;
        for (size_t f = f0; f < f1; f++) a_sum += (double)act_buf[f];
        float mean_a = (float)(a_sum / (double)(f1 - f0));
        if (mean_a < 0.0f) mean_a = 0.0f;
        if (mean_a > 1.0f) mean_a = 1.0f;
        float conf = has_speech_mass ? (0.55f + 0.40f * mean_a) : 0.50f;
        if (conf > 1.0f) conf = 1.0f;

        segs[k].start_ms = offset_ms + s_ms;
        segs[k].end_ms   = offset_ms + e_ms;
        segs[k].conf     = conf;
    }

    free(rms_buf); free(vad_buf); free(act_buf); free(cdf); free(word_w);
    *out_segments   = segs;
    *out_n_segments = n_words;
    return Q4_AUD_OK;
}

static int asr_transcribe_f32_core(q4_asr_ctx_t *ctx,
                                   float *pcm_in_owned, /* freed by this function */
                                   size_t n_in,
                                   uint32_t sr_in,
                                   const char *lang_hint_opt,
                                   uint64_t t0,
                                   q4_asr_result_t *out_res) {
    const q4_asr_cfg_t *c = &ctx->cfg;
    for (size_t i = 0u; i < n_in; i++) {
        if (!isfinite(pcm_in_owned[i])) pcm_in_owned[i] = 0.0f;
    }
    float *pcm16k = pcm_in_owned;
    size_t n16k   = n_in;
    int rc = Q4_AUD_OK;

    if (sr_in != c->sample_rate) {
        float *rs = NULL;
        size_t rn = 0u;
        rc = q4_aud_resample_linear(pcm_in_owned, n_in, sr_in, c->sample_rate, &rs, &rn);
        free(pcm_in_owned);
        if (rc != Q4_AUD_OK) return rc;
        pcm16k = rs;
        n16k   = rn;
    }
    if (ctx->cohere2) {
        rc = q4_asr_cohere2_transcribe_f32(ctx->cohere2, pcm16k, n16k, lang_hint_opt, t0, out_res);
        free(pcm16k);
        return rc;
    }
    const double audio_sec = (double)n16k / (double)c->sample_rate;

    /* 2. 128-bin Whisper/Qwen3 log-Mel spectrogram */
    float *mel = NULL;
    uint32_t n_frames = 0u;
    rc = q4_aud_mel_whisper_128(pcm16k, n16k, c->sample_rate, c->n_fft, c->hop_length,
                                c->n_mel_bins, &mel, &n_frames);
    if (rc != Q4_AUD_OK) { free(pcm16k); return rc; }

    /* 3. AuT Audio Encoder -> [T_enc, dec_hidden] */
    float *audio_emb = NULL;
    uint32_t T_enc = 0u;
    rc = run_aut_encoder(ctx, mel, n_frames, &audio_emb, &T_enc);
    free(mel);
    if (rc != Q4_AUD_OK) { free(pcm16k); return rc; }

    /* 4. Qwen3 Causal GQA KV-Cached Decode */
    const uint32_t max_new = (c->max_new_tokens > 0u && c->max_new_tokens <= 1024u) ? c->max_new_tokens : 128u;
    const uint32_t max_seq = T_enc + 1u + max_new;
    const uint32_t kv_dim  = c->dec_kv_heads * c->dec_head_dim;

    q3_kv_cache_t kv;
    memset(&kv, 0, sizeof(kv));
    kv.n_layers = c->dec_layers;
    kv.max_seq  = max_seq;
    kv.kv_dim   = kv_dim;
    kv.k = (float *)calloc((size_t)kv.n_layers * max_seq * kv_dim, sizeof(float));
    kv.v = (float *)calloc((size_t)kv.n_layers * max_seq * kv_dim, sizeof(float));

    float *h_cur    = (float *)malloc((size_t)c->dec_hidden * sizeof(float));
    float *h_norm   = (float *)malloc((size_t)c->dec_hidden * sizeof(float));
    float *logits   = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    float *fnorm_w  = NULL;
    uint32_t *out_ids = (uint32_t *)malloc((size_t)max_new * sizeof(uint32_t));
    if (!kv.k || !kv.v || !h_cur || !h_norm || !logits || !out_ids) {
        free(pcm16k); free(audio_emb); free(kv.k); free(kv.v); free(h_cur); free(h_norm); free(logits); free(out_ids);
        return Q4_AUD_ERR_OOM;
    }

    const q4_audio_tensor_entry_t *emb_te = q4_aud_find_tensor(ctx->file, "dec.embed_tokens.weight");
    const q4_audio_tensor_entry_t *lm_te  = q4_aud_find_tensor(ctx->file, "dec.lm_head.weight");
    if (!lm_te) lm_te = emb_te;
    (void)load_vec_f32(ctx->file, "dec.norm.weight", c->dec_hidden, &fnorm_w);

    if (!emb_te || !lm_te) {
        free(pcm16k); free(fnorm_w); free(audio_emb); free(kv.k); free(kv.v);
        free(h_cur); free(h_norm); free(logits); free(out_ids);
        return Q4_AUD_ERR_NOTFOUND;
    }

    /* Prefill audio encoder frames into decoder KV cache */
    uint32_t pos = 0u;
    for (uint32_t t = 0u; t < T_enc && rc == Q4_AUD_OK; t++) {
        memcpy(h_cur, audio_emb + (size_t)t * c->dec_hidden, (size_t)c->dec_hidden * sizeof(float));
        rc = q3_decoder_step(ctx, &kv, h_cur, pos++);
    }
    free(audio_emb);

    /* Feed BOS token and autoregressively sample greedy argmax until EOS */
    uint32_t cur_tok = (c->bos_id < c->vocab_size) ? c->bos_id : 0u;
    uint32_t n_gen = 0u;
    for (uint32_t step = 0u; step < max_new && rc == Q4_AUD_OK; step++) {
        rc = q4_aud_tensor_row_to_f32(ctx->file, emb_te, cur_tok, h_cur, c->dec_hidden);
        if (rc != Q4_AUD_OK) break;
        rc = q3_decoder_step(ctx, &kv, h_cur, pos++);
        if (rc != Q4_AUD_OK) break;

        q4_aud_rmsnorm(h_cur, fnorm_w, h_norm, 1u, c->dec_hidden, c->rms_eps);
        rc = q4_aud_linear_tensor(ctx->file, lm_te, NULL, h_norm, logits, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        uint32_t best = 0u;
        float best_v = logits[0];
        for (uint32_t v = 1u; v < c->vocab_size; v++) {
            if (logits[v] > best_v) { best_v = logits[v]; best = v; }
        }
        if (best == c->eos_id) break;
        out_ids[n_gen++] = best;
        cur_tok = best;
    }

    free(fnorm_w); free(kv.k); free(kv.v); free(h_cur); free(h_norm); free(logits);
    if (rc != Q4_AUD_OK) { free(pcm16k); free(out_ids); return rc; }

    /* Detokenize to clean UTF-8 string */
    size_t cap = 64u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = out_ids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            cap += strlen(ctx->vocab.pieces[id]);
        } else {
            cap += 16u;
        }
    }
    char *text = (char *)calloc(cap, 1u);
    if (!text) { free(pcm16k); free(out_ids); return Q4_AUD_ERR_OOM; }
    size_t tpos = 0u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = out_ids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            const char *pc = ctx->vocab.pieces[id];
            const size_t pl = strlen(pc);
            if (tpos + pl < cap) { memcpy(text + tpos, pc, pl); tpos += pl; }
        }
    }
    text[tpos] = '\0';
    free(out_ids);

    q4_asr_segment_t *segs = NULL;
    uint32_t n_segs = 0u;
    (void)q4_asr_build_vad_segments(pcm16k, n16k, c->sample_rate, 0u, text, &segs, &n_segs);
    free(pcm16k);

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    out_res->text       = text;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = elapsed_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = n_gen;
    out_res->segments   = segs;
    out_res->n_segments = n_segs;
    detect_bilingual_lang(text, lang_hint_opt, out_res->language);
    return Q4_AUD_OK;
}

int q4_asr_transcribe_wav(q4_asr_ctx_t *ctx,
                          const char *wav_path,
                          const char *lang_hint_opt,
                          q4_asr_result_t *out_res) {
    if (!ctx || !wav_path || !wav_path[0] || !out_res) return Q4_AUD_ERR_ARG;
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t0 = q4_aud_now_ns();

    q4_aud_wav_t wav;
    int rc = q4_aud_wav_read_mono(wav_path, &wav);
    if (rc != Q4_AUD_OK) return rc;

    return asr_transcribe_f32_core(ctx, wav.samples, wav.n_samples, wav.sample_rate,
                                   lang_hint_opt, t0, out_res);
}

int q4_asr_transcribe_pcm16(q4_asr_ctx_t *ctx,
                            const int16_t *pcm16,
                            size_t n_samples,
                            uint32_t sample_rate,
                            const char *lang_hint_opt,
                            q4_asr_result_t *out_res) {
    if (!ctx || !pcm16 || n_samples == 0u || sample_rate < 4000u || sample_rate > 192000u || !out_res) {
        return Q4_AUD_ERR_ARG;
    }
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t0 = q4_aud_now_ns();

    float *f32 = (float *)malloc(n_samples * sizeof(float));
    if (!f32) return Q4_AUD_ERR_OOM;
    const float scale = 1.0f / 32768.0f;
    for (size_t i = 0u; i < n_samples; i++) f32[i] = (float)pcm16[i] * scale;

    return asr_transcribe_f32_core(ctx, f32, n_samples, sample_rate,
                                   lang_hint_opt, t0, out_res);
}

/* =========================================================================
 * 5. Incremental Streaming ASR Session API (q4_asr_stream_*)
 * ========================================================================= */

struct q4_asr_stream_s {
    q4_asr_ctx_t            *ctx;
    q4_asr_cohere2_stream_t *coh2_stream;
    q4_asr_stream_cfg_t      cfg;
    char                     lang_hint_buf[64];
    bool                     has_lang_hint;
    /* Optional raw PCM16 buffer for non-16kHz EXACT mode or Qwen3-ASR fallback */
    int16_t                 *pcm16_buf;
    size_t                   pcm16_len;
    size_t                   pcm16_cap;
    size_t                   samples_fed;
    bool                     finished;
};

void q4_asr_stream_cfg_default(q4_asr_stream_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate   = 16000u;
    cfg->mode          = Q4_ASR_STREAM_MODE_CHUNKED;
    cfg->chunk_ms      = 1600u;
    cfg->left_ctx_ms   = 320u;
    cfg->right_ctx_ms  = 160u;
    cfg->lang_hint_opt = NULL;
}

int q4_asr_stream_begin(q4_asr_ctx_t *ctx,
                        const q4_asr_stream_cfg_t *cfg_opt,
                        q4_asr_stream_t **out_stream) {
    if (out_stream) *out_stream = NULL;
    if (!ctx || !out_stream) return Q4_AUD_ERR_ARG;

    q4_asr_stream_cfg_t cfg;
    q4_asr_stream_cfg_default(&cfg);
    if (cfg_opt) {
        if (cfg_opt->sample_rate != 0u) {
            if (cfg_opt->sample_rate < 4000u || cfg_opt->sample_rate > 192000u) return Q4_AUD_ERR_ARG;
            cfg.sample_rate = cfg_opt->sample_rate;
        }
        if (cfg_opt->mode != Q4_ASR_STREAM_MODE_EXACT && cfg_opt->mode != Q4_ASR_STREAM_MODE_CHUNKED) {
            return Q4_AUD_ERR_ARG;
        }
        cfg.mode = cfg_opt->mode;
        if (cfg_opt->chunk_ms > 0u)     cfg.chunk_ms     = cfg_opt->chunk_ms;
        if (cfg_opt->left_ctx_ms > 0u)  cfg.left_ctx_ms  = cfg_opt->left_ctx_ms;
        if (cfg_opt->right_ctx_ms > 0u) cfg.right_ctx_ms = cfg_opt->right_ctx_ms;
        cfg.lang_hint_opt = cfg_opt->lang_hint_opt;
    }

    q4_asr_stream_t *st = (q4_asr_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_AUD_ERR_OOM;
    st->ctx = ctx;
    st->cfg = cfg;
    if (cfg.lang_hint_opt && cfg.lang_hint_opt[0]) {
        snprintf(st->lang_hint_buf, sizeof(st->lang_hint_buf), "%s", cfg.lang_hint_opt);
        st->has_lang_hint     = true;
        st->cfg.lang_hint_opt = st->lang_hint_buf;
    }

    if (ctx->cohere2 && !(cfg.mode == Q4_ASR_STREAM_MODE_EXACT && cfg.sample_rate != 16000u)) {
        int rc = q4_asr_cohere2_stream_begin(ctx->cohere2, &st->cfg, &st->coh2_stream);
        if (rc != Q4_AUD_OK) {
            free(st);
            return rc;
        }
    }

    *out_stream = st;
    return Q4_AUD_OK;
}

int q4_asr_stream_feed_pcm16(q4_asr_stream_t *st,
                             const int16_t *pcm16,
                             size_t n_samples) {
    if (!st || st->finished) return Q4_AUD_ERR_ARG;
    if (n_samples == 0u) return Q4_AUD_OK;
    if (!pcm16) return Q4_AUD_ERR_ARG;

    st->samples_fed += n_samples;
    if (st->coh2_stream) {
        float *f32 = (float *)malloc(n_samples * sizeof(float));
        if (!f32) return Q4_AUD_ERR_OOM;
        const float scale = 1.0f / 32768.0f;
        for (size_t i = 0u; i < n_samples; i++) f32[i] = (float)pcm16[i] * scale;

        int rc = Q4_AUD_OK;
        if (st->cfg.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            rc = q4_aud_resample_linear(f32, n_samples, st->cfg.sample_rate, 16000u, &rs, &rn);
            free(f32);
            if (rc != Q4_AUD_OK) return rc;
            rc = q4_asr_cohere2_stream_feed_f32(st->coh2_stream, rs, rn);
            free(rs);
            return rc;
        }
        rc = q4_asr_cohere2_stream_feed_f32(st->coh2_stream, f32, n_samples);
        free(f32);
        return rc;
    }

    /* Buffered path for Qwen3-ASR or non-16kHz EXACT mode */
    if (st->pcm16_len + n_samples > st->pcm16_cap) {
        size_t ncap = (st->pcm16_cap > 0u) ? (st->pcm16_cap * 2u) : 16384u;
        while (ncap < st->pcm16_len + n_samples) ncap *= 2u;
        int16_t *nb = (int16_t *)realloc(st->pcm16_buf, ncap * sizeof(int16_t));
        if (!nb) return Q4_AUD_ERR_OOM;
        st->pcm16_buf = nb;
        st->pcm16_cap = ncap;
    }
    memcpy(st->pcm16_buf + st->pcm16_len, pcm16, n_samples * sizeof(int16_t));
    st->pcm16_len += n_samples;
    return Q4_AUD_OK;
}

int q4_asr_stream_finish(q4_asr_stream_t *st,
                         q4_asr_result_t *out_res,
                         q4_asr_stream_stats_t *out_stats_opt) {
    if (!st || !out_res || st->finished) return Q4_AUD_ERR_ARG;
    st->finished = true;
    memset(out_res, 0, sizeof(*out_res));
    if (out_stats_opt) memset(out_stats_opt, 0, sizeof(*out_stats_opt));

    if (st->coh2_stream) {
        return q4_asr_cohere2_stream_finish(st->coh2_stream, out_res, out_stats_opt);
    }

    const uint64_t t0 = q4_aud_now_ns();
    if (st->pcm16_len == 0u) {
        out_res->text = (char *)calloc(1u, 1u);
        if (!out_res->text) return Q4_AUD_ERR_OOM;
        snprintf(out_res->language, sizeof(out_res->language), "%.15s",
                 st->has_lang_hint ? st->lang_hint_buf : "auto");
        if (out_stats_opt) {
            out_stats_opt->samples_fed       = 0u;
            out_stats_opt->finish_latency_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
        }
        return Q4_AUD_OK;
    }

    int rc = q4_asr_transcribe_pcm16(st->ctx, st->pcm16_buf, st->pcm16_len,
                                     st->cfg.sample_rate,
                                     st->has_lang_hint ? st->lang_hint_buf : NULL,
                                     out_res);
    if (out_stats_opt) {
        out_stats_opt->samples_fed       = st->samples_fed;
        out_stats_opt->finish_latency_ms = (double)(q4_aud_now_ns() - t0) * 1e-6;
    }
    return rc;
}

void q4_asr_stream_destroy(q4_asr_stream_t *st) {
    if (!st) return;
    if (st->coh2_stream) q4_asr_cohere2_stream_destroy(st->coh2_stream);
    free(st->pcm16_buf);
    free(st);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
