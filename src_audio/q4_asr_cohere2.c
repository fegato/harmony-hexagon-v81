/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_asr_cohere2.c — Bare-Metal C11 + ARM64 I8MM/SDOT Cohere Transcribe 2.0
 *                    (Nano 456M & 2B 2.15B, Q4AU v1 model_kind = 3) Runtime
 *
 * Exact architecture matching HuggingFace CohereAsrV2ForConditionalGeneration:
 *   1. 16 kHz mono -> optional > 35s quiet-point auto-chunking -> pre-emphasis (0.97)
 *      -> zero-padded centered STFT (n_fft=512, win=400, hop=160)
 *      -> 128-bin log-Mel (baked featurizer.fb/window, guard 2^-24, per-feature z-score)
 *   2. NeMo dw_striding 8x Conv2D pre-encode (conv0/2/3/5/6 + SiLU + pre_encode.out)
 *   3. FastConformer Encoder (24L Nano / 48L 2B):
 *      - 0.5x SwiGLU ff1 -> MHSA (per-head QK-RMSNorm + NeoX RoPE)
 *      - Conformer Conv (pw1 -> GLU -> pack-time BN-folded DW Conv1D k=9 -> SiLU -> pw2)
 *      - 0.5x SwiGLU ff2 -> enc.final_norm
 *      (All 2D projections run via tiled 8x8 ARM64 SMMLA/SDOT Q4_0/Q8_0 GEMM!)
 *   4. Lightweight Transformer Decoder (4L Nano / 8L 2B, 16,384 SentencePiece vocab):
 *      - Encoder bridge + one-time per-utterance Cross-Attention K/V precompute (8 KV heads)
 *      - Exact 6-token prompt: [13764 "▁", <|startofcontext|>, <|startoftranscript|>,
 *        <|pnc|>, <|clean|>/<|verbatim|>, <|lang|>] with < 4.0s duration-aware LID routing
 *      - Causal GQA self-attn (4 KV heads, QK-RMSNorm + RoPE) + Cross-Attn (QK-RMSNorm)
 *        + SwiGLU FFN + tied dec.embed LM-head (ARM64 SDOT GEMV) + <|nospeech|> guard.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define COH2_MAX_LANGS 24u

typedef struct coh2_lang_entry_s {
    char     code[8];
    uint32_t token_id;
} coh2_lang_entry_t;

typedef struct coh2_cfg_s {
    uint32_t sample_rate;
    uint32_t n_mel_bins;
    uint32_t n_fft;
    uint32_t win_length;
    uint32_t hop_length;
    float    preemphasis;
    float    max_audio_clip_s;
    float    overlap_chunk_second;
    /* Pre-encode + FastConformer Encoder */
    uint32_t subsampling_factor;
    uint32_t subsampling_conv_ch;
    uint32_t enc_layers;
    uint32_t enc_dim;
    uint32_t enc_heads;
    uint32_t enc_head_dim;
    uint32_t enc_ffn_dim;
    uint32_t enc_conv_kernel;
    float    enc_ff_scale;
    /* Transformer Decoder */
    uint32_t dec_layers;
    uint32_t dec_dim;
    uint32_t dec_heads;
    uint32_t dec_kv_heads;
    uint32_t dec_ca_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_ffn_dim;
    uint32_t vocab_size;
    uint32_t max_length;
    float    rms_norm_eps;
    float    rope_theta;
    /* Special token IDs (verbatim from meta_json) */
    uint32_t nospeech_id;
    uint32_t pad_id;
    uint32_t eos_id;
    uint32_t bos_id;
    uint32_t startoftranscript_id;
    uint32_t pnc_id;
    uint32_t nopnc_id;
    uint32_t startofcontext_id;
    uint32_t unklang_id;
    uint32_t ar_id;
    uint32_t en_id;
    uint32_t verbatim_id;
    uint32_t clean_id;
    uint32_t decoder_start_id;
    /* Optional aux_ctc frame-level alignment metadata */
    uint32_t aux_ctc_blank_id;
    bool     has_aux_ctc_blank_id;
    bool     has_aux_ctc;
    /* 14-language token map */
    coh2_lang_entry_t langs[COH2_MAX_LANGS];
    uint32_t          n_langs;
} coh2_cfg_t;

typedef struct coh2_vocab_s {
    char   **pieces;
    uint32_t count;
} coh2_vocab_t;

typedef struct coh2_enc_layer_s {
    float                         *norm_ff1;
    float                         *norm_attn;
    float                         *norm_conv;
    float                         *norm_ff2;
    const q4_audio_tensor_entry_t *ff1_gate_w;
    const uint8_t                 *ff1_gate_data;
    float                         *ff1_gate_b;
    const q4_audio_tensor_entry_t *ff1_up_w;
    const uint8_t                 *ff1_up_data;
    float                         *ff1_up_b;
    const q4_audio_tensor_entry_t *ff1_down_w;
    const uint8_t                 *ff1_down_data;
    float                         *ff1_down_b;
    const q4_audio_tensor_entry_t *attn_q_w;
    const uint8_t                 *attn_q_data;
    const q4_audio_tensor_entry_t *attn_k_w;
    const uint8_t                 *attn_k_data;
    const q4_audio_tensor_entry_t *attn_v_w;
    const uint8_t                 *attn_v_data;
    const q4_audio_tensor_entry_t *attn_o_w;
    const uint8_t                 *attn_o_data;
    float                         *attn_o_b;
    float                         *attn_q_norm;
    float                         *attn_k_norm;
    bool                           attn_q_scale_folded;
    const q4_audio_tensor_entry_t *conv_pw1_w;
    const uint8_t                 *conv_pw1_data;
    float                         *conv_pw1_b;
    float                         *conv_dw_wt; /* transposed [K, D] for unit-stride NEON FMA */
    float                         *conv_dw_b;
    const q4_audio_tensor_entry_t *conv_pw2_w;
    const uint8_t                 *conv_pw2_data;
    float                         *conv_pw2_b;
    const q4_audio_tensor_entry_t *ff2_gate_w;
    const uint8_t                 *ff2_gate_data;
    float                         *ff2_gate_b;
    const q4_audio_tensor_entry_t *ff2_up_w;
    const uint8_t                 *ff2_up_data;
    float                         *ff2_up_b;
    const q4_audio_tensor_entry_t *ff2_down_w;
    const uint8_t                 *ff2_down_data;
    float                         *ff2_down_b;
} coh2_enc_layer_t;

typedef struct coh2_dec_layer_s {
    float                         *norm_sa;
    const q4_audio_tensor_entry_t *sa_q_w;
    const uint8_t                 *sa_q_data;
    const q4_audio_tensor_entry_t *sa_k_w;
    const uint8_t                 *sa_k_data;
    const q4_audio_tensor_entry_t *sa_v_w;
    const uint8_t                 *sa_v_data;
    float                         *sa_q_norm;
    float                         *sa_k_norm;
    bool                           sa_q_scale_folded;
    const q4_audio_tensor_entry_t *sa_o_w;
    const uint8_t                 *sa_o_data;
    float                         *norm_ca;
    const q4_audio_tensor_entry_t *ca_q_w;
    const uint8_t                 *ca_q_data;
    const q4_audio_tensor_entry_t *ca_k_w;
    const uint8_t                 *ca_k_data;
    const q4_audio_tensor_entry_t *ca_v_w;
    const uint8_t                 *ca_v_data;
    float                         *ca_q_norm;
    float                         *ca_k_norm;
    bool                           ca_q_scale_folded;
    const q4_audio_tensor_entry_t *ca_o_w;
    const uint8_t                 *ca_o_data;
    float                         *norm_ffn;
    const q4_audio_tensor_entry_t *ffn_gate_w;
    const uint8_t                 *ffn_gate_data;
    const q4_audio_tensor_entry_t *ffn_up_w;
    const uint8_t                 *ffn_up_data;
    const q4_audio_tensor_entry_t *ffn_down_w;
    const uint8_t                 *ffn_down_data;
} coh2_dec_layer_t;

typedef struct coh2_cache_s {
    float                         *pre_w0, *pre_b0;
    float                         *pre_w2, *pre_b2;
    float                         *pre_w3, *pre_b3;
    float                         *pre_w5, *pre_b5;
    float                         *pre_w6, *pre_b6;
    const q4_audio_tensor_entry_t *pre_out_w;
    const uint8_t                 *pre_out_data;
    float                         *pre_out_b;
    coh2_enc_layer_t              *enc_layers;
    uint32_t                       n_enc_layers;
    float                         *enc_final_norm;
    const q4_audio_tensor_entry_t *dec_bridge_w;
    const uint8_t                 *dec_bridge_data;
    const q4_audio_tensor_entry_t *dec_embed_te;
    const q4_audio_tensor_entry_t *dec_lm_te;
    const uint8_t                 *dec_lm_data;
    float                         *dec_final_norm;
    coh2_dec_layer_t              *dec_layers;
    uint32_t                       n_dec_layers;
    bool                           ready;
} coh2_cache_t;

struct q4_asr_cohere2_ctx_s {
    q4_audio_file_t *file;
    coh2_cfg_t       cfg;
    coh2_vocab_t     vocab;
    coh2_cache_t     cache;
    float           *fb;     /* [n_mel_bins, n_fft/2 + 1] or NULL */
    float           *window; /* [win_length] or NULL */
    int              n_threads;
};

/* =========================================================================
 * 1. SentencePiece UTF-8 Vocab Loader & Special Token / Lang Helpers
 * ========================================================================= */

static void coh2_vocab_free(coh2_vocab_t *v) {
    if (!v) return;
    if (v->pieces) {
        for (uint32_t i = 0u; i < v->count; i++) free(v->pieces[i]);
        free(v->pieces);
    }
    v->pieces = NULL;
    v->count  = 0u;
}

static size_t coh2_parse_json_str(const char *p, const char *end, char *dst, size_t cap) {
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

static int coh2_hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static char *coh2_decode_spm_piece(const char *src, size_t len) {
    char *out = (char *)malloc(len + 1u);
    if (!out) return NULL;
    size_t j = 0u;
    for (size_t i = 0u; i < len; ) {
        const uint8_t b0 = (uint8_t)src[i];
        /* SentencePiece byte-fallback <0xHH> (standalone 6-byte piece or embedded) */
        if (b0 == '<' && i + 6u <= len &&
            src[i + 1u] == '0' && src[i + 2u] == 'x' && src[i + 5u] == '>') {
            const int hi = coh2_hex_val(src[i + 3u]);
            const int lo = coh2_hex_val(src[i + 4u]);
            if (hi >= 0 && lo >= 0) {
                const uint8_t byte_v = (uint8_t)((hi << 4) | lo);
                if (byte_v != 0u) out[j++] = (char)byte_v; /* skip 0x00 NUL so C strings don't truncate */
                i += 6u;
                continue;
            }
        }
        /* SentencePiece U+2581 '▁' (0xE2 0x96 0x81) -> ASCII space */
        if (b0 == 0xE2u && i + 2u < len &&
            (uint8_t)src[i + 1u] == 0x96u && (uint8_t)src[i + 2u] == 0x81u) {
            out[j++] = ' ';
            i += 3u;
        } else if (b0 == 0xC4u && i + 1u < len && (uint8_t)src[i + 1u] == 0xA0u) {
            out[j++] = ' ';
            i += 2u;
        } else {
            out[j++] = src[i++];
        }
    }
    out[j] = '\0';
    return out;
}

static int coh2_vocab_load(const uint8_t *buf, size_t len, uint32_t vocab_size, coh2_vocab_t *out) {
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
        p++;
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            while (p < end && *p != '"' && *p != ']') p++;
            if (p >= end || *p == ']') break;
            size_t adv = coh2_parse_json_str(p, end, tmp, sizeof(tmp));
            if (adv == 0u) break;
            p += adv;
            out->pieces[id] = coh2_decode_spm_piece(tmp, strlen(tmp));
            id++;
        }
    } else {
        uint32_t id = 0u;
        while (p < end && id < vocab_size) {
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            size_t slen = nl ? (size_t)(nl - p) : (size_t)(end - p);
            if (slen > 0u && p[slen - 1u] == '\r') slen--;
            out->pieces[id] = coh2_decode_spm_piece(p, slen);
            id++;
            if (!nl) break;
            p = nl + 1;
        }
    }
    return Q4_AUD_OK;
}

static void coh2_set_lang(coh2_cfg_t *c, const char *code, uint32_t id) {
    if (!c || !code || !code[0]) return;
    for (uint32_t i = 0u; i < c->n_langs; i++) {
        if (strcmp(c->langs[i].code, code) == 0) {
            c->langs[i].token_id = id;
            return;
        }
    }
    if (c->n_langs < COH2_MAX_LANGS) {
        snprintf(c->langs[c->n_langs].code, sizeof(c->langs[c->n_langs].code), "%s", code);
        c->langs[c->n_langs].token_id = id;
        c->n_langs++;
    }
}

static void coh2_parse_lang_ids_json(const char *json, coh2_cfg_t *c) {
    if (!json || !c) return;
    const char *p = strstr(json, "\"lang_ids\"");
    if (!p) return;
    p = strchr(p, '{');
    if (!p) return;
    p++;
    while (*p && *p != '}') {
        while (*p && *p != '"' && *p != '}') p++;
        if (*p != '"') break;
        p++;
        char code[8];
        size_t n = 0u;
        while (*p && *p != '"' && n + 1u < sizeof(code)) code[n++] = *p++;
        code[n] = '\0';
        while (*p && *p != '"') p++;
        if (*p == '"') p++;
        while (*p && *p != ':' && *p != '}') p++;
        if (*p != ':') break;
        p++;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (isdigit((unsigned char)*p)) {
            char *endp = NULL;
            unsigned long val = strtoul(p, &endp, 10);
            if (endp && endp != p && n > 0u) {
                coh2_set_lang(c, code, (uint32_t)val);
                p = endp;
            }
        }
    }
}

static bool coh2_lookup_lang(const coh2_cfg_t *c, const char *code, uint32_t *out_id) {
    if (!c || !code || !code[0] || !out_id) return false;
    for (uint32_t i = 0u; i < c->n_langs; i++) {
        if (strcmp(c->langs[i].code, code) == 0) {
            *out_id = c->langs[i].token_id;
            return true;
        }
    }
    return false;
}

static bool coh2_is_special_piece(const char *pc) {
    if (!pc || !pc[0]) return true;
    const size_t n = strlen(pc);
    if (n >= 4u && pc[0] == '<' && pc[1] == '|' && pc[n - 2u] == '|' && pc[n - 1u] == '>') return true;
    if (strcmp(pc, "<unk>") == 0 || strcmp(pc, "<pad>") == 0) return true;
    return false;
}

static bool coh2_is_latin_cohere_lang(const char *code) {
    static const char *const k_latin_langs[] = {
        "de", "en", "es", "fr", "it", "nl", "pl", "pt", "vi"
    };
    if (!code || !code[0]) return false;
    for (size_t i = 0u; i < sizeof(k_latin_langs) / sizeof(k_latin_langs[0]); i++) {
        if (strcmp(code, k_latin_langs[i]) == 0) return true;
    }
    return false;
}

static size_t coh2_sanitize_lang_copy(const char *src, char out[16], bool to_lower) {
    size_t n = 0u;
    if (src) {
        for (const char *p = src; *p && *p != ',' && n < 15u; p++) {
            const unsigned char ch = (unsigned char)*p;
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
                out[n++] = to_lower ? (char)tolower(ch) : (char)ch;
            } else {
                break;
            }
        }
    }
    out[n] = '\0';
    return n;
}

static void coh2_detect_lang_tag(const char *utf8,
                                 const char *hint,
                                 const char *prompt_lang_opt,
                                 char out_lang[16]) {
    size_t n_ar = 0u, n_el = 0u, n_ko = 0u, n_ja = 0u, n_cjk = 0u, n_lat = 0u;
    if (utf8 && utf8[0]) {
        const size_t ulen = strlen(utf8);
        const uint8_t *p = (const uint8_t *)utf8;
        size_t i = 0u;
        while (i < ulen) {
            const uint8_t b0 = p[i];
            uint32_t cp = 0u;
            if (b0 < 0x80u) {
                cp = b0;
                i += 1u;
            } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < ulen && (p[i + 1u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(p[i + 1u] & 0x3Fu);
                i += 2u;
            } else if ((b0 & 0xF0u) == 0xE0u && i + 2u < ulen &&
                       (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                     (((uint32_t)(p[i + 1u] & 0x3Fu)) << 6)  |
                     (uint32_t)(p[i + 2u] & 0x3Fu);
                i += 3u;
            } else if ((b0 & 0xF8u) == 0xF0u && i + 3u < ulen &&
                       (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u &&
                       (p[i + 3u] & 0xC0u) == 0x80u) {
                cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                     (((uint32_t)(p[i + 1u] & 0x3Fu)) << 12) |
                     (((uint32_t)(p[i + 2u] & 0x3Fu)) << 6)  |
                     (uint32_t)(p[i + 3u] & 0x3Fu);
                i += 4u;
            } else {
                i += 1u;
                continue;
            }

            if ((cp >= 0x0600u && cp <= 0x06FFu) || (cp >= 0x0750u && cp <= 0x077Fu) ||
                (cp >= 0x08A0u && cp <= 0x08FFu) || (cp >= 0xFB50u && cp <= 0xFDFFu) ||
                (cp >= 0xFE70u && cp <= 0xFEFFu)) {
                n_ar++;
            } else if ((cp >= 0x0370u && cp <= 0x03FFu) || (cp >= 0x1F00u && cp <= 0x1FFFu)) {
                n_el++;
            } else if ((cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0x1100u && cp <= 0x11FFu) ||
                       (cp >= 0x3130u && cp <= 0x318Fu)) {
                n_ko++;
            } else if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0xFF66u && cp <= 0xFF9Fu)) {
                n_ja++;
            } else if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) {
                n_cjk++;
            } else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') ||
                       (cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) ||
                       (cp >= 0x1E00u && cp <= 0x1EFFu)) {
                n_lat++;
            }
        }
    }

    char clean_hint[16];
    char clean_hint_lc[16];
    char clean_prompt_lc[16];
    (void)coh2_sanitize_lang_copy(hint, clean_hint, false);
    (void)coh2_sanitize_lang_copy(hint, clean_hint_lc, true);
    (void)coh2_sanitize_lang_copy(prompt_lang_opt, clean_prompt_lc, true);
    const bool is_auto = (clean_hint_lc[0] == '\0' || strcmp(clean_hint_lc, "auto") == 0);

    if (n_ar > 0u && n_lat > 0u) {
        snprintf(out_lang, 16u, "ar-en");
    } else if (n_ar > 0u) {
        snprintf(out_lang, 16u, "ar");
    } else if (n_el > 0u) {
        snprintf(out_lang, 16u, "el");
    } else if (n_ko > 0u) {
        snprintf(out_lang, 16u, "ko");
    } else if (n_ja > 0u) {
        snprintf(out_lang, 16u, "ja");
    } else if (n_cjk > 0u) {
        if (!is_auto && strcmp(clean_hint_lc, "ja") == 0) snprintf(out_lang, 16u, "ja");
        else if (strcmp(clean_prompt_lc, "ja") == 0)      snprintf(out_lang, 16u, "ja");
        else                                              snprintf(out_lang, 16u, "zh");
    } else if (n_lat > 0u) {
        if (!is_auto && coh2_is_latin_cohere_lang(clean_hint_lc)) {
            snprintf(out_lang, 16u, "%s", clean_hint_lc);
        } else if (coh2_is_latin_cohere_lang(clean_prompt_lc)) {
            snprintf(out_lang, 16u, "%s", clean_prompt_lc);
        } else {
            snprintf(out_lang, 16u, "en");
        }
    } else if (!is_auto) {
        snprintf(out_lang, 16u, "%s", clean_hint);
    } else {
        snprintf(out_lang, 16u, "auto");
    }
}

/* =========================================================================
 * 2. Tensor Loading & Neural Primitives (RMSNorm, Conv2D dw_striding, DW1D)
 * ========================================================================= */

static int coh2_load_vec_f32(const q4_audio_file_t *f, const char *name, uint32_t n, float **out) {
    *out = NULL;
    const q4_audio_tensor_entry_t *te = q4_aud_find_tensor(f, name);
    if (!te) return Q4_AUD_ERR_NOTFOUND;
    float *buf = (float *)malloc((size_t)n * sizeof(float));
    if (!buf) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_tensor_to_f32(f, te, buf, n);
    if (rc != Q4_AUD_OK) { free(buf); return rc; }
    *out = buf;
    return Q4_AUD_OK;
}

static inline int coh2_linear_cached(const q4_audio_tensor_entry_t *w_te,
                                     const uint8_t *w_data,
                                     const float *bias_opt,
                                     const float *X,
                                     float *Y,
                                     uint32_t M,
                                     int n_threads) {
    if (!w_te || !w_data || w_te->n_dims < 2u) return Q4_AUD_ERR_NOTFOUND;
    q4_aud_gemm(w_data, w_te->qtype, M, w_te->dims[0], w_te->dims[1], bias_opt, X, Y, n_threads);
    return Q4_AUD_OK;
}

static inline float coh2_dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d +  0u), vld1q_f32(b + d +  0u));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d +  4u), vld1q_f32(b + d +  4u));
        s2 = vfmaq_f32(s2, vld1q_f32(a + d +  8u), vld1q_f32(b + d +  8u));
        s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12u), vld1q_f32(b + d + 12u));
    }
    for (; d + 4u <= n; d += 4u) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d), vld1q_f32(b + d));
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; d < n; d++) sum += a[d] * b[d];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t d = 0u; d < n; d++) sum += a[d] * b[d];
    return sum;
#endif
}

static inline void coh2_axpy_f32(float *dst, const float *src, float a, uint32_t n) {
#if defined(__aarch64__)
    const float32x4_t av = vdupq_n_f32(a);
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        vst1q_f32(dst + d +  0u, vfmaq_f32(vld1q_f32(dst + d +  0u), av, vld1q_f32(src + d +  0u)));
        vst1q_f32(dst + d +  4u, vfmaq_f32(vld1q_f32(dst + d +  4u), av, vld1q_f32(src + d +  4u)));
        vst1q_f32(dst + d +  8u, vfmaq_f32(vld1q_f32(dst + d +  8u), av, vld1q_f32(src + d +  8u)));
        vst1q_f32(dst + d + 12u, vfmaq_f32(vld1q_f32(dst + d + 12u), av, vld1q_f32(src + d + 12u)));
    }
    for (; d + 4u <= n; d += 4u) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), av, vld1q_f32(src + d)));
    }
    for (; d < n; d++) dst[d] += a * src[d];
#else
    for (uint32_t d = 0u; d < n; d++) dst[d] += a * src[d];
#endif
}

static inline void coh2_scale_inplace_f32(float *dst, size_t n, float scale) {
#if defined(__aarch64__)
    const float32x4_t sv = vdupq_n_f32(scale);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vmulq_f32(vld1q_f32(dst + i +  0u), sv));
        vst1q_f32(dst + i +  4u, vmulq_f32(vld1q_f32(dst + i +  4u), sv));
        vst1q_f32(dst + i +  8u, vmulq_f32(vld1q_f32(dst + i +  8u), sv));
        vst1q_f32(dst + i + 12u, vmulq_f32(vld1q_f32(dst + i + 12u), sv));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(dst + i), sv));
    }
    for (; i < n; i++) dst[i] *= scale;
#else
    for (size_t i = 0u; i < n; i++) dst[i] *= scale;
#endif
}

static inline uint32_t coh2_argmax_f32(const float *logits, uint32_t n) {
    if (!logits || n == 0u) return 0u;
    uint32_t best = 0u;
    float best_v = logits[0];
    uint32_t v = 1u;
#if defined(__aarch64__)
    if (n >= 8u) {
        float32x4_t vmax_v = vld1q_f32(logits);
        static const uint32_t k_init_idx[4] = { 0u, 1u, 2u, 3u };
        uint32x4_t vidx_v = vld1q_u32(k_init_idx);
        const uint32x4_t vstep = vdupq_n_u32(4u);
        uint32x4_t vcur = vaddq_u32(vidx_v, vstep);
        v = 4u;
        for (; v + 4u <= n; v += 4u) {
            const float32x4_t lv = vld1q_f32(logits + v);
            const uint32x4_t gt = vcgtq_f32(lv, vmax_v);
            vmax_v = vbslq_f32(gt, lv, vmax_v);
            vidx_v = vbslq_u32(gt, vcur, vidx_v);
            vcur   = vaddq_u32(vcur, vstep);
        }
        float    mv[4];
        uint32_t iv[4];
        vst1q_f32(mv, vmax_v);
        vst1q_u32(iv, vidx_v);
        best   = iv[0];
        best_v = mv[0];
        for (int lane = 1; lane < 4; lane++) {
            if (mv[lane] > best_v || (mv[lane] == best_v && iv[lane] < best)) {
                best_v = mv[lane];
                best   = iv[lane];
            }
        }
    }
#endif
    for (; v < n; v++) {
        if (logits[v] > best_v) { best_v = logits[v]; best = v; }
    }
    return best;
}

static inline void coh2_add_inplace_f32(float *dst, const float *src, size_t n) {
#if defined(__aarch64__)
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vaddq_f32(vld1q_f32(dst + i +  0u), vld1q_f32(src + i +  0u)));
        vst1q_f32(dst + i +  4u, vaddq_f32(vld1q_f32(dst + i +  4u), vld1q_f32(src + i +  4u)));
        vst1q_f32(dst + i +  8u, vaddq_f32(vld1q_f32(dst + i +  8u), vld1q_f32(src + i +  8u)));
        vst1q_f32(dst + i + 12u, vaddq_f32(vld1q_f32(dst + i + 12u), vld1q_f32(src + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += src[i];
#else
    for (size_t i = 0u; i < n; i++) dst[i] += src[i];
#endif
}

static inline void coh2_add_scaled_f32(float *dst, const float *src, float scale, size_t n) {
#if defined(__aarch64__)
    const float32x4_t sv = vdupq_n_f32(scale);
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(dst + i +  0u, vfmaq_f32(vld1q_f32(dst + i +  0u), sv, vld1q_f32(src + i +  0u)));
        vst1q_f32(dst + i +  4u, vfmaq_f32(vld1q_f32(dst + i +  4u), sv, vld1q_f32(src + i +  4u)));
        vst1q_f32(dst + i +  8u, vfmaq_f32(vld1q_f32(dst + i +  8u), sv, vld1q_f32(src + i +  8u)));
        vst1q_f32(dst + i + 12u, vfmaq_f32(vld1q_f32(dst + i + 12u), sv, vld1q_f32(src + i + 12u)));
    }
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), sv, vld1q_f32(src + i)));
    }
    for (; i < n; i++) dst[i] += scale * src[i];
#else
    for (size_t i = 0u; i < n; i++) dst[i] += scale * src[i];
#endif
}

static inline void coh2_mul_add_vec_f32(float *dst, const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__)
    uint32_t d = 0u;
    for (; d + 16u <= n; d += 16u) {
        vst1q_f32(dst + d +  0u, vfmaq_f32(vld1q_f32(dst + d +  0u), vld1q_f32(a + d +  0u), vld1q_f32(b + d +  0u)));
        vst1q_f32(dst + d +  4u, vfmaq_f32(vld1q_f32(dst + d +  4u), vld1q_f32(a + d +  4u), vld1q_f32(b + d +  4u)));
        vst1q_f32(dst + d +  8u, vfmaq_f32(vld1q_f32(dst + d +  8u), vld1q_f32(a + d +  8u), vld1q_f32(b + d +  8u)));
        vst1q_f32(dst + d + 12u, vfmaq_f32(vld1q_f32(dst + d + 12u), vld1q_f32(a + d + 12u), vld1q_f32(b + d + 12u)));
    }
    for (; d + 4u <= n; d += 4u) {
        vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vld1q_f32(a + d), vld1q_f32(b + d)));
    }
    for (; d < n; d++) dst[d] += a[d] * b[d];
#else
    for (uint32_t d = 0u; d < n; d++) dst[d] += a[d] * b[d];
#endif
}

static void coh2_rmsnorm_per_head(float *x,
                                  const float *gamma,
                                  uint32_t n_tok,
                                  uint32_t n_heads,
                                  uint32_t head_dim,
                                  float eps) {
    if (!x || !gamma || n_tok == 0u || n_heads == 0u || head_dim == 0u) return;
    const uint32_t rows = n_tok * n_heads;
    q4_aud_rmsnorm(x, gamma, x, rows, head_dim, eps);
}

/* Parallel 2D Conv: [C_in, H, W] -> [C_out, H_o, W_o], k=3, s=2, p=1 + optional NEON SiLU */
typedef struct coh2_conv2d_ctx_s {
    const float *in;
    const float *w;
    const float *b;
    float       *out;
    uint32_t     c_in;
    uint32_t     h_in;
    uint32_t     w_in;
    uint32_t     c_out;
    uint32_t     h_out;
    uint32_t     w_out;
    bool         depthwise;
} coh2_conv2d_ctx_t;

static void coh2_conv2d_worker(void *vctx, int tid, int nt) {
    const coh2_conv2d_ctx_t *p = (const coh2_conv2d_ctx_t *)vctx;
    const uint32_t oc0 = (uint32_t)(((uint64_t)p->c_out * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t oc1 = (uint32_t)(((uint64_t)p->c_out * (uint64_t)(tid + 1)) / (uint64_t)nt);
    for (uint32_t oc = oc0; oc < oc1; oc++) {
        const float bv = p->b ? p->b[oc] : 0.0f;
        const uint32_t ic_start = p->depthwise ? oc : 0u;
        const uint32_t ic_end   = p->depthwise ? (oc + 1u) : p->c_in;
        const uint32_t w_c_in   = p->depthwise ? 1u : p->c_in;
        const float *w_oc = p->w + (size_t)oc * w_c_in * 9u;
        float *o_oc = p->out + (size_t)oc * p->h_out * p->w_out;

        for (uint32_t oh = 0u; oh < p->h_out; oh++) {
            const int ih0 = (int)oh * 2 - 1;
            float *o_row = o_oc + (size_t)oh * p->w_out;
            for (uint32_t ow = 0u; ow < p->w_out; ow++) {
                const int iw0 = (int)ow * 2 - 1;
                float acc = bv;
                for (uint32_t ic = ic_start; ic < ic_end; ic++) {
                    const float *in_ic = p->in + (size_t)ic * p->h_in * p->w_in;
                    const float *wk    = w_oc + (size_t)(p->depthwise ? 0u : ic) * 9u;
                    for (int kh = 0; kh < 3; kh++) {
                        const int ih = ih0 + kh;
                        if (ih < 0 || ih >= (int)p->h_in) continue;
                        const float *in_row = in_ic + (size_t)ih * p->w_in;
                        for (int kw = 0; kw < 3; kw++) {
                            const int iw = iw0 + kw;
                            if (iw < 0 || iw >= (int)p->w_in) continue;
                            acc += in_row[iw] * wk[kh * 3 + kw];
                        }
                    }
                }
                o_row[ow] = acc;
            }
        }
    }
}

static void coh2_conv2d_k3s2p1(const float *in,
                               uint32_t c_in, uint32_t h_in, uint32_t w_in,
                               const float *w, const float *b,
                               uint32_t c_out, bool depthwise, bool apply_silu,
                               float *out, uint32_t h_out, uint32_t w_out,
                               int n_threads) {
    coh2_conv2d_ctx_t ctx = { in, w, b, out, c_in, h_in, w_in, c_out, h_out, w_out, depthwise };
    if (n_threads > 1 && c_out >= 4u && (size_t)c_out * h_out * w_out >= 16384u) {
        q4_aud_parallel_for(coh2_conv2d_worker, &ctx, n_threads);
    } else {
        coh2_conv2d_worker(&ctx, 0, 1);
    }
    if (apply_silu) {
        q4_aud_silu_inplace(out, (size_t)c_out * h_out * w_out);
    }
}

/* Pointwise 1x1 2D Conv: [C, H, W] -> [C, H, W] + bias + SiLU */
static void coh2_conv2d_pw1x1_silu(const float *in,
                                   uint32_t C, uint32_t H, uint32_t W,
                                   const float *w, const float *b,
                                   float *out, int n_threads) {
    /* Transpose [C, HW] -> [HW, C], call q4_aud_gemm(F32, HW, C, C), SiLU, transpose back */
    const uint32_t hw = H * W;
    if (C == 0u || hw == 0u) return;
    float *xt = (float *)calloc((size_t)hw * C, sizeof(float));
    float *yt = (float *)calloc((size_t)hw * C, sizeof(float));
    if (xt && yt) {
        for (uint32_t c = 0u; c < C; c++) {
            const float *src = in + (size_t)c * hw;
            for (uint32_t p = 0u; p < hw; p++) xt[(size_t)p * C + c] = src[p];
        }
        q4_aud_gemm((const uint8_t *)w, Q4_AUD_QT_F32, hw, C, C, b, xt, yt, n_threads);
        q4_aud_silu_inplace(yt, (size_t)hw * C);
        for (uint32_t c = 0u; c < C; c++) {
            float *dst = out + (size_t)c * hw;
            for (uint32_t p = 0u; p < hw; p++) dst[p] = yt[(size_t)p * C + c];
        }
        free(xt); free(yt);
        return;
    }
    free(xt); free(yt);
    /* OOM-safe fallback */
    for (uint32_t oc = 0u; oc < C; oc++) {
        const float bv = b ? b[oc] : 0.0f;
        const float *w_oc = w + (size_t)oc * C;
        float *o_oc = out + (size_t)oc * hw;
        for (uint32_t p = 0u; p < hw; p++) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < C; ic++) acc += w_oc[ic] * in[(size_t)ic * hw + p];
            o_oc[p] = acc / (1.0f + expf(-acc));
        }
    }
}

/* =========================================================================
 * 3. Pre-Encode (2x/4x/8x dw_striding) + FastConformer Encoder
 * ========================================================================= */

static int coh2_run_pre_encode(const q4_asr_cohere2_ctx_t *ctx,
                               const float *mel_tm, /* [T_mel, n_mel_bins] */
                               uint32_t T_mel,
                               float **out_enc,     /* [T_out, enc_dim] */
                               uint32_t *out_T) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const uint32_t F0 = c->n_mel_bins;
    const uint32_t C  = c->subsampling_conv_ch;

    /* Determine stride-2 stages from header-driven subsampling_factor (2 -> 1, 4 -> 2, 8 -> 3) */
    uint32_t n_stages = 3u;
    if (c->subsampling_factor <= 2u)      n_stages = 1u;
    else if (c->subsampling_factor <= 4u) n_stages = 2u;
    else                                  n_stages = 3u;

    if (!cc->pre_w0 || !cc->pre_out_w || !cc->pre_out_data ||
        (n_stages >= 2u && (!cc->pre_w2 || !cc->pre_w3)) ||
        (n_stages >= 3u && (!cc->pre_w5 || !cc->pre_w6))) {
        return Q4_AUD_ERR_NOTFOUND;
    }

    const uint32_t min_T0 = (1u << n_stages);
    const uint32_t T0 = (T_mel < min_T0) ? min_T0 : T_mel;
    float *in0 = (float *)calloc((size_t)T0 * F0, sizeof(float));
    if (!in0) return Q4_AUD_ERR_OOM;
    memcpy(in0, mel_tm, (size_t)T_mel * F0 * sizeof(float));

    const uint32_t T1 = (T0 + 2u - 3u) / 2u + 1u;
    const uint32_t F1 = (F0 + 2u - 3u) / 2u + 1u;
    const uint32_t T2 = (n_stages >= 2u) ? ((T1 + 2u - 3u) / 2u + 1u) : T1;
    const uint32_t F2 = (n_stages >= 2u) ? ((F1 + 2u - 3u) / 2u + 1u) : F1;
    const uint32_t T3 = (n_stages >= 3u) ? ((T2 + 2u - 3u) / 2u + 1u) : T2;
    const uint32_t F3 = (n_stages >= 3u) ? ((F2 + 2u - 3u) / 2u + 1u) : F2;

    float *y1  = (float *)calloc((size_t)C * T1 * F1, sizeof(float));
    float *y2a = (n_stages >= 2u) ? (float *)calloc((size_t)C * T2 * F2, sizeof(float)) : NULL;
    float *y2b = (n_stages >= 2u) ? (float *)calloc((size_t)C * T2 * F2, sizeof(float)) : NULL;
    float *y3a = (n_stages >= 3u) ? (float *)calloc((size_t)C * T3 * F3, sizeof(float)) : NULL;
    float *y3b = (n_stages >= 3u) ? (float *)calloc((size_t)C * T3 * F3, sizeof(float)) : NULL;
    float *flt = (float *)malloc((size_t)T3 * C * F3 * sizeof(float));
    float *enc = (float *)malloc((size_t)T3 * c->enc_dim * sizeof(float));

    int rc = Q4_AUD_OK;
    if (!y1 || !flt || !enc ||
        (n_stages >= 2u && (!y2a || !y2b)) ||
        (n_stages >= 3u && (!y3a || !y3b))) {
        rc = Q4_AUD_ERR_OOM;
    }

    if (rc == Q4_AUD_OK) {
        /* Stage 1 (2x): Conv2d(1, C, k=3, s=2, p=1) + parallel NEON SiLU */
        coh2_conv2d_k3s2p1(in0, 1u, T0, F0, cc->pre_w0, cc->pre_b0, C, false, true, y1, T1, F1, ctx->n_threads);
        const float *final_y = y1;
        if (n_stages >= 2u) {
            /* Stage 2 (4x): DW Conv2d(C, C, k=3, s=2, p=1) -> PW 1x1 + SiLU */
            coh2_conv2d_k3s2p1(y1, C, T1, F1, cc->pre_w2, cc->pre_b2, C, true, false, y2a, T2, F2, ctx->n_threads);
            coh2_conv2d_pw1x1_silu(y2a, C, T2, F2, cc->pre_w3, cc->pre_b3, y2b, ctx->n_threads);
            final_y = y2b;
        }
        if (n_stages >= 3u) {
            /* Stage 3 (8x): DW Conv2d(C, C, k=3, s=2, p=1) -> PW 1x1 + SiLU */
            coh2_conv2d_k3s2p1(y2b, C, T2, F2, cc->pre_w5, cc->pre_b5, C, true, false, y3a, T3, F3, ctx->n_threads);
            coh2_conv2d_pw1x1_silu(y3a, C, T3, F3, cc->pre_w6, cc->pre_b6, y3b, ctx->n_threads);
            final_y = y3b;
        }

        /* Transpose [C, T3, F3] -> [T3, C * F3] (c outer, f inner) */
        const uint32_t cf = C * F3;
        for (uint32_t t = 0u; t < T3; t++) {
            float *dst = flt + (size_t)t * cf;
            for (uint32_t ch = 0u; ch < C; ch++) {
                memcpy(dst + (size_t)ch * F3,
                       final_y + ((size_t)ch * T3 + t) * F3,
                       (size_t)F3 * sizeof(float));
            }
        }
        rc = coh2_linear_cached(cc->pre_out_w, cc->pre_out_data, cc->pre_out_b, flt, enc, T3, ctx->n_threads);
    }

    free(in0);
    free(y1); free(y2a); free(y2b); free(y3a); free(y3b); free(flt);

    if (rc != Q4_AUD_OK) { free(enc); return rc; }
    *out_enc = enc;
    *out_T   = T3;
    return Q4_AUD_OK;
}

static int coh2_run_encoder_swiglu_cached(const q4_audio_tensor_entry_t *gate_w, const uint8_t *gate_data, const float *gate_b,
                                          const q4_audio_tensor_entry_t *up_w,   const uint8_t *up_data,   const float *up_b,
                                          const q4_audio_tensor_entry_t *down_w, const uint8_t *down_data, const float *down_b,
                                          const float *x_norm,
                                          float *gate_buf,
                                          float *up_buf,
                                          float *out_buf,
                                          uint32_t T,
                                          uint32_t D,
                                          uint32_t FFN,
                                          int n_threads) {
    if (!gate_w || !gate_data || !up_w || !up_data || !down_w || !down_data ||
        gate_w->n_dims < 2u || up_w->n_dims < 2u || down_w->n_dims < 2u) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    if (gate_w->dims[0] != FFN || gate_w->dims[1] != D ||
        up_w->dims[0]   != FFN || up_w->dims[1]   != D ||
        down_w->dims[0] != D   || down_w->dims[1] != FFN) {
        return Q4_AUD_ERR_FORMAT;
    }
    {
        const uint8_t *w_gu[2]  = { gate_data, up_data };
        const uint32_t qt_gu[2] = { gate_w->qtype, up_w->qtype };
        const uint32_t n_gu[2]  = { gate_w->dims[0], up_w->dims[0] };
        const float   *b_gu[2]  = { gate_b, up_b };
        float         *y_gu[2]  = { gate_buf, up_buf };
        q4_aud_gemm_multi(2u, w_gu, qt_gu, n_gu, b_gu, y_gu, T, D, x_norm, n_threads);
    }

    const size_t n_inter = (size_t)T * FFN;
    q4_aud_silu_inplace(gate_buf, n_inter);
#if defined(__aarch64__)
    size_t i = 0u;
    for (; i + 16u <= n_inter; i += 16u) {
        vst1q_f32(gate_buf + i +  0u, vmulq_f32(vld1q_f32(gate_buf + i +  0u), vld1q_f32(up_buf + i +  0u)));
        vst1q_f32(gate_buf + i +  4u, vmulq_f32(vld1q_f32(gate_buf + i +  4u), vld1q_f32(up_buf + i +  4u)));
        vst1q_f32(gate_buf + i +  8u, vmulq_f32(vld1q_f32(gate_buf + i +  8u), vld1q_f32(up_buf + i +  8u)));
        vst1q_f32(gate_buf + i + 12u, vmulq_f32(vld1q_f32(gate_buf + i + 12u), vld1q_f32(up_buf + i + 12u)));
    }
    for (; i + 4u <= n_inter; i += 4u) {
        vst1q_f32(gate_buf + i, vmulq_f32(vld1q_f32(gate_buf + i), vld1q_f32(up_buf + i)));
    }
    for (; i < n_inter; i++) gate_buf[i] *= up_buf[i];
#else
    for (size_t i = 0u; i < n_inter; i++) gate_buf[i] *= up_buf[i];
#endif

    return coh2_linear_cached(down_w, down_data, down_b, gate_buf, out_buf, T, n_threads);
}

typedef struct coh2_enc_mhsa_ctx_s {
    const float *q_buf;
    const float *k_buf;
    const float *v_buf;
    float       *ctx_b;
    float       *scores_all;
    uint32_t     T;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
    size_t       td;
} coh2_enc_mhsa_ctx_t;

static void coh2_enc_mhsa_worker(void *vctx, int tid, int nt) {
    const coh2_enc_mhsa_ctx_t *s = (const coh2_enc_mhsa_ctx_t *)vctx;
    float *scores = s->scores_all + (size_t)tid * s->T;
    const uint32_t T  = s->T;
    const uint32_t D  = s->D;
    const uint32_t HD = s->HD;

    for (uint32_t h = (uint32_t)tid; h < s->H; h += (uint32_t)nt) {
        const uint32_t hoff = h * HD;
        for (uint32_t ti = 0u; ti < T; ti++) {
            const size_t q_off = (size_t)ti * D + hoff;
            if (q_off + HD > s->td) break;
            const float *qt = s->q_buf + q_off;
            /* q_buf already has 1/sqrt(HD) folded into attn_q_norm (whisper.cpp#4244) */
            for (uint32_t tj = 0u; tj < T; tj++) {
                const size_t k_off = (size_t)tj * D + hoff;
                if (k_off + HD > s->td) { scores[tj] = 0.0f; continue; }
                scores[tj] = coh2_dot_f32(qt, s->k_buf + k_off, HD);
            }
            q4_aud_softmax_inplace(scores, T);
            float *dst = s->ctx_b + q_off;
            memset(dst, 0, (size_t)HD * sizeof(float));
            for (uint32_t tj = 0u; tj < T; tj++) {
                const size_t v_off = (size_t)tj * D + hoff;
                if (v_off + HD > s->td) continue;
                coh2_axpy_f32(dst, s->v_buf + v_off, scores[tj], HD);
            }
        }
    }
}

typedef struct coh2_glu_ctx_s {
    const float *pw1_b;
    float       *out;
    uint32_t     T;
    uint32_t     D;
    size_t       td;
} coh2_glu_ctx_t;

static void coh2_glu_worker(void *vctx, int tid, int nt) {
    const coh2_glu_ctx_t *g = (const coh2_glu_ctx_t *)vctx;
    const uint32_t t0 = (uint32_t)(((uint64_t)g->T * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)g->T * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t D  = g->D;
    for (uint32_t ti = t0; ti < t1; ti++) {
        const size_t t_off = (size_t)ti * D;
        if (t_off + D > g->td) break;
        const float *src = g->pw1_b + 2u * t_off;
        float *dst = g->out + t_off;
        for (uint32_t d = 0u; d < D; d++) {
            dst[d] = src[d] / (1.0f + expf(-src[d + D]));
        }
    }
}

typedef struct coh2_dw1d_ctx_s {
    const float *in;    /* [T, D] */
    const float *dw_wt; /* transposed [K, D] */
    const float *dw_b;  /* [D] or NULL */
    float       *out;   /* [T, D] */
    uint32_t     T;
    uint32_t     D;
    uint32_t     K;
    int          pad_k;
    size_t       td;
} coh2_dw1d_ctx_t;

static void coh2_dw1d_worker(void *vctx, int tid, int nt) {
    const coh2_dw1d_ctx_t *p = (const coh2_dw1d_ctx_t *)vctx;
    const uint32_t t0 = (uint32_t)(((uint64_t)p->T * (uint64_t)tid) / (uint64_t)nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)p->T * (uint64_t)(tid + 1)) / (uint64_t)nt);
    const uint32_t D  = p->D;
    const uint32_t K  = p->K;
    for (uint32_t ti = t0; ti < t1; ti++) {
        const size_t t_off = (size_t)ti * D;
        if (t_off + D > p->td) break;
        float *out_t = p->out + t_off;
        if (p->dw_b) memcpy(out_t, p->dw_b, (size_t)D * sizeof(float));
        else         memset(out_t, 0, (size_t)D * sizeof(float));
        for (uint32_t k = 0u; k < K; k++) {
            const int src_t = (int)ti + (int)k - p->pad_k;
            if (src_t >= 0 && src_t < (int)p->T) {
                const size_t s_off = (size_t)src_t * D;
                if (s_off + D <= p->td) {
                    coh2_mul_add_vec_f32(out_t, p->in + s_off, p->dw_wt + (size_t)k * D, D);
                }
            }
        }
    }
}

static int coh2_run_encoder_ex(const q4_asr_cohere2_ctx_t *ctx,
                               const float *mel_tm,
                               uint32_t T_mel,
                               uint32_t enc_pos_offset,
                               float **out_enc,
                               uint32_t *out_T) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!cc->ready || (c->enc_layers > 0u && (!cc->enc_layers || cc->n_enc_layers < c->enc_layers))) {
        return Q4_AUD_ERR_NOTFOUND;
    }

    float *x = NULL;
    uint32_t T = 0u;
    int rc = coh2_run_pre_encode(ctx, mel_tm, T_mel, &x, &T);
    if (rc != Q4_AUD_OK) return rc;

    const uint32_t D   = c->enc_dim;
    const uint32_t H   = c->enc_heads;
    const uint32_t HD  = c->enc_head_dim;
    const uint32_t FFN = c->enc_ffn_dim;
    const uint32_t K   = c->enc_conv_kernel;
    const float    eps = c->rms_norm_eps;
    const float    fsc = c->enc_ff_scale;

    if (T == 0u || T > (1u << 20) || D == 0u || D > (1u << 20) ||
        H == 0u || HD == 0u || FFN == 0u || K == 0u ||
        (uint64_t)H * (uint64_t)HD > (uint64_t)D) {
        free(x);
        return Q4_AUD_ERR_FORMAT;
    }
    const size_t td = (size_t)T * (size_t)D;

    int nt_mhsa = (ctx->n_threads > 8) ? 8 : ((ctx->n_threads < 1) ? 1 : ctx->n_threads);
    if ((uint32_t)nt_mhsa > H) nt_mhsa = (int)H;

    float *xn         = (float *)malloc(td * sizeof(float));
    float *tmp_d      = (float *)malloc(td * sizeof(float));
    float *q_buf      = (float *)malloc(td * sizeof(float));
    float *k_buf      = (float *)malloc(td * sizeof(float));
    float *v_buf      = (float *)malloc(td * sizeof(float));
    float *ctx_b      = (float *)malloc(td * sizeof(float));
    float *scores_all = (float *)malloc((size_t)nt_mhsa * T * sizeof(float));
    float *gate_b     = (float *)malloc((size_t)T * FFN * sizeof(float));
    float *up_b       = (float *)malloc((size_t)T * FFN * sizeof(float));
    float *pw1_b      = (float *)malloc((2u * td) * sizeof(float));
    float *dw_b       = (float *)malloc(td * sizeof(float));

    if (!xn || !tmp_d || !q_buf || !k_buf || !v_buf || !ctx_b ||
        !scores_all || !gate_b || !up_b || !pw1_b || !dw_b) {
        free(x); free(xn); free(tmp_d); free(q_buf); free(k_buf); free(v_buf);
        free(ctx_b); free(scores_all); free(gate_b); free(up_b); free(pw1_b); free(dw_b);
        return Q4_AUD_ERR_OOM;
    }

    const float attn_scale = 1.0f / sqrtf((float)HD);
    const int   pad_k      = (int)(K / 2u);

    for (uint32_t l = 0u; l < c->enc_layers && rc == Q4_AUD_OK; l++) {
        const coh2_enc_layer_t *L = &cc->enc_layers[l];

        /* 1. Half-step SwiGLU ff1 (shared-A gate+up GEMM + NEON scaled residual) */
        q4_aud_rmsnorm(x, L->norm_ff1, xn, T, D, eps);

        rc = coh2_run_encoder_swiglu_cached(
            L->ff1_gate_w, L->ff1_gate_data, L->ff1_gate_b,
            L->ff1_up_w,   L->ff1_up_data,   L->ff1_up_b,
            L->ff1_down_w, L->ff1_down_data, L->ff1_down_b,
            xn, gate_b, up_b, tmp_d, T, D, FFN, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_scaled_f32(x, tmp_d, fsc, td);

        /* 2. Multi-Head Self-Attention (shared-A QKV GEMM + per-head QK-RMSNorm + parallel SDPA) */
        q4_aud_rmsnorm(x, L->norm_attn, xn, T, D, eps);

        if (!L->attn_q_w || !L->attn_q_data || !L->attn_k_w || !L->attn_k_data ||
            !L->attn_v_w || !L->attn_v_data || L->attn_q_w->n_dims < 2u ||
            L->attn_k_w->n_dims < 2u || L->attn_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->attn_q_w->dims[0] != D || L->attn_q_w->dims[1] != D ||
            L->attn_k_w->dims[0] != D || L->attn_k_w->dims[1] != D ||
            L->attn_v_w->dims[0] != D || L->attn_v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            const uint8_t *w_qkv[3]  = { L->attn_q_data, L->attn_k_data, L->attn_v_data };
            const uint32_t qt_qkv[3] = { L->attn_q_w->qtype, L->attn_k_w->qtype, L->attn_v_w->qtype };
            const uint32_t n_qkv[3]  = { L->attn_q_w->dims[0], L->attn_k_w->dims[0], L->attn_v_w->dims[0] };
            const float   *b_qkv[3]  = { NULL, NULL, NULL };
            float         *y_qkv[3]  = { q_buf, k_buf, v_buf };
            q4_aud_gemm_multi(3u, w_qkv, qt_qkv, n_qkv, b_qkv, y_qkv, T, D, xn, ctx->n_threads);
        }

        if (L->attn_q_norm) coh2_rmsnorm_per_head(q_buf, L->attn_q_norm, T, H, HD, eps);
        if (!L->attn_q_scale_folded) coh2_scale_inplace_f32(q_buf, td, attn_scale);
        if (L->attn_k_norm) coh2_rmsnorm_per_head(k_buf, L->attn_k_norm, T, H, HD, eps);

        q4_aud_apply_rope_neox(q_buf, T, enc_pos_offset, H, HD, c->rope_theta);
        q4_aud_apply_rope_neox(k_buf, T, enc_pos_offset, H, HD, c->rope_theta);

        coh2_enc_mhsa_ctx_t mc = {
            q_buf, k_buf, v_buf, ctx_b, scores_all, T, D, H, HD, td
        };
        if (nt_mhsa > 1 && T >= 8u) {
            q4_aud_parallel_for(coh2_enc_mhsa_worker, &mc, nt_mhsa);
        } else {
            coh2_enc_mhsa_worker(&mc, 0, 1);
        }

        rc = coh2_linear_cached(L->attn_o_w, L->attn_o_data, L->attn_o_b, ctx_b, tmp_d, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(x, tmp_d, td);

        /* 3. Conformer Conv Module: norm -> pw1 -> parallel GLU -> parallel unit-stride NEON DW1D -> SiLU -> pw2 */
        q4_aud_rmsnorm(x, L->norm_conv, xn, T, D, eps);

        rc = coh2_linear_cached(L->conv_pw1_w, L->conv_pw1_data, L->conv_pw1_b, xn, pw1_b, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;

        coh2_glu_ctx_t gc = { pw1_b, tmp_d, T, D, td };
        if (ctx->n_threads > 1 && T >= 8u && td >= 8192u) {
            q4_aud_parallel_for(coh2_glu_worker, &gc, ctx->n_threads);
        } else {
            coh2_glu_worker(&gc, 0, 1);
        }

        if (!L->conv_dw_wt) { rc = Q4_AUD_ERR_NOTFOUND; break; }
        coh2_dw1d_ctx_t dc_ctx = { tmp_d, L->conv_dw_wt, L->conv_dw_b, dw_b, T, D, K, pad_k, td };
        if (ctx->n_threads > 1 && T >= 8u && td >= 8192u) {
            q4_aud_parallel_for(coh2_dw1d_worker, &dc_ctx, ctx->n_threads);
        } else {
            coh2_dw1d_worker(&dc_ctx, 0, 1);
        }
        q4_aud_silu_inplace(dw_b, td);

        rc = coh2_linear_cached(L->conv_pw2_w, L->conv_pw2_data, L->conv_pw2_b, dw_b, tmp_d, T, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(x, tmp_d, td);

        /* 4. Half-step SwiGLU ff2 */
        q4_aud_rmsnorm(x, L->norm_ff2, xn, T, D, eps);

        rc = coh2_run_encoder_swiglu_cached(
            L->ff2_gate_w, L->ff2_gate_data, L->ff2_gate_b,
            L->ff2_up_w,   L->ff2_up_data,   L->ff2_up_b,
            L->ff2_down_w, L->ff2_down_data, L->ff2_down_b,
            xn, gate_b, up_b, tmp_d, T, D, FFN, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_scaled_f32(x, tmp_d, fsc, td);
    }

    if (rc == Q4_AUD_OK) {
        q4_aud_rmsnorm(x, cc->enc_final_norm, x, T, D, eps);
    }

    free(xn); free(tmp_d); free(q_buf); free(k_buf); free(v_buf);
    free(ctx_b); free(scores_all); free(gate_b); free(up_b); free(pw1_b); free(dw_b);

    if (rc != Q4_AUD_OK) { free(x); return rc; }
    *out_enc = x;
    *out_T   = T;
    return Q4_AUD_OK;
}

/* =========================================================================
 * 4. Transformer Decoder (GQA Self-Attn + Cached Cross-Attn + Tied LM-Head)
 * ========================================================================= */

typedef struct coh2_dec_caches_s {
    uint32_t n_layers;
    uint32_t max_seq;
    uint32_t sa_kv_dim;
    uint32_t T_enc;
    uint32_t ca_kv_dim;
    float   *sa_k; /* [n_layers, max_seq, sa_kv_dim] */
    float   *sa_v; /* [n_layers, max_seq, sa_kv_dim] */
    float   *ca_k; /* [n_layers, T_enc,   ca_kv_dim] (post per-head k_norm, no RoPE) */
    float   *ca_v; /* [n_layers, T_enc,   ca_kv_dim] */
} coh2_dec_caches_t;

typedef struct coh2_dec_ws_s {
    float *xn;
    float *q;
    float *k;
    float *v;
    float *att;
    float *proj;
    float *scores; /* [max_grp_chunk * max_sc] */
    float *gate;
    float *up;
    uint32_t max_sc;
} coh2_dec_ws_t;

static bool coh2_dec_ws_alloc(coh2_dec_ws_t *ws, const coh2_cfg_t *c, uint32_t max_sc) {
    memset(ws, 0, sizeof(*ws));
    const uint32_t D      = c->dec_dim;
    const uint32_t Q_DIM  = c->dec_heads * c->dec_head_dim;
    const uint32_t SA_DIM = c->dec_kv_heads * c->dec_head_dim;
    const uint32_t FFN    = c->dec_ffn_dim;
    const uint32_t sc_len = (max_sc > 0u) ? max_sc : 1u;
    ws->xn     = (float *)malloc((size_t)D * sizeof(float));
    ws->q      = (float *)malloc((size_t)Q_DIM * sizeof(float));
    ws->k      = (float *)malloc((size_t)SA_DIM * sizeof(float));
    ws->v      = (float *)malloc((size_t)SA_DIM * sizeof(float));
    ws->att    = (float *)malloc((size_t)Q_DIM * sizeof(float));
    ws->proj   = (float *)malloc((size_t)D * sizeof(float));
    ws->scores = (float *)malloc((size_t)8u * sc_len * sizeof(float));
    ws->gate   = (float *)malloc((size_t)FFN * sizeof(float));
    ws->up     = (float *)malloc((size_t)FFN * sizeof(float));
    if (!ws->xn || !ws->q || !ws->k || !ws->v || !ws->att ||
        !ws->proj || !ws->scores || !ws->gate || !ws->up) {
        free(ws->xn); free(ws->q); free(ws->k); free(ws->v); free(ws->att);
        free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
        memset(ws, 0, sizeof(*ws));
        return false;
    }
    ws->max_sc = sc_len;
    return true;
}

static void coh2_dec_ws_free(coh2_dec_ws_t *ws) {
    if (!ws) return;
    free(ws->xn); free(ws->q); free(ws->k); free(ws->v); free(ws->att);
    free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
    memset(ws, 0, sizeof(*ws));
}

static void coh2_dec_gqa_attend(const float *q,
                                const float *k_base,
                                const float *v_base,
                                uint32_t seq_len,
                                uint32_t H,
                                uint32_t KVH,
                                uint32_t HD,
                                uint32_t kv_dim,
                                float *scores,
                                float *att) {
    if (seq_len == 0u || H == 0u || KVH == 0u || HD == 0u || (size_t)KVH * HD > (size_t)kv_dim) {
        return;
    }
    const uint32_t grp = ((H % KVH) == 0u) ? (H / KVH) : 1u;
    if ((H % KVH) == 0u) {
        for (uint32_t kvh = 0u; kvh < KVH; kvh++) {
            const float *kh_base = k_base + (size_t)kvh * HD;
            const float *vh_base = v_base + (size_t)kvh * HD;
            const uint32_t h0 = kvh * grp;
            for (uint32_t g0 = 0u; g0 < grp; g0 += 8u) {
                uint32_t g_cnt = grp - g0;
                if (g_cnt > 8u) g_cnt = 8u;
                const float *qp[8];
                float       *ap[8];
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    const uint32_t h = h0 + g0 + gi;
                    qp[gi] = q   + (size_t)h * HD;
                    ap[gi] = att + (size_t)h * HD;
                    memset(ap[gi], 0, (size_t)HD * sizeof(float));
                }
                /* q already has 1/sqrt(HD) folded into q_norm (whisper.cpp#4244) */
                for (uint32_t t = 0u; t < seq_len; t++) {
                    const float *kt = kh_base + (size_t)t * kv_dim;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        scores[(size_t)gi * seq_len + t] = coh2_dot_f32(qp[gi], kt, HD);
                    }
                }
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    q4_aud_softmax_inplace(scores + (size_t)gi * seq_len, seq_len);
                }
                for (uint32_t t = 0u; t < seq_len; t++) {
                    const float *vt = vh_base + (size_t)t * kv_dim;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        coh2_axpy_f32(ap[gi], vt, scores[(size_t)gi * seq_len + t], HD);
                    }
                }
            }
        }
    } else {
        for (uint32_t hd = 0u; hd < H; hd++) {
            const uint32_t kvh = (uint32_t)(((uint64_t)hd * (uint64_t)KVH) / (uint64_t)H);
            const float *qh = q + (size_t)hd * HD;
            for (uint32_t t = 0u; t < seq_len; t++) {
                scores[t] = coh2_dot_f32(qh, k_base + (size_t)t * kv_dim + (size_t)kvh * HD, HD);
            }
            q4_aud_softmax_inplace(scores, seq_len);
            float *dst = att + (size_t)hd * HD;
            memset(dst, 0, (size_t)HD * sizeof(float));
            for (uint32_t t = 0u; t < seq_len; t++) {
                coh2_axpy_f32(dst, v_base + (size_t)t * kv_dim + (size_t)kvh * HD, scores[t], HD);
            }
        }
    }
}

static int coh2_dec_step(const q4_asr_cohere2_ctx_t *ctx,
                         coh2_dec_caches_t *dc,
                         coh2_dec_ws_t *ws,
                         float *h, /* [dec_dim], updated in-place */
                         uint32_t pos) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!cc->ready || (c->dec_layers > 0u && (!cc->dec_layers || cc->n_dec_layers < c->dec_layers))) {
        return Q4_AUD_ERR_NOTFOUND;
    }
    const uint32_t D      = c->dec_dim;
    const uint32_t H      = c->dec_heads;
    const uint32_t KV_SA  = c->dec_kv_heads;
    const uint32_t KV_CA  = c->dec_ca_kv_heads;
    const uint32_t HD     = c->dec_head_dim;
    const uint32_t Q_DIM  = H * HD;
    const uint32_t FFN    = c->dec_ffn_dim;
    const float    eps    = c->rms_norm_eps;
    const float    scale  = 1.0f / sqrtf((float)HD);

    float *xn     = ws->xn;
    float *q      = ws->q;
    float *k      = ws->k;
    float *v      = ws->v;
    float *att    = ws->att;
    float *proj   = ws->proj;
    float *scores = ws->scores;
    float *gate   = ws->gate;
    float *up     = ws->up;

    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        const coh2_dec_layer_t *L = &cc->dec_layers[l];

        /* 1. Causal GQA Self-Attention (fused Q+K+V GEMV + per-head QK-RMSNorm -> NeoX RoPE) */
        q4_aud_rmsnorm(h, L->norm_sa, xn, 1u, D, eps);

        if (!L->sa_q_w || !L->sa_q_data || !L->sa_k_w || !L->sa_k_data ||
            !L->sa_v_w || !L->sa_v_data || L->sa_q_w->n_dims < 2u ||
            L->sa_k_w->n_dims < 2u || L->sa_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->sa_q_w->dims[0] != Q_DIM || L->sa_q_w->dims[1] != D ||
            L->sa_k_w->dims[0] != dc->sa_kv_dim || L->sa_k_w->dims[1] != D ||
            L->sa_v_w->dims[0] != dc->sa_kv_dim || L->sa_v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        q4_aud_gemv_multi3(L->sa_q_data, L->sa_q_w->qtype, L->sa_q_w->dims[0], NULL, q,
                           L->sa_k_data, L->sa_k_w->qtype, L->sa_k_w->dims[0], NULL, k,
                           L->sa_v_data, L->sa_v_w->qtype, L->sa_v_w->dims[0], NULL, v,
                           D, xn, ctx->n_threads);

        if (L->sa_q_norm) coh2_rmsnorm_per_head(q, L->sa_q_norm, 1u, H, HD, eps);
        if (!L->sa_q_scale_folded) coh2_scale_inplace_f32(q, Q_DIM, scale);
        if (L->sa_k_norm) coh2_rmsnorm_per_head(k, L->sa_k_norm, 1u, KV_SA, HD, eps);

        q4_aud_apply_rope_neox(q, 1u, pos, H, HD, c->rope_theta);
        q4_aud_apply_rope_neox(k, 1u, pos, KV_SA, HD, c->rope_theta);

        float *lk_base = dc->sa_k + (size_t)l * dc->max_seq * dc->sa_kv_dim;
        float *lv_base = dc->sa_v + (size_t)l * dc->max_seq * dc->sa_kv_dim;
        memcpy(lk_base + (size_t)pos * dc->sa_kv_dim, k, (size_t)dc->sa_kv_dim * sizeof(float));
        memcpy(lv_base + (size_t)pos * dc->sa_kv_dim, v, (size_t)dc->sa_kv_dim * sizeof(float));

        coh2_dec_gqa_attend(q, lk_base, lv_base, pos + 1u, H, KV_SA, HD, dc->sa_kv_dim, scores, att);

        rc = coh2_linear_cached(L->sa_o_w, L->sa_o_data, NULL, att, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);

        /* 2. Cross-Attention over precomputed encoder K_ca/V_ca (per-head q_norm, no RoPE) */
        q4_aud_rmsnorm(h, L->norm_ca, xn, 1u, D, eps);

        rc = coh2_linear_cached(L->ca_q_w, L->ca_q_data, NULL, xn, q, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        if (L->ca_q_norm) coh2_rmsnorm_per_head(q, L->ca_q_norm, 1u, H, HD, eps);
        if (!L->ca_q_scale_folded) coh2_scale_inplace_f32(q, Q_DIM, scale);

        const float *ck_base = dc->ca_k + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        const float *cv_base = dc->ca_v + (size_t)l * dc->T_enc * dc->ca_kv_dim;
        coh2_dec_gqa_attend(q, ck_base, cv_base, dc->T_enc, H, KV_CA, HD, dc->ca_kv_dim, scores, att);

        rc = coh2_linear_cached(L->ca_o_w, L->ca_o_data, NULL, att, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);

        /* 3. Fused SwiGLU FFN GEMV (1 quant + 1 barrier + 0 up[] DRAM traffic!) */
        q4_aud_rmsnorm(h, L->norm_ffn, xn, 1u, D, eps);

        if (!L->ffn_gate_w || !L->ffn_gate_data || !L->ffn_up_w || !L->ffn_up_data ||
            L->ffn_gate_w->n_dims < 2u || L->ffn_up_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->ffn_gate_w->dims[0] == FFN && L->ffn_up_w->dims[0] == FFN &&
            L->ffn_gate_w->dims[1] == D   && L->ffn_up_w->dims[1] == D) {
            q4_aud_gemv_swiglu(L->ffn_gate_data, L->ffn_gate_w->qtype, NULL,
                               L->ffn_up_data,   L->ffn_up_w->qtype,   NULL,
                               FFN, D, xn, gate, ctx->n_threads);
        } else {
            rc = coh2_linear_cached(L->ffn_gate_w, L->ffn_gate_data, NULL, xn, gate, 1u, ctx->n_threads);
            if (rc != Q4_AUD_OK) break;
            rc = coh2_linear_cached(L->ffn_up_w, L->ffn_up_data, NULL, xn, up, 1u, ctx->n_threads);
            if (rc != Q4_AUD_OK) break;
            q4_aud_silu_inplace(gate, FFN);
            for (uint32_t i = 0u; i < FFN; i++) gate[i] *= up[i];
        }

        rc = coh2_linear_cached(L->ffn_down_w, L->ffn_down_data, NULL, gate, proj, 1u, ctx->n_threads);
        if (rc != Q4_AUD_OK) break;
        coh2_add_inplace_f32(h, proj, D);
    }

    return rc;
}

/* =========================================================================
 * 5. Duration-Aware Prompt Selection, Single-Chunk Decode & >35s Auto-Chunking
 * ========================================================================= */

static void coh2_select_prompt_tokens(const coh2_cfg_t *c,
                                      const char *lang_hint_opt,
                                      double chunk_sec,
                                      uint32_t out_prompt[6],
                                      char out_prompt_lang_opt[16]) {
    /* Parse optional ",verbatim" / ",clean" suffix and base language hint */
    char base[32] = {0};
    bool use_verbatim = false;
    const char *resolved_lang = "auto";

    if (lang_hint_opt && lang_hint_opt[0]) {
        const char *comma = strchr(lang_hint_opt, ',');
        size_t blen = comma ? (size_t)(comma - lang_hint_opt) : strlen(lang_hint_opt);
        if (blen >= sizeof(base)) blen = sizeof(base) - 1u;
        for (size_t i = 0u; i < blen; i++) {
            base[i] = (char)tolower((unsigned char)lang_hint_opt[i]);
        }
        base[blen] = '\0';
        if (comma) {
            const char *suf = comma + 1;
            while (*suf == ' ') suf++;
            if (strncmp(suf, "verbatim", 8u) == 0 || strncmp(suf, "VERBATIM", 8u) == 0) {
                use_verbatim = true;
            }
        }
    }

    /* Duration-aware language token routing (#1563):
     *   - >= 4.0s auto -> <|unklang|> (-5.83 pp AR-EN code-switching & -2.30 pp dialectal AR!)
     *   - <  4.0s auto -> explicit fallback ("auto:ar" -> <|ar|>, "auto"/"auto:en" -> <|en|>)
     *                     avoiding the +2.29 pp Nano short-clip auto-LID error! */
    uint32_t lang_id = c->en_id;
    if (base[0] == '\0' || strcmp(base, "auto") == 0) {
        if (chunk_sec >= 4.0) {
            lang_id = c->unklang_id;
        } else {
            lang_id = c->en_id;
            resolved_lang = "en";
        }
    } else if (strncmp(base, "auto:", 5u) == 0) {
        if (chunk_sec >= 4.0) {
            lang_id = c->unklang_id;
        } else {
            const char *fb = base + 5;
            if (coh2_lookup_lang(c, fb, &lang_id)) {
                resolved_lang = fb;
            } else if (strcmp(fb, "ar") == 0) {
                lang_id = c->ar_id;
                resolved_lang = "ar";
            } else {
                lang_id = c->en_id;
                resolved_lang = "en";
            }
        }
    } else {
        if (coh2_lookup_lang(c, base, &lang_id)) {
            resolved_lang = base;
        } else if (strcmp(base, "ar") == 0) {
            lang_id = c->ar_id;
            resolved_lang = "ar";
        } else if (strcmp(base, "en") == 0) {
            lang_id = c->en_id;
            resolved_lang = "en";
        } else {
            lang_id = c->unklang_id;
        }
    }

    if (out_prompt_lang_opt) {
        (void)coh2_sanitize_lang_copy(resolved_lang, out_prompt_lang_opt, true);
    }

    const uint32_t mode_id = use_verbatim ? c->verbatim_id : c->clean_id;
    uint32_t raw[6] = {
        c->decoder_start_id,
        c->startofcontext_id,
        c->startoftranscript_id,
        c->pnc_id,
        mode_id,
        lang_id
    };
    for (int i = 0; i < 6; i++) {
        out_prompt[i] = (raw[i] < c->vocab_size) ? raw[i] : 0u;
    }
}

static void coh2_find_aux_ctc(const q4_audio_file_t *f,
                              const q4_audio_tensor_entry_t **out_w,
                              const q4_audio_tensor_entry_t **out_b) {
    static const char *const k_w_names[] = {
        "aux_ctc.proj.w", "aux_ctc.w", "aux_ctc.weight",
        "aux_ctc.decoder.w", "enc.aux_ctc.w", "aux_ctc.linear.w"
    };
    static const char *const k_b_names[] = {
        "aux_ctc.proj.b", "aux_ctc.b", "aux_ctc.bias",
        "aux_ctc.decoder.b", "enc.aux_ctc.b", "aux_ctc.linear.b"
    };
    if (out_w) *out_w = NULL;
    if (out_b) *out_b = NULL;
    if (!f) return;
    for (size_t i = 0u; i < sizeof(k_w_names) / sizeof(k_w_names[0]); i++) {
        const q4_audio_tensor_entry_t *tw = q4_aud_find_tensor(f, k_w_names[i]);
        if (tw) {
            if (out_w) *out_w = tw;
            break;
        }
    }
    for (size_t i = 0u; i < sizeof(k_b_names) / sizeof(k_b_names[0]); i++) {
        const q4_audio_tensor_entry_t *tb = q4_aud_find_tensor(f, k_b_names[i]);
        if (tb) {
            if (out_b) *out_b = tb;
            break;
        }
    }
}

typedef struct coh2_ctc_run_s {
    uint32_t token_id;
    uint32_t start_f;
    uint32_t end_f;   /* exclusive frame index */
    float    prob_sum;
    uint32_t n_frames;
} coh2_ctc_run_t;

static int coh2_align_aux_ctc(const q4_asr_cohere2_ctx_t *ctx,
                              const float *enc_out,
                              uint32_t T_enc,
                              const uint32_t *gids,
                              uint32_t n_gen,
                              uint32_t chunk_dur_ms,
                              uint32_t offset_ms,
                              q4_asr_segment_t **out_segs,
                              uint32_t *out_n_segs) {
    *out_segs   = NULL;
    *out_n_segs = 0u;
    if (!ctx || !enc_out || T_enc == 0u) return Q4_AUD_OK;

    const coh2_cfg_t *c = &ctx->cfg;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *ctc_w = NULL, *ctc_b = NULL;
    coh2_find_aux_ctc(f, &ctc_w, &ctc_b);
    if (!ctc_w || ctc_w->n_dims < 2u || ctc_w->dims[1] != c->enc_dim || ctc_w->dims[0] < 2u) {
        return Q4_AUD_OK; /* optional head absent -> caller uses VAD fallback */
    }

    const uint32_t V = ctc_w->dims[0];
    uint32_t blank_id = 0u;
    if (c->has_aux_ctc_blank_id && c->aux_ctc_blank_id < V) {
        blank_id = c->aux_ctc_blank_id;
    } else if (V == c->vocab_size + 1u) {
        blank_id = c->vocab_size;
    } else if (c->pad_id < V) {
        blank_id = c->pad_id;
    } else {
        blank_id = 0u;
    }

    float *lp = (float *)malloc((size_t)T_enc * V * sizeof(float));
    if (!lp) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_linear_tensor(f, ctc_w, ctc_b, enc_out, lp, T_enc, ctx->n_threads);
    if (rc != Q4_AUD_OK) { free(lp); return rc; }

    /* Numerically stable per-frame log-softmax in-place */
    for (uint32_t t = 0u; t < T_enc; t++) {
        float *row = lp + (size_t)t * V;
        float mx = row[0];
        for (uint32_t v = 1u; v < V; v++) {
            if (row[v] > mx) mx = row[v];
        }
        double s = 0.0;
        for (uint32_t v = 0u; v < V; v++) s += exp((double)(row[v] - mx));
        const float lse = mx + (float)log(s > 1e-30 ? s : 1e-30);
        for (uint32_t v = 0u; v < V; v++) row[v] -= lse;
    }

    /* Filter non-special decoded tokens for CTC Forced Viterbi Alignment */
    uint32_t *toks = (n_gen > 0u) ? (uint32_t *)malloc((size_t)n_gen * sizeof(uint32_t)) : NULL;
    uint32_t M = 0u;
    bool viterbi_ok = (toks != NULL && n_gen > 0u);
    if (viterbi_ok) {
        for (uint32_t i = 0u; i < n_gen; i++) {
            const uint32_t id = gids[i];
            if (!ctx->vocab.pieces || id >= ctx->vocab.count || !ctx->vocab.pieces[id]) continue;
            if (coh2_is_special_piece(ctx->vocab.pieces[id])) continue;
            if (id >= V || id == blank_id) { viterbi_ok = false; break; }
            toks[M++] = id;
        }
        if (M == 0u) viterbi_ok = false;
    }
    if (viterbi_ok) {
        uint32_t min_f = M;
        for (uint32_t k = 1u; k < M; k++) {
            if (toks[k] == toks[k - 1u]) min_f++;
        }
        if (T_enc < min_f) viterbi_ok = false;
    }

    coh2_ctc_run_t *runs = (coh2_ctc_run_t *)calloc((size_t)(T_enc + M + 1u), sizeof(*runs));
    uint32_t n_runs = 0u;
    if (!runs) { free(lp); free(toks); return Q4_AUD_ERR_OOM; }

    if (viterbi_ok) {
        /* Exact CTC Forced Viterbi Alignment on extended state sequence [b, t0, b, t1, ..., t_{M-1}, b] */
        const uint32_t L = 2u * M + 1u;
        uint32_t *S = (uint32_t *)malloc((size_t)L * sizeof(uint32_t));
        float *dp_prev = (float *)malloc((size_t)L * sizeof(float));
        float *dp_cur  = (float *)malloc((size_t)L * sizeof(float));
        uint32_t *bp   = (uint32_t *)malloc((size_t)T_enc * L * sizeof(uint32_t));
        uint32_t *path = (uint32_t *)malloc((size_t)T_enc * sizeof(uint32_t));
        if (S && dp_prev && dp_cur && bp && path) {
            for (uint32_t s = 0u; s < L; s++) {
                S[s] = ((s & 1u) == 0u) ? blank_id : toks[s >> 1];
                dp_prev[s] = -1e30f;
            }
            dp_prev[0] = lp[S[0]];
            if (L > 1u) dp_prev[1] = lp[S[1]];
            for (uint32_t s = 0u; s < L; s++) bp[s] = s;

            for (uint32_t t = 1u; t < T_enc; t++) {
                const float *lrow = lp + (size_t)t * V;
                uint32_t *bprow   = bp + (size_t)t * L;
                for (uint32_t s = 0u; s < L; s++) {
                    float best_v = dp_prev[s];
                    uint32_t best_p = s;
                    if (s >= 1u && dp_prev[s - 1u] > best_v) {
                        best_v = dp_prev[s - 1u];
                        best_p = s - 1u;
                    }
                    if (s >= 2u && (s & 1u) != 0u && S[s] != S[s - 2u] && dp_prev[s - 2u] > best_v) {
                        best_v = dp_prev[s - 2u];
                        best_p = s - 2u;
                    }
                    dp_cur[s] = (best_v > -1e29f) ? (best_v + lrow[S[s]]) : -1e30f;
                    bprow[s]  = best_p;
                }
                memcpy(dp_prev, dp_cur, (size_t)L * sizeof(float));
            }

            uint32_t cur_s = (L >= 2u && dp_prev[L - 2u] > dp_prev[L - 1u]) ? (L - 2u) : (L - 1u);
            for (uint32_t t = T_enc; t > 0u; t--) {
                path[t - 1u] = cur_s;
                cur_s = bp[(size_t)(t - 1u) * L + cur_s];
            }

            for (uint32_t k = 0u; k < M; k++) {
                const uint32_t target_s = 2u * k + 1u;
                uint32_t f0 = T_enc, f1 = 0u, nf = 0u;
                float psum = 0.0f;
                for (uint32_t t = 0u; t < T_enc; t++) {
                    if (path[t] == target_s) {
                        if (f0 == T_enc) f0 = t;
                        f1 = t + 1u;
                        psum += expf(lp[(size_t)t * V + toks[k]]);
                        nf++;
                    }
                }
                if (nf > 0u) {
                    runs[n_runs].token_id = toks[k];
                    runs[n_runs].start_f  = f0;
                    runs[n_runs].end_f    = f1;
                    runs[n_runs].prob_sum = psum;
                    runs[n_runs].n_frames = nf;
                    n_runs++;
                }
            }
        }
        free(S); free(dp_prev); free(dp_cur); free(bp); free(path);
    }

    if (n_runs == 0u) {
        /* Fallback: CTC greedy frame collapse */
        uint32_t prev_id = blank_id;
        for (uint32_t t = 0u; t < T_enc; t++) {
            const float *lrow = lp + (size_t)t * V;
            uint32_t best = 0u;
            float best_lp = lrow[0];
            for (uint32_t v = 1u; v < V; v++) {
                if (lrow[v] > best_lp) { best_lp = lrow[v]; best = v; }
            }
            const float p = expf(best_lp);
            if (best == blank_id) {
                prev_id = blank_id;
                continue;
            }
            if (best == prev_id && n_runs > 0u && runs[n_runs - 1u].token_id == best) {
                runs[n_runs - 1u].end_f = t + 1u;
                runs[n_runs - 1u].prob_sum += p;
                runs[n_runs - 1u].n_frames++;
            } else {
                prev_id = best;
                if (ctx->vocab.pieces && best < ctx->vocab.count && ctx->vocab.pieces[best] &&
                    !coh2_is_special_piece(ctx->vocab.pieces[best])) {
                    runs[n_runs].token_id = best;
                    runs[n_runs].start_f  = t;
                    runs[n_runs].end_f    = t + 1u;
                    runs[n_runs].prob_sum = p;
                    runs[n_runs].n_frames = 1u;
                    n_runs++;
                }
            }
        }
    }

    free(lp);
    free(toks);
    if (n_runs == 0u) { free(runs); return Q4_AUD_OK; }

    /* Group SentencePiece subword runs into word segments using encoder-stride resolution */
    const double frame_ms = 1000.0 * (double)c->hop_length * (double)c->subsampling_factor
                          / (double)c->sample_rate;
    q4_asr_segment_t *segs = (q4_asr_segment_t *)calloc(n_runs, sizeof(*segs));
    if (!segs) { free(runs); return Q4_AUD_ERR_OOM; }

    uint32_t n_segs = 0u;
    size_t wcap = 128u, wlen = 0u;
    char *wbuf = (char *)malloc(wcap);
    if (!wbuf) { free(segs); free(runs); return Q4_AUD_ERR_OOM; }
    uint32_t wf0 = 0u, wf1 = 0u, wnf = 0u, prev_end_ms = 0u;
    float wpsum = 0.0f;

    for (uint32_t r = 0u; r <= n_runs; r++) {
        const char *pc = NULL;
        bool starts_new = (r == n_runs);
        if (r < n_runs) {
            const uint32_t id = runs[r].token_id;
            pc = (ctx->vocab.pieces && id < ctx->vocab.count) ? ctx->vocab.pieces[id] : NULL;
            if (!pc || !pc[0]) continue;
            if (pc[0] == ' ' && wlen > 0u) starts_new = true;
        }
        if (starts_new && wlen > 0u) {
            while (wlen > 0u && wbuf[wlen - 1u] == ' ') wlen--;
            if (wlen > 0u) {
                char *wt = (char *)malloc(wlen + 1u);
                if (!wt) {
                    for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
                    free(segs); free(wbuf); free(runs);
                    return Q4_AUD_ERR_OOM;
                }
                memcpy(wt, wbuf, wlen);
                wt[wlen] = '\0';
                uint32_t s_ms = (uint32_t)llround((double)wf0 * frame_ms);
                uint32_t e_ms = (uint32_t)llround((double)wf1 * frame_ms);
                if (s_ms < prev_end_ms) s_ms = prev_end_ms;
                if (s_ms > chunk_dur_ms) s_ms = chunk_dur_ms;
                if (e_ms < s_ms) e_ms = s_ms;
                if (e_ms > chunk_dur_ms) e_ms = chunk_dur_ms;
                prev_end_ms = e_ms;
                float conf = (wnf > 0u) ? (wpsum / (float)wnf) : 0.0f;
                if (conf < 0.0f) conf = 0.0f;
                if (conf > 1.0f) conf = 1.0f;

                segs[n_segs].text     = wt;
                segs[n_segs].start_ms = offset_ms + s_ms;
                segs[n_segs].end_ms   = offset_ms + e_ms;
                segs[n_segs].conf     = conf;
                n_segs++;
            }
            wlen = 0u; wf0 = 0u; wf1 = 0u; wnf = 0u; wpsum = 0.0f;
        }
        if (r == n_runs) break;

        const char *add = pc;
        if (wlen == 0u) {
            while (*add == ' ') add++;
        }
        const size_t alen = strlen(add);
        if (alen == 0u) continue;
        if (wlen + alen + 1u > wcap) {
            size_t nc = wcap * 2u;
            while (nc < wlen + alen + 1u) nc *= 2u;
            char *nb = (char *)realloc(wbuf, nc);
            if (!nb) {
                for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
                free(segs); free(wbuf); free(runs);
                return Q4_AUD_ERR_OOM;
            }
            wbuf = nb;
            wcap = nc;
        }
        if (wlen == 0u) wf0 = runs[r].start_f;
        wf1 = runs[r].end_f;
        wpsum += runs[r].prob_sum;
        wnf   += runs[r].n_frames;
        memcpy(wbuf + wlen, add, alen);
        wlen += alen;
    }

    free(wbuf);
    free(runs);
    if (n_segs == 0u) { free(segs); return Q4_AUD_OK; }
    *out_segs   = segs;
    *out_n_segs = n_segs;
    return Q4_AUD_OK;
}

/* Project [T_slice, enc_dim] -> dec.bridge -> per-layer CA K (post k_norm) & V */
static int coh2_compute_ca_kv_slice(const q4_asr_cohere2_ctx_t *ctx,
                                    const float *enc_slice,
                                    uint32_t T_slice,
                                    float *ca_k_out, /* [dec_layers, T_slice, ca_kv_dim] */
                                    float *ca_v_out) {
    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    if (!enc_slice || T_slice == 0u || !ca_k_out || !ca_v_out) return Q4_AUD_ERR_ARG;

    float *enc_proj = (float *)malloc((size_t)T_slice * c->dec_dim * sizeof(float));
    if (!enc_proj) return Q4_AUD_ERR_OOM;
    int rc = coh2_linear_cached(cc->dec_bridge_w, cc->dec_bridge_data, NULL,
                                enc_slice, enc_proj, T_slice, ctx->n_threads);
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    for (uint32_t l = 0u; l < c->dec_layers && rc == Q4_AUD_OK; l++) {
        const coh2_dec_layer_t *L = &cc->dec_layers[l];
        float *ck = ca_k_out + (size_t)l * T_slice * ca_kv_d;
        float *cv = ca_v_out + (size_t)l * T_slice * ca_kv_d;
        if (!L->ca_k_w || !L->ca_k_data || !L->ca_v_w || !L->ca_v_data ||
            L->ca_k_w->n_dims < 2u || L->ca_v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->ca_k_w->dims[0] != ca_kv_d || L->ca_k_w->dims[1] != c->dec_dim ||
            L->ca_v_w->dims[0] != ca_kv_d || L->ca_v_w->dims[1] != c->dec_dim) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        {
            const uint8_t *w_kv[2]  = { L->ca_k_data, L->ca_v_data };
            const uint32_t qt_kv[2] = { L->ca_k_w->qtype, L->ca_v_w->qtype };
            const uint32_t n_kv[2]  = { L->ca_k_w->dims[0], L->ca_v_w->dims[0] };
            const float   *b_kv[2]  = { NULL, NULL };
            float         *y_kv[2]  = { ck, cv };
            q4_aud_gemm_multi(2u, w_kv, qt_kv, n_kv, b_kv, y_kv, T_slice, c->dec_dim, enc_proj, ctx->n_threads);
        }
        if (L->ca_k_norm) {
            coh2_rmsnorm_per_head(ck, L->ca_k_norm, T_slice, c->dec_ca_kv_heads, c->dec_head_dim, c->rms_norm_eps);
        }
    }
    free(enc_proj);
    return rc;
}

/* Shared 4L/8L autoregressive decoder from precomputed Cross-Attention K/V caches */
static int coh2_decode_from_ca_kv(const q4_asr_cohere2_ctx_t *ctx,
                                  const float *ca_k,      /* [dec_layers, T_enc, ca_kv_dim] */
                                  const float *ca_v,      /* [dec_layers, T_enc, ca_kv_dim] */
                                  uint32_t T_enc,
                                  const float *enc_out_opt,
                                  const float *pcm_opt,
                                  size_t n_samples,
                                  uint32_t chunk_offset_ms,
                                  const char *lang_hint_opt,
                                  char out_prompt_lang_opt[16],
                                  char **out_text,
                                  uint32_t *out_n_tokens,
                                  q4_asr_segment_t **out_segs,
                                  uint32_t *out_n_segs) {
    *out_text     = NULL;
    *out_n_tokens = 0u;
    if (out_segs)   *out_segs   = NULL;
    if (out_n_segs) *out_n_segs = 0u;

    const coh2_cfg_t *c = &ctx->cfg;
    const coh2_cache_t *cc = &ctx->cache;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *emb_te = cc->dec_embed_te;
    const q4_audio_tensor_entry_t *lm_te  = cc->dec_lm_te;
    if (!emb_te || !lm_te || !cc->dec_lm_data) return Q4_AUD_ERR_NOTFOUND;
    if (lm_te->n_dims < 2u || lm_te->dims[0] != c->vocab_size || lm_te->dims[1] != c->dec_dim) {
        return Q4_AUD_ERR_FORMAT;
    }

    const uint32_t max_new = (c->max_length > 0u && c->max_length <= 4096u) ? c->max_length : 512u;
    const uint32_t max_seq = 6u + max_new;
    const uint32_t sa_kv_d = c->dec_kv_heads * c->dec_head_dim;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    coh2_dec_caches_t dc;
    memset(&dc, 0, sizeof(dc));
    dc.n_layers  = c->dec_layers;
    dc.max_seq   = max_seq;
    dc.sa_kv_dim = sa_kv_d;
    dc.T_enc     = T_enc;
    dc.ca_kv_dim = ca_kv_d;
    dc.sa_k = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.sa_v = (float *)calloc((size_t)dc.n_layers * max_seq * sa_kv_d, sizeof(float));
    dc.ca_k = (float *)(uintptr_t)ca_k; /* borrowed read-only during decode */
    dc.ca_v = (float *)(uintptr_t)ca_v;
    if (!dc.sa_k || !dc.sa_v) {
        free(dc.sa_k); free(dc.sa_v);
        return Q4_AUD_ERR_OOM;
    }

    coh2_dec_ws_t dec_ws;
    const uint32_t max_sc = (max_seq > T_enc) ? max_seq : T_enc;
    if (!coh2_dec_ws_alloc(&dec_ws, c, max_sc)) {
        free(dc.sa_k); free(dc.sa_v);
        return Q4_AUD_ERR_OOM;
    }

    float *h_cur   = (float *)malloc((size_t)c->dec_dim * sizeof(float));
    float *h_norm  = (float *)malloc((size_t)c->dec_dim * sizeof(float));
    float *logits  = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    uint32_t *gids = (uint32_t *)malloc((size_t)max_new * sizeof(uint32_t));
    if (!h_cur || !h_norm || !logits || !gids) {
        free(h_cur); free(h_norm); free(logits); free(gids);
        coh2_dec_ws_free(&dec_ws);
        free(dc.sa_k); free(dc.sa_v);
        return Q4_AUD_ERR_OOM;
    }

    const double chunk_sec = (double)n_samples / (double)c->sample_rate;
    uint32_t prompt[6];
    coh2_select_prompt_tokens(c, lang_hint_opt, chunk_sec, prompt, out_prompt_lang_opt);

    int rc = Q4_AUD_OK;
    uint32_t pos = 0u;
    for (int i = 0; i < 6 && rc == Q4_AUD_OK; i++) {
        rc = q4_aud_tensor_row_to_f32(f, emb_te, prompt[i], h_cur, c->dec_dim);
        if (rc != Q4_AUD_OK) break;
        rc = coh2_dec_step(ctx, &dc, &dec_ws, h_cur, pos++);
    }

    uint32_t n_gen = 0u;
    bool hit_nospeech = false;
    for (uint32_t step = 0u; step < max_new && rc == Q4_AUD_OK; step++) {
        q4_aud_rmsnorm(h_cur, cc->dec_final_norm, h_norm, 1u, c->dec_dim, c->rms_norm_eps);
        q4_aud_gemv(cc->dec_lm_data, lm_te->qtype, lm_te->dims[0], lm_te->dims[1],
                    NULL, h_norm, logits, ctx->n_threads);

        const uint32_t best = coh2_argmax_f32(logits, c->vocab_size);
        if (best == c->nospeech_id) {
            hit_nospeech = true;
            break;
        }
        if (best == c->eos_id) break;
        gids[n_gen++] = best;
        if (step + 1u >= max_new) break;

        rc = q4_aud_tensor_row_to_f32(f, emb_te, best, h_cur, c->dec_dim);
        if (rc != Q4_AUD_OK) break;
        rc = coh2_dec_step(ctx, &dc, &dec_ws, h_cur, pos++);
    }

    free(h_cur); free(h_norm); free(logits);
    coh2_dec_ws_free(&dec_ws);
    free(dc.sa_k); free(dc.sa_v);
    if (rc != Q4_AUD_OK) { free(gids); return rc; }

    if (hit_nospeech && n_gen == 0u) {
        free(gids);
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    /* Detokenize SentencePiece UTF-8 pieces cleanly (skip control tokens, trim leading space) */
    size_t cap = 64u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = gids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            cap += strlen(ctx->vocab.pieces[id]);
        }
    }
    char *raw_txt = (char *)calloc(cap, 1u);
    if (!raw_txt) { free(gids); return Q4_AUD_ERR_OOM; }
    size_t tpos = 0u;
    for (uint32_t i = 0u; i < n_gen; i++) {
        const uint32_t id = gids[i];
        if (ctx->vocab.pieces && id < ctx->vocab.count && ctx->vocab.pieces[id]) {
            const char *pc = ctx->vocab.pieces[id];
            if (coh2_is_special_piece(pc)) continue;
            const size_t pl = strlen(pc);
            if (tpos + pl < cap) { memcpy(raw_txt + tpos, pc, pl); tpos += pl; }
        }
    }
    raw_txt[tpos] = '\0';

    size_t s0 = 0u;
    while (raw_txt[s0] == ' ') s0++;
    size_t s1 = tpos;
    while (s1 > s0 && raw_txt[s1 - 1u] == ' ') s1--;
    const size_t flen = s1 - s0;
    if (s0 > 0u) memmove(raw_txt, raw_txt + s0, flen);
    raw_txt[flen] = '\0';

    /* Monotonic Timestamp Alignment: optional aux_ctc Viterbi/Greedy -> VAD-energy fallback */
    if (out_segs && out_n_segs && flen > 0u) {
        const uint32_t chunk_dur_ms = (uint32_t)llround(chunk_sec * 1000.0);
        q4_asr_segment_t *csegs = NULL;
        uint32_t cn = 0u;
        if (enc_out_opt && c->has_aux_ctc) {
            (void)coh2_align_aux_ctc(ctx, enc_out_opt, T_enc, gids, n_gen,
                                     chunk_dur_ms, chunk_offset_ms, &csegs, &cn);
        }
        if (cn == 0u && pcm_opt && n_samples > 0u) {
            (void)q4_asr_build_vad_segments(pcm_opt, n_samples, c->sample_rate,
                                            chunk_offset_ms, raw_txt, &csegs, &cn);
        }
        *out_segs   = csegs;
        *out_n_segs = cn;
    }

    free(gids);
    *out_text     = raw_txt;
    *out_n_tokens = n_gen;
    return Q4_AUD_OK;
}

static int coh2_transcribe_chunk(const q4_asr_cohere2_ctx_t *ctx,
                                 const float *pcm_16k,
                                 size_t n_samples,
                                 uint32_t chunk_offset_ms,
                                 const char *lang_hint_opt,
                                 char out_prompt_lang_opt[16],
                                 char **out_text,
                                 uint32_t *out_n_tokens,
                                 q4_asr_segment_t **out_segs,
                                 uint32_t *out_n_segs) {
    *out_text     = NULL;
    *out_n_tokens = 0u;
    if (out_segs)   *out_segs   = NULL;
    if (out_n_segs) *out_n_segs = 0u;
    const coh2_cfg_t *c = &ctx->cfg;

    /* 0a. Ultra-short clip guard (< 80 ms = < 1280 samples @ 16 kHz = < 1 encoder frame) */
    size_t min_samples = (size_t)(((uint64_t)c->sample_rate * 80ULL) / 1000ULL);
    if (min_samples == 0u) min_samples = 1u;
    if (n_samples < min_samples) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    /* 0b. Non-finite sample sanitization + digital silence gate (-80 dBFS: peak or RMS < 1e-4) */
    float peak = 0.0f;
    double sum_sq = 0.0;
    bool has_nonfinite = false;
    for (size_t i = 0u; i < n_samples; i++) {
        float v = pcm_16k[i];
        if (!isfinite(v)) {
            has_nonfinite = true;
            continue;
        }
        const float av = fabsf(v);
        if (av > peak) peak = av;
        sum_sq += (double)v * (double)v;
    }
    const float rms = (n_samples > 0u) ? (float)sqrt(sum_sq / (double)n_samples) : 0.0f;
    if (peak < 1e-4f || rms < 1e-4f) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        *out_text     = empty;
        *out_n_tokens = 0u;
        return Q4_AUD_OK;
    }

    float *clean_owned = NULL;
    const float *pcm_use = pcm_16k;
    if (has_nonfinite) {
        clean_owned = (float *)malloc(n_samples * sizeof(float));
        if (!clean_owned) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < n_samples; i++) {
            clean_owned[i] = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        }
        pcm_use = clean_owned;
    }

    /* 1. 128-bin Cohere log-Mel spectrogram */
    float *mel_tm = NULL;
    uint32_t T_mel = 0u;
    int rc = q4_aud_mel_cohere_128(pcm_use, n_samples, c->sample_rate,
                                   c->n_fft, c->win_length, c->hop_length,
                                   c->n_mel_bins, c->preemphasis,
                                   ctx->fb, ctx->window, &mel_tm, &T_mel);
    if (rc != Q4_AUD_OK) { free(clean_owned); return rc; }

    /* 2. FastConformer Encoder -> [T_enc, enc_dim] */
    float *enc_out = NULL;
    uint32_t T_enc = 0u;
    rc = coh2_run_encoder_ex(ctx, mel_tm, T_mel, 0u, &enc_out, &T_enc);
    free(mel_tm);
    if (rc != Q4_AUD_OK) { free(clean_owned); return rc; }

    /* 3. Encoder bridge + Cross-Attention K/V precompute */
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    float *ca_k = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    float *ca_v = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
    if (!ca_k || !ca_v) {
        free(clean_owned); free(enc_out); free(ca_k); free(ca_v);
        return Q4_AUD_ERR_OOM;
    }
    rc = coh2_compute_ca_kv_slice(ctx, enc_out, T_enc, ca_k, ca_v);
    if (!c->has_aux_ctc) {
        free(enc_out);
        enc_out = NULL;
    }
    if (rc != Q4_AUD_OK) {
        free(clean_owned); free(enc_out); free(ca_k); free(ca_v);
        return rc;
    }

    /* 4. Shared 4L/8L Decoder + Detokenizer + Alignment */
    rc = coh2_decode_from_ca_kv(ctx, ca_k, ca_v, T_enc, enc_out, pcm_use, n_samples,
                                chunk_offset_ms, lang_hint_opt, out_prompt_lang_opt,
                                out_text, out_n_tokens, out_segs, out_n_segs);
    free(clean_owned);
    free(enc_out);
    free(ca_k);
    free(ca_v);
    return rc;
}

static size_t coh2_find_quiet_split(const float *pcm, size_t search_start, size_t search_end, uint32_t sr) {
    const size_t win = (size_t)(sr / 10u); /* 100 ms window = 1600 samples @ 16 kHz */
    if (search_end <= search_start + win) return (search_start + search_end) / 2u;

    double best_e = 1e30;
    size_t best_i = search_start;
    for (size_t i = search_start; i + win <= search_end; i += win) {
        double sum2 = 0.0;
        for (size_t k = 0u; k < win; k++) {
            const double v = (double)pcm[i + k];
            sum2 += v * v;
        }
        if (sum2 < best_e) {
            best_e = sum2;
            best_i = i + win / 2u;
        }
    }
    return best_i;
}

/* =========================================================================
 * 6. Pre-Resolved Tensor/Norm Cache & Lifecycle Entry Points
 * ========================================================================= */

static void coh2_cache_free(q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return;
    coh2_cache_t *cc = &ctx->cache;
    free(cc->pre_w0); free(cc->pre_b0);
    free(cc->pre_w2); free(cc->pre_b2);
    free(cc->pre_w3); free(cc->pre_b3);
    free(cc->pre_w5); free(cc->pre_b5);
    free(cc->pre_w6); free(cc->pre_b6);
    free(cc->pre_out_b);
    if (cc->enc_layers) {
        for (uint32_t l = 0u; l < cc->n_enc_layers; l++) {
            coh2_enc_layer_t *L = &cc->enc_layers[l];
            free(L->norm_ff1); free(L->norm_attn); free(L->norm_conv); free(L->norm_ff2);
            free(L->ff1_gate_b); free(L->ff1_up_b); free(L->ff1_down_b);
            free(L->attn_o_b); free(L->attn_q_norm); free(L->attn_k_norm);
            free(L->conv_pw1_b); free(L->conv_dw_wt); free(L->conv_dw_b); free(L->conv_pw2_b);
            free(L->ff2_gate_b); free(L->ff2_up_b); free(L->ff2_down_b);
        }
        free(cc->enc_layers);
    }
    free(cc->enc_final_norm);
    free(cc->dec_final_norm);
    if (cc->dec_layers) {
        for (uint32_t l = 0u; l < cc->n_dec_layers; l++) {
            coh2_dec_layer_t *L = &cc->dec_layers[l];
            free(L->norm_sa); free(L->sa_q_norm); free(L->sa_k_norm);
            free(L->norm_ca); free(L->ca_q_norm); free(L->ca_k_norm);
            free(L->norm_ffn);
        }
        free(cc->dec_layers);
    }
    memset(cc, 0, sizeof(*cc));
}

static void coh2_resolve_lin(const q4_audio_file_t *f, const char *w_name, const char *b_name_opt,
                             const q4_audio_tensor_entry_t **out_w, const uint8_t **out_data, float **out_b) {
    *out_w    = q4_aud_find_tensor(f, w_name);
    *out_data = (*out_w) ? q4_aud_tensor_data(f, *out_w) : NULL;
    if (out_b) {
        *out_b = NULL;
        if (b_name_opt && *out_w && (*out_w)->n_dims >= 2u) {
            (void)coh2_load_vec_f32(f, b_name_opt, (*out_w)->dims[0], out_b);
        }
    }
}

static bool coh2_cache_init(q4_asr_cohere2_ctx_t *ctx) {
    const q4_audio_file_t *f = ctx->file;
    const coh2_cfg_t *c = &ctx->cfg;
    coh2_cache_t *cc = &ctx->cache;
    memset(cc, 0, sizeof(*cc));

    const uint32_t C = c->subsampling_conv_ch;
    uint32_t n_stages = 3u;
    if (c->subsampling_factor <= 2u)      n_stages = 1u;
    else if (c->subsampling_factor <= 4u) n_stages = 2u;

    (void)coh2_load_vec_f32(f, "enc.pre.conv0.w", C * 9u, &cc->pre_w0);
    (void)coh2_load_vec_f32(f, "enc.pre.conv0.b", C,      &cc->pre_b0);
    if (n_stages >= 2u) {
        (void)coh2_load_vec_f32(f, "enc.pre.conv2.w", C * 9u, &cc->pre_w2);
        (void)coh2_load_vec_f32(f, "enc.pre.conv2.b", C,      &cc->pre_b2);
        (void)coh2_load_vec_f32(f, "enc.pre.conv3.w", C * C,  &cc->pre_w3);
        (void)coh2_load_vec_f32(f, "enc.pre.conv3.b", C,      &cc->pre_b3);
    }
    if (n_stages >= 3u) {
        (void)coh2_load_vec_f32(f, "enc.pre.conv5.w", C * 9u, &cc->pre_w5);
        (void)coh2_load_vec_f32(f, "enc.pre.conv5.b", C,      &cc->pre_b5);
        (void)coh2_load_vec_f32(f, "enc.pre.conv6.w", C * C,  &cc->pre_w6);
        (void)coh2_load_vec_f32(f, "enc.pre.conv6.b", C,      &cc->pre_b6);
    }
    coh2_resolve_lin(f, "enc.pre.out.w", "enc.pre.out.b", &cc->pre_out_w, &cc->pre_out_data, &cc->pre_out_b);

    const uint32_t D   = c->enc_dim;
    const uint32_t HD  = c->enc_head_dim;
    const uint32_t K   = c->enc_conv_kernel;
    if (c->enc_layers > 0u) {
        cc->enc_layers = (coh2_enc_layer_t *)calloc(c->enc_layers, sizeof(coh2_enc_layer_t));
        if (!cc->enc_layers) { coh2_cache_free(ctx); return false; }
        cc->n_enc_layers = c->enc_layers;
        for (uint32_t l = 0u; l < c->enc_layers; l++) {
            coh2_enc_layer_t *L = &cc->enc_layers[l];
            char nw[64], nb[64];

            snprintf(nw, sizeof(nw), "enc.L%u.norm_ff1",  l); (void)coh2_load_vec_f32(f, nw, D, &L->norm_ff1);
            snprintf(nw, sizeof(nw), "enc.L%u.norm_attn", l); (void)coh2_load_vec_f32(f, nw, D, &L->norm_attn);
            snprintf(nw, sizeof(nw), "enc.L%u.norm_conv", l); (void)coh2_load_vec_f32(f, nw, D, &L->norm_conv);
            snprintf(nw, sizeof(nw), "enc.L%u.norm_ff2",  l); (void)coh2_load_vec_f32(f, nw, D, &L->norm_ff2);

            snprintf(nw, sizeof(nw), "enc.L%u.ff1.gate.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.gate.b", l);
            coh2_resolve_lin(f, nw, nb, &L->ff1_gate_w, &L->ff1_gate_data, &L->ff1_gate_b);
            snprintf(nw, sizeof(nw), "enc.L%u.ff1.up.w",   l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.up.b",   l);
            coh2_resolve_lin(f, nw, nb, &L->ff1_up_w,   &L->ff1_up_data,   &L->ff1_up_b);
            snprintf(nw, sizeof(nw), "enc.L%u.ff1.down.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff1.down.b", l);
            coh2_resolve_lin(f, nw, nb, &L->ff1_down_w, &L->ff1_down_data, &L->ff1_down_b);

            snprintf(nw, sizeof(nw), "enc.L%u.attn.q.w", l); coh2_resolve_lin(f, nw, NULL, &L->attn_q_w, &L->attn_q_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.k.w", l); coh2_resolve_lin(f, nw, NULL, &L->attn_k_w, &L->attn_k_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.v.w", l); coh2_resolve_lin(f, nw, NULL, &L->attn_v_w, &L->attn_v_data, NULL);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.o.w", l); snprintf(nb, sizeof(nb), "enc.L%u.attn.o.b", l);
            coh2_resolve_lin(f, nw, nb, &L->attn_o_w, &L->attn_o_data, &L->attn_o_b);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.q_norm", l); (void)coh2_load_vec_f32(f, nw, HD, &L->attn_q_norm);
            snprintf(nw, sizeof(nw), "enc.L%u.attn.k_norm", l); (void)coh2_load_vec_f32(f, nw, HD, &L->attn_k_norm);
            if (L->attn_q_norm && HD > 0u) {
                /* Fold 1/sqrt(HD) into per-head q_norm once at load time (whisper.cpp#4244) */
                coh2_scale_inplace_f32(L->attn_q_norm, HD, 1.0f / sqrtf((float)HD));
                L->attn_q_scale_folded = true;
            }

            snprintf(nw, sizeof(nw), "enc.L%u.conv_pw1.w", l); snprintf(nb, sizeof(nb), "enc.L%u.conv_pw1.b", l);
            coh2_resolve_lin(f, nw, nb, &L->conv_pw1_w, &L->conv_pw1_data, &L->conv_pw1_b);
            snprintf(nw, sizeof(nw), "enc.L%u.conv_pw2.w", l); snprintf(nb, sizeof(nb), "enc.L%u.conv_pw2.b", l);
            coh2_resolve_lin(f, nw, nb, &L->conv_pw2_w, &L->conv_pw2_data, &L->conv_pw2_b);

            /* Pre-load & transpose conv_dw.w [D, K] -> conv_dw_wt [K, D] for unit-stride NEON FMA */
            float *dw_raw = NULL;
            snprintf(nw, sizeof(nw), "enc.L%u.conv_dw.w", l);
            if (coh2_load_vec_f32(f, nw, D * K, &dw_raw) == Q4_AUD_OK && dw_raw) {
                L->conv_dw_wt = (float *)malloc((size_t)K * D * sizeof(float));
                if (!L->conv_dw_wt) { free(dw_raw); coh2_cache_free(ctx); return false; }
                for (uint32_t d = 0u; d < D; d++) {
                    for (uint32_t k = 0u; k < K; k++) {
                        L->conv_dw_wt[(size_t)k * D + d] = dw_raw[(size_t)d * K + k];
                    }
                }
                free(dw_raw);
            }
            snprintf(nw, sizeof(nw), "enc.L%u.conv_dw.b", l); (void)coh2_load_vec_f32(f, nw, D, &L->conv_dw_b);

            snprintf(nw, sizeof(nw), "enc.L%u.ff2.gate.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.gate.b", l);
            coh2_resolve_lin(f, nw, nb, &L->ff2_gate_w, &L->ff2_gate_data, &L->ff2_gate_b);
            snprintf(nw, sizeof(nw), "enc.L%u.ff2.up.w",   l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.up.b",   l);
            coh2_resolve_lin(f, nw, nb, &L->ff2_up_w,   &L->ff2_up_data,   &L->ff2_up_b);
            snprintf(nw, sizeof(nw), "enc.L%u.ff2.down.w", l); snprintf(nb, sizeof(nb), "enc.L%u.ff2.down.b", l);
            coh2_resolve_lin(f, nw, nb, &L->ff2_down_w, &L->ff2_down_data, &L->ff2_down_b);
        }
    }
    (void)coh2_load_vec_f32(f, "enc.final_norm", D, &cc->enc_final_norm);

    coh2_resolve_lin(f, "dec.bridge", NULL, &cc->dec_bridge_w, &cc->dec_bridge_data, NULL);
    cc->dec_embed_te = q4_aud_find_tensor(f, "dec.embed");
    cc->dec_lm_te    = q4_aud_find_tensor(f, "dec.lm_head");
    if (!cc->dec_lm_te) cc->dec_lm_te = cc->dec_embed_te;
    cc->dec_lm_data  = cc->dec_lm_te ? q4_aud_tensor_data(f, cc->dec_lm_te) : NULL;
    (void)coh2_load_vec_f32(f, "dec.final_norm", c->dec_dim, &cc->dec_final_norm);

    const uint32_t DD  = c->dec_dim;
    const uint32_t DHD = c->dec_head_dim;
    if (c->dec_layers > 0u) {
        cc->dec_layers = (coh2_dec_layer_t *)calloc(c->dec_layers, sizeof(coh2_dec_layer_t));
        if (!cc->dec_layers) { coh2_cache_free(ctx); return false; }
        cc->n_dec_layers = c->dec_layers;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            coh2_dec_layer_t *L = &cc->dec_layers[l];
            char nw[64];
            snprintf(nw, sizeof(nw), "dec.L%u.norm_sa",    l); (void)coh2_load_vec_f32(f, nw, DD,  &L->norm_sa);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.q.w",     l); coh2_resolve_lin(f, nw, NULL, &L->sa_q_w, &L->sa_q_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.k.w",     l); coh2_resolve_lin(f, nw, NULL, &L->sa_k_w, &L->sa_k_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.v.w",     l); coh2_resolve_lin(f, nw, NULL, &L->sa_v_w, &L->sa_v_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.q_norm",  l); (void)coh2_load_vec_f32(f, nw, DHD, &L->sa_q_norm);
            snprintf(nw, sizeof(nw), "dec.L%u.sa.k_norm",  l); (void)coh2_load_vec_f32(f, nw, DHD, &L->sa_k_norm);
            if (L->sa_q_norm && DHD > 0u) {
                coh2_scale_inplace_f32(L->sa_q_norm, DHD, 1.0f / sqrtf((float)DHD));
                L->sa_q_scale_folded = true;
            }
            snprintf(nw, sizeof(nw), "dec.L%u.sa.o.w",     l); coh2_resolve_lin(f, nw, NULL, &L->sa_o_w, &L->sa_o_data, NULL);

            snprintf(nw, sizeof(nw), "dec.L%u.norm_ca",    l); (void)coh2_load_vec_f32(f, nw, DD,  &L->norm_ca);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.q.w",     l); coh2_resolve_lin(f, nw, NULL, &L->ca_q_w, &L->ca_q_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.k.w",     l); coh2_resolve_lin(f, nw, NULL, &L->ca_k_w, &L->ca_k_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.v.w",     l); coh2_resolve_lin(f, nw, NULL, &L->ca_v_w, &L->ca_v_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.q_norm",  l); (void)coh2_load_vec_f32(f, nw, DHD, &L->ca_q_norm);
            snprintf(nw, sizeof(nw), "dec.L%u.ca.k_norm",  l); (void)coh2_load_vec_f32(f, nw, DHD, &L->ca_k_norm);
            if (L->ca_q_norm && DHD > 0u) {
                coh2_scale_inplace_f32(L->ca_q_norm, DHD, 1.0f / sqrtf((float)DHD));
                L->ca_q_scale_folded = true;
            }
            snprintf(nw, sizeof(nw), "dec.L%u.ca.o.w",     l); coh2_resolve_lin(f, nw, NULL, &L->ca_o_w, &L->ca_o_data, NULL);

            snprintf(nw, sizeof(nw), "dec.L%u.norm_ffn",   l); (void)coh2_load_vec_f32(f, nw, DD,  &L->norm_ffn);
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.gate.w", l); coh2_resolve_lin(f, nw, NULL, &L->ffn_gate_w, &L->ffn_gate_data, NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.up.w",   l); coh2_resolve_lin(f, nw, NULL, &L->ffn_up_w,   &L->ffn_up_data,   NULL);
            snprintf(nw, sizeof(nw), "dec.L%u.ffn.down.w", l); coh2_resolve_lin(f, nw, NULL, &L->ffn_down_w, &L->ffn_down_data, NULL);
        }
    }

    cc->ready = true;
    return true;
}

int q4_asr_cohere2_open_from_file(q4_audio_file_t *f,
                                  int n_threads,
                                  q4_asr_cohere2_ctx_t **out_ctx,
                                  char *err_buf,
                                  size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!f || !out_ctx) return Q4_AUD_ERR_ARG;

    q4_asr_cohere2_ctx_t *ctx = (q4_asr_cohere2_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return Q4_AUD_ERR_OOM;
    ctx->file      = f;
    ctx->n_threads = (n_threads > 0) ? n_threads : 4;

    /* Canonical Cohere Transcribe 2.0 Nano defaults (overridden by meta_json & tensor dims) */
    coh2_cfg_t *c = &ctx->cfg;
    c->sample_rate          = f->hdr.sample_rate ? f->hdr.sample_rate : 16000u;
    c->n_mel_bins           = f->hdr.n_mel_bins  ? f->hdr.n_mel_bins  : 128u;
    c->n_fft                = f->hdr.n_fft       ? f->hdr.n_fft       : 512u;
    c->hop_length           = f->hdr.hop_length  ? f->hdr.hop_length  : 160u;
    c->win_length           = 400u;
    c->preemphasis          = 0.97f;
    c->max_audio_clip_s     = 35.0f;
    c->overlap_chunk_second = 5.0f;
    c->subsampling_factor   = 8u;
    c->subsampling_conv_ch  = 256u;
    c->enc_layers           = 24u;
    c->enc_dim              = 768u;
    c->enc_heads            = 8u;
    c->enc_ffn_dim          = 2304u;
    c->enc_conv_kernel      = 9u;
    c->enc_ff_scale         = 0.5f;
    c->dec_layers           = 4u;
    c->dec_dim              = 1024u;
    c->dec_heads            = 8u;
    c->dec_kv_heads         = 4u;
    c->dec_ca_kv_heads      = 8u;
    c->dec_head_dim         = 128u;
    c->dec_ffn_dim          = 3072u;
    c->vocab_size           = 16384u;
    c->max_length           = 512u;
    c->rms_norm_eps         = 2.44140625e-10f;
    c->rope_theta           = 10000.0f;

    /* Verified Cohere Transcribe 2.0 special token IDs */
    c->nospeech_id          = 1u;
    c->pad_id               = 2u;
    c->eos_id               = 3u;
    c->bos_id               = 4u;
    c->startoftranscript_id = 4u;
    c->pnc_id               = 5u;
    c->nopnc_id             = 6u;
    c->startofcontext_id    = 7u;
    c->unklang_id           = 21u;
    c->ar_id                = 28u;
    c->en_id                = 62u;
    c->verbatim_id          = 221u;
    c->clean_id             = 222u;
    c->decoder_start_id     = 13764u;

    /* Built-in 14-language defaults (overridden verbatim by meta_json lang_ids) */
    coh2_set_lang(c, "ar", 28u);  coh2_set_lang(c, "de", 76u);  coh2_set_lang(c, "el", 77u);
    coh2_set_lang(c, "en", 62u);  coh2_set_lang(c, "es", 169u); coh2_set_lang(c, "fr", 69u);
    coh2_set_lang(c, "it", 97u);  coh2_set_lang(c, "ja", 98u);  coh2_set_lang(c, "ko", 110u);
    coh2_set_lang(c, "nl", 60u);  coh2_set_lang(c, "pl", 148u); coh2_set_lang(c, "pt", 149u);
    coh2_set_lang(c, "vi", 194u); coh2_set_lang(c, "zh", 50u);

    bool meta_has_enc_layers = false;
    bool meta_has_dec_layers = false;
    bool meta_has_sub_factor = false;

    if (f->meta_json) {
        /* Support both HuggingFace/packer aliases (n_layers, d_model, n_heads, ffn_dim, ...)
         * and canonical Q4AU keys (enc_layers, enc_dim, ...; canonical takes precedence). */
        (void)q4_aud_meta_get_u32(f->meta_json, "win_length",           &c->win_length);
        (void)q4_aud_meta_get_f32(f->meta_json, "preemphasis",          &c->preemphasis);
        (void)q4_aud_meta_get_f32(f->meta_json, "max_audio_clip_s",     &c->max_audio_clip_s);
        (void)q4_aud_meta_get_f32(f->meta_json, "overlap_chunk_second", &c->overlap_chunk_second);
        if (q4_aud_meta_get_u32(f->meta_json,   "subsampling_factor",   &c->subsampling_factor)) {
            meta_has_sub_factor = true;
        }
        (void)q4_aud_meta_get_u32(f->meta_json, "subsampling_conv_ch",  &c->subsampling_conv_ch);
        if (q4_aud_meta_get_u32(f->meta_json,   "n_layers",             &c->enc_layers)) meta_has_enc_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "encoder_layers",       &c->enc_layers)) meta_has_enc_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "enc_layers",           &c->enc_layers)) meta_has_enc_layers = true;
        (void)q4_aud_meta_get_u32(f->meta_json, "d_model",              &c->enc_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_dim",              &c->enc_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "n_heads",              &c->enc_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_heads",            &c->enc_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "ffn_dim",              &c->enc_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_ffn_dim",          &c->enc_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "enc_conv_kernel",      &c->enc_conv_kernel);
        (void)q4_aud_meta_get_f32(f->meta_json, "enc_ff_scale",         &c->enc_ff_scale);
        if (q4_aud_meta_get_u32(f->meta_json,   "decoder_layers",       &c->dec_layers)) meta_has_dec_layers = true;
        if (q4_aud_meta_get_u32(f->meta_json,   "dec_layers",           &c->dec_layers)) meta_has_dec_layers = true;
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_d_model",      &c->dec_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_dim",              &c->dec_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_heads",        &c->dec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_heads",            &c->dec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_kv_heads",         &c->dec_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_ca_kv_heads",      &c->dec_ca_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_head_dim",         &c->dec_head_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_ffn_dim",      &c->dec_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "dec_ffn_dim",          &c->dec_ffn_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "vocab_size",           &c->vocab_size);
        (void)q4_aud_meta_get_u32(f->meta_json, "max_length",           &c->max_length);
        (void)q4_aud_meta_get_f32(f->meta_json, "rms_norm_eps",         &c->rms_norm_eps);
        (void)q4_aud_meta_get_f32(f->meta_json, "rope_theta",           &c->rope_theta);
        (void)q4_aud_meta_get_u32(f->meta_json, "nospeech_id",          &c->nospeech_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "pad_id",               &c->pad_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "eos_id",               &c->eos_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "bos_id",               &c->bos_id);
        c->startoftranscript_id = c->bos_id;
        (void)q4_aud_meta_get_u32(f->meta_json, "startoftranscript_id", &c->startoftranscript_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "pnc_id",               &c->pnc_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "nopnc_id",             &c->nopnc_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "startofcontext_id",    &c->startofcontext_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "unklang_id",           &c->unklang_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "ar_id",                &c->ar_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "en_id",                &c->en_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "verbatim_id",          &c->verbatim_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "clean_id",             &c->clean_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "decoder_start_id",     &c->decoder_start_id);
        if (q4_aud_meta_get_u32(f->meta_json,   "aux_ctc_blank_id",     &c->aux_ctc_blank_id)) {
            c->has_aux_ctc_blank_id = true;
        }
        coh2_set_lang(c, "ar", c->ar_id);
        coh2_set_lang(c, "en", c->en_id);
        coh2_parse_lang_ids_json(f->meta_json, c);
    }

    /* Cross-check actual tensor shapes for Nano / 2B Pro Pack / synthetic mini packs */
    const q4_audio_tensor_entry_t *emb = q4_aud_find_tensor(f, "dec.embed");
    if (emb && emb->n_dims >= 2u) {
        c->vocab_size = emb->dims[0];
        c->dec_dim    = emb->dims[1];
    }
    const q4_audio_tensor_entry_t *br = q4_aud_find_tensor(f, "dec.bridge");
    if (br && br->n_dims >= 2u) {
        c->dec_dim = br->dims[0];
        c->enc_dim = br->dims[1];
    }
    const q4_audio_tensor_entry_t *c0 = q4_aud_find_tensor(f, "enc.pre.conv0.w");
    if (c0 && c0->n_dims >= 1u) {
        c->subsampling_conv_ch = c0->dims[0];
    }
    /* Auto-detect 2x/4x/8x subsampling from pre-encode conv tensors if omitted in meta_json */
    if (!meta_has_sub_factor) {
        if (q4_aud_find_tensor(f, "enc.pre.conv5.w"))      c->subsampling_factor = 8u;
        else if (q4_aud_find_tensor(f, "enc.pre.conv2.w")) c->subsampling_factor = 4u;
        else                                               c->subsampling_factor = 2u;
    } else {
        if (c->subsampling_factor != 2u && c->subsampling_factor != 4u && c->subsampling_factor != 8u) {
            c->subsampling_factor = 8u;
        }
    }
    /* Auto-count enc_layers / dec_layers from tensor table if omitted in meta_json */
    if (!meta_has_enc_layers) {
        uint32_t nl = 0u;
        for (uint32_t l = 0u; l < 128u; l++) {
            char nm[48];
            snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);
            if (!q4_aud_find_tensor(f, nm)) break;
            nl = l + 1u;
        }
        if (nl > 0u) c->enc_layers = nl;
    }
    if (!meta_has_dec_layers) {
        uint32_t nl = 0u;
        for (uint32_t l = 0u; l < 64u; l++) {
            char nm[48];
            snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);
            if (!q4_aud_find_tensor(f, nm)) break;
            nl = l + 1u;
        }
        if (nl > 0u) c->dec_layers = nl;
    }
    const q4_audio_tensor_entry_t *efg = q4_aud_find_tensor(f, "enc.L0.ff1.gate.w");
    if (efg && efg->n_dims >= 2u) c->enc_ffn_dim = efg->dims[0];
    const q4_audio_tensor_entry_t *edw = q4_aud_find_tensor(f, "enc.L0.conv_dw.w");
    if (edw && edw->n_dims >= 2u && edw->dims[1] > 0u && (edw->dims[1] & 1u) != 0u) {
        c->enc_conv_kernel = edw->dims[1];
    }
    const q4_audio_tensor_entry_t *dfg = q4_aud_find_tensor(f, "dec.L0.ffn.gate.w");
    if (dfg && dfg->n_dims >= 2u) c->dec_ffn_dim = dfg->dims[0];
    if (c->enc_heads == 0u || (c->enc_dim % c->enc_heads) != 0u) c->enc_heads = 1u;
    c->enc_head_dim = c->enc_dim / c->enc_heads;
    if (c->dec_heads == 0u) c->dec_heads = 1u;
    const q4_audio_tensor_entry_t *saq = q4_aud_find_tensor(f, "dec.L0.sa.q.w");
    if (saq && saq->n_dims >= 2u && (saq->dims[0] % c->dec_heads) == 0u) {
        c->dec_head_dim = saq->dims[0] / c->dec_heads;
    }
    if (c->dec_head_dim == 0u) c->dec_head_dim = c->dec_dim / c->dec_heads;

    const q4_audio_tensor_entry_t *sak = q4_aud_find_tensor(f, "dec.L0.sa.k.w");
    if (sak && sak->n_dims >= 2u && c->dec_head_dim > 0u) {
        uint32_t kvh = sak->dims[0] / c->dec_head_dim;
        if (kvh > 0u && (c->dec_heads % kvh) == 0u) c->dec_kv_heads = kvh;
    }
    const q4_audio_tensor_entry_t *cak = q4_aud_find_tensor(f, "dec.L0.ca.k.w");
    if (cak && cak->n_dims >= 2u && c->dec_head_dim > 0u) {
        uint32_t kvh = cak->dims[0] / c->dec_head_dim;
        if (kvh > 0u && (c->dec_heads % kvh) == 0u) c->dec_ca_kv_heads = kvh;
    }
    if (c->dec_kv_heads == 0u || c->dec_kv_heads > c->dec_heads) c->dec_kv_heads = c->dec_heads;
    if (c->dec_ca_kv_heads == 0u || c->dec_ca_kv_heads > c->dec_heads) c->dec_ca_kv_heads = c->dec_heads;
    if (c->enc_conv_kernel == 0u || (c->enc_conv_kernel & 1u) == 0u) c->enc_conv_kernel = 9u;
    if (c->max_audio_clip_s < 1.0f) c->max_audio_clip_s = 35.0f;

    const q4_audio_tensor_entry_t *ctc_w = NULL;
    coh2_find_aux_ctc(f, &ctc_w, NULL);
    c->has_aux_ctc = (ctc_w != NULL && ctc_w->n_dims >= 2u &&
                      ctc_w->dims[1] == c->enc_dim && ctc_w->dims[0] >= 2u);

    /* Validate essential tensors exist */
    if (!emb || !br || !c0) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_asr_cohere2_open: missing required dec.embed/dec.bridge/enc.pre.conv0.w");
        }
        free(ctx);
        return Q4_AUD_ERR_NOTFOUND;
    }

    if (c->vocab_size > 1048576u || c->enc_layers > 256u || c->dec_layers > 256u ||
        c->n_fft < 2u || c->n_fft > 65536u || c->n_mel_bins == 0u || c->n_mel_bins > 4096u ||
        c->win_length > 65536u || c->hop_length == 0u || c->hop_length > 65536u) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_asr_cohere2_open: invalid model dimensions");
        }
        free(ctx);
        return Q4_AUD_ERR_FORMAT;
    }

    /* Optional baked featurizer filterbank & Hann window */
    const uint32_t n_bins = c->n_fft / 2u + 1u;
    (void)coh2_load_vec_f32(f, "featurizer.fb", c->n_mel_bins * n_bins, &ctx->fb);
    (void)coh2_load_vec_f32(f, "featurizer.window", c->win_length, &ctx->window);

    int rc = coh2_vocab_load(f->vocab_buf, f->vocab_len, c->vocab_size, &ctx->vocab);
    if (rc != Q4_AUD_OK) {
        free(ctx->fb); free(ctx->window);
        coh2_vocab_free(&ctx->vocab);
        free(ctx);
        return rc;
    }

    if (!coh2_cache_init(ctx)) {
        free(ctx->fb); free(ctx->window);
        coh2_vocab_free(&ctx->vocab);
        free(ctx);
        return Q4_AUD_ERR_OOM;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

void q4_asr_cohere2_close(q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return;
    coh2_cache_free(ctx);
    free(ctx->fb);
    free(ctx->window);
    coh2_vocab_free(&ctx->vocab);
    q4_aud_scratch_release();
    q4_aud_file_close(ctx->file); /* calls madvise(MADV_DONTNEED) before munmap */
    free(ctx);
}

const char *q4_asr_cohere2_model_name(const q4_asr_cohere2_ctx_t *ctx) {
    if (!ctx) return "Cohere-Transcribe-2.0-Nano";
    return (ctx->cfg.enc_layers > 24u || ctx->cfg.enc_dim >= 1024u)
         ? "Cohere-Transcribe-2.0-2B"
         : "Cohere-Transcribe-2.0-Nano";
}

bool q4_asr_cohere2_get_geom(const q4_asr_cohere2_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom) {
    if (!ctx || !out_geom) return false;
    const coh2_cfg_t *c = &ctx->cfg;
    out_geom->enc_layers         = c->enc_layers;
    out_geom->enc_dim            = c->enc_dim;
    out_geom->enc_heads          = c->enc_heads;
    out_geom->enc_ffn_dim        = c->enc_ffn_dim;
    out_geom->dec_layers         = c->dec_layers;
    out_geom->dec_dim            = c->dec_dim;
    out_geom->dec_heads          = c->dec_heads;
    out_geom->dec_kv_heads       = c->dec_kv_heads;
    out_geom->dec_ca_kv_heads    = c->dec_ca_kv_heads;
    out_geom->dec_head_dim       = c->dec_head_dim;
    out_geom->dec_ffn_dim        = c->dec_ffn_dim;
    out_geom->vocab_size         = c->vocab_size;
    out_geom->subsampling_factor = c->subsampling_factor;
    out_geom->has_aux_ctc        = c->has_aux_ctc;
    return true;
}

int q4_asr_cohere2_transcribe_f32(q4_asr_cohere2_ctx_t *ctx,
                                  const float *pcm_16k,
                                  size_t n_samples,
                                  const char *lang_hint_opt,
                                  uint64_t t0_ns,
                                  q4_asr_result_t *out_res) {
    if (!ctx || !pcm_16k || n_samples == 0u || !out_res) return Q4_AUD_ERR_ARG;
    const coh2_cfg_t *c = &ctx->cfg;
    const double audio_sec = (double)n_samples / (double)c->sample_rate;
    const uint32_t total_dur_ms = (uint32_t)llround(audio_sec * 1000.0);

    /* Sanitize any non-finite (+/-Inf/NaN) input samples once before chunking & mel */
    bool has_nonfinite = false;
    for (size_t i = 0u; i < n_samples; i++) {
        if (!isfinite(pcm_16k[i])) { has_nonfinite = true; break; }
    }
    float *sanitized_owned = NULL;
    const float *pcm_use = pcm_16k;
    if (has_nonfinite) {
        sanitized_owned = (float *)malloc(n_samples * sizeof(float));
        if (!sanitized_owned) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < n_samples; i++) {
            sanitized_owned[i] = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        }
        pcm_use = sanitized_owned;
    }

    const size_t max_clip = (size_t)llround((double)c->max_audio_clip_s * (double)c->sample_rate);
    const double search_s = (c->overlap_chunk_second > 10.0f) ? (double)c->overlap_chunk_second : 10.0;
    const size_t search_w = (size_t)llround(search_s * (double)c->sample_rate);

    size_t acc_cap = 256u;
    size_t acc_len = 0u;
    char *acc = (char *)calloc(acc_cap, 1u);
    if (!acc) { free(sanitized_owned); return Q4_AUD_ERR_OOM; }

    q4_asr_segment_t *all_segs = NULL;
    uint32_t n_all_segs = 0u, cap_all_segs = 0u;
    uint32_t prev_seg_end = 0u;
    char prompt_lang_used[16] = {0};

    uint32_t total_tokens = 0u;
    size_t idx = 0u;
    int rc = Q4_AUD_OK;

    while (idx < n_samples && rc == Q4_AUD_OK) {
        size_t end = n_samples;
        if (max_clip > 0u && n_samples - idx > max_clip) {
            const size_t s_end   = idx + max_clip;
            const size_t s_start = (s_end > idx + search_w) ? (s_end - search_w) : (idx + max_clip / 2u);
            end = coh2_find_quiet_split(pcm_use, s_start, s_end, c->sample_rate);
            if (end <= idx || end > s_end) end = s_end;
        }

        const uint32_t chunk_off_ms = (uint32_t)llround(((double)idx * 1000.0) / (double)c->sample_rate);
        char *chunk_txt = NULL;
        uint32_t chunk_toks = 0u;
        q4_asr_segment_t *csegs = NULL;
        uint32_t cn = 0u;
        char chunk_plang[16] = {0};
        rc = coh2_transcribe_chunk(ctx, pcm_use + idx, end - idx, chunk_off_ms, lang_hint_opt,
                                   chunk_plang, &chunk_txt, &chunk_toks, &csegs, &cn);
        if (rc != Q4_AUD_OK) {
            free(chunk_txt);
            for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
            free(csegs);
            break;
        }
        if (prompt_lang_used[0] == '\0' && chunk_plang[0] != '\0') {
            snprintf(prompt_lang_used, sizeof(prompt_lang_used), "%s", chunk_plang);
        }
        total_tokens += chunk_toks;
        if (chunk_txt && chunk_txt[0]) {
            const size_t clen = strlen(chunk_txt);
            const size_t need = acc_len + (acc_len > 0u ? 1u : 0u) + clen + 1u;
            if (need > acc_cap) {
                size_t ncap = acc_cap * 2u;
                while (ncap < need) ncap *= 2u;
                char *nb = (char *)realloc(acc, ncap);
                if (!nb) {
                    free(chunk_txt);
                    for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
                    free(csegs);
                    rc = Q4_AUD_ERR_OOM;
                    break;
                }
                acc = nb;
                acc_cap = ncap;
            }
            if (acc_len > 0u) acc[acc_len++] = ' ';
            memcpy(acc + acc_len, chunk_txt, clen);
            acc_len += clen;
            acc[acc_len] = '\0';
        }
        free(chunk_txt);

        if (cn > 0u && csegs) {
            if (n_all_segs + cn > cap_all_segs) {
                uint32_t nc = (cap_all_segs > 0u) ? (cap_all_segs * 2u) : 16u;
                while (nc < n_all_segs + cn) nc *= 2u;
                q4_asr_segment_t *ns = (q4_asr_segment_t *)realloc(all_segs, (size_t)nc * sizeof(*ns));
                if (!ns) {
                    for (uint32_t k = 0u; k < cn; k++) free(csegs[k].text);
                    free(csegs);
                    rc = Q4_AUD_ERR_OOM;
                    break;
                }
                all_segs     = ns;
                cap_all_segs = nc;
            }
            for (uint32_t k = 0u; k < cn; k++) {
                uint32_t s_ms = csegs[k].start_ms;
                uint32_t e_ms = csegs[k].end_ms;
                if (s_ms < prev_seg_end) s_ms = prev_seg_end;
                if (s_ms > total_dur_ms) s_ms = total_dur_ms;
                if (e_ms < s_ms)         e_ms = s_ms;
                if (e_ms > total_dur_ms) e_ms = total_dur_ms;
                prev_seg_end = e_ms;
                all_segs[n_all_segs].text     = csegs[k].text;
                all_segs[n_all_segs].start_ms = s_ms;
                all_segs[n_all_segs].end_ms   = e_ms;
                all_segs[n_all_segs].conf     = csegs[k].conf;
                n_all_segs++;
            }
            free(csegs);
        }
        idx = end;
    }

    free(sanitized_owned);
    if (rc != Q4_AUD_OK) {
        free(acc);
        for (uint32_t k = 0u; k < n_all_segs; k++) free(all_segs[k].text);
        free(all_segs);
        return rc;
    }

    const double elapsed_ms = (double)(q4_aud_now_ns() - t0_ns) * 1e-6;
    out_res->text       = acc;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = elapsed_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((elapsed_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = total_tokens;
    out_res->segments   = all_segs;
    out_res->n_segments = n_all_segs;
    coh2_detect_lang_tag(acc, lang_hint_opt, prompt_lang_used, out_res->language);
    return Q4_AUD_OK;
}

/* =========================================================================
 * 7. Incremental Chunked Streaming ASR Encoder Session
 *    - Computes Mel + overlapped FastConformer + Decoder CA K/V while user speaks!
 *    - EXACT mode: 0-ULP bit-identical vs offline q4_asr_cohere2_transcribe_f32.
 *    - CHUNKED mode: online stride-aligned encoder + CA K/V -> ~20-50 ms post-VAD!
 * ========================================================================= */

struct q4_asr_cohere2_stream_s {
    q4_asr_cohere2_ctx_t        *ctx;
    q4_aud_mel_cohere_stream_t  *mel;
    q4_asr_stream_mode_t         mode;
    char                         lang_hint[64];
    bool                         has_lang_hint;
    uint32_t                     chunk_enc;
    uint32_t                     left_enc;
    uint32_t                     right_enc;
    size_t                       max_clip_samples;

    /* Buffered sanitized 16 kHz PCM for VAD timestamps & >35s auto-chunk fallback */
    float                       *pcm_buf;
    size_t                       pcm_len;
    size_t                       pcm_cap;
    float                        peak_abs;
    double                       sum_sq;
    bool                         exceeded_clip_cap;

    /* Online precomputed per-layer Decoder Cross-Attention K/V caches (CHUNKED mode) */
    float                      **ca_k_layers; /* [dec_layers][enc_cap * ca_kv_dim] */
    float                      **ca_v_layers; /* [dec_layers][enc_cap * ca_kv_dim] */
    float                       *enc_out_acc; /* optional [enc_cap * enc_dim] if has_aux_ctc */
    uint32_t                     enc_emitted;
    uint32_t                     enc_cap;

    q4_asr_stream_stats_t        stats;
    bool                         finished;
};

static int coh2_stream_append_enc_core(q4_asr_cohere2_stream_t *st,
                                       const float *core_enc,
                                       uint32_t core_T) {
    if (core_T == 0u) return Q4_AUD_OK;
    const coh2_cfg_t *c = &st->ctx->cfg;
    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;

    if (st->enc_emitted + core_T > st->enc_cap) {
        uint32_t ncap = (st->enc_cap > 0u) ? (st->enc_cap * 2u) : 64u;
        while (ncap < st->enc_emitted + core_T) {
            if (ncap > UINT32_MAX / 2u) return Q4_AUD_ERR_OOM;
            ncap *= 2u;
        }
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            float *nk = (float *)realloc(st->ca_k_layers[l], (size_t)ncap * ca_kv_d * sizeof(float));
            if (!nk) return Q4_AUD_ERR_OOM;
            st->ca_k_layers[l] = nk;
            float *nv = (float *)realloc(st->ca_v_layers[l], (size_t)ncap * ca_kv_d * sizeof(float));
            if (!nv) return Q4_AUD_ERR_OOM;
            st->ca_v_layers[l] = nv;
        }
        if (c->has_aux_ctc) {
            float *ne = (float *)realloc(st->enc_out_acc, (size_t)ncap * c->enc_dim * sizeof(float));
            if (!ne) return Q4_AUD_ERR_OOM;
            st->enc_out_acc = ne;
        }
        st->enc_cap = ncap;
    }

    float *tmp_k = (float *)malloc((size_t)c->dec_layers * core_T * ca_kv_d * sizeof(float));
    float *tmp_v = (float *)malloc((size_t)c->dec_layers * core_T * ca_kv_d * sizeof(float));
    if (!tmp_k || !tmp_v) { free(tmp_k); free(tmp_v); return Q4_AUD_ERR_OOM; }

    int rc = coh2_compute_ca_kv_slice(st->ctx, core_enc, core_T, tmp_k, tmp_v);
    if (rc == Q4_AUD_OK) {
        const size_t slice_floats = (size_t)core_T * ca_kv_d;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            memcpy(st->ca_k_layers[l] + (size_t)st->enc_emitted * ca_kv_d,
                   tmp_k + (size_t)l * slice_floats,
                   slice_floats * sizeof(float));
            memcpy(st->ca_v_layers[l] + (size_t)st->enc_emitted * ca_kv_d,
                   tmp_v + (size_t)l * slice_floats,
                   slice_floats * sizeof(float));
        }
        if (c->has_aux_ctc && st->enc_out_acc) {
            memcpy(st->enc_out_acc + (size_t)st->enc_emitted * c->enc_dim,
                   core_enc, (size_t)core_T * c->enc_dim * sizeof(float));
        }
        st->enc_emitted += core_T;
    }
    free(tmp_k);
    free(tmp_v);
    return rc;
}

static int coh2_stream_encode_window(q4_asr_cohere2_stream_t *st,
                                     uint32_t core_target_enc,
                                     bool is_final,
                                     uint32_t *out_added_enc) {
    *out_added_enc = 0u;
    const coh2_cfg_t *c = &st->ctx->cfg;
    const uint32_t S = c->subsampling_factor;
    uint32_t mel_total = 0u, n_mels = 0u;
    (void)q4_aud_mel_cohere_stream_raw_mel(st->mel, &mel_total, &n_mels);
    if (mel_total == 0u) return Q4_AUD_OK;

    const uint32_t win_e0    = (st->enc_emitted >= st->left_enc) ? (st->enc_emitted - st->left_enc) : 0u;
    const uint32_t drop_left = st->enc_emitted - win_e0;
    const uint32_t win_mel0  = win_e0 * S;
    uint32_t win_mel_len     = 0u;

    if (is_final) {
        if (mel_total <= win_mel0) return Q4_AUD_OK;
        win_mel_len = mel_total - win_mel0;
    } else {
        const uint32_t win_e1 = core_target_enc + st->right_enc;
        const uint32_t need_mel = win_e1 * S;
        if (mel_total < need_mel || win_e1 <= win_e0) return Q4_AUD_OK;
        win_mel_len = need_mel - win_mel0;
    }

    float *norm_slice = (float *)malloc((size_t)win_mel_len * c->n_mel_bins * sizeof(float));
    if (!norm_slice) return Q4_AUD_ERR_OOM;
    int rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, win_mel0, win_mel_len, norm_slice);
    if (rc != Q4_AUD_OK) { free(norm_slice); return rc; }

    float *win_enc = NULL;
    uint32_t win_T = 0u;
    rc = coh2_run_encoder_ex(st->ctx, norm_slice, win_mel_len, win_e0, &win_enc, &win_T);
    free(norm_slice);
    if (rc != Q4_AUD_OK) return rc;

    uint32_t add_T = 0u;
    if (is_final) {
        add_T = (win_T > drop_left) ? (win_T - drop_left) : 0u;
    } else {
        const uint32_t want_T = core_target_enc - st->enc_emitted;
        if (win_T > drop_left) {
            add_T = win_T - drop_left;
            if (add_T > want_T) add_T = want_T;
        }
    }

    if (add_T > 0u) {
        rc = coh2_stream_append_enc_core(st, win_enc + (size_t)drop_left * c->enc_dim, add_T);
    }
    free(win_enc);
    if (rc == Q4_AUD_OK) *out_added_enc = add_T;
    return rc;
}

int q4_asr_cohere2_stream_begin(q4_asr_cohere2_ctx_t *ctx,
                                const q4_asr_stream_cfg_t *cfg_opt,
                                q4_asr_cohere2_stream_t **out_stream) {
    if (out_stream) *out_stream = NULL;
    if (!ctx || !out_stream) return Q4_AUD_ERR_ARG;

    q4_asr_stream_cfg_t cfg;
    q4_asr_stream_cfg_default(&cfg);
    if (cfg_opt) {
        if (cfg_opt->mode == Q4_ASR_STREAM_MODE_EXACT || cfg_opt->mode == Q4_ASR_STREAM_MODE_CHUNKED) {
            cfg.mode = cfg_opt->mode;
        }
        if (cfg_opt->chunk_ms > 0u)     cfg.chunk_ms     = cfg_opt->chunk_ms;
        if (cfg_opt->left_ctx_ms > 0u)  cfg.left_ctx_ms  = cfg_opt->left_ctx_ms;
        if (cfg_opt->right_ctx_ms > 0u) cfg.right_ctx_ms = cfg_opt->right_ctx_ms;
        cfg.lang_hint_opt = cfg_opt->lang_hint_opt;
    }

    const coh2_cfg_t *c = &ctx->cfg;
    q4_asr_cohere2_stream_t *st = (q4_asr_cohere2_stream_t *)calloc(1u, sizeof(*st));
    if (!st) return Q4_AUD_ERR_OOM;

    st->ctx  = ctx;
    st->mode = cfg.mode;
    if (cfg.lang_hint_opt && cfg.lang_hint_opt[0]) {
        snprintf(st->lang_hint, sizeof(st->lang_hint), "%s", cfg.lang_hint_opt);
        st->has_lang_hint = true;
    }

    const uint32_t S = (c->subsampling_factor > 0u) ? c->subsampling_factor : 8u;
    const double enc_frame_ms = 1000.0 * (double)c->hop_length * (double)S / (double)c->sample_rate;
    const double ef_ms = (enc_frame_ms > 1.0) ? enc_frame_ms : 80.0;
    st->chunk_enc = (uint32_t)llround((double)cfg.chunk_ms / ef_ms);
    st->left_enc  = (uint32_t)llround((double)cfg.left_ctx_ms / ef_ms);
    st->right_enc = (uint32_t)llround((double)cfg.right_ctx_ms / ef_ms);
    if (st->chunk_enc == 0u) st->chunk_enc = 1u;
    st->max_clip_samples = (size_t)llround((double)c->max_audio_clip_s * (double)c->sample_rate);

    st->mel = q4_aud_mel_cohere_stream_create(c->sample_rate, c->n_fft, c->win_length,
                                              c->hop_length, c->n_mel_bins, c->preemphasis,
                                              ctx->fb, ctx->window);
    if (!st->mel) {
        q4_asr_cohere2_stream_destroy(st);
        return Q4_AUD_ERR_OOM;
    }

    if (st->mode == Q4_ASR_STREAM_MODE_CHUNKED && c->dec_layers > 0u) {
        st->ca_k_layers = (float **)calloc(c->dec_layers, sizeof(float *));
        st->ca_v_layers = (float **)calloc(c->dec_layers, sizeof(float *));
        if (!st->ca_k_layers || !st->ca_v_layers) {
            q4_asr_cohere2_stream_destroy(st);
            return Q4_AUD_ERR_OOM;
        }
    }

    *out_stream = st;
    return Q4_AUD_OK;
}

int q4_asr_cohere2_stream_feed_f32(q4_asr_cohere2_stream_t *st,
                                   const float *pcm_16k,
                                   size_t n_samples) {
    if (!st || st->finished) return Q4_AUD_ERR_ARG;
    if (n_samples == 0u) return Q4_AUD_OK;
    if (!pcm_16k) return Q4_AUD_ERR_ARG;

    const uint64_t t0 = q4_aud_now_ns();
    if (st->pcm_len + n_samples > st->pcm_cap) {
        size_t ncap = (st->pcm_cap > 0u) ? (st->pcm_cap * 2u) : 16384u;
        while (ncap < st->pcm_len + n_samples) ncap *= 2u;
        float *nb = (float *)realloc(st->pcm_buf, ncap * sizeof(float));
        if (!nb) return Q4_AUD_ERR_OOM;
        st->pcm_buf = nb;
        st->pcm_cap = ncap;
    }

    float *dst = st->pcm_buf + st->pcm_len;
    for (size_t i = 0u; i < n_samples; i++) {
        const float v = isfinite(pcm_16k[i]) ? pcm_16k[i] : 0.0f;
        dst[i] = v;
        const float av = fabsf(v);
        if (av > st->peak_abs) st->peak_abs = av;
        st->sum_sq += (double)v * (double)v;
    }
    st->pcm_len += n_samples;
    st->stats.samples_fed = st->pcm_len;

    if (st->max_clip_samples > 0u && st->pcm_len > st->max_clip_samples) {
        st->exceeded_clip_cap = true;
    }

    uint32_t mel_total = 0u;
    int rc = q4_aud_mel_cohere_stream_feed_f32(st->mel, dst, n_samples, &mel_total);
    if (rc != Q4_AUD_OK) return rc;
    st->stats.mel_frames_computed = mel_total;

    if (st->mode == Q4_ASR_STREAM_MODE_CHUNKED && !st->exceeded_clip_cap) {
        const uint32_t S = (st->ctx->cfg.subsampling_factor > 0u) ? st->ctx->cfg.subsampling_factor : 8u;
        for (;;) {
            const uint32_t target_enc = st->enc_emitted + st->chunk_enc;
            const uint32_t need_mel   = (target_enc + st->right_enc) * S;
            if (mel_total < need_mel) break;
            uint32_t added = 0u;
            rc = coh2_stream_encode_window(st, target_enc, false, &added);
            if (rc != Q4_AUD_OK) return rc;
            if (added == 0u) break;
            st->stats.chunks_encoded_online++;
            st->stats.enc_frames_online += added;
        }
    }

    st->stats.feed_compute_ms += (double)(q4_aud_now_ns() - t0) * 1e-6;
    return Q4_AUD_OK;
}

int q4_asr_cohere2_stream_finish(q4_asr_cohere2_stream_t *st,
                                 q4_asr_result_t *out_res,
                                 q4_asr_stream_stats_t *out_stats_opt) {
    if (!st || !out_res || st->finished) return Q4_AUD_ERR_ARG;
    st->finished = true;
    memset(out_res, 0, sizeof(*out_res));
    const uint64_t t_fin0 = q4_aud_now_ns();
    const coh2_cfg_t *c = &st->ctx->cfg;
    const char *lhint = st->has_lang_hint ? st->lang_hint : NULL;

    /* > max_audio_clip_s (>35s): reuse offline quiet-point auto-chunker seamlessly */
    if (st->exceeded_clip_cap && st->pcm_len > 0u) {
        int rc = q4_asr_cohere2_transcribe_f32(st->ctx, st->pcm_buf, st->pcm_len, lhint, t_fin0, out_res);
        st->stats.finish_latency_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
        if (out_stats_opt) *out_stats_opt = st->stats;
        return rc;
    }

    uint32_t mel_total = 0u;
    int rc = q4_aud_mel_cohere_stream_finish(st->mel, &mel_total);
    if (rc != Q4_AUD_OK) return rc;
    st->stats.mel_frames_computed = mel_total;

    const double audio_sec = (c->sample_rate > 0u) ? ((double)st->pcm_len / (double)c->sample_rate) : 0.0;

    /* Ultra-short (< 80 ms) & digital silence (-80 dBFS) guards matching offline exactly */
    size_t min_samples = (size_t)(((uint64_t)c->sample_rate * 80ULL) / 1000ULL);
    if (min_samples == 0u) min_samples = 1u;
    const float rms = (st->pcm_len > 0u) ? (float)sqrt(st->sum_sq / (double)st->pcm_len) : 0.0f;
    if (st->pcm_len < min_samples || st->peak_abs < 1e-4f || rms < 1e-4f || mel_total == 0u) {
        char *empty = (char *)calloc(1u, 1u);
        if (!empty) return Q4_AUD_ERR_OOM;
        const double fin_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
        st->stats.finish_latency_ms = fin_ms;
        out_res->text       = empty;
        out_res->audio_sec  = audio_sec;
        out_res->elapsed_ms = fin_ms;
        out_res->rtf        = (audio_sec > 1e-6) ? ((fin_ms * 1e-3) / audio_sec) : 0.0;
        out_res->n_tokens   = 0u;
        coh2_detect_lang_tag("", lhint, NULL, out_res->language);
        if (out_stats_opt) *out_stats_opt = st->stats;
        return Q4_AUD_OK;
    }

    const uint32_t ca_kv_d = c->dec_ca_kv_heads * c->dec_head_dim;
    float *ca_k_flat = NULL;
    float *ca_v_flat = NULL;
    float *enc_for_ctc = NULL;
    uint32_t T_enc = 0u;

    if (st->mode == Q4_ASR_STREAM_MODE_EXACT) {
        /* 0-ULP bit-exact path: use already-computed incremental Mel -> 1 full encoder pass */
        float *mel_norm = (float *)malloc((size_t)mel_total * c->n_mel_bins * sizeof(float));
        if (!mel_norm) return Q4_AUD_ERR_OOM;
        rc = q4_aud_mel_cohere_stream_copy_norm_slice(st->mel, 0u, mel_total, mel_norm);
        if (rc != Q4_AUD_OK) { free(mel_norm); return rc; }

        rc = coh2_run_encoder_ex(st->ctx, mel_norm, mel_total, 0u, &enc_for_ctc, &T_enc);
        free(mel_norm);
        if (rc != Q4_AUD_OK) return rc;
        st->stats.enc_frames_finish = T_enc;

        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) {
            free(enc_for_ctc); free(ca_k_flat); free(ca_v_flat);
            return Q4_AUD_ERR_OOM;
        }
        rc = coh2_compute_ca_kv_slice(st->ctx, enc_for_ctc, T_enc, ca_k_flat, ca_v_flat);
        if (!c->has_aux_ctc) { free(enc_for_ctc); enc_for_ctc = NULL; }
        if (rc != Q4_AUD_OK) { free(enc_for_ctc); free(ca_k_flat); free(ca_v_flat); return rc; }
    } else {
        /* CHUNKED mode: encode only the tiny remaining post-VAD tail window! */
        uint32_t tail_added = 0u;
        rc = coh2_stream_encode_window(st, 0u, true, &tail_added);
        if (rc != Q4_AUD_OK) return rc;
        st->stats.enc_frames_finish = tail_added;
        T_enc = st->enc_emitted;
        if (T_enc == 0u) return Q4_AUD_ERR_INTERNAL;

        ca_k_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        ca_v_flat = (float *)malloc((size_t)c->dec_layers * T_enc * ca_kv_d * sizeof(float));
        if (!ca_k_flat || !ca_v_flat) { free(ca_k_flat); free(ca_v_flat); return Q4_AUD_ERR_OOM; }
        const size_t layer_floats = (size_t)T_enc * ca_kv_d;
        for (uint32_t l = 0u; l < c->dec_layers; l++) {
            memcpy(ca_k_flat + (size_t)l * layer_floats, st->ca_k_layers[l], layer_floats * sizeof(float));
            memcpy(ca_v_flat + (size_t)l * layer_floats, st->ca_v_layers[l], layer_floats * sizeof(float));
        }
        enc_for_ctc = c->has_aux_ctc ? st->enc_out_acc : NULL;
    }

    char *text = NULL;
    uint32_t n_tokens = 0u;
    q4_asr_segment_t *segs = NULL;
    uint32_t n_segs = 0u;
    char prompt_lang[16] = {0};

    rc = coh2_decode_from_ca_kv(st->ctx, ca_k_flat, ca_v_flat, T_enc, enc_for_ctc,
                                st->pcm_buf, st->pcm_len, 0u, lhint, prompt_lang,
                                &text, &n_tokens, &segs, &n_segs);
    free(ca_k_flat);
    free(ca_v_flat);
    if (st->mode == Q4_ASR_STREAM_MODE_EXACT) free(enc_for_ctc);
    if (rc != Q4_AUD_OK) return rc;

    const double fin_ms = (double)(q4_aud_now_ns() - t_fin0) * 1e-6;
    st->stats.finish_latency_ms = fin_ms;

    out_res->text       = text;
    out_res->audio_sec  = audio_sec;
    out_res->elapsed_ms = fin_ms;
    out_res->rtf        = (audio_sec > 1e-6) ? ((fin_ms * 1e-3) / audio_sec) : 0.0;
    out_res->n_tokens   = n_tokens;
    out_res->segments   = segs;
    out_res->n_segments = n_segs;
    coh2_detect_lang_tag(text, lhint, prompt_lang, out_res->language);

    if (out_stats_opt) *out_stats_opt = st->stats;
    return Q4_AUD_OK;
}

void q4_asr_cohere2_stream_destroy(q4_asr_cohere2_stream_t *st) {
    if (!st) return;
    if (st->mel) q4_aud_mel_cohere_stream_destroy(st->mel);
    free(st->pcm_buf);
    if (st->ca_k_layers) {
        for (uint32_t l = 0u; l < st->ctx->cfg.dec_layers; l++) free(st->ca_k_layers[l]);
        free(st->ca_k_layers);
    }
    if (st->ca_v_layers) {
        for (uint32_t l = 0u; l < st->ctx->cfg.dec_layers; l++) free(st->ca_v_layers[l]);
        free(st->ca_v_layers);
    }
    free(st->enc_out_acc);
    free(st);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
