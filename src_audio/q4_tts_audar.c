/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_tts_audar.c — Bare-Metal C11 + ARM64 I8MM/SDOT Audar-TTS-V1-Flash (553M Qwen2)
 *                  + NeuCodec (185.5M RoFormer + Vocos + ISTFT 24 kHz) TTS Engine
 *                  (Q4AU v1 model_kind = 4)
 *
 * Co-optimized for 12 GB Android / Snapdragon 8 Elite Gen 5:
 *   1. Exact GPT-2 byte-level Qwen2 BPE tokenizer w/ special-token-first matching
 *      for Audar control tags (217652..217659) & 8 single-token expression tags
 *      ([laughs]..[sarcastic], 217660..217667) + stacked-tag sanitizer.
 *   2. 24L Qwen2 Causal GQA (14Q/2KV, hd=64, QKV bias, NeoX RoPE theta=1e6):
 *      - Reference-voice KV prefix cache across turns (~300-500 prefill tokens skipped!)
 *      - 3.3x faster speech-only Q8_0 LM-head (`llm.speech_head.w`, 65,537 rows)
 *      - Expressive/neutral sampling (rep_penalty=1.1, min_new_tokens guard).
 *   3. NeuCodec 24 kHz Neural Decoder:
 *      - Exact vqp 1.17.8 ResidualFSQ (levels=[4]*8, preserve_symmetry=False):
 *        d_i = (c >> 2*i) & 3, z_i = (d_i - 2.0f) * 0.5f in {-1.0, -0.5, 0.0, +0.5}
 *      - Pack-time folded `codec.fsq_proj` [1024, 8] + bias (32 KB!)
 *      - Zero-bloat [C_out, K*C_in] Conv1d via single-shot ARM64 SMMLA/SDOT GEMM
 *      - 2x ResnetBlock(GroupNorm32+SiLU+Conv1d) -> 12L RoFormer -> 2x ResnetBlock
 *      - LayerNorm -> head_out[1922, 1024] -> ISTFT(n_fft=1920, hop=480, same/pad=720).
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_audio_pipeline.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define AUDAR_MAX_VOICES    16u
#define AUDAR_N_EXPR_TAGS    8u
#define AUDAR_N_CTRL_TAGS    8u

typedef struct audar_voice_preset_s {
    char      name[64];
    char     *ref_text;
    uint32_t *ref_codes;
    uint32_t  n_ref_codes;
} audar_voice_preset_t;

typedef struct audar_str_id_s {
    char     text[32];
    uint32_t id;
} audar_str_id_t;

typedef struct audar_cfg_s {
    uint32_t sample_rate;
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t istft_pad;
    /* Qwen2 LLM */
    uint32_t llm_layers;
    uint32_t llm_hidden;
    uint32_t llm_inter;
    uint32_t llm_heads;
    uint32_t llm_kv_heads;
    uint32_t llm_head_dim;
    float    llm_rms_eps;
    float    llm_rope_theta;
    uint32_t llm_vocab_size;
    uint32_t eos_id;
    uint32_t speech_base_id;
    uint32_t n_speech;
    /* Audar control tags */
    uint32_t ref_text_start_id;
    uint32_t ref_text_end_id;
    uint32_t ref_speech_start_id;
    uint32_t ref_speech_end_id;
    uint32_t target_text_start_id;
    uint32_t target_text_end_id;
    uint32_t target_codes_start_id;
    uint32_t target_codes_end_id;
    audar_str_id_t expr_tags[AUDAR_N_EXPR_TAGS];
    /* Sampling */
    float    default_temp;
    uint32_t default_top_k;
    float    default_top_p;
    float    default_rep_penalty;
    float    expressive_temp;
    uint32_t expressive_top_k;
    float    expressive_top_p;
    uint32_t min_new_tokens;
    uint32_t max_new_tokens;
    /* NeuCodec Decoder */
    uint32_t codec_dim;
    uint32_t codec_layers;
    uint32_t codec_heads;
    uint32_t codec_head_dim;
    uint32_t codec_mlp_dim;
    uint32_t codec_gn_groups;
    float    codec_rms_eps;
    float    codec_rope_theta;
    bool     codec_rope_time; /* false => "head"/"none" matching neucodec bs_roformer5.py; true => "time" */
    bool     codec_fsq_preserve_sym;
    /* Built-in synthetic voice presets */
    audar_voice_preset_t voices[AUDAR_MAX_VOICES];
    uint32_t             n_voices;
} audar_cfg_t;

/* Open-addressing hash map: UTF-8 key -> uint32_t value (token ID or merge rank) */
typedef struct audar_ht_slot_s {
    const char *key;
    uint32_t    val;
    uint32_t    hash;
} audar_ht_slot_t;

typedef struct audar_ht_s {
    audar_ht_slot_t *slots;
    uint32_t         cap; /* power of 2 */
} audar_ht_t;

typedef struct audar_bpe_s {
    char     **vocab;
    uint32_t   n_vocab;
    char     **merges;
    uint32_t   n_merges;
    audar_ht_t tok2id;
    audar_ht_t merge2rank;
    char       byte_utf8[256][4];
    uint8_t    byte_ulen[256];
} audar_bpe_t;

typedef struct audar_llm_layer_s {
    float                         *norm_attn; /* [D] pre-loaded FP32 (optional) */
    float                         *norm_mlp;  /* [D] pre-loaded FP32 (optional) */
    const q4_audio_tensor_entry_t *q_w;
    const q4_audio_tensor_entry_t *k_w;
    const q4_audio_tensor_entry_t *v_w;
    const q4_audio_tensor_entry_t *o_w;
    const q4_audio_tensor_entry_t *gate_w;
    const q4_audio_tensor_entry_t *up_w;
    const q4_audio_tensor_entry_t *down_w;
    const uint8_t                 *q_data;
    const uint8_t                 *k_data;
    const uint8_t                 *v_data;
    const uint8_t                 *o_data;
    const uint8_t                 *gate_data;
    const uint8_t                 *up_data;
    const uint8_t                 *down_data;
    float                         *q_b;       /* [Q_DIM] pre-loaded FP32 (optional) */
    float                         *k_b;       /* [KV_DIM] pre-loaded FP32 (optional) */
    float                         *v_b;       /* [KV_DIM] pre-loaded FP32 (optional) */
} audar_llm_layer_t;

typedef struct audar_codec_resblock_s {
    float                         *norm1_w;
    float                         *norm1_b;
    float                         *norm2_w;
    float                         *norm2_b;
    const q4_audio_tensor_entry_t *conv1_w;
    const uint8_t                 *conv1_data;
    float                         *conv1_b;
    const q4_audio_tensor_entry_t *conv2_w;
    const uint8_t                 *conv2_data;
    float                         *conv2_b;
} audar_codec_resblock_t;

typedef struct audar_codec_layer_s {
    float                         *norm_att;
    float                         *norm_ffn;
    const q4_audio_tensor_entry_t *c_attn_w;
    const uint8_t                 *c_attn_data;
    const q4_audio_tensor_entry_t *c_proj_w;
    const uint8_t                 *c_proj_data;
    const q4_audio_tensor_entry_t *fc1_w;
    const uint8_t                 *fc1_data;
    const q4_audio_tensor_entry_t *fc2_w;
    const uint8_t                 *fc2_data;
} audar_codec_layer_t;

typedef struct audar_codec_cache_s {
    const q4_audio_tensor_entry_t *fsq_w;
    const uint8_t                 *fsq_data;
    float                         *fsq_b;
    const q4_audio_tensor_entry_t *embed_w;
    const uint8_t                 *embed_data;
    float                         *embed_b;
    audar_codec_resblock_t         prior[2];
    audar_codec_resblock_t         post[2];
    audar_codec_layer_t           *layers;
    uint32_t                       n_layers;
    float                         *final_norm_w;
    float                         *final_norm_b;
    const q4_audio_tensor_entry_t *head_out_w;
    const uint8_t                 *head_out_data;
    float                         *head_out_b;
    bool                           ready;
} audar_codec_cache_t;

struct q4_tts_audar_ctx_s {
    q4_audio_file_t *file;
    audar_cfg_t      cfg;
    audar_bpe_t      bpe;
    int32_t         *text_id_remap; /* optional [llm_vocab_size] if pruned */
    uint32_t         text_id_remap_len;
    uint32_t         text_embed_rows;
    int              n_threads;
    /* Pre-resolved LLM tensors & FP32 norms/biases (zero strcmp/malloc in decode loop!) */
    const q4_audio_tensor_entry_t *te_txt;
    const q4_audio_tensor_entry_t *te_sph;
    const uint8_t                 *sph_data;
    float                         *llm_final_norm;
    audar_llm_layer_t             *llm_layers;
    uint32_t                       n_llm_layers_cached;
    /* Pre-resolved NeuCodec tensors & FP32 norms/biases (zero strcmp/malloc per flush!) */
    audar_codec_cache_t            codec;
    /* Zero-delay reference-voice KV prefix cache (RAM + atomic SHA-256 .q4vkv disk cache) */
    char             cached_voice[64];
    uint32_t         cached_prefix_len;
    float           *cached_k; /* [llm_layers, cached_prefix_len, kv_dim] */
    float           *cached_v; /* [llm_layers, cached_prefix_len, kv_dim] */
    char            *prefix_cache_dir;
    bool             prefix_cache_dir_explicit;
    size_t           prefix_cache_max_bytes;
    int              last_prefix_source; /* Q4_AUD_PREFIX_SRC_* */
    uint64_t         rng_state;
    /* Atomic <=20ms barge-in abort + live async pipeline & streaming diagnostics */
    _Atomic bool       abort_requested;
    bool               stream_async;
    q4_tts_step_hook_t step_hook;
    void              *step_hook_user;
    uint32_t           last_stream_ttfa_codes;
    uint32_t           last_stream_total_codes;
    uint32_t           last_stream_n_flushes;
    bool               last_stream_aborted;
};

/* =========================================================================
 * 1. Minimal FNV-1a Hash Map & GPT-2 Byte-Level Qwen2 BPE Tokenizer
 * ========================================================================= */

static uint32_t fnv1a_str(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return (h == 0u) ? 1u : h;
}

static bool ht_init(audar_ht_t *ht, uint32_t expected) {
    memset(ht, 0, sizeof(*ht));
    uint32_t cap = 64u;
    while (cap < expected * 2u + 16u) {
        if (cap >= (1u << 26)) return false;
        cap <<= 1;
    }
    ht->slots = (audar_ht_slot_t *)calloc(cap, sizeof(audar_ht_slot_t));
    if (!ht->slots) return false;
    ht->cap = cap;
    return true;
}

static void ht_free(audar_ht_t *ht) {
    if (!ht) return;
    free(ht->slots);
    ht->slots = NULL;
    ht->cap   = 0u;
}

static void ht_put(audar_ht_t *ht, const char *key, uint32_t val) {
    if (!ht || !ht->slots || !key) return;
    const size_t len = strlen(key);
    const uint32_t h = fnv1a_str(key, len);
    const uint32_t mask = ht->cap - 1u;
    uint32_t idx = h & mask;
    for (;;) {
        if (!ht->slots[idx].key) {
            ht->slots[idx].key  = key;
            ht->slots[idx].val  = val;
            ht->slots[idx].hash = h;
            return;
        }
        if (ht->slots[idx].hash == h && strcmp(ht->slots[idx].key, key) == 0) {
            return; /* preserve first (lowest rank / lowest id) */
        }
        idx = (idx + 1u) & mask;
    }
}

static bool ht_get_len(const audar_ht_t *ht, const char *key, size_t len, uint32_t *out_val) {
    if (!ht || !ht->slots || !key) return false;
    const uint32_t h = fnv1a_str(key, len);
    const uint32_t mask = ht->cap - 1u;
    uint32_t idx = h & mask;
    for (;;) {
        const audar_ht_slot_t *sl = &ht->slots[idx];
        if (!sl->key) return false;
        if (sl->hash == h && strncmp(sl->key, key, len) == 0 && sl->key[len] == '\0') {
            *out_val = sl->val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
}

static void encode_cp_utf8(uint32_t cp, char out[4], uint8_t *out_len) {
    if (cp < 0x80u) {
        out[0] = (char)cp; *out_len = 1u;
    } else if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        *out_len = 2u;
    } else if (cp < 0x10000u) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        *out_len = 3u;
    } else if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        *out_len = 4u;
    } else {
        out[0] = (char)0xEFu; out[1] = (char)0xBFu; out[2] = (char)0xBDu;
        *out_len = 3u;
    }
}

/* ---- Pure-C11 UTF-8 decode & Unicode category classification for Qwen2 regex ---- */
static size_t audar_utf8_decode_one(const uint8_t *s, size_t len, uint32_t *out_cp) {
    if (len == 0u) { *out_cp = 0u; return 0u; }
    const uint8_t c0 = s[0];
    if (c0 < 0x80u) { *out_cp = c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && len >= 2u && (s[1] & 0xC0u) == 0x80u) {
        const uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        if (cp >= 0x80u) { *out_cp = cp; return 2u; }
    } else if ((c0 & 0xF0u) == 0xE0u && len >= 3u &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u) {
        const uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                            ((uint32_t)(s[1] & 0x3Fu) << 6)  |
                            (uint32_t)(s[2] & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { *out_cp = cp; return 3u; }
    } else if ((c0 & 0xF8u) == 0xF0u && len >= 4u &&
               (s[1] & 0xC0u) == 0x80u && (s[2] & 0xC0u) == 0x80u && (s[3] & 0xC0u) == 0x80u) {
        const uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                            ((uint32_t)(s[1] & 0x3Fu) << 12) |
                            ((uint32_t)(s[2] & 0x3Fu) << 6)  |
                            (uint32_t)(s[3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static bool audar_uc_is_space(uint32_t cp) {
    if (cp < 0x80u) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return (cp >= 0x2000u && cp <= 0x200Au);
}

static bool audar_uc_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80u) return false;
    return (cp == 0x00B2u || cp == 0x00B3u || cp == 0x00B9u ||
            (cp >= 0x00BCu && cp <= 0x00BEu) ||
            (cp >= 0x0660u && cp <= 0x0669u) || /* Arabic-Indic */
            (cp >= 0x06F0u && cp <= 0x06F9u) || /* Extended Arabic-Indic */
            (cp >= 0x0966u && cp <= 0x096Fu) || /* Devanagari */
            (cp >= 0x09E6u && cp <= 0x09EFu) || /* Bengali */
            (cp >= 0x0E50u && cp <= 0x0E59u) || /* Thai */
            (cp >= 0x2070u && cp <= 0x2079u) || /* Superscripts */
            (cp >= 0x2080u && cp <= 0x2089u) || /* Subscripts */
            (cp >= 0x2150u && cp <= 0x2188u) || /* Number Forms */
            (cp >= 0x2460u && cp <= 0x249Bu) || /* Enclosed */
            (cp >= 0xFF10u && cp <= 0xFF19u));  /* Fullwidth digits */
}

/* Strictly Unicode General Category \p{L} (EXCLUDES combining marks \p{Mn} like
 * Arabic tashkeel U+064B..065F, U+0670, and Arabic punctuation U+060C/061B/061F/06D4!). */
static bool audar_uc_is_letter(uint32_t cp) {
    if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return true;
    if (cp >= 0x00C0u && cp <= 0x00FFu) return (cp != 0x00D7u && cp != 0x00F7u);
    if (cp >= 0x0100u && cp <= 0x02C1u) return true;  /* Latin Ext A/B, IPA */
    if (cp >= 0x02C6u && cp <= 0x02D1u) return true;
    if (cp >= 0x02E0u && cp <= 0x02E4u) return true;
    if (cp >= 0x0370u && cp <= 0x052Fu) {             /* Greek, Coptic, Cyrillic */
        if (cp == 0x0374u || cp == 0x0375u || cp == 0x037Eu || cp == 0x0384u ||
            cp == 0x0385u || cp == 0x0387u || (cp >= 0x0482u && cp <= 0x0489u)) return false;
        return true;
    }
    if (cp >= 0x0531u && cp <= 0x0587u) return true;  /* Armenian */
    if (cp >= 0x05D0u && cp <= 0x05F2u) return true;  /* Hebrew */
    if (cp >= 0x0620u && cp <= 0x064Au) return true;  /* Arabic base letters + tatweel */
    if (cp >= 0x066Eu && cp <= 0x06D5u && cp != 0x0670u && cp != 0x06D4u) return true;
    if (cp == 0x06E5u || cp == 0x06E6u || cp == 0x06EEu || cp == 0x06EFu ||
        (cp >= 0x06FAu && cp <= 0x06FCu) || cp == 0x06FFu) return true;
    if (cp >= 0x0750u && cp <= 0x077Fu) return true;  /* Arabic Supplement */
    if ((cp >= 0x08A0u && cp <= 0x08B4u) || (cp >= 0x08B6u && cp <= 0x08C7u)) return true;
    if (cp >= 0x0710u && cp <= 0x072Fu) return true;  /* Syriac */
    if (cp >= 0x0904u && cp <= 0x0939u) return true;  /* Devanagari */
    if (cp >= 0x0958u && cp <= 0x0961u) return true;
    if (cp >= 0x0985u && cp <= 0x09B9u) return true;  /* Bengali */
    if (cp >= 0x0E01u && cp <= 0x0E30u) return true;  /* Thai */
    if (cp >= 0x0E40u && cp <= 0x0E46u) return true;
    if (cp >= 0x10A0u && cp <= 0x10FFu) return true;  /* Georgian */
    if (cp >= 0x1100u && cp <= 0x11FFu) return true;  /* Hangul Jamo */
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return true;  /* Latin Ext Additional */
    if (cp >= 0x1F00u && cp <= 0x1FFFu) return true;  /* Greek Extended */
    if (cp == 0x2102u || cp == 0x2107u || (cp >= 0x210Au && cp <= 0x2113u) ||
        cp == 0x2115u || (cp >= 0x2119u && cp <= 0x211Du) || cp == 0x2124u ||
        cp == 0x2126u || cp == 0x2128u || (cp >= 0x212Au && cp <= 0x212Du) ||
        (cp >= 0x212Fu && cp <= 0x2139u)) return true;
    if (cp == 0x3005u || cp == 0x3006u || (cp >= 0x3031u && cp <= 0x3035u) ||
        cp == 0x303Bu || cp == 0x303Cu) return true;
    if (cp >= 0x3041u && cp <= 0x3096u) return true;  /* Hiragana */
    if (cp >= 0x309Du && cp <= 0x309Fu) return true;
    if (cp >= 0x30A1u && cp <= 0x30FAu) return true;  /* Katakana */
    if (cp >= 0x30FCu && cp <= 0x30FFu) return true;
    if (cp >= 0x3105u && cp <= 0x312Fu) return true;  /* Bopomofo */
    if (cp >= 0x3131u && cp <= 0x318Eu) return true;  /* Hangul Compat */
    if (cp >= 0x3400u && cp <= 0x4DBFu) return true;  /* CJK Ext A */
    if (cp >= 0x4E00u && cp <= 0x9FFFu) return true;  /* CJK Unified */
    if (cp >= 0xAC00u && cp <= 0xD7A3u) return true;  /* Hangul Syllables */
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;  /* CJK Compat */
    if (cp >= 0xFB50u && cp <= 0xFD3Du) return true;  /* Arabic Presentation Forms-A */
    if (cp >= 0xFD50u && cp <= 0xFDFBu) return true;
    if (cp >= 0xFE70u && cp <= 0xFEFCu) return true;  /* Arabic Presentation Forms-B */
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return true;  /* Fullwidth A-Z */
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return true;  /* Fullwidth a-z */
    if (cp >= 0xFF66u && cp <= 0xFFDCu) return true;  /* Halfwidth Katakana/Hangul */
    if (cp >= 0x20000u && cp <= 0x323AFu) return true;/* CJK Ext B..H */
    return false;
}

static bool audar_is_emoji_or_format(uint32_t cp) {
    return ((cp >= 0x1F000u && cp <= 0x1FAFFu) ||
            (cp >= 0x2600u  && cp <= 0x27BFu)  ||
            (cp >= 0x2300u  && cp <= 0x23FFu)  ||
            (cp >= 0x2B00u  && cp <= 0x2BFFu)  ||
            cp == 0xFE0Eu || cp == 0xFE0Fu     ||
            cp == 0x200Du || cp == 0x20E3u     ||
            (cp >= 0xE0020u && cp <= 0xE007Fu));
}

static void bpe_init_byte_map(audar_bpe_t *bpe) {
    /* Exact OpenAI GPT-2 / Qwen2 bytes_to_unicode() bijection */
    bool direct[256];
    memset(direct, 0, sizeof(direct));
    for (int b = 33;  b <= 126; b++) direct[b] = true;
    for (int b = 161; b <= 172; b++) direct[b] = true;
    for (int b = 174; b <= 255; b++) direct[b] = true;
    uint32_t extra = 256u;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = direct[b] ? (uint32_t)b : extra++;
        encode_cp_utf8(cp, bpe->byte_utf8[b], &bpe->byte_ulen[b]);
    }
}

static size_t parse_json_str_alloc(const char *p, const char *end, char **out_str) {
    *out_str = NULL;
    if (!p || p >= end || *p != '"') return 0u;
    const char *start = p;
    p++;
    size_t cap = 32u, n = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) return 0u;
    while (p < end && *p != '"') {
        if (n + 8u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return 0u; }
            buf = nb;
        }
        if (*p == '\\' && p + 1 < end) {
            p++;
            char c = *p++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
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
                if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6 <= end &&
                    p[0] == '\\' && p[1] == 'u') {
                    unsigned int lo = 0u;
                    for (int k = 0; k < 4; k++) {
                        char h = p[2 + k];
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= (unsigned int)(h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= (unsigned int)(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= (unsigned int)(h - 'A' + 10);
                    }
                    if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        p += 6;
                    }
                }
                char tmp[4]; uint8_t tl = 0u;
                encode_cp_utf8(cp, tmp, &tl);
                memcpy(buf + n, tmp, tl);
                n += tl;
                continue;
            }
            buf[n++] = c;
        } else {
            buf[n++] = *p++;
        }
    }
    if (p >= end || *p != '"') { free(buf); return 0u; }
    buf[n] = '\0';
    *out_str = buf;
    return (size_t)((p + 1) - start);
}

static void bpe_free(audar_bpe_t *bpe) {
    if (!bpe) return;
    ht_free(&bpe->tok2id);
    ht_free(&bpe->merge2rank);
    if (bpe->vocab) {
        for (uint32_t i = 0u; i < bpe->n_vocab; i++) free(bpe->vocab[i]);
        free(bpe->vocab);
    }
    if (bpe->merges) {
        for (uint32_t i = 0u; i < bpe->n_merges; i++) free(bpe->merges[i]);
        free(bpe->merges);
    }
    memset(bpe, 0, sizeof(*bpe));
}

static int bpe_parse_str_array(const char *p, const char *end,
                               char ***out_arr, uint32_t *out_n,
                               const char **out_after) {
    *out_arr = NULL;
    *out_n   = 0u;
    if (out_after) *out_after = p;
    while (p < end && *p != '[') p++;
    if (p >= end || *p != '[') return Q4_AUD_OK;
    p++;
    uint32_t cap = 256u, cnt = 0u;
    char **arr = (char **)malloc((size_t)cap * sizeof(char *));
    if (!arr) return Q4_AUD_ERR_OOM;
    while (p < end) {
        while (p < end && *p != '"' && *p != ']') p++;
        if (p >= end) break;
        if (*p == ']') { p++; break; }
        char *s = NULL;
        size_t adv = parse_json_str_alloc(p, end, &s);
        if (adv == 0u || !s) break;
        p += adv;
        if (cnt >= cap) {
            cap *= 2u;
            char **na = (char **)realloc(arr, (size_t)cap * sizeof(char *));
            if (!na) { free(s); for (uint32_t i = 0u; i < cnt; i++) free(arr[i]); free(arr); return Q4_AUD_ERR_OOM; }
            arr = na;
        }
        arr[cnt++] = s;
    }
    *out_arr = arr;
    *out_n   = cnt;
    if (out_after) *out_after = p;
    return Q4_AUD_OK;
}

static const char *audar_memmem_str(const char *hay, size_t hay_len, const char *needle) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u) return hay;
    if (!hay || hay_len < nlen) return NULL;
    const size_t lim = hay_len - nlen;
    for (size_t i = 0u; i <= lim; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) {
            return hay + i;
        }
    }
    return NULL;
}

static int bpe_load_blob(const uint8_t *buf, size_t len, audar_bpe_t *bpe) {
    memset(bpe, 0, sizeof(*bpe));
    bpe_init_byte_map(bpe);
    if (!buf || len == 0u) return Q4_AUD_OK;

    const char *s   = (const char *)buf;
    const char *end = s + len;
    const char *after_vocab = s;
    const char *vp  = audar_memmem_str(s, len, "\"vocab\"");
    if (!vp) vp = audar_memmem_str(s, len, "\"tokens\"");
    if (vp) {
        const char *after = vp + ((vp[1] == 'v') ? 7u : 8u);
        if (after < end) {
            int rc = bpe_parse_str_array(after, end, &bpe->vocab, &bpe->n_vocab, &after_vocab);
            if (rc != Q4_AUD_OK) { bpe_free(bpe); return rc; }
        }
    } else if (*s == '[') {
        int rc = bpe_parse_str_array(s, end, &bpe->vocab, &bpe->n_vocab, &after_vocab);
        if (rc != Q4_AUD_OK) { bpe_free(bpe); return rc; }
    }
    /* Search for "merges" strictly after vocab array closes (so a vocab token literally
     * containing `"merges"` can never hijack merge-table parsing!), with fallback if
     * merges precedes vocab in JSON key order. */
    const char *mp = (after_vocab < end)
                   ? audar_memmem_str(after_vocab, (size_t)(end - after_vocab), "\"merges\"")
                   : NULL;
    if (!mp && vp && vp > s) {
        mp = audar_memmem_str(s, (size_t)(vp - s), "\"merges\"");
    }
    if (mp && mp + 8u < end) {
        int rc = bpe_parse_str_array(mp + 8u, end, &bpe->merges, &bpe->n_merges, NULL);
        if (rc != Q4_AUD_OK) { bpe_free(bpe); return rc; }
    }

    if (bpe->n_vocab > 0u) {
        if (!ht_init(&bpe->tok2id, bpe->n_vocab)) { bpe_free(bpe); return Q4_AUD_ERR_OOM; }
        for (uint32_t i = 0u; i < bpe->n_vocab; i++) {
            if (bpe->vocab[i]) ht_put(&bpe->tok2id, bpe->vocab[i], i);
        }
    }
    if (bpe->n_merges > 0u) {
        if (!ht_init(&bpe->merge2rank, bpe->n_merges)) { bpe_free(bpe); return Q4_AUD_ERR_OOM; }
        for (uint32_t i = 0u; i < bpe->n_merges; i++) {
            if (bpe->merges[i]) ht_put(&bpe->merge2rank, bpe->merges[i], i);
        }
    }
    return Q4_AUD_OK;
}

typedef struct tok_vec_s {
    uint32_t *ids;
    uint32_t  len;
    uint32_t  cap;
} tok_vec_t;

static bool tok_vec_push(tok_vec_t *v, uint32_t id) {
    if (v->len >= v->cap) {
        uint32_t ncap = (v->cap == 0u) ? 128u : (v->cap * 2u);
        uint32_t *ni = (uint32_t *)realloc(v->ids, (size_t)ncap * sizeof(uint32_t));
        if (!ni) return false;
        v->ids = ni;
        v->cap = ncap;
    }
    v->ids[v->len++] = id;
    return true;
}

/* BPE-encode a single pre-tokenized UTF-8 byte piece into Qwen2 token IDs */
static bool bpe_encode_piece(const audar_bpe_t *bpe, const uint8_t *bytes, size_t nbytes, tok_vec_t *out) {
    if (nbytes == 0u) return true;
    /* Cap single piece length to keep stack/heap O(N) & fast */
    if (nbytes > 256u) {
        size_t off = 0u;
        while (off < nbytes) {
            size_t chunk = (nbytes - off > 128u) ? 128u : (nbytes - off);
            if (!bpe_encode_piece(bpe, bytes + off, chunk, out)) return false;
            off += chunk;
        }
        return true;
    }

    char *syms[256];
    size_t slens[256];
    uint16_t soff[256];
    uint16_t sraw[256];
    uint32_t n = 0u;
    for (size_t i = 0u; i < nbytes; i++) {
        const uint8_t b = bytes[i];
        const uint8_t ul = bpe->byte_ulen[b];
        char *s = (char *)malloc((size_t)ul + 1u);
        if (!s) { for (uint32_t k = 0u; k < n; k++) free(syms[k]); return false; }
        memcpy(s, bpe->byte_utf8[b], ul);
        s[ul] = '\0';
        syms[n]  = s;
        slens[n] = ul;
        soff[n]  = (uint16_t)i;
        sraw[n]  = 1u;
        n++;
    }

    char pair_buf[520];
    while (n > 1u && bpe->n_merges > 0u) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_idx  = UINT32_MAX;
        for (uint32_t i = 0u; i + 1u < n; i++) {
            const size_t l0 = slens[i], l1 = slens[i + 1u];
            if (l0 + 1u + l1 >= sizeof(pair_buf)) continue;
            memcpy(pair_buf, syms[i], l0);
            pair_buf[l0] = ' ';
            memcpy(pair_buf + l0 + 1u, syms[i + 1u], l1);
            pair_buf[l0 + 1u + l1] = '\0';
            uint32_t rank = 0u;
            if (ht_get_len(&bpe->merge2rank, pair_buf, l0 + 1u + l1, &rank)) {
                if (rank < best_rank) { best_rank = rank; best_idx = i; }
            }
        }
        if (best_idx == UINT32_MAX) break;
        const size_t nl = slens[best_idx] + slens[best_idx + 1u];
        char *merged = (char *)malloc(nl + 1u);
        if (!merged) { for (uint32_t k = 0u; k < n; k++) free(syms[k]); return false; }
        memcpy(merged, syms[best_idx], slens[best_idx]);
        memcpy(merged + slens[best_idx], syms[best_idx + 1u], slens[best_idx + 1u]);
        merged[nl] = '\0';
        free(syms[best_idx]);
        free(syms[best_idx + 1u]);
        syms[best_idx]  = merged;
        slens[best_idx] = nl;
        sraw[best_idx]  = (uint16_t)(sraw[best_idx] + sraw[best_idx + 1u]);
        for (uint32_t j = best_idx + 1u; j + 1u < n; j++) {
            syms[j]  = syms[j + 1u];
            slens[j] = slens[j + 1u];
            soff[j]  = soff[j + 1u];
            sraw[j]  = sraw[j + 1u];
        }
        n--;
    }

    bool ok = true;
    for (uint32_t i = 0u; i < n && ok; i++) {
        uint32_t tid = 0u;
        if (ht_get_len(&bpe->tok2id, syms[i], slens[i], &tid)) {
            ok = tok_vec_push(out, tid);
        } else if (bpe->n_vocab > 0u) {
            /* Exact GPT-2 byte-unicode token lookup per original raw UTF-8 byte */
            for (uint16_t k = 0u; k < sraw[i] && ok; k++) {
                const uint8_t rb = bytes[soff[i] + k];
                uint32_t btid = 0u;
                if (ht_get_len(&bpe->tok2id, bpe->byte_utf8[rb], bpe->byte_ulen[rb], &btid)) {
                    ok = tok_vec_push(out, btid);
                } else {
                    const char raw_ch = (char)rb;
                    if (ht_get_len(&bpe->tok2id, &raw_ch, 1u, &btid)) {
                        ok = tok_vec_push(out, btid);
                    } else {
                        ok = tok_vec_push(out, 0u);
                    }
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) free(syms[i]);
    return ok;
}

/* Exact Qwen2 Unicode pre-tokenizer single-piece scanner:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 * | [^\r\n\p{L}\p{N}]?\p{L}+
 * | \p{N}
 * |  ?[^\s\p{L}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+
 */
static size_t audar_qwen2_next_piece(const uint8_t *s, size_t len) {
    if (len == 0u) return 0u;

    /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && len >= 2u) {
        const int c1 = tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
        if (len >= 3u) {
            const int c2 = tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) return 3u;
        }
    }

    uint32_t cp0 = 0u;
    const size_t st0 = audar_utf8_decode_one(s, len, &cp0);

    /* Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+  (NOTE: \p{Mn} marks are NOT \p{L} in Qwen2!) */
    if (audar_uc_is_letter(cp0)) {
        size_t p = st0;
        while (p < len) {
            uint32_t cp = 0u;
            const size_t st = audar_utf8_decode_one(s + p, len - p, &cp);
            if (!audar_uc_is_letter(cp)) break;
            p += st;
        }
        return p;
    }
    if (cp0 != '\r' && cp0 != '\n' && !audar_uc_is_number(cp0) && st0 < len) {
        uint32_t cp1 = 0u;
        const size_t st1 = audar_utf8_decode_one(s + st0, len - st0, &cp1);
        if (audar_uc_is_letter(cp1)) {
            size_t p = st0 + st1;
            while (p < len) {
                uint32_t cp = 0u;
                const size_t st = audar_utf8_decode_one(s + p, len - p, &cp);
                if (!audar_uc_is_letter(cp)) break;
                p += st;
            }
            return p;
        }
    }

    /* Alt 3: \p{N} (every single ASCII / Arabic-Indic / Unicode digit splits individually) */
    if (audar_uc_is_number(cp0)) return st0;

    /* Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        size_t p = (s[0] == ' ') ? 1u : 0u;
        if (p < len) {
            uint32_t cp = 0u;
            size_t st = audar_utf8_decode_one(s + p, len - p, &cp);
            if (!audar_uc_is_space(cp) && !audar_uc_is_letter(cp) && !audar_uc_is_number(cp)) {
                p += st;
                while (p < len) {
                    st = audar_utf8_decode_one(s + p, len - p, &cp);
                    if (audar_uc_is_space(cp) || audar_uc_is_letter(cp) || audar_uc_is_number(cp)) break;
                    p += st;
                }
                while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
                return p;
            }
        }
    }

    /* Alt 5, 6, 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+) */
    if (audar_uc_is_space(cp0)) {
        size_t p = st0;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? st0 : 0u;
        while (p < len) {
            uint32_t cp = 0u;
            const size_t st = audar_utf8_decode_one(s + p, len - p, &cp);
            if (!audar_uc_is_space(cp)) break;
            p += st;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end > 0u) return last_nl_end;
        if (p < len) {
            size_t prev = 0u, cur = 0u;
            while (cur < p) {
                uint32_t cp = 0u;
                prev = cur;
                cur += audar_utf8_decode_one(s + cur, p - cur, &cp);
            }
            if (prev > 0u) return prev;
        }
        return p;
    }

    return st0;
}

/* Pre-tokenize UTF-8 text with exact Qwen2 Unicode regex + BPE encode */
static bool bpe_encode_span(const audar_bpe_t *bpe, const char *s, size_t len, tok_vec_t *out) {
    size_t i = 0u;
    while (i < len) {
        size_t adv = audar_qwen2_next_piece((const uint8_t *)(s + i), len - i);
        if (adv == 0u) adv = 1u;
        if (!bpe_encode_piece(bpe, (const uint8_t *)(s + i), adv, out)) return false;
        i += adv;
    }
    return true;
}

/* Sanitize target text:
 *   - Keep at most 1 of the 8 recognized Audar expression tags ([laughs]..[sarcastic]),
 *     stripping stacked duplicates per Audar README limitation #2.
 *   - PRESERVE arbitrary bracketed text such as [1], [2026], [OK], [مثال ١].
 *   - Strip non-speakable emojis / pictographs / variation selectors / ZWJ. */
static char *audar_sanitize_target_text(const audar_cfg_t *c, const char *utf8, bool *out_has_expr) {
    *out_has_expr = false;
    const size_t n = strlen(utf8);
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    size_t j = 0u;
    bool kept_one = false;
    for (size_t i = 0u; i < n; ) {
        if (utf8[i] == '[') {
            bool matched_expr = false;
            for (uint32_t k = 0u; k < AUDAR_N_EXPR_TAGS; k++) {
                const size_t tlen = strlen(c->expr_tags[k].text);
                if (tlen > 0u && i + tlen <= n && strncmp(utf8 + i, c->expr_tags[k].text, tlen) == 0) {
                    if (!kept_one) {
                        memcpy(out + j, utf8 + i, tlen);
                        j += tlen;
                        kept_one = true;
                        *out_has_expr = true;
                    }
                    i += tlen;
                    matched_expr = true;
                    break;
                }
            }
            if (matched_expr) continue;
        }
        uint32_t cp = 0u;
        const size_t st = audar_utf8_decode_one((const uint8_t *)(utf8 + i), n - i, &cp);
        if (st == 0u) break;
        if (!audar_is_emoji_or_format(cp)) {
            memcpy(out + j, utf8 + i, st);
            j += st;
        }
        i += st;
    }
    out[j] = '\0';
    return out;
}

/* Count Unicode speakable codepoints (letters + digits, excluding recognized Audar tags) */
static uint32_t audar_count_speakable_cp(const audar_cfg_t *c, const char *text) {
    if (!text || !text[0]) return 0u;
    const size_t len = strlen(text);
    uint32_t count = 0u;
    for (size_t i = 0u; i < len; ) {
        if (text[i] == '[') {
            bool skipped_tag = false;
            for (uint32_t k = 0u; k < AUDAR_N_EXPR_TAGS; k++) {
                const size_t tl = strlen(c->expr_tags[k].text);
                if (tl > 0u && i + tl <= len && strncmp(text + i, c->expr_tags[k].text, tl) == 0) {
                    i += tl;
                    skipped_tag = true;
                    break;
                }
            }
            if (skipped_tag) continue;
        }
        uint32_t cp = 0u;
        const size_t st = audar_utf8_decode_one((const uint8_t *)(text + i), len - i, &cp);
        if (st == 0u) break;
        if (audar_uc_is_letter(cp) || audar_uc_is_number(cp)) count++;
        i += st;
    }
    return count;
}

/* Tokenize text with special-token-first matching for the 8 expression tags */
static bool audar_tokenize_text(const q4_tts_audar_ctx_t *ctx, const char *text, tok_vec_t *out) {
    if (!text || !text[0]) return true;
    const audar_cfg_t *c = &ctx->cfg;
    const size_t len = strlen(text);
    size_t span_start = 0u;
    size_t i = 0u;
    while (i < len) {
        bool matched = false;
        if (text[i] == '[') {
            for (uint32_t k = 0u; k < AUDAR_N_EXPR_TAGS; k++) {
                const size_t tl = strlen(c->expr_tags[k].text);
                if (tl > 0u && i + tl <= len && strncmp(text + i, c->expr_tags[k].text, tl) == 0) {
                    if (i > span_start) {
                        if (!bpe_encode_span(&ctx->bpe, text + span_start, i - span_start, out)) return false;
                    }
                    if (!tok_vec_push(out, c->expr_tags[k].id)) return false;
                    i += tl;
                    span_start = i;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) i++;
    }
    if (len > span_start) {
        if (!bpe_encode_span(&ctx->bpe, text + span_start, len - span_start, out)) return false;
    }
    return true;
}

/* =========================================================================
 * 2. Meta JSON Voice Preset & Special Tag Parsers
 * ========================================================================= */

static void audar_voices_free(audar_cfg_t *c) {
    for (uint32_t i = 0u; i < c->n_voices; i++) {
        free(c->voices[i].ref_text);
        free(c->voices[i].ref_codes);
        c->voices[i].ref_text  = NULL;
        c->voices[i].ref_codes = NULL;
    }
    c->n_voices = 0u;
}

static void audar_parse_voices_json(const char *json, audar_cfg_t *c) {
    if (!json || !c) return;
    const char *p = strstr(json, "\"voices\"");
    if (!p) return;
    p = strchr(p, '[');
    if (!p) return;
    p++;
    const char *end = json + strlen(json);
    while (p < end && c->n_voices < AUDAR_MAX_VOICES) {
        while (p < end && *p != '{' && *p != ']') p++;
        if (p >= end || *p == ']') break;
        const char *obj_start = p;
        int depth = 0;
        bool in_str = false;
        while (p < end) {
            if (*p == '"' && (p == obj_start || p[-1] != '\\')) in_str = !in_str;
            else if (!in_str) {
                if (*p == '{') depth++;
                else if (*p == '}') { depth--; if (depth == 0) { p++; break; } }
            }
            p++;
        }
        const char *obj_end = p;
        size_t olen = (size_t)(obj_end - obj_start);
        char *obj = (char *)malloc(olen + 1u);
        if (!obj) break;
        memcpy(obj, obj_start, olen);
        obj[olen] = '\0';

        audar_voice_preset_t *v = &c->voices[c->n_voices];
        memset(v, 0, sizeof(*v));
        if (!q4_aud_meta_get_str(obj, "name", v->name, sizeof(v->name))) {
            snprintf(v->name, sizeof(v->name), "voice_%u", c->n_voices);
        }
        const char *rt = strstr(obj, "\"ref_text\"");
        if (rt) {
            rt = strchr(rt + 10, '"');
            if (rt) (void)parse_json_str_alloc(rt, obj + olen, &v->ref_text);
        }
        const char *rc_p = strstr(obj, "\"ref_codes\"");
        if (rc_p) {
            rc_p = strchr(rc_p + 11, '[');
            if (rc_p) {
                rc_p++;
                uint32_t cap = 64u, cnt = 0u;
                uint32_t *codes = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
                if (codes) {
                    while (*rc_p && *rc_p != ']') {
                        while (*rc_p && !isdigit((unsigned char)*rc_p) && *rc_p != ']') rc_p++;
                        if (!isdigit((unsigned char)*rc_p)) break;
                        char *ep = NULL;
                        unsigned long val = strtoul(rc_p, &ep, 10);
                        if (!ep || ep == rc_p) break;
                        rc_p = ep;
                        if (cnt >= cap) {
                            cap *= 2u;
                            uint32_t *nc = (uint32_t *)realloc(codes, (size_t)cap * sizeof(uint32_t));
                            if (!nc) break;
                            codes = nc;
                        }
                        codes[cnt++] = (uint32_t)val;
                    }
                    v->ref_codes   = codes;
                    v->n_ref_codes = cnt;
                }
            }
        }
        free(obj);
        c->n_voices++;
    }
}

static void audar_parse_expr_tags_json(const char *json, audar_cfg_t *c) {
    if (!json || !c) return;
    const char *p = strstr(json, "\"expr_tag_ids\"");
    if (!p) return;
    p = strchr(p, '{');
    if (!p) return;
    const char *close = strchr(p, '}');
    if (!close) return;
    size_t len = (size_t)(close - p + 1);
    char *sub = (char *)malloc(len + 1u);
    if (!sub) return;
    memcpy(sub, p, len);
    sub[len] = '\0';
    for (uint32_t k = 0u; k < AUDAR_N_EXPR_TAGS; k++) {
        (void)q4_aud_meta_get_u32(sub, c->expr_tags[k].text, &c->expr_tags[k].id);
    }
    free(sub);
}

/* =========================================================================
 * 3. Tensor Helpers & 24L Qwen2 Causal KV-Cached LLM Backbone
 * ========================================================================= */

static int audar_load_vec_f32(const q4_audio_file_t *f, const char *name, uint32_t n, float **out) {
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

/* Lookup embedding row for any Audar token ID across split llm.text_embed.w & llm.speech_head.w */
static int audar_embed_token(const q4_tts_audar_ctx_t *ctx,
                             const q4_audio_tensor_entry_t *text_te,
                             const q4_audio_tensor_entry_t *speech_te,
                             uint32_t tid,
                             float *out_row) {
    const audar_cfg_t *c = &ctx->cfg;
    const uint32_t H = c->llm_hidden;
    if (tid >= c->speech_base_id && tid < c->speech_base_id + c->n_speech) {
        const uint32_t srow = tid - c->speech_base_id;
        return q4_aud_tensor_row_to_f32(ctx->file, speech_te, srow, out_row, H);
    }
    if (tid == c->target_codes_end_id && speech_te && c->n_speech < speech_te->dims[0]) {
        return q4_aud_tensor_row_to_f32(ctx->file, speech_te, c->n_speech, out_row, H);
    }
    uint32_t trow = 0u;
    if (ctx->text_id_remap && tid < ctx->text_id_remap_len && ctx->text_id_remap[tid] >= 0) {
        trow = (uint32_t)ctx->text_id_remap[tid];
    } else if (tid < c->speech_base_id) {
        trow = tid;
    } else if (tid >= c->speech_base_id + c->n_speech) {
        trow = c->speech_base_id + (tid - (c->speech_base_id + c->n_speech));
    }
    if (trow >= ctx->text_embed_rows) trow = 0u;
    return q4_aud_tensor_row_to_f32(ctx->file, text_te, trow, out_row, H);
}

typedef struct audar_kv_s {
    uint32_t n_layers;
    uint32_t max_seq;
    uint32_t kv_dim;
    float   *k; /* [n_layers, max_seq, kv_dim] */
    float   *v; /* [n_layers, max_seq, kv_dim] */
} audar_kv_t;

typedef struct audar_llm_ws_s {
    float   *xn;
    float   *q_buf;
    float   *k_buf;
    float   *v_buf;
    float   *att;
    float   *proj;
    float   *scores;
    float   *gate;
    float   *up;
    uint32_t max_m;
    uint32_t max_seq;
    int      scores_nt;
    uint32_t scores_gchunk;
} audar_llm_ws_t;

static bool audar_llm_ws_alloc(audar_llm_ws_t *ws, const audar_cfg_t *c,
                               uint32_t max_m, uint32_t max_seq, int n_threads) {
    memset(ws, 0, sizeof(*ws));
    const uint32_t D      = c->llm_hidden;
    const uint32_t Q_DIM  = c->llm_heads * c->llm_head_dim;
    const uint32_t KV_DIM = c->llm_kv_heads * c->llm_head_dim;
    const uint32_t FFN    = c->llm_inter;
    const uint32_t KVH    = (c->llm_kv_heads > 0u) ? c->llm_kv_heads : 1u;
    const uint32_t grp    = ((c->llm_heads % KVH) == 0u) ? (c->llm_heads / KVH) : 1u;
    const uint32_t gchunk = (grp > 8u) ? 8u : (grp > 0u ? grp : 1u);
    int nt = (n_threads > 8) ? 8 : ((n_threads < 1) ? 1 : n_threads);
    const uint32_t max_tasks = (max_m > 0u ? max_m : 1u) * KVH;
    if ((uint32_t)nt > max_tasks) nt = (int)max_tasks;
    const size_t sc_seq   = (max_seq > 0u) ? (size_t)max_seq : 1u;

    ws->xn     = (float *)malloc((size_t)max_m * D * sizeof(float));
    ws->q_buf  = (float *)malloc((size_t)max_m * Q_DIM * sizeof(float));
    ws->k_buf  = (float *)malloc((size_t)max_m * KV_DIM * sizeof(float));
    ws->v_buf  = (float *)malloc((size_t)max_m * KV_DIM * sizeof(float));
    ws->att    = (float *)malloc((size_t)max_m * Q_DIM * sizeof(float));
    ws->proj   = (float *)malloc((size_t)max_m * D * sizeof(float));
    ws->scores = (float *)malloc((size_t)nt * gchunk * sc_seq * sizeof(float));
    ws->gate   = (float *)malloc((size_t)max_m * FFN * sizeof(float));
    ws->up     = (float *)malloc((size_t)max_m * FFN * sizeof(float));
    if (!ws->xn || !ws->q_buf || !ws->k_buf || !ws->v_buf || !ws->att ||
        !ws->proj || !ws->scores || !ws->gate || !ws->up) {
        free(ws->xn); free(ws->q_buf); free(ws->k_buf); free(ws->v_buf); free(ws->att);
        free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
        memset(ws, 0, sizeof(*ws));
        return false;
    }
    ws->max_m         = max_m;
    ws->max_seq       = max_seq;
    ws->scores_nt     = nt;
    ws->scores_gchunk = gchunk;
    return true;
}

static void audar_llm_ws_free(audar_llm_ws_t *ws) {
    if (!ws) return;
    free(ws->xn); free(ws->q_buf); free(ws->k_buf); free(ws->v_buf); free(ws->att);
    free(ws->proj); free(ws->scores); free(ws->gate); free(ws->up);
    memset(ws, 0, sizeof(*ws));
}

static inline void audar_scale_inplace_f32(float *dst, size_t n, float scale) {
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

static inline void audar_add_inplace_f32(float *dst, const float *src, size_t n) {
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

static inline void audar_axpy_f32(float *dst, const float *src, float a, uint32_t n) {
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

static inline float audar_dot_f32(const float *a, const float *b, uint32_t n) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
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

static inline void audar_pv_accum_f32(float *dst,
                                      const float *v_base,
                                      size_t v_row_stride,
                                      const float *scores,
                                      uint32_t seq_len,
                                      uint32_t hd) {
#if defined(__aarch64__)
    if (hd == 64u) {
        float32x4_t o0  = vdupq_n_f32(0.0f), o1  = vdupq_n_f32(0.0f);
        float32x4_t o2  = vdupq_n_f32(0.0f), o3  = vdupq_n_f32(0.0f);
        float32x4_t o4  = vdupq_n_f32(0.0f), o5  = vdupq_n_f32(0.0f);
        float32x4_t o6  = vdupq_n_f32(0.0f), o7  = vdupq_n_f32(0.0f);
        float32x4_t o8  = vdupq_n_f32(0.0f), o9  = vdupq_n_f32(0.0f);
        float32x4_t o10 = vdupq_n_f32(0.0f), o11 = vdupq_n_f32(0.0f);
        float32x4_t o12 = vdupq_n_f32(0.0f), o13 = vdupq_n_f32(0.0f);
        float32x4_t o14 = vdupq_n_f32(0.0f), o15 = vdupq_n_f32(0.0f);
        for (uint32_t t = 0u; t < seq_len; t++) {
            const float32x4_t pv = vdupq_n_f32(scores[t]);
            const float *vh = v_base + (size_t)t * v_row_stride;
            o0  = vfmaq_f32(o0,  pv, vld1q_f32(vh +  0u));
            o1  = vfmaq_f32(o1,  pv, vld1q_f32(vh +  4u));
            o2  = vfmaq_f32(o2,  pv, vld1q_f32(vh +  8u));
            o3  = vfmaq_f32(o3,  pv, vld1q_f32(vh + 12u));
            o4  = vfmaq_f32(o4,  pv, vld1q_f32(vh + 16u));
            o5  = vfmaq_f32(o5,  pv, vld1q_f32(vh + 20u));
            o6  = vfmaq_f32(o6,  pv, vld1q_f32(vh + 24u));
            o7  = vfmaq_f32(o7,  pv, vld1q_f32(vh + 28u));
            o8  = vfmaq_f32(o8,  pv, vld1q_f32(vh + 32u));
            o9  = vfmaq_f32(o9,  pv, vld1q_f32(vh + 36u));
            o10 = vfmaq_f32(o10, pv, vld1q_f32(vh + 40u));
            o11 = vfmaq_f32(o11, pv, vld1q_f32(vh + 44u));
            o12 = vfmaq_f32(o12, pv, vld1q_f32(vh + 48u));
            o13 = vfmaq_f32(o13, pv, vld1q_f32(vh + 52u));
            o14 = vfmaq_f32(o14, pv, vld1q_f32(vh + 56u));
            o15 = vfmaq_f32(o15, pv, vld1q_f32(vh + 60u));
        }
        vst1q_f32(dst +  0u, o0);  vst1q_f32(dst +  4u, o1);
        vst1q_f32(dst +  8u, o2);  vst1q_f32(dst + 12u, o3);
        vst1q_f32(dst + 16u, o4);  vst1q_f32(dst + 20u, o5);
        vst1q_f32(dst + 24u, o6);  vst1q_f32(dst + 28u, o7);
        vst1q_f32(dst + 32u, o8);  vst1q_f32(dst + 36u, o9);
        vst1q_f32(dst + 40u, o10); vst1q_f32(dst + 44u, o11);
        vst1q_f32(dst + 48u, o12); vst1q_f32(dst + 52u, o13);
        vst1q_f32(dst + 56u, o14); vst1q_f32(dst + 60u, o15);
        return;
    }
    memset(dst, 0, (size_t)hd * sizeof(float));
    for (uint32_t t = 0u; t < seq_len; t++) {
        const float p = scores[t];
        const float32x4_t pv = vdupq_n_f32(p);
        const float *vh = v_base + (size_t)t * v_row_stride;
        uint32_t d = 0u;
        for (; d + 4u <= hd; d += 4u) {
            vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), pv, vld1q_f32(vh + d)));
        }
        for (; d < hd; d++) dst[d] += p * vh[d];
    }
#else
    memset(dst, 0, (size_t)hd * sizeof(float));
    for (uint32_t t = 0u; t < seq_len; t++) {
        const float p = scores[t];
        const float *vh = v_base + (size_t)t * v_row_stride;
        for (uint32_t d = 0u; d < hd; d++) dst[d] += p * vh[d];
    }
#endif
}

static inline int audar_linear_cached(const q4_audio_tensor_entry_t *w_te,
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

typedef struct audar_gqa_ctx_s {
    const float *q_buf;
    const float *lk_base;
    const float *lv_base;
    float       *att;
    float       *scores;
    uint32_t     M;
    uint32_t     pos0;
    uint32_t     H;
    uint32_t     KVH;
    uint32_t     HD;
    uint32_t     Q_DIM;
    uint32_t     KV_DIM;
    uint32_t     grp;
    uint32_t     g_chunk;
    size_t       max_seq;
    float        scale;
} audar_gqa_ctx_t;

static void audar_gqa_worker(void *vctx, int tid, int nt) {
    const audar_gqa_ctx_t *g = (const audar_gqa_ctx_t *)vctx;
    const uint32_t n_tasks = g->M * g->KVH;
    float *sc_base = g->scores + (size_t)tid * g->g_chunk * g->max_seq;

    for (uint32_t task = (uint32_t)tid; task < n_tasks; task += (uint32_t)nt) {
        const uint32_t m       = task / g->KVH;
        const uint32_t kvh     = task % g->KVH;
        const uint32_t seq_len = g->pos0 + m + 1u;
        const float   *qm      = g->q_buf + (size_t)m * g->Q_DIM;
        float         *am      = g->att   + (size_t)m * g->Q_DIM;
        const float   *kh_base = g->lk_base + (size_t)kvh * g->HD;
        const float   *vh_base = g->lv_base + (size_t)kvh * g->HD;
        const uint32_t h_start = kvh * g->grp;

        for (uint32_t g0 = 0u; g0 < g->grp; g0 += g->g_chunk) {
            uint32_t g_cnt = g->grp - g0;
            if (g_cnt > g->g_chunk) g_cnt = g->g_chunk;
            const float *q_ptrs[8];
            float       *a_ptrs[8];
            for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                const uint32_t h = h_start + g0 + gi;
                q_ptrs[gi] = qm + (size_t)h * g->HD;
                a_ptrs[gi] = am + (size_t)h * g->HD;
            }

            /* Pass 1: Single K-cache sweep shared across all g_cnt Q-heads
             * (q_buf is already pre-scaled by 1/sqrt(HD) — whisper.cpp#4244!) */
            for (uint32_t t = 0u; t < seq_len; t++) {
                const float *kt = kh_base + (size_t)t * g->KV_DIM;
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    sc_base[(size_t)gi * seq_len + t] =
                        audar_dot_f32(q_ptrs[gi], kt, g->HD);
                }
            }
            for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                q4_aud_softmax_inplace(sc_base + (size_t)gi * seq_len, seq_len);
            }

            /* Pass 2: Single V-cache sweep shared across all g_cnt Q-heads */
            if (g_cnt == 1u) {
                audar_pv_accum_f32(a_ptrs[0], vh_base, (size_t)g->KV_DIM, sc_base, seq_len, g->HD);
            } else {
                for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                    memset(a_ptrs[gi], 0, (size_t)g->HD * sizeof(float));
                }
                for (uint32_t t = 0u; t < seq_len; t++) {
                    const float *vt = vh_base + (size_t)t * g->KV_DIM;
                    for (uint32_t gi = 0u; gi < g_cnt; gi++) {
                        audar_axpy_f32(a_ptrs[gi], vt, sc_base[(size_t)gi * seq_len + t], g->HD);
                    }
                }
            }
        }
    }
}

/* Batched Qwen2 prefill/decode step: processes M tokens at positions [pos0 .. pos0+M-1]
 * Uses pre-resolved layer pointers/norms/biases, fused QKV & SwiGLU GEMV (M==1),
 * shared-A multi-projection SMMLA/SDOT GEMM (M>1), and 7x-KV-reusing parallel GQA! */
static int audar_qwen2_forward_batch(const q4_tts_audar_ctx_t *ctx,
                                     audar_kv_t *kv,
                                     float *H_mat, /* [M, llm_hidden], updated in-place */
                                     uint32_t M,
                                     uint32_t pos0,
                                     audar_llm_ws_t *ws_opt,
                                     int n_threads) {
    const audar_cfg_t *c = &ctx->cfg;
    const uint32_t D      = c->llm_hidden;
    const uint32_t H      = c->llm_heads;
    const uint32_t KVH    = c->llm_kv_heads;
    const uint32_t HD     = c->llm_head_dim;
    const uint32_t Q_DIM  = H * HD;
    const uint32_t KV_DIM = KVH * HD;
    const uint32_t FFN    = c->llm_inter;
    const uint32_t grp    = (KVH > 0u) ? (H / KVH) : 1u;
    const float    eps    = c->llm_rms_eps;
    const float    scale  = 1.0f / sqrtf((float)HD);
    const int      nt     = (n_threads > 0) ? n_threads : 1;

    if (!ctx->llm_layers || ctx->n_llm_layers_cached < c->llm_layers) {
        return Q4_AUD_ERR_NOTFOUND;
    }

    audar_llm_ws_t local_ws;
    audar_llm_ws_t *ws = NULL;
    bool own_ws = false;
    if (ws_opt && M <= ws_opt->max_m && pos0 + M <= ws_opt->max_seq) {
        ws = ws_opt;
    } else {
        if (!audar_llm_ws_alloc(&local_ws, c, M, pos0 + M, nt)) return Q4_AUD_ERR_OOM;
        ws = &local_ws;
        own_ws = true;
    }

    float *xn     = ws->xn;
    float *q_buf  = ws->q_buf;
    float *k_buf  = ws->k_buf;
    float *v_buf  = ws->v_buf;
    float *att    = ws->att;
    float *proj   = ws->proj;
    float *scores = ws->scores;
    float *gate   = ws->gate;
    float *up     = ws->up;
    const bool gqa_even = (KVH > 0u && (H % KVH) == 0u);

    int rc = Q4_AUD_OK;
    for (uint32_t l = 0u; l < c->llm_layers && rc == Q4_AUD_OK; l++) {
        const audar_llm_layer_t *L = &ctx->llm_layers[l];

        /* 1. Pre-RMSNorm + QKV (with pre-loaded Qwen2 QKV bias!) + NeoX RoPE (theta=1e6) */
        q4_aud_rmsnorm(H_mat, L->norm_attn, xn, M, D, eps);

        if (!L->q_w || !L->q_data || !L->k_w || !L->k_data || !L->v_w || !L->v_data ||
            L->q_w->n_dims < 2u || L->k_w->n_dims < 2u || L->v_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (L->q_w->dims[0] != Q_DIM || L->q_w->dims[1] != D ||
            L->k_w->dims[0] != KV_DIM || L->k_w->dims[1] != D ||
            L->v_w->dims[0] != KV_DIM || L->v_w->dims[1] != D) {
            rc = Q4_AUD_ERR_FORMAT;
            break;
        }
        if (M == 1u) {
            /* Single activation quantize + single thread-pool barrier for Q+K+V */
            q4_aud_gemv_multi3(L->q_data, L->q_w->qtype, L->q_w->dims[0], L->q_b, q_buf,
                               L->k_data, L->k_w->qtype, L->k_w->dims[0], L->k_b, k_buf,
                               L->v_data, L->v_w->qtype, L->v_w->dims[0], L->v_b, v_buf,
                               D, xn, nt);
        } else {
            /* Shared-A packing across Q+K+V prefill projections (3x fewer A-packs!) */
            const uint8_t *w_qkv[3] = { L->q_data, L->k_data, L->v_data };
            const uint32_t qt_qkv[3] = { L->q_w->qtype, L->k_w->qtype, L->v_w->qtype };
            const uint32_t n_qkv[3]  = { L->q_w->dims[0], L->k_w->dims[0], L->v_w->dims[0] };
            const float   *b_qkv[3]  = { L->q_b, L->k_b, L->v_b };
            float         *y_qkv[3]  = { q_buf, k_buf, v_buf };
            q4_aud_gemm_multi(3u, w_qkv, qt_qkv, n_qkv, b_qkv, y_qkv, M, D, xn, nt);
        }

        q4_aud_apply_rope_neox(q_buf, M, pos0, H, HD, c->llm_rope_theta);
        q4_aud_apply_rope_neox(k_buf, M, pos0, KVH, HD, c->llm_rope_theta);
        /* Fold 1/sqrt(HD) into Q once before seq_len GQA sweep (whisper.cpp#4244) */
        audar_scale_inplace_f32(q_buf, (size_t)M * Q_DIM, scale);

        float *lk_base = kv->k + (size_t)l * kv->max_seq * kv->kv_dim;
        float *lv_base = kv->v + (size_t)l * kv->max_seq * kv->kv_dim;
        memcpy(lk_base + (size_t)pos0 * KV_DIM, k_buf, (size_t)M * KV_DIM * sizeof(float));
        memcpy(lv_base + (size_t)pos0 * KV_DIM, v_buf, (size_t)M * KV_DIM * sizeof(float));

        /* Causal GQA attention over [0 .. pos0 + m] with 7x KV reuse & parallel dispatch */
        if (gqa_even) {
            audar_gqa_ctx_t gc = {
                q_buf, lk_base, lv_base, att, scores,
                M, pos0, H, KVH, HD, Q_DIM, KV_DIM, grp,
                ws->scores_gchunk, (size_t)(ws->max_seq > 0u ? ws->max_seq : 1u), 1.0f
            };
            int nt_gqa = 1;
            if ((M > 1u && M * KVH >= 4u) || (M == 1u && KVH >= 2u && (pos0 + 1u) >= 128u)) {
                nt_gqa = nt;
                if (nt_gqa > ws->scores_nt) nt_gqa = ws->scores_nt;
                if ((uint32_t)nt_gqa > M * KVH) nt_gqa = (int)(M * KVH);
            }
            if (nt_gqa > 1) {
                q4_aud_parallel_for(audar_gqa_worker, &gc, nt_gqa);
            } else {
                audar_gqa_worker(&gc, 0, 1);
            }
        } else {
            for (uint32_t m = 0u; m < M; m++) {
                const uint32_t seq_len = pos0 + m + 1u;
                const float *qm = q_buf + (size_t)m * Q_DIM;
                float       *am = att   + (size_t)m * Q_DIM;
                for (uint32_t hd = 0u; hd < H; hd++) {
                    const uint32_t kvh = (grp > 0u) ? (hd / grp) : 0u;
                    const float *qh = qm + (size_t)hd * HD;
                    const float *kh_base = lk_base + (size_t)kvh * HD;
                    for (uint32_t t = 0u; t < seq_len; t++) {
                        scores[t] = audar_dot_f32(qh, kh_base + (size_t)t * KV_DIM, HD);
                    }
                    q4_aud_softmax_inplace(scores, seq_len);
                    audar_pv_accum_f32(am + (size_t)hd * HD,
                                       lv_base + (size_t)kvh * HD,
                                       (size_t)KV_DIM, scores, seq_len, HD);
                }
            }
        }

        rc = audar_linear_cached(L->o_w, L->o_data, NULL, att, proj, M, nt);
        if (rc != Q4_AUD_OK) break;
        audar_add_inplace_f32(H_mat, proj, (size_t)M * D);

        /* 2. Pre-RMSNorm + SwiGLU MLP */
        q4_aud_rmsnorm(H_mat, L->norm_mlp, xn, M, D, eps);

        if (!L->gate_w || !L->gate_data || !L->up_w || !L->up_data ||
            L->gate_w->n_dims < 2u || L->up_w->n_dims < 2u) {
            rc = Q4_AUD_ERR_NOTFOUND;
            break;
        }
        if (M == 1u && L->gate_w->dims[0] == FFN && L->up_w->dims[0] == FFN &&
            L->gate_w->dims[1] == D && L->up_w->dims[1] == D) {
            /* Fused Gate+Up+SiLU GEMV: 1 quant, 1 barrier, 0 up[] DRAM traffic! */
            q4_aud_gemv_swiglu(L->gate_data, L->gate_w->qtype, NULL,
                               L->up_data,   L->up_w->qtype,   NULL,
                               FFN, D, xn, gate, nt);
        } else if (M > 1u && L->gate_w->dims[0] == FFN && L->up_w->dims[0] == FFN &&
                   L->gate_w->dims[1] == D && L->up_w->dims[1] == D) {
            const uint8_t *w_gu[2]  = { L->gate_data, L->up_data };
            const uint32_t qt_gu[2] = { L->gate_w->qtype, L->up_w->qtype };
            const uint32_t n_gu[2]  = { FFN, FFN };
            const float   *b_gu[2]  = { NULL, NULL };
            float         *y_gu[2]  = { gate, up };
            q4_aud_gemm_multi(2u, w_gu, qt_gu, n_gu, b_gu, y_gu, M, D, xn, nt);
            const size_t n_inter = (size_t)M * FFN;
            q4_aud_silu_inplace(gate, n_inter);
            for (size_t i = 0u; i < n_inter; i++) gate[i] *= up[i];
        } else {
            rc = audar_linear_cached(L->gate_w, L->gate_data, NULL, xn, gate, M, nt);
            if (rc != Q4_AUD_OK) break;
            rc = audar_linear_cached(L->up_w, L->up_data, NULL, xn, up, M, nt);
            if (rc != Q4_AUD_OK) break;
            const size_t n_inter = (size_t)M * FFN;
            q4_aud_silu_inplace(gate, n_inter);
            for (size_t i = 0u; i < n_inter; i++) gate[i] *= up[i];
        }

        rc = audar_linear_cached(L->down_w, L->down_data, NULL, gate, proj, M, nt);
        if (rc != Q4_AUD_OK) break;
        audar_add_inplace_f32(H_mat, proj, (size_t)M * D);
    }

    if (own_ws) audar_llm_ws_free(&local_ws);
    return rc;
}

/* =========================================================================
 * 4. Speech-Only Top-K / Top-P / Temp / Repetition-Penalty Sampler
 * ========================================================================= */

static uint64_t audar_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

typedef struct cand_s {
    uint32_t idx;
    float    logit;
} cand_t;

static uint32_t audar_sample_speech_head(float *logits,
                                         uint32_t n_rows, /* n_speech + 1 */
                                         const uint32_t *hist_rows,
                                         uint32_t n_hist,
                                         bool mask_eos,
                                         bool deterministic,
                                         float temp,
                                         uint32_t top_k,
                                         float top_p,
                                         float rep_penalty,
                                         uint64_t *rng_st) {
    const uint32_t eos_row = n_rows - 1u;
    if (mask_eos) logits[eos_row] = -1e30f;

    /* Exact HuggingFace RepetitionPenaltyLogitsProcessor on recently generated codes (O(W) stack hash) */
    if (rep_penalty > 1.0001f && n_hist > 0u) {
        const uint32_t win_start = (n_hist > 256u) ? (n_hist - 256u) : 0u;
        uint32_t seen_tab[512];
        memset(seen_tab, 0xFF, sizeof(seen_tab)); /* UINT32_MAX = empty slot */
        for (uint32_t i = win_start; i < n_hist; i++) {
            const uint32_t r = hist_rows[i];
            if (r >= n_rows) continue;
            uint32_t slot = (r * 2654435761u) & 511u;
            bool dup = false;
            while (seen_tab[slot] != UINT32_MAX) {
                if (seen_tab[slot] == r) { dup = true; break; }
                slot = (slot + 1u) & 511u;
            }
            if (dup) continue;
            seen_tab[slot] = r;
            if (logits[r] > 0.0f) logits[r] /= rep_penalty;
            else                  logits[r] *= rep_penalty;
        }
    }

    if (deterministic || temp < 1e-4f || top_k <= 1u) {
        uint32_t best = 0u;
        float best_v = logits[0];
        uint32_t i = 1u;
#if defined(__aarch64__)
        if (n_rows >= 8u) {
            float32x4_t vmax_v = vld1q_f32(logits);
            static const uint32_t k_init_idx[4] = { 0u, 1u, 2u, 3u };
            uint32x4_t vidx_v = vld1q_u32(k_init_idx);
            const uint32x4_t vstep = vdupq_n_u32(4u);
            uint32x4_t vcur = vaddq_u32(vidx_v, vstep);
            i = 4u;
            for (; i + 4u <= n_rows; i += 4u) {
                const float32x4_t lv = vld1q_f32(logits + i);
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
        for (; i < n_rows; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    /* Fast single-sweep NEON-filtered O(N) top-K insertion buffer (K <= 64, 0-ULP exact!) */
    uint32_t k = (top_k > 64u) ? 64u : top_k;
    if (k > n_rows) k = n_rows;
    cand_t top[64];
    uint32_t cnt = 0u;
    uint32_t i = 0u;
    for (; i < n_rows && cnt < k; i++) {
        const float lv = logits[i];
        uint32_t pos = cnt++;
        while (pos > 0u && lv > top[pos - 1u].logit) {
            top[pos] = top[pos - 1u];
            pos--;
        }
        top[pos].idx   = i;
        top[pos].logit = lv;
    }
#if defined(__aarch64__)
    for (; i + 4u <= n_rows; i += 4u) {
        const float thresh = top[k - 1u].logit;
        const float32x4_t lv4 = vld1q_f32(logits + i);
        const uint32x4_t  gt4 = vcgtq_f32(lv4, vdupq_n_f32(thresh));
        if (vmaxvq_u32(gt4) == 0u) continue;
        for (uint32_t lane = 0u; lane < 4u; lane++) {
            const float lv = logits[i + lane];
            if (lv > top[k - 1u].logit) {
                uint32_t pos = k - 1u;
                while (pos > 0u && lv > top[pos - 1u].logit) {
                    top[pos] = top[pos - 1u];
                    pos--;
                }
                top[pos].idx   = i + lane;
                top[pos].logit = lv;
            }
        }
    }
#endif
    for (; i < n_rows; i++) {
        const float lv = logits[i];
        if (lv > top[k - 1u].logit) {
            uint32_t pos = k - 1u;
            while (pos > 0u && lv > top[pos - 1u].logit) {
                top[pos] = top[pos - 1u];
                pos--;
            }
            top[pos].idx   = i;
            top[pos].logit = lv;
        }
    }

    const float inv_t = 1.0f / temp;
    const float max_l = top[0].logit;
    float probs[64];
    double psum = 0.0;
    for (uint32_t i = 0u; i < cnt; i++) {
        probs[i] = expf((top[i].logit - max_l) * inv_t);
        psum += (double)probs[i];
    }
    const double inv_s = (psum > 1e-30) ? (1.0 / psum) : 1.0;
    double cum = 0.0;
    uint32_t keep = cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        probs[i] = (float)((double)probs[i] * inv_s);
        cum += (double)probs[i];
        if (top_p > 0.0f && top_p < 1.0f && cum >= (double)top_p) {
            keep = i + 1u;
            break;
        }
    }

    double ksum = 0.0;
    for (uint32_t i = 0u; i < keep; i++) ksum += (double)probs[i];
    const double u = ((double)(audar_splitmix64(rng_st) >> 11) * (1.0 / 9007199254740992.0)) * ksum;
    double acc = 0.0;
    for (uint32_t i = 0u; i < keep; i++) {
        acc += (double)probs[i];
        if (acc >= u) return top[i].idx;
    }
    return top[0].idx;
}

/* =========================================================================
 * 5. Exact NeuCodec 24 kHz Decoder (FSQ + ResnetBlock + 12L RoFormer + ISTFT)
 * ========================================================================= */

/* Zero-bloat [C_out, K * C_in] Conv1d via single-shot ARM64 SMMLA/SDOT GEMM
 * using caller-owned reusable im2col scratch (zero per-call calloc/free!) */
static int neucodec_conv1d_gemm_cached(const q4_audio_tensor_entry_t *w_te,
                                       const uint8_t *w_data,
                                       const float *b_opt,
                                       const float *x, /* [T, C_in] */
                                       float *y,       /* [T, C_out] */
                                       float *im2col,  /* [T, >= K * C_in] */
                                       uint32_t T,
                                       uint32_t C_in,
                                       uint32_t K,
                                       int n_threads) {
    if (!w_te || !w_data) return Q4_AUD_ERR_NOTFOUND;
    const uint32_t pad = K / 2u;
    const size_t kc = (size_t)K * C_in;
    const size_t row_bytes = (size_t)C_in * sizeof(float);

    for (uint32_t t = 0u; t < T; t++) {
        float *row = im2col + (size_t)t * kc;
        for (uint32_t k = 0u; k < K; k++) {
            const int src_t = (int)t + (int)k - (int)pad;
            float *dst_k = row + (size_t)k * C_in;
            if (src_t >= 0 && src_t < (int)T) {
                memcpy(dst_k, x + (size_t)src_t * C_in, row_bytes);
            } else {
                memset(dst_k, 0, row_bytes);
            }
        }
    }

    return audar_linear_cached(w_te, w_data, b_opt, im2col, y, T, n_threads);
}

static int neucodec_resnet_block_cached(const q4_tts_audar_ctx_t *ctx,
                                        const audar_codec_resblock_t *rb,
                                        float *x,      /* [T, D], updated in-place */
                                        float *h1,     /* [T, D] scratch */
                                        float *h2,     /* [T, D] scratch */
                                        float *im2col, /* [T, >= 3*D] scratch */
                                        uint32_t T,
                                        int n_threads) {
    const audar_cfg_t *c = &ctx->cfg;
    const uint32_t D = c->codec_dim;
    const size_t TD  = (size_t)T * D;

    /* norm1(GroupNorm32) -> SiLU -> conv1(k=3, pad=1) */
    q4_aud_groupnorm(x, rb->norm1_w, rb->norm1_b, h1, T, D, c->codec_gn_groups, c->codec_rms_eps);
    q4_aud_silu_inplace(h1, TD);

    int rc = neucodec_conv1d_gemm_cached(rb->conv1_w, rb->conv1_data, rb->conv1_b,
                                         h1, h2, im2col, T, D, 3u, n_threads);
    if (rc != Q4_AUD_OK) return rc;

    /* norm2(GroupNorm32) -> SiLU -> conv2(k=3, pad=1) -> residual */
    q4_aud_groupnorm(h2, rb->norm2_w, rb->norm2_b, h1, T, D, c->codec_gn_groups, c->codec_rms_eps);
    q4_aud_silu_inplace(h1, TD);

    rc = neucodec_conv1d_gemm_cached(rb->conv2_w, rb->conv2_data, rb->conv2_b,
                                     h1, h2, im2col, T, D, 3u, n_threads);
    if (rc == Q4_AUD_OK) {
        audar_add_inplace_f32(x, h2, TD);
    }
    return rc;
}

typedef struct audar_roformer_sdpa_ctx_s {
    const float *q_buf;
    const float *k_buf;
    const float *v_buf;
    float       *att_b;
    float       *scores_all; /* [nt * T] */
    uint32_t     T;
    uint32_t     D;
    uint32_t     H;
    uint32_t     HD;
} audar_roformer_sdpa_ctx_t;

static void audar_roformer_sdpa_worker(void *vctx, int tid, int nt) {
    const audar_roformer_sdpa_ctx_t *s = (const audar_roformer_sdpa_ctx_t *)vctx;
    float *scores = s->scores_all + (size_t)tid * s->T;
    const uint32_t T  = s->T;
    const uint32_t D  = s->D;
    const uint32_t HD = s->HD;

    for (uint32_t h = (uint32_t)tid; h < s->H; h += (uint32_t)nt) {
        const uint32_t hoff = h * HD;
        const float *kh_base = s->k_buf + hoff;
        const float *vh_base = s->v_buf + hoff;
        for (uint32_t ti = 0u; ti < T; ti++) {
            const float *qt = s->q_buf + (size_t)ti * D + hoff;
            /* q_buf is pre-scaled by 1/sqrt(HD) once per layer (whisper.cpp#4244) */
            for (uint32_t tj = 0u; tj < T; tj++) {
                scores[tj] = audar_dot_f32(qt, kh_base + (size_t)tj * D, HD);
            }
            q4_aud_softmax_inplace(scores, T);
            audar_pv_accum_f32(s->att_b + (size_t)ti * D + hoff,
                               vh_base, (size_t)D, scores, T, HD);
        }
    }
}

static inline bool audar_check_abort(const q4_tts_audar_ctx_t *ctx,
                                     bool check_ctx_abort,
                                     const _Atomic bool *pipe_abort_opt) {
    if (check_ctx_abort &&
        atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
        return true;
    }
    if (pipe_abort_opt &&
        atomic_load_explicit(pipe_abort_opt, memory_order_acquire)) {
        return true;
    }
    return false;
}

static int audar_decode_codes_to_spec_ex(const q4_tts_audar_ctx_t *ctx,
                                         const uint32_t *codes,
                                         uint32_t n_codes,
                                         bool check_abort,
                                         const _Atomic bool *pipe_abort_opt,
                                         int n_threads,
                                         bool *out_aborted,
                                         float **out_re,
                                         float **out_im) {
    if (out_aborted) *out_aborted = false;
    if (!ctx || !codes || n_codes == 0u || !out_re || !out_im) return Q4_AUD_ERR_ARG;
    *out_re = NULL;
    *out_im = NULL;
    if (!ctx->codec.ready) return Q4_AUD_ERR_NOTFOUND;
    if (audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }

    const audar_cfg_t *c = &ctx->cfg;
    const audar_codec_cache_t *cc = &ctx->codec;
    const uint32_t T   = n_codes;
    const uint32_t D   = c->codec_dim;
    const uint32_t H   = c->codec_heads;
    const uint32_t HD  = c->codec_head_dim;
    const uint32_t MLP = c->codec_mlp_dim;
    const int      nt  = (n_threads > 0) ? n_threads : 1;

    int nt_sdpa = (nt > 8) ? 8 : nt;
    if ((uint32_t)nt_sdpa > H) nt_sdpa = (int)(H > 0u ? H : 1u);

    /* 1. Exact vqp 1.17.8 ResidualFSQ (levels=[4]*8) -> folded codec.fsq_proj [D, 8] + b */
    float *fsq_z  = (float *)malloc((size_t)T * 8u * sizeof(float));
    float *x      = (float *)malloc((size_t)T * D * sizeof(float));
    float *tmp_d  = (float *)malloc((size_t)T * D * sizeof(float));
    float *rb_h2  = (float *)malloc((size_t)T * D * sizeof(float));
    float *im2col = (float *)malloc((size_t)T * 7u * D * sizeof(float));
    if (!fsq_z || !x || !tmp_d || !rb_h2 || !im2col) {
        free(fsq_z); free(x); free(tmp_d); free(rb_h2); free(im2col);
        return Q4_AUD_ERR_OOM;
    }

    for (uint32_t t = 0u; t < T; t++) {
        const uint32_t code = codes[t] & 0xFFFFu;
        float *zt = fsq_z + (size_t)t * 8u;
        for (uint32_t i = 0u; i < 8u; i++) {
            const uint32_t d = (code >> (2u * i)) & 3u;
            zt[i] = c->codec_fsq_preserve_sym
                  ? ((float)d * (2.0f / 3.0f) - 1.0f)
                  : (((float)d - 2.0f) * 0.5f); /* exact {-1.0, -0.5, 0.0, +0.5} */
        }
    }
    int rc = audar_linear_cached(cc->fsq_w, cc->fsq_data, cc->fsq_b, fsq_z, tmp_d, T, nt);
    free(fsq_z);
    if (rc != Q4_AUD_OK) { free(x); free(tmp_d); free(rb_h2); free(im2col); return rc; }

    /* 2. codec.embed Conv1d(D, D, k=7, pad=3) -> 2x prior ResnetBlock (zero extra allocs!) */
    rc = neucodec_conv1d_gemm_cached(cc->embed_w, cc->embed_data, cc->embed_b,
                                     tmp_d, x, im2col, T, D, 7u, nt);
    if (rc == Q4_AUD_OK && audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(x); free(tmp_d); free(rb_h2); free(im2col);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }
    if (rc == Q4_AUD_OK) rc = neucodec_resnet_block_cached(ctx, &cc->prior[0], x, tmp_d, rb_h2, im2col, T, nt);
    if (rc == Q4_AUD_OK && audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(x); free(tmp_d); free(rb_h2); free(im2col);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }
    if (rc == Q4_AUD_OK) rc = neucodec_resnet_block_cached(ctx, &cc->prior[1], x, tmp_d, rb_h2, im2col, T, nt);
    if (rc != Q4_AUD_OK) { free(x); free(tmp_d); free(rb_h2); free(im2col); return rc; }

    /* 3. 12L RoFormer TransformerBlock (cached weights + parallel 16-head SDPA!) */
    float *qkv        = (float *)malloc((size_t)T * (3u * D) * sizeof(float));
    float *q_buf      = (float *)malloc((size_t)T * D * sizeof(float));
    float *k_buf      = (float *)malloc((size_t)T * D * sizeof(float));
    float *v_buf      = (float *)malloc((size_t)T * D * sizeof(float));
    float *att_b      = (float *)malloc((size_t)T * D * sizeof(float));
    float *scores_all = (float *)malloc((size_t)nt_sdpa * T * sizeof(float));
    float *mlp_h      = (float *)malloc((size_t)T * MLP * sizeof(float));
    if (!qkv || !q_buf || !k_buf || !v_buf || !att_b || !scores_all || !mlp_h) {
        free(x); free(tmp_d); free(rb_h2); free(im2col);
        free(qkv); free(q_buf); free(k_buf); free(v_buf); free(att_b); free(scores_all); free(mlp_h);
        return Q4_AUD_ERR_OOM;
    }

    const float attn_scale = 1.0f / sqrtf((float)HD);
    bool aborted = false;
    for (uint32_t l = 0u; l < c->codec_layers && rc == Q4_AUD_OK; l++) {
        if (audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
            aborted = true;
            break;
        }
        const audar_codec_layer_t *L = &cc->layers[l];

        q4_aud_rmsnorm(x, L->norm_att, tmp_d, T, D, c->codec_rms_eps);

        rc = audar_linear_cached(L->c_attn_w, L->c_attn_data, NULL, tmp_d, qkv, T, nt);
        if (rc != Q4_AUD_OK) break;

        /* Unpack [T, 3*D] -> Q[T, D], K[T, D], V[T, D] */
        for (uint32_t t = 0u; t < T; t++) {
            const float *src = qkv + (size_t)t * (3u * D);
            memcpy(q_buf + (size_t)t * D, src + 0u * D, (size_t)D * sizeof(float));
            memcpy(k_buf + (size_t)t * D, src + 1u * D, (size_t)D * sizeof(float));
            memcpy(v_buf + (size_t)t * D, src + 2u * D, (size_t)D * sizeof(float));
        }

        if (c->codec_rope_time) {
            q4_aud_apply_rope_interleaved(q_buf, T, 0u, H, HD, c->codec_rope_theta);
            q4_aud_apply_rope_interleaved(k_buf, T, 0u, H, HD, c->codec_rope_theta);
        }
        audar_scale_inplace_f32(q_buf, (size_t)T * D, attn_scale);

        /* Parallel bidirectional 16-head SDPA (ARM64 NEON Q.K & register-resident P.V) */
        audar_roformer_sdpa_ctx_t sc = {
            q_buf, k_buf, v_buf, att_b, scores_all, T, D, H, HD
        };
        if (nt_sdpa > 1 && T >= 8u) {
            q4_aud_parallel_for(audar_roformer_sdpa_worker, &sc, nt_sdpa);
        } else {
            audar_roformer_sdpa_worker(&sc, 0, 1);
        }

        rc = audar_linear_cached(L->c_proj_w, L->c_proj_data, NULL, att_b, tmp_d, T, nt);
        if (rc != Q4_AUD_OK) break;
        audar_add_inplace_f32(x, tmp_d, (size_t)T * D);

        /* 2-layer SiLU MLP: norm_ffn -> fc1 -> SiLU -> fc2 -> residual */
        q4_aud_rmsnorm(x, L->norm_ffn, tmp_d, T, D, c->codec_rms_eps);

        rc = audar_linear_cached(L->fc1_w, L->fc1_data, NULL, tmp_d, mlp_h, T, nt);
        if (rc != Q4_AUD_OK) break;
        q4_aud_silu_inplace(mlp_h, (size_t)T * MLP);

        rc = audar_linear_cached(L->fc2_w, L->fc2_data, NULL, mlp_h, tmp_d, T, nt);
        if (rc != Q4_AUD_OK) break;
        audar_add_inplace_f32(x, tmp_d, (size_t)T * D);
    }

    free(qkv); free(q_buf); free(k_buf); free(v_buf); free(att_b); free(scores_all); free(mlp_h);
    if (aborted || audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(x); free(tmp_d); free(rb_h2); free(im2col);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }
    if (rc != Q4_AUD_OK) { free(x); free(tmp_d); free(rb_h2); free(im2col); return rc; }

    /* 4. 2x post ResnetBlock -> LayerNorm(eps=1e-6) -> head_out[n_fft+2, D] -> ISTFT(same) */
    rc = neucodec_resnet_block_cached(ctx, &cc->post[0], x, tmp_d, rb_h2, im2col, T, nt);
    if (rc == Q4_AUD_OK && audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(x); free(tmp_d); free(rb_h2); free(im2col);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }
    if (rc == Q4_AUD_OK) rc = neucodec_resnet_block_cached(ctx, &cc->post[1], x, tmp_d, rb_h2, im2col, T, nt);
    free(rb_h2);
    free(im2col);
    if (rc != Q4_AUD_OK) { free(x); free(tmp_d); return rc; }
    if (audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(x); free(tmp_d);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }

    q4_aud_layernorm(x, cc->final_norm_w, cc->final_norm_b, tmp_d, T, D, c->codec_rms_eps);
    free(x);

    const uint32_t n_bins = c->n_fft / 2u + 1u;
    const uint32_t out_ch = c->n_fft + 2u;
    float *hpred = (float *)malloc((size_t)T * out_ch * sizeof(float));
    float *sre   = (float *)malloc((size_t)T * n_bins * sizeof(float));
    float *sim   = (float *)malloc((size_t)T * n_bins * sizeof(float));
    if (!hpred || !sre || !sim) {
        free(tmp_d); free(hpred); free(sre); free(sim);
        return Q4_AUD_ERR_OOM;
    }

    rc = audar_linear_cached(cc->head_out_w, cc->head_out_data, cc->head_out_b, tmp_d, hpred, T, nt);
    free(tmp_d);
    if (rc != Q4_AUD_OK) { free(hpred); free(sre); free(sim); return rc; }

    for (uint32_t t = 0u; t < T; t++) {
        const float *pt = hpred + (size_t)t * out_ch;
        float *rt = sre + (size_t)t * n_bins;
        float *it = sim + (size_t)t * n_bins;
        for (uint32_t k = 0u; k < n_bins; k++) {
            float m = expf(fminf(pt[k], 10.0f));
            if (m > 100.0f) m = 100.0f;
            const float ph = pt[n_bins + k];
            rt[k] = m * cosf(ph);
            it[k] = m * sinf(ph);
        }
    }
    free(hpred);
    *out_re = sre;
    *out_im = sim;
    return Q4_AUD_OK;
}

static int audar_decode_codes_core(const q4_tts_audar_ctx_t *ctx,
                                   const uint32_t *codes,
                                   uint32_t n_codes,
                                   bool check_abort,
                                   const _Atomic bool *pipe_abort_opt,
                                   int n_threads,
                                   bool *out_aborted,
                                   float **out_pcm_f32,
                                   size_t *out_n_pcm) {
    if (out_aborted) *out_aborted = false;
    if (!ctx || !codes || n_codes == 0u || !out_pcm_f32 || !out_n_pcm) return Q4_AUD_ERR_ARG;
    *out_pcm_f32 = NULL;
    *out_n_pcm   = 0u;

    float *sre = NULL, *sim = NULL;
    bool aborted = false;
    int rc = audar_decode_codes_to_spec_ex(ctx, codes, n_codes, check_abort, pipe_abort_opt,
                                           n_threads, &aborted, &sre, &sim);
    if (rc != Q4_AUD_OK) return rc;
    if (aborted || audar_check_abort(ctx, check_abort, pipe_abort_opt)) {
        free(sre); free(sim);
        if (out_aborted) *out_aborted = true;
        return Q4_AUD_OK;
    }

    const audar_cfg_t *c = &ctx->cfg;
    float *pcm = NULL;
    size_t n_pcm = 0u;
    rc = q4_aud_istft_same(sre, sim, n_codes, c->n_fft, c->hop_length, &pcm, &n_pcm);
    free(sre); free(sim);
    if (rc != Q4_AUD_OK) return rc;

    for (size_t i = 0u; i < n_pcm; i++) {
        if (!isfinite(pcm[i])) pcm[i] = 0.0f;
        else if (pcm[i] < -1.0f) pcm[i] = -1.0f;
        else if (pcm[i] >  1.0f) pcm[i] =  1.0f;
    }
    *out_pcm_f32 = pcm;
    *out_n_pcm   = n_pcm;
    return Q4_AUD_OK;
}

int q4_tts_audar_decode_codes(const q4_tts_audar_ctx_t *ctx,
                              const uint32_t *codes,
                              uint32_t n_codes,
                              float **out_pcm_f32,
                              size_t *out_n_pcm) {
    return audar_decode_codes_core(ctx, codes, n_codes, false, NULL,
                                   ctx ? ctx->n_threads : 1, NULL, out_pcm_f32, out_n_pcm);
}

void q4_tts_audar_request_abort(q4_tts_audar_ctx_t *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->abort_requested, true, memory_order_release);
}

void q4_tts_audar_set_step_hook(q4_tts_audar_ctx_t *ctx, q4_tts_step_hook_t hook, void *user) {
    if (!ctx) return;
    ctx->step_hook      = hook;
    ctx->step_hook_user = user;
}

void q4_tts_audar_set_stream_async(q4_tts_audar_ctx_t *ctx, bool enable) {
    if (!ctx) return;
    ctx->stream_async = enable;
}

bool q4_tts_audar_get_last_stream_info(const q4_tts_audar_ctx_t *ctx,
                                       uint32_t *out_ttfa_codes,
                                       uint32_t *out_total_codes,
                                       uint32_t *out_n_flushes,
                                       bool *out_aborted) {
    if (!ctx) return false;
    if (out_ttfa_codes)  *out_ttfa_codes  = ctx->last_stream_ttfa_codes;
    if (out_total_codes) *out_total_codes = ctx->last_stream_total_codes;
    if (out_n_flushes)   *out_n_flushes   = ctx->last_stream_n_flushes;
    if (out_aborted)     *out_aborted     = ctx->last_stream_aborted;
    return true;
}

/* =========================================================================
 * 6. Lifecycle, Atomic SHA-256 On-Disk Voice Prefix Cache (.q4vkv v1) & API
 * ========================================================================= */

#define Q4_VKV_VERSION              1u
#define Q4_VKV_DTYPE_F32            0u
#define Q4_VKV_DEFAULT_MAX_BYTES    (64u * 1024u * 1024u)
#define Q4_VKV_HARD_ENTRY_MAX_BYTES (64u * 1024u * 1024u)

typedef struct q4_vkv_hdr_s {
    uint8_t  magic[4];           /* "Q4VK" */
    uint32_t version;            /* 1 */
    uint32_t dtype;              /* 0 = FP32 (0-ULP bit-exact) */
    uint32_t n_layers;
    uint32_t prefix_len;
    uint32_t kv_dim;
    uint32_t flags;              /* 0 */
    uint32_t reserved;           /* 0 */
    uint8_t  key_sha256[32];
    uint8_t  payload_sha256[32]; /* SHA-256(hdr[0..63] || pad[0..31] || K || V) */
    uint8_t  pad[32];
} q4_vkv_hdr_t;

_Static_assert(sizeof(q4_vkv_hdr_t) == 128u, "q4_vkv_hdr_t must be 128 bytes");

static _Atomic uint64_t g_vkv_tmp_seq = 0ULL;

static bool audar_ct_eq32(const uint8_t a[32], const uint8_t b[32]) {
    uint8_t diff = 0u;
    for (int i = 0; i < 32; i++) diff |= (uint8_t)(a[i] ^ b[i]);
    return diff == 0u;
}

static bool audar_vkv_sizes(uint32_t n_layers, uint32_t prefix_len, uint32_t kv_dim,
                            size_t *out_kv_bytes, size_t *out_total_bytes) {
    if (n_layers == 0u || prefix_len == 0u || kv_dim == 0u) return false;
    if ((size_t)n_layers > SIZE_MAX / (size_t)prefix_len) return false;
    size_t elems = (size_t)n_layers * (size_t)prefix_len;
    if (elems > SIZE_MAX / (size_t)kv_dim) return false;
    elems *= (size_t)kv_dim;
    if (elems > SIZE_MAX / (2u * sizeof(float))) return false;
    const size_t kv_bytes = elems * sizeof(float);
    if (sizeof(q4_vkv_hdr_t) > SIZE_MAX - 2u * kv_bytes) return false;
    const size_t total = sizeof(q4_vkv_hdr_t) + 2u * kv_bytes;
    if (total > Q4_VKV_HARD_ENTRY_MAX_BYTES) return false;
    *out_kv_bytes    = kv_bytes;
    *out_total_bytes = total;
    return true;
}

static void audar_vkv_compute_key_sha256(const q4_tts_audar_ctx_t *ctx,
                                         const char *vname,
                                         const uint32_t *pref_ids,
                                         uint32_t pref_len,
                                         uint8_t out_key[32]) {
    const q4_audio_file_t *f = ctx->file;
    const audar_cfg_t *c = &ctx->cfg;
    q4_aud_sha256_ctx_t sh;
    q4_aud_sha256_init(&sh);

    static const uint8_t k_dom[8] = { 'Q','4','V','K','_','v','1', 0 };
    q4_aud_sha256_update(&sh, k_dom, sizeof(k_dom));
    q4_aud_sha256_update(&sh, &f->hdr, sizeof(f->hdr));

    uint64_t fsz = (uint64_t)f->file_size;
    q4_aud_sha256_update(&sh, &fsz, sizeof(fsz));

    if (f->tensors && f->hdr.n_tensors > 0u) {
        q4_aud_sha256_update(&sh, f->tensors, (size_t)f->hdr.n_tensors * sizeof(q4_audio_tensor_entry_t));
    }

    /* If pack hdr.sha256 is unsigned (all zero, e.g. dev/unit-test pack), hash file bytes
     * directly so any weight or metadata edit invalidates stale cache entries fail-closed! */
    uint8_t nz = 0u;
    for (int i = 0; i < 32; i++) nz |= f->hdr.sha256[i];
    if (nz == 0u && f->map_base && f->file_size > 0u) {
        if (f->file_size <= 4u * 1024u * 1024u) {
            q4_aud_sha256_update(&sh, f->map_base, f->file_size);
        } else {
            const size_t chunk = 65536u;
            q4_aud_sha256_update(&sh, f->map_base, chunk);
            q4_aud_sha256_update(&sh, f->map_base + (f->file_size / 2u - chunk / 2u), chunk);
            q4_aud_sha256_update(&sh, f->map_base + (f->file_size - chunk), chunk);
        }
    }

    uint32_t geom[8];
    geom[0] = c->llm_layers;
    geom[1] = c->llm_hidden;
    geom[2] = c->llm_inter;
    geom[3] = c->llm_heads;
    geom[4] = c->llm_kv_heads;
    geom[5] = c->llm_head_dim;
    memcpy(&geom[6], &c->llm_rms_eps, 4u);
    memcpy(&geom[7], &c->llm_rope_theta, 4u);
    q4_aud_sha256_update(&sh, geom, sizeof(geom));

    const char *vn = vname ? vname : "";
    q4_aud_sha256_update(&sh, vn, strlen(vn) + 1u);
    q4_aud_sha256_update(&sh, &pref_len, sizeof(pref_len));
    if (pref_ids && pref_len > 0u) {
        q4_aud_sha256_update(&sh, pref_ids, (size_t)pref_len * sizeof(uint32_t));
    }
    q4_aud_sha256_final(&sh, out_key);
}

static void audar_vkv_compute_payload_sha256(const q4_vkv_hdr_t *hdr,
                                             const float *k_buf,
                                             const float *v_buf,
                                             size_t kv_bytes,
                                             uint8_t out_dig[32]) {
    q4_aud_sha256_ctx_t sh;
    q4_aud_sha256_init(&sh);
    q4_aud_sha256_update(&sh, (const uint8_t *)hdr, 64u); /* magic..key_sha256 */
    q4_aud_sha256_update(&sh, hdr->pad, sizeof(hdr->pad));
    q4_aud_sha256_update(&sh, k_buf, kv_bytes);
    q4_aud_sha256_update(&sh, v_buf, kv_bytes);
    q4_aud_sha256_final(&sh, out_dig);
}

static bool audar_vkv_resolve_dir(const q4_tts_audar_ctx_t *ctx, char *out_dir, size_t cap) {
    if (!ctx || !out_dir || cap < 16u) return false;
    if (ctx->prefix_cache_max_bytes == 0u) return false;

    if (ctx->prefix_cache_dir_explicit) {
        if (!ctx->prefix_cache_dir || !ctx->prefix_cache_dir[0]) return false;
        int n = snprintf(out_dir, cap, "%s", ctx->prefix_cache_dir);
        return (n > 0 && (size_t)n < cap);
    }

    const char *env = getenv("Q4_AUDIO_PREFIX_CACHE_DIR");
    if (env && env[0]) {
        if (strcmp(env, "0") == 0 || strcmp(env, "off") == 0 || strcmp(env, "OFF") == 0 ||
            strcmp(env, "none") == 0 || strcmp(env, "NONE") == 0 || strcmp(env, "false") == 0) {
            return false;
        }
        int n = snprintf(out_dir, cap, "%s", env);
        return (n > 0 && (size_t)n < cap);
    }

    /* Zero-config app-private auto-cache beside the pack file (skip world-writable /tmp) */
    if (!ctx->file || !ctx->file->file_path || !ctx->file->file_path[0]) return false;
    const char *slash = strrchr(ctx->file->file_path, '/');
    if (!slash || slash == ctx->file->file_path) return false;
    const size_t dlen = (size_t)(slash - ctx->file->file_path);
    if ((dlen == 4u && memcmp(ctx->file->file_path, "/tmp", 4u) == 0) ||
        (dlen == 8u && memcmp(ctx->file->file_path, "/var/tmp", 8u) == 0)) {
        return false;
    }
    int n = snprintf(out_dir, cap, "%.*s/.q4_voice_kv_cache", (int)dlen, ctx->file->file_path);
    return (n > 0 && (size_t)n < cap);
}

static bool audar_vkv_format_entry_path(const char *dir, const uint8_t key_sha256[32],
                                        char *out_path, size_t cap,
                                        char *out_name_opt, size_t name_cap) {
    static const char k_hex[] = "0123456789abcdef";
    char hex[33];
    for (int i = 0; i < 16; i++) {
        hex[2 * i]     = k_hex[(key_sha256[i] >> 4) & 0xFu];
        hex[2 * i + 1] = k_hex[key_sha256[i] & 0xFu];
    }
    hex[32] = '\0';
    if (out_name_opt && name_cap > 0u) {
        int nn = snprintf(out_name_opt, name_cap, "vkv_%s.q4vkv", hex);
        if (nn <= 0 || (size_t)nn >= name_cap) return false;
    }
    int n = snprintf(out_path, cap, "%s/vkv_%s.q4vkv", dir, hex);
    return (n > 0 && (size_t)n < cap);
}

static bool audar_read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0u;
    while (got < len) {
        ssize_t r = read(fd, p + got, len - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

static bool audar_write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0u;
    while (put < len) {
        ssize_t w = write(fd, p + put, len - put);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        put += (size_t)w;
    }
    return true;
}

static bool audar_vkv_try_load(const q4_tts_audar_ctx_t *ctx,
                               const uint8_t key_sha256[32],
                               uint32_t pref_len,
                               uint32_t kv_dim,
                               float **out_k,
                               float **out_v) {
    *out_k = NULL;
    *out_v = NULL;
    char dir[512], path[640];
    if (!audar_vkv_resolve_dir(ctx, dir, sizeof(dir))) return false;

    struct stat dst;
    if (lstat(dir, &dst) != 0 || S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) return false;
    if (!audar_vkv_format_entry_path(dir, key_sha256, path, sizeof(path), NULL, 0u)) return false;

    size_t kv_bytes = 0u, total_bytes = 0u;
    if (!audar_vkv_sizes(ctx->cfg.llm_layers, pref_len, kv_dim, &kv_bytes, &total_bytes)) return false;
    if (total_bytes > ctx->prefix_cache_max_bytes) return false;

    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return false; /* rejects missing files AND symlinks (ELOOP) */

    struct stat fst;
    const bool fstat_ok = (fstat(fd, &fst) == 0);
    if (!fstat_ok || !S_ISREG(fst.st_mode) ||
        fst.st_size < 0 || (uint64_t)fst.st_size != (uint64_t)total_bytes) {
        close(fd);
        /* Unlink truncated/corrupted regular file (never symlink; open had O_NOFOLLOW) */
        if (fstat_ok && S_ISREG(fst.st_mode)) (void)unlink(path);
        return false;
    }

    q4_vkv_hdr_t hdr;
    if (!audar_read_all_fd(fd, &hdr, sizeof(hdr))) {
        close(fd);
        (void)unlink(path);
        return false;
    }

    bool hdr_ok = (memcmp(hdr.magic, "Q4VK", 4u) == 0 &&
                   hdr.version    == Q4_VKV_VERSION &&
                   hdr.dtype      == Q4_VKV_DTYPE_F32 &&
                   hdr.n_layers   == ctx->cfg.llm_layers &&
                   hdr.prefix_len == pref_len &&
                   hdr.kv_dim     == kv_dim &&
                   hdr.flags      == 0u &&
                   hdr.reserved   == 0u &&
                   audar_ct_eq32(hdr.key_sha256, key_sha256));
    if (!hdr_ok) {
        close(fd);
        (void)unlink(path);
        return false;
    }

    float *k_buf = (float *)malloc(kv_bytes);
    float *v_buf = (float *)malloc(kv_bytes);
    if (!k_buf || !v_buf) {
        free(k_buf); free(v_buf);
        close(fd);
        return false;
    }

    bool io_ok = audar_read_all_fd(fd, k_buf, kv_bytes) && audar_read_all_fd(fd, v_buf, kv_bytes);
    if (!io_ok) {
        close(fd);
        free(k_buf); free(v_buf);
        (void)unlink(path);
        return false;
    }

    uint8_t dig[32];
    audar_vkv_compute_payload_sha256(&hdr, k_buf, v_buf, kv_bytes, dig);
    if (!audar_ct_eq32(dig, hdr.payload_sha256)) {
        close(fd);
        free(k_buf); free(v_buf);
        (void)unlink(path); /* fail-closed self-heal on 1-bit corruption */
        return false;
    }

    /* Refresh mtime on verified DISK-HIT via O_NOFOLLOW fd for true LRU eviction */
    (void)futimens(fd, NULL);
    close(fd);
    *out_k = k_buf;
    *out_v = v_buf;
    return true;
}

typedef struct audar_vkv_dir_item_s {
    char     name[128];
    uint64_t size;
    int64_t  mt_sec;
    int64_t  mt_nsec;
} audar_vkv_dir_item_t;

static void audar_vkv_evict_dir(const char *dir, const char *skip_name,
                                size_t new_bytes, size_t max_bytes) {
    DIR *dp = opendir(dir);
    if (!dp) return;

    audar_vkv_dir_item_t *items = NULL;
    size_t count = 0u, cap = 0u;
    uint64_t total = 0ULL;

    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        const size_t nlen = strlen(nm);
        if (nlen < 10u || nlen >= sizeof(items[0].name)) continue;
        if (nm[0] == '.') continue; /* skip .tmp_* hidden files */
        if (memcmp(nm + nlen - 6u, ".q4vkv", 6u) != 0) continue;
        if (skip_name && strcmp(nm, skip_name) == 0) continue;

        char full[640];
        int pn = snprintf(full, sizeof(full), "%s/%s", dir, nm);
        if (pn <= 0 || (size_t)pn >= sizeof(full)) continue;
        struct stat st;
        if (lstat(full, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) continue;

        if (count >= cap) {
            size_t ncap = (cap == 0u) ? 16u : (cap * 2u);
            audar_vkv_dir_item_t *ni = (audar_vkv_dir_item_t *)realloc(items, ncap * sizeof(*ni));
            if (!ni) break;
            items = ni;
            cap   = ncap;
        }
        memcpy(items[count].name, nm, nlen + 1u);
        items[count].size    = (uint64_t)st.st_size;
        items[count].mt_sec  = (int64_t)st.st_mtim.tv_sec;
        items[count].mt_nsec = (int64_t)st.st_mtim.tv_nsec;
        total += items[count].size;
        count++;
    }
    closedir(dp);

    /* Evict oldest .q4vkv entries until total + new_bytes <= max_bytes */
    while (count > 0u && total + (uint64_t)new_bytes > (uint64_t)max_bytes) {
        size_t old_i = 0u;
        for (size_t i = 1u; i < count; i++) {
            if (items[i].mt_sec < items[old_i].mt_sec ||
                (items[i].mt_sec == items[old_i].mt_sec &&
                 items[i].mt_nsec < items[old_i].mt_nsec)) {
                old_i = i;
            }
        }
        char full[640];
        int pn = snprintf(full, sizeof(full), "%s/%s", dir, items[old_i].name);
        if (pn > 0 && (size_t)pn < sizeof(full)) (void)unlink(full);
        if (total >= items[old_i].size) total -= items[old_i].size;
        else                            total = 0ULL;
        items[old_i] = items[count - 1u];
        count--;
    }
    free(items);
}

static void audar_vkv_save_atomic(const q4_tts_audar_ctx_t *ctx,
                                  const uint8_t key_sha256[32],
                                  uint32_t pref_len,
                                  uint32_t kv_dim,
                                  const float *k_buf,
                                  const float *v_buf) {
    char dir[512], final_path[640], entry_name[64], tmp_path[640];
    if (!audar_vkv_resolve_dir(ctx, dir, sizeof(dir))) return;

    size_t kv_bytes = 0u, total_bytes = 0u;
    if (!audar_vkv_sizes(ctx->cfg.llm_layers, pref_len, kv_dim, &kv_bytes, &total_bytes)) return;
    if (total_bytes > ctx->prefix_cache_max_bytes) return;

    if (mkdir(dir, 0700) != 0 && errno != EEXIST) return;
    struct stat dst;
    if (lstat(dir, &dst) != 0 || S_ISLNK(dst.st_mode) || !S_ISDIR(dst.st_mode)) return;

    if (!audar_vkv_format_entry_path(dir, key_sha256, final_path, sizeof(final_path),
                                     entry_name, sizeof(entry_name))) return;

    /* Refuse to overwrite an existing symlink at target path */
    struct stat fst;
    if (lstat(final_path, &fst) == 0 && S_ISLNK(fst.st_mode)) return;

    audar_vkv_evict_dir(dir, entry_name, total_bytes, ctx->prefix_cache_max_bytes);

    q4_vkv_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "Q4VK", 4u);
    hdr.version    = Q4_VKV_VERSION;
    hdr.dtype      = Q4_VKV_DTYPE_F32;
    hdr.n_layers   = ctx->cfg.llm_layers;
    hdr.prefix_len = pref_len;
    hdr.kv_dim     = kv_dim;
    memcpy(hdr.key_sha256, key_sha256, 32u);
    audar_vkv_compute_payload_sha256(&hdr, k_buf, v_buf, kv_bytes, hdr.payload_sha256);

    const uint64_t seq = atomic_fetch_add_explicit(&g_vkv_tmp_seq, 1ULL, memory_order_relaxed);
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/.tmp_%lu_%llu.q4vkv",
                      dir, (unsigned long)getpid(), (unsigned long long)seq);
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return;

    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return;

    bool ok = audar_write_all_fd(fd, &hdr, sizeof(hdr)) &&
              audar_write_all_fd(fd, k_buf, kv_bytes) &&
              audar_write_all_fd(fd, v_buf, kv_bytes) &&
              (fsync(fd) == 0);
    if (close(fd) != 0) ok = false;
    if (!ok || rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
    }
}

void q4_tts_audar_set_prefix_cache_dir(q4_tts_audar_ctx_t *ctx, const char *dir_or_null) {
    if (!ctx) return;
    free(ctx->prefix_cache_dir);
    ctx->prefix_cache_dir          = NULL;
    ctx->prefix_cache_dir_explicit = true;
    if (dir_or_null && dir_or_null[0]) {
        const size_t n = strlen(dir_or_null);
        ctx->prefix_cache_dir = (char *)malloc(n + 1u);
        if (ctx->prefix_cache_dir) memcpy(ctx->prefix_cache_dir, dir_or_null, n + 1u);
    }
}

void q4_tts_audar_set_prefix_cache_max_bytes(q4_tts_audar_ctx_t *ctx, size_t max_bytes) {
    if (!ctx) return;
    ctx->prefix_cache_max_bytes = max_bytes;
}

bool q4_tts_audar_get_last_prefix_source(const q4_tts_audar_ctx_t *ctx, int *out_source) {
    if (!ctx || !out_source) return false;
    *out_source = ctx->last_prefix_source;
    return true;
}

void q4_tts_audar_clear_prefix_cache(q4_tts_audar_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->cached_k);
    free(ctx->cached_v);
    ctx->cached_k          = NULL;
    ctx->cached_v          = NULL;
    ctx->cached_prefix_len = 0u;
    ctx->cached_voice[0]   = '\0';
}

static void audar_codec_resblock_free(audar_codec_resblock_t *rb) {
    if (!rb) return;
    free(rb->norm1_w); free(rb->norm1_b);
    free(rb->norm2_w); free(rb->norm2_b);
    free(rb->conv1_b); free(rb->conv2_b);
    memset(rb, 0, sizeof(*rb));
}

static void audar_codec_cache_free(q4_tts_audar_ctx_t *ctx) {
    if (!ctx) return;
    audar_codec_cache_t *cc = &ctx->codec;
    free(cc->fsq_b);
    free(cc->embed_b);
    audar_codec_resblock_free(&cc->prior[0]);
    audar_codec_resblock_free(&cc->prior[1]);
    audar_codec_resblock_free(&cc->post[0]);
    audar_codec_resblock_free(&cc->post[1]);
    if (cc->layers) {
        for (uint32_t l = 0u; l < cc->n_layers; l++) {
            free(cc->layers[l].norm_att);
            free(cc->layers[l].norm_ffn);
        }
        free(cc->layers);
    }
    free(cc->final_norm_w);
    free(cc->final_norm_b);
    free(cc->head_out_b);
    memset(cc, 0, sizeof(*cc));
}

static void audar_codec_resblock_init(const q4_audio_file_t *f, const char *prefix,
                                      uint32_t D, audar_codec_resblock_t *rb) {
    char nm[64];
    snprintf(nm, sizeof(nm), "%s.norm1.w", prefix); (void)audar_load_vec_f32(f, nm, D, &rb->norm1_w);
    snprintf(nm, sizeof(nm), "%s.norm1.b", prefix); (void)audar_load_vec_f32(f, nm, D, &rb->norm1_b);
    snprintf(nm, sizeof(nm), "%s.norm2.w", prefix); (void)audar_load_vec_f32(f, nm, D, &rb->norm2_w);
    snprintf(nm, sizeof(nm), "%s.norm2.b", prefix); (void)audar_load_vec_f32(f, nm, D, &rb->norm2_b);
    snprintf(nm, sizeof(nm), "%s.conv1.w", prefix); rb->conv1_w = q4_aud_find_tensor(f, nm);
    snprintf(nm, sizeof(nm), "%s.conv2.w", prefix); rb->conv2_w = q4_aud_find_tensor(f, nm);
    rb->conv1_data = rb->conv1_w ? q4_aud_tensor_data(f, rb->conv1_w) : NULL;
    rb->conv2_data = rb->conv2_w ? q4_aud_tensor_data(f, rb->conv2_w) : NULL;
    if (rb->conv1_w && rb->conv1_w->n_dims >= 2u) {
        snprintf(nm, sizeof(nm), "%s.conv1.b", prefix);
        (void)audar_load_vec_f32(f, nm, rb->conv1_w->dims[0], &rb->conv1_b);
    }
    if (rb->conv2_w && rb->conv2_w->n_dims >= 2u) {
        snprintf(nm, sizeof(nm), "%s.conv2.b", prefix);
        (void)audar_load_vec_f32(f, nm, rb->conv2_w->dims[0], &rb->conv2_b);
    }
}

static bool audar_codec_cache_init(q4_tts_audar_ctx_t *ctx) {
    const q4_audio_file_t *f = ctx->file;
    const audar_cfg_t *c = &ctx->cfg;
    const uint32_t D = c->codec_dim;
    audar_codec_cache_t *cc = &ctx->codec;
    memset(cc, 0, sizeof(*cc));

    cc->fsq_w     = q4_aud_find_tensor(f, "codec.fsq_proj.w");
    cc->fsq_data  = cc->fsq_w ? q4_aud_tensor_data(f, cc->fsq_w) : NULL;
    if (cc->fsq_w && cc->fsq_w->n_dims >= 2u) {
        (void)audar_load_vec_f32(f, "codec.fsq_proj.b", cc->fsq_w->dims[0], &cc->fsq_b);
    }

    cc->embed_w    = q4_aud_find_tensor(f, "codec.embed.w");
    cc->embed_data = cc->embed_w ? q4_aud_tensor_data(f, cc->embed_w) : NULL;
    if (cc->embed_w && cc->embed_w->n_dims >= 2u) {
        (void)audar_load_vec_f32(f, "codec.embed.b", cc->embed_w->dims[0], &cc->embed_b);
    }

    audar_codec_resblock_init(f, "codec.prior.0", D, &cc->prior[0]);
    audar_codec_resblock_init(f, "codec.prior.1", D, &cc->prior[1]);
    audar_codec_resblock_init(f, "codec.post.0",  D, &cc->post[0]);
    audar_codec_resblock_init(f, "codec.post.1",  D, &cc->post[1]);

    if (c->codec_layers > 0u) {
        cc->layers = (audar_codec_layer_t *)calloc(c->codec_layers, sizeof(audar_codec_layer_t));
        if (!cc->layers) { audar_codec_cache_free(ctx); return false; }
        cc->n_layers = c->codec_layers;
        for (uint32_t l = 0u; l < c->codec_layers; l++) {
            audar_codec_layer_t *L = &cc->layers[l];
            char nm[64];
            snprintf(nm, sizeof(nm), "codec.L%u.norm_att", l); (void)audar_load_vec_f32(f, nm, D, &L->norm_att);
            snprintf(nm, sizeof(nm), "codec.L%u.norm_ffn", l); (void)audar_load_vec_f32(f, nm, D, &L->norm_ffn);
            snprintf(nm, sizeof(nm), "codec.L%u.c_attn.w", l); L->c_attn_w = q4_aud_find_tensor(f, nm);
            snprintf(nm, sizeof(nm), "codec.L%u.c_proj.w", l); L->c_proj_w = q4_aud_find_tensor(f, nm);
            snprintf(nm, sizeof(nm), "codec.L%u.fc1.w",    l); L->fc1_w    = q4_aud_find_tensor(f, nm);
            snprintf(nm, sizeof(nm), "codec.L%u.fc2.w",    l); L->fc2_w    = q4_aud_find_tensor(f, nm);
            L->c_attn_data = L->c_attn_w ? q4_aud_tensor_data(f, L->c_attn_w) : NULL;
            L->c_proj_data = L->c_proj_w ? q4_aud_tensor_data(f, L->c_proj_w) : NULL;
            L->fc1_data    = L->fc1_w    ? q4_aud_tensor_data(f, L->fc1_w)    : NULL;
            L->fc2_data    = L->fc2_w    ? q4_aud_tensor_data(f, L->fc2_w)    : NULL;
        }
    }

    (void)audar_load_vec_f32(f, "codec.final_norm.w", D, &cc->final_norm_w);
    (void)audar_load_vec_f32(f, "codec.final_norm.b", D, &cc->final_norm_b);
    cc->head_out_w    = q4_aud_find_tensor(f, "codec.head_out.w");
    cc->head_out_data = cc->head_out_w ? q4_aud_tensor_data(f, cc->head_out_w) : NULL;
    if (cc->head_out_w && cc->head_out_w->n_dims >= 2u) {
        (void)audar_load_vec_f32(f, "codec.head_out.b", cc->head_out_w->dims[0], &cc->head_out_b);
    }

    cc->ready = true;
    return true;
}

static void audar_llm_cache_free(q4_tts_audar_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->llm_layers) {
        for (uint32_t l = 0u; l < ctx->n_llm_layers_cached; l++) {
            free(ctx->llm_layers[l].norm_attn);
            free(ctx->llm_layers[l].norm_mlp);
            free(ctx->llm_layers[l].q_b);
            free(ctx->llm_layers[l].k_b);
            free(ctx->llm_layers[l].v_b);
        }
        free(ctx->llm_layers);
        ctx->llm_layers = NULL;
        ctx->n_llm_layers_cached = 0u;
    }
    free(ctx->llm_final_norm);
    ctx->llm_final_norm = NULL;
}

static bool audar_llm_cache_init(q4_tts_audar_ctx_t *ctx) {
    const q4_audio_file_t *f = ctx->file;
    const audar_cfg_t *c = &ctx->cfg;
    const uint32_t D = c->llm_hidden;

    ctx->te_txt   = q4_aud_find_tensor(f, "llm.text_embed.w");
    ctx->te_sph   = q4_aud_find_tensor(f, "llm.speech_head.w");
    ctx->sph_data = ctx->te_sph ? q4_aud_tensor_data(f, ctx->te_sph) : NULL;
    (void)audar_load_vec_f32(f, "llm.final_norm", D, &ctx->llm_final_norm);

    if (c->llm_layers == 0u) return true;
    ctx->llm_layers = (audar_llm_layer_t *)calloc(c->llm_layers, sizeof(audar_llm_layer_t));
    if (!ctx->llm_layers) {
        audar_llm_cache_free(ctx);
        return false;
    }
    ctx->n_llm_layers_cached = c->llm_layers;

    for (uint32_t l = 0u; l < c->llm_layers; l++) {
        audar_llm_layer_t *L = &ctx->llm_layers[l];
        char nm[64];

        snprintf(nm, sizeof(nm), "llm.L%u.norm_attn", l);
        (void)audar_load_vec_f32(f, nm, D, &L->norm_attn);
        snprintf(nm, sizeof(nm), "llm.L%u.norm_mlp", l);
        (void)audar_load_vec_f32(f, nm, D, &L->norm_mlp);

        snprintf(nm, sizeof(nm), "llm.L%u.attn.q.w", l);   L->q_w    = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.k.w", l);   L->k_w    = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.v.w", l);   L->v_w    = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.o.w", l);   L->o_w    = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.gate.w", l); L->gate_w = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.up.w", l);   L->up_w   = q4_aud_find_tensor(f, nm);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.down.w", l); L->down_w = q4_aud_find_tensor(f, nm);

        L->q_data    = L->q_w    ? q4_aud_tensor_data(f, L->q_w)    : NULL;
        L->k_data    = L->k_w    ? q4_aud_tensor_data(f, L->k_w)    : NULL;
        L->v_data    = L->v_w    ? q4_aud_tensor_data(f, L->v_w)    : NULL;
        L->o_data    = L->o_w    ? q4_aud_tensor_data(f, L->o_w)    : NULL;
        L->gate_data = L->gate_w ? q4_aud_tensor_data(f, L->gate_w) : NULL;
        L->up_data   = L->up_w   ? q4_aud_tensor_data(f, L->up_w)   : NULL;
        L->down_data = L->down_w ? q4_aud_tensor_data(f, L->down_w) : NULL;

        if (L->q_w && L->q_w->n_dims >= 2u) {
            snprintf(nm, sizeof(nm), "llm.L%u.attn.q.b", l);
            (void)audar_load_vec_f32(f, nm, L->q_w->dims[0], &L->q_b);
        }
        if (L->k_w && L->k_w->n_dims >= 2u) {
            snprintf(nm, sizeof(nm), "llm.L%u.attn.k.b", l);
            (void)audar_load_vec_f32(f, nm, L->k_w->dims[0], &L->k_b);
        }
        if (L->v_w && L->v_w->n_dims >= 2u) {
            snprintf(nm, sizeof(nm), "llm.L%u.attn.v.b", l);
            (void)audar_load_vec_f32(f, nm, L->v_w->dims[0], &L->v_b);
        }
    }
    return true;
}

int q4_tts_audar_open_from_file(q4_audio_file_t *f,
                                int n_threads,
                                q4_tts_audar_ctx_t **out_ctx,
                                char *err_buf,
                                size_t err_cap) {
    if (out_ctx) *out_ctx = NULL;
    if (!f || !out_ctx) return Q4_AUD_ERR_ARG;

    q4_tts_audar_ctx_t *ctx = (q4_tts_audar_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) return Q4_AUD_ERR_OOM;
    ctx->file                   = f;
    ctx->n_threads              = (n_threads > 0) ? n_threads : 4;
    ctx->stream_async           = true;
    ctx->rng_state              = 0x517CC1B727220A95ULL;
    ctx->prefix_cache_max_bytes = Q4_VKV_DEFAULT_MAX_BYTES;
    ctx->last_prefix_source     = Q4_AUD_PREFIX_SRC_MISS;

    audar_cfg_t *c = &ctx->cfg;
    c->sample_rate          = f->hdr.sample_rate ? f->hdr.sample_rate : 24000u;
    c->n_fft                = f->hdr.n_fft       ? f->hdr.n_fft       : 1920u;
    c->hop_length           = f->hdr.hop_length  ? f->hdr.hop_length  : 480u;
    c->istft_pad            = (c->n_fft >= c->hop_length) ? ((c->n_fft - c->hop_length) / 2u) : 0u;
    c->llm_layers           = 24u;
    c->llm_hidden           = 896u;
    c->llm_inter            = 4864u;
    c->llm_heads            = 14u;
    c->llm_kv_heads         = 2u;
    c->llm_head_dim         = 64u;
    c->llm_rms_eps          = 1e-6f;
    c->llm_rope_theta       = 1000000.0f;
    c->llm_vocab_size       = 217668u;
    c->eos_id               = 151645u;
    c->speech_base_id       = 151671u;
    c->n_speech             = 65536u;
    c->ref_text_start_id    = 217652u;
    c->ref_text_end_id      = 217653u;
    c->ref_speech_start_id  = 217654u;
    c->ref_speech_end_id    = 217655u;
    c->target_text_start_id = 217656u;
    c->target_text_end_id   = 217657u;
    c->target_codes_start_id= 217658u;
    c->target_codes_end_id  = 217659u;

    static const char *const k_expr_names[AUDAR_N_EXPR_TAGS] = {
        "[laughs]", "[curious]", "[excited]", "[sighs]",
        "[exhales]", "[mischievously]", "[whispers]", "[sarcastic]"
    };
    for (uint32_t k = 0u; k < AUDAR_N_EXPR_TAGS; k++) {
        snprintf(c->expr_tags[k].text, sizeof(c->expr_tags[k].text), "%s", k_expr_names[k]);
        c->expr_tags[k].id = 217660u + k;
    }

    c->default_temp        = 0.7f;
    c->default_top_k       = 20u;
    c->default_top_p       = 0.8f;
    c->default_rep_penalty = 1.1f;
    c->expressive_temp     = 1.0f;
    c->expressive_top_k    = 40u;
    c->expressive_top_p    = 0.9f;
    c->min_new_tokens      = 20u;
    c->max_new_tokens      = 1500u;

    c->codec_dim           = 1024u;
    c->codec_layers        = 12u;
    c->codec_heads         = 16u;
    c->codec_head_dim      = 64u;
    c->codec_mlp_dim       = 4096u;
    c->codec_gn_groups     = 32u;
    c->codec_rms_eps       = 1e-6f;
    c->codec_rope_theta    = 10000.0f;
    c->codec_rope_time     = false; /* exact match to neuphonic/neucodec bs_roformer5.py */
    c->codec_fsq_preserve_sym = false;

    if (f->meta_json) {
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_layers",            &c->llm_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_hidden",            &c->llm_hidden);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_inter",             &c->llm_inter);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_heads",             &c->llm_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_kv_heads",          &c->llm_kv_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_head_dim",          &c->llm_head_dim);
        (void)q4_aud_meta_get_f32(f->meta_json, "llm_rms_eps",           &c->llm_rms_eps);
        (void)q4_aud_meta_get_f32(f->meta_json, "llm_rope_theta",        &c->llm_rope_theta);
        (void)q4_aud_meta_get_u32(f->meta_json, "llm_vocab_size",        &c->llm_vocab_size);
        (void)q4_aud_meta_get_u32(f->meta_json, "eos_id",                &c->eos_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "speech_base_id",        &c->speech_base_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "n_speech",              &c->n_speech);
        (void)q4_aud_meta_get_u32(f->meta_json, "ref_text_start_id",     &c->ref_text_start_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "ref_text_end_id",       &c->ref_text_end_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "ref_speech_start_id",   &c->ref_speech_start_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "ref_speech_end_id",     &c->ref_speech_end_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "target_text_start_id",  &c->target_text_start_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "target_text_end_id",    &c->target_text_end_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "target_codes_start_id", &c->target_codes_start_id);
        (void)q4_aud_meta_get_u32(f->meta_json, "target_codes_end_id",   &c->target_codes_end_id);
        (void)q4_aud_meta_get_f32(f->meta_json, "default_temp",          &c->default_temp);
        (void)q4_aud_meta_get_u32(f->meta_json, "default_top_k",         &c->default_top_k);
        (void)q4_aud_meta_get_f32(f->meta_json, "default_top_p",         &c->default_top_p);
        (void)q4_aud_meta_get_f32(f->meta_json, "default_rep_penalty",   &c->default_rep_penalty);
        (void)q4_aud_meta_get_f32(f->meta_json, "expressive_temp",       &c->expressive_temp);
        (void)q4_aud_meta_get_u32(f->meta_json, "expressive_top_k",      &c->expressive_top_k);
        (void)q4_aud_meta_get_f32(f->meta_json, "expressive_top_p",      &c->expressive_top_p);
        (void)q4_aud_meta_get_u32(f->meta_json, "min_new_tokens",        &c->min_new_tokens);
        (void)q4_aud_meta_get_u32(f->meta_json, "max_new_tokens",        &c->max_new_tokens);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_dim",             &c->codec_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_layers",          &c->codec_layers);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_heads",           &c->codec_heads);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_head_dim",        &c->codec_head_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_mlp_dim",         &c->codec_mlp_dim);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_gn_groups",       &c->codec_gn_groups);
        (void)q4_aud_meta_get_f32(f->meta_json, "codec_rms_eps",         &c->codec_rms_eps);
        (void)q4_aud_meta_get_f32(f->meta_json, "codec_rope_theta",      &c->codec_rope_theta);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_n_fft",           &c->n_fft);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_hop",             &c->hop_length);
        (void)q4_aud_meta_get_u32(f->meta_json, "codec_pad",             &c->istft_pad);

        char rope_mode[24] = {0};
        if (q4_aud_meta_get_str(f->meta_json, "codec_rope_mode", rope_mode, sizeof(rope_mode))) {
            c->codec_rope_time = (strcmp(rope_mode, "time") == 0);
        }
        audar_parse_expr_tags_json(f->meta_json, c);
        audar_parse_voices_json(f->meta_json, c);
    }

    /* Cross-check tensor shapes against meta_json */
    const q4_audio_tensor_entry_t *te_txt = q4_aud_find_tensor(f, "llm.text_embed.w");
    const q4_audio_tensor_entry_t *te_sph = q4_aud_find_tensor(f, "llm.speech_head.w");
    const q4_audio_tensor_entry_t *te_fsq = q4_aud_find_tensor(f, "codec.fsq_proj.w");
    if (!te_txt || !te_sph || !te_fsq || te_txt->n_dims < 2u || te_sph->n_dims < 2u || te_fsq->n_dims < 2u) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_tts_audar_open: missing required llm.text_embed.w/llm.speech_head.w/codec.fsq_proj.w");
        }
        audar_voices_free(c);
        free(ctx);
        return Q4_AUD_ERR_NOTFOUND;
    }
    if (te_sph->dims[0] < 2u) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_tts_audar_open: llm.speech_head.w must have >= 2 rows");
        }
        audar_voices_free(c);
        free(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    ctx->text_embed_rows = te_txt->dims[0];
    c->llm_hidden        = te_txt->dims[1];
    c->n_speech          = te_sph->dims[0] - 1u;
    c->codec_dim         = te_fsq->dims[0];

    const q4_audio_tensor_entry_t *te_g = q4_aud_find_tensor(f, "llm.L0.mlp.gate.w");
    if (te_g && te_g->n_dims >= 2u) c->llm_inter = te_g->dims[0];
    const q4_audio_tensor_entry_t *te_fc1 = q4_aud_find_tensor(f, "codec.L0.fc1.w");
    if (te_fc1 && te_fc1->n_dims >= 2u) c->codec_mlp_dim = te_fc1->dims[0];
    const q4_audio_tensor_entry_t *te_ho = q4_aud_find_tensor(f, "codec.head_out.w");
    if (te_ho && te_ho->n_dims >= 2u && te_ho->dims[0] >= 4u) c->n_fft = te_ho->dims[0] - 2u;

    if (c->llm_heads == 0u) c->llm_heads = 1u;
    if (c->llm_head_dim == 0u) c->llm_head_dim = c->llm_hidden / c->llm_heads;
    if (c->llm_kv_heads == 0u || c->llm_kv_heads > c->llm_heads) c->llm_kv_heads = c->llm_heads;
    if (c->codec_heads == 0u) c->codec_heads = 1u;
    if (c->codec_head_dim == 0u) c->codec_head_dim = c->codec_dim / c->codec_heads;
    if (c->codec_gn_groups == 0u || (c->codec_dim % c->codec_gn_groups) != 0u) c->codec_gn_groups = 1u;

    if (c->llm_layers > 256u || c->codec_layers > 256u ||
        c->llm_vocab_size > 1048576u || c->llm_hidden == 0u || c->llm_hidden > 16384u ||
        c->codec_dim == 0u || c->codec_dim > 16384u ||
        c->n_fft < 4u || c->n_fft > 65536u ||
        c->hop_length == 0u || c->hop_length > c->n_fft) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "q4_tts_audar_open: invalid model dimensions");
        }
        audar_voices_free(c);
        free(ctx);
        return Q4_AUD_ERR_FORMAT;
    }
    if (c->istft_pad > c->n_fft) c->istft_pad = (c->n_fft - c->hop_length) / 2u;

    /* Optional pruned text ID remap table */
    const q4_audio_tensor_entry_t *te_rm = q4_aud_find_tensor(f, "llm.text_id_remap");
    if (te_rm && te_rm->dims[0] > 0u && te_rm->dims[0] <= 1048576u) {
        float *rf = (float *)malloc((size_t)te_rm->dims[0] * sizeof(float));
        ctx->text_id_remap = (int32_t *)malloc((size_t)te_rm->dims[0] * sizeof(int32_t));
        if (rf && ctx->text_id_remap &&
            q4_aud_tensor_to_f32(f, te_rm, rf, te_rm->dims[0]) == Q4_AUD_OK) {
            ctx->text_id_remap_len = te_rm->dims[0];
            for (uint32_t i = 0u; i < te_rm->dims[0]; i++) {
                ctx->text_id_remap[i] = (int32_t)lrintf(rf[i]);
            }
        } else {
            free(ctx->text_id_remap);
            ctx->text_id_remap = NULL;
        }
        free(rf);
    }

    int rc = bpe_load_blob(f->vocab_buf, f->vocab_len, &ctx->bpe);
    if (rc != Q4_AUD_OK) {
        free(ctx->text_id_remap);
        audar_voices_free(c);
        free(ctx);
        return rc;
    }

    if (!audar_llm_cache_init(ctx) || !audar_codec_cache_init(ctx)) {
        audar_codec_cache_free(ctx);
        audar_llm_cache_free(ctx);
        bpe_free(&ctx->bpe);
        free(ctx->text_id_remap);
        audar_voices_free(c);
        free(ctx);
        return Q4_AUD_ERR_OOM;
    }

    *out_ctx = ctx;
    return Q4_AUD_OK;
}

void q4_tts_audar_close(q4_tts_audar_ctx_t *ctx) {
    if (!ctx) return;
    q4_tts_audar_clear_prefix_cache(ctx);
    free(ctx->prefix_cache_dir);
    audar_codec_cache_free(ctx);
    audar_llm_cache_free(ctx);
    bpe_free(&ctx->bpe);
    free(ctx->text_id_remap);
    audar_voices_free(&ctx->cfg);
    q4_aud_scratch_release();
    q4_aud_file_close(ctx->file); /* calls madvise(MADV_DONTNEED) before munmap */
    free(ctx);
}

static const audar_voice_preset_t *audar_pick_voice(const audar_cfg_t *c, const char *lang_hint_opt) {
    if (c->n_voices == 0u) return NULL;
    if (lang_hint_opt && lang_hint_opt[0]) {
        const char *vp = strstr(lang_hint_opt, "voice=");
        if (vp) {
            vp += 6;
            char vname[64];
            size_t n = 0u;
            while (vp[n] && vp[n] != ';' && vp[n] != ',' && vp[n] != ' ' && n + 1u < sizeof(vname)) {
                vname[n] = vp[n];
                n++;
            }
            vname[n] = '\0';
            for (uint32_t i = 0u; i < c->n_voices; i++) {
                if (strcmp(c->voices[i].name, vname) == 0) return &c->voices[i];
            }
        }
    }
    return &c->voices[0];
}

enum {
    AUDAR_STREAM_FIRST_CHUNK_TOKS  = Q4_AUD_PIPE_DEFAULT_FIRST_CHUNK_TOKS,  /* 16 toks (320 ms @ 50 Hz) */
    AUDAR_STREAM_STEADY_CHUNK_TOKS = Q4_AUD_PIPE_DEFAULT_STEADY_CHUNK_TOKS, /* 25 toks (500 ms @ 50 Hz) */
    AUDAR_STREAM_LEFT_CTX_TOKS     = Q4_AUD_PIPE_DEFAULT_LEFT_CTX_TOKS,     /* 4 toks (80 ms causal) */
    AUDAR_STREAM_RIGHT_CTX_TOKS    = Q4_AUD_PIPE_DEFAULT_RIGHT_CTX_TOKS,    /* 2 toks (40 ms lookahead) */
    AUDAR_STREAM_XFADE_SAMPLES     = Q4_AUD_PIPE_DEFAULT_XFADE_SAMPLES      /* 48 samples (2.0 ms Hann) */
};

/* Pitch-preserving WSOLA (Waveform Similarity Overlap-Add) time-scale modification.
 * Uses 40 ms periodic Hann window with exact 50% COLA overlap (20 ms synthesis hop)
 * and +/- 12 ms normalized cross-correlation phase alignment (zero clicks, preserves pitch). */
static int audar_wsola_time_scale(const float *in,
                                  size_t n_in,
                                  uint32_t sample_rate,
                                  float speed,
                                  float **out_pcm,
                                  size_t *out_n) {
    *out_pcm = NULL;
    *out_n   = 0u;
    if (!in || n_in == 0u || !isfinite(speed) || speed <= 0.0f) return Q4_AUD_ERR_ARG;

    if (fabsf(speed - 1.0f) <= 1e-3f) {
        float *cp = (float *)malloc(n_in * sizeof(float));
        if (!cp) return Q4_AUD_ERR_OOM;
        memcpy(cp, in, n_in * sizeof(float));
        *out_pcm = cp;
        *out_n   = n_in;
        return Q4_AUD_OK;
    }

    size_t n_out = (size_t)llround((double)n_in / (double)speed);
    if (n_out == 0u) n_out = 1u;

    /* Window W = 40 ms (even), hop H = W / 2 = 20 ms, search tolerance delta = +/- 12 ms */
    size_t W = (size_t)((uint64_t)sample_rate * 40ULL / 1000ULL);
    if (W < 64u) W = 64u;
    W &= ~(size_t)1u;
    const size_t H = W / 2u;
    const size_t delta = (size_t)((uint64_t)sample_rate * 12ULL / 1000ULL);

    if (n_in <= W + 4u || n_out <= H) {
        float *dst = (float *)malloc(n_out * sizeof(float));
        if (!dst) return Q4_AUD_ERR_OOM;
        for (size_t i = 0u; i < n_out; i++) {
            const double pos = (n_out > 1u) ? ((double)i * (double)(n_in - 1u) / (double)(n_out - 1u)) : 0.0;
            const size_t i0 = (size_t)pos;
            const size_t i1 = (i0 + 1u < n_in) ? (i0 + 1u) : i0;
            const float frac = (float)(pos - (double)i0);
            dst[i] = in[i0] * (1.0f - frac) + in[i1] * frac;
        }
        *out_pcm = dst;
        *out_n   = n_out;
        return Q4_AUD_OK;
    }

    float *win  = (float *)malloc(W * sizeof(float));
    float *out  = (float *)calloc(n_out, sizeof(float));
    float *wsum = (float *)calloc(n_out, sizeof(float));
    if (!win || !out || !wsum) {
        free(win); free(out); free(wsum);
        return Q4_AUD_ERR_OOM;
    }
    for (size_t k = 0u; k < W; k++) {
        win[k] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)k / (double)W)));
    }

    const size_t max_start = n_in - W;
    size_t prev_in_pos = 0u;

    /* Place first frame at out_pos = 0 */
    {
        const size_t lim = (W <= n_out) ? W : n_out;
        for (size_t k = 0u; k < lim; k++) {
            out[k]  += in[k] * win[k];
            wsum[k] += win[k];
        }
    }

    for (size_t out_pos = H; out_pos < n_out; out_pos += H) {
        const size_t nom_raw = (size_t)llround((double)out_pos * (double)speed);
        const size_t nom = (nom_raw <= max_start) ? nom_raw : max_start;
        size_t ref_pos = prev_in_pos + H;
        if (ref_pos + H > n_in) ref_pos = (n_in > H) ? (n_in - H) : 0u;

        const size_t lo = (nom > delta) ? (nom - delta) : 0u;
        const size_t hi = (nom + delta <= max_start) ? (nom + delta) : max_start;

        /* Compute reference half-frame energy (decimated stride 2 for speed) */
        const float *ref = in + ref_pos;
        double e_ref = 0.0;
        for (size_t k = 0u; k < H; k += 2u) e_ref += (double)ref[k] * (double)ref[k];

        size_t best_cand = nom;
        if (e_ref > 1e-10 && hi > lo) {
            double best_score = -1e30;
            size_t coarse_best = nom;
            for (size_t cand = lo; cand <= hi; cand += 2u) {
                const float *cp = in + cand;
                double dot = 0.0, e_c = 0.0;
                for (size_t k = 0u; k < H; k += 2u) {
                    const double a = (double)ref[k];
                    const double b = (double)cp[k];
                    dot += a * b;
                    e_c += b * b;
                }
                const double sc = dot / (sqrt(e_ref * e_c) + 1e-8);
                if (sc > best_score) {
                    best_score = sc;
                    coarse_best = cand;
                }
            }
            /* Fine +/-2 sample refinement at stride 1 */
            const size_t rlo = (coarse_best > lo + 2u) ? (coarse_best - 2u) : lo;
            const size_t rhi = (coarse_best + 2u < hi) ? (coarse_best + 2u) : hi;
            best_score = -1e30;
            for (size_t cand = rlo; cand <= rhi; cand++) {
                const float *cp = in + cand;
                double dot = 0.0, e_c = 0.0;
                for (size_t k = 0u; k < H; k++) {
                    const double a = (double)ref[k];
                    const double b = (double)cp[k];
                    dot += a * b;
                    e_c += b * b;
                }
                const double sc = dot / (sqrt(e_ref * 2.0 * e_c) + 1e-8);
                if (sc > best_score) {
                    best_score = sc;
                    best_cand = cand;
                }
            }
        }

        const size_t lim = (out_pos + W <= n_out) ? W : (n_out - out_pos);
        for (size_t k = 0u; k < lim; k++) {
            out[out_pos + k]  += in[best_cand + k] * win[k];
            wsum[out_pos + k] += win[k];
        }
        prev_in_pos = best_cand;
    }

    for (size_t i = 0u; i < n_out; i++) {
        float v = (wsum[i] > 1e-6f) ? (out[i] / wsum[i]) : 0.0f;
        if (!isfinite(v)) v = 0.0f;
        else if (v < -1.0f) v = -1.0f;
        else if (v >  1.0f) v =  1.0f;
        out[i] = v;
    }

    free(win);
    free(wsum);
    *out_pcm = out;
    *out_n   = n_out;
    return Q4_AUD_OK;
}

/* Detect stuck identical code or repeating period-1..4 cycle for >= 25 consecutive frames (0.5 s) */
static bool audar_detect_code_loop(const uint32_t *gen, uint32_t n_gen) {
    enum { k_loop_win = 25u };
    if (n_gen < k_loop_win) return false;
    for (uint32_t period = 1u; period <= 4u; period++) {
        if (n_gen < k_loop_win + period) continue;
        bool rep = true;
        const uint32_t start = n_gen - k_loop_win;
        for (uint32_t i = start; i < n_gen; i++) {
            if (gen[i] != gen[i - period]) {
                rep = false;
                break;
            }
        }
        if (rep) return true;
    }
    return false;
}

/* Live q4_audio_pipeline consumer context (Rule-2 zero-contention disjoint pool 1!) */
typedef struct audar_pipe_user_s {
    q4_tts_audar_ctx_t    *ctx;
    q4_aud_inc_streamer_t *streamer;
    float                  speed;
    int                    voc_threads;
    bool                   use_disjoint_pool;
    float                  wsola_tail[AUDAR_STREAM_XFADE_SAMPLES];
    bool                   has_wsola_tail;
    int                    sink_err;
} audar_pipe_user_t;

static int audar_pipe_push_scaled(audar_pipe_user_t *u,
                                  uint32_t sample_rate,
                                  const float *raw_pcm,
                                  size_t raw_n,
                                  bool is_eof) {
    if (fabsf(u->speed - 1.0f) <= 1e-3f) {
        return q4_aud_inc_streamer_push(u->streamer, raw_pcm, raw_n, is_eof);
    }
    if (raw_n == 0u) {
        if (is_eof && u->has_wsola_tail) {
            u->has_wsola_tail = false;
            return q4_aud_inc_streamer_push(u->streamer, u->wsola_tail, AUDAR_STREAM_XFADE_SAMPLES, true);
        }
        return Q4_AUD_OK;
    }
    float *scaled = NULL;
    size_t scaled_n = 0u;
    int rc = audar_wsola_time_scale(raw_pcm, raw_n, sample_rate, u->speed, &scaled, &scaled_n);
    if (rc != Q4_AUD_OK) return rc;

    size_t off = 0u;
    if (u->has_wsola_tail) {
        const size_t xf = (scaled_n >= AUDAR_STREAM_XFADE_SAMPLES) ? AUDAR_STREAM_XFADE_SAMPLES : scaled_n;
        float xfade[AUDAR_STREAM_XFADE_SAMPLES];
        for (size_t j = 0u; j < xf; j++) {
            const float w = 0.5f * (1.0f - cosf((float)M_PI * ((float)j + 0.5f) / (float)xf));
            xfade[j] = (1.0f - w) * u->wsola_tail[j] + w * scaled[j];
        }
        u->has_wsola_tail = false;
        off = xf;
        rc = q4_aud_inc_streamer_push(u->streamer, xfade, xf, is_eof && off == scaled_n);
        if (rc != Q4_AUD_OK) { free(scaled); return rc; }
    }
    const size_t rem = scaled_n - off;
    if (rem > 0u) {
        if (!is_eof && rem > AUDAR_STREAM_XFADE_SAMPLES) {
            const size_t send_n = rem - AUDAR_STREAM_XFADE_SAMPLES;
            memcpy(u->wsola_tail, scaled + off + send_n, AUDAR_STREAM_XFADE_SAMPLES * sizeof(float));
            u->has_wsola_tail = true;
            rc = q4_aud_inc_streamer_push(u->streamer, scaled + off, send_n, false);
        } else {
            rc = q4_aud_inc_streamer_push(u->streamer, scaled + off, rem, is_eof);
        }
    }
    free(scaled);
    return rc;
}

static int audar_pipe_decode_cb(const uint32_t *codes,
                                uint32_t n_codes,
                                uint32_t ctx_left,
                                uint32_t ctx_right,
                                const _Atomic bool *abort_flag,
                                float **out_pcm_f32,
                                size_t *out_n_pcm,
                                void *user) {
    (void)ctx_left;
    (void)ctx_right;
    audar_pipe_user_t *u = (audar_pipe_user_t *)user;
    if (!u || !u->ctx) return Q4_AUD_ERR_ARG;
    /* Rule-2 Contention Guard: route async NeuCodec consumer onto disjoint pool 1
     * so it NEVER contends with Audar LLM producer on g_tpools[0].dispatch_mu! */
    if (u->use_disjoint_pool) {
        q4_aud_thread_set_pool(1);
    }
    bool aborted = false;
    int rc = audar_decode_codes_core(u->ctx, codes, n_codes, true, abort_flag,
                                     u->voc_threads, &aborted, out_pcm_f32, out_n_pcm);
    if (aborted) {
        free(*out_pcm_f32);
        *out_pcm_f32 = NULL;
        *out_n_pcm   = 0u;
    }
    return rc;
}

static bool audar_pipe_pcm_f32_cb(const float *pcm_f32,
                                  size_t n_samples,
                                  uint32_t sample_rate,
                                  bool is_final,
                                  void *user) {
    audar_pipe_user_t *u = (audar_pipe_user_t *)user;
    if (!u || !u->streamer) return false;
    int rc = audar_pipe_push_scaled(u, sample_rate, pcm_f32, n_samples, is_final);
    if (rc != Q4_AUD_OK) {
        u->sink_err = rc;
        atomic_store_explicit(&u->ctx->abort_requested, true, memory_order_release);
        return false;
    }
    bool st_cancel = false;
    q4_aud_inc_streamer_stats(u->streamer, NULL, NULL, &st_cancel);
    if (st_cancel) {
        atomic_store_explicit(&u->ctx->abort_requested, true, memory_order_release);
        return false;
    }
    return !atomic_load_explicit(&u->ctx->abort_requested, memory_order_acquire);
}

static int audar_generate_codes_ex(q4_tts_audar_ctx_t *ctx,
                                   const char *utf8_text,
                                   const char *lang_hint_opt,
                                   uint32_t max_tokens_opt,
                                   bool deterministic_opt,
                                   q4_audio_pipeline_t *pipe_opt,
                                   int llm_threads,
                                   uint32_t **out_codes,
                                   uint32_t *out_n_codes,
                                   const char **out_vname,
                                   uint32_t *out_P,
                                   int *out_prefix_src,
                                   double *out_prefix_ms,
                                   uint32_t *out_n_suf,
                                   double *out_suffix_ms,
                                   double *out_llm_ms) {
    if (out_codes)   *out_codes   = NULL;
    if (out_n_codes) *out_n_codes = 0u;

    const audar_cfg_t *c = &ctx->cfg;
    const q4_audio_file_t *f = ctx->file;
    const q4_audio_tensor_entry_t *te_txt = ctx->te_txt;
    const q4_audio_tensor_entry_t *te_sph = ctx->te_sph;
    const int nt_prefill = (ctx->n_threads > 0) ? ctx->n_threads : 1;
    const int nt_llm     = (llm_threads > 0) ? llm_threads : nt_prefill;
    if (!te_txt || !te_sph || !ctx->sph_data) return Q4_AUD_ERR_NOTFOUND;

    bool has_expr_tag = false;
    char *clean_target = audar_sanitize_target_text(c, utf8_text, &has_expr_tag);
    if (!clean_target) return Q4_AUD_ERR_OOM;

    const uint32_t speakable_cp = audar_count_speakable_cp(c, clean_target);
    if (speakable_cp == 0u) {
        free(clean_target);
        return Q4_AUD_ERR_ARG;
    }

    const audar_voice_preset_t *voice = audar_pick_voice(c, lang_hint_opt);
    const char *vname = voice ? voice->name : "__default__";

    /* 1. Build/reuse cached reference-voice KV prefix (RAM -> verified .q4vkv disk -> prefill) */
    const uint64_t t_pref0 = q4_aud_now_ns();
    int prefix_src = Q4_AUD_PREFIX_SRC_RAM_HIT;
    const uint32_t kv_dim = c->llm_kv_heads * c->llm_head_dim;
    if (!ctx->cached_k || ctx->cached_prefix_len == 0u || strcmp(ctx->cached_voice, vname) != 0) {
        q4_tts_audar_clear_prefix_cache(ctx);
        tok_vec_t pref = { NULL, 0u, 0u };
        bool ok = audar_tokenize_text(ctx, "user: Convert the text to speech:", &pref);
        ok = ok && tok_vec_push(&pref, c->ref_text_start_id);
        if (voice && voice->ref_text && voice->ref_text[0]) {
            ok = ok && audar_tokenize_text(ctx, voice->ref_text, &pref);
        }
        ok = ok && tok_vec_push(&pref, c->ref_text_end_id);
        ok = ok && tok_vec_push(&pref, c->ref_speech_start_id);
        if (voice && voice->ref_codes) {
            for (uint32_t i = 0u; i < voice->n_ref_codes && ok; i++) {
                ok = tok_vec_push(&pref, c->speech_base_id + (voice->ref_codes[i] % c->n_speech));
            }
        }
        ok = ok && tok_vec_push(&pref, c->ref_speech_end_id);
        ok = ok && tok_vec_push(&pref, c->target_text_start_id);
        if (!ok || pref.len == 0u) { free(pref.ids); free(clean_target); return Q4_AUD_ERR_OOM; }

        uint8_t key_sha256[32];
        audar_vkv_compute_key_sha256(ctx, vname, pref.ids, pref.len, key_sha256);

        float *disk_k = NULL, *disk_v = NULL;
        if (audar_vkv_try_load(ctx, key_sha256, pref.len, kv_dim, &disk_k, &disk_v)) {
            prefix_src = Q4_AUD_PREFIX_SRC_DISK_HIT;
            snprintf(ctx->cached_voice, sizeof(ctx->cached_voice), "%s", vname);
            ctx->cached_prefix_len = pref.len;
            ctx->cached_k          = disk_k;
            ctx->cached_v          = disk_v;
            free(pref.ids);
        } else {
            prefix_src = Q4_AUD_PREFIX_SRC_MISS;
            float *H_pref = (float *)malloc((size_t)pref.len * c->llm_hidden * sizeof(float));
            audar_kv_t pkv;
            pkv.n_layers = c->llm_layers;
            pkv.max_seq  = pref.len;
            pkv.kv_dim   = kv_dim;
            pkv.k = (float *)calloc((size_t)c->llm_layers * pref.len * kv_dim, sizeof(float));
            pkv.v = (float *)calloc((size_t)c->llm_layers * pref.len * kv_dim, sizeof(float));
            if (!H_pref || !pkv.k || !pkv.v) {
                free(H_pref); free(pkv.k); free(pkv.v); free(pref.ids); free(clean_target);
                return Q4_AUD_ERR_OOM;
            }

            int prc = Q4_AUD_OK;
            for (uint32_t i = 0u; i < pref.len && prc == Q4_AUD_OK; i++) {
                prc = audar_embed_token(ctx, te_txt, te_sph, pref.ids[i], H_pref + (size_t)i * c->llm_hidden);
            }
            if (prc == Q4_AUD_OK) {
                prc = audar_qwen2_forward_batch(ctx, &pkv, H_pref, pref.len, 0u, NULL, nt_prefill);
            }
            free(H_pref);
            free(pref.ids);
            if (prc != Q4_AUD_OK) {
                free(pkv.k); free(pkv.v); free(clean_target);
                return prc;
            }
            snprintf(ctx->cached_voice, sizeof(ctx->cached_voice), "%s", vname);
            ctx->cached_prefix_len = pref.len;
            ctx->cached_k          = pkv.k;
            ctx->cached_v          = pkv.v;
            audar_vkv_save_atomic(ctx, key_sha256, pref.len, kv_dim, pkv.k, pkv.v);
        }
    }
    ctx->last_prefix_source = prefix_src;

    const double prefix_ms = (double)(q4_aud_now_ns() - t_pref0) * 1e-6;

    /* 2. Build per-turn suffix: "{target}<|TARGET_TEXT_END|>\nassistant:<|TARGET_CODES_START|>" */
    tok_vec_t suf = { NULL, 0u, 0u };
    bool ok = audar_tokenize_text(ctx, clean_target, &suf);
    ok = ok && tok_vec_push(&suf, c->target_text_end_id);
    ok = ok && audar_tokenize_text(ctx, "\nassistant:", &suf);
    ok = ok && tok_vec_push(&suf, c->target_codes_start_id);
    free(clean_target);
    if (!ok || suf.len == 0u) { free(suf.ids); return Q4_AUD_ERR_OOM; }

    uint32_t max_new = (c->max_new_tokens > 0u && c->max_new_tokens <= 1500u)
                     ? c->max_new_tokens
                     : 1500u;
    if (max_tokens_opt >= 65u && max_tokens_opt <= 1500u) {
        max_new = max_tokens_opt;
    }
    {
        uint32_t prop_cap = (speakable_cp <= 125u) ? (speakable_cp * 12u) : 1500u;
        if (prop_cap < 150u) prop_cap = 150u;
        if (max_new > prop_cap) max_new = prop_cap;
    }
    uint32_t min_toks = c->min_new_tokens;
    {
        uint32_t dyn_min = speakable_cp * 2u;
        if (dyn_min < 4u) dyn_min = 4u;
        if (dyn_min < min_toks) min_toks = dyn_min;
        if (min_toks >= max_new) min_toks = (max_new > 1u) ? (max_new - 1u) : 0u;
    }

    const uint32_t P       = ctx->cached_prefix_len;
    const uint32_t max_seq = P + suf.len + max_new;
    audar_kv_t kv;
    kv.n_layers = c->llm_layers;
    kv.max_seq  = max_seq;
    kv.kv_dim   = kv_dim;
    kv.k = (float *)calloc((size_t)c->llm_layers * max_seq * kv_dim, sizeof(float));
    kv.v = (float *)calloc((size_t)c->llm_layers * max_seq * kv_dim, sizeof(float));
    float *H_suf   = (float *)malloc((size_t)suf.len * c->llm_hidden * sizeof(float));
    float *h_cur   = (float *)malloc((size_t)c->llm_hidden * sizeof(float));
    float *h_norm  = (float *)malloc((size_t)c->llm_hidden * sizeof(float));
    const uint32_t n_sph_rows = c->n_speech + 1u;
    float *logits  = (float *)calloc((size_t)n_sph_rows, sizeof(float));
    uint32_t *gen  = (uint32_t *)malloc((size_t)max_new * sizeof(uint32_t));
    if (!kv.k || !kv.v || !H_suf || !h_cur || !h_norm || !logits || !gen) {
        free(kv.k); free(kv.v); free(H_suf); free(h_cur); free(h_norm);
        free(logits); free(gen); free(suf.ids);
        return Q4_AUD_ERR_OOM;
    }

    /* Copy cached ref-voice KV prefix into turn KV buffer (O(1) memcpy per layer!) */
    for (uint32_t l = 0u; l < c->llm_layers; l++) {
        const size_t copy_bytes = (size_t)P * kv_dim * sizeof(float);
        memcpy(kv.k + (size_t)l * max_seq * kv_dim, ctx->cached_k + (size_t)l * P * kv_dim, copy_bytes);
        memcpy(kv.v + (size_t)l * max_seq * kv_dim, ctx->cached_v + (size_t)l * P * kv_dim, copy_bytes);
    }

    /* Prefill suffix in one tiled SMMLA/SDOT batch (full thread budget; consumer is idle!) */
    const uint64_t t_suf0 = q4_aud_now_ns();
    const uint32_t n_suf_toks = suf.len;
    int rc = Q4_AUD_OK;
    for (uint32_t i = 0u; i < suf.len && rc == Q4_AUD_OK; i++) {
        rc = audar_embed_token(ctx, te_txt, te_sph, suf.ids[i], H_suf + (size_t)i * c->llm_hidden);
    }
    if (rc == Q4_AUD_OK) {
        rc = audar_qwen2_forward_batch(ctx, &kv, H_suf, suf.len, P, NULL, nt_prefill);
    }
    if (rc == Q4_AUD_OK) {
        memcpy(h_cur, H_suf + (size_t)(suf.len - 1u) * c->llm_hidden, (size_t)c->llm_hidden * sizeof(float));
    }
    free(H_suf);
    uint32_t pos = P + suf.len;
    free(suf.ids);
    const double suffix_ms = (double)(q4_aud_now_ns() - t_suf0) * 1e-6;

    /* Allocate ONE reusable M=1 decode scratch workspace for the entire autoregressive loop */
    audar_llm_ws_t dec_ws;
    memset(&dec_ws, 0, sizeof(dec_ws));
    if (rc == Q4_AUD_OK && (te_sph->n_dims < 2u || te_sph->dims[0] != n_sph_rows || te_sph->dims[1] != c->llm_hidden)) {
        rc = Q4_AUD_ERR_FORMAT;
    }
    if (rc == Q4_AUD_OK && !audar_llm_ws_alloc(&dec_ws, c, 1u, max_seq, nt_llm)) {
        rc = Q4_AUD_ERR_OOM;
    }

    /* 3. Autoregressive 50 Hz speech-code generation via 3.3x faster speech_head (65,537 rows) */
    const uint64_t t_llm0 = q4_aud_now_ns();
    const float    temp  = has_expr_tag ? c->expressive_temp  : c->default_temp;
    const uint32_t top_k = has_expr_tag ? c->expressive_top_k : c->default_top_k;
    const float    top_p = has_expr_tag ? c->expressive_top_p : c->default_top_p;
    const float    repp  = c->default_rep_penalty;
    const float   *fnorm = ctx->llm_final_norm;
    uint32_t n_gen = 0u;

    for (uint32_t step = 0u; step < max_new && rc == Q4_AUD_OK; step++) {
        if (pipe_opt &&
            (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire) ||
             q4_aud_pipe_is_aborted(pipe_opt))) {
            q4_aud_pipe_request_abort(pipe_opt);
            break;
        }

        q4_aud_rmsnorm(h_cur, fnorm, h_norm, 1u, c->llm_hidden, c->llm_rms_eps);
        q4_aud_gemv(ctx->sph_data, te_sph->qtype, te_sph->dims[0], te_sph->dims[1],
                    NULL, h_norm, logits, nt_llm);

        const bool mask_eos = (step < min_toks);
        const uint32_t chosen = audar_sample_speech_head(
            logits, n_sph_rows, gen, n_gen, mask_eos, deterministic_opt,
            temp, top_k, top_p, repp, &ctx->rng_state);

        if (chosen == c->n_speech) break; /* <|TARGET_CODES_END|> */
        gen[n_gen++] = chosen;

        const bool loop_stop = (!mask_eos) && audar_detect_code_loop(gen, n_gen);
        const bool hit_cap   = (step + 1u >= max_new) || loop_stop;

        if (pipe_opt) {
            if (ctx->step_hook && !ctx->step_hook(step, n_gen, ctx->step_hook_user)) {
                atomic_store_explicit(&ctx->abort_requested, true, memory_order_release);
                q4_aud_pipe_request_abort(pipe_opt);
                break;
            }
            if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire) ||
                q4_aud_pipe_is_aborted(pipe_opt)) {
                q4_aud_pipe_request_abort(pipe_opt);
                break;
            }
            rc = q4_aud_pipe_push_code(pipe_opt, chosen);
            if (rc != Q4_AUD_OK ||
                q4_aud_pipe_is_aborted(pipe_opt) ||
                atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                if (atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
                    q4_aud_pipe_request_abort(pipe_opt);
                }
                break;
            }
            if (hit_cap) break;
        } else if (hit_cap) {
            break;
        }

        rc = q4_aud_tensor_row_to_f32(f, te_sph, chosen, h_cur, c->llm_hidden);
        if (rc != Q4_AUD_OK) break;
        rc = audar_qwen2_forward_batch(ctx, &kv, h_cur, 1u, pos++, &dec_ws, nt_llm);
    }
    const double llm_ms = (double)(q4_aud_now_ns() - t_llm0) * 1e-6;

    audar_llm_ws_free(&dec_ws);
    free(kv.k); free(kv.v); free(h_cur); free(h_norm); free(logits);
    if (rc != Q4_AUD_OK) { free(gen); return rc; }

    if (pipe_opt) {
        if (!q4_aud_pipe_is_aborted(pipe_opt) &&
            !atomic_load_explicit(&ctx->abort_requested, memory_order_acquire)) {
            if (n_gen == 0u) {
                n_gen = 1u;
                rc = q4_aud_pipe_push_code(pipe_opt, 0u);
            }
        } else {
            q4_aud_pipe_request_abort(pipe_opt);
        }
        if (rc == Q4_AUD_OK) {
            rc = q4_aud_pipe_finish(pipe_opt);
        }
        free(gen);
        if (rc != Q4_AUD_OK) return rc;
    } else {
        /* Ensure at least 1 code if EOS fired early (e.g. min_toks==0 on tiny synthetic test) */
        if (n_gen == 0u) {
            gen[0] = 0u;
            n_gen  = 1u;
        }
        if (out_codes) *out_codes = gen;
        else free(gen);
    }

    if (out_n_codes)    *out_n_codes    = n_gen;
    *out_vname      = vname;
    *out_P          = P;
    *out_prefix_src = prefix_src;
    *out_prefix_ms  = prefix_ms;
    *out_n_suf      = n_suf_toks;
    *out_suffix_ms  = suffix_ms;
    *out_llm_ms     = llm_ms;
    return Q4_AUD_OK;
}

static const char *audar_prefix_src_label(int src) {
    if (src == Q4_AUD_PREFIX_SRC_RAM_HIT)  return "HIT";
    if (src == Q4_AUD_PREFIX_SRC_DISK_HIT) return "DISK-HIT";
    return "MISS";
}

int q4_tts_audar_synthesize_f32(q4_tts_audar_ctx_t *ctx,
                                const char *utf8_text,
                                const char *lang_hint_opt,
                                float speed,
                                uint32_t max_tokens_opt,
                                bool deterministic_opt,
                                float **out_pcm_f32,
                                size_t *out_n_pcm,
                                uint32_t *out_sr,
                                uint32_t *out_frames,
                                uint32_t *out_steps) {
    if (!ctx || !utf8_text || !utf8_text[0] || !out_pcm_f32 || !out_n_pcm || !out_sr) {
        return Q4_AUD_ERR_ARG;
    }
    if (!isfinite(speed) || speed <= 0.0f) return Q4_AUD_ERR_ARG;
    if (speed < 0.5f) speed = 0.5f;
    if (speed > 2.0f) speed = 2.0f;
    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);

    *out_pcm_f32 = NULL;
    *out_n_pcm   = 0u;
    *out_sr      = 0u;

    uint32_t *gen = NULL;
    uint32_t n_gen = 0u, P = 0u, n_suf_toks = 0u;
    const char *vname = "__default__";
    int prefix_src = Q4_AUD_PREFIX_SRC_MISS;
    double prefix_ms = 0.0, suffix_ms = 0.0, llm_ms = 0.0;
    int rc = audar_generate_codes_ex(ctx, utf8_text, lang_hint_opt, max_tokens_opt, deterministic_opt,
                                     NULL, ctx->n_threads, &gen, &n_gen, &vname, &P, &prefix_src, &prefix_ms,
                                     &n_suf_toks, &suffix_ms, &llm_ms);
    if (rc != Q4_AUD_OK) return rc;

    /* 4. Decode 50 Hz FSQ codes -> 24 kHz mono FP32 waveform via NeuCodec */
    const uint64_t t_cod0 = q4_aud_now_ns();
    float *pcm = NULL;
    size_t n_pcm = 0u;
    rc = q4_tts_audar_decode_codes(ctx, gen, n_gen, &pcm, &n_pcm);
    free(gen);
    if (rc != Q4_AUD_OK) return rc;

    /* Optional pitch-preserving WSOLA time-scale modification when speed != 1.0 */
    if (fabsf(speed - 1.0f) > 1e-3f) {
        float *scaled = NULL;
        size_t n_scaled = 0u;
        rc = audar_wsola_time_scale(pcm, n_pcm, ctx->cfg.sample_rate, speed, &scaled, &n_scaled);
        free(pcm);
        if (rc != Q4_AUD_OK) return rc;
        pcm   = scaled;
        n_pcm = n_scaled;
    }

    const double codec_ms = (double)(q4_aud_now_ns() - t_cod0) * 1e-6;
    const double gen_hz   = (llm_ms > 1e-3) ? ((double)n_gen / (llm_ms * 1e-3)) : 0.0;
    fprintf(stderr,
            "[audar-tts] voice=%s prefix=%u(%s %.1fms) suffix=%u(%.1fms) llm=%.1fms(%u codes @ %.1fHz) codec=%.1fms\n",
            vname, P, audar_prefix_src_label(prefix_src), prefix_ms, n_suf_toks, suffix_ms,
            llm_ms, n_gen, gen_hz, codec_ms);

    *out_pcm_f32 = pcm;
    *out_n_pcm   = n_pcm;
    *out_sr      = ctx->cfg.sample_rate;
    if (out_frames) *out_frames = n_gen;
    if (out_steps)  *out_steps  = n_gen;
    return Q4_AUD_OK;
}

int q4_tts_audar_synthesize_stream(q4_tts_audar_ctx_t *ctx,
                                   const char *utf8_text,
                                   const char *lang_hint_opt,
                                   float speed,
                                   uint32_t max_tokens_opt,
                                   bool deterministic_opt,
                                   uint32_t target_sample_rate,
                                   q4_pcm_chunk_cb_t cb,
                                   void *user,
                                   size_t *out_emitted_samples,
                                   uint32_t *out_sr,
                                   uint32_t *out_frames,
                                   uint32_t *out_steps,
                                   bool *out_cancelled) {
    if (out_emitted_samples) *out_emitted_samples = 0u;
    if (out_sr)              *out_sr              = 0u;
    if (out_frames)          *out_frames          = 0u;
    if (out_steps)           *out_steps           = 0u;
    if (out_cancelled)       *out_cancelled       = false;
    if (!ctx || !utf8_text || !utf8_text[0] || !cb) return Q4_AUD_ERR_ARG;
    if (!isfinite(speed) || speed <= 0.0f) return Q4_AUD_ERR_ARG;
    if (speed < 0.5f) speed = 0.5f;
    if (speed > 2.0f) speed = 2.0f;

    atomic_store_explicit(&ctx->abort_requested, false, memory_order_release);
    ctx->last_stream_ttfa_codes  = 0u;
    ctx->last_stream_total_codes = 0u;
    ctx->last_stream_n_flushes   = 0u;
    ctx->last_stream_aborted     = false;

    q4_aud_inc_streamer_t *streamer = q4_aud_inc_streamer_create(
        ctx->cfg.sample_rate, target_sample_rate, cb, user);
    if (!streamer) return Q4_AUD_ERR_OOM;

    /* Rule-2 Zero-Contention Partitioning:
     *   - ASYNC (stream_async && n_threads >= 2): LLM producer runs on pool 0 (llm_nt),
     *     NeuCodec consumer runs concurrently on disjoint pool 1 (voc_nt).
     *   - SYNC (!stream_async || n_threads <= 1): inline 0-ULP bit-identical fallback. */
    const bool use_async = (ctx->stream_async && ctx->n_threads >= 2);
    const int voc_nt = use_async ? ((ctx->n_threads >= 4) ? 2 : 1) : ((ctx->n_threads > 0) ? ctx->n_threads : 1);
    const int llm_nt = use_async ? (ctx->n_threads - voc_nt)       : ((ctx->n_threads > 0) ? ctx->n_threads : 1);

    audar_pipe_user_t puser;
    memset(&puser, 0, sizeof(puser));
    puser.ctx               = ctx;
    puser.streamer          = streamer;
    puser.speed             = speed;
    puser.voc_threads       = voc_nt;
    puser.use_disjoint_pool = use_async;
    puser.sink_err          = Q4_AUD_OK;

    q4_aud_pipe_cfg_t pcfg;
    q4_aud_pipe_cfg_default(&pcfg);
    pcfg.sample_rate       = ctx->cfg.sample_rate;
    pcfg.hop_samples       = ctx->cfg.hop_length;
    pcfg.first_chunk_toks  = AUDAR_STREAM_FIRST_CHUNK_TOKS;
    pcfg.steady_chunk_toks = AUDAR_STREAM_STEADY_CHUNK_TOKS;
    pcfg.left_ctx_toks     = AUDAR_STREAM_LEFT_CTX_TOKS;
    pcfg.right_ctx_toks    = AUDAR_STREAM_RIGHT_CTX_TOKS;
    pcfg.xfade_samples     = (ctx->cfg.hop_length >= AUDAR_STREAM_XFADE_SAMPLES)
                           ? AUDAR_STREAM_XFADE_SAMPLES : (ctx->cfg.hop_length / 2u);
    pcfg.exec_mode         = use_async ? Q4_AUD_PIPE_MODE_ASYNC : Q4_AUD_PIPE_MODE_SYNC;
    pcfg.backend           = Q4_AUD_PIPE_BACKEND_CPU_DISJOINT;
    pcfg.vocoder_threads   = voc_nt;
    pcfg.decode_fn         = audar_pipe_decode_cb;
    pcfg.pcm_f32_cb        = audar_pipe_pcm_f32_cb;
    pcfg.external_abort    = &ctx->abort_requested;
    pcfg.user              = &puser;

    q4_audio_pipeline_t *pipe = NULL;
    int rc = q4_aud_pipe_create(&pcfg, &pipe);
    if (rc != Q4_AUD_OK) {
        q4_aud_inc_streamer_destroy(streamer);
        return rc;
    }

    uint32_t n_gen = 0u, P = 0u, n_suf_toks = 0u;
    const char *vname = "__default__";
    int prefix_src = Q4_AUD_PREFIX_SRC_MISS;
    double prefix_ms = 0.0, suffix_ms = 0.0, llm_ms = 0.0;
    rc = audar_generate_codes_ex(ctx, utf8_text, lang_hint_opt, max_tokens_opt, deterministic_opt,
                                 pipe, llm_nt, NULL, &n_gen, &vname, &P, &prefix_src, &prefix_ms,
                                 &n_suf_toks, &suffix_ms, &llm_ms);

    q4_aud_pipe_stats_t pstats;
    q4_aud_pipe_get_stats(pipe, &pstats);
    q4_aud_pipe_destroy(pipe); /* guarantees worker thread joined before reading streamer stats */

    size_t emitted = 0u;
    uint32_t final_sr = 0u;
    bool st_cancel = false;
    q4_aud_inc_streamer_stats(streamer, &emitted, &final_sr, &st_cancel);
    q4_aud_inc_streamer_destroy(streamer);

    if (rc == Q4_AUD_OK && puser.sink_err != Q4_AUD_OK) rc = puser.sink_err;
    const bool cancelled = pstats.aborted || st_cancel ||
                           atomic_load_explicit(&ctx->abort_requested, memory_order_acquire);
    ctx->last_stream_ttfa_codes  = pstats.ttfa_tokens;
    ctx->last_stream_total_codes = n_gen;
    ctx->last_stream_n_flushes   = pstats.chunks_dispatched;
    ctx->last_stream_aborted     = cancelled;
    if (rc != Q4_AUD_OK) return rc;

    const double pure_llm_ms = use_async ? llm_ms
                             : ((llm_ms > pstats.vocoder_ms) ? (llm_ms - pstats.vocoder_ms) : 0.0);
    const double gen_hz = (pure_llm_ms > 1e-3) ? ((double)n_gen / (pure_llm_ms * 1e-3)) : 0.0;
    fprintf(stderr,
            "[audar-tts-stream] mode=%s(llm=%dT,voc=%dT) voice=%s prefix=%u(%s %.1fms) suffix=%u(%.1fms) "
            "llm=%.1fms(%u codes @ %.1fHz) codec=%.1fms(overlap=%.0f%%) flushes=%u ttfa_toks=%u emitted=%zu@%uHz%s\n",
            use_async ? "ASYNC" : "SYNC", llm_nt, voc_nt,
            vname, P, audar_prefix_src_label(prefix_src), prefix_ms, n_suf_toks, suffix_ms,
            pure_llm_ms, n_gen, gen_hz, pstats.vocoder_ms, pstats.vocoder_overlap_pct,
            pstats.chunks_completed, pstats.ttfa_tokens, emitted, final_sr,
            cancelled ? " [BARGE-IN-STOP]" : "");

    if (out_emitted_samples) *out_emitted_samples = emitted;
    if (out_sr)              *out_sr              = final_sr;
    if (out_frames)          *out_frames          = n_gen;
    if (out_steps)           *out_steps           = n_gen;
    if (out_cancelled)       *out_cancelled       = cancelled;
    return Q4_AUD_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
