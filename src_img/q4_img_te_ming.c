/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_te_ming.c — Real BailingMoeV2 Text Encoder + 28L Bidirectional Qwen2
 *                    Connector + Zero-Dependency Byte-Level BPE Tokenizer
 *
 * Implements Stage 1 of Ming-Image-0.2-Design over ming_bailing_te_w4g64.q4img:
 *   - 0-RAM O_DIRECT row lookup into word_embeddings [157184, 2048] (BF16).
 *   - Appends 256 learnable query tokens (query_tokens_dict.16x16 [256, 2048]).
 *   - 20L BailingMoeV2 causal transformer (H=2048, 16Q/4KV, hd=128, Partial-64
 *     NeoX RoPE theta=600000, L0 dense MLP inter=5120, L1..19 sparse MoE with
 *     n_group=8, topk_group=4, top_k=8, routed_scaling=2.5, lex_rank[256] W4_G64
 *     on-demand expert streaming + Q8_G64 shared expert).
 *   - Dual conditioning outputs:
 *       1) cap_feats_2 [T_prompt, 3840]: concat(tap5, tap12, tap20)[:T_prompt]
 *          -> proj_directvlm (RMSNorm + Q8_G64 Linear).
 *       2) scale_embeds [256, 2560]: tap20[T_prompt : T_prompt+256]
 *          -> proj_in -> 28L FULL BIDIRECTIONAL Qwen2 connector (H=1536, 12Q/2KV,
 *             with Q/K/V bias, full 128-d NeoX RoPE theta=1e6) -> norm -> proj_out.
 *   - Peak Stage 1 RAM <= 260 MiB (skips unused embed_tokens & linear_proj = -262 MiB).
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MING_TE_VOCAB       157184u
#define MING_TE_DIM         2048u
#define MING_TE_HEADS       16u
#define MING_TE_KV_HEADS    4u
#define MING_TE_HEAD_DIM    128u
#define MING_TE_ROT_DIM     64u    /* partial_rotary_factor = 0.5 */
#define MING_TE_ROPE_THETA  600000.0f
#define MING_TE_DENSE_MLP   5120u
#define MING_TE_MOE_INTER   512u
#define MING_TE_NUM_EXPERTS 256u
#define MING_TE_N_GROUP     8u
#define MING_TE_TOPK_GROUP  4u
#define MING_TE_TOP_K       8u
#define MING_TE_ROUTE_SCALE 2.5f
#define MING_TE_N_LAYERS    20u
#define MING_TE_N_QUERIES   256u
#define MING_TE_NORM_EPS    1e-6f

#define MING_CONN_LAYERS    28u
#define MING_CONN_DIM       1536u
#define MING_CONN_MLP       8960u
#define MING_CONN_HEADS     12u
#define MING_CONN_KV_HEADS  2u
#define MING_CONN_HEAD_DIM  128u
#define MING_CONN_ROPE_TH   1000000.0f
#define MING_CONN_OUT_DIM   2560u
#define MING_DIRECT_OUT_DIM 3840u
#define MING_TE_SLOT_BYTES  (32u * 1024u * 1024u) /* max TE tensor ~24 MB */

/* =========================================================================
 * 1. Canonical Lexicographical Expert Rank Table ("0","1","10","100",...)
 * ========================================================================= */

static int cmp_expert_lex(const void *a, const void *b) {
    char sa[8], sb[8];
    snprintf(sa, sizeof(sa), "%u", *(const uint32_t *)a);
    snprintf(sb, sizeof(sb), "%u", *(const uint32_t *)b);
    return strcmp(sa, sb);
}

void q4_img_ming_build_expert_lex_rank(uint16_t out_lex_rank[256]) {
    uint32_t order[256];
    for (uint32_t i = 0u; i < 256u; i++) order[i] = i;
    qsort(order, 256u, sizeof(uint32_t), cmp_expert_lex);
    for (uint32_t pos = 0u; pos < 256u; pos++) {
        out_lex_rank[order[pos]] = (uint16_t)pos;
    }
}

/* =========================================================================
 * 2. Zero-Dependency HuggingFace Byte-Level BPE Tokenizer (mllm_tokenizer.json)
 * ========================================================================= */

static uint64_t fnv1a_bytes(const char *s, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct str_u32_entry {
    char    *key;
    uint32_t len;
    uint32_t val;
    bool     used;
} str_u32_entry_t;

typedef struct str_u32_map {
    str_u32_entry_t *slots;
    size_t           cap; /* power of 2 */
} str_u32_map_t;

static bool map_init(str_u32_map_t *m, size_t cap_pow2) {
    m->slots = (str_u32_entry_t *)calloc(cap_pow2, sizeof(str_u32_entry_t));
    m->cap   = m->slots ? cap_pow2 : 0u;
    return m->slots != NULL;
}

static void map_free(str_u32_map_t *m) {
    if (!m || !m->slots) return;
    for (size_t i = 0u; i < m->cap; i++) free(m->slots[i].key);
    free(m->slots);
    m->slots = NULL;
    m->cap   = 0u;
}

static bool map_put(str_u32_map_t *m, const char *k, size_t len, uint32_t val) {
    if (!m->slots || m->cap == 0u) return false;
    const size_t mask = m->cap - 1u;
    size_t idx = (size_t)fnv1a_bytes(k, len) & mask;
    for (size_t probe = 0u; probe < m->cap; probe++) {
        str_u32_entry_t *e = &m->slots[idx];
        if (!e->used) {
            e->key = (char *)malloc(len + 1u);
            if (!e->key) return false;
            memcpy(e->key, k, len);
            e->key[len] = '\0';
            e->len  = (uint32_t)len;
            e->val  = val;
            e->used = true;
            return true;
        }
        if (e->len == len && memcmp(e->key, k, len) == 0) {
            e->val = val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool map_get(const str_u32_map_t *m, const char *k, size_t len, uint32_t *out_val) {
    if (!m || !m->slots || m->cap == 0u) return false;
    const size_t mask = m->cap - 1u;
    size_t idx = (size_t)fnv1a_bytes(k, len) & mask;
    for (size_t probe = 0u; probe < m->cap; probe++) {
        const str_u32_entry_t *e = &m->slots[idx];
        if (!e->used) return false;
        if (e->len == len && memcmp(e->key, k, len) == 0) {
            if (out_val) *out_val = e->val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static void encode_utf8_cp(uint32_t cp, char *dst, size_t *io_len) {
    if (cp < 0x80u) {
        dst[(*io_len)++] = (char)cp;
    } else if (cp < 0x800u) {
        dst[(*io_len)++] = (char)(0xC0u | (cp >> 6));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u) {
        dst[(*io_len)++] = (char)(0xE0u | (cp >> 12));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0x10FFFFu) {
        dst[(*io_len)++] = (char)(0xF0u | (cp >> 18));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[(*io_len)++] = (char)(0x80u | (cp & 0x3Fu));
    }
}

static int hex_dig(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Minimal JSON string parser reading into caller buffer */
static bool jtok_parse_str(const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
    const char *p = *pp;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    if (p >= end || *p != '"') return false;
    p++;
    size_t n = 0u;
    while (p < end) {
        char c = *p++;
        if (c == '"') {
            if (n < cap) out[n] = '\0';
            *pp = p;
            *out_len = n;
            return true;
        }
        if (c == '\\' && p < end) {
            char e = *p++;
            if (e == 'u' && end - p >= 4) {
                uint32_t cp = 0u;
                for (int i = 0; i < 4; i++) {
                    int h = hex_dig(p[i]);
                    if (h < 0) return false;
                    cp = (cp << 4) | (uint32_t)h;
                }
                p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    uint32_t lo = 0u;
                    bool ok = true;
                    for (int i = 0; i < 4; i++) {
                        int h = hex_dig(p[2 + i]);
                        if (h < 0) { ok = false; break; }
                        lo = (lo << 4) | (uint32_t)h;
                    }
                    if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                if (n + 4u < cap) encode_utf8_cp(cp, out, &n);
            } else {
                char dec = e;
                if (e == 'n') dec = '\n';
                else if (e == 'r') dec = '\r';
                else if (e == 't') dec = '\t';
                else if (e == 'b') dec = '\b';
                else if (e == 'f') dec = '\f';
                if (n + 1u < cap) out[n++] = dec;
            }
        } else {
            if (n + 1u < cap) out[n++] = c;
        }
    }
    return false;
}

static void gpt2_byte_to_utf8(uint8_t b, char out[4], size_t *out_len) {
    /* Standard GPT-2 ByteLevel BPE table */
    static uint32_t cp_tab[256];
    static bool ready = false;
    if (!ready) {
        bool direct[256];
        memset(direct, 0, sizeof(direct));
        for (int c = 33;  c <= 126; c++) direct[c] = true;
        for (int c = 161; c <= 172; c++) direct[c] = true;
        for (int c = 174; c <= 255; c++) direct[c] = true;
        uint32_t extra = 0u;
        for (int c = 0; c < 256; c++) {
            cp_tab[c] = direct[c] ? (uint32_t)c : (256u + extra++);
        }
        ready = true;
    }
    *out_len = 0u;
    encode_utf8_cp(cp_tab[b], out, out_len);
}

int q4_img_ming_bpe_encode(const char *tokenizer_json_path,
                           const char *prompt,
                           int32_t *out_ids,
                           uint32_t max_ids,
                           uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!prompt || !out_ids || max_ids == 0u || !out_count) return Q4_IMG_ERR_ARG;

    if (!tokenizer_json_path || !tokenizer_json_path[0]) {
        /* Deterministic ASCII byte fallback when tokenizer.json isn't supplied */
        size_t plen = strlen(prompt);
        uint32_t n = 0u;
        for (size_t i = 0u; i < plen && n < max_ids; i++) {
            out_ids[n++] = (int32_t)(uint8_t)prompt[i];
        }
        if (n == 0u) out_ids[n++] = 32;
        *out_count = n;
        return Q4_IMG_OK;
    }

    FILE *fp = fopen(tokenizer_json_path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0L || fsz > 64L * 1024L * 1024L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    char *jbuf = (char *)malloc((size_t)fsz + 1u);
    if (!jbuf) { fclose(fp); return Q4_IMG_ERR_OOM; }
    if (fread(jbuf, 1u, (size_t)fsz, fp) != (size_t)fsz) { free(jbuf); fclose(fp); return Q4_IMG_ERR_IO; }
    fclose(fp);
    jbuf[fsz] = '\0';
    const char *jend = jbuf + (size_t)fsz;

    str_u32_map_t vocab = {0}, merges = {0};
    if (!map_init(&vocab, 524288u) || !map_init(&merges, 524288u)) {
        map_free(&vocab); map_free(&merges); free(jbuf);
        return Q4_IMG_ERR_OOM;
    }

    /* Parse top-level "added_tokens": [ {"id": N, "content": "..."}, ... ] */
    typedef struct added_tok {
        char     content[64];
        size_t   len;
        int32_t  id;
    } added_tok_t;
    added_tok_t *added = (added_tok_t *)calloc(512u, sizeof(added_tok_t));
    uint32_t n_added = 0u;
    const char *at = strstr(jbuf, "\"added_tokens\"");
    if (added && at) {
        const char *p = strchr(at + 14, '[');
        if (p) {
            p++;
            while (p < jend && n_added < 512u) {
                while (p < jend && *p != '{' && *p != ']') p++;
                if (p >= jend || *p == ']') break;
                const char *obj_end = strchr(p, '}');
                if (!obj_end) break;
                int32_t tid = -1;
                char cbuf[64];
                size_t clen = 0u;
                const char *idp = strstr(p, "\"id\"");
                if (idp && idp < obj_end) {
                    const char *cp = strchr(idp + 4, ':');
                    if (cp && cp < obj_end) tid = (int32_t)strtol(cp + 1, NULL, 10);
                }
                const char *ctp = strstr(p, "\"content\"");
                if (ctp && ctp < obj_end) {
                    const char *cp = strchr(ctp + 9, ':');
                    if (cp && cp < obj_end) {
                        cp++;
                        while (cp < obj_end && (*cp == ' ' || *cp == '\t' || *cp == '\r' || *cp == '\n')) cp++;
                        (void)jtok_parse_str(&cp, obj_end, cbuf, sizeof(cbuf), &clen);
                    }
                }
                if (tid >= 0 && clen > 0u && clen < sizeof(added[0].content)) {
                    memcpy(added[n_added].content, cbuf, clen + 1u);
                    added[n_added].len = clen;
                    added[n_added].id  = tid;
                    n_added++;
                }
                p = obj_end + 1;
            }
        }
    }

    /* Locate "vocab": { ... } inside "model" */
    const char *mv = strstr(jbuf, "\"vocab\"");
    if (mv) {
        const char *p = strchr(mv + 7, '{');
        if (p) {
            p++;
            char kbuf[512];
            while (p < jend) {
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                if (p >= jend || *p == '}') break;
                size_t klen = 0u;
                if (!jtok_parse_str(&p, jend, kbuf, sizeof(kbuf), &klen)) break;
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':')) p++;
                char *ep = NULL;
                unsigned long id = strtoul(p, &ep, 10);
                if (!ep || ep == p) break;
                p = ep;
                (void)map_put(&vocab, kbuf, klen, (uint32_t)id);
            }
        }
    }

    /* Locate "merges": [ ... ] supporting BOTH ["a", "b"] pairs and "a b" strings */
    const char *mm = strstr(mv ? mv : jbuf, "\"merges\"");
    if (mm) {
        const char *p = strchr(mm + 8, '[');
        if (p) {
            p++;
            uint32_t rank = 0u;
            char a_buf[256], b_buf[256], pair_buf[520];
            while (p < jend) {
                while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                if (p >= jend || *p == ']') break;
                if (*p == '[') {
                    p++;
                    size_t al = 0u, bl = 0u;
                    if (!jtok_parse_str(&p, jend, a_buf, sizeof(a_buf), &al)) break;
                    while (p < jend && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',')) p++;
                    if (!jtok_parse_str(&p, jend, b_buf, sizeof(b_buf), &bl)) break;
                    while (p < jend && *p != ']') p++;
                    if (p < jend) p++;
                    if (al + bl + 1u < sizeof(pair_buf)) {
                        memcpy(pair_buf, a_buf, al);
                        pair_buf[al] = '\x01';
                        memcpy(pair_buf + al + 1u, b_buf, bl);
                        (void)map_put(&merges, pair_buf, al + bl + 1u, rank++);
                    }
                } else if (*p == '"') {
                    size_t sl = 0u;
                    if (!jtok_parse_str(&p, jend, pair_buf, sizeof(pair_buf), &sl)) break;
                    char *sp = (char *)memchr(pair_buf, ' ', sl);
                    if (sp) {
                        *sp = '\x01';
                        (void)map_put(&merges, pair_buf, sl, rank++);
                    }
                } else {
                    break;
                }
            }
        }
    }
    free(jbuf);

    /* Byte-level pre-split + exact special-token match + greedy lowest-rank BPE merge */
    const size_t plen = strlen(prompt);
    uint32_t out_n = 0u;
    size_t pos = 0u;
    while (pos < plen && out_n < max_ids) {
        /* 0. Check added special tokens (longest match first, e.g. <role>, <|role_end|>) */
        int32_t matched_special_id = -1;
        size_t  matched_special_len = 0u;
        if (added && (prompt[pos] == '<' || prompt[pos] == '[')) {
            for (uint32_t a = 0u; a < n_added; a++) {
                const size_t al = added[a].len;
                if (al > matched_special_len && pos + al <= plen &&
                    memcmp(prompt + pos, added[a].content, al) == 0) {
                    matched_special_len = al;
                    matched_special_id  = added[a].id;
                }
            }
        }
        if (matched_special_len > 0u) {
            out_ids[out_n++] = matched_special_id;
            pos += matched_special_len;
            continue;
        }

        /* 1. Regex-compatible pre-split:
         *    '(?i:[sdmt]|ll|ve|re) | optional space + letters | single digit | symbol */
        size_t seg_start = pos;
        if (prompt[pos] == '\'' && pos + 1u < plen) {
            char c1 = (char)tolower((unsigned char)prompt[pos + 1u]);
            char c2 = (pos + 2u < plen) ? (char)tolower((unsigned char)prompt[pos + 2u]) : '\0';
            if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) {
                pos += 3u;
            } else if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') {
                pos += 2u;
            } else {
                pos++;
            }
        } else if (isdigit((unsigned char)prompt[pos])) {
            /* Single ASCII digit (\p{N}) matching Bailing/Qwen2 tokenizer pre-split */
            pos++;
        } else {
            if (prompt[pos] == ' ' && pos + 1u < plen &&
                ((unsigned char)prompt[pos + 1u] >= 0x80u || isalpha((unsigned char)prompt[pos + 1u]))) {
                pos++;
            }
            if (pos < plen && ((unsigned char)prompt[pos] >= 0x80u || isalpha((unsigned char)prompt[pos]))) {
                while (pos < plen && ((unsigned char)prompt[pos] >= 0x80u || isalpha((unsigned char)prompt[pos]))) {
                    pos++;
                }
            } else if (pos == seg_start) {
                pos++;
            }
        }

        const size_t seg_len = pos - seg_start;
        /* Convert bytes -> initial GPT-2 ByteLevel symbols */
        char *syms[512];
        size_t slens[512];
        size_t n_sym = 0u;
        for (size_t i = 0u; i < seg_len && n_sym < 512u; i++) {
            char u[4];
            size_t ul = 0u;
            gpt2_byte_to_utf8((uint8_t)prompt[seg_start + i], u, &ul);
            syms[n_sym] = (char *)malloc(ul + 1u);
            if (!syms[n_sym]) break;
            memcpy(syms[n_sym], u, ul);
            syms[n_sym][ul] = '\0';
            slens[n_sym] = ul;
            n_sym++;
        }

        /* Iteratively merge lowest-rank adjacent pair */
        char pair_buf[520];
        while (n_sym >= 2u) {
            uint32_t best_rank = UINT32_MAX;
            size_t   best_i    = SIZE_MAX;
            for (size_t i = 0u; i + 1u < n_sym; i++) {
                if (slens[i] + slens[i + 1u] + 1u >= sizeof(pair_buf)) continue;
                memcpy(pair_buf, syms[i], slens[i]);
                pair_buf[slens[i]] = '\x01';
                memcpy(pair_buf + slens[i] + 1u, syms[i + 1u], slens[i + 1u]);
                uint32_t r = 0u;
                if (map_get(&merges, pair_buf, slens[i] + slens[i + 1u] + 1u, &r) && r < best_rank) {
                    best_rank = r;
                    best_i    = i;
                }
            }
            if (best_i == SIZE_MAX) break;
            size_t nl = slens[best_i] + slens[best_i + 1u];
            char *merged = (char *)malloc(nl + 1u);
            if (!merged) break;
            memcpy(merged, syms[best_i], slens[best_i]);
            memcpy(merged + slens[best_i], syms[best_i + 1u], slens[best_i + 1u]);
            merged[nl] = '\0';
            free(syms[best_i]);
            free(syms[best_i + 1u]);
            syms[best_i]  = merged;
            slens[best_i] = nl;
            for (size_t j = best_i + 1u; j + 1u < n_sym; j++) {
                syms[j]  = syms[j + 1u];
                slens[j] = slens[j + 1u];
            }
            n_sym--;
        }

        for (size_t i = 0u; i < n_sym; i++) {
            if (out_n < max_ids) {
                uint32_t tid = 0u;
                if (map_get(&vocab, syms[i], slens[i], &tid)) {
                    out_ids[out_n++] = (int32_t)tid;
                }
            }
            free(syms[i]);
        }
    }

    free(added);
    map_free(&vocab);
    map_free(&merges);
    if (out_n == 0u) out_ids[out_n++] = 156895; /* EOS fallback */
    *out_count = out_n;
    return Q4_IMG_OK;
}

/* =========================================================================
 * 3. Ming BailingMoeV2 TE + 28L Bidirectional Connector Index Binding
 * ========================================================================= */

typedef struct ming_mllm_layer_idx {
    uint32_t in_norm;
    uint32_t qkv;
    uint32_t o_proj;
    uint32_t q_norm;
    uint32_t k_norm;
    uint32_t post_norm;
    bool     is_moe;
    /* Dense L0 */
    uint32_t gate_proj;
    uint32_t up_proj;
    uint32_t down_proj;
    /* Sparse MoE L1..19 */
    uint32_t router_bias;     /* role=73 [+2] mlp.gate.expert_bias */
    uint32_t router_w;        /* role=73 [+3] mlp.gate.weight */
    uint32_t exp_base;        /* role=74 [+0..767] lex-sorted [down, gate, up] */
    uint32_t shared_down;     /* role=75 [+0] */
    uint32_t shared_gate;     /* role=75 [+1] */
    uint32_t shared_up;       /* role=75 [+2] */
} ming_mllm_layer_idx_t;

typedef struct ming_conn_layer_idx {
    uint32_t in_norm;
    uint32_t mlp_down;
    uint32_t mlp_gate;
    uint32_t mlp_up;
    uint32_t post_norm;
    uint32_t k_bias;
    uint32_t k_w;
    uint32_t o_w;
    uint32_t q_bias;
    uint32_t q_w;
    uint32_t v_bias;
    uint32_t v_w;
} ming_conn_layer_idx_t;

typedef struct ming_te_plan {
    uint32_t word_emb_idx;
    uint32_t mllm_norm_idx;
    uint32_t conn_norm_idx;
    uint32_t dvlm_norm_idx;
    uint32_t dvlm_bias_idx;
    uint32_t dvlm_w_idx;
    uint32_t proj_in_b_idx;
    uint32_t proj_in_w_idx;
    uint32_t proj_out_b_idx;
    uint32_t proj_out_w_idx;
    uint32_t query_toks_idx;
    ming_mllm_layer_idx_t mllm[MING_TE_N_LAYERS];
    ming_conn_layer_idx_t conn[MING_CONN_LAYERS];
    uint16_t lex_rank[256];
} ming_te_plan_t;

static int load_bf16_vec(const q4_img_file_t *f, uint32_t idx, uint32_t n_el, float **out) {
    *out = NULL;
    if (idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    const q4_img_tensor_desc_t *td = &f->tensors[idx];
    if (td->qtype != (uint16_t)Q4_QT_BF16 || td->byte_size != (uint64_t)n_el * sizeof(uint16_t)) {
        return Q4_IMG_ERR_FORMAT;
    }
    uint16_t *tmp = (uint16_t *)malloc((size_t)n_el * sizeof(uint16_t));
    float    *dst = (float *)malloc((size_t)n_el * sizeof(float));
    if (!tmp || !dst) { free(tmp); free(dst); return Q4_IMG_ERR_OOM; }
    int rc = q4_img_file_read_exact(f, td->file_offset, tmp, (size_t)n_el * sizeof(uint16_t));
    if (rc != Q4_IMG_OK) { free(tmp); free(dst); return rc; }
    for (uint32_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(tmp[i]);
    free(tmp);
    *out = dst;
    return Q4_IMG_OK;
}

static int te_linear_stream(q4_img_stream_t *st, q4_img_fastrpc_t *rpc,
                            const q4_img_file_t *f, uint32_t w_idx,
                            const float *bias_f32, const float *X, float *Y,
                            uint32_t M, uint32_t y_stride, bool accum,
                            uint64_t *io_pcycles) {
    const q4_img_tensor_desc_t *td = &f->tensors[w_idx];
    int rc = q4_img_stream_prefetch(st, f, td->file_offset, (size_t)td->byte_size, 0);
    if (rc != Q4_IMG_OK) return rc;
    q4_img_stream_buf_t sb;
    rc = q4_img_stream_wait(st, 0, &sb);
    if (rc == Q4_IMG_OK) {
        rc = q4_img_linear_q(rpc, td, sb.host_ptr, sb.dsp_va, sb.is_va40,
                             bias_f32, X, Y, M, y_stride, accum, io_pcycles);
    }
    return rc;
}

bool q4_img_ming_te_file_valid(const q4_img_file_t *f) {
    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_MING_BAILING_TE) return false;
    return (f->tensor_count >= 15238u &&
            f->tensors[0].role_id == (uint32_t)Q4_IMG_ROLE_TE_EMBED_TOKENS &&
            f->tensors[0].dims[0] == MING_TE_VOCAB &&
            f->tensors[0].dims[1] == MING_TE_DIM);
}

static int build_ming_te_plan(const q4_img_file_t *f, ming_te_plan_t *p) {
    memset(p, 0, sizeof(*p));
    if (!q4_img_ming_te_file_valid(f)) return Q4_IMG_ERR_FORMAT;
    q4_img_ming_build_expert_lex_rank(p->lex_rank);

    /* Validate global blk=-1 [0..15] */
    p->word_emb_idx   = 0u;
    p->mllm_norm_idx  = 1u;
    p->conn_norm_idx  = 3u;
    p->dvlm_norm_idx  = 8u;
    p->dvlm_bias_idx  = 9u;
    p->dvlm_w_idx     = 10u;
    p->proj_in_b_idx  = 11u;
    p->proj_in_w_idx  = 12u;
    p->proj_out_b_idx = 13u;
    p->proj_out_w_idx = 14u;
    p->query_toks_idx = 15u;

    if (f->tensors[p->mllm_norm_idx].dims[0]  != MING_TE_DIM ||
        f->tensors[p->conn_norm_idx].dims[0]  != MING_CONN_DIM ||
        f->tensors[p->dvlm_norm_idx].dims[0]  != 3u * MING_TE_DIM ||
        f->tensors[p->dvlm_w_idx].dims[0]     != MING_DIRECT_OUT_DIM ||
        f->tensors[p->dvlm_w_idx].dims[1]     != 3u * MING_TE_DIM ||
        f->tensors[p->proj_in_w_idx].dims[0]  != MING_CONN_DIM ||
        f->tensors[p->proj_in_w_idx].dims[1]  != MING_TE_DIM ||
        f->tensors[p->proj_out_w_idx].dims[0] != MING_CONN_OUT_DIM ||
        f->tensors[p->proj_out_w_idx].dims[1] != MING_CONN_DIM ||
        f->tensors[p->query_toks_idx].dims[0] != MING_TE_N_QUERIES ||
        f->tensors[p->query_toks_idx].dims[1] != MING_TE_DIM) {
        return Q4_IMG_ERR_FORMAT;
    }

    uint32_t conn_cnt[MING_CONN_LAYERS];
    uint32_t conn_idx[MING_CONN_LAYERS][16];
    memset(conn_cnt, 0, sizeof(conn_cnt));

    uint32_t r73_cnt[MING_TE_N_LAYERS];
    uint32_t r74_cnt[MING_TE_N_LAYERS];
    uint32_t r75_cnt[MING_TE_N_LAYERS];
    memset(r73_cnt, 0, sizeof(r73_cnt));
    memset(r74_cnt, 0, sizeof(r74_cnt));
    memset(r75_cnt, 0, sizeof(r75_cnt));

    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id < 0) continue;
        const uint32_t b = (uint32_t)td->block_id;
        if (td->role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR) {
            if (b < MING_CONN_LAYERS && conn_cnt[b] < 16u) {
                conn_idx[b][conn_cnt[b]++] = i;
            }
            continue;
        }
        if (b >= MING_TE_N_LAYERS) continue;
        ming_mllm_layer_idx_t *ml = &p->mllm[b];
        switch (td->role_id) {
            case Q4_IMG_ROLE_TE_INPUT_NORM:  ml->in_norm   = i; break;
            case Q4_IMG_ROLE_TE_Q_PROJ:      ml->qkv       = i; break;
            case Q4_IMG_ROLE_TE_O_PROJ:      ml->o_proj    = i; break;
            case Q4_IMG_ROLE_TE_Q_NORM:      ml->q_norm    = i; break;
            case Q4_IMG_ROLE_TE_K_NORM:      ml->k_norm    = i; break;
            case Q4_IMG_ROLE_TE_POST_NORM:   ml->post_norm = i; break;
            case Q4_IMG_ROLE_TE_GATE_PROJ:   ml->gate_proj = i; break;
            case Q4_IMG_ROLE_TE_UP_PROJ:     ml->up_proj   = i; break;
            case Q4_IMG_ROLE_TE_DOWN_PROJ:   ml->down_proj = i; break;
            case Q4_IMG_ROLE_TE_MOE_ROUTER:
                if (r73_cnt[b] == 2u) ml->router_bias = i;
                if (r73_cnt[b] == 3u) ml->router_w    = i;
                r73_cnt[b]++;
                ml->is_moe = true;
                break;
            case Q4_IMG_ROLE_TE_MOE_EXPERTS:
                if (r74_cnt[b] == 0u) ml->exp_base = i;
                r74_cnt[b]++;
                break;
            case Q4_IMG_ROLE_TE_MOE_SHARED:
                if (r75_cnt[b] == 0u) ml->shared_down = i;
                if (r75_cnt[b] == 1u) ml->shared_gate = i;
                if (r75_cnt[b] == 2u) ml->shared_up   = i;
                r75_cnt[b]++;
                break;
            default:
                break;
        }
    }

    for (uint32_t l = 0u; l < MING_TE_N_LAYERS; l++) {
        const ming_mllm_layer_idx_t *ml = &p->mllm[l];
        if (f->tensors[ml->qkv].dims[0] != 3072u || f->tensors[ml->qkv].dims[1] != MING_TE_DIM ||
            f->tensors[ml->o_proj].dims[0] != MING_TE_DIM) {
            return Q4_IMG_ERR_FORMAT;
        }
        if (l == 0u) {
            if (ml->is_moe || f->tensors[ml->gate_proj].dims[0] != MING_TE_DENSE_MLP) {
                return Q4_IMG_ERR_FORMAT;
            }
        } else {
            if (!ml->is_moe || r73_cnt[l] != 6u || r74_cnt[l] != 768u || r75_cnt[l] != 3u) {
                return Q4_IMG_ERR_FORMAT;
            }
        }
    }
    for (uint32_t l = 0u; l < MING_CONN_LAYERS; l++) {
        if (conn_cnt[l] != 12u) return Q4_IMG_ERR_FORMAT;
        ming_conn_layer_idx_t *cl = &p->conn[l];
        cl->in_norm   = conn_idx[l][0];
        cl->mlp_down  = conn_idx[l][1];
        cl->mlp_gate  = conn_idx[l][2];
        cl->mlp_up    = conn_idx[l][3];
        cl->post_norm = conn_idx[l][4];
        cl->k_bias    = conn_idx[l][5];
        cl->k_w       = conn_idx[l][6];
        cl->o_w       = conn_idx[l][7];
        cl->q_bias    = conn_idx[l][8];
        cl->q_w       = conn_idx[l][9];
        cl->v_bias    = conn_idx[l][10];
        cl->v_w       = conn_idx[l][11];
        if (f->tensors[cl->mlp_down].dims[0] != MING_CONN_DIM ||
            f->tensors[cl->mlp_down].dims[1] != MING_CONN_MLP ||
            f->tensors[cl->q_w].dims[0]      != MING_CONN_DIM ||
            f->tensors[cl->k_w].dims[0]      != 256u) {
            return Q4_IMG_ERR_FORMAT;
        }
    }
    return Q4_IMG_OK;
}

/* BailingMoeV2 strict FP32 group-topk router (n_group=8, topk_group=4, top_k=8, scale=2.5) */
static void bailing_route_token(const float *x,          /* [2048] */
                                const float *gate_w,     /* [256, 2048] */
                                const float *gate_bias,  /* [256] */
                                uint16_t out_idx[8],
                                float    out_w[8]) {
    float sig[256], sr[256];
    for (uint32_t e = 0u; e < 256u; e++) {
        const float *we = gate_w + (size_t)e * MING_TE_DIM;
        float dot = 0.0f;
        for (uint32_t k = 0u; k < MING_TE_DIM; k++) dot += x[k] * we[k];
        float s = 1.0f / (1.0f + expf(-dot));
        sig[e] = s;
        sr[e]  = s + gate_bias[e];
    }

    /* Group score = sum of top-2 sr in each group of 32 */
    float gscore[MING_TE_N_GROUP];
    for (uint32_t g = 0u; g < MING_TE_N_GROUP; g++) {
        float m1 = -1e30f, m2 = -1e30f;
        for (uint32_t j = 0u; j < 32u; j++) {
            float v = sr[g * 32u + j];
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) { m2 = v; }
        }
        gscore[g] = m1 + m2;
    }

    /* Keep top-4 groups */
    bool gkeep[MING_TE_N_GROUP];
    memset(gkeep, 0, sizeof(gkeep));
    for (uint32_t k = 0u; k < MING_TE_TOPK_GROUP; k++) {
        uint32_t best_g = 0u;
        float best_v = -1e30f;
        for (uint32_t g = 0u; g < MING_TE_N_GROUP; g++) {
            if (!gkeep[g] && gscore[g] > best_v) { best_v = gscore[g]; best_g = g; }
        }
        gkeep[best_g] = true;
    }

    /* Select top-8 experts from kept groups by sr */
    bool picked[256];
    memset(picked, 0, sizeof(picked));
    double wsum = 0.0;
    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
        uint32_t best_e = 0u;
        float best_v = -1e30f;
        for (uint32_t g = 0u; g < MING_TE_N_GROUP; g++) {
            if (!gkeep[g]) continue;
            for (uint32_t j = 0u; j < 32u; j++) {
                uint32_t e = g * 32u + j;
                if (!picked[e] && sr[e] > best_v) { best_v = sr[e]; best_e = e; }
            }
        }
        picked[best_e] = true;
        out_idx[k] = (uint16_t)best_e;
        wsum += (double)sig[best_e];
    }
    const double inv = (double)MING_TE_ROUTE_SCALE / (wsum + 1e-20);
    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
        out_w[k] = (float)((double)sig[out_idx[k]] * inv);
    }
}

/* =========================================================================
 * 4. Full Stage 1 Forward: BailingMoeV2 20L -> Dual Streams + 28L Connector
 * ========================================================================= */

int q4_img_ming_te_encode(const q4_img_file_t *te_file,
                          q4_img_fastrpc_t *rpc,
                          const int32_t *prompt_ids,
                          uint32_t n_prompt,
                          float **out_scale_embeds,  /* [256, 2560] */
                          float **out_cap_feats_2,   /* [n_prompt, 3840] */
                          uint64_t *io_pcycles) {
    if (out_scale_embeds) *out_scale_embeds = NULL;
    if (out_cap_feats_2)  *out_cap_feats_2  = NULL;
    if (!te_file || !prompt_ids || n_prompt == 0u || !out_scale_embeds || !out_cap_feats_2) {
        return Q4_IMG_ERR_ARG;
    }

    ming_te_plan_t plan;
    int rc = build_ming_te_plan(te_file, &plan);
    if (rc != Q4_IMG_OK) return rc;

    q4_img_stream_t *st = q4_img_stream_create(rpc, MING_TE_SLOT_BYTES, Q4_IMG_STREAM_CHUNK_BYTES);
    if (!st) return Q4_IMG_ERR_OOM;

    const uint32_t T_tot = n_prompt + MING_TE_N_QUERIES;
    float *X     = (float *)malloc((size_t)T_tot * MING_TE_DIM * sizeof(float));
    float *tap5  = (float *)malloc((size_t)n_prompt * MING_TE_DIM * sizeof(float));
    float *tap12 = (float *)malloc((size_t)n_prompt * MING_TE_DIM * sizeof(float));
    if (!X || !tap5 || !tap12) {
        free(X); free(tap5); free(tap12); q4_img_stream_destroy(st);
        return Q4_IMG_ERR_OOM;
    }

    /* 1. 0-RAM O_DIRECT row lookups from word_embeddings [157184, 2048] (BF16) */
    const uint64_t emb_off = te_file->tensors[plan.word_emb_idx].file_offset;
    uint16_t row_bf16[MING_TE_DIM];
    for (uint32_t t = 0u; t < n_prompt; t++) {
        uint32_t tid = (prompt_ids[t] >= 0 && (uint32_t)prompt_ids[t] < MING_TE_VOCAB)
                     ? (uint32_t)prompt_ids[t] : 156892u;
        rc = q4_img_file_read_exact(te_file, emb_off + (uint64_t)tid * MING_TE_DIM * sizeof(uint16_t),
                                    row_bf16, MING_TE_DIM * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) goto fail;
        float *dst = X + (size_t)t * MING_TE_DIM;
        for (uint32_t k = 0u; k < MING_TE_DIM; k++) dst[k] = q4_img_bf16_to_f32(row_bf16[k]);
    }

    /* 2. Append 256 learnable query embeddings (query_tokens_dict.16x16 [256, 2048]) */
    {
        float *qtok = NULL;
        rc = load_bf16_vec(te_file, plan.query_toks_idx, MING_TE_N_QUERIES * MING_TE_DIM, &qtok);
        if (rc != Q4_IMG_OK) goto fail;
        memcpy(X + (size_t)n_prompt * MING_TE_DIM, qtok,
               (size_t)MING_TE_N_QUERIES * MING_TE_DIM * sizeof(float));
        free(qtok);
    }

    /* 3. 20-layer BailingMoeV2 Causal Transformer */
    {
        const uint32_t H = MING_TE_DIM;
        float *h_buf  = (float *)malloc((size_t)T_tot * H * sizeof(float));
        float *qkv    = (float *)malloc((size_t)T_tot * 3072u * sizeof(float));
        float *Q      = (float *)malloc((size_t)T_tot * 2048u * sizeof(float));
        float *K      = (float *)malloc((size_t)T_tot * 512u  * sizeof(float));
        float *V      = (float *)malloc((size_t)T_tot * 512u  * sizeof(float));
        float *attnO  = (float *)malloc((size_t)T_tot * H * sizeof(float));
        float *mlp_y  = (float *)malloc((size_t)T_tot * H * sizeof(float));
        if (!h_buf || !qkv || !Q || !K || !V || !attnO || !mlp_y) {
            free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); free(mlp_y);
            rc = Q4_IMG_ERR_OOM;
            goto fail;
        }

        for (uint32_t l = 0u; l < MING_TE_N_LAYERS && rc == Q4_IMG_OK; l++) {
            const ming_mllm_layer_idx_t *ml = &plan.mllm[l];
            float *in_n = NULL, *qn = NULL, *kn = NULL, *pn = NULL;
            if ((rc = load_bf16_vec(te_file, ml->in_norm,   H,               &in_n)) != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, ml->q_norm,    MING_TE_HEAD_DIM, &qn))  != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, ml->k_norm,    MING_TE_HEAD_DIM, &kn))  != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, ml->post_norm, H,               &pn))   != Q4_IMG_OK) {
                free(in_n); free(qn); free(kn); free(pn);
                break;
            }

            /* Attention */
            q4_img_rmsnorm_rows(X, in_n, h_buf, T_tot, H, MING_TE_NORM_EPS);
            free(in_n);
            rc = te_linear_stream(st, rpc, te_file, ml->qkv, NULL, h_buf, qkv, T_tot, 3072u, false, io_pcycles);
            if (rc == Q4_IMG_OK) {
                for (uint32_t t = 0u; t < T_tot; t++) {
                    const float *src = qkv + (size_t)t * 3072u;
                    memcpy(Q + (size_t)t * 2048u, src + 0u,    2048u * sizeof(float));
                    memcpy(K + (size_t)t * 512u,  src + 2048u, 512u  * sizeof(float));
                    memcpy(V + (size_t)t * 512u,  src + 2560u, 512u  * sizeof(float));
                }
                q4_img_rmsnorm_rows(Q, qn, Q, T_tot * MING_TE_HEADS,    MING_TE_HEAD_DIM, MING_TE_NORM_EPS);
                q4_img_rmsnorm_rows(K, kn, K, T_tot * MING_TE_KV_HEADS, MING_TE_HEAD_DIM, MING_TE_NORM_EPS);
                q4_img_apply_rope_neox_partial(Q, T_tot, MING_TE_HEADS,    MING_TE_HEAD_DIM, MING_TE_ROT_DIM, MING_TE_ROPE_THETA);
                q4_img_apply_rope_neox_partial(K, T_tot, MING_TE_KV_HEADS, MING_TE_HEAD_DIM, MING_TE_ROT_DIM, MING_TE_ROPE_THETA);

                rc = q4_img_gqa_attention(rpc, Q, K, V, attnO, NULL,
                                          T_tot, T_tot, MING_TE_HEADS, MING_TE_KV_HEADS,
                                          MING_TE_HEAD_DIM, true, false, io_pcycles);
            }
            free(qn); free(kn);
            if (rc == Q4_IMG_OK) {
                rc = te_linear_stream(st, rpc, te_file, ml->o_proj, NULL, attnO, X, T_tot, H, true, io_pcycles);
            }
            if (rc != Q4_IMG_OK) { free(pn); break; }

            /* MLP (L0 dense, L1..19 sparse MoE + shared expert) */
            q4_img_rmsnorm_rows(X, pn, h_buf, T_tot, H, MING_TE_NORM_EPS);
            free(pn);

            if (!ml->is_moe) {
                float *g = (float *)malloc((size_t)T_tot * MING_TE_DENSE_MLP * sizeof(float));
                float *u = (float *)malloc((size_t)T_tot * MING_TE_DENSE_MLP * sizeof(float));
                if (!g || !u) { free(g); free(u); rc = Q4_IMG_ERR_OOM; break; }
                rc = te_linear_stream(st, rpc, te_file, ml->gate_proj, NULL, h_buf, g, T_tot, MING_TE_DENSE_MLP, false, io_pcycles);
                if (rc == Q4_IMG_OK) {
                    rc = te_linear_stream(st, rpc, te_file, ml->up_proj, NULL, h_buf, u, T_tot, MING_TE_DENSE_MLP, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)T_tot * MING_TE_DENSE_MLP;
                    q4_img_silu_inplace(g, nel);
                    for (size_t i = 0u; i < nel; i++) g[i] *= u[i];
                    rc = te_linear_stream(st, rpc, te_file, ml->down_proj, NULL, g, X, T_tot, H, true, io_pcycles);
                }
                free(g); free(u);
            } else {
                /* Shared expert (Q8_G64, inter=512) -> initializes mlp_y */
                float *sg = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                float *su = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                float *rb = NULL, *rw = NULL;
                if (!sg || !su) { free(sg); free(su); rc = Q4_IMG_ERR_OOM; break; }
                rc = te_linear_stream(st, rpc, te_file, ml->shared_gate, NULL, h_buf, sg, T_tot, MING_TE_MOE_INTER, false, io_pcycles);
                if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, ml->shared_up, NULL, h_buf, su, T_tot, MING_TE_MOE_INTER, false, io_pcycles);
                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)T_tot * MING_TE_MOE_INTER;
                    q4_img_silu_inplace(sg, nel);
                    for (size_t i = 0u; i < nel; i++) sg[i] *= su[i];
                    rc = te_linear_stream(st, rpc, te_file, ml->shared_down, NULL, sg, mlp_y, T_tot, H, false, io_pcycles);
                }
                free(sg); free(su);
                if (rc != Q4_IMG_OK) break;

                /* Route all T_tot tokens through mlp.gate (router_bias + router_w) */
                if ((rc = load_bf16_vec(te_file, ml->router_bias, MING_TE_NUM_EXPERTS, &rb)) != Q4_IMG_OK ||
                    (rc = load_bf16_vec(te_file, ml->router_w,    MING_TE_NUM_EXPERTS * H, &rw)) != Q4_IMG_OK) {
                    free(rb); free(rw);
                    break;
                }
                uint16_t *tok_eidx = (uint16_t *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(uint16_t));
                float    *tok_ew   = (float *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(float));
                uint32_t  exp_cnt[MING_TE_NUM_EXPERTS];
                memset(exp_cnt, 0, sizeof(exp_cnt));
                if (!tok_eidx || !tok_ew) { free(rb); free(rw); free(tok_eidx); free(tok_ew); rc = Q4_IMG_ERR_OOM; break; }

                for (uint32_t t = 0u; t < T_tot; t++) {
                    bailing_route_token(h_buf + (size_t)t * H, rw, rb,
                                        tok_eidx + (size_t)t * MING_TE_TOP_K,
                                        tok_ew   + (size_t)t * MING_TE_TOP_K);
                    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                        exp_cnt[tok_eidx[(size_t)t * MING_TE_TOP_K + k]]++;
                    }
                }
                free(rb); free(rw);

                /* Stream ONLY unique active experts (via lex_rank[e]) and accumulate weighted outputs */
                uint32_t *batch_toks = (uint32_t *)malloc((size_t)T_tot * sizeof(uint32_t));
                float    *batch_w    = (float *)malloc((size_t)T_tot * sizeof(float));
                float    *batch_x    = (float *)malloc((size_t)T_tot * H * sizeof(float));
                float    *eg         = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                float    *eu         = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                float    *ey         = (float *)malloc((size_t)T_tot * H * sizeof(float));
                if (!batch_toks || !batch_w || !batch_x || !eg || !eu || !ey) {
                    free(batch_toks); free(batch_w); free(batch_x); free(eg); free(eu); free(ey);
                    free(tok_eidx); free(tok_ew);
                    rc = Q4_IMG_ERR_OOM;
                    break;
                }

                for (uint32_t e = 0u; e < MING_TE_NUM_EXPERTS && rc == Q4_IMG_OK; e++) {
                    if (exp_cnt[e] == 0u) continue;
                    uint32_t nb = 0u;
                    for (uint32_t t = 0u; t < T_tot; t++) {
                        for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                            if (tok_eidx[(size_t)t * MING_TE_TOP_K + k] == e) {
                                batch_toks[nb] = t;
                                batch_w[nb]    = tok_ew[(size_t)t * MING_TE_TOP_K + k];
                                memcpy(batch_x + (size_t)nb * H, h_buf + (size_t)t * H, (size_t)H * sizeof(float));
                                nb++;
                            }
                        }
                    }
                    const uint32_t base_e = ml->exp_base + 3u * (uint32_t)plan.lex_rank[e];
                    const uint32_t idx_dn = base_e + 0u;
                    const uint32_t idx_gt = base_e + 1u;
                    const uint32_t idx_up = base_e + 2u;
                    rc = te_linear_stream(st, rpc, te_file, idx_gt, NULL, batch_x, eg, nb, MING_TE_MOE_INTER, false, io_pcycles);
                    if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, idx_up, NULL, batch_x, eu, nb, MING_TE_MOE_INTER, false, io_pcycles);
                    if (rc == Q4_IMG_OK) {
                        const size_t nel = (size_t)nb * MING_TE_MOE_INTER;
                        q4_img_silu_inplace(eg, nel);
                        for (size_t i = 0u; i < nel; i++) eg[i] *= eu[i];
                        rc = te_linear_stream(st, rpc, te_file, idx_dn, NULL, eg, ey, nb, H, false, io_pcycles);
                    }
                    if (rc == Q4_IMG_OK) {
                        for (uint32_t bi = 0u; bi < nb; bi++) {
                            const float w = batch_w[bi];
                            float *dst = mlp_y + (size_t)batch_toks[bi] * H;
                            const float *src = ey + (size_t)bi * H;
                            for (uint32_t d = 0u; d < H; d++) dst[d] += w * src[d];
                        }
                    }
                }
                free(batch_toks); free(batch_w); free(batch_x); free(eg); free(eu); free(ey);
                free(tok_eidx); free(tok_ew);

                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)T_tot * H;
                    for (size_t i = 0u; i < nel; i++) X[i] += mlp_y[i];
                }
            }

            /* Save hidden_states[5] (after L=4) and hidden_states[12] (after L=11) */
            if (rc == Q4_IMG_OK) {
                if (l == 4u)  memcpy(tap5,  X, (size_t)n_prompt * H * sizeof(float));
                if (l == 11u) memcpy(tap12, X, (size_t)n_prompt * H * sizeof(float));
            }
        }
        free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); free(mlp_y);
        if (rc != Q4_IMG_OK) goto fail;
    }

    /* Final MLLM RMSNorm -> tap20 = X */
    {
        float *fn = NULL;
        rc = load_bf16_vec(te_file, plan.mllm_norm_idx, MING_TE_DIM, &fn);
        if (rc != Q4_IMG_OK) goto fail;
        q4_img_rmsnorm_rows(X, fn, X, T_tot, MING_TE_DIM, MING_TE_NORM_EPS);
        free(fn);
    }

    /* 4. Dual Stream A: cap_feats_2 [n_prompt, 3840] = proj_directvlm(concat(tap5, tap12, tap20)) */
    float *cap_feats_2 = (float *)malloc((size_t)n_prompt * MING_DIRECT_OUT_DIM * sizeof(float));
    {
        float *cat6144 = (float *)malloc((size_t)n_prompt * 3u * MING_TE_DIM * sizeof(float));
        float *dn_w = NULL, *dl_b = NULL;
        if (!cap_feats_2 || !cat6144) {
            free(cap_feats_2); free(cat6144);
            rc = Q4_IMG_ERR_OOM;
            goto fail;
        }
        for (uint32_t t = 0u; t < n_prompt; t++) {
            float *dst = cat6144 + (size_t)t * 3u * MING_TE_DIM;
            memcpy(dst + 0u * MING_TE_DIM, tap5  + (size_t)t * MING_TE_DIM, MING_TE_DIM * sizeof(float));
            memcpy(dst + 1u * MING_TE_DIM, tap12 + (size_t)t * MING_TE_DIM, MING_TE_DIM * sizeof(float));
            memcpy(dst + 2u * MING_TE_DIM, X     + (size_t)t * MING_TE_DIM, MING_TE_DIM * sizeof(float));
        }
        free(tap5);  tap5  = NULL;
        free(tap12); tap12 = NULL;

        if ((rc = load_bf16_vec(te_file, plan.dvlm_norm_idx, 3u * MING_TE_DIM, &dn_w)) != Q4_IMG_OK ||
            (rc = load_bf16_vec(te_file, plan.dvlm_bias_idx, MING_DIRECT_OUT_DIM, &dl_b)) != Q4_IMG_OK) {
            free(dn_w); free(dl_b); free(cat6144); free(cap_feats_2);
            goto fail;
        }
        q4_img_rmsnorm_rows(cat6144, dn_w, cat6144, n_prompt, 3u * MING_TE_DIM, MING_TE_NORM_EPS);
        free(dn_w);
        rc = te_linear_stream(st, rpc, te_file, plan.dvlm_w_idx, dl_b, cat6144, cap_feats_2,
                              n_prompt, MING_DIRECT_OUT_DIM, false, io_pcycles);
        free(dl_b);
        free(cat6144);
        if (rc != Q4_IMG_OK) { free(cap_feats_2); goto fail; }
    }

    /* 5. Dual Stream B: tap20[n_prompt : n_prompt+256] -> proj_in -> 28L Bidirectional Connector -> proj_out */
    float *scale_embeds = (float *)malloc((size_t)MING_TE_N_QUERIES * MING_CONN_OUT_DIM * sizeof(float));
    {
        const uint32_t NQ = MING_TE_N_QUERIES;
        const uint32_t HC = MING_CONN_DIM;
        float *C = (float *)malloc((size_t)NQ * HC * sizeof(float));
        float *pin_b = NULL;
        if (!scale_embeds || !C) {
            free(scale_embeds); free(C); free(cap_feats_2);
            rc = Q4_IMG_ERR_OOM;
            goto fail;
        }
        rc = load_bf16_vec(te_file, plan.proj_in_b_idx, HC, &pin_b);
        if (rc == Q4_IMG_OK) {
            rc = te_linear_stream(st, rpc, te_file, plan.proj_in_w_idx, pin_b,
                                  X + (size_t)n_prompt * MING_TE_DIM, C, NQ, HC, false, io_pcycles);
        }
        free(pin_b);
        free(X); X = NULL;
        if (rc != Q4_IMG_OK) { free(C); free(scale_embeds); free(cap_feats_2); goto fail; }

        float *ch_buf = (float *)malloc((size_t)NQ * HC * sizeof(float));
        float *cQ     = (float *)malloc((size_t)NQ * HC * sizeof(float));
        float *cK     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
        float *cV     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
        float *cO     = (float *)malloc((size_t)NQ * HC * sizeof(float));
        float *cm_g   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
        float *cm_u   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
        if (!ch_buf || !cQ || !cK || !cV || !cO || !cm_g || !cm_u) {
            free(ch_buf); free(cQ); free(cK); free(cV); free(cO); free(cm_g); free(cm_u);
            free(C); free(scale_embeds); free(cap_feats_2);
            rc = Q4_IMG_ERR_OOM;
            goto fail;
        }

        for (uint32_t l = 0u; l < MING_CONN_LAYERS && rc == Q4_IMG_OK; l++) {
            const ming_conn_layer_idx_t *cl = &plan.conn[l];
            float *in_n = NULL, *pn = NULL, *qb = NULL, *kb = NULL, *vb = NULL;
            if ((rc = load_bf16_vec(te_file, cl->in_norm,   HC,   &in_n)) != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, cl->post_norm, HC,   &pn))   != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, cl->q_bias,    HC,   &qb))   != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, cl->k_bias,    256u, &kb))   != Q4_IMG_OK ||
                (rc = load_bf16_vec(te_file, cl->v_bias,    256u, &vb))   != Q4_IMG_OK) {
                free(in_n); free(pn); free(qb); free(kb); free(vb);
                break;
            }
            q4_img_rmsnorm_rows(C, in_n, ch_buf, NQ, HC, MING_TE_NORM_EPS);
            free(in_n);

            rc = te_linear_stream(st, rpc, te_file, cl->q_w, qb, ch_buf, cQ, NQ, HC,   false, io_pcycles);
            if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, cl->k_w, kb, ch_buf, cK, NQ, 256u, false, io_pcycles);
            if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, cl->v_w, vb, ch_buf, cV, NQ, 256u, false, io_pcycles);
            free(qb); free(kb); free(vb);

            if (rc == Q4_IMG_OK) {
                /* Full 128-d NeoX RoPE (theta=1e6) + FULL BIDIRECTIONAL attention (causal=false!) */
                q4_img_apply_rope_neox_partial(cQ, NQ, MING_CONN_HEADS,    MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                q4_img_apply_rope_neox_partial(cK, NQ, MING_CONN_KV_HEADS, MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                rc = q4_img_gqa_attention(rpc, cQ, cK, cV, cO, NULL,
                                          NQ, NQ, MING_CONN_HEADS, MING_CONN_KV_HEADS,
                                          MING_CONN_HEAD_DIM, false, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = te_linear_stream(st, rpc, te_file, cl->o_w, NULL, cO, C, NQ, HC, true, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(C, pn, ch_buf, NQ, HC, MING_TE_NORM_EPS);
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_gate, NULL, ch_buf, cm_g, NQ, MING_CONN_MLP, false, io_pcycles);
            }
            free(pn);
            if (rc == Q4_IMG_OK) {
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_up, NULL, ch_buf, cm_u, NQ, MING_CONN_MLP, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                const size_t nel = (size_t)NQ * MING_CONN_MLP;
                q4_img_silu_inplace(cm_g, nel);
                for (size_t i = 0u; i < nel; i++) cm_g[i] *= cm_u[i];
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_down, NULL, cm_g, C, NQ, HC, true, io_pcycles);
            }
        }
        free(ch_buf); free(cQ); free(cK); free(cV); free(cO); free(cm_g); free(cm_u);
        if (rc != Q4_IMG_OK) { free(C); free(scale_embeds); free(cap_feats_2); goto fail; }

        /* connector.norm -> proj_out -> scale_embeds [256, 2560] */
        float *cn = NULL, *pout_b = NULL;
        if ((rc = load_bf16_vec(te_file, plan.conn_norm_idx, HC, &cn)) != Q4_IMG_OK ||
            (rc = load_bf16_vec(te_file, plan.proj_out_b_idx, MING_CONN_OUT_DIM, &pout_b)) != Q4_IMG_OK) {
            free(cn); free(pout_b); free(C); free(scale_embeds); free(cap_feats_2);
            goto fail;
        }
        q4_img_rmsnorm_rows(C, cn, C, NQ, HC, MING_TE_NORM_EPS);
        free(cn);
        rc = te_linear_stream(st, rpc, te_file, plan.proj_out_w_idx, pout_b,
                              C, scale_embeds, NQ, MING_CONN_OUT_DIM, false, io_pcycles);
        free(pout_b);
        free(C);
        if (rc != Q4_IMG_OK) { free(scale_embeds); free(cap_feats_2); goto fail; }
    }

    q4_img_stream_destroy(st);
    q4_img_fastrpc_release_scratch(rpc);
    *out_scale_embeds = scale_embeds;
    *out_cap_feats_2  = cap_feats_2;
    return Q4_IMG_OK;

fail:
    free(X);
    free(tap5);
    free(tap12);
    q4_img_stream_destroy(st);
    q4_img_fastrpc_release_scratch(rpc);
    return rc;
}
