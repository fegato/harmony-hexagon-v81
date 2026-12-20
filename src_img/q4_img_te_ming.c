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
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

/* Compact bump-arena open-addressing hash map (1 malloc + 1 free instead of 313,526!) */
typedef struct str_u32_entry {
    uint32_t key_off; /* offset into arena (UINT32_MAX = empty slot) */
    uint32_t len;
    uint32_t val;
} str_u32_entry_t;

typedef struct str_u32_map {
    str_u32_entry_t *slots;
    size_t           cap; /* power of 2 */
    char            *arena;
    size_t           arena_used;
    size_t           arena_cap;
} str_u32_map_t;

static bool map_init(str_u32_map_t *m, size_t cap_pow2) {
    memset(m, 0, sizeof(*m));
    m->slots = (str_u32_entry_t *)malloc(cap_pow2 * sizeof(str_u32_entry_t));
    m->arena_cap = 8u * 1024u * 1024u;
    m->arena = (char *)malloc(m->arena_cap);
    if (!m->slots || !m->arena) {
        free(m->slots); free(m->arena);
        memset(m, 0, sizeof(*m));
        return false;
    }
    for (size_t i = 0u; i < cap_pow2; i++) m->slots[i].key_off = UINT32_MAX;
    m->cap = cap_pow2;
    return true;
}

static void map_free(str_u32_map_t *m) {
    if (!m) return;
    free(m->slots);
    free(m->arena);
    memset(m, 0, sizeof(*m));
}

static bool map_put(str_u32_map_t *m, const char *k, size_t len, uint32_t val) {
    if (!m->slots || m->cap == 0u) return false;
    const size_t mask = m->cap - 1u;
    size_t idx = (size_t)fnv1a_bytes(k, len) & mask;
    for (size_t probe = 0u; probe < m->cap; probe++) {
        str_u32_entry_t *e = &m->slots[idx];
        if (e->key_off == UINT32_MAX) {
            if (m->arena_used + len > m->arena_cap) {
                size_t nc = m->arena_cap * 2u;
                while (nc < m->arena_used + len) nc *= 2u;
                char *na = (char *)realloc(m->arena, nc);
                if (!na) return false;
                m->arena = na;
                m->arena_cap = nc;
            }
            const uint32_t off = (uint32_t)m->arena_used;
            memcpy(m->arena + off, k, len);
            m->arena_used += len;
            e->key_off = off;
            e->len     = (uint32_t)len;
            e->val     = val;
            return true;
        }
        if (e->len == len && memcmp(m->arena + e->key_off, k, len) == 0) {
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
        if (e->key_off == UINT32_MAX) return false;
        if (e->len == len && memcmp(m->arena + e->key_off, k, len) == 0) {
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

typedef struct added_tok {
    char     content[64];
    size_t   len;
    int32_t  id;
} added_tok_t;

typedef struct ming_bpe_cache {
    pthread_mutex_t mu;
    bool            loaded;
    char            path[512];
    int64_t         file_size;
    int64_t         file_mtime;
    str_u32_map_t   vocab;
    str_u32_map_t   merges;
    added_tok_t    *added;
    uint32_t        n_added;
} ming_bpe_cache_t;

static ming_bpe_cache_t g_bpe_cache = { .mu = PTHREAD_MUTEX_INITIALIZER };

static int ming_bpe_ensure_loaded(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return Q4_IMG_ERR_IO;
    if (g_bpe_cache.loaded &&
        strcmp(g_bpe_cache.path, path) == 0 &&
        g_bpe_cache.file_size == (int64_t)st.st_size &&
        g_bpe_cache.file_mtime == (int64_t)st.st_mtime) {
        return Q4_IMG_OK;
    }

    FILE *fp = fopen(path, "rb");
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

    if (g_bpe_cache.loaded) {
        free(g_bpe_cache.added);
        map_free(&g_bpe_cache.vocab);
        map_free(&g_bpe_cache.merges);
    }
    snprintf(g_bpe_cache.path, sizeof(g_bpe_cache.path), "%s", path);
    g_bpe_cache.file_size  = (int64_t)st.st_size;
    g_bpe_cache.file_mtime = (int64_t)st.st_mtime;
    g_bpe_cache.vocab      = vocab;
    g_bpe_cache.merges     = merges;
    g_bpe_cache.added      = added;
    g_bpe_cache.n_added    = n_added;
    g_bpe_cache.loaded     = true;
    return Q4_IMG_OK;
}

static int bpe_encode_impl(const char *tokenizer_json_path,
                           const char *prompt,
                           bool qwen_ws_nl_regex,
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

    pthread_mutex_lock(&g_bpe_cache.mu);
    int lrc = ming_bpe_ensure_loaded(tokenizer_json_path);
    if (lrc != Q4_IMG_OK) {
        pthread_mutex_unlock(&g_bpe_cache.mu);
        return lrc;
    }
    const str_u32_map_t *vocab_p  = &g_bpe_cache.vocab;
    const str_u32_map_t *merges_p = &g_bpe_cache.merges;
    const added_tok_t   *added    = g_bpe_cache.added;
    const uint32_t       n_added  = g_bpe_cache.n_added;

    /* Byte-level pre-split + exact special-token match + greedy lowest-rank BPE merge */
    const size_t plen = strlen(prompt);
    uint32_t out_n = 0u;
    size_t pos = 0u;
    while (pos < plen && out_n < max_ids) {
        /* 0. Check added special tokens (longest match first, e.g. <|im_start|>, <think>, <role>) */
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
         *    '(?i:[sdmt]|ll|ve|re) | optional space + letters | single digit |
         *    (for Qwen2/Qwen3: \s*[\r\n]+ so \n\n -> single token 271!) | symbol */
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
            /* Single ASCII digit (\p{N}) matching Bailing/Qwen2/Qwen3 tokenizer pre-split */
            pos++;
        } else if (qwen_ws_nl_regex && (prompt[pos] == '\n' || prompt[pos] == '\r')) {
            /* Qwen2/Qwen3 \s*[\r\n]+ -> groups consecutive newlines (e.g. \n\n -> 271!) */
            while (pos < plen && (prompt[pos] == '\n' || prompt[pos] == '\r')) pos++;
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
                if (map_get(merges_p, pair_buf, slens[i] + slens[i + 1u] + 1u, &r) && r < best_rank) {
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
                if (map_get(vocab_p, syms[i], slens[i], &tid)) {
                    out_ids[out_n++] = (int32_t)tid;
                }
            }
            free(syms[i]);
        }
    }

    pthread_mutex_unlock(&g_bpe_cache.mu);
    if (out_n == 0u) out_ids[out_n++] = qwen_ws_nl_regex ? Q4_IMG_QWEN3_EOS_TOKEN_ID : 156895;
    *out_count = out_n;
    return Q4_IMG_OK;
}

int q4_img_bpe_encode_ex(const char *tokenizer_json_path,
                         const char *prompt,
                         bool qwen_ws_nl_regex,
                         int32_t *out_ids,
                         uint32_t max_ids,
                         uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, prompt, qwen_ws_nl_regex,
                           out_ids, max_ids, out_count);
}

int q4_img_ming_bpe_encode(const char *tokenizer_json_path,
                           const char *prompt,
                           int32_t *out_ids,
                           uint32_t max_ids,
                           uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, prompt, false,
                           out_ids, max_ids, out_count);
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
    /* Coalesced O_DIRECT slabs for zero-stall cross-layer prefetch (#1218/#1220) */
    uint64_t pre_span_off;
    size_t   pre_span_bytes;
    uint64_t shared_span_off;
    size_t   shared_span_bytes;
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
    uint64_t span_off;
    size_t   span_bytes;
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
                            uint64_t *io_pcycles,
                            double *io_ms, double *cmp_ms) {
    const q4_img_tensor_desc_t *td = &f->tensors[w_idx];
    const uint64_t t0 = q4_img_now_ns();
    int rc = q4_img_stream_prefetch(st, f, td->file_offset, (size_t)td->byte_size, 0);
    if (rc != Q4_IMG_OK) return rc;
    q4_img_stream_buf_t sb;
    rc = q4_img_stream_wait(st, 0, &sb);
    const uint64_t t1 = q4_img_now_ns();
    if (io_ms) *io_ms += (double)(t1 - t0) * 1e-6;
    if (rc == Q4_IMG_OK) {
        rc = q4_img_linear_q(rpc, td, sb.host_ptr, sb.dsp_va, sb.is_va40,
                             bias_f32, X, Y, M, y_stride, accum, io_pcycles);
        if (cmp_ms) *cmp_ms += (double)(q4_img_now_ns() - t1) * 1e-6;
    }
    return rc;
}

static int te_linear_from_slab(q4_img_fastrpc_t *rpc,
                               const q4_img_file_t *f, uint32_t w_idx,
                               const q4_img_stream_buf_t *sb, uint64_t span_off,
                               const float *bias_f32, const float *X, float *Y,
                               uint32_t M, uint32_t y_stride, bool accum,
                               uint64_t *io_pcycles, double *cmp_ms) {
    const q4_img_tensor_desc_t *td = &f->tensors[w_idx];
    const size_t rel = (size_t)(td->file_offset - span_off);
    const uint64_t t0 = q4_img_now_ns();
    int rc = q4_img_linear_q(rpc, td, sb->host_ptr + rel,
                             sb->dsp_va ? (sb->dsp_va + (uint64_t)rel) : 0ULL, sb->is_va40,
                             bias_f32, X, Y, M, y_stride, accum, io_pcycles);
    if (cmp_ms) *cmp_ms += (double)(q4_img_now_ns() - t0) * 1e-6;
    return rc;
}

static void te_unpack_bf16_rel(const q4_img_file_t *f, uint64_t span_off,
                               const uint8_t *base, uint32_t idx,
                               uint32_t n_el, float *dst) {
    const size_t rel = (size_t)(f->tensors[idx].file_offset - span_off);
    const uint16_t *src = (const uint16_t *)(base + rel);
    for (uint32_t i = 0u; i < n_el; i++) dst[i] = q4_img_bf16_to_f32(src[i]);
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
        ming_mllm_layer_idx_t *ml = &p->mllm[l];
        if (f->tensors[ml->qkv].dims[0] != 3072u || f->tensors[ml->qkv].dims[1] != MING_TE_DIM ||
            f->tensors[ml->o_proj].dims[0] != MING_TE_DIM) {
            return Q4_IMG_ERR_FORMAT;
        }
        uint32_t pre_ids[9];
        uint32_t n_pre = 0u;
        pre_ids[n_pre++] = ml->in_norm;
        pre_ids[n_pre++] = ml->qkv;
        pre_ids[n_pre++] = ml->o_proj;
        pre_ids[n_pre++] = ml->q_norm;
        pre_ids[n_pre++] = ml->k_norm;
        pre_ids[n_pre++] = ml->post_norm;
        if (l == 0u) {
            if (ml->is_moe || f->tensors[ml->gate_proj].dims[0] != MING_TE_DENSE_MLP) {
                return Q4_IMG_ERR_FORMAT;
            }
            pre_ids[n_pre++] = ml->gate_proj;
            pre_ids[n_pre++] = ml->up_proj;
            pre_ids[n_pre++] = ml->down_proj;
        } else {
            if (!ml->is_moe || r73_cnt[l] != 6u || r74_cnt[l] != 768u || r75_cnt[l] != 3u) {
                return Q4_IMG_ERR_FORMAT;
            }
            pre_ids[n_pre++] = ml->router_bias;
            pre_ids[n_pre++] = ml->router_w;

            const uint32_t sh_ids[3] = { ml->shared_down, ml->shared_gate, ml->shared_up };
            uint64_t smin = UINT64_MAX, smax = 0ULL;
            for (uint32_t j = 0u; j < 3u; j++) {
                const q4_img_tensor_desc_t *td = &f->tensors[sh_ids[j]];
                if (td->file_offset < smin) smin = td->file_offset;
                if (td->file_offset + td->byte_size > smax) smax = td->file_offset + td->byte_size;
            }
            if (smax > smin && (smax - smin) <= 16ULL * 1024ULL * 1024ULL) {
                ml->shared_span_off   = smin;
                ml->shared_span_bytes = (size_t)(smax - smin);
            }
        }
        uint64_t pmin = UINT64_MAX, pmax = 0ULL;
        for (uint32_t j = 0u; j < n_pre; j++) {
            const q4_img_tensor_desc_t *td = &f->tensors[pre_ids[j]];
            if (td->file_offset < pmin) pmin = td->file_offset;
            if (td->file_offset + td->byte_size > pmax) pmax = td->file_offset + td->byte_size;
        }
        if (pmax > pmin && (pmax - pmin) <= 56ULL * 1024ULL * 1024ULL) {
            ml->pre_span_off   = pmin;
            ml->pre_span_bytes = (size_t)(pmax - pmin);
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
        uint64_t cmin = UINT64_MAX, cmax = 0ULL;
        for (uint32_t j = 0u; j < 12u; j++) {
            const q4_img_tensor_desc_t *td = &f->tensors[conn_idx[l][j]];
            if (td->file_offset < cmin) cmin = td->file_offset;
            if (td->file_offset + td->byte_size > cmax) cmax = td->file_offset + td->byte_size;
        }
        cl->span_off   = cmin;
        cl->span_bytes = (cmax > cmin && (cmax - cmin) <= 64ULL * 1024ULL * 1024ULL)
                       ? (size_t)(cmax - cmin) : 0u;
        if (f->tensors[cl->mlp_down].dims[0] != MING_CONN_DIM ||
            f->tensors[cl->mlp_down].dims[1] != MING_CONN_MLP ||
            f->tensors[cl->q_w].dims[0]      != MING_CONN_DIM ||
            f->tensors[cl->k_w].dims[0]      != 256u) {
            return Q4_IMG_ERR_FORMAT;
        }
    }
    return Q4_IMG_OK;
}

/* BailingMoeV2 strict FP32 group-topk router from precomputed logits [256] (8T SGEMM!) */
static void bailing_route_from_logits(const float *logits,    /* [256] */
                                      const float *gate_bias, /* [256] */
                                      uint16_t out_idx[8],
                                      float    out_w[8]) {
    float sig[256], sr[256];
    for (uint32_t e = 0u; e < 256u; e++) {
        float s = 1.0f / (1.0f + expf(-logits[e]));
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

static size_t te_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

static void te_fill_wref(const q4_img_tensor_desc_t *td, uint64_t base_va,
                         uint64_t bias_va, bool is_va40, q4_img_weight_ref_t *w) {
    memset(w, 0, sizeof(*w));
    w->base_va64      = base_va;
    w->bias_va64      = bias_va;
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

int q4_img_ming_te_encode_ex(const q4_img_file_t *te_file,
                             q4_img_fastrpc_t *rpc,
                             const int32_t *prompt_ids,
                             uint32_t n_prompt,
                             float **out_scale_embeds,  /* [256, 2560] */
                             float **out_cap_feats_2,   /* [n_prompt, 3840] */
                             uint64_t *io_pcycles,
                             q4_img_te_timing_t *out_timing) {
    if (out_scale_embeds) *out_scale_embeds = NULL;
    if (out_cap_feats_2)  *out_cap_feats_2  = NULL;
    if (out_timing)       memset(out_timing, 0, sizeof(*out_timing));
    if (!te_file || !prompt_ids || n_prompt == 0u || !out_scale_embeds || !out_cap_feats_2) {
        return Q4_IMG_ERR_ARG;
    }

    double te_io_ms  = 0.0;
    double te_cmp_ms = 0.0;
    bool   dsp_v152_skel = false; /* set true once v1.5.2+ moe_chunk RPC succeeds */
    bool   dsp_moe_try   = (rpc != NULL);

    ming_te_plan_t plan;
    int rc = build_ming_te_plan(te_file, &plan);
    if (rc != Q4_IMG_OK) return rc;

    q4_img_stream_t *st = q4_img_stream_create(rpc, 52u * 1024u * 1024u, Q4_IMG_STREAM_CHUNK_BYTES);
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

        /* Pre-kick Layer 0 coalesced dense slab into slot 0 (#1218/#1220) */
        int pre_slot = -1;
        if (plan.mllm[0].pre_span_bytes > 0u) {
            if (q4_img_stream_prefetch(st, te_file, plan.mllm[0].pre_span_off,
                                       plan.mllm[0].pre_span_bytes, 0) == Q4_IMG_OK) {
                pre_slot = 0;
            }
        }

        for (uint32_t l = 0u; l < MING_TE_N_LAYERS && rc == Q4_IMG_OK; l++) {
            const ming_mllm_layer_idx_t *ml = &plan.mllm[l];
            const bool use_pre = (ml->pre_span_bytes > 0u);
            q4_img_stream_buf_t pre_sb;
            memset(&pre_sb, 0, sizeof(pre_sb));
            int cur_pre_slot = -1, sh_slot = -1, next_pre_slot = -1;

            float in_n_arr[MING_TE_DIM], pn_arr[MING_TE_DIM];
            float qn_arr[MING_TE_HEAD_DIM], kn_arr[MING_TE_HEAD_DIM];
            if (use_pre) {
                const uint64_t tio0 = q4_img_now_ns();
                if (pre_slot < 0) {
                    rc = q4_img_stream_prefetch(st, te_file, ml->pre_span_off, ml->pre_span_bytes, 0);
                    pre_slot = 0;
                }
                if (rc == Q4_IMG_OK) rc = q4_img_stream_wait(st, pre_slot, &pre_sb);
                te_io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
                cur_pre_slot = pre_slot;
                pre_slot = -1;
                if (rc != Q4_IMG_OK) break;

                /* Overlap next slab behind Attention + Router compute on cur_pre_slot! */
                if (ml->is_moe && ml->shared_span_bytes > 0u) {
                    if (q4_img_stream_prefetch(st, te_file, ml->shared_span_off,
                                               ml->shared_span_bytes, cur_pre_slot ^ 1) == Q4_IMG_OK) {
                        sh_slot = cur_pre_slot ^ 1;
                    }
                } else if (!ml->is_moe && l + 1u < MING_TE_N_LAYERS &&
                           plan.mllm[l + 1u].pre_span_bytes > 0u) {
                    if (q4_img_stream_prefetch(st, te_file, plan.mllm[l + 1u].pre_span_off,
                                               plan.mllm[l + 1u].pre_span_bytes, cur_pre_slot ^ 1) == Q4_IMG_OK) {
                        next_pre_slot = cur_pre_slot ^ 1;
                    }
                }
                te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->in_norm,   H,               in_n_arr);
                te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->q_norm,    MING_TE_HEAD_DIM, qn_arr);
                te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->k_norm,    MING_TE_HEAD_DIM, kn_arr);
                te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->post_norm, H,               pn_arr);
            } else {
                float *in_n = NULL, *qn = NULL, *kn = NULL, *pn = NULL;
                if ((rc = load_bf16_vec(te_file, ml->in_norm,   H,               &in_n)) != Q4_IMG_OK ||
                    (rc = load_bf16_vec(te_file, ml->q_norm,    MING_TE_HEAD_DIM, &qn))  != Q4_IMG_OK ||
                    (rc = load_bf16_vec(te_file, ml->k_norm,    MING_TE_HEAD_DIM, &kn))  != Q4_IMG_OK ||
                    (rc = load_bf16_vec(te_file, ml->post_norm, H,               &pn))   != Q4_IMG_OK) {
                    free(in_n); free(qn); free(kn); free(pn);
                    break;
                }
                memcpy(in_n_arr, in_n, sizeof(in_n_arr));
                memcpy(qn_arr,   qn,   sizeof(qn_arr));
                memcpy(kn_arr,   kn,   sizeof(kn_arr));
                memcpy(pn_arr,   pn,   sizeof(pn_arr));
                free(in_n); free(qn); free(kn); free(pn);
            }

            /* Attention */
            q4_img_rmsnorm_rows(X, in_n_arr, h_buf, T_tot, H, MING_TE_NORM_EPS);
            if (use_pre) {
                rc = te_linear_from_slab(rpc, te_file, ml->qkv, &pre_sb, ml->pre_span_off,
                                         NULL, h_buf, qkv, T_tot, 3072u, false, io_pcycles, &te_cmp_ms);
            } else {
                rc = te_linear_stream(st, rpc, te_file, ml->qkv, NULL, h_buf, qkv, T_tot, 3072u, false, io_pcycles, &te_io_ms, &te_cmp_ms);
            }
            if (rc == Q4_IMG_OK) {
                const uint64_t ta0 = q4_img_now_ns();
                for (uint32_t t = 0u; t < T_tot; t++) {
                    const float *src = qkv + (size_t)t * 3072u;
                    memcpy(Q + (size_t)t * 2048u, src + 0u,    2048u * sizeof(float));
                    memcpy(K + (size_t)t * 512u,  src + 2048u, 512u  * sizeof(float));
                    memcpy(V + (size_t)t * 512u,  src + 2560u, 512u  * sizeof(float));
                }
                q4_img_rmsnorm_rows(Q, qn_arr, Q, T_tot * MING_TE_HEADS,    MING_TE_HEAD_DIM, MING_TE_NORM_EPS);
                q4_img_rmsnorm_rows(K, kn_arr, K, T_tot * MING_TE_KV_HEADS, MING_TE_HEAD_DIM, MING_TE_NORM_EPS);
                q4_img_apply_rope_neox_partial(Q, T_tot, MING_TE_HEADS,    MING_TE_HEAD_DIM, MING_TE_ROT_DIM, MING_TE_ROPE_THETA);
                q4_img_apply_rope_neox_partial(K, T_tot, MING_TE_KV_HEADS, MING_TE_HEAD_DIM, MING_TE_ROT_DIM, MING_TE_ROPE_THETA);

                rc = q4_img_gqa_attention(rpc, Q, K, V, attnO, NULL,
                                          T_tot, T_tot, MING_TE_HEADS, MING_TE_KV_HEADS,
                                          MING_TE_HEAD_DIM, true, false, io_pcycles);
                te_cmp_ms += (double)(q4_img_now_ns() - ta0) * 1e-6;
            }
            if (rc == Q4_IMG_OK) {
                if (use_pre) {
                    rc = te_linear_from_slab(rpc, te_file, ml->o_proj, &pre_sb, ml->pre_span_off,
                                             NULL, attnO, X, T_tot, H, true, io_pcycles, &te_cmp_ms);
                } else {
                    rc = te_linear_stream(st, rpc, te_file, ml->o_proj, NULL, attnO, X, T_tot, H, true, io_pcycles, &te_io_ms, &te_cmp_ms);
                }
            }
            if (rc != Q4_IMG_OK) break;

            /* MLP (L0 dense, L1..19 sparse MoE + shared expert) */
            q4_img_rmsnorm_rows(X, pn_arr, h_buf, T_tot, H, MING_TE_NORM_EPS);

            if (!ml->is_moe) {
                float *g = (float *)malloc((size_t)T_tot * MING_TE_DENSE_MLP * sizeof(float));
                float *u = (float *)malloc((size_t)T_tot * MING_TE_DENSE_MLP * sizeof(float));
                if (!g || !u) { free(g); free(u); rc = Q4_IMG_ERR_OOM; break; }
                if (use_pre) {
                    rc = te_linear_from_slab(rpc, te_file, ml->gate_proj, &pre_sb, ml->pre_span_off,
                                             NULL, h_buf, g, T_tot, MING_TE_DENSE_MLP, false, io_pcycles, &te_cmp_ms);
                    if (rc == Q4_IMG_OK) {
                        rc = te_linear_from_slab(rpc, te_file, ml->up_proj, &pre_sb, ml->pre_span_off,
                                                 NULL, h_buf, u, T_tot, MING_TE_DENSE_MLP, false, io_pcycles, &te_cmp_ms);
                    }
                } else {
                    rc = te_linear_stream(st, rpc, te_file, ml->gate_proj, NULL, h_buf, g, T_tot, MING_TE_DENSE_MLP, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                    if (rc == Q4_IMG_OK) {
                        rc = te_linear_stream(st, rpc, te_file, ml->up_proj, NULL, h_buf, u, T_tot, MING_TE_DENSE_MLP, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                    }
                }
                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)T_tot * MING_TE_DENSE_MLP;
                    q4_img_silu_inplace(g, nel);
                    for (size_t i = 0u; i < nel; i++) g[i] *= u[i];
                    if (use_pre) {
                        rc = te_linear_from_slab(rpc, te_file, ml->down_proj, &pre_sb, ml->pre_span_off,
                                                 NULL, g, X, T_tot, H, true, io_pcycles, &te_cmp_ms);
                    } else {
                        rc = te_linear_stream(st, rpc, te_file, ml->down_proj, NULL, g, X, T_tot, H, true, io_pcycles, &te_io_ms, &te_cmp_ms);
                    }
                }
                free(g); free(u);
                pre_slot = next_pre_slot;
            } else {
                /* 1. Route FIRST directly from resident pre_sb (0 extra preads!) so cur_pre_slot
                 *    is freed immediately to prefetch chunks[0] behind shared expert compute! */
                float *rb = NULL, *rw = NULL;
                const uint64_t tr0 = q4_img_now_ns();
                if (use_pre) {
                    rb = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * sizeof(float));
                    rw = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * H * sizeof(float));
                    if (!rb || !rw) { free(rb); free(rw); rc = Q4_IMG_ERR_OOM; break; }
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->router_bias, MING_TE_NUM_EXPERTS, rb);
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->router_w,    MING_TE_NUM_EXPERTS * H, rw);
                } else {
                    if ((rc = load_bf16_vec(te_file, ml->router_bias, MING_TE_NUM_EXPERTS, &rb)) != Q4_IMG_OK ||
                        (rc = load_bf16_vec(te_file, ml->router_w,    MING_TE_NUM_EXPERTS * H, &rw)) != Q4_IMG_OK) {
                        free(rb); free(rw);
                        break;
                    }
                }
                float    *rlogits  = (float *)malloc((size_t)T_tot * MING_TE_NUM_EXPERTS * sizeof(float));
                uint16_t *tok_eidx = (uint16_t *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(uint16_t));
                float    *tok_ew   = (float *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(float));
                uint32_t  exp_cnt[MING_TE_NUM_EXPERTS];
                memset(exp_cnt, 0, sizeof(exp_cnt));
                if (!rlogits || !tok_eidx || !tok_ew) {
                    free(rb); free(rw); free(rlogits); free(tok_eidx); free(tok_ew);
                    rc = Q4_IMG_ERR_OOM; break;
                }
                q4_img_gemm_f32_mt(h_buf, rw, NULL, rlogits, T_tot, MING_TE_NUM_EXPERTS, H, MING_TE_NUM_EXPERTS, false);
                free(rw);
                for (uint32_t t = 0u; t < T_tot; t++) {
                    bailing_route_from_logits(rlogits + (size_t)t * MING_TE_NUM_EXPERTS, rb,
                                              tok_eidx + (size_t)t * MING_TE_TOP_K,
                                              tok_ew   + (size_t)t * MING_TE_TOP_K);
                    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                        exp_cnt[tok_eidx[(size_t)t * MING_TE_TOP_K + k]]++;
                    }
                }
                free(rb); free(rlogits);
                te_cmp_ms += (double)(q4_img_now_ns() - tr0) * 1e-6;

                /* Sort active experts by ascending lex_rank (= strictly sequential UFS order)
                 * and build contiguous super-chunks (<= 46 MiB) BEFORE shared expert compute! */
                uint16_t inv_lex[MING_TE_NUM_EXPERTS];
                for (uint32_t e = 0u; e < MING_TE_NUM_EXPERTS; e++) inv_lex[plan.lex_rank[e]] = (uint16_t)e;
                uint16_t act_exp[MING_TE_NUM_EXPERTS];
                uint32_t n_act = 0u;
                for (uint32_t r = 0u; r < MING_TE_NUM_EXPERTS; r++) {
                    uint16_t e = inv_lex[r];
                    if (exp_cnt[e] > 0u) act_exp[n_act++] = e;
                }

                typedef struct moe_chunk_desc {
                    uint32_t ai_begin;
                    uint32_t ai_end;
                    uint64_t span_off;
                    size_t   span_bytes;
                } moe_chunk_desc_t;
                moe_chunk_desc_t chunks[MING_TE_NUM_EXPERTS];
                uint32_t n_chunks = 0u;
                for (uint32_t ai = 0u; ai < n_act; ) {
                    const uint32_t b0 = ml->exp_base + 3u * (uint32_t)plan.lex_rank[act_exp[ai]];
                    const uint64_t o0 = te_file->tensors[b0].file_offset;
                    uint64_t end0     = te_file->tensors[b0 + 2u].file_offset + te_file->tensors[b0 + 2u].byte_size;
                    uint32_t aj       = ai + 1u;
                    while (aj < n_act) {
                        const uint32_t bn = ml->exp_base + 3u * (uint32_t)plan.lex_rank[act_exp[aj]];
                        const uint64_t on = te_file->tensors[bn].file_offset;
                        const uint64_t en = te_file->tensors[bn + 2u].file_offset + te_file->tensors[bn + 2u].byte_size;
                        if (on < end0 || (on - end0) > (4ULL * 1024ULL * 1024ULL) ||
                            en <= o0 || (en - o0) > (46ULL * 1024ULL * 1024ULL)) {
                            break;
                        }
                        end0 = en;
                        aj++;
                    }
                    chunks[n_chunks].ai_begin   = ai;
                    chunks[n_chunks].ai_end     = aj;
                    chunks[n_chunks].span_off   = o0;
                    chunks[n_chunks].span_bytes = (end0 > o0 && (end0 - o0) <= 48ULL * 1024ULL * 1024ULL)
                                                ? (size_t)(end0 - o0) : 0u;
                    n_chunks++;
                    ai = aj;
                }

                /* 2. Kick off chunks[0] prefetch into freed cur_pre_slot WHILE shared expert runs! */
                int moe_slot0 = (sh_slot >= 0) ? (sh_slot ^ 1) : 0;
                bool chunk0_prefetched = false;
                if (sh_slot >= 0 && n_chunks > 0u && chunks[0].span_bytes > 0u) {
                    if (q4_img_stream_prefetch(st, te_file, chunks[0].span_off,
                                               chunks[0].span_bytes, moe_slot0) == Q4_IMG_OK) {
                        chunk0_prefetched = true;
                    }
                }

                /* 3. Shared expert (Q8_G64, inter=512) -> initializes mlp_y */
                float *sg = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                float *su = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                if (!sg || !su) { free(sg); free(su); free(tok_eidx); free(tok_ew); rc = Q4_IMG_ERR_OOM; break; }
                if (sh_slot >= 0) {
                    q4_img_stream_buf_t sh_sb;
                    const uint64_t tio0 = q4_img_now_ns();
                    rc = q4_img_stream_wait(st, sh_slot, &sh_sb);
                    te_io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
                    if (rc == Q4_IMG_OK) {
                        rc = te_linear_from_slab(rpc, te_file, ml->shared_gate, &sh_sb, ml->shared_span_off,
                                                 NULL, h_buf, sg, T_tot, MING_TE_MOE_INTER, false, io_pcycles, &te_cmp_ms);
                    }
                    if (rc == Q4_IMG_OK) {
                        rc = te_linear_from_slab(rpc, te_file, ml->shared_up, &sh_sb, ml->shared_span_off,
                                                 NULL, h_buf, su, T_tot, MING_TE_MOE_INTER, false, io_pcycles, &te_cmp_ms);
                    }
                    if (rc == Q4_IMG_OK) {
                        const size_t nel = (size_t)T_tot * MING_TE_MOE_INTER;
                        q4_img_silu_inplace(sg, nel);
                        for (size_t i = 0u; i < nel; i++) sg[i] *= su[i];
                        rc = te_linear_from_slab(rpc, te_file, ml->shared_down, &sh_sb, ml->shared_span_off,
                                                 NULL, sg, mlp_y, T_tot, H, false, io_pcycles, &te_cmp_ms);
                    }
                } else {
                    rc = te_linear_stream(st, rpc, te_file, ml->shared_gate, NULL, h_buf, sg, T_tot, MING_TE_MOE_INTER, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                    if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, ml->shared_up, NULL, h_buf, su, T_tot, MING_TE_MOE_INTER, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                    if (rc == Q4_IMG_OK) {
                        const size_t nel = (size_t)T_tot * MING_TE_MOE_INTER;
                        q4_img_silu_inplace(sg, nel);
                        for (size_t i = 0u; i < nel; i++) sg[i] *= su[i];
                        rc = te_linear_stream(st, rpc, te_file, ml->shared_down, NULL, sg, mlp_y, T_tot, H, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                    }
                }
                free(sg); free(su);
                if (rc != Q4_IMG_OK) { free(tok_eidx); free(tok_ew); break; }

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

                if (!chunk0_prefetched && n_chunks > 0u && chunks[0].span_bytes > 0u) {
                    rc = q4_img_stream_prefetch(st, te_file, chunks[0].span_off, chunks[0].span_bytes, moe_slot0);
                }

                /* Persistent T1 workspace for fused q4_img_fastrpc_moe_chunk (14,592 -> ~180 RPCs!) */
                void    *mc_t1    = NULL;
                uint64_t mc_t1_va = 0ULL;
                bool     mc_t1_40 = false;
                size_t   mc_off_x = 0u, mc_off_y = 0u, mc_off_meta = 0u;
                size_t   mc_off_ti = 0u, mc_off_tw = 0u, mc_off_scr = 0u, mc_scr_sz = 0u;
                bool     mc_t1_ready = false;
                if (dsp_moe_try && rpc) {
                    const size_t x_b   = (size_t)T_tot * H * sizeof(float);
                    const size_t m_b   = (size_t)MING_TE_NUM_EXPERTS * sizeof(q4_img_moe_exp_desc_t);
                    const size_t tp_b  = (size_t)T_tot * MING_TE_TOP_K * sizeof(uint32_t);
                    const size_t sc_b  = (size_t)T_tot * (size_t)(2u * H + 2u * MING_TE_MOE_INTER) * sizeof(float) + 8192u;
                    size_t off = 0u;
                    mc_off_x    = off; off = te_align128(off + x_b);
                    mc_off_y    = off; off = te_align128(off + x_b);
                    mc_off_meta = off; off = te_align128(off + m_b);
                    mc_off_ti   = off; off = te_align128(off + tp_b);
                    mc_off_tw   = off; off = te_align128(off + tp_b);
                    mc_off_scr  = off; mc_scr_sz = te_align128(sc_b);
                    const size_t tot = te_align128(mc_off_scr + mc_scr_sz);
                    if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, tot, false,
                                                   &mc_t1, &mc_t1_va, &mc_t1_40) == Q4_IMG_OK &&
                        mc_t1 && mc_t1_va != 0ULL && !mc_t1_40) {
                        memcpy((uint8_t *)mc_t1 + mc_off_x, h_buf, x_b);
                        memcpy((uint8_t *)mc_t1 + mc_off_y, mlp_y, x_b);
                        mc_t1_ready = true;
                    }
                }
                bool mc_used_any = false;

                for (uint32_t ci = 0u; ci < n_chunks && rc == Q4_IMG_OK; ci++) {
                    const moe_chunk_desc_t *ch = &chunks[ci];
                    const int slot = (ci & 1u) ? (moe_slot0 ^ 1) : moe_slot0;
                    const bool chunk_ok = (ch->span_bytes > 0u);
                    q4_img_stream_buf_t sb;
                    memset(&sb, 0, sizeof(sb));
                    if (chunk_ok) {
                        const uint64_t tio0 = q4_img_now_ns();
                        rc = q4_img_stream_wait(st, slot, &sb);
                        te_io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
                        if (rc != Q4_IMG_OK) break;
                        /* Immediately prefetch next super-chunk OR next layer's coalesced pre_span! */
                        if (ci + 1u < n_chunks && chunks[ci + 1u].span_bytes > 0u) {
                            (void)q4_img_stream_prefetch(st, te_file,
                                                         chunks[ci + 1u].span_off,
                                                         chunks[ci + 1u].span_bytes, slot ^ 1);
                        } else if (ci + 1u == n_chunks && l + 1u < MING_TE_N_LAYERS &&
                                   plan.mllm[l + 1u].pre_span_bytes > 0u) {
                            if (q4_img_stream_prefetch(st, te_file,
                                                       plan.mllm[l + 1u].pre_span_off,
                                                       plan.mllm[l + 1u].pre_span_bytes, slot ^ 1) == Q4_IMG_OK) {
                                next_pre_slot = slot ^ 1;
                            }
                        }
                    }

                    /* Fast path: ONE fused q4_img_fastrpc_moe_chunk() for ALL ~25-32 experts in chunk! */
                    bool chunk_done_dsp = false;
                    if (dsp_moe_try && mc_t1_ready && chunk_ok && sb.dsp_va != 0ULL) {
                        const uint64_t tc0 = q4_img_now_ns();
                        const uint32_t n_ce = ch->ai_end - ch->ai_begin;
                        q4_img_moe_exp_desc_t *metas = (q4_img_moe_exp_desc_t *)((uint8_t *)mc_t1 + mc_off_meta);
                        uint32_t *tidxs = (uint32_t *)((uint8_t *)mc_t1 + mc_off_ti);
                        float    *tws   = (float    *)((uint8_t *)mc_t1 + mc_off_tw);
                        uint32_t  pair_cur = 0u;
                        uint16_t  chunk_qt = 0u;
                        uint8_t   chunk_lm = 0u;
                        bool      qt_uniform = (n_ce > 0u);

                        for (uint32_t ei = 0u; ei < n_ce; ei++) {
                            const uint32_t e = act_exp[ch->ai_begin + ei];
                            const uint32_t base_e = ml->exp_base + 3u * (uint32_t)plan.lex_rank[e];
                            const q4_img_tensor_desc_t *td_dn = &te_file->tensors[base_e + 0u];
                            const q4_img_tensor_desc_t *td_gt = &te_file->tensors[base_e + 1u];
                            const q4_img_tensor_desc_t *td_up = &te_file->tensors[base_e + 2u];
                            if (ei == 0u) {
                                chunk_qt = td_gt->qtype;
                                chunk_lm = td_gt->layout_mode;
                            }
                            if (td_gt->qtype != chunk_qt || td_up->qtype != chunk_qt || td_dn->qtype != chunk_qt ||
                                td_gt->layout_mode != chunk_lm || td_up->layout_mode != chunk_lm || td_dn->layout_mode != chunk_lm) {
                                qt_uniform = false;
                                break;
                            }
                            const uint32_t p_start = pair_cur;
                            for (uint32_t t = 0u; t < T_tot; t++) {
                                for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                                    if (tok_eidx[(size_t)t * MING_TE_TOP_K + k] == e) {
                                        tidxs[pair_cur] = t;
                                        tws[pair_cur]   = tok_ew[(size_t)t * MING_TE_TOP_K + k];
                                        pair_cur++;
                                    }
                                }
                            }
                            memset(&metas[ei], 0, sizeof(metas[ei]));
                            metas[ei].gate_rel_off = (uint32_t)(td_gt->file_offset - ch->span_off);
                            metas[ei].up_rel_off   = (uint32_t)(td_up->file_offset - ch->span_off);
                            metas[ei].down_rel_off = (uint32_t)(td_dn->file_offset - ch->span_off);
                            metas[ei].pair_offset  = p_start;
                            metas[ei].pair_count   = pair_cur - p_start;
                            metas[ei].gate_bias    = td_gt->scale_exp_bias;
                            metas[ei].up_bias      = td_up->scale_exp_bias;
                            metas[ei].down_bias    = td_dn->scale_exp_bias;
                            metas[ei].tflags       = (uint8_t)(td_gt->flags & 0xFFu);
                            metas[ei].fwht_seed    = td_gt->fwht_seed;
                        }

                        if (qt_uniform && pair_cur > 0u) {
                            q4_img_moe_chunk_params_t mp;
                            memset(&mp, 0, sizeof(mp));
                            mp.x_va          = mc_t1_va + mc_off_x;
                            mp.y_va          = mc_t1_va + mc_off_y;
                            mp.slab_va64     = sb.dsp_va;
                            mp.exp_meta_va   = mc_t1_va + mc_off_meta;
                            mp.tok_idx_va    = mc_t1_va + mc_off_ti;
                            mp.tok_w_va      = mc_t1_va + mc_off_tw;
                            mp.scratch_va    = mc_t1_va + mc_off_scr;
                            mp.scratch_bytes = (uint64_t)mc_scr_sz;
                            mp.n_tok         = T_tot;
                            mp.hidden_size   = H;
                            mp.inter_dim     = MING_TE_MOE_INTER;
                            mp.n_experts     = n_ce;
                            mp.total_pairs   = pair_cur;
                            mp.qtype         = chunk_qt;
                            mp.layout_mode   = chunk_lm;
                            mp.is_va40       = sb.is_va40 ? 1u : 0u;
                            mp.flags         = Q4_IMG_OP_FLAG_ACCUM_Y;

                            uint64_t pc = 0ULL;
                            if (q4_img_fastrpc_moe_chunk(rpc, &mp, &pc) == Q4_IMG_OK) {
                                if (io_pcycles) *io_pcycles += pc;
                                chunk_done_dsp = true;
                                mc_used_any    = true;
                                dsp_v152_skel  = true;
                            } else {
                                /* Older v1.5.1 skel or unsupported: disable moe_chunk for rest of TE */
                                if (mc_used_any) {
                                    memcpy(mlp_y, (const uint8_t *)mc_t1 + mc_off_y, (size_t)T_tot * H * sizeof(float));
                                    mc_used_any = false;
                                }
                                dsp_moe_try = false;
                            }
                        }
                        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                    }
                    if (chunk_done_dsp) continue;

                    for (uint32_t ai = ch->ai_begin; ai < ch->ai_end && rc == Q4_IMG_OK; ai++) {
                        const uint32_t e = act_exp[ai];
                        const uint32_t base_e = ml->exp_base + 3u * (uint32_t)plan.lex_rank[e];
                        const q4_img_tensor_desc_t *td_dn = &te_file->tensors[base_e + 0u];
                        const q4_img_tensor_desc_t *td_gt = &te_file->tensors[base_e + 1u];
                        const q4_img_tensor_desc_t *td_up = &te_file->tensors[base_e + 2u];

                        const uint64_t tc0 = q4_img_now_ns();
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

                        if (chunk_ok) {
                            const size_t r_dn = (size_t)(td_dn->file_offset - ch->span_off);
                            const size_t r_gt = (size_t)(td_gt->file_offset - ch->span_off);
                            const size_t r_up = (size_t)(td_up->file_offset - ch->span_off);
                            rc = q4_img_linear_q(rpc, td_gt, sb.host_ptr + r_gt,
                                                 sb.dsp_va ? (sb.dsp_va + r_gt) : 0ULL, sb.is_va40,
                                                 NULL, batch_x, eg, nb, MING_TE_MOE_INTER, false, io_pcycles);
                            if (rc == Q4_IMG_OK) {
                                rc = q4_img_linear_q(rpc, td_up, sb.host_ptr + r_up,
                                                     sb.dsp_va ? (sb.dsp_va + r_up) : 0ULL, sb.is_va40,
                                                     NULL, batch_x, eu, nb, MING_TE_MOE_INTER, false, io_pcycles);
                            }
                            if (rc == Q4_IMG_OK) {
                                const size_t nel = (size_t)nb * MING_TE_MOE_INTER;
                                q4_img_silu_inplace(eg, nel);
                                for (size_t i = 0u; i < nel; i++) eg[i] *= eu[i];
                                rc = q4_img_linear_q(rpc, td_dn, sb.host_ptr + r_dn,
                                                     sb.dsp_va ? (sb.dsp_va + r_dn) : 0ULL, sb.is_va40,
                                                     NULL, eg, ey, nb, H, false, io_pcycles);
                            }
                        } else {
                            rc = te_linear_stream(st, rpc, te_file, base_e + 1u, NULL, batch_x, eg, nb, MING_TE_MOE_INTER, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                            if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, base_e + 2u, NULL, batch_x, eu, nb, MING_TE_MOE_INTER, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                            if (rc == Q4_IMG_OK) {
                                const size_t nel = (size_t)nb * MING_TE_MOE_INTER;
                                q4_img_silu_inplace(eg, nel);
                                for (size_t i = 0u; i < nel; i++) eg[i] *= eu[i];
                                rc = te_linear_stream(st, rpc, te_file, base_e + 0u, NULL, eg, ey, nb, H, false, io_pcycles, &te_io_ms, &te_cmp_ms);
                            }
                        }
                        if (rc == Q4_IMG_OK) {
                            for (uint32_t bi = 0u; bi < nb; bi++) {
                                const float w = batch_w[bi];
                                float *dst = mlp_y + (size_t)batch_toks[bi] * H;
                                const float *src = ey + (size_t)bi * H;
                                for (uint32_t d = 0u; d < H; d++) dst[d] += w * src[d];
                            }
                        }
                        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                    }
                }
                if (mc_used_any && mc_t1) {
                    memcpy(mlp_y, (const uint8_t *)mc_t1 + mc_off_y, (size_t)T_tot * H * sizeof(float));
                }
                free(batch_toks); free(batch_w); free(batch_x); free(eg); free(eu); free(ey);
                free(tok_eidx); free(tok_ew);

                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)T_tot * H;
                    for (size_t i = 0u; i < nel; i++) X[i] += mlp_y[i];
                }
                pre_slot = next_pre_slot;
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
                              n_prompt, MING_DIRECT_OUT_DIM, false, io_pcycles, &te_io_ms, &te_cmp_ms);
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
                                  X + (size_t)n_prompt * MING_TE_DIM, C, NQ, HC, false, io_pcycles, &te_io_ms, &te_cmp_ms);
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

        /* 2-slot async ping-pong across all 28 contiguous ~46 MiB Connector layers.
         * On v1.5.2+ DSP skel (confirmed via moe_chunk), fuse each layer into ONE
         * q4_img_fastrpc_te_layer(Q4_IMG_TE_FLAG_BIDIRECTIONAL) call (224 -> 28 RPCs)! */
        const bool conn_coalesced = (plan.conn[0].span_bytes > 0u);
        void    *ct1     = NULL;
        uint64_t ct1_va  = 0ULL;
        bool     ct1_40  = false;
        bool     conn_fused = false;
        size_t   co_x = 0u, co_cos = 0u, co_sin = 0u, co_in = 0u, co_pn = 0u;
        size_t   co_qb = 0u, co_kb = 0u, co_vb = 0u, co_scr = 0u, co_scr_sz = 0u;
        if (dsp_v152_skel && rpc && conn_coalesced) {
            const size_t x_b  = (size_t)NQ * HC * sizeof(float);
            const size_t r_b  = (size_t)NQ * 64u * sizeof(float);
            const size_t h_b  = (size_t)HC * sizeof(float);
            const size_t kv_b = 256u * sizeof(float);
            const size_t s_b  = (size_t)NQ * (size_t)(3u * HC + 512u + 2u * MING_CONN_MLP) * sizeof(float) + 16384u;
            size_t off = 0u;
            co_x   = off; off = te_align128(off + x_b);
            co_cos = off; off = te_align128(off + r_b);
            co_sin = off; off = te_align128(off + r_b);
            co_in  = off; off = te_align128(off + h_b);
            co_pn  = off; off = te_align128(off + h_b);
            co_qb  = off; off = te_align128(off + h_b);
            co_kb  = off; off = te_align128(off + kv_b);
            co_vb  = off; off = te_align128(off + kv_b);
            co_scr = off; co_scr_sz = te_align128(s_b);
            const size_t tot = te_align128(co_scr + co_scr_sz);
            if (q4_img_fastrpc_get_scratch(rpc, Q4_IMG_RPC_SCRATCH_ACT, tot, false,
                                           &ct1, &ct1_va, &ct1_40) == Q4_IMG_OK &&
                ct1 && ct1_va != 0ULL && !ct1_40) {
                uint8_t *tb = (uint8_t *)ct1;
                memcpy(tb + co_x, C, x_b);
                float *rc_p = (float *)(tb + co_cos);
                float *rs_p = (float *)(tb + co_sin);
                double inv_f[64];
                for (uint32_t i = 0u; i < 64u; i++) {
                    inv_f[i] = 1.0 / pow((double)MING_CONN_ROPE_TH, (double)(2u * i) / 128.0);
                }
                for (uint32_t t = 0u; t < NQ; t++) {
                    for (uint32_t i = 0u; i < 64u; i++) {
                        double ang = (double)t * inv_f[i];
                        rc_p[(size_t)t * 64u + i] = (float)cos(ang);
                        rs_p[(size_t)t * 64u + i] = (float)sin(ang);
                    }
                }
                conn_fused = true;
            }
        }

        if (conn_coalesced) {
            rc = q4_img_stream_prefetch(st, te_file, plan.conn[0].span_off, plan.conn[0].span_bytes, 0);
        }

        for (uint32_t l = 0u; l < MING_CONN_LAYERS && rc == Q4_IMG_OK; l++) {
            const ming_conn_layer_idx_t *cl = &plan.conn[l];
            const int slot = (int)(l & 1u);
            if (conn_coalesced && cl->span_bytes > 0u) {
                q4_img_stream_buf_t sb;
                const uint64_t tio0 = q4_img_now_ns();
                rc = q4_img_stream_wait(st, slot, &sb);
                te_io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
                if (rc != Q4_IMG_OK) break;
                if (l + 1u < MING_CONN_LAYERS && plan.conn[l + 1u].span_bytes > 0u) {
                    (void)q4_img_stream_prefetch(st, te_file, plan.conn[l + 1u].span_off,
                                                 plan.conn[l + 1u].span_bytes, slot ^ 1);
                }

                const uint64_t tc0 = q4_img_now_ns();
                const uint32_t w_ids[7] = { cl->q_w, cl->k_w, cl->v_w, cl->o_w,
                                            cl->mlp_gate, cl->mlp_up, cl->mlp_down };
                size_t rels[7];
                for (int wi = 0; wi < 7; wi++) {
                    rels[wi] = (size_t)(te_file->tensors[w_ids[wi]].file_offset - cl->span_off);
                }

                if (conn_fused && sb.dsp_va != 0ULL) {
                    uint8_t *tb = (uint8_t *)ct1;
                    te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->in_norm,   HC,   (float *)(tb + co_in));
                    te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->post_norm, HC,   (float *)(tb + co_pn));
                    te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->q_bias,    HC,   (float *)(tb + co_qb));
                    te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->k_bias,    256u, (float *)(tb + co_kb));
                    te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->v_bias,    256u, (float *)(tb + co_vb));

                    q4_img_te_layer_params_t tp;
                    memset(&tp, 0, sizeof(tp));
                    tp.x_va          = ct1_va + co_x;
                    tp.cos_va        = ct1_va + co_cos;
                    tp.sin_va        = ct1_va + co_sin;
                    tp.scratch_va    = ct1_va + co_scr;
                    tp.scratch_bytes = (uint64_t)co_scr_sz;
                    tp.in_norm_va    = ct1_va + co_in;
                    tp.post_norm_va  = ct1_va + co_pn;
                    te_fill_wref(&te_file->tensors[cl->q_w],      sb.dsp_va + rels[0], ct1_va + co_qb, sb.is_va40, &tp.w_q);
                    te_fill_wref(&te_file->tensors[cl->k_w],      sb.dsp_va + rels[1], ct1_va + co_kb, sb.is_va40, &tp.w_k);
                    te_fill_wref(&te_file->tensors[cl->v_w],      sb.dsp_va + rels[2], ct1_va + co_vb, sb.is_va40, &tp.w_v);
                    te_fill_wref(&te_file->tensors[cl->o_w],      sb.dsp_va + rels[3], 0ULL,           sb.is_va40, &tp.w_o);
                    te_fill_wref(&te_file->tensors[cl->mlp_gate], sb.dsp_va + rels[4], 0ULL,           sb.is_va40, &tp.w_gate);
                    te_fill_wref(&te_file->tensors[cl->mlp_up],   sb.dsp_va + rels[5], 0ULL,           sb.is_va40, &tp.w_up);
                    te_fill_wref(&te_file->tensors[cl->mlp_down], sb.dsp_va + rels[6], 0ULL,           sb.is_va40, &tp.w_down);
                    tp.n_tok         = NQ;
                    tp.hidden_size   = HC;
                    tp.mlp_dim       = MING_CONN_MLP;
                    tp.n_heads       = MING_CONN_HEADS;
                    tp.n_kv_heads    = MING_CONN_KV_HEADS;
                    tp.head_dim      = MING_CONN_HEAD_DIM;
                    tp.norm_eps      = MING_TE_NORM_EPS;
                    tp.flags         = Q4_IMG_TE_FLAG_BIDIRECTIONAL;

                    uint64_t pc = 0ULL;
                    if (q4_img_fastrpc_te_layer(rpc, &tp, &pc) == Q4_IMG_OK) {
                        if (io_pcycles) *io_pcycles += pc;
                        te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                        continue;
                    }
                    /* Seamless fallback to per-op execution */
                    memcpy(C, tb + co_x, (size_t)NQ * HC * sizeof(float));
                    conn_fused = false;
                }

                float in_n[MING_CONN_DIM], pn[MING_CONN_DIM];
                float qb[MING_CONN_DIM], kb[256u], vb[256u];
                te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->in_norm,   HC,   in_n);
                te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->post_norm, HC,   pn);
                te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->q_bias,    HC,   qb);
                te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->k_bias,    256u, kb);
                te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->v_bias,    256u, vb);

                q4_img_rmsnorm_rows(C, in_n, ch_buf, NQ, HC, MING_TE_NORM_EPS);

                rc = q4_img_linear_q(rpc, &te_file->tensors[cl->q_w], sb.host_ptr + rels[0],
                                     sb.dsp_va ? (sb.dsp_va + rels[0]) : 0ULL, sb.is_va40,
                                     qb, ch_buf, cQ, NQ, HC, false, io_pcycles);
                if (rc == Q4_IMG_OK) {
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->k_w], sb.host_ptr + rels[1],
                                         sb.dsp_va ? (sb.dsp_va + rels[1]) : 0ULL, sb.is_va40,
                                         kb, ch_buf, cK, NQ, 256u, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->v_w], sb.host_ptr + rels[2],
                                         sb.dsp_va ? (sb.dsp_va + rels[2]) : 0ULL, sb.is_va40,
                                         vb, ch_buf, cV, NQ, 256u, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    q4_img_apply_rope_neox_partial(cQ, NQ, MING_CONN_HEADS,    MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                    q4_img_apply_rope_neox_partial(cK, NQ, MING_CONN_KV_HEADS, MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                    rc = q4_img_gqa_attention(rpc, cQ, cK, cV, cO, NULL,
                                              NQ, NQ, MING_CONN_HEADS, MING_CONN_KV_HEADS,
                                              MING_CONN_HEAD_DIM, false, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->o_w], sb.host_ptr + rels[3],
                                         sb.dsp_va ? (sb.dsp_va + rels[3]) : 0ULL, sb.is_va40,
                                         NULL, cO, C, NQ, HC, true, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    q4_img_rmsnorm_rows(C, pn, ch_buf, NQ, HC, MING_TE_NORM_EPS);
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->mlp_gate], sb.host_ptr + rels[4],
                                         sb.dsp_va ? (sb.dsp_va + rels[4]) : 0ULL, sb.is_va40,
                                         NULL, ch_buf, cm_g, NQ, MING_CONN_MLP, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->mlp_up], sb.host_ptr + rels[5],
                                         sb.dsp_va ? (sb.dsp_va + rels[5]) : 0ULL, sb.is_va40,
                                         NULL, ch_buf, cm_u, NQ, MING_CONN_MLP, false, io_pcycles);
                }
                if (rc == Q4_IMG_OK) {
                    const size_t nel = (size_t)NQ * MING_CONN_MLP;
                    q4_img_silu_inplace(cm_g, nel);
                    for (size_t i = 0u; i < nel; i++) cm_g[i] *= cm_u[i];
                    rc = q4_img_linear_q(rpc, &te_file->tensors[cl->mlp_down], sb.host_ptr + rels[6],
                                         sb.dsp_va ? (sb.dsp_va + rels[6]) : 0ULL, sb.is_va40,
                                         NULL, cm_g, C, NQ, HC, true, io_pcycles);
                }
                te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                continue;
            }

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

            rc = te_linear_stream(st, rpc, te_file, cl->q_w, qb, ch_buf, cQ, NQ, HC,   false, io_pcycles, &te_io_ms, &te_cmp_ms);
            if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, cl->k_w, kb, ch_buf, cK, NQ, 256u, false, io_pcycles, &te_io_ms, &te_cmp_ms);
            if (rc == Q4_IMG_OK) rc = te_linear_stream(st, rpc, te_file, cl->v_w, vb, ch_buf, cV, NQ, 256u, false, io_pcycles, &te_io_ms, &te_cmp_ms);
            free(qb); free(kb); free(vb);

            if (rc == Q4_IMG_OK) {
                q4_img_apply_rope_neox_partial(cQ, NQ, MING_CONN_HEADS,    MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                q4_img_apply_rope_neox_partial(cK, NQ, MING_CONN_KV_HEADS, MING_CONN_HEAD_DIM, MING_CONN_HEAD_DIM, MING_CONN_ROPE_TH);
                rc = q4_img_gqa_attention(rpc, cQ, cK, cV, cO, NULL,
                                          NQ, NQ, MING_CONN_HEADS, MING_CONN_KV_HEADS,
                                          MING_CONN_HEAD_DIM, false, false, io_pcycles);
            }
            if (rc == Q4_IMG_OK) {
                rc = te_linear_stream(st, rpc, te_file, cl->o_w, NULL, cO, C, NQ, HC, true, io_pcycles, &te_io_ms, &te_cmp_ms);
            }
            if (rc == Q4_IMG_OK) {
                q4_img_rmsnorm_rows(C, pn, ch_buf, NQ, HC, MING_TE_NORM_EPS);
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_gate, NULL, ch_buf, cm_g, NQ, MING_CONN_MLP, false, io_pcycles, &te_io_ms, &te_cmp_ms);
            }
            free(pn);
            if (rc == Q4_IMG_OK) {
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_up, NULL, ch_buf, cm_u, NQ, MING_CONN_MLP, false, io_pcycles, &te_io_ms, &te_cmp_ms);
            }
            if (rc == Q4_IMG_OK) {
                const size_t nel = (size_t)NQ * MING_CONN_MLP;
                q4_img_silu_inplace(cm_g, nel);
                for (size_t i = 0u; i < nel; i++) cm_g[i] *= cm_u[i];
                rc = te_linear_stream(st, rpc, te_file, cl->mlp_down, NULL, cm_g, C, NQ, HC, true, io_pcycles, &te_io_ms, &te_cmp_ms);
            }
        }
        if (conn_fused && ct1 && rc == Q4_IMG_OK) {
            memcpy(C, (const uint8_t *)ct1 + co_x, (size_t)NQ * HC * sizeof(float));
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
                              C, scale_embeds, NQ, MING_CONN_OUT_DIM, false, io_pcycles, &te_io_ms, &te_cmp_ms);
        free(pout_b);
        free(C);
        if (rc != Q4_IMG_OK) { free(scale_embeds); free(cap_feats_2); goto fail; }
    }

    q4_img_stream_destroy(st);
    q4_img_fastrpc_release_scratch(rpc);
    if (out_timing) {
        out_timing->io_ms      = te_io_ms;
        out_timing->compute_ms = te_cmp_ms;
    }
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

int q4_img_ming_te_encode(const q4_img_file_t *te_file,
                          q4_img_fastrpc_t *rpc,
                          const int32_t *prompt_ids,
                          uint32_t n_prompt,
                          float **out_scale_embeds,
                          float **out_cap_feats_2,
                          uint64_t *io_pcycles) {
    return q4_img_ming_te_encode_ex(te_file, rpc, prompt_ids, n_prompt,
                                    out_scale_embeds, out_cap_feats_2, io_pcycles, NULL);
}
