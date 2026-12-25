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
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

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
#define MING_DVLM_NORM_EPS  1e-5f  /* upstream modeling_bailingmm2.py:416 proj_directvlm.0 */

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
    uint8_t         added_first_byte[256];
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
    memset(g_bpe_cache.added_first_byte, 0, sizeof(g_bpe_cache.added_first_byte));
    for (uint32_t a = 0u; a < n_added; a++) {
        if (added[a].len > 0u) {
            g_bpe_cache.added_first_byte[(uint8_t)added[a].content[0]] = 1u;
        }
    }
    g_bpe_cache.loaded     = true;
    return Q4_IMG_OK;
}

typedef enum bpe_cp_class_e {
    BPE_CP_PUNCT  = 0,
    BPE_CP_LETTER = 1,
    BPE_CP_DIGIT  = 2,
    BPE_CP_WS     = 3,
    BPE_CP_NL     = 4
} bpe_cp_class_t;

static size_t bpe_utf8_decode(const char *s, size_t pos, size_t plen, uint32_t *out_cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            return 2u;
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                      (((uint32_t)(b1 & 0x3Fu)) << 6) |
                      (uint32_t)(b2 & 0x3Fu);
            return 3u;
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= plen) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            *out_cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                      (((uint32_t)(b1 & 0x3Fu)) << 12) |
                      (((uint32_t)(b2 & 0x3Fu)) << 6) |
                      (uint32_t)(b3 & 0x3Fu);
            return 4u;
        }
    }
    *out_cp = (uint32_t)b0;
    return 1u;
}

/* Exact Unicode space/number/mark/letter classification matching src/tokenizer.c (#102) */
static bool bpe_uc_is_space(uint32_t cp) {
    if (cp < 0x80u) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) return true;
    return (cp >= 0x2000u && cp <= 0x200Au);
}

static bool bpe_uc_is_number(uint32_t cp) {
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

static bool bpe_uc_is_mark(uint32_t cp) {
    if (cp < 0x0300u) return false;
    return ((cp >= 0x0300u && cp <= 0x036Fu) || /* Combining Diacritical */
            (cp >= 0x0483u && cp <= 0x0489u) ||
            (cp >= 0x0591u && cp <= 0x05BDu) ||
            (cp >= 0x0610u && cp <= 0x061Au) ||
            (cp >= 0x064Bu && cp <= 0x065Fu) || /* Arabic Tashkeel */
            cp == 0x0670u ||                    /* Arabic Superscript Alef */
            (cp >= 0x0900u && cp <= 0x0903u) ||
            (cp >= 0x093Au && cp <= 0x094Fu) ||
            (cp >= 0x0951u && cp <= 0x0957u) ||
            (cp >= 0x0E31u && cp <= 0x0E3Au) ||
            (cp >= 0x0E47u && cp <= 0x0E4Eu) ||
            (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
            (cp >= 0x1DC0u && cp <= 0x1DFFu) ||
            (cp >= 0x20D0u && cp <= 0x20FFu) ||
            (cp >= 0xFE00u && cp <= 0xFE0Fu) || /* Variation Selectors */
            (cp >= 0xFE20u && cp <= 0xFE2Fu) ||
            (cp >= 0xE0100u && cp <= 0xE01EFu));
}

static bool bpe_uc_is_letter(uint32_t cp) {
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
    if (cp >= 0x0620u && cp <= 0x064Au) return true;  /* Arabic */
    if (cp >= 0x066Eu && cp <= 0x06D5u && cp != 0x0670u) return true;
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
    if (cp >= 0xFF21u && cp <= 0xFF3Au) return true;  /* Fullwidth A-Z */
    if (cp >= 0xFF41u && cp <= 0xFF5Au) return true;  /* Fullwidth a-z */
    if (cp >= 0xFF66u && cp <= 0xFFDCu) return true;  /* Halfwidth Katakana/Hangul */
    if (cp >= 0x20000u && cp <= 0x323AFu) return true; /* CJK Ext B..H */
    return false;
}

static bpe_cp_class_t bpe_classify_cp(uint32_t cp) {
    if (cp == '\r' || cp == '\n') return BPE_CP_NL;
    if (bpe_uc_is_space(cp))      return BPE_CP_WS;
    if (bpe_uc_is_number(cp))     return BPE_CP_DIGIT;
    if (bpe_uc_is_mark(cp))       return BPE_CP_PUNCT;
    if (bpe_uc_is_letter(cp))     return BPE_CP_LETTER;
    return BPE_CP_PUNCT;
}

static bool bpe_match_added_at(const char *prompt, size_t pos, size_t plen,
                               const added_tok_t *added, uint32_t n_added,
                               const uint8_t first_byte[256],
                               int32_t *out_id, size_t *out_len) {
    if (!added || n_added == 0u || pos >= plen) return false;
    if (!first_byte[(uint8_t)prompt[pos]]) return false;
    int32_t best_id = -1;
    size_t  best_len = 0u;
    for (uint32_t a = 0u; a < n_added; a++) {
        const size_t al = added[a].len;
        if (al > best_len && pos + al <= plen &&
            memcmp(prompt + pos, added[a].content, al) == 0) {
            best_len = al;
            best_id  = added[a].id;
        }
    }
    if (best_len > 0u) {
        if (out_id)  *out_id  = best_id;
        if (out_len) *out_len = best_len;
        return true;
    }
    return false;
}

/* Exact Bailing / Qwen2 / GPT-4 pre-tokenizer regex:
 *   '(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+
 * (with \s*[\r\n]+ when qwen_ws_nl_regex=true so Qwen3 \n\n -> 271 is preserved!) */
static size_t bpe_next_segment_end(const char *prompt, size_t pos, size_t plen,
                                   bool qwen_ws_nl_regex,
                                   const added_tok_t *added, uint32_t n_added,
                                   const uint8_t first_byte[256]) {
    const size_t seg_limit = (pos + 480u < plen) ? (pos + 480u) : plen;

    /* 1. '(?i:[sdmt]|ll|ve|re) */
    if (prompt[pos] == '\'' && pos + 1u < plen) {
        char c1 = (char)tolower((unsigned char)prompt[pos + 1u]);
        char c2 = (pos + 2u < plen) ? (char)tolower((unsigned char)prompt[pos + 2u]) : '\0';
        if ((c1 == 'l' && c2 == 'l') || (c1 == 'v' && c2 == 'e') || (c1 == 'r' && c2 == 'e')) {
            return pos + 3u;
        }
        if (c1 == 's' || c1 == 'd' || c1 == 'm' || c1 == 't') {
            return pos + 2u;
        }
    }

    uint32_t cp0 = 0u;
    const size_t len0 = bpe_utf8_decode(prompt, pos, plen, &cp0);
    const bpe_cp_class_t cls0 = bpe_classify_cp(cp0);

    /* 2. [^\r\n\p{L}\p{N}]?+\p{L}+ */
    if (cls0 == BPE_CP_LETTER) {
        size_t p = pos + len0;
        while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp = 0u;
            size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
            if (bpe_classify_cp(cp) != BPE_CP_LETTER) break;
            p += cl;
        }
        return p;
    }
    if (cls0 != BPE_CP_NL && cls0 != BPE_CP_DIGIT && pos + len0 < plen &&
        !bpe_match_added_at(prompt, pos + len0, plen, added, n_added, first_byte, NULL, NULL)) {
        uint32_t cp1 = 0u;
        size_t len1 = bpe_utf8_decode(prompt, pos + len0, plen, &cp1);
        if (bpe_classify_cp(cp1) == BPE_CP_LETTER) {
            size_t p = pos + len0 + len1;
            while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                uint32_t cp = 0u;
                size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
                if (bpe_classify_cp(cp) != BPE_CP_LETTER) break;
                p += cl;
            }
            return p;
        }
    }

    /* 3. \p{N} (single ASCII digit) */
    if (cls0 == BPE_CP_DIGIT) {
        return pos + len0;
    }

    /* 4.  ?[^\s\p{L}\p{N}]++[\r\n]* (punctuation/symbol run — crucial for Figma JSON!) */
    {
        size_t p_start = pos;
        bool is_punct_run = (cls0 == BPE_CP_PUNCT);
        if (!is_punct_run && prompt[pos] == ' ' && pos + 1u < plen &&
            !bpe_match_added_at(prompt, pos + 1u, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp1 = 0u;
            (void)bpe_utf8_decode(prompt, pos + 1u, plen, &cp1);
            if (bpe_classify_cp(cp1) == BPE_CP_PUNCT) {
                is_punct_run = true;
                p_start = pos + 1u;
            }
        }
        if (is_punct_run) {
            uint32_t cpx = 0u;
            size_t p = p_start + bpe_utf8_decode(prompt, p_start, plen, &cpx);
            while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                uint32_t cp = 0u;
                size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
                if (bpe_classify_cp(cp) != BPE_CP_PUNCT) break;
                p += cl;
            }
            while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n') &&
                   !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
                p++;
            }
            return p;
        }
    }

    /* 5. \s*[\r\n] (or \s*[\r\n]+ for Qwen2/Qwen3) */
    if (cls0 == BPE_CP_NL) {
        size_t p = pos + len0;
        if (qwen_ws_nl_regex) {
            while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n')) p++;
        }
        return p;
    }
    if (cls0 == BPE_CP_WS) {
        size_t p = pos + len0;
        while (p < seg_limit && !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            uint32_t cp = 0u;
            size_t cl = bpe_utf8_decode(prompt, p, plen, &cp);
            if (bpe_classify_cp(cp) != BPE_CP_WS) break;
            p += cl;
        }
        if (p < plen && (prompt[p] == '\r' || prompt[p] == '\n') &&
            !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            p++;
            if (qwen_ws_nl_regex) {
                while (p < seg_limit && (prompt[p] == '\r' || prompt[p] == '\n')) p++;
            }
            return p;
        }
        /* 6. \s+(?!\S) | \s+ : if >1 space before a non-ws char, keep last space for next token */
        if (p - pos > len0 && p < plen &&
            !bpe_match_added_at(prompt, p, plen, added, n_added, first_byte, NULL, NULL)) {
            /* Backtrack 1 ASCII space if the last ws char was a single-byte space */
            if (prompt[p - 1u] == ' ') p--;
        }
        return p;
    }

    return pos + len0;
}

static int bpe_encode_impl(const char *tokenizer_json_path,
                           const char *prompt,
                           bool qwen_ws_nl_regex,
                           bool allow_special,
                           bool emit_eos_if_empty,
                           int32_t *out_ids,
                           uint32_t max_ids,
                           uint32_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!prompt || !out_count || (!out_ids && max_ids > 0u)) return Q4_IMG_ERR_ARG;
    if (max_ids == 0u && emit_eos_if_empty) return Q4_IMG_ERR_ARG;

    /* Fail closed when tokenizer.json path is missing (#100): never feed raw UTF-8 bytes */
    if (!tokenizer_json_path || !tokenizer_json_path[0]) {
        return Q4_IMG_ERR_ARG;
    }

    pthread_mutex_lock(&g_bpe_cache.mu);
    int lrc = ming_bpe_ensure_loaded(tokenizer_json_path);
    if (lrc != Q4_IMG_OK) {
        pthread_mutex_unlock(&g_bpe_cache.mu);
        return lrc;
    }
    const str_u32_map_t *vocab_p    = &g_bpe_cache.vocab;
    const str_u32_map_t *merges_p   = &g_bpe_cache.merges;
    const added_tok_t   *added      = allow_special ? g_bpe_cache.added : NULL;
    const uint32_t       n_added    = allow_special ? g_bpe_cache.n_added : 0u;
    const uint8_t       *first_byte = g_bpe_cache.added_first_byte;

    /* Byte-level pre-split + optional special-token match + greedy lowest-rank BPE merge */
    const size_t plen = strlen(prompt);
    uint32_t out_n = 0u;
    size_t pos = 0u;
    while (pos < plen && out_n < max_ids) {
        /* 0. Check all added special tokens when allow_special is enabled */
        int32_t matched_special_id  = -1;
        size_t  matched_special_len = 0u;
        if (allow_special &&
            bpe_match_added_at(prompt, pos, plen, added, n_added, first_byte,
                               &matched_special_id, &matched_special_len)) {
            out_ids[out_n++] = matched_special_id;
            pos += matched_special_len;
            continue;
        }

        /* 1. Exact Bailing / Qwen2 / GPT-4 pre-split regex (groups punctuation runs!) */
        const size_t seg_start = pos;
        pos = bpe_next_segment_end(prompt, pos, plen, qwen_ws_nl_regex,
                                   added, n_added, first_byte);
        if (pos <= seg_start) pos = seg_start + 1u;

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
    if (out_n == 0u && emit_eos_if_empty && max_ids > 0u) {
        out_ids[out_n++] = qwen_ws_nl_regex ? Q4_IMG_QWEN3_EOS_TOKEN_ID : 156895;
    }
    *out_count = out_n;
    return Q4_IMG_OK;
}

int q4_img_bpe_encode_segment(const char *tokenizer_json_path,
                              const char *text,
                              bool qwen_ws_nl_regex,
                              bool allow_special,
                              int32_t *out_ids,
                              uint32_t max_ids,
                              uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, text, qwen_ws_nl_regex,
                           allow_special, false, out_ids, max_ids, out_count);
}

int q4_img_bpe_encode_ex(const char *tokenizer_json_path,
                         const char *prompt,
                         bool qwen_ws_nl_regex,
                         int32_t *out_ids,
                         uint32_t max_ids,
                         uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, prompt, qwen_ws_nl_regex,
                           true, true, out_ids, max_ids, out_count);
}

int q4_img_ming_bpe_encode(const char *tokenizer_json_path,
                           const char *prompt,
                           int32_t *out_ids,
                           uint32_t max_ids,
                           uint32_t *out_count) {
    return bpe_encode_impl(tokenizer_json_path, prompt, false,
                           true, true, out_ids, max_ids, out_count);
}

/* Exact upstream BailingMM2 chat template (processing_bailingmm2.py:57-61, 380-415):
 *   <role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>
 *   <role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>
 * Passes through verbatim if prompt is already wrapped with "<role>". */
int q4_img_ming_format_chat_prompt(const char *prompt, char *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return Q4_IMG_ERR_ARG;
    const char *p = prompt ? prompt : "";
    if (strncmp(p, "<role>", 6u) == 0) {
        const size_t len = strlen(p);
        if (len + 1u > out_cap) return Q4_IMG_ERR_ARG;
        memcpy(out_buf, p, len + 1u);
        return Q4_IMG_OK;
    }
    static const char k_prefix[] =
        "<role>SYSTEM</role>"
        "\xe4\xbd\xa0\xe6\x98\xaf\xe4\xb8\x80\xe4\xb8\xaa\xe5\x8f\x8b\xe5\xa5\xbd\xe7\x9a\x84"
        "AI\xe5\x8a\xa9\xe6\x89\x8b\xe3\x80\x82"
        "\n\ndetailed thinking off<|role_end|><role>HUMAN</role>";
    static const char k_suffix[] = "<|role_end|><role>ASSISTANT</role>";
    const int n = snprintf(out_buf, out_cap, "%s%s%s", k_prefix, p, k_suffix);
    if (n < 0 || (size_t)n >= out_cap) return Q4_IMG_ERR_ARG;
    return Q4_IMG_OK;
}

/* Exact upstream get_t_scale_rope_index (modeling_bailing_moe_v2.py:413-432) for T2I:
 *   image_grid_thw = [[1, 2, 2*n_queries]], spatial_merge_size = 2 -> llm_grid = (1, 1, n_queries).
 *   - Prompt tokens [0..n_prompt-1] (+ optional <image> at n_prompt): t = h = w = pos.
 *   - Query token k in [0..n_queries-1] at q_start + k:
 *       t = q_start, h = q_start, w = q_start + k - ((n_queries - 1) / 2)
 *     (for n_queries=256 with <image>, q_start = n_prompt + 1 -> w = n_prompt - 126 + k!). */
void q4_img_ming_build_t_scale_pos_ids(uint32_t n_prompt,
                                       uint32_t n_queries,
                                       bool has_img_delim,
                                       float *out_pos_thw) {
    if (!out_pos_thw) return;
    const uint32_t q_start = n_prompt + (has_img_delim ? 1u : 0u);
    for (uint32_t i = 0u; i < q_start; i++) {
        const float pf = (float)i;
        out_pos_thw[(size_t)i * 3u + 0u] = pf;
        out_pos_thw[(size_t)i * 3u + 1u] = pf;
        out_pos_thw[(size_t)i * 3u + 2u] = pf;
    }
    const int32_t half_w = (n_queries > 0u) ? (int32_t)((n_queries - 1u) / 2u) : 0;
    const float tf = (float)q_start;
    for (uint32_t k = 0u; k < n_queries; k++) {
        const size_t idx = (size_t)(q_start + k);
        const int32_t wi = (int32_t)q_start + (int32_t)k - half_w;
        out_pos_thw[idx * 3u + 0u] = tf;
        out_pos_thw[idx * 3u + 1u] = tf;
        out_pos_thw[idx * 3u + 2u] = (float)wi;
    }
}

/* Precompute 3D video_rope cos/sin table [n_tok, max_f] ONCE across all 20 MLLM layers! */
static void te_build_video_rope_table(const float *pos_thw,
                                      uint32_t n_tok,
                                      uint32_t rot_dim,
                                      float rope_theta,
                                      float *cos_out,
                                      float *sin_out) {
    const uint32_t half_r  = rot_dim / 2u;
    const uint32_t t_dims  = half_r / 4u;
    const uint32_t hw_dims = half_r - t_dims;
    const double   log_th  = log((double)rope_theta);
    const uint32_t max_f   = (half_r <= 64u) ? half_r : 64u;
    double inv_freq[64];
    for (uint32_t j = 0u; j < max_f; j++) {
        inv_freq[j] = exp(-log_th * ((double)(2u * j) / (double)rot_dim));
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        const double pt = (double)pos_thw[(size_t)t * 3u + 0u];
        const double ph = (double)pos_thw[(size_t)t * 3u + 1u];
        const double pw = (double)pos_thw[(size_t)t * 3u + 2u];
        float *cr = cos_out + (size_t)t * max_f;
        float *sr = sin_out + (size_t)t * max_f;
        for (uint32_t j = 0u; j < max_f; j++) {
            const double p_axis = (j < hw_dims) ? (((j & 1u) == 0u) ? ph : pw) : pt;
            const double ang = p_axis * inv_freq[j];
            cr[j] = (float)cos(ang);
            sr[j] = (float)sin(ang);
        }
    }
}

typedef struct te_vrope_apply_job {
    float       *x;
    const float *cos_tab;
    const float *sin_tab;
    uint32_t     n_tok;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     half_r;
    uint32_t     max_f;
} te_vrope_apply_job_t;

static void te_vrope_apply_worker(void *arg, uint32_t tid, uint32_t nt) {
    const te_vrope_apply_job_t *j = (const te_vrope_apply_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    for (uint32_t t = t0; t < t1; t++) {
        const float *cr = j->cos_tab + (size_t)t * j->max_f;
        const float *sr = j->sin_tab + (size_t)t * j->max_f;
        for (uint32_t h = 0u; h < j->n_heads; h++) {
            float *vec = j->x + ((size_t)t * j->n_heads + h) * j->head_dim;
            for (uint32_t k = 0u; k < j->max_f; k++) {
                const float x0 = vec[k];
                const float x1 = vec[k + j->half_r];
                vec[k]             = x0 * cr[k] - x1 * sr[k];
                vec[k + j->half_r] = x1 * cr[k] + x0 * sr[k];
            }
        }
    }
}

static void te_apply_video_rope_table(float *x,
                                      const float *cos_tab,
                                      const float *sin_tab,
                                      uint32_t n_tok,
                                      uint32_t n_heads,
                                      uint32_t head_dim,
                                      uint32_t rot_dim) {
    const uint32_t half_r = rot_dim / 2u;
    const uint32_t max_f  = (half_r <= 64u) ? half_r : 64u;
    te_vrope_apply_job_t job = { x, cos_tab, sin_tab, n_tok, n_heads, head_dim, half_r, max_f };
    q4_img_parallel_run((n_tok >= 32u) ? 8u : 1u, te_vrope_apply_worker, &job);
}

/* Exact upstream video_rope 3D mRoPE (modeling_bailing_moe_v2.py:279-320):
 *   rot_dim = 64 (half = 32), mrope_section = [8, 12, 12] -> [24 (interleaved h/w), 8 (t)]:
 *   - Even j in {0, 2, ..., 22} (12 dims): h position (pos_thw[t*3 + 1])
 *   - Odd  j in {1, 3, ..., 23} (12 dims): w position (pos_thw[t*3 + 2])
 *   - j in {24..31}             ( 8 dims): t position (pos_thw[t*3 + 0])
 *   Applies NeoX half-rotation to x[0..rot_dim-1], preserving x[rot_dim..head_dim-1]. */
void q4_img_apply_ming_video_rope_partial(float *x,
                                          const float *pos_thw,
                                          uint32_t n_tok,
                                          uint32_t n_heads,
                                          uint32_t head_dim,
                                          uint32_t rot_dim,
                                          float rope_theta) {
    if (!x || !pos_thw || n_tok == 0u || n_heads == 0u ||
        rot_dim == 0u || rot_dim > head_dim || (rot_dim & 1u) != 0u || rope_theta <= 1.0f) {
        return;
    }
    const uint32_t half_r = rot_dim / 2u;
    const uint32_t max_f  = (half_r <= 64u) ? half_r : 64u;
    float *ctab = (float *)malloc((size_t)n_tok * max_f * sizeof(float));
    float *stab = (float *)malloc((size_t)n_tok * max_f * sizeof(float));
    if (ctab && stab) {
        te_build_video_rope_table(pos_thw, n_tok, rot_dim, rope_theta, ctab, stab);
        te_apply_video_rope_table(x, ctab, stab, n_tok, n_heads, head_dim, rot_dim);
        free(ctab);
        free(stab);
        return;
    }
    free(ctab);
    free(stab);
    const uint32_t t_dims  = half_r / 4u;
    const uint32_t hw_dims = half_r - t_dims;
    const double   log_th  = log((double)rope_theta);
    double inv_freq[64];
    for (uint32_t j = 0u; j < max_f; j++) {
        inv_freq[j] = exp(-log_th * ((double)(2u * j) / (double)rot_dim));
    }
    for (uint32_t t = 0u; t < n_tok; t++) {
        const double pt = (double)pos_thw[(size_t)t * 3u + 0u];
        const double ph = (double)pos_thw[(size_t)t * 3u + 1u];
        const double pw = (double)pos_thw[(size_t)t * 3u + 2u];
        float c_row[64], s_row[64];
        for (uint32_t j = 0u; j < max_f; j++) {
            const double p_axis = (j < hw_dims) ? (((j & 1u) == 0u) ? ph : pw) : pt;
            const double ang = p_axis * inv_freq[j];
            c_row[j] = (float)cos(ang);
            s_row[j] = (float)sin(ang);
        }
        for (uint32_t h = 0u; h < n_heads; h++) {
            float *vec = x + ((size_t)t * n_heads + h) * head_dim;
            for (uint32_t j = 0u; j < max_f; j++) {
                const float x0 = vec[j];
                const float x1 = vec[j + half_r];
                vec[j]          = x0 * c_row[j] - x1 * s_row[j];
                vec[j + half_r] = x1 * c_row[j] + x0 * s_row[j];
            }
        }
    }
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
    /* Sparse MoE L1..19 (MultiRouter: text mlp.gate + visual mlp.image_gate!) */
    uint32_t router_bias;     /* role=73 [+2] mlp.gate.expert_bias */
    uint32_t router_w;        /* role=73 [+3] mlp.gate.weight */
    uint32_t img_router_bias; /* role=73 [+4] mlp.image_gate.expert_bias */
    uint32_t img_router_w;    /* role=73 [+5] mlp.image_gate.weight */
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
        if (td->role_id == (uint32_t)Q4_IMG_ROLE_TE_VISION) continue;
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
                if (r73_cnt[b] == 2u) ml->router_bias     = i;
                if (r73_cnt[b] == 3u) ml->router_w        = i;
                if (r73_cnt[b] == 4u) ml->img_router_bias = i;
                if (r73_cnt[b] == 5u) ml->img_router_w    = i;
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
        uint32_t pre_ids[12];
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
            pre_ids[n_pre++] = ml->img_router_bias;
            pre_ids[n_pre++] = ml->img_router_w;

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

/* Upstream BailingMoeV2 MultiRouter dispatch (modeling_bailing_moe_v2.py:754-815):
 *   - is_img_tok[t] == false -> text router (mlp.gate.weight + mlp.gate.expert_bias)
 *   - is_img_tok[t] == true  -> image router (mlp.image_gate.weight + mlp.image_gate.expert_bias)
 * Uses fast contiguous GEMMs for the common [text_prefix..., image_suffix...] layout! */
void q4_img_ming_route_tokens(const float *h_buf,
                              const bool *is_img_tok,
                              const float *txt_w,
                              const float *txt_bias,
                              const float *img_w,
                              const float *img_bias,
                              uint32_t n_tok,
                              uint32_t dim,
                              uint16_t *out_eidx,
                              float *out_ew) {
    if (!h_buf || !txt_w || !txt_bias || !out_eidx || !out_ew || n_tok == 0u || dim == 0u) {
        return;
    }
    const bool have_img = (is_img_tok != NULL && img_w != NULL && img_bias != NULL);

    /* Fast path: check if tokens form a single contiguous [text][image] split */
    uint32_t n_txt = n_tok;
    bool simple_split = true;
    if (have_img) {
        bool seen_img = false;
        n_txt = 0u;
        for (uint32_t t = 0u; t < n_tok; t++) {
            if (is_img_tok[t]) {
                seen_img = true;
            } else {
                if (seen_img) { simple_split = false; break; }
                n_txt++;
            }
        }
    }

    float *rlogits = (float *)malloc((size_t)n_tok * MING_TE_NUM_EXPERTS * sizeof(float));
    if (!rlogits) return;

    if (!have_img || n_txt == n_tok) {
        q4_img_gemm_f32_mt(h_buf, txt_w, NULL, rlogits, n_tok, MING_TE_NUM_EXPERTS, dim, MING_TE_NUM_EXPERTS, false);
        for (uint32_t t = 0u; t < n_tok; t++) {
            bailing_route_from_logits(rlogits + (size_t)t * MING_TE_NUM_EXPERTS, txt_bias,
                                      out_eidx + (size_t)t * MING_TE_TOP_K,
                                      out_ew   + (size_t)t * MING_TE_TOP_K);
        }
    } else if (simple_split) {
        if (n_txt > 0u) {
            q4_img_gemm_f32_mt(h_buf, txt_w, NULL, rlogits, n_txt, MING_TE_NUM_EXPERTS, dim, MING_TE_NUM_EXPERTS, false);
            for (uint32_t t = 0u; t < n_txt; t++) {
                bailing_route_from_logits(rlogits + (size_t)t * MING_TE_NUM_EXPERTS, txt_bias,
                                          out_eidx + (size_t)t * MING_TE_TOP_K,
                                          out_ew   + (size_t)t * MING_TE_TOP_K);
            }
        }
        const uint32_t n_img = n_tok - n_txt;
        if (n_img > 0u) {
            q4_img_gemm_f32_mt(h_buf + (size_t)n_txt * dim, img_w, NULL,
                               rlogits + (size_t)n_txt * MING_TE_NUM_EXPERTS,
                               n_img, MING_TE_NUM_EXPERTS, dim, MING_TE_NUM_EXPERTS, false);
            for (uint32_t t = n_txt; t < n_tok; t++) {
                bailing_route_from_logits(rlogits + (size_t)t * MING_TE_NUM_EXPERTS, img_bias,
                                          out_eidx + (size_t)t * MING_TE_TOP_K,
                                          out_ew   + (size_t)t * MING_TE_TOP_K);
            }
        }
    } else {
        /* General interleaved text/image mask (e.g. reference image patches + text + query tokens) */
        for (uint32_t t = 0u; t < n_tok; t++) {
            const float *w = is_img_tok[t] ? img_w    : txt_w;
            const float *b = is_img_tok[t] ? img_bias : txt_bias;
            q4_img_gemm_f32_mt(h_buf + (size_t)t * dim, w, NULL,
                               rlogits + (size_t)t * MING_TE_NUM_EXPERTS,
                               1u, MING_TE_NUM_EXPERTS, dim, MING_TE_NUM_EXPERTS, false);
            bailing_route_from_logits(rlogits + (size_t)t * MING_TE_NUM_EXPERTS, b,
                                      out_eidx + (size_t)t * MING_TE_TOP_K,
                                      out_ew   + (size_t)t * MING_TE_TOP_K);
        }
    }
    free(rlogits);
}

/* =========================================================================
 * 3b. Optional Stage-1 Qwen2_5_VisionTransformer + linear_proj (v3.1)
 *     Auto-detected via Q4_IMG_ROLE_TE_VISION (77) tensors; 0 B overhead when absent.
 * ========================================================================= */

#define MING_VIS_MAX_DEPTH     64u
#define MING_VIS_NORM_EPS      1e-6f
#define MING_VIS_ROPE_THETA    10000.0
#define MING_VIS_MERGE_SIZE    2u
#define MING_VIS_DEFAULT_MAXPX (512u * 512u)

typedef struct ming_vis_blk_idx {
    uint32_t attn_proj_b;
    uint32_t attn_proj_w;
    uint32_t attn_qkv_b;
    uint32_t attn_qkv_w;
    uint32_t mlp_down_b;
    uint32_t mlp_down_w;
    uint32_t mlp_gate_b;
    uint32_t mlp_gate_w;
    uint32_t mlp_up_b;
    uint32_t mlp_up_w;
    uint32_t norm1_w;
    uint32_t norm2_w;
} ming_vis_blk_idx_t;

typedef struct ming_vis_plan {
    bool     has_vision;
    bool     has_linear_proj;
    bool     lp_two_layer;
    uint32_t depth;
    uint32_t embed_dim;
    uint32_t mlp_dim;
    uint32_t merger_hid;
    uint32_t out_dim;
    uint32_t lp_hid;
    uint32_t llm_dim;
    uint32_t patch_size;
    uint32_t patch_in_dim;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t window_size;
    /* Global vision tensors (role=77, blk=-1) */
    uint32_t patch_b;
    uint32_t patch_w;
    uint32_t merger_ln_w;
    uint32_t merger_mlp0_b;
    uint32_t merger_mlp0_w;
    uint32_t merger_mlp2_b;
    uint32_t merger_mlp2_w;
    /* Optional linear_proj tensors (role=76, blk=-1) */
    uint32_t lp0_b;
    uint32_t lp0_w;
    uint32_t lp2_b;
    uint32_t lp2_w;
    /* Per-block vision tensors (role=77, blk=0..depth-1) */
    ming_vis_blk_idx_t blk[MING_VIS_MAX_DEPTH];
} ming_vis_plan_t;

static bool vis_td_is_1d(const q4_img_tensor_desc_t *td, uint32_t n) {
    if (!td || n == 0u) return false;
    return (td->dims[0] == n && td->dims[1] == 0u && td->dims[2] == 0u && td->dims[3] == 0u);
}

static bool vis_td_is_2d(const q4_img_tensor_desc_t *td, uint32_t rows, uint32_t cols) {
    if (!td || rows == 0u || cols == 0u) return false;
    return (td->dims[0] == rows && td->dims[1] == cols && td->dims[2] == 0u && td->dims[3] == 0u);
}

static uint32_t vis_infer_head_dim(uint32_t embed_dim) {
    /* Official Qwen2.5-VL ViT: embed_dim=1280, n_heads=16, head_dim=80 */
    if (embed_dim % 80u == 0u) return 80u;
    if (embed_dim % 64u == 0u) return 64u;
    if (embed_dim % 32u == 0u) return 32u;
    if (embed_dim % 16u == 0u) return 16u;
    if (embed_dim % 8u  == 0u) return 8u;
    if (embed_dim % 4u  == 0u) return 4u;
    return embed_dim;
}

static uint32_t vis_isqrt_u32(uint32_t x) {
    uint32_t r = (uint32_t)sqrt((double)x + 0.5);
    return (r * r == x) ? r : 0u;
}

static bool parse_ming_vision_plan(const q4_img_file_t *f, ming_vis_plan_t *vp) {
    memset(vp, 0, sizeof(*vp));
    vp->patch_b       = UINT32_MAX;
    vp->patch_w       = UINT32_MAX;
    vp->merger_ln_w   = UINT32_MAX;
    vp->merger_mlp0_b = UINT32_MAX;
    vp->merger_mlp0_w = UINT32_MAX;
    vp->merger_mlp2_b = UINT32_MAX;
    vp->merger_mlp2_w = UINT32_MAX;
    vp->lp0_b         = UINT32_MAX;
    vp->lp0_w         = UINT32_MAX;
    vp->lp2_b         = UINT32_MAX;
    vp->lp2_w         = UINT32_MAX;

    if (!f || f->hdr.arch_id != (uint32_t)Q4_IMG_ARCH_MING_BAILING_TE || f->tensor_count == 0u) {
        return false;
    }

    uint32_t vg_idx[16];
    uint32_t vg_cnt = 0u;
    uint32_t vb_idx[MING_VIS_MAX_DEPTH][16];
    uint32_t vb_cnt[MING_VIS_MAX_DEPTH];
    memset(vb_cnt, 0, sizeof(vb_cnt));
    uint32_t max_b_plus1 = 0u;

    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->role_id != (uint32_t)Q4_IMG_ROLE_TE_VISION) continue;
        if (td->block_id < 0) {
            if (vg_cnt >= 16u) return false;
            vg_idx[vg_cnt++] = i;
        } else {
            const uint32_t b = (uint32_t)td->block_id;
            if (b >= MING_VIS_MAX_DEPTH || vb_cnt[b] >= 16u) return false;
            vb_idx[b][vb_cnt[b]++] = i;
            if (b + 1u > max_b_plus1) max_b_plus1 = b + 1u;
        }
    }
    if (vg_cnt < 4u || max_b_plus1 == 0u) return false;

    /* 1. Parse canonical alphabetical role=77 globals:
     *    merger.ln_q.weight [D_v], merger.mlp.0.{bias?,weight} [M_m, 4*D_v],
     *    merger.mlp.2.{bias?,weight} [D_out, M_m], patch_embed.proj.{bias?,weight} [D_v, 6, P, P] or [D_v, 6*P*P]. */
    uint32_t k = 0u;
    const q4_img_tensor_desc_t *td_ln = &f->tensors[vg_idx[k]];
    if (td_ln->dims[0] == 0u || td_ln->dims[1] != 0u) return false;
    const uint32_t D_v = td_ln->dims[0];
    if ((D_v % 4u) != 0u) return false;
    vp->merger_ln_w = vg_idx[k++];
    vp->embed_dim   = D_v;

    if (k >= vg_cnt) return false;
    const uint32_t merge_in = 4u * D_v;
    if (f->tensors[vg_idx[k]].dims[1] == 0u) {
        vp->merger_mlp0_b = vg_idx[k++];
    }
    if (k >= vg_cnt) return false;
    {
        const q4_img_tensor_desc_t *tm0 = &f->tensors[vg_idx[k]];
        if (tm0->dims[0] == 0u || tm0->dims[1] != merge_in || tm0->dims[2] != 0u) return false;
        if (vp->merger_mlp0_b != UINT32_MAX && !vis_td_is_1d(&f->tensors[vp->merger_mlp0_b], tm0->dims[0])) {
            return false;
        }
        vp->merger_hid    = tm0->dims[0];
        vp->merger_mlp0_w = vg_idx[k++];
    }

    if (k >= vg_cnt) return false;
    if (f->tensors[vg_idx[k]].dims[1] == 0u) {
        vp->merger_mlp2_b = vg_idx[k++];
    }
    if (k >= vg_cnt) return false;
    {
        const q4_img_tensor_desc_t *tm2 = &f->tensors[vg_idx[k]];
        if (tm2->dims[0] == 0u || tm2->dims[1] != vp->merger_hid || tm2->dims[2] != 0u) return false;
        if (vp->merger_mlp2_b != UINT32_MAX && !vis_td_is_1d(&f->tensors[vp->merger_mlp2_b], tm2->dims[0])) {
            return false;
        }
        vp->out_dim       = tm2->dims[0];
        vp->merger_mlp2_w = vg_idx[k++];
    }

    if (k >= vg_cnt) return false;
    if (vis_td_is_1d(&f->tensors[vg_idx[k]], D_v)) {
        vp->patch_b = vg_idx[k++];
    }
    if (k != vg_cnt - 1u) return false;
    {
        const q4_img_tensor_desc_t *tp = &f->tensors[vg_idx[k]];
        if (tp->dims[0] != D_v) return false;
        if (tp->dims[1] == 6u && tp->dims[2] > 0u && tp->dims[2] == tp->dims[3]) {
            vp->patch_size   = tp->dims[2];
            vp->patch_in_dim = 6u * vp->patch_size * vp->patch_size;
        } else if (tp->dims[2] == 0u && tp->dims[3] == 0u && (tp->dims[1] % 6u) == 0u) {
            const uint32_t p = vis_isqrt_u32(tp->dims[1] / 6u);
            if (p == 0u) return false;
            vp->patch_size   = p;
            vp->patch_in_dim = tp->dims[1];
        } else {
            return false;
        }
        vp->patch_w = vg_idx[k];
    }

    /* 2. Parse canonical alphabetical Qwen2_5_VLVisionBlock tensors (blk=0..depth-1):
     *    attn.proj.{b?,w}, attn.qkv.{b?,w}, mlp.down_proj.{b?,w},
     *    mlp.gate_proj.{b?,w}, mlp.up_proj.{b?,w}, norm1.w, norm2.w */
    vp->depth = max_b_plus1;
    uint32_t D_mlp = 0u;
    for (uint32_t b = 0u; b < vp->depth; b++) {
        const uint32_t cnt = vb_cnt[b];
        if (cnt < 7u) return false;
        ming_vis_blk_idx_t *bi = &vp->blk[b];
        bi->attn_proj_b = bi->attn_qkv_b = bi->mlp_down_b = bi->mlp_gate_b = bi->mlp_up_b = UINT32_MAX;
        uint32_t j = 0u;

        /* attn.proj */
        if (j < cnt && vis_td_is_1d(&f->tensors[vb_idx[b][j]], D_v)) bi->attn_proj_b = vb_idx[b][j++];
        if (j >= cnt || !vis_td_is_2d(&f->tensors[vb_idx[b][j]], D_v, D_v)) return false;
        bi->attn_proj_w = vb_idx[b][j++];

        /* attn.qkv */
        if (j < cnt && vis_td_is_1d(&f->tensors[vb_idx[b][j]], 3u * D_v)) bi->attn_qkv_b = vb_idx[b][j++];
        if (j >= cnt || !vis_td_is_2d(&f->tensors[vb_idx[b][j]], 3u * D_v, D_v)) return false;
        bi->attn_qkv_w = vb_idx[b][j++];

        /* mlp.down_proj */
        if (j < cnt && vis_td_is_1d(&f->tensors[vb_idx[b][j]], D_v)) bi->mlp_down_b = vb_idx[b][j++];
        if (j >= cnt || f->tensors[vb_idx[b][j]].dims[0] != D_v ||
            f->tensors[vb_idx[b][j]].dims[1] == 0u || f->tensors[vb_idx[b][j]].dims[2] != 0u) {
            return false;
        }
        const uint32_t bm = f->tensors[vb_idx[b][j]].dims[1];
        if (b == 0u) D_mlp = bm;
        else if (bm != D_mlp) return false;
        bi->mlp_down_w = vb_idx[b][j++];

        /* mlp.gate_proj */
        if (j < cnt && vis_td_is_1d(&f->tensors[vb_idx[b][j]], D_mlp)) bi->mlp_gate_b = vb_idx[b][j++];
        if (j >= cnt || !vis_td_is_2d(&f->tensors[vb_idx[b][j]], D_mlp, D_v)) return false;
        bi->mlp_gate_w = vb_idx[b][j++];

        /* mlp.up_proj */
        if (j < cnt && vis_td_is_1d(&f->tensors[vb_idx[b][j]], D_mlp)) bi->mlp_up_b = vb_idx[b][j++];
        if (j >= cnt || !vis_td_is_2d(&f->tensors[vb_idx[b][j]], D_mlp, D_v)) return false;
        bi->mlp_up_w = vb_idx[b][j++];

        /* norm1.weight, norm2.weight */
        if (j + 2u != cnt ||
            !vis_td_is_1d(&f->tensors[vb_idx[b][j]], D_v) ||
            !vis_td_is_1d(&f->tensors[vb_idx[b][j + 1u]], D_v)) {
            return false;
        }
        bi->norm1_w = vb_idx[b][j++];
        bi->norm2_w = vb_idx[b][j++];
    }

    vp->mlp_dim     = D_mlp;
    vp->head_dim    = vis_infer_head_dim(D_v);
    vp->n_heads     = D_v / vp->head_dim;
    vp->window_size = (vp->patch_size >= 14u) ? (vp->patch_size * MING_VIS_MERGE_SIZE * 4u)
                                              : (vp->patch_size * MING_VIS_MERGE_SIZE * 2u);
    vp->llm_dim     = vp->out_dim;

    /* 3. Auto-discover optional linear_proj (role=76 Q4_IMG_ROLE_TE_CONNECTOR, blk=-1):
     *    In full ming_bailing_te packs, indices 4..7 are linear_proj.{0,2}.{bias,weight}
     *    between connector.model.norm (idx 3) and projector.proj_directvlm.0 (idx 8). */
    uint32_t c_idx[32];
    uint32_t c_cnt = 0u;
    for (uint32_t i = 0u; i < f->tensor_count; i++) {
        const q4_img_tensor_desc_t *td = &f->tensors[i];
        if (td->block_id == -1 && td->role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR) {
            if (c_cnt < 32u) c_idx[c_cnt++] = i;
        }
    }

    /* Try exact canonical 16-global full TE pack slot [4..7] first */
    if (f->tensor_count >= 16u &&
        f->tensors[4].block_id == -1 && f->tensors[4].role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR &&
        f->tensors[5].block_id == -1 && f->tensors[5].role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR &&
        f->tensors[6].block_id == -1 && f->tensors[6].role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR &&
        f->tensors[7].block_id == -1 && f->tensors[7].role_id == (uint32_t)Q4_IMG_ROLE_TE_CONNECTOR &&
        f->tensors[5].dims[1] == vp->out_dim &&
        f->tensors[5].dims[0] > 0u &&
        vis_td_is_1d(&f->tensors[4], f->tensors[5].dims[0]) &&
        f->tensors[7].dims[1] == f->tensors[5].dims[0] &&
        f->tensors[7].dims[0] == MING_TE_DIM &&
        vis_td_is_1d(&f->tensors[6], MING_TE_DIM)) {
        vp->has_linear_proj = true;
        vp->lp_two_layer    = true;
        vp->lp0_b           = 4u;
        vp->lp0_w           = 5u;
        vp->lp2_b           = 6u;
        vp->lp2_w           = 7u;
        vp->lp_hid          = f->tensors[5].dims[0];
        vp->llm_dim         = MING_TE_DIM;
    } else if (c_cnt > 0u) {
        /* General scan among role=76 blk=-1 tensors (supports compact synthetic packs & 1/2-layer linear_proj) */
        for (uint32_t ci = 0u; ci < c_cnt; ci++) {
            const q4_img_tensor_desc_t *td = &f->tensors[c_idx[ci]];
            /* Skip known non-linear_proj globals if present */
            if (td->dims[0] == 151936u && td->dims[1] == MING_CONN_DIM) continue; /* connector.embed_tokens */
            if (td->dims[0] == 3u * MING_TE_DIM && td->dims[1] == 0u) continue;   /* proj_directvlm.0 */
            if (td->dims[1] == 3u * MING_TE_DIM) continue;                        /* proj_directvlm.1 */
            if (td->dims[0] == MING_TE_N_QUERIES && td->dims[1] == MING_TE_DIM) continue; /* query_tokens */
            if (td->dims[1] == vp->out_dim && td->dims[0] > 0u && td->dims[2] == 0u) {
                const uint32_t lh = td->dims[0];
                uint32_t b0 = UINT32_MAX;
                if (ci > 0u && vis_td_is_1d(&f->tensors[c_idx[ci - 1u]], lh)) {
                    b0 = c_idx[ci - 1u];
                }
                vp->lp0_b = b0;
                vp->lp0_w = c_idx[ci];
                vp->lp_hid = lh;
                vp->has_linear_proj = true;
                vp->lp_two_layer    = false;
                vp->llm_dim         = lh;

                /* Check if followed by linear_proj.2.{bias?,weight} */
                uint32_t nxt = ci + 1u;
                uint32_t b2  = UINT32_MAX;
                if (nxt < c_cnt && f->tensors[c_idx[nxt]].dims[1] == 0u && f->tensors[c_idx[nxt]].dims[0] > 0u) {
                    b2 = c_idx[nxt++];
                }
                if (nxt < c_cnt && f->tensors[c_idx[nxt]].dims[1] == lh &&
                    f->tensors[c_idx[nxt]].dims[0] > 0u && f->tensors[c_idx[nxt]].dims[2] == 0u) {
                    if (b2 == UINT32_MAX || vis_td_is_1d(&f->tensors[b2], f->tensors[c_idx[nxt]].dims[0])) {
                        vp->lp2_b        = b2;
                        vp->lp2_w        = c_idx[nxt];
                        vp->lp_two_layer = true;
                        vp->llm_dim      = f->tensors[c_idx[nxt]].dims[0];
                    }
                }
                break;
            }
        }
    }

    vp->has_vision = true;
    return true;
}

bool q4_img_ming_te_has_vision(const q4_img_file_t *te_file) {
    ming_vis_plan_t vp;
    return parse_ming_vision_plan(te_file, &vp);
}

int q4_img_ming_te_inspect_vision(const q4_img_file_t *te_file,
                                  q4_img_ming_vision_info_t *out_info) {
    if (!out_info) return Q4_IMG_ERR_ARG;
    memset(out_info, 0, sizeof(*out_info));
    if (!te_file) return Q4_IMG_ERR_ARG;
    ming_vis_plan_t vp;
    if (!parse_ming_vision_plan(te_file, &vp)) {
        return Q4_IMG_OK;
    }
    out_info->has_vision         = true;
    out_info->has_linear_proj    = vp.has_linear_proj;
    out_info->depth              = vp.depth;
    out_info->embed_dim          = vp.embed_dim;
    out_info->mlp_dim            = vp.mlp_dim;
    out_info->out_dim            = vp.out_dim;
    out_info->llm_dim            = vp.llm_dim;
    out_info->patch_size         = vp.patch_size;
    out_info->spatial_merge_size = MING_VIS_MERGE_SIZE;
    out_info->window_size        = vp.window_size;
    return Q4_IMG_OK;
}

static float te_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

static int vis_linear_exec(q4_img_fastrpc_t *rpc,
                           const q4_img_file_t *f,
                           uint32_t w_idx,
                           uint32_t b_idx,
                           uint32_t force_k,
                           const float *X,
                           float *Y,
                           uint32_t M,
                           bool accum,
                           uint64_t *io_pcycles) {
    if (w_idx >= f->tensor_count) return Q4_IMG_ERR_FORMAT;
    q4_img_tensor_desc_t td = f->tensors[w_idx];
    if (force_k > 0u) {
        td.dims[1] = force_k;
        td.dims[2] = 0u;
        td.dims[3] = 0u;
    }
    const uint32_t N = td.dims[0];
    uint8_t *wbuf = (uint8_t *)malloc((size_t)td.byte_size);
    if (!wbuf) return Q4_IMG_ERR_OOM;
    int rc = q4_img_file_read_exact(f, td.file_offset, wbuf, (size_t)td.byte_size);
    if (rc != Q4_IMG_OK) { free(wbuf); return rc; }

    float *bias = NULL;
    if (b_idx != UINT32_MAX) {
        rc = load_bf16_vec(f, b_idx, N, &bias);
        if (rc != Q4_IMG_OK) { free(wbuf); return rc; }
    }
    rc = q4_img_linear_q(rpc, &td, wbuf, 0ULL, false, bias, X, Y, M, N, accum, io_pcycles);
    free(bias);
    free(wbuf);
    return rc;
}

typedef struct vis_rope_job {
    float          *qk;
    const uint32_t *pos_row;
    const uint32_t *pos_col;
    const double   *inv_freq;
    uint32_t        n_tok;
    uint32_t        n_heads;
    uint32_t        head_dim;
    uint32_t        half_d;
    uint32_t        nf;
} vis_rope_job_t;

static void vis_rope_worker(void *arg, uint32_t tid, uint32_t nt) {
    const vis_rope_job_t *j = (const vis_rope_job_t *)arg;
    const uint32_t t0 = (uint32_t)(((uint64_t)j->n_tok * tid) / nt);
    const uint32_t t1 = (uint32_t)(((uint64_t)j->n_tok * (tid + 1u)) / nt);
    for (uint32_t t = t0; t < t1; t++) {
        float c_row[128], s_row[128];
        const double r = (double)j->pos_row[t];
        const double c = (double)j->pos_col[t];
        for (uint32_t k = 0u; k < j->nf; k++) {
            const double ar = r * j->inv_freq[k];
            const double ac = c * j->inv_freq[k];
            c_row[k]         = (float)cos(ar);
            s_row[k]         = (float)sin(ar);
            c_row[j->nf + k] = (float)cos(ac);
            s_row[j->nf + k] = (float)sin(ac);
        }
        for (uint32_t h = 0u; h < j->n_heads; h++) {
            float *v = j->qk + ((size_t)t * j->n_heads + h) * j->head_dim;
            for (uint32_t i = 0u; i < 2u * j->nf; i++) {
                const float x0 = v[i];
                const float x1 = v[i + j->half_d];
                v[i]             = x0 * c_row[i] - x1 * s_row[i];
                v[i + j->half_d] = x1 * c_row[i] + x0 * s_row[i];
            }
        }
    }
}

/* Exact Qwen2.5-VL Vision 2D Rotary Embedding (NeoX half-rotation on [freq_row, freq_col], theta=10000). */
static void vis_apply_rope_2d(float *qk,
                              const uint32_t *pos_row,
                              const uint32_t *pos_col,
                              uint32_t n_tok,
                              uint32_t n_heads,
                              uint32_t head_dim) {
    const uint32_t half_d = head_dim / 2u;
    const uint32_t axis_f = half_d / 2u; /* head_dim / 4 frequencies per axis */
    if (axis_f == 0u || half_d * 2u != head_dim) return;

    double inv_freq[64];
    const uint32_t nf = (axis_f <= 64u) ? axis_f : 64u;
    const double log_th = log(MING_VIS_ROPE_THETA);
    for (uint32_t k = 0u; k < nf; k++) {
        inv_freq[k] = exp(-log_th * ((double)(2u * k) / (double)half_d));
    }
    vis_rope_job_t job = { qk, pos_row, pos_col, inv_freq, n_tok, n_heads, head_dim, half_d, nf };
    q4_img_parallel_run((n_tok >= 32u) ? 8u : 1u, vis_rope_worker, &job);
}

typedef struct vis_attn_job {
    const float    *Q;
    const float    *K;
    const float    *V;
    float          *O;
    const uint32_t *cu_seqlens;
    uint32_t        n_segs;
    uint32_t        n_heads;
    uint32_t        head_dim;
    uint32_t        max_seg;
    float           scale;
    _Atomic int     oom;
} vis_attn_job_t;

static void vis_attn_worker(void *arg, uint32_t tid, uint32_t nt) {
    vis_attn_job_t *j = (vis_attn_job_t *)arg;
    const uint32_t total_jobs = j->n_segs * j->n_heads;
    const uint32_t j0 = (uint32_t)(((uint64_t)total_jobs * tid) / nt);
    const uint32_t j1 = (uint32_t)(((uint64_t)total_jobs * (tid + 1u)) / nt);
    if (j0 >= j1) return;

    float *scores = (float *)malloc((size_t)j->max_seg * sizeof(float));
    if (!scores) { atomic_store_explicit(&j->oom, 1, memory_order_relaxed); return; }
    const uint32_t D = j->n_heads * j->head_dim;

    for (uint32_t idx = j0; idx < j1; idx++) {
        const uint32_t s = idx / j->n_heads;
        const uint32_t h = idx % j->n_heads;
        const uint32_t beg = j->cu_seqlens[s];
        const uint32_t len = j->cu_seqlens[s + 1u] - beg;
        const size_t h_off = (size_t)h * j->head_dim;
        for (uint32_t qi = 0u; qi < len; qi++) {
            const float *qvec = j->Q + (size_t)(beg + qi) * D + h_off;
            float mval = -1e30f;
            for (uint32_t ki = 0u; ki < len; ki++) {
                const float *kvec = j->K + (size_t)(beg + ki) * D + h_off;
                double acc = 0.0;
                for (uint32_t d = 0u; d < j->head_dim; d++) acc += (double)qvec[d] * (double)kvec[d];
                const float sc = (float)acc * j->scale;
                scores[ki] = sc;
                if (sc > mval) mval = sc;
            }
            double sum_e = 0.0;
            for (uint32_t ki = 0u; ki < len; ki++) {
                const float e = expf(scores[ki] - mval);
                scores[ki] = e;
                sum_e += (double)e;
            }
            const float inv = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 0.0f;
            float *ovec = j->O + (size_t)(beg + qi) * D + h_off;
            memset(ovec, 0, (size_t)j->head_dim * sizeof(float));
            for (uint32_t ki = 0u; ki < len; ki++) {
                const float w = scores[ki] * inv;
                const float *vvec = j->V + (size_t)(beg + ki) * D + h_off;
                for (uint32_t d = 0u; d < j->head_dim; d++) ovec[d] += w * vvec[d];
            }
        }
    }
    free(scores);
}

/* Parallel segmented bidirectional multi-head self-attention for Qwen2_5_VisionTransformer
 * (handles both windowed cu_window_seqlens and full-image cu_seqlens cleanly). */
static int vis_segmented_attention(const float *Q,
                                   const float *K,
                                   const float *V,
                                   float *O,
                                   const uint32_t *cu_seqlens,
                                   uint32_t n_segs,
                                   uint32_t n_heads,
                                   uint32_t head_dim) {
    uint32_t max_seg = 0u;
    for (uint32_t s = 0u; s < n_segs; s++) {
        const uint32_t len = cu_seqlens[s + 1u] - cu_seqlens[s];
        if (len > max_seg) max_seg = len;
    }
    if (max_seg == 0u || n_heads == 0u) return Q4_IMG_OK;
    vis_attn_job_t job = {
        Q, K, V, O, cu_seqlens, n_segs, n_heads, head_dim,
        max_seg, 1.0f / sqrtf((float)head_dim), 0
    };
    atomic_init(&job.oom, 0);
    const uint32_t n_tasks = n_segs * n_heads;
    q4_img_parallel_run((n_tasks >= 2u && max_seg >= 16u) ? n_tasks : 1u, vis_attn_worker, &job);
    return atomic_load_explicit(&job.oom, memory_order_relaxed) ? Q4_IMG_ERR_OOM : Q4_IMG_OK;
}

int q4_img_ming_te_encode_vision_rgba(const q4_img_file_t *te_file,
                                      q4_img_fastrpc_t *rpc,
                                      const uint8_t *rgba_u8,
                                      uint32_t img_w,
                                      uint32_t img_h,
                                      uint32_t max_pixels,
                                      float **out_vis_embs,
                                      uint32_t *out_n_vis,
                                      uint32_t *out_grid_h_m,
                                      uint32_t *out_grid_w_m,
                                      uint64_t *io_pcycles) {
    if (out_vis_embs) *out_vis_embs = NULL;
    if (out_n_vis)    *out_n_vis    = 0u;
    if (out_grid_h_m) *out_grid_h_m = 0u;
    if (out_grid_w_m) *out_grid_w_m = 0u;
    if (!te_file || !rgba_u8 || img_w == 0u || img_h == 0u || !out_vis_embs || !out_n_vis) {
        return Q4_IMG_ERR_ARG;
    }

    ming_vis_plan_t vp;
    if (!parse_ming_vision_plan(te_file, &vp)) {
        return Q4_IMG_ERR_FORMAT;
    }

    /* 1. Smart resize to multiples of factor = patch_size * spatial_merge_size */
    const uint32_t P      = vp.patch_size;
    const uint32_t factor = P * MING_VIS_MERGE_SIZE;
    const uint32_t cap_px = (max_pixels > 0u) ? max_pixels : MING_VIS_DEFAULT_MAXPX;
    double scale = 1.0;
    const double cur_px = (double)img_w * (double)img_h;
    if (cur_px > (double)cap_px) {
        scale = sqrt((double)cap_px / cur_px);
    }
    uint32_t rs_h = (uint32_t)((double)img_h * scale + 0.5);
    uint32_t rs_w = (uint32_t)((double)img_w * scale + 0.5);
    rs_h = ((rs_h + factor / 2u) / factor) * factor;
    rs_w = ((rs_w + factor / 2u) / factor) * factor;
    if (rs_h < factor) rs_h = factor;
    if (rs_w < factor) rs_w = factor;

    const uint32_t grid_h   = rs_h / P;
    const uint32_t grid_w   = rs_w / P;
    const uint32_t grid_h_m = grid_h / MING_VIS_MERGE_SIZE;
    const uint32_t grid_w_m = grid_w / MING_VIS_MERGE_SIZE;
    const uint32_t n_merged = grid_h_m * grid_w_m;
    const uint32_t n_patch  = grid_h * grid_w;

    /* 2. Bilinear resize RGBA->RGB + CLIP normalization (mean/std) */
    static const float k_mean[3] = { 0.48145466f, 0.4578275f,  0.40821073f };
    static const float k_std[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
    float *rgb_chw = (float *)malloc((size_t)3u * rs_h * rs_w * sizeof(float));
    if (!rgb_chw) return Q4_IMG_ERR_OOM;

    const size_t sp_rs = (size_t)rs_h * (size_t)rs_w;
    for (uint32_t y = 0u; y < rs_h; y++) {
        const float fy = ((float)y + 0.5f) * ((float)img_h / (float)rs_h) - 0.5f;
        const int32_t y0 = (fy < 0.0f) ? 0 : ((int32_t)fy >= (int32_t)img_h ? (int32_t)img_h - 1 : (int32_t)fy);
        const int32_t y1 = (y0 + 1 < (int32_t)img_h) ? (y0 + 1) : y0;
        const float wy = (fy < 0.0f) ? 0.0f : (fy - (float)y0);
        for (uint32_t x = 0u; x < rs_w; x++) {
            const float fx = ((float)x + 0.5f) * ((float)img_w / (float)rs_w) - 0.5f;
            const int32_t x0 = (fx < 0.0f) ? 0 : ((int32_t)fx >= (int32_t)img_w ? (int32_t)img_w - 1 : (int32_t)fx);
            const int32_t x1 = (x0 + 1 < (int32_t)img_w) ? (x0 + 1) : x0;
            const float wx = (fx < 0.0f) ? 0.0f : (fx - (float)x0);
            const uint8_t *p00 = rgba_u8 + ((size_t)y0 * img_w + (size_t)x0) * 4u;
            const uint8_t *p01 = rgba_u8 + ((size_t)y0 * img_w + (size_t)x1) * 4u;
            const uint8_t *p10 = rgba_u8 + ((size_t)y1 * img_w + (size_t)x0) * 4u;
            const uint8_t *p11 = rgba_u8 + ((size_t)y1 * img_w + (size_t)x1) * 4u;
            const size_t dst_p = (size_t)y * rs_w + x;
            for (uint32_t c = 0u; c < 3u; c++) {
                const float top = (float)p00[c] * (1.0f - wx) + (float)p01[c] * wx;
                const float bot = (float)p10[c] * (1.0f - wx) + (float)p11[c] * wx;
                const float v01 = (top * (1.0f - wy) + bot * wy) * (1.0f / 255.0f);
                rgb_chw[(size_t)c * sp_rs + dst_p] = (v01 - k_mean[c]) / k_std[c];
            }
        }
    }

    /* 3. Exact Qwen2.5-VL 2x2 merge-block patch layout + window permutation */
    const uint32_t win_m = (vp.window_size / factor >= 1u) ? (vp.window_size / factor) : 1u;
    const uint32_t n_wy  = (grid_h_m + win_m - 1u) / win_m;
    const uint32_t n_wx  = (grid_w_m + win_m - 1u) / win_m;
    const uint32_t n_win = n_wy * n_wx;

    uint32_t *win_idx      = (uint32_t *)calloc((size_t)n_merged, sizeof(uint32_t));
    uint32_t *cu_win       = (uint32_t *)calloc((size_t)(n_win + 1u), sizeof(uint32_t));
    uint32_t *pos_row_win  = (uint32_t *)malloc((size_t)n_patch * sizeof(uint32_t));
    uint32_t *pos_col_win  = (uint32_t *)malloc((size_t)n_patch * sizeof(uint32_t));
    float    *patch_vecs   = (float *)malloc((size_t)n_patch * vp.patch_in_dim * sizeof(float));
    if (!win_idx || !cu_win || !pos_row_win || !pos_col_win || !patch_vecs) {
        free(rgb_chw); free(win_idx); free(cu_win); free(pos_row_win); free(pos_col_win); free(patch_vecs);
        return Q4_IMG_ERR_OOM;
    }

    uint32_t w_cur = 0u;
    uint32_t wi = 0u;
    cu_win[0] = 0u;
    for (uint32_t wy = 0u; wy < n_wy; wy++) {
        const uint32_t mh0 = wy * win_m;
        const uint32_t mh1 = (mh0 + win_m < grid_h_m) ? (mh0 + win_m) : grid_h_m;
        for (uint32_t wx = 0u; wx < n_wx; wx++) {
            const uint32_t mw0 = wx * win_m;
            const uint32_t mw1 = (mw0 + win_m < grid_w_m) ? (mw0 + win_m) : grid_w_m;
            for (uint32_t mh = mh0; mh < mh1; mh++) {
                for (uint32_t mw = mw0; mw < mw1; mw++) {
                    win_idx[w_cur++] = mh * grid_w_m + mw;
                }
            }
            cu_win[++wi] = w_cur * 4u;
        }
    }

    /* Extract raw patches already in window-grouped order, duplicating frame across dt=0,1 */
    for (uint32_t m = 0u; m < n_merged; m++) {
        const uint32_t orig_m = win_idx[m];
        const uint32_t mh = orig_m / grid_w_m;
        const uint32_t mw = orig_m % grid_w_m;
        for (uint32_t sh = 0u; sh < 2u; sh++) {
            for (uint32_t sw = 0u; sw < 2u; sw++) {
                const uint32_t tok = m * 4u + sh * 2u + sw;
                const uint32_t py  = mh * 2u + sh;
                const uint32_t px  = mw * 2u + sw;
                pos_row_win[tok] = py;
                pos_col_win[tok] = px;
                float *dst = patch_vecs + (size_t)tok * vp.patch_in_dim;
                for (uint32_t c = 0u; c < 3u; c++) {
                    const float *ch = rgb_chw + (size_t)c * sp_rs;
                    for (uint32_t dt = 0u; dt < 2u; dt++) {
                        float *sub = dst + ((size_t)(c * 2u + dt) * P * P);
                        for (uint32_t dy = 0u; dy < P; dy++) {
                            const size_t row_off = (size_t)(py * P + dy) * rs_w + (size_t)(px * P);
                            memcpy(sub + (size_t)dy * P, ch + row_off, (size_t)P * sizeof(float));
                        }
                    }
                }
            }
        }
    }
    free(rgb_chw);

    /* 4. Patch Embed -> X [n_patch, D_v] */
    const uint32_t D_v = vp.embed_dim;
    float *X = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    if (!X) {
        free(win_idx); free(cu_win); free(pos_row_win); free(pos_col_win); free(patch_vecs);
        return Q4_IMG_ERR_OOM;
    }
    int rc = vis_linear_exec(rpc, te_file, vp.patch_w, vp.patch_b, vp.patch_in_dim,
                             patch_vecs, X, n_patch, false, io_pcycles);
    free(patch_vecs);
    if (rc != Q4_IMG_OK) {
        free(X); free(win_idx); free(cu_win); free(pos_row_win); free(pos_col_win);
        return rc;
    }

    /* 5. depth x Qwen2_5_VLVisionBlock (Window Attention + Full Attention at fullatt_block_indexes) */
    const uint32_t D_mlp = vp.mlp_dim;
    float *h_buf = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    float *qkv   = (float *)malloc((size_t)n_patch * 3u * D_v * sizeof(float));
    float *Q     = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    float *K     = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    float *V     = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    float *attnO = (float *)malloc((size_t)n_patch * D_v * sizeof(float));
    float *mg    = (float *)malloc((size_t)n_patch * D_mlp * sizeof(float));
    float *mu    = (float *)malloc((size_t)n_patch * D_mlp * sizeof(float));
    if (!h_buf || !qkv || !Q || !K || !V || !attnO || !mg || !mu) {
        free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); free(mg); free(mu);
        free(X); free(win_idx); free(cu_win); free(pos_row_win); free(pos_col_win);
        return Q4_IMG_ERR_OOM;
    }

    const uint32_t cu_full[2] = { 0u, n_patch };
    for (uint32_t b = 0u; b < vp.depth && rc == Q4_IMG_OK; b++) {
        const ming_vis_blk_idx_t *bi = &vp.blk[b];
        float *n1 = NULL, *n2 = NULL;
        if ((rc = load_bf16_vec(te_file, bi->norm1_w, D_v, &n1)) != Q4_IMG_OK ||
            (rc = load_bf16_vec(te_file, bi->norm2_w, D_v, &n2)) != Q4_IMG_OK) {
            free(n1); free(n2);
            break;
        }
        q4_img_rmsnorm_rows(X, n1, h_buf, n_patch, D_v, MING_VIS_NORM_EPS);
        free(n1);

        rc = vis_linear_exec(rpc, te_file, bi->attn_qkv_w, bi->attn_qkv_b, 0u,
                             h_buf, qkv, n_patch, false, io_pcycles);
        if (rc == Q4_IMG_OK) {
            for (uint32_t t = 0u; t < n_patch; t++) {
                const float *src = qkv + (size_t)t * 3u * D_v;
                memcpy(Q + (size_t)t * D_v, src + 0u * D_v, (size_t)D_v * sizeof(float));
                memcpy(K + (size_t)t * D_v, src + 1u * D_v, (size_t)D_v * sizeof(float));
                memcpy(V + (size_t)t * D_v, src + 2u * D_v, (size_t)D_v * sizeof(float));
            }
            vis_apply_rope_2d(Q, pos_row_win, pos_col_win, n_patch, vp.n_heads, vp.head_dim);
            vis_apply_rope_2d(K, pos_row_win, pos_col_win, n_patch, vp.n_heads, vp.head_dim);

            const bool is_full = (((b + 1u) % 8u) == 0u) || (b + 1u == vp.depth);
            rc = vis_segmented_attention(Q, K, V, attnO,
                                         is_full ? cu_full : cu_win,
                                         is_full ? 1u : n_win,
                                         vp.n_heads, vp.head_dim);
        }
        if (rc == Q4_IMG_OK) {
            rc = vis_linear_exec(rpc, te_file, bi->attn_proj_w, bi->attn_proj_b, 0u,
                                 attnO, X, n_patch, true, io_pcycles);
        }
        if (rc == Q4_IMG_OK) {
            q4_img_rmsnorm_rows(X, n2, h_buf, n_patch, D_v, MING_VIS_NORM_EPS);
            rc = vis_linear_exec(rpc, te_file, bi->mlp_gate_w, bi->mlp_gate_b, 0u,
                                 h_buf, mg, n_patch, false, io_pcycles);
        }
        free(n2);
        if (rc == Q4_IMG_OK) {
            rc = vis_linear_exec(rpc, te_file, bi->mlp_up_w, bi->mlp_up_b, 0u,
                                 h_buf, mu, n_patch, false, io_pcycles);
        }
        if (rc == Q4_IMG_OK) {
            const size_t nel = (size_t)n_patch * D_mlp;
            q4_img_silu_inplace(mg, nel);
            for (size_t i = 0u; i < nel; i++) mg[i] *= mu[i];
            rc = vis_linear_exec(rpc, te_file, bi->mlp_down_w, bi->mlp_down_b, 0u,
                                 mg, X, n_patch, true, io_pcycles);
        }
    }
    free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); free(mg); free(mu);
    free(cu_win); free(pos_row_win); free(pos_col_win);
    if (rc != Q4_IMG_OK) {
        free(X); free(win_idx);
        return rc;
    }

    /* 6. 2x2 Spatial Merger: ln_q -> [n_merged, 4*D_v] -> mlp.0 -> GELU -> mlp.2 -> un-permute */
    float *ln_q = NULL;
    rc = load_bf16_vec(te_file, vp.merger_ln_w, D_v, &ln_q);
    if (rc != Q4_IMG_OK) { free(X); free(win_idx); return rc; }
    q4_img_rmsnorm_rows(X, ln_q, X, n_patch, D_v, MING_VIS_NORM_EPS);
    free(ln_q);

    float *m_hid = (float *)malloc((size_t)n_merged * vp.merger_hid * sizeof(float));
    float *m_win = (float *)malloc((size_t)n_merged * vp.out_dim * sizeof(float));
    float *m_out = (float *)malloc((size_t)n_merged * vp.out_dim * sizeof(float));
    if (!m_hid || !m_win || !m_out) {
        free(m_hid); free(m_win); free(m_out); free(X); free(win_idx);
        return Q4_IMG_ERR_OOM;
    }
    rc = vis_linear_exec(rpc, te_file, vp.merger_mlp0_w, vp.merger_mlp0_b, 0u,
                         X, m_hid, n_merged, false, io_pcycles);
    free(X);
    if (rc == Q4_IMG_OK) {
        const size_t nel = (size_t)n_merged * vp.merger_hid;
        for (size_t i = 0u; i < nel; i++) m_hid[i] = te_gelu_exact(m_hid[i]);
        rc = vis_linear_exec(rpc, te_file, vp.merger_mlp2_w, vp.merger_mlp2_b, 0u,
                             m_hid, m_win, n_merged, false, io_pcycles);
    }
    free(m_hid);
    if (rc != Q4_IMG_OK) {
        free(m_win); free(m_out); free(win_idx);
        return rc;
    }

    /* Un-permute from window-grouped order back to spatial raster order */
    for (uint32_t m = 0u; m < n_merged; m++) {
        memcpy(m_out + (size_t)win_idx[m] * vp.out_dim,
               m_win + (size_t)m * vp.out_dim,
               (size_t)vp.out_dim * sizeof(float));
    }
    free(m_win);
    free(win_idx);

    /* 7. Optional linear_proj (2-layer GELU MLP or 1-layer Linear -> llm_dim) */
    float *final_vis = m_out;
    if (vp.has_linear_proj) {
        float *lp0 = (float *)malloc((size_t)n_merged * vp.lp_hid * sizeof(float));
        if (!lp0) { free(m_out); return Q4_IMG_ERR_OOM; }
        rc = vis_linear_exec(rpc, te_file, vp.lp0_w, vp.lp0_b, 0u,
                             m_out, lp0, n_merged, false, io_pcycles);
        free(m_out);
        if (rc != Q4_IMG_OK) { free(lp0); return rc; }

        if (vp.lp_two_layer) {
            const size_t nel = (size_t)n_merged * vp.lp_hid;
            for (size_t i = 0u; i < nel; i++) lp0[i] = te_gelu_exact(lp0[i]);
            float *lp2 = (float *)malloc((size_t)n_merged * vp.llm_dim * sizeof(float));
            if (!lp2) { free(lp0); return Q4_IMG_ERR_OOM; }
            rc = vis_linear_exec(rpc, te_file, vp.lp2_w, vp.lp2_b, 0u,
                                 lp0, lp2, n_merged, false, io_pcycles);
            free(lp0);
            if (rc != Q4_IMG_OK) { free(lp2); return rc; }
            final_vis = lp2;
        } else {
            final_vis = lp0;
        }
    }

    *out_vis_embs = final_vis;
    *out_n_vis    = n_merged;
    if (out_grid_h_m) *out_grid_h_m = grid_h_m;
    if (out_grid_w_m) *out_grid_w_m = grid_w_m;
    return Q4_IMG_OK;
}

int q4_img_ming_splice_vision_tokens(const int32_t *base_prompt_ids,
                                     uint32_t n_base,
                                     uint32_t n_vis,
                                     uint32_t grid_h_m,
                                     uint32_t grid_w_m,
                                     uint32_t n_queries,
                                     int32_t **out_prompt_ids,
                                     uint32_t *out_n_prompt,
                                     uint32_t *out_vis_start,
                                     bool **out_is_img,
                                     float **out_pos_thw) {
    if (out_prompt_ids) *out_prompt_ids = NULL;
    if (out_n_prompt)   *out_n_prompt   = 0u;
    if (out_vis_start)  *out_vis_start  = 0u;
    if (out_is_img)     *out_is_img     = NULL;
    if (out_pos_thw)    *out_pos_thw    = NULL;
    if (!base_prompt_ids || n_base == 0u || n_vis == 0u ||
        grid_h_m == 0u || grid_w_m == 0u || grid_h_m * grid_w_m != n_vis ||
        !out_prompt_ids || !out_n_prompt || !out_vis_start || !out_is_img || !out_pos_thw) {
        return Q4_IMG_ERR_ARG;
    }

    /* Locate existing <imagePatch> (157157) span, or auto-insert <image>...<imagePatch>...</image> */
    uint32_t span_s = UINT32_MAX, span_e = 0u;
    for (uint32_t i = 0u; i < n_base; i++) {
        if (base_prompt_ids[i] == Q4_IMG_MING_TOK_IMG_PATCH) {
            span_s = i;
            span_e = i + 1u;
            while (span_e < n_base && base_prompt_ids[span_e] == Q4_IMG_MING_TOK_IMG_PATCH) {
                span_e++;
            }
            break;
        }
    }

    uint32_t n_prompt_out = 0u;
    uint32_t vis_start    = 0u;
    uint32_t ins_pos      = 0u;
    const bool has_placeholder = (span_s != UINT32_MAX);
    if (has_placeholder) {
        n_prompt_out = (n_base - (span_e - span_s)) + n_vis;
        vis_start    = span_s;
    } else {
        /* Insert right after <role>HUMAN</role> (2nd </role> token 157152), else index 0 */
        uint32_t close_seen = 0u;
        for (uint32_t i = 0u; i < n_base; i++) {
            if (base_prompt_ids[i] == Q4_IMG_MING_TOK_ROLE_CLOSE) {
                close_seen++;
                if (close_seen == 2u) {
                    ins_pos = i + 1u;
                    break;
                }
            }
        }
        n_prompt_out = n_base + n_vis + 2u; /* <image> + n_vis + </image> */
        vis_start    = ins_pos + 1u;
    }
    if (n_prompt_out > Q4_IMG_MING_MAX_PROMPT_TOKENS) {
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t query_start = n_prompt_out + 1u;
    const uint32_t T_tot       = query_start + n_queries;

    int32_t *pids    = (int32_t *)malloc((size_t)n_prompt_out * sizeof(int32_t));
    bool    *is_img  = (bool    *)calloc(T_tot, sizeof(bool));
    float   *pos_thw = (float   *)malloc((size_t)T_tot * 3u * sizeof(float));
    if (!pids || !is_img || !pos_thw) {
        free(pids); free(is_img); free(pos_thw);
        return Q4_IMG_ERR_OOM;
    }

    if (has_placeholder) {
        uint32_t w = 0u;
        for (uint32_t i = 0u; i < span_s; i++) pids[w++] = base_prompt_ids[i];
        for (uint32_t k = 0u; k < n_vis;  k++) pids[w++] = Q4_IMG_MING_TOK_IMG_PATCH;
        for (uint32_t i = span_e; i < n_base; i++) pids[w++] = base_prompt_ids[i];
    } else {
        uint32_t w = 0u;
        for (uint32_t i = 0u; i < ins_pos; i++) pids[w++] = base_prompt_ids[i];
        pids[w++] = Q4_IMG_MING_TOK_IMG_START;
        for (uint32_t k = 0u; k < n_vis;   k++) pids[w++] = Q4_IMG_MING_TOK_IMG_PATCH;
        pids[w++] = Q4_IMG_MING_TOK_IMG_END;
        for (uint32_t i = ins_pos; i < n_base; i++) pids[w++] = base_prompt_ids[i];
    }

    /* Mark reference visual tokens + trailing query tokens for MultiRouter mlp.image_gate */
    for (uint32_t k = 0u; k < n_vis;     k++) is_img[vis_start + k]   = true;
    for (uint32_t k = 0u; k < n_queries; k++) is_img[query_start + k] = true;

    /* Build 3D video_rope positions: 1D prefix -> 2D ref image grid -> 1D suffix + <image> -> t_scale queries */
    uint32_t cur_pos = 0u;
    for (uint32_t t = 0u; t < vis_start; t++) {
        const float pf = (float)cur_pos++;
        pos_thw[(size_t)t * 3u + 0u] = pf;
        pos_thw[(size_t)t * 3u + 1u] = pf;
        pos_thw[(size_t)t * 3u + 2u] = pf;
    }
    for (uint32_t k = 0u; k < n_vis; k++) {
        const uint32_t r = k / grid_w_m;
        const uint32_t c = k % grid_w_m;
        const size_t idx = (size_t)(vis_start + k);
        pos_thw[idx * 3u + 0u] = (float)cur_pos;
        pos_thw[idx * 3u + 1u] = (float)(cur_pos + r);
        pos_thw[idx * 3u + 2u] = (float)(cur_pos + c);
    }
    cur_pos += (grid_h_m >= grid_w_m) ? grid_h_m : grid_w_m;
    for (uint32_t t = vis_start + n_vis; t < query_start; t++) {
        const float pf = (float)cur_pos++;
        pos_thw[(size_t)t * 3u + 0u] = pf;
        pos_thw[(size_t)t * 3u + 1u] = pf;
        pos_thw[(size_t)t * 3u + 2u] = pf;
    }
    const int32_t half_w = (n_queries > 0u) ? (int32_t)((n_queries - 1u) / 2u) : 0;
    const float tf = (float)cur_pos;
    for (uint32_t k = 0u; k < n_queries; k++) {
        const size_t idx = (size_t)(query_start + k);
        const int32_t wi = (int32_t)cur_pos + (int32_t)k - half_w;
        pos_thw[idx * 3u + 0u] = tf;
        pos_thw[idx * 3u + 1u] = tf;
        pos_thw[idx * 3u + 2u] = (float)wi;
    }

    *out_prompt_ids = pids;
    *out_n_prompt   = n_prompt_out;
    *out_vis_start  = vis_start;
    *out_is_img     = is_img;
    *out_pos_thw    = pos_thw;
    return Q4_IMG_OK;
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

static int ming_te_encode_core(const q4_img_file_t *te_file,
                               q4_img_fastrpc_t *rpc,
                               const int32_t *prompt_ids,
                               uint32_t n_prompt,
                               const float *vis_embs,     /* optional [n_vis, 2048] */
                               uint32_t vis_start,
                               uint32_t n_vis,
                               const bool *pre_is_img,    /* optional [T_tot] */
                               const float *pre_pos_thw,  /* optional [T_tot, 3] */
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

    /* Exact upstream sequence: [prompt_ids (0..n_prompt-1), <image> (157158), 256 query embeds].
     * (Trailing </image> 157159 is causally invisible to all preceding tokens in causal attn.) */
    const uint32_t query_start = n_prompt + 1u;
    const uint32_t T_tot       = query_start + MING_TE_N_QUERIES;
    float *X       = (float *)malloc((size_t)T_tot * MING_TE_DIM * sizeof(float));
    float *tap5    = (float *)malloc((size_t)n_prompt * MING_TE_DIM * sizeof(float));
    float *tap12   = (float *)malloc((size_t)n_prompt * MING_TE_DIM * sizeof(float));
    float *pos_thw = (float *)malloc((size_t)T_tot * 3u * sizeof(float));
    bool  *is_img  = (bool  *)calloc(T_tot, sizeof(bool));
    if (!X || !tap5 || !tap12 || !pos_thw || !is_img) {
        free(X); free(tap5); free(tap12); free(pos_thw); free(is_img); q4_img_stream_destroy(st);
        return Q4_IMG_ERR_OOM;
    }

    /* 1. 0-RAM O_DIRECT row lookups from word_embeddings [157184, 2048] (BF16)
     *    for prompt_ids[0..n_prompt-1] + <image> delimiter token 157158 at index n_prompt,
     *    splicing pre-encoded Stage-1 visual tokens directly at [vis_start..vis_start+n_vis-1]. */
    const uint64_t emb_off = te_file->tensors[plan.word_emb_idx].file_offset;
    uint16_t row_bf16[MING_TE_DIM];
    for (uint32_t t = 0u; t < query_start; t++) {
        if (vis_embs && n_vis > 0u && t >= vis_start && t < vis_start + n_vis) {
            memcpy(X + (size_t)t * MING_TE_DIM,
                   vis_embs + (size_t)(t - vis_start) * MING_TE_DIM,
                   MING_TE_DIM * sizeof(float));
            is_img[t] = true;
            continue;
        }
        const int32_t raw_id = (t < n_prompt) ? prompt_ids[t] : Q4_IMG_MING_TOK_IMG_START;
        uint32_t tid = (raw_id >= 0 && (uint32_t)raw_id < MING_TE_VOCAB)
                     ? (uint32_t)raw_id : 156892u;
        if (t < n_prompt && raw_id == Q4_IMG_MING_TOK_IMG_PATCH) is_img[t] = true;
        rc = q4_img_file_read_exact(te_file, emb_off + (uint64_t)tid * MING_TE_DIM * sizeof(uint16_t),
                                    row_bf16, MING_TE_DIM * sizeof(uint16_t));
        if (rc != Q4_IMG_OK) { free(pos_thw); free(is_img); goto fail; }
        float *dst = X + (size_t)t * MING_TE_DIM;
        for (uint32_t k = 0u; k < MING_TE_DIM; k++) dst[k] = q4_img_bf16_to_f32(row_bf16[k]);
    }

    /* 2. Append 256 learnable query embeddings (query_tokens_dict.16x16 [256, 2048])
     *    and mark them as image tokens for MultiRouter mlp.image_gate + 3D video_rope! */
    {
        float *qtok = NULL;
        rc = load_bf16_vec(te_file, plan.query_toks_idx, MING_TE_N_QUERIES * MING_TE_DIM, &qtok);
        if (rc != Q4_IMG_OK) { free(pos_thw); free(is_img); goto fail; }
        memcpy(X + (size_t)query_start * MING_TE_DIM, qtok,
               (size_t)MING_TE_N_QUERIES * MING_TE_DIM * sizeof(float));
        free(qtok);
        for (uint32_t k = 0u; k < MING_TE_N_QUERIES; k++) is_img[query_start + k] = true;
    }
    if (pre_is_img && pre_pos_thw) {
        memcpy(is_img,  pre_is_img,  (size_t)T_tot * sizeof(bool));
        memcpy(pos_thw, pre_pos_thw, (size_t)T_tot * 3u * sizeof(float));
    } else {
        q4_img_ming_build_t_scale_pos_ids(n_prompt, MING_TE_N_QUERIES, true, pos_thw);
    }

    /* 3. 20-layer BailingMoeV2 Causal Transformer */
    {
        const uint32_t H = MING_TE_DIM;
        const uint32_t vrope_f = MING_TE_ROT_DIM / 2u;
        float *h_buf     = (float *)malloc((size_t)T_tot * H * sizeof(float));
        float *qkv       = (float *)malloc((size_t)T_tot * 3072u * sizeof(float));
        float *Q         = (float *)malloc((size_t)T_tot * 2048u * sizeof(float));
        float *K         = (float *)malloc((size_t)T_tot * 512u  * sizeof(float));
        float *V         = (float *)malloc((size_t)T_tot * 512u  * sizeof(float));
        float *attnO     = (float *)malloc((size_t)T_tot * H * sizeof(float));
        float *mlp_y     = (float *)malloc((size_t)T_tot * H * sizeof(float));
        float *vrope_cos = (float *)malloc((size_t)T_tot * vrope_f * sizeof(float));
        float *vrope_sin = (float *)malloc((size_t)T_tot * vrope_f * sizeof(float));
        if (!h_buf || !qkv || !Q || !K || !V || !attnO || !mlp_y || !vrope_cos || !vrope_sin) {
            free(h_buf); free(qkv); free(Q); free(K); free(V); free(attnO); free(mlp_y);
            free(vrope_cos); free(vrope_sin);
            free(pos_thw); free(is_img);
            rc = Q4_IMG_ERR_OOM;
            goto fail;
        }
        /* Precompute 3D video_rope cos/sin ONCE across all 20 layers (kills 39x double trig!) */
        te_build_video_rope_table(pos_thw, T_tot, MING_TE_ROT_DIM, MING_TE_ROPE_THETA,
                                  vrope_cos, vrope_sin);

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
                te_apply_video_rope_table(Q, vrope_cos, vrope_sin, T_tot, MING_TE_HEADS,    MING_TE_HEAD_DIM, MING_TE_ROT_DIM);
                te_apply_video_rope_table(K, vrope_cos, vrope_sin, T_tot, MING_TE_KV_HEADS, MING_TE_HEAD_DIM, MING_TE_ROT_DIM);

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
                /* 1. MultiRouter FIRST directly from resident pre_sb (0 extra preads!):
                 *    text prompt + <image> -> mlp.gate; 256 query tokens -> mlp.image_gate! */
                float *rb = NULL, *rw = NULL, *irb = NULL, *irw = NULL;
                const uint64_t tr0 = q4_img_now_ns();
                if (use_pre) {
                    rb  = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * sizeof(float));
                    rw  = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * H * sizeof(float));
                    irb = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * sizeof(float));
                    irw = (float *)malloc((size_t)MING_TE_NUM_EXPERTS * H * sizeof(float));
                    if (!rb || !rw || !irb || !irw) {
                        free(rb); free(rw); free(irb); free(irw);
                        rc = Q4_IMG_ERR_OOM; break;
                    }
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->router_bias,     MING_TE_NUM_EXPERTS,     rb);
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->router_w,        MING_TE_NUM_EXPERTS * H, rw);
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->img_router_bias, MING_TE_NUM_EXPERTS,     irb);
                    te_unpack_bf16_rel(te_file, ml->pre_span_off, pre_sb.host_ptr, ml->img_router_w,    MING_TE_NUM_EXPERTS * H, irw);
                } else {
                    if ((rc = load_bf16_vec(te_file, ml->router_bias,     MING_TE_NUM_EXPERTS,     &rb))  != Q4_IMG_OK ||
                        (rc = load_bf16_vec(te_file, ml->router_w,        MING_TE_NUM_EXPERTS * H, &rw))  != Q4_IMG_OK ||
                        (rc = load_bf16_vec(te_file, ml->img_router_bias, MING_TE_NUM_EXPERTS,     &irb)) != Q4_IMG_OK ||
                        (rc = load_bf16_vec(te_file, ml->img_router_w,    MING_TE_NUM_EXPERTS * H, &irw)) != Q4_IMG_OK) {
                        free(rb); free(rw); free(irb); free(irw);
                        break;
                    }
                }
                uint16_t *tok_eidx = (uint16_t *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(uint16_t));
                float    *tok_ew   = (float *)malloc((size_t)T_tot * MING_TE_TOP_K * sizeof(float));
                uint32_t  exp_cnt[MING_TE_NUM_EXPERTS];
                memset(exp_cnt, 0, sizeof(exp_cnt));
                if (!tok_eidx || !tok_ew) {
                    free(rb); free(rw); free(irb); free(irw); free(tok_eidx); free(tok_ew);
                    rc = Q4_IMG_ERR_OOM; break;
                }
                q4_img_ming_route_tokens(h_buf, is_img, rw, rb, irw, irb, T_tot, H, tok_eidx, tok_ew);
                free(rb); free(rw); free(irb); free(irw);
                for (uint32_t t = 0u; t < T_tot; t++) {
                    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                        exp_cnt[tok_eidx[(size_t)t * MING_TE_TOP_K + k]]++;
                    }
                }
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

                /* Single O(T_tot * TOP_K) CSR expert bucketing (eliminates O(n_act * T_tot * 8) scans!) */
                uint32_t exp_off[MING_TE_NUM_EXPERTS + 1u];
                uint32_t exp_cur[MING_TE_NUM_EXPERTS];
                exp_off[0] = 0u;
                for (uint32_t e = 0u; e < MING_TE_NUM_EXPERTS; e++) {
                    exp_cur[e]     = exp_off[e];
                    exp_off[e + 1u] = exp_off[e] + exp_cnt[e];
                }
                const size_t total_rt_pairs = (size_t)T_tot * MING_TE_TOP_K;
                uint32_t *csr_tok = (uint32_t *)malloc(total_rt_pairs * sizeof(uint32_t));
                float    *csr_w   = (float    *)malloc(total_rt_pairs * sizeof(float));
                if (!csr_tok || !csr_w) {
                    free(csr_tok); free(csr_w); free(tok_eidx); free(tok_ew);
                    rc = Q4_IMG_ERR_OOM;
                    break;
                }
                for (uint32_t t = 0u; t < T_tot; t++) {
                    for (uint32_t k = 0u; k < MING_TE_TOP_K; k++) {
                        const uint32_t e   = tok_eidx[(size_t)t * MING_TE_TOP_K + k];
                        const uint32_t dst = exp_cur[e]++;
                        csr_tok[dst] = t;
                        csr_w[dst]   = tok_ew[(size_t)t * MING_TE_TOP_K + k];
                    }
                }
                free(tok_eidx); tok_eidx = NULL;
                free(tok_ew);   tok_ew   = NULL;

                /* Fallback CPU MoE buffers allocated lazily ONLY if a chunk falls back from DSP! */
                uint32_t *batch_toks = NULL;
                float    *batch_w    = NULL;
                float    *batch_x    = NULL;
                float    *eg         = NULL;
                float    *eu         = NULL;
                float    *ey         = NULL;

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
                            const uint32_t cbeg    = exp_off[e];
                            const uint32_t ccnt    = exp_off[e + 1u] - cbeg;
                            if (ccnt > 0u) {
                                memcpy(tidxs + pair_cur, csr_tok + cbeg, (size_t)ccnt * sizeof(uint32_t));
                                memcpy(tws   + pair_cur, csr_w   + cbeg, (size_t)ccnt * sizeof(float));
                                pair_cur += ccnt;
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
                            int mrc = q4_img_fastrpc_moe_chunk(rpc, &mp, &pc);
                            if (mrc == Q4_IMG_OK) {
                                if (io_pcycles) *io_pcycles += pc;
                                chunk_done_dsp = true;
                                mc_used_any    = true;
                                dsp_v152_skel  = true;
                            } else if (mrc == Q4_IMG_ERR_PREEMPTED || mrc == Q4_IMG_ERR_YIELDED) {
                                rc = mrc;
                                chunk_done_dsp = true;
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

                    if (!batch_toks) {
                        batch_toks = (uint32_t *)malloc((size_t)T_tot * sizeof(uint32_t));
                        batch_w    = (float *)malloc((size_t)T_tot * sizeof(float));
                        batch_x    = (float *)malloc((size_t)T_tot * H * sizeof(float));
                        eg         = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                        eu         = (float *)malloc((size_t)T_tot * MING_TE_MOE_INTER * sizeof(float));
                        ey         = (float *)malloc((size_t)T_tot * H * sizeof(float));
                        if (!batch_toks || !batch_w || !batch_x || !eg || !eu || !ey) {
                            rc = Q4_IMG_ERR_OOM;
                            break;
                        }
                    }

                    for (uint32_t ai = ch->ai_begin; ai < ch->ai_end && rc == Q4_IMG_OK; ai++) {
                        const uint32_t e = act_exp[ai];
                        const uint32_t base_e = ml->exp_base + 3u * (uint32_t)plan.lex_rank[e];
                        const q4_img_tensor_desc_t *td_dn = &te_file->tensors[base_e + 0u];
                        const q4_img_tensor_desc_t *td_gt = &te_file->tensors[base_e + 1u];
                        const q4_img_tensor_desc_t *td_up = &te_file->tensors[base_e + 2u];

                        const uint64_t tc0 = q4_img_now_ns();
                        const uint32_t cbeg = exp_off[e];
                        const uint32_t nb   = exp_off[e + 1u] - cbeg;
                        for (uint32_t bi = 0u; bi < nb; bi++) {
                            const uint32_t t = csr_tok[cbeg + bi];
                            batch_toks[bi] = t;
                            batch_w[bi]    = csr_w[cbeg + bi];
                            memcpy(batch_x + (size_t)bi * H, h_buf + (size_t)t * H, (size_t)H * sizeof(float));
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
                free(csr_tok); free(csr_w);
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
        free(vrope_cos); free(vrope_sin);
        free(pos_thw); free(is_img);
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
        q4_img_rmsnorm_rows(cat6144, dn_w, cat6144, n_prompt, 3u * MING_TE_DIM, MING_DVLM_NORM_EPS);
        free(dn_w);
        rc = te_linear_stream(st, rpc, te_file, plan.dvlm_w_idx, dl_b, cat6144, cap_feats_2,
                              n_prompt, MING_DIRECT_OUT_DIM, false, io_pcycles, &te_io_ms, &te_cmp_ms);
        free(dl_b);
        free(cat6144);
        if (rc != Q4_IMG_OK) { free(cap_feats_2); goto fail; }
    }

    /* 5. Dual Stream B: tap20[query_start : query_start+256] (AFTER <image> 157158!) ->
     *    proj_in -> 28L Bidirectional Connector -> proj_out */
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
                                  X + (size_t)query_start * MING_TE_DIM, C, NQ, HC, false, io_pcycles, &te_io_ms, &te_cmp_ms);
        }
        free(pin_b);
        free(X); X = NULL;
        if (rc != Q4_IMG_OK) { free(C); free(scale_embeds); free(cap_feats_2); goto fail; }

        /* Lazy-allocate CPU/split fallback Connector buffers (~20 MiB) only if DSP fused skips! */
        float *ch_buf = NULL, *cQ = NULL, *cK = NULL, *cV = NULL, *cO = NULL, *cm_g = NULL, *cm_u = NULL;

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

        bool   conn_slot_va_ok[2] = { false, false };
        size_t conn_slot_cap[2]   = { 0u, 0u };
        bool   conn_x_dsp_res     = false;
        bool   conn_rope_dsp_res  = false;
        for (uint32_t l = 0u; l < MING_CONN_LAYERS && rc == Q4_IMG_OK; l++) {
            const ming_conn_layer_idx_t *cl = &plan.conn[l];
            const int slot = (int)(l & 1u);
            if (conn_coalesced && cl->span_bytes > 0u) {
                q4_img_stream_buf_t sb;
                const uint64_t tio0 = q4_img_now_ns();
                rc = q4_img_stream_wait(st, slot, &sb);
                te_io_ms += (double)(q4_img_now_ns() - tio0) * 1e-6;
                if (rc != Q4_IMG_OK) break;
                conn_slot_va_ok[slot] = (sb.dsp_va != 0ULL);
                conn_slot_cap[slot]   = (sb.dsp_va != 0ULL) ? sb.cap_bytes : 0u;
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

                if (conn_fused) {
                    if (sb.dsp_va != 0ULL) {
                        uint8_t *tb = (uint8_t *)ct1;
                        te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->in_norm,   HC,   (float *)(tb + co_in));
                        te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->post_norm, HC,   (float *)(tb + co_pn));
                        te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->q_bias,    HC,   (float *)(tb + co_qb));
                        te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->k_bias,    256u, (float *)(tb + co_kb));
                        te_unpack_bf16_rel(te_file, cl->span_off, sb.host_ptr, cl->v_bias,    256u, (float *)(tb + co_vb));

                        const bool want_x_out_res = (l + 1u < MING_CONN_LAYERS &&
                                                     plan.conn[l + 1u].span_bytes > 0u &&
                                                     conn_slot_va_ok[slot ^ 1] &&
                                                     plan.conn[l + 1u].span_bytes <= conn_slot_cap[slot ^ 1]);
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
                        tp.flags         = Q4_IMG_TE_FLAG_BIDIRECTIONAL |
                                           (conn_x_dsp_res    ? Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  : 0u) |
                                           (want_x_out_res    ? Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT : 0u) |
                                           (conn_rope_dsp_res ? Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  : 0u);

                        uint64_t pc = 0ULL;
                        int trc = q4_img_fastrpc_te_layer(rpc, &tp, &pc);
                        if (trc == Q4_IMG_OK) {
                            if (io_pcycles) *io_pcycles += pc;
                            conn_x_dsp_res    = want_x_out_res;
                            conn_rope_dsp_res = true;
                            te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            continue;
                        }
                        if (trc == Q4_IMG_ERR_PREEMPTED || trc == Q4_IMG_ERR_YIELDED) {
                            /* Leave conn_x_dsp_res intact for post-loop flush! */
                            rc = trc;
                            te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                    }
                    /* Seamless fallback (either sb.dsp_va == 0 or te_layer error): drain any
                     * DSP-resident L2 lines before pulling ct1 -> C for per-op/CPU execution! */
                    if (conn_x_dsp_res) {
                        if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, ct1_va + co_x, NQ, HC) != Q4_IMG_OK) {
                            q4_img_fastrpc_release_scratch(rpc);
                            conn_x_dsp_res = false;
                            rc = Q4_IMG_ERR_DSP;
                            te_cmp_ms += (double)(q4_img_now_ns() - tc0) * 1e-6;
                            break;
                        }
                        conn_x_dsp_res = false;
                    }
                    memcpy(C, (const uint8_t *)ct1 + co_x, (size_t)NQ * HC * sizeof(float));
                    conn_fused        = false;
                    conn_rope_dsp_res = false;
                }

                if (!ch_buf) {
                    ch_buf = (float *)malloc((size_t)NQ * HC * sizeof(float));
                    cQ     = (float *)malloc((size_t)NQ * HC * sizeof(float));
                    cK     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
                    cV     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
                    cO     = (float *)malloc((size_t)NQ * HC * sizeof(float));
                    cm_g   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
                    cm_u   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
                    if (!ch_buf || !cQ || !cK || !cV || !cO || !cm_g || !cm_u) {
                        rc = Q4_IMG_ERR_OOM;
                        break;
                    }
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

            if (conn_fused && ct1) {
                if (conn_x_dsp_res) {
                    if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, ct1_va + co_x, NQ, HC) != Q4_IMG_OK) {
                        q4_img_fastrpc_release_scratch(rpc);
                        conn_x_dsp_res = false;
                        rc = Q4_IMG_ERR_DSP;
                        break;
                    }
                    conn_x_dsp_res = false;
                }
                memcpy(C, (const uint8_t *)ct1 + co_x, (size_t)NQ * HC * sizeof(float));
                conn_fused        = false;
                conn_rope_dsp_res = false;
            }
            if (!ch_buf) {
                ch_buf = (float *)malloc((size_t)NQ * HC * sizeof(float));
                cQ     = (float *)malloc((size_t)NQ * HC * sizeof(float));
                cK     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
                cV     = (float *)malloc((size_t)NQ * 256u * sizeof(float));
                cO     = (float *)malloc((size_t)NQ * HC * sizeof(float));
                cm_g   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
                cm_u   = (float *)malloc((size_t)NQ * MING_CONN_MLP * sizeof(float));
                if (!ch_buf || !cQ || !cK || !cV || !cO || !cm_g || !cm_u) {
                    rc = Q4_IMG_ERR_OOM;
                    break;
                }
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
        if (conn_x_dsp_res && ct1) {
            if (q4_img_fastrpc_flush_dsp_l2_f32(rpc, ct1_va + co_x, NQ, HC) != Q4_IMG_OK) {
                q4_img_fastrpc_release_scratch(rpc);
                if (rc == Q4_IMG_OK) rc = Q4_IMG_ERR_DSP;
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

int q4_img_ming_te_encode_ex(const q4_img_file_t *te_file,
                             q4_img_fastrpc_t *rpc,
                             const int32_t *prompt_ids,
                             uint32_t n_prompt,
                             float **out_scale_embeds,
                             float **out_cap_feats_2,
                             uint64_t *io_pcycles,
                             q4_img_te_timing_t *out_timing) {
    return ming_te_encode_core(te_file, rpc, prompt_ids, n_prompt,
                               NULL, 0u, 0u, NULL, NULL,
                               out_scale_embeds, out_cap_feats_2, io_pcycles, out_timing);
}

int q4_img_ming_te_encode_with_image_ex(const q4_img_file_t *te_file,
                                        q4_img_fastrpc_t *rpc,
                                        const int32_t *prompt_ids,
                                        uint32_t n_prompt,
                                        const uint8_t *ref_rgba_u8,
                                        uint32_t ref_w,
                                        uint32_t ref_h,
                                        float **out_scale_embeds,
                                        float **out_cap_feats_2,
                                        uint32_t *out_n_direct,
                                        uint64_t *io_pcycles,
                                        q4_img_te_timing_t *out_timing) {
    if (out_n_direct) *out_n_direct = 0u;
    if (!ref_rgba_u8 || ref_w == 0u || ref_h == 0u || !q4_img_ming_te_has_vision(te_file)) {
        int rc = ming_te_encode_core(te_file, rpc, prompt_ids, n_prompt,
                                     NULL, 0u, 0u, NULL, NULL,
                                     out_scale_embeds, out_cap_feats_2, io_pcycles, out_timing);
        if (rc == Q4_IMG_OK && out_n_direct) *out_n_direct = n_prompt;
        return rc;
    }

    q4_img_ming_vision_info_t vinfo;
    int rc = q4_img_ming_te_inspect_vision(te_file, &vinfo);
    if (rc != Q4_IMG_OK || !vinfo.has_vision || vinfo.llm_dim != MING_TE_DIM) {
        /* Fallback safely if vision tower output dim does not match 2048 MLLM dim */
        rc = ming_te_encode_core(te_file, rpc, prompt_ids, n_prompt,
                                 NULL, 0u, 0u, NULL, NULL,
                                 out_scale_embeds, out_cap_feats_2, io_pcycles, out_timing);
        if (rc == Q4_IMG_OK && out_n_direct) *out_n_direct = n_prompt;
        return rc;
    }

    float   *vis_embs = NULL;
    uint32_t n_vis = 0u, grid_h_m = 0u, grid_w_m = 0u;
    const uint64_t tv0 = q4_img_now_ns();
    rc = q4_img_ming_te_encode_vision_rgba(te_file, rpc, ref_rgba_u8, ref_w, ref_h,
                                           MING_VIS_DEFAULT_MAXPX,
                                           &vis_embs, &n_vis, &grid_h_m, &grid_w_m, io_pcycles);
    const double vis_ms = (double)(q4_img_now_ns() - tv0) * 1e-6;
    if (rc != Q4_IMG_OK) return rc;

    int32_t *spliced_ids = NULL;
    uint32_t n_spliced = 0u, vis_start = 0u;
    bool    *is_img = NULL;
    float   *pos_thw = NULL;
    rc = q4_img_ming_splice_vision_tokens(prompt_ids, n_prompt, n_vis, grid_h_m, grid_w_m,
                                          MING_TE_N_QUERIES,
                                          &spliced_ids, &n_spliced, &vis_start, &is_img, &pos_thw);
    if (rc != Q4_IMG_OK) {
        free(vis_embs);
        return rc;
    }

    rc = ming_te_encode_core(te_file, rpc, spliced_ids, n_spliced,
                             vis_embs, vis_start, n_vis, is_img, pos_thw,
                             out_scale_embeds, out_cap_feats_2, io_pcycles, out_timing);
    free(vis_embs);
    free(spliced_ids);
    free(is_img);
    free(pos_thw);
    if (rc == Q4_IMG_OK) {
        if (out_n_direct) *out_n_direct = n_spliced;
        if (out_timing)   out_timing->compute_ms += vis_ms;
    }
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

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
