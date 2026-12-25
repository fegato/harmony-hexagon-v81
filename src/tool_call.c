/* SPDX-License-Identifier: Apache-2.0 */
/*
 * tool_call.c - Pure-C11 Qwen4 Native Tool-Calling Engine & RFC 8259 JSON Codec
 *
 * Implements (zero external dependencies, zero <regex.h>):
 *   1. Strict RFC 8259 JSON parser (bounded depth, surrogate-pair UTF-8, canonical
 *      ensure_ascii=False serializer with ", " and ": " separators).
 *   2. Exact Qwen4 schema inference (_schema_type) & value coercion (_decode_value)
 *      matching Qwen/Qwen4-35B-A3B qwen4_detector.py:36-106.
 *   3. Tool schema canonicalization (auto-wrapping bare schemas into
 *      {"type": "function", "function": ...}) and contiguous <function=...> XML
 *      call body serialization for q4_tok_encode_chat_ex().
 *   4. Dual-mode Qwen4Detector (token-ID-anchored live serving on 248058/248059 +
 *      text-only parity mode) with incremental <=14 B holdback streaming for
 *      Q4_JS_STRING arguments (eliminates sglang#55434 SSE stall, immune to
 *      HF Disc #154 bare quotes, sglang#57231/vllm#73349 embedded </function>,
 *      vllm#58147/vllm#73109 phantom calls, and sglang#55676 incomplete EOS).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Growable UTF-8 String Buffer & Canonical JSON Escaping
 * ============================================================================ */
typedef struct sb {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} sb_t;

static void sb_init(sb_t *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = false;
}

static void sb_free(sb_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = false;
}

static void sb_clear(sb_t *b) {
    b->len = 0;
    if (b->data && b->cap > 0) b->data[0] = '\0';
}

static void sb_reserve(sb_t *b, size_t extra) {
    if (b->oom) return;
    if (b->data && b->len + extra + 1 <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 128;
    while (nc < b->len + extra + 1) {
        if (nc > (SIZE_MAX >> 1)) { b->oom = true; return; }
        nc *= 2;
    }
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) { b->oom = true; return; }
    b->data = nd;
    b->cap = nc;
}

static void sb_append(sb_t *b, const char *s, size_t len) {
    if (!s || len == 0 || b->oom) return;
    sb_reserve(b, len);
    if (b->oom || !b->data) return;
    memcpy(b->data + b->len, s, len);
    b->len += len;
    b->data[b->len] = '\0';
}

static void sb_append_cstr(sb_t *b, const char *s) {
    if (s) sb_append(b, s, strlen(s));
}

static void sb_putc(sb_t *b, char c) {
    sb_reserve(b, 1);
    if (b->oom) return;
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
}

static void sb_consume_front(sb_t *b, size_t n) {
    if (n == 0) return;
    if (n >= b->len) {
        sb_clear(b);
        return;
    }
    memmove(b->data, b->data + n, b->len - n);
    b->len -= n;
    b->data[b->len] = '\0';
}

/* Append JSON-escaped string body (NO outer quotes; UTF-8 >= 0x80 verbatim) */
static void sb_append_json_str_body(sb_t *b, const char *s, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    sb_reserve(b, len + 8);
    for (size_t i = 0; i < len && !b->oom; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sb_append(b, "\\\"", 2); break;
            case '\\': sb_append(b, "\\\\", 2); break;
            case '\b': sb_append(b, "\\b", 2);  break;
            case '\f': sb_append(b, "\\f", 2);  break;
            case '\n': sb_append(b, "\\n", 2);  break;
            case '\r': sb_append(b, "\\r", 2);  break;
            case '\t': sb_append(b, "\\t", 2);  break;
            default:
                if (c < 0x20u) {
                    char esc[6] = { '\\', 'u', '0', '0', kHex[(c >> 4) & 0xFu], kHex[c & 0xFu] };
                    sb_append(b, esc, 6);
                } else {
                    sb_putc(b, (char)c);
                }
                break;
        }
    }
}

static void sb_append_json_str(sb_t *b, const char *s, size_t len) {
    sb_putc(b, '"');
    sb_append_json_str_body(b, s ? s : "", s ? len : 0);
    sb_putc(b, '"');
}

char *q4_json_quote_utf8(const char *s, size_t len, size_t *out_len) {
    sb_t b;
    sb_init(&b);
    sb_append_json_str(&b, s, len);
    if (b.oom || !b.data) {
        sb_free(&b);
        if (out_len) *out_len = 0;
        return NULL;
    }
    if (out_len) *out_len = b.len;
    return b.data;
}

static char *dup_str_n(const char *s, size_t len) {
    char *r = (char *)malloc(len + 1);
    if (!r) return NULL;
    if (len > 0 && s) memcpy(r, s, len);
    r[len] = '\0';
    return r;
}

/* ============================================================================
 * 2. Strict RFC 8259 Recursive-Descent JSON Parser & Canonical Serializer
 * ============================================================================ */
typedef enum jv_kind {
    JV_NULL  = 0,
    JV_BOOL  = 1,
    JV_INT   = 2,
    JV_FLOAT = 3,
    JV_STR   = 4,
    JV_ARR   = 5,
    JV_OBJ   = 6
} jv_kind_t;

typedef struct jv jv_t;

typedef struct jv_kv {
    char  *key;
    size_t key_len;
    jv_t  *val;
} jv_kv_t;

struct jv {
    jv_kind_t kind;
    union {
        bool     bval;
        int64_t  ival;
        struct { double fval; char *raw; size_t raw_len; } num;
        struct { char *s; size_t len; } str;
        struct { jv_t **items; size_t len; size_t cap; } arr;
        struct { jv_kv_t *kvs; size_t len; size_t cap; } obj;
    } u;
};

static void jv_free(jv_t *v) {
    if (!v) return;
    switch (v->kind) {
        case JV_FLOAT:
            free(v->u.num.raw);
            break;
        case JV_STR:
            free(v->u.str.s);
            break;
        case JV_ARR:
            for (size_t i = 0; i < v->u.arr.len; i++) jv_free(v->u.arr.items[i]);
            free(v->u.arr.items);
            break;
        case JV_OBJ:
            for (size_t i = 0; i < v->u.obj.len; i++) {
                free(v->u.obj.kvs[i].key);
                jv_free(v->u.obj.kvs[i].val);
            }
            free(v->u.obj.kvs);
            break;
        default:
            break;
    }
    free(v);
}

typedef struct jp {
    const char *s;
    size_t      len;
    size_t      pos;
    int         depth;
} jp_t;

static void jp_skip_ws(jp_t *p) {
    while (p->pos < p->len) {
        char c = p->s[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

static bool jp_parse_hex4(jp_t *p, uint32_t *out) {
    if (p->pos + 4 > p->len) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(p->s[p->pos + (size_t)i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    p->pos += 4;
    *out = v;
    return true;
}

static void sb_append_utf8_cp(sb_t *b, uint32_t cp) {
    char buf[4];
    if (cp <= 0x7Fu) {
        buf[0] = (char)cp;
        sb_append(b, buf, 1);
    } else if (cp <= 0x7FFu) {
        buf[0] = (char)(0xC0u | (cp >> 6));
        buf[1] = (char)(0x80u | (cp & 0x3Fu));
        sb_append(b, buf, 2);
    } else if (cp <= 0xFFFFu) {
        buf[0] = (char)(0xE0u | (cp >> 12));
        buf[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[2] = (char)(0x80u | (cp & 0x3Fu));
        sb_append(b, buf, 3);
    } else if (cp <= 0x10FFFFu) {
        buf[0] = (char)(0xF0u | (cp >> 18));
        buf[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        buf[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        buf[3] = (char)(0x80u | (cp & 0x3Fu));
        sb_append(b, buf, 4);
    }
}

static bool jp_parse_raw_string(jp_t *p, char **out_s, size_t *out_len) {
    if (p->pos >= p->len || p->s[p->pos] != '"') return false;
    p->pos++;
    sb_t b;
    sb_init(&b);
    sb_reserve(&b, 32);
    while (p->pos < p->len) {
        unsigned char c = (unsigned char)p->s[p->pos++];
        if (c == '"') {
            if (b.oom) { sb_free(&b); return false; }
            if (!b.data) {
                b.data = dup_str_n("", 0);
                if (!b.data) return false;
            }
            *out_s = b.data;
            *out_len = b.len;
            return true;
        }
        if (c < 0x20u) { sb_free(&b); return false; } /* RFC 8259 forbids unescaped control chars */
        if (c != '\\') {
            sb_putc(&b, (char)c);
            continue;
        }
        if (p->pos >= p->len) { sb_free(&b); return false; }
        char esc = p->s[p->pos++];
        switch (esc) {
            case '"':  sb_putc(&b, '"');  break;
            case '\\': sb_putc(&b, '\\'); break;
            case '/':  sb_putc(&b, '/');  break;
            case 'b':  sb_putc(&b, '\b'); break;
            case 'f':  sb_putc(&b, '\f'); break;
            case 'n':  sb_putc(&b, '\n'); break;
            case 'r':  sb_putc(&b, '\r'); break;
            case 't':  sb_putc(&b, '\t'); break;
            case 'u': {
                uint32_t u1 = 0;
                if (!jp_parse_hex4(p, &u1)) { sb_free(&b); return false; }
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    if (p->pos + 2 > p->len || p->s[p->pos] != '\\' || p->s[p->pos + 1] != 'u') {
                        sb_free(&b);
                        return false;
                    }
                    p->pos += 2;
                    uint32_t u2 = 0;
                    if (!jp_parse_hex4(p, &u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                        sb_free(&b);
                        return false;
                    }
                    uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                    sb_append_utf8_cp(&b, cp);
                } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                    sb_free(&b);
                    return false;
                } else {
                    sb_append_utf8_cp(&b, u1);
                }
                break;
            }
            default:
                sb_free(&b);
                return false;
        }
        if (b.oom) { sb_free(&b); return false; }
    }
    sb_free(&b);
    return false;
}

static jv_t *jp_parse_value(jp_t *p);

static jv_t *jp_parse_number(jp_t *p) {
    size_t start = p->pos;
    if (p->pos < p->len && p->s[p->pos] == '-') p->pos++;
    if (p->pos >= p->len) return NULL;
    if (p->s[p->pos] == '0') {
        p->pos++;
        /* RFC 8259: leading zero must NOT be followed by another digit */
        if (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') return NULL;
    } else if (p->s[p->pos] >= '1' && p->s[p->pos] <= '9') {
        p->pos++;
        while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
    } else {
        return NULL;
    }

    bool is_float = false;
    if (p->pos < p->len && p->s[p->pos] == '.') {
        is_float = true;
        p->pos++;
        if (p->pos >= p->len || p->s[p->pos] < '0' || p->s[p->pos] > '9') return NULL;
        while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
    }
    if (p->pos < p->len && (p->s[p->pos] == 'e' || p->s[p->pos] == 'E')) {
        is_float = true;
        p->pos++;
        if (p->pos < p->len && (p->s[p->pos] == '+' || p->s[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || p->s[p->pos] < '0' || p->s[p->pos] > '9') return NULL;
        while (p->pos < p->len && p->s[p->pos] >= '0' && p->s[p->pos] <= '9') p->pos++;
    }

    size_t nlen = p->pos - start;
    char stack_buf[64];
    char *tmp = (nlen < sizeof(stack_buf)) ? stack_buf : (char *)malloc(nlen + 1);
    if (!tmp) return NULL;
    memcpy(tmp, p->s + start, nlen);
    tmp[nlen] = '\0';

    jv_t *v = (jv_t *)calloc(1, sizeof(*v));
    if (!v) {
        if (tmp != stack_buf) free(tmp);
        return NULL;
    }

    if (!is_float) {
        errno = 0;
        char *endp = NULL;
        long long iv = strtoll(tmp, &endp, 10);
        if (errno == 0 && endp == tmp + nlen) {
            v->kind = JV_INT;
            v->u.ival = (int64_t)iv;
            if (tmp != stack_buf) free(tmp);
            return v;
        }
    }

    errno = 0;
    char *endp = NULL;
    double dv = strtod(tmp, &endp);
    if (errno == ERANGE || endp != tmp + nlen || !isfinite(dv)) {
        if (tmp != stack_buf) free(tmp);
        free(v);
        return NULL;
    }
    v->kind = JV_FLOAT;
    v->u.num.fval = dv;
    v->u.num.raw = dup_str_n(tmp, nlen);
    v->u.num.raw_len = nlen;
    if (tmp != stack_buf) free(tmp);
    if (!v->u.num.raw) { free(v); return NULL; }
    return v;
}

static jv_t *jp_parse_array(jp_t *p) {
    if (p->depth >= 64) return NULL;
    p->depth++;
    p->pos++; /* '[' */
    jv_t *v = (jv_t *)calloc(1, sizeof(*v));
    if (!v) { p->depth--; return NULL; }
    v->kind = JV_ARR;

    jp_skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == ']') {
        p->pos++;
        p->depth--;
        return v;
    }
    for (;;) {
        jp_skip_ws(p);
        jv_t *item = jp_parse_value(p);
        if (!item) { jv_free(v); p->depth--; return NULL; }
        if (v->u.arr.len == v->u.arr.cap) {
            size_t nc = v->u.arr.cap ? v->u.arr.cap * 2 : 8;
            jv_t **ni = (jv_t **)realloc(v->u.arr.items, nc * sizeof(jv_t *));
            if (!ni) { jv_free(item); jv_free(v); p->depth--; return NULL; }
            v->u.arr.items = ni;
            v->u.arr.cap = nc;
        }
        v->u.arr.items[v->u.arr.len++] = item;
        jp_skip_ws(p);
        if (p->pos >= p->len) { jv_free(v); p->depth--; return NULL; }
        if (p->s[p->pos] == ']') { p->pos++; break; }
        if (p->s[p->pos] != ',') { jv_free(v); p->depth--; return NULL; }
        p->pos++;
    }
    p->depth--;
    return v;
}

static jv_t *jp_parse_object(jp_t *p) {
    if (p->depth >= 64) return NULL;
    p->depth++;
    p->pos++; /* '{' */
    jv_t *v = (jv_t *)calloc(1, sizeof(*v));
    if (!v) { p->depth--; return NULL; }
    v->kind = JV_OBJ;

    jp_skip_ws(p);
    if (p->pos < p->len && p->s[p->pos] == '}') {
        p->pos++;
        p->depth--;
        return v;
    }
    for (;;) {
        jp_skip_ws(p);
        char *key = NULL;
        size_t klen = 0;
        if (!jp_parse_raw_string(p, &key, &klen)) { jv_free(v); p->depth--; return NULL; }
        jp_skip_ws(p);
        if (p->pos >= p->len || p->s[p->pos] != ':') {
            free(key); jv_free(v); p->depth--; return NULL;
        }
        p->pos++;
        jp_skip_ws(p);
        jv_t *val = jp_parse_value(p);
        if (!val) { free(key); jv_free(v); p->depth--; return NULL; }

        if (v->u.obj.len == v->u.obj.cap) {
            size_t nc = v->u.obj.cap ? v->u.obj.cap * 2 : 8;
            jv_kv_t *nk = (jv_kv_t *)realloc(v->u.obj.kvs, nc * sizeof(jv_kv_t));
            if (!nk) { free(key); jv_free(val); jv_free(v); p->depth--; return NULL; }
            v->u.obj.kvs = nk;
            v->u.obj.cap = nc;
        }
        v->u.obj.kvs[v->u.obj.len].key = key;
        v->u.obj.kvs[v->u.obj.len].key_len = klen;
        v->u.obj.kvs[v->u.obj.len].val = val;
        v->u.obj.len++;

        jp_skip_ws(p);
        if (p->pos >= p->len) { jv_free(v); p->depth--; return NULL; }
        if (p->s[p->pos] == '}') { p->pos++; break; }
        if (p->s[p->pos] != ',') { jv_free(v); p->depth--; return NULL; }
        p->pos++;
    }
    p->depth--;
    return v;
}

static jv_t *jp_parse_value(jp_t *p) {
    jp_skip_ws(p);
    if (p->pos >= p->len) return NULL;
    char c = p->s[p->pos];
    if (c == '{') return jp_parse_object(p);
    if (c == '[') return jp_parse_array(p);
    if (c == '"') {
        char *s = NULL;
        size_t sl = 0;
        if (!jp_parse_raw_string(p, &s, &sl)) return NULL;
        jv_t *v = (jv_t *)calloc(1, sizeof(*v));
        if (!v) { free(s); return NULL; }
        v->kind = JV_STR;
        v->u.str.s = s;
        v->u.str.len = sl;
        return v;
    }
    if (c == 't' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "true", 4) == 0) {
        p->pos += 4;
        jv_t *v = (jv_t *)calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->kind = JV_BOOL;
        v->u.bval = true;
        return v;
    }
    if (c == 'f' && p->pos + 5 <= p->len && memcmp(p->s + p->pos, "false", 5) == 0) {
        p->pos += 5;
        jv_t *v = (jv_t *)calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->kind = JV_BOOL;
        v->u.bval = false;
        return v;
    }
    if (c == 'n' && p->pos + 4 <= p->len && memcmp(p->s + p->pos, "null", 4) == 0) {
        p->pos += 4;
        jv_t *v = (jv_t *)calloc(1, sizeof(*v));
        if (!v) return NULL;
        v->kind = JV_NULL;
        return v;
    }
    if (c == '-' || (c >= '0' && c <= '9')) return jp_parse_number(p);
    return NULL;
}

static jv_t *jv_parse(const char *s, size_t len) {
    if (!s || len == 0) return NULL;
    jp_t p = { s, len, 0, 0 };
    jv_t *v = jp_parse_value(&p);
    if (!v) return NULL;
    jp_skip_ws(&p);
    if (p.pos != p.len) {
        jv_free(v);
        return NULL;
    }
    return v;
}

static const jv_t *jv_obj_get(const jv_t *obj, const char *key) {
    if (!obj || obj->kind != JV_OBJ || !key) return NULL;
    size_t kl = strlen(key);
    /* Return last occurrence if duplicate keys exist in JSON object */
    for (size_t i = obj->u.obj.len; i > 0; i--) {
        const jv_kv_t *kv = &obj->u.obj.kvs[i - 1];
        if (kv->key_len == kl && memcmp(kv->key, key, kl) == 0) return kv->val;
    }
    return NULL;
}

static void jv_serialize(const jv_t *v, sb_t *out) {
    if (!v || out->oom) return;
    switch (v->kind) {
        case JV_NULL:
            sb_append(out, "null", 4);
            break;
        case JV_BOOL:
            if (v->u.bval) sb_append(out, "true", 4);
            else           sb_append(out, "false", 5);
            break;
        case JV_INT: {
            char buf[32];
            int n = snprintf(buf, sizeof(buf), "%lld", (long long)v->u.ival);
            if (n > 0) sb_append(out, buf, (size_t)n);
            break;
        }
        case JV_FLOAT:
            if (v->u.num.raw && v->u.num.raw_len > 0) {
                sb_append(out, v->u.num.raw, v->u.num.raw_len);
            } else {
                char buf[48];
                int n = snprintf(buf, sizeof(buf), "%.17g", v->u.num.fval);
                if (n > 0) sb_append(out, buf, (size_t)n);
            }
            break;
        case JV_STR:
            sb_append_json_str(out, v->u.str.s, v->u.str.len);
            break;
        case JV_ARR:
            sb_putc(out, '[');
            for (size_t i = 0; i < v->u.arr.len; i++) {
                if (i > 0) sb_append(out, ", ", 2);
                jv_serialize(v->u.arr.items[i], out);
            }
            sb_putc(out, ']');
            break;
        case JV_OBJ:
            sb_putc(out, '{');
            for (size_t i = 0; i < v->u.obj.len; i++) {
                if (i > 0) sb_append(out, ", ", 2);
                sb_append_json_str(out, v->u.obj.kvs[i].key, v->u.obj.kvs[i].key_len);
                sb_append(out, ": ", 2);
                jv_serialize(v->u.obj.kvs[i].val, out);
            }
            sb_putc(out, '}');
            break;
    }
}

static void jv_serialize_sorted(const jv_t *v, sb_t *out) {
    if (!v || out->oom) return;
    switch (v->kind) {
        case JV_ARR:
            sb_putc(out, '[');
            for (size_t i = 0; i < v->u.arr.len; i++) {
                if (i > 0) sb_append(out, ", ", 2);
                jv_serialize_sorted(v->u.arr.items[i], out);
            }
            sb_putc(out, ']');
            break;
        case JV_OBJ: {
            const size_t n = v->u.obj.len;
            size_t idx_stack[32];
            size_t *ord = (n <= 32u) ? idx_stack : (size_t *)malloc(n * sizeof(size_t));
            if (!ord) {
                jv_serialize(v, out);
                return;
            }
            for (size_t i = 0; i < n; i++) ord[i] = i;
            /* Deterministic lexicographic key sort so {"a":1,"b":2} == {"b":2,"a":1} */
            for (size_t i = 1; i < n; i++) {
                size_t cur = ord[i];
                const jv_kv_t *ck = &v->u.obj.kvs[cur];
                size_t j = i;
                while (j > 0) {
                    const jv_kv_t *pk = &v->u.obj.kvs[ord[j - 1]];
                    size_t ml = (ck->key_len < pk->key_len) ? ck->key_len : pk->key_len;
                    int cmp = ml ? memcmp(ck->key, pk->key, ml) : 0;
                    if (cmp == 0) cmp = (ck->key_len < pk->key_len) ? -1 : ((ck->key_len > pk->key_len) ? 1 : 0);
                    if (cmp >= 0) break;
                    ord[j] = ord[j - 1];
                    j--;
                }
                ord[j] = cur;
            }
            sb_putc(out, '{');
            for (size_t i = 0; i < n; i++) {
                const jv_kv_t *kv = &v->u.obj.kvs[ord[i]];
                if (i > 0) sb_append(out, ", ", 2);
                sb_append_json_str(out, kv->key, kv->key_len);
                sb_append(out, ": ", 2);
                jv_serialize_sorted(kv->val, out);
            }
            sb_putc(out, '}');
            if (ord != idx_stack) free(ord);
            break;
        }
        default:
            jv_serialize(v, out);
            break;
    }
}

static uint64_t det_fnv1a_64(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)(unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct det_call_sig {
    uint64_t hash;
    char    *sig;
    size_t   sig_len;
} det_call_sig_t;

/* ============================================================================
 * 3. Tool Schema Normalization & Call XML Formatting (for tokenizer.c / CLI / HTTP)
 * ============================================================================ */
char *q4_tool_normalize_schema_json(const char *raw_json, size_t raw_len, char **out_name) {
    if (out_name) *out_name = NULL;
    if (!raw_json || raw_len == 0) return NULL;
    jv_t *root = jv_parse(raw_json, raw_len);
    if (!root || root->kind != JV_OBJ) {
        jv_free(root);
        return NULL;
    }

    const jv_t *v_type = jv_obj_get(root, "type");
    const jv_t *v_func = jv_obj_get(root, "function");
    sb_t out;
    sb_init(&out);

    if (v_type && v_type->kind == JV_STR && strcmp(v_type->u.str.s, "function") == 0 &&
        v_func && v_func->kind == JV_OBJ) {
        if (out_name) {
            const jv_t *vn = jv_obj_get(v_func, "name");
            if (vn && vn->kind == JV_STR && vn->u.str.len > 0) {
                *out_name = dup_str_n(vn->u.str.s, vn->u.str.len);
            }
        }
        jv_serialize(root, &out);
    } else if (!v_type || (v_type->kind == JV_STR && strcmp(v_type->u.str.s, "function") == 0 &&
                           !v_func && jv_obj_get(root, "name") != NULL)) {
        /* Bare Anthropic or flat OpenAI Responses function schema: auto-wrap as {"type":"function","function":...} */
        if (out_name) {
            const jv_t *vn = jv_obj_get(root, "name");
            if (vn && vn->kind == JV_STR && vn->u.str.len > 0) {
                *out_name = dup_str_n(vn->u.str.s, vn->u.str.len);
            }
        }
        sb_append_cstr(&out, "{\"type\": \"function\", \"function\": {");
        bool has_params = (jv_obj_get(root, "parameters") != NULL);
        size_t emitted = 0;
        for (size_t i = 0; i < root->u.obj.len; i++) {
            const jv_kv_t *kv = &root->u.obj.kvs[i];
            if (v_type && kv->key_len == 4 && memcmp(kv->key, "type", 4) == 0) {
                continue;
            }
            if (emitted > 0) sb_append(&out, ", ", 2);
            if (!has_params && kv->key_len == 12 && memcmp(kv->key, "input_schema", 12) == 0) {
                sb_append_json_str(&out, "parameters", 10);
            } else {
                sb_append_json_str(&out, kv->key, kv->key_len);
            }
            sb_append(&out, ": ", 2);
            jv_serialize(kv->val, &out);
            emitted++;
        }
        sb_append_cstr(&out, "}}");
    } else {
        /* Non-function tool entry: serialize canonically as-is */
        jv_serialize(root, &out);
    }

    jv_free(root);
    if (out.oom || !out.data) {
        sb_free(&out);
        if (out_name) { free(*out_name); *out_name = NULL; }
        return NULL;
    }
    return out.data;
}

static bool append_arg_obj_xml(sb_t *out, const jv_t *obj) {
    if (!obj || obj->kind != JV_OBJ) return false;
    for (size_t i = 0; i < obj->u.obj.len; i++) {
        const jv_kv_t *kv = &obj->u.obj.kvs[i];
        sb_append_cstr(out, "<parameter=");
        sb_append(out, kv->key, kv->key_len);
        sb_append_cstr(out, ">\n");
        if (kv->val->kind == JV_STR) {
            /* String values emitted raw (unquoted, unescaped UTF-8) */
            sb_append(out, kv->val->u.str.s, kv->val->u.str.len);
        } else {
            jv_serialize(kv->val, out);
        }
        sb_append_cstr(out, "\n</parameter>\n");
        if (out->oom) return false;
    }
    return true;
}

char *q4_tool_format_call_xml_body(const char *name,
                                   const char *arguments_json,
                                   size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!name || !name[0]) return NULL;

    sb_t out;
    sb_init(&out);
    sb_append_cstr(&out, "<function=");
    sb_append_cstr(&out, name);
    sb_append_cstr(&out, ">\n");

    if (arguments_json) {
        const char *p = arguments_json;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p != '\0') {
            jv_t *args = jv_parse(arguments_json, strlen(arguments_json));
            if (!args) {
                sb_free(&out);
                return NULL; /* strict_arguments = True */
            }
            bool ok = false;
            if (args->kind == JV_OBJ) {
                ok = append_arg_obj_xml(&out, args);
            } else if (args->kind == JV_ARR) {
                ok = true;
                for (size_t i = 0; i < args->u.arr.len; i++) {
                    if (!append_arg_obj_xml(&out, args->u.arr.items[i])) {
                        ok = false;
                        break;
                    }
                }
            }
            jv_free(args);
            if (!ok) {
                sb_free(&out);
                return NULL;
            }
        }
    }

    sb_append_cstr(&out, "</function>\n");
    if (out.oom || !out.data) {
        sb_free(&out);
        return NULL;
    }
    if (out_len) *out_len = out.len;
    return out.data;
}

int q4_tools_parse_json_array(const char *json, size_t len,
                              q4_tool_def_t **out_tools, size_t *out_n_tools) {
    if (!out_tools || !out_n_tools) return -1;
    *out_tools = NULL;
    *out_n_tools = 0;
    if (!json || len == 0) return -1;

    jv_t *arr = jv_parse(json, len);
    if (!arr || arr->kind != JV_ARR) {
        jv_free(arr);
        return -1;
    }
    if (arr->u.arr.len == 0) {
        jv_free(arr);
        return 0;
    }

    q4_tool_def_t *defs = (q4_tool_def_t *)calloc(arr->u.arr.len, sizeof(q4_tool_def_t));
    if (!defs) { jv_free(arr); return -1; }

    for (size_t i = 0; i < arr->u.arr.len; i++) {
        sb_t raw;
        sb_init(&raw);
        jv_serialize(arr->u.arr.items[i], &raw);
        if (raw.oom || !raw.data) {
            sb_free(&raw);
            q4_tools_free(defs, i);
            jv_free(arr);
            return -1;
        }
        char *fn_name = NULL;
        char *norm = q4_tool_normalize_schema_json(raw.data, raw.len, &fn_name);
        sb_free(&raw);
        if (!norm) {
            free(fn_name);
            q4_tools_free(defs, i);
            jv_free(arr);
            return -1;
        }
        defs[i].raw_schema_json = norm;
        defs[i].name = fn_name;
    }

    *out_tools = defs;
    *out_n_tools = arr->u.arr.len;
    jv_free(arr);
    return 0;
}

int q4_tools_load_json_file(const char *path,
                            q4_tool_def_t **out_tools, size_t *out_n_tools) {
    if (!path || !out_tools || !out_n_tools) return -1;
    *out_tools = NULL;
    *out_n_tools = 0;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    off_t sz = ftello(f);
    if (sz < 0 || sz > (16LL << 20)) { fclose(f); return -1; }
    if (fseeko(f, 0, SEEK_SET) != 0) { fclose(f); return -1; }

    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return -1; }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[nr] = '\0';

    int rc = q4_tools_parse_json_array(buf, nr, out_tools, out_n_tools);
    free(buf);
    return rc;
}

void q4_tools_free(q4_tool_def_t *tools, size_t n_tools) {
    if (!tools) return;
    for (size_t i = 0; i < n_tools; i++) {
        free((void *)tools[i].raw_schema_json);
        free((void *)tools[i].name);
    }
    free(tools);
}

bool q4_tool_choice_parse_cli(const char *s,
                              q4_tool_choice_kind_t *out_kind,
                              const char **out_fn_name) {
    if (!s || !out_kind) return false;
    if (out_fn_name) *out_fn_name = NULL;
    if (strcmp(s, "auto") == 0) { *out_kind = Q4_TOOL_CHOICE_AUTO; return true; }
    if (strcmp(s, "none") == 0) { *out_kind = Q4_TOOL_CHOICE_NONE; return true; }
    if (strcmp(s, "required") == 0) { *out_kind = Q4_TOOL_CHOICE_REQUIRED; return true; }
    if (strncmp(s, "fn:", 3) == 0 && s[3] != '\0') {
        *out_kind = Q4_TOOL_CHOICE_FUNCTION;
        if (out_fn_name) *out_fn_name = s + 3;
        return true;
    }
    return false;
}

/* ============================================================================
 * 4. JSON Schema Type Inference (_schema_type) & Type Coercion (_decode_value)
 *    Exact match to Qwen/Qwen4-35B-A3B qwen4_detector.py:36-93
 * ============================================================================ */
static q4_jschema_type_t type_from_name(const char *s) {
    if (!s) return Q4_JS_UNKNOWN;
    char low[16];
    size_t i = 0;
    while (s[i] && i + 1 < sizeof(low)) {
        low[i] = (char)tolower((unsigned char)s[i]);
        i++;
    }
    low[i] = '\0';
    if (strcmp(low, "string") == 0 || strcmp(low, "str") == 0)     return Q4_JS_STRING;
    if (strcmp(low, "integer") == 0 || strcmp(low, "int") == 0)    return Q4_JS_INTEGER;
    if (strcmp(low, "number") == 0 || strcmp(low, "float") == 0 ||
        strcmp(low, "double") == 0)                                return Q4_JS_NUMBER;
    if (strcmp(low, "boolean") == 0 || strcmp(low, "bool") == 0)   return Q4_JS_BOOLEAN;
    if (strcmp(low, "object") == 0 || strcmp(low, "dict") == 0)    return Q4_JS_OBJECT;
    if (strcmp(low, "array") == 0 || strcmp(low, "list") == 0 ||
        strcmp(low, "tuple") == 0)                                 return Q4_JS_ARRAY;
    if (strcmp(low, "null") == 0 || strcmp(low, "none") == 0)      return Q4_JS_NULL;
    return Q4_JS_UNKNOWN;
}

static bool ascii_ieq_n(const char *s, size_t n, const char *lit) {
    size_t ll = strlen(lit);
    if (n != ll) return false;
    for (size_t i = 0u; i < n; i++) {
        if (tolower((unsigned char)s[i]) != tolower((unsigned char)lit[i])) return false;
    }
    return true;
}

static bool is_ident_char(unsigned char c) {
    return isalnum(c) || c == '_';
}

/* #1114: Normalize Python-style literal arrays/dicts (single-quoted strings, True/False/None,
 * trailing commas before ]/}) into RFC 8259 JSON so jv_parse() validates & canonicalizes them. */
static bool py_literal_to_json(const char *s, size_t len, sb_t *out) {
    if (!s || len == 0u || !out) return false;
    size_t i = 0u;
    while (i < len) {
        char c = s[i];
        if (c == '"') {
            /* Preserve existing double-quoted JSON string verbatim */
            sb_putc(out, '"');
            i++;
            while (i < len) {
                char sc = s[i++];
                sb_putc(out, sc);
                if (sc == '\\' && i < len) {
                    sb_putc(out, s[i++]);
                } else if (sc == '"') {
                    break;
                }
            }
        } else if (c == '\'') {
            /* Convert Python single-quoted string -> RFC 8259 double-quoted string */
            sb_putc(out, '"');
            i++;
            bool closed = false;
            while (i < len) {
                char sc = s[i++];
                if (sc == '\\' && i < len) {
                    char nx = s[i++];
                    if (nx == '\'') {
                        sb_putc(out, '\'');
                    } else if (nx == '"') {
                        sb_append(out, "\\\"", 2u);
                    } else {
                        sb_putc(out, '\\');
                        sb_putc(out, nx);
                    }
                } else if (sc == '\'') {
                    sb_putc(out, '"');
                    closed = true;
                    break;
                } else if (sc == '"') {
                    sb_append(out, "\\\"", 2u);
                } else if (sc == '\n') {
                    sb_append(out, "\\n", 2u);
                } else if (sc == '\r') {
                    sb_append(out, "\\r", 2u);
                } else if (sc == '\t') {
                    sb_append(out, "\\t", 2u);
                } else {
                    sb_putc(out, sc);
                }
            }
            if (!closed) return false;
        } else if (c == ',') {
            /* Drop trailing comma directly preceding ']' or '}' */
            size_t j = i + 1u;
            while (j < len && (s[j] == ' ' || s[j] == '\t' || s[j] == '\r' || s[j] == '\n')) j++;
            if (j < len && (s[j] == ']' || s[j] == '}')) {
                i++;
            } else {
                sb_putc(out, ',');
                i++;
            }
        } else if (isalpha((unsigned char)c)) {
            size_t start = i;
            while (i < len && is_ident_char((unsigned char)s[i])) i++;
            size_t wlen = i - start;
            if (wlen == 4u && memcmp(s + start, "True", 4u) == 0) {
                sb_append(out, "true", 4u);
            } else if (wlen == 5u && memcmp(s + start, "False", 5u) == 0) {
                sb_append(out, "false", 5u);
            } else if (wlen == 4u && memcmp(s + start, "None", 4u) == 0) {
                sb_append(out, "null", 4u);
            } else {
                sb_append(out, s + start, wlen);
            }
        } else {
            sb_putc(out, c);
            i++;
        }
    }
    return out->len > 0u;
}

static q4_jschema_type_t infer_schema_type(const jv_t *sc, int depth) {
    if (!sc || sc->kind != JV_OBJ || depth > 16) return Q4_JS_UNKNOWN;

    /* 1 & 2: "type" string or array */
    const jv_t *vt = jv_obj_get(sc, "type");
    if (vt) {
        if (vt->kind == JV_STR) {
            return type_from_name(vt->u.str.s);
        }
        if (vt->kind == JV_ARR) {
            for (size_t i = 0; i < vt->u.arr.len; i++) {
                const jv_t *el = vt->u.arr.items[i];
                if (el->kind == JV_STR) {
                    q4_jschema_type_t k = type_from_name(el->u.str.s);
                    if (k != Q4_JS_NULL && k != Q4_JS_UNKNOWN) return k;
                }
            }
            return Q4_JS_NULL;
        }
    }

    /* 3: "anyOf" or "oneOf" */
    const char *comb_keys[2] = { "anyOf", "oneOf" };
    for (int ci = 0; ci < 2; ci++) {
        const jv_t *vc = jv_obj_get(sc, comb_keys[ci]);
        if (vc && vc->kind == JV_ARR) {
            for (size_t i = 0; i < vc->u.arr.len; i++) {
                q4_jschema_type_t k = infer_schema_type(vc->u.arr.items[i], depth + 1);
                if (k != Q4_JS_UNKNOWN && k != Q4_JS_NULL) return k;
            }
        }
    }

    /* 4: "properties" -> OBJECT */
    if (jv_obj_get(sc, "properties") != NULL) return Q4_JS_OBJECT;

    /* 5: "items" -> ARRAY */
    if (jv_obj_get(sc, "items") != NULL) return Q4_JS_ARRAY;

    /* 6: "enum" */
    const jv_t *ve = jv_obj_get(sc, "enum");
    if (ve && ve->kind == JV_ARR) {
        size_t non_null = 0;
        bool all_str = true, all_bool = true, all_int = true, all_num = true;
        for (size_t i = 0; i < ve->u.arr.len; i++) {
            const jv_t *el = ve->u.arr.items[i];
            if (el->kind == JV_NULL) continue;
            non_null++;
            if (el->kind != JV_STR)  all_str = false;
            if (el->kind != JV_BOOL) all_bool = false;
            if (el->kind != JV_INT)  all_int = false;
            if (el->kind != JV_INT && el->kind != JV_FLOAT) all_num = false;
        }
        if (non_null == 0) return Q4_JS_NULL;
        if (all_str)  return Q4_JS_STRING;
        if (all_bool) return Q4_JS_BOOLEAN;
        if (all_int)  return Q4_JS_INTEGER;
        if (all_num)  return Q4_JS_NUMBER;
    }

    return Q4_JS_UNKNOWN;
}

static void decode_value_to_json(const char *raw, size_t raw_len,
                                 q4_jschema_type_t kind, sb_t *out) {
    if (kind == Q4_JS_STRING) {
        /* NEVER JSON-parse Q4_JS_STRING: serialize raw verbatim */
        sb_append_json_str(out, raw, raw_len);
        return;
    }

    /* Trim ASCII whitespace on typed/unknown XML parameter values before decoding */
    const char *ts = raw;
    size_t tlen = raw_len;
    while (tlen > 0u && (*ts == ' ' || *ts == '\t' || *ts == '\r' || *ts == '\n')) {
        ts++;
        tlen--;
    }
    while (tlen > 0u && (ts[tlen - 1u] == ' ' || ts[tlen - 1u] == '\t' ||
                         ts[tlen - 1u] == '\r' || ts[tlen - 1u] == '\n')) {
        tlen--;
    }

    /* #1114 BFCL XML coercion: Python-capitalized True/False/None -> RFC 8259 JSON literals
     * (never fires for Q4_JS_STRING or Q4_JS_INTEGER/Q4_JS_NUMBER so GT-3 stays bit-exact!). */
    if (kind == Q4_JS_BOOLEAN || kind == Q4_JS_UNKNOWN) {
        if (ascii_ieq_n(ts, tlen, "true"))  { sb_append(out, "true", 4u);  return; }
        if (ascii_ieq_n(ts, tlen, "false")) { sb_append(out, "false", 5u); return; }
    }
    if (kind == Q4_JS_NULL || kind == Q4_JS_UNKNOWN) {
        if ((tlen == 4u && memcmp(ts, "None", 4u) == 0) || ascii_ieq_n(ts, tlen, "null")) {
            sb_append(out, "null", 4u);
            return;
        }
    }

    jv_t *v = jv_parse(ts, tlen);
    if (!v && (kind == Q4_JS_ARRAY || kind == Q4_JS_OBJECT || kind == Q4_JS_UNKNOWN) &&
        tlen >= 2u && (ts[0] == '[' || ts[0] == '{')) {
        sb_t py_norm = {0};
        if (py_literal_to_json(ts, tlen, &py_norm) && py_norm.data) {
            v = jv_parse(py_norm.data, py_norm.len);
        }
        sb_free(&py_norm);
    }
    if (!v) {
        sb_append_json_str(out, raw, raw_len);
        return;
    }

    switch (kind) {
        case Q4_JS_INTEGER:
            if (v->kind == JV_INT) {
                jv_serialize(v, out);
            } else if (v->kind == JV_FLOAT && isfinite(v->u.num.fval) &&
                       floor(v->u.num.fval) == v->u.num.fval &&
                       fabs(v->u.num.fval) <= 9.0e18) {
                char buf[32];
                int n = snprintf(buf, sizeof(buf), "%lld", (long long)llrint(v->u.num.fval));
                if (n > 0) sb_append(out, buf, (size_t)n);
            } else if (v->kind == JV_STR && v->u.str.len > 0u) {
                jv_t *iv = jv_parse(v->u.str.s, v->u.str.len);
                if (iv && iv->kind == JV_INT) {
                    jv_serialize(iv, out);
                } else if (iv && iv->kind == JV_FLOAT && isfinite(iv->u.num.fval) &&
                           floor(iv->u.num.fval) == iv->u.num.fval &&
                           fabs(iv->u.num.fval) <= 9.0e18) {
                    char buf[32];
                    int n = snprintf(buf, sizeof(buf), "%lld", (long long)llrint(iv->u.num.fval));
                    if (n > 0) sb_append(out, buf, (size_t)n);
                } else {
                    sb_append_json_str(out, raw, raw_len);
                }
                jv_free(iv);
            } else {
                sb_append_json_str(out, raw, raw_len);
            }
            break;
        case Q4_JS_NUMBER:
            if (v->kind == JV_INT || v->kind == JV_FLOAT) {
                jv_serialize(v, out);
            } else if (v->kind == JV_STR && v->u.str.len > 0u) {
                jv_t *nv = jv_parse(v->u.str.s, v->u.str.len);
                if (nv && (nv->kind == JV_INT || nv->kind == JV_FLOAT)) {
                    jv_serialize(nv, out);
                } else {
                    sb_append_json_str(out, raw, raw_len);
                }
                jv_free(nv);
            } else {
                sb_append_json_str(out, raw, raw_len);
            }
            break;
        case Q4_JS_BOOLEAN:
            if (v->kind == JV_BOOL) {
                jv_serialize(v, out);
            } else if (v->kind == JV_STR && ascii_ieq_n(v->u.str.s, v->u.str.len, "true")) {
                sb_append(out, "true", 4u);
            } else if (v->kind == JV_STR && ascii_ieq_n(v->u.str.s, v->u.str.len, "false")) {
                sb_append(out, "false", 5u);
            } else {
                sb_append_json_str(out, raw, raw_len);
            }
            break;
        case Q4_JS_OBJECT:
            if (v->kind == JV_OBJ) jv_serialize(v, out);
            else sb_append_json_str(out, raw, raw_len);
            break;
        case Q4_JS_ARRAY:
            if (v->kind == JV_ARR) jv_serialize(v, out);
            else sb_append_json_str(out, raw, raw_len);
            break;
        case Q4_JS_NULL:
            if (v->kind == JV_NULL) jv_serialize(v, out);
            else sb_append_json_str(out, raw, raw_len);
            break;
        case Q4_JS_UNKNOWN:
        default:
            jv_serialize(v, out);
            break;
    }

    jv_free(v);
}

/* ============================================================================
 * 5. Dual-Mode Qwen4Detector State Machine
 * ============================================================================ */
typedef struct schema_param {
    char             *name;
    q4_jschema_type_t type;
} schema_param_t;

typedef struct schema_func {
    char           *name;
    schema_param_t *params;
    size_t          n_params;
} schema_func_t;

typedef enum det_fsm_state {
    FSM_NORMAL         = 0,
    FSM_EXPECT_FUNC    = 1,
    FSM_EXPECT_PARAM   = 2,
    FSM_STREAM_STR_VAL = 3,
    FSM_BUF_TYPED_VAL  = 4,
    FSM_EXPECT_CLOSE   = 5,
    FSM_SKIP_CALL      = 6
} det_fsm_state_t;

struct q4_tool_detector {
    bool             stream_args;
    bool             token_id_anchored;
    bool             parallel_tool_calls;
    int32_t          tok_tool_open;
    int32_t          tok_tool_close;
    q4_tool_evt_cb_t on_evt;
    void            *on_evt_user;

    schema_func_t   *funcs;
    size_t           n_funcs;
    bool             has_allowlist;

    /* Collected results */
    sb_t                 normal_accum;
    q4_tool_call_item_t *calls;
    size_t               n_calls;
    size_t               cap_calls;
    bool                 incomplete;
    bool                 stopped_parallel;
    bool                 stopped_dup_loop;
    bool                 seen_tool_open;
    uint32_t             max_duplicate_calls;
    uint32_t             max_cross_turn_duplicates;
    size_t               dup_suppressed;
    det_call_sig_t      *sig_hist;
    size_t               n_sig_hist;
    size_t               cap_sig_hist;
    det_call_sig_t      *prior_sigs;
    size_t               n_prior_sigs;
    size_t               cap_prior_sigs;

    /* Token-ID mode active call state */
    bool             in_call;
    bool             pending_cr;
    det_fsm_state_t  fsm;
    sb_t             scratch;          /* Normalized active call / holdback buffer */
    char            *cur_name;
    uint32_t         next_emitted_call_idx; /* Monotonic call index; never collides on nested/aborted calls */
    uint32_t         cur_call_idx;
    bool             cur_call_opened;
    bool             cur_call_buffered; /* Defer SSE emission when function name was already seen (dup guard) */
    uint32_t         cur_param_count;
    q4_jschema_type_t cur_param_kind;
    size_t           cur_str_emitted;
    uint32_t         cur_str_fn_depth;      /* BUG-3: active embedded <function=...> depth in FSM_STREAM_STR_VAL */
    bool             cur_str_at_line_start; /* BUG-3: true iff next emitted byte starts a new line */
    sb_t             cur_args;         /* Full accumulated JSON object for cur_call */

    /* Text-only buffered mode state */
    sb_t             text_buf;
    size_t           normal_pos;
    size_t           parse_pos;
};

void q4_tool_detector_cfg_default(q4_tool_detector_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->stream_args         = true;
    cfg->token_id_anchored   = true;
    cfg->parallel_tool_calls = true;
    cfg->tok_tool_open       = (int32_t)Q4_TOK_TOOL_CALL_START;
    cfg->tok_tool_close      = (int32_t)Q4_TOK_TOOL_CALL_END;
    cfg->max_duplicate_calls = 2u; /* #1630 EG-A8: stop on >=2 identical (name, args) cycles */
}

static void det_build_schema_table(q4_tool_detector_t *det,
                                   const q4_tool_def_t *tools, size_t n_tools) {
    if (!tools || n_tools == 0) return;
    det->funcs = (schema_func_t *)calloc(n_tools, sizeof(schema_func_t));
    if (!det->funcs) return;
    det->has_allowlist = true;

    for (size_t i = 0; i < n_tools; i++) {
        if (!tools[i].raw_schema_json || !tools[i].raw_schema_json[0]) continue;
        jv_t *root = jv_parse(tools[i].raw_schema_json, strlen(tools[i].raw_schema_json));
        if (!root || root->kind != JV_OBJ) { jv_free(root); continue; }

        const jv_t *v_type = jv_obj_get(root, "type");
        const jv_t *fn_obj = NULL;
        if (v_type) {
            if (v_type->kind == JV_STR && strcmp(v_type->u.str.s, "function") == 0) {
                fn_obj = jv_obj_get(root, "function");
            } else {
                jv_free(root);
                continue; /* Skip non-function tools (qwen4_detector.py:98) */
            }
        } else {
            fn_obj = root; /* Bare function schema */
        }

        if (!fn_obj || fn_obj->kind != JV_OBJ) { jv_free(root); continue; }
        const jv_t *vn = jv_obj_get(fn_obj, "name");
        if (!vn || vn->kind != JV_STR || vn->u.str.len == 0) { jv_free(root); continue; }

        schema_func_t *sf = &det->funcs[det->n_funcs++];
        sf->name = dup_str_n(vn->u.str.s, vn->u.str.len);

        const jv_t *vp = jv_obj_get(fn_obj, "parameters");
        const jv_t *vprops = (vp && vp->kind == JV_OBJ) ? jv_obj_get(vp, "properties") : NULL;
        if (vprops && vprops->kind == JV_OBJ && vprops->u.obj.len > 0) {
            sf->params = (schema_param_t *)calloc(vprops->u.obj.len, sizeof(schema_param_t));
            if (sf->params) {
                for (size_t k = 0; k < vprops->u.obj.len; k++) {
                    sf->params[k].name = dup_str_n(vprops->u.obj.kvs[k].key,
                                                   vprops->u.obj.kvs[k].key_len);
                    sf->params[k].type = infer_schema_type(vprops->u.obj.kvs[k].val, 0);
                    sf->n_params++;
                }
            }
        }
        jv_free(root);
    }
}

static const schema_func_t *det_find_func(const q4_tool_detector_t *det, const char *name) {
    if (!det || !name || !name[0]) return NULL;
    for (size_t i = 0; i < det->n_funcs; i++) {
        if (det->funcs[i].name && strcmp(det->funcs[i].name, name) == 0) {
            return &det->funcs[i];
        }
    }
    return NULL;
}

static bool det_func_allowed(const q4_tool_detector_t *det, const char *name) {
    if (!name || !name[0]) return false;
    if (!det->has_allowlist) return true;
    return det_find_func(det, name) != NULL;
}

static q4_jschema_type_t det_param_type(const q4_tool_detector_t *det,
                                        const char *fn_name, const char *param_name) {
    const schema_func_t *sf = det_find_func(det, fn_name);
    if (!sf || !param_name) return Q4_JS_UNKNOWN;
    for (size_t i = 0; i < sf->n_params; i++) {
        if (sf->params[i].name && strcmp(sf->params[i].name, param_name) == 0) {
            return sf->params[i].type;
        }
    }
    return Q4_JS_UNKNOWN;
}

static void det_emit_normal(q4_tool_detector_t *det, const char *s, size_t len) {
    if (!s || len == 0) return;
    sb_append(&det->normal_accum, s, len);
    if (det->on_evt) {
        q4_tool_evt_t ev;
        ev.kind = Q4_TEVT_NORMAL_TEXT;
        ev.call_index = 0;
        ev.name = NULL;
        ev.text = s;
        ev.text_len = len;
        det->on_evt(det->on_evt_user, &ev);
    }
}

static bool det_sig_eq(const det_call_sig_t *a, const det_call_sig_t *b) {
    return a->hash == b->hash && a->sig_len == b->sig_len &&
           (a->sig_len == 0 || memcmp(a->sig, b->sig, a->sig_len) == 0);
}

static bool det_build_canon_sig(const char *name,
                                const char *args_json, size_t args_len,
                                det_call_sig_t *out) {
    if (!out) return false;
    sb_t canon;
    sb_init(&canon);
    sb_append_cstr(&canon, name ? name : "");
    sb_putc(&canon, '\x1f');
    jv_t *parsed = (args_json && args_len > 0u) ? jv_parse(args_json, args_len) : NULL;
    if (parsed) {
        jv_serialize_sorted(parsed, &canon);
        jv_free(parsed);
    } else if (args_json && args_len > 0u) {
        sb_append(&canon, args_json, args_len);
    }
    if (canon.oom || !canon.data) {
        sb_free(&canon);
        return false;
    }
    out->sig     = canon.data;
    out->sig_len = canon.len;
    out->hash    = det_fnv1a_64(out->sig, out->sig_len);
    return true;
}

static const det_call_sig_t *det_combined_sig_at(const q4_tool_detector_t *det, size_t idx) {
    if (idx < det->n_prior_sigs) return &det->prior_sigs[idx];
    return &det->sig_hist[idx - det->n_prior_sigs];
}

/* #1630 EG-A8 + BUG-7 (Qwen4#33/#34): Canonicalize (name, sorted-key JSON args) and detect
 * identical repeated tool calls (intra-turn and optional cross-turn when prior turns were seeded)
 * OR period-2..4 alternating call cycles without false-triggering on distinct paginated calls. */
static bool det_check_and_push_sig(q4_tool_detector_t *det, const char *name,
                                   const char *args_json, size_t args_len) {
    if (!det) return false;
    const bool intra_on = (det->max_duplicate_calls != UINT32_MAX);
    const bool cross_on = (det->n_prior_sigs > 0u && det->max_cross_turn_duplicates != UINT32_MAX);
    if (!intra_on && !cross_on) return false;

    det_call_sig_t cur;
    if (!det_build_canon_sig(name, args_json, args_len, &cur)) return false;

    uint32_t prior_same = 0u;
    for (size_t i = 0; i < det->n_sig_hist; i++) {
        if (det_sig_eq(&det->sig_hist[i], &cur)) prior_same++;
    }
    uint32_t prior_turn_same = 0u;
    if (cross_on) {
        for (size_t i = 0; i < det->n_prior_sigs; i++) {
            if (det_sig_eq(&det->prior_sigs[i], &cur)) prior_turn_same++;
        }
    }

    if (det->n_sig_hist == det->cap_sig_hist) {
        size_t nc = det->cap_sig_hist ? det->cap_sig_hist * 2u : 8u;
        det_call_sig_t *ns = (det_call_sig_t *)realloc(det->sig_hist, nc * sizeof(det_call_sig_t));
        if (!ns) {
            free(cur.sig);
            return false;
        }
        det->sig_hist     = ns;
        det->cap_sig_hist = nc;
    }
    det->sig_hist[det->n_sig_hist++] = cur;

    bool is_cycle = false;
    if (intra_on) {
        for (size_t p = 2u; p <= 4u; p++) {
            if (det->n_sig_hist < 2u * p) continue;
            bool match = true;
            for (size_t k = 0u; k < p; k++) {
                if (!det_sig_eq(&det->sig_hist[det->n_sig_hist - p + k],
                                &det->sig_hist[det->n_sig_hist - 2u * p + k])) {
                    match = false;
                    break;
                }
            }
            if (match) { is_cycle = true; break; }
        }
    }

    bool cross_dup = false;
    if (cross_on) {
        const uint32_t cross_lim = (det->max_cross_turn_duplicates == 0u) ? 2u : det->max_cross_turn_duplicates;
        if (prior_turn_same > 0u && (prior_turn_same + prior_same + 1u) >= cross_lim) {
            cross_dup = true;
        }
        if (!cross_dup) {
            const size_t total = det->n_prior_sigs + det->n_sig_hist;
            for (size_t p = 2u; p <= 4u; p++) {
                if (total < 2u * p) continue;
                bool match = true;
                for (size_t k = 0u; k < p; k++) {
                    if (!det_sig_eq(det_combined_sig_at(det, total - p + k),
                                    det_combined_sig_at(det, total - 2u * p + k))) {
                        match = false;
                        break;
                    }
                }
                if (match) { cross_dup = true; break; }
            }
        }
    }

    if ((intra_on && ((prior_same + 1u) >= det->max_duplicate_calls || is_cycle)) || cross_dup) {
        det->dup_suppressed++;
        det->stopped_dup_loop = true;
        return true;
    }
    return false;
}

static bool det_has_prior_func_name(const q4_tool_detector_t *det, const char *name) {
    if (!det || !name || !name[0]) return false;
    const size_t nlen = strlen(name);
    if (det->max_duplicate_calls != UINT32_MAX) {
        for (size_t i = 0; i < det->n_sig_hist; i++) {
            if (det->sig_hist[i].sig &&
                det->sig_hist[i].sig_len > nlen &&
                det->sig_hist[i].sig[nlen] == '\x1f' &&
                memcmp(det->sig_hist[i].sig, name, nlen) == 0) {
                return true;
            }
        }
    }
    if (det->n_prior_sigs > 0u && det->max_cross_turn_duplicates != UINT32_MAX) {
        for (size_t i = 0; i < det->n_prior_sigs; i++) {
            if (det->prior_sigs[i].sig &&
                det->prior_sigs[i].sig_len > nlen &&
                det->prior_sigs[i].sig[nlen] == '\x1f' &&
                memcmp(det->prior_sigs[i].sig, name, nlen) == 0) {
                return true;
            }
        }
    }
    return false;
}

int q4_tool_detector_seed_prior_call(q4_tool_detector_t *det,
                                     const char *name,
                                     const char *arguments_json) {
    if (!det || !name || !name[0]) return -1;
    det_call_sig_t sig;
    const char *aj = arguments_json ? arguments_json : "{}";
    if (!det_build_canon_sig(name, aj, strlen(aj), &sig)) return -1;
    if (det->n_prior_sigs == det->cap_prior_sigs) {
        size_t nc = det->cap_prior_sigs ? det->cap_prior_sigs * 2u : 8u;
        det_call_sig_t *np = (det_call_sig_t *)realloc(det->prior_sigs, nc * sizeof(det_call_sig_t));
        if (!np) {
            free(sig.sig);
            return -1;
        }
        det->prior_sigs     = np;
        det->cap_prior_sigs = nc;
    }
    det->prior_sigs[det->n_prior_sigs++] = sig;
    return 0;
}

int q4_tool_detector_seed_history(q4_tool_detector_t *det,
                                  const q4_chat_msg_ex_t *msgs,
                                  size_t n_msgs,
                                  size_t max_prior_turns) {
    if (!det) return -1;
    if (!msgs || n_msgs == 0u) return 0;
    const size_t turn_lim = (max_prior_turns == 0u) ? 4u : max_prior_turns;
    /* Find earliest message index covering the trailing `turn_lim` assistant turns with tool calls */
    size_t found_turns = 0u;
    size_t start_idx = n_msgs;
    for (size_t i = n_msgs; i > 0u; i--) {
        const q4_chat_msg_ex_t *m = &msgs[i - 1u];
        if (m->role && strcmp(m->role, "assistant") == 0 &&
            m->tool_calls && m->n_tool_calls > 0u) {
            start_idx = i - 1u;
            found_turns++;
            if (found_turns >= turn_lim) break;
        }
    }
    if (found_turns == 0u) return 0;

    int seeded = 0;
    for (size_t i = start_idx; i < n_msgs; i++) {
        const q4_chat_msg_ex_t *m = &msgs[i];
        if (!m->role || strcmp(m->role, "assistant") != 0 ||
            !m->tool_calls || m->n_tool_calls == 0u) {
            continue;
        }
        for (size_t t = 0u; t < m->n_tool_calls; t++) {
            const char *fn = m->tool_calls[t].name;
            if (!fn || !fn[0]) continue;
            if (q4_tool_detector_seed_prior_call(det, fn, m->tool_calls[t].arguments_json) != 0) {
                return -1;
            }
            seeded++;
        }
    }
    return seeded;
}

size_t q4_tool_detector_prior_sig_count(const q4_tool_detector_t *det) {
    return det ? det->n_prior_sigs : 0u;
}

static bool det_record_call(q4_tool_detector_t *det, const char *name,
                            const char *args_json, size_t args_len,
                            bool emit_open_evt) {
    if (det_check_and_push_sig(det, name, args_json, args_len)) {
        return false;
    }
    if (det->n_calls == det->cap_calls) {
        size_t nc = det->cap_calls ? det->cap_calls * 2 : 4;
        q4_tool_call_item_t *ni = (q4_tool_call_item_t *)realloc(
            det->calls, nc * sizeof(q4_tool_call_item_t));
        if (!ni) return false;
        det->calls = ni;
        det->cap_calls = nc;
    }
    uint32_t idx = emit_open_evt ? det->next_emitted_call_idx++ : det->cur_call_idx;
    q4_tool_call_item_t *it = &det->calls[det->n_calls++];
    it->tool_index = idx;
    it->name = dup_str_n(name, strlen(name));
    it->arguments_json = dup_str_n(args_json, args_len);

    if (det->on_evt) {
        if (emit_open_evt) {
            q4_tool_evt_t ev;
            ev.kind = Q4_TEVT_CALL_OPEN;
            ev.call_index = idx;
            ev.name = it->name;
            ev.text = it->arguments_json;
            ev.text_len = args_len;
            det->on_evt(det->on_evt_user, &ev);
        }
        q4_tool_evt_t ev_done;
        ev_done.kind = Q4_TEVT_CALL_DONE;
        ev_done.call_index = idx;
        ev_done.name = it->name;
        ev_done.text = it->arguments_json;
        ev_done.text_len = args_len;
        det->on_evt(det->on_evt_user, &ev_done);
    }
    return true;
}

q4_tool_detector_t *q4_tool_detector_create(const q4_tool_detector_cfg_t *cfg) {
    q4_tool_detector_t *det = (q4_tool_detector_t *)calloc(1, sizeof(*det));
    if (!det) return NULL;
    q4_tool_detector_cfg_t def;
    if (!cfg) {
        q4_tool_detector_cfg_default(&def);
        cfg = &def;
    }
    det->stream_args         = cfg->stream_args;
    det->token_id_anchored   = cfg->token_id_anchored;
    det->parallel_tool_calls = cfg->parallel_tool_calls;
    det->tok_tool_open       = cfg->tok_tool_open;
    det->tok_tool_close      = cfg->tok_tool_close;
    det->on_evt                    = cfg->on_evt;
    det->on_evt_user               = cfg->on_evt_user;
    det->max_duplicate_calls       = (cfg->max_duplicate_calls == 0u) ? 2u : cfg->max_duplicate_calls;
    det->max_cross_turn_duplicates = cfg->max_cross_turn_duplicates;

    sb_init(&det->normal_accum);
    sb_init(&det->scratch);
    sb_init(&det->cur_args);
    sb_init(&det->text_buf);

    det_build_schema_table(det, cfg->tools, cfg->n_tools);
    return det;
}

void q4_tool_detector_destroy(q4_tool_detector_t *det) {
    if (!det) return;
    if (det->funcs) {
        for (size_t i = 0; i < det->n_funcs; i++) {
            free(det->funcs[i].name);
            for (size_t k = 0; k < det->funcs[i].n_params; k++) {
                free(det->funcs[i].params[k].name);
            }
            free(det->funcs[i].params);
        }
        free(det->funcs);
    }
    q4_tool_calls_free(det->calls, det->n_calls);
    if (det->sig_hist) {
        for (size_t i = 0; i < det->n_sig_hist; i++) free(det->sig_hist[i].sig);
        free(det->sig_hist);
    }
    if (det->prior_sigs) {
        for (size_t i = 0; i < det->n_prior_sigs; i++) free(det->prior_sigs[i].sig);
        free(det->prior_sigs);
    }
    sb_free(&det->normal_accum);
    sb_free(&det->scratch);
    sb_free(&det->cur_args);
    sb_free(&det->text_buf);
    free(det->cur_name);
    free(det);
}

void q4_tool_calls_free(q4_tool_call_item_t *calls, size_t n_calls) {
    if (!calls) return;
    for (size_t i = 0; i < n_calls; i++) {
        free(calls[i].name);
        free(calls[i].arguments_json);
    }
    free(calls);
}

/* ---- Shared Line-Anchored Call Body Parser (buffered & text-only modes) ---- */
static const char *find_mem(const char *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (nlen == 0) return hay;
    if (nlen > hlen) return NULL;
    const char *end = hay + hlen - nlen + 1;
    for (const char *p = hay; p < end; p++) {
        if (*p == *ndl && memcmp(p, ndl, nlen) == 0) return p;
    }
    return NULL;
}

static size_t suffix_prefix_len(const char *buf, size_t len, const char *pat, size_t pat_len) {
    if (len == 0 || pat_len == 0) return 0;
    size_t max_k = (len < pat_len - 1) ? len : (pat_len - 1);
    for (size_t k = max_k; k > 0; k--) {
        if (memcmp(buf + len - k, pat, k) == 0) return k;
    }
    return 0;
}

/* Exact _partial_open_suffix("...<tool_call" prefix) in [0..10] bytes */
static size_t q4_partial_open_suffix(const char *buf, size_t len) {
    static const char kOpen[] = "<tool_call>";
    return suffix_prefix_len(buf, len, kOpen, sizeof(kOpen) - 1u);
}

static void trim_ascii_slice(const char *s, size_t len, const char **out_p, size_t *out_len) {
    size_t a = 0;
    while (a < len && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = len;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    *out_p = s + a;
    *out_len = b - a;
}

typedef struct parsed_param {
    char *key;
    size_t key_len;
    char *json_val;
} parsed_param_t;

/* Locate closing ">\n" for <function=NAME>\n or <parameter=KEY>\n in an LF-normalized
 * buffer without allowing '\n', '\r', or '>' inside NAME/KEY (HF Qwen4 PR #197 / BUG-2c).
 * Returns: 1 = found valid ">\n" (*out_gt -> '>'), 0 = incomplete, -1 = malformed. */
static int find_tag_header_end(const char *s, size_t len, const char **out_gt) {
    if (out_gt) *out_gt = NULL;
    for (size_t i = 0u; i < len; i++) {
        char c = s[i];
        if (c == '\n' || c == '\r') return -1;
        if (c == '>') {
            if (i + 1u == len) return 0;
            if (s[i + 1u] == '\n') {
                if (out_gt) *out_gt = s + i;
                return 1;
            }
            return -1;
        }
    }
    return 0;
}

/* Locate matching line-anchored "</function>" for a line-anchored "<function=NAME>\n" at
 * fn_off inside buf[0..len). Supports arbitrary nesting depth (vllm#73537 / BUG-3). */
static bool find_embedded_func_end(const char *buf, size_t len, size_t fn_off,
                                   size_t *out_after_close) {
    if (fn_off > 0u && buf[fn_off - 1u] != '\n') return false;
    if (len - fn_off < 12u || memcmp(buf + fn_off, "<function=", 10u) != 0) return false;
    const char *gt = NULL;
    if (find_tag_header_end(buf + fn_off + 10u, len - (fn_off + 10u), &gt) != 1 || !gt) {
        return false;
    }
    size_t depth = 1u;
    size_t scan = (size_t)((gt + 2) - buf);
    while (scan < len) {
        const char *p_open  = find_mem(buf + scan, len - scan, "<function=", 10u);
        const char *p_close = find_mem(buf + scan, len - scan, "</function>", 11u);
        if (!p_close) return false;
        if (p_open && p_open < p_close) {
            size_t o_off = (size_t)(p_open - buf);
            const char *ogt = NULL;
            if ((o_off == 0u || buf[o_off - 1u] == '\n') &&
                find_tag_header_end(buf + o_off + 10u, len - (o_off + 10u), &ogt) == 1 && ogt) {
                depth++;
                scan = (size_t)((ogt + 2) - buf);
                continue;
            }
            scan = o_off + 10u;
            continue;
        }
        size_t c_off = (size_t)(p_close - buf);
        if (c_off == 0u || buf[c_off - 1u] == '\n') {
            depth--;
            if (depth == 0u) {
                *out_after_close = c_off + 11u;
                return true;
            }
        }
        scan = c_off + 11u;
    }
    return false;
}

static bool param_close_follower_ok_ex(const char *buf, size_t len, size_t after,
                                       bool end_is_body_end, bool allow_func_close) {
    size_t peek = after;
    while (peek < len && buf[peek] == '\n') peek++;
    if (peek == len) return end_is_body_end;
    if (len - peek >= 11u && memcmp(buf + peek, "<parameter=", 11u) == 0) {
        const char *gt = NULL;
        return (find_tag_header_end(buf + peek + 11u, len - (peek + 11u), &gt) == 1 && gt != NULL);
    }
    if (allow_func_close && len - peek >= 11u && memcmp(buf + peek, "</function>", 11u) == 0) {
        size_t after_fn = peek + 11u;
        while (after_fn < len && buf[after_fn] == '\n') after_fn++;
        return (after_fn == len && end_is_body_end);
    }
    return false;
}

static bool scan_balanced_json_end(const char *buf, size_t len, size_t start,
                                   size_t *out_end) {
    if (start >= len) return false;
    char open_c = buf[start];
    if (open_c != '{' && open_c != '[') return false;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = start; i < len; i++) {
        char c = buf[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' || c == '[') {
            depth++;
        } else if (c == '}' || c == ']') {
            depth--;
            if (depth == 0) {
                *out_end = i + 1;
                return true;
            }
            if (depth < 0) return false;
        }
    }
    return false;
}

/*
 * #432 (nefon PR #8) + BUG-3 (vllm#73537): Hardened XML `</parameter>` close matcher.
 * Defeats literal `</parameter>`, embedded `</parameter>\n</function>` / `<function=...>...</function>`
 * tool-call examples inside string args, and hallucinated `<parameter=...>` inside JSON strings
 * & nested JSON objects/arrays, while supporting both standard `\n</parameter>` and
 * inline `}</parameter>` / `42</parameter>` with strict follower verification.
 */
static bool find_parameter_close_ex(const char *buf, size_t len,
                                    bool end_is_body_end, bool json_hint,
                                    bool allow_func_close,
                                    size_t *out_val_end, size_t *out_after_close) {
    if (len >= 12u && memcmp(buf, "</parameter>", 12u) == 0 &&
        param_close_follower_ok_ex(buf, len, 12u, end_is_body_end, allow_func_close)) {
        *out_val_end = 0u;
        *out_after_close = (12u < len && buf[12] == '\n') ? 13u : 12u;
        return true;
    }

    size_t ws = 0u;
    while (ws < len && (buf[ws] == ' ' || buf[ws] == '\t' || buf[ws] == '\r' || buf[ws] == '\n')) {
        ws++;
    }
    size_t search_from = 0u;
    if (ws < len && (buf[ws] == '{' || buf[ws] == '[')) {
        size_t jend = 0u;
        if (scan_balanced_json_end(buf, len, ws, &jend)) {
            size_t p = jend;
            while (p < len && (buf[p] == ' ' || buf[p] == '\t' || buf[p] == '\r' || buf[p] == '\n')) {
                p++;
            }
            if (len - p >= 12u && memcmp(buf + p, "</parameter>", 12u) == 0 &&
                param_close_follower_ok_ex(buf, len, p + 12u, end_is_body_end, allow_func_close)) {
                size_t ve = p;
                if (ve > 0u && buf[ve - 1u] == '\n') ve--;
                *out_val_end = ve;
                size_t ac = p + 12u;
                *out_after_close = (ac < len && buf[ac] == '\n') ? (ac + 1u) : ac;
                return true;
            }
            search_from = jend;
        } else if (json_hint && !end_is_body_end) {
            return false;
        }
    }

    size_t scan = search_from;
    while (scan < len) {
        const char *cand = find_mem(buf + scan, len - scan, "</parameter>", 12u);
        if (!cand) break;
        size_t c_off = (size_t)(cand - buf);

        /* BUG-3: Skip any complete balanced embedded <function=NAME>\n...</function> block
         * spanning `c_off` so inner </parameter>\n<parameter=...> tags never truncate this arg. */
        size_t fn_scan = scan;
        bool skipped_emb = false;
        while (fn_scan < c_off) {
            const char *emb_fn = find_mem(buf + fn_scan, c_off - fn_scan, "<function=", 10u);
            if (!emb_fn) break;
            size_t fn_off = (size_t)(emb_fn - buf);
            size_t after_emb = 0u;
            if (find_embedded_func_end(buf, len, fn_off, &after_emb) && after_emb > c_off) {
                scan = after_emb;
                skipped_emb = true;
                break;
            }
            fn_scan = fn_off + 10u;
        }
        if (skipped_emb) continue;

        size_t after = c_off + 12u;
        if (param_close_follower_ok_ex(buf, len, after, end_is_body_end, allow_func_close)) {
            *out_val_end = (c_off > 0u && buf[c_off - 1u] == '\n') ? (c_off - 1u) : c_off;
            *out_after_close = (after < len && buf[after] == '\n') ? (after + 1u) : after;
            return true;
        }
        scan = c_off + 1u;
    }

    return false;
}

/*
 * Parse normalized call body (between <tool_call> and </tool_call>) into
 * (fn_name, canonical JSON arguments object).
 * Defeats mid-line/literal </function> and </parameter> truncation by using
 * line-anchored closing detection.
 */
static bool parse_call_body_to_json(const q4_tool_detector_t *det,
                                    const char *body, size_t body_len,
                                    char **out_name, sb_t *out_args) {
    *out_name = NULL;
    sb_clear(out_args);
    if (!body || body_len == 0u) return false;

    size_t pos = 0;
    if (pos < body_len && body[pos] == '\n') pos++;
    if (body_len - pos < 11 || memcmp(body + pos, "<function=", 10) != 0) return false;
    pos += 10;

    const char *gt_nl = NULL;
    if (find_tag_header_end(body + pos, body_len - pos, &gt_nl) != 1 || !gt_nl) return false;

    const char *np = NULL;
    size_t nl = 0;
    trim_ascii_slice(body + pos, (size_t)(gt_nl - (body + pos)), &np, &nl);
    if (nl == 0) return false;

    char *fn_name = dup_str_n(np, nl);
    if (!fn_name) return false;
    if (!det_func_allowed(det, fn_name)) {
        free(fn_name);
        return false;
    }

    size_t p_start = (size_t)((gt_nl + 2) - body);
    size_t p_end = body_len;
    /* Strip trailing newline(s) then line-anchored </function> at the tail */
    while (p_end > p_start && body[p_end - 1] == '\n') p_end--;
    if (p_end >= p_start + 11 && memcmp(body + p_end - 11, "</function>", 11) == 0 &&
        (p_end - 11 == p_start || body[p_end - 12] == '\n')) {
        p_end -= 11;
    } else {
        free(fn_name);
        return false;
    }

    parsed_param_t *params = NULL;
    size_t n_params = 0, cap_params = 0;

    size_t cur = p_start;
    while (cur < p_end) {
        if (body[cur] == '\n') { cur++; continue; }
        if (p_end - cur < 13 || memcmp(body + cur, "<parameter=", 11) != 0) break;
        cur += 11;
        const char *k_end = NULL;
        if (find_tag_header_end(body + cur, p_end - cur, &k_end) != 1 || !k_end) break;

        const char *kp = NULL;
        size_t kl = 0;
        trim_ascii_slice(body + cur, (size_t)(k_end - (body + cur)), &kp, &kl);
        char *key = dup_str_n(kp, kl);
        if (!key) break;

        size_t val_start = (size_t)((k_end + 2) - body);
        q4_jschema_type_t kind = det_param_type(det, fn_name, key);
        bool is_json_kind = (kind == Q4_JS_OBJECT || kind == Q4_JS_ARRAY || kind == Q4_JS_UNKNOWN);
        size_t rel_val_end = 0, rel_after = 0;
        /* Outer </function> was already stripped from p_end, so allow_func_close=false
         * guarantees embedded </parameter>\n</function> inside string args never truncates! */
        if (!find_parameter_close_ex(body + val_start, p_end - val_start,
                                     true, is_json_kind, false, &rel_val_end, &rel_after)) {
            free(key);
            break;
        }
        size_t val_end = val_start + rel_val_end;
        cur = val_start + rel_after;
        sb_t jv_out;
        sb_init(&jv_out);
        decode_value_to_json(body + val_start, val_end - val_start, kind, &jv_out);
        char *val_json = jv_out.data ? jv_out.data : dup_str_n("null", 4);

        /* Last-wins overwrite if duplicate key in same call (qwen4_detector.py:115-120) */
        bool replaced = false;
        for (size_t k = 0; k < n_params; k++) {
            if (strcmp(params[k].key, key) == 0) {
                free(params[k].json_val);
                params[k].json_val = val_json;
                free(key);
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            if (n_params == cap_params) {
                size_t nc = cap_params ? cap_params * 2 : 8;
                parsed_param_t *np_arr = (parsed_param_t *)realloc(params, nc * sizeof(parsed_param_t));
                if (!np_arr) { free(key); free(val_json); break; }
                params = np_arr;
                cap_params = nc;
            }
            params[n_params].key = key;
            params[n_params].key_len = kl;
            params[n_params].json_val = val_json;
            n_params++;
        }
    }

    sb_putc(out_args, '{');
    for (size_t i = 0; i < n_params; i++) {
        if (i > 0) sb_append(out_args, ", ", 2);
        sb_append_json_str(out_args, params[i].key, params[i].key_len);
        sb_append(out_args, ": ", 2);
        sb_append_cstr(out_args, params[i].json_val);
        free(params[i].key);
        free(params[i].json_val);
    }
    free(params);
    sb_putc(out_args, '}');

    if (out_args->oom) {
        free(fn_name);
        return false;
    }
    *out_name = fn_name;
    return true;
}

/* ---- Append bytes normalizing \r\n -> \n across arbitrary chunk splits ---- */
static void det_append_norm_crlf(q4_tool_detector_t *det, const char *s, size_t len) {
    sb_reserve(&det->scratch, len + 1);
    for (size_t i = 0; i < len; i++) {
        char c = s[i];
        if (det->pending_cr) {
            det->pending_cr = false;
            if (c == '\n') {
                sb_putc(&det->scratch, '\n');
                continue;
            }
            sb_putc(&det->scratch, '\r');
        }
        if (c == '\r') {
            det->pending_cr = true;
        } else {
            sb_putc(&det->scratch, c);
        }
    }
}

static void det_flush_pending_cr(q4_tool_detector_t *det) {
    if (det->pending_cr) {
        det->pending_cr = false;
        sb_putc(&det->scratch, '\r');
    }
}

static void det_emit_args_delta(q4_tool_detector_t *det, const char *frag, size_t len) {
    if (!frag || len == 0) return;
    sb_append(&det->cur_args, frag, len);
    if (det->on_evt && !det->cur_call_buffered) {
        q4_tool_evt_t ev;
        ev.kind = Q4_TEVT_ARGS_DELTA;
        ev.call_index = det->cur_call_idx;
        ev.name = det->cur_name;
        ev.text = frag;
        ev.text_len = len;
        det->on_evt(det->on_evt_user, &ev);
    }
}

/* Emit JSON-escaped string fragment in FSM_STREAM_STR_VAL while tracking line-anchored
 * embedded <function=NAME>\n / </function> nesting depth across chunk boundaries (BUG-3). */
static void det_emit_stream_str_chunk(q4_tool_detector_t *det, const char *s, size_t n) {
    if (!det || !s || n == 0u) return;
    size_t i = 0u;
    while (i < n) {
        if (det->cur_str_at_line_start) {
            size_t rem = n - i;
            if (rem >= 12u && memcmp(s + i, "<function=", 10u) == 0) {
                const char *gt = NULL;
                if (find_tag_header_end(s + i + 10u, rem - 10u, &gt) == 1 && gt) {
                    det->cur_str_fn_depth++;
                }
            } else if (rem >= 11u && memcmp(s + i, "</function>", 11u) == 0) {
                if (det->cur_str_fn_depth > 0u) det->cur_str_fn_depth--;
            }
        }
        const char *nl = (const char *)memchr(s + i, '\n', n - i);
        if (!nl) {
            det->cur_str_at_line_start = false;
            break;
        }
        det->cur_str_at_line_start = true;
        i = (size_t)((nl + 1) - s);
    }

    sb_t esc;
    sb_init(&esc);
    sb_append_json_str_body(&esc, s, n);
    if (esc.data && esc.len > 0u) det_emit_args_delta(det, esc.data, esc.len);
    sb_free(&esc);
    det->cur_str_emitted += n;
}

/* Strip a single trailing line-anchored "</function>" (and trailing newlines) from len. */
static size_t strip_tail_func_close(const char *buf, size_t len) {
    size_t eff = len;
    while (eff > 0u && buf[eff - 1u] == '\n') eff--;
    if (eff >= 11u && memcmp(buf + eff - 11u, "</function>", 11u) == 0 &&
        (eff == 11u || buf[eff - 12u] == '\n')) {
        eff -= 11u;
    }
    return eff;
}

/* Classify follower bytes after "</parameter>" at `after` during live streaming (!end_is_body_end):
 *  1 = confirmed "<parameter=KEY>\n" follower (when nested_fn == 0)
 *  0 = indeterminate OR tentative "</function>\n*" waiting for tok_tool_close / more bytes
 *      OR "<parameter=KEY>\n" while nested_fn > 0 waiting for inner </function> / tok_tool_close
 * -1 = definitely NOT a closing tag follower (literal "</parameter>" embedded inside string!) */
static int param_close_follower_state_stream(const char *buf, size_t len, size_t after,
                                             uint32_t nested_fn) {
    size_t peek = after;
    while (peek < len && buf[peek] == '\n') peek++;
    if (peek == len) return 0;
    size_t rem = len - peek;
    if (rem >= 11u) {
        if (memcmp(buf + peek, "<parameter=", 11u) == 0) {
            const char *gt = NULL;
            int hst = find_tag_header_end(buf + peek + 11u, len - (peek + 11u), &gt);
            if (hst == 0) return 0;
            if (hst < 0)  return -1;
            return (nested_fn > 0u) ? 0 : 1;
        }
        if (memcmp(buf + peek, "</function>", 11u) == 0) {
            size_t after_fn = peek + 11u;
            while (after_fn < len && buf[after_fn] == '\n') after_fn++;
            if (after_fn == len) return 0; /* Tentative close: hold until 248059 or more text */
            return -1; /* Non-newline text arrived after </function> -> embedded markup (BUG-3)! */
        }
        return -1;
    }
    if (memcmp("<parameter=", buf + peek, rem) == 0 ||
        memcmp("</function>", buf + peek, rem) == 0) {
        return 0; /* Partial prefix of valid follower: wait for more bytes */
    }
    return -1;
}

/* ---- Incremental Streaming XML->JSON FSM step (stream_args = true, follower-verified) ---- */
static void det_fsm_step_streaming_ex(q4_tool_detector_t *det, bool end_is_body_end) {
    for (;;) {
        const char *buf = det->scratch.data ? det->scratch.data : "";
        size_t len = det->scratch.data ? det->scratch.len : 0u;

        if (det->fsm == FSM_EXPECT_FUNC) {
            /* Strip optional leading '\n' right after <tool_call> */
            if (len > 0 && buf[0] == '\n') {
                sb_consume_front(&det->scratch, 1);
                continue;
            }
            if (len < 10) return;
            if (memcmp(buf, "<function=", 10) != 0) {
                det->fsm = FSM_SKIP_CALL;
                sb_clear(&det->scratch);
                return;
            }
            const char *gt_nl = NULL;
            int fhst = find_tag_header_end(buf + 10, len - 10, &gt_nl);
            if (fhst == 0) return;
            if (fhst < 0 || !gt_nl) {
                det->fsm = FSM_SKIP_CALL;
                sb_clear(&det->scratch);
                return;
            }

            const char *np = NULL;
            size_t nl = 0;
            trim_ascii_slice(buf + 10, (size_t)(gt_nl - (buf + 10)), &np, &nl);
            size_t consumed = (size_t)((gt_nl + 2) - buf);

            free(det->cur_name);
            det->cur_name = (nl > 0) ? dup_str_n(np, nl) : NULL;
            sb_consume_front(&det->scratch, consumed);

            if (!det->cur_name || !det_func_allowed(det, det->cur_name)) {
                free(det->cur_name);
                det->cur_name = NULL;
                det->fsm = FSM_SKIP_CALL;
                sb_clear(&det->scratch);
                return;
            }

            /* #105 + BUG-7: Buffer candidate repeat-name calls until </tool_call> verifies they
             * are not intra-turn or cross-turn duplicates so suppressed calls never leak SSE. */
            det->cur_call_buffered = det_has_prior_func_name(det, det->cur_name);
            det->cur_call_opened = true;
            det->cur_param_count = 0;
            sb_clear(&det->cur_args);
            sb_putc(&det->cur_args, '{');
            if (!det->cur_call_buffered) {
                det->cur_call_idx = det->next_emitted_call_idx++;
                if (det->on_evt) {
                    q4_tool_evt_t ev;
                    ev.kind = Q4_TEVT_CALL_OPEN;
                    ev.call_index = det->cur_call_idx;
                    ev.name = det->cur_name;
                    ev.text = "{";
                    ev.text_len = 1;
                    det->on_evt(det->on_evt_user, &ev);
                }
            }
            det->fsm = FSM_EXPECT_PARAM;
            continue;
        }

        if (det->fsm == FSM_EXPECT_PARAM) {
            if (len > 0 && buf[0] == '\n') {
                sb_consume_front(&det->scratch, 1);
                continue;
            }
            if (len == 0) return;
            /* Check for </function> */
            if (len >= 11 && memcmp(buf, "</function>", 11) == 0) {
                size_t adv = (len >= 12 && buf[11] == '\n') ? 12 : 11;
                sb_consume_front(&det->scratch, adv);
                det->fsm = FSM_EXPECT_CLOSE;
                continue;
            }
            if (len < 11 && memcmp("</function>", buf, len) == 0) return;

            /* Check for <parameter=KEY>\n */
            if (len < 11) {
                if (memcmp("<parameter=", buf, len) == 0) return;
                det->fsm = FSM_EXPECT_CLOSE;
                return;
            }
            if (memcmp(buf, "<parameter=", 11) != 0) {
                det->fsm = FSM_EXPECT_CLOSE;
                return;
            }
            const char *gt_nl = NULL;
            int phst = find_tag_header_end(buf + 11, len - 11, &gt_nl);
            if (phst == 0) return;
            if (phst < 0 || !gt_nl) {
                det->fsm = FSM_EXPECT_CLOSE;
                return;
            }

            const char *kp = NULL;
            size_t kl = 0;
            trim_ascii_slice(buf + 11, (size_t)(gt_nl - (buf + 11)), &kp, &kl);
            char *key = dup_str_n(kp, kl);
            size_t consumed = (size_t)((gt_nl + 2) - buf);
            sb_consume_front(&det->scratch, consumed);
            if (!key) { det->fsm = FSM_SKIP_CALL; return; }

            q4_jschema_type_t kind = det_param_type(det, det->cur_name, key);
            det->cur_param_kind = kind;

            sb_t pfx;
            sb_init(&pfx);
            if (det->cur_param_count > 0) sb_append(&pfx, ", ", 2);
            sb_append_json_str(&pfx, key, kl);
            sb_append(&pfx, ": ", 2);
            if (kind == Q4_JS_STRING) sb_putc(&pfx, '"');
            free(key);

            det->cur_param_count++;
            if (pfx.data && pfx.len > 0) det_emit_args_delta(det, pfx.data, pfx.len);
            sb_free(&pfx);

            det->cur_str_emitted = 0u;
            det->cur_str_fn_depth = 0u;
            det->cur_str_at_line_start = true;
            det->fsm = (kind == Q4_JS_STRING) ? FSM_STREAM_STR_VAL : FSM_BUF_TYPED_VAL;
            continue;
        }

        if (det->fsm == FSM_STREAM_STR_VAL) {
            if (len == 0) return;

            /* EOF path (tok_tool_close 248059 arrived): anchor final outer </function> from the
             * tail so embedded </parameter>\n</function> or <function=...>...</function> inside
             * string values resolves cleanly without truncation (BUG-3 / vllm#73537). */
            if (end_is_body_end) {
                size_t eff_len = strip_tail_func_close(buf, len);
                size_t prefix_skip = 0u;
                if (det->cur_str_fn_depth > 0u) {
                    /* Match any remaining open embedded <function=...> already emitted earlier */
                    uint32_t drem = det->cur_str_fn_depth;
                    size_t scan_f = 0u;
                    bool line_start = det->cur_str_at_line_start;
                    while (scan_f < eff_len && drem > 0u) {
                        if (line_start) {
                            size_t r = eff_len - scan_f;
                            if (r >= 12u && memcmp(buf + scan_f, "<function=", 10u) == 0) {
                                const char *gt = NULL;
                                if (find_tag_header_end(buf + scan_f + 10u, r - 10u, &gt) == 1 && gt) {
                                    drem++;
                                    scan_f = (size_t)((gt + 2) - buf);
                                    line_start = true;
                                    continue;
                                }
                            } else if (r >= 11u && memcmp(buf + scan_f, "</function>", 11u) == 0) {
                                drem--;
                                scan_f += 11u;
                                if (drem == 0u) {
                                    prefix_skip = scan_f;
                                    break;
                                }
                                line_start = false;
                                continue;
                            }
                        }
                        const char *nl = (const char *)memchr(buf + scan_f, '\n', eff_len - scan_f);
                        if (!nl) break;
                        scan_f = (size_t)((nl + 1) - buf);
                        line_start = true;
                    }
                    if (drem > 0u) {
                        /* Unbalanced <function=...> literal in string: do not skip past real close */
                        prefix_skip = 0u;
                    }
                    det->cur_str_fn_depth = 0u;
                }

                size_t rel_ve = 0u, rel_ac = 0u;
                if (find_parameter_close_ex(buf + prefix_skip, eff_len - prefix_skip,
                                            true, false, false, &rel_ve, &rel_ac)) {
                    size_t val_end = prefix_skip + rel_ve;
                    size_t after_c = prefix_skip + rel_ac;
                    if (val_end > 0u) det_emit_stream_str_chunk(det, buf, val_end);
                    sb_consume_front(&det->scratch, after_c);
                    det_emit_args_delta(det, "\"", 1u);
                    det->cur_str_fn_depth = 0u;
                    det->fsm = FSM_EXPECT_PARAM;
                    continue;
                }
                return;
            }

            /* Live streaming (!end_is_body_end): if we are inside an already-emitted embedded
             * <function=...> block (cur_str_fn_depth > 0) and a matching line-anchored </function>
             * with trailing non-newline bytes has arrived in buf, flush through that </function>
             * immediately so embedded parameters inside the example never stall streaming! */
            if (det->cur_str_fn_depth > 0u) {
                size_t scan_f = 0u;
                bool ls = det->cur_str_at_line_start;
                uint32_t drem = det->cur_str_fn_depth;
                size_t flush_end = 0u;
                while (scan_f < len) {
                    if (ls) {
                        size_t r = len - scan_f;
                        if (r >= 12u && memcmp(buf + scan_f, "<function=", 10u) == 0) {
                            const char *gt = NULL;
                            if (find_tag_header_end(buf + scan_f + 10u, r - 10u, &gt) == 1 && gt) {
                                drem++;
                                scan_f = (size_t)((gt + 2) - buf);
                                ls = true;
                                continue;
                            }
                        } else if (r >= 11u && memcmp(buf + scan_f, "</function>", 11u) == 0) {
                            size_t after_fn = scan_f + 11u;
                            while (after_fn < len && buf[after_fn] == '\n') after_fn++;
                            if (after_fn < len) {
                                /* Non-newline text follows this </function> -> definitely inner! */
                                drem--;
                                flush_end = scan_f + 11u;
                                scan_f += 11u;
                                ls = false;
                                if (drem == 0u) break;
                                continue;
                            }
                            break;
                        }
                    }
                    const char *nl = (const char *)memchr(buf + scan_f, '\n', len - scan_f);
                    if (!nl) break;
                    scan_f = (size_t)((nl + 1) - buf);
                    ls = true;
                }
                if (flush_end > 0u) {
                    det_emit_stream_str_chunk(det, buf, flush_end);
                    sb_consume_front(&det->scratch, flush_end);
                    continue;
                }
            }

            /* Unified </parameter> boundary scanner: holds tentative </parameter>\n</function>
             * (and inner </parameter>\n<parameter=...> when cur_str_fn_depth > 0) until resolved. */
            size_t scan = 0u;
            bool need_more = false;
            size_t hold_from = len;
            bool closed = false;

            while (scan < len) {
                const char *cand = find_mem(buf + scan, len - scan, "</parameter>", 12u);
                if (!cand) break;
                size_t c_off = (size_t)(cand - buf);

                /* Compute effective nested <function=...> depth at c_off (including any
                 * <function=...> / </function> already sitting in buf[0..c_off)). */
                uint32_t eff_depth = det->cur_str_fn_depth;
                {
                    size_t si = 0u;
                    bool sls = det->cur_str_at_line_start;
                    while (si < c_off) {
                        if (sls) {
                            size_t r = c_off - si;
                            if (r >= 12u && memcmp(buf + si, "<function=", 10u) == 0) {
                                const char *gt = NULL;
                                if (find_tag_header_end(buf + si + 10u, r - 10u, &gt) == 1 && gt) {
                                    eff_depth++;
                                    si = (size_t)((gt + 2) - buf);
                                    sls = true;
                                    continue;
                                }
                            } else if (r >= 11u && memcmp(buf + si, "</function>", 11u) == 0) {
                                if (eff_depth > 0u) eff_depth--;
                                si += 11u;
                                sls = false;
                                continue;
                            }
                        }
                        const char *nl = (const char *)memchr(buf + si, '\n', c_off - si);
                        if (!nl) break;
                        si = (size_t)((nl + 1) - buf);
                        sls = true;
                    }
                }

                size_t after = c_off + 12u;
                int fstate = param_close_follower_state_stream(buf, len, after, eff_depth);
                if (fstate == 1) {
                    size_t val_end = (c_off > 0u && buf[c_off - 1u] == '\n') ? (c_off - 1u) : c_off;
                    size_t after_c = (after < len && buf[after] == '\n') ? (after + 1u) : after;
                    if (val_end > 0u) det_emit_stream_str_chunk(det, buf, val_end);
                    sb_consume_front(&det->scratch, after_c);
                    det_emit_args_delta(det, "\"", 1u);
                    det->cur_str_fn_depth = 0u;
                    det->fsm = FSM_EXPECT_PARAM;
                    closed = true;
                    break;
                }
                if (fstate == 0) {
                    hold_from = (c_off > 0u && buf[c_off - 1u] == '\n') ? (c_off - 1u) : c_off;
                    need_more = true;
                    break;
                }
                scan = c_off + 1u;
            }
            if (closed) continue;

            size_t safe_n = 0u;
            if (need_more) {
                safe_n = hold_from;
            } else {
                size_t hold1 = suffix_prefix_len(buf, len, "\n</parameter>", 13u);
                size_t hold2 = suffix_prefix_len(buf, len, "</parameter>", 12u);
                size_t hold3 = suffix_prefix_len(buf, len, "\n<function=", 11u);
                size_t hold4 = suffix_prefix_len(buf, len, "<function=", 10u);
                size_t hold5 = suffix_prefix_len(buf, len, "\n</function>", 12u);
                size_t hold6 = suffix_prefix_len(buf, len, "</function>", 11u);
                size_t hold = hold1;
                if (hold2 > hold) hold = hold2;
                if (hold3 > hold) hold = hold3;
                if (hold4 > hold) hold = hold4;
                if (hold5 > hold) hold = hold5;
                if (hold6 > hold) hold = hold6;
                safe_n = len - hold;
            }
            /* Avoid splitting an incomplete line-anchored "<function=NAME" header before ">\n" */
            if (safe_n > 0u) {
                size_t last_nl = safe_n;
                while (last_nl > 0u && buf[last_nl - 1u] != '\n') last_nl--;
                bool line_starts_at = (last_nl > 0u) ? true : det->cur_str_at_line_start;
                if (line_starts_at && safe_n - last_nl >= 10u &&
                    memcmp(buf + last_nl, "<function=", 10u) == 0) {
                    const char *gt = NULL;
                    if (find_tag_header_end(buf + last_nl + 10u, safe_n - (last_nl + 10u), &gt) == 0) {
                        safe_n = last_nl;
                    }
                }
            }
            if (safe_n > 0u) {
                det_emit_stream_str_chunk(det, buf, safe_n);
                sb_consume_front(&det->scratch, safe_n);
            }
            return;
        }

        if (det->fsm == FSM_BUF_TYPED_VAL) {
            if (len == 0) return;
            bool is_json_kind = (det->cur_param_kind == Q4_JS_OBJECT ||
                                 det->cur_param_kind == Q4_JS_ARRAY ||
                                 det->cur_param_kind == Q4_JS_UNKNOWN);
            size_t scan_len = end_is_body_end ? strip_tail_func_close(buf, len) : len;
            size_t raw_n = 0u, after_c = 0u;
            if (!find_parameter_close_ex(buf, scan_len, end_is_body_end, is_json_kind,
                                         false, &raw_n, &after_c)) {
                return;
            }
            sb_t dec;
            sb_init(&dec);
            decode_value_to_json(buf, raw_n, det->cur_param_kind, &dec);
            if (dec.data && dec.len > 0) det_emit_args_delta(det, dec.data, dec.len);
            sb_free(&dec);
            sb_consume_front(&det->scratch, after_c);
            det->fsm = FSM_EXPECT_PARAM;
            continue;
        }

        /* FSM_EXPECT_CLOSE or FSM_SKIP_CALL: wait for tok_tool_close */
        return;
    }
}

static void det_fsm_step_streaming(q4_tool_detector_t *det) {
    det_fsm_step_streaming_ex(det, false);
}

/* Strip optional trailing closing XML tags when 248059 arrives without final '\n' */
static size_t trim_eof_param_close(const char *buf, size_t len) {
    while (len > 0 && buf[len - 1] == '\n') len--;
    if (len >= 11 && memcmp(buf + len - 11, "</function>", 11) == 0) {
        len -= 11;
        while (len > 0 && buf[len - 1] == '\n') len--;
    }
    if (len >= 12 && memcmp(buf + len - 12, "</parameter>", 12) == 0) {
        len -= 12;
        if (len > 0 && buf[len - 1] == '\n') len--;
    }
    return len;
}

void q4_tool_detector_seed_prefill(q4_tool_detector_t *det, const char *forced_tool_name) {
    if (!det) return;
    if (det->token_id_anchored) {
        (void)q4_tool_detector_push_token(det, det->tok_tool_open, 2, "<tool_call>", 11);
        if (forced_tool_name && forced_tool_name[0]) {
            size_t fl = strlen(forced_tool_name);
            char *p = (char *)malloc(fl + 16);
            if (p) {
                int n = snprintf(p, fl + 16, "\n<function=%s>\n", forced_tool_name);
                if (n > 0) (void)q4_tool_detector_push_token(det, 0, 2, p, (size_t)n);
                free(p);
            }
        } else {
            (void)q4_tool_detector_push_token(det, 0, 2, "\n", 1);
        }
    } else {
        if (forced_tool_name && forced_tool_name[0]) {
            size_t fl = strlen(forced_tool_name);
            char *p = (char *)malloc(fl + 32);
            if (p) {
                int n = snprintf(p, fl + 32, "<tool_call>\n<function=%s>\n", forced_tool_name);
                if (n > 0) q4_tool_detector_push_text(det, p, (size_t)n);
                free(p);
            }
        } else {
            q4_tool_detector_push_text(det, "<tool_call>\n", 12);
        }
    }
}

/* BUG-2d: Cleanly close an already-opened non-buffered streaming tool call before
 * re-opening on a nested 248058 or aborting at EOF, preventing unclosed SSE JSON. */
static void det_close_aborted_stream_call(q4_tool_detector_t *det) {
    if (!det || !det->cur_call_opened || det->cur_call_buffered) return;
    if (det->fsm == FSM_STREAM_STR_VAL) {
        det_emit_args_delta(det, "\"", 1u);
    } else if (det->fsm == FSM_BUF_TYPED_VAL) {
        det_emit_args_delta(det, "null", 4u);
    }
    det_emit_args_delta(det, "}", 1u);
    if (det->on_evt) {
        q4_tool_evt_t ev;
        ev.kind       = Q4_TEVT_CALL_CLOSE;
        ev.call_index = det->cur_call_idx;
        ev.name       = det->cur_name;
        ev.text       = det->cur_args.data ? det->cur_args.data : "{}";
        ev.text_len   = det->cur_args.data ? det->cur_args.len : 2u;
        det->on_evt(det->on_evt_user, &ev);
    }
}

bool q4_tool_detector_push_token(q4_tool_detector_t *det,
                                 int32_t token_id,
                                 int stream_kind,
                                 const char *utf8,
                                 size_t utf8_len) {
    if (!det) return true;
    if (det->stopped_parallel || det->stopped_dup_loop) return false;
    if (stream_kind != 2) return true; /* Never trigger on reasoning (1) or control (0) */

    if (!det->token_id_anchored) {
        if (utf8 && utf8_len > 0) q4_tool_detector_push_text(det, utf8, utf8_len);
        return !det->stopped_parallel && !det->stopped_dup_loop;
    }

    if (det->tok_tool_open >= 0 && token_id == det->tok_tool_open) {
        if (det->in_call && det->cur_call_opened && !det->cur_call_buffered) {
            det_close_aborted_stream_call(det);
        }
        /* If q4_think_stream_push flushed incomplete UTF-8 before "<tool_call>", emit prefix */
        if (!det->in_call && utf8 && utf8_len > 11 &&
            memcmp(utf8 + utf8_len - 11, "<tool_call>", 11) == 0) {
            det_emit_normal(det, utf8, utf8_len - 11);
        }
        det->in_call = true;
        det->seen_tool_open = true;
        det->pending_cr = false;
        det->cur_call_opened = false;
        det->cur_call_buffered = false;
        det->cur_param_count = 0;
        det->cur_str_fn_depth = 0u;
        det->cur_str_at_line_start = true;
        free(det->cur_name);
        det->cur_name = NULL;
        sb_clear(&det->scratch);
        sb_clear(&det->cur_args);
        det->fsm = det->stream_args ? FSM_EXPECT_FUNC : FSM_NORMAL;
        return true;
    }

    if (det->tok_tool_close >= 0 && token_id == det->tok_tool_close) {
        if (!det->in_call) return true;
        if (utf8 && utf8_len > 12 &&
            memcmp(utf8 + utf8_len - 12, "</tool_call>", 12) == 0) {
            det_append_norm_crlf(det, utf8, utf8_len - 12);
        }
        det_flush_pending_cr(det);

        if (det->stream_args) {
            det_fsm_step_streaming_ex(det, true);
            if (det->cur_call_opened) {
                const char *buf = det->scratch.data ? det->scratch.data : "";
                size_t len = det->scratch.data ? det->scratch.len : 0u;
                if (det->fsm == FSM_STREAM_STR_VAL) {
                    size_t rem = trim_eof_param_close(buf, len);
                    if (rem > 0) {
                        sb_t esc;
                        sb_init(&esc);
                        sb_append_json_str_body(&esc, buf, rem);
                        if (esc.data && esc.len > 0) det_emit_args_delta(det, esc.data, esc.len);
                        sb_free(&esc);
                    }
                    det_emit_args_delta(det, "\"", 1);
                } else if (det->fsm == FSM_BUF_TYPED_VAL) {
                    bool is_json_kind = (det->cur_param_kind == Q4_JS_OBJECT ||
                                         det->cur_param_kind == Q4_JS_ARRAY ||
                                         det->cur_param_kind == Q4_JS_UNKNOWN);
                    size_t eff_len = strip_tail_func_close(buf, len);
                    size_t rem = 0, ac = 0;
                    if (!find_parameter_close_ex(buf, eff_len, true, is_json_kind, false, &rem, &ac)) {
                        rem = trim_eof_param_close(buf, len);
                    }
                    sb_t dec;
                    sb_init(&dec);
                    decode_value_to_json(buf, rem, det->cur_param_kind, &dec);
                    if (dec.data && dec.len > 0) det_emit_args_delta(det, dec.data, dec.len);
                    sb_free(&dec);
                }
                det_emit_args_delta(det, "}", 1);
                det_record_call(det, det->cur_name,
                                det->cur_args.data ? det->cur_args.data : "{}",
                                det->cur_args.data ? det->cur_args.len : 2,
                                det->cur_call_buffered /* emit OPEN now if buffered, else already emitted */);
            }
        } else {
            char *fn_name = NULL;
            sb_t args_json;
            sb_init(&args_json);
            if (parse_call_body_to_json(det,
                                        det->scratch.data ? det->scratch.data : "",
                                        det->scratch.data ? det->scratch.len : 0u,
                                        &fn_name, &args_json)) {
                det_record_call(det, fn_name,
                                args_json.data ? args_json.data : "{}",
                                args_json.data ? args_json.len : 2,
                                true);
                free(fn_name);
            }
            sb_free(&args_json);
        }

        det->in_call = false;
        det->fsm = FSM_NORMAL;
        det->cur_call_opened = false;
        det->cur_call_buffered = false;
        det->cur_str_fn_depth = 0u;
        det->cur_str_at_line_start = true;
        free(det->cur_name);
        det->cur_name = NULL;
        sb_clear(&det->scratch);
        sb_clear(&det->cur_args);

        if (!det->parallel_tool_calls && det->n_calls >= 1) {
            det->stopped_parallel = true;
            return false;
        }
        if (det->stopped_dup_loop) {
            return false;
        }
        return true;
    }

    /* Ordinary content token (not 248058/248059) */
    if (!det->in_call) {
        if (utf8 && utf8_len > 0) det_emit_normal(det, utf8, utf8_len);
        return true;
    }

    if (utf8 && utf8_len > 0) {
        det_append_norm_crlf(det, utf8, utf8_len);
        if (det->stream_args) det_fsm_step_streaming(det);
    }
    return true;
}

/* Classify "<tool_call>" at buf[open_off..len) in raw text mode (may contain \r\n):
 *   1 = valid Qwen4 tool call header ("<tool_call>\r?\n?<function=NAME>\r?\n" with non-empty
 *       single-line NAME followed by "<parameter=" / "</function>" or EOF)
 *   0 = indeterminate (need more chunks; only when !is_eof)
 *  -1 = definitely NOT a real tool call (prose "<tool_call>" or malformed header -> normal text) */
static int text_tool_open_state(const char *buf, size_t len, size_t open_off, bool is_eof) {
    size_t p = open_off + 11u;
    if (p >= len) return is_eof ? -1 : 0;

    if (buf[p] == '\r') {
        if (p + 1u >= len) return is_eof ? -1 : 0;
        if (buf[p + 1u] != '\n') return -1;
        p += 2u;
    } else if (buf[p] == '\n') {
        p += 1u;
    }
    if (p >= len) return is_eof ? -1 : 0;

    size_t rem = len - p;
    if (rem < 10u) {
        if (memcmp("<function=", buf + p, rem) == 0) return is_eof ? -1 : 0;
        return -1;
    }
    if (memcmp(buf + p, "<function=", 10u) != 0) return -1;

    size_t name_start = p + 10u;
    size_t gt_off = 0u;
    size_t after_hdr = 0u;
    bool found_gt = false;
    for (size_t i = name_start; i < len; i++) {
        char c = buf[i];
        if (c == '\n' || c == '\r') return -1;
        if (c == '>') {
            if (i + 1u >= len) return is_eof ? -1 : 0;
            if (buf[i + 1u] == '\n') {
                gt_off = i;
                after_hdr = i + 2u;
                found_gt = true;
                break;
            }
            if (buf[i + 1u] == '\r') {
                if (i + 2u >= len) return is_eof ? -1 : 0;
                if (buf[i + 2u] == '\n') {
                    gt_off = i;
                    after_hdr = i + 3u;
                    found_gt = true;
                    break;
                }
            }
            return -1;
        }
    }
    if (!found_gt) return is_eof ? -1 : 0;

    const char *np = NULL;
    size_t nl = 0u;
    trim_ascii_slice(buf + name_start, gt_off - name_start, &np, &nl);
    if (nl == 0u) return -1;

    size_t q = after_hdr;
    while (q < len) {
        if (buf[q] == '\n') { q++; continue; }
        if (buf[q] == '\r' && q + 1u < len && buf[q + 1u] == '\n') { q += 2u; continue; }
        if (buf[q] == '\r' && q + 1u == len) return is_eof ? -1 : 0;
        break;
    }
    if (q < len) {
        size_t qrem = len - q;
        size_t cmp_n = (qrem < 11u) ? qrem : 11u;
        bool may_param = (memcmp(buf + q, "<parameter=", cmp_n) == 0);
        bool may_fend  = (memcmp(buf + q, "</function>", cmp_n) == 0);
        if (!may_param && !may_fend) return -1;
        if (qrem < 11u && !is_eof) return 0;
    }
    return 1;
}

static bool text_has_nested_tool_call_header(const char *buf, size_t len, size_t open_off) {
    size_t p = open_off + 11u;
    if (p < len && buf[p] == '\r' && p + 1u < len && buf[p + 1u] == '\n') p += 2u;
    else if (p < len && buf[p] == '\n') p += 1u;
    return (len - p >= 10u && memcmp(buf + p, "<function=", 10u) == 0);
}

static bool text_close_has_fn_prefix(const char *buf, size_t body_start, size_t c_off) {
    size_t fn_end = c_off;
    bool has_nl = false;
    if (fn_end > body_start && buf[fn_end - 1u] == '\n') {
        fn_end--;
        has_nl = true;
        if (fn_end > body_start && buf[fn_end - 1u] == '\r') fn_end--;
    }
    return has_nl &&
           fn_end >= body_start + 11u &&
           memcmp(buf + fn_end - 11u, "</function>", 11u) == 0 &&
           (fn_end - 11u == body_start || buf[fn_end - 12u] == '\n');
}

/* ---- Structural depth-balanced scan for complete <tool_call>...</tool_call> in text mode ---- */
static bool find_text_tool_call_end(const char *buf, size_t len, size_t open_pos,
                                    size_t *out_body_start, size_t *out_body_end,
                                    size_t *out_after_close) {
    /* open_pos points to "<tool_call>" (11 bytes) */
    size_t body_start = open_pos + 11u;
    if (body_start >= len) return false;

    size_t depth = 1u;
    size_t scan = body_start;
    while (scan < len) {
        const char *p_open  = find_mem(buf + scan, len - scan, "<tool_call>", 11u);
        const char *p_close = find_mem(buf + scan, len - scan, "</tool_call>", 12u);
        if (!p_close) return false;
        if (p_open && p_open < p_close) {
            size_t o_off = (size_t)(p_open - buf);
            if (text_has_nested_tool_call_header(buf, len, o_off)) depth++;
            scan = o_off + 11u;
            continue;
        }
        size_t c_off = (size_t)(p_close - buf);
        if (text_close_has_fn_prefix(buf, body_start, c_off)) {
            if (depth == 1u) {
                /* BUG-3: If a bare embedded "</parameter>\n</function>\n</tool_call>" appears
                 * inside a string arg without an inner "<tool_call>\n<function=", there will be
                 * another "</parameter>" + "</function>\r?\n</tool_call>" before any next real
                 * "<tool_call>\r?\n?<function=". Skip inner close when that tail exists! */
                size_t probe = c_off + 12u;
                const char *next_open = NULL;
                size_t op_scan = probe;
                while (op_scan < len) {
                    const char *op_c = find_mem(buf + op_scan, len - op_scan, "<tool_call>", 11u);
                    if (!op_c) break;
                    size_t oo = (size_t)(op_c - buf);
                    if (text_has_nested_tool_call_header(buf, len, oo)) {
                        next_open = op_c;
                        break;
                    }
                    op_scan = oo + 11u;
                }
                size_t seg_end = next_open ? (size_t)(next_open - buf) : len;
                bool has_outer_tail = false;
                if (seg_end > probe &&
                    find_mem(buf + probe, seg_end - probe, "</parameter>", 12u) != NULL) {
                    size_t cl_scan = probe;
                    while (cl_scan < seg_end) {
                        const char *cl2 = find_mem(buf + cl_scan, seg_end - cl_scan, "</tool_call>", 12u);
                        if (!cl2) break;
                        size_t c2 = (size_t)(cl2 - buf);
                        if (text_close_has_fn_prefix(buf, probe, c2)) {
                            has_outer_tail = true;
                            break;
                        }
                        cl_scan = c2 + 12u;
                    }
                }
                if (has_outer_tail) {
                    scan = c_off + 12u;
                    continue;
                }
                *out_body_start  = body_start;
                *out_body_end    = c_off; /* Includes </function>\r?\n */
                *out_after_close = c_off + 12u;
                return true;
            }
            if (depth > 1u) depth--;
        }
        scan = c_off + 12u;
    }
    return false;
}

static void normalize_crlf_into(const char *src, size_t len, sb_t *dst) {
    sb_clear(dst);
    sb_reserve(dst, len);
    for (size_t i = 0; i < len; i++) {
        if (src[i] == '\r' && i + 1 < len && src[i + 1] == '\n') continue;
        sb_putc(dst, src[i]);
    }
}

static void det_process_text_buf(q4_tool_detector_t *det, bool is_eof) {
    const char *buf = det->text_buf.data ? det->text_buf.data : "";
    size_t len = det->text_buf.data ? det->text_buf.len : 0u;

    while (det->parse_pos < len && !det->stopped_parallel && !det->stopped_dup_loop) {
        const char *op = find_mem(buf + det->parse_pos, len - det->parse_pos, "<tool_call>", 11u);
        if (!op) {
            if (!det->seen_tool_open) {
                size_t hold = is_eof ? 0u : q4_partial_open_suffix(buf, len);
                size_t safe_end = len - hold;
                if (safe_end > det->normal_pos) {
                    det_emit_normal(det, buf + det->normal_pos, safe_end - det->normal_pos);
                    det->normal_pos = safe_end;
                }
                det->parse_pos = det->normal_pos;
            }
            return;
        }

        size_t open_off = (size_t)(op - buf);
        if (!det->seen_tool_open && open_off > det->normal_pos) {
            det_emit_normal(det, buf + det->normal_pos, open_off - det->normal_pos);
            det->normal_pos = open_off;
        }
        det->parse_pos = open_off;

        int ostate = text_tool_open_state(buf, len, open_off, is_eof);
        if (ostate == 0) {
            return; /* Partial header ("<tool_call>\n<func...") — wait for more chunks */
        }
        if (ostate < 0) {
            /* BUG-2a: Literal prose "<tool_call>" without valid "<function=NAME>\n" header */
            if (!det->seen_tool_open) {
                det_emit_normal(det, buf + open_off, 11u);
                det->normal_pos = open_off + 11u;
            }
            det->parse_pos = open_off + 11u;
            continue;
        }

        size_t b_start = 0u, b_end = 0u, after_close = 0u;
        if (!find_text_tool_call_end(buf, len, open_off, &b_start, &b_end, &after_close)) {
            if (!is_eof) return;
            /* BUG-2b: At EOF, if a later "<tool_call>" closes validly, do not let an unclosed
             * prose example "<tool_call>\n<function=...>" capture across and drop the real call. */
            bool later_real = false;
            size_t probe = open_off + 11u;
            while (probe < len) {
                const char *op2 = find_mem(buf + probe, len - probe, "<tool_call>", 11u);
                if (!op2) break;
                size_t o2 = (size_t)(op2 - buf);
                size_t bs2 = 0u, be2 = 0u, ac2 = 0u;
                if (text_tool_open_state(buf, len, o2, true) == 1 &&
                    find_text_tool_call_end(buf, len, o2, &bs2, &be2, &ac2)) {
                    later_real = true;
                    break;
                }
                probe = o2 + 11u;
            }
            if (later_real) {
                if (!det->seen_tool_open) {
                    det_emit_normal(det, buf + open_off, 11u);
                    det->normal_pos = open_off + 11u;
                }
                det->parse_pos = open_off + 11u;
                continue;
            }
            det->seen_tool_open = true;
            det->incomplete = true;
            return;
        }

        sb_t norm_body;
        sb_init(&norm_body);
        normalize_crlf_into(buf + b_start, b_end - b_start, &norm_body);

        char *fn_name = NULL;
        sb_t args_json;
        sb_init(&args_json);
        if (parse_call_body_to_json(det,
                                    norm_body.data ? norm_body.data : "",
                                    norm_body.data ? norm_body.len : 0u,
                                    &fn_name, &args_json)) {
            det->seen_tool_open = true;
            det_record_call(det, fn_name,
                            args_json.data ? args_json.data : "{}",
                            args_json.data ? args_json.len : 2u,
                            true);
            free(fn_name);
        } else {
            det->seen_tool_open = true;
        }
        sb_free(&args_json);
        sb_free(&norm_body);

        det->parse_pos = after_close;
        if (!det->parallel_tool_calls && det->n_calls >= 1u) {
            det->stopped_parallel = true;
            break;
        }
    }
}

void q4_tool_detector_push_text(q4_tool_detector_t *det,
                                const char *chunk, size_t chunk_len) {
    if (!det || !chunk || chunk_len == 0 || det->stopped_parallel || det->stopped_dup_loop) return;
    sb_append(&det->text_buf, chunk, chunk_len);
    if (det->text_buf.oom) return;
    det_process_text_buf(det, false);
}

void q4_tool_detector_finish(q4_tool_detector_t *det, bool truncated_by_length) {
    if (!det) return;
    if (det->token_id_anchored) {
        if (det->in_call) {
            if (det->cur_call_opened && !det->cur_call_buffered) {
                det_close_aborted_stream_call(det);
            }
            det->incomplete = true;
            det->in_call = false;
            det->fsm = FSM_NORMAL;
            det->cur_call_opened = false;
            det->cur_call_buffered = false;
            det->cur_str_fn_depth = 0u;
            det->cur_str_at_line_start = true;
            free(det->cur_name);
            det->cur_name = NULL;
            sb_clear(&det->scratch);
            sb_clear(&det->cur_args);
            fprintf(stderr, "[q4-npu] warn: incomplete <tool_call> at %s\n",
                    truncated_by_length ? "length" : "eos");
        }
        return;
    }

    /* Text-only mode finish */
    det_process_text_buf(det, true);
    if (det->incomplete) {
        fprintf(stderr, "[q4-npu] warn: incomplete <tool_call> at %s\n",
                truncated_by_length ? "length" : "eos");
    }
}

int q4_tool_detector_parse_full(const q4_tool_def_t *tools,
                                size_t n_tools,
                                const char *text,
                                size_t text_len,
                                char **out_normal_text,
                                q4_tool_call_item_t **out_calls,
                                size_t *out_n_calls) {
    if (out_normal_text) *out_normal_text = NULL;
    if (out_calls) *out_calls = NULL;
    if (out_n_calls) *out_n_calls = 0;

    q4_tool_detector_cfg_t cfg;
    q4_tool_detector_cfg_default(&cfg);
    cfg.tools = tools;
    cfg.n_tools = n_tools;
    cfg.stream_args = false;
    cfg.token_id_anchored = false;
    cfg.parallel_tool_calls = true;

    q4_tool_detector_t *det = q4_tool_detector_create(&cfg);
    if (!det) return -1;

    if (text && text_len > 0) q4_tool_detector_push_text(det, text, text_len);
    q4_tool_detector_finish(det, false);

    if (out_normal_text) {
        size_t nl = 0;
        const char *ns = q4_tool_detector_normal_text(det, &nl);
        *out_normal_text = dup_str_n(ns ? ns : "", nl);
    }
    if (out_calls && out_n_calls && det->n_calls > 0) {
        *out_calls = det->calls;
        *out_n_calls = det->n_calls;
        det->calls = NULL;
        det->n_calls = 0;
        det->cap_calls = 0;
    }
    q4_tool_detector_destroy(det);
    return 0;
}

size_t q4_tool_detector_call_count(const q4_tool_detector_t *det) {
    return det ? det->n_calls : 0;
}

const q4_tool_call_item_t *q4_tool_detector_call(const q4_tool_detector_t *det, size_t idx) {
    if (!det || idx >= det->n_calls) return NULL;
    return &det->calls[idx];
}

const char *q4_tool_detector_normal_text(const q4_tool_detector_t *det, size_t *out_len) {
    if (!det || !det->normal_accum.data) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = det->normal_accum.len;
    return det->normal_accum.data;
}

bool q4_tool_detector_incomplete(const q4_tool_detector_t *det) {
    return det ? det->incomplete : false;
}

bool q4_tool_detector_stopped_parallel(const q4_tool_detector_t *det) {
    return det ? det->stopped_parallel : false;
}

bool q4_tool_detector_stopped_dup_loop(const q4_tool_detector_t *det) {
    return det ? det->stopped_dup_loop : false;
}

size_t q4_tool_detector_dup_suppressed_count(const q4_tool_detector_t *det) {
    return det ? det->dup_suppressed : 0u;
}
