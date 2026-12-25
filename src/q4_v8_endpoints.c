/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_endpoints.c - Harmony V8 Live Core Engine Endpoints & Chat Hooks
 *
 * Connects Harmony V8's three clean-room C11 engines into the HTTP server:
 *   - #201 q4_quran_tajweed (POST /v1/harmony/quran/tajweed)
 *   - #204 q4_notes_mem     (GET/POST/PUT/DELETE /v1/harmony/notes,
 *                            POST /v1/harmony/notes/query, chat <user_notes>)
 *   - #208 q4_salient_kv    (POST /v1/harmony/salient/scan,
 *                            chat Regime-3 prefill noise compaction)
 *
 * Locking & concurrency discipline (TSan-clean):
 *   - `notes_rwlock` is a single leaf rwlock guarding notes store lifecycle,
 *     notes_db_path, and the lightweight live_ids tracking array.
 *   - `enable_auto_notes`, `enable_noise_gate`, and all telemetry counters are
 *     lock-free C11 `_Atomic` values.
 *   - Zero external dependencies beyond libc + pthread; zero ARM64 base-C ISA leaks.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_v8_endpoints.h"
#include "q4_notes_mem.h"
#include "q4_quran_tajweed.h"
#include "q4_quran_verify.h"
#include "q4_salient_kv.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* =========================================================================
 * 0. Internal Constants, Secure Zero & Growable String Buffer
 * ========================================================================= */

#define EP_MAX_JSON_RESP_BYTES      (8u * 1024u * 1024u)
#define EP_MAX_REQ_JSON_DEPTH       64
#define EP_MAX_NOTES_LIST_LIMIT     1024u
#define EP_NOISE_MIN_PREFILL_BYTES  128u

/* Read-only journal framing constants matching q4_notes_mem.c v1 for live-ID seed */
#define EP_NM_FILE_HDR_BYTES        16u
#define EP_NM_REC_HDR_BYTES         28u
#define EP_NM_REC_CRC_BYTES         4u
#define EP_NM_FILE_MAGIC_LE         0x4D4E3451u /* "Q4NM" */
#define EP_NM_REC_MAGIC_LE          0x524E3451u /* "Q4NR" */
#define EP_NM_OP_PUT                1u
#define EP_NM_OP_EDIT               2u
#define EP_NM_OP_ERASE              3u
#define EP_NM_MAX_SCAN_BYTES        (64u * 1024u * 1024u)

static void ep_secure_zero(void *ptr, size_t len) {
    if (!ptr || len == 0u) return;
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t i = 0u; i < len; i++) p[i] = 0u;
}

typedef struct ep_sbuf {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} ep_sbuf_t;

static void ep_sbuf_free(ep_sbuf_t *b) {
    if (!b) return;
    if (b->data) {
        ep_secure_zero(b->data, b->len);
        free(b->data);
    }
    b->data = NULL;
    b->len  = 0u;
    b->cap  = 0u;
    b->oom  = false;
}

static bool ep_sbuf_reserve(ep_sbuf_t *b, size_t extra) {
    if (!b || b->oom) return false;
    if (extra > EP_MAX_JSON_RESP_BYTES || b->len > EP_MAX_JSON_RESP_BYTES - extra) {
        b->oom = true;
        return false;
    }
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return true;
    size_t nc = b->cap ? b->cap : 512u;
    while (nc < need) {
        if (nc > (EP_MAX_JSON_RESP_BYTES + 1u) / 2u) {
            nc = need;
            break;
        }
        nc *= 2u;
    }
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) {
        b->oom = true;
        return false;
    }
    if (b->len == 0u) nd[0] = '\0';
    b->data = nd;
    b->cap  = nc;
    return true;
}

static void ep_sbuf_append(ep_sbuf_t *b, const char *s, size_t n) {
    if (!b || b->oom || n == 0u || !s) return;
    if (!ep_sbuf_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void ep_sbuf_puts(ep_sbuf_t *b, const char *s) {
    if (s) ep_sbuf_append(b, s, strlen(s));
}

/* Strict RFC 3629 + RFC 8259 UTF-8 JSON string serializer */
static void ep_sbuf_json_utf8(ep_sbuf_t *b, const char *s, size_t n) {
    const uint8_t *u = (const uint8_t *)(s ? s : "");
    ep_sbuf_append(b, "\"", 1u);
    size_t i = 0u;
    while (i < n && !b->oom) {
        const uint8_t c = u[i];
        if (c < 0x80u) {
            switch (c) {
                case '"':  ep_sbuf_append(b, "\\\"", 2u); break;
                case '\\': ep_sbuf_append(b, "\\\\", 2u); break;
                case '\b': ep_sbuf_append(b, "\\b", 2u);  break;
                case '\f': ep_sbuf_append(b, "\\f", 2u);  break;
                case '\n': ep_sbuf_append(b, "\\n", 2u);  break;
                case '\r': ep_sbuf_append(b, "\\r", 2u);  break;
                case '\t': ep_sbuf_append(b, "\\t", 2u);  break;
                default:
                    if (c < 0x20u) {
                        char esc[8];
                        int en = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                        if (en == 6) ep_sbuf_append(b, esc, 6u);
                    } else {
                        ep_sbuf_append(b, (const char *)&c, 1u);
                    }
                    break;
            }
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u < n && (u[i + 1u] & 0xC0u) == 0x80u) {
                ep_sbuf_append(b, (const char *)(u + i), 2u);
                i += 2u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                !(c == 0xE0u && u[i + 1u] < 0xA0u) &&
                !(c == 0xEDu && u[i + 1u] >= 0xA0u)) {
                ep_sbuf_append(b, (const char *)(u + i), 3u);
                i += 3u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                (u[i + 3u] & 0xC0u) == 0x80u &&
                !(c == 0xF0u && u[i + 1u] < 0x90u) &&
                !(c == 0xF4u && u[i + 1u] >= 0x90u)) {
                ep_sbuf_append(b, (const char *)(u + i), 4u);
                i += 4u;
            } else {
                ep_sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else {
            ep_sbuf_append(b, "\\ufffd", 6u);
            i += 1u;
        }
    }
    ep_sbuf_append(b, "\"", 1u);
}

static void ep_sbuf_json_cstr(ep_sbuf_t *b, const char *s) {
    ep_sbuf_json_utf8(b, s ? s : "", s ? strlen(s) : 0u);
}

/* =========================================================================
 * 1. Minimal Strict RFC 8259 JSON Validator & Parser (No NFC Collapse)
 * ========================================================================= */

typedef struct ep_jcur {
    const char *p;
    const char *end;
} ep_jcur_t;

static void ep_jws(ep_jcur_t *c) {
    while (c->p < c->end &&
           (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) {
        c->p++;
    }
}

static int ep_hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static bool ep_jparse_u4(ep_jcur_t *c, uint32_t *out) {
    if (c->end - c->p < 4) return false;
    uint32_t v = 0u;
    for (int i = 0; i < 4; i++) {
        int h = ep_hex_val(c->p[i]);
        if (h < 0) return false;
        v = (v << 4u) | (uint32_t)h;
    }
    c->p += 4;
    *out = v;
    return true;
}

static void ep_sbuf_append_utf8_cp(ep_sbuf_t *b, uint32_t cp) {
    if (cp >= 0xD800u && cp <= 0xDFFFu) cp = 0xFFFDu;
    char u[4];
    if (cp < 0x80u) {
        u[0] = (char)cp;
        ep_sbuf_append(b, u, 1u);
    } else if (cp < 0x800u) {
        u[0] = (char)(0xC0u | (cp >> 6u));
        u[1] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append(b, u, 2u);
    } else if (cp < 0x10000u) {
        u[0] = (char)(0xE0u | (cp >> 12u));
        u[1] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        u[2] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append(b, u, 3u);
    } else if (cp <= 0x10FFFFu) {
        u[0] = (char)(0xF0u | (cp >> 18u));
        u[1] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
        u[2] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
        u[3] = (char)(0x80u | (cp & 0x3Fu));
        ep_sbuf_append(b, u, 4u);
    }
}

static bool ep_jvalidate_val(ep_jcur_t *c, int depth) {
    if (depth > EP_MAX_REQ_JSON_DEPTH) return false;
    ep_jws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            unsigned char u = (unsigned char)*c->p++;
            if (u == '"') return true;
            if (u < 0x20u) return false;
            if (u == '\\') {
                if (c->p >= c->end) return false;
                char e = *c->p++;
                switch (e) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n':  case 'r': case 't':
                        break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!ep_jparse_u4(c, &cp)) return false;
                        break;
                    }
                    default:
                        return false;
                }
            }
        }
        return false;
    }
    if (ch == '{') {
        c->p++;
        ep_jws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        for (;;) {
            ep_jws(c);
            if (c->p >= c->end || *c->p != '"') return false;
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == '}') { c->p++; return true; }
            return false;
        }
    }
    if (ch == '[') {
        c->p++;
        ep_jws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        for (;;) {
            if (!ep_jvalidate_val(c, depth + 1)) return false;
            ep_jws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; return true; }
            return false;
        }
    }
    if (ch == 't') {
        if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return true; }
        return false;
    }
    if (ch == 'f') {
        if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
        return false;
    }
    if (ch == 'n') {
        if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
        return false;
    }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (ch == '-') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        }
        if (*c->p == '0') {
            c->p++;
        } else {
            if (*c->p < '1' || *c->p > '9') return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
            c->p++;
            if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        return true;
    }
    return false;
}

static bool ep_jvalidate_object(const char *buf, size_t len) {
    if (!buf || len == 0u) return false;
    ep_jcur_t c = { buf, buf + len };
    ep_jws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    if (!ep_jvalidate_val(&c, 0)) return false;
    ep_jws(&c);
    return (c.p == c.end);
}

static char *ep_jparse_string(ep_jcur_t *c, size_t *out_len) {
    if (out_len) *out_len = 0u;
    ep_jws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    ep_sbuf_t b = {0};
    if (!ep_sbuf_reserve(&b, 32u)) return NULL;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (b.oom) { ep_sbuf_free(&b); return NULL; }
            if (out_len) *out_len = b.len;
            return b.data ? b.data : strdup("");
        }
        if (ch == '\\' && c->p < c->end) {
            char e = *c->p++;
            switch (e) {
                case '"':  ep_sbuf_append(&b, "\"", 1u); break;
                case '\\': ep_sbuf_append(&b, "\\", 1u); break;
                case '/':  ep_sbuf_append(&b, "/", 1u);  break;
                case 'b':  ep_sbuf_append(&b, "\b", 1u); break;
                case 'f':  ep_sbuf_append(&b, "\f", 1u); break;
                case 'n':  ep_sbuf_append(&b, "\n", 1u); break;
                case 'r':  ep_sbuf_append(&b, "\r", 1u); break;
                case 't':  ep_sbuf_append(&b, "\t", 1u); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!ep_jparse_u4(c, &cp)) { ep_sbuf_free(&b); return NULL; }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                            const char *save_p = c->p;
                            c->p += 2;
                            uint32_t lo = 0u;
                            if (ep_jparse_u4(c, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                            } else {
                                c->p = save_p;
                                cp = 0xFFFDu;
                            }
                        } else {
                            cp = 0xFFFDu;
                        }
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        cp = 0xFFFDu;
                    }
                    ep_sbuf_append_utf8_cp(&b, cp);
                    break;
                }
                default:
                    ep_sbuf_free(&b);
                    return NULL;
            }
        } else {
            ep_sbuf_append(&b, &ch, 1u);
        }
        if (b.oom) { ep_sbuf_free(&b); return NULL; }
    }
    ep_sbuf_free(&b);
    return NULL;
}

static bool ep_jparse_u64(ep_jcur_t *c, uint64_t *out) {
    ep_jws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t v = 0ULL;
    const char *start = c->p;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
        c->p++;
    }
    if (c->p == start) return false;
    /* Reject fractional/scientific numbers where integer is required */
    if (c->p < c->end && (*c->p == '.' || *c->p == 'e' || *c->p == 'E')) return false;
    *out = v;
    return true;
}

static bool ep_jparse_bool(ep_jcur_t *c, bool *out) {
    ep_jws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = true;
        return true;
    }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = false;
        return true;
    }
    return false;
}

static bool ep_jskip_val(ep_jcur_t *c, int depth) {
    return ep_jvalidate_val(c, depth);
}

/* =========================================================================
 * 2. Response Construction Helpers & Query-String Parameter Parser
 * ========================================================================= */

void q4_v8_ep_resp_free(q4_v8_ep_resp_t *resp) {
    if (!resp) return;
    if (resp->body) {
        ep_secure_zero(resp->body, resp->body_len);
        free(resp->body);
    }
    resp->body        = NULL;
    resp->body_len    = 0u;
    resp->http_status = 0;
    resp->status_text = NULL;
}

static int ep_resp_set_sbuf(q4_v8_ep_resp_t *out, int status, const char *stxt, ep_sbuf_t *b) {
    if (!out) { ep_sbuf_free(b); return -1; }
    memset(out, 0, sizeof(*out));
    if (!b || b->oom || !b->data) {
        ep_sbuf_free(b);
        const char *fallback = "{\"error\":{\"message\":\"Internal memory error\",\"type\":\"server_error\"}}";
        out->http_status = 500;
        out->status_text = "Internal Server Error";
        out->body        = strdup(fallback);
        out->body_len    = out->body ? strlen(out->body) : 0u;
        return -1;
    }
    out->http_status = status;
    out->status_text = stxt;
    out->body        = b->data;
    out->body_len    = b->len;
    b->data          = NULL;
    b->len           = 0u;
    b->cap           = 0u;
    return 0;
}

static int ep_resp_err(q4_v8_ep_resp_t *out, int status, const char *stxt,
                       const char *etype, const char *code, const char *msg) {
    ep_sbuf_t b = {0};
    ep_sbuf_puts(&b, "{\"error\":{\"message\":");
    ep_sbuf_json_cstr(&b, msg ? msg : "Request error");
    ep_sbuf_puts(&b, ",\"type\":");
    ep_sbuf_json_cstr(&b, etype ? etype : "invalid_request_error");
    if (code && code[0]) {
        ep_sbuf_puts(&b, ",\"code\":");
        ep_sbuf_json_cstr(&b, code);
    }
    ep_sbuf_puts(&b, "}}");
    return ep_resp_set_sbuf(out, status, stxt, &b);
}

static bool ep_parse_u64_strict(const char *s, size_t len, uint64_t *out) {
    if (!s || len == 0u || !out) return false;
    uint64_t v = 0ULL;
    for (size_t i = 0u; i < len; i++) {
        if (s[i] < '0' || s[i] > '9') return false;
        uint64_t d = (uint64_t)(s[i] - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
    }
    *out = v;
    return true;
}

/* Parse unsigned integer query parameter `?key=123&...`.
 * Returns: 1 if found and valid, 0 if absent, -1 if present but malformed. */
static int ep_query_param_u64(const char *qs, const char *key, uint64_t *out) {
    if (!qs || !qs[0] || !key || !key[0] || !out) return 0;
    const size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t plen = amp ? (size_t)(amp - p) : strlen(p);
        if (plen > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = plen - klen - 1u;
            if (!ep_parse_u64_strict(v, vlen, out)) return -1;
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

static bool ep_parse_env_bool(const char *val, bool *out) {
    if (!val || !val[0] || !out) return false;
    if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
        strcasecmp(val, "on") == 0 || strcasecmp(val, "yes") == 0) {
        *out = true;
        return true;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "off") == 0 || strcasecmp(val, "no") == 0) {
        *out = false;
        return true;
    }
    return false;
}

/* =========================================================================
 * 3. Controller Struct, Lifecycle & Lazy Notes Store Management
 * ========================================================================= */

struct q4_v8_endpoints {
    pthread_rwlock_t notes_rwlock;
    char             notes_db_path[Q4_V8_EP_NOTES_PATH_MAX];
    bool             notes_in_memory;
    bool             notes_open_attempted;
    q4_notes_mem_t  *notes_mem;

    /* Lightweight live note ID set for O(N_live) GET /v1/harmony/notes listing */
    uint64_t        *live_ids;
    size_t           live_ids_len;
    size_t           live_ids_cap;

    size_t           auto_notes_top_k;
    size_t           auto_notes_max_bytes;

    _Atomic bool     enable_auto_notes;
    _Atomic bool     enable_noise_gate;

    /* Canonical offline Hafs Uthmani Quran verifier DB (HQUR v1, lazy-loaded) */
    pthread_rwlock_t quran_rwlock;
    char             quran_db_path[Q4_V8_EP_NOTES_PATH_MAX];
    bool             quran_open_attempted;
    q4_quran_db_t   *quran_db;

    /* Lock-free telemetry counters */
    _Atomic uint64_t tajweed_requests;
    _Atomic uint64_t tajweed_words_analyzed;
    _Atomic uint64_t tajweed_rules_found;
    _Atomic uint64_t quran_verify_requests;
    _Atomic uint64_t quran_lookup_requests;
    _Atomic uint64_t notes_queries;
    _Atomic uint64_t notes_chat_injections;
    _Atomic uint64_t salient_scans;
    _Atomic uint64_t noise_chunks_shed;
    _Atomic uint64_t noise_bytes_shed;
    _Atomic uint64_t noise_gate_compactions;
};

void q4_v8_ep_cfg_default(q4_v8_ep_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->notes_db_path        = NULL;
    cfg->notes_in_memory      = false;
    cfg->enable_auto_notes    = false;
    cfg->enable_noise_gate    = false;
    cfg->auto_notes_top_k     = Q4_V8_EP_DEFAULT_NOTES_TOP_K;
    cfg->auto_notes_max_bytes = Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES;
}

void q4_v8_ep_cfg_apply_env(q4_v8_ep_cfg_t *cfg) {
    if (!cfg) return;
    const char *db = getenv("HARMONY_NOTES_DB");
    if (db && db[0]) {
        cfg->notes_db_path = db;
    }
    bool v = false;
    const char *an = getenv("HARMONY_AUTO_NOTES");
    if (ep_parse_env_bool(an, &v)) {
        cfg->enable_auto_notes = v;
    }
    const char *ng = getenv("HARMONY_V8_NOISE_GATE");
    if (ep_parse_env_bool(ng, &v)) {
        cfg->enable_noise_gate = v;
    }
}

static bool ep_live_ids_add_locked(q4_v8_endpoints_t *ep, uint64_t id) {
    if (!ep || id == 0ULL) return false;
    for (size_t i = 0u; i < ep->live_ids_len; i++) {
        if (ep->live_ids[i] == id) return true;
    }
    if (ep->live_ids_len == ep->live_ids_cap) {
        size_t nc = ep->live_ids_cap ? ep->live_ids_cap * 2u : 32u;
        if (nc > (size_t)Q4_NOTES_DEFAULT_MAX_NOTES) nc = (size_t)Q4_NOTES_DEFAULT_MAX_NOTES;
        if (nc <= ep->live_ids_cap) return false;
        uint64_t *nids = (uint64_t *)realloc(ep->live_ids, nc * sizeof(uint64_t));
        if (!nids) return false;
        ep->live_ids     = nids;
        ep->live_ids_cap = nc;
    }
    ep->live_ids[ep->live_ids_len++] = id;
    return true;
}

static void ep_live_ids_remove_locked(q4_v8_endpoints_t *ep, uint64_t id) {
    if (!ep || id == 0ULL) return;
    for (size_t i = 0u; i < ep->live_ids_len; i++) {
        if (ep->live_ids[i] == id) {
            ep->live_ids[i] = ep->live_ids[ep->live_ids_len - 1u];
            ep->live_ids_len--;
            return;
        }
    }
}

static uint16_t ep_rd16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t ep_rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static uint64_t ep_rd64_le(const uint8_t *p) {
    return ((uint64_t)ep_rd32_le(p)) | ((uint64_t)ep_rd32_le(p + 4u) << 32u);
}

/* Reconstruct live_ids cleanly when reopening an existing persisted Q4NM journal. */
static void ep_seed_live_ids_from_journal_locked(q4_v8_endpoints_t *ep) {
    ep->live_ids_len = 0u;
    if (!ep->notes_mem) return;

    q4_notes_stats_t st;
    if (q4_notes_get_stats(ep->notes_mem, &st) != Q4_NOTES_OK || st.live_notes == 0u) {
        return;
    }

    if (ep->notes_db_path[0] != '\0') {
        int fd = open(ep->notes_db_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd >= 0) {
            struct stat fst;
            if (fstat(fd, &fst) == 0 && S_ISREG(fst.st_mode) &&
                fst.st_size >= (off_t)EP_NM_FILE_HDR_BYTES &&
                (uint64_t)fst.st_size <= EP_NM_MAX_SCAN_BYTES) {
                size_t flen = (size_t)fst.st_size;
                uint8_t *fbuf = (uint8_t *)malloc(flen);
                if (fbuf) {
                    size_t got = 0u;
                    while (got < flen) {
                        ssize_t r = read(fd, fbuf + got, flen - got);
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            break;
                        }
                        if (r == 0) break;
                        got += (size_t)r;
                    }
                    if (got >= EP_NM_FILE_HDR_BYTES && ep_rd32_le(fbuf) == EP_NM_FILE_MAGIC_LE) {
                        size_t off = EP_NM_FILE_HDR_BYTES;
                        while (off + EP_NM_REC_HDR_BYTES + EP_NM_REC_CRC_BYTES <= got) {
                            const uint8_t *rec = fbuf + off;
                            if (ep_rd32_le(rec) != EP_NM_REC_MAGIC_LE) break;
                            uint8_t  op   = rec[4];
                            uint16_t slen = ep_rd16_le(rec + 6u);
                            uint16_t blen = ep_rd16_le(rec + 8u);
                            uint16_t tlen = ep_rd16_le(rec + 10u);
                            uint64_t id   = ep_rd64_le(rec + 12u);
                            size_t payload = (size_t)slen + (size_t)blen + (size_t)tlen;
                            size_t rtot = EP_NM_REC_HDR_BYTES + payload + EP_NM_REC_CRC_BYTES;
                            if (rtot > got - off) break;
                            if (op == EP_NM_OP_PUT || op == EP_NM_OP_EDIT) {
                                (void)ep_live_ids_add_locked(ep, id);
                            } else if (op == EP_NM_OP_ERASE) {
                                ep_live_ids_remove_locked(ep, id);
                            }
                            off += rtot;
                        }
                    }
                    ep_secure_zero(fbuf, flen);
                    free(fbuf);
                }
            }
            close(fd);
        }
    }

    /* Fallback bounded sequential probe if any live IDs remain undiscovered */
    if (ep->live_ids_len < (size_t)st.live_notes) {
        uint64_t limit = (uint64_t)st.rev_seq + (uint64_t)st.total_slots + 64ULL;
        if (limit > 100000ULL) limit = 100000ULL;
        for (uint64_t cand = 1ULL; cand <= limit && ep->live_ids_len < (size_t)st.live_notes; cand++) {
            q4_note_copy_t tmp;
            if (q4_notes_get(ep->notes_mem, cand, &tmp) == Q4_NOTES_OK) {
                q4_notes_free_copy(&tmp);
                (void)ep_live_ids_add_locked(ep, cand);
            }
        }
    }
}

static bool ep_notes_is_configured_locked(const q4_v8_endpoints_t *ep) {
    if (!ep) return false;
    return ep->notes_in_memory || (ep->notes_db_path[0] != '\0');
}

/* Must be called with notes_rwlock held for WRITE. */
static bool ep_notes_ensure_open_wrlocked(q4_v8_endpoints_t *ep) {
    if (!ep) return false;
    if (ep->notes_mem != NULL) return true;
    if (!ep_notes_is_configured_locked(ep)) return false;

    ep->notes_open_attempted = true;
    q4_notes_opts_t nopts;
    q4_notes_default_opts(&nopts);
    nopts.sync_on_write     = true;
    nopts.compact_on_erase  = true; /* Immediate true zero-scrubbing disk compaction on DELETE! */
    nopts.auto_compact_dead = 16u;

    const char *jpath = ep->notes_in_memory ? NULL : ep->notes_db_path;
    q4_notes_mem_t *mem = NULL;
    if (q4_notes_open_ex(jpath, &nopts, &mem) != Q4_NOTES_OK || !mem) {
        return false;
    }
    ep->notes_mem = mem;
    ep_seed_live_ids_from_journal_locked(ep);
    return true;
}

/* Fast-path rdlock check with lazy upgrade to wrlock ONLY when configured & not yet open.
 * Returns true if ep->notes_mem is open and caller now holds notes_rwlock for READ!
 * Returns false if unconfigured or open failed (caller does NOT hold lock). */
static bool ep_notes_acquire_rdlock(q4_v8_endpoints_t *ep) {
    if (!ep) return false;
    pthread_rwlock_rdlock(&ep->notes_rwlock);
    if (ep->notes_mem != NULL) return true;
    bool may_open = ep_notes_is_configured_locked(ep);
    pthread_rwlock_unlock(&ep->notes_rwlock);
    if (!may_open) return false;

    pthread_rwlock_wrlock(&ep->notes_rwlock);
    bool ok = ep_notes_ensure_open_wrlocked(ep);
    pthread_rwlock_unlock(&ep->notes_rwlock);
    if (!ok) return false;

    pthread_rwlock_rdlock(&ep->notes_rwlock);
    if (ep->notes_mem != NULL) return true;
    pthread_rwlock_unlock(&ep->notes_rwlock);
    return false;
}

q4_v8_endpoints_t *q4_v8_endpoints_create(const q4_v8_ep_cfg_t *cfg) {
    q4_v8_endpoints_t *ep = (q4_v8_endpoints_t *)calloc(1u, sizeof(*ep));
    if (!ep) return NULL;

    if (pthread_rwlock_init(&ep->notes_rwlock, NULL) != 0) {
        free(ep);
        return NULL;
    }
    if (pthread_rwlock_init(&ep->quran_rwlock, NULL) != 0) {
        pthread_rwlock_destroy(&ep->notes_rwlock);
        free(ep);
        return NULL;
    }

    q4_v8_ep_cfg_t local_cfg;
    if (cfg) {
        local_cfg = *cfg;
    } else {
        q4_v8_ep_cfg_default(&local_cfg);
    }

    ep->auto_notes_top_k = (local_cfg.auto_notes_top_k > 0u &&
                            local_cfg.auto_notes_top_k <= Q4_V8_EP_MAX_NOTES_TOP_K)
                         ? local_cfg.auto_notes_top_k : Q4_V8_EP_DEFAULT_NOTES_TOP_K;
    ep->auto_notes_max_bytes = (local_cfg.auto_notes_max_bytes >= Q4_V8_EP_MIN_NOTES_MAX_BYTES &&
                                local_cfg.auto_notes_max_bytes <= Q4_V8_EP_MAX_NOTES_MAX_BYTES)
                             ? local_cfg.auto_notes_max_bytes : Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES;
    ep->notes_in_memory = local_cfg.notes_in_memory;
    if (local_cfg.notes_db_path && local_cfg.notes_db_path[0]) {
        snprintf(ep->notes_db_path, sizeof(ep->notes_db_path), "%s", local_cfg.notes_db_path);
    }

    atomic_init(&ep->enable_auto_notes, local_cfg.enable_auto_notes);
    atomic_init(&ep->enable_noise_gate, local_cfg.enable_noise_gate);
    atomic_init(&ep->tajweed_requests, 0ULL);
    atomic_init(&ep->tajweed_words_analyzed, 0ULL);
    atomic_init(&ep->tajweed_rules_found, 0ULL);
    atomic_init(&ep->quran_verify_requests, 0ULL);
    atomic_init(&ep->quran_lookup_requests, 0ULL);
    atomic_init(&ep->notes_queries, 0ULL);
    atomic_init(&ep->notes_chat_injections, 0ULL);
    atomic_init(&ep->salient_scans, 0ULL);
    atomic_init(&ep->noise_chunks_shed, 0ULL);
    atomic_init(&ep->noise_bytes_shed, 0ULL);
    atomic_init(&ep->noise_gate_compactions, 0ULL);

    /* Strictly lazy: do NOT open notes_mem here (0 overhead when unconfigured!) */
    return ep;
}

void q4_v8_endpoints_destroy(q4_v8_endpoints_t *ep) {
    if (!ep) return;
    if (ep->notes_mem) {
        q4_notes_close(ep->notes_mem);
        ep->notes_mem = NULL;
    }
    if (ep->live_ids) {
        ep_secure_zero(ep->live_ids, ep->live_ids_cap * sizeof(uint64_t));
        free(ep->live_ids);
        ep->live_ids = NULL;
    }
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
        ep->quran_db = NULL;
    }
    pthread_rwlock_destroy(&ep->quran_rwlock);
    pthread_rwlock_destroy(&ep->notes_rwlock);
    ep_secure_zero(ep, sizeof(*ep));
    free(ep);
}

int q4_v8_endpoints_set_config(q4_v8_endpoints_t *ep, const q4_v8_ep_cfg_t *cfg) {
    if (!ep || !cfg) return -1;
    if (cfg->notes_db_path && strlen(cfg->notes_db_path) >= sizeof(ep->notes_db_path)) {
        return -1;
    }

    pthread_rwlock_wrlock(&ep->notes_rwlock);

    const char *new_path = (cfg->notes_db_path && cfg->notes_db_path[0]) ? cfg->notes_db_path : "";
    bool path_changed = (strcmp(ep->notes_db_path, new_path) != 0) ||
                        (ep->notes_in_memory != cfg->notes_in_memory);
    if (path_changed) {
        if (ep->notes_mem) {
            q4_notes_close(ep->notes_mem);
            ep->notes_mem = NULL;
        }
        ep->live_ids_len         = 0u;
        ep->notes_open_attempted = false;
        ep->notes_in_memory      = cfg->notes_in_memory;
        snprintf(ep->notes_db_path, sizeof(ep->notes_db_path), "%s", new_path);
    }

    if (cfg->auto_notes_top_k > 0u && cfg->auto_notes_top_k <= Q4_V8_EP_MAX_NOTES_TOP_K) {
        ep->auto_notes_top_k = cfg->auto_notes_top_k;
    }
    if (cfg->auto_notes_max_bytes >= Q4_V8_EP_MIN_NOTES_MAX_BYTES &&
        cfg->auto_notes_max_bytes <= Q4_V8_EP_MAX_NOTES_MAX_BYTES) {
        ep->auto_notes_max_bytes = cfg->auto_notes_max_bytes;
    }

    atomic_store_explicit(&ep->enable_auto_notes, cfg->enable_auto_notes, memory_order_release);
    atomic_store_explicit(&ep->enable_noise_gate, cfg->enable_noise_gate, memory_order_release);

    pthread_rwlock_unlock(&ep->notes_rwlock);
    return 0;
}

void q4_v8_endpoints_get_config(const q4_v8_endpoints_t *ep,
                                q4_v8_ep_cfg_t *out_cfg,
                                char *path_buf,
                                size_t path_cap) {
    if (!out_cfg) return;
    q4_v8_ep_cfg_default(out_cfg);
    if (path_buf && path_cap > 0u) path_buf[0] = '\0';
    if (!ep) return;

    q4_v8_endpoints_t *m = (q4_v8_endpoints_t *)ep;
    pthread_rwlock_rdlock(&m->notes_rwlock);
    out_cfg->notes_in_memory      = m->notes_in_memory;
    out_cfg->auto_notes_top_k     = m->auto_notes_top_k;
    out_cfg->auto_notes_max_bytes = m->auto_notes_max_bytes;
    if (path_buf && path_cap > 0u && m->notes_db_path[0] != '\0') {
        snprintf(path_buf, path_cap, "%s", m->notes_db_path);
        out_cfg->notes_db_path = path_buf;
    }
    pthread_rwlock_unlock(&m->notes_rwlock);

    out_cfg->enable_auto_notes = atomic_load_explicit(&ep->enable_auto_notes, memory_order_acquire);
    out_cfg->enable_noise_gate = atomic_load_explicit(&ep->enable_noise_gate, memory_order_acquire);
}

/* =========================================================================
 * 4. Endpoint 1: POST /v1/harmony/quran/tajweed (#201)
 * ========================================================================= */

int q4_v8_ep_handle_quran_tajweed(q4_v8_endpoints_t *ep,
                                  const char *req_body,
                                  size_t req_len,
                                  q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char  *text      = NULL;
    size_t text_len  = 0u;
    bool   has_text  = false;
    size_t max_bytes = Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES;
    bool   parse_err = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++; /* skip '{' */
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "text") == 0) {
            free(text);
            text = ep_jparse_string(&c, &text_len);
            if (!text) { free(k); parse_err = true; break; }
            has_text = true;
        } else if (strcmp(k, "max_bytes") == 0) {
            uint64_t mb = 0ULL;
            if (!ep_jparse_u64(&c, &mb)) { free(k); parse_err = true; break; }
            if (mb == 0ULL) {
                max_bytes = Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES;
            } else if (mb < Q4_V8_EP_MIN_TAJWEED_MAX_BYTES) {
                max_bytes = Q4_V8_EP_MIN_TAJWEED_MAX_BYTES;
            } else if (mb > Q4_V8_EP_MAX_TAJWEED_MAX_BYTES) {
                max_bytes = Q4_V8_EP_MAX_TAJWEED_MAX_BYTES;
            } else {
                max_bytes = (size_t)mb;
            }
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (parse_err || !has_text || !text) {
        free(text);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_text", "JSON body requires string field \"text\" (and optional integer \"max_bytes\")");
    }

    if (text_len > Q4_QURAN_MAX_INPUT_BYTES) {
        free(text);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "text_too_large", "Input text exceeds 256 KiB Tajweed analysis limit");
    }

    q4_quran_analysis_t an;
    q4_quran_analysis_init(&an);
    if (q4_quran_analyze_uthmani(text, text_len, &an) != 0) {
        q4_quran_analysis_free(&an);
        free(text);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "tajweed_failed", "Failed to analyze Uthmani text");
    }
    free(text);

    char *ctx_buf = (char *)malloc(max_bytes + 1u);
    if (!ctx_buf) {
        q4_quran_analysis_free(&an);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "oom", "Out of memory allocating context block");
    }
    size_t ctx_len = q4_quran_format_context_block(&an, ctx_buf, max_bytes);

    if (ep) {
        atomic_fetch_add_explicit(&ep->tajweed_requests, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->tajweed_words_analyzed, (uint64_t)an.word_count, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->tajweed_rules_found, (uint64_t)an.rule_count, memory_order_relaxed);
    }

    ep_sbuf_t b = {0};
    char hdr[384];
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"status\":\"ok\",\"engine\":\"q4_quran_tajweed_hafs_v2\","
                      "\"word_count\":%zu,\"line_count\":%u,\"waqf_count\":%zu,"
                      "\"rule_count\":%zu,\"ayah_marker_count\":%u,\"sajdah_count\":%u,"
                      "\"legacy_kfgqpc_normalized\":%s,\"truncated\":%s,\"words\":[",
                      an.word_count, an.line_count, an.waqf_count,
                      an.rule_count, an.ayah_marker_count, an.sajdah_count,
                      an.legacy_kfgqpc_normalized ? "true" : "false",
                      (an.truncated_flags != Q4_QURAN_TRUNC_NONE) ? "true" : "false");
    if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);

    for (size_t i = 0u; i < an.word_count && !b.oom; i++) {
        const q4_quran_word_t *w = &an.words[i];
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        char wpre[128];
        int wn = snprintf(wpre, sizeof(wpre),
                          "{\"index\":%u,\"line\":%u,\"word_in_line\":%u,\"uthmani\":",
                          w->word_index, w->line_index, w->word_in_line);
        if (wn > 0 && (size_t)wn < sizeof(wpre)) ep_sbuf_append(&b, wpre, (size_t)wn);
        ep_sbuf_json_utf8(&b, w->uthmani, w->uthmani_len);
        ep_sbuf_puts(&b, ",\"base\":");
        ep_sbuf_json_utf8(&b, w->base, w->base_len);
        const char *tw = q4_quran_waqf_code(w->trailing_waqf);
        char wsuf[192];
        int sn = snprintf(wsuf, sizeof(wsuf),
                          ",\"grapheme_count\":%u,\"harakat_count\":%u,\"mark_flags\":%u,"
                          "\"trailing_waqf\":\"%s\",\"followed_by_ayah_end\":%s}",
                          (unsigned)w->grapheme_count, (unsigned)w->harakat_count,
                          w->mark_flags, tw, w->followed_by_ayah_end ? "true" : "false");
        if (sn > 0 && (size_t)sn < sizeof(wsuf)) ep_sbuf_append(&b, wsuf, (size_t)sn);
    }

    ep_sbuf_puts(&b, "],\"waqf\":[");
    for (size_t i = 0u; i < an.waqf_count && !b.oom; i++) {
        const q4_quran_waqf_event_t *we = &an.waqfs[i];
        const char *wcode = q4_quran_waqf_code(we->type);
        const char *war   = q4_quran_waqf_name_ar(we->type);
        const char *wsym  = q4_quran_waqf_symbol(we->type);
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_sbuf_puts(&b, "{\"type\":");
        ep_sbuf_json_cstr(&b, wcode);
        ep_sbuf_puts(&b, ",\"code\":");
        ep_sbuf_json_cstr(&b, wcode);
        ep_sbuf_puts(&b, ",\"ar\":");
        ep_sbuf_json_cstr(&b, war);
        ep_sbuf_puts(&b, ",\"symbol\":");
        ep_sbuf_json_cstr(&b, wsym);
        char wtail[160];
        int tn = snprintf(wtail, sizeof(wtail),
                          ",\"codepoint\":%u,\"after_word_index\":%u,"
                          "\"line_index\":%u,\"muanaqah_pair_id\":%u}",
                          we->codepoint, we->after_word_index,
                          we->line_index, we->muanaqah_pair_id);
        if (tn > 0 && (size_t)tn < sizeof(wtail)) ep_sbuf_append(&b, wtail, (size_t)tn);
    }

    ep_sbuf_puts(&b, "],\"rules\":[");
    for (size_t i = 0u; i < an.rule_count && !b.oom; i++) {
        const q4_quran_tajweed_event_t *re = &an.rules[i];
        const char *rcode = q4_quran_tajweed_code(re->rule);
        const char *rar   = q4_quran_tajweed_name_ar(re->rule);
        const char *ren   = q4_quran_tajweed_name_en(re->rule);
        const char *mcol  = q4_quran_tajweed_mushaf_color_key(q4_quran_tajweed_mushaf_color(re->rule));
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_sbuf_puts(&b, "{\"code\":");
        ep_sbuf_json_cstr(&b, rcode);
        ep_sbuf_puts(&b, ",\"name_ar\":");
        ep_sbuf_json_cstr(&b, rar);
        ep_sbuf_puts(&b, ",\"name_en\":");
        ep_sbuf_json_cstr(&b, ren);
        ep_sbuf_puts(&b, ",\"mushaf_color\":");
        ep_sbuf_json_cstr(&b, mcol);
        char rtail[320];
        int rn = snprintf(rtail, sizeof(rtail),
                          ",\"word_index\":%u,\"next_word_index\":%u,\"line_index\":%u,"
                          "\"grapheme_index\":%u,\"byte_start\":%zu,\"byte_end\":%zu,"
                          "\"harakat_min\":%u,\"harakat_max\":%u,"
                          "\"is_cross_word\":%s,\"crosses_optional_waqf\":%s}",
                          re->word_index, re->next_word_index, re->line_index,
                          (unsigned)re->grapheme_index, re->byte_start, re->byte_end,
                          (unsigned)re->harakat_min, (unsigned)re->harakat_max,
                          re->is_cross_word ? "true" : "false",
                          re->crosses_optional_waqf ? "true" : "false");
        if (rn > 0 && (size_t)rn < sizeof(rtail)) ep_sbuf_append(&b, rtail, (size_t)rn);
    }

    ep_sbuf_puts(&b, "],\"context_block\":");
    ep_sbuf_json_utf8(&b, ctx_buf, ctx_len);
    char ctail[64];
    int cn = snprintf(ctail, sizeof(ctail), ",\"context_block_bytes\":%zu}", ctx_len);
    if (cn > 0 && (size_t)cn < sizeof(ctail)) ep_sbuf_append(&b, ctail, (size_t)cn);

    free(ctx_buf);
    q4_quran_analysis_free(&an);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

/* =========================================================================
 * 5. Endpoint 2: Editable Bilingual User Notes CRUD & Query (#204)
 * ========================================================================= */

static void ep_append_note_json(ep_sbuf_t *b, const q4_note_copy_t *nc,
                                bool with_score, double score) {
    char pfx[160];
    int pn = 0;
    if (with_score) {
        double safe_sc = isfinite(score) ? score : 0.0;
        pn = snprintf(pfx, sizeof(pfx),
                      "{\"id\":%llu,\"score\":%.6f,\"rev_seq\":%u,\"updated_sec\":%u,\"subject\":",
                      (unsigned long long)nc->id, safe_sc, nc->rev_seq, nc->updated_sec);
    } else {
        pn = snprintf(pfx, sizeof(pfx),
                      "{\"id\":%llu,\"rev_seq\":%u,\"updated_sec\":%u,\"subject\":",
                      (unsigned long long)nc->id, nc->rev_seq, nc->updated_sec);
    }
    if (pn > 0 && (size_t)pn < sizeof(pfx)) ep_sbuf_append(b, pfx, (size_t)pn);
    ep_sbuf_json_cstr(b, nc->subject ? nc->subject : "");
    ep_sbuf_puts(b, ",\"body\":");
    ep_sbuf_json_cstr(b, nc->body ? nc->body : "");
    ep_sbuf_puts(b, ",\"tags\":");
    ep_sbuf_json_cstr(b, nc->tags ? nc->tags : "");
    ep_sbuf_append(b, "}", 1u);
}

static int ep_cmp_note_copy_desc(const void *a, const void *b) {
    const q4_note_copy_t *na = (const q4_note_copy_t *)a;
    const q4_note_copy_t *nb = (const q4_note_copy_t *)b;
    if (na->rev_seq > nb->rev_seq) return -1;
    if (na->rev_seq < nb->rev_seq) return 1;
    if (na->id < nb->id) return -1;
    if (na->id > nb->id) return 1;
    return 0;
}

static int ep_resp_notes_not_configured(q4_v8_ep_resp_t *out) {
    return ep_resp_err(out, 503, "Service Unavailable", "service_unavailable",
                       "notes_not_configured",
                       "Notes store not configured (pass --notes-db <path> or set HARMONY_NOTES_DB)");
}

int q4_v8_ep_handle_notes_get(q4_v8_endpoints_t *ep,
                              const char *query_str,
                              q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    uint64_t single_id = 0ULL;
    int has_id = ep_query_param_u64(query_str, "id", &single_id);
    if (has_id < 0 || (has_id == 1 && single_id == 0ULL)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_id", "Query parameter \"id\" must be a positive integer");
    }

    uint64_t limit_u64 = EP_MAX_NOTES_LIST_LIMIT;
    int has_limit = ep_query_param_u64(query_str, "limit", &limit_u64);
    if (has_limit < 0) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_limit", "Query parameter \"limit\" must be an unsigned integer");
    }
    if (limit_u64 > EP_MAX_NOTES_LIST_LIMIT) limit_u64 = EP_MAX_NOTES_LIST_LIMIT;

    uint64_t offset_u64 = 0ULL;
    int has_offset = ep_query_param_u64(query_str, "offset", &offset_u64);
    if (has_offset < 0) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_offset", "Query parameter \"offset\" must be an unsigned integer");
    }

    if (!ep_notes_acquire_rdlock(ep)) {
        return ep_resp_notes_not_configured(out);
    }

    if (has_id == 1) {
        q4_note_copy_t nc;
        memset(&nc, 0, sizeof(nc));
        int grc = q4_notes_get(ep->notes_mem, single_id, &nc);
        pthread_rwlock_unlock(&ep->notes_rwlock);
        if (grc == Q4_NOTES_ERR_NOT_FOUND) {
            return ep_resp_err(out, 404, "Not Found", "not_found_error",
                               "note_not_found", "Note ID not found");
        }
        if (grc != Q4_NOTES_OK) {
            return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                               "notes_read_error", "Failed to read note");
        }
        ep_sbuf_t b = {0};
        ep_sbuf_puts(&b, "{\"status\":\"ok\",\"note\":");
        ep_append_note_json(&b, &nc, false, 0.0);
        ep_sbuf_append(&b, "}", 1u);
        q4_notes_free_copy(&nc);
        return ep_resp_set_sbuf(out, 200, "OK", &b);
    }

    q4_notes_stats_t st;
    memset(&st, 0, sizeof(st));
    (void)q4_notes_get_stats(ep->notes_mem, &st);

    size_t cap = ep->live_ids_len;
    q4_note_copy_t *copies = cap ? (q4_note_copy_t *)calloc(cap, sizeof(q4_note_copy_t)) : NULL;
    size_t n_copies = 0u;
    if (copies) {
        for (size_t i = 0u; i < ep->live_ids_len; i++) {
            if (q4_notes_get(ep->notes_mem, ep->live_ids[i], &copies[n_copies]) == Q4_NOTES_OK) {
                n_copies++;
            }
        }
    }
    pthread_rwlock_unlock(&ep->notes_rwlock);

    if (n_copies > 1u) {
        qsort(copies, n_copies, sizeof(q4_note_copy_t), ep_cmp_note_copy_desc);
    }

    ep_sbuf_t b = {0};
    char shdr[512];
    int sn = snprintf(shdr, sizeof(shdr),
                      "{\"status\":\"ok\",\"configured\":true,\"notes_ready\":true,"
                      "\"stats\":{\"live_notes\":%u,\"total_slots\":%u,\"rev_seq\":%u,"
                      "\"ram_bytes_total\":%llu,\"ram_bytes_text\":%llu,"
                      "\"ram_bytes_slots\":%llu,\"ram_bytes_index\":%llu,"
                      "\"dead_text_bytes\":%llu,\"journal_bytes\":%llu},\"notes\":[",
                      st.live_notes, st.total_slots, st.rev_seq,
                      (unsigned long long)st.ram_bytes_total,
                      (unsigned long long)st.ram_bytes_text,
                      (unsigned long long)st.ram_bytes_slots,
                      (unsigned long long)st.ram_bytes_index,
                      (unsigned long long)st.dead_text_bytes,
                      (unsigned long long)st.journal_bytes);
    if (sn > 0 && (size_t)sn < sizeof(shdr)) ep_sbuf_append(&b, shdr, (size_t)sn);

    size_t start = (offset_u64 < (uint64_t)n_copies) ? (size_t)offset_u64 : n_copies;
    size_t emitted = 0u;
    for (size_t i = start; i < n_copies && emitted < (size_t)limit_u64 && !b.oom; i++) {
        if (emitted > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_append_note_json(&b, &copies[i], false, 0.0);
        emitted++;
    }
    ep_sbuf_puts(&b, "]}");

    for (size_t i = 0u; i < n_copies; i++) q4_notes_free_copy(&copies[i]);
    free(copies);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_notes_post(q4_v8_endpoints_t *ep,
                               const char *req_body,
                               size_t req_len,
                               q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char *subject = NULL, *body = NULL, *tags = NULL;
    bool  has_subj = false, has_body = false;
    bool  parse_err = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "subject") == 0 || (strcmp(k, "title") == 0 && !has_subj)) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
            subject = v;
            if (strcmp(k, "subject") == 0) has_subj = true;
        } else if (strcmp(k, "body") == 0 || (strcmp(k, "content") == 0 && !has_body)) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (body) { ep_secure_zero(body, strlen(body)); free(body); }
            body = v;
            if (strcmp(k, "body") == 0) has_body = true;
        } else if (strcmp(k, "tags") == 0) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (tags) { ep_secure_zero(tags, strlen(tags)); free(tags); }
            tags = v;
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    const bool both_empty = (!subject || subject[0] == '\0') && (!body || body[0] == '\0');
    if (parse_err || both_empty) {
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "empty_note", "Note requires non-empty string \"subject\" or \"body\"");
    }

    if (!ep) {
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_notes_not_configured(out);
    }

    pthread_rwlock_wrlock(&ep->notes_rwlock);
    if (!ep_notes_ensure_open_wrlocked(ep)) {
        pthread_rwlock_unlock(&ep->notes_rwlock);
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_notes_not_configured(out);
    }

    uint64_t new_id = 0ULL;
    int prc = q4_notes_put(ep->notes_mem,
                           subject ? subject : "",
                           body ? body : "",
                           tags ? tags : "",
                           &new_id);
    q4_note_copy_t nc;
    memset(&nc, 0, sizeof(nc));
    int grc = Q4_NOTES_ERR_NOT_FOUND;
    if (prc == Q4_NOTES_OK) {
        (void)ep_live_ids_add_locked(ep, new_id);
        grc = q4_notes_get(ep->notes_mem, new_id, &nc);
    }
    pthread_rwlock_unlock(&ep->notes_rwlock);

    if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
    if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
    if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }

    if (prc == Q4_NOTES_ERR_TOO_LARGE) {
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "note_too_large", "Note exceeds max_note_bytes limit");
    }
    if (prc == Q4_NOTES_ERR_FULL) {
        return ep_resp_err(out, 507, "Insufficient Storage", "server_error",
                           "notes_full", "Notes store reached maximum capacity");
    }
    if (prc != Q4_NOTES_OK || grc != Q4_NOTES_OK) {
        q4_notes_free_copy(&nc);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "notes_write_error", "Failed to store note");
    }

    ep_sbuf_t b = {0};
    char pfx[64];
    int pn = snprintf(pfx, sizeof(pfx), "{\"status\":\"ok\",\"id\":%llu,\"note\":",
                      (unsigned long long)new_id);
    if (pn > 0 && (size_t)pn < sizeof(pfx)) ep_sbuf_append(&b, pfx, (size_t)pn);
    ep_append_note_json(&b, &nc, false, 0.0);
    ep_sbuf_append(&b, "}", 1u);
    q4_notes_free_copy(&nc);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_notes_put(q4_v8_endpoints_t *ep,
                              const char *query_str,
                              const char *req_body,
                              size_t req_len,
                              q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    uint64_t id = 0ULL;
    bool has_id = false;
    char *subject = NULL, *body = NULL, *tags = NULL;
    bool has_subj = false, has_body = false, has_tags = false;
    bool parse_err = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "id") == 0) {
            if (!ep_jparse_u64(&c, &id)) { free(k); parse_err = true; break; }
            has_id = true;
        } else if (strcmp(k, "subject") == 0 || (strcmp(k, "title") == 0 && !has_subj)) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
            subject  = v;
            has_subj = true;
        } else if (strcmp(k, "body") == 0 || (strcmp(k, "content") == 0 && !has_body)) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (body) { ep_secure_zero(body, strlen(body)); free(body); }
            body     = v;
            has_body = true;
        } else if (strcmp(k, "tags") == 0) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            if (tags) { ep_secure_zero(tags, strlen(tags)); free(tags); }
            tags     = v;
            has_tags = true;
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (!parse_err && !has_id) {
        int qrc = ep_query_param_u64(query_str, "id", &id);
        if (qrc < 0) parse_err = true;
        else if (qrc == 1) has_id = true;
    }

    if (parse_err || !has_id || id == 0ULL || (!has_subj && !has_body && !has_tags)) {
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_edit",
                           "PUT /v1/harmony/notes requires positive integer \"id\" and at least one field to update");
    }

    if (!ep) {
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_notes_not_configured(out);
    }

    pthread_rwlock_wrlock(&ep->notes_rwlock);
    if (!ep_notes_ensure_open_wrlocked(ep)) {
        pthread_rwlock_unlock(&ep->notes_rwlock);
        if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
        if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
        if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }
        return ep_resp_notes_not_configured(out);
    }

    q4_note_copy_t prev;
    memset(&prev, 0, sizeof(prev));
    bool loaded_prev = false;
    int erc = Q4_NOTES_OK;
    if (!has_subj || !has_body || !has_tags) {
        int prc = q4_notes_get(ep->notes_mem, id, &prev);
        if (prc != Q4_NOTES_OK) {
            erc = prc;
        } else {
            loaded_prev = true;
        }
    }
    if (erc == Q4_NOTES_OK) {
        const char *eff_s = has_subj ? (subject ? subject : "") : (loaded_prev && prev.subject ? prev.subject : "");
        const char *eff_b = has_body ? (body ? body : "")       : (loaded_prev && prev.body ? prev.body : "");
        const char *eff_t = has_tags ? (tags ? tags : "")       : (loaded_prev && prev.tags ? prev.tags : "");
        erc = q4_notes_edit(ep->notes_mem, id, eff_s, eff_b, eff_t);
    }
    if (loaded_prev) q4_notes_free_copy(&prev);

    q4_note_copy_t updated;
    memset(&updated, 0, sizeof(updated));
    int grc = Q4_NOTES_ERR_NOT_FOUND;
    if (erc == Q4_NOTES_OK) {
        (void)ep_live_ids_add_locked(ep, id);
        grc = q4_notes_get(ep->notes_mem, id, &updated);
    }
    pthread_rwlock_unlock(&ep->notes_rwlock);

    if (subject) { ep_secure_zero(subject, strlen(subject)); free(subject); }
    if (body)    { ep_secure_zero(body, strlen(body)); free(body); }
    if (tags)    { ep_secure_zero(tags, strlen(tags)); free(tags); }

    if (erc == Q4_NOTES_ERR_NOT_FOUND) {
        return ep_resp_err(out, 404, "Not Found", "not_found_error",
                           "note_not_found", "Note ID not found");
    }
    if (erc == Q4_NOTES_ERR_TOO_LARGE) {
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "note_too_large", "Edited note exceeds max_note_bytes limit");
    }
    if (erc != Q4_NOTES_OK || grc != Q4_NOTES_OK) {
        q4_notes_free_copy(&updated);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "notes_edit_error", "Failed to edit note");
    }

    ep_sbuf_t b = {0};
    char pfx[64];
    int pn = snprintf(pfx, sizeof(pfx), "{\"status\":\"ok\",\"id\":%llu,\"note\":",
                      (unsigned long long)id);
    if (pn > 0 && (size_t)pn < sizeof(pfx)) ep_sbuf_append(&b, pfx, (size_t)pn);
    ep_append_note_json(&b, &updated, false, 0.0);
    ep_sbuf_append(&b, "}", 1u);
    q4_notes_free_copy(&updated);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_notes_delete(q4_v8_endpoints_t *ep,
                                 const char *query_str,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    uint64_t id = 0ULL;
    int qrc = ep_query_param_u64(query_str, "id", &id);
    if (qrc < 0) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_id", "Query parameter \"id\" must be a positive integer");
    }
    if (qrc == 0 && req_body && req_len > 0u) {
        if (!ep_jvalidate_object(req_body, req_len)) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_json", "Request body must be a valid JSON object");
        }
        ep_jcur_t c = { req_body, req_body + req_len };
        ep_jws(&c);
        c.p++;
        while (c.p < c.end) {
            ep_jws(&c);
            if (c.p < c.end && *c.p == '}') { c.p++; break; }
            char *k = ep_jparse_string(&c, NULL);
            if (!k) break;
            ep_jws(&c);
            if (c.p >= c.end || *c.p != ':') { free(k); break; }
            c.p++;
            ep_jws(&c);
            if (strcmp(k, "id") == 0) {
                if (ep_jparse_u64(&c, &id)) qrc = 1;
                else qrc = -1;
            } else {
                (void)ep_jskip_val(&c, 1);
            }
            free(k);
            ep_jws(&c);
            if (c.p < c.end && *c.p == ',') c.p++;
        }
    }

    if (qrc != 1 || id == 0ULL) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_id", "DELETE /v1/harmony/notes requires positive integer ?id=<N>");
    }

    if (!ep) {
        return ep_resp_notes_not_configured(out);
    }

    pthread_rwlock_wrlock(&ep->notes_rwlock);
    if (!ep_notes_ensure_open_wrlocked(ep)) {
        pthread_rwlock_unlock(&ep->notes_rwlock);
        return ep_resp_notes_not_configured(out);
    }

    int erc = q4_notes_erase(ep->notes_mem, id);
    bool compacted = false;
    q4_notes_stats_t st;
    memset(&st, 0, sizeof(st));
    if (erc == Q4_NOTES_OK) {
        ep_live_ids_remove_locked(ep, id);
        if (ep->notes_in_memory) {
            /* Journal-backed store already compacted via compact_on_erase=true;
             * compact in-memory arena too so 0 erased bytes linger in RAM. */
            compacted = (q4_notes_compact(ep->notes_mem) == Q4_NOTES_OK);
        } else {
            compacted = true;
        }
        (void)q4_notes_get_stats(ep->notes_mem, &st);
    }
    pthread_rwlock_unlock(&ep->notes_rwlock);

    if (erc == Q4_NOTES_ERR_NOT_FOUND) {
        return ep_resp_err(out, 404, "Not Found", "not_found_error",
                           "note_not_found", "Note ID not found");
    }
    if (erc != Q4_NOTES_OK) {
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "notes_erase_error", "Failed to erase and compact note");
    }

    ep_sbuf_t b = {0};
    char rbuf[256];
    int rn = snprintf(rbuf, sizeof(rbuf),
                      "{\"status\":\"ok\",\"erased\":true,\"scrubbed\":true,"
                      "\"compacted\":%s,\"id\":%llu,\"live_notes\":%u,\"journal_bytes\":%llu}",
                      compacted ? "true" : "false",
                      (unsigned long long)id,
                      st.live_notes,
                      (unsigned long long)st.journal_bytes);
    if (rn > 0 && (size_t)rn < sizeof(rbuf)) ep_sbuf_append(&b, rbuf, (size_t)rn);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_notes_query(q4_v8_endpoints_t *ep,
                                const char *req_body,
                                size_t req_len,
                                q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char  *query     = NULL;
    bool   has_query = false;
    size_t top_k     = Q4_V8_EP_DEFAULT_NOTES_TOP_K;
    size_t max_bytes = Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES;
    bool   parse_err = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "query") == 0 || (strcmp(k, "q") == 0 && !has_query)) {
            char *v = ep_jparse_string(&c, NULL);
            if (!v) { free(k); parse_err = true; break; }
            free(query);
            query = v;
            has_query = true;
        } else if (strcmp(k, "top_k") == 0) {
            uint64_t tk = 0ULL;
            if (!ep_jparse_u64(&c, &tk)) { free(k); parse_err = true; break; }
            if (tk == 0ULL) top_k = Q4_V8_EP_DEFAULT_NOTES_TOP_K;
            else if (tk > Q4_V8_EP_MAX_NOTES_TOP_K) top_k = Q4_V8_EP_MAX_NOTES_TOP_K;
            else top_k = (size_t)tk;
        } else if (strcmp(k, "max_bytes") == 0) {
            uint64_t mb = 0ULL;
            if (!ep_jparse_u64(&c, &mb)) { free(k); parse_err = true; break; }
            if (mb == 0ULL) max_bytes = Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES;
            else if (mb < Q4_V8_EP_MIN_NOTES_MAX_BYTES) max_bytes = Q4_V8_EP_MIN_NOTES_MAX_BYTES;
            else if (mb > Q4_V8_EP_MAX_NOTES_MAX_BYTES) max_bytes = Q4_V8_EP_MAX_NOTES_MAX_BYTES;
            else max_bytes = (size_t)mb;
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (parse_err || !has_query || !query) {
        free(query);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_query", "POST /v1/harmony/notes/query requires string \"query\"");
    }

    if (!ep_notes_acquire_rdlock(ep)) {
        free(query);
        return ep_resp_notes_not_configured(out);
    }

    q4_notes_hit_t *hits = (q4_notes_hit_t *)calloc(top_k, sizeof(q4_notes_hit_t));
    q4_note_copy_t *copies = (q4_note_copy_t *)calloc(top_k, sizeof(q4_note_copy_t));
    char *block = (char *)malloc(max_bytes + 1u);
    if (!hits || !copies || !block) {
        pthread_rwlock_unlock(&ep->notes_rwlock);
        free(hits);
        free(copies);
        free(block);
        free(query);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "oom", "Out of memory executing notes query");
    }
    block[0] = '\0';

    size_t n_hits = 0u;
    size_t block_len = 0u;
    int qrc = q4_notes_query(ep->notes_mem, query, top_k, hits, &n_hits);
    size_t n_copies = 0u;
    if (qrc == Q4_NOTES_OK) {
        for (size_t i = 0u; i < n_hits; i++) {
            if (q4_notes_get(ep->notes_mem, hits[i].id, &copies[n_copies]) == Q4_NOTES_OK) {
                hits[n_copies] = hits[i];
                n_copies++;
            }
        }
        (void)q4_notes_pack_prompt(ep->notes_mem, query, top_k, max_bytes, 0u,
                                   NULL, NULL, block, max_bytes + 1u, &block_len);
    }
    pthread_rwlock_unlock(&ep->notes_rwlock);

    atomic_fetch_add_explicit(&ep->notes_queries, 1ULL, memory_order_relaxed);

    if (qrc != Q4_NOTES_OK) {
        for (size_t i = 0u; i < n_copies; i++) q4_notes_free_copy(&copies[i]);
        ep_secure_zero(block, max_bytes + 1u);
        free(hits);
        free(copies);
        free(block);
        free(query);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "notes_query_error", "Notes query execution failed");
    }

    ep_sbuf_t b = {0};
    ep_sbuf_puts(&b, "{\"status\":\"ok\",\"query\":");
    ep_sbuf_json_cstr(&b, query);
    char meta[128];
    int mn = snprintf(meta, sizeof(meta), ",\"top_k\":%zu,\"hit_count\":%zu,\"hits\":[",
                      top_k, n_copies);
    if (mn > 0 && (size_t)mn < sizeof(meta)) ep_sbuf_append(&b, meta, (size_t)mn);
    for (size_t i = 0u; i < n_copies && !b.oom; i++) {
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        ep_append_note_json(&b, &copies[i], true, hits[i].score);
    }
    ep_sbuf_puts(&b, "],\"prompt_block\":");
    ep_sbuf_json_utf8(&b, block, block_len);
    char tail[64];
    int tn = snprintf(tail, sizeof(tail), ",\"prompt_block_bytes\":%zu}", block_len);
    if (tn > 0 && (size_t)tn < sizeof(tail)) ep_sbuf_append(&b, tail, (size_t)tn);

    for (size_t i = 0u; i < n_copies; i++) q4_notes_free_copy(&copies[i]);
    ep_secure_zero(block, max_bytes + 1u);
    free(hits);
    free(copies);
    free(block);
    free(query);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

/* =========================================================================
 * 6. Endpoint 3: POST /v1/harmony/salient/scan (#208)
 * ========================================================================= */

static const char *ep_span_kind_str(q4_skv_span_kind_t kind) {
    switch (kind) {
        case Q4_SKV_SPAN_SINK:    return "sink";
        case Q4_SKV_SPAN_SALIENT: return "salient";
        case Q4_SKV_SPAN_RECENT:  return "recent";
        default:                  return "salient";
    }
}

/* Protect UTF-8 multi-byte character boundaries around shed chunks so mixed
 * Arabic/Unicode + ASCII noise flood compaction NEVER splits a UTF-8 codepoint. */
static void ep_protect_utf8_boundaries(const uint8_t *data,
                                       size_t len,
                                       uint32_t chunk_bytes,
                                       uint8_t *shed_mask,
                                       uint32_t *io_shed_chunks,
                                       size_t *io_shed_bytes) {
    if (!data || !shed_mask || len == 0u || chunk_bytes == 0u) return;
    const uint32_t num_chunks = (uint32_t)((len + (size_t)chunk_bytes - 1u) / (size_t)chunk_bytes);
    uint32_t shed_c = 0u;
    size_t   shed_b = 0u;
    for (uint32_t c = 0u; c < num_chunks; c++) {
        if (!q4_skv_chunk_is_shed(shed_mask, c)) continue;
        size_t cs = (size_t)c * (size_t)chunk_bytes;
        size_t ce = cs + (size_t)chunk_bytes;
        if (ce > len) ce = len;
        bool straddles_utf8 = false;
        if ((data[cs] & 0xC0u) == 0x80u) {
            straddles_utf8 = true;
        } else if (ce < len && (data[ce] & 0xC0u) == 0x80u) {
            straddles_utf8 = true;
        }
        if (straddles_utf8) {
            shed_mask[c >> 3u] = (uint8_t)(shed_mask[c >> 3u] & ~(uint8_t)(1u << (c & 7u)));
        } else {
            shed_c++;
            shed_b += (ce - cs);
        }
    }
    if (io_shed_chunks) *io_shed_chunks = shed_c;
    if (io_shed_bytes)  *io_shed_bytes  = shed_b;
}

int q4_v8_ep_handle_salient_scan(q4_v8_endpoints_t *ep,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char    *text              = NULL;
    size_t   text_len          = 0u;
    bool     has_text          = false;
    uint32_t max_salient_toks  = Q4_SKV_DEFAULT_BUDGET_TOKS;
    uint32_t chunk_bytes       = Q4_SKV_NOISE_CHUNK_DEFAULT;
    uint32_t context_len_toks  = 0u;
    bool     include_compacted = false;
    bool     parse_err         = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "text") == 0) {
            free(text);
            text = ep_jparse_string(&c, &text_len);
            if (!text) { free(k); parse_err = true; break; }
            has_text = true;
        } else if (strcmp(k, "max_salient_tokens") == 0) {
            uint64_t v = 0ULL;
            if (!ep_jparse_u64(&c, &v)) { free(k); parse_err = true; break; }
            if (v >= 64ULL && v <= 8192ULL) max_salient_toks = (uint32_t)v;
        } else if (strcmp(k, "chunk_bytes") == 0) {
            uint64_t v = 0ULL;
            if (!ep_jparse_u64(&c, &v)) { free(k); parse_err = true; break; }
            if (v >= Q4_SKV_NOISE_CHUNK_MIN && v <= Q4_SKV_NOISE_CHUNK_MAX) {
                chunk_bytes = (uint32_t)v;
            }
        } else if (strcmp(k, "context_len_toks") == 0) {
            uint64_t v = 0ULL;
            if (!ep_jparse_u64(&c, &v)) { free(k); parse_err = true; break; }
            if (v > 0ULL && v <= Q4_SKV_MAX_TOKENS) context_len_toks = (uint32_t)v;
        } else if (strcmp(k, "include_compacted") == 0) {
            if (!ep_jparse_bool(&c, &include_compacted)) { free(k); parse_err = true; break; }
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (parse_err || !has_text || !text) {
        free(text);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_text", "POST /v1/harmony/salient/scan requires string \"text\"");
    }
    if (text_len > Q4_SKV_MAX_DOC_BYTES) {
        free(text);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "text_too_large", "Input text exceeds Salient KV 16 MiB limit");
    }

    q4_skv_config_t scfg;
    q4_skv_config_default(&scfg);
    scfg.max_salient_tokens    = max_salient_toks;
    scfg.noise_cfg.chunk_bytes = chunk_bytes;
    scfg.auto_noise_gate       = false; /* Reuse precomputed shed_mask directly */

    size_t mask_cap = q4_skv_noise_mask_bytes(text_len, chunk_bytes);
    uint8_t *mask = (mask_cap > 0u) ? (uint8_t *)calloc(mask_cap, 1u) : NULL;
    q4_skv_selection_t *sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));
    if ((mask_cap > 0u && !mask) || !sel) {
        free(mask);
        free(sel);
        free(text);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "oom", "Out of memory during salient scan");
    }

    q4_skv_noise_stats_t nstats;
    memset(&nstats, 0, sizeof(nstats));
    int nrc = q4_skv_noise_gate_scan((const uint8_t *)text, text_len, &scfg.noise_cfg,
                                     mask, mask_cap, &nstats);
    if (nrc != 0) {
        free(mask);
        free(sel);
        free(text);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "noise_gate_failed", "Regime-3 noise gate scan failed");
    }

    if (nstats.shed_chunks > 0u && mask) {
        uint32_t adj_chunks = nstats.shed_chunks;
        size_t   adj_bytes  = nstats.shed_bytes;
        ep_protect_utf8_boundaries((const uint8_t *)text, text_len, chunk_bytes,
                                   mask, &adj_chunks, &adj_bytes);
        nstats.shed_chunks = adj_chunks;
        nstats.shed_bytes  = adj_bytes;
        nstats.kept_bytes  = (text_len >= adj_bytes) ? (text_len - adj_bytes) : 0u;
        nstats.shed_ratio  = (nstats.num_chunks > 0u)
                           ? ((float)adj_chunks / (float)nstats.num_chunks) : 0.0f;
    }

    q4_skv_signals_t sigs;
    memset(&sigs, 0, sizeof(sigs));
    sigs.noise_shed_mask   = mask;
    sigs.noise_chunk_bytes = chunk_bytes;

    if (q4_skv_select_spans(text, text_len, NULL, 0u, &sigs, &scfg, sel) != 0) {
        free(mask);
        free(sel);
        free(text);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "salient_select_failed", "Salient span selection failed");
    }

    uint32_t eff_ctx = context_len_toks ? context_len_toks
                     : ((sel->total_doc_tokens > 0u) ? sel->total_doc_tokens : 4096u);
    q4_skv_budget_cfg_t bcfg;
    q4_skv_budget_cfg_qwen4_default(&bcfg, eff_ctx);
    bcfg.salient_budget_toks = scfg.max_salient_tokens;
    q4_skv_budget_plan_t bplan;
    memset(&bplan, 0, sizeof(bplan));
    (void)q4_skv_plan_budget(&bcfg, &bplan);

    char *compacted = NULL;
    size_t compacted_len = 0u;
    if (include_compacted) {
        compacted = (char *)malloc(text_len + 1u);
        if (compacted) {
            if (q4_skv_noise_gate_compact((const uint8_t *)text, text_len, mask, chunk_bytes,
                                          (uint8_t *)compacted, text_len, &compacted_len) == 0) {
                compacted[compacted_len] = '\0';
            } else {
                free(compacted);
                compacted = NULL;
                compacted_len = 0u;
            }
        }
    }

    if (ep) {
        atomic_fetch_add_explicit(&ep->salient_scans, 1ULL, memory_order_relaxed);
        if (nstats.shed_chunks > 0u) {
            atomic_fetch_add_explicit(&ep->noise_chunks_shed, (uint64_t)nstats.shed_chunks,
                                      memory_order_relaxed);
            atomic_fetch_add_explicit(&ep->noise_bytes_shed, (uint64_t)nstats.shed_bytes,
                                      memory_order_relaxed);
        }
    }

    ep_sbuf_t b = {0};
    char hdr[768];
    const double shed_r = isfinite(nstats.shed_ratio) ? (double)nstats.shed_ratio : 0.0;
    const double mh0    = isfinite(nstats.mean_h0_bpb) ? (double)nstats.mean_h0_bpb : 0.0;
    const double mlz    = isfinite(nstats.mean_lz_bpb) ? (double)nstats.mean_lz_bpb : 0.0;
    const double meff   = isfinite(nstats.mean_eff_bpb) ? (double)nstats.mean_eff_bpb : 0.0;
    const double bfill  = isfinite(q4_skv_bloom_fill_ratio(&sel->evicted_bloom))
                        ? (double)q4_skv_bloom_fill_ratio(&sel->evicted_bloom) : 0.0;
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"status\":\"ok\",\"total_bytes\":%zu,\"kept_bytes\":%zu,\"shed_bytes\":%zu,"
                      "\"chunk_bytes\":%u,\"chunks_total\":%u,\"chunks_shed\":%u,\"shed_ratio\":%.6f,"
                      "\"mean_h0_bpb\":%.4f,\"mean_lz_bpb\":%.4f,\"mean_eff_bpb\":%.4f,"
                      "\"entropy_flood_bytes\":%zu,\"base64_flood_bytes\":%zu,"
                      "\"hex_flood_bytes\":%zu,\"minified_flood_bytes\":%zu,"
                      "\"budget_bytes\":%llu,\"budget_mib\":%.3f,"
                      "\"dense_bypass_active\":%s,\"fits_8gb_32mib_cap\":%s,"
                      "\"total_doc_tokens\":%u,\"active_token_count\":%u,\"evicted_token_count\":%u,"
                      "\"bloom_fill_ratio\":%.6f,\"bloom_saturated\":%s,\"active_spans\":[",
                      nstats.total_bytes, nstats.kept_bytes, nstats.shed_bytes,
                      nstats.chunk_bytes, nstats.num_chunks, nstats.shed_chunks, shed_r,
                      mh0, mlz, meff,
                      nstats.entropy_flood_bytes, nstats.base64_flood_bytes,
                      nstats.hex_flood_bytes, nstats.minified_flood_bytes,
                      (unsigned long long)bplan.total_o1_qsa_kv_bytes,
                      isfinite(bplan.total_o1_qsa_kv_mib) ? bplan.total_o1_qsa_kv_mib : 0.0,
                      bplan.dense_bypass_active ? "true" : "false",
                      bplan.fits_8gb_32mib_cap ? "true" : "false",
                      sel->total_doc_tokens, sel->active_token_count, sel->evicted_token_count,
                      bfill, q4_skv_bloom_is_saturated(&sel->evicted_bloom) ? "true" : "false");
    if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);

    for (uint32_t i = 0u; i < sel->num_spans && !b.oom; i++) {
        const q4_skv_span_t *sp = &sel->spans[i];
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        char spbuf[192];
        double scv = isfinite(sp->score) ? (double)sp->score : 0.0;
        int sn = snprintf(spbuf, sizeof(spbuf),
                          "{\"kind\":\"%s\",\"tok_start\":%u,\"tok_end\":%u,"
                          "\"byte_start\":%u,\"byte_end\":%u,\"score\":%.4f}",
                          ep_span_kind_str(sp->kind),
                          sp->tok_start, sp->tok_end,
                          sp->byte_start, sp->byte_end, scv);
        if (sn > 0 && (size_t)sn < sizeof(spbuf)) ep_sbuf_append(&b, spbuf, (size_t)sn);
    }
    ep_sbuf_append(&b, "]", 1u);

    if (include_compacted && compacted) {
        ep_sbuf_puts(&b, ",\"compacted_text\":");
        ep_sbuf_json_utf8(&b, compacted, compacted_len);
    }
    ep_sbuf_append(&b, "}", 1u);

    free(compacted);
    free(mask);
    free(sel);
    free(text);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

/* =========================================================================
 * 7. Opt-In Chat Completions Hooks (Prefill Noise Gate & Auto-Notes)
 * ========================================================================= */

bool q4_v8_ep_is_noise_gate_active(const q4_v8_endpoints_t *ep,
                                   bool has_req_hdr,
                                   bool req_hdr_val) {
    if (has_req_hdr) return req_hdr_val;
    if (!ep) return false;
    return atomic_load_explicit(&ep->enable_noise_gate, memory_order_acquire);
}

bool q4_v8_ep_is_auto_notes_active(const q4_v8_endpoints_t *ep,
                                   bool has_req_hdr,
                                   bool req_hdr_val) {
    if (has_req_hdr) return req_hdr_val;
    if (!ep) return false;
    return atomic_load_explicit(&ep->enable_auto_notes, memory_order_acquire);
}

int q4_v8_ep_compact_noise_for_prefill(q4_v8_endpoints_t *ep,
                                       const char *text,
                                       size_t text_len,
                                       char **out_compacted,
                                       size_t *out_len,
                                       uint32_t *out_chunks_shed,
                                       size_t *out_bytes_shed) {
    if (out_compacted)   *out_compacted   = NULL;
    if (out_len)         *out_len         = 0u;
    if (out_chunks_shed) *out_chunks_shed = 0u;
    if (out_bytes_shed)  *out_bytes_shed  = 0u;
    if (!text || text_len < EP_NOISE_MIN_PREFILL_BYTES || text_len > Q4_SKV_MAX_DOC_BYTES) {
        return 0;
    }

    q4_skv_noise_cfg_t ncfg;
    q4_skv_noise_cfg_default(&ncfg);
    size_t mask_cap = q4_skv_noise_mask_bytes(text_len, ncfg.chunk_bytes);
    uint8_t *mask = (mask_cap > 0u) ? (uint8_t *)calloc(mask_cap, 1u) : NULL;
    if (mask_cap > 0u && !mask) return -1;

    q4_skv_noise_stats_t nstats;
    memset(&nstats, 0, sizeof(nstats));
    int rc = q4_skv_noise_gate_scan((const uint8_t *)text, text_len, &ncfg,
                                    mask, mask_cap, &nstats);
    if (rc != 0 || nstats.shed_chunks == 0u) {
        free(mask);
        return (rc == 0) ? 0 : -1;
    }

    uint32_t adj_chunks = nstats.shed_chunks;
    size_t   adj_bytes  = nstats.shed_bytes;
    ep_protect_utf8_boundaries((const uint8_t *)text, text_len, ncfg.chunk_bytes,
                               mask, &adj_chunks, &adj_bytes);
    if (adj_chunks == 0u) {
        free(mask);
        return 0;
    }

    char *dst = (char *)malloc(text_len + 1u);
    if (!dst) {
        free(mask);
        return -1;
    }
    size_t written = 0u;
    rc = q4_skv_noise_gate_compact((const uint8_t *)text, text_len, mask, ncfg.chunk_bytes,
                                   (uint8_t *)dst, text_len, &written);
    free(mask);
    if (rc != 0) {
        free(dst);
        return -1;
    }
    dst[written] = '\0';

    if (ep) {
        atomic_fetch_add_explicit(&ep->noise_chunks_shed, (uint64_t)adj_chunks, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->noise_bytes_shed, (uint64_t)adj_bytes, memory_order_relaxed);
        atomic_fetch_add_explicit(&ep->noise_gate_compactions, 1ULL, memory_order_relaxed);
    }
    if (out_compacted)   *out_compacted   = dst;
    else                 free(dst);
    if (out_len)         *out_len         = written;
    if (out_chunks_shed) *out_chunks_shed = adj_chunks;
    if (out_bytes_shed)  *out_bytes_shed  = adj_bytes;
    return 1;
}

int q4_v8_ep_build_notes_prompt_block(q4_v8_endpoints_t *ep,
                                      const char *user_query,
                                      size_t query_len,
                                      size_t top_k_override,
                                      size_t max_bytes_override,
                                      char **out_block,
                                      size_t *out_len) {
    if (out_block) *out_block = NULL;
    if (out_len)   *out_len   = 0u;
    if (!ep || !user_query || query_len == 0u || !out_block) return 0;

    if (!ep_notes_acquire_rdlock(ep)) return 0;

    size_t tk = (top_k_override > 0u && top_k_override <= Q4_V8_EP_MAX_NOTES_TOP_K)
              ? top_k_override : ep->auto_notes_top_k;
    size_t mb = (max_bytes_override >= Q4_V8_EP_MIN_NOTES_MAX_BYTES &&
                 max_bytes_override <= Q4_V8_EP_MAX_NOTES_MAX_BYTES)
              ? max_bytes_override : ep->auto_notes_max_bytes;

    /* Ensure NUL-terminated query string */
    char stack_q[512];
    char *heap_q = NULL;
    const char *q_cstr = stack_q;
    if (query_len < sizeof(stack_q)) {
        memcpy(stack_q, user_query, query_len);
        stack_q[query_len] = '\0';
    } else {
        heap_q = (char *)malloc(query_len + 1u);
        if (!heap_q) {
            pthread_rwlock_unlock(&ep->notes_rwlock);
            return -1;
        }
        memcpy(heap_q, user_query, query_len);
        heap_q[query_len] = '\0';
        q_cstr = heap_q;
    }

    char *blk = (char *)malloc(mb + 1u);
    if (!blk) {
        pthread_rwlock_unlock(&ep->notes_rwlock);
        free(heap_q);
        return -1;
    }
    blk[0] = '\0';
    size_t blen = 0u;
    int prc = q4_notes_pack_prompt(ep->notes_mem, q_cstr, tk, mb, 0u,
                                   NULL, NULL, blk, mb + 1u, &blen);
    pthread_rwlock_unlock(&ep->notes_rwlock);
    free(heap_q);

    if (prc != Q4_NOTES_OK || blen == 0u) {
        ep_secure_zero(blk, mb + 1u);
        free(blk);
        return (prc == Q4_NOTES_OK) ? 0 : -1;
    }

    atomic_fetch_add_explicit(&ep->notes_chat_injections, 1ULL, memory_order_relaxed);
    *out_block = blk;
    if (out_len) *out_len = blen;
    return 1;
}

/* =========================================================================
 * 8. Telemetry & Extended `/v1/harmony/v8-status` Merger
 * ========================================================================= */

void q4_v8_endpoints_get_stats(q4_v8_endpoints_t *ep, q4_v8_ep_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->tajweed_ready = true;
    if (!ep) return;

    out->auto_notes_enabled     = atomic_load_explicit(&ep->enable_auto_notes, memory_order_acquire);
    out->noise_gate_enabled     = atomic_load_explicit(&ep->enable_noise_gate, memory_order_acquire);
    out->tajweed_requests       = atomic_load_explicit(&ep->tajweed_requests, memory_order_relaxed);
    out->tajweed_words_analyzed = atomic_load_explicit(&ep->tajweed_words_analyzed, memory_order_relaxed);
    out->tajweed_rules_found    = atomic_load_explicit(&ep->tajweed_rules_found, memory_order_relaxed);
    out->notes_queries          = atomic_load_explicit(&ep->notes_queries, memory_order_relaxed);
    out->notes_chat_injections  = atomic_load_explicit(&ep->notes_chat_injections, memory_order_relaxed);
    out->salient_scans          = atomic_load_explicit(&ep->salient_scans, memory_order_relaxed);
    out->noise_chunks_shed      = atomic_load_explicit(&ep->noise_chunks_shed, memory_order_relaxed);
    out->noise_bytes_shed       = atomic_load_explicit(&ep->noise_bytes_shed, memory_order_relaxed);
    out->noise_gate_compactions = atomic_load_explicit(&ep->noise_gate_compactions, memory_order_relaxed);

    if (ep_notes_acquire_rdlock(ep)) {
        q4_notes_stats_t nst;
        memset(&nst, 0, sizeof(nst));
        if (q4_notes_get_stats(ep->notes_mem, &nst) == Q4_NOTES_OK) {
            out->notes_configured = true;
            out->notes_ready      = true;
            out->notes_count      = nst.live_notes;
        }
        pthread_rwlock_unlock(&ep->notes_rwlock);
    } else {
        pthread_rwlock_rdlock(&ep->notes_rwlock);
        out->notes_configured = ep_notes_is_configured_locked(ep);
        pthread_rwlock_unlock(&ep->notes_rwlock);
    }
}

int q4_v8_endpoints_merge_status_json(q4_v8_endpoints_t *ep,
                                      const char *base_status_json,
                                      char *out,
                                      size_t out_cap) {
    if (!out || out_cap < 128u) return -1;
    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);

    const char *base = (base_status_json && base_status_json[0] == '{')
                     ? base_status_json : "{\"status\":\"ok\",\"version\":\"v8\"}";
    size_t blen = strlen(base);
    while (blen > 0u && (base[blen - 1u] == ' ' || base[blen - 1u] == '\n' || base[blen - 1u] == '\r')) {
        blen--;
    }
    if (blen < 2u || base[blen - 1u] != '}') return -1;

    bool quran_ready = false;
    uint64_t qv_reqs = 0ULL, ql_reqs = 0ULL;
    if (ep) {
        pthread_rwlock_rdlock(&ep->quran_rwlock);
        quran_ready = (ep->quran_db != NULL) || (ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted);
        pthread_rwlock_unlock(&ep->quran_rwlock);
        qv_reqs = atomic_load_explicit(&ep->quran_verify_requests, memory_order_relaxed);
        ql_reqs = atomic_load_explicit(&ep->quran_lookup_requests, memory_order_relaxed);
    }

    char ext[768];
    int en = snprintf(
        ext, sizeof(ext),
        ",\"tajweed_ready\":%s,\"quran_db_ready\":%s,\"notes_ready\":%s,\"notes_count\":%u,"
        "\"auto_notes_enabled\":%s,\"noise_gate_enabled\":%s,"
        "\"noise_chunks_shed\":%llu,\"noise_bytes_shed\":%llu,"
        "\"noise_gate_compactions\":%llu,\"tajweed_requests\":%llu,"
        "\"quran_verify_requests\":%llu,\"quran_lookup_requests\":%llu,"
        "\"notes_queries\":%llu,\"notes_chat_injections\":%llu,"
        "\"salient_scans\":%llu}",
        st.tajweed_ready ? "true" : "false",
        quran_ready ? "true" : "false",
        st.notes_ready ? "true" : "false",
        st.notes_count,
        st.auto_notes_enabled ? "true" : "false",
        st.noise_gate_enabled ? "true" : "false",
        (unsigned long long)st.noise_chunks_shed,
        (unsigned long long)st.noise_bytes_shed,
        (unsigned long long)st.noise_gate_compactions,
        (unsigned long long)st.tajweed_requests,
        (unsigned long long)qv_reqs,
        (unsigned long long)ql_reqs,
        (unsigned long long)st.notes_queries,
        (unsigned long long)st.notes_chat_injections,
        (unsigned long long)st.salient_scans);
    if (en <= 0 || (size_t)en >= sizeof(ext)) return -1;

    size_t prefix_len = blen - 1u; /* strip trailing '}' */
    size_t total = prefix_len + (size_t)en;
    if (total >= out_cap || total > (size_t)INT_MAX) return -1;

    memcpy(out, base, prefix_len);
    memcpy(out + prefix_len, ext, (size_t)en);
    out[total] = '\0';
    return (int)total;
}

/* =========================================================================
 * 9. Canonical Offline Quran Verifier & Lookup Endpoints (HQUR v1)
 * ========================================================================= */

static bool ep_quran_acquire_rdlock(q4_v8_endpoints_t *ep) {
    if (!ep) return false;
    pthread_rwlock_rdlock(&ep->quran_rwlock);
    if (ep->quran_db != NULL) return true;
    bool may_open = (ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    if (!may_open) return false;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    if (ep->quran_db == NULL && ep->quran_db_path[0] != '\0' && !ep->quran_open_attempted) {
        ep->quran_open_attempted = true;
        ep->quran_db = q4_quran_db_open(ep->quran_db_path);
    }
    bool ok = (ep->quran_db != NULL);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    if (!ok) return false;

    pthread_rwlock_rdlock(&ep->quran_rwlock);
    if (ep->quran_db != NULL) return true;
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return false;
}

int q4_v8_endpoints_set_quran_db(q4_v8_endpoints_t *ep, const char *quran_db_path) {
    if (!ep) return -1;
    if (quran_db_path && strlen(quran_db_path) >= sizeof(ep->quran_db_path)) return -1;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    const char *np = (quran_db_path && quran_db_path[0]) ? quran_db_path : "";
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
        ep->quran_db = NULL;
    }
    ep->quran_open_attempted = false;
    snprintf(ep->quran_db_path, sizeof(ep->quran_db_path), "%s", np);
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return 0;
}

int q4_v8_endpoints_set_quran_db_memory(q4_v8_endpoints_t *ep,
                                        const uint8_t *pack_bytes,
                                        size_t pack_len) {
    if (!ep || !pack_bytes || pack_len == 0u) return -1;
    q4_quran_db_t *ndb = q4_quran_db_open_memory(pack_bytes, pack_len);
    if (!ndb) return -1;

    pthread_rwlock_wrlock(&ep->quran_rwlock);
    if (ep->quran_db) {
        q4_quran_db_close(ep->quran_db);
    }
    ep->quran_db             = ndb;
    ep->quran_db_path[0]     = '\0';
    ep->quran_open_attempted = true;
    pthread_rwlock_unlock(&ep->quran_rwlock);
    return 0;
}

void q4_v8_endpoints_apply_quran_env(q4_v8_endpoints_t *ep) {
    if (!ep) return;
    const char *qdb = getenv("HARMONY_QURAN_DB");
    if (qdb && qdb[0]) {
        (void)q4_v8_endpoints_set_quran_db(ep, qdb);
    }
}

int q4_v8_endpoints_parse_quran_cli_arg(int argc, char **argv, const char **out_quran_db_path) {
    if (out_quran_db_path) *out_quran_db_path = NULL;
    if (argc <= 0 || !argv) return 0;
    for (int i = 1; i < argc; i++) {
        if (!argv[i]) continue;
        if (strcmp(argv[i], "--quran-db") == 0) {
            if (i + 1 >= argc || !argv[i + 1] || !argv[i + 1][0]) return -1;
            if (out_quran_db_path) *out_quran_db_path = argv[i + 1];
            return 1;
        }
        if (strncmp(argv[i], "--quran-db=", 11) == 0) {
            const char *v = argv[i] + 11;
            if (!v[0]) return -1;
            if (out_quran_db_path) *out_quran_db_path = v;
            return 1;
        }
    }
    return 0;
}

static int ep_resp_quran_not_configured(q4_v8_ep_resp_t *out) {
    return ep_resp_err(out, 503, "Service Unavailable", "service_unavailable",
                       "quran_db_not_configured",
                       "Canonical Quran DB not configured (set HARMONY_QURAN_DB or load via q4_v8_endpoints_set_quran_db)");
}

static int ep_query_param_str(const char *qs, const char *key, char *out, size_t out_cap) {
    if (!qs || !qs[0] || !key || !key[0] || !out || out_cap == 0u) return 0;
    out[0] = '\0';
    const size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        const char *amp = strchr(p, '&');
        size_t plen = amp ? (size_t)(amp - p) : strlen(p);
        if (plen > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1u;
            size_t vlen = plen - klen - 1u;
            size_t w = 0u;
            for (size_t i = 0u; i < vlen && w + 1u < out_cap; i++) {
                if (v[i] == '+') {
                    out[w++] = ' ';
                } else if (v[i] == '%' && i + 2u < vlen) {
                    int hi = ep_hex_val(v[i + 1u]);
                    int lo = ep_hex_val(v[i + 2u]);
                    if (hi >= 0 && lo >= 0) {
                        out[w++] = (char)((hi << 4) | lo);
                        i += 2u;
                    } else {
                        out[w++] = v[i];
                    }
                } else {
                    out[w++] = v[i];
                }
            }
            out[w] = '\0';
            return 1;
        }
        if (!amp) break;
        p = amp + 1;
    }
    return 0;
}

/* Parse "S:A" or "S:A1-A2" reference string strictly */
static bool ep_parse_quran_ref(const char *ref,
                               uint16_t *out_surah,
                               uint16_t *out_ayah_s,
                               uint16_t *out_ayah_e) {
    if (!ref || !ref[0]) return false;
    const char *colon = strchr(ref, ':');
    if (!colon || colon == ref) return false;
    uint64_t s = 0ULL, a1 = 0ULL, a2 = 0ULL;
    if (!ep_parse_u64_strict(ref, (size_t)(colon - ref), &s) || s == 0ULL || s > 114ULL) {
        return false;
    }
    const char *rhs = colon + 1;
    const char *dash = strchr(rhs, '-');
    if (dash) {
        if (dash == rhs || !dash[1]) return false;
        if (!ep_parse_u64_strict(rhs, (size_t)(dash - rhs), &a1) ||
            !ep_parse_u64_strict(dash + 1, strlen(dash + 1), &a2)) {
            return false;
        }
    } else {
        if (!ep_parse_u64_strict(rhs, strlen(rhs), &a1)) return false;
        a2 = a1;
    }
    if (a1 == 0ULL || a1 > 286ULL || a2 < a1 || a2 > 286ULL || (a2 - a1) >= 20ULL) {
        return false;
    }
    *out_surah  = (uint16_t)s;
    *out_ayah_s = (uint16_t)a1;
    *out_ayah_e = (uint16_t)a2;
    return true;
}

int q4_v8_ep_handle_quran_verify(q4_v8_endpoints_t *ep,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (!req_body || req_len == 0u || !ep_jvalidate_object(req_body, req_len)) {
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "invalid_json", "Request body must be a valid JSON object");
    }

    char  *text            = NULL;
    size_t text_len        = 0u;
    bool   has_text        = false;
    bool   ignore_waqf     = false;
    bool   include_tajweed = false;
    bool   parse_err       = false;

    ep_jcur_t c = { req_body, req_body + req_len };
    ep_jws(&c);
    c.p++;
    while (c.p < c.end) {
        ep_jws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *k = ep_jparse_string(&c, NULL);
        if (!k) { parse_err = true; break; }
        ep_jws(&c);
        if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
        c.p++;
        ep_jws(&c);
        if (strcmp(k, "text") == 0) {
            free(text);
            text = ep_jparse_string(&c, &text_len);
            if (!text) { free(k); parse_err = true; break; }
            has_text = true;
        } else if (strcmp(k, "ignore_waqf") == 0) {
            if (!ep_jparse_bool(&c, &ignore_waqf)) { free(k); parse_err = true; break; }
        } else if (strcmp(k, "include_tajweed") == 0) {
            if (!ep_jparse_bool(&c, &include_tajweed)) { free(k); parse_err = true; break; }
        } else {
            if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
        }
        free(k);
        ep_jws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    if (parse_err || !has_text || !text) {
        free(text);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_text", "POST /v1/harmony/quran/verify requires string field \"text\"");
    }
    if (text_len > Q4_QURAN_MAX_INPUT_BYTES) {
        free(text);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "text_too_large", "Input text exceeds 256 KiB verification limit");
    }

    if (!ep_quran_acquire_rdlock(ep)) {
        free(text);
        return ep_resp_quran_not_configured(out);
    }

    q4_quran_verify_result_t vr;
    q4_quran_verify_result_init(&vr);
    uint32_t vflags = ignore_waqf ? Q4_QURAN_VERIFY_FLAG_IGNORE_WAQF : Q4_QURAN_VERIFY_FLAG_NONE;
    int vrc = q4_quran_verify_text(ep->quran_db, text, text_len, vflags, &vr);

    q4_quran_surah_meta_t sm;
    memset(&sm, 0, sizeof(sm));
    bool has_sm = (vrc == 0 && vr.verified && q4_quran_db_get_surah(ep->quran_db, vr.surah, &sm) == 0);
    char attr_copy[256];
    snprintf(attr_copy, sizeof(attr_copy), "%s", q4_quran_db_attribution(ep->quran_db));
    pthread_rwlock_unlock(&ep->quran_rwlock);
    free(text);

    if (vrc == -2) {
        q4_quran_verify_result_free(&vr);
        return ep_resp_err(out, 413, "Payload Too Large", "invalid_request_error",
                           "too_many_words", "Input exceeds 512-word canonical Quran verification limit");
    }
    if (vrc != 0) {
        q4_quran_verify_result_free(&vr);
        return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                           "verify_failed", "Canonical Quran verification failed");
    }

    atomic_fetch_add_explicit(&ep->quran_verify_requests, 1ULL, memory_order_relaxed);

    ep_sbuf_t b = {0};
    const double sim = isfinite(vr.base_similarity) ? (double)vr.base_similarity : 0.0;
    char hdr[512];
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"status\":\"ok\",\"verdict\":\"%s\",\"verified\":%s,"
                      "\"surah\":%u,\"surah_end\":%u,\"ayah_start\":%u,\"ayah_end\":%u,"
                      "\"word_start\":%u,\"word_end\":%u,\"madani_page\":%u,"
                      "\"juz\":%u,\"has_sajdah\":%s,\"base_similarity\":%.4f,"
                      "\"matched_words\":%u,\"observed_word_count\":%u,"
                      "\"canonical_word_count\":%u,\"candidate_count\":%u,\"surah_name_en\":",
                      q4_quran_verify_verdict_str(vr.verdict),
                      vr.verified ? "true" : "false",
                      (unsigned)vr.surah, (unsigned)vr.surah_end,
                      (unsigned)vr.ayah_start, (unsigned)vr.ayah_end,
                      vr.word_start, vr.word_end, (unsigned)vr.madani_page,
                      (unsigned)vr.juz, vr.has_sajdah ? "true" : "false", sim,
                      vr.matched_words, vr.observed_word_count,
                      vr.canonical_word_count, vr.candidate_count);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);
    ep_sbuf_json_cstr(&b, has_sm ? sm.name_en : "");
    ep_sbuf_puts(&b, ",\"surah_name_ar\":");
    ep_sbuf_json_cstr(&b, has_sm ? sm.name_ar : "");
    ep_sbuf_puts(&b, ",\"attribution\":");
    ep_sbuf_json_cstr(&b, attr_copy);
    ep_sbuf_puts(&b, ",\"canonical_text\":");
    if (vr.verified && vr.canonical_text) {
        ep_sbuf_json_utf8(&b, vr.canonical_text, vr.canonical_text_len);
    } else {
        ep_sbuf_puts(&b, "null");
    }

    char dcnt[64];
    int dn = snprintf(dcnt, sizeof(dcnt), ",\"diff_count\":%zu,\"diffs\":[", vr.diff_count);
    if (dn > 0 && (size_t)dn < sizeof(dcnt)) ep_sbuf_append(&b, dcnt, (size_t)dn);

    for (size_t i = 0u; i < vr.diff_count && !b.oom; i++) {
        const q4_quran_word_diff_t *d = &vr.diffs[i];
        if (i > 0u) ep_sbuf_append(&b, ",", 1u);
        char dp[160];
        int pn = snprintf(dp, sizeof(dp),
                          "{\"word_index\":%u,\"surah\":%u,\"ayah\":%u,"
                          "\"word_in_ayah\":%u,\"kind\":\"%s\",\"observed\":",
                          d->word_index, (unsigned)d->surah, (unsigned)d->ayah,
                          (unsigned)d->word_in_ayah, q4_quran_diff_kind_str(d->kind));
        if (pn > 0 && (size_t)pn < sizeof(dp)) ep_sbuf_append(&b, dp, (size_t)pn);
        ep_sbuf_json_cstr(&b, d->observed);
        ep_sbuf_puts(&b, ",\"canonical\":");
        ep_sbuf_json_cstr(&b, d->canonical);
        ep_sbuf_append(&b, "}", 1u);
    }
    ep_sbuf_append(&b, "]", 1u);

    if (include_tajweed && vr.verified && vr.canonical_text) {
        q4_quran_analysis_t ta;
        q4_quran_analysis_init(&ta);
        if (q4_quran_analyze_uthmani(vr.canonical_text, vr.canonical_text_len, &ta) == 0) {
            char tmeta[160];
            int tn = snprintf(tmeta, sizeof(tmeta),
                              ",\"tajweed_word_count\":%zu,\"tajweed_waqf_count\":%zu,"
                              "\"tajweed_rule_count\":%zu,\"tajweed_sajdah_count\":%u",
                              ta.word_count, ta.waqf_count, ta.rule_count, ta.sajdah_count);
            if (tn > 0 && (size_t)tn < sizeof(tmeta)) ep_sbuf_append(&b, tmeta, (size_t)tn);
        }
        q4_quran_analysis_free(&ta);
    }
    ep_sbuf_append(&b, "}", 1u);

    q4_quran_verify_result_free(&vr);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

int q4_v8_ep_handle_quran_lookup(q4_v8_endpoints_t *ep,
                                 const char *query_str,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    bool     have_ref = false;
    uint16_t surah = 0u, ayah_s = 0u, ayah_e = 0u;
    char    *search_q = NULL;
    size_t   search_q_len = 0u;
    size_t   top_k = 5u;

    /* 1. Optional JSON body (POST /v1/harmony/quran/lookup) */
    if (req_body && req_len > 0u) {
        if (!ep_jvalidate_object(req_body, req_len)) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_json", "Request body must be a valid JSON object");
        }
        uint64_t js = 0ULL, ja1 = 0ULL, ja2 = 0ULL;
        bool has_js = false, has_ja1 = false, has_ja2 = false;
        bool parse_err = false;
        ep_jcur_t c = { req_body, req_body + req_len };
        ep_jws(&c);
        c.p++;
        while (c.p < c.end) {
            ep_jws(&c);
            if (c.p < c.end && *c.p == '}') { c.p++; break; }
            char *k = ep_jparse_string(&c, NULL);
            if (!k) { parse_err = true; break; }
            ep_jws(&c);
            if (c.p >= c.end || *c.p != ':') { free(k); parse_err = true; break; }
            c.p++;
            ep_jws(&c);
            if (strcmp(k, "ref") == 0) {
                char *rv = ep_jparse_string(&c, NULL);
                if (!rv || !ep_parse_quran_ref(rv, &surah, &ayah_s, &ayah_e)) {
                    free(rv); free(k); parse_err = true; break;
                }
                free(rv);
                have_ref = true;
            } else if (strcmp(k, "surah") == 0) {
                if (!ep_jparse_u64(&c, &js)) { free(k); parse_err = true; break; }
                has_js = true;
            } else if (strcmp(k, "ayah") == 0 || strcmp(k, "ayah_start") == 0) {
                if (!ep_jparse_u64(&c, &ja1)) { free(k); parse_err = true; break; }
                has_ja1 = true;
            } else if (strcmp(k, "ayah_end") == 0) {
                if (!ep_jparse_u64(&c, &ja2)) { free(k); parse_err = true; break; }
                has_ja2 = true;
            } else if (strcmp(k, "query") == 0 || strcmp(k, "q") == 0) {
                free(search_q);
                search_q = ep_jparse_string(&c, &search_q_len);
                if (!search_q) { free(k); parse_err = true; break; }
            } else if (strcmp(k, "top_k") == 0) {
                uint64_t tk = 0ULL;
                if (!ep_jparse_u64(&c, &tk) || tk == 0ULL || tk > 20ULL) {
                    free(k); parse_err = true; break;
                }
                top_k = (size_t)tk;
            } else {
                if (!ep_jskip_val(&c, 1)) { free(k); parse_err = true; break; }
            }
            free(k);
            ep_jws(&c);
            if (c.p < c.end && *c.p == ',') c.p++;
        }
        if (parse_err) {
            free(search_q);
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_lookup", "Malformed lookup parameters");
        }
        if (!have_ref && has_js && has_ja1) {
            if (!has_ja2) ja2 = ja1;
            if (js == 0ULL || js > 114ULL || ja1 == 0ULL || ja1 > 286ULL ||
                ja2 < ja1 || ja2 > 286ULL || (ja2 - ja1) >= 20ULL) {
                free(search_q);
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Invalid surah/ayah range");
            }
            surah = (uint16_t)js;
            ayah_s = (uint16_t)ja1;
            ayah_e = (uint16_t)ja2;
            have_ref = true;
        }
    }

    /* 2. Query-string parameters (GET /v1/harmony/quran/lookup?ref=... or ?q=...) */
    if (!have_ref && !search_q && query_str && query_str[0]) {
        char refbuf[64];
        char qbuf[512];
        uint64_t qs_s = 0ULL, qs_a = 0ULL, qs_e = 0ULL, qs_tk = 0ULL;
        int tk_rc = ep_query_param_u64(query_str, "top_k", &qs_tk);
        if (tk_rc < 0 || (tk_rc == 1 && (qs_tk == 0ULL || qs_tk > 20ULL))) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_top_k", "Query param \"top_k\" must be an integer in 1..20");
        }
        if (tk_rc == 1) top_k = (size_t)qs_tk;

        int s_rc = ep_query_param_u64(query_str, "surah", &qs_s);
        int a_rc = ep_query_param_u64(query_str, "ayah", &qs_a);
        int e_rc = ep_query_param_u64(query_str, "ayah_end", &qs_e);
        if (s_rc < 0 || a_rc < 0 || e_rc < 0) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_ref", "Query params surah/ayah/ayah_end must be positive integers");
        }
        if ((s_rc == 1 && a_rc == 0) || (a_rc == 1 && s_rc == 0) || (e_rc == 1 && (s_rc == 0 || a_rc == 0))) {
            return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                               "invalid_ref", "Numeric lookup requires both surah and ayah query parameters");
        }

        if (ep_query_param_str(query_str, "ref", refbuf, sizeof(refbuf)) == 1) {
            if (!ep_parse_quran_ref(refbuf, &surah, &ayah_s, &ayah_e)) {
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Query param \"ref\" must be S:A or S:A1-A2");
            }
            have_ref = true;
        } else if (s_rc == 1 && a_rc == 1) {
            if (e_rc == 0) qs_e = qs_a;
            if (qs_s == 0ULL || qs_s > 114ULL || qs_a == 0ULL || qs_a > 286ULL ||
                qs_e < qs_a || qs_e > 286ULL || (qs_e - qs_a) >= 20ULL) {
                return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                                   "invalid_ref", "Invalid surah/ayah query parameters");
            }
            surah = (uint16_t)qs_s;
            ayah_s = (uint16_t)qs_a;
            ayah_e = (uint16_t)qs_e;
            have_ref = true;
        } else if (ep_query_param_str(query_str, "q", qbuf, sizeof(qbuf)) == 1 ||
                   ep_query_param_str(query_str, "query", qbuf, sizeof(qbuf)) == 1) {
            search_q = strdup(qbuf);
            search_q_len = search_q ? strlen(search_q) : 0u;
        }
    }

    if (!have_ref && (!search_q || search_q_len == 0u)) {
        free(search_q);
        return ep_resp_err(out, 400, "Bad Request", "invalid_request_error",
                           "missing_lookup",
                           "Lookup requires ref/surah+ayah or non-empty Arabic search query");
    }

    if (!ep_quran_acquire_rdlock(ep)) {
        free(search_q);
        return ep_resp_quran_not_configured(out);
    }

    ep_sbuf_t b = {0};
    char attr_copy[256];
    snprintf(attr_copy, sizeof(attr_copy), "%s", q4_quran_db_attribution(ep->quran_db));

    if (have_ref) {
        q4_quran_surah_meta_t sm;
        memset(&sm, 0, sizeof(sm));
        bool has_sm = (q4_quran_db_get_surah(ep->quran_db, surah, &sm) == 0);
        q4_quran_ayah_view_t first_v, last_v;
        if (q4_quran_db_lookup_ayah(ep->quran_db, surah, ayah_s, &first_v) != 0 ||
            q4_quran_db_lookup_ayah(ep->quran_db, surah, ayah_e, &last_v) != 0) {
            pthread_rwlock_unlock(&ep->quran_rwlock);
            free(search_q);
            return ep_resp_err(out, 404, "Not Found", "not_found_error",
                               "ayah_not_found", "Requested surah:ayah range not found in canonical pack");
        }

        char hdr[320];
        int hn = snprintf(hdr, sizeof(hdr),
                          "{\"status\":\"ok\",\"mode\":\"ayah\",\"surah\":%u,"
                          "\"ayah_start\":%u,\"ayah_end\":%u,\"bismillah_pre\":%s,"
                          "\"revelation_place\":\"%s\",\"surah_name_en\":",
                          (unsigned)surah, (unsigned)ayah_s, (unsigned)ayah_e,
                          (has_sm && sm.bismillah_pre) ? "true" : "false",
                          (has_sm && sm.revelation_place == 1u) ? "medinan" : "meccan");
        if (hn > 0 && (size_t)hn < sizeof(hdr)) ep_sbuf_append(&b, hdr, (size_t)hn);
        ep_sbuf_json_cstr(&b, has_sm ? sm.name_en : "");
        ep_sbuf_puts(&b, ",\"surah_name_ar\":");
        ep_sbuf_json_cstr(&b, has_sm ? sm.name_ar : "");
        ep_sbuf_puts(&b, ",\"attribution\":");
        ep_sbuf_json_cstr(&b, attr_copy);
        ep_sbuf_puts(&b, ",\"ayahs\":[");

        size_t emitted = 0u;
        for (uint16_t a = ayah_s; a <= ayah_e && !b.oom; a++) {
            q4_quran_ayah_view_t av;
            if (q4_quran_db_lookup_ayah(ep->quran_db, surah, a, &av) != 0) break;
            if (emitted > 0u) ep_sbuf_append(&b, ",", 1u);
            char item[160];
            int in = snprintf(item, sizeof(item),
                              "{\"surah\":%u,\"ayah\":%u,\"madani_page\":%u,"
                              "\"juz\":%u,\"has_sajdah\":%s,\"text\":",
                              (unsigned)av.surah, (unsigned)av.ayah, (unsigned)av.madani_page,
                              (unsigned)av.juz, av.has_sajdah ? "true" : "false");
            if (in > 0 && (size_t)in < sizeof(item)) ep_sbuf_append(&b, item, (size_t)in);
            ep_sbuf_json_utf8(&b, av.text, av.text_len);
            ep_sbuf_append(&b, "}", 1u);
            emitted++;
        }
        ep_sbuf_puts(&b, "]}");
        pthread_rwlock_unlock(&ep->quran_rwlock);
    } else {
        q4_quran_search_hit_t hits[20];
        size_t nh = 0u;
        int src = q4_quran_db_search(ep->quran_db, search_q, search_q_len, top_k, hits, &nh);
        if (src != 0) {
            pthread_rwlock_unlock(&ep->quran_rwlock);
            free(search_q);
            return ep_resp_err(out, 500, "Internal Server Error", "server_error",
                               "search_failed", "Canonical Quran search failed");
        }
        ep_sbuf_puts(&b, "{\"status\":\"ok\",\"mode\":\"search\",\"query\":");
        ep_sbuf_json_utf8(&b, search_q, search_q_len);
        ep_sbuf_puts(&b, ",\"attribution\":");
        ep_sbuf_json_cstr(&b, attr_copy);
        char hm[64];
        int mn = snprintf(hm, sizeof(hm), ",\"hit_count\":%zu,\"hits\":[", nh);
        if (mn > 0 && (size_t)mn < sizeof(hm)) ep_sbuf_append(&b, hm, (size_t)mn);
        size_t emitted_hits = 0u;
        for (size_t i = 0u; i < nh && !b.oom; i++) {
            q4_quran_ayah_view_t av;
            if (q4_quran_db_lookup_ayah(ep->quran_db, hits[i].surah, hits[i].ayah, &av) != 0) continue;
            if (emitted_hits > 0u) ep_sbuf_append(&b, ",", 1u);
            double sc = isfinite(hits[i].score) ? (double)hits[i].score : 0.0;
            char item[192];
            int in = snprintf(item, sizeof(item),
                              "{\"surah\":%u,\"ayah\":%u,\"madani_page\":%u,"
                              "\"juz\":%u,\"has_sajdah\":%s,\"score\":%.4f,\"text\":",
                              (unsigned)hits[i].surah, (unsigned)hits[i].ayah,
                              (unsigned)hits[i].madani_page, (unsigned)hits[i].juz,
                              hits[i].has_sajdah ? "true" : "false", sc);
            if (in > 0 && (size_t)in < sizeof(item)) ep_sbuf_append(&b, item, (size_t)in);
            ep_sbuf_json_utf8(&b, av.text, av.text_len);
            ep_sbuf_append(&b, "}", 1u);
            emitted_hits++;
        }
        ep_sbuf_puts(&b, "]}");
        pthread_rwlock_unlock(&ep->quran_rwlock);
    }

    free(search_q);
    atomic_fetch_add_explicit(&ep->quran_lookup_requests, 1ULL, memory_order_relaxed);
    return ep_resp_set_sbuf(out, 200, "OK", &b);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
