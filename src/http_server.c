/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * http_server.c - Minimal zero-dependency OpenAI-compatible HTTP/1.1 + SSE server
 *
 * Serves:
 *   GET  /                    -> embedded mobile-first dark UI (web/index.html)
 *   GET  /health              -> {"status":"ok"}
 *   GET  /v1/models           -> OpenAI model list
 *   GET  /api/stats           -> live telemetry JSON (concurrent w/ active SSE!)
 *   GET  /api/v1/agents       -> live multi-slot Q4State agent pool telemetry JSON (#1431)
 *   POST /api/v1/agents/{id}/cancel -> instant per-agent or background kill switch (#1431)
 *   POST /api/abort           -> abort active generation immediately
 *   POST /api/prewarm         -> non-blocking RAM-only speculative prefix pre-warm (0 B flash wear!)
 *   POST /v1/chat/completions -> SSE streaming & non-streaming OpenAI chat API
 *                                supporting reasoning_effort, reasoning_content,
 *                                spec_mode, draft_n, stop, timings!
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "q4_v8_orchestrator.h"
#include "q4_v8_endpoints.h"
#include "q4_quran_verify.h"
#include "adpf_hint.h"
#include "agent_pool.h"
#include "visual_cache.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#if defined(__has_include)
#  if __has_include("build/web_index_hex.h")
#    include "build/web_index_hex.h"
#    define Q4_HAVE_EMBEDDED_WEB 1
#  elif __has_include("web_index_hex.h")
#    include "web_index_hex.h"
#    define Q4_HAVE_EMBEDDED_WEB 1
#  endif
#endif

#ifndef Q4_HAVE_EMBEDDED_WEB
static const uint8_t q4_web_index_html[] =
    "<!doctype html><html><body><h1>q4-npu</h1><p>Build with build_host.sh to embed web/index.html.</p></body></html>";
static const size_t q4_web_index_html_len = sizeof(q4_web_index_html) - 1;
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

/* ---- Tiny growable string builder ---- */
typedef struct sbuf {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sbuf_free(sbuf_t *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

static bool sbuf_reserve(sbuf_t *b, size_t extra) {
    if (extra > SIZE_MAX - 1u - b->len) return false;
    if (b->len + extra + 1 <= b->cap) return true;
    size_t nc = b->cap ? b->cap * 2 : 512;
    while (nc < b->len + extra + 1) {
        if (nc > SIZE_MAX / 2u) { nc = b->len + extra + 1; break; }
        nc *= 2;
    }
    char *nd = (char *)realloc(b->data, nc);
    if (!nd) return false;
    if (b->len == 0u) nd[0] = '\0';
    b->data = nd;
    b->cap = nc;
    return true;
}

static void sbuf_append(sbuf_t *b, const char *s, size_t n) {
    if (n == 0 || !sbuf_reserve(b, n)) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sbuf_puts(sbuf_t *b, const char *s) {
    if (s) sbuf_append(b, s, strlen(s));
}

static void sbuf_json_str(sbuf_t *b, const char *s, size_t n) {
    sbuf_append(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  sbuf_append(b, "\\\"", 2); break;
            case '\\': sbuf_append(b, "\\\\", 2); break;
            case '\b': sbuf_append(b, "\\b", 2);  break;
            case '\f': sbuf_append(b, "\\f", 2);  break;
            case '\n': sbuf_append(b, "\\n", 2);  break;
            case '\r': sbuf_append(b, "\\r", 2);  break;
            case '\t': sbuf_append(b, "\\t", 2);  break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", c);
                    sbuf_append(b, esc, 6);
                } else {
                    sbuf_append(b, (const char *)&c, 1);
                }
                break;
        }
    }
    sbuf_append(b, "\"", 1);
}

/* RFC 3629 strict UTF-8 JSON string serializer (llama.cpp#34676): preserves valid
 * 1..4-byte UTF-8 (Arabic/CJK/emoji) verbatim while replacing truncated, overlong,
 * surrogate, or lone-continuation BPE piece bytes with \ufffd so JSON stays valid! */
static void sbuf_json_utf8_str(sbuf_t *b, const uint8_t *s, size_t n) {
    sbuf_append(b, "\"", 1);
    size_t i = 0u;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80u) {
            switch (c) {
                case '"':  sbuf_append(b, "\\\"", 2); break;
                case '\\': sbuf_append(b, "\\\\", 2); break;
                case '\b': sbuf_append(b, "\\b", 2);  break;
                case '\f': sbuf_append(b, "\\f", 2);  break;
                case '\n': sbuf_append(b, "\\n", 2);  break;
                case '\r': sbuf_append(b, "\\r", 2);  break;
                case '\t': sbuf_append(b, "\\t", 2);  break;
                default:
                    if (c < 0x20u) {
                        char esc[8];
                        snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                        sbuf_append(b, esc, 6);
                    } else {
                        sbuf_append(b, (const char *)&c, 1);
                    }
                    break;
            }
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u < n && (s[i + 1u] & 0xC0u) == 0x80u) {
                sbuf_append(b, (const char *)(s + i), 2u);
                i += 2u;
            } else {
                sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u < n &&
                (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                !(c == 0xE0u && s[i + 1u] < 0xA0u) && /* reject overlong */
                !(c == 0xEDu && s[i + 1u] >= 0xA0u)) { /* reject UTF-16 surrogates */
                sbuf_append(b, (const char *)(s + i), 3u);
                i += 3u;
            } else {
                sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u < n &&
                (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                (s[i + 3u] & 0xC0u) == 0x80u &&
                !(c == 0xF0u && s[i + 1u] < 0x90u) && /* reject overlong */
                !(c == 0xF4u && s[i + 1u] >= 0x90u)) { /* reject > U+10FFFF */
                sbuf_append(b, (const char *)(s + i), 4u);
                i += 4u;
            } else {
                sbuf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else {
            sbuf_append(b, "\\ufffd", 6u);
            i += 1u;
        }
    }
    sbuf_append(b, "\"", 1);
}

int q4_http_format_json_utf8_str(const uint8_t *raw, size_t len, char *out, size_t cap) {
    if (!out || cap < 3u) return -1;
    sbuf_t b = {0};
    sbuf_json_utf8_str(&b, raw ? raw : (const uint8_t *)"", raw ? len : 0u);
    if (!b.data || b.len >= cap) {
        sbuf_free(&b);
        return -1;
    }
    memcpy(out, b.data, b.len + 1u);
    int ret = (int)b.len;
    sbuf_free(&b);
    return ret;
}

/* ---- Minimal, compliant zero-dependency JSON parser ---- */
typedef struct jcur {
    const char *p;
    const char *end;
} jcur_t;

static void j_ws(jcur_t *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) c->p++;
}

static int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static void sbuf_append_utf8(sbuf_t *b, uint32_t cp) {
    char u[4];
    if (cp < 0x80) {
        u[0] = (char)cp; sbuf_append(b, u, 1);
    } else if (cp < 0x800) {
        u[0] = (char)(0xC0 | (cp >> 6));
        u[1] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 2);
    } else if (cp < 0x10000) {
        u[0] = (char)(0xE0 | (cp >> 12));
        u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 3);
    } else if (cp <= 0x10FFFF) {
        u[0] = (char)(0xF0 | (cp >> 18));
        u[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[3] = (char)(0x80 | (cp & 0x3F));
        sbuf_append(b, u, 4);
    }
}

static bool j_parse_u4(jcur_t *c, uint32_t *out) {
    if (c->end - c->p < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hex_val(c->p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t)h;
    }
    c->p += 4;
    *out = v;
    return true;
}

static char *j_parse_string(jcur_t *c) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '"') return NULL;
    c->p++;
    sbuf_t b = {0};
    sbuf_reserve(&b, 32);
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (!b.data) return strdup("");
            b.data[b.len] = '\0';
            return b.data;
        }
        if (ch == '\\' && c->p < c->end) {
            char e = *c->p++;
            switch (e) {
                case '"':  sbuf_append(&b, "\"", 1); break;
                case '\\': sbuf_append(&b, "\\", 1); break;
                case '/':  sbuf_append(&b, "/", 1);  break;
                case 'b':  sbuf_append(&b, "\b", 1); break;
                case 'f':  sbuf_append(&b, "\f", 1); break;
                case 'n':  sbuf_append(&b, "\n", 1); break;
                case 'r':  sbuf_append(&b, "\r", 1); break;
                case 't':  sbuf_append(&b, "\t", 1); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!j_parse_u4(c, &cp)) { sbuf_free(&b); return NULL; }
                    if (cp >= 0xD800 && cp <= 0xDBFF && c->end - c->p >= 6 &&
                        c->p[0] == '\\' && c->p[1] == 'u') {
                        c->p += 2;
                        uint32_t lo = 0;
                        if (j_parse_u4(c, &lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    sbuf_append_utf8(&b, cp);
                    break;
                }
                default: sbuf_append(&b, &e, 1); break;
            }
        } else {
            sbuf_append(&b, &ch, 1);
        }
    }
    sbuf_free(&b);
    return NULL;
}

static bool j_skip_value(jcur_t *c, int depth) {
    if (depth > 64) return false;
    j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        char *s = j_parse_string(c);
        free(s);
        return s != NULL;
    }
    if (ch == '{') {
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        while (c->p < c->end) {
            char *k = j_parse_string(c);
            free(k);
            if (!k) return false;
            j_ws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!j_skip_value(c, depth + 1)) return false;
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == '}') { c->p++; return true; }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        while (c->p < c->end) {
            if (!j_skip_value(c, depth + 1)) return false;
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; return true; }
            return false;
        }
        return false;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           !isspace((unsigned char)*c->p)) {
        c->p++;
    }
    return true;
}

/* Strict RFC 8259 structural JSON validator (#103): rejects truncated strings/objects/arrays,
 * invalid literals/numbers, trailing commas, and unescaped control characters (< 0x20). */
static bool j_validate_val(jcur_t *c, int depth) {
    if (depth > 64) return false;
    j_ws(c);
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
                        uint32_t cp = 0;
                        if (!j_parse_u4(c, &cp)) return false;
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
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == '}') { c->p++; return true; }
        for (;;) {
            j_ws(c);
            if (c->p >= c->end || *c->p != '"') return false;
            if (!j_validate_val(c, depth + 1)) return false;
            j_ws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            c->p++;
            if (!j_validate_val(c, depth + 1)) return false;
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == '}') { c->p++; return true; }
            return false;
        }
    }
    if (ch == '[') {
        c->p++; j_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return true; }
        for (;;) {
            if (!j_validate_val(c, depth + 1)) return false;
            j_ws(c);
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

static bool j_validate_json_doc(const char *buf, size_t len) {
    if (!buf || len == 0u) return false;
    jcur_t c = { buf, buf + len };
    if (!j_validate_val(&c, 0)) return false;
    j_ws(&c);
    return (c.p == c.end);
}

static bool j_parse_number(jcur_t *c, double *out) {
    j_ws(c);
    if (c->p >= c->end) return false;
    char tmp[64];
    size_t n = 0;
    while (c->p < c->end && n + 1 < sizeof(tmp) &&
           (isdigit((unsigned char)*c->p) || *c->p == '-' || *c->p == '+' ||
            *c->p == '.' || *c->p == 'e' || *c->p == 'E')) {
        tmp[n++] = *c->p++;
    }
    if (n == 0) return false;
    tmp[n] = '\0';
    *out = strtod(tmp, NULL);
    return true;
}

static bool j_parse_bool(jcur_t *c, bool *out) {
    j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0)  { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

/* ---- Parsed chat completion request (v47: tools, tool_calls, video, video_url, chat_template_kwargs) ---- */
typedef struct owned_part {
    q4_part_kind_t kind;
    char          *text_or_uri;  /* TEXT, IMAGE data URI, or VIDEO data:video/ URI */
    char         **frame_uris;   /* VIDEO frame-array: data:image/ URIs */
    size_t         n_frame_uris;
    bool           has_fps;
    double         fps;
} owned_part_t;

typedef struct owned_tool_call {
    char *id;
    char *name;
    char *arguments;
} owned_tool_call_t;

typedef struct owned_msg {
    char              *role;
    char              *content;
    char              *reasoning;
    char              *tool_call_id;
    owned_part_t      *parts;
    size_t             n_parts;
    owned_tool_call_t *tool_calls;
    size_t             n_tool_calls;
} owned_msg_t;

typedef struct chat_req {
    owned_msg_t          *msgs;
    size_t                n_msgs;
    size_t                n_images;
    size_t                n_videos;
    bool                  img_error;
    char                  img_err_msg[384];
    bool                  stream;
    bool                  stream_include_usage; /* #442: stream_options.include_usage */
    bool                  has_enable_thinking;
    bool                  enable_thinking;
    bool                  has_effort;
    bool                  effort_auto;
    q4_think_effort_t     effort;
    bool                  has_reflex_override;
    bool                  reflex_override_val;
    bool                  preserve_thinking;
    q4_tool_def_t        *tools;
    size_t                n_tools;
    q4_tool_choice_kind_t tool_choice;
    char                 *forced_tool_name;
    bool                  parallel_tool_calls;
    double                mm_fps;
    bool                  mm_do_sample_frames;
    bool                  has_vision_max_pixels;
    bool                  vision_max_pixels_explicit;
    uint32_t              vision_max_pixels;
    bool                  has_video_max_pixels;
    uint64_t              video_max_pixels;
    bool                  has_thinking_budget;
    bool                  want_logprobs; /* #638: OpenAI logprobs=true (0% overhead when false) */
    uint8_t               top_logprobs;  /* #638: OpenAI top_logprobs in 0..5 */
    q4_gen_params_t       gp;
    char                 *stop_owned[8];
} chat_req_t;

static void owned_msg_free_parts(owned_msg_t *m) {
    for (size_t j = 0; j < m->n_parts; j++) {
        free(m->parts[j].text_or_uri);
        for (size_t k = 0; k < m->parts[j].n_frame_uris; k++) {
            free(m->parts[j].frame_uris[k]);
        }
        free(m->parts[j].frame_uris);
    }
    free(m->parts);
    m->parts = NULL;
    m->n_parts = 0u;
}

static void owned_msg_free_tool_calls(owned_msg_t *m) {
    for (size_t j = 0; j < m->n_tool_calls; j++) {
        free(m->tool_calls[j].id);
        free(m->tool_calls[j].name);
        free(m->tool_calls[j].arguments);
    }
    free(m->tool_calls);
    m->tool_calls = NULL;
    m->n_tool_calls = 0u;
}

static void chat_req_free(chat_req_t *r) {
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning);
        free(r->msgs[i].tool_call_id);
        owned_msg_free_parts(&r->msgs[i]);
        owned_msg_free_tool_calls(&r->msgs[i]);
    }
    free(r->msgs);
    q4_tools_free(r->tools, r->n_tools);
    free(r->forced_tool_name);
    for (int i = 0; i < 8; i++) free(r->stop_owned[i]);
}

static void req_set_err(chat_req_t *r, const char *msg) {
    if (r && !r->img_error) {
        r->img_error = true;
        snprintf(r->img_err_msg, sizeof(r->img_err_msg), "%s", msg ? msg : "Invalid request");
    }
}

static bool validate_data_uri(const char *uri, const char *prefix, size_t prefix_len,
                              size_t max_bytes, const char **out_b64) {
    if (!uri) return false;
    if (strncasecmp(uri, prefix, prefix_len) != 0) return false;
    const char *comma = strchr(uri + prefix_len, ',');
    if (!comma || (size_t)(comma - uri) > 128u) return false;
    if (comma - uri < 7 || strncasecmp(comma - 7, ";base64", 7) != 0) return false;
    if (strlen(comma + 1) > (max_bytes * 4u) / 3u + 16u) return false;
    if (out_b64) *out_b64 = comma + 1;
    return true;
}

static owned_part_t *msg_push_part_slot(owned_msg_t *m, q4_part_kind_t kind) {
    if (!m) return NULL;
    owned_part_t *np = (owned_part_t *)realloc(m->parts, (m->n_parts + 1u) * sizeof(owned_part_t));
    if (!np) return NULL;
    m->parts = np;
    owned_part_t *slot = &m->parts[m->n_parts++];
    memset(slot, 0, sizeof(*slot));
    slot->kind = kind;
    return slot;
}

static bool msg_push_part(owned_msg_t *m, q4_part_kind_t kind, char *val) {
    if (!m || !val) { free(val); return false; }
    owned_part_t *slot = msg_push_part_slot(m, kind);
    if (!slot) { free(val); return false; }
    slot->text_or_uri = val;
    return true;
}

static char *parse_url_obj(jcur_t *c) {
    j_ws(c);
    if (c->p >= c->end) return NULL;
    if (*c->p == '"') return j_parse_string(c);
    if (*c->p != '{') { j_skip_value(c, 3); return NULL; }
    c->p++;
    char *url = NULL;
    while (c->p < c->end) {
        j_ws(c);
        if (*c->p == '}') { c->p++; break; }
        char *k = j_parse_string(c);
        if (!k) break;
        j_ws(c);
        if (c->p < c->end && *c->p == ':') c->p++;
        if (strcmp(k, "url") == 0) {
            free(url);
            url = j_parse_string(c);
        } else {
            j_skip_value(c, 4);
        }
        free(k);
        j_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
    return url;
}

static void parse_msg_tool_calls(jcur_t *c, owned_msg_t *m) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '[') { j_skip_value(c, 2); return; }
    c->p++;
    while (c->p < c->end) {
        j_ws(c);
        if (*c->p == ']') { c->p++; break; }
        if (*c->p != '{') { j_skip_value(c, 3); }
        else {
            c->p++;
            owned_tool_call_t tc = {0};
            while (c->p < c->end) {
                j_ws(c);
                if (*c->p == '}') { c->p++; break; }
                char *k = j_parse_string(c);
                if (!k) break;
                j_ws(c);
                if (c->p < c->end && *c->p == ':') c->p++;
                j_ws(c);
                if (strcmp(k, "id") == 0) {
                    free(tc.id); tc.id = j_parse_string(c);
                } else if (strcmp(k, "name") == 0) {
                    free(tc.name); tc.name = j_parse_string(c);
                } else if (strcmp(k, "arguments") == 0) {
                    free(tc.arguments);
                    if (c->p < c->end && *c->p == '"') {
                        tc.arguments = j_parse_string(c);
                    } else {
                        const char *as = c->p;
                        if (j_skip_value(c, 4) && c->p > as) {
                            tc.arguments = (char *)malloc((size_t)(c->p - as) + 1);
                            if (tc.arguments) {
                                memcpy(tc.arguments, as, (size_t)(c->p - as));
                                tc.arguments[c->p - as] = '\0';
                            }
                        }
                    }
                } else if (strcmp(k, "function") == 0 && c->p < c->end && *c->p == '{') {
                    c->p++;
                    while (c->p < c->end) {
                        j_ws(c);
                        if (*c->p == '}') { c->p++; break; }
                        char *fk = j_parse_string(c);
                        if (!fk) break;
                        j_ws(c);
                        if (c->p < c->end && *c->p == ':') c->p++;
                        j_ws(c);
                        if (strcmp(fk, "name") == 0) {
                            free(tc.name); tc.name = j_parse_string(c);
                        } else if (strcmp(fk, "arguments") == 0) {
                            free(tc.arguments);
                            if (c->p < c->end && *c->p == '"') {
                                tc.arguments = j_parse_string(c);
                            } else {
                                const char *as = c->p;
                                if (j_skip_value(c, 5) && c->p > as) {
                                    tc.arguments = (char *)malloc((size_t)(c->p - as) + 1);
                                    if (tc.arguments) {
                                        memcpy(tc.arguments, as, (size_t)(c->p - as));
                                        tc.arguments[c->p - as] = '\0';
                                    }
                                }
                            }
                        } else {
                            j_skip_value(c, 5);
                        }
                        free(fk);
                        j_ws(c);
                        if (c->p < c->end && *c->p == ',') c->p++;
                    }
                } else {
                    j_skip_value(c, 4);
                }
                free(k);
                j_ws(c);
                if (c->p < c->end && *c->p == ',') c->p++;
            }
            if (tc.name) {
                owned_tool_call_t *nt = (owned_tool_call_t *)realloc(
                    m->tool_calls, (m->n_tool_calls + 1u) * sizeof(owned_tool_call_t));
                if (nt) {
                    m->tool_calls = nt;
                    m->tool_calls[m->n_tool_calls++] = tc;
                } else {
                    free(tc.id); free(tc.name); free(tc.arguments);
                }
            } else {
                free(tc.id); free(tc.name); free(tc.arguments);
            }
        }
        j_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
}

static void req_append_msg_direct(chat_req_t *r, owned_msg_t m) {
    if (!r) {
        free(m.role); free(m.content); free(m.reasoning); free(m.tool_call_id);
        owned_msg_free_parts(&m); owned_msg_free_tool_calls(&m);
        return;
    }
    owned_msg_t *nm = (owned_msg_t *)realloc(r->msgs, (r->n_msgs + 1u) * sizeof(owned_msg_t));
    if (!nm) {
        free(m.role); free(m.content); free(m.reasoning); free(m.tool_call_id);
        owned_msg_free_parts(&m); owned_msg_free_tool_calls(&m);
        return;
    }
    r->msgs = nm;
    r->msgs[r->n_msgs++] = m;
}

static void msg_append_tool_call_item(owned_msg_t *m, char *id, char *name, char *args) {
    if (!m || !name) { free(id); free(name); free(args); return; }
    owned_tool_call_t *nt = (owned_tool_call_t *)realloc(
        m->tool_calls, (m->n_tool_calls + 1u) * sizeof(owned_tool_call_t));
    if (!nt) { free(id); free(name); free(args); return; }
    m->tool_calls = nt;
    m->tool_calls[m->n_tool_calls].id        = id;
    m->tool_calls[m->n_tool_calls].name      = name;
    m->tool_calls[m->n_tool_calls].arguments = args ? args : strdup("{}");
    m->n_tool_calls++;
}

static char *parse_anthropic_image_source(jcur_t *c) {
    j_ws(c);
    if (c->p >= c->end || *c->p != '{') { j_skip_value(c, 3); return NULL; }
    c->p++;
    char *stype = NULL, *mtype = NULL, *data = NULL, *url = NULL;
    while (c->p < c->end) {
        j_ws(c);
        if (*c->p == '}') { c->p++; break; }
        char *k = j_parse_string(c);
        if (!k) break;
        j_ws(c);
        if (c->p < c->end && *c->p == ':') c->p++;
        j_ws(c);
        if (strcmp(k, "type") == 0)            { free(stype); stype = j_parse_string(c); }
        else if (strcmp(k, "media_type") == 0) { free(mtype); mtype = j_parse_string(c); }
        else if (strcmp(k, "data") == 0)       { free(data);  data  = j_parse_string(c); }
        else if (strcmp(k, "url") == 0)        { free(url);   url   = j_parse_string(c); }
        else j_skip_value(c, 4);
        free(k);
        j_ws(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
    char *out = NULL;
    if (stype && strcmp(stype, "base64") == 0 && mtype && data) {
        size_t ml = strlen(mtype), dl = strlen(data);
        out = (char *)malloc(5u + ml + 8u + dl + 1u);
        if (out) snprintf(out, 5u + ml + 8u + dl + 1u, "data:%s;base64,%s", mtype, data);
    } else if (url) {
        out = url; url = NULL;
    }
    free(stype); free(mtype); free(data); free(url);
    return out;
}

static char *parse_msg_content_mm(jcur_t *c, owned_msg_t *m_out, chat_req_t *req_out) {
    j_ws(c);
    if (c->p >= c->end) return NULL;
    if (*c->p == '"') return j_parse_string(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return strdup(""); }
    if (*c->p == '[') {
        /* Parse OpenAI/Responses/Anthropic multimodal content array */
        c->p++;
        sbuf_t b = {0};
        j_ws(c);
        if (c->p < c->end && *c->p == ']') { c->p++; return strdup(""); }
        while (c->p < c->end) {
            j_ws(c);
            if (*c->p == '"') {
                char *s = j_parse_string(c);
                if (s) {
                    sbuf_puts(&b, s);
                    if (m_out) (void)msg_push_part(m_out, Q4_PART_TEXT, s);
                    else free(s);
                }
            } else if (*c->p == '{') {
                c->p++;
                char *ptype = NULL, *ptext = NULL, *purl = NULL, *vurl = NULL;
                char *pthink = NULL, *p_id = NULL, *p_name = NULL, *p_input = NULL;
                char *p_tu_id = NULL, *p_tr_content = NULL;
                char **f_uris = NULL;
                size_t n_furis = 0u;
                bool has_fps = false;
                double part_fps = 0.0;
                while (c->p < c->end) {
                    j_ws(c);
                    if (*c->p == '}') { c->p++; break; }
                    char *k = j_parse_string(c);
                    if (!k) break;
                    j_ws(c);
                    if (c->p < c->end && *c->p == ':') c->p++;
                    j_ws(c);
                    if (strcmp(k, "type") == 0) {
                        free(ptype); ptype = j_parse_string(c);
                    } else if (strcmp(k, "text") == 0) {
                        free(ptext); ptext = j_parse_string(c);
                    } else if (strcmp(k, "thinking") == 0) {
                        free(pthink); pthink = j_parse_string(c);
                    } else if (strcmp(k, "id") == 0) {
                        free(p_id); p_id = j_parse_string(c);
                    } else if (strcmp(k, "name") == 0) {
                        free(p_name); p_name = j_parse_string(c);
                    } else if (strcmp(k, "tool_use_id") == 0) {
                        free(p_tu_id); p_tu_id = j_parse_string(c);
                    } else if (strcmp(k, "input") == 0) {
                        free(p_input);
                        if (c->p < c->end && *c->p == '"') {
                            p_input = j_parse_string(c);
                        } else {
                            const char *as = c->p;
                            if (j_skip_value(c, 3) && c->p > as) {
                                p_input = (char *)malloc((size_t)(c->p - as) + 1u);
                                if (p_input) {
                                    memcpy(p_input, as, (size_t)(c->p - as));
                                    p_input[c->p - as] = '\0';
                                }
                            }
                        }
                    } else if (strcmp(k, "content") == 0) {
                        free(p_tr_content);
                        p_tr_content = parse_msg_content_mm(c, NULL, NULL);
                    } else if (strcmp(k, "source") == 0) {
                        free(purl); purl = parse_anthropic_image_source(c);
                    } else if (strcmp(k, "image_url") == 0) {
                        free(purl); purl = parse_url_obj(c);
                    } else if (strcmp(k, "video_url") == 0) {
                        free(vurl); vurl = parse_url_obj(c);
                    } else if (strcmp(k, "fps") == 0) {
                        double fv = 0.0;
                        if (j_parse_number(c, &fv)) { has_fps = true; part_fps = fv; }
                        else j_skip_value(c, 3);
                    } else if (strcmp(k, "frames") == 0 && c->p < c->end && *c->p == '[') {
                        c->p++;
                        while (c->p < c->end) {
                            j_ws(c);
                            if (*c->p == ']') { c->p++; break; }
                            char *fu = j_parse_string(c);
                            if (fu) {
                                char **nf = (char **)realloc(f_uris, (n_furis + 1u) * sizeof(char *));
                                if (nf) { f_uris = nf; f_uris[n_furis++] = fu; }
                                else free(fu);
                            } else {
                                j_skip_value(c, 3);
                            }
                            j_ws(c);
                            if (c->p < c->end && *c->p == ',') c->p++;
                        }
                    } else {
                        j_skip_value(c, 2);
                    }
                    free(k);
                    j_ws(c);
                    if (c->p < c->end && *c->p == ',') c->p++;
                }

                /* Reject audio / audio_url cleanly (Qwen4-35B-A3B has zero audio encoder weights) */
                if (ptype && (strcmp(ptype, "audio") == 0 || strcmp(ptype, "audio_url") == 0 ||
                              strcmp(ptype, "input_audio") == 0)) {
                    req_set_err(req_out, "Audio input is not supported by Qwen4-35B-A3B (no audio encoder weights)");
                } else if (ptype && strcmp(ptype, "thinking") == 0 && pthink) {
                    if (m_out) {
                        if (!m_out->reasoning) { m_out->reasoning = pthink; pthink = NULL; }
                        else {
                            size_t l1 = strlen(m_out->reasoning), l2 = strlen(pthink);
                            char *cat = (char *)realloc(m_out->reasoning, l1 + l2 + 2u);
                            if (cat) {
                                cat[l1] = '\n';
                                memcpy(cat + l1 + 1u, pthink, l2 + 1u);
                                m_out->reasoning = cat;
                            }
                        }
                    }
                } else if (ptype && strcmp(ptype, "tool_use") == 0 && p_name) {
                    if (m_out) {
                        msg_append_tool_call_item(m_out, p_id, p_name, p_input);
                        p_id = NULL; p_name = NULL; p_input = NULL;
                    }
                } else if (ptype && strcmp(ptype, "tool_result") == 0 && p_tu_id && req_out) {
                    owned_msg_t tm_res = {0};
                    tm_res.role         = strdup("tool");
                    tm_res.tool_call_id = p_tu_id; p_tu_id = NULL;
                    tm_res.content      = p_tr_content ? p_tr_content : strdup("");
                    p_tr_content        = NULL;
                    req_append_msg_direct(req_out, tm_res);
                } else if ((ptype && strcmp(ptype, "video_url") == 0) || vurl != NULL) {
                    if (!vurl || !validate_data_uri(vurl, "data:video/", 11, Q4_VIS_MAX_VIDEO_FILE_BYTES, NULL)) {
                        req_set_err(req_out, "Only data:video/<subtype>;base64,... URIs <= 32 MiB are permitted for video_url");
                    } else if (req_out && req_out->n_videos >= 8u) {
                        req_set_err(req_out, "Too many videos in request (max 8)");
                    } else {
                        if (req_out) req_out->n_videos++;
                        if (m_out) {
                            owned_part_t *sl = msg_push_part_slot(m_out, Q4_PART_VIDEO);
                            if (sl) {
                                sl->text_or_uri = vurl; vurl = NULL;
                                sl->has_fps = has_fps; sl->fps = part_fps;
                            }
                        }
                    }
                } else if (ptype && strcmp(ptype, "video") == 0) {
                    if (n_furis == 0u || n_furis > Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES) {
                        req_set_err(req_out, "video frames[] must contain 1..64 data:image/*;base64,... URIs");
                    } else if (has_fps && part_fps <= 0.0) {
                        req_set_err(req_out, "video fps must be > 0");
                    } else if (req_out && req_out->n_videos >= 8u) {
                        req_set_err(req_out, "Too many videos in request (max 8)");
                    } else {
                        size_t tot_b64 = 0u;
                        bool all_ok = true;
                        for (size_t fi = 0; fi < n_furis; fi++) {
                            const char *b64p = NULL;
                            if (!validate_data_uri(f_uris[fi], "data:image/", 11, Q4_VIS_MAX_FILE_BYTES, &b64p)) {
                                all_ok = false; break;
                            }
                            tot_b64 += strlen(b64p);
                        }
                        if (!all_ok) {
                            req_set_err(req_out, "Every entry in video frames[] must be a valid data:image/<mime>;base64,... URI");
                        } else if (tot_b64 > ((size_t)Q4_VIS_MAX_FILE_BYTES * 4u) / 3u + 4096u) {
                            req_set_err(req_out, "Total video frames[] payload exceeds 32 MiB limit");
                        } else {
                            if (req_out) req_out->n_videos++;
                            if (m_out) {
                                owned_part_t *sl = msg_push_part_slot(m_out, Q4_PART_VIDEO);
                                if (sl) {
                                    sl->frame_uris = f_uris; f_uris = NULL;
                                    sl->n_frame_uris = n_furis; n_furis = 0u;
                                    sl->has_fps = has_fps; sl->fps = part_fps;
                                }
                            }
                        }
                    }
                } else if (purl && (!ptype || strcmp(ptype, "image_url") == 0 ||
                                    strcmp(ptype, "input_image") == 0 || strcmp(ptype, "image") == 0)) {
                    const char *b64p = NULL;
                    if (!validate_data_uri(purl, "data:image/", 11, Q4_VIS_MAX_FILE_BYTES, &b64p)) {
                        const char *comma = (strncasecmp(purl, "data:image/", 11) == 0) ? strchr(purl + 11, ',') : NULL;
                        bool scheme_ok = (comma != NULL && (size_t)(comma - purl) <= 128u &&
                                          comma - purl >= 7 && strncasecmp(comma - 7, ";base64", 7) == 0);
                        req_set_err(req_out, scheme_ok
                            ? "Image payload exceeds 32 MiB limit"
                            : "Only data:image/<mime>;base64,... URIs are permitted (local paths and remote URLs disabled)");
                    } else if (req_out && req_out->n_images >= Q4_VIS_MAX_IMAGES_PER_REQ) {
                        req_set_err(req_out, "Too many images in request (max 16)");
                    } else {
                        if (req_out) req_out->n_images++;
                        if (m_out) { (void)msg_push_part(m_out, Q4_PART_IMAGE, purl); purl = NULL; }
                    }
                }
                if (ptext) {
                    sbuf_puts(&b, ptext);
                    if (m_out) { (void)msg_push_part(m_out, Q4_PART_TEXT, ptext); ptext = NULL; }
                }
                free(purl);
                free(vurl);
                free(ptext);
                free(ptype);
                free(pthink);
                free(p_id);
                free(p_name);
                free(p_input);
                free(p_tu_id);
                free(p_tr_content);
                for (size_t fi = 0; fi < n_furis; fi++) free(f_uris[fi]);
                free(f_uris);
            } else {
                j_skip_value(c, 2);
            }
            j_ws(c);
            if (c->p < c->end && *c->p == ',') { c->p++; continue; }
            if (c->p < c->end && *c->p == ']') { c->p++; break; }
            break;
        }
        return b.data ? b.data : strdup("");
    }
    j_skip_value(c, 2);
    return strdup("");
}

static char *parse_msg_content(jcur_t *c) {
    return parse_msg_content_mm(c, NULL, NULL);
}

typedef enum http_api_proto {
    PROTO_OPENAI_CHAT        = 0,
    PROTO_OPENAI_RESPONSES   = 1,
    PROTO_ANTHROPIC_MESSAGES = 2
} http_api_proto_t;

static bool parse_chat_req_ex(const char *body, size_t len,
                              const q4_http_config_t *hcfg,
                              http_api_proto_t proto,
                              chat_req_t *r) {
    memset(r, 0, sizeof(*r));
    q4_gen_params_default(&r->gp);
    r->gp.think_effort     = hcfg->default_think;
    r->gp.spec_mode        = hcfg->default_spec;
    r->gp.draft_n          = hcfg->default_draft_n;
    r->gp.draft_adaptive   = hcfg->default_draft_adaptive;
    r->gp.draft_tree       = hcfg->default_draft_tree;
    if (hcfg->default_mtp_window > 0u) r->gp.mtp_window = hcfg->default_mtp_window;
    r->effort              = hcfg->default_think;
    r->preserve_thinking   = true;
    r->tool_choice         = Q4_TOOL_CHOICE_AUTO;
    r->parallel_tool_calls = true;
    r->mm_fps              = Q4_VIS_DEFAULT_VIDEO_FPS;
    r->mm_do_sample_frames = true;

    char *sys_prepend = NULL;

    if (!j_validate_json_doc(body, len)) return false;

    jcur_t c = { body, body + len };
    j_ws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    c.p++;

    while (c.p < c.end) {
        j_ws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *key = j_parse_string(&c);
        if (!key) { free(sys_prepend); return false; }
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') { free(key); free(sys_prepend); return false; }
        c.p++;
        j_ws(&c);

        if ((strcmp(key, "system") == 0 && proto == PROTO_ANTHROPIC_MESSAGES) ||
            (strcmp(key, "instructions") == 0 && proto == PROTO_OPENAI_RESPONSES)) {
            free(sys_prepend);
            sys_prepend = parse_msg_content(&c);
        } else if (strcmp(key, "input") == 0 && proto == PROTO_OPENAI_RESPONSES) {
            if (c.p < c.end && *c.p == '"') {
                char *txt = j_parse_string(&c);
                if (txt) {
                    owned_msg_t m = {0};
                    m.role    = strdup("user");
                    m.content = txt;
                    req_append_msg_direct(r, m);
                }
            } else if (c.p < c.end && *c.p == '[') {
                c.p++;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == ']') { c.p++; break; }
                    if (*c.p != '{') { j_skip_value(&c, 1); }
                    else {
                        c.p++;
                        owned_msg_t m = {0};
                        char *itype = NULL, *call_id = NULL, *fn_name = NULL, *fn_args = NULL, *fn_out = NULL;
                        while (c.p < c.end) {
                            j_ws(&c);
                            if (*c.p == '}') { c.p++; break; }
                            char *mk = j_parse_string(&c);
                            if (!mk) break;
                            j_ws(&c);
                            if (c.p < c.end && *c.p == ':') c.p++;
                            j_ws(&c);
                            if (strcmp(mk, "type") == 0) {
                                free(itype); itype = j_parse_string(&c);
                            } else if (strcmp(mk, "role") == 0) {
                                free(m.role); m.role = j_parse_string(&c);
                            } else if (strcmp(mk, "content") == 0) {
                                free(m.content); owned_msg_free_parts(&m);
                                m.content = parse_msg_content_mm(&c, &m, r);
                            } else if (strcmp(mk, "call_id") == 0) {
                                free(call_id); call_id = j_parse_string(&c);
                            } else if (strcmp(mk, "name") == 0) {
                                free(fn_name); fn_name = j_parse_string(&c);
                            } else if (strcmp(mk, "arguments") == 0) {
                                free(fn_args); fn_args = j_parse_string(&c);
                            } else if (strcmp(mk, "output") == 0) {
                                free(fn_out); fn_out = parse_msg_content(&c);
                            } else {
                                j_skip_value(&c, 2);
                            }
                            free(mk);
                            j_ws(&c);
                            if (c.p < c.end && *c.p == ',') c.p++;
                        }
                        if (itype && strcmp(itype, "function_call_output") == 0) {
                            free(m.role); m.role = strdup("tool");
                            free(m.tool_call_id); m.tool_call_id = call_id; call_id = NULL;
                            free(m.content); m.content = fn_out ? fn_out : strdup(""); fn_out = NULL;
                            req_append_msg_direct(r, m);
                        } else if (itype && strcmp(itype, "function_call") == 0 && fn_name) {
                            free(m.role); m.role = strdup("assistant");
                            msg_append_tool_call_item(&m, call_id, fn_name, fn_args);
                            call_id = NULL; fn_name = NULL; fn_args = NULL;
                            req_append_msg_direct(r, m);
                        } else if (m.role || m.content || m.n_parts > 0u) {
                            if (!m.role) m.role = strdup("user");
                            req_append_msg_direct(r, m);
                        } else {
                            free(m.role); free(m.content); free(m.reasoning); free(m.tool_call_id);
                            owned_msg_free_parts(&m); owned_msg_free_tool_calls(&m);
                        }
                        free(itype); free(call_id); free(fn_name); free(fn_args); free(fn_out);
                    }
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "messages") == 0 && c.p < c.end && *c.p == '[') {
            c.p++;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == ']') { c.p++; break; }
                if (*c.p != '{') { j_skip_value(&c, 1); }
                else {
                    c.p++;
                    owned_msg_t m = {0};
                    char *fallback_id = NULL;
                    const size_t before_n = r->n_msgs;
                    while (c.p < c.end) {
                        j_ws(&c);
                        if (*c.p == '}') { c.p++; break; }
                        char *mk = j_parse_string(&c);
                        if (!mk) break;
                        j_ws(&c);
                        if (c.p < c.end && *c.p == ':') c.p++;
                        if (strcmp(mk, "role") == 0) {
                            free(m.role); m.role = j_parse_string(&c);
                        } else if (strcmp(mk, "content") == 0) {
                            free(m.content); owned_msg_free_parts(&m);
                            m.content = parse_msg_content_mm(&c, &m, r);
                        } else if (strcmp(mk, "reasoning_content") == 0 || strcmp(mk, "reasoning") == 0) {
                            free(m.reasoning); m.reasoning = parse_msg_content(&c);
                        } else if (strcmp(mk, "tool_call_id") == 0) {
                            free(m.tool_call_id); m.tool_call_id = j_parse_string(&c);
                        } else if (strcmp(mk, "id") == 0) {
                            free(fallback_id); fallback_id = j_parse_string(&c);
                        } else if (strcmp(mk, "tool_calls") == 0) {
                            owned_msg_free_tool_calls(&m);
                            parse_msg_tool_calls(&c, &m);
                        } else {
                            j_skip_value(&c, 2);
                        }
                        free(mk);
                        j_ws(&c);
                        if (c.p < c.end && *c.p == ',') c.p++;
                    }
                    if (!m.tool_call_id && fallback_id) {
                        m.tool_call_id = fallback_id; fallback_id = NULL;
                    }
                    free(fallback_id);
                    /* Skip empty Anthropic user shell when content[] held only tool_result blocks */
                    const bool only_tool_results =
                        (r->n_msgs > before_n && m.n_parts == 0u && m.n_tool_calls == 0u &&
                         (!m.content || m.content[0] == '\0') && (!m.reasoning || m.reasoning[0] == '\0'));
                    if (only_tool_results) {
                        free(m.role); free(m.content); free(m.reasoning); free(m.tool_call_id);
                        owned_msg_free_parts(&m); owned_msg_free_tool_calls(&m);
                    } else {
                        req_append_msg_direct(r, m);
                    }
                }
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "tools") == 0) {
            const char *ts = c.p;
            if (c.p < c.end && *c.p == '[') {
                if (!j_skip_value(&c, 1)) { free(key); return false; }
                q4_tools_free(r->tools, r->n_tools);
                r->tools = NULL; r->n_tools = 0u;
                if (q4_tools_parse_json_array(ts, (size_t)(c.p - ts), &r->tools, &r->n_tools) != 0) {
                    req_set_err(r, "Invalid tools[] JSON schema definition");
                }
            } else if (c.end - c.p >= 4 && memcmp(c.p, "null", 4) == 0) {
                c.p += 4;
            } else {
                req_set_err(r, "tools must be a JSON array");
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "tool_choice") == 0) {
            if (c.p < c.end && *c.p == '"') {
                char *tc = j_parse_string(&c);
                if (tc) {
                    if (strcmp(tc, "auto") == 0) r->tool_choice = Q4_TOOL_CHOICE_AUTO;
                    else if (strcmp(tc, "none") == 0) r->tool_choice = Q4_TOOL_CHOICE_NONE;
                    else if (strcmp(tc, "required") == 0) r->tool_choice = Q4_TOOL_CHOICE_REQUIRED;
                    else req_set_err(r, "Invalid tool_choice (use auto|none|required|function object)");
                    free(tc);
                }
            } else if (c.p < c.end && *c.p == '{') {
                c.p++;
                char *fn_name = NULL;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == '}') { c.p++; break; }
                    char *tk = j_parse_string(&c);
                    if (!tk) break;
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ':') c.p++;
                    j_ws(&c);
                    if (strcmp(tk, "function") == 0 && c.p < c.end && *c.p == '{') {
                        c.p++;
                        while (c.p < c.end) {
                            j_ws(&c);
                            if (*c.p == '}') { c.p++; break; }
                            char *fk = j_parse_string(&c);
                            if (!fk) break;
                            j_ws(&c);
                            if (c.p < c.end && *c.p == ':') c.p++;
                            if (strcmp(fk, "name") == 0) { free(fn_name); fn_name = j_parse_string(&c); }
                            else j_skip_value(&c, 4);
                            free(fk);
                            j_ws(&c);
                            if (c.p < c.end && *c.p == ',') c.p++;
                        }
                    } else if (strcmp(tk, "name") == 0) {
                        free(fn_name); fn_name = j_parse_string(&c);
                    } else {
                        j_skip_value(&c, 3);
                    }
                    free(tk);
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
                if (fn_name && fn_name[0]) {
                    r->tool_choice = Q4_TOOL_CHOICE_FUNCTION;
                    free(r->forced_tool_name);
                    r->forced_tool_name = fn_name;
                } else {
                    free(fn_name);
                    req_set_err(r, "tool_choice function object requires function.name");
                }
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "parallel_tool_calls") == 0) {
            bool b = true; if (j_parse_bool(&c, &b)) r->parallel_tool_calls = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "chat_template_kwargs") == 0 && c.p < c.end && *c.p == '{') {
            c.p++;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == '}') { c.p++; break; }
                char *ck = j_parse_string(&c);
                if (!ck) break;
                j_ws(&c);
                if (c.p < c.end && *c.p == ':') c.p++;
                j_ws(&c);
                if (strcmp(ck, "enable_thinking") == 0) {
                    bool b = false;
                    if (j_parse_bool(&c, &b)) { r->has_enable_thinking = true; r->enable_thinking = b; }
                    else j_skip_value(&c, 2);
                } else if (strcmp(ck, "preserve_thinking") == 0) {
                    bool b = true;
                    if (j_parse_bool(&c, &b)) r->preserve_thinking = b;
                    else j_skip_value(&c, 2);
                } else if (strcmp(ck, "reasoning_effort") == 0) {
                    char *v = j_parse_string(&c);
                    if (v) {
                        q4_think_effort_t ef;
                        if (strcasecmp(v, "auto") == 0) {
                            r->effort_auto = true;
                            r->has_effort  = false;
                        } else if (q4_think_from_str(v, &ef)) {
                            r->effort      = ef;
                            r->has_effort  = true;
                            r->effort_auto = false;
                        } else req_set_err(r, "Invalid reasoning_effort in chat_template_kwargs");
                        free(v);
                    } else j_skip_value(&c, 2);
                } else if (strcmp(ck, "thinking_budget") == 0 || strcmp(ck, "max_think_tokens") == 0) {
                    double d = 0.0;
                    if (j_parse_number(&c, &d)) {
                        if (d < 0.0) d = 0.0;
                        if (d > 32768.0) d = 32768.0;
                        if (!r->has_thinking_budget) {
                            r->gp.thinking_budget = (int32_t)d;
                            r->has_thinking_budget = true;
                        }
                    } else j_skip_value(&c, 2);
                } else if (strcmp(ck, "think_eos_ban") == 0) {
                    bool b = true;
                    if (j_parse_bool(&c, &b)) r->gp.think_eos_ban = b;
                    else j_skip_value(&c, 2);
                } else {
                    j_skip_value(&c, 2);
                }
                free(ck);
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "mm_processor_kwargs") == 0 && c.p < c.end && *c.p == '{') {
            c.p++;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == '}') { c.p++; break; }
                char *mk = j_parse_string(&c);
                if (!mk) break;
                j_ws(&c);
                if (c.p < c.end && *c.p == ':') c.p++;
                j_ws(&c);
                if (strcmp(mk, "fps") == 0) {
                    double fv = 2.0;
                    if (j_parse_number(&c, &fv)) {
                        if (fv > 0.0) r->mm_fps = fv;
                        else req_set_err(r, "mm_processor_kwargs.fps must be > 0");
                    } else j_skip_value(&c, 2);
                } else if (strcmp(mk, "do_sample_frames") == 0) {
                    bool b = true;
                    if (j_parse_bool(&c, &b)) r->mm_do_sample_frames = b;
                    else j_skip_value(&c, 2);
                } else {
                    j_skip_value(&c, 2);
                }
                free(mk);
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "stream") == 0) {
            bool b = false; if (j_parse_bool(&c, &b)) r->stream = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "logprobs") == 0) {
            bool b = false;
            if (j_parse_bool(&c, &b)) {
                r->want_logprobs    = b;
                r->gp.want_logprobs = b;
            } else {
                req_set_err(r, "logprobs must be a boolean");
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "top_logprobs") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                int iv = (int)d;
                if (d < 0.0 || d > (double)Q4_MAX_TOP_LOGPROBS || (double)iv != d) {
                    req_set_err(r, "top_logprobs must be an integer in 0..5");
                } else {
                    r->top_logprobs    = (uint8_t)iv;
                    r->gp.top_logprobs = (uint8_t)iv;
                }
            } else {
                req_set_err(r, "top_logprobs must be an integer in 0..5");
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "stream_options") == 0) {
            if (c.p < c.end && *c.p == '{') {
                c.p++;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == '}') { c.p++; break; }
                    char *sk = j_parse_string(&c);
                    if (!sk) break;
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ':') c.p++;
                    j_ws(&c);
                    if (strcmp(sk, "include_usage") == 0) {
                        bool b = false;
                        if (j_parse_bool(&c, &b)) r->stream_include_usage = b;
                        else j_skip_value(&c, 2);
                    } else {
                        j_skip_value(&c, 2);
                    }
                    free(sk);
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "enable_thinking") == 0) {
            bool b = false;
            if (j_parse_bool(&c, &b)) { r->has_enable_thinking = true; r->enable_thinking = b; }
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "preserve_thinking") == 0) {
            bool b = true; if (j_parse_bool(&c, &b)) r->preserve_thinking = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "reasoning_effort") == 0) {
            char *v = j_parse_string(&c);
            if (v) {
                q4_think_effort_t ef;
                if (strcasecmp(v, "auto") == 0) {
                    r->effort_auto = true;
                    r->has_effort  = false;
                } else if (q4_think_from_str(v, &ef)) {
                    r->effort      = ef;
                    r->has_effort  = true;
                    r->effort_auto = false;
                } else req_set_err(r, "Invalid reasoning_effort (use none|off|low|medium|high|xhigh|auto)");
                free(v);
            } else j_skip_value(&c, 1);
        } else if (strcmp(key, "harmony_reflex_fastpath") == 0) {
            bool b = false;
            if (j_parse_bool(&c, &b)) {
                r->has_reflex_override = true;
                r->reflex_override_val = b;
            } else j_skip_value(&c, 1);
        } else if (strcmp(key, "spec_mode") == 0 || strcmp(key, "spec") == 0) {
            char *v = j_parse_string(&c);
            if (v) { (void)q4_spec_from_str(v, &r->gp.spec_mode); free(v); }
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "sam_skip_df2") == 0) {
            bool b = true;
            if (j_parse_bool(&c, &b)) {
                r->gp.sam_skip_df2          = b;
                r->gp.sam_skip_df2_explicit = true;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "ngram_first") == 0) {
            bool b = false;
            if (j_parse_bool(&c, &b)) {
                r->gp.ngram_first = b;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "loop_mode") == 0) {
            char *v = j_parse_string(&c);
            if (v) {
                q4_loop_mode_t lm = Q4_LOOP_OFF;
                if (q4_loop_mode_from_str(v, &lm)) {
                    r->gp.loop_mode     = lm;
                    r->gp.loop_mode_set = true;
                } else {
                    req_set_err(r, "Invalid loop_mode (use off|auto|t2|t3)");
                }
                free(v);
            } else {
                req_set_err(r, "loop_mode must be a string (off|auto|t2|t3)");
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "temperature") == 0) {
            double d = 1.0; if (j_parse_number(&c, &d)) r->gp.sample.temperature = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "top_p") == 0) {
            double d = 0.95; if (j_parse_number(&c, &d)) r->gp.sample.top_p = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "top_k") == 0) {
            double d = 20.0; if (j_parse_number(&c, &d)) r->gp.sample.top_k = (int32_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "min_p") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.sample.min_p = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "repetition_penalty") == 0) {
            double d = 1.0; if (j_parse_number(&c, &d)) r->gp.sample.repetition_penalty = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "presence_penalty") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.sample.presence_penalty = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "frequency_penalty") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.sample.frequency_penalty = (float)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "thinking_budget") == 0 || strcmp(key, "max_think_tokens") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                if (d < 0.0) d = 0.0;
                if (d > 32768.0) d = 32768.0;
                r->gp.thinking_budget  = (int32_t)d;
                r->has_thinking_budget = true;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "think_eos_ban") == 0) {
            bool b = true;
            if (j_parse_bool(&c, &b)) r->gp.think_eos_ban = b;
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "loop_guard") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                if (d < 0.0) d = 0.0;
                if (d > 64.0) d = 64.0;
                r->gp.loop_guard = (uint32_t)d;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "vision_max_pixels") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                if (d < 65536.0) d = 65536.0;
                if (d > 1048576.0) d = 1048576.0;
                r->vision_max_pixels          = (uint32_t)d;
                r->has_vision_max_pixels      = true;
                r->vision_max_pixels_explicit = true;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "video_max_pixels") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                if (d < 65536.0) d = 65536.0;
                if (d > (double)Q4_VIS_MOBILE_VID_MAX_PIXELS) d = (double)Q4_VIS_MOBILE_VID_MAX_PIXELS;
                r->video_max_pixels     = (uint64_t)d;
                r->has_video_max_pixels = true;
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "vision_max_tokens") == 0) {
            double d = 0.0;
            if (j_parse_number(&c, &d)) {
                if (!r->vision_max_pixels_explicit) {
                    /* 1 merged Qwen4 ViT token = 32x32 = 1024 px (64t=65536, 128t=131072, 256t=262144) */
                    double px = d * 1024.0;
                    if (px < 65536.0) px = 65536.0;
                    if (px > 1048576.0) px = 1048576.0;
                    r->vision_max_pixels     = (uint32_t)px;
                    r->has_vision_max_pixels = true;
                }
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "thinking") == 0 && c.p < c.end && *c.p == '{') {
            /* Anthropic Messages thinking: {"type":"enabled","budget_tokens":N} | {"type":"disabled"} */
            c.p++;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == '}') { c.p++; break; }
                char *tk = j_parse_string(&c);
                if (!tk) break;
                j_ws(&c);
                if (c.p < c.end && *c.p == ':') c.p++;
                j_ws(&c);
                if (strcmp(tk, "type") == 0) {
                    char *tv = j_parse_string(&c);
                    if (tv) {
                        if (strcmp(tv, "enabled") == 0 || strcmp(tv, "adaptive") == 0) {
                            r->has_enable_thinking = true; r->enable_thinking = true;
                        } else if (strcmp(tv, "disabled") == 0) {
                            r->has_enable_thinking = true; r->enable_thinking = false;
                        }
                        free(tv);
                    } else j_skip_value(&c, 2);
                } else if (strcmp(tk, "budget_tokens") == 0) {
                    double d = 0.0;
                    if (j_parse_number(&c, &d)) {
                        if (d < 0.0) d = 0.0;
                        if (d > 32768.0) d = 32768.0;
                        r->gp.thinking_budget  = (int32_t)d;
                        r->has_thinking_budget = true;
                    } else j_skip_value(&c, 2);
                } else {
                    j_skip_value(&c, 2);
                }
                free(tk);
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "reasoning") == 0 && c.p < c.end && *c.p == '{') {
            /* OpenAI Responses reasoning: {"effort":"low"|"medium"|"high"|"none"} */
            c.p++;
            while (c.p < c.end) {
                j_ws(&c);
                if (*c.p == '}') { c.p++; break; }
                char *rk = j_parse_string(&c);
                if (!rk) break;
                j_ws(&c);
                if (c.p < c.end && *c.p == ':') c.p++;
                j_ws(&c);
                if (strcmp(rk, "effort") == 0) {
                    char *rv = j_parse_string(&c);
                    if (rv) {
                        q4_think_effort_t ef;
                        if (strcasecmp(rv, "auto") == 0) {
                            r->effort_auto = true;
                            r->has_effort  = false;
                        } else if (q4_think_from_str(rv, &ef)) {
                            r->effort      = ef;
                            r->has_effort  = true;
                            r->effort_auto = false;
                        } else req_set_err(r, "Invalid reasoning.effort");
                        free(rv);
                    } else j_skip_value(&c, 2);
                } else {
                    j_skip_value(&c, 2);
                }
                free(rk);
                j_ws(&c);
                if (c.p < c.end && *c.p == ',') c.p++;
            }
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0 ||
                   strcmp(key, "max_output_tokens") == 0) {
            double d = 1024.0;
            if (j_parse_number(&c, &d) && d > 0) r->gp.max_tokens = (int32_t)d;
            else j_skip_value(&c, 1);
        } else if (strcmp(key, "draft_n") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d)) r->gp.draft_n = (int32_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "draft_adaptive") == 0) {
            bool b = false; if (j_parse_bool(&c, &b)) r->gp.draft_adaptive = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "draft_tree") == 0) {
            bool b = false; if (j_parse_bool(&c, &b)) r->gp.draft_tree = b; else j_skip_value(&c, 1);
        } else if (strcmp(key, "grammar") == 0) {
            char *v = j_parse_string(&c);
            if (v) {
                q4_grammar_mode_t gm = Q4_GRAMMAR_OFF;
                if (q4_grammar_mode_from_str(v, &gm)) r->gp.grammar_mode = gm;
                else req_set_err(r, "Invalid grammar (use off|json|cua)");
                free(v);
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "response_format") == 0) {
            if (c.p < c.end && *c.p == '{') {
                c.p++;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == '}') { c.p++; break; }
                    char *sk = j_parse_string(&c);
                    if (!sk) break;
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ':') c.p++;
                    j_ws(&c);
                    if (strcmp(sk, "type") == 0) {
                        char *tv = j_parse_string(&c);
                        if (tv) {
                            if (strcmp(tv, "json_object") == 0 || strcmp(tv, "json_schema") == 0) {
                                r->gp.grammar_mode = Q4_GRAMMAR_JSON;
                            } else if (strcmp(tv, "cua_action") == 0) {
                                r->gp.grammar_mode = Q4_GRAMMAR_CUA;
                            } else if (strcmp(tv, "text") == 0) {
                                r->gp.grammar_mode = Q4_GRAMMAR_OFF;
                            }
                            free(tv);
                        } else {
                            j_skip_value(&c, 2);
                        }
                    } else {
                        j_skip_value(&c, 2);
                    }
                    free(sk);
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
            } else {
                j_skip_value(&c, 1);
            }
        } else if (strcmp(key, "seed") == 0) {
            double d = 0.0; if (j_parse_number(&c, &d) && d >= 0) r->gp.sample.seed = (uint64_t)d; else j_skip_value(&c, 1);
        } else if (strcmp(key, "stop") == 0 || strcmp(key, "stop_sequences") == 0) {
            if (c.p < c.end && *c.p == '"') {
                char *s = j_parse_string(&c);
                if (s && s[0] && r->gp.num_stop_strs < 8) {
                    r->stop_owned[r->gp.num_stop_strs] = s;
                    r->gp.stop_strs[r->gp.num_stop_strs++] = s;
                } else free(s);
            } else if (c.p < c.end && *c.p == '[') {
                c.p++;
                while (c.p < c.end) {
                    j_ws(&c);
                    if (*c.p == ']') { c.p++; break; }
                    char *s = j_parse_string(&c);
                    if (s && s[0] && r->gp.num_stop_strs < 8) {
                        r->stop_owned[r->gp.num_stop_strs] = s;
                        r->gp.stop_strs[r->gp.num_stop_strs++] = s;
                    } else free(s);
                    j_ws(&c);
                    if (c.p < c.end && *c.p == ',') c.p++;
                }
            } else j_skip_value(&c, 1);
        } else {
            if (!j_skip_value(&c, 1)) { free(key); return false; }
        }
        free(key);
        j_ws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    /* Exact 15-entry THINKING_MAPPING (fixes F7: HTTP 400 on conflict, (true, unset)->high!) */
    if (r->effort_auto) {
        if (r->has_enable_thinking && !r->enable_thinking) {
            req_set_err(r, "Conflicting enable_thinking and reasoning_effort parameters");
        } else {
            r->gp.think_effort = hcfg->default_think;
        }
    } else {
        q4_think_effort_t eff_think = hcfg->default_think;
        if (q4_resolve_thinking_controls(r->has_enable_thinking, r->enable_thinking,
                                         r->has_effort, r->effort,
                                         hcfg->default_think, &eff_think) != 0) {
            req_set_err(r, "Conflicting enable_thinking and reasoning_effort parameters");
        } else {
            r->gp.think_effort = eff_think;
        }
    }

    /* BS-A2 (#616): Default 100% lossless SAM suffix DFlash2-skip ON when DFlash2 is active
     * (0 ms draft on repetitive code/JSON/tool loops, matching cli_main.c --sam-skip-df2). */
    if (!r->gp.sam_skip_df2_explicit &&
        (r->gp.spec_mode == Q4_SPEC_DFLASH2 || r->gp.spec_mode == Q4_SPEC_AUTO)) {
        r->gp.sam_skip_df2          = true;
        r->gp.sam_skip_df2_explicit = true;
    }
    if (sys_prepend && sys_prepend[0]) {
        owned_msg_t *nm = (owned_msg_t *)realloc(r->msgs, (r->n_msgs + 1u) * sizeof(owned_msg_t));
        if (nm) {
            memmove(nm + 1u, nm, r->n_msgs * sizeof(owned_msg_t));
            memset(&nm[0], 0, sizeof(owned_msg_t));
            nm[0].role    = strdup("system");
            nm[0].content = sys_prepend;
            sys_prepend   = NULL;
            r->msgs       = nm;
            r->n_msgs++;
        }
    }
    free(sys_prepend);
    if (r->effort_auto && !r->img_error && r->n_msgs > 0u) {
        /* Resolve "reasoning_effort":"auto" statelessly via #190 fail-upward EN+AR router
         * so both q4_http_parse_chat_controls() and live requests see native off|low|high|xhigh. */
        const owned_msg_t *last_u = NULL;
        uint32_t prior_user_turns = 0u;
        bool has_tool_turn = false;
        size_t prior_bytes = 0u;
        for (size_t i = 0u; i < r->n_msgs; i++) {
            const char *rl = r->msgs[i].role ? r->msgs[i].role : "";
            if (strcmp(rl, "user") == 0) {
                if (last_u) prior_user_turns++;
                last_u = &r->msgs[i];
            } else if (strcmp(rl, "tool") == 0) {
                has_tool_turn = true;
            }
            if (r->msgs[i].content) prior_bytes += strlen(r->msgs[i].content);
        }
        sbuf_t ut = {0};
        const char *up = NULL;
        size_t uplen = 0u;
        if (last_u) {
            if (last_u->content && last_u->content[0]) {
                up    = last_u->content;
                uplen = strlen(up);
            } else if (last_u->n_parts > 0u) {
                for (size_t j = 0u; j < last_u->n_parts; j++) {
                    if (last_u->parts[j].kind == Q4_PART_TEXT && last_u->parts[j].text_or_uri) {
                        if (ut.len > 0u) sbuf_append(&ut, "\n", 1u);
                        sbuf_puts(&ut, last_u->parts[j].text_or_uri);
                    }
                }
                up    = ut.data;
                uplen = ut.len;
            }
        }
        q4_v8_effort_req_t ereq;
        memset(&ereq, 0, sizeof(ereq));
        ereq.user_prompt              = up;
        ereq.user_prompt_len          = uplen;
        ereq.n_tools                  = (uint32_t)r->n_tools;
        ereq.n_images                 = (uint32_t)r->n_images;
        ereq.n_videos                 = (uint32_t)r->n_videos;
        ereq.context_tokens           = (uint32_t)(prior_bytes / 4u);
        ereq.turn_index               = prior_user_turns;
        ereq.is_agent_loop_step       = has_tool_turn;
        ereq.require_thinking_enabled = (r->has_enable_thinking && r->enable_thinking);
        ereq.auto_requested           = true;
        q4_v8_effort_decision_t edec;
        if (q4_v8_route_effort_stateless(NULL, &ereq, &edec) == 0) {
            r->gp.think_effort = (q4_think_effort_t)edec.tier;
        }
        sbuf_free(&ut);
    }
    if (r->top_logprobs > 0u && !r->want_logprobs) {
        req_set_err(r, "top_logprobs requires logprobs=true");
    }
    return r->n_msgs > 0;
}

static bool parse_chat_req(const char *body, size_t len,
                           const q4_http_config_t *hcfg,
                           chat_req_t *r) {
    return parse_chat_req_ex(body, len, hcfg, PROTO_OPENAI_CHAT, r);
}

/* ---- Socket send helpers ---- */
static bool send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        sent += (size_t)r;
    }
    return true;
}

/* #1469: Non-blocking sub-millisecond socket peer-disconnect detector (POLLRDHUP / MSG_PEEK). */
bool q4_http_socket_peer_disconnected(int fd) {
    if (fd < 0) return true;
    struct pollfd pfd;
    pfd.fd      = fd;
    pfd.events  = POLLIN | POLLERR | POLLHUP
#ifdef POLLRDHUP
                | POLLRDHUP
#endif
                ;
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 0);
    if (pr > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL
#ifdef POLLRDHUP
                           | POLLRDHUP
#endif
                           )) {
            return true;
        }
        if (pfd.revents & POLLIN) {
            char peek = 0;
            ssize_t r = recv(fd, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
            if (r == 0) return true;
            if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
        }
    }
    return false;
}

/* #84/#90/#97/#103: Thread-local validated allowlisted Origin for the active request.
 * NULL when no Origin header was present -> ZERO Access-Control-Allow-Origin header emitted
 * (never emits wildcard '*'). */
static _Thread_local const char *g_tls_cors_origin = NULL;

static int http_format_cors_hdrs(char *out, size_t cap, bool include_methods) {
    if (!g_tls_cors_origin || !g_tls_cors_origin[0]) {
        if (cap > 0u) out[0] = '\0';
        return 0;
    }
    if (include_methods) {
        return snprintf(out, cap,
                        "Access-Control-Allow-Origin: %s\r\n"
                        "Vary: Origin\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, X-Harmony-Agent-Id, X-Harmony-Priority, X-Harmony-V8-Reflex, X-Harmony-Auto-Effort, X-Harmony-Use-Notes, X-Harmony-Noise-Gate\r\n"
                        "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n",
                        g_tls_cors_origin);
    }
    return snprintf(out, cap,
                    "Access-Control-Allow-Origin: %s\r\n"
                    "Vary: Origin\r\n",
                    g_tls_cors_origin);
}

static void send_http_resp(int fd, int status, const char *status_txt,
                           const char *ctype, const void *body, size_t blen) {
    char cors[512];
    cors[0] = '\0';
    (void)http_format_cors_hdrs(cors, sizeof(cors), status == 204);
    char hdr[1024];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 %d %s\r\n"
                      "Content-Type: %s\r\n"
                      "Content-Length: %zu\r\n"
                      "%s"
                      "Cache-Control: no-cache\r\n"
                      "Connection: close\r\n\r\n",
                      status, status_txt, ctype, blen, cors);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) (void)send_all(fd, hdr, (size_t)hn);
    if (body && blen > 0) (void)send_all(fd, body, blen);
}

static void format_timings_json(sbuf_t *b, const q4_turn_timings_t *t,
                                const char *backend, bool busy, uint32_t power_mode) {
    char tmp[2048];
    snprintf(tmp, sizeof(tmp),
             "{\"read_tok_s\":%.2f,\"prompt_tokens\":%u,\"prompt_s\":%.4f,"
             "\"write_tok_s\":%.2f,\"zero_miss_tok_s\":%.2f,\"miss_stall_s\":%.4f,"
             "\"gen_tokens\":%u,\"gen_s\":%.4f,"
             "\"spec_mode\":\"%s\",\"spec_steps\":%llu,\"spec_proposed\":%llu,"
             "\"spec_accepted\":%llu,\"spec_accept_pct\":%.1f,\"spec_al\":%.3f,"
             "\"adaptive_k4_cycles\":%llu,\"adaptive_k6_cycles\":%llu,"
             "\"adaptive_k8_cycles\":%llu,\"ema_p_hat\":%.4f,"
             "\"tree_cycles\":%llu,\"tree_fork_hits\":%llu,\"tree_mean_forks\":%.3f,"
             "\"cache_hit_pct\":%.2f,\"t1_hit_pct\":%.2f,\"t2_hit_pct\":%.2f,"
             "\"cache_hits\":%llu,\"t1_hits\":%llu,\"t2_hits\":%llu,\"cache_misses\":%llu,"
             "\"cache_slots_used\":%u,\"cache_slots_total\":%u,"
             "\"t2_slots_used\":%u,\"t2_slots_total\":%u,"
             "\"engram_ram_mb\":%.2f,\"engram_o_direct\":%s,\"engram_ufs_mb\":%.2f,"
             "\"expert_ufs_mb\":%.2f,\"vm_rss_mb\":%.1f,\"dma_buf_mb\":%.1f,"
             "\"dma_buf_t1_mb\":%.1f,\"dma_buf_t2_mb\":%.1f,\"mem_avail_mb\":%.1f,"
             "\"rpcmem_mb\":%.1f,\"vtcm_mb\":%.1f,\"thermal_c\":%.1f,"
             "\"quant_profile\":\"%s\",\"kv_fmt\":\"%s\","
             "\"moe_top_k\":%u,\"moe_norm_cal\":\"%s\","
             "\"loop_mode\":\"%s\",\"loop_mean_t\":%.3f,\"loop_p1_pct\":%.1f,"
             "\"think_loop_broken\":%s,\"visual_cache_hits\":%llu,\"visual_cache_misses\":%llu,"
             "\"power_mode\":\"%s\",\"busy\":%s,\"backend\":\"%s\"}",
             t->read_tok_s, t->prompt_tokens, t->prompt_s,
             t->write_tok_s, t->zero_miss_tok_s, t->miss_stall_s,
             t->gen_tokens, t->gen_s,
             t->spec_mode[0] ? t->spec_mode : "mtp",
             (unsigned long long)t->spec_steps,
             (unsigned long long)t->spec_proposed,
             (unsigned long long)t->spec_accepted,
             t->spec_accept_pct, t->spec_al,
             (unsigned long long)t->adaptive_k4_cycles,
             (unsigned long long)t->adaptive_k6_cycles,
             (unsigned long long)t->adaptive_k8_cycles,
             t->ema_p_hat,
             (unsigned long long)t->tree_cycles,
             (unsigned long long)t->tree_fork_hits,
             t->tree_mean_forks,
             t->cache_hit_pct, t->t1_hit_pct, t->t2_hit_pct,
             (unsigned long long)t->cache_hits,
             (unsigned long long)t->t1_hits,
             (unsigned long long)t->t2_hits,
             (unsigned long long)t->cache_misses,
             t->cache_slots_used, t->cache_slots_total,
             t->t2_slots_used, t->t2_slots_total,
             t->engram_ram_mb, t->engram_o_direct ? "true" : "false", t->engram_ufs_mb,
             t->expert_ufs_mb, t->vm_rss_mb, t->dma_buf_mb,
             t->dma_buf_t1_mb, t->dma_buf_t2_mb, t->mem_avail_mb,
             t->rpcmem_mb, t->vtcm_mb, t->thermal_c,
             t->quant_profile[0] ? t->quant_profile : "Harmony-Quant",
             t->kv_fmt[0] ? t->kv_fmt : "int8",
             (unsigned)(t->moe_top_k ? t->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS),
             (t->moe_norm_cal == Q4_MOE_CAL_TOKEN_ALPHA) ? "token-alpha" : "off",
             t->loop_mode[0] ? t->loop_mode : "off",
             (t->loop_mean_t > 0.0) ? t->loop_mean_t : 1.0,
             t->loop_p1_pct,
             t->think_loop_broken ? "true" : "false",
             (unsigned long long)t->visual_cache_hits,
             (unsigned long long)t->visual_cache_misses,
             power_mode ? "turbo" : "idle",
             busy ? "true" : "false",
             backend ? backend : "cpu-ref");
    sbuf_puts(b, tmp);
}

/* ---- Server state ---- */
struct q4_http_server {
    q4_engine_t       *eng;
    q4_adpf_hint_t    *adpf;       /* BS-A1: optional Android 16 ADPF CPU+GPU session (non-owning) */
    q4_agent_pool_t      *agent_pool; /* #1431: multi-slot Q4State pool & P0-preempting scheduler */
    q4_visual_cache_t    *vis_cache;  /* #1469: bounded content-hashed LRU Q4V1 embedding cache */
    q4_v8_orchestrator_t *v8_orch;    /* Harmony V8 live fast-path & effort/radix orchestrator */
    q4_v8_endpoints_t    *v8_ep;      /* Harmony V8 live Tajweed, Notes & Salient Noise Gate */
    q4_http_config_t cfg;
    char             host_copy[128];
    char             model_copy[128];
    char             api_key_copy[256];
    int              listen_fd;
    int              wake_pipe[2]; /* zero-poll idle select() wakeup on stop/activity */
    uint16_t         bound_port;
    _Atomic bool     stop;
    _Atomic bool     suspended;    /* #1047 Phase A: true while engine is torn down & port kept live */
    _Atomic bool     engine_fault; /* #85: latched true after 0-token Q4_FINISH_ERROR on non-empty prompt */
    _Atomic bool     lease_active; /* #1090 Pattern #5: suppress idle_power_ms while scheduler owns lease */
    _Atomic uint64_t owner_epoch;  /* #1090 Pattern #1: monotonic engine owner epoch (retained while suspended) */
    _Atomic uint64_t release_proof_epoch;
    _Atomic uint32_t release_proof_bits; /* bit0=vtcm, bit1=hmx, bit2=vulkan, bit3=dmabuf */
    pthread_mutex_t  gen_mu;       /* serializes generation while /api/stats stays instant */
    pthread_rwlock_t eng_rwlock;   /* #1047: guards srv->eng swap (strict order: gen_mu -> eng_rwlock) */
    pthread_mutex_t  conn_mu;      /* leaf lock tracking live detached conn_thread count */
    pthread_cond_t   conn_cv;      /* signaled when active_conns drops to 0 for safe destroy */
    uint32_t         active_conns;
    _Atomic uint64_t req_seq;
    _Atomic uint32_t active_requests;
    _Atomic uint64_t total_requests;
    _Atomic uint64_t last_activity_ns; /* CLOCK_MONOTONIC ns of last chat/prewarm activity */
    /* Wave-15B (v1.0.0): RAM-only POST /api/prewarm cancel & telemetry state */
    _Atomic uint64_t prewarm_cancel_seq;
    _Atomic bool     prewarm_active;
    _Atomic uint64_t pw_requests;
    _Atomic uint64_t pw_completed;
    _Atomic uint64_t pw_skipped_busy;
    _Atomic uint64_t pw_skipped_thermal;
    _Atomic uint64_t pw_skipped_mem;
    _Atomic uint64_t pw_cancelled;
    _Atomic uint64_t pw_warmed_tokens;
};

static void http_wake_select(q4_http_server_t *srv) {
    if (!srv || srv->wake_pipe[1] < 0) return;
    uint8_t b = 1u;
    ssize_t wr = write(srv->wake_pipe[1], &b, 1u);
    (void)wr;
}

static void http_touch_activity(q4_http_server_t *srv) {
    if (!srv) return;
    atomic_store_explicit(&srv->last_activity_ns, q4_now_ns(), memory_order_release);
}

uint32_t q4_http_prewarm_target_len(uint32_t n_tokens, bool is_typing) {
    if (!is_typing) return n_tokens;
    /* Drop trailing 2 tokens during typing so partial BPE word boundary never mismatches! */
    return (n_tokens > 2u) ? (n_tokens - 2u) : 0u;
}

void q4_http_cancel_prewarm(q4_http_server_t *srv) {
    if (!srv) return;
    atomic_fetch_add_explicit(&srv->prewarm_cancel_seq, 1ULL, memory_order_acq_rel);
    if (atomic_load_explicit(&srv->prewarm_active, memory_order_acquire)) {
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        if (srv->eng) {
            q4_engine_request_abort(srv->eng);
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);
    }
}

static void http_agent_abort_cb(void *user) {
    q4_http_server_t *srv = (q4_http_server_t *)user;
    if (!srv) return;
    pthread_rwlock_rdlock(&srv->eng_rwlock);
    if (srv->eng && !atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
        q4_engine_request_abort(srv->eng);
    }
    pthread_rwlock_unlock(&srv->eng_rwlock);
}

static void send_http_503_suspended(const q4_http_server_t *srv, int fd) {
    static const char k_body[] =
        "{\"error\":{\"message\":\"engine_suspended\",\"code\":\"engine_suspended\",\"dispatched\":false}}";
    const uint64_t epoch = srv
        ? atomic_load_explicit(&((q4_http_server_t *)srv)->owner_epoch, memory_order_acquire)
        : 0ULL;
    char cors[512];
    cors[0] = '\0';
    (void)http_format_cors_hdrs(cors, sizeof(cors), false);
    char hdr[1024];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 503 Service Unavailable\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: %zu\r\n"
                      "X-Harmony-Dispatch: not-dispatched\r\n"
                      "X-Harmony-Engine-Epoch: %llu\r\n"
                      "%s"
                      "Cache-Control: no-cache\r\n"
                      "Connection: close\r\n\r\n",
                      sizeof(k_body) - 1u,
                      (unsigned long long)epoch,
                      cors);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) (void)send_all(fd, hdr, (size_t)hn);
    (void)send_all(fd, k_body, sizeof(k_body) - 1u);
}

void q4_http_get_prewarm_stats(const q4_http_server_t *srv, q4_http_prewarm_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!srv) return;
    out->requests           = atomic_load_explicit(&srv->pw_requests, memory_order_relaxed);
    out->completed          = atomic_load_explicit(&srv->pw_completed, memory_order_relaxed);
    out->skipped_busy       = atomic_load_explicit(&srv->pw_skipped_busy, memory_order_relaxed);
    out->skipped_thermal    = atomic_load_explicit(&srv->pw_skipped_thermal, memory_order_relaxed);
    out->skipped_mem        = atomic_load_explicit(&srv->pw_skipped_mem, memory_order_relaxed);
    out->cancelled          = atomic_load_explicit(&srv->pw_cancelled, memory_order_relaxed);
    out->warmed_tokens      = atomic_load_explicit(&srv->pw_warmed_tokens, memory_order_relaxed);
    out->disk_bytes_written = 0ULL; /* Strict L1 RAM-only contract: 0 B flash wear! */
}

typedef struct sse_cb_ctx {
    int                   fd;
    http_api_proto_t      proto;
    q4_engine_t          *eng;
    const char           *model;
    const char           *backend;
    const q4_tokenizer_t *tok;
    char                  id[48];
    uint64_t              req_seq;
    long                  created;
    uint32_t              emitted;
    bool                  ok;
    bool                  peer_disconnected;
    bool                  stream;
    bool                  want_logprobs;
    uint8_t               top_logprobs;
    bool                  has_cur_lp;
    q4_tok_logprob_t      cur_lp;
    char                  cur_lp_delta[256];
    size_t                cur_lp_delta_len;
    q4_tool_detector_t   *tool_det;
    q4_adpf_hint_t       *adpf;
    q4_agent_pool_t      *agent_pool;
    uint32_t              agent_slot_id;
    bool                  yielded_for_p0;
    const q4_turn_timings_t *cur_tm;
    int                   anth_open_block_idx;
    int                   anth_open_block_kind;
    uint32_t              anth_next_block_idx;
    bool                  resp_reason_open;
    uint32_t              resp_reason_out_idx;
    bool                  resp_text_open;
    uint32_t              resp_text_out_idx;
    bool                  resp_fc_open;
    uint32_t              resp_fc_out_idx;
    uint32_t              resp_fc_call_idx;
    char                  resp_fc_name[128];
    uint32_t              resp_next_out_idx;
    sbuf_t                resp_cur_fc_args;
    sbuf_t                acc_reason;
    sbuf_t                acc_content;
    sbuf_t                acc_logprobs;
    uint32_t              n_acc_logprobs;
} sse_cb_ctx_t;

static void append_one_logprob_json(sbuf_t *b, const q4_tokenizer_t *tok,
                                    int32_t tid, float logprob,
                                    const char *fb_delta, size_t fb_len,
                                    bool with_top, const q4_tok_logprob_t *full_lp,
                                    uint8_t top_n) {
    const uint8_t *pptr = NULL;
    size_t plen = tok ? q4_tok_piece(tok, tid, &pptr) : 0u;
    if ((!pptr || plen == 0u) && fb_delta && fb_len > 0u) {
        pptr = (const uint8_t *)fb_delta;
        plen = fb_len;
    }
    sbuf_puts(b, "{\"token\":");
    sbuf_json_utf8_str(b, (pptr && plen > 0u) ? pptr : (const uint8_t *)"", (pptr && plen > 0u) ? plen : 0u);
    char lbuf[48];
    float clp = (logprob == logprob && logprob > -1e9f && logprob <= 0.0f) ? logprob : -100.0f;
    snprintf(lbuf, sizeof(lbuf), ",\"logprob\":%.6f,\"bytes\":", (double)clp);
    sbuf_puts(b, lbuf);
    if (pptr && plen > 0u) {
        sbuf_puts(b, "[");
        for (size_t i = 0u; i < plen; i++) {
            char nb[12];
            snprintf(nb, sizeof(nb), "%s%u", i ? "," : "", (unsigned)pptr[i]);
            sbuf_puts(b, nb);
        }
        sbuf_puts(b, "]");
    } else {
        sbuf_puts(b, "null");
    }
    if (with_top) {
        sbuf_puts(b, ",\"top_logprobs\":[");
        uint8_t nt = (full_lp && top_n > 0u)
                   ? ((full_lp->n_top < top_n) ? full_lp->n_top : top_n)
                   : 0u;
        for (uint8_t j = 0u; j < nt; j++) {
            if (j > 0u) sbuf_puts(b, ",");
            append_one_logprob_json(b, tok, full_lp->top[j].token_id,
                                    full_lp->top[j].logprob, NULL, 0u,
                                    false, NULL, 0u);
        }
        sbuf_puts(b, "]");
    }
    sbuf_puts(b, "}");
}

static void chat_logprob_cb(void *user, const q4_tok_logprob_t *lp,
                            int kind, const char *delta, size_t len) {
    sse_cb_ctx_t *sc = (sse_cb_ctx_t *)user;
    if (!sc || !sc->want_logprobs || !lp) return;
    sc->cur_lp     = *lp;
    sc->has_cur_lp = true;
    size_t copy_len = (delta && len > 0u)
                    ? ((len < sizeof(sc->cur_lp_delta) - 1u) ? len : (sizeof(sc->cur_lp_delta) - 1u))
                    : 0u;
    if (copy_len > 0u) memcpy(sc->cur_lp_delta, delta, copy_len);
    sc->cur_lp_delta[copy_len] = '\0';
    sc->cur_lp_delta_len       = copy_len;

    if (!sc->stream && (kind == 1 || kind == 2)) {
        if (sc->n_acc_logprobs > 0u) sbuf_puts(&sc->acc_logprobs, ",");
        append_one_logprob_json(&sc->acc_logprobs, sc->tok, lp->token_id, lp->logprob,
                                sc->cur_lp_delta, sc->cur_lp_delta_len,
                                true, lp, sc->top_logprobs);
        sc->n_acc_logprobs++;
    }
}

static void send_http_err_json(int fd, int status, const char *status_txt,
                               const char *err_type, const char *msg) {
    sbuf_t eb = {0};
    sbuf_puts(&eb, "{\"error\":{\"message\":");
    sbuf_json_str(&eb, msg ? msg : "Request error", msg ? strlen(msg) : 13);
    sbuf_puts(&eb, ",\"type\":");
    sbuf_json_str(&eb, err_type ? err_type : "invalid_request_error",
                  err_type ? strlen(err_type) : 21);
    sbuf_puts(&eb, "}}");
    send_http_resp(fd, status, status_txt, "application/json", eb.data, eb.len);
    sbuf_free(&eb);
}

static void sse_send_delta_json(sse_cb_ctx_t *sc, const char *delta_body, size_t delta_len) {
    if (!sc->ok || !sc->stream) return;
    sbuf_t b = {0};
    char head[256];
    snprintf(head, sizeof(head),
             "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
             "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{",
             sc->id, sc->created, sc->model);
    sbuf_puts(&b, head);
    sbuf_append(&b, delta_body, delta_len);
    if (sc->want_logprobs && sc->has_cur_lp) {
        sbuf_puts(&b, "},\"logprobs\":{\"content\":[");
        append_one_logprob_json(&b, sc->tok, sc->cur_lp.token_id, sc->cur_lp.logprob,
                                sc->cur_lp_delta, sc->cur_lp_delta_len,
                                true, &sc->cur_lp, sc->top_logprobs);
        sbuf_puts(&b, "]},\"finish_reason\":null}]");
        sc->has_cur_lp = false;
    } else {
        sbuf_puts(&b, "},\"finish_reason\":null}]");
    }
    sc->emitted++;
    if (sc->cur_tm && (sc->emitted == 1 || (sc->emitted & 3u) == 0)) {
        sbuf_puts(&b, ",\"timings\":");
        format_timings_json(&b, sc->cur_tm, sc->backend, true, 1u);
    }
    sbuf_puts(&b, "}\n\n");
    sc->ok = send_all(sc->fd, b.data, b.len);
    sbuf_free(&b);
}

static void sse_send_event_json(sse_cb_ctx_t *sc, const char *event_name,
                                const char *json_data, size_t json_len) {
    if (!sc->ok || !sc->stream) return;
    sbuf_t b = {0};
    sbuf_puts(&b, "event: ");
    sbuf_puts(&b, event_name);
    sbuf_puts(&b, "\ndata: ");
    sbuf_append(&b, json_data, json_len);
    sbuf_puts(&b, "\n\n");
    sc->ok = send_all(sc->fd, b.data, b.len);
    sbuf_free(&b);
}

static void anth_close_open_block(sse_cb_ctx_t *sc) {
    if (!sc || !sc->stream || sc->proto != PROTO_ANTHROPIC_MESSAGES) return;
    if (sc->anth_open_block_idx < 0) return;
    char jb[128];
    int n = snprintf(jb, sizeof(jb), "{\"type\":\"content_block_stop\",\"index\":%d}",
                     sc->anth_open_block_idx);
    if (n > 0) sse_send_event_json(sc, "content_block_stop", jb, (size_t)n);
    sc->anth_open_block_idx  = -1;
    sc->anth_open_block_kind = 0;
}

static void anth_ensure_block(sse_cb_ctx_t *sc, int kind) {
    if (!sc || !sc->stream || sc->proto != PROTO_ANTHROPIC_MESSAGES) return;
    if (sc->anth_open_block_idx >= 0 && sc->anth_open_block_kind == kind) return;
    anth_close_open_block(sc);
    if (!sc->ok) return;
    uint32_t idx = sc->anth_next_block_idx++;
    char jb[192];
    int n = 0;
    if (kind == 1) {
        n = snprintf(jb, sizeof(jb),
                     "{\"type\":\"content_block_start\",\"index\":%u,"
                     "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}", idx);
    } else {
        n = snprintf(jb, sizeof(jb),
                     "{\"type\":\"content_block_start\",\"index\":%u,"
                     "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}", idx);
    }
    if (n > 0) sse_send_event_json(sc, "content_block_start", jb, (size_t)n);
    sc->anth_open_block_idx  = (int)idx;
    sc->anth_open_block_kind = kind;
}

static void anth_emit_delta(sse_cb_ctx_t *sc, int kind, const char *delta, size_t len) {
    if (!sc || !sc->ok || !sc->stream || !delta || len == 0u) return;
    anth_ensure_block(sc, kind);
    if (!sc->ok || sc->anth_open_block_idx < 0) return;
    sbuf_t j = {0};
    char pfx[160];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"%s\",\"%s\":",
             sc->anth_open_block_idx,
             (kind == 1) ? "thinking_delta" : "text_delta",
             (kind == 1) ? "thinking" : "text");
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, delta, len);
    sbuf_puts(&j, "}}");
    sse_send_event_json(sc, "content_block_delta", j.data, j.len);
    sbuf_free(&j);
}

static void resp_close_reason_item(sse_cb_ctx_t *sc) {
    if (!sc || !sc->stream || sc->proto != PROTO_OPENAI_RESPONSES || !sc->resp_reason_open) return;
    uint32_t idx = sc->resp_reason_out_idx;
    sbuf_t j = {0};
    char pfx[192];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.reasoning_text.done\",\"item_id\":\"rs_q4_%llu_%u\","
             "\"output_index\":%u,\"content_index\":0,\"text\":",
             (unsigned long long)sc->req_seq, idx, idx);
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, sc->acc_reason.data ? sc->acc_reason.data : "", sc->acc_reason.len);
    sbuf_puts(&j, "}");
    sse_send_event_json(sc, "response.reasoning_text.done", j.data, j.len);
    sbuf_free(&j);

    sbuf_t d = {0};
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.output_item.done\",\"output_index\":%u,"
             "\"item\":{\"id\":\"rs_q4_%llu_%u\",\"type\":\"reasoning\",\"status\":\"completed\","
             "\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":",
             idx, (unsigned long long)sc->req_seq, idx);
    sbuf_puts(&d, pfx);
    sbuf_json_str(&d, sc->acc_reason.data ? sc->acc_reason.data : "", sc->acc_reason.len);
    sbuf_puts(&d, "}]}}");
    sse_send_event_json(sc, "response.output_item.done", d.data, d.len);
    sbuf_free(&d);
    sc->resp_reason_open = false;
}

static void resp_close_text_item(sse_cb_ctx_t *sc) {
    if (!sc || !sc->stream || sc->proto != PROTO_OPENAI_RESPONSES || !sc->resp_text_open) return;
    uint32_t idx = sc->resp_text_out_idx;
    sbuf_t j = {0};
    char pfx[192];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.output_text.done\",\"item_id\":\"msg_q4_%llu_%u\","
             "\"output_index\":%u,\"content_index\":0,\"text\":",
             (unsigned long long)sc->req_seq, idx, idx);
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, sc->acc_content.data ? sc->acc_content.data : "", sc->acc_content.len);
    sbuf_puts(&j, "}");
    sse_send_event_json(sc, "response.output_text.done", j.data, j.len);
    sbuf_free(&j);

    sbuf_t d = {0};
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.output_item.done\",\"output_index\":%u,"
             "\"item\":{\"id\":\"msg_q4_%llu_%u\",\"type\":\"message\",\"status\":\"completed\","
             "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":",
             idx, (unsigned long long)sc->req_seq, idx);
    sbuf_puts(&d, pfx);
    sbuf_json_str(&d, sc->acc_content.data ? sc->acc_content.data : "", sc->acc_content.len);
    sbuf_puts(&d, ",\"annotations\":[]}]}}");
    sse_send_event_json(sc, "response.output_item.done", d.data, d.len);
    sbuf_free(&d);
    sc->resp_text_open = false;
}

static void resp_close_fc_item(sse_cb_ctx_t *sc) {
    if (!sc || !sc->stream || sc->proto != PROTO_OPENAI_RESPONSES || !sc->resp_fc_open) return;
    uint32_t idx  = sc->resp_fc_out_idx;
    uint32_t cidx = sc->resp_fc_call_idx;
    const char *args_s = (sc->resp_cur_fc_args.data && sc->resp_cur_fc_args.len > 0u)
                       ? sc->resp_cur_fc_args.data : "{}";
    size_t args_l = (sc->resp_cur_fc_args.data && sc->resp_cur_fc_args.len > 0u)
                  ? sc->resp_cur_fc_args.len : 2u;
    sbuf_t j = {0};
    char pfx[192];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_q4_%llu_%u\","
             "\"output_index\":%u,\"arguments\":",
             (unsigned long long)sc->req_seq, cidx, idx);
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, args_s, args_l);
    sbuf_puts(&j, "}");
    sse_send_event_json(sc, "response.function_call_arguments.done", j.data, j.len);
    sbuf_free(&j);

    sbuf_t d = {0};
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.output_item.done\",\"output_index\":%u,"
             "\"item\":{\"id\":\"fc_q4_%llu_%u\",\"type\":\"function_call\","
             "\"status\":\"completed\",\"call_id\":\"call_q4_%llu_%u\",\"name\":",
             idx, (unsigned long long)sc->req_seq, cidx,
             (unsigned long long)sc->req_seq, cidx);
    sbuf_puts(&d, pfx);
    sbuf_json_str(&d, sc->resp_fc_name, strlen(sc->resp_fc_name));
    sbuf_puts(&d, ",\"arguments\":");
    sbuf_json_str(&d, args_s, args_l);
    sbuf_puts(&d, "}}");
    sse_send_event_json(sc, "response.output_item.done", d.data, d.len);
    sbuf_free(&d);
    sc->resp_fc_open = false;
    sc->resp_cur_fc_args.len = 0u;
    if (sc->resp_cur_fc_args.data) sc->resp_cur_fc_args.data[0] = '\0';
}

static void resp_close_open_items(sse_cb_ctx_t *sc) {
    resp_close_reason_item(sc);
    resp_close_text_item(sc);
    resp_close_fc_item(sc);
}

static void resp_emit_reason_delta(sse_cb_ctx_t *sc, const char *delta, size_t len) {
    if (!sc || !sc->ok || !sc->stream || !delta || len == 0u) return;
    if (!sc->resp_reason_open) {
        resp_close_text_item(sc);
        resp_close_fc_item(sc);
        if (!sc->ok) return;
        uint32_t idx = sc->resp_next_out_idx++;
        sc->resp_reason_out_idx = idx;
        sc->resp_reason_open    = true;
        char jb[256];
        int n = snprintf(jb, sizeof(jb),
                         "{\"type\":\"response.output_item.added\",\"output_index\":%u,"
                         "\"item\":{\"id\":\"rs_q4_%llu_%u\",\"type\":\"reasoning\","
                         "\"status\":\"in_progress\",\"summary\":[],"
                         "\"content\":[{\"type\":\"reasoning_text\",\"text\":\"\"}]}}",
                         idx, (unsigned long long)sc->req_seq, idx);
        if (n > 0) sse_send_event_json(sc, "response.output_item.added", jb, (size_t)n);
    }
    if (!sc->ok) return;
    sbuf_append(&sc->acc_reason, delta, len);
    sbuf_t j = {0};
    char pfx[192];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.reasoning_text.delta\",\"item_id\":\"rs_q4_%llu_%u\","
             "\"output_index\":%u,\"content_index\":0,\"delta\":",
             (unsigned long long)sc->req_seq, sc->resp_reason_out_idx, sc->resp_reason_out_idx);
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, delta, len);
    sbuf_puts(&j, "}");
    sse_send_event_json(sc, "response.reasoning_text.delta", j.data, j.len);
    sbuf_free(&j);
}

static void resp_emit_text_delta(sse_cb_ctx_t *sc, const char *delta, size_t len) {
    if (!sc || !sc->ok || !sc->stream || !delta || len == 0u) return;
    if (!sc->resp_text_open) {
        resp_close_reason_item(sc);
        resp_close_fc_item(sc);
        if (!sc->ok) return;
        uint32_t idx = sc->resp_next_out_idx++;
        sc->resp_text_out_idx = idx;
        sc->resp_text_open    = true;
        char jb[256];
        int n = snprintf(jb, sizeof(jb),
                         "{\"type\":\"response.output_item.added\",\"output_index\":%u,"
                         "\"item\":{\"id\":\"msg_q4_%llu_%u\",\"type\":\"message\","
                         "\"status\":\"in_progress\",\"role\":\"assistant\","
                         "\"content\":[{\"type\":\"output_text\",\"text\":\"\"}]}}",
                         idx, (unsigned long long)sc->req_seq, idx);
        if (n > 0) sse_send_event_json(sc, "response.output_item.added", jb, (size_t)n);
    }
    if (!sc->ok) return;
    sbuf_append(&sc->acc_content, delta, len);
    sbuf_t j = {0};
    char pfx[192];
    snprintf(pfx, sizeof(pfx),
             "{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_q4_%llu_%u\","
             "\"output_index\":%u,\"content_index\":0,\"delta\":",
             (unsigned long long)sc->req_seq, sc->resp_text_out_idx, sc->resp_text_out_idx);
    sbuf_puts(&j, pfx);
    sbuf_json_str(&j, delta, len);
    sbuf_puts(&j, "}");
    sse_send_event_json(sc, "response.output_text.delta", j.data, j.len);
    sbuf_free(&j);
}

static void append_responses_object_json(sbuf_t *out, const sse_cb_ctx_t *sc,
                                         const char *model_name, q4_finish_reason_t fr,
                                         const q4_tool_detector_t *det, size_t n_tcalls,
                                         int32_t n_prompt, uint32_t n_gen,
                                         const q4_turn_timings_t *tm, uint32_t end_pmode) {
    const char *status_s = (fr == Q4_FINISH_LENGTH) ? "incomplete" : "completed";
    char head[320];
    snprintf(head, sizeof(head),
             "{\"id\":\"%s\",\"object\":\"response\",\"created_at\":%ld,"
             "\"status\":\"%s\",\"model\":\"%s\",\"output\":[",
             sc->id, sc->created, status_s, model_name);
    sbuf_puts(out, head);
    uint32_t out_n = 0u;
    if (sc->acc_reason.len > 0u) {
        char rpfx[224];
        snprintf(rpfx, sizeof(rpfx),
                 "{\"id\":\"rs_q4_%llu_%u\",\"type\":\"reasoning\",\"status\":\"completed\","
                 "\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":",
                 (unsigned long long)sc->req_seq, out_n);
        sbuf_puts(out, rpfx);
        sbuf_json_str(out, sc->acc_reason.data, sc->acc_reason.len);
        sbuf_puts(out, "}]}");
        out_n++;
    }
    if (sc->acc_content.len > 0u || n_tcalls == 0u) {
        if (out_n > 0u) sbuf_puts(out, ",");
        char mpfx[224];
        snprintf(mpfx, sizeof(mpfx),
                 "{\"id\":\"msg_q4_%llu_%u\",\"type\":\"message\",\"status\":\"completed\","
                 "\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":",
                 (unsigned long long)sc->req_seq, out_n);
        sbuf_puts(out, mpfx);
        sbuf_json_str(out, sc->acc_content.data ? sc->acc_content.data : "", sc->acc_content.len);
        sbuf_puts(out, ",\"annotations\":[]}]}");
        out_n++;
    }
    if (n_tcalls > 0u && det) {
        for (size_t ci = 0u; ci < n_tcalls; ci++) {
            const q4_tool_call_item_t *it = q4_tool_detector_call(det, ci);
            if (!it) continue;
            if (out_n > 0u) sbuf_puts(out, ",");
            char fpfx[224];
            snprintf(fpfx, sizeof(fpfx),
                     "{\"id\":\"fc_q4_%llu_%u\",\"type\":\"function_call\",\"status\":\"completed\","
                     "\"call_id\":\"call_q4_%llu_%u\",\"name\":",
                     (unsigned long long)sc->req_seq, it->tool_index,
                     (unsigned long long)sc->req_seq, it->tool_index);
            sbuf_puts(out, fpfx);
            sbuf_json_str(out, it->name ? it->name : "", it->name ? strlen(it->name) : 0u);
            sbuf_puts(out, ",\"arguments\":");
            sbuf_json_str(out, it->arguments_json ? it->arguments_json : "{}",
                          it->arguments_json ? strlen(it->arguments_json) : 2u);
            sbuf_puts(out, "}");
            out_n++;
        }
    }
    sbuf_puts(out, "],\"output_text\":");
    sbuf_json_str(out, sc->acc_content.data ? sc->acc_content.data : "", sc->acc_content.len);
    char tail[256];
    snprintf(tail, sizeof(tail),
             ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%u,\"total_tokens\":%u},\"timings\":",
             n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
    sbuf_puts(out, tail);
    format_timings_json(out, tm, sc->backend, false, end_pmode);
    sbuf_puts(out, "}");
}

static void http_tool_evt_cb(void *user, const q4_tool_evt_t *ev) {
    sse_cb_ctx_t *sc = (sse_cb_ctx_t *)user;
    if (ev->kind == Q4_TEVT_NORMAL_TEXT) {
        if (ev->text && ev->text_len > 0) {
            if (!sc->stream) {
                sbuf_append(&sc->acc_content, ev->text, ev->text_len);
            } else if (sc->proto == PROTO_ANTHROPIC_MESSAGES) {
                anth_emit_delta(sc, 2, ev->text, ev->text_len);
            } else if (sc->proto == PROTO_OPENAI_RESPONSES) {
                resp_emit_text_delta(sc, ev->text, ev->text_len);
            } else {
                sbuf_t d = {0};
                sbuf_puts(&d, "\"content\":");
                sbuf_json_str(&d, ev->text, ev->text_len);
                sse_send_delta_json(sc, d.data, d.len);
                sbuf_free(&d);
            }
        }
    } else if (ev->kind == Q4_TEVT_CALL_OPEN && sc->stream) {
        if (sc->proto == PROTO_ANTHROPIC_MESSAGES) {
            anth_close_open_block(sc);
            if (!sc->ok) return;
            uint32_t idx = sc->anth_next_block_idx++;
            sc->anth_open_block_idx  = (int)idx;
            sc->anth_open_block_kind = 3;
            sbuf_t j = {0};
            char pfx[192];
            snprintf(pfx, sizeof(pfx),
                     "{\"type\":\"content_block_start\",\"index\":%u,"
                     "\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_q4_%llu_%u\",\"name\":",
                     idx, (unsigned long long)sc->req_seq, ev->call_index);
            sbuf_puts(&j, pfx);
            sbuf_json_str(&j, ev->name ? ev->name : "", ev->name ? strlen(ev->name) : 0u);
            sbuf_puts(&j, ",\"input\":{}}}");
            sse_send_event_json(sc, "content_block_start", j.data, j.len);
            sbuf_free(&j);
            if (sc->ok && ev->text && ev->text_len > 0u) {
                sbuf_t dj = {0};
                snprintf(pfx, sizeof(pfx),
                         "{\"type\":\"content_block_delta\",\"index\":%u,"
                         "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":", idx);
                sbuf_puts(&dj, pfx);
                sbuf_json_str(&dj, ev->text, ev->text_len);
                sbuf_puts(&dj, "}}");
                sse_send_event_json(sc, "content_block_delta", dj.data, dj.len);
                sbuf_free(&dj);
            }
        } else if (sc->proto == PROTO_OPENAI_RESPONSES) {
            resp_close_open_items(sc);
            if (!sc->ok) return;
            uint32_t idx = sc->resp_next_out_idx++;
            sc->resp_fc_open     = true;
            sc->resp_fc_out_idx  = idx;
            sc->resp_fc_call_idx = ev->call_index;
            snprintf(sc->resp_fc_name, sizeof(sc->resp_fc_name), "%s", ev->name ? ev->name : "");
            sc->resp_cur_fc_args.len = 0u;
            if (sc->resp_cur_fc_args.data) sc->resp_cur_fc_args.data[0] = '\0';
            sbuf_t j = {0};
            char pfx[224];
            snprintf(pfx, sizeof(pfx),
                     "{\"type\":\"response.output_item.added\",\"output_index\":%u,"
                     "\"item\":{\"id\":\"fc_q4_%llu_%u\",\"type\":\"function_call\","
                     "\"status\":\"in_progress\",\"call_id\":\"call_q4_%llu_%u\",\"name\":",
                     idx, (unsigned long long)sc->req_seq, ev->call_index,
                     (unsigned long long)sc->req_seq, ev->call_index);
            sbuf_puts(&j, pfx);
            sbuf_json_str(&j, sc->resp_fc_name, strlen(sc->resp_fc_name));
            sbuf_puts(&j, ",\"arguments\":\"\"}}");
            sse_send_event_json(sc, "response.output_item.added", j.data, j.len);
            sbuf_free(&j);
            if (sc->ok && ev->text && ev->text_len > 0u) {
                sbuf_append(&sc->resp_cur_fc_args, ev->text, ev->text_len);
                sbuf_t dj = {0};
                snprintf(pfx, sizeof(pfx),
                         "{\"type\":\"response.function_call_arguments.delta\","
                         "\"item_id\":\"fc_q4_%llu_%u\",\"output_index\":%u,\"delta\":",
                         (unsigned long long)sc->req_seq, ev->call_index, idx);
                sbuf_puts(&dj, pfx);
                sbuf_json_str(&dj, ev->text, ev->text_len);
                sbuf_puts(&dj, "}");
                sse_send_event_json(sc, "response.function_call_arguments.delta", dj.data, dj.len);
                sbuf_free(&dj);
            }
        } else {
            sbuf_t d = {0};
            char cid[64];
            snprintf(cid, sizeof(cid), "call_q4_%llu_%u",
                     (unsigned long long)sc->req_seq, ev->call_index);
            char pfx[160];
            snprintf(pfx, sizeof(pfx),
                     "\"tool_calls\":[{\"index\":%u,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",
                     ev->call_index, cid);
            sbuf_puts(&d, pfx);
            sbuf_json_str(&d, ev->name ? ev->name : "", ev->name ? strlen(ev->name) : 0);
            sbuf_puts(&d, ",\"arguments\":");
            sbuf_json_str(&d, ev->text ? ev->text : "{", ev->text ? ev->text_len : 1);
            sbuf_puts(&d, "}}]");
            sse_send_delta_json(sc, d.data, d.len);
            sbuf_free(&d);
        }
    } else if (ev->kind == Q4_TEVT_ARGS_DELTA && sc->stream && ev->text && ev->text_len > 0) {
        if (sc->proto == PROTO_ANTHROPIC_MESSAGES) {
            if (sc->anth_open_block_idx >= 0 && sc->anth_open_block_kind == 3) {
                sbuf_t dj = {0};
                char pfx[160];
                snprintf(pfx, sizeof(pfx),
                         "{\"type\":\"content_block_delta\",\"index\":%d,"
                         "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                         sc->anth_open_block_idx);
                sbuf_puts(&dj, pfx);
                sbuf_json_str(&dj, ev->text, ev->text_len);
                sbuf_puts(&dj, "}}");
                sse_send_event_json(sc, "content_block_delta", dj.data, dj.len);
                sbuf_free(&dj);
            }
        } else if (sc->proto == PROTO_OPENAI_RESPONSES) {
            if (sc->resp_fc_open) {
                sbuf_append(&sc->resp_cur_fc_args, ev->text, ev->text_len);
                sbuf_t dj = {0};
                char pfx[192];
                snprintf(pfx, sizeof(pfx),
                         "{\"type\":\"response.function_call_arguments.delta\","
                         "\"item_id\":\"fc_q4_%llu_%u\",\"output_index\":%u,\"delta\":",
                         (unsigned long long)sc->req_seq, sc->resp_fc_call_idx, sc->resp_fc_out_idx);
                sbuf_puts(&dj, pfx);
                sbuf_json_str(&dj, ev->text, ev->text_len);
                sbuf_puts(&dj, "}");
                sse_send_event_json(sc, "response.function_call_arguments.delta", dj.data, dj.len);
                sbuf_free(&dj);
            }
        } else {
            sbuf_t d = {0};
            char pfx[96];
            snprintf(pfx, sizeof(pfx), "\"tool_calls\":[{\"index\":%u,\"function\":{\"arguments\":",
                     ev->call_index);
            sbuf_puts(&d, pfx);
            sbuf_json_str(&d, ev->text, ev->text_len);
            sbuf_puts(&d, "}}]");
            sse_send_delta_json(sc, d.data, d.len);
            sbuf_free(&d);
        }
    } else if (ev->kind == Q4_TEVT_CALL_DONE && sc->stream) {
        if (sc->proto == PROTO_ANTHROPIC_MESSAGES && sc->anth_open_block_kind == 3) {
            anth_close_open_block(sc);
        } else if (sc->proto == PROTO_OPENAI_RESPONSES && sc->resp_fc_open) {
            resp_close_fc_item(sc);
        }
    }
}

static bool chat_check_agent_yield(sse_cb_ctx_t *sc) {
    if (!sc) return false;
    /* #1469: Sub-millisecond peer-disconnect cancellation (releases Hexagon DSP immediately!) */
    if (!sc->ok || (sc->fd >= 0 && q4_http_socket_peer_disconnected(sc->fd))) {
        sc->ok = false;
        sc->peer_disconnected = true;
        if (sc->eng) {
            q4_engine_request_abort(sc->eng);
            if (sc->agent_slot_id != Q4_AGENT_SLOT_INVALID) {
                q4_engine_agent_signal_cancel_slot(sc->eng, sc->agent_slot_id);
            }
        }
        return true;
    }
    if (sc->agent_pool && sc->agent_slot_id != Q4_AGENT_SLOT_INVALID &&
        q4_agent_pool_should_yield(sc->agent_pool, sc->agent_slot_id)) {
        sc->yielded_for_p0 = !q4_agent_pool_is_cancelled(sc->agent_pool, sc->agent_slot_id);
        return true;
    }
    return false;
}

static bool chat_should_continue(sse_cb_ctx_t *sc) {
    if (!sc) return false;
    if (chat_check_agent_yield(sc)) return false;
    return sc->ok;
}

static bool chat_token_cb(void *user, int32_t token_id, int kind,
                          const char *delta, size_t len,
                          const q4_turn_timings_t *tm) {
    sse_cb_ctx_t *sc = (sse_cb_ctx_t *)user;
    if (sc->adpf) q4_adpf_hint_report_work(sc->adpf, 0);
    /* #85: Live prefill progress (kind == 3): emit SSE chunk with partial timings, no delta. */
    if (kind == 3) {
        if (sc->stream && sc->proto == PROTO_OPENAI_CHAT && tm) {
            sbuf_t p = {0};
            char head[256];
            snprintf(head, sizeof(head),
                     "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                     "\"created\":%ld,\"model\":",
                     sc->id, sc->created);
            sbuf_puts(&p, head);
            sbuf_json_str(&p, sc->model ? sc->model : "", sc->model ? strlen(sc->model) : 0u);
            sbuf_puts(&p, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}],\"timings\":");
            uint32_t pm = sc->eng ? q4_engine_get_power_mode(sc->eng) : 0u;
            format_timings_json(&p, tm, sc->backend, true, pm);
            sbuf_puts(&p, "}\n\n");
            if (p.data) sc->ok = send_all(sc->fd, p.data, p.len);
            sbuf_free(&p);
        }
        return chat_should_continue(sc);
    }
    if (kind == 0 || len == 0) return chat_should_continue(sc);
    sc->cur_tm = tm;

    if (kind == 1) {
        if (!sc->stream) {
            sbuf_append(&sc->acc_reason, delta, len);
            return chat_should_continue(sc);
        }
        if (sc->proto == PROTO_ANTHROPIC_MESSAGES) {
            anth_emit_delta(sc, 1, delta, len);
        } else if (sc->proto == PROTO_OPENAI_RESPONSES) {
            resp_emit_reason_delta(sc, delta, len);
        } else {
            sbuf_t d = {0};
            sbuf_puts(&d, "\"reasoning_content\":");
            sbuf_json_str(&d, delta, len);
            sse_send_delta_json(sc, d.data, d.len);
            sbuf_free(&d);
        }
        return chat_should_continue(sc);
    }

    if (sc->tool_det) {
        bool keep_going = q4_tool_detector_push_token(sc->tool_det, token_id, kind, delta, len);
        return chat_should_continue(sc) && keep_going;
    }

    if (!sc->stream) {
        sbuf_append(&sc->acc_content, delta, len);
        return chat_should_continue(sc);
    }
    if (sc->proto == PROTO_ANTHROPIC_MESSAGES) {
        anth_emit_delta(sc, 2, delta, len);
    } else if (sc->proto == PROTO_OPENAI_RESPONSES) {
        resp_emit_text_delta(sc, delta, len);
    } else {
        sbuf_t d = {0};
        sbuf_puts(&d, "\"content\":");
        sbuf_json_str(&d, delta, len);
        sse_send_delta_json(sc, d.data, d.len);
        sbuf_free(&d);
    }
    return chat_should_continue(sc);
}

static const char *finish_str(q4_finish_reason_t r) {
    switch (r) {
        case Q4_FINISH_STOP:   return "stop";
        case Q4_FINISH_LENGTH: return "length";
        case Q4_FINISH_ABORT:  return "stop";
        default:               return "stop";
    }
}

/* Stable all-or-nothing reorder of owned_msg_t tool runs BEFORE media harvest (processing_qwen4.py:657) */
static void reorder_owned_tool_msgs(owned_msg_t *msgs, size_t n_msgs) {
    const owned_tool_call_t *last_tcs = NULL;
    size_t last_n_tcs = 0u;
    size_t i = 0u;
    while (i < n_msgs) {
        const char *role = msgs[i].role ? msgs[i].role : "";
        if (strcmp(role, "assistant") == 0) {
            last_tcs = msgs[i].tool_calls;
            last_n_tcs = msgs[i].n_tool_calls;
            i++;
            continue;
        }
        if (strcmp(role, "tool") != 0) { i++; continue; }
        size_t s = i;
        while (i < n_msgs && msgs[i].role && strcmp(msgs[i].role, "tool") == 0) i++;
        size_t run_len = i - s;
        if (run_len <= 1u || !last_tcs || last_n_tcs == 0u) continue;

        size_t *pos_arr = (size_t *)malloc(run_len * sizeof(size_t));
        if (!pos_arr) continue;
        bool all_ok = true;
        for (size_t k = 0; k < run_len; k++) {
            const char *cid = msgs[s + k].tool_call_id;
            size_t found = 0u;
            if (cid && cid[0]) {
                for (size_t t = 0; t < last_n_tcs; t++) {
                    if (last_tcs[t].id && strcmp(last_tcs[t].id, cid) == 0) {
                        found = t + 1u;
                        break;
                    }
                }
            }
            if (found == 0u) { all_ok = false; break; }
            pos_arr[k] = found;
        }
        if (all_ok) {
            for (size_t k = 1; k < run_len; k++) {
                owned_msg_t km = msgs[s + k];
                size_t kp = pos_arr[k];
                size_t j = k;
                while (j > 0 && pos_arr[j - 1] > kp) {
                    msgs[s + j] = msgs[s + j - 1];
                    pos_arr[j] = pos_arr[j - 1];
                    j--;
                }
                msgs[s + j] = km;
                pos_arr[j] = kp;
            }
        }
        free(pos_arr);
    }
}

/* Unified segment-based encoder wrapper for HTTP requests (replaces legacy A/B diff, F8) */
static int32_t encode_http_chat_ex(q4_tokenizer_t *tok, const chat_req_t *req,
                                   const q4_vis_expand_desc_t *img_descs, size_t n_imgs,
                                   const q4_vis_expand_desc_t *vid_descs, size_t n_vids,
                                   int32_t **out_ids) {
    *out_ids = NULL;
    q4_chat_msg_ex_t *cmsgs = (q4_chat_msg_ex_t *)calloc(req->n_msgs, sizeof(q4_chat_msg_ex_t));
    if (!cmsgs) return -1;

    size_t total_parts = 0u, total_tcs = 0u;
    for (size_t i = 0; i < req->n_msgs; i++) {
        total_parts += req->msgs[i].n_parts;
        total_tcs   += req->msgs[i].n_tool_calls;
    }
    q4_content_part_t  *all_parts = total_parts ? (q4_content_part_t *)calloc(total_parts, sizeof(q4_content_part_t)) : NULL;
    q4_tool_call_msg_t *all_tcs   = total_tcs   ? (q4_tool_call_msg_t *)calloc(total_tcs, sizeof(q4_tool_call_msg_t)) : NULL;
    if ((total_parts && !all_parts) || (total_tcs && !all_tcs)) {
        free(cmsgs); free(all_parts); free(all_tcs);
        return -1;
    }

    size_t p_off = 0u, tc_off = 0u;
    uint32_t img_i = 0u, vid_i = 0u;
    for (size_t i = 0; i < req->n_msgs; i++) {
        const owned_msg_t *om = &req->msgs[i];
        cmsgs[i].role              = om->role ? om->role : "user";
        cmsgs[i].content           = om->content;
        cmsgs[i].reasoning_content = om->reasoning;
        cmsgs[i].tool_call_id      = om->tool_call_id;
        if (om->n_parts > 0u) {
            cmsgs[i].parts   = all_parts + p_off;
            cmsgs[i].n_parts = om->n_parts;
            for (size_t j = 0; j < om->n_parts; j++) {
                q4_content_part_t *dst = &all_parts[p_off++];
                dst->kind = om->parts[j].kind;
                if (dst->kind == Q4_PART_TEXT) {
                    dst->text = om->parts[j].text_or_uri;
                } else if (dst->kind == Q4_PART_IMAGE) {
                    dst->media_idx = img_i++;
                } else if (dst->kind == Q4_PART_VIDEO) {
                    dst->media_idx = vid_i++;
                }
            }
        }
        if (om->n_tool_calls > 0u) {
            cmsgs[i].tool_calls   = all_tcs + tc_off;
            cmsgs[i].n_tool_calls = om->n_tool_calls;
            for (size_t j = 0; j < om->n_tool_calls; j++) {
                q4_tool_call_msg_t *dst = &all_tcs[tc_off++];
                dst->id             = om->tool_calls[j].id;
                dst->name           = om->tool_calls[j].name;
                dst->arguments_json = om->tool_calls[j].arguments;
            }
        }
    }

    q4_chat_encode_opts_t eopts;
    q4_chat_encode_opts_default(&eopts);
    eopts.has_reasoning_effort  = true;
    eopts.reasoning_effort      = req->gp.think_effort;
    eopts.preserve_thinking     = req->preserve_thinking;
    eopts.add_generation_prompt = true;
    eopts.reorder_tool_results  = false; /* Already stably reordered before media harvest */
    eopts.tools                 = req->tools;
    eopts.n_tools               = req->n_tools;
    eopts.tool_choice           = req->tool_choice;
    eopts.forced_tool_name      = req->forced_tool_name;
    eopts.images                = img_descs;
    eopts.n_images              = n_imgs;
    eopts.videos                = vid_descs;
    eopts.n_videos              = n_vids;

    int32_t np = q4_tok_encode_chat_ex(tok, cmsgs, req->n_msgs, &eopts, out_ids);
    free(all_tcs);
    free(all_parts);
    free(cmsgs);
    return np;
}

typedef struct http_v8_hdr_opts {
    bool has_reflex_hdr;
    bool reflex_hdr_val;
    bool has_auto_effort_hdr;
    bool auto_effort_hdr_val;
    bool has_use_notes_hdr;
    bool use_notes_hdr_val;
    bool has_noise_gate_hdr;
    bool noise_gate_hdr_val;
} http_v8_hdr_opts_t;

static void http_apply_v8_prefill_noise_gate(q4_v8_endpoints_t *ep,
                                             const http_v8_hdr_opts_t *v8_hdr,
                                             chat_req_t *req) {
    if (!req) return;
    if (!q4_v8_ep_is_noise_gate_active(ep,
                                       v8_hdr && v8_hdr->has_noise_gate_hdr,
                                       v8_hdr && v8_hdr->noise_gate_hdr_val)) {
        return;
    }
    for (size_t i = 0u; i < req->n_msgs; i++) {
        if (req->msgs[i].n_parts > 0u) {
            bool any_changed = false;
            for (size_t j = 0u; j < req->msgs[i].n_parts; j++) {
                if (req->msgs[i].parts[j].kind == Q4_PART_TEXT &&
                    req->msgs[i].parts[j].text_or_uri) {
                    size_t plen = strlen(req->msgs[i].parts[j].text_or_uri);
                    char *comp = NULL;
                    if (q4_v8_ep_compact_noise_for_prefill(ep, req->msgs[i].parts[j].text_or_uri,
                                                           plen, &comp, NULL, NULL, NULL) == 1 && comp) {
                        free(req->msgs[i].parts[j].text_or_uri);
                        req->msgs[i].parts[j].text_or_uri = comp;
                        any_changed = true;
                    }
                }
            }
            if (any_changed) {
                sbuf_t rebuilt = {0};
                for (size_t j = 0u; j < req->msgs[i].n_parts; j++) {
                    if (req->msgs[i].parts[j].kind == Q4_PART_TEXT &&
                        req->msgs[i].parts[j].text_or_uri) {
                        sbuf_puts(&rebuilt, req->msgs[i].parts[j].text_or_uri);
                    }
                }
                char *new_c = rebuilt.data ? rebuilt.data : strdup("");
                if (new_c) {
                    free(req->msgs[i].content);
                    req->msgs[i].content = new_c;
                } else {
                    sbuf_free(&rebuilt);
                }
            }
        } else if (req->msgs[i].content) {
            size_t clen = strlen(req->msgs[i].content);
            char *comp = NULL;
            if (q4_v8_ep_compact_noise_for_prefill(ep, req->msgs[i].content, clen,
                                                   &comp, NULL, NULL, NULL) == 1 && comp) {
                free(req->msgs[i].content);
                req->msgs[i].content = comp;
            }
        }
    }
}

static void http_apply_v8_auto_notes_inject(q4_v8_endpoints_t *ep,
                                            const http_v8_hdr_opts_t *v8_hdr,
                                            chat_req_t *req) {
    if (!ep || !req || req->n_msgs == 0u) return;
    if (!q4_v8_ep_is_auto_notes_active(ep,
                                       v8_hdr && v8_hdr->has_use_notes_hdr,
                                       v8_hdr && v8_hdr->use_notes_hdr_val)) {
        return;
    }
    const owned_msg_t *last_u = NULL;
    for (size_t i = 0u; i < req->n_msgs; i++) {
        if (req->msgs[i].role && strcmp(req->msgs[i].role, "user") == 0) {
            last_u = &req->msgs[i];
        }
    }
    if (!last_u) return;

    sbuf_t qbuf = {0};
    const char *qtxt = NULL;
    size_t qlen = 0u;
    if (last_u->content && last_u->content[0]) {
        qtxt = last_u->content;
        qlen = strlen(qtxt);
    } else if (last_u->n_parts > 0u) {
        for (size_t j = 0u; j < last_u->n_parts; j++) {
            if (last_u->parts[j].kind == Q4_PART_TEXT && last_u->parts[j].text_or_uri) {
                if (qbuf.len > 0u) sbuf_append(&qbuf, "\n", 1u);
                sbuf_puts(&qbuf, last_u->parts[j].text_or_uri);
            }
        }
        qtxt = qbuf.data;
        qlen = qbuf.len;
    }
    if (!qtxt || qlen == 0u) {
        sbuf_free(&qbuf);
        return;
    }

    char *nblk = NULL;
    size_t nblk_len = 0u;
    int irc = q4_v8_ep_build_notes_prompt_block(ep, qtxt, qlen, 0u, 0u, &nblk, &nblk_len);
    sbuf_free(&qbuf);
    if (irc != 1 || !nblk || nblk_len == 0u) {
        free(nblk);
        return;
    }

    if (req->msgs[0].role && strcmp(req->msgs[0].role, "system") == 0) {
        const char *old = req->msgs[0].content ? req->msgs[0].content : "";
        size_t olen = strlen(old);
        size_t sep  = (olen > 0u) ? 2u : 0u;
        char *comb = (char *)malloc(olen + sep + nblk_len + 1u);
        if (comb) {
            if (olen > 0u) {
                memcpy(comb, old, olen);
                comb[olen]      = '\n';
                comb[olen + 1u] = '\n';
            }
            memcpy(comb + olen + sep, nblk, nblk_len + 1u);
            free(req->msgs[0].content);
            req->msgs[0].content = comb;
        }
        if (req->msgs[0].n_parts > 0u) {
            char *pstr = (char *)malloc(sep + nblk_len + 1u);
            if (pstr) {
                if (sep > 0u) {
                    pstr[0] = '\n';
                    pstr[1] = '\n';
                }
                memcpy(pstr + sep, nblk, nblk_len + 1u);
                (void)msg_push_part(&req->msgs[0], Q4_PART_TEXT, pstr);
            }
        }
        free(nblk);
        return;
    }

    owned_msg_t *nm = (owned_msg_t *)realloc(req->msgs, (req->n_msgs + 1u) * sizeof(owned_msg_t));
    if (!nm) {
        free(nblk);
        return;
    }
    char *srole = strdup("system");
    if (!srole) {
        req->msgs = nm;
        free(nblk);
        return;
    }
    req->msgs = nm;
    memmove(&req->msgs[1], &req->msgs[0], req->n_msgs * sizeof(owned_msg_t));
    memset(&req->msgs[0], 0, sizeof(owned_msg_t));
    req->msgs[0].role    = srole;
    req->msgs[0].content = nblk;
    req->n_msgs++;
}

static void handle_chat_ex(q4_http_server_t *srv, int fd, const char *body, size_t blen,
                           http_api_proto_t proto,
                           const char *agent_id_hdr, bool has_agent_hdr, q4_agent_prio_t agent_prio,
                           const http_v8_hdr_opts_t *v8_hdr) {
    if (atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
        send_http_503_suspended(srv, fd);
        return;
    }

    chat_req_t req;
    if (!parse_chat_req_ex(body, blen, &srv->cfg, proto, &req)) {
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                           (proto == PROTO_OPENAI_RESPONSES)
                               ? "Invalid JSON or empty input/messages"
                               : "Invalid JSON or empty messages array");
        chat_req_free(&req);
        return;
    }

    if (req.img_error) {
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", req.img_err_msg);
        chat_req_free(&req);
        return;
    }

    /* Harmony V8 Opt-In Prefill Noise Gate (#208) & Bilingual Notes Auto-Injection (#204) */
    http_apply_v8_prefill_noise_gate(srv->v8_ep, v8_hdr, &req);
    http_apply_v8_auto_notes_inject(srv->v8_ep, v8_hdr, &req);

    /* Harmony V8 Orchestrator: Stage A (Tier-0 Reflex <1ms, 0 NPU cycles) & Stage B (Auto Effort) */
    if (srv->v8_orch) {
        const owned_msg_t *last_u = NULL;
        uint32_t n_user_msgs = 0u;
        bool has_sys_override = false;
        bool has_tool_turn = false;
        size_t prior_bytes = 0u;
        for (size_t i = 0u; i < req.n_msgs; i++) {
            const char *rl = req.msgs[i].role ? req.msgs[i].role : "";
            if (strcmp(rl, "user") == 0) {
                n_user_msgs++;
                last_u = &req.msgs[i];
            } else if (strcmp(rl, "system") == 0 || strcmp(rl, "developer") == 0) {
                has_sys_override = true;
            } else if (strcmp(rl, "tool") == 0) {
                has_tool_turn = true;
            }
            if (req.msgs[i].content) prior_bytes += strlen(req.msgs[i].content);
        }

        sbuf_t user_txt_buf = {0};
        const char *user_txt = NULL;
        size_t user_txt_len = 0u;
        if (last_u) {
            if (last_u->content && last_u->content[0]) {
                user_txt     = last_u->content;
                user_txt_len = strlen(user_txt);
            } else if (last_u->n_parts > 0u) {
                for (size_t j = 0u; j < last_u->n_parts; j++) {
                    if (last_u->parts[j].kind == Q4_PART_TEXT && last_u->parts[j].text_or_uri) {
                        if (user_txt_buf.len > 0u) sbuf_append(&user_txt_buf, "\n", 1u);
                        sbuf_puts(&user_txt_buf, last_u->parts[j].text_or_uri);
                    }
                }
                user_txt     = user_txt_buf.data;
                user_txt_len = user_txt_buf.len;
            }
        }

        /* Stage A: Fail-closed Tier-0 Bilingual Reflex Bypass (0 NPU cycles!) */
        if (proto == PROTO_OPENAI_CHAT) {
            q4_v8_reflex_req_t rreq;
            memset(&rreq, 0, sizeof(rreq));
            rreq.user_prompt            = user_txt;
            rreq.user_prompt_len        = user_txt_len;
            rreq.n_messages             = (uint32_t)req.n_msgs;
            rreq.n_user_messages        = n_user_msgs;
            rreq.n_content_parts        = (req.n_msgs == 1u && last_u) ? (uint32_t)last_u->n_parts : 0u;
            rreq.n_tools                = (uint32_t)req.n_tools +
                                          ((last_u && (last_u->n_tool_calls > 0u || last_u->tool_call_id)) ? 1u : 0u);
            rreq.n_images               = (uint32_t)req.n_images;
            rreq.n_videos               = (uint32_t)req.n_videos;
            rreq.has_system_override    = has_sys_override;
            rreq.has_grammar_constraint = (req.gp.grammar_mode != Q4_GRAMMAR_OFF);
            rreq.want_logprobs          = req.want_logprobs;
            if (req.has_reflex_override) {
                rreq.force_enable_for_req  = req.reflex_override_val;
                rreq.force_disable_for_req = !req.reflex_override_val;
            } else if (v8_hdr && v8_hdr->has_reflex_hdr) {
                rreq.force_enable_for_req  = v8_hdr->reflex_hdr_val;
                rreq.force_disable_for_req = !v8_hdr->reflex_hdr_val;
            }

            q4_v8_reflex_decision_t rdec;
            if (q4_v8_orchestrator_try_reflex(srv->v8_orch, &rreq, &rdec)) {
                uint64_t rseq = atomic_fetch_add_explicit(&srv->req_seq, 1ULL, memory_order_relaxed) + 1ULL;
                char rcid[48];
                snprintf(rcid, sizeof(rcid), "chatcmpl-q4-%llu", (unsigned long long)rseq);
                const long rcreated = (long)time(NULL);
                if (req.stream) {
                    char sse_buf[4096];
                    int sbn = q4_v8_format_reflex_completion_sse(
                        rcid, rcreated, srv->model_copy, &rdec,
                        req.stream_include_usage, sse_buf, sizeof(sse_buf));
                    if (sbn > 0) {
                        char cors[512];
                        cors[0] = '\0';
                        (void)http_format_cors_hdrs(cors, sizeof(cors), false);
                        char shdr[1024];
                        int shn = snprintf(shdr, sizeof(shdr),
                                           "HTTP/1.1 200 OK\r\n"
                                           "Content-Type: text/event-stream; charset=utf-8\r\n"
                                           "Cache-Control: no-cache\r\n"
                                           "X-Accel-Buffering: no\r\n"
                                           "%s"
                                           "Connection: close\r\n\r\n",
                                           cors);
                        if (shn > 0 && (size_t)shn < sizeof(shdr) &&
                            send_all(fd, shdr, (size_t)shn)) {
                            (void)send_all(fd, sse_buf, (size_t)sbn);
                        }
                        sbuf_free(&user_txt_buf);
                        chat_req_free(&req);
                        return;
                    }
                } else {
                    char jbuf[4096];
                    int jn = q4_v8_format_reflex_completion_json(
                        rcid, rcreated, srv->model_copy, &rdec, jbuf, sizeof(jbuf));
                    if (jn > 0) {
                        send_http_resp(fd, 200, "OK", "application/json; charset=utf-8",
                                       jbuf, (size_t)jn);
                        sbuf_free(&user_txt_buf);
                        chat_req_free(&req);
                        return;
                    }
                }
            }
        }

        /* Stage B: Automatic `reasoning_effort: "auto"` Fail-Upward Bilingual Router (#190) */
        const bool explicit_user_override =
            (req.has_effort && !req.effort_auto) ||
            (req.has_enable_thinking && !req.enable_thinking);
        const bool want_auto_effort =
            req.effort_auto ||
            (!explicit_user_override && v8_hdr && v8_hdr->has_auto_effort_hdr && v8_hdr->auto_effort_hdr_val);
        const bool disable_auto_effort =
            (!req.effort_auto && !explicit_user_override &&
             v8_hdr && v8_hdr->has_auto_effort_hdr && !v8_hdr->auto_effort_hdr_val);
        q4_v8_effort_req_t ereq;
        memset(&ereq, 0, sizeof(ereq));
        ereq.user_prompt              = user_txt;
        ereq.user_prompt_len          = user_txt_len;
        ereq.n_tools                  = (uint32_t)req.n_tools;
        ereq.n_images                 = (uint32_t)req.n_images;
        ereq.n_videos                 = (uint32_t)req.n_videos;
        ereq.context_tokens           = (uint32_t)(prior_bytes / 4u);
        ereq.turn_index               = (n_user_msgs > 0u) ? (n_user_msgs - 1u) : 0u;
        ereq.is_agent_loop_step       = has_tool_turn;
        ereq.has_explicit_override    = explicit_user_override;
        ereq.explicit_effort          = (q4_effort_tier_t)req.gp.think_effort;
        ereq.require_thinking_enabled = (req.has_enable_thinking && req.enable_thinking);
        ereq.auto_requested           = want_auto_effort;
        ereq.force_disable_auto       = disable_auto_effort;

        q4_v8_effort_decision_t edec;
        if (q4_v8_orchestrator_route_effort(srv->v8_orch, &ereq, &edec) == 0) {
            req.gp.think_effort = (q4_think_effort_t)edec.tier;
        }
        sbuf_free(&user_txt_buf);
    }

    uint32_t slot_id = Q4_AGENT_SLOT_INVALID;
    const bool have_slot = (srv->agent_pool != NULL) &&
        (q4_agent_pool_register_or_get(srv->agent_pool,
                                       has_agent_hdr ? agent_id_hdr : "default",
                                       agent_prio, &slot_id) == Q4_AGENT_OK);
    bool turn_held = false;

    /* Step 3 BEFORE media harvest (processing_qwen4.py:657): stably reorder role=="tool" runs */
    reorder_owned_tool_msgs(req.msgs, req.n_msgs);

    q4_vis_emb_t           img_embs[Q4_VIS_MAX_IMAGES_PER_REQ];
    q4_vis_image_t         dec_imgs[Q4_VIS_MAX_IMAGES_PER_REQ];
    q4_vis_expand_desc_t   img_descs[Q4_VIS_MAX_IMAGES_PER_REQ];
    q4_vis_emb_t           vid_embs[8];
    q4_vis_video_frames_t  dec_vids[8];
    q4_vis_expand_desc_t   vid_descs[8];
    double                *vid_ts[8];
    uint32_t n_dec_img = 0u, n_enc_img = 0u, n_dec_vid = 0u, n_enc_vid = 0u;
    memset(img_embs,  0, sizeof(img_embs));
    memset(dec_imgs,  0, sizeof(dec_imgs));
    memset(img_descs, 0, sizeof(img_descs));
    memset(vid_embs,  0, sizeof(vid_embs));
    memset(dec_vids,  0, sizeof(dec_vids));
    memset(vid_descs, 0, sizeof(vid_descs));
    memset(vid_ts,    0, sizeof(vid_ts));

    q4_vis_span_t *vis_spans = NULL;
    uint32_t       n_vis_spans = 0u;
    uint64_t       req_vis_hits = 0ULL;
    uint64_t       req_vis_misses = 0ULL;
    int32_t       *prompt_ids = NULL;
    int32_t        n_prompt   = 0;
    bool           gen_locked = false;

    pthread_rwlock_rdlock(&srv->eng_rwlock);
    if (atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng) {
        pthread_rwlock_unlock(&srv->eng_rwlock);
        send_http_503_suspended(srv, fd);
        chat_req_free(&req);
        return;
    }

    if (req.gp.loop_mode_set && req.gp.loop_mode != Q4_LOOP_OFF && !q4_engine_has_loop(srv->eng)) {
        pthread_rwlock_unlock(&srv->eng_rwlock);
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                           "loop_mode requested without loaded --loop <path.q4lp> sidecar");
        chat_req_free(&req);
        return;
    }

    q4_tokenizer_t *tok = q4_engine_tokenizer(srv->eng);

    if (req.n_images > 0u || req.n_videos > 0u) {
        const char *vp_raw = q4_engine_vision_path(srv->eng);
        if (!vp_raw) {
            pthread_rwlock_unlock(&srv->eng_rwlock);
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                               "Vision model not configured; start server with --vision <model.q4v>");
            chat_req_free(&req);
            return;
        }
        char vp[512];
        snprintf(vp, sizeof(vp), "%s", vp_raw);
        q4_vis_encode_opts_t vopts;
        q4_engine_vision_opts(srv->eng, &vopts);
        if (req.has_vision_max_pixels && req.vision_max_pixels > 0u) {
            vopts.max_pixels = req.vision_max_pixels;
            if (vopts.override_min_pixels && vopts.min_pixels > vopts.max_pixels) {
                vopts.min_pixels = vopts.max_pixels;
            }
        }
        /* #1476: Propagate user/Android VisionPreset budget into video pixel volume cap */
        vopts.vid_max_pixels = q4_http_resolve_vid_max_pixels(
            req.has_video_max_pixels, req.video_max_pixels,
            req.has_vision_max_pixels, req.vision_max_pixels,
            vopts.vid_max_pixels);
        bool all_predicted = true;

        for (size_t i = 0; i < req.n_msgs; i++) {
            for (size_t j = 0; j < req.msgs[i].n_parts; j++) {
                const owned_part_t *pt = &req.msgs[i].parts[j];
                if (pt->kind == Q4_PART_IMAGE) {
                    if (q4_vis_decode_data_uri(pt->text_or_uri, Q4_VIS_MAX_FILE_BYTES, &dec_imgs[n_dec_img]) != 0) {
                        pthread_rwlock_unlock(&srv->eng_rwlock);
                        for (uint32_t k = 0; k < n_dec_img; k++) q4_vis_image_free(&dec_imgs[k]);
                        for (uint32_t k = 0; k < n_dec_vid; k++) { q4_vis_video_frames_free(&dec_vids[k]); free(vid_ts[k]); }
                        chat_req_free(&req);
                        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                                           "Failed to decode image data URI (supported: PNG, baseline JPEG, BMP, PPM/PGM)");
                        return;
                    }
                    uint32_t pm = 0u;
                    if (q4_vis_predict_image_tokens(vp, dec_imgs[n_dec_img].w, dec_imgs[n_dec_img].h, &vopts, &pm) == 0) {
                        img_descs[n_dec_img].is_video     = false;
                        img_descs[n_dec_img].grid_t       = 1u;
                        img_descs[n_dec_img].frame_seqlen = pm;
                    } else {
                        all_predicted = false;
                    }
                    n_dec_img++;
                } else if (pt->kind == Q4_PART_VIDEO) {
                    double eff_fps = pt->has_fps ? pt->fps : req.mm_fps;
                    if (eff_fps <= 0.0) eff_fps = Q4_VIS_DEFAULT_VIDEO_FPS;
                    char verr[320] = {0};
                    int vrc = -1;
                    if (pt->n_frame_uris > 0u) {
                        q4_vis_image_t *fr = (q4_vis_image_t *)calloc(pt->n_frame_uris, sizeof(q4_vis_image_t));
                        uint32_t *idx = (uint32_t *)malloc(pt->n_frame_uris * sizeof(uint32_t));
                        if (fr && idx) {
                            bool ok_f = true;
                            for (size_t fi = 0; fi < pt->n_frame_uris; fi++) {
                                if (q4_vis_decode_data_uri(pt->frame_uris[fi], Q4_VIS_MAX_FILE_BYTES, &fr[fi]) != 0) {
                                    ok_f = false; break;
                                }
                                idx[fi] = (uint32_t)fi;
                            }
                            if (ok_f) {
                                dec_vids[n_dec_vid].frames   = fr;
                                dec_vids[n_dec_vid].n_frames = (uint32_t)pt->n_frame_uris;
                                dec_vids[n_dec_vid].indices  = idx;
                                dec_vids[n_dec_vid].meta_fps = eff_fps;
                                dec_vids[n_dec_vid].src_w    = fr[0].w;
                                dec_vids[n_dec_vid].src_h    = fr[0].h;
                                vrc = 0;
                            } else {
                                for (size_t fi = 0; fi < pt->n_frame_uris; fi++) q4_vis_image_free(&fr[fi]);
                                free(fr); free(idx);
                                snprintf(verr, sizeof(verr), "Failed to decode one or more image frames in video part");
                            }
                        } else {
                            free(fr); free(idx);
                            snprintf(verr, sizeof(verr), "Out of memory decoding video frames");
                        }
                    } else if (pt->text_or_uri) {
                        const char *b64p = NULL;
                        uint8_t *vbytes = NULL;
                        size_t vlen = 0u;
                        if (validate_data_uri(pt->text_or_uri, "data:video/", 11, Q4_VIS_MAX_VIDEO_FILE_BYTES, &b64p) &&
                            q4_vis_base64_decode(b64p, strlen(b64p), &vbytes, &vlen, Q4_VIS_MAX_VIDEO_FILE_BYTES) == 0) {
                            vrc = q4_vis_decode_video_mem(vbytes, vlen, eff_fps,
                                                          Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES,
                                                          vopts.vid_max_pixels,
                                                          &dec_vids[n_dec_vid], verr, sizeof(verr));
                            free(vbytes);
                        } else {
                            snprintf(verr, sizeof(verr), "Invalid base64 video_url payload");
                        }
                    }
                    if (vrc != 0 || dec_vids[n_dec_vid].n_frames == 0u) {
                        pthread_rwlock_unlock(&srv->eng_rwlock);
                        for (uint32_t k = 0; k < n_dec_img; k++) q4_vis_image_free(&dec_imgs[k]);
                        for (uint32_t k = 0; k < n_dec_vid; k++) { q4_vis_video_frames_free(&dec_vids[k]); free(vid_ts[k]); }
                        chat_req_free(&req);
                        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                                           verr[0] ? verr : "Failed to decode video input");
                        return;
                    }
                    uint32_t nf = dec_vids[n_dec_vid].n_frames;
                    uint32_t t_pad = (nf & 1u) ? (nf + 1u) : nf;
                    uint32_t exp_nt = t_pad / 2u;
                    vid_ts[n_dec_vid] = (double *)calloc(exp_nt, sizeof(double));
                    uint32_t got_nt = 0u;
                    if (!vid_ts[n_dec_vid] ||
                        q4_vis_compute_timestamps(dec_vids[n_dec_vid].indices, nf,
                                                  dec_vids[n_dec_vid].meta_fps,
                                                  vid_ts[n_dec_vid], &got_nt) != 0) {
                        pthread_rwlock_unlock(&srv->eng_rwlock);
                        for (uint32_t k = 0; k < n_dec_img; k++) q4_vis_image_free(&dec_imgs[k]);
                        for (uint32_t k = 0; k <= n_dec_vid; k++) { q4_vis_video_frames_free(&dec_vids[k]); free(vid_ts[k]); }
                        chat_req_free(&req);
                        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                                           "Failed to compute video timestamps");
                        return;
                    }
                    uint32_t p_nt = 0u, p_ny = 0u, p_nx = 0u;
                    if (q4_vis_predict_video_tokens(vp, nf, dec_vids[n_dec_vid].frames[0].w,
                                                    dec_vids[n_dec_vid].frames[0].h, &vopts,
                                                    &p_nt, &p_ny, &p_nx) == 0 && p_nt == got_nt) {
                        vid_descs[n_dec_vid].is_video     = true;
                        vid_descs[n_dec_vid].grid_t       = p_nt;
                        vid_descs[n_dec_vid].frame_seqlen = p_ny * p_nx;
                        vid_descs[n_dec_vid].timestamps   = vid_ts[n_dec_vid];
                    } else {
                        all_predicted = false;
                    }
                    n_dec_vid++;
                }
            }
        }

        if (all_predicted) {
            n_prompt = encode_http_chat_ex(tok, &req, img_descs, n_dec_img, vid_descs, n_dec_vid, &prompt_ids);
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);

        q4_http_cancel_prewarm(srv);
        if (have_slot) {
            int trc = q4_agent_pool_acquire_turn(srv->agent_pool, slot_id, agent_prio);
            if (trc == Q4_AGENT_ERR_CANCELLED) {
                for (uint32_t k = 0; k < n_dec_img; k++) q4_vis_image_free(&dec_imgs[k]);
                for (uint32_t k = 0; k < n_dec_vid; k++) { q4_vis_video_frames_free(&dec_vids[k]); free(vid_ts[k]); }
                free(prompt_ids);
                chat_req_free(&req);
                send_http_err_json(fd, 409, "Conflict", "agent_cancelled", "Agent request cancelled");
                return;
            }
            if (trc == Q4_AGENT_OK) turn_held = true;
        }
        pthread_mutex_lock(&srv->gen_mu);
        if (atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng) {
            pthread_mutex_unlock(&srv->gen_mu);
            if (turn_held) q4_agent_pool_release_turn(srv->agent_pool, slot_id, false);
            for (uint32_t k = 0; k < n_dec_img; k++) q4_vis_image_free(&dec_imgs[k]);
            for (uint32_t k = 0; k < n_dec_vid; k++) { q4_vis_video_frames_free(&dec_vids[k]); free(vid_ts[k]); }
            free(prompt_ids);
            chat_req_free(&req);
            send_http_503_suspended(srv, fd);
            return;
        }
        gen_locked = true;
        tok = q4_engine_tokenizer(srv->eng);
        q4_engine_clear_abort(srv->eng);
        if (have_slot) q4_engine_agent_clear_cancel_slot(srv->eng, slot_id);
        q4_engine_touch_activity(srv->eng);
        q4_adpf_hint_begin_work(srv->adpf, q4_adpf_current_tid());
        if (prompt_ids && n_prompt > 0) {
            (void)q4_engine_prefetch_prompt_ple(srv->eng, prompt_ids, (uint32_t)n_prompt, 2u);
        }

        bool pred_match = (prompt_ids != NULL && n_prompt > 0);
        uint32_t total_spans = 0u;
        bool enc_ok = true;
        for (uint32_t k = 0u; k < n_dec_img && enc_ok; k++) {
            q4_visual_cache_key_t vkey;
            bool have_vkey = false;
            bool cache_hit = false;
            if (srv->vis_cache && dec_imgs[k].rgb && dec_imgs[k].w > 0u && dec_imgs[k].h > 0u) {
                size_t rgb_len = (size_t)dec_imgs[k].w * (size_t)dec_imgs[k].h * 3u;
                q4_visual_cache_make_key(dec_imgs[k].rgb, rgb_len, vp,
                                         dec_imgs[k].w, dec_imgs[k].h, &vopts, &vkey);
                have_vkey = true;
                if (q4_visual_cache_get(srv->vis_cache, &vkey, &img_embs[k])) {
                    cache_hit = true;
                    req_vis_hits++;
                }
            }
            if (!cache_hit) {
                int erc = q4_engine_encode_vision_rgb(srv->eng, vp, dec_imgs[k].rgb,
                                                      dec_imgs[k].w, dec_imgs[k].h, &vopts, &img_embs[k]);
                if (erc != 0) {
                    q4_vis_image_free(&dec_imgs[k]);
                    enc_ok = false;
                    break;
                }
                if (have_vkey && srv->vis_cache) {
                    req_vis_misses++;
                    (void)q4_visual_cache_put(srv->vis_cache, &vkey, &img_embs[k]);
                }
            }
            q4_vis_image_free(&dec_imgs[k]);
            if (img_embs[k].n_tokens != img_descs[k].frame_seqlen) pred_match = false;
            img_descs[k].is_video     = false;
            img_descs[k].grid_t       = 1u;
            img_descs[k].frame_seqlen = img_embs[k].n_tokens;
            total_spans += 1u;
            n_enc_img++;
        }
        for (uint32_t k = 0u; k < n_dec_vid && enc_ok; k++) {
            int erc = q4_engine_encode_video_frames(srv->eng, vp, dec_vids[k].frames,
                                                    dec_vids[k].n_frames, &vopts, &vid_embs[k]);
            q4_vis_video_frames_free(&dec_vids[k]);
            if (erc != 0) { enc_ok = false; break; }
            uint32_t fsl = vid_embs[k].grid_y * vid_embs[k].grid_x;
            if (vid_embs[k].grid_t != vid_descs[k].grid_t || fsl != vid_descs[k].frame_seqlen) {
                pred_match = false;
            }
            vid_descs[k].is_video     = true;
            vid_descs[k].grid_t       = vid_embs[k].grid_t;
            vid_descs[k].frame_seqlen = fsl;
            vid_descs[k].timestamps   = vid_ts[k];
            total_spans += vid_embs[k].grid_t;
            n_enc_vid++;
        }

        if (!enc_ok || total_spans > Q4_VIS_MAX_TOTAL_SPANS) {
            q4_engine_ple_prefetch_clear(srv->eng);
            q4_adpf_hint_end_work(srv->adpf);
            pthread_mutex_unlock(&srv->gen_mu);
            if (turn_held) q4_agent_pool_release_turn(srv->agent_pool, slot_id, false);
            for (uint32_t r = 0u; r < n_dec_img; r++) q4_vis_image_free(&dec_imgs[r]);
            for (uint32_t r = 0u; r < n_dec_vid; r++) { q4_vis_video_frames_free(&dec_vids[r]); free(vid_ts[r]); }
            for (uint32_t r = 0u; r < n_enc_img; r++) q4_vis_emb_free(&img_embs[r]);
            for (uint32_t r = 0u; r < n_enc_vid; r++) q4_vis_emb_free(&vid_embs[r]);
            free(prompt_ids);
            chat_req_free(&req);
            send_http_err_json(fd, enc_ok ? 400 : 500,
                               enc_ok ? "Bad Request" : "Internal Server Error",
                               enc_ok ? "invalid_request_error" : "server_error",
                               enc_ok ? "Total multimodal spans exceed 1024 limit"
                                      : "Vision encoder failed on multimodal input");
            return;
        }

        /* Dynamic heap vis_spans allocation + independent image[]/video[] queues (#1476) */
        vis_spans = (q4_vis_span_t *)calloc(total_spans, sizeof(q4_vis_span_t));
        bool span_ok = (vis_spans != NULL);
        uint32_t sp_pos = 0u;
        uint32_t n_img_spans = 0u, n_vid_spans = 0u;
        for (uint32_t k = 0u; k < n_enc_img && span_ok; k++) {
            int added = q4_vis_expand_emb_to_spans(&img_embs[k], vis_spans + sp_pos, total_spans - sp_pos);
            if (added < 0) span_ok = false; else { sp_pos += (uint32_t)added; n_img_spans += (uint32_t)added; }
        }
        for (uint32_t k = 0u; k < n_enc_vid && span_ok; k++) {
            int added = q4_vis_expand_emb_to_spans(&vid_embs[k], vis_spans + sp_pos, total_spans - sp_pos);
            if (added < 0) span_ok = false; else { sp_pos += (uint32_t)added; n_vid_spans += (uint32_t)added; }
        }
        n_vis_spans = sp_pos;

        if (!span_ok || !pred_match) {
            q4_engine_ple_prefetch_clear(srv->eng);
            free(prompt_ids);
            prompt_ids = NULL;
            n_prompt   = 0;
            if (span_ok) {
                n_prompt = encode_http_chat_ex(tok, &req, img_descs, n_enc_img, vid_descs, n_enc_vid, &prompt_ids);
            }
        }
        req.gp.vis_spans         = vis_spans;
        req.gp.n_vis_spans       = n_vis_spans;
        req.gp.vis_image_spans   = (n_img_spans > 0u) ? vis_spans : NULL;
        req.gp.n_vis_image_spans = n_img_spans;
        req.gp.vis_video_spans   = (n_vid_spans > 0u) ? (vis_spans + n_img_spans) : NULL;
        req.gp.n_vis_video_spans = n_vid_spans;
    } else {
        n_prompt = encode_http_chat_ex(tok, &req, NULL, 0u, NULL, 0u, &prompt_ids);
        pthread_rwlock_unlock(&srv->eng_rwlock);
        tok = NULL;
    }

    for (uint32_t k = 0u; k < 8u; k++) free(vid_ts[k]);

    if (n_prompt <= 0 || !prompt_ids) {
        if (gen_locked) {
            q4_engine_ple_prefetch_clear(srv->eng);
            q4_adpf_hint_end_work(srv->adpf);
            pthread_mutex_unlock(&srv->gen_mu);
        }
        if (turn_held) q4_agent_pool_release_turn(srv->agent_pool, slot_id, false);
        free(vis_spans);
        for (uint32_t k = 0u; k < n_enc_img; k++) q4_vis_emb_free(&img_embs[k]);
        for (uint32_t k = 0u; k < n_enc_vid; k++) q4_vis_emb_free(&vid_embs[k]);
        free(prompt_ids);
        chat_req_free(&req);
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                           "Failed to encode chat messages (invalid role, tools schema, or tool_calls arguments)");
        return;
    }

    if (srv->v8_orch && prompt_ids && n_prompt > 0 && n_vis_spans == 0u) {
        /* Stage C (#183): Zero-loss Radix Prefix lookup & bounded PLD+ context ingest (text-only) */
        (void)q4_v8_orchestrator_radix_match(srv->v8_orch, prompt_ids, (uint32_t)n_prompt,
                                             NULL, 0u, NULL);
        (void)q4_v8_orchestrator_pld_ingest(srv->v8_orch, prompt_ids, (size_t)n_prompt,
                                            Q4_SPEC_TURBO_SRC_PROMPT, 0u);
    }

    if (!gen_locked) {
        q4_http_cancel_prewarm(srv);
        if (have_slot) {
            int trc = q4_agent_pool_acquire_turn(srv->agent_pool, slot_id, agent_prio);
            if (trc == Q4_AGENT_ERR_CANCELLED) {
                free(vis_spans);
                for (uint32_t k = 0u; k < n_enc_img; k++) q4_vis_emb_free(&img_embs[k]);
                for (uint32_t k = 0u; k < n_enc_vid; k++) q4_vis_emb_free(&vid_embs[k]);
                free(prompt_ids);
                chat_req_free(&req);
                send_http_err_json(fd, 409, "Conflict", "agent_cancelled", "Agent request cancelled");
                return;
            }
            if (trc == Q4_AGENT_OK) turn_held = true;
        }
        pthread_mutex_lock(&srv->gen_mu);
        if (atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng) {
            pthread_mutex_unlock(&srv->gen_mu);
            if (turn_held) q4_agent_pool_release_turn(srv->agent_pool, slot_id, false);
            free(vis_spans);
            for (uint32_t k = 0u; k < n_enc_img; k++) q4_vis_emb_free(&img_embs[k]);
            for (uint32_t k = 0u; k < n_enc_vid; k++) q4_vis_emb_free(&vid_embs[k]);
            free(prompt_ids);
            chat_req_free(&req);
            send_http_503_suspended(srv, fd);
            return;
        }
        tok = q4_engine_tokenizer(srv->eng);
        if (turn_held && have_slot && n_vis_spans == 0u) {
            (void)q4_agent_pool_switch_to_slot(srv->agent_pool, srv->eng, slot_id, NULL);
        }
        q4_engine_clear_abort(srv->eng);
        if (have_slot) q4_engine_agent_clear_cancel_slot(srv->eng, slot_id);
        /* Tandem wake (#72/#83): restore MAX turbo DCVS corner before active generation */
        q4_engine_touch_activity(srv->eng);
        q4_adpf_hint_begin_work(srv->adpf, q4_adpf_current_tid());
    }

    /* #643: L0 system-prompt boundary anchor for >=64-tok system (or tool-schema) blocks so
     * follow-up turns / Hermes tool loops / RSI rollouts with the SAME system prompt +
     * DIFFERENT user questions hit the RAM LRU automatically instead of cold-prefilling! */
    {
        uint32_t n_lead_sys = 0u;
        for (size_t i = 0u; i < req.n_msgs; i++) {
            const char *r = req.msgs[i].role ? req.msgs[i].role : "";
            if (strcmp(r, "system") == 0 || strcmp(r, "developer") == 0) {
                n_lead_sys++;
            } else {
                break;
            }
        }
        bool has_sys_tools = (req.n_tools > 0u && req.tool_choice != Q4_TOOL_CHOICE_NONE);
        if ((n_lead_sys > 0u || has_sys_tools) && n_prompt > 64) {
            int32_t im_start_id = tok ? q4_tok_special_id(tok, "<|im_start|>") : -1;
            if (im_start_id < 0) im_start_id = (int32_t)Q4_TOK_IM_START;
            /* Qwen4 chat template always emits 1 mandatory effort(+tools) system turn
             * followed by n_lead_sys explicit system/developer turns before user turns. */
            req.gp.system_anchor_pos = q4_prefix_find_system_boundary(
                prompt_ids, (uint32_t)n_prompt, im_start_id, 1u + n_lead_sys, 64u);
        }
    }
    const q4_hw_info_t *hw = q4_engine_hw_info(srv->eng);

    bool active_tools = (req.n_tools > 0u && req.tool_choice != Q4_TOOL_CHOICE_NONE);
    int32_t *forced_pt = NULL;
    if (active_tools && req.gp.think_effort != Q4_THINK_OFF &&
        (req.tool_choice == Q4_TOOL_CHOICE_REQUIRED || req.tool_choice == Q4_TOOL_CHOICE_FUNCTION)) {
        int32_t tc_open = q4_tok_special_id(tok, "<tool_call>");
        if (tc_open < 0) tc_open = (int32_t)Q4_TOK_TOOL_CALL_START;
        char pbuf[256];
        int pn = (req.tool_choice == Q4_TOOL_CHOICE_FUNCTION && req.forced_tool_name)
               ? snprintf(pbuf, sizeof(pbuf), "\n<function=%s>\n", req.forced_tool_name)
               : snprintf(pbuf, sizeof(pbuf), "\n");
        int32_t need = (pn > 0) ? q4_tok_encode(tok, pbuf, (size_t)pn, false, NULL, 0) : 0;
        forced_pt = (int32_t *)malloc((size_t)(1 + (need > 0 ? need : 0)) * sizeof(int32_t));
        if (forced_pt) {
            forced_pt[0] = tc_open;
            uint32_t nfpt = 1u;
            if (need > 0) {
                q4_tok_encode(tok, pbuf, (size_t)pn, false, forced_pt + 1, need);
                nfpt += (uint32_t)need;
            }
            req.gp.forced_post_think_ids = forced_pt;
            req.gp.n_forced_post_think   = nfpt;
        }
    }

    sse_cb_ctx_t sc;
    memset(&sc, 0, sizeof(sc));
    sc.fd                   = fd;
    sc.proto                = proto;
    sc.eng                  = srv->eng;
    sc.model                = srv->model_copy;
    sc.backend              = hw ? hw->backend : "cpu-ref";
    sc.tok                  = tok;
    sc.created              = (long)time(NULL);
    sc.ok                   = !q4_http_socket_peer_disconnected(fd);
    sc.peer_disconnected    = !sc.ok;
    sc.stream               = req.stream;
    sc.want_logprobs        = req.want_logprobs;
    sc.top_logprobs         = req.top_logprobs;
    sc.adpf                 = srv->adpf;
    sc.agent_pool           = have_slot ? srv->agent_pool : NULL;
    sc.agent_slot_id        = have_slot ? slot_id : Q4_AGENT_SLOT_INVALID;
    sc.anth_open_block_idx  = -1;
    sc.anth_open_block_kind = 0;
    if (req.want_logprobs) {
        req.gp.logprob_cb      = chat_logprob_cb;
        req.gp.logprob_cb_user = &sc;
    }
    uint64_t seq = atomic_fetch_add_explicit(&srv->req_seq, 1, memory_order_relaxed) + 1;
    sc.req_seq = seq;
    if (proto == PROTO_ANTHROPIC_MESSAGES) {
        snprintf(sc.id, sizeof(sc.id), "msg_q4_%llu", (unsigned long long)seq);
    } else if (proto == PROTO_OPENAI_RESPONSES) {
        snprintf(sc.id, sizeof(sc.id), "resp_q4_%llu", (unsigned long long)seq);
    } else {
        snprintf(sc.id, sizeof(sc.id), "chatcmpl-q4-%llu", (unsigned long long)seq);
    }

    q4_tool_detector_t *det = NULL;
    if (active_tools) {
        q4_tool_detector_cfg_t dcfg;
        q4_tool_detector_cfg_default(&dcfg);
        dcfg.tools               = req.tools;
        dcfg.n_tools             = req.n_tools;
        dcfg.stream_args         = req.stream; /* Incremental <=14 B holdback for SSE, call-atomic for non-stream */
        dcfg.token_id_anchored   = true;       /* Strict 248058/248059 boundaries */
        dcfg.parallel_tool_calls = req.parallel_tool_calls;
        int32_t to = q4_tok_special_id(tok, "<tool_call>");
        int32_t tc = q4_tok_special_id(tok, "</tool_call>");
        if (to >= 0) dcfg.tok_tool_open  = to;
        if (tc >= 0) dcfg.tok_tool_close = tc;
        dcfg.on_evt      = http_tool_evt_cb;
        dcfg.on_evt_user = &sc;
        det = q4_tool_detector_create(&dcfg);
        sc.tool_det = det;
    }

    if (req.stream && sc.ok) {
        char cors[512];
        cors[0] = '\0';
        (void)http_format_cors_hdrs(cors, sizeof(cors), false);
        char shdr[1024];
        int sn = snprintf(shdr, sizeof(shdr),
                          "HTTP/1.1 200 OK\r\n"
                          "Content-Type: text/event-stream; charset=utf-8\r\n"
                          "Cache-Control: no-cache\r\n"
                          "X-Accel-Buffering: no\r\n"
                          "%s"
                          "Connection: close\r\n\r\n",
                          cors);
        sc.ok = (sn > 0 && (size_t)sn < sizeof(shdr)) && send_all(fd, shdr, (size_t)sn);
        if (sc.ok && proto == PROTO_ANTHROPIC_MESSAGES) {
            char ms[384];
            int mn = snprintf(ms, sizeof(ms),
                              "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                              "\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\","
                              "\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                              "\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}",
                              sc.id, srv->model_copy, n_prompt);
            if (mn > 0) sse_send_event_json(&sc, "message_start", ms, (size_t)mn);
        } else if (sc.ok && proto == PROTO_OPENAI_RESPONSES) {
            char rc[384];
            int rn = snprintf(rc, sizeof(rc),
                              "{\"type\":\"response.created\",\"response\":{\"id\":\"%s\","
                              "\"object\":\"response\",\"created_at\":%ld,"
                              "\"status\":\"in_progress\",\"model\":\"%s\",\"output\":[]}}",
                              sc.id, sc.created, srv->model_copy);
            if (rn > 0) sse_send_event_json(&sc, "response.created", rc, (size_t)rn);
        }
    }

    if (det && sc.ok && req.gp.think_effort == Q4_THINK_OFF &&
        (req.tool_choice == Q4_TOOL_CHOICE_FUNCTION || req.tool_choice == Q4_TOOL_CHOICE_REQUIRED)) {
        q4_tool_detector_seed_prefill(det,
            (req.tool_choice == Q4_TOOL_CHOICE_FUNCTION) ? req.forced_tool_name : NULL);
    }

    uint32_t n_gen = 0;
    q4_turn_timings_t tm;
    memset(&tm, 0, sizeof(tm));
    q4_finish_reason_t fr = Q4_FINISH_ABORT;
    bool gen_still_locked = true;
    const uint32_t orig_max_tokens = (req.gp.max_tokens > 0) ? (uint32_t)req.gp.max_tokens : 512u;
    uint32_t cur_n_prompt = (uint32_t)n_prompt;
    int32_t *slice_out = (turn_held && have_slot && agent_prio != Q4_AGENT_PRIO_P0_USER_VOICE)
                       ? (int32_t *)malloc((size_t)orig_max_tokens * sizeof(int32_t))
                       : NULL;
    if (have_slot && srv->agent_pool) {
        (void)q4_agent_pool_set_prefix_lineage(srv->agent_pool, slot_id,
                                               q4_agent_hash_l0_prefix(prompt_ids, cur_n_prompt),
                                               0u, cur_n_prompt);
    }
    for (;;) {
        uint32_t rem_toks = (orig_max_tokens > n_gen) ? (orig_max_tokens - n_gen) : 0u;
        if (rem_toks == 0u) { fr = Q4_FINISH_LENGTH; break; }
        req.gp.max_tokens = rem_toks;
        sc.yielded_for_p0 = false;
        uint32_t slice_gen = 0u;
        q4_turn_timings_t slice_tm;
        memset(&slice_tm, 0, sizeof(slice_tm));
        if (sc.ok) {
            fr = q4_generate(srv->eng, prompt_ids, cur_n_prompt, &req.gp,
                             chat_token_cb, &sc, slice_out, &slice_gen, &slice_tm);
        }
        n_gen += slice_gen;
        tm = slice_tm;
        tm.gen_tokens          = n_gen;
        tm.visual_cache_hits   = req_vis_hits;
        tm.visual_cache_misses = req_vis_misses;
        if (!sc.yielded_for_p0 || !sc.ok || !turn_held || !have_slot ||
            fr != Q4_FINISH_ABORT || n_gen >= orig_max_tokens ||
            q4_agent_pool_is_cancelled(srv->agent_pool, slot_id) ||
            atomic_load_explicit(&srv->stop, memory_order_acquire) ||
            atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
            break;
        }
        /* #1431 P0 preemption yield: append generated tokens, export Q4State, yield runner to P0! */
        if (slice_out && slice_gen > 0u) {
            int32_t *grown = (int32_t *)realloc(prompt_ids, (size_t)(cur_n_prompt + slice_gen) * sizeof(int32_t));
            if (!grown) break;
            memcpy(grown + cur_n_prompt, slice_out, (size_t)slice_gen * sizeof(int32_t));
            prompt_ids    = grown;
            cur_n_prompt += slice_gen;
        }
        q4_prefix_state_t pre_snap;
        memset(&pre_snap, 0, sizeof(pre_snap));
        bool have_snap = (q4_engine_export_state(srv->eng, prompt_ids, cur_n_prompt, &pre_snap) == 0);
        (void)q4_agent_pool_mark_preempted(srv->agent_pool, slot_id, prompt_ids, cur_n_prompt,
                                           have_snap ? &pre_snap : NULL);
        turn_held = false;
        q4_adpf_hint_end_work(srv->adpf);
        pthread_mutex_unlock(&srv->gen_mu);
        gen_still_locked = false;

        int rrc = q4_agent_pool_acquire_turn(srv->agent_pool, slot_id, agent_prio);
        if (rrc != Q4_AGENT_OK) {
            fr = Q4_FINISH_ABORT;
            break;
        }
        turn_held = true;
        pthread_mutex_lock(&srv->gen_mu);
        gen_still_locked = true;
        if (atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng) {
            fr = Q4_FINISH_ABORT;
            break;
        }
        tok = q4_engine_tokenizer(srv->eng);
        sc.tok = tok;
        sc.eng = srv->eng;
        (void)q4_agent_pool_switch_to_slot(srv->agent_pool, srv->eng, slot_id, NULL);
        q4_engine_clear_abort(srv->eng);
        if (have_slot) q4_engine_agent_clear_cancel_slot(srv->eng, slot_id);
        q4_engine_touch_activity(srv->eng);
        q4_adpf_hint_begin_work(srv->adpf, q4_adpf_current_tid());
    }
    free(slice_out);
    const uint32_t end_pmode = (gen_still_locked && srv->eng) ? q4_engine_get_power_mode(srv->eng) : 0u;
    if (det) {
        q4_tool_detector_finish(det, fr == Q4_FINISH_LENGTH);
    }
    free(vis_spans);
    for (uint32_t k = 0u; k < n_enc_img; k++) q4_vis_emb_free(&img_embs[k]);
    for (uint32_t k = 0u; k < n_enc_vid; k++) q4_vis_emb_free(&vid_embs[k]);

    size_t n_tcalls = det ? q4_tool_detector_call_count(det) : 0u;
    const char *eff_finish = finish_str(fr);
    const bool stopped_for_tools = (n_tcalls > 0u &&
        (fr == Q4_FINISH_STOP ||
         (fr == Q4_FINISH_ABORT && det &&
          (q4_tool_detector_stopped_parallel(det) || q4_tool_detector_stopped_dup_loop(det)))));
    if (stopped_for_tools) {
        eff_finish = "tool_calls";
    }
    const char *anth_stop = stopped_for_tools ? "tool_use"
                          : ((fr == Q4_FINISH_LENGTH) ? "max_tokens" : "end_turn");

    /* #85: Engine-fault latch — a completion with n_prompt > 0 that returns 0 tokens on
     * Q4_FINISH_ERROR (dead DSP session after FastRPC failure) answers HTTP 500 engine_error
     * instead of an empty 200 completion, and latches engine_fault for /api/stats. */
    const bool is_engine_fault = (n_prompt > 0 && n_gen == 0u && fr == Q4_FINISH_ERROR &&
                                  !sc.peer_disconnected && !sc.yielded_for_p0 &&
                                  !atomic_load_explicit(&srv->stop, memory_order_acquire) &&
                                  !atomic_load_explicit(&srv->suspended, memory_order_acquire));
    if (is_engine_fault) {
        atomic_store_explicit(&srv->engine_fault, true, memory_order_release);
    } else if (srv->v8_orch && prompt_ids && cur_n_prompt > 0u && n_vis_spans == 0u &&
               !sc.peer_disconnected && fr != Q4_FINISH_ERROR && fr != Q4_FINISH_ABORT) {
        (void)q4_v8_orchestrator_radix_insert(srv->v8_orch, prompt_ids, NULL,
                                              cur_n_prompt, 0ULL, NULL);
    }

    if (is_engine_fault && sc.ok) {
        if (req.stream) {
            static const char k_sse_err[] =
                "data: {\"error\":{\"message\":\"Engine forward failed (0 tokens generated)\","
                "\"type\":\"engine_error\",\"code\":\"engine_error\"}}\n\ndata: [DONE]\n\n";
            (void)send_all(fd, k_sse_err, sizeof(k_sse_err) - 1u);
        } else {
            send_http_err_json(fd, 500, "Internal Server Error", "engine_error",
                               "Engine forward failed (0 tokens generated)");
        }
    } else if (req.stream && sc.ok) {
        if (proto == PROTO_ANTHROPIC_MESSAGES) {
            anth_close_open_block(&sc);
            if (sc.ok) {
                sbuf_t md = {0};
                char pfx[256];
                snprintf(pfx, sizeof(pfx),
                         "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\","
                         "\"stop_sequence\":null},\"usage\":{\"output_tokens\":%u},\"timings\":",
                         anth_stop, n_gen);
                sbuf_puts(&md, pfx);
                format_timings_json(&md, &tm, sc.backend, false, end_pmode);
                sbuf_puts(&md, "}");
                sse_send_event_json(&sc, "message_delta", md.data, md.len);
                sbuf_free(&md);
            }
            if (sc.ok) {
                const char *ms = "{\"type\":\"message_stop\"}";
                sse_send_event_json(&sc, "message_stop", ms, strlen(ms));
            }
        } else if (proto == PROTO_OPENAI_RESPONSES) {
            resp_close_open_items(&sc);
            if (sc.ok) {
                sbuf_t rc = {0};
                sbuf_puts(&rc, "{\"type\":\"response.completed\",\"response\":");
                append_responses_object_json(&rc, &sc, srv->model_copy, fr, det, n_tcalls,
                                             n_prompt, n_gen, &tm, end_pmode);
                sbuf_puts(&rc, "}");
                sse_send_event_json(&sc, "response.completed", rc.data, rc.len);
                sbuf_free(&rc);
            }
        } else {
            sbuf_t endb = {0};
            char tail[512];
            if (req.stream_include_usage) {
                /* #442: OpenAI stream_options.include_usage=true: finish chunk (usage:null)
                 * followed by a dedicated final usage chunk (choices:[]) right before [DONE]. */
                snprintf(tail, sizeof(tail),
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                         "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                         "\"delta\":{},\"finish_reason\":\"%s\"}],\"usage\":null,\"timings\":",
                         sc.id, sc.created, srv->model_copy, eff_finish);
                sbuf_puts(&endb, tail);
                format_timings_json(&endb, &tm, sc.backend, false, end_pmode);
                sbuf_puts(&endb, "}\n\n");
                char uchunk[384];
                snprintf(uchunk, sizeof(uchunk),
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                         "\"created\":%ld,\"model\":\"%s\",\"choices\":[],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%u,\"total_tokens\":%u}}\n\n"
                         "data: [DONE]\n\n",
                         sc.id, sc.created, srv->model_copy,
                         n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
                sbuf_puts(&endb, uchunk);
            } else {
                snprintf(tail, sizeof(tail),
                         "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\","
                         "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                         "\"delta\":{},\"finish_reason\":\"%s\"}],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%u,\"total_tokens\":%u},"
                         "\"timings\":",
                         sc.id, sc.created, srv->model_copy, eff_finish,
                         n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
                sbuf_puts(&endb, tail);
                format_timings_json(&endb, &tm, sc.backend, false, end_pmode);
                sbuf_puts(&endb, "}\n\ndata: [DONE]\n\n");
            }
            (void)send_all(fd, endb.data, endb.len);
            sbuf_free(&endb);
        }
    } else if (!req.stream && sc.ok) {
        if (proto == PROTO_ANTHROPIC_MESSAGES) {
            sbuf_t resp = {0};
            char head[256];
            snprintf(head, sizeof(head),
                     "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\","
                     "\"model\":\"%s\",\"content\":[",
                     sc.id, srv->model_copy);
            sbuf_puts(&resp, head);
            uint32_t bn = 0u;
            if (sc.acc_reason.len > 0u) {
                sbuf_puts(&resp, "{\"type\":\"thinking\",\"thinking\":");
                sbuf_json_str(&resp, sc.acc_reason.data, sc.acc_reason.len);
                sbuf_puts(&resp, "}");
                bn++;
            }
            if (sc.acc_content.len > 0u || (bn == 0u && n_tcalls == 0u)) {
                if (bn > 0u) sbuf_puts(&resp, ",");
                sbuf_puts(&resp, "{\"type\":\"text\",\"text\":");
                sbuf_json_str(&resp, sc.acc_content.data ? sc.acc_content.data : "", sc.acc_content.len);
                sbuf_puts(&resp, "}");
                bn++;
            }
            if (n_tcalls > 0u && det) {
                for (size_t ci = 0u; ci < n_tcalls; ci++) {
                    const q4_tool_call_item_t *it = q4_tool_detector_call(det, ci);
                    if (!it) continue;
                    if (bn > 0u) sbuf_puts(&resp, ",");
                    char cid[64];
                    snprintf(cid, sizeof(cid), "toolu_q4_%llu_%u",
                             (unsigned long long)seq, it->tool_index);
                    sbuf_puts(&resp, "{\"type\":\"tool_use\",\"id\":\"");
                    sbuf_puts(&resp, cid);
                    sbuf_puts(&resp, "\",\"name\":");
                    sbuf_json_str(&resp, it->name ? it->name : "", it->name ? strlen(it->name) : 0u);
                    sbuf_puts(&resp, ",\"input\":");
                    const char *aj = (it->arguments_json && it->arguments_json[0] == '{')
                                   ? it->arguments_json : "{}";
                    sbuf_puts(&resp, aj);
                    sbuf_puts(&resp, "}");
                    bn++;
                }
            }
            char tail[256];
            snprintf(tail, sizeof(tail),
                     "],\"stop_reason\":\"%s\",\"stop_sequence\":null,"
                     "\"usage\":{\"input_tokens\":%d,\"output_tokens\":%u},\"timings\":",
                     anth_stop, n_prompt, n_gen);
            sbuf_puts(&resp, tail);
            format_timings_json(&resp, &tm, sc.backend, false, end_pmode);
            sbuf_puts(&resp, "}");
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", resp.data, resp.len);
            sbuf_free(&resp);
        } else if (proto == PROTO_OPENAI_RESPONSES) {
            sbuf_t resp = {0};
            append_responses_object_json(&resp, &sc, srv->model_copy, fr, det, n_tcalls,
                                         n_prompt, n_gen, &tm, end_pmode);
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", resp.data, resp.len);
            sbuf_free(&resp);
        } else {
            sbuf_t resp = {0};
            char head[320];
            snprintf(head, sizeof(head),
                     "{\"id\":\"%s\",\"object\":\"chat.completion\","
                     "\"created\":%ld,\"model\":\"%s\",\"choices\":[{\"index\":0,"
                     "\"message\":{\"role\":\"assistant\",\"content\":",
                     sc.id, sc.created, srv->model_copy);
            sbuf_puts(&resp, head);
            if (n_tcalls > 0u && sc.acc_content.len == 0u) {
                sbuf_puts(&resp, "null");
            } else {
                sbuf_json_str(&resp, sc.acc_content.data ? sc.acc_content.data : "", sc.acc_content.len);
            }
            if (sc.acc_reason.len > 0) {
                sbuf_puts(&resp, ",\"reasoning_content\":");
                sbuf_json_str(&resp, sc.acc_reason.data, sc.acc_reason.len);
            }
            if (n_tcalls > 0u && det) {
                sbuf_puts(&resp, ",\"tool_calls\":[");
                for (size_t ci = 0; ci < n_tcalls; ci++) {
                    const q4_tool_call_item_t *it = q4_tool_detector_call(det, ci);
                    char cid[64];
                    snprintf(cid, sizeof(cid), "call_q4_%llu_%u",
                             (unsigned long long)seq, it->tool_index);
                    if (ci > 0) sbuf_puts(&resp, ",");
                    sbuf_puts(&resp, "{\"id\":\"");
                    sbuf_puts(&resp, cid);
                    sbuf_puts(&resp, "\",\"type\":\"function\",\"function\":{\"name\":");
                    sbuf_json_str(&resp, it->name ? it->name : "", it->name ? strlen(it->name) : 0);
                    sbuf_puts(&resp, ",\"arguments\":");
                    sbuf_json_str(&resp, it->arguments_json ? it->arguments_json : "{}",
                                  it->arguments_json ? strlen(it->arguments_json) : 2);
                    sbuf_puts(&resp, "}}");
                }
                sbuf_puts(&resp, "]");
            }
            if (req.want_logprobs) {
                sbuf_puts(&resp, "},\"logprobs\":{\"content\":[");
                if (sc.acc_logprobs.data && sc.acc_logprobs.len > 0u) {
                    sbuf_append(&resp, sc.acc_logprobs.data, sc.acc_logprobs.len);
                }
                sbuf_puts(&resp, "]}");
                char tail[256];
                snprintf(tail, sizeof(tail),
                         ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
                         "\"completion_tokens\":%u,\"total_tokens\":%u},\"timings\":",
                         eff_finish, n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
                sbuf_puts(&resp, tail);
            } else {
                char tail[256];
                snprintf(tail, sizeof(tail),
                         "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,"
                         "\"completion_tokens\":%u,\"total_tokens\":%u},\"timings\":",
                         eff_finish, n_prompt, n_gen, (uint32_t)n_prompt + n_gen);
                sbuf_puts(&resp, tail);
            }
            format_timings_json(&resp, &tm, sc.backend, false, end_pmode);
            sbuf_puts(&resp, "}");
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", resp.data, resp.len);
            sbuf_free(&resp);
        }
    }

    if (gen_still_locked) {
        if (srv->eng && sc.peer_disconnected) {
            if (have_slot) q4_engine_agent_clear_cancel_slot(srv->eng, slot_id);
            q4_engine_clear_abort(srv->eng);
        }
        if (turn_held && have_slot && srv->agent_pool) {
            bool keep_hot = false;
            if (!sc.peer_disconnected && has_agent_hdr && srv->eng && n_vis_spans == 0u) {
                q4_agent_pool_stats_t ps;
                q4_agent_pool_get_stats(srv->agent_pool, &ps);
                if (ps.active_slots >= 2u) {
                    q4_prefix_state_t end_snap;
                    memset(&end_snap, 0, sizeof(end_snap));
                    if (q4_engine_export_state(srv->eng, prompt_ids, cur_n_prompt, &end_snap) == 0) {
                        if (q4_agent_pool_save_slot_state(srv->agent_pool, slot_id,
                                                          prompt_ids, cur_n_prompt,
                                                          &end_snap) == Q4_AGENT_OK) {
                            keep_hot = true;
                        }
                    }
                }
            }
            (void)q4_agent_pool_release_turn(srv->agent_pool, slot_id, keep_hot);
        }
        if (srv->eng) q4_engine_touch_activity(srv->eng);
        q4_adpf_hint_end_work(srv->adpf);
        pthread_mutex_unlock(&srv->gen_mu);
    } else if (turn_held && have_slot && srv->agent_pool) {
        (void)q4_agent_pool_release_turn(srv->agent_pool, slot_id, false);
    }
    q4_tool_detector_destroy(det);
    free(forced_pt);
    sbuf_free(&sc.resp_cur_fc_args);
    sbuf_free(&sc.acc_reason);
    sbuf_free(&sc.acc_content);
    sbuf_free(&sc.acc_logprobs);
    free(prompt_ids);
    chat_req_free(&req);
}

/* ---- Wave-15B (v1.0.0): RAM-Only POST /api/prewarm ---- */
typedef struct prewarm_req {
    chat_req_t chat;
    char      *draft_text;
    char      *prompt_text;
    char       priority[16]; /* "typing" (def) | "idle" | "explicit" */
    bool       is_typing;
} prewarm_req_t;

static void prewarm_req_free(prewarm_req_t *pr) {
    if (!pr) return;
    chat_req_free(&pr->chat);
    free(pr->draft_text);
    free(pr->prompt_text);
    memset(pr, 0, sizeof(*pr));
}

static bool parse_prewarm_req(const char *body, size_t len,
                              const q4_http_config_t *hcfg,
                              prewarm_req_t *pr) {
    memset(pr, 0, sizeof(*pr));
    snprintf(pr->priority, sizeof(pr->priority), "typing");
    pr->is_typing = true;

    if (!j_validate_json_doc(body, len)) return false;

    /* First reuse parse_chat_req to parse messages/tools/thinking controls if present */
    (void)parse_chat_req(body, len, hcfg, &pr->chat);

    /* Extract prewarm-specific fields: draft_text, prompt, priority */
    jcur_t c = { body, body + len };
    j_ws(&c);
    if (c.p >= c.end || *c.p != '{') return false;
    c.p++;
    while (c.p < c.end) {
        j_ws(&c);
        if (c.p < c.end && *c.p == '}') { c.p++; break; }
        char *key = j_parse_string(&c);
        if (!key) return false;
        j_ws(&c);
        if (c.p >= c.end || *c.p != ':') { free(key); return false; }
        c.p++;
        j_ws(&c);
        if (strcmp(key, "draft_text") == 0) {
            free(pr->draft_text);
            pr->draft_text = j_parse_string(&c);
            if (!pr->draft_text) j_skip_value(&c, 1);
        } else if (strcmp(key, "prompt") == 0) {
            free(pr->prompt_text);
            pr->prompt_text = j_parse_string(&c);
            if (!pr->prompt_text) j_skip_value(&c, 1);
        } else if (strcmp(key, "priority") == 0) {
            char *pv = j_parse_string(&c);
            if (pv) {
                snprintf(pr->priority, sizeof(pr->priority), "%s", pv);
                pr->is_typing = (strcmp(pv, "typing") == 0);
                free(pv);
            } else {
                j_skip_value(&c, 1);
            }
        } else {
            if (!j_skip_value(&c, 1)) { free(key); return false; }
        }
        free(key);
        j_ws(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }

    const char *extra_user = (pr->draft_text && pr->draft_text[0]) ? pr->draft_text
                           : ((pr->prompt_text && pr->prompt_text[0]) ? pr->prompt_text : NULL);
    if (extra_user) {
        owned_msg_t *nm = (owned_msg_t *)realloc(pr->chat.msgs, (pr->chat.n_msgs + 1u) * sizeof(owned_msg_t));
        if (!nm) return false;
        pr->chat.msgs = nm;
        owned_msg_t *m = &pr->chat.msgs[pr->chat.n_msgs++];
        memset(m, 0, sizeof(*m));
        m->role    = strdup("user");
        m->content = strdup(extra_user);
        if (!m->role || !m->content) return false;
    }
    return pr->chat.n_msgs > 0u && !pr->chat.img_error;
}

typedef struct prewarm_import_ctx {
    q4_engine_t   *eng;
    const int32_t *prompt_ids;
} prewarm_import_ctx_t;

static int prewarm_import_visit_cb(void *user,
                                   const q4_prefix_state_t *st,
                                   uint32_t matched_len,
                                   uint8_t anchor_kind,
                                   bool from_ram) {
    (void)anchor_kind;
    (void)from_ram;
    prewarm_import_ctx_t *ctx = (prewarm_import_ctx_t *)user;
    if (!ctx || !ctx->eng || !st) return -1;
    int rc = q4_engine_import_state(ctx->eng, st);
    if (rc == 0 && ctx->prompt_ids && matched_len > 0u) {
        q4_engine_sync_live_hist(ctx->eng, ctx->prompt_ids, matched_len);
    }
    return rc;
}

static int32_t encode_prewarm_tokens(q4_tokenizer_t *tok, const chat_req_t *req, int32_t **out_ids) {
    *out_ids = NULL;
    q4_chat_msg_ex_t *cmsgs = (q4_chat_msg_ex_t *)calloc(req->n_msgs, sizeof(q4_chat_msg_ex_t));
    if (!cmsgs) return -1;
    for (size_t i = 0u; i < req->n_msgs; i++) {
        cmsgs[i].role              = req->msgs[i].role ? req->msgs[i].role : "user";
        cmsgs[i].content           = req->msgs[i].content;
        cmsgs[i].reasoning_content = req->msgs[i].reasoning;
        cmsgs[i].tool_call_id      = req->msgs[i].tool_call_id;
    }
    q4_chat_encode_opts_t eopts;
    q4_chat_encode_opts_default(&eopts);
    eopts.has_reasoning_effort  = true;
    eopts.reasoning_effort      = req->gp.think_effort;
    eopts.preserve_thinking     = req->preserve_thinking;
    eopts.add_generation_prompt = false;
    eopts.reorder_tool_results  = true;
    eopts.tools                 = req->tools;
    eopts.n_tools               = req->n_tools;
    eopts.tool_choice           = req->tool_choice;
    eopts.forced_tool_name      = req->forced_tool_name;
    int32_t np = q4_tok_encode_chat_ex(tok, cmsgs, req->n_msgs, &eopts, out_ids);
    free(cmsgs);
    return np;
}

static void handle_prewarm(q4_http_server_t *srv, int fd, const char *body, size_t blen) {
    atomic_fetch_add_explicit(&srv->pw_requests, 1ULL, memory_order_relaxed);
    if (atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
        send_http_503_suspended(srv, fd);
        return;
    }
    const uint64_t t0 = q4_now_ns();

    prewarm_req_t pr;
    if (!parse_prewarm_req(body, blen, &srv->cfg, &pr)) {
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                           "Invalid JSON or missing messages/draft_text/prompt");
        prewarm_req_free(&pr);
        return;
    }

    if (pr.chat.n_images > 0u || pr.chat.n_videos > 0u) {
        const char *sk = "{\"status\":\"skipped\",\"reason\":\"multimodal\",\"warmed_tokens\":0,\"disk_bytes_written\":0}";
        send_http_resp(fd, 200, "OK", "application/json", sk, strlen(sk));
        prewarm_req_free(&pr);
        return;
    }

    /* Thermal & memory guards for background typing prewarm (never warm under thermal/memory pressure!) */
    if (pr.is_typing) {
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        bool susp_now = atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng;
        int therm_st = susp_now ? 0 : q4_engine_get_thermal_status(srv->eng);
        pthread_rwlock_unlock(&srv->eng_rwlock);
        if (susp_now) {
            send_http_503_suspended(srv, fd);
            prewarm_req_free(&pr);
            return;
        }
        if (therm_st >= 2) {
            atomic_fetch_add_explicit(&srv->pw_skipped_thermal, 1ULL, memory_order_relaxed);
            const char *sk = "{\"status\":\"skipped\",\"reason\":\"thermal\",\"warmed_tokens\":0,\"disk_bytes_written\":0}";
            send_http_resp(fd, 202, "Accepted", "application/json", sk, strlen(sk));
            prewarm_req_free(&pr);
            return;
        }
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        if (si.mem_avail_mb > 0.0 && si.mem_avail_mb < 1024.0) {
            atomic_fetch_add_explicit(&srv->pw_skipped_mem, 1ULL, memory_order_relaxed);
            const char *sk = "{\"status\":\"skipped\",\"reason\":\"low_memory\",\"warmed_tokens\":0,\"disk_bytes_written\":0}";
            send_http_resp(fd, 202, "Accepted", "application/json", sk, strlen(sk));
            prewarm_req_free(&pr);
            return;
        }
    }

    const uint64_t my_cancel = atomic_load_explicit(&srv->prewarm_cancel_seq, memory_order_acquire);

    /* Non-blocking trylock: 0 contention if real chat generation owns gen_mu! */
    if (pthread_mutex_trylock(&srv->gen_mu) != 0) {
        if (atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
            send_http_503_suspended(srv, fd);
            prewarm_req_free(&pr);
            return;
        }
        atomic_fetch_add_explicit(&srv->pw_skipped_busy, 1ULL, memory_order_relaxed);
        const char *busy_j = "{\"status\":\"busy\",\"skipped\":true,\"warmed_tokens\":0,\"disk_bytes_written\":0}";
        send_http_resp(fd, 202, "Accepted", "application/json", busy_j, strlen(busy_j));
        prewarm_req_free(&pr);
        return;
    }

    if (atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng) {
        pthread_mutex_unlock(&srv->gen_mu);
        send_http_503_suspended(srv, fd);
        prewarm_req_free(&pr);
        return;
    }

    if (atomic_load_explicit(&srv->prewarm_cancel_seq, memory_order_acquire) != my_cancel ||
        atomic_load_explicit(&srv->stop, memory_order_acquire)) {
        pthread_mutex_unlock(&srv->gen_mu);
        atomic_fetch_add_explicit(&srv->pw_cancelled, 1ULL, memory_order_relaxed);
        const char *cj = "{\"status\":\"cancelled\",\"warmed_tokens\":0,\"disk_bytes_written\":0}";
        send_http_resp(fd, 202, "Accepted", "application/json", cj, strlen(cj));
        prewarm_req_free(&pr);
        return;
    }

    atomic_store_explicit(&srv->prewarm_active, true, memory_order_release);
    http_touch_activity(srv);
    q4_engine_clear_abort(srv->eng);
    q4_engine_touch_activity(srv->eng);

    q4_tokenizer_t *tok = q4_engine_tokenizer(srv->eng);
    int32_t *prompt_ids = NULL;
    int32_t raw_n = encode_prewarm_tokens(tok, &pr.chat, &prompt_ids);

    uint32_t target_len  = 0u;
    uint32_t matched_len = 0u;
    uint32_t warmed_toks = 0u;
    uint32_t slices      = 0u;
    bool     cancelled   = false;
    bool     already     = false;
    const char *skip_reason = NULL;

    if (raw_n <= 0 || !prompt_ids) {
        skip_reason = "encode_failed";
    } else if (q4_prefix_tokens_have_visual_pad(prompt_ids, (uint32_t)raw_n)) {
        skip_reason = "visual_pad";
    } else {
        uint32_t open_n = (uint32_t)raw_n;
        /* For typing priority on an in-progress user turn, strip the template's closing
         * <|im_end|>\n BEFORE dropping the trailing 2 potentially partial BPE tokens! */
        const char *last_role = pr.chat.msgs[pr.chat.n_msgs - 1u].role;
        if (pr.is_typing && last_role && strcmp(last_role, "user") == 0 && open_n >= 2u) {
            int32_t im_end_id = tok ? q4_tok_special_id(tok, "<|im_end|>") : -1;
            if (im_end_id < 0) im_end_id = (int32_t)Q4_TOK_IM_END;
            if (prompt_ids[open_n - 2u] == im_end_id) {
                open_n -= 2u;
            }
        }
        target_len = q4_http_prewarm_target_len(open_n, pr.is_typing);
        uint32_t max_ctx = q4_engine_max_context(srv->eng);
        if (max_ctx > 1u && target_len > max_ctx - 1u) {
            target_len = max_ctx - 1u;
        }
        if (target_len == 0u) {
            skip_reason = "too_short";
        } else {
            q4_prefix_cache_t *pc = q4_engine_ensure_ram_prefix_cache(srv->eng);
            if (!pc) {
                skip_reason = "no_cache";
            } else if (q4_prefix_cache_has_exact(pc, prompt_ids, target_len)) {
                matched_len = target_len;
                already = true;
            } else {
                const q4_hw_info_t *hw = q4_engine_hw_info(srv->eng);
                const bool cap_df2 = (hw != NULL && hw->has_dflash2);
                const uint32_t pc_peek = q4_prefix_cache_peek_best_len(pc, prompt_ids, target_len, target_len);
                const uint32_t live_len = (q4_engine_kv_pos(srv->eng) >= pc_peek)
                    ? q4_engine_try_reuse_live_prefix(
                          srv->eng, prompt_ids, target_len, target_len, cap_df2, false, 0u)
                    : 0u;
                if (live_len > 0u && live_len >= pc_peek) {
                    matched_len = live_len;
                    (void)q4_prefix_cache_note_live_hit(pc, prompt_ids, live_len);
                } else {
                    prewarm_import_ctx_t pctx;
                    pctx.eng        = srv->eng;
                    pctx.prompt_ids = prompt_ids;
                    uint32_t mlen = 0u;
                    int lrc = q4_prefix_cache_load_best_cb(pc, prompt_ids, target_len, target_len,
                                                           prewarm_import_visit_cb, &pctx,
                                                           &mlen, NULL, NULL);
                    if (lrc == 1 && mlen > 0u && mlen <= target_len) {
                        matched_len = mlen;
                    } else {
                        q4_engine_reset_kv(srv->eng);
                        matched_len = 0u;
                    }
                }

                uint32_t pos = matched_len;
                const uint32_t pw_coarse_pos = q4_prefix_plan_coarse_anchor(
                    target_len, q4_prefix_cache_get_coarse_stride(pc));
                bool pw_coarse_saved = (pw_coarse_pos == 0u || pos >= pw_coarse_pos ||
                                        q4_prefix_cache_has_exact(pc, prompt_ids, pw_coarse_pos));
                if (!pr.is_typing && pos < target_len && (target_len - pos) >= 128u &&
                    q4_engine_supports_two_pass(srv->eng)) {
                    if (!pw_coarse_saved && pw_coarse_pos > pos && (pw_coarse_pos - pos) >= 128u) {
                        if (q4_engine_prefill_two_pass_ex(srv->eng, prompt_ids + pos, pw_coarse_pos - pos, pos,
                                                          prompt_ids, 0u, false, cap_df2, NULL) != 0) {
                            cancelled = true;
                        } else {
                            pos = pw_coarse_pos;
                            slices++;
                            q4_prefix_state_t cst;
                            if (q4_engine_export_state(srv->eng, prompt_ids, pos, &cst) == 0) {
                                (void)q4_prefix_cache_save_move_ram_only(pc, prompt_ids, pos,
                                                                         Q4_PC_ANCHOR_COARSE, &cst);
                            }
                            pw_coarse_saved = true;
                        }
                    }
                    if (!cancelled && pos < target_len && (target_len - pos) >= 128u) {
                        if (q4_engine_prefill_two_pass_ex(srv->eng, prompt_ids + pos, target_len - pos, pos,
                                                          prompt_ids, 0u, false, cap_df2, NULL) != 0) {
                            cancelled = true;
                        } else {
                            pos = target_len;
                            slices++;
                        }
                    }
                }
                uint32_t pw_ck = q4_engine_prefill_chunk(srv->eng);
                if (pw_ck < 32u) pw_ck = 32u;
                if (pw_ck > Q4_LIVE_MAX_BATCH_K) pw_ck = Q4_LIVE_MAX_BATCH_K;
                if (pr.is_typing && pw_ck > 64u) pw_ck = 64u;
                while (!cancelled && pos < target_len) {
                    if (atomic_load_explicit(&srv->prewarm_cancel_seq, memory_order_acquire) != my_cancel ||
                        atomic_load_explicit(&srv->stop, memory_order_acquire) ||
                        q4_engine_abort_requested(srv->eng)) {
                        cancelled = true;
                        break;
                    }
                    uint32_t step = target_len - pos;
                    if (step > pw_ck) step = pw_ck;
                    if (!pw_coarse_saved && pw_coarse_pos > pos && pos + step > pw_coarse_pos) {
                        step = pw_coarse_pos - pos;
                    }
                    if (q4_engine_forward(srv->eng, prompt_ids + pos, step, pos,
                                          prompt_ids, (size_t)(pos + step),
                                          false, cap_df2, NULL) != 0) {
                        cancelled = true;
                        break;
                    }
                    if (cap_df2) {
                        (void)q4_engine_dflash2_ingest(srv->eng, step, pos);
                    }
                    pos += step;
                    slices++;
                    if (!pw_coarse_saved && pos == pw_coarse_pos) {
                        q4_prefix_state_t cst;
                        if (q4_engine_export_state(srv->eng, prompt_ids, pos, &cst) == 0) {
                            (void)q4_prefix_cache_save_move_ram_only(pc, prompt_ids, pos,
                                                                     Q4_PC_ANCHOR_COARSE, &cst);
                        }
                        pw_coarse_saved = true;
                    }
                }
                warmed_toks = (pos > matched_len) ? (pos - matched_len) : 0u;

                /* Save strictly into L1 RAM LRU ONLY (0 B UFS flash wear!) when completed */
                if (!cancelled && pos == target_len) {
                    q4_prefix_state_t st;
                    if (q4_engine_export_state(srv->eng, prompt_ids, target_len, &st) == 0) {
                        (void)q4_prefix_cache_save_move_ram_only(pc, prompt_ids, target_len,
                                                                 Q4_PC_ANCHOR_EXACT, &st);
                    }
                }
            }
        }
    }

    atomic_store_explicit(&srv->prewarm_active, false, memory_order_release);
    http_touch_activity(srv);
    q4_engine_clear_abort(srv->eng);
    pthread_mutex_unlock(&srv->gen_mu);
    if (srv->cfg.idle_power_ms > 0u) http_wake_select(srv);

    if (cancelled) {
        atomic_fetch_add_explicit(&srv->pw_cancelled, 1ULL, memory_order_relaxed);
    } else if (!skip_reason) {
        atomic_fetch_add_explicit(&srv->pw_completed, 1ULL, memory_order_relaxed);
    }
    if (warmed_toks > 0u) {
        atomic_fetch_add_explicit(&srv->pw_warmed_tokens, (uint64_t)warmed_toks, memory_order_relaxed);
    }

    const double elapsed_ms = (double)(q4_now_ns() - t0) * 1e-6;
    char jresp[512];
    const char *status_s = cancelled ? "cancelled"
                         : (skip_reason ? "skipped"
                         : (already ? "already_cached" : "ok"));
    snprintf(jresp, sizeof(jresp),
             "{\"status\":\"%s\",\"priority\":\"%s\",\"reason\":\"%s\","
             "\"raw_tokens\":%d,\"target_tokens\":%u,\"matched_tokens\":%u,"
             "\"warmed_tokens\":%u,\"slices\":%u,\"disk_bytes_written\":0,"
             "\"elapsed_ms\":%.2f}",
             status_s, pr.priority, skip_reason ? skip_reason : "",
             raw_n > 0 ? raw_n : 0, target_len, matched_len,
             warmed_toks, slices, elapsed_ms);
    send_http_resp(fd, cancelled ? 202 : 200, cancelled ? "Accepted" : "OK",
                   "application/json", jresp, strlen(jresp));

    free(prompt_ids);
    prewarm_req_free(&pr);
}

typedef struct conn_arg {
    q4_http_server_t *srv;
    int fd;
} conn_arg_t;

static bool ct_api_key_eq(const char *got, size_t got_len, const char *expected, size_t elen) {
    volatile unsigned char diff = (got_len != elen) ? 1u : 0u;
    for (size_t i = 0u; i < elen; i++) {
        unsigned char gc = (i < got_len) ? (unsigned char)got[i] : 0u;
        diff |= (unsigned char)(gc ^ (unsigned char)expected[i]);
    }
    return (diff == 0u);
}

static bool check_bearer_auth(const char *hdr_start, const char *hdr_end, const char *expected_key) {
    /* #442/#1469: When no --api-key is configured, accept any optional Authorization/x-api-key header. */
    if (!expected_key || !expected_key[0]) return true;
    if (!hdr_start || !hdr_end || hdr_end < hdr_start) return false;
    const size_t elen = strlen(expected_key);
    const char *h = hdr_start;
    while (h < hdr_end) {
        const char *nl = (const char *)memmem(h, (size_t)(hdr_end - h), "\r\n", 2u);
        const char *line_end = (nl && nl <= hdr_end) ? nl : hdr_end;
        const size_t llen = (size_t)(line_end - h);
        if (llen >= 14u && strncasecmp(h, "Authorization:", 14) == 0) {
            const char *v = h + 14;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            if ((size_t)(line_end - v) >= 7u && strncasecmp(v, "Bearer ", 7) == 0) {
                v += 7;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                const char *ve = line_end;
                while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t' || ve[-1] == '\r' || ve[-1] == '\n')) ve--;
                if (ct_api_key_eq(v, (size_t)(ve - v), expected_key, elen)) return true;
            }
        } else if (llen >= 10u && strncasecmp(h, "x-api-key:", 10) == 0) {
            const char *v = h + 10;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t' || ve[-1] == '\r' || ve[-1] == '\n')) ve--;
            if (ct_api_key_eq(v, (size_t)(ve - v), expected_key, elen)) return true;
        }
        if (!nl || nl >= hdr_end) break;
        h = nl + 2;
    }
    return false;
}

static void send_http_401(int fd) {
    const char *body =
        "{\"error\":{\"message\":\"Invalid or missing API key\","
        "\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}";
    char cors[512];
    cors[0] = '\0';
    (void)http_format_cors_hdrs(cors, sizeof(cors), false);
    char hdr[1024];
    int hn = snprintf(hdr, sizeof(hdr),
                      "HTTP/1.1 401 Unauthorized\r\n"
                      "Content-Type: application/json\r\n"
                      "WWW-Authenticate: Bearer\r\n"
                      "Content-Length: %zu\r\n"
                      "%s"
                      "Connection: close\r\n\r\n",
                      strlen(body), cors);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) (void)send_all(fd, hdr, (size_t)hn);
    (void)send_all(fd, body, strlen(body));
}

/* #84/#90/#103: Validate Host header (DNS-rebinding defense) and Origin header (CORS allowlist).
 * Returns 0 if allowed, 400 on malformed/missing Host, or 403 on untrusted Host/Origin. */
static bool http_host_name_allowed(const q4_http_server_t *srv, const char *host, size_t hlen) {
    if (!host || hlen == 0u || hlen >= 256u) return false;
    char hbuf[256];
    memcpy(hbuf, host, hlen);
    hbuf[hlen] = '\0';

    /* Strip optional :port (handling IPv6 [::1]:port properly) */
    char *hostname = hbuf;
    if (hbuf[0] == '[') {
        char *rb = strchr(hbuf, ']');
        if (!rb) return false;
        if (rb[1] == ':') {
            const char *pp = rb + 2;
            if (!*pp) return false;
            for (; *pp; pp++) if (!isdigit((unsigned char)*pp)) return false;
            rb[1] = '\0';
        } else if (rb[1] != '\0') {
            return false;
        }
    } else {
        char *col = strchr(hbuf, ':');
        if (col) {
            const char *pp = col + 1;
            if (!*pp) return false;
            for (; *pp; pp++) if (!isdigit((unsigned char)*pp)) return false;
            *col = '\0';
        }
    }

    if (strcasecmp(hostname, "localhost") == 0 ||
        strcmp(hostname, "127.0.0.1") == 0 ||
        strcmp(hostname, "[::1]") == 0 ||
        strcmp(hostname, "::1") == 0) {
        return true;
    }
    if (srv && srv->host_copy[0]) {
        if (strcasecmp(hostname, srv->host_copy) == 0) return true;
        if (strcmp(srv->host_copy, "0.0.0.0") == 0) {
            /* Bound to all LAN interfaces: accept direct IPv4/IPv6 literals, never arbitrary DNS names. */
            struct in_addr a4;
            if (inet_pton(AF_INET, hostname, &a4) == 1) return true;
            if (hostname[0] == '[') {
                size_t l = strlen(hostname);
                if (l > 2u && hostname[l - 1u] == ']') {
                    char v6[128];
                    if (l - 2u < sizeof(v6)) {
                        memcpy(v6, hostname + 1, l - 2u);
                        v6[l - 2u] = '\0';
                        struct in6_addr a6;
                        if (inet_pton(AF_INET6, v6, &a6) == 1) return true;
                    }
                }
            }
        }
    }
    return false;
}

static bool http_origin_allowed(const q4_http_server_t *srv, const char *orig, size_t olen) {
    if (!orig || olen == 0u || olen >= 256u) return false;
    for (size_t i = 0u; i < olen; i++) {
        if ((unsigned char)orig[i] < 0x20u || orig[i] == '\r' || orig[i] == '\n') return false;
    }
    /* Check explicit opt-in HARMONY_CORS_ORIGINS comma-separated allowlist (never '*') */
    const char *env_cors = getenv("HARMONY_CORS_ORIGINS");
    if (env_cors && env_cors[0]) {
        const char *p = env_cors;
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == ',') p++;
            const char *s = p;
            while (*p && *p != ',') p++;
            const char *e = p;
            while (e > s && (e[-1] == ' ' || e[-1] == '\t')) e--;
            size_t el = (size_t)(e - s);
            if (el > 0u && !(el == 1u && s[0] == '*') &&
                el == olen && strncasecmp(s, orig, el) == 0) {
                return true;
            }
        }
    }
    /* Allow same-host loopback / configured bind IP origins with http:// scheme */
    if (olen <= 7u || strncasecmp(orig, "http://", 7) != 0) return false;
    const char *hostpart = orig + 7u;
    size_t hlen = olen - 7u;
    if (memchr(hostpart, '/', hlen) != NULL || memchr(hostpart, '@', hlen) != NULL) return false;
    return http_host_name_allowed(srv, hostpart, hlen);
}

static int http_validate_host_and_origin(const q4_http_server_t *srv,
                                         const char *hdr_start, const char *hdr_end,
                                         char *cors_out, size_t cors_cap) {
    if (cors_out && cors_cap > 0u) cors_out[0] = '\0';
    int host_cnt = 0, orig_cnt = 0;
    const char *host_v = NULL; size_t host_l = 0u;
    const char *orig_v = NULL; size_t orig_l = 0u;

    /* Skip request line */
    const char *h = (const char *)memmem(hdr_start, (size_t)(hdr_end - hdr_start), "\r\n", 2u);
    if (!h) return 400;
    h += 2u;

    while (h < hdr_end) {
        const char *nl = (const char *)memmem(h, (size_t)(hdr_end - h), "\r\n", 2u);
        const char *line_end = nl ? nl : hdr_end;
        size_t llen = (size_t)(line_end - h);
        if (llen >= 5u && strncasecmp(h, "Host:", 5) == 0) {
            const char *v = h + 5;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            host_cnt++;
            host_v = v;
            host_l = (size_t)(ve - v);
        } else if (llen >= 7u && strncasecmp(h, "Origin:", 7) == 0) {
            const char *v = h + 7;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            orig_cnt++;
            orig_v = v;
            orig_l = (size_t)(ve - v);
        }
        if (!nl) break;
        h = nl + 2u;
    }

    if (host_cnt != 1 || host_l == 0u) return 400;
    if (!http_host_name_allowed(srv, host_v, host_l)) return 403;
    if (orig_cnt > 1) return 403;
    if (orig_cnt == 1) {
        if (!http_origin_allowed(srv, orig_v, orig_l)) return 403;
        if (cors_out && cors_cap > orig_l) {
            memcpy(cors_out, orig_v, orig_l);
            cors_out[orig_l] = '\0';
        }
    }
    return 0;
}

/* Incremental RFC 9112 Transfer-Encoding: chunked state machine (#103):
 * handles arbitrary chunk extensions (0;ext=1), trailers, and embedded \r\n0\r\n\r\n inside data. */
typedef enum {
    CHK_SIZE_LINE = 0,
    CHK_DATA      = 1,
    CHK_DATA_CRLF = 2,
    CHK_TRAILERS  = 3,
    CHK_DONE      = 4,
    CHK_ERR_BAD   = 5,
    CHK_ERR_LARGE = 6
} chunk_state_t;

typedef struct chunk_dec {
    chunk_state_t st;
    size_t        rem;
    size_t        max_out;
    sbuf_t        out;
} chunk_dec_t;

static size_t chunk_dec_feed_const(chunk_dec_t *cd, const char *raw, size_t rlen) {
    size_t pos = 0u;
    while (cd->st < CHK_DONE) {
        if (cd->st == CHK_SIZE_LINE) {
            const char *eol = (const char *)memmem(raw + pos, rlen - pos, "\r\n", 2u);
            if (!eol) {
                if (rlen - pos > 4096u) cd->st = CHK_ERR_BAD;
                break;
            }
            const char *line = raw + pos;
            size_t hex_len = (size_t)(eol - line);
            const char *semi = (const char *)memchr(line, ';', hex_len);
            if (semi) hex_len = (size_t)(semi - line);
            while (hex_len > 0u && (*line == ' ' || *line == '\t')) { line++; hex_len--; }
            while (hex_len > 0u && (line[hex_len - 1u] == ' ' || line[hex_len - 1u] == '\t')) hex_len--;
            if (hex_len == 0u || hex_len > 16u) { cd->st = CHK_ERR_BAD; break; }
            size_t csz = 0u;
            for (size_t i = 0u; i < hex_len; i++) {
                int hv = hex_val(line[i]);
                if (hv < 0) { cd->st = CHK_ERR_BAD; break; }
                if (csz > (SIZE_MAX >> 4)) { cd->st = CHK_ERR_LARGE; break; }
                csz = (csz << 4) | (size_t)hv;
            }
            if (cd->st >= CHK_DONE) break;
            pos = (size_t)(eol - raw) + 2u;
            if (csz == 0u) {
                cd->st = CHK_TRAILERS;
            } else if (csz > cd->max_out || cd->out.len > cd->max_out - csz) {
                cd->st = CHK_ERR_LARGE;
            } else {
                cd->rem = csz;
                cd->st  = CHK_DATA;
            }
        } else if (cd->st == CHK_DATA) {
            size_t avail = rlen - pos;
            if (avail == 0u) break;
            size_t take = (avail < cd->rem) ? avail : cd->rem;
            size_t prev_len = cd->out.len;
            sbuf_append(&cd->out, raw + pos, take);
            if (!cd->out.data || cd->out.len != prev_len + take) { cd->st = CHK_ERR_LARGE; break; }
            pos     += take;
            cd->rem -= take;
            if (cd->rem == 0u) cd->st = CHK_DATA_CRLF;
        } else if (cd->st == CHK_DATA_CRLF) {
            if (rlen - pos < 2u) break;
            if (raw[pos] != '\r' || raw[pos + 1u] != '\n') { cd->st = CHK_ERR_BAD; break; }
            pos += 2u;
            cd->st = CHK_SIZE_LINE;
        } else if (cd->st == CHK_TRAILERS) {
            const char *eol = (const char *)memmem(raw + pos, rlen - pos, "\r\n", 2u);
            if (!eol) {
                if (rlen - pos > 16384u) cd->st = CHK_ERR_BAD;
                break;
            }
            size_t tlen = (size_t)(eol - (raw + pos));
            pos = (size_t)(eol - raw) + 2u;
            if (tlen == 0u) {
                cd->st = CHK_DONE;
                break;
            }
        }
    }
    return pos;
}

static void chunk_dec_feed(chunk_dec_t *cd, char *raw, size_t *io_raw_len) {
    size_t rlen = *io_raw_len;
    size_t pos = chunk_dec_feed_const(cd, raw, rlen);
    if (pos > 0u) {
        size_t rem_raw = rlen - pos;
        if (rem_raw > 0u) memmove(raw, raw + pos, rem_raw);
        *io_raw_len = rem_raw;
    }
}

/* Compatibility wrappers for standalone fuzz/unit harnesses (#103) */
static __attribute__((unused)) bool chunked_body_has_terminator(const char *raw, size_t raw_len) {
    if (!raw || raw_len == 0u) return false;
    chunk_dec_t cd;
    memset(&cd, 0, sizeof(cd));
    cd.max_out = raw_len;
    (void)chunk_dec_feed_const(&cd, raw, raw_len);
    bool done = (cd.st == CHK_DONE);
    sbuf_free(&cd.out);
    return done;
}

static __attribute__((unused)) size_t decode_http_chunked_body(const char *raw, size_t raw_len,
                                                               size_t max_out, char **out_body) {
    if (out_body) *out_body = NULL;
    if (!raw || raw_len == 0u || !out_body) return (size_t)-1;
    chunk_dec_t cd;
    memset(&cd, 0, sizeof(cd));
    cd.max_out = max_out;
    (void)chunk_dec_feed_const(&cd, raw, raw_len);
    if (cd.st != CHK_DONE) {
        sbuf_free(&cd.out);
        return (size_t)-1;
    }
    if (!cd.out.data) {
        cd.out.data = (char *)calloc(1u, 1u);
        if (!cd.out.data) return (size_t)-1;
    }
    *out_body = cd.out.data;
    return cd.out.len;
}

/* Strict RFC 9112 §6.3 Content-Length / Transfer-Encoding parser (#97/#103).
 * Returns 0 on success, 400 on malformed/duplicate/conflicting headers, 413 on > max_req. */
static int http_parse_framing_headers(const char *hdr_start, const char *hdr_end,
                                      size_t max_req, size_t *out_cl, bool *out_chunked) {
    *out_cl = 0u;
    *out_chunked = false;
    int cl_cnt = 0, te_cnt = 0;

    const char *h = (const char *)memmem(hdr_start, (size_t)(hdr_end - hdr_start), "\r\n", 2u);
    if (!h) return 400;
    h += 2u;

    while (h < hdr_end) {
        const char *nl = (const char *)memmem(h, (size_t)(hdr_end - h), "\r\n", 2u);
        const char *line_end = nl ? nl : hdr_end;
        size_t llen = (size_t)(line_end - h);
        if (llen >= 15u && strncasecmp(h, "Content-Length:", 15) == 0) {
            cl_cnt++;
            if (cl_cnt > 1) return 400;
            const char *v = h + 15;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            if (v >= ve) return 400;
            uint64_t val = 0ULL;
            for (const char *p = v; p < ve; p++) {
                if (*p < '0' || *p > '9') return 400;
                uint64_t d = (uint64_t)(*p - '0');
                if (val > (UINT64_MAX - d) / 10ULL) return 413;
                val = val * 10ULL + d;
                if (val > (uint64_t)max_req) return 413;
            }
            *out_cl = (size_t)val;
        } else if (llen >= 18u && strncasecmp(h, "Transfer-Encoding:", 18) == 0) {
            te_cnt++;
            const char *v = h + 18;
            while (v < line_end && (*v == ' ' || *v == '\t')) v++;
            const char *ve = line_end;
            while (ve > v && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
            size_t vl = (size_t)(ve - v);
            if (vl == 7u && strncasecmp(v, "chunked", 7) == 0) {
                *out_chunked = true;
            } else {
                return 400;
            }
        }
        if (!nl) break;
        h = nl + 2u;
    }
    if (te_cnt > 0 && cl_cnt > 0) return 400;
    return 0;
}

static void conn_handle_client(q4_http_server_t *srv, int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv = { 10, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    const size_t MAX_HDR = 64u * 1024u;
    const size_t MAX_REQ = 64u * 1024u * 1024u;
    const uint64_t t_start_ns = q4_now_ns();
    const uint64_t HDR_DEADLINE_NS = 10ULL * 1000000000ULL;
    const uint64_t REQ_DEADLINE_NS = 30ULL * 1000000000ULL;

    g_tls_cors_origin = NULL;
    size_t cap = 8192u, len = 0u;
    char *buf = (char *)malloc(cap + 1u);
    if (!buf) { close(fd); return; }
    buf[0] = '\0';

    /* Phase 1 (#84/#90/#97/#103): Read headers ONLY (<= 64 KiB, NUL-safe memmem, deadline). */
    bool   has_hdr     = false;
    size_t hdr_end_off = 0u;
    while (!has_hdr) {
        if (q4_now_ns() - t_start_ns > HDR_DEADLINE_NS) {
            send_http_err_json(fd, 408, "Request Timeout", "timeout", "Header read timed out");
            free(buf); close(fd); return;
        }
        if (len >= MAX_HDR) {
            send_http_err_json(fd, 431, "Request Header Fields Too Large",
                               "invalid_request_error", "HTTP headers exceed 64 KiB limit");
            free(buf); close(fd); return;
        }
        if (len + 4096u >= cap && cap < MAX_HDR + 4096u) {
            size_t nc = cap * 2u;
            if (nc > MAX_HDR + 4096u) nc = MAX_HDR + 4096u;
            char *nb = (char *)realloc(buf, nc + 1u);
            if (!nb) { free(buf); close(fd); return; }
            buf = nb;
            cap = nc;
        }
        size_t want = cap - len;
        if (want > 8192u) want = 8192u;
        ssize_t r = recv(fd, buf + len, want, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
        buf[len] = '\0';
        const char *he = (const char *)memmem(buf, len, "\r\n\r\n", 4u);
        if (he) {
            hdr_end_off = (size_t)(he - buf);
            if (hdr_end_off > MAX_HDR) {
                send_http_err_json(fd, 431, "Request Header Fields Too Large",
                                   "invalid_request_error", "HTTP headers exceed 64 KiB limit");
                free(buf); close(fd); return;
            }
            has_hdr = true;
        }
    }

    if (!has_hdr) { free(buf); close(fd); return; }

    /* Reject embedded NUL bytes inside HTTP headers */
    if (memchr(buf, '\0', hdr_end_off) != NULL) {
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", "Invalid NUL in HTTP headers");
        free(buf); close(fd); return;
    }

    const char *hdr_end = buf + hdr_end_off;
    char method[16] = {0}, path[256] = {0}, http_ver[16] = {0};
    {
        const char *rl_end = (const char *)memmem(buf, hdr_end_off, "\r\n", 2u);
        size_t rl_len = rl_end ? (size_t)(rl_end - buf) : hdr_end_off;
        if (rl_len == 0u || rl_len >= 512u) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", "Malformed request line");
            free(buf); close(fd); return;
        }
        char rline[512];
        memcpy(rline, buf, rl_len);
        rline[rl_len] = '\0';
        if (sscanf(rline, "%15s %255s %15s", method, path, http_ver) < 2) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", "Malformed request line");
            free(buf); close(fd); return;
        }
    }
    const char *query_str = "";
    char *q = strchr(path, '?');
    if (q) {
        *q = '\0';
        query_str = q + 1;
    }

    /* Validate Host (DNS-rebinding defense) and Origin (CORS allowlist) BEFORE auth & body! */
    char cors_origin[256];
    cors_origin[0] = '\0';
    int ho_rc = http_validate_host_and_origin(srv, buf, hdr_end, cors_origin, sizeof(cors_origin));
    if (ho_rc != 0) {
        if (ho_rc == 400) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                               "Missing or malformed Host header");
        } else {
            send_http_err_json(fd, 403, "Forbidden", "forbidden",
                               "Untrusted Host or Origin header");
        }
        free(buf); close(fd); return;
    }
    g_tls_cors_origin = cors_origin[0] ? cors_origin : NULL;

    /* Parse and strictly validate Content-Length / Transfer-Encoding BEFORE auth & body! */
    size_t content_len = 0u;
    bool   is_chunked  = false;
    int fr_rc = http_parse_framing_headers(buf, hdr_end, MAX_REQ, &content_len, &is_chunked);
    if (fr_rc == 413) {
        send_http_resp(fd, 413, "Payload Too Large", "application/json", "{}", 2);
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    } else if (fr_rc != 0) {
        send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                           "Invalid or conflicting Content-Length / Transfer-Encoding header");
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    }

    /* Fast pre-body routes: OPTIONS, UI HTML, and /health (redacted when unauthenticated + --api-key) */
    if (strcmp(method, "OPTIONS") == 0) {
        send_http_resp(fd, 204, "No Content", "text/plain", "", 0);
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    }
    if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        send_http_resp(fd, 200, "OK", "text/html; charset=utf-8",
                       q4_web_index_html, q4_web_index_html_len);
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    }
    if (strcmp(method, "GET") == 0 && (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0)) {
        /* #84/#103: When --api-key is configured and caller is unauthenticated, return minimal
         * {"status":"ok"} with zero device telemetry disclosure (keeps #442 and #456 passing!). */
        if (srv->api_key_copy[0] != '\0' && !check_bearer_auth(buf, hdr_end, srv->api_key_copy)) {
            static const char k_min_ok[] = "{\"status\":\"ok\"}";
            send_http_resp(fd, 200, "OK", "application/json", k_min_ok, sizeof(k_min_ok) - 1u);
        } else {
            char hjson[2048];
            pthread_rwlock_rdlock(&srv->eng_rwlock);
            q4_engine_t *heng = atomic_load_explicit(&srv->suspended, memory_order_acquire) ? NULL : srv->eng;
            int hn = q4_http_format_telemetry_json(srv, heng, "", hjson, sizeof(hjson));
            pthread_rwlock_unlock(&srv->eng_rwlock);
            if (hn > 0) {
                send_http_resp(fd, 200, "OK", "application/json", hjson, (size_t)hn);
            } else {
                const char *fb = "{\"status\":\"ok\",\"running\":true}";
                send_http_resp(fd, 200, "OK", "application/json", fb, strlen(fb));
            }
        }
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    }

    /* #84/#90/#97/#103: Enforce Bearer auth IMMEDIATELY after headers — BEFORE allocating or
     * reading ANY request body (eliminates 64 MiB pre-auth OOM amplification DoS!). */
    if (!check_bearer_auth(buf, hdr_end, srv->api_key_copy)) {
        send_http_401(fd);
        g_tls_cors_origin = NULL; free(buf); close(fd); return;
    }

    /* #1431 + V8: Parse optional X-Harmony-Agent-Id, X-Harmony-Priority, X-Harmony-V8-Reflex, X-Harmony-Auto-Effort */
    char agent_id_hdr[Q4_AGENT_ID_MAX];
    agent_id_hdr[0] = '\0';
    bool has_agent_hdr = false;
    q4_agent_prio_t agent_prio = Q4_AGENT_PRIO_P0_USER_VOICE; /* default P0: 100% backward-compatible */
    http_v8_hdr_opts_t v8_hdr;
    memset(&v8_hdr, 0, sizeof(v8_hdr));
    {
        const char *h = buf;
        while (h < hdr_end) {
            const char *nl = (const char *)memmem(h, (size_t)(hdr_end - h), "\r\n", 2u);
            const char *line_end = nl ? nl : hdr_end;
            size_t llen = (size_t)(line_end - h);
            if (llen >= 19u && strncasecmp(h, "X-Harmony-Agent-Id:", 19) == 0) {
                const char *v = h + 19;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(agent_id_hdr)) vl = sizeof(agent_id_hdr) - 1u;
                memcpy(agent_id_hdr, v, vl);
                agent_id_hdr[vl] = '\0';
                has_agent_hdr = (vl > 0u);
            } else if (llen >= 19u && strncasecmp(h, "X-Harmony-Priority:", 19) == 0) {
                const char *v = h + 19;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                char pv[32];
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(pv)) vl = sizeof(pv) - 1u;
                memcpy(pv, v, vl);
                pv[vl] = '\0';
                agent_prio = q4_agent_parse_prio(pv, Q4_AGENT_PRIO_P0_USER_VOICE);
            } else if ((llen >= 20u && strncasecmp(h, "X-Harmony-V8-Reflex:", 20) == 0) ||
                       (llen >= 26u && strncasecmp(h, "X-Harmony-Reflex-Fastpath:", 26) == 0)) {
                const char *v = h + ((strncasecmp(h, "X-Harmony-V8-Reflex:", 20) == 0) ? 20 : 26);
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                char rv[16];
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(rv)) vl = sizeof(rv) - 1u;
                memcpy(rv, v, vl);
                rv[vl] = '\0';
                if (strcmp(rv, "1") == 0 || strcasecmp(rv, "true") == 0 || strcasecmp(rv, "on") == 0) {
                    v8_hdr.has_reflex_hdr = true;
                    v8_hdr.reflex_hdr_val = true;
                } else if (strcmp(rv, "0") == 0 || strcasecmp(rv, "false") == 0 || strcasecmp(rv, "off") == 0) {
                    v8_hdr.has_reflex_hdr = true;
                    v8_hdr.reflex_hdr_val = false;
                }
            } else if (llen >= 22u && strncasecmp(h, "X-Harmony-Auto-Effort:", 22) == 0) {
                const char *v = h + 22;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                char av[16];
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(av)) vl = sizeof(av) - 1u;
                memcpy(av, v, vl);
                av[vl] = '\0';
                if (strcmp(av, "1") == 0 || strcasecmp(av, "true") == 0 || strcasecmp(av, "on") == 0) {
                    v8_hdr.has_auto_effort_hdr = true;
                    v8_hdr.auto_effort_hdr_val = true;
                } else if (strcmp(av, "0") == 0 || strcasecmp(av, "false") == 0 || strcasecmp(av, "off") == 0) {
                    v8_hdr.has_auto_effort_hdr = true;
                    v8_hdr.auto_effort_hdr_val = false;
                }
            } else if (llen >= 20u && strncasecmp(h, "X-Harmony-Use-Notes:", 20) == 0) {
                const char *v = h + 20;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                char nv[16];
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(nv)) vl = sizeof(nv) - 1u;
                memcpy(nv, v, vl);
                nv[vl] = '\0';
                if (strcmp(nv, "1") == 0 || strcasecmp(nv, "true") == 0 || strcasecmp(nv, "on") == 0) {
                    v8_hdr.has_use_notes_hdr = true;
                    v8_hdr.use_notes_hdr_val = true;
                } else if (strcmp(nv, "0") == 0 || strcasecmp(nv, "false") == 0 || strcasecmp(nv, "off") == 0) {
                    v8_hdr.has_use_notes_hdr = true;
                    v8_hdr.use_notes_hdr_val = false;
                }
            } else if (llen >= 21u && strncasecmp(h, "X-Harmony-Noise-Gate:", 21) == 0) {
                const char *v = h + 21;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                char gv[16];
                size_t vl = (size_t)(line_end - v);
                while (vl > 0u && (v[vl - 1u] == ' ' || v[vl - 1u] == '\t')) vl--;
                if (vl >= sizeof(gv)) vl = sizeof(gv) - 1u;
                memcpy(gv, v, vl);
                gv[vl] = '\0';
                if (strcmp(gv, "1") == 0 || strcasecmp(gv, "true") == 0 || strcasecmp(gv, "on") == 0) {
                    v8_hdr.has_noise_gate_hdr = true;
                    v8_hdr.noise_gate_hdr_val = true;
                } else if (strcmp(gv, "0") == 0 || strcasecmp(gv, "false") == 0 || strcasecmp(gv, "off") == 0) {
                    v8_hdr.has_noise_gate_hdr = true;
                    v8_hdr.noise_gate_hdr_val = false;
                }
            }
            if (!nl) break;
            h = nl + 2u;
        }
    }

    /* Phase 2: Incrementally read authenticated request body (NO upfront content_len malloc!) */
    const size_t hbytes = hdr_end_off + 4u;
    char *chunked_decoded = NULL;
    const char *body = "";
    size_t have_body = 0u;

    if (is_chunked) {
        chunk_dec_t cd;
        memset(&cd, 0, sizeof(cd));
        cd.st      = CHK_SIZE_LINE;
        cd.max_out = MAX_REQ;
        size_t raw_cap = 16384u;
        size_t raw_len = (len > hbytes) ? (len - hbytes) : 0u;
        if (raw_len > raw_cap) raw_cap = raw_len + 4096u;
        char *raw = (char *)malloc(raw_cap);
        if (!raw) {
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        if (raw_len > 0u) memcpy(raw, buf + hbytes, raw_len);
        chunk_dec_feed(&cd, raw, &raw_len);
        while (cd.st < CHK_DONE) {
            if (q4_now_ns() - t_start_ns > REQ_DEADLINE_NS) {
                cd.st = CHK_ERR_BAD;
                break;
            }
            if (raw_len + 4096u >= raw_cap) {
                size_t nc = raw_cap * 2u;
                if (nc > 256u * 1024u) nc = 256u * 1024u;
                if (nc <= raw_len) { cd.st = CHK_ERR_BAD; break; }
                char *nr = (char *)realloc(raw, nc);
                if (!nr) { cd.st = CHK_ERR_LARGE; break; }
                raw = nr; raw_cap = nc;
            }
            ssize_t r = recv(fd, raw + raw_len, raw_cap - raw_len, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                cd.st = CHK_ERR_BAD;
                break;
            }
            if (r == 0) { cd.st = CHK_ERR_BAD; break; }
            raw_len += (size_t)r;
            chunk_dec_feed(&cd, raw, &raw_len);
        }
        free(raw);
        if (cd.st == CHK_ERR_LARGE) {
            sbuf_free(&cd.out);
            send_http_resp(fd, 413, "Payload Too Large", "application/json", "{}", 2);
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        if (cd.st != CHK_DONE) {
            sbuf_free(&cd.out);
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                               "Malformed chunked request body");
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        chunked_decoded = cd.out.data ? cd.out.data : strdup("");
        if (!chunked_decoded) {
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        body      = chunked_decoded;
        have_body = cd.out.len;
    } else if (content_len > 0u) {
        if (hbytes > MAX_REQ || content_len > MAX_REQ - hbytes) {
            send_http_resp(fd, 413, "Payload Too Large", "application/json", "{}", 2);
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        const size_t target_len = hbytes + content_len;
        while (len < target_len) {
            if (q4_now_ns() - t_start_ns > REQ_DEADLINE_NS) {
                send_http_err_json(fd, 408, "Request Timeout", "timeout", "Body read timed out");
                g_tls_cors_origin = NULL; free(buf); close(fd); return;
            }
            if (len + 4096u >= cap && cap < target_len) {
                size_t nc = cap * 2u;
                if (nc > target_len) nc = target_len;
                char *nb = (char *)realloc(buf, nc + 1u);
                if (!nb) { g_tls_cors_origin = NULL; free(buf); close(fd); return; }
                buf = nb;
                cap = nc;
            }
            size_t want = target_len - len;
            if (want > cap - len) want = cap - len;
            ssize_t r = recv(fd, buf + len, want, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) break;
            len += (size_t)r;
            buf[len] = '\0';
        }
        if (len < target_len) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error",
                               "Truncated request body");
            g_tls_cors_origin = NULL; free(buf); close(fd); return;
        }
        buf[target_len] = '\0';
        body      = buf + hbytes;
        have_body = content_len;
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        /* #90/#97: Escape model name via sbuf_json_str instead of raw snprintf "%s" */
        sbuf_t mb = {0};
        sbuf_puts(&mb, "{\"object\":\"list\",\"data\":[{\"id\":");
        sbuf_json_str(&mb, srv->model_copy, strlen(srv->model_copy));
        sbuf_puts(&mb, ",\"object\":\"model\",\"created\":1765065600,\"owned_by\":\"harmony\"}]}");
        if (mb.data) send_http_resp(fd, 200, "OK", "application/json", mb.data, mb.len);
        sbuf_free(&mb);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/api/stats") == 0 || strcmp(path, "/v1/metrics") == 0)) {
        q4_turn_timings_t t;
        memset(&t, 0, sizeof(t));
        bool busy = false;
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        const bool is_susp = atomic_load_explicit(&srv->suspended, memory_order_acquire) || !srv->eng;
        q4_engine_t *seng = is_susp ? NULL : srv->eng;
        const char *backend_s = is_susp ? "suspended" : "cpu-ref";
        uint32_t pmode = 0u;
        if (seng) {
            q4_engine_get_live_timings(seng, &t, &busy);
            const q4_hw_info_t *hw = q4_engine_hw_info(seng);
            if (hw) {
                backend_s       = hw->backend[0] ? hw->backend : "cpu-ref";
                t.dma_buf_mb    = (double)hw->dma_buf_total_bytes / (1024.0 * 1024.0);
                t.dma_buf_t1_mb = (double)hw->dma_buf_t1_bytes / (1024.0 * 1024.0);
                t.dma_buf_t2_mb = (double)hw->dma_buf_t2_bytes / (1024.0 * 1024.0);
                t.rpcmem_mb     = (double)hw->rpcmem_total_bytes / (1024.0 * 1024.0);
                t.vtcm_mb       = (double)hw->vtcm_bytes / (1024.0 * 1024.0);
                if (!t.quant_profile[0] && hw->quant_profile[0]) {
                    snprintf(t.quant_profile, sizeof(t.quant_profile), "%s", hw->quant_profile);
                }
                if (!t.kv_fmt[0]) {
                    snprintf(t.kv_fmt, sizeof(t.kv_fmt), "%s", q4_kv_fmt_to_str(hw->kv_format));
                }
                t.moe_top_k    = hw->moe_top_k ? hw->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
                t.moe_norm_cal = hw->moe_norm_cal;
            }
            q4_engram_ctx_t *eg = q4_engine_engram(seng);
            if (eg) {
                q4_engram_stats_t egs;
                q4_engram_get_stats(eg, &egs);
                t.engram_ram_mb   = egs.cache_ram_mb;
                t.engram_o_direct = egs.o_direct_active;
                t.engram_ufs_mb   = (double)egs.ufs_bytes_read / (1024.0 * 1024.0);
            } else {
                t.engram_o_direct = true;
            }
            if (!t.loop_mode[0]) {
                snprintf(t.loop_mode, sizeof(t.loop_mode), "%s",
                         q4_loop_mode_to_str(q4_engine_get_loop_mode(seng)));
            }
            pmode = q4_engine_get_power_mode(seng);
        } else {
            t.engram_o_direct = true;
            snprintf(t.loop_mode, sizeof(t.loop_mode), "off");
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);
        if (srv->vis_cache) {
            q4_visual_cache_stats_t vcs;
            q4_visual_cache_get_stats(srv->vis_cache, &vcs);
            t.visual_cache_hits   = vcs.hits;
            t.visual_cache_misses = vcs.misses;
        }
        t.vm_rss_mb    = si.vm_rss_mb;
        t.mem_avail_mb = si.mem_avail_mb;
        t.thermal_c    = si.thermal_c;
        if (t.loop_mean_t <= 0.0) t.loop_mean_t = 1.0;
        sbuf_t b = {0};
        format_timings_json(&b, &t, backend_s, busy, pmode);
        q4_http_live_stats_t sls;
        q4_http_get_live_stats(srv, &sls);
        if (b.data && b.len > 0u && b.data[b.len - 1u] == '}') {
            b.len--;
            b.data[b.len] = '\0';
            const bool efault = atomic_load_explicit(&srv->engine_fault, memory_order_acquire);
            char tail_act[256];
            snprintf(tail_act, sizeof(tail_act),
                     ",\"status\":\"%s\",\"suspended\":%s,\"engine_fault\":%s,"
                     "\"active_requests\":%u,\"last_activity_ms\":%llu,\"idle_ms\":%llu}",
                     is_susp ? "suspended" : (efault ? "error" : "ok"),
                     is_susp ? "true" : "false",
                     efault ? "true" : "false",
                     sls.active_requests,
                     (unsigned long long)sls.last_activity_ms,
                     (unsigned long long)sls.idle_ms);
            sbuf_puts(&b, tail_act);
        }
        send_http_resp(fd, 200, "OK", "application/json", b.data, b.len);
        sbuf_free(&b);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/abort") == 0) {
        http_touch_activity(srv);
        q4_http_cancel_prewarm(srv);
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        if (srv->eng && !atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
            q4_engine_request_abort(srv->eng);
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);
        const char *ok = "{\"aborted\":true}";
        send_http_resp(fd, 200, "OK", "application/json", ok, strlen(ok));
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/trim") == 0) {
        int trim_level = Q4_TRIM_MODERATE;
        bool trim_bad_json = false;
        if (body && have_body > 0u) {
            jcur_t tc = { body, body + have_body };
            j_ws(&tc);
            if (tc.p < tc.end) {
                if (!j_validate_json_doc(body, have_body) || *tc.p != '{') {
                    trim_bad_json = true;
                } else {
                    tc.p++;
                    while (tc.p < tc.end) {
                        j_ws(&tc);
                        if (tc.p < tc.end && *tc.p == '}') { tc.p++; break; }
                        char *tk = j_parse_string(&tc);
                        if (!tk) break;
                        j_ws(&tc);
                        if (tc.p < tc.end && *tc.p == ':') tc.p++;
                        j_ws(&tc);
                        if (strcmp(tk, "level") == 0) {
                            if (tc.p < tc.end && *tc.p == '"') {
                                char *tv = j_parse_string(&tc);
                                if (tv) {
                                    if (strcasecmp(tv, "critical") == 0) trim_level = Q4_TRIM_CRITICAL;
                                    else if (strcasecmp(tv, "ui_hidden") == 0) trim_level = Q4_TRIM_UI_HIDDEN;
                                    else if (strcasecmp(tv, "moderate") == 0) trim_level = Q4_TRIM_MODERATE;
                                    free(tv);
                                }
                            } else {
                                double dv = 0.0;
                                if (j_parse_number(&tc, &dv)) {
                                    int iv = (int)dv;
                                    if (iv == Q4_TRIM_CRITICAL || iv == Q4_TRIM_UI_HIDDEN || iv == Q4_TRIM_MODERATE) {
                                        trim_level = iv;
                                    }
                                } else {
                                    j_skip_value(&tc, 1);
                                }
                            }
                        } else {
                            j_skip_value(&tc, 1);
                        }
                        free(tk);
                        j_ws(&tc);
                        if (tc.p < tc.end && *tc.p == ',') tc.p++;
                    }
                }
            }
        }
        if (trim_bad_json) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", "Malformed JSON body");
            g_tls_cors_origin = NULL; free(chunked_decoded); free(buf); close(fd); return;
        }
        const uint64_t t0_trim = q4_now_ns();
        q4_trim_result_t tr;
        memset(&tr, 0, sizeof(tr));
        tr.level = trim_level;
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        if (srv->eng && !atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
            (void)q4_engine_trim_memory(srv->eng, trim_level, &tr);
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);
        if (srv->vis_cache && (trim_level == Q4_TRIM_CRITICAL || trim_level == Q4_TRIM_UI_HIDDEN)) {
            q4_visual_cache_stats_t vcs;
            q4_visual_cache_get_stats(srv->vis_cache, &vcs);
            tr.visual_cache_freed = (uint64_t)vcs.bytes_used;
            q4_visual_cache_clear(srv->vis_cache);
            tr.bytes_reclaimed += tr.visual_cache_freed;
        }
        if (srv->v8_orch && (trim_level == Q4_TRIM_CRITICAL || trim_level == Q4_TRIM_UI_HIDDEN)) {
            q4_v8_orchestrator_reset_session(srv->v8_orch);
        }
        tr.elapsed_ms = (double)(q4_now_ns() - t0_trim) * 1e-6;
        char tjson[512];
        int tn = snprintf(tjson, sizeof(tjson),
                          "{\"ok\":true,\"level\":%d,\"bytes_reclaimed\":%llu,"
                          "\"prefix_ram_freed\":%llu,\"kv_streamer_freed\":%llu,"
                          "\"visual_cache_freed\":%llu,\"engram_cache_freed\":%llu,"
                          "\"prefix_slots_evicted\":%u,\"elapsed_ms\":%.3f}",
                          tr.level,
                          (unsigned long long)tr.bytes_reclaimed,
                          (unsigned long long)tr.prefix_ram_freed,
                          (unsigned long long)tr.kv_streamer_freed,
                          (unsigned long long)tr.visual_cache_freed,
                          (unsigned long long)tr.engram_cache_freed,
                          tr.prefix_slots_evicted,
                          tr.elapsed_ms);
        send_http_resp(fd, 200, "OK", "application/json", tjson, (tn > 0) ? (size_t)tn : 0u);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/harmony/shrink") == 0 || strcmp(path, "/v1/harmony/reclaim") == 0)) {
        bool is_reclaim = (strcmp(path, "/v1/harmony/reclaim") == 0);
        bool sh_bad_json = false;
        if (body && have_body > 0u) {
            jcur_t sc_j = { body, body + have_body };
            j_ws(&sc_j);
            if (sc_j.p < sc_j.end) {
                if (!j_validate_json_doc(body, have_body) || *sc_j.p != '{') {
                    sh_bad_json = true;
                } else if (!is_reclaim) {
                    sc_j.p++;
                    while (sc_j.p < sc_j.end) {
                        j_ws(&sc_j);
                        if (sc_j.p < sc_j.end && *sc_j.p == '}') { sc_j.p++; break; }
                        char *sk = j_parse_string(&sc_j);
                        if (!sk) break;
                        j_ws(&sc_j);
                        if (sc_j.p < sc_j.end && *sc_j.p == ':') sc_j.p++;
                        j_ws(&sc_j);
                        if (strcmp(sk, "action") == 0) {
                            char *sv = j_parse_string(&sc_j);
                            if (sv) {
                                if (strcasecmp(sv, "reclaim") == 0 || strcasecmp(sv, "restore") == 0) {
                                    is_reclaim = true;
                                }
                                free(sv);
                            } else {
                                j_skip_value(&sc_j, 1);
                            }
                        } else {
                            j_skip_value(&sc_j, 1);
                        }
                        free(sk);
                        j_ws(&sc_j);
                        if (sc_j.p < sc_j.end && *sc_j.p == ',') sc_j.p++;
                    }
                }
            }
        }
        if (sh_bad_json) {
            send_http_err_json(fd, 400, "Bad Request", "invalid_request_error", "Malformed JSON body");
            g_tls_cors_origin = NULL; free(chunked_decoded); free(buf); close(fd); return;
        }
        const uint64_t t0_el = q4_now_ns();
        q4_elastic_result_t er;
        memset(&er, 0, sizeof(er));
        int erc = 0;
        pthread_rwlock_rdlock(&srv->eng_rwlock);
        if (srv->eng && !atomic_load_explicit(&srv->suspended, memory_order_acquire)) {
            if (is_reclaim) erc = q4_engine_elastic_reclaim(srv->eng, &er);
            else            erc = q4_engine_elastic_shrink(srv->eng, &er);
        }
        pthread_rwlock_unlock(&srv->eng_rwlock);
        if (!is_reclaim && srv->vis_cache) {
            q4_visual_cache_stats_t vcs;
            q4_visual_cache_get_stats(srv->vis_cache, &vcs);
            er.visual_cache_freed = (uint64_t)vcs.bytes_used;
            q4_visual_cache_clear(srv->vis_cache);
            er.bytes_reclaimed += er.visual_cache_freed;
        }
        if (!is_reclaim && srv->v8_orch) {
            q4_v8_orchestrator_reset_session(srv->v8_orch);
        }
        er.elapsed_ms = (double)(q4_now_ns() - t0_el) * 1e-6;
        char ejson[1024];
        int en = snprintf(ejson, sizeof(ejson),
                          "{\"ok\":%s,\"action\":\"%s\",\"shrunk\":%s,"
                          "\"bytes_reclaimed\":%llu,\"t2_madvise_bytes\":%llu,"
                          "\"t2_dmabuf_reclaimed_bytes\":%llu,\"two_pass_dmabuf_freed\":%llu,"
                          "\"kv_spill_madvise_bytes\":%llu,\"prefix_ram_freed\":%llu,"
                          "\"kv_streamer_freed\":%llu,\"visual_cache_freed\":%llu,"
                          "\"engram_cache_freed\":%llu,\"t2_slots_evicted\":%u,"
                          "\"t2_chunks_shrunk\":%u,\"t2_chunks_quarantined\":%u,"
                          "\"t2_chunks_regrown\":%u,\"t2_chunks_active\":%u,"
                          "\"prefix_slots_evicted\":%u,\"regrow_blocked_churn_guard\":%s,"
                          "\"pressure_level\":%d,\"elapsed_ms\":%.3f}",
                          (erc == 0) ? "true" : "false",
                          is_reclaim ? "reclaim" : "shrink",
                          er.shrunk ? "true" : "false",
                          (unsigned long long)er.bytes_reclaimed,
                          (unsigned long long)er.t2_madvise_bytes,
                          (unsigned long long)er.t2_dmabuf_reclaimed_bytes,
                          (unsigned long long)er.two_pass_dmabuf_freed,
                          (unsigned long long)er.kv_spill_madvise_bytes,
                          (unsigned long long)er.prefix_ram_freed,
                          (unsigned long long)er.kv_streamer_freed,
                          (unsigned long long)er.visual_cache_freed,
                          (unsigned long long)er.engram_cache_freed,
                          er.t2_slots_evicted,
                          er.t2_chunks_shrunk,
                          er.t2_chunks_quarantined,
                          er.t2_chunks_regrown,
                          er.t2_chunks_active,
                          er.prefix_slots_evicted,
                          er.regrow_blocked_churn_guard ? "true" : "false",
                          er.pressure_level,
                          er.elapsed_ms);
        send_http_resp(fd, (erc == 0) ? 200 : 500, (erc == 0) ? "OK" : "Internal Server Error",
                       "application/json", ejson, (en > 0) ? (size_t)en : 0u);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/harmony/v8-status") == 0) {
        char base_v8[4096];
        char v8json[6144];
        int bn = q4_v8_orchestrator_format_status_json(srv->v8_orch, base_v8, sizeof(base_v8));
        int vn = q4_v8_endpoints_merge_status_json(
            srv->v8_ep, (bn > 0) ? base_v8 : NULL, v8json, sizeof(v8json));
        if (vn > 0) {
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", v8json, (size_t)vn);
        } else if (bn > 0) {
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", base_v8, (size_t)bn);
        } else {
            const char *fb = "{\"status\":\"ok\",\"version\":\"v8\"}";
            send_http_resp(fd, 200, "OK", "application/json; charset=utf-8", fb, strlen(fb));
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/harmony/quran/tajweed") == 0) {
        q4_v8_ep_resp_t eresp;
        (void)q4_v8_ep_handle_quran_tajweed(srv->v8_ep, body, have_body, &eresp);
        send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                       eresp.status_text ? eresp.status_text : "Internal Server Error",
                       "application/json; charset=utf-8",
                       eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
        q4_v8_ep_resp_free(&eresp);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/harmony/quran/verify") == 0) {
        q4_v8_ep_resp_t eresp;
        (void)q4_v8_ep_handle_quran_verify(srv->v8_ep, body, have_body, &eresp);
        send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                       eresp.status_text ? eresp.status_text : "Internal Server Error",
                       "application/json; charset=utf-8",
                       eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
        q4_v8_ep_resp_free(&eresp);
    } else if (strcmp(path, "/v1/harmony/quran/lookup") == 0) {
        if (strcmp(method, "GET") != 0 && strcmp(method, "POST") != 0) {
            const char *ma = "{\"error\":{\"message\":\"Method not allowed\",\"type\":\"invalid_request_error\"}}";
            send_http_resp(fd, 405, "Method Not Allowed", "application/json; charset=utf-8", ma, strlen(ma));
        } else {
            q4_v8_ep_resp_t eresp;
            (void)q4_v8_ep_handle_quran_lookup(srv->v8_ep, query_str, body, have_body, &eresp);
            send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                           eresp.status_text ? eresp.status_text : "Internal Server Error",
                           "application/json; charset=utf-8",
                           eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
            q4_v8_ep_resp_free(&eresp);
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/harmony/notes/query") == 0) {
        q4_v8_ep_resp_t eresp;
        (void)q4_v8_ep_handle_notes_query(srv->v8_ep, body, have_body, &eresp);
        send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                       eresp.status_text ? eresp.status_text : "Internal Server Error",
                       "application/json; charset=utf-8",
                       eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
        q4_v8_ep_resp_free(&eresp);
    } else if (strcmp(path, "/v1/harmony/notes") == 0 ||
               (strncmp(path, "/v1/harmony/notes/", 18) == 0 && path[18] != '\0' &&
                strcmp(path, "/v1/harmony/notes/query") != 0)) {
        char path_id_qs[32];
        const char *eff_qs = query_str;
        bool has_path_id = (strncmp(path, "/v1/harmony/notes/", 18) == 0 && path[18] != '\0');
        bool bad_path_id = false;
        if (has_path_id) {
            const char *pid = path + 18;
            size_t pid_len = strlen(pid);
            bool all_digits  = (pid_len > 0u && pid_len <= 20u);
            bool any_nonzero = false;
            for (size_t pi = 0u; all_digits && pi < pid_len; pi++) {
                if (pid[pi] < '0' || pid[pi] > '9') {
                    all_digits = false;
                } else if (pid[pi] != '0') {
                    any_nonzero = true;
                }
            }
            if (!all_digits || !any_nonzero) {
                bad_path_id = true;
            } else {
                memcpy(path_id_qs, "id=", 3u);
                memcpy(path_id_qs + 3u, pid, pid_len + 1u);
                eff_qs = path_id_qs;
            }
        }
        q4_v8_ep_resp_t eresp;
        memset(&eresp, 0, sizeof(eresp));
        if ((strcmp(method, "POST") == 0 && has_path_id) ||
            (strcmp(method, "GET") != 0 && strcmp(method, "POST") != 0 &&
             strcmp(method, "PUT") != 0 && strcmp(method, "DELETE") != 0)) {
            const char *ma = "{\"error\":{\"message\":\"Method not allowed\",\"type\":\"invalid_request_error\"}}";
            send_http_resp(fd, 405, "Method Not Allowed", "application/json; charset=utf-8", ma, strlen(ma));
            eresp.http_status = -1;
        } else if (bad_path_id) {
            const char *bi = "{\"error\":{\"message\":\"Path note ID must be a positive integer\","
                             "\"type\":\"invalid_request_error\",\"code\":\"invalid_id\"}}";
            send_http_resp(fd, 400, "Bad Request", "application/json; charset=utf-8", bi, strlen(bi));
            eresp.http_status = -1;
        } else if (strcmp(method, "GET") == 0) {
            (void)q4_v8_ep_handle_notes_get(srv->v8_ep, eff_qs, &eresp);
        } else if (strcmp(method, "POST") == 0) {
            (void)q4_v8_ep_handle_notes_post(srv->v8_ep, body, have_body, &eresp);
        } else if (strcmp(method, "PUT") == 0) {
            (void)q4_v8_ep_handle_notes_put(srv->v8_ep, eff_qs, body, have_body, &eresp);
        } else {
            (void)q4_v8_ep_handle_notes_delete(srv->v8_ep, eff_qs, body, have_body, &eresp);
        }
        if (eresp.http_status >= 0) {
            send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                           eresp.status_text ? eresp.status_text : "Internal Server Error",
                           "application/json; charset=utf-8",
                           eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
            q4_v8_ep_resp_free(&eresp);
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/harmony/salient/scan") == 0) {
        q4_v8_ep_resp_t eresp;
        (void)q4_v8_ep_handle_salient_scan(srv->v8_ep, body, have_body, &eresp);
        send_http_resp(fd, eresp.http_status ? eresp.http_status : 500,
                       eresp.status_text ? eresp.status_text : "Internal Server Error",
                       "application/json; charset=utf-8",
                       eresp.body ? eresp.body : "{}", eresp.body ? eresp.body_len : 2u);
        q4_v8_ep_resp_free(&eresp);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/api/v1/agents") == 0) {
        char ajson[8192];
        int an = q4_agent_pool_format_json(srv->agent_pool, ajson, sizeof(ajson));
        if (an > 0) {
            send_http_resp(fd, 200, "OK", "application/json", ajson, (size_t)an);
        } else {
            const char *fb = "{\"max_slots\":8,\"active_slots\":0,\"slots\":[]}";
            send_http_resp(fd, 200, "OK", "application/json", fb, strlen(fb));
        }
    } else if (strcmp(method, "POST") == 0 &&
               strncmp(path, "/api/v1/agents/", 15) == 0 &&
               strlen(path) > 22u &&
               strcmp(path + strlen(path) - 7u, "/cancel") == 0) {
        size_t id_len = strlen(path) - 15u - 7u;
        char target_id[Q4_AGENT_ID_MAX];
        if (id_len >= sizeof(target_id)) id_len = sizeof(target_id) - 1u;
        memcpy(target_id, path + 15, id_len);
        target_id[id_len] = '\0';
        http_touch_activity(srv);
        if (strcmp(target_id, "background") == 0 || strcmp(target_id, "all-background") == 0) {
            uint32_t cnt = q4_agent_pool_cancel_all_background(srv->agent_pool);
            char cjson[160];
            snprintf(cjson, sizeof(cjson),
                     "{\"cancelled\":true,\"scope\":\"background\",\"count\":%u}", cnt);
            send_http_resp(fd, 200, "OK", "application/json", cjson, strlen(cjson));
        } else {
            uint32_t cslot = Q4_AGENT_SLOT_INVALID;
            int crc = q4_agent_pool_cancel_by_agent_id(srv->agent_pool, target_id, &cslot);
            if (crc == Q4_AGENT_OK) {
                /* #90/#97: Escape target_id via sbuf_json_str instead of raw snprintf "%s" */
                sbuf_t cb = {0};
                sbuf_puts(&cb, "{\"cancelled\":true,\"agent_id\":");
                sbuf_json_str(&cb, target_id, strlen(target_id));
                char sfx[48];
                snprintf(sfx, sizeof(sfx), ",\"slot_id\":%u}", cslot);
                sbuf_puts(&cb, sfx);
                if (cb.data) send_http_resp(fd, 200, "OK", "application/json", cb.data, cb.len);
                sbuf_free(&cb);
            } else {
                const char *nf = "{\"cancelled\":false,\"error\":\"agent_not_found\"}";
                send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
            }
        }
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/api/prewarm") == 0) {
        handle_prewarm(srv, fd, body, have_body);
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 ||
                strcmp(path, "/v1/responses") == 0 ||
                strcmp(path, "/v1/messages") == 0)) {
        http_api_proto_t proto = PROTO_OPENAI_CHAT;
        if (strcmp(path, "/v1/responses") == 0) proto = PROTO_OPENAI_RESPONSES;
        else if (strcmp(path, "/v1/messages") == 0) proto = PROTO_ANTHROPIC_MESSAGES;
        atomic_fetch_add_explicit(&srv->active_requests, 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&srv->total_requests, 1ULL, memory_order_relaxed);
        http_touch_activity(srv);
        handle_chat_ex(srv, fd, body, have_body, proto, agent_id_hdr, has_agent_hdr, agent_prio, &v8_hdr);
        http_touch_activity(srv);
        atomic_fetch_sub_explicit(&srv->active_requests, 1u, memory_order_relaxed);
        if (srv->cfg.idle_power_ms > 0u) http_wake_select(srv);
    } else {
        const char *nf = "{\"error\":{\"message\":\"Not found\"}}";
        send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    g_tls_cors_origin = NULL;
    free(chunked_decoded);
    free(buf);
    close(fd);
}

static void *conn_thread(void *p) {
    conn_arg_t *ca = (conn_arg_t *)p;
    q4_http_server_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    conn_handle_client(srv, fd);

    pthread_mutex_lock(&srv->conn_mu);
    if (srv->active_conns > 0u) srv->active_conns--;
    if (srv->active_conns == 0u) pthread_cond_broadcast(&srv->conn_cv);
    pthread_mutex_unlock(&srv->conn_mu);
    return NULL;
}

int q4_http_extract_image_uris(const char *json_body, size_t json_len,
                               char ***out_uris, size_t *out_count,
                               char **out_concat_text) {
    if (!json_body || !out_uris || !out_count) return -1;
    *out_uris = NULL; *out_count = 0u;
    if (out_concat_text) *out_concat_text = NULL;
    q4_http_config_t hc; memset(&hc, 0, sizeof(hc));
    chat_req_t req;
    if (!parse_chat_req(json_body, json_len, &hc, &req) || req.img_error) {
        chat_req_free(&req);
        return -1;
    }
    sbuf_t tb = {0};
    char **uris = req.n_images ? (char **)calloc(req.n_images, sizeof(char *)) : NULL;
    size_t ui = 0u;
    for (size_t i = 0; i < req.n_msgs; i++) {
        if (req.msgs[i].content) sbuf_puts(&tb, req.msgs[i].content);
        for (size_t j = 0; j < req.msgs[i].n_parts; j++) {
            if (req.msgs[i].parts[j].kind == Q4_PART_IMAGE && uris && ui < req.n_images) {
                uris[ui++] = strdup(req.msgs[i].parts[j].text_or_uri);
            }
        }
    }
    chat_req_free(&req);
    *out_uris = uris;
    *out_count = ui;
    if (out_concat_text) *out_concat_text = tb.data ? tb.data : strdup("");
    else sbuf_free(&tb);
    return 0;
}

uint64_t q4_http_resolve_vid_max_pixels(bool has_video_max_px, uint64_t video_max_px,
                                        bool has_vision_max_px, uint32_t vision_max_px,
                                        uint64_t base_vid_max_px) {
    uint64_t eff = base_vid_max_px;
    if (has_video_max_px && video_max_px > 0ULL) {
        eff = video_max_px;
    } else if (has_vision_max_px && vision_max_px > 0u) {
        /* Video temporal patch = 2 frames -> 2 * (32*32) = 2048 vol-px per merged token = 2x image px. */
        eff = (uint64_t)vision_max_px * 2ULL;
    } else {
        return eff;
    }
    if (eff < 65536ULL) eff = 65536ULL;
    if (eff > (uint64_t)Q4_VIS_MOBILE_VID_MAX_PIXELS) eff = (uint64_t)Q4_VIS_MOBILE_VID_MAX_PIXELS;
    return eff;
}

int q4_http_parse_chat_controls(const char *json_body, size_t json_len,
                                const q4_http_config_t *hcfg,
                                q4_http_chat_controls_t *out) {
    if (!json_body || !out) return -1;
    memset(out, 0, sizeof(*out));
    q4_http_config_t def_hc;
    if (!hcfg) {
        memset(&def_hc, 0, sizeof(def_hc));
        def_hc.default_think = Q4_THINK_HIGH;
        hcfg = &def_hc;
    }
    chat_req_t req;
    bool ok = parse_chat_req(json_body, json_len, hcfg, &req);
    out->think_effort          = req.gp.think_effort;
    out->thinking_budget       = req.gp.thinking_budget;
    out->loop_guard            = req.gp.loop_guard;
    out->has_vision_max_pixels = req.has_vision_max_pixels;
    out->vision_max_pixels     = req.vision_max_pixels;
    out->vid_max_pixels        = q4_http_resolve_vid_max_pixels(
        req.has_video_max_pixels, req.video_max_pixels,
        req.has_vision_max_pixels, req.vision_max_pixels, 0ULL);
    out->stream                = req.stream;
    out->sam_skip_df2          = req.gp.sam_skip_df2;
    out->logprobs              = req.want_logprobs;
    out->top_logprobs          = req.top_logprobs;
    out->draft_adaptive        = req.gp.draft_adaptive;
    out->draft_tree            = req.gp.draft_tree;
    out->preserve_thinking     = req.preserve_thinking;
    out->think_eos_ban         = req.gp.think_eos_ban;
    out->parse_error           = (!ok || req.img_error);
    chat_req_free(&req);
    return ok ? 0 : -1;
}

q4_http_server_t *q4_http_start(q4_engine_t *eng, const q4_http_config_t *cfg) {
    if (!eng) return NULL;
    q4_http_server_t *srv = (q4_http_server_t *)calloc(1, sizeof(*srv));
    if (!srv) return NULL;
    srv->eng = eng;
    srv->listen_fd = -1;
    srv->wake_pipe[0] = -1;
    srv->wake_pipe[1] = -1;
    if (pipe(srv->wake_pipe) == 0) {
        for (int wi = 0; wi < 2; wi++) {
            int fl = fcntl(srv->wake_pipe[wi], F_GETFL, 0);
            if (fl >= 0) (void)fcntl(srv->wake_pipe[wi], F_SETFL, fl | O_NONBLOCK);
            int fdfl = fcntl(srv->wake_pipe[wi], F_GETFD, 0);
            if (fdfl >= 0) (void)fcntl(srv->wake_pipe[wi], F_SETFD, fdfl | FD_CLOEXEC);
        }
    } else {
        srv->wake_pipe[0] = -1;
        srv->wake_pipe[1] = -1;
    }
    pthread_mutex_init(&srv->gen_mu, NULL);
    pthread_rwlock_init(&srv->eng_rwlock, NULL);
    pthread_mutex_init(&srv->conn_mu, NULL);
    pthread_cond_init(&srv->conn_cv, NULL);
    srv->active_conns = 0u;
    atomic_init(&srv->stop, false);
    atomic_init(&srv->suspended, false);
    atomic_init(&srv->engine_fault, false);
    atomic_init(&srv->lease_active, false);
    atomic_init(&srv->owner_epoch, q4_engine_get_owner_epoch(eng));
    atomic_init(&srv->release_proof_epoch, 0ULL);
    atomic_init(&srv->release_proof_bits, 0u);
    atomic_init(&srv->req_seq, 0);
    atomic_init(&srv->active_requests, 0u);
    atomic_init(&srv->total_requests, 0ULL);
    atomic_init(&srv->last_activity_ns, q4_now_ns());
    atomic_init(&srv->prewarm_cancel_seq, 0ULL);
    atomic_init(&srv->prewarm_active, false);
    atomic_init(&srv->pw_requests, 0ULL);
    atomic_init(&srv->pw_completed, 0ULL);
    atomic_init(&srv->pw_skipped_busy, 0ULL);
    atomic_init(&srv->pw_skipped_thermal, 0ULL);
    atomic_init(&srv->pw_skipped_mem, 0ULL);
    atomic_init(&srv->pw_cancelled, 0ULL);
    atomic_init(&srv->pw_warmed_tokens, 0ULL);

    if (cfg) srv->cfg = *cfg;
    snprintf(srv->host_copy, sizeof(srv->host_copy), "%s",
             (cfg && cfg->host && cfg->host[0]) ? cfg->host : "127.0.0.1");
    if (cfg && cfg->model_name && cfg->model_name[0]) {
        snprintf(srv->model_copy, sizeof(srv->model_copy), "%s", cfg->model_name);
    } else {
        const q4_hw_info_t *hw = q4_engine_hw_info(eng);
        if (hw && hw->quant_profile[0]) {
            char slug[64];
            size_t j = 0u;
            for (size_t i = 0u; hw->quant_profile[i] && j + 1u < sizeof(slug); i++) {
                char c = hw->quant_profile[i];
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                else if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_')) c = '-';
                slug[j++] = c;
            }
            slug[j] = '\0';
            snprintf(srv->model_copy, sizeof(srv->model_copy), "qwen4-35b-a3b-%s", slug);
        } else {
            snprintf(srv->model_copy, sizeof(srv->model_copy), "qwen4-35b-a3b");
        }
    }
    srv->cfg.host = srv->host_copy;
    srv->cfg.model_name = srv->model_copy;
    if (cfg && cfg->api_key && cfg->api_key[0]) {
        snprintf(srv->api_key_copy, sizeof(srv->api_key_copy), "%s", cfg->api_key);
        srv->cfg.api_key = srv->api_key_copy;
    } else {
        srv->api_key_copy[0] = '\0';
        srv->cfg.api_key = NULL;
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { q4_http_destroy(srv); return NULL; }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg ? cfg->port : 8080);
    if (inet_pton(AF_INET, srv->host_copy, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 32) != 0) {
        close(fd);
        q4_http_destroy(srv);
        return NULL;
    }

    socklen_t alen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &alen) == 0) {
        srv->bound_port = ntohs(addr.sin_port);
    }
    srv->listen_fd = fd;
    {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        const q4_gdn_state_q8_mode_t gdn_q8_mode = q4_engine_gdn_state_q8_mode(eng);
        uint32_t hot_budget = q4_agent_pool_select_hot_budget_ex(si.mem_total_mb, si.mem_avail_mb,
                                                                 0u, gdn_q8_mode);
        srv->agent_pool = q4_agent_pool_create(hot_budget, q4_engine_prefix_cache(eng));
        if (srv->agent_pool) {
            q4_agent_pool_set_gdn_q8_mode(srv->agent_pool, gdn_q8_mode);
            q4_agent_pool_set_abort_cb(srv->agent_pool, http_agent_abort_cb, srv);
            q4_agent_pool_attach_dsp(srv->agent_pool, eng);
        }
    }
    srv->vis_cache = q4_visual_cache_create(Q4_VIS_CACHE_DEFAULT_ENTRIES, Q4_VIS_CACHE_DEFAULT_BYTES);
    {
        q4_v8_orch_cfg_t v8cfg;
        q4_v8_orch_cfg_default(&v8cfg);
        q4_v8_orch_cfg_apply_env(&v8cfg);
        srv->v8_orch = q4_v8_orchestrator_create(&v8cfg);
    }
    {
        q4_v8_ep_cfg_t epcfg;
        q4_v8_ep_cfg_default(&epcfg);
        q4_v8_ep_cfg_apply_env(&epcfg);
        srv->v8_ep = q4_v8_endpoints_create(&epcfg);
        q4_v8_endpoints_apply_quran_env(srv->v8_ep);
    }
    return srv;
}

uint16_t q4_http_port(const q4_http_server_t *srv) {
    return srv ? srv->bound_port : 0;
}

void q4_http_set_adpf(q4_http_server_t *srv, struct q4_adpf_hint *adpf) {
    if (!srv) return;
    pthread_rwlock_wrlock(&srv->eng_rwlock);
    srv->adpf = adpf;
    pthread_rwlock_unlock(&srv->eng_rwlock);
}

struct q4_adpf_hint *q4_http_get_adpf(const q4_http_server_t *srv) {
    if (!srv) return NULL;
    q4_http_server_t *msrv = (q4_http_server_t *)srv;
    pthread_rwlock_rdlock(&msrv->eng_rwlock);
    struct q4_adpf_hint *adpf = msrv->adpf;
    pthread_rwlock_unlock(&msrv->eng_rwlock);
    return adpf;
}

struct q4_agent_pool *q4_http_agent_pool(q4_http_server_t *srv) {
    return srv ? srv->agent_pool : NULL;
}

struct q4_visual_cache *q4_http_visual_cache(q4_http_server_t *srv) {
    return srv ? srv->vis_cache : NULL;
}

q4_v8_orchestrator_t *q4_http_v8_orchestrator(q4_http_server_t *srv) {
    return srv ? srv->v8_orch : NULL;
}

int q4_http_v8_set_config(q4_http_server_t *srv, const q4_v8_orch_cfg_t *cfg) {
    if (!srv || !srv->v8_orch || !cfg) return -1;
    return q4_v8_orchestrator_set_config(srv->v8_orch, cfg);
}

q4_v8_endpoints_t *q4_http_v8_endpoints(q4_http_server_t *srv) {
    return srv ? srv->v8_ep : NULL;
}

int q4_http_v8_endpoints_init(q4_http_server_t *srv, const q4_v8_ep_cfg_t *cfg) {
    if (!srv || !cfg) return -1;
    if (!srv->v8_ep) {
        srv->v8_ep = q4_v8_endpoints_create(cfg);
        return srv->v8_ep ? 0 : -1;
    }
    return q4_v8_endpoints_set_config(srv->v8_ep, cfg);
}

int q4_http_serve_blocking(q4_http_server_t *srv) {
    if (!srv || srv->listen_fd < 0) return -1;
    while (!atomic_load_explicit(&srv->stop, memory_order_acquire) && !q4_signal_stop_requested()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv->listen_fd, &rfds);
        int maxfd = srv->listen_fd;
        if (srv->wake_pipe[0] >= 0) {
            FD_SET(srv->wake_pipe[0], &rfds);
            if (srv->wake_pipe[0] > maxfd) maxfd = srv->wake_pipe[0];
        }
        /* Zero-poll idle sleep when DSP is already in idle power_mode (or idle_power_ms==0):
         * arms a bounded timer ONLY while power_mode==1 && idle_power_ms>0 so Tandem DCVS
         * releases on schedule, then sleeps with NULL timeout (0 wakeups/sec!) until a new
         * connection, q4_http_stop() wake_pipe byte, or SIGINT/SIGTERM arrives! */
        struct timeval tv;
        struct timeval *tvp = NULL;
        bool need_idle_timer = false;
        uint64_t idle_now = 0ULL;
        if (srv->cfg.idle_power_ms > 0u &&
            !atomic_load_explicit(&srv->suspended, memory_order_acquire) &&
            !atomic_load_explicit(&srv->lease_active, memory_order_acquire)) {
            pthread_rwlock_rdlock(&srv->eng_rwlock);
            if (srv->eng &&
                !atomic_load_explicit(&srv->suspended, memory_order_acquire) &&
                !atomic_load_explicit(&srv->lease_active, memory_order_acquire) &&
                q4_engine_get_power_mode(srv->eng) != 0u) {
                need_idle_timer = true;
                idle_now = q4_engine_idle_ms(srv->eng);
            }
            pthread_rwlock_unlock(&srv->eng_rwlock);
        }
        if (need_idle_timer) {
            uint64_t rem_ms   = (idle_now < (uint64_t)srv->cfg.idle_power_ms)
                              ? ((uint64_t)srv->cfg.idle_power_ms - idle_now) : 25ULL;
            if (rem_ms < 25ULL)   rem_ms = 25ULL;
            if (rem_ms > 1000ULL) rem_ms = 1000ULL;
            tv.tv_sec  = (time_t)(rem_ms / 1000ULL);
            tv.tv_usec = (suseconds_t)((rem_ms % 1000ULL) * 1000ULL);
            tvp = &tv;
        } else if (srv->wake_pipe[0] < 0) {
            tv.tv_sec  = 0;
            tv.tv_usec = 200000;
            tvp = &tv;
        }
        int sr = select(maxfd + 1, &rfds, NULL, NULL, tvp);
        if (sr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (sr > 0 && srv->wake_pipe[0] >= 0 && FD_ISSET(srv->wake_pipe[0], &rfds)) {
            uint8_t drain[64];
            while (read(srv->wake_pipe[0], drain, sizeof(drain)) > 0) {}
        }
        if (sr == 0) {
            /* Tandem idle DCVS release (#72/#83): drop power corner when idle past timeout,
             * suppressed while an active HardwareLeaseScheduler pipeline holds the lease (#1090). */
            if (srv->cfg.idle_power_ms > 0u &&
                !atomic_load_explicit(&srv->suspended, memory_order_acquire) &&
                !atomic_load_explicit(&srv->lease_active, memory_order_acquire) &&
                pthread_mutex_trylock(&srv->gen_mu) == 0) {
                if (!atomic_load_explicit(&srv->suspended, memory_order_acquire) &&
                    !atomic_load_explicit(&srv->lease_active, memory_order_acquire) &&
                    srv->eng) {
                    if (q4_engine_check_idle_power(srv->eng, srv->cfg.idle_power_ms)) {
                        q4_adpf_hint_end_work(srv->adpf);
                    }
                    q4_prefix_cache_t *pc_idle = q4_engine_prefix_cache(srv->eng);
                    if (pc_idle) (void)q4_prefix_cache_check_mem_pressure(pc_idle, -1.0);
                }
                pthread_mutex_unlock(&srv->gen_mu);
            }
            continue;
        }
        if (!FD_ISSET(srv->listen_fd, &rfds)) continue;
        int cfd = accept(srv->listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            break;
        }
        /* #84/#90/#97/#103: Cap concurrent connection threads to defeat connection-flood / OOM DoS. */
        const uint32_t MAX_CONNS = 32u;
        bool conn_accepted = false;
        pthread_mutex_lock(&srv->conn_mu);
        if (srv->active_conns < MAX_CONNS) {
            srv->active_conns++;
            conn_accepted = true;
        }
        pthread_mutex_unlock(&srv->conn_mu);
        if (!conn_accepted) {
            static const char k_busy[] =
                "HTTP/1.1 503 Service Unavailable\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: 55\r\n"
                "Connection: close\r\n\r\n"
                "{\"error\":{\"message\":\"Too many concurrent connections\"}}";
            (void)send_all(cfd, k_busy, sizeof(k_busy) - 1u);
            close(cfd);
            continue;
        }
        conn_arg_t *ca = (conn_arg_t *)malloc(sizeof(*ca));
        if (!ca) {
            pthread_mutex_lock(&srv->conn_mu);
            if (srv->active_conns > 0u) srv->active_conns--;
            if (srv->active_conns == 0u) pthread_cond_broadcast(&srv->conn_cv);
            pthread_mutex_unlock(&srv->conn_mu);
            close(cfd);
            continue;
        }
        ca->srv = srv;
        ca->fd  = cfd;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, conn_thread, ca) != 0) {
            pthread_mutex_lock(&srv->conn_mu);
            if (srv->active_conns > 0u) srv->active_conns--;
            if (srv->active_conns == 0u) pthread_cond_broadcast(&srv->conn_cv);
            pthread_mutex_unlock(&srv->conn_mu);
            free(ca);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return 0;
}

void q4_http_stop(q4_http_server_t *srv) {
    if (!srv) return;
    atomic_store_explicit(&srv->stop, true, memory_order_release);
    q4_http_cancel_prewarm(srv);
    pthread_rwlock_rdlock(&srv->eng_rwlock);
    if (srv->eng) {
        q4_engine_request_abort(srv->eng);
    }
    pthread_rwlock_unlock(&srv->eng_rwlock);
    http_wake_select(srv);
    if (srv->listen_fd >= 0) {
        shutdown(srv->listen_fd, SHUT_RDWR);
    }
}

bool q4_http_is_suspended(const q4_http_server_t *srv) {
    return srv ? atomic_load_explicit(&srv->suspended, memory_order_acquire) : false;
}

void q4_http_set_lease_active(q4_http_server_t *srv, bool active) {
    if (!srv) return;
    atomic_store_explicit(&srv->lease_active, active, memory_order_release);
    http_wake_select(srv);
}

bool q4_http_is_lease_active(const q4_http_server_t *srv) {
    return srv ? atomic_load_explicit(&srv->lease_active, memory_order_acquire) : false;
}

uint64_t q4_http_get_owner_epoch(const q4_http_server_t *srv) {
    return srv ? atomic_load_explicit(&srv->owner_epoch, memory_order_acquire) : 0ULL;
}

void q4_http_record_release_proof(q4_http_server_t *srv, const q4_release_proof_t *proof) {
    if (!srv) return;
    if (!proof) {
        atomic_store_explicit(&srv->release_proof_bits, 0u, memory_order_release);
        atomic_store_explicit(&srv->release_proof_epoch, 0ULL, memory_order_release);
        return;
    }
    uint32_t bits = (proof->vtcm_released ? 1u : 0u) |
                    (proof->hmx_released ? 2u : 0u) |
                    (proof->vulkan_destroyed ? 4u : 0u) |
                    (proof->dmabuf_slabs_freed ? 8u : 0u);
    if (proof->owner_epoch > 0ULL) {
        atomic_store_explicit(&srv->owner_epoch, proof->owner_epoch, memory_order_release);
    }
    atomic_store_explicit(&srv->release_proof_bits, bits, memory_order_release);
    atomic_store_explicit(&srv->release_proof_epoch, proof->owner_epoch, memory_order_release);
}

int q4_http_set_suspended(q4_http_server_t *srv, bool suspended, uint32_t quiesce_timeout_ms) {
    if (!srv) return -1;
    if (suspended) {
        atomic_store_explicit(&srv->suspended, true, memory_order_release);
        q4_http_cancel_prewarm(srv);
        http_wake_select(srv);

        const uint64_t deadline_ns = q4_now_ns() + (uint64_t)quiesce_timeout_ms * 1000000ULL;
        bool locked = false;
        for (;;) {
            if (pthread_mutex_trylock(&srv->gen_mu) == 0) {
                locked = true;
                break;
            }
            if (quiesce_timeout_ms == 0u || q4_now_ns() >= deadline_ns) break;
            struct timespec ts = { 0, 1000000L }; /* 1 ms */
            nanosleep(&ts, NULL);
        }
        if (!locked) {
            atomic_store_explicit(&srv->suspended, false, memory_order_release);
            http_wake_select(srv);
            return -1;
        }
        /* Barrier against all pre-existing eng_rwlock readers (/health, /api/stats, pre-encode). */
        pthread_rwlock_wrlock(&srv->eng_rwlock);
        pthread_rwlock_unlock(&srv->eng_rwlock);
        pthread_mutex_unlock(&srv->gen_mu);
        return 0;
    }

    pthread_mutex_lock(&srv->gen_mu);
    pthread_rwlock_wrlock(&srv->eng_rwlock);
    if (!srv->eng) {
        pthread_rwlock_unlock(&srv->eng_rwlock);
        pthread_mutex_unlock(&srv->gen_mu);
        return -1;
    }
    atomic_store_explicit(&srv->suspended, false, memory_order_release);
    pthread_rwlock_unlock(&srv->eng_rwlock);
    pthread_mutex_unlock(&srv->gen_mu);
    http_wake_select(srv);
    return 0;
}

int q4_http_rebind_engine(q4_http_server_t *srv, q4_engine_t *new_eng) {
    if (!srv) return -1;
    pthread_mutex_lock(&srv->gen_mu);
    pthread_rwlock_wrlock(&srv->eng_rwlock);
    srv->eng = new_eng;
    if (new_eng) {
        atomic_store_explicit(&srv->engine_fault, false, memory_order_release);
        atomic_store_explicit(&srv->owner_epoch, q4_engine_get_owner_epoch(new_eng), memory_order_release);
        atomic_store_explicit(&srv->release_proof_bits, 0u, memory_order_release);
        atomic_store_explicit(&srv->release_proof_epoch, 0ULL, memory_order_release);
    }
    pthread_rwlock_unlock(&srv->eng_rwlock);
    pthread_mutex_unlock(&srv->gen_mu);
    if (srv->agent_pool) {
        q4_agent_pool_set_spill_cache(srv->agent_pool,
                                      new_eng ? q4_engine_prefix_cache(new_eng) : NULL);
        q4_agent_pool_attach_dsp(srv->agent_pool, new_eng);
    }
    if (srv->vis_cache) q4_visual_cache_clear(srv->vis_cache);
    if (srv->v8_orch) q4_v8_orchestrator_reset_session(srv->v8_orch);
    http_wake_select(srv);
    return 0;
}

static void http_get_live_stats_nolock(const q4_http_server_t *srv,
                                       q4_engine_t *eng_safe,
                                       q4_http_live_stats_t *out) {
    memset(out, 0, sizeof(*out));
    if (!srv) return;
    out->running         = (srv->listen_fd >= 0) &&
                           !atomic_load_explicit(&srv->stop, memory_order_acquire);
    out->suspended       = atomic_load_explicit(&srv->suspended, memory_order_acquire);
    out->port            = srv->bound_port;
    snprintf(out->bind_host, sizeof(out->bind_host), "%s",
             srv->host_copy[0] ? srv->host_copy : "127.0.0.1");
    out->active_requests = atomic_load_explicit(&srv->active_requests, memory_order_relaxed);
    out->total_requests  = atomic_load_explicit(&srv->total_requests, memory_order_relaxed);
    out->prewarm_active  = atomic_load_explicit(&srv->prewarm_active, memory_order_acquire);
    bool busy = (!out->suspended) && ((out->active_requests > 0u) || out->prewarm_active);
    if (eng_safe && !out->suspended) {
        q4_turn_timings_t ht;
        bool eng_busy = false;
        q4_engine_get_live_timings(eng_safe, &ht, &eng_busy);
        if (eng_busy) busy = true;
    }
    out->busy = busy;
    uint64_t now_ms      = q4_now_ns() / 1000000ULL;
    uint64_t srv_last_ms = atomic_load_explicit(&srv->last_activity_ns, memory_order_acquire) / 1000000ULL;
    uint64_t eng_last_ms = (eng_safe && !out->suspended) ? q4_engine_last_activity_ms(eng_safe) : 0ULL;
    uint64_t eff_last_ms = (eng_last_ms > srv_last_ms) ? eng_last_ms : srv_last_ms;
    if (busy) {
        out->last_activity_ms = (now_ms > eff_last_ms) ? now_ms : eff_last_ms;
        out->idle_ms          = 0ULL;
    } else {
        out->last_activity_ms = eff_last_ms;
        out->idle_ms          = (now_ms > eff_last_ms) ? (now_ms - eff_last_ms) : 0ULL;
    }
}

void q4_http_get_live_stats(const q4_http_server_t *srv, q4_http_live_stats_t *out) {
    if (!out) return;
    if (!srv) { memset(out, 0, sizeof(*out)); return; }
    q4_http_server_t *msrv = (q4_http_server_t *)srv;
    pthread_rwlock_rdlock(&msrv->eng_rwlock);
    q4_engine_t *eng_safe = atomic_load_explicit(&msrv->suspended, memory_order_acquire) ? NULL : msrv->eng;
    http_get_live_stats_nolock(srv, eng_safe, out);
    pthread_rwlock_unlock(&msrv->eng_rwlock);
}

int q4_http_format_telemetry_json(const q4_http_server_t *srv,
                                  q4_engine_t *eng,
                                  const char *error_msg,
                                  char *out, size_t cap) {
    if (!out || cap < 64u) return -1;
    q4_http_live_stats_t ls;
    http_get_live_stats_nolock(srv, eng, &ls);
    q4_sys_info_t si;
    q4_read_sys_info(&si);

    const bool suspended = ls.suspended;
    q4_engine_t *live_eng = suspended ? NULL : eng;

    q4_turn_timings_t ht;
    memset(&ht, 0, sizeof(ht));
    bool eng_busy = false;
    if (live_eng) {
        q4_engine_get_live_timings(live_eng, &ht, &eng_busy);
    }
    const bool busy = (!suspended) && (ls.busy || eng_busy);
    const q4_hw_info_t *hw = live_eng ? q4_engine_hw_info(live_eng) : NULL;
    q4_engram_ctx_t *eg = live_eng ? q4_engine_engram(live_eng) : NULL;
    double ple_mb = 0.0;
    bool engram_od = false;
    if (eg) {
        q4_engram_stats_t egs;
        q4_engram_get_stats(eg, &egs);
        ple_mb    = egs.cache_ram_mb;
        engram_od = egs.o_direct_active;
    }

    const bool running      = ls.running;
    const bool model_loaded = (!suspended && live_eng != NULL && hw != NULL &&
                               (hw->has_rm_file || hw->vocab_size > 0u));
    const char *backend     = suspended ? "suspended"
                            : ((hw && hw->backend[0]) ? hw->backend : (running ? "cpu-ref" : "stopped"));
    const char *model_name  = (srv && srv->model_copy[0]) ? srv->model_copy : "qwen4-35b-a3b";
    const char *profile     = (hw && hw->quant_profile[0]) ? hw->quant_profile : "";
    const char *bind_host   = ls.bind_host[0] ? ls.bind_host : "127.0.0.1";
    const double dma_buf_mb = hw ? ((double)hw->dma_buf_total_bytes / (1024.0 * 1024.0)) : 0.0;
    const bool has_vision   = (live_eng && q4_engine_vision_path(live_eng) != NULL);
    const bool dsp_avail    = hw ? (strncmp(hw->backend, "hexagon-", 8) == 0) : q4_fastrpc_dl_available();
    const char *err_s       = error_msg ? error_msg : "";
    const char *status_s    = suspended ? "suspended"
                            : (running ? "ok" : (err_s[0] ? "error" : "stopped"));

    sbuf_t b = {0};
    sbuf_puts(&b, "{\"status\":");
    sbuf_json_str(&b, status_s, strlen(status_s));
    sbuf_puts(&b, ",\"running\":");
    sbuf_puts(&b, running ? "true" : "false");
    const bool eng_fault = srv ? atomic_load_explicit(&srv->engine_fault, memory_order_acquire) : false;
    sbuf_puts(&b, ",\"suspended\":");
    sbuf_puts(&b, suspended ? "true" : "false");
    sbuf_puts(&b, ",\"engine_fault\":");
    sbuf_puts(&b, eng_fault ? "true" : "false");
    sbuf_puts(&b, ",\"backend\":");
    sbuf_json_str(&b, backend, strlen(backend));
    sbuf_puts(&b, ",\"model\":");
    sbuf_json_str(&b, model_name, strlen(model_name));
    sbuf_puts(&b, ",\"model_loaded\":");
    sbuf_puts(&b, model_loaded ? "true" : "false");
    sbuf_puts(&b, ",\"model_profile\":");
    sbuf_json_str(&b, profile, strlen(profile));
    sbuf_puts(&b, ",\"bind_host\":");
    sbuf_json_str(&b, bind_host, strlen(bind_host));
    const char *power_s     = (live_eng && q4_engine_get_power_mode(live_eng) != 0u) ? "turbo" : "idle";
    uint64_t last_act_ms    = ls.last_activity_ms;
    uint64_t idle_ms_val    = ls.idle_ms;
    if (!srv && live_eng) {
        last_act_ms = q4_engine_last_activity_ms(live_eng);
        idle_ms_val = busy ? 0ULL : q4_engine_idle_ms(live_eng);
    }
    const uint64_t owner_epoch = srv
        ? atomic_load_explicit(&srv->owner_epoch, memory_order_acquire)
        : (live_eng ? q4_engine_get_owner_epoch(live_eng) : 0ULL);
    const bool lease_active = srv
        ? atomic_load_explicit(&srv->lease_active, memory_order_acquire)
        : false;
    const uint64_t rp_epoch = srv
        ? atomic_load_explicit(&srv->release_proof_epoch, memory_order_acquire)
        : 0ULL;
    const uint32_t rp_bits = srv
        ? atomic_load_explicit(&srv->release_proof_bits, memory_order_acquire)
        : 0u;
    char nums[1024];
    snprintf(nums, sizeof(nums),
             ",\"port\":%u,\"busy\":%s,\"prewarm_active\":%s,\"vision\":%s,\"ple_cache_mb\":%.1f,"
             "\"mem_total_mb\":%.1f,\"mem_avail_mb\":%.1f,\"swap_total_mb\":%.1f,"
             "\"dma_buf_mb\":%.1f,\"vm_rss_mb\":%.1f,"
             "\"active_requests\":%u,\"total_requests\":%llu,"
             "\"last_activity_ms\":%llu,\"idle_ms\":%llu,\"power_mode\":\"%s\","
             "\"owner_epoch\":%llu,\"lease_active\":%s,"
             "\"release_proof\":{\"owner_epoch\":%llu,\"vtcm_released\":%s,"
             "\"hmx_released\":%s,\"vulkan_destroyed\":%s,\"dmabuf_slabs_freed\":%s},"
             "\"last_write_tps\":%.2f,\"last_read_tps\":%.2f,\"last_zero_miss_tps\":%.2f,"
             "\"engram_odirect\":%s,\"dsp_available\":%s,\"error_msg\":",
             (unsigned)ls.port,
             busy ? "true" : "false",
             ls.prewarm_active ? "true" : "false",
             has_vision ? "true" : "false",
             ple_mb,
             si.mem_total_mb,
             si.mem_avail_mb,
             si.swap_total_mb,
             dma_buf_mb,
             si.vm_rss_mb,
             ls.active_requests,
             (unsigned long long)ls.total_requests,
             (unsigned long long)last_act_ms,
             (unsigned long long)idle_ms_val,
             power_s,
             (unsigned long long)owner_epoch,
             lease_active ? "true" : "false",
             (unsigned long long)rp_epoch,
             (rp_bits & 1u) ? "true" : "false",
             (rp_bits & 2u) ? "true" : "false",
             (rp_bits & 4u) ? "true" : "false",
             (rp_bits & 8u) ? "true" : "false",
             ht.write_tok_s,
             ht.read_tok_s,
             ht.zero_miss_tok_s,
             engram_od ? "true" : "false",
             dsp_avail ? "true" : "false");
    sbuf_puts(&b, nums);
    sbuf_json_str(&b, err_s, strlen(err_s));
    sbuf_puts(&b, "}");

    if (!b.data || b.len >= cap) {
        sbuf_free(&b);
        return -1;
    }
    memcpy(out, b.data, b.len + 1u);
    int ret = (int)b.len;
    sbuf_free(&b);
    return ret;
}

void q4_http_destroy(q4_http_server_t *srv) {
    if (!srv) return;
    /* Ensure no detached conn_thread still touches srv or srv->eng before teardown. */
    atomic_store_explicit(&srv->stop, true, memory_order_release);
    http_wake_select(srv);
    if (srv->listen_fd >= 0) shutdown(srv->listen_fd, SHUT_RDWR);
    pthread_mutex_lock(&srv->conn_mu);
    while (srv->active_conns > 0u) {
        pthread_cond_wait(&srv->conn_cv, &srv->conn_mu);
    }
    pthread_mutex_unlock(&srv->conn_mu);

    if (srv->listen_fd >= 0) close(srv->listen_fd);
    if (srv->wake_pipe[0] >= 0) close(srv->wake_pipe[0]);
    if (srv->wake_pipe[1] >= 0) close(srv->wake_pipe[1]);
    q4_v8_endpoints_destroy(srv->v8_ep);
    srv->v8_ep = NULL;
    q4_v8_orchestrator_destroy(srv->v8_orch);
    srv->v8_orch = NULL;
    q4_visual_cache_destroy(srv->vis_cache);
    srv->vis_cache = NULL;
    q4_agent_pool_destroy(srv->agent_pool);
    srv->agent_pool = NULL;
    pthread_rwlock_destroy(&srv->eng_rwlock);
    pthread_mutex_destroy(&srv->gen_mu);
    pthread_cond_destroy(&srv->conn_cv);
    pthread_mutex_destroy(&srv->conn_mu);
    free(srv);
}
