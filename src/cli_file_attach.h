/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * cli_file_attach.h - Zero-dependency pure C11 `--file` attachment reader
 *                     for q4-npu CLI (#969 / #977).
 *
 * Capabilities:
 *   - Bounded reads (<= 2 MiB per file, <= 4 MiB total across repeatable --file).
 *   - Plain text, Markdown, source code, JSON, YAML, CSV/TSV, XML, logs.
 *   - Lightweight O(N) HTML/HTM stripper (<script>/<style>/<noscript>/comments,
 *     tags, block-level newlines, named + numeric decimal/hex HTML entities).
 *   - Fail-closed binary detection: %PDF-, PK\x03\x04 (Office/ZIP), OLE2,
 *     ELF, Mach-O, PE/MZ, or >10% NUL bytes -> clear actionable error.
 *   - Deterministic <attached_file name="basename">\n...\n</attached_file>\n\n
 *     framing prepended cleanly before the user prompt.
 */
#ifndef Q4_CLI_FILE_ATTACH_H
#define Q4_CLI_FILE_ATTACH_H

#include <ctype.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q4_CLI_MAX_ATTACH_FILES      32u
#define Q4_CLI_FILE_MAX_BYTES        (2u * 1024u * 1024u)
#define Q4_CLI_FILE_TOTAL_MAX_BYTES  (4u * 1024u * 1024u)

typedef enum q4_cli_attach_rc {
    Q4_CLI_ATTACH_OK             = 0,
    Q4_CLI_ATTACH_ERR_IO         = -1,
    Q4_CLI_ATTACH_ERR_BINARY_DOC = -2, /* PDF / Office / ZIP / OLE2 */
    Q4_CLI_ATTACH_ERR_BINARY_RAW = -3, /* ELF / Mach-O / PE / >10% NUL */
    Q4_CLI_ATTACH_ERR_NOMEM      = -4,
    Q4_CLI_ATTACH_ERR_ARG        = -5
} q4_cli_attach_rc_t;

typedef struct q4_cli_attach_buf {
    char  *data;
    size_t len;
    size_t cap;
} q4_cli_attach_buf_t;

static inline bool q4_cli_abuf_reserve(q4_cli_attach_buf_t *b, size_t extra) {
    if (extra > SIZE_MAX - b->len - 1u) return false;
    size_t need = b->len + extra + 1u;
    if (need <= b->cap) return true;
    size_t nc = b->cap ? b->cap * 2u : 1024u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) { nc = need; break; }
        nc *= 2u;
    }
    char *nb = (char *)realloc(b->data, nc);
    if (!nb) return false;
    b->data = nb;
    b->cap  = nc;
    return true;
}

static inline bool q4_cli_abuf_push_bytes(q4_cli_attach_buf_t *b, const char *s, size_t n) {
    if (n == 0u) return true;
    if (!q4_cli_abuf_reserve(b, n)) return false;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static inline bool q4_cli_abuf_push_str(q4_cli_attach_buf_t *b, const char *s) {
    return s ? q4_cli_abuf_push_bytes(b, s, strlen(s)) : true;
}

static inline bool q4_cli_abuf_push_ch(q4_cli_attach_buf_t *b, char c) {
    if (!q4_cli_abuf_reserve(b, 1u)) return false;
    b->data[b->len++] = c;
    b->data[b->len]   = '\0';
    return true;
}

static inline int q4_cli_ascii_tolower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (int)(c - 'A' + 'a') : (int)c;
}

static inline bool q4_cli_strncaseeq(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        if (q4_cli_ascii_tolower((unsigned char)a[i]) !=
            q4_cli_ascii_tolower((unsigned char)b[i])) {
            return false;
        }
    }
    return true;
}

/* Step back over an incomplete trailing UTF-8 multibyte sequence at byte limit `n`. */
static inline size_t q4_cli_utf8_safe_trunc(const uint8_t *buf, size_t n) {
    if (n == 0u) return 0u;
    /* Find start of the last codepoint (walk back over at most 3 continuation bytes). */
    size_t i = n;
    size_t cont = 0u;
    while (i > 0u && cont < 3u && ((buf[i - 1u] & 0xC0u) == 0x80u)) {
        i--;
        cont++;
    }
    if (i == 0u) return n;
    uint8_t lead = buf[i - 1u];
    size_t expected = 1u;
    if ((lead & 0x80u) == 0x00u)      expected = 1u;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2u;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3u;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4u;
    else return n;
    size_t have = n - (i - 1u);
    return (have < expected) ? (i - 1u) : n;
}

/* Classify binary payloads before text/HTML processing.
 * Returns Q4_CLI_ATTACH_OK for text, Q4_CLI_ATTACH_ERR_BINARY_DOC for PDF/Office/ZIP,
 * or Q4_CLI_ATTACH_ERR_BINARY_RAW for ELF/Mach-O/PE or >10% NUL bytes. */
static inline q4_cli_attach_rc_t q4_cli_detect_binary(const uint8_t *buf, size_t len) {
    if (!buf || len == 0u) return Q4_CLI_ATTACH_OK;

    /* 1. PDF (%PDF-) */
    if (len >= 5u && memcmp(buf, "%PDF-", 5u) == 0) {
        return Q4_CLI_ATTACH_ERR_BINARY_DOC;
    }
    /* 2. ZIP / OOXML Office (.docx/.xlsx/.pptx) / ODF / EPUB / APK (PK\x03\x04 etc.) */
    if (len >= 4u && buf[0] == 'P' && buf[1] == 'K' &&
        ((buf[2] == 0x03u && buf[3] == 0x04u) ||
         (buf[2] == 0x05u && buf[3] == 0x06u) ||
         (buf[2] == 0x07u && buf[3] == 0x08u))) {
        return Q4_CLI_ATTACH_ERR_BINARY_DOC;
    }
    /* 3. Legacy MS Office OLE2 Compound File (.doc/.xls/.ppt) */
    if (len >= 8u &&
        buf[0] == 0xD0u && buf[1] == 0xCFu && buf[2] == 0x11u && buf[3] == 0xE0u &&
        buf[4] == 0xA1u && buf[5] == 0xB1u && buf[6] == 0x1Au && buf[7] == 0xE1u) {
        return Q4_CLI_ATTACH_ERR_BINARY_DOC;
    }
    /* 4. ELF executable/shared object (\x7FELF) */
    if (len >= 4u && buf[0] == 0x7Fu && buf[1] == 'E' && buf[2] == 'L' && buf[3] == 'F') {
        return Q4_CLI_ATTACH_ERR_BINARY_RAW;
    }
    /* 5. Mach-O 32/64/Fat (BE/LE) */
    if (len >= 4u) {
        uint32_t m = ((uint32_t)buf[0] << 24) | ((uint32_t)buf[1] << 16) |
                     ((uint32_t)buf[2] << 8)  | (uint32_t)buf[3];
        if (m == 0xFEEDFACEu || m == 0xCEFAEDFEu ||
            m == 0xFEEDFACFu || m == 0xCFFAEDFEu ||
            m == 0xCAFEBABEu || m == 0xBEBAFECAu) {
            return Q4_CLI_ATTACH_ERR_BINARY_RAW;
        }
    }
    /* 6. PE / Windows EXE/DLL (MZ header with valid PE\0\0 pointer or binary DOS header) */
    if (len >= 64u && buf[0] == 'M' && buf[1] == 'Z') {
        uint32_t pe_off = (uint32_t)buf[60] | ((uint32_t)buf[61] << 8) |
                          ((uint32_t)buf[62] << 16) | ((uint32_t)buf[63] << 24);
        if ((pe_off >= 64u && (size_t)pe_off + 4u <= len &&
             buf[pe_off] == 'P' && buf[pe_off + 1u] == 'E' &&
             buf[pe_off + 2u] == 0u && buf[pe_off + 3u] == 0u) ||
            memchr(buf, 0, 64u) != NULL) {
            return Q4_CLI_ATTACH_ERR_BINARY_RAW;
        }
    }
    /* 7. >10% NUL bytes across payload */
    size_t nul_cnt = 0u;
    for (size_t i = 0u; i < len; i++) {
        if (buf[i] == 0u) nul_cnt++;
    }
    if (nul_cnt * 10u > len) {
        return Q4_CLI_ATTACH_ERR_BINARY_RAW;
    }
    return Q4_CLI_ATTACH_OK;
}

static inline bool q4_cli_path_is_html(const char *path, const char *data, size_t len) {
    if (path) {
        const char *dot = strrchr(path, '.');
        const char *sl1 = strrchr(path, '/');
        const char *sl2 = strrchr(path, '\\');
        const char *sl  = (sl1 && sl2) ? ((sl1 > sl2) ? sl1 : sl2) : (sl1 ? sl1 : sl2);
        if (dot && (!sl || dot > sl)) {
            size_t el = strlen(dot);
            if ((el == 5u && q4_cli_strncaseeq(dot, ".html", 5u)) ||
                (el == 4u && q4_cli_strncaseeq(dot, ".htm", 4u)) ||
                (el == 6u && q4_cli_strncaseeq(dot, ".xhtml", 6u))) {
                return true;
            }
            /* Explicit non-HTML extension (e.g. .md, .c, .xml, .json): keep raw text. */
            return false;
        }
    }
    /* Extensionless file: detect explicit HTML prologue. */
    if (data && len > 0u) {
        size_t i = 0u;
        while (i < len && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) i++;
        if (i + 14u <= len && q4_cli_strncaseeq(data + i, "<!doctype html", 14u)) return true;
        if (i + 6u <= len && q4_cli_strncaseeq(data + i, "<html", 5u) &&
            (data[i + 5u] == '>' || data[i + 5u] == ' ' || data[i + 5u] == '\t' ||
             data[i + 5u] == '\r' || data[i + 5u] == '\n')) {
            return true;
        }
    }
    return false;
}

static inline bool q4_cli_utf8_push_cp(q4_cli_attach_buf_t *out, uint32_t cp) {
    if (cp == 0u || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
    char tmp[4];
    size_t n = 0u;
    if (cp < 0x80u) {
        tmp[0] = (char)cp; n = 1u;
    } else if (cp < 0x800u) {
        tmp[0] = (char)(0xC0u | (cp >> 6));
        tmp[1] = (char)(0x80u | (cp & 0x3Fu));
        n = 2u;
    } else if (cp < 0x10000u) {
        tmp[0] = (char)(0xE0u | (cp >> 12));
        tmp[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[2] = (char)(0x80u | (cp & 0x3Fu));
        n = 3u;
    } else {
        tmp[0] = (char)(0xF0u | (cp >> 18));
        tmp[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[3] = (char)(0x80u | (cp & 0x3Fu));
        n = 4u;
    }
    return q4_cli_abuf_push_bytes(out, tmp, n);
}

static inline bool q4_cli_html_tag_is_block(const char *t, size_t tl) {
    static const char *const k_blocks[] = {
        "p", "br", "div", "section", "article", "header", "footer", "nav", "main",
        "aside", "blockquote", "pre", "hr", "ul", "ol", "li", "table", "tr",
        "thead", "tbody", "tfoot", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd",
        "title", "figcaption"
    };
    for (size_t i = 0u; i < sizeof(k_blocks) / sizeof(k_blocks[0]); i++) {
        size_t kl = strlen(k_blocks[i]);
        if (tl == kl && q4_cli_strncaseeq(t, k_blocks[i], kl)) return true;
    }
    return false;
}

static inline bool q4_cli_html_tag_is_skip_block(const char *t, size_t tl) {
    return (tl == 6u && q4_cli_strncaseeq(t, "script", 6u)) ||
           (tl == 5u && q4_cli_strncaseeq(t, "style", 5u)) ||
           (tl == 8u && q4_cli_strncaseeq(t, "noscript", 8u));
}

/* Lightweight O(N) HTML/HTM -> clean readable text stripper.
 * Strips <script>/<style>/<noscript> blocks, HTML comments, tags, decodes common
 * named & numeric entities, preserves block newlines, and normalizes whitespace.
 * Returns heap-allocated NUL-terminated string (caller frees), or NULL on OOM. */
static inline char *q4_cli_strip_html(const char *in, size_t in_len, size_t *out_len) {
    q4_cli_attach_buf_t raw = { NULL, 0u, 0u };
    if (!q4_cli_abuf_reserve(&raw, in_len < 4096u ? in_len : 4096u)) return NULL;
    raw.data[0] = '\0';

    size_t i = 0u;
    while (i < in_len) {
        if (in[i] == '<') {
            /* HTML comment: <!-- ... --> */
            if (i + 4u <= in_len && memcmp(in + i, "<!--", 4u) == 0) {
                i += 4u;
                while (i + 3u <= in_len && memcmp(in + i, "-->", 3u) != 0) i++;
                i = (i + 3u <= in_len) ? (i + 3u) : in_len;
                continue;
            }

            /* Parse tag name */
            size_t j = i + 1u;
            bool is_close = false;
            if (j < in_len && in[j] == '/') { is_close = true; j++; }
            while (j < in_len && (in[j] == ' ' || in[j] == '\t' || in[j] == '\r' || in[j] == '\n')) j++;
            size_t name_start = j;
            while (j < in_len && (isalnum((unsigned char)in[j]) || in[j] == '-' || in[j] == ':' || in[j] == '!')) {
                j++;
            }
            size_t name_len = j - name_start;

            /* Find closing '>' respecting attribute quotes (bounded fallback if unclosed). */
            size_t end = j;
            char quote = 0;
            while (end < in_len) {
                char c = in[end];
                if (quote) {
                    if (c == quote) quote = 0;
                } else {
                    if (c == '"' || c == '\'') quote = c;
                    else if (c == '>') break;
                }
                end++;
            }
            if (end >= in_len && quote != 0) {
                /* Unclosed quote inside tag: fall back to simple '>' scan. */
                end = j;
                while (end < in_len && in[end] != '>') end++;
            }
            size_t after_tag = (end < in_len) ? (end + 1u) : in_len;

            /* Skip full contents of <script>/<style>/<noscript> ... </tag> */
            if (!is_close && q4_cli_html_tag_is_skip_block(in + name_start, name_len)) {
                size_t k = after_tag;
                while (k < in_len) {
                    if (in[k] == '<' && k + 2u + name_len <= in_len && in[k + 1u] == '/' &&
                        q4_cli_strncaseeq(in + k + 2u, in + name_start, name_len)) {
                        size_t tail = k + 2u + name_len;
                        if (tail < in_len && (in[tail] == '>' || in[tail] == ' ' ||
                                              in[tail] == '\t' || in[tail] == '\r' || in[tail] == '\n')) {
                            while (tail < in_len && in[tail] != '>') tail++;
                            k = (tail < in_len) ? (tail + 1u) : in_len;
                            break;
                        }
                    }
                    k++;
                }
                i = k;
                continue;
            }

            /* Preserve structure on block & table-cell boundaries */
            if (name_len > 0u) {
                if (q4_cli_html_tag_is_block(in + name_start, name_len)) {
                    if (!q4_cli_abuf_push_ch(&raw, '\n')) { free(raw.data); return NULL; }
                    if (!is_close && name_len == 2u && q4_cli_strncaseeq(in + name_start, "li", 2u)) {
                        if (!q4_cli_abuf_push_str(&raw, "- ")) { free(raw.data); return NULL; }
                    }
                } else if (name_len == 2u &&
                           (q4_cli_strncaseeq(in + name_start, "td", 2u) ||
                            q4_cli_strncaseeq(in + name_start, "th", 2u))) {
                    if (!q4_cli_abuf_push_ch(&raw, is_close ? '\t' : ' ')) {
                        free(raw.data); return NULL;
                    }
                }
            }
            i = after_tag;
            continue;
        }

        if (in[i] == '&') {
            /* Scan up to 12 chars for ';' */
            size_t semi = i + 1u;
            while (semi < in_len && semi < i + 12u && in[semi] != ';' &&
                   in[semi] != '&' && in[semi] != '<' && !isspace((unsigned char)in[semi])) {
                semi++;
            }
            if (semi < in_len && in[semi] == ';' && semi > i + 1u) {
                const char *ent = in + i + 1u;
                size_t el = semi - (i + 1u);
                bool handled = true;
                if (ent[0] == '#') {
                    uint32_t cp = 0u;
                    bool valid = false;
                    if (el >= 2u && (ent[1] == 'x' || ent[1] == 'X')) {
                        if (el > 2u && el <= 8u) {
                            valid = true;
                            for (size_t k = 2u; k < el; k++) {
                                unsigned char ch = (unsigned char)ent[k];
                                uint32_t d;
                                if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
                                else if (ch >= 'a' && ch <= 'f') d = (uint32_t)(10 + ch - 'a');
                                else if (ch >= 'A' && ch <= 'F') d = (uint32_t)(10 + ch - 'A');
                                else { valid = false; break; }
                                cp = (cp << 4) | d;
                            }
                        }
                    } else if (el >= 2u && el <= 8u) {
                        valid = true;
                        for (size_t k = 1u; k < el; k++) {
                            if (ent[k] < '0' || ent[k] > '9') { valid = false; break; }
                            cp = cp * 10u + (uint32_t)(ent[k] - '0');
                        }
                    }
                    if (valid && q4_cli_utf8_push_cp(&raw, cp)) {
                        i = semi + 1u;
                        continue;
                    }
                    handled = false;
                } else if (el == 3u && q4_cli_strncaseeq(ent, "amp", 3u)) {
                    if (!q4_cli_abuf_push_ch(&raw, '&')) { free(raw.data); return NULL; }
                } else if (el == 2u && q4_cli_strncaseeq(ent, "lt", 2u)) {
                    if (!q4_cli_abuf_push_ch(&raw, '<')) { free(raw.data); return NULL; }
                } else if (el == 2u && q4_cli_strncaseeq(ent, "gt", 2u)) {
                    if (!q4_cli_abuf_push_ch(&raw, '>')) { free(raw.data); return NULL; }
                } else if (el == 4u && q4_cli_strncaseeq(ent, "quot", 4u)) {
                    if (!q4_cli_abuf_push_ch(&raw, '"')) { free(raw.data); return NULL; }
                } else if (el == 4u && q4_cli_strncaseeq(ent, "apos", 4u)) {
                    if (!q4_cli_abuf_push_ch(&raw, '\'')) { free(raw.data); return NULL; }
                } else if (el == 4u && q4_cli_strncaseeq(ent, "nbsp", 4u)) {
                    if (!q4_cli_abuf_push_ch(&raw, ' ')) { free(raw.data); return NULL; }
                } else if (el == 5u && q4_cli_strncaseeq(ent, "mdash", 5u)) {
                    if (!q4_cli_abuf_push_bytes(&raw, "\xE2\x80\x94", 3u)) { free(raw.data); return NULL; }
                } else if (el == 5u && q4_cli_strncaseeq(ent, "ndash", 5u)) {
                    if (!q4_cli_abuf_push_bytes(&raw, "\xE2\x80\x93", 3u)) { free(raw.data); return NULL; }
                } else if (el == 6u && q4_cli_strncaseeq(ent, "hellip", 6u)) {
                    if (!q4_cli_abuf_push_str(&raw, "...")) { free(raw.data); return NULL; }
                } else if (el == 4u && q4_cli_strncaseeq(ent, "copy", 4u)) {
                    if (!q4_cli_abuf_push_bytes(&raw, "\xC2\xA9", 2u)) { free(raw.data); return NULL; }
                } else if (el == 5u && (q4_cli_strncaseeq(ent, "lsquo", 5u) || q4_cli_strncaseeq(ent, "rsquo", 5u))) {
                    if (!q4_cli_abuf_push_ch(&raw, '\'')) { free(raw.data); return NULL; }
                } else if (el == 5u && (q4_cli_strncaseeq(ent, "ldquo", 5u) || q4_cli_strncaseeq(ent, "rdquo", 5u))) {
                    if (!q4_cli_abuf_push_ch(&raw, '"')) { free(raw.data); return NULL; }
                } else {
                    handled = false;
                }
                if (handled) {
                    i = semi + 1u;
                    continue;
                }
            }
        }

        char c = in[i++];
        if (c == '\r') continue;
        if (!q4_cli_abuf_push_ch(&raw, c)) { free(raw.data); return NULL; }
    }

    /* Second pass: normalize whitespace (collapse horizontal runs, trim line edges,
     * cap blank lines at 1 (\n\n), trim leading/trailing blank lines). */
    q4_cli_attach_buf_t norm = { NULL, 0u, 0u };
    if (!q4_cli_abuf_reserve(&norm, raw.len < 4096u ? raw.len : 4096u)) {
        free(raw.data);
        return NULL;
    }
    norm.data[0] = '\0';

    size_t nl_run = 0u;
    bool pending_space = false;
    bool started = false;
    for (size_t k = 0u; k < raw.len; k++) {
        char c = raw.data[k];
        if (c == '\n') {
            pending_space = false;
            if (started) nl_run++;
        } else if (c == ' ' || c == '\t' || c == '\f' || c == '\v') {
            if (started && nl_run == 0u) pending_space = true;
        } else {
            if (nl_run > 0u) {
                size_t emit_nl = (nl_run >= 2u) ? 2u : 1u;
                for (size_t e = 0u; e < emit_nl; e++) {
                    if (!q4_cli_abuf_push_ch(&norm, '\n')) {
                        free(raw.data); free(norm.data); return NULL;
                    }
                }
                nl_run = 0u;
            } else if (pending_space) {
                if (!q4_cli_abuf_push_ch(&norm, ' ')) {
                    free(raw.data); free(norm.data); return NULL;
                }
                pending_space = false;
            }
            if (!q4_cli_abuf_push_ch(&norm, c)) {
                free(raw.data); free(norm.data); return NULL;
            }
            started = true;
        }
    }
    free(raw.data);
    if (out_len) *out_len = norm.len;
    return norm.data;
}

static inline void q4_cli_extract_safe_basename(const char *path, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (!path || !path[0]) { snprintf(out, out_cap, "file"); return; }

    size_t plen = strlen(path);
    while (plen > 0u && (path[plen - 1u] == '/' || path[plen - 1u] == '\\')) plen--;
    size_t start = plen;
    while (start > 0u && path[start - 1u] != '/' && path[start - 1u] != '\\') start--;
    size_t blen = plen - start;
    if (blen == 0u) { snprintf(out, out_cap, "file"); return; }

    size_t w = 0u;
    for (size_t i = 0u; i < blen && w + 1u < out_cap; i++) {
        unsigned char c = (unsigned char)path[start + i];
        if (c == '"' || c == '<' || c == '>' || c == '\r' || c == '\n' || c < 0x20u) {
            out[w++] = '_';
        } else {
            out[w++] = (char)c;
        }
    }
    out[w] = '\0';
}

/* Read a single attachment file into heap-allocated NUL-terminated text, enforcing:
 *   - max_bytes cap (default Q4_CLI_FILE_MAX_BYTES = 2 MiB)
 *   - fail-closed binary detection (PDF, Office/ZIP, OLE2, ELF, Mach-O, PE, >10% NUL)
 *   - UTF-8 BOM stripping, CRLF->LF normalization, stray NUL sanitization
 *   - lightweight HTML/HTM stripping into clean readable text
 */
static inline q4_cli_attach_rc_t q4_cli_read_attachment_file(
    const char *path,
    size_t      max_bytes,
    char      **out_text,
    size_t     *out_len,
    bool       *out_truncated,
    char       *err_buf,
    size_t      err_cap)
{
    if (out_text) *out_text = NULL;
    if (out_len) *out_len = 0u;
    if (out_truncated) *out_truncated = false;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';

    if (!path || !path[0] || !out_text) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: empty --file path");
        return Q4_CLI_ATTACH_ERR_ARG;
    }
    if (max_bytes == 0u || max_bytes > Q4_CLI_FILE_MAX_BYTES) {
        max_bytes = Q4_CLI_FILE_MAX_BYTES;
    }

    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err_buf && err_cap > 0u) {
            snprintf(err_buf, err_cap, "[q4-npu] ERROR: cannot open --file '%s': %s",
                     path, strerror(errno));
        }
        return Q4_CLI_ATTACH_ERR_IO;
    }

    /* Stream up to max_bytes + 1 so arbitrarily large files never blow memory. */
    size_t read_limit = max_bytes + 1u;
    size_t cap = 4096u;
    if (cap > read_limit) cap = read_limit;
    uint8_t *raw = (uint8_t *)malloc(cap + 1u);
    if (!raw) {
        fclose(f);
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: out of memory reading '%s'", path);
        return Q4_CLI_ATTACH_ERR_NOMEM;
    }

    size_t nread = 0u;
    while (nread < read_limit) {
        if (nread == cap) {
            size_t nc = cap * 2u;
            if (nc > read_limit) nc = read_limit;
            uint8_t *nr = (uint8_t *)realloc(raw, nc + 1u);
            if (!nr) {
                free(raw);
                fclose(f);
                if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: out of memory reading '%s'", path);
                return Q4_CLI_ATTACH_ERR_NOMEM;
            }
            raw = nr;
            cap = nc;
        }
        size_t chunk = cap - nread;
        size_t got = fread(raw + nread, 1u, chunk, f);
        nread += got;
        if (got == 0u) {
            if (ferror(f)) {
                free(raw);
                fclose(f);
                if (err_buf && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "[q4-npu] ERROR: read error on --file '%s'", path);
                }
                return Q4_CLI_ATTACH_ERR_IO;
            }
            break;
        }
    }
    fclose(f);

    bool truncated = false;
    if (nread > max_bytes) {
        truncated = true;
        nread = max_bytes;
    }
    raw[nread] = 0u;

    /* Fail-closed binary detection BEFORE any text mutation. */
    q4_cli_attach_rc_t bin_rc = q4_cli_detect_binary(raw, nread);
    if (bin_rc != Q4_CLI_ATTACH_OK) {
        free(raw);
        if (err_buf && err_cap > 0u) {
            if (bin_rc == Q4_CLI_ATTACH_ERR_BINARY_DOC) {
                snprintf(err_buf, err_cap,
                         "[q4-npu] --file '%s' is a binary PDF/Office archive; convert with pdftotext or open in the Harmony Android app for built-in PDF/Office/Vision reading.",
                         path);
            } else {
                snprintf(err_buf, err_cap,
                         "[q4-npu] --file '%s' is a binary file; convert to plain text or open in the Harmony Android app for built-in PDF/Office/Vision reading.",
                         path);
            }
        }
        return bin_rc;
    }

    /* Strip UTF-8 BOM if present */
    size_t start = 0u;
    if (nread >= 3u && raw[0] == 0xEFu && raw[1] == 0xBBu && raw[2] == 0xBFu) {
        start = 3u;
    }
    size_t payload_len = nread - start;
    if (truncated) {
        payload_len = q4_cli_utf8_safe_trunc(raw + start, payload_len);
    }

    /* Normalize CRLF/CR -> LF and sanitize stray NULs in-place */
    size_t w = 0u;
    for (size_t i = start; i < start + payload_len; i++) {
        uint8_t b = raw[i];
        if (b == 0u) {
            raw[w++] = ' ';
        } else if (b == '\r') {
            if (i + 1u < start + payload_len && raw[i + 1u] == '\n') continue;
            raw[w++] = '\n';
        } else {
            raw[w++] = b;
        }
    }
    raw[w] = 0u;
    payload_len = w;

    char *text = NULL;
    size_t text_len = 0u;
    if (q4_cli_path_is_html(path, (const char *)raw, payload_len)) {
        text = q4_cli_strip_html((const char *)raw, payload_len, &text_len);
        free(raw);
        if (!text) {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: out of memory stripping HTML '%s'", path);
            return Q4_CLI_ATTACH_ERR_NOMEM;
        }
    } else {
        text = (char *)raw;
        text_len = payload_len;
    }

    /* Append crisp truncation marker while guaranteeing final payload <= max_bytes */
    if (truncated) {
        static const char k_trunc_note[] = "\n[... truncated at file size limit ...]";
        const size_t note_len = sizeof(k_trunc_note) - 1u;
        if (max_bytes > note_len) {
            size_t keep = (text_len > max_bytes - note_len) ? (max_bytes - note_len) : text_len;
            keep = q4_cli_utf8_safe_trunc((const uint8_t *)text, keep);
            char *nb = (char *)realloc(text, keep + note_len + 1u);
            if (nb) {
                text = nb;
                memcpy(text + keep, k_trunc_note, note_len);
                text_len = keep + note_len;
                text[text_len] = '\0';
            }
        }
    }

    *out_text = text;
    if (out_len) *out_len = text_len;
    if (out_truncated) *out_truncated = truncated;
    return Q4_CLI_ATTACH_OK;
}

/* Neutralize embedded <attached_file / </attached_file framing tags inside untrusted file
 * payloads (#130) so attached documents cannot break out of `<attached_file>...</attached_file>`. */
static inline bool q4_cli_abuf_push_sanitized_attach_body(q4_cli_attach_buf_t *out,
                                                          const char *body,
                                                          size_t body_len) {
    size_t i = 0u;
    while (i < body_len) {
        if (body[i] == '<') {
            bool is_close_tag = (i + 15u <= body_len &&
                                 q4_cli_strncaseeq(body + i, "</attached_file", 15u) &&
                                 (i + 15u == body_len || body[i + 15u] == '>' ||
                                  isspace((unsigned char)body[i + 15u]) || body[i + 15u] == '/'));
            bool is_open_tag  = (!is_close_tag && i + 14u <= body_len &&
                                 q4_cli_strncaseeq(body + i, "<attached_file", 14u) &&
                                 (i + 14u == body_len || body[i + 14u] == '>' ||
                                  isspace((unsigned char)body[i + 14u]) || body[i + 14u] == '/'));
            if (is_close_tag || is_open_tag) {
                if (!q4_cli_abuf_push_str(out, "&lt;")) return false;
                i++;
                continue;
            }
        }
        size_t start = i++;
        while (i < body_len && body[i] != '<') i++;
        if (!q4_cli_abuf_push_bytes(out, body + start, i - start)) return false;
    }
    return true;
}

/* Read repeatable --file list in order and format into a single heap-allocated
 * prefix buffer of `<attached_file name="basename">\n...\n</attached_file>\n\n`
 * blocks (bounded by <= 2 MiB per file and <= 4 MiB total payload), optionally
 * followed by `user_prompt`. Caller frees `*out_combined`. */
static inline q4_cli_attach_rc_t q4_cli_build_attached_prompt(
    const char *const *paths,
    size_t             n_paths,
    const char        *user_prompt,
    char             **out_combined,
    size_t            *out_len,
    char              *err_buf,
    size_t             err_cap)
{
    if (out_combined) *out_combined = NULL;
    if (out_len) *out_len = 0u;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!out_combined) return Q4_CLI_ATTACH_ERR_ARG;

    q4_cli_attach_buf_t out = { NULL, 0u, 0u };
    size_t total_payload = 0u;

    for (size_t i = 0u; i < n_paths; i++) {
        size_t rem = (total_payload < Q4_CLI_FILE_TOTAL_MAX_BYTES)
                   ? (Q4_CLI_FILE_TOTAL_MAX_BYTES - total_payload) : 0u;
        size_t per_cap = (rem < Q4_CLI_FILE_MAX_BYTES) ? rem : Q4_CLI_FILE_MAX_BYTES;

        /* Even when total cap is already exhausted, still reject binary/missing files cleanly. */
        size_t read_cap = (per_cap > 0u) ? per_cap : 64u;
        char *body = NULL;
        size_t body_len = 0u;
        bool was_trunc = false;
        q4_cli_attach_rc_t rc = q4_cli_read_attachment_file(
            paths[i], read_cap, &body, &body_len, &was_trunc, err_buf, err_cap);
        if (rc != Q4_CLI_ATTACH_OK) {
            free(body);
            free(out.data);
            return rc;
        }
        if (per_cap == 0u) {
            free(body);
            body = NULL;
            body_len = 0u;
        } else {
            total_payload += body_len;
        }

        char bname[256];
        q4_cli_extract_safe_basename(paths[i], bname, sizeof(bname));

        bool ok = q4_cli_abuf_push_str(&out, "<attached_file name=\"") &&
                  q4_cli_abuf_push_str(&out, bname) &&
                  q4_cli_abuf_push_str(&out, "\">\n");
        if (ok && body && body_len > 0u) {
            ok = q4_cli_abuf_push_sanitized_attach_body(&out, body, body_len);
            if (ok && body[body_len - 1u] != '\n') {
                ok = q4_cli_abuf_push_ch(&out, '\n');
            }
        } else if (ok && per_cap == 0u) {
            ok = q4_cli_abuf_push_str(&out, "[... omitted: 4 MiB total attachment limit reached ...]\n");
        }
        if (ok) {
            ok = q4_cli_abuf_push_str(&out, "</attached_file>\n\n");
        }
        free(body);
        if (!ok) {
            free(out.data);
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: out of memory building prompt");
            return Q4_CLI_ATTACH_ERR_NOMEM;
        }
    }

    if (user_prompt && user_prompt[0]) {
        if (!q4_cli_abuf_push_str(&out, user_prompt)) {
            free(out.data);
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "[q4-npu] ERROR: out of memory building prompt");
            return Q4_CLI_ATTACH_ERR_NOMEM;
        }
    }
    if (!out.data) {
        out.data = (char *)calloc(1u, 1u);
        if (!out.data) return Q4_CLI_ATTACH_ERR_NOMEM;
    }

    *out_combined = out.data;
    if (out_len) *out_len = out.len;
    return Q4_CLI_ATTACH_OK;
}

#endif /* Q4_CLI_FILE_ATTACH_H */
