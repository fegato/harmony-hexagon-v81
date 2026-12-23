/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * grammar_fsm.c - Zero-Allocation JSON / CUA Action-FSM Grammar Sampler (v2.1 W4B-2)
 *
 * Implements:
 *   1. Strict RFC 8259 JSON byte-level pushdown automaton (PDA) with bounded nesting
 *      depth (32), full string escape + \uXXXX validation, strict number grammar,
 *      exact true/false/null literals, zero trailing commas, and clean EOS termination.
 *   2. CUA Action-FSM specialization (--grammar-cua): constrains root object to
 *      {"action":"<verb>", ...} with 12 canonical Android CUA verbs and typed parameter
 *      keys (numbers / strings / nested params object).
 *   3. One-time vocabulary classification into compact 1-bit-per-token bitsets +
 *      small starter-class candidate lists -> < 100 us/tok mask generation on V=248,320
 *      with ZERO malloc/free in the decode loop!
 *   4. Deterministic forced-token fast-forwarding + speculative draft guidance
 *      (injects forced structural tokens into DFlash2/MTP drafts & truncates illegal
 *      trailing drafts before target verify -> 0% malformed JSON!).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

/* ============================================================================
 * 1. Mode String Helpers
 * ============================================================================ */
const char *q4_grammar_mode_to_str(q4_grammar_mode_t m) {
    if (m == Q4_GRAMMAR_JSON) return "json";
    if (m == Q4_GRAMMAR_CUA)  return "cua";
    return "off";
}

bool q4_grammar_mode_from_str(const char *s, q4_grammar_mode_t *out) {
    if (!s || !out) return false;
    if (strcasecmp(s, "off") == 0 || strcasecmp(s, "none") == 0 || strcmp(s, "0") == 0) {
        *out = Q4_GRAMMAR_OFF;
        return true;
    }
    if (strcasecmp(s, "json") == 0 || strcasecmp(s, "json_object") == 0) {
        *out = Q4_GRAMMAR_JSON;
        return true;
    }
    if (strcasecmp(s, "cua") == 0 || strcasecmp(s, "cua_action") == 0) {
        *out = Q4_GRAMMAR_CUA;
        return true;
    }
    return false;
}

/* ============================================================================
 * 2. Strict RFC 8259 JSON + CUA Action-FSM Byte-Level Pushdown Automaton
 * ============================================================================ */
enum {
    GFSM_PRE_THINK = 0,
    GFSM_ROOT_START,
    GFSM_OBJ_KEY_OR_CLOSE,
    GFSM_OBJ_KEY_REQUIRED,
    GFSM_OBJ_COLON,
    GFSM_EXPECT_VALUE,
    GFSM_ARR_VAL_OR_CLOSE,
    GFSM_AFTER_VALUE,
    GFSM_IN_STR,
    GFSM_IN_STR_ESC,
    GFSM_IN_STR_UHEX,
    GFSM_NUM_SIGN,
    GFSM_NUM_ZERO,
    GFSM_NUM_INT,
    GFSM_NUM_DOT,
    GFSM_NUM_FRAC,
    GFSM_NUM_EXP_SIGN,
    GFSM_NUM_EXP_DIG0,
    GFSM_NUM_EXP,
    GFSM_IN_LIT,
    GFSM_DONE,
    GFSM_INVALID
};

enum {
    GFSM_STK_OBJ = 1,
    GFSM_STK_ARR = 2
};

enum {
    CUA_VAL_ANY    = 0,
    CUA_VAL_ACTION = 1,
    CUA_VAL_NUM    = 2,
    CUA_VAL_STR    = 3,
    CUA_VAL_OBJ    = 4
};

#define GFSM_MAX_WS_RUN 8u

static const char *const k_lits[3] = { "true", "false", "null" };
static const uint8_t     k_lit_lens[3] = { 4u, 5u, 4u };

static const char *const k_cua_actions[] = {
    "tap", "double_tap", "long_press", "swipe", "type", "key",
    "scroll", "open_app", "back", "home", "wait", "done"
};
static const size_t k_n_cua_actions = sizeof(k_cua_actions) / sizeof(k_cua_actions[0]);

typedef struct cua_key_spec {
    const char *name;
    uint8_t     val_kind;
} cua_key_spec_t;

static const cua_key_spec_t k_cua_keys[] = {
    { "x",          CUA_VAL_NUM },
    { "y",          CUA_VAL_NUM },
    { "x2",         CUA_VAL_NUM },
    { "y2",         CUA_VAL_NUM },
    { "dx",         CUA_VAL_NUM },
    { "dy",         CUA_VAL_NUM },
    { "ms",         CUA_VAL_NUM },
    { "amount",     CUA_VAL_NUM },
    { "confidence", CUA_VAL_NUM },
    { "text",       CUA_VAL_STR },
    { "key",        CUA_VAL_STR },
    { "package",    CUA_VAL_STR },
    { "direction",  CUA_VAL_STR },
    { "reason",     CUA_VAL_STR },
    { "element_id", CUA_VAL_STR },
    { "params",     CUA_VAL_OBJ }
};
static const size_t k_n_cua_keys = sizeof(k_cua_keys) / sizeof(k_cua_keys[0]);

static inline bool is_json_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\n' || c == '\r');
}

static inline bool is_hex_byte(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline bool is_digit_byte(uint8_t c) {
    return (c >= '0' && c <= '9');
}

static bool cua_is_prefix_of_action(const char *buf, uint8_t len) {
    for (size_t i = 0u; i < k_n_cua_actions; i++) {
        if (strncmp(k_cua_actions[i], buf, len) == 0) return true;
    }
    return false;
}

static bool cua_is_exact_action(const char *buf, uint8_t len) {
    for (size_t i = 0u; i < k_n_cua_actions; i++) {
        if (strlen(k_cua_actions[i]) == len && memcmp(k_cua_actions[i], buf, len) == 0) {
            return true;
        }
    }
    return false;
}

static bool cua_is_prefix_of_key(const char *buf, uint8_t len) {
    for (size_t i = 0u; i < k_n_cua_keys; i++) {
        if (strncmp(k_cua_keys[i].name, buf, len) == 0) return true;
    }
    return false;
}

static int cua_exact_key_kind(const char *buf, uint8_t len) {
    for (size_t i = 0u; i < k_n_cua_keys; i++) {
        if (strlen(k_cua_keys[i].name) == len && memcmp(k_cua_keys[i].name, buf, len) == 0) {
            return (int)k_cua_keys[i].val_kind;
        }
    }
    return -1;
}

static inline void pda_init_state(q4_gfsm_state_t *st, q4_grammar_mode_t mode, bool allow_think) {
    memset(st, 0, sizeof(*st));
    st->phase    = allow_think ? (uint8_t)GFSM_PRE_THINK : (uint8_t)GFSM_ROOT_START;
    st->cua_mode = (mode == Q4_GRAMMAR_CUA) ? 1u : 0u;
}

static inline bool pda_finish_value(q4_gfsm_state_t *st) {
    st->ws_run = 0u;
    if (st->depth == 1u && st->cua_mode) {
        st->cua_expect_kind = CUA_VAL_ANY;
    }
    st->phase = (st->depth == 0u) ? (uint8_t)GFSM_DONE : (uint8_t)GFSM_AFTER_VALUE;
    return true;
}

static bool pda_start_value(q4_gfsm_state_t *st, uint8_t c) {
    const uint8_t cua_k = (st->cua_mode && st->depth == 1u) ? st->cua_expect_kind : (uint8_t)CUA_VAL_ANY;
    if (c == '"') {
        if (cua_k == CUA_VAL_NUM || cua_k == CUA_VAL_OBJ) return false;
        st->phase       = GFSM_IN_STR;
        st->str_is_key  = 0u;
        st->cua_buf_len = 0u;
        st->ws_run      = 0u;
        return true;
    }
    if (c == '{') {
        if (cua_k == CUA_VAL_ACTION || cua_k == CUA_VAL_NUM || cua_k == CUA_VAL_STR) return false;
        if (st->depth >= Q4_GFSM_MAX_DEPTH) return false;
        st->stack[st->depth++] = GFSM_STK_OBJ;
        st->phase  = GFSM_OBJ_KEY_OR_CLOSE;
        st->ws_run = 0u;
        return true;
    }
    if (c == '[') {
        if (cua_k != CUA_VAL_ANY) return false;
        if (st->depth >= Q4_GFSM_MAX_DEPTH) return false;
        st->stack[st->depth++] = GFSM_STK_ARR;
        st->phase  = GFSM_ARR_VAL_OR_CLOSE;
        st->ws_run = 0u;
        return true;
    }
    if (c == '-') {
        if (cua_k == CUA_VAL_ACTION || cua_k == CUA_VAL_STR || cua_k == CUA_VAL_OBJ) return false;
        st->phase  = GFSM_NUM_SIGN;
        st->ws_run = 0u;
        return true;
    }
    if (c == '0') {
        if (cua_k == CUA_VAL_ACTION || cua_k == CUA_VAL_STR || cua_k == CUA_VAL_OBJ) return false;
        st->phase  = GFSM_NUM_ZERO;
        st->ws_run = 0u;
        return true;
    }
    if (c >= '1' && c <= '9') {
        if (cua_k == CUA_VAL_ACTION || cua_k == CUA_VAL_STR || cua_k == CUA_VAL_OBJ) return false;
        st->phase  = GFSM_NUM_INT;
        st->ws_run = 0u;
        return true;
    }
    if (c == 't' || c == 'f' || c == 'n') {
        if (cua_k != CUA_VAL_ANY) return false;
        st->phase   = GFSM_IN_LIT;
        st->lit_id  = (c == 't') ? 0u : ((c == 'f') ? 1u : 2u);
        st->lit_pos = 1u;
        st->ws_run  = 0u;
        return true;
    }
    return false;
}

static bool pda_feed_byte(q4_gfsm_state_t *st, uint8_t c) {
retry_after_num:
    switch (st->phase) {
        case GFSM_PRE_THINK:
            return true;

        case GFSM_ROOT_START:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false; /* #1408 W4D-3: canonical compact CUA JSON */
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (c == '{') {
                st->stack[0] = GFSM_STK_OBJ;
                st->depth    = 1u;
                st->phase    = GFSM_OBJ_KEY_OR_CLOSE;
                st->ws_run   = 0u;
                return true;
            }
            return false;

        case GFSM_OBJ_KEY_OR_CLOSE:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false;
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (c == '"') {
                st->phase       = GFSM_IN_STR;
                st->str_is_key  = 1u;
                st->cua_buf_len = 0u;
                st->ws_run      = 0u;
                return true;
            }
            if (c == '}') {
                if (st->cua_mode && st->depth == 1u && !st->cua_has_action) return false;
                if (st->depth == 0u || st->stack[st->depth - 1u] != GFSM_STK_OBJ) return false;
                st->depth--;
                return pda_finish_value(st);
            }
            return false;

        case GFSM_OBJ_KEY_REQUIRED:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false;
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (c == '"') {
                st->phase       = GFSM_IN_STR;
                st->str_is_key  = 1u;
                st->cua_buf_len = 0u;
                st->ws_run      = 0u;
                return true;
            }
            return false;

        case GFSM_OBJ_COLON:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false; /* #1408 W4D-3: forbid stray space before ':' */
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (c == ':') {
                st->phase  = GFSM_EXPECT_VALUE;
                st->ws_run = 0u;
                return true;
            }
            return false;

        case GFSM_EXPECT_VALUE:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false;
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            return pda_start_value(st, c);

        case GFSM_ARR_VAL_OR_CLOSE:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false;
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (c == ']') {
                if (st->depth == 0u || st->stack[st->depth - 1u] != GFSM_STK_ARR) return false;
                st->depth--;
                return pda_finish_value(st);
            }
            return pda_start_value(st, c);

        case GFSM_AFTER_VALUE:
            if (is_json_ws(c)) {
                if (st->cua_mode) return false; /* #1408 W4D-3: forbid stray space before ',' / '}' */
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            if (st->depth == 0u) return false;
            if (c == ',') {
                st->ws_run = 0u;
                st->phase = (st->stack[st->depth - 1u] == GFSM_STK_OBJ)
                          ? (uint8_t)GFSM_OBJ_KEY_REQUIRED
                          : (uint8_t)GFSM_EXPECT_VALUE;
                return true;
            }
            if (c == '}' && st->stack[st->depth - 1u] == GFSM_STK_OBJ) {
                if (st->cua_mode && st->depth == 1u && !st->cua_has_action) return false;
                st->depth--;
                return pda_finish_value(st);
            }
            if (c == ']' && st->stack[st->depth - 1u] == GFSM_STK_ARR) {
                st->depth--;
                return pda_finish_value(st);
            }
            return false;

        case GFSM_IN_STR: {
            const bool cua_root_key = (st->cua_mode && st->depth == 1u && st->str_is_key);
            const bool cua_act_val  = (st->cua_mode && st->depth == 1u && !st->str_is_key &&
                                       st->cua_expect_kind == CUA_VAL_ACTION);
            /* Strict RFC 8259 §8.1 incremental UTF-8 validation inside JSON strings */
            if (st->utf8_rem > 0u) {
                uint8_t lo = 0x80u, hi = 0xBFu;
                if (st->utf8_lead == 1u) lo = 0xA0u;      /* 0xE0: forbid overlong 3-byte */
                else if (st->utf8_lead == 2u) hi = 0x9Fu; /* 0xED: forbid UTF-16 surrogates */
                else if (st->utf8_lead == 3u) lo = 0x90u; /* 0xF0: forbid overlong 4-byte */
                else if (st->utf8_lead == 4u) hi = 0x8Fu; /* 0xF4: forbid > U+10FFFF */
                if (c < lo || c > hi) return false;
                st->utf8_rem--;
                st->utf8_lead = 0u;
                return true;
            }
            if (c >= 0x80u) {
                if (cua_root_key || cua_act_val) return false;
                if (c >= 0xC2u && c <= 0xDFu) {
                    st->utf8_rem = 1u; st->utf8_lead = 0u; return true;
                }
                if (c == 0xE0u) {
                    st->utf8_rem = 2u; st->utf8_lead = 1u; return true;
                }
                if ((c >= 0xE1u && c <= 0xECu) || c == 0xEEu || c == 0xEFu) {
                    st->utf8_rem = 2u; st->utf8_lead = 0u; return true;
                }
                if (c == 0xEDu) {
                    st->utf8_rem = 2u; st->utf8_lead = 2u; return true;
                }
                if (c == 0xF0u) {
                    st->utf8_rem = 3u; st->utf8_lead = 3u; return true;
                }
                if (c >= 0xF1u && c <= 0xF3u) {
                    st->utf8_rem = 3u; st->utf8_lead = 0u; return true;
                }
                if (c == 0xF4u) {
                    st->utf8_rem = 3u; st->utf8_lead = 4u; return true;
                }
                return false; /* Illegal UTF-8 byte: 0x80..0xC1 or 0xF5..0xFF */
            }
            if (c == '"') {
                if (cua_root_key) {
                    if (!st->cua_has_action) {
                        if (st->cua_buf_len != 6u || memcmp(st->cua_buf, "action", 6u) != 0) {
                            return false;
                        }
                        st->cua_expect_kind = CUA_VAL_ACTION;
                    } else {
                        int k = cua_exact_key_kind(st->cua_buf, st->cua_buf_len);
                        if (k < 0) return false;
                        st->cua_expect_kind = (uint8_t)k;
                    }
                    st->cua_buf_len = 0u;
                    st->phase       = GFSM_OBJ_COLON;
                    st->ws_run      = 0u;
                    return true;
                }
                if (cua_act_val) {
                    if (!cua_is_exact_action(st->cua_buf, st->cua_buf_len)) return false;
                    st->cua_has_action  = 1u;
                    st->cua_expect_kind = CUA_VAL_ANY;
                    st->cua_buf_len     = 0u;
                    return pda_finish_value(st);
                }
                if (st->str_is_key) {
                    st->phase  = GFSM_OBJ_COLON;
                    st->ws_run = 0u;
                    return true;
                }
                return pda_finish_value(st);
            }
            if (c == '\\') {
                if (cua_root_key || cua_act_val) return false;
                st->phase = GFSM_IN_STR_ESC;
                return true;
            }
            if (c < 0x20u) return false; /* RFC 8259 forbids unescaped control chars */
            if (cua_root_key) {
                if (st->cua_buf_len >= 23u) return false;
                st->cua_buf[st->cua_buf_len++] = (char)c;
                if (!st->cua_has_action) {
                    if (st->cua_buf_len > 6u || memcmp("action", st->cua_buf, st->cua_buf_len) != 0) {
                        return false;
                    }
                } else {
                    if (!cua_is_prefix_of_key(st->cua_buf, st->cua_buf_len)) return false;
                }
            } else if (cua_act_val) {
                if (st->cua_buf_len >= 23u) return false;
                st->cua_buf[st->cua_buf_len++] = (char)c;
                if (!cua_is_prefix_of_action(st->cua_buf, st->cua_buf_len)) return false;
            }
            return true;
        }

        case GFSM_IN_STR_ESC:
            if (c == '"' || c == '\\' || c == '/' || c == 'b' ||
                c == 'f' || c == 'n'  || c == 'r' || c == 't') {
                st->phase = GFSM_IN_STR;
                return true;
            }
            if (c == 'u') {
                st->phase    = GFSM_IN_STR_UHEX;
                st->uhex_rem = 4u;
                return true;
            }
            return false;

        case GFSM_IN_STR_UHEX:
            if (!is_hex_byte(c)) return false;
            st->uhex_rem--;
            if (st->uhex_rem == 0u) st->phase = GFSM_IN_STR;
            return true;

        case GFSM_NUM_SIGN:
            if (c == '0') { st->phase = GFSM_NUM_ZERO; return true; }
            if (c >= '1' && c <= '9') { st->phase = GFSM_NUM_INT; return true; }
            return false;

        case GFSM_NUM_ZERO:
            if (c == '.') { st->phase = GFSM_NUM_DOT; return true; }
            if (c == 'e' || c == 'E') { st->phase = GFSM_NUM_EXP_SIGN; return true; }
            if ((!st->cua_mode && is_json_ws(c)) || c == ',' || c == '}' || c == ']') {
                pda_finish_value(st);
                goto retry_after_num;
            }
            return false;

        case GFSM_NUM_INT:
            if (is_digit_byte(c)) return true;
            if (c == '.') { st->phase = GFSM_NUM_DOT; return true; }
            if (c == 'e' || c == 'E') { st->phase = GFSM_NUM_EXP_SIGN; return true; }
            if ((!st->cua_mode && is_json_ws(c)) || c == ',' || c == '}' || c == ']') {
                pda_finish_value(st);
                goto retry_after_num;
            }
            return false;

        case GFSM_NUM_DOT:
            if (is_digit_byte(c)) { st->phase = GFSM_NUM_FRAC; return true; }
            return false;

        case GFSM_NUM_FRAC:
            if (is_digit_byte(c)) return true;
            if (c == 'e' || c == 'E') { st->phase = GFSM_NUM_EXP_SIGN; return true; }
            if ((!st->cua_mode && is_json_ws(c)) || c == ',' || c == '}' || c == ']') {
                pda_finish_value(st);
                goto retry_after_num;
            }
            return false;

        case GFSM_NUM_EXP_SIGN:
            if (c == '+' || c == '-') { st->phase = GFSM_NUM_EXP_DIG0; return true; }
            if (is_digit_byte(c)) { st->phase = GFSM_NUM_EXP; return true; }
            return false;

        case GFSM_NUM_EXP_DIG0:
            if (is_digit_byte(c)) { st->phase = GFSM_NUM_EXP; return true; }
            return false;

        case GFSM_NUM_EXP:
            if (is_digit_byte(c)) return true;
            if ((!st->cua_mode && is_json_ws(c)) || c == ',' || c == '}' || c == ']') {
                pda_finish_value(st);
                goto retry_after_num;
            }
            return false;

        case GFSM_IN_LIT: {
            const char *lit = k_lits[st->lit_id];
            const uint8_t ll = k_lit_lens[st->lit_id];
            if (st->lit_pos >= ll || c != (uint8_t)lit[st->lit_pos]) return false;
            st->lit_pos++;
            if (st->lit_pos == ll) {
                return pda_finish_value(st);
            }
            return true;
        }

        case GFSM_DONE:
            if (!st->cua_mode && is_json_ws(c)) {
                if (st->ws_run >= GFSM_MAX_WS_RUN) return false;
                st->ws_run++;
                return true;
            }
            return false;

        default:
            return false;
    }
}

static bool pda_feed_bytes(q4_gfsm_state_t *st, const uint8_t *p, size_t len) {
    if (!st || !p || len == 0u) return false;
    for (size_t i = 0u; i < len; i++) {
        if (!pda_feed_byte(st, p[i])) return false;
    }
    return true;
}

bool q4_grammar_validate_text(q4_grammar_mode_t mode, const char *text, size_t len) {
    if (mode == Q4_GRAMMAR_OFF) return true;
    if (!text || len == 0u) return false;
    q4_gfsm_state_t st;
    pda_init_state(&st, mode, false);
    if (!pda_feed_bytes(&st, (const uint8_t *)text, len)) return false;
    return (st.phase == GFSM_DONE && st.depth == 0u);
}

/* ============================================================================
 * 3. Precompiled Vocabulary Index & Zero-Allocation Token Mask Engine
 * ============================================================================ */
typedef struct gfsm_id_list {
    int32_t *ids;
    uint32_t len;
    uint32_t cap;
} gfsm_id_list_t;

static bool idlist_push(gfsm_id_list_t *l, int32_t id) {
    if (l->len >= l->cap) {
        uint32_t nc = l->cap ? (l->cap * 2u) : 64u;
        int32_t *p = (int32_t *)realloc(l->ids, (size_t)nc * sizeof(int32_t));
        if (!p) return false;
        l->ids = p;
        l->cap = nc;
    }
    l->ids[l->len++] = id;
    return true;
}

static void idlist_free(gfsm_id_list_t *l) {
    free(l->ids);
    l->ids = NULL;
    l->len = 0u;
    l->cap = 0u;
}

#define GFSM_ROLLBACK_CAP 64u

typedef struct gfsm_hist_entry {
    q4_gfsm_state_t state;
    uint32_t        rem_tokens;
} gfsm_hist_entry_t;

struct q4_grammar_fsm {
    const q4_tokenizer_t *tok;
    q4_grammar_mode_t     mode;
    bool                  allow_think;
    bool                  in_tool_span;
    bool                  suppress_rb_push;
    uint32_t              vocab_size;
    uint32_t              mask_words;
    int32_t               think_close_id;
    q4_gfsm_state_t       state;

    /* #1630 EG-A8: Speculative rollback history & remaining max_tokens budget (0 = unlimited) */
    uint32_t              max_tokens_budget;
    uint32_t              rem_tokens;
    uint32_t              rb_head;
    uint32_t              rb_count;
    gfsm_hist_entry_t     rb_hist[GFSM_ROLLBACK_CAP];

    /* Pre-allocated per-token bitmasks (ZERO malloc during decode!) */
    uint64_t             *allowed_mask;       /* [mask_words] */
    uint64_t             *bs_str_body_safe;   /* [mask_words] ~92% of vocab: safe inside JSON string */
    uint64_t             *bs_special_excl;    /* [mask_words] special control tokens excluded from JSON */
    uint64_t             *bs_tool_tag_excl;   /* [mask_words] <tool_call> / </tool_call> IDs & literal pieces */

    /* Compact pre-filtered starter candidate lists (total < ~25K IDs vs 248K vocab) */
    gfsm_id_list_t        list_stop;          /* EOS / <|im_end|> stop tokens */
    gfsm_id_list_t        list_ws;            /* Pure whitespace tokens */
    gfsm_id_list_t        list_brace_open;    /* First non-ws == '{' */
    gfsm_id_list_t        list_quote_start;   /* First non-ws == '"' */
    gfsm_id_list_t        list_colon_start;   /* First non-ws == ':' */
    gfsm_id_list_t        list_comma_close;   /* First non-ws in {',', '}', ']'} */
    gfsm_id_list_t        list_val_start;     /* First non-ws in {'"', '{', '[', '-', '0'..'9', 't', 'f', 'n'} */
    gfsm_id_list_t        list_num_start;     /* First non-ws in {'-', '0'..'9'} */
    gfsm_id_list_t        list_num_cont;      /* p[0] in digits / '.' / 'e'/'E' / '+' / '-' / ws / , } ] */
    gfsm_id_list_t        list_lit_cont;      /* p[0] in 'r','u','e','a','l','s','n','t','f' */
    gfsm_id_list_t        list_str_special;   /* Contains '"', '\\', or <0x20 */
    gfsm_id_list_t        list_utf8_cont;     /* Starts with UTF-8 continuation byte 0x80..0xBF */
    gfsm_id_list_t        list_esc_start;     /* p[0] is valid escape char after '\' */
    gfsm_id_list_t        list_hex_start;     /* p[0] is hex digit */
    gfsm_id_list_t        list_cua_ident;     /* First byte in [a-z0-9_"] (for CUA keys & action verbs) */
};

static inline void mask_set(uint64_t *m, int32_t id) {
    const uint32_t u = (uint32_t)id;
    m[u >> 6u] |= (1ULL << (u & 63u));
}

static inline void mask_clear(uint64_t *m, int32_t id) {
    const uint32_t u = (uint32_t)id;
    m[u >> 6u] &= ~(1ULL << (u & 63u));
}

static inline bool mask_get(const uint64_t *m, int32_t id) {
    const uint32_t u = (uint32_t)id;
    return (m[u >> 6u] & (1ULL << (u & 63u))) != 0ULL;
}

static inline bool is_esc_starter(uint8_t c) {
    return (c == '"' || c == '\\' || c == '/' || c == 'b' ||
            c == 'f' || c == 'n'  || c == 'r' || c == 't' || c == 'u');
}

static inline bool is_lit_byte(uint8_t c) {
    return (c == 't' || c == 'r' || c == 'u' || c == 'e' ||
            c == 'f' || c == 'a' || c == 'l' || c == 's' || c == 'n');
}

static inline bool is_cua_ident_byte(uint8_t c) {
    return (c == '"' || c == '_' || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'));
}

static bool piece_contains_bytes(const uint8_t *hay, size_t hlen, const char *ndl, size_t nlen) {
    if (!hay || !ndl || nlen == 0u || hlen < nlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        if (hay[i] == (uint8_t)ndl[0] && memcmp(hay + i, ndl, nlen) == 0) return true;
    }
    return false;
}

static bool piece_contains_tool_tag(const uint8_t *p, size_t len) {
    return piece_contains_bytes(p, len, "<tool_call>", 11u) ||
           piece_contains_bytes(p, len, "</tool_call>", 12u);
}

static bool test_token_in_state(const q4_grammar_fsm_t *fsm,
                                const q4_gfsm_state_t *st,
                                int32_t tok_id,
                                q4_gfsm_state_t *out_next) {
    if (!fsm || !st || tok_id < 0 || (uint32_t)tok_id >= fsm->vocab_size) return false;
    q4_gfsm_state_t cur = *st;
    /* #1630 EG-A8 (xgrammar#1200/#1201): when max_tokens budget is exhausted, allow clean stop only */
    if (fsm->max_tokens_budget > 0u && fsm->rem_tokens == 0u) {
        if (q4_tok_is_stop(fsm->tok, tok_id)) {
            if (out_next) *out_next = cur;
            return true;
        }
        return false;
    }
    /* #1630 EG-A8 (xgrammar#1180 / Qwen4#33/#34): block <tool_call> / </tool_call> outside tool spans */
    if (!fsm->in_tool_span && fsm->bs_tool_tag_excl &&
        tok_id != fsm->think_close_id &&
        mask_get(fsm->bs_tool_tag_excl, tok_id)) {
        return false;
    }
    if (cur.phase == GFSM_PRE_THINK) {
        /* Disallow premature stop tokens (<|im_end|>, <|endoftext|>) inside <think>
         * so structured JSON/CUA generation cannot exit with 0 JSON output. */
        if (q4_tok_is_stop(fsm->tok, tok_id)) return false;
        if (fsm->think_close_id >= 0 && tok_id == fsm->think_close_id) {
            cur.phase  = GFSM_ROOT_START;
            cur.ws_run = 0u;
        }
        if (out_next) *out_next = cur;
        return true;
    }
    if (cur.phase == GFSM_DONE) {
        if (q4_tok_is_stop(fsm->tok, tok_id)) {
            if (out_next) *out_next = cur;
            return true;
        }
        if (mask_get(fsm->bs_special_excl, tok_id)) return false;
        const uint8_t *p = NULL;
        size_t len = q4_tok_piece(fsm->tok, tok_id, &p);
        if (!p || len == 0u) return false;
        if (!pda_feed_bytes(&cur, p, len)) return false;
        if (out_next) *out_next = cur;
        return true;
    }
    if (mask_get(fsm->bs_special_excl, tok_id)) return false;
    const uint8_t *p = NULL;
    size_t len = q4_tok_piece(fsm->tok, tok_id, &p);
    if (!p || len == 0u) return false;
    if (!pda_feed_bytes(&cur, p, len)) return false;
    if (out_next) *out_next = cur;
    return true;
}

static bool substr_in_str(const char *hay, const uint8_t *ndl, size_t nlen) {
    const size_t hlen = strlen(hay);
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, ndl, nlen) == 0) return true;
    }
    return false;
}

static bool piece_ok_in_phase(uint8_t phase, uint8_t top_stk, bool str_is_key,
                              const uint8_t *p, size_t len) {
    q4_gfsm_state_t st;
    memset(&st, 0, sizeof(st));
    st.phase      = phase;
    /* #1630 EG-A8: depth=8 ensures multi-close BPE pieces (e.g. "}}}", "]]]") stay in candidate lists */
    st.depth      = 8u;
    for (uint8_t d = 0u; d < 8u; d++) st.stack[d] = top_stk;
    st.str_is_key = str_is_key ? 1u : 0u;
    return pda_feed_bytes(&st, p, len);
}

static bool piece_utf8_cont_candidate(const uint8_t *p, size_t len) {
    static const struct { uint8_t rem; uint8_t lead; } k_utf8_states[] = {
        { 1u, 0u }, { 2u, 0u }, { 2u, 1u }, { 2u, 2u },
        { 3u, 0u }, { 3u, 3u }, { 3u, 4u }
    };
    static const struct { uint8_t stk; uint8_t key; } k_ctxs[] = {
        { GFSM_STK_OBJ, 1u }, { GFSM_STK_OBJ, 0u }, { GFSM_STK_ARR, 0u }
    };
    for (size_t s = 0u; s < sizeof(k_utf8_states) / sizeof(k_utf8_states[0]); s++) {
        for (size_t k = 0u; k < 3u; k++) {
            q4_gfsm_state_t st;
            memset(&st, 0, sizeof(st));
            st.phase      = GFSM_IN_STR;
            st.depth      = 8u;
            for (uint8_t d = 0u; d < 8u; d++) st.stack[d] = k_ctxs[k].stk;
            st.str_is_key = k_ctxs[k].key;
            st.utf8_rem   = k_utf8_states[s].rem;
            st.utf8_lead  = k_utf8_states[s].lead;
            if (pda_feed_bytes(&st, p, len)) return true;
        }
    }
    return false;
}

static bool piece_cua_ident_candidate(const uint8_t *p, size_t len) {
    /* Leading run of [a-z0-9_] up to optional '"' must be a substring of a CUA key or verb */
    size_t run = 0u;
    while (run < len && p[run] != '"') {
        const uint8_t c = p[run];
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) return false;
        run++;
    }
    if (run > 0u) {
        bool match = substr_in_str("action", p, run);
        for (size_t i = 0u; !match && i < k_n_cua_keys; i++) {
            if (substr_in_str(k_cua_keys[i].name, p, run)) match = true;
        }
        for (size_t i = 0u; !match && i < k_n_cua_actions; i++) {
            if (substr_in_str(k_cua_actions[i], p, run)) match = true;
        }
        if (!match) return false;
    }
    if (run < len && p[run] == '"') {
        if (run + 1u == len) return true;
        const uint8_t *rest = p + run + 1u;
        const size_t rlen   = len - (run + 1u);
        return piece_ok_in_phase(GFSM_OBJ_COLON, GFSM_STK_OBJ, false, rest, rlen) ||
               piece_ok_in_phase(GFSM_AFTER_VALUE, GFSM_STK_OBJ, false, rest, rlen);
    }
    return true;
}

static bool piece_lit_cont_candidate(const uint8_t *p, size_t len) {
    /* Leading [a-z] tail must be a substring of "true", "false", or "null" */
    size_t run = 0u;
    while (run < len && p[run] >= 'a' && p[run] <= 'z') run++;
    if (run == 0u || run > 5u) return false;
    bool match = substr_in_str("true", p, run) ||
                 substr_in_str("false", p, run) ||
                 substr_in_str("null", p, run);
    if (!match) return false;
    if (run == len) return true;
    return piece_ok_in_phase(GFSM_AFTER_VALUE, GFSM_STK_OBJ, false, p + run, len - run) ||
           piece_ok_in_phase(GFSM_AFTER_VALUE, GFSM_STK_ARR, false, p + run, len - run);
}

static bool piece_num_cont_candidate(const uint8_t *p, size_t len) {
    /* Test from any valid mid-number state (INT, ZERO, DOT, EXP_SIGN, SIGN) */
    static const uint8_t k_num_phases[] = {
        GFSM_NUM_INT, GFSM_NUM_ZERO, GFSM_NUM_DOT, GFSM_NUM_EXP_SIGN, GFSM_NUM_SIGN
    };
    for (size_t i = 0u; i < sizeof(k_num_phases); i++) {
        if (piece_ok_in_phase(k_num_phases[i], GFSM_STK_OBJ, false, p, len) ||
            piece_ok_in_phase(k_num_phases[i], GFSM_STK_ARR, false, p, len)) {
            return true;
        }
    }
    return false;
}

q4_grammar_fsm_t *q4_grammar_fsm_create(const q4_tokenizer_t *tok,
                                        q4_grammar_mode_t mode,
                                        bool allow_think_passthrough) {
    if (!tok || mode == Q4_GRAMMAR_OFF) return NULL;
    const uint32_t vocab = q4_tok_vocab_size(tok);
    if (vocab == 0u) return NULL;

    q4_grammar_fsm_t *fsm = (q4_grammar_fsm_t *)calloc(1, sizeof(*fsm));
    if (!fsm) return NULL;

    fsm->tok            = tok;
    fsm->mode           = mode;
    fsm->allow_think    = allow_think_passthrough;
    fsm->vocab_size     = vocab;
    fsm->mask_words     = (vocab + 63u) / 64u;
    fsm->think_close_id = q4_tok_special_id(tok, "</think>");
    if (fsm->think_close_id < 0 && vocab > Q4_TOK_THINK_CLOSE) {
        fsm->think_close_id = (int32_t)Q4_TOK_THINK_CLOSE;
    }

    fsm->allowed_mask     = (uint64_t *)calloc(fsm->mask_words, sizeof(uint64_t));
    fsm->bs_str_body_safe = (uint64_t *)calloc(fsm->mask_words, sizeof(uint64_t));
    fsm->bs_special_excl  = (uint64_t *)calloc(fsm->mask_words, sizeof(uint64_t));
    fsm->bs_tool_tag_excl = (uint64_t *)calloc(fsm->mask_words, sizeof(uint64_t));
    if (!fsm->allowed_mask || !fsm->bs_str_body_safe ||
        !fsm->bs_special_excl || !fsm->bs_tool_tag_excl) {
        q4_grammar_fsm_destroy(fsm);
        return NULL;
    }

    /* Mark known special/control tokens so they never leak inside JSON strings */
    static const char *const k_sp_names[] = {
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
        "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
        "<tool_call>", "</tool_call>"
    };
    for (size_t i = 0u; i < sizeof(k_sp_names) / sizeof(k_sp_names[0]); i++) {
        int32_t sid = q4_tok_special_id(tok, k_sp_names[i]);
        if (sid >= 0 && (uint32_t)sid < vocab) mask_set(fsm->bs_special_excl, sid);
    }
    /* #1630 EG-A8: Mark <tool_call> / </tool_call> special IDs (and canonical Qwen4 248058/248059)
     * in bs_tool_tag_excl so they never leak inside PRE_THINK or outside tool spans! */
    {
        static const char *const k_tool_names[] = { "<tool_call>", "</tool_call>" };
        for (size_t i = 0u; i < 2u; i++) {
            int32_t sid = q4_tok_special_id(tok, k_tool_names[i]);
            if (sid >= 0 && (uint32_t)sid < vocab) mask_set(fsm->bs_tool_tag_excl, sid);
        }
        if (vocab > Q4_TOK_TOOL_CALL_END) {
            mask_set(fsm->bs_tool_tag_excl, (int32_t)Q4_TOK_TOOL_CALL_START);
            mask_set(fsm->bs_tool_tag_excl, (int32_t)Q4_TOK_TOOL_CALL_END);
            mask_set(fsm->bs_special_excl,  (int32_t)Q4_TOK_TOOL_CALL_START);
            mask_set(fsm->bs_special_excl,  (int32_t)Q4_TOK_TOOL_CALL_END);
        }
    }

    /* Single O(V) compile pass over tokenizer pieces -> tight pre-validated candidate lists
     * (< 3,500 IDs per active syntax phase vs 248,320 vocab -> < 50 us/tok mask build!) */
    for (uint32_t id = 0u; id < vocab; id++) {
        if (q4_tok_is_stop(tok, (int32_t)id)) {
            mask_set(fsm->bs_special_excl, (int32_t)id);
            if (!idlist_push(&fsm->list_stop, (int32_t)id)) goto oom;
            continue;
        }
        if (mask_get(fsm->bs_special_excl, (int32_t)id)) continue;

        const uint8_t *p = NULL;
        size_t len = q4_tok_piece(tok, (int32_t)id, &p);
        if (!p || len == 0u) continue;

        const bool has_tool_tag = piece_contains_tool_tag(p, len);
        if (has_tool_tag) {
            mask_set(fsm->bs_tool_tag_excl, (int32_t)id);
        }

        bool has_q_bs_ctrl = false;
        bool has_bad_ctrl  = false;
        bool all_ws        = (len <= GFSM_MAX_WS_RUN);
        uint8_t first_nws  = 0u;
        for (size_t i = 0u; i < len; i++) {
            const uint8_t c = p[i];
            if (c == '"' || c == '\\' || c < 0x20u) has_q_bs_ctrl = true;
            if (c < 0x20u && !is_json_ws(c)) has_bad_ctrl = true;
            if (!is_json_ws(c)) {
                all_ws = false;
                if (first_nws == 0u) first_nws = c;
            }
        }
        if (has_bad_ctrl) continue; /* Unescaped non-ws control byte: illegal in every RFC 8259 state */

        if (!has_q_bs_ctrl && !has_tool_tag) {
            /* Only mark strictly valid UTF-8 sequences (starting from utf8_rem == 0) in bs_str_body_safe */
            if (piece_ok_in_phase(GFSM_IN_STR, GFSM_STK_OBJ, false, p, len)) {
                mask_set(fsm->bs_str_body_safe, (int32_t)id);
            }
        } else {
            if (piece_ok_in_phase(GFSM_IN_STR, GFSM_STK_OBJ, true,  p, len) ||
                piece_ok_in_phase(GFSM_IN_STR, GFSM_STK_OBJ, false, p, len) ||
                piece_ok_in_phase(GFSM_IN_STR, GFSM_STK_ARR, false, p, len)) {
                if (!idlist_push(&fsm->list_str_special, (int32_t)id)) goto oom;
            }
        }
        if (p[0] >= 0x80u && p[0] <= 0xBFu && piece_utf8_cont_candidate(p, len)) {
            if (!idlist_push(&fsm->list_utf8_cont, (int32_t)id)) goto oom;
        }

        if (all_ws) {
            if (!idlist_push(&fsm->list_ws, (int32_t)id)) goto oom;
        } else {
            if (first_nws == '{') {
                if (piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_ARR, false, p, len)) {
                    if (!idlist_push(&fsm->list_brace_open, (int32_t)id)) goto oom;
                }
            }
            if (first_nws == '"') {
                if (piece_ok_in_phase(GFSM_OBJ_KEY_REQUIRED, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_ARR, false, p, len)) {
                    if (!idlist_push(&fsm->list_quote_start, (int32_t)id)) goto oom;
                }
            }
            if (first_nws == ':') {
                if (piece_ok_in_phase(GFSM_OBJ_COLON, GFSM_STK_OBJ, false, p, len)) {
                    if (!idlist_push(&fsm->list_colon_start, (int32_t)id)) goto oom;
                }
            }
            if (first_nws == ',' || first_nws == '}' || first_nws == ']') {
                if (piece_ok_in_phase(GFSM_AFTER_VALUE, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_AFTER_VALUE, GFSM_STK_ARR, false, p, len)) {
                    if (!idlist_push(&fsm->list_comma_close, (int32_t)id)) goto oom;
                }
            }
            if (first_nws == '"' || first_nws == '{' || first_nws == '[' ||
                first_nws == '-' || is_digit_byte(first_nws) ||
                first_nws == 't' || first_nws == 'f' || first_nws == 'n') {
                if (piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_ARR, false, p, len)) {
                    if (!idlist_push(&fsm->list_val_start, (int32_t)id)) goto oom;
                }
            }
            if (first_nws == '-' || is_digit_byte(first_nws)) {
                if (piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_OBJ, false, p, len) ||
                    piece_ok_in_phase(GFSM_EXPECT_VALUE, GFSM_STK_ARR, false, p, len)) {
                    if (!idlist_push(&fsm->list_num_start, (int32_t)id)) goto oom;
                }
            }
        }

        const uint8_t c0 = p[0];
        if (is_digit_byte(c0) || c0 == '.' || c0 == 'e' || c0 == 'E' ||
            c0 == '+' || c0 == '-' || is_json_ws(c0) || c0 == ',' || c0 == '}' || c0 == ']') {
            if (piece_num_cont_candidate(p, len)) {
                if (!idlist_push(&fsm->list_num_cont, (int32_t)id)) goto oom;
            }
        }
        if (is_lit_byte(c0) && piece_lit_cont_candidate(p, len)) {
            if (!idlist_push(&fsm->list_lit_cont, (int32_t)id)) goto oom;
        }
        if (is_esc_starter(c0) &&
            (piece_ok_in_phase(GFSM_IN_STR_ESC, GFSM_STK_OBJ, true,  p, len) ||
             piece_ok_in_phase(GFSM_IN_STR_ESC, GFSM_STK_OBJ, false, p, len) ||
             piece_ok_in_phase(GFSM_IN_STR_ESC, GFSM_STK_ARR, false, p, len))) {
            if (!idlist_push(&fsm->list_esc_start, (int32_t)id)) goto oom;
        }
        if (is_hex_byte(c0)) {
            bool hex_ok = false;
            static const struct { uint8_t stk; uint8_t key; } k_hctx[3] = {
                { GFSM_STK_OBJ, 1u }, { GFSM_STK_OBJ, 0u }, { GFSM_STK_ARR, 0u }
            };
            for (uint8_t rem = 1u; rem <= 4u && !hex_ok; rem++) {
                for (size_t k = 0u; k < 3u && !hex_ok; k++) {
                    q4_gfsm_state_t hst;
                    memset(&hst, 0, sizeof(hst));
                    hst.phase      = GFSM_IN_STR_UHEX;
                    hst.uhex_rem   = rem;
                    hst.depth      = 8u;
                    for (uint8_t d = 0u; d < 8u; d++) hst.stack[d] = k_hctx[k].stk;
                    hst.str_is_key = k_hctx[k].key;
                    if (pda_feed_bytes(&hst, p, len)) hex_ok = true;
                }
            }
            if (hex_ok && !idlist_push(&fsm->list_hex_start, (int32_t)id)) goto oom;
        }
        if (mode == Q4_GRAMMAR_CUA && is_cua_ident_byte(c0) && piece_cua_ident_candidate(p, len)) {
            if (!idlist_push(&fsm->list_cua_ident, (int32_t)id)) goto oom;
        }
    }

    pda_init_state(&fsm->state, mode, allow_think_passthrough);
    return fsm;

oom:
    q4_grammar_fsm_destroy(fsm);
    return NULL;
}

void q4_grammar_fsm_destroy(q4_grammar_fsm_t *fsm) {
    if (!fsm) return;
    free(fsm->allowed_mask);
    free(fsm->bs_str_body_safe);
    free(fsm->bs_special_excl);
    free(fsm->bs_tool_tag_excl);
    idlist_free(&fsm->list_stop);
    idlist_free(&fsm->list_ws);
    idlist_free(&fsm->list_brace_open);
    idlist_free(&fsm->list_quote_start);
    idlist_free(&fsm->list_colon_start);
    idlist_free(&fsm->list_comma_close);
    idlist_free(&fsm->list_val_start);
    idlist_free(&fsm->list_num_start);
    idlist_free(&fsm->list_num_cont);
    idlist_free(&fsm->list_lit_cont);
    idlist_free(&fsm->list_str_special);
    idlist_free(&fsm->list_utf8_cont);
    idlist_free(&fsm->list_esc_start);
    idlist_free(&fsm->list_hex_start);
    idlist_free(&fsm->list_cua_ident);
    free(fsm);
}

void q4_grammar_fsm_reset(q4_grammar_fsm_t *fsm) {
    if (!fsm) return;
    pda_init_state(&fsm->state, fsm->mode, fsm->allow_think);
    fsm->rem_tokens   = fsm->max_tokens_budget;
    fsm->rb_head      = 0u;
    fsm->rb_count     = 0u;
    fsm->in_tool_span = false;
}

void q4_grammar_fsm_set_max_tokens(q4_grammar_fsm_t *fsm, uint32_t max_tokens) {
    if (!fsm) return;
    fsm->max_tokens_budget = max_tokens;
    fsm->rem_tokens        = max_tokens;
    fsm->rb_head           = 0u;
    fsm->rb_count          = 0u;
}

uint32_t q4_grammar_fsm_remaining_tokens(const q4_grammar_fsm_t *fsm) {
    if (!fsm || fsm->max_tokens_budget == 0u) return UINT32_MAX;
    return fsm->rem_tokens;
}

bool q4_grammar_fsm_rollback(q4_grammar_fsm_t *fsm, uint32_t num_tokens) {
    if (!fsm) return false;
    if (num_tokens == 0u) return true;
    if (num_tokens > fsm->rb_count) return false;
    /* #1630 EG-A8 (xgrammar#1200/#1201): restore exact (state, rem_tokens) from ring */
    uint32_t idx = (fsm->rb_head + GFSM_ROLLBACK_CAP - num_tokens) % GFSM_ROLLBACK_CAP;
    fsm->state      = fsm->rb_hist[idx].state;
    fsm->rem_tokens = fsm->rb_hist[idx].rem_tokens;
    fsm->rb_head    = idx;
    fsm->rb_count  -= num_tokens;
    return true;
}

void q4_grammar_fsm_set_tool_span(q4_grammar_fsm_t *fsm, bool in_tool_span) {
    if (!fsm) return;
    fsm->in_tool_span = in_tool_span;
}

bool q4_grammar_fsm_in_tool_span(const q4_grammar_fsm_t *fsm) {
    return fsm ? fsm->in_tool_span : false;
}

q4_gfsm_state_t q4_grammar_fsm_get_state(const q4_grammar_fsm_t *fsm) {
    q4_gfsm_state_t st;
    memset(&st, 0, sizeof(st));
    if (fsm) st = fsm->state;
    return st;
}

void q4_grammar_fsm_set_state(q4_grammar_fsm_t *fsm, const q4_gfsm_state_t *st) {
    if (!fsm || !st) return;
    fsm->state = *st;
}

bool q4_grammar_fsm_is_done(const q4_grammar_fsm_t *fsm) {
    return (fsm && fsm->state.phase == GFSM_DONE && fsm->state.depth == 0u);
}

bool q4_grammar_fsm_in_think(const q4_grammar_fsm_t *fsm) {
    return (fsm && fsm->state.phase == GFSM_PRE_THINK);
}

static void eval_list_into_mask(q4_grammar_fsm_t *fsm,
                                const gfsm_id_list_t *list,
                                uint32_t *io_cnt,
                                int32_t *io_last_tok) {
    const q4_gfsm_state_t *st = &fsm->state;
    for (uint32_t i = 0u; i < list->len; i++) {
        const int32_t id = list->ids[i];
        if (mask_get(fsm->allowed_mask, id)) continue;
        if (test_token_in_state(fsm, st, id, NULL)) {
            mask_set(fsm->allowed_mask, id);
            (*io_cnt)++;
            *io_last_tok = id;
        }
    }
}

const uint64_t *q4_grammar_fsm_build_mask(q4_grammar_fsm_t *fsm,
                                          uint32_t *out_n_allowed,
                                          int32_t *out_single_tok) {
    if (out_n_allowed)  *out_n_allowed  = 0u;
    if (out_single_tok) *out_single_tok = -1;
    if (!fsm || !fsm->allowed_mask) return NULL;

    const q4_gfsm_state_t *st = &fsm->state;
    uint32_t cnt = 0u;
    int32_t last_tok = -1;

    /* #1630 EG-A8: when max_tokens budget reaches 0, restrict strictly to stop tokens */
    if (fsm->max_tokens_budget > 0u && fsm->rem_tokens == 0u) {
        memset(fsm->allowed_mask, 0, (size_t)fsm->mask_words * sizeof(uint64_t));
        for (uint32_t i = 0u; i < fsm->list_stop.len; i++) {
            const int32_t id = fsm->list_stop.ids[i];
            mask_set(fsm->allowed_mask, id);
            cnt++;
            last_tok = id;
        }
        if (out_n_allowed)  *out_n_allowed  = cnt;
        if (out_single_tok) *out_single_tok = (cnt == 1u) ? last_tok : -1;
        return fsm->allowed_mask;
    }

    if (st->phase == GFSM_PRE_THINK) {
        memset(fsm->allowed_mask, 0xFF, (size_t)fsm->mask_words * sizeof(uint64_t));
        const uint32_t rem = fsm->vocab_size & 63u;
        if (rem != 0u) {
            fsm->allowed_mask[fsm->mask_words - 1u] = (1ULL << rem) - 1ULL;
        }
        if (!fsm->in_tool_span && fsm->bs_tool_tag_excl) {
            for (uint32_t w = 0u; w < fsm->mask_words; w++) {
                fsm->allowed_mask[w] &= ~fsm->bs_tool_tag_excl[w];
            }
            if (fsm->think_close_id >= 0 && (uint32_t)fsm->think_close_id < fsm->vocab_size) {
                mask_set(fsm->allowed_mask, fsm->think_close_id);
            }
        }
        /* Clear stop tokens (<|im_end|>, <|endoftext|>) during GFSM_PRE_THINK */
        for (uint32_t i = 0u; i < fsm->list_stop.len; i++) {
            mask_clear(fsm->allowed_mask, fsm->list_stop.ids[i]);
        }
        for (uint32_t w = 0u; w < fsm->mask_words; w++) {
            cnt += (uint32_t)__builtin_popcountll(fsm->allowed_mask[w]);
        }
        if (out_n_allowed) *out_n_allowed = cnt;
        if (out_single_tok && cnt == 1u) {
            for (uint32_t id = 0u; id < fsm->vocab_size; id++) {
                if (mask_get(fsm->allowed_mask, (int32_t)id)) { *out_single_tok = (int32_t)id; break; }
            }
        }
        return fsm->allowed_mask;
    }

    memset(fsm->allowed_mask, 0, (size_t)fsm->mask_words * sizeof(uint64_t));

    switch (st->phase) {
        case GFSM_ROOT_START:
            eval_list_into_mask(fsm, &fsm->list_brace_open, &cnt, &last_tok);
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_OBJ_KEY_OR_CLOSE:
            eval_list_into_mask(fsm, &fsm->list_quote_start, &cnt, &last_tok);
            if (!(st->cua_mode && st->depth == 1u && !st->cua_has_action)) {
                eval_list_into_mask(fsm, &fsm->list_comma_close, &cnt, &last_tok);
            }
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_OBJ_KEY_REQUIRED:
            eval_list_into_mask(fsm, &fsm->list_quote_start, &cnt, &last_tok);
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_OBJ_COLON:
            eval_list_into_mask(fsm, &fsm->list_colon_start, &cnt, &last_tok);
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_EXPECT_VALUE: {
            const uint8_t ck = (st->cua_mode && st->depth == 1u) ? st->cua_expect_kind : (uint8_t)CUA_VAL_ANY;
            if (ck == CUA_VAL_NUM) {
                eval_list_into_mask(fsm, &fsm->list_num_start,   &cnt, &last_tok);
            } else if (ck == CUA_VAL_STR || ck == CUA_VAL_ACTION) {
                eval_list_into_mask(fsm, &fsm->list_quote_start, &cnt, &last_tok);
            } else if (ck == CUA_VAL_OBJ) {
                eval_list_into_mask(fsm, &fsm->list_brace_open,  &cnt, &last_tok);
            } else {
                eval_list_into_mask(fsm, &fsm->list_val_start,   &cnt, &last_tok);
            }
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;
        }

        case GFSM_ARR_VAL_OR_CLOSE:
            eval_list_into_mask(fsm, &fsm->list_val_start,   &cnt, &last_tok);
            eval_list_into_mask(fsm, &fsm->list_comma_close, &cnt, &last_tok);
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_AFTER_VALUE:
            eval_list_into_mask(fsm, &fsm->list_comma_close, &cnt, &last_tok);
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        case GFSM_IN_STR: {
            const bool cua_constrained = (st->cua_mode && st->depth == 1u &&
                                          (st->str_is_key || st->cua_expect_kind == CUA_VAL_ACTION));
            if (st->utf8_rem > 0u) {
                eval_list_into_mask(fsm, &fsm->list_utf8_cont, &cnt, &last_tok);
            } else if (cua_constrained) {
                eval_list_into_mask(fsm, &fsm->list_cua_ident, &cnt, &last_tok);
            } else {
                /* O(1) bulk copy of ~92% safe string body tokens (~3 us on ARM64!) */
                memcpy(fsm->allowed_mask, fsm->bs_str_body_safe,
                       (size_t)fsm->mask_words * sizeof(uint64_t));
                for (uint32_t w = 0u; w < fsm->mask_words; w++) {
                    cnt += (uint32_t)__builtin_popcountll(fsm->allowed_mask[w]);
                }
                eval_list_into_mask(fsm, &fsm->list_str_special, &cnt, &last_tok);
            }
            break;
        }

        case GFSM_IN_STR_ESC:
            eval_list_into_mask(fsm, &fsm->list_esc_start, &cnt, &last_tok);
            break;

        case GFSM_IN_STR_UHEX:
            eval_list_into_mask(fsm, &fsm->list_hex_start, &cnt, &last_tok);
            break;

        case GFSM_NUM_SIGN:
        case GFSM_NUM_ZERO:
        case GFSM_NUM_INT:
        case GFSM_NUM_DOT:
        case GFSM_NUM_FRAC:
        case GFSM_NUM_EXP_SIGN:
        case GFSM_NUM_EXP_DIG0:
        case GFSM_NUM_EXP:
            eval_list_into_mask(fsm, &fsm->list_num_cont, &cnt, &last_tok);
            break;

        case GFSM_IN_LIT:
            eval_list_into_mask(fsm, &fsm->list_lit_cont, &cnt, &last_tok);
            break;

        case GFSM_DONE:
            for (uint32_t i = 0u; i < fsm->list_stop.len; i++) {
                const int32_t id = fsm->list_stop.ids[i];
                mask_set(fsm->allowed_mask, id);
                cnt++;
                last_tok = id;
            }
            if (!st->cua_mode) eval_list_into_mask(fsm, &fsm->list_ws, &cnt, &last_tok);
            break;

        default:
            break;
    }

    /* Fail-safe: never leave an empty mask (allow clean EOS stop) */
    if (cnt == 0u) {
        for (uint32_t i = 0u; i < fsm->list_stop.len; i++) {
            const int32_t id = fsm->list_stop.ids[i];
            mask_set(fsm->allowed_mask, id);
            cnt++;
            last_tok = id;
        }
    }

    if (out_n_allowed)  *out_n_allowed  = cnt;
    if (out_single_tok) *out_single_tok = (cnt == 1u) ? last_tok : -1;
    return fsm->allowed_mask;
}

/* Compute exact deterministic forced literal tail for current state (if unique!). */
static size_t compute_forced_literal(const q4_gfsm_state_t *st, char out_buf[32]) {
    if (!st || !out_buf) return 0u;
    if (st->phase == GFSM_IN_LIT) {
        const char *lit = k_lits[st->lit_id];
        const uint8_t ll = k_lit_lens[st->lit_id];
        if (st->lit_pos < ll) {
            const size_t rem = (size_t)(ll - st->lit_pos);
            memcpy(out_buf, lit + st->lit_pos, rem);
            return rem;
        }
        return 0u;
    }
    if (st->phase == GFSM_OBJ_COLON) {
        out_buf[0] = ':';
        if (st->cua_mode && st->depth == 1u) {
            if (st->cua_expect_kind == CUA_VAL_ACTION || st->cua_expect_kind == CUA_VAL_STR) {
                out_buf[1] = '"';
                return 2u;
            }
            if (st->cua_expect_kind == CUA_VAL_OBJ) {
                out_buf[1] = '{';
                return 2u;
            }
        }
        return 1u;
    }
    if (st->cua_mode) {
        if (st->phase == GFSM_ROOT_START) {
            static const char k_hdr[] = "{\"action\":\"";
            memcpy(out_buf, k_hdr, sizeof(k_hdr) - 1u);
            return sizeof(k_hdr) - 1u;
        }
        if (st->phase == GFSM_OBJ_KEY_OR_CLOSE && st->depth == 1u && !st->cua_has_action) {
            static const char k_ak[] = "\"action\":\"";
            memcpy(out_buf, k_ak, sizeof(k_ak) - 1u);
            return sizeof(k_ak) - 1u;
        }
        if (st->phase == GFSM_IN_STR && st->depth == 1u && st->str_is_key) {
            if (!st->cua_has_action) {
                static const char k_tail[] = "action\":\"";
                if (st->cua_buf_len < 6u && memcmp(k_tail, st->cua_buf, st->cua_buf_len) == 0) {
                    const size_t rem = (sizeof(k_tail) - 1u) - st->cua_buf_len;
                    memcpy(out_buf, k_tail + st->cua_buf_len, rem);
                    return rem;
                }
                if (st->cua_buf_len == 6u) {
                    memcpy(out_buf, "\":\"", 3u);
                    return 3u;
                }
            } else if (st->cua_buf_len > 0u) {
                /* If unique CUA key matches current prefix, force remaining key + "\":"! */
                int match_idx = -1, matches = 0;
                for (size_t i = 0u; i < k_n_cua_keys; i++) {
                    if (strncmp(k_cua_keys[i].name, st->cua_buf, st->cua_buf_len) == 0) {
                        match_idx = (int)i;
                        matches++;
                    }
                }
                if (matches == 1) {
                    const char *kn = k_cua_keys[match_idx].name;
                    const size_t kl = strlen(kn);
                    size_t pos = 0u;
                    if (st->cua_buf_len < kl) {
                        memcpy(out_buf, kn + st->cua_buf_len, kl - st->cua_buf_len);
                        pos = kl - st->cua_buf_len;
                    }
                    out_buf[pos++] = '"';
                    out_buf[pos++] = ':';
                    if (k_cua_keys[match_idx].val_kind == CUA_VAL_STR) out_buf[pos++] = '"';
                    else if (k_cua_keys[match_idx].val_kind == CUA_VAL_OBJ) out_buf[pos++] = '{';
                    return pos;
                }
            }
        }
        if (st->phase == GFSM_IN_STR && st->depth == 1u && !st->str_is_key &&
            st->cua_expect_kind == CUA_VAL_ACTION && st->cua_buf_len > 0u) {
            int match_idx = -1, matches = 0;
            for (size_t i = 0u; i < k_n_cua_actions; i++) {
                if (strncmp(k_cua_actions[i], st->cua_buf, st->cua_buf_len) == 0) {
                    match_idx = (int)i;
                    matches++;
                }
            }
            if (matches == 1) {
                const char *an = k_cua_actions[match_idx];
                const size_t al = strlen(an);
                size_t pos = 0u;
                if (st->cua_buf_len < al) {
                    memcpy(out_buf, an + st->cua_buf_len, al - st->cua_buf_len);
                    pos = al - st->cua_buf_len;
                }
                out_buf[pos++] = '"';
                return pos;
            }
        }
        if (st->phase == GFSM_EXPECT_VALUE && st->depth == 1u) {
            if (st->cua_expect_kind == CUA_VAL_ACTION || st->cua_expect_kind == CUA_VAL_STR) {
                out_buf[0] = '"';
                return 1u;
            }
            if (st->cua_expect_kind == CUA_VAL_OBJ) {
                out_buf[0] = '{';
                return 1u;
            }
        }
    } else if (st->phase == GFSM_ROOT_START) {
        out_buf[0] = '{';
        return 1u;
    }
    return 0u;
}

static int32_t find_longest_prefix_tok_in_list_masked(const q4_grammar_fsm_t *fsm,
                                                      const uint64_t *mask,
                                                      const gfsm_id_list_t *list,
                                                      const char *req, size_t req_len,
                                                      size_t *io_best_len,
                                                      int32_t cur_best) {
    for (uint32_t i = 0u; i < list->len; i++) {
        const int32_t id = list->ids[i];
        if (!mask_get(mask, id)) continue;
        const uint8_t *p = NULL;
        size_t len = q4_tok_piece(fsm->tok, id, &p);
        if (!p || len == 0u || len > req_len) continue;
        if (len < *io_best_len) continue;
        if (len == *io_best_len && cur_best >= 0 && id >= cur_best) continue;
        if (memcmp(p, req, len) == 0 && test_token_in_state(fsm, &fsm->state, id, NULL)) {
            *io_best_len = len;
            cur_best     = id;
        }
    }
    return cur_best;
}

bool q4_grammar_fsm_try_forced_token(q4_grammar_fsm_t *fsm, int32_t *out_tok) {
    if (out_tok) *out_tok = -1;
    if (!fsm) return false;
    if (fsm->state.phase == GFSM_PRE_THINK &&
        !(fsm->max_tokens_budget > 0u && fsm->rem_tokens == 0u)) {
        return false;
    }

    /* #1630 EG-A8 (llguidance#501): Unified mask-vs-forced-token path!
     * Always derive forced candidates strictly from q4_grammar_fsm_build_mask() so a forced
     * token can NEVER diverge from or be masked out by the target verify bitmask. */
    uint32_t n_allowed = 0u;
    int32_t single_tok = -1;
    const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &n_allowed, &single_tok);
    if (!mask || n_allowed == 0u) return false;
    if (single_tok >= 0) {
        if (out_tok) *out_tok = single_tok;
        return true;
    }

    if (fsm->state.phase == GFSM_DONE ||
        (fsm->max_tokens_budget > 0u && fsm->rem_tokens == 0u)) {
        for (uint32_t i = 0u; i < fsm->list_stop.len; i++) {
            const int32_t sid = fsm->list_stop.ids[i];
            if (mask_get(mask, sid)) {
                if (out_tok) *out_tok = sid;
                return true;
            }
        }
        return false;
    }

    char req[32];
    const size_t req_len = compute_forced_literal(&fsm->state, req);
    if (req_len == 0u) return false;

    size_t best_len = 0u;
    int32_t best_id = -1;
    const uint8_t c0 = (uint8_t)req[0];
    if (c0 == '{') {
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_brace_open, req, req_len, &best_len, best_id);
    } else if (c0 == '"') {
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_quote_start, req, req_len, &best_len, best_id);
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_str_special, req, req_len, &best_len, best_id);
        if (fsm->mode == Q4_GRAMMAR_CUA) {
            best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_cua_ident, req, req_len, &best_len, best_id);
        }
    } else if (c0 == ':') {
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_colon_start, req, req_len, &best_len, best_id);
    } else if (fsm->state.phase == GFSM_IN_LIT) {
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_lit_cont, req, req_len, &best_len, best_id);
    } else if (fsm->mode == Q4_GRAMMAR_CUA && is_cua_ident_byte(c0)) {
        best_id = find_longest_prefix_tok_in_list_masked(fsm, mask, &fsm->list_cua_ident, req, req_len, &best_len, best_id);
    }
    if (best_id >= 0) {
        if (out_tok) *out_tok = best_id;
        return true;
    }
    return false;
}

bool q4_grammar_fsm_check_mask_parity(q4_grammar_fsm_t *fsm, uint32_t *out_mismatches) {
    if (out_mismatches) *out_mismatches = 0u;
    if (!fsm) return false;
    uint32_t n_allowed = 0u;
    int32_t single_tok = -1;
    const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &n_allowed, &single_tok);
    if (!mask) return false;

    /* Count direct PDA-allowed tokens; detect if build_mask activated empty-mask stop fallback */
    uint32_t direct_allowed = 0u;
    for (uint32_t id = 0u; id < fsm->vocab_size; id++) {
        if (test_token_in_state(fsm, &fsm->state, (int32_t)id, NULL)) direct_allowed++;
    }

    uint32_t mismatches = 0u;
    if (direct_allowed > 0u) {
        for (uint32_t id = 0u; id < fsm->vocab_size; id++) {
            const bool m_ok = mask_get(mask, (int32_t)id);
            const bool v_ok = test_token_in_state(fsm, &fsm->state, (int32_t)id, NULL);
            if (m_ok != v_ok) mismatches++;
        }
    }
    /* Also verify unified forced-token fast-forward agrees 100% with allowed_mask! */
    int32_t ftok = -1;
    if (q4_grammar_fsm_try_forced_token(fsm, &ftok)) {
        if (ftok < 0 || (uint32_t)ftok >= fsm->vocab_size || !mask_get(mask, ftok)) {
            mismatches++;
        }
    }
    if (out_mismatches) *out_mismatches = mismatches;
    return (mismatches == 0u);
}

bool q4_grammar_fsm_token_allowed(const q4_grammar_fsm_t *fsm, int32_t tok_id) {
    if (!fsm) return true;
    return test_token_in_state(fsm, &fsm->state, tok_id, NULL);
}

bool q4_grammar_fsm_advance_token(q4_grammar_fsm_t *fsm, int32_t tok_id) {
    if (!fsm) return true;
    q4_gfsm_state_t next;
    if (!test_token_in_state(fsm, &fsm->state, tok_id, &next)) return false;
    if (!fsm->suppress_rb_push) {
        fsm->rb_hist[fsm->rb_head].state      = fsm->state;
        fsm->rb_hist[fsm->rb_head].rem_tokens = fsm->rem_tokens;
        fsm->rb_head = (fsm->rb_head + 1u) % GFSM_ROLLBACK_CAP;
        if (fsm->rb_count < GFSM_ROLLBACK_CAP) fsm->rb_count++;
    }
    fsm->state = next;
    if (fsm->max_tokens_budget > 0u && fsm->rem_tokens > 0u &&
        !q4_tok_is_stop(fsm->tok, tok_id)) {
        fsm->rem_tokens--;
    }
    return true;
}

uint32_t q4_grammar_fsm_guide_drafts(q4_grammar_fsm_t *fsm,
                                     int32_t *io_drafts,
                                     uint32_t n_drafts,
                                     uint32_t max_drafts,
                                     uint32_t *out_overridden_mask,
                                     uint32_t *out_n_forced) {
    if (out_overridden_mask) *out_overridden_mask = 0u;
    if (out_n_forced)        *out_n_forced        = 0u;
    if (!fsm || !io_drafts || max_drafts == 0u) return n_drafts;

    const q4_gfsm_state_t saved_state = fsm->state;
    const uint32_t saved_rem   = fsm->rem_tokens;
    const bool saved_suppress  = fsm->suppress_rb_push;
    fsm->suppress_rb_push      = true;
    uint32_t kept = 0u;
    uint32_t ov_mask = 0u;
    uint32_t n_forced = 0u;
    const uint32_t lim = (max_drafts < 32u) ? max_drafts : 32u;

    for (uint32_t d = 0u; d < lim; d++) {
        /* #1408 W4D-3 + #1630 EG-A8: Native-BPE-first draft preservation gated strictly by
         * the unified canonical bitmask (zero mask/verify divergence & zero rem_tokens leak!). */
        if (d < n_drafts && io_drafts[d] >= 0 && (uint32_t)io_drafts[d] < fsm->vocab_size) {
            uint32_t na = 0u;
            int32_t st = -1;
            const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &na, &st);
            if (mask && mask_get(mask, io_drafts[d]) &&
                q4_grammar_fsm_advance_token(fsm, io_drafts[d])) {
                kept = d + 1u;
                if (q4_tok_is_stop(fsm->tok, io_drafts[d])) break;
                continue;
            }
        }
        int32_t ftok = -1;
        if (q4_grammar_fsm_try_forced_token(fsm, &ftok) && ftok >= 0) {
            if (d >= n_drafts || io_drafts[d] != ftok) {
                io_drafts[d] = ftok;
                ov_mask |= (1u << d);
            }
            n_forced++;
            if (!q4_grammar_fsm_advance_token(fsm, ftok)) break;
            kept = d + 1u;
            if (q4_tok_is_stop(fsm->tok, ftok)) break;
            continue;
        }
        /* Illegal draft token with no unique forced rescue -> truncate before verify! */
        break;
    }

    fsm->state            = saved_state;
    fsm->rem_tokens       = saved_rem;
    fsm->suppress_rb_push = saved_suppress;
    if (out_overridden_mask) *out_overridden_mask = ov_mask;
    if (out_n_forced)        *out_n_forced        = n_forced;
    return kept;
}

/* EG-B3 (#1655): Grammar-exact pruning for any general ancestor-closed K<=8 tree (Spine or Astra-Tree).
 * Preserves exact (state, rem_tokens, suppress_rb_push) across every node path with zero state leak.
 * Prunes any node whose token is illegal under its parent's exact FSM state; if every root child is
 * illegal, attempts a deterministic forced-token structural chain before falling back to K=1. */
int q4_grammar_fsm_prune_tree(q4_grammar_fsm_t *fsm,
                              const q4_spec_tree_t *in,
                              uint32_t max_nodes,
                              q4_spec_tree_t *out) {
    if (!in || !out || !q4_tree_validate_general(in)) return -1;
    if (max_nodes < 1u) return -1;
    if (max_nodes > Q4_TREE_MAX_NODES) max_nodes = Q4_TREE_MAX_NODES;
    if (!fsm) {
        if (in->k_nodes <= max_nodes) {
            *out = *in;
            return 0;
        }
        q4_spec_tree_t tmp;
        memset(&tmp, 0, sizeof(tmp));
        for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) tmp.slot_idx[i] = 0xFFu;
        tmp.k_nodes    = max_nodes;
        tmp.tree_kind  = in->tree_kind;
        uint8_t out_deg[Q4_TREE_MAX_NODES] = { 0 };
        for (uint32_t i = 0u; i < max_nodes; i++) {
            tmp.tokens[i]     = in->tokens[i];
            tmp.parent_idx[i] = in->parent_idx[i];
            tmp.depth[i]      = in->depth[i];
            tmp.slot_idx[i]   = in->slot_idx[i];
            if (i > 0u) {
                uint8_t p = tmp.parent_idx[i];
                tmp.is_fork_child[i] = (out_deg[p] > 0u) ? 1u : 0u;
                out_deg[p]++;
            }
        }
        uint32_t nf = 0u;
        for (uint32_t i = 0u; i < max_nodes; i++) {
            if (out_deg[i] >= 2u) nf += (uint32_t)(out_deg[i] - 1u);
        }
        tmp.n_forks = nf;
        *out = tmp;
        return 0;
    }

    const q4_gfsm_state_t saved_state    = fsm->state;
    const uint32_t        saved_rem      = fsm->rem_tokens;
    const bool            saved_suppress = fsm->suppress_rb_push;
    fsm->suppress_rb_push = true;

    q4_spec_tree_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) tmp.slot_idx[i] = 0xFFu;

    q4_gfsm_state_t node_st[Q4_TREE_MAX_NODES];
    uint32_t        node_rem[Q4_TREE_MAX_NODES];
    int8_t          old_to_new[Q4_TREE_MAX_NODES];
    uint8_t         out_deg[Q4_TREE_MAX_NODES];
    for (uint32_t i = 0u; i < Q4_TREE_MAX_NODES; i++) {
        old_to_new[i] = -1;
        out_deg[i]    = 0u;
    }

    tmp.tokens[0]        = in->tokens[0];
    tmp.parent_idx[0]    = 0xFFu;
    tmp.depth[0]         = 0u;
    tmp.is_fork_child[0] = 0u;
    tmp.slot_idx[0]      = 0xFFu;
    tmp.tree_kind        = in->tree_kind;
    node_st[0]           = saved_state;
    node_rem[0]          = saved_rem;
    old_to_new[0]        = 0;
    uint32_t out_k       = 1u;

    for (uint32_t i = 1u; i < in->k_nodes && out_k < max_nodes; i++) {
        const uint8_t old_p = in->parent_idx[i];
        if (old_p >= i || old_to_new[old_p] < 0) continue;
        const int32_t tok = in->tokens[i];
        if (tok < 0 || (uint32_t)tok >= fsm->vocab_size) continue;

        fsm->state      = node_st[old_p];
        fsm->rem_tokens = node_rem[old_p];
        uint32_t na = 0u;
        int32_t  st = -1;
        const uint64_t *mask = q4_grammar_fsm_build_mask(fsm, &na, &st);
        const bool legal = (st >= 0) ? (tok == st)
                                     : (mask != NULL && na > 0u && mask_get(mask, tok));
        if (!legal) continue;
        if (!q4_grammar_fsm_advance_token(fsm, tok)) continue;

        const uint8_t new_p = (uint8_t)old_to_new[old_p];
        /* Guard sibling uniqueness in output */
        bool dup = false;
        for (uint32_t j = (uint32_t)new_p + 1u; j < out_k; j++) {
            if (tmp.parent_idx[j] == new_p && tmp.tokens[j] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        const uint32_t nid = out_k++;
        tmp.tokens[nid]        = tok;
        tmp.parent_idx[nid]    = new_p;
        tmp.depth[nid]         = (uint8_t)(tmp.depth[new_p] + 1u);
        tmp.is_fork_child[nid] = (out_deg[new_p] > 0u) ? 1u : 0u;
        tmp.slot_idx[nid]      = (uint8_t)(tmp.depth[nid] - 1u);
        out_deg[new_p]++;
        old_to_new[i]          = (int8_t)nid;
        node_st[i]             = fsm->state;
        node_rem[i]            = fsm->rem_tokens;
    }

    /* If all draft children of root were illegal, inject any deterministic forced structural chain */
    if (out_k == 1u && max_nodes > 1u) {
        fsm->state      = saved_state;
        fsm->rem_tokens = saved_rem;
        while (out_k < max_nodes) {
            int32_t ftok = -1;
            if (!q4_grammar_fsm_try_forced_token(fsm, &ftok) || ftok < 0) break;
            if (!q4_grammar_fsm_advance_token(fsm, ftok)) break;
            const uint8_t new_p = (uint8_t)(out_k - 1u);
            const uint32_t nid  = out_k++;
            tmp.tokens[nid]        = ftok;
            tmp.parent_idx[nid]    = new_p;
            tmp.depth[nid]         = (uint8_t)(tmp.depth[new_p] + 1u);
            tmp.is_fork_child[nid] = 0u;
            tmp.slot_idx[nid]      = (uint8_t)(tmp.depth[nid] - 1u);
            out_deg[new_p]++;
            if (q4_tok_is_stop(fsm->tok, ftok)) break;
        }
    }

    uint32_t nf = 0u;
    for (uint32_t i = 0u; i < out_k; i++) {
        if (out_deg[i] >= 2u) nf += (uint32_t)(out_deg[i] - 1u);
    }
    tmp.k_nodes = out_k;
    tmp.n_forks = nf;

    fsm->state            = saved_state;
    fsm->rem_tokens       = saved_rem;
    fsm->suppress_rb_push = saved_suppress;

    *out = tmp;
    return 0;
}
