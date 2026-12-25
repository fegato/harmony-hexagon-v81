/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex_fastpath.h — Fail-Closed < 1 ms Bilingual (EN + AR + Eastern-Arabic)
 *                        Deterministic Solver & Tool-Intent Pre-Router
 *
 * Strictly zero-malloc, thread-safe, reentrant C11 fast path for Tier-0 Reflex:
 *   - Pure arithmetic expressions (0..9, Eastern-Arabic ٠..٩, Persian ۰..۹)
 *     using exact overflow-checked rational arithmetic (0.1 + 0.2 == 0.3 exact)
 *   - Exact SI / metric / temperature / IEC-byte / time / volume unit conversions
 *   - Exact Gregorian <-> Tabular Islamic (Hijri civil) calendar & weekday math
 *   - Zero-ambiguity explicit tool-intent pre-classification hints
 *     (@pc, @me, /image, /ocr, /voice, /office + Arabic slash commands)
 *
 * Fail-Closed Guarantee (0.000% False-Positive Rate):
 *   Returns Q4_RF_FP_NO_MATCH on ANY word problem, nuance, ambiguous unit
 *   (ton/gallon/cup/GB/month/year), non-terminating repeating fraction,
 *   overflow, date-like expression, Um Al-Qura / sighting query, or natural
 *   language sentence -> caller routes directly to full V7 35B MoE.
 */

#ifndef Q4_REFLEX_FASTPATH_H
#define Q4_REFLEX_FASTPATH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_RF_FP_MAX_QUERY_BYTES  512u
#define Q4_RF_FP_ANSWER_CAP       256u
#define Q4_RF_FP_ROUTE_JSON_CAP    64u

typedef enum q4_rf_fp_status_e {
    Q4_RF_FP_NO_MATCH  = 0, /* Fail-closed: route to full V7 35B MoE / neural router */
    Q4_RF_FP_SOLVED    = 1, /* 100.00% exact deterministic answer in result.answer */
    Q4_RF_FP_TOOL_HINT = 2  /* Zero-ambiguity explicit tool/MCP route hint */
} q4_rf_fp_status_t;

typedef enum q4_rf_fp_kind_e {
    Q4_RF_FP_KIND_NONE         = 0,
    Q4_RF_FP_KIND_ARITHMETIC   = 1,
    Q4_RF_FP_KIND_UNIT_CONVERT = 2,
    Q4_RF_FP_KIND_CALENDAR     = 3,
    Q4_RF_FP_KIND_TOOL_HINT    = 4
} q4_rf_fp_kind_t;

typedef enum q4_rf_fp_lang_e {
    Q4_RF_FP_LANG_EN = 0,
    Q4_RF_FP_LANG_AR = 1
} q4_rf_fp_lang_t;

typedef enum q4_rf_fp_tool_e {
    Q4_RF_FP_TOOL_NONE        = 0,
    Q4_RF_FP_TOOL_OFFICE_DOC  = 1,
    Q4_RF_FP_TOOL_VOICE_AUDIO = 2,
    Q4_RF_FP_TOOL_IMAGE_GEN   = 3,
    Q4_RF_FP_TOOL_OCR_SCAN    = 4,
    Q4_RF_FP_TOOL_MCP_REMOTE  = 5
} q4_rf_fp_tool_t;

typedef struct q4_rf_fastpath_result {
    q4_rf_fp_status_t status;
    q4_rf_fp_kind_t   kind;
    q4_rf_fp_lang_t   lang;
    q4_rf_fp_tool_t   tool_hint;
    uint32_t          suggested_route;  /* matches q4_rf_route_t (0=tier0,1=tier1,2=mcp,3=media) */
    uint32_t          suggested_handle; /* matches q4_rf_handle_t (0=@pc,1=@me,2=none) */
    bool              has_exact_i64;
    int64_t           exact_i64;
    double            numeric_value;
    uint64_t          elapsed_ns;
    char              answer[Q4_RF_FP_ANSWER_CAP];
    char              answer_ar[Q4_RF_FP_ANSWER_CAP];
    char              route_json[Q4_RF_FP_ROUTE_JSON_CAP];
} q4_rf_fastpath_result_t;

/* Evaluate a UTF-8 query against the fail-closed deterministic Tier-0 fast path.
 * Strictly zero heap allocations; thread-safe & reentrant.
 * Returns Q4_RF_FP_NO_MATCH (0), Q4_RF_FP_SOLVED (1), or Q4_RF_FP_TOOL_HINT (2). */
q4_rf_fp_status_t q4_reflex_fastpath_eval(const char *utf8_query,
                                          size_t query_len,
                                          q4_rf_fastpath_result_t *out_res);

/* Convenience wrapper for NUL-terminated UTF-8 strings. */
q4_rf_fp_status_t q4_reflex_fastpath_eval_cstr(const char *utf8_query,
                                               q4_rf_fastpath_result_t *out_res);

/* Pure exact calendar primitives (bijective, overflow-safe, zero malloc). */
bool q4_rf_cal_greg_is_valid(int32_t y, int32_t m, int32_t d);
bool q4_rf_cal_hijri_is_valid(int32_t y, int32_t m, int32_t d);
bool q4_rf_cal_greg_to_hijri_tabular(int32_t gy, int32_t gm, int32_t gd,
                                     int32_t *out_hy, int32_t *out_hm, int32_t *out_hd);
bool q4_rf_cal_hijri_tabular_to_greg(int32_t hy, int32_t hm, int32_t hd,
                                     int32_t *out_gy, int32_t *out_gm, int32_t *out_gd);
/* Returns 0=Monday .. 6=Sunday, or -1 if invalid date. */
int  q4_rf_cal_greg_weekday(int32_t gy, int32_t gm, int32_t gd);

#ifdef __cplusplus
}
#endif

#endif /* Q4_REFLEX_FASTPATH_H */
