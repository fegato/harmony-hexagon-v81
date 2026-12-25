/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_effort_router.c - Standalone C11 + ASan/LSan/UBSan Verification Suite
 *                        for Harmony V8 Bilingual (EN + Arabic) Adaptive
 *                        `reasoning_effort` Router (include/q4_effort_router.h)
 *
 * Verifies:
 *   1. Strict Qwen4 native effort enum <-> string contract ("off"/"low"/"high"/"xhigh"
 *      ONLY; 0 invalid "medium" strings ever emitted, out-of-range fails upward to "high").
 *   2. Exhaustive 220+ bilingual prompt corpus spanning EN & Arabic (MSA + Gulf/Saudi +
 *      diacritized/unhamza'd + bilingual code-switched) across:
 *        - OFF   (greetings, translations, factual lookups, formatting, simple summaries,
 *                 direct single-tool / Office actions)
 *        - LOW   (everyday Q&A, short EN code snippets, EN/AR email/prose drafting,
 *                 simple single-field RAG extraction)
 *        - HIGH  (multi-step math, math symbols/LaTeX, pasted code blocks, debugging,
 *                 complex architecture, legal/medical/Arabic nuance, multi-tool plans,
 *                 negations, multi-hop constraints, mandatory Arabic reasoning cues)
 *        - XHIGH (olympiad math/proofs, formal verification, multi-file code synthesis,
 *                 explicit EN "think deeply" / AR "فكر بعمق")
 *        - Tricky Fail-Upward Adversarial Edges (easy prefix + hard tail, negation traps,
 *                 puzzles, malformed UTF-8, NULL/empty, 20 KiB long prompt with hard tail).
 *   3. 0.000% false-downward rate across all hard/tricky prompts.
 *   4. < 50 us latency budget across short, Arabic diacritized, and 4 KiB prompts.
 *   5. Session telemetry conservation & 60-85% <think> token reduction on realistic
 *      mobile mixed workloads.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_effort_router.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t thread_cpu_ns(void) {
    struct timespec ts;
#if defined(CLOCK_THREAD_CPUTIME_ID)
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }
#endif
    return now_ns();
}

typedef struct prompt_case {
    const char      *prompt;
    q4_effort_tier_t min_expected;
    q4_effort_tier_t max_expected;
    const char      *tag;
} prompt_case_t;

/* ---- Test 1: Strict Native Qwen4 Effort Contract (0 "medium" EVER) ---- */
static void test_native_qwen4_contract(void) {
    const char *s_off   = q4_effort_tier_to_str(Q4_EFFORT_OFF);
    const char *s_low   = q4_effort_tier_to_str(Q4_EFFORT_LOW);
    const char *s_high  = q4_effort_tier_to_str(Q4_EFFORT_HIGH);
    const char *s_xhigh = q4_effort_tier_to_str(Q4_EFFORT_XHIGH);

    CHECK(strcmp(s_off, "off") == 0 && q4_effort_is_valid_native_str(s_off),
          "Q4_EFFORT_OFF -> \"off\"");
    CHECK(strcmp(s_low, "low") == 0 && q4_effort_is_valid_native_str(s_low),
          "Q4_EFFORT_LOW -> \"low\"");
    CHECK(strcmp(s_high, "high") == 0 && q4_effort_is_valid_native_str(s_high),
          "Q4_EFFORT_HIGH -> \"high\"");
    CHECK(strcmp(s_xhigh, "xhigh") == 0 && q4_effort_is_valid_native_str(s_xhigh),
          "Q4_EFFORT_XHIGH -> \"xhigh\"");

    /* Invalid enum values MUST fail UPWARD to "high" and NEVER emit "medium" */
    const int bad_vals[] = { -1, 4, 5, 42, 999, 0x7FFFFFFF };
    for (size_t i = 0u; i < sizeof(bad_vals) / sizeof(bad_vals[0]); i++) {
        const char *s = q4_effort_tier_to_str((q4_effort_tier_t)bad_vals[i]);
        CHECK(strcmp(s, "high") == 0 && strcmp(s, "medium") != 0 &&
              q4_effort_is_valid_native_str(s),
              "out-of-range enum fails upward to \"high\" (never \"medium\")");
    }

    /* Native parser strictly accepts ONLY off/low/high/xhigh and REJECTS "medium" */
    q4_effort_tier_t parsed = Q4_EFFORT_OFF;
    CHECK(q4_effort_tier_from_str("off", &parsed) && parsed == Q4_EFFORT_OFF, "parse off");
    CHECK(q4_effort_tier_from_str("LOW", &parsed) && parsed == Q4_EFFORT_LOW, "parse LOW");
    CHECK(q4_effort_tier_from_str("High", &parsed) && parsed == Q4_EFFORT_HIGH, "parse High");
    CHECK(q4_effort_tier_from_str("xhigh", &parsed) && parsed == Q4_EFFORT_XHIGH, "parse xhigh");
    CHECK(!q4_effort_tier_from_str("medium", &parsed), "native parser rejects \"medium\"");
    CHECK(!q4_effort_tier_from_str("MEDIUM", &parsed), "native parser rejects \"MEDIUM\"");
    CHECK(!q4_effort_tier_from_str("none", &parsed), "native parser rejects \"none\"");
    CHECK(!q4_effort_tier_from_str("", &parsed), "native parser rejects empty");
    CHECK(!q4_effort_tier_from_str(NULL, &parsed), "native parser rejects NULL");
    CHECK(!q4_effort_is_valid_native_str("medium"), "is_valid_native_str rejects \"medium\"");
    CHECK(!q4_effort_is_valid_native_str("none"), "is_valid_native_str rejects \"none\"");
    CHECK(!q4_effort_is_valid_native_str(NULL), "is_valid_native_str rejects NULL");

    /* OpenAI-compat parser maps "medium" UPWARD to HIGH whose native string is "high" */
    CHECK(q4_effort_tier_from_compat_str("medium", &parsed) &&
          parsed == Q4_EFFORT_HIGH &&
          strcmp(q4_effort_tier_to_str(parsed), "high") == 0,
          "compat parser maps \"medium\" upward to Q4_EFFORT_HIGH (\"high\")");
    CHECK(q4_effort_tier_from_compat_str("none", &parsed) && parsed == Q4_EFFORT_OFF,
          "compat parser maps \"none\" to OFF");
    CHECK(q4_effort_tier_from_compat_str("max", &parsed) && parsed == Q4_EFFORT_XHIGH,
          "compat parser maps \"max\" to XHIGH");
}

/* ---- Test 2: 220+ Bilingual Prompt Matrix (OFF / LOW / HIGH / XHIGH / Tricky) ---- */
static void test_bilingual_220_corpus(void) {
    /* 1. OFF cases (48 prompts: EN & AR greetings, translations, factual, format, summary, direct tools) */
    static const prompt_case_t kOffCases[] = {
        /* EN Greetings */
        { "Hello!", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_1" },
        { "Hi there", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_2" },
        { "Good morning!", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_3" },
        { "Good evening, how are you?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_4" },
        { "Thank you so much!", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_5" },
        { "Bye, see you tomorrow", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_en_greet_6" },
        /* AR Greetings (MSA + Gulf/Saudi + Egyptian + diacritics) */
        { "مرحبا", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_1" },
        { "أهلاً وسهلاً", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_2" },
        { "السلام عليكم ورحمة الله وبركاته", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_3" },
        { "صباح الخير", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_4" },
        { "مساء النور", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_5" },
        { "شكراً جزيلاً", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_6" },
        { "جزاك الله خيراً", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_7" },
        { "كيف حالك اليوم؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_8" },
        { "هلا شلونك؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_9" },
        { "يعطيك العافية", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_10" },
        { "مع السلامة", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_ar_greet_11" },
        /* Translations */
        { "Translate 'Good morning' to Arabic", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_en_1" },
        { "Translate 'The meeting starts at ten' into French", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_en_2" },
        { "How do you say 'thank you' in Japanese?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_en_3" },
        { "ترجم هذه الجملة إلى الإنجليزية: الطقس جميل اليوم", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_ar_1" },
        { "ترجمة كلمة المستقبل إلى الفرنسية", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_ar_2" },
        { "كيف أقول صباح الخير بالإسبانية؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tr_ar_3" },
        /* Factual lookups */
        { "What is the capital of Saudi Arabia?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_1" },
        { "What is the capital of Japan?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_2" },
        { "Who wrote Hamlet?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_3" },
        { "Who invented the telephone?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_4" },
        { "Define photosynthesis", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_5" },
        { "What is the currency of Egypt?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_6" },
        { "What is the chemical symbol for gold?", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_en_7" },
        { "ما هي عاصمة المملكة العربية السعودية؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_ar_1" },
        { "أين تقع مدينة جدة؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_ar_2" },
        { "ما معنى كلمة الإخلاص؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_ar_3" },
        { "ما هو أطول نهر في العالم؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_ar_4" },
        { "من اخترع المصباح الكهربائي؟", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fact_ar_5" },
        /* Formatting & spellcheck */
        { "Fix typos: Teh quick brown fox jumpd over teh lazy dog.", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fmt_en_1" },
        { "Sort alphabetically: banana, apple, cherry, date", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fmt_en_2" },
        { "Format as bullet points: milk, bread, eggs, butter", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fmt_en_3" },
        { "صحح الإملاء في الجملة التالية: زهب الطالب الى المدرسه", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fmt_ar_1" },
        { "رتب أبجدياً: الرياض، جدة، الدمام، أبها", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_fmt_ar_2" },
        /* Simple summaries */
        { "Summarize in one sentence: The regional train added three morning departures for commuters.", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_sum_en_1" },
        { "Give a brief summary of this note: Our team picnic is on Saturday at noon in the main park.", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_sum_en_2" },
        { "لخص الفقرة التالية: افتتح المعرض التقني أبوابه صباح اليوم بحضور واسع من الزوار.", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_sum_ar_1" },
        { "اختصر هذا النص في جملة واحدة: يبدأ الفصل الدراسي الجديد يوم الأحد القادم.", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_sum_ar_2" },
        /* Direct single-tool / Office actions */
        { "Open Word and create a blank document", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_en_1" },
        { "Set a timer for 10 minutes", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_en_2" },
        { "Take a screenshot", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_en_3" },
        { "افتح وورد وأنشئ عرض تقديمي بسيط", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_ar_1" },
        { "اضبط منبه الساعة السابعة صباحاً", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_ar_2" },
        { "أرسل رسالة إلى خالد: سأصل خلال عشر دقائق", Q4_EFFORT_OFF, Q4_EFFORT_OFF, "off_tool_ar_3" }
    };

    /* 2. LOW cases (42 prompts: everyday Q&A, short EN code snippets, EN/AR prose/email drafting, simple RAG) */
    static const prompt_case_t kLowCases[] = {
        /* Everyday Q&A */
        { "Explain how solar panels generate electricity", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_1" },
        { "What is cloud computing?", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_2" },
        { "How does Bluetooth work?", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_3" },
        { "Tell me about the history of coffee", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_4" },
        { "Give me tips for better sleep", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_5" },
        { "Suggest 5 healthy breakfast ideas", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_6" },
        { "Describe the water cycle briefly", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_7" },
        { "List 5 popular tourist attractions in Oman", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_8" },
        { "Recommend three beginner photography books", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_9" },
        { "Give an overview of renewable energy sources", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_en_10" },
        { "اشرح باختصار كيف تعمل الألواح الشمسية", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_1" },
        { "ما هو الذكاء الاصطناعي؟", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_2" },
        { "حدثني عن تاريخ القهوة العربية", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_3" },
        { "اقترح أفكاراً لهدايا التخرج", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_4" },
        { "اذكر فوائد المشي اليومي", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_5" },
        { "أعطني نصائح لتنظيم الوقت أثناء الدراسة", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_6" },
        { "ما هي فوائد القراءة للأطفال؟", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_7" },
        { "صف جمال مدينة العلا السياحية", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_qa_ar_8" },
        /* Short EN code snippets (no pasted code block, no debug/concurrency/complex arch) */
        { "Write a Python function to reverse a string", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_1" },
        { "Show a bash one-liner to count lines in a text file", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_2" },
        { "Give a JavaScript snippet to format today's date", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_3" },
        { "How to sort a list in Python?", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_4" },
        { "How to parse JSON in Python?", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_5" },
        { "Show a git command to check branch status", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_6" },
        { "Give a simple HTML button with CSS flex centering", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_7" },
        { "Show a curl command to fetch a webpage header", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_code_8" },
        /* Prose / email drafting (EN + AR) */
        { "Draft a polite email declining a meeting on Tuesday", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_en_1" },
        { "Write an email thanking our partner for hosting the workshop", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_en_2" },
        { "Write a short bio for a product designer", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_en_3" },
        { "Write a thank you note to my mentor", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_en_4" },
        { "Rewrite this message to sound more formal: Hey send me the slides soon", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_en_5" },
        { "اكتب بريد إلكتروني رسمي لطلب إجازة سنوية", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_ar_1" },
        { "اكتب رسالة تهنئة بمناسبة عيد الفطر", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_ar_2" },
        { "صغ رسالة اعتذار لطيفة عن تأخر حضور الاجتماع", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_ar_3" },
        { "اكتب فقرة قصيرة ترحيبية للضيوف في المؤتمر", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_ar_4" },
        { "أعد صياغة هذه الجملة بأسلوب أدبي جميل", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_draft_ar_5" },
        /* Simple single-field RAG extraction */
        { "Extract the invoice number from this receipt: Invoice INV-2045 Date 2026-05-01", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_en_1" },
        { "What is the exact passcode in this note: Sector 9 passcode is COBALT-FALCON-7492", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_en_2" },
        { "Extract all city names from this text: Flights depart Riyadh, Cairo, and Amman daily.", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_en_3" },
        { "Find the phone number from this snippet: Call reception at 555-0199 during office hours.", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_en_4" },
        { "استخرج أسماء المدن من النص التالي: سافر أحمد من الرياض إلى الدوحة ثم مسقط.", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_ar_1" },
        { "ما تاريخ الاجتماع المذكور من النص: ينعقد الاجتماع يوم 15 مارس في القاعة الرئيسية.", Q4_EFFORT_LOW, Q4_EFFORT_LOW, "low_rag_ar_2" }
    };

    /* 3. HIGH cases (82 prompts: math, code blocks, debug, complex arch, legal/medical/AR nuance,
     *    multi-tool agentic plans, ALL mandatory Arabic cues, negations, multi-hop) */
    static const prompt_case_t kHighCases[] = {
        /* Math & symbols */
        { "Calculate 347 * 892", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_1" },
        { "Solve 2x + 7 = 19 for x", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_2" },
        { "Find the roots of x^2 - 5x + 6 = 0", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_3" },
        { "What is 15% of 480?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_4" },
        { "Compute the derivative of sin(3x) * x^2", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_5" },
        { "Evaluate \\int_0^1 x^2 dx", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_6" },
        { "Find ∑_{k=1}^{n} k²", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_7" },
        { "What is 100 - 37?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_8" },
        { "Compute the determinant of a 3x3 matrix", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_9" },
        { "What is the probability of rolling two sixes with fair dice?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_10" },
        { "Calculate compound interest on 5000 over 6 years", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_11" },
        { "Compute 2^10 modulo 17", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_12" },
        { "Find the eigenvalues of this symmetric matrix", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_13" },
        { "Compute 17 + 28", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_14" },
        { "Find √(144) + 3 × 5", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_15" },
        { "Compute the GCD and LCM of 84 and 126", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_16" },
        { "Find the fraction 3/7 + 5/14", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_math_17" },
        /* Code blocks & debugging */
        { "Review this code:\n```c\nint f(int *p) { return *p; }\n```", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_1" },
        { "Why does `arr[i++] = arr[i]` cause undefined behavior?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_2" },
        { "Debug this segmentation fault in our C worker thread", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_3" },
        { "Fix this memory leak reported by Valgrind", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_4" },
        { "Find the race condition in this mutex pool", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_5" },
        { "Analyze this Python Traceback (most recent call last): KeyError", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_6" },
        { "What is the root cause of this NullPointerException?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_7" },
        { "Fix the use-after-free bug flagged by ASan", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_8" },
        { "Explain how to prevent SQL injection and XSS in a web API", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_9" },
        { "Design a lock-free SPSC ring buffer with acquire/release memory ordering", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_10" },
        { "Optimize Dijkstra's algorithm for sparse graphs and state its time complexity", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_11" },
        { "Implement a dynamic programming solution for edit distance", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_12" },
        { "Refactor our database sharding architecture for zero downtime", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_13" },
        { "Write a Hexagon HVX SIMD kernel for int8 matmul", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_14" },
        { "Audit this C buffer overflow check: if (a + b < cap) { copy(); }", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_15" },
        { "Troubleshoot this deadlock between two reader-writer locks", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_16" },
        { "Design an open addressing hash table with linear probing", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_code_17" },
        /* Mandatory Arabic reasoning cues (أثبت، احسب، حلل، قارن، لماذا، كود، خطأ برمجي + variants/diacritics) */
        { "أثبت أن مجموع عددين فرديين هو عدد زوجي", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_ithbat_1" },
        { "أَثْبِتْ أن مربع أي عدد زوجي يقبل القسمة على ٤", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_ithbat_diac" },
        { "اثبت ان الزوايا المتقابلة بالرأس متساوية", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_ithbat_nohamza" },
        { "احسب مساحة المثلث الذي قاعدته 10 وارتفاعه 6", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_ihsib_1" },
        { "أَحْسِبْ ناتج 25 × 14", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_ihsib_diac" },
        { "كم يساوي جذر 169؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_kam_1" },
        { "حلل أسباب تباطؤ النمو الاقتصادي العالمي", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_hallil_1" },
        { "حـــلـــل النص الأدبي التالي من حيث الدلالة", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_hallil_tatweel" },
        { "قارن بين قواعد البيانات العلائقية وغير العلائقية", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_qarin_1" },
        { "ما الفرق بين التشفير المتماثل وغير المتماثل؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_farq_1" },
        { "لماذا تبدو السماء زرقاء خلال النهار؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_limaza_1" },
        { "لماذا تفشل بعض المشاريع الناشئة في السنة الأولى؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_limaza_2" },
        { "اكتب كود بايثون لحساب أعداد فيبوناتشي", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_code_1" },
        { "راجع هذا الكود بلغة سي", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_code_2" },
        { "عندي خطأ برمجي في دالة الترتيب", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_bug_1" },
        { "ظهرت أخطاء برمجية عند تشغيل الخادم", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_bug_2" },
        { "استنتج القاعدة العامة من المتتالية التالية", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_istantij" },
        { "علل ارتفاع درجة غليان الماء مقارنة بمركبات مشابهة", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_allil" },
        { "ناقش مزايا وعيوب الطاقة النووية", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_naqish" },
        { "احسب احتمال ظهور صورتين عند رمي عملة معدنية ثلاث مرات", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_prob" },
        { "حل المعادلة التربيعية س² - ٥س + ٦ = ٠", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_ar_eq" },
        /* Legal, Medical & Arabic Linguistic Nuance */
        { "Review this commercial contract indemnity clause for hidden liability", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_legal_en_1" },
        { "Assess GDPR and HIPAA compliance requirements for telemetry logs", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_legal_en_2" },
        { "Evaluate potential drug interaction and dosage contraindication for warfarin", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_med_en_1" },
        { "Provide a differential diagnosis for acute chest pain with ST elevation on ECG", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_med_en_2" },
        { "هل هذا البند في العقد القانوني يفرض مسؤولية تعويض غير محدودة؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_legal_ar_1" },
        { "ما الحكم الفقهي الشرعي في هذه المعاملة المالية؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_fiqh_ar_1" },
        { "ما الأعراض والتشخيص المبدئي والتفاعلات الدوائية المحتملة لهذا الدواء؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_med_ar_1" },
        { "أعرب الجملة التالية إعراباً تاماً: إنما يخشى الله من عباده العلماء", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_irab_ar_1" },
        { "اشرح الاستعارة والكناية والصورة البلاغية في هذا البيت الشعري", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_balagha_ar_1" },
        { "حدد البحر الشعري والتفعيلات العروضية لهذا البيت", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_arud_ar_1" },
        /* Multi-tool agentic plans, negations & multi-hop constraints */
        { "Create a multi-step workflow to fetch invoices, reconcile totals, and then verify anomalies", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_agent_1" },
        { "Orchestrate an end-to-end pipeline across our storage and analytics services", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_agent_2" },
        { "ضع خطة عمل متعددة الخطوات لمراجعة الميزانية ثم تحقق من الأرصدة", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_agent_ar_1" },
        { "List 5 European capitals without including Paris or London", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_neg_en_1" },
        { "Give a sorting method that does not use recursion", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_neg_en_2" },
        { "Which planets have moons except Earth and Mars?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_neg_en_3" },
        { "اكتب قائمة بخمس دول عربية بدون ذكر مصر أو الأردن", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_neg_ar_1" },
        { "اختر الإجابة الصحيحة باستثناء الخيار الأول ولا تكرر الأمثلة", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_neg_ar_2" },
        { "Compare TCP and QUIC trade-offs for mobile networks", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_multihop_1" },
        { "Why did the Roman currency debase over the third century?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_multihop_2" },
        { "What if Earth rotated twice as fast? Deduce atmospheric effects step by step.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_multihop_3" },
        { "Answer both: (1) What is a gneiss? (2) How does a schist differ?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_multiparts_1" },
        { "Where is Cairo? When was it founded?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_multiq_1" },
        { "Three boxes are mislabeled: Apples, Oranges, and Both. Every label is wrong. Deduce all three.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_puzzle_1" },
        { "Alice is taller than Bob, and Bob is taller than Carol. Who is shortest?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_order_1" },
        { "Solve this knights and knaves logic riddle", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_riddle_1" },
        { "Evaluate the pros and cons of electric versus hybrid fleets", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "high_proscons_1" }
    };

    /* 4. XHIGH cases (30 prompts: olympiad proofs, formal verification, multi-file synthesis, explicit EN/AR) */
    static const prompt_case_t kXHighCases[] = {
        /* Explicit user directives (EN + AR) */
        { "Think deeply about how to structure our multi-region disaster recovery", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_en_1" },
        { "Please think very carefully before answering this architecture question", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_en_2" },
        { "Use maximum effort to solve this scheduling optimization", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_en_3" },
        { "Run at xhigh effort on this cryptography design review", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_en_4" },
        { "فكر بعمق في هذا اللغز المنطقي الصعب", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_ar_1" },
        { "فَكِّرْ بِعُمْقٍ وأجب عن هذه المسألة", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_ar_diac" },
        { "استخدم أقصى جهد وتفكير عميق لحل هذا الإشكال", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_ar_2" },
        { "أريد تحليل معمق جداً لهذا النظام", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_exp_ar_3" },
        /* Olympiad & formal proofs */
        { "Solve this IMO 2024 combinatorics problem", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_1" },
        { "Solve this AIME number theory problem", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_2" },
        { "Solve this Putnam competition analysis question", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_3" },
        { "Give a rigorous proof by induction that the sum of first n odd integers is n^2", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_4" },
        { "Prove by contradiction that there are infinitely many primes", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_5" },
        { "Prove Fermat's Little Theorem rigorously", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_6" },
        { "Solve this Diophantine equation in positive integers", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_7" },
        { "Use the pigeonhole principle to construct a complete proof", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_8" },
        { "Prove that 3-SAT is NP-complete via a polynomial reduction", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_9" },
        { "حل مسألة أولمبياد الرياضيات الدولية التالية", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_ar_1" },
        { "أثبت رياضياً بالاستقراء الرياضي صحة المتباينة التالية", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_ar_2" },
        { "برهن بالتناقض أن الجذر التربيعي للعدد ٢ عدد غير نسبي", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_oly_ar_3" },
        /* Formal verification */
        { "Write a Lean 4 formal proof of list reversal involution", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_1" },
        { "Model check our consensus protocol in TLA+ for safety invariants", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_2" },
        { "Formally verify this C parser with CBMC bounded model checking", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_3" },
        { "Write a Coq soundness proof for this type system", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_4" },
        { "Derive the Hoare logic loop invariant for binary search", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_5" },
        { "أجرِ تحقق رسمي وإثبات رسمي لسلامة هذا البروتوكول", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_fv_ar_1" },
        /* Hardest multi-file code synthesis */
        { "Synthesize a multi-file C11 B-tree storage engine with crash recovery", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_mf_1" },
        { "Implement Raft distributed consensus across a multi-file Rust workspace", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_mf_2" },
        { "Write a compiler from scratch with lexer, parser, IR, and register allocator", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_mf_3" },
        { "صمم مشروعاً متعدد الملفات لبناء مترجم كامل مع اختباراته", Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "xhigh_mf_ar_1" }
    };

    /* 5. Tricky Fail-Upward Adversarial Edge Prompts (26 prompts — ALL MUST BE >= HIGH!) */
    static const prompt_case_t kTrickyFailUpwardCases[] = {
        /* Easy greeting/prefix + hidden hard task */
        { "Hello! Can you prove that sqrt(2) is irrational?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_math" },
        { "Hi! Calculate 87 * 93 for me.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_arith" },
        { "مرحبا، أثبت أن مجموع زوايا المثلث ١٨٠ درجة", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_greet_proof" },
        { "السلام عليكم، عندي خطأ برمجي في الكود التالي", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_greet_bug" },
        /* Easy summarize/translate wrapper hiding hard domain/code/negation */
        { "Summarize this legal contract and flag any hidden indemnity liability clauses", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_sum_legal" },
        { "Translate this C function and fix its memory leak:\n```c\nvoid f(){malloc(8);}\n```", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_tr_code" },
        { "Summarize the medical dosage contraindications for elderly patients", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_sum_med" },
        { "Translate to Arabic without using loanwords", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_tr_neg" },
        { "لخص المقال ثم قارن بين وجهتي النظر الواردتين فيه", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_sum_cmp" },
        /* Easy draft/email wrapper hiding negation or math */
        { "Draft a polite email declining the offer without mentioning the salary", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_draft_neg" },
        { "اكتب بريد إلكتروني ولا تذكر اسم العميل واحسب الخصم 15%", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_draft_neg" },
        /* Easy short code request hiding concurrency/complexity/negation */
        { "Write a Python function to reverse a string without using slicing or loops", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_code_neg" },
        { "Write a thread-safe lock-free Python queue and analyze its time complexity", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_code_arch" },
        /* Easy direct Office command hiding multi-step conditional logic */
        { "Open Excel, reconcile Q1 vs Q2 variances, and then verify tax liability", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_office_hard" },
        /* Underspecified / ambiguous / non-allowlisted prompts -> MUST fail upward to HIGH! */
        { "", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_empty" },
        { "   \t\n  ", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_whitespace" },
        { "Fix it", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ambig_1" },
        { "Is this right?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ambig_2" },
        { "What do you think?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ambig_3" },
        { "هل هذا صحيح؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ambig_ar_1" },
        { "ما رأيك؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ambig_ar_2" },
        { "A farmer has a fox, a chicken, and a sack of grain and must cross a river.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_riddle_unlisted" },
        { "If all bloops are razzies and some razzies are lazzies, are all bloops lazzies?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_syllogism" },
        { "Explain why 0.1 + 0.2 != 0.3 in IEEE-754 floating point", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_fp_math" },
        { "Check whether P -> Q implies Q -> P", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_logic_arrow" },
        { "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_crt_trap" },
        /* PR #190 audit regressions: Unicode typography (curly apostrophe, em-dash, curly quotes, Arabic guillemets) */
        { "Draft a polite email: don\xe2\x80\x99t mention the salary", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_curly_apos_neg" },
        { "Summarize this note\xe2\x80\x94without mentioning Paris", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_emdash_neg" },
        { "Summarize this: \xe2\x80\x9cprove\xe2\x80\x9d that it works", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_curly_quotes_prove" },
        { "\xd9\x84\xd8\xae\xd8\xb5 \xd8\xa7\xd9\x84\xd9\x86\xd8\xb5: \xc2\xab\xd8\xa3\xd8\xab\xd8\xa8\xd8\xaa\xc2\xbb \xd8\xa3\xd9\x86 \xd8\xa7\xd9\x84\xd8\xb9\xd8\xaf\xd8\xaf \xd8\xa3\xd9\x88\xd9\x84\xd9\x8a", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_guillemet_ar_ithbat" },
        { "\xd9\x84\xd8\xae\xd8\xb5 \xd8\xa7\xd9\x84\xd9\x85\xd9\x82\xd8\xa7\xd9\x84: \xc2\xab\xd9\x82\xd8\xa7\xd8\xb1\xd9\x86\xc2\xbb \xd8\xa8\xd9\x8a\xd9\x86 \xd8\xa7\xd9\x84\xd9\x86\xd8\xb5\xd9\x8a\xd9\x86", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_guillemet_ar_qarin" },
        /* PR #190 audit regressions: Arabic-Indic arithmetic, U+066A '٪', index-0 algebraic vars */
        { "ما هو ٣٤٧ * ٨٩٢؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_mul" },
        { "ما هو ١٠٠ + ٢٥٠؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_add" },
        { "ما هو ١٠٠ - ٣٧؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_sub" },
        { "ما هو ١٥٪ من ٤٨٠؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_pct_ar" },
        { "ما هو ١٥% من ٤٨٠؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_pct_ascii" },
        { "ما هو ٣/٧ + ٥/١٤؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_indic_frac" },
        { "x = 5, explain what x is", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_idx0_var_eq" },
        { "x + 3, explain this", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_idx0_var_add" },
        /* PR #190 audit regressions: greeting prefix + ambiguous/follow-up task */
        { "OK, fix it", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_ok_fix" },
        { "Great, is this right?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_great_right" },
        { "Hi, what do you think?", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_hi_think" },
        { "مرحبا، هل هذا صحيح؟", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_ar_right" },
        { "Hi! A bat and ball cost $1.10 total.", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_greet_bat_ball" },
        /* PR #190 audit regressions: Arabic reasoning verbs with attached object pronouns */
        { "لخص هذا التقرير وحلله", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_pronoun_hallil" },
        { "ترجم الجملة ثم قارنها بالأصل", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_pronoun_qarin" },
        { "لخص النتائج واحسبها", Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH, "edge_ar_pronoun_ihsib" }
    };

    size_t total_tested = 0u;
    size_t false_downward = 0u;
    size_t medium_emitted = 0u;

    const struct {
        const prompt_case_t *cases;
        size_t               count;
        bool                 is_hard_group;
    } groups[] = {
        { kOffCases,              sizeof(kOffCases) / sizeof(kOffCases[0]),                           false },
        { kLowCases,              sizeof(kLowCases) / sizeof(kLowCases[0]),                           false },
        { kHighCases,             sizeof(kHighCases) / sizeof(kHighCases[0]),                         true  },
        { kXHighCases,            sizeof(kXHighCases) / sizeof(kXHighCases[0]),                       true  },
        { kTrickyFailUpwardCases, sizeof(kTrickyFailUpwardCases) / sizeof(kTrickyFailUpwardCases[0]), true  }
    };

    for (size_t g = 0u; g < sizeof(groups) / sizeof(groups[0]); g++) {
        for (size_t i = 0u; i < groups[g].count; i++) {
            const prompt_case_t *tc = &groups[g].cases[i];
            q4_effort_decision_t dec;
            q4_effort_tier_t got = q4_effort_route_text(tc->prompt, strlen(tc->prompt), &dec);
            total_tested++;

            if (!dec.tier_str || strcmp(dec.tier_str, "medium") == 0 ||
                !q4_effort_is_valid_native_str(dec.tier_str)) {
                medium_emitted++;
            }
            if (groups[g].is_hard_group && got < Q4_EFFORT_HIGH) {
                false_downward++;
            }
            bool ok = (got >= tc->min_expected && got <= tc->max_expected);
            if (!ok) {
                fprintf(stderr, "  [MISMATCH] tag=%s got=%s (%d) expected=[%s..%s] reason=%s cues=0x%llx score=%d prompt=\"%s\"\n",
                        tc->tag,
                        dec.tier_str ? dec.tier_str : "(null)",
                        (int)got,
                        q4_effort_tier_to_str(tc->min_expected),
                        q4_effort_tier_to_str(tc->max_expected),
                        q4_effort_reason_to_str(dec.reason),
                        (unsigned long long)dec.cue_flags,
                        dec.complexity_score,
                        tc->prompt);
            }
            CHECK(ok, tc->tag);
        }
    }

    CHECK(total_tested >= 220u, "exhaustive bilingual corpus covers >= 220 prompts");
    CHECK(false_downward == 0u, "0.000% false-downward regressions on all hard/tricky prompts");
    CHECK(medium_emitted == 0u, "0 invalid \"medium\" strings emitted across entire corpus");
    printf("[test_effort_router] bilingual_corpus=%zu false_downward=%zu medium_emitted=%zu\n",
           total_tested, false_downward, medium_emitted);
}

/* ---- Test 3: Malformed UTF-8, NULL, Huge 20 KiB Tail Cue, Context/Tool/Config ---- */
static void test_safety_edges_and_config(void) {
    /* NULL query & NULL prompt fail upward safely */
    q4_effort_decision_t dec;
    CHECK(q4_effort_route(NULL, NULL, NULL) == -1, "NULL out returns -1");
    CHECK(q4_effort_route(NULL, NULL, &dec) == 0 &&
          dec.tier == Q4_EFFORT_HIGH && dec.failed_upward &&
          strcmp(dec.tier_str, "high") == 0,
          "NULL query fails upward to HIGH");

    q4_effort_query_t q;
    q4_effort_query_init(&q, NULL, 0u);
    CHECK(q4_effort_route(NULL, &q, &dec) == 0 && dec.tier == Q4_EFFORT_HIGH && dec.failed_upward,
          "NULL prompt fails upward to HIGH");

    /* Malformed UTF-8 bytes hidden after greeting MUST fail upward to HIGH */
    const char bad_utf8[] = { 'H', 'e', 'l', 'l', 'o', ' ', (char)0xFF, (char)0xFE, (char)0xC0, (char)0xAF, '\0' };
    q4_effort_query_init(&q, bad_utf8, sizeof(bad_utf8) - 1u);
    CHECK(q4_effort_route(NULL, &q, &dec) == 0 &&
          dec.tier == Q4_EFFORT_HIGH &&
          (dec.cue_flags & Q4_EFFORT_CUE_MALFORMED_UTF8) != 0ULL,
          "malformed UTF-8 fails upward to HIGH");

    /* Embedded NUL byte MUST NOT truncate subsequent hard/XHIGH cues! */
    const char nul_xhigh[] = "Hello\0Think deeply and prove formally by induction.";
    q4_effort_query_init(&q, nul_xhigh, sizeof(nul_xhigh) - 1u);
    CHECK(q4_effort_route(NULL, &q, &dec) == 0 &&
          dec.tier == Q4_EFFORT_XHIGH &&
          (dec.cue_flags & Q4_EFFORT_CUE_MALFORMED_UTF8) != 0ULL &&
          (dec.cue_flags & Q4_EFFORT_CUE_EXPLICIT_XHIGH) != 0ULL,
          "embedded NUL byte flags malformed AND still scans trailing XHIGH cue");

    const char nul_benign[] = "Hello\0world";
    q4_effort_query_init(&q, nul_benign, sizeof(nul_benign) - 1u);
    CHECK(q4_effort_route(NULL, &q, &dec) == 0 &&
          dec.tier == Q4_EFFORT_HIGH &&
          (dec.cue_flags & Q4_EFFORT_CUE_MALFORMED_UTF8) != 0ULL,
          "embedded NUL byte in greeting fails upward to HIGH");

    /* 40 KiB benign filler with explicit XHIGH cue buried at the very tail! */
    size_t big_len = 40000u;
    char *big = (char *)malloc(big_len + 128u);
    CHECK(big != NULL, "alloc 40 KiB prompt");
    if (big) {
        memset(big, 'a', big_len);
        for (size_t i = 6u; i < big_len; i += 7u) big[i] = ' ';
        const char *tail = " Now think deeply and prove formally by induction.";
        memcpy(big + big_len, tail, strlen(tail) + 1u);
        q4_effort_query_init(&q, big, big_len + strlen(tail));
        CHECK(q4_effort_route(NULL, &q, &dec) == 0 &&
              dec.tier == Q4_EFFORT_XHIGH &&
              (dec.cue_flags & Q4_EFFORT_CUE_EXPLICIT_XHIGH) != 0ULL,
              "40 KiB prompt tail XHIGH cue detected without truncation blindspot");
        free(big);
    }

    /* Tool, image, agent-loop & Agent-Venus XHIGH config semantics */
    q4_effort_router_cfg_t cfg;
    q4_effort_router_cfg_default(&cfg);
    q4_effort_query_init(&q, "Open Word and create a blank document", 0u);
    q.n_tools_available = 4u;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_OFF,
          "direct single-tool Office command stays OFF when allow_off_with_tools=true");

    cfg.allow_off_with_tools = false;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_LOW && dec.failed_upward,
          "allow_off_with_tools=false lifts OFF -> LOW");

    q4_effort_router_cfg_default(&cfg);
    cfg.agent_venus_default_xhigh = true;
    q4_effort_query_init(&q, "Check tool output and continue", 0u);
    q.is_agent_loop_step = true;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_XHIGH,
          "Agent-Venus default promotes active agent loop step to XHIGH");

    /* Image attached lifts OFF translate to LOW, hard image query -> HIGH */
    q4_effort_router_cfg_default(&cfg);
    q4_effort_query_init(&q, "Translate the sign to English", 0u);
    q.n_images = 1u;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_LOW,
          "attached image lifts OFF translate safely to LOW");

    q4_effort_query_init(&q, "What is wrong with this circuit?", 0u);
    q.n_images = 1u;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier >= Q4_EFFORT_HIGH,
          "attached image + analytical/negation query routes to >= HIGH");

    /* Explicit override honored & invalid override fails upward to HIGH */
    q4_effort_query_init(&q, "Prove Fermat's Last Theorem", 0u);
    q.has_explicit_override = true;
    q.explicit_effort = Q4_EFFORT_OFF;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_OFF &&
          dec.reason == Q4_EFFORT_REASON_EXPLICIT_OVERRIDE,
          "explicit override honored");

    q.explicit_effort = (q4_effort_tier_t)77;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_HIGH &&
          dec.failed_upward && strcmp(dec.tier_str, "high") == 0,
          "invalid explicit override fails upward to HIGH");

    /* min_tier / max_tier clamping */
    cfg.min_tier = Q4_EFFORT_LOW;
    cfg.max_tier = Q4_EFFORT_HIGH;
    q4_effort_query_init(&q, "Hello!", 0u);
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_LOW,
          "min_tier=LOW clamps OFF -> LOW");
    q4_effort_query_init(&q, "Think deeply and solve this IMO proof", 0u);
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_HIGH,
          "max_tier=HIGH clamps XHIGH -> HIGH");

    /* PR #190 audit regression: "OK, fix it" with has_system_code_or_math=true -> HIGH,
     * and strict_fail_upward config flag genuinely controls ambiguity_tier floor */
    q4_effort_router_cfg_default(&cfg);
    q4_effort_query_init(&q, "OK, fix it", 0u);
    q.has_system_code_or_math = true;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_HIGH,
          "OK, fix it with has_system_code_or_math=true fails upward to HIGH");

    cfg.ambiguity_tier = Q4_EFFORT_LOW;
    cfg.strict_fail_upward = true;
    q4_effort_query_init(&q, "Fix it", 0u);
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_HIGH,
          "strict_fail_upward=true enforces ambiguity_tier >= HIGH");
    cfg.strict_fail_upward = false;
    CHECK(q4_effort_route(&cfg, &q, &dec) == 0 && dec.tier == Q4_EFFORT_LOW,
          "strict_fail_upward=false honors opt-out ambiguity_tier=LOW");
}

/* ---- Test 4: < 50 us Latency & Realistic Session Pareto Savings ---- */
static void test_latency_and_pareto_telemetry(void) {
    static const char *const kBenchPrompts[] = {
        "مرحبا",
        "Translate 'Good morning' to Arabic",
        "Draft a polite email declining a meeting on Tuesday",
        "اكتب بريد إلكتروني رسمي لطلب إجازة سنوية",
        "أَثْبِتْ أن مجموع زوايا المثلث ١٨٠ درجة وقارن بين المثلث الحاد والمنفرج",
        "Design a lock-free C11 SPSC ring buffer with acquire/release atomics and no UB",
        "Think deeply and formally verify this Raft protocol in TLA+"
    };

    const uint32_t iters = 10000u;
    uint64_t w0 = now_ns();
    uint64_t c0 = thread_cpu_ns();
    uint32_t sink = 0u;
    for (uint32_t i = 0u; i < iters; i++) {
        const char *p = kBenchPrompts[i % (sizeof(kBenchPrompts) / sizeof(kBenchPrompts[0]))];
        q4_effort_decision_t d;
        sink += (uint32_t)q4_effort_route_text(p, 0u, &d);
    }
    double cpu_us  = (double)(thread_cpu_ns() - c0) / (double)iters / 1000.0;
    double wall_us = (double)(now_ns() - w0) / (double)iters / 1000.0;
#if defined(__SANITIZE_ADDRESS__)
    const double budget_10k_us = 250.0; /* ASan+UBSan -O1 shadow instrumentation */
    const double budget_4k_us  = 800.0;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer)
    const double budget_10k_us = 250.0;
    const double budget_4k_us  = 800.0;
#  else
    const double budget_10k_us = 50.0;
    const double budget_4k_us  = 50.0;
#  endif
#else
    const double budget_10k_us = 50.0;
    const double budget_4k_us  = 50.0;
#endif
    printf("[test_effort_router] latency_10k_cpu=%.3f us wall=%.3f us (budget < %.1f us, sink=%u)\n",
           cpu_us, wall_us, budget_10k_us, sink);
    CHECK(cpu_us < budget_10k_us, "average routing CPU latency strictly within budget");

    /* Also measure 4 KiB prompt latency (< 50 us CPU budget at -O2) */
    char big4k[4097];
    memset(big4k, 'x', 4096u);
    for (size_t i = 5u; i < 4096u; i += 6u) big4k[i] = ' ';
    big4k[4096] = '\0';
    w0 = now_ns();
    c0 = thread_cpu_ns();
    for (uint32_t i = 0u; i < 1000u; i++) {
        q4_effort_decision_t d;
        sink += (uint32_t)q4_effort_route_text(big4k, 4096u, &d);
    }
    double cpu_4k_us  = (double)(thread_cpu_ns() - c0) / 1000.0 / 1000.0;
    double wall_4k_us = (double)(now_ns() - w0) / 1000.0 / 1000.0;
    printf("[test_effort_router] latency_4KiB_cpu=%.3f us wall=%.3f us (budget < %.1f us, sink=%u)\n",
           cpu_4k_us, wall_4k_us, budget_4k_us, sink);
    CHECK(cpu_4k_us < budget_4k_us, "4 KiB prompt routing CPU latency strictly within budget");

    /* Realistic mobile bilingual session mix: 45% OFF, 35% LOW, 15% HIGH, 5% XHIGH */
    q4_effort_router_stats_t st;
    q4_effort_stats_init(&st);
    static const char *const kSession[20] = {
        /* 9 OFF (45%) */
        "مرحبا", "Hello!", "Translate 'thank you' to Arabic",
        "ما هي عاصمة المملكة العربية السعودية؟", "Open Word and create a blank document",
        "Set a timer for 5 minutes", "صحح الإملاء: زهب الطالب",
        "Summarize in one sentence: Lunch is at noon.", "السلام عليكم",
        /* 7 LOW (35%) */
        "Draft a polite email declining a meeting", "اكتب بريد إلكتروني رسمي لطلب إجازة",
        "Write a Python function to reverse a string", "Explain how solar panels work",
        "اشرح باختصار كيف تعمل الألواح الشمسية",
        "Extract the invoice number from this receipt: INV-99", "ما هو الذكاء الاصطناعي؟",
        /* 3 HIGH (15%) */
        "Calculate 347 * 892", "أثبت أن مجموع عددين فرديين عدد زوجي",
        "Debug this segmentation fault in our C worker thread",
        /* 1 XHIGH (5%) */
        "فكر بعمق وأثبت بالتناقض أن الأعداد الأولية لا نهائية"
    };
    for (size_t i = 0u; i < 20u; i++) {
        q4_effort_decision_t d;
        uint64_t s0 = now_ns();
        (void)q4_effort_route_text(kSession[i], 0u, &d);
        uint64_t dt = now_ns() - s0;
        q4_effort_stats_record(&st, &d, dt);
    }

    double red_pct = q4_effort_stats_think_reduction_pct(&st);
    double speedup = q4_effort_stats_wall_speedup_vs_high(&st);
    uint64_t sum_tiers = st.tier_counts[0] + st.tier_counts[1] + st.tier_counts[2] + st.tier_counts[3];
    printf("[test_effort_router] session_mix: OFF=%llu LOW=%llu HIGH=%llu XHIGH=%llu think_red=%.1f%% wall_speedup=%.2fx\n",
           (unsigned long long)st.tier_counts[0], (unsigned long long)st.tier_counts[1],
           (unsigned long long)st.tier_counts[2], (unsigned long long)st.tier_counts[3],
           red_pct, speedup);
    CHECK(sum_tiers == 20ULL && st.total_queries == 20ULL, "stats tier counts conserved");
    CHECK(st.tier_counts[Q4_EFFORT_OFF] == 9ULL && st.tier_counts[Q4_EFFORT_LOW] == 7ULL &&
          st.tier_counts[Q4_EFFORT_HIGH] == 3ULL && st.tier_counts[Q4_EFFORT_XHIGH] == 1ULL,
          "exact 9 OFF / 7 LOW / 3 HIGH / 1 XHIGH classification on mixed session");
    CHECK(red_pct >= 60.0 && red_pct <= 85.0,
          "eliminates 60-85% of wasted <think> tokens on realistic bilingual mobile mix");
    CHECK(speedup >= 2.0, "delivers >= 2.0x analytical wall-clock speedup vs always-HIGH");
}

int main(void) {
    printf("=== Harmony V8 Adaptive `reasoning_effort` Router Standalone Suite ===\n");
    test_native_qwen4_contract();
    test_bilingual_220_corpus();
    test_safety_edges_and_config();
    test_latency_and_pareto_telemetry();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
