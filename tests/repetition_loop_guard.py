#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Clean-room multilingual repetition-loop detector for LLM benchmark gating.

Inspired by qwen4-phone bench/loops.py and the MobiInfer T-0079 speculative
acceptance trap (where collapsed low-bit models emit degenerate repetition
cycles that artificially inflate draft acceptance length).

Supports English, Arabic (including Tashkeel diacritics), code, and mixed UTF-8
outputs. Computes:
  - loop_count         : total degenerate repetition episodes detected
  - max_repeat_run     : longest consecutive repetition run (exact or near-dup)
  - unique_ngram_ratio : distinct word n-grams / total word n-grams (or char
                         fallback for spaceless degenerate floods)

Exits 0 when all evaluated samples pass, and non-zero (1) when any sample
exceeds repetition thresholds.

Usage:
  py -3.12 -B tests/repetition_loop_guard.py --self-test
  py -3.12 -B tests/repetition_loop_guard.py output.txt
  py -3.12 -B tests/repetition_loop_guard.py --jsonl bench_outputs.jsonl --json report.json
  cat output.txt | py -3.12 -B tests/repetition_loop_guard.py -
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Unicode-aware word/token splitter: captures Latin/Arabic/CJK/Cyrillic words,
# digits, and standalone non-whitespace symbols while stripping Arabic Tashkeel
# (combining marks) only during normalized comparison.
_RE_TOKEN = re.compile(r"[^\W_]+|[^\s\w]", re.UNICODE)
_RE_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_RE_SENT_SPLIT = re.compile(r"(?:[.!?\u061f\u061b]+|\n+)")
_ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640]")


@dataclass
class LoopGuardConfig:
    ngram_size: int = 4
    max_loop_count: int = 0
    max_repeat_run: int = 3
    min_unique_ngram_ratio: float = 0.45
    min_tokens_for_ratio: int = 24
    min_char_flood_run: int = 12
    min_phrase_words: int = 3
    max_phrase_words: int = 24
    min_phrase_repeats: int = 3
    min_line_chars: int = 16
    min_sentence_words: int = 4
    near_dup_jaccard: float = 0.72
    near_dup_min_run: int = 3


@dataclass
class SampleReport:
    sample_id: str
    passed: bool
    char_count: int
    word_count: int
    loop_count: int
    max_repeat_run: int
    unique_ngram_ratio: float
    exact_phrase_loops: int = 0
    line_loops: int = 0
    sentence_loops: int = 0
    near_dup_cycles: int = 0
    char_flood_loops: int = 0
    reasons: List[str] = field(default_factory=list)


def _normalize_word(tok: str) -> str:
    """Normalize a word token for EN/AR repetition comparison."""
    s = unicodedata.normalize("NFKC", tok).lower()
    s = _ARABIC_DIACRITICS.sub("", s)
    # Normalize common Arabic Alef / Teh Marbuta / Alef Maksura variants only
    # for repetition matching so slight diacritic jitter still catches loops.
    s = (
        s.replace("\u0622", "\u0627")
        .replace("\u0623", "\u0627")
        .replace("\u0625", "\u0627")
        .replace("\u0649", "\u064a")
    )
    return s


def _normalize_unit(text: str) -> str:
    """Normalize a line or sentence for exact repetition detection."""
    words = [_normalize_word(w) for w in _RE_WORD.findall(text)]
    return " ".join(w for w in words if w)


def _content_word_set(text: str) -> Tuple[str, ...]:
    """Return normalized non-numeric words for near-duplicate cycle matching."""
    words = []
    for w in _RE_WORD.findall(text):
        nw = _normalize_word(w)
        if not nw or nw.isdigit():
            continue
        words.append(nw)
    return tuple(words)


def _jaccard_multisets(a: Sequence[str], b: Sequence[str]) -> float:
    """Jaccard similarity over word sets (digits stripped to catch numbered loops)."""
    sa = set(a)
    sb = set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return float(inter) / float(union) if union else 0.0


def _detect_char_floods(text: str, min_run: int) -> Tuple[int, int]:
    """Detect degenerate repeated single-char/2-char floods (e.g. '1!!!!!!!!!!!')."""
    if len(text) < min_run:
        return 0, 1
    loops = 0
    max_run = 1

    # 1-char consecutive runs (ignoring whitespace/markdown divider chars like '-'/'='/'#')
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        j = i + 1
        while j < n and text[j] == ch:
            j += 1
        run = j - i
        if not ch.isspace() and ch not in ("-", "=", "#", "_", "*"):
            if run >= min_run:
                loops += 1
                if run > max_run:
                    max_run = run
        i = j

    # 2-char alternating floods (e.g. "ab" * 10 or "!?" * 10)
    i = 0
    while i + 2 * min_run <= n:
        pair = text[i : i + 2]
        if not pair.strip() or pair[0] == pair[1] or set(pair) <= {"-", "=", "#", "_", "*", " "}:
            i += 1
            continue
        reps = 1
        pos = i + 2
        while pos + 2 <= n and text[pos : pos + 2] == pair:
            reps += 1
            pos += 2
        if reps >= min_run:
            loops += 1
            if reps > max_run:
                max_run = reps
            i = pos
        else:
            i += 1

    return loops, max_run


def _detect_word_phrase_cycles(
    words: Sequence[str],
    min_period: int,
    max_period: int,
    min_repeats: int,
) -> Tuple[int, int]:
    """Detect consecutive exact repeating word cycles of period p in [min_period..max_period],
    plus single-word stutters of >= max(4, min_repeats + 1)."""
    n = len(words)
    if n < min_repeats:
        return 0, 1

    loops = 0
    max_run = 1

    # 1. Single-word consecutive stutter (e.g. "the the the the the" or Arabic word loop)
    stutter_thresh = max(4, min_repeats + 1)
    i = 0
    while i < n:
        j = i + 1
        while j < n and words[j] == words[i]:
            j += 1
        run = j - i
        if run >= stutter_thresh:
            loops += 1
            if run > max_run:
                max_run = run
        i = j

    # 2. Multi-word phrase cycles (period p in [min_period..max_period])
    covered = [False] * n
    hi_p = min(max_period, n // min_repeats)
    for p in range(min_period, hi_p + 1):
        i = 0
        while i + p * min_repeats <= n:
            if covered[i]:
                i += 1
                continue
            pat = words[i : i + p]
            # Skip degenerate all-identical tokens (already counted by stutter check)
            if len(set(pat)) == 1:
                i += 1
                continue
            reps = 1
            pos = i + p
            while pos + p <= n and words[pos : pos + p] == pat:
                reps += 1
                pos += p
            if reps >= min_repeats:
                loops += 1
                if reps > max_run:
                    max_run = reps
                for k in range(i, pos):
                    covered[k] = True
                i = pos
            else:
                i += 1

    return loops, max_run


def _detect_line_loops(text: str, min_line_chars: int, min_run: int) -> Tuple[int, int]:
    """Detect consecutive identical non-trivial lines (ignoring short code braces)."""
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(raw_lines) < min_run:
        return 0, 1

    loops = 0
    max_run = 1
    i = 0
    n = len(raw_lines)
    while i < n:
        norm_i = _normalize_unit(raw_lines[i])
        if len(norm_i) < min_line_chars:
            i += 1
            continue
        j = i + 1
        while j < n and _normalize_unit(raw_lines[j]) == norm_i:
            j += 1
        run = j - i
        if run >= min_run:
            loops += 1
            if run > max_run:
                max_run = run
        i = j
    return loops, max_run


def _detect_sentence_and_near_dup_cycles(
    text: str,
    min_sent_words: int,
    min_run: int,
    near_dup_jaccard: float,
    near_dup_min_run: int,
) -> Tuple[int, int, int]:
    """Detect exact repeated sentences and near-duplicate consecutive or period-2 cycles."""
    segs = [s.strip() for s in _RE_SENT_SPLIT.split(text) if s.strip()]
    units: List[Tuple[str, Tuple[str, ...]]] = []
    for s in segs:
        cw = _content_word_set(s)
        if len(cw) >= min_sent_words:
            units.append((_normalize_unit(s), cw))

    n = len(units)
    if n < min(min_run, near_dup_min_run):
        return 0, 0, 1

    exact_loops = 0
    near_loops = 0
    max_run = 1

    # 1. Consecutive exact sentence repeats
    i = 0
    while i < n:
        j = i + 1
        while j < n and units[j][0] == units[i][0]:
            j += 1
        run = j - i
        if run >= min_run:
            exact_loops += 1
            if run > max_run:
                max_run = run
        i = j

    # 2. Consecutive near-duplicate cycle (e.g., numbered or slight-edit loop)
    i = 0
    while i < n:
        run = 1
        anchor_cw = units[i][1]
        has_near_diff = False
        j = i + 1
        while j < n:
            if units[j][0] == units[i][0]:
                run += 1
                j += 1
            elif _jaccard_multisets(anchor_cw, units[j][1]) >= near_dup_jaccard:
                run += 1
                has_near_diff = True
                j += 1
            else:
                break
        if has_near_diff and run >= near_dup_min_run:
            near_loops += 1
            if run > max_run:
                max_run = run
            i = j
        else:
            i += 1

    # 3. Period-2 alternating near-duplicate cycle (A1, B1, A2, B2, A3, B3...)
    i = 0
    while i + 2 * near_dup_min_run <= n:
        a0 = units[i][1]
        b0 = units[i + 1][1]
        if _jaccard_multisets(a0, b0) >= near_dup_jaccard:
            i += 1
            continue
        reps = 1
        pos = i + 2
        while pos + 2 <= n:
            sim_a = _jaccard_multisets(a0, units[pos][1])
            sim_b = _jaccard_multisets(b0, units[pos + 1][1])
            if sim_a >= near_dup_jaccard and sim_b >= near_dup_jaccard:
                reps += 1
                pos += 2
            else:
                break
        if reps >= near_dup_min_run:
            near_loops += 1
            if reps > max_run:
                max_run = reps
            i = pos
        else:
            i += 1

    return exact_loops, near_loops, max_run


def _compute_unique_ngram_ratio(words: Sequence[str], text: str, n: int) -> float:
    """Compute distinct n-gram / total n-gram ratio (with char-ngram fallback)."""
    if len(words) >= n:
        ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
        return float(len(set(ngrams))) / float(len(ngrams))
    stripped = "".join(ch for ch in text if not ch.isspace())
    if len(stripped) >= n:
        cngrams = [stripped[i : i + n] for i in range(len(stripped) - n + 1)]
        return float(len(set(cngrams))) / float(len(cngrams))
    return 1.0


def analyze_text(
    text: str,
    sample_id: str = "stdin",
    cfg: Optional[LoopGuardConfig] = None,
) -> SampleReport:
    """Analyze a single UTF-8 output string for degenerate repetition cycles."""
    c = cfg or LoopGuardConfig()
    norm_words = [_normalize_word(w) for w in _RE_WORD.findall(text)]
    norm_words = [w for w in norm_words if w]

    char_loops, char_run = _detect_char_floods(text, c.min_char_flood_run)
    phrase_loops, phrase_run = _detect_word_phrase_cycles(
        norm_words,
        min_period=c.min_phrase_words,
        max_period=c.max_phrase_words,
        min_repeats=c.min_phrase_repeats,
    )
    line_loops, line_run = _detect_line_loops(
        text,
        min_line_chars=c.min_line_chars,
        min_run=c.max_repeat_run,
    )
    sent_loops, near_loops, sent_run = _detect_sentence_and_near_dup_cycles(
        text,
        min_sent_words=c.min_sentence_words,
        min_run=c.max_repeat_run,
        near_dup_jaccard=c.near_dup_jaccard,
        near_dup_min_run=c.near_dup_min_run,
    )

    unique_ratio = _compute_unique_ngram_ratio(norm_words, text, c.ngram_size)
    loop_count = char_loops + phrase_loops + line_loops + sent_loops + near_loops
    max_repeat_run = max(1, char_run, phrase_run, line_run, sent_run)

    reasons: List[str] = []
    if loop_count > c.max_loop_count:
        reasons.append(
            f"loop_count={loop_count} > max_loop_count={c.max_loop_count} "
            f"(phrase={phrase_loops}, line={line_loops}, sent={sent_loops}, "
            f"near_dup={near_loops}, char_flood={char_loops})"
        )
    if max_repeat_run > c.max_repeat_run and loop_count > 0:
        reasons.append(f"max_repeat_run={max_repeat_run} > {c.max_repeat_run}")
    if len(norm_words) >= c.min_tokens_for_ratio and unique_ratio < c.min_unique_ngram_ratio:
        reasons.append(
            f"unique_{c.ngram_size}gram_ratio={unique_ratio:.4f} < {c.min_unique_ngram_ratio:.4f}"
        )
    elif len(norm_words) < c.min_tokens_for_ratio and len(text.strip()) >= c.min_char_flood_run:
        if unique_ratio < (c.min_unique_ngram_ratio * 0.5):
            reasons.append(
                f"spaceless_unique_{c.ngram_size}gram_ratio={unique_ratio:.4f} < {c.min_unique_ngram_ratio * 0.5:.4f}"
            )

    return SampleReport(
        sample_id=sample_id,
        passed=(len(reasons) == 0),
        char_count=len(text),
        word_count=len(norm_words),
        loop_count=loop_count,
        max_repeat_run=max_repeat_run,
        unique_ngram_ratio=round(unique_ratio, 6),
        exact_phrase_loops=phrase_loops,
        line_loops=line_loops,
        sentence_loops=sent_loops,
        near_dup_cycles=near_loops,
        char_flood_loops=char_loops,
        reasons=reasons,
    )


def _extract_jsonl_samples(path: Path) -> List[Tuple[str, str]]:
    samples: List[Tuple[str, str]] = []
    raw = path.read_text(encoding="utf-8")
    for idx, line in enumerate(raw.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        sid = str(obj.get("id") or obj.get("name") or f"{path.name}:{idx}")
        txt = obj.get("output")
        if txt is None:
            txt = obj.get("response")
        if txt is None:
            txt = obj.get("text")
        if txt is None:
            txt = obj.get("completion")
        if not isinstance(txt, str):
            raise ValueError(f"{path}:{idx}: JSONL record missing string output/response/text field")
        samples.append((sid, txt))
    return samples


def run_self_test() -> int:
    passed = 0

    def expect(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"REPETITION_LOOP_GUARD SELF-TEST FAILED: {msg}")
        passed += 1

    # 1. Clean English technical prose -> PASS
    clean_en = (
        "Hexagon v81 combines dual 128-byte HVX vector pipes with an HMX matrix engine "
        "backed by 8 MiB of on-die VTCM SRAM. During Qwen4-35B-A3B decode, DeltaNet "
        "recurrent state updates remain resident in FP32 while routed MoE experts stream "
        "asynchronously over O_DIRECT from UFS 4.1 flash without page-cache pollution. "
        "Speculative verification with DFlash2 checks up to eight draft tokens per trunk "
        "pass, amortizing dense projection bandwidth across the full candidate batch."
    )
    r_en = analyze_text(clean_en, "clean_en")
    expect(
        r_en.passed and r_en.loop_count == 0 and r_en.unique_ngram_ratio > 0.95,
        f"clean EN prose failed: {r_en}",
    )

    # 2. Clean Arabic prose (MSA + Gulf + Tashkeel diacritics) -> PASS
    clean_ar = (
        "\u064a\u0639\u0645\u0644\u064f \u0646\u0645\u0648\u0630\u062c\u064f \u0647\u0627\u0631\u0645\u0648\u0646\u064a \u0628\u0634\u0643\u0644\u064d \u0643\u0627\u0645\u0644\u064d \u0639\u0644\u0649 \u0627\u0644\u0647\u0627\u062a\u0641\u0650 \u062f\u0648\u0646\u064e \u0627\u0644\u062d\u0627\u062c\u0629\u0650 \u0625\u0644\u0649 \u0627\u0644\u0627\u062a\u0635\u0627\u0644\u0650 \u0628\u0627\u0644\u0633\u062d\u0627\u0628\u0629\u0650. "
        "\u064a\u062f\u0639\u0645 \u0627\u0644\u0646\u0638\u0627\u0645 \u0627\u0644\u0645\u062d\u0627\u062f\u062b\u0629 \u0627\u0644\u0635\u0648\u062a\u064a\u0629 \u0627\u0644\u0641\u0648\u0631\u064a\u0629 \u0628\u0627\u0644\u0644\u063a\u0629 \u0627\u0644\u0639\u0631\u0628\u064a\u0629 \u0627\u0644\u0641\u0635\u062d\u0649 \u0648\u0627\u0644\u0644\u0647\u062c\u0629 \u0627\u0644\u062e\u0644\u064a\u062c\u064a\u0629 \u0648\u0627\u0644\u0625\u0646\u062c\u0644\u064a\u0632\u064a\u0629. "
        "\u064a\u0627 \u0647\u0644\u0627 \u0648\u0627\u0644\u0644\u0647\u060c \u0643\u0644 \u0634\u064a\u0621 \u0634\u063a\u0627\u0644 \u0628\u0633\u0631\u0639\u0629 \u0645\u0645\u062a\u0627\u0632\u0629 \u0648\u062e\u0635\u0648\u0635\u064a\u0629 \u062a\u0627\u0645\u0629 \u0639\u0644\u0649 \u0627\u0644\u062c\u0647\u0627\u0632."
    )
    r_ar = analyze_text(clean_ar, "clean_ar")
    expect(
        r_ar.passed and r_ar.loop_count == 0 and r_ar.unique_ngram_ratio > 0.90,
        f"clean AR prose failed: {r_ar}",
    )

    # 3. Clean C11 code (with normal braces/returns/variable names) -> PASS
    clean_code = """
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint32_t *buf;
    size_t mask;
    _Atomic size_t head;
    _Atomic size_t tail;
} spsc_ring_t;

bool spsc_push(spsc_ring_t *r, uint32_t v) {
    size_t t = atomic_load_explicit(&r->tail, memory_order_relaxed);
    size_t h = atomic_load_explicit(&r->head, memory_order_acquire);
    if ((t - h) > r->mask) {
        return false;
    }
    r->buf[t & r->mask] = v;
    atomic_store_explicit(&r->tail, t + 1u, memory_order_release);
    return true;
}

bool spsc_pop(spsc_ring_t *r, uint32_t *out) {
    size_t h = atomic_load_explicit(&r->head, memory_order_relaxed);
    size_t t = atomic_load_explicit(&r->tail, memory_order_acquire);
    if (h == t) {
        return false;
    }
    *out = r->buf[h & r->mask];
    atomic_store_explicit(&r->head, h + 1u, memory_order_release);
    return true;
}
"""
    r_code = analyze_text(clean_code, "clean_c11")
    expect(r_code.passed and r_code.loop_count == 0, f"clean C11 code falsely flagged: {r_code}")

    # 4. Short clean factual answer -> PASS
    r_short = analyze_text("1591", "short_answer")
    expect(r_short.passed and r_short.loop_count == 0, f"short answer falsely flagged: {r_short}")

    # 5. Exact English phrase repetition loop -> FAIL
    en_loop = "We should verify the numerical parity across every layer carefully. " * 7
    r_en_loop = analyze_text(en_loop, "en_phrase_loop")
    expect(
        (not r_en_loop.passed)
        and r_en_loop.loop_count >= 1
        and r_en_loop.max_repeat_run >= 7
        and r_en_loop.unique_ngram_ratio < 0.30,
        f"EN phrase loop missed: {r_en_loop}",
    )

    # 6. Exact Arabic phrase repetition loop (with slight Tashkeel variation) -> FAIL
    ar_loop = (
        "\u0647\u0630\u0627 \u0627\u0644\u0646\u0645\u0648\u0630\u062c \u064a\u0639\u0645\u0644 \u0639\u0644\u0649 \u0627\u0644\u0647\u0627\u062a\u0641 \u0628\u062f\u0648\u0646 \u0625\u0646\u062a\u0631\u0646\u062a. "
        "\u0647\u0630\u0627 \u0627\u0644\u0646\u0645\u0648\u0630\u062c\u064f \u064a\u0639\u0645\u0644\u064f \u0639\u0644\u0649 \u0627\u0644\u0647\u0627\u062a\u0641\u0650 \u0628\u062f\u0648\u0646 \u0627\u0646\u062a\u0631\u0646\u062a. "
    ) * 4
    r_ar_loop = analyze_text(ar_loop, "ar_phrase_loop")
    expect(
        (not r_ar_loop.passed) and r_ar_loop.loop_count >= 1 and r_ar_loop.max_repeat_run >= 8,
        f"AR phrase loop missed: {r_ar_loop}",
    )

    # 7. Arabic single-word stutter loop -> FAIL
    ar_stutter = "\u0645\u0631\u062d\u0628\u0627 " * 8
    r_ar_st = analyze_text(ar_stutter, "ar_stutter")
    expect(
        (not r_ar_st.passed) and r_ar_st.loop_count >= 1 and r_ar_st.max_repeat_run >= 8,
        f"AR single-word stutter missed: {r_ar_st}",
    )

    # 8. Degenerate token_id=0 char flood ("1!!!!!!!!!!!!!!!!!") -> FAIL
    r_flood = analyze_text("1" + "!" * 40, "token0_flood")
    expect(
        (not r_flood.passed) and r_flood.char_flood_loops >= 1 and r_flood.max_repeat_run >= 40,
        f"token0 flood missed: {r_flood}",
    )

    # 9. Line-level repetition loop -> FAIL
    line_loop = "\n".join(["The answer depends on the previous step of reasoning."] * 5)
    r_line = analyze_text(line_loop, "line_loop")
    expect(
        (not r_line.passed) and r_line.line_loops >= 1 and r_line.max_repeat_run >= 5,
        f"line loop missed: {r_line}",
    )

    # 10. Near-duplicate numbered cycle (MobiInfer T-0079 trap) -> FAIL
    near_dup = " ".join(
        f"Step {k}: therefore we confirm the invariant holds for the active layer buffer right now."
        for k in range(1, 8)
    )
    r_nd = analyze_text(near_dup, "near_dup_numbered")
    expect(
        (not r_nd.passed) and r_nd.near_dup_cycles >= 1 and r_nd.max_repeat_run >= 7,
        f"near-duplicate numbered cycle missed: {r_nd}",
    )

    # 11. Alternating period-2 near-duplicate cycle -> FAIL
    alt_cycle = " ".join(
        f"First pass {k} checks the matrix alignment and scale factor carefully. "
        f"Second pass {k} verifies the vector reduction and output norm cleanly."
        for k in range(1, 6)
    )
    r_alt = analyze_text(alt_cycle, "near_dup_period2")
    expect(
        (not r_alt.passed) and r_alt.near_dup_cycles >= 1 and r_alt.max_repeat_run >= 5,
        f"period-2 alternating near-dup cycle missed: {r_alt}",
    )

    # 12. JSONL batch CLI exit code behavior (0 clean, 1 degenerate)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        clean_jl = tp / "clean.jsonl"
        bad_jl = tp / "bad.jsonl"
        clean_jl.write_text(
            json.dumps({"id": "en1", "output": clean_en}) + "\n"
            + json.dumps({"id": "ar1", "output": clean_ar}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        bad_jl.write_text(
            json.dumps({"id": "en1", "output": clean_en}) + "\n"
            + json.dumps({"id": "bad1", "output": en_loop}) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        expect(main(["--jsonl", str(clean_jl), "--quiet"]) == 0, "JSONL clean batch should exit 0")
        expect(main(["--jsonl", str(bad_jl), "--quiet"]) == 1, "JSONL degenerate batch should exit 1")

    # 13. Self-hygiene check (LF only, SPDX Apache-2.0)
    self_raw = Path(__file__).resolve().read_bytes()
    expect(b"\r\n" not in self_raw, "CRLF detected in repetition_loop_guard.py")
    expect(b"SPDX-License-Identifier: Apache-2.0" in self_raw[:512], "SPDX missing")

    print(f"REPETITION_LOOP_GUARD SELF-TEST PASS: {passed}/{passed} checks passed.")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Multilingual EN/AR repetition-loop guard for LLM eval outputs.")
    ap.add_argument("inputs", nargs="*", help="Text file paths (or '-' for stdin)")
    ap.add_argument("--jsonl", action="append", default=[], help="JSONL file(s) with output/response/text field")
    ap.add_argument("--ngram-size", type=int, default=4, help="Word n-gram size (default 4)")
    ap.add_argument("--max-loop-count", type=int, default=0, help="Max allowed loop_count (default 0)")
    ap.add_argument("--max-repeat-run", type=int, default=3, help="Max consecutive repeat run (default 3)")
    ap.add_argument("--min-unique-ngram-ratio", type=float, default=0.45, help="Min unique n-gram ratio (default 0.45)")
    ap.add_argument("--near-dup-jaccard", type=float, default=0.72, help="Near-duplicate Jaccard threshold (default 0.72)")
    ap.add_argument("--json", dest="json_out", help="Optional path to write JSON report")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-sample stdout lines")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    cfg = LoopGuardConfig(
        ngram_size=args.ngram_size,
        max_loop_count=args.max_loop_count,
        max_repeat_run=args.max_repeat_run,
        min_unique_ngram_ratio=args.min_unique_ngram_ratio,
        near_dup_jaccard=args.near_dup_jaccard,
    )

    samples: List[Tuple[str, str]] = []
    for jp in args.jsonl:
        samples.extend(_extract_jsonl_samples(Path(jp)))
    for inp in args.inputs:
        if inp == "-":
            samples.append(("stdin", sys.stdin.read()))
        else:
            p = Path(inp)
            samples.append((str(p), p.read_text(encoding="utf-8", errors="replace")))

    if not samples:
        ap.error("Provide at least one input file, '-', --jsonl, or --self-test.")

    reports = [analyze_text(txt, sid, cfg) for sid, txt in samples]
    all_passed = all(r.passed for r in reports)

    if not args.quiet:
        for r in reports:
            st = "PASS" if r.passed else "FAIL"
            print(
                f"[{st}] {r.sample_id}: words={r.word_count} loop_count={r.loop_count} "
                f"max_repeat_run={r.max_repeat_run} unique_{cfg.ngram_size}gram_ratio={r.unique_ngram_ratio:.4f}"
                + (f" reasons={r.reasons}" if r.reasons else "")
            )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "passed": all_passed,
            "samples_total": len(reports),
            "samples_failed": sum(1 for r in reports if not r.passed),
            "config": asdict(cfg),
            "reports": [asdict(r) for r in reports],
        }
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
