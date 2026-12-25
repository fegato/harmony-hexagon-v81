#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""distill_concise_reasoning_v8.py — Harmony V8 Offline `Muse-Glimmer-1.5-30B`
Bilingual (AR + EN + Code + Math) Concise-Reasoning LoRA Distillation Pipeline.

Architecture & Rule-0 / Rule-1 / Rule-2 Engineering Contract (REPLACEMENT_04 §3 Shift #1):
  - Teacher: `meta-models/Muse-Glimmer-1.5-30B` (Apache-2.0, AA Index 34 vs 25,
    3.10x shorter reasoning traces: 66.2K vs 205.1K AA tokens; 29.6B dense ->
    STRICTLY offline distillation teacher, NEVER a mobile phone runtime!).
    Optional companion agentic teacher: `inclusionAI/Agent-Venus-35BA3B`
    (Apache-2.0, -32% to -81.4% agentic token reduction).
  - Student: `Qwen/Qwen4-35B-A3B` (Apache-2.0, 40L: 30 GDN + 10 QSA + 4-HC +
    256E top-8 + Layer-1 PLE + ViT).
  - Native Qwen4 `reasoning_effort` Contract: ONLY accepts {"off", "low",
    "high", "xhigh"} — strictly REJECTS invalid "medium" (V7_AUDIT_02 §6).
  - Pipeline Stages (WS1 / Colab A100/H100 Ready):
      Stage 0 (Rule-1 Real-Data Ceiling Gate):
        Probe teacher vs stock Qwen4 baseline on a bilingual mini-batch; verify
        length compression ceiling >= 1.8x AND Arabic script purity / correctness
        before launching full trace generation (explicitly acknowledging that
        Muse-Glimmer-1.5-30B Arabic scores are NOT VERIFIED until Stage-0 live run!).
      Stage 1 (Bilingual Teacher Trace Generation):
        Generate best-of-N teacher traces across >=50% Arabic (MSA, Saudi/Gulf,
        Arabic STEM/Math/Code/Nuance) and <=50% EN (Math, Code, Reasoning,
        Agentic) from permissive-license corpora with zero-overlap anti-leakage
        against held-out OALL v2 / MMLU / GSM8K / MATH eval suites.
      Stage 2 (Strict 3-Way Verification & Pareto Filtering):
        1. Ground-truth answer correctness (Math numeric/symbolic + Arabic-Indic
           numerals, MCQ A-D / أ-د, Code AST/pass verifier, 0 unclosed/<think> loops).
        2. Arabic script-purity audit (0 CJK/Cyrillic/Hangul/Kana/Devanagari tokens;
           rejects spurious Latin prose leakage inside pure-Arabic answers while
           exempting technical identifiers/LaTeX/code blocks in bilingual code/math).
        3. Length-efficiency Pareto score selecting concise verified-correct traces
           while rejecting truncated lucky guesses (< min_think_for_tier).
      Stage 3 (Surgical Pre-Quant LoRA r=32 Training + Exact FP32->BF16 Merge):
        Trains surgical LoRA (r=32, alpha=64, use_dora=False, bias="none") on
        QSA/GDN linear projections ONLY — NEVER touching `hc_*`, `indexer.*`,
        `ffn_gate_inp`, or Layer-1 `ngram_embedding` PLE (V7_AUDIT_02 / mlx-lm#2163) —
        then merges directly into BF16 `Qwen4-35B-A3B` BEFORE `FITQ 2.0.0`
        quantization at +0 B runtime RAM, +0 B flash, +0.0 ms/tok overhead!
      Stage 4 (Automated Bilingual Non-Regression & Efficiency Release Gate):
        Enforces <= 0.5 pp accuracy drop on EVERY benchmark of:
          OALL v2 (`Arabic-MMLU`, `AraTrust`, `AlGhafa`) + `MMLU` + `GSM8K` + `MATH`
        AND >= 1.8x output token reduction AND 0 CJK/Cyrillic leakage AND 0 new
        `<think>` repeat-n-gram loops!

Offline self-test (zero network, zero GPU):
  python3 hw_quant/v8/distill_concise_reasoning_v8.py --self-test
  python3 hw_quant/v8/distill_concise_reasoning_v8.py --dry-run-plan
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

SCHEMA_VERSION = "harmony_v8_concise_distill_v1"

# =============================================================================
# 1. Canonical Models, Native Qwen4 Effort Contract & Protected Modules
# =============================================================================

TEACHER_MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
COMPANION_TEACHER_MODEL_ID = "inclusionAI/Agent-Venus-35BA3B"
STUDENT_MODEL_ID = "Qwen/Qwen4-35B-A3B"

VALID_QWEN4_EFFORTS: Tuple[str, ...] = ("off", "low", "high", "xhigh")
VALID_QWEN4_EFFORT_SET: Set[str] = set(VALID_QWEN4_EFFORTS)

ALLOWED_LICENSES: Set[str] = {
    "apache-2.0",
    "mit",
    "cc-by-4.0",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "odc-by",
    "cc0-1.0",
}

# Canonical Qwen4-35B-A3B layer layout (40 layers: 10 QSA full-attention, 30 GDN linear-attention)
QWEN4_NUM_LAYERS = 40
QWEN4_QSA_LAYERS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
QWEN4_GDN_LAYERS: Tuple[int, ...] = tuple(i for i in range(QWEN4_NUM_LAYERS) if i not in QWEN4_QSA_LAYERS)

# Surgical pre-quant LoRA targets (QSA attention + GDN QKV/O projections).
# Strictly FORBIDS hyper-connections (hc_*), QSA indexer (indexer.*), MoE routers
# (ffn_gate_inp / mlp.gate), and Layer-1 PLE (ngram_embedding) per V7_AUDIT_02 / mlx-lm#2163.
SURGICAL_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.out_proj",
)

FORBIDDEN_LORA_SUBSTRINGS: Tuple[str, ...] = (
    "hc_",
    "hyper_conn",
    "indexer.",
    "ffn_gate_inp",
    "mlp.gate",
    "router",
    "ngram_embedding",
    "ple_",
    "ple.",
    ".ple.",
    "ssm_a",
    "dt_bias",
    "A_log",
    "visual.",
    "embed_tokens",
    "lm_head",
)

REQUIRED_GATE_BENCHMARKS: Tuple[str, ...] = (
    "Arabic-MMLU",
    "AraTrust",
    "AlGhafa",
    "MMLU",
    "GSM8K",
    "MATH",
)

DEFAULT_MAX_ACC_DROP_PP = 0.5
DEFAULT_MIN_TOKEN_REDUCTION = 1.8

# Minimum non-trivial <think> token count by tier to block lucky zero-thought MCQ guesses
MIN_THINK_TOKENS_BY_TIER: Dict[str, int] = {
    "off": 0,
    "low": 8,
    "high": 24,
    "xhigh": 48,
}


def validate_native_effort(effort: str) -> str:
    """Validate strictly native Qwen4 reasoning_effort ('off'|'low'|'high'|'xhigh').

    Explicitly rejects 'medium' and any non-native string fail-closed.
    """
    if not isinstance(effort, str):
        raise ValueError(f"reasoning_effort must be str, got {type(effort).__name__}")
    e = effort.strip().lower()
    if e == "medium":
        raise ValueError(
            "Invalid Qwen4 native reasoning_effort='medium' (V7_AUDIT_02: Qwen4 accepts ONLY "
            "'off', 'low', 'high', 'xhigh')"
        )
    if e not in VALID_QWEN4_EFFORT_SET:
        raise ValueError(
            f"Unsupported Qwen4 native reasoning_effort={effort!r}; expected one of {VALID_QWEN4_EFFORTS}"
        )
    return e


def approx_token_count(text: str) -> int:
    """Fast deterministic token-count estimator (used when HF tokenizer is offline)."""
    if not text:
        return 0
    # Count words/numbers/punctuation spans; Arabic words average ~1.45 BPE tokens on Qwen4 248K vocab.
    ar_chars = sum(1 for ch in text if "\u0600" <= ch <= "\u06FF")
    parts = re.findall(r"[A-Za-z0-9_]+|[\u0600-\u06FF]+|[^\sA-Za-z0-9_\u0600-\u06FF]", text)
    if not parts:
        return 0
    ar_ratio = ar_chars / max(len(text), 1)
    mult = 1.0 + 0.35 * ar_ratio
    return max(1, int(round(len(parts) * mult)))


def extract_think_and_answer(response: str) -> Tuple[Optional[str], str, bool]:
    """Split `<think>...</think>` trace from visible answer; flag unclosed `<think>`."""
    if not response:
        return None, "", False
    start = response.find("<think>")
    if start == -1:
        return None, response.strip(), False
    end = response.find("</think>", start + len("<think>"))
    if end == -1:
        # Unclosed <think> runaway
        return response[start + len("<think>"):].strip(), "", True
    think = response[start + len("<think>"):end].strip()
    ans = response[end + len("</think>"):].strip()
    return think, ans, False


# =============================================================================
# 2. Arabic Script-Purity Auditor (`0` CJK / Cyrillic / Stray Latin Leakage)
# =============================================================================

_ARABIC_INDIC_TRANS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬٪", "01234567890123456789.,%")

_CODE_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_LATEX_BLOCK_RE = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_URL_RE = re.compile(r"https?://\S+")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")

# Common legitimate technical/unit/math acronyms allowed inside bilingual Arabic prose
_ALLOWED_AR_TECH_TOKENS: Set[str] = {
    "api", "cpu", "gpu", "npu", "ram", "rom", "ufs", "llm", "vlm", "moe",
    "json", "xml", "csv", "pdf", "sql", "html", "css", "http", "https",
    "utf", "dna", "rna", "gdp", "ecg", "mri", "ai", "ml", "iot", "fps",
    "ghz", "mhz", "gb", "mb", "kb", "ms", "us", "ns", "km", "cm", "mm",
    "kg", "mg", "ph", "sin", "cos", "tan", "log", "gcd", "lcm", "mod",
    "qwen", "fitq", "lora", "hvx", "hmx", "oall", "mmlu", "gsm",
    "python", "rust", "java", "bash", "linux", "android", "git",
}


def _is_cjk_or_forbidden_foreign_cp(cp: int) -> bool:
    """Return True for CJK, Kana, Hangul, Cyrillic, Devanagari, Thai, Hebrew leakage."""
    return (
        (0x4E00 <= cp <= 0x9FFF)     # CJK Unified Ideographs
        or (0x3400 <= cp <= 0x4DBF)  # CJK Extension A
        or (0x20000 <= cp <= 0x2A6DF)  # CJK Extension B
        or (0x3040 <= cp <= 0x30FF)  # Hiragana & Katakana
        or (0xAC00 <= cp <= 0xD7AF)  # Hangul
        or (0x0400 <= cp <= 0x04FF)  # Cyrillic
        or (0x0900 <= cp <= 0x097F)  # Devanagari
        or (0x0E00 <= cp <= 0x0E7F)  # Thai
    )


def audit_arabic_script_purity(
    text: str,
    *,
    is_arabic_target: bool = True,
    allow_code_or_math_latin: bool = False,
    max_stray_latin_words: int = 0,
) -> Dict[str, Any]:
    """Audit text for CJK/Cyrillic leakage and stray Latin words inside Arabic responses.

    Enforces:
      - 0 CJK/Kana/Hangul/Cyrillic/Devanagari characters (HARD REJECT on any target!).
      - When `is_arabic_target=True`:
          * Requires Arabic letters to be present (`arabic_chars > 0`).
          * Strips fenced code, inline code, URLs, and LaTeX when `allow_code_or_math_latin=True`.
          * Counts stray Latin prose words (excluding allowlisted technical acronyms when
            `allow_code_or_math_latin=True`) and enforces `stray_latin_words <= max_stray_latin_words`.
    """
    cjk_or_foreign: List[str] = []
    arabic_chars = 0
    for ch in text:
        cp = ord(ch)
        if _is_cjk_or_forbidden_foreign_cp(cp):
            cjk_or_foreign.append(ch)
        elif (
            (0x0600 <= cp <= 0x06FF)
            or (0x0750 <= cp <= 0x077F)
            or (0x08A0 <= cp <= 0x08FF)
            or (0xFB50 <= cp <= 0xFDFF)
            or (0xFE70 <= cp <= 0xFEFF)
        ):
            arabic_chars += 1

    # Inspect prose outside code/LaTeX/URLs for unintended Latin leakage
    scrubbed = text
    if allow_code_or_math_latin:
        scrubbed = _CODE_FENCE_RE.sub(" ", scrubbed)
        scrubbed = _INLINE_CODE_RE.sub(" ", scrubbed)
        scrubbed = _LATEX_BLOCK_RE.sub(" ", scrubbed)
        scrubbed = _LATEX_CMD_RE.sub(" ", scrubbed)
        scrubbed = _URL_RE.sub(" ", scrubbed)

    # Always ignore Qwen4 <think>/<answer> structural tags
    scrubbed = re.sub(r"</?(?:think|tool_call|function|parameter)[^>]*>", " ", scrubbed)

    stray_latin: List[str] = []
    if is_arabic_target:
        for w in _LATIN_WORD_RE.findall(scrubbed):
            if allow_code_or_math_latin and w.lower() in _ALLOWED_AR_TECH_TOKENS:
                continue
            stray_latin.append(w)

    passed = True
    reasons: List[str] = []
    if cjk_or_foreign:
        passed = False
        reasons.append(f"foreign_script_leakage({len(cjk_or_foreign)} chars)")
    if is_arabic_target:
        if arabic_chars == 0:
            passed = False
            reasons.append("missing_arabic_script")
        if len(stray_latin) > max_stray_latin_words:
            passed = False
            reasons.append(f"stray_latin_leakage({len(stray_latin)} words: {stray_latin[:5]})")

    return {
        "passed": passed,
        "arabic_chars": arabic_chars,
        "foreign_script_chars": len(cjk_or_foreign),
        "stray_latin_words": len(stray_latin),
        "stray_latin_samples": stray_latin[:8],
        "reasons": reasons,
    }


# =============================================================================
# 3. `<think>` Repeat-N-Gram-Loop Detector & Ground-Truth Answer Verifiers
# =============================================================================

def detect_think_repeat_loop(
    response: str,
    *,
    ngram_n: int = 8,
    min_repeats: int = 3,
) -> Dict[str, Any]:
    """Detect unclosed `<think>` stalls and repeated word n-gram cycles inside `<think>`."""
    think, _, unclosed = extract_think_and_answer(response)
    if unclosed:
        return {
            "has_loop": True,
            "unclosed_think": True,
            "max_ngram_repeats": 0,
            "reason": "unclosed_think",
        }
    if not think:
        return {
            "has_loop": False,
            "unclosed_think": False,
            "max_ngram_repeats": 0,
            "reason": "no_think",
        }
    words = re.findall(r"[A-Za-z0-9_\u0600-\u06FF]+", think.lower())
    if len(words) < ngram_n * min_repeats:
        return {
            "has_loop": False,
            "unclosed_think": False,
            "max_ngram_repeats": 1 if words else 0,
            "reason": "clean",
        }
    counts: Counter[Tuple[str, ...]] = Counter()
    max_rep = 0
    for i in range(len(words) - ngram_n + 1):
        ng = tuple(words[i:i + ngram_n])
        counts[ng] += 1
        if counts[ng] > max_rep:
            max_rep = counts[ng]
    has_loop = max_rep >= min_repeats
    return {
        "has_loop": has_loop,
        "unclosed_think": False,
        "max_ngram_repeats": max_rep,
        "reason": "repeat_ngram_loop" if has_loop else "clean",
    }


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract balanced `\\boxed{...}` content from the final occurrence."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _parse_numeric_value(raw: str) -> Optional[float]:
    """Parse integer, float, percentage, LaTeX `\\frac{a}{b}`, or `a/b` with Arabic digits."""
    s = raw.translate(_ARABIC_INDIC_TRANS).strip()
    s = s.replace(",", "").replace("$", "").replace(" ", "")
    s = re.sub(r"^\\left|\\right$", "", s)
    if not s:
        return None
    frac_m = re.fullmatch(r"\\d?frac\{([+-]?[0-9.]+)\}\{([+-]?[0-9.]+)\}", s)
    if frac_m:
        try:
            den = float(frac_m.group(2))
            if den == 0.0:
                return None
            return float(frac_m.group(1)) / den
        except ValueError:
            return None
    is_pct = s.endswith("%") or s.endswith("\\%")
    if is_pct:
        s = s.rstrip("%").rstrip("\\")
    try:
        if "/" in s and s.count("/") == 1:
            val = float(Fraction(s))
        else:
            val = float(s)
        if not math.isfinite(val):
            return None
        return val / 100.0 if is_pct else val
    except (ValueError, ZeroDivisionError):
        return None


def _normalize_arabic_mcq_choice(token: str) -> Optional[str]:
    """Map English (A-E) or Arabic (أ/ا/ب/ج/د/ه) MCQ letters to canonical A..E."""
    t = token.strip().strip("().:[]* ")
    if not t:
        return None
    u = t.upper()
    if u in {"A", "B", "C", "D", "E"}:
        return u
    ar_map = {
        "أ": "A", "ا": "A", "إ": "A", "آ": "A",
        "ب": "B",
        "ج": "C",
        "د": "D",
        "ه": "E", "هـ": "E",
    }
    return ar_map.get(t)


def verify_ground_truth_answer(
    answer_text: str,
    ground_truth: str,
    task_type: str,
    *,
    code_tests_passed: Optional[bool] = None,
) -> Dict[str, Any]:
    """Verify candidate visible answer against ground-truth reference by task_type.

    Supported `task_type`:
      - `math`: exact `\boxed{}` / final numeric/fraction/Arabic-Indic equivalence
      - `mcq`: exact choice letter matching (EN A-E + Arabic أ/ب/ج/د/ه)
      - `code`: requires valid code block/AST syntax + `code_tests_passed=True` when supplied
      - `exact` / `qa`: normalized exact / key-answer containment match
    """
    tt = task_type.strip().lower()
    ans = answer_text.strip()
    gt = str(ground_truth).strip()

    if not ans:
        return {"correct": False, "extracted": "", "reason": "empty_answer"}

    if tt == "math":
        boxed = _extract_last_boxed(ans)
        cand_raw = boxed
        if cand_raw is None:
            # Look for explicit "Answer: ..." / "الإجابة: ..." / "#### ..." or final number
            m_ans = re.search(
                r"(?:####|answer\s*[:=]|الإجابة\s*[:=]|الناتج\s*[:=])\s*([^\n]+)",
                ans,
                re.IGNORECASE,
            )
            if m_ans:
                cand_raw = m_ans.group(1).strip().rstrip(".")
            else:
                nums = re.findall(
                    r"[+-]?(?:[0-9٠-٩۰-۹]{1,3}(?:[,٬][0-9٠-٩۰-۹]{3})+(?:[.٫][0-9٠-٩۰-۹]+)?|"
                    r"[0-9٠-٩۰-۹]+(?:[.٫/][0-9٠-٩۰-۹]+)?)[%٪]?",
                    ans,
                )
                cand_raw = nums[-1] if nums else ans
        gt_val = _parse_numeric_value(gt)
        cand_val = _parse_numeric_value(cand_raw)
        if gt_val is not None and cand_val is not None:
            tol = max(1e-6, 1e-4 * abs(gt_val))
            ok = abs(cand_val - gt_val) <= tol
            return {
                "correct": ok,
                "extracted": cand_raw,
                "reason": "numeric_match" if ok else f"numeric_mismatch({cand_val} != {gt_val})",
            }
        # Symbolic normalized fallback
        norm_gt = re.sub(r"\s+", "", gt.translate(_ARABIC_INDIC_TRANS)).lower()
        norm_cd = re.sub(r"\s+", "", cand_raw.translate(_ARABIC_INDIC_TRANS)).lower()
        ok = (norm_gt == norm_cd)
        return {
            "correct": ok,
            "extracted": cand_raw,
            "reason": "symbolic_match" if ok else "symbolic_mismatch",
        }

    if tt == "mcq":
        gt_letter = _normalize_arabic_mcq_choice(gt)
        if gt_letter is None:
            return {"correct": False, "extracted": "", "reason": f"invalid_gt_mcq({gt!r})"}
        # Prefer explicit "Answer: X" / "الإجابة: أ" / `\boxed{X}`
        cand_letter: Optional[str] = None
        boxed = _extract_last_boxed(ans)
        if boxed:
            cand_letter = _normalize_arabic_mcq_choice(boxed)
        if cand_letter is None:
            m_en = re.search(
                r"(?:the\s+)?(?:final\s+|correct\s+)?(?:answer|choice|option)\s*"
                r"(?:is\s*)?(?:[:=\-]\s*|\s+)\(?([A-Ea-e])\)?(?=\s|$|[.,;:!?)])",
                ans,
                re.IGNORECASE,
            )
            if m_en:
                cand_letter = _normalize_arabic_mcq_choice(m_en.group(1))
        if cand_letter is None:
            m_ar = re.search(
                r"(?:ال[إاأ]جاب[ةه]|الخيار|الجواب)(?:\s+الصحيح[ةه]?)?(?:\s+ه[يو])?\s*"
                r"(?:[:=\-]\s*|\s+)\(?([أاإآابجده]|هـ)\)?(?=\s|$|[.,;:!?،؛)])",
                ans,
            )
            if m_ar:
                cand_letter = _normalize_arabic_mcq_choice(m_ar.group(1))
        if cand_letter is None and len(ans) <= 8:
            cand_letter = _normalize_arabic_mcq_choice(ans)
        ok = (cand_letter == gt_letter)
        return {
            "correct": ok,
            "extracted": cand_letter or "",
            "reason": "mcq_match" if ok else f"mcq_mismatch({cand_letter!r} != {gt_letter!r})",
        }

    if tt == "code":
        if code_tests_passed is False:
            return {"correct": False, "extracted": "code_tests_failed", "reason": "unit_tests_failed"}
        m_blk = re.search(r"```([A-Za-z0-9_+-]*)\n(.*?)```", ans, re.DOTALL)
        code_lang = m_blk.group(1).lower() if m_blk else ""
        code_src = m_blk.group(2) if m_blk else ans
        if not code_src.strip():
            return {"correct": False, "extracted": "", "reason": "empty_code"}
        if code_lang in ("py", "python"):
            try:
                ast.parse(code_src)
            except SyntaxError as exc:
                return {"correct": False, "extracted": "", "reason": f"python_syntax_error({exc.msg})"}
        if gt and gt not in code_src:
            return {"correct": False, "extracted": code_lang or "code", "reason": "missing_expected_symbol"}
        if code_tests_passed is None and not m_blk and not gt:
            return {"correct": False, "extracted": "", "reason": "unverified_code_trace"}
        return {"correct": True, "extracted": code_lang or "code", "reason": "code_verified"}

    # Exact / normalized QA match
    n_ans = re.sub(r"\s+", " ", ans.translate(_ARABIC_INDIC_TRANS)).strip().lower()
    n_gt = re.sub(r"\s+", " ", gt.translate(_ARABIC_INDIC_TRANS)).strip().lower()
    ok = (n_ans == n_gt) or (bool(n_gt) and n_gt in n_ans)
    return {
        "correct": ok,
        "extracted": ans[:120],
        "reason": "exact_match" if ok else "exact_mismatch",
    }


# =============================================================================
# 4. Anti-Leakage Cross-Check (Exact SHA-256 + 13-Gram + 64-Char Shingles)
# =============================================================================

def normalize_doc_for_hash(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def doc_sha256_normalized(text: str) -> str:
    return hashlib.sha256(normalize_doc_for_hash(text).encode("utf-8")).hexdigest()


def _word_shingles(text: str, n: int = 13) -> Set[str]:
    words = re.findall(r"[A-Za-z0-9_\u0600-\u06FF]+", text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def _char_shingles(text: str, k: int = 64) -> Set[str]:
    norm = normalize_doc_for_hash(text)
    if len(norm) < k:
        return set()
    return {norm[i:i + k] for i in range(0, len(norm) - k + 1, 8)}


def check_eval_contamination(
    train_prompts: Sequence[str],
    heldout_eval_prompts: Sequence[str],
) -> Dict[str, Any]:
    """Fail-closed contamination audit ensuring 0 overlap against OALL v2 / MMLU / GSM8K / MATH."""
    eval_hashes = {doc_sha256_normalized(p) for p in heldout_eval_prompts if p.strip()}
    eval_w13: Set[str] = set()
    eval_c64: Set[str] = set()
    for p in heldout_eval_prompts:
        eval_w13 |= _word_shingles(p, 13)
        eval_c64 |= _char_shingles(p, 64)

    sha_hits = 0
    w13_hits = 0
    c64_hits = 0
    contaminated_indices: List[int] = []

    for idx, tp in enumerate(train_prompts):
        hit = False
        if doc_sha256_normalized(tp) in eval_hashes:
            sha_hits += 1
            hit = True
        if eval_w13 and (_word_shingles(tp, 13) & eval_w13):
            w13_hits += 1
            hit = True
        if eval_c64 and (_char_shingles(tp, 64) & eval_c64):
            c64_hits += 1
            hit = True
        if hit:
            contaminated_indices.append(idx)

    return {
        "passed": len(contaminated_indices) == 0,
        "train_checked": len(train_prompts),
        "heldout_checked": len(heldout_eval_prompts),
        "sha256_overlaps": sha_hits,
        "ngram13_overlaps": w13_hits,
        "char64_overlaps": c64_hits,
        "contaminated_indices": contaminated_indices,
    }


# =============================================================================
# 5. Stage 0 (Rule-1 Ceiling) & Stage 2 (3-Way Filter + Pareto Selection)
# =============================================================================

@dataclass(frozen=True)
class TeacherTraceCandidate:
    """Single teacher trace candidate for Stage-2 filtering & Pareto selection."""

    prompt_id: str
    prompt: str
    response: str
    ground_truth: str
    task_type: str                     # "math" | "mcq" | "code" | "qa"
    lang: str                          # "ar" | "en" | "bilingual"
    target_effort: str                 # STRICT: "off" | "low" | "high" | "xhigh"
    baseline_tokens: int               # Stock Qwen4-35B-A3B output tokens on same prompt
    teacher_model: str = TEACHER_MODEL_ID
    license: str = "apache-2.0"
    allow_code_or_math_latin: bool = False
    code_tests_passed: Optional[bool] = None
    output_tokens: Optional[int] = None
    think_tokens: Optional[int] = None


def evaluate_stage0_ceiling(
    probe_pairs: Sequence[Mapping[str, Any]],
    *,
    min_compression_ratio: float = DEFAULT_MIN_TOKEN_REDUCTION,
    min_arabic_purity_rate: float = 0.98,
    min_teacher_accuracy: float = 0.80,
) -> Dict[str, Any]:
    """Rule-1 Real-Data Ceiling Gate BEFORE burning WS1/Colab distillation GPU hours.

    Inspects a Stage-0 probe batch comparing `Muse-Glimmer-1.5-30B` (or companion
    teacher) outputs against stock `Qwen/Qwen4-35B-A3B` baseline token counts,
    ground-truth correctness, and Arabic script purity. Stops early on negative results!
    """
    if not probe_pairs:
        return {
            "go": False,
            "status": "NO_DATA_STOP",
            "reason": "Stage-0 probe batch is empty (Rule-0/1 fail-closed)",
        }

    base_toks: List[int] = []
    cand_toks: List[int] = []
    ar_checked = 0
    ar_pure = 0
    foreign_leak_count = 0
    loop_count = 0
    correct = 0

    for row in probe_pairs:
        bt = float(row["baseline_tokens"])
        resp = str(row["teacher_response"])
        ct = float(row.get("teacher_tokens") or approx_token_count(resp))
        if not (math.isfinite(bt) and math.isfinite(ct)) or bt <= 0.0 or ct <= 0.0:
            return {
                "go": False,
                "status": "STOP_EARLY_INVALID_METRICS",
                "reason": "Non-finite or non-positive token count in Stage-0 probe",
            }
        base_toks.append(int(round(bt)))
        cand_toks.append(int(round(ct)))

        _, ans, unclosed = extract_think_and_answer(resp)
        loop_info = detect_think_repeat_loop(resp)
        if loop_info["has_loop"]:
            loop_count += 1
        v = verify_ground_truth_answer(
            ans,
            str(row["ground_truth"]),
            str(row.get("task_type", "qa")),
            code_tests_passed=row.get("code_tests_passed"),
        )
        if v["correct"] and not unclosed and not loop_info["has_loop"]:
            correct += 1

        is_ar = str(row.get("lang", "en")).lower() == "ar"
        pur = audit_arabic_script_purity(
            resp,
            is_arabic_target=is_ar,
            allow_code_or_math_latin=bool(row.get("allow_code_or_math_latin", False)),
        )
        if pur["foreign_script_chars"] > 0:
            foreign_leak_count += 1
        if is_ar:
            ar_checked += 1
            if pur["passed"]:
                ar_pure += 1

    mean_base = sum(base_toks) / len(base_toks)
    mean_cand = sum(cand_toks) / len(cand_toks)
    compression_ratio = mean_base / max(mean_cand, 1e-9)
    acc = correct / len(probe_pairs)
    ar_purity_rate = (ar_pure / ar_checked) if ar_checked > 0 else 1.0

    failures: List[str] = []
    if compression_ratio < min_compression_ratio:
        failures.append(
            f"compression_ceiling={compression_ratio:.2f}x < {min_compression_ratio:.2f}x"
        )
    if acc < min_teacher_accuracy:
        failures.append(f"teacher_accuracy={acc:.3f} < {min_teacher_accuracy:.3f}")
    if ar_checked > 0 and ar_purity_rate < min_arabic_purity_rate:
        failures.append(f"arabic_purity={ar_purity_rate:.3f} < {min_arabic_purity_rate:.3f}")
    if foreign_leak_count > 0:
        failures.append(f"foreign_script_leakage_rows={foreign_leak_count}")
    if loop_count > 0:
        failures.append(f"think_repeat_loop_rows={loop_count}")

    go = len(failures) == 0
    return {
        "go": go,
        "status": "GO" if go else "STOP_EARLY_NEGATIVE_CEILING",
        "n_probes": len(probe_pairs),
        "mean_baseline_tokens": round(mean_base, 2),
        "mean_teacher_tokens": round(mean_cand, 2),
        "compression_ratio": round(compression_ratio, 3),
        "teacher_accuracy": round(acc, 4),
        "arabic_probes": ar_checked,
        "arabic_purity_rate": round(ar_purity_rate, 4),
        "failures": failures,
    }


def score_and_filter_candidate(
    cand: TeacherTraceCandidate,
    *,
    pareto_alpha: float = 1.0,
    max_length_ratio_vs_baseline: float = 0.85,
) -> Dict[str, Any]:
    """Apply strict 3-way filter (Correctness + Arabic Script Purity + Pareto Efficiency)."""
    reasons: List[str] = []

    # 0. License & Native Qwen4 Effort Validation
    if cand.license.strip().lower() not in ALLOWED_LICENSES:
        reasons.append(f"disallowed_license({cand.license})")
    try:
        effort = validate_native_effort(cand.target_effort)
    except ValueError as exc:
        return {
            "accepted": False,
            "pareto_score": 0.0,
            "reasons": [str(exc)],
            "prompt_id": cand.prompt_id,
        }

    # 1. `<think>` structure & repeat-n-gram loop rejection
    think_text, ans_text, unclosed = extract_think_and_answer(cand.response)
    loop_info = detect_think_repeat_loop(cand.response)
    if unclosed or loop_info["has_loop"]:
        reasons.append(f"think_loop_or_unclosed({loop_info['reason']})")

    # 2. Ground-truth answer correctness
    gt_check = verify_ground_truth_answer(
        ans_text,
        cand.ground_truth,
        cand.task_type,
        code_tests_passed=cand.code_tests_passed,
    )
    if not gt_check["correct"]:
        reasons.append(f"incorrect_answer({gt_check['reason']})")

    # 3. Arabic script-purity audit (0 CJK/Cyrillic everywhere; 0 stray Latin on pure Arabic)
    is_ar = cand.lang.strip().lower() == "ar"
    allow_tech = cand.allow_code_or_math_latin or (cand.task_type in ("code", "math"))
    purity = audit_arabic_script_purity(
        cand.response,
        is_arabic_target=is_ar,
        allow_code_or_math_latin=allow_tech,
    )
    if not purity["passed"]:
        reasons.extend(purity["reasons"])

    # 4. Length-efficiency & anti-truncation check
    out_toks = cand.output_tokens if cand.output_tokens is not None else approx_token_count(cand.response)
    think_toks = (
        cand.think_tokens
        if cand.think_tokens is not None
        else (approx_token_count(think_text) if think_text else 0)
    )
    min_think = MIN_THINK_TOKENS_BY_TIER[effort]
    if effort == "off" and think_toks > 0:
        reasons.append(f"off_tier_must_have_zero_think(got={think_toks})")
    if effort != "off" and think_toks < min_think:
        reasons.append(f"truncated_think_guess({think_toks} < min_{effort}={min_think})")

    base_toks = max(1, int(cand.baseline_tokens))
    out_toks = max(1, int(out_toks))
    length_ratio = out_toks / float(base_toks)
    if length_ratio > max_length_ratio_vs_baseline:
        reasons.append(f"not_concise_enough(ratio={length_ratio:.3f} > {max_length_ratio_vs_baseline:.3f})")

    accepted = len(reasons) == 0
    compression = float(base_toks) / float(out_toks)
    pareto_score = (compression ** pareto_alpha) if accepted else 0.0

    return {
        "accepted": accepted,
        "prompt_id": cand.prompt_id,
        "target_effort": effort,
        "pareto_score": round(pareto_score, 4),
        "compression_ratio": round(compression, 3),
        "output_tokens": out_toks,
        "think_tokens": think_toks,
        "baseline_tokens": base_toks,
        "correct": gt_check["correct"],
        "script_pure": purity["passed"],
        "no_loop": not loop_info["has_loop"],
        "reasons": reasons,
    }


def select_pareto_optimal_traces(
    candidates: Sequence[TeacherTraceCandidate],
    *,
    heldout_eval_prompts: Sequence[str] = (),
    pareto_alpha: float = 1.0,
    max_length_ratio_vs_baseline: float = 0.85,
) -> Dict[str, Any]:
    """Filter all candidates (with anti-leakage check) and pick the Pareto-best trace per prompt_id."""
    if heldout_eval_prompts:
        leak = check_eval_contamination([c.prompt for c in candidates], heldout_eval_prompts)
        if not leak["passed"]:
            return {
                "passed": False,
                "error": "heldout_eval_contamination_detected",
                "anti_leakage": leak,
                "selected": [],
            }

    best_by_pid: Dict[str, Tuple[float, TeacherTraceCandidate, Dict[str, Any]]] = {}
    reject_counts: Counter[str] = Counter()

    for c in candidates:
        ev = score_and_filter_candidate(
            c,
            pareto_alpha=pareto_alpha,
            max_length_ratio_vs_baseline=max_length_ratio_vs_baseline,
        )
        if not ev["accepted"]:
            for r in ev["reasons"]:
                reject_counts[r.split("(")[0]] += 1
            continue
        prev = best_by_pid.get(c.prompt_id)
        if prev is None or ev["pareto_score"] > prev[0]:
            best_by_pid[c.prompt_id] = (ev["pareto_score"], c, ev)

    selected_records: List[Dict[str, Any]] = []
    tot_base = 0
    tot_out = 0
    ar_selected = 0
    for pid in sorted(best_by_pid.keys()):
        _, cand, ev = best_by_pid[pid]
        tot_base += ev["baseline_tokens"]
        tot_out += ev["output_tokens"]
        if cand.lang.strip().lower() == "ar":
            ar_selected += 1
        selected_records.append({
            "prompt_id": pid,
            "lang": cand.lang,
            "task_type": cand.task_type,
            "reasoning_effort": ev["target_effort"],
            "teacher_model": cand.teacher_model,
            "license": cand.license,
            "pareto_score": ev["pareto_score"],
            "compression_ratio": ev["compression_ratio"],
            "messages": [
                {"role": "user", "content": cand.prompt},
                {"role": "assistant", "content": cand.response},
            ],
        })

    pooled_reduction = (tot_base / float(tot_out)) if tot_out > 0 else 0.0
    return {
        "passed": True,
        "total_candidates": len(candidates),
        "selected_count": len(selected_records),
        "arabic_selected_count": ar_selected,
        "arabic_share": round(ar_selected / max(1, len(selected_records)), 4),
        "pooled_token_reduction": round(pooled_reduction, 3),
        "rejection_histogram": dict(reject_counts),
        "selected": selected_records,
    }


# =============================================================================
# 6. Stage 3 — Surgical Pre-Quant LoRA (r=32) Config & Exact FP32->BF16 Merger
# =============================================================================

@dataclass(frozen=True)
class SurgicalLoraConfigV8:
    """Surgical pre-quant LoRA configuration merged BEFORE FITQ 2.0.0 (+0 B runtime cost)."""

    base_model_id: str = STUDENT_MODEL_ID
    teacher_model_id: str = TEACHER_MODEL_ID
    r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    use_dora: bool = False
    use_rslora: bool = False
    bias: str = "none"
    target_modules: Tuple[str, ...] = SURGICAL_LORA_TARGET_MODULES
    learning_rate: float = 1.5e-4
    warmup_ratio: float = 0.05
    num_epochs: int = 2
    max_seq_len: int = 8192
    assistant_only_loss: bool = True
    bf16: bool = True
    gradient_checkpointing: bool = True

    def validate(self) -> None:
        if self.r <= 0 or self.r > 256:
            raise ValueError(f"Invalid LoRA rank r={self.r}")
        if self.use_dora:
            raise ValueError("use_dora=True disallowed for zero-overhead linear pre-quant merge")
        if self.bias != "none":
            raise ValueError(f"bias={self.bias!r} disallowed; must be 'none'")
        if not self.target_modules:
            raise ValueError("target_modules must be non-empty")
        for mod in self.target_modules:
            for bad in FORBIDDEN_LORA_SUBSTRINGS:
                if bad in mod:
                    raise ValueError(
                        f"Forbidden target module {mod!r} contains protected substring {bad!r} "
                        "(V7_AUDIT_02 / mlx-lm#2163: never perturb hc_*, indexer.*, routers, or PLE)"
                    )

    def to_peft_adapter_config(self) -> Dict[str, Any]:
        self.validate()
        return {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": self.base_model_id,
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "use_dora": False,
            "use_rslora": self.use_rslora,
            "bias": "none",
            "fan_in_fan_out": False,
            "target_modules": list(self.target_modules),
        }


def validate_lora_weight_keys(weight_keys: Iterable[str]) -> None:
    """Fail-closed check ensuring adapter weights never touch protected Qwen4 control tensors."""
    for key in weight_keys:
        for bad in FORBIDDEN_LORA_SUBSTRINGS:
            if bad in key:
                raise ValueError(
                    f"Protected Qwen4 weight key {key!r} matched forbidden pattern {bad!r}"
                )


def merge_lora_delta_fp32_pure(
    base_weight: Sequence[Sequence[float]],
    lora_a: Sequence[Sequence[float]],
    lora_b: Sequence[Sequence[float]],
    *,
    rank: int,
    lora_alpha: float,
    use_rslora: bool = False,
) -> Tuple[List[List[float]], Dict[str, Any]]:
    """Pure-Python exact FP32 pre-quant LoRA merge reference: W_merged = W_base + scale * (B @ A).

    Used for CPU-only CI verification (zero PyTorch dependency) and numerical parity checks.
    Enforces exact shape match, zero NaN/Inf, and +0 B tensor shape delta!
    """
    if rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    out_dim = len(base_weight)
    in_dim = len(base_weight[0]) if out_dim > 0 else 0
    if len(lora_b) != out_dim or (out_dim > 0 and len(lora_b[0]) != rank):
        raise ValueError(f"lora_B shape mismatch: expected ({out_dim}, {rank})")
    if len(lora_a) != rank or (rank > 0 and len(lora_a[0]) != in_dim):
        raise ValueError(f"lora_A shape mismatch: expected ({rank}, {in_dim})")

    scale = float(lora_alpha) / (math.sqrt(float(rank)) if use_rslora else float(rank))
    merged: List[List[float]] = []
    delta_frob_sq = 0.0
    base_frob_sq = 0.0
    max_abs_delta = 0.0

    for i in range(out_dim):
        row_out: List[float] = []
        b_row = lora_b[i]
        w_row = base_weight[i]
        for j in range(in_dim):
            dot = 0.0
            for k in range(rank):
                dot += float(b_row[k]) * float(lora_a[k][j])
            dw = scale * dot
            w0 = float(w_row[j])
            w1 = w0 + dw
            if not (math.isfinite(w0) and math.isfinite(dw) and math.isfinite(w1)):
                raise ValueError(f"Non-finite weight at ({i},{j}): w0={w0}, dw={dw}")
            row_out.append(w1)
            delta_frob_sq += dw * dw
            base_frob_sq += w0 * w0
            if abs(dw) > max_abs_delta:
                max_abs_delta = abs(dw)
        merged.append(row_out)

    rel_frob = math.sqrt(delta_frob_sq) / max(math.sqrt(base_frob_sq), 1e-12)
    return merged, {
        "shape": [out_dim, in_dim],
        "runtime_ram_delta_bytes": 0,
        "flash_delta_bytes": 0,
        "latency_delta_ms_per_tok": 0.0,
        "scale": scale,
        "max_abs_delta": max_abs_delta,
        "relative_frobenius_delta": rel_frob,
    }


def merge_lora_safetensors_bf16(
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    """Merge a PEFT LoRA adapter into BF16 `Qwen4-35B-A3B` safetensors BEFORE FITQ 2.0.0.

    Requires `torch` and `safetensors` (WS1 / Colab environment). Writes touched shards
    with exact FP32 accumulation -> BF16 cast, symlinks untouched shards (+0 B extra disk),
    validates zero NaN/Inf, and emits a SHA-256 merge receipt.
    """
    import torch  # type: ignore[import-not-found]
    from safetensors import safe_open  # type: ignore[import-not-found]
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    base_dir = Path(base_model_dir)
    ad_dir = Path(adapter_dir)
    out_dir = Path(output_dir)
    if base_dir.resolve() == out_dir.resolve():
        raise ValueError(f"output_dir must be distinct from base_model_dir ({base_dir})")
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if str(cfg.get("peft_type", "")).upper() != "LORA":
        raise ValueError(f"Unsupported peft_type: {cfg.get('peft_type')!r}")
    if bool(cfg.get("use_dora", False)) or str(cfg.get("bias", "none")).lower() != "none":
        raise ValueError("Unsupported DoRA or non-none bias for zero-overhead pre-quant merge")
    if bool(cfg.get("fan_in_fan_out", False)):
        raise ValueError("Unsupported fan_in_fan_out=True for Qwen4 linear pre-quant merge")

    r = int(cfg["r"])
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r} (must be > 0)")
    alpha = float(cfg.get("lora_alpha", r))
    if not math.isfinite(alpha):
        raise ValueError(f"Non-finite lora_alpha={alpha}")
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / (math.sqrt(float(r)) if use_rslora else float(r))

    # Index LoRA A/B pairs
    lora_pairs: Dict[str, Dict[str, Any]] = {}
    with safe_open(str(ad_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        for raw_k in sorted(af.keys()):
            nk = raw_k
            for pfx in ("base_model.model.", "base_model."):
                if nk.startswith(pfx):
                    nk = nk[len(pfx):]
                    break
            m_a = re.match(r"^(.+)\.lora_A(?:\.default)?\.weight$", nk)
            m_b = re.match(r"^(.+)\.lora_B(?:\.default)?\.weight$", nk)
            if m_a:
                lora_pairs.setdefault(m_a.group(1) + ".weight", {})["A"] = af.get_tensor(raw_k).to(torch.float32)
            elif m_b:
                lora_pairs.setdefault(m_b.group(1) + ".weight", {})["B"] = af.get_tensor(raw_k).to(torch.float32)
            else:
                raise ValueError(f"Unexpected non-LoRA tensor in adapter: {raw_k}")

    validate_lora_weight_keys(lora_pairs.keys())
    for wk, pair in lora_pairs.items():
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete LoRA A/B pair for {wk}")

    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: Dict[str, str] = dict(index_obj["weight_map"])
    else:
        single = base_dir / "model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"No model.safetensors[.index.json] in {base_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as bf:
            weight_map = {k: "model.safetensors" for k in bf.keys()}

    missing = [wk for wk in lora_pairs if wk not in weight_map]
    if missing:
        raise ValueError(f"Unmatched LoRA keys not in base checkpoint: {missing[:5]}")

    shards_to_keys: Dict[str, Set[str]] = {}
    for wk in lora_pairs:
        shards_to_keys.setdefault(weight_map[wk], set()).add(wk)

    all_shards = sorted(set(weight_map.values()))
    merged_keys = 0
    shard_hashes: Dict[str, str] = {}

    for shard_name in all_shards:
        src_shard = base_dir / shard_name
        dst_shard = out_dir / shard_name
        if shard_name not in shards_to_keys:
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            try:
                os.symlink(src_shard.resolve(), dst_shard)
            except OSError:
                import shutil
                shutil.copy2(src_shard, dst_shard)
            continue

        out_tensors: Dict[str, Any] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as bf:
            for k in bf.keys():
                t = bf.get_tensor(k)
                if k in lora_pairs:
                    pair = lora_pairs[k]
                    delta = (pair["B"] @ pair["A"]) * scale
                    if tuple(delta.shape) != tuple(t.shape):
                        raise ValueError(f"Shape mismatch on {k}: delta={tuple(delta.shape)} vs base={tuple(t.shape)}")
                    merged_fp32 = t.to(torch.float32) + delta
                    if not torch.isfinite(merged_fp32).all():
                        raise ValueError(f"Non-finite value produced while merging {k}")
                    out_tensors[k] = merged_fp32.to(t.dtype)
                    merged_keys += 1
                else:
                    out_tensors[k] = t
        save_file(out_tensors, str(dst_shard))
        h = hashlib.sha256()
        with dst_shard.open("rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        shard_hashes[shard_name] = h.hexdigest()

    # Copy non-shard metadata files
    for item in sorted(base_dir.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors"):
            dst = out_dir / item.name
            if not dst.exists():
                dst.write_bytes(item.read_bytes())

    receipt = {
        "schema_version": SCHEMA_VERSION,
        "base_model_dir": str(base_dir),
        "adapter_dir": str(ad_dir),
        "output_dir": str(out_dir),
        "lora_rank": r,
        "lora_alpha": alpha,
        "merged_tensors": merged_keys,
        "touched_shards": sorted(shards_to_keys.keys()),
        "untouched_shards_count": len(all_shards) - len(shards_to_keys),
        "runtime_ram_delta_bytes": 0,
        "flash_delta_bytes": 0,
        "latency_delta_ms_per_tok": 0.0,
        "touched_shard_sha256": shard_hashes,
        "next_step": "Run FITQ 2.0.0 (fq1p5/fq3/fq4 + fitq heal) on output_dir",
    }
    (out_dir / "v8_concise_merge_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


# =============================================================================
# 7. Stage 4 — Automated OALL v2 + MMLU + GSM8K/MATH Non-Regression Gate
# =============================================================================

def evaluate_v8_distill_release_gate(
    baseline_metrics: Mapping[str, Mapping[str, Any]],
    candidate_metrics: Mapping[str, Mapping[str, Any]],
    *,
    max_acc_drop_pp: float = DEFAULT_MAX_ACC_DROP_PP,
    min_token_reduction: float = DEFAULT_MIN_TOKEN_REDUCTION,
    max_cjk_leak_rate: float = 0.0,
    max_new_think_loops: int = 0,
) -> Dict[str, Any]:
    """Gate V8 distilled & pre-quant-merged checkpoint automatically on:
      - OALL v2: `Arabic-MMLU`, `AraTrust`, `AlGhafa`
      - EN STEM/Reasoning: `MMLU`, `GSM8K`, `MATH`
    Hard Release Bar:
      - Every required benchmark drop <= 0.5 pp (candidate_acc - baseline_acc >= -0.5)
      - Pooled mean accuracy drop <= 0.5 pp
      - Pooled token reduction >= 1.8x (baseline_tokens / candidate_tokens >= 1.8)
      - 0 CJK/Cyrillic script leakage on Arabic benchmarks
      - 0 new `<think>` repeat-n-gram loops vs baseline
    """
    failures: List[str] = []
    per_bench: Dict[str, Dict[str, Any]] = {}

    missing_base = [b for b in REQUIRED_GATE_BENCHMARKS if b not in baseline_metrics]
    missing_cand = [b for b in REQUIRED_GATE_BENCHMARKS if b not in candidate_metrics]
    if missing_base:
        failures.append(f"missing_baseline_benchmarks({missing_base})")
    if missing_cand:
        failures.append(f"missing_candidate_benchmarks({missing_cand})")
    if failures:
        return {
            "schema_version": SCHEMA_VERSION,
            "passed": False,
            "failures": failures,
            "per_benchmark": {},
        }

    base_accs: List[float] = []
    cand_accs: List[float] = []
    base_toks: List[float] = []
    cand_toks: List[float] = []
    total_new_loops = 0

    for b in REQUIRED_GATE_BENCHMARKS:
        bm = baseline_metrics[b]
        cm = candidate_metrics[b]
        b_acc = float(bm["accuracy_pp"])
        c_acc = float(cm["accuracy_pp"])
        b_tok = float(bm["mean_tokens"])
        c_tok = float(cm["mean_tokens"])
        cjk_leak = float(cm.get("cjk_leak_rate", 0.0))
        if not all(math.isfinite(x) for x in (b_acc, c_acc, b_tok, c_tok, cjk_leak)):
            failures.append(f"{b}: non_finite_metric")
            continue
        if b_tok <= 0.0 or c_tok <= 0.0:
            failures.append(f"{b}: non_positive_mean_tokens(base={b_tok}, cand={c_tok})")
            continue
        delta_pp = c_acc - b_acc
        tok_red = b_tok / c_tok
        b_loops = int(bm.get("think_loops", 0))
        c_loops = int(cm.get("think_loops", 0))
        new_loops = max(0, c_loops - b_loops)
        total_new_loops += new_loops

        b_ok = True
        if delta_pp < -max_acc_drop_pp - 1e-9:
            b_ok = False
            failures.append(f"{b}: accuracy_drop({delta_pp:+.3f} pp < -{max_acc_drop_pp:.2f} pp)")
        if cjk_leak > max_cjk_leak_rate + 1e-12:
            b_ok = False
            failures.append(f"{b}: cjk_script_leakage({cjk_leak:.4f} > {max_cjk_leak_rate:.4f})")
        if new_loops > max_new_think_loops:
            b_ok = False
            failures.append(f"{b}: new_think_loops({new_loops} > {max_new_think_loops})")

        base_accs.append(b_acc)
        cand_accs.append(c_acc)
        base_toks.append(b_tok)
        cand_toks.append(c_tok)
        per_bench[b] = {
            "passed": b_ok,
            "baseline_acc_pp": round(b_acc, 3),
            "candidate_acc_pp": round(c_acc, 3),
            "delta_pp": round(delta_pp, 3),
            "baseline_mean_tokens": round(b_tok, 2),
            "candidate_mean_tokens": round(c_tok, 2),
            "token_reduction_x": round(tok_red, 3),
            "cjk_leak_rate": round(cjk_leak, 5),
            "new_think_loops": new_loops,
        }

    pooled_base_acc = sum(base_accs) / max(1, len(base_accs))
    pooled_cand_acc = sum(cand_accs) / max(1, len(cand_accs))
    pooled_delta_pp = pooled_cand_acc - pooled_base_acc
    pooled_tok_red = (sum(base_toks) / max(1e-9, sum(cand_toks))) if cand_toks else 0.0

    if pooled_delta_pp < -max_acc_drop_pp - 1e-9:
        failures.append(f"pooled_accuracy_drop({pooled_delta_pp:+.3f} pp < -{max_acc_drop_pp:.2f} pp)")
    if pooled_tok_red < min_token_reduction - 1e-9:
        failures.append(f"pooled_token_reduction({pooled_tok_red:.3f}x < {min_token_reduction:.2f}x)")

    return {
        "schema_version": SCHEMA_VERSION,
        "passed": len(failures) == 0,
        "thresholds": {
            "max_acc_drop_pp": max_acc_drop_pp,
            "min_token_reduction_x": min_token_reduction,
            "max_cjk_leak_rate": max_cjk_leak_rate,
            "max_new_think_loops": max_new_think_loops,
        },
        "summary": {
            "pooled_baseline_acc_pp": round(pooled_base_acc, 3),
            "pooled_candidate_acc_pp": round(pooled_cand_acc, 3),
            "pooled_delta_pp": round(pooled_delta_pp, 3),
            "pooled_token_reduction_x": round(pooled_tok_red, 3),
            "total_new_think_loops": total_new_loops,
            "runtime_ram_delta_bytes": 0,
            "flash_delta_bytes": 0,
        },
        "per_benchmark": per_bench,
        "failures": failures,
    }


# =============================================================================
# 8. OpenAI-Compatible Teacher Query Helper (WS1 / Colab vLLM Endpoint)
# =============================================================================

def query_teacher_openai_compat(
    base_url: str,
    model_id: str,
    prompt: str,
    *,
    system_prompt: str = "",
    max_tokens: int = 2048,
    temperature: float = 0.6,
    api_key: str = "EMPTY",
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Query a local WS1/Colab vLLM or SGLang server hosting `Muse-Glimmer-1.5-30B`."""
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps({
        "model": model_id,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }).encode("utf-8")
    url = base_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choice = data["choices"][0]["message"]
    content = str(choice.get("content") or "")
    reasoning = str(choice.get("reasoning_content") or "")
    full = f"<think>\n{reasoning}\n</think>\n{content}" if (reasoning and "<think>" not in content) else content
    usage = data.get("usage") or {}
    return {
        "response": full,
        "output_tokens": int(usage.get("completion_tokens") or approx_token_count(full)),
    }


# =============================================================================
# 9. Dry-Run WS1/Colab Plan & Built-In Offline Self-Test
# =============================================================================

def build_ws1_colab_execution_plan(cfg: SurgicalLoraConfigV8) -> Dict[str, Any]:
    """Emit a deterministic WS1/Colab end-to-end execution recipe (Rule-0 transparent)."""
    cfg.validate()
    return {
        "schema_version": SCHEMA_VERSION,
        "teacher_primary": TEACHER_MODEL_ID,
        "teacher_companion": COMPANION_TEACHER_MODEL_ID,
        "student_backbone": cfg.base_model_id,
        "native_efforts": list(VALID_QWEN4_EFFORTS),
        "lora_config": cfg.to_peft_adapter_config(),
        "protected_modules_never_touched": list(FORBIDDEN_LORA_SUBSTRINGS),
        "stage0_rule1_gate": {
            "note": "Muse-Glimmer-1.5-30B Arabic accuracy is NOT VERIFIED until Stage-0 probe runs live.",
            "min_compression_ratio": DEFAULT_MIN_TOKEN_REDUCTION,
            "min_arabic_purity_rate": 0.98,
        },
        "stage4_release_gate": {
            "benchmarks": list(REQUIRED_GATE_BENCHMARKS),
            "max_acc_drop_pp": DEFAULT_MAX_ACC_DROP_PP,
            "min_token_reduction_x": DEFAULT_MIN_TOKEN_REDUCTION,
            "max_cjk_leak_rate": 0.0,
            "max_new_think_loops": 0,
        },
        "deployment_order": [
            "1. Stage 0: Probe teacher on 64 bilingual AR+EN prompts -> abort if <1.8x or AR purity <98%.",
            "2. Stage 1: Generate best-of-4 concise traces (>=50% AR + <=50% EN/Code/Math).",
            "3. Stage 2: Filter strictly by GT correctness + Arabic script purity + Pareto score + 0 eval overlap.",
            "4. Stage 3: Train surgical r=32 LoRA (QSA+GDN only) & merge FP32->BF16 (+0 B runtime cost).",
            "5. Stage 4: Gate merged BF16 on OALL v2 + MMLU + GSM8K + MATH (<=0.5 pp drop, >=1.8x shorter).",
            "6. Stage 5: Quantize merged BF16 via FITQ 2.0.0 Hexagon Barbell (fq1p5/fq3/fq4 + fitq heal).",
        ],
    }


def run_builtin_self_test() -> Dict[str, Any]:
    """Deterministic zero-network, zero-GPU self-test covering Stages 0, 2, 3, and 4."""
    cfg = SurgicalLoraConfigV8()
    cfg.validate()

    # Stage-0 positive ceiling check
    stage0 = evaluate_stage0_ceiling([
        {
            "prompt": "احسب 17 * 23",
            "teacher_response": (
                "<think>نحسب ١٧ × ٢٠ = ٣٤٠ و ١٧ × ٣ = ٥١ والمجموع يساوي ٣٩١ بدقة كاملة "
                "وبدون أي خطوات مكررة للتحقق من النتيجة النهائية.</think>\nالإجابة: 391"
            ),
            "ground_truth": "391",
            "task_type": "math",
            "lang": "ar",
            "baseline_tokens": 220,
            "teacher_tokens": 65,
        },
        {
            "prompt": "Solve 2x + 7 = 19",
            "teacher_response": (
                "<think>Subtract 7 from both sides to obtain 2x = 12, then divide both sides "
                "by 2 to get x = 6 and verify 2(6)+7=19.</think>\n\\boxed{6}"
            ),
            "ground_truth": "6",
            "task_type": "math",
            "lang": "en",
            "baseline_tokens": 240,
            "teacher_tokens": 70,
        },
    ])
    assert stage0["go"], f"Stage 0 failed: {stage0}"

    # Stage-2 filtering & Pareto selection (clean pass + rejected CJK + rejected wrong + rejected loop)
    cands = [
        TeacherTraceCandidate(
            prompt_id="ar_math_1",
            prompt="احسب ناتج 17 × 23",
            response=(
                "<think>نضرب ١٧ في ٢٠ فنحصل على ٣٤٠ ثم نضرب ١٧ في ٣ فنحصل على ٥١ "
                "وعند جمعهما نصل إلى الناتج النهائي ٣٩١ مباشرة.</think>\nالإجابة: ٣٩١"
            ),
            ground_truth="391",
            task_type="math",
            lang="ar",
            target_effort="high",
            baseline_tokens=300,
            output_tokens=72,
            think_tokens=58,
        ),
        TeacherTraceCandidate(
            prompt_id="ar_math_1",
            prompt="احسب ناتج 17 × 23",
            response="<think>中文 leakage inside Arabic thought process checking 17*23=391.</think>\nالإجابة: 391",
            ground_truth="391",
            task_type="math",
            lang="ar",
            target_effort="high",
            baseline_tokens=300,
            output_tokens=40,
            think_tokens=30,
        ),
        TeacherTraceCandidate(
            prompt_id="en_code_1",
            prompt="Write a Python function square(n) returning n*n",
            response=(
                "<think>Return n multiplied by n directly in a clean single-line Python "
                "function without extra overhead.</think>\n```python\ndef square(n):\n    return n * n\n```"
            ),
            ground_truth="def square",
            task_type="code",
            lang="en",
            target_effort="low",
            baseline_tokens=210,
            output_tokens=55,
            think_tokens=30,
            code_tests_passed=True,
        ),
    ]
    sel = select_pareto_optimal_traces(cands, heldout_eval_prompts=["Completely disjoint held-out question."])
    assert sel["passed"] and sel["selected_count"] == 2, f"Stage 2 failed: {sel}"

    # Stage-3 pure-Python FP32 pre-quant merge math check
    base_w = [[1.0, 2.0], [3.0, 4.0]]
    lora_a = [[0.5, -0.5]]
    lora_b = [[2.0], [-1.0]]
    merged_w, m_info = merge_lora_delta_fp32_pure(base_w, lora_a, lora_b, rank=1, lora_alpha=2.0)
    assert abs(merged_w[0][0] - 3.0) < 1e-9 and m_info["runtime_ram_delta_bytes"] == 0

    # Stage-4 release gate check (passing synthetic realistic summary)
    base_g = {
        "Arabic-MMLU": {"accuracy_pp": 78.4, "mean_tokens": 520.0, "think_loops": 0},
        "AraTrust":    {"accuracy_pp": 84.2, "mean_tokens": 410.0, "think_loops": 0},
        "AlGhafa":     {"accuracy_pp": 76.8, "mean_tokens": 460.0, "think_loops": 0},
        "MMLU":        {"accuracy_pp": 86.1, "mean_tokens": 490.0, "think_loops": 0},
        "GSM8K":       {"accuracy_pp": 94.5, "mean_tokens": 640.0, "think_loops": 0},
        "MATH":        {"accuracy_pp": 82.0, "mean_tokens": 1120.0, "think_loops": 0},
    }
    cand_g = {
        "Arabic-MMLU": {"accuracy_pp": 78.6, "mean_tokens": 210.0, "cjk_leak_rate": 0.0, "think_loops": 0},
        "AraTrust":    {"accuracy_pp": 84.5, "mean_tokens": 165.0, "cjk_leak_rate": 0.0, "think_loops": 0},
        "AlGhafa":     {"accuracy_pp": 76.6, "mean_tokens": 195.0, "cjk_leak_rate": 0.0, "think_loops": 0},
        "MMLU":        {"accuracy_pp": 86.2, "mean_tokens": 190.0, "cjk_leak_rate": 0.0, "think_loops": 0},
        "GSM8K":       {"accuracy_pp": 94.7, "mean_tokens": 230.0, "cjk_leak_rate": 0.0, "think_loops": 0},
        "MATH":        {"accuracy_pp": 81.8, "mean_tokens": 460.0, "cjk_leak_rate": 0.0, "think_loops": 0},
    }
    gate = evaluate_v8_distill_release_gate(base_g, cand_g)
    assert gate["passed"], f"Stage 4 gate failed: {gate}"

    return {
        "schema_version": SCHEMA_VERSION,
        "passed": True,
        "stage0_ceiling": stage0,
        "stage2_pareto": {
            "selected_count": sel["selected_count"],
            "pooled_token_reduction": sel["pooled_token_reduction"],
            "rejection_histogram": sel["rejection_histogram"],
        },
        "stage3_merge": m_info,
        "stage4_gate": gate["summary"],
    }


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: List[Dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harmony V8 Offline Muse-Glimmer-1.5-30B Bilingual Concise-Reasoning Distillation Pipeline"
    )
    parser.add_argument("--self-test", action="store_true", help="Run zero-GPU offline self-test")
    parser.add_argument("--dry-run-plan", action="store_true", help="Print WS1/Colab execution plan JSON")
    parser.add_argument("--filter-traces", type=Path, help="Filter raw teacher candidate traces JSONL(.gz)")
    parser.add_argument("--heldout-eval", type=Path, help="Optional held-out eval prompts JSONL for 0-overlap audit")
    parser.add_argument("--out-sft", type=Path, help="Output filtered SFT JSONL path")
    parser.add_argument("--merge-base", type=Path, help="Base BF16 Qwen4-35B-A3B checkpoint dir")
    parser.add_argument("--merge-adapter", type=Path, help="Trained r=32 PEFT LoRA adapter dir")
    parser.add_argument("--merge-out", type=Path, help="Merged BF16 output dir (ready for FITQ 2.0.0)")
    parser.add_argument("--gate-baseline", type=Path, help="Baseline benchmark summary JSON")
    parser.add_argument("--gate-candidate", type=Path, help="Candidate benchmark summary JSON")
    args = parser.parse_args(argv)

    if args.self_test:
        res = run_builtin_self_test()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.dry_run_plan:
        plan = build_ws1_colab_execution_plan(SurgicalLoraConfigV8())
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    if args.filter_traces:
        raw_rows = _load_jsonl(args.filter_traces)
        cands = [TeacherTraceCandidate(**r) for r in raw_rows]
        heldout = [str(r.get("prompt") or r.get("text") or "") for r in _load_jsonl(args.heldout_eval)] if args.heldout_eval else []
        res = select_pareto_optimal_traces(cands, heldout_eval_prompts=heldout)
        if args.out_sft and res["passed"]:
            args.out_sft.parent.mkdir(parents=True, exist_ok=True)
            with args.out_sft.open("w", encoding="utf-8") as f:
                for rec in res["selected"]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary = {k: v for k, v in res.items() if k != "selected"}
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if res["passed"] else 1

    if args.merge_base and args.merge_adapter and args.merge_out:
        receipt = merge_lora_safetensors_bf16(args.merge_base, args.merge_adapter, args.merge_out)
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        return 0

    if args.gate_baseline and args.gate_candidate:
        bm = json.loads(args.gate_baseline.read_text(encoding="utf-8"))
        cm = json.loads(args.gate_candidate.read_text(encoding="utf-8"))
        rep = evaluate_v8_distill_release_gate(bm, cm)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["passed"] else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
