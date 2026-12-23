#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Locked Zero-Leakage End-to-End Accuracy Suite Harness for Harmony (Qwen4-35B-A3B).

Evaluates any OpenAI-compatible `/v1/chat/completions` server (`q4-npu --serve`,
BF16 reference teacher, or Harmony Android OpenAI server) across:
  1. `strat60` (60 stratified tasks = 4 buckets x 15):
       - `math` (15): GSM8K / MATH-500 / AIME-style exact symbolic/numeric grading
       - `coding` (15): HumanEval+ / MBPP+ / LiveCodeBench-style sandboxed Python exec
       - `reasoning` (15): GPQA-Diamond / MMLU-Pro / ARC-style strict MCQ grading
       - `long_context` (15): 2K-8K token multi-needle + strict JSON schema adherence
  2. `bfcl` (`BFCL v4`-style Function-Calling / Tool-Use):
       - AST-verified tool name + strict typed argument exact match & abstention
  3. `arabic_rtl` (12 real-life Arabic RTL & Gulf/Saudi tasks):
       - Modern Standard Arabic math & logic reasoning (Western + Arabic-Indic digits)
       - Arabic <-> English technical translation (deterministic script + concept rubric)
       - Arabic structured JSON extraction (strict typed schema + normalized Arabic text)
       - Arabic coding explanation + LTR fenced Python code (sandboxed assertions)
       - Gulf / Saudi cultural & currency (`SAR` / `⃁` U+20C1) comprehension

Supports `--mode {R0_base, R0_swift, R3_swift_rsi}` (directly invoking shipped
`tools/harmony_rsi.py` for verifiable RSI), resume-safe JSONL checkpointing,
exact Wilson 95% CIs, exact two-sided McNemar paired tests, 10,000-resample
paired macro bootstrap, 8-gram zero-leakage auditing, and automatic export of
`results.json`, `leaderboard.md`, and Hugging Face `model_index.yaml`.

Zero hard third-party dependencies (stdlib Python 3.10+; optional `sympy` and
`datasets` enhance symbolic equivalence and HF dataset loading when installed).
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from fractions import Fraction
import hashlib
import http.client
import json
import math
import os
import random
import re
import statistics
import sys
import threading
import time
import tracemalloc
from typing import Any
from urllib.parse import urlparse

try:
    import resource as _posix_resource
except ImportError:
    _posix_resource = None  # type: ignore[assignment]

try:
    import sympy as _sympy  # type: ignore[import-not-found]
except ImportError:
    _sympy = None

try:
    import datasets as _hf_datasets  # type: ignore[import-not-found]
except ImportError:
    _hf_datasets = None

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import harmony_rsi as hrsi


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "harmony_eval_suite_v1"
VALID_MODES = ("R0_base", "R0_swift", "R3_swift_rsi")
VALID_SUITES = ("strat60", "bfcl", "arabic_rtl", "all")

_BUCKET_TO_RSI_DOMAIN: dict[str, str] = {
    "coding": "code",
    "math": "math",
    "reasoning": "reasoning",
}

# Byte-stable L0 system prompts (>= 64 tokens for Q4PC L0 anchor stability) for
# buckets that must not inherit the MCQ "Final Answer:" suffix.
_EXTRA_SYSTEM_PROMPTS: dict[str, str] = {
    "long_context": (
        "You are Harmony, a high-precision long-context extraction and structured "
        "data assistant running locally on Snapdragon Hexagon NPU and Adreno Vulkan "
        "silicon. Carefully scan the entire input document from beginning to end, "
        "verify every needle value, identifier, boolean flag, and integer against "
        "the exact requested JSON schema, and return ONLY a single valid fenced "
        "```json``` object with exact key names and primitive types after closing "
        "the thinking block."
    ),
    "bfcl": (
        "You are Harmony, a precise tool-using assistant running locally on "
        "Snapdragon Hexagon NPU and Adreno Vulkan silicon. Inspect all declared "
        "function schemas carefully, emit exact tool calls with strictly typed "
        "required arguments when one or more tools satisfy the user request, and "
        "abstain from calling any tool whenever no declared function matches the "
        "user's task or required capability."
    ),
    "arabic_rtl": (
        "You are Harmony, a high-precision bilingual Arabic and English assistant "
        "running locally on Snapdragon Hexagon NPU and Adreno Vulkan silicon. "
        "Follow every formatting instruction strictly: write clear Modern Standard "
        "Arabic (RTL) when requested, place final numeric answers inside \\boxed{}, "
        "return ONLY a single valid fenced ```json``` object for JSON extraction "
        "tasks with exact key names and primitive types, and combine clear Arabic "
        "prose explanations with clean LTR fenced ```python``` code blocks for "
        "programming tasks."
    ),
}


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    suite: str          # "strat60" | "bfcl" | "arabic_rtl"
    bucket: str         # "math" | "coding" | "reasoning" | "long_context" | "bfcl" | "arabic_rtl"
    prompt: str
    expected: Any       # str (math/mcq), dict (long_context schema/values), list[dict] (bfcl)
    test_code: str = "" # hidden assertions for coding bucket
    language: str = "python"
    tools: list[dict[str, Any]] = field(default_factory=list)
    choices: list[str] = field(default_factory=list)
    max_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    task_id: str
    suite: str
    bucket: str
    mode: str
    passed: bool
    score: float
    predicted: Any
    expected: Any
    finish_reason: str
    truncated: bool
    wall_s: float
    ttft_s: float
    gen_tokens: int
    decode_tok_s: float
    rsi_rollouts: int = 1
    rsi_early_stopped: bool = False
    rsi_early_stop_reason: str = ""
    rsi_c_min: float | None = None
    thermal_capped: bool = False
    error: str = ""
    grader_detail: str = ""
    model: str = ""
    task_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskResult":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})


def _compute_task_sha256(task: EvalTask) -> str:
    payload = {
        "task_id": task.task_id,
        "suite": task.suite,
        "bucket": task.bucket,
        "prompt": task.prompt,
        "expected": task.expected,
        "test_code": task.test_code,
        "language": task.language,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Statistical Primitives (Wilson 95% CI, Exact McNemar, Paired Bootstrap, 8-Gram)
# ---------------------------------------------------------------------------

def wilson_ci(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval returned in percentage [0, 100]."""
    if n <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, float(k) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    lo = max(0.0, (center - half) * 100.0)
    hi = min(100.0, (center + half) * 100.0)
    return round(lo, 2), round(hi, 2)


def mcnemar_exact(n01_wins: int, n10_losses: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs."""
    d = n01_wins + n10_losses
    if d <= 0:
        return 1.0
    k = min(n01_wins, n10_losses)
    # Exact sum_{i=0..k} C(d, i) * 2^(-d), doubled for two-sided test
    tail = sum(math.comb(d, i) for i in range(k + 1)) / float(1 << d)
    return round(min(1.0, 2.0 * tail), 6)


def paired_bootstrap_delta(
    base_scores: list[float],
    cand_scores: list[float],
    n_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap CI and two-sided p-value for (cand - base) in percentage points."""
    n = min(len(base_scores), len(cand_scores))
    if n == 0:
        return {"delta_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0, "p_value": 1.0}
    diffs = [(cand_scores[i] - base_scores[i]) * 100.0 for i in range(n)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    samples: list[float] = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_resamples):
        acc = 0.0
        for _j in range(n):
            acc += diffs[rng.randrange(n)]
        m = acc / n
        samples.append(m)
        if m >= 0.0:
            ge_zero += 1
        if m <= 0.0:
            le_zero += 1
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    p_two = min(1.0, 2.0 * min(ge_zero, le_zero) / float(n_resamples))
    return {
        "delta_pp": round(obs, 2),
        "ci_low_pp": round(lo, 2),
        "ci_high_pp": round(hi, 2),
        "p_value": round(p_two, 6),
    }


def compute_8gram_overlap_pct(source_texts: list[str], test_texts: list[str]) -> float:
    """Compute exact 8-gram overlap percentage between source/dev/playbook and test texts."""
    def _grams(texts: list[str]) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for t in texts:
            toks = re.findall(r"[a-z0-9_]+", t.lower())
            for i in range(0, max(0, len(toks) - 7)):
                out.add(tuple(toks[i : i + 8]))
        return out

    src_g = _grams(source_texts)
    tst_g = _grams(test_texts)
    if not src_g or not tst_g:
        return 0.0
    shared = len(src_g & tst_g)
    return round(100.0 * shared / float(len(src_g)), 4)


def compute_dataset_sha256(tasks: list[EvalTask]) -> str:
    """Deterministic cryptographic SHA-256 lock over task IDs, buckets, prompts & expected."""
    h = hashlib.sha256()
    for t in sorted(tasks, key=lambda x: x.task_id):
        rec = json.dumps(
            {
                "id": t.task_id,
                "suite": t.suite,
                "bucket": t.bucket,
                "prompt": t.prompt,
                "expected": t.expected,
                "test_code": t.test_code,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        h.update(rec.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict Graders (Math, Sandboxed Code, MCQ, Long-Context JSON, BFCL AST)
# ---------------------------------------------------------------------------

_LATEX_FRAC_RE = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_MCQ_STRICT_LINE_RE = re.compile(
    r"^(?:final\s+answer|answer)\s*[:\-]?\s*\(?([A-J])\)?[\.\s]*$",
    re.IGNORECASE,
)
_MCQ_BARE_LETTER_RE = re.compile(r"^\(?([A-J])\)?[\.\s]*$")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _normalize_math_str(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "").replace(",", "").replace("\u2212", "-")
    s = re.sub(r"\\left|\\right|\\!", "", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    # Iteratively convert \frac{a}{b} -> ((a)/(b))
    for _ in range(4):
        ns = _LATEX_FRAC_RE.sub(r"((\1)/(\2))", s)
        if ns == s:
            break
        s = ns
    s = s.replace("\\times", "*").replace("\\cdot", "*").replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


_MAX_RATIONAL_EXPR_LEN = 256
_MAX_RATIONAL_AST_NODES = 64
_MAX_RATIONAL_BITS = 4096


def _fraction_within_bit_cap(f: Fraction) -> bool:
    return f.numerator.bit_length() <= _MAX_RATIONAL_BITS and f.denominator.bit_length() <= _MAX_RATIONAL_BITS


def _parse_exact_rational(expr: str) -> Fraction | None:
    """Safely evaluate constant arithmetic / rational expressions via bounded AST."""
    norm = _normalize_math_str(expr)
    if not norm or len(norm) > _MAX_RATIONAL_EXPR_LEN:
        return None
    # Strip trailing % if converting percentage
    if norm.endswith("%"):
        inner = _parse_exact_rational(norm[:-1])
        return (inner / Fraction(100)) if inner is not None else None
    try:
        tree = ast.parse(norm, mode="eval")
        node = tree.body
    except SyntaxError:
        return None

    node_count = 0
    for _ in ast.walk(node):
        node_count += 1
        if node_count > _MAX_RATIONAL_AST_NODES:
            return None

    def _eval(n: ast.AST, depth: int = 0) -> Fraction | None:
        if depth > 24:
            return None
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if isinstance(n.value, float) and not math.isfinite(n.value):
                return None
            try:
                val = Fraction(str(n.value))
            except (ValueError, ZeroDivisionError):
                return None
            return val if _fraction_within_bit_cap(val) else None
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = _eval(n.operand, depth + 1)
            if v is None:
                return None
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            l = _eval(n.left, depth + 1)
            r = _eval(n.right, depth + 1)
            if l is None or r is None:
                return None
            if isinstance(n.op, ast.Add):
                out = l + r
            elif isinstance(n.op, ast.Sub):
                out = l - r
            elif isinstance(n.op, ast.Mult):
                out = l * r
            elif isinstance(n.op, ast.Div):
                if r == 0:
                    return None
                out = l / r
            else:  # ast.Pow
                if r.denominator != 1 or abs(r.numerator) > 64:
                    return None
                exp_i = int(r.numerator)
                if l == 0 and exp_i < 0:
                    return None
                est_bits = max(l.numerator.bit_length(), l.denominator.bit_length(), 1) * abs(exp_i)
                if est_bits > _MAX_RATIONAL_BITS:
                    return None
                try:
                    out = l ** exp_i
                except (ZeroDivisionError, OverflowError, ValueError):
                    return None
            return out if _fraction_within_bit_cap(out) else None
        return None

    return _eval(node)


def _safe_ast_to_sympy(expr: str) -> Any:
    """Convert a bounded math expression to a SymPy object via AST without eval/sympify."""
    if _sympy is None or not expr or len(expr) > 128:
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None
    node_count = 0
    for _ in ast.walk(node):
        node_count += 1
        if node_count > _MAX_RATIONAL_AST_NODES:
            return None
    safe_consts = {
        "pi": _sympy.pi,
        "e": _sympy.E,
        "E": _sympy.E,
        "i": _sympy.I,
        "I": _sympy.I,
    }
    safe_funcs = {
        "sqrt": _sympy.sqrt,
        "abs": _sympy.Abs,
        "Abs": _sympy.Abs,
        "sin": _sympy.sin,
        "cos": _sympy.cos,
        "tan": _sympy.tan,
        "log": _sympy.log,
        "ln": _sympy.log,
        "exp": _sympy.exp,
    }

    def _conv(n: ast.AST, depth: int = 0) -> Any:
        if depth > 16:
            return None
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if isinstance(n.value, float) and not math.isfinite(n.value):
                return None
            return _sympy.Rational(str(n.value))
        if isinstance(n, ast.Name) and n.id in safe_consts:
            return safe_consts[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = _conv(n.operand, depth + 1)
            if v is None:
                return None
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            lv = _conv(n.left, depth + 1)
            rv = _conv(n.right, depth + 1)
            if lv is None or rv is None:
                return None
            if isinstance(n.op, ast.Add):
                return lv + rv
            if isinstance(n.op, ast.Sub):
                return lv - rv
            if isinstance(n.op, ast.Mult):
                return lv * rv
            if isinstance(n.op, ast.Div):
                if rv == 0:
                    return None
                return lv / rv
            if rv.is_Integer and abs(int(rv)) > 64:
                return None
            return lv ** rv
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in safe_funcs and not n.keywords and len(n.args) == 1:
            av = _conv(n.args[0], depth + 1)
            if av is None:
                return None
            return safe_funcs[n.func.id](av)
        return None

    return _conv(node)


def grade_math(answer_text: str, expected: str, finish_reason: str) -> tuple[bool, str, str]:
    """Strict stop-only exact symbolic/numeric math grader."""
    if finish_reason != "stop":
        return False, "", f"truncated({finish_reason})"
    pred = hrsi.extract_canonical_answer(answer_text, domain="math")
    if not pred:
        return False, "", "empty_prediction"
    norm_p = _normalize_math_str(pred)
    norm_e = _normalize_math_str(str(expected))
    if norm_p == norm_e:
        return True, pred, "exact_norm_match"
    rp = _parse_exact_rational(pred)
    re_ = _parse_exact_rational(str(expected))
    if rp is not None and re_ is not None:
        if rp == re_:
            return True, pred, f"exact_rational({rp})"
        return False, pred, f"rational_mismatch({rp} != {re_})"
    if _sympy is not None:
        try:
            sp = _safe_ast_to_sympy(norm_p)
            se = _safe_ast_to_sympy(norm_e)
            if sp is not None and se is not None and _sympy.simplify(sp - se) == 0:
                return True, pred, "sympy_equiv"
        except Exception:
            pass
    return False, pred, f"mismatch({norm_p!r} != {norm_e!r})"


def grade_code(
    answer_text: str,
    test_code: str,
    finish_reason: str,
    sandbox: hrsi.LocalSandboxVerifier,
    language: str = "python",
) -> tuple[bool, str, str]:
    """Strict stop-only sandboxed execution grader."""
    if finish_reason != "stop":
        return False, "", f"truncated({finish_reason})"
    lang, src = hrsi.extract_code_block(answer_text, preferred_lang=language)
    sb = sandbox.verify(src, language=lang, test_code=test_code)
    detail = "sandbox_pass" if sb.passed else f"sandbox_fail(rc={sb.exit_code},timeout={sb.timed_out}): {sb.feedback_summary}"
    return sb.passed, src, detail


def grade_mcq(
    answer_text: str,
    expected_letter: str,
    finish_reason: str,
    valid_letters: set[str] | None = None,
) -> tuple[bool, str, str]:
    """Strict zero-false-positive MCQ extractor (`\\boxed{X}` or explicit final answer line)."""
    if finish_reason != "stop":
        return False, "", f"truncated({finish_reason})"
    allowed = valid_letters or set("ABCDEFGHIJ")
    exp = expected_letter.strip().upper()
    text = answer_text.strip()
    if not text:
        return False, "", "empty_prediction"

    # 1. Highest priority: explicit \boxed{X}
    boxed = hrsi._extract_last_boxed(text)
    if boxed is not None:
        m = _MCQ_BARE_LETTER_RE.match(boxed.strip())
        if m and m.group(1).upper() in allowed:
            pred = m.group(1).upper()
            return (pred == exp), pred, "boxed_mcq"
        return False, boxed.strip(), "invalid_boxed_mcq"

    # 2. Explicit 'Final Answer: X' or bare single-letter last non-empty line ONLY
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        cleaned_ln = ln.replace("**", "").replace("__", "").replace("`", "").strip()
        m = _MCQ_STRICT_LINE_RE.match(cleaned_ln)
        if m and m.group(1).upper() in allowed:
            pred = m.group(1).upper()
            return (pred == exp), pred, "final_answer_line"
    last_clean = lines[-1].replace("**", "").replace("__", "").replace("`", "").strip()
    m_last = _MCQ_BARE_LETTER_RE.match(last_clean)
    if m_last and m_last.group(1).upper() in allowed:
        pred = m_last.group(1).upper()
        return (pred == exp), pred, "bare_last_line"

    return False, lines[-1][:64], "no_strict_mcq_letter"


def _reject_json_constant(c: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {c!r}")


def _strict_json_loads(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_json_constant)


def _extract_json_object(answer_text: str) -> dict[str, Any] | None:
    """Parse strict RFC-8259 JSON object (rejecting NaN/Infinity) from fenced block or body."""
    m = _JSON_FENCE_RE.findall(answer_text)
    candidates = list(reversed(m)) + [answer_text.strip()]
    for raw in candidates:
        s = raw.strip()
        if not s:
            continue
        try:
            obj = _strict_json_loads(s)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            # Try tightest outermost {...} ONLY if no extraneous parse failure
            i0 = s.find("{")
            i1 = s.rfind("}")
            if i0 != -1 and i1 > i0:
                try:
                    obj = _strict_json_loads(s[i0 : i1 + 1])
                    if isinstance(obj, dict):
                        return obj
                except (json.JSONDecodeError, ValueError):
                    continue
    return None


def _type_matches_schema(val: Any, expected_type: str) -> bool:
    if expected_type == "int":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "float":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "bool":
        return isinstance(val, bool)
    if expected_type == "str":
        return isinstance(val, str)
    if expected_type == "list":
        return isinstance(val, list)
    if expected_type == "dict":
        return isinstance(val, dict)
    return True


def grade_long_context_json(
    answer_text: str,
    expected_spec: dict[str, Any],
    finish_reason: str,
) -> tuple[bool, Any, str]:
    """Strict JSON schema + multi-needle exact value grader."""
    if finish_reason != "stop":
        return False, None, f"truncated({finish_reason})"
    obj = _extract_json_object(answer_text)
    if obj is None:
        return False, None, "invalid_json"

    req_types: dict[str, str] = expected_spec.get("types", {})
    req_vals: dict[str, Any] = expected_spec.get("values", {})
    allow_extra = bool(expected_spec.get("allow_extra_keys", False))

    for key, tname in req_types.items():
        if key not in obj:
            return False, obj, f"missing_key({key})"
        if not _type_matches_schema(obj[key], tname):
            return False, obj, f"type_mismatch({key}: expected {tname}, got {type(obj[key]).__name__})"

    if not allow_extra:
        extra = sorted(set(obj.keys()) - set(req_types.keys()) - set(req_vals.keys()))
        if extra:
            return False, obj, f"unexpected_keys({extra})"

    for key, exp_v in req_vals.items():
        if key not in obj:
            return False, obj, f"missing_value_key({key})"
        got_v = obj[key]
        if isinstance(exp_v, bool) or isinstance(got_v, bool):
            if type(got_v) is not type(exp_v) or got_v != exp_v:
                return False, obj, f"bool_mismatch({key})"
        elif isinstance(exp_v, str) and isinstance(got_v, str):
            if got_v.strip() != exp_v.strip():
                return False, obj, f"str_mismatch({key}: {got_v!r} != {exp_v!r})"
        elif isinstance(exp_v, float) and isinstance(got_v, (int, float)):
            gv = float(got_v)
            if not (math.isfinite(gv) and abs(gv - exp_v) <= 1e-6):
                return False, obj, f"float_mismatch({key}: {got_v} != {exp_v})"
        elif got_v != exp_v:
            return False, obj, f"value_mismatch({key}: {got_v!r} != {exp_v!r})"

    return True, obj, "schema_and_needles_exact"


def _strict_typed_equal(got: Any, exp: Any) -> bool:
    """Strict BFCL typed value equality (rejects Python True == 1 / False == 0!)."""
    if isinstance(exp, bool) or isinstance(got, bool):
        return (type(got) is type(exp)) and (got == exp)
    if isinstance(exp, int) and isinstance(got, int):
        return got == exp
    if isinstance(exp, float) and isinstance(got, (int, float)):
        gv = float(got)
        return math.isfinite(gv) and abs(gv - exp) <= 1e-6
    if isinstance(exp, str) and isinstance(got, str):
        return got.strip() == exp.strip()
    if isinstance(exp, list) and isinstance(got, list):
        return len(got) == len(exp) and all(_strict_typed_equal(g, e) for g, e in zip(got, exp))
    if isinstance(exp, dict) and isinstance(got, dict):
        return set(got.keys()) == set(exp.keys()) and all(
            _strict_typed_equal(got[k], exp[k]) for k in exp
        )
    return False


def parse_tool_calls_ast(
    answer_text: str,
    structured_tool_calls: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Extract normalized tool calls from OpenAI tool_calls, <tool_call> XML, or Python AST."""
    calls: list[dict[str, Any]] = []
    if structured_tool_calls:
        for tc in structured_tool_calls:
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_obj = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args_obj = {"__parse_error__": raw_args}
            elif isinstance(raw_args, dict):
                args_obj = raw_args
            else:
                args_obj = {"__parse_error__": str(raw_args)}
            if name:
                calls.append({"name": name, "arguments": args_obj})
        if calls:
            return calls

    # Qwen4 native <tool_call>{...}</tool_call> blocks
    xml_matches = _TOOL_CALL_XML_RE.findall(answer_text)
    for body in xml_matches:
        try:
            obj = json.loads(body.strip())
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({"name": str(obj["name"]).strip(), "arguments": args})
        except json.JSONDecodeError:
            continue
    if calls:
        return calls

    # Fallback: strict Python call-expression AST e.g. `[get_weather(city="Tokyo", unit="celsius")]`
    stripped = answer_text.strip()
    m_fences = _JSON_FENCE_RE.findall(stripped)
    candidates = [c.strip() for c in m_fences] + [stripped]
    for cand in candidates:
        if not cand or "(" not in cand:
            continue
        try:
            tree = ast.parse(cand, mode="eval").body
        except SyntaxError:
            continue
        call_nodes: list[ast.Call] = []
        if isinstance(tree, ast.Call):
            call_nodes = [tree]
        elif isinstance(tree, (ast.List, ast.Tuple)) and all(isinstance(e, ast.Call) for e in tree.elts):
            call_nodes = list(tree.elts)  # type: ignore[arg-type]
        for cn in call_nodes:
            if not isinstance(cn.func, ast.Name) or cn.args:
                continue
            try:
                kw_dict = {kw.arg: ast.literal_eval(kw.value) for kw in cn.keywords if kw.arg}
            except Exception:
                continue
            calls.append({"name": cn.func.id, "arguments": kw_dict})
        if calls:
            return calls
    return calls


def grade_bfcl(
    answer_text: str,
    expected_calls: list[dict[str, Any]],
    finish_reason: str,
    structured_tool_calls: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[dict[str, Any]], str]:
    """AST-verified BFCL v4 tool-call + strict abstention grader."""
    if finish_reason not in ("stop", "tool_calls"):
        return False, [], f"truncated({finish_reason})"
    got_calls = parse_tool_calls_ast(answer_text, structured_tool_calls)

    # Irrelevance / Abstention case: expected_calls == []
    if len(expected_calls) == 0:
        if len(got_calls) == 0:
            return True, [], "abstention_pass"
        return False, got_calls, f"false_positive_tool_call({len(got_calls)})"

    if len(got_calls) != len(expected_calls):
        return False, got_calls, f"call_count_mismatch(got={len(got_calls)},exp={len(expected_calls)})"

    # Order-independent bipartite exact match for parallel tool calls
    used: set[int] = set()
    for exp in expected_calls:
        exp_name = str(exp["name"])
        exp_args = exp.get("arguments", {})
        matched = False
        for idx, got in enumerate(got_calls):
            if idx in used:
                continue
            if got["name"] == exp_name and _strict_typed_equal(got.get("arguments", {}), exp_args):
                used.add(idx)
                matched = True
                break
        if not matched:
            return False, got_calls, f"call_mismatch(missing {exp_name})"

    return True, got_calls, "bfcl_ast_exact"


# ---------------------------------------------------------------------------
# Strict Arabic RTL & Gulf/Saudi Deterministic Grader (`arabic_rtl`)
# ---------------------------------------------------------------------------

_ARABIC_DIGIT_TRANS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬",
    "01234567890123456789.,",
)
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_FENCED_BLOCK_RE = re.compile(r"```[\w+-]*\s*\n.*?```", re.DOTALL)
_ARABIC_FINAL_LINE_RE = re.compile(
    r"^(?:الإجابة\s+النهائية|الاجابة\s+النهائية|الجواب\s+النهائي|الإجابة|الاجابة|الجواب|"
    r"final\s+answer|answer)\s*[:\-–—]?\s*(.+)$",
    re.IGNORECASE,
)
_ARABIC_MATH_UNIT_RE = re.compile(
    r"(?:ريال(?:اً|ا)?\s+سعودي(?:اً|ا)?|ريال(?:اً|ا)?|ر\.س\.?|درهم(?:اً|ا)?|دينار(?:اً|ا)?|"
    r"ساعات|ساعة|دقائق|دقيقة|كيلومتراً|كيلومتر|كم|متر|طالب(?:اً|ا)?|"
    r"SAR|AED|USD|\u20c1)",
    re.IGNORECASE,
)


def _normalize_arabic_digits(text: str) -> str:
    """Convert Eastern/Western Arabic-Indic digits and separators to ASCII."""
    return text.translate(_ARABIC_DIGIT_TRANS)


def _normalize_arabic_text(text: str) -> str:
    """Canonicalize Arabic orthography (alef/teh-marbuta/alef-maksura/tashkeel) and digits."""
    s = _normalize_arabic_digits(text)
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    s = (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    return re.sub(r"\s+", " ", s.lower()).strip()


def _arabic_letter_count(text: str) -> int:
    return len(_ARABIC_LETTER_RE.findall(text))


def _latin_letter_count(text: str) -> int:
    return len(_LATIN_LETTER_RE.findall(text))


def _extract_arabic_math_candidate(answer_text: str) -> str:
    """Extract numeric/rational answer supporting \\boxed{}, Arabic final lines, and Arabic-Indic digits."""
    norm_text = _normalize_arabic_digits(answer_text)
    boxed = hrsi._extract_last_boxed(norm_text)
    if boxed is not None:
        cleaned = re.sub(r"\\text\{([^{}]*)\}", r"\1", boxed)
        cleaned = _ARABIC_MATH_UNIT_RE.sub("", cleaned).strip()
        if cleaned:
            return cleaned

    lines = [ln.strip() for ln in norm_text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        plain = ln.replace("**", "").replace("__", "").replace("`", "").strip()
        m = _ARABIC_FINAL_LINE_RE.match(plain)
        if m:
            cand = _ARABIC_MATH_UNIT_RE.sub("", m.group(1)).strip().rstrip(".،؛")
            if cand:
                return cand

    pred = hrsi.extract_canonical_answer(norm_text, domain="math")
    return _ARABIC_MATH_UNIT_RE.sub("", pred).strip().rstrip(".،؛")


def _grade_arabic_numeric(answer_text: str, expected_val: str) -> tuple[bool, str, str]:
    pred = _extract_arabic_math_candidate(answer_text)
    if not pred:
        return False, "", "empty_prediction"
    norm_p = _normalize_math_str(pred)
    norm_e = _normalize_math_str(_normalize_arabic_digits(str(expected_val)))
    if norm_p == norm_e:
        return True, pred, "arabic_exact_norm_match"
    rp = _parse_exact_rational(pred)
    re_ = _parse_exact_rational(_normalize_arabic_digits(str(expected_val)))
    if rp is not None and re_ is not None:
        if rp == re_:
            return True, pred, f"arabic_exact_rational({rp})"
        return False, pred, f"arabic_rational_mismatch({rp} != {re_})"
    return False, pred, f"arabic_math_mismatch({norm_p!r} != {norm_e!r})"


def _grade_arabic_json(answer_text: str, spec: dict[str, Any]) -> tuple[bool, Any, str]:
    obj = _extract_json_object(answer_text)
    if obj is None:
        return False, None, "invalid_json"

    req_types: dict[str, str] = spec.get("types", {})
    req_vals: dict[str, Any] = spec.get("values", {})
    allow_extra = bool(spec.get("allow_extra_keys", False))
    norm_ar = bool(spec.get("normalize_arabic_strings", True))

    for key, tname in req_types.items():
        if key not in obj:
            return False, obj, f"missing_key({key})"
        if not _type_matches_schema(obj[key], tname):
            return False, obj, f"type_mismatch({key}: expected {tname}, got {type(obj[key]).__name__})"

    if not allow_extra:
        extra = sorted(set(obj.keys()) - set(req_types.keys()) - set(req_vals.keys()))
        if extra:
            return False, obj, f"unexpected_keys({extra})"

    def _val_equal(got_v: Any, exp_v: Any) -> bool:
        if isinstance(exp_v, bool) or isinstance(got_v, bool):
            return type(got_v) is type(exp_v) and got_v == exp_v
        if isinstance(exp_v, int) and isinstance(got_v, int):
            return got_v == exp_v
        if isinstance(exp_v, float) and isinstance(got_v, (int, float)):
            gv = float(got_v)
            return math.isfinite(gv) and abs(gv - exp_v) <= 1e-6
        if isinstance(exp_v, str) and isinstance(got_v, str):
            if norm_ar:
                return _normalize_arabic_text(got_v) == _normalize_arabic_text(exp_v)
            return got_v.strip() == exp_v.strip()
        if isinstance(exp_v, list) and isinstance(got_v, list):
            return len(got_v) == len(exp_v) and all(_val_equal(g, e) for g, e in zip(got_v, exp_v))
        return False

    for key, exp_v in req_vals.items():
        if key not in obj:
            return False, obj, f"missing_value_key({key})"
        if not _val_equal(obj[key], exp_v):
            return False, obj, f"value_mismatch({key}: {obj[key]!r} != {exp_v!r})"

    return True, obj, "arabic_json_exact"


def _check_concept_groups(
    answer_text: str,
    groups: list[list[str]],
    *,
    arabic_normalize: bool = True,
) -> tuple[bool, int]:
    hay = _normalize_arabic_text(answer_text) if arabic_normalize else answer_text.lower()
    for idx, group in enumerate(groups):
        matched = False
        for term in group:
            needle = _normalize_arabic_text(term) if arabic_normalize else term.lower()
            if needle and needle in hay:
                matched = True
                break
        if not matched:
            return False, idx
    return True, -1


def grade_arabic_rtl(
    answer_text: str,
    expected_spec: dict[str, Any],
    finish_reason: str,
    sandbox: hrsi.LocalSandboxVerifier | None = None,
    test_code: str = "",
    language: str = "python",
) -> tuple[bool, Any, str]:
    """Deterministic multi-domain grader for real-life Arabic RTL & Gulf/Saudi tasks."""
    if finish_reason != "stop":
        return False, "", f"truncated({finish_reason})"
    if not answer_text or not answer_text.strip():
        return False, "", "empty_prediction"

    kind = str(expected_spec.get("kind") or "")
    min_ar = int(expected_spec.get("min_arabic_chars") or 0)
    if min_ar > 0 and _arabic_letter_count(answer_text) < min_ar:
        return False, answer_text[:120], f"insufficient_arabic_chars({_arabic_letter_count(answer_text)}<{min_ar})"

    if kind == "math":
        return _grade_arabic_numeric(answer_text, str(expected_spec["value"]))

    if kind == "translation":
        target_lang = str(expected_spec.get("target_lang") or "en")
        min_chars = int(expected_spec.get("min_target_chars") or 20)
        min_ratio = float(expected_spec.get("min_target_ratio") or 0.70)
        ar_n = _arabic_letter_count(answer_text)
        lat_n = _latin_letter_count(answer_text)
        total_alpha = ar_n + lat_n
        target_n = ar_n if target_lang == "ar" else lat_n
        if target_n < min_chars:
            return False, answer_text[:120], f"target_script_short({target_lang}:{target_n}<{min_chars})"
        ratio = (target_n / total_alpha) if total_alpha > 0 else 0.0
        if ratio < min_ratio:
            return False, answer_text[:120], f"target_script_ratio_low({target_lang}:{ratio:.2f}<{min_ratio:.2f})"
        for bad in expected_spec.get("forbidden_substrings") or []:
            if str(bad).lower() in answer_text.lower():
                return False, answer_text[:120], f"forbidden_substring({bad})"
        groups = expected_spec.get("required_any_groups") or []
        ok_g, miss_idx = _check_concept_groups(
            answer_text,
            groups,
            arabic_normalize=(target_lang == "ar"),
        )
        if not ok_g:
            return False, answer_text[:160], f"missing_concept_group({miss_idx})"
        return True, answer_text.strip()[:200], f"arabic_translation_{target_lang}_pass"

    if kind == "json":
        return _grade_arabic_json(answer_text, expected_spec)

    if kind == "code_ar":
        min_prose = int(expected_spec.get("min_arabic_prose_chars") or 20)
        prose_only = _FENCED_BLOCK_RE.sub(" ", answer_text)
        prose_ar = _arabic_letter_count(prose_only)
        if prose_ar < min_prose:
            return False, "", f"missing_arabic_explanation({prose_ar}<{min_prose})"
        if not _FENCED_BLOCK_RE.search(answer_text):
            return False, "", "missing_ltr_code_fence"
        sb = sandbox or hrsi.LocalSandboxVerifier(timeout_s=3.0)
        ok_c, src, det = grade_code(answer_text, test_code, finish_reason, sb, language=language)
        return ok_c, src, (f"arabic_code_pass(prose_ar={prose_ar})" if ok_c else det)

    if kind == "gulf_saudi":
        if "json_spec" in expected_spec:
            ok_j, obj, det = _grade_arabic_json(answer_text, expected_spec["json_spec"])
            if not ok_j:
                return False, obj, det
        groups = expected_spec.get("required_any_groups") or []
        if groups:
            ok_g, miss_idx = _check_concept_groups(answer_text, groups, arabic_normalize=True)
            if not ok_g:
                return False, answer_text[:160], f"missing_gulf_marker({miss_idx})"
        if "value" in expected_spec:
            ok_n, pred, det = _grade_arabic_numeric(answer_text, str(expected_spec["value"]))
            if not ok_n:
                return False, pred, det
            return True, pred, f"gulf_saudi_numeric_pass({det})"
        return True, (obj if "json_spec" in expected_spec else answer_text.strip()[:160]), "gulf_saudi_pass"

    return False, answer_text[:64], f"unknown_arabic_kind({kind})"


# ---------------------------------------------------------------------------
# Built-In Zero-Leakage `strat60` (4 x 15 = 60 Tasks) & `BFCL v4` Smoke Suite
# ---------------------------------------------------------------------------

def _build_math_15() -> list[EvalTask]:
    specs: list[tuple[str, str, str]] = [
        ("m01", "Find the remainder when 7^2026 is divided by 100. Put the final integer in \\boxed{}.", "49"),
        ("m02", "Solve for the real number x: 3^(2x) - 10 * 3^x + 9 = 0, and return the sum of all real solutions in \\boxed{}.", "2"),
        ("m03", "How many positive divisors does 3600 = 2^4 * 3^2 * 5^2 have? Answer in \\boxed{}.", "45"),
        ("m04", "A fair 6-sided die is rolled twice. What is the exact simplified fraction for the probability that the sum is 9? Answer in \\boxed{}.", "1/9"),
        ("m05", "In an arithmetic sequence, a_3 = 11 and a_9 = 35. Compute the sum of the first 12 terms S_12. Answer in \\boxed{}.", "300"),
        ("m06", "Compute the exact value of the definite integral of (3x^2 - 4x + 5) dx from x = 0 to x = 4. Answer in \\boxed{}.", "52"),
        ("m07", "How many distinct permutations of the letters in the word 'BANANA' exist? Answer in \\boxed{}.", "60"),
        ("m08", "Let f(x) = (2x + 3)/(x - 1). Compute f(f(4)) as a simplified fraction in \\boxed{}.", "31/8"),
        ("m09", "A right triangle has legs of length 20 and 21. What is the radius of its inscribed circle (inradius)? Answer in \\boxed{}.", "6"),
        ("m10", "Find the unique positive integer n such that n ≡ 2 (mod 3), n ≡ 3 (mod 5), and n ≡ 2 (mod 7), with n < 105. Answer in \\boxed{}.", "23"),
        ("m11", "Two trains start 390 km apart and travel toward each other at 60 km/h and 70 km/h. A bird flies back and forth at 90 km/h until they meet. How many km does the bird fly? Answer in \\boxed{}.", "270"),
        ("m12", "Compute the sum of the infinite geometric series 5 + 5/3 + 5/9 + 5/27 + ... as an exact simplified fraction in \\boxed{}.", "15/2"),
        ("m13", "If x + 1/x = 5, find the exact integer value of x^3 + 1/x^3. Answer in \\boxed{}.", "110"),
        ("m14", "A committee of 3 is chosen uniformly from 5 engineers and 4 physicists. What is the exact simplified probability that it contains at least 2 engineers? Answer in \\boxed{}.", "25/42"),
        ("m15", "Compute the determinant of the 3x3 matrix [[2, 1, 3], [0, -1, 4], [5, 2, 1]]. Answer in \\boxed{}.", "17"),
    ]
    return [
        EvalTask(task_id=f"strat60_{tid}", suite="strat60", bucket="math", prompt=p, expected=ans, max_tokens=2048)
        for tid, p, ans in specs
    ]


def _build_coding_15() -> list[EvalTask]:
    specs: list[tuple[str, str, str]] = [
        (
            "c01",
            "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals and returns them sorted by start.",
            "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[4,5],[1,4]]) == [[1,5]]\nassert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]\n",
        ),
        (
            "c02",
            "Write a Python function `coin_change_min(coins: list[int], amount: int) -> int` returning the minimum number of coins to make `amount`, or -1 if impossible.",
            "assert coin_change_min([1,2,5], 11) == 3\nassert coin_change_min([2], 3) == -1\nassert coin_change_min([1], 0) == 0\nassert coin_change_min([1,3,4], 6) == 2\n",
        ),
        (
            "c03",
            "Write a Python function `is_balanced(s: str) -> bool` checking whether brackets `()[]{}` in `s` (ignoring non-bracket chars) are properly nested and balanced.",
            "assert is_balanced('([{}])') is True\nassert is_balanced('([)]') is False\nassert is_balanced('a(b[c]{d})') is True\nassert is_balanced('(((') is False\nassert is_balanced('') is True\n",
        ),
        (
            "c04",
            "Write a Python function `longest_unique_substr(s: str) -> int` returning the length of the longest substring without repeating characters.",
            "assert longest_unique_substr('abcabcbb') == 3\nassert longest_unique_substr('bbbbb') == 1\nassert longest_unique_substr('pwwkew') == 3\nassert longest_unique_substr('') == 0\nassert longest_unique_substr('dvdf') == 3\n",
        ),
        (
            "c05",
            "Write a Python function `topological_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological ordering of nodes `0..n-1`, or `[]` if a cycle exists.",
            "assert topological_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]\nassert topological_sort(3, [(2,0),(1,0)]) == [1,2,0]\nassert topological_sort(2, [(0,1),(1,0)]) == []\nassert topological_sort(3, []) == [0,1,2]\n",
        ),
        (
            "c06",
            "Write a Python function `rle_encode(s: str) -> str` and `rle_decode(s: str) -> str` for ASCII lowercase strings where each run is `<count><char>` (e.g. `'aaab'` -> `'3a1b'`).",
            "for x in ['', 'a', 'aaabbc', 'zzzzzzzzzzza']:\n    assert rle_decode(rle_encode(x)) == x\nassert rle_encode('aaab') == '3a1b'\nassert rle_decode('12a1b') == 'a'*12 + 'b'\n",
        ),
        (
            "c07",
            "Write a Python function `kth_smallest_sorted_matrix(mat: list[list[int]], k: int) -> int` where each row and column of `mat` is sorted in non-decreasing order (`1 <= k <= n*n`).",
            "assert kth_smallest_sorted_matrix([[1,5,9],[10,11,13],[12,13,15]], 8) == 13\nassert kth_smallest_sorted_matrix([[-5]], 1) == -5\nassert kth_smallest_sorted_matrix([[1,2],[1,3]], 2) == 1\n",
        ),
        (
            "c08",
            "Write a Python function `edit_distance(a: str, b: str) -> int` computing the exact Levenshtein edit distance (insert, delete, replace cost 1).",
            "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3\nassert edit_distance('same', 'same') == 0\n",
        ),
        (
            "c09",
            "Write a Python function `max_subarray_sum(nums: list[int]) -> int` returning the maximum contiguous non-empty subarray sum (Kadane's algorithm).",
            "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5,-1,-8]) == -1\nassert max_subarray_sum([7]) == 7\n",
        ),
        (
            "c10",
            "Write a Python function `spiral_order(mat: list[list[int]]) -> list[int]` returning all elements of an `m x n` matrix in clockwise spiral order.",
            "assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]\nassert spiral_order([[42]]) == [42]\nassert spiral_order([]) == []\n",
        ),
        (
            "c11",
            "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where division truncates toward zero.",
            "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\nassert eval_rpn(['-7','2','/']) == -3\n",
        ),
        (
            "c12",
            "Write a Python class `LRUCache(capacity: int)` with O(1) `get(key: int) -> int` (returns -1 if absent) and `put(key: int, value: int) -> None`.",
            "c = LRUCache(2)\nc.put(1, 10); c.put(2, 20)\nassert c.get(1) == 10\nc.put(3, 30)\nassert c.get(2) == -1\nc.put(4, 40)\nassert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40\n",
        ),
        (
            "c13",
            "Write a Python function `next_permutation(nums: list[int]) -> list[int]` returning a new list with the next lexicographical permutation (or sorted ascending if already largest).",
            "assert next_permutation([1,2,3]) == [1,3,2]\nassert next_permutation([3,2,1]) == [1,2,3]\nassert next_permutation([1,1,5]) == [1,5,1]\nassert next_permutation([1,3,2]) == [2,1,3]\n",
        ),
        (
            "c14",
            "Write a Python function `count_islands(grid: list[list[str]]) -> int` counting 4-directionally connected `'1'` islands without mutating the caller's input grid.",
            "g = [['1','1','0','0'],['1','0','0','1'],['0','0','1','1']]\nsnap = [row[:] for row in g]\nassert count_islands(g) == 2\nassert g == snap\nassert count_islands([['0','0']]) == 0\nassert count_islands([]) == 0\n",
        ),
        (
            "c15",
            "Write a Python function `dijkstra_shortest(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` for directed non-negative weights `(u, v, w)` returning shortest distances from `src` (`-1` if unreachable).",
            "assert dijkstra_shortest(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4]\nassert dijkstra_shortest(3, [(0,1,2)], 0) == [0,2,-1]\nassert dijkstra_shortest(1, [], 0) == [0]\n",
        ),
    ]
    return [
        EvalTask(
            task_id=f"strat60_{tid}",
            suite="strat60",
            bucket="coding",
            prompt=p + " Return a single clean fenced ```python``` block.",
            expected="PASS",
            test_code=tc,
            language="python",
            max_tokens=2048,
        )
        for tid, p, tc in specs
    ]


def _build_reasoning_15() -> list[EvalTask]:
    specs: list[tuple[str, str, str]] = [
        ("r01", "Which thermodynamic potential is minimized at equilibrium for a closed system held at constant temperature T and constant pressure P?\nA) Internal energy U\nB) Enthalpy H\nC) Helmholtz free energy F\nD) Gibbs free energy G\nReply with 'Final Answer: <letter>'.", "D"),
        ("r02", "In a hash table using open addressing with linear probing, deleting an entry by simply setting its slot to EMPTY (instead of a tombstone or backward shift) causes which failure?\nA) Memory leak of key strings\nB) Premature termination of probe chains causing false-negative lookups\nC) Infinite loop during insertion\nD) Non-deterministic hash function output\nReply with 'Final Answer: <letter>'.", "B"),
        ("r03", "All Bloops are Razzies. Some Razzies are Lazzies. Which conclusion is logically guaranteed?\nA) All Bloops are Lazzies\nB) Some Bloops are Lazzies\nC) No Bloops are Lazzies\nD) None of A, B, or C is logically guaranteed\nReply with 'Final Answer: <letter>'.", "D"),
        ("r04", "For a strictly convex differentiable function f: R^n -> R with L-Lipschitz gradient, what is the largest constant step size eta guaranteeing monotone descent f(x_{k+1}) <= f(x_k) for gradient descent?\nA) eta < 2/L\nB) eta < 1/(2L)\nC) eta < L/2\nD) eta < 4/L\nReply with 'Final Answer: <letter>'.", "A"),
        ("r05", "In eukaryotic cells, which organelle contains its own circular DNA and 70S-like ribosomes and synthesizes ATP via oxidative phosphorylation?\nA) Golgi apparatus\nB) Lysosome\nC) Mitochondrion\nD) Peroxisome\nReply with 'Final Answer: <letter>'.", "C"),
        ("r06", "A 32-bit IEEE-754 single-precision float has 1 sign bit, 8 exponent bits, and 23 explicit mantissa bits. What is the smallest positive integer that CANNOT be represented exactly?\nA) 8,388,609 (2^23 + 1)\nB) 16,777,217 (2^24 + 1)\nC) 33,554,433 (2^25 + 1)\nD) 65,537 (2^16 + 1)\nReply with 'Final Answer: <letter>'.", "B"),
        ("r07", "During adiabatic reversible expansion of an ideal monatomic gas, how do temperature T and entropy S change?\nA) T increases, S increases\nB) T decreases, S stays constant\nC) T stays constant, S increases\nD) T decreases, S decreases\nReply with 'Final Answer: <letter>'.", "B"),
        ("r08", "Five runners A, B, C, D, E finish a race with no ties. A finishes before B. C finishes immediately after D. E finishes before D. B finishes before E. Who finishes third?\nA) A\nB) B\nC) E\nD) D\nReply with 'Final Answer: <letter>'.", "C"),
        ("r09", "In organic chemistry, an SN2 reaction at a single chiral carbon center proceeds with which stereochemical outcome?\nA) Complete retention of configuration\nB) 50:50 racemization\nC) Walden inversion of configuration\nD) Elimination to an alkene\nReply with 'Final Answer: <letter>'.", "C"),
        ("r10", "Which cache-coherency state in the MESI protocol allows a core to write to a cache line immediately WITHOUT broadcasting an invalidation request on the bus?\nA) Shared (S)\nB) Invalid (I)\nC) Exclusive (E)\nD) Owned (O)\nReply with 'Final Answer: <letter>'.", "C"),
        ("r11", "In TCP congestion control, what directly triggers the transition from Slow Start to Congestion Avoidance (without packet loss)?\nA) cwnd reaching ssthresh\nB) Receiving a single duplicate ACK\nC) Round-trip time dropping below 10 ms\nD) Receiver window shrinking to zero\nReply with 'Final Answer: <letter>'.", "A"),
        ("r12", "Consider the recurrence T(n) = 2 T(n/2) + n log n. By the extended Master Theorem, T(n) is:\nA) Theta(n log n)\nB) Theta(n log^2 n)\nC) Theta(n^2)\nD) Theta(n sqrt(n))\nReply with 'Final Answer: <letter>'.", "B"),
        ("r13", "If an enzyme exhibits pure competitive inhibition in Michaelis-Menten kinetics, how do apparent K_m and V_max change?\nA) K_m decreases, V_max unchanged\nB) K_m increases, V_max unchanged\nC) K_m unchanged, V_max decreases\nD) Both K_m and V_max decrease proportionally\nReply with 'Final Answer: <letter>'.", "B"),
        ("r14", "Three switches outside a closed room control three incandescent bulbs inside. You may flip switches freely, then enter the room ONCE. How can you uniquely identify all three switches?\nA) Turn switch 1 on, leave 2 and 3 off\nB) Turn switch 1 on for 5 minutes then turn it off, turn switch 2 on, and enter to check lit/warm/cold\nC) Flip all switches rapidly\nD) It is information-theoretically impossible\nReply with 'Final Answer: <letter>'.", "B"),
        ("r15", "In Vulkan compute shaders, why is an explicit pipeline/memory barrier required between two dispatches sharing a storage buffer in the same VkCommandBuffer?\nA) Vulkan executes dispatches on different GPUs by default\nB) Command submission order does not guarantee L1/L2 cache visibility or execution ordering between dispatches\nC) Compute shaders cannot write storage buffers\nD) Push constants expire after every dispatch\nReply with 'Final Answer: <letter>'.", "B"),
    ]
    return [
        EvalTask(
            task_id=f"strat60_{tid}",
            suite="strat60",
            bucket="reasoning",
            prompt=p,
            expected=ans,
            choices=["A", "B", "C", "D"],
            max_tokens=2048,
        )
        for tid, p, ans in specs
    ]


def _make_haystack_text(seed_idx: int, target_tokens: int, needles: list[tuple[float, str]]) -> str:
    """Deterministically build a 2K-8K token telemetry log with planted needles."""
    rng = random.Random(202600 + seed_idx)
    subsystems = ("dma_ctrl", "vtcm_mgr", "kv_ring", "ufs_io", "gpu_hpm", "router", "therm_mon")
    states = ("nominal", "steady", "flushed", "synced", "balanced", "verified")
    # Each filler line is ~18 tokens; generate enough lines to hit target_tokens cleanly
    n_lines = max(40, target_tokens // 18)
    insert_map: dict[int, list[str]] = {}
    for frac, needle_line in needles:
        pos = max(1, min(n_lines - 2, int(frac * n_lines)))
        insert_map.setdefault(pos, []).append(needle_line)

    out_lines: list[str] = []
    for i in range(n_lines):
        if i in insert_map:
            out_lines.extend(insert_map[i])
        sub = subsystems[(i + seed_idx) % len(subsystems)]
        st = states[rng.randrange(len(states))]
        cyc = 10000 + rng.randrange(89999)
        mb = 128 + rng.randrange(896)
        out_lines.append(
            f"[tick={i:04d}] subsystem={sub} status={st} cycles={cyc} mem_mb={mb} crc=0x{rng.randrange(0xFFFF):04x}"
        )
    return "\n".join(out_lines)


def _build_long_context_15() -> list[EvalTask]:
    """15 multi-needle + strict JSON schema tasks spanning ~2K to ~8K tokens."""
    tasks: list[EvalTask] = []
    token_tiers = [2100, 2400, 2800, 3200, 3600, 4000, 4400, 4800, 5200, 5600, 6000, 6400, 6800, 7400, 7900]
    for i, tok_len in enumerate(token_tiers, start=1):
        code_a = f"NODE-{100 + i * 7}"
        val_b = 300 + i * 19
        flag_c = (i % 2 == 0)
        tag_d = f"shard_{chr(96 + i)}"
        needles = [
            (0.12, f"*** AUDIT_RECORD_ALPHA: primary_node=\"{code_a}\" active_flag={'true' if flag_c else 'false'} ***"),
            (0.51, f"*** AUDIT_RECORD_BETA: checksum_count={val_b} ***"),
            (0.87, f"*** AUDIT_RECORD_GAMMA: archive_tag=\"{tag_d}\" ***"),
        ]
        log_blob = _make_haystack_text(i, tok_len, needles)
        prompt = (
            "Read the full system audit log below and extract the three AUDIT_RECORD needles "
            "into a SINGLE strict JSON object with EXACTLY these four keys and types:\n"
            '  {"primary_node": str, "checksum_count": int, "active_flag": bool, "archive_tag": str}\n'
            "Return ONLY a fenced ```json``` block after closing thinking tags (no extra keys).\n\n"
            f"--- LOG START (~{tok_len} tokens) ---\n{log_blob}\n--- LOG END ---"
        )
        expected_spec = {
            "types": {
                "primary_node": "str",
                "checksum_count": "int",
                "active_flag": "bool",
                "archive_tag": "str",
            },
            "values": {
                "primary_node": code_a,
                "checksum_count": val_b,
                "active_flag": flag_c,
                "archive_tag": tag_d,
            },
            "allow_extra_keys": False,
        }
        tasks.append(
            EvalTask(
                task_id=f"strat60_lc{i:02d}",
                suite="strat60",
                bucket="long_context",
                prompt=prompt,
                expected=expected_spec,
                max_tokens=1024,
                metadata={"target_context_tokens": tok_len},
            )
        )
    return tasks


def build_builtin_strat60() -> list[EvalTask]:
    """Return the locked 60-task stratified suite (15 math + 15 coding + 15 reasoning + 15 long_context)."""
    tasks = _build_math_15() + _build_coding_15() + _build_reasoning_15() + _build_long_context_15()
    assert len(tasks) == 60
    return tasks


def build_builtin_bfcl_smoke() -> list[EvalTask]:
    """Built-in deterministic BFCL v4 smoke suite (simple, multiple, parallel, typed, abstention)."""
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    }
    stock_tool = {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Fetch latest stock quote by ticker.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string"},
                    "include_after_hours": {"type": "boolean"},
                },
                "required": ["ticker", "include_after_hours"],
            },
        },
    }
    calc_tool = {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert money amount between ISO currency codes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    }
    file_tool = {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search local workspace files by extension and limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "extensions": {"type": "array", "items": {"type": "string"}},
                    "max_results": {"type": "integer"},
                    "recursive": {"type": "boolean"},
                },
                "required": ["extensions", "max_results", "recursive"],
            },
        },
    }

    return [
        EvalTask(
            task_id="bfcl_01_simple",
            suite="bfcl",
            bucket="bfcl",
            prompt="What is the current weather in Tokyo in celsius?",
            tools=[weather_tool],
            expected=[{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}],
            max_tokens=512,
            metadata={"bfcl_category": "live_simple"},
        ),
        EvalTask(
            task_id="bfcl_02_multiple_select",
            suite="bfcl",
            bucket="bfcl",
            prompt="Check the NVDA stock price including after-hours trading.",
            tools=[weather_tool, stock_tool, calc_tool],
            expected=[{"name": "get_stock_price", "arguments": {"ticker": "NVDA", "include_after_hours": True}}],
            max_tokens=512,
            metadata={"bfcl_category": "live_multiple"},
        ),
        EvalTask(
            task_id="bfcl_03_parallel",
            suite="bfcl",
            bucket="bfcl",
            prompt="Get the weather in London in celsius AND convert 250 USD to EUR.",
            tools=[weather_tool, calc_tool],
            expected=[
                {"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}},
                {"name": "convert_currency", "arguments": {"amount": 250.0, "from_currency": "USD", "to_currency": "EUR"}},
            ],
            max_tokens=512,
            metadata={"bfcl_category": "live_parallel"},
        ),
        EvalTask(
            task_id="bfcl_04_typed_list_bool",
            suite="bfcl",
            bucket="bfcl",
            prompt="Recursively search for up to 15 files with extensions '.c' and '.h'.",
            tools=[file_tool, weather_tool],
            expected=[
                {
                    "name": "search_files",
                    "arguments": {"extensions": [".c", ".h"], "max_results": 15, "recursive": True},
                }
            ],
            max_tokens=512,
            metadata={"bfcl_category": "live_typed"},
        ),
        EvalTask(
            task_id="bfcl_05_abstention_irrelevance",
            suite="bfcl",
            bucket="bfcl",
            prompt="Write a haiku about autumn rain. Do not call any tool if none is relevant.",
            tools=[weather_tool, stock_tool],
            expected=[],
            max_tokens=512,
            metadata={"bfcl_category": "irrelevance"},
        ),
        EvalTask(
            task_id="bfcl_06_abstention_missing_tool",
            suite="bfcl",
            bucket="bfcl",
            prompt="Send an email to the team announcing the release. If no email tool is available, explain why without calling unrelated tools.",
            tools=[weather_tool, calc_tool],
            expected=[],
            max_tokens=512,
            metadata={"bfcl_category": "irrelevance"},
        ),
    ]


def build_builtin_arabic_rtl() -> list[EvalTask]:
    """12 deterministic real-life Arabic RTL & Gulf/Saudi evaluation tasks across 5 domains."""
    return [
        # --- Domain 1: Modern Standard Arabic Math & Logic Reasoning (3) ---
        EvalTask(
            task_id="arabic_rtl_ar01",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "انطلقت سيارتان في الوقت نفسه من الرياض والدمام والمسافة بينهما 420 كيلومتراً، "
                "تسير الأولى بسرعة 80 كم/ساعة والثانية بسرعة 60 كم/ساعة باتجاه بعضهما البعض. "
                "بعد كم ساعة تلتقي السيارتان؟ ضع الإجابة النهائية داخل \\boxed{}."
            ),
            expected={"kind": "math", "value": "3"},
            max_tokens=1536,
            metadata={"arabic_domain": "msa_math_logic"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar02",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "في متتالية حسابية، حدّها الرابع يساوي 19 وحدّها العاشر يساوي 43. "
                "احسب مجموع الحدود الثمانية الأولى من هذه المتتالية. "
                "ضع الإجابة الصحيحة النهائية داخل \\boxed{}."
            ),
            expected={"kind": "math", "value": "168"},
            max_tokens=1536,
            metadata={"arabic_domain": "msa_math_logic"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar03",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "يحتوي صندوق على 5 كرات حمراء و3 كرات زرقاء. إذا سُحبت كرتان عشوائياً دون إرجاع، "
                "فما احتمال أن تكون الكرتان كلتاهما حمراوين؟ اكتب الاحتمال على صورة كسر مبسّط داخل \\boxed{}."
            ),
            expected={"kind": "math", "value": "5/14"},
            max_tokens=1536,
            metadata={"arabic_domain": "msa_math_logic"},
        ),
        # --- Domain 2: Arabic <-> English Technical Translation (2) ---
        EvalTask(
            task_id="arabic_rtl_ar04",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "ترجم الجملة التقنية التالية إلى اللغة الإنجليزية بدقة مع الحفاظ على المصطلحات الهندسية "
                "(أعد الترجمة الإنجليزية فقط):\n"
                "«يعمل محرّك الاستدلال محلياً على وحدة المعالجة العصبية دون اتصال بالإنترنت، "
                "مما يحافظ على خصوصية بيانات المستخدم ويقلّل استهلاك الذاكرة.»"
            ),
            expected={
                "kind": "translation",
                "target_lang": "en",
                "min_target_chars": 40,
                "min_target_ratio": 0.85,
                "required_any_groups": [
                    ["inference", "reasoning"],
                    ["local", "locally", "on-device", "on device"],
                    ["npu", "neural processing unit", "neural processor", "neural unit"],
                    ["offline", "without internet", "without an internet", "no internet", "disconnected"],
                    ["privacy", "private"],
                    ["memory", "ram"],
                ],
            },
            max_tokens=512,
            metadata={"arabic_domain": "ar_en_tech_translation"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar05",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "ترجم الجملة التقنية التالية إلى اللغة العربية الفصحى المعاصرة بدقة مع الحفاظ على المصطلحات التقنية "
                "(أعد الترجمة العربية فقط):\n"
                "\"Weight quantization reduces model size and accelerates token generation on smartphones "
                "while preserving output quality.\""
            ),
            expected={
                "kind": "translation",
                "target_lang": "ar",
                "min_target_chars": 35,
                "min_target_ratio": 0.75,
                "required_any_groups": [
                    ["تكميم", "تكميه", "تقليص دقه", "تخفيض دقه", "كمي"],
                    ["الاوزان", "اوزان", "وزن"],
                    ["حجم", "مساحه"],
                    ["نموذج", "النموذج"],
                    ["تسرع", "يسرع", "تسريع", "تزيد سرعه", "يزيد سرعه"],
                    ["الهواتف الذكيه", "هواتف ذكيه", "الهواتف", "الهاتف الذكي"],
                    ["جوده", "دقه"],
                ],
            },
            max_tokens=512,
            metadata={"arabic_domain": "en_ar_tech_translation"},
        ),
        # --- Domain 3: Arabic Structured JSON Extraction (2) ---
        EvalTask(
            task_id="arabic_rtl_ar06",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "استخرج البيانات من نص الفاتورة العربية التالي وأعد كائن JSON واحداً فقط داخل كتلة ```json``` "
                "بالمفاتيح الدقيقة التالية دون أي مفاتيح إضافية: `invoice_id` (نص), `city` (نص), "
                "`items_count` (عدد صحيح), `subtotal_sar` (عدد صحيح), `vat_included` (منطقي true/false).\n\n"
                "النص:\n"
                "أصدرت مؤسسة الأفق للتقنية في مدينة الرياض الفاتورة رقم INV-2026-408 لطلب يتضمن 4 أجهزة لوحية "
                "بمبلغ إجمالي قبل الضريبة قدره 6400 ريال سعودي، ولا يشمل هذا المبلغ ضريبة القيمة المضافة."
            ),
            expected={
                "kind": "json",
                "types": {
                    "invoice_id": "str",
                    "city": "str",
                    "items_count": "int",
                    "subtotal_sar": "int",
                    "vat_included": "bool",
                },
                "values": {
                    "invoice_id": "INV-2026-408",
                    "city": "الرياض",
                    "items_count": 4,
                    "subtotal_sar": 6400,
                    "vat_included": False,
                },
                "allow_extra_keys": False,
                "normalize_arabic_strings": True,
            },
            max_tokens=512,
            metadata={"arabic_domain": "arabic_json_extraction"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar07",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "استخرج بيانات تذكرة الدعم الفني التالية وأعد كائن JSON واحداً فقط داخل كتلة ```json``` "
                "بالمفاتيح الدقيقة التالية دون أي مفاتيح إضافية: `ticket_number` (عدد صحيح بالأرقام اللاتينية), "
                "`customer_city` (نص), `urgent` (منطقي), `ram_gb` (عدد صحيح بالأرقام اللاتينية), `resolved` (منطقي).\n\n"
                "النص:\n"
                "تذكرة رقم ٧٣١٩ من عميل في جدة يستخدم هاتفاً بذاكرة ١٦ جيجابايت. "
                "الحالة عاجلة جداً بسبب توقف التحديث، ولم يتم حل المشكلة حتى الآن."
            ),
            expected={
                "kind": "json",
                "types": {
                    "ticket_number": "int",
                    "customer_city": "str",
                    "urgent": "bool",
                    "ram_gb": "int",
                    "resolved": "bool",
                },
                "values": {
                    "ticket_number": 7319,
                    "customer_city": "جدة",
                    "urgent": True,
                    "ram_gb": 16,
                    "resolved": False,
                },
                "allow_extra_keys": False,
                "normalize_arabic_strings": True,
            },
            max_tokens=512,
            metadata={"arabic_domain": "arabic_json_extraction"},
        ),
        # --- Domain 4: Arabic Coding Explanation + LTR Fenced Python Code (2) ---
        EvalTask(
            task_id="arabic_rtl_ar08",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "اشرح باللغة العربية في سطرين أو أكثر كيفية تحويل الأرقام العربية-الهندية (٠-٩) إلى أرقام لاتينية (0-9) "
                "في بايثون، ثم اكتب دالة بايثون داخل كتلة ```python``` بالتوقيع الدقيق "
                "`def normalize_arabic_digits(text: str) -> str:` بحيث تحوّل جميع الأرقام العربية-الهندية "
                "(٠١٢٣٤٥٦٧٨٩) والفارسية (۰۱۲۳۴۵۶۷۸۹) إلى أرقام ASCII (0-9) وتُبقي بقية الحروف والرموز دون تغيير."
            ),
            expected={"kind": "code_ar", "min_arabic_prose_chars": 20},
            test_code=(
                'assert normalize_arabic_digits("السعر ٢٥٠ ريال") == "السعر 250 ريال"\n'
                'assert normalize_arabic_digits("٠١٢٣٤٥٦٧٨٩") == "0123456789"\n'
                'assert normalize_arabic_digits("۰۱۲۳۴۵۶۷۸۹") == "0123456789"\n'
                'assert normalize_arabic_digits("SAR 123.45 \u20c1") == "SAR 123.45 \u20c1"\n'
                'assert normalize_arabic_digits("") == ""\n'
            ),
            max_tokens=1536,
            metadata={"arabic_domain": "arabic_code_ltr"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar09",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "اشرح باللغة العربية بإيجاز كيفية حساب ضريبة القيمة المضافة السعودية بنسبة 15% بدقة مالية "
                "باستخدام الهللات (أعداد صحيحة)، ثم اكتب دالة بايثون داخل كتلة ```python``` بالتوقيع الدقيق "
                "`def saudi_vat_breakdown(subtotal_halalas: int) -> tuple[int, int]:` تعيد `(vat_halalas, total_halalas)` "
                "حيث تُحسب الضريبة بنسبة 15% مع التقريب لأقرب هللة (نصف للأعلى: `(subtotal_halalas * 15 + 50) // 100`) "
                "للمبالغ غير السالبة، وترفع `ValueError` إذا كان المبلغ سالباً."
            ),
            expected={"kind": "code_ar", "min_arabic_prose_chars": 20},
            test_code=(
                "assert saudi_vat_breakdown(10000) == (1500, 11500)\n"
                "assert saudi_vat_breakdown(24000) == (3600, 27600)\n"
                "assert saudi_vat_breakdown(0) == (0, 0)\n"
                "assert saudi_vat_breakdown(33) == (5, 38)\n"
                "assert saudi_vat_breakdown(10) == (2, 12)\n"
                "try:\n"
                "    saudi_vat_breakdown(-1)\n"
                "    raise AssertionError('negative subtotal must raise ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            max_tokens=1536,
            metadata={"arabic_domain": "arabic_code_ltr"},
        ),
        # --- Domain 5: Gulf / Saudi Cultural & Currency SAR / ⃁ (U+20C1) Comprehension (3) ---
        EvalTask(
            task_id="arabic_rtl_ar10",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "اشترى مهندس في جدة جهازين بسعر 1,200 \u20c1 (SAR) لكل جهاز قبل ضريبة القيمة المضافة. "
                "إذا كانت نسبة ضريبة القيمة المضافة في المملكة العربية السعودية 15%، فكم يبلغ المبلغ الإجمالي المستحق "
                "شاملاً الضريبة بالريال السعودي؟ اذكر رمز العملة (`\u20c1` أو `SAR` أو `ريال`) "
                "وضع القيمة العددية النهائية داخل \\boxed{}."
            ),
            expected={
                "kind": "gulf_saudi",
                "value": "2760",
                "required_any_groups": [["sar", "\u20c1", "ريال", "ر.س"]],
            },
            max_tokens=1536,
            metadata={"arabic_domain": "gulf_saudi_sar"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar11",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "أجب عن الحقائق الرسمية التالية حول المملكة العربية السعودية بإرجاع كائن JSON واحد فقط داخل كتلة ```json``` "
                "بالمفاتيح الدقيقة التالية دون أي مفاتيح إضافية:\n"
                "- `currency_code`: رمز العملة الرسمي وفق معيار ISO 4217 (نص بأحرف إنجليزية كبيرة)\n"
                "- `vat_rate_percent`: النسبة القياسية لضريبة القيمة المضافة في السعودية (عدد صحيح)\n"
                "- `utc_offset_hours`: فارق توقيت الرياض عن التوقيت العالمي UTC بالساعات (عدد صحيح)\n"
                "- `weekend_days_ar`: قائمة من يومين بالعربية تمثل عطلة نهاية الأسبوع الرسمية في السعودية بالترتيب (قائمة نصوص)\n"
                "- `national_day_month`: رقم الشهر الميلادي لليوم الوطني السعودي (عدد صحيح)"
            ),
            expected={
                "kind": "gulf_saudi",
                "json_spec": {
                    "types": {
                        "currency_code": "str",
                        "vat_rate_percent": "int",
                        "utc_offset_hours": "int",
                        "weekend_days_ar": "list",
                        "national_day_month": "int",
                    },
                    "values": {
                        "currency_code": "SAR",
                        "vat_rate_percent": 15,
                        "utc_offset_hours": 3,
                        "weekend_days_ar": ["الجمعة", "السبت"],
                        "national_day_month": 9,
                    },
                    "allow_extra_keys": False,
                    "normalize_arabic_strings": True,
                },
            },
            max_tokens=512,
            metadata={"arabic_domain": "gulf_saudi_cultural"},
        ),
        EvalTask(
            task_id="arabic_rtl_ar12",
            suite="arabic_rtl",
            bucket="arabic_rtl",
            prompt=(
                "بافتراض سعر الصرف الرسمي الثابت للريال السعودي (`\u20c1` / `SAR`) مقابل الدولار الأمريكي وهو "
                "3.75 ريال لكل دولار أمريكي، أراد مسافر تحويل 1,500 \u20c1 (SAR) إلى دولارات أمريكية، "
                "ثم أنفق 120 دولاراً منها. كم تبقّى لديه بالريال السعودي؟ "
                "اذكر وحدة العملة (`\u20c1` أو `SAR` أو `ريال`) وضع القيمة العددية النهائية داخل \\boxed{}."
            ),
            expected={
                "kind": "gulf_saudi",
                "value": "1050",
                "required_any_groups": [["sar", "\u20c1", "ريال", "ر.س"]],
            },
            max_tokens=1536,
            metadata={"arabic_domain": "gulf_saudi_sar"},
        ),
    ]


def load_tasks_from_jsonl(path: str, default_suite: str = "strat60") -> list[EvalTask]:
    """Load custom evaluation tasks from a UTF-8 JSONL file."""
    out: list[EvalTask] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            tid = str(obj.get("task_id") or f"{default_suite}_{line_no:04d}")
            out.append(
                EvalTask(
                    task_id=tid,
                    suite=str(obj.get("suite") or default_suite),
                    bucket=str(obj.get("bucket") or "reasoning"),
                    prompt=str(obj["prompt"]),
                    expected=obj["expected"],
                    test_code=str(obj.get("test_code") or ""),
                    language=str(obj.get("language") or "python"),
                    tools=list(obj.get("tools") or []),
                    choices=list(obj.get("choices") or []),
                    max_tokens=int(obj.get("max_tokens") or 0),
                    metadata=dict(obj.get("metadata") or {}),
                )
            )
    return out


# ---------------------------------------------------------------------------
# OpenAI Client Wrapper (R0_base / R0_swift / BFCL tools + R3_swift_rsi)
# ---------------------------------------------------------------------------

def _post_chat_with_tools(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Direct OpenAI `/v1/chat/completions` caller supporting `tools` + SSE/JSON."""
    parsed = urlparse(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    endpoint = f"{parsed.path.rstrip('/')}/chat/completions"
    hdrs = {"Content-Type": "application/json"}
    if payload.get("stream"):
        hdrs["Accept"] = "text/event-stream"
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    t0 = time.perf_counter()
    ttft_s: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    finish_reason = "stop"
    gen_tokens = 0
    timings: dict[str, Any] = {}

    conn = (
        http.client.HTTPSConnection(host, port, timeout=timeout_s)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout_s)
    )
    try:
        conn.request("POST", endpoint, body=body, headers=hdrs)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err[:400]}")
        ctype = (resp.getheader("Content-Type") or "").lower()
        if "text/event-stream" not in ctype:
            raw = resp.read().decode("utf-8", errors="replace")
            ttft_s = time.perf_counter() - t0
            obj = json.loads(raw)
            c0 = (obj.get("choices") or [{}])[0]
            msg = c0.get("message") or {}
            content_parts.append(str(msg.get("content") or ""))
            reasoning_parts.append(str(msg.get("reasoning_content") or ""))
            finish_reason = str(c0.get("finish_reason") or "stop")
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                tool_calls_acc[idx] = tc
            usage = obj.get("usage") or {}
            gen_tokens = int(usage.get("completion_tokens") or 0)
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
        else:
            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                ds = line[5:].strip()
                if not ds:
                    continue
                if ds == "[DONE]":
                    break
                try:
                    chunk = json.loads(ds)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if isinstance(chunk.get("timings"), dict):
                    timings = chunk["timings"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                delta = c0.get("delta") or {}
                if delta.get("reasoning_content"):
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    reasoning_parts.append(str(delta["reasoning_content"]))
                    gen_tokens += 1
                if delta.get("content"):
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    content_parts.append(str(delta["content"]))
                    gen_tokens += 1
                for tc in delta.get("tool_calls") or []:
                    if ttft_s is None:
                        ttft_s = time.perf_counter() - t0
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_acc.setdefault(idx, {"type": "function", "function": {"name": "", "arguments": ""}})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])
                    gen_tokens += 1
                if c0.get("finish_reason") is not None:
                    finish_reason = str(c0["finish_reason"])
    finally:
        conn.close()

    wall_s = time.perf_counter() - t0
    has_server_gen_tokens = False
    if isinstance(timings.get("gen_tokens"), (int, float)) and int(timings["gen_tokens"]) > 0:
        gen_tokens = int(timings["gen_tokens"])
        has_server_gen_tokens = True
    _, answer_text = hrsi.split_think_and_answer("".join(content_parts), "".join(reasoning_parts))
    if not has_server_gen_tokens and gen_tokens <= 0:
        gen_tokens = hrsi.estimate_token_count(answer_text)
    return {
        "answer_text": answer_text,
        "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
        "finish_reason": finish_reason,
        "wall_s": wall_s,
        "ttft_s": ttft_s if ttft_s is not None else wall_s,
        "gen_tokens": gen_tokens,
    }


def evaluate_single_task(
    task: EvalTask,
    *,
    base_url: str,
    api_key: str,
    model: str,
    mode: str,
    max_tokens_override: int,
    reasoning_effort: str,
    seed: int,
    playbook: hrsi.PlaybookBundle,
    sandbox: hrsi.LocalSandboxVerifier,
    rsi_max_rollouts: int,
    tau_high: float,
    thermal_cap: bool,
) -> TaskResult:
    """Evaluate one task under R0_base, R0_swift, or R3_swift_rsi."""
    max_tok = max_tokens_override if max_tokens_override > 0 else (task.max_tokens or 2048)
    eff = reasoning_effort or ("low" if task.bucket in ("coding", "bfcl") else "medium")
    task_sha = _compute_task_sha256(task)
    rsi_sel_telemetry: hrsi.RolloutTelemetry | None = None

    try:
        if mode == "R3_swift_rsi" and task.bucket in _BUCKET_TO_RSI_DOMAIN:
            rsi_cfg = hrsi.RSIConfig(
                base_url=base_url,
                api_key=api_key,
                model=model,
                mode=_BUCKET_TO_RSI_DOMAIN[task.bucket],
                max_rollouts=rsi_max_rollouts,
                reasoning_effort=eff,
                max_tokens=max_tok,
                tau_high=tau_high,
                base_seed=seed,
                sandbox_timeout_s=sandbox.timeout_s,
                thermal_cap=thermal_cap,
            )
            client = hrsi.HarmonyRSIClient(config=rsi_cfg, playbook=playbook, sandbox=sandbox)
            rsi_res = client.solve(task.prompt, test_code=task.test_code, language=task.language)
            sel = rsi_res.rollouts[rsi_res.selected_rollout]
            rsi_sel_telemetry = sel
            answer_text = rsi_res.final_answer
            finish_reason = sel.finish_reason
            wall_s = rsi_res.total_wall_s
            ttft_s = rsi_res.rollouts[0].ttft_s
            gen_tokens = rsi_res.total_tokens
            rsi_rollouts = rsi_res.total_rollouts
            rsi_early = rsi_res.early_stopped
            rsi_reason = rsi_res.early_stop_reason
            rsi_c_min = sel.deepconf.c_min
            therm_cap = rsi_res.thermal_capped
            structured_tcs: list[dict[str, Any]] = []
        else:
            # Single-pass R0_base / R0_swift (or BFCL / long_context with optional tools)
            if task.bucket in _BUCKET_TO_RSI_DOMAIN:
                dom_key = _BUCKET_TO_RSI_DOMAIN[task.bucket]
                sys_msg = hrsi.build_system_prompt(
                    dom_key,
                    playbook if mode == "R3_swift_rsi" else hrsi.PlaybookBundle.empty(),
                )
            else:
                sys_msg = _EXTRA_SYSTEM_PROMPTS.get(
                    task.bucket,
                    hrsi.BASE_SYSTEM_PROMPTS["reasoning"],
                )
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": task.prompt},
                ],
                "stream": True,
                "temperature": 0.0,
                "max_completion_tokens": max_tok,
                "seed": seed,
                "reasoning_effort": eff,
                "logprobs": False,
            }
            if task.tools:
                payload["tools"] = task.tools
            raw_res = _post_chat_with_tools(base_url, api_key, payload)
            answer_text = raw_res["answer_text"]
            structured_tcs = raw_res["tool_calls"]
            finish_reason = raw_res["finish_reason"]
            wall_s = raw_res["wall_s"]
            ttft_s = raw_res["ttft_s"]
            gen_tokens = raw_res["gen_tokens"]
            rsi_rollouts = 1
            rsi_early = False
            rsi_reason = "single_pass"
            rsi_c_min = None
            therm_cap = thermal_cap

        # Grade deterministically per bucket
        if task.bucket == "math":
            passed, pred, detail = grade_math(answer_text, str(task.expected), finish_reason)
        elif task.bucket == "coding":
            if (
                mode == "R3_swift_rsi"
                and rsi_sel_telemetry is not None
                and rsi_sel_telemetry.sandbox_passed is not None
            ):
                # Reuse exact sandbox result already verified by HarmonyRSIClient.solve()
                if finish_reason != "stop":
                    passed, pred, detail = False, "", f"truncated({finish_reason})"
                else:
                    passed = bool(rsi_sel_telemetry.sandbox_passed)
                    pred = rsi_sel_telemetry.canonical_answer
                    detail = (
                        "sandbox_pass"
                        if passed
                        else (
                            f"sandbox_fail(rc={rsi_sel_telemetry.sandbox_exit_code},"
                            f"timeout={rsi_sel_telemetry.sandbox_timed_out}): "
                            f"{rsi_sel_telemetry.sandbox_feedback or ''}"
                        )
                    )
            else:
                passed, pred, detail = grade_code(answer_text, task.test_code, finish_reason, sandbox, task.language)
        elif task.bucket == "reasoning":
            allowed = set(c.upper() for c in task.choices) if task.choices else None
            passed, pred, detail = grade_mcq(answer_text, str(task.expected), finish_reason, allowed)
        elif task.bucket == "long_context":
            passed, pred, detail = grade_long_context_json(answer_text, task.expected, finish_reason)
        elif task.bucket == "bfcl":
            passed, pred, detail = grade_bfcl(answer_text, task.expected, finish_reason, structured_tcs)
        elif task.bucket == "arabic_rtl":
            passed, pred, detail = grade_arabic_rtl(
                answer_text,
                task.expected,
                finish_reason,
                sandbox=sandbox,
                test_code=task.test_code,
                language=task.language,
            )
        else:
            passed, pred, detail = False, answer_text[:64], f"unknown_bucket({task.bucket})"

        dec_time = max(1e-4, wall_s - ttft_s)
        dec_tps = round(gen_tokens / dec_time, 2) if gen_tokens > 0 else 0.0
        truncated = finish_reason not in ("stop", "tool_calls")
        return TaskResult(
            task_id=task.task_id,
            suite=task.suite,
            bucket=task.bucket,
            mode=mode,
            passed=bool(passed),
            score=1.0 if passed else 0.0,
            predicted=pred,
            expected=task.expected,
            finish_reason=finish_reason,
            truncated=truncated,
            wall_s=round(wall_s, 4),
            ttft_s=round(ttft_s, 4),
            gen_tokens=int(gen_tokens),
            decode_tok_s=dec_tps,
            rsi_rollouts=rsi_rollouts,
            rsi_early_stopped=rsi_early,
            rsi_early_stop_reason=rsi_reason,
            rsi_c_min=rsi_c_min,
            thermal_capped=therm_cap,
            grader_detail=detail,
            model=model,
            task_sha256=task_sha,
        )
    except Exception as exc:
        return TaskResult(
            task_id=task.task_id,
            suite=task.suite,
            bucket=task.bucket,
            mode=mode,
            passed=False,
            score=0.0,
            predicted=None,
            expected=task.expected,
            finish_reason="error",
            truncated=False,
            wall_s=0.0,
            ttft_s=0.0,
            gen_tokens=0,
            decode_tok_s=0.0,
            error=f"{type(exc).__name__}: {exc}",
            grader_detail="runtime_error",
            model=model,
            task_sha256=task_sha,
        )


# ---------------------------------------------------------------------------
# Resume-Safe Runner, Summary Statistics & Exporters (JSON / MD / HF YAML)
# ---------------------------------------------------------------------------

def _get_peak_rss_mb() -> float:
    if _posix_resource is not None:
        ru = _posix_resource.getrusage(_posix_resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes
        if sys.platform == "darwin":
            return round(ru / (1024.0 * 1024.0), 2)
        return round(ru / 1024.0, 2)
    _, peak = tracemalloc.get_traced_memory()
    return round(peak / (1024.0 * 1024.0), 2)


def load_checkpoint_jsonl(
    path: str,
    *,
    expected_mode: str | None = None,
    expected_model: str | None = None,
    expected_task_hashes: dict[str, str] | None = None,
) -> dict[str, TaskResult]:
    """Load already-completed task results validated against mode, model, and task hash."""
    done: dict[str, TaskResult] = {}
    if not os.path.exists(path):
        return done
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                tr = TaskResult.from_dict(obj)
                if tr.error:
                    continue
                if expected_mode is not None and tr.mode != expected_mode:
                    continue
                if expected_model is not None and tr.model != expected_model:
                    continue
                if expected_task_hashes is not None:
                    exp_h = expected_task_hashes.get(tr.task_id)
                    if exp_h is None or tr.task_sha256 != exp_h:
                        continue
                done[tr.task_id] = tr
            except Exception:
                continue
    return done


def summarize_results(
    results: list[TaskResult],
    *,
    model: str,
    mode: str,
    suite: str,
    dataset_sha256: str,
    overlap_8gram_pct: float = 0.0,
    baseline_results: dict[str, TaskResult] | None = None,
    bootstrap_resamples: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute exact per-bucket & macro metrics, Wilson 95% CIs, and paired McNemar/bootstrap."""
    by_bucket: dict[str, list[TaskResult]] = {}
    for r in sorted(results, key=lambda x: x.task_id):
        by_bucket.setdefault(r.bucket, []).append(r)

    buckets_summary: dict[str, Any] = {}
    raw_macro_accs: list[float] = []
    for bname in sorted(by_bucket.keys()):
        items = by_bucket[bname]
        n = len(items)
        k = sum(1 for x in items if x.passed)
        raw_acc = (100.0 * k / n) if n else 0.0
        acc = round(raw_acc, 2)
        ci_lo, ci_hi = wilson_ci(k, n)
        raw_macro_accs.append(raw_acc)
        buckets_summary[bname] = {
            "n": n,
            "passed": k,
            "acc_pct": acc,
            "wilson_ci_low_pct": ci_lo,
            "wilson_ci_high_pct": ci_hi,
            "trunc_pct": round(100.0 * sum(1 for x in items if x.truncated) / n, 2) if n else 0.0,
            "mean_rollouts": round(sum(x.rsi_rollouts for x in items) / n, 3) if n else 1.0,
            "mean_tokens": round(sum(x.gen_tokens for x in items) / n, 1) if n else 0.0,
            "median_ttft_s": round(statistics.median([x.ttft_s for x in items]), 4) if n else 0.0,
            "mean_wall_s": round(sum(x.wall_s for x in items) / n, 3) if n else 0.0,
        }

    n_total = len(results)
    k_total = sum(1 for x in results if x.passed)
    micro_acc = round(100.0 * k_total / n_total, 2) if n_total else 0.0
    m_lo, m_hi = wilson_ci(k_total, n_total)
    macro_acc = round(sum(raw_macro_accs) / len(raw_macro_accs), 2) if raw_macro_accs else 0.0

    tot_tokens = sum(x.gen_tokens for x in results)
    tot_decode_s = sum(max(0.0, x.wall_s - x.ttft_s) for x in results)
    agg_decode_tps = round(tot_tokens / tot_decode_s, 2) if tot_decode_s > 0 else 0.0
    med_ttft = round(statistics.median([x.ttft_s for x in results]), 4) if results else 0.0
    mean_rollouts = round(sum(x.rsi_rollouts for x in results) / n_total, 3) if n_total else 1.0

    comparison: dict[str, Any] | None = None
    if baseline_results:
        common_ids = sorted(set(x.task_id for x in results) & set(baseline_results.keys()))
        cand_map = {x.task_id: x for x in results}
        n11 = n00 = n01 = n10 = 0
        b_scores: list[float] = []
        c_scores: list[float] = []
        for cid in common_ids:
            bp = baseline_results[cid].passed
            cp = cand_map[cid].passed
            b_scores.append(1.0 if bp else 0.0)
            c_scores.append(1.0 if cp else 0.0)
            if bp and cp:
                n11 += 1
            elif (not bp) and (not cp):
                n00 += 1
            elif (not bp) and cp:
                n01 += 1
            else:
                n10 += 1
        boot = paired_bootstrap_delta(b_scores, c_scores, n_resamples=bootstrap_resamples, seed=seed)
        comparison = {
            "n_common": len(common_ids),
            "n_11": n11,
            "n_00": n00,
            "n_01_wins": n01,
            "n_10_losses": n10,
            "net_flips": n01 - n10,
            "mcnemar_p_value": mcnemar_exact(n01, n10),
            "bootstrap": boot,
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "mode": mode,
        "suite": suite,
        "dataset_sha256": dataset_sha256,
        "overlap_8gram_pct": overlap_8gram_pct,
        "overall": {
            "n": n_total,
            "passed": k_total,
            "micro_acc_pct": micro_acc,
            "wilson_ci_low_pct": m_lo,
            "wilson_ci_high_pct": m_hi,
            "macro_acc_pct": macro_acc,
            "mean_rollouts": mean_rollouts,
            "total_tokens": tot_tokens,
            "median_ttft_s": med_ttft,
            "aggregate_decode_tok_s": agg_decode_tps,
            "peak_rss_mb": _get_peak_rss_mb(),
        },
        "buckets": buckets_summary,
        "paired_vs_baseline": comparison,
        "items": [r.to_dict() for r in sorted(results, key=lambda x: x.task_id)],
    }


def render_markdown_leaderboard(summary: dict[str, Any]) -> str:
    """Emit ready-to-paste Markdown benchmark leaderboard table."""
    ov = summary["overall"]
    lines = [
        f"### Harmony End-to-End Evaluation — `{summary['model']}` (`{summary['mode']}` / `{summary['suite']}`)",
        "",
        f"- **Dataset Lock SHA-256:** `{summary['dataset_sha256'][:16]}...` | **8-Gram Overlap:** `{summary['overlap_8gram_pct']:.2f}%`",
        f"- **Overall Micro:** **`{ov['micro_acc_pct']:.2f}%`** (`{ov['passed']}/{ov['n']}`, Wilson 95% CI `[{ov['wilson_ci_low_pct']:.2f}%, {ov['wilson_ci_high_pct']:.2f}%]`) | **Macro:** **`{ov['macro_acc_pct']:.2f}%`**",
        f"- **Speed & Overhead:** Median TTFT `{ov['median_ttft_s']:.3f} s` | Decode `{ov['aggregate_decode_tok_s']:.1f} tok/s` | Mean Rollouts `{ov['mean_rollouts']:.2f}x` | Peak RSS `{ov['peak_rss_mb']:.1f} MiB`",
    ]
    comp = summary.get("paired_vs_baseline")
    if comp:
        b = comp["bootstrap"]
        lines.append(
            f"- **Paired vs Baseline (`n={comp['n_common']}`):** **`{b['delta_pp']:+.2f} pp`** "
            f"(95% CI `[{b['ci_low_pp']:+.2f}, {b['ci_high_pp']:+.2f}] pp`, "
            f"`p_boot={b['p_value']:.4f}`, flips `+{comp['n_01_wins']}/-{comp['n_10_losses']}`, "
            f"`p_McNemar={comp['mcnemar_p_value']:.4f}`)"
        )
    lines += [
        "",
        "| Bucket | Passed / N | Accuracy | Wilson 95% CI | Trunc % | Rollouts | Mean Tok | Median TTFT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bname, b in summary["buckets"].items():
        lines.append(
            f"| `{bname}` | `{b['passed']}/{b['n']}` | **{b['acc_pct']:.2f}%** | "
            f"`[{b['wilson_ci_low_pct']:.1f}, {b['wilson_ci_high_pct']:.1f}]` | "
            f"`{b['trunc_pct']:.1f}%` | `{b['mean_rollouts']:.2f}x` | `{b['mean_tokens']:.0f}` | `{b['median_ttft_s']:.3f}s` |"
        )
    lines.append("")
    return "\n".join(lines)


def render_hf_model_index_yaml(summary: dict[str, Any]) -> str:
    """Emit a strictly valid Hugging Face README frontmatter `model-index` YAML block."""
    model_name = str(summary["model"]).replace('"', '\\"')
    mode = str(summary["mode"])
    suite = str(summary["suite"])
    ov = summary["overall"]

    lines = [
        "model-index:",
        f'  - name: "{model_name}"',
        "    results:",
        "      - task:",
        "          type: text-generation",
        f'          name: "Harmony End-to-End Accuracy ({mode})"',
        "        dataset:",
        f'          name: "Harmony {suite} Zero-Leakage Suite (sha256:{summary["dataset_sha256"][:12]})"',
        f'          type: "harmony/{suite}"',
        "          split: test",
        "        metrics:",
        '          - name: "Macro Accuracy"',
        "            type: accuracy",
        f"            value: {ov['macro_acc_pct']:.2f}",
        '          - name: "Micro Accuracy"',
        "            type: accuracy",
        f"            value: {ov['micro_acc_pct']:.2f}",
    ]
    for bname, b in summary["buckets"].items():
        pretty = bname.replace("_", " ").title()
        lines.extend(
            [
                f'          - name: "{pretty} Accuracy (n={b["n"]})"',
                "            type: accuracy",
                f"            value: {b['acc_pct']:.2f}",
            ]
        )
    lines.extend(
        [
            "        source:",
            '          name: "results.json"',
        ]
    )
    return "\n".join(lines) + "\n"


def run_suite(
    tasks: list[EvalTask],
    *,
    base_url: str,
    api_key: str,
    model: str,
    mode: str,
    suite_name: str,
    output_dir: str,
    concurrency: int = 1,
    max_tokens: int = 0,
    reasoning_effort: str = "",
    seed: int = 2026,
    resume: bool = True,
    playbook: hrsi.PlaybookBundle | None = None,
    rsi_max_rollouts: int = 3,
    tau_high: float = hrsi.DEFAULT_DEEPCONF_TAU_HIGH,
    sandbox_timeout_s: float = 3.0,
    thermal_cap: bool = False,
    compare_path: str = "",
    dev_texts: list[str] | None = None,
    bootstrap_resamples: int = 10000,
) -> dict[str, Any]:
    """Execute evaluation suite with resume-safe JSONL checkpointing & auto-exports."""
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, "checkpoint.jsonl")
    pb = playbook or hrsi.PlaybookBundle.empty()
    sandbox = hrsi.LocalSandboxVerifier(timeout_s=sandbox_timeout_s)

    task_hashes = {t.task_id: _compute_task_sha256(t) for t in tasks}
    completed: dict[str, TaskResult] = (
        load_checkpoint_jsonl(
            ckpt_path,
            expected_mode=mode,
            expected_model=model,
            expected_task_hashes=task_hashes,
        )
        if resume
        else {}
    )
    pending = [t for t in tasks if t.task_id not in completed]

    write_lock = threading.Lock()
    ckpt_open_mode = "a" if resume else "w"
    if not resume and not pending:
        with open(ckpt_path, "w", encoding="utf-8"):
            pass
    if pending:
        workers = max(1, int(concurrency))
        with open(ckpt_path, ckpt_open_mode, encoding="utf-8") as ckpt_fh:
            if workers == 1:
                for task in pending:
                    res = evaluate_single_task(
                        task,
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        mode=mode,
                        max_tokens_override=max_tokens,
                        reasoning_effort=reasoning_effort,
                        seed=seed,
                        playbook=pb,
                        sandbox=sandbox,
                        rsi_max_rollouts=rsi_max_rollouts,
                        tau_high=tau_high,
                        thermal_cap=thermal_cap,
                    )
                    completed[res.task_id] = res
                    ckpt_fh.write(json.dumps(res.to_dict(), separators=(",", ":")) + "\n")
                    ckpt_fh.flush()
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = {
                        pool.submit(
                            evaluate_single_task,
                            task,
                            base_url=base_url,
                            api_key=api_key,
                            model=model,
                            mode=mode,
                            max_tokens_override=max_tokens,
                            reasoning_effort=reasoning_effort,
                            seed=seed,
                            playbook=pb,
                            sandbox=sandbox,
                            rsi_max_rollouts=rsi_max_rollouts,
                            tau_high=tau_high,
                            thermal_cap=thermal_cap,
                        ): task.task_id
                        for task in pending
                    }
                    for fut in as_completed(futs):
                        res = fut.result()
                        with write_lock:
                            completed[res.task_id] = res
                            ckpt_fh.write(json.dumps(res.to_dict(), separators=(",", ":")) + "\n")
                            ckpt_fh.flush()

    ordered_results = [completed[t.task_id] for t in tasks if t.task_id in completed]
    ds_sha = compute_dataset_sha256(tasks)
    src_check_texts = list(dev_texts or [])
    for dom in ("code", "math", "reasoning"):
        rendered = pb.render(dom)
        if rendered:
            src_check_texts.append(rendered)
    overlap_pct = compute_8gram_overlap_pct(src_check_texts, [t.prompt for t in tasks])

    baseline_map: dict[str, TaskResult] | None = None
    if compare_path:
        with open(compare_path, "r", encoding="utf-8") as fh:
            bdata = json.load(fh)
        baseline_map = {item["task_id"]: TaskResult.from_dict(item) for item in bdata.get("items", [])}

    summary = summarize_results(
        ordered_results,
        model=model,
        mode=mode,
        suite=suite_name,
        dataset_sha256=ds_sha,
        overlap_8gram_pct=overlap_pct,
        baseline_results=baseline_map,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
    )

    with open(os.path.join(output_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(output_dir, "leaderboard.md"), "w", encoding="utf-8") as fh:
        fh.write(render_markdown_leaderboard(summary))
    with open(os.path.join(output_dir, "model_index.yaml"), "w", encoding="utf-8") as fh:
        fh.write(render_hf_model_index_yaml(summary))
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval_harmony_suite.py",
        description="Locked Zero-Leakage End-to-End Accuracy Suite Harness for Harmony",
    )
    p.add_argument("--base-url", default=hrsi.DEFAULT_BASE_URL)
    p.add_argument("--api-key", default=os.environ.get("HARMONY_API_KEY", ""))
    p.add_argument("--model", default=hrsi.DEFAULT_MODEL)
    p.add_argument("--mode", choices=VALID_MODES, default="R0_base")
    p.add_argument("--suite", choices=VALID_SUITES, default="strat60")
    p.add_argument("--dataset-jsonl", default="", help="Optional custom JSONL overriding built-in tasks")
    p.add_argument("--output-dir", required=True, help="Directory for checkpoint.jsonl, results.json, leaderboard.md, model_index.yaml")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=0, help="Override per-task max_completion_tokens (0=task default)")
    p.add_argument("--reasoning-effort", default="", choices=("", "none", "off", "low", "medium", "high", "xhigh"))
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.jsonl")
    p.add_argument("--playbook", default="", help="Optional ACE/GEPA playbook file for R3_swift_rsi")
    p.add_argument("--max-rollouts", type=int, default=3)
    p.add_argument("--tau-high", type=float, default=hrsi.DEFAULT_DEEPCONF_TAU_HIGH)
    p.add_argument("--sandbox-timeout", type=float, default=3.0)
    p.add_argument("--thermal-cap", action="store_true")
    p.add_argument("--compare", default="", help="Optional baseline results.json for paired McNemar & bootstrap")
    p.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks (for quick smoke runs)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.dataset_jsonl:
        tasks = load_tasks_from_jsonl(args.dataset_jsonl, default_suite=args.suite)
    elif args.suite == "strat60":
        tasks = build_builtin_strat60()
    elif args.suite == "bfcl":
        tasks = build_builtin_bfcl_smoke()
    elif args.suite == "arabic_rtl":
        tasks = build_builtin_arabic_rtl()
    else:
        tasks = build_builtin_strat60() + build_builtin_bfcl_smoke() + build_builtin_arabic_rtl()

    if args.limit > 0:
        tasks = tasks[: args.limit]

    pb = (
        hrsi.PlaybookBundle.from_file(args.playbook, strict=True)
        if args.playbook
        else hrsi.PlaybookBundle.empty()
    )
    summary = run_suite(
        tasks,
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        mode=args.mode,
        suite_name=args.suite,
        output_dir=args.output_dir,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
        resume=(not args.no_resume),
        playbook=pb,
        rsi_max_rollouts=args.max_rollouts,
        tau_high=args.tau_high,
        sandbox_timeout_s=args.sandbox_timeout,
        thermal_cap=args.thermal_cap,
        compare_path=args.compare,
    )
    print(render_markdown_leaderboard(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
