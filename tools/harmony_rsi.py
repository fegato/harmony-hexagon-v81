#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Harmony On-Device Verifiable ACE/GEPA RSI CLI & Python SDK.

Zero-third-party-dependency Python 3.10+ client designed to run out-of-the-box
inside Termux / Hermes APK (or desktop) against Harmony's local OpenAI server
(`http://127.0.0.1:8080/v1`).

Key capabilities:
  1. Sticky L0 Q4PC system-prompt + ultra-lean ACE/GEPA domain playbook
     (`<= 150` tokens, `0` rules by default) for `< 150 ms` warm prefix hits.
  2. Native SSE streaming client consuming Harmony's `/v1/chat/completions`
     `reasoning_content`, `content`, `logprobs`, `top_logprobs`, and `timings`.
  3. Domain-adaptive mobile RSI modes (`auto|code|math|reasoning|deep`):
       - Code RSI (`S*` + isolated local Python/C11 sandbox, early-exit on PASS,
         stderr-grounded `<= 120`-tok Turn-2/3 repair reusing Q4PC L1/L2 cache).
       - Reasoning/Math/Science RSI (`DeepConf` bottom-10% window logprob
         confidence early-stop at `tau_high = -0.35` + confidence-weighted
         majority vote reusing Q4PC L1 problem anchor).
  4. Thermal governor polling `GET /health` (caps `max_rollouts = 1` when
     `thermal_status >= 2` or `thermal_c >= thermal_cap_c` or `--thermal-cap`).
  5. Structured JSON telemetry (`RSIResult.to_dict()`) ready for zero-leakage
     `strat60` / `BFCL` benchmark harnesses.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
from urllib.parse import urlparse

try:
    import resource as _posix_resource
except ImportError:  # Windows
    _posix_resource = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & Sticky L0 System Prompt (>= 64 tokens so Q4PC L0 anchor fires!)
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_MODEL = "qwen4-35b-a3b"
DEFAULT_PLAYBOOK_MAX_TOKENS = 150
DEFAULT_FEEDBACK_MAX_TOKENS = 120
DEFAULT_DEEPCONF_TAU_HIGH = -0.35
DEFAULT_DEEPCONF_WINDOW = 32
DEFAULT_THERMAL_CAP_C = 72.0
DEFAULT_SANDBOX_TIMEOUT_S = 3.0
DEFAULT_BASE_SEED = 2026

# Byte-stable L0 base system prompt (>= 64 tokens) to trigger Harmony's sticky
# Q4_PC_ANCHOR_SYSTEM RAM LRU anchor across follow-up turns, tool loops, and
# multi-rollout RSI queries without recomputing the system prefix.
BASE_SYSTEM_PROMPTS: dict[str, str] = {
    "code": (
        "You are Harmony, a precise software engineering and systems assistant "
        "running locally on Snapdragon Hexagon NPU and Adreno Vulkan silicon. "
        "Reason concisely inside thinking tags, verify edge cases, types, memory "
        "bounds, and algorithmic complexity before finalizing, and provide a "
        "single clean self-contained fenced code block that compiles and passes "
        "all unit tests on the first attempt without extraneous commentary or "
        "unrequested third-party dependencies."
    ),
    "math": (
        "You are Harmony, a rigorous mathematical reasoning assistant running "
        "locally on Snapdragon Hexagon NPU and Adreno Vulkan silicon. "
        "Reason systematically inside thinking tags, double-check algebraic "
        "manipulations, sign conventions, modular arithmetic, boundary cases, "
        "and unit conversions before concluding. Present the final simplified "
        "exact answer cleanly inside \\boxed{...} at the end of your response "
        "after closing the thinking block."
    ),
    "reasoning": (
        "You are Harmony, an analytical scientific and logical reasoning "
        "assistant running locally on Snapdragon Hexagon NPU and Adreno Vulkan "
        "silicon. Carefully decompose premises, eliminate distractors, verify "
        "each deduction step inside thinking tags, and avoid circular loops. "
        "After closing the thinking block, state your final answer concisely "
        "on the last line starting with 'Final Answer:' so automated grading "
        "and verification remain unambiguous."
    ),
}


# ---------------------------------------------------------------------------
# Token Budgeting & ACE/GEPA Playbook Store
# ---------------------------------------------------------------------------

class PlaybookBudgetError(ValueError):
    """Raised when a playbook exceeds the strict ACE/GEPA token budget."""


def estimate_token_count(text: str) -> int:
    """Deterministic zero-dependency upper-bound token estimator.

    Conservatively takes max(word_chunks, ceil(len(text) / 3.5)) so budget
    checks never under-count BPE tokens for code, symbols, or punctuation.
    """
    stripped = text.strip()
    if not stripped:
        return 0
    word_chunks = len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", stripped))
    char_est = int(math.ceil(len(stripped) / 3.5))
    return max(word_chunks, char_est)


def truncate_feedback_tokens(text: str, max_tokens: int = DEFAULT_FEEDBACK_MAX_TOKENS) -> str:
    """Trim sandbox stderr/stdout to a concise <= max_tokens repair snippet."""
    cleaned = text.strip()
    if not cleaned:
        return "Execution failed with empty output."
    if estimate_token_count(cleaned) <= max_tokens:
        return cleaned
    # Keep tail lines (usually the assertion/traceback root cause) + head context
    max_chars = max(64, int(max_tokens * 3.2))
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = max_chars // 3
    tail_len = max_chars - head_len - 7
    snippet = cleaned[:head_len].rstrip() + "\n[...]\n" + cleaned[-tail_len:].lstrip()
    while estimate_token_count(snippet) > max_tokens and len(snippet) > 48:
        snippet = snippet[-(len(snippet) - 16):]
    return snippet


@dataclass(frozen=True)
class PlaybookBundle:
    """Validated per-domain ACE/GEPA playbook rules."""

    rules_by_domain: dict[str, tuple[str, ...]] = field(default_factory=dict)
    max_tokens_per_domain: int = DEFAULT_PLAYBOOK_MAX_TOKENS

    @classmethod
    def empty(cls, max_tokens: int = DEFAULT_PLAYBOOK_MAX_TOKENS) -> "PlaybookBundle":
        return cls(rules_by_domain={}, max_tokens_per_domain=max_tokens)

    @classmethod
    def from_dict(
        cls,
        raw: dict[str, Any],
        max_tokens: int = DEFAULT_PLAYBOOK_MAX_TOKENS,
        strict: bool = True,
    ) -> "PlaybookBundle":
        rules_map: dict[str, tuple[str, ...]] = {}
        for dom, val in sorted(raw.items()):
            dom_key = str(dom).strip().lower()
            if isinstance(val, str):
                items = [ln.strip() for ln in val.splitlines() if ln.strip()]
            elif isinstance(val, list):
                items = [str(x).strip() for x in val if str(x).strip()]
            else:
                raise PlaybookBudgetError(f"Unsupported playbook entry for domain '{dom_key}'")
            rendered = cls._format_rules(items)
            toks = estimate_token_count(rendered)
            if toks > max_tokens:
                if strict:
                    raise PlaybookBudgetError(
                        f"Playbook for domain '{dom_key}' uses ~{toks} tokens "
                        f"(hard limit <= {max_tokens} tokens)."
                    )
                # Non-strict mode: deterministically keep prefix of rules fitting budget
                kept: list[str] = []
                for item in items:
                    cand = cls._format_rules(kept + [item])
                    if estimate_token_count(cand) <= max_tokens:
                        kept.append(item)
                    else:
                        break
                items = kept
            rules_map[dom_key] = tuple(items)
        return cls(rules_by_domain=rules_map, max_tokens_per_domain=max_tokens)

    @classmethod
    def from_file(
        cls,
        path: str,
        default_domain: str = "reasoning",
        max_tokens: int = DEFAULT_PLAYBOOK_MAX_TOKENS,
        strict: bool = True,
    ) -> "PlaybookBundle":
        with open(path, "r", encoding="utf-8") as fh:
            content = fh.read()
        stripped = content.strip()
        if not stripped:
            return cls.empty(max_tokens=max_tokens)
        if path.lower().endswith(".json") or stripped.startswith("{"):
            data = json.loads(stripped)
            if not isinstance(data, dict):
                raise PlaybookBudgetError("JSON playbook root must be an object mapping domain -> rules")
            return cls.from_dict(data, max_tokens=max_tokens, strict=strict)
        return cls.from_dict({default_domain: stripped}, max_tokens=max_tokens, strict=strict)

    @staticmethod
    def _format_rules(rules: list[str] | tuple[str, ...]) -> str:
        if not rules:
            return ""
        lines = ["Verified Domain Playbook Rules:"]
        for idx, rule in enumerate(rules, start=1):
            lines.append(f"{idx}. {rule}")
        return "\n".join(lines)

    def render(self, domain: str) -> str:
        rules = self.rules_by_domain.get(domain.lower(), ())
        return self._format_rules(rules)

    def rule_count(self, domain: str) -> int:
        return len(self.rules_by_domain.get(domain.lower(), ()))

    def token_count(self, domain: str) -> int:
        return estimate_token_count(self.render(domain))

    def sha256(self, domain: str) -> str:
        return hashlib.sha256(self.render(domain).encode("utf-8")).hexdigest()


def build_system_prompt(domain: str, playbook: PlaybookBundle) -> str:
    """Build byte-stable L0 system prompt (base + optional ACE/GEPA playbook)."""
    key = domain if domain in BASE_SYSTEM_PROMPTS else "reasoning"
    base = BASE_SYSTEM_PROMPTS[key]
    pb_text = playbook.render(key)
    if not pb_text:
        return base
    return f"{base}\n\n{pb_text}"


# ---------------------------------------------------------------------------
# DeepConf Confidence Statistics (arXiv:2508.15260)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeepConfStats:
    """Per-rollout confidence telemetry from token log-probabilities."""

    n_tokens: int
    mean_logprob: float
    c_min: float  # Bottom-10% sliding-window group confidence (<= 0.0)
    vote_weight: float
    confident_early_stop: bool


def compute_deepconf_stats(
    token_logprobs: list[float],
    tau_high: float = DEFAULT_DEEPCONF_TAU_HIGH,
    window_size: int = DEFAULT_DEEPCONF_WINDOW,
    finish_reason: str = "stop",
) -> DeepConfStats:
    """Compute DeepConf sliding-window bottom-10% confidence C_min.

    Log-probabilities lie in (-inf, 0.0], where 0.0 = 100% certainty.
    A rollout qualifies for early-exit iff:
      - finish_reason == "stop" (non-truncated, stop-only discipline),
      - at least 1 logprob was observed, and
      - c_min >= tau_high (default -0.35).
    """
    vals = [float(x) for x in token_logprobs if math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        return DeepConfStats(
            n_tokens=0,
            mean_logprob=-10.0,
            c_min=-10.0,
            vote_weight=math.exp(-10.0),
            confident_early_stop=False,
        )
    mean_lp = sum(vals) / n
    win = max(1, min(window_size, n))
    # O(n) prefix-sum sliding-window mean logprob
    prefix = [0.0] * (n + 1)
    for i, v in enumerate(vals):
        prefix[i + 1] = prefix[i] + v
    win_means = [
        (prefix[i + win] - prefix[i]) / win
        for i in range(0, n - win + 1)
    ]
    win_means.sort()
    k_bot = max(1, int(math.ceil(0.10 * len(win_means))))
    c_min = sum(win_means[:k_bot]) / k_bot
    clamped = max(-10.0, min(0.0, c_min))
    weight = math.exp(clamped)
    early_stop = (finish_reason == "stop") and (c_min >= tau_high)
    return DeepConfStats(
        n_tokens=n,
        mean_logprob=round(mean_lp, 6),
        c_min=round(c_min, 6),
        vote_weight=round(weight, 6),
        confident_early_stop=early_stop,
    )


# ---------------------------------------------------------------------------
# Response Splitting & Canonical Answer / Code Extraction
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_BOXED_START_RE = re.compile(r"\\boxed\{")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|answer)\s*[:\-]\s*(.+)",
    re.IGNORECASE,
)


def split_think_and_answer(raw_content: str, raw_reasoning: str = "") -> tuple[str, str]:
    """Separate `<think>...</think>` reasoning from the final visible answer."""
    if raw_reasoning:
        # Harmony SSE already split reasoning_content from content
        ans = raw_content
        if "</think>" in ans:
            ans = ans.split("</think>", 1)[1]
        return raw_reasoning.strip(), ans.strip()

    if "<think>" in raw_content and "</think>" in raw_content:
        start = raw_content.find("<think>") + len("<think>")
        end = raw_content.find("</think>", start)
        return raw_content[start:end].strip(), raw_content[end + len("</think>"):].strip()
    if "</think>" in raw_content:
        think_part, ans_part = raw_content.split("</think>", 1)
        return think_part.replace("<think>", "").strip(), ans_part.strip()
    return "", raw_content.strip()


def extract_code_block(answer_text: str, preferred_lang: str = "python") -> tuple[str, str]:
    """Extract the last fenced code block (language, source) from answer_text."""
    matches = _FENCE_RE.findall(answer_text)
    if matches:
        pref = preferred_lang.lower()
        pref_aliases = {
            "python": {"python", "py", "python3", ""},
            "c": {"c", "c11", "c99", "cpp", "c++", ""},
        }.get(pref, {pref, ""})
        for lang, body in reversed(matches):
            if lang.strip().lower() in pref_aliases:
                norm_lang = "c" if lang.strip().lower() in {"c", "c11", "c99"} else (
                    "python" if lang.strip().lower() in {"python", "py", "python3", ""} else lang.strip().lower()
                )
                return norm_lang, body.strip()
        lang, body = matches[-1]
        return (lang.strip().lower() or preferred_lang), body.strip()
    return preferred_lang, answer_text.strip()


def _extract_last_boxed(text: str) -> str | None:
    """Balanced-brace extraction of the last \\boxed{...} expression."""
    starts = [m.end() for m in _BOXED_START_RE.finditer(text)]
    if not starts:
        return None
    idx = starts[-1]
    depth = 1
    out: list[str] = []
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        idx += 1
    return "".join(out).strip() if depth == 0 else None


def extract_canonical_answer(answer_text: str, domain: str = "reasoning") -> str:
    """Extract a normalized canonical answer string for voting/grading."""
    text = answer_text.strip()
    if not text:
        return ""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return re.sub(r"\s+", " ", boxed).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        m = _FINAL_ANS_RE.search(ln)
        if m:
            cand = m.group(1).strip().strip("`*.\"")
            if cand:
                return re.sub(r"\s+", " ", cand)
    if domain == "math":
        # Fallback: last numeric/fraction token
        nums = re.findall(r"-?\d+(?:/\d+|\.\d+)?", text)
        if nums:
            return nums[-1]
    return re.sub(r"\s+", " ", lines[-1]).strip().strip("`*")


# ---------------------------------------------------------------------------
# Local Isolated Sandbox Verifier (Termux / Hermes / Desktop)
# ---------------------------------------------------------------------------

@dataclass
class SandboxResult:
    """Result of executing a candidate program inside an isolated tmpdir."""

    passed: bool
    language: str
    exit_code: int
    timed_out: bool
    wall_s: float
    stdout: str
    stderr: str
    feedback_summary: str


class LocalSandboxVerifier:
    """Zero-dependency isolated Python / C11 execution verifier.

    Applies strict wall-clock timeouts, stripped environment variables, isolated
    temporary directories, and POSIX `resource.setrlimit` caps on Linux/Termux.
    """

    def __init__(
        self,
        timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S,
        mem_limit_mb: int = 384,
        max_feedback_tokens: int = DEFAULT_FEEDBACK_MAX_TOKENS,
        python_exe: str | None = None,
        c_compiler: str | None = None,
    ) -> None:
        self.timeout_s = max(0.2, float(timeout_s))
        self.mem_limit_mb = max(64, int(mem_limit_mb))
        self.max_feedback_tokens = max_feedback_tokens
        self.python_exe = python_exe or sys.executable
        self.c_compiler = c_compiler or shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")

    def _minimal_env(self, tmpdir: str) -> dict[str, str]:
        env: dict[str, str] = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "TEMP": tmpdir,
            "TMP": tmpdir,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
        }
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        return env

    def _make_preexec(self) -> Callable[[], None] | None:
        if _posix_resource is None or os.name != "posix":
            return None
        cpu_s = max(1, int(math.ceil(self.timeout_s)))
        mem_b = self.mem_limit_mb * 1024 * 1024

        def _apply_limits() -> None:
            os.setsid()
            for lim_name, val in (
                ("RLIMIT_CPU", (cpu_s, cpu_s + 1)),
                ("RLIMIT_FSIZE", (4 * 1024 * 1024, 4 * 1024 * 1024)),
                ("RLIMIT_NOFILE", (64, 64)),
            ):
                lim = getattr(_posix_resource, lim_name, None)
                if lim is not None:
                    try:
                        _posix_resource.setrlimit(lim, val)
                    except (OSError, ValueError):
                        pass
            # Address space cap (skip gracefully on platforms where AS breaks Python startup)
            rlim_as = getattr(_posix_resource, "RLIMIT_AS", None)
            if rlim_as is not None:
                try:
                    _posix_resource.setrlimit(rlim_as, (mem_b, mem_b))
                except (OSError, ValueError):
                    pass

        return _apply_limits

    def _run_cmd(self, cmd: list[str], cwd: str) -> tuple[int, bool, float, str, str]:
        t0 = time.perf_counter()
        preexec = self._make_preexec()
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=self._minimal_env(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            preexec_fn=preexec,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            stdout, stderr = proc.communicate()
            rc = -9
        wall = time.perf_counter() - t0
        return rc, timed_out, wall, stdout, stderr

    def verify(
        self,
        code: str,
        language: str = "python",
        test_code: str = "",
    ) -> SandboxResult:
        lang = language.lower().strip()
        if not code.strip():
            return SandboxResult(
                passed=False,
                language=lang,
                exit_code=2,
                timed_out=False,
                wall_s=0.0,
                stdout="",
                stderr="No code block found in model output.",
                feedback_summary="No executable code block found in model output.",
            )

        with tempfile.TemporaryDirectory(prefix="harmony_rsi_") as tmpdir:
            if lang in {"c", "c11", "c99"}:
                return self._verify_c11(tmpdir, code, test_code)
            return self._verify_python(tmpdir, code, test_code)

    def _verify_python(self, tmpdir: str, code: str, test_code: str) -> SandboxResult:
        script_path = os.path.join(tmpdir, "candidate.py")
        full_src = code.rstrip() + "\n"
        if test_code.strip():
            full_src += "\n# --- Verification Harness ---\n" + test_code.strip() + "\n"
        with open(script_path, "w", encoding="utf-8") as fh:
            fh.write(full_src)

        rc, timed_out, wall, stdout, stderr = self._run_cmd(
            [self.python_exe, "-I", script_path],
            cwd=tmpdir,
        )
        passed = (rc == 0) and (not timed_out)
        if timed_out:
            raw_fb = f"TimeoutExpired: execution exceeded {self.timeout_s:.1f}s limit."
        elif not passed:
            raw_fb = stderr.strip() or stdout.strip() or f"Process exited with code {rc}."
        else:
            raw_fb = "PASS"
        return SandboxResult(
            passed=passed,
            language="python",
            exit_code=rc,
            timed_out=timed_out,
            wall_s=round(wall, 4),
            stdout=stdout,
            stderr=stderr,
            feedback_summary=truncate_feedback_tokens(raw_fb, self.max_feedback_tokens),
        )

    def _verify_c11(self, tmpdir: str, code: str, test_code: str) -> SandboxResult:
        if not self.c_compiler:
            return SandboxResult(
                passed=False,
                language="c",
                exit_code=127,
                timed_out=False,
                wall_s=0.0,
                stdout="",
                stderr="No C11 compiler (clang/gcc/cc) found in PATH.",
                feedback_summary="No C11 compiler found in PATH.",
            )
        src_path = os.path.join(tmpdir, "candidate.c")
        bin_path = os.path.join(tmpdir, "candidate.exe" if os.name == "nt" else "candidate")
        full_src = code.rstrip() + "\n"
        if test_code.strip():
            full_src += "\n/* --- Verification Harness --- */\n" + test_code.strip() + "\n"
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(full_src)

        t0 = time.perf_counter()
        rc, timed_out, _, c_out, c_err = self._run_cmd(
            [self.c_compiler, "-std=c11", "-O1", "-Wall", src_path, "-o", bin_path, "-lm"],
            cwd=tmpdir,
        )
        if rc != 0 or timed_out:
            wall = time.perf_counter() - t0
            raw_fb = f"CompileError (rc={rc}):\n{c_err.strip() or c_out.strip()}"
            return SandboxResult(
                passed=False,
                language="c",
                exit_code=rc,
                timed_out=timed_out,
                wall_s=round(wall, 4),
                stdout=c_out,
                stderr=c_err,
                feedback_summary=truncate_feedback_tokens(raw_fb, self.max_feedback_tokens),
            )

        rc, timed_out, _, r_out, r_err = self._run_cmd([bin_path], cwd=tmpdir)
        wall = time.perf_counter() - t0
        passed = (rc == 0) and (not timed_out)
        if timed_out:
            raw_fb = f"TimeoutExpired: C11 binary exceeded {self.timeout_s:.1f}s limit."
        elif not passed:
            raw_fb = r_err.strip() or r_out.strip() or f"Binary exited with code {rc}."
        else:
            raw_fb = "PASS"
        return SandboxResult(
            passed=passed,
            language="c",
            exit_code=rc,
            timed_out=timed_out,
            wall_s=round(wall, 4),
            stdout=r_out,
            stderr=r_err,
            feedback_summary=truncate_feedback_tokens(raw_fb, self.max_feedback_tokens),
        )


# ---------------------------------------------------------------------------
# Telemetry Dataclasses & OpenAI Streaming Client
# ---------------------------------------------------------------------------

@dataclass
class RolloutTelemetry:
    rollout_idx: int
    seed: int
    temperature: float
    wall_s: float
    ttft_s: float
    gen_tokens: int
    finish_reason: str
    deepconf: DeepConfStats
    canonical_answer: str
    sandbox_passed: bool | None = None
    sandbox_exit_code: int | None = None
    sandbox_timed_out: bool | None = None
    sandbox_wall_s: float | None = None
    sandbox_feedback: str | None = None
    server_timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class RSIConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    mode: str = "auto"  # auto | code | math | reasoning | deep
    max_rollouts: int = 3
    reasoning_effort: str = ""  # "" => mode-adaptive (low for code, medium for reasoning, high for deep)
    max_tokens: int = 1536
    tau_high: float = DEFAULT_DEEPCONF_TAU_HIGH
    deepconf_window: int = DEFAULT_DEEPCONF_WINDOW
    top_logprobs: int = 5
    base_seed: int = DEFAULT_BASE_SEED
    sandbox_timeout_s: float = DEFAULT_SANDBOX_TIMEOUT_S
    thermal_cap: bool = False
    thermal_cap_c: float = DEFAULT_THERMAL_CAP_C
    http_timeout_s: float = 180.0
    playbook_max_tokens: int = DEFAULT_PLAYBOOK_MAX_TOKENS


@dataclass
class RSIResult:
    mode_resolved: str
    final_answer: str
    canonical_answer: str
    reasoning_text: str
    selected_rollout: int
    early_stopped: bool
    early_stop_reason: str
    thermal_capped: bool
    thermal_c: float | None
    thermal_status: int | None
    playbook_rules: int
    playbook_tokens: int
    playbook_sha256: str
    total_rollouts: int
    total_tokens: int
    total_wall_s: float
    rollouts: list[RolloutTelemetry]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HarmonyRSIClient:
    """Zero-dependency OpenAI SSE client + Verifiable Mobile RSI Orchestrator."""

    def __init__(
        self,
        config: RSIConfig | None = None,
        playbook: PlaybookBundle | None = None,
        sandbox: LocalSandboxVerifier | None = None,
    ) -> None:
        self.cfg = config or RSIConfig()
        self.playbook = playbook or PlaybookBundle.empty(self.cfg.playbook_max_tokens)
        self.sandbox = sandbox or LocalSandboxVerifier(timeout_s=self.cfg.sandbox_timeout_s)
        parsed = urlparse(self.cfg.base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Invalid Harmony base_url: {self.cfg.base_url!r}")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")

    def _open_conn(self, timeout_s: float) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(self._host, self._port, timeout=timeout_s)
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout_s)

    def _headers(self, accept_sse: bool = False) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json"}
        if accept_sse:
            hdrs["Accept"] = "text/event-stream"
        api_key = self.cfg.api_key or os.environ.get("HARMONY_API_KEY", "")
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        return hdrs

    def poll_health(self) -> dict[str, Any]:
        """Query Harmony's GET /health (or /v1/health) cleanly; fail-open on error."""
        for path in ("/health", f"{self._base_path}/health"):
            conn: http.client.HTTPConnection | None = None
            try:
                conn = self._open_conn(timeout_s=1.5)
                conn.request("GET", path, headers=self._headers())
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and body.strip():
                    data = json.loads(body)
                    if isinstance(data, dict):
                        return data
            except Exception:
                continue
            finally:
                if conn is not None:
                    conn.close()
        return {}

    def check_thermal_cap(self) -> tuple[bool, float | None, int | None]:
        """Return (is_capped, thermal_c, thermal_status)."""
        if self.cfg.thermal_cap:
            return True, None, 2
        health = self.poll_health()
        if not health:
            return False, None, None
        t_status_raw = health.get("thermal_status")
        t_status = int(t_status_raw) if isinstance(t_status_raw, (int, float)) else None
        t_c_raw = health.get("thermal_c")
        t_c = float(t_c_raw) if isinstance(t_c_raw, (int, float)) and float(t_c_raw) > 0.0 else None
        capped = False
        if t_status is not None and t_status >= 2:
            capped = True
        if t_c is not None and t_c >= self.cfg.thermal_cap_c:
            capped = True
        return capped, t_c, t_status

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        seed: int,
        reasoning_effort: str,
        max_tokens: int,
        want_logprobs: bool = True,
        top_p: float = 0.95,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Stream POST /v1/chat/completions and parse content, reasoning & logprobs."""
        top_lp = max(0, min(5, int(self.cfg.top_logprobs))) if want_logprobs else 0
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "temperature": temperature,
            "max_completion_tokens": max_tokens,
            "seed": seed,
            "reasoning_effort": reasoning_effort,
            "logprobs": bool(want_logprobs),
        }
        if temperature > 0.0:
            payload["top_p"] = top_p
            payload["top_k"] = top_k
        if want_logprobs and top_lp > 0:
            payload["top_logprobs"] = top_lp

        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        endpoint = f"{self._base_path}/chat/completions"

        t0 = time.perf_counter()
        ttft_s: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        token_lps: list[float] = []
        finish_reason = "stop"
        last_timings: dict[str, Any] = {}
        gen_tokens = 0

        conn = self._open_conn(timeout_s=self.cfg.http_timeout_s)
        try:
            conn.request("POST", endpoint, body=body_bytes, headers=self._headers(accept_sse=True))
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Harmony HTTP {resp.status}: {err_body[:400]}")

            ctype = (resp.getheader("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                # Non-streaming JSON fallback
                raw = resp.read().decode("utf-8", errors="replace")
                ttft_s = time.perf_counter() - t0
                obj = json.loads(raw)
                choice = (obj.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content_parts.append(str(msg.get("content") or ""))
                reasoning_parts.append(str(msg.get("reasoning_content") or ""))
                finish_reason = str(choice.get("finish_reason") or "stop")
                lp_content = ((choice.get("logprobs") or {}).get("content")) or []
                for item in lp_content:
                    if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
                        token_lps.append(float(item["logprob"]))
                usage = obj.get("usage") or {}
                gen_tokens = int(usage.get("completion_tokens") or len(token_lps))
                if isinstance(obj.get("timings"), dict):
                    last_timings = obj["timings"]
            else:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if isinstance(chunk.get("timings"), dict):
                        last_timings = chunk["timings"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    rc_txt = delta.get("reasoning_content")
                    ct_txt = delta.get("content")
                    if rc_txt:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        reasoning_parts.append(str(rc_txt))
                        gen_tokens += 1
                    if ct_txt:
                        if ttft_s is None:
                            ttft_s = time.perf_counter() - t0
                        content_parts.append(str(ct_txt))
                        gen_tokens += 1
                    lp_items = ((c0.get("logprobs") or {}).get("content")) or []
                    for item in lp_items:
                        if isinstance(item, dict) and isinstance(item.get("logprob"), (int, float)):
                            token_lps.append(float(item["logprob"]))
                    fr = c0.get("finish_reason")
                    if fr is not None:
                        finish_reason = str(fr)
        finally:
            conn.close()

        wall_s = time.perf_counter() - t0
        if isinstance(last_timings.get("gen_tokens"), (int, float)) and int(last_timings["gen_tokens"]) > 0:
            gen_tokens = int(last_timings["gen_tokens"])
        elif len(token_lps) > gen_tokens:
            gen_tokens = len(token_lps)

        reasoning_text, answer_text = split_think_and_answer(
            "".join(content_parts), "".join(reasoning_parts)
        )
        return {
            "reasoning_text": reasoning_text,
            "answer_text": answer_text,
            "token_logprobs": token_lps,
            "finish_reason": finish_reason,
            "wall_s": wall_s,
            "ttft_s": ttft_s if ttft_s is not None else wall_s,
            "gen_tokens": gen_tokens,
            "timings": last_timings,
        }

    def _resolve_mode(self, prompt: str, test_code: str) -> tuple[str, str]:
        mode = self.cfg.mode.lower().strip()
        if mode == "deep":
            base_domain = "code" if test_code.strip() else self._infer_domain(prompt)
            effort = self.cfg.reasoning_effort or "high"
            return base_domain, effort
        if mode in {"code", "math", "reasoning"}:
            default_eff = "low" if mode == "code" else "medium"
            return mode, (self.cfg.reasoning_effort or default_eff)
        # auto
        if test_code.strip():
            return "code", (self.cfg.reasoning_effort or "low")
        inferred = self._infer_domain(prompt)
        default_eff = "low" if inferred == "code" else "medium"
        return inferred, (self.cfg.reasoning_effort or default_eff)

    @staticmethod
    def _infer_domain(prompt: str) -> str:
        low = prompt.lower()
        code_hits = any(
            kw in low
            for kw in ("def ", "write a python", "write a c11", "function ", "implement ", "algorithm", "```")
        )
        if code_hits:
            return "code"
        math_hits = any(
            kw in low
            for kw in ("prove ", "solve for", "integral", "modulo", "polynomial", "\\boxed", "remainder")
        )
        if math_hits:
            return "math"
        return "reasoning"

    def solve(
        self,
        prompt: str,
        *,
        test_code: str = "",
        language: str = "python",
    ) -> RSIResult:
        """Run domain-adaptive verifiable mobile RSI over Harmony's /v1 server."""
        t_start = time.perf_counter()
        domain, effort = self._resolve_mode(prompt, test_code)
        thermal_capped, thermal_c, thermal_status = self.check_thermal_cap()
        eff_max_rollouts = 1 if thermal_capped else max(1, min(8, int(self.cfg.max_rollouts)))

        sys_prompt = build_system_prompt(domain, self.playbook)
        pb_rules = self.playbook.rule_count(domain)
        pb_tokens = self.playbook.token_count(domain)
        pb_sha = self.playbook.sha256(domain)

        if domain == "code":
            return self._solve_code_rsi(
                prompt=prompt,
                sys_prompt=sys_prompt,
                effort=effort,
                eff_max_rollouts=eff_max_rollouts,
                test_code=test_code,
                language=language,
                thermal_capped=thermal_capped,
                thermal_c=thermal_c,
                thermal_status=thermal_status,
                pb_rules=pb_rules,
                pb_tokens=pb_tokens,
                pb_sha=pb_sha,
                t_start=t_start,
            )

        return self._solve_deepconf_rsi(
            domain=domain,
            prompt=prompt,
            sys_prompt=sys_prompt,
            effort=effort,
            eff_max_rollouts=eff_max_rollouts,
            thermal_capped=thermal_capped,
            thermal_c=thermal_c,
            thermal_status=thermal_status,
            pb_rules=pb_rules,
            pb_tokens=pb_tokens,
            pb_sha=pb_sha,
            t_start=t_start,
        )

    def _solve_code_rsi(
        self,
        *,
        prompt: str,
        sys_prompt: str,
        effort: str,
        eff_max_rollouts: int,
        test_code: str,
        language: str,
        thermal_capped: bool,
        thermal_c: float | None,
        thermal_status: int | None,
        pb_rules: int,
        pb_tokens: int,
        pb_sha: str,
        t_start: float,
    ) -> RSIResult:
        """S* execution-grounded Code RSI: greedy R1 -> sandbox -> stderr repair."""
        # Prefix stays byte-stable [system (L0), user (L1)] across sequential repair turns!
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]
        rollouts: list[RolloutTelemetry] = []
        answers: list[tuple[str, str]] = []
        selected_idx = 0
        early_stopped = False
        early_reason = "max_rollouts"

        for r_idx in range(eff_max_rollouts):
            temp = 0.0 if r_idx == 0 else 0.4
            seed = self.cfg.base_seed + r_idx
            res = self.chat_stream(
                messages,
                temperature=temp,
                seed=seed,
                reasoning_effort=effort,
                max_tokens=self.cfg.max_tokens,
                want_logprobs=True,
            )
            dc = compute_deepconf_stats(
                res["token_logprobs"],
                tau_high=self.cfg.tau_high,
                window_size=self.cfg.deepconf_window,
                finish_reason=res["finish_reason"],
            )
            lang_found, code_src = extract_code_block(res["answer_text"], preferred_lang=language)
            sb = self.sandbox.verify(code_src, language=lang_found, test_code=test_code)

            rt = RolloutTelemetry(
                rollout_idx=r_idx,
                seed=seed,
                temperature=temp,
                wall_s=round(res["wall_s"], 4),
                ttft_s=round(res["ttft_s"], 4),
                gen_tokens=res["gen_tokens"],
                finish_reason=res["finish_reason"],
                deepconf=dc,
                canonical_answer=code_src,
                sandbox_passed=sb.passed,
                sandbox_exit_code=sb.exit_code,
                sandbox_timed_out=sb.timed_out,
                sandbox_wall_s=sb.wall_s,
                sandbox_feedback=sb.feedback_summary,
                server_timings=res["timings"],
            )
            rollouts.append(rt)
            answers.append((res["answer_text"], res["reasoning_text"]))
            selected_idx = r_idx

            if sb.passed:
                early_stopped = r_idx < (eff_max_rollouts - 1) or (eff_max_rollouts == 1 and not thermal_capped)
                early_reason = "sandbox_pass"
                break

            if r_idx + 1 < eff_max_rollouts:
                # Append assistant candidate + concise <=120-tok stderr repair request
                # so Harmony's Q4PC L0/L1/L2 prefix cache reuses all prior tokens!
                messages.append({"role": "assistant", "content": res["answer_text"]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Verification failed (exit_code={sb.exit_code}). "
                            f"Fix the bug and return a complete corrected fenced code block.\n"
                            f"Error:\n{sb.feedback_summary}"
                        ),
                    }
                )
        else:
            if thermal_capped:
                early_reason = "thermal_cap"

        final_ans, final_reason = answers[selected_idx]
        total_tokens = sum(r.gen_tokens for r in rollouts)
        return RSIResult(
            mode_resolved="code",
            final_answer=final_ans,
            canonical_answer=rollouts[selected_idx].canonical_answer,
            reasoning_text=final_reason,
            selected_rollout=selected_idx,
            early_stopped=early_stopped,
            early_stop_reason=early_reason,
            thermal_capped=thermal_capped,
            thermal_c=thermal_c,
            thermal_status=thermal_status,
            playbook_rules=pb_rules,
            playbook_tokens=pb_tokens,
            playbook_sha256=pb_sha,
            total_rollouts=len(rollouts),
            total_tokens=total_tokens,
            total_wall_s=round(time.perf_counter() - t_start, 4),
            rollouts=rollouts,
        )

    def _solve_deepconf_rsi(
        self,
        *,
        domain: str,
        prompt: str,
        sys_prompt: str,
        effort: str,
        eff_max_rollouts: int,
        thermal_capped: bool,
        thermal_c: float | None,
        thermal_status: int | None,
        pb_rules: int,
        pb_tokens: int,
        pb_sha: str,
        t_start: float,
    ) -> RSIResult:
        """DeepConf confidence early-stop + confidence-weighted majority vote."""
        # Identical [system (L0), user (L1)] messages on every rollout -> <80ms Q4PC L1 hit!
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]
        rollouts: list[RolloutTelemetry] = []
        answers: list[tuple[str, str]] = []
        early_stopped = False
        early_reason = "thermal_cap" if thermal_capped else "deepconf_vote"

        for r_idx in range(eff_max_rollouts):
            temp = 0.0 if r_idx == 0 else 0.6
            seed = self.cfg.base_seed + r_idx
            res = self.chat_stream(
                messages,
                temperature=temp,
                seed=seed,
                reasoning_effort=effort,
                max_tokens=self.cfg.max_tokens,
                want_logprobs=True,
                top_p=0.95,
                top_k=20,
            )
            dc = compute_deepconf_stats(
                res["token_logprobs"],
                tau_high=self.cfg.tau_high,
                window_size=self.cfg.deepconf_window,
                finish_reason=res["finish_reason"],
            )
            canon = extract_canonical_answer(res["answer_text"], domain=domain)
            rollouts.append(
                RolloutTelemetry(
                    rollout_idx=r_idx,
                    seed=seed,
                    temperature=temp,
                    wall_s=round(res["wall_s"], 4),
                    ttft_s=round(res["ttft_s"], 4),
                    gen_tokens=res["gen_tokens"],
                    finish_reason=res["finish_reason"],
                    deepconf=dc,
                    canonical_answer=canon,
                    server_timings=res["timings"],
                )
            )
            answers.append((res["answer_text"], res["reasoning_text"]))

            if r_idx == 0 and dc.confident_early_stop:
                early_stopped = True
                early_reason = "deepconf_tau_high"
                break

        # Confidence-weighted majority vote across completed rollouts (ignoring empty/truncated if valid exists)
        vote_weights: dict[str, float] = {}
        best_idx_for_ans: dict[str, tuple[float, int]] = {}
        valid_rollouts = [r for r in rollouts if r.finish_reason == "stop" and r.canonical_answer]
        pool = valid_rollouts if valid_rollouts else rollouts

        for r in pool:
            key = r.canonical_answer
            w = r.deepconf.vote_weight
            vote_weights[key] = vote_weights.get(key, 0.0) + w
            prev = best_idx_for_ans.get(key)
            if prev is None or w > prev[0]:
                best_idx_for_ans[key] = (w, r.rollout_idx)

        winning_key = max(
            vote_weights.keys(),
            key=lambda k: (vote_weights[k], -best_idx_for_ans[k][1]),
        )
        selected_idx = best_idx_for_ans[winning_key][1]
        final_ans, final_reason = answers[selected_idx]
        total_tokens = sum(r.gen_tokens for r in rollouts)

        return RSIResult(
            mode_resolved=domain,
            final_answer=final_ans,
            canonical_answer=winning_key,
            reasoning_text=final_reason,
            selected_rollout=selected_idx,
            early_stopped=early_stopped,
            early_stop_reason=early_reason,
            thermal_capped=thermal_capped,
            thermal_c=thermal_c,
            thermal_status=thermal_status,
            playbook_rules=pb_rules,
            playbook_tokens=pb_tokens,
            playbook_sha256=pb_sha,
            total_rollouts=len(rollouts),
            total_tokens=total_tokens,
            total_wall_s=round(time.perf_counter() - t_start, 4),
            rollouts=rollouts,
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="harmony_rsi.py",
        description="Harmony On-Device Verifiable ACE/GEPA RSI Client (Zero-Dependency Python 3.10+)",
    )
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Harmony OpenAI server base URL")
    p.add_argument("--api-key", default="", help="Optional Bearer token (or HARMONY_API_KEY env)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model ID passed to /v1/chat/completions")
    p.add_argument(
        "--mode",
        choices=("auto", "code", "math", "reasoning", "deep"),
        default="auto",
        help="RSI verification strategy",
    )
    p.add_argument("--prompt", default="", help="Prompt text (or pass --prompt-file / stdin)")
    p.add_argument("--prompt-file", default="", help="Path to UTF-8 prompt file")
    p.add_argument("--test-code", default="", help="Inline Python/C11 verification harness for code mode")
    p.add_argument("--test-file", default="", help="Path to verification test file for code mode")
    p.add_argument("--language", choices=("python", "c"), default="python", help="Code sandbox language")
    p.add_argument("--playbook", default="", help="Optional ACE/GEPA JSON or text playbook (<= 150 tok/domain)")
    p.add_argument("--max-playbook-tokens", type=int, default=DEFAULT_PLAYBOOK_MAX_TOKENS)
    p.add_argument("--max-rollouts", type=int, default=3, help="Max RSI rollouts (1..3 recommended on mobile)")
    p.add_argument("--reasoning-effort", default="", choices=("", "none", "off", "low", "medium", "high", "xhigh"))
    p.add_argument("--max-tokens", type=int, default=1536, help="max_completion_tokens per rollout")
    p.add_argument("--tau-high", type=float, default=DEFAULT_DEEPCONF_TAU_HIGH, help="DeepConf early-stop threshold")
    p.add_argument("--sandbox-timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT_S, help="Sandbox timeout seconds")
    p.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Base deterministic seed")
    p.add_argument("--thermal-cap", action="store_true", help="Force max_rollouts=1 thermal cap")
    p.add_argument("--thermal-cap-c", type=float, default=DEFAULT_THERMAL_CAP_C, help="Auto-cap SoC die temp (C)")
    p.add_argument("--json", action="store_true", help="Emit structured JSON telemetry report to stdout")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as fh:
            prompt = fh.read()
    elif not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read()
    if not prompt.strip():
        print("Error: --prompt, --prompt-file, or stdin input is required.", file=sys.stderr)
        return 2

    test_code = args.test_code
    if args.test_file:
        with open(args.test_file, "r", encoding="utf-8") as fh:
            test_code = fh.read()

    playbook = (
        PlaybookBundle.from_file(
            args.playbook,
            default_domain=args.mode if args.mode in BASE_SYSTEM_PROMPTS else "reasoning",
            max_tokens=args.max_playbook_tokens,
            strict=True,
        )
        if args.playbook
        else PlaybookBundle.empty(args.max_playbook_tokens)
    )

    cfg = RSIConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        mode=args.mode,
        max_rollouts=args.max_rollouts,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        tau_high=args.tau_high,
        base_seed=args.seed,
        sandbox_timeout_s=args.sandbox_timeout,
        thermal_cap=args.thermal_cap,
        thermal_cap_c=args.thermal_cap_c,
        playbook_max_tokens=args.max_playbook_tokens,
    )
    client = HarmonyRSIClient(config=cfg, playbook=playbook)
    result = client.solve(prompt, test_code=test_code, language=args.language)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.final_answer)
        print(
            f"\n[harmony_rsi] mode={result.mode_resolved} rollouts={result.total_rollouts} "
            f"selected={result.selected_rollout} reason={result.early_stop_reason} "
            f"tokens={result.total_tokens} wall={result.total_wall_s:.2f}s "
            f"playbook_rules={result.playbook_rules} thermal_cap={result.thermal_capped}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
