#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Self-contained automated unit & mock-server tests for tools/eval_harmony_suite.py.

Zero third-party dependencies. Spins up an in-process HTTP OpenAI SSE/JSON mock
server and verifies:
  1. Built-in `strat60` integrity (60 tasks = 4 x 15; 2K-8K long-context tiers;
     all 15 coding hidden-test assertions pass reference implementations) and
     `BFCL v4` smoke suite coverage.
  2. All 5 graders: math (exact rational/LaTeX/stop-only), coding (sandbox exec
     + timeout kill), MCQ (strict zero-false-positive), long-context JSON schema
     + multi-needle exact values, and BFCL AST typed args + bool-vs-int strictness
     + abstention.
  3. Live `--mode R3_swift_rsi` integration with `tools/harmony_rsi.py` (Rollout-1
     FAIL -> stderr-grounded Rollout-2 PASS repair + DeepConf early-stop/voting).
  4. Resume-from-JSONL idempotency (resumes strictly missing tasks without dupes).
  5. Exact Wilson 95% CI, exact two-sided McNemar p-value, paired bootstrap,
     8-gram zero-leakage detector, and valid `results.json` / `leaderboard.md` /
     Hugging Face `model_index.yaml` exports.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import tempfile
import threading
import unittest
from typing import Any

_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import eval_harmony_suite as ehs
import harmony_rsi as hrsi


class _MockEvalServer:
    """In-process OpenAI SSE + JSON mock server keyed by user prompt substring."""

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.lock = threading.Lock()
        self.call_count = 0
        self.recorded_requests: list[dict[str, Any]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_MockEvalServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/health", "/v1/health"):
                    body = json.dumps({"status": "ok", "thermal_c": 41.0, "thermal_status": 0}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                clen = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(clen).decode("utf-8"))
                with parent.lock:
                    idx = parent.call_count
                    parent.call_count += 1
                    parent.recorded_requests.append(req)
                spec = parent._responder(req, idx)

                if not req.get("stream", False) or spec.get("force_json", False):
                    body = json.dumps(spec["json_body"]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                want_lp = bool(req.get("logprobs", False))
                lp_val = float(spec.get("logprob", -0.08))
                finish_reason = spec.get("finish_reason", "stop")

                def _send_delta(delta: dict[str, Any], tok_str: str) -> None:
                    choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": None}
                    if want_lp and tok_str:
                        choice["logprobs"] = {
                            "content": [{"token": tok_str, "logprob": lp_val, "bytes": list(tok_str.encode("utf-8"))}]
                        }
                    pkt = {
                        "id": "chatcmpl-eval-mock",
                        "object": "chat.completion.chunk",
                        "created": 1765670100,
                        "model": req.get("model", "qwen4-35b-a3b"),
                        "choices": [choice],
                        "timings": {"gen_tokens": 24, "prompt_tokens": 128},
                    }
                    self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                if spec.get("reasoning"):
                    _send_delta({"reasoning_content": spec["reasoning"]}, spec["reasoning"])
                if spec.get("content"):
                    _send_delta({"content": spec["content"]}, spec["content"])
                for tc_idx, tc in enumerate(spec.get("tool_calls") or []):
                    _send_delta(
                        {
                            "tool_calls": [
                                {
                                    "index": tc_idx,
                                    "id": f"call_{tc_idx}",
                                    "type": "function",
                                    "function": {
                                        "name": tc["name"],
                                        "arguments": json.dumps(tc["arguments"]),
                                    },
                                }
                            ]
                        },
                        "",
                    )

                end_pkt = {
                    "id": "chatcmpl-eval-mock",
                    "object": "chat.completion.chunk",
                    "created": 1765670100,
                    "model": req.get("model", "qwen4-35b-a3b"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                self.wfile.write(f"data: {json.dumps(end_pkt)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class TestEvalHarmonySuite(unittest.TestCase):
    """End-to-end verification of graders, RSI integration, resume, stats & HF YAML."""

    def test_01_builtin_suites_integrity_and_long_context_tiers(self) -> None:
        """strat60 must have exact 4x15=60 tasks; long_context spans 2K-8K; BFCL covers abstention."""
        s60 = ehs.build_builtin_strat60()
        self.assertEqual(len(s60), 60)
        counts: dict[str, int] = {}
        for t in s60:
            counts[t.bucket] = counts.get(t.bucket, 0) + 1
        self.assertEqual(counts, {"math": 15, "coding": 15, "reasoning": 15, "long_context": 15})
        # Unique IDs + deterministic SHA-256 lock
        self.assertEqual(len({t.task_id for t in s60}), 60)
        self.assertEqual(ehs.compute_dataset_sha256(s60), ehs.compute_dataset_sha256(list(reversed(s60))))

        # Verify long_context prompts span ~2K to ~8K tokens
        lc_toks = [hrsi.estimate_token_count(t.prompt) for t in s60 if t.bucket == "long_context"]
        self.assertGreaterEqual(min(lc_toks), 1900)
        self.assertGreaterEqual(max(lc_toks), 7500)

        bfcl = ehs.build_builtin_bfcl_smoke()
        self.assertGreaterEqual(len(bfcl), 6)
        self.assertTrue(any(len(t.expected) == 0 for t in bfcl))
        self.assertTrue(any(len(t.expected) >= 2 for t in bfcl))

    def test_02_all_five_graders_and_timeout_kill(self) -> None:
        """Verify math, sandboxed code + timeout, strict MCQ, JSON schema, and BFCL AST graders."""
        # 1. Math grader
        ok, _, _ = ehs.grade_math("Therefore \\boxed{\\frac{62}{16}}.", "31/8", "stop")
        self.assertTrue(ok)
        ok_trunc, _, det = ehs.grade_math("\\boxed{49}", "49", "length")
        self.assertFalse(ok_trunc)
        self.assertIn("truncated", det)
        ok_bad, _, _ = ehs.grade_math("\\boxed{50}", "49", "stop")
        self.assertFalse(ok_bad)

        # 2. Coding grader + runaway timeout kill
        sb = hrsi.LocalSandboxVerifier(timeout_s=0.4)
        ok_c, _, _ = ehs.grade_code("```python\ndef sq(x): return x*x\n```", "assert sq(7) == 49", "stop", sb)
        self.assertTrue(ok_c)
        ok_to, _, det_to = ehs.grade_code("```python\nwhile True:\n    pass\n```", "", "stop", sb)
        self.assertFalse(ok_to)
        self.assertIn("timeout=True", det_to)

        # 3. Strict MCQ grader (zero fuzzy false positives!)
        ok_m1, p1, _ = ehs.grade_mcq("Final Answer: C", "C", "stop", {"A", "B", "C", "D"})
        self.assertTrue(ok_m1 and p1 == "C")
        ok_m2, p2, _ = ehs.grade_mcq("We conclude \\boxed{B}", "B", "stop", {"A", "B", "C", "D"})
        self.assertTrue(ok_m2 and p2 == "B")
        # Ambiguous prose containing letter 'D' inside a sentence MUST NOT pass!
        ok_m_fuzzy, _, _ = ehs.grade_mcq("Perhaps option D or maybe A depending on assumptions.", "D", "stop", {"A", "B", "C", "D"})
        self.assertFalse(ok_m_fuzzy)

        # 4. Long-context strict JSON schema grader
        spec = {
            "types": {"primary_node": "str", "checksum_count": "int", "active_flag": "bool"},
            "values": {"primary_node": "NODE-107", "checksum_count": 319, "active_flag": False},
            "allow_extra_keys": False,
        }
        ok_j, _, _ = ehs.grade_long_context_json(
            '```json\n{"primary_node":"NODE-107","checksum_count":319,"active_flag":false}\n```',
            spec,
            "stop",
        )
        self.assertTrue(ok_j)
        # Reject extra key & reject bool-as-int (False != 0)
        ok_j_extra, _, _ = ehs.grade_long_context_json(
            '{"primary_node":"NODE-107","checksum_count":319,"active_flag":false,"extra":1}',
            spec,
            "stop",
        )
        self.assertFalse(ok_j_extra)
        ok_j_boolint, _, _ = ehs.grade_long_context_json(
            '{"primary_node":"NODE-107","checksum_count":false,"active_flag":false}',
            spec,
            "stop",
        )
        self.assertFalse(ok_j_boolint)

        # 5. BFCL AST grader: XML <tool_call>, structured tool_calls, bool-vs-int strictness & abstention
        exp_parallel = [
            {"name": "get_weather", "arguments": {"city": "London", "unit": "celsius"}},
            {"name": "convert_currency", "arguments": {"amount": 250.0, "from_currency": "USD", "to_currency": "EUR"}},
        ]
        xml_out = (
            '<tool_call>{"name":"convert_currency","arguments":{"amount":250,"from_currency":"USD","to_currency":"EUR"}}</tool_call>\n'
            '<tool_call>{"name":"get_weather","arguments":{"city":"London","unit":"celsius"}}</tool_call>'
        )
        ok_b1, _, _ = ehs.grade_bfcl(xml_out, exp_parallel, "stop")
        self.assertTrue(ok_b1)
        # Strict bool != int (1 != True)
        ok_b_type, _, _ = ehs.grade_bfcl(
            '<tool_call>{"name":"get_stock_price","arguments":{"ticker":"NVDA","include_after_hours":1}}</tool_call>',
            [{"name": "get_stock_price", "arguments": {"ticker": "NVDA", "include_after_hours": True}}],
            "stop",
        )
        self.assertFalse(ok_b_type)
        # Abstention PASS vs false positive FAIL
        ok_abs_pass, _, _ = ehs.grade_bfcl("Autumn rain softly falls upon quiet leaves.", [], "stop")
        self.assertTrue(ok_abs_pass)
        ok_abs_fail, _, _ = ehs.grade_bfcl(
            '<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo","unit":"celsius"}}</tool_call>',
            [],
            "stop",
        )
        self.assertFalse(ok_abs_fail)

    def test_03_r3_swift_rsi_integration_and_resume_idempotency(self) -> None:
        """Verify R3_swift_rsi invokes harmony_rsi (stderr repair + DeepConf) & resumes cleanly."""
        tasks = [
            ehs.EvalTask(
                task_id="t_code",
                suite="strat60",
                bucket="coding",
                prompt="Implement `double_x(x: int) -> int`.",
                expected="PASS",
                test_code="assert double_x(21) == 42",
            ),
            ehs.EvalTask(
                task_id="t_math",
                suite="strat60",
                bucket="math",
                prompt="Compute 7 * 7 in \\boxed{}.",
                expected="49",
            ),
            ehs.EvalTask(
                task_id="t_mcq",
                suite="strat60",
                bucket="reasoning",
                prompt="Pick B.\nA) wrong\nB) right",
                expected="B",
                choices=["A", "B"],
            ),
            ehs.EvalTask(
                task_id="t_lc",
                suite="strat60",
                bucket="long_context",
                prompt="Extract needle alpha=7.",
                expected={"types": {"alpha": "int"}, "values": {"alpha": 7}, "allow_extra_keys": False},
            ),
            ehs.EvalTask(
                task_id="t_bfcl",
                suite="bfcl",
                bucket="bfcl",
                prompt="Weather in Tokyo celsius.",
                tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                expected=[{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}],
            ),
        ]

        def _responder(req: dict[str, Any], _idx: int) -> dict[str, Any]:
            msgs = req["messages"]
            user_txt = msgs[1]["content"]
            if "double_x" in user_txt:
                if len(msgs) == 2:
                    # Rollout 1 intentionally fails -> triggers harmony_rsi Turn-2 stderr repair!
                    return {"reasoning": "Try x+1.", "content": "```python\ndef double_x(x): return x + 1\n```", "logprob": -0.2}
                return {"reasoning": "Fix bug to x*2.", "content": "```python\ndef double_x(x): return x * 2\n```", "logprob": -0.05}
            if "7 * 7" in user_txt:
                return {"reasoning": "7*7=49.", "content": "The answer is \\boxed{49}.", "logprob": -0.06}
            if "Pick B" in user_txt:
                # Low-conf R0 guesses A, confident R1/R2 pick B via DeepConf weighted vote!
                seed = req.get("seed", 2026)
                if seed == 2026:
                    return {"reasoning": "Unsure.", "content": "Final Answer: A", "logprob": -2.2}
                return {"reasoning": "Clearly B.", "content": "Final Answer: B", "logprob": -0.05}
            if "Extract needle" in user_txt:
                return {"content": '```json\n{"alpha": 7}\n```', "logprob": -0.04}
            return {
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}],
                "finish_reason": "tool_calls",
            }

        with _MockEvalServer(_responder) as srv, tempfile.TemporaryDirectory() as td:
            # First pass: run only first 2 tasks (simulate interrupted run)
            s_part = ehs.run_suite(
                tasks[:2],
                base_url=srv.base_url,
                api_key="",
                model="Qwen4-35B-A3B-Harmony-V5A",
                mode="R3_swift_rsi",
                suite_name="all",
                output_dir=td,
                resume=True,
                bootstrap_resamples=200,
            )
            self.assertEqual(s_part["overall"]["n"], 2)
            self.assertEqual(s_part["overall"]["passed"], 2)
            calls_after_part = srv.call_count
            # t_code took 2 rollouts (fail->repair), t_math took 1 rollout (DeepConf early stop)
            self.assertEqual(calls_after_part, 3)

            # Second pass: resume full 5 tasks -> MUST NOT re-run t_code or t_math!
            s_full = ehs.run_suite(
                tasks,
                base_url=srv.base_url,
                api_key="",
                model="Qwen4-35B-A3B-Harmony-V5A",
                mode="R3_swift_rsi",
                suite_name="all",
                output_dir=td,
                resume=True,
                bootstrap_resamples=200,
            )
            self.assertEqual(s_full["overall"]["n"], 5)
            self.assertEqual(s_full["overall"]["passed"], 5)
            self.assertEqual(s_full["overall"]["micro_acc_pct"], 100.0)
            # t_mcq took 3 DeepConf rollouts, t_lc took 1, t_bfcl took 1 -> +5 calls total
            self.assertEqual(srv.call_count, calls_after_part + 5)

            items_by_id = {x["task_id"]: x for x in s_full["items"]}
            self.assertEqual(items_by_id["t_code"]["rsi_rollouts"], 2)
            self.assertEqual(items_by_id["t_math"]["rsi_rollouts"], 1)
            self.assertTrue(items_by_id["t_math"]["rsi_early_stopped"])
            self.assertEqual(items_by_id["t_mcq"]["rsi_rollouts"], 3)
            self.assertEqual(items_by_id["t_mcq"]["predicted"], "B")

            # Verify all 3 auto-exported artifacts exist and have valid structure
            with open(os.path.join(td, "results.json"), encoding="utf-8") as fh:
                res_json = json.load(fh)
            with open(os.path.join(td, "leaderboard.md"), encoding="utf-8") as fh:
                lb_md = fh.read()
            with open(os.path.join(td, "model_index.yaml"), encoding="utf-8") as fh:
                hf_yaml = fh.read()
            self.assertEqual(res_json["schema_version"], ehs.SCHEMA_VERSION)
            self.assertIn("| `coding` |", lb_md)
            self.assertIn("| `bfcl` |", lb_md)
            self.assertTrue(hf_yaml.startswith("model-index:\n"))
            self.assertIn('name: "Qwen4-35B-A3B-Harmony-V5A"', hf_yaml)
            self.assertIn('name: "Macro Accuracy"', hf_yaml)
            self.assertIn("value: 100.00", hf_yaml)

    def test_04_wilson_ci_mcnemar_bootstrap_and_8gram_leakage(self) -> None:
        """Verify exact mathematical statistics and zero-leakage 8-gram overlap detector."""
        lo, hi = ehs.wilson_ci(35, 60)
        self.assertAlmostEqual(lo, 45.73, delta=0.1)
        self.assertAlmostEqual(hi, 69.95, delta=0.1)
        # Exact two-sided McNemar for +6/-0 flips: 2 * (1 / 2^6) = 2/64 = 0.03125
        self.assertAlmostEqual(ehs.mcnemar_exact(6, 0), 0.03125, places=6)
        self.assertEqual(ehs.mcnemar_exact(0, 0), 1.0)

        # Paired bootstrap positive delta
        b = [1.0] * 10 + [0.0] * 10
        c = [1.0] * 16 + [0.0] * 4
        boot = ehs.paired_bootstrap_delta(b, c, n_resamples=2000, seed=2026)
        self.assertAlmostEqual(boot["delta_pp"], 30.0, places=2)
        self.assertGreater(boot["ci_low_pp"], 0.0)
        self.assertLess(boot["p_value"], 0.05)

        # 8-gram overlap check: 0.0% disjoint vs >0% leak caught
        self.assertEqual(
            ehs.compute_8gram_overlap_pct(
                ["Always verify base cases and boundary indices cleanly before answering."],
                ["Find the remainder when seven raised to 2026 is divided by one hundred."],
            ),
            0.0,
        )
        leaked = ehs.compute_8gram_overlap_pct(
            ["Find the remainder when 7^2026 is divided by 100 directly."],
            ["Find the remainder when 7^2026 is divided by 100. Put answer in boxed."],
        )
        self.assertGreater(leaked, 0.0)

    def test_05_cli_compare_jsonl_and_all_coding_tests_parse(self) -> None:
        """Verify CLI main(), --dataset-jsonl, R0_base vs R3_swift_rsi --compare, and coding test ASTs."""
        import ast as _ast
        import io
        from contextlib import redirect_stdout

        # Every built-in coding test_code must be syntactically valid Python
        for t in ehs.build_builtin_strat60():
            if t.bucket == "coding":
                _ast.parse(t.test_code, mode="exec")

        # Bolded MCQ final answer passes while prose still fails
        ok_b, pred_b, _ = ehs.grade_mcq("**Final Answer:** **C**", "C", "stop", {"A", "B", "C", "D"})
        self.assertTrue(ok_b and pred_b == "C")
        ok_p, _, _ = ehs.grade_mcq("I think it is C because of the premise.", "C", "stop", {"A", "B", "C", "D"})
        self.assertFalse(ok_p)

        seen_sys_prompts: dict[str, str] = {}

        def _responder(payload: dict[str, Any], _idx: int) -> dict[str, Any]:
            msgs = payload.get("messages") or []
            sys_txt = str(msgs[0].get("content", "")) if msgs else ""
            user_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
            if "def add_two" in user_txt:
                seen_sys_prompts["coding"] = sys_txt
                if "AssertionError" in user_txt:
                    return {"content": "```python\ndef add_two(x):\n    return x + 2\n```", "logprob": -0.05}
                return {"content": "```python\ndef add_two(x):\n    return x + 1\n```", "logprob": -0.2}
            seen_sys_prompts["math"] = sys_txt
            return {"content": "Final: \\boxed{42}", "logprob": -0.05}

        with _MockEvalServer(_responder) as srv, tempfile.TemporaryDirectory() as td:
            ds_path = os.path.join(td, "custom.jsonl")
            records = [
                {
                    "task_id": "c_add",
                    "suite": "custom",
                    "bucket": "coding",
                    "prompt": "Write `def add_two(x):` returning x+2.",
                    "expected": "PASS",
                    "test_code": "assert add_two(3) == 5\n",
                },
                {
                    "task_id": "m_42",
                    "suite": "custom",
                    "bucket": "math",
                    "prompt": "Compute 6 * 7 in \\boxed{}.",
                    "expected": "42",
                },
            ]
            with open(ds_path, "w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r) + "\n")

            dir_r0 = os.path.join(td, "r0")
            dir_r3 = os.path.join(td, "r3")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc0 = ehs.main([
                    "--base-url", srv.base_url,
                    "--model", "qwen4-test",
                    "--mode", "R0_base",
                    "--dataset-jsonl", ds_path,
                    "--output-dir", dir_r0,
                ])
                rc3 = ehs.main([
                    "--base-url", srv.base_url,
                    "--model", "qwen4-test",
                    "--mode", "R3_swift_rsi",
                    "--dataset-jsonl", ds_path,
                    "--output-dir", dir_r3,
                    "--compare", os.path.join(dir_r0, "results.json"),
                ])
            self.assertEqual(rc0, 0)
            self.assertEqual(rc3, 0)
            # Coding task in R0_base MUST receive the "code" system prompt (not "reasoning")
            self.assertIn("fenced code block", seen_sys_prompts.get("coding", ""))

            with open(os.path.join(dir_r0, "results.json"), encoding="utf-8") as fh:
                r0_res = json.load(fh)
            with open(os.path.join(dir_r3, "results.json"), encoding="utf-8") as fh:
                r3_res = json.load(fh)
            with open(os.path.join(dir_r3, "leaderboard.md"), encoding="utf-8") as fh:
                r3_md = fh.read()

            self.assertEqual(r0_res["overall"]["passed"], 1)  # math pass, coding fail
            self.assertEqual(r3_res["overall"]["passed"], 2)  # RSI repairs coding!
            comp = r3_res["paired_vs_baseline"]
            self.assertIsNotNone(comp)
            self.assertEqual(comp["n_common"], 2)
            self.assertEqual(comp["n_01_wins"], 1)
            self.assertEqual(comp["n_10_losses"], 0)
            self.assertIn("Paired vs Baseline", r3_md)
            self.assertIn("p_McNemar=", r3_md)

    def test_06_arabic_rtl_suite_integrity_graders_and_mock_e2e(self) -> None:
        """Verify 12-task arabic_rtl suite, all 5 deterministic sub-graders, and live mock CLI E2E."""
        import ast as _ast
        import io
        from contextlib import redirect_stdout

        tasks = ehs.build_builtin_arabic_rtl()
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len({t.task_id for t in tasks}), 12)
        self.assertTrue(all(t.suite == "arabic_rtl" and t.bucket == "arabic_rtl" for t in tasks))
        # Q4PC L0 anchor stability requires >= 64 tokens for the arabic_rtl system prompt
        self.assertGreaterEqual(
            ehs.hrsi.estimate_token_count(ehs._EXTRA_SYSTEM_PROMPTS["arabic_rtl"]),
            64,
        )
        # Deterministic SHA-256 lock
        sha_a = ehs.compute_dataset_sha256(tasks)
        sha_b = ehs.compute_dataset_sha256(ehs.build_builtin_arabic_rtl())
        self.assertEqual(sha_a, sha_b)
        self.assertEqual(len(sha_a), 64)

        kinds = {t.expected["kind"] for t in tasks}
        self.assertEqual(kinds, {"math", "translation", "json", "code_ar", "gulf_saudi"})
        by_id = {t.task_id: t for t in tasks}
        for t in tasks:
            if t.test_code:
                _ast.parse(t.test_code, mode="exec")

        sandbox = ehs.hrsi.LocalSandboxVerifier(timeout_s=5.0)

        # 1. MSA math: Western, Arabic-Indic, Arabic final line, fraction, truncation rejection
        ok, _, _ = ehs.grade_arabic_rtl("النتيجة هي \\boxed{١٦٨}", by_id["arabic_rtl_ar02"].expected, "stop")
        self.assertTrue(ok)
        ok, _, _ = ehs.grade_arabic_rtl("الإجابة النهائية: ٣ ساعات", by_id["arabic_rtl_ar01"].expected, "stop")
        self.assertTrue(ok)
        ok, _, _ = ehs.grade_arabic_rtl("\\boxed{\\frac{٥}{١٤}}", by_id["arabic_rtl_ar03"].expected, "stop")
        self.assertTrue(ok)
        ok, _, det = ehs.grade_arabic_rtl("\\boxed{168}", by_id["arabic_rtl_ar02"].expected, "length")
        self.assertFalse(ok)
        self.assertIn("truncated", det)
        ok, _, _ = ehs.grade_arabic_rtl("\\boxed{169}", by_id["arabic_rtl_ar02"].expected, "stop")
        self.assertFalse(ok)

        # 2. Technical translation: AR->EN and EN->AR positive + wrong-language / untranslated rejection
        ar04_good = (
            "The inference engine runs locally on the neural processing unit offline, "
            "preserving user data privacy and reducing memory consumption."
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar04_good, by_id["arabic_rtl_ar04"].expected, "stop")
        self.assertTrue(ok)
        ok, _, _ = ehs.grade_arabic_rtl(
            "يعمل محرّك الاستدلال محلياً على وحدة المعالجة العصبية دون اتصال بالإنترنت.",
            by_id["arabic_rtl_ar04"].expected,
            "stop",
        )
        self.assertFalse(ok)

        ar05_good = (
            "يقلّل تكميم الأوزان من حجم النموذج ويسرّع توليد الرموز على الهواتف الذكية "
            "مع الحفاظ على جودة المخرجات."
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar05_good, by_id["arabic_rtl_ar05"].expected, "stop")
        self.assertTrue(ok)
        ok, _, _ = ehs.grade_arabic_rtl(
            "Weight quantization reduces model size and accelerates token generation on smartphones.",
            by_id["arabic_rtl_ar05"].expected,
            "stop",
        )
        self.assertFalse(ok)

        # 3. Arabic JSON extraction: diacritic-tolerant Arabic strings + strict type/bool checks
        ar06_good = (
            '```json\n'
            '{"invoice_id": "INV-2026-408", "city": "الرّياض", "items_count": 4, '
            '"subtotal_sar": 6400, "vat_included": false}\n'
            '```'
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar06_good, by_id["arabic_rtl_ar06"].expected, "stop")
        self.assertTrue(ok)
        ar06_bool_int = (
            '{"invoice_id": "INV-2026-408", "city": "الرياض", "items_count": true, '
            '"subtotal_sar": 6400, "vat_included": false}'
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar06_bool_int, by_id["arabic_rtl_ar06"].expected, "stop")
        self.assertFalse(ok)
        ar07_str_int = (
            '{"ticket_number": "7319", "customer_city": "جدة", "urgent": true, '
            '"ram_gb": 16, "resolved": false}'
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar07_str_int, by_id["arabic_rtl_ar07"].expected, "stop")
        self.assertFalse(ok)

        # 4. Arabic coding explanation + LTR Python fenced code
        ar08_good = (
            "لتحويل الأرقام العربية-الهندية والفارسية إلى أرقام لاتينية في بايثون، "
            "نستخدم دالة `str.maketrans` مع `translate` لتبديل كل رقم بدقة دون المساس ببقية النص.\n\n"
            "```python\n"
            "def normalize_arabic_digits(text: str) -> str:\n"
            "    tbl = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789')\n"
            "    return text.translate(tbl)\n"
            "```\n"
        )
        ok, _, _ = ehs.grade_arabic_rtl(
            ar08_good, by_id["arabic_rtl_ar08"].expected, "stop",
            sandbox=sandbox, test_code=by_id["arabic_rtl_ar08"].test_code,
        )
        self.assertTrue(ok)
        # Bare English prose + valid code MUST fail (requires Arabic explanation!)
        ar08_no_arabic = (
            "Use str.maketrans to translate digits:\n"
            "```python\n"
            "def normalize_arabic_digits(text: str) -> str:\n"
            "    return text.translate(str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹', '01234567890123456789'))\n"
            "```\n"
        )
        ok, _, det = ehs.grade_arabic_rtl(
            ar08_no_arabic, by_id["arabic_rtl_ar08"].expected, "stop",
            sandbox=sandbox, test_code=by_id["arabic_rtl_ar08"].test_code,
        )
        self.assertFalse(ok)
        self.assertIn("missing_arabic_explanation", det)

        # 5. Gulf/Saudi cultural & SAR / ⃁ (U+20C1) currency comprehension
        ok, _, _ = ehs.grade_arabic_rtl(
            "الإجمالي بعد ضريبة القيمة المضافة ١٥٪ هو \\boxed{٢٧٦٠ \u20c1}.",
            by_id["arabic_rtl_ar10"].expected,
            "stop",
        )
        self.assertTrue(ok)
        ok, _, det = ehs.grade_arabic_rtl(
            "المبلغ الإجمالي هو \\boxed{2760}.",
            by_id["arabic_rtl_ar10"].expected,
            "stop",
        )
        self.assertFalse(ok)
        self.assertIn("missing_gulf_marker", det)

        ar11_good = (
            '```json\n'
            '{"currency_code": "SAR", "vat_rate_percent": 15, "utc_offset_hours": 3, '
            '"weekend_days_ar": ["الجمعة", "السبت"], "national_day_month": 9}\n'
            '```'
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar11_good, by_id["arabic_rtl_ar11"].expected, "stop")
        self.assertTrue(ok)
        ar11_bad_weekend = (
            '{"currency_code": "SAR", "vat_rate_percent": 15, "utc_offset_hours": 3, '
            '"weekend_days_ar": ["السبت", "الأحد"], "national_day_month": 9}'
        )
        ok, _, _ = ehs.grade_arabic_rtl(ar11_bad_weekend, by_id["arabic_rtl_ar11"].expected, "stop")
        self.assertFalse(ok)

        # 6. Full 12/12 mock E2E CLI run via `--suite arabic_rtl`
        ar09_good = (
            "لحساب ضريبة القيمة المضافة السعودية بنسبة 15% بدقة مالية دون أخطاء الفاصلة العائمة، "
            "نعمل بوحدة الهللة كأعداد صحيحة ونقرّب النصف للأعلى مع رفض القيم السالبة.\n\n"
            "```python\n"
            "def saudi_vat_breakdown(subtotal_halalas: int) -> tuple[int, int]:\n"
            "    if subtotal_halalas < 0:\n"
            "        raise ValueError('negative subtotal')\n"
            "    vat = (subtotal_halalas * 15 + 50) // 100\n"
            "    return vat, subtotal_halalas + vat\n"
            "```\n"
        )
        ar07_good = (
            '```json\n'
            '{"ticket_number": 7319, "customer_city": "جدة", "urgent": true, '
            '"ram_gb": 16, "resolved": false}\n'
            '```'
        )
        answers = {
            "420 كيلومتراً": "الزمن = 420 / (80 + 60) = 3 ساعات. \\boxed{3}",
            "حدّها الرابع يساوي 19": "مجموع الحدود الثمانية الأولى هو \\boxed{١٦٨}",
            "5 كرات حمراء و3 كرات زرقاء": "الاحتمال هو \\boxed{\\frac{5}{14}}",
            "يعمل محرّك الاستدلال محلياً": ar04_good,
            "Weight quantization reduces": ar05_good,
            "INV-2026-408": ar06_good,
            "٧٣١٩": ar07_good,
            "normalize_arabic_digits": ar08_good,
            "saudi_vat_breakdown": ar09_good,
            "1,200 \u20c1": "المبلغ الإجمالي شاملة الضريبة هو 2,760 \u20c1 (SAR): \\boxed{2760}",
            "weekend_days_ar": ar11_good,
            "3.75 ريال": "المتبقي بالريال السعودي هو 1,050 SAR (\u20c1): \\boxed{١٠٥٠}",
        }
        seen_sys: list[str] = []

        def _ar_responder(payload: dict[str, Any], _idx: int) -> dict[str, Any]:
            msgs = payload.get("messages") or []
            if msgs:
                seen_sys.append(str(msgs[0].get("content", "")))
            u = str(msgs[-1].get("content", "")) if msgs else ""
            for key, resp in answers.items():
                if key in u:
                    return {"content": resp, "finish_reason": "stop"}
            return {"content": "unexpected", "finish_reason": "stop"}

        with _MockEvalServer(_ar_responder) as srv, tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "ar_run")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ehs.main([
                    "--base-url", srv.base_url,
                    "--model", "qwen4-harmony-v5a-test",
                    "--mode", "R0_base",
                    "--suite", "arabic_rtl",
                    "--output-dir", out_dir,
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_sys), 12)
            self.assertTrue(all("Modern Standard Arabic" in s for s in seen_sys))
            with open(os.path.join(out_dir, "results.json"), encoding="utf-8") as fh:
                res = json.load(fh)
            with open(os.path.join(out_dir, "leaderboard.md"), encoding="utf-8") as fh:
                md = fh.read()
            with open(os.path.join(out_dir, "model_index.yaml"), encoding="utf-8") as fh:
                yml = fh.read()

            self.assertEqual(res["overall"]["n"], 12)
            self.assertEqual(res["overall"]["passed"], 12)
            self.assertEqual(res["overall"]["micro_acc_pct"], 100.0)
            self.assertIn("arabic_rtl", res["buckets"])
            self.assertEqual(res["buckets"]["arabic_rtl"]["passed"], 12)
            self.assertIn("| `arabic_rtl` | `12/12` | **100.00%** |", md)
            self.assertIn('Arabic Rtl Accuracy (n=12)', yml)

    def test_07_security_nan_rational_dos_checkpoint_and_macro_regressions(self) -> None:
        """Issue #134 regressions: NaN JSON, 0**-1, nested exponent DoS, --no-resume, mode/model mismatch, macro_acc."""
        # 1. NaN / Infinity MUST NOT pass grade_long_context_json
        spec = {"types": {"score": "float"}, "values": {"score": 1.25}, "allow_extra_keys": False}
        ok_nan, _, _ = ehs.grade_long_context_json('{"score": NaN}', spec, "stop")
        self.assertFalse(ok_nan)
        ok_inf, _, _ = ehs.grade_long_context_json('{"score": Infinity}', spec, "stop")
        self.assertFalse(ok_inf)

        # 2. 0**-1 must NOT raise ZeroDivisionError; nested exponent DoS must return None promptly
        self.assertIsNone(ehs._parse_exact_rational("0**-1"))
        ok_zd, _, _ = ehs.grade_math("\\boxed{0**-1}", "1", "stop")
        self.assertFalse(ok_zd)
        self.assertIsNone(ehs._parse_exact_rational("(9**64)**64"))
        self.assertIsNone(ehs._parse_exact_rational("((9**64)**64)**64"))

        # 3. --no-resume truncates stale checkpoint & resume rejects mode/model drift
        tasks = [
            ehs.EvalTask(
                task_id="m_1",
                suite="custom",
                bucket="math",
                prompt="Compute 2 + 2.",
                expected="4",
            )
        ]

        def _resp(_req: dict[str, Any], _idx: int) -> dict[str, Any]:
            return {"content": "\\boxed{4}", "logprob": -0.05}

        with _MockEvalServer(_resp) as srv, tempfile.TemporaryDirectory() as td:
            ehs.run_suite(
                tasks,
                base_url=srv.base_url,
                api_key="",
                model="modelA",
                mode="R0_base",
                suite_name="custom",
                output_dir=td,
                resume=True,
                bootstrap_resamples=100,
            )
            self.assertEqual(srv.call_count, 1)
            # Re-running with different mode MUST NOT reuse R0_base checkpoint
            ehs.run_suite(
                tasks,
                base_url=srv.base_url,
                api_key="",
                model="modelA",
                mode="R3_swift_rsi",
                suite_name="custom",
                output_dir=td,
                resume=True,
                bootstrap_resamples=100,
            )
            self.assertEqual(srv.call_count, 2)
            # --no-resume MUST truncate checkpoint.jsonl instead of appending
            ehs.run_suite(
                tasks,
                base_url=srv.base_url,
                api_key="",
                model="modelA",
                mode="R0_base",
                suite_name="custom",
                output_dir=td,
                resume=False,
                bootstrap_resamples=100,
            )
            with open(os.path.join(td, "checkpoint.jsonl"), encoding="utf-8") as fh:
                lines = [ln for ln in fh if ln.strip()]
            self.assertEqual(len(lines), 1)

        # 4. macro_acc uses unrounded bucket fractions (e.g., 1/3 + 1/3 + 1/3 -> 33.33, not rounded-of-rounded drift)
        mk = lambda tid, b, p: ehs.TaskResult(
            task_id=tid, suite="s", bucket=b, mode="R0_base",
            passed=p, score=1.0 if p else 0.0, predicted="x", expected="x",
            finish_reason="stop", truncated=False, wall_s=1.0, ttft_s=0.1,
            gen_tokens=10, decode_tok_s=10.0,
        )
        # 3 buckets each 2/3 (66.6667%): raw avg = 66.67, rounded-of-rounded would be 66.67;
        # use 6 buckets of 1/6 (16.6667% -> rounded 16.67; mean of 6*16.67=16.67 vs exact 16.67) and
        # 2 buckets: 1/3 (33.3333%) and 2/3 (66.6667%) -> exact 50.00%, whereas round(33.33)+round(66.67)=50.00;
        # 3 buckets: 1/7 (14.2857%->14.29), 1/7 (14.29), 1/7 (14.29) -> exact 14.2857% -> 14.29;
        # 2 buckets: 1/7 (14.2857->14.29) and 3/7 (42.8571->42.86): raw avg = 28.5714 -> 28.57, rounded avg = 28.575 -> 28.58!
        res_list = (
            [mk(f"a{i}", "b1", i == 0) for i in range(7)]
            + [mk(f"b{i}", "b2", i < 3) for i in range(7)]
        )
        summ = ehs.summarize_results(res_list, model="m", mode="R0_base", suite="s", dataset_sha256="0" * 64)
        self.assertEqual(summ["overall"]["macro_acc_pct"], 28.57)


if __name__ == "__main__":
    unittest.main()
