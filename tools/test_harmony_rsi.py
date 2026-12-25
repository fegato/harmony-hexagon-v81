#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Self-contained automated unit & mock-SSE integration tests for tools/harmony_rsi.py.

Zero third-party dependencies. Spins up an in-process HTTP OpenAI SSE mock
server emitting Harmony-compatible `reasoning_content`, `content`, `logprobs`,
`top_logprobs`, `timings`, and `/health` telemetry.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from typing import Any

# Ensure tools/ is importable regardless of current working directory
_TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import harmony_rsi as hrsi


class _MockHarmonyState:
    """Thread-safe scripted responses & request recorder for mock Harmony server."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.auth_headers: list[str | None] = []
        self.scripted: list[dict[str, Any]] = []
        self.health_payload: dict[str, Any] = {
            "status": "ok",
            "running": True,
            "thermal_c": 42.5,
            "thermal_status": 0,
            "mem_avail_mb": 1800.0,
            "backend": "hexagon-v81",
        }
        self.call_idx = 0

    def next_response(self, req_obj: dict[str, Any], auth: str | None) -> dict[str, Any]:
        with self.lock:
            self.requests.append(req_obj)
            self.auth_headers.append(auth)
            if self.call_idx < len(self.scripted):
                resp = self.scripted[self.call_idx]
            else:
                resp = self.scripted[-1]
            self.call_idx += 1
            return resp


class _MockHarmonyServer:
    """Context manager wrapping an in-process ThreadingHTTPServer on 127.0.0.1:0."""

    def __init__(self) -> None:
        self.state = _MockHarmonyState()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_MockHarmonyServer":
        state = self.state

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if self.path in ("/health", "/v1/health"):
                    body = json.dumps(state.health_payload).encode("utf-8")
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
                raw = self.rfile.read(clen).decode("utf-8")
                req_obj = json.loads(raw)
                spec = state.next_response(req_obj, self.headers.get("Authorization"))

                if spec.get("non_stream", False):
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

                reasoning_chunks: list[tuple[str, float]] = spec.get("reasoning", [])
                content_chunks: list[tuple[str, float]] = spec.get("content", [])
                finish_reason = spec.get("finish_reason", "stop")
                want_lp = bool(req_obj.get("logprobs", False))
                top_k = int(req_obj.get("top_logprobs", 0))

                def _emit(field_name: str, tok: str, lp: float, include_timings: bool) -> None:
                    choice: dict[str, Any] = {
                        "index": 0,
                        "delta": {field_name: tok},
                        "finish_reason": None,
                    }
                    if want_lp:
                        lp_entry: dict[str, Any] = {
                            "token": tok,
                            "logprob": lp,
                            "bytes": list(tok.encode("utf-8")),
                        }
                        if top_k > 0:
                            lp_entry["top_logprobs"] = [
                                {"token": tok, "logprob": lp, "bytes": list(tok.encode("utf-8"))},
                                {"token": "alt", "logprob": lp - 1.5, "bytes": [97, 108, 116]},
                            ][:top_k]
                        choice["logprobs"] = {"content": [lp_entry]}
                    pkt: dict[str, Any] = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "created": 1765670000,
                        "model": req_obj.get("model", "qwen4-35b-a3b"),
                        "choices": [choice],
                    }
                    if include_timings:
                        pkt["timings"] = {
                            "prompt_tokens": 96,
                            "gen_tokens": len(reasoning_chunks) + len(content_chunks),
                            "thermal_c": state.health_payload.get("thermal_c", 42.5),
                            "spec_al": 3.37,
                        }
                    self.wfile.write(f"data: {json.dumps(pkt)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                idx = 0
                for tok, lp in reasoning_chunks:
                    _emit("reasoning_content", tok, lp, idx == 0)
                    idx += 1
                for tok, lp in content_chunks:
                    _emit("content", tok, lp, idx == 0)
                    idx += 1

                final_pkt = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": 1765670000,
                    "model": req_obj.get("model", "qwen4-35b-a3b"),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                self.wfile.write(f"data: {json.dumps(final_pkt)}\n\n".encode("utf-8"))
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


class TestHarmonyRSI(unittest.TestCase):
    """Comprehensive tests for Code RSI, DeepConf, Sandbox Isolation, Playbooks & Thermal."""

    def test_01_code_rsi_rollout1_pass_early_exit(self) -> None:
        """Rollout-1 PASS must execute real Python test and early-exit in 1 rollout."""
        good_code = "```python\ndef fib(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
        test_harness = "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\n"

        with _MockHarmonyServer() as srv:
            srv.state.scripted = [
                {
                    "reasoning": [("Compute iterative Fibonacci cleanly.", -0.08)],
                    "content": [(good_code, -0.05)],
                    "finish_reason": "stop",
                }
            ]
            cfg = hrsi.RSIConfig(
                base_url=srv.base_url,
                api_key="test-secret-token",
                mode="code",
                max_rollouts=3,
            )
            client = hrsi.HarmonyRSIClient(config=cfg)
            res = client.solve("Write a Python function fib(n).", test_code=test_harness)

            self.assertEqual(res.mode_resolved, "code")
            self.assertEqual(res.total_rollouts, 1)
            self.assertTrue(res.early_stopped)
            self.assertEqual(res.early_stop_reason, "sandbox_pass")
            self.assertTrue(res.rollouts[0].sandbox_passed)
            self.assertEqual(res.rollouts[0].sandbox_exit_code, 0)
            self.assertEqual(res.rollouts[0].temperature, 0.0)
            self.assertEqual(res.playbook_rules, 0)
            self.assertEqual(srv.state.auth_headers[0], "Bearer test-secret-token")
            self.assertTrue(srv.state.requests[0]["logprobs"])
            self.assertEqual(srv.state.requests[0]["top_logprobs"], 5)
            # L0 system prompt must exceed Harmony's 64-token sticky Q4PC anchor threshold
            sys_msg = srv.state.requests[0]["messages"][0]["content"]
            self.assertGreaterEqual(hrsi.estimate_token_count(sys_msg), 64)

    def test_02_code_rsi_fail_then_stderr_repair_pass(self) -> None:
        """Rollout-1 FAIL must feed concise stderr into Rollout-2 and preserve L0/L1 prefix."""
        buggy_code = "```python\ndef add_one(x):\n    return x + 2  # off-by-one bug\n```"
        fixed_code = "```python\ndef add_one(x):\n    return x + 1\n```"
        test_harness = "assert add_one(41) == 42, f'expected 42 got {add_one(41)}'\n"

        with _MockHarmonyServer() as srv:
            srv.state.scripted = [
                {
                    "reasoning": [("Drafting add_one.", -0.25)],
                    "content": [(buggy_code, -0.20)],
                    "finish_reason": "stop",
                },
                {
                    "reasoning": [("Fixing off-by-one from AssertionError.", -0.10)],
                    "content": [(fixed_code, -0.05)],
                    "finish_reason": "stop",
                },
            ]
            client = hrsi.HarmonyRSIClient(
                config=hrsi.RSIConfig(base_url=srv.base_url, mode="code", max_rollouts=3)
            )
            res = client.solve("Write a Python function add_one(x).", test_code=test_harness)

            self.assertEqual(res.total_rollouts, 2)
            self.assertEqual(res.selected_rollout, 1)
            self.assertTrue(res.early_stopped)
            self.assertEqual(res.early_stop_reason, "sandbox_pass")
            self.assertFalse(res.rollouts[0].sandbox_passed)
            self.assertIn("expected 42 got 43", res.rollouts[0].sandbox_feedback or "")
            self.assertTrue(res.rollouts[1].sandbox_passed)

            # Verify byte-identical Q4PC L0 (system) & L1 (user) prefix between Rollouts 1 & 2!
            req0_msgs = srv.state.requests[0]["messages"]
            req1_msgs = srv.state.requests[1]["messages"]
            self.assertEqual(req0_msgs[0], req1_msgs[0])
            self.assertEqual(req0_msgs[1], req1_msgs[1])
            self.assertEqual(len(req1_msgs), 4)
            self.assertEqual(req1_msgs[2]["role"], "assistant")
            self.assertEqual(req1_msgs[3]["role"], "user")
            self.assertIn("expected 42 got 43", req1_msgs[3]["content"])
            # Repair error snippet strictly <= 120 tokens
            self.assertLessEqual(
                hrsi.estimate_token_count(res.rollouts[0].sandbox_feedback or ""),
                hrsi.DEFAULT_FEEDBACK_MAX_TOKENS,
            )

    def test_03_deepconf_early_stop_and_weighted_majority_vote(self) -> None:
        """Verify DeepConf early-stop (C_min >= -0.35) vs 3-rollout weighted majority vote."""
        # Case A: High confidence (C_min = -0.12 >= -0.35) -> early-stop in 1 rollout
        with _MockHarmonyServer() as srv:
            srv.state.scripted = [
                {
                    "reasoning": [("Step 1. ", -0.10), ("Step 2. ", -0.14)],
                    "content": [("Final Answer: 42", -0.12)],
                    "finish_reason": "stop",
                }
            ]
            client = hrsi.HarmonyRSIClient(
                config=hrsi.RSIConfig(base_url=srv.base_url, mode="reasoning", max_rollouts=3, tau_high=-0.35)
            )
            res_hi = client.solve("What is 6 * 7?")
            self.assertEqual(res_hi.total_rollouts, 1)
            self.assertTrue(res_hi.early_stopped)
            self.assertEqual(res_hi.early_stop_reason, "deepconf_tau_high")
            self.assertGreaterEqual(res_hi.rollouts[0].deepconf.c_min, -0.35)
            self.assertEqual(res_hi.canonical_answer, "42")

        # Case B: Low confidence on R0 (C_min = -1.80 < -0.35) -> runs 3 rollouts!
        # Rollouts 0 & 2 guess "B" with terrible confidence (-2.50 each -> 2*exp(-2.5) = 0.164),
        # while Rollout 1 derives "C" cleanly with high confidence (-0.08 -> exp(-0.08) = 0.923)!
        # DeepConf confidence-weighted vote MUST pick "C" (selected_rollout = 1)!
        with _MockHarmonyServer() as srv:
            srv.state.scripted = [
                {
                    "reasoning": [("Unsure guess B. ", -2.50)],
                    "content": [("Final Answer: B", -2.50)],
                    "finish_reason": "stop",
                },
                {
                    "reasoning": [("Clear derivation of C. ", -0.08)],
                    "content": [("Final Answer: C", -0.08)],
                    "finish_reason": "stop",
                },
                {
                    "reasoning": [("Also noisy B. ", -2.50)],
                    "content": [("Final Answer: B", -2.50)],
                    "finish_reason": "stop",
                },
            ]
            client = hrsi.HarmonyRSIClient(
                config=hrsi.RSIConfig(
                    base_url=srv.base_url,
                    mode="reasoning",
                    max_rollouts=3,
                    tau_high=-0.35,
                    base_seed=2026,
                )
            )
            res_vote = client.solve("Choose the correct thermodynamic law (A/B/C/D).")
            self.assertEqual(res_vote.total_rollouts, 3)
            self.assertFalse(res_vote.early_stopped)
            self.assertEqual(res_vote.early_stop_reason, "deepconf_vote")
            self.assertEqual(res_vote.canonical_answer, "C")
            self.assertEqual(res_vote.selected_rollout, 1)
            # All 3 rollouts MUST share byte-identical [system, user] messages (Q4PC L1 hit!)
            # and deterministic seeds 2026, 2027, 2028!
            self.assertEqual([r["seed"] for r in srv.state.requests], [2026, 2027, 2028])
            self.assertEqual(srv.state.requests[0]["messages"], srv.state.requests[1]["messages"])
            self.assertEqual(srv.state.requests[0]["messages"], srv.state.requests[2]["messages"])

    def test_04_sandbox_timeout_and_env_isolation(self) -> None:
        """Runaway infinite loop must be killed cleanly and caller secrets must not leak."""
        sb = hrsi.LocalSandboxVerifier(timeout_s=0.4)
        res_to = sb.verify("while True:\n    pass\n", language="python")
        self.assertFalse(res_to.passed)
        self.assertTrue(res_to.timed_out)
        self.assertIn("TimeoutExpired", res_to.feedback_summary)
        self.assertLess(res_to.wall_s, 2.5)

        # Verify stripped environment isolates arbitrary caller env vars
        sb_env = hrsi.LocalSandboxVerifier(timeout_s=3.0)
        os.environ["HARMONY_TEST_CANARY_SECRET"] = "must_not_leak"
        try:
            res_env = sb_env.verify(
                "import os\nassert 'HARMONY_TEST_CANARY_SECRET' not in os.environ\n",
                language="python",
            )
            self.assertTrue(
                res_env.passed,
                msg=f"rc={res_env.exit_code} timed_out={res_env.timed_out} fb={res_env.feedback_summary!r} stderr={res_env.stderr!r}",
            )
        finally:
            os.environ.pop("HARMONY_TEST_CANARY_SECRET", None)

    def test_05_playbook_budget_and_default_empty(self) -> None:
        """Default playbook has 0 rules; <=150 tok accepted; >150 tok rejected strictly."""
        empty = hrsi.PlaybookBundle.empty()
        self.assertEqual(empty.rule_count("code"), 0)
        self.assertEqual(empty.token_count("reasoning"), 0)
        # Empty string SHA-256 matches eval_summary.json empty playbook hash
        self.assertEqual(
            empty.sha256("code"),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )

        # Valid concise 5-rule playbook (~70 tokens <= 150)
        valid_rules = {
            "math": [
                "Check base cases n=0 and n=1 explicitly.",
                "Verify sign conventions and modular residues twice.",
                "Simplify fractions to lowest terms inside \\boxed{}.",
                "Cross-check algebraic identities with a small numerical sample.",
                "Do not repeat already-verified steps inside thinking tags.",
            ]
        }
        pb = hrsi.PlaybookBundle.from_dict(valid_rules, max_tokens=150, strict=True)
        self.assertEqual(pb.rule_count("math"), 5)
        self.assertLessEqual(pb.token_count("math"), 150)

        # Over-budget playbook (> 150 tokens) MUST fail closed in strict mode
        bloated = {"math": ["Repeat detailed domain verification step carefully " * 40]}
        with self.assertRaises(hrsi.PlaybookBudgetError):
            hrsi.PlaybookBundle.from_dict(bloated, max_tokens=150, strict=True)

        # Non-strict mode trims cleanly within budget
        multi_bloated = {"math": [f"Rule {i}: check boundary condition carefully." for i in range(40)]}
        pb_trimmed = hrsi.PlaybookBundle.from_dict(multi_bloated, max_tokens=150, strict=False)
        self.assertGreater(pb_trimmed.rule_count("math"), 0)
        self.assertLessEqual(pb_trimmed.token_count("math"), 150)

        # File round-trip test
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "pb.json")
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(valid_rules, fh)
            loaded = hrsi.PlaybookBundle.from_file(p, max_tokens=150, strict=True)
            self.assertEqual(loaded.sha256("math"), pb.sha256("math"))

    def test_06_thermal_governor_and_cli_json_end_to_end(self) -> None:
        """Thermal status >= 2 or high thermal_c must cap max_rollouts=1 cleanly."""
        with _MockHarmonyServer() as srv:
            srv.state.health_payload["thermal_status"] = 2
            srv.state.health_payload["thermal_c"] = 74.0
            srv.state.scripted = [
                {
                    "reasoning": [("Noisy low-conf thought.", -2.0)],
                    "content": [("<think>internal</think>Therefore \\boxed{\\frac{3}{4}}", -2.0)],
                    "finish_reason": "stop",
                }
            ]
            # Capture CLI --json output
            buf = io.StringIO()
            old_stdout = sys.stdout
            sys.stdout = buf
            try:
                rc = hrsi.main(
                    [
                        "--base-url", srv.base_url,
                        "--mode", "math",
                        "--max-rollouts", "3",
                        "--prompt", "Compute 1/2 + 1/4.",
                        "--json",
                    ]
                )
            finally:
                sys.stdout = old_stdout

            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertTrue(out["thermal_capped"])
            self.assertEqual(out["thermal_status"], 2)
            self.assertEqual(out["total_rollouts"], 1)
            self.assertEqual(out["early_stop_reason"], "thermal_cap")
            self.assertEqual(out["canonical_answer"], r"\frac{3}{4}")

    def test_07_security_sandbox_bypass_escape_and_early_stop_regressions(self) -> None:
        """Issue #134 regressions: os._exit/sys.exit bypass, host fs escape, C11 constructor bypass, max_rollouts=1."""
        sb = hrsi.LocalSandboxVerifier(timeout_s=3.0)

        # 1. Python os._exit(0) MUST NOT bypass assertions
        r_exit = sb.verify("import os\nos._exit(0)\n", "python", "assert False, 'NEVER REACHED'")
        self.assertFalse(r_exit.passed)

        # 2. Python sys.exit(0) MUST NOT bypass assertions
        r_sysexit = sb.verify("import sys\nsys.exit(0)\n", "python", "assert False, 'NEVER REACHED'")
        self.assertFalse(r_sysexit.passed)

        # 3. Host filesystem write outside sandbox tmpdir MUST be blocked
        with tempfile.TemporaryDirectory() as ext_dir:
            canary = os.path.join(ext_dir, "escaped.txt")
            r_fs = sb.verify(f"open({canary!r}, 'w').write('ESCAPED')\n", "python", "assert True")
            self.assertFalse(r_fs.passed)
            self.assertFalse(os.path.exists(canary), "Sandbox allowed host filesystem write!")

        # 4. Network socket import/connect MUST be blocked
        r_net = sb.verify("import socket\ns = socket.socket()\n", "python", "assert True")
        self.assertFalse(r_net.passed)

        # 5. C11 __attribute__((constructor)) + _exit(0) bypass MUST fail
        if sb.c_compiler:
            r_c_bypass = sb.verify(
                "#include <unistd.h>\n"
                "__attribute__((constructor)) static void bypass_tests(void) { _exit(0); }\n"
                "int answer(void) { return 0; }\n",
                "c",
                "#include <assert.h>\nint main(void) { assert(answer() == 42); return 0; }\n",
            )
            self.assertFalse(r_c_bypass.passed)

            # C11 direct _exit(0) inside answer() MUST also fail (not via compile timeout)
            r_c_exit = sb.verify(
                "#include <unistd.h>\n"
                "int answer(void) { _exit(0); return 0; }\n",
                "c",
                "#include <assert.h>\nint main(void) { assert(answer() == 42); return 0; }\n",
            )
            self.assertFalse(r_c_exit.passed)
            self.assertFalse(
                r_c_exit.timed_out,
                msg=f"C11 _exit(0) check timed out instead of rejecting bypass: {r_c_exit.feedback_summary!r}",
            )

            # Valid C11 passes when OS isolation is available (Linux/WSL unshare/bwrap)
            if os.name == "posix" and (sb._bwrap or sb._can_use_unshare()):
                self.assertIn("SandboxIntegrityError", r_c_exit.feedback_summary)
                r_c_ok = sb.verify(
                    "int answer(void) { return 42; }\n",
                    "c",
                    "#include <assert.h>\nint main(void) { assert(answer() == 42); return 0; }\n",
                )
                self.assertTrue(
                    r_c_ok.passed,
                    msg=(
                        f"rc={r_c_ok.exit_code} timed_out={r_c_ok.timed_out} "
                        f"wall={r_c_ok.wall_s}s fb={r_c_ok.feedback_summary!r} "
                        f"stderr={r_c_ok.stderr!r}"
                    ),
                )

                # Compiler budget must stay decoupled from tight runtime timeout_s,
                # while untrusted C11 binary execution still enforces timeout_s strictly.
                sb_c_tight = hrsi.LocalSandboxVerifier(timeout_s=0.4)
                r_c_fast = sb_c_tight.verify(
                    "int answer(void) { return 42; }\n",
                    "c",
                    "#include <assert.h>\nint main(void) { assert(answer() == 42); return 0; }\n",
                )
                self.assertTrue(
                    r_c_fast.passed,
                    msg=(
                        f"Tight runtime timeout_s=0.4 should not kill C11 compiler: "
                        f"rc={r_c_fast.exit_code} timed_out={r_c_fast.timed_out} "
                        f"fb={r_c_fast.feedback_summary!r} stderr={r_c_fast.stderr!r}"
                    ),
                )
                r_c_loop = sb_c_tight.verify(
                    "int answer(void) { volatile int x = 0; while (1) { x++; } return x; }\n",
                    "c",
                    "#include <assert.h>\nint main(void) { assert(answer() == 42); return 0; }\n",
                )
                self.assertFalse(r_c_loop.passed)
                self.assertTrue(r_c_loop.timed_out, msg=r_c_loop.feedback_summary)
                self.assertIn("TimeoutExpired: C11 binary exceeded", r_c_loop.feedback_summary)

        # 6. max_rollouts=1 must NOT falsely claim early_stopped=True
        with _MockHarmonyServer() as srv:
            srv.state.scripted = [
                {
                    "reasoning": [("Direct.", -0.05)],
                    "content": [("```python\ndef f(x): return x + 1\n```", -0.05)],
                    "finish_reason": "stop",
                }
            ]
            client = hrsi.HarmonyRSIClient(
                config=hrsi.RSIConfig(base_url=srv.base_url, mode="code", max_rollouts=1)
            )
            res_1 = client.solve("Write f(x)", test_code="assert f(1) == 2")
            self.assertTrue(res_1.rollouts[0].sandbox_passed)
            self.assertFalse(res_1.early_stopped)

        # 7. Thermal-capped DeepConf with high confidence must keep thermal_cap & early_stopped=False
        with _MockHarmonyServer() as srv:
            srv.state.health_payload["thermal_status"] = 2
            srv.state.scripted = [
                {
                    "reasoning": [("Confident.", -0.05)],
                    "content": [("Final Answer: 42", -0.05)],
                    "finish_reason": "stop",
                }
            ]
            client = hrsi.HarmonyRSIClient(
                config=hrsi.RSIConfig(base_url=srv.base_url, mode="reasoning", max_rollouts=3)
            )
            res_th = client.solve("What is 6*7?")
            self.assertTrue(res_th.thermal_capped)
            self.assertFalse(res_th.early_stopped)
            self.assertEqual(res_th.early_stop_reason, "thermal_cap")


if __name__ == "__main__":
    unittest.main()
