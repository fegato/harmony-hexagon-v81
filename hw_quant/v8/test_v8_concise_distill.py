#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v8_concise_distill.py — Unit Tests for Harmony V8 Concise-Reasoning Distillation
& Bilingual Adaptive `reasoning_effort` Pareto Frontier Suite.

Zero GPU, zero network, strictly self-contained (with live C11 shared-library parity
verification when gcc or clang is available on PATH).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import distill_concise_reasoning_v8 as dcr  # noqa: E402
import eval_effort_Pareto_v8 as eep  # noqa: E402


class TestV8ConciseDistillAndPareto(unittest.TestCase):
    def test_01_native_qwen4_effort_contract_rejects_medium(self) -> None:
        for ok in ("off", "low", "high", "xhigh", "HIGH", " XHigh "):
            norm = dcr.validate_native_effort(ok)
            self.assertIn(norm, dcr.VALID_QWEN4_EFFORT_SET)
            self.assertNotEqual(norm, "medium")

        for bad in ("medium", "MEDIUM", "mid", "none", "auto", "", "max"):
            with self.assertRaises(ValueError):
                dcr.validate_native_effort(bad)

    def test_02_stage0_real_data_ceiling_go_and_stop_early(self) -> None:
        good_probes = [
            {
                "prompt": "احسب 17 * 23",
                "teacher_response": "<think>نحسب ١٧×٢٠=٣٤٠ ثم ١٧×٣=٥١ والمجموع ٣٩١.</think>\nالإجابة: ٣٩١",
                "ground_truth": "391",
                "task_type": "math",
                "lang": "ar",
                "baseline_tokens": 260,
                "teacher_tokens": 70,
            },
            {
                "prompt": "Solve 3x - 5 = 16",
                "teacher_response": "<think>3x = 21 so x = 7.</think>\n\\boxed{7}",
                "ground_truth": "7",
                "task_type": "math",
                "lang": "en",
                "baseline_tokens": 220,
                "teacher_tokens": 60,
            },
        ]
        go_res = dcr.evaluate_stage0_ceiling(good_probes)
        self.assertTrue(go_res["go"], go_res)
        self.assertGreaterEqual(go_res["compression_ratio"], 1.8)
        self.assertEqual(go_res["arabic_purity_rate"], 1.0)

        # Negative ceiling (< 1.8x) MUST stop early (Rule 1)
        weak_probes = [dict(p, teacher_tokens=200) for p in good_probes]
        stop_res = dcr.evaluate_stage0_ceiling(weak_probes)
        self.assertFalse(stop_res["go"])
        self.assertEqual(stop_res["status"], "STOP_EARLY_NEGATIVE_CEILING")

        # Arabic CJK leakage on teacher MUST stop early (and EN CJK leakage + think loops too!)
        leaked_probes = [
            dict(
                good_probes[0],
                teacher_response="<think>计算 17*23=391 ثم نكتب الجواب</think>\nالإجابة: 391",
            ),
            good_probes[1],
        ]
        stop_ar = dcr.evaluate_stage0_ceiling(leaked_probes)
        self.assertFalse(stop_ar["go"])
        self.assertLess(stop_ar["arabic_purity_rate"], 0.98)

        en_cjk_probes = [
            good_probes[0],
            dict(good_probes[1], teacher_response="<think>计算 3x=21 so x=7.</think>\n\\boxed{7}"),
        ]
        self.assertFalse(dcr.evaluate_stage0_ceiling(en_cjk_probes)["go"])

        loop_phrase = "wait let me recompute three x minus five equals sixteen step "
        loop_probes = [
            good_probes[0],
            dict(good_probes[1], teacher_response=f"<think>{loop_phrase * 4}</think>\n\\boxed{{7}}"),
        ]
        self.assertFalse(dcr.evaluate_stage0_ceiling(loop_probes)["go"])

    def test_03_arabic_script_purity_auditor(self) -> None:
        clean_ar = "<think>نحلل المعادلة خطوة بخطوة للوصول إلى الجواب الصحيح.</think>\nالإجابة النهائية هي ١٢."
        self.assertTrue(dcr.audit_arabic_script_purity(clean_ar, is_arabic_target=True)["passed"])

        # CJK leakage rejected
        cjk_ar = "<think>المعادلة سهلة 答案 هو 12.</think>\n١٢"
        r_cjk = dcr.audit_arabic_script_purity(cjk_ar, is_arabic_target=True)
        self.assertFalse(r_cjk["passed"])
        self.assertGreater(r_cjk["foreign_script_chars"], 0)

        # Cyrillic leakage rejected
        cyr_ar = "الإجابة الصحيحة привет هي عشرة."
        self.assertFalse(dcr.audit_arabic_script_purity(cyr_ar, is_arabic_target=True)["passed"])

        # Unintended Latin prose inside pure Arabic rejected
        lat_ar = "الإجابة الصحيحة therefore we conclude هي عشرة."
        r_lat = dcr.audit_arabic_script_purity(lat_ar, is_arabic_target=True, allow_code_or_math_latin=False)
        self.assertFalse(r_lat["passed"])
        self.assertGreater(r_lat["stray_latin_words"], 0)

        # Legitimate code block + technical acronym allowed on Arabic coding task
        code_ar = "<think>نكتب دالة بايثون باستخدام Python لتحويل JSON.</think>\n```python\ndef f(x):\n    return x + 1\n```"
        r_code = dcr.audit_arabic_script_purity(code_ar, is_arabic_target=True, allow_code_or_math_latin=True)
        self.assertTrue(r_code["passed"], r_code)

    def test_04_ground_truth_verifiers_and_think_loop_guard(self) -> None:
        # Math: boxed, Arabic-Indic numerals, Arabic percent '٪', multi-comma thousands, LaTeX fraction
        self.assertTrue(dcr.verify_ground_truth_answer("Final: \\boxed{3/4}", "0.75", "math")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الإجابة: ٣٩١", "391", "math")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الإجابة: ١٥٪", "0.15", "math")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الخصم النهائي هو ١٥٪", "0.15", "math")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("The total is 1,000,000.", "1000000", "math")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("\\boxed{\\frac{1}{2}}", "0.5", "math")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("\\boxed{392}", "391", "math")["correct"])

        # MCQ: EN A..D & Arabic أ/ب/ج/د — strict word boundary (no false accepts on city/word prefixes!)
        self.assertTrue(dcr.verify_ground_truth_answer("Answer: C", "C", "mcq")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("The correct answer is: C", "C", "mcq")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الإجابة: ب", "B", "mcq")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الإجابة هي: ب", "B", "mcq")["correct"])
        self.assertTrue(dcr.verify_ground_truth_answer("الإجابة الصحيحة هي: ب", "B", "mcq")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("الإجابة: ج", "A", "mcq")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("Answer: Berlin", "B", "mcq")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("Answer: Correct approach", "C", "mcq")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("الإجابة: باريس", "B", "mcq")["correct"])
        self.assertFalse(dcr.verify_ground_truth_answer("الإجابة: الرياض", "A", "mcq")["correct"])

        # Code: valid Python AST vs syntax error vs failed unit tests
        self.assertTrue(
            dcr.verify_ground_truth_answer("```python\ndef add(a, b):\n    return a + b\n```", "def add", "code", code_tests_passed=True)["correct"]
        )
        self.assertFalse(
            dcr.verify_ground_truth_answer("```python\ndef add(a, b)\n    return a + b\n```", "def add", "code", code_tests_passed=True)["correct"]
        )
        self.assertFalse(
            dcr.verify_ground_truth_answer("```python\ndef add(a, b):\n    return a - b\n```", "def add", "code", code_tests_passed=False)["correct"]
        )

        # `<think>` repeat-n-gram loop & unclosed think
        loop = "wait let me recompute seventeen times twenty three equals three hundred ninety one "
        self.assertTrue(dcr.detect_think_repeat_loop(f"<think>{loop * 4}</think>\n391")["has_loop"])
        self.assertTrue(dcr.detect_think_repeat_loop("<think>never closes")["unclosed_think"])
        self.assertFalse(dcr.detect_think_repeat_loop("<think>17*20=340 and 17*3=51 so sum is 391.</think>\n391")["has_loop"])

    def test_05_stage2_pareto_selection_and_anti_leakage(self) -> None:
        prompt_ar = "احسب ناتج جمع الأعداد الفردية الخمسة الأولى"
        # Candidate A: verbose but correct (160 tok)
        c_verbose = dcr.TeacherTraceCandidate(
            prompt_id="p1", prompt=prompt_ar,
            response="<think>الأعداد الفردية الخمسة الأولى هي ١ و ٣ و ٥ و ٧ و ٩ وعند جمعها بالتفصيل نجد أن المجموع يساوي خمسة وعشرين تماماً.</think>\nالإجابة: ٢٥",
            ground_truth="25", task_type="math", lang="ar", target_effort="high",
            baseline_tokens=400, output_tokens=160, think_tokens=120,
        )
        # Candidate B: concise & verified correct (75 tok) -> MUST win Pareto!
        c_concise = dcr.TeacherTraceCandidate(
            prompt_id="p1", prompt=prompt_ar,
            response="<think>مجموع أول ن عدد فردي يساوي ن تربيع، لذا لمسألتنا ٥ تربيع تساوي ٢٥ مباشرة دون إطالة.</think>\nالإجابة: ٢٥",
            ground_truth="25", task_type="math", lang="ar", target_effort="high",
            baseline_tokens=400, output_tokens=75, think_tokens=55,
        )
        # Candidate C: ultra-short lucky guess (< min_think_for_high=24) -> MUST be rejected!
        c_guess = dcr.TeacherTraceCandidate(
            prompt_id="p1", prompt=prompt_ar,
            response="<think>٢٥.</think>\nالإجابة: ٢٥",
            ground_truth="25", task_type="math", lang="ar", target_effort="high",
            baseline_tokens=400, output_tokens=10, think_tokens=2,
        )
        # Candidate D: invalid "medium" effort -> MUST be rejected!
        c_med = dcr.TeacherTraceCandidate(
            prompt_id="p2", prompt="Solve x+1=2",
            response="<think>Subtract one from both sides to get x equals one directly.</think>\n1",
            ground_truth="1", task_type="math", lang="en", target_effort="medium",
            baseline_tokens=200, output_tokens=40, think_tokens=30,
        )

        res = dcr.select_pareto_optimal_traces([c_verbose, c_concise, c_guess, c_med])
        self.assertTrue(res["passed"])
        self.assertEqual(res["selected_count"], 1)
        self.assertEqual(res["selected"][0]["prompt_id"], "p1")
        self.assertAlmostEqual(res["selected"][0]["compression_ratio"], 400.0 / 75.0, places=2)

        # Anti-leakage MUST reject contamination against held-out eval prompts
        leak_res = dcr.select_pareto_optimal_traces([c_concise], heldout_eval_prompts=[prompt_ar])
        self.assertFalse(leak_res["passed"])
        self.assertEqual(leak_res["anti_leakage"]["sha256_overlaps"], 1)

    def test_06_stage3_surgical_lora_protection_and_fp32_merge(self) -> None:
        cfg = dcr.SurgicalLoraConfigV8()
        peft_cfg = cfg.to_peft_adapter_config()
        self.assertEqual(peft_cfg["r"], 32)
        self.assertEqual(peft_cfg["lora_alpha"], 64)
        self.assertFalse(peft_cfg["use_dora"])
        self.assertEqual(peft_cfg["bias"], "none")

        # Forbidden Qwen4 control weights (incl. Layer-1 `layers.1.ple.*`) MUST fail validation
        for bad_target in (
            "hc_mix",
            "self_attn.indexer.wk",
            "mlp.gate",
            "ngram_embedding",
            "ffn_gate_inp",
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
        ):
            bad_cfg = dcr.SurgicalLoraConfigV8(target_modules=(bad_target,))
            with self.assertRaises(ValueError):
                bad_cfg.validate()
            with self.assertRaises(ValueError):
                dcr.validate_lora_weight_keys([bad_target])

        # Pure-Python FP32 pre-quant merge math check (+0 B runtime cost)
        w0 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        a = [[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]]
        b = [[0.5, 0.25], [-0.5, 0.5]]
        merged, info = dcr.merge_lora_delta_fp32_pure(w0, a, b, rank=2, lora_alpha=4.0)
        # scale = 4/2 = 2; B@A = [[0.5, 0.5, -0.25], [-0.5, 1.0, 1.0]]
        # W_merged = [[2.0, 3.0, 2.5], [3.0, 7.0, 8.0]]
        self.assertAlmostEqual(merged[0][0], 2.0, places=7)
        self.assertAlmostEqual(merged[0][1], 3.0, places=7)
        self.assertAlmostEqual(merged[0][2], 2.5, places=7)
        self.assertAlmostEqual(merged[1][0], 3.0, places=7)
        self.assertAlmostEqual(merged[1][1], 7.0, places=7)
        self.assertAlmostEqual(merged[1][2], 8.0, places=7)
        self.assertEqual(info["runtime_ram_delta_bytes"], 0)
        self.assertEqual(info["flash_delta_bytes"], 0)
        self.assertEqual(info["latency_delta_ms_per_tok"], 0.0)

        # Reject NaN in merge fail-closed
        with self.assertRaises(ValueError):
            dcr.merge_lora_delta_fp32_pure([[float("nan"), 1.0]], [[1.0, 0.0]], [[1.0]], rank=1, lora_alpha=1.0)

    def test_07_stage4_oall_v2_and_stem_release_gate(self) -> None:
        base = {
            "Arabic-MMLU": {"accuracy_pp": 78.4, "mean_tokens": 500.0, "think_loops": 0},
            "AraTrust":    {"accuracy_pp": 84.0, "mean_tokens": 420.0, "think_loops": 0},
            "AlGhafa":     {"accuracy_pp": 76.5, "mean_tokens": 460.0, "think_loops": 0},
            "MMLU":        {"accuracy_pp": 86.0, "mean_tokens": 480.0, "think_loops": 0},
            "GSM8K":       {"accuracy_pp": 94.4, "mean_tokens": 620.0, "think_loops": 0},
            "MATH":        {"accuracy_pp": 82.0, "mean_tokens": 1100.0, "think_loops": 0},
        }
        pass_cand = {
            b: {"accuracy_pp": v["accuracy_pp"] - 0.2, "mean_tokens": v["mean_tokens"] / 2.2, "cjk_leak_rate": 0.0, "think_loops": 0}
            for b, v in base.items()
        }
        rep_ok = dcr.evaluate_v8_distill_release_gate(base, pass_cand)
        self.assertTrue(rep_ok["passed"], rep_ok["failures"])
        self.assertGreaterEqual(rep_ok["summary"]["pooled_token_reduction_x"], 1.8)

        # Fail on > 0.5 pp Arabic-MMLU drop
        bad_ar = {k: dict(v) for k, v in pass_cand.items()}
        bad_ar["Arabic-MMLU"]["accuracy_pp"] = base["Arabic-MMLU"]["accuracy_pp"] - 0.51
        self.assertFalse(dcr.evaluate_v8_distill_release_gate(base, bad_ar)["passed"])

        # Fail on < 1.8x token reduction
        bad_tok = {
            b: {"accuracy_pp": v["accuracy_pp"], "mean_tokens": v["mean_tokens"] / 1.75, "cjk_leak_rate": 0.0, "think_loops": 0}
            for b, v in base.items()
        }
        self.assertFalse(dcr.evaluate_v8_distill_release_gate(base, bad_tok)["passed"])

        # Fail on CJK script leakage
        bad_cjk = {k: dict(v) for k, v in pass_cand.items()}
        bad_cjk["AlGhafa"]["cjk_leak_rate"] = 0.005
        self.assertFalse(dcr.evaluate_v8_distill_release_gate(base, bad_cjk)["passed"])

        # Fail on new <think> loop
        bad_loop = {k: dict(v) for k, v in pass_cand.items()}
        bad_loop["MATH"]["think_loops"] = 1
        self.assertFalse(dcr.evaluate_v8_distill_release_gate(base, bad_loop)["passed"])

        # Fail closed on NaN / Inf metric tampering
        bad_nan = {k: dict(v) for k, v in pass_cand.items()}
        bad_nan["Arabic-MMLU"]["accuracy_pp"] = float("nan")
        self.assertFalse(dcr.evaluate_v8_distill_release_gate(base, bad_nan)["passed"])

        # Fail closed on invalid Pareto compression <= 0 or NaN, and count "medium" without KeyError
        with self.assertRaises(ValueError):
            eep.compute_policy_pareto_point("bad", [], distill_think_compression=0.0)
        with self.assertRaises(ValueError):
            eep.compute_policy_pareto_point("bad", [], distill_think_compression=float("nan"))

        dummy_s = eep.BilingualPromptSample("s1", "hello", "off", "en", False)
        med_pt = eep.compute_policy_pareto_point("bad_medium", [(dummy_s, "medium")])
        self.assertEqual(med_pt["measured_routing"]["invalid_medium_count"], 1)
        self.assertFalse(med_pt["modeled_analytical"]["meets_zero_loss_bar"])

    def test_08_cli_distill_self_test_and_dry_run_plan(self) -> None:
        r_st = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "distill_concise_reasoning_v8.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_st.returncode, 0, r_st.stderr)
        data = json.loads(r_st.stdout)
        self.assertTrue(data["passed"])

        r_plan = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "distill_concise_reasoning_v8.py"), "--dry-run-plan"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_plan.returncode, 0, r_plan.stderr)
        plan = json.loads(r_plan.stdout)
        self.assertEqual(plan["teacher_primary"], dcr.TEACHER_MODEL_ID)
        self.assertEqual(plan["native_efforts"], ["off", "low", "high", "xhigh"])
        self.assertNotIn("medium", plan["native_efforts"])

    def test_09_pareto_evaluator_and_live_c11_router_parity(self) -> None:
        corpus = eep.build_bilingual_pareto_corpus()
        self.assertGreaterEqual(len(corpus), 200)
        if not (shutil.which("gcc") or shutil.which("clang")):
            self.skipTest("No C compiler on PATH for live C11 parity test")

        r_p = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "eval_effort_Pareto_v8.py"), "--self-test"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(r_p.returncode, 0, r_p.stderr)
        rep = json.loads(r_p.stdout)
        self.assertTrue(rep["passed"], rep)
        self.assertLess(rep["c11_router_measured_cost"]["mean_latency_us"], 50.0)
        self.assertEqual(rep["c11_router_measured_cost"]["heap_alloc_bytes"], 0)

        adaptive = next(p for p in rep["pareto_frontier"] if p["policy"] == "v8_adaptive_effort_router")
        compounded = next(p for p in rep["pareto_frontier"] if p["policy"] == "v8_adaptive_router_plus_concise_lora")
        self.assertEqual(adaptive["measured_routing"]["false_downward_count"], 0)
        self.assertEqual(adaptive["measured_routing"]["invalid_medium_count"], 0)
        self.assertGreaterEqual(adaptive["modeled_analytical"]["think_token_reduction_pct"], 60.0)
        self.assertGreaterEqual(compounded["modeled_analytical"]["wall_speedup_vs_stock_high_x"], 2.0)


if __name__ == "__main__":
    unittest.main()
