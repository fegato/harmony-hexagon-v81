#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v6b_kit.py — Comprehensive Offline Unit & Dry-Run Gate for the Harmony V6-B Colab A100 Kit.

Verifies:
  1. `build_v6b_calib.py`: exact 256/32 corpus schema, 100% permissive licenses, multilingual
     (Arabic/Japanese/Chinese/English) zero-overlap shingle guard, `EBSS-Lite` greedy set-cover
     eliminating starved tail experts, and `--dry-run-schema` CLI exit 0.
  2. `plan_v6b_width_map.py`: exact 20,902-group `qf-widthmap/1` contract, `105` native
     `FTQ1-t4` dense attention/GDN mats, `<= 12,168,454,144 B` container cap, `L36-39` tail
     floor, zero ABI violations, and real-`sensitivity.json` artifact verification (all 7
     domains strictly improved over V5-A!).
  3. `run_v6b_a100_master.sh`: bash syntax check (when bash present), zero stale/non-existent
     CLI flags (`--rot-in-override`, `--calib-text`, `--single-node`), presence of all verified
     upstream flags (`--hout-segment auto`, `--expert-source copy`, `--no-stitch`,
     `--no-coverage-pad`, `--eval-preset full`, `--head-freq-damp`, `--head-soft-min-count`,
     `--head-min-count`), and `--dry-run` execution.
  4. Strict repo hygiene across all files in `hw_quant/v6/` (`SPDX`, `CRLF=0`, `HYGIENE_LEAKS=0`).
"""

from __future__ import annotations

import gzip
import json
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import build_v6b_calib as bcal  # noqa: E402
import plan_v6b_width_map as p6b  # noqa: E402
import plan_v6_width_map as p6  # noqa: E402
import test_v6_plan as tv6  # noqa: E402


class TestV6BCalibBuilder(unittest.TestCase):
    def test_schema_totals_and_permissive_licenses(self) -> None:
        audit = bcal.build_schema_audit(scale_mult=1)
        self.assertEqual(audit["calib_total_rows"], 256)
        self.assertEqual(audit["arabic_eval_total_rows"], 32)
        self.assertTrue(audit["all_licenses_permissive"])
        # Verify multilingual (72 = 28.1%), base_preserve (96 = 37.5%), chat/factual/creative/constraints (88 = 34.4%)
        self.assertEqual(audit["calib_by_domain"]["multilingual"], 72)
        self.assertEqual(audit["calib_by_domain"]["base_preserve"], 96)
        self.assertEqual(audit["calib_by_domain"]["chat"], 88)
        # Verify 2x EBSS candidate pool scales cleanly to 512
        audit2 = bcal.build_schema_audit(scale_mult=2)
        self.assertEqual(audit2["calib_total_rows"], 512)

    def test_zero_overlap_shingle_guard_arabic_and_english(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ev_path = Path(td) / "default_eval.jsonl.gz"
            ar_eval_text = (
                "في قلب مدينة الرياض التاريخية تقع الدرعية كرمز أصيل للتراث السعودي العريق "
                "ومركز ثقافي عالمي يحتضن قصور الطين النجدية والأسواق التقليدية."
            )
            en_eval_text = (
                "The architectural symmetry of ancient limestone aqueducts reveals sophisticated "
                "hydraulic engineering across Mediterranean river valleys."
            )
            with gzip.open(ev_path, "wt", encoding="utf-8") as gz:
                gz.write(json.dumps({"text": ar_eval_text}, ensure_ascii=False) + "\n")
                gz.write(json.dumps({"text": en_eval_text}, ensure_ascii=False) + "\n")

            forbidden = bcal.load_forbidden_shingles([ev_path])
            self.assertGreater(len(forbidden), 4)
            # Identical or slightly wrapped texts MUST be rejected
            self.assertTrue(bcal.has_shingle_overlap("مقدمة: " + ar_eval_text + " خاتمة.", forbidden))
            self.assertTrue(bcal.has_shingle_overlap("Quote: " + en_eval_text.upper(), forbidden))
            # Unrelated Arabic & English texts MUST pass cleanly
            clean_ar = "تُعد القهوة العربية المحمصة مع الهيل والزعفران جزءاً أساسياً من الضيافة الخليجية الأصيلة في المجالس اليومية."
            clean_en = "Fast Walsh-Hadamard transforms decompose dense linear weights into uniform sub-Gaussian blocks for low-bit inference."
            self.assertFalse(bcal.has_shingle_overlap(clean_ar, forbidden))
            self.assertFalse(bcal.has_shingle_overlap(clean_en, forbidden))

            # Verify pack_stream_to_docs filters out leaking docs automatically
            stream = [ar_eval_text, clean_ar * 5, en_eval_text, clean_en * 5]
            packed = bcal.pack_stream_to_docs(
                stream,
                want_rows=2,
                min_tokens=40,
                encode_fn=lambda s: s.split(),
                forbidden=forbidden,
                domain="multilingual",
                sub_domain="multilingual_prose",
                source_id="unit_test",
            )
            self.assertEqual(len(packed), 2)
            for doc in packed:
                self.assertFalse(bcal.has_shingle_overlap(doc["text"], forbidden))

    def test_ebss_lite_greedy_set_cover_eliminates_starvation(self) -> None:
        # 8 candidate docs, 2 layers, 4 experts: docs 0..3 only hit experts 0,1; docs 4..7 cover experts 2,3!
        rc = []
        for i in range(4):
            rc.append([[5000, 5000, 0, 0], [5000, 5000, 0, 0]])
        for i in range(4):
            rc.append([[100, 100, 5000, 5000], [100, 100, 5000, 5000]])
        sel, stats = bcal.select_ebss_subset(rc, target_n=4, mandatory_indices=[0])
        self.assertEqual(len(sel), 4)
        self.assertIn(0, sel)
        # EBSS MUST pull from docs 4..7 so experts 2 and 3 get >= 4096 tokens!
        self.assertGreaterEqual(stats["global_min_tokens"], 4096)
        self.assertEqual(stats["starved_under_4k_total"], 0)

    def test_dry_run_schema_cli(self) -> None:
        rc = bcal.main(["--dry-run-schema"])
        self.assertEqual(rc, 0)
        for script_name in (
            "build_v6b_calib.py",
            "plan_v6b_width_map.py",
            "plan_v6_width_map.py",
            "repack_v5a_to_v6e.py",
        ):
            r = subprocess.run([sys.executable, str(THIS_DIR / script_name), "--help"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{script_name} --help failed: {r.stderr}")


class TestV6BWidthMapPlanner(unittest.TestCase):
    def test_synthetic_v6b_plan_contract_and_size_cap(self) -> None:
        sens = tv6._make_synthetic_sens()
        # Add domain_units matching sensitivity.json schema for synthetic test
        sens["domain_units"] = {}
        for dom in sens["domains"]:
            mul = 2.2 if dom == "chat" else 1.0
            sens["domain_units"][dom] = {
                k: {bk: bv * mul for bk, bv in v.items()} for k, v in sens["units"].items()
            }
        fitq_wm, repack_map, rep = p6b.plan_v6b(sens, v5a_report_path=None, drop_w1_sign=True)
        self.assertEqual(fitq_wm["format"], "qf-widthmap/1")
        self.assertEqual(len(fitq_wm["groups"]), 20_902)
        self.assertLessEqual(rep["projected_v6b_q4rm_bytes"], p6b.V5A_SHIPPED_Q4RM_BYTES)
        self.assertEqual(rep["native_fitq_t4_dense_count"], 105)
        self.assertGreater(rep["stage3b_w4_repack_tensors"], 150)
        # Verify every Stage-3B repack entry passes Hexagon v81 ABI
        for entry in repack_map["dense_assignments"].values():
            p6.validate_v6_matrix_abi(entry["fmt"], entry["shape"][0], entry["shape"][1])
        # Verify top-3 QSA o_proj protected at t6 and L0/L1 ssm_out protected at t5
        for lid in (11, 15, 19):
            self.assertEqual(fitq_wm["groups"][f"model.language_model.layers.{lid}.self_attn.o_proj"], "t6")
        for lid in (0, 1):
            self.assertEqual(fitq_wm["groups"][f"model.language_model.layers.{lid}.linear_attn.out_proj"], "t5")

    def test_committed_v6b_artifacts_all_7_domains_improve(self) -> None:
        rep_p = THIS_DIR / "v6b_plan_report.json"
        wm_p = THIS_DIR / "auto_width_map_v6b_fitq.json"
        rm_p = THIS_DIR / "v6b_dense_repack_map.json"
        if not (rep_p.is_file() and wm_p.is_file() and rm_p.is_file()):
            self.skipTest("Committed V6-B artifacts not present")
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        wm = json.loads(wm_p.read_text(encoding="utf-8"))
        rm = json.loads(rm_p.read_text(encoding="utf-8"))
        self.assertEqual(wm["format"], "qf-widthmap/1")
        self.assertEqual(len(wm["groups"]), 20_902)
        self.assertLessEqual(rep["projected_v6b_q4rm_bytes"], p6b.V5A_SHIPPED_Q4RM_BYTES)
        self.assertEqual(rep["native_fitq_t4_dense_count"], 105)
        self.assertEqual(rm["demoted_tensor_count"], 233)
        # Every single one of all 7 domains MUST strictly beat V5-A!
        for dom, pct in rep["per_domain_expert_kl_delta_pct"].items():
            self.assertLess(pct, 0.0, f"Domain {dom} regressed vs V5-A: {pct:+.2f}%")
        self.assertLess(rep["per_domain_expert_kl_delta_pct"]["multilingual"], -20.0)
        self.assertLess(rep["per_domain_expert_kl_delta_pct"]["chat"], -15.0)


class TestV6BMasterScriptAndHygiene(unittest.TestCase):
    def test_master_shell_script_flags_and_syntax(self) -> None:
        sh_path = THIS_DIR / "run_v6b_a100_master.sh"
        raw = sh_path.read_bytes()
        self.assertEqual(raw.count(b"\r\n"), 0, "run_v6b_a100_master.sh must have LF line endings only!")
        txt = raw.decode("utf-8")
        self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300])

        # Verify ZERO stale/non-existent upstream flags (caught in #1251 & #1266!)
        self.assertNotIn("--rot-in-override", txt)
        self.assertNotIn("--calib-text", txt)
        self.assertNotIn("fitq.cli hout", txt)
        self.assertNotIn("fitq.cli sensitivity", txt)
        self.assertNotIn("fitq.cli verify", txt)
        self.assertNotIn("--check-payloads", txt)
        # Never pass --single-node to fitq.convert or auto_sensitivity (would break native rot_in=128 on ssm_out!)
        for line in txt.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            self.assertNotIn("--single-node", stripped)

        # Verify all critical code-verified upstream modules & flags are present
        for req in (
            "fitq.text.calib_build",
            "fitq.text.ingest",
            "fitq.convert.hout",
            "fitq.budget.auto_sensitivity",
            "fitq.convert",
            "fitq.verify",
            "fitq.eval",
            "fitq.distill",
            "--trust-remote-code",
            "--segment auto",
            "--sensitivity-mode 2pt-fp32",
            "SENS_MAX_ROWS=\"${SENS_MAX_ROWS:-64}\"",
            "--route-rows",
            "--max-host-ram",
            "${HOUT_DIR}/manifest.json",
            "${SENS_DIR}/sensitivity.json",
            "--bits 2",
            "--low-disk",
            "--expert-source copy",
            "--no-stitch",
            "--no-coverage-pad",
            "--moe-cover-n",
            "--preset full",
            "--eval-preset full",
            "--head-freq-damp",
            "--head-soft-min-count",
            "--head-min-count",
            "repack_v5a_to_v6e.py",
        ):
            self.assertIn(req, txt, f"Missing required flag/hook in master script: {req}")

        # Run bash -n and --dry-run if bash is available on host (pass relative filename via cwd for WSL/Git Bash)
        bash_bin = shutil.which("bash")
        if bash_bin:
            r_chk = subprocess.run([bash_bin, "-n", sh_path.name], cwd=str(THIS_DIR), capture_output=True, text=True)
            self.assertEqual(r_chk.returncode, 0, f"bash -n failed: {r_chk.stderr}")
            r_dry = subprocess.run(
                [bash_bin, sh_path.name, "--dry-run"], cwd=str(THIS_DIR), capture_output=True, text=True
            )
            self.assertEqual(r_dry.returncode, 0, f"master --dry-run failed: {r_dry.stderr}")
            self.assertIn("DRY_RUN=1", r_dry.stdout)
            self.assertIn("--max-rows 64 --route-rows auto --max-host-ram 110G", r_dry.stdout)

            # Verify Stage 1A resume guards skip existing hout/sensitivity and respect --force
            resume_probe = (
                "set -euo pipefail\n"
                "td=$(mktemp -d)\n"
                "trap 'rm -rf \"$td\"' EXIT\n"
                "mkdir -p \"$td/hout_256x4096\" \"$td/sensitivity_256x4096\"\n"
                "touch \"$td/hout_256x4096/manifest.json\" \"$td/sensitivity_256x4096/sensitivity.json\"\n"
                "WORK_DIR=\"$td\" bash ./run_v6b_a100_master.sh --only 1a --dry-run\n"
                "echo '---FORCE---'\n"
                "WORK_DIR=\"$td\" bash ./run_v6b_a100_master.sh --only 1a --force --dry-run\n"
            )
            r_res = subprocess.run(
                [bash_bin, "-s"], input=resume_probe.encode("utf-8"), cwd=str(THIS_DIR), capture_output=True
            )
            res_out = r_res.stdout.decode("utf-8", errors="replace")
            res_err = r_res.stderr.decode("utf-8", errors="replace")
            self.assertEqual(r_res.returncode, 0, f"resume probe failed: {res_err}")
            no_force_out, force_out = res_out.split("---FORCE---", 1)
            self.assertIn("skipping fitq.convert.hout", no_force_out)
            self.assertIn("skipping auto_sensitivity", no_force_out)
            self.assertNotIn("fitq.convert.hout --model", no_force_out)
            self.assertNotIn("fitq.budget.auto_sensitivity --model", no_force_out)
            self.assertIn("fitq.convert.hout --model", force_out)
            self.assertIn("fitq.budget.auto_sensitivity --model", force_out)

    def test_hw_quant_v6_hygiene_and_py_compile(self) -> None:
        leak_re = re.compile(r"C:\\Users|D:\\AI|192\.168\.|10\.\d+\.\d+\.\d+")
        for p in sorted(THIS_DIR.glob("*")):
            if not p.is_file():
                continue
            b = p.read_bytes()
            self.assertEqual(b.count(b"\r\n"), 0, f"CRLF found in {p.name}")
            txt = b.decode("utf-8", errors="replace")
            self.assertEqual(leak_re.findall(txt), [], f"Hygiene leak in {p.name}")
            if p.suffix in (".py", ".sh", ".md"):
                self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:400], f"Missing SPDX in {p.name}")
            if p.suffix == ".py":
                py_compile.compile(str(p), doraise=True)


if __name__ == "__main__":
    unittest.main()
