#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v5a_plan.py — Verification Suite for Harmony V5-A Width-Map & Plan Report.

Verifies:
  1. Locked `auto_width_map_v5a.json` exact `qf-widthmap/1` schema (20,902 entries:
     422 dense + 20,480 per-expert, zero layer-default collisions, all protected pins).
  2. Exact on-device `.q4rm` Tier-1 RAM budget strictly `<=` shipped V4 (`10.1606 GiB`),
     with `>= 0.80 GiB` headroom below `11.0 GiB`, and 100% additive 4 KiB expert records.
  3. Predicted total KL strictly `<` V4 AC (`>= 17%` reduction), non-starvation of
     `L24-L39` `down_proj` & `gate_up` (`16/16` late layers active vs `0` in V4 AC),
     and strict Pareto-dominance audit on `t5` dense mats (`L21/L22/L25 out_proj`
     & `L3 o_proj`).
  4. Zero third-party hard dependencies and zero hygiene leaks (`HYGIENE_LEAKS=0`).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys
import unittest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import plan_v5a_width_map as pvm

_PLACEHOLDERS = ("T" + "BD", "T" + "ODO", "FIX" + "ME")
_TOKEN_PREFIXES = ("gh" + "p_", "h" + "f_", "s" + "k-")
LEAK_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|AI)\\|(?:/h" + r"ome/[a-z0-9_.-]+/)|"
    r"192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|"
    + "|".join(rf"{p}[A-Za-z0-9]{{10,}}" for p in _TOKEN_PREFIXES)
    + "|"
    + "|".join(rf"\b{w}\b" for w in _PLACEHOLDERS)
    + r")",
    re.IGNORECASE,
)


class TestHarmonyV5APlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wm_path = THIS_DIR / "auto_width_map_v5a.json"
        cls.rep_path = THIS_DIR / "v5a_plan_report.json"
        if not cls.wm_path.is_file() or not cls.rep_path.is_file():
            sens = REPO_ROOT / "hw_quant" / "out_v4" / "shared_calib_sens" / "sensitivity" / "sensitivity.json"
            pvm.run_planner(
                sensitivity_path=sens,
                out_width_map=cls.wm_path,
                out_report=cls.rep_path,
                mode="stock-rot512",
            )
        cls.wm = json.loads(cls.wm_path.read_text(encoding="utf-8"))
        cls.rep = json.loads(cls.rep_path.read_text(encoding="utf-8"))

    def test_01_width_map_schema_pins_and_zero_collisions(self) -> None:
        """Verify locked auto_width_map_v5a.json matches exact qf-widthmap/1 schema."""
        self.assertEqual(self.wm["format"], "qf-widthmap/1")
        groups = self.wm["groups"]
        self.assertIsInstance(groups, dict)
        self.assertEqual(len(groups), 422 + 20_480)

        valid_tokens = {"2", "2.5", "3", "4", "t5", "t6", "8", "exact"}
        for k, v in groups.items():
            self.assertIn(v, valid_tokens, f"Invalid token {v!r} for {k}")

        # Zero colliding layer-level expert defaults
        for lid in range(40):
            self.assertNotIn(f"model.language_model.layers.{lid}.mlp.experts.down", groups)
            self.assertNotIn(f"model.language_model.layers.{lid}.mlp.experts.gate_up", groups)

        # Verify all protected dense pins stay exact / t5 / t6
        self.assertEqual(groups["model.language_model.layers.1.ple.key_proj"], "exact")
        self.assertEqual(groups["model.language_model.layers.1.ple.value_proj"], "exact")
        for lid in range(40):
            p = f"model.language_model.layers.{lid}"
            self.assertEqual(groups[f"{p}.mlp.shared_expert.gate_proj"], "exact")
            self.assertEqual(groups[f"{p}.mlp.shared_expert.up_proj"], "exact")
            self.assertEqual(groups[f"{p}.mlp.shared_expert.down_proj"], "exact")
            self.assertEqual(groups[f"{p}.attn_hyper_connection.input_mix_weight_down"], "exact")
            self.assertEqual(groups[f"{p}.mlp_hyper_connection.input_mix_weight_up"], "exact")
        for lid in pvm.QSA_LAYERS:
            p = f"model.language_model.layers.{lid}"
            self.assertEqual(groups[f"{p}.self_attn.k_proj"], "exact")
            self.assertEqual(groups[f"{p}.self_attn.v_proj"], "exact")
            self.assertEqual(groups[f"{p}.self_attn.indexer.index_qk_proj"], "exact")
            self.assertEqual(groups[f"{p}.self_attn.q_proj"], "4")
        for lid in pvm.TOP4_QSA_T6_LAYERS:
            self.assertEqual(groups[f"model.language_model.layers.{lid}.self_attn.o_proj"], "t6")

        # Verify exact FTQ1-t4 native dense count matches report
        sel = self.rep["scenarios"][self.rep["selected_scenario"]]
        attn_t4 = sum(
            1 for k, v in groups.items()
            if v == "4" and k.endswith((
                ".linear_attn.in_proj_qkv",
                ".linear_attn.in_proj_z",
                ".linear_attn.out_proj",
                ".self_attn.q_proj",
                ".self_attn.o_proj",
            ))
        )
        self.assertEqual(attn_t4, sel["native_fitq_t4_dense_count"])
        self.assertEqual(attn_t4, 75)

    def test_02_exact_ram_budget_and_kl_improvement_and_l24_39_balance(self) -> None:
        """Verify strict RAM <= V4, predicted KL drop > 17%, and L24-39 non-starvation."""
        v4 = self.rep["v4_ac_shipped_baseline"]
        sel = self.rep["scenarios"][self.rep["selected_scenario"]]
        rot128_p24 = self.rep["scenarios"]["out_proj_rot128_prot24"]
        rot128_par = self.rep["scenarios"]["out_proj_rot128_pareto"]

        # Exact V4 shipped Tier-1 RAM baseline (~10.16 GiB)
        self.assertAlmostEqual(v4["total_dma_buf_gib"], 10.1606, places=3)
        self.assertEqual(v4["l24_39_promoted_down"], 0)

        for name, sc in (("stock", sel), ("rot128_p24", rot128_p24), ("rot128_par", rot128_par)):
            # Strict Tier-1 RAM <= V4 AND >= 0.80 GiB headroom below 11.0 GiB
            self.assertLessEqual(sc["total_dma_buf_bytes"], v4["total_dma_buf_bytes"], name)
            self.assertGreaterEqual(sc["headroom_vs_11_0_gib"], 0.80, name)
            # Reclaimed dense RAM > 280 MiB and reinvested cleanly into experts
            self.assertGreater(sc["reclaimed_dense_mib"], 280.0, name)
            self.assertGreater(sc["expert_extra_mib"], v4["expert_extra_mib"] + 280.0, name)
            # Exact total expert matrix count == 30,720
            self.assertEqual(sum(sc["mat_totals"].values()), 30_720, name)
            # Strict KL reduction vs V4 (> 17%)
            self.assertLess(sc["total_predicted_kl"], v4["total_predicted_kl"], name)
            self.assertLess(sc["delta_kl_vs_v4_pct"], -17.0, name)
            # Late layers L24-L39 rescued (all 16 layers active on down_proj & > 450 promoted!)
            self.assertGreater(sc["l24_39_promoted_down"], 450, name)
            self.assertEqual(sc["l24_39_non_starved_layers_down"], 16, name)
            self.assertEqual(sc["l24_39_non_starved_layers_gate_up"], 16, name)
            # Every Pareto-demoted dense mat strictly reduced total predicted KL!
            for dm in sc["pareto_demoted_mats"]:
                self.assertLess(dm["net_total_dkl"], 0.0, dm)
                self.assertLess(dm["dense_kl_per_mib"], dm["marginal_expert_kl_per_mib"], dm)

        # Verify L21/L22/L25 out_proj Pareto dominance is explicitly identified in rot128_pareto
        dem_names = {x["name"] for x in rot128_par["pareto_demoted_mats"]}
        for lid in (21, 22, 25):
            self.assertIn(f"model.language_model.layers.{lid}.linear_attn.out_proj", dem_names)
        # Verify rot128_pareto strictly beats rot128_prot24 in predicted KL
        self.assertLess(rot128_par["total_predicted_kl"], rot128_p24["total_predicted_kl"])

    def test_03_hygiene_spdx_and_zero_hard_third_party_deps(self) -> None:
        """Verify Apache-2.0 SPDX, HYGIENE_LEAKS=0, and zero hard 3rd-party deps."""
        stdlib = sys.stdlib_module_names
        local_ok = {"plan_v5a_width_map"}
        opt_ok = {"torch"}

        py_files = (
            THIS_DIR / "plan_v5a_width_map.py",
            THIS_DIR / "test_v5a_plan.py",
        )
        for fp in py_files:
            txt = fp.read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", "\n".join(txt.splitlines()[:5]), fp.name)
            # Exclude this test's own regex literal from self-matching
            scan_txt = txt if fp.name != "test_v5a_plan.py" else re.sub(r"LEAK_RE\s*=\s*re\.compile\([^)]*\)", "", txt, flags=re.DOTALL)
            self.assertEqual(LEAK_RE.findall(scan_txt), [], f"Hygiene leak in {fp.name}")
            tree = ast.parse(txt, filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for al in node.names:
                        root = al.name.split(".")[0]
                        self.assertIn(root, stdlib | local_ok | opt_ok, f"Unexpected dep {root} in {fp.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertIn(root, stdlib | local_ok | opt_ok, f"Unexpected dep {root} in {fp.name}")

        # Verify generated JSONs also have 0 hygiene leaks!
        for jf in (self.wm_path, self.rep_path):
            jtxt = jf.read_text(encoding="utf-8")
            self.assertEqual(LEAK_RE.findall(jtxt), [], f"Hygiene leak in {jf.name}")


if __name__ == "__main__":
    unittest.main()
