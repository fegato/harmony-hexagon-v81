#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v6b_ws2_kit.py — Offline Unit, Autograd Parity, AVX-512 Compile & Dry-Run Gate for ws2 V6-B Kit.

Verifies all 5 ws2 (`8x Tesla V100-SXM2-16GB` + `96T AVX-512 VNNI`) Harmony V6-B deliverables:
  1. `build_monotonic_plus_v6b.py`: hard V5-A 0-downgrade floor across all 20,480 experts,
     exact `11` early-mid `t5` + `3` QSA `t6` dense protections, `L36-39 >= 2%` multi/chat
     tail-floor pins, non-concave upper-hull MCKP (`p=0.70`), `<= 12,168,454,144 B` cap,
     and strict improvement across all 7 domains.
  2. `patch_fitq_ac_ws2_8xv100.py`: all 23 hunks check/apply/compile/idempotent/revert
     (backup + reverse-hunk byte-exact SHA-256), contiguous 5-layers/GPU NVLink placement,
     Volta `sm_70 -> fp16` auto-AMP, `_V100GradScaleGuard`, multi-device L2 grad clip,
     multi-device checkpointed autograd gradient parity (`< 1e-5`), and save/resume parity.
  3. `avx512_vnni_pack.c` + `avx512_vnni_pack.py` + `repack_v5a_to_v6e.py --device avx512`:
     NumPy fallback + live GCC AVX-512F/BW/VL/VNNI `-Werror` compile (`vpdpbusd` check) +
     portable OpenMP C-vs-NumPy bit-exact parity (`0.0` FWHT-64 error, `0` W4_G64 diff bytes,
     exact VNNI dot).
  4. `run_v6b_ws2_8xv100.sh`: ZERO `pip/apt install`, ZERO `--single-node`, `bash -n`,
     full `--dry-run` across Stages 0..3, and Stage 1A resume guard probe.
  5. Strict repo hygiene across all files in `hw_quant/v6/` (`SPDX`, `CRLF=0`, `0` leaks).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import py_compile
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
V5_DIR = HW_QUANT_DIR / "v5"
for _d in (str(THIS_DIR), str(V5_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import avx512_vnni_pack as avx  # noqa: E402
import build_monotonic_plus_v6b as bmp  # noqa: E402
import patch_fitq_ac_ws2_8xv100 as pws2  # noqa: E402
import plan_v6_width_map as p6  # noqa: E402
import plan_v6b_width_map as p6b  # noqa: E402
import repack_v5a_to_v6e as r6  # noqa: E402
import test_v6_plan as tv6  # noqa: E402

try:
    import torch
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint as _torch_checkpoint

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


def _bash_runner() -> list[str] | None:
    """Return a command prefix capable of running bash scripts on Linux or Windows+WSL."""
    if os.name == "nt":
        wsl = shutil.which("wsl")
        if wsl:
            r = subprocess.run([wsl, "bash", "-c", "echo ok"], capture_output=True, text=True)
            if r.returncode == 0 and "ok" in r.stdout:
                return [wsl, "bash"]
        return None
    b = shutil.which("bash")
    return [b] if b else None


def _win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _make_synthetic_2pt_sens_with_tail_spikes(v5a_wm_path: Path) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """Build synthetic 7-domain 2pt-fp32 sensitivity JSON with realistic L36-39 multi/chat spikes."""
    sens = tv6._make_synthetic_sens()
    domains = ["code", "math", "chat", "multilingual", "en_prose", "structured", "tool_use"]
    sens["domains"] = domains
    # Ensure route_counts covers all 7 domains
    base_rc_dom = next(iter(sens["route_counts"].values()))
    sens["route_counts"] = {
        d: {lid: list(cnts) for lid, cnts in base_rc_dom.items()} for d in domains
    }
    sens["domain_units"] = {}
    for di, dom in enumerate(domains):
        mul = 2.0 if dom == "multilingual" else (1.5 if dom == "chat" else (0.9 + 0.05 * di))
        sens["domain_units"][dom] = {
            k: {bk: float(bv) * mul for bk, bv in v.items()} for k, v in sens["units"].items()
        }

    # Find up to 2 L36-39 down_proj experts currently at "2" in real V5-A and inject >= 3.5% multi/chat energy
    v5_floor, _ = bmp._load_v5a_expert_floor(v5a_wm_path)
    spiked_experts: list[tuple[int, int]] = []
    routed_energy: dict[str, dict[str, dict[str, list[float]]]] = {
        "gate_up": {d: {} for d in domains},
        "down": {d: {} for d in domains},
    }
    for lid in range(40):
        # Uniform base energy across 256 experts
        for d in domains:
            routed_energy["gate_up"][d][str(lid)] = [1.0] * 256
            routed_energy["down"][d][str(lid)] = [1.0] * 256
        if lid >= 36:
            picked = [e for e in range(256) if v5_floor[(lid, "down", e)] == "2"][:2]
            for e in picked:
                spiked_experts.append((lid, e))
                # 12.0 / (254 + 24) ~ 4.3% share (> 2% threshold!)
                routed_energy["down"]["multilingual"][str(lid)][e] = 12.0
                routed_energy["down"]["chat"][str(lid)][e] = 10.0

    sens["routed_energy"] = routed_energy
    return sens, spiked_experts


class TestBuildMonotonicPlusV6B(unittest.TestCase):
    def test_upper_concave_steps_handles_non_concavity(self) -> None:
        # Raw 2pt-fp32 curve where "2.5" dips below chord from "2" -> "3":
        # u=0: g=0.0, u=1: g=0.10, u=2: g=0.50, u=4: g=0.70
        # Upper concave hull must skip "2.5" and jump directly "2" -> "3" (slope 0.25/u), then "3" -> "4" (0.10/u)
        gains = {"2": 0.0, "2.5": 0.10, "3": 0.50, "4": 0.70}
        steps = bmp._upper_concave_steps("2", gains, b_step=1048576)
        self.assertEqual(len(steps), 2)
        self.assertEqual((steps[0][3], steps[0][4]), ("2", "3"))
        self.assertEqual((steps[1][3], steps[1][4]), ("3", "4"))
        self.assertGreater(steps[0][0], steps[1][0])
        # Starting at "4" yields empty
        self.assertEqual(bmp._upper_concave_steps("4", gains, b_step=1048576), [])

    def test_monotonic_plus_zero_downgrades_tail_pins_and_cap(self) -> None:
        v5a_wm = V5_DIR / "auto_width_map_v5a.json"
        v5a_rep = V5_DIR / "v5a_plan_report.json"
        self.assertTrue(v5a_wm.is_file(), f"Missing real V5-A floor: {v5a_wm}")

        sens, spiked_experts = _make_synthetic_2pt_sens_with_tail_spikes(v5a_wm)
        self.assertGreaterEqual(len(spiked_experts), 4)

        fitq_wm, repack_map, rep = bmp.build_monotonic_plus_v6b(
            sens,
            v5a_width_map_path=v5a_wm,
            v5a_report_path=v5a_rep if v5a_rep.is_file() else None,
            drop_w1_sign=True,
            freq_power=0.70,
            max_t5_dense=11,
            tail_share_floor=0.02,
        )

        # 1) Exact qf-widthmap/1 contract & byte cap
        self.assertEqual(fitq_wm["format"], "qf-widthmap/1")
        self.assertEqual(len(fitq_wm["groups"]), 20_902)
        self.assertLessEqual(rep["projected_v6b_q4rm_bytes"], p6b.V5A_SHIPPED_Q4RM_BYTES)

        # 2) HARD 0-downgrade invariant across ALL 20,480 routed experts
        self.assertEqual(rep["monotonic_downgrades_vs_v5a"], 0)
        self.assertGreater(rep["promoted_over_v5a_count"], 0)
        v5_floor, _ = bmp._load_v5a_expert_floor(v5a_wm)
        for lid in range(40):
            epfx = f"model.language_model.layers.{lid}.mlp.experts"
            for e in range(256):
                for proj in ("gate_up", "down"):
                    v5_tok = v5_floor[(lid, proj, e)]
                    v6_tok = fitq_wm["groups"][f"{epfx}.{e}.{proj}"]
                    self.assertGreaterEqual(
                        bmp.CODE_RANK[v6_tok],
                        bmp.CODE_RANK[v5_tok],
                        f"Downgrade detected at L{lid}.e{e}.{proj}: {v5_tok} -> {v6_tok}",
                    )

        # 3) Exact dense protections: 3 QSA t6 (L11/15/19) + 11 early-mid t5 (including L0/L1 ssm_out)
        self.assertEqual(rep["t5_protected_dense_count"], 11)
        for lid in (11, 15, 19):
            self.assertEqual(fitq_wm["groups"][f"model.language_model.layers.{lid}.self_attn.o_proj"], "t6")
        for lid in (0, 1):
            self.assertEqual(fitq_wm["groups"][f"model.language_model.layers.{lid}.linear_attn.out_proj"], "t5")

        # 4) L36-39 >= 2% multi/chat down_proj tail floor pins
        self.assertGreaterEqual(rep["tail_floor_pinned_count"], len(spiked_experts))
        for lid, e in spiked_experts:
            tok = fitq_wm["groups"][f"model.language_model.layers.{lid}.mlp.experts.{e}.down"]
            self.assertGreaterEqual(
                bmp.CODE_RANK[tok],
                bmp.CODE_RANK["2.5"],
                f"Spiked tail expert L{lid}.e{e}.down stayed at {tok}",
            )

        # 5) Every Stage-3B repack tensor passes Hexagon v81 ABI
        self.assertGreater(repack_map["demoted_tensor_count"], 100)
        for entry in repack_map["dense_assignments"].values():
            p6.validate_v6_matrix_abi(entry["fmt"], entry["shape"][0], entry["shape"][1])

        # 6) ALL 7 domains strictly improve vs V5-A
        for dom, pct in rep["per_domain_expert_kl_delta_pct"].items():
            self.assertLess(pct, 0.0, f"Domain {dom} regressed vs V5-A: {pct:+.2f}%")

    def test_cli_round_trip_and_help(self) -> None:
        r_help = subprocess.run(
            [sys.executable, str(THIS_DIR / "build_monotonic_plus_v6b.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)

        v5a_wm = V5_DIR / "auto_width_map_v5a.json"
        sens, _ = _make_synthetic_2pt_sens_with_tail_spikes(v5a_wm)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sens_p = td_p / "sensitivity.json"
            sens_p.write_text(json.dumps(sens), encoding="utf-8")
            out_wm = td_p / "wm.json"
            out_rm = td_p / "rm.json"
            out_rep = td_p / "rep.json"
            rc = bmp.main(
                [
                    "--sensitivity",
                    str(sens_p),
                    "--v5a-width-map",
                    str(v5a_wm),
                    "--out-fitq-map",
                    str(out_wm),
                    "--out-repack-map",
                    str(out_rm),
                    "--out-report",
                    str(out_rep),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_wm.is_file() and out_rm.is_file() and out_rep.is_file())
            rep = json.loads(out_rep.read_text(encoding="utf-8"))
            self.assertEqual(rep["monotonic_downgrades_vs_v5a"], 0)
            self.assertLessEqual(rep["projected_v6b_q4rm_bytes"], p6b.V5A_SHIPPED_Q4RM_BYTES)

    def test_single_domain_sensitivity_without_domain_units_key(self) -> None:
        v5a_wm = V5_DIR / "auto_width_map_v5a.json"
        self.assertTrue(v5a_wm.is_file(), f"Missing real V5-A floor: {v5a_wm}")

        sens = tv6._make_synthetic_sens()
        sens["domains"] = ["general"]
        sens.pop("domain_units", None)
        base_rc = next(iter(sens["route_counts"].values()))
        sens["route_counts"] = {"general": {lid: list(c) for lid, c in base_rc.items()}}

        v5_floor, _ = bmp._load_v5a_expert_floor(v5a_wm)
        spiked: list[tuple[int, int]] = []
        re_map: dict[str, dict[str, dict[str, list[float]]]] = {
            "gate_up": {"general": {}},
            "down": {"general": {}},
        }
        for lid in range(40):
            re_map["gate_up"]["general"][str(lid)] = [1.0] * 256
            re_map["down"]["general"][str(lid)] = [1.0] * 256
            if lid >= 36:
                picked = [e for e in range(256) if v5_floor[(lid, "down", e)] == "2"][:2]
                for e in picked:
                    spiked.append((lid, e))
                    re_map["down"]["general"][str(lid)][e] = 12.0
        sens["routed_energy"] = re_map

        fitq_wm, repack_map, rep = bmp.build_monotonic_plus_v6b(
            sens,
            v5a_width_map_path=v5a_wm,
            v5a_report_path=None,
            drop_w1_sign=True,
        )
        self.assertEqual(fitq_wm["format"], "qf-widthmap/1")
        self.assertEqual(len(fitq_wm["groups"]), 20_902)
        self.assertEqual(rep["monotonic_downgrades_vs_v5a"], 0)
        self.assertGreater(rep["promoted_over_v5a_count"], 0)
        self.assertLessEqual(rep["projected_v6b_q4rm_bytes"], p6b.V5A_SHIPPED_Q4RM_BYTES)
        self.assertGreaterEqual(rep["tail_floor_pinned_count"], len(spiked))
        for lid, e in spiked:
            tok = fitq_wm["groups"][f"model.language_model.layers.{lid}.mlp.experts.{e}.down"]
            self.assertGreaterEqual(bmp.CODE_RANK[tok], bmp.CODE_RANK["2.5"])
        self.assertIn("general", rep["per_domain_expert_kl_delta_pct"])
        self.assertLess(rep["per_domain_expert_kl_delta_pct"]["general"], 0.0)
        self.assertGreater(repack_map["demoted_tensor_count"], 100)


class TestPatchFitqAcWs28xV100(unittest.TestCase):
    @staticmethod
    def _load_helper_ns() -> dict[str, Any]:
        ns: dict[str, Any] = {
            "torch": torch,
            "nn": nn,
            "contextlib": contextlib,
            "Path": Path,
            "time": time,
            "Any": Any,
        }
        exec(compile(pws2._HELPER_BLOCK, "<ws2_helper_block>", "exec"), ns)
        return ns

    def test_synthetic_23_hunks_check_apply_idempotent_and_revert(self) -> None:
        # Build a valid, compilable synthetic distill.py embedding every anchor inside distinct stubs
        # so all 23 hunks can be tested end-to-end (check -> apply -> idempotent -> backup revert -> hunk revert).
        parts = [
            "import argparse, contextlib, math, time\n",
            "from pathlib import Path\n",
            "import torch\n",
            "import torch.nn as nn\n",
        ]
        # Verify hunk count is intact and each anchor is unique in the synthetic fixture
        self.assertGreaterEqual(len(pws2.HUNK_SPECS), 20)
        for idx, (name, old, _new) in enumerate(pws2.HUNK_SPECS):
            if idx == 0:
                parts.append("\n" + old + "\n")
            else:
                parts.append(f"\n# --- anchor_{idx}_{name} ---\n{old}\n")
        fixture_text = "".join(parts)

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "distill.py"
            orig_bytes = fixture_text.encode("utf-8")
            orig_sha = hashlib.sha256(orig_bytes).hexdigest()
            target.write_bytes(orig_bytes)

            # 1. Check UNPATCHED
            st0 = pws2.check_patch_state(target)
            self.assertEqual(st0["state"], "UNPATCHED", f"Anchor drift: {st0}")

            # 2. Apply (skip py_compile on synthetic fragment, tested on real upstream if present)
            res1 = pws2.apply_patch(target, verify_compile=False)
            self.assertEqual(res1["action"], "APPLIED")
            self.assertEqual(res1["state"], "PATCHED")
            self.assertEqual(res1["n_hunks_applied"], len(pws2.HUNK_SPECS))
            patched_txt = target.read_text(encoding="utf-8")
            self.assertIn("--multi-gpu-layers", patched_txt)
            self.assertIn("--teacher-gpus", patched_txt)
            self.assertIn("--amp-dtype", patched_txt)
            self.assertIn("--save-every", patched_txt)
            self.assertIn("--resume", patched_txt)
            self.assertIn("--cpu-layer-offload", patched_txt)

            # 3. Idempotent re-apply
            res2 = pws2.apply_patch(target, verify_compile=False)
            self.assertEqual(res2["action"], "ALREADY_PATCHED")

            # 4. Revert via backup -> byte-exact original SHA
            rev1 = pws2.revert_patch(target)
            self.assertEqual(rev1["action"], "REVERTED_FROM_BACKUP")
            self.assertEqual(rev1["restored_sha256"], orig_sha)
            self.assertEqual(target.read_bytes(), orig_bytes)

            # 5. Re-apply, delete backup, revert purely via reverse hunks -> byte-exact original SHA!
            pws2.apply_patch(target, verify_compile=False)
            pws2.backup_path_for(target).unlink()
            rev2 = pws2.revert_patch(target)
            self.assertEqual(rev2["action"], "REVERTED_BY_HUNKS")
            self.assertEqual(rev2["restored_sha256"], orig_sha)
            self.assertEqual(target.read_bytes(), orig_bytes)

        r_help = subprocess.run(
            [sys.executable, str(THIS_DIR / "patch_fitq_ac_ws2_8xv100.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for multi-GPU & autograd parity tests")
    def test_plan_multi_gpu_layers_and_volta_amp_resolution(self) -> None:
        ns = self._load_helper_ns()
        plan_fn = ns["_plan_multi_gpu_layers"]
        amp_fn = ns["_resolve_distill_amp_dtype"]

        # Contiguous 5 layers/V100 across 8 GPUs (preserves NV6 pairs 0<->1, 2<->3, 4<->5, 6<->7)
        devs, layer_devs = plan_fn("0,1,2,3,4,5,6,7", 40, torch.device("cpu"))
        self.assertEqual(len(devs), 8)
        self.assertEqual(len(layer_devs), 40)
        for g in range(8):
            self.assertEqual(devs[g], torch.device(f"cuda:{g}"))
            for l in range(g * 5, (g + 1) * 5):
                self.assertEqual(layer_devs[l], torch.device(f"cuda:{g}"))

        # Empty spec falls back cleanly to single device
        d0, ld0 = plan_fn(None, 40, torch.device("cpu"))
        self.assertEqual(d0, [torch.device("cpu")])
        self.assertEqual(ld0, [torch.device("cpu")] * 40)

        # Explicit fp16 / bf16 resolution
        self.assertEqual(amp_fn("fp16", torch.device("cpu")), (torch.float16, "fp16"))
        self.assertEqual(amp_fn("bf16", torch.device("cpu")), (torch.bfloat16, "bf16"))

        # Auto Volta sm_70 -> fp16 vs Ampere sm_80 -> bf16 (monkeypatch capability cleanly)
        orig_cap = torch.cuda.get_device_capability
        try:
            torch.cuda.get_device_capability = lambda _d: (7, 0)  # type: ignore[assignment]
            self.assertEqual(amp_fn("auto", torch.device("cuda:0")), (torch.float16, "fp16"))
            torch.cuda.get_device_capability = lambda _d: (8, 0)  # type: ignore[assignment]
            self.assertEqual(amp_fn("auto", torch.device("cuda:0")), (torch.bfloat16, "bf16"))
        finally:
            torch.cuda.get_device_capability = orig_cap  # type: ignore[assignment]

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for GradScaleGuard & multidev clip tests")
    def test_grad_scale_guard_and_multidev_clip(self) -> None:
        ns = self._load_helper_ns()
        Guard = ns["_V100GradScaleGuard"]
        clip_fn = ns["_ws2_clip_grad_norm_multidev"]

        dev2 = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        p_fp32 = nn.Parameter(torch.randn(16, dtype=torch.float32, device="cpu"))
        p_fp16 = nn.Parameter(torch.randn(16, dtype=torch.float16, device=dev2))

        g = Guard(init_scale=1024.0, growth_interval=2)
        p_fp32.grad = torch.full_like(p_fp32, 2048.0)
        p_fp16.grad = torch.full_like(p_fp16, 512.0)
        self.assertTrue(g.unscale_and_check_finite([p_fp32, p_fp16]))
        self.assertAlmostEqual(float(p_fp32.grad[0].item()), 2.0, places=5)
        self.assertAlmostEqual(float(p_fp16.grad[0].item()), 0.5, places=3)

        # Inject Inf -> must reject step and halve scale to 512.0
        p_fp16.grad[0] = float("inf")
        self.assertFalse(g.unscale_and_check_finite([p_fp32, p_fp16]))
        self.assertEqual(g.skipped_steps, 1)
        self.assertEqual(g.scale, 512.0)

        # Two clean steps -> scale grows back to target_scale (1024.0)
        p_fp32.grad = torch.full_like(p_fp32, 512.0)
        p_fp16.grad = torch.full_like(p_fp16, 256.0)
        self.assertTrue(g.unscale_and_check_finite([p_fp32, p_fp16]))
        self.assertEqual(g.scale, 512.0)
        p_fp32.grad = torch.full_like(p_fp32, 512.0)
        p_fp16.grad = torch.full_like(p_fp16, 256.0)
        self.assertTrue(g.unscale_and_check_finite([p_fp32, p_fp16]))
        self.assertEqual(g.scale, 1024.0)

        # Multi-device global L2 norm clipping parity
        p_a = nn.Parameter(torch.zeros(4, device="cpu"))
        p_b = nn.Parameter(torch.zeros(4, device=dev2))
        p_a.grad = torch.tensor([3.0, 0.0, 0.0, 0.0], device="cpu")
        p_b.grad = torch.tensor([4.0, 0.0, 0.0, 0.0], device=dev2)
        norm = clip_fn([p_a, p_b], max_norm=2.5)
        self.assertAlmostEqual(norm, 5.0, places=5)
        clipped_norm = (float(p_a.grad.pow(2).sum().item()) + float(p_b.grad.pow(2).sum().item())) ** 0.5
        self.assertAlmostEqual(clipped_norm, 2.5, places=4)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for synthetic multi-device autograd & resume parity")
    def test_synthetic_multidev_checkpoint_grad_parity_and_resume_roundtrip(self) -> None:
        ns = self._load_helper_ns()
        save_ckpt = ns["_ws2_save_resume_ckpt"]
        move_opt = ns["_ws2_move_optimizer_state_to_params"]
        clip_fn = ns["_ws2_clip_grad_norm_multidev"]

        torch.manual_seed(1359)
        d0 = torch.device("cpu")
        d1 = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        layer_devs = [d0, d0, d1, d1]

        ref_layers = nn.ModuleList([nn.Linear(16, 16, bias=True) for _ in range(4)])
        pipe_layers = nn.ModuleList([copy.deepcopy(m).to(layer_devs[i]) for i, m in enumerate(ref_layers)])

        x_in = torch.randn(3, 16)
        target_y = torch.randn(3, 16)

        # 1) Single-device reference forward/backward
        h_ref = x_in.clone()
        for m in ref_layers:
            h_ref = torch.tanh(m(h_ref))
        loss_ref = (h_ref - target_y).pow(2).mean()
        loss_ref.backward()

        # 2) Multi-device checkpointed pipeline forward/backward matching patched distill.py pattern
        h_pipe = x_in.to(layer_devs[0]).requires_grad_(True)
        for i, m in enumerate(pipe_layers):
            ldev = layer_devs[i]

            def _fn(inp: torch.Tensor, mod: nn.Module = m, dev_i: torch.device = ldev) -> torch.Tensor:
                if inp.device != dev_i:
                    inp = inp.to(dev_i)
                return torch.tanh(mod(inp))

            h_pipe = _torch_checkpoint(_fn, h_pipe, use_reentrant=False)
        loss_pipe = (h_pipe - target_y.to(layer_devs[-1])).pow(2).mean()
        loss_pipe.backward()

        self.assertAlmostEqual(float(loss_ref.item()), float(loss_pipe.item()), places=6)
        max_grad_diff = 0.0
        for mr, mp in zip(ref_layers, pipe_layers):
            for pr, pp in zip(mr.parameters(), mp.parameters()):
                diff = float((pr.grad - pp.grad.cpu()).abs().max().item())
                max_grad_diff = max(max_grad_diff, diff)
        self.assertLess(max_grad_diff, 1e-5, f"Multi-device checkpoint grad mismatch: {max_grad_diff}")

        # 3) Save/resume checkpoint round-trip parity (uninterrupted 4 steps vs 2 + save/load + 2)
        def _build_pair(seed: int) -> tuple[nn.ModuleList, torch.optim.AdamW]:
            torch.manual_seed(seed)
            base = [nn.Linear(16, 16, bias=True) for _ in range(4)]
            mods = nn.ModuleList([copy.deepcopy(m).to(layer_devs[i]) for i, m in enumerate(base)])
            opt = torch.optim.AdamW(list(mods.parameters()), lr=1e-2)
            return mods, opt

        def _run_step(mods: nn.ModuleList, opt: torch.optim.Optimizer, bx: torch.Tensor, by: torch.Tensor) -> None:
            opt.zero_grad(set_to_none=True)
            h = bx.to(layer_devs[0])
            for i, m in enumerate(mods):
                if h.device != layer_devs[i]:
                    h = h.to(layer_devs[i])
                h = torch.tanh(m(h))
            loss = (h - by.to(layer_devs[-1])).pow(2).mean()
            loss.backward()
            clip_fn(list(mods.parameters()), 1.0)
            opt.step()

        torch.manual_seed(42)
        batches = [(torch.randn(2, 16), torch.randn(2, 16)) for _ in range(4)]

        m_full, opt_full = _build_pair(77)
        for bx, by in batches:
            _run_step(m_full, opt_full, bx, by)

        m_res, opt_res = _build_pair(77)
        for bx, by in batches[:2]:
            _run_step(m_res, opt_res, bx, by)

        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "resume.pt"
            save_ckpt(
                ckpt_p,
                {
                    "params": [p.detach().cpu().clone() for p in m_res.parameters()],
                    "optimizer": opt_res.state_dict(),
                    "step": 2,
                },
            )
            m_res2, opt_res2 = _build_pair(999)  # intentionally different init!
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for p, saved in zip(m_res2.parameters(), ck["params"]):
                    p.copy_(saved.to(device=p.device, dtype=p.dtype))
            opt_res2.load_state_dict(ck["optimizer"])
            move_opt(opt_res2)
            # Confirm optimizer state tensors moved onto each parameter's assigned device
            for p in m_res2.parameters():
                st = opt_res2.state[p]
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        self.assertEqual(v.device, p.device)
            for bx, by in batches[2:]:
                _run_step(m_res2, opt_res2, bx, by)

        max_w_diff = max(
            float((p1.detach().cpu() - p2.detach().cpu()).abs().max().item())
            for p1, p2 in zip(m_full.parameters(), m_res2.parameters())
        )
        self.assertLess(max_w_diff, 1e-6, f"Resume weight divergence: {max_w_diff}")


class TestAvx512VnniPack(unittest.TestCase):
    def test_numpy_fallback_fwht64_w4_tile32_and_vnni_dot(self) -> None:
        rng = np.random.default_rng(1359)
        x = rng.standard_normal((64, 256)).astype(np.float32)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(256,))

        # 1) Normalized FWHT-64 involution check: fwht64(fwht64(x)) == x
        y = avx.fwht64_f32(x, signs=None, lib=None)
        x_back = avx.fwht64_f32(y, signs=None, lib=None)
        self.assertLess(float(np.max(np.abs(x - x_back))), 1e-5)

        # Signed FWHT-64 matches explicit sign flip + unsigned FWHT-64
        ys = avx.fwht64_f32(x, signs=signs, lib=None)
        ys_ref = avx.fwht64_f32(x * signs.astype(np.float32)[None, :], signs=None, lib=None)
        self.assertLess(float(np.max(np.abs(ys - ys_ref))), 1e-6)

        # 2) W4_G64 TILE32 parity with repack_v5a_to_v6e.py (including --device avx512 hook!)
        raw_avx, m_avx = avx.quant_pack_w4_g64_tile32(x, exp_bias=7, lib=None)
        raw_cpu, m_cpu = r6.quantize_w4_g64_tile32(x, exp_bias=7, device="cpu")
        raw_hook, _m_hook = r6.quantize_w4_g64_tile32(x, exp_bias=7, device="avx512")
        self.assertEqual(raw_avx, raw_cpu)
        self.assertEqual(raw_hook, raw_cpu)
        self.assertEqual(m_avx["scale_audit"]["subnormal"], 0)
        self.assertGreater(m_avx["cos"], 0.99)
        self.assertAlmostEqual(m_avx["cos"], m_cpu["cos"], places=6)

        # 3) VNNI exact int32 dot product
        a_u8 = rng.integers(0, 256, size=(8, 128), dtype=np.uint8)
        b_i8 = rng.integers(-128, 128, size=(12, 128), dtype=np.int8)
        c_out = avx.dot_u8_i8_vnni(a_u8, b_i8, lib=None)
        c_ref = a_u8.astype(np.int32) @ b_i8.astype(np.int32).T
        self.assertTrue(np.array_equal(c_out, c_ref))

    def test_gcc_avx512_vnni_compile_and_c_vs_numpy_bitexact_parity(self) -> None:
        bash = _bash_runner()
        if not bash:
            self.skipTest("No bash/WSL runtime available for GCC AVX-512 compile check")

        c_src = THIS_DIR / "avx512_vnni_pack.c"
        self.assertTrue(c_src.is_file())
        c_src_posix = _win_to_wsl_path(c_src) if os.name == "nt" else str(c_src.resolve())

        # Check gcc availability first
        chk_gcc = subprocess.run([*bash, "-c", "command -v gcc"], capture_output=True, text=True)
        if chk_gcc.returncode != 0:
            self.skipTest("gcc not installed in bash/WSL environment")

        # 1) Strict ws2 AVX-512F/BW/VL/VNNI -Werror compile + VPDPBUSD instruction verification
        compile_script = (
            "set -euo pipefail\n"
            "td=$(mktemp -d)\n"
            "trap 'rm -rf \"$td\"' EXIT\n"
            f"gcc -O3 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -fopenmp -shared -fPIC "
            f"-Wall -Wextra -Werror '{c_src_posix}' -o \"$td/lib_avx512.so\" -lm\n"
            "cnt=$(objdump -d \"$td/lib_avx512.so\" | grep -c vpdpbusd || true)\n"
            "echo \"VPDPBUSD_COUNT=$cnt\"\n"
            "test \"$cnt\" -ge 1\n"
        )
        r_avx = subprocess.run([*bash, "-s"], input=compile_script.encode("utf-8"), capture_output=True)
        out_avx = r_avx.stdout.decode("utf-8", errors="replace")
        err_avx = r_avx.stderr.decode("utf-8", errors="replace")
        self.assertEqual(r_avx.returncode, 0, f"GCC AVX-512 VNNI build failed:\n{out_avx}\n{err_avx}")
        self.assertIn("VPDPBUSD_COUNT=", out_avx)

        # 2) Portable OpenMP compile + live ctypes execution comparing C output byte-exact vs NumPy!
        rng = np.random.default_rng(2026)
        w = rng.standard_normal((64, 256)).astype(np.float32)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(256,))
        a_u8 = rng.integers(0, 256, size=(6, 128), dtype=np.uint8)
        b_i8 = rng.integers(-128, 128, size=(10, 128), dtype=np.int8)

        fwht_ref = avx.fwht64_f32(w, signs=signs, lib=None)
        w4_ref, _ = r6.quantize_w4_g64_tile32(w, exp_bias=7, device="cpu")
        dot_ref = a_u8.astype(np.int32) @ b_i8.astype(np.int32).T

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            (td_p / "w.bin").write_bytes(w.tobytes())
            (td_p / "signs.bin").write_bytes(signs.tobytes())
            (td_p / "a_u8.bin").write_bytes(a_u8.tobytes())
            (td_p / "b_i8.bin").write_bytes(b_i8.tobytes())
            td_posix = _win_to_wsl_path(td_p) if os.name == "nt" else str(td_p.resolve())

            parity_script = (
                "set -euo pipefail\n"
                "so=$(mktemp --suffix=.so)\n"
                "trap 'rm -f \"$so\"' EXIT\n"
                f"gcc -O3 -fopenmp -shared -fPIC -Wall -Wextra -Werror '{c_src_posix}' -o \"$so\" -lm\n"
                f"python3 - \"$so\" '{td_posix}' <<'PY'\n"
                "import ctypes, pathlib, sys\n"
                "so_p, d = sys.argv[1], pathlib.Path(sys.argv[2])\n"
                "lib = ctypes.CDLL(so_p)\n"
                "lib.v6b_abi_features.restype = ctypes.c_uint32\n"
                "assert (lib.v6b_abi_features() & (1 << 3)) != 0, 'OpenMP bit missing'\n"
                "w = bytearray((d / 'w.bin').read_bytes())\n"
                "s = (d / 'signs.bin').read_bytes()\n"
                "fw = bytearray(w)\n"
                "buf_fw = (ctypes.c_char * len(fw)).from_buffer(fw)\n"
                "buf_s = ctypes.create_string_buffer(s, len(s))\n"
                "assert lib.v6b_fwht64_f32_omp(buf_fw, 64, 256, buf_s) == 0\n"
                "(d / 'fwht_c.bin').write_bytes(bytes(fw))\n"
                "w_in = ctypes.create_string_buffer(bytes(w), len(w))\n"
                "w4_out = (ctypes.c_uint8 * (2 * 17 * 256))()\n"
                "metrics = (ctypes.c_double * 4)()\n"
                "assert lib.v6b_quant_pack_w4_g64_tile32_omp(w_in, w4_out, 64, 256, 7, metrics) == 0\n"
                "(d / 'w4_c.bin').write_bytes(bytes(w4_out))\n"
                "q8_out = (ctypes.c_uint8 * (2 * 34 * 256))()\n"
                "dq_out = (ctypes.c_float * (64 * 256))()\n"
                "assert lib.v6b_quant_pack_q8_g64_tile32_omp(w_in, q8_out, 64, 256, 7) == 0\n"
                "assert lib.v6b_dequant_q8_g64_tile32_omp(q8_out, dq_out, 64, 256, 7) == 0\n"
                "(d / 'dq8_c.bin').write_bytes(bytes(dq_out))\n"
                "a = (d / 'a_u8.bin').read_bytes()\n"
                "b = (d / 'b_i8.bin').read_bytes()\n"
                "dot_out = (ctypes.c_int32 * 60)()\n"
                "assert lib.v6b_dot_u8_i8_vnni_omp(ctypes.create_string_buffer(a, len(a)), ctypes.create_string_buffer(b, len(b)), dot_out, 6, 10, 128) == 0\n"
                "(d / 'dot_c.bin').write_bytes(bytes(dot_out))\n"
                "PY\n"
            )
            r_par = subprocess.run([*bash, "-s"], input=parity_script.encode("utf-8"), capture_output=True)
            err_par = r_par.stderr.decode("utf-8", errors="replace")
            self.assertEqual(r_par.returncode, 0, f"C parity runner failed:\n{err_par}")

            fwht_c = np.frombuffer((td_p / "fwht_c.bin").read_bytes(), dtype=np.float32).reshape(64, 256)
            w4_c = (td_p / "w4_c.bin").read_bytes()
            dq8_c = np.frombuffer((td_p / "dq8_c.bin").read_bytes(), dtype=np.float32).reshape(64, 256)
            dot_c = np.frombuffer((td_p / "dot_c.bin").read_bytes(), dtype=np.int32).reshape(6, 10)

            self.assertLessEqual(float(np.max(np.abs(fwht_c - fwht_ref))), 1e-6)
            self.assertEqual(w4_c, w4_ref, "C W4_G64 TILE32 output diverged from NumPy reference!")
            self.assertLess(float(np.max(np.abs(dq8_c - w))), 0.05)
            self.assertTrue(np.array_equal(dot_c, dot_ref), "C VNNI dot output diverged from NumPy int32!")


class TestRunV6BWs2MasterScript(unittest.TestCase):
    def test_ws2_script_policy_flags_syntax_dry_run_and_resume_guards(self) -> None:
        sh_path = THIS_DIR / "run_v6b_ws2_8xv100.sh"
        raw = sh_path.read_bytes()
        self.assertEqual(raw.count(b"\r\n"), 0, "run_v6b_ws2_8xv100.sh must have LF line endings only!")
        txt = raw.decode("utf-8")
        self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300])

        # ZERO pip install, apt install, apt-get install, or --single-node in executable lines
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            self.assertNotIn("pip install", s)
            self.assertNotIn("apt install", s)
            self.assertNotIn("apt-get install", s)
            self.assertNotIn("--single-node", s)

        # ZERO stale/non-existent upstream flags
        for stale in ("--rot-in-override", "--calib-text", "fitq.cli hout", "fitq.cli sensitivity", "fitq.cli verify", "--check-payloads"):
            self.assertNotIn(stale, txt)

        # Verify all critical ws2 topology, preflight, and multi-GPU flags exist
        for req in (
            "PY_MAIN=",
            "PY_DATA=",
            "idle_hardware_preflight",
            "nvidia-smi",
            "numactl",
            "/dev/shm/v6b_ws2",
            "--block",
            "--mem-divisor",
            "--max-minutes 0",
            "--merge-procs 48",
            "--clean-shard",
            "--clean-merge",
            "--shard",
            "build_monotonic_plus_v6b.py",
            "--expert-workers",
            "--pipeline 2",
            "--worker",
            "--idle-exit-min 15",
            "patch_fitq_ac_ws2_8xv100.py",
            "--amp-dtype fp16",
            "--multi-gpu-layers",
            "--teacher-gpus",
            "--eval-gpus",
            "--save-every",
            "--resume",
            "avx512_vnni_pack.c",
            "V6B_AVX512_LIB=",
            "--device avx512",
            "MAX_Q4RM_BYTES=",
            "--teacher-device cuda:0",
            "--drafter-device cuda:1",
            "ThinkingCap",
        ):
            self.assertIn(req, txt, f"Missing required ws2 hook/flag: {req}")

        bash = _bash_runner()
        if not bash:
            self.skipTest("No bash/WSL runtime available for shell dry-run")

        sh_posix = _win_to_wsl_path(sh_path) if os.name == "nt" else str(sh_path.resolve())

        # 1) bash -n syntax check
        r_chk = subprocess.run([*bash, "-n", sh_posix], capture_output=True, text=True)
        self.assertEqual(r_chk.returncode, 0, f"bash -n failed: {r_chk.stderr}")

        # 2) Full --dry-run check across all stages (0, 1a, 1b, 2a, 2b, 3)
        r_dry = subprocess.run([*bash, sh_posix, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(r_dry.returncode, 0, f"ws2 --dry-run failed: {r_dry.stderr}")
        out = r_dry.stdout
        for needle in (
            "DRY_RUN=1",
            "Preflight DRY-RUN",
            "GPU0 (NUMA0, 12T)",
            "GPU3 (NUMA0, 12T)",
            "GPU4 (NUMA1, 12T)",
            "GPU7 (NUMA1, 12T)",
            "--block 0/8 --mem-divisor 8",
            "--block 7/8 --mem-divisor 8",
            "--clean-shard 0/8",
            "--clean-shard 7/8",
            "--clean-merge 8",
            "--shard 0/8",
            "--shard 7/8",
            "build_monotonic_plus_v6b.py",
            "--expert-workers --pipeline 2 --write-procs 24 --write-threads 2",
            "--worker --idle-exit-min 15",
            "--amp-dtype fp16 --grad-scale 1024 --multi-gpu-layers 0,1,2,3,4,5,6,7",
            "--teacher-gpus 0,1,2,3,4,5,6,7 --eval-gpus 0,1,2,3,4,5,6,7 --save-every 8 --resume",
            "/build/libv6b_avx512_pack.so",
            "--device avx512",
            "--teacher-device cuda:0 --drafter-device cuda:1 --cache-teacher-ram",
        ):
            self.assertIn(needle, out, f"Missing expected ws2 dry-run output: {needle}")

        # 3) Stage 1A resume guard probe: skip existing manifest.json & sensitivity.json, override with --force
        resume_probe = (
            "set -euo pipefail\n"
            "td=$(mktemp -d)\n"
            "trap 'rm -rf \"$td\"' EXIT\n"
            "mkdir -p \"$td/hout_256x4096\" \"$td/sensitivity_256x4096\"\n"
            "touch \"$td/hout_256x4096/manifest.json\" \"$td/sensitivity_256x4096/sensitivity.json\"\n"
            f"WORK_DIR=\"$td\" bash '{sh_posix}' --only 1a --dry-run\n"
            "echo '---FORCE---'\n"
            f"WORK_DIR=\"$td\" bash '{sh_posix}' --only 1a --force --dry-run\n"
        )
        r_res = subprocess.run([*bash, "-s"], input=resume_probe.encode("utf-8"), capture_output=True)
        res_out = r_res.stdout.decode("utf-8", errors="replace")
        res_err = r_res.stderr.decode("utf-8", errors="replace")
        self.assertEqual(r_res.returncode, 0, f"ws2 resume probe failed: {res_err}")
        no_force_out, force_out = res_out.split("---FORCE---", 1)
        self.assertIn("skipping fitq.convert.hout", no_force_out)
        self.assertIn("skipping auto_sensitivity", no_force_out)
        self.assertNotIn("--block 0/8", no_force_out)
        self.assertNotIn("--clean-shard 0/8", no_force_out)
        self.assertIn("--block 0/8", force_out)
        self.assertIn("--clean-shard 0/8", force_out)


class TestV6DirectoryHygiene(unittest.TestCase):
    def test_hw_quant_v6_hygiene_spdx_crlf_and_compile(self) -> None:
        # Build leak regex dynamically so this test file never embeds literal host paths
        p_win_u = "C:" + "\\\\" + "Users"
        p_win_d = "D:" + "\\\\" + "AI"
        leak_re = re.compile(rf"{p_win_u}|{p_win_d}|192\.168\.|10\.\d+\.\d+\.\d+")

        for p in sorted(THIS_DIR.glob("*")):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix, (".so", ".bak", ".tmp"), f"Stray build/temp artifact in v6/: {p.name}")
            b = p.read_bytes()
            self.assertEqual(b.count(b"\r\n"), 0, f"CRLF found in {p.name}")
            txt = b.decode("utf-8", errors="replace")
            self.assertEqual(leak_re.findall(txt), [], f"Hygiene leak in {p.name}")
            if p.suffix in (".py", ".sh", ".md", ".c"):
                self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:400], f"Missing SPDX in {p.name}")
            if p.suffix == ".py":
                py_compile.compile(str(p), doraise=True)


if __name__ == "__main__":
    unittest.main()
