#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v7_moonshot_cluster_recal.py — Comprehensive V2 Unit Tests for Lossless Expert Super-Clustering & +0 B Recalibration.

Covers:
  1. `cluster_v7_experts.py` V2:
       - Bilingual (AR + EN + Code) co-activation graph fusion without clique dilution
       - Spectral + greedy-clique `2 MiB` and `4 MiB` UFS super-extent packing + 2-opt refinement
         on mixed-code (`fq1p5` 592 KiB / `fq3` 1,168 KiB / `fq4` 1,552 KiB) expert slabs
       - Exact contiguous `preadv` burst coalescing & 2 MiB / 4 MiB extent reduction across ALL 3 domains
       - End-to-end FITQ 2.0 mixed-code (`fq1p5`/`fq3`/`fq4`/`plain8`) `.q4rm` repack + `--verify-bitexact`
       - Exact 0-ULP mathematical MoE output equivalence on decoded FITQ 2.0 mixed-code `.q4rm`
       - Fail-closed tamper detection (1-bit flip in FTQ2 tiles, s_row, router, banned code `fq2p5`)
       - Hard `--max-q4rm-bytes` auto-fit inter-layer alignment guard (`2 MiB -> 4 KiB` fallback & hard fail)
       - CLI `--self-test`, `--sensitivity` alias, bilingual `.npz` loader
  2. `recalibrate_router_norms_v7.py` V2:
       - Expanded Qwen4 `+0 B` whitelist (`router`, `norms`, `hyper_connection`, `s_row`) & frozen rejections
       - Bilingual AR / EN / Code token domain classifier & `BilingualKLFlipGuard` (`--max-flip-regress 0`)
       - Pure-NumPy FITQ 2.0 mixed-code (`fq1p5`/`fq3`/`fq4`) + HyperConnection + Router + 1D-Norm + FP32 `s_row`
         joint recalibration proving simultaneous AR/EN/Code KL reduction with 0 flip regressions & frozen trellis SHA-256
       - Adversarial monolingual update proving fail-closed bit-exact rollback when ANY domain regresses
       - Direct `+0 B` `.q4rm` (`FTQ2` FP32 `s_row` + router/HC/1D-norm) patching & 100% frozen tiles bit-identity
       - Direct `+0 B` FITQ 2.0 sharded `safetensors` patching & `Fitq2CheckpointReader` cryptographic verification
       - Fail-closed rejection of non-whitelisted tensors, subnormal/NaN/zero `s_row`, and shape mismatches
       - CLI `--self-test-fitq2` & `--apply-deltas` round-trip
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _d in (str(THIS_DIR), str(TOOLS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import cluster_v7_experts as cve  # noqa: E402
import fitq2_manifest_reader as f2r  # noqa: E402
import pack_v7_fitq2_q4rm as p2q  # noqa: E402
import recalibrate_router_norms_v7 as rrn  # noqa: E402


def _make_mixed_fitq2_ckpt(
    ckpt_dir: Path,
    *,
    n_layers: int = 2,
    n_experts: int = 6,
    hidden: int = 64,
    inter: int = 32,
    codes: list[str] | None = None,
    with_hc_and_norms: bool = False,
    seed: int = 20261225,
) -> list[dict[str, Any]]:
    """Build a valid FITQ 2.0 Container v2 checkpoint with mixed-code (`fq1p5`/`fq3`/`fq4`) experts."""
    rng = np.random.default_rng(seed)
    c_list = codes or ["fq1p5", "fq3", "fq4", "fq1p5", "fq3", "fq4"]
    assert len(c_list) == n_experts
    recs: list[dict[str, Any]] = []

    for lid in range(n_layers):
        sig_in = rng.integers(0, 1 << 32, size=(hidden // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": f"L{lid}.in.mlp",
            "record": {"kind": "signs", "layer": lid, "role": "signs", "shape": [hidden], "block": 32, "n": hidden},
            "part_blobs": {"bits": (f"L{lid}.in.mlp.signs", "U32", sig_in.shape, sig_in.tobytes())},
        })
        rw = (rng.standard_normal((n_experts, hidden)).astype("<f4") * 0.25)
        recs.append({
            "name": f"model.language_model.layers.{lid}.mlp.gate.weight",
            "record": {
                "kind": "exact",
                "layer": lid,
                "role": "router",
                "shape": [n_experts, hidden],
                "dtype": "F32",
            },
            "part_blobs": {
                "data": (
                    f"model.language_model.layers.{lid}.mlp.gate.weight",
                    "F32",
                    rw.shape,
                    rw.tobytes(),
                )
            },
        })

        if with_hc_and_norms:
            hc_n = rng.uniform(0.8, 1.2, size=(hidden,)).astype("<f4")
            recs.append({
                "name": f"model.language_model.layers.{lid}.mlp_hyper_connection.hc_norm.weight",
                "record": {
                    "kind": "exact",
                    "layer": lid,
                    "role": "norms",
                    "shape": [hidden],
                    "dtype": "F32",
                },
                "part_blobs": {
                    "data": (
                        f"model.language_model.layers.{lid}.mlp_hyper_connection.hc_norm.weight",
                        "F32",
                        hc_n.shape,
                        hc_n.tobytes(),
                    )
                },
            })
            sg = rng.normal(0.0, 0.2, size=(1, hidden)).astype("<f4")
            recs.append({
                "name": f"model.language_model.layers.{lid}.mlp.shared_expert_gate.weight",
                "record": {
                    "kind": "exact",
                    "layer": lid,
                    "role": "router",
                    "shape": [1, hidden],
                    "dtype": "F32",
                },
                "part_blobs": {
                    "data": (
                        f"model.language_model.layers.{lid}.mlp.shared_expert_gate.weight",
                        "F32",
                        sg.shape,
                        sg.tobytes(),
                    )
                },
            })

        for e in range(n_experts):
            cname = c_list[e]
            is_p8 = (cname == "plain8")
            sp = None if is_p8 else f2r.FQ2_CODES[cname]
            for proj, nr, nc in (("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)):
                tname = f"model.language_model.layers.{lid}.mlp.experts.{e}.{proj}.weight"
                sr = np.linspace(0.03, 0.14, nr, dtype="<f4")
                if is_p8:
                    u8_m = rng.integers(0, 256, size=(nr, nc), dtype=np.uint8)
                    recs.append({
                        "name": tname,
                        "record": {
                            "kind": "plain8",
                            "layer": lid,
                            "role": "experts",
                            "shape": [nr, nc],
                            "rot_in": 32 if proj != "down_proj" else 1,
                            "rot_out": 1,
                            "sign_in": f"L{lid}.in.mlp" if proj != "down_proj" else None,
                        },
                        "part_blobs": {
                            "u8": (f"{tname}.u8", "U8", u8_m.shape, u8_m.tobytes()),
                            "s_row": (f"{tname}.s_row", "F32", sr.shape, sr.tobytes()),
                        },
                    })
                else:
                    assert sp is not None
                    st = rng.integers(0, 1 << 32, size=(nc // 16, nr // 16, sp.W), dtype=np.uint64).astype("<u4")
                    recs.append({
                        "name": tname,
                        "record": {
                            "kind": "packed",
                            "layer": lid,
                            "role": "experts",
                            "shape": [nr, nc],
                            "code": cname,
                            "effort": "1x",
                            "rot_in": 32 if proj != "down_proj" else 1,
                            "rot_out": 1,
                            "sign_in": f"L{lid}.in.mlp" if proj != "down_proj" else None,
                            "tile_order": "input_major",
                            "unit": sp.default_unit_f32,
                        },
                        "part_blobs": {
                            "streams": (f"{tname}.streams", "U32", st.shape, st.tobytes()),
                            "s_row": (f"{tname}.s_row", "F32", sr.shape, sr.tobytes()),
                        },
                    })

    f2r.write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=0)
    return recs


class TestClusterV7ExpertsV2(unittest.TestCase):
    def test_01_bilingual_coactivation_2m_and_4m_ufs_superclustering_mixed_sizes(self) -> None:
        n_experts = 96
        # Realistic FITQ 2.0 mixed-code expert sizes: fq1p5 (592 KiB), fq3 (1,168 KiB), fq4 (1,552 KiB)
        sizes = np.array(
            [592 * 1024 if (i % 3 != 0) else (1168 * 1024 if (i % 6 == 0) else 1552 * 1024) for i in range(n_experts)],
            dtype=np.int64,
        )

        def _make_trace(cids: list[int], n_tok: int, seed: int) -> np.ndarray:
            r = np.random.default_rng(seed)
            out = np.zeros((n_tok, 4), dtype=np.int32)
            t = 0
            while t < n_tok:
                c = cids[int(r.integers(0, len(cids)))]
                members = [(c + 24 * k) % n_experts for k in range(4)]
                run = min(n_tok - t, int(r.integers(4, 12)))
                for _ in range(run):
                    out[t] = members
                    t += 1
            return out

        tr = {
            "arabic": _make_trace(list(range(0, 8)), 320, seed=10),
            "english": _make_trace(list(range(8, 16)), 320, seed=20),
            "code": _make_trace(list(range(16, 24)), 320, seed=30),
        }
        ev = {
            "arabic": _make_trace(list(range(0, 8)), 320, seed=110),
            "english": _make_trace(list(range(8, 16)), 320, seed=120),
            "code": _make_trace(list(range(16, 24)), 320, seed=130),
        }

        aff, freq, info = cve.compute_bilingual_coactivation_affinity(
            tr, domain_weights={"arabic": 0.45, "english": 0.30, "code": 0.25}, win_size=8, n_experts=n_experts
        )
        self.assertEqual(set(info["domains"]), {"arabic", "english", "code"})
        self.assertAlmostEqual(sum(info["resolved_weights"].values()), 1.0, places=3)

        id_perm = np.arange(n_experts, dtype=np.uint32)
        for ext_b in (cve.PAGE_2M, cve.PAGE_4M):
            n2o, o2n = cve.cluster_layer_experts(
                aff, freq, sizes, tiers=(24, 24, 48), extent_bytes=ext_b, algorithm="spectral_clique", refine_2opt_passes=2
            )
            self.assertTrue(np.array_equal(o2n[n2o], id_perm))
            for dom, ev_seq in ev.items():
                b_m = cve.evaluate_ufs_extent_metrics(ev_seq, sizes, id_perm, extent_bytes=ext_b)
                c_m = cve.evaluate_ufs_extent_metrics(ev_seq, sizes, n2o, extent_bytes=ext_b)
                # Must strictly reduce both 2 MiB/4 MiB page touches AND contiguous preadv run count across ALL 3 domains!
                self.assertLess(c_m["B8_mean_2m_pages"], b_m["B8_mean_2m_pages"], f"{dom} ext={ext_b}")
                self.assertLess(c_m["B8_mean_4m_extents"], b_m["B8_mean_4m_extents"], f"{dom} ext={ext_b}")
                self.assertLess(c_m["B8_mean_preadv_runs"], b_m["B8_mean_preadv_runs"], f"{dom} ext={ext_b}")
                self.assertGreater(c_m["B8_mean_burst_kib"], b_m["B8_mean_burst_kib"], f"{dom} ext={ext_b}")
                self.assertLess(c_m["B8_modeled_ufs31_ms"], b_m["B8_modeled_ufs31_ms"], f"{dom} ext={ext_b}")

    def test_02_fitq2_mixed_code_q4rm_bitexact_clustering_and_tamper_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_cl2_ftq2_") as td:
            tdp = Path(td)
            ckpt = tdp / "ckpt"
            in_q4 = tdp / "in_fitq2.q4rm"
            out_q4 = tdp / "out_fitq2_clustered.q4rm"
            _make_mixed_fitq2_ckpt(
                ckpt,
                n_layers=2,
                n_experts=6,
                hidden=64,
                inter=32,
                codes=["fq1p5", "fq3", "fq4", "fq1p5", "fq3", "fq4"],
            )
            p2q.pack_fitq2_to_q4rm(ckpt, in_q4, max_expert_codes=3, allow_experts_only=True, verify_bitexact=True)

            perm = np.array([[5, 2, 0, 4, 1, 3], [3, 0, 5, 1, 4, 2]], dtype=np.uint32)
            rep = cve.repack_q4rm_clustered_experts(
                in_q4,
                out_q4,
                perm,
                layer_align_bytes=cve.PAGE_2M,
                extent_bytes=cve.PAGE_2M,
                ban_codes=("fq2p5",),
                verify_bitexact=True,
            )
            self.assertTrue(rep["expert_data_2m_aligned"])
            self.assertEqual(rep["fitq2_expert_count"], 12)
            self.assertEqual(rep["fitq2_code_histogram"], {"fq1p5": 12, "fq3": 12, "fq4": 12})
            self.assertTrue(rep["verify"]["verified"])
            self.assertTrue(rep["verify"]["verify_bitexact"])
            self.assertEqual(rep["verify"]["experts_full_bitexact_verified"], 12)
            self.assertEqual(rep["verify"]["ftq2_matrices_verified"], 36)
            self.assertEqual(rep["verify"]["per_layer_fitq2_codes"]["0"], ["fq1p5", "fq3", "fq4"])
            self.assertEqual(rep["verify"]["per_layer_fitq2_codes"]["1"], ["fq1p5", "fq3", "fq4"])

            # Prove exact 0-ULP mathematical MoE output equivalence on decoded FITQ 2.0 mixed-code layers!
            for lid in (0, 1):
                eq = cve.verify_q4rm_fitq2_layer_0ulp_equivalence(in_q4, out_q4, layer_id=lid, top_k=3)
                self.assertTrue(eq["bit_exact_0ulp"], f"Layer {lid} FITQ2 MoE not 0-ULP exact: {eq}")
                self.assertEqual(eq["max_abs_diff"], 0.0)
                self.assertEqual(eq["codes_out"], ["fq1p5", "fq3", "fq4"])

            # Fail-closed check: pack_v7_fitq2_q4rm verifier MUST also pass on clustered output!
            vr = p2q.verify_fitq2_q4rm(out_q4, max_expert_codes=3, ban_codes=("fq2p5",))
            self.assertTrue(vr["passed"], vr["issues"])

            # Negative test 1: 1-bit tamper in an expert FTQ2 payload MUST fail verify_bitexact!
            bad_q4 = tdp / "tampered.q4rm"
            raw = bytearray(out_q4.read_bytes())
            segs = struct.unpack_from("<16Q", raw, 192)
            ed0 = struct.unpack_from(cve._EDESC_FMT, raw, segs[2])
            raw[ed0[0] + ed0[3] + 132] ^= 0x01  # flip 1 bit inside gate FTQ2 tiles!
            bad_q4.write_bytes(bytes(raw))
            with self.assertRaises(AssertionError):
                cve.verify_clustered_q4rm(in_q4, bad_q4, perm, verify_bitexact=True)

            # Negative test 2: banning an existing code (`fq3`) MUST fail closed!
            with self.assertRaises(ValueError):
                cve.repack_q4rm_clustered_experts(
                    in_q4, tdp / "ban_fail.q4rm", perm, ban_codes=("fq3",), verify_bitexact=True
                )

    def test_03_max_q4rm_bytes_auto_fit_layer_align_and_cli_selftest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_cl2_cap_") as td:
            tdp = Path(td)
            ckpt = tdp / "ckpt"
            in_q4 = tdp / "in_cap.q4rm"
            out_fit = tdp / "out_autofit.q4rm"
            _make_mixed_fitq2_ckpt(ckpt, n_layers=2, n_experts=4, hidden=64, inter=32, codes=["fq1p5", "fq3", "fq4", "fq1p5"])
            p2q.pack_fitq2_to_q4rm(ckpt, in_q4, max_expert_codes=3, allow_experts_only=True)
            perm = np.array([[3, 2, 1, 0], [1, 0, 3, 2]], dtype=np.uint32)

            # First repack with 2 MiB inter-layer alignment to know exact size with 2 MiB inter-layer pad
            out_2m = tdp / "out_2m.q4rm"
            r_2m = cve.repack_q4rm_clustered_experts(in_q4, out_2m, perm, layer_align_bytes=cve.PAGE_2M, verify_bitexact=True)
            # Set cap strictly below 2 MiB inter-layer padded size, so auto-fit steps down to 4 KiB inter-layer align!
            tight_cap = r_2m["total_file_bytes"] - 65536
            r_fit = cve.repack_q4rm_clustered_experts(
                in_q4, out_fit, perm, layer_align_bytes=cve.PAGE_2M, max_q4rm_bytes=tight_cap, verify_bitexact=True
            )
            self.assertTrue(r_fit["layer_align_auto_fitted"])
            self.assertEqual(r_fit["layer_align_bytes"], cve.Q4_ALIGN_PAGE)
            self.assertTrue(r_fit["expert_data_2m_aligned"])
            self.assertLessEqual(r_fit["total_file_bytes"], tight_cap)
            self.assertTrue(r_fit["verify"]["verified"])

            # Impossibly small cap MUST fail closed!
            with self.assertRaises(ValueError):
                cve.repack_q4rm_clustered_experts(in_q4, tdp / "impossible.q4rm", perm, max_q4rm_bytes=4096)

            # CLI bilingual .npz + --verify-bitexact + --self-test
            bi_npz = tdp / "bi_traces.npz"
            rng = np.random.default_rng(7)
            np.savez(
                bi_npz,
                arabic_top8=rng.integers(0, 4, size=(2, 40, 2), dtype=np.int32),
                english_top8=rng.integers(0, 4, size=(2, 40, 2), dtype=np.int32),
                code_top8=rng.integers(0, 4, size=(2, 40, 2), dtype=np.int32),
            )
            out_cli_q4 = tdp / "out_cli.q4rm"
            out_cli_rep = tdp / "out_cli_rep.json"
            rc = cve.main([
                "--traces-npz", str(bi_npz),
                "--in-q4rm", str(in_q4),
                "--out-q4rm", str(out_cli_q4),
                "--out-report", str(out_cli_rep),
                "--extent-bytes", str(cve.PAGE_4M),
                "--domain-weights", "arabic=0.45,english=0.30,code=0.25",
                "--ban-codes", "fq2p5",
                "--verify-bitexact",
            ])
            self.assertEqual(rc, 0)
            rep_cli = json.loads(out_cli_rep.read_text(encoding="utf-8"))
            self.assertEqual(rep_cli["schema"], "harmony_v7_expert_clustering_report_v2")
            self.assertTrue(rep_cli["repack"]["verify"]["verify_bitexact"])

            r_st = subprocess.run(
                [sys.executable, "-B", str(THIS_DIR / "cluster_v7_experts.py"), "--self-test"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_st.returncode, 0, r_st.stderr)
            self.assertTrue(json.loads(r_st.stdout)["passed"])

    def test_04_plain8_mixed_fitq2_0ulp_and_sensitivity_alias(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_cl2_p8_") as td:
            tdp = Path(td)
            ckpt = tdp / "ckpt_p8"
            in_q4 = tdp / "in_p8.q4rm"
            out_q4 = tdp / "out_p8.q4rm"
            _make_mixed_fitq2_ckpt(
                ckpt, n_layers=1, n_experts=4, hidden=64, inter=32, codes=["fq1p5", "fq3", "plain8", "fq1p5"], seed=55
            )
            p2q.pack_fitq2_to_q4rm(ckpt, in_q4, max_expert_codes=3, allow_experts_only=True, verify_bitexact=True)

            # Verify --sensitivity alias (used by run_v7_a100_master.sh!) works cleanly with bilingual domain weights
            sens_p = tdp / "sens.json"
            sens_obj = {
                "route_counts": {
                    "arabic": {"0": [100, 10, 90, 5]},
                    "english": {"0": [15, 110, 10, 95]},
                    "code": {"0": [10, 80, 100, 20]},
                }
            }
            sens_p.write_text(json.dumps(sens_obj), encoding="utf-8")
            rc = cve.main([
                "--sensitivity", str(sens_p),
                "--in-q4rm", str(in_q4),
                "--out-q4rm", str(out_q4),
                "--domain-weights", "arabic=0.45,english=0.30,code=0.25",
                "--verify-bitexact",
            ])
            self.assertEqual(rc, 0)
            eq = cve.verify_q4rm_fitq2_layer_0ulp_equivalence(in_q4, out_q4, layer_id=0, top_k=2)
            self.assertTrue(eq["bit_exact_0ulp"], f"Mixed fq1p5/fq3/plain8 not 0-ULP exact: {eq}")
            self.assertEqual(eq["max_abs_diff"], 0.0)
            self.assertEqual(eq["codes_out"], ["fq1p5", "fq3", "plain8"])


class TestRecalibrateRouterNormsV7V2(unittest.TestCase):
    def test_01_expanded_whitelist_groups_and_domain_classifier(self) -> None:
        valid_by_group = {
            "router": (
                "model.language_model.layers.0.mlp.gate.weight",
                "model.language_model.layers.39.mlp.shared_expert_gate.weight",
            ),
            "norms": (
                "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
                "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
                "model.language_model.layers.1.ple.norm_key.weight",
                "model.language_model.layers.1.ple.norm_query.weight",
                "model.language_model.layers.1.ple.norm_conv.weight",
                "model.language_model.layers.0.linear_attn.norm.weight",
            ),
            "hyper_connection": (
                "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
                "model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
                "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight",
                "model.language_model.hyper_connection_mixer.hc_norm.weight",
            ),
            "s_row": (
                "model.language_model.layers.0.mlp.experts.0.down_proj.weight.s_row",
                "model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down.s_row",
            ),
        }
        for grp, names in valid_by_group.items():
            for n in names:
                self.assertEqual(rrn.classify_recalibratable_param(n), grp, f"Wrong group for {n}")
                self.assertTrue(rrn.is_recalibratable_param_name(n))
                self.assertTrue(rrn.is_recalibratable_param_name(n, param_groups=[grp]))
                other = [g for g in rrn.DEFAULT_PARAM_GROUPS if g != grp]
                self.assertFalse(rrn.is_recalibratable_param_name(n, param_groups=other))

        # Frozen quantized weights & streams MUST ALWAYS be rejected!
        for frozen in (
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight.streams",
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight.u8",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        ):
            self.assertFalse(rrn.is_recalibratable_param_name(frozen), f"Accepted frozen weight {frozen}")

        self.assertEqual(rrn.classify_token_domain("مرحبا"), "arabic")
        self.assertEqual(rrn.classify_token_domain("<tool_call>"), "code")
        self.assertEqual(rrn.classify_token_domain("uint32_t"), "code")
        self.assertEqual(rrn.classify_token_domain("hello"), "english")

    def test_02_fitq2_bilingual_recal_improves_all_3_domains_and_guards_rollback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_recal_v2_") as td:
            tdp = Path(td)
            out_d = tdp / "deltas_v2.safetensors"
            out_r = tdp / "report_v2.json"

            # 1) Balanced bilingual FITQ 2.0 (fq1p5/fq3/fq4) + HyperConnection + Router + Norm + s_row recalibration
            rep = rrn.recalibrate_fitq2_bilingual_numpy(
                steps=90,
                max_flip_regress=0,
                max_domain_kl_regress=0.0,
                out_deltas_path=out_d,
                out_report_path=out_r,
                seed=20261225,
            )
            self.assertEqual(rep["extra_runtime_bytes"], 0)
            self.assertEqual(rep["extra_runtime_cycles"], 0)
            self.assertTrue(rep["frozen_weights_bit_identical"])
            self.assertFalse(rep["rolled_back_to_init"])
            self.assertGreater(rep["guard_accepted_updates"], 0)
            self.assertLess(rep["kl_after_weighted"], rep["kl_before_weighted"])

            # Verify EVERY domain (arabic, english, code) obeyed --max-flip-regress 0 & zero KL regression!
            for dom in ("arabic", "english", "code"):
                b = rep["before"]["per_domain"][dom]
                a = rep["after"]["per_domain"][dom]
                self.assertLessEqual(a["top1_flips"], b["top1_flips"], f"Domain {dom} regressed flips!")
                self.assertLessEqual(a["mean_kl"], b["mean_kl"] + 1e-12, f"Domain {dom} regressed KL!")

            # 2) Direct unit proof of BilingualKLFlipGuard rejecting 1 single Arabic flip regression!
            guard = rrn.BilingualKLFlipGuard(rep["before"], max_flip_regress=0, max_domain_kl_regress=0.0)
            fake_bad = json.loads(json.dumps(rep["after"]))
            fake_bad["per_domain"]["arabic"]["top1_flips"] = rep["before"]["per_domain"]["arabic"]["top1_flips"] + 1
            ok_bad, viols = guard.check_candidate(fake_bad)
            self.assertFalse(ok_bad)
            self.assertTrue(any("domain=arabic:flip_regress=+1>0" in v for v in viols))

            # 3) Adversarial English-only optimization: guard MUST reject steps that hurt Arabic/Code
            #    and guarantee zero regression (bit-exact rollback if no step passes all 3 domains!)
            rep_adv = rrn.recalibrate_fitq2_bilingual_numpy(
                steps=50,
                lr_max=0.18,
                max_flip_regress=0,
                max_domain_kl_regress=0.0,
                train_domain_only="english",
                seed=20261225,
            )
            self.assertGreater(rep_adv["guard_rejected_updates"], 0)
            self.assertTrue(rep_adv["frozen_weights_bit_identical"])
            for dom in ("arabic", "english", "code"):
                self.assertLessEqual(
                    rep_adv["after"]["per_domain"][dom]["top1_flips"],
                    rep_adv["before"]["per_domain"][dom]["top1_flips"],
                )
                self.assertLessEqual(
                    rep_adv["after"]["per_domain"][dom]["mean_kl"],
                    rep_adv["before"]["per_domain"][dom]["mean_kl"] + 1e-12,
                )

    def test_03_direct_0b_patching_on_q4rm_and_fitq2_safetensors_plus_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_patch_v2_") as td:
            tdp = Path(td)
            ckpt_in = tdp / "fitq2_in"
            ckpt_out = tdp / "fitq2_out"
            q4_in = tdp / "in.q4rm"
            q4_out = tdp / "out_patched.q4rm"
            deltas_p = tdp / "recal_deltas.safetensors"

            _make_mixed_fitq2_ckpt(
                ckpt_in,
                n_layers=1,
                n_experts=4,
                hidden=64,
                inter=32,
                codes=["fq1p5", "fq3", "fq4", "fq1p5"],
                with_hc_and_norms=True,
                seed=77,
            )
            p2q.pack_fitq2_to_q4rm(ckpt_in, q4_in, max_expert_codes=3, allow_experts_only=True, verify_bitexact=True)

            # Build calibrated +0 B deltas touching router, HC norm, shared gate, AND mixed-code FTQ2 FP32 s_row!
            rng = np.random.default_rng(88)
            deltas = {
                "model.language_model.layers.0.mlp.gate.weight": (rng.standard_normal((4, 64)).astype(np.float32) * 0.2),
                "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight": rng.uniform(0.9, 1.1, size=(64,)).astype(np.float32),
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": rng.normal(0.0, 0.1, size=(1, 64)).astype(np.float32),
                "model.language_model.layers.0.mlp.experts.0.down_proj.weight.s_row": np.linspace(0.05, 0.19, 64, dtype=np.float32),
                "model.language_model.layers.0.mlp.experts.1.gate_proj.weight.s_row": np.linspace(0.04, 0.16, 32, dtype=np.float32),
                "model.language_model.layers.0.mlp.experts.2.up_proj.weight.s_row": np.linspace(0.06, 0.22, 32, dtype=np.float32),
            }
            rrn._write_safetensors_f32(deltas_p, deltas, metadata={"schema": "test"})

            # A) Patch FITQ 2.0 sharded safetensors directory (+0 B, frozen streams 100% SHA-256 identical!)
            rep_st = rrn.apply_recalib_deltas_to_fitq2_safetensors(ckpt_in, ckpt_out, deltas, verify=True)
            self.assertEqual(rep_st["extra_runtime_bytes"], 0)
            self.assertTrue(rep_st["frozen_weights_bit_identical"])
            self.assertEqual(len(rep_st["patched_exact"]), 3)
            self.assertEqual(len(rep_st["patched_srow"]), 3)
            r_out = f2r.Fitq2CheckpointReader(ckpt_out, verify_all_tensors=True)
            np.testing.assert_array_equal(
                r_out.read_part_numpy("model.language_model.layers.0.mlp.experts.0.down_proj.weight", "s_row"),
                deltas["model.language_model.layers.0.mlp.experts.0.down_proj.weight.s_row"],
            )

            # B) Patch packed FITQ 2.0 `.q4rm` directly (+0 B exact container size, frozen FTQ2 tiles 100% bit-identical!)
            rep_q4 = rrn.apply_recalib_deltas_to_q4rm_0b(q4_in, q4_out, deltas, verify_bitexact=True)
            self.assertEqual(rep_q4["extra_runtime_bytes"], 0)
            self.assertEqual(rep_q4["out_bytes"], rep_q4["in_bytes"])
            self.assertTrue(rep_q4["frozen_tiles_bit_identical"])
            self.assertEqual(len(rep_q4["ftq2_srow_patched"]), 3)
            self.assertIn("model.language_model.layers.0.mlp.gate.weight", rep_q4["dense_fp_patched"])

            # Verify patched `.q4rm` passes pack_v7_fitq2_q4rm structural & CRC32 verifier!
            vr = p2q.verify_fitq2_q4rm(q4_out, max_expert_codes=3, ban_codes=("fq2p5",))
            self.assertTrue(vr["passed"], vr["issues"])

            # Verify patched `s_row` inside `.q4rm` matches delta verbatim!
            with q4_out.open("rb") as f:
                raw_o = f.read()
                segs = struct.unpack_from("<16Q", raw_o, 192)
                ed0 = struct.unpack_from(rrn._EDESC_FMT, raw_o, segs[2])
                mh_dn = struct.unpack_from(rrn._FTQ2_HDR_FMT, raw_o, ed0[0] + ed0[7])
                got_sr0 = np.frombuffer(raw_o, dtype="<f4", count=64, offset=ed0[0] + ed0[7] + mh_dn[13])
                np.testing.assert_array_equal(
                    got_sr0, deltas["model.language_model.layers.0.mlp.experts.0.down_proj.weight.s_row"]
                )

            # C) Negative fail-closed tests: quantized weight, zero/NaN s_row, and shape mismatch MUST be rejected!
            with self.assertRaises(ValueError):
                rrn.apply_recalib_deltas_to_q4rm_0b(
                    q4_in, tdp / "bad_q.q4rm",
                    {"model.language_model.layers.0.mlp.experts.0.down_proj.weight": np.ones((64, 32), dtype=np.float32)},
                )
            with self.assertRaises(ValueError):
                rrn.apply_recalib_deltas_to_q4rm_0b(
                    q4_in, tdp / "bad_sr.q4rm",
                    {"model.language_model.layers.0.mlp.experts.0.down_proj.weight.s_row": np.zeros(64, dtype=np.float32)},
                )
            with self.assertRaises(ValueError):
                rrn.apply_recalib_deltas_to_q4rm_0b(
                    q4_in, tdp / "bad_shape.q4rm",
                    {"model.language_model.layers.0.mlp.gate.weight": np.ones((2, 64), dtype=np.float32)},
                )

            # D) CLI --apply-deltas and --self-test-fitq2
            q4_cli = tdp / "out_cli_patched.q4rm"
            rc_p = rrn.main([
                "--apply-deltas", str(deltas_p),
                "--patch-q4rm-in", str(q4_in),
                "--patch-q4rm-out", str(q4_cli),
            ])
            self.assertEqual(rc_p, 0)
            self.assertEqual(q4_cli.stat().st_size, q4_in.stat().st_size)

            r_cli = subprocess.run(
                [sys.executable, "-B", str(THIS_DIR / "recalibrate_router_norms_v7.py"), "--self-test-fitq2"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
            st_out = json.loads(r_cli.stdout)
            self.assertTrue(st_out["bilingual_pass"])
            self.assertTrue(st_out["rollback_guard_tested"])

    def test_04_strict_bitexact_rollback_to_init_and_p12b_router_patch(self) -> None:
        import pack_p12_q4rm as p12

        # 1) Force guaranteed full bit-exact rollback to step-0 when an aggressive monolingual step hurts Arabic/Code
        with tempfile.TemporaryDirectory(prefix="v7_rb_init_") as td:
            tdp = Path(td)
            d_init = tdp / "step0.safetensors"
            d_rb = tdp / "rolled_back.safetensors"
            rep0 = rrn.recalibrate_fitq2_bilingual_numpy(steps=0, out_deltas_path=d_init, seed=20261225)
            rep_rb = rrn.recalibrate_fitq2_bilingual_numpy(
                steps=25,
                lr_max=0.60,
                lr_min=0.40,
                max_flip_regress=0,
                max_domain_kl_regress=0.0,
                train_domain_only="english",
                out_deltas_path=d_rb,
                seed=20261225,
            )
            self.assertTrue(rep_rb["rolled_back_to_init"], f"Expected bit-exact rollback to init, got {rep_rb}")
            self.assertEqual(rep_rb["guard_accepted_updates"], 0)
            self.assertGreater(rep_rb["guard_rejected_updates"], 0)
            self.assertEqual(rep_rb["kl_after_weighted"], rep_rb["kl_before_weighted"])
            # Saved deltas MUST be SHA-256 bit-identical to step-0 initial weights!
            self.assertEqual(rep_rb["deltas_sha256"], rep0["deltas_sha256"])

            # 2) Verify P12B compressed router in-place +0 B patch & 0-ULP decode parity (k_cols=256 for EX_SPLIT256)
            rng = np.random.default_rng(314)
            w0_f32 = rng.standard_normal((8, 256)).astype(np.float32) * 0.2
            w0_u16 = (w0_f32.view(np.uint32) >> 16).astype(np.uint16)
            w0_u16 = np.where(w0_u16 == 0x8000, np.uint16(0), w0_u16)
            p12_orig, _ = p12.encode_p12_bf16(w0_u16, split256=True)

            w1_f32 = rng.standard_normal((8, 256)).astype(np.float32) * 0.2
            p12_new, _ = rrn._encode_fp_blob(w1_f32, rrn.Q4_QT_HVX_P12_BF16, rrn.Q4_LAYOUT_HVX_P12, p12_orig)
            self.assertEqual(len(p12_new), len(p12_orig))
            dec_u16, _ = p12.decode_p12_bf16(p12_new, use_vlut32_sim=False)
            exp_u32 = w1_f32.view("<u4")
            exp_u16 = ((exp_u32 + np.uint32(0x7FFF) + ((exp_u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
            exp_u16 = np.where(exp_u16 == 0x8000, np.uint16(0), exp_u16)
            np.testing.assert_array_equal(dec_u16, exp_u16)


if __name__ == "__main__":
    unittest.main()
