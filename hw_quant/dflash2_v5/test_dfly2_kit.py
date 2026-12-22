#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/dflash2_v5/test_dfly2_kit.py
=====================================

End-to-end unit tests for **EG-B5**:
  - `hw_quant/dflash2_v5/pack_dfly2_q4d.py` (`Q4DY` offline packer & verifier)
  - `hw_quant/dflash2_v5/dfly2_shortlist_gate.py` (Stage-B `C2A W2` top-`M` shortlist
    + Stage-C sequential rerank Rule-1 ceiling gate & `SM8850` `68 GB/s` roofline)

Covers:
  1. Verbatim production parameter counts (`381,719,553` Aktor 5L `73` tensors;
     `447,341,584` Shisuiki v2 HC3 4L `99` tensors) matching `DFLY2_AUDIT_NOTE.md`.
  2. Full synthetic packing + disk readback verification for `AKTOR_DFLY2_QSA_5L`
     (`variant_id=1`, non-FTZ zero-subnormal audit, pre-folded `+1.0` norms, `4 KiB` slabs).
  3. Full synthetic packing + disk readback verification for `SHISUIKI_DFLY2_R2_HC3_4L`
     (`variant_id=2`, `99` tensors, `K_pad=256` zero-padding on 9 `hc_up` mats, `HC3` flags).
  4. Fail-closed integrity checks: header tamper, payload tamper, NaN/Inf reject, missing keys.
  5. Exact `SM8850` `68 GB/s` roofline & Rule-2 DDR accounting (`7x` vs `1x + top-M` shortlist).
  6. Authentic `C2A W2` shortlist recall@M monotonicity, `AL` retention, and deterministic receipt SHA.
  7. Hard Rule-1 GO (`>= +15%` at `32K-128K`) vs NO-GO boundary verdicts.
  8. CLI end-to-end execution (`pack_dfly2_q4d.main` & `dfly2_shortlist_gate.main`, LF endings).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dfly2_shortlist_gate as dsg  # noqa: E402
import pack_dfly2_q4d as pdy  # noqa: E402


class TestEgB5Dfly2Kit(unittest.TestCase):
    def test_01_production_param_counts_match_audit_note_verbatim(self) -> None:
        aktor_specs = pdy.build_aktor_5l_specs(scale_div=1)
        shisuiki_specs = pdy.build_shisuiki_hc3_4l_specs(scale_div=1)
        self.assertEqual(len(aktor_specs), 73)
        self.assertEqual(len(shisuiki_specs), 99)

        aktor_params = sum(int(np.prod(sp.expected_shape)) for sp in aktor_specs)
        shisuiki_params = sum(int(np.prod(sp.expected_shape)) for sp in shisuiki_specs)
        self.assertEqual(aktor_params, 381_719_553)
        self.assertEqual(shisuiki_params, 447_341_584)

        # Verify all names unique within each variant
        self.assertEqual(len({sp.name for sp in aktor_specs}), 73)
        self.assertEqual(len({sp.name for sp in shisuiki_specs}), 99)

        # Shisuiki has exactly 9 hc_up matrices with K=192 (% 64 == 0, % 256 != 0 -> zero-padded to 256)
        hc_ups = [sp for sp in shisuiki_specs if sp.name.endswith("input_mix_weight_up.weight")]
        self.assertEqual(len(hc_ups), 9)
        for sp in hc_ups:
            self.assertEqual(sp.expected_shape, (6144, 192))

    def test_02_pack_and_readback_aktor_5l_q4dy(self) -> None:
        sd = pdy.build_synthetic_dfly2_state_dict(pdy.VARIANT_AKTOR_DFLY2_QSA_5L, scale_div=8, seed=101)
        self.assertEqual(pdy.detect_dfly2_variant(sd), pdy.VARIANT_AKTOR_DFLY2_QSA_5L)
        self.assertEqual(len(sd), 73)

        # Stress non-FTZ zero-subnormal hygiene: inject 1 tiny subnormal-triggering group & 1 exact zero group
        w_test = sd["mtp_fusion.eh_proj.weight"].float().clone()
        w_test[0, :64] = 1e-8  # 1e-8 / 15 * 128 = 8.5e-8 << FP16_MIN_NORMAL (6.1e-5) -> must flush cleanly!
        w_test[1, :64] = 0.0
        sd["mtp_fusion.eh_proj.weight"] = w_test.to(torch.bfloat16)

        with tempfile.TemporaryDirectory(prefix="q4dy_aktor_") as td:
            out_f = Path(td) / "aktor_mini.q4dy"
            man = pdy.pack_dfly2_q4dy(sd, out_f, scale_div=8, verify_readback=True, device="cpu")
            self.assertEqual(man["magic"], "Q4DY")
            self.assertEqual(man["variant_id"], pdy.VARIANT_AKTOR_DFLY2_QSA_5L)
            self.assertEqual(man["tensor_count"], 73)
            self.assertEqual(man["total_bytes"] % 4096, 0)
            self.assertEqual(man["norm_fold_count"], 27)  # 2 mtp + 20 layers + 1 pre_corr + 4 corr

            # Verify 4 KiB alignment on all slabs
            for sname, sinfo in man["slabs"].items():
                self.assertEqual(sinfo["offset"] % 4096, 0, f"Slab {sname} offset not 4K-aligned")

            # Verify ScaleAuditStats strictly clean (0 NaN, 0 Inf, 0 overflow, 0 subnormal!)
            sa = man["scale_audit"]
            self.assertEqual(sa["nan"], 0)
            self.assertEqual(sa["inf"], 0)
            self.assertEqual(sa["overflow"], 0)
            self.assertEqual(sa["subnormal"], 0)
            self.assertGreaterEqual(sa["zero"], 1)

            rb = man["readback_verification"]
            self.assertEqual(rb["status"], "PASS")
            self.assertEqual(rb["tensors_verified"], 73)
            self.assertEqual(rb["w4_tensors_verified"], 43)
            self.assertEqual(rb["ctrl_tensors_verified"], 30)
            self.assertEqual(rb["max_w4_dequant_abs_err"], 0.0)
            self.assertEqual(rb["max_ctrl_abs_err"], 0.0)
            self.assertGreater(rb["min_w4_unrotated_cos"], 0.99)
            self.assertTrue(rb["norms_prefolded_plus_one"])

            # Verify header parses cleanly and captures exact Aktor geometry
            hdr = pdy.parse_q4dy_header(out_f.read_bytes()[:4096])
            self.assertEqual(hdr["qsa_kv_layer_ids"], [23, 27, 31, 35, 39])
            self.assertEqual(hdr["correction_kv_layer"], 39)
            self.assertTrue(hdr["has_confidence_head"])
            self.assertEqual(hdr["mask_token_id"], 248077)
            self.assertTrue(bool(hdr["flags"] & pdy.Q4DY_FLAG_NORMS_PREFOLDED))

    def test_03_pack_and_readback_shisuiki_v2_hc3_4l_q4dy(self) -> None:
        sd = pdy.build_synthetic_dfly2_state_dict(pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L, scale_div=8, seed=202)
        self.assertEqual(pdy.detect_dfly2_variant(sd), pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L)
        self.assertEqual(len(sd), 99)

        with tempfile.TemporaryDirectory(prefix="q4dy_shisuiki_") as td:
            out_f = Path(td) / "shisuiki_mini.q4dy"
            man = pdy.pack_dfly2_q4dy(sd, out_f, scale_div=8, verify_readback=True, device="cpu")
            self.assertEqual(man["variant_id"], pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L)
            self.assertEqual(man["tensor_count"], 99)
            self.assertEqual(man["total_bytes"] % 4096, 0)

            sa = man["scale_audit"]
            self.assertEqual(sa["nan"], 0)
            self.assertEqual(sa["inf"], 0)
            self.assertEqual(sa["overflow"], 0)
            self.assertEqual(sa["subnormal"], 0)

            # Confirm all 9 hc_up matrices were cleanly zero-padded to K_pad=256 with TFLAG_K_ZERO_PADDED_256
            hc_up_recs = [t for t in man["tensors"] if t["name"].endswith("input_mix_weight_up.weight")]
            self.assertEqual(len(hc_up_recs), 9)
            for rec in hc_up_recs:
                self.assertEqual(rec["k_pad"], 256)
                self.assertTrue(bool(rec["flags"] & pdy.TFLAG_K_ZERO_PADDED_256))

            rb = man["readback_verification"]
            self.assertEqual(rb["status"], "PASS")
            self.assertEqual(rb["tensors_verified"], 99)
            self.assertEqual(rb["w4_tensors_verified"], 57)  # 2 stage_a + 4*11 layers + 2 final_hc + 9 stage_c
            self.assertEqual(rb["ctrl_tensors_verified"], 42)
            self.assertEqual(rb["max_w4_dequant_abs_err"], 0.0)
            self.assertEqual(rb["max_ctrl_abs_err"], 0.0)
            self.assertGreater(rb["min_w4_unrotated_cos"], 0.99)

            hdr = pdy.parse_q4dy_header(out_f.read_bytes()[:4096])
            self.assertEqual(hdr["n_layers"], 4)
            self.assertEqual(hdr["hc_count"], 3)
            self.assertEqual(hdr["qsa_kv_layer_ids"], [23, 27, 31, 35])
            self.assertEqual(hdr["correction_kv_layer"], 39)
            self.assertEqual(hdr["mask_token_id"], 248319)
            self.assertFalse(hdr["has_confidence_head"])
            self.assertTrue(bool(hdr["flags"] & pdy.Q4DY_FLAG_HC3_NATIVE))
            self.assertTrue(bool(hdr["flags"] & pdy.Q4DY_FLAG_STAGE_C_HOISTED))

    def test_04_q4dy_fail_closed_tamper_and_nan_checks(self) -> None:
        sd = pdy.build_synthetic_dfly2_state_dict(pdy.VARIANT_AKTOR_DFLY2_QSA_5L, scale_div=8, seed=303)
        with tempfile.TemporaryDirectory(prefix="q4dy_tamper_") as td:
            out_f = Path(td) / "clean.q4dy"
            pdy.pack_dfly2_q4dy(sd, out_f, scale_div=8, verify_readback=True, device="cpu")
            raw = bytearray(out_f.read_bytes())

            # 1. Header bit-flip must fail CRC32
            bad_hdr = bytearray(raw)
            bad_hdr[64] ^= 0x01
            p_hdr = Path(td) / "bad_hdr.q4dy"
            p_hdr.write_bytes(bad_hdr)
            with self.assertRaises(ValueError):
                pdy.verify_q4dy_readback(p_hdr)

            # 2. Payload bit-flip must fail payload SHA-256 / CRC32
            bad_pay = bytearray(raw)
            bad_pay[4096 + 256] ^= 0x80
            p_pay = Path(td) / "bad_pay.q4dy"
            p_pay.write_bytes(bad_pay)
            with self.assertRaises(ValueError):
                pdy.verify_q4dy_readback(p_pay)

            # 3. NaN weight must fail closed during packing
            sd_nan = dict(sd)
            w_bad = sd["layers.0.self_attn.q_proj.weight"].float().clone()
            w_bad[0, 0] = float("nan")
            sd_nan["layers.0.self_attn.q_proj.weight"] = w_bad
            with self.assertRaises(ValueError):
                pdy.pack_dfly2_q4dy(sd_nan, Path(td) / "nan.q4dy", scale_div=8)

            # 4. Missing tensor key must fail closed
            sd_miss = dict(sd)
            sd_miss.pop("norm.weight")
            with self.assertRaises(KeyError):
                pdy.pack_dfly2_q4dy(sd_miss, Path(td) / "miss.q4dy", scale_div=8)

    def test_05_sm8850_roofline_and_ddr_accounting(self) -> None:
        df2 = dsg.model_dflash2_draft_ms()
        self.assertAlmostEqual(df2["draft_kv_ram_mib"], 10.08, places=2)
        self.assertAlmostEqual(df2["draft_ddr_mib"], 264.72, places=2)
        self.assertGreater(df2["draft_total_ms"], 4.0)
        self.assertLess(df2["draft_total_ms"], 5.0)

        for vid in (pdy.VARIANT_AKTOR_DFLY2_QSA_5L, pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L):
            ex7 = dsg.model_dfly2_draft_ms(vid, shortlist_m=None)
            m32 = dsg.model_dfly2_draft_ms(vid, shortlist_m=32)
            m64 = dsg.model_dfly2_draft_ms(vid, shortlist_m=64)
            m128 = dsg.model_dfly2_draft_ms(vid, shortlist_m=128)

            # Zero drafter KV RAM!
            self.assertEqual(ex7["draft_kv_ram_mib"], 0.0)
            self.assertAlmostEqual(ex7["total_lm_mib"], 7.0 * 121.72, places=2)
            # Shortlist slashes lm_head DDR from 852 MiB down to ~122-123 MiB (> 2.2x faster draft!)
            self.assertGreater(ex7["draft_total_ms"], 18.0)
            max_m64_ms = 8.0 if vid == pdy.VARIANT_AKTOR_DFLY2_QSA_5L else 9.5
            self.assertLess(m64["draft_total_ms"], max_m64_ms)
            self.assertGreater(ex7["draft_total_ms"] / m64["draft_total_ms"], 2.2)
            self.assertLess(m32["draft_ddr_mib"], m64["draft_ddr_mib"])
            self.assertLess(m64["draft_ddr_mib"], m128["draft_ddr_mib"])

        # Target K=8 verify time strictly increases with QSA indexer scan from 2K -> 128K
        v_times = [dsg.model_v6b_verify_k8_ms(c)["verify_k8_ms"] for c in (2048, 32768, 65536, 131072)]
        self.assertEqual(v_times, sorted(v_times))
        self.assertGreater(v_times[-1], v_times[0] + 1.5)

        # Published audit sanity check (informational): short 2K favors DFlash2, 128K favors shortlist DFly2!
        short_2k = dsg.compute_toks_and_delta(
            ctx_len=2048,
            al_dfly2=3.9000,
            al_dflash2=4.7643,
            variant_id=pdy.VARIANT_AKTOR_DFLY2_QSA_5L,
            shortlist_m=64,
        )
        long_128k = dsg.compute_toks_and_delta(
            ctx_len=131072,
            al_dfly2=3.6211,
            al_dflash2=2.5645,
            variant_id=pdy.VARIANT_AKTOR_DFLY2_QSA_5L,
            shortlist_m=64,
        )
        self.assertLess(short_2k["net_toks_delta_pct"], 0.0)
        self.assertGreater(long_128k["net_toks_delta_pct"], 30.0)

    def test_06_shortlist_gate_recall_al_retention_and_c2a_w2(self) -> None:
        samples, lm_w, sc_fn = dsg.generate_synthetic_dfly2_trace_suite(
            vocab_size=1024,
            hidden_dim=256,
            samples_per_ctx=8,
            ctx_lens=(2048, 32768, 65536, 131072),
            seed=777,
        )
        # Verify C2A W2 quantizer has finite values and strong row cosine (> 0.90)
        w_c2a = dsg.quantize_dequant_c2a_w2_lm_head(lm_w)
        self.assertTrue(torch.isfinite(w_c2a).all())
        row_cos = torch.nn.functional.cosine_similarity(lm_w, w_c2a, dim=-1).mean().item()
        self.assertGreater(row_cos, 0.90)

        df2_al = {2048: 4.76, 32768: 3.10, 65536: 2.80, 131072: 2.56}
        r1 = dsg.evaluate_dfly2_shortlist_gate(
            samples,
            lm_w,
            variant_id=pdy.VARIANT_AKTOR_DFLY2_QSA_5L,
            dflash2_al_by_ctx=df2_al,
            lm_head_c2a_w2=w_c2a,
            stage_c_step_fn=sc_fn,
            source_tag="unit_test_det",
        )
        r2 = dsg.evaluate_dfly2_shortlist_gate(
            samples,
            lm_w,
            variant_id=pdy.VARIANT_AKTOR_DFLY2_QSA_5L,
            dflash2_al_by_ctx=df2_al,
            lm_head_c2a_w2=w_c2a,
            stage_c_step_fn=sc_fn,
            source_tag="unit_test_det",
        )
        self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])

        for c in (2048, 32768, 65536, 131072):
            ck = f"ctx_{c}"
            sl = r1["by_context"][ck]["shortlists"]
            rec32 = sl["M32"]["recall_at_m_vs_exact_pct"]
            rec64 = sl["M64"]["recall_at_m_vs_exact_pct"]
            rec128 = sl["M128"]["recall_at_m_vs_exact_pct"]
            self.assertLessEqual(rec32, rec64)
            self.assertLessEqual(rec64, rec128)
            self.assertLessEqual(rec128, 100.0)
            self.assertGreater(rec128, 70.0)
            self.assertEqual(len(sl["M64"]["per_slot_recall_vs_exact_pct"]), 7)
            self.assertGreater(sl["M128"]["al_retention_pct"], 80.0)

    def test_07_rule1_verdict_go_and_nogo_boundaries(self) -> None:
        def _mk_ctx(c: int, ex_d: float, m32_d: float, m64_d: float, m128_d: float) -> dict:
            return {
                "ctx_len": c,
                "is_long_ctx": c >= 32768,
                "exact_7x_sm8850_roofline": {"net_toks_delta_pct": ex_d},
                "shortlists": {
                    "M32": {"recall_at_m_vs_exact_pct": 94.0, "al_retention_pct": 96.0, "sm8850_roofline": {"net_toks_delta_pct": m32_d}},
                    "M64": {"recall_at_m_vs_exact_pct": 98.0, "al_retention_pct": 99.0, "sm8850_roofline": {"net_toks_delta_pct": m64_d}},
                    "M128": {"recall_at_m_vs_exact_pct": 99.5, "al_retention_pct": 99.8, "sm8850_roofline": {"net_toks_delta_pct": m128_d}},
                },
            }

        # Case A: Passes >= +15.0% across 32K-128K (even though 2K is -20%) -> GO_DFLY2_LONGCTX
        ctx_go = {
            "ctx_2048": _mk_ctx(2048, -35.0, -21.0, -20.0, -20.2),
            "ctx_32768": _mk_ctx(32768, 2.0, 12.0, 14.0, 13.8),
            "ctx_65536": _mk_ctx(65536, 5.0, 15.0, 16.5, 16.2),
            "ctx_131072": _mk_ctx(131072, 8.0, 18.0, 20.0, 19.8),
        }
        v_go = dsg.evaluate_eg_b5_verdict(ctx_go)
        self.assertEqual(v_go["verdict"], "GO_DFLY2_LONGCTX")
        self.assertEqual(v_go["best_candidate"]["mode"], "shortlist_M64")

        # Case B: Fails at +14.9% mean across 32K-128K (even if 2K were +50%!) -> NO_GO_KEEP_DFLASH2
        ctx_nogo = {
            "ctx_2048": _mk_ctx(2048, 50.0, 50.0, 50.0, 50.0),
            "ctx_32768": _mk_ctx(32768, 0.0, 11.0, 14.0, 13.9),
            "ctx_65536": _mk_ctx(65536, 1.0, 12.0, 14.9, 14.8),
            "ctx_131072": _mk_ctx(131072, 2.0, 13.0, 15.8, 15.5),  # mean M64 = 14.90% < 15.0%!
        }
        v_nogo = dsg.evaluate_eg_b5_verdict(ctx_nogo)
        self.assertEqual(v_nogo["verdict"], "NO_GO_KEEP_DFLASH2")

    def test_08_cli_end_to_end_packer_and_shortlist_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eg_b5_cli_") as td:
            td_p = Path(td)
            # 1. CLI pack both variants
            for vname in ("aktor", "shisuiki"):
                out_q = td_p / f"{vname}.q4dy"
                man_q = td_p / f"{vname}.manifest.json"
                rc = pdy.main([
                    "--synthetic-variant", vname,
                    "--scale-div", "8",
                    "--device", "cpu",
                    "--out", str(out_q),
                    "--manifest-out", str(man_q),
                ])
                self.assertEqual(rc, 0)
                self.assertTrue(out_q.is_file())
                raw_m = man_q.read_bytes()
                self.assertNotIn(b"\r\n", raw_m)
                m_obj = json.loads(raw_m.decode("utf-8"))
                self.assertEqual(m_obj["readback_verification"]["status"], "PASS")

            # 2. CLI shortlist gate --self-test
            rec_p = td_p / "self_test_receipt.json"
            rc_st = dsg.main(["--self-test", "--variant", "shisuiki", "--out", str(rec_p)])
            self.assertEqual(rc_st, 0)
            raw_r = rec_p.read_bytes()
            self.assertNotIn(b"\r\n", raw_r)
            rec = json.loads(raw_r.decode("utf-8"))
            self.assertEqual(rec["schema_version"], "harmony.eg_b5.dfly2_shortlist_receipt.v1")
            check = dict(rec)
            stored_sha = check.pop("receipt_sha256")
            check.pop("elapsed_sec", None)
            calc_sha = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            self.assertEqual(stored_sha, calc_sha)

            # 3. CLI shortlist gate --mode evaluate-traces from saved .pt bundle
            samples, lm_w, _ = dsg.generate_synthetic_dfly2_trace_suite(
                vocab_size=512, hidden_dim=256, samples_per_ctx=4, ctx_lens=(2048, 32768, 131072), seed=99
            )
            tr_p = td_p / "traces.pt"
            torch.save(
                {
                    "lm_head_w": lm_w,
                    "dflash2_al_by_ctx": {2048: 4.76, 32768: 3.10, 131072: 2.56},
                    "ctx_len": [s.ctx_len for s in samples],
                    "anchor_token": [s.anchor_token for s in samples],
                    "stage_b_hidden": np.stack([s.stage_b_hidden for s in samples], axis=0),
                    "stage_c_hidden": np.stack([s.stage_c_hidden for s in samples], axis=0),
                    "target_greedy": np.stack([s.target_greedy for s in samples], axis=0),
                },
                str(tr_p),
            )
            ev_p = td_p / "eval_receipt.json"
            rc_ev = dsg.main(["--mode", "evaluate-traces", "--traces", str(tr_p), "--variant", "aktor", "--device", "cpu", "--out", str(ev_p)])
            self.assertEqual(rc_ev, 0)
            ev_rec = json.loads(ev_p.read_text(encoding="utf-8"))
            self.assertIn("ctx_32768", ev_rec["by_context"])
            self.assertIn("ctx_131072", ev_rec["by_context"])

    def test_09_shisuiki_real_upstream_hf_key_aliases(self) -> None:
        """Verify pack_dfly2_q4dy accepts BOTH canonical spec keys AND real upstream shisuiki HF aliases bit-identically."""
        sd_canon = pdy.build_synthetic_dfly2_state_dict(pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L, scale_div=8, seed=909)
        self.assertEqual(len(sd_canon), 99)

        # Remap all 18 real upstream shisuiki/Qwen4-35B-A3B-DFly2 safetensors key aliases:
        #   - 10 Stage-C attention keys: hidden_correction.<name> -> hidden_correction.attention.<name>
        #   -  8 HC3 block_inject_weight keys: *.block_inject_weight -> *.block_inject_weight.weight
        attn_suffixes = {
            "block_gate.weight",
            "block_gate_bias",
            "block_rel_bias",
            "block_sink",
            "k_blk_norm.weight",
            "k_blk_proj.weight",
            "o_proj.weight",
            "q_in.weight",
            "q_norm.weight",
            "v_blk_proj.weight",
        }
        sd_hf: dict[str, torch.Tensor] = {}
        renamed = 0
        for k, v in sd_canon.items():
            if k.startswith("hidden_correction.") and k[len("hidden_correction.") :] in attn_suffixes:
                sd_hf["hidden_correction.attention." + k[len("hidden_correction.") :]] = v
                renamed += 1
            elif k.endswith(".block_inject_weight"):
                sd_hf[k + ".weight"] = v
                renamed += 1
            else:
                sd_hf[k] = v
        self.assertEqual(renamed, 18)
        self.assertEqual(len(sd_hf), 99)
        self.assertEqual(pdy.detect_dfly2_variant(sd_hf), pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L)

        norm_sd, alias_map = pdy.normalize_dfly2_state_dict(sd_hf, pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L)
        self.assertEqual(len(alias_map), 18)
        self.assertEqual(set(norm_sd.keys()), set(sd_canon.keys()))

        # Pack canonical & real-upstream-alias dicts -> must emit BIT-IDENTICAL Q4DY containers!
        with tempfile.TemporaryDirectory(prefix="q4dy_alias_") as td:
            p_canon = Path(td) / "canon.q4dy"
            p_hf = Path(td) / "hf_alias.q4dy"
            m_canon = pdy.pack_dfly2_q4dy(sd_canon, p_canon, scale_div=8, verify_readback=True, device="cpu")
            m_hf = pdy.pack_dfly2_q4dy(sd_hf, p_hf, scale_div=8, verify_readback=True, device="cpu")
            self.assertEqual(m_canon["normalized_alias_count"], 0)
            self.assertEqual(m_hf["normalized_alias_count"], 18)
            self.assertEqual(m_hf["readback_verification"]["status"], "PASS")
            self.assertEqual(m_hf["payload_sha256"], m_canon["payload_sha256"])
            self.assertEqual(m_hf["file_sha256"], m_canon["file_sha256"])

            # Fail-closed collision check: passing both canonical and aliased key simultaneously must raise KeyError
            sd_dup = dict(sd_hf)
            sd_dup["hidden_correction.q_in.weight"] = sd_canon["hidden_correction.q_in.weight"]
            with self.assertRaises(KeyError):
                pdy.normalize_dfly2_state_dict(sd_dup, pdy.VARIANT_SHISUIKI_DFLY2_R2_HC3_4L)

        # Ensure Aktor 5L keys (which canonically use hidden_correction.attention.*) remain untouched
        sd_ak = pdy.build_synthetic_dfly2_state_dict(pdy.VARIANT_AKTOR_DFLY2_QSA_5L, scale_div=8, seed=910)
        norm_ak, alias_ak = pdy.normalize_dfly2_state_dict(sd_ak, pdy.VARIANT_AKTOR_DFLY2_QSA_5L)
        self.assertEqual(len(alias_ak), 0)
        self.assertEqual(set(norm_ak.keys()), set(sd_ak.keys()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
