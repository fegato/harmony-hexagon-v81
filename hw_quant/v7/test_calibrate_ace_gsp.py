#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/test_calibrate_ace_gsp.py
=====================================

Unit tests for `hw_quant/v7/calibrate_ace_gsp.py` (Harmony V7 8 GB Cold-Miss-Only
ACE + Watch-Your-Norms Eq. 4 `token_alpha` 20 KiB GSP calibrator & `Q4AC` v1
binary emitter/verifier):
  1. Exact 20 KiB (`20,480 B`) GSP payload + 256 B header (`20,736 B` total)
     layout, IEEE 802.3 CRC32, and FP16/UQ16 round-trip bit parity.
  2. Fail-closed verification on corrupted magic, version, shape, header CRC32,
     payload CRC32, truncation, trailing bytes, NaN/Inf/negative FP16 GSP,
     and invalid header thresholds/reserved bytes.
  3. Strict Cold-Miss-Only invariants on Zipf-Mandelbrot routing traces:
       - 0% skip on 100% RAM-cached (16 GB invariance)
       - 0% skip on ranks 0..3 (top-4 protection)
       - Arabic / high-entropy guard disables skipping cleanly
       - Calibrated per-layer thresholds hit ~35% cold-miss UFS byte savings
         while keeping Watch-Your-Norms Eq. 4 `token_alpha >= 0.85`.
  4. End-to-end CLI `--mode synthetic_unit`, `--mode trace_json`, and
     `--mode verify` round-trip.
"""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import calibrate_ace_gsp as ace  # noqa: E402


class TestCalibrateAceGsp(unittest.TestCase):
    def test_01_binary_geometry_and_roundtrip_fp16_uq16(self) -> None:
        self.assertEqual(ace.Q4_ACE_HEADER_BYTES, 256)
        self.assertEqual(ace.Q4_ACE_GSP_PAYLOAD_BYTES, 20480)
        self.assertEqual(ace.Q4_ACE_FILE_BYTES, 20736)

        gsp = [
            [0.5 + 0.004 * ((l * 17 + e) % 256) for e in range(ace.Q4_ACE_NUM_EXPERTS)]
            for l in range(ace.Q4_ACE_NUM_LAYERS)
        ]
        gsp_norm = ace.normalize_gsp_table(gsp)
        lt = [0.05 + 0.001 * l for l in range(ace.Q4_ACE_NUM_LAYERS)]

        for enc in (ace.Q4_ACE_ENC_FP16, ace.Q4_ACE_ENC_UQ16):
            tbl = ace.Q4ACTable(
                gsp=gsp_norm,
                layer_thresh=lt,
                default_score_thresh=0.068,
                entropy_guard_thresh=1.96,
                min_kept_mass_ratio=0.86,
                target_cold_skip_frac=0.35,
                top4_mass_guard_min=0.65,
                gsp_encoding=enc,
                gsp_q16_scale=2.5 if enc == ace.Q4_ACE_ENC_UQ16 else 1.0,
            )
            blob = ace.encode_q4ac_bytes(tbl)
            self.assertEqual(len(blob), ace.Q4_ACE_FILE_BYTES)
            self.assertEqual(blob[:4], b"Q4AC")

            parsed = ace.decode_and_verify_q4ac_bytes(blob)
            self.assertEqual(parsed.gsp_encoding, enc)
            self.assertAlmostEqual(parsed.default_score_thresh, 0.068, places=6)
            self.assertAlmostEqual(parsed.entropy_guard_thresh, 1.96, places=6)
            self.assertAlmostEqual(parsed.min_kept_mass_ratio, 0.86, places=6)
            for l_idx in range(ace.Q4_ACE_NUM_LAYERS):
                self.assertAlmostEqual(parsed.layer_thresh[l_idx], lt[l_idx], places=6)
            if enc == ace.Q4_ACE_ENC_FP16:
                self.assertEqual(parsed.gsp, gsp_norm)
            else:
                for l_idx in (0, 19, 39):
                    for e_idx in (0, 127, 255):
                        self.assertAlmostEqual(parsed.gsp[l_idx][e_idx], gsp_norm[l_idx][e_idx], delta=1e-4)

    def test_02_fail_closed_corruption_checks(self) -> None:
        gsp = [[1.0] * ace.Q4_ACE_NUM_EXPERTS for _ in range(ace.Q4_ACE_NUM_LAYERS)]
        tbl = ace.Q4ACTable(gsp=gsp, layer_thresh=[0.06] * ace.Q4_ACE_NUM_LAYERS)
        valid = ace.encode_q4ac_bytes(tbl)

        # Truncation & trailing garbage
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(valid[:-1])
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(valid + b"\x00")

        # Corrupted magic
        bad_magic = bytearray(valid)
        bad_magic[0] ^= 0xFF
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(bytes(bad_magic))

        # Corrupted payload byte (CRC mismatch)
        bad_pay = bytearray(valid)
        bad_pay[ace.Q4_ACE_HEADER_BYTES + 42] ^= 0x01
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(bytes(bad_pay))

        # Corrupted header byte (CRC mismatch)
        bad_hdr = bytearray(valid)
        bad_hdr[36] ^= 0x01
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(bytes(bad_hdr))

        # Re-CRC'd NaN / +Inf / negative FP16 entry MUST STILL fail closed!
        for bad_u16 in (0x7E00, 0x7C00, 0xBC00, 0x8000):
            mut = bytearray(valid)
            struct.pack_into("<H", mut, ace.Q4_ACE_HEADER_BYTES + 100, bad_u16)
            p_crc = ace.crc32_ieee(bytes(mut[ace.Q4_ACE_HEADER_BYTES:]))
            struct.pack_into("<I", mut, 28, p_crc)
            h_crc = ace.header_crc32(bytes(mut[: ace.Q4_ACE_HEADER_BYTES]))
            struct.pack_into("<I", mut, 24, h_crc)
            with self.assertRaises(ValueError):
                ace.decode_and_verify_q4ac_bytes(bytes(mut))

        # Re-CRC'd protected_top_r < 4 MUST fail closed!
        mut_prot = bytearray(valid)
        mut_prot[22] = 3
        struct.pack_into("<I", mut_prot, 24, ace.header_crc32(bytes(mut_prot[: ace.Q4_ACE_HEADER_BYTES])))
        with self.assertRaises(ValueError):
            ace.decode_and_verify_q4ac_bytes(bytes(mut_prot))

    def test_03_zipf_calibration_and_strict_invariants(self) -> None:
        events, wn = ace.generate_synthetic_zipf_trace(n_tokens=96, hot_experts_per_layer=44, seed=4242)
        gsp = ace.compute_gsp_from_traces(events, weight_norms=wn)
        table, sim = ace.calibrate_layer_thresholds(
            events,
            gsp,
            target_cold_skip_frac=0.35,
            entropy_guard_thresh=1.98,
            min_kept_mass_ratio=0.85,
            arabic_hard_disable=True,
        )

        # Hard invariants
        self.assertEqual(sim.ram_hits_skipped, 0)
        self.assertEqual(sim.top4_skipped, 0)
        self.assertGreater(sim.ram_hits, 0)
        self.assertGreater(sim.cold_skipped, 0)
        self.assertGreaterEqual(sim.min_token_alpha, 0.85 - 1e-6)
        # Arabic hard-disabled -> 100% Arabic alpha == 1.0 and 0 Arabic skips!
        self.assertGreater(sim.arabic_evals, 0)
        self.assertEqual(sim.arabic_cold_skipped, 0)
        self.assertAlmostEqual(sim.arabic_mean_token_alpha, 1.0, places=6)
        # Meaningful UFS reduction (~25%..38% depending on Arabic share & mass guard)
        self.assertGreaterEqual(sim.ufs_bytes_saved_fraction, 0.25)
        self.assertLessEqual(sim.ufs_bytes_saved_fraction, 0.40)

        # 16 GB RAM-resident invariance check: mark all experts cached -> 0 skips!
        all_cached = [
            ace.TraceEvent(
                layer_id=ev.layer_id,
                expert_ids=ev.expert_ids,
                router_probs=ev.router_probs,
                is_cached=tuple(True for _ in ev.expert_ids),
                is_arabic=ev.is_arabic,
            )
            for ev in events[:400]
        ]
        sim_16g = ace.simulate_trace(all_cached, table)
        self.assertEqual(sim_16g.cold_skipped, 0)
        self.assertEqual(sim_16g.ufs_bytes_saved, 0)
        self.assertAlmostEqual(sim_16g.mean_token_alpha, 1.0, places=6)

    def test_04_trace_only_gsp_and_cli_roundtrip(self) -> None:
        events, _ = ace.generate_synthetic_zipf_trace(n_tokens=24, seed=777)
        # Verify empirical GSP estimation without weight_norms
        gsp_emp = ace.compute_gsp_from_traces(events, weight_norms=None)
        self.assertEqual(len(gsp_emp), ace.Q4_ACE_NUM_LAYERS)
        for row in gsp_emp:
            self.assertEqual(len(row), ace.Q4_ACE_NUM_EXPERTS)
            self.assertTrue(all(math.isfinite(v) and v > 0.0 for v in row))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            q4ac_path = td_p / "v7_ace_gsp.q4ac"
            receipt_path = td_p / "receipt.json"
            trace_json_path = td_p / "trace.json"

            # Synthetic CLI mode
            rc = ace.main(
                [
                    "--mode",
                    "synthetic_unit",
                    "--synthetic-tokens",
                    "32",
                    "--out-q4ac",
                    str(q4ac_path),
                    "--out-receipt",
                    str(receipt_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(q4ac_path.is_file())
            self.assertEqual(q4ac_path.stat().st_size, ace.Q4_ACE_FILE_BYTES)
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["container"]["gsp_payload_bytes"], 20480)
            self.assertTrue(receipt["invariants"]["ram_hit_invariance_ok"])
            self.assertTrue(receipt["invariants"]["top4_protection_ok"])

            # Verify CLI mode
            rc_v = ace.main(["--mode", "verify", "--verify-q4ac", str(q4ac_path)])
            self.assertEqual(rc_v, 0)

            # Trace JSON CLI mode
            trace_payload = {
                "events": [
                    {
                        "layer_id": ev.layer_id,
                        "expert_ids": list(ev.expert_ids),
                        "router_probs": list(ev.router_probs),
                        "is_cached": list(ev.is_cached),
                        "is_arabic": ev.is_arabic,
                    }
                    for ev in events[:160]
                ]
            }
            trace_json_path.write_text(json.dumps(trace_payload), encoding="utf-8")
            q4ac_json = td_p / "from_trace.q4ac"
            rc_j = ace.main(
                [
                    "--mode",
                    "trace_json",
                    "--trace-json",
                    str(trace_json_path),
                    "--out-q4ac",
                    str(q4ac_json),
                ]
            )
            self.assertEqual(rc_j, 0)
            self.assertEqual(q4ac_json.stat().st_size, ace.Q4_ACE_FILE_BYTES)
            parsed = ace.read_and_verify_q4ac(q4ac_json)
            self.assertEqual(parsed.protected_top_r, 4)

            # Fail-closed validation on malformed trace JSON (bad layer_id / expert_id)
            bad_trace = td_p / "bad_trace.json"
            bad_trace.write_text(
                json.dumps(
                    {
                        "events": [
                            {
                                "layer_id": 40,
                                "expert_ids": [0, 1, 2, 3, 4, 5, 6, 7],
                                "router_probs": [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                                "is_cached": [True] * 8,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ace.load_events_from_json(bad_trace)


if __name__ == "__main__":
    unittest.main()
