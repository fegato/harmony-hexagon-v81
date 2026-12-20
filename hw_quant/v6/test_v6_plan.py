#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for Harmony V6 joint dense + MoE width-map planner (`plan_v6_width_map.py`)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import plan_v6_width_map as p6  # noqa: E402
import plan_v5a_width_map as p5  # noqa: E402
import repack_v5a_to_v6e as r6  # noqa: E402

import math
import struct
import tempfile
import zlib
import numpy as np


def _make_synthetic_sens() -> dict:
    """Build a strictly concave, schema-faithful synthetic sensitivity dict for offline unit testing."""
    domains = ["code", "chat"]
    units: dict[str, dict[str, float]] = {"head": {"t6": 0.0005, "8": 0.0001}}
    route_counts: dict[str, dict[str, list[int]]] = {d: {} for d in domains}
    routed_energy: dict[str, dict[str, dict[str, list[float]]]] = {
        "gate_up": {d: {} for d in domains},
        "down": {d: {} for d in domains},
    }
    expert_errors: dict[str, list[float]] = {}

    def _curve(k4: float) -> dict[str, float]:
        return {
            "2": k4 * 15.0,
            "2.5": k4 * 7.8,
            "3": k4 * 4.2,
            "3.5": k4 * 2.0,
            "4": k4,
            "t5": k4 * 0.25,
            "t6": k4 * 0.07,
            "8": k4 * 0.017,
        }

    for lid in range(p5.NUM_LAYERS):
        scale = 1.0 + 0.02 * (39 - lid)
        units[f"L{lid}.attn_hyper_connection.input_mix_weight_down"] = _curve(0.00015 * scale)
        units[f"L{lid}.mlp_hyper_connection.input_mix_weight_down"] = _curve(0.00025 * scale)
        units[f"L{lid}.mlp.shared_expert.gate_proj"] = _curve(0.00020 * scale)
        units[f"L{lid}.mlp.shared_expert.down_proj"] = _curve(0.00028 * scale)
        units[f"L{lid}.experts.gate_up"] = _curve(0.00060 * scale)
        units[f"L{lid}.experts.down"] = _curve(0.00080 * scale)
        if lid in p5.GDN_LAYERS:
            units[f"L{lid}.linear_attn.in_proj_qkv"] = _curve(0.00035)
            units[f"L{lid}.linear_attn.out_proj"] = _curve(0.00055 * scale)
        else:
            units[f"L{lid}.self_attn.q_proj"] = _curve(0.00040)
            q_mul = 5.0 if lid in (11, 15, 19) else 1.0
            units[f"L{lid}.self_attn.o_proj"] = _curve(0.00070 * q_mul)
        if lid == 1:
            units["L1.ple.key_proj"] = _curve(0.0010)

        for d in domains:
            rc = [100 + ((e * 17 + lid * 3) % 500) for e in range(p5.EXPERTS_PER_LAYER)]
            route_counts[d][str(lid)] = rc
            routed_energy["gate_up"][d][str(lid)] = [float(x) for x in rc]
            routed_energy["down"][d][str(lid)] = [float(x) for x in rc]
        expert_errors[f"L{lid}.experts.gate_up"] = [1.0 + (e % 7) * 0.1 for e in range(p5.EXPERTS_PER_LAYER)]
        expert_errors[f"L{lid}.experts.down"] = [1.0 + (e % 5) * 0.1 for e in range(p5.EXPERTS_PER_LAYER)]

    return {
        "domains": domains,
        "units": units,
        "route_counts": route_counts,
        "routed_energy": routed_energy,
        "expert_errors": expert_errors,
    }


class TestHarmonyV6Planner(unittest.TestCase):
    def test_abi_validator_rejects_illegal_shapes(self) -> None:
        # hc_*_down [256, 8192]: N=256 fails FITQ_T4 (N%512!=0), passes W4_G64_FWHT & Q8_ROW_FWHT
        with self.assertRaises(ValueError):
            p6.validate_v6_matrix_abi("FITQ_T4", 256, 8192)
        p6.validate_v6_matrix_abi("W4_G64_FWHT", 256, 8192)
        p6.validate_v6_matrix_abi("Q8_ROW_FWHT", 256, 8192)

        # hc_*_up [8192, 256]: K=256 fails W6_G64_FWHT (K%512!=0), passes W4_G64_FWHT & Q8_ROW_FWHT
        with self.assertRaises(ValueError):
            p6.validate_v6_matrix_abi("W6_G64_FWHT", 8192, 256)
        p6.validate_v6_matrix_abi("W4_G64_FWHT", 8192, 256)
        p6.validate_v6_matrix_abi("Q8_ROW_FWHT", 8192, 256)

        # shared_exp [512, 2048] / [2048, 512] & ssm_out [2048, 4096]: pass FITQ_T4
        p6.validate_v6_matrix_abi("FITQ_T4", 512, 2048)
        p6.validate_v6_matrix_abi("FITQ_T4", 2048, 512)
        p6.validate_v6_matrix_abi("FITQ_T4", 2048, 4096)

    def test_all_195_candidates_and_protections(self) -> None:
        sens = _make_synthetic_sens()
        cands = p6.build_v6_dense_candidates(sens)
        self.assertEqual(len(cands), 195)

        prot_ids = {c["unit_id"] for c in cands if c["protected"]}
        for lid in (0, 1):
            self.assertIn(f"L{lid}.hc_attn", prot_ids)
            self.assertIn(f"L{lid}.hc_ffn", prot_ids)
            self.assertIn(f"L{lid}.shexp_gu", prot_ids)
            self.assertIn(f"L{lid}.shexp_dn", prot_ids)
            self.assertIn(f"L{lid}.ssm_out", prot_ids)
        for lid in (11, 15, 19):
            self.assertIn(f"L{lid}.qsa_o", prot_ids)
        self.assertEqual(len(prot_ids), 13)

    def test_v6_scenarios_ram_and_kl_invariants(self) -> None:
        sens = _make_synthetic_sens()
        report, raw = p6.run_all_v6_scenarios(sens, v5a_report_path=None)
        scs = report["scenarios"]
        self.assertIn("v6_b_sweet_spot_locked", scs)
        self.assertIn("v6_c_sweet_spot_lean_12g", scs)

        v6b = scs["v6_b_sweet_spot_locked"]
        self.assertTrue(v6b["zero_dsp_changes"])
        self.assertLessEqual(v6b["tier1_ram_delta_vs_v5a_mib"], 0.1)
        self.assertGreater(v6b["dense_saved_mib"], 200.0)
        self.assertGreater(v6b["b1_net_saved_hi2_mib"], 400.0)
        self.assertLess(v6b["net_dkl_vs_v5a"], 0.0)

        v6c = scs["v6_c_sweet_spot_lean_12g"]
        self.assertLess(v6c["tier1_ram_delta_vs_v5a_mib"], -100.0)
        self.assertLess(v6c["net_dkl_vs_v5a"], 0.0)

        wmap = p6.export_v6_width_map(raw["v6_b_sweet_spot_locked"])
        self.assertEqual(wmap["schema"], "harmony_v6_width_map_v1")
        self.assertEqual(len(wmap["expert_assignments"]), 40)
        self.assertTrue(wmap["delete_lm_head_w1_sign"])
        # Re-validate every single emitted dense matrix ABI
        for entry in wmap["dense_assignments"].values():
            p6.validate_v6_matrix_abi(entry["fmt"], entry["shape"][0], entry["shape"][1])

    def test_committed_v6_report_and_width_map_if_present(self) -> None:
        rep_p = THIS_DIR / "v6_plan_report.json"
        wmap_p = THIS_DIR / "auto_width_map_v6.json"
        if not (rep_p.is_file() and wmap_p.is_file()):
            self.skipTest("Committed V6 artifacts not present")
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        wmap = json.loads(wmap_p.read_text(encoding="utf-8"))
        v6b = rep["scenarios"]["v6_b_sweet_spot_locked"]
        self.assertLess(v6b["net_dkl_vs_v5a"], -0.035)
        self.assertGreater(v6b["dense_saved_mib"], 295.0)
        self.assertLessEqual(v6b["tier1_ram_delta_vs_v5a_mib"], 0.1)
        self.assertEqual(len(wmap["expert_assignments"]), 40)
        for entry in wmap["dense_assignments"].values():
            p6.validate_v6_matrix_abi(entry["fmt"], entry["shape"][0], entry["shape"][1])


def _c_ref_dequant_w4_row(blob: bytes, row_idx: int, k_cols: int, exp_bias: int) -> np.ndarray:
    """Exact line-for-line translation of `dsp/q4_dequant_ref.c:282-300`."""
    tbytes = 17 * k_cols
    tile = blob[(row_idx >> 5) * tbytes : ((row_idx >> 5) + 1) * tbytes]
    r = row_idx & 31
    ng = k_cols >> 6
    inv_sh = math.ldexp(1.0, -exp_bias)
    qr = tile[r * (k_cols >> 1) :]
    sr = tile[16 * k_cols + r * ng * 2 :]
    out = np.zeros(k_cols, dtype=np.float32)
    for c in range(0, k_cols, 256):
        blk = qr[c >> 1 :]
        g0 = c >> 6
        s = [
            float(np.frombuffer(sr[2 * (g0 + j) : 2 * (g0 + j + 1)], dtype=np.float16)[0]) * inv_sh
            for j in range(4)
        ]
        for i in range(64):
            b0, b1 = blk[i], blk[i + 64]
            out[c + i] = s[0] * (2 * (b0 & 0x0F) - 15)
            out[c + 64 + i] = s[1] * (2 * (b1 & 0x0F) - 15)
            out[c + 128 + i] = s[2] * (2 * (b0 >> 4) - 15)
            out[c + 192 + i] = s[3] * (2 * (b1 >> 4) - 15)
    return out


def _c_ref_dequant_w6_row(blob: bytes, row_idx: int, k_cols: int, exp_bias: int) -> np.ndarray:
    """Exact line-for-line translation of `dsp/q4_dequant_ref.c:345-366`."""
    tbytes = 25 * k_cols
    tile = blob[(row_idx >> 5) * tbytes : ((row_idx >> 5) + 1) * tbytes]
    r = row_idx & 31
    ng = k_cols >> 6
    inv_sh = math.ldexp(1.0, -exp_bias)
    l4 = tile[r * (k_cols >> 1) :]
    h2 = tile[16 * k_cols + r * (k_cols >> 2) :]
    sr = tile[24 * k_cols + r * ng * 2 :]
    out = np.zeros(k_cols, dtype=np.float32)
    for c in range(0, k_cols, 512):
        bh = h2[c >> 2 :]
        for seg in range(4):
            bl = l4[(c + (seg & 2) * 128) >> 1 :]
            nsh = (seg & 1) * 4
            hsh = seg * 2
            g0 = (c >> 6) + seg * 2
            sa = float(np.frombuffer(sr[2 * g0 : 2 * g0 + 2], dtype=np.float16)[0]) * inv_sh
            sb = float(np.frombuffer(sr[2 * (g0 + 1) : 2 * (g0 + 2)], dtype=np.float16)[0]) * inv_sh
            for i in range(64):
                qa = ((bl[i] >> nsh) & 0x0F) | (((bh[i] >> hsh) & 3) << 4)
                qb = ((bl[i + 64] >> nsh) & 0x0F) | (((bh[i + 64] >> hsh) & 3) << 4)
                out[c + seg * 128 + i] = sa * (2 * qa - 63)
                out[c + seg * 128 + 64 + i] = sb * (2 * qb - 63)
    return out


class TestV6ERepacker(unittest.TestCase):
    def test_w4_and_w6_tile32_bit_exact_c_ref_parity(self) -> None:
        rng = np.random.default_rng(123)
        n_rows, k_cols = 64, 512
        w = rng.standard_normal((n_rows, k_cols)).astype(np.float32) * 0.05
        blob_w4, metrics = r6.quantize_w4_g64_tile32(w, exp_bias=7, device="cpu")
        self.assertGreater(metrics["cos"], 0.994)
        self.assertGreater(metrics["sqnr_db"], 20.0)
        self.assertEqual(metrics["scale_audit"]["subnormal"], 0)
        self.assertEqual(metrics["scale_audit"]["nan"], 0)

        dq_np = r6.dequant_tile32_np(blob_w4, r6.Q4_QT_HVX_W4_G64, n_rows, k_cols, 7)
        for row in (0, 17, 31, 32, 63):
            ref = _c_ref_dequant_w4_row(blob_w4, row, k_cols, 7)
            np.testing.assert_allclose(dq_np[row], ref, rtol=0.0, atol=1e-7)

        # Synthetic random W6_G64 blob parity check vs C reference loop
        raw_w6 = bytearray((n_rows // 32) * 25 * k_cols)
        raw_w6[:] = rng.integers(0, 256, size=len(raw_w6), dtype=np.uint8).tobytes()
        # Overwrite scale section with valid non-subnormal FP16 scales
        sc_u16 = (rng.uniform(0.01, 1.0, size=(n_rows // 32, 32 * (k_cols // 64))).astype(np.float16)).view(np.uint16)
        for t in range(n_rows // 32):
            off = t * 25 * k_cols + 24 * k_cols
            raw_w6[off : off + k_cols] = sc_u16[t].tobytes()
        dq_w6 = r6.dequant_tile32_np(bytes(raw_w6), r6.Q4_QT_HVX_W6_G64, n_rows, k_cols, 7)
        for row in (0, 13, 32, 63):
            ref6 = _c_ref_dequant_w6_row(bytes(raw_w6), row, k_cols, 7)
            np.testing.assert_allclose(dq_w6[row], ref6, rtol=0.0, atol=1e-7)

    def test_mini_q4rm_end_to_end_repack_drop_and_keep_w1_sign(self) -> None:
        rng = np.random.default_rng(77)

        def make_q8_blob(nr: int, kc: int) -> bytes:
            nt = nr // 32
            q8 = rng.integers(-120, 121, size=(nt, 32 * kc), dtype=np.int8)
            sc = rng.uniform(0.05, 0.5, size=(nt, 32 * (kc // 64))).astype(np.float16).view(np.uint16)
            out = np.empty((nt, 33 * kc), dtype=np.uint8)
            out[:, : 32 * kc] = q8.view(np.uint8)
            out[:, 32 * kc :] = sc.view(np.uint8).reshape(nt, kc)
            return out.tobytes()

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_p = tdp / "mini_v5a.q4rm"
            wm_p = tdp / "mini_wmap.json"
            wm = {
                "dense_assignments": {
                    "L02.hc_attn_up": {"layer": 2, "subkey": "hc_attn_up", "demoted": True},
                    "L02.ssm_out": {"layer": 2, "subkey": "ssm_out", "demoted": True},
                    "L00.hc_attn_up": {"layer": 0, "subkey": "hc_attn_up", "demoted": False},
                }
            }
            wm_p.write_text(json.dumps(wm), encoding="utf-8")

            # Build valid mini Q4RM with 3 dense tensors + lm_head (tid=2,6,7) + embd (tid=1) + 2 experts + mtp
            b_l0 = make_q8_blob(32, 256)
            b_l2_up = make_q8_blob(32, 256)
            b_l2_ssm = make_q8_blob(32, 512)
            b_lm = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
            b_w1 = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
            b_rn = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
            b_emb = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
            b_exp0 = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
            b_exp1 = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()
            b_mtp = rng.integers(0, 256, size=4096, dtype=np.uint8).tobytes()

            t_cnt, e_cnt = 8, 2
            t_off = 4096
            e_off = r6.align_up(t_off + t_cnt * 128, 4096)
            d_off = r6.align_up(e_off + e_cnt * 128, 4096)

            def mk_td(fo, bs, kc, nr, fl, seed, crc, rh, tid, lid, qt, fwht, lay, swz, expb):
                return struct.pack(
                    r6._TDESC_FMT,
                    fo, bs, kc, nr, 0, 0,
                    0, 0, 0, 0, 0, 0,
                    bs, 0, 0, 0, 0, 0,
                    fl, seed, crc, rh, tid, lid, qt, fwht, lay, 2, 1, 0, 64, expb, swz, b"\x00" * 14,
                )

            cur = d_off
            fo0 = cur; cur = r6.align_up(cur + len(b_l0), 128)
            fo1 = cur; cur = r6.align_up(cur + len(b_l2_up), 128)
            fo2 = cur; cur = r6.align_up(cur + len(b_l2_ssm), 128)
            d_end = r6.align_up(cur, 4096)
            d_b = d_end - d_off

            lm_off = d_end
            fo_lm = lm_off
            fo_w1 = lm_off + len(b_lm)
            fo_rn = fo_w1 + len(b_w1)
            lm_b = len(b_lm) + len(b_w1) + len(b_rn)

            em_off = lm_off + lm_b
            em_b = len(b_emb)
            ex_off = em_off + em_b
            ex_b = len(b_exp0) + len(b_exp1)
            mt_off = ex_off + ex_b
            mt_b = len(b_mtp)
            mj_off = mt_off + mt_b
            mj_raw = b'{"harmony_version":"v4.1"}'
            tot_b = r6.align_up(mj_off + len(mj_raw), 4096)

            tds = [
                mk_td(fo0, len(b_l0), 256, 32, 0x80, 0x5134524D, zlib.crc32(b_l0) & 0xFFFFFFFF, 0, 12, 0, 40, 64, 5, 5, 7),
                mk_td(fo1, len(b_l2_up), 256, 32, 0x80, 0x5134524D, zlib.crc32(b_l2_up) & 0xFFFFFFFF, 0, 12, 2, 40, 64, 5, 5, 7),
                mk_td(fo2, len(b_l2_ssm), 512, 32, 0x00, 0, zlib.crc32(b_l2_ssm) & 0xFFFFFFFF, 0, 26, 2, 40, 64, 5, 5, 7),
                mk_td(fo_lm, len(b_lm), 256, 32, 0x90, 0x5134524D, zlib.crc32(b_lm) & 0xFFFFFFFF, 1, 2, 0xFFFF, 41, 64, 5, 5, 7),
                mk_td(fo_w1, len(b_w1), 256, 32, 0x10, 0, zlib.crc32(b_w1) & 0xFFFFFFFF, 1, 6, 0xFFFF, 49, 64, 3, 0, 0),
                mk_td(fo_rn, len(b_rn), 32, 0, 0x10, 0, zlib.crc32(b_rn) & 0xFFFFFFFF, 1, 7, 0xFFFF, 1, 0, 3, 0, 0),
                mk_td(em_off, em_b, 256, 32, 0x30, 0, zlib.crc32(b_emb) & 0xFFFFFFFF, 2, 1, 0xFFFF, 2, 0, 3, 0, 0),
                mk_td(mt_off, mt_b, 256, 32, 0x00, 0, zlib.crc32(b_mtp) & 0xFFFFFFFF, 3, 12, 40, 40, 64, 5, 5, 7),
            ]
            eds = [
                struct.pack("<QI", ex_off, len(b_exp0)) + b"\x00" * 116,
                struct.pack("<QI", ex_off + len(b_exp0), len(b_exp1)) + b"\x00" * 116,
            ]
            hdr = bytearray(4096)
            struct.pack_into("<4IQII", hdr, 0, r6.Q4_MAGIC_RM, r6.Q4_FORMAT_VERSION, 4096, 0x40, tot_b, 0, 5)
            struct.pack_into(
                "<16Q", hdr, 192,
                t_off, t_cnt, e_off, e_cnt, mj_off, len(mj_raw),
                d_off, d_b, lm_off, lm_b, em_off, em_b, ex_off, ex_b, mt_off, mt_b,
            )
            r6.recompute_header_crc32(hdr)

            buf = bytearray(tot_b)
            buf[0:4096] = hdr
            buf[t_off : t_off + t_cnt * 128] = b"".join(tds)
            buf[e_off : e_off + e_cnt * 128] = b"".join(eds)
            buf[fo0 : fo0 + len(b_l0)] = b_l0
            buf[fo1 : fo1 + len(b_l2_up)] = b_l2_up
            buf[fo2 : fo2 + len(b_l2_ssm)] = b_l2_ssm
            buf[fo_lm : fo_lm + len(b_lm)] = b_lm
            buf[fo_w1 : fo_w1 + len(b_w1)] = b_w1
            buf[fo_rn : fo_rn + len(b_rn)] = b_rn
            buf[em_off : em_off + em_b] = b_emb
            buf[ex_off : ex_off + len(b_exp0)] = b_exp0
            buf[ex_off + len(b_exp0) : ex_off + ex_b] = b_exp1
            buf[mt_off : mt_off + mt_b] = b_mtp
            buf[mj_off : mj_off + len(mj_raw)] = mj_raw
            in_p.write_bytes(buf)

            # Test drop_w1_sign=True
            out_drop = tdp / "mini_v6e_drop.q4rm"
            rep1 = r6.repack_v5a_to_v6e(in_p, out_drop, wm_p, drop_w1_sign=True, device="cpu", verify=True)
            self.assertTrue(rep1["verification"]["verified"])
            self.assertEqual(rep1["demoted_tensors"], 2)
            self.assertLess(rep1["out_bytes"], rep1["in_bytes"])

            # Test drop_w1_sign=False
            out_keep = tdp / "mini_v6e_keep.q4rm"
            rep2 = r6.repack_v5a_to_v6e(in_p, out_keep, wm_p, drop_w1_sign=False, device="cpu", verify=True)
            self.assertTrue(rep2["verification"]["verified"])
            self.assertEqual(rep2["demoted_tensors"], 2)
            self.assertEqual(rep2["lm_head_new_mib"], rep2["lm_head_old_mib"])


if __name__ == "__main__":
    unittest.main()
