#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Verification test suite for hw_quant/video/pack_ltx2b_q4vid.py.

Verifies:
  1. Bit-exact W4_G64 TILE32 nibble, scale (exp_bias=+7), row-sum (sum_w), L1-norm (l1_w),
     and FWHT-64 parity against independent scalar reference translations of `dsp_img/img_gemm.c`
     and `dsp_img/tests_sim/test_img_kernels.c`.
  2. Heavy-tailed DiT weight quantization accuracy (`cos_sim >= 0.992`) and SQNR gain from
     FWHT-64 + per-group MSE outlier clipping.
  3. Full 28-layer `LTX-Video-2B` exact parameter count (`1,923,385,472`) & byte budget
     projection (`<= 1.10 GB`, default `~1.052 GB`).
  4. End-to-end synthetic mini-LTX-2B round-trip across BOTH Diffusers and single-file
     `model.diffusion_model.` schemas: strict 128B tensor alignment, 4096B page-aligned
     data_off, deterministic SHA-256 reproducibility, optional sum/L1 sidecar plane parity,
     and non-FTZ ScaleAudit verification.
  5. Fail-closed error handling on malformed/corrupted files & invalid inputs.
  6. Strict repository hygiene (SPDX, LF-only, zero local path/IP leaks, py_compile, CLI).
"""

from __future__ import annotations

import hashlib
import json
import math
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_ltx2b_q4vid as packer  # noqa: E402


def _scalar_ref_pack_w4_g64_tile32(w_f32: np.ndarray, exp_bias: int = 7) -> bytes:
    """Verbatim scalar reference matching dsp_img/tests_sim/test_img_kernels.c:434-462."""
    n_rows, k_cols = w_f32.shape
    ng = k_cols // 64
    n_tiles = (n_rows + 31) // 32
    tbytes = 17 * k_cols
    sh_mul = math.ldexp(1.0, exp_bias)
    dst = bytearray(n_tiles * tbytes)

    for ti in range(n_tiles):
        tile_off = ti * tbytes
        for r in range(32):
            row = ti * 32 + r
            if row >= n_rows:
                continue
            wr = w_f32[row]
            qr_off = tile_off + r * (k_cols // 2)
            sr_off = tile_off + 16 * k_cols + r * ng * 2
            qrow = [0] * k_cols
            for g in range(ng):
                am = max(abs(float(wr[g * 64 + i])) for i in range(64))
                s = (am / 15.0) if am > 1e-12 else 0.0
                sh_f16 = np.float16(min(s * sh_mul, 65504.0))
                sh_bytes = np.asarray(sh_f16, dtype="<f2").tobytes()
                dst[sr_off + 2 * g : sr_off + 2 * g + 2] = sh_bytes
                s_eff = float(sh_f16) / sh_mul
                inv_s = (1.0 / s_eff) if s_eff > 0.0 else 0.0
                for i in range(64):
                    v = (float(wr[g * 64 + i]) * inv_s + 15.0) * 0.5
                    q = int(v + 0.5) if v >= 0.0 else int(v - 0.5)
                    q = max(0, min(15, q))
                    qrow[g * 64 + i] = q
            for c in range(0, k_cols, 256):
                blk_off = qr_off + (c // 2)
                for i in range(64):
                    dst[blk_off + i] = (qrow[c + i] & 0x0F) | ((qrow[c + 128 + i] & 0x0F) << 4)
                    dst[blk_off + 64 + i] = (qrow[c + 64 + i] & 0x0F) | ((qrow[c + 192 + i] & 0x0F) << 4)
    return bytes(dst)


def _scalar_ref_dequant_w4_g64_row(tile: bytes, r: int, k_cols: int, exp_bias: int = 7) -> np.ndarray:
    """Verbatim scalar reference matching dsp_img/img_gemm.c:485-502."""
    ng = k_cols // 64
    inv_sh = math.ldexp(1.0, -exp_bias)
    qr_off = r * (k_cols // 2)
    sr_off = 16 * k_cols + r * ng * 2
    out = np.zeros(k_cols, dtype=np.float32)
    for c in range(0, k_cols, 256):
        blk_off = qr_off + (c // 2)
        g0 = c // 64
        s = [
            float(np.frombuffer(tile, dtype="<f2", count=1, offset=sr_off + 2 * (g0 + k))[0]) * inv_sh
            for k in range(4)
        ]
        for i in range(64):
            b0 = tile[blk_off + i]
            b1 = tile[blk_off + 64 + i]
            out[c + i] = s[0] * (2 * (b0 & 0x0F) - 15)
            out[c + 64 + i] = s[1] * (2 * (b1 & 0x0F) - 15)
            out[c + 128 + i] = s[2] * (2 * (b0 >> 4) - 15)
            out[c + 192 + i] = s[3] * (2 * (b1 >> 4) - 15)
    return out


def _scalar_ref_fwht64_row(row: np.ndarray, seed: int) -> np.ndarray:
    """Verbatim scalar butterfly matching img_fwht64_row_ref() in dsp_img/img_gemm.c:374-395."""
    out = row.astype(np.float32).copy()
    signs = packer.fwht64_build_signs(seed)
    for b in range(0, len(out), 64):
        p = out[b : b + 64].copy()
        if seed != 0:
            p *= signs
        step = 1
        while step < 64:
            for i in range(0, 64, step * 2):
                for j in range(step):
                    a = float(p[i + j])
                    c = float(p[i + j + step])
                    p[i + j] = a + c
                    p[i + j + step] = a - c
            step <<= 1
        p *= 0.125
        out[b : b + 64] = p
    return out


class TestLtx2bQ4VidPacker(unittest.TestCase):
    def test_w4_g64_tile32_bit_exact_vs_dsp_img_and_sum_l1_identity(self) -> None:
        rng = np.random.default_rng(12345)
        for n_rows, k_cols in ((32, 256), (45, 512)):
            w = rng.normal(0.0, 0.05, size=(n_rows, k_cols)).astype(np.float32)
            w[0, :64] = 0.0  # all-zero group edge case
            packed, meta = packer.pack_w4_g64_tile32(
                w, scale_exp_bias=7, clip_mode="absmax", fwht_seed=0
            )
            ref_packed = _scalar_ref_pack_w4_g64_tile32(w, exp_bias=7)
            self.assertEqual(
                packed,
                ref_packed,
                f"Vectorized W4_G64 TILE32 diverged from dsp_img C reference for ({n_rows},{k_cols})",
            )
            self.assertEqual(len(packed), packer.tile32_expected_bytes(packer.Q4_QT_HVX_W4_G64, n_rows, k_cols))
            self.assertEqual(len(packed) % 128, 0)

            # Verify dequant matches scalar img_dequant_tile32_row() bit-for-bit
            deq = packer.dequant_w4_g64_tile32(packed, n_rows, k_cols, scale_exp_bias=7, fwht_seed=0)
            tbytes = 17 * k_cols
            for row_idx in (0, 1, 15, min(31, n_rows - 1), n_rows - 1):
                ti, r = divmod(row_idx, 32)
                tile = packed[ti * tbytes : (ti + 1) * tbytes]
                ref_row = _scalar_ref_dequant_w4_g64_row(tile, r, k_cols, exp_bias=7)
                np.testing.assert_allclose(deq[row_idx], ref_row, atol=1e-7, rtol=0.0)

            # Verify HMX U8xS8 sum_w & l1_w exact integer cancellation identity
            s8_mat, sum_w, l1_w = packer.unpack_w4_g64_tile32_s8_and_sum_l1(packed, n_rows, k_cols)
            np.testing.assert_array_equal(sum_w, meta["sum_w"])
            np.testing.assert_array_equal(l1_w, meta["l1_w"])
            # All unpacked W4_G64 weights must be odd signed integers in [-15, +15]
            self.assertTrue(np.all((s8_mat >= -15) & (s8_mat <= 15)))
            self.assertTrue(np.all((s8_mat.astype(np.int32) & 1) == 1))
            self.assertLessEqual(meta["max_abs_group_sum_w"], 960)
            self.assertLessEqual(meta["max_group_l1_w"], 960)

            # Exact U8xS8 dot identity: sum((x_s8 + 128) * s8_w) - 128 * sum_w == sum(x_s8 * s8_w)
            x_s8 = rng.integers(-127, 128, size=(k_cols,), dtype=np.int32)
            x_u8 = (x_s8 + 128).astype(np.int32)
            ng = k_cols // 64
            s8_g = s8_mat.astype(np.int32).reshape(n_rows, ng, 64)
            u8_g = x_u8.reshape(1, ng, 64)
            x_g = x_s8.reshape(1, ng, 64)
            dot_u8_corrected = np.sum(u8_g * s8_g, axis=2) - 128 * sum_w
            dot_s8_true = np.sum(x_g * s8_g, axis=2)
            np.testing.assert_array_equal(dot_u8_corrected, dot_s8_true)

    def test_fwht64_and_mse_clipping_heavy_tailed_dit_quality(self) -> None:
        rng = np.random.default_rng(999)
        # 1) Exact match between vectorized FWHT-64 and dsp_img scalar butterfly
        w_small = rng.normal(0.0, 1.0, size=(8, 256)).astype(np.float32)
        rot = packer.fwht64_forward_rows(w_small, seed=packer.Q4_FWHT_SEED_CANONICAL)
        for r in range(8):
            ref = _scalar_ref_fwht64_row(w_small[r], packer.Q4_FWHT_SEED_CANONICAL)
            np.testing.assert_allclose(rot[r], ref, atol=1e-5, rtol=1e-5)
        # Exact orthogonality: x_rot @ w_rot^T == x @ w^T
        x = rng.normal(0.0, 1.0, size=(4, 256)).astype(np.float32)
        x_rot = packer.fwht64_forward_rows(x, seed=packer.Q4_FWHT_SEED_CANONICAL)
        np.testing.assert_allclose(x_rot @ rot.T, x @ w_small.T, atol=1e-4, rtol=1e-4)

        # 2) Heavy-tailed DiT weight matrix (Gaussian + 2% 6x-sigma outliers)
        w_ht = rng.normal(0.0, 0.04, size=(256, 512)).astype(np.float32)
        mask = rng.random(w_ht.shape) < 0.02
        w_ht = np.where(mask, rng.normal(0.0, 0.24, size=w_ht.shape).astype(np.float32), w_ht)

        raw_base, _ = packer.pack_w4_g64_tile32(w_ht, clip_mode="absmax", fwht_seed=0)
        deq_base = packer.dequant_w4_g64_tile32(raw_base, 256, 512, fwht_seed=0)
        pm_base = packer.compute_parity_metrics(w_ht, deq_base)

        raw_opt, _ = packer.pack_w4_g64_tile32(
            w_ht, clip_mode="mse", fwht_seed=packer.Q4_FWHT_SEED_CANONICAL
        )
        deq_opt = packer.dequant_w4_g64_tile32(
            raw_opt, 256, 512, fwht_seed=packer.Q4_FWHT_SEED_CANONICAL
        )
        pm_opt = packer.compute_parity_metrics(w_ht, deq_opt)

        self.assertGreaterEqual(pm_opt["cos_sim"], 0.992, f"Expected cos_sim >= 0.992, got {pm_opt}")
        self.assertGreater(
            pm_opt["sqnr_db"],
            pm_base["sqnr_db"],
            f"FWHT-64 + MSE clip ({pm_opt}) should outperform naive absmax ({pm_base}) on heavy tails",
        )

    def test_full_28l_ltx2b_projected_size_budget(self) -> None:
        est_mixed = packer.estimate_ltx2b_q4vid_bytes(global_policy="mixed_q8_bf16", fuse_qkv=True)
        est_bf16 = packer.estimate_ltx2b_q4vid_bytes(global_policy="all_bf16", fuse_qkv=True)
        est_w4 = packer.estimate_ltx2b_q4vid_bytes(global_policy="all_w4", fuse_qkv=True)

        # Matches exact observed Lightricks/LTX-Video-0.9.5 & 0.9.8-distilled DiT param count
        self.assertEqual(est_mixed["total_params"], 1_923_385_472)
        self.assertTrue(est_mixed["within_1_10_gb_budget"])
        self.assertTrue(est_bf16["within_1_10_gb_budget"])
        self.assertTrue(est_w4["within_1_10_gb_budget"])

        # Default mixed_q8_bf16 lands right on the ~1.05 GB target (<= 1.10 GB)
        self.assertGreater(est_mixed["est_total_gb"], 1.00)
        self.assertLessEqual(est_mixed["est_total_gb"], 1.10)
        self.assertLessEqual(est_bf16["est_total_gb"], 1.10)
        self.assertLessEqual(est_w4["est_total_gb"], 1.05)

    def test_end_to_end_roundtrip_alignment_determinism_and_schemas(self) -> None:
        with tempfile.TemporaryDirectory(prefix="q4vid_e2e_") as td:
            tdp = Path(td)
            st_diff = packer.build_synthetic_ltx2b_checkpoint(
                tdp / "transformer" / "diffusion_pytorch_model.safetensors",
                num_layers=2,
                hidden_size=256,
                ffn_dim=512,
                single_file_schema=False,
                seed=2026,
            )
            st_single = packer.build_synthetic_ltx2b_checkpoint(
                tdp / "ltxv-2b-mini-distilled.safetensors",
                num_layers=2,
                hidden_size=256,
                ffn_dim=512,
                single_file_schema=True,
                seed=2026,
            )

            out_run1 = tdp / "mini_run1.q4vid"
            out_run2 = tdp / "mini_run2.q4vid"
            out_single = tdp / "mini_single.q4vid"
            out_suml1 = tdp / "mini_suml1.q4vid"

            s1 = packer.pack_ltx2b_to_q4vid(st_diff.parent, out_run1, fwht_mode="all", clip_mode="mse")
            s2 = packer.pack_ltx2b_to_q4vid(st_diff.parent, out_run2, fwht_mode="all", clip_mode="mse")
            s_single = packer.pack_ltx2b_to_q4vid(st_single, out_single, fwht_mode="all", clip_mode="mse")
            s_l1 = packer.pack_ltx2b_to_q4vid(
                st_single, out_suml1, fwht_mode="sensitive", clip_mode="mse", fuse_qkv=False, emit_sum_l1_plane=True
            )

            # 1) Deterministic SHA-256 reproducibility across runs & Diffusers vs single-file schema
            self.assertEqual(s1["file_sha256"], s2["file_sha256"])
            self.assertEqual(s1["payload_sha256"], s2["payload_sha256"])
            self.assertEqual(out_run1.read_bytes(), out_run2.read_bytes())
            # Single-file schema has identical weights (same seed) -> identical payload & parity!
            self.assertEqual(s1["payload_sha256"], s_single["payload_sha256"])
            self.assertEqual(s1["w4_g64_parity"], s_single["w4_g64_parity"])

            # 2) Quality & non-FTZ ScaleAudit verification
            self.assertTrue(s1["verified"])
            self.assertTrue(s1["scale_audit"]["non_ftz_verified"])
            self.assertEqual(s1["scale_audit"]["nan_count"], 0)
            self.assertEqual(s1["scale_audit"]["inf_count"], 0)
            self.assertEqual(s1["scale_audit"]["subnormal_count"], 0)
            self.assertGreaterEqual(
                s1["w4_g64_parity"]["min_cos_sim"],
                0.994,
                f"Expected all W4_G64 layers (FWHT-64+MSE) cos_sim >= 0.994, got {s1['w4_g64_parity']}",
            )
            self.assertGreaterEqual(
                s_l1["w4_g64_parity"]["mean_cos_sim"],
                0.992,
                f"Expected sensitive-mode mean cos_sim >= 0.992, got {s_l1['w4_g64_parity']}",
            )

            # 3) Strict 128B alignment of EVERY tensor + optional sum/L1 sidecar verification
            ver = packer.verify_q4vid_file(out_run1)
            self.assertTrue(ver["verified"])
            self.assertTrue(ver["sha256_verified"])
            for td_entry in ver["tensors"]:
                self.assertEqual(td_entry["file_offset"] % 128, 0, f"Unaligned tensor {td_entry['name']}")

            ver_l1 = packer.verify_q4vid_file(out_suml1)
            checked_sidecars = 0
            for td_entry in ver_l1["tensors"]:
                self.assertEqual(td_entry["file_offset"] % 128, 0)
                if td_entry["qtype"] == packer.Q4_QT_HVX_W4_G64:
                    self.assertNotEqual(td_entry["flags"] & packer.Q4_VID_TFLAG_HAS_SUM_L1, 0)
                    raw_all = packer.read_q4vid_tensor_bytes(out_suml1, td_entry)
                    n_r, k_c = td_entry["dims"][0], td_entry["dims"][1]
                    main_sz = packer.tile32_expected_bytes(packer.Q4_QT_HVX_W4_G64, n_r, k_c)
                    side_off = td_entry["plane_off"][2]
                    self.assertEqual(side_off % 128, 0)
                    _, exp_sum, exp_l1 = packer.unpack_w4_g64_tile32_s8_and_sum_l1(raw_all[:main_sz], n_r, k_c)
                    ng = k_c // 64
                    n_grp = n_r * ng
                    got_sum = np.frombuffer(raw_all, dtype="<i2", count=n_grp, offset=side_off).reshape(n_r, ng)
                    got_l1 = np.frombuffer(raw_all, dtype="<u2", count=n_grp, offset=side_off + n_grp * 2).reshape(n_r, ng)
                    np.testing.assert_array_equal(got_sum, exp_sum)
                    np.testing.assert_array_equal(got_l1, exp_l1)
                    checked_sidecars += 1
            self.assertGreater(checked_sidecars, 0)

            # 4) Fail-closed tamper & malformed-input rejection
            orig = out_run1.read_bytes()

            bad_magic = tdp / "bad_magic.q4vid"
            bm = bytearray(orig)
            bm[0] ^= 0xFF
            bad_magic.write_bytes(bytes(bm))
            with self.assertRaises(ValueError):
                packer.verify_q4vid_file(bad_magic)

            bad_payload = tdp / "bad_payload.q4vid"
            bp = bytearray(orig)
            bp[4096 + 64] ^= 0x01
            bad_payload.write_bytes(bytes(bp))
            with self.assertRaises(ValueError):
                packer.verify_q4vid_file(bad_payload)

            trunc = tdp / "trunc.q4vid"
            trunc.write_bytes(orig[:1024])
            with self.assertRaises(ValueError):
                packer.verify_q4vid_file(trunc)

            # CLI --verify-only smoke check on valid file
            r_ver = subprocess.run(
                [sys.executable, str(THIS_DIR / "pack_ltx2b_q4vid.py"), "--verify-only", str(out_run1)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_ver.returncode, 0, r_ver.stderr)
            self.assertTrue(json.loads(r_ver.stdout)["verified"])

    def test_malformed_inputs_rejected_cleanly(self) -> None:
        # Non-256-aligned K rejected
        with self.assertRaises(ValueError):
            packer.pack_w4_g64_tile32(np.zeros((32, 192), dtype=np.float32))
        # NaN rejected
        bad_w = np.zeros((32, 256), dtype=np.float32)
        bad_w[0, 0] = np.nan
        with self.assertRaises(ValueError):
            packer.pack_w4_g64_tile32(bad_w)
        # Missing source checkpoint rejected
        with tempfile.TemporaryDirectory(prefix="q4vid_err_") as td:
            with self.assertRaises(FileNotFoundError):
                packer.pack_ltx2b_to_q4vid(Path(td) / "nonexistent.safetensors", Path(td) / "out.q4vid")
            with self.assertRaises(ValueError):
                packer.pack_ltx2b_to_q4vid(Path(td), Path(td) / "out.q4vid", fwht_mode="invalid")

    def test_hw_quant_video_hygiene_and_cli(self) -> None:
        leak_re = re.compile(r"C:\\Users|D:\\AI|D:\\Qwen4|192\.168\.|10\.\d+\.\d+\.\d+")
        for p in sorted(THIS_DIR.glob("*")):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self.assertEqual(raw.count(b"\r\n"), 0, f"CRLF found in {p.name}")
            txt = raw.decode("utf-8", errors="replace")
            self.assertEqual(leak_re.findall(txt), [], f"Hygiene leak in {p.name}")
            if p.suffix in (".py", ".md"):
                self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:400], f"Missing SPDX in {p.name}")
            if p.suffix == ".py":
                py_compile.compile(str(p), doraise=True)

        r_help = subprocess.run(
            [sys.executable, str(THIS_DIR / "pack_ltx2b_q4vid.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)

        r_est = subprocess.run(
            [sys.executable, str(THIS_DIR / "pack_ltx2b_q4vid.py"), "--estimate-ltx2b"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_est.returncode, 0, r_est.stderr)
        est = json.loads(r_est.stdout)
        self.assertTrue(est["within_1_10_gb_budget"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
