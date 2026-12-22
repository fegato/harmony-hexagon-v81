#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/test_lmhead_w2_packer.py
=================================

Verification suite for `hw_quant/pack_lmhead_w2_fwht128_sidecar.py`
(`C2A` 2-bit Gaussian Lloyd-Max FWHT-128 `V6_vlutvvb` LM-head sidecar):

  1. Exact ABI constant parity vs `dsp/q4_lmhead_w2.h`, exact `TILE128` nibble
     packing/unpacking (`0` diff), AND bit-exact `0.00e+00` parity between our
     Python vectorized `V6_vlutvvb` scorer and the literal C11 interleaved 128B
     `q4_w2_lmhead_build_lut_u8` + `q4_w2_lmhead_tile128_k1_ref` algorithm.
  2. HuggingFace safetensors `lm_head.weight` packing, readback SHA-256 &
     ScaleAudit verification, 1-bit tamper rejection, and CLI `--help`/`--dry-run`.
  3. Live end-to-end packing + readback verification on the real `Qwen4-35B-A3B`
     Harmony V5-A `248,320 x 2,048` `lm_head` (when available locally): confirms
     exact `127,636,480 B` (`121.724 MiB`), `ScaleAudit nan=0/inf=0/sub=0`, and
     **`100.00%` (`28/28`) exact greedy argmax match at `M=512`** on real captured
     `golden_all28` hidden states using exact integer `uint8` `V6_vlutvvb` scoring!
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
V4_DIR = THIS_DIR / "v4"
for _p in (str(THIS_DIR), str(V4_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pack_lmhead_w2_fwht128_sidecar as w2p  # noqa: E402
import test_lm_head_w1_ceiling as lm_v4  # noqa: E402


def _c_ref_128b_interleaved_tile128_k1(
    tile_w2: np.ndarray,   # [K//4, 128] uint8
    x_rot128: np.ndarray,  # [K] float32
    alpha_u16: np.ndarray, # [128] uint16
) -> np.ndarray:
    """Literal line-for-line translation of `q4_w2_lmhead_build_lut_u8` + `q4_w2_lmhead_tile128_k1_ref` in C."""
    k = int(x_rot128.shape[0])
    c_tbl = np.array([-1.51041761, -0.45278003, 0.45278003, 1.51041761], dtype=np.float32)
    n_pairs = k // 2
    max_pair = np.float32(0.0)
    for p in range(n_pairs):
        a = np.float32(abs(x_rot128[2 * p])) + np.float32(abs(x_rot128[2 * p + 1]))
        if a > max_pair:
            max_pair = a
    max_pair = np.float32(max_pair * np.float32(1.51041761))
    inv_scale = np.float32(max_pair / np.float32(127.0))
    scale_x = np.float32(np.float32(127.0) / max_pair)

    n_g = k // 16
    lut_128b = np.zeros((n_g, 128), dtype=np.uint8)
    for g in range(n_g):
        for s in range(8):
            p = g * 8 + s
            x0 = np.float32(x_rot128[2 * p]) * scale_x
            x1 = np.float32(x_rot128[2 * p + 1]) * scale_x
            base = ((s & 3) << 5) + (s >> 2)
            for n in range(8):
                v = np.float32(c_tbl[n & 3] * x0 + c_tbl[(n >> 2) & 3] * x1)
                qi = int(v + np.float32(0.5)) if v >= 0.0 else int(v - np.float32(0.5))
                qi = max(-127, min(127, qi))
                lut_128b[g, base + 2 * n] = np.uint8(qi + 128)
                lut_128b[g, base + 2 * (15 - n)] = np.uint8(-qi + 128)

    sum_u = np.zeros((128,), dtype=np.int64)
    for g in range(n_g):
        lg = lut_128b[g]
        for j in range(4):
            wv = tile_w2[g * 4 + j]
            s_lo = j * 2
            s_hi = j * 2 + 1
            b_lo = ((s_lo & 3) << 5) + (s_lo >> 2)
            b_hi = ((s_hi & 3) << 5) + (s_hi >> 2)
            for r in range(128):
                b = int(wv[r])
                sum_u[r] += int(lg[b_lo + 2 * (b & 0x0F)]) + int(lg[b_hi + 2 * ((b >> 4) & 0x0F)])
    acc_i32 = (sum_u - (k << 6)).astype(np.int32)
    sigma = alpha_u16.view("<f2").astype(np.float32)
    return (acc_i32.astype(np.float32) * sigma * inv_scale).astype(np.float32)


class TestLMHeadW2Packer(unittest.TestCase):
    def test_01_abi_constants_and_tile128_exact_unpack_parity(self) -> None:
        # 1. Exact 248,320 x 2,048 byte layout check (121.724 MiB exact, zero padding!)
        p0, p1, tot = w2p.expected_w2_tile128_bytes(248320, 2048)
        self.assertEqual(p0, 127_139_840)
        self.assertEqual(p1, 496_640)
        self.assertEqual(tot, 127_636_480)
        self.assertEqual(p0 % 128, 0)
        self.assertEqual(p1 % 128, 0)

        # Cross-check exact header ABI defines in `dsp/q4_lmhead_w2.h` (read-only)
        hdr_h = REPO_ROOT / "dsp" / "q4_lmhead_w2.h"
        if hdr_h.is_file():
            txt = hdr_h.read_text(encoding="utf-8")
            self.assertIn("#define Q4_QT_HVX_W2_LMHEAD         65u", txt)
            self.assertIn("#define Q4_TID_LM_HEAD_2BIT         8u", txt)
            self.assertIn("#define Q4_LAYOUT_HVX_TILE128_W2    9u", txt)
            self.assertIn("0.45278003f", txt)
            self.assertIn("1.51041761f", txt)
            self.assertIn("0.98159882f", txt)

        # 2. Pack synthetic [256, 256] matrix -> verify 0-diff unpack & 0-ULP C11 LUT parity!
        rng = np.random.default_rng(1534)
        w_orig = (rng.standard_normal((256, 256)) * 0.04).astype(np.float32)
        w_orig[17, :] = 0.0   # zero row edge case
        w_orig[19, :] = 1e-8  # subnormal FP16 scale flush edge case
        tmp = Path(tempfile.mkdtemp(prefix="w2_lmhead_t1_"))
        try:
            q4sc_p = tmp / "synth_w2.q4sc"
            entry = w2p.pack_lmhead_w2_from_matrix(w_orig, q4sc_p, device=torch.device("cpu"))
            rb = w2p.verify_w2_sidecar_readback(q4sc_p)
            self.assertEqual(rb["status"], "PASS")
            self.assertEqual(rb["scale_audit"]["subnormal"], 0)
            self.assertEqual(rb["scale_audit"]["nan_or_inf"], 0)
            self.assertGreater(entry["sqnr_db"], 9.0)  # 2-bit Gaussian theoretical ceiling is 9.29 dB!

            raw = q4sc_p.read_bytes()
            q_unp, sig_unp = w2p.unpack_w2_tile128_payload(raw, 256, 256)
            w_dq = w2p.dequantize_w2_tile128(raw, 256, 256)
            w_rot_ref = w2p.apply_fwht128_np(w_orig)

            # Verify bit-exact match of unpacked codes vs reference threshold rule on normal rows
            for r in (0, 1, 127, 128, 255):
                t_r = float(w2p.LLOYDMAX_THRESH) * float(sig_unp[r])
                wr = w_rot_ref[r]
                exp_q = np.where(wr < -t_r, 0, np.where(wr < 0.0, 1, np.where(wr < t_r, 2, 3))).astype(np.uint8)
                self.assertTrue(np.array_equal(q_unp[r], exp_q), f"Code mismatch on row {r}")
                self.assertEqual(float(np.max(np.abs(w_dq[r] - w2p.LLOYDMAX_CENTROIDS[exp_q] * sig_unp[r]))), 0.0)

            # Verify exact 0.00e+00 parity between vectorized `score_w2_tile128_vlut_ref` and literal C11 interleaved LUT!
            x_in = (rng.standard_normal((2, 256)) * 1.5).astype(np.float32)
            sc_vec = w2p.score_w2_tile128_vlut_ref(raw, 256, 256, x_in, device=torch.device("cpu"))
            x_rot = w2p.apply_fwht128_np(x_in)
            p0_s = 256 * 64
            tiles = np.frombuffer(raw[:p0_s], dtype=np.uint8).reshape(2, 64, 128)
            a_u16 = np.frombuffer(raw[p0_s:], dtype="<u2")
            for bi in range(2):
                c_sc0 = _c_ref_128b_interleaved_tile128_k1(tiles[0], x_rot[bi], a_u16[:128])
                c_sc1 = _c_ref_128b_interleaved_tile128_k1(tiles[1], x_rot[bi], a_u16[128:256])
                c_sc = np.concatenate([c_sc0, c_sc1], axis=0)
                max_diff = float(np.max(np.abs(sc_vec[bi] - c_sc)))
                self.assertEqual(max_diff, 0.0, f"Mismatch vs C11 interleaved V6_vlutvvb ref: {max_diff}")

                # Also verify high cosine similarity (> 0.9999) vs exact FP32 Lloyd-Max dot product
                fp32_sc = x_rot[bi] @ w_dq.T
                cos = float(np.dot(sc_vec[bi], fp32_sc) / (np.linalg.norm(sc_vec[bi]) * np.linalg.norm(fp32_sc) + 1e-12))
                self.assertGreater(cos, 0.9999)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_02_hf_safetensors_pack_tamper_and_cli(self) -> None:
        from safetensors.torch import save_file  # noqa: WPS433

        tmp = Path(tempfile.mkdtemp(prefix="w2_lmhead_t2_"))
        try:
            hf_dir = tmp / "hf_mock"
            hf_dir.mkdir()
            torch.manual_seed(42)
            save_file({"lm_head.weight": torch.randn(256, 256, dtype=torch.bfloat16) * 0.03}, str(hf_dir / "model.safetensors"))

            out_p = tmp / "hf_w2.q4sc"
            rc = w2p.main(["--hf-dir", str(hf_dir), "--out", str(out_p), "--device", "cpu"])
            self.assertEqual(rc, 0)
            self.assertTrue(out_p.is_file())
            self.assertTrue(Path(str(out_p) + ".json").is_file())
            self.assertTrue(Path(str(out_p) + ".sha256").is_file())
            rb = w2p.verify_w2_sidecar_readback(out_p)
            self.assertEqual(rb["status"], "PASS")

            # 1-bit tamper must fail readback SHA-256 verification
            bad = bytearray(out_p.read_bytes())
            bad[123] ^= 0x01
            out_p.write_bytes(bytes(bad))
            with self.assertRaises(ValueError):
                w2p.verify_w2_sidecar_readback(out_p)

            # CLI --help & --dry-run
            r_h = subprocess.run([sys.executable, str(THIS_DIR / "pack_lmhead_w2_fwht128_sidecar.py"), "--help"], capture_output=True, text=True, check=False)
            self.assertEqual(r_h.returncode, 0, r_h.stderr)
            r_d = subprocess.run([sys.executable, str(THIS_DIR / "pack_lmhead_w2_fwht128_sidecar.py"), "--dry-run"], capture_output=True, text=True, check=False)
            self.assertEqual(r_d.returncode, 0, r_d.stderr)
            dry = json.loads(r_d.stdout)
            self.assertEqual(dry["total_bytes"], 127_636_480)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_live_real_v5a_q4rm_pack_and_100pct_golden_greedy_match(self) -> None:
        q4rm_env = os.environ.get("HARMONY_V5A_Q4RM", "").strip()
        gold_env = os.environ.get("HARMONY_GOLDEN_DIR", "").strip()
        if not q4rm_env or not gold_env:
            self.skipTest("Set HARMONY_V5A_Q4RM and HARMONY_GOLDEN_DIR to run live real-trunk readback test")
        q4rm_p = Path(q4rm_env)
        gold_d = Path(gold_env)
        if not (q4rm_p.is_file() and gold_d.is_dir()):
            self.skipTest("HARMONY_V5A_Q4RM or HARMONY_GOLDEN_DIR path not found")

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tmp = Path(tempfile.mkdtemp(prefix="w2_lmhead_real_v5a_"))
        try:
            out_q4sc = tmp / "lm_head_2bit_fwht128.q4sc"
            entry = w2p.pack_lmhead_w2_from_q4rm(q4rm_p, out_q4sc, device=dev, chunk_rows=8192)
            rb = w2p.verify_w2_sidecar_readback(out_q4sc)

            self.assertEqual(rb["status"], "PASS")
            self.assertEqual(rb["bytes"], 127_636_480)
            self.assertAlmostEqual(rb["mib"], 121.724, places=3)
            self.assertEqual(rb["scale_audit"]["nan_or_inf"], 0)
            self.assertEqual(rb["scale_audit"]["subnormal"], 0)
            self.assertEqual(rb["scale_audit"]["zero"], 0)
            self.assertGreater(entry["sqnr_db"], 9.0)

            # Load real W6_G64 exact logits for all 28 real captured golden hidden states
            descs = lm_v4.read_lm_head_descriptors(q4rm_p)
            d2 = descs[2]
            apply_sign = bool((d2["flags"] & 0x80) != 0)
            w_rot64_f16 = lm_v4.load_real_lm_head_w_rot(q4rm_p, d2)
            gx, _, _ = lm_v4.load_real_golden_hiddens(gold_d)  # [28, 2048]
            x_rot64 = torch.from_numpy(lm_v4.apply_fwht64_np(gx, apply_sign=apply_sign)).to(device=dev, dtype=torch.float32)

            v_rows = w_rot64_f16.shape[0]
            exact_logits = np.empty((gx.shape[0], v_rows), dtype=np.float32)
            for r0 in range(0, v_rows, 16384):
                r1 = min(r0 + 16384, v_rows)
                wc = torch.from_numpy(w_rot64_f16[r0:r1]).to(device=dev, dtype=torch.float32)
                exact_logits[:, r0:r1] = (x_rot64 @ wc.T).cpu().numpy()

            exact_top1 = np.argmax(exact_logits, axis=1)
            exact_top16 = np.argsort(exact_logits, axis=1)[:, -16:]

            # Score all 28 real hidden states DIRECTLY through packed TILE128 uint8 V6_vlutvvb simulator!
            raw_q4sc = out_q4sc.read_bytes()
            vlut_scores = w2p.score_w2_tile128_vlut_ref(raw_q4sc, v_rows, 2048, gx, device=dev, tile_chunk=128)

            # Evaluate M in {64, 128, 256, 512}
            stats = {}
            for tm in (64, 128, 256, 512):
                cand_idx = np.argpartition(vlut_scores, -tm, axis=1)[:, -tm:]
                cand_ez = np.take_along_axis(exact_logits, cand_idx, axis=1)
                pred_top1 = cand_idx[np.arange(gx.shape[0]), np.argmax(cand_ez, axis=1)]
                g1_pct = float(np.mean(pred_top1 == exact_top1) * 100.0)
                r16_pct = float(
                    np.mean([
                        sum(1 for t in exact_top16[r].tolist() if t in set(cand_idx[r].tolist())) / 16.0
                        for r in range(gx.shape[0])
                    ]) * 100.0
                )
                stats[tm] = (g1_pct, r16_pct)

            print(
                f"\n[REAL V5-A PACKED W2_FWHT128 V6_vlutvvb READBACK] "
                f"bytes={rb['bytes']:,} ({rb['mib']:.3f} MiB), sqnr={entry['sqnr_db']:.3f} dB, "
                f"sha256={rb['sha256'][:16]}... | golden_all28 (N=28) uint8-LUT g1/r16: "
                + ", ".join(f"M={m}: {g1:.1f}%/{r16:.1f}%" for m, (g1, r16) in stats.items()),
                flush=True,
            )
            self.assertEqual(stats[512][0], 100.0, f"Expected 100.0% greedy match at M=512, got {stats[512]}")
            self.assertEqual(stats[512][1], 100.0, f"Expected 100.0% top-16 recall at M=512, got {stats[512]}")
            self.assertEqual(stats[256][0], 100.0, f"Expected 100.0% greedy match at M=256, got {stats[256]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
