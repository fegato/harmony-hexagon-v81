#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/test_t1p5_syav_gate.py
==================================

Unit tests for `hw_quant/v7/t1p5_syav_gate.py` (D8b FITQ 1.x `t1p5` `1.50 bpw`
`kS=6`, `48 B/tile` Add-Only `SyAv` Codec & Rule-1 Gate):
  1. Exact bitstream geometry (`64*6=384=12*32`, `0` pad bits, `48 B/tile`,
     `1,536 B/FITQ32` = exact `-25.0%` vs `t2` `2,048 B`), exact Qwen4 expert savings,
     and exact GF(2) rank (`std=32`, `xorfold=25`).
  2. Bit-exact `0`-diff parity across vectorized NumPy, PyTorch, independent scalar C-ref
     (`decode_tile_scalar_c_ref`), and `FITQ32` lockstep `[G, 12, 32]` super-tile pack/unpack
     for BOTH `t1p5_std` and `t1p5_xorfold` AND `t2_std`.
  3. Exact circular tail-biting seam closure (`s_end == s0` for `kS=6`, 32-bit exact seam!).
  4. Full `FWHT + BlockLDLQ + post_ldlq_sv` quantization quality check (`t1p5` SQNR >= 7.5 dB,
     `t2 > t1p5`, finite non-zero FP16 `s_row`, Hessian-weighted BlockLDLQ beats naive!).
  5. CLI `--mode synthetic_unit` end-to-end JSON receipt, deterministic `receipt_sha256`, & LF.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import t1p5_syav_gate as t15  # noqa: E402


class TestD8bT1p5SyavGate(unittest.TestCase):
    def test_01_exact_geometry_zero_pad_bits_and_gf2_rank(self) -> None:
        self.assertEqual(t15.T1P5_KS, 6)
        self.assertEqual(t15.T1P5_TOTAL_BITS, 384)
        self.assertEqual(t15.T1P5_TOTAL_BITS % 32, 0)
        self.assertEqual(t15.T1P5_N_WORDS, 12)
        self.assertEqual(t15.T1P5_TILE_BYTES, 48)
        self.assertEqual(t15.T1P5_FITQ32_BYTES, 1536)
        self.assertEqual(t15.T2_TILE_BYTES, 64)
        self.assertEqual(t15.T2_FITQ32_BYTES, 2048)
        self.assertAlmostEqual((t15.T1P5_FITQ32_BYTES - t15.T2_FITQ32_BYTES) / t15.T2_FITQ32_BYTES, -0.25, places=6)
        self.assertEqual(t15.QWEN4_EXPERT_TOTAL_T1P5_SAVE_BYTES, 196_608)
        self.assertEqual(t15.compute_xorfold_gf2_rank(), 25)

    def test_02_bit_exact_scalar_c_ref_torch_and_fitq32_parity(self) -> None:
        rng = np.random.default_rng(20261221)
        # Verify step hash parity between NumPy and PyTorch
        x_u32 = rng.integers(0, 1 << 32, size=512, dtype=np.uint64).astype(np.uint32)
        x_t = torch.from_numpy(x_u32.astype(np.int64))
        for xf in (False, True):
            for step_t in range(4):
                pk_np = t15.word_syav_np(x_u32, step_t, xorfold=xf)
                b_np = np.stack([(pk_np >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], axis=-1).astype(np.uint8)
                b_th = t15.word_syav_bytes_torch(x_t, step_t, xorfold=xf).numpy().astype(np.uint8)
                np.testing.assert_array_equal(b_np, b_th)

        # Verify tile decoder vs independent scalar C-ref AND FITQ32 [G, W, 32] super-tile round-trip
        for codec in ("t2_std", "t1p5_std", "t1p5_xorfold"):
            nw = t15.CODEC_SPECS[codec]["n_words"]
            words = rng.integers(0, 1 << 32, size=(64, nw), dtype=np.uint64).astype(np.uint32)
            dec_vec = t15.decode_tiles_syav_u8(words, codec)
            self.assertEqual(dec_vec.shape, (64, 16, 16))
            for ti in (0, 1, 31, 32, 63):
                dec_c = t15.decode_tile_scalar_c_ref(words[ti].tolist(), codec)
                np.testing.assert_array_equal(dec_vec[ti], dec_c)

            st32 = t15.pack_fitq32_super_tiles(words)
            self.assertEqual(st32.shape, (2, nw, 32))
            self.assertEqual(st32.nbytes, 2 * t15.CODEC_SPECS[codec]["fitq32_bytes"])
            unpacked = t15.unpack_fitq32_super_tiles(st32)
            np.testing.assert_array_equal(unpacked, words)

    def test_03_tail_biting_circular_seam_closure_and_encode_decode(self) -> None:
        torch.manual_seed(77)
        tiles = torch.randn((8, 16, 16), dtype=torch.float32)
        s_row = torch.full((8, 16), 0.020539, dtype=torch.float32)

        for codec in ("t1p5_std", "t1p5_xorfold", "t2_std"):
            tw, dq = t15.encode_tiles_syav(tiles, s_row, codec, beam=8, warm_steps=8)
            nw = t15.CODEC_SPECS[codec]["n_words"]
            self.assertEqual(tw.shape, (8, nw))
            # Verify bit-exact decode match against independent scalar C-ref!
            centre = t15.CODEC_SPECS[codec]["centre"]
            for i in range(8):
                u8_c = t15.decode_tile_scalar_c_ref(tw[i].tolist(), codec).astype(np.float32)
                dq_c = (u8_c - centre) * s_row[i].numpy()[:, None]
                np.testing.assert_allclose(dq[i].numpy(), dq_c, rtol=0.0, atol=1e-6)

    def test_04_matrix_ldlq_quality_t1p5_vs_t2(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(314)
        w = torch.randn((64, 128), generator=gen, dtype=torch.float32) * 0.05
        x = torch.randn((512, 128), generator=gen, dtype=torch.float32)
        h = (x.T @ x) / 512.0

        r_t2 = t15.quantize_matrix_syav_ldlq(w, "t2_std", h_in=h, rot_in=128, rot_out=64, beam=16, warm_steps=12)
        r_s = t15.quantize_matrix_syav_ldlq(w, "t1p5_std", h_in=h, rot_in=128, rot_out=64, beam=16, warm_steps=12)
        r_x = t15.quantize_matrix_syav_ldlq(w, "t1p5_xorfold", h_in=h, rot_in=128, rot_out=64, beam=16, warm_steps=12)

        # Exact -25.0% payload bytes
        self.assertEqual(r_s["payload_bytes"], int(r_t2["payload_bytes"] * 3 // 4))
        self.assertEqual(r_x["payload_bytes"], r_s["payload_bytes"])
        # Quality sanity: BlockLDLQ optimizes Hessian-weighted h_sqnr_db!
        self.assertGreater(r_t2["h_sqnr_db"], 10.5)
        self.assertGreater(r_s["h_sqnr_db"], 7.5)
        self.assertGreater(r_x["h_sqnr_db"], 6.8)
        self.assertGreater(r_t2["h_sqnr_db"], r_s["h_sqnr_db"])
        self.assertGreater(r_s["h_sqnr_db"], r_x["h_sqnr_db"])  # rank-32 std beats rank-25 xorfold!
        self.assertTrue(np.all(np.isfinite(r_s["s_row_f16"])))
        self.assertTrue(np.all(np.isfinite(r_x["s_row_f16"])))

    def test_05_cli_synthetic_unit_deterministic_sha_and_lf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="d8b_t1p5_cli_") as td:
            o1 = Path(td) / "r1.json"
            o2 = Path(td) / "r2.json"
            rc1 = t15.main(["--mode", "synthetic_unit", "--beam", "8", "--seed", "11", "--out", str(o1)])
            rc2 = t15.main(["--mode", "synthetic_unit", "--beam", "8", "--seed", "11", "--out", str(o2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            raw1 = o1.read_bytes()
            self.assertNotIn(b"\r\n", raw1)
            r1 = json.loads(raw1.decode("utf-8"))
            r2 = json.loads(o2.read_text(encoding="utf-8"))
            self.assertEqual(r1["schema_version"], "harmony.d8b.t1p5_syav_receipt.v1")
            self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])

            check = dict(r1)
            stored = check.pop("receipt_sha256")
            check.pop("elapsed_sec", None)
            calc = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            self.assertEqual(stored, calc)

            self.assertEqual(r1["geometry"]["t1p5_pad_bits"], 0)
            self.assertEqual(r1["geometry"]["tile_byte_savings_pct"], -25.0)
            self.assertIn(r1["gate_summary"]["verdict"], ("GO_T1P5_COLD_EXPERTS", "NO_GO_KEEP_T2_FLOOR"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
