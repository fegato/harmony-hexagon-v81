#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Self-contained unit tests for hw_quant/vision/audit_vision_q4v_ceiling.py (NumPy-only CI safe)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

import audit_vision_q4v_ceiling as aud  # noqa: E402


def _pack_q8_0(mat_f32: np.ndarray) -> bytes:
    """Pack [N, K] float32 matrix into Q4_VDT_Q8_0 (34 B/block of 32, zero-padded tail)."""
    n_rows, k = mat_f32.shape
    nb = (k + 31) // 32
    k_pad = nb * 32
    padded = np.zeros((n_rows, k_pad), dtype=np.float32)
    padded[:, :k] = mat_f32
    blks = padded.reshape(n_rows, nb, 32)
    amax = np.max(np.abs(blks), axis=2)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    safe = np.where(d_f32 > 0.0, d_f32, 1.0)
    qs = np.clip(np.rint(blks / safe[:, :, None]), -127, 127).astype(np.int8)
    qs = np.where(d_f32[:, :, None] > 0.0, qs, np.int8(0))
    out = np.empty((n_rows, nb, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()


class TestAuditVisionQ4VCeiling(unittest.TestCase):
    def test_chunk_plans_cover_exact_k_dims(self) -> None:
        # Qwen4 ViT exact inner dimensions: 1152 (QKV/PROJ/FC1), 4304 (FC2), 4608 (merger)
        for k_full in (1152, 4304, 4608):
            for mode in ("cur_576_512", "w8a8_512_640", "w8a8_1024", "w8a8_256"):
                plan = aud.make_chunk_plan(k_full, mode)
                self.assertGreater(len(plan), 0)
                cur = 0
                align = 64 if mode == "cur_576_512" else 128
                for k0, kv, kc in plan:
                    self.assertEqual(k0, cur)
                    self.assertGreater(kv, 0)
                    self.assertLessEqual(kv, kc)
                    self.assertEqual(kc % align, 0)
                    cur += kv
                self.assertEqual(cur, k_full)

    def test_q8_0_roundtrip_and_fc2_tail_zero_pad(self) -> None:
        rng = np.random.default_rng(42)
        # K=4304 = 134*32 + 16 (exact FC2 non-32-aligned inner dimension)
        w = rng.normal(0.0, 0.04, size=(8, 4304)).astype(np.float32)
        raw = _pack_q8_0(w)
        d_np, qs_np = aud.q8_0_raw_to_blocks(raw, 8, 4304)
        self.assertEqual(d_np.shape, (8, 135))
        self.assertEqual(qs_np.shape, (8, 135, 32))
        self.assertTrue(np.all(qs_np[:, 134, 16:] == 0))
        w_deq = (d_np[:, :, None] * qs_np.astype(np.float32)).reshape(8, -1)[:, :4304]
        self.assertGreater(aud.sqnr_db(w, w_deq), 43.0)

    def test_w8a16_beats_w8a8_under_real_vit_outlier_crest(self) -> None:
        """Reproduces Rule-1 real-data finding: under 100x+ FC2 activation spikes,
        W8A16 maintains >= 35 dB SQNR while W8A8 collapses."""
        rng = np.random.default_rng(1234)
        m, n, k = 32, 64, 512
        w = rng.normal(0.0, 0.05, size=(n, k)).astype(np.float32)
        b = rng.normal(0.0, 0.01, size=(n,)).astype(np.float32)
        x = rng.normal(0.0, 1.0, size=(m, k)).astype(np.float32)
        # Inject Qwen4 ViT FC2-like outlier channel (crest ~ 200x)
        x[:, 17] = 200.0
        raw = _pack_q8_0(w)
        d_np, qs_np = aud.q8_0_raw_to_blocks(raw, n, k)
        ref = x @ w.T + b[None, :]
        y_w8a16 = aud.sim_hmx_linear_np(x, d_np, qs_np, b, k, "cur_576_512", 16)
        y_w8a8 = aud.sim_hmx_linear_np(x, d_np, qs_np, b, k, "w8a8_512_640", 8)
        m16 = aud.eval_metrics(ref, y_w8a16)
        m8 = aud.eval_metrics(ref, y_w8a8)
        self.assertGreater(m16["sqnr_db"], 34.0)
        self.assertGreater(m16["flat_cos"], 0.9998)
        self.assertGreater(m16["sqnr_db"] - m8["sqnr_db"], 8.0)

    def test_numpy_and_torch_sim_parity_when_torch_present(self) -> None:
        if aud.torch is None:
            self.skipTest("torch not installed")
        rng = np.random.default_rng(7)
        m, n, k = 16, 32, 1152
        w = rng.normal(0.0, 0.04, size=(n, k)).astype(np.float32)
        b = rng.normal(0.0, 0.02, size=(n,)).astype(np.float32)
        x = rng.normal(0.0, 0.8, size=(m, k)).astype(np.float32)
        raw = _pack_q8_0(w)
        d_np, qs_np = aud.q8_0_raw_to_blocks(raw, n, k)
        y_np = aud.sim_hmx_linear_np(x, d_np, qs_np, b, k, "cur_576_512", 16)
        y_th = aud.sim_hmx_linear_torch(
            aud.torch.from_numpy(x),
            aud.torch.from_numpy(d_np),
            aud.torch.from_numpy(qs_np),
            aud.torch.from_numpy(b),
            k,
            "cur_576_512",
            16,
        ).numpy()
        self.assertLess(float(np.max(np.abs(y_np - y_th))), 1e-4)

    def test_synthetic_arabic_document_shapes(self) -> None:
        img_2l = aud.make_synthetic_arabic_document(640, 224, dense=False)
        img_dn = aud.make_synthetic_arabic_document(512, 768, dense=True)
        self.assertEqual(img_2l.shape, (224, 640, 3))
        self.assertEqual(img_dn.shape, (768, 512, 3))
        self.assertEqual(img_2l.dtype, np.uint8)
        self.assertGreater(float(img_dn.std()), 5.0)


if __name__ == "__main__":
    unittest.main()
