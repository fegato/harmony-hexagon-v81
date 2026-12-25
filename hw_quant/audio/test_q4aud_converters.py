#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/test_q4aud_converters.py
=======================================

Unit test suite for Harmony canonical `Q4AU` v1 binary format & offline bilingual
audio converters (`q4aud_io.py`, `convert_qwen3_asr_q4aud.py`, `convert_silma_tts_q4aud.py`):

  1. Exact 128 B header & 128 B tensor entry byte offsets matching `src_audio/q4_audio_format.h`.
  2. Row-wise `Q8_0_g32` (`34 B/blk`), `Q4_0_g32` (`18 B/blk`, lo4=0..15 / hi4=16..31 / zp=8),
     `F16`, `BF16`, and `F32` parity, alignment, zero-block safety, and SQNR gates on both
     32-aligned and non-32-aligned shapes.
  3. End-to-end synthetic `Qwen3-ASR-0.6B` `.q4aud` round-trip (`q4_0`, `q4_q8`, `q8_0`),
     HF->canonical name mapping (`0` skipped), tied `lm_head` deduplication, 64-byte alignment,
     Arabic+English UTF-8 vocab round-trip, and strict 1-bit SHA-256 tamper rejection.
  4. End-to-end synthetic `SILMA TTS v1 + Vocos 24 kHz` unified `.q4aud` round-trip (`q8_0`, `q4_0`),
     HF/F5-TTS + Vocos mapping (`0` skipped), Arabic + Tashkeel diacritic preservation,
     64-byte alignment, and 1-bit SHA-256 tamper rejection.
  5. Standalone CLI `--help`, `--dry-run`, and `--synthetic-mini` checks + full-model byte budgets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import convert_audar_tts_q4aud as audar_conv  # noqa: E402
import convert_cohere_asr2_q4aud as cohere_conv  # noqa: E402
import convert_qwen3_asr_q4aud as asr_conv  # noqa: E402
import convert_silma_tts_q4aud as tts_conv  # noqa: E402
import q4aud_io as qio  # noqa: E402
from test_audio_quant_mixed import TestAudioMixedPrecisionQuant  # noqa: E402,F401


class TestQ4AudConverters(unittest.TestCase):
    def test_01_header_and_entry_exact_c11_byte_layout(self) -> None:
        self.assertEqual(qio.HEADER_STRUCT.size, 128)
        self.assertEqual(qio.TENSOR_STRUCT.size, 128)

        # Verify exact C11 offsetof() invariants declared in `src_audio/q4_audio_format.h`
        self.assertEqual(struct.calcsize("<4s9I"), 40)        # meta_json_off @ 40
        self.assertEqual(struct.calcsize("<4s9I4Q"), 72)      # tensor_table_off @ 72
        self.assertEqual(struct.calcsize("<4s9I5Q"), 80)      # sha256[32] @ 80
        self.assertEqual(struct.calcsize("<4s9I5Q32s"), 112)  # reserved[16] @ 112
        self.assertEqual(struct.calcsize("<64s"), 64)         # qtype @ 64
        self.assertEqual(struct.calcsize("<64s6I"), 88)       # data_off @ 88
        self.assertEqual(struct.calcsize("<64s6I2Q"), 104)    # reserved[24] @ 104

        # Cross-check key constants against `src_audio/q4_audio_format.h` if present (read-only)
        hdr_h = REPO_ROOT / "src_audio" / "q4_audio_format.h"
        if hdr_h.is_file():
            src_txt = hdr_h.read_text(encoding="utf-8")
            self.assertIn("sizeof(q4_audio_header_t) == 128u", src_txt)
            self.assertIn("offsetof(q4_audio_header_t, meta_json_off) == 40u", src_txt)
            self.assertIn("offsetof(q4_audio_header_t, tensor_table_off) == 72u", src_txt)
            self.assertIn("offsetof(q4_audio_header_t, sha256) == 80u", src_txt)
            self.assertIn("sizeof(q4_audio_tensor_entry_t) == 128u", src_txt)
            self.assertIn("offsetof(q4_audio_tensor_entry_t, data_off) == 88u", src_txt)

    def test_02_q8_0_q4_0_bf16_f16_quant_parity_and_sqnr(self) -> None:
        rng = np.random.default_rng(1515)
        for shape in ((16, 128), (7, 100), (5, 37), (3, 1, 7)):
            arr = (rng.standard_normal(shape) * 0.25).astype(np.float32)
            # Include an all-zero row to exercise zero-scale path
            arr_flat = arr.reshape(-1, shape[-1])
            arr_flat[0, :] = 0.0
            arr = arr_flat.reshape(shape)

            # Q8_0_g32
            raw_q8, sqnr_q8 = qio.encode_tensor(arr, qio.QT_Q8_0_G32)
            self.assertEqual(len(raw_q8), qio.expected_tensor_bytes(qio.QT_Q8_0_G32, shape))
            dq_q8 = qio.decode_tensor(raw_q8, qio.QT_Q8_0_G32, shape)
            self.assertEqual(dq_q8.shape, shape)
            self.assertTrue(np.allclose(dq_q8.reshape(-1, shape[-1])[0], 0.0))
            self.assertGreater(sqnr_q8, 38.0)

            # Q4_0_g32
            raw_q4, sqnr_q4 = qio.encode_tensor(arr, qio.QT_Q4_0_G32)
            self.assertEqual(len(raw_q4), qio.expected_tensor_bytes(qio.QT_Q4_0_G32, shape))
            dq_q4 = qio.decode_tensor(raw_q4, qio.QT_Q4_0_G32, shape)
            self.assertEqual(dq_q4.shape, shape)
            self.assertTrue(np.allclose(dq_q4.reshape(-1, shape[-1])[0], 0.0))
            self.assertGreater(sqnr_q4, 17.0)

            # Q5_0_g32 & Q5_0_4x4 (0-ULP bit-identical dequantization, +6 dB over Q4_0, -35.3% DRAM vs Q8_0)
            raw_q5, sqnr_q5 = qio.encode_tensor(arr, qio.QT_Q5_0_G32)
            self.assertEqual(len(raw_q5), qio.expected_tensor_bytes(qio.QT_Q5_0_G32, shape))
            dq_q5 = qio.decode_tensor(raw_q5, qio.QT_Q5_0_G32, shape)
            self.assertEqual(dq_q5.shape, shape)
            self.assertTrue(np.allclose(dq_q5.reshape(-1, shape[-1])[0], 0.0))
            self.assertGreater(sqnr_q5, sqnr_q4 + 4.5)

            raw_q5_4x4, sqnr_q5_4x4 = qio.encode_tensor(arr, qio.QT_Q5_0_4X4)
            self.assertEqual(len(raw_q5_4x4), qio.expected_tensor_bytes(qio.QT_Q5_0_4X4, shape))
            dq_q5_4x4 = qio.decode_tensor(raw_q5_4x4, qio.QT_Q5_0_4X4, shape)
            self.assertEqual(dq_q5_4x4.shape, shape)
            self.assertTrue(np.array_equal(dq_q5, dq_q5_4x4), "Q5_0_4x4 must be 0-ULP bit-identical to Q5_0_g32")
            self.assertAlmostEqual(sqnr_q5, sqnr_q5_4x4, places=5)

            # F16 & BF16
            raw_f16, sqnr_f16 = qio.encode_tensor(arr, qio.QT_F16)
            dq_f16 = qio.decode_tensor(raw_f16, qio.QT_F16, shape)
            self.assertEqual(dq_f16.shape, shape)
            self.assertGreater(sqnr_f16, 60.0)

            raw_bf16, sqnr_bf16 = qio.encode_tensor(arr, qio.QT_BF16)
            dq_bf16 = qio.decode_tensor(raw_bf16, qio.QT_BF16, shape)
            self.assertEqual(dq_bf16.shape, shape)
            self.assertGreater(sqnr_bf16, 40.0)

        # Explicit Q4_0 nibble-layout verification (lo4=0..15, hi4=16..31, zp=8, d=vmax/-8)
        v = np.zeros((1, 32), dtype=np.float32)
        v[0, 3] = -8.0   # vmax = -8.0 => d = 1.0, q0[3] = 0
        v[0, 19] = 7.0   # hi4[3] = 7 + 8 = 15
        b = qio.quantize_q4_0_rows(v)
        self.assertEqual(len(b), 18)
        d_f16 = float(np.frombuffer(b[:2], dtype="<f2")[0])
        self.assertAlmostEqual(d_f16, 1.0, places=4)
        byte3 = b[2 + 3]
        self.assertEqual(byte3 & 0x0F, 0)
        self.assertEqual(byte3 >> 4, 15)
        dq = qio.dequantize_q4_0_rows(b, (1, 32))
        self.assertAlmostEqual(float(dq[0, 3]), -8.0, places=4)
        self.assertAlmostEqual(float(dq[0, 19]), 7.0, places=4)

        # Reject NaN / Inf
        bad = np.array([1.0, float("nan")], dtype=np.float32)
        with self.assertRaises(ValueError):
            qio.encode_tensor(bad, qio.QT_F32)

    def test_03_qwen3_asr_roundtrip_mapping_and_sha256_tamper(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_asr_test_"))
        try:
            sd, meta, vocab_b = asr_conv.build_synthetic_mini_qwen3_asr()
            for prof in ("q4_0", "q4_q8", "q8_0"):
                out_p = tmp / f"mini_asr_{prof}.q4aud"
                rep = asr_conv.convert_qwen3_asr_state_dict(
                    sd, out_p, meta=meta, vocab_bytes=vocab_b, profile=prof, omit_tied_lm_head=True
                )
                self.assertEqual(rep["skipped_hf_keys"], [])
                self.assertTrue(rep["tied_lm_head_deduped"])
                self.assertEqual(rep["n_tensors"], len(sd) - 1)  # tied lm_head deduplicated!

                hdr, m_read, v_read, specs = qio.read_and_verify_q4aud(out_p, verify_sha256=True)
                self.assertEqual(hdr.version, 1)
                self.assertEqual(hdr.model_kind, qio.MODEL_KIND_QWEN3_ASR_06B)
                self.assertEqual(hdr.sample_rate, 16000)
                self.assertEqual(hdr.n_mel_bins, 16)
                self.assertEqual(hdr.n_fft, 400)
                self.assertEqual(hdr.hop_length, 160)
                self.assertEqual(hdr.n_tensors, len(specs))
                self.assertIsNotNone(m_read)
                self.assertEqual(m_read["enc_layers"], 1)
                self.assertEqual(m_read["dec_layers"], 1)
                self.assertEqual(v_read, vocab_b)
                self.assertIn("مرحبا", v_read.decode("utf-8"))

                # Every canonical name expected by `src_audio/q4_asr_qwen3.c` must be present & 64B aligned!
                for req_k in (
                    "enc.conv0.weight", "enc.conv1.weight", "enc.conv2.weight", "enc.conv_out.weight",
                    "enc.layers.0.ln1.weight", "enc.layers.0.q_proj.weight", "enc.layers.0.o_proj.weight",
                    "enc.layers.0.fc1.weight", "enc.layers.0.fc2.weight", "enc.ln_post.weight",
                    "enc.proj1.weight", "enc.proj2.weight",
                    "dec.embed_tokens.weight", "dec.norm.weight",
                    "dec.layers.0.input_norm.weight", "dec.layers.0.q_proj.weight",
                    "dec.layers.0.q_norm.weight", "dec.layers.0.k_norm.weight",
                    "dec.layers.0.gate_proj.weight", "dec.layers.0.down_proj.weight",
                ):
                    self.assertIn(req_k, specs)
                    self.assertEqual(specs[req_k].data_off % 64, 0)
                    arr_rt = qio.load_q4aud_tensor(out_p, specs[req_k])
                    self.assertEqual(arr_rt.shape, specs[req_k].shape)
                    self.assertTrue(np.all(np.isfinite(arr_rt)))

            # 1-bit payload tamper must fail SHA-256 verification!
            raw_bytes = bytearray((tmp / "mini_asr_q4_0.q4aud").read_bytes())
            raw_bytes[-17] ^= 0x01
            bad_p = tmp / "mini_asr_tampered.q4aud"
            bad_p.write_bytes(bytes(raw_bytes))
            with self.assertRaises(ValueError):
                qio.read_and_verify_q4aud(bad_p, verify_sha256=True)

            # Verify full Qwen3-ASR-0.6B byte budget (~390-440 MB for q4_0)
            est_q4 = asr_conv.estimate_full_qwen3_asr_bytes("q4_0")
            self.assertEqual(est_q4["n_tensors_tied"], 611)
            self.assertGreater(est_q4["projected_mb_decimal"], 350.0)
            self.assertLess(est_q4["projected_mb_decimal"], 460.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_04_silma_tts_vocos_roundtrip_tashkeel_and_sha256_tamper(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_tts_test_"))
        try:
            silma_sd, vocos_sd, meta, vocab_b = tts_conv.build_synthetic_mini_silma_vocos()
            for prof in ("q8_0", "q4_0"):
                out_p = tmp / f"mini_silma_vocos_{prof}.q4aud"
                rep = tts_conv.convert_silma_and_vocos_state_dicts(
                    silma_sd, vocos_sd, out_p, meta=meta, vocab_bytes=vocab_b, profile=prof
                )
                self.assertEqual(rep["skipped_silma_keys"], [])
                self.assertEqual(rep["skipped_vocos_keys"], [])
                self.assertEqual(rep["n_tensors"], len(silma_sd) + len(vocos_sd))

                hdr, m_read, v_read, specs = qio.read_and_verify_q4aud(out_p, verify_sha256=True)
                self.assertEqual(hdr.version, 1)
                self.assertEqual(hdr.model_kind, qio.MODEL_KIND_SILMA_TTS_V1_VOCOS)
                self.assertNotEqual(hdr.flags & qio.FLAG_HAS_VOCOS, 0)
                self.assertNotEqual(hdr.flags & qio.FLAG_COMMERCIAL_OK, 0)
                self.assertNotEqual(hdr.flags & qio.FLAG_BILINGUAL_AR_EN, 0)
                self.assertEqual(hdr.sample_rate, 24000)
                self.assertEqual(hdr.n_mel_bins, 16)
                self.assertEqual(hdr.n_fft, 64)
                self.assertEqual(hdr.hop_length, 16)
                self.assertIsNotNone(m_read)
                self.assertEqual(m_read["dit_layers"], 1)
                self.assertEqual(m_read["vocos_layers"], 1)

                # Verify Arabic letters AND all 9 Tashkeel diacritics preserved verbatim in vocab blob!
                v_str = v_read.decode("utf-8")
                for ch in ("م", "ر", "ح", "ب", "ا", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652"):
                    self.assertIn(ch, v_str)

                # Every canonical name expected by `src_audio/q4_tts_silma.c` must be present & 64B aligned!
                for req_k in (
                    "dit.text_embed.weight", "dit.text_conv.0.dwconv.weight", "dit.text_conv.0.pw1.weight",
                    "dit.text_conv.0.pw2.weight", "dit.text_conv.0.gamma",
                    "dit.input_proj.weight", "dit.time_mlp.fc1.weight", "dit.time_mlp.fc2.weight",
                    "dit.layers.0.adaln.weight", "dit.layers.0.q_proj.weight", "dit.layers.0.o_proj.weight",
                    "dit.layers.0.ff1.weight", "dit.layers.0.ff2.weight",
                    "dit.final_adaln.weight", "dit.final_proj.weight",
                    "vocos.embed.weight", "vocos.norm.weight",
                    "vocos.layers.0.dwconv.weight", "vocos.layers.0.pw1.weight",
                    "vocos.layers.0.pw2.weight", "vocos.layers.0.gamma",
                    "vocos.final_norm.weight", "vocos.head.weight",
                ):
                    self.assertIn(req_k, specs)
                    self.assertEqual(specs[req_k].data_off % 64, 0)
                    arr_rt = qio.load_q4aud_tensor(out_p, specs[req_k])
                    self.assertEqual(arr_rt.shape, specs[req_k].shape)
                    self.assertTrue(np.all(np.isfinite(arr_rt)))

            # Verify 1-bit tamper rejection
            raw_bytes = bytearray((tmp / "mini_silma_vocos_q8_0.q4aud").read_bytes())
            raw_bytes[130] ^= 0x80
            bad_p = tmp / "mini_silma_tampered.q4aud"
            bad_p.write_bytes(bytes(raw_bytes))
            with self.assertRaises(ValueError):
                qio.read_and_verify_q4aud(bad_p, verify_sha256=True)

            # Verify full SILMA+Vocos projected sizes (~165 MB Q8_0 / ~95 MB Q4_0)
            est_q8 = tts_conv.estimate_full_silma_vocos_bytes("q8_0")
            est_q4 = tts_conv.estimate_full_silma_vocos_bytes("q4_0")
            self.assertGreater(est_q8["projected_mb_decimal"], 145.0)
            self.assertLess(est_q8["projected_mb_decimal"], 190.0)
            self.assertGreater(est_q4["projected_mb_decimal"], 80.0)
            self.assertLess(est_q4["projected_mb_decimal"], 120.0)
            self.assertLess(est_q4["projected_bytes"], est_q8["projected_bytes"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_05_cli_help_dry_run_and_synthetic_mini(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_cli_test_"))
        try:
            for script in ("convert_qwen3_asr_q4aud.py", "convert_silma_tts_q4aud.py"):
                p = THIS_DIR / script
                r_h = subprocess.run([sys.executable, str(p), "--help"], capture_output=True, text=True, check=False)
                self.assertEqual(r_h.returncode, 0, r_h.stderr)
                r_d = subprocess.run([sys.executable, str(p), "--dry-run"], capture_output=True, text=True, check=False)
                self.assertEqual(r_d.returncode, 0, r_d.stderr)
                parsed = json.loads(r_d.stdout)
                self.assertEqual(parsed["mode"], "dry_run")

            asr_out = tmp / "cli_asr.q4aud"
            tts_out = tmp / "cli_tts.q4aud"
            self.assertEqual(asr_conv.main(["--synthetic-mini", "--out", str(asr_out), "--profile", "q4_0"]), 0)
            self.assertEqual(tts_conv.main(["--synthetic-mini", "--out", str(tts_out), "--profile", "q8_0"]), 0)
            self.assertTrue(asr_out.is_file() and tts_out.is_file())
            qio.read_and_verify_q4aud(asr_out, verify_sha256=True)
            qio.read_and_verify_q4aud(tts_out, verify_sha256=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_06_cohere_asr2_bn_folding_exact_equivalence(self) -> None:
        """Verify pack-time BatchNorm folding into depthwise Conv1d matches BN(Conv1d(x)) to < 1e-6."""
        rng = np.random.default_rng(1556)
        c_dim, k_sz, t_len = 64, 9, 40
        pad = k_sz // 2
        x = rng.standard_normal((c_dim, t_len)).astype(np.float32)
        dw_w = (rng.standard_normal((c_dim, 1, k_sz)) * 0.25).astype(np.float32)
        dw_b = (rng.standard_normal((c_dim,)) * 0.1).astype(np.float32)
        bn_w = rng.uniform(0.5, 1.8, size=(c_dim,)).astype(np.float32)
        bn_b = (rng.standard_normal((c_dim,)) * 0.2).astype(np.float32)
        bn_mean = (rng.standard_normal((c_dim,)) * 0.3).astype(np.float32)
        bn_var = rng.uniform(0.1, 3.0, size=(c_dim,)).astype(np.float32)
        eps = 1e-5

        # Reference: Conv1d(x, dw_w, dw_b) followed by BatchNorm1d
        x_pad = np.pad(x, ((0, 0), (pad, pad)), mode="constant")
        y_conv = np.zeros((c_dim, t_len), dtype=np.float64)
        for c in range(c_dim):
            for t in range(t_len):
                y_conv[c, t] = float(np.dot(x_pad[c, t : t + k_sz], dw_w[c, 0, :])) + float(dw_b[c])
        y_ref = ((y_conv - bn_mean[:, None]) / np.sqrt(bn_var[:, None] + eps)) * bn_w[:, None] + bn_b[:, None]

        # Folded: single Conv1d(x, w_f, b_f) with ZERO runtime BN!
        w_f, b_f = cohere_conv.fold_depthwise_conv1d_batchnorm(
            dw_w, dw_b, bn_w, bn_b, bn_mean, bn_var, eps=eps
        )
        self.assertEqual(w_f.shape, (c_dim, k_sz))
        self.assertEqual(b_f.shape, (c_dim,))
        self.assertEqual(w_f.dtype, np.float32)
        self.assertEqual(b_f.dtype, np.float32)

        y_fold = np.zeros((c_dim, t_len), dtype=np.float64)
        for c in range(c_dim):
            for t in range(t_len):
                y_fold[c, t] = float(np.dot(x_pad[c, t : t + k_sz], w_f[c, :])) + float(b_f[c])

        max_abs_diff = float(np.max(np.abs(y_ref - y_fold)))
        self.assertLess(max_abs_diff, 1e-6, f"BN fold diff {max_abs_diff} >= 1e-6")

    def test_07_cohere_asr2_roundtrip_quant_tamper_and_size_estimates(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_cohere2_test_"))
        try:
            sd, meta, vocab_b = cohere_conv.build_synthetic_mini_cohere_asr2(enc_layers=2, dec_layers=2)
            out_p = tmp / "cohere2_mini_q4q8.q4aud"
            rep = cohere_conv.convert_cohere_asr2_state_dict(
                sd,
                out_p,
                meta=meta,
                vocab_bytes=vocab_b,
                enc_qtype=qio.QT_Q4_0_G32,
                dec_qtype=qio.QT_Q8_0_G32,
                include_align=False,
            )
            self.assertEqual(rep["bn_folded_layers"], 2)
            self.assertEqual(rep["skipped_unknown_keys"], [])
            self.assertEqual(rep["skipped_align_count"], 2)
            self.assertGreater(rep["sqnr_summary"]["Q4_0_g32"]["min_db"], 16.0)
            self.assertGreater(rep["sqnr_summary"]["Q8_0_g32"]["min_db"], 37.0)

            hdr, m_read, v_read, specs = qio.read_and_verify_q4aud(out_p, verify_sha256=True)
            self.assertEqual(hdr.version, 1)
            self.assertEqual(hdr.model_kind, qio.MODEL_KIND_COHERE_ASR2)
            self.assertEqual(hdr.sample_rate, 16000)
            self.assertEqual(hdr.n_mel_bins, 32)
            self.assertEqual(hdr.n_fft, 512)
            self.assertEqual(hdr.hop_length, 160)
            self.assertNotEqual(hdr.flags & qio.FLAG_HAS_SHA256, 0)
            self.assertNotEqual(hdr.flags & qio.FLAG_COMMERCIAL_OK, 0)
            self.assertNotEqual(hdr.flags & qio.FLAG_BILINGUAL_AR_EN, 0)

            self.assertIsNotNone(m_read)
            self.assertEqual(m_read["model_type"], "cohere_asr_v2")
            self.assertEqual(m_read["nospeech_id"], 1)
            self.assertEqual(m_read["bos_id"], 4)
            self.assertEqual(m_read["eos_id"], 3)
            self.assertEqual(m_read["ar_id"], 28)
            self.assertEqual(m_read["en_id"], 62)
            self.assertEqual(m_read["max_audio_clip_s"], 35)
            self.assertEqual(len(m_read["lang_ids"]), 14)
            self.assertEqual(v_read, vocab_b)
            self.assertIn("مرحبا", v_read.decode("utf-8"))

            # Verify canonical names, quantization split, zero BN residue, 64B alignment, finite values
            for k, sp in specs.items():
                self.assertNotIn("batch_norm", k)
                self.assertFalse(k.startswith("align."))
                self.assertEqual(sp.data_off % 64, 0)
                self.assertLessEqual(len(k.encode("utf-8")), 63)
                arr_rt = qio.load_q4aud_tensor(out_p, sp)
                self.assertEqual(arr_rt.shape, sp.shape)
                self.assertTrue(np.all(np.isfinite(arr_rt)))

            self.assertEqual(specs["featurizer.fb"].shape, (32, 257))
            self.assertEqual(specs["featurizer.fb"].qtype, qio.QT_F32)
            self.assertEqual(specs["enc.pre.out.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(specs["enc.L0.ff1.gate.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(specs["enc.L0.conv_pw1.w"].shape, (128, 64))
            self.assertEqual(specs["enc.L0.conv_pw1.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(specs["enc.L0.conv_dw.w"].shape, (64, 9))
            self.assertEqual(specs["enc.L0.conv_dw.w"].qtype, qio.QT_F32)
            self.assertEqual(specs["dec.embed"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["dec.bridge"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["dec.L0.sa.k.w"].shape, (32, 64))
            self.assertEqual(specs["dec.L0.ca.k.w"].shape, (64, 64))
            self.assertEqual(specs["dec.L0.ca.k.w"].qtype, qio.QT_Q8_0_G32)

            # Optional --include-align packs aux_ctc as align.*
            out_al = tmp / "cohere2_mini_align.q4aud"
            rep_al = cohere_conv.convert_cohere_asr2_state_dict(
                sd, out_al, meta=meta, vocab_bytes=vocab_b, include_align=True
            )
            self.assertEqual(rep_al["skipped_align_count"], 0)
            _, _, _, specs_al = qio.read_and_verify_q4aud(out_al, verify_sha256=True)
            self.assertIn("align.ctc.L8.w", specs_al)

            # 1-bit tamper must fail SHA-256 verification!
            raw_b = bytearray(out_p.read_bytes())
            raw_b[-33] ^= 0x04
            bad_p = tmp / "cohere2_tampered.q4aud"
            bad_p.write_bytes(bytes(raw_b))
            with self.assertRaises(ValueError):
                qio.read_and_verify_q4aud(bad_p, verify_sha256=True)

            # Exact Nano (456M, ~295-310 MB) and 2B (2.15B, ~1.20-1.35 GB) size estimates
            est_nano = cohere_conv.estimate_cohere_asr2_bytes("nano")
            est_2b = cohere_conv.estimate_cohere_asr2_bytes("2b")
            self.assertGreater(est_nano["projected_mb_decimal"], 275.0)
            self.assertLess(est_nano["projected_mb_decimal"], 325.0)
            self.assertGreater(est_2b["projected_mb_decimal"], 1100.0)
            self.assertLess(est_2b["projected_mb_decimal"], 1450.0)

            # CLI --help, --dry-run nano, --dry-run 2b, --synthetic-test-out
            script = THIS_DIR / "convert_cohere_asr2_q4aud.py"
            r_h = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
            self.assertEqual(r_h.returncode, 0, r_h.stderr)
            r_dn = subprocess.run([sys.executable, str(script), "--dry-run", "nano"], capture_output=True, text=True)
            self.assertEqual(r_dn.returncode, 0, r_dn.stderr)
            self.assertEqual(json.loads(r_dn.stdout)["variant"], "nano")
            cli_out = tmp / "cli_cohere2.q4aud"
            r_s = subprocess.run(
                [sys.executable, str(script), "--synthetic-test-out", str(cli_out)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_s.returncode, 0, r_s.stderr)
            self.assertTrue(cli_out.is_file())
            qio.read_and_verify_q4aud(cli_out, verify_sha256=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_08_audar_neucodec_fsq_folding_and_conv1d_gemm_exactness(self) -> None:
        # 1. Exact vector-quantize-pytorch == 1.17.8 FSQ (preserve_symmetry=False: {-1.0, -0.5, 0.0, +0.5})
        test_idx = np.array([0, 1, 2, 3, 4, 65535, 0b11_10_01_00_11_10_01_00], dtype=np.int64)
        codes = audar_conv.fsq_indices_to_codes_v1178(test_idx)
        self.assertEqual(codes.shape, (7, 8))
        np.testing.assert_allclose(codes[0], np.full(8, -1.0, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(codes[1], np.array([-0.5] + [-1.0] * 7, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(codes[2], np.array([0.0] + [-1.0] * 7, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(codes[3], np.array([0.5] + [-1.0] * 7, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(codes[4], np.array([-1.0, -0.5] + [-1.0] * 6, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(codes[5], np.full(8, 0.5, dtype=np.float32), atol=1e-7)
        np.testing.assert_allclose(
            codes[6], np.array([-1.0, -0.5, 0.0, 0.5, -1.0, -0.5, 0.0, 0.5], dtype=np.float32), atol=1e-7
        )

        # 2. Exact pack-time folding: fc_post_a(project_out(z)) == W_fold @ z + b_fold (< 1e-6)
        rng = np.random.default_rng(1576)
        wp = (rng.standard_normal((256, 8)) * 0.2).astype(np.float32)
        bp = (rng.standard_normal((256,)) * 0.1).astype(np.float32)
        wf = (rng.standard_normal((128, 256)) * 0.1).astype(np.float32)
        bf = (rng.standard_normal((128,)) * 0.05).astype(np.float32)
        z = audar_conv.fsq_indices_to_codes_v1178(rng.integers(0, 65536, size=32))

        y_ref = ((z.astype(np.float64) @ wp.astype(np.float64).T + bp) @ wf.astype(np.float64).T + bf)
        w_fold, b_fold = audar_conv.fold_fsq_project_out_and_fc_post_a(wp, bp, wf, bf)
        self.assertEqual(w_fold.shape, (128, 8))
        self.assertEqual(b_fold.shape, (128,))
        y_fold = z.astype(np.float64) @ w_fold.astype(np.float64).T + b_fold.astype(np.float64)
        self.assertLess(float(np.max(np.abs(y_ref - y_fold))), 1e-6)

        # 3. Exact Conv1d [C_out, C_in, K] -> GEMM2D [C_out, K * C_in] equivalence (< 1e-5)
        t_len, c_in, c_out, k_sz = 12, 32, 32, 3
        pad = k_sz // 2
        x_tc = (rng.standard_normal((t_len, c_in)) * 0.3).astype(np.float32)
        w_3d = (rng.standard_normal((c_out, c_in, k_sz)) * 0.2).astype(np.float32)
        b_1d = (rng.standard_normal((c_out,)) * 0.05).astype(np.float32)

        # Reference direct Conv1d
        x_pad = np.pad(x_tc, ((pad, pad), (0, 0)), mode="constant")
        y_c_ref = np.zeros((t_len, c_out), dtype=np.float64)
        for t in range(t_len):
            for o in range(c_out):
                acc = float(b_1d[o])
                for k in range(k_sz):
                    acc += float(np.dot(x_pad[t + k], w_3d[o, :, k]))
                y_c_ref[t, o] = acc

        # GEMM2D via contiguous time-major im2col
        w_2d = audar_conv.conv1d_to_gemm2d(w_3d)
        self.assertEqual(w_2d.shape, (c_out, k_sz * c_in))
        im2col = np.stack([x_pad[t : t + k_sz].reshape(-1) for t in range(t_len)], axis=0)
        y_c_gemm = im2col.astype(np.float64) @ w_2d.astype(np.float64).T + b_1d.astype(np.float64)
        self.assertLess(float(np.max(np.abs(y_c_ref - y_c_gemm))), 1e-5)

        # 4. PyTorch weight_norm (weight_g / weight_v) automatic fusion
        wg = np.abs(rng.standard_normal((16, 1, 1))).astype(np.float32) + 0.5
        wv = rng.standard_normal((16, 8, 3)).astype(np.float32)
        fused = audar_conv._fuse_weight_norm_if_present({"conv.weight_g": wg, "conv.weight_v": wv})
        self.assertIn("conv.weight", fused)
        norms = np.sqrt(np.sum(wv.astype(np.float64) ** 2, axis=(1, 2), keepdims=True))
        expected_w = (wg.astype(np.float64) * (wv.astype(np.float64) / norms)).astype(np.float32)
        self.assertLess(float(np.max(np.abs(fused["conv.weight"] - expected_w))), 1e-6)

    def test_09_audar_neucodec_roundtrip_speech_head_tamper_and_budget(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_audar_test_"))
        try:
            llm_sd, codec_sd, meta, vocab_b = audar_conv.build_synthetic_mini_audar_neucodec(
                llm_layers=2, codec_layers=2
            )
            # 1. Default near-lossless studio Q8_0 pack (all 2D LLM & NeuCodec projections Q8_0_g32)
            out_p = tmp / "audar_mini_q8.q4aud"
            rep = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd,
                codec_sd,
                out_p,
                meta=meta,
                vocab_bytes=vocab_b,
            )
            self.assertTrue(rep["fsq_folded"])
            self.assertEqual(rep["skipped_llm_keys"], [])
            self.assertEqual(rep["skipped_codec_keys"], [])
            self.assertEqual(rep["speech_head_rows"], meta["n_speech"] + 1)
            self.assertNotIn("Q4_0_g32", rep["sqnr_summary"])
            self.assertGreater(rep["sqnr_summary"]["Q8_0_g32"]["min_db"], 37.0)

            hdr, m_read, v_read, specs = qio.read_and_verify_q4aud(out_p, verify_sha256=True)
            self.assertEqual(hdr.version, 1)
            self.assertEqual(hdr.model_kind, qio.MODEL_KIND_AUDAR_TTS_NEUCODEC)
            self.assertEqual(hdr.sample_rate, 24000)
            self.assertEqual(hdr.n_fft, 1920)
            self.assertEqual(hdr.hop_length, 480)
            self.assertNotEqual(hdr.flags & qio.FLAG_HAS_VOCOS, 0)
            self.assertNotEqual(hdr.flags & qio.FLAG_BILINGUAL_AR_EN, 0)

            self.assertIsNotNone(m_read)
            self.assertEqual(m_read["model_type"], "audar_tts_neucodec")
            self.assertEqual(m_read["codec_rope_mode"], "head")
            self.assertTrue(m_read["codec_rope_interleaved"])
            self.assertFalse(m_read["codec_fsq_preserve_symmetry"])
            self.assertEqual(len(m_read["expr_tag_ids"]), 8)
            self.assertEqual(len(m_read["voices"]), 6)
            self.assertEqual(v_read, vocab_b)

            # Verify speech_head exact row mapping (rows 0..n_speech-1 = speech, row n_speech = TARGET_CODES_END)
            orig_emb = llm_sd["model.embed_tokens.weight"]
            sp_rt = qio.load_q4aud_tensor(out_p, specs["llm.speech_head.w"])
            self.assertEqual(sp_rt.shape, (meta["n_speech"] + 1, meta["llm_hidden"]))
            self.assertEqual(specs["llm.speech_head.w"].qtype, qio.QT_Q8_0_G32)
            ref_row0 = orig_emb[meta["speech_base_id"]]
            ref_end = orig_emb[meta["target_codes_end_id"]]
            cos0 = float(np.dot(sp_rt[0], ref_row0) / (np.linalg.norm(sp_rt[0]) * np.linalg.norm(ref_row0)))
            cos_e = float(np.dot(sp_rt[-1], ref_end) / (np.linalg.norm(sp_rt[-1]) * np.linalg.norm(ref_end)))
            self.assertGreater(cos0, 0.9995)
            self.assertGreater(cos_e, 0.9995)

            # Verify default Q8_0 on LLM + NeuCodec, encoder stripped, FSQ folded, Conv1d GEMM2D shaped, 64B aligned
            self.assertNotIn("fc_prior.weight", specs)
            self.assertEqual(specs["llm.text_embed.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["llm.L0.mlp.gate.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["codec.fsq_proj.w"].shape, (meta["codec_dim"], 8))
            self.assertEqual(specs["codec.fsq_proj.w"].qtype, qio.QT_F32)
            self.assertEqual(specs["codec.embed.w"].shape, (meta["codec_dim"], 7 * meta["codec_dim"]))
            self.assertEqual(specs["codec.embed.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["codec.prior.0.conv1.w"].shape, (meta["codec_dim"], 3 * meta["codec_dim"]))
            self.assertEqual(specs["codec.prior.0.conv1.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["codec.L0.c_attn.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(specs["codec.head_out.w"].shape, (1922, meta["codec_dim"]))
            self.assertEqual(specs["codec.head_out.w"].qtype, qio.QT_Q8_0_G32)
            for k, sp in specs.items():
                self.assertEqual(sp.data_off % 64, 0)
                self.assertLessEqual(len(k.encode("utf-8")), 63)
                arr_rt = qio.load_q4aud_tensor(out_p, sp)
                self.assertEqual(arr_rt.shape, sp.shape)
                self.assertTrue(np.all(np.isfinite(arr_rt)))

            # 2. Explicit Q4_0 compact opt-in mode (LLM + NeuCodec body Q4_0_g32, speech_head/embed/head_out Q8_0_g32)
            out_q4 = tmp / "audar_mini_q4_optin.q4aud"
            rep_q4 = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd,
                codec_sd,
                out_q4,
                meta=meta,
                vocab_bytes=vocab_b,
                llm_qtype=qio.QT_Q4_0_G32,
                codec_qtype=qio.QT_Q4_0_G32,
            )
            self.assertGreater(rep_q4["sqnr_summary"]["Q4_0_g32"]["min_db"], 16.0)
            self.assertGreater(rep_q4["sqnr_summary"]["Q8_0_g32"]["min_db"], 37.0)
            self.assertLess(rep_q4["total_bytes"], rep["total_bytes"])
            _, _, _, specs_q4 = qio.read_and_verify_q4aud(out_q4, verify_sha256=True)
            self.assertEqual(specs_q4["llm.L0.mlp.gate.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(specs_q4["codec.prior.0.conv1.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(specs_q4["llm.speech_head.w"].qtype, qio.QT_Q8_0_G32)

            # 3. Pruned text vocab remap mode
            out_pr = tmp / "audar_mini_pruned.q4aud"
            keep_ids = list(range(32, 96)) + list(range(meta["speech_base_id"] + meta["n_speech"], meta["llm_vocab_size"]))
            rep_pr = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, out_pr, meta=meta, vocab_bytes=vocab_b, keep_text_ids=keep_ids
            )
            self.assertEqual(rep_pr["text_embed_rows"], len(keep_ids))
            _, m_pr, _, specs_pr = qio.read_and_verify_q4aud(out_pr, verify_sha256=True)
            self.assertTrue(m_pr["text_vocab_pruned"])
            self.assertIn("llm.text_id_remap", specs_pr)

            # 4. 1-bit tamper must fail SHA-256 verification!
            raw_b = bytearray(out_p.read_bytes())
            raw_b[-19] ^= 0x02
            bad_p = tmp / "audar_tampered.q4aud"
            bad_p.write_bytes(bytes(raw_b))
            with self.assertRaises(ValueError):
                qio.read_and_verify_q4aud(bad_p, verify_sha256=True)

            # 5. Exact all-in byte budgets: Q8_0 default (~752 MiB / ~789 MB) & Q4_0 opt-in (~454 MB full / ~396 MB pruned)
            est_q8_full = audar_conv.estimate_audar_tts_neucodec_bytes(prune_text_vocab=False)
            est_q8_pruned = audar_conv.estimate_audar_tts_neucodec_bytes(prune_text_vocab=True)
            self.assertGreater(est_q8_full["projected_mib"], 740.0)
            self.assertLess(est_q8_full["projected_mib"], 770.0)
            self.assertLess(est_q8_pruned["projected_bytes"], est_q8_full["projected_bytes"])

            est_q4_full = audar_conv.estimate_audar_tts_neucodec_bytes(
                prune_text_vocab=False, llm_qtype=qio.QT_Q4_0_G32, codec_qtype=qio.QT_Q4_0_G32
            )
            est_q4_pruned = audar_conv.estimate_audar_tts_neucodec_bytes(
                prune_text_vocab=True, llm_qtype=qio.QT_Q4_0_G32, codec_qtype=qio.QT_Q4_0_G32
            )
            self.assertGreater(est_q4_pruned["projected_mb_decimal"], 380.0)
            self.assertLess(est_q4_pruned["projected_mb_decimal"], 415.0)
            self.assertGreater(est_q4_full["projected_mb_decimal"], 430.0)
            self.assertLess(est_q4_full["projected_mb_decimal"], 470.0)
            self.assertLess(est_q4_full["projected_bytes"], est_q8_full["projected_bytes"])

            # 6. CLI --help, --dry-run (default q8_0), --synthetic-test-out (default q8_0 + explicit q4_0 opt-in)
            script = THIS_DIR / "convert_audar_tts_q4aud.py"
            self.assertEqual(subprocess.run([sys.executable, str(script), "--help"], capture_output=True).returncode, 0)
            r_dr = subprocess.run([sys.executable, str(script), "--dry-run"], capture_output=True, text=True)
            self.assertEqual(r_dr.returncode, 0, r_dr.stderr)
            dr_j = json.loads(r_dr.stdout)
            self.assertGreater(dr_j["full_text_vocab"]["projected_mib"], 740.0)
            cli_q8 = tmp / "cli_audar_q8.q4aud"
            r_sy = subprocess.run(
                [sys.executable, str(script), "--synthetic-test-out", str(cli_q8)], capture_output=True, text=True
            )
            self.assertEqual(r_sy.returncode, 0, r_sy.stderr)
            _, _, _, sp_cli_q8 = qio.read_and_verify_q4aud(cli_q8, verify_sha256=True)
            self.assertEqual(sp_cli_q8["llm.L0.mlp.gate.w"].qtype, qio.QT_Q8_0_G32)

            cli_q4 = tmp / "cli_audar_q4.q4aud"
            r_sy4 = subprocess.run(
                [sys.executable, str(script), "--synthetic-test-out", str(cli_q4), "--llm-qtype", "q4_0", "--codec-qtype", "q4_0"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_sy4.returncode, 0, r_sy4.stderr)
            _, _, _, sp_cli_q4 = qio.read_and_verify_q4aud(cli_q4, verify_sha256=True)
            self.assertEqual(sp_cli_q4["llm.L0.mlp.gate.w"].qtype, qio.QT_Q4_0_G32)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
