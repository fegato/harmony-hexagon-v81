#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/test_audio_quant_mixed.py
========================================

Comprehensive unit & self-test suite for Harmony's hardware-specific mixed-precision
audio quantization upgrades and sensitivity/WER tooling:

  1. Cohere Transcribe 2.0 (`Nano` 24L & `2B` 48L) Arabic-sensitive mixed-precision
     encoder promotion (`uniform`, `arabic_compact`, `arabic_sensitive`, `sensitivity_auto`):
     - Exact promoted layer/role invariants (`enc.pre.out.w`, boundary `L0,L1,L{N-2},L{N-1}`,
       `conv_pw1/2`, `attn.{q,k,v,o}` vs compact `Q4_0_g32` middle FFN).
     - Exact kurtosis/SQNR outlier auto-promotion in `sensitivity_auto`.
     - Exact byte deltas, `Q4AU` v1 binary round-trip, SHA-256 verification & tamper fail-closed.
  2. Audar-TTS-V1-Flash + NeuCodec selective sensitivity-guided mixed-precision quantization
     (`q8_studio`, `mixed_midffn`, `mixed_midffn_safe`, `mixed_midffn_gateup`, `mixed_sensitivity`):
     - Hard quality invariants (`text_embed`, `speech_head`, ALL `attn.*`, boundary LLM layers,
       and 100% of `NeuCodec` stay strictly `Q8_0_g32`).
     - Exact `M=1` DRAM bandwidth reduction (`23.6%–29.5%`) and `>= 36.0 dB` mean 2D SQNR gate
       (including negative fail-closed rejection when the gate cannot be satisfied).
  3. `audio_quant_sensitivity.py` 4/5/6/8-bit group-32 ladder monotonicity (`Q4 < Q5 < Q6 < Q8`),
     profile comparisons, and pure-stdlib bilingual Arabic (Tashkeel/Alef/Ta-Marbuta) + English
     WER/CER evaluation harness.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import audio_quant_sensitivity as aqs  # noqa: E402
import convert_audar_tts_q4aud as audar_conv  # noqa: E402
import convert_cohere_asr2_q4aud as cohere_conv  # noqa: E402
import q4aud_io as qio  # noqa: E402


class TestAudioMixedPrecisionQuant(unittest.TestCase):
    def test_01_cohere_arabic_sensitive_profiles_and_byte_deltas(self) -> None:
        # 1. Exact full-scale Nano (24L) and 2B (48L) projections
        est_nano_u = cohere_conv.estimate_cohere_asr2_bytes("nano", enc_profile="uniform")
        est_nano_c = cohere_conv.estimate_cohere_asr2_bytes("nano", enc_profile="arabic_compact")
        est_nano_s = cohere_conv.estimate_cohere_asr2_bytes("nano", enc_profile="arabic_sensitive")
        self.assertEqual(est_nano_u["enc_q8_tensors"], 0)
        self.assertEqual(est_nano_u["enc_q4_tensors"], 289)
        self.assertEqual(est_nano_u["delta_bytes_vs_uniform"], 0)

        # arabic_compact promotes: pre.out (1) + 4 boundary layers * 12 (48) + 20 mid layers * 4 (pw1,pw2,q,k=80) = 129
        self.assertEqual(est_nano_c["enc_q8_tensors"], 129)
        self.assertEqual(est_nano_c["enc_q4_tensors"], 160)
        self.assertGreater(est_nano_c["delta_mb_vs_uniform"], 55.0)
        self.assertLess(est_nano_c["delta_mb_vs_uniform"], 66.0)

        # arabic_sensitive promotes: + 20 mid layers * 2 (attn.v, attn.o = 40) -> 169 Q8, 120 middle FFN Q4
        self.assertEqual(est_nano_s["enc_q8_tensors"], 169)
        self.assertEqual(est_nano_s["enc_q4_tensors"], 120)
        self.assertGreater(est_nano_s["delta_mb_vs_uniform"], 68.0)
        self.assertLess(est_nano_s["delta_mb_vs_uniform"], 78.0)
        self.assertLess(est_nano_c["projected_bytes"], est_nano_s["projected_bytes"])

        # 2B (48L): 48*12 + 1 = 577 2D encoder tensors
        est_2b_u = cohere_conv.estimate_cohere_asr2_bytes("2b", enc_profile="uniform")
        est_2b_s = cohere_conv.estimate_cohere_asr2_bytes("2b", enc_profile="arabic_sensitive")
        self.assertEqual(est_2b_u["enc_q4_tensors"], 577)
        # 1 pre.out + 4*12 boundary + 44*6 (pw1,pw2,q,k,v,o) = 313 Q8, 264 middle FFN Q4
        self.assertEqual(est_2b_s["enc_q8_tensors"], 313)
        self.assertEqual(est_2b_s["enc_q4_tensors"], 264)
        self.assertGreater(est_2b_s["delta_mb_vs_uniform"], 250.0)
        self.assertLess(est_2b_s["delta_mb_vs_uniform"], 380.0)

        # Promotion policy MUST NEVER silently downgrade higher-precision base qtypes (Q8_0, F16, BF16, F32)!
        for hi_qt in (qio.QT_Q8_0_G32, qio.QT_F16, qio.QT_BF16, qio.QT_F32):
            sel_qt = cohere_conv.select_cohere_asr2_qtype(
                "enc.L0.attn.q.w",
                (512, 512),
                enc_qtype=hi_qt,
                enc_profile="arabic_sensitive",
                enc_layers=24,
            )
            self.assertEqual(sel_qt, hi_qt, f"must not downgrade base enc_qtype={hi_qt}")
        est_f16 = cohere_conv.estimate_cohere_asr2_bytes(
            "nano", enc_qtype=qio.QT_F16, enc_profile="arabic_sensitive"
        )
        self.assertEqual(est_f16["delta_bytes_vs_uniform"], 0)
        self.assertEqual(est_f16["enc_q8_tensors"], 0)

        # 2. End-to-end 6-layer synthetic Cohere round-trip verifying exact tensor qtypes & SQNR lift
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_coh_mix_"))
        try:
            sd, meta, vocab_b = cohere_conv.build_synthetic_mini_cohere_asr2(enc_layers=6, dec_layers=2)
            # Inject heavy-tailed outlier spikes (typical FastConformer ff1.down.w kurtosis >> 50)
            # into middle-layer L3 ff1.down.w to verify sensitivity_auto auto-promotes it to Q8_0!
            out_w = sd["encoder.layers.3.feed_forward1.down_proj.weight"].copy()
            out_w[0, 0] = 3.5
            out_w[1, 32] = -3.2
            sd["encoder.layers.3.feed_forward1.down_proj.weight"] = out_w

            p_u = tmp / "coh6_uniform.q4aud"
            p_c = tmp / "coh6_compact.q4aud"
            p_s = tmp / "coh6_sensitive.q4aud"
            p_a = tmp / "coh6_auto.q4aud"

            rep_u = cohere_conv.convert_cohere_asr2_state_dict(sd, p_u, meta=meta, vocab_bytes=vocab_b, enc_profile="uniform")
            rep_c = cohere_conv.convert_cohere_asr2_state_dict(sd, p_c, meta=meta, vocab_bytes=vocab_b, enc_profile="arabic_compact")
            rep_s = cohere_conv.convert_cohere_asr2_state_dict(sd, p_s, meta=meta, vocab_bytes=vocab_b, enc_profile="arabic_sensitive")
            rep_a = cohere_conv.convert_cohere_asr2_state_dict(sd, p_a, meta=meta, vocab_bytes=vocab_b, enc_profile="sensitivity_auto")

            self.assertEqual(rep_u["promoted_enc_count"], 0)
            self.assertGreater(rep_c["delta_bytes_vs_uniform"], 0)
            self.assertGreater(rep_s["delta_bytes_vs_uniform"], rep_c["delta_bytes_vs_uniform"])
            self.assertGreater(rep_a["promoted_enc_count"], rep_s["promoted_enc_count"])

            # Verify exact tensor assignments on disk + SHA-256 integrity
            _, m_s, _, sp_s = qio.read_and_verify_q4aud(p_s, verify_sha256=True)
            self.assertIsNotNone(m_s)
            self.assertEqual(m_s["quant_policy"]["enc_profile"], "arabic_sensitive")
            # Boundary layers L0, L1, L4, L5 + pre.out -> ALL 2D promoted to Q8_0
            self.assertEqual(sp_s["enc.pre.out.w"].qtype, qio.QT_Q8_0_G32)
            for li in (0, 1, 4, 5):
                self.assertEqual(sp_s[f"enc.L{li}.ff1.gate.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.conv_pw2.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.attn.q.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.conv_dw.w"].qtype, qio.QT_F32)
            # Middle layers L2, L3: conv_pw1/2 & attn.* promoted to Q8_0, bulky FFN kept Q4_0!
            for li in (2, 3):
                self.assertEqual(sp_s[f"enc.L{li}.conv_pw1.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.conv_pw2.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.attn.q.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.attn.k.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.attn.v.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.attn.o.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.ff1.gate.w"].qtype, qio.QT_Q4_0_G32)
                self.assertEqual(sp_s[f"enc.L{li}.ff2.down.w"].qtype, qio.QT_Q4_0_G32)

            # In arabic_compact: middle attn.v/o stay Q4_0 while attn.q/k & conv_pw1/2 are Q8_0
            _, _, _, sp_c = qio.read_and_verify_q4aud(p_c, verify_sha256=True)
            self.assertEqual(sp_c["enc.L2.attn.q.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(sp_c["enc.L2.attn.k.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(sp_c["enc.L2.attn.v.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(sp_c["enc.L2.attn.o.w"].qtype, qio.QT_Q4_0_G32)

            # In sensitivity_auto: injected outlier enc.L3.ff1.down.w MUST be auto-promoted to Q8_0!
            _, _, _, sp_a = qio.read_and_verify_q4aud(p_a, verify_sha256=True)
            self.assertEqual(sp_a["enc.L3.ff1.down.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(sp_a["enc.L2.ff1.gate.w"].qtype, qio.QT_Q4_0_G32)

            # Verify outlier SQNR recovered cleanly (+15 dB gain, >40 dB Q8_0)
            q4_entry = next(t for t in rep_u["tensors"] if t["name"] == "enc.L3.ff1.down.w")
            q8_entry = next(t for t in rep_a["tensors"] if t["name"] == "enc.L3.ff1.down.w")
            self.assertGreater(q8_entry["sqnr_db"], q4_entry["sqnr_db"] + 15.0)
            self.assertGreater(q8_entry["sqnr_db"], 40.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_02_audar_mixed_precision_bw_reduction_and_sqnr_gate(self) -> None:
        # 1. Exact full-scale Audar-TTS-V1-Flash + NeuCodec M=1 decode BW & roofline estimates
        est_q8 = audar_conv.estimate_audar_tts_neucodec_bytes(quant_profile="q8_studio")
        est_mid = audar_conv.estimate_audar_tts_neucodec_bytes(quant_profile="mixed_midffn")
        est_safe = audar_conv.estimate_audar_tts_neucodec_bytes(quant_profile="mixed_midffn_safe")
        est_gu = audar_conv.estimate_audar_tts_neucodec_bytes(quant_profile="mixed_midffn_gateup")
        est_sens = audar_conv.estimate_audar_tts_neucodec_bytes(
            quant_profile="mixed_sensitivity", target_bw_reduction_pct=25.0
        )

        self.assertEqual(est_q8["q4_2d_tensors"], 0)
        self.assertEqual(est_q8["m1_bw_reduction_pct"], 0.0)

        # mixed_midffn: 20 middle layers * 3 MLP tensors = 60 Q4, 168 Q8; -29.5% M=1 BW (~99 Hz roofline!)
        self.assertEqual(est_mid["q4_2d_tensors"], 60)
        self.assertEqual(est_mid["q8_2d_tensors"], 168)
        self.assertGreaterEqual(est_mid["m1_bw_reduction_pct"], 29.0)
        self.assertLessEqual(est_mid["m1_bw_reduction_pct"], 30.5)
        self.assertGreater(est_mid["projected_sm8850_bw_roofline_hz"], 95.0)
        # NeuCodec MUST stay 100% lossless Q8_0 across all selective mixed profiles!
        self.assertEqual(est_mid["neucodec_mb"], est_q8["neucodec_mb"])
        self.assertEqual(est_safe["neucodec_mb"], est_q8["neucodec_mb"])
        self.assertEqual(est_gu["neucodec_mb"], est_q8["neucodec_mb"])
        self.assertEqual(est_sens["neucodec_mb"], est_q8["neucodec_mb"])

        # mixed_midffn_safe: 16 middle layers * 3 = 48 Q4; -23.6% M=1 BW (~91.6 Hz roofline)
        self.assertEqual(est_safe["q4_2d_tensors"], 48)
        self.assertGreaterEqual(est_safe["m1_bw_reduction_pct"], 23.0)
        self.assertLessEqual(est_safe["m1_bw_reduction_pct"], 24.5)

        # mixed_midffn_gateup: 20 * 2 = 40 Q4 (mlp.down stays Q8_0); ~19.7% M=1 BW
        self.assertEqual(est_gu["q4_2d_tensors"], 40)
        self.assertGreaterEqual(est_gu["m1_bw_reduction_pct"], 19.0)

        # mixed_sensitivity: hits ~25% target while respecting >= 36.0 dB SQNR gate
        self.assertGreaterEqual(est_sens["m1_bw_reduction_pct"], 24.0)
        self.assertLessEqual(est_sens["m1_bw_reduction_pct"], 27.0)

        # Regression: target_bw_reduction_pct=0.0 MUST select 0 Q4 tensors (0.0% BW reduction)!
        est_sens0 = audar_conv.estimate_audar_tts_neucodec_bytes(
            quant_profile="mixed_sensitivity", target_bw_reduction_pct=0.0
        )
        self.assertEqual(est_sens0["q4_2d_tensors"], 0)
        self.assertEqual(est_sens0["m1_bw_reduction_pct"], 0.0)

        # 2. End-to-end 8-layer synthetic Audar + 2L NeuCodec round-trip
        tmp = Path(tempfile.mkdtemp(prefix="q4aud_audar_mix_"))
        try:
            llm_sd, codec_sd, meta, vocab_b = audar_conv.build_synthetic_mini_audar_neucodec(
                llm_layers=8, codec_layers=2
            )
            p_q8 = tmp / "audar8_q8.q4aud"
            p_mid = tmp / "audar8_midffn.q4aud"
            p_gu = tmp / "audar8_gateup.q4aud"
            p_sens = tmp / "audar8_sens.q4aud"

            rep_q8 = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_q8, meta=meta, vocab_bytes=vocab_b, quant_profile="q8_studio"
            )
            rep_mid = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_mid, meta=meta, vocab_bytes=vocab_b, quant_profile="mixed_midffn"
            )
            rep_gu = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_gu, meta=meta, vocab_bytes=vocab_b, quant_profile="mixed_midffn_gateup"
            )
            rep_sens = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_sens, meta=meta, vocab_bytes=vocab_b,
                quant_profile="mixed_sensitivity", target_bw_reduction_pct=20.0,
            )

            self.assertTrue(rep_mid["sqnr_gate_passed"])
            self.assertGreaterEqual(rep_mid["mean_2d_sqnr_db"], 36.0)
            self.assertGreater(rep_mid["m1_bw_reduction_pct"], 15.0)
            self.assertLess(rep_mid["total_bytes"], rep_q8["total_bytes"])

            # Verify hard quality invariants on disk for mixed_midffn
            _, m_mid, _, sp_mid = qio.read_and_verify_q4aud(p_mid, verify_sha256=True)
            self.assertIsNotNone(m_mid)
            self.assertEqual(m_mid["quant_policy"]["quant_profile"], "mixed_midffn")
            self.assertEqual(sp_mid["llm.text_embed.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(sp_mid["llm.speech_head.w"].qtype, qio.QT_Q8_0_G32)
            for k, sp in sp_mid.items():
                if k.startswith("codec.") and len(sp.shape) == 2 and k != "codec.fsq_proj.w":
                    self.assertEqual(sp.qtype, qio.QT_Q8_0_G32, f"NeuCodec {k} must remain Q8_0")
                if ".attn." in k and k.endswith(".w"):
                    self.assertEqual(sp.qtype, qio.QT_Q8_0_G32, f"Attention {k} must remain Q8_0")
            # Boundary layers L0, L1, L6, L7 FFN stay Q8_0; middle layers L2..L5 FFN -> Q4_0
            for li in (0, 1, 6, 7):
                self.assertEqual(sp_mid[f"llm.L{li}.mlp.gate.w"].qtype, qio.QT_Q8_0_G32)
                self.assertEqual(sp_mid[f"llm.L{li}.mlp.down.w"].qtype, qio.QT_Q8_0_G32)
            for li in (2, 3, 4, 5):
                self.assertEqual(sp_mid[f"llm.L{li}.mlp.gate.w"].qtype, qio.QT_Q4_0_G32)
                self.assertEqual(sp_mid[f"llm.L{li}.mlp.up.w"].qtype, qio.QT_Q4_0_G32)
                self.assertEqual(sp_mid[f"llm.L{li}.mlp.down.w"].qtype, qio.QT_Q4_0_G32)

            # mixed_midffn_gateup keeps mlp.down.w at Q8_0!
            _, _, _, sp_gu = qio.read_and_verify_q4aud(p_gu, verify_sha256=True)
            self.assertEqual(sp_gu["llm.L3.mlp.gate.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(sp_gu["llm.L3.mlp.up.w"].qtype, qio.QT_Q4_0_G32)
            self.assertEqual(sp_gu["llm.L3.mlp.down.w"].qtype, qio.QT_Q8_0_G32)
            self.assertGreater(rep_gu["mean_2d_sqnr_db"], rep_mid["mean_2d_sqnr_db"])

            # mixed_sensitivity honors >= 36.0 dB gate and reduces M=1 bytes
            self.assertTrue(rep_sens["sqnr_gate_passed"])
            self.assertGreaterEqual(rep_sens["mean_2d_sqnr_db"], 36.0)
            self.assertGreater(rep_sens["q4_2d_count"], 0)
            qio.read_and_verify_q4aud(p_sens, verify_sha256=True)

            # mixed_midffn_safe records effective boundary_layers=4 in on-disk quant_policy metadata
            p_safe = tmp / "audar8_safe.q4aud"
            audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_safe, meta=meta, vocab_bytes=vocab_b,
                quant_profile="mixed_midffn_safe", boundary_layers=2,
            )
            _, m_safe, _, _ = qio.read_and_verify_q4aud(p_safe, verify_sha256=True)
            self.assertIsNotNone(m_safe)
            self.assertEqual(m_safe["quant_policy"]["boundary_layers"], 4)

            # mixed_midffn_q5_4x4: middle LLM FFN in 88B Q5_0_4x4 (-22.2% M=1 BW, >= 40 dB mean SQNR!)
            est_q54 = audar_conv.estimate_audar_tts_neucodec_bytes(quant_profile="mixed_midffn_q5_4x4")
            self.assertEqual(est_q54["q5_2d_tensors"], 60)
            self.assertEqual(est_q54["q4_2d_tensors"], 0)
            self.assertGreaterEqual(est_q54["m1_bw_reduction_pct"], 21.5)
            self.assertLessEqual(est_q54["m1_bw_reduction_pct"], 23.0)
            self.assertEqual(est_q54["neucodec_mb"], est_q8["neucodec_mb"])

            p_q54 = tmp / "audar8_midffn_q5_4x4.q4aud"
            rep_q54 = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd, codec_sd, p_q54, meta=meta, vocab_bytes=vocab_b, quant_profile="mixed_midffn_q5_4x4"
            )
            self.assertTrue(rep_q54["sqnr_gate_passed"])
            self.assertGreater(rep_q54["mean_2d_sqnr_db"], rep_mid["mean_2d_sqnr_db"])
            self.assertGreater(rep_q54["q5_2d_count"], 0)
            _, _, _, sp_q54 = qio.read_and_verify_q4aud(p_q54, verify_sha256=True)
            self.assertEqual(sp_q54["llm.L3.mlp.gate.w"].qtype, qio.QT_Q5_0_4X4)
            self.assertEqual(sp_q54["llm.L3.mlp.up.w"].qtype, qio.QT_Q5_0_4X4)
            self.assertEqual(sp_q54["llm.L3.mlp.down.w"].qtype, qio.QT_Q5_0_4X4)
            self.assertEqual(sp_q54["llm.L0.mlp.gate.w"].qtype, qio.QT_Q8_0_G32)
            self.assertEqual(sp_q54["llm.L3.attn.q.w"].qtype, qio.QT_Q8_0_G32)

            # Regression: nonexistent --sensitivity-json MUST fail closed with FileNotFoundError!
            missing_json = tmp / "does_not_exist_sens.json"
            with self.assertRaises(FileNotFoundError):
                audar_conv.main(["--dry-run", "--sensitivity-json", str(missing_json)])

            # Negative test: strict SQNR gate MUST fail closed & remove output file if unachievable!
            p_fail = tmp / "audar8_gate_fail.q4aud"
            with self.assertRaises(ValueError):
                audar_conv.convert_audar_and_neucodec_state_dicts(
                    llm_sd, codec_sd, p_fail, meta=meta, vocab_bytes=vocab_b,
                    quant_profile="mixed_midffn", min_mean_sqnr_db=44.5, enforce_sqnr_gate=True,
                )
            self.assertFalse(p_fail.exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_03_sensitivity_bitwidth_ladder_and_bilingual_wer_harness(self) -> None:
        rng = np.random.default_rng(20260302)
        w = (rng.standard_normal((128, 256)) * 0.1).astype(np.float32)
        rep = aqs.audit_tensor_bitwidth_ladder("llm.L10.mlp.down.w", w)
        sq4 = rep["ladder"]["q4_0_g32"]["sqnr_db"]
        sq5 = rep["ladder"]["q5_0_g32"]["sqnr_db"]
        sq6 = rep["ladder"]["q6_0_g32"]["sqnr_db"]
        sq8 = rep["ladder"]["q8_0_g32"]["sqnr_db"]
        # Strict ~6 dB/bit quantization ladder monotonicity (Q4 ~21, Q5 ~27, Q6 ~33, Q8 ~45 dB)
        self.assertLess(sq4, sq5)
        self.assertLess(sq5, sq6)
        self.assertLess(sq6, sq8)
        self.assertGreater(sq5 - sq4, 5.0)
        self.assertGreater(sq6 - sq5, 5.0)
        self.assertGreater(sq8 - sq6, 10.0)
        self.assertLess(rep["ladder"]["q4_0_g32"]["byte_size"], rep["ladder"]["q5_0_g32"]["byte_size"])
        self.assertLess(rep["ladder"]["q5_0_g32"]["byte_size"], rep["ladder"]["q6_0_g32"]["byte_size"])
        self.assertLess(rep["ladder"]["q6_0_g32"]["byte_size"], rep["ladder"]["q8_0_g32"]["byte_size"])

        # Arabic normalization (Tashkeel, Alef variants, Ta-Marbuta, punctuation) & exact WER/CER A/B
        norm_ar = aqs.normalize_transcript("تُقَدَّمُ الْخِدْمَةُ صَبَاحاً، وَمَرْكَزاً رَئِيسِيّاً!", lang="ar")
        self.assertEqual(norm_ar, "تقدم الخدمه صباحا ومركزا رئيسيا")

        ab = aqs.evaluate_wer_ab_json(
            [
                {
                    "ref": "تُقَدَّمُ الخدمة صباحاً ومركزاً رئيسياً",
                    "baseline": "تقدم الخدمه صباحا ومركزا ريسيا",  # 1 word error
                    "candidate": "تقدم الخدمة صباحا ومركزا رئيسيا",  # 0 word errors after AR norm!
                },
                {
                    "ref": "أهلاً وسهلاً بك في هارموني",
                    "baseline": "اهلا وسهلا بك في هارموني",
                    "candidate": "اهلا وسهلا بك في هارموني",
                },
            ],
            lang="ar",
        )
        self.assertEqual(ab["baseline"]["word_errors"], 1)
        self.assertEqual(ab["candidate"]["word_errors"], 0)
        self.assertLess(ab["delta_wer_pp"], 0.0)

        # English WER exactness
        en_m = aqs.compute_wer_cer(["Hello, world! Running on device."], ["hello world running on phone"], lang="en")
        self.assertEqual(en_m["ref_words"], 5)
        self.assertEqual(en_m["word_errors"], 1)
        self.assertAlmostEqual(en_m["wer_pct"], 20.0, places=2)

    def test_04_cli_dry_run_mixed_profiles_and_sensitivity_cli(self) -> None:
        r_coh = subprocess.run(
            [sys.executable, str(THIS_DIR / "convert_cohere_asr2_q4aud.py"),
             "--dry-run", "nano", "--enc-profile", "arabic_sensitive"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_coh.returncode, 0, r_coh.stderr)
        j_coh = json.loads(r_coh.stdout)
        self.assertEqual(j_coh["enc_profile"], "arabic_sensitive")
        self.assertEqual(j_coh["enc_q8_tensors"], 169)

        r_aud = subprocess.run(
            [sys.executable, str(THIS_DIR / "convert_audar_tts_q4aud.py"),
             "--dry-run", "--quant-profile", "mixed_midffn"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_aud.returncode, 0, r_aud.stderr)
        j_aud = json.loads(r_aud.stdout)
        self.assertEqual(j_aud["full_text_vocab"]["quant_profile"], "mixed_midffn")
        self.assertGreater(j_aud["full_text_vocab"]["m1_bw_reduction_pct"], 29.0)

        r_aqs = subprocess.run(
            [sys.executable, str(THIS_DIR / "audio_quant_sensitivity.py"),
             "--compare-cohere", "nano", "--compare-audar"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_aqs.returncode, 0, r_aqs.stderr)
        j_aqs = json.loads(r_aqs.stdout)
        self.assertIn("arabic_sensitive", j_aqs["cohere"]["profiles"])
        self.assertIn("mixed_midffn", j_aqs["audar"]["profiles"])

    def test_05_pr168_audit_gate_preservation_planner_parity_and_fp64_kurtosis(self) -> None:
        """Regression tests for Engine Issue #181 Python converter fixes (Hashem Alamoudi @abualhesh):
        1. [PR168-2] Failing Audar SQNR gate MUST preserve pre-existing valid `out_path` & clean stage tmp.
        2. [PR168-3] Audar `mixed_sensitivity` planner MUST match enforcement SQNR gate 1:1 on non-Q8
           `speech_head_qtype` (`f32`, `q4_0`) and exact-zero / inf-SQNR 2D tensors.
        3. [PR168-4] `compute_cohere_q4_sensitivity` MUST compute excess kurtosis in float64 without
           `1e-30` clamping collapse (`1e-9` scale) or `float32` squaring overflow (`1e10` scale).
        """
        import math
        import warnings

        tmp = Path(tempfile.mkdtemp(prefix="q4aud_pr168_"))
        try:
            llm_sd, codec_sd, meta, vocab_b = audar_conv.build_synthetic_mini_audar_neucodec(
                llm_layers=8, codec_layers=2
            )

            # --- [PR168-2] Pre-existing valid out_path MUST survive a failing SQNR gate untouched ---
            existing_p = tmp / "existing_valid.q4aud"
            sentinel = b"HARMONY_EXISTING_VALID_Q4AUD_SENTINEL_V1"
            existing_p.write_bytes(sentinel)
            with self.assertRaises(ValueError):
                audar_conv.convert_audar_and_neucodec_state_dicts(
                    llm_sd,
                    codec_sd,
                    existing_p,
                    meta=meta,
                    vocab_bytes=vocab_b,
                    quant_profile="mixed_midffn",
                    min_mean_sqnr_db=44.5,
                    enforce_sqnr_gate=True,
                )
            self.assertTrue(existing_p.is_file(), "Failing SQNR gate deleted pre-existing out_path!")
            self.assertEqual(existing_p.read_bytes(), sentinel, "Failing SQNR gate corrupted pre-existing out_path!")
            leftover_tmps = [p.name for p in tmp.iterdir() if ".stage.tmp" in p.name or p.name.endswith(".tmp")]
            self.assertEqual(leftover_tmps, [], f"Leaked staging temp files: {leftover_tmps}")

            # --- [PR168-3a] mixed_sensitivity + non-Q8 speech_head_qtype (q4_0 & f32) parity ---
            for tag, sh_qt in (("q4sh", qio.QT_Q4_0_G32), ("f32sh", qio.QT_F32)):
                out_sh = tmp / f"audar_sens_{tag}.q4aud"
                rep_sh = audar_conv.convert_audar_and_neucodec_state_dicts(
                    llm_sd,
                    codec_sd,
                    out_sh,
                    meta=meta,
                    vocab_bytes=vocab_b,
                    quant_profile="mixed_sensitivity",
                    speech_head_qtype=sh_qt,
                    target_bw_reduction_pct=50.0,
                    min_mean_sqnr_db=42.0,
                )
                self.assertTrue(rep_sh["sqnr_gate_passed"])
                self.assertEqual(rep_sh["path"], out_sh.name)
                self.assertGreaterEqual(rep_sh["mean_2d_sqnr_db"], 42.0)
                self.assertEqual(
                    rep_sh["mean_2d_sqnr_db"],
                    rep_sh["sensitivity_plan"]["projected_mean_2d_sqnr_db"],
                    f"Planner diverged from enforcement gate for speech_head={tag}",
                )
                _, _, _, sp_sh = qio.read_and_verify_q4aud(out_sh, verify_sha256=True)
                self.assertEqual(sp_sh["llm.speech_head.w"].qtype, sh_qt)

            # Dry-run estimator also forwards speech_head_qtype without crashing
            est_f32sh = audar_conv.estimate_audar_tts_neucodec_bytes(
                quant_profile="mixed_sensitivity",
                speech_head_qtype=qio.QT_F32,
                target_bw_reduction_pct=25.0,
            )
            self.assertGreater(est_f32sh["q4_2d_tensors"], 0)

            # --- [PR168-3b] mixed_sensitivity + exact-zero (inf-SQNR) 2D weights parity ---
            llm_sd_zero = {k: v.copy() for k, v in llm_sd.items()}
            for li in range(8):
                llm_sd_zero[f"model.layers.{li}.self_attn.q_proj.weight"] = np.zeros_like(
                    llm_sd_zero[f"model.layers.{li}.self_attn.q_proj.weight"]
                )
                llm_sd_zero[f"model.layers.{li}.self_attn.k_proj.weight"] = np.zeros_like(
                    llm_sd_zero[f"model.layers.{li}.self_attn.k_proj.weight"]
                )
            out_zero = tmp / "audar_sens_zero2d.q4aud"
            rep_zero = audar_conv.convert_audar_and_neucodec_state_dicts(
                llm_sd_zero,
                codec_sd,
                out_zero,
                meta=meta,
                vocab_bytes=vocab_b,
                quant_profile="mixed_sensitivity",
                target_bw_reduction_pct=50.0,
                min_mean_sqnr_db=42.0,
            )
            self.assertTrue(rep_zero["sqnr_gate_passed"])
            self.assertGreaterEqual(rep_zero["mean_2d_sqnr_db"], 42.0)
            self.assertEqual(
                rep_zero["mean_2d_sqnr_db"],
                rep_zero["sensitivity_plan"]["projected_mean_2d_sqnr_db"],
            )
            qio.read_and_verify_q4aud(out_zero, verify_sha256=True)

            # --- [PR168-4] Cohere fp64 excess kurtosis invariance across 1e-9 .. 1e10 scales ---
            rng = np.random.default_rng(2026181)
            base_w = rng.standard_normal((64, 64)).astype(np.float32)
            base_w[0, 0] = 20.0
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                s_unit = cohere_conv.compute_cohere_q4_sensitivity(base_w)
                s_small = cohere_conv.compute_cohere_q4_sensitivity(base_w * np.float32(1e-9))
                s_large = cohere_conv.compute_cohere_q4_sensitivity(base_w * np.float32(1e10))
            overflow_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
            self.assertEqual(overflow_warns, [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in overflow_warns]}")

            for label, rec in (("unit", s_unit), ("1e-9", s_small), ("1e10", s_large)):
                self.assertTrue(math.isfinite(rec["excess_kurtosis"]), f"{label} kurtosis non-finite: {rec}")
                self.assertGreater(rec["excess_kurtosis"], 25.0, f"{label} kurtosis collapsed: {rec}")
            self.assertAlmostEqual(s_small["excess_kurtosis"], s_unit["excess_kurtosis"], delta=1e-2)
            self.assertAlmostEqual(s_large["excess_kurtosis"], s_unit["excess_kurtosis"], delta=1e-2)

            # Verify sensitivity_auto actually promotes the 1e-9 scaled heavy-tailed outlier tensor!
            promoted_sm, reason_sm = cohere_conv.is_cohere_enc_promoted_to_q8(
                "enc.L10.ff1.down.w",
                enc_profile="sensitivity_auto",
                enc_layers=24,
                tensor_arr=base_w * np.float32(1e-9),
                kurtosis_floor=25.0,
                sqnr_floor_db=-100.0,
            )
            self.assertTrue(promoted_sm, f"1e-9 high-kurtosis tensor failed auto-promotion: {reason_sm}")
            self.assertIn("kurtosis_gt_", reason_sm)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
