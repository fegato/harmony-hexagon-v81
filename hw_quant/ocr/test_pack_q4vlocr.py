#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""End-to-end verification suite for hw_quant/ocr/pack_q4vlocr.py ("Q4VO" v1).

Verifies:
  1. Exact Q4VO v1 binary header (4096 B, header_crc32 @ 544), 64 B tensor descriptors,
     IEEE CRC32, Q8_0 (aligned + odd-tail), Q8_ROW, W4_G64, F16, F32 codec round-trips.
  2. Exact byte & peak phone RSS budgets for ATH-MaaS/OvisOCR3 (24L, ~488 MiB disk,
     ~450 MiB decode RSS w/ 0 MiB ViT resident) & SalahALHaismawi/Nuqta-Arabic-OCR-0.8B
     (26L, ~507 MiB disk, ~485 MiB decode RSS w/ 0 MiB ViT resident) + LightOnOCR-3-0.8B.
  3. Full synthetic HF -> `.q4vo` packing & verification for BOTH 24L OvisOCR3
     (`gqa_layer_mask = 0x00888888`, 18 GDN + 6 GQA) AND 26L Nuqta-Arabic-OCR-0.8B
     (`gqa_layer_mask = 0x03111888`, 18 GDN + 8 GQA, null full_attention_interval/bos/pad)
     AND LightOnOCR-3-0.8B (zero engine changes!).
  4. Compact `"Q4VT"` UTF-8 token table round-trip with Arabic + Tashkeel + tables + bboxes.
  5. Fail-closed rejection on 1-bit header CRC32, directory CRC32, tensor CRC32, and
     payload SHA-256 corruptions.
  6. Live cross-language C11 execution of `src_ocr/build/test_vlocr_unit --eval-q4vo`
     against BOTH Python-packed 24L OvisOCR3 and 26L Nuqta `.q4vo` containers (when built).
  7. Strict repository hygiene (SPDX, LF-only, py_compile, CLI `--self-test`).

Zero external dependencies beyond Python 3 stdlib + NumPy.
"""

from __future__ import annotations

import json
import os
import py_compile
import shutil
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

import pack_q4vlocr as packer  # noqa: E402


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def _find_vlocr_c_bin() -> tuple[list[str], bool] | None:
    cand = REPO_ROOT / "src_ocr" / "build" / "test_vlocr_unit"
    if not cand.is_file():
        return None
    if os.name != "nt":
        return ([str(cand)], False) if os.access(cand, os.X_OK) else None
    wsl = shutil.which("wsl")
    if not wsl:
        return None
    return ([wsl, _win_to_wsl(cand)], True)


class TestPackQ4VLOCR(unittest.TestCase):
    def test_abi_constants_crc_and_codecs(self) -> None:
        self.assertEqual(packer.Q4_VLOCR_MAGIC, 0x4F563451)
        self.assertEqual(packer.Q4_VLOCR_HEADER_BYTES, 4096)
        self.assertEqual(packer.HEADER_CRC_OFF, 544)
        self.assertEqual(packer.TENSOR_DESC_BYTES, 64)
        self.assertEqual(packer.crc32_ieee(b"123456789"), 0xCBF43926)

        # Exact byte size parity with src_ocr/q4_vlocr.h
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_F32, 8, 64), 2048)
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_F16, 8, 64), 1024)
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_Q8_0, 4, 48), 4 * 2 * 34)
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_Q8_ROW, 8, 64), 544)
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_W4_G64, 8, 128), 8 * 2 * 34)
        self.assertEqual(packer.q4_vlocr_tensor_expected_bytes(packer.Q4_VLOCR_QT_W4_G64, 8, 48), 0)

        rng = np.random.default_rng(2026)
        w = rng.uniform(-0.8, 0.8, size=(17, 128)).astype(np.float32)
        w[0, :] = 0.0  # all-zero row edge case

        for qt, min_cos in (
            (packer.Q4_VLOCR_QT_F32, 0.9999999),
            (packer.Q4_VLOCR_QT_F16, 0.999999),
            (packer.Q4_VLOCR_QT_Q8_0, 0.9999),
            (packer.Q4_VLOCR_QT_Q8_ROW, 0.9999),
            (packer.Q4_VLOCR_QT_W4_G64, 0.991),
        ):
            raw, _tf = packer.encode_tensor(w, qt, 17, 128, name=f"qt_{qt}")
            deq = packer.dequantize_tensor(qt, raw, 17, 128)
            self.assertEqual(deq.shape, w.shape)
            self.assertTrue(np.all(deq[0] == 0.0))
            self.assertGreaterEqual(_cos_sim(w[1:], deq[1:]), min_cos)

        # Odd-tail Q8_0 (cols % 32 != 0) must set Q8_TAIL_ZPAD and round-trip cleanly
        w_odd = rng.uniform(-1.0, 1.0, size=(5, 48)).astype(np.float32)
        raw_odd, tf_odd = packer.encode_tensor(w_odd, packer.Q4_VLOCR_QT_Q8_0, 5, 48, name="q8_odd")
        self.assertNotEqual(tf_odd & packer.Q4_VLOCR_TFLAG_Q8_TAIL_ZPAD, 0)
        deq_odd = packer.dequantize_tensor(packer.Q4_VLOCR_QT_Q8_0, raw_odd, 5, 48)
        self.assertGreaterEqual(_cos_sim(w_odd, deq_odd), 0.9999)

    def test_budgets_for_8gb_phones(self) -> None:
        b_ovis = packer.estimate_q4vlocr_bytes(preset="ovisocr3")
        b_nuqta = packer.estimate_q4vlocr_bytes(preset="nuqta")
        b_light = packer.estimate_q4vlocr_bytes(preset="lightonocr3")

        self.assertEqual(b_ovis["llm_num_layers"], 24)
        self.assertEqual(b_ovis["gdn_layers"], 18)
        self.assertEqual(b_ovis["gqa_layers"], 6)
        self.assertEqual(b_ovis["decode_vit_resident_mib"], 0.0)
        self.assertLess(b_ovis["total_disk_mib"], 510.0)
        self.assertLess(b_ovis["est_peak_decode_rss_mib"], 500.0)

        self.assertEqual(b_nuqta["llm_num_layers"], 26)
        self.assertEqual(b_nuqta["gdn_layers"], 18)
        self.assertEqual(b_nuqta["gqa_layers"], 8)
        self.assertEqual(b_nuqta["gqa_layer_mask"], "0x03111888")
        self.assertEqual(b_nuqta["decode_vit_resident_mib"], 0.0)
        self.assertLess(b_nuqta["total_disk_mib"], 530.0)
        self.assertLess(b_nuqta["est_peak_decode_rss_mib"], 520.0)

        self.assertEqual(b_light["llm_num_layers"], 24)
        self.assertEqual(b_light["gqa_layer_mask"], b_ovis["gqa_layer_mask"])

    def test_tok_table_arabic_tashkeel_roundtrip(self) -> None:
        uthmani_full = (
            "بِسْمِ ٱلل\u0651\u064eهِ ٱلر\u0651\u064eحْمَ\u0670نِ ٱلر\u0651\u064eحِيمِ \u06dd١ "
            "ٱلل\u0651\u064eهُ لَا\u0653 إِلَ\u0670هَ إِل\u0651\u064eا هُوَ ٱلْحَى\u0651\u064f ٱلْقَي\u0651\u064fومُ\u06da "
            "وَسِعَ كُرْسِي\u0651\u064fهُ\u06d6 عَلَيْهِمْ\u06d7 \u06dd٢"
        )
        pieces = [
            uthmani_full.encode("utf-8"),
            "[100,50,900,120]".encode("utf-8"),
            "<table><tr><th>البيان</th></tr></table>".encode("utf-8"),
            b"\xd8",  # split first byte of UTF-8 Arabic sequence
            b"\xa8",  # split second byte
        ]
        raw = packer.encode_tok_table(pieces)
        decoded = packer.decode_tok_table(raw)
        self.assertEqual(decoded, pieces)
        dec_str = decoded[0].decode("utf-8")
        # Confirm 100% verbatim preservation of U+0670 Dagger Alif, U+0671 Alif Wasla,
        # U+06D6/U+06D7/U+06DA Waqf marks, U+06DD End-of-Ayah, and stacked Shadda+Fatha
        for cp in ("\u0670", "\u0671", "\u06d6", "\u06d7", "\u06da", "\u06dd", "\u0651\u064e"):
            self.assertIn(cp, dec_str)

        # Fallback loader when vocab.json is absent: tokenizer.json + added_tokens
        with tempfile.TemporaryDirectory(prefix="q4vlocr_tok_") as td:
            tdp = Path(td)
            tok_json = {
                "model": {"vocab": {"hello": 0, "\u0120world": 1}},
                "added_tokens": [
                    {"id": 2, "content": "<|im_end|>"},
                    {"id": 3, "content": "\u0628\u0650\u0633\u0652\u0645\u0650"},
                ],
            }
            (tdp / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
            loaded = packer.load_tok_pieces_from_hf_dir(tdp, 4)
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded[0], b"hello")
            self.assertEqual(loaded[1], b" world")
            self.assertEqual(loaded[2], b"<|im_end|>")
            self.assertEqual(loaded[3].decode("utf-8"), "\u0628\u0650\u0633\u0652\u0645\u0650")

    def test_pack_ovisocr3_24l_nuqta_26l_and_c11_roundtrip(self) -> None:
        c_info = _find_vlocr_c_bin()
        with tempfile.TemporaryDirectory(prefix="q4vlocr_test_") as td:
            tdp = Path(td)
            configs = (
                ("ovisocr3", 24, 18, 6, packer.OVISOCR3_GQA_MASK, "w4_g64", False),
                ("nuqta", 26, 18, 8, packer.NUQTA_08B_GQA_MASK, "q8_row", True),
                ("lightonocr3", 24, 18, 6, packer.OVISOCR3_GQA_MASK, "w4_g64", False),
            )
            for preset, nl, ngdn, ngqa, mask, head_qt, fold_p1 in configs:
                hf_dir = packer.build_synthetic_vlocr_hf_dir(
                    tdp / f"hf_{preset}", preset=preset, seed=300 + nl
                )
                out_p = tdp / f"{preset}.q4vo"
                summary = packer.pack_hf_to_q4vlocr(
                    hf_dir,
                    out_p,
                    vit_qtype_name="q8_0",
                    llm_body_qtype_name="w4_g64",
                    llm_head_qtype_name=head_qt,
                    fold_rmsnorm_plus_one=fold_p1,
                )
                self.assertTrue(summary["verified"])
                self.assertTrue(summary["sha256_verified"])
                self.assertEqual(summary["gdn_layers"], ngdn)
                self.assertEqual(summary["gqa_layers"], ngqa)

                vres = packer.verify_q4vlocr_file(out_p, check_sha256=True, check_tensor_crc32=True)
                self.assertEqual(vres["llm_num_layers"], nl)
                self.assertEqual(vres["gqa_layer_mask"], mask)
                self.assertEqual(vres["vit_data_off"] % 4096, 0)
                self.assertEqual(vres["llm_data_off"] % 4096, 0)
                if fold_p1:
                    self.assertEqual(vres["flags"] & packer.Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE, 0)
                else:
                    self.assertNotEqual(vres["flags"] & packer.Q4_VLOCR_FLAG_RMSNORM_PLUS_ONE, 0)

                # Fail-closed tamper checks: header CRC, dir CRC, ViT payload, LLM payload
                raw_bytes = out_p.read_bytes()
                for pos in (16, 4096 + 12, vres["vit_data_off"] + 4, vres["llm_data_off"] + 4):
                    mut = bytearray(raw_bytes)
                    mut[pos] ^= 0x01
                    bad_p = tdp / f"bad_{preset}_{pos}.q4vo"
                    bad_p.write_bytes(bytes(mut))
                    with self.assertRaises(ValueError):
                        packer.verify_q4vlocr_file(bad_p, check_sha256=True, check_tensor_crc32=True)

                # Live Python -> C11 engine round-trip when test_vlocr_unit is built
                if c_info is not None:
                    cmd_prefix, is_wsl = c_info
                    arg_p = _win_to_wsl(out_p) if is_wsl else str(out_p)
                    proc = subprocess.run(
                        [*cmd_prefix, "--eval-q4vo", arg_p],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"C11 eval failed on {preset}: stdout={proc.stdout} stderr={proc.stderr}",
                    )
                    ev = json.loads(proc.stdout.strip().splitlines()[-1])
                    self.assertTrue(ev["ok"])
                    self.assertEqual(ev["llm_layers"], nl)
                    self.assertEqual(ev["gdn_layers"], ngdn)
                    self.assertEqual(ev["gqa_layers"], ngqa)
                    self.assertEqual(ev["gqa_layer_mask"], f"0x{mask:08x}")
                    self.assertEqual(ev["vit_mapped_bytes"], 0)
                    self.assertGreaterEqual(ev["vit_unmap_count"], 1)
                    self.assertTrue(ev["sha256_verified"])

    def test_cli_selftest_and_hygiene(self) -> None:
        packer_py = THIS_DIR / "pack_q4vlocr.py"
        py_compile.compile(str(packer_py), doraise=True)
        py_compile.compile(str(Path(__file__).resolve()), doraise=True)

        for p in (packer_py, Path(__file__).resolve()):
            raw = p.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {p.name}")
            self.assertIn(b"SPDX-License-Identifier: Apache-2.0", raw[:512])

        proc = subprocess.run(
            [sys.executable, "-B", str(packer_py), "--self-test"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, f"--self-test failed: {proc.stderr}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ovisocr3"]["verified"])
        self.assertTrue(payload["nuqta"]["verified"])


if __name__ == "__main__":
    unittest.main()
