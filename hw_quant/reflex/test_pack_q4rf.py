#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""End-to-end verification suite for hw_quant/reflex/pack_qwen35_q4rf.py.

Verifies:
  1. Exact Q4RF v1 binary header (4096 B, CRC32 at offset 280), 64 B tensor descriptors,
     and W4_G64 / Q4_0 / Q8_ROW / F16 / F32 codec round-trip parity vs src_reflex ABI.
  2. Exact Qwen/Qwen3.5-0.8B byte & RAM budget accounting (~334-350 MB with 64K vocab).
  3. Stratified 64K vocab pruning integration with hw_quant/v7/build_stratified_frspec_vocab.py
     (both direct vocab.json and Q4VP binary paths, verifying 100.0% Arabic pinning).
  4. Live execution of the compiled C11 binary `src_reflex/build/q4-reflex-cpu` against
     packed 4L (3 GDN + 1 GQA) synthetic Q4RF containers (--verify-only, token generation,
     0-malloc decode, W4_G64 tied vs Q4_0 untied, RMSNorm+1 flag vs pre-folded parity,
     and fail-closed rejection on header CRC32 & payload SHA-256 corruption).
  5. Strict repository hygiene (SPDX, LF-only, zero local path/IP leaks, py_compile, CLI).
"""

from __future__ import annotations

import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_qwen35_q4rf as packer  # noqa: E402


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _win_to_wsl_path(p: Path) -> str:
    resolved = str(p.resolve())
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        rest = resolved[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return resolved.replace("\\", "/")


def _find_reflex_cpu_binary() -> tuple[list[str], Path] | None:
    """Locate compiled src_reflex/build/q4-reflex-cpu runnable natively or via WSL."""
    bin_path = REPO_ROOT / "src_reflex" / "build" / "q4-reflex-cpu"
    if not bin_path.is_file():
        return None
    if os.name != "nt":
        if os.access(bin_path, os.X_OK):
            return [str(bin_path)], bin_path
        return None
    wsl = shutil.which("wsl")
    if not wsl:
        return None
    return [wsl, _win_to_wsl_path(bin_path)], bin_path


def _run_reflex_cli(
    cmd_prefix: list[str],
    model_path: Path,
    extra_args: list[str],
) -> subprocess.CompletedProcess[str]:
    is_wsl = os.name == "nt" and len(cmd_prefix) >= 2 and Path(cmd_prefix[0]).stem.lower() == "wsl"
    m_arg = _win_to_wsl_path(model_path) if is_wsl else str(model_path)
    return subprocess.run(
        [*cmd_prefix, "--model", m_arg, *extra_args],
        capture_output=True,
        text=True,
        timeout=60,
    )


class TestPackQwen35Q4RF(unittest.TestCase):
    def test_abi_constants_crc_and_codecs(self) -> None:
        self.assertEqual(packer.HEADER_CRC_OFF, 280)
        self.assertEqual(packer.Q4_RF_HEADER_BYTES, 4096)
        self.assertEqual(packer.TENSOR_DESC_BYTES, 64)
        self.assertEqual(packer.q4_rf_crc32(b"123456789"), 0xCBF43926)

        # Expected byte math matches src_reflex/q4_reflex_format.h
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_F32, 8, 64), 2048)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_F16, 8, 64), 1024)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_Q8_ROW, 8, 64), 8 * 64 + 8 * 4)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_W4_G64, 8, 128), 8 * 2 * 34)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_Q4_0, 8, 128), 8 * 4 * 18)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_W4_G64, 8, 60), 0)
        self.assertEqual(packer.q4_rf_tensor_expected_bytes(packer.Q4_RF_QT_Q4_0, 8, 30), 0)

        rng = np.random.default_rng(42)
        w = rng.uniform(-0.75, 0.75, size=(19, 128)).astype(np.float32)
        w[0, :] = 0.0  # all-zero row edge case

        for qt, min_cos in (
            (packer.Q4_RF_QT_F32, 0.9999999),
            (packer.Q4_RF_QT_F16, 0.999999),
            (packer.Q4_RF_QT_Q8_ROW, 0.99995),
            (packer.Q4_RF_QT_W4_G64, 0.992),
            (packer.Q4_RF_QT_Q4_0, 0.993),
        ):
            raw = packer.encode_q4rf_tensor(w, qt, 19, 128, name=f"test_{qt}")
            deq = packer.dequantize_q4rf_tensor(qt, raw, 19, 128)
            self.assertEqual(deq.shape, w.shape)
            self.assertTrue(np.all(deq[0] == 0.0), f"Zero row corrupted for qt={qt}")
            cs = _cos_sim(w[1:], deq[1:])
            self.assertGreaterEqual(cs, min_cos, f"qt={qt} cosine {cs} < {min_cos}")

    def test_qwen35_08b_byte_budget_estimate(self) -> None:
        est_w4 = packer.estimate_qwen35_08b_bytes(
            body_qtype_name="w4_g64",
            head_qtype_name="q8_row",
            pruned_vocab_size=65_536,
            tied=True,
        )
        est_q40 = packer.estimate_qwen35_08b_bytes(
            body_qtype_name="q4_0",
            head_qtype_name="q8_row",
            pruned_vocab_size=65_536,
            tied=True,
        )
        # Tied W4_G64 + Q8_ROW head with 64K vocab must be compact (~334 MB)
        self.assertGreater(est_w4["est_total_mb"], 320.0)
        self.assertLess(est_w4["est_total_mb"], 360.0)
        # Tied Q4_0 + Q8_ROW head with 64K vocab (~350 MB)
        self.assertGreater(est_q40["est_total_mb"], 335.0)
        self.assertLess(est_q40["est_total_mb"], 375.0)
        # Verify FP32 GDN state & 4K GQA KV accounting are realistic
        self.assertGreater(est_w4["runtime_gdn_fp32_state_mib"], 18.0)
        self.assertLess(est_w4["runtime_gdn_fp32_state_mib"], 22.0)

    def test_stratified_vocab_pruning_pins_all_arabic(self) -> None:
        v7 = packer._load_v7_vocab_module()
        with tempfile.TemporaryDirectory(prefix="q4rf_vmap_") as td:
            tdp = Path(td)
            # Build a realistic mini Qwen4-like vocab.json where Arabic tokens sit at high IDs
            vocab_size = 1024
            vocab: dict[str, int] = {}
            for i in range(256):
                vocab[f"b{i:02x}"] = i
            # Plain English words that do not fall into P1 control/CUA/digit buckets
            for i in range(256, 800):
                vocab[f"word{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}{chr(97 + ((i // 676) % 26))}"] = i
            # Place 40 Arabic tokens at high IDs [800..839] (mirroring Qwen4 >= 131,072!)
            ar_words = [
                "بسم", "الله", "الرحمن", "الرحيم", "العربية", "كتاب", "علم", "حديث",
                "فقه", "قرآن", "سلام", "نور", "حق", "صدق", "خير", "عمل",
                "مسلم", "مؤمن", "صلاة", "زكاة", "صوم", "حج", "ذكر", "دعاء",
                "تاريخ", "لغة", "نحو", "صرف", "بلاغة", "أدب", "شعر", "نثر",
                "مكتبة", "ورقة", "صفحة", "سطر", "حرف", "كلمة", "جملة", "معنى",
            ]
            for idx, w in enumerate(ar_words):
                vocab[w] = 800 + idx
            for i in range(840, 1016):
                vocab[f"extra{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}{chr(97 + ((i // 676) % 26))}"] = i
            for i in range(1016, vocab_size):
                vocab[f"<|ctrl_{i}|>"] = i

            vj_path = tdp / "vocab.json"
            vj_path.write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")

            # 1) Direct vocab.json stratified pruning
            vmap, info = packer.build_pruned_vocab_map(
                vocab_size=vocab_size,
                pruned_vocab_size=512,
                vocab_json_path=vj_path,
                required_token_ids=(1016, 1017, 1018),
            )
            self.assertEqual(vmap.shape, (512,))
            self.assertEqual(len(np.unique(vmap)), 512)
            self.assertEqual(info["arabic_pinned_pct"], 100.0)
            self.assertEqual(info["arabic_pinned_count"], len(ar_words))
            vset = set(int(x) for x in vmap.tolist())
            for ar_id in range(800, 840):
                self.assertIn(ar_id, vset, f"Arabic token ID {ar_id} missing from pruned vocab!")

            # 2) Q4VP binary round-trip path
            meta = v7.load_vocab_metadata(vj_path, vocab_size=vocab_size)
            plan = v7.build_stratified_frspec_permutation(
                meta, v_eff=512, m_static=512, cua_core_target=64, include_bpe_prior=True
            )
            q4vp_path = tdp / "perm.q4vp"
            v7.save_q4vp_binary(q4vp_path, plan)
            vmap2, info2 = packer.build_pruned_vocab_map(
                vocab_size=vocab_size,
                pruned_vocab_size=512,
                q4vp_path=q4vp_path,
                required_token_ids=(1016, 1017, 1018),
            )
            self.assertTrue(np.array_equal(vmap, vmap2))
            self.assertEqual(info2["source"], "q4vp")
            self.assertEqual(info2["arabic_pinned_count"], len(ar_words))

    def test_end_to_end_pack_and_live_q4_reflex_cpu(self) -> None:
        cmd_info = _find_reflex_cpu_binary()
        with tempfile.TemporaryDirectory(prefix="q4rf_e2e_") as td:
            tdp = Path(td)
            hf_dir = packer.build_synthetic_mini_hf_dir(
                tdp / "hf_mini_tied",
                num_layers=4,
                hidden_size=128,
                intermediate_size=256,
                vocab_size=512,
                tie_word_embeddings=True,
                seed=777,
            )
            hf_untied = packer.build_synthetic_mini_hf_dir(
                tdp / "hf_mini_untied",
                num_layers=4,
                hidden_size=128,
                intermediate_size=256,
                vocab_size=512,
                tie_word_embeddings=False,
                seed=888,
            )

            p_w4 = tdp / "mini_w4g64_tied.q4rf"
            p_w4_folded = tdp / "mini_w4g64_folded.q4rf"
            p_q40 = tdp / "mini_q4_0_untied.q4rf"
            p_full = tdp / "mini_fullvocab.q4rf"

            # Pack W4_G64 tied + 64-entry pruned vocab map + RMSNORM_PLUS_ONE flag
            s_w4 = packer.pack_hf_qwen35_to_q4rf(
                hf_dir,
                p_w4,
                body_qtype_name="w4_g64",
                head_qtype_name="q8_row",
                embed_qtype_name="auto",
                pruned_vocab_size=64,
                fold_rmsnorm_plus_one=False,
            )
            self.assertTrue(s_w4["verified"])
            self.assertTrue(s_w4["sha256_verified"])
            self.assertEqual(s_w4["gdn_layers"], 3)
            self.assertEqual(s_w4["gqa_layers"], 1)

            # Pack identical checkpoint with pre-folded RMSNorm (+1 baked in, flag cleared)
            s_fold = packer.pack_hf_qwen35_to_q4rf(
                hf_dir,
                p_w4_folded,
                body_qtype_name="w4_g64",
                head_qtype_name="q8_row",
                embed_qtype_name="auto",
                pruned_vocab_size=64,
                fold_rmsnorm_plus_one=True,
            )
            self.assertTrue(s_fold["verified"])
            v_w4 = packer.verify_q4rf_file(p_w4)
            v_fold = packer.verify_q4rf_file(p_w4_folded)
            self.assertNotEqual(v_w4["flags"] & packer.Q4_RF_FLAG_RMSNORM_PLUS_ONE, 0)
            self.assertEqual(v_fold["flags"] & packer.Q4_RF_FLAG_RMSNORM_PLUS_ONE, 0)

            # Pack Q4_0 untied (F16 embed + Q8_ROW lm_head) + 64-entry pruned vocab map
            s_q40 = packer.pack_hf_qwen35_to_q4rf(
                hf_untied,
                p_q40,
                body_qtype_name="q4_0",
                head_qtype_name="q8_row",
                embed_qtype_name="f16",
                pruned_vocab_size=64,
                tie_embeddings="false",
            )
            self.assertTrue(s_q40["verified"])

            # Pack unpruned full-vocab container
            s_full = packer.pack_hf_qwen35_to_q4rf(
                hf_dir,
                p_full,
                body_qtype_name="w4_g64",
                head_qtype_name="q8_row",
                pruned_vocab_size=None,
            )
            self.assertTrue(s_full["verified"])
            v_full = packer.verify_q4rf_file(p_full)
            self.assertFalse(v_full["has_pruned_vocab_map"])

            # Verify fail-closed rejection on 1-byte header CRC32 tamper & 1-byte payload SHA-256 tamper
            orig_bytes = p_w4.read_bytes()
            p_bad_hdr = tdp / "bad_hdr.q4rf"
            bad_hdr = bytearray(orig_bytes)
            bad_hdr[16] ^= 0x01
            p_bad_hdr.write_bytes(bytes(bad_hdr))
            with self.assertRaises(ValueError):
                packer.verify_q4rf_file(p_bad_hdr)

            p_bad_pay = tdp / "bad_payload.q4rf"
            bad_pay = bytearray(orig_bytes)
            bad_pay[-17] ^= 0x80
            p_bad_pay.write_bytes(bytes(bad_pay))
            with self.assertRaises(ValueError):
                packer.verify_q4rf_file(p_bad_pay)

            # Execute LIVE compiled C11 binary `src_reflex/build/q4-reflex-cpu`!
            self.assertIsNotNone(
                cmd_info,
                "Expected src_reflex/build/q4-reflex-cpu to be available for live ABI verification",
            )
            assert cmd_info is not None
            cmd_prefix, _bin_path = cmd_info

            for label, mp in (
                ("w4_g64_tied", p_w4),
                ("w4_g64_folded", p_w4_folded),
                ("q4_0_untied", p_q40),
                ("full_vocab", p_full),
            ):
                r_ver = _run_reflex_cli(cmd_prefix, mp, ["--verify-only", "--json"])
                self.assertEqual(r_ver.returncode, 0, f"{label} --verify-only failed: {r_ver.stderr}")
                j_ver = json.loads(r_ver.stdout)
                self.assertTrue(j_ver["sha256_ok"], f"{label} sha256_ok false: {j_ver}")
                self.assertEqual(j_ver["model_bytes"], mp.stat().st_size)

            def _parse_generated_tokens(stdout: str) -> list[int]:
                for line in stdout.splitlines():
                    if line.startswith("generated ("):
                        _, rhs = line.split(":", 1)
                        return [int(tok) for tok in rhs.strip().split() if tok]
                raise AssertionError(f"Missing 'generated (...):' line in CLI output:\n{stdout}")

            # Generate tokens on both RMSNorm+1 flag vs pre-folded and verify exact greedy parity!
            r_txt1 = _run_reflex_cli(
                cmd_prefix,
                p_w4,
                ["--tokens", "1,3,4,5", "--max-tokens", "8", "--threads", "2"],
            )
            self.assertEqual(r_txt1.returncode, 0, f"w4_g64 generate failed: {r_txt1.stderr}")
            toks1 = _parse_generated_tokens(r_txt1.stdout)
            self.assertGreaterEqual(len(toks1), 1)

            r_txt2 = _run_reflex_cli(
                cmd_prefix,
                p_w4_folded,
                ["--tokens", "1,3,4,5", "--max-tokens", "8", "--threads", "2"],
            )
            self.assertEqual(r_txt2.returncode, 0, f"w4_g64_folded generate failed: {r_txt2.stderr}")
            toks2 = _parse_generated_tokens(r_txt2.stdout)
            self.assertEqual(
                toks1,
                toks2,
                "RMSNORM_PLUS_ONE flag vs pre-folded +1 must produce identical greedy tokens!",
            )

            # Verify JSON stats & strictly zero-malloc decode on W4_G64 and Q4_0
            r_gen1 = _run_reflex_cli(
                cmd_prefix,
                p_w4,
                ["--tokens", "1,3,4,5", "--max-tokens", "8", "--threads", "2", "--json"],
            )
            self.assertEqual(r_gen1.returncode, 0, f"w4_g64 json generate failed: {r_gen1.stderr}")
            j_gen1 = json.loads(r_gen1.stdout)
            self.assertTrue(j_gen1["sha256_ok"])
            self.assertEqual(j_gen1["decode_allocs"], 0)
            self.assertEqual(j_gen1["prefill_tokens"], 4)
            self.assertGreaterEqual(j_gen1["decode_tokens"], 1)

            r_gen3 = _run_reflex_cli(
                cmd_prefix,
                p_q40,
                ["--tokens", "1,3,4,5", "--max-tokens", "6", "--threads", "2", "--json"],
            )
            self.assertEqual(r_gen3.returncode, 0, f"q4_0 generate failed: {r_gen3.stderr}")
            j_gen3 = json.loads(r_gen3.stdout)
            self.assertTrue(j_gen3["sha256_ok"])
            self.assertEqual(j_gen3["decode_allocs"], 0)
            self.assertEqual(j_gen3["prefill_tokens"], 4)
            self.assertGreaterEqual(j_gen3["decode_tokens"], 1)

            # Confirm C binary rejects BOTH tampered containers fail-closed
            r_bh = _run_reflex_cli(cmd_prefix, p_bad_hdr, ["--verify-only"])
            self.assertNotEqual(r_bh.returncode, 0, "C binary accepted header-CRC-corrupted .q4rf!")
            r_bp = _run_reflex_cli(cmd_prefix, p_bad_pay, ["--verify-only"])
            self.assertNotEqual(r_bp.returncode, 0, "C binary accepted SHA-256-corrupted .q4rf!")

    def test_optional_real_qwen4_vocab_64k_pruning(self) -> None:
        env_vj = os.environ.get("QWEN4_VOCAB_JSON")
        if not env_vj or not Path(env_vj).is_file():
            self.skipTest("Set QWEN4_VOCAB_JSON to run full 248,320 -> 65,536 real-vocab check")
        vmap, info = packer.build_pruned_vocab_map(
            vocab_size=packer.QWEN35_08B_VOCAB,
            pruned_vocab_size=packer.QWEN35_08B_PRUNED_VOCAB,
            vocab_json_path=Path(env_vj),
            required_token_ids=(
                packer.QWEN35_08B_BOS_ID,
                packer.QWEN35_08B_EOS_ID,
                packer.QWEN35_08B_PAD_ID,
            ),
        )
        self.assertEqual(vmap.shape, (65_536,))
        self.assertEqual(info["arabic_pinned_pct"], 100.0)
        self.assertEqual(info["arabic_pinned_count"], 8826)

    def test_hw_quant_reflex_hygiene_and_cli(self) -> None:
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
            [sys.executable, str(THIS_DIR / "pack_qwen35_q4rf.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)

        r_est = subprocess.run(
            [sys.executable, str(THIS_DIR / "pack_qwen35_q4rf.py"), "--estimate-qwen35-08b"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_est.returncode, 0, r_est.stderr)
        est = json.loads(r_est.stdout)
        self.assertEqual(est["model"], "Qwen/Qwen3.5-0.8B")


if __name__ == "__main__":
    unittest.main(verbosity=2)
