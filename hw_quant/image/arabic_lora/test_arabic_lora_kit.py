#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_arabic_lora_kit.py — Deterministic Unit & Round-Trip Tests for the
`Ming-Image-0.2-Design` Arabic Typography LoRA Kit (`hw_quant/image/arabic_lora/`).

NOTE (Rule #1 Guardrail): Synthetic mock tensors and rendered samples in this test suite
are strictly for verifying Arabic contextual shaping/BiDi correctness, dataset determinism,
0-error LoRA merge math, FP8_E4M3 container parity, and Waraqa OCR CER gating — never as
model-quality claims.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
IMAGE_DIR = THIS_DIR.parent
for p in (str(THIS_DIR), str(IMAGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ceiling_check_ming02_arabic as cc  # noqa: E402
import gen_arabic_typo_dataset as ds  # noqa: E402
import merge_lora_into_ming02_fp8 as mg  # noqa: E402
import pack_image_q4img as pk  # noqa: E402
import train_ming02_arabic_lora as tr  # noqa: E402


def _seeded_bf16(rng: np.random.Generator, shape: Tuple[int, ...], std: float = 0.04) -> torch.Tensor:
    return torch.from_numpy(rng.normal(0.0, std, size=shape).astype(np.float32)).to(torch.bfloat16)


class _ToyMingS3DiT(nn.Module):
    """Minimal mock mimicking real `Ming-Image-0.2-Design` LoRA target module names."""

    def __init__(self, cap_dim: int = 32, dim: int = 64) -> None:
        super().__init__()
        self.cap_embedder = nn.ModuleList([nn.Identity(), nn.Linear(cap_dim, dim, bias=False)])
        self.context_refiner = nn.ModuleList([self._make_block(dim)])
        self.layers = nn.ModuleList([self._make_block(dim)])

    @staticmethod
    def _make_block(dim: int) -> nn.Module:
        blk = nn.Module()
        attn = nn.Module()
        attn.to_q = nn.Linear(dim, dim, bias=False)
        attn.to_k = nn.Linear(dim, dim, bias=False)
        attn.to_v = nn.Linear(dim, dim, bias=False)
        attn.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        blk.attention = attn
        return blk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cap_embedder[1](x)
        for blk in (self.context_refiner[0], self.layers[0]):
            q = blk.attention.to_q(h)
            k = blk.attention.to_k(h)
            v = blk.attention.to_v(h)
            h = h + blk.attention.to_out[0](torch.tanh(q + k) * v)
        return h


class TestArabicLoraKit(unittest.TestCase):
    """Comprehensive deterministic verification of Arabic shaping, dataset, LoRA, merge, and OCR CER."""

    def test_01_arabic_contextual_shaping_ligatures_and_bidi(self) -> None:
        """Verify exact contextual Arabic letter joining, mandatory لا ligatures, RTL BiDi, and LTR digits."""
        # 1. Exact per-codepoint contextual shaping of "طريق الملك فهد"
        #    طريق: ط(init FEC3) ر(fin FEAE) ي(init FEF3) ق(fin FED6)
        #    الملك: ا(iso FE8D) ل(init FEDF) م(med FEE4) ل(med FEE0) ك(fin FEDA)
        #    فهد:  ف(init FED3) ه(med FEEC) د(fin FEAA)
        shaped_riyadh = ds.shape_arabic_logical("طريق الملك فهد")
        exp_tariq = "\uFEC3\uFEAE\uFEF3\uFED6"
        exp_malik = "\uFE8D\uFEDF\uFEE4\uFEE0\uFEDA"
        exp_fahd = "\uFED3\uFEEC\uFEAA"
        self.assertEqual(shaped_riyadh, f"{exp_tariq} {exp_malik} {exp_fahd}")

        # Exact RTL visual order: words & letters reversed right-to-left
        vis_riyadh = ds.arabic_visual_order("طريق الملك فهد")
        self.assertEqual(vis_riyadh, f"{exp_fahd[::-1]} {exp_malik[::-1]} {exp_tariq[::-1]}")

        # 2. "قهوة عربية" and "هارموني"
        shaped_coffee = ds.shape_arabic_logical("قهوة عربية")
        self.assertEqual(shaped_coffee, "\uFED7\uFEEC\uFEEE\uFE93 \uFECB\uFEAE\uFE91\uFEF4\uFE94")
        shaped_harmony = ds.shape_arabic_logical("هارموني")
        self.assertEqual(shaped_harmony, "\uFEEB\uFE8E\uFEAD\uFEE3\uFEEE\uFEE7\uFEF2")

        # 3. Mandatory Lam-Alef ligatures (isolated & right-joined final, all 4 variants + transparent diacritics!)
        self.assertEqual(ds.shape_arabic_logical("لا"), "\uFEFB")
        self.assertEqual(ds.shape_arabic_logical("لأ"), "\uFEF7")
        self.assertEqual(ds.shape_arabic_logical("لإ"), "\uFEF9")
        self.assertEqual(ds.shape_arabic_logical("لآ"), "\uFEF5")
        # In "سلام": س(init FEB3) + لا(final FEFC) + م(iso FEE1)
        self.assertEqual(ds.shape_arabic_logical("سلام"), "\uFEB3\uFEFC\uFEE1")
        # In "الإسلام": ا(iso) + لإ(final FEFA because preceded? No, ا is R so لإ is iso FEF9!) + س(init) + لا(final) + م(iso)
        self.assertEqual(ds.shape_arabic_logical("الإسلام"), "\uFE8D\uFEF9\uFEB3\uFEFC\uFEE1")
        # In "بلآ": ب(init FE91) + لآ(final FEF6)
        self.assertEqual(ds.shape_arabic_logical("بلآ"), "\uFE91\uFEF6")
        # Diacritics between ل and ا are transparent to ligature collapse and preserved!
        self.assertEqual(ds.shape_arabic_logical("سَلَام"), "\uFEB3\u064E\uFEFC\u064E\uFEE1")

        # 4. Eastern Arabic-Indic (٠-٩) & Western (0-9) digits remain strictly LTR inside RTL lines!
        vis_riyadh_2026 = ds.arabic_visual_order("الرياض ٢٠٢٦")
        exp_ar_riyadh = ds.shape_arabic_logical("الرياض")[::-1]
        self.assertEqual(vis_riyadh_2026, f"٢٠٢٦ {exp_ar_riyadh}")
        self.assertTrue(vis_riyadh_2026.startswith("٢٠٢٦ "))  # NEVER reversed to ٦٢٠٢!

        vis_riyadh_w2026 = ds.arabic_visual_order("الرياض 2026")
        self.assertEqual(vis_riyadh_w2026, f"2026 {exp_ar_riyadh}")

        self.assertEqual(ds.arabic_visual_order("٠١٢٣٤٥٦٧٨٩"), "٠١٢٣٤٥٦٧٨٩")
        self.assertEqual(ds.arabic_visual_order("0123456789"), "0123456789")

        # 5. Mixed Arabic + Latin signage line preserves multi-word English LTR intact
        vis_mixed = ds.arabic_visual_order("طريق الملك فهد - King Fahd Rd 2026")
        self.assertIn("King Fahd Rd 2026", vis_mixed)
        self.assertIn(exp_tariq[::-1], vis_mixed)

    def test_02_dataset_generator_rendering_metadata_and_determinism(self) -> None:
        """Verify synthetic Arabic signage rendering across all 6 templates, metadata JSONL, determinism, and --dry-run."""
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "run1"
            d2 = Path(td) / "run2"
            s1 = ds.generate_dataset(out_dir=d1, num_samples=12, resolution=256, seed=1455, dry_run=False)
            s2 = ds.generate_dataset(out_dir=d2, num_samples=12, resolution=256, seed=1455, dry_run=False)

            self.assertEqual(s1["num_samples"], 12)
            self.assertGreaterEqual(s1["eastern_digit_samples"], 4)
            self.assertGreaterEqual(s1["western_digit_samples"], 1)
            self.assertGreaterEqual(len(s1["scene_counts"]), 4)

            rows1 = [json.loads(ln) for ln in (d1 / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            rows2 = [json.loads(ln) for ln in (d2 / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows1), 12)
            self.assertEqual(rows1, rows2)  # 100% deterministic metadata + pixel SHA-256!

            # Verify canonical signage entries exist and rendered PNGs are valid, non-blank, high-contrast images
            expected_texts = {r["expected_arabic_text"] for r in rows1}
            for must_have in ("طريق الملك فهد", "قهوة عربية", "الرياض ٢٠٢٦", "هارموني", "٠١٢٣٤٥٦٧٨٩", "0123456789"):
                self.assertIn(must_have, expected_texts)

            for r in rows1:
                img_path = d1 / r["image_path"]
                self.assertTrue(img_path.is_file())
                with Image.open(img_path) as im:
                    self.assertEqual(im.size, (256, 256))
                    arr = np.asarray(im, dtype=np.float32)
                self.assertGreater(float(arr.std()), 10.0, f"Sample {r['id']} appears blank/flat")
                self.assertIn(r["expected_arabic_text"], r["prompt_en_ar"])
                self.assertEqual(len(r["panel_bbox_norm"]), 4)

            # CLI --dry-run exits 0 and creates no output directory
            dry_dir = Path(td) / "dry_only"
            rc = ds.main(["--out-dir", str(dry_dir), "--num-samples", "8", "--dry-run"])
            self.assertEqual(rc, 0)
            self.assertFalse(dry_dir.exists())

    def test_03_rank32_lora_plan_anchor_reg_and_training_smoke(self) -> None:
        """Verify exact Ming-0.2 Rank-32 LoRA target counts, O(r^2(N+K)) Frobenius norm, anchor reg, and export."""
        p_attn = tr.build_lora_plan(preset="attn_context", rank=32, alpha=32.0)
        self.assertEqual(p_attn["target_layer_count"], 129)  # 1 cap_embedder + (2 refiner + 30 layers) * 4 attn
        self.assertEqual(p_attn["trainable_params"], 31_662_080)
        self.assertEqual(p_attn["runtime_ram_overhead_after_merge_bytes"], 0)
        self.assertEqual(p_attn["runtime_latency_overhead_after_merge_ms"], 0.0)

        p_ffn = tr.build_lora_plan(preset="attn_context_ffn", rank=32, alpha=32.0)
        self.assertEqual(p_ffn["target_layer_count"], 225)
        self.assertEqual(p_ffn["trainable_params"], 74_915_840)

        # CLI --dry-run exits 0
        self.assertEqual(tr.main(["--preset", "attn_context", "--rank", "32", "--dry-run"]), 0)

        # Verify fast O(r^2(N+K)) Frobenius norm matches brute-force ||(alpha/r) B @ A||_F^2 to < 1e-5 rel err
        torch.manual_seed(1455)
        lin = nn.Linear(96, 128, bias=False)
        lora_lin = tr.MingLoRALinear(lin, rank=16, alpha=24.0)
        with torch.no_grad():
            lora_lin.lora_B.normal_(0.0, 0.05)
        fast_frob = float(lora_lin.frobenius_norm_sq().item())
        exact_dw = lora_lin.scaling * (lora_lin.lora_B @ lora_lin.lora_A)
        brute_frob = float(torch.sum(exact_dw * exact_dw).item())
        self.assertLess(abs(fast_frob - brute_frob) / max(brute_frob, 1e-12), 1e-5)

        # Synthetic micro-training smoke test with frozen-base anchor-preservation regularization
        torch.manual_seed(2026)
        toy = _ToyMingS3DiT(cap_dim=32, dim=64)
        stems = [
            "cap_embedder.1",
            "context_refiner.0.attention.to_q",
            "context_refiner.0.attention.to_k",
            "context_refiner.0.attention.to_v",
            "context_refiner.0.attention.to_out.0",
            "layers.0.attention.to_q",
            "layers.0.attention.to_k",
            "layers.0.attention.to_v",
            "layers.0.attention.to_out.0",
        ]
        adapters = tr.inject_ming_lora(toy, target_stems=stems, rank=8, alpha=8.0)
        self.assertEqual(len(adapters), 9)
        self.assertTrue(all(not p.requires_grad for m in adapters.values() for p in m.base.parameters()))

        x_ar = torch.randn(4, 32)
        target_ar = torch.randn(4, 64)
        x_anc = torch.randn(4, 32)
        batches = [(x_ar, target_ar, x_anc) for _ in range(15)]
        hist = tr.run_lora_training_steps(toy, adapters, batches, lr=2e-2, lambda_anchor=0.5, lambda_frob=1e-4)
        self.assertEqual(len(hist), 15)
        self.assertLess(hist[-1]["loss_arabic"], hist[0]["loss_arabic"] * 0.35)
        self.assertLess(hist[-1]["loss_anchor"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            lora_out = Path(td) / "toy_ar_lora.safetensors"
            exp = tr.export_lora_safetensors(adapters, lora_out, dtype=torch.bfloat16)
            self.assertEqual(exp["adapter_count"], 9)
            self.assertEqual(exp["tensor_count"], 27)  # 9 * (lora_A, lora_B, alpha)
            with safe_open(str(lora_out), framework="pt", device="cpu") as f:
                keys = set(f.keys())
            self.assertIn("layers.0.attention.to_q.lora_A.weight", keys)
            self.assertIn("layers.0.attention.to_q.lora_B.weight", keys)
            self.assertIn("layers.0.attention.to_q.alpha", keys)

    def test_04_offline_lora_merge_zero_error_and_fp8_q4img_roundtrip(self) -> None:
        """Verify 0-error FP32 LoRA merge math (max_abs_err < 1e-6) and +0 B FP8_E4M3 .q4img pack parity."""
        rng = np.random.default_rng(14554)
        h, mlp, rank, alpha = 512, 1024, 32, 48.0
        with tempfile.TemporaryDirectory() as td:
            base_dir = Path(td) / "ming02_base"
            base_dir.mkdir(parents=True)
            sd_base: Dict[str, torch.Tensor] = {
                "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h, 64)),
                "cap_embedder.1.weight": _seeded_bf16(rng, (h, 512)),
                "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h, 256)),
                "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (2 * h, h)),
                "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h)),
                "context_refiner.0.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                "context_refiner.0.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                "context_refiner.0.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                "context_refiner.0.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.adaLN_modulation.0.weight": _seeded_bf16(rng, (4 * h, 256)),
                "layers.0.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.feed_forward.w1.weight": _seeded_bf16(rng, (mlp, h)),
                "layers.0.feed_forward.w3.weight": _seeded_bf16(rng, (mlp, h)),
                "layers.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
            }
            base_st = base_dir / "diffusion_pytorch_model.safetensors"
            save_file(sd_base, str(base_st))

            # Build Rank-32 Arabic LoRA targeting cap_embedder.1 + context_refiner.0 + layers.0 attention
            lora_stems = [
                "cap_embedder.1",
                "context_refiner.0.attention.to_q",
                "context_refiner.0.attention.to_out.0",
                "layers.0.attention.to_q",
                "layers.0.attention.to_k",
                "layers.0.attention.to_v",
                "layers.0.attention.to_out.0",
            ]
            sd_lora: Dict[str, torch.Tensor] = {}
            for st in lora_stems:
                n_rows, k_cols = sd_base[f"{st}.weight"].shape
                sd_lora[f"{st}.lora_A.weight"] = torch.from_numpy(rng.normal(0.0, 0.02, size=(rank, k_cols)).astype(np.float32))
                sd_lora[f"{st}.lora_B.weight"] = torch.from_numpy(rng.normal(0.0, 0.02, size=(n_rows, rank)).astype(np.float32))
                sd_lora[f"{st}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
            lora_path = Path(td) / "ming02_arabic_r32.safetensors"
            save_file(sd_lora, str(lora_path))

            # 1. Exact 0-error FP32 offline merge check (`max_abs_err < 1e-6`)
            merged_fp32_dir = Path(td) / "merged_fp32"
            rep32 = mg.merge_lora_into_checkpoint(
                base_src=base_dir,
                lora_path=lora_path,
                out_dir=merged_fp32_dir,
                lora_scale=1.0,
                out_dtype="fp32",
            )
            self.assertEqual(rep32["merged_layer_count"], len(lora_stems))
            self.assertEqual(rep32["unmatched_lora_count"], 0)
            self.assertEqual(rep32["runtime_ram_overhead_bytes"], 0)
            self.assertEqual(rep32["runtime_latency_overhead_ms"], 0.0)

            scale = alpha / float(rank)
            with safe_open(str(merged_fp32_dir / "diffusion_pytorch_model.safetensors"), framework="pt", device="cpu") as f:
                for st in lora_stems:
                    got = f.get_tensor(f"{st}.weight")
                    ref = sd_base[f"{st}.weight"].float() + scale * (sd_lora[f"{st}.lora_B.weight"] @ sd_lora[f"{st}.lora_A.weight"])
                    max_err = float((got - ref).abs().max().item())
                    self.assertLess(max_err, 1e-6, f"Merge error {max_err} >= 1e-6 on {st}")
                # Unmodified weights remain bit-exact
                untouched = f.get_tensor("layers.0.feed_forward.w2.weight")
                self.assertTrue(torch.equal(untouched, sd_base["layers.0.feed_forward.w2.weight"]))

            # 2. Fail-closed guard when 0 LoRA stems match
            bad_lora = Path(td) / "unmatched_lora.safetensors"
            save_file(
                {
                    "nonexistent.layer.lora_A.weight": torch.zeros((4, 16), dtype=torch.float32),
                    "nonexistent.layer.lora_B.weight": torch.zeros((16, 4), dtype=torch.float32),
                },
                str(bad_lora),
            )
            with self.assertRaises(ValueError):
                mg.merge_lora_into_checkpoint(
                    base_src=base_dir,
                    lora_path=bad_lora,
                    out_dir=Path(td) / "should_fail",
                )

            # 3. Pack unmerged vs LoRA-merged into FP8_E4M3 .q4img -> EXACT +0 B container overhead & verify PASS!
            q4_unmerged = Path(td) / "ming02_base_fp8.q4img"
            q4_merged_direct = Path(td) / "ming02_ar_direct_fp8.q4img"
            q4_merged_offline = Path(td) / "ming02_ar_offline_fp8.q4img"
            merged_bf16_dir = Path(td) / "merged_bf16"
            mg.merge_lora_into_checkpoint(
                base_src=base_dir,
                lora_path=lora_path,
                out_dir=merged_bf16_dir,
                out_dtype="bf16",
            )
            p_base = mg.pack_merged_ming02_fp8(src_path=base_dir, out_q4img=q4_unmerged, lora_path=None)
            p_dir = mg.pack_merged_ming02_fp8(src_path=base_dir, out_q4img=q4_merged_direct, lora_path=lora_path)
            p_off = mg.pack_merged_ming02_fp8(src_path=merged_bf16_dir, out_q4img=q4_merged_offline, lora_path=None)

            self.assertEqual(p_base["verify"]["status"], "PASS")
            self.assertEqual(p_dir["verify"]["status"], "PASS")
            self.assertEqual(p_off["verify"]["status"], "PASS")
            self.assertEqual(p_dir["pack_summary"]["total_file_bytes"], p_base["pack_summary"]["total_file_bytes"])
            self.assertEqual(p_off["pack_summary"]["total_file_bytes"], p_base["pack_summary"]["total_file_bytes"])
            self.assertEqual(p_dir["pack_summary"]["payload_sha256"], p_off["pack_summary"]["payload_sha256"])
            self.assertNotEqual(p_dir["pack_summary"]["payload_sha256"], p_base["pack_summary"]["payload_sha256"])
            self.assertGreaterEqual(p_dir["verify"]["ref_cos_min"], 0.999)
            self.assertEqual(p_dir["pack_summary"]["license"], "MIT")
            self.assertTrue(p_dir["pack_summary"]["commercial_ok"])

            # 4. CLI --dry-run exits 0
            self.assertEqual(mg.main(["--dry-run"]), 0)

    def test_05_waraqa_ocr_cer_hook_and_tokenizer_ceiling_audit(self) -> None:
        """Verify Waraqa OCR CER hook (exact, NFKC, diacritics, typo/digit fail) and tokenizer ceiling audit."""
        # 1. Waraqa OCR CER verification hook
        exact_samples = [
            {"id": "t01", "image_path": "t01.png", "expected_arabic_text": "طريق الملك فهد", "predicted_arabic_text": "طريق الملك فهد"},
            {"id": "t02", "image_path": "t02.png", "expected_arabic_text": "قهوة عربية", "predicted_arabic_text": ds.shape_arabic_logical("قهوة عربية")},
            {"id": "t03", "image_path": "t03.png", "expected_arabic_text": "الرياض ٢٠٢٦", "predicted_arabic_text": "الرِّيَاض ٢٠٢٦"},
            {"id": "t04", "image_path": "t04.png", "expected_arabic_text": "هارموني", "predicted_arabic_text": "هارموني"},
            {"id": "t05", "image_path": "t05.png", "expected_arabic_text": "٠١٢٣٤٥٦٧٨٩", "predicted_arabic_text": "٠١٢٣٤٥٦٧٨٩"},
        ]
        rep_ok = mg.verify_arabic_signage_cer(exact_samples, max_cer=0.0)
        self.assertEqual(rep_ok["status"], "PASS")
        self.assertEqual(rep_ok["corpus_cer"], 0.0)
        self.assertEqual(rep_ok["exact_match_rate"], 1.0)

        # Garbled Arabic letter or wrong Eastern digit MUST FAIL strict CER=0.0 gate!
        garbled_samples = [
            {"id": "bad1", "image_path": "b1.png", "expected_arabic_text": "الرياض ٢٠٢٦", "predicted_arabic_text": "الرياض ٢٠٢٥"},
            {"id": "bad2", "image_path": "b2.png", "expected_arabic_text": "طريق الملك فهد", "predicted_arabic_text": "طريق الملك فهر"},
        ]
        rep_fail = mg.verify_arabic_signage_cer(garbled_samples, max_cer=0.0)
        self.assertEqual(rep_fail["status"], "FAIL")
        self.assertGreater(rep_fail["corpus_cer"], 0.0)
        self.assertEqual(rep_fail["exact_match_count"], 0)

        # Pluggable callable OCR hook test + CLI JSONL path
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "ocr_preds.jsonl"
            jpath.write_text("\n".join(json.dumps(s, ensure_ascii=False) for s in exact_samples) + "\n", encoding="utf-8")
            self.assertEqual(mg.main(["--verify-ocr-jsonl", str(jpath), "--max-cer", "0.0"]), 0)

            rep_cb = mg.verify_arabic_signage_cer(
                [{"id": "cb1", "image_path": "sign.png", "expected_arabic_text": "طريق الملك فهد"}],
                ocr_fn=lambda _p: "طريق الملك فهد",
                max_cer=0.0,
            )
            self.assertEqual(rep_cb["status"], "PASS")

        # 2. Tokenizer ceiling check audit (offline synthetic WordLevel/BPE tokenizer JSON + CLI --dry-run)
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder

        tok = Tokenizer(BPE())
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        from tokenizers.trainers import BpeTrainer

        trainer = BpeTrainer(
            vocab_size=512,
            min_frequency=1,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>"],
        )
        tok.train_from_iterator([t for _, t in cc.CANONICAL_ARABIC_PROBES] * 3, trainer=trainer)
        audit = cc.audit_tokenizer_arabic_ceiling(tok.to_str(), unk_token=None)
        self.assertEqual(audit["verdict"], "PASS_FEASIBLE")
        self.assertEqual(audit["total_unk"], 0)
        self.assertTrue(audit["all_exact_roundtrip"])
        self.assertGreater(audit["arabic_vocab_tokens"], 0)
        self.assertEqual(cc.main(["--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
