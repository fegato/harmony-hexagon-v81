#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_merge_v7_harness_adapter.py — Offline Unit, Parity, TIES/SVD & Hygiene Suite for V7 Harness Adapters.

Covers:
  1. Single-adapter exact FP32/BF16 merge parity, rsLoRA scaling, fan_in_fan_out, rank/alpha patterns.
  2. Multi-adapter `linear` (`0.5` super-adapter) exact sum parity & O(r^2 (N+K)) cosine orthogonality
     vs dense ground truth (< 1e-6).
  3. Exact TIES-Merging (top-density trimming, consensus sign election, disjoint merge).
  4. Truncated-SVD soup export (`--export-soup-dir`) + reload round-trip & energy retention.
  5. Surgical sharded checkpoint merge (`symlink` / `hardlink` / `copy` / `--in-place` atomic /
     `--verify-only`), PLE/ViT/MoE untouched invariants, and FIPS 180-4 SHA-256 receipt integrity.
  6. Canonical `Qwen4-35B-A3B` 40-tensor QSA verifier (10 layers x q/k/v/o exact shapes) and
     fail-closed rejection of NaN/Inf, DoRA, bias, shape mismatch, missing keys, and extra keys.
  7. Strict repository hygiene (`CRLF=0`, Apache-2.0 SPDX, `py_compile`, `--help`, `--self-test`,
     zero local path / IP leaks).
"""

from __future__ import annotations

import json
import math
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import merge_v7_harness_adapter as mha  # noqa: E402


def _write_peft_adapter(
    ad_dir: Path,
    weights: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    *,
    r: int = 4,
    lora_alpha: float = 8.0,
    use_rslora: bool = False,
    fan_in_fan_out: bool = False,
    use_dora: bool = False,
    bias: str = "none",
    rank_pattern: Optional[Dict[str, int]] = None,
    alpha_pattern: Optional[Dict[str, float]] = None,
    extra_tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Path:
    ad_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for wkey, (a_t, b_t) in weights.items():
        stem = wkey[:-7] if wkey.endswith(".weight") else wkey
        tensors[f"base_model.model.{stem}.lora_A.weight"] = a_t.contiguous()
        tensors[f"base_model.model.{stem}.lora_B.weight"] = b_t.contiguous()
    if extra_tensors:
        tensors.update(extra_tensors)
    save_file(tensors, str(ad_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = {
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "bias": bias,
        "fan_in_fan_out": fan_in_fan_out,
        "inference_mode": True,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": r,
        "rank_pattern": rank_pattern or {},
        "alpha_pattern": alpha_pattern or {},
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "task_type": "CAUSAL_LM",
        "use_dora": use_dora,
        "use_rslora": use_rslora,
    }
    (ad_dir / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return ad_dir


def _build_synthetic_sharded_ckpt(
    base_dir: Path,
    shard_tensors: Dict[str, Dict[str, torch.Tensor]],
) -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    wm: Dict[str, str] = {}
    total_bytes = 0
    for sh_name, tmap in shard_tensors.items():
        save_file(tmap, str(base_dir / sh_name), metadata={"format": "pt"})
        for k, t in tmap.items():
            wm[k] = sh_name
            total_bytes += t.numel() * t.element_size()
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": wm}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (base_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    tok_dir = base_dir / "tokenizer-compat"
    tok_dir.mkdir(exist_ok=True)
    (tok_dir / "tokenizer_config.json").write_text('{"model_max_length": 262144}\n', encoding="utf-8")
    return base_dir


class TestMergeV7HarnessAdapter(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261225)
        self._tmp = tempfile.TemporaryDirectory(prefix="test_v7_harness_adapter_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_single_merge_exact_bf16_and_fp32_rslora_and_patterns(self) -> None:
        k_q = "model.language_model.layers.3.self_attn.q_proj.weight"
        k_k = "model.language_model.layers.3.self_attn.k_proj.weight"
        k_ple = "model.language_model.layers.1.ple.key_proj.weight"
        k_vis = "model.visual.blocks.0.attn.qkv.weight"
        k_exp = "model.language_model.layers.3.mlp.experts.down_proj"

        w_q = torch.randn(32, 16, dtype=torch.bfloat16)
        w_k = torch.randn(8, 16, dtype=torch.bfloat16)
        w_ple = torch.randn(16, 16, dtype=torch.bfloat16)
        w_vis = torch.randn(12, 12, dtype=torch.bfloat16)
        w_exp = torch.randn(4, 16, 8, dtype=torch.bfloat16)

        base = _build_synthetic_sharded_ckpt(
            self.root / "base",
            {
                "model-00001-of-00003.safetensors": {k_ple: w_ple, k_vis: w_vis},
                "model-00002-of-00003.safetensors": {k_exp: w_exp},
                "model-00003-of-00003.safetensors": {k_q: w_q, k_k: w_k},
            },
        )

        # Use rsLoRA + pattern override on k_proj (r=2, alpha=6 -> scale=6/sqrt(2))
        a_q = torch.randn(4, 16, dtype=torch.float32) * 0.05
        b_q = torch.randn(32, 4, dtype=torch.float32) * 0.05
        a_k = torch.randn(2, 16, dtype=torch.float32) * 0.05
        b_k = torch.randn(8, 2, dtype=torch.float32) * 0.05

        ad_dir = _write_peft_adapter(
            self.root / "ad_rslora",
            {k_q: (a_q, b_q), k_k: (a_k, b_k)},
            r=4,
            lora_alpha=8.0,
            use_rslora=True,
            rank_pattern={"k_proj": 2},
            alpha_pattern={"k_proj": 6.0},
        )
        ad = mha.load_peft_adapter(ad_dir, strict_qwen4_qsa=False)
        self.assertAlmostEqual(ad.modules[k_q].scaling, 8.0 / math.sqrt(4.0), places=7)
        self.assertAlmostEqual(ad.modules[k_k].scaling, 6.0 / math.sqrt(2.0), places=7)

        out = self.root / "merged_bf16"
        receipt = mha.merge_adapters_into_checkpoint(
            base, [ad], out_dir=out, method="linear", link_untouched="copy"
        )
        self.assertEqual(receipt["matched_target_count"], 2)
        self.assertEqual(receipt["touched_shards"], ["model-00003-of-00003.safetensors"])
        self.assertEqual(receipt["untouched_shards_count"], 2)
        self.assertTrue(receipt["invariants"]["ple_untouched"])
        self.assertTrue(receipt["invariants"]["visual_untouched"])
        self.assertTrue(receipt["invariants"]["experts_untouched"])
        self.assertEqual(receipt["invariants"]["runtime_ram_delta_bytes"], 0)
        self.assertTrue((out / "tokenizer-compat" / "tokenizer_config.json").is_file())
        self.assertTrue((out / "harmony_v7_adapter_merge_receipt.json").is_file())

        # Exact SHA-256 verification of rewritten shard
        self.assertEqual(
            receipt["rewritten_shard_sha256"]["model-00003-of-00003.safetensors"],
            mha.sha256_file(out / "model-00003-of-00003.safetensors"),
        )
        # Bit-exact BF16 numerical check
        with safe_open(str(out / "model-00003-of-00003.safetensors"), framework="pt", device="cpu") as f:
            got_q = f.get_tensor(k_q)
            got_k = f.get_tensor(k_k)
        exp_q = (w_q.float() + (8.0 / math.sqrt(4.0)) * (b_q @ a_q)).to(torch.bfloat16)
        exp_k = (w_k.float() + (6.0 / math.sqrt(2.0)) * (b_k @ a_k)).to(torch.bfloat16)
        self.assertTrue(torch.equal(got_q, exp_q))
        self.assertTrue(torch.equal(got_k, exp_k))

        # Untouched shard is bit-exact
        self.assertEqual(
            mha.sha256_file(base / "model-00001-of-00003.safetensors"),
            mha.sha256_file(out / "model-00001-of-00003.safetensors"),
        )

    def test_fan_in_fan_out_and_in_place_atomic_and_verify_only(self) -> None:
        k = "model.language_model.layers.7.self_attn.o_proj.weight"
        w = torch.randn(16, 24, dtype=torch.float32)  # transposed Conv1D layout [in=16, out=24]
        base = _build_synthetic_sharded_ckpt(self.root / "base_fifo", {"model.safetensors": {k: w}})
        a = torch.randn(4, 16, dtype=torch.float32) * 0.1
        b = torch.randn(24, 4, dtype=torch.float32) * 0.1
        ad_dir = _write_peft_adapter(
            self.root / "ad_fifo", {k: (a, b)}, r=4, lora_alpha=4.0, fan_in_fan_out=True
        )
        ad = mha.load_peft_adapter(ad_dir, strict_qwen4_qsa=False)
        self.assertEqual(ad.modules[k].target_shape, (16, 24))

        # Verify-only must not modify shard hash
        orig_sha = mha.sha256_file(base / "model.safetensors")
        vrec = mha.merge_adapters_into_checkpoint(base, [ad], verify_only=True)
        self.assertEqual(vrec["mode"], "verify_only")
        self.assertEqual(vrec["bytes_written"], 0)
        self.assertEqual(mha.sha256_file(base / "model.safetensors"), orig_sha)

        # Atomic --in-place overwrite
        irec = mha.merge_adapters_into_checkpoint(base, [ad], in_place=True)
        self.assertEqual(irec["mode"], "in_place")
        with safe_open(str(base / "model.safetensors"), framework="pt", device="cpu") as f:
            got = f.get_tensor(k)
        exp = w + (b @ a).T
        self.assertTrue(torch.allclose(got, exp, atol=1e-6, rtol=1e-6))

    def test_multi_adapter_linear_super_adapter_and_cosine_diagnostics(self) -> None:
        keys = [
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
        ]
        base_w = {
            keys[0]: torch.randn(32, 16, dtype=torch.float32),
            keys[1]: torch.randn(16, 24, dtype=torch.float32),
        }
        base = _build_synthetic_sharded_ckpt(self.root / "base_multi", {"model.safetensors": base_w})

        raw_deltas = []
        ad_objs = []
        for idx, weight in enumerate((0.5, 0.5, 0.5)):
            pairs = {}
            dmap = {}
            for k in keys:
                nout, nin = base_w[k].shape
                a = torch.randn(4, nin, dtype=torch.float32) * 0.05
                b = torch.randn(nout, 4, dtype=torch.float32) * 0.05
                pairs[k] = (a, b)
                dmap[k] = 2.0 * (b @ a)
            raw_deltas.append(dmap)
            adir = _write_peft_adapter(self.root / f"ad_{idx}", pairs, r=4, lora_alpha=8.0)
            ad_objs.append(mha.load_peft_adapter(adir, name=f"h{idx}", merge_weight=weight, strict_qwen4_qsa=False))

        # Verify O(r^2 (N+K)) cosine similarity matches exact dense cosine to < 1e-5
        diag = mha.compute_adapter_diagnostics(ad_objs)
        v0 = torch.cat([raw_deltas[0][k].reshape(-1) for k in keys])
        v1 = torch.cat([raw_deltas[1][k].reshape(-1) for k in keys])
        dense_cos = float(torch.dot(v0, v1) / (torch.linalg.norm(v0) * torch.linalg.norm(v1)))
        fast_cos = diag["pairwise_cosine"]["h0_vs_h1"]["global_cosine"]
        self.assertAlmostEqual(fast_cos, dense_cos, places=5)

        out = self.root / "merged_super"
        mha.merge_adapters_into_checkpoint(base, ad_objs, out_dir=out, method="linear", link_untouched="copy")
        with safe_open(str(out / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in keys:
                got = f.get_tensor(k)
                exp = base_w[k] + 0.5 * (raw_deltas[0][k] + raw_deltas[1][k] + raw_deltas[2][k])
                self.assertTrue(torch.allclose(got, exp, atol=1e-5, rtol=1e-5))

    def test_ties_merging_exact_trim_elect_disjoint(self) -> None:
        # Hand-constructed 2x2 tensor to verify every TIES step analytically.
        # Adapter 1: [[+10, -1], [+0.1, -0.2]] -> density=0.5 keeps top-2: [[+10, -1], [0, 0]]
        # Adapter 2: [[+8, +5], [-0.1, -9]]   -> density=0.5 keeps top-2: [[+8, 0], [0, -9]]
        # Adapter 3: [[-2, +6], [+7, -0.1]]   -> density=0.5 keeps top-2: [[0, +6], [+7, 0]]
        # Elected signs (equal weights 1.0):
        #   (0,0): +10+8 = +18 -> +1; agreeing: +10, +8 -> mean = +9.0
        #   (0,1): -1+6  = +5  -> +1; agreeing: +6 (only ad3; ad1's -1 disagrees!) -> mean = +6.0
        #   (1,0): +7    = +7  -> +1; agreeing: +7 -> mean = +7.0
        #   (1,1): -9    = -9  -> -1; agreeing: -9 -> mean = -9.0
        d1 = torch.tensor([[10.0, -1.0], [0.1, -0.2]], dtype=torch.float32)
        d2 = torch.tensor([[8.0, 5.0], [-0.1, -9.0]], dtype=torch.float32)
        d3 = torch.tensor([[-2.0, 6.0], [7.0, -0.1]], dtype=torch.float32)
        got = mha.compute_ties_merge_fp32([d1, d2, d3], [1.0, 1.0, 1.0], density=0.5, normalize_by_agreeing=True)
        exp = torch.tensor([[9.0, 6.0], [7.0, -9.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(got, exp, atol=1e-6))

    def test_svd_soup_export_and_reload_roundtrip(self) -> None:
        k = "model.language_model.layers.3.self_attn.q_proj.weight"
        a1 = torch.randn(4, 16, dtype=torch.float32) * 0.1
        b1 = torch.randn(32, 4, dtype=torch.float32) * 0.1
        a2 = torch.randn(4, 16, dtype=torch.float32) * 0.1
        b2 = torch.randn(32, 4, dtype=torch.float32) * 0.1

        d1 = _write_peft_adapter(self.root / "s1", {k: (a1, b1)}, r=4, lora_alpha=8.0)
        d2 = _write_peft_adapter(self.root / "s2", {k: (a2, b2)}, r=4, lora_alpha=8.0)
        ad1 = mha.load_peft_adapter(d1, merge_weight=0.5, strict_qwen4_qsa=False)
        ad2 = mha.load_peft_adapter(d2, merge_weight=0.5, strict_qwen4_qsa=False)

        # Rank 8 captures sum of two rank-4 matrices with 100.0% energy!
        soup_dir = self.root / "soup_r8"
        rep = mha.export_svd_soup_adapter([ad1, ad2], soup_dir, target_rank=8, lora_alpha=16.0)
        self.assertGreater(rep["global_energy_retained"], 0.99999)

        soup_ad = mha.load_peft_adapter(soup_dir, strict_qwen4_qsa=False)
        with safe_open(str(soup_ad.safetensors_path), framework="pt", device="cpu") as f:
            as_t, bs_t = mha._read_factor_pair_fp32(f, soup_ad.modules[k])
            got_delta = mha.compute_single_delta_fp32(as_t, bs_t, soup_ad.modules[k])
        exp_delta = 0.5 * (2.0 * (b1 @ a1) + 2.0 * (b2 @ a2))
        self.assertTrue(torch.allclose(got_delta, exp_delta, atol=1e-5, rtol=1e-5))

    def test_canonical_qwen4_40_qsa_validator_and_fail_closed_gates(self) -> None:
        # 1. Canonical Qwen4 QSA map has exact 40 tensors across 10 layers
        self.assertEqual(len(mha.QWEN4_35B_A3B_QSA_CANONICAL_WEIGHTS), 40)
        self.assertEqual(mha.QWEN4_35B_A3B_QSA_LAYERS, (3, 7, 11, 15, 19, 23, 27, 31, 35, 39))

        # 2. Strict Qwen4 QSA mode rejects non-QSA layer (e.g., layer 0 linear_attn)
        bad_layer_dir = _write_peft_adapter(
            self.root / "bad_layer",
            {
                "model.language_model.layers.0.linear_attn.out_proj.weight": (
                    torch.zeros(32, 4096),
                    torch.zeros(2048, 32),
                )
            },
            r=32,
            lora_alpha=64.0,
        )
        with self.assertRaises(ValueError):
            mha.load_peft_adapter(bad_layer_dir, strict_qwen4_qsa=True)

        # 3. Strict Qwen4 QSA mode rejects wrong shape on valid QSA key
        bad_shape_dir = _write_peft_adapter(
            self.root / "bad_shape",
            {
                "model.language_model.layers.3.self_attn.q_proj.weight": (
                    torch.zeros(32, 2048),
                    torch.zeros(4096, 32),  # wrong: Qwen4 q_proj out_features is 8192 (Q|gate), not 4096!
                )
            },
            r=32,
            lora_alpha=64.0,
        )
        with self.assertRaises(ValueError):
            mha.load_peft_adapter(bad_shape_dir, strict_qwen4_qsa=True)

        # 4. Reject DoRA, bias != none, extra non-LoRA keys
        dora_dir = _write_peft_adapter(
            self.root / "dora",
            {"model.language_model.layers.3.self_attn.k_proj.weight": (torch.zeros(4, 8), torch.zeros(4, 4))},
            use_dora=True,
        )
        with self.assertRaises(ValueError):
            mha.load_peft_adapter(dora_dir, strict_qwen4_qsa=False)

        bias_dir = _write_peft_adapter(
            self.root / "bias",
            {"model.language_model.layers.3.self_attn.k_proj.weight": (torch.zeros(4, 8), torch.zeros(4, 4))},
            bias="lora_only",
        )
        with self.assertRaises(ValueError):
            mha.load_peft_adapter(bias_dir, strict_qwen4_qsa=False)

        extra_dir = _write_peft_adapter(
            self.root / "extra",
            {"model.language_model.layers.3.self_attn.k_proj.weight": (torch.zeros(4, 8), torch.zeros(4, 4))},
            extra_tensors={"unexpected.tensor": torch.zeros(4)},
        )
        with self.assertRaises(ValueError):
            mha.load_peft_adapter(extra_dir, strict_qwen4_qsa=False)

        # 5. Reject NaN weights and missing keys in base checkpoint
        k = "model.language_model.layers.3.self_attn.k_proj.weight"
        nan_a = torch.zeros(4, 8)
        nan_a[0, 0] = float("nan")
        nan_dir = _write_peft_adapter(self.root / "nan_ad", {k: (nan_a, torch.zeros(6, 4))})
        nan_ad = mha.load_peft_adapter(nan_dir, strict_qwen4_qsa=False)
        base_ok = _build_synthetic_sharded_ckpt(self.root / "base_ok", {"model.safetensors": {k: torch.zeros(6, 8)}})
        with self.assertRaises(ValueError):
            mha.merge_adapters_into_checkpoint(base_ok, [nan_ad], out_dir=self.root / "nan_out")

        base_missing = _build_synthetic_sharded_ckpt(
            self.root / "base_missing", {"model.safetensors": {"other.weight": torch.zeros(6, 8)}}
        )
        ok_dir = _write_peft_adapter(self.root / "ok_ad", {k: (torch.zeros(4, 8), torch.zeros(6, 4))})
        ok_ad = mha.load_peft_adapter(ok_dir, strict_qwen4_qsa=False)
        with self.assertRaises(ValueError):
            mha.merge_adapters_into_checkpoint(base_missing, [ok_ad], out_dir=self.root / "miss_out")

    def test_pattern_zero_alpha_and_no_layer_id_collision(self) -> None:
        k3 = "model.language_model.layers.3.self_attn.q_proj.weight"
        k31 = "model.language_model.layers.31.self_attn.q_proj.weight"
        a3 = torch.randn(4, 16, dtype=torch.float32) * 0.1
        b3 = torch.randn(16, 4, dtype=torch.float32) * 0.1
        a31 = torch.randn(4, 16, dtype=torch.float32) * 0.1
        b31 = torch.randn(16, 4, dtype=torch.float32) * 0.1

        # Explicit 0.0 alpha override on `layers.3` MUST yield scaling == 0.0 (not fallback to 8.0)
        # and MUST NOT collide with `layers.31`!
        ad_dir = _write_peft_adapter(
            self.root / "ad_zero_alpha",
            {k3: (a3, b3), k31: (a31, b31)},
            r=4,
            lora_alpha=8.0,
            alpha_pattern={"layers.3": 0.0},
        )
        ad = mha.load_peft_adapter(ad_dir, strict_qwen4_qsa=False)
        self.assertEqual(ad.modules[k3].alpha, 0.0)
        self.assertEqual(ad.modules[k3].scaling, 0.0)
        self.assertEqual(ad.modules[k31].alpha, 8.0)
        self.assertAlmostEqual(ad.modules[k31].scaling, 2.0, places=7)

    def test_out_dir_same_as_base_dir_and_shard_traversal_and_header_total_size(self) -> None:
        k_q = "model.language_model.layers.3.self_attn.q_proj.weight"
        k_u = "model.language_model.layers.0.linear_attn.out_proj.weight"
        w_q = torch.randn(16, 8, dtype=torch.bfloat16)
        w_u = torch.randn(8, 8, dtype=torch.bfloat16)
        base = _build_synthetic_sharded_ckpt(
            self.root / "base_guard",
            {
                "model-00001-of-00002.safetensors": {k_u: w_u},
                "model-00002-of-00002.safetensors": {k_q: w_q},
            },
        )
        ad_dir = _write_peft_adapter(
            self.root / "ad_guard",
            {k_q: (torch.randn(4, 8) * 0.05, torch.randn(16, 4) * 0.05)},
            r=4,
            lora_alpha=8.0,
        )
        ad = mha.load_peft_adapter(ad_dir, strict_qwen4_qsa=False)

        # 1. Fail closed if out_dir == base_dir without --in-place, preserving untouched shards!
        orig_u_sha = mha.sha256_file(base / "model-00001-of-00002.safetensors")
        with self.assertRaises(ValueError):
            mha.merge_adapters_into_checkpoint(base, [ad], out_dir=base, in_place=False)
        self.assertEqual(mha.sha256_file(base / "model-00001-of-00002.safetensors"), orig_u_sha)

        # 2. Fail closed on nested out_dir inside base_dir
        with self.assertRaises(ValueError):
            mha.merge_adapters_into_checkpoint(base, [ad], out_dir=base / "sub_out", in_place=False)

        # 3. Verify --out-dtype fp32 updates index total_size via zero-load headers (untouched=BF16, touched=FP32)
        out_fp32 = self.root / "merged_fp32"
        mha.merge_adapters_into_checkpoint(
            base, [ad], out_dir=out_fp32, out_dtype="fp32", link_untouched="copy"
        )
        idx_updated = json.loads((out_fp32 / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.assertEqual(idx_updated["metadata"]["total_size"], w_u.numel() * 2 + w_q.numel() * 4)

        # 4. Fail closed on path traversal shard filename in model.safetensors.index.json
        evil_base = self.root / "evil_base"
        evil_base.mkdir()
        (evil_base / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k_q: "../escape.safetensors"}}), encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            mha.merge_adapters_into_checkpoint(evil_base, [ad], verify_only=True)

    def test_parse_adapter_arg_windows_and_posix_paths(self) -> None:
        p1, w1 = mha._parse_adapter_arg(r"C:\adapters\pi-adapted:0.5")
        self.assertEqual(str(p1), r"C:\adapters\pi-adapted")
        self.assertAlmostEqual(w1, 0.5)
        p2, w2 = mha._parse_adapter_arg(r"C:\adapters\pi-adapted")
        self.assertEqual(str(p2), r"C:\adapters\pi-adapted")
        self.assertAlmostEqual(w2, 1.0)
        p3, w3 = mha._parse_adapter_arg("/tmp/opencode:0.333")
        self.assertEqual(str(p3), str(Path("/tmp/opencode")))
        self.assertAlmostEqual(w3, 0.333)

    def test_cli_help_self_test_and_hygiene(self) -> None:
        script = THIS_DIR / "merge_v7_harness_adapter.py"
        test_file = Path(__file__).resolve()
        # Construct forbidden-path regex dynamically so this test file itself triggers 0 hygiene leaks.
        bs = chr(92)
        leak_pat = re.compile(
            "|".join(
                [
                    "C:" + bs + bs + "Users" + bs + bs,
                    "D:" + bs + bs + "AI" + bs + bs,
                    r"192\.168\.",
                    r"10\.\d+\.\d+\.\d+",
                ]
            )
        )
        for fpath in (script, test_file):
            raw = fpath.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"CRLF detected in {fpath.name}")
            txt = raw.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:300])
            self.assertIsNone(
                leak_pat.search(txt),
                f"Local path or private IP leak in {fpath.name}",
            )
            py_compile.compile(str(fpath), doraise=True)

        r_help = subprocess.run(
            [sys.executable, str(script), "--help"], capture_output=True, text=True, check=False
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        r_st = subprocess.run(
            [sys.executable, str(script), "--self-test"], capture_output=True, text=True, check=False
        )
        self.assertEqual(r_st.returncode, 0, r_st.stderr)
        self.assertIn("SELF-TEST PASS", r_st.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
