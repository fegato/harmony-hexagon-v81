#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_pack_image_q4img.py — Unit & Round-Trip Verification Suite for pack_image_q4img.py.

NOTE (Rule #1 Guardrail): All synthetic mock safetensors generated in this test file are
strictly for unit-testing binary ABI layout, TILE32 bit-packing parity, license guards,
and SHA-256 corruption detection — NEVER as image quality or performance justification.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_image_q4img as pk  # noqa: E402


def _seeded_bf16(rng: np.random.Generator, shape: Tuple[int, ...], std: float = 0.04) -> torch.Tensor:
    arr = rng.normal(0.0, std, size=shape).astype(np.float32)
    return torch.from_numpy(arr).to(torch.bfloat16)


def _write_sharded_mock(
    out_dir: Path,
    tensors_shard0: Dict[str, torch.Tensor],
    tensors_shard1: Dict[str, torch.Tensor],
    config: Dict[str, object],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    s0 = "model-00001-of-00002.safetensors"
    s1 = "model-00002-of-00002.safetensors"
    save_file(tensors_shard0, str(out_dir / s0))
    save_file(tensors_shard1, str(out_dir / s1))
    wmap = {k: s0 for k in tensors_shard0}
    wmap.update({k: s1 for k in tensors_shard1})
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wmap}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return out_dir


class TestPackImageQ4Img(unittest.TestCase):
    """Comprehensive ABI, TILE32, license-guard, and corruption-rejection tests."""

    def test_01_header_and_desc_abi_match_c_header(self) -> None:
        """Verify 4096 B header & 128 B descriptor sizes, offsets, and C11 header parity."""
        self.assertEqual(struct.calcsize(pk._IMG_HDR_FMT), 4096)
        self.assertEqual(struct.calcsize(pk._IMG_TDESC_FMT), 128)

        # Round-trip header pack/unpack check
        src_sha = bytes(range(32))
        pay_sha = bytes(range(32, 64))
        hdr_raw = pk.pack_img_header(
            arch_id=pk.Q4_IMG_ARCH_FLUX2_KLEIN_4B,
            component_kind=pk.Q4_IMG_COMP_DIT,
            flags=pk.Q4_IMG_FLAG_COMMERCIAL_OK | pk.Q4_IMG_FLAG_IS_DISTILLED | pk.Q4_IMG_FLAG_FP32_ADALN,
            hidden_size=3072,
            mlp_dim=9216,
            n_double_layers=5,
            n_single_layers=20,
            n_refiner_layers=0,
            n_heads=24,
            n_kv_heads=24,
            head_dim=128,
            in_channels=128,
            txt_dim=7680,
            n_rope_axes=4,
            rope_axes_dims=(32, 32, 32, 32),
            rope_theta=2000.0,
            norm_eps=1e-6,
            default_steps=4,
            default_cfg=1.0,
            flow_base_shift=0.5,
            te_tap_layers=(9, 18, 27, 0),
            tensor_table_off=4096,
            tensor_count=10,
            data_off=8192,
            total_file_bytes=65536,
            preview_proj_off=8192,
            preview_proj_bytes=6144,
            vae_bn_channels=0,
            vae_bn_off=0,
            scale_audit_tuple=(0, 0, 0, 0, 2, 3, 1e-4, 0.25),
            license_spdx="Apache-2.0",
            quant_profile="flux2-klein-4b-w8g64-bf16glob-v1",
            source_sha256=src_sha,
            payload_sha256=pay_sha,
        )
        self.assertEqual(len(hdr_raw), 4096)
        self.assertEqual(hdr_raw[:4], b"Q4IM")
        # Direct raw byte-offset spot checks matching include/q4_img_format.h _Static_asserts
        self.assertEqual(struct.unpack_from("<Q", hdr_raw, 120)[0], 4096)  # tensor_table_off @ 120
        self.assertEqual(struct.unpack_from("<6I", hdr_raw, 176), (0, 0, 0, 0, 2, 3))  # scale_audit @ 176
        self.assertEqual(hdr_raw[208:218], b"Apache-2.0")
        self.assertEqual(hdr_raw[304:336], src_sha)
        self.assertEqual(hdr_raw[336:368], pay_sha)  # payload_sha256 @ 336
        self.assertEqual(hdr_raw[368:], b"\x00" * (4096 - 368))  # reserved @ 368

        hdr = pk.unpack_img_header(hdr_raw)
        self.assertEqual(hdr["magic"], pk.Q4_MAGIC_IMG)
        self.assertEqual(hdr["license_spdx"], "Apache-2.0")
        self.assertEqual(hdr["quant_profile"], "flux2-klein-4b-w8g64-bf16glob-v1")
        self.assertEqual(hdr["payload_sha256"], pay_sha)

        # Round-trip descriptor pack/unpack + raw byte-offset checks
        desc_raw = pk.pack_img_tensor_desc(
            role_id=pk.Q4_IMG_ROLE_DBL_IMG_QKV,
            block_id=3,
            qtype=pk.Q4_QT_HVX_Q8_G64,
            layout_mode=pk.Q4_LAYOUT_HVX_TILE32,
            swizzle_id=pk.Q4_SWZ_HVX_TILE32,
            scale_exp_bias=7,
            flags=pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ,
            dims=(9216, 3072, 0, 0),
            file_offset=16384,
            byte_size=29196288,
            fwht_block_size=0,
            fwht_seed=0,
            plane_off=(0, 32 * 3072, 0, 0),
        )
        self.assertEqual(len(desc_raw), 128)
        self.assertEqual(struct.unpack_from("<Q", desc_raw, 32)[0], 16384)  # file_offset @ 32
        self.assertEqual(desc_raw[72:], b"\x00" * 56)  # reserved @ 72
        desc = pk.unpack_img_tensor_desc(desc_raw)
        self.assertEqual(desc["role_id"], pk.Q4_IMG_ROLE_DBL_IMG_QKV)
        self.assertEqual(desc["block_id"], 3)
        self.assertEqual(desc["file_offset"], 16384)

        # Cross-check live include/q4_img_format.h on disk if present
        c_hdr = REPO_ROOT / "include" / "q4_img_format.h"
        self.assertTrue(c_hdr.is_file(), f"Expected C header on disk: {c_hdr}")
        txt = c_hdr.read_text(encoding="utf-8")

        def _check_macro(name: str, expected: int) -> None:
            m = re.search(rf"#define\s+{name}\s+(0x[0-9A-Fa-f]+u?|\d+u?|\(1u\s*<<\s*\d+\))", txt)
            self.assertIsNotNone(m, f"Missing macro {name} in {c_hdr.name}")
            expr = m.group(1).replace("u", "")
            val = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
            self.assertEqual(val, expected, f"Macro {name} mismatch: C={val} vs py={expected}")

        _check_macro("Q4_MAGIC_IMG", pk.Q4_MAGIC_IMG)
        _check_macro("Q4_IMG_FMT_VERSION", pk.Q4_IMG_FMT_VERSION)
        _check_macro("Q4_IMG_FLAG_COMMERCIAL_OK", pk.Q4_IMG_FLAG_COMMERCIAL_OK)
        _check_macro("Q4_IMG_FLAG_IS_DISTILLED", pk.Q4_IMG_FLAG_IS_DISTILLED)
        _check_macro("Q4_IMG_FLAG_HAS_PREVIEW_PROJ", pk.Q4_IMG_FLAG_HAS_PREVIEW_PROJ)
        _check_macro("Q4_IMG_FLAG_HAS_VAE_BN", pk.Q4_IMG_FLAG_HAS_VAE_BN)
        _check_macro("Q4_IMG_FLAG_FP32_ADALN", pk.Q4_IMG_FLAG_FP32_ADALN)
        _check_macro("Q4_IMG_TFLAG_BF16_PINNED", pk.Q4_IMG_TFLAG_BF16_PINNED)
        _check_macro("Q4_IMG_TFLAG_FP32_ACCUM_REQ", pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ)
        _check_macro("Q4_IMG_TFLAG_FWHT64", pk.Q4_IMG_TFLAG_FWHT64)
        _check_macro("Q4_IMG_TFLAG_O_DIRECT_ROW", pk.Q4_IMG_TFLAG_O_DIRECT_ROW)
        _check_macro("Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16", pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16)
        _check_macro("Q4_IMG_TFLAG_HAS_SVD_LOWRANK", pk.Q4_IMG_TFLAG_HAS_SVD_LOWRANK)
        _check_macro("Q4_IMG_TFLAG_SVD_FACTOR_A", pk.Q4_IMG_TFLAG_SVD_FACTOR_A)
        _check_macro("Q4_IMG_TFLAG_SVD_FACTOR_B", pk.Q4_IMG_TFLAG_SVD_FACTOR_B)
        # Verify Q4_IMG_QT_FP8_E4M3 aliases Q4_QT_HVX_FP8_E4M3 (48)
        self.assertRegex(txt, r"#define\s+Q4_IMG_QT_FP8_E4M3\s+Q4_QT_HVX_FP8_E4M3")
        self.assertEqual(pk.Q4_IMG_QT_FP8_E4M3, 48)

        # Verify every arch, component, and role enum value matches C header verbatim
        for cname in (
            "Q4_IMG_ARCH_FLUX2_KLEIN_4B", "Q4_IMG_ARCH_Z_IMAGE_TURBO", "Q4_IMG_ARCH_QWEN_IMAGE_21",
            "Q4_IMG_ARCH_MING_IMAGE_02", "Q4_IMG_ARCH_QWEN_IMAGE_2512", "Q4_IMG_ARCH_FIRERED_EDIT_11",
            "Q4_IMG_ARCH_QWEN3_4B_TE", "Q4_IMG_ARCH_MING_BAILING_TE",
            "Q4_IMG_ARCH_VAE_FLUX2", "Q4_IMG_ARCH_VAE_QWEN_WAN",
            "Q4_IMG_COMP_DIT", "Q4_IMG_COMP_TE", "Q4_IMG_COMP_VAE",
            "Q4_IMG_ROLE_IMG_IN", "Q4_IMG_ROLE_TXT_IN", "Q4_IMG_ROLE_TIME_IN_0", "Q4_IMG_ROLE_TIME_IN_1",
            "Q4_IMG_ROLE_MOD_DOUBLE_IMG", "Q4_IMG_ROLE_MOD_DOUBLE_TXT", "Q4_IMG_ROLE_MOD_SINGLE",
            "Q4_IMG_ROLE_FINAL_ADALN", "Q4_IMG_ROLE_FINAL_LINEAR",
            "Q4_IMG_ROLE_DBL_IMG_QKV", "Q4_IMG_ROLE_DBL_TXT_QKV", "Q4_IMG_ROLE_SGL_LINEAR1",
            "Q4_IMG_ROLE_SGL_LINEAR2", "Q4_IMG_ROLE_SGL_ADALN", "Q4_IMG_ROLE_SGL_QKV",
            "Q4_IMG_ROLE_SGL_ATTN_OUT",
            "Q4_IMG_ROLE_TE_EMBED_TOKENS", "Q4_IMG_ROLE_TE_DOWN_PROJ",
            "Q4_IMG_ROLE_TE_MOE_ROUTER", "Q4_IMG_ROLE_TE_MOE_EXPERTS",
            "Q4_IMG_ROLE_TE_MOE_SHARED", "Q4_IMG_ROLE_TE_CONNECTOR", "Q4_IMG_ROLE_TE_VISION",
            "Q4_IMG_ROLE_VAE_BN_MEAN", "Q4_IMG_ROLE_VAE_BN_VAR",
        ):
            m = re.search(rf"\b{cname}\s*=\s*(\d+)", txt)
            self.assertIsNotNone(m, f"Missing enum {cname} in {c_hdr.name}")
            self.assertEqual(int(m.group(1)), getattr(pk, cname), f"Enum {cname} mismatch")

    def test_02_tile32_roundtrip_and_colab_bit_parity(self) -> None:
        """Verify Q8_G64, W6_G64, W4_G64+FWHT64 accuracy, non-FTZ hygiene, and 0-ULP parity."""
        rng = np.random.default_rng(20261215)
        w_np = rng.normal(0.0, 0.05, size=(64, 512)).astype(np.float32)
        # Inject one dead/tiny row to exercise subnormal scale flushing (must remain subnormal==0!)
        w_np[3, :64] = 1.0e-9
        w_t = torch.from_numpy(w_np)

        # 1. Q8_G64
        q8, s8, cos8, sqnr8 = pk.quantize_tile32_tensor(w_t, "Q8_G64")
        sa8 = pk.audit_fp16_scales(s8, label="q8_test", fail_closed=True)
        self.assertEqual(sa8["nan"] + sa8["inf"] + sa8["subnormal"] + sa8["overflow"], 0)
        self.assertGreaterEqual(sa8["zero"], 1)  # tiny row flushed cleanly
        self.assertGreaterEqual(cos8, 0.9999)
        self.assertGreaterEqual(sqnr8, 43.0)
        blob8 = pk.pack_tile32(pk.Q4_QT_HVX_Q8_G64, q8, s8)
        self.assertEqual(len(blob8), (64 // 32) * 33 * 512)
        dq8 = pk.dequant_tile32(pk.Q4_QT_HVX_Q8_G64, blob8, 64, 512)
        self.assertLess(float(np.max(np.abs(dq8[3, :64]))), 1e-12)

        # 2. W6_G64
        q6, s6, cos6, sqnr6 = pk.quantize_tile32_tensor(w_t, "W6_G64")
        sa6 = pk.audit_fp16_scales(s6, label="w6_test", fail_closed=True)
        self.assertEqual(sa6["nan"] + sa6["inf"] + sa6["subnormal"] + sa6["overflow"], 0)
        self.assertGreaterEqual(cos6, 0.9995)
        self.assertGreaterEqual(sqnr6, 31.0)
        blob6 = pk.pack_tile32(pk.Q4_QT_HVX_W6_G64, q6, s6)
        self.assertEqual(len(blob6), (64 // 32) * 25 * 512)
        dq6 = pk.dequant_tile32(pk.Q4_QT_HVX_W6_G64, blob6, 64, 512)

        # 3. W4_G64 + FWHT-64 (test outlier suppression + exact orthogonal inverse)
        w_out = w_np.copy()
        w_out[:, 7::64] *= 18.0
        w_out_t = torch.from_numpy(w_out)
        # Verify FWHT orthogonality (M * M^T == I)
        w_rt = pk.apply_fwht64(pk.apply_fwht64(w_out_t, inverse=False), inverse=True)
        self.assertLess(float((w_rt - w_out_t).abs().max().item()), 1e-5)

        q4_raw, s4_raw, _, sqnr4_raw = pk.quantize_tile32_tensor(w_out_t, "W4_G64")
        q4_fw, s4_fw, cos4_fw, sqnr4_fw = pk.quantize_tile32_tensor(w_out_t, "W4_FWHT")
        sa4 = pk.audit_fp16_scales(s4_fw, label="w4_fwht_test", fail_closed=True)
        self.assertEqual(sa4["nan"] + sa4["inf"] + sa4["subnormal"] + sa4["overflow"], 0)
        self.assertGreater(sqnr4_fw - sqnr4_raw, 6.0)  # FWHT-64 crushes sparse outliers
        self.assertGreaterEqual(cos4_fw, 0.99)
        blob4 = pk.pack_tile32(pk.Q4_QT_HVX_W4_G64, q4_fw, s4_fw)
        self.assertEqual(len(blob4), (64 // 32) * 17 * 512)
        dq4_fw = pk.dequant_tile32(
            pk.Q4_QT_HVX_W4_G64, blob4, 64, 512,
            fwht_block_size=64, fwht_seed=pk.Q4_FWHT_SEED_CANONICAL,
        )
        # Verify decoded cosine matches reported quant cosine closely
        dot = float(np.dot(w_out.reshape(-1).astype(np.float64), dq4_fw.reshape(-1).astype(np.float64)))
        nrm = float(np.linalg.norm(w_out) * np.linalg.norm(dq4_fw))
        self.assertAlmostEqual(dot / nrm, cos4_fw, places=5)

        # 4. Byte-for-byte parity cross-check against hw_quant/colab_quantize_qwen4_hvx.py
        hw_quant_dir = REPO_ROOT / "hw_quant"
        if (hw_quant_dir / "colab_quantize_qwen4_hvx.py").is_file():
            if str(hw_quant_dir) not in sys.path:
                sys.path.insert(0, str(hw_quant_dir))
            import colab_quantize_qwen4_hvx as cq

            self.assertEqual(blob8, cq.pack_matrix("Q8", q8, s8))
            self.assertEqual(blob6, cq.pack_matrix("W6", q6, s6))
            self.assertEqual(blob4, cq.pack_matrix("W4", q4_fw, s4_fw))
            self.assertEqual(float(np.max(np.abs(dq8 - cq.dequant_matrix_py("Q8", blob8, 64, 512)))), 0.0)
            self.assertEqual(float(np.max(np.abs(dq6 - cq.dequant_matrix_py("W6", blob6, 64, 512)))), 0.0)
            dq4_rot_cq = cq.dequant_matrix_py("W4", blob4, 64, 512)
            dq4_rot_pk = pk.dequant_tile32(pk.Q4_QT_HVX_W4_G64, blob4, 64, 512, fwht_block_size=0)
            self.assertEqual(float(np.max(np.abs(dq4_rot_pk - dq4_rot_cq))), 0.0)
            # Confirm identical canonical FWHT sign mask
            self.assertEqual(pk.Q4_FWHT_SEED_CANONICAL, cq.FWHT_SEED_CANONICAL)
            self.assertEqual(pk.Q4_FWHT_SIGN_LO, cq.FWHT_SIGN_LO)

    def test_03_flux2_klein_4b_qmax_and_qhigh_diffusers_fusion(self) -> None:
        """Pack & verify mock FLUX.2-klein-4B DiT (2-shard Diffusers QKV fusion + 9 BF16 globals)."""
        rng = np.random.default_rng(101)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "flux2_src"
            # Shard 0: all 9 global boundary/mod tensors + 2 double blocks (split Diffusers Q/K/V)
            s0: Dict[str, torch.Tensor] = {
                "x_embedder.weight": _seeded_bf16(rng, (h, 128)),
                "context_embedder.weight": _seeded_bf16(rng, (h, 768)),
                "time_guidance_embed.timestep_embedder.linear_1.weight": _seeded_bf16(rng, (h, 256)),
                "time_guidance_embed.timestep_embedder.linear_2.weight": _seeded_bf16(rng, (h, h)),
                "double_stream_modulation_img.linear.weight": _seeded_bf16(rng, (6 * h, h)),
                "double_stream_modulation_txt.linear.weight": _seeded_bf16(rng, (6 * h, h)),
                "single_stream_modulation.linear.weight": _seeded_bf16(rng, (3 * h, h)),
                "norm_out.linear.weight": _seeded_bf16(rng, (2 * h, h)),
                "proj_out.weight": _seeded_bf16(rng, (128, h)),
            }
            for b in range(2):
                p = f"transformer_blocks.{b}"
                s0[f"{p}.attn.to_q.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.to_k.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.to_v.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.to_out.0.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.add_q_proj.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.add_k_proj.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.add_v_proj.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.to_add_out.weight"] = _seeded_bf16(rng, (h, h))
                s0[f"{p}.attn.norm_q.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                s0[f"{p}.attn.norm_k.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                s0[f"{p}.attn.norm_added_q.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                s0[f"{p}.attn.norm_added_k.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                s0[f"{p}.ff.linear_in.weight"] = _seeded_bf16(rng, (2 * mlp, h))
                s0[f"{p}.ff.linear_out.weight"] = _seeded_bf16(rng, (h, mlp))
                s0[f"{p}.ff_context.linear_in.weight"] = _seeded_bf16(rng, (2 * mlp, h))
                s0[f"{p}.ff_context.linear_out.weight"] = _seeded_bf16(rng, (h, mlp))

            # Shard 1: 2 single-stream blocks
            s1: Dict[str, torch.Tensor] = {}
            for b in range(2):
                p = f"single_transformer_blocks.{b}"
                s1[f"{p}.attn.to_qkv_mlp_proj.weight"] = _seeded_bf16(rng, (3 * h + 2 * mlp, h))
                s1[f"{p}.attn.to_out.weight"] = _seeded_bf16(rng, (h, h + mlp))
                s1[f"{p}.attn.norm_q.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                s1[f"{p}.attn.norm_k.weight"] = _seeded_bf16(rng, (128,), std=0.2)

            _write_sharded_mock(src_dir, s0, s1, {"hidden_size": h, "intermediate_size": mlp})

            # Pack Q-Max W8_G64
            out_qmax = Path(td) / "flux2_qmax.q4img"
            man = pk.pack_q4img(
                arch_name="flux2_klein_4b",
                profile_name="q_max_w8",
                src_path=src_dir,
                out_path=out_qmax,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["license_spdx"], "Apache-2.0")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["fused_qkv_count"], 4)  # 2 blocks * (img + txt)
            self.assertEqual(man["n_double_layers"], 2)
            self.assertEqual(man["n_single_layers"], 2)
            self.assertEqual(man["preview_proj_bytes"], pk.PREVIEW_PROJ_BYTES)
            self.assertGreaterEqual(man["quant_weight_cos_min"], 0.9999)

            # Check all 9 global tensors are BF16_PINNED & modulation tensors carry FP32_ACCUM_REQ
            globals_t = [t for t in man["tensors"] if t["block_id"] == -1]
            self.assertEqual(len(globals_t), 9)
            for gt in globals_t:
                self.assertEqual(gt["qtype"], pk.Q4_QT_BF16)
                self.assertTrue(bool(gt["flags"] & pk.Q4_IMG_TFLAG_BF16_PINNED))
                if gt["role_id"] in pk._ADALN_FP32_ROLES:
                    self.assertTrue(bool(gt["flags"] & pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ))

            # Verify full round-trip + reference cosine via --verify-ref
            vres = pk.verify_q4img(out_qmax, ref_src_path=src_dir, verbose=False)
            self.assertEqual(vres["status"], "PASS")
            self.assertTrue(vres["commercial_ok"])
            self.assertTrue(vres["has_preview_proj"])
            self.assertGreaterEqual(vres["ref_cos_min"], 0.9999)

            # Pack Q-High W6_G64 and verify sensitive vs bulk split
            out_qhigh = Path(td) / "flux2_qhigh.q4img"
            man6 = pk.pack_q4img(
                arch_name="flux2_klein_4b",
                profile_name="q_high_w6",
                src_path=src_dir,
                out_path=out_qhigh,
                device_str="cpu",
                verbose=False,
            )
            self.assertIn("W6_G64", man6["counts_by_fmt"])
            self.assertIn("Q8_G64", man6["counts_by_fmt"])
            vres6 = pk.verify_q4img(out_qhigh, ref_src_path=src_dir, verbose=False)
            self.assertEqual(vres6["status"], "PASS")
            self.assertGreaterEqual(vres6["ref_cos_min"], 0.9995)

    def test_04_qwen3_4b_te_35l_and_27l_tap_pruning(self) -> None:
        """Pack & verify mock 36L Qwen3-4B TE: default 35L vs --tap-layers 9,18,27 (27L-only)."""
        rng = np.random.default_rng(202)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "qwen3_mock.safetensors"
            sd: Dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": _seeded_bf16(rng, (64, h)),
                "model.norm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "lm_head.weight": _seeded_bf16(rng, (64, h)),
            }
            for i in range(36):
                p = f"model.layers.{i}"
                sd[f"{p}.input_layernorm.weight"] = _seeded_bf16(rng, (h,), std=0.2)
                sd[f"{p}.post_attention_layernorm.weight"] = _seeded_bf16(rng, (h,), std=0.2)
                sd[f"{p}.self_attn.q_proj.weight"] = _seeded_bf16(rng, (h, h))
                sd[f"{p}.self_attn.k_proj.weight"] = _seeded_bf16(rng, (256, h))
                sd[f"{p}.self_attn.v_proj.weight"] = _seeded_bf16(rng, (256, h))
                sd[f"{p}.self_attn.o_proj.weight"] = _seeded_bf16(rng, (h, h))
                sd[f"{p}.self_attn.q_norm.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                sd[f"{p}.self_attn.k_norm.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                sd[f"{p}.mlp.gate_proj.weight"] = _seeded_bf16(rng, (mlp, h))
                sd[f"{p}.mlp.up_proj.weight"] = _seeded_bf16(rng, (mlp, h))
                sd[f"{p}.mlp.down_proj.weight"] = _seeded_bf16(rng, (h, mlp))
            save_file(sd, str(src_file))

            # 1. Default 35L mode (layers 0..34, layer 35 + lm_head dropped)
            out35 = Path(td) / "te_35l.q4img"
            m35 = pk.pack_q4img(
                arch_name="qwen3_4b_te",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out35,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m35["n_single_layers"], 35)
            self.assertEqual(m35["te_tap_layers"], [9, 18, 27, 35])
            self.assertEqual(m35["dropped_count"], 12)  # 1 lm_head + 11 layer-35 tensors
            self.assertEqual(pk.verify_q4img(out35, verbose=False)["status"], "PASS")

            # 2. Compact 27L mode (--tap-layers 9,18,27 -> layers 0..26 only)
            out27 = Path(td) / "te_27l.q4img"
            m27 = pk.pack_q4img(
                arch_name="qwen3_4b_te",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out27,
                tap_layers=(9, 18, 27, 0),
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m27["n_single_layers"], 27)
            self.assertEqual(m27["te_tap_layers"], [9, 18, 27, 0])
            self.assertLess(m27["total_file_bytes"], m35["total_file_bytes"])
            # Confirm embed_tokens is BF16 + O_DIRECT_ROW + 4096 B aligned
            emb = [t for t in m27["tensors"] if t["role_id"] == pk.Q4_IMG_ROLE_TE_EMBED_TOKENS]
            self.assertEqual(len(emb), 1)
            self.assertEqual(emb[0]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(emb[0]["file_offset"] % 4096, 0)
            self.assertTrue(bool(emb[0]["flags"] & pk.Q4_IMG_TFLAG_O_DIRECT_ROW))
            self.assertTrue(bool(emb[0]["flags"] & pk.Q4_IMG_TFLAG_BF16_PINNED))
            vres27 = pk.verify_q4img(out27, ref_src_path=src_file, verbose=False)
            self.assertEqual(vres27["status"], "PASS")
            self.assertGreaterEqual(vres27["ref_cos_min"], 0.9999)

    def test_05_vae_flux2_bf16_and_fp32_bn_stats(self) -> None:
        """Pack & verify mock AutoencoderKLFlux2 VAE: full BF16 weights + 0-ULP FP32 BN stats."""
        rng = np.random.default_rng(303)
        bn_mean = rng.normal(0.0, 0.3, size=(128,)).astype(np.float32)
        bn_var = rng.uniform(0.5, 2.5, size=(128,)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "vae_flux2.safetensors"
            sd = {
                "bn.running_mean": torch.from_numpy(bn_mean),
                "bn.running_var": torch.from_numpy(bn_var),
                "bn.num_batches_tracked": torch.tensor(1000, dtype=torch.int64),
                "post_quant_conv.weight": _seeded_bf16(rng, (32, 32, 1, 1)),
                "post_quant_conv.bias": _seeded_bf16(rng, (32,)),
                "decoder.conv_in.weight": _seeded_bf16(rng, (128, 32, 3, 3)),
                "decoder.up_blocks.0.resnets.0.norm1.weight": _seeded_bf16(rng, (128,), std=0.2),
                "decoder.up_blocks.0.resnets.0.conv1.weight": _seeded_bf16(rng, (128, 128, 3, 3)),
                "decoder.conv_out.weight": _seeded_bf16(rng, (3, 128, 3, 3)),
            }
            save_file(sd, str(src_file))

            out_vae = Path(td) / "vae_flux2.q4img"
            man = pk.pack_q4img(
                arch_name="vae_flux2",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out_vae,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["license_spdx"], "Apache-2.0")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["dropped_count"], 1)  # bn.num_batches_tracked skipped
            self.assertEqual(man["vae_bn_channels"], 128)
            self.assertEqual(man["vae_bn_off"] % 4096, 0)
            self.assertNotIn("Q8_G64", man["counts_by_fmt"])
            self.assertIn("BF16", man["counts_by_fmt"])
            self.assertIn("F32", man["counts_by_fmt"])

            # Verify 0-ULP exact FP32 BN stats at hdr.vae_bn_off
            with open(out_vae, "rb") as f:
                hdr = pk.unpack_img_header(f.read(4096))
                self.assertTrue(bool(hdr["flags"] & pk.Q4_IMG_FLAG_HAS_VAE_BN))
                f.seek(hdr["vae_bn_off"])
                bn_raw = np.frombuffer(f.read(128 * 2 * 4), dtype=np.float32)
            self.assertTrue(np.array_equal(bn_raw[:128], bn_mean))
            self.assertTrue(np.array_equal(bn_raw[128:], bn_var))

            vres = pk.verify_q4img(out_vae, verbose=False)
            self.assertEqual(vres["status"], "PASS")
            self.assertTrue(vres["has_vae_bn"])

    def test_06_z_image_turbo_k_mod_512_q8_promotion_and_refiners(self) -> None:
        """Verify Z-Image-Turbo K%512!=0 (e.g. h=3840 -> mock h=768) promotes W6->Q8 cleanly."""
        rng = np.random.default_rng(404)
        h, mlp = 768, 1024  # 768 % 256 == 0, 768 % 512 == 256 != 0 (exact analog of real h=3840!)
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "zimage_mock.safetensors"
            sd = {
                "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h, 64)),
                "cap_embedder.1.weight": _seeded_bf16(rng, (h, 512)),
                "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h, 256)),
                "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h)),
                # Context & noise refiners (must stay Q8_G64)
                "context_refiner.0.attention.qkv.weight": _seeded_bf16(rng, (3 * h, h)),
                "context_refiner.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
                "noise_refiner.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
                # Main layers 0 & 1
                "layers.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
                "layers.1.adaLN_modulation.0.weight": _seeded_bf16(rng, (2 * h, 256)),
                "layers.1.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                "layers.1.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                "layers.1.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                "layers.1.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.1.feed_forward.w1.weight": _seeded_bf16(rng, (mlp, h)),    # K=768 -> promotes W6->Q8!
                "layers.1.feed_forward.w3.weight": _seeded_bf16(rng, (mlp, h)),    # K=768 -> promotes W6->Q8!
                "layers.1.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),    # K=1024 -> stays W6_G64!
            }
            save_file(sd, str(src_file))

            out_z = Path(td) / "zimage_qhigh.q4img"
            man = pk.pack_q4img(
                arch_name="z_image_turbo",
                profile_name="q_high_w6",
                src_path=src_file,
                out_path=out_z,
                device_str="cpu",
                verbose=False,
            )
            by_name = {t["name"]: t for t in man["tensors"]}
            self.assertEqual(by_name["layers.1.feed_forward.w1.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(by_name["layers.1.feed_forward.w1.weight"]["reason"], "k_mod_512_promote_q8")
            self.assertEqual(by_name["layers.1.feed_forward.w2.weight"]["qtype"], pk.Q4_QT_HVX_W6_G64)
            self.assertEqual(by_name["context_refiner.0.feed_forward.w2.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(by_name["layers.0.feed_forward.w2.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(pk.verify_q4img(out_z, ref_src_path=src_file, verbose=False)["status"], "PASS")

    def test_07_commercial_license_guard_and_byom_rejection(self) -> None:
        """Verify BYOM non-commercial models refuse without flag, tag COMMERCIAL_OK=0, and reject forgery."""
        rng = np.random.default_rng(505)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "qwen_img21_mock.safetensors"
            sd = {
                "img_in.weight": _seeded_bf16(rng, (h, 64)),
                "txt_in.weight": _seeded_bf16(rng, (h, 512)),
                "proj_out.weight": _seeded_bf16(rng, (64, h)),
                "transformer_blocks.1.img_mod.1.weight": _seeded_bf16(rng, (6 * h, h)),
                "transformer_blocks.1.attn.qkv.weight": _seeded_bf16(rng, (3 * h, h)),
                "transformer_blocks.1.img_mlp.gate_up.weight": _seeded_bf16(rng, (2 * mlp, h)),
                "transformer_blocks.1.img_mlp.out.weight": _seeded_bf16(rng, (h, mlp)),
            }
            save_file(sd, str(src_file))
            out_nc = Path(td) / "qwen_img21_byom.q4img"

            # 1. Must REFUSE without --allow-byom-noncommercial
            with self.assertRaises(pk.LicenseGuardError):
                pk.pack_q4img(
                    arch_name="qwen_image_21_byom",
                    profile_name="q_hadamard_w4_byom",
                    src_path=src_file,
                    out_path=out_nc,
                    allow_byom_noncommercial=False,
                    device_str="cpu",
                    verbose=False,
                )
            self.assertFalse(out_nc.exists())

            # 2. Succeeds WITH explicit flag, ALWAYS tagged BYOM-RESEARCH-NC + COMMERCIAL_OK=0
            man = pk.pack_q4img(
                arch_name="qwen_image_21_byom",
                profile_name="q_hadamard_w4_byom",
                src_path=src_file,
                out_path=out_nc,
                allow_byom_noncommercial=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["license_spdx"], "BYOM-RESEARCH-NC")
            self.assertFalse(man["commercial_ok"])
            self.assertEqual(man["flags"] & pk.Q4_IMG_FLAG_COMMERCIAL_OK, 0)
            # Confirm W4_FWHT tensors carry FWHT64 flag & canonical seed
            w4_items = [t for t in man["tensors"] if t["qtype"] == pk.Q4_QT_HVX_W4_G64]
            self.assertGreaterEqual(len(w4_items), 2)
            for wt in w4_items:
                self.assertTrue(bool(wt["flags"] & pk.Q4_IMG_TFLAG_FWHT64))
                self.assertEqual(wt["fwht_block_size"], 64)

            vres = pk.verify_q4img(out_nc, ref_src_path=src_file, verbose=False)
            self.assertEqual(vres["status"], "PASS")
            self.assertFalse(vres["commercial_ok"])
            self.assertEqual(vres["license_spdx"], "BYOM-RESEARCH-NC")

            # 3. Forgery attack A: flip Q4_IMG_FLAG_COMMERCIAL_OK=1 in header -> MUST REJECT!
            forged_a = Path(td) / "forged_flag.q4img"
            raw = bytearray(out_nc.read_bytes())
            old_flags = struct.unpack_from("<I", raw, 20)[0]
            struct.pack_into("<I", raw, 20, old_flags | pk.Q4_IMG_FLAG_COMMERCIAL_OK)
            forged_a.write_bytes(raw)
            with self.assertRaises(pk.VerifyError):
                pk.verify_q4img(forged_a, verbose=False)

            # 4. Forgery attack B: rewrite license_spdx to "Apache-2.0" on NC arch -> MUST REJECT!
            forged_b = Path(td) / "forged_spdx.q4img"
            raw[208:240] = b"Apache-2.0".ljust(32, b"\x00")
            forged_b.write_bytes(raw)
            with self.assertRaises(pk.VerifyError):
                pk.verify_q4img(forged_b, verbose=False)

    def test_08_corrupt_payload_and_descriptor_sha256_rejection(self) -> None:
        """Verify --verify catches ANY 1-bit flip in weight payload, descriptor table, or preview proj."""
        rng = np.random.default_rng(606)
        h = 512
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "mini_flux2.safetensors"
            sd = {
                "img_in.weight": _seeded_bf16(rng, (h, 128)),
                "single_blocks.0.linear1.weight": _seeded_bf16(rng, (h, h)),
            }
            save_file(sd, str(src_file))
            good = Path(td) / "good.q4img"
            man = pk.pack_q4img(
                arch_name="flux2_klein_4b",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=good,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(pk.verify_q4img(good, verbose=False)["status"], "PASS")
            base_bytes = good.read_bytes()

            # A. Corrupt 1 bit inside quantized tensor payload
            q_entry = [t for t in man["tensors"] if t["qtype"] == pk.Q4_QT_HVX_Q8_G64][0]
            corrupt_pay = Path(td) / "corrupt_payload.q4img"
            buf = bytearray(base_bytes)
            buf[q_entry["file_offset"] + 123] ^= 0x01
            corrupt_pay.write_bytes(buf)
            with self.assertRaisesRegex(pk.VerifyError, "payload_sha256 MISMATCH"):
                pk.verify_q4img(corrupt_pay, verbose=False)
            self.assertEqual(pk.main(["--verify", str(corrupt_pay), "--quiet"]), 2)

            # B. Corrupt 1 bit inside tensor descriptor table (@4096)
            corrupt_desc = Path(td) / "corrupt_desc.q4img"
            buf2 = bytearray(base_bytes)
            buf2[4096 + 10] ^= 0x80
            corrupt_desc.write_bytes(buf2)
            with self.assertRaisesRegex(pk.VerifyError, "payload_sha256 MISMATCH"):
                pk.verify_q4img(corrupt_desc, verbose=False)

            # C. Corrupt 1 bit inside HexAnima preview projection (@preview_proj_off)
            corrupt_prev = Path(td) / "corrupt_preview.q4img"
            buf3 = bytearray(base_bytes)
            buf3[man["preview_proj_off"] + 64] ^= 0x04
            corrupt_prev.write_bytes(buf3)
            with self.assertRaisesRegex(pk.VerifyError, "payload_sha256 MISMATCH"):
                pk.verify_q4img(corrupt_prev, verbose=False)

    def test_09_cli_end_to_end_pack_and_verify(self) -> None:
        """Exercise pack_image_q4img.py CLI flags (--post-verify, --preview-proj, --verify-ref, BYOM exit 3)."""
        rng = np.random.default_rng(707)
        h = 512
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "cli_src.safetensors"
            save_file(
                {
                    "img_in.weight": _seeded_bf16(rng, (h, 128)),
                    "single_blocks.0.linear1.weight": _seeded_bf16(rng, (h, h)),
                },
                str(src_file),
            )
            custom_proj = Path(td) / "custom_proj.npy"
            proj_data = rng.normal(0.0, 0.1, size=(128, 12)).astype(np.float32)
            np.save(str(custom_proj), proj_data)

            out_path = Path(td) / "cli_out.q4img"
            rc = pk.main([
                "--arch", "flux2_klein_4b",
                "--profile", "q_max_w8",
                "--src", str(src_file),
                "--out", str(out_path),
                "--preview-proj", str(custom_proj),
                "--device", "cpu",
                "--post-verify",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            self.assertTrue(Path(str(out_path) + ".json").is_file())

            # Verify custom preview matrix round-tripped 0-ULP exact
            with open(out_path, "rb") as f:
                hdr = pk.unpack_img_header(f.read(4096))
                f.seek(hdr["preview_proj_off"])
                got_proj = np.frombuffer(f.read(hdr["preview_proj_bytes"]), dtype=np.float32).reshape(128, 12)
            self.assertTrue(np.array_equal(got_proj, proj_data))

            # CLI --verify --verify-ref
            rc_v = pk.main(["--verify", str(out_path), "--verify-ref", str(src_file), "--quiet"])
            self.assertEqual(rc_v, 0)

            # CLI BYOM without opt-in must exit with code 3
            rc_nc = pk.main([
                "--arch", "qwen_image_21_byom",
                "--src", str(src_file),
                "--out", str(Path(td) / "blocked.q4img"),
                "--device", "cpu",
                "--quiet",
            ])
            self.assertEqual(rc_nc, 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_10_cuda_cpu_quantization_parity(self) -> None:
        """Verify Q8_G64, W6_G64, and W4_FWHT execute cleanly on CUDA with CPU parity."""
        rng = np.random.default_rng(808)
        w_np = rng.normal(0.0, 0.05, size=(64, 512)).astype(np.float32)
        w_np[1, :64] = 1.0e-9  # exercise subnormal flushing on CUDA too
        w_cpu = torch.from_numpy(w_np)
        w_gpu = w_cpu.cuda()
        for fmt in ("Q8_G64", "W6_G64", "W4_FWHT"):
            _, _, cos_c, sqnr_c = pk.quantize_tile32_tensor(w_cpu, fmt)
            _, s_g, cos_g, sqnr_g = pk.quantize_tile32_tensor(w_gpu, fmt)
            sa = pk.audit_fp16_scales(s_g, label=f"cuda_{fmt}", fail_closed=True)
            self.assertEqual(sa["nan"] + sa["inf"] + sa["subnormal"] + sa["overflow"], 0)
            self.assertAlmostEqual(cos_g, cos_c, places=5)
            self.assertLess(abs(sqnr_g - sqnr_c), 0.05)

    def test_11_ming_image_02_fp8_and_oproj_guard(self) -> None:
        """Pack & verify mock Ming-Image-0.2-Design (MIT): FP8_E4M3 (row & G=64) + sd.cpp#2074 o_proj flag."""
        rng = np.random.default_rng(909)
        h, mlp = 768, 1024  # h % 256 == 0, h % 512 != 0 (mirrors real D=3840!)
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "ming02_mock.safetensors"
            sd = {
                "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h, 64)),
                "cap_embedder.1.weight": _seeded_bf16(rng, (h, 512)),
                "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h, 256)),
                "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h)),
                "context_refiner.0.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.feed_forward.w1.weight": _seeded_bf16(rng, (mlp, h)),
                "layers.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
                "layers.1.attention.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "layers.1.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
            }
            save_file(sd, str(src_file))

            # Test BOTH per-row (sg=0) and per-group-64 (sg=64) FP8_E4M3
            for sg in (0, 64):
                out_p = Path(td) / f"ming02_fp8_sg{sg}.q4img"
                man = pk.pack_q4img(
                    arch_name="ming_image_02",
                    profile_name="fp8_e4m3",
                    src_path=src_file,
                    out_path=out_p,
                    fp8_scale_group=sg,
                    device_str="cpu",
                    verbose=False,
                )
                self.assertEqual(man["arch_id"], pk.Q4_IMG_ARCH_MING_IMAGE_02)
                self.assertEqual(man["license_spdx"], "MIT")
                self.assertTrue(man["commercial_ok"])
                self.assertIn("FP8_E4M3", man["counts_by_fmt"])
                self.assertGreaterEqual(man["quant_weight_cos_min"], 0.999)

                # Confirm EVERY attention o_proj carries Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16 (sd.cpp#2074)
                oprojs = [t for t in man["tensors"] if t["role_id"] == pk.Q4_IMG_ROLE_SGL_ATTN_OUT]
                self.assertEqual(len(oprojs), 3)
                for op in oprojs:
                    self.assertTrue(bool(op["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16))
                    self.assertEqual(op["qtype"], pk.Q4_IMG_QT_FP8_E4M3)
                    self.assertEqual(op["plane_off"][2], sg)

                vres = pk.verify_q4img(out_p, ref_src_path=src_file, verbose=False)
                self.assertEqual(vres["status"], "PASS")
                self.assertEqual(vres["license_spdx"], "MIT")
                self.assertTrue(vres["commercial_ok"])
                self.assertGreaterEqual(vres["ref_cos_min"], 0.999)

    def test_12_ming_bailing_te_asymmetric_moe_and_vision_strip(self) -> None:
        """Verify BailingMoeV2 TE: strips vision by default, W4 routed experts, BF16 router, W8 shared/connector."""
        rng = np.random.default_rng(1010)
        h, exp_inter = 512, 256
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "ming_bailing_te.safetensors"
            sd = {
                "model.embed_tokens.weight": _seeded_bf16(rng, (64, h)),
                "lm_head.weight": _seeded_bf16(rng, (64, h)),
                "model.layers.0.input_layernorm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "model.layers.0.self_attn.q_proj.weight": _seeded_bf16(rng, (h, h)),
                "model.layers.0.mlp.gate.weight": _seeded_bf16(rng, (32, h)),
                "model.layers.0.mlp.experts.0.gate_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.layers.0.mlp.experts.0.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
                "model.layers.0.mlp.shared_experts.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
                # Simulate HF FP32 Qwen2-1.5B connector (must compress from FP32 -> Q8_G64!)
                "connector.layers.0.mlp.down_proj.weight": torch.from_numpy(
                    rng.normal(0.0, 0.04, size=(h, h)).astype(np.float32)
                ),
                # Unused vision tower (must strip by default unless --keep-vision!)
                "visual.blocks.0.attn.qkv.weight": _seeded_bf16(rng, (h, h)),
            }
            save_file(sd, str(src_file))

            # 1. Default: strips vision tower + lm_head
            out_novis = Path(td) / "bailing_te_novis.q4img"
            man = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out_novis,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["arch_id"], pk.Q4_IMG_ARCH_MING_BAILING_TE)
            self.assertEqual(man["license_spdx"], "MIT")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["dropped_count"], 2)  # lm_head + visual.blocks.0
            by_name = {t["name"]: t for t in man["tensors"]}
            self.assertEqual(by_name["model.layers.0.mlp.gate.weight"]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(by_name["model.layers.0.mlp.experts.0.gate_proj.weight"]["qtype"], pk.Q4_QT_HVX_W4_G64)
            self.assertEqual(by_name["model.layers.0.mlp.experts.0.down_proj.weight"]["qtype"], pk.Q4_QT_HVX_W4_G64)
            self.assertEqual(by_name["model.layers.0.mlp.shared_experts.down_proj.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            # FP32 connector (512*512*4 = 1,048,576 B) shrunk to Q8_G64 (270,336 B = ~3.88x smaller!)
            conn = by_name["connector.layers.0.mlp.down_proj.weight"]
            self.assertEqual(conn["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(conn["role_id"], pk.Q4_IMG_ROLE_TE_CONNECTOR)
            self.assertLess(conn["byte_size"], 300_000)
            self.assertEqual(pk.verify_q4img(out_novis, ref_src_path=src_file, verbose=False)["status"], "PASS")

            # 2. With --keep-vision: retains Q4_IMG_ROLE_TE_VISION
            out_vis = Path(td) / "bailing_te_vis.q4img"
            man_v = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out_vis,
                keep_vision=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man_v["dropped_count"], 1)  # only lm_head dropped
            self.assertTrue(any(t["role_id"] == pk.Q4_IMG_ROLE_TE_VISION for t in man_v["tensors"]))
            self.assertEqual(pk.verify_q4img(out_vis, verbose=False)["status"], "PASS")

    def test_13_firered_edit_11_and_qwen_2512_merge_lora_and_w4_svd_r128(self) -> None:
        """Verify --merge-lora in BF16 BEFORE W4_SVD_R128/R64 companion packing & full verify."""
        rng = np.random.default_rng(1111)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "firered_base.safetensors"
            # Construct img_mlp with salient rank-16 outlier structure so SVDQuant shines
            u_sp = rng.normal(0.0, 1.0, size=(mlp, 16)).astype(np.float32)
            v_sp = rng.normal(0.0, 1.0, size=(16, h)).astype(np.float32)
            w_mlp_up = torch.from_numpy(
                rng.normal(0.0, 0.025, size=(mlp, h)).astype(np.float32) + 0.12 * (u_sp @ v_sp)
            ).to(torch.bfloat16)

            sd = {
                "img_in.weight": _seeded_bf16(rng, (h, 64)),
                "txt_in.weight": _seeded_bf16(rng, (h, 512)),
                "time_text_embed.timestep_embedder.linear_1.weight": _seeded_bf16(rng, (h, 256)),
                "time_text_embed.timestep_embedder.linear_2.weight": _seeded_bf16(rng, (h, h)),
                "norm_out.linear.weight": _seeded_bf16(rng, (2 * h, h)),
                "proj_out.weight": _seeded_bf16(rng, (64, h)),
                "transformer_blocks.1.img_mod.1.weight": _seeded_bf16(rng, (6 * h, h)),
                "transformer_blocks.1.attn.to_q.weight": _seeded_bf16(rng, (h, h)),
                "transformer_blocks.1.attn.to_k.weight": _seeded_bf16(rng, (h, h)),
                "transformer_blocks.1.attn.to_v.weight": _seeded_bf16(rng, (h, h)),
                "transformer_blocks.1.attn.to_out.0.weight": _seeded_bf16(rng, (h, h)),
                "transformer_blocks.1.img_mlp.net.0.proj.weight": w_mlp_up,
                "transformer_blocks.1.img_mlp.net.2.weight": _seeded_bf16(rng, (h, mlp)),
            }
            save_file(sd, str(src_file))

            # Synthetic 8-step Lightning LoRA testing BOTH PEFT (.lora_A/.lora_B) & Kohya (.lora_down/.lora_up)
            lora_file = Path(td) / "lightning_8steps.safetensors"
            lora_sd = {
                "transformer.transformer_blocks.1.attn.to_q.lora_A.weight": _seeded_bf16(rng, (16, h), std=0.15),
                "transformer.transformer_blocks.1.attn.to_q.lora_B.weight": _seeded_bf16(rng, (h, 16), std=0.15),
                "diffusion_model.transformer_blocks.1.img_mlp.net.0.proj.lora_down.weight": _seeded_bf16(rng, (16, h), std=0.15),
                "diffusion_model.transformer_blocks.1.img_mlp.net.0.proj.lora_up.weight": _seeded_bf16(rng, (mlp, 16), std=0.15),
                "diffusion_model.transformer_blocks.1.img_mlp.net.0.proj.alpha": torch.tensor(32.0, dtype=torch.float32),
            }
            save_file(lora_sd, str(lora_file))

            out_svd = Path(td) / "firered_svd128.q4img"
            man = pk.pack_q4img(
                arch_name="firered_edit_11",
                profile_name="w4_svd_r128",
                src_path=src_file,
                out_path=out_svd,
                merge_lora_path=lora_file,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["arch_id"], pk.Q4_IMG_ARCH_FIRERED_EDIT_11)
            self.assertEqual(man["license_spdx"], "Apache-2.0")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["lora_merged_layers"], 2)  # fused to_q + img_mlp.net.0.proj
            self.assertEqual(man["svd_tensor_count"], 2)    # img_mlp.net.0.proj + img_mlp.net.2
            self.assertGreaterEqual(man["quant_weight_cos_min"], 0.997)
            by_name_m = {t["name"]: t for t in man["tensors"]}
            self.assertGreaterEqual(by_name_m["transformer_blocks.1.img_mlp.net.0.proj.weight"]["cos"], 0.9999)

            # Confirm 3-descriptor SVD companion layout (main W4_G64 + SVD_A + SVD_B)
            svd_mains = [t for t in man["tensors"] if t["flags"] & pk.Q4_IMG_TFLAG_HAS_SVD_LOWRANK]
            self.assertEqual(len(svd_mains), 2)
            for sm in svd_mains:
                idx = sm["index"]
                self.assertEqual(sm["plane_off"][3], 128)
                ta = man["tensors"][idx + 1]
                tb = man["tensors"][idx + 2]
                self.assertTrue(bool(ta["flags"] & pk.Q4_IMG_TFLAG_SVD_FACTOR_A))
                self.assertTrue(bool(tb["flags"] & pk.Q4_IMG_TFLAG_SVD_FACTOR_B))
                self.assertEqual(ta["dims"][:2], [sm["dims"][0], 128])
                self.assertEqual(tb["dims"][:2], [128, sm["dims"][1]])

            # Verify round-trip WITH ref_lora_path -> high cosine >= 0.997!
            v_with_lora = pk.verify_q4img(out_svd, ref_src_path=src_file, ref_lora_path=lora_file, verbose=False)
            self.assertEqual(v_with_lora["status"], "PASS")
            self.assertGreaterEqual(v_with_lora["ref_cos_min"], 0.997)

            # Verify against UN-MERGED base -> cosine drops noticeably (proving LoRA delta actually merged!)
            v_no_lora = pk.verify_q4img(out_svd, ref_src_path=src_file, verbose=False)
            self.assertLess(v_no_lora["ref_cos_min"], v_with_lora["ref_cos_min"] - 0.01)

            # Also check qwen_image_2512 + w4_svd_r64 + bf16 SVD companion dtype
            out_q2512 = Path(td) / "qwen2512_svd64.q4img"
            m2512 = pk.pack_q4img(
                arch_name="qwen_image_2512",
                profile_name="w4_svd_r64",
                src_path=src_file,
                out_path=out_q2512,
                svd_dtype="bf16",
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m2512["arch_id"], pk.Q4_IMG_ARCH_QWEN_IMAGE_2512)
            self.assertNotEqual(m2512["source_sha256"], man["source_sha256"])  # LoRA changes source_sha256
            self.assertEqual(pk.verify_q4img(out_q2512, ref_src_path=src_file, verbose=False)["status"], "PASS")

            # Fail-closed guard: unrelated LoRA matching 0 base weights MUST fail!
            bad_lora = Path(td) / "bad_lora.safetensors"
            save_file(
                {
                    "nonexistent.layer.lora_A.weight": _seeded_bf16(rng, (8, 64)),
                    "nonexistent.layer.lora_B.weight": _seeded_bf16(rng, (64, 8)),
                },
                str(bad_lora),
            )
            with self.assertRaises(ValueError):
                pk.pack_q4img(
                    arch_name="firered_edit_11",
                    profile_name="w4_svd_r64",
                    src_path=src_file,
                    out_path=Path(td) / "should_fail.q4img",
                    merge_lora_path=bad_lora,
                    device_str="cpu",
                    verbose=False,
                )

    def test_14_vae_qwen_wan_shared_bf16_and_5d_conv3d(self) -> None:
        """Pack & verify shared AutoencoderKLQwenImage (vae_qwen_wan): BF16 + FP32 flags + 5D Conv3d."""
        rng = np.random.default_rng(1212)
        with tempfile.TemporaryDirectory() as td:
            src_file = Path(td) / "wan_vae.safetensors"
            sd = {
                "decoder.conv_in.weight": _seeded_bf16(rng, (96, 16, 3, 3, 3)),
                "decoder.conv_in.bias": _seeded_bf16(rng, (96,)),
                "decoder.up_blocks.0.resnets.0.norm1.weight": _seeded_bf16(rng, (96,), std=0.2),
                "decoder.up_blocks.0.resnets.0.conv1.weight": _seeded_bf16(rng, (96, 96, 3, 3, 3)),
                "decoder.conv_out.weight": _seeded_bf16(rng, (3, 96, 3, 3, 3)),
                "bn.num_batches_tracked": torch.tensor(50, dtype=torch.int64),
            }
            save_file(sd, str(src_file))

            out_wan = Path(td) / "vae_qwen_wan.q4img"
            man = pk.pack_q4img(
                arch_name="vae_qwen_wan",
                profile_name="q_max_w8",
                src_path=src_file,
                out_path=out_wan,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["arch_id"], pk.Q4_IMG_ARCH_VAE_QWEN_WAN)
            self.assertEqual(man["license_spdx"], "Apache-2.0")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["dropped_count"], 1)
            self.assertEqual(list(man["counts_by_fmt"].keys()), ["BF16"])
            by_name = {t["name"]: t for t in man["tensors"]}
            c3d = by_name["decoder.conv_in.weight"]
            self.assertEqual(c3d["orig_shape"], [96, 16, 3, 3, 3])
            self.assertEqual(c3d["dims"], [96, 48, 3, 3])
            self.assertEqual(c3d["byte_size"], 96 * 16 * 3 * 3 * 3 * 2)
            self.assertTrue(bool(c3d["flags"] & pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ))
            self.assertEqual(pk.verify_q4img(out_wan, verbose=False)["status"], "PASS")

    def test_15_ming_bailing_te_real_layout_double_prefix_and_multisubdir(self) -> None:
        """Verify real Ming-Image-0.2-Design TE layout: double model.model., vision., audio/image gates,
        exact [512,2048]/[2048,512] W4_G64 expert alignment, and mllm/+connector/+mlp/ multi-subdir root."""
        rng = np.random.default_rng(1313)
        h, exp_inter, qkv_out, conn_h = 2048, 512, 3072, 1536
        with tempfile.TemporaryDirectory() as td:
            ming_root = Path(td) / "Ming-Image-0.2-Design"
            mllm_dir = ming_root / "mllm"
            conn_dir = ming_root / "connector"
            mlp_dir = ming_root / "mlp"

            # 1. mllm/ (2 shards, double model.model.* prefix, audio_gate/image_gate, vision.*, linear_proj.*)
            mllm_s0: Dict[str, torch.Tensor] = {
                "model.model.word_embeddings.weight": _seeded_bf16(rng, (64, h)),
                "model.model.norm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "model.lm_head.weight": _seeded_bf16(rng, (64, h)),
                # Layer 0: dense MLP + BailingMoeV2 attention naming
                "model.model.layers.0.input_layernorm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "model.model.layers.0.post_attention_layernorm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "model.model.layers.0.attention.query_key_value.weight": _seeded_bf16(rng, (qkv_out, h)),
                "model.model.layers.0.attention.dense.weight": _seeded_bf16(rng, (h, h)),
                "model.model.layers.0.attention.q_norm.weight": _seeded_bf16(rng, (128,), std=0.2),
                "model.model.layers.0.attention.k_norm.weight": _seeded_bf16(rng, (128,), std=0.2),
                "model.model.layers.0.mlp.gate_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.0.mlp.up_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.0.mlp.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
                # Vision tower with real `vision.` prefix (must strip by default!)
                "vision.blocks.0.attn.qkv.weight": _seeded_bf16(rng, (512, 512)),
                "vision.blocks.31.mlp.down_proj.weight": _seeded_bf16(rng, (512, 512)),
                "vision.merger.mlp.0.weight": _seeded_bf16(rng, (512, 512)),
                "vision.patch_embed.proj.weight": _seeded_bf16(rng, (64, 3, 2, 14, 14)),
                # In-mllm linear_proj -> Q4_IMG_ROLE_TE_CONNECTOR
                "linear_proj.0.weight": _seeded_bf16(rng, (h, h)),
                "linear_proj.0.bias": _seeded_bf16(rng, (h,), std=0.05),
                "linear_proj.2.weight": _seeded_bf16(rng, (h, h)),
                "linear_proj.2.bias": _seeded_bf16(rng, (h,), std=0.05),
            }
            mllm_s1: Dict[str, torch.Tensor] = {
                # Layer 1: sparse MoE layer with exact real [512,2048] / [2048,512] experts + 3 modality gates
                "model.model.layers.1.attention.query_key_value.weight": _seeded_bf16(rng, (qkv_out, h)),
                "model.model.layers.1.attention.dense.weight": _seeded_bf16(rng, (h, h)),
                "model.model.layers.1.mlp.gate.weight": _seeded_bf16(rng, (256, h)),
                "model.model.layers.1.mlp.gate.expert_bias": _seeded_bf16(rng, (256,), std=0.02),
                "model.model.layers.1.mlp.audio_gate.weight": _seeded_bf16(rng, (256, h)),
                "model.model.layers.1.mlp.audio_gate.expert_bias": _seeded_bf16(rng, (256,), std=0.02),
                "model.model.layers.1.mlp.image_gate.weight": _seeded_bf16(rng, (256, h)),
                "model.model.layers.1.mlp.image_gate.expert_bias": _seeded_bf16(rng, (256,), std=0.02),
                "model.model.layers.1.mlp.experts.0.gate_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.experts.0.up_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.experts.0.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
                "model.model.layers.1.mlp.experts.1.gate_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.experts.1.up_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.experts.1.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
                "model.model.layers.1.mlp.shared_experts.gate_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.shared_experts.up_proj.weight": _seeded_bf16(rng, (exp_inter, h)),
                "model.model.layers.1.mlp.shared_experts.down_proj.weight": _seeded_bf16(rng, (h, exp_inter)),
            }
            _write_sharded_mock(
                mllm_dir,
                mllm_s0,
                mllm_s1,
                {
                    "llm_config": {
                        "hidden_size": h,
                        "intermediate_size": 5120,
                        "moe_intermediate_size": exp_inter,
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "head_dim": None,  # ensure JSON null never triggers TypeError!
                        "rope_theta": 600000.0,
                        "rms_norm_eps": 1e-6,
                    }
                },
            )

            # 2. connector/ (2 shards, Qwen2-1.5B style keys that would collide without `connector.` prefix!)
            conn_s0: Dict[str, torch.Tensor] = {
                "model.embed_tokens.weight": _seeded_bf16(rng, (128, conn_h)),
                "model.layers.0.self_attn.q_proj.weight": _seeded_bf16(rng, (conn_h, conn_h)),
                "model.layers.1.mlp.down_proj.weight": _seeded_bf16(rng, (conn_h, conn_h)),
            }
            conn_s1: Dict[str, torch.Tensor] = {
                "model.layers.9.mlp.down_proj.weight": _seeded_bf16(rng, (conn_h, conn_h)),
                "model.norm.weight": _seeded_bf16(rng, (conn_h,), std=0.2),
            }
            _write_sharded_mock(conn_dir, conn_s0, conn_s1, {"hidden_size": conn_h})

            # 3. mlp/ (single model.safetensors -> `projector.` prefix)
            mlp_dir.mkdir(parents=True, exist_ok=True)
            save_file(
                {
                    "proj_directvlm.0.weight": _seeded_bf16(rng, (conn_h, h)),
                    "proj_in.0.weight": _seeded_bf16(rng, (conn_h, h)),
                    "proj_in.0.bias": _seeded_bf16(rng, (conn_h,), std=0.05),
                    "proj_out.0.weight": _seeded_bf16(rng, (h, conn_h)),
                    "query_tokens_dict.16x16": _seeded_bf16(rng, (256, conn_h)),
                },
                str(mlp_dir / "model.safetensors"),
            )

            # A. Pack from Ming repo root (auto-ingests mllm/ + connector/ + mlp/, strips vision.* + lm_head)
            out_root = Path(td) / "ming_te_full.q4img"
            man = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=ming_root,
                out_path=out_root,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man["arch_id"], pk.Q4_IMG_ARCH_MING_BAILING_TE)
            self.assertEqual(man["license_spdx"], "MIT")
            self.assertTrue(man["commercial_ok"])
            self.assertEqual(man["ingested_subdirs"], ["mllm", "connector", "mlp"])
            self.assertEqual(man["dropped_count"], 5)  # 1 lm_head + 4 vision.* keys
            # mllm has layers 0..1 -> n_single_layers MUST stay 2 (not polluted to 10 by connector.model.layers.9!)
            self.assertEqual(man["n_single_layers"], 2)

            by_name = {t["name"]: t for t in man["tensors"]}

            # Double-prefixed embeddings & final norm
            emb = by_name["model.model.word_embeddings.weight"]
            self.assertEqual(emb["role_id"], pk.Q4_IMG_ROLE_TE_EMBED_TOKENS)
            self.assertEqual(emb["qtype"], pk.Q4_QT_BF16)
            self.assertTrue(bool(emb["flags"] & pk.Q4_IMG_TFLAG_O_DIRECT_ROW))
            self.assertEqual(by_name["model.model.norm.weight"]["role_id"], pk.Q4_IMG_ROLE_TE_FINAL_NORM)
            self.assertEqual(by_name["model.model.norm.weight"]["qtype"], pk.Q4_QT_BF16)

            # All 3 modality routers + expert_bias strictly pinned BF16 + FP32_ACCUM_REQ
            for rname in (
                "model.model.layers.1.mlp.gate.weight",
                "model.model.layers.1.mlp.gate.expert_bias",
                "model.model.layers.1.mlp.audio_gate.weight",
                "model.model.layers.1.mlp.audio_gate.expert_bias",
                "model.model.layers.1.mlp.image_gate.weight",
                "model.model.layers.1.mlp.image_gate.expert_bias",
            ):
                rt = by_name[rname]
                self.assertEqual(rt["role_id"], pk.Q4_IMG_ROLE_TE_MOE_ROUTER, rname)
                self.assertEqual(rt["qtype"], pk.Q4_QT_BF16, rname)
                self.assertTrue(bool(rt["flags"] & pk.Q4_IMG_TFLAG_BF16_PINNED), rname)
                self.assertTrue(bool(rt["flags"] & pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ), rname)

            # ALL 6 sparse routed expert weights ([512, 2048] & [2048, 512]) MUST pack as W4_G64!
            for eidx in (0, 1):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    ek = f"model.model.layers.1.mlp.experts.{eidx}.{proj}.weight"
                    et = by_name[ek]
                    self.assertEqual(et["role_id"], pk.Q4_IMG_ROLE_TE_MOE_EXPERTS, ek)
                    self.assertEqual(et["qtype"], pk.Q4_QT_HVX_W4_G64, ek)
                    self.assertEqual(et["byte_size"], 557056, ek)  # exact 17*K*(N/32) = 544 KiB

            # Shared experts, attention (query_key_value + dense), dense layer-0 MLP -> Q8_G64
            for w8k, exp_role in (
                ("model.model.layers.0.attention.query_key_value.weight", pk.Q4_IMG_ROLE_TE_Q_PROJ),
                ("model.model.layers.0.attention.dense.weight", pk.Q4_IMG_ROLE_TE_O_PROJ),
                ("model.model.layers.0.mlp.gate_proj.weight", pk.Q4_IMG_ROLE_TE_GATE_PROJ),
                ("model.model.layers.0.mlp.down_proj.weight", pk.Q4_IMG_ROLE_TE_DOWN_PROJ),
                ("model.model.layers.1.mlp.shared_experts.gate_proj.weight", pk.Q4_IMG_ROLE_TE_MOE_SHARED),
                ("model.model.layers.1.mlp.shared_experts.down_proj.weight", pk.Q4_IMG_ROLE_TE_MOE_SHARED),
                ("linear_proj.0.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("linear_proj.2.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("connector.model.embed_tokens.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("connector.model.layers.0.self_attn.q_proj.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("connector.model.layers.1.mlp.down_proj.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("connector.model.layers.9.mlp.down_proj.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("projector.proj_directvlm.0.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("projector.proj_in.0.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
                ("projector.proj_out.0.weight", pk.Q4_IMG_ROLE_TE_CONNECTOR),
            ):
                wt = by_name[w8k]
                self.assertEqual(wt["role_id"], exp_role, w8k)
                self.assertEqual(wt["qtype"], pk.Q4_QT_HVX_Q8_G64, w8k)

            # Query tokens stay BF16 even when 2D [256, 1536]
            qt = by_name["projector.query_tokens_dict.16x16"]
            self.assertEqual(qt["role_id"], pk.Q4_IMG_ROLE_TE_CONNECTOR)
            self.assertEqual(qt["qtype"], pk.Q4_QT_BF16)
            self.assertTrue(bool(qt["flags"] & pk.Q4_IMG_TFLAG_BF16_PINNED))

            # Vision keys must be completely absent by default
            self.assertFalse(any(t["role_id"] == pk.Q4_IMG_ROLE_TE_VISION for t in man["tensors"]))

            # Verify header picked up nested llm_config geometry cleanly (despite head_dim=None!)
            with open(out_root, "rb") as f:
                hdr = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr["hidden_size"], h)
            self.assertEqual(hdr["mlp_dim"], exp_inter)
            self.assertEqual(hdr["head_dim"], 128)
            self.assertEqual(hdr["n_kv_heads"], 4)

            # Full round-trip --verify --verify-ref against Ming repo root!
            vres = pk.verify_q4img(out_root, ref_src_path=ming_root, verbose=False)
            self.assertEqual(vres["status"], "PASS")
            self.assertGreaterEqual(vres["ref_cos_min"], 0.99)

            # B. Pack single mllm/ subdir directly (standalone mode)
            out_mllm_only = Path(td) / "ming_te_mllm_only.q4img"
            man_m = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=mllm_dir,
                out_path=out_mllm_only,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man_m["ingested_subdirs"], [])
            self.assertFalse(any(t["name"].startswith(("connector.", "projector.")) for t in man_m["tensors"]))
            self.assertEqual(pk.verify_q4img(out_mllm_only, ref_src_path=mllm_dir, verbose=False)["status"], "PASS")

            # C. Pack Ming repo root with --keep-vision (retains all 4 vision.* keys including 5D Conv3d!)
            out_vis = Path(td) / "ming_te_vis.q4img"
            man_v = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=ming_root,
                out_path=out_vis,
                keep_vision=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man_v["dropped_count"], 1)  # only model.lm_head.weight dropped
            vis_tensors = [t for t in man_v["tensors"] if t["role_id"] == pk.Q4_IMG_ROLE_TE_VISION]
            self.assertEqual(len(vis_tensors), 4)
            self.assertEqual(pk.verify_q4img(out_vis, ref_src_path=ming_root, verbose=False)["status"], "PASS")

            # D. Fail-closed: non-TE arch pointing at repo root MUST NOT accidentally ingest mllm/
            with self.assertRaises(FileNotFoundError):
                pk.pack_q4img(
                    arch_name="ming_image_02",
                    profile_name="fp8_e4m3",
                    src_path=ming_root,
                    out_path=Path(td) / "should_fail_dit.q4img",
                    device_str="cpu",
                    verbose=False,
                )

    def test_16_convrot_fwht64_q8_and_real_flux2_config_guards(self) -> None:
        """Verify --fwht64 ConvRot on Q8_G64 (W8A8 INT8 HMX + BF16 AdaLN), plus real FLUX.2 config & VAE dir guards."""
        rng = np.random.default_rng(1414)
        h, mlp = 768, 1024  # h % 256 == 0 (mirrors real Ming D=3840)
        with tempfile.TemporaryDirectory() as td:
            # 1. Ming-Image-0.2-Design with 18x channel outliers (post-AdaLN W8A8 stress)
            ming_src = Path(td) / "ming02_q8_src.safetensors"
            w_out = rng.normal(0.0, 0.04, size=(h, h)).astype(np.float32)
            w_out[:, 5::64] *= 18.0
            sd_ming = {
                "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h, 64)),
                "cap_embedder.1.weight": _seeded_bf16(rng, (h, 512)),
                "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h, 256)),
                "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h, h)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (h, 256)),
                "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h)),
                "layers.0.adaLN_modulation.0.weight": _seeded_bf16(rng, (4 * h, 256)),
                "layers.0.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                "layers.0.attention.to_out.0.weight": torch.from_numpy(w_out).to(torch.bfloat16),
                "layers.0.feed_forward.w1.weight": _seeded_bf16(rng, (mlp, h)),
                "layers.0.feed_forward.w3.weight": _seeded_bf16(rng, (mlp, h)),
                "layers.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
            }
            save_file(sd_ming, str(ming_src))

            # 1A. Plain q_max_w8: ALL 6 block linears (incl. adaLN) pack as Q8_G64, fwht_block_size=0
            out_q8 = Path(td) / "ming_q8_plain.q4img"
            m_q8 = pk.pack_q4img(
                arch_name="ming_image_02",
                profile_name="q_max_w8",
                src_path=ming_src,
                out_path=out_q8,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_q8["counts_by_fmt"]["Q8_G64"], 6)
            by_q8 = {t["name"]: t for t in m_q8["tensors"]}
            self.assertEqual(by_q8["layers.0.adaLN_modulation.0.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(by_q8["layers.0.attention.to_out.0.weight"]["fwht_block_size"], 0)
            self.assertTrue(bool(by_q8["layers.0.attention.to_out.0.weight"]["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16))
            self.assertEqual(pk.verify_q4img(out_q8, ref_src_path=ming_src, verbose=False)["status"], "PASS")

            # 1B. ConvRot --fwht64 q_max_w8: 5 block GEMMs -> Q8_FWHT (FWHT64 + seed), per-block AdaLN -> BF16!
            out_fw = Path(td) / "ming_q8_fwht64.q4img"
            m_fw = pk.pack_q4img(
                arch_name="ming_image_02",
                profile_name="q_max_w8",
                src_path=ming_src,
                out_path=out_fw,
                fwht64=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertTrue(m_fw["quant_profile"].endswith("-fwht64"))
            self.assertEqual(m_fw["counts_by_fmt"]["Q8_FWHT"], 5)
            by_fw = {t["name"]: t for t in m_fw["tensors"]}
            ad = by_fw["layers.0.adaLN_modulation.0.weight"]
            self.assertEqual(ad["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(ad["fwht_block_size"], 0)
            self.assertTrue(bool(ad["flags"] & pk.Q4_IMG_TFLAG_BF16_PINNED))
            self.assertTrue(bool(ad["flags"] & pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ))
            op_fw = by_fw["layers.0.attention.to_out.0.weight"]
            self.assertEqual(op_fw["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(op_fw["fwht_block_size"], 64)
            self.assertTrue(bool(op_fw["flags"] & pk.Q4_IMG_TFLAG_FWHT64))
            self.assertTrue(bool(op_fw["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16))
            # FWHT-64 crushes 18x outliers -> substantially higher SQNR than plain Q8_G64!
            self.assertGreater(op_fw["sqnr_db"], by_q8["layers.0.attention.to_out.0.weight"]["sqnr_db"] + 4.0)
            v_fw = pk.verify_q4img(out_fw, ref_src_path=ming_src, verbose=False)
            self.assertEqual(v_fw["status"], "PASS")
            self.assertGreaterEqual(v_fw["ref_cos_min"], 0.9999)

            # 2. Real Diffusers FLUX.2-klein-4B transformer/config.json (attention_head_dim/eps/mlp_ratio)
            dit_dir = Path(td) / "flux2_transformer"
            dit_dir.mkdir(parents=True)
            save_file(
                {
                    "x_embedder.weight": _seeded_bf16(rng, (512, 128)),
                    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": _seeded_bf16(rng, (1024, 512)),
                },
                str(dit_dir / "diffusion_pytorch_model.safetensors"),
            )
            (dit_dir / "config.json").write_text(
                json.dumps({
                    "attention_head_dim": 128,
                    "eps": 1e-6,
                    "in_channels": 128,
                    "joint_attention_dim": 7680,
                    "mlp_ratio": 3.0,
                    "num_attention_heads": 24,
                    "rope_theta": 2000,
                }),
                encoding="utf-8",
            )
            out_f2 = Path(td) / "flux2_cfg.q4img"
            pk.pack_q4img(
                arch_name="flux2_klein_4b",
                profile_name="q_max_w8",
                src_path=dit_dir,
                out_path=out_f2,
                device_str="cpu",
                verbose=False,
            )
            with open(out_f2, "rb") as f:
                hdr_f2 = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr_f2["hidden_size"], 3072)
            self.assertEqual(hdr_f2["mlp_dim"], 9216)
            self.assertEqual(hdr_f2["head_dim"], 128)
            self.assertEqual(hdr_f2["in_channels"], 128)
            self.assertEqual(hdr_f2["txt_dim"], 7680)
            self.assertAlmostEqual(hdr_f2["norm_eps"], 1e-6, places=9)

            # 3. Real FLUX.2 VAE config.json (in_channels=3 RGB vs latent_channels=32, patch=[2,2] -> hdr.in_channels=128)
            #    AND multi-file FLUX.2-small-decoder dir (diffusion_pytorch_model.safetensors + small_decoder.safetensors)
            vae_dir = Path(td) / "flux2_small_vae"
            vae_dir.mkdir(parents=True)
            bn_m = rng.normal(0.0, 0.2, size=(128,)).astype(np.float32)
            bn_v = rng.uniform(0.5, 2.0, size=(128,)).astype(np.float32)
            save_file(
                {
                    "bn.running_mean": torch.from_numpy(bn_m).to(torch.bfloat16),
                    "bn.running_var": torch.from_numpy(bn_v).to(torch.bfloat16),
                    "bn.num_batches_tracked": torch.tensor(42, dtype=torch.int64),
                    "decoder.conv_in.weight": _seeded_bf16(rng, (384, 32, 3, 3)),
                },
                str(vae_dir / "diffusion_pytorch_model.safetensors"),
            )
            # Sibling non-shard alternate file (must NOT collide when pointing --src at vae_dir!)
            save_file(
                {"conv_in.weight": _seeded_bf16(rng, (384, 32, 3, 3))},
                str(vae_dir / "small_decoder.safetensors"),
            )
            (vae_dir / "config.json").write_text(
                json.dumps({
                    "in_channels": 3,
                    "out_channels": 3,
                    "latent_channels": 32,
                    "patch_size": [2, 2],
                    "batch_norm_eps": 0.0001,
                }),
                encoding="utf-8",
            )
            out_vae = Path(td) / "flux2_small_vae.q4img"
            m_vae = pk.pack_q4img(
                arch_name="vae_flux2",
                profile_name="q_max_w8",
                src_path=vae_dir,
                out_path=out_vae,
                device_str="cpu",
                verbose=False,
            )
            with open(out_vae, "rb") as f:
                hdr_v = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr_v["in_channels"], 128)  # 32 * 2 * 2, NOT clobbered to RGB 3!
            self.assertEqual(hdr_v["vae_bn_channels"], 128)
            self.assertAlmostEqual(m_vae["vae_bn_eps"], 1e-4, places=7)
            self.assertEqual(m_vae["tensor_count"], 3)  # only diffusion_pytorch_model.safetensors ingested!
            self.assertEqual(pk.verify_q4img(out_vae, verbose=False)["status"], "PASS")

    def test_17_q_max_w8_row_chained_k_fwht64_across_ming_flux2_te(self) -> None:
        """Verify --profile q_max_w8_row (+ --fwht64) chained-K W8A8 ABI on ming_image_02, flux2_klein_4b, and qwen3_4b_te."""
        rng = np.random.default_rng(1515)
        h, mlp = 768, 1024
        with tempfile.TemporaryDirectory() as td:
            # 1. Ming-Image-0.2-Design with 18x post-AdaLN channel outliers
            ming_src = Path(td) / "ming_w8row.safetensors"
            w_out = rng.normal(0.0, 0.04, size=(h, h)).astype(np.float32)
            w_out[:, 3::64] *= 18.0
            save_file(
                {
                    "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h, 64)),
                    "cap_embedder.1.weight": _seeded_bf16(rng, (h, 512)),
                    "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h, 256)),
                    "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h, h)),
                    "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (h, 256)),
                    "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h)),
                    "layers.0.adaLN_modulation.0.weight": _seeded_bf16(rng, (4 * h, 256)),
                    "layers.0.attention.to_q.weight": _seeded_bf16(rng, (h, h)),
                    "layers.0.attention.to_k.weight": _seeded_bf16(rng, (h, h)),
                    "layers.0.attention.to_v.weight": _seeded_bf16(rng, (h, h)),
                    "layers.0.attention.to_out.0.weight": torch.from_numpy(w_out).to(torch.bfloat16),
                    "layers.0.feed_forward.w1.weight": _seeded_bf16(rng, (mlp, h)),
                    "layers.0.feed_forward.w3.weight": _seeded_bf16(rng, (mlp, h)),
                    "layers.0.feed_forward.w2.weight": _seeded_bf16(rng, (h, mlp)),
                },
                str(ming_src),
            )

            # 1A. Plain q_max_w8_row (unrotated)
            out_row = Path(td) / "ming_w8row.q4img"
            m_row = pk.pack_q4img(
                arch_name="ming_image_02",
                profile_name="q_max_w8_row",
                src_path=ming_src,
                out_path=out_row,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_row["counts_by_fmt"]["Q8_ROW"], 6)
            by_row = {t["name"]: t for t in m_row["tensors"]}
            self.assertEqual(pk.verify_q4img(out_row, ref_src_path=ming_src, verbose=False)["status"], "PASS")

            # 1B. q_max_w8_row + --fwht64 via CLI (--post-verify)
            out_rfw = Path(td) / "ming_w8row_fwht64.q4img"
            rc = pk.main([
                "--arch", "ming_image_02",
                "--profile", "q_max_w8_row",
                "--fwht64",
                "--src", str(ming_src),
                "--out", str(out_rfw),
                "--device", "cpu",
                "--post-verify",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            m_rfw = json.loads(Path(str(out_rfw) + ".json").read_text(encoding="utf-8"))
            self.assertEqual(m_rfw["quant_profile"], "ming-image-02-w8row-bf16glob-v1-fwht64")
            self.assertEqual(m_rfw["counts_by_fmt"]["Q8_ROW_FWHT"], 5)
            by_rfw = {t["name"]: t for t in m_rfw["tensors"]}

            # Verify exact #1199/#1200 binary descriptor ABI on raw .q4img bytes
            with open(out_rfw, "rb") as f:
                hdr = pk.unpack_img_header(f.read(4096))
                descs = [pk.unpack_img_tensor_desc(f.read(128)) for _ in range(hdr["tensor_count"])]
            op_idx = by_rfw["layers.0.attention.to_out.0.weight"]["index"]
            op_d = descs[op_idx]
            self.assertEqual(op_d["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(op_d["layout_mode"], pk.Q4_LAYOUT_ROW_MAJOR)
            self.assertEqual(op_d["swizzle_id"], pk.Q4_SWZ_NONE)
            self.assertEqual(op_d["scale_exp_bias"], 0)
            self.assertEqual(op_d["plane_off"], (0, pk.align_up(h * h, 128), 0, 0))
            self.assertEqual(op_d["byte_size"], pk.align_up(h * h, 128) + h * 4)
            self.assertEqual(op_d["fwht_block_size"], 64)
            self.assertEqual(op_d["fwht_seed"], pk.Q4_FWHT_SEED_CANONICAL)
            self.assertTrue(bool(op_d["flags"] & pk.Q4_IMG_TFLAG_FWHT64))
            self.assertTrue(bool(op_d["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16))

            # Per-block AdaLN stays strictly BF16 (unrotated) under --fwht64
            ad = by_rfw["layers.0.adaLN_modulation.0.weight"]
            self.assertEqual(ad["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(ad["fwht_block_size"], 0)

            # FWHT-64 crushes 18x outliers on Q8_ROW -> huge SQNR gain over plain Q8_ROW!
            self.assertGreater(
                by_rfw["layers.0.attention.to_out.0.weight"]["sqnr_db"],
                by_row["layers.0.attention.to_out.0.weight"]["sqnr_db"] + 6.0,
            )
            self.assertGreaterEqual(by_rfw["layers.0.attention.to_out.0.weight"]["sqnr_db"], 42.0)
            v_rfw = pk.verify_q4img(out_rfw, ref_src_path=ming_src, verbose=False)
            self.assertEqual(v_rfw["status"], "PASS")
            self.assertGreaterEqual(v_rfw["ref_cos_min"], 0.9999)

            # 2. FLUX.2-klein-4B under q_max_w8_row + --fwht64
            f2_src = Path(td) / "flux2_w8row.safetensors"
            save_file(
                {
                    "x_embedder.weight": _seeded_bf16(rng, (512, 128)),
                    "context_embedder.weight": _seeded_bf16(rng, (512, 768)),
                    "double_stream_modulation_img.linear.weight": _seeded_bf16(rng, (3072, 512)),
                    "proj_out.weight": _seeded_bf16(rng, (128, 512)),
                    "transformer_blocks.0.attn.to_q.weight": _seeded_bf16(rng, (512, 512)),
                    "transformer_blocks.0.attn.to_k.weight": _seeded_bf16(rng, (512, 512)),
                    "transformer_blocks.0.attn.to_v.weight": _seeded_bf16(rng, (512, 512)),
                    "transformer_blocks.0.ff.linear_out.weight": _seeded_bf16(rng, (512, 1024)),
                    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight": _seeded_bf16(rng, (2560, 512)),
                    "single_transformer_blocks.0.attn.to_out.weight": _seeded_bf16(rng, (512, 1536)),
                },
                str(f2_src),
            )
            out_f2 = Path(td) / "flux2_w8row_fwht64.q4img"
            m_f2 = pk.pack_q4img(
                arch_name="flux2_klein_4b",
                profile_name="q_max_w8_row",
                src_path=f2_src,
                out_path=out_f2,
                fwht64=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_f2["counts_by_fmt"]["Q8_ROW_FWHT"], 4)
            self.assertEqual(m_f2["counts_by_fmt"]["BF16"], 4)
            v_f2 = pk.verify_q4img(out_f2, ref_src_path=f2_src, verbose=False)
            self.assertEqual(v_f2["status"], "PASS")
            self.assertGreaterEqual(v_f2["ref_cos_min"], 0.9999)

            # 3. Qwen3-4B TE under q_max_w8_row (+ --fwht64)
            te_src = Path(td) / "qwen3_te_w8row.safetensors"
            save_file(
                {
                    "model.embed_tokens.weight": _seeded_bf16(rng, (64, 512)),
                    "model.norm.weight": _seeded_bf16(rng, (512,), std=0.2),
                    "model.layers.0.self_attn.q_proj.weight": _seeded_bf16(rng, (512, 512)),
                    "model.layers.0.mlp.down_proj.weight": _seeded_bf16(rng, (512, 1024)),
                },
                str(te_src),
            )
            out_te = Path(td) / "qwen3_te_w8row.q4img"
            m_te = pk.pack_q4img(
                arch_name="qwen3_4b_te",
                profile_name="q_max_w8_row",
                src_path=te_src,
                out_path=out_te,
                tap_layers=(9, 18, 27, 0),
                fwht64=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_te["counts_by_fmt"]["Q8_ROW_FWHT"], 2)
            v_te = pk.verify_q4img(out_te, ref_src_path=te_src, verbose=False)
            self.assertEqual(v_te["status"], "PASS")
            self.assertGreaterEqual(v_te["ref_cos_min"], 0.9999)

            # 4. CUDA vs CPU parity for quantize_pack_q8_row (when CUDA available)
            if torch.cuda.is_available():
                wt = torch.from_numpy(w_out)
                p_c, po_c, c_c, s_c = pk.quantize_pack_q8_row(wt, use_fwht=True, device=torch.device("cpu"))
                p_g, po_g, c_g, s_g = pk.quantize_pack_q8_row(wt, use_fwht=True, device=torch.device("cuda"))
                self.assertEqual(po_c, po_g)
                self.assertEqual(len(p_c), len(p_g))
                self.assertAlmostEqual(c_c, c_g, places=5)
                self.assertLess(abs(s_c - s_g), 0.05)

    def _assert_container_alignment_and_zero_naive_w4(
        self,
        q4img_path: Path,
        manifest: Dict[str, object],
        *,
        forbid_naive_w4: bool = True,
    ) -> None:
        """Verify 128B/4096B alignment on every tensor & plane, and zero naive W4 without SVD-r32."""
        with open(q4img_path, "rb") as f:
            hdr = pk.unpack_img_header(f.read(4096))
            descs = [pk.unpack_img_tensor_desc(f.read(128)) for _ in range(hdr["tensor_count"])]
        for idx, d in enumerate(descs):
            self.assertEqual(d["file_offset"] % 4096, 0, f"tensor #{idx} not 4096B aligned")
            self.assertEqual(d["file_offset"] % 128, 0, f"tensor #{idx} not 128B aligned")
            if d["qtype"] == pk.Q4_IMG_QT_FP8_E4M3:
                self.assertEqual(d["plane_off"][1] % 128, 0, f"FP8 tensor #{idx} scales not 128B aligned")
            elif d["layout_mode"] == pk.Q4_LAYOUT_HVX_TILE32:
                self.assertEqual(d["plane_off"][1] % 128, 0, f"TILE32 tensor #{idx} plane1 not 128B aligned")
            if forbid_naive_w4 and d["qtype"] == pk.Q4_QT_HVX_W4_G64:
                self.assertTrue(
                    bool(d["flags"] & pk.Q4_IMG_TFLAG_HAS_SVD_LOWRANK),
                    f"Naive W4_G64 without SVD_LOWRANK forbidden on tensor #{idx}",
                )
                self.assertEqual(d["plane_off"][3], 32, f"Expected SVD rank 32 on tensor #{idx}")
        self.assertEqual(len(manifest["tensors"]), hdr["tensor_count"])

    def test_18_flux3_klein_5b_dual_schema_license_and_photo_profiles(self) -> None:
        """Verify FLUX 3 Image Klein 5.6B (arch_id=7): Diffusers+Comfy dual-schema, license guard, photo_* profiles."""
        self.assertEqual(pk.Q4_IMG_ARCH_FLUX3_KLEIN_5B, 7)
        rng = np.random.default_rng(14491)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            # 1. Diffusers Flux3Transformer2DModel schema (mode_blocks + txt_mode_blocks + single_transformer_blocks)
            diff_dir = Path(td) / "flux3_diffusers"
            diff_dir.mkdir(parents=True)
            sd_diff: Dict[str, torch.Tensor] = {
                "x_embedders.0.weight": _seeded_bf16(rng, (h, 128)),
                "context_embedder.weight": _seeded_bf16(rng, (h, 1024)),
                "timestep_embedder.linear_1.weight": _seeded_bf16(rng, (h, 256)),
                "timestep_embedder.linear_2.weight": _seeded_bf16(rng, (h, h)),
                "early_stream_modulations.0.linear.weight": _seeded_bf16(rng, (6 * h, h)),
                "early_stream_modulations.1.linear.weight": _seeded_bf16(rng, (6 * h, h)),
                "single_stream_modulations.linear.weight": _seeded_bf16(rng, (3 * h, h)),
                "norm_out.linear.weight": _seeded_bf16(rng, (2 * h, h)),
                "proj_out.weight": _seeded_bf16(rng, (128, h)),
            }
            # 4 double/mode blocks (0,1 = first-2 edge; 2,3 = middle)
            for b in range(4):
                mp = f"mode_blocks.{b}"
                sd_diff[f"{mp}.attn.to_q.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{mp}.attn.to_k.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{mp}.attn.to_v.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{mp}.attn.to_out.0.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{mp}.ff.linear_in.weight"] = _seeded_bf16(rng, (2 * mlp, h))
                sd_diff[f"{mp}.ff.linear_out.weight"] = _seeded_bf16(rng, (h, mlp))
                tp = f"txt_mode_blocks.{b}"
                sd_diff[f"{tp}.attn.to_q.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{tp}.attn.to_k.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{tp}.attn.to_v.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{tp}.attn.to_out.0.weight"] = _seeded_bf16(rng, (h, h))
                sd_diff[f"{tp}.ff.linear_in.weight"] = _seeded_bf16(rng, (2 * mlp, h))
                sd_diff[f"{tp}.ff.linear_out.weight"] = _seeded_bf16(rng, (h, mlp))
            # 6 single blocks (0..3 = middle; 4,5 = last-2 edge)
            for b in range(6):
                sp = f"single_transformer_blocks.{b}"
                sd_diff[f"{sp}.attn.to_qkv_mlp_proj.weight"] = _seeded_bf16(rng, (3 * h + 2 * mlp, h))
                sd_diff[f"{sp}.attn.to_out.weight"] = _seeded_bf16(rng, (h, h + mlp))
            save_file(sd_diff, str(diff_dir / "diffusion_pytorch_model.safetensors"))
            (diff_dir / "config.json").write_text(
                json.dumps({
                    "num_attention_heads": 24,
                    "attention_head_dim": 128,
                    "mlp_ratio": 3.0,
                    "in_channels": 128,
                    "joint_attention_dim": 20480,
                    "eps": 1e-6,
                }),
                encoding="utf-8",
            )

            # A. photo_fp8 (packs WITHOUT --allow-byom-noncommercial under FLUX-Kommunity-v1.0 (<5M ARR)!)
            out_fp8 = Path(td) / "flux3_photo_fp8.q4img"
            m_fp8 = pk.pack_q4img(
                arch_name="flux3_klein_5b",
                profile_name="photo_fp8",
                src_path=diff_dir,
                out_path=out_fp8,
                allow_byom_noncommercial=False,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_fp8["arch_id"], 7)
            self.assertEqual(m_fp8["license"], "FLUX-Kommunity-v1.0 (<5M ARR)")
            self.assertEqual(m_fp8["license_spdx"], "FLUX-Kommunity-v1.0 (<5M ARR)")
            self.assertEqual(m_fp8["commercial_tier"], "capped_5m_arr")
            self.assertFalse(m_fp8["commercial_ok"])
            self.assertEqual(m_fp8["flags"] & pk.Q4_IMG_FLAG_COMMERCIAL_OK, 0)
            self.assertEqual(m_fp8["fused_qkv_count"], 8)  # 4 blocks * (mode_blocks + txt_mode_blocks)
            self.assertEqual(m_fp8["n_double_layers"], 4)
            self.assertEqual(m_fp8["n_single_layers"], 6)
            self.assertEqual(m_fp8["preview_proj_bytes"], pk.PREVIEW_PROJ_BYTES)
            with open(out_fp8, "rb") as f:
                hdr_f3 = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr_f3["hidden_size"], 3072)
            self.assertEqual(hdr_f3["mlp_dim"], 9216)
            self.assertEqual(hdr_f3["txt_dim"], 20480)
            self.assertEqual(hdr_f3["in_channels"], 128)
            self.assertEqual(hdr_f3["rope_axes_dims"], (32, 32, 32, 32))
            by_fp8 = {t["name"]: t for t in m_fp8["tensors"]}
            # First-2 double attn & last-2 single blocks = BF16; first-2 double FFN = Q8_G64; mid = FP8_E4M3
            self.assertEqual(by_fp8["double_blocks.0.img_attn.qkv.weight"]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(by_fp8["double_blocks.1.txt_attn.qkv.weight"]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(by_fp8["mode_blocks.0.ff.linear_in.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(by_fp8["double_blocks.2.img_attn.qkv.weight"]["qtype"], pk.Q4_IMG_QT_FP8_E4M3)
            self.assertEqual(by_fp8["single_transformer_blocks.2.attn.to_qkv_mlp_proj.weight"]["qtype"], pk.Q4_IMG_QT_FP8_E4M3)
            self.assertEqual(by_fp8["single_transformer_blocks.4.attn.to_qkv_mlp_proj.weight"]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(by_fp8["single_transformer_blocks.5.attn.to_out.weight"]["qtype"], pk.Q4_QT_BF16)
            self._assert_container_alignment_and_zero_naive_w4(out_fp8, m_fp8)
            v_fp8 = pk.verify_q4img(out_fp8, ref_src_path=diff_dir, verbose=False)
            self.assertEqual(v_fp8["status"], "PASS")
            self.assertGreaterEqual(v_fp8["ref_cos_min"], 0.997)

            # License forgery rejection on FLUX-Kommunity-v1.0 (<5M ARR): cannot forge unlimited COMMERCIAL_OK=1!
            forged_f3 = Path(td) / "flux3_forged_comm.q4img"
            raw = bytearray(out_fp8.read_bytes())
            old_flags = struct.unpack_from("<I", raw, 20)[0]
            struct.pack_into("<I", raw, 20, old_flags | pk.Q4_IMG_FLAG_COMMERCIAL_OK)
            forged_f3.write_bytes(raw)
            with self.assertRaises(pk.VerifyError):
                pk.verify_q4img(forged_f3, verbose=False)

            # B. photo_w6
            out_w6 = Path(td) / "flux3_photo_w6.q4img"
            m_w6 = pk.pack_q4img(
                arch_name="flux3_klein_5b",
                profile_name="photo_w6",
                src_path=diff_dir,
                out_path=out_w6,
                device_str="cpu",
                verbose=False,
            )
            by_w6 = {t["name"]: t for t in m_w6["tensors"]}
            self.assertEqual(by_w6["mode_blocks.2.ff.linear_out.weight"]["qtype"], pk.Q4_QT_HVX_W6_G64)
            self.assertEqual(by_w6["double_blocks.2.img_attn.qkv.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(by_w6["single_transformer_blocks.4.attn.to_out.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
            self._assert_container_alignment_and_zero_naive_w4(out_w6, m_w6)
            v_w6 = pk.verify_q4img(out_w6, ref_src_path=diff_dir, verbose=False)
            self.assertEqual(v_w6["status"], "PASS")
            self.assertGreaterEqual(v_w6["ref_cos_min"], 0.997)

            # C. photo_mixed_svd + determinism check across 2 runs
            out_svd1 = Path(td) / "flux3_photo_svd_1.q4img"
            out_svd2 = Path(td) / "flux3_photo_svd_2.q4img"
            m_svd1 = pk.pack_q4img(
                arch_name="flux3_klein_5b",
                profile_name="photo_mixed_svd",
                src_path=diff_dir,
                out_path=out_svd1,
                device_str="cpu",
                verbose=False,
            )
            m_svd2 = pk.pack_q4img(
                arch_name="flux3_klein_5b",
                profile_name="photo_mixed_svd",
                src_path=diff_dir,
                out_path=out_svd2,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_svd1["payload_sha256"], m_svd2["payload_sha256"])
            self.assertEqual(m_svd1["file_sha256"], m_svd2["file_sha256"])
            self.assertGreater(m_svd1["svd_tensor_count"], 0)
            self.assertIn("W4_SVD_R32", m_svd1["counts_by_fmt"])
            self.assertNotIn("W4_G64", m_svd1["counts_by_fmt"])
            self._assert_container_alignment_and_zero_naive_w4(out_svd1, m_svd1, forbid_naive_w4=True)
            self.assertEqual(pk.verify_q4img(out_svd1, ref_src_path=diff_dir, verbose=False)["status"], "PASS")

            # 2. Raw BFL / ComfyUI single-file schema (`double_blocks.*` + `single_blocks.*` + `img_in`/`txt_in`)
            comfy_src = Path(td) / "flux3_comfy.safetensors"
            sd_comfy: Dict[str, torch.Tensor] = {
                "img_in.weight": _seeded_bf16(rng, (h, 128)),
                "txt_in.weight": _seeded_bf16(rng, (h, 1024)),
                "time_in.in_layer.weight": _seeded_bf16(rng, (h, 256)),
                "time_in.out_layer.weight": _seeded_bf16(rng, (h, h)),
                "final_layer.adaLN_modulation.1.weight": _seeded_bf16(rng, (2 * h, h)),
                "final_layer.linear.weight": _seeded_bf16(rng, (128, h)),
            }
            for b in range(3):
                sd_comfy[f"double_blocks.{b}.img_attn.qkv.weight"] = _seeded_bf16(rng, (3 * h, h))
                sd_comfy[f"double_blocks.{b}.img_attn.proj.weight"] = _seeded_bf16(rng, (h, h))
                sd_comfy[f"double_blocks.{b}.img_mlp.0.weight"] = _seeded_bf16(rng, (2 * mlp, h))
                sd_comfy[f"double_blocks.{b}.img_mlp.2.weight"] = _seeded_bf16(rng, (h, mlp))
            for b in range(4):
                sd_comfy[f"single_blocks.{b}.linear1.weight"] = _seeded_bf16(rng, (3 * h + 2 * mlp, h))
                sd_comfy[f"single_blocks.{b}.linear2.weight"] = _seeded_bf16(rng, (h, h + mlp))
            save_file(sd_comfy, str(comfy_src))
            out_comfy = Path(td) / "flux3_comfy_svd.q4img"
            m_comfy = pk.pack_q4img(
                arch_name="flux3_klein_5b",
                profile_name="photo_mixed_svd",
                src_path=comfy_src,
                out_path=out_comfy,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(m_comfy["n_double_layers"], 3)
            self.assertEqual(m_comfy["n_single_layers"], 4)
            self.assertTrue(all(t["role_id"] != pk.Q4_IMG_ROLE_UNKNOWN for t in m_comfy["tensors"]))
            self._assert_container_alignment_and_zero_naive_w4(out_comfy, m_comfy, forbid_naive_w4=True)
            self.assertEqual(pk.verify_q4img(out_comfy, ref_src_path=comfy_src, verbose=False)["status"], "PASS")

    def test_19_qwen3_vl_4b_te_dual_schema_vision_strip_and_photo_profiles(self) -> None:
        """Verify Qwen3-VL-4B TE (arch_id=13): HF language_model.* & ComfyUI model.layers.*, vision strip, photo_*."""
        self.assertEqual(pk.Q4_IMG_ARCH_QWEN3_VL_4B_TE, 13)
        rng = np.random.default_rng(14492)
        h, mlp = 512, 1024
        with tempfile.TemporaryDirectory() as td:
            # 1. Official HF Qwen/Qwen3-VL-4B-Instruct schema with nested text_config + model.visual.*
            hf_dir = Path(td) / "qwen3_vl_4b_hf"
            hf_dir.mkdir(parents=True)
            sd_hf: Dict[str, torch.Tensor] = {
                "model.language_model.embed_tokens.weight": _seeded_bf16(rng, (64, h)),
                "model.language_model.norm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "lm_head.weight": _seeded_bf16(rng, (64, h)),
                "model.visual.blocks.0.attn.qkv.weight": _seeded_bf16(rng, (3 * 256, 256)),
                "model.visual.patch_embed.proj.weight": _seeded_bf16(rng, (256, 3, 2, 16, 16)),
            }
            for i in range(6):
                p = f"model.language_model.layers.{i}"
                sd_hf[f"{p}.input_layernorm.weight"] = _seeded_bf16(rng, (h,), std=0.2)
                sd_hf[f"{p}.post_attention_layernorm.weight"] = _seeded_bf16(rng, (h,), std=0.2)
                sd_hf[f"{p}.self_attn.q_proj.weight"] = _seeded_bf16(rng, (h, h))
                sd_hf[f"{p}.self_attn.k_proj.weight"] = _seeded_bf16(rng, (256, h))
                sd_hf[f"{p}.self_attn.v_proj.weight"] = _seeded_bf16(rng, (256, h))
                sd_hf[f"{p}.self_attn.o_proj.weight"] = _seeded_bf16(rng, (h, h))
                sd_hf[f"{p}.mlp.gate_proj.weight"] = _seeded_bf16(rng, (mlp, h))
                sd_hf[f"{p}.mlp.up_proj.weight"] = _seeded_bf16(rng, (mlp, h))
                sd_hf[f"{p}.mlp.down_proj.weight"] = _seeded_bf16(rng, (h, mlp))
            save_file(sd_hf, str(hf_dir / "model.safetensors"))
            (hf_dir / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen3_vl",
                    "text_config": {
                        "hidden_size": 2560,
                        "intermediate_size": 9728,
                        "num_hidden_layers": 36,
                        "num_attention_heads": 32,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "rope_theta": 5000000,
                        "rms_norm_eps": 1e-6,
                    },
                }),
                encoding="utf-8",
            )

            for prof in ("photo_fp8", "photo_w6", "photo_mixed_svd"):
                out_p = Path(td) / f"qwen3_vl_4b_{prof}.q4img"
                man = pk.pack_q4img(
                    arch_name="qwen3_vl_4b_te",
                    profile_name=prof,
                    src_path=hf_dir,
                    out_path=out_p,
                    device_str="cpu",
                    verbose=False,
                )
                self.assertEqual(man["arch_id"], 13)
                self.assertEqual(man["license"], "Apache-2.0")
                self.assertTrue(man["commercial_ok"])
                self.assertEqual(man["commercial_tier"], "unlimited")
                self.assertEqual(man["dropped_count"], 3)  # lm_head + 2 visual.* keys stripped
                self.assertEqual(man["n_single_layers"], 6)
                self._assert_container_alignment_and_zero_naive_w4(out_p, man, forbid_naive_w4=True)
                vres = pk.verify_q4img(out_p, ref_src_path=hf_dir, verbose=False)
                self.assertEqual(vres["status"], "PASS")
                if prof in ("photo_fp8", "photo_w6"):
                    self.assertGreaterEqual(vres["ref_cos_min"], 0.997)
                else:
                    self.assertIn("W4_SVD_R32", man["counts_by_fmt"])
                    self.assertEqual(man["svd_tensor_count"], 6)  # middle layers 2,3 * (gate, up, down)

            # Check header metadata + O_DIRECT embed_tokens
            with open(Path(td) / "qwen3_vl_4b_photo_fp8.q4img", "rb") as f:
                hdr = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr["hidden_size"], 2560)
            self.assertEqual(hdr["mlp_dim"], 9728)
            self.assertEqual(hdr["n_heads"], 32)
            self.assertEqual(hdr["n_kv_heads"], 8)
            self.assertAlmostEqual(hdr["rope_theta"], 5000000.0, places=1)

            # 2. ComfyUI standalone schema (`model.layers.*`) + deterministic SHA-256
            comfy_te = Path(td) / "qwen3vl_4b_comfy.safetensors"
            sd_c = {
                "model.embed_tokens.weight": _seeded_bf16(rng, (64, h)),
                "model.norm.weight": _seeded_bf16(rng, (h,), std=0.2),
                "model.layers.0.self_attn.q_proj.weight": _seeded_bf16(rng, (h, h)),
                "model.layers.0.mlp.down_proj.weight": _seeded_bf16(rng, (h, mlp)),
            }
            save_file(sd_c, str(comfy_te))
            o1 = Path(td) / "qwen3vl_comfy_1.q4img"
            o2 = Path(td) / "qwen3vl_comfy_2.q4img"
            mc1 = pk.pack_q4img(arch_name="qwen3_vl_4b_te", profile_name="photo_w6", src_path=comfy_te, out_path=o1, device_str="cpu", verbose=False)
            mc2 = pk.pack_q4img(arch_name="qwen3_vl_4b_te", profile_name="photo_w6", src_path=comfy_te, out_path=o2, device_str="cpu", verbose=False)
            self.assertEqual(mc1["payload_sha256"], mc2["payload_sha256"])
            self.assertTrue(all(t["role_id"] != pk.Q4_IMG_ROLE_UNKNOWN for t in mc1["tensors"]))
            self.assertEqual(pk.verify_q4img(o1, ref_src_path=comfy_te, verbose=False)["status"], "PASS")

    def test_20_qwen_image_21_7b_and_z_image_6b_photo_profiles_and_license_policy(self) -> None:
        """Verify Qwen-Image-2.1 (7B BYOM-NC) & Z-Image (6B Apache-2.0) real HF schemas across photo_* profiles."""
        rng = np.random.default_rng(14493)
        with tempfile.TemporaryDirectory() as td:
            # --- Part A: Qwen-Image-2.1 (7B real HF schema: img_mlp.{gate_layer,proj,out}, modulation.1, split QKV) ---
            h_q, mlp_q = 512, 1024
            q21_dir = Path(td) / "qwen_image_21_hf"
            q21_dir.mkdir(parents=True)
            sd_q21: Dict[str, torch.Tensor] = {
                "img_in.weight": _seeded_bf16(rng, (h_q, 64)),
                "txt_in.in_layer.weight": _seeded_bf16(rng, (h_q, h_q)),
                "txt_in.out_layer.weight": _seeded_bf16(rng, (h_q, h_q)),
                "txt_in.text_norm.weight": _seeded_bf16(rng, (h_q,), std=0.2),
                "modulation.1.weight": _seeded_bf16(rng, (4 * h_q, h_q)),
                "time_text_embed.timestep_embedder.linear_1.weight": _seeded_bf16(rng, (h_q, 256)),
                "time_text_embed.timestep_embedder.linear_2.weight": _seeded_bf16(rng, (h_q, h_q)),
                "norm_out.linear.weight": _seeded_bf16(rng, (2 * h_q, h_q)),
                "proj_out.weight": _seeded_bf16(rng, (64, h_q)),
            }
            for b in range(6):  # blocks 0,1 = first-2; 2,3 = middle; 4,5 = last-2
                bp = f"transformer_blocks.{b}"
                sd_q21[f"{bp}.attn.to_q.weight"] = _seeded_bf16(rng, (h_q, h_q))
                sd_q21[f"{bp}.attn.to_k.weight"] = _seeded_bf16(rng, (h_q, h_q))
                sd_q21[f"{bp}.attn.to_v.weight"] = _seeded_bf16(rng, (h_q, h_q))
                sd_q21[f"{bp}.attn.to_out.0.weight"] = _seeded_bf16(rng, (h_q, h_q))
                sd_q21[f"{bp}.attn.norm_q.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                sd_q21[f"{bp}.attn.norm_k.weight"] = _seeded_bf16(rng, (128,), std=0.2)
                sd_q21[f"{bp}.img_mlp.gate_layer.weight"] = _seeded_bf16(rng, (mlp_q, h_q))
                sd_q21[f"{bp}.img_mlp.proj.weight"] = _seeded_bf16(rng, (mlp_q, h_q))
                sd_q21[f"{bp}.img_mlp.out.weight"] = _seeded_bf16(rng, (h_q, mlp_q))
            save_file(sd_q21, str(q21_dir / "diffusion_pytorch_model.safetensors"))
            (q21_dir / "config.json").write_text(
                json.dumps({
                    "attention_head_dim": 128,
                    "num_attention_heads": 32,
                    "num_layers": 32,
                    "mlp_ratio": 3,
                    "in_channels": 64,
                    "context_in_dim": 4096,
                    "eps": 1e-6,
                }),
                encoding="utf-8",
            )

            # Must REFUSE qwen_image_21 without --allow-byom-noncommercial (#1450)
            with self.assertRaises(pk.LicenseGuardError):
                pk.pack_q4img(
                    arch_name="qwen_image_21",
                    profile_name="photo_fp8",
                    src_path=q21_dir,
                    out_path=Path(td) / "q21_blocked.q4img",
                    allow_byom_noncommercial=False,
                    device_str="cpu",
                    verbose=False,
                )

            for prof in ("photo_fp8", "photo_w6", "photo_mixed_svd"):
                out_q = Path(td) / f"q21_{prof}.q4img"
                mq = pk.pack_q4img(
                    arch_name="qwen_image_21",
                    profile_name=prof,
                    src_path=q21_dir,
                    out_path=out_q,
                    allow_byom_noncommercial=True,
                    device_str="cpu",
                    verbose=False,
                )
                self.assertEqual(mq["license"], "BYOM-RESEARCH-NC")
                self.assertEqual(mq["commercial_tier"], "byom_noncommercial")
                self.assertFalse(mq["commercial_ok"])
                self.assertEqual(mq["flags"] & pk.Q4_IMG_FLAG_COMMERCIAL_OK, 0)
                self.assertEqual(mq["fused_qkv_count"], 6)
                self.assertTrue(all(t["role_id"] != pk.Q4_IMG_ROLE_UNKNOWN for t in mq["tensors"]))
                self._assert_container_alignment_and_zero_naive_w4(out_q, mq, forbid_naive_w4=True)
                vq = pk.verify_q4img(out_q, ref_src_path=q21_dir, verbose=False)
                self.assertEqual(vq["status"], "PASS")
                by_q = {t["name"]: t for t in mq["tensors"]}
                if prof == "photo_fp8":
                    self.assertGreaterEqual(vq["ref_cos_min"], 0.997)
                    self.assertEqual(by_q["transformer_blocks.0.attn.qkv.weight"]["qtype"], pk.Q4_QT_BF16)
                    self.assertEqual(by_q["transformer_blocks.5.attn.to_out.0.weight"]["qtype"], pk.Q4_QT_BF16)
                    self.assertEqual(by_q["transformer_blocks.0.img_mlp.gate_layer.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
                    self.assertEqual(by_q["transformer_blocks.2.img_mlp.proj.weight"]["qtype"], pk.Q4_IMG_QT_FP8_E4M3)
                elif prof == "photo_w6":
                    self.assertGreaterEqual(vq["ref_cos_min"], 0.997)
                    self.assertEqual(by_q["transformer_blocks.2.img_mlp.gate_layer.weight"]["qtype"], pk.Q4_QT_HVX_W6_G64)
                    self.assertEqual(by_q["transformer_blocks.2.attn.qkv.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
                    self.assertEqual(by_q["transformer_blocks.4.img_mlp.out.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
                else:
                    self.assertEqual(mq["svd_tensor_count"], 6)  # blocks 2,3 * (gate_layer, proj, out)
                    self.assertEqual(by_q["transformer_blocks.2.img_mlp.gate_layer.weight"]["format"], "W4_SVD_R32")
                    self.assertEqual(by_q["transformer_blocks.2.attn.qkv.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)
                    self.assertEqual(by_q["transformer_blocks.5.img_mlp.out.weight"]["qtype"], pk.Q4_QT_HVX_Q8_G64)

            with open(Path(td) / "q21_photo_fp8.q4img", "rb") as f:
                hdr_q = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr_q["hidden_size"], 4096)
            self.assertEqual(hdr_q["mlp_dim"], 12288)
            self.assertEqual(hdr_q["txt_dim"], 4096)

            # --- Part B: Z-Image (6B Base + Turbo, Apache-2.0 COMMERCIAL_OK=1, sd.cpp#2074 o_proj prescale!) ---
            h_z, mlp_z = 768, 1024  # 768 % 256 == 0, 768 % 512 != 0 (mirrors real h=3840!)
            zi_dir = Path(td) / "z_image_hf"
            zi_dir.mkdir(parents=True)
            sd_zi: Dict[str, torch.Tensor] = {
                "all_x_embedder.2-1.weight": _seeded_bf16(rng, (h_z, 64)),
                "cap_embedder.1.weight": _seeded_bf16(rng, (h_z, 512)),
                "t_embedder.mlp.0.weight": _seeded_bf16(rng, (h_z, 256)),
                "t_embedder.mlp.2.weight": _seeded_bf16(rng, (h_z, h_z)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _seeded_bf16(rng, (2 * h_z, h_z)),
                "all_final_layer.2-1.linear.weight": _seeded_bf16(rng, (64, h_z)),
                "context_refiner.0.attention.qkv.weight": _seeded_bf16(rng, (3 * h_z, h_z)),
                "context_refiner.0.attention.to_out.0.weight": _seeded_bf16(rng, (h_z, h_z)),
                "context_refiner.0.feed_forward.w2.weight": _seeded_bf16(rng, (h_z, mlp_z)),
                "noise_refiner.0.feed_forward.w2.weight": _seeded_bf16(rng, (h_z, mlp_z)),
            }
            for b in range(6):
                sd_zi[f"layers.{b}.adaLN_modulation.0.weight"] = _seeded_bf16(rng, (4 * h_z, 256))
                sd_zi[f"layers.{b}.attention.to_q.weight"] = _seeded_bf16(rng, (h_z, h_z))
                sd_zi[f"layers.{b}.attention.to_k.weight"] = _seeded_bf16(rng, (h_z, h_z))
                sd_zi[f"layers.{b}.attention.to_v.weight"] = _seeded_bf16(rng, (h_z, h_z))
                sd_zi[f"layers.{b}.attention.to_out.0.weight"] = _seeded_bf16(rng, (h_z, h_z))
                sd_zi[f"layers.{b}.feed_forward.w1.weight"] = _seeded_bf16(rng, (mlp_z, h_z))
                sd_zi[f"layers.{b}.feed_forward.w3.weight"] = _seeded_bf16(rng, (mlp_z, h_z))
                sd_zi[f"layers.{b}.feed_forward.w2.weight"] = _seeded_bf16(rng, (h_z, mlp_z))
            save_file(sd_zi, str(zi_dir / "diffusion_pytorch_model.safetensors"))
            (zi_dir / "config.json").write_text(
                json.dumps({
                    "dim": 3840,
                    "n_heads": 30,
                    "n_kv_heads": 30,
                    "in_channels": 16,
                    "all_patch_size": [2],
                    "cap_feat_dim": 2560,
                    "norm_eps": 1e-5,
                    "rope_theta": 256.0,
                }),
                encoding="utf-8",
            )

            for prof in ("photo_fp8", "photo_w6", "photo_mixed_svd"):
                out_z = Path(td) / f"zimage_{prof}.q4img"
                mz = pk.pack_q4img(
                    arch_name="z_image",
                    profile_name=prof,
                    src_path=zi_dir,
                    out_path=out_z,
                    allow_byom_noncommercial=False,
                    device_str="cpu",
                    verbose=False,
                )
                self.assertEqual(mz["license"], "Apache-2.0")
                self.assertTrue(mz["commercial_ok"])
                self.assertEqual(mz["commercial_tier"], "unlimited")
                self.assertTrue(bool(mz["flags"] & pk.Q4_IMG_FLAG_COMMERCIAL_OK))
                self.assertTrue(bool(mz["flags"] & pk.Q4_IMG_FLAG_FP32_ADALN))
                self._assert_container_alignment_and_zero_naive_w4(out_z, mz, forbid_naive_w4=True)
                vz = pk.verify_q4img(out_z, ref_src_path=zi_dir, verbose=False)
                self.assertEqual(vz["status"], "PASS")
                # Check sd.cpp#2074 o_proj 1/16 prescale AND strict BF16+FP32_ACCUM AdaLN on EVERY block!
                for t in mz["tensors"]:
                    if t["role_id"] == pk.Q4_IMG_ROLE_SGL_ATTN_OUT:
                        self.assertTrue(
                            bool(t["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16),
                            f"Missing sd.cpp#2074 prescale on {t['name']} ({prof})",
                        )
                    if t["role_id"] == pk.Q4_IMG_ROLE_SGL_ADALN:
                        self.assertEqual(t["qtype"], pk.Q4_QT_BF16)
                        self.assertTrue(bool(t["flags"] & pk.Q4_IMG_TFLAG_FP32_ACCUM_REQ))
                if prof in ("photo_fp8", "photo_w6"):
                    self.assertGreaterEqual(vz["ref_cos_min"], 0.997)
                else:
                    self.assertEqual(mz["svd_tensor_count"], 6)  # blocks 2,3 * (w1, w3, w2)

            with open(Path(td) / "zimage_photo_fp8.q4img", "rb") as f:
                hdr_z = pk.unpack_img_header(f.read(4096))
            self.assertEqual(hdr_z["hidden_size"], 3840)
            self.assertEqual(hdr_z["in_channels"], 64)  # 16 * 2 * 2 patchified!
            self.assertEqual(hdr_z["txt_dim"], 2560)
            self.assertAlmostEqual(hdr_z["norm_eps"], 1e-5, places=8)

            # Determinism check on z_image photo_mixed_svd
            out_zd = Path(td) / "zimage_svd_det.q4img"
            mzd = pk.pack_q4img(arch_name="z_image", profile_name="photo_mixed_svd", src_path=zi_dir, out_path=out_zd, device_str="cpu", verbose=False)
            mz1 = json.loads((Path(td) / "zimage_photo_mixed_svd.q4img.json").read_text(encoding="utf-8"))
            self.assertEqual(mzd["payload_sha256"], mz1["payload_sha256"])
            self.assertEqual(mzd["file_sha256"], mz1["file_sha256"])

    def test_21_full_scale_staged_ram_byte_budgets_and_cli_estimate(self) -> None:
        """Verify full-scale staged RAM byte budgets (<=7.6 GiB), 0 naive W4, licenses, and --estimate-bytes CLI."""
        expected_licenses = {
            "qwen_image_21": ("BYOM-RESEARCH-NC", False),
            "flux3_klein_5b": ("FLUX-Kommunity-v1.0 (<5M ARR)", False),
            "z_image": ("Apache-2.0", True),
            "qwen3_vl_4b_te": ("Apache-2.0", True),
        }
        for arch_name, (exp_lic, exp_comm) in expected_licenses.items():
            prev_bytes = None
            for prof in ("photo_fp8", "photo_w6", "photo_mixed_svd"):
                est = pk.estimate_q4img_profile_bytes(arch_name, prof)
                self.assertEqual(est["license"], exp_lic)
                self.assertEqual(est["commercial_ok"], exp_comm)
                self.assertEqual(est["naive_w4_count"], 0, f"{arch_name}/{prof} emitted naive W4!")
                self.assertLessEqual(est["staged_ram_gib"], 7.6, f"{arch_name}/{prof} exceeded 7.6 GiB staged RAM!")
                if prof == "photo_mixed_svd":
                    self.assertGreater(est["svd_w4_count"], 0)
                if prev_bytes is not None:
                    self.assertLess(est["resident_ram_bytes"], prev_bytes, f"{arch_name}: expected monotonic size shrink")
                prev_bytes = est["resident_ram_bytes"]
                if arch_name in ("qwen_image_21", "z_image") or (arch_name == "flux3_klein_5b" and prof == "photo_fp8"):
                    self.assertGreaterEqual(est["staged_ram_gib"], 5.0)
                    self.assertLessEqual(est["staged_ram_gib"], 7.6)

        # CLI --estimate-bytes round-trip check
        rc = pk.main(["--arch", "flux3_klein_5b", "--profile", "photo_mixed_svd", "--estimate-bytes"])
        self.assertEqual(rc, 0)

    def test_22_ming_image_02_design_layer_pad_tokens_and_in_channels(self) -> None:
        """Verify Ming-Image-0.2-Design-Layer FP32->FP8 packing: hdr.in_channels==16, cap_pad_token & x_pad_token slots."""
        rng = np.random.default_rng(17221)
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "ming_layer_src"
            src_dir.mkdir(parents=True, exist_ok=True)
            h, mlp, cd, td_dim, th_dim, pd = 256, 512, 256, 256, 256, 64
            # Use FP32 source tensors matching live HF Ming-Image-0.2-Design-Layer transformer shards
            def _f32(shape):
                return torch.from_numpy((rng.standard_normal(shape) * 0.04).astype(np.float32))

            sd = {
                "all_final_layer.2-1.adaLN_modulation.1.bias": _f32((h,)),
                "all_final_layer.2-1.adaLN_modulation.1.weight": _f32((h, td_dim)),
                "all_final_layer.2-1.linear.bias": _f32((pd,)),
                "all_final_layer.2-1.linear.weight": _f32((pd, h)),
                "all_x_embedder.2-1.bias": _f32((h,)),
                "all_x_embedder.2-1.weight": _f32((h, pd)),
                "cap_embedder.0.weight": _f32((cd,)),
                "cap_embedder.1.bias": _f32((h,)),
                "cap_embedder.1.weight": _f32((h, cd)),
                "cap_pad_token": _f32((1, h)),
                "t_embedder.mlp.0.bias": _f32((th_dim,)),
                "t_embedder.mlp.0.weight": _f32((th_dim, td_dim)),
                "t_embedder.mlp.2.bias": _f32((td_dim,)),
                "t_embedder.mlp.2.weight": _f32((td_dim, th_dim)),
                "x_pad_token": _f32((1, h)),
                "layers.0.attention_norm1.weight": _f32((h,)),
                "layers.0.attention_norm2.weight": _f32((h,)),
                "layers.0.ffn_norm1.weight": _f32((h,)),
                "layers.0.ffn_norm2.weight": _f32((h,)),
                "layers.0.attention.norm_q.weight": _f32((128,)),
                "layers.0.attention.norm_k.weight": _f32((128,)),
                "layers.0.adaLN_modulation.0.bias": _f32((4 * h,)),
                "layers.0.adaLN_modulation.0.weight": _f32((4 * h, td_dim)),
                "layers.0.attention.qkv.weight": _f32((3 * h, h)),
                "layers.0.attention.to_out.0.weight": _f32((h, h)),
                "layers.0.feed_forward.w1.weight": _f32((mlp, h)),
                "layers.0.feed_forward.w3.weight": _f32((mlp, h)),
                "layers.0.feed_forward.w2.weight": _f32((h, mlp)),
            }
            save_file(sd, str(src_dir / "diffusion_pytorch_model.safetensors"))
            (src_dir / "config.json").write_text(
                json.dumps({
                    "dim": h,
                    "n_heads": 2,
                    "n_kv_heads": 2,
                    "n_layers": 1,
                    "n_refiner_layers": 0,
                    "in_channels": 16,
                    "all_patch_size": [2],
                    "cap_feat_dim": cd,
                    "norm_eps": 1e-5,
                    "rope_theta": 256.0,
                    "alignment_padding_mode": "learned",
                    "multi_frame_output": True,
                }),
                encoding="utf-8",
            )
            out_p = Path(td) / "ming_image_02_layer_dit_fp8.q4img"
            man = pk.pack_q4img(
                arch_name="ming_image_02",
                profile_name="fp8_e4m3",
                src_path=src_dir,
                out_path=out_p,
                device_str="cpu",
                verbose=False,
            )
            self.assertTrue(man["has_cap_pad_token"])
            self.assertTrue(man["has_x_pad_token"])
            self.assertEqual(man["license"], "MIT")
            self.assertTrue(man["commercial_ok"])

            with open(out_p, "rb") as f:
                hdr = pk.unpack_img_header(f.read(pk.Q4_IMG_HEADER_BYTES))
                f.seek(hdr["tensor_table_off"])
                descs = [pk.unpack_img_tensor_desc(f.read(pk.Q4_IMG_DESC_BYTES)) for _ in range(hdr["tensor_count"])]
            # Must stay raw latent 16 (matching src_img/q4_img_dit_ming.c::q4_img_ming_dit_file_valid!)
            self.assertEqual(hdr["in_channels"], 16)
            # Exact canonical role=0 global ordering: [4]=cap_pad_token [1,h], [7]=x_pad_token [1,h]
            r0_globals = [d for d in descs if d["block_id"] == -1 and d["role_id"] == pk.Q4_IMG_ROLE_UNKNOWN]
            self.assertEqual(len(r0_globals), 8)
            self.assertEqual(r0_globals[4]["dims"][:2], (1, h))
            self.assertEqual(r0_globals[4]["qtype"], pk.Q4_QT_BF16)
            self.assertEqual(r0_globals[7]["dims"][:2], (1, h))
            self.assertEqual(r0_globals[7]["qtype"], pk.Q4_QT_BF16)
            # o_proj 1/16 prescale flag preserved
            oproj = [t for t in man["tensors"] if t["role_id"] == pk.Q4_IMG_ROLE_SGL_ATTN_OUT]
            self.assertEqual(len(oproj), 1)
            self.assertTrue(bool(oproj[0]["flags"] & pk.Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16))

            ver = pk.verify_q4img(out_p, ref_src_path=src_dir, check_dequant=True, verbose=False)
            self.assertEqual(ver["status"], "PASS")
            self.assertGreaterEqual(ver["ref_cos_min"], 0.997)

    def test_23_ming_stage1_vit_vision_only_partial_shards_and_merge(self) -> None:
        """Verify --vision-only partial-shard packing (5D->4D patch_embed) & merge_vision_into_te_q4img."""
        rng = np.random.default_rng(17222)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ming_partial_root"
            mllm = root / "mllm"
            mllm.mkdir(parents=True, exist_ok=True)
            dv, dmlp, dout, dllm, patch_sz = 256, 384, 512, 256, 14

            def _bf16(shape):
                return _seeded_bf16(rng, shape)

            # Shard 1: vision.* (incl. 5D Conv3D patch_embed [dv, 3, 2, 14, 14] + 2 blocks)
            s1 = {
                "vision.patch_embed.proj.weight": _bf16((dv, 3, 2, patch_sz, patch_sz)),
                "vision.merger.ln_q.weight": _bf16((dv,)),
                "vision.merger.mlp.0.bias": _bf16((4 * dv,)),
                "vision.merger.mlp.0.weight": _bf16((4 * dv, 4 * dv)),
                "vision.merger.mlp.2.bias": _bf16((dout,)),
                "vision.merger.mlp.2.weight": _bf16((dout, 4 * dv)),
            }
            for b in range(2):
                p = f"vision.blocks.{b}"
                s1.update({
                    f"{p}.attn.proj.bias": _bf16((dv,)),
                    f"{p}.attn.proj.weight": _bf16((dv, dv)),
                    f"{p}.attn.qkv.bias": _bf16((3 * dv,)),
                    f"{p}.attn.qkv.weight": _bf16((3 * dv, dv)),
                    f"{p}.mlp.down_proj.bias": _bf16((dv,)),
                    f"{p}.mlp.down_proj.weight": _bf16((dv, dmlp)),
                    f"{p}.mlp.gate_proj.bias": _bf16((dmlp,)),
                    f"{p}.mlp.gate_proj.weight": _bf16((dmlp, dv)),
                    f"{p}.mlp.up_proj.bias": _bf16((dmlp,)),
                    f"{p}.mlp.up_proj.weight": _bf16((dmlp, dv)),
                    f"{p}.norm1.weight": _bf16((dv,)),
                    f"{p}.norm2.weight": _bf16((dv,)),
                })
            # Shard 3: linear_proj.* (Shard 2 intentionally ABSENT to verify selective shard loading!)
            s3 = {
                "linear_proj.0.bias": _bf16((dllm,)),
                "linear_proj.0.weight": _bf16((dllm, dout)),
                "linear_proj.2.bias": _bf16((dllm,)),
                "linear_proj.2.weight": _bf16((dllm, dllm)),
            }
            save_file(s1, str(mllm / "model-00001-of-00003.safetensors"))
            save_file(s3, str(mllm / "model-00003-of-00003.safetensors"))
            wmap = {k: "model-00001-of-00003.safetensors" for k in s1}
            wmap.update({k: "model-00003-of-00003.safetensors" for k in s3})
            wmap["model.layers.0.mlp.gate_proj.weight"] = "model-00002-of-00003.safetensors"
            (mllm / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")
            (mllm / "config.json").write_text(json.dumps({"hidden_size": dllm}), encoding="utf-8")

            vit_out = Path(td) / "ming_bailing_vit_q8g64.q4img"
            man_v = pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=root,
                out_path=vit_out,
                vision_only=True,
                device_str="cpu",
                verbose=False,
            )
            self.assertEqual(man_v["vision_tensor_count"], 6 + 2 * 12)
            self.assertEqual(man_v["tensor_count"], 4 + 6 + 2 * 12)
            ver_v = pk.verify_q4img(vit_out, ref_src_path=root, check_dequant=True, verbose=False)
            self.assertEqual(ver_v["status"], "PASS")
            self.assertGreaterEqual(ver_v["ref_cos_min"], 0.999)

            with open(vit_out, "rb") as f:
                hdr_v = pk.unpack_img_header(f.read(pk.Q4_IMG_HEADER_BYTES))
                f.seek(hdr_v["tensor_table_off"])
                descs_v = [pk.unpack_img_tensor_desc(f.read(pk.Q4_IMG_DESC_BYTES)) for _ in range(hdr_v["tensor_count"])]
            # Indices 0..3: linear_proj (role=76); 4..9: vision globals (role=77), [9]=patch_embed [dv,6,14,14]
            self.assertTrue(all(d["role_id"] == pk.Q4_IMG_ROLE_TE_CONNECTOR and d["block_id"] == -1 for d in descs_v[:4]))
            self.assertTrue(all(d["role_id"] == pk.Q4_IMG_ROLE_TE_VISION and d["block_id"] == -1 for d in descs_v[4:10]))
            self.assertEqual(descs_v[9]["dims"], (dv, 6, patch_sz, patch_sz))
            self.assertEqual(descs_v[9]["qtype"], pk.Q4_QT_BF16)

            # Build a compact base TE (without vision) and verify merge_vision_into_te_q4img
            base_dir = Path(td) / "base_te_src"
            base_dir.mkdir(parents=True, exist_ok=True)
            s_base = {
                "model.word_embeddings.weight": _bf16((64, dllm)),
                "model.norm.weight": _bf16((dllm,)),
                "linear_proj.0.bias": s3["linear_proj.0.bias"],
                "linear_proj.0.weight": s3["linear_proj.0.weight"],
                "linear_proj.2.bias": s3["linear_proj.2.bias"],
                "linear_proj.2.weight": s3["linear_proj.2.weight"],
                "model.layers.0.input_layernorm.weight": _bf16((dllm,)),
                "model.layers.0.attention.query_key_value.weight": _bf16((dllm, dllm)),
                "model.layers.0.attention.dense.weight": _bf16((dllm, dllm)),
            }
            save_file(s_base, str(base_dir / "model.safetensors"))
            base_out = Path(td) / "base_te.q4img"
            pk.pack_q4img(
                arch_name="ming_bailing_te",
                profile_name="q_max_w8",
                src_path=base_dir,
                out_path=base_out,
                keep_vision=False,
                device_str="cpu",
                verbose=False,
            )
            merged_out = Path(td) / "merged_te_vision.q4img"
            mrep = pk.merge_vision_into_te_q4img(
                base_te_path=base_out,
                vision_path=vit_out,
                out_path=merged_out,
                verbose=False,
            )
            self.assertEqual(mrep["base_tensor_count"], len(s_base))
            self.assertEqual(mrep["vision_tensor_count"], 30)
            self.assertEqual(mrep["tensor_count"], len(s_base) + 30)
            ver_m = pk.verify_q4img(merged_out, check_dequant=True, verbose=False)
            self.assertEqual(ver_m["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
