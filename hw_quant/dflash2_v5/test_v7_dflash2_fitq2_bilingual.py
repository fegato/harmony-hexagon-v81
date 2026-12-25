#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/test_v7_dflash2_fitq2_bilingual.py
======================================================

Comprehensive offline CPU unit test suite for Harmony V7 Bilingual `DFlash2`
Co-Distillation, `Fitq2OnlineCoResidentTeacher`, Dead Zero-Scale Codebook Revival,
Window Total Variation (`WTV`, arXiv:2609.24150), and `pack_dflash2_v5_gsq.py`
8 GB / 12 GB codebook options (`--codebook-qtype w4_g64`, `--emit-rowmajor-cold-codebook`):

  1. `Fitq2OnlineCoResidentTeacher` synthetic Container v2 loading (multi-shard
     `safetensors` + signed `fitq_manifest.json`, `fq1p5`/`fq3`/`fq4`/`fq6`, `plain8`,
     `int8row`, `packedrow` short-ring, `exact` BF16, FP32 `s_row`, block-128 `A8`,
     RHT unrotation parity, FITQ 1.0 legacy refusal & backward-compat version detection).
  2. Dead zero-scale + subnormal Arabic codebook revival (`20,433`-style zero-group
     detection, 5-block Arabic + Bidi/ZWNJ coverage, `embed_pca` & `isotropic` init,
     zero mutation on healthy EN/Code rows, post-revival `Q8_G64`/`W4_G64` 0-dead hygiene,
     unfrozen parameters, and `3.0x` row gradient boost hooks).
  3. Window Total Variation (`WTV`) loss: exact `0.0` at identical distributions,
     non-negativity in `[0, 1]`, finite gradients at identical/random/extreme logits,
     out-of-support leakage penalty, prefix survival monotonicity, and gradient descent
     convergence alongside `EAL` + `Skewed-RKL` + `Top-1 Margin`.
  4. `pack_dflash2_v5_gsq.py --codebook-qtype w4_g64` round-trip (`0.0` readback error,
     exact `-60.625 MiB` production RAM delta, default `q8_0` bit-exact backward compat).
  5. `pack_dflash2_v5_gsq.py --emit-rowmajor-cold-codebook` `64K` Arabic-pinned hot +
     `272 B/row` row-major `Q8_0` cold sidecar (`0` cold Arabic/Bidi/byte tokens, bijection,
     bit-exact hot `TILE32` & cold `Q8_0` random single-row readback).
  6. End-to-end Base-only (`swift_ratio=0.0`) V7 bilingual `run_codistill_training`
     driven directly by `Fitq2OnlineCoResidentTeacher` + `WTV` + `--revive-dead-codebooks`
     + `W4Q8 STE-QAT`, plus CLI flag validation.

NOTE: Synthetic tensors are strictly for format, math, gradient, and round-trip ABI
verification — never as real-model acceptance-length claims.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
for _p in (str(THIS_DIR), str(REPO_ROOT / "hw_quant"), str(REPO_ROOT / "hw_quant" / "v5"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import dflash2_v6b_align as v6a  # noqa: E402
import fitq2_teacher as fq2  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_dflash2_v5_gsq as p_gsq  # noqa: E402
import train_codistill_v5 as tc  # noqa: E402


# =============================================================================
# Synthetic Helpers (Container v2 + GPT-2 Byte-BPE Arabic/Bidi Vocab)
# =============================================================================

def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    u2b = v6a._GPT2_U2B
    return {b: ch for ch, b in u2b.items()}


_B2U = _gpt2_bytes_to_unicode()


def _encode_bpe_token(text_or_bytes: str | bytes) -> str:
    bs = text_or_bytes if isinstance(text_or_bytes, bytes) else text_or_bytes.encode("utf-8")
    return "".join(_B2U[b] for b in bs)


def _make_synthetic_packed_record(
    name: str,
    *,
    code_name: str,
    n_out: int,
    k_in: int,
    layer: int,
    role: str,
    rot_in: int,
    rot_out: int,
    sign_in_name: str | None,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    spec = fq2.get_fq2_code(code_name)
    nt_k, nt_n = k_in // 16, n_out // 16
    streams = rng.integers(0, 1 << 32, size=(nt_k, nt_n, spec.W), dtype=np.uint64).astype("<u4")
    # Ensure coarse/fine pad bits are strictly zero on full 256-val rings (always full 256 here)
    s_row = rng.uniform(0.02, 0.12, size=(n_out,)).astype("<f4")
    rec: Dict[str, Any] = {
        "kind": "packed",
        "layer": layer,
        "role": role,
        "shape": [n_out, k_in],
        "code": spec.name,
        "effort": "1x",
        "rot_in": rot_in,
        "rot_out": rot_out,
        "sign_in": sign_in_name,
        "tile_order": fq2.FITQ2_TILE_ORDER,
        "unit": spec.default_unit_f32,
    }
    part_blobs: Dict[str, Tuple[str, str, Tuple[int, ...], bytes]] = {
        "streams": (f"{name}.streams", "U32", streams.shape, streams.tobytes()),
        "s_row": (f"{name}.s_row", "F32", s_row.shape, s_row.tobytes()),
    }
    if rot_out > 1:
        out_signs = rng.choice([-1, 1], size=(n_out,))
        out_u32 = fq2.pack_sign_bits_u32(out_signs)
        part_blobs["out_signs"] = (f"{name}.out_signs", "U32", out_u32.shape, out_u32.tobytes())
    return {"name": name, "record": rec, "part_blobs": part_blobs}


def _make_synthetic_plain8_record(
    name: str,
    *,
    n_out: int,
    k_in: int,
    layer: int,
    role: str,
    rot_in: int,
    rot_out: int,
    sign_in_name: str | None,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    u8 = rng.integers(16, 240, size=(n_out, k_in), dtype=np.uint8)
    s_row = rng.uniform(0.003, 0.015, size=(n_out,)).astype("<f4")
    rec: Dict[str, Any] = {
        "kind": "plain8",
        "layer": layer,
        "role": role,
        "shape": [n_out, k_in],
        "rot_in": rot_in,
        "rot_out": rot_out,
        "sign_in": sign_in_name,
    }
    part_blobs: Dict[str, Tuple[str, str, Tuple[int, ...], bytes]] = {
        "u8": (f"{name}.u8", "U8", u8.shape, u8.tobytes()),
        "s_row": (f"{name}.s_row", "F32", s_row.shape, s_row.tobytes()),
    }
    if rot_out > 1:
        out_u32 = fq2.pack_sign_bits_u32(rng.choice([-1, 1], size=(n_out,)))
        part_blobs["out_signs"] = (f"{name}.out_signs", "U32", out_u32.shape, out_u32.tobytes())
    return {"name": name, "record": rec, "part_blobs": part_blobs}


class _SyntheticFitq2Layer(nn.Module):
    """Compact causal layer mirroring Qwen4 attention + MoE canonical `.gate_up`/`.down` names."""

    def __init__(self, d: int, is_qsa: bool) -> None:
        super().__init__()
        self.is_qsa = is_qsa
        if is_qsa:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(d, d, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(d, d, bias=False)
            self.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(d, d * 2, bias=False)
        self.mlp.down_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _D = x.shape
        denom = torch.arange(1, S + 1, device=x.device, dtype=x.dtype).view(1, S, 1)
        ctx = torch.cumsum(x, dim=1) / denom
        if self.is_qsa:
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(ctx)
            v = self.self_attn.v_proj(ctx)
            ao = self.self_attn.o_proj(torch.tanh(0.25 * (q + k)) * v)
        else:
            qkv = self.linear_attn.in_proj_qkv(ctx)
            z = torch.sigmoid(self.linear_attn.in_proj_z(x))
            ao = self.linear_attn.out_proj(qkv * z)
        h = x + 0.25 * ao
        gu = self.mlp.gate_up_proj(h)
        g, u = gu.chunk(2, dim=-1)
        return h + 0.15 * self.mlp.down_proj(F.silu(g) * u)


class _SyntheticFitq2Trunk(nn.Module):
    def __init__(self, d: int = 64, n_layers: int = 6) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_SyntheticFitq2Layer(d, is_qsa=(i % 2 == 1)) for i in range(n_layers)])


def _build_synthetic_fitq2_dir(
    out_dir: Path,
    *,
    vocab: int = 128,
    d: int = 64,
    n_layers: int = 6,
    a8_block_size: int | None = 128,
    max_shard_bytes: int = 4096,
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Build a multi-shard FITQ 2.0 Container v2 directory exercising fq1p5, fq3, fq4, fq6, plain8, int8row, packedrow, exact."""
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []

    # Shared input sign vectors
    s_d = fq2.pack_sign_bits_u32(rng.choice([-1, 1], size=(d,)))
    s_2d = fq2.pack_sign_bits_u32(rng.choice([-1, 1], size=(d * 2,)))
    records.append({
        "name": "global.in.d",
        "record": {"kind": "signs", "layer": -1, "role": "signs", "shape": [d], "block": min(32, d), "n": d},
        "part_blobs": {"bits": ("global.in.d.signs", "U32", s_d.shape, s_d.tobytes())},
    })
    records.append({
        "name": "global.in.2d",
        "record": {"kind": "signs", "layer": -1, "role": "signs", "shape": [d * 2], "block": min(64, d * 2), "n": d * 2},
        "part_blobs": {"bits": ("global.in.2d.signs", "U32", s_2d.shape, s_2d.tobytes())},
    })

    # embed_tokens as int8row
    emb_u8 = rng.integers(32, 224, size=(vocab, d), dtype=np.uint8)
    emb_sc = rng.uniform(0.005, 0.02, size=(vocab,)).astype("<f2")
    records.append({
        "name": "model.language_model.embed_tokens.weight",
        "record": {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [vocab, d]},
        "part_blobs": {
            "scale": ("model.language_model.embed_tokens.weight.scale", "F16", emb_sc.shape, emb_sc.tobytes()),
            "u8": ("model.language_model.embed_tokens.weight.u8", "U8", emb_u8.shape, emb_u8.tobytes()),
        },
    })

    # lm_head as plain8 (rotated)
    records.append(
        _make_synthetic_plain8_record(
            "lm_head.weight",
            n_out=vocab, k_in=d, layer=-1, role="head",
            rot_in=min(32, d), rot_out=1, sign_in_name="global.in.d", rng=rng,
        )
    )

    # Extra packedrow tensor with short tail ring (width=64 for fq0p5 -> 1 short ring!) to verify packedrow decoder
    sp_pr = fq2.get_fq2_code("fq0p5")
    rw_64 = fq2.packedrow_words(sp_pr, 64)
    pr_streams = rng.integers(0, 1 << 32, size=(8, rw_64), dtype=np.uint64).astype("<u4")
    # Zero coarse pad bits if any
    pr_sc = rng.uniform(0.02, 0.1, size=(8,)).astype("<f2")
    records.append({
        "name": "model.language_model.ple_probe.weight",
        "record": {
            "kind": "packedrow", "layer": -1, "role": "table", "shape": [8, 64],
            "code": "fq0p5", "effort": "1x", "unit": sp_pr.default_unit_f32,
        },
        "part_blobs": {
            "scale": ("model.language_model.ple_probe.weight.scale", "F16", pr_sc.shape, pr_sc.tobytes()),
            "streams": ("model.language_model.ple_probe.weight.streams", "U32", pr_streams.shape, pr_streams.tobytes()),
        },
    })

    # Exact BF16 tensor
    bf16_vals = torch.randn(d, dtype=torch.bfloat16).view(torch.uint16).numpy().astype("<u2")
    records.append({
        "name": "model.language_model.norm.weight",
        "record": {"kind": "exact", "layer": -1, "role": "norm", "shape": [d], "dtype": "BF16"},
        "part_blobs": {"data": ("model.language_model.norm.weight", "BF16", (d,), bf16_vals.tobytes())},
    })

    # Layers mixing fq1p5, fq3, fq4, fq6, plain8 AND canonical qwen4_exp `.gate_up`/`.down` names!
    mlp_codes = ("fq1p5", "fq3", "fq4", "fq6", "fq1p5", "fq3")
    for l_idx in range(n_layers):
        prefix = f"model.language_model.layers.{l_idx}"
        if l_idx % 2 == 1:
            for proj, code in (("q_proj", "fq4"), ("k_proj", "fq6"), ("v_proj", "fq3"), ("o_proj", "plain8")):
                tn = f"{prefix}.self_attn.{proj}.weight"
                if code == "plain8":
                    records.append(
                        _make_synthetic_plain8_record(
                            tn, n_out=d, k_in=d, layer=l_idx, role="attn",
                            rot_in=min(32, d), rot_out=min(16, d), sign_in_name="global.in.d", rng=rng,
                        )
                    )
                else:
                    records.append(
                        _make_synthetic_packed_record(
                            tn, code_name=code, n_out=d, k_in=d, layer=l_idx, role="attn",
                            rot_in=min(32, d), rot_out=min(16, d), sign_in_name="global.in.d", rng=rng,
                        )
                    )
        else:
            for proj, code in (("in_proj_qkv", "fq4"), ("in_proj_z", "fq3"), ("out_proj", "fq6")):
                tn = f"{prefix}.linear_attn.{proj}.weight"
                records.append(
                    _make_synthetic_packed_record(
                        tn, code_name=code, n_out=d, k_in=d, layer=l_idx, role="linear_attn",
                        rot_in=min(32, d), rot_out=1, sign_in_name="global.in.d", rng=rng,
                    )
                )
        # Use canonical FITQ 2.0 `.gate_up` & `.down` on even layers and `.gate_up_proj`/`.down_proj` on odd layers!
        gu_name = f"{prefix}.mlp.gate_up.weight" if (l_idx % 2 == 0) else f"{prefix}.mlp.gate_up_proj.weight"
        dn_name = f"{prefix}.mlp.down.weight" if (l_idx % 2 == 0) else f"{prefix}.mlp.down_proj.weight"
        records.append(
            _make_synthetic_packed_record(
                gu_name, code_name=mlp_codes[l_idx % len(mlp_codes)], n_out=d * 2, k_in=d,
                layer=l_idx, role="experts", rot_in=min(32, d), rot_out=1, sign_in_name="global.in.d", rng=rng,
            )
        )
        records.append(
            _make_synthetic_packed_record(
                dn_name, code_name=mlp_codes[(l_idx + 1) % len(mlp_codes)], n_out=d, k_in=d,
                layer=l_idx, role="experts", rot_in=min(32, d), rot_out=min(16, d),
                sign_in_name="global.in.d", rng=rng,
            )
        )

    return fq2.write_synthetic_fitq2_checkpoint(
        out_dir, records, a8_block_size=a8_block_size, max_shard_bytes=max_shard_bytes
    )


def _make_tile32_cfg(vocab: int = 512, hidden: int = 512) -> g4.DFlash2Config:
    return g4.DFlash2Config(
        hidden_size=hidden,
        intermediate_size=hidden,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden // 4,
        vocab_size=vocab,
        sliding_window=64,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_gemma_norm=True,
        mask_token_id=vocab - 1,
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        num_taps=5,
    )


def _make_tiny_cfg(vocab: int = 128, d: int = 64) -> g4.DFlash2Config:
    return g4.DFlash2Config(
        hidden_size=d,
        intermediate_size=d * 2,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=d // 4,
        vocab_size=vocab,
        sliding_window=32,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_gemma_norm=True,
        mask_token_id=vocab - 1,
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=8,
        num_taps=5,
    )


# =============================================================================
# Test Suite
# =============================================================================

class TestV7DFlash2Fitq2Bilingual(unittest.TestCase):
    """Comprehensive CPU unit tests for Harmony V7 FITQ 2.0 Teacher, Revival, WTV, and Pack Options."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="v7_df2_bilingual_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # -------------------------------------------------------------------------
    # 1. Fitq2OnlineCoResidentTeacher Synthetic Container v2 Loading & Parity
    # -------------------------------------------------------------------------
    def test_01_fitq2_container_v2_teacher_loading_and_a8_parity(self) -> None:
        ckpt_dir = self.tmp_dir / "fitq2_synth"
        meta = _build_synthetic_fitq2_dir(ckpt_dir, vocab=128, d=64, n_layers=6, a8_block_size=128)
        self.assertGreaterEqual(meta["shards"], 2, "Expected multi-shard FITQ 2.0 synthetic checkpoint")

        # 1a. Container version detection (FITQ 2.0 vs FITQ 1.0 backward compat)
        self.assertEqual(fq2.detect_fitq_container_version(ckpt_dir), "fitq2")
        v1_dir = self.tmp_dir / "fitq1_legacy"
        v1_dir.mkdir()
        (v1_dir / "weights.fitq").write_bytes(b"HX01")
        self.assertEqual(fq2.detect_fitq_container_version(v1_dir), "fitq1")

        # 1b. Fail-closed checks: tampered signature, tampered shard bytes, & legacy t4 code refusal
        tampered = self.tmp_dir / "fitq2_tampered"
        shutil.copytree(ckpt_dir, tampered)
        m_p = tampered / "fitq_manifest.json"
        m_obj = json.loads(m_p.read_text(encoding="ascii"))
        m_obj["meta"]["a8_block_size"] = 64  # tamper without re-signing!
        m_p.write_text(json.dumps(m_obj, sort_keys=True, separators=(",", ":")), encoding="ascii")
        with self.assertRaises(fq2.Fitq2ContainerError):
            fq2.Fitq2ContainerV2(tampered, verify_signature=True)

        # Flip 1 byte inside a .safetensors shard without changing manifest -> must fail closed on shard SHA-256!
        tampered_shard = self.tmp_dir / "fitq2_tampered_shard"
        shutil.copytree(ckpt_dir, tampered_shard)
        first_shard_p = tampered_shard / m_obj["meta"]["shards"][0]["file"]
        sb = bytearray(first_shard_p.read_bytes())
        sb[-1] ^= 0x01
        first_shard_p.write_bytes(bytes(sb))
        with self.assertRaises(fq2.Fitq2ContainerError):
            fq2.Fitq2ContainerV2(tampered_shard, verify_signature=True)

        with self.assertRaises(fq2.Fitq2ContainerError):
            fq2.get_fq2_code("t4")

        # 1c. Exact algebraic parity: Fitq2LinearWrapper(bf16) == F.linear(x, W_unrot), and block-128 A8 parity
        c2 = fq2.Fitq2ContainerV2(ckpt_dir)
        self.assertEqual(c2.a8_block_size, 128)
        ple_w = c2.dequant_tensor("model.language_model.ple_probe.weight")
        self.assertEqual(tuple(ple_w.shape), (8, 64))
        self.assertTrue(bool(torch.isfinite(ple_w).all().item()))
        norm_w = c2.dequant_tensor("model.language_model.norm.weight")
        self.assertEqual(tuple(norm_w.shape), (64,))

        for tname in (
            "model.language_model.layers.1.self_attn.q_proj.weight",  # fq4 + rot_in=32 + rot_out=16
            "model.language_model.layers.1.self_attn.o_proj.weight",  # plain8 + rot_in=32 + rot_out=16
            "model.language_model.layers.0.mlp.gate_up.weight",       # fq1p5 canonical `.gate_up`
            "model.language_model.layers.0.mlp.down.weight",          # fq3 canonical `.down`
        ):
            rw = c2.read_rotated_linear(tname)
            w_unrot = c2.dequant_tensor(tname)
            x = torch.randn(3, 5, w_unrot.shape[1], dtype=torch.float32)

            wrap_fp32 = fq2.Fitq2LinearWrapper(rw, activation="fp32", a8_block_size=128)
            y_wrap = wrap_fp32(x)
            y_ref = F.linear(x, w_unrot)
            max_err = float((y_wrap - y_ref).abs().max().item())
            self.assertLess(max_err, 1e-4, f"Unrotation parity failed on {tname}: max_err={max_err}")

            # Normative block-128 A8 in rotated space
            wrap_a8 = fq2.Fitq2LinearWrapper(rw, activation="a8", a8_block_size=128)
            y_a8 = wrap_a8(x)
            self.assertTrue(bool(torch.isfinite(y_a8).all().item()))
            x_r = x.clone()
            if rw.in_signs is not None:
                x_r = x_r * rw.in_signs
            if rw.rot_in > 1:
                x_r = fq2.fwht_last_dim_torch(x_r, rw.rot_in)
            _, _, x_q = fq2.quantize_a8_block128_torch(x_r, block_size=128)
            y_exp = F.linear(x_q, rw.weight_rot)
            if rw.rot_out > 1:
                y_exp = fq2.fwht_last_dim_torch(y_exp, rw.rot_out)
            if rw.out_signs is not None:
                y_exp = y_exp * rw.out_signs
            self.assertLess(float((y_a8 - y_exp).abs().max().item()), 1e-6)

        # 1d. Full Fitq2OnlineCoResidentTeacher resident batch generation
        trunk = _SyntheticFitq2Trunk(d=64, n_layers=6)
        tap_layers = (1, 2, 3, 4, 5)
        teacher_holder: Dict[str, Any] = {}

        def _fwd(sub_ids: torch.Tensor, tap_store: Dict[int, List[torch.Tensor]]) -> torch.Tensor:
            t_obj = teacher_holder["t"]
            emb_table = t_obj._emb_cpu.to(device=sub_ids.device, dtype=torch.float32)
            h = emb_table[sub_ids]
            for lid, layer in enumerate(trunk.layers):
                if lid in tap_store:
                    tap_store[lid].append(h.detach().clone())
                h = layer(h)
            return h

        teacher = fq2.Fitq2OnlineCoResidentTeacher(
            fitq_model_dir=ckpt_dir,
            device=torch.device("cpu"),
            dtype=torch.float32,
            activation="a8",
            tap_layers=tap_layers,
            hidden_dim=64,
            model_override=trunk,
            layers_attr=trunk.layers,
            forward_fn=_fwd,
        )
        teacher_holder["t"] = teacher

        # Every layer must have patched all attention + MLP linears (both canonical `.gate_up`/`.down` & legacy)
        for lid in range(6):
            exp_cnt = 6 if (lid % 2 == 1) else 5
            self.assertEqual(teacher.patched_layer_counts[lid], exp_cnt, f"Layer {lid} patch count mismatch")

        inp = torch.randint(0, 120, (4, 24), dtype=torch.long)
        batch = teacher.generate_batch(
            inp, ["arabic", "code", "arabic", "json"], ["base"] * 4, top_k=16, micro_bs=2
        )
        self.assertEqual(tuple(batch.taps.shape), (4, 24, 5 * 64))
        self.assertEqual(tuple(batch.target_greedy.shape), (4, 24))
        self.assertEqual(tuple(batch.target_top_ids.shape), (4, 24, 16))
        self.assertTrue(bool(torch.isfinite(batch.taps).all().item()))
        self.assertTrue(bool(torch.isfinite(batch.target_top_logits.float()).all().item()))
        self.assertTrue(bool((batch.target_top_ids[:, :, 0].long() == batch.target_greedy).all().item()))
        teacher.close()

    # -------------------------------------------------------------------------
    # 2. Dead Zero-Scale Arabic Codebook Audit, Revival & Grad Boost Hooks
    # -------------------------------------------------------------------------
    def test_02_dead_zero_scale_arabic_codebook_revival(self) -> None:
        torch.manual_seed(42)
        cfg = _make_tile32_cfg(vocab=512, hidden=512)
        model = g4.DFlash2DraftNet(cfg)
        with torch.no_grad():
            model.candidate_selector.predecessor_codebook.normal_(0.0, 0.05)
            model.candidate_selector.successor_codebook.normal_(0.0, 0.05)
            # Freeze codebooks initially to prove revival explicitly unfreezes them!
            for p in model.candidate_selector.parameters():
                p.requires_grad_(False)

            # Inject dead exact-zero rows + partial zero-scale groups + subnormal groups (20,433-style!)
            arabic_ids = list(range(320, 440))  # 120 high-ID Arabic+Bidi tokens
            dead_full_rows = arabic_ids[:60]    # 60 fully dead rows = 240 zero groups
            dead_partial_rows = arabic_ids[60:80]  # 20 rows with 2 dead groups (1 exact zero, 1 subnormal 1e-7)
            healthy_rows = list(range(0, 200))

            model.candidate_selector.successor_codebook[dead_full_rows] = 0.0
            model.candidate_selector.successor_codebook[dead_partial_rows, 0:64] = 0.0
            model.candidate_selector.successor_codebook[dead_partial_rows, 64:128] = 1e-7
            model.candidate_selector.predecessor_codebook[dead_full_rows[:15]] = 0.0

            healthy_succ_before = model.candidate_selector.successor_codebook[healthy_rows].clone()
            healthy_partial_tail_before = model.candidate_selector.successor_codebook[dead_partial_rows, 128:256].clone()

        # Synthetic target embed_tokens (include one all-zero row to verify zero-embedding fallback!)
        embed_w = torch.randn(512, 512, dtype=torch.float32) * 0.04
        embed_w[dead_full_rows[0]] = 0.0

        # Audit BEFORE revival
        pre_audit = v6a.audit_codebook_dead_groups(
            model.candidate_selector.successor_codebook, arabic_token_ids=arabic_ids
        )
        self.assertEqual(pre_audit["dead_groups"], 60 * 4 + 20 * 2)
        self.assertEqual(pre_audit["arabic_dead_groups"], 60 * 4 + 20 * 2)
        self.assertEqual(pre_audit["arabic_dead_rows_any"], 80)
        self.assertEqual(pre_audit["arabic_dead_rows_all"], 60)

        # Revive with embed_pca mode
        rep = v6a.revive_dead_codebook_groups(
            model,
            embed_weight=embed_w,
            arabic_token_ids=arabic_ids,
            init_mode="embed_pca",
            seed=20261225,
            unfreeze_codebooks=True,
        )
        self.assertEqual(rep["init_mode_used"], "embed_pca")
        self.assertEqual(rep["codebooks"]["successor_codebook"]["after"]["dead_groups"], 0)
        self.assertEqual(rep["codebooks"]["successor_codebook"]["after"]["arabic_dead_groups"], 0)
        self.assertEqual(rep["codebooks"]["predecessor_codebook"]["after"]["dead_groups"], 0)

        # Healthy EN/Code rows & healthy groups inside partially-dead rows MUST be bit-identical (0.0 diff!)
        self.assertEqual(
            float((model.candidate_selector.successor_codebook[healthy_rows] - healthy_succ_before).abs().max().item()),
            0.0,
        )
        self.assertEqual(
            float(
                (model.candidate_selector.successor_codebook[dead_partial_rows, 128:256] - healthy_partial_tail_before)
                .abs().max().item()
            ),
            0.0,
        )
        # Codebooks must be unfrozen
        self.assertTrue(model.candidate_selector.predecessor_codebook.requires_grad)
        self.assertTrue(model.candidate_selector.successor_codebook.requires_grad)
        self.assertTrue(model.candidate_selector.hidden_projection.weight.requires_grad)

        # Post-revival codebooks must quantize cleanly to BOTH Q8_G64 and W4_G64 with 0 zero/subnormal scales!
        for q_fn in (p_gsq.quantize_codebook_q8_nonftz, p_gsq.quantize_codebook_w4_nonftz):
            _, s_u16, _ = q_fn(model.candidate_selector.successor_codebook)
            sa = cq.audit_fp16_scales(s_u16, label="revived_succ", fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
            self.assertEqual(sa["zero"], 0)
            self.assertEqual(sa["subnormal"], 0)

        # Also test isotropic fallback mode
        with torch.no_grad():
            model.candidate_selector.successor_codebook[dead_full_rows[:10]] = 0.0
        rep_iso = v6a.revive_dead_codebook_groups(
            model, embed_weight=None, arabic_token_ids=arabic_ids, init_mode="isotropic", seed=7
        )
        self.assertEqual(rep_iso["init_mode_used"], "isotropic")
        self.assertEqual(rep_iso["codebooks"]["successor_codebook"]["after"]["dead_groups"], 0)

        # Verify gradient boost hook applies exact 3.0x on boosted rows and 1.0x on unboosted rows
        handles = v6a.register_codebook_row_grad_boost_hooks(model, arabic_ids, lr_mult=3.0)
        try:
            model.zero_grad(set_to_none=True)
            loss = (
                model.candidate_selector.successor_codebook[arabic_ids[0]].sum()
                + model.candidate_selector.successor_codebook[healthy_rows[0]].sum()
            )
            loss.backward()
            g_ar = model.candidate_selector.successor_codebook.grad[arabic_ids[0]]
            g_en = model.candidate_selector.successor_codebook.grad[healthy_rows[0]]
            self.assertAlmostEqual(float(g_ar.mean().item()), 3.0, places=5)
            self.assertAlmostEqual(float(g_en.mean().item()), 1.0, places=5)
        finally:
            for h in handles:
                h.remove()

    # -------------------------------------------------------------------------
    # 3. Window Total Variation (WTV, arXiv:2609.24150) Loss Math & Gradients
    # -------------------------------------------------------------------------
    def test_03_wtv_loss_properties_and_gradients(self) -> None:
        torch.manual_seed(123)
        ndraft, vocab, k_top = 4, 32, 8

        # 3a. Exact 0.0 at identical full-support distributions with finite zero gradients
        t_logits_full = torch.randn(ndraft, vocab, dtype=torch.float32)
        all_ids = torch.arange(vocab, dtype=torch.long).unsqueeze(0).expand(ndraft, vocab)
        s_same = t_logits_full.clone().detach().requires_grad_(True)
        l_zero, stoch_al = v6a.compute_wtv_loss(s_same, all_ids, t_logits_full, wtv_temp=1.0)
        self.assertLess(float(l_zero.item()), 1e-6)
        self.assertAlmostEqual(stoch_al, float(ndraft), places=4)
        l_zero.backward()
        self.assertIsNotNone(s_same.grad)
        self.assertTrue(bool(torch.isfinite(s_same.grad).all().item()))

        # 3b. Non-negativity, [0, 1] range, and finite gradients even at extreme +-50 logits
        tv, ti = torch.topk(t_logits_full, k=k_top, dim=-1)
        for scale in (0.1, 1.0, 50.0):
            s_ext = (torch.randn(ndraft, vocab) * scale).requires_grad_(True)
            l_wtv, al_est = v6a.compute_wtv_loss(s_ext, ti, tv * scale, wtv_temp=1.0)
            val = float(l_wtv.item())
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0 + 1e-6)
            self.assertGreaterEqual(al_est, 0.0)
            self.assertLessEqual(al_est, float(ndraft) + 1e-5)
            l_wtv.backward()
            self.assertIsNotNone(s_ext.grad)
            self.assertTrue(bool(torch.isfinite(s_ext.grad).all().item()))

        # 3c. Out-of-support leakage penalty: moving student mass outside top-K strictly increases WTV
        s_focused = torch.full((ndraft, vocab), -30.0)
        s_focused.scatter_(1, ti, tv)
        l_focused, _ = v6a.compute_wtv_loss(s_focused, ti, tv)
        s_leaky = s_focused.clone()
        # Inject strong probability on a token guaranteed outside teacher top-K
        out_tok = int((set(range(vocab)) - set(ti[0].tolist())).pop())
        s_leaky[0, out_tok] = float(tv[0, 0].item()) + 2.0
        l_leaky, _ = v6a.compute_wtv_loss(s_leaky, ti, tv)
        self.assertLess(float(l_focused.item()), 1e-4)
        self.assertGreater(float(l_leaky.item()), float(l_focused.item()) + 0.05)

        # 3d. Gradient descent monotonically decreases WTV and integrates cleanly into composite loss
        z_opt = torch.randn(ndraft, vocab, requires_grad=True)
        opt = torch.optim.Adam([z_opt], lr=0.25)
        l_start = float(v6a.compute_wtv_loss(z_opt, ti, tv)[0].item())
        for _ in range(40):
            opt.zero_grad()
            loss_i, _ = v6a.compute_wtv_loss(z_opt, ti, tv)
            loss_i.backward()
            opt.step()
        l_end, al_end = v6a.compute_wtv_loss(z_opt, ti, tv)
        self.assertLess(float(l_end.item()), l_start * 0.25)
        self.assertGreater(al_end, float(ndraft) * 0.80)

        # 3e. Composite loss wiring (EAL + WTV + Skewed-RKL + Top-1 Margin)
        slot_w = tc.compute_dpace_weights(ndraft, gamma=2.5)
        z_comp = torch.randn(ndraft, vocab, requires_grad=True)
        tot_l, metrics = tc.compute_adaflash_hybrid_loss(
            z_comp, ti[:, 0], ti, tv, slot_w,
            rkl_mode="skewed", eal_weight=0.40, wtv_weight=0.30, margin_weight=0.10,
        )
        self.assertGreater(metrics["loss_wtv"], 0.0)
        self.assertTrue(bool(torch.isfinite(tot_l).item()))
        tot_l.backward()
        self.assertTrue(bool(torch.isfinite(z_comp.grad).all().item()))

    # -------------------------------------------------------------------------
    # 4. `pack_dflash2_v5_gsq.py --codebook-qtype w4_g64` Round-Trip & RAM Math
    # -------------------------------------------------------------------------
    def test_04_pack_codebook_w4_g64_roundtrip_and_ram_delta(self) -> None:
        torch.manual_seed(77)
        cfg = _make_tile32_cfg(vocab=512, hidden=512)
        model = g4.DFlash2DraftNet(cfg)
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.04)
                else:
                    p.fill_(1.0)
        hf_sd = model.export_hf_state_dict(dtype=torch.bfloat16)

        q4d_q8 = self.tmp_dir / "df2_cb_q8.q4d"
        q4d_q8_alias = self.tmp_dir / "df2_cb_q8_g64.q4d"
        q4d_w4 = self.tmp_dir / "df2_cb_w4.q4d"

        man_q8 = p_gsq.pack_dflash2_v5_q4d(
            hf_sd, cfg, str(q4d_q8), method="w4", codebook_qtype="q8_0", verify_readback=True
        )
        man_q8_alias = p_gsq.pack_dflash2_v5_q4d(
            hf_sd, cfg, str(q4d_q8_alias), method="w4", codebook_qtype="q8_g64", verify_readback=True
        )
        man_w4 = p_gsq.pack_dflash2_v5_q4d(
            hf_sd, cfg, str(q4d_w4), method="w4", codebook_qtype="w4_g64", verify_readback=True
        )

        # Default q8_0 and q8_g64 must be 100% bit-identical
        self.assertEqual(q4d_q8.read_bytes(), q4d_q8_alias.read_bytes())
        self.assertEqual(man_q8["codebook_qtype_id"], cq.FMT_HVX_Q8_G64)
        self.assertEqual(man_w4["codebook_qtype_id"], cq.FMT_HVX_W4_G64)
        self.assertEqual(man_w4["readback_verification"]["status"], "PASS")
        self.assertEqual(man_w4["readback_verification"]["max_dequant_abs_err"], 0.0)
        self.assertEqual(man_w4["scale_audit"]["subnormal"], 0)
        self.assertEqual(man_w4["scale_audit"]["overflow"], 0)
        self.assertLess(man_w4["total_bytes"], man_q8["total_bytes"])

        # Verify codebook tensor descriptors in w4_g64 .q4d have qtype=42, fwht=0, and ~half size
        by_name_q8 = {t["name"]: t for t in man_q8["tensors"]}
        by_name_w4 = {t["name"]: t for t in man_w4["tensors"]}
        for cb_k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            self.assertEqual(by_name_w4[cb_k]["fmt"], "W4")
            self.assertEqual(by_name_w4[cb_k]["fmt_id"], cq.FMT_HVX_W4_G64)
            self.assertEqual(by_name_w4[cb_k]["fwht"], 0)
            self.assertEqual(by_name_q8[cb_k]["raw_bytes"], (512 // 32) * 33 * 256)
            self.assertEqual(by_name_w4[cb_k]["raw_bytes"], (512 // 32) * 17 * 256)

        # Exact production 248,320 x 256 codebook RAM saving (-60.625 MiB, 0 UFS IOPS)
        prod_q8 = 2 * (248320 // 32) * 33 * 256
        prod_w4 = 2 * (248320 // 32) * 17 * 256
        self.assertEqual(prod_q8 - prod_w4, 63_569_920)
        self.assertAlmostEqual((prod_q8 - prod_w4) / (1024.0 ** 2), 60.625, places=3)

    # -------------------------------------------------------------------------
    # 5. `64K` Arabic-Pinned Hot + `272 B/row` Row-Major `Q8_0` Cold Codebook
    # -------------------------------------------------------------------------
    def test_05_arabic_pinned_hot_cold_rowmajor_q8_0_sidecar(self) -> None:
        torch.manual_seed(99)
        vocab = 1024
        hot_vocab = 640  # multiple of 32 (> 550 pinned: 256 bytes + 280 AR + 6 Bidi + 8 ctrl; mirrors 65,536/248,320!)

        # Construct realistic GPT-2 byte-BPE vocab.json placing ALL Arabic + Bidi tokens at HIGH IDs (> hot_vocab!)
        vocab_map: Dict[str, int] = {}
        # 0..255: all 256 single-byte tokens
        for b in range(256):
            vocab_map[_encode_bpe_token(bytes([b]))] = b
        # 256..700: ordinary Latin/English/Code tokens
        for tid in range(256, 700):
            vocab_map[_encode_bpe_token(f"en_tok_{tid}")] = tid
        # 700..980: high-ID Arabic tokens spanning ALL 5 Unicode blocks + Tashkeel + Arabic-Indic digits
        arabic_samples = [
            "مرحبا", "العربية", "السعودية", "الرياض", "تُقدَّم", "مَرْكَزاً", "٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹",
            "\u0750\u0751", "\u08A0\u08A2", "\uFB50\uFB51", "\uFE70\uFE8D",
        ]
        expected_ar_ids: List[int] = []
        for idx, tid in enumerate(range(700, 980)):
            tok_txt = f"{arabic_samples[idx % len(arabic_samples)]}_{idx}"
            vocab_map[_encode_bpe_token(tok_txt)] = tid
            expected_ar_ids.append(tid)
        # 980..985: Bidi/ZWNJ control tokens placed deliberately at high IDs (mirrors {51766, 75557, 86288}!)
        # Note: U+061C (ALM) lies inside 0x0600..0x06FF (classified as Arabic); use U+200C..U+2067 for bidi_only
        bidi_chars = ["\u200C", "\u200D", "\u200F", "\u200E", "\u202B", "\u2067"]
        expected_bidi_ids: List[int] = []
        for idx, ch in enumerate(bidi_chars):
            tid = 980 + idx
            vocab_map[_encode_bpe_token(f"bidi{ch}{idx}")] = tid
            expected_bidi_ids.append(tid)
        # 986..1015: extra English tokens
        for tid in range(986, 1016):
            vocab_map[_encode_bpe_token(f"tail_en_{tid}")] = tid

        vocab_json_p = self.tmp_dir / "vocab.json"
        vocab_json_p.write_text(json.dumps(vocab_map, ensure_ascii=False), encoding="utf-8")
        tok_json_p = self.tmp_dir / "tokenizer.json"
        tok_json_p.write_text(
            json.dumps({
                "added_tokens": [
                    {"id": tid, "content": f"<|ctrl_{tid}|>"} for tid in range(1016, vocab)
                ]
            }),
            encoding="utf-8",
        )

        # Fail-closed guardrails: missing vocab_json or 0-Arabic fallback must raise loudly!
        with self.assertRaises(ValueError):
            p_gsq.build_arabic_pinned_hot_cold_split(vocab, hot_vocab_size=hot_vocab)
        with self.assertRaises(FileNotFoundError):
            p_gsq.build_arabic_pinned_hot_cold_split(
                vocab, hot_vocab_size=hot_vocab, vocab_json=self.tmp_dir / "nonexistent_vocab.json"
            )
        with self.assertRaises(ValueError):
            p_gsq.build_arabic_pinned_hot_cold_split(
                vocab, hot_vocab_size=512, vocab_json=vocab_json_p, tokenizer_json=tok_json_p
            )

        # Verify classifier finds 100% of Arabic + Bidi + 256 single-byte + control tokens
        cls_m = v6a.classify_arabic_bidi_vocab_json(vocab_json_p, tokenizer_json_path=tok_json_p, vocab_size=vocab)
        self.assertEqual(len(cls_m["byte_ids"]), 256)
        self.assertEqual(cls_m["arabic_ids"], expected_ar_ids)
        self.assertEqual(cls_m["bidi_only_ids"], expected_bidi_ids)
        self.assertEqual(len(cls_m["arabic_bidi_ids"]), len(expected_ar_ids) + len(expected_bidi_ids))

        # Pack full Q4DF + emit Q4CB hot/cold sidecar (both q8_g64 hot and w4_g64 hot!)
        cfg = _make_tile32_cfg(vocab=vocab, hidden=512)
        model = g4.DFlash2DraftNet(cfg)
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.04)
                else:
                    p.fill_(1.0)
        hf_sd = model.export_hf_state_dict(dtype=torch.bfloat16)

        for hot_qt in ("q8_g64", "w4_g64"):
            q4d_out = self.tmp_dir / f"df2_8gb_{hot_qt}.q4d"
            sc_out = self.tmp_dir / f"df2_8gb_{hot_qt}.q4cb"
            man = p_gsq.pack_dflash2_v5_q4d(
                hf_sd, cfg, str(q4d_out),
                method="w4",
                emit_rowmajor_cold_codebook=str(sc_out),
                hot_vocab_size=hot_vocab,
                hot_codebook_qtype=hot_qt,
                vocab_json=vocab_json_p,
                tokenizer_json=tok_json_p,
                verify_readback=True,
            )
            sc_rep = man["cold_codebook_sidecar"]
            self.assertEqual(sc_rep["readback_verification"]["status"], "PASS")
            self.assertEqual(sc_rep["cold_row_bytes"], 272)
            self.assertEqual(sc_rep["cold_qtype_id"], p_gsq.Q4_QT_Q8_0)
            self.assertEqual(sc_rep["cold_layout"], "Q4_LAYOUT_ROW_MAJOR")
            # Zero cold Arabic, Bidi, single-byte, or control tokens!
            pin = sc_rep["pin_audit"]
            self.assertEqual(pin["arabic_cold_count"], 0)
            self.assertEqual(pin["bidi_cold_count"], 0)
            self.assertEqual(pin["byte_cold_count"], 0)
            self.assertEqual(pin["ctrl_cold_count"], 0)
            self.assertEqual(pin["arabic_bidi_pinned"], len(expected_ar_ids) + len(expected_bidi_ids))

            # Independent random cold-row readback straight from disk (single 272 B row slice!)
            with sc_out.open("rb") as f:
                hdr = struct.unpack(p_gsq._Q4CB_HDR_FMT, f.read(4096))
                o2n_off, o2n_len = hdr[17], hdr[18]
                n2o_off, n2o_len = hdr[19], hdr[20]
                cp_off, cp_len = hdr[25], hdr[26]
                f.seek(o2n_off); o2n = np.frombuffer(f.read(o2n_len), dtype="<u4")
                f.seek(n2o_off); n2o = np.frombuffer(f.read(n2o_len), dtype="<u4")
                for ar_tid in expected_ar_ids + expected_bidi_ids:
                    self.assertLess(int(o2n[ar_tid]), hot_vocab, f"Arabic/Bidi token {ar_tid} leaked into cold!")
                f.seek(cp_off); cold_pred_raw = f.read(cp_len)
                sample_cold_slots = [0, 7, (vocab - hot_vocab) // 2, vocab - hot_vocab - 1]
                deq_cold = p_gsq.dequant_rowmajor_q8_0_rows(cold_pred_raw, sample_cold_slots, 256)
                orig_raw_ids = [int(n2o[hot_vocab + s]) for s in sample_cold_slots]
                orig_rows = hf_sd["candidate_selector.predecessor_codebook"][orig_raw_ids].float().numpy()
                cos = float(
                    np.dot(deq_cold.ravel(), orig_rows.ravel())
                    / max(float(np.linalg.norm(deq_cold) * np.linalg.norm(orig_rows)), 1e-30)
                )
                self.assertGreater(cos, 0.9995, f"Cold row-major Q8_0 decode cosine too low: {cos}")

        # Exact production 64K (65,536) hot RAM savings math for 248,320 x 256
        full_q8_b = 2 * (248320 // 32) * 33 * 256
        hot_q8_b = 2 * (65536 // 32) * 33 * 256
        hot_w4_b = 2 * (65536 // 32) * 17 * 256
        self.assertAlmostEqual(hot_q8_b / (1024.0 ** 2), 33.0, places=3)
        self.assertAlmostEqual(hot_w4_b / (1024.0 ** 2), 17.0, places=3)
        self.assertAlmostEqual((full_q8_b - hot_q8_b) / (1024.0 ** 2), 92.039, places=2)
        self.assertAlmostEqual((full_q8_b - hot_w4_b) / (1024.0 ** 2), 108.039, places=2)

    # -------------------------------------------------------------------------
    # 6. End-to-End V7 Bilingual Co-Distillation w/ FITQ 2.0 Teacher + CLI Flags
    # -------------------------------------------------------------------------
    def test_06_e2e_v7_bilingual_training_with_fitq2_teacher_and_cli(self) -> None:
        torch.manual_seed(2026)
        ckpt_dir = self.tmp_dir / "fitq2_e2e"
        _build_synthetic_fitq2_dir(ckpt_dir, vocab=128, d=64, n_layers=6, a8_block_size=128)
        trunk = _SyntheticFitq2Trunk(d=64, n_layers=6)
        tap_layers = (1, 2, 3, 4, 5)
        holder: Dict[str, Any] = {}

        def _fwd(sub_ids: torch.Tensor, tap_store: Dict[int, List[torch.Tensor]]) -> torch.Tensor:
            h = holder["t"]._emb_cpu.to(device=sub_ids.device, dtype=torch.float32)[sub_ids]
            for lid, layer in enumerate(trunk.layers):
                if lid in tap_store:
                    tap_store[lid].append(h.detach().clone())
                h = layer(h)
            return h

        teacher = fq2.Fitq2OnlineCoResidentTeacher(
            fitq_model_dir=ckpt_dir,
            device=torch.device("cpu"),
            dtype=torch.float32,
            activation="a8",
            tap_layers=tap_layers,
            hidden_dim=64,
            model_override=trunk,
            layers_attr=trunk.layers,
            forward_fn=_fwd,
        )
        holder["t"] = teacher

        d_cfg = _make_tiny_cfg(vocab=128, d=64)
        drafter = g4.DFlash2DraftNet(d_cfg)
        arabic_ids = list(range(80, 112))
        with torch.no_grad():
            drafter.candidate_selector.predecessor_codebook.normal_(0.0, 0.04)
            drafter.candidate_selector.successor_codebook.normal_(0.0, 0.04)
            drafter.candidate_selector.successor_codebook[arabic_ids] = 0.0  # inject dead Arabic rows!

        train_ids = torch.randint(0, 120, (6, 36), dtype=torch.long)
        val_ids = torch.randint(0, 120, (2, 36), dtype=torch.long)
        tcfg = tc.CodistillConfig(
            steps=2,
            grad_accum=2,
            seqs_per_sweep=2,
            swift_ratio=0.0,  # Base-only V7 bilingual!
            seq_len=36,
            teacher_micro_bs=2,
            teacher_top_k=16,
            ndraft_train=3,
            anchors_per_seq=4,
            anchor_stride=6,
            val_anchors_per_seq=4,
            val_anchor_stride=6,
            amp_dtype="fp32",
            bf16=False,
            grad_checkpoint=False,
            eval_every=2,
            save_every=0,
            wise_alpha_bb=(0.0, 1.0),
            wise_alpha_fc=(0.0, 1.0),
            wise_alpha_sel=(1.0,),
            cache_teacher_ram=True,
            rkl_mode="skewed",
            eal_weight=0.40,
            wtv_weight=0.30,
            margin_weight=0.10,
            l2sp_weight=1e-3,
            ema_decay=0.99,
            w4q8_qat=True,
            revive_dead_codebooks=True,
            revive_init_mode="embed_pca",
            codebook_arabic_lr_mult=3.0,
        )

        out_dir = self.tmp_dir / "v7_e2e_out"
        summary, _vb, _vs, _best_sd = tc.run_codistill_training(
            model=drafter,
            teacher=teacher,
            train_ids=train_ids,
            train_domains=["arabic", "code", "arabic", "json", "arabic", "math"],
            val_ids=val_ids,
            val_domains=["arabic", "code"],
            tcfg=tcfg,
            out_dir=out_dir,
            arabic_token_ids=arabic_ids,
            quiet=True,
        )
        self.assertIsNotNone(summary["dead_codebook_revival"])
        self.assertEqual(
            summary["dead_codebook_revival"]["codebooks"]["successor_codebook"]["after"]["arabic_dead_groups"], 0
        )
        self.assertEqual(len(summary["train_history"]), 2)
        for rec in summary["train_history"]:
            self.assertGreater(rec["loss_wtv"], 0.0)
            self.assertTrue(math.isfinite(rec["loss"]))
        self.assertTrue((out_dir / "best_wise_ft_hf" / "model.safetensors").is_file())
        teacher.close()

        # CLI parser validation for all new V7 flags
        parser = tc.build_parser()
        args = parser.parse_args([
            "--teacher-backend", "fitq2",
            "--teacher-a8-block-size", "128",
            "--v7-bilingual",
            "--swift-ratio", "0.0",
            "--wtv-weight", "0.30",
            "--revive-dead-codebooks",
            "--revive-init-mode", "embed_pca",
            "--codebook-qtype", "w4_g64",
            "--emit-rowmajor-cold-codebook", "cold.q4cb",
        ])
        self.assertEqual(args.teacher_backend, "fitq2")
        self.assertEqual(args.teacher_a8_block_size, 128)
        self.assertTrue(args.v7_bilingual)
        self.assertEqual(args.wtv_weight, 0.30)
        self.assertTrue(args.revive_dead_codebooks)
        self.assertEqual(args.codebook_qtype, "w4_g64")
        self.assertEqual(args.emit_rowmajor_cold_codebook, "cold.q4cb")

    # -------------------------------------------------------------------------
    # 7. Fused-3D Qwen4 MoE Experts (`mlp.experts`) Patching & Fail-Closed Guard
    # -------------------------------------------------------------------------
    def test_07_fused_3d_moe_experts_fitq2_patching_and_fail_closed(self) -> None:
        torch.manual_seed(303)
        rng = np.random.default_rng(303)
        n_exp, h_dim, i_dim = 4, 32, 32
        ckpt_dir = self.tmp_dir / "fitq2_fused3d_moe"

        s_h = fq2.pack_sign_bits_u32(rng.choice([-1, 1], size=(h_dim,)))
        records: List[Dict[str, Any]] = [
            {
                "name": "L0.in.h",
                "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [h_dim], "block": 32, "n": h_dim},
                "part_blobs": {"bits": ("L0.in.h.signs", "U32", s_h.shape, s_h.tobytes())},
            },
        ]
        for e_id in range(n_exp):
            code = "fq1p5" if (e_id % 2 == 0) else "fq3"
            records.append(
                _make_synthetic_packed_record(
                    f"model.language_model.layers.0.mlp.experts.{e_id}.gate_up.weight",
                    code_name=code, n_out=2 * i_dim, k_in=h_dim, layer=0, role="experts",
                    rot_in=32, rot_out=1, sign_in_name="L0.in.h", rng=rng,
                )
            )
            records.append(
                _make_synthetic_packed_record(
                    f"model.language_model.layers.0.mlp.experts.{e_id}.down.weight",
                    code_name=code, n_out=h_dim, k_in=i_dim, layer=0, role="experts",
                    rot_in=32, rot_out=16, sign_in_name="L0.in.h", rng=rng,
                )
            )
        fq2.write_synthetic_fitq2_checkpoint(ckpt_dir, records, a8_block_size=128)

        class _Fused3DMoEExperts(nn.Module):
            """Mirrors transformers 5.x Qwen3_5MoeExperts fused-3D Parameter layout (initialized to 0)."""

            def __init__(self) -> None:
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.zeros(n_exp, 2 * i_dim, h_dim))
                self.down_proj = nn.Parameter(torch.zeros(n_exp, h_dim, i_dim))
                self.act_fn = F.silu

        class _MoELayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.mlp = nn.Module()
                self.mlp.experts = _Fused3DMoEExperts()

        c2 = fq2.Fitq2ContainerV2(ckpt_dir)
        layer = _MoELayer()
        patched = fq2.apply_fitq2_layer(layer, 0, c2, activation="a8", a8_block_size=128, strict=True)
        self.assertEqual(patched, 2 * n_exp)
        self.assertIsInstance(layer.mlp.experts, fq2.Fitq2Fused3DMoEWrapper)

        # Verify every expert executes through FITQ 2.0 rotated weights + block-128 A8 (non-zero & exact!)
        x = torch.randn(2, 5, h_dim, dtype=torch.float32)
        top_k_idx = torch.tensor(
            [[[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]], [[1, 3], [2, 0], [3, 1], [0, 3], [1, 2]]],
            dtype=torch.long,
        )
        top_k_w = F.softmax(torch.randn(2, 5, 2), dim=-1)

        y_a = layer.mlp.experts(x, top_k_idx, top_k_w)
        y_b = layer.mlp.experts(x, top_k_w, top_k_idx)  # alternate arg order must match bit-exact!
        self.assertEqual(tuple(y_a.shape), (2, 5, h_dim))
        self.assertGreater(float(y_a.abs().max().item()), 1e-4)
        self.assertEqual(float((y_a - y_b).abs().max().item()), 0.0)

        # Exact manual per-expert Fitq2LinearWrapper reference check
        y_ref = torch.zeros_like(x)
        for b in range(2):
            for s in range(5):
                for k in range(2):
                    e_id = int(top_k_idx[b, s, k].item())
                    gu_w = fq2.Fitq2LinearWrapper(
                        c2.read_rotated_linear(f"model.language_model.layers.0.mlp.experts.{e_id}.gate_up.weight"),
                        activation="a8", a8_block_size=128,
                    )
                    dn_w = fq2.Fitq2LinearWrapper(
                        c2.read_rotated_linear(f"model.language_model.layers.0.mlp.experts.{e_id}.down.weight"),
                        activation="a8", a8_block_size=128,
                    )
                    gu = gu_w(x[b, s : s + 1])
                    g, u = gu.chunk(2, dim=-1)
                    y_ref[b, s] += top_k_w[b, s, k] * dn_w(F.silu(g) * u).squeeze(0)
        self.assertLess(float((y_a - y_ref).abs().max().item()), 1e-5)

        # Fail-closed check: empty layer missing fused experts must raise Fitq2ContainerError under strict=True!
        empty_layer = nn.Module()
        with self.assertRaises(fq2.Fitq2ContainerError):
            fq2.apply_fitq2_layer(empty_layer, 0, c2, activation="a8", strict=True)

        # Strict shape validation in read_rotated_linear: mismatching shape in manifest fails closed!
        c2_bad = fq2.Fitq2ContainerV2(ckpt_dir)
        c2_bad.tensors["model.language_model.layers.0.mlp.experts.0.gate_up.weight"]["shape"] = [32, 32]
        with self.assertRaises(fq2.Fitq2ContainerError):
            c2_bad.read_rotated_linear("model.language_model.layers.0.mlp.experts.0.gate_up.weight")


if __name__ == "__main__":
    unittest.main()
