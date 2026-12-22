#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_silma_tts_q4aud.py
=========================================

Offline commercial-safe converter packing `silma-ai/silma-tts` (`SilmaTTS_V1_Small`,
Apache-2.0, 18L F5-TTS DiT + 4L ConvNeXt char text embedder with Arabic + Tashkeel + EN)
together with `charactr/vocos-mel-24khz` (MIT, 8L ConvNeXt + ISTFTHead, 100-bin Mel @ 24 kHz)
into ONE unified Harmony `Q4AU` v1 binary container (`.q4aud`, `model_kind = 2`) matching
`src_audio/q4_audio_format.h` and `src_audio/q4_tts_silma.c` byte-for-byte.

Supports:
  - Converting real local checkpoints:
      * `--silma-dir` (or `--silma-ckpt` `.pt`/`.safetensors` + `vocab.txt` + `config.yaml`)
      * `--vocos-dir` (or `--vocos-ckpt` `pytorch_model.bin`/`.safetensors`)
  - Quantization profiles:
      * `q8_0` (default, ~165 MB): `Q8_0_g32` on 2D DiT + Vocos linears & text embeddings,
        `F32` on 1D norms/biases/gammas & 3D Conv1d weights.
      * `q4_0` (~95 MB): `Q4_0_g32` on 18L DiT backbone 2D linears, `Q8_0_g32` on Vocos
        pointwise/head & text embeddings (preserving clean 24 kHz phase/harmonic synthesis!),
        `F32` on norms/biases/gammas/convs.
      * `f16` / `f32`: unquantized reference packs.
  - `--synthetic-mini`: generates a tiny valid `Q4AU` v1 unified TTS+Vocos pack for unit/CI tests.
  - `--dry-run`: prints exact projected full SILMA+Vocos `.q4aud` byte budget without weights.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4aud_io as qio  # noqa: E402

DEFAULT_TTS_META: Dict[str, Any] = {
    "model_id": "silma-ai/silma-tts",
    "vocoder_id": "charactr/vocos-mel-24khz",
    "license": "Apache-2.0 + MIT",
    "sample_rate": 24000,
    "n_mel_bins": 100,
    "n_fft": 1024,
    "hop_length": 256,
    "dit_layers": 18,
    "dit_dim": 768,
    "dit_heads": 12,
    "dit_ff_mult": 2,
    "text_dim": 512,
    "text_conv_layers": 4,
    "vocab_size": 9260,
    "rope_theta": 10000.0,
    "vocos_layers": 8,
    "vocos_dim": 512,
    "vocos_inter": 1536,
    "default_steps": 16,
    "tashkeel_preserved": True,
}

# Built-in minimal bilingual EN + Arabic (incl. Tashkeel diacritics) character vocab for synthetic/fallback use
_MINI_ARABIC_TASHKEEL_EN_CHARS: List[str] = (
    ["<pad>", " ", ".", ",", "!", "?", "-", "'"]
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    + list("ابتثجحخدذرزسشصضطظعغفقكلمنهويىةأإآؤئء")
    + ["\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0652", "\u0670"]  # Tashkeel!
)

_F5_TEXT_CONV_RE = re.compile(r"^(?:.*?\.)?text_embed\.text_blocks\.(\d+)\.(.+)$")
_F5_DIT_LAYER_RE = re.compile(r"^(?:.*?\.)?transformer_blocks\.(\d+)\.(.+)$")
_VOCOS_CONV_RE = re.compile(r"^(?:backbone\.)?convnext\.(\d+)\.(.+)$")


def _strip_f5_prefix(k: str) -> str:
    for pfx in (
        "ema_model.transformer.",
        "model.transformer.",
        "transformer.",
        "ema_model.",
        "model.",
    ):
        if k.startswith(pfx):
            return k[len(pfx) :]
    return k


def map_hf_silma_dit_name(hf_name: str) -> Optional[str]:
    """
    Map F5-TTS / `silma-ai/silma-tts` state dict keys to exact canonical `Q4AU` v1
    names expected by `src_audio/q4_tts_silma.c` (all <= 63 UTF-8 bytes).
    """
    if hf_name.startswith("dit."):
        return hf_name

    s = _strip_f5_prefix(hf_name)
    direct = {
        "text_embed.text_embed.weight": "dit.text_embed.weight",
        "input_embed.proj.weight": "dit.input_proj.weight",
        "input_embed.proj.bias": "dit.input_proj.bias",
        "time_embed.time_mlp.0.weight": "dit.time_mlp.fc1.weight",
        "time_embed.time_mlp.0.bias": "dit.time_mlp.fc1.bias",
        "time_embed.time_mlp.2.weight": "dit.time_mlp.fc2.weight",
        "time_embed.time_mlp.2.bias": "dit.time_mlp.fc2.bias",
        "norm_out.linear.weight": "dit.final_adaln.weight",
        "norm_out.linear.bias": "dit.final_adaln.bias",
        "proj_out.weight": "dit.final_proj.weight",
        "proj_out.bias": "dit.final_proj.bias",
    }
    if s in direct:
        return direct[s]

    m_tc = _F5_TEXT_CONV_RE.match(s)
    if m_tc:
        li, rest = m_tc.group(1), m_tc.group(2)
        tc_sub = {
            "dwconv.weight": "dwconv.weight",
            "dwconv.bias": "dwconv.bias",
            "norm.weight": "norm.weight",
            "norm.bias": "norm.bias",
            "pwconv1.weight": "pw1.weight",
            "pwconv1.bias": "pw1.bias",
            "pwconv2.weight": "pw2.weight",
            "pwconv2.bias": "pw2.bias",
            "gamma": "gamma",
        }
        if rest in tc_sub:
            return f"dit.text_conv.{li}.{tc_sub[rest]}"

    m_dl = _F5_DIT_LAYER_RE.match(s)
    if m_dl:
        li, rest = m_dl.group(1), m_dl.group(2)
        dl_sub = {
            "attn_norm.linear.weight": "adaln.weight",
            "attn_norm.linear.bias": "adaln.bias",
            "attn.to_q.weight": "q_proj.weight",
            "attn.to_q.bias": "q_proj.bias",
            "attn.to_k.weight": "k_proj.weight",
            "attn.to_k.bias": "k_proj.bias",
            "attn.to_v.weight": "v_proj.weight",
            "attn.to_v.bias": "v_proj.bias",
            "attn.to_out.0.weight": "o_proj.weight",
            "attn.to_out.0.bias": "o_proj.bias",
            "ff.ff.0.0.weight": "ff1.weight",
            "ff.ff.0.0.bias": "ff1.bias",
            "ff.ff.2.weight": "ff2.weight",
            "ff.ff.2.bias": "ff2.bias",
        }
        if rest in dl_sub:
            return f"dit.layers.{li}.{dl_sub[rest]}"

    return None


def map_hf_vocos_name(hf_name: str) -> Optional[str]:
    """
    Map `charactr/vocos-mel-24khz` state dict keys to exact canonical `Q4AU` v1 names
    expected by `run_vocos_vocoder()` in `src_audio/q4_tts_silma.c`.
    """
    if hf_name.startswith("vocos."):
        return hf_name

    direct = {
        "backbone.embed.weight": "vocos.embed.weight",
        "backbone.embed.bias": "vocos.embed.bias",
        "backbone.norm.weight": "vocos.norm.weight",
        "backbone.norm.bias": "vocos.norm.bias",
        "backbone.final_layer_norm.weight": "vocos.final_norm.weight",
        "backbone.final_layer_norm.bias": "vocos.final_norm.bias",
        "head.out.weight": "vocos.head.weight",
        "head.out.bias": "vocos.head.bias",
    }
    if hf_name in direct:
        return direct[hf_name]

    m_vc = _VOCOS_CONV_RE.match(hf_name)
    if m_vc:
        li, rest = m_vc.group(1), m_vc.group(2)
        vc_sub = {
            "dwconv.weight": "dwconv.weight",
            "dwconv.bias": "dwconv.bias",
            "norm.weight": "norm.weight",
            "norm.bias": "norm.bias",
            "pwconv1.weight": "pw1.weight",
            "pwconv1.bias": "pw1.bias",
            "pwconv2.weight": "pw2.weight",
            "pwconv2.bias": "pw2.bias",
            "gamma": "gamma",
        }
        if rest in vc_sub:
            return f"vocos.layers.{li}.{vc_sub[rest]}"

    return None


def select_tts_qtype(canon_name: str, shape: Sequence[int], profile: str) -> int:
    """Choose canonical `Q4AU` qtype per TTS/Vocos tensor."""
    if len(shape) != 2 or canon_name.endswith((".bias", ".gamma")) or "norm" in canon_name:
        return qio.QT_F32
    if profile == "f32":
        return qio.QT_F32
    if profile == "f16":
        return qio.QT_F16
    if profile == "q8_0":
        return qio.QT_Q8_0_G32
    if profile == "q4_0":
        # Keep Vocos ISTFT/ConvNeXt & small text/time projections Q8_0 for crisp 24 kHz audio;
        # quantize heavy 18L DiT backbone 2D linears to Q4_0_g32 (~95 MB total!)
        if canon_name.startswith("vocos.") or canon_name in (
            "dit.text_embed.weight",
            "dit.input_proj.weight",
            "dit.final_proj.weight",
            "dit.time_mlp.fc1.weight",
            "dit.time_mlp.fc2.weight",
        ):
            return qio.QT_Q8_0_G32
        return qio.QT_Q4_0_G32
    raise ValueError(f"Unsupported TTS quant profile: {profile!r}")


def _load_torch_or_safetensors(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".safetensors":
        from safetensors import safe_open  # noqa: WPS433

        out: Dict[str, np.ndarray] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k).float().numpy()
        return out

    import torch  # noqa: WPS433

    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for cand in ("ema_model_state_dict", "model_state_dict", "state_dict"):
            if cand in obj and isinstance(obj[cand], dict):
                obj = obj[cand]
                break
    return {
        str(k): v.detach().cpu().float().numpy()
        for k, v in obj.items()
        if hasattr(v, "detach")
    }


def load_silma_vocab_bytes(vocab_txt_path: Path) -> bytes:
    """
    Load SILMA `vocab.txt` preserving Arabic letters & Tashkeel diacritics 1:1.
    Prepends filler token at index 0 if line 0 is non-empty space/char matching F5-TTS `vocab_char_map`.
    """
    lines = vocab_txt_path.read_text(encoding="utf-8").splitlines()
    # In F5-TTS `get_tokenizer`, token 0 is filler/space (vocab.txt line 0 in SILMA is `' '`)
    return ("\n".join(lines) + "\n").encode("utf-8")


def convert_silma_and_vocos_state_dicts(
    silma_sd: Mapping[str, np.ndarray],
    vocos_sd: Mapping[str, np.ndarray],
    out_path: Path,
    *,
    meta: Mapping[str, Any],
    vocab_bytes: bytes,
    profile: str = "q8_0",
) -> Dict[str, Any]:
    """Pack unified SILMA TTS v1 (DiT) + Vocos 24 kHz weights into `Q4AU` v1 `.q4aud`."""
    mapped: Dict[str, np.ndarray] = {}
    skipped_silma: List[str] = []
    skipped_vocos: List[str] = []

    for k, arr in silma_sd.items():
        ck = map_hf_silma_dit_name(k)
        if ck is None:
            skipped_silma.append(k)
            continue
        mapped[ck] = np.ascontiguousarray(arr, dtype=np.float32)

    for k, arr in vocos_sd.items():
        ck = map_hf_vocos_name(k)
        if ck is None:
            skipped_vocos.append(k)
            continue
        mapped[ck] = np.ascontiguousarray(arr, dtype=np.float32)

    tensors: List[Tuple[str, np.ndarray, int]] = []
    for ck in sorted(mapped.keys()):
        arr = mapped[ck]
        qt = select_tts_qtype(ck, arr.shape, profile)
        tensors.append((ck, arr, qt))

    meta_out = dict(meta)
    meta_out["quant_profile"] = profile
    if "dit.text_embed.weight" in mapped:
        meta_out["vocab_size"] = int(mapped["dit.text_embed.weight"].shape[0])
        meta_out["text_dim"] = int(mapped["dit.text_embed.weight"].shape[1])

    rep = qio.write_q4aud(
        out_path,
        model_kind=qio.MODEL_KIND_SILMA_TTS_V1_VOCOS,
        sample_rate=int(meta_out.get("sample_rate", 24000)),
        n_mel_bins=int(meta_out.get("n_mel_bins", 100)),
        n_fft=int(meta_out.get("n_fft", 1024)),
        hop_length=int(meta_out.get("hop_length", 256)),
        tensors=tensors,
        meta_dict=meta_out,
        vocab_bytes=vocab_bytes,
        flags=(
            qio.FLAG_HAS_SHA256
            | qio.FLAG_COMMERCIAL_OK
            | qio.FLAG_HAS_VOCOS
            | qio.FLAG_BILINGUAL_AR_EN
        ),
    )
    rep["skipped_silma_keys"] = skipped_silma
    rep["skipped_vocos_keys"] = skipped_vocos
    return rep


def build_synthetic_mini_silma_vocos(
    seed: int = 2027,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], bytes]:
    """Create a tiny valid SILMA DiT (1L) + TextConv (1L) + Vocos (1L) unified model for unit tests."""
    rng = np.random.default_rng(seed)
    n_mel = 16
    n_fft = 64
    hop = 16
    n_bins = n_fft // 2 + 1  # 33
    dit_dim = 32
    dit_heads = 4
    ff_mult = 2
    text_dim = 32
    voc_dim = 32
    voc_inter = 64
    v_sz = len(_MINI_ARABIC_TASHKEEL_EN_CHARS)

    def _w(shape: Tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    silma_sd: Dict[str, np.ndarray] = {
        "ema_model.transformer.text_embed.text_embed.weight": _w((v_sz, text_dim)),
        "ema_model.transformer.text_embed.text_blocks.0.dwconv.weight": _w((text_dim, 1, 7)),
        "ema_model.transformer.text_embed.text_blocks.0.dwconv.bias": np.zeros((text_dim,), dtype=np.float32),
        "ema_model.transformer.text_embed.text_blocks.0.norm.weight": np.ones((text_dim,), dtype=np.float32),
        "ema_model.transformer.text_embed.text_blocks.0.norm.bias": np.zeros((text_dim,), dtype=np.float32),
        "ema_model.transformer.text_embed.text_blocks.0.pwconv1.weight": _w((text_dim * 2, text_dim)),
        "ema_model.transformer.text_embed.text_blocks.0.pwconv1.bias": np.zeros((text_dim * 2,), dtype=np.float32),
        "ema_model.transformer.text_embed.text_blocks.0.pwconv2.weight": _w((text_dim, text_dim * 2)),
        "ema_model.transformer.text_embed.text_blocks.0.pwconv2.bias": np.zeros((text_dim,), dtype=np.float32),
        "ema_model.transformer.text_embed.text_blocks.0.gamma": np.full((text_dim,), 0.1, dtype=np.float32),
        "ema_model.transformer.input_embed.proj.weight": _w((dit_dim, 2 * n_mel + text_dim)),
        "ema_model.transformer.input_embed.proj.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.time_embed.time_mlp.0.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.time_embed.time_mlp.0.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.time_embed.time_mlp.2.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.time_embed.time_mlp.2.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.attn_norm.linear.weight": _w((6 * dit_dim, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.attn_norm.linear.bias": np.zeros((6 * dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.attn.to_q.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.attn.to_q.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.attn.to_k.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.attn.to_k.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.attn.to_v.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.attn.to_v.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.attn.to_out.0.weight": _w((dit_dim, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.attn.to_out.0.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.ff.ff.0.0.weight": _w((dit_dim * ff_mult, dit_dim)),
        "ema_model.transformer.transformer_blocks.0.ff.ff.0.0.bias": np.zeros((dit_dim * ff_mult,), dtype=np.float32),
        "ema_model.transformer.transformer_blocks.0.ff.ff.2.weight": _w((dit_dim, dit_dim * ff_mult)),
        "ema_model.transformer.transformer_blocks.0.ff.ff.2.bias": np.zeros((dit_dim,), dtype=np.float32),
        "ema_model.transformer.norm_out.linear.weight": _w((2 * dit_dim, dit_dim)),
        "ema_model.transformer.norm_out.linear.bias": np.zeros((2 * dit_dim,), dtype=np.float32),
        "ema_model.transformer.proj_out.weight": _w((n_mel, dit_dim)),
        "ema_model.transformer.proj_out.bias": np.zeros((n_mel,), dtype=np.float32),
    }

    vocos_sd: Dict[str, np.ndarray] = {
        "backbone.embed.weight": _w((voc_dim, n_mel, 7)),
        "backbone.embed.bias": np.zeros((voc_dim,), dtype=np.float32),
        "backbone.norm.weight": np.ones((voc_dim,), dtype=np.float32),
        "backbone.norm.bias": np.zeros((voc_dim,), dtype=np.float32),
        "backbone.convnext.0.dwconv.weight": _w((voc_dim, 1, 7)),
        "backbone.convnext.0.dwconv.bias": np.zeros((voc_dim,), dtype=np.float32),
        "backbone.convnext.0.norm.weight": np.ones((voc_dim,), dtype=np.float32),
        "backbone.convnext.0.norm.bias": np.zeros((voc_dim,), dtype=np.float32),
        "backbone.convnext.0.pwconv1.weight": _w((voc_inter, voc_dim)),
        "backbone.convnext.0.pwconv1.bias": np.zeros((voc_inter,), dtype=np.float32),
        "backbone.convnext.0.pwconv2.weight": _w((voc_dim, voc_inter)),
        "backbone.convnext.0.pwconv2.bias": np.zeros((voc_dim,), dtype=np.float32),
        "backbone.convnext.0.gamma": np.full((voc_dim,), 0.1, dtype=np.float32),
        "backbone.final_layer_norm.weight": np.ones((voc_dim,), dtype=np.float32),
        "backbone.final_layer_norm.bias": np.zeros((voc_dim,), dtype=np.float32),
        "head.out.weight": _w((2 * n_bins, voc_dim)),
        "head.out.bias": np.zeros((2 * n_bins,), dtype=np.float32),
    }

    meta = {
        **DEFAULT_TTS_META,
        "n_mel_bins": n_mel,
        "n_fft": n_fft,
        "hop_length": hop,
        "dit_layers": 1,
        "dit_dim": dit_dim,
        "dit_heads": dit_heads,
        "dit_ff_mult": ff_mult,
        "text_dim": text_dim,
        "text_conv_layers": 1,
        "vocab_size": v_sz,
        "vocos_layers": 1,
        "vocos_dim": voc_dim,
        "vocos_inter": voc_inter,
        "default_steps": 4,
    }
    vocab_b = ("\n".join(_MINI_ARABIC_TASHKEEL_EN_CHARS) + "\n").encode("utf-8")
    return silma_sd, vocos_sd, meta, vocab_b


def estimate_full_silma_vocos_bytes(profile: str = "q8_0") -> Dict[str, Any]:
    """Compute exact projected byte size of full SILMA TTS v1 Small (18L) + Vocos 24 kHz (8L)."""
    shapes: List[Tuple[str, Tuple[int, ...]]] = [
        ("dit.text_embed.weight", (9260, 512)),
        ("dit.input_proj.weight", (768, 712)), ("dit.input_proj.bias", (768,)),
        ("dit.time_mlp.fc1.weight", (768, 256)), ("dit.time_mlp.fc1.bias", (768,)),
        ("dit.time_mlp.fc2.weight", (768, 768)), ("dit.time_mlp.fc2.bias", (768,)),
        ("dit.final_adaln.weight", (1536, 768)), ("dit.final_adaln.bias", (1536,)),
        ("dit.final_proj.weight", (100, 768)), ("dit.final_proj.bias", (100,)),
        ("vocos.embed.weight", (512, 100, 7)), ("vocos.embed.bias", (512,)),
        ("vocos.norm.weight", (512,)), ("vocos.norm.bias", (512,)),
        ("vocos.final_norm.weight", (512,)), ("vocos.final_norm.bias", (512,)),
        ("vocos.head.weight", (1026, 512)), ("vocos.head.bias", (1026,)),
    ]
    for l in range(4):
        shapes.extend([
            (f"dit.text_conv.{l}.dwconv.weight", (512, 1, 7)), (f"dit.text_conv.{l}.dwconv.bias", (512,)),
            (f"dit.text_conv.{l}.norm.weight", (512,)), (f"dit.text_conv.{l}.norm.bias", (512,)),
            (f"dit.text_conv.{l}.pw1.weight", (1024, 512)), (f"dit.text_conv.{l}.pw1.bias", (1024,)),
            (f"dit.text_conv.{l}.pw2.weight", (512, 1024)), (f"dit.text_conv.{l}.pw2.bias", (512,)),
            (f"dit.text_conv.{l}.gamma", (512,)),
        ])
    for l in range(18):
        shapes.extend([
            (f"dit.layers.{l}.adaln.weight", (4608, 768)), (f"dit.layers.{l}.adaln.bias", (4608,)),
            (f"dit.layers.{l}.q_proj.weight", (768, 768)), (f"dit.layers.{l}.q_proj.bias", (768,)),
            (f"dit.layers.{l}.k_proj.weight", (768, 768)), (f"dit.layers.{l}.k_proj.bias", (768,)),
            (f"dit.layers.{l}.v_proj.weight", (768, 768)), (f"dit.layers.{l}.v_proj.bias", (768,)),
            (f"dit.layers.{l}.o_proj.weight", (768, 768)), (f"dit.layers.{l}.o_proj.bias", (768,)),
            (f"dit.layers.{l}.ff1.weight", (1536, 768)), (f"dit.layers.{l}.ff1.bias", (1536,)),
            (f"dit.layers.{l}.ff2.weight", (768, 1536)), (f"dit.layers.{l}.ff2.bias", (768,)),
        ])
    for l in range(8):
        shapes.extend([
            (f"vocos.layers.{l}.dwconv.weight", (512, 1, 7)), (f"vocos.layers.{l}.dwconv.bias", (512,)),
            (f"vocos.layers.{l}.norm.weight", (512,)), (f"vocos.layers.{l}.norm.bias", (512,)),
            (f"vocos.layers.{l}.pw1.weight", (1536, 512)), (f"vocos.layers.{l}.pw1.bias", (1536,)),
            (f"vocos.layers.{l}.pw2.weight", (512, 1536)), (f"vocos.layers.{l}.pw2.bias", (512,)),
            (f"vocos.layers.{l}.gamma", (512,)),
        ])
    tot_b = 128 + len(shapes) * 128
    for nm, sh in shapes:
        qt = select_tts_qtype(nm, sh, profile)
        tot_b += qio.align_up(qio.expected_tensor_bytes(qt, sh), 64)
    return {
        "profile": profile,
        "n_tensors": len(shapes),
        "projected_bytes": tot_b,
        "projected_mib": round(tot_b / (1024.0 ** 2), 2),
        "projected_mb_decimal": round(tot_b / 1e6, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Convert SILMA TTS v1 (Apache-2.0) + Vocos 24 kHz (MIT) into unified Harmony Q4AU v1 (.q4aud)."
    )
    ap.add_argument("--silma-dir", type=Path, default=None, help="Local HF silma-ai/silma-tts directory (model.pt + vocab.txt)")
    ap.add_argument("--vocos-dir", type=Path, default=None, help="Local HF charactr/vocos-mel-24khz directory (pytorch_model.bin)")
    ap.add_argument("--out", type=Path, default=Path("silma_tts_v1_vocos_q8_0.q4aud"), help="Output .q4aud path")
    ap.add_argument("--profile", choices=("q8_0", "q4_0", "f16", "f32"), default="q8_0")
    ap.add_argument("--synthetic-mini", action="store_true", help="Pack a synthetic mini SILMA+Vocos .q4aud for CI/unit tests")
    ap.add_argument("--dry-run", action="store_true", help="Print projected full SILMA+Vocos .q4aud byte budget and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "model_kind": qio.MODEL_KIND_SILMA_TTS_V1_VOCOS,
            "defaults": DEFAULT_TTS_META,
            "projected_sizes": {p: estimate_full_silma_vocos_bytes(p) for p in ("q8_0", "q4_0", "f16")},
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.synthetic_mini:
        silma_sd, vocos_sd, meta, vocab_b = build_synthetic_mini_silma_vocos()
    else:
        if args.silma_dir is None or args.vocos_dir is None:
            ap.error("--silma-dir and --vocos-dir are required unless --synthetic-mini or --dry-run is specified")
        silma_ckpt = next(
            (p for p in (args.silma_dir / "model.safetensors", args.silma_dir / "model.pt") if p.is_file()),
            None,
        )
        vocos_ckpt = next(
            (p for p in (args.vocos_dir / "model.safetensors", args.vocos_dir / "pytorch_model.bin") if p.is_file()),
            None,
        )
        if silma_ckpt is None or vocos_ckpt is None:
            raise FileNotFoundError(f"Missing checkpoints: silma={silma_ckpt}, vocos={vocos_ckpt}")
        silma_sd = _load_torch_or_safetensors(silma_ckpt)
        vocos_sd = _load_torch_or_safetensors(vocos_ckpt)
        vocab_p = args.silma_dir / "vocab.txt"
        vocab_b = (
            load_silma_vocab_bytes(vocab_p)
            if vocab_p.is_file()
            else ("\n".join(_MINI_ARABIC_TASHKEEL_EN_CHARS) + "\n").encode("utf-8")
        )
        meta = dict(DEFAULT_TTS_META)

    rep = convert_silma_and_vocos_state_dicts(
        silma_sd,
        vocos_sd,
        args.out,
        meta=meta,
        vocab_bytes=vocab_b,
        profile=args.profile,
    )
    rep_path = Path(str(args.out) + ".json")
    rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "tensors"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
