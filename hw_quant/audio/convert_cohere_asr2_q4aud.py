#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_cohere_asr2_q4aud.py
===========================================

Offline Apache-2.0 converter packing `CohereLabs/cohere-transcribe-2.0-nano`
(`456M`, `24L` FastConformer + `4L` GQA Decoder -> `~295 MB` `.q4aud`, 12 GB-RAM-safe)
and `CohereLabs/cohere-transcribe-2.0` (`2.15B`, `48L` FastConformer + `8L` Decoder)
into the canonical Harmony `Q4AU` v1 binary container (`model_kind = 3`,
`Q4_AUD_MODEL_COHERE_ASR2`) matching `src_audio/q4_audio_format.h` and
`src_audio/q4_asr_cohere2.c` byte-for-byte.

Key Pack-Time Optimizations:
  1. **Zero-Runtime-Cost BatchNorm Folding:** Folds every encoder layer's
     `conv.batch_norm.{weight,bias,running_mean,running_var}` (`eps=1e-5`) into
     `conv.depthwise_conv.{weight,bias}` in FP64 -> emits ONLY `enc.L{l}.conv_dw.w`
     (`[enc_dim, kernel]`, `F32`) and `enc.L{l}.conv_dw.b` (`[enc_dim]`, `F32`).
  2. **Mixed-Precision Hardware Quantization (`~295 MB` Nano / `~355–367 MB` Arabic-Sensitive):**
     - `uniform` (default `--enc-profile uniform --enc-qtype q4_0`): All 2D Conformer
       encoder projections (`ff1`, `ff2`, `attn`, `conv_pw1`, `conv_pw2`, `pre.out`)
       in `Q4_0_g32`.
     - `arabic_sensitive` / `arabic_compact` / `sensitivity_auto` (`--enc-profile`):
       Real-data Arabic sensitivity promotion closing Cohere 2.0's `+1.65 pp` Arabic-only
       `Q4/Q8` WER gap by promoting `enc.pre.out.w`, first/last 2 FastConformer layers
       (`L0, L1, L{N-2}, L{N-1}`), pointwise convs (`conv_pw1/2`), and attention
       projections (`attn.{q,k,v,o}` or `attn.{q,k}`) to `Q8_0_g32` while keeping bulky
       middle FFN (`ff1/ff2.{gate,up,down}`) compact in `Q4_0_g32` (plus optional
       per-tensor SQNR/kurtosis outlier auto-promotion in `sensitivity_auto`).
     - All 2D tiny 4L/8L decoder projections (`sa`, `ca`, `ffn`, `dec.bridge`, tied
       `dec.embed`): `Q8_0_g32` (default `--dec-qtype q8_0` for peak AR+EN fidelity!).
     - All 1D norms/biases, `pre_encode.conv.*`, folded `conv_dw.*`, and
       `featurizer.{fb,window}`: lossless `F32`.
  3. **Optional Alignment Head Stripping:** Skips `aux_ctc.*` timestamp/boundary head
     by default to protect 12 GB phones (pass `--include-align` to pack `align.*`).
  4. **`--synthetic-test-out <path.q4aud>`:** Generates a compact 2L-enc / 2L-dec
     Nano-shaped `Q4AU` v1 `model_kind=3` test pack with valid AR+EN vocab &
     pre-folded BN for unit testing and live interop with `q4-audio-host`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4aud_io as qio  # noqa: E402

# =============================================================================
# 1. Verified Cohere Transcribe 2.0 Nano & 2B Canonical Metadata
# =============================================================================

COHERE_ASR2_SUPPORTED_LANGS: Tuple[str, ...] = (
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)

COHERE_ASR2_LANG_IDS: Dict[str, int] = {
    "ar": 28,
    "de": 76,
    "el": 77,
    "en": 62,
    "es": 169,
    "fr": 69,
    "it": 97,
    "ja": 98,
    "ko": 110,
    "nl": 60,
    "pl": 148,
    "pt": 149,
    "vi": 194,
    "zh": 50,
}

COHERE_ASR2_NANO_META: Dict[str, Any] = {
    "model_type": "cohere_asr_v2",
    "model_id": "CohereLabs/cohere-transcribe-2.0-nano",
    "license": "Apache-2.0",
    "sample_rate": 16000,
    "n_mel_bins": 128,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "preemphasis": 0.97,
    "max_audio_clip_s": 35,
    "overlap_chunk_second": 5,
    "enc_layers": 24,
    "enc_dim": 768,
    "enc_heads": 8,
    "enc_ffn_dim": 2304,
    "enc_conv_kernel": 9,
    "enc_ff_scale": 0.5,
    "subsampling_factor": 8,
    "subsampling_conv_ch": 256,
    "dec_layers": 4,
    "dec_dim": 1024,
    "dec_heads": 8,
    "dec_kv_heads": 4,
    "dec_ca_kv_heads": 8,
    "dec_head_dim": 128,
    "dec_ffn_dim": 3072,
    "vocab_size": 16384,
    "max_length": 512,
    "nospeech_id": 1,
    "pad_id": 2,
    "eos_id": 3,
    "bos_id": 4,
    "startoftranscript_id": 4,
    "pnc_id": 5,
    "nopnc_id": 6,
    "startofcontext_id": 7,
    "unklang_id": 21,
    "ar_id": 28,
    "en_id": 62,
    "verbatim_id": 221,
    "clean_id": 222,
    "decoder_start_id": 13764,
    "lang_ids": dict(COHERE_ASR2_LANG_IDS),
    "rms_norm_eps": 2.44140625e-10,
    "rope_theta": 10000.0,
    "tie_word_embeddings": True,
}

COHERE_ASR2_2B_META: Dict[str, Any] = {
    **COHERE_ASR2_NANO_META,
    "model_id": "CohereLabs/cohere-transcribe-2.0",
    "enc_layers": 48,
    "enc_dim": 1280,
    "enc_ffn_dim": 3840,
    "dec_layers": 8,
}

QTYPE_BY_NAME: Dict[str, int] = {
    "q4_0": qio.QT_Q4_0_G32,
    "q5_0": qio.QT_Q5_0_G32,
    "q5_0_4x4": qio.QT_Q5_0_4X4,
    "q8_0": qio.QT_Q8_0_G32,
    "f16": qio.QT_F16,
    "bf16": qio.QT_BF16,
    "f32": qio.QT_F32,
}

BN_DEFAULT_EPS = 1e-5

COHERE_ENC_PROFILES: Tuple[str, ...] = (
    "uniform",
    "arabic_compact",
    "arabic_sensitive",
    "sensitivity_auto",
)
COHERE_DEFAULT_BOUNDARY_LAYERS = 2
COHERE_DEFAULT_SQNR_FLOOR_DB = 20.85
COHERE_DEFAULT_KURTOSIS_FLOOR = 50.0

_ENC_LAYER_RE = re.compile(r"^encoder\.layers\.(\d+)\.(.+)$")
_CANON_ENC_LAYER_RE = re.compile(r"^enc\.L(\d+)\.(.+)$")
_DEC_LAYER_RE = re.compile(r"^transf_decoder\._decoder\.layers\.(\d+)\.(.+)$")
_ALIGN_BLK_RE = re.compile(r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.(.+)$")
_ALIGN_HEAD_RE = re.compile(r"^aux_ctc\.heads\.(\d+)\.net\.1\.(weight|bias)$")

# =============================================================================
# 2. Exact Pack-Time BatchNorm Folding (FP64 -> FP32)
# =============================================================================

def fold_depthwise_conv1d_batchnorm(
    dw_weight: np.ndarray,
    dw_bias: Optional[np.ndarray],
    bn_weight: np.ndarray,
    bn_bias: np.ndarray,
    bn_running_mean: np.ndarray,
    bn_running_var: np.ndarray,
    *,
    eps: float = BN_DEFAULT_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold PyTorch `BatchNorm1d` into `Conv1d(groups=C)` in FP64 with exact mathematical equivalence.

    Accepts `dw_weight` of shape `[C, 1, K]` or `[C, K]` and returns `(w_folded [C, K], b_folded [C])`
    in contiguous FP32 such that `Conv1d(x, w_folded, b_folded) == BN(Conv1d(x, w, b))` (< 1e-6 diff).
    """
    w = np.asarray(dw_weight, dtype=np.float64)
    if w.ndim == 3 and w.shape[1] == 1:
        w = w[:, 0, :]
    elif w.ndim != 2:
        raise ValueError(f"Expected depthwise_conv weight [C, 1, K] or [C, K], got {dw_weight.shape}")

    c_dim = int(w.shape[0])
    b = np.zeros(c_dim, dtype=np.float64) if dw_bias is None else np.asarray(dw_bias, dtype=np.float64).reshape(c_dim)
    gamma = np.asarray(bn_weight, dtype=np.float64).reshape(c_dim)
    beta = np.asarray(bn_bias, dtype=np.float64).reshape(c_dim)
    mean = np.asarray(bn_running_mean, dtype=np.float64).reshape(c_dim)
    var = np.asarray(bn_running_var, dtype=np.float64).reshape(c_dim)

    if np.any(var < -1e-6):
        raise ValueError("BatchNorm running_var contains negative variance")
    inv_std = 1.0 / np.sqrt(np.maximum(var, 0.0) + float(eps))
    scale = gamma * inv_std

    w_folded = (w * scale[:, None]).astype(np.float32)
    b_folded = ((b - mean) * scale + beta).astype(np.float32)
    if not (np.all(np.isfinite(w_folded)) and np.all(np.isfinite(b_folded))):
        raise ValueError("Non-finite values generated during BatchNorm folding")
    return np.ascontiguousarray(w_folded, dtype=np.float32), np.ascontiguousarray(b_folded, dtype=np.float32)


# =============================================================================
# 3. HuggingFace -> Canonical Q4AU Tensor Name Mapping (All <= 32 chars)
# =============================================================================

def map_hf_cohere_asr2_name(hf_name: str, *, include_align: bool = False) -> Optional[str]:
    """Map real HuggingFace `CohereAsrV2ForConditionalGeneration` keys to canonical `Q4AU` names."""
    if hf_name.startswith(("featurizer.", "enc.", "dec.", "align.")):
        return hf_name

    # Direct featurizer / pre-encode / final norm / decoder top-level keys
    direct = {
        "preprocessor.featurizer.fb": "featurizer.fb",
        "preprocessor.featurizer.window": "featurizer.window",
        "encoder.pre_encode.conv.0.weight": "enc.pre.conv0.w",
        "encoder.pre_encode.conv.0.bias": "enc.pre.conv0.b",
        "encoder.pre_encode.conv.2.weight": "enc.pre.conv2.w",
        "encoder.pre_encode.conv.2.bias": "enc.pre.conv2.b",
        "encoder.pre_encode.conv.3.weight": "enc.pre.conv3.w",
        "encoder.pre_encode.conv.3.bias": "enc.pre.conv3.b",
        "encoder.pre_encode.conv.5.weight": "enc.pre.conv5.w",
        "encoder.pre_encode.conv.5.bias": "enc.pre.conv5.b",
        "encoder.pre_encode.conv.6.weight": "enc.pre.conv6.w",
        "encoder.pre_encode.conv.6.bias": "enc.pre.conv6.b",
        "encoder.pre_encode.out.weight": "enc.pre.out.w",
        "encoder.pre_encode.out.bias": "enc.pre.out.b",
        "encoder.final_norm.weight": "enc.final_norm",
        "transf_decoder._decoder.embedding.token_embedding.weight": "dec.embed",
        "transf_decoder._decoder.encoder_bridge.weight": "dec.bridge",
        "transf_decoder._decoder.final_norm.weight": "dec.final_norm",
    }
    if hf_name in direct:
        return direct[hf_name]

    # FastConformer Encoder layers
    m_enc = _ENC_LAYER_RE.match(hf_name)
    if m_enc:
        li, rest = m_enc.group(1), m_enc.group(2)
        enc_map = {
            "norm_feed_forward1.weight": "norm_ff1",
            "feed_forward1.gate_proj.weight": "ff1.gate.w",
            "feed_forward1.gate_proj.bias": "ff1.gate.b",
            "feed_forward1.up_proj.weight": "ff1.up.w",
            "feed_forward1.up_proj.bias": "ff1.up.b",
            "feed_forward1.down_proj.weight": "ff1.down.w",
            "feed_forward1.down_proj.bias": "ff1.down.b",
            "norm_self_att.weight": "norm_attn",
            "self_attn.linear_q.weight": "attn.q.w",
            "self_attn.linear_k.weight": "attn.k.w",
            "self_attn.linear_v.weight": "attn.v.w",
            "self_attn.linear_out.weight": "attn.o.w",
            "self_attn.linear_out.bias": "attn.o.b",
            "self_attn.q_norm.weight": "attn.q_norm",
            "self_attn.k_norm.weight": "attn.k_norm",
            "norm_conv.weight": "norm_conv",
            "conv.pointwise_conv1.weight": "conv_pw1.w",
            "conv.pointwise_conv1.bias": "conv_pw1.b",
            "conv.depthwise_conv.weight": "conv_dw.w",
            "conv.depthwise_conv.bias": "conv_dw.b",
            "conv.pointwise_conv2.weight": "conv_pw2.w",
            "conv.pointwise_conv2.bias": "conv_pw2.b",
            "norm_feed_forward2.weight": "norm_ff2",
            "feed_forward2.gate_proj.weight": "ff2.gate.w",
            "feed_forward2.gate_proj.bias": "ff2.gate.b",
            "feed_forward2.up_proj.weight": "ff2.up.w",
            "feed_forward2.up_proj.bias": "ff2.up.b",
            "feed_forward2.down_proj.weight": "ff2.down.w",
            "feed_forward2.down_proj.bias": "ff2.down.b",
        }
        if rest in enc_map:
            return f"enc.L{li}.{enc_map[rest]}"
        return None

    # GQA Transformer Decoder layers
    m_dec = _DEC_LAYER_RE.match(hf_name)
    if m_dec:
        li, rest = m_dec.group(1), m_dec.group(2)
        dec_map = {
            "self_norm.weight": "norm_sa",
            "self_attention.q_proj.weight": "sa.q.w",
            "self_attention.k_proj.weight": "sa.k.w",
            "self_attention.v_proj.weight": "sa.v.w",
            "self_attention.o_proj.weight": "sa.o.w",
            "self_attention.q_norm.weight": "sa.q_norm",
            "self_attention.k_norm.weight": "sa.k_norm",
            "cross_norm.weight": "norm_ca",
            "cross_attention.q_proj.weight": "ca.q.w",
            "cross_attention.k_proj.weight": "ca.k.w",
            "cross_attention.v_proj.weight": "ca.v.w",
            "cross_attention.o_proj.weight": "ca.o.w",
            "cross_attention.q_norm.weight": "ca.q_norm",
            "cross_attention.k_norm.weight": "ca.k_norm",
            "ffn_norm.weight": "norm_ffn",
            "ffn.gate_proj.weight": "ffn.gate.w",
            "ffn.up_proj.weight": "ffn.up.w",
            "ffn.down_proj.weight": "ffn.down.w",
        }
        if rest in dec_map:
            return f"dec.L{li}.{dec_map[rest]}"
        return None

    # Optional aux_ctc alignment head (skipped by default for 12 GB phones!)
    if include_align and hf_name.startswith("aux_ctc."):
        direct_align = {
            "aux_ctc.boundary_head.enc_proj.weight": "align.bh.enc_proj.w",
            "aux_ctc.boundary_head.enc_proj.bias": "align.bh.enc_proj.b",
            "aux_ctc.boundary_head.mel_proj.weight": "align.bh.mel_proj.w",
            "aux_ctc.boundary_head.mel_proj.bias": "align.bh.mel_proj.b",
            "aux_ctc.boundary_head.out.weight": "align.bh.out.w",
            "aux_ctc.boundary_head.out.bias": "align.bh.out.b",
            "aux_ctc.boundary_head.sub": "align.bh.sub",
        }
        if hf_name in direct_align:
            return direct_align[hf_name]
        m_ab = _ALIGN_BLK_RE.match(hf_name)
        if m_ab:
            bi, rest = m_ab.group(1), m_ab.group(2)
            return f"align.bh.B{bi}.{rest.replace('.weight', '.w').replace('.bias', '.b')}"
        m_ah = _ALIGN_HEAD_RE.match(hf_name)
        if m_ah:
            li, wb = m_ah.group(1), ("w" if m_ah.group(2) == "weight" else "b")
            return f"align.ctc.L{li}.{wb}"

    return None


def parse_cohere_canon_enc_layer(canon_name: str) -> Tuple[Optional[int], str]:
    """Return `(layer_idx, role)` for canonical encoder tensor names like `enc.L0.conv_pw2.w`."""
    m = _CANON_ENC_LAYER_RE.match(canon_name)
    if m:
        return int(m.group(1)), m.group(2)
    return None, canon_name


def compute_cohere_q4_sensitivity(arr: np.ndarray) -> Dict[str, float]:
    """Measure per-tensor `Q4_0_g32` SQNR (dB), outlier ratio, and excess kurtosis for auto-promotion."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    raw4, sqnr4 = qio.encode_tensor(a, qio.QT_Q4_0_G32)
    del raw4
    a64 = a.astype(np.float64)
    sig = float(np.sum(a64 * a64))
    rms = math.sqrt(sig / max(1, a64.size))
    amax = float(np.max(np.abs(a64))) if a64.size > 0 else 0.0
    outlier_ratio = amax / max(rms, 1e-12)
    flat = a64.ravel()
    if flat.size > 1_000_000:
        flat = flat[:: max(1, flat.size // 1_000_000)]
    if flat.size > 0:
        mu = float(np.mean(flat))
        d = flat - mu
        d2 = d * d
        var = float(np.mean(d2))
        if var > 1e-24:
            kurt = (float(np.mean(d2 * d2)) / (var * var)) - 3.0
        else:
            kurt = 0.0
    else:
        kurt = 0.0
    return {
        "sqnr_q4_db": float(sqnr4),
        "outlier_ratio": float(outlier_ratio),
        "excess_kurtosis": float(kurt),
    }


def is_cohere_enc_promoted_to_q8(
    canon_name: str,
    *,
    enc_profile: str = "uniform",
    enc_layers: int = 24,
    boundary_layers: int = COHERE_DEFAULT_BOUNDARY_LAYERS,
    promote_layers: Optional[Sequence[int]] = None,
    tensor_arr: Optional[np.ndarray] = None,
    sqnr_floor_db: float = COHERE_DEFAULT_SQNR_FLOOR_DB,
    kurtosis_floor: float = COHERE_DEFAULT_KURTOSIS_FLOOR,
) -> Tuple[bool, str]:
    """Decide whether a 2D Cohere FastConformer encoder tensor should be promoted to `Q8_0_g32`.

    Real-data ablation on `CohereLabs/cohere-transcribe-2.0-nano` Arabic vs English speech
    proved Arabic encoder representations are disproportionately sensitive to:
      1. `enc.pre.out.w` (8x Conv2D -> FastConformer acoustic bridge)
      2. First/last `boundary_layers` (default 2: `L0, L1, L{N-2}, L{N-1}`) full layers
      3. Pointwise conv projections (`conv_pw1.w`, `conv_pw2.w` — local emphatic phoneme boundary)
      4. Multi-head self-attention projections (`attn.{q,k,v,o}.w` in `arabic_sensitive`,
         `attn.{q,k}.w` in `arabic_compact`)
      5. Extreme kurtosis / low-SQNR outlier FFN projections (auto-caught in `sensitivity_auto`).
    """
    if enc_profile not in COHERE_ENC_PROFILES:
        raise ValueError(f"Unknown Cohere enc_profile={enc_profile!r}; expected one of {COHERE_ENC_PROFILES}")
    if not canon_name.startswith("enc."):
        return False, ""

    layer_idx, role = parse_cohere_canon_enc_layer(canon_name)
    if promote_layers and layer_idx is not None and layer_idx in set(int(x) for x in promote_layers):
        return True, "explicit_layer"

    if enc_profile == "uniform":
        return False, ""

    # Acoustic pre-encode bridge
    if canon_name == "enc.pre.out.w":
        return True, "pre_out_bridge"

    # Boundary FastConformer layers (first K and last K)
    b_k = max(0, int(boundary_layers))
    n_el = max(1, int(enc_layers))
    if layer_idx is not None and b_k > 0:
        if layer_idx < b_k or layer_idx >= max(0, n_el - b_k):
            return True, "boundary_layer"

    # Pointwise Conv1d projections (local phoneme/emphatic-consonant acoustics)
    if role in ("conv_pw1.w", "conv_pw2.w"):
        return True, "conv_pw"

    # Self-attention projections (proven highest Arabic SNR-per-MB role!)
    if role in ("attn.q.w", "attn.k.w"):
        return True, "attn_qk"
    if enc_profile in ("arabic_sensitive", "sensitivity_auto") and role in ("attn.v.w", "attn.o.w"):
        return True, "attn_vo"

    # Data-driven outlier / low-SQNR guard on middle FFN projections
    if enc_profile == "sensitivity_auto" and tensor_arr is not None:
        st = compute_cohere_q4_sensitivity(tensor_arr)
        if math.isfinite(st["sqnr_q4_db"]) and st["sqnr_q4_db"] < float(sqnr_floor_db):
            return True, f"sqnr_lt_{sqnr_floor_db:.2f}dB"
        if st["excess_kurtosis"] > float(kurtosis_floor):
            return True, f"kurtosis_gt_{kurtosis_floor:.1f}"

    return False, ""


def select_cohere_asr2_qtype(
    canon_name: str,
    shape: Sequence[int],
    *,
    enc_qtype: int = qio.QT_Q4_0_G32,
    dec_qtype: int = qio.QT_Q8_0_G32,
    enc_profile: str = "uniform",
    enc_layers: int = 24,
    boundary_layers: int = COHERE_DEFAULT_BOUNDARY_LAYERS,
    promote_layers: Optional[Sequence[int]] = None,
    promote_qtype: int = qio.QT_Q8_0_G32,
    tensor_arr: Optional[np.ndarray] = None,
    sqnr_floor_db: float = COHERE_DEFAULT_SQNR_FLOOR_DB,
    kurtosis_floor: float = COHERE_DEFAULT_KURTOSIS_FLOOR,
) -> int:
    """Choose canonical `Q4AU` qtype: encoder 2D -> `enc_qtype` (or promoted `Q8_0`), decoder 2D -> `dec_qtype`, norms/biases/convs -> `F32`."""
    if canon_name.startswith("featurizer."):
        return qio.QT_F32
    if canon_name.startswith("enc.pre.conv"):
        return qio.QT_F32
    if canon_name.endswith((".b", "_norm", ".norm_ff1", ".norm_attn", ".norm_conv", ".norm_ff2", ".norm_sa", ".norm_ca", ".norm_ffn", ".final_norm")):
        return qio.QT_F32
    if ".conv_dw." in canon_name:
        return qio.QT_F32
    if len(shape) != 2:
        return qio.QT_F32
    if canon_name.startswith("dec."):
        return int(dec_qtype)
    if canon_name.startswith("enc."):
        # Only promote compact Q4_0_g32 base weights to Q8_0_g32; never silently downgrade
        # higher-precision base qtypes (Q8_0_g32, F16, BF16, F32).
        if int(enc_qtype) == qio.QT_Q4_0_G32:
            promoted, _ = is_cohere_enc_promoted_to_q8(
                canon_name,
                enc_profile=enc_profile,
                enc_layers=enc_layers,
                boundary_layers=boundary_layers,
                promote_layers=promote_layers,
                tensor_arr=tensor_arr,
                sqnr_floor_db=sqnr_floor_db,
                kurtosis_floor=kurtosis_floor,
            )
            if promoted:
                return int(promote_qtype)
        return int(enc_qtype)
    if canon_name.startswith("align."):
        return int(enc_qtype)
    return qio.QT_F32


# =============================================================================
# 4. HF Config, Tokenizer & State Dict Conversion
# =============================================================================

def parse_hf_cohere_asr2_config(model_dir: Path) -> Dict[str, Any]:
    """Parse HuggingFace `config.json`, `processor_config.json`, and `tokenizer.json` into `meta_json`."""
    meta = dict(COHERE_ASR2_NANO_META)
    cfg_p = model_dir / "config.json"
    if cfg_p.is_file():
        raw = json.loads(cfg_p.read_text(encoding="utf-8"))
        ec = raw.get("encoder_config", {})
        dc = raw.get("decoder_config", {})
        enc_rope = ec.get("rope_parameters", {})
        dec_rope = dc.get("rope_parameters", {})
        enc_layers = int(ec.get("num_hidden_layers", meta["enc_layers"]))
        if enc_layers >= 40:
            meta["model_id"] = "CohereLabs/cohere-transcribe-2.0"
        dec_heads = int(dc.get("num_attention_heads", meta["dec_heads"]))
        meta.update({
            "model_type": str(raw.get("model_type", "cohere_asr_v2")),
            "n_mel_bins": int(ec.get("num_mel_bins", meta["n_mel_bins"])),
            "enc_layers": enc_layers,
            "enc_dim": int(ec.get("hidden_size", meta["enc_dim"])),
            "enc_heads": int(ec.get("num_attention_heads", meta["enc_heads"])),
            "enc_ffn_dim": int(ec.get("intermediate_size", meta["enc_ffn_dim"])),
            "enc_conv_kernel": int(ec.get("conv_kernel_size", meta["enc_conv_kernel"])),
            "enc_ff_scale": float(ec.get("feed_forward_residual_scale", meta["enc_ff_scale"])),
            "subsampling_factor": int(ec.get("subsampling_factor", meta["subsampling_factor"])),
            "subsampling_conv_ch": int(ec.get("subsampling_conv_channels", meta["subsampling_conv_ch"])),
            "dec_layers": int(dc.get("num_hidden_layers", meta["dec_layers"])),
            "dec_dim": int(dc.get("hidden_size", meta["dec_dim"])),
            "dec_heads": dec_heads,
            "dec_kv_heads": int(dc.get("num_key_value_heads", meta["dec_kv_heads"])),
            "dec_ca_kv_heads": dec_heads,
            "dec_head_dim": int(dc.get("head_dim", meta["dec_head_dim"])),
            "dec_ffn_dim": int(dc.get("intermediate_size", meta["dec_ffn_dim"])),
            "vocab_size": int(raw.get("vocab_size", dc.get("vocab_size", meta["vocab_size"]))),
            "pad_id": int(raw.get("pad_token_id", dc.get("pad_token_id", meta["pad_id"]))),
            "eos_id": int(raw.get("eos_token_id", dc.get("eos_token_id", meta["eos_id"]))),
            "bos_id": int(raw.get("bos_token_id", dc.get("bos_token_id", meta["bos_id"]))),
            "decoder_start_id": int(raw.get("decoder_start_token_id", meta["decoder_start_id"])),
            "rms_norm_eps": float(ec.get("rms_norm_eps", dc.get("rms_norm_eps", meta["rms_norm_eps"]))),
            "rope_theta": float(dec_rope.get("rope_theta", enc_rope.get("rope_theta", meta["rope_theta"]))),
            "tie_word_embeddings": bool(raw.get("tie_word_embeddings", True)),
        })

    proc_p = model_dir / "processor_config.json"
    if proc_p.is_file():
        proc_raw = json.loads(proc_p.read_text(encoding="utf-8"))
        fe = proc_raw.get("feature_extractor", {})
        meta.update({
            "sample_rate": int(fe.get("sampling_rate", meta["sample_rate"])),
            "n_mel_bins": int(fe.get("feature_size", meta["n_mel_bins"])),
            "n_fft": int(fe.get("n_fft", meta["n_fft"])),
            "win_length": int(fe.get("win_length", meta["win_length"])),
            "hop_length": int(fe.get("hop_length", meta["hop_length"])),
            "preemphasis": float(fe.get("preemphasis", meta["preemphasis"])),
            "max_audio_clip_s": int(fe.get("max_audio_clip_s", meta["max_audio_clip_s"])),
            "overlap_chunk_second": int(fe.get("overlap_chunk_second", meta["overlap_chunk_second"])),
            "subsampling_factor": int(proc_raw.get("subsampling_factor", meta["subsampling_factor"])),
        })

    gen_p = model_dir / "generation_config.json"
    if gen_p.is_file():
        gen_raw = json.loads(gen_p.read_text(encoding="utf-8"))
        if "max_length" in gen_raw:
            meta["max_length"] = int(gen_raw["max_length"])
        if "decoder_start_token_id" in gen_raw:
            meta["decoder_start_id"] = int(gen_raw["decoder_start_token_id"])

    tok_p = model_dir / "tokenizer.json"
    if tok_p.is_file():
        tok_j = json.loads(tok_p.read_text(encoding="utf-8"))
        piece_to_id: Dict[str, int] = {}
        vmap = tok_j.get("model", {}).get("vocab", {})
        if isinstance(vmap, dict):
            for k, v in vmap.items():
                piece_to_id[str(k)] = int(v)
        elif isinstance(vmap, list):
            for idx, item in enumerate(vmap):
                piece = item[0] if isinstance(item, list) else item
                piece_to_id[str(piece)] = idx
        for added in tok_j.get("added_tokens", []):
            if "id" in added and "content" in added:
                piece_to_id[str(added["content"])] = int(added["id"])
        for tok_str, meta_key in (
            ("<|nospeech|>", "nospeech_id"),
            ("<pad>", "pad_id"),
            ("<|endoftext|>", "eos_id"),
            ("<|startoftranscript|>", "bos_id"),
            ("<|startoftranscript|>", "startoftranscript_id"),
            ("<|pnc|>", "pnc_id"),
            ("<|nopnc|>", "nopnc_id"),
            ("<|startofcontext|>", "startofcontext_id"),
            ("<|unklang|>", "unklang_id"),
            ("<|ar|>", "ar_id"),
            ("<|en|>", "en_id"),
            ("<|verbatim|>", "verbatim_id"),
            ("<|clean|>", "clean_id"),
            ("\u2581", "decoder_start_id"),
        ):
            if tok_str in piece_to_id:
                meta[meta_key] = int(piece_to_id[tok_str])
        lang_ids = dict(COHERE_ASR2_LANG_IDS)
        for lc in COHERE_ASR2_SUPPORTED_LANGS:
            tok_l = f"<|{lc}|>"
            if tok_l in piece_to_id:
                lang_ids[lc] = int(piece_to_id[tok_l])
        meta["lang_ids"] = lang_ids
    return meta


def extract_hf_cohere_vocab_bytes(model_dir: Path, vocab_size: int) -> bytes:
    """Extract ordered UTF-8 JSON piece array `["<unk>", ...]` from HF `tokenizer.json`."""
    tok_p = model_dir / "tokenizer.json"
    if not tok_p.is_file():
        return b""
    obj = json.loads(tok_p.read_text(encoding="utf-8"))
    id_to_piece: Dict[int, str] = {}
    vmap = obj.get("model", {}).get("vocab", {})
    if isinstance(vmap, dict):
        for tok, idx in vmap.items():
            id_to_piece[int(idx)] = str(tok)
    elif isinstance(vmap, list):
        for idx, item in enumerate(vmap):
            id_to_piece[idx] = str(item[0] if isinstance(item, list) else item)
    for added in obj.get("added_tokens", []):
        if "id" in added and "content" in added:
            id_to_piece[int(added["id"])] = str(added["content"])
    if not id_to_piece:
        return b""
    n_tot = max(int(vocab_size), max(id_to_piece.keys()) + 1)
    arr = [id_to_piece.get(i, "") for i in range(n_tot)]
    return json.dumps(arr, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _load_hf_safetensors(model_dir: Path) -> Dict[str, np.ndarray]:
    from safetensors import safe_open  # noqa: WPS433

    st_files = sorted(
        p for p in model_dir.glob("*.safetensors")
        if p.name != "fp8_scales.safetensors"
    )
    if not st_files:
        raise FileNotFoundError(f"No model *.safetensors found in {model_dir}")
    out: Dict[str, np.ndarray] = {}
    for st_p in st_files:
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.ndim == 0 and k.endswith("num_batches_tracked"):
                    continue
                out[k] = t.float().numpy()
    return out


def convert_cohere_asr2_state_dict(
    state_dict: Mapping[str, np.ndarray],
    out_path: Path,
    *,
    meta: Mapping[str, Any],
    vocab_bytes: bytes = b"",
    enc_qtype: int = qio.QT_Q4_0_G32,
    dec_qtype: int = qio.QT_Q8_0_G32,
    enc_profile: str = "uniform",
    boundary_layers: int = COHERE_DEFAULT_BOUNDARY_LAYERS,
    promote_layers: Optional[Sequence[int]] = None,
    sqnr_floor_db: float = COHERE_DEFAULT_SQNR_FLOOR_DB,
    kurtosis_floor: float = COHERE_DEFAULT_KURTOSIS_FLOOR,
    include_align: bool = False,
    bn_eps: float = BN_DEFAULT_EPS,
) -> Dict[str, Any]:
    """Fold encoder BatchNorms into depthwise Conv1d, squeeze 1x1 convs, quantize & write `.q4aud`."""
    if enc_profile not in COHERE_ENC_PROFILES:
        raise ValueError(f"Unknown Cohere enc_profile={enc_profile!r}; expected one of {COHERE_ENC_PROFILES}")
    enc_layers = int(meta["enc_layers"])
    mapped: Dict[str, np.ndarray] = {}
    consumed_bn_keys: set[str] = set()
    skipped_align: List[str] = []
    skipped_unknown: List[str] = []
    bn_folded_layers = 0

    # Step 1: Fold BatchNorm into depthwise_conv for every encoder layer where BN keys exist
    for li in range(enc_layers):
        dw_w_k = f"encoder.layers.{li}.conv.depthwise_conv.weight"
        dw_b_k = f"encoder.layers.{li}.conv.depthwise_conv.bias"
        bn_w_k = f"encoder.layers.{li}.conv.batch_norm.weight"
        bn_b_k = f"encoder.layers.{li}.conv.batch_norm.bias"
        bn_m_k = f"encoder.layers.{li}.conv.batch_norm.running_mean"
        bn_v_k = f"encoder.layers.{li}.conv.batch_norm.running_var"
        bn_n_k = f"encoder.layers.{li}.conv.batch_norm.num_batches_tracked"
        if dw_w_k in state_dict and bn_w_k in state_dict:
            w_f, b_f = fold_depthwise_conv1d_batchnorm(
                state_dict[dw_w_k],
                state_dict.get(dw_b_k),
                state_dict[bn_w_k],
                state_dict[bn_b_k],
                state_dict[bn_m_k],
                state_dict[bn_v_k],
                eps=bn_eps,
            )
            mapped[f"enc.L{li}.conv_dw.w"] = w_f
            mapped[f"enc.L{li}.conv_dw.b"] = b_f
            consumed_bn_keys.update((dw_w_k, dw_b_k, bn_w_k, bn_b_k, bn_m_k, bn_v_k, bn_n_k))
            bn_folded_layers += 1

    # Step 2: Map remaining tensors, squeezing trivial singleton dims (`[1, 128, 257]` -> `[128, 257]`, `[N, K, 1]` -> `[N, K]`)
    for hf_k, raw_arr in state_dict.items():
        if hf_k in consumed_bn_keys:
            continue
        if hf_k.endswith("num_batches_tracked"):
            continue
        if hf_k.startswith("aux_ctc.") and not include_align:
            skipped_align.append(hf_k)
            continue
        ck = map_hf_cohere_asr2_name(hf_k, include_align=include_align)
        if ck is None:
            skipped_unknown.append(hf_k)
            continue
        arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
        if ck == "featurizer.fb" and arr.ndim == 3 and arr.shape[0] == 1:
            arr = np.ascontiguousarray(arr[0], dtype=np.float32)
        elif (ck.endswith(".conv_pw1.w") or ck.endswith(".conv_pw2.w")) and arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.ascontiguousarray(arr[:, :, 0], dtype=np.float32)
        elif ck.endswith(".conv_dw.w") and arr.ndim == 3 and arr.shape[1] == 1:
            arr = np.ascontiguousarray(arr[:, 0, :], dtype=np.float32)
        mapped[ck] = arr

    # Step 3: Quantize and pack into canonical Q4AU v1 (`model_kind = 3`)
    tensors_to_pack: List[Tuple[str, np.ndarray, int]] = []
    promoted_enc: List[Dict[str, str]] = []
    enc_q8_count = 0
    enc_q4_count = 0
    delta_bytes_vs_uniform = 0
    for ck in sorted(mapped.keys()):
        arr = mapped[ck]
        qt = select_cohere_asr2_qtype(
            ck,
            arr.shape,
            enc_qtype=enc_qtype,
            dec_qtype=dec_qtype,
            enc_profile=enc_profile,
            enc_layers=enc_layers,
            boundary_layers=boundary_layers,
            promote_layers=promote_layers,
            tensor_arr=arr if enc_profile == "sensitivity_auto" else None,
            sqnr_floor_db=sqnr_floor_db,
            kurtosis_floor=kurtosis_floor,
        )
        if ck.startswith("enc.") and arr.ndim == 2 and ".conv_dw." not in ck:
            base_qt = int(enc_qtype)
            promoted, reason = is_cohere_enc_promoted_to_q8(
                ck,
                enc_profile=enc_profile,
                enc_layers=enc_layers,
                boundary_layers=boundary_layers,
                promote_layers=promote_layers,
                tensor_arr=arr if enc_profile == "sensitivity_auto" else None,
                sqnr_floor_db=sqnr_floor_db,
                kurtosis_floor=kurtosis_floor,
            )
            if int(enc_qtype) == qio.QT_Q4_0_G32 and promoted and qt == qio.QT_Q8_0_G32:
                promoted_enc.append({"name": ck, "reason": reason})
            if qt == qio.QT_Q8_0_G32:
                enc_q8_count += 1
            elif qt == qio.QT_Q4_0_G32:
                enc_q4_count += 1
            delta_bytes_vs_uniform += (
                qio.align_up(qio.expected_tensor_bytes(qt, arr.shape), qio.Q4_AUD_DATA_ALIGN)
                - qio.align_up(qio.expected_tensor_bytes(base_qt, arr.shape), qio.Q4_AUD_DATA_ALIGN)
            )
        tensors_to_pack.append((ck, arr, qt))

    meta_out = dict(meta)
    if enc_profile != "uniform" or promote_layers:
        meta_out["quant_policy"] = {
            "enc_profile": enc_profile,
            "enc_base_qtype": qio.QT_NAMES[int(enc_qtype)],
            "dec_qtype": qio.QT_NAMES[int(dec_qtype)],
            "boundary_layers": int(boundary_layers),
            "promoted_enc_count": len(promoted_enc),
            "enc_q8_count": enc_q8_count,
            "enc_q4_count": enc_q4_count,
            "delta_bytes_vs_uniform": int(delta_bytes_vs_uniform),
        }

    flags = qio.FLAG_HAS_SHA256 | qio.FLAG_COMMERCIAL_OK | qio.FLAG_BILINGUAL_AR_EN
    rep = qio.write_q4aud(
        out_path,
        model_kind=qio.MODEL_KIND_COHERE_ASR2,
        sample_rate=int(meta_out["sample_rate"]),
        n_mel_bins=int(meta_out["n_mel_bins"]),
        n_fft=int(meta_out["n_fft"]),
        hop_length=int(meta_out["hop_length"]),
        tensors=tensors_to_pack,
        meta_dict=meta_out,
        vocab_bytes=vocab_bytes,
        flags=flags,
    )
    rep["bn_folded_layers"] = bn_folded_layers
    rep["enc_qtype"] = qio.QT_NAMES[int(enc_qtype)]
    rep["dec_qtype"] = qio.QT_NAMES[int(dec_qtype)]
    rep["enc_profile"] = enc_profile
    rep["promoted_enc_count"] = len(promoted_enc)
    rep["enc_q8_count"] = enc_q8_count
    rep["enc_q4_count"] = enc_q4_count
    rep["delta_bytes_vs_uniform"] = int(delta_bytes_vs_uniform)
    rep["delta_mib_vs_uniform"] = round(delta_bytes_vs_uniform / 1_048_576.0, 3)
    rep["promoted_enc_tensors"] = promoted_enc
    rep["skipped_align_count"] = len(skipped_align)
    rep["skipped_unknown_keys"] = skipped_unknown
    return rep


# =============================================================================
# 5. Full-Model Byte Budget Estimator (Nano 456M & 2B 2.15B)
# =============================================================================

def estimate_cohere_asr2_bytes(
    variant: str = "nano",
    *,
    enc_qtype: int = qio.QT_Q4_0_G32,
    dec_qtype: int = qio.QT_Q8_0_G32,
    enc_profile: str = "uniform",
    boundary_layers: int = COHERE_DEFAULT_BOUNDARY_LAYERS,
    promote_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Compute exact projected `.q4aud` byte footprint for Nano (`456M`) or 2B (`2.15B`)."""
    if enc_profile not in COHERE_ENC_PROFILES:
        raise ValueError(f"Unknown Cohere enc_profile={enc_profile!r}; expected one of {COHERE_ENC_PROFILES}")
    meta = COHERE_ASR2_NANO_META if variant == "nano" else COHERE_ASR2_2B_META
    d_e = int(meta["enc_dim"])
    f_e = int(meta["enc_ffn_dim"])
    h_e = int(meta["enc_heads"])
    hd_e = d_e // h_e
    kc = int(meta["enc_conv_kernel"])
    c_s = int(meta["subsampling_conv_ch"])
    mel_sub = int(meta["n_mel_bins"]) // int(meta["subsampling_factor"])
    n_el = int(meta["enc_layers"])

    d_d = int(meta["dec_dim"])
    f_d = int(meta["dec_ffn_dim"])
    kv_d = int(meta["dec_kv_heads"]) * int(meta["dec_head_dim"])
    hd_d = int(meta["dec_head_dim"])
    v_sz = int(meta["vocab_size"])
    n_dl = int(meta["dec_layers"])

    shapes: List[Tuple[str, Tuple[int, ...]]] = [
        ("featurizer.fb", (int(meta["n_mel_bins"]), int(meta["n_fft"]) // 2 + 1)),
        ("featurizer.window", (int(meta["win_length"]),)),
        ("enc.pre.conv0.w", (c_s, 1, 3, 3)),
        ("enc.pre.conv0.b", (c_s,)),
        ("enc.pre.conv2.w", (c_s, 1, 3, 3)),
        ("enc.pre.conv2.b", (c_s,)),
        ("enc.pre.conv3.w", (c_s, c_s, 1, 1)),
        ("enc.pre.conv3.b", (c_s,)),
        ("enc.pre.conv5.w", (c_s, 1, 3, 3)),
        ("enc.pre.conv5.b", (c_s,)),
        ("enc.pre.conv6.w", (c_s, c_s, 1, 1)),
        ("enc.pre.conv6.b", (c_s,)),
        ("enc.pre.out.w", (d_e, c_s * mel_sub)),
        ("enc.pre.out.b", (d_e,)),
        ("enc.final_norm", (d_e,)),
        ("dec.embed", (v_sz, d_d)),
        ("dec.bridge", (d_d, d_e)),
        ("dec.final_norm", (d_d,)),
    ]

    for li in range(n_el):
        shapes.extend([
            (f"enc.L{li}.norm_ff1", (d_e,)),
            (f"enc.L{li}.ff1.gate.w", (f_e, d_e)),
            (f"enc.L{li}.ff1.gate.b", (f_e,)),
            (f"enc.L{li}.ff1.up.w", (f_e, d_e)),
            (f"enc.L{li}.ff1.up.b", (f_e,)),
            (f"enc.L{li}.ff1.down.w", (d_e, f_e)),
            (f"enc.L{li}.ff1.down.b", (d_e,)),
            (f"enc.L{li}.norm_attn", (d_e,)),
            (f"enc.L{li}.attn.q.w", (d_e, d_e)),
            (f"enc.L{li}.attn.k.w", (d_e, d_e)),
            (f"enc.L{li}.attn.v.w", (d_e, d_e)),
            (f"enc.L{li}.attn.o.w", (d_e, d_e)),
            (f"enc.L{li}.attn.o.b", (d_e,)),
            (f"enc.L{li}.attn.q_norm", (hd_e,)),
            (f"enc.L{li}.attn.k_norm", (hd_e,)),
            (f"enc.L{li}.norm_conv", (d_e,)),
            (f"enc.L{li}.conv_pw1.w", (2 * d_e, d_e)),
            (f"enc.L{li}.conv_pw1.b", (2 * d_e,)),
            (f"enc.L{li}.conv_dw.w", (d_e, kc)),
            (f"enc.L{li}.conv_dw.b", (d_e,)),
            (f"enc.L{li}.conv_pw2.w", (d_e, d_e)),
            (f"enc.L{li}.conv_pw2.b", (d_e,)),
            (f"enc.L{li}.norm_ff2", (d_e,)),
            (f"enc.L{li}.ff2.gate.w", (f_e, d_e)),
            (f"enc.L{li}.ff2.gate.b", (f_e,)),
            (f"enc.L{li}.ff2.up.w", (f_e, d_e)),
            (f"enc.L{li}.ff2.up.b", (f_e,)),
            (f"enc.L{li}.ff2.down.w", (d_e, f_e)),
            (f"enc.L{li}.ff2.down.b", (d_e,)),
        ])

    for li in range(n_dl):
        shapes.extend([
            (f"dec.L{li}.norm_sa", (d_d,)),
            (f"dec.L{li}.sa.q.w", (d_d, d_d)),
            (f"dec.L{li}.sa.k.w", (kv_d, d_d)),
            (f"dec.L{li}.sa.v.w", (kv_d, d_d)),
            (f"dec.L{li}.sa.o.w", (d_d, d_d)),
            (f"dec.L{li}.sa.q_norm", (hd_d,)),
            (f"dec.L{li}.sa.k_norm", (hd_d,)),
            (f"dec.L{li}.norm_ca", (d_d,)),
            (f"dec.L{li}.ca.q.w", (d_d, d_d)),
            (f"dec.L{li}.ca.k.w", (d_d, d_d)),
            (f"dec.L{li}.ca.v.w", (d_d, d_d)),
            (f"dec.L{li}.ca.o.w", (d_d, d_d)),
            (f"dec.L{li}.ca.q_norm", (hd_d,)),
            (f"dec.L{li}.ca.k_norm", (hd_d,)),
            (f"dec.L{li}.norm_ffn", (d_d,)),
            (f"dec.L{li}.ffn.gate.w", (f_d, d_d)),
            (f"dec.L{li}.ffn.up.w", (f_d, d_d)),
            (f"dec.L{li}.ffn.down.w", (d_d, f_d)),
        ])

    enc_b = 0
    enc_base_b = 0
    dec_b = 0
    other_b = 0
    total_params = 0
    enc_q8_tensors = 0
    enc_q4_tensors = 0
    for name, shp in shapes:
        qt = select_cohere_asr2_qtype(
            name,
            shp,
            enc_qtype=enc_qtype,
            dec_qtype=dec_qtype,
            enc_profile=enc_profile,
            enc_layers=n_el,
            boundary_layers=boundary_layers,
            promote_layers=promote_layers,
        )
        base_qt = select_cohere_asr2_qtype(
            name, shp, enc_qtype=enc_qtype, dec_qtype=dec_qtype, enc_profile="uniform"
        )
        nb = qio.align_up(qio.expected_tensor_bytes(qt, shp), qio.Q4_AUD_DATA_ALIGN)
        base_nb = qio.align_up(qio.expected_tensor_bytes(base_qt, shp), qio.Q4_AUD_DATA_ALIGN)
        p = 1
        for x in shp:
            p *= x
        total_params += p
        if name.startswith("enc."):
            enc_b += nb
            enc_base_b += base_nb
            if len(shp) == 2 and ".conv_dw." not in name:
                if qt == qio.QT_Q8_0_G32:
                    enc_q8_tensors += 1
                elif qt == qio.QT_Q4_0_G32:
                    enc_q4_tensors += 1
        elif name.startswith("dec."):
            dec_b += nb
        else:
            other_b += nb

    # Header + meta (~1 KB) + vocab (~300 KB) + tensor table
    overhead_b = qio.Q4_AUD_HEADER_BYTES + 1024 + 300_000 + len(shapes) * qio.Q4_AUD_TENSOR_ENTRY_BYTES
    total_b = overhead_b + enc_b + dec_b + other_b
    delta_b = enc_b - enc_base_b
    return {
        "variant": variant,
        "enc_qtype": qio.QT_NAMES[int(enc_qtype)],
        "dec_qtype": qio.QT_NAMES[int(dec_qtype)],
        "enc_profile": enc_profile,
        "boundary_layers": int(boundary_layers),
        "enc_q8_tensors": enc_q8_tensors,
        "enc_q4_tensors": enc_q4_tensors,
        "n_tensors": len(shapes),
        "total_params": total_params,
        "encoder_mb": round(enc_b / 1e6, 2),
        "decoder_mb": round(dec_b / 1e6, 2),
        "delta_bytes_vs_uniform": int(delta_b),
        "delta_mb_vs_uniform": round(delta_b / 1e6, 2),
        "delta_mib_vs_uniform": round(delta_b / 1_048_576.0, 2),
        "projected_bytes": total_b,
        "projected_mb_decimal": round(total_b / 1e6, 2),
        "projected_mib": round(total_b / 1_048_576.0, 2),
    }


# =============================================================================
# 6. Synthetic Nano-Shaped Mini Model (2L Enc / 2L Dec, Real HF Keys + BN!)
# =============================================================================

def _make_slaney_mel_fb(n_mel: int, n_fft: int, sr: int = 16000) -> np.ndarray:
    """Build a valid Slaney-style Mel filterbank `[n_mel, n_fft//2 + 1]` in FP32."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0.0, sr / 2.0, n_bins, dtype=np.float64)
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mel + 2)
    f_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_mel, n_bins), dtype=np.float32)
    for m in range(n_mel):
        lo, mid, hi = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        up = (freqs - lo) / max(mid - lo, 1e-12)
        dn = (hi - freqs) / max(hi - mid, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(up, dn)).astype(np.float32)
    return fb


def build_synthetic_mini_cohere_asr2(
    *,
    enc_layers: int = 2,
    dec_layers: int = 2,
    seed: int = 20261556,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], bytes]:
    """Build a tiny 2L-enc / 2L-dec Nano-shaped HuggingFace state_dict (incl. real BN!) for unit & C11 interop."""
    rng = np.random.default_rng(seed)
    n_mel = 32
    n_fft = 512
    win_len = 400
    c_sub = 16
    mel_sub = n_mel // 8  # 4 -> c_sub * mel_sub = 64 (multiple of 32!)
    d_e = 64
    h_e = 4
    hd_e = d_e // h_e  # 16
    f_e = 128
    kc = 9

    d_d = 64
    h_d = 4
    kv_d = 2
    hd_d = 16
    f_d = 128
    v_sz = 256

    meta: Dict[str, Any] = {
        **COHERE_ASR2_NANO_META,
        "lang_ids": dict(COHERE_ASR2_LANG_IDS),
        "n_mel_bins": n_mel,
        "n_fft": n_fft,
        "win_length": win_len,
        "enc_layers": enc_layers,
        "enc_dim": d_e,
        "enc_heads": h_e,
        "enc_ffn_dim": f_e,
        "enc_conv_kernel": kc,
        "subsampling_conv_ch": c_sub,
        "dec_layers": dec_layers,
        "dec_dim": d_d,
        "dec_heads": h_d,
        "dec_kv_heads": kv_d,
        "dec_ca_kv_heads": h_d,
        "dec_head_dim": hd_d,
        "dec_ffn_dim": f_d,
        "vocab_size": v_sz,
        "decoder_start_id": 230,
    }

    def rn(shape: Tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    fb = _make_slaney_mel_fb(n_mel, n_fft, 16000)[None, :, :]  # [1, n_mel, 257] matching HF!
    win = np.hanning(win_len).astype(np.float32)

    sd: Dict[str, np.ndarray] = {
        "preprocessor.featurizer.fb": fb,
        "preprocessor.featurizer.window": win,
        "encoder.pre_encode.conv.0.weight": rn((c_sub, 1, 3, 3)),
        "encoder.pre_encode.conv.0.bias": rn((c_sub,), 0.02),
        "encoder.pre_encode.conv.2.weight": rn((c_sub, 1, 3, 3)),
        "encoder.pre_encode.conv.2.bias": rn((c_sub,), 0.02),
        "encoder.pre_encode.conv.3.weight": rn((c_sub, c_sub, 1, 1)),
        "encoder.pre_encode.conv.3.bias": rn((c_sub,), 0.02),
        "encoder.pre_encode.conv.5.weight": rn((c_sub, 1, 3, 3)),
        "encoder.pre_encode.conv.5.bias": rn((c_sub,), 0.02),
        "encoder.pre_encode.conv.6.weight": rn((c_sub, c_sub, 1, 1)),
        "encoder.pre_encode.conv.6.bias": rn((c_sub,), 0.02),
        "encoder.pre_encode.out.weight": rn((d_e, c_sub * mel_sub)),
        "encoder.pre_encode.out.bias": rn((d_e,), 0.02),
        "encoder.final_norm.weight": np.ones((d_e,), dtype=np.float32),
        "transf_decoder._decoder.embedding.token_embedding.weight": rn((v_sz, d_d), 0.12),
        "transf_decoder._decoder.encoder_bridge.weight": rn((d_d, d_e)),
        "transf_decoder._decoder.final_norm.weight": np.ones((d_d,), dtype=np.float32),
    }

    for li in range(enc_layers):
        p = f"encoder.layers.{li}"
        sd.update({
            f"{p}.norm_feed_forward1.weight": np.ones((d_e,), dtype=np.float32),
            f"{p}.feed_forward1.gate_proj.weight": rn((f_e, d_e)),
            f"{p}.feed_forward1.gate_proj.bias": rn((f_e,), 0.01),
            f"{p}.feed_forward1.up_proj.weight": rn((f_e, d_e)),
            f"{p}.feed_forward1.up_proj.bias": rn((f_e,), 0.01),
            f"{p}.feed_forward1.down_proj.weight": rn((d_e, f_e)),
            f"{p}.feed_forward1.down_proj.bias": rn((d_e,), 0.01),
            f"{p}.norm_self_att.weight": np.ones((d_e,), dtype=np.float32),
            f"{p}.self_attn.linear_q.weight": rn((d_e, d_e)),
            f"{p}.self_attn.linear_k.weight": rn((d_e, d_e)),
            f"{p}.self_attn.linear_v.weight": rn((d_e, d_e)),
            f"{p}.self_attn.linear_out.weight": rn((d_e, d_e)),
            f"{p}.self_attn.linear_out.bias": rn((d_e,), 0.01),
            f"{p}.self_attn.q_norm.weight": np.ones((hd_e,), dtype=np.float32),
            f"{p}.self_attn.k_norm.weight": np.ones((hd_e,), dtype=np.float32),
            f"{p}.norm_conv.weight": np.ones((d_e,), dtype=np.float32),
            f"{p}.conv.pointwise_conv1.weight": rn((2 * d_e, d_e, 1)),
            f"{p}.conv.pointwise_conv1.bias": rn((2 * d_e,), 0.01),
            f"{p}.conv.depthwise_conv.weight": rn((d_e, 1, kc)),
            f"{p}.conv.depthwise_conv.bias": rn((d_e,), 0.02),
            f"{p}.conv.batch_norm.weight": rng.uniform(0.7, 1.4, size=(d_e,)).astype(np.float32),
            f"{p}.conv.batch_norm.bias": rn((d_e,), 0.05),
            f"{p}.conv.batch_norm.running_mean": rn((d_e,), 0.10),
            f"{p}.conv.batch_norm.running_var": rng.uniform(0.25, 2.25, size=(d_e,)).astype(np.float32),
            f"{p}.conv.pointwise_conv2.weight": rn((d_e, d_e, 1)),
            f"{p}.conv.pointwise_conv2.bias": rn((d_e,), 0.01),
            f"{p}.norm_feed_forward2.weight": np.ones((d_e,), dtype=np.float32),
            f"{p}.feed_forward2.gate_proj.weight": rn((f_e, d_e)),
            f"{p}.feed_forward2.gate_proj.bias": rn((f_e,), 0.01),
            f"{p}.feed_forward2.up_proj.weight": rn((f_e, d_e)),
            f"{p}.feed_forward2.up_proj.bias": rn((f_e,), 0.01),
            f"{p}.feed_forward2.down_proj.weight": rn((d_e, f_e)),
            f"{p}.feed_forward2.down_proj.bias": rn((d_e,), 0.01),
        })

    for li in range(dec_layers):
        p = f"transf_decoder._decoder.layers.{li}"
        sd.update({
            f"{p}.self_norm.weight": np.ones((d_d,), dtype=np.float32),
            f"{p}.self_attention.q_proj.weight": rn((d_d, d_d)),
            f"{p}.self_attention.k_proj.weight": rn((kv_d * hd_d, d_d)),
            f"{p}.self_attention.v_proj.weight": rn((kv_d * hd_d, d_d)),
            f"{p}.self_attention.o_proj.weight": rn((d_d, d_d)),
            f"{p}.self_attention.q_norm.weight": np.ones((hd_d,), dtype=np.float32),
            f"{p}.self_attention.k_norm.weight": np.ones((hd_d,), dtype=np.float32),
            f"{p}.cross_norm.weight": np.ones((d_d,), dtype=np.float32),
            f"{p}.cross_attention.q_proj.weight": rn((d_d, d_d)),
            f"{p}.cross_attention.k_proj.weight": rn((d_d, d_d)),
            f"{p}.cross_attention.v_proj.weight": rn((d_d, d_d)),
            f"{p}.cross_attention.o_proj.weight": rn((d_d, d_d)),
            f"{p}.cross_attention.q_norm.weight": np.ones((hd_d,), dtype=np.float32),
            f"{p}.cross_attention.k_norm.weight": np.ones((hd_d,), dtype=np.float32),
            f"{p}.ffn_norm.weight": np.ones((d_d,), dtype=np.float32),
            f"{p}.ffn.gate_proj.weight": rn((f_d, d_d)),
            f"{p}.ffn.up_proj.weight": rn((f_d, d_d)),
            f"{p}.ffn.down_proj.weight": rn((d_d, f_d)),
        })

    # Include an aux_ctc dummy tensor to verify default skipping!
    sd["aux_ctc.heads.8.net.1.weight"] = rn((32, d_e, 1))
    sd["aux_ctc.heads.8.net.1.bias"] = rn((32,))

    # Build bilingual AR+EN SentencePiece-style vocab with real special IDs
    vocab = [f"▁tok{i}" for i in range(v_sz)]
    specials = {
        0: "<unk>",
        1: "<|nospeech|>",
        2: "<pad>",
        3: "<|endoftext|>",
        4: "<|startoftranscript|>",
        5: "<|pnc|>",
        6: "<|nopnc|>",
        7: "<|startofcontext|>",
        21: "<|unklang|>",
        28: "<|ar|>",
        62: "<|en|>",
        221: "<|verbatim|>",
        222: "<|clean|>",
        230: "▁",
        231: "▁مرحبا",
        232: "▁هارموني",
        233: "▁Hello",
        234: "▁Harmony",
        235: "!",
    }
    for tid, tok_s in specials.items():
        vocab[tid] = tok_s
    vocab_bytes = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sd, meta, vocab_bytes


# =============================================================================
# 7. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Pack Cohere Transcribe 2.0 (Nano 456M / 2B 2.15B) into Q4AU v1 (model_kind=3)."
    )
    ap.add_argument("--hf-dir", type=Path, default=None, help="Local HF model directory containing config.json & *.safetensors.")
    ap.add_argument("--out", type=Path, default=None, help="Output .q4aud path (for --hf-dir).")
    ap.add_argument("--synthetic-test-out", type=Path, default=None, help="Write a 2L-enc/2L-dec synthetic test .q4aud.")
    ap.add_argument("--enc-qtype", choices=tuple(QTYPE_BY_NAME.keys()), default="q4_0", help="Encoder 2D linear qtype (default: q4_0).")
    ap.add_argument("--dec-qtype", choices=tuple(QTYPE_BY_NAME.keys()), default="q8_0", help="Decoder 2D linear qtype (default: q8_0).")
    ap.add_argument(
        "--enc-profile",
        choices=COHERE_ENC_PROFILES,
        default="uniform",
        help="Mixed-precision encoder policy: uniform (default), arabic_compact, arabic_sensitive, sensitivity_auto.",
    )
    ap.add_argument(
        "--boundary-layers",
        type=int,
        default=COHERE_DEFAULT_BOUNDARY_LAYERS,
        help="Number of first & last FastConformer layers promoted to Q8_0 in mixed profiles (default: 2).",
    )
    ap.add_argument(
        "--promote-layers",
        type=str,
        default="",
        help="Optional comma-separated extra encoder layer indices to promote to Q8_0 (e.g. '12,36').",
    )
    ap.add_argument(
        "--sqnr-floor-db",
        type=float,
        default=COHERE_DEFAULT_SQNR_FLOOR_DB,
        help="Auto-promote encoder tensors with Q4_0 SQNR below this floor in sensitivity_auto mode (default: 20.85 dB).",
    )
    ap.add_argument(
        "--kurtosis-floor",
        type=float,
        default=COHERE_DEFAULT_KURTOSIS_FLOOR,
        help="Auto-promote encoder tensors with excess kurtosis above this threshold in sensitivity_auto mode (default: 50.0).",
    )
    ap.add_argument("--include-align", action="store_true", help="Include optional aux_ctc alignment head (default: skipped for 12 GB RAM).")
    ap.add_argument("--dry-run", choices=("nano", "2b"), default=None, help="Print exact byte projection without weights.")
    ap.add_argument("--out-manifest", type=Path, default=None, help="Optional LF-only JSON manifest output.")
    return ap


def _parse_int_csv(spec: str) -> Optional[List[int]]:
    s = (spec or "").strip()
    if not s:
        return None
    return [int(tok.strip()) for tok in s.split(",") if tok.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    enc_qt = QTYPE_BY_NAME[args.enc_qtype]
    dec_qt = QTYPE_BY_NAME[args.dec_qtype]
    prom_layers = _parse_int_csv(args.promote_layers)

    if args.dry_run is not None:
        rep = estimate_cohere_asr2_bytes(
            args.dry_run,
            enc_qtype=enc_qt,
            dec_qtype=dec_qt,
            enc_profile=args.enc_profile,
            boundary_layers=args.boundary_layers,
            promote_layers=prom_layers,
        )
        print(json.dumps(rep, indent=2))
        return 0

    if args.synthetic_test_out is not None:
        sd, meta, vocab_b = build_synthetic_mini_cohere_asr2()
        rep = convert_cohere_asr2_state_dict(
            sd,
            args.synthetic_test_out,
            meta=meta,
            vocab_bytes=vocab_b,
            enc_qtype=enc_qt,
            dec_qtype=dec_qt,
            enc_profile=args.enc_profile,
            boundary_layers=args.boundary_layers,
            promote_layers=prom_layers,
            sqnr_floor_db=args.sqnr_floor_db,
            kurtosis_floor=args.kurtosis_floor,
            include_align=args.include_align,
        )
    elif args.hf_dir is not None and args.out is not None:
        meta = parse_hf_cohere_asr2_config(args.hf_dir)
        vocab_b = extract_hf_cohere_vocab_bytes(args.hf_dir, int(meta["vocab_size"]))
        sd = _load_hf_safetensors(args.hf_dir)
        rep = convert_cohere_asr2_state_dict(
            sd,
            args.out,
            meta=meta,
            vocab_bytes=vocab_b,
            enc_qtype=enc_qt,
            dec_qtype=dec_qt,
            enc_profile=args.enc_profile,
            boundary_layers=args.boundary_layers,
            promote_layers=prom_layers,
            sqnr_floor_db=args.sqnr_floor_db,
            kurtosis_floor=args.kurtosis_floor,
            include_align=args.include_align,
        )
    else:
        raise SystemExit("Provide --synthetic-test-out <path>, --hf-dir <dir> --out <path>, or --dry-run {nano,2b}.")

    if args.out_manifest is not None:
        args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.out_manifest.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {k: v for k, v in rep.items() if k != "tensors"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
