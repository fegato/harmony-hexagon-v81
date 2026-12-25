#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_supertonic3_q4aud.py
===========================================

Offline converter & verifier packing `Supertone/supertonic-3`
(`supertone-oss-archive/supertonic-3`, ~99.22M params, 44.1 kHz studio audio,
31 languages + `"na"`, 10 preset voices `M1..M5` / `F1..F5`, 10 inline
expression tags `<laugh>`..`<sigh>`) into ONE self-contained Harmony `Q4AU` v1
binary container (`.q4aud`, `model_kind = 5`) matching
`src_audio/q4_tts_supertonic3.h` and `src_audio/q4_tts_supertonic3.c`
byte-for-byte.

Zero external ML runtime dependencies:
  - Uses a built-in pure-Python ONNX ModelProto parser (stdlib + NumPy only;
    does NOT require `onnx`, `onnxruntime`, or `torch`!).
  - Maps all 4 real Supertonic-3 ONNX graphs (`duration_predictor.onnx`,
    `text_encoder.onnx`, `vector_estimator.onnx`, `vocoder.onnx`),
    `onnx/tts.json`, `onnx/unicode_indexer.json`, and all 10 `voice_styles/*.json`
    into canonical `<= 63`-byte `Q4AU` tensors with 64-byte alignment and
    FIPS 180-4 SHA-256 integrity over `[128 .. EOF)`.
  - Preserves mandatory BigScience Open RAIL-M License attribution & Attachment A
    use-restriction NOTICE metadata in `meta_json`.

Quantization profiles:
  - `q8_0` (default, ~107 MiB): `Q8_0_g32` on 2D linear / pointwise / embedding /
    vocoder head1 weights (`SQNR > 44 dB`), `F32` on 1D norms/biases/gammas,
    depthwise Conv1d kernels, relative position tables, vocoder embed, BN stats,
    and preset voice styles.
  - `f16` (~195 MiB): IEEE FP16 on 2D weights, `F32` on small 1D/DW tensors.
  - `f32` (~382 MiB): full FP32 reference pack for bit-level parity tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from unicodedata import normalize as unicode_normalize

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4aud_io as qio  # noqa: E402

MODEL_KIND_SUPERTONIC3 = 5

SUPERTONIC3_UPSTREAM_REPO = "supertone-oss-archive/supertonic-3"
SUPERTONIC3_PINNED_REV = "aafc6e32416a594460b32413efc49d7fe4ce6d46"
SUPERTONIC3_LICENSE = "BigScience-Open-RAIL-M"
SUPERTONIC3_COPYRIGHT = "Copyright (c) 2026 Supertone Inc."
SUPERTONIC3_OPEN_RAIL_M_NOTICE = (
    "Model weights derived from Supertone/supertonic-3 "
    "(supertone-oss-archive/supertonic-3), Copyright (c) 2026 Supertone Inc., "
    "governed by the BigScience Open RAIL-M License (dated August 18, 2022). "
    "Commercial use is permitted subject to BigScience Open RAIL-M Attachment A "
    "use-based restrictions and attribution requirements; downstream "
    "distributions must retain this notice and Attachment A restrictions."
)

SUPERTONIC3_LANGUAGES: Tuple[str, ...] = (
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de",
    "el", "es", "et", "fi", "fr", "hi", "hr", "hu",
    "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "tr", "uk", "vi",
)
SUPERTONIC3_AVAILABLE_LANGS: Tuple[str, ...] = SUPERTONIC3_LANGUAGES + ("na",)

SUPERTONIC3_VOICES: Tuple[str, ...] = (
    "M1", "M2", "M3", "M4", "M5",
    "F1", "F2", "F3", "F4", "F5",
)

# 10 inline expressive tags passed literally through unicode_indexer ('<'=29, '>'=31).
SUPERTONIC3_EXPR_TAGS: Tuple[str, ...] = (
    "<laugh>",
    "<breath>",
    "<sigh>",
    "<cough>",
    "<yawn>",
    "<gasp>",
    "<scream>",
    "<throatclear>",
    "<surprise>",
    "<sad>",
)

DEFAULT_ST3_META: Dict[str, Any] = {
    "model_id": SUPERTONIC3_UPSTREAM_REPO,
    "pinned_revision": SUPERTONIC3_PINNED_REV,
    "tts_version": "v1.7.3",
    "license": SUPERTONIC3_LICENSE,
    "upstream_copyright": SUPERTONIC3_COPYRIGHT,
    "open_rail_m_restrictions": True,
    "open_rail_m_notice": SUPERTONIC3_OPEN_RAIL_M_NOTICE,
    "sample_rate": 44100,
    "base_chunk_size": 512,
    "chunk_compress_factor": 6,
    "latent_dim": 24,
    "normalizer_scale": 0.25,
    "cfg_scale": 3.0,
    "default_steps": 5,
    "default_speed": 1.05,
    "vocab_size": 8322,
    "unicode_indexer_len": 65536,
    "n_style_ttl": 50,
    "style_ttl_dim": 256,
    "n_style_dp": 8,
    "style_dp_dim": 16,
    # Duration predictor
    "dp_dim": 64,
    "dp_conv_layers": 6,
    "dp_conv_k": 5,
    "dp_conv_inter": 256,
    "dp_conv_dilations": [1, 1, 1, 1, 1, 1],
    "dp_attn_layers": 2,
    "dp_attn_heads": 2,
    "dp_attn_ffn": 256,
    "dp_attn_rel_window": 4,
    "dp_pred_hdim": 128,
    # Text encoder
    "te_dim": 256,
    "te_conv_layers": 6,
    "te_conv_k": 5,
    "te_conv_inter": 1024,
    "te_conv_dilations": [1, 1, 2, 2, 4, 4],
    "te_attn_layers": 4,
    "te_attn_heads": 4,
    "te_attn_ffn": 1024,
    "te_attn_rel_window": 4,
    "te_spte_heads": 2,
    "te_spte_units": 256,
    # Vector estimator (flow matching)
    "ve_dim": 512,
    "ve_time_dim": 64,
    "ve_time_hdim": 256,
    "ve_n_blocks": 4,
    "ve_c0_layers": 4,
    "ve_c0_dilations": [1, 2, 4, 8],
    "ve_conv_k": 5,
    "ve_conv_inter": 2048,
    "ve_tattn_heads": 8,
    "ve_tattn_units": 512,
    "ve_tattn_rotary_base": 10000.0,
    "ve_tattn_rotary_scale": 10.0,
    "ve_sattn_heads": 2,
    "ve_sattn_units": 256,
    "ve_last_layers": 4,
    "ve_last_dilations": [1, 1, 1, 1],
    # Vocoder (autoencoder decoder -> 44.1 kHz PCM)
    "voc_dim": 512,
    "voc_embed_k": 7,
    "voc_conv_layers": 10,
    "voc_conv_k": 7,
    "voc_conv_inter": 2048,
    "voc_conv_dilations": [1, 2, 4, 1, 2, 4, 1, 1, 1, 1],
    "voc_head1_k": 3,
    "voc_head_hdim": 2048,
    "voices": list(SUPERTONIC3_VOICES),
    "languages": list(SUPERTONIC3_LANGUAGES),
    "expression_tags": list(SUPERTONIC3_EXPR_TAGS),
}


# =========================================================================
# 1. Zero-Dependency ONNX ModelProto Reader (stdlib + NumPy only)
# =========================================================================

def _read_varint(buf: memoryview, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_pb_fields(buf: memoryview):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            v, pos = _read_varint(buf, pos)
            yield field_num, wire_type, v
        elif wire_type == 1:
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            ln, pos = _read_varint(buf, pos)
            yield field_num, wire_type, buf[pos : pos + ln]
            pos += ln
        elif wire_type == 5:
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type} at offset {pos}")


def _parse_packed_i64(buf: memoryview) -> List[int]:
    out: List[int] = []
    pos = 0
    n = len(buf)
    while pos < n:
        v, pos = _read_varint(buf, pos)
        if v >= (1 << 63):
            v -= 1 << 64
        out.append(v)
    return out


def _parse_onnx_tensor_proto(buf: memoryview) -> Tuple[str, int, List[int], Optional[np.ndarray]]:
    dims: List[int] = []
    data_type = 0
    name = ""
    raw_bytes: Optional[bytes] = None
    float_chunks: List[bytes] = []
    i64_vals: List[int] = []
    for f, w, v in _iter_pb_fields(buf):
        if f == 1:
            if w == 0:
                dims.append(v)
            elif w == 2:
                dims.extend(_parse_packed_i64(v))
        elif f == 2 and w == 0:
            data_type = v
        elif f == 8 and w == 2:
            name = bytes(v).decode("utf-8", errors="replace")
        elif f == 9 and w == 2:
            raw_bytes = bytes(v)
        elif f == 4 and w in (2, 5):
            float_chunks.append(bytes(v))
        elif f == 7:
            if w == 0:
                i64_vals.append(v if v < (1 << 63) else v - (1 << 64))
            elif w == 2:
                i64_vals.extend(_parse_packed_i64(v))

    shape = tuple(int(d) for d in dims)
    arr: Optional[np.ndarray] = None
    if raw_bytes is not None:
        if data_type == 1:  # FLOAT
            arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(shape).copy()
        elif data_type == 10:  # FLOAT16
            arr = np.frombuffer(raw_bytes, dtype="<f2").astype(np.float32).reshape(shape).copy()
        elif data_type == 7:  # INT64
            arr = np.frombuffer(raw_bytes, dtype="<i8").reshape(shape).copy()
        elif data_type == 6:  # INT32
            arr = np.frombuffer(raw_bytes, dtype="<i4").reshape(shape).copy()
    elif float_chunks and data_type == 1:
        arr = np.frombuffer(b"".join(float_chunks), dtype="<f4").reshape(shape).copy()
    elif i64_vals and data_type == 7:
        arr = np.array(i64_vals, dtype=np.int64).reshape(shape)
    return name, data_type, dims, arr


def parse_onnx_weights_and_consumers(
    onnx_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, List[Tuple[str, str]]], Dict[str, int]]:
    """
    Parse an ONNX file with zero external packages (`onnx` not needed).
    Returns:
      - `float_weights`: `{initializer_name: np.ndarray(float32)}`
      - `consumers`: `{initializer_name: [(op_type, node_name), ...]}`
      - `op_counts`: `{op_type: count}`
    """
    data = Path(onnx_path).read_bytes()
    mv = memoryview(data)
    graph_buf = None
    for f, w, v in _iter_pb_fields(mv):
        if f == 7 and w == 2:
            graph_buf = v
            break
    if graph_buf is None:
        raise ValueError(f"ONNX file {onnx_path} missing GraphProto")

    float_weights: Dict[str, np.ndarray] = {}
    consumers: Dict[str, List[Tuple[str, str]]] = {}
    op_counts: Dict[str, int] = {}

    for gf, gw, gv in _iter_pb_fields(graph_buf):
        if gf == 1 and gw == 2:  # NodeProto
            n_inputs: List[str] = []
            n_name = ""
            n_op = ""
            for nf, nw, nv in _iter_pb_fields(gv):
                if nf == 1 and nw == 2:
                    n_inputs.append(bytes(nv).decode("utf-8", errors="replace"))
                elif nf == 3 and nw == 2:
                    n_name = bytes(nv).decode("utf-8", errors="replace")
                elif nf == 4 and nw == 2:
                    n_op = bytes(nv).decode("utf-8", errors="replace")
            op_counts[n_op] = op_counts.get(n_op, 0) + 1
            for inp in n_inputs:
                consumers.setdefault(inp, []).append((n_op, n_name))
        elif gf == 5 and gw == 2:  # TensorProto initializer
            tname, dt, _dims, arr = _parse_onnx_tensor_proto(gv)
            if dt in (1, 10) and arr is not None:
                float_weights[tname] = np.ascontiguousarray(arr, dtype=np.float32)

    return float_weights, consumers, op_counts


# =========================================================================
# 2. Exact Canonical Tensor Mapping for Real Supertonic-3 ONNX Graphs
# =========================================================================

def _squeeze_conv1x1(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.ascontiguousarray(arr[:, :, 0], dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _squeeze_dwconv(arr: np.ndarray) -> np.ndarray:
    # [C, 1, K] -> [C, K]
    if arr.ndim == 3 and arr.shape[1] == 1:
        return np.ascontiguousarray(arr[:, 0, :], dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _squeeze_1d(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float32)


def _squeeze_2d_lead1(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3 and arr.shape[0] == 1:
        return np.ascontiguousarray(arr[0], dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _transpose_matmul_w(arr: np.ndarray) -> np.ndarray:
    # ONNX MatMul(X, W) uses W:[K, N]; Harmony linear/GEMM uses W:[N, K]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D MatMul weight, got {arr.shape}")
    return np.ascontiguousarray(arr.T, dtype=np.float32)


def _conv_oik_to_oki_2d(arr: np.ndarray) -> np.ndarray:
    # Dense Conv1d weight [C_out, C_in, K] -> [C_out, K * C_in] for im2col GEMM
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D Conv1d weight, got {arr.shape}")
    o, ic, k = arr.shape
    return np.ascontiguousarray(np.transpose(arr, (0, 2, 1)).reshape(o, k * ic), dtype=np.float32)


def _map_convnext_suffix(prefix: str, rest: str, arr: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
    if rest == "gamma":
        return f"{prefix}.gamma", _squeeze_1d(arr)
    if rest in ("dwconv.weight", "dwconv.net.weight"):
        return f"{prefix}.dw.w", _squeeze_dwconv(arr)
    if rest in ("dwconv.bias", "dwconv.net.bias"):
        return f"{prefix}.dw.b", _squeeze_1d(arr)
    if rest == "norm.norm.weight":
        return f"{prefix}.norm.w", _squeeze_1d(arr)
    if rest == "norm.norm.bias":
        return f"{prefix}.norm.b", _squeeze_1d(arr)
    if rest == "pwconv1.weight":
        return f"{prefix}.pw1.w", _squeeze_conv1x1(arr)
    if rest == "pwconv1.bias":
        return f"{prefix}.pw1.b", _squeeze_1d(arr)
    if rest == "pwconv2.weight":
        return f"{prefix}.pw2.w", _squeeze_conv1x1(arr)
    if rest == "pwconv2.bias":
        return f"{prefix}.pw2.b", _squeeze_1d(arr)
    return None


def _map_rel_attn_encoder(prefix: str, rest: str, arr: np.ndarray) -> Optional[Tuple[str, np.ndarray]]:
    m = re.match(r"^attn_layers\.(\d+)\.(.+)$", rest)
    if m:
        li, sub = m.group(1), m.group(2)
        if sub == "emb_rel_k":
            return f"{prefix}.{li}.rel_k", _squeeze_2d_lead1(arr)
        if sub == "emb_rel_v":
            return f"{prefix}.{li}.rel_v", _squeeze_2d_lead1(arr)
        sub_map = {
            "conv_q.weight": ("q.w", _squeeze_conv1x1),
            "conv_q.bias": ("q.b", _squeeze_1d),
            "conv_k.weight": ("k.w", _squeeze_conv1x1),
            "conv_k.bias": ("k.b", _squeeze_1d),
            "conv_v.weight": ("v.w", _squeeze_conv1x1),
            "conv_v.bias": ("v.b", _squeeze_1d),
            "conv_o.weight": ("o.w", _squeeze_conv1x1),
            "conv_o.bias": ("o.b", _squeeze_1d),
        }
        if sub in sub_map:
            cname, fn = sub_map[sub]
            return f"{prefix}.{li}.{cname}", fn(arr)

    m = re.match(r"^norm_layers_([12])\.(\d+)\.norm\.(weight|bias)$", rest)
    if m:
        ni, li, wb = m.group(1), m.group(2), "w" if m.group(3) == "weight" else "b"
        return f"{prefix}.{li}.n{ni}.{wb}", _squeeze_1d(arr)

    m = re.match(r"^ffn_layers\.(\d+)\.conv_([12])\.(weight|bias)$", rest)
    if m:
        li, ci, wb = m.group(1), m.group(2), m.group(3)
        if wb == "weight":
            return f"{prefix}.{li}.ff{ci}.w", _squeeze_conv1x1(arr)
        return f"{prefix}.{li}.ff{ci}.b", _squeeze_1d(arr)
    return None


def extract_supertonic3_onnx_tensors(onnx_dir: Path) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Extract and canonically map 100% of learnable float32 weights from all 4 real
    Supertonic-3 ONNX models in `onnx_dir` into Harmony `Q4AU` (`model_kind = 5`) tensors.
    """
    onnx_dir = Path(onnx_dir)
    mapped: Dict[str, np.ndarray] = {}
    stats: Dict[str, Any] = {}

    def _put(cname: str, arr: np.ndarray) -> None:
        if len(cname.encode("utf-8")) > 63:
            raise ValueError(f"Canonical tensor name > 63 bytes: {cname!r}")
        if cname in mapped:
            raise ValueError(f"Duplicate canonical tensor name: {cname!r}")
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(arr_f32)):
            raise ValueError(f"Non-finite values in tensor {cname!r}")
        mapped[cname] = arr_f32

    # 1) Duration Predictor
    dp_w, dp_cons, dp_ops = parse_onnx_weights_and_consumers(onnx_dir / "duration_predictor.onnx")
    dp_unmapped: List[str] = []
    for k, arr in dp_w.items():
        if k == "tts.dp.sentence_encoder.sentence_token":
            _put("dp.sentence_token", _squeeze_1d(arr))
        elif k == "tts.dp.sentence_encoder.text_embedder.char_embedder.weight":
            _put("dp.char_emb.weight", arr)
        elif k.startswith("tts.dp.sentence_encoder.convnext.convnext."):
            m = re.match(r"^tts\.dp\.sentence_encoder\.convnext\.convnext\.(\d+)\.(.+)$", k)
            res = _map_convnext_suffix(f"dp.conv.{m.group(1)}", m.group(2), arr) if m else None
            if res:
                _put(*res)
            else:
                dp_unmapped.append(k)
        elif k.startswith("tts.dp.sentence_encoder.attn_encoder."):
            res = _map_rel_attn_encoder("dp.attn", k[len("tts.dp.sentence_encoder.attn_encoder.") :], arr)
            if res:
                _put(*res)
            else:
                dp_unmapped.append(k)
        elif k == "tts.dp.sentence_encoder.proj_out.net.weight":
            _put("dp.proj_out.w", _squeeze_conv1x1(arr))
        elif k == "tts.dp.predictor.layers.0.weight":
            _put("dp.pred.fc0.w", arr)
        elif k == "tts.dp.predictor.layers.0.bias":
            _put("dp.pred.fc0.b", _squeeze_1d(arr))
        elif k == "tts.dp.predictor.layers.1.weight":
            _put("dp.pred.fc1.w", arr)
        elif k == "tts.dp.predictor.layers.1.bias":
            _put("dp.pred.fc1.b", _squeeze_1d(arr))
        elif k == "tts.dp.predictor.activation.weight":
            _put("dp.pred.prelu", _squeeze_1d(arr))
        else:
            dp_unmapped.append(k)
    if dp_unmapped:
        raise ValueError(f"Unmapped duration_predictor.onnx weights: {dp_unmapped}")
    stats["duration_predictor"] = {"inits": len(dp_w), "ops": dp_ops}

    # 2) Text Encoder
    te_w, te_cons, te_ops = parse_onnx_weights_and_consumers(onnx_dir / "text_encoder.onnx")
    te_unmapped: List[str] = []
    spte_node_map = {
        "/speech_prompted_text_encoder/attention1/W_query/linear/MatMul": "te.spte.a1.q.w",
        "/speech_prompted_text_encoder/attention1/W_key/linear/MatMul": "te.spte.a1.k.w",
        "/speech_prompted_text_encoder/attention1/W_value/linear/MatMul": "te.spte.a1.v.w",
        "/speech_prompted_text_encoder/attention1/out_fc/linear/MatMul": "te.spte.a1.o.w",
        "/speech_prompted_text_encoder/attention2/W_query/linear/MatMul": "te.spte.a2.q.w",
        "/speech_prompted_text_encoder/attention2/W_key/linear/MatMul": "te.spte.a2.k.w",
        "/speech_prompted_text_encoder/attention2/W_value/linear/MatMul": "te.spte.a2.v.w",
        "/speech_prompted_text_encoder/attention2/out_fc/linear/MatMul": "te.spte.a2.o.w",
    }
    spte_bias_map = {
        "tts.ttl.speech_prompted_text_encoder.attention1.W_query.linear.bias": "te.spte.a1.q.b",
        "tts.ttl.speech_prompted_text_encoder.attention1.W_key.linear.bias": "te.spte.a1.k.b",
        "tts.ttl.speech_prompted_text_encoder.attention1.W_value.linear.bias": "te.spte.a1.v.b",
        "tts.ttl.speech_prompted_text_encoder.attention1.out_fc.linear.bias": "te.spte.a1.o.b",
        "tts.ttl.speech_prompted_text_encoder.attention2.W_query.linear.bias": "te.spte.a2.q.b",
        "tts.ttl.speech_prompted_text_encoder.attention2.W_key.linear.bias": "te.spte.a2.k.b",
        "tts.ttl.speech_prompted_text_encoder.attention2.W_value.linear.bias": "te.spte.a2.v.b",
        "tts.ttl.speech_prompted_text_encoder.attention2.out_fc.linear.bias": "te.spte.a2.o.b",
        "tts.ttl.speech_prompted_text_encoder.norm.norm.weight": "te.spte.norm.w",
        "tts.ttl.speech_prompted_text_encoder.norm.norm.bias": "te.spte.norm.b",
    }
    for k, arr in te_w.items():
        if k == "tts.ttl.text_encoder.text_embedder.char_embedder.weight":
            _put("te.char_emb.weight", arr)
        elif k == "tts.ttl.style_encoder.style_token_layer.style_key":
            _put("te.style_key", _squeeze_2d_lead1(arr))
        elif k in spte_bias_map:
            _put(spte_bias_map[k], _squeeze_1d(arr))
        elif k.startswith("tts.ttl.text_encoder.convnext.convnext."):
            m = re.match(r"^tts\.ttl\.text_encoder\.convnext\.convnext\.(\d+)\.(.+)$", k)
            res = _map_convnext_suffix(f"te.conv.{m.group(1)}", m.group(2), arr) if m else None
            if res:
                _put(*res)
            else:
                te_unmapped.append(k)
        elif k.startswith("tts.ttl.text_encoder.attn_encoder."):
            res = _map_rel_attn_encoder("te.attn", k[len("tts.ttl.text_encoder.attn_encoder.") :], arr)
            if res:
                _put(*res)
            else:
                te_unmapped.append(k)
        else:
            # Resolve anonymous onnx::MatMul_* via consumer node name
            cons = te_cons.get(k, [])
            hit = None
            for _op, nname in cons:
                if nname in spte_node_map:
                    hit = spte_node_map[nname]
                    break
            if hit is not None:
                _put(hit, _transpose_matmul_w(arr))
            else:
                te_unmapped.append(k)
    if te_unmapped:
        raise ValueError(f"Unmapped text_encoder.onnx weights: {te_unmapped}")
    stats["text_encoder"] = {"inits": len(te_w), "ops": te_ops}

    # 3) Vector Estimator
    ve_w, ve_cons, ve_ops = parse_onnx_weights_and_consumers(onnx_dir / "vector_estimator.onnx")
    ve_unmapped: List[str] = []
    ve_ignored_constants = {
        "/vector_estimator/Expand_output_0",  # identical to te.style_key (verified below)
        "/vector_estimator/vector_field/time_encoder/sinusoidal/Constant_2_output_0",
        "/vector_estimator/vector_field/time_encoder/sinusoidal/Constant_3_output_0",
        "vector_estimator.tts.ttl.vector_field.main_blocks.3.attn.theta",
        "/vector_estimator/vector_field/main_blocks.0/convnext.0/act/Constant_output_0",
        "/vector_estimator/vector_field/main_blocks.0/convnext.0/act/Constant_1_output_0",
        "/vector_estimator/vector_field/main_blocks.0/convnext.0/act/Constant_2_output_0",
        "/vector_estimator/vector_field/main_blocks.3/attn/Constant_51_output_0",
        "/vector_estimator/vector_field/main_blocks.3/attn/Constant_54_output_0",
        "/vector_estimator/vector_field/main_blocks.3/attn/Constant_56_output_0",
        "/Constant_3_output_0",
        "/Constant_4_output_0",
    }
    if "/vector_estimator/Expand_output_0" in ve_w and "te.style_key" in mapped:
        sk_diff = float(np.max(np.abs(_squeeze_2d_lead1(ve_w["/vector_estimator/Expand_output_0"]) - mapped["te.style_key"])))
        if sk_diff > 1e-6:
            raise ValueError(f"style_key mismatch between text_encoder and vector_estimator: {sk_diff}")

    for k, arr in ve_w.items():
        if k in ve_ignored_constants:
            continue
        if k == "vector_estimator.tts.ttl.vector_field.proj_in.net.weight":
            _put("ve.proj_in.w", _squeeze_conv1x1(arr))
        elif k == "vector_estimator.tts.ttl.vector_field.proj_out.net.weight":
            _put("ve.proj_out.w", _squeeze_conv1x1(arr))
        elif k == "vector_estimator.tts.ttl.uncond_masker.text_special_token":
            _put("ve.uncond.text", _squeeze_1d(arr))
        elif k == "vector_estimator.tts.ttl.uncond_masker.style_key_special_token":
            _put("ve.uncond.skey", _squeeze_2d_lead1(arr))
        elif k == "vector_estimator.tts.ttl.uncond_masker.style_value_special_token":
            _put("ve.uncond.sval", _squeeze_2d_lead1(arr))
        elif k == "vector_estimator.tts.ttl.vector_field.time_encoder.mlp.0.linear.weight":
            _put("ve.time.fc0.w", arr)
        elif k == "vector_estimator.tts.ttl.vector_field.time_encoder.mlp.0.linear.bias":
            _put("ve.time.fc0.b", _squeeze_1d(arr))
        elif k == "vector_estimator.tts.ttl.vector_field.time_encoder.mlp.2.linear.weight":
            _put("ve.time.fc2.w", arr)
        elif k == "vector_estimator.tts.ttl.vector_field.time_encoder.mlp.2.linear.bias":
            _put("ve.time.fc2.b", _squeeze_1d(arr))
        elif k.startswith("vector_estimator.tts.ttl.vector_field.last_convnext.convnext."):
            m = re.match(r"^vector_estimator\.tts\.ttl\.vector_field\.last_convnext\.convnext\.(\d+)\.(.+)$", k)
            res = _map_convnext_suffix(f"ve.last.{m.group(1)}", m.group(2), arr) if m else None
            if res:
                _put(*res)
            else:
                ve_unmapped.append(k)
        elif k.startswith("vector_estimator.tts.ttl.vector_field.main_blocks."):
            m = re.match(r"^vector_estimator\.tts\.ttl\.vector_field\.main_blocks\.(\d+)\.(.+)$", k)
            if not m:
                ve_unmapped.append(k)
                continue
            mb_idx = int(m.group(1))
            rest = m.group(2)
            blk = mb_idx // 6
            slot = mb_idx % 6
            if slot == 0:
                mc = re.match(r"^convnext\.(\d+)\.(.+)$", rest)
                res = _map_convnext_suffix(f"ve.b{blk}.c0.{mc.group(1)}", mc.group(2), arr) if mc else None
                if res:
                    _put(*res)
                else:
                    ve_unmapped.append(k)
            elif slot == 1 and rest == "linear.linear.bias":
                _put(f"ve.b{blk}.time.b", _squeeze_1d(arr))
            elif slot == 2 and rest.startswith("convnext.0."):
                res = _map_convnext_suffix(f"ve.b{blk}.c1", rest[len("convnext.0.") :], arr)
                if res:
                    _put(*res)
                else:
                    ve_unmapped.append(k)
            elif slot == 3:
                tmap = {
                    "attn.W_query.linear.bias": "q.b",
                    "attn.W_key.linear.bias": "k.b",
                    "attn.W_value.linear.bias": "v.b",
                    "attn.out_fc.linear.bias": "o.b",
                    "norm.norm.weight": "norm.w",
                    "norm.norm.bias": "norm.b",
                }
                if rest in tmap:
                    _put(f"ve.b{blk}.tattn.{tmap[rest]}", _squeeze_1d(arr))
                else:
                    ve_unmapped.append(k)
            elif slot == 4 and rest.startswith("convnext.0."):
                res = _map_convnext_suffix(f"ve.b{blk}.c2", rest[len("convnext.0.") :], arr)
                if res:
                    _put(*res)
                else:
                    ve_unmapped.append(k)
            elif slot == 5:
                smap = {
                    "attention.W_query.linear.bias": "q.b",
                    "attention.W_key.linear.bias": "k.b",
                    "attention.W_value.linear.bias": "v.b",
                    "attention.out_fc.linear.bias": "o.b",
                    "norm.norm.weight": "norm.w",
                    "norm.norm.bias": "norm.b",
                }
                if rest in smap:
                    _put(f"ve.b{blk}.sattn.{smap[rest]}", _squeeze_1d(arr))
                else:
                    ve_unmapped.append(k)
            else:
                ve_unmapped.append(k)
        else:
            # Resolve anonymous onnx::MatMul_* via consumer node name
            cons = ve_cons.get(k, [])
            hit_name = None
            for op, nname in cons:
                if op != "MatMul":
                    continue
                mm = re.match(r"^/vector_estimator/vector_field/main_blocks\.(\d+)/(.+)/MatMul$", nname)
                if not mm:
                    continue
                mb_idx = int(mm.group(1))
                sub = mm.group(2)
                blk = mb_idx // 6
                slot = mb_idx % 6
                if slot == 1 and sub == "linear/linear":
                    hit_name = f"ve.b{blk}.time.w"
                elif slot == 3:
                    wmap = {
                        "attn/W_query/linear": "q.w",
                        "attn/W_key/linear": "k.w",
                        "attn/W_value/linear": "v.w",
                        "attn/out_fc/linear": "o.w",
                    }
                    if sub in wmap:
                        hit_name = f"ve.b{blk}.tattn.{wmap[sub]}"
                elif slot == 5:
                    wmap = {
                        "attention/W_query/linear": "q.w",
                        "attention/W_key/linear": "k.w",
                        "attention/W_value/linear": "v.w",
                        "attention/out_fc/linear": "o.w",
                    }
                    if sub in wmap:
                        hit_name = f"ve.b{blk}.sattn.{wmap[sub]}"
                if hit_name is not None:
                    break
            if hit_name is not None:
                _put(hit_name, _transpose_matmul_w(arr))
            else:
                ve_unmapped.append(k)
    if ve_unmapped:
        raise ValueError(f"Unmapped vector_estimator.onnx weights: {ve_unmapped}")
    stats["vector_estimator"] = {"inits": len(ve_w), "ops": ve_ops}

    # 4) Vocoder (Autoencoder Decoder)
    voc_w, voc_cons, voc_ops = parse_onnx_weights_and_consumers(onnx_dir / "vocoder.onnx")
    voc_unmapped: List[str] = []
    for k, arr in voc_w.items():
        if k == "tts.ttl.normalizer.scale":
            continue  # captured in metadata JSON (0.25)
        if k == "tts.ae.latent_mean":
            _put("voc.latent_mean", _squeeze_1d(arr))
        elif k == "tts.ae.latent_std":
            _put("voc.latent_std", _squeeze_1d(arr))
        elif k.startswith("tts.ae.decoder.convnext."):
            m = re.match(r"^tts\.ae\.decoder\.convnext\.(\d+)\.(.+)$", k)
            res = _map_convnext_suffix(f"voc.conv.{m.group(1)}", m.group(2), arr) if m else None
            if res:
                _put(*res)
            else:
                voc_unmapped.append(k)
        elif k == "tts.ae.decoder.final_norm.norm.weight":
            _put("voc.bn.w", _squeeze_1d(arr))
        elif k == "tts.ae.decoder.final_norm.norm.bias":
            _put("voc.bn.b", _squeeze_1d(arr))
        elif k == "tts.ae.decoder.final_norm.norm.running_mean":
            _put("voc.bn.mean", _squeeze_1d(arr))
        elif k == "tts.ae.decoder.final_norm.norm.running_var":
            _put("voc.bn.var", _squeeze_1d(arr))
        elif k == "tts.ae.decoder.head.layer1.net.weight":
            _put("voc.head1.w", _conv_oik_to_oki_2d(arr))
        elif k == "tts.ae.decoder.head.layer1.net.bias":
            _put("voc.head1.b", _squeeze_1d(arr))
        elif k == "tts.ae.decoder.head.layer2.weight":
            _put("voc.head2.w", _squeeze_conv1x1(arr))
        else:
            cons = voc_cons.get(k, [])
            hit_done = False
            for op, nname in cons:
                if op == "Conv" and nname == "/decoder/embed/net/Conv":
                    if arr.ndim == 3:
                        _put("voc.embed.w", _conv_oik_to_oki_2d(arr))
                    else:
                        _put("voc.embed.b", _squeeze_1d(arr))
                    hit_done = True
                    break
                if op == "PRelu" and nname == "/decoder/head/act/PRelu":
                    _put("voc.head_prelu", _squeeze_1d(arr))
                    hit_done = True
                    break
            if not hit_done:
                voc_unmapped.append(k)
    if voc_unmapped:
        raise ValueError(f"Unmapped vocoder.onnx weights: {voc_unmapped}")
    stats["vocoder"] = {"inits": len(voc_w), "ops": voc_ops}

    return mapped, stats


def select_supertonic3_qtype(canon_name: str, shape: Sequence[int], profile: str) -> int:
    """
    Choose canonical `Q4AU` qtype per Supertonic-3 tensor.
    - Always keep 1D biases/norms/gammas/BN, depthwise conv kernels (`.dw.w`),
      relative position tables (`.rel_k`, `.rel_v`), style keys/values/tokens,
      and tiny vocoder embed (`voc.embed.w`) in `F32` for exact acoustic fidelity.
    - Quantize large 2D linear / pointwise / embedding / `voc.head1.w` / `voc.head2.w`
      weights according to `profile` (`q8_0`, `f16`, `f32`).
    """
    if profile == "f32":
        return qio.QT_F32
    if len(shape) != 2:
        return qio.QT_F32
    if canon_name.endswith((".dw.w", ".rel_k", ".rel_v", ".ttl", ".dp")):
        return qio.QT_F32
    if canon_name in (
        "te.style_key",
        "ve.uncond.skey",
        "ve.uncond.sval",
        "voc.embed.w",
    ):
        return qio.QT_F32
    if canon_name.startswith("style."):
        return qio.QT_F32
    if profile == "f16":
        return qio.QT_F16
    if profile == "q8_0":
        return qio.QT_Q8_0_G32
    raise ValueError(f"Unsupported Supertonic-3 quant profile: {profile!r}")


# =========================================================================
# 3. Text Normalization & Binary Unicode Indexer (Matches supertonic/core.py)
# =========================================================================

_EMOJI_RE = re.compile(
    "[\U0001f600-\U0001f64f"
    "\U0001f300-\U0001f5ff"
    "\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f"
    "\U0001f780-\U0001f7ff"
    "\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff"
    "\U0001fa00-\U0001fa6f"
    "\U0001fa70-\U0001faff"
    "\u2600-\u26ff"
    "\u2700-\u27bf"
    "\U0001f1e6-\U0001f1ff]+",
    flags=re.UNICODE,
)

_SYMBOL_REPL: Tuple[Tuple[str, str], ...] = (
    ("\u2013", "-"),
    ("\u2011", "-"),
    ("\u2014", "-"),
    ("_", " "),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("`", "'"),
    ("[", " "),
    ("]", " "),
    ("|", " "),
    ("/", " "),
    ("#", " "),
    ("\u2192", " "),
    ("\u2190", " "),
)

_SPECIAL_STRIP_RE = re.compile(r"[♥☆♡©\\]")
_PUNCT_SPACE_RE: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\s+,"), ","),
    (re.compile(r"\s+\."), "."),
    (re.compile(r"\s+!"), "!"),
    (re.compile(r"\s+\?"), "?"),
    (re.compile(r"\s+;"), ";"),
    (re.compile(r"\s+:"), ":"),
    (re.compile(r"\s+'"), "'"),
)
_DUP_QUOTES_RE = re.compile(r'(["\'`])\1+')
_WS_RE = re.compile(r"\s+")
_END_PUNCT_RE = re.compile(r"[.!?;:,'\"')\]}…。」』】〉》›»]$")


def preprocess_supertonic3_text(text: str, lang: Optional[str] = "na") -> str:
    """Verbatim Supertonic-3 text normalizer preserving Arabic/Tashkeel & 10 `<tag>` expressions."""
    s = unicode_normalize("NFKD", text)
    s = _EMOJI_RE.sub("", s)
    for old, new in _SYMBOL_REPL:
        s = s.replace(old, new)
    s = _SPECIAL_STRIP_RE.sub("", s)
    for old, new in (("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")):
        s = s.replace(old, new)
    s = _WS_RE.sub(" ", s)
    for pat, repl in _PUNCT_SPACE_RE:
        s = pat.sub(repl, s)
    s = _DUP_QUOTES_RE.sub(r"\1", s)
    s = _WS_RE.sub(" ", s).strip()
    if not s or not _END_PUNCT_RE.search(s):
        s += "."
    if lang is not None:
        if lang not in SUPERTONIC3_AVAILABLE_LANGS:
            raise ValueError(f"Unsupported Supertonic-3 language {lang!r}")
        s = f"<{lang}>{s}</{lang}>"
    return s


def encode_unicode_indexer_bin(indexer_list: Sequence[int]) -> bytes:
    if len(indexer_list) != 65536:
        raise ValueError(f"unicode_indexer must have 65536 entries, got {len(indexer_list)}")
    arr = np.array(indexer_list, dtype="<i2")
    return arr.tobytes()


def decode_unicode_indexer_bin(blob: bytes) -> np.ndarray:
    if len(blob) != 65536 * 2:
        raise ValueError(f"Invalid binary unicode_indexer size: {len(blob)} != 131072")
    return np.frombuffer(blob, dtype="<i2").copy()


def build_mini_unicode_indexer(vocab_size: int = 256) -> List[int]:
    """Deterministic BMP unicode indexer covering ASCII, `<tag>`, Arabic + Tashkeel, Latin."""
    idx = [-1] * 65536
    chars: List[int] = [0x0020]
    # Printable ASCII 0x21..0x7E (includes '<', '>', digits, A-Z, a-z, punctuation)
    chars.extend(range(0x21, 0x7F))
    # Arabic punctuation + letters + Tashkeel diacritics (U+060C..U+0652)
    chars.extend([0x060C, 0x061B, 0x061F])
    chars.extend(range(0x0621, 0x063B))
    chars.extend(range(0x0640, 0x0656))
    chars.append(0x0670)
    # Combining marks used by NFKD (umlaut, acute, grave, breve, etc.)
    chars.extend(range(0x0300, 0x0310))
    next_id = 0
    for cp in chars:
        if next_id >= vocab_size:
            break
        if idx[cp] == -1:
            idx[cp] = next_id
            next_id += 1
    return idx


def encode_text_ids(text: str, indexer: np.ndarray, lang: Optional[str] = "na") -> np.ndarray:
    norm = preprocess_supertonic3_text(text, lang=lang)
    ids: List[int] = []
    for ch in norm:
        cp = ord(ch)
        if 0 <= cp < len(indexer):
            v = int(indexer[cp])
            if v >= 0:
                ids.append(v)
    if not ids:
        # Fallback to period or id 0
        fallback = int(indexer[ord(".")]) if int(indexer[ord(".")]) >= 0 else 0
        ids.append(fallback)
    return np.array(ids, dtype=np.int64)


# =========================================================================
# 4. Strict `Q4AU` (`model_kind = 5`) Verifier & Synthetic-Mini Generator
# =========================================================================

def read_and_verify_supertonic3_q4aud(
    path: Path,
    *,
    verify_sha256: bool = True,
) -> Tuple[qio.Q4AudHeader, Dict[str, Any], np.ndarray, Dict[str, qio.Q4AudTensorSpec]]:
    """Strictly validate a `Q4AU` v1 Supertonic-3 (`model_kind = 5`) pack."""
    raw = Path(path).read_bytes()
    if len(raw) < qio.Q4_AUD_HEADER_BYTES:
        raise ValueError(f"Q4AU file too small: {len(raw)} B")
    unp = qio.HEADER_STRUCT.unpack_from(raw, 0)
    if unp[0] != qio.Q4_AUD_MAGIC:
        raise ValueError(f"Bad Q4AU magic: {unp[0]!r}")
    hdr = qio.Q4AudHeader(
        version=unp[1],
        model_kind=unp[2],
        flags=unp[3],
        n_tensors=unp[4],
        sample_rate=unp[5],
        n_mel_bins=unp[6],
        n_fft=unp[7],
        hop_length=unp[8],
        meta_json_off=unp[10],
        meta_json_len=unp[11],
        vocab_off=unp[12],
        vocab_len=unp[13],
        tensor_table_off=unp[14],
        sha256=unp[15],
    )
    if hdr.version != qio.Q4_AUD_VERSION:
        raise ValueError(f"Unsupported Q4AU version {hdr.version}")
    if hdr.model_kind != MODEL_KIND_SUPERTONIC3:
        raise ValueError(f"Expected model_kind={MODEL_KIND_SUPERTONIC3}, got {hdr.model_kind}")
    if unp[9] != 0:
        raise ValueError(f"Non-zero reserved0={unp[9]}")

    if verify_sha256:
        if (hdr.flags & qio.FLAG_HAS_SHA256) == 0 or hdr.sha256 == b"\x00" * 32:
            raise ValueError("Missing mandatory SHA-256 flag/digest")
        got = hashlib.sha256(raw[qio.Q4_AUD_HEADER_BYTES :]).digest()
        if got != hdr.sha256:
            raise ValueError("SHA-256 payload mismatch")

    if hdr.meta_json_len == 0 or hdr.meta_json_off < qio.Q4_AUD_HEADER_BYTES or hdr.meta_json_off + hdr.meta_json_len > len(raw):
        raise ValueError("meta_json missing or out of bounds")
    meta = json.loads(raw[hdr.meta_json_off : hdr.meta_json_off + hdr.meta_json_len].decode("utf-8"))
    if meta.get("license") != SUPERTONIC3_LICENSE or not meta.get("open_rail_m_notice"):
        raise ValueError("Missing mandatory BigScience Open RAIL-M license/notice metadata")

    if hdr.vocab_len != 65536 * 2 or hdr.vocab_off < qio.Q4_AUD_HEADER_BYTES or hdr.vocab_off + hdr.vocab_len > len(raw):
        raise ValueError("unicode_indexer vocab blob missing or invalid size")
    indexer = decode_unicode_indexer_bin(raw[hdr.vocab_off : hdr.vocab_off + hdr.vocab_len])

    tbl_end = hdr.tensor_table_off + hdr.n_tensors * qio.Q4_AUD_TENSOR_ENTRY_BYTES
    if hdr.n_tensors == 0 or hdr.tensor_table_off < qio.Q4_AUD_HEADER_BYTES or tbl_end > len(raw):
        raise ValueError("Tensor table out of bounds")

    specs: Dict[str, qio.Q4AudTensorSpec] = {}
    for i in range(hdr.n_tensors):
        ent = qio.TENSOR_STRUCT.unpack_from(raw, hdr.tensor_table_off + i * qio.Q4_AUD_TENSOR_ENTRY_BYTES)
        name = ent[0].split(b"\x00", 1)[0].decode("utf-8")
        qt, n_dims = int(ent[1]), int(ent[2])
        if not (1 <= n_dims <= 4):
            raise ValueError(f"Tensor {name!r} invalid n_dims={n_dims}")
        if name in specs:
            raise ValueError(f"Duplicate tensor {name!r}")
        dims = tuple(int(ent[3 + j]) for j in range(n_dims))
        data_off, byte_size = int(ent[7]), int(ent[8])
        if data_off < qio.Q4_AUD_HEADER_BYTES or data_off % qio.Q4_AUD_DATA_ALIGN != 0:
            raise ValueError(f"Tensor {name!r} misaligned offset {data_off}")
        exp_b = qio.expected_tensor_bytes(qt, dims)
        if byte_size != exp_b or data_off + byte_size > len(raw):
            raise ValueError(f"Tensor {name!r} bounds mismatch ({byte_size} vs {exp_b})")
        specs[name] = qio.Q4AudTensorSpec(
            name=name, qtype=qt, shape=dims, data_off=data_off, byte_size=byte_size
        )

    # Pairwise non-overlapping span verification across header, metadata, vocab, table & payloads
    spans = [
        (0, qio.Q4_AUD_HEADER_BYTES, "header"),
        (hdr.meta_json_off, hdr.meta_json_off + hdr.meta_json_len, "meta_json"),
        (hdr.vocab_off, hdr.vocab_off + hdr.vocab_len, "vocab"),
        (hdr.tensor_table_off, tbl_end, "tensor_table"),
    ]
    for name, sp in specs.items():
        spans.append((sp.data_off, sp.data_off + sp.byte_size, name))
    spans.sort(key=lambda s: (s[0], s[1]))
    for idx in range(1, len(spans)):
        if spans[idx - 1][1] > spans[idx][0]:
            raise ValueError(
                f"Overlapping Q4AU container spans: {spans[idx - 1][2]} "
                f"[{spans[idx - 1][0]}, {spans[idx - 1][1]}) overlaps "
                f"{spans[idx][2]} [{spans[idx][0]}, {spans[idx][1]})"
            )
    return hdr, meta, indexer, specs


def _make_convnext_tensors(
    rng: np.random.Generator,
    prefix: str,
    dim: int,
    inter: int,
    k: int,
    scale: float = 0.08,
) -> Dict[str, np.ndarray]:
    return {
        f"{prefix}.gamma": rng.uniform(0.05, 0.25, size=(dim,)).astype(np.float32),
        f"{prefix}.dw.w": (rng.standard_normal((dim, k)) * scale).astype(np.float32),
        f"{prefix}.dw.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.norm.w": rng.uniform(0.9, 1.1, size=(dim,)).astype(np.float32),
        f"{prefix}.norm.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.pw1.w": (rng.standard_normal((inter, dim)) * scale).astype(np.float32),
        f"{prefix}.pw1.b": (rng.standard_normal((inter,)) * 0.01).astype(np.float32),
        f"{prefix}.pw2.w": (rng.standard_normal((dim, inter)) * scale).astype(np.float32),
        f"{prefix}.pw2.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
    }


def _make_rel_attn_tensors(
    rng: np.random.Generator,
    prefix: str,
    dim: int,
    heads: int,
    ffn: int,
    rel_window: int,
    scale: float = 0.08,
) -> Dict[str, np.ndarray]:
    dh = dim // heads
    return {
        f"{prefix}.rel_k": (rng.standard_normal((2 * rel_window + 1, dh)) * scale).astype(np.float32),
        f"{prefix}.rel_v": (rng.standard_normal((2 * rel_window + 1, dh)) * scale).astype(np.float32),
        f"{prefix}.q.w": (rng.standard_normal((dim, dim)) * scale).astype(np.float32),
        f"{prefix}.q.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.k.w": (rng.standard_normal((dim, dim)) * scale).astype(np.float32),
        f"{prefix}.k.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.v.w": (rng.standard_normal((dim, dim)) * scale).astype(np.float32),
        f"{prefix}.v.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.o.w": (rng.standard_normal((dim, dim)) * scale).astype(np.float32),
        f"{prefix}.o.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.n1.w": rng.uniform(0.9, 1.1, size=(dim,)).astype(np.float32),
        f"{prefix}.n1.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.ff1.w": (rng.standard_normal((ffn, dim)) * scale).astype(np.float32),
        f"{prefix}.ff1.b": (rng.standard_normal((ffn,)) * 0.01).astype(np.float32),
        f"{prefix}.ff2.w": (rng.standard_normal((dim, ffn)) * scale).astype(np.float32),
        f"{prefix}.ff2.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
        f"{prefix}.n2.w": rng.uniform(0.9, 1.1, size=(dim,)).astype(np.float32),
        f"{prefix}.n2.b": (rng.standard_normal((dim,)) * 0.01).astype(np.float32),
    }


def generate_synthetic_mini_supertonic3(
    out_path: Path,
    *,
    profile: str = "q8_0",
    seed: int = 20261225,
) -> Dict[str, Any]:
    """
    Generate a small, architecturally 100%-faithful Supertonic-3 `Q4AU` (`model_kind = 5`)
    pack covering every layer family (DP, TextEnc+SPTE, 2-block CFG VectorEstimator with
    length-normalized RoPE + Style CrossAttn, 2-layer Causal ConvNeXt Vocoder + BN + PRelu,
    10 preset voices `M1..M5`/`F1..F5`, 31+1 languages, 10 expression tags, Open RAIL-M NOTICE).
    """
    rng = np.random.default_rng(seed)
    meta = dict(DEFAULT_ST3_META)
    meta.update({
        "model_id": "supertone-oss-archive/supertonic-3-synthetic-mini",
        "sample_rate": 44100,
        "base_chunk_size": 32,
        "chunk_compress_factor": 2,
        "latent_dim": 8,
        "normalizer_scale": 0.25,
        "cfg_scale": 3.0,
        "default_steps": 3,
        "default_speed": 1.05,
        "vocab_size": 256,
        "n_style_ttl": 4,
        "style_ttl_dim": 32,
        "n_style_dp": 2,
        "style_dp_dim": 8,
        "dp_dim": 16,
        "dp_conv_layers": 2,
        "dp_conv_k": 5,
        "dp_conv_inter": 32,
        "dp_conv_dilations": [1, 1],
        "dp_attn_layers": 1,
        "dp_attn_heads": 2,
        "dp_attn_ffn": 32,
        "dp_attn_rel_window": 4,
        "dp_pred_hdim": 32,
        "te_dim": 32,
        "te_conv_layers": 2,
        "te_conv_k": 5,
        "te_conv_inter": 64,
        "te_conv_dilations": [1, 2],
        "te_attn_layers": 2,
        "te_attn_heads": 2,
        "te_attn_ffn": 64,
        "te_attn_rel_window": 4,
        "te_spte_heads": 2,
        "te_spte_units": 32,
        "ve_dim": 32,
        "ve_time_dim": 16,
        "ve_time_hdim": 32,
        "ve_n_blocks": 2,
        "ve_c0_layers": 2,
        "ve_c0_dilations": [1, 2],
        "ve_conv_k": 5,
        "ve_conv_inter": 64,
        "ve_tattn_heads": 2,
        "ve_tattn_units": 32,
        "ve_tattn_rotary_base": 10000.0,
        "ve_tattn_rotary_scale": 10.0,
        "ve_sattn_heads": 2,
        "ve_sattn_units": 32,
        "ve_last_layers": 2,
        "ve_last_dilations": [1, 1],
        "voc_dim": 32,
        "voc_embed_k": 7,
        "voc_conv_layers": 2,
        "voc_conv_k": 7,
        "voc_conv_inter": 64,
        "voc_conv_dilations": [1, 2],
        "voc_head1_k": 3,
        "voc_head_hdim": 64,
        "quant_profile": profile,
    })

    w: Dict[str, np.ndarray] = {}
    V = meta["vocab_size"]
    dp_d = meta["dp_dim"]
    te_d = meta["te_dim"]
    ve_d = meta["ve_dim"]
    voc_d = meta["voc_dim"]
    c_lat = meta["latent_dim"] * meta["chunk_compress_factor"]
    n_st = meta["n_style_ttl"]
    st_d = meta["style_ttl_dim"]
    dp_st_flat = meta["n_style_dp"] * meta["style_dp_dim"]

    # Duration predictor (bias calibrated so exp(log_dur) ~ 0.04s => ~28 latent frames for fast tests!)
    w["dp.sentence_token"] = (rng.standard_normal((dp_d,)) * 0.1).astype(np.float32)
    w["dp.char_emb.weight"] = (rng.standard_normal((V, dp_d)) * 0.1).astype(np.float32)
    for i in range(meta["dp_conv_layers"]):
        w.update(_make_convnext_tensors(rng, f"dp.conv.{i}", dp_d, meta["dp_conv_inter"], meta["dp_conv_k"]))
    for i in range(meta["dp_attn_layers"]):
        w.update(_make_rel_attn_tensors(rng, f"dp.attn.{i}", dp_d, meta["dp_attn_heads"], meta["dp_attn_ffn"], meta["dp_attn_rel_window"]))
    w["dp.proj_out.w"] = (rng.standard_normal((dp_d, dp_d)) * 0.08).astype(np.float32)
    w["dp.pred.fc0.w"] = (rng.standard_normal((meta["dp_pred_hdim"], dp_d + dp_st_flat)) * 0.05).astype(np.float32)
    w["dp.pred.fc0.b"] = (rng.standard_normal((meta["dp_pred_hdim"],)) * 0.02).astype(np.float32)
    w["dp.pred.prelu"] = np.array([0.21], dtype=np.float32)
    w["dp.pred.fc1.w"] = (rng.standard_normal((1, meta["dp_pred_hdim"])) * 0.04).astype(np.float32)
    w["dp.pred.fc1.b"] = np.array([-3.2], dtype=np.float32)  # exp(-3.2) ~= 0.041 s (~1800 samples @ 44.1 kHz)

    # Text encoder
    w["te.char_emb.weight"] = (rng.standard_normal((V, te_d)) * 0.1).astype(np.float32)
    for i in range(meta["te_conv_layers"]):
        w.update(_make_convnext_tensors(rng, f"te.conv.{i}", te_d, meta["te_conv_inter"], meta["te_conv_k"]))
    for i in range(meta["te_attn_layers"]):
        w.update(_make_rel_attn_tensors(rng, f"te.attn.{i}", te_d, meta["te_attn_heads"], meta["te_attn_ffn"], meta["te_attn_rel_window"]))
    w["te.style_key"] = (rng.standard_normal((n_st, st_d)) * 0.1).astype(np.float32)
    for ai in (1, 2):
        for p in ("q", "k", "v", "o"):
            w[f"te.spte.a{ai}.{p}.w"] = (rng.standard_normal((te_d, te_d)) * 0.08).astype(np.float32)
            w[f"te.spte.a{ai}.{p}.b"] = (rng.standard_normal((te_d,)) * 0.01).astype(np.float32)
    w["te.spte.norm.w"] = rng.uniform(0.9, 1.1, size=(te_d,)).astype(np.float32)
    w["te.spte.norm.b"] = (rng.standard_normal((te_d,)) * 0.01).astype(np.float32)

    # Vector estimator
    w["ve.uncond.text"] = (rng.standard_normal((te_d,)) * 0.1).astype(np.float32)
    w["ve.uncond.skey"] = (rng.standard_normal((n_st, st_d)) * 0.1).astype(np.float32)
    w["ve.uncond.sval"] = (rng.standard_normal((n_st, st_d)) * 0.1).astype(np.float32)
    w["ve.proj_in.w"] = (rng.standard_normal((ve_d, c_lat)) * 0.08).astype(np.float32)
    w["ve.time.fc0.w"] = (rng.standard_normal((meta["ve_time_hdim"], meta["ve_time_dim"])) * 0.08).astype(np.float32)
    w["ve.time.fc0.b"] = (rng.standard_normal((meta["ve_time_hdim"],)) * 0.01).astype(np.float32)
    w["ve.time.fc2.w"] = (rng.standard_normal((meta["ve_time_dim"], meta["ve_time_hdim"])) * 0.08).astype(np.float32)
    w["ve.time.fc2.b"] = (rng.standard_normal((meta["ve_time_dim"],)) * 0.01).astype(np.float32)

    tu = meta["ve_tattn_units"]
    su = meta["ve_sattn_units"]
    for b in range(meta["ve_n_blocks"]):
        for ci in range(meta["ve_c0_layers"]):
            w.update(_make_convnext_tensors(rng, f"ve.b{b}.c0.{ci}", ve_d, meta["ve_conv_inter"], meta["ve_conv_k"]))
        w[f"ve.b{b}.time.w"] = (rng.standard_normal((ve_d, meta["ve_time_dim"])) * 0.08).astype(np.float32)
        w[f"ve.b{b}.time.b"] = (rng.standard_normal((ve_d,)) * 0.01).astype(np.float32)
        w.update(_make_convnext_tensors(rng, f"ve.b{b}.c1", ve_d, meta["ve_conv_inter"], meta["ve_conv_k"]))
        w[f"ve.b{b}.tattn.q.w"] = (rng.standard_normal((tu, ve_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.tattn.q.b"] = (rng.standard_normal((tu,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.tattn.k.w"] = (rng.standard_normal((tu, te_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.tattn.k.b"] = (rng.standard_normal((tu,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.tattn.v.w"] = (rng.standard_normal((tu, te_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.tattn.v.b"] = (rng.standard_normal((tu,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.tattn.o.w"] = (rng.standard_normal((ve_d, tu)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.tattn.o.b"] = (rng.standard_normal((ve_d,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.tattn.norm.w"] = rng.uniform(0.9, 1.1, size=(ve_d,)).astype(np.float32)
        w[f"ve.b{b}.tattn.norm.b"] = (rng.standard_normal((ve_d,)) * 0.01).astype(np.float32)
        w.update(_make_convnext_tensors(rng, f"ve.b{b}.c2", ve_d, meta["ve_conv_inter"], meta["ve_conv_k"]))
        w[f"ve.b{b}.sattn.q.w"] = (rng.standard_normal((su, ve_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.sattn.q.b"] = (rng.standard_normal((su,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.sattn.k.w"] = (rng.standard_normal((su, st_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.sattn.k.b"] = (rng.standard_normal((su,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.sattn.v.w"] = (rng.standard_normal((su, st_d)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.sattn.v.b"] = (rng.standard_normal((su,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.sattn.o.w"] = (rng.standard_normal((ve_d, su)) * 0.08).astype(np.float32)
        w[f"ve.b{b}.sattn.o.b"] = (rng.standard_normal((ve_d,)) * 0.01).astype(np.float32)
        w[f"ve.b{b}.sattn.norm.w"] = rng.uniform(0.9, 1.1, size=(ve_d,)).astype(np.float32)
        w[f"ve.b{b}.sattn.norm.b"] = (rng.standard_normal((ve_d,)) * 0.01).astype(np.float32)
    for li in range(meta["ve_last_layers"]):
        w.update(_make_convnext_tensors(rng, f"ve.last.{li}", ve_d, meta["ve_conv_inter"], meta["ve_conv_k"]))
    w["ve.proj_out.w"] = (rng.standard_normal((c_lat, ve_d)) * 0.08).astype(np.float32)

    # Vocoder
    w["voc.latent_mean"] = (rng.standard_normal((meta["latent_dim"],)) * 0.05).astype(np.float32)
    w["voc.latent_std"] = rng.uniform(0.8, 1.2, size=(meta["latent_dim"],)).astype(np.float32)
    w["voc.embed.w"] = (rng.standard_normal((voc_d, meta["voc_embed_k"] * meta["latent_dim"])) * 0.08).astype(np.float32)
    w["voc.embed.b"] = (rng.standard_normal((voc_d,)) * 0.01).astype(np.float32)
    for i in range(meta["voc_conv_layers"]):
        w.update(_make_convnext_tensors(rng, f"voc.conv.{i}", voc_d, meta["voc_conv_inter"], meta["voc_conv_k"]))
    w["voc.bn.w"] = rng.uniform(0.9, 1.1, size=(voc_d,)).astype(np.float32)
    w["voc.bn.b"] = (rng.standard_normal((voc_d,)) * 0.01).astype(np.float32)
    w["voc.bn.mean"] = (rng.standard_normal((voc_d,)) * 0.02).astype(np.float32)
    w["voc.bn.var"] = rng.uniform(0.8, 1.2, size=(voc_d,)).astype(np.float32)
    w["voc.head1.w"] = (rng.standard_normal((meta["voc_head_hdim"], meta["voc_head1_k"] * voc_d)) * 0.06).astype(np.float32)
    w["voc.head1.b"] = (rng.standard_normal((meta["voc_head_hdim"],)) * 0.01).astype(np.float32)
    w["voc.head_prelu"] = np.array([0.002], dtype=np.float32)
    w["voc.head2.w"] = (rng.standard_normal((meta["base_chunk_size"], meta["voc_head_hdim"])) * 0.06).astype(np.float32)

    # 10 preset voice styles (distinct per voice so M1 != F1!)
    for vi, vname in enumerate(SUPERTONIC3_VOICES):
        vrng = np.random.default_rng(seed + 1000 + vi)
        w[f"style.{vname}.ttl"] = (vrng.standard_normal((n_st, st_d)) * 0.25).astype(np.float32)
        w[f"style.{vname}.dp"] = (vrng.standard_normal((meta["n_style_dp"], meta["style_dp_dim"])) * 0.25).astype(np.float32)

    packed_tensors = [
        (name, arr, select_supertonic3_qtype(name, arr.shape, profile))
        for name, arr in sorted(w.items())
    ]
    indexer_blob = encode_unicode_indexer_bin(build_mini_unicode_indexer(V))
    return qio.write_q4aud(
        out_path,
        model_kind=MODEL_KIND_SUPERTONIC3,
        sample_rate=meta["sample_rate"],
        n_mel_bins=meta["latent_dim"],
        n_fft=meta["base_chunk_size"] * 4,
        hop_length=meta["base_chunk_size"],
        tensors=packed_tensors,
        meta_dict=meta,
        vocab_bytes=indexer_blob,
        flags=qio.FLAG_HAS_SHA256 | qio.FLAG_COMMERCIAL_OK | qio.FLAG_BILINGUAL_AR_EN,
    )


# =========================================================================
# 5. Pure-NumPy Supertonic-3 Reference Inference (Exact Parity Oracle!)
# =========================================================================

def _np_layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * w + b


def _np_gelu_exact(x: np.ndarray) -> np.ndarray:
    # Exact erf GELU matching ONNX Div(sqrt(2)) -> Erf -> Add(1) -> Mul(x) -> Mul(0.5)
    inv_sqrt2 = np.float32(1.0 / math.sqrt(2.0))
    erf_v = np.vectorize(math.erf, otypes=[np.float32])(x * inv_sqrt2)
    return np.float32(0.5) * x * (np.float32(1.0) + erf_v)


def _np_softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _np_dwconv1d_edge(x_tc: np.ndarray, w_ck: np.ndarray, b_c: np.ndarray, dil: int, causal: bool) -> np.ndarray:
    T, C = x_tc.shape
    k = w_ck.shape[1]
    pad_l = (k - 1) * dil if causal else ((k - 1) * dil) // 2
    out = np.broadcast_to(b_c[None, :], (T, C)).astype(np.float32).copy()
    t_idx = np.arange(T, dtype=np.int64)
    for j in range(k):
        src = np.clip(t_idx + j * dil - pad_l, 0, T - 1)
        out += x_tc[src] * w_ck[:, j][None, :]
    return out


def _np_convnext_block(x: np.ndarray, W: Mapping[str, np.ndarray], pfx: str, dil: int, causal: bool) -> np.ndarray:
    h = _np_dwconv1d_edge(x, W[f"{pfx}.dw.w"], W[f"{pfx}.dw.b"], dil, causal)
    h = _np_layernorm(h, W[f"{pfx}.norm.w"], W[f"{pfx}.norm.b"], eps=1e-6)
    h = h @ W[f"{pfx}.pw1.w"].T + W[f"{pfx}.pw1.b"]
    h = _np_gelu_exact(h)
    h = h @ W[f"{pfx}.pw2.w"].T + W[f"{pfx}.pw2.b"]
    return x + h * W[f"{pfx}.gamma"][None, :]


def _np_rel_attn_encoder(
    x: np.ndarray,
    W: Mapping[str, np.ndarray],
    pfx: str,
    n_layers: int,
    n_heads: int,
    rel_window: int,
) -> np.ndarray:
    T, C = x.shape
    dh = C // n_heads
    inv_sqrt_dh = np.float32(1.0 / math.sqrt(float(dh)))
    cur = x.copy()
    for li in range(n_layers):
        lp = f"{pfx}.{li}"
        q = (cur @ W[f"{lp}.q.w"].T + W[f"{lp}.q.b"]).reshape(T, n_heads, dh).transpose(1, 0, 2) * inv_sqrt_dh
        k = (cur @ W[f"{lp}.k.w"].T + W[f"{lp}.k.b"]).reshape(T, n_heads, dh).transpose(1, 0, 2)
        v = (cur @ W[f"{lp}.v.w"].T + W[f"{lp}.v.b"]).reshape(T, n_heads, dh).transpose(1, 0, 2)
        rel_k = W[f"{lp}.rel_k"]  # [2w+1, dh]
        rel_v = W[f"{lp}.rel_v"]  # [2w+1, dh]
        scores = np.matmul(q, k.transpose(0, 2, 1))  # [H, T, T]
        for i in range(T):
            j0 = max(0, i - rel_window)
            j1 = min(T, i + rel_window + 1)
            r_idx = np.arange(j0, j1) - i + rel_window
            # q[:, i, :] @ rel_k[r_idx].T -> [H, j1-j0]
            scores[:, i, j0:j1] += q[:, i, :] @ rel_k[r_idx].T
        probs = _np_softmax(scores)
        ctx = np.matmul(probs, v)  # [H, T, dh]
        for i in range(T):
            j0 = max(0, i - rel_window)
            j1 = min(T, i + rel_window + 1)
            r_idx = np.arange(j0, j1) - i + rel_window
            ctx[:, i, :] += probs[:, i, j0:j1] @ rel_v[r_idx]
        attn_cat = ctx.transpose(1, 0, 2).reshape(T, C)
        attn_out = attn_cat @ W[f"{lp}.o.w"].T + W[f"{lp}.o.b"]
        cur = _np_layernorm(cur + attn_out, W[f"{lp}.n1.w"], W[f"{lp}.n1.b"], eps=1e-6)
        ff = np.maximum(cur @ W[f"{lp}.ff1.w"].T + W[f"{lp}.ff1.b"], np.float32(0.0))
        ff = ff @ W[f"{lp}.ff2.w"].T + W[f"{lp}.ff2.b"]
        cur = _np_layernorm(cur + ff, W[f"{lp}.n2.w"], W[f"{lp}.n2.b"], eps=1e-6)
    return cur


def _np_style_cross_attn(
    q_in: np.ndarray,
    k_in: np.ndarray,
    v_in: np.ndarray,
    W: Mapping[str, np.ndarray],
    pfx: str,
    n_heads: int,
    scale_div: float = 16.0,
) -> np.ndarray:
    Tq = q_in.shape[0]
    Tk = k_in.shape[0]
    q = q_in @ W[f"{pfx}.q.w"].T + W[f"{pfx}.q.b"]
    k = np.tanh(k_in @ W[f"{pfx}.k.w"].T + W[f"{pfx}.k.b"])
    v = v_in @ W[f"{pfx}.v.w"].T + W[f"{pfx}.v.b"]
    units = q.shape[1]
    dh = units // n_heads
    qh = q.reshape(Tq, n_heads, dh).transpose(1, 0, 2)
    kh = k.reshape(Tk, n_heads, dh).transpose(1, 0, 2)
    vh = v.reshape(Tk, n_heads, dh).transpose(1, 0, 2)
    scores = np.matmul(qh, kh.transpose(0, 2, 1)) / np.float32(scale_div)
    probs = _np_softmax(scores)
    ctx = np.matmul(probs, vh).transpose(1, 0, 2).reshape(Tq, units)
    return ctx @ W[f"{pfx}.o.w"].T + W[f"{pfx}.o.b"]


def _np_apply_len_rope(x_htd: np.ndarray, theta: np.ndarray) -> np.ndarray:
    H, T, D = x_htd.shape
    half = D // 2
    pos = (np.arange(T, dtype=np.float32) / np.float32(T))[:, None]  # [T, 1]
    ang = pos * theta[None, :]  # [T, half]
    c = np.cos(ang)[None, :, :]
    s = np.sin(ang)[None, :, :]
    x0 = x_htd[:, :, :half]
    x1 = x_htd[:, :, half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def _np_conv1d_causal_im2col(x_tc: np.ndarray, w_oki: np.ndarray, b_opt: Optional[np.ndarray], k: int) -> np.ndarray:
    T, C = x_tc.shape
    pad_l = k - 1
    t_idx = np.arange(T, dtype=np.int64)
    cols = np.empty((T, k * C), dtype=np.float32)
    for j in range(k):
        src = np.clip(t_idx + j - pad_l, 0, T - 1)
        cols[:, j * C : (j + 1) * C] = x_tc[src]
    out = cols @ w_oki.T
    if b_opt is not None:
        out = out + b_opt[None, :]
    return out


def run_supertonic3_numpy_ref(
    q4aud_path: Path,
    text: str,
    *,
    lang: str = "en",
    voice: str = "M1",
    steps: Optional[int] = None,
    speed: float = 1.05,
    noisy_latent_override: Optional[np.ndarray] = None,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Run exact Supertonic-3 pure-NumPy forward pass on a `.q4aud` pack."""
    hdr, meta, indexer, specs = read_and_verify_supertonic3_q4aud(q4aud_path, verify_sha256=True)
    W = {name: qio.load_q4aud_tensor(q4aud_path, spec) for name, spec in specs.items()}

    if voice not in meta["voices"]:
        raise ValueError(f"Unknown voice {voice!r}")
    style_ttl = W[f"style.{voice}.ttl"]
    style_dp = W[f"style.{voice}.dp"]
    text_ids = encode_text_ids(text, indexer, lang=lang)
    L = len(text_ids)
    total_steps = int(steps if steps is not None else meta["default_steps"])

    # 1. Duration Predictor
    dp_x = np.vstack([W["dp.sentence_token"][None, :], W["dp.char_emb.weight"][text_ids]])
    for i, dil in enumerate(meta["dp_conv_dilations"]):
        dp_x = _np_convnext_block(dp_x, W, f"dp.conv.{i}", int(dil), causal=False)
    dp_conv = dp_x
    dp_attn = _np_rel_attn_encoder(dp_conv, W, "dp.attn", meta["dp_attn_layers"], meta["dp_attn_heads"], meta["dp_attn_rel_window"])
    dp_s0 = (dp_attn[0] + dp_conv[0]) @ W["dp.proj_out.w"].T
    dp_cat = np.concatenate([dp_s0, style_dp.reshape(-1)], axis=0)
    dp_h = dp_cat @ W["dp.pred.fc0.w"].T + W["dp.pred.fc0.b"]
    alpha_dp = float(W["dp.pred.prelu"].reshape(-1)[0])
    dp_h = np.where(dp_h >= 0.0, dp_h, dp_h * np.float32(alpha_dp))
    log_dur = float((dp_h @ W["dp.pred.fc1.w"].T + W["dp.pred.fc1.b"])[0])
    duration = math.exp(log_dur) / float(speed)

    # 2. Text Encoder + Speech-Prompted Text Encoder
    te_x = W["te.char_emb.weight"][text_ids]
    for i, dil in enumerate(meta["te_conv_dilations"]):
        te_x = _np_convnext_block(te_x, W, f"te.conv.{i}", int(dil), causal=False)
    te_conv = te_x
    te_attn = _np_rel_attn_encoder(te_conv, W, "te.attn", meta["te_attn_layers"], meta["te_attn_heads"], meta["te_attn_rel_window"])
    te_base = te_attn + te_conv
    skey = W["te.style_key"]
    spte_o1 = _np_style_cross_attn(te_base, skey, style_ttl, W, "te.spte.a1", meta["te_spte_heads"], 16.0)
    spte_h1 = te_base + spte_o1
    spte_o2 = _np_style_cross_attn(spte_h1, skey, style_ttl, W, "te.spte.a2", meta["te_spte_heads"], 16.0)
    text_emb = _np_layernorm(te_base + spte_o2, W["te.spte.norm.w"], W["te.spte.norm.b"], eps=1e-6)

    # 3. Initial Noisy Latent [T_lat, C_lat]
    chunk_size = int(meta["base_chunk_size"]) * int(meta["chunk_compress_factor"])
    wav_len = max(1, int(duration * int(meta["sample_rate"])))
    T_lat = max(1, (wav_len + chunk_size - 1) // chunk_size)
    C_lat = int(meta["latent_dim"]) * int(meta["chunk_compress_factor"])
    if noisy_latent_override is not None:
        xt = np.ascontiguousarray(noisy_latent_override, dtype=np.float32)
        T_lat = xt.shape[0]
    else:
        rng = np.random.default_rng(seed)
        xt = rng.standard_normal((T_lat, C_lat)).astype(np.float32)

    # 4. Flow Matching Euler Loop with Baked-In CFG (scale = 3.0 -> 4*cond - 3*uncond)
    td = int(meta["ve_time_dim"])
    half_t = td // 2
    sin_freq = np.exp(-math.log(10000.0) * np.arange(half_t, dtype=np.float32) / max(1, half_t - 1)).astype(np.float32)
    t_dh = int(meta["ve_tattn_units"]) // int(meta["ve_tattn_heads"])
    rope_theta = (
        float(meta["ve_tattn_rotary_scale"])
        * (float(meta["ve_tattn_rotary_base"]) ** (-2.0 * np.arange(t_dh // 2, dtype=np.float32) / float(t_dh)))
    ).astype(np.float32)
    uncond_text = np.broadcast_to(W["ve.uncond.text"][None, :], (L, int(meta["te_dim"]))).copy()
    uncond_skey = W["ve.uncond.skey"]
    uncond_sval = W["ve.uncond.sval"]
    cfg_scale = float(meta["cfg_scale"])

    def _vf_pass(xt_in: np.ndarray, t_emb: np.ndarray, txt: np.ndarray, sk: np.ndarray, sv: np.ndarray) -> np.ndarray:
        h = xt_in @ W["ve.proj_in.w"].T
        for b in range(int(meta["ve_n_blocks"])):
            for ci, dil in enumerate(meta["ve_c0_dilations"]):
                h = _np_convnext_block(h, W, f"ve.b{b}.c0.{ci}", int(dil), causal=False)
            t_add = t_emb @ W[f"ve.b{b}.time.w"].T + W[f"ve.b{b}.time.b"]
            h = h + t_add[None, :]
            h = _np_convnext_block(h, W, f"ve.b{b}.c1", 1, causal=False)
            # Text RoPE cross-attention
            nh = int(meta["ve_tattn_heads"])
            tu = int(meta["ve_tattn_units"])
            dh_t = tu // nh
            q = (h @ W[f"ve.b{b}.tattn.q.w"].T + W[f"ve.b{b}.tattn.q.b"]).reshape(T_lat, nh, dh_t).transpose(1, 0, 2)
            k = (txt @ W[f"ve.b{b}.tattn.k.w"].T + W[f"ve.b{b}.tattn.k.b"]).reshape(L, nh, dh_t).transpose(1, 0, 2)
            v = (txt @ W[f"ve.b{b}.tattn.v.w"].T + W[f"ve.b{b}.tattn.v.b"]).reshape(L, nh, dh_t).transpose(1, 0, 2)
            qr = _np_apply_len_rope(q, rope_theta)
            kr = _np_apply_len_rope(k, rope_theta)
            sc = np.matmul(qr, kr.transpose(0, 2, 1)) / np.float32(16.0)
            pr = _np_softmax(sc)
            ctx = np.matmul(pr, v).transpose(1, 0, 2).reshape(T_lat, tu)
            tout = ctx @ W[f"ve.b{b}.tattn.o.w"].T + W[f"ve.b{b}.tattn.o.b"]
            h = _np_layernorm(h + tout, W[f"ve.b{b}.tattn.norm.w"], W[f"ve.b{b}.tattn.norm.b"], eps=1e-6)
            h = _np_convnext_block(h, W, f"ve.b{b}.c2", 1, causal=False)
            # Style cross-attention
            sout = _np_style_cross_attn(h, sk, sv, W, f"ve.b{b}.sattn", int(meta["ve_sattn_heads"]), 16.0)
            h = _np_layernorm(h + sout, W[f"ve.b{b}.sattn.norm.w"], W[f"ve.b{b}.sattn.norm.b"], eps=1e-6)
        for li, dil in enumerate(meta["ve_last_dilations"]):
            h = _np_convnext_block(h, W, f"ve.last.{li}", int(dil), causal=False)
        return h @ W["ve.proj_out.w"].T

    dt = np.float32(1.0 / float(total_steps))
    for step in range(total_steps):
        t_val = np.float32(float(step) / float(total_steps))
        ang = t_val * np.float32(1000.0) * sin_freq
        sin_emb = np.concatenate([np.sin(ang), np.cos(ang)], axis=0)
        th = sin_emb @ W["ve.time.fc0.w"].T + W["ve.time.fc0.b"]
        # Mish: x * tanh(softplus(x))
        sp = np.where(th > 20.0, th, np.log1p(np.exp(np.minimum(th, 20.0))))
        th = th * np.tanh(sp)
        t_emb = th @ W["ve.time.fc2.w"].T + W["ve.time.fc2.b"]
        v_cond = _vf_pass(xt, t_emb, text_emb, skey, style_ttl)
        v_uncond = _vf_pass(xt, t_emb, uncond_text, uncond_skey, uncond_sval)
        v_cfg = np.float32(cfg_scale + 1.0) * v_cond - np.float32(cfg_scale) * v_uncond
        xt = xt + dt * v_cfg

    # 5. Vocoder (Autoencoder Decoder -> 44.1 kHz PCM)
    cf = int(meta["chunk_compress_factor"])
    ldim = int(meta["latent_dim"])
    y = xt / np.float32(meta["normalizer_scale"])  # [T_lat, ldim*cf]
    # Uncompress: [T_lat, ldim, cf] -> [T_lat, cf, ldim] -> [T_lat * cf, ldim]
    u = y.reshape(T_lat, ldim, cf).transpose(0, 2, 1).reshape(T_lat * cf, ldim)
    u = u * W["voc.latent_std"][None, :] + W["voc.latent_mean"][None, :]
    vh = _np_conv1d_causal_im2col(u, W["voc.embed.w"], W["voc.embed.b"], int(meta["voc_embed_k"]))
    for i, dil in enumerate(meta["voc_conv_dilations"]):
        vh = _np_convnext_block(vh, W, f"voc.conv.{i}", int(dil), causal=True)
    # BatchNorm (eps=1e-5)
    bn_inv = np.float32(1.0) / np.sqrt(W["voc.bn.var"] + np.float32(1e-5))
    vh = (vh - W["voc.bn.mean"][None, :]) * bn_inv[None, :] * W["voc.bn.w"][None, :] + W["voc.bn.b"][None, :]
    # Head layer 1 + PRelu + Head layer 2 -> flat 44.1 kHz PCM
    vh = _np_conv1d_causal_im2col(vh, W["voc.head1.w"], W["voc.head1.b"], int(meta["voc_head1_k"]))
    alpha_voc = float(W["voc.head_prelu"].reshape(-1)[0])
    vh = np.where(vh >= 0.0, vh, vh * np.float32(alpha_voc))
    pcm = (vh @ W["voc.head2.w"].T).reshape(-1).astype(np.float32)

    return {
        "duration_sec": float(duration),
        "text_ids": text_ids.tolist(),
        "T_lat": int(T_lat),
        "sample_rate": int(meta["sample_rate"]),
        "latent": xt,
        "pcm": pcm,
    }


# =========================================================================
# 6. Full Real Supertonic-3 Converter + Dry-Run + HF Inspector + CLI
# =========================================================================

def convert_real_supertonic3(
    model_dir: Path,
    out_path: Path,
    *,
    profile: str = "q8_0",
) -> Dict[str, Any]:
    """Convert a local `supertone-oss-archive/supertonic-3` checkout into `.q4aud` (`model_kind = 5`)."""
    model_dir = Path(model_dir)
    onnx_dir = model_dir / "onnx" if (model_dir / "onnx").is_dir() else model_dir
    styles_dir = model_dir / "voice_styles"

    tts_cfg_path = onnx_dir / "tts.json"
    indexer_path = onnx_dir / "unicode_indexer.json"
    if not tts_cfg_path.is_file() or not indexer_path.is_file():
        raise FileNotFoundError(f"Expected tts.json and unicode_indexer.json under {onnx_dir}")

    tts_cfg = json.loads(tts_cfg_path.read_text(encoding="utf-8"))
    indexer_list = json.loads(indexer_path.read_text(encoding="utf-8"))
    indexer_blob = encode_unicode_indexer_bin(indexer_list)

    # Check Open RAIL-M LICENSE file presence when converting real assets
    license_path = model_dir / "LICENSE"
    license_sha256 = hashlib.sha256(license_path.read_bytes()).hexdigest() if license_path.is_file() else None

    tensors_map, onnx_stats = extract_supertonic3_onnx_tensors(onnx_dir)

    # Load preset voice styles (M1..M5, F1..F5)
    found_voices: List[str] = []
    for vname in SUPERTONIC3_VOICES:
        vp = styles_dir / f"{vname}.json"
        if vp.is_file():
            vs = json.loads(vp.read_text(encoding="utf-8"))
            ttl = np.array(vs["style_ttl"]["data"], dtype=np.float32).reshape(vs["style_ttl"]["dims"][1:])
            dp = np.array(vs["style_dp"]["data"], dtype=np.float32).reshape(vs["style_dp"]["dims"][1:])
            tensors_map[f"style.{vname}.ttl"] = np.ascontiguousarray(ttl, dtype=np.float32)
            tensors_map[f"style.{vname}.dp"] = np.ascontiguousarray(dp, dtype=np.float32)
            found_voices.append(vname)
    if not found_voices:
        raise FileNotFoundError(f"No voice_styles/*.json found under {styles_dir}")

    meta = dict(DEFAULT_ST3_META)
    meta["tts_version"] = str(tts_cfg.get("tts_version", meta["tts_version"]))
    meta["sample_rate"] = int(tts_cfg["ae"]["sample_rate"])
    meta["base_chunk_size"] = int(tts_cfg["ae"]["base_chunk_size"])
    meta["chunk_compress_factor"] = int(tts_cfg["ttl"]["chunk_compress_factor"])
    meta["latent_dim"] = int(tts_cfg["ttl"]["latent_dim"])
    meta["normalizer_scale"] = float(tts_cfg["ttl"]["normalizer"]["scale"])
    meta["vocab_size"] = int(tensors_map["te.char_emb.weight"].shape[0])
    meta["voices"] = found_voices
    meta["quant_profile"] = profile
    if license_sha256 is not None:
        meta["upstream_license_sha256"] = license_sha256

    packed = [
        (name, arr, select_supertonic3_qtype(name, arr.shape, profile))
        for name, arr in sorted(tensors_map.items())
    ]
    manifest = qio.write_q4aud(
        out_path,
        model_kind=MODEL_KIND_SUPERTONIC3,
        sample_rate=meta["sample_rate"],
        n_mel_bins=meta["latent_dim"],
        n_fft=meta["base_chunk_size"] * 4,
        hop_length=meta["base_chunk_size"],
        tensors=packed,
        meta_dict=meta,
        vocab_bytes=indexer_blob,
        flags=qio.FLAG_HAS_SHA256 | qio.FLAG_COMMERCIAL_OK | qio.FLAG_BILINGUAL_AR_EN,
    )
    manifest["onnx_stats"] = onnx_stats
    return manifest


def dry_run_byte_budget(profile: str = "q8_0") -> Dict[str, Any]:
    """Compute exact projected `.q4aud` byte budget for full 99.22M Supertonic-3 without weights."""
    m = DEFAULT_ST3_META
    shapes: List[Tuple[str, Tuple[int, ...]]] = []

    def _add_cn(pfx: str, d: int, inter: int, k: int) -> None:
        shapes.extend([
            (f"{pfx}.gamma", (d,)),
            (f"{pfx}.dw.w", (d, k)),
            (f"{pfx}.dw.b", (d,)),
            (f"{pfx}.norm.w", (d,)),
            (f"{pfx}.norm.b", (d,)),
            (f"{pfx}.pw1.w", (inter, d)),
            (f"{pfx}.pw1.b", (inter,)),
            (f"{pfx}.pw2.w", (d, inter)),
            (f"{pfx}.pw2.b", (d,)),
        ])

    def _add_ra(pfx: str, d: int, h: int, ffn: int, w: int) -> None:
        dh = d // h
        shapes.extend([
            (f"{pfx}.rel_k", (2 * w + 1, dh)),
            (f"{pfx}.rel_v", (2 * w + 1, dh)),
            (f"{pfx}.q.w", (d, d)), (f"{pfx}.q.b", (d,)),
            (f"{pfx}.k.w", (d, d)), (f"{pfx}.k.b", (d,)),
            (f"{pfx}.v.w", (d, d)), (f"{pfx}.v.b", (d,)),
            (f"{pfx}.o.w", (d, d)), (f"{pfx}.o.b", (d,)),
            (f"{pfx}.n1.w", (d,)), (f"{pfx}.n1.b", (d,)),
            (f"{pfx}.ff1.w", (ffn, d)), (f"{pfx}.ff1.b", (ffn,)),
            (f"{pfx}.ff2.w", (d, ffn)), (f"{pfx}.ff2.b", (d,)),
            (f"{pfx}.n2.w", (d,)), (f"{pfx}.n2.b", (d,)),
        ])

    # DP
    shapes.extend([("dp.sentence_token", (64,)), ("dp.char_emb.weight", (8322, 64))])
    for i in range(6):
        _add_cn(f"dp.conv.{i}", 64, 256, 5)
    for i in range(2):
        _add_ra(f"dp.attn.{i}", 64, 2, 256, 4)
    shapes.extend([
        ("dp.proj_out.w", (64, 64)),
        ("dp.pred.fc0.w", (128, 192)), ("dp.pred.fc0.b", (128,)),
        ("dp.pred.prelu", (1,)), ("dp.pred.fc1.w", (1, 128)), ("dp.pred.fc1.b", (1,)),
    ])
    # TE
    shapes.extend([("te.char_emb.weight", (8322, 256)), ("te.style_key", (50, 256))])
    for i in range(6):
        _add_cn(f"te.conv.{i}", 256, 1024, 5)
    for i in range(4):
        _add_ra(f"te.attn.{i}", 256, 4, 1024, 4)
    for ai in (1, 2):
        for p in ("q", "k", "v", "o"):
            shapes.extend([(f"te.spte.a{ai}.{p}.w", (256, 256)), (f"te.spte.a{ai}.{p}.b", (256,))])
    shapes.extend([("te.spte.norm.w", (256,)), ("te.spte.norm.b", (256,))])
    # VE
    shapes.extend([
        ("ve.uncond.text", (256,)), ("ve.uncond.skey", (50, 256)), ("ve.uncond.sval", (50, 256)),
        ("ve.proj_in.w", (512, 144)), ("ve.proj_out.w", (144, 512)),
        ("ve.time.fc0.w", (256, 64)), ("ve.time.fc0.b", (256,)),
        ("ve.time.fc2.w", (64, 256)), ("ve.time.fc2.b", (64,)),
    ])
    for b in range(4):
        for ci in range(4):
            _add_cn(f"ve.b{b}.c0.{ci}", 512, 2048, 5)
        shapes.extend([(f"ve.b{b}.time.w", (512, 64)), (f"ve.b{b}.time.b", (512,))])
        _add_cn(f"ve.b{b}.c1", 512, 2048, 5)
        shapes.extend([
            (f"ve.b{b}.tattn.q.w", (512, 512)), (f"ve.b{b}.tattn.q.b", (512,)),
            (f"ve.b{b}.tattn.k.w", (512, 256)), (f"ve.b{b}.tattn.k.b", (512,)),
            (f"ve.b{b}.tattn.v.w", (512, 256)), (f"ve.b{b}.tattn.v.b", (512,)),
            (f"ve.b{b}.tattn.o.w", (512, 512)), (f"ve.b{b}.tattn.o.b", (512,)),
            (f"ve.b{b}.tattn.norm.w", (512,)), (f"ve.b{b}.tattn.norm.b", (512,)),
        ])
        _add_cn(f"ve.b{b}.c2", 512, 2048, 5)
        shapes.extend([
            (f"ve.b{b}.sattn.q.w", (256, 512)), (f"ve.b{b}.sattn.q.b", (256,)),
            (f"ve.b{b}.sattn.k.w", (256, 256)), (f"ve.b{b}.sattn.k.b", (256,)),
            (f"ve.b{b}.sattn.v.w", (256, 256)), (f"ve.b{b}.sattn.v.b", (256,)),
            (f"ve.b{b}.sattn.o.w", (512, 256)), (f"ve.b{b}.sattn.o.b", (512,)),
            (f"ve.b{b}.sattn.norm.w", (512,)), (f"ve.b{b}.sattn.norm.b", (512,)),
        ])
    for li in range(4):
        _add_cn(f"ve.last.{li}", 512, 2048, 5)
    # Vocoder
    shapes.extend([
        ("voc.latent_mean", (24,)), ("voc.latent_std", (24,)),
        ("voc.embed.w", (512, 168)), ("voc.embed.b", (512,)),
        ("voc.bn.w", (512,)), ("voc.bn.b", (512,)), ("voc.bn.mean", (512,)), ("voc.bn.var", (512,)),
        ("voc.head1.w", (2048, 1536)), ("voc.head1.b", (2048,)),
        ("voc.head_prelu", (1,)), ("voc.head2.w", (512, 2048)),
    ])
    for i in range(10):
        _add_cn(f"voc.conv.{i}", 512, 2048, 7)
    # 10 preset voices
    for vn in SUPERTONIC3_VOICES:
        shapes.extend([(f"style.{vn}.ttl", (50, 256)), (f"style.{vn}.dp", (8, 16))])

    total_params = 0
    total_payload = 0
    by_module: Dict[str, int] = {}
    for name, shp in shapes:
        ne = 1
        for d in shp:
            ne *= d
        total_params += ne
        qt = select_supertonic3_qtype(name, shp, profile)
        nb = qio.align_up(qio.expected_tensor_bytes(qt, shp), qio.Q4_AUD_DATA_ALIGN)
        total_payload += nb
        mod = name.split(".", 1)[0]
        by_module[mod] = by_module.get(mod, 0) + nb

    overhead = 128 + 4096 + 65536 * 2 + len(shapes) * 128
    total_bytes = overhead + total_payload
    return {
        "model_id": m["model_id"],
        "license": SUPERTONIC3_LICENSE,
        "profile": profile,
        "n_tensors": len(shapes),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024.0 ** 2), 3),
        "module_mib": {k: round(v / (1024.0 ** 2), 3) for k, v in sorted(by_module.items())},
    }


def inspect_hf_supertonic3(repo: str = SUPERTONIC3_UPSTREAM_REPO, timeout: int = 15) -> Dict[str, Any]:
    """Query HuggingFace live config (`onnx/tts.json` + repo file list) for upstream verification."""
    api_url = f"https://huggingface.co/api/models/{repo}"
    with urllib.request.urlopen(api_url, timeout=timeout) as r:
        meta = json.loads(r.read().decode("utf-8"))
    tts_url = f"https://huggingface.co/{repo}/resolve/main/onnx/tts.json"
    with urllib.request.urlopen(tts_url, timeout=timeout) as r:
        tts_cfg = json.loads(r.read().decode("utf-8"))
    files = sorted(s.get("rfilename", "") for s in meta.get("siblings", []))
    return {
        "repo": repo,
        "sha": meta.get("sha"),
        "tts_version": tts_cfg.get("tts_version"),
        "sample_rate": tts_cfg["ae"]["sample_rate"],
        "latent_dim": tts_cfg["ttl"]["latent_dim"],
        "chunk_compress_factor": tts_cfg["ttl"]["chunk_compress_factor"],
        "base_chunk_size": tts_cfg["ae"]["base_chunk_size"],
        "onnx_files": [f for f in files if f.startswith("onnx/")],
        "voice_styles": [f for f in files if f.startswith("voice_styles/")],
        "has_license": "LICENSE" in files,
    }


def run_self_test() -> Dict[str, Any]:
    """End-to-end self-test: pack F32 & Q8_0 synthetic-mini packs, verify, and run NumPy ref."""
    with tempfile.TemporaryDirectory(prefix="harmony_st3_selftest_") as td:
        tdir = Path(td)
        p_f32 = tdir / "st3_mini_f32.q4aud"
        p_q8 = tdir / "st3_mini_q8.q4aud"

        m_f32 = generate_synthetic_mini_supertonic3(p_f32, profile="f32")
        m_q8 = generate_synthetic_mini_supertonic3(p_q8, profile="q8_0")

        hdr, meta, indexer, specs = read_and_verify_supertonic3_q4aud(p_q8, verify_sha256=True)
        assert hdr.model_kind == MODEL_KIND_SUPERTONIC3
        assert hdr.sample_rate == 44100
        assert meta["license"] == SUPERTONIC3_LICENSE
        assert "Attachment A" in meta["open_rail_m_notice"]
        assert len(meta["voices"]) == 10
        assert len(meta["languages"]) == 31
        assert len(meta["expression_tags"]) == 10
        assert len(specs) == m_q8["n_tensors"]

        q8_sqnr = m_q8["sqnr_summary"].get("Q8_0_g32", {}).get("min_db", 0.0)
        assert q8_sqnr >= 38.0, f"Q8_0 SQNR too low: {q8_sqnr}"

        # Reference synthesis: English + Arabic Tashkeel + Expression tags
        res_en = run_supertonic3_numpy_ref(
            p_f32, "Hello world! <laugh> Testing Supertonic 3. <sigh>", lang="en", voice="M1", steps=3, seed=7
        )
        res_ar = run_supertonic3_numpy_ref(
            p_q8, "مَرْحَباً بِكُمْ <breath> فِي هَارْمُونِي!", lang="ar", voice="F1", steps=3, seed=7
        )
        assert res_en["sample_rate"] == 44100 and res_en["pcm"].size > 0 and np.all(np.isfinite(res_en["pcm"]))
        assert res_ar["sample_rate"] == 44100 and res_ar["pcm"].size > 0 and np.all(np.isfinite(res_ar["pcm"]))
        assert float(np.max(np.abs(res_en["pcm"]))) > 1e-4
        assert float(np.max(np.abs(res_ar["pcm"]))) > 1e-4

        budget = dry_run_byte_budget("q8_0")
        assert 95.0 <= budget["total_mib"] <= 125.0, f"Unexpected Q8 budget: {budget['total_mib']} MiB"
        return {
            "status": "PASS",
            "f32_bytes": m_f32["total_bytes"],
            "q8_bytes": m_q8["total_bytes"],
            "q8_min_sqnr_db": q8_sqnr,
            "en_samples": int(res_en["pcm"].size),
            "ar_samples": int(res_ar["pcm"].size),
            "projected_full_q8_mib": budget["total_mib"],
            "projected_full_params": budget["total_params"],
        }


def write_parity_fixture(
    out_q4aud: Path,
    out_ref_json: Path,
    *,
    profile: str = "f32",
    seed: int = 20261225,
) -> Dict[str, Any]:
    """Generate a synthetic-mini `.q4aud` + deterministic NumPy reference JSON for C11 parity tests."""
    manifest = generate_synthetic_mini_supertonic3(out_q4aud, profile=profile, seed=seed)
    hdr, meta, indexer, _specs = read_and_verify_supertonic3_q4aud(out_q4aud, verify_sha256=True)
    text_en = "Hello <laugh> Supertonic 3!"
    text_ar = "مرحباً <sigh> بالعالم!"
    c_lat = int(meta["latent_dim"]) * int(meta["chunk_compress_factor"])
    t_lat_fixed = 4
    rng = np.random.default_rng(424242)
    z0 = rng.standard_normal((t_lat_fixed, c_lat)).astype(np.float32)

    ref_en = run_supertonic3_numpy_ref(
        out_q4aud, text_en, lang="en", voice="M1", steps=3, speed=1.05, noisy_latent_override=z0
    )
    ref_ar = run_supertonic3_numpy_ref(
        out_q4aud, text_ar, lang="ar", voice="F2", steps=3, speed=1.05, noisy_latent_override=z0
    )
    norm_inputs = [
        ("ja_kana", "ja", "がぎぐげごパピプペポ"),
        ("pl_diac", "pl", "zażółć gęślą jaźń"),
        ("cs_diac", "cs", "Příliš žluťoučký kůň"),
        ("tr_diac", "tr", "İstanbul şöför"),
        ("vi_diac", "vi", "Tiếng Việt ế ệ"),
        ("el_diac", "el", "Ελληνικά έ ή"),
        ("hu_diac", "hu", "Árvíztűrő ő ű"),
        ("ro_diac", "ro", "ă â î ș ț"),
        ("lv_diac", "lv", "ā ž š ķ ū"),
        ("lt_diac", "lt", "į š ą č"),
        ("fr_diac", "fr", "ÿ Ý ç é"),
        ("ar_ccc",  "ar", "أهلاً الشَّدَّةُ فَتْحَةً <breath>"),
        ("en_edge", "en", "Hello   ,   world   !  \u00af \u00b4"),
    ]
    norm_cases = [
        {
            "name": nm,
            "lang": lg,
            "input": txt,
            "expected": preprocess_supertonic3_text(txt, lg),
        }
        for nm, lg, txt in norm_inputs
    ]

    fixture = {
        "profile": profile,
        "q4aud_path": str(out_q4aud.name),
        "T_lat": t_lat_fixed,
        "C_lat": c_lat,
        "steps": 3,
        "speed": 1.05,
        "z0": z0.reshape(-1).tolist(),
        "norm_cases": norm_cases,
        "cases": [
            {
                "name": "en_M1",
                "text": text_en,
                "lang": "en",
                "voice": "M1",
                "text_ids": ref_en["text_ids"],
                "duration_sec": ref_en["duration_sec"],
                "latent": ref_en["latent"].reshape(-1).tolist(),
                "pcm": ref_en["pcm"].tolist(),
            },
            {
                "name": "ar_F2",
                "text": text_ar,
                "lang": "ar",
                "voice": "F2",
                "text_ids": ref_ar["text_ids"],
                "duration_sec": ref_ar["duration_sec"],
                "latent": ref_ar["latent"].reshape(-1).tolist(),
                "pcm": ref_ar["pcm"].tolist(),
            },
        ],
    }
    Path(out_ref_json).write_text(json.dumps(fixture), encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Convert Supertone/supertonic-3 ONNX to Harmony Q4AU (model_kind=5)")
    ap.add_argument("--model-dir", type=Path, help="Local supertonic-3 directory containing onnx/ and voice_styles/")
    ap.add_argument("--out", type=Path, help="Output .q4aud path")
    ap.add_argument("--profile", choices=("q8_0", "f16", "f32"), default="q8_0")
    ap.add_argument("--synthetic-mini", action="store_true", help="Emit deterministic synthetic-mini .q4aud for CI/unit tests")
    ap.add_argument("--parity-json", type=Path, help="With --synthetic-mini, also write NumPy parity reference JSON")
    ap.add_argument("--dry-run", action="store_true", help="Print projected full 99.22M Q4AU byte budget")
    ap.add_argument("--inspect-hf", action="store_true", help="Inspect live supertone-oss-archive/supertonic-3 HF metadata")
    ap.add_argument("--self-test", action="store_true", help="Run built-in pack + verify + NumPy ref self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0
    if args.dry_run:
        print(json.dumps(dry_run_byte_budget(args.profile), indent=2))
        return 0
    if args.inspect_hf:
        print(json.dumps(inspect_hf_supertonic3(), indent=2))
        return 0
    if args.synthetic_mini:
        if not args.out:
            ap.error("--synthetic-mini requires --out")
        if args.parity_json:
            man = write_parity_fixture(args.out, args.parity_json, profile=args.profile)
        else:
            man = generate_synthetic_mini_supertonic3(args.out, profile=args.profile)
        print(json.dumps({k: v for k, v in man.items() if k != "tensors"}, indent=2))
        return 0
    if args.model_dir and args.out:
        man = convert_real_supertonic3(args.model_dir, args.out, profile=args.profile)
        print(json.dumps({k: v for k, v in man.items() if k != "tensors"}, indent=2))
        return 0

    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
