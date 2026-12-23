#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# Derived from Waraqa (Apache-2.0, Copyright 2026 iEasyBooks / Waraqa Contributors)
# and PaddleOCR PP-OCRv5 Mobile Det (Apache-2.0).
"""Pack Waraqa Reader (v1 / turath-h96) + PP-OCRv5 DBNet into a bare-metal Q4OCR001 (.q4ocr) container.

Supported Reader architectures (`--arch`):
  - `waraqa-v1` (default): `ieasybooks-org/waraqa` (`H=64`, `max_width=2048`, `d_model=384`,
    `n_heads=6`, `n_layers=6`, `ffn_dim=1536`, `~13.5 MB` Q8_ROW `.q4ocr`).
  - `waraqa-turath-h96`: `Manny8777/waraqa-turath-h96` Classical / Tashkeel Pro Pack
    (`H=96`, `max_width=3072`, `d_model=512`, `n_heads=8`, `n_layers=10`, `ffn_dim=2048`,
    `~33.1M` params -> `~32-34 MB` Q8_ROW `.q4ocr`).
  - `auto`: infers architecture directly from the Reader ONNX graph & metadata.

Pure-Python ONNX protobuf parser (zero onnx/onnxruntime runtime dependency):
  - Folds all BatchNormalization layers into preceding Conv / ConvTranspose weights & biases
    (0..8 stem BNs in Reader; 3 BNs in PP-OCRv5 DBNet) and folds PP-LCNetV3 pre-activation
    scalar learnable affine blocks directly into preceding Conv weights & biases.
  - Compiles PP-OCRv5 DBNet (526 raw ONNX nodes) into a compact, topologically ordered,
    liveness-register-allocated op-table (102 ops, 7 opcodes) with exact fused activations.
  - Quantizes heavy Conv2d and Linear weight matrices symmetrically per output channel to
    Q8_ROW (int8[M, K] + float32[M] scales) while keeping tiny/depthwise/ConvTranspose/
    LayerNorm/bias/3-channel-stem tensors in FP32 for near-lossless accuracy.
  - Emits a single 64-byte-aligned, mmap-friendly binary container ending with a 32-byte
    SHA-256 verification digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Q4OCR001 Binary Format Constants (must match SPEC_Q4OCR_V1.md 1:1)
# ---------------------------------------------------------------------------
Q4OCR_MAGIC = b"Q4OCR001"
Q4OCR_VERSION = 1
Q4OCR_FLAG_HAS_READER = 1 << 0
Q4OCR_FLAG_HAS_DBNET = 1 << 1
Q4OCR_FLAG_HAS_SHA256 = 1 << 2

Q4OCR_ALIGN = 64
Q4OCR_HEADER_SIZE = 256
Q4OCR_TENSOR_DESC_SIZE = 128
Q4OCR_DB_OP_SIZE = 64
Q4OCR_SHA256_SIZE = 32

Q4OCR_DTYPE_FP32 = 0
Q4OCR_DTYPE_Q8_ROW = 1

# DBNet opcodes
Q4OCR_DB_CONV2D = 1
Q4OCR_DB_CONV_TRANSPOSE = 2
Q4OCR_DB_GAP = 3
Q4OCR_DB_MUL_CH = 4
Q4OCR_DB_ADD = 5
Q4OCR_DB_RESIZE_NEAREST = 6
Q4OCR_DB_CONCAT = 7

# DBNet fused activation codes
Q4OCR_ACT_NONE = 0
Q4OCR_ACT_RELU = 1
Q4OCR_ACT_SIGMOID = 2
Q4OCR_ACT_HARDSIGMOID = 3
Q4OCR_ACT_HARDSWISH_AFFINE = 4

# Struct formats (little-endian, explicit natural alignment, zero implicit padding)
# Header layout (256 bytes exact, matching SPEC_Q4OCR_V1.md):
#   magic[8] (8s)
#   version (I), flags (I), total_file_bytes (Q)
#   line_height, max_width, pad_right, d_model, n_heads, n_layers, ffn_dim, n_classes, pos_kernel (9I), ln_eps (f)
#   db_long_side (I), db_threshold (f), db_box_threshold (f), db_unclip_ratio (f), db_min_size (I), db_max_candidates (I)
#   db_mean[3] (3f), db_std[3] (3f), db_num_slots (I), db_output_slot (I)
#   alphabet_offset (Q), alphabet_bytes (I), alphabet_count (I)
#   tensors_offset (Q), tensor_count (I), reserved0 (I)
#   db_ops_offset (Q), db_op_count (I), reserved1 (I)
#   payload_offset (Q), payload_bytes (Q)
#   model_version[32] (32s), reserved2[40] (40s)
HEADER_FMT = "<8sIIQ9IfIfffII3f3fIIQIIQIIQIIQQ32s40s"
TENSOR_DESC_FMT = "<64sII4IQQQQII"
DB_OP_FMT = "<BBBBHH4Hii4H4HffI3I"

assert struct.calcsize(HEADER_FMT) == Q4OCR_HEADER_SIZE, struct.calcsize(HEADER_FMT)
assert struct.calcsize(TENSOR_DESC_FMT) == Q4OCR_TENSOR_DESC_SIZE, struct.calcsize(TENSOR_DESC_FMT)
assert struct.calcsize(DB_OP_FMT) == Q4OCR_DB_OP_SIZE, struct.calcsize(DB_OP_FMT)

# Quantization policy threshold for DBNet group=1 Conv2d (elements)
DBNET_Q8_MIN_ELEMS = 4096

# Supported Waraqa Reader architecture presets (Apache-2.0)
ARCH_PRESETS: dict[str, dict[str, Any]] = {
    "waraqa-v1": {
        "line_height": 64,
        "max_width": 2048,
        "d_model": 384,
        "n_heads": 6,
        "n_layers": 6,
        "ffn_dim": 1536,
        "default_version_tag": "waraqa-v1-q8row",
        "default_out_name": "waraqa_v1_q8.q4ocr",
        "default_reader_onnx": "v1.onnx",
    },
    "waraqa-turath-h96": {
        "line_height": 96,
        "max_width": 3072,
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 10,
        "ffn_dim": 2048,
        "default_version_tag": "waraqa-turath-h96-q8row",
        "default_out_name": "waraqa_turath_h96_q8.q4ocr",
        "default_reader_onnx": "waraqa-turath-h96-fp32.onnx",
    },
}
SUPPORTED_ARCHES = ("waraqa-v1", "waraqa-turath-h96", "auto")


def infer_reader_arch_name(reader_cfg: dict[str, Any]) -> str:
    """Identify canonical preset name matching detected Reader dimensions."""
    for name, spec in ARCH_PRESETS.items():
        if (
            int(reader_cfg["line_height"]) == spec["line_height"]
            and int(reader_cfg["d_model"]) == spec["d_model"]
            and int(reader_cfg["n_layers"]) == spec["n_layers"]
        ):
            return name
    return f"waraqa-h{reader_cfg['line_height']}-l{reader_cfg['n_layers']}"


# ---------------------------------------------------------------------------
# Pure-Python ONNX Protobuf Reader (Zero External Dependencies)
# ---------------------------------------------------------------------------
_ONNX_DTYPE_TO_NP = {
    1: np.float32,
    2: np.uint8,
    3: np.int8,
    4: np.uint16,
    5: np.int16,
    6: np.int32,
    7: np.int64,
    10: np.float16,
    11: np.float64,
}


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _iter_fields(buf: bytes | memoryview, start: int = 0, end: int | None = None):
    if end is None:
        end = len(buf)
    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            yield field, wt, v
        elif wt == 1:
            v = buf[pos : pos + 8]
            pos += 8
            yield field, wt, v
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            v = buf[pos : pos + ln]
            pos += ln
            yield field, wt, v
        elif wt == 5:
            v = buf[pos : pos + 4]
            pos += 4
            yield field, wt, v
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wt}")


def _to_signed64(u: int) -> int:
    return u if u < (1 << 63) else u - (1 << 64)


def _parse_tensor_proto(raw: bytes | memoryview) -> tuple[str, list[int], int, np.ndarray | None]:
    dims: list[int] = []
    dtype = 0
    name = ""
    raw_data: bytes | memoryview | None = None
    float_data: list[float] = []
    int32_data: list[int] = []
    int64_data: list[int] = []
    for f, wt, v in _iter_fields(raw):
        if f == 1:
            if wt == 0:
                dims.append(_to_signed64(v))
            elif wt == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    dims.append(_to_signed64(x))
        elif f == 2:
            dtype = v
        elif f == 4:
            if wt == 5:
                float_data.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                float_data.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif f == 5:
            if wt == 0:
                int32_data.append(_to_signed64(v))
            elif wt == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    int32_data.append(_to_signed64(x))
        elif f == 7:
            if wt == 0:
                int64_data.append(_to_signed64(v))
            elif wt == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    int64_data.append(_to_signed64(x))
        elif f == 8:
            name = bytes(v).decode("utf-8")
        elif f == 9:
            raw_data = v
    np_dt = _ONNX_DTYPE_TO_NP.get(dtype)
    arr = None
    if np_dt is not None:
        if raw_data is not None:
            arr = np.frombuffer(raw_data, dtype=np_dt).copy().reshape(dims)
        elif float_data:
            arr = np.array(float_data, dtype=np_dt).reshape(dims)
        elif int64_data:
            arr = np.array(int64_data, dtype=np_dt).reshape(dims)
        elif int32_data:
            arr = np.array(int32_data, dtype=np_dt).reshape(dims)
    return name, dims, dtype, arr


def _parse_attr_proto(raw: bytes | memoryview) -> tuple[str, Any]:
    name = ""
    atype = 0
    fval = ival = sval = tval = None
    floats: list[float] = []
    ints: list[int] = []
    for f, wt, v in _iter_fields(raw):
        if f == 1:
            name = bytes(v).decode("utf-8")
        elif f == 2:
            fval = struct.unpack("<f", v)[0]
        elif f == 3:
            ival = _to_signed64(v)
        elif f == 4:
            sval = bytes(v).decode("utf-8", errors="replace")
        elif f == 5:
            tval = _parse_tensor_proto(v)
        elif f == 7:
            if wt == 5:
                floats.append(struct.unpack("<f", v)[0])
            elif wt == 2:
                floats.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif f == 8:
            if wt == 0:
                ints.append(_to_signed64(v))
            elif wt == 2:
                p = 0
                while p < len(v):
                    x, p = _read_varint(v, p)
                    ints.append(_to_signed64(x))
        elif f == 20:
            atype = v
    val_map = {1: fval, 2: ival, 3: sval, 4: tval, 6: floats, 7: ints}
    return name, val_map.get(atype)


def _parse_node_proto(raw: bytes | memoryview) -> dict[str, Any]:
    inputs: list[str] = []
    outputs: list[str] = []
    name = ""
    op = ""
    attrs: dict[str, Any] = {}
    for f, wt, v in _iter_fields(raw):
        if f == 1:
            inputs.append(bytes(v).decode("utf-8"))
        elif f == 2:
            outputs.append(bytes(v).decode("utf-8"))
        elif f == 3:
            name = bytes(v).decode("utf-8")
        elif f == 4:
            op = bytes(v).decode("utf-8")
        elif f == 5:
            an, av = _parse_attr_proto(v)
            attrs[an] = av
    return {"op": op, "name": name, "in": inputs, "out": outputs, "attrs": attrs}


def parse_onnx_model(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Parse an ONNX protobuf file into (metadata_props, initializers, nodes)."""
    buf = memoryview(path.read_bytes())
    meta: dict[str, str] = {}
    graph_raw: memoryview | None = None
    for f, wt, v in _iter_fields(buf):
        if f == 7:
            graph_raw = v
        elif f == 14:
            k = val = ""
            for kf, _kwt, kv in _iter_fields(v):
                if kf == 1:
                    k = bytes(kv).decode("utf-8")
                elif kf == 2:
                    val = bytes(kv).decode("utf-8")
            meta[k] = val
    if graph_raw is None:
        raise ValueError(f"ONNX file missing graph field: {path}")
    nodes: list[dict[str, Any]] = []
    inits: dict[str, np.ndarray] = {}
    for f, _wt, v in _iter_fields(graph_raw):
        if f == 1:
            nodes.append(_parse_node_proto(v))
        elif f == 5:
            tname, _dims, _dt, arr = _parse_tensor_proto(v)
            if arr is not None:
                inits[tname] = arr
    return meta, inits, nodes


# ---------------------------------------------------------------------------
# Quantization & Alignment Helpers
# ---------------------------------------------------------------------------
def align_up(n: int, align: int = Q4OCR_ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def quantize_q8_row(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-channel (axis 0) INT8 quantization with FP32 scales."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    m = w.shape[0]
    flat = w.reshape(m, -1)
    amax = np.max(np.abs(flat), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(w.shape), np.ascontiguousarray(scale, dtype=np.float32)


def _validate_finite(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in tensor '{name}'")


# ---------------------------------------------------------------------------
# Reader Extraction (Waraqa v1 / Turath H=96) — Graph Tracing + BN Folding
# ---------------------------------------------------------------------------
def extract_reader_tensors(
    v1_path: Path,
    arch: str = "auto",
) -> tuple[dict[str, Any], list[str], list[tuple[str, np.ndarray, int]]]:
    """Extract canonical Reader tensors (with all stem BNs folded) from a Waraqa Reader ONNX.

    Supports both default `waraqa-v1` (H=64, d=384, 6L) and `waraqa-turath-h96`
    (H=96, max_width=3072, d=512, n_heads=8, 10L, ffn=2048), or `auto` detection.
    Returns (reader_cfg, alphabet, [(name, fp32_array, target_dtype), ...]).
    """
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported --arch '{arch}'; expected one of {SUPPORTED_ARCHES}")
    preset = ARCH_PRESETS.get(arch)

    meta, inits, nodes = parse_onnx_model(v1_path)
    alphabet: list[str] = json.loads(meta["alphabet"])
    line_height = int(meta.get("line_height", preset["line_height"] if preset else 64))
    max_width = int(meta.get("max_width", preset["max_width"] if preset else 2048))
    if line_height <= 0 or (line_height % 8) != 0:
        raise ValueError(f"Reader line_height={line_height} must be a positive multiple of 8")

    # Trace Cast(fp16 -> fp32) outputs back to their initializer arrays & graph edges
    resolved: dict[str, np.ndarray] = {k: v.astype(np.float32) for k, v in inits.items()}
    passthrough_src: dict[str, str] = {}
    for n in nodes:
        if n["op"] in ("Cast", "Identity"):
            if n["in"] and n["out"]:
                passthrough_src[n["out"][0]] = n["in"][0]
                if n["in"][0] in resolved:
                    resolved[n["out"][0]] = resolved[n["in"][0]].astype(np.float32)

    def _trace_src(tname: str) -> str:
        cur = tname
        seen: set[str] = set()
        while cur in passthrough_src and cur not in seen:
            seen.add(cur)
            cur = passthrough_src[cur]
        return cur

    # Identify key ops by graph order (robust against ONNX auto-generated val_* names):
    #   Conv nodes (9): stem.0, stem.3, stem.6, stem.9.a.0, stem.9.a.3, stem.10,
    #                   stem.13.a.0, stem.13.a.3, pos(1D depthwise k=9)
    #   BatchNormalization nodes (0..8): any unfolded stem BNs matched by producer Conv
    #   LayerNormalization nodes (2*n_layers + 1): per-layer norm1/norm2 + final norm
    #   Standard export: Gemm nodes (n_layers, out_proj) + Weight MatMuls (1 + 3*n_layers + 1)
    #   Alt MatMul export: Gemm nodes (0) + Weight MatMuls (1 + 4*n_layers + 1)
    conv_nodes = [n for n in nodes if n["op"] == "Conv"]
    bn_nodes = [n for n in nodes if n["op"] == "BatchNormalization"]
    gemm_nodes = [n for n in nodes if n["op"] == "Gemm"]
    ln_nodes = [n for n in nodes if n["op"] == "LayerNormalization"]
    weight_matmuls = [n for n in nodes if n["op"] == "MatMul" and n["in"][1] in resolved]

    if len(conv_nodes) != 9:
        raise ValueError(f"Expected 9 Conv nodes in Waraqa Reader ONNX, got {len(conv_nodes)}")
    if len(ln_nodes) < 3 or ((len(ln_nodes) - 1) % 2) != 0:
        raise ValueError(f"Expected 2*n_layers+1 LayerNorms, got {len(ln_nodes)}")

    n_layers = (len(ln_nodes) - 1) // 2
    if not (1 <= n_layers <= 32):
        raise ValueError(f"Unsupported Transformer layer count {n_layers} (must be 1..32)")

    use_gemm_out_proj = len(gemm_nodes) > 0
    if use_gemm_out_proj:
        if len(gemm_nodes) != n_layers:
            raise ValueError(f"Expected {n_layers} Gemm out_proj nodes, got {len(gemm_nodes)}")
        if len(weight_matmuls) != 1 + 3 * n_layers + 1:
            raise ValueError(f"Expected {2 + 3 * n_layers} weight MatMuls, got {len(weight_matmuls)}")
    else:
        if len(weight_matmuls) != 1 + 4 * n_layers + 1:
            raise ValueError(
                f"Expected {2 + 4 * n_layers} weight MatMuls (no-Gemm export), got {len(weight_matmuls)}"
            )

    def _get_conv_wb(cn: dict[str, Any], bn: dict[str, Any] | None = None) -> tuple[np.ndarray, np.ndarray]:
        w = resolved[cn["in"][1]].copy()
        b = resolved[cn["in"][2]].reshape(-1).copy() if len(cn["in"]) > 2 else np.zeros(w.shape[0], np.float32)
        if bn is not None:
            gamma = resolved[bn["in"][1]].reshape(-1)
            beta = resolved[bn["in"][2]].reshape(-1)
            mean = resolved[bn["in"][3]].reshape(-1)
            var = resolved[bn["in"][4]].reshape(-1)
            eps = float(bn["attrs"].get("epsilon", 1e-5))
            sc = gamma / np.sqrt(var + eps)
            w = (w * sc[:, None, None, None]).astype(np.float32)
            b = ((b - mean) * sc + beta).astype(np.float32)
        return w, b

    # Match 0..8 unfolded stem BatchNormalization nodes to their exact producer stem Conv
    stem_out_to_idx = {conv_nodes[idx]["out"][0]: idx for idx in range(8)}
    stem_bn: list[dict[str, Any] | None] = [None] * 8
    for bn in bn_nodes:
        src = _trace_src(bn["in"][0])
        if src not in stem_out_to_idx:
            raise ValueError(f"Unexpected BatchNormalization not directly following a stem Conv: {bn['name']}")
        cidx = stem_out_to_idx[src]
        if stem_bn[cidx] is not None:
            raise ValueError(f"Duplicate BatchNormalization attached to stem conv[{cidx}]")
        stem_bn[cidx] = bn

    # Helper to find bias Add right after a MatMul output
    add_by_in0: dict[str, np.ndarray] = {}
    for n in nodes:
        if n["op"] == "Add":
            if n["in"][1] in resolved:
                add_by_in0[n["in"][0]] = resolved[n["in"][1]].reshape(-1)
                add_by_in0[_trace_src(n["in"][0])] = resolved[n["in"][1]].reshape(-1)
            elif n["in"][0] in resolved:
                add_by_in0[n["in"][1]] = resolved[n["in"][0]].reshape(-1)
                add_by_in0[_trace_src(n["in"][1])] = resolved[n["in"][0]].reshape(-1)

    tensors: list[tuple[str, np.ndarray, int]] = []
    stem_specs = [
        ("reader.stem.0", 0, Q4OCR_DTYPE_FP32),  # tiny [32,1,3,3] = 1.15 KiB -> FP32!
        ("reader.stem.3", 1, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.6", 2, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.9.a0", 3, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.9.a3", 4, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.10", 5, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.13.a0", 6, Q4OCR_DTYPE_Q8_ROW),
        ("reader.stem.13.a3", 7, Q4OCR_DTYPE_Q8_ROW),
    ]
    for prefix, cidx, w_dt in stem_specs:
        w, b = _get_conv_wb(conv_nodes[cidx], stem_bn[cidx])
        tensors.append((f"{prefix}.w", w, w_dt))
        tensors.append((f"{prefix}.b", b, Q4OCR_DTYPE_FP32))

    # proj: Linear(128*(H//8) -> d_model) -> store canonical [out=d_model, in=128*(H//8)]
    proj_mm = weight_matmuls[0]
    proj_w = np.ascontiguousarray(resolved[proj_mm["in"][1]].T, dtype=np.float32)
    proj_b = add_by_in0[proj_mm["out"][0]].copy()
    d_model = int(proj_w.shape[0])
    expected_fdim = 128 * (line_height // 8)
    if int(proj_w.shape[1]) != expected_fdim:
        raise ValueError(
            f"Reader proj input dim {proj_w.shape[1]} != 128*(line_height//8)={expected_fdim} "
            f"(line_height={line_height})"
        )
    if d_model <= 0 or (d_model % 64) != 0:
        raise ValueError(f"Reader d_model={d_model} must be a positive multiple of 64")
    tensors.append(("reader.proj.w", proj_w, Q4OCR_DTYPE_Q8_ROW))
    tensors.append(("reader.proj.b", proj_b, Q4OCR_DTYPE_FP32))

    # pos: depthwise Conv1d(d_model, d_model, k=9, groups=d_model) -> FP32
    pos_w, pos_b = _get_conv_wb(conv_nodes[8], None)
    pos_kernel = int(pos_w.shape[2])
    tensors.append(("reader.pos.w", pos_w, Q4OCR_DTYPE_FP32))
    tensors.append(("reader.pos.b", pos_b, Q4OCR_DTYPE_FP32))

    # Transformer Encoder layers (6L for waraqa-v1; 10L for waraqa-turath-h96)
    ffn_dim = 0
    for i in range(n_layers):
        ln1 = ln_nodes[2 * i]
        ln2 = ln_nodes[2 * i + 1]
        if use_gemm_out_proj:
            in_mm = weight_matmuls[1 + 3 * i]
            lin1_mm = weight_matmuls[1 + 3 * i + 1]
            lin2_mm = weight_matmuls[1 + 3 * i + 2]
            out_gm = gemm_nodes[i]
            out_raw = resolved[out_gm["in"][1]]
            trans_b = int(out_gm["attrs"].get("transB", 0))
            out_w = np.ascontiguousarray(out_raw if trans_b == 1 else out_raw.T, dtype=np.float32)
            out_b = resolved[out_gm["in"][2]].reshape(-1).copy()
        else:
            in_mm = weight_matmuls[1 + 4 * i]
            out_mm = weight_matmuls[1 + 4 * i + 1]
            lin1_mm = weight_matmuls[1 + 4 * i + 2]
            lin2_mm = weight_matmuls[1 + 4 * i + 3]
            out_w = np.ascontiguousarray(resolved[out_mm["in"][1]].T, dtype=np.float32)
            out_b = add_by_in0[out_mm["out"][0]].copy()

        in_w = np.ascontiguousarray(resolved[in_mm["in"][1]].T, dtype=np.float32)  # [3*d, d]
        in_b = add_by_in0[in_mm["out"][0]].copy()
        lin1_w = np.ascontiguousarray(resolved[lin1_mm["in"][1]].T, dtype=np.float32)  # [ffn, d]
        lin1_b = add_by_in0[lin1_mm["out"][0]].copy()
        lin2_w = np.ascontiguousarray(resolved[lin2_mm["in"][1]].T, dtype=np.float32)  # [d, ffn]
        lin2_b = add_by_in0[lin2_mm["out"][0]].copy()
        ffn_dim = int(lin1_w.shape[0])

        pfx = f"reader.enc.{i}"
        tensors.extend(
            [
                (f"{pfx}.norm1.w", resolved[ln1["in"][1]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
                (f"{pfx}.norm1.b", resolved[ln1["in"][2]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
                (f"{pfx}.in_proj.w", in_w, Q4OCR_DTYPE_Q8_ROW),
                (f"{pfx}.in_proj.b", in_b, Q4OCR_DTYPE_FP32),
                (f"{pfx}.out_proj.w", out_w, Q4OCR_DTYPE_Q8_ROW),
                (f"{pfx}.out_proj.b", out_b, Q4OCR_DTYPE_FP32),
                (f"{pfx}.norm2.w", resolved[ln2["in"][1]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
                (f"{pfx}.norm2.b", resolved[ln2["in"][2]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
                (f"{pfx}.lin1.w", lin1_w, Q4OCR_DTYPE_Q8_ROW),
                (f"{pfx}.lin1.b", lin1_b, Q4OCR_DTYPE_FP32),
                (f"{pfx}.lin2.w", lin2_w, Q4OCR_DTYPE_Q8_ROW),
                (f"{pfx}.lin2.b", lin2_b, Q4OCR_DTYPE_FP32),
            ]
        )

    # Final LayerNorm + CTC Head
    final_ln = ln_nodes[2 * n_layers]
    head_mm = weight_matmuls[-1]
    head_w = np.ascontiguousarray(resolved[head_mm["in"][1]].T, dtype=np.float32)  # [n_classes, d]
    head_b = add_by_in0[head_mm["out"][0]].copy()
    n_classes = int(head_w.shape[0])
    if n_classes != len(alphabet) + 1:
        raise ValueError(f"Head n_classes={n_classes} != len(alphabet)+1={len(alphabet) + 1}")

    tensors.extend(
        [
            ("reader.norm.w", resolved[final_ln["in"][1]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
            ("reader.norm.b", resolved[final_ln["in"][2]].reshape(-1).copy(), Q4OCR_DTYPE_FP32),
            ("reader.head.w", head_w, Q4OCR_DTYPE_Q8_ROW),
            ("reader.head.b", head_b, Q4OCR_DTYPE_FP32),
        ]
    )

    # Infer n_heads from head_dim == 64 (standard across Waraqa v1 and Turath H=96)
    n_heads = d_model // 64
    ln_eps = float(ln_nodes[0]["attrs"].get("epsilon", 1e-5))
    reader_cfg = {
        "line_height": line_height,
        "max_width": max_width,
        "pad_right": 16,
        "d_model": d_model,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "ffn_dim": ffn_dim,
        "n_classes": n_classes,
        "pos_kernel": pos_kernel,
        "ln_eps": ln_eps,
    }
    if preset is not None:
        for field in ("line_height", "d_model", "n_heads", "n_layers", "ffn_dim"):
            if int(reader_cfg[field]) != int(preset[field]):
                raise ValueError(
                    f"--arch {arch} expects {field}={preset[field]}, but ONNX has {field}={reader_cfg[field]}"
                )
    return reader_cfg, alphabet, tensors


# ---------------------------------------------------------------------------
# DBNet Compiler (lines.onnx) — Fold BN/LAB + Liveness Slot Allocation
# ---------------------------------------------------------------------------
def compile_dbnet_graph(
    lines_path: Path,
    q8_min_elems: int = DBNET_Q8_MIN_ELEMS,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[tuple[str, np.ndarray, int]]]:
    """Compile PP-OCRv5 DBNet lines.onnx into compact fused ops + tensors.

    Returns (db_cfg, compiled_ops, [(tensor_name, fp32_array, target_dtype), ...]).
    """
    _meta, inits, raw_nodes = parse_onnx_model(lines_path)

    # Step 1: Resolve Identity aliases
    alias: dict[str, str] = {}

    def canon(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    nodes: list[dict[str, Any]] = []
    for n in raw_nodes:
        if n["op"] == "Identity":
            alias[n["out"][0]] = canon(n["in"][0])
        else:
            n2 = dict(n)
            n2["in"] = [canon(x) for x in n["in"]]
            nodes.append(n2)

    consumers: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        for inp in n["in"]:
            consumers.setdefault(inp, []).append(idx)

    def is_init(name: str) -> bool:
        return name in inits

    def get_init(name: str) -> np.ndarray:
        return inits[name].astype(np.float32)

    # Step 2: Fuse Conv/ConvTranspose + Bias + BN + Pre-Affine + Activation (+ Post-HardSwish Affine)
    fused_ops: list[dict[str, Any]] = []
    skip: set[int] = set()
    for i, n in enumerate(nodes):
        if i in skip:
            continue
        op = n["op"]
        if op in ("Conv", "ConvTranspose"):
            x_in = n["in"][0]
            w = get_init(n["in"][1]).copy()
            a = n["attrs"]
            c_out = int(w.shape[0] if op == "Conv" else w.shape[1])
            b = get_init(n["in"][2]).reshape(-1).copy() if len(n["in"]) > 2 else np.zeros(c_out, np.float32)
            cur = n["out"][0]
            act = Q4OCR_ACT_NONE
            p0 = 0.0
            p1 = 0.0

            while True:
                cs = consumers.get(cur, [])
                if len(cs) != 1:
                    break
                ci = cs[0]
                cn = nodes[ci]
                cop = cn["op"]
                if cop == "Add" and act == Q4OCR_ACT_NONE:
                    other = cn["in"][1] if cn["in"][0] == cur else cn["in"][0]
                    if is_init(other):
                        ov = get_init(other)
                        if ov.size == c_out:
                            b = b + ov.reshape(-1)
                            skip.add(ci)
                            cur = cn["out"][0]
                            continue
                        if ov.size == 1:
                            b = b + float(ov.reshape(-1)[0])
                            skip.add(ci)
                            cur = cn["out"][0]
                            continue
                    break
                if cop == "BatchNormalization" and act == Q4OCR_ACT_NONE:
                    gamma = get_init(cn["in"][1]).reshape(-1)
                    beta = get_init(cn["in"][2]).reshape(-1)
                    mean = get_init(cn["in"][3]).reshape(-1)
                    var = get_init(cn["in"][4]).reshape(-1)
                    eps = float(cn["attrs"].get("epsilon", 1e-5))
                    sc = gamma / np.sqrt(var + eps)
                    if op == "Conv":
                        w = (w * sc[:, None, None, None]).astype(np.float32)
                    else:
                        w = (w * sc[None, :, None, None]).astype(np.float32)
                    b = ((b - mean) * sc + beta).astype(np.float32)
                    skip.add(ci)
                    cur = cn["out"][0]
                    continue
                if cop == "Mul" and act == Q4OCR_ACT_NONE:
                    other = cn["in"][1] if cn["in"][0] == cur else cn["in"][0]
                    if is_init(other) and get_init(other).size == 1:
                        sv = float(get_init(other).reshape(-1)[0])
                        w = (w * sv).astype(np.float32)
                        b = (b * sv).astype(np.float32)
                        skip.add(ci)
                        cur = cn["out"][0]
                        continue
                    break
                if cop == "Relu" and act == Q4OCR_ACT_NONE:
                    act = Q4OCR_ACT_RELU
                    skip.add(ci)
                    cur = cn["out"][0]
                    continue
                if cop == "Sigmoid" and act == Q4OCR_ACT_NONE:
                    act = Q4OCR_ACT_SIGMOID
                    skip.add(ci)
                    cur = cn["out"][0]
                    continue
                if cop == "HardSigmoid" and act == Q4OCR_ACT_NONE:
                    act = Q4OCR_ACT_HARDSIGMOID
                    p0 = float(cn["attrs"].get("alpha", 0.2))
                    p1 = float(cn["attrs"].get("beta", 0.5))
                    skip.add(ci)
                    cur = cn["out"][0]
                    continue
                break

            # Detect HardSwish: y = cur * HardSigmoid(cur; 1/6, 0.5), optionally followed by scalar a2*y + b2
            if act == Q4OCR_ACT_NONE:
                cs = consumers.get(cur, [])
                if len(cs) == 2:
                    na, nb = nodes[cs[0]], nodes[cs[1]]
                    if na["op"] == "HardSigmoid" and nb["op"] == "Mul":
                        hi, mi = cs[0], cs[1]
                    elif nb["op"] == "HardSigmoid" and na["op"] == "Mul":
                        hi, mi = cs[1], cs[0]
                    else:
                        hi = mi = -1
                    if hi >= 0 and nodes[hi]["out"][0] in nodes[mi]["in"] and cur in nodes[mi]["in"]:
                        ha = float(nodes[hi]["attrs"].get("alpha", 1.0 / 6.0))
                        hb = float(nodes[hi]["attrs"].get("beta", 0.5))
                        if abs(ha - 1.0 / 6.0) > 1e-4 or abs(hb - 0.5) > 1e-4:
                            raise ValueError(f"Unexpected HardSwish HardSigmoid params: alpha={ha}, beta={hb}")
                        skip.add(hi)
                        skip.add(mi)
                        cur = nodes[mi]["out"][0]
                        act = Q4OCR_ACT_HARDSWISH_AFFINE
                        p0, p1 = 1.0, 0.0
                        cs2 = consumers.get(cur, [])
                        if len(cs2) == 1 and nodes[cs2[0]]["op"] == "Mul":
                            mn = nodes[cs2[0]]
                            other = mn["in"][1] if mn["in"][0] == cur else mn["in"][0]
                            if is_init(other) and get_init(other).size == 1:
                                p0 = float(get_init(other).reshape(-1)[0])
                                skip.add(cs2[0])
                                cur = mn["out"][0]
                                cs3 = consumers.get(cur, [])
                                if len(cs3) == 1 and nodes[cs3[0]]["op"] == "Add":
                                    an = nodes[cs3[0]]
                                    other2 = an["in"][1] if an["in"][0] == cur else an["in"][0]
                                    if is_init(other2) and get_init(other2).size == 1:
                                        p1 = float(get_init(other2).reshape(-1)[0])
                                        skip.add(cs3[0])
                                        cur = an["out"][0]

            groups = int(a.get("group", 1))
            in_c = int(w.shape[1] * groups if op == "Conv" else w.shape[0])
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_CONV2D if op == "Conv" else Q4OCR_DB_CONV_TRANSPOSE,
                    "act": act,
                    "in": [x_in],
                    "out": cur,
                    "w": w,
                    "b": b,
                    "kh": int(a["kernel_shape"][0]),
                    "kw": int(a["kernel_shape"][1]),
                    "sh": int(a["strides"][0]),
                    "sw": int(a["strides"][1]),
                    "pad_h": int(a["pads"][0]),
                    "pad_w": int(a["pads"][1]),
                    "groups": groups,
                    "in_c": in_c,
                    "out_c": c_out,
                    "scale": 0,
                    "act_p0": p0,
                    "act_p1": p1,
                }
            )
        elif op == "GlobalAveragePool":
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_GAP,
                    "act": Q4OCR_ACT_NONE,
                    "in": [n["in"][0]],
                    "out": n["out"][0],
                    "scale": 0,
                    "act_p0": 0.0,
                    "act_p1": 0.0,
                }
            )
        elif op == "Mul":
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_MUL_CH,
                    "act": Q4OCR_ACT_NONE,
                    "in": [n["in"][0], n["in"][1]],
                    "out": n["out"][0],
                    "scale": 0,
                    "act_p0": 0.0,
                    "act_p1": 0.0,
                }
            )
        elif op == "Add":
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_ADD,
                    "act": Q4OCR_ACT_NONE,
                    "in": [n["in"][0], n["in"][1]],
                    "out": n["out"][0],
                    "scale": 0,
                    "act_p0": 0.0,
                    "act_p1": 0.0,
                }
            )
        elif op == "Resize":
            sc = int(round(float(get_init(n["in"][2])[2])))
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_RESIZE_NEAREST,
                    "act": Q4OCR_ACT_NONE,
                    "in": [n["in"][0]],
                    "out": n["out"][0],
                    "scale": sc,
                    "act_p0": 0.0,
                    "act_p1": 0.0,
                }
            )
        elif op == "Concat":
            if len(n["in"]) > 4:
                raise ValueError(f"DBNet Concat has >4 inputs: {len(n['in'])}")
            fused_ops.append(
                {
                    "opcode": Q4OCR_DB_CONCAT,
                    "act": Q4OCR_ACT_NONE,
                    "in": list(n["in"]),
                    "out": n["out"][0],
                    "scale": 0,
                    "act_p0": 0.0,
                    "act_p1": 0.0,
                }
            )
        else:
            raise ValueError(f"Unexpected unfused DBNet op at index {i}: {n}")

    # Step 3: Propagate exact channel counts & run static liveness slot allocation!
    # Slot 0 is always the DBNet input tensor ("x").
    channels_of: dict[str, int] = {"x": 3}
    for o in fused_ops:
        oc = o["opcode"]
        if oc in (Q4OCR_DB_CONV2D, Q4OCR_DB_CONV_TRANSPOSE):
            if channels_of[o["in"][0]] != o["in_c"]:
                raise ValueError(
                    f"Channel mismatch on {o['out']}: expected {o['in_c']}, got {channels_of[o['in'][0]]}"
                )
            channels_of[o["out"]] = o["out_c"]
        elif oc in (Q4OCR_DB_GAP, Q4OCR_DB_RESIZE_NEAREST):
            c = channels_of[o["in"][0]]
            o["in_c"] = c
            o["out_c"] = c
            channels_of[o["out"]] = c
        elif oc in (Q4OCR_DB_MUL_CH, Q4OCR_DB_ADD):
            c0 = channels_of[o["in"][0]]
            c1 = channels_of[o["in"][1]]
            if c0 != c1:
                raise ValueError(f"Channel mismatch on binary op {o['out']}: {c0} vs {c1}")
            o["in_c"] = c0
            o["out_c"] = c0
            channels_of[o["out"]] = c0
        elif oc == Q4OCR_DB_CONCAT:
            tot_c = sum(channels_of[nm] for nm in o["in"])
            o["in_c"] = channels_of[o["in"][0]]
            o["out_c"] = tot_c
            channels_of[o["out"]] = tot_c

    # Liveness: find last consumer op index for every tensor name
    last_use: dict[str, int] = {}
    for op_i, o in enumerate(fused_ops):
        for inp in o["in"]:
            last_use[inp] = op_i
    output_name = fused_ops[-1]["out"]
    last_use[output_name] = len(fused_ops)  # stays live past end of graph

    # Allocate reusable slots such that out_slot NEVER aliases any in_slot of the same op
    name_to_slot: dict[str, int] = {"x": 0}
    live_slots: set[int] = {0}
    max_slot = 0

    for op_i, o in enumerate(fused_ops):
        in_slots = [name_to_slot[nm] for nm in o["in"]]
        # Choose smallest free slot (not in live_slots -> guaranteed disjoint from in_slots!)
        out_slot = 0
        while out_slot in live_slots:
            out_slot += 1
        max_slot = max(max_slot, out_slot)
        live_slots.add(out_slot)
        name_to_slot[o["out"]] = out_slot

        # Free input slots whose last use is this op (and record exact free_mask)
        free_mask = 0
        for nm, sl in zip(o["in"], in_slots):
            if last_use.get(nm, -1) == op_i:
                live_slots.discard(sl)
                if sl < 32:
                    free_mask |= 1 << sl

        o["in_slots"] = in_slots
        o["out_slot"] = out_slot
        o["free_mask"] = free_mask

    # Static verification of slot liveness & non-aliasing invariants
    sim_live = {0}
    for op_i, o in enumerate(fused_ops):
        for sl in o["in_slots"]:
            if sl not in sim_live:
                raise AssertionError(f"DBNet op[{op_i}] reads dead/uninitialized slot {sl}")
        if o["out_slot"] in o["in_slots"]:
            raise AssertionError(f"DBNet op[{op_i}] aliases out_slot={o['out_slot']} with in_slots={o['in_slots']}")
        if o["out_slot"] in sim_live:
            raise AssertionError(f"DBNet op[{op_i}] overwrites live slot {o['out_slot']}")
        sim_live.add(o["out_slot"])
        for sl in range(32):
            if o["free_mask"] & (1 << sl):
                sim_live.discard(sl)

    num_slots = max_slot + 1
    if num_slots > 32:
        raise ValueError(f"DBNet slot count {num_slots} exceeds 32-bit free_mask")
    output_slot = name_to_slot[output_name]

    # Step 4: Emit DBNet weight/bias tensors with Q8_ROW policy
    db_tensors: list[tuple[str, np.ndarray, int]] = []
    for op_i, o in enumerate(fused_ops):
        if o["opcode"] in (Q4OCR_DB_CONV2D, Q4OCR_DB_CONV_TRANSPOSE):
            w = o["w"]
            b = o["b"]
            is_q8 = (
                o["opcode"] == Q4OCR_DB_CONV2D
                and o["groups"] == 1
                and w.size >= q8_min_elems
                and int(w.shape[1]) != 3
            )
            w_name = f"db.op{op_i:03d}.w"
            b_name = f"db.op{op_i:03d}.b"
            o["w_name"] = w_name
            o["b_name"] = b_name
            db_tensors.append((w_name, w, Q4OCR_DTYPE_Q8_ROW if is_q8 else Q4OCR_DTYPE_FP32))
            db_tensors.append((b_name, b, Q4OCR_DTYPE_FP32))
        else:
            o["w_name"] = None
            o["b_name"] = None

    db_cfg = {
        "long_side": 960,
        "threshold": 0.3,
        "box_threshold": 0.6,
        "unclip_ratio": 1.5,
        "min_size": 3,
        "max_candidates": 1000,
        "mean": (0.485, 0.456, 0.406),
        "std": (0.229, 0.224, 0.225),
        "num_slots": num_slots,
        "output_slot": output_slot,
    }
    return db_cfg, fused_ops, db_tensors


# ---------------------------------------------------------------------------
# Q4OCR001 Container Writer & Self-Verifier
# ---------------------------------------------------------------------------
def build_alphabet_blob(alphabet: list[str]) -> bytes:
    """Serialize UTF-8 alphabet as uint32 offsets[N+1] + concatenated UTF-8 bytes + NUL."""
    encoded = [s.encode("utf-8") for s in alphabet]
    offsets = [0]
    for b in encoded:
        offsets.append(offsets[-1] + len(b))
    hdr = struct.pack(f"<{len(offsets)}I", *offsets)
    return hdr + b"".join(encoded) + b"\x00"


def pack_q4ocr(
    v1_path: Path,
    lines_path: Path,
    out_path: Path,
    model_version: str | None = None,
    q8_min_elems: int = DBNET_Q8_MIN_ELEMS,
    arch: str = "auto",
) -> dict[str, Any]:
    """Pack Reader ONNX (Waraqa v1 or Turath H=96) + lines.onnx into out_path (.q4ocr)."""
    reader_cfg, alphabet, reader_tensors = extract_reader_tensors(v1_path, arch=arch)
    detected_arch = infer_reader_arch_name(reader_cfg)
    if model_version is None:
        if arch in ARCH_PRESETS:
            model_version = ARCH_PRESETS[arch]["default_version_tag"]
        elif detected_arch in ARCH_PRESETS:
            model_version = ARCH_PRESETS[detected_arch]["default_version_tag"]
        else:
            model_version = f"{detected_arch}-q8row"
    db_cfg, db_ops, db_tensors = compile_dbnet_graph(lines_path, q8_min_elems=q8_min_elems)

    all_tensors = reader_tensors + db_tensors
    name_to_idx = {name: idx for idx, (name, _, _) in enumerate(all_tensors)}

    # Build alphabet section
    alpha_blob = build_alphabet_blob(alphabet)

    # Compute section offsets (all 64B-aligned)
    alphabet_offset = align_up(Q4OCR_HEADER_SIZE)
    tensors_offset = align_up(alphabet_offset + len(alpha_blob))
    tensors_dir_bytes = len(all_tensors) * Q4OCR_TENSOR_DESC_SIZE
    db_ops_offset = align_up(tensors_offset + tensors_dir_bytes)
    db_ops_bytes = len(db_ops) * Q4OCR_DB_OP_SIZE
    payload_offset = align_up(db_ops_offset + db_ops_bytes)

    # Quantize & lay out tensor payloads
    payload_chunks: list[bytes] = []
    tensor_descs: list[bytes] = []
    cur_off = payload_offset

    stats = {
        "reader_q8_tensors": 0,
        "reader_fp32_tensors": 0,
        "reader_payload_bytes": 0,
        "dbnet_q8_tensors": 0,
        "dbnet_fp32_tensors": 0,
        "dbnet_payload_bytes": 0,
        "all_q8_k_mod8_zero": True,
    }

    for name, arr_f32, dtype in all_tensors:
        _validate_finite(name, arr_f32)
        name_b = name.encode("utf-8")
        if len(name_b) >= 64:
            raise ValueError(f"Tensor name exceeds 63 bytes: {name}")
        ndim = arr_f32.ndim
        if not (1 <= ndim <= 4):
            raise ValueError(f"Tensor '{name}' ndim={ndim} not in 1..4")
        shape4 = [int(d) for d in arr_f32.shape] + [1] * (4 - ndim)

        is_reader = name.startswith("reader.")
        if dtype == Q4OCR_DTYPE_Q8_ROW:
            q_i8, scales = quantize_q8_row(arr_f32)
            k_dim = int(arr_f32.size // arr_f32.shape[0])
            if k_dim % 8 != 0:
                stats["all_q8_k_mod8_zero"] = False
            data_raw = q_i8.tobytes(order="C")
            scale_raw = scales.tobytes(order="C")

            data_off = cur_off
            data_bytes = len(data_raw)
            pad1 = align_up(data_bytes) - data_bytes
            payload_chunks.append(data_raw + b"\x00" * pad1)
            cur_off += data_bytes + pad1

            scale_off = cur_off
            scale_bytes = len(scale_raw)
            pad2 = align_up(scale_bytes) - scale_bytes
            payload_chunks.append(scale_raw + b"\x00" * pad2)
            cur_off += scale_bytes + pad2

            if is_reader:
                stats["reader_q8_tensors"] += 1
                stats["reader_payload_bytes"] += data_bytes + scale_bytes
            else:
                stats["dbnet_q8_tensors"] += 1
                stats["dbnet_payload_bytes"] += data_bytes + scale_bytes
        elif dtype == Q4OCR_DTYPE_FP32:
            data_raw = np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes(order="C")
            data_off = cur_off
            data_bytes = len(data_raw)
            pad1 = align_up(data_bytes) - data_bytes
            payload_chunks.append(data_raw + b"\x00" * pad1)
            cur_off += data_bytes + pad1
            scale_off = 0
            scale_bytes = 0

            if is_reader:
                stats["reader_fp32_tensors"] += 1
                stats["reader_payload_bytes"] += data_bytes
            else:
                stats["dbnet_fp32_tensors"] += 1
                stats["dbnet_payload_bytes"] += data_bytes
        else:
            raise ValueError(f"Unknown dtype {dtype}")

        tensor_descs.append(
            struct.pack(
                TENSOR_DESC_FMT,
                name_b.ljust(64, b"\x00"),
                dtype,
                ndim,
                shape4[0],
                shape4[1],
                shape4[2],
                shape4[3],
                data_off,
                data_bytes,
                scale_off,
                scale_bytes,
                0,
                0,
            )
        )

    payload_bytes = cur_off - payload_offset
    total_file_bytes = cur_off + Q4OCR_SHA256_SIZE

    # Serialize DBNet op-table
    db_op_chunks: list[bytes] = []
    for o in db_ops:
        in_sl = list(o["in_slots"]) + [0xFFFF] * (4 - len(o["in_slots"]))
        w_idx = name_to_idx[o["w_name"]] if o["w_name"] is not None else -1
        b_idx = name_to_idx[o["b_name"]] if o["b_name"] is not None else -1
        db_op_chunks.append(
            struct.pack(
                DB_OP_FMT,
                o["opcode"],
                o["act"],
                len(o["in_slots"]),
                o["scale"],
                o["out_slot"],
                o.get("groups", 0),
                in_sl[0],
                in_sl[1],
                in_sl[2],
                in_sl[3],
                w_idx,
                b_idx,
                o.get("kh", 0),
                o.get("kw", 0),
                o.get("sh", 0),
                o.get("sw", 0),
                o.get("pad_h", 0),
                o.get("pad_w", 0),
                o["in_c"],
                o["out_c"],
                float(o["act_p0"]),
                float(o["act_p1"]),
                o["free_mask"],
                0,
                0,
                0,
            )
        )

    # Serialize Header (truncate UTF-8 cleanly at codepoint boundaries, never mid-codepoint)
    ver_parts: list[bytes] = []
    ver_len = 0
    for ch in model_version:
        cb = ch.encode("utf-8")
        if ver_len + len(cb) > 31:
            break
        ver_parts.append(cb)
        ver_len += len(cb)
    ver_b = b"".join(ver_parts).ljust(32, b"\x00")
    flags = Q4OCR_FLAG_HAS_READER | Q4OCR_FLAG_HAS_DBNET | Q4OCR_FLAG_HAS_SHA256
    header_bytes = struct.pack(
        HEADER_FMT,
        Q4OCR_MAGIC,
        Q4OCR_VERSION,
        flags,
        total_file_bytes,
        reader_cfg["line_height"],
        reader_cfg["max_width"],
        reader_cfg["pad_right"],
        reader_cfg["d_model"],
        reader_cfg["n_heads"],
        reader_cfg["n_layers"],
        reader_cfg["ffn_dim"],
        reader_cfg["n_classes"],
        reader_cfg["pos_kernel"],
        float(reader_cfg["ln_eps"]),
        db_cfg["long_side"],
        float(db_cfg["threshold"]),
        float(db_cfg["box_threshold"]),
        float(db_cfg["unclip_ratio"]),
        db_cfg["min_size"],
        db_cfg["max_candidates"],
        float(db_cfg["mean"][0]),
        float(db_cfg["mean"][1]),
        float(db_cfg["mean"][2]),
        float(db_cfg["std"][0]),
        float(db_cfg["std"][1]),
        float(db_cfg["std"][2]),
        db_cfg["num_slots"],
        db_cfg["output_slot"],
        alphabet_offset,
        len(alpha_blob),
        len(alphabet),
        tensors_offset,
        len(all_tensors),
        0,
        db_ops_offset,
        len(db_ops),
        0,
        payload_offset,
        payload_bytes,
        ver_b,
        b"\x00" * 40,
    )
    assert len(header_bytes) == Q4OCR_HEADER_SIZE

    # Assemble container + compute SHA-256 trailer
    parts: list[bytes] = []
    pos = 0

    def _emit(chunk: bytes, target_off: int) -> None:
        nonlocal pos
        if target_off < pos:
            raise AssertionError(f"Overlapping section: target={target_off} < pos={pos}")
        if target_off > pos:
            parts.append(b"\x00" * (target_off - pos))
            pos = target_off
        parts.append(chunk)
        pos += len(chunk)

    _emit(header_bytes, 0)
    _emit(alpha_blob, alphabet_offset)
    _emit(b"".join(tensor_descs), tensors_offset)
    _emit(b"".join(db_op_chunks), db_ops_offset)
    _emit(b"".join(payload_chunks), payload_offset)
    assert pos == cur_off, f"pos={pos} != cur_off={cur_off}"

    body = b"".join(parts)
    digest = hashlib.sha256(body).digest()
    full_blob = body + digest
    assert len(full_blob) == total_file_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(full_blob)
    tmp_path.replace(out_path)

    file_sha256 = hashlib.sha256(full_blob).hexdigest()
    return {
        "out_path": str(out_path),
        "arch": detected_arch,
        "model_version": model_version,
        "total_bytes": total_file_bytes,
        "total_mb": round(total_file_bytes / 1e6, 3),
        "file_sha256": file_sha256,
        "body_sha256_trailer": digest.hex(),
        "tensor_count": len(all_tensors),
        "db_op_count": len(db_ops),
        "db_num_slots": db_cfg["num_slots"],
        "db_output_slot": db_cfg["output_slot"],
        "alphabet_count": len(alphabet),
        "reader_cfg": reader_cfg,
        "stats": stats,
    }


def read_q4ocr(path: Path, verify_sha256: bool = True) -> dict[str, Any]:
    """Read and validate a Q4OCR001 binary container into memory (zero external deps)."""
    raw = path.read_bytes()
    if len(raw) < Q4OCR_HEADER_SIZE + Q4OCR_SHA256_SIZE:
        raise ValueError(f"File too small for Q4OCR001: {len(raw)} bytes")

    hdr = struct.unpack_from(HEADER_FMT, raw, 0)
    magic = hdr[0]
    if magic != Q4OCR_MAGIC:
        raise ValueError(f"Bad Q4OCR magic: {magic!r}")
    version, flags, total_bytes = hdr[1], hdr[2], hdr[3]
    if version != Q4OCR_VERSION:
        raise ValueError(f"Unsupported Q4OCR version: {version}")
    if total_bytes != len(raw):
        raise ValueError(f"Header total_file_bytes={total_bytes} != actual {len(raw)}")

    if verify_sha256:
        if (flags & Q4OCR_FLAG_HAS_SHA256) == 0:
            raise ValueError("Q4OCR001 missing mandatory Q4OCR_FLAG_HAS_SHA256 flag")
        expected = raw[-Q4OCR_SHA256_SIZE:]
        actual = hashlib.sha256(raw[:-Q4OCR_SHA256_SIZE]).digest()
        if actual != expected:
            raise ValueError("Q4OCR001 SHA-256 trailer verification FAILED")
    body_end = len(raw) - (Q4OCR_SHA256_SIZE if (flags & Q4OCR_FLAG_HAS_SHA256) else 0)

    reader_cfg = {
        "line_height": hdr[4],
        "max_width": hdr[5],
        "pad_right": hdr[6],
        "d_model": hdr[7],
        "n_heads": hdr[8],
        "n_layers": hdr[9],
        "ffn_dim": hdr[10],
        "n_classes": hdr[11],
        "pos_kernel": hdr[12],
        "ln_eps": hdr[13],
    }
    db_cfg = {
        "long_side": hdr[14],
        "threshold": hdr[15],
        "box_threshold": hdr[16],
        "unclip_ratio": hdr[17],
        "min_size": hdr[18],
        "max_candidates": hdr[19],
        "mean": (hdr[20], hdr[21], hdr[22]),
        "std": (hdr[23], hdr[24], hdr[25]),
        "num_slots": hdr[26],
        "output_slot": hdr[27],
    }
    alpha_off, alpha_bytes, alpha_count = hdr[28], hdr[29], hdr[30]
    tensors_off, tensor_count = hdr[31], hdr[32]
    db_ops_off, db_op_count = hdr[34], hdr[35]
    payload_off, payload_bytes = hdr[37], hdr[38]
    model_version = hdr[39].split(b"\x00", 1)[0].decode("utf-8")

    # Parse alphabet (strict section & offset table bounds)
    alpha_tbl_bytes = (alpha_count + 1) * 4
    if (
        alpha_off < Q4OCR_HEADER_SIZE
        or alpha_bytes < alpha_tbl_bytes
        or alpha_off + alpha_bytes > body_end
    ):
        raise ValueError(f"Q4OCR001 alphabet section out of bounds: off={alpha_off} bytes={alpha_bytes}")
    alpha_offsets = struct.unpack_from(f"<{alpha_count + 1}I", raw, alpha_off)
    pool_base = alpha_off + alpha_tbl_bytes
    pool_bytes = alpha_bytes - alpha_tbl_bytes
    if alpha_offsets[0] != 0 or alpha_offsets[-1] > pool_bytes:
        raise ValueError("Q4OCR001 alphabet offset endpoints out of bounds")
    for i in range(alpha_count):
        if alpha_offsets[i + 1] < alpha_offsets[i] or alpha_offsets[i + 1] > pool_bytes:
            raise ValueError(f"Q4OCR001 alphabet offset {i} non-monotonic or out of bounds")
    alphabet = [
        raw[pool_base + alpha_offsets[i] : pool_base + alpha_offsets[i + 1]].decode("utf-8")
        for i in range(alpha_count)
    ]

    # Validate tensor table, db_ops table, and payload section bounds
    if (
        tensors_off < Q4OCR_HEADER_SIZE
        or tensors_off + tensor_count * Q4OCR_TENSOR_DESC_SIZE > body_end
    ):
        raise ValueError(f"Q4OCR001 tensor table out of bounds: off={tensors_off} count={tensor_count}")
    if (
        db_ops_off < Q4OCR_HEADER_SIZE
        or db_ops_off + db_op_count * Q4OCR_DB_OP_SIZE > body_end
    ):
        raise ValueError(f"Q4OCR001 db_ops table out of bounds: off={db_ops_off} count={db_op_count}")
    if payload_off < Q4OCR_HEADER_SIZE or payload_off + payload_bytes > body_end:
        raise ValueError(f"Q4OCR001 payload out of bounds: off={payload_off} bytes={payload_bytes}")

    # Parse tensor descriptors + slice views
    tensors: list[dict[str, Any]] = []
    tensors_by_name: dict[str, dict[str, Any]] = {}
    for i in range(tensor_count):
        off = tensors_off + i * Q4OCR_TENSOR_DESC_SIZE
        td = struct.unpack_from(TENSOR_DESC_FMT, raw, off)
        tname = td[0].split(b"\x00", 1)[0].decode("utf-8")
        dtype, ndim = td[1], td[2]
        if not (1 <= ndim <= 4):
            raise ValueError(f"Invalid ndim={ndim} for tensor {tname!r} (must be 1..4)")
        shape = tuple(td[3 : 3 + ndim])
        if any(d <= 0 for d in shape):
            raise ValueError(f"Invalid non-positive shape {shape} for tensor {tname!r}")
        numel = 1
        for d in shape:
            numel *= int(d)
        data_off, data_bytes, scale_off, scale_bytes = td[7], td[8], td[9], td[10]
        if data_off < Q4OCR_HEADER_SIZE or data_off % Q4OCR_ALIGN != 0 or data_off + data_bytes > body_end:
            raise ValueError(f"Invalid/out-of-bounds data_offset for {tname}: off={data_off} bytes={data_bytes}")
        if dtype == Q4OCR_DTYPE_FP32:
            if data_bytes != numel * 4:
                raise ValueError(f"FP32 byte size mismatch for {tname}: {data_bytes} != {numel * 4}")
            data = np.frombuffer(raw, dtype=np.float32, count=numel, offset=data_off).reshape(shape).copy()
            scales = None
        elif dtype == Q4OCR_DTYPE_Q8_ROW:
            if data_bytes != numel:
                raise ValueError(f"Q8_ROW byte size mismatch for {tname}: {data_bytes} != {numel}")
            if (
                scale_off < Q4OCR_HEADER_SIZE
                or scale_off % Q4OCR_ALIGN != 0
                or scale_off + scale_bytes > body_end
                or scale_bytes != shape[0] * 4
            ):
                raise ValueError(f"Invalid/out-of-bounds scale_offset for {tname}: off={scale_off} bytes={scale_bytes}")
            data = np.frombuffer(raw, dtype=np.int8, count=numel, offset=data_off).reshape(shape).copy()
            scales = np.frombuffer(raw, dtype=np.float32, count=shape[0], offset=scale_off).copy()
        else:
            raise ValueError(f"Unknown tensor dtype {dtype} for {tname}")
        entry = {
            "index": i,
            "name": tname,
            "dtype": dtype,
            "shape": shape,
            "data_offset": data_off,
            "data_bytes": data_bytes,
            "scale_offset": scale_off,
            "scale_bytes": scale_bytes,
            "data": data,
            "scales": scales,
        }
        tensors.append(entry)
        tensors_by_name[tname] = entry

    # Parse DBNet op-table
    db_ops: list[dict[str, Any]] = []
    for i in range(db_op_count):
        off = db_ops_off + i * Q4OCR_DB_OP_SIZE
        op = struct.unpack_from(DB_OP_FMT, raw, off)
        num_in = op[2]
        if num_in > 4:
            raise ValueError(f"DBNet op {i} has invalid num_inputs={num_in} (> 4)")
        db_ops.append(
            {
                "index": i,
                "opcode": op[0],
                "act": op[1],
                "num_inputs": num_in,
                "scale": op[3],
                "out_slot": op[4],
                "groups": op[5],
                "in_slots": list(op[6 : 6 + num_in]),
                "weight_idx": op[10],
                "bias_idx": op[11],
                "kh": op[12],
                "kw": op[13],
                "sh": op[14],
                "sw": op[15],
                "pad_h": op[16],
                "pad_w": op[17],
                "in_c": op[18],
                "out_c": op[19],
                "act_p0": op[20],
                "act_p1": op[21],
                "free_mask": op[22],
            }
        )

    return {
        "version": version,
        "flags": flags,
        "total_bytes": total_bytes,
        "model_version": model_version,
        "reader_cfg": reader_cfg,
        "db_cfg": db_cfg,
        "alphabet": alphabet,
        "tensors": tensors,
        "tensors_by_name": tensors_by_name,
        "db_ops": db_ops,
        "offsets": {
            "alphabet": alpha_off,
            "tensors": tensors_off,
            "db_ops": db_ops_off,
            "payload": payload_off,
            "payload_bytes": payload_bytes,
        },
    }


def discover_ref_dir(explicit: Path | None = None) -> Path:
    """Locate waraqa_ref directory via CLI flag, WARAQA_REF_DIR env, or adjacent local ref directory."""
    if explicit is not None:
        return explicit
    env_dir = os.environ.get("WARAQA_REF_DIR")
    if env_dir:
        return Path(env_dir)
    here = Path(__file__).resolve().parent
    candidates = [here / "ref", here / "waraqa_ref"]
    for c in candidates:
        if (c / "v1.onnx").is_file() and (c / "lines.onnx").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate waraqa_ref (v1.onnx + lines.onnx). Pass --ref-dir or set WARAQA_REF_DIR."
    )


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Pack Waraqa Reader (v1 or waraqa-turath-h96) + PP-OCRv5 DBNet into Q4OCR001 (.q4ocr)."
    )
    parser.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHES,
        default="waraqa-v1",
        help="Reader architecture preset: waraqa-v1 (default, H=64/6L), waraqa-turath-h96 (H=96/10L Pro Pack), or auto",
    )
    parser.add_argument("--ref-dir", type=Path, default=None, help="Directory containing Reader ONNX and lines.onnx")
    parser.add_argument(
        "--v1-onnx",
        "--reader-onnx",
        dest="v1_onnx",
        type=Path,
        default=None,
        help="Explicit path to Waraqa Reader ONNX (v1.onnx or waraqa-turath-h96[-fp32].onnx)",
    )
    parser.add_argument("--lines-onnx", type=Path, default=None, help="Explicit path to PP-OCRv5 DBNet lines.onnx")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output .q4ocr file path (default: out/waraqa_v1_q8.q4ocr or out/waraqa_turath_h96_q8.q4ocr)",
    )
    parser.add_argument(
        "--version-tag",
        default=None,
        help="Model version string embedded in header (default: inferred from --arch)",
    )
    parser.add_argument("--q8-min-elems", type=int, default=DBNET_Q8_MIN_ELEMS, help="Min elems for DBNet Q8_ROW conv")
    args = parser.parse_args(argv)

    preset = ARCH_PRESETS.get(args.arch)
    out_path = args.out or (
        here / "out" / (preset["default_out_name"] if preset else "waraqa_v1_q8.q4ocr")
    )

    if args.v1_onnx is not None and args.lines_onnx is not None:
        v1_path, lines_path = args.v1_onnx, args.lines_onnx
    else:
        ref_dir = discover_ref_dir(args.ref_dir)
        if args.v1_onnx is not None:
            v1_path = args.v1_onnx
        elif preset is not None:
            cand = ref_dir / preset["default_reader_onnx"]
            if cand.is_file():
                v1_path = cand
            elif args.arch == "waraqa-turath-h96" and (ref_dir / "waraqa-turath-h96.onnx").is_file():
                v1_path = ref_dir / "waraqa-turath-h96.onnx"
            else:
                v1_path = ref_dir / "v1.onnx"
        else:
            v1_path = ref_dir / "v1.onnx"
        lines_path = args.lines_onnx or (ref_dir / "lines.onnx")

    summary = pack_q4ocr(
        v1_path=v1_path,
        lines_path=lines_path,
        out_path=out_path,
        model_version=args.version_tag,
        q8_min_elems=args.q8_min_elems,
        arch=args.arch,
    )
    # Round-trip header + SHA-256 self-check
    loaded = read_q4ocr(out_path, verify_sha256=True)
    assert loaded["total_bytes"] == summary["total_bytes"]
    assert len(loaded["tensors"]) == summary["tensor_count"]
    assert len(loaded["db_ops"]) == summary["db_op_count"]

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
