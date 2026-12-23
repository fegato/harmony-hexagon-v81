#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""End-to-end pure-NumPy verification and golden generation for Q4OCR001 (.q4ocr).

Reads ONLY from hw_quant/ocr/out/waraqa_v1_q8.q4ocr to run both PP-OCRv5 DBNet line
detection and Waraqa v1 Reader recognition (in both W8A32 and W8A8 dynamic-int8 modes)
on the real arabic_page.png fixture, compares logits & probability maps against raw FP32
ONNX weights, verifies 0.00% CER & cos >= 0.999, and writes out/arabic_page_golden.json.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from scipy.special import erf as _scipy_erf
except Exception:  # pragma: no cover
    _scipy_erf = None

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_waraqa_q4ocr as packer  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Ops (Zero PyTorch / ONNX Runtime Dependency)
# ---------------------------------------------------------------------------
def gelu_exact_np(x: np.ndarray) -> np.ndarray:
    inv_sqrt2 = np.float32(0.7071067811865475)
    z = x.astype(np.float32, copy=False) * inv_sqrt2
    if _scipy_erf is not None:
        e = _scipy_erf(z).astype(np.float32)
    else:
        e = np.vectorize(math.erf, otypes=[np.float32])(z)
    return (np.float32(0.5) * x * (np.float32(1.0) + e)).astype(np.float32)


def layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


def quant_act_per_row_i8(x_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row dynamic INT8 activation quantization matching ARM64 I8MM/SDOT."""
    amax = np.max(np.abs(x_2d), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint(x_2d / scale), -127, 127).astype(np.int8)
    return q, scale


def matmul_q8_or_fp32(
    x_2d: np.ndarray,
    w_entry: dict[str, Any],
    bias: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Compute x_2d[M, K] @ W[N, K]^T + bias[N] using FP32, W8A32, or bit-exact W8A8."""
    if w_entry["dtype"] == packer.Q4OCR_DTYPE_FP32:
        w2 = w_entry["data"].reshape(w_entry["shape"][0], -1)
        return (x_2d @ w2.T + bias).astype(np.float32)

    q_w = w_entry["data"].reshape(w_entry["shape"][0], -1)
    s_w = w_entry["scales"]
    if mode == "w8a32":
        w_dq = q_w.astype(np.float32) * s_w[:, None]
        return (x_2d @ w_dq.T + bias).astype(np.float32)
    if mode == "w8a8":
        q_x, s_x = quant_act_per_row_i8(x_2d)
        # float64 BLAS GEMM is bit-exact for int8*int8 sums up to K=2^39 (here K <= 1536)
        acc = q_x.astype(np.float64) @ q_w.astype(np.float64).T
        return (acc.astype(np.float32) * (s_x * s_w[None, :]) + bias).astype(np.float32)
    raise ValueError(f"Unknown mode: {mode}")


def conv2d_q4ocr(
    x: np.ndarray,
    w_entry: dict[str, Any],
    b_entry: dict[str, Any],
    sh: int,
    sw: int,
    pad_h: int,
    pad_w: int,
    groups: int,
    mode: str,
) -> np.ndarray:
    """Pure-NumPy Conv2d supporting standard (im2col GEMM) and depthwise (groups == C_in)."""
    b_sz, c_in, h_in, w_in = x.shape
    c_out, c_per_g, kh, kw = w_entry["shape"]
    bias = b_entry["data"]
    h_out = (h_in + 2 * pad_h - kh) // sh + 1
    w_out = (w_in + 2 * pad_w - kw) // sw + 1

    if pad_h > 0 or pad_w > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)), mode="constant")
    else:
        x_pad = x

    if groups == c_in and c_out == c_in and c_per_g == 1:
        # Depthwise conv2d (always FP32 in Q4OCR001)
        w_f32 = w_entry["data"]
        if w_entry["dtype"] == packer.Q4OCR_DTYPE_Q8_ROW:
            w_f32 = w_f32.astype(np.float32) * w_entry["scales"][:, None, None, None]
        out = np.broadcast_to(bias[None, :, None, None], (b_sz, c_out, h_out, w_out)).copy()
        for ky in range(kh):
            ys = slice(ky, ky + h_out * sh, sh)
            for kx in range(kw):
                xs = slice(kx, kx + w_out * sw, sw)
                out += x_pad[:, :, ys, xs] * w_f32[:, 0, ky, kx][None, :, None, None]
        return out.astype(np.float32)

    if groups != 1:
        raise ValueError(f"Unsupported grouped conv with groups={groups}, c_in={c_in}")

    if kh == 1 and kw == 1 and sh == 1 and sw == 1 and pad_h == 0 and pad_w == 0:
        cols = x.transpose(0, 2, 3, 1).reshape(-1, c_in)
    else:
        # Vectorized im2col via strided slices (no giant temporary tensor copies)
        cols = np.empty((b_sz, h_out, w_out, c_in, kh, kw), dtype=np.float32)
        for ky in range(kh):
            ys = slice(ky, ky + h_out * sh, sh)
            for kx in range(kw):
                xs = slice(kx, kx + w_out * sw, sw)
                cols[:, :, :, :, ky, kx] = x_pad[:, :, ys, xs].transpose(0, 2, 3, 1)
        cols = cols.reshape(-1, c_in * kh * kw)

    y_2d = matmul_q8_or_fp32(cols, w_entry, bias, mode)
    return y_2d.reshape(b_sz, h_out, w_out, c_out).transpose(0, 3, 1, 2).copy()


def conv_transpose2d_q4ocr(
    x: np.ndarray,
    w_entry: dict[str, Any],
    b_entry: dict[str, Any],
    sh: int,
    sw: int,
) -> np.ndarray:
    """Pure-NumPy ConvTranspose2d for k=2, s=2, pad=0, groups=1 (FP32)."""
    b_sz, c_in, h_in, w_in = x.shape
    w = w_entry["data"]  # [C_in, C_out, kH, kW]
    bias = b_entry["data"]
    _, c_out, kh, kw = w.shape
    if sh != kh or sw != kw:
        raise ValueError(f"Expected stride==kernel for ConvTranspose2d, got s=({sh},{sw}), k=({kh},{kw})")
    h_out, w_out = h_in * sh, w_in * sw
    out = np.empty((b_sz, c_out, h_out, w_out), dtype=np.float32)
    x_flat = x.transpose(0, 2, 3, 1).reshape(-1, c_in)
    for ky in range(kh):
        for kx in range(kw):
            w_sub = w[:, :, ky, kx]  # [C_in, C_out]
            y_sub = (x_flat @ w_sub + bias).reshape(b_sz, h_in, w_in, c_out).transpose(0, 3, 1, 2)
            out[:, :, ky::sh, kx::sw] = y_sub
    return out


def depthwise_conv1d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, pad: int) -> np.ndarray:
    """Pure-NumPy depthwise Conv1d: x=(B, C, T), w=(C, 1, K), b=(C,)."""
    b_sz, c, t = x.shape
    k = w.shape[2]
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode="constant")
    out = np.broadcast_to(b[None, :, None], (b_sz, c, t)).copy()
    for ki in range(k):
        out += x_pad[:, :, ki : ki + t] * w[:, 0, ki][None, :, None]
    return out.astype(np.float32)


def apply_db_activation(y: np.ndarray, act: int, p0: float, p1: float) -> np.ndarray:
    if act == packer.Q4OCR_ACT_NONE:
        return y
    if act == packer.Q4OCR_ACT_RELU:
        return np.maximum(y, np.float32(0.0))
    if act == packer.Q4OCR_ACT_SIGMOID:
        return (np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(y, -80.0, 80.0)))).astype(np.float32)
    if act == packer.Q4OCR_ACT_HARDSIGMOID:
        return np.clip(y * np.float32(p0) + np.float32(p1), np.float32(0.0), np.float32(1.0))
    if act == packer.Q4OCR_ACT_HARDSWISH_AFFINE:
        hs = y * np.clip(y * np.float32(1.0 / 6.0) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
        return (hs * np.float32(p0) + np.float32(p1)).astype(np.float32)
    raise ValueError(f"Unknown DBNet activation {act}")


# ---------------------------------------------------------------------------
# Pure-NumPy Q4OCR001 Forward Engines (DBNet + Reader)
# ---------------------------------------------------------------------------
def run_dbnet_q4ocr(model: dict[str, Any], x_nchw: np.ndarray, mode: str = "w8a32") -> np.ndarray:
    """Execute the Q4OCR001 DBNet bytecode table in pure NumPy using only db_num_slots slots."""
    num_slots = model["db_cfg"]["num_slots"]
    slots: list[np.ndarray | None] = [None] * num_slots
    slots[0] = np.ascontiguousarray(x_nchw, dtype=np.float32)
    tensors = model["tensors"]

    for op in model["db_ops"]:
        oc = op["opcode"]
        ins = [slots[s] for s in op["in_slots"]]
        if any(a is None for a in ins):
            raise RuntimeError(f"DBNet op[{op['index']}] read empty slot from {op['in_slots']}")
        if oc == packer.Q4OCR_DB_CONV2D:
            y = conv2d_q4ocr(
                ins[0],
                tensors[op["weight_idx"]],
                tensors[op["bias_idx"]],
                op["sh"],
                op["sw"],
                op["pad_h"],
                op["pad_w"],
                op["groups"],
                mode,
            )
            y = apply_db_activation(y, op["act"], op["act_p0"], op["act_p1"])
        elif oc == packer.Q4OCR_DB_CONV_TRANSPOSE:
            y = conv_transpose2d_q4ocr(
                ins[0],
                tensors[op["weight_idx"]],
                tensors[op["bias_idx"]],
                op["sh"],
                op["sw"],
            )
            y = apply_db_activation(y, op["act"], op["act_p0"], op["act_p1"])
        elif oc == packer.Q4OCR_DB_GAP:
            y = ins[0].mean(axis=(2, 3), keepdims=True).astype(np.float32)
        elif oc == packer.Q4OCR_DB_MUL_CH:
            y = (ins[0] * ins[1]).astype(np.float32)
        elif oc == packer.Q4OCR_DB_ADD:
            y = (ins[0] + ins[1]).astype(np.float32)
        elif oc == packer.Q4OCR_DB_RESIZE_NEAREST:
            sc = op["scale"]
            y = np.repeat(np.repeat(ins[0], sc, axis=2), sc, axis=3)
        elif oc == packer.Q4OCR_DB_CONCAT:
            y = np.concatenate(ins, axis=1)
        else:
            raise ValueError(f"Unknown DBNet opcode: {oc}")

        slots[op["out_slot"]] = y
        fm = op["free_mask"]
        for sl in range(num_slots):
            if fm & (1 << sl):
                slots[sl] = None

    out = slots[model["db_cfg"]["output_slot"]]
    assert out is not None
    return out[0, 0]


def run_reader_q4ocr(
    model: dict[str, Any],
    x_nchw: np.ndarray,
    widths: np.ndarray,
    mode: str = "w8a32",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Execute the Q4OCR001 Waraqa Reader in pure NumPy. Returns (logprobs, logits, lengths)."""
    tmap = model["tensors_by_name"]
    cfg = model["reader_cfg"]
    d_model = cfg["d_model"]
    n_heads = cfg["n_heads"]
    head_dim = d_model // n_heads
    n_layers = cfg["n_layers"]
    eps = cfg["ln_eps"]

    def conv(pfx: str, inp: np.ndarray, sh: int, sw: int) -> np.ndarray:
        return conv2d_q4ocr(inp, tmap[f"{pfx}.w"], tmap[f"{pfx}.b"], sh, sw, 1, 1, 1, mode)

    def linear(pfx: str, inp: np.ndarray) -> np.ndarray:
        orig = inp.shape[:-1]
        y = matmul_q8_or_fp32(inp.reshape(-1, inp.shape[-1]), tmap[f"{pfx}.w"], tmap[f"{pfx}.b"]["data"], mode)
        return y.reshape(*orig, tmap[f"{pfx}.w"]["shape"][0])

    # Stem
    f = gelu_exact_np(conv("reader.stem.0", x_nchw, 2, 2))
    f = gelu_exact_np(conv("reader.stem.3", f, 1, 1))
    f = gelu_exact_np(conv("reader.stem.6", f, 2, 2))
    r = gelu_exact_np(conv("reader.stem.9.a0", f, 1, 1))
    r = conv("reader.stem.9.a3", r, 1, 1)
    f = gelu_exact_np(f + r)
    f = gelu_exact_np(conv("reader.stem.10", f, 2, 1))
    r = gelu_exact_np(conv("reader.stem.13.a0", f, 1, 1))
    r = conv("reader.stem.13.a3", r, 1, 1)
    f = gelu_exact_np(f + r)

    b_sz, c, h, t = f.shape
    z = f.transpose(0, 3, 1, 2).reshape(b_sz, t, c * h)
    z = linear("reader.proj", z)

    # Positional depthwise Conv1d (k=9, pad=4)
    pad_pos = cfg["pos_kernel"] // 2
    pos_out = depthwise_conv1d_np(
        z.transpose(0, 2, 1),
        tmap["reader.pos.w"]["data"],
        tmap["reader.pos.b"]["data"],
        pad_pos,
    ).transpose(0, 2, 1)
    z = z + pos_out

    lengths = np.minimum(t, (widths + 3) // 4)
    pad_mask = np.arange(t)[None, :] >= lengths[:, None]
    inv_sqrt_hd = np.float32(1.0 / math.sqrt(head_dim))

    for i in range(n_layers):
        pfx = f"reader.enc.{i}"
        xn = layernorm_np(z, tmap[f"{pfx}.norm1.w"]["data"], tmap[f"{pfx}.norm1.b"]["data"], eps)
        qkv = linear(f"{pfx}.in_proj", xn)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b_sz, t, n_heads, head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(b_sz, t, n_heads, head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(b_sz, t, n_heads, head_dim).transpose(0, 2, 1, 3)
        scores = (np.matmul(q, k.transpose(0, 1, 3, 2)) * inv_sqrt_hd).astype(np.float32)
        scores = np.where(pad_mask[:, None, None, :], np.float32(-1e9), scores)
        scores_max = scores.max(axis=-1, keepdims=True)
        exps = np.exp(scores - scores_max)
        probs = exps / exps.sum(axis=-1, keepdims=True)
        attn = np.matmul(probs, v).transpose(0, 2, 1, 3).reshape(b_sz, t, d_model)
        z = z + linear(f"{pfx}.out_proj", attn)

        xn2 = layernorm_np(z, tmap[f"{pfx}.norm2.w"]["data"], tmap[f"{pfx}.norm2.b"]["data"], eps)
        ff = gelu_exact_np(linear(f"{pfx}.lin1", xn2))
        ff = linear(f"{pfx}.lin2", ff)
        z = z + ff

    z = layernorm_np(z, tmap["reader.norm.w"]["data"], tmap["reader.norm.b"]["data"], eps)
    logits = linear("reader.head", z)
    m = logits.max(axis=-1, keepdims=True)
    logprobs = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
    return logprobs.astype(np.float32), logits.astype(np.float32), lengths


# ---------------------------------------------------------------------------
# FP32 Reference Forward Directly From Raw ONNX (for Real-Data Ceiling Proof)
# ---------------------------------------------------------------------------
def build_fp32_reference_model(v1_path: Path, lines_path: Path) -> dict[str, Any]:
    """Build an in-memory FP32-only model dict directly from v1.onnx & lines.onnx."""
    reader_cfg, alphabet, reader_tensors = packer.extract_reader_tensors(v1_path)
    db_cfg, db_ops, db_tensors = packer.compile_dbnet_graph(lines_path, q8_min_elems=10**12)
    all_t = reader_tensors + db_tensors
    tensors = []
    tmap = {}
    for idx, (name, arr, _dt) in enumerate(all_t):
        entry = {
            "index": idx,
            "name": name,
            "dtype": packer.Q4OCR_DTYPE_FP32,
            "shape": tuple(arr.shape),
            "data": np.ascontiguousarray(arr, dtype=np.float32),
            "scales": None,
        }
        tensors.append(entry)
        tmap[name] = entry
    name_to_idx = {e["name"]: e["index"] for e in tensors}
    ops_out = []
    for idx, o in enumerate(db_ops):
        ops_out.append(
            {
                "index": idx,
                "opcode": o["opcode"],
                "act": o["act"],
                "num_inputs": len(o["in_slots"]),
                "scale": o["scale"],
                "out_slot": o["out_slot"],
                "groups": o.get("groups", 0),
                "in_slots": list(o["in_slots"]),
                "weight_idx": name_to_idx[o["w_name"]] if o["w_name"] is not None else -1,
                "bias_idx": name_to_idx[o["b_name"]] if o["b_name"] is not None else -1,
                "kh": o.get("kh", 0),
                "kw": o.get("kw", 0),
                "sh": o.get("sh", 0),
                "sw": o.get("sw", 0),
                "pad_h": o.get("pad_h", 0),
                "pad_w": o.get("pad_w", 0),
                "in_c": o["in_c"],
                "out_c": o["out_c"],
                "act_p0": o["act_p0"],
                "act_p1": o["act_p1"],
                "free_mask": o["free_mask"],
            }
        )
    return {
        "reader_cfg": reader_cfg,
        "db_cfg": db_cfg,
        "alphabet": alphabet,
        "tensors": tensors,
        "tensors_by_name": tmap,
        "db_ops": ops_out,
    }


# ---------------------------------------------------------------------------
# DBNet Postprocessing, Line Cropping, CTC Decode, BiDi, Metrics
# ---------------------------------------------------------------------------
def preprocess_dbnet(gray: np.ndarray, db_cfg: dict[str, Any]) -> np.ndarray:
    h, w = gray.shape
    long_side = db_cfg["long_side"]
    ratio = long_side / max(h, w) if max(h, w) > long_side else 1.0
    rh = max(int(round(int(h * ratio) / 32) * 32), 32)
    rw = max(int(round(int(w * ratio) / 32) * 32), 32)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if (rh, rw) != (h, w):
        img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    mean = np.array(db_cfg["mean"], dtype=np.float32)
    std = np.array(db_cfg["std"], dtype=np.float32)
    norm = (img.astype(np.float32) / np.float32(255.0) - mean) / std
    return norm.transpose(2, 0, 1)[None].astype(np.float32)


def extract_dbnet_boxes(prob: np.ndarray, width: int, height: int, db_cfg: dict[str, Any]) -> list[list[int]]:
    """Connected-component oriented-rect unclip (exact for rectangles, zero pyclipper dep)."""
    mask = (prob > db_cfg["threshold"]).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sx = width / float(prob.shape[1])
    sy = height / float(prob.shape[0])
    ph, pw = prob.shape
    boxes: list[list[int]] = []
    for contour in contours[: db_cfg["max_candidates"]]:
        rect = cv2.minAreaRect(contour)
        short_side = min(rect[1])
        if short_side < db_cfg["min_size"]:
            continue
        pts = cv2.boxPoints(rect).astype(np.float32)
        # Mean probability score inside polygon
        bx0 = max(0, min(math.floor(float(pts[:, 0].min())), pw - 1))
        bx1 = max(0, min(math.ceil(float(pts[:, 0].max())), pw - 1))
        by0 = max(0, min(math.floor(float(pts[:, 1].min())), ph - 1))
        by1 = max(0, min(math.ceil(float(pts[:, 1].max())), ph - 1))
        pmask = np.zeros((by1 - by0 + 1, bx1 - bx0 + 1), dtype=np.uint8)
        cv2.fillPoly(pmask, [(pts - np.array([bx0, by0], dtype=np.float32)).astype(np.int32)], 1)
        score = float(cv2.mean(prob[by0 : by1 + 1, bx0 : bx1 + 1], pmask)[0])
        if score < db_cfg["box_threshold"]:
            continue
        area = float(cv2.contourArea(pts))
        perim = float(cv2.arcLength(pts, True))
        if perim <= 1e-6:
            continue
        dist = area * db_cfg["unclip_ratio"] / perim
        (cx, cy), (rw_b, rh_b), ang = rect
        if min(rw_b + 2.0 * dist, rh_b + 2.0 * dist) < db_cfg["min_size"] + 2:
            continue
        exp_pts = cv2.boxPoints(((cx, cy), (rw_b + 2.0 * dist, rh_b + 2.0 * dist), ang))
        x0 = int(np.clip(np.round(exp_pts[:, 0] * sx), 0, width).min())
        y0 = int(np.clip(np.round(exp_pts[:, 1] * sy), 0, height).min())
        x1 = int(np.clip(np.round(exp_pts[:, 0] * sx), 0, width).max())
        y1 = int(np.clip(np.round(exp_pts[:, 1] * sy), 0, height).max())
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            boxes.append([x0, y0, x1, y1])
    boxes.sort(key=lambda b: (b[1], -b[2]))
    return boxes


def crop_and_scale_line(
    gray: np.ndarray,
    box: list[int],
    line_height: int = 64,
    max_width: int = 2048,
) -> tuple[np.ndarray, list[int]]:
    h, w = gray.shape
    x0, y0, x1, y1 = box
    th = max(1, y1 - y0)
    cy0 = max(0, int(round(y0 - 0.15 * th)))
    cy1 = min(h, int(round(y1 + 0.15 * th)))
    cx0 = max(0, int(round(x0 - 0.20 * th)))
    cx1 = min(w, int(round(x1 + 0.20 * th)))
    crop = gray[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape
    nw = max(8, min(max_width, round(cw * line_height / ch)))
    interp = cv2.INTER_CUBIC if ch < line_height else cv2.INTER_AREA
    resized = cv2.resize(crop, (nw, line_height), interpolation=interp)
    ink = (1.0 - resized.astype(np.float32) / 255.0).astype(np.float32)
    return ink, [cx0, cy0, cx1, cy1]


def ctc_greedy_decode(logprobs_row: np.ndarray, length: int, alphabet: list[str]) -> tuple[str, float, list[int]]:
    valid = logprobs_row[:length]
    best = valid.argmax(-1)
    probs = np.exp(valid.max(-1))
    chars: list[str] = []
    confs: list[float] = []
    prev = 0
    for k, p in zip(best.tolist(), probs.tolist()):
        if k != 0 and k != prev:
            chars.append(alphabet[k - 1])
            confs.append(float(p))
        elif k != 0:
            confs[-1] = max(confs[-1], float(p))
        prev = k
    return "".join(chars).strip(), (float(np.mean(confs)) if confs else 0.0), [int(v) for v in best.tolist()]


def load_bidi_module(ref_dir: Path):
    bidi_path = ref_dir / "bidi.py"
    spec = importlib.util.spec_from_file_location("waraqa_bidi_ref", str(bidi_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cos_sim_f64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / denom) if denom > 0.0 else 0.0


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def strip_tashkeel(text: str) -> str:
    return "".join(c for c in text if not ("\u064b" <= c <= "\u065f") and c != "\u0670")


# ---------------------------------------------------------------------------
# Unit & Real-Data Golden Verification Suite
# ---------------------------------------------------------------------------
class TestWaraqaQ4OCR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.ref_dir = packer.discover_ref_dir()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.q4ocr_path = THIS_DIR / "out" / "waraqa_v1_q8.q4ocr"
        cls.golden_path = THIS_DIR / "out" / "arabic_page_golden.json"
        if not cls.q4ocr_path.is_file():
            packer.pack_q4ocr(
                cls.ref_dir / "v1.onnx",
                cls.ref_dir / "lines.onnx",
                cls.q4ocr_path,
            )
        cls.model = packer.read_q4ocr(cls.q4ocr_path, verify_sha256=True)
        cls.fp32_ref = build_fp32_reference_model(cls.ref_dir / "v1.onnx", cls.ref_dir / "lines.onnx")
        cls.bidi = load_bidi_module(cls.ref_dir)

    def test_container_structure_alignment_and_sha256_tamper(self) -> None:
        raw = self.q4ocr_path.read_bytes()
        self.assertLessEqual(len(raw), 14_500_000, f".q4ocr exceeded 14.5 MB cap: {len(raw):,} B")
        self.assertEqual(self.model["version"], 1)
        self.assertEqual(len(self.model["alphabet"]), 223)
        self.assertEqual(self.model["reader_cfg"]["n_classes"], 224)
        self.assertEqual(self.model["reader_cfg"]["line_height"], 64)
        self.assertEqual(self.model["reader_cfg"]["d_model"], 384)
        self.assertEqual(self.model["reader_cfg"]["n_heads"], 6)
        self.assertEqual(self.model["reader_cfg"]["n_layers"], 6)
        self.assertEqual(self.model["reader_cfg"]["ffn_dim"], 1536)
        self.assertEqual(len(self.model["db_ops"]), 102)
        self.assertLessEqual(self.model["db_cfg"]["num_slots"], 16)

        # Verify 64-byte alignment, finite values, and K % 8 == 0 on all Q8_ROW tensors
        for t in self.model["tensors"]:
            self.assertEqual(t["data_offset"] % 64, 0, f"Unaligned data_offset for {t['name']}")
            self.assertTrue(np.all(np.isfinite(t["data"])), f"Non-finite data in {t['name']}")
            if t["dtype"] == packer.Q4OCR_DTYPE_Q8_ROW:
                self.assertEqual(t["scale_offset"] % 64, 0, f"Unaligned scale_offset for {t['name']}")
                self.assertTrue(np.all(np.isfinite(t["scales"])), f"Non-finite scales in {t['name']}")
                self.assertTrue(np.all(t["scales"] > 0.0), f"Non-positive scales in {t['name']}")
                k_dim = int(t["data"].size // t["shape"][0])
                self.assertEqual(k_dim % 8, 0, f"Q8_ROW tensor {t['name']} K={k_dim} not multiple of 8")

        # Tampering 1 byte must fail SHA-256 verification
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "tampered.q4ocr"
            ba = bytearray(raw)
            ba[len(ba) // 2] ^= 0x01
            bad.write_bytes(bytes(ba))
            with self.assertRaises(ValueError):
                packer.read_q4ocr(bad, verify_sha256=True)

    def test_dbnet_and_reader_real_arabic_page_golden(self) -> None:
        img_path = self.ref_dir / "arabic_page.png"
        gray = np.asarray(Image.open(img_path).convert("L"))
        h, w = gray.shape
        self.assertEqual((w, h), (640, 220))

        # 1. DBNet: FP32 reference vs Q4OCR W8A32 vs Q4OCR W8A8
        x_db = preprocess_dbnet(gray, self.model["db_cfg"])
        prob_fp32 = run_dbnet_q4ocr(self.fp32_ref, x_db, mode="w8a32")
        prob_w8a32 = run_dbnet_q4ocr(self.model, x_db, mode="w8a32")
        prob_w8a8 = run_dbnet_q4ocr(self.model, x_db, mode="w8a8")

        cos_db_w8a32 = cos_sim_f64(prob_fp32, prob_w8a32)
        cos_db_w8a8 = cos_sim_f64(prob_fp32, prob_w8a8)
        m_fp32 = prob_fp32 > self.model["db_cfg"]["threshold"]
        m_a32 = prob_w8a32 > self.model["db_cfg"]["threshold"]
        m_a8 = prob_w8a8 > self.model["db_cfg"]["threshold"]
        iou_a32 = float((m_fp32 & m_a32).sum() / max(1, (m_fp32 | m_a32).sum()))
        iou_a8 = float((m_fp32 & m_a8).sum() / max(1, (m_fp32 | m_a8).sum()))

        self.assertGreaterEqual(cos_db_w8a32, 0.995, f"DBNet W8A32 cos too low: {cos_db_w8a32}")
        self.assertGreaterEqual(cos_db_w8a8, 0.995, f"DBNet W8A8 cos too low: {cos_db_w8a8}")
        self.assertGreaterEqual(iou_a32, 0.98, f"DBNet W8A32 mask IoU too low: {iou_a32}")
        self.assertGreaterEqual(iou_a8, 0.98, f"DBNet W8A8 mask IoU too low: {iou_a8}")

        boxes_fp32 = extract_dbnet_boxes(prob_fp32, w, h, self.model["db_cfg"])
        boxes_w8a32 = extract_dbnet_boxes(prob_w8a32, w, h, self.model["db_cfg"])
        boxes_w8a8 = extract_dbnet_boxes(prob_w8a8, w, h, self.model["db_cfg"])
        self.assertEqual(len(boxes_fp32), 2, f"Expected 2 FP32 lines, got {boxes_fp32}")
        self.assertEqual(len(boxes_w8a32), 2, f"Expected 2 W8A32 lines, got {boxes_w8a32}")
        self.assertEqual(len(boxes_w8a8), 2, f"Expected 2 W8A8 lines, got {boxes_w8a8}")

        # 2. Reader: Crop detected lines and verify FP32 vs W8A32 vs W8A8
        rcfg = self.model["reader_cfg"]
        crops_ink: list[np.ndarray] = []
        crop_boxes: list[list[int]] = []
        for box in boxes_w8a32:
            ink, cbox = crop_and_scale_line(gray, box, rcfg["line_height"], rcfg["max_width"])
            crops_ink.append(ink)
            crop_boxes.append(cbox)

        pad_right = rcfg["pad_right"]
        padded_w = -(-(max(c.shape[1] for c in crops_ink) + pad_right) // 4) * 4
        x_rdr = np.zeros((len(crops_ink), 1, rcfg["line_height"], padded_w), dtype=np.float32)
        for row, ink in enumerate(crops_ink):
            x_rdr[row, 0, :, : ink.shape[1]] = ink
        widths = np.array([ink.shape[1] for ink in crops_ink], dtype=np.int64)

        lp_fp32, lg_fp32, lens = run_reader_q4ocr(self.fp32_ref, x_rdr, widths, mode="w8a32")
        lp_w8a32, lg_w8a32, _ = run_reader_q4ocr(self.model, x_rdr, widths, mode="w8a32")
        lp_w8a8, lg_w8a8, _ = run_reader_q4ocr(self.model, x_rdr, widths, mode="w8a8")

        alpha = self.model["alphabet"]
        golden_lines: list[dict[str, Any]] = []
        tot_chars = 0
        err_w8a32 = 0
        err_w8a8 = 0

        for idx in range(len(crops_ink)):
            n = int(lens[idx])
            vis_fp32, conf_fp32, _ = ctc_greedy_decode(lp_fp32[idx], n, alpha)
            vis_a32, conf_a32, ids_a32 = ctc_greedy_decode(lp_w8a32[idx], n, alpha)
            vis_a8, conf_a8, ids_a8 = ctc_greedy_decode(lp_w8a8[idx], n, alpha)

            log_fp32 = self.bidi.logical_from_visual(vis_fp32).strip()
            log_a32 = self.bidi.logical_from_visual(vis_a32).strip()
            log_a8 = self.bidi.logical_from_visual(vis_a8).strip()

            cos_lg_a32 = cos_sim_f64(lg_fp32[idx, :n], lg_w8a32[idx, :n])
            cos_lg_a8 = cos_sim_f64(lg_fp32[idx, :n], lg_w8a8[idx, :n])
            cos_lp_a32 = cos_sim_f64(lp_fp32[idx, :n], lp_w8a32[idx, :n])
            cos_lp_a8 = cos_sim_f64(lp_fp32[idx, :n], lp_w8a8[idx, :n])

            self.assertGreaterEqual(cos_lg_a32, 0.999, f"Line {idx} W8A32 cos_logits={cos_lg_a32}")
            self.assertGreaterEqual(cos_lg_a8, 0.999, f"Line {idx} W8A8 cos_logits={cos_lg_a8}")
            self.assertEqual(log_a32, log_fp32, f"Line {idx} W8A32 text mismatch vs FP32")
            self.assertEqual(log_a8, log_fp32, f"Line {idx} W8A8 text mismatch vs FP32")

            tot_chars += len(log_fp32)
            err_w8a32 += edit_distance(log_a32, log_fp32)
            err_w8a8 += edit_distance(log_a8, log_fp32)

            lg_slice_a32 = np.ascontiguousarray(lg_w8a32[idx, :n], dtype=np.float32)
            lg_slice_a8 = np.ascontiguousarray(lg_w8a8[idx, :n], dtype=np.float32)
            golden_lines.append(
                {
                    "index": idx,
                    "box": boxes_w8a32[idx],
                    "box_w8a8": boxes_w8a8[idx],
                    "crop_box": crop_boxes[idx],
                    "scaled_width": int(widths[idx]),
                    "padded_width": int(padded_w),
                    "ctc_steps": n,
                    "visual_text": vis_a32,
                    "logical_text": log_a32,
                    "confidence_w8a32": round(conf_a32, 6),
                    "confidence_w8a8": round(conf_a8, 6),
                    "confidence_fp32": round(conf_fp32, 6),
                    "cos_logits_w8a32_vs_fp32": round(cos_lg_a32, 6),
                    "cos_logits_w8a8_vs_fp32": round(cos_lg_a8, 6),
                    "cos_logprobs_w8a32_vs_fp32": round(cos_lp_a32, 6),
                    "cos_logprobs_w8a8_vs_fp32": round(cos_lp_a8, 6),
                    "argmax_ids_w8a32": ids_a32,
                    "argmax_ids_w8a8": ids_a8,
                    "logits_sha256_f32_w8a32": hashlib.sha256(lg_slice_a32.tobytes()).hexdigest(),
                    "logits_sha256_f32_w8a8": hashlib.sha256(lg_slice_a8.tobytes()).hexdigest(),
                    "logits_stats_w8a32": {
                        "min": round(float(lg_slice_a32.min()), 5),
                        "max": round(float(lg_slice_a32.max()), 5),
                        "mean": round(float(lg_slice_a32.mean()), 5),
                        "std": round(float(lg_slice_a32.std()), 5),
                        "frame0_first8": [round(float(v), 5) for v in lg_slice_a32[0, :8]],
                    },
                }
            )

        full_text = "\n".join(ln["logical_text"] for ln in golden_lines)
        stripped = strip_tashkeel(full_text)
        # Match exact assertions from waraqa-rs real_models.rs!
        self.assertIn("بسم الله الرحمن الرحيم", stripped)
        self.assertIn("اللغة العربية", stripped)
        self.assertTrue(any("\u064b" <= c <= "\u0652" for c in full_text), "Diacritics/tashkeel must be preserved!")
        self.assertEqual(err_w8a32, 0)
        self.assertEqual(err_w8a8, 0)

        # 3. Blank page must return 0 lines
        blank = np.full((480, 320), 255, dtype=np.uint8)
        prob_blank = run_dbnet_q4ocr(self.model, preprocess_dbnet(blank, self.model["db_cfg"]), mode="w8a8")
        self.assertEqual(extract_dbnet_boxes(prob_blank, 320, 480, self.model["db_cfg"]), [])

        # 4. Sideways 90° CW page must produce vertical boxes (h > w) so auto-orient detects 90° rotation
        sideways = np.rot90(gray, k=-1)  # 90 deg CW
        prob_rot = run_dbnet_q4ocr(self.model, preprocess_dbnet(sideways, self.model["db_cfg"]), mode="w8a8")
        rot_boxes = extract_dbnet_boxes(prob_rot, sideways.shape[1], sideways.shape[0], self.model["db_cfg"])
        self.assertEqual(len(rot_boxes), 2, f"Expected 2 vertical boxes on rotated page, got {rot_boxes}")
        for b in rot_boxes:
            self.assertGreater(b[3] - b[1], b[2] - b[0], f"Rotated box should be vertical: {b}")

        # 5. Write golden JSON for src_ocr/ C11 + ARM64 ASM bit-for-bit verification!
        q4ocr_raw = self.q4ocr_path.read_bytes()
        golden = {
            "schema": "harmony_q4ocr_golden_v1",
            "fixture": "arabic_page.png",
            "fixture_sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
            "image_width": w,
            "image_height": h,
            "q4ocr_filename": self.q4ocr_path.name,
            "q4ocr_bytes": len(q4ocr_raw),
            "q4ocr_sha256": hashlib.sha256(q4ocr_raw).hexdigest(),
            "dbnet": {
                "input_shape": list(x_db.shape),
                "prob_shape": list(prob_w8a32.shape),
                "cos_prob_w8a32_vs_fp32": round(cos_db_w8a32, 6),
                "cos_prob_w8a8_vs_fp32": round(cos_db_w8a8, 6),
                "mask_iou_w8a32_vs_fp32": round(iou_a32, 6),
                "mask_iou_w8a8_vs_fp32": round(iou_a8, 6),
                "pixels_gt_03_fp32": int(m_fp32.sum()),
                "pixels_gt_03_w8a32": int(m_a32.sum()),
                "pixels_gt_03_w8a8": int(m_a8.sum()),
                "prob_sum_w8a32": round(float(prob_w8a32.sum()), 4),
                "prob_sum_w8a8": round(float(prob_w8a8.sum()), 4),
                "detected_boxes_fp32": boxes_fp32,
                "detected_boxes_w8a32": boxes_w8a32,
                "detected_boxes_w8a8": boxes_w8a8,
            },
            "cer_w8a32_vs_fp32": round(err_w8a32 / max(1, tot_chars), 6),
            "cer_w8a8_vs_fp32": round(err_w8a8 / max(1, tot_chars), 6),
            "full_text": full_text,
            "lines": golden_lines,
        }
        self.golden_path.parent.mkdir(parents=True, exist_ok=True)
        self.golden_path.write_bytes((json.dumps(golden, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    def test_waraqa_turath_h96_arch_pack_and_parity(self) -> None:
        """Verify --arch waraqa-turath-h96 (H=96, max_width=3072, d=512, 8H, 10L, 33.1M -> ~33 MB INT8)."""

        def _varint(v: int) -> bytes:
            if v < 0:
                v &= (1 << 64) - 1
            out = bytearray()
            while True:
                b = v & 0x7F
                v >>= 7
                if v:
                    out.append(b | 0x80)
                else:
                    out.append(b)
                    break
            return bytes(out)

        def _f_varint(field: int, val: int) -> bytes:
            return _varint((field << 3) | 0) + _varint(val)

        def _f_bytes(field: int, payload: bytes) -> bytes:
            return _varint((field << 3) | 2) + _varint(len(payload)) + payload

        def _f_float(field: int, val: float) -> bytes:
            import struct as _st

            return _varint((field << 3) | 5) + _st.pack("<f", float(val))

        def _pb_tensor(name: str, arr: np.ndarray) -> bytes:
            a = np.ascontiguousarray(arr, dtype=np.float32)
            parts = [_f_varint(1, int(d)) for d in a.shape]
            parts.append(_f_varint(2, 1))  # FLOAT
            parts.append(_f_bytes(8, name.encode("utf-8")))
            parts.append(_f_bytes(9, a.astype("<f4", copy=False).tobytes()))
            return b"".join(parts)

        def _pb_attr_int(name: str, val: int) -> bytes:
            return _f_bytes(1, name.encode("utf-8")) + _f_varint(3, val) + _f_varint(20, 2)

        def _pb_attr_float(name: str, val: float) -> bytes:
            return _f_bytes(1, name.encode("utf-8")) + _f_float(2, val) + _f_varint(20, 1)

        def _pb_attr_ints(name: str, vals: list[int]) -> bytes:
            packed = b"".join(_varint(v) for v in vals)
            return _f_bytes(1, name.encode("utf-8")) + _f_bytes(8, packed) + _f_varint(20, 7)

        def _pb_node(op: str, name: str, ins: list[str], outs: list[str], attrs: list[bytes] | None = None) -> bytes:
            parts = [_f_bytes(1, s.encode("utf-8")) for s in ins]
            parts += [_f_bytes(2, s.encode("utf-8")) for s in outs]
            parts.append(_f_bytes(3, name.encode("utf-8")))
            parts.append(_f_bytes(4, op.encode("utf-8")))
            if attrs:
                parts += [_f_bytes(5, a) for a in attrs]
            return b"".join(parts)

        def _pb_model(inits: list[bytes], nodes: list[bytes], meta: dict[str, str]) -> bytes:
            graph = b"".join([_f_bytes(1, n) for n in nodes] + [_f_bytes(5, t) for t in inits])
            parts = [_f_bytes(7, graph)]
            for k, v in meta.items():
                kv = _f_bytes(1, k.encode("utf-8")) + _f_bytes(2, v.encode("utf-8"))
                parts.append(_f_bytes(14, kv))
            return b"".join(parts)

        rng = np.random.default_rng(20260417)
        d_model, n_layers, ffn_dim, n_classes = 512, 10, 2048, 224
        alphabet = [f"c{i}" for i in range(n_classes - 1)]

        inits: list[bytes] = []
        nodes: list[bytes] = []

        def _add_t(name: str, shape: tuple[int, ...], scale: float = 0.05) -> str:
            inits.append(_pb_tensor(name, rng.uniform(-scale, scale, size=shape).astype(np.float32)))
            return name

        # 8-conv Waraqa stem (exact channels: 1->32->64->96->Res96->128->Res128)
        stem_cfgs = [
            ("s0", 1, 32, (2, 2)),
            ("s3", 32, 64, (1, 1)),
            ("s6", 64, 96, (2, 2)),
            ("s9a0", 96, 96, (1, 1)),
            ("s9a3", 96, 96, (1, 1)),
            ("s10", 96, 128, (2, 1)),
            ("s13a0", 128, 128, (1, 1)),
            ("s13a3", 128, 128, (1, 1)),
        ]
        prev = "x"
        for idx, (tag, cin, cout, strides) in enumerate(stem_cfgs):
            w = _add_t(f"{tag}.w", (cout, cin, 3, 3), 0.08)
            b = _add_t(f"{tag}.b", (cout,), 0.02)
            out = f"{tag}.out"
            nodes.append(
                _pb_node(
                    "Conv",
                    f"conv_{tag}",
                    [prev, w, b],
                    [out],
                    [_pb_attr_ints("kernel_shape", [3, 3]), _pb_attr_ints("strides", list(strides)), _pb_attr_ints("pads", [1, 1, 1, 1])],
                )
            )
            # Attach unfolded BatchNorms on BOTH stem.6 (idx=2) and stem.10 (idx=5) to test multi-BN folding!
            if idx in (2, 5):
                g = f"{tag}.bn.g"
                be = f"{tag}.bn.b"
                mn = f"{tag}.bn.m"
                vr = f"{tag}.bn.v"
                inits.append(_pb_tensor(g, rng.uniform(0.8, 1.2, size=(cout,)).astype(np.float32)))
                inits.append(_pb_tensor(be, rng.uniform(-0.1, 0.1, size=(cout,)).astype(np.float32)))
                inits.append(_pb_tensor(mn, rng.uniform(-0.2, 0.2, size=(cout,)).astype(np.float32)))
                inits.append(_pb_tensor(vr, rng.uniform(0.5, 1.5, size=(cout,)).astype(np.float32)))
                bn_out = f"{tag}.bn.out"
                nodes.append(_pb_node("BatchNormalization", f"bn_{tag}", [out, g, be, mn, vr], [bn_out], [_pb_attr_float("epsilon", 1e-5)]))
                prev = bn_out
            else:
                prev = out

        # proj: 128 * (96 // 8) = 1536 -> 512
        pw = _add_t("proj.w", (1536, d_model), 0.04)
        pb = _add_t("proj.b", (d_model,), 0.01)
        nodes.append(_pb_node("MatMul", "mm_proj", [prev, pw], ["proj.mm"]))
        nodes.append(_pb_node("Add", "add_proj", ["proj.mm", pb], ["proj.out"]))

        # pos depthwise Conv1d [512, 1, 9]
        posw = _add_t("pos.w", (d_model, 1, 9), 0.05)
        posb = _add_t("pos.b", (d_model,), 0.01)
        nodes.append(_pb_node("Conv", "conv_pos", ["proj.out", posw, posb], ["pos.out"], [_pb_attr_int("group", d_model)]))

        cur = "pos.out"
        for i in range(n_layers):
            ln1w = f"l{i}.ln1.w"
            ln1b = f"l{i}.ln1.b"
            inits.append(_pb_tensor(ln1w, rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)))
            inits.append(_pb_tensor(ln1b, rng.uniform(-0.05, 0.05, size=(d_model,)).astype(np.float32)))
            nodes.append(_pb_node("LayerNormalization", f"ln1_{i}", [cur, ln1w, ln1b], [f"l{i}.ln1"], [_pb_attr_float("epsilon", 1e-5)]))

            inw = _add_t(f"l{i}.in.w", (d_model, 3 * d_model), 0.04)
            inb = _add_t(f"l{i}.in.b", (3 * d_model,), 0.01)
            nodes.append(_pb_node("MatMul", f"mm_in_{i}", [f"l{i}.ln1", inw], [f"l{i}.in.mm"]))
            nodes.append(_pb_node("Add", f"add_in_{i}", [f"l{i}.in.mm", inb], [f"l{i}.in.out"]))

            outw = _add_t(f"l{i}.out.w", (d_model, d_model), 0.04)
            outb = _add_t(f"l{i}.out.b", (d_model,), 0.01)
            nodes.append(_pb_node("Gemm", f"gemm_out_{i}", [f"l{i}.in.out", outw, outb], [f"l{i}.out"], [_pb_attr_int("transB", 1)]))

            ln2w = f"l{i}.ln2.w"
            ln2b = f"l{i}.ln2.b"
            inits.append(_pb_tensor(ln2w, rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)))
            inits.append(_pb_tensor(ln2b, rng.uniform(-0.05, 0.05, size=(d_model,)).astype(np.float32)))
            nodes.append(_pb_node("LayerNormalization", f"ln2_{i}", [f"l{i}.out", ln2w, ln2b], [f"l{i}.ln2"], [_pb_attr_float("epsilon", 1e-5)]))

            l1w = _add_t(f"l{i}.l1.w", (d_model, ffn_dim), 0.04)
            l1b = _add_t(f"l{i}.l1.b", (ffn_dim,), 0.01)
            nodes.append(_pb_node("MatMul", f"mm_l1_{i}", [f"l{i}.ln2", l1w], [f"l{i}.l1.mm"]))
            nodes.append(_pb_node("Add", f"add_l1_{i}", [f"l{i}.l1.mm", l1b], [f"l{i}.l1.out"]))

            l2w = _add_t(f"l{i}.l2.w", (ffn_dim, d_model), 0.04)
            l2b = _add_t(f"l{i}.l2.b", (d_model,), 0.01)
            nodes.append(_pb_node("MatMul", f"mm_l2_{i}", [f"l{i}.l1.out", l2w], [f"l{i}.l2.mm"]))
            nodes.append(_pb_node("Add", f"add_l2_{i}", [f"l{i}.l2.mm", l2b], [f"l{i}.l2.out"]))
            cur = f"l{i}.l2.out"

        # Final LayerNorm + CTC Head
        inits.append(_pb_tensor("fn.w", rng.uniform(0.9, 1.1, size=(d_model,)).astype(np.float32)))
        inits.append(_pb_tensor("fn.b", rng.uniform(-0.05, 0.05, size=(d_model,)).astype(np.float32)))
        nodes.append(_pb_node("LayerNormalization", "ln_final", [cur, "fn.w", "fn.b"], ["fn.out"], [_pb_attr_float("epsilon", 1e-5)]))
        hw = _add_t("head.w", (d_model, n_classes), 0.04)
        hb = _add_t("head.b", (n_classes,), 0.01)
        nodes.append(_pb_node("MatMul", "mm_head", ["fn.out", hw], ["head.mm"]))
        nodes.append(_pb_node("Add", "add_head", ["head.mm", hb], ["logits"]))

        reader_meta = {
            "alphabet": json.dumps(alphabet, ensure_ascii=False),
            "line_height": "96",
            "max_width": "3072",
        }
        reader_bytes = _pb_model(inits, nodes, reader_meta)

        # Minimal valid 1-op DBNet ONNX so the test is 100% self-contained
        db_inits = [
            _pb_tensor("db.w", rng.uniform(-0.1, 0.1, size=(1, 3, 3, 3)).astype(np.float32)),
            _pb_tensor("db.b", np.zeros((1,), dtype=np.float32)),
        ]
        db_nodes = [
            _pb_node(
                "Conv",
                "db_c0",
                ["x", "db.w", "db.b"],
                ["db_c0_out"],
                [_pb_attr_ints("kernel_shape", [3, 3]), _pb_attr_ints("strides", [1, 1]), _pb_attr_ints("pads", [1, 1, 1, 1])],
            ),
            _pb_node("Sigmoid", "db_sig", ["db_c0_out"], ["prob"]),
        ]
        db_bytes = _pb_model(db_inits, db_nodes, {})

        with tempfile.TemporaryDirectory(prefix="q4ocr_turath_h96_") as td:
            tdp = Path(td)
            r_onnx = tdp / "waraqa-turath-h96-fp32.onnx"
            l_onnx = tdp / "lines.onnx"
            out_h96 = tdp / "waraqa_turath_h96_q8.q4ocr"
            r_onnx.write_bytes(reader_bytes)
            l_onnx.write_bytes(db_bytes)

            # 1) Strict preset guard: --arch waraqa-v1 must REJECT H=96 / 10L ONNX
            with self.assertRaises(ValueError):
                packer.pack_q4ocr(r_onnx, l_onnx, out_h96, arch="waraqa-v1")

            # 2) CLI --arch waraqa-turath-h96 pack + round-trip verification
            res = subprocess.run(
                [
                    sys.executable,
                    str(THIS_DIR / "pack_waraqa_q4ocr.py"),
                    "--arch",
                    "waraqa-turath-h96",
                    "--reader-onnx",
                    str(r_onnx),
                    "--lines-onnx",
                    str(l_onnx),
                    "--out",
                    str(out_h96),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            summary = json.loads(res.stdout)
            self.assertEqual(summary["arch"], "waraqa-turath-h96")
            self.assertEqual(summary["model_version"], "waraqa-turath-h96-q8row")
            self.assertTrue(summary["stats"]["all_q8_k_mod8_zero"])
            # 33.1M params quantized to INT8 Q8_ROW -> ~33 MB compact container!
            self.assertGreater(summary["total_mb"], 31.0)
            self.assertLess(summary["total_mb"], 36.0)

            loaded = packer.read_q4ocr(out_h96, verify_sha256=True)
            rcfg = loaded["reader_cfg"]
            self.assertEqual(rcfg["line_height"], 96)
            self.assertEqual(rcfg["max_width"], 3072)
            self.assertEqual(rcfg["d_model"], 512)
            self.assertEqual(rcfg["n_heads"], 8)
            self.assertEqual(rcfg["n_layers"], 10)
            self.assertEqual(rcfg["ffn_dim"], 2048)
            self.assertEqual(rcfg["n_classes"], 224)

            # 3) --arch auto must also detect waraqa-turath-h96 identically
            out_auto = tdp / "auto.q4ocr"
            s_auto = packer.pack_q4ocr(r_onnx, l_onnx, out_auto, arch="auto")
            self.assertEqual(s_auto["arch"], "waraqa-turath-h96")
            self.assertEqual(s_auto["file_sha256"], summary["file_sha256"])

            # 4) Numerical parity check on H=96 synthetic line: FP32 vs W8A32 vs W8A8
            fp32_cfg, fp32_alpha, fp32_tensors = packer.extract_reader_tensors(r_onnx, arch="waraqa-turath-h96")
            fp32_model = {
                "reader_cfg": fp32_cfg,
                "alphabet": fp32_alpha,
                "tensors_by_name": {
                    nm: {"name": nm, "dtype": packer.Q4OCR_DTYPE_FP32, "shape": arr.shape, "data": arr, "scales": None}
                    for nm, arr, _dt in fp32_tensors
                },
            }
            x_h96 = rng.uniform(0.0, 1.0, size=(1, 1, 96, 64)).astype(np.float32)
            widths = np.array([56], dtype=np.int64)
            _lp_f, lg_f, lens = run_reader_q4ocr(fp32_model, x_h96, widths, mode="w8a32")
            _lp_a32, lg_a32, _ = run_reader_q4ocr(loaded, x_h96, widths, mode="w8a32")
            _lp_a8, lg_a8, _ = run_reader_q4ocr(loaded, x_h96, widths, mode="w8a8")
            self.assertEqual(lg_f.shape, (1, 16, 224))
            n_t = int(lens[0])
            self.assertGreaterEqual(cos_sim_f64(lg_f[0, :n_t], lg_a32[0, :n_t]), 0.999)
            self.assertGreaterEqual(cos_sim_f64(lg_f[0, :n_t], lg_a8[0, :n_t]), 0.998)

    def test_hw_quant_ocr_hygiene_and_cli_help(self) -> None:
        leak_re = re.compile(r"C:\\Users|D:\\AI|192\.168\.|10\.\d+\.\d+\.\d+")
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
        # Verify pack_waraqa_q4ocr.py --help exits 0
        res = subprocess.run(
            [sys.executable, str(THIS_DIR / "pack_waraqa_q4ocr.py"), "--help"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
