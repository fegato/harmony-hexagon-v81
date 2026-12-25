#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# Includes or derived from FITQ 2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0 (FORMAT.md sections 1-4).
"""
hw_quant/dflash2_v5/fitq2_teacher.py
====================================

Zero-Drift FITQ 2.0 Container v2 Reader, Normative Block-128 Dynamic `A8` Linear
Wrapper, and `Fitq2OnlineCoResidentTeacher` for Harmony V7 Bilingual `DFlash2`
On-Policy Co-Distillation.

Why this adapter exists (`V7_AUDIT_04_SPECDECODE_SOTA.md` P0-2):
  - `train_codistill_v5.py:FitqOnlineCoResidentTeacher` was locked to FITQ 1.0 `.fitq`
    (`HxFile` + `fitq.eval._apply_hx_layer`), which crashes on FITQ 2.0 sharded
    `safetensors` + `fitq_manifest.json`.
  - `Fitq2OnlineCoResidentTeacher` reads FITQ 2.0 Container v2 (`version == 2`,
    `tile_order == "input_major"`) cleanly with:
      * Full support for all 15 canonical FITQ 2.0 trellis codes (`fq0p5`..`fq6`),
        `plain8`, `int8row`, `packedrow` (full + short tail rings), `exact`, and
        `signs` bit-vectors; unconditional refusal of legacy FITQ 1.0 codes (`t2..t6`).
      * Exact FP32 `s_row` (normal finite `|s| >= 2^-126`) + FP64 unrotation parity
        matching `Morrowmake/fitq@v2.0.0` (`FORMAT.md` §1–§4) and `hw_quant/v4/fitq2_ref.h`.
      * Normative block-128 dynamic `A8` activation quantization (IEEE-754 ties-to-even
        + `1e-8` floor) applied in the exact rotated input space `H_in @ (D_in * x)`.
      * Both production streaming mode (layer-by-layer 40-layer Qwen4 trunk on Colab
        A100/G4 via `fitq.convert.arch.load_arch` + `LayerPrefetcher` + `ple_ctx`) and
        standalone resident `nn.Module` mode (offline CPU/GPU unit tests with zero
        external `fitq` repository dependency!).
      * Seamless `SwiftOverlayBank` optional support (`swift_bank=None` cleanly runs
        Base-only V7 bilingual co-distillation with zero duplicate passes).
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import hashlib
import inspect
import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate4_dflash2_v5_ceiling as g4  # noqa: E402

# =============================================================================
# 1. FITQ 2.0 Normative Constants & Unified 15-Code Trellis Registry
# =============================================================================

FITQ2_FORMAT_TAG = "FITQ"
FITQ2_VERSION = 2
FITQ2_TILE_ORDER = "input_major"
FITQ2_VALID_SNAPSHOTS = frozenset({"2.0", "2.0-dev"})
FITQ2_ALIGN_TENSOR = 256
FITQ2_ALIGN_SHARD = 16384
FITQ2_TOP_LEVEL_KEYS = frozenset({"format", "meta", "tensors", "tile_order", "version"})
FITQ2_VALID_KINDS = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
FITQ2_RETIRED_KINDS = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
LEGACY_FITQ10_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

FITQ2_K0: Tuple[int, int, int, int] = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ2_K1: Tuple[int, int, int, int] = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

FP32_MIN_NORMAL = float(np.ldexp(1.0, -126))
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_SAFETENSORS_DTYPES: Dict[str, Tuple[int, Optional[str]]] = {
    "BOOL":    (1, "|u1"),
    "U8":      (1, "|u1"),
    "I8":      (1, "|i1"),
    "U16":     (2, "<u2"),
    "I16":     (2, "<i2"),
    "U32":     (4, "<u4"),
    "I32":     (4, "<i4"),
    "U64":     (8, "<u8"),
    "I64":     (8, "<i8"),
    "F16":     (2, "<f2"),
    "BF16":    (2, "<u2"),
    "F32":     (4, "<f4"),
    "F64":     (8, "<f8"),
    "F8_E4M3": (1, "|u1"),
    "F8_E5M2": (1, "|u1"),
}


class Fitq2ContainerError(ValueError):
    """Raised when a FITQ 2.0 Container v2 directory, manifest, shard, or tensor is invalid."""


@dataclasses.dataclass(frozen=True)
class Fq2CodeSpec:
    name: str
    code_id: int
    rate: float
    mode_id: int      # 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int            # uint32 words per 16x16 (256-weight) tile
    q_max: int
    centre: float
    default_unit_u32: int

    @property
    def default_unit_f32(self) -> float:
        return struct.unpack("<f", struct.pack("<I", self.default_unit_u32))[0]


FQ2_CODES: Dict[str, Fq2CodeSpec] = {
    "fq0p5":  Fq2CodeSpec("fq0p5",  0,  0.50, 19, 16, 32,  8, 0, 1, 0,  4,   3,   1.5, 0x3F40BFF2),
    "fq0p75": Fq2CodeSpec("fq0p75", 1,  0.75, 17, 16, 32, 12, 0, 1, 0,  6,   2,   1.0, 0x3FA43882),
    "fq1":    Fq2CodeSpec("fq1",    2,  1.00, 16,  8, 32,  8, 0, 1, 0,  8,  15,   7.5, 0x3E56958A),
    "fq1p25": Fq2CodeSpec("fq1p25", 3,  1.25,  1,  8, 32, 10, 0, 1, 0, 10,  30,  15.0, 0x3E18AD25),
    "fq1p5":  Fq2CodeSpec("fq1p5",  4,  1.50,  1,  8, 32, 12, 0, 1, 0, 12,  30,  15.0, 0x3E19EED5),
    "fq1p75": Fq2CodeSpec("fq1p75", 5,  1.75,  1,  4, 32,  7, 0, 1, 0, 14,  30,  15.0, 0x3E24ED9B),
    "fq2":    Fq2CodeSpec("fq2",    6,  2.00,  2,  4, 32,  8, 0, 1, 0, 16,  45,  22.5, 0x3E004030),
    "fq2p5":  Fq2CodeSpec("fq2p5",  7,  2.50,  2,  4, 32, 10, 0, 1, 0, 20,  45,  22.5, 0x3E05617A),
    "fq3":    Fq2CodeSpec("fq3",    8,  3.00,  1,  4, 32,  8, 1, 1, 8, 24,  38,  19.0, 0x3E18A01C),
    "fq3p5":  Fq2CodeSpec("fq3p5",  9,  3.50,  1,  4, 24,  6, 2, 1, 4, 28,  42,  21.0, 0x3E14F4B8),
    "fq4":    Fq2CodeSpec("fq4",   10,  4.00,  2,  4, 32,  8, 2, 1, 4, 32,  57,  28.5, 0x3DF62ACF),
    "fq4p5":  Fq2CodeSpec("fq4p5", 11,  4.50,  2,  4, 32, 10, 2, 1, 4, 36,  57,  28.5, 0x3DFCE181),
    "fq5":    Fq2CodeSpec("fq5",   12,  5.00,  2,  4, 32,  8, 3, 4, 7, 40, 229, 114.5, 0x3D073D59),
    "fq5p5":  Fq2CodeSpec("fq5p5", 13,  5.50,  2,  4, 24,  6, 4, 3, 4, 44, 195,  97.5, 0x3D1DDC2B),
    "fq6":    Fq2CodeSpec("fq6",   14,  6.00,  3,  4, 32,  8, 4, 3, 4, 48, 240, 120.0, 0x3D116618),
}


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_pow2(n: Any) -> bool:
    return _is_strict_int(n) and n > 0 and (n & (n - 1)) == 0


def get_fq2_code(code_name: Any) -> Fq2CodeSpec:
    """Resolve a canonical FITQ 2.0 code (`fq0p5`..`fq6`), refusing FITQ 1.0 `t2..t6`."""
    if not isinstance(code_name, str) or not code_name:
        raise Fitq2ContainerError(f"Invalid FITQ 2.0 code name: {code_name!r}")
    if code_name in LEGACY_FITQ10_CODES:
        raise Fitq2ContainerError(
            f"Legacy FITQ 1.0 trellis code {code_name!r} is forbidden in FITQ 2.0 Container v2"
        )
    spec = FQ2_CODES.get(code_name)
    if spec is None:
        raise Fitq2ContainerError(f"Unknown FITQ 2.0 trellis code: {code_name!r}")
    return spec


def detect_fitq_container_version(fitq_model_dir: Path | str) -> str:
    """Detect whether `fitq_model_dir` is FITQ 2.0 Container v2 (`fitq2`) or FITQ 1.0 (`fitq1`)."""
    p = Path(fitq_model_dir)
    if p.is_file() and p.name == "fitq_manifest.json":
        return "fitq2"
    if p.is_dir() and (p / "fitq_manifest.json").is_file():
        return "fitq2"
    if p.is_file() and p.suffix == ".fitq":
        return "fitq1"
    if p.is_dir():
        if any(p.glob("*.fitq")) or (p / "weights.fitq").is_file() or (p / "model.fitq").is_file():
            return "fitq1"
        if any(p.glob("*.fitq.shard*")):
            return "fitq1"
    raise FileNotFoundError(
        f"Could not detect FITQ 2.0 (fitq_manifest.json) or FITQ 1.0 (.fitq) checkpoint in {p}"
    )


# =============================================================================
# 2. Exact Trellis Decoder, RHT Unrotation & Block-128 Dynamic A8 Quantizer
# =============================================================================

def ring_word_counts(spec: Fq2CodeSpec, n_steps: int) -> Tuple[int, int]:
    """Return `(w_coarse, w_fine)` uint32 word counts for a ring of `n_steps` steps."""
    wc = (n_steps * spec.kS_c + 31) // 32
    if spec.f_bits == 0:
        wf = 0
    elif spec.f_bits == 1:
        wf = (n_steps + 7) // 8
    elif spec.f_bits == 2:
        wf = n_steps // 4
    elif spec.f_bits == 3:
        wf = (3 * n_steps + 7) // 8
    elif spec.f_bits == 4:
        wf = n_steps // 2
    else:
        raise Fitq2ContainerError(f"Unsupported f_bits={spec.f_bits} for {spec.name}")
    return wc, wf


def packedrow_words(spec: Fq2CodeSpec, row_width: int) -> int:
    """Return exact uint32 words per row for a `packedrow` tensor of width `row_width`."""
    if not _is_strict_int(row_width) or row_width < 32 or (row_width % 32) != 0:
        raise Fitq2ContainerError(f"packedrow width={row_width} must be a positive multiple of 32")
    if spec.V == 16 and (row_width % 64) != 0:
        raise Fitq2ContainerError(f"V=16 code {spec.name} requires width % 64 == 0, got {row_width}")
    total_w = (row_width // 256) * spec.W
    rem = row_width % 256
    if rem > 0:
        n_steps = rem // spec.V
        if (n_steps % 4) != 0 or (n_steps * spec.kS_c) < spec.L:
            raise Fitq2ContainerError(f"Invalid packedrow tail width={rem} for {spec.name}")
        wc, wf = ring_word_counts(spec, n_steps)
        total_w += wc + wf
    return total_w


def validate_ring_pad_bits(spec: Fq2CodeSpec, words_u32: np.ndarray, ring_vals: int) -> None:
    """Verify ring width and strict zero trailing pad bits on coarse and fine words."""
    if ring_vals <= 0 or ring_vals > 256 or (ring_vals % 32) != 0:
        raise Fitq2ContainerError(f"Invalid ring_vals={ring_vals} for {spec.name}")
    if spec.V == 16 and (ring_vals % 64) != 0:
        raise Fitq2ContainerError(f"V=16 code {spec.name} requires ring_vals % 64 == 0, got {ring_vals}")
    n_steps = ring_vals // spec.V
    if (n_steps % 4) != 0 or (n_steps * spec.kS_c) < spec.L:
        raise Fitq2ContainerError(f"Invalid ring geometry: {spec.name} ring_vals={ring_vals}")
    wc, wf = ring_word_counts(spec, n_steps)
    w = np.asarray(words_u32, dtype=np.uint32)
    if w.ndim == 1:
        w = w[None, :]
    if w.shape[-1] != wc + wf:
        raise Fitq2ContainerError(f"Ring word count {w.shape[-1]} != expected {wc + wf} for {spec.name}/{ring_vals}")
    cpad = 32 * wc - n_steps * spec.kS_c
    if cpad > 0:
        mask = np.uint32((1 << cpad) - 1)
        if np.any((w[..., wc - 1] & mask) != 0):
            raise Fitq2ContainerError(f"Non-zero coarse pad bits in {spec.name}/{ring_vals}")
    if spec.f_bits == 1 and (n_steps % 8) == 4:
        if np.any((w[..., wc + wf - 1] & np.uint32(0xF0F0F0F0)) != 0):
            raise Fitq2ContainerError(f"Non-zero fine tail pad bits (f=1) in {spec.name}/{ring_vals}")
    elif spec.f_bits == 3 and (n_steps % 8) == 4:
        tail_or = w[..., wc + wf - 2] | w[..., wc + wf - 1]
        if np.any((tail_or & np.uint32(0xC0C0C0C0)) != 0):
            raise Fitq2ContainerError(f"Non-zero fine tail pad bits (f=3) in {spec.name}/{ring_vals}")


def decode_ring_u8(
    code_name: str, words_u32: np.ndarray, ring_vals: int = 256, *, check_pad: bool = True
) -> np.ndarray:
    """Decode FITQ 2.0 trellis rings `[..., W_ring]` uint32 -> `[..., ring_vals]` uint8 (0-ULP FORMAT.md §2-§3)."""
    spec = get_fq2_code(code_name)
    w_in = np.asarray(words_u32, dtype=np.uint32)
    orig_shape = w_in.shape[:-1]
    w2d = w_in.reshape(-1, w_in.shape[-1])
    if check_pad:
        validate_ring_pad_bits(spec, w2d, ring_vals)

    n_rings = w2d.shape[0]
    n_steps = ring_vals // spec.V
    wc, wf = ring_word_counts(spec, n_steps)
    total_bits = n_steps * spec.kS_c
    state_mask = (1 << spec.L) - 1

    fw = np.zeros((n_rings, n_steps), dtype=np.uint32)
    if spec.f_bits > 0:
        pw = w2d[:, wc : wc + wf]
        if spec.f_bits == 1:
            ng = n_steps // 8
            for g in range(ng):
                u = pw[:, g]
                for s in range(8):
                    fw[:, 8 * g + s] = (u >> np.uint32(s)) & np.uint32(0x01010101)
            if (n_steps % 8) == 4:
                u = pw[:, ng]
                for s in range(4):
                    fw[:, 8 * ng + s] = (u >> np.uint32(s)) & np.uint32(0x01010101)
        elif spec.f_bits == 2:
            for g in range(n_steps // 4):
                u = pw[:, g]
                for s in range(4):
                    fw[:, 4 * g + s] = (u >> np.uint32(2 * s)) & np.uint32(0x03030303)
        elif spec.f_bits == 3:
            ng = n_steps // 8
            for g in range(ng):
                u0, u1, u2 = pw[:, 3 * g], pw[:, 3 * g + 1], pw[:, 3 * g + 2]
                fw[:, 8 * g + 0] = u0 & np.uint32(0x07070707)
                fw[:, 8 * g + 1] = (u0 >> np.uint32(3)) & np.uint32(0x07070707)
                fw[:, 8 * g + 2] = u1 & np.uint32(0x07070707)
                fw[:, 8 * g + 3] = (u1 >> np.uint32(3)) & np.uint32(0x07070707)
                fw[:, 8 * g + 4] = u2 & np.uint32(0x07070707)
                fw[:, 8 * g + 5] = (u2 >> np.uint32(3)) & np.uint32(0x07070707)
                fw[:, 8 * g + 6] = ((u0 >> np.uint32(6)) & np.uint32(0x03030303)) | (
                    (u1 >> np.uint32(4)) & np.uint32(0x04040404)
                )
                fw[:, 8 * g + 7] = ((u1 >> np.uint32(7)) & np.uint32(0x01010101)) | (
                    (u2 >> np.uint32(5)) & np.uint32(0x06060606)
                )
            if (n_steps % 8) == 4:
                u0, u1 = pw[:, 3 * ng], pw[:, 3 * ng + 1]
                fw[:, 8 * ng + 0] = u0 & np.uint32(0x07070707)
                fw[:, 8 * ng + 1] = (u0 >> np.uint32(3)) & np.uint32(0x07070707)
                fw[:, 8 * ng + 2] = u1 & np.uint32(0x07070707)
                fw[:, 8 * ng + 3] = (u1 >> np.uint32(3)) & np.uint32(0x07070707)
        elif spec.f_bits == 4:
            for g in range(n_steps // 2):
                u = pw[:, g]
                fw[:, 2 * g + 0] = u & np.uint32(0x0F0F0F0F)
                fw[:, 2 * g + 1] = (u >> np.uint32(4)) & np.uint32(0x0F0F0F0F)

    w_coarse = w2d[:, :wc]
    bit_pos = np.arange(total_bits, dtype=np.int64)
    w_idx = bit_pos >> 5
    b_shift = (31 - (bit_pos & 31)).astype(np.uint32)
    bits_msb = ((w_coarse[:, w_idx] >> b_shift[None, :]) & np.uint32(1)).astype(np.uint32)

    out_q = np.empty((n_rings, ring_vals), dtype=np.uint8)
    m32 = np.uint64(0xFFFFFFFF)
    nq = spec.V // 4
    sc_u = np.uint32(spec.sc)
    delta_u = np.uint32(spec.delta)
    bit_weights = np.uint32(1) << np.arange(spec.L - 1, -1, -1, dtype=np.uint32)

    for t in range(n_steps):
        end_bit = (t + 1) * spec.kS_c
        positions = (end_bit - spec.L + np.arange(spec.L, dtype=np.int64)) % total_bits
        st = (bits_msb[:, positions] * bit_weights[None, :]).sum(axis=1, dtype=np.uint64) & np.uint64(state_mask)
        ph = t & 3
        a_u = ((st * np.uint64(FITQ2_K0[ph])) & m32).astype(np.uint32)
        b_u = ((st * np.uint64(FITQ2_K1[ph])) & m32).astype(np.uint32)

        for q in range(nq):
            if spec.mode_id == 1:  # Q2
                x_u = a_u if q == 0 else b_u
                cw = np.uint32(x_u - np.uint32(15) * ((x_u >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
            elif spec.mode_id == 2:  # Q3
                a_nib = np.uint32(a_u - np.uint32(15) * ((a_u >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
                cw = np.uint32(a_nib + (b_u & np.uint32(0x0F0F0F0F)))
            elif spec.mode_id == 3:  # Q4
                a_nib = np.uint32(a_u - np.uint32(15) * ((a_u >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
                b_nib = np.uint32(b_u - np.uint32(15) * ((b_u >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
                cw = np.uint32(a_nib + b_nib)
            elif spec.mode_id == 16:  # U4_V8
                cw = (a_u & np.uint32(0x0F0F0F0F)) if q == 0 else ((a_u >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
            elif spec.mode_id == 17:  # V16_TERN
                s_u = np.uint32(a_u - ((a_u >> np.uint32(1)) & np.uint32(0x55555555)))
                cw = (s_u >> np.uint32(2 * q)) & np.uint32(0x03030303)
            elif spec.mode_id == 19:  # V16_LIN
                cw = (a_u >> np.uint32(2 * q)) & np.uint32(0x03030303)
            else:
                raise Fitq2ContainerError(f"Unknown mode_id={spec.mode_id}")

            for e in range(4):
                v = 4 * q + e
                cv = (cw >> np.uint32(8 * e)) & np.uint32(0xFF)
                if spec.f_bits > 0 and v < 4:
                    fv = (fw[:, t] >> np.uint32(8 * v)) & np.uint32(0xFF)
                    qv = sc_u * cv + delta_u * fv
                else:
                    qv = sc_u * cv
                out_q[:, t * spec.V + v] = qv.astype(np.uint8)

    return out_q.reshape(*orig_shape, ring_vals)


def unpack_sign_bits_f32(bits_u32: np.ndarray, n: int) -> np.ndarray:
    """Unpack FITQ 2.0 LSB-first uint32 sign bitmask (`bit==1 -> -1.0`, `bit==0 -> +1.0`)."""
    arr = np.asarray(bits_u32, dtype=np.uint32).reshape(-1)
    idx = np.arange(n, dtype=np.int64)
    bit = ((arr[idx >> 5] >> (idx & 31).astype(np.uint32)) & np.uint32(1))
    return np.where(bit != 0, np.float32(-1.0), np.float32(1.0))


def pack_sign_bits_u32(signs: np.ndarray) -> np.ndarray:
    """Pack `{+1, -1}` signs into FITQ 2.0 LSB-first uint32 bitmask (`-1 -> 1`, `+1 -> 0`, unused hi bits 0)."""
    s = np.asarray(signs).reshape(-1)
    n = int(s.shape[0])
    n_words = (n + 31) // 32
    out = np.zeros(n_words, dtype="<u4")
    neg = np.nonzero(s < 0)[0]
    for idx in neg.tolist():
        out[idx >> 5] |= np.uint32(1 << (idx & 31))
    return out


def fwht_last_dim_f64(x: np.ndarray, blk: int) -> np.ndarray:
    """Normative FP64 Sylvester Hadamard block transform (`1/sqrt(blk)`) along last axis."""
    if blk <= 1:
        return x.astype(np.float64, copy=False)
    if not _is_pow2(blk) or (x.shape[-1] % blk) != 0:
        raise Fitq2ContainerError(f"Invalid FWHT blk={blk} for last dim {x.shape[-1]}")
    orig_shape = x.shape
    y = x.astype(np.float64, copy=True).reshape(-1, blk)
    h = 1
    while h < blk:
        y = y.reshape(-1, blk // (2 * h), 2, h)
        u = y[:, :, 0, :]
        v = y[:, :, 1, :]
        y = np.concatenate([u + v, u - v], axis=-1).reshape(-1, blk)
        h <<= 1
    y *= 1.0 / math.sqrt(float(blk))
    return y.reshape(orig_shape)


def fwht_last_dim_torch(x: torch.Tensor, blk: int) -> torch.Tensor:
    """Normalized Sylvester Hadamard block transform (`1/sqrt(blk)`) along last axis in PyTorch."""
    if blk <= 1:
        return x
    if not _is_pow2(blk) or (x.shape[-1] % blk) != 0:
        raise Fitq2ContainerError(f"Invalid FWHT blk={blk} for last dim {x.shape[-1]}")
    orig_shape = x.shape
    y = x.reshape(-1, blk)
    h = 1
    while h < blk:
        y = y.reshape(-1, blk // (2 * h), 2, h)
        u = y[:, :, 0, :]
        v = y[:, :, 1, :]
        y = torch.cat([u + v, u - v], dim=-1).reshape(-1, blk)
        h <<= 1
    return (y * (1.0 / math.sqrt(float(blk)))).reshape(orig_shape)


def unrotate_fitq2_weight_f64_to_f32(
    w_rot_f32: np.ndarray,
    *,
    rot_in: int,
    rot_out: int,
    in_signs_f32: Optional[np.ndarray] = None,
    out_signs_f32: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact FORMAT.md §1.3 FP64 unrotation (`W = D_out H_out W_rot H_in D_in`), rounded once to FP32."""
    w = np.asarray(w_rot_f32, dtype=np.float64)
    if rot_in > 1:
        w = fwht_last_dim_f64(w, rot_in)
    if in_signs_f32 is not None:
        w = w * in_signs_f32.astype(np.float64)[None, :]
    if rot_out > 1:
        w = fwht_last_dim_f64(w.T, rot_out).T
    if out_signs_f32 is not None:
        w = w * out_signs_f32.astype(np.float64)[:, None]
    return np.ascontiguousarray(w, dtype=np.float32)


def quantize_a8_block128_torch(
    x_rot: torch.Tensor,
    *,
    block_size: Optional[int] = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normative FITQ 2.0 block-128 dynamic INT8 activation quantizer (FORMAT.md §4).

    Uses FP32 ties-to-even (`torch.round`) and `1e-8` amax zero-floor with effective block size
    `b_a8 = min(block_size, K & -K)` (or whole-token `K` when `block_size is None`).
    Returns `(a_i8 [..., K] int8, scales [..., n_blocks] float32, x_dequant [..., K] float32)`.
    """
    xf = x_rot.float()
    orig_prefix = xf.shape[:-1]
    k_dim = int(xf.shape[-1])
    if block_size is None:
        b_a8 = k_dim
    else:
        if not _is_pow2(block_size) or block_size < 16:
            raise Fitq2ContainerError(f"Invalid a8_block_size={block_size}")
        b_a8 = min(int(block_size), k_dim & -k_dim)
    n_blocks = k_dim // b_a8
    xb = xf.reshape(-1, n_blocks, b_a8)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    s_inv = 127.0 / amax
    a_f = torch.round(xb * s_inv).clamp(-127.0, 127.0)
    scales = amax / 127.0
    x_dq = (a_f * scales).reshape(*orig_prefix, k_dim)
    return (
        a_f.to(torch.int8).reshape(*orig_prefix, k_dim),
        scales.squeeze(-1).reshape(*orig_prefix, n_blocks),
        x_dq,
    )


# =============================================================================
# 3. Pure-Python + NumPy FITQ 2.0 Container v2 Reader
# =============================================================================

@dataclasses.dataclass(frozen=True)
class _SafetensorEntry:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    start: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.start


class _SafetensorsShardV2:
    """Minimal zero-dependency safetensors shard reader validating FITQ 2.0 alignment."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise Fitq2ContainerError(f"Missing safetensors shard: {self.path}")
        self.file_size = self.path.stat().st_size
        if self.file_size < 16:
            raise Fitq2ContainerError(f"Safetensors shard too small ({self.file_size} B): {self.path.name}")
        with self.path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or 8 + hdr_len > self.file_size:
                raise Fitq2ContainerError(f"Invalid safetensors header_len={hdr_len} in {self.path.name}")
            hdr_raw = f.read(hdr_len)
        self.data_offset = 8 + int(hdr_len)
        self.data_size = self.file_size - self.data_offset
        if (self.data_offset % FITQ2_ALIGN_TENSOR) != 0:
            raise Fitq2ContainerError(f"Shard {self.path.name} data_offset={self.data_offset} not 256B-aligned")
        if (self.file_size % FITQ2_ALIGN_SHARD) != 0:
            raise Fitq2ContainerError(f"Shard {self.path.name} size={self.file_size} not 16KiB-aligned")

        hdr_obj = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(hdr_obj, dict):
            raise Fitq2ContainerError(f"Malformed safetensors header in {self.path.name}")
        self.metadata: Dict[str, str] = {
            str(k): str(v) for k, v in (hdr_obj.get("__metadata__") or {}).items()
        }
        self.entries: Dict[str, _SafetensorEntry] = {}
        for tname, info in hdr_obj.items():
            if tname == "__metadata__":
                continue
            dt = info["dtype"]
            if dt not in _SAFETENSORS_DTYPES:
                raise Fitq2ContainerError(f"Unsupported dtype {dt!r} for {tname!r} in {self.path.name}")
            sh = tuple(int(x) for x in info["shape"])
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if s0 < 0 or s1 < s0 or s1 > self.data_size:
                raise Fitq2ContainerError(f"Out-of-bounds offsets [{s0},{s1}] for {tname!r}")
            self.entries[tname] = _SafetensorEntry(tname, dt, sh, s0, s1)

    def read_bytes(self, name: str) -> bytes:
        ent = self.entries.get(name)
        if ent is None:
            raise Fitq2ContainerError(f"Tensor part {name!r} missing in shard {self.path.name}")
        with self.path.open("rb") as f:
            f.seek(self.data_offset + ent.start)
            buf = f.read(ent.nbytes)
        if len(buf) != ent.nbytes:
            raise Fitq2ContainerError(f"Truncated read for {name!r} in {self.path.name}")
        return buf

    def read_numpy(self, name: str) -> np.ndarray:
        ent = self.entries[name]
        np_dt = _SAFETENSORS_DTYPES[ent.dtype][1]
        assert np_dt is not None
        return np.frombuffer(self.read_bytes(name), dtype=np.dtype(np_dt)).reshape(ent.shape).copy()


@dataclasses.dataclass
class Fitq2RotatedWeight:
    """Decoded weight matrix in FITQ 2.0 rotated space plus exact RHT metadata."""
    name: str
    kind: str
    code: Optional[str]
    weight_rot: torch.Tensor                 # [N, K] FP32 in rotated space
    rot_in: int
    rot_out: int
    in_signs: Optional[torch.Tensor]         # [K] FP32 in {+1, -1}
    out_signs: Optional[torch.Tensor]        # [N] FP32 in {+1, -1}


class Fitq2ContainerV2:
    """Zero-drift reader for FITQ 2.0 Container v2 (`fitq_manifest.json` + sharded `.safetensors`)."""

    def __init__(
        self,
        checkpoint_dir: Path | str,
        *,
        verify_signature: bool = True,
        allow_partial: bool = False,
    ) -> None:
        root = Path(checkpoint_dir)
        if root.is_file() and root.name == "fitq_manifest.json":
            root = root.parent
        if not root.is_dir():
            raise Fitq2ContainerError(f"FITQ 2.0 checkpoint directory not found: {root}")
        self.root = root.resolve()

        mp = self.root / "fitq_manifest.json"
        if not mp.is_file():
            raise Fitq2ContainerError(f"Missing fitq_manifest.json in {self.root}")
        raw_manifest = mp.read_bytes()
        try:
            manifest = json.loads(raw_manifest.decode("ascii"))
        except Exception as exc:
            raise Fitq2ContainerError(f"Malformed canonical ASCII fitq_manifest.json: {exc}") from None

        if not isinstance(manifest, dict) or set(manifest.keys()) != FITQ2_TOP_LEVEL_KEYS:
            raise Fitq2ContainerError(f"Invalid FITQ 2.0 manifest top-level keys: {sorted(manifest.keys())}")
        if manifest["format"] != FITQ2_FORMAT_TAG or manifest["version"] != FITQ2_VERSION:
            raise Fitq2ContainerError(
                f"Expected format={FITQ2_FORMAT_TAG!r} version={FITQ2_VERSION}, "
                f"got format={manifest['format']!r} version={manifest['version']!r}"
            )
        if manifest["tile_order"] != FITQ2_TILE_ORDER:
            raise Fitq2ContainerError(f"Unsupported tile_order={manifest['tile_order']!r}")

        meta = manifest["meta"]
        if not isinstance(meta, dict):
            raise Fitq2ContainerError("manifest.meta must be a JSON object")
        snapshot = meta.get("snapshot")
        if snapshot not in FITQ2_VALID_SNAPSHOTS:
            raise Fitq2ContainerError(f"Unsupported meta.snapshot={snapshot!r}")
        if meta.get("partial") is not None and not allow_partial:
            raise Fitq2ContainerError(f"Refusing partial FITQ 2.0 checkpoint: {meta['partial']!r}")
        if meta.get("trim") is not None and not allow_partial:
            raise Fitq2ContainerError(f"Refusing trimmed FITQ 2.0 checkpoint: {meta['trim']!r}")

        a8b = meta.get("a8_block_size", 128)
        if a8b is not None and (not _is_pow2(a8b) or a8b < 16):
            raise Fitq2ContainerError(f"Invalid meta.a8_block_size={a8b!r}")
        self.a8_block_size: Optional[int] = a8b

        if verify_signature:
            sig = meta.get("signature")
            if not isinstance(sig, str) or not _HEX64_RE.fullmatch(sig):
                raise Fitq2ContainerError(f"Invalid meta.signature={sig!r}")
            raw_ascii = raw_manifest.decode("ascii")
            needle = f'"signature":"{sig}"'
            if raw_ascii.count(needle) != 1:
                raise Fitq2ContainerError("Canonical meta.signature not uniquely located in manifest")
            zeroed = raw_ascii.replace(needle, f'"signature":"{"0" * 64}"', 1).encode("ascii")
            got_sig = hashlib.sha256(zeroed).hexdigest()
            if got_sig != sig:
                raise Fitq2ContainerError(f"fitq_manifest.json signature mismatch: got={got_sig} stored={sig}")

        shards_meta = meta.get("shards")
        if not isinstance(shards_meta, list) or not shards_meta:
            raise Fitq2ContainerError("manifest.meta.shards must be a non-empty list")

        self.shards: List[_SafetensorsShardV2] = []
        for idx, sm in enumerate(shards_meta):
            if not isinstance(sm, dict):
                raise Fitq2ContainerError(f"meta.shards[{idx}] must be a JSON object")
            sfile = sm.get("file")
            sbytes = sm.get("bytes")
            sdoff = sm.get("data_offset")
            ssha = sm.get("sha256")
            if not isinstance(sfile, str) or not _SAFE_FILENAME_RE.fullmatch(sfile) or not sfile.endswith(".safetensors"):
                raise Fitq2ContainerError(f"Illegal shard filename in meta.shards[{idx}]: {sfile!r}")
            if not _is_strict_int(sbytes) or not _is_strict_int(sdoff):
                raise Fitq2ContainerError(f"Invalid bytes/data_offset in meta.shards[{idx}]: {sm!r}")
            if verify_signature and (not isinstance(ssha, str) or not _HEX64_RE.fullmatch(ssha)):
                raise Fitq2ContainerError(f"Invalid sha256 in meta.shards[{idx}]: {ssha!r}")
            sp = (self.root / sfile).resolve()
            if sp.parent != self.root or not sp.is_file():
                raise Fitq2ContainerError(f"Shard path escapes root or missing: {sfile!r}")
            sh_obj = _SafetensorsShardV2(sp)
            if sh_obj.file_size != sbytes:
                raise Fitq2ContainerError(
                    f"Shard {sfile!r} byte size mismatch: disk={sh_obj.file_size} != manifest={sbytes}"
                )
            if sh_obj.data_offset != sdoff:
                raise Fitq2ContainerError(
                    f"Shard {sfile!r} data_offset mismatch: disk={sh_obj.data_offset} != manifest={sdoff}"
                )
            if sh_obj.metadata.get("format") != "fitq" or sh_obj.metadata.get("tile_order") != FITQ2_TILE_ORDER:
                raise Fitq2ContainerError(f"Shard {sfile!r} missing FITQ 2.0 __metadata__")
            if verify_signature:
                h = hashlib.sha256()
                with sp.open("rb") as sf:
                    while True:
                        chunk = sf.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                got_ssha = h.hexdigest()
                if got_ssha != ssha:
                    raise Fitq2ContainerError(
                        f"Shard {sfile!r} SHA-256 mismatch: disk={got_ssha} != manifest={ssha}"
                    )
            self.shards.append(sh_obj)

        self.manifest = manifest
        self.meta: Dict[str, Any] = meta
        self.tensors: Dict[str, Dict[str, Any]] = manifest["tensors"]
        self._signs_cache: Dict[str, np.ndarray] = {}

        # Fail-closed validation on code names & storage kinds across manifest
        for tname, rec in self.tensors.items():
            kind = rec.get("kind")
            if kind in FITQ2_RETIRED_KINDS or kind not in FITQ2_VALID_KINDS:
                raise Fitq2ContainerError(f"Unsupported FITQ 2.0 tensor kind {kind!r} on {tname!r}")
            if kind in ("packed", "packedrow"):
                _ = get_fq2_code(rec.get("code"))
            sh_idx = rec.get("shard")
            if not _is_strict_int(sh_idx) or not (0 <= sh_idx < len(self.shards)):
                raise Fitq2ContainerError(f"Out-of-range shard index {sh_idx!r} on {tname!r}")

    def read_sign_vector_f32(self, sign_name: str) -> np.ndarray:
        cached = self._signs_cache.get(sign_name)
        if cached is not None:
            return cached
        rec = self.tensors.get(sign_name)
        if rec is None or rec.get("kind") != "signs":
            raise Fitq2ContainerError(f"Missing or non-signs tensor {sign_name!r}")
        bits_u32 = self.shards[rec["shard"]].read_numpy(rec["parts"]["bits"])
        s_f32 = unpack_sign_bits_f32(bits_u32, int(rec["n"]))
        self._signs_cache[sign_name] = s_f32
        return s_f32

    def read_rotated_linear(self, tensor_name: str) -> Fitq2RotatedWeight:
        """Decode a 2D linear tensor (`packed`, `plain8`, `exact`) into rotated-space FP32 weights + RHT metadata."""
        rec = self.tensors[tensor_name]
        kind = rec["kind"]
        shard = self.shards[rec["shard"]]
        parts = rec["parts"]
        shape = tuple(int(x) for x in rec["shape"])
        if len(shape) != 2:
            raise Fitq2ContainerError(f"Expected 2D linear tensor for {tensor_name!r}, got shape={shape}")
        n_out, k_in = shape

        if kind == "packed":
            if n_out <= 0 or k_in <= 0 or (n_out % 16) != 0 or (k_in % 16) != 0:
                raise Fitq2ContainerError(
                    f"Packed tensor {tensor_name!r} shape={shape} must have positive dims divisible by 16"
                )
            spec = get_fq2_code(rec["code"])
            streams = shard.read_numpy(parts["streams"])  # [K/16, N/16, W] u32
            s_row = shard.read_numpy(parts["s_row"]).astype(np.float32, copy=False)  # [N] f32
            exp_streams_shape = (k_in // 16, n_out // 16, spec.W)
            if tuple(streams.shape) != exp_streams_shape:
                raise Fitq2ContainerError(
                    f"Packed tensor {tensor_name!r} streams.shape={tuple(streams.shape)} != expected {exp_streams_shape}"
                )
            if tuple(s_row.shape) != (n_out,):
                raise Fitq2ContainerError(
                    f"Packed tensor {tensor_name!r} s_row.shape={tuple(s_row.shape)} != expected {(n_out,)}"
                )
            if not np.all(np.isfinite(s_row)) or np.any(np.abs(s_row) < FP32_MIN_NORMAL):
                raise Fitq2ContainerError(f"Non-finite or subnormal FP32 s_row on {tensor_name!r}")
            unit_f32 = np.float32(float(rec["unit"]))
            nt_k, nt_n = k_in // 16, n_out // 16
            q_tiles = decode_ring_u8(spec.name, streams, 256, check_pad=True)  # [K/16, N/16, 256]
            q_mat = (
                q_tiles.reshape(nt_k, nt_n, 16, 16)
                .transpose(1, 2, 0, 3)
                .reshape(n_out, k_in)
            )
            w_rot = ((q_mat.astype(np.float32) - np.float32(spec.centre)) * unit_f32) * s_row[:, None]
            rot_in = int(rec["rot_in"])
            rot_out = int(rec["rot_out"])
            if not _is_pow2(rot_in) or (k_in % rot_in) != 0:
                raise Fitq2ContainerError(f"Packed tensor {tensor_name!r} invalid rot_in={rot_in} for k_in={k_in}")
            if not _is_pow2(rot_out) or (n_out % rot_out) != 0:
                raise Fitq2ContainerError(f"Packed tensor {tensor_name!r} invalid rot_out={rot_out} for n_out={n_out}")
            in_s = self.read_sign_vector_f32(rec["sign_in"]) if rec.get("sign_in") is not None else None
            if in_s is not None and tuple(in_s.shape) != (k_in,):
                raise Fitq2ContainerError(
                    f"Packed tensor {tensor_name!r} in_signs.shape={tuple(in_s.shape)} != expected {(k_in,)}"
                )
            out_s = (
                unpack_sign_bits_f32(shard.read_numpy(parts["out_signs"]), n_out)
                if "out_signs" in parts
                else None
            )
            if out_s is not None and tuple(out_s.shape) != (n_out,):
                raise Fitq2ContainerError(
                    f"Packed tensor {tensor_name!r} out_signs.shape={tuple(out_s.shape)} != expected {(n_out,)}"
                )
            return Fitq2RotatedWeight(
                name=tensor_name,
                kind=kind,
                code=spec.name,
                weight_rot=torch.from_numpy(np.ascontiguousarray(w_rot, dtype=np.float32)),
                rot_in=rot_in,
                rot_out=rot_out,
                in_signs=torch.from_numpy(in_s.copy()) if in_s is not None else None,
                out_signs=torch.from_numpy(out_s.copy()) if out_s is not None else None,
            )

        if kind == "plain8":
            if n_out <= 0 or k_in <= 0 or (n_out % 16) != 0 or (k_in % 16) != 0:
                raise Fitq2ContainerError(
                    f"plain8 tensor {tensor_name!r} shape={shape} must have positive dims divisible by 16"
                )
            u8 = shard.read_numpy(parts["u8"])  # [N, K] u8
            s_row = shard.read_numpy(parts["s_row"]).astype(np.float32, copy=False)
            if tuple(u8.shape) != (n_out, k_in):
                raise Fitq2ContainerError(
                    f"plain8 tensor {tensor_name!r} u8.shape={tuple(u8.shape)} != expected {(n_out, k_in)}"
                )
            if tuple(s_row.shape) != (n_out,):
                raise Fitq2ContainerError(
                    f"plain8 tensor {tensor_name!r} s_row.shape={tuple(s_row.shape)} != expected {(n_out,)}"
                )
            if not np.all(np.isfinite(s_row)) or np.any(np.abs(s_row) < FP32_MIN_NORMAL):
                raise Fitq2ContainerError(f"Non-finite or subnormal FP32 s_row on {tensor_name!r}")
            w_rot = (u8.astype(np.int32) - 128).astype(np.float32) * s_row[:, None]
            rot_in = int(rec["rot_in"])
            rot_out = int(rec["rot_out"])
            if not _is_pow2(rot_in) or (k_in % rot_in) != 0:
                raise Fitq2ContainerError(f"plain8 tensor {tensor_name!r} invalid rot_in={rot_in} for k_in={k_in}")
            if not _is_pow2(rot_out) or (n_out % rot_out) != 0:
                raise Fitq2ContainerError(f"plain8 tensor {tensor_name!r} invalid rot_out={rot_out} for n_out={n_out}")
            in_s = self.read_sign_vector_f32(rec["sign_in"]) if rec.get("sign_in") is not None else None
            if in_s is not None and tuple(in_s.shape) != (k_in,):
                raise Fitq2ContainerError(
                    f"plain8 tensor {tensor_name!r} in_signs.shape={tuple(in_s.shape)} != expected {(k_in,)}"
                )
            out_s = (
                unpack_sign_bits_f32(shard.read_numpy(parts["out_signs"]), n_out)
                if "out_signs" in parts
                else None
            )
            if out_s is not None and tuple(out_s.shape) != (n_out,):
                raise Fitq2ContainerError(
                    f"plain8 tensor {tensor_name!r} out_signs.shape={tuple(out_s.shape)} != expected {(n_out,)}"
                )
            return Fitq2RotatedWeight(
                name=tensor_name,
                kind=kind,
                code="plain8",
                weight_rot=torch.from_numpy(np.ascontiguousarray(w_rot, dtype=np.float32)),
                rot_in=rot_in,
                rot_out=rot_out,
                in_signs=torch.from_numpy(in_s.copy()) if in_s is not None else None,
                out_signs=torch.from_numpy(out_s.copy()) if out_s is not None else None,
            )

        if kind == "exact":
            w_t = self.dequant_tensor(tensor_name)
            return Fitq2RotatedWeight(
                name=tensor_name,
                kind="exact",
                code=None,
                weight_rot=w_t.float().contiguous(),
                rot_in=1,
                rot_out=1,
                in_signs=None,
                out_signs=None,
            )

        raise Fitq2ContainerError(f"Unsupported linear tensor kind {kind!r} for {tensor_name!r}")

    def dequant_tensor(self, tensor_name: str) -> torch.Tensor:
        """Dequantize any FITQ 2.0 tensor (`packed`, `plain8`, `int8row`, `packedrow`, `exact`, `signs`) to FP32."""
        rec = self.tensors[tensor_name]
        kind = rec["kind"]
        shard = self.shards[rec["shard"]]
        parts = rec["parts"]
        shape = tuple(int(x) for x in rec["shape"])

        if kind in ("packed", "plain8"):
            rw = self.read_rotated_linear(tensor_name)
            w_unrot = unrotate_fitq2_weight_f64_to_f32(
                rw.weight_rot.numpy(),
                rot_in=rw.rot_in,
                rot_out=rw.rot_out,
                in_signs_f32=rw.in_signs.numpy() if rw.in_signs is not None else None,
                out_signs_f32=rw.out_signs.numpy() if rw.out_signs is not None else None,
            )
            return torch.from_numpy(w_unrot)

        if kind == "int8row":
            scales = shard.read_numpy(parts["scale"]).astype(np.float32)
            if not np.all(np.isfinite(scales)) or np.any(scales == 0.0):
                raise Fitq2ContainerError(f"Invalid int8row FP16 scale on {tensor_name!r}")
            u8 = shard.read_numpy(parts["u8"])
            w = scales[:, None] * (u8.astype(np.int32) - 128).astype(np.float32)
            return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))

        if kind == "packedrow":
            spec = get_fq2_code(rec["code"])
            n_rows, row_dim = shape
            scales = shard.read_numpy(parts["scale"]).astype(np.float32)
            if not np.all(np.isfinite(scales)) or np.any(scales == 0.0):
                raise Fitq2ContainerError(f"Invalid packedrow FP16 scale on {tensor_name!r}")
            unit_f32 = np.float32(float(rec["unit"]))
            streams = shard.read_numpy(parts["streams"])
            n_full = row_dim // 256
            rem = row_dim % 256
            q_full = np.empty((n_rows, row_dim), dtype=np.uint8)
            for p_idx in range(n_full):
                q_full[:, p_idx * 256 : (p_idx + 1) * 256] = decode_ring_u8(
                    spec.name, streams[:, p_idx * spec.W : (p_idx + 1) * spec.W], 256, check_pad=True
                )
            if rem > 0:
                q_full[:, n_full * 256 :] = decode_ring_u8(
                    spec.name, streams[:, n_full * spec.W :], rem, check_pad=True
                )
            w = ((q_full.astype(np.float32) - np.float32(spec.centre)) * unit_f32) * scales[:, None]
            return torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))

        if kind == "exact":
            dt = rec["dtype"]
            raw_np = shard.read_numpy(parts["data"])
            if dt == "BF16":
                u32 = raw_np.astype(np.uint32) << 16
                return torch.from_numpy(u32.view(np.float32).copy())
            return torch.from_numpy(raw_np.astype(np.float32, copy=True))

        if kind == "signs":
            return torch.from_numpy(self.read_sign_vector_f32(tensor_name).copy())

        raise Fitq2ContainerError(f"Unsupported tensor kind {kind!r} on {tensor_name!r}")

    def find_embed_tensor_name(self) -> Optional[str]:
        names = self.meta.get("names") or {}
        cands = [
            names.get("embedding"),
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
            "embed_tokens.weight",
        ]
        for c in cands:
            if isinstance(c, str) and c in self.tensors:
                return c
        return None

    def find_lm_head_tensor_name(self) -> Optional[str]:
        names = self.meta.get("names") or {}
        cands = [names.get("head"), "lm_head.weight", "model.lm_head.weight"]
        for c in cands:
            if isinstance(c, str) and c in self.tensors:
                return c
        return None

    def layer_linear_tensors(self, layer_idx: int) -> Dict[str, Dict[str, Any]]:
        """Return `{tensor_name: manifest_record}` for all non-signs linear tensors in `layer_idx`."""
        out: Dict[str, Dict[str, Any]] = {}
        for tname, rec in self.tensors.items():
            if int(rec.get("layer", -1)) != int(layer_idx):
                continue
            if rec.get("kind") in ("packed", "plain8", "exact") and len(rec.get("shape", ())) == 2:
                out[tname] = rec
        return out


# =============================================================================
# 4. Zero-Drift FITQ 2.0 Linear Wrapper (`FP32 s_row` + Block-128 `A8` in RHT Space)
# =============================================================================

class Fitq2LinearWrapper(nn.Module):
    """Drop-in replacement for a quantized FITQ 2.0 linear projection.

    Executes exact `y = D_out H_out (W_rot @ quant_a8_b128(H_in D_in x)) + bias`,
    giving 0-drift parity with `Morrowmake/fitq@v2.0.0` `fitq eval` and `fitq2_ref.h`.
    """

    def __init__(
        self,
        spec: Fitq2RotatedWeight,
        *,
        bias: Optional[torch.Tensor] = None,
        activation: str = "a8",
        a8_block_size: Optional[int] = 128,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.tensor_name = spec.name
        self.kind = spec.kind
        self.code = spec.code
        self.rot_in = int(spec.rot_in)
        self.rot_out = int(spec.rot_out)
        self.activation = str(activation).lower()
        self.a8_block_size = a8_block_size

        w_dev = spec.weight_rot.to(device=device, dtype=dtype).contiguous()
        self.register_buffer("weight_rot", w_dev, persistent=False)
        if spec.in_signs is not None:
            self.register_buffer("in_signs", spec.in_signs.to(device=device, dtype=torch.float32), persistent=False)
        else:
            self.in_signs = None
        if spec.out_signs is not None:
            self.register_buffer("out_signs", spec.out_signs.to(device=device, dtype=torch.float32), persistent=False)
        else:
            self.out_signs = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(device=device, dtype=torch.float32), persistent=False)
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.in_signs is not None:
            xf = xf * self.in_signs.to(device=xf.device, dtype=torch.float32)
        if self.rot_in > 1:
            xf = fwht_last_dim_torch(xf, self.rot_in)

        if self.activation == "a8" and self.kind in ("packed", "plain8"):
            _, _, xf = quantize_a8_block128_torch(xf, block_size=self.a8_block_size)

        w = self.weight_rot
        if w.device != xf.device:
            w = w.to(device=xf.device)
        y = F.linear(xf.to(dtype=w.dtype), w).float()

        if self.rot_out > 1:
            y = fwht_last_dim_torch(y, self.rot_out)
        if self.out_signs is not None:
            y = y * self.out_signs.to(device=y.device, dtype=torch.float32)
        if self.bias is not None:
            y = y + self.bias.to(device=y.device, dtype=torch.float32)
        return y.to(dtype=x.dtype)


def _canonical_submodule_keys(layer_idx: int, sub_path: str, layers_prefix: str) -> List[str]:
    """Generate candidate FITQ 2.0 manifest tensor names for a layer submodule (incl. qwen4_exp aliases)."""
    clean_p = sub_path[:-7] if sub_path.endswith(".weight") else sub_path
    base_cands = [
        f"{layers_prefix}.{layer_idx}.{clean_p}.weight",
        f"model.language_model.layers.{layer_idx}.{clean_p}.weight",
        f"model.layers.{layer_idx}.{clean_p}.weight",
        f"layers.{layer_idx}.{clean_p}.weight",
    ]
    # Handle canonical Morrowmake/fitq@v2.0.0 qwen4_exp `.gate_up`/`.down` vs `.gate_up_proj`/`.down_proj`
    aliases = list(base_cands)
    for c in base_cands:
        if c.endswith(".gate_up_proj.weight"):
            aliases.append(c[:-len(".gate_up_proj.weight")] + ".gate_up.weight")
        elif c.endswith(".down_proj.weight"):
            aliases.append(c[:-len(".down_proj.weight")] + ".down.weight")
        elif c.endswith(".gate_up.weight"):
            aliases.append(c[:-len(".gate_up.weight")] + ".gate_up_proj.weight")
        elif c.endswith(".down.weight"):
            aliases.append(c[:-len(".down.weight")] + ".down_proj.weight")
    return aliases


class Fitq2Fused3DMoEWrapper(nn.Module):
    """Drop-in replacement for fused-3D-parameter MoE experts (`Qwen3_5MoeExperts` / `mlp.experts`).

    Replaces BF16 3D `gate_up_proj [E, 2I, H]` & `down_proj [E, H, I]` parameters with per-expert
    `Fitq2LinearWrapper` instances executing exact FITQ 2.0 rotated weights + normative block-128 `A8`
    for every routed expert `0..E-1`. Supports both `(hidden_states, top_k_index, top_k_weights)`
    and `(hidden_states, top_k_weights, top_k_index)` call conventions as well as 2D or 3D `hidden_states`.
    """

    def __init__(
        self,
        gate_up_wrappers: Sequence[Fitq2LinearWrapper],
        down_wrappers: Sequence[Fitq2LinearWrapper],
        *,
        act_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        if len(gate_up_wrappers) != len(down_wrappers) or len(gate_up_wrappers) == 0:
            raise Fitq2ContainerError(
                f"Mismatched fused-3D MoE expert counts: gate_up={len(gate_up_wrappers)} down={len(down_wrappers)}"
            )
        self.num_experts = len(gate_up_wrappers)
        self.gate_up_experts = nn.ModuleList(list(gate_up_wrappers))
        self.down_experts = nn.ModuleList(list(down_wrappers))
        self.act_fn = act_fn if act_fn is not None else F.silu

    def forward(
        self,
        hidden_states: torch.Tensor,
        arg1: torch.Tensor,
        arg2: torch.Tensor,
    ) -> torch.Tensor:
        if arg1.is_floating_point() and not arg2.is_floating_point():
            top_k_weights, top_k_index = arg1, arg2
        else:
            top_k_index, top_k_weights = arg1, arg2

        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, orig_shape[-1])
        idx_flat = top_k_index.reshape(x_flat.shape[0], -1)
        w_flat = top_k_weights.reshape(x_flat.shape[0], -1)

        out = torch.zeros_like(x_flat, dtype=torch.float32)
        for e_id in range(self.num_experts):
            tok_pos, slot_pos = torch.where(idx_flat == e_id)
            if tok_pos.numel() == 0:
                continue
            x_e = x_flat.index_select(0, tok_pos)
            gu = self.gate_up_experts[e_id](x_e)
            g, u = gu.chunk(2, dim=-1)
            h_mid = self.act_fn(g.float()) * u.float()
            y_e = self.down_experts[e_id](h_mid.to(dtype=x_e.dtype)).float()
            scale_e = w_flat[tok_pos, slot_pos].float().unsqueeze(-1)
            out.index_add_(0, tok_pos, y_e * scale_e)

        return out.to(dtype=hidden_states.dtype).reshape(orig_shape)


def _find_expert_tensor_name(
    layer_tensors: Mapping[str, Mapping[str, Any]],
    layer_idx: int,
    mod_path: str,
    expert_id: int,
    proj_aliases: Sequence[str],
    layers_prefix: str,
) -> Optional[str]:
    for proj in proj_aliases:
        sub_p = f"{mod_path}.{expert_id}.{proj}"
        for cand in _canonical_submodule_keys(layer_idx, sub_p, layers_prefix):
            if cand in layer_tensors:
                return cand
        suffix = f".{expert_id}.{proj}.weight"
        for tn in layer_tensors:
            if tn.endswith(suffix):
                return tn
    return None


def apply_fitq2_layer(
    layer: nn.Module,
    layer_idx: int,
    container: Fitq2ContainerV2,
    *,
    activation: str = "a8",
    a8_block_size: Optional[int] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    strict: bool = True,
) -> int:
    """Patch all matched `nn.Linear` submodules AND fused-3D MoE `mlp.experts` in `layer` with `Fitq2LinearWrapper`.

    When `strict=True` (default), fails closed with `Fitq2ContainerError` if any quantized linear
    tensor in `container.layer_linear_tensors(layer_idx)` remains unpatched (preventing silent
    BF16 fallback on Qwen4 256-expert fused-3D MoE layers!).
    """
    layer_tensors = container.layer_linear_tensors(layer_idx)
    if not layer_tensors:
        return 0
    layers_prefix = str((container.meta.get("names") or {}).get("layers") or "model.language_model.layers")
    eff_a8_blk = container.a8_block_size if a8_block_size is None else a8_block_size

    matched_tensors: set[str] = set()
    to_patch_linear: List[Tuple[nn.Module, str, str, Optional[torch.Tensor]]] = []
    to_patch_fused_moe: List[Tuple[nn.Module, str, str, nn.Module, int]] = []

    for mod_path, mod in layer.named_modules():
        if not mod_path:
            continue
        if isinstance(mod, nn.Linear):
            matched_tname: Optional[str] = None
            for cand in _canonical_submodule_keys(layer_idx, mod_path, layers_prefix):
                if cand in layer_tensors:
                    matched_tname = cand
                    break
            if matched_tname is None:
                suffix = f".{mod_path}.weight"
                for tn in layer_tensors:
                    if tn.endswith(suffix):
                        matched_tname = tn
                        break
            if matched_tname is None:
                continue
            parts = mod_path.split(".")
            parent: nn.Module = layer
            for pt in parts[:-1]:
                parent = parent[int(pt)] if pt.isdigit() else getattr(parent, pt)
            to_patch_linear.append((parent, parts[-1], matched_tname, mod.bias))
            matched_tensors.add(matched_tname)
            continue

        # Detect fused 3D-parameter MoE experts (e.g., Qwen3_5MoeExperts / mlp.experts with [E, 2I, H] & [E, H, I])
        gu_p = getattr(mod, "gate_up_proj", None)
        dn_p = getattr(mod, "down_proj", None)
        if (
            isinstance(gu_p, torch.Tensor)
            and isinstance(dn_p, torch.Tensor)
            and gu_p.ndim == 3
            and dn_p.ndim == 3
            and int(gu_p.shape[0]) == int(dn_p.shape[0])
            and int(gu_p.shape[0]) > 0
        ):
            parts = mod_path.split(".")
            parent_m: nn.Module = layer
            for pt in parts[:-1]:
                parent_m = parent_m[int(pt)] if pt.isdigit() else getattr(parent_m, pt)
            to_patch_fused_moe.append((parent_m, parts[-1], mod_path, mod, int(gu_p.shape[0])))

    patched = 0
    for parent, attr, tname, bias in to_patch_linear:
        rot_spec = container.read_rotated_linear(tname)
        wrapper = Fitq2LinearWrapper(
            rot_spec,
            bias=bias,
            activation=activation,
            a8_block_size=eff_a8_blk,
            device=device,
            dtype=dtype,
        )
        setattr(parent, attr, wrapper)
        patched += 1

    for parent_m, attr_m, mod_path, orig_mod, n_experts in to_patch_fused_moe:
        gu_wrappers: List[Fitq2LinearWrapper] = []
        dn_wrappers: List[Fitq2LinearWrapper] = []
        for e_id in range(n_experts):
            gu_tn = _find_expert_tensor_name(
                layer_tensors, layer_idx, mod_path, e_id, ("gate_up", "gate_up_proj"), layers_prefix
            )
            dn_tn = _find_expert_tensor_name(
                layer_tensors, layer_idx, mod_path, e_id, ("down", "down_proj"), layers_prefix
            )
            if gu_tn is None or dn_tn is None:
                raise Fitq2ContainerError(
                    f"Fused-3D MoE module {mod_path!r} layer {layer_idx} missing FITQ 2.0 expert {e_id} "
                    f"(gate_up={gu_tn!r}, down={dn_tn!r})"
                )
            gu_spec = container.read_rotated_linear(gu_tn)
            dn_spec = container.read_rotated_linear(dn_tn)
            gu_wrappers.append(
                Fitq2LinearWrapper(
                    gu_spec, activation=activation, a8_block_size=eff_a8_blk, device=device, dtype=dtype
                )
            )
            dn_wrappers.append(
                Fitq2LinearWrapper(
                    dn_spec, activation=activation, a8_block_size=eff_a8_blk, device=device, dtype=dtype
                )
            )
            matched_tensors.add(gu_tn)
            matched_tensors.add(dn_tn)
            patched += 2
        act_fn = getattr(orig_mod, "act_fn", None)
        setattr(parent_m, attr_m, Fitq2Fused3DMoEWrapper(gu_wrappers, dn_wrappers, act_fn=act_fn))

    if strict:
        unpatched = sorted(set(layer_tensors.keys()) - matched_tensors)
        if unpatched:
            raise Fitq2ContainerError(
                f"Layer {layer_idx} left {len(unpatched)}/{len(layer_tensors)} FITQ 2.0 tensors unpatched "
                f"(first 5: {unpatched[:5]})"
            )
    return patched


# =============================================================================
# 5. `Fitq2OnlineCoResidentTeacher` (Streaming Colab + Resident CPU/GPU Mode)
# =============================================================================

class Fitq2OnlineCoResidentTeacher:
    """
    Harmony V7 Zero-Drift FITQ 2.0 Co-Resident Teacher supporting BOTH:
      1. **Colab A100/G4 Streaming Mode** (`fitq_repo_dir` + `model_dir` + `fitq_model_dir`):
         Streams layers `0..39` one at a time via `fitq.convert.arch.load_arch` +
         `LayerPrefetcher` + `ple_ctx`, applying exact FITQ 2.0 `safetensors` +
         `fitq_manifest.json` (`FP32 s_row`, block-128 `A8`, `fq1p5`/`fq3`/`fq4`..`plain8`).
         Supports optional `SwiftOverlayBank` or Base-only V7 bilingual co-distillation
         (`swift_bank=None`).
      2. **Resident / Standalone `nn.Module` Mode** (`model_override` + `layers_attr` + `forward_fn`):
         Directly opens a FITQ 2.0 Container v2 directory on CPU/GPU with zero external
         `fitq` package dependency, patches every layer from the Container v2 checkpoint,
         loads quantized `embed_tokens` + `lm_head` from the Container v2 checkpoint, and
         produces exact `OnlineTeacherBatch` taps & top-K verifier logits!
    """

    def __init__(
        self,
        *,
        fitq_model_dir: Path,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        fitq_repo_dir: Optional[Path] = None,
        model_dir: Optional[Path] = None,
        swift_bank: Any = None,
        lm_chunk_tokens: int = 128,
        activation: str = "a8",
        a8_block_size: Optional[int] = None,
        tap_layers: Tuple[int, ...] = g4.TAP_LAYERS_0BASED,
        hidden_dim: int = 2048,
        verify_signature: bool = True,
        # Resident / standalone nn.Module mode arguments (for CPU tests or resident models)
        model_override: Optional[nn.Module] = None,
        layers_attr: Optional[Sequence[nn.Module]] = None,
        forward_fn: Optional[Callable[[torch.Tensor, Dict[int, List[torch.Tensor]]], torch.Tensor]] = None,
        embed_weight_override: Optional[torch.Tensor] = None,
        lm_head_weight_override: Optional[torch.Tensor] = None,
    ) -> None:
        self.fitq_model_dir = Path(fitq_model_dir)
        self.device = device
        self.dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        self.lm_chunk_tokens = max(16, int(lm_chunk_tokens))
        self.activation = str(activation).lower()
        self.tap_layers = tuple(int(x) for x in tap_layers)
        self.tap_map = {lid: i for i, lid in enumerate(self.tap_layers)}
        self.hidden_dim = int(hidden_dim)
        self.swift_bank = swift_bank
        self.container: Optional[Fitq2ContainerV2] = Fitq2ContainerV2(
            self.fitq_model_dir, verify_signature=verify_signature
        )
        self.a8_block_size: Optional[int] = (
            self.container.a8_block_size if a8_block_size is None else a8_block_size
        )
        self.patched_layer_counts: Dict[int, int] = {}

        # Streaming hooks (only populated when running Colab 40L streaming mode)
        self.arch: Any = None
        self.takes_app = False
        self._LayerPrefetcher: Any = None
        self._ple_ctx: Any = None
        self._clear_a8_memo: Any = None
        self._free_cuda_mem: Any = None

        # Resident mode fields
        self._resident_model: Optional[nn.Module] = None
        self._resident_layers: Optional[Sequence[nn.Module]] = None
        self._resident_forward_fn: Optional[Callable[[torch.Tensor, Dict[int, List[torch.Tensor]]], torch.Tensor]] = None

        if model_override is not None:
            if layers_attr is None or forward_fn is None:
                raise ValueError("Resident Fitq2OnlineCoResidentTeacher requires layers_attr and forward_fn")
            self._resident_model = model_override.to(device)
            self._resident_model.eval()
            self._resident_layers = layers_attr
            self._resident_forward_fn = forward_fn
            for l_idx, l_mod in enumerate(layers_attr):
                cnt = apply_fitq2_layer(
                    l_mod,
                    l_idx,
                    self.container,
                    activation=self.activation,
                    a8_block_size=self.a8_block_size,
                    device=device,
                    dtype=torch.float32 if self.dtype == torch.float32 else self.dtype,
                )
                self.patched_layer_counts[l_idx] = cnt

            emb_t = embed_weight_override
            if emb_t is None:
                emb_name = self.container.find_embed_tensor_name()
                if emb_name is None:
                    raise Fitq2ContainerError("FITQ 2.0 checkpoint missing embed_tokens and no override provided")
                emb_t = self.container.dequant_tensor(emb_name)
            head_t = lm_head_weight_override
            if head_t is None:
                head_name = self.container.find_lm_head_tensor_name()
                if head_name is None:
                    raise Fitq2ContainerError("FITQ 2.0 checkpoint missing lm_head and no override provided")
                head_t = self.container.dequant_tensor(head_name)
            self._emb_cpu = emb_t.detach().to(device="cpu", dtype=self.dtype).contiguous()
            self._lm_head_dev = head_t.detach().to(device=device, dtype=self.dtype).contiguous()
            self._lm_head_cache: Dict[Tuple[str, torch.dtype], torch.Tensor] = {
                (str(device), self.dtype): self._lm_head_dev
            }
            return

        # Production Colab streaming mode (40-layer Qwen4 / Agent-Venus)
        if fitq_repo_dir is None or model_dir is None:
            raise ValueError(
                "Streaming Fitq2OnlineCoResidentTeacher requires fitq_repo_dir and model_dir "
                "(or pass model_override for resident mode)"
            )
        repo_s = str(Path(fitq_repo_dir).resolve())
        if repo_s not in sys.path:
            sys.path.insert(0, repo_s)
        from fitq.convert.arch import load_arch  # type: ignore[import-not-found]
        try:
            from fitq.convert.a8 import clear_a8_memo as _clear_a8_memo  # type: ignore[import-not-found]
        except Exception:
            _clear_a8_memo = None
        try:
            from fitq.convert.runner import LayerPrefetcher as _LayerPrefetcher  # type: ignore[import-not-found]
        except Exception:
            _LayerPrefetcher = None
        try:
            from fitq.convert.runner import ple_ctx as _ple_ctx  # type: ignore[import-not-found]
        except Exception:
            _ple_ctx = None
        try:
            from fitq.convert.runner import free_cuda_mem as _free_cuda_mem  # type: ignore[import-not-found]
        except Exception:
            _free_cuda_mem = None

        self._clear_a8_memo = _clear_a8_memo
        self._LayerPrefetcher = _LayerPrefetcher
        self._ple_ctx = _ple_ctx
        self._free_cuda_mem = _free_cuda_mem

        load_sig = inspect.signature(load_arch).parameters
        arch_kw: Dict[str, Any] = {"device": device, "dtype": self.dtype}
        if "expert_source" in load_sig:
            arch_kw["expert_source"] = "copy"
        self.arch = load_arch(str(model_dir), **arch_kw)
        if hasattr(self.arch, "expert_source"):
            self.arch.expert_source = "copy"
        self.takes_app = "app" in inspect.signature(self.arch.run_layer).parameters

        # Prefer FITQ 2.0 quantized embed_tokens / lm_head if present, else load from model_dir
        emb_name = self.container.find_embed_tensor_name()
        head_name = self.container.find_lm_head_tensor_name()
        emb_cpu = self.container.dequant_tensor(emb_name).to(dtype=self.dtype).contiguous() if emb_name else None
        head_cpu = self.container.dequant_tensor(head_name).to(dtype=self.dtype).contiguous() if head_name else None
        if emb_cpu is None or head_cpu is None:
            fb_emb, fb_head = g4.load_target_embed_and_lm_head(Path(model_dir), None, None)
            if emb_cpu is None:
                emb_cpu = fb_emb.to(dtype=self.dtype).contiguous()
            if head_cpu is None:
                head_cpu = fb_head.to(dtype=self.dtype).contiguous()
        self._emb_cpu = emb_cpu
        self._lm_head_dev = head_cpu.to(device=device, dtype=self.dtype).contiguous()
        self._lm_head_cache = {(str(device), self.dtype): self._lm_head_dev}

    def embed_tokens(self, token_ids: Sequence[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.tensor(list(token_ids), dtype=torch.long)
        return self._emb_cpu[idx].to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))

    def lm_head_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (str(device), dtype)
        cached = self._lm_head_cache.get(key)
        if cached is not None:
            return cached
        w = self._lm_head_dev.to(device=device, dtype=dtype)
        self._lm_head_cache[key] = w
        return w

    def _run_l(self, layer: nn.Module, l_idx: int, x_in: torch.Tensor, id_in: torch.Tensor) -> torch.Tensor:
        if self.takes_app:
            return self.arch.run_layer(layer, l_idx, x_in, id_in, app=0)
        return self.arch.run_layer(layer, l_idx, x_in, id_in)

    def _cleanup_layer_mem(self) -> None:
        if self._clear_a8_memo is not None:
            self._clear_a8_memo()
        gc.collect()
        if self.device.type == "cuda":
            if self._free_cuda_mem is not None:
                try:
                    self._free_cuda_mem(self.device)
                    return
                except TypeError:
                    self._free_cuda_mem()
                    return
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def generate_batch(
        self,
        input_ids: torch.Tensor,
        domains: Sequence[str],
        modes: Sequence[str],
        *,
        top_k: int = 64,
        micro_bs: int = 2,
        dump_final_hidden: Optional[Path] = None,
        dump_final_hidden_count: int = 2048,
    ) -> Any:
        import train_codistill_v5 as tc  # noqa: WPS433

        t0 = time.perf_counter()
        B, S = int(input_ids.shape[0]), int(input_ids.shape[1])
        V = int(self._lm_head_dev.shape[0])
        k_eff = min(int(top_k), V)
        base_idxs = [i for i, m in enumerate(modes) if m == "base"]
        swift_idxs = [i for i, m in enumerate(modes) if m == "swift"]
        if swift_idxs and self.swift_bank is None:
            raise RuntimeError("Swift mode requested in batch but no SwiftOverlayBank was loaded")

        ids_cpu = input_ids.detach().cpu().long()
        taps_cpu = torch.empty((B, S, len(self.tap_layers) * self.hidden_dim), dtype=self.dtype, device="cpu")
        target_greedy = torch.empty((B, S), dtype=torch.long, device="cpu")
        target_top_ids = torch.empty((B, S, k_eff), dtype=torch.int32, device="cpu")
        target_top_logits = torch.empty((B, S, k_eff), dtype=torch.float16, device="cpu")

        want_dump = (
            dump_final_hidden is not None
            and len(base_idxs) > 0
            and int(dump_final_hidden_count) > 0
        )
        dump_chunks: List[torch.Tensor] = []
        target_dump_cnt = min(int(dump_final_hidden_count), len(base_idxs) * S) if want_dump else 0
        row_tok_idx: Optional[torch.Tensor] = None
        if want_dump:
            per_row_cnt = max(1, math.ceil(float(target_dump_cnt) / float(len(base_idxs))))
            row_tok_idx = torch.linspace(0, S - 1, steps=min(S, per_row_cnt)).round().long()

        # Mode A: Resident nn.Module execution
        if self._resident_model is not None:
            assert self._resident_forward_fn is not None and self._resident_layers is not None

            def _eval_resident(idxs: List[int], *, collect_dump: bool = False) -> None:
                if not idxs:
                    return
                with torch.no_grad():
                    for j0 in range(0, len(idxs), micro_bs):
                        sub = idxs[j0 : j0 + micro_bs]
                        sub_ids = ids_cpu[sub].to(self.device)
                        tap_store: Dict[int, List[torch.Tensor]] = {lid: [] for lid in self.tap_layers}
                        fin_h = self._resident_forward_fn(sub_ids, tap_store)
                        lgs = F.linear(fin_h.float(), self._lm_head_dev.float())
                        tv, ti = torch.topk(lgs, k=k_eff, dim=-1, sorted=True)
                        for local_k, row_i in enumerate(sub):
                            if collect_dump and row_tok_idx is not None:
                                dump_chunks.append(
                                    fin_h[local_k].index_select(0, row_tok_idx.to(fin_h.device)).detach().float().cpu()
                                )
                            for slot, lid in enumerate(self.tap_layers):
                                t_blk = tap_store[lid][0][local_k].to(device="cpu", dtype=self.dtype)
                                taps_cpu[row_i, :, slot * self.hidden_dim : (slot + 1) * self.hidden_dim] = t_blk
                            target_greedy[row_i] = ti[local_k, :, 0].cpu()
                            target_top_ids[row_i] = ti[local_k].to(torch.int32).cpu()
                            target_top_logits[row_i] = tv[local_k].clamp(-65504.0, 65504.0).to(torch.float16).cpu()

            _eval_resident(base_idxs, collect_dump=want_dump)
            if want_dump and dump_final_hidden is not None:
                tc._save_subsampled_final_hidden(dump_chunks, Path(dump_final_hidden), target_dump_cnt)
            if swift_idxs and self.swift_bank is not None:
                with self.swift_bank.swap_model_context(self._resident_layers, device=self.device, dtype=self.dtype):
                    _eval_resident(swift_idxs, collect_dump=False)

            return tc.OnlineTeacherBatch(
                input_ids=ids_cpu,
                domains=list(domains),
                modes=list(modes),
                taps=taps_cpu,
                target_greedy=target_greedy,
                target_top_ids=target_top_ids,
                target_top_logits=target_top_logits,
                elapsed_sec=round(time.perf_counter() - t0, 3),
            )

        # Mode B: Streaming 40-layer Colab execution
        if self.arch is None or self.container is None:
            raise RuntimeError("Fitq2OnlineCoResidentTeacher trunk weights were already released")

        h_cpu = torch.empty((B, S, self.arch.W), dtype=self.dtype, device="cpu")
        n_layers = int(self.arch.n_layers)
        use_pf = (
            self._LayerPrefetcher is not None
            and hasattr(self.arch, "read_layer")
            and hasattr(self.arch, "build_layer")
            and "raw" in inspect.signature(self.arch.build_layer).parameters
        )

        with torch.no_grad():
            for i0 in range(0, B, micro_bs):
                i1 = min(B, i0 + micro_bs)
                h_cpu[i0:i1] = self.arch.embed(ids_cpu[i0:i1]).to("cpu")

            prefetcher = None
            if use_pf and self._LayerPrefetcher is not None:
                prefetcher = self._LayerPrefetcher(self.arch, read_threads=4, thread_prefix="codistill-fitq2")
                prefetcher.prefetch(0)

            try:
                for l_idx in range(n_layers):
                    t_l0 = time.perf_counter()
                    p_cm = (
                        self._ple_ctx(self.arch, [l_idx], ids_cpu)
                        if self._ple_ctx is not None
                        else contextlib.nullcontext()
                    )
                    with p_cm:
                        nxt = (l_idx + 1) if (l_idx + 1) < n_layers else None
                        layer = prefetcher.build(l_idx, nxt) if prefetcher is not None else self.arch.build_layer(l_idx)
                        n_pat = apply_fitq2_layer(
                            layer,
                            l_idx,
                            self.container,
                            activation=self.activation,
                            a8_block_size=self.a8_block_size,
                            device=self.device,
                            dtype=self.dtype,
                        )
                        self.patched_layer_counts[l_idx] = n_pat

                        def _run_subset(idxs: List[int]) -> None:
                            if not idxs:
                                return
                            hook_h = None
                            cap_chunks: List[torch.Tensor] = []
                            is_tap = l_idx in self.tap_map
                            slot = self.tap_map[l_idx] if is_tap else -1
                            if is_tap:
                                hook_h = g4.attach_block_input_tap_hook(
                                    layer, cap_chunks, store_dtype=self.dtype, hidden_dim=self.hidden_dim
                                )
                            try:
                                for j0 in range(0, len(idxs), micro_bs):
                                    sub = idxs[j0 : j0 + micro_bs]
                                    sub_t = torch.tensor(sub, dtype=torch.long)
                                    x_dev = h_cpu[sub_t].to(self.device, non_blocking=True)
                                    out_dev = self._run_l(layer, l_idx, x_dev, ids_cpu[sub_t])
                                    h_cpu[sub_t] = out_dev.to("cpu")
                                    del x_dev, out_dev
                                    if is_tap and cap_chunks:
                                        mb_tap = cap_chunks[0] if len(cap_chunks) == 1 else torch.cat(cap_chunks, dim=0)
                                        cap_chunks.clear()
                                        for local_k, row_i in enumerate(sub):
                                            taps_cpu[
                                                row_i, :, slot * self.hidden_dim : (slot + 1) * self.hidden_dim
                                            ] = mb_tap[local_k]
                                        del mb_tap
                            finally:
                                if hook_h is not None:
                                    hook_h.remove()

                        _run_subset(base_idxs)
                        if self._clear_a8_memo is not None:
                            self._clear_a8_memo()
                        if swift_idxs and self.swift_bank is not None:
                            with self.swift_bank.swap_layer_context(layer, l_idx, device=self.device, dtype=self.dtype):
                                _run_subset(swift_idxs)
                            if self._clear_a8_memo is not None:
                                self._clear_a8_memo()
                        del layer

                    self._cleanup_layer_mem()
                    if l_idx == 0 or (l_idx + 1) % 4 == 0 or l_idx == n_layers - 1:
                        vram_gib = (
                            torch.cuda.memory_allocated(self.device) / float(1024 ** 3)
                            if self.device.type == "cuda"
                            else 0.0
                        )
                        print(
                            f"  [codistill-fitq2] teacher sweep layer {l_idx + 1}/{n_layers} "
                            f"(patched={self.patched_layer_counts.get(l_idx, 0)}, "
                            f"{time.perf_counter() - t_l0:.1f}s, vram={vram_gib:.1f}GiB)",
                            flush=True,
                        )
            finally:
                if prefetcher is not None:
                    prefetcher.close()
                if self._clear_a8_memo is not None:
                    self._clear_a8_memo()

            head_w = self._lm_head_dev
            c_step = min(128, self.lm_chunk_tokens)
            base_set = set(base_idxs)
            for r_idx in range(B):
                fin_r = self.arch.final(h_cpu[r_idx : r_idx + 1].to(self.device)).squeeze(0)
                if want_dump and (r_idx in base_set) and row_tok_idx is not None:
                    dump_chunks.append(fin_r.index_select(0, row_tok_idx.to(fin_r.device)).detach().float().cpu())
                for c0 in range(0, S, c_step):
                    c1 = min(S, c0 + c_step)
                    lgs = F.linear(fin_r[c0:c1].to(head_w.dtype), head_w).float()
                    tv, ti = torch.topk(lgs, k=k_eff, dim=-1, sorted=True)
                    target_greedy[r_idx, c0:c1] = ti[:, 0].cpu()
                    target_top_ids[r_idx, c0:c1] = ti.to(torch.int32).cpu()
                    target_top_logits[r_idx, c0:c1] = tv.clamp(-65504.0, 65504.0).to(torch.float16).cpu()
                    del lgs, tv, ti
                del fin_r

            del h_cpu
            if want_dump and dump_final_hidden is not None:
                tc._save_subsampled_final_hidden(dump_chunks, Path(dump_final_hidden), target_dump_cnt)
                del dump_chunks

        self._cleanup_layer_mem()
        return tc.OnlineTeacherBatch(
            input_ids=ids_cpu,
            domains=list(domains),
            modes=list(modes),
            taps=taps_cpu,
            target_greedy=target_greedy,
            target_top_ids=target_top_ids,
            target_top_logits=target_top_logits,
            elapsed_sec=round(time.perf_counter() - t0, 3),
        )

    def release_trunk_weights(self) -> None:
        """Free container shard handles, streaming arch, and SwiftOverlayBank while keeping embed_tokens & lm_head."""
        self.container = None
        self.arch = None
        self.swift_bank = None
        self._resident_model = None
        self._resident_layers = None
        self._resident_forward_fn = None
        self._cleanup_layer_mem()

    def close(self) -> None:
        self.release_trunk_weights()
        self._lm_head_cache.clear()
        gc.collect()
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()


# =============================================================================
# 6. Spec-Compliant Synthetic FITQ 2.0 Container v2 Writer (Offline Unit Tests)
# =============================================================================

def _write_fitq2_shard(
    path: Path,
    tensors_in: Sequence[Tuple[str, str, Tuple[int, ...], bytes]],
    *,
    snapshot: str = "2.0",
) -> Tuple[int, int, str]:
    """Write one FORMAT.md §1.1/§7 compliant `.safetensors` shard (256B tensor align, 16KiB shard pad)."""
    quant_suffixes = (".streams", ".q", ".s_row", ".scales")
    ordered: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    cur = 0
    pad_idx = 0
    for item in tensors_in:
        tname, _dt, _sh, raw = item
        needs_256 = len(raw) >= FITQ2_ALIGN_TENSOR or tname.endswith(quant_suffixes)
        if needs_256 and (cur % FITQ2_ALIGN_TENSOR) != 0:
            pl = FITQ2_ALIGN_TENSOR - (cur % FITQ2_ALIGN_TENSOR)
            ordered.append((f"__fitq_pad_{pad_idx}", "U8", (pl,), b"\x00" * pl))
            pad_idx += 1
            cur += pl
        ordered.append(item)
        cur += len(raw)

    meta_dict = {
        "format": "fitq",
        "version": snapshot,
        "tile_order": FITQ2_TILE_ORDER,
        "manifest": "fitq_manifest.json",
    }

    def _mk_hdr(items: Sequence[Tuple[str, str, Tuple[int, ...], bytes]]) -> Tuple[bytes, int]:
        hdr: Dict[str, Any] = {"__metadata__": meta_dict}
        pos = 0
        for tn, dt, sh, rb in items:
            hdr[tn] = {"dtype": dt, "shape": list(sh), "data_offsets": [pos, pos + len(rb)]}
            pos += len(rb)
        raw_h = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
        rem_h = (8 + len(raw_h)) % FITQ2_ALIGN_TENSOR
        if rem_h != 0:
            raw_h += b" " * (FITQ2_ALIGN_TENSOR - rem_h)
        return raw_h, pos

    hdr_b, pay_len = _mk_hdr(ordered)
    tot = 8 + len(hdr_b) + pay_len
    if (tot % FITQ2_ALIGN_SHARD) != 0:
        guess = FITQ2_ALIGN_SHARD - (tot % FITQ2_ALIGN_SHARD)
        for _ in range(4):
            cand = ordered + [("__fitq_shard_pad", "U8", (guess,), b"\x00" * guess)]
            hc, pc = _mk_hdr(cand)
            rem_s = (8 + len(hc) + pc) % FITQ2_ALIGN_SHARD
            if rem_s == 0:
                ordered, hdr_b, pay_len = cand, hc, pc
                break
            guess = (guess + FITQ2_ALIGN_SHARD - rem_s) % FITQ2_ALIGN_SHARD or FITQ2_ALIGN_SHARD

    doff = 8 + len(hdr_b)
    total_sz = doff + pay_len
    h = hashlib.sha256()
    pref = struct.pack("<Q", len(hdr_b))
    with path.open("wb") as f:
        f.write(pref); h.update(pref)
        f.write(hdr_b); h.update(hdr_b)
        for _tn, _dt, _sh, rb in ordered:
            f.write(rb); h.update(rb)
    return total_sz, doff, h.hexdigest()


def write_synthetic_fitq2_checkpoint(
    out_dir: Path | str,
    records: Sequence[Dict[str, Any]],
    *,
    names: Optional[Mapping[str, str]] = None,
    snapshot: str = "2.0",
    a8_block_size: Optional[int] = 128,
    max_shard_bytes: int = 0,
) -> Dict[str, Any]:
    """Write a signed, spec-compliant FITQ 2.0 Container v2 directory for offline CPU unit tests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_names = dict(names or {
        "embedding": "model.language_model.embed_tokens.weight",
        "experts": "model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
        "head": "lm_head.weight",
        "layers": "model.language_model.layers",
    })

    buckets: List[List[Dict[str, Any]]] = [[]]
    cur_b = 0
    for item in records:
        sz = sum(len(v[3]) for v in item["part_blobs"].values())
        if max_shard_bytes > 0 and buckets[-1] and (cur_b + sz > max_shard_bytes):
            buckets.append([])
            cur_b = 0
        buckets[-1].append(item)
        cur_b += sz

    n_sh = len(buckets)
    shards_meta: List[Dict[str, Any]] = []
    manifest_tensors: Dict[str, Dict[str, Any]] = {}
    tensor_sha256: Dict[str, str] = {}
    wmap: Dict[str, str] = {}

    for si, bucket in enumerate(buckets):
        sfile = "model.safetensors" if n_sh == 1 else f"model-{si + 1:05d}-of-{n_sh:05d}.safetensors"
        st_items: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
        for item in bucket:
            tname = item["name"]
            rec_copy = dict(item["record"])
            p_blobs = item["part_blobs"]
            pmap: Dict[str, str] = {}
            th = hashlib.sha256()
            for pname in sorted(p_blobs.keys()):
                stn, dt, sh, raw = p_blobs[pname]
                pmap[pname] = stn
                wmap[stn] = sfile
                st_items.append((stn, dt, tuple(sh), raw))
                th.update(raw)
            rec_copy["parts"] = pmap
            rec_copy["shard"] = si
            manifest_tensors[tname] = rec_copy
            tensor_sha256[tname] = th.hexdigest()
        s_bytes, s_doff, s_sha = _write_fitq2_shard(out / sfile, st_items, snapshot=snapshot)
        shards_meta.append({"bytes": s_bytes, "data_offset": s_doff, "file": sfile, "sha256": s_sha})

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(s["bytes"] for s in shards_meta)}, "weight_map": dict(sorted(wmap.items()))}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Logical float-free weights_sha256
    logical_t: Dict[str, Dict[str, Any]] = {}
    for tn, rec in manifest_tensors.items():
        cl = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        if "unit" in cl:
            cl["unit"] = struct.pack(">f", float(cl["unit"])).hex()
        logical_t[tn] = cl
    w_sha = hashlib.sha256(
        json.dumps(
            {"tensor_sha256": tensor_sha256, "tensors": logical_t},
            sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
    ).hexdigest()

    manifest_obj = {
        "format": FITQ2_FORMAT_TAG,
        "meta": {
            "a8_block_size": a8_block_size,
            "names": meta_names,
            "partial": None,
            "shards": shards_meta,
            "signature": "0" * 64,
            "snapshot": snapshot,
            "tensor_sha256": tensor_sha256,
            "weights_sha256": w_sha,
        },
        "tensors": manifest_tensors,
        "tile_order": FITQ2_TILE_ORDER,
        "version": FITQ2_VERSION,
    }
    zeroed = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    sig = hashlib.sha256(zeroed).hexdigest()
    manifest_obj["meta"]["signature"] = sig
    signed = json.dumps(manifest_obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    (out / "fitq_manifest.json").write_bytes(signed)
    return {"out_dir": str(out), "shards": len(shards_meta), "weights_sha256": w_sha, "signature": sig}
