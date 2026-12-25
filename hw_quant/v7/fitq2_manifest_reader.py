#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""fitq2_manifest_reader.py — Independent Zero-PyTorch FITQ 2.0 Container v2 Reader & Verifier.

Clean-room pure-Python + NumPy reader, cryptographic verifier, synthetic writer, and
0-ULP scalar/vector reference decoder implementing FITQ 2.0 `FORMAT.md` §1–§4:

  - Pure-Python `safetensors` parser (no PyTorch or external `safetensors` wheel required):
      * Validates `(8 + header_len) % 256 == 0` zero-copy header alignment
      * Validates `file_size % 16384 == 0` (16 KiB shard padding)
      * Validates 256-byte offset alignment for every quantized weight/scale tensor
        (`streams`, `q`, `s_row`, `scales`) and every tensor `>= 256` B
      * Validates `__metadata__` (`format="fitq"`, `version`, `tile_order="input_major"`,
        `manifest="fitq_manifest.json"`) and zero-filled `__fitq_pad_*` / `__fitq_shard_pad`
  - Strict `fitq_manifest.json` v2 verification (`FORMAT.md §1.2–1.3`):
      * Exact top-level keys `{"format", "meta", "tensors", "tile_order", "version"}`
      * Canonical ASCII JSON, `meta.signature` SHA-256 verification
      * Float-free layout-invariant `meta.weights_sha256` (big-endian IEEE-754 hex `"unit"`)
        with built-in normative `FORMAT.md §1.2` self-test vector
        (`a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57`)
      * Per-tensor `meta.tensor_sha256` over sorted part-name byte concatenation
      * `meta.names` required 4 keys (`embedding`, `experts`, `head`, `layers`)
      * `meta.partial == null`, `meta.trim == null` (fail-closed unless explicitly opted in)
      * `meta.required_features` hard-fail on any unknown feature
      * `meta.a8_block_size` validation (`null` or power-of-2 >= 16; default `128`)
      * Forbidden `meta.sizes` / `meta.stats`, compact v2 record check (forbids `L`, `kS`,
        `V`, `centre`, `s_row_dtype`), byte-exact `meta.source_files` verification
      * Unconditional refusal of legacy FITQ 1.0 codes (`t2..t6`) and retired storage kinds
      * Unconditional FP32 normal finite `s_row` (`|s| >= 2^-126`), FP16 non-zero finite
        lookup scales, strict zero pad bits on short rings & sign vectors
  - Exact 15-code FITQ 2.0 reference decoder (`fq0p5..fq6`) & normative block-128 `A8`
    ties-to-even + `1e-8` floor quantizer.

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. FITQ 2.0 Normative Constants & 15-Code Registry (FORMAT.md §1–§3)
# =============================================================================

FITQ2_FORMAT_TAG = "FITQ"
FITQ2_VERSION = 2
FITQ2_TILE_ORDER = "input_major"
FITQ2_VALID_SNAPSHOTS = frozenset({"2.0", "2.0-dev"})
FITQ2_ALIGN_TENSOR = 256
FITQ2_ALIGN_SHARD = 16384  # 16 KiB
FITQ2_TOP_LEVEL_KEYS = frozenset({"format", "meta", "tensors", "tile_order", "version"})
FITQ2_REQUIRED_META_NAMES = frozenset({"embedding", "experts", "head", "layers"})
FITQ2_FORBIDDEN_META_KEYS = frozenset({"sizes", "stats"})
FITQ2_FORBIDDEN_V2_RECORD_KEYS = frozenset({"L", "kS", "V", "centre", "s_row_dtype"})
FITQ2_REQUIRED_COMMON_KEYS = frozenset({"kind", "layer", "parts", "role", "shape"})
FITQ2_OPTIONAL_COMMON_KEYS = frozenset({"shard"})
FITQ2_COMMON_RECORD_KEYS = FITQ2_REQUIRED_COMMON_KEYS | FITQ2_OPTIONAL_COMMON_KEYS
FITQ2_VALID_KINDS = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
FITQ2_RETIRED_KINDS = frozenset({"plain6", "int6row", "packed4row", "nvfp4", "mxfp8"})
KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()

LEGACY_FITQ10_CODES = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

# Frozen FITQ 2.0 32-bit hash constant tables (FORMAT.md §2)
FITQ2_K0: Tuple[int, int, int, int] = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
FITQ2_K1: Tuple[int, int, int, int] = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Normative FORMAT.md §1.2 float-free weights_sha256 test vector
NORMATIVE_WEIGHTS_SHA256_V2 = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"

FP32_MIN_NORMAL = float(np.ldexp(1.0, -126))  # 2^-126 = 1.1754943508222875e-38

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_PAD_TENSOR_RE = re.compile(r"^__fitq_(?:pad_\d+|shard_pad)$")

# Exact safetensors dtypes supported by FITQ 2.0 `exact` kind (FORMAT.md §1.3)
EXACT_DTYPES: Dict[str, Tuple[int, Optional[str]]] = {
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
    "BF16":    (2, "<u2"),  # stored as raw uint16 bit pattern in NumPy
    "F32":     (4, "<f4"),
    "F64":     (8, "<f8"),
    "F8_E4M3": (1, "|u1"),
    "F8_E5M2": (1, "|u1"),
}

KIND_EXTRA_KEYS: Dict[str, frozenset[str]] = {
    "packed":    frozenset({"code", "effort", "rot_in", "rot_out", "sign_in", "tile_order", "unit"}),
    "plain8":    frozenset({"rot_in", "rot_out", "sign_in"}),
    "int8row":   frozenset(),
    "packedrow": frozenset({"code", "effort", "unit"}),
    "exact":     frozenset({"dtype"}),
    "signs":     frozenset({"block", "n"}),
}


class Fitq2FormatError(ValueError):
    """Raised when a FITQ 2.0 container, manifest, shard, or tensor violates FORMAT.md."""


@dataclass(frozen=True)
class Fq2CodeSpec:
    name: str
    code_id: int       # 0..14 canonical index in ALL_15_FQ2_CODES
    rate: float        # bits per weight (0.50 .. 6.00)
    family: str        # V16_LIN, V16_TERN, U4_V8, Q2, Q3, Q2+1f, Q2+2f, Q3+2f, Q3+3f, Q3+4f, Q4+4f
    mode_id: int       # 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int             # uint32 words per 16x16 (256-weight) tile
    q_max: int
    centre: float
    default_unit_u32: int

    @property
    def default_unit_f32(self) -> float:
        return struct.unpack("<f", struct.pack("<I", self.default_unit_u32))[0]

    @property
    def n_steps_full(self) -> int:
        return 256 // self.V

    @property
    def kS(self) -> int:
        return self.kS_c + self.V * self.f_bits

    @property
    def needs_s8_xor(self) -> bool:
        return self.q_max > 127

    @property
    def tile_bytes(self) -> int:
        return self.W * 4


ALL_15_FQ2_CODES: Tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)

FQ2_CODES: Dict[str, Fq2CodeSpec] = {
    "fq0p5":  Fq2CodeSpec("fq0p5",  0,  0.50, "V16_LIN",  19, 16, 32,  8, 0, 1, 0,  4,   3,   1.5, 0x3F40BFF2),
    "fq0p75": Fq2CodeSpec("fq0p75", 1,  0.75, "V16_TERN", 17, 16, 32, 12, 0, 1, 0,  6,   2,   1.0, 0x3FA43882),
    "fq1":    Fq2CodeSpec("fq1",    2,  1.00, "U4_V8",    16,  8, 32,  8, 0, 1, 0,  8,  15,   7.5, 0x3E56958A),
    "fq1p25": Fq2CodeSpec("fq1p25", 3,  1.25, "Q2",        1,  8, 32, 10, 0, 1, 0, 10,  30,  15.0, 0x3E18AD25),
    "fq1p5":  Fq2CodeSpec("fq1p5",  4,  1.50, "Q2",        1,  8, 32, 12, 0, 1, 0, 12,  30,  15.0, 0x3E19EED5),
    "fq1p75": Fq2CodeSpec("fq1p75", 5,  1.75, "Q2",        1,  4, 32,  7, 0, 1, 0, 14,  30,  15.0, 0x3E24ED9B),
    "fq2":    Fq2CodeSpec("fq2",    6,  2.00, "Q3",        2,  4, 32,  8, 0, 1, 0, 16,  45,  22.5, 0x3E004030),
    "fq2p5":  Fq2CodeSpec("fq2p5",  7,  2.50, "Q3",        2,  4, 32, 10, 0, 1, 0, 20,  45,  22.5, 0x3E05617A),
    "fq3":    Fq2CodeSpec("fq3",    8,  3.00, "Q2+1f",     1,  4, 32,  8, 1, 1, 8, 24,  38,  19.0, 0x3E18A01C),
    "fq3p5":  Fq2CodeSpec("fq3p5",  9,  3.50, "Q2+2f",     1,  4, 24,  6, 2, 1, 4, 28,  42,  21.0, 0x3E14F4B8),
    "fq4":    Fq2CodeSpec("fq4",   10,  4.00, "Q3+2f",     2,  4, 32,  8, 2, 1, 4, 32,  57,  28.5, 0x3DF62ACF),
    "fq4p5":  Fq2CodeSpec("fq4p5", 11,  4.50, "Q3+2f",     2,  4, 32, 10, 2, 1, 4, 36,  57,  28.5, 0x3DFCE181),
    "fq5":    Fq2CodeSpec("fq5",   12,  5.00, "Q3+3f",     2,  4, 32,  8, 3, 4, 7, 40, 229, 114.5, 0x3D073D59),
    "fq5p5":  Fq2CodeSpec("fq5p5", 13,  5.50, "Q3+4f",     2,  4, 24,  6, 4, 3, 4, 44, 195,  97.5, 0x3D1DDC2B),
    "fq6":    Fq2CodeSpec("fq6",   14,  6.00, "Q4+4f",     3,  4, 32,  8, 4, 3, 4, 48, 240, 120.0, 0x3D116618),
}
FQ2_CODE_BY_ID: Dict[int, Fq2CodeSpec] = {sp.code_id: sp for sp in FQ2_CODES.values()}


def get_fq2_code(code_name: Any) -> Fq2CodeSpec:
    """Resolve a FITQ 2.0 code name; refuse legacy FITQ 1.0 `t2..t6` and unknown codes unconditionally."""
    if not isinstance(code_name, str) or not code_name:
        raise Fitq2FormatError(f"Invalid FITQ 2.0 code name: {code_name!r}")
    if code_name in LEGACY_FITQ10_CODES:
        raise Fitq2FormatError(
            f"Illegal legacy FITQ 1.0 trellis code {code_name!r} in Container v2 "
            f"(FORMAT.md §1.2/§2 forbids t2..t6 unconditionally)"
        )
    spec = FQ2_CODES.get(code_name)
    if spec is None:
        raise Fitq2FormatError(f"Unknown FITQ 2.0 code {code_name!r}; valid codes: {ALL_15_FQ2_CODES}")
    return spec


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_power_of_two(n: int) -> bool:
    return _is_strict_int(n) and n > 0 and (n & (n - 1)) == 0


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise Fitq2FormatError(f"Illegal non-finite JSON numeric constant: {token!r}")


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# =============================================================================
# 2. Ring Word Geometry, Pad-Bit Validation & 0-ULP Reference Decoder
# =============================================================================

def ring_word_counts(spec: Fq2CodeSpec, n_steps: int) -> Tuple[int, int]:
    """Return `(w_c, w_f)` uint32 word counts for a ring of `n_steps` steps (FORMAT.md §3)."""
    w_c = (n_steps * spec.kS_c + 31) // 32
    if spec.f_bits == 0:
        w_f = 0
    elif spec.f_bits == 1:
        w_f = (n_steps + 7) // 8
    elif spec.f_bits == 2:
        w_f = n_steps // 4
    elif spec.f_bits == 3:
        w_f = (3 * n_steps + 7) // 8
    elif spec.f_bits == 4:
        w_f = n_steps // 2
    else:
        raise Fitq2FormatError(f"Unsupported f_bits={spec.f_bits} for {spec.name}")
    return w_c, w_f


def packedrow_words(spec: Fq2CodeSpec, row_width_d: int) -> int:
    """Return exact `row_words` for a `packedrow` tensor of width `d` (FORMAT.md §1.3 & §3)."""
    if not _is_strict_int(row_width_d) or row_width_d < 32 or (row_width_d % 32) != 0:
        raise Fitq2FormatError(f"packedrow width d={row_width_d} must be a positive multiple of 32")
    if spec.V == 16 and (row_width_d % 64) != 0:
        raise Fitq2FormatError(f"packedrow width d={row_width_d} must be a multiple of 64 for V=16 code {spec.name}")
    n_full = row_width_d // 256
    rem = row_width_d % 256
    total_w = n_full * spec.W
    if rem > 0:
        n_steps = rem // spec.V
        if (n_steps % 4) != 0 or (n_steps * spec.kS_c) < spec.L:
            raise Fitq2FormatError(
                f"Invalid packedrow tail ring rem={rem} for {spec.name}: "
                f"n_steps={n_steps}, bits={n_steps * spec.kS_c} < L={spec.L}"
            )
        wc, wf = ring_word_counts(spec, n_steps)
        total_w += wc + wf
    return total_w


def validate_ring_pad_bits(spec: Fq2CodeSpec, words_u32: np.ndarray, ring_vals: int) -> None:
    """Validate ring width and strict zero trailing pad bits on coarse and fine words (FORMAT.md §3)."""
    if ring_vals <= 0 or ring_vals > 256 or (ring_vals % 32) != 0:
        raise Fitq2FormatError(f"Invalid ring_vals={ring_vals} for {spec.name}")
    if spec.V == 16 and (ring_vals % 64) != 0:
        raise Fitq2FormatError(f"V=16 code {spec.name} requires ring_vals multiple of 64, got {ring_vals}")
    n_steps = ring_vals // spec.V
    if (n_steps % 4) != 0 or (n_steps * spec.kS_c) < spec.L:
        raise Fitq2FormatError(
            f"Invalid ring geometry for {spec.name}: ring_vals={ring_vals}, n_steps={n_steps}, L={spec.L}"
        )
    wc, wf = ring_word_counts(spec, n_steps)
    w = np.asarray(words_u32, dtype=np.uint32)
    if w.ndim == 1:
        w = w[None, :]
    if w.shape[-1] != wc + wf:
        raise Fitq2FormatError(f"Ring word count {w.shape[-1]} != expected {wc + wf} for {spec.name}/{ring_vals}")
    cpad = 32 * wc - n_steps * spec.kS_c
    if cpad > 0:
        mask = np.uint32((1 << cpad) - 1)
        if np.any((w[..., wc - 1] & mask) != 0):
            raise Fitq2FormatError(f"Non-zero coarse pad bits in {spec.name}/{ring_vals}")
    if spec.f_bits == 1 and (n_steps % 8) == 4:
        if np.any((w[..., wc + wf - 1] & np.uint32(0xF0F0F0F0)) != 0):
            raise Fitq2FormatError(f"Non-zero fine tail pad bits (f_bits=1) in {spec.name}/{ring_vals}")
    elif spec.f_bits == 3 and (n_steps % 8) == 4:
        tail_or = w[..., wc + wf - 2] | w[..., wc + wf - 1]
        if np.any((tail_or & np.uint32(0xC0C0C0C0)) != 0):
            raise Fitq2FormatError(f"Non-zero fine tail pad bits (f_bits=3) in {spec.name}/{ring_vals}")


def decode_ring_u8(code_name: str, words_u32: np.ndarray, ring_vals: int = 256, *, check_pad: bool = True) -> np.ndarray:
    """Decode one or more FITQ 2.0 rings `[..., W_ring]` uint32 -> `[..., ring_vals]` uint8 (0-ULP FORMAT.md §2–§3)."""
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

    # Unpack planar fine words into [n_rings, n_steps] uint32 (4 byte lanes per word)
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

    # Extract coarse bitstream MSB-first bits [n_rings, total_bits]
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
    bit_weights = (np.uint32(1) << np.arange(spec.L - 1, -1, -1, dtype=np.uint32))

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
                raise Fitq2FormatError(f"Unknown mode_id={spec.mode_id}")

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


def dequant_packed_f32(q_u8: np.ndarray, code_name: str, unit_f32: float, s_row_f32: np.ndarray) -> np.ndarray:
    """Exact FORMAT.md §2 FP32 dequantization chain: `((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)`."""
    spec = get_fq2_code(code_name)
    qf = np.asarray(q_u8, dtype=np.float32)
    centre = np.float32(spec.centre)
    unit = np.float32(unit_f32)
    sr = np.asarray(s_row_f32, dtype=np.float32)
    if sr.ndim == 1 and qf.ndim == 2:
        sr = sr[:, None]
    return ((qf - centre) * unit) * sr


def quantize_a8_block128(x_rot_f32: np.ndarray, block_size: Optional[int] = 128) -> Tuple[np.ndarray, np.ndarray]:
    """Normative FORMAT.md §4 block-128 dynamic INT8 activation quantizer (FP32 ties-to-even + 1e-8 floor)."""
    x = np.asarray(x_rot_f32, dtype=np.float32)
    orig_prefix = x.shape[:-1]
    k_dim = int(x.shape[-1])
    if block_size is None:
        b_a8 = k_dim
    else:
        if not _is_power_of_two(block_size) or block_size < 16:
            raise Fitq2FormatError(f"Invalid a8_block_size={block_size}")
        largest_pow2 = k_dim & -k_dim
        b_a8 = min(block_size, largest_pow2)
    n_blocks = k_dim // b_a8
    xb = x.reshape(-1, n_blocks, b_a8)
    amax = np.maximum(np.max(np.abs(xb), axis=-1), np.float32(1e-8)).astype(np.float32)
    s_inv = (np.float32(127.0) / amax).astype(np.float32)
    # NumPy rint uses IEEE-754 round-to-nearest ties-to-even matching C99 nearbyintf(FE_TONEAREST)
    a_f = np.rint((xb * s_inv[..., None]).astype(np.float32))
    a_i8 = np.clip(a_f, -127.0, 127.0).astype(np.int8).reshape(*orig_prefix, k_dim)
    scales = (amax / np.float32(127.0)).astype(np.float32).reshape(*orig_prefix, n_blocks)
    return a_i8, scales


# =============================================================================
# 3. Normative Float-Free `weights_sha256` & Canonical Signature (FORMAT.md §1.2)
# =============================================================================

def unit_f32_hex_be(unit: float) -> str:
    """Return exact 8-char lowercase big-endian IEEE-754 binary32 hex string for `unit`."""
    if isinstance(unit, bool) or not isinstance(unit, (int, float)) or not math.isfinite(float(unit)):
        raise Fitq2FormatError(f"Non-finite or invalid unit value: {unit!r}")
    return struct.pack(">f", float(unit)).hex()


def logical_weights_preimage_v2(
    tensor_sha256: Mapping[str, str],
    tensors: Mapping[str, Mapping[str, Any]],
) -> bytes:
    """Build exact canonical ASCII JSON preimage for FITQ 2.0 `meta.weights_sha256` (FORMAT.md §1.2)."""
    logical_tensors: Dict[str, Dict[str, Any]] = {}
    for name, rec in tensors.items():
        clean: Dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit":
                clean[k] = unit_f32_hex_be(v)
            else:
                clean[k] = v
        logical_tensors[name] = clean
    payload = {
        "tensor_sha256": dict(tensor_sha256),
        "tensors": logical_tensors,
    }
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def logical_weights_sha256(
    tensor_sha256: Mapping[str, str],
    tensors: Mapping[str, Mapping[str, Any]],
) -> str:
    """Compute normative float-free FITQ 2.0 `meta.weights_sha256` (64 lowercase hex digits)."""
    return hashlib.sha256(logical_weights_preimage_v2(tensor_sha256, tensors)).hexdigest()


def verify_normative_weights_sha256_vector() -> Dict[str, Any]:
    """Verify exact match against the FORMAT.md §1.2 normative v2 `weights_sha256` test vector."""
    u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
    tsha_vec = {
        "L0.in.q": "11" * 32,
        "model.layers.0.self_attn.q_proj.weight": "22" * 32,
    }
    tens_vec_single = {
        "L0.in.q": {
            "block": 16,
            "kind": "signs",
            "layer": 0,
            "n": 16,
            "parts": {"bits": "L0.in.q.signs"},
            "role": "signs",
            "shape": [16],
            "shard": 0,
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "code": "fq0p5",
            "effort": "1x",
            "kind": "packed",
            "layer": 0,
            "parts": {
                "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                "streams": "model.layers.0.self_attn.q_proj.weight.streams",
            },
            "role": "attn",
            "rot_in": 16,
            "rot_out": 1,
            "shape": [16, 16],
            "sign_in": "L0.in.q",
            "tile_order": "input_major",
            "unit": u_f32,
            "shard": 1,
        },
    }
    preimage = logical_weights_preimage_v2(tsha_vec, tens_vec_single).decode("ascii")
    got = hashlib.sha256(preimage.encode("ascii")).hexdigest()
    expected_preimage = (
        '{"tensor_sha256":{"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111",'
        '"model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"},'
        '"tensors":{"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"role":"signs","shape":[16]},'
        '"model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,'
        '"role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major",'
        '"unit":"3f40bff2"}}}'
    )
    if preimage != expected_preimage or got != NORMATIVE_WEIGHTS_SHA256_V2:
        raise Fitq2FormatError(
            f"Normative weights_sha256 self-test FAILED: got={got} expected={NORMATIVE_WEIGHTS_SHA256_V2}"
        )
    return {
        "passed": True,
        "weights_sha256": got,
        "unit_hex_be": unit_f32_hex_be(u_f32),
    }


def serialize_signed_manifest(manifest: Mapping[str, Any]) -> bytes:
    """Serialize a canonical FITQ 2.0 `fitq_manifest.json` with freshly computed `meta.signature`."""
    obj = json.loads(json.dumps(manifest, allow_nan=False))
    if not isinstance(obj.get("meta"), dict):
        raise Fitq2FormatError("Manifest missing dict 'meta'")
    obj["meta"]["signature"] = "0" * 64
    zeroed = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    sig = hashlib.sha256(zeroed).hexdigest()
    obj["meta"]["signature"] = sig
    signed = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    # Sanity invariant: replacing sig with zeros recovers exact `zeroed`
    if len(signed) != len(zeroed):
        raise Fitq2FormatError("Internal error: signed manifest length changed")
    return signed


def verify_manifest_signature_bytes(raw_bytes: bytes, manifest: Mapping[str, Any]) -> str:
    """Verify `meta.signature` over stored canonical `fitq_manifest.json` bytes (FORMAT.md §1.2)."""
    try:
        raw_ascii = raw_bytes.decode("ascii")
    except UnicodeDecodeError as exc:
        raise Fitq2FormatError(f"fitq_manifest.json is not strictly ASCII: {exc}") from None

    meta = manifest.get("meta")
    if not isinstance(meta, dict):
        raise Fitq2FormatError("fitq_manifest.json missing object 'meta'")
    sig = meta.get("signature")
    if not isinstance(sig, str) or not _HEX64_RE.fullmatch(sig):
        raise Fitq2FormatError(f"Invalid meta.signature: {sig!r}")

    needle = f'"signature":"{sig}"'
    if raw_ascii.count(needle) != 1:
        raise Fitq2FormatError(
            f"Canonical meta.signature token not uniquely located in fitq_manifest.json (count={raw_ascii.count(needle)})"
        )
    zeroed_ascii = raw_ascii.replace(needle, f'"signature":"{"0" * 64}"', 1)
    computed = hashlib.sha256(zeroed_ascii.encode("ascii")).hexdigest()
    if computed != sig:
        raise Fitq2FormatError(f"fitq_manifest.json meta.signature mismatch: computed={computed} stored={sig}")
    return sig


# =============================================================================
# 4. Pure-Python `safetensors` Parser & Alignment Verifier (Zero PyTorch)
# =============================================================================

@dataclass(frozen=True)
class SafetensorEntry:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    start: int   # offset relative to binary data buffer start
    end: int     # end offset relative to binary data buffer start

    @property
    def nbytes(self) -> int:
        return self.end - self.start


class PureSafetensorsShard:
    """Zero-dependency pure-Python + NumPy reader for a single `.safetensors` shard."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise Fitq2FormatError(f"Safetensors shard not found: {self.path}")
        self.file_size = self.path.stat().st_size
        if self.file_size < 16:
            raise Fitq2FormatError(f"Safetensors shard too small ({self.file_size} B): {self.path.name}")

        with self.path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if hdr_len == 0 or 8 + hdr_len > self.file_size:
                raise Fitq2FormatError(
                    f"Invalid safetensors header_len={hdr_len} for file_size={self.file_size}: {self.path.name}"
                )
            hdr_bytes = f.read(hdr_len)

        self.header_len = int(hdr_len)
        self.data_offset = 8 + self.header_len
        self.data_size = self.file_size - self.data_offset

        try:
            header_obj = json.loads(hdr_bytes.decode("utf-8"), parse_constant=_reject_nonfinite_json_constant)
        except Exception as exc:
            raise Fitq2FormatError(f"Malformed safetensors JSON header in {self.path.name}: {exc}") from None
        if not isinstance(header_obj, dict):
            raise Fitq2FormatError(f"Safetensors header is not a JSON object in {self.path.name}")

        raw_meta = header_obj.get("__metadata__")
        if raw_meta is not None and not isinstance(raw_meta, dict):
            raise Fitq2FormatError(f"Safetensors __metadata__ is not a JSON object in {self.path.name}")
        self.metadata: Dict[str, str] = {str(k): str(v) for k, v in (raw_meta or {}).items()}

        entries: Dict[str, SafetensorEntry] = {}
        spans: List[Tuple[int, int, str]] = []
        for tname, info in header_obj.items():
            if tname == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise Fitq2FormatError(f"Malformed tensor header entry {tname!r} in {self.path.name}")
            dtype = info.get("dtype")
            shape_raw = info.get("shape")
            offsets = info.get("data_offsets")
            if dtype not in EXACT_DTYPES:
                raise Fitq2FormatError(f"Unsupported safetensors dtype {dtype!r} for {tname!r} in {self.path.name}")
            if not isinstance(shape_raw, list) or not all(_is_strict_int(d) and d >= 0 for d in shape_raw):
                raise Fitq2FormatError(f"Invalid shape {shape_raw!r} for {tname!r} in {self.path.name}")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not _is_strict_int(offsets[0])
                or not _is_strict_int(offsets[1])
            ):
                raise Fitq2FormatError(f"Invalid data_offsets {offsets!r} for {tname!r} in {self.path.name}")
            s0, s1 = int(offsets[0]), int(offsets[1])
            if s0 < 0 or s1 < s0 or s1 > self.data_size:
                raise Fitq2FormatError(
                    f"Out-of-bounds data_offsets [{s0}, {s1}] (data_size={self.data_size}) for {tname!r} in {self.path.name}"
                )
            itemsize = EXACT_DTYPES[dtype][0]
            numel = 1
            for d in shape_raw:
                numel *= d
            if (s1 - s0) != numel * itemsize:
                raise Fitq2FormatError(
                    f"Byte size mismatch for {tname!r}: offsets={s1 - s0} != numel*itemsize={numel * itemsize}"
                )
            entries[tname] = SafetensorEntry(
                name=tname, dtype=dtype, shape=tuple(shape_raw), start=s0, end=s1
            )
            spans.append((s0, s1, tname))

        # Verify zero overlapping spans
        spans.sort(key=lambda x: (x[0], x[1]))
        prev_end = 0
        for s0, s1, tname in spans:
            if s0 < prev_end:
                raise Fitq2FormatError(f"Overlapping tensor data span for {tname!r} in {self.path.name}")
            prev_end = s1

        self.entries = entries

    def read_bytes(self, name: str) -> bytes:
        ent = self.entries.get(name)
        if ent is None:
            raise Fitq2FormatError(f"Tensor {name!r} not found in shard {self.path.name}")
        with self.path.open("rb") as f:
            f.seek(self.data_offset + ent.start)
            data = f.read(ent.nbytes)
        if len(data) != ent.nbytes:
            raise Fitq2FormatError(f"Short read for {name!r} in {self.path.name}")
        return data

    def read_numpy(self, name: str) -> np.ndarray:
        ent = self.entries.get(name)
        if ent is None:
            raise Fitq2FormatError(f"Tensor {name!r} not found in shard {self.path.name}")
        np_dt = EXACT_DTYPES[ent.dtype][1]
        assert np_dt is not None
        raw = self.read_bytes(name)
        arr = np.frombuffer(raw, dtype=np.dtype(np_dt)).reshape(ent.shape)
        return arr.copy()

    def validate_fitq2_alignment(
        self,
        *,
        expected_snapshot: str,
        check_pad_zeros: bool = True,
    ) -> None:
        """Verify FORMAT.md §1.1 & §7 256-byte alignment, 16 KiB shard padding, and __metadata__."""
        if (self.data_offset % FITQ2_ALIGN_TENSOR) != 0:
            raise Fitq2FormatError(
                f"Shard {self.path.name} data_offset={self.data_offset} is not 256-byte aligned"
            )
        if (self.file_size % FITQ2_ALIGN_SHARD) != 0:
            raise Fitq2FormatError(
                f"Shard {self.path.name} file_size={self.file_size} is not a 16 KiB ({FITQ2_ALIGN_SHARD} B) multiple"
            )
        exp_meta = {
            "format": "fitq",
            "version": expected_snapshot,
            "tile_order": FITQ2_TILE_ORDER,
            "manifest": "fitq_manifest.json",
        }
        for k, v in exp_meta.items():
            got = self.metadata.get(k)
            if got != v:
                raise Fitq2FormatError(
                    f"Shard {self.path.name} __metadata__[{k!r}]={got!r} != expected {v!r}"
                )

        quant_suffixes = (".streams", ".q", ".s_row", ".scales")
        for tname, ent in self.entries.items():
            if _PAD_TENSOR_RE.fullmatch(tname):
                if ent.dtype != "U8":
                    raise Fitq2FormatError(f"Padding tensor {tname!r} in {self.path.name} must be U8, got {ent.dtype}")
                if check_pad_zeros and ent.nbytes > 0:
                    raw = self.read_bytes(tname)
                    if any(raw):
                        raise Fitq2FormatError(f"Padding tensor {tname!r} in {self.path.name} contains non-zero bytes")
                continue
            needs_256 = ent.nbytes >= FITQ2_ALIGN_TENSOR or tname.endswith(quant_suffixes)
            if needs_256 and (ent.start % FITQ2_ALIGN_TENSOR) != 0:
                raise Fitq2FormatError(
                    f"Tensor {tname!r} ({ent.nbytes} B) in {self.path.name} starts at offset {ent.start} "
                    f"(not 256-byte aligned)"
                )


# =============================================================================
# 5. FITQ 2.0 Container v2 Reader & Complete Cryptographic Verifier
# =============================================================================

class Fitq2CheckpointReader:
    """Independent zero-PyTorch reader & verifier for FITQ 2.0 sharded safetensors checkpoints."""

    def __init__(
        self,
        checkpoint_dir: Path | str,
        *,
        allow_partial: bool = False,
        allow_trim: bool = False,
        verify_all_tensors: bool = True,
        verify_shard_sha256: bool = True,
        verify_pad_zeros: bool = True,
    ) -> None:
        self.root = Path(checkpoint_dir)
        if self.root.is_file() and self.root.name == "fitq_manifest.json":
            self.root = self.root.parent
        if not self.root.is_dir():
            raise Fitq2FormatError(f"FITQ 2.0 checkpoint directory not found: {self.root}")

        manifest_path = self.root / "fitq_manifest.json"
        if not manifest_path.is_file():
            raise Fitq2FormatError(f"Missing fitq_manifest.json in {self.root}")

        raw_manifest = manifest_path.read_bytes()
        try:
            manifest = json.loads(raw_manifest.decode("ascii"), parse_constant=_reject_nonfinite_json_constant)
        except Exception as exc:
            raise Fitq2FormatError(f"Failed to parse canonical ASCII fitq_manifest.json: {exc}") from None
        if not isinstance(manifest, dict):
            raise Fitq2FormatError("fitq_manifest.json root must be a JSON object")

        self.manifest: Dict[str, Any] = manifest
        self.shards: List[PureSafetensorsShard] = []
        self.summary: Dict[str, Any] = {}

        self._validate_and_load(
            raw_manifest=raw_manifest,
            allow_partial=allow_partial,
            allow_trim=allow_trim,
            verify_all_tensors=verify_all_tensors,
            verify_shard_sha256=verify_shard_sha256,
            verify_pad_zeros=verify_pad_zeros,
        )

    @property
    def meta(self) -> Dict[str, Any]:
        return self.manifest["meta"]

    @property
    def tensors(self) -> Dict[str, Dict[str, Any]]:
        return self.manifest["tensors"]

    @property
    def a8_block_size(self) -> Optional[int]:
        if "a8_block_size" not in self.meta:
            return 128
        return self.meta["a8_block_size"]

    def _validate_and_load(
        self,
        *,
        raw_manifest: bytes,
        allow_partial: bool,
        allow_trim: bool,
        verify_all_tensors: bool,
        verify_shard_sha256: bool,
        verify_pad_zeros: bool,
    ) -> None:
        m = self.manifest
        # 1. Top-level exact keys & constants
        if set(m.keys()) != FITQ2_TOP_LEVEL_KEYS:
            raise Fitq2FormatError(
                f"fitq_manifest.json top-level keys {sorted(m.keys())} != {sorted(FITQ2_TOP_LEVEL_KEYS)}"
            )
        if m["format"] != FITQ2_FORMAT_TAG:
            raise Fitq2FormatError(f"Unexpected format={m['format']!r} (expected {FITQ2_FORMAT_TAG!r})")
        if not _is_strict_int(m["version"]) or m["version"] != FITQ2_VERSION:
            raise Fitq2FormatError(f"Unsupported container version={m['version']!r} (FITQ 2.0 requires version=2)")
        if m["tile_order"] != FITQ2_TILE_ORDER:
            raise Fitq2FormatError(f"Unsupported tile_order={m['tile_order']!r} (expected {FITQ2_TILE_ORDER!r})")

        meta = m["meta"]
        tensors = m["tensors"]
        if not isinstance(meta, dict) or not isinstance(tensors, dict):
            raise Fitq2FormatError("fitq_manifest.json 'meta' and 'tensors' must be JSON objects")

        # 2. Canonical signature + optional sibling .sha256
        sig = verify_manifest_signature_bytes(raw_manifest, m)
        sig_sidecar = self.root / "fitq_manifest.json.sha256"
        if sig_sidecar.is_file():
            sidecar_txt = sig_sidecar.read_text(encoding="utf-8").strip()
            sidecar_hex = sidecar_txt.split()[0] if sidecar_txt else ""
            actual_manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
            if sidecar_hex != actual_manifest_sha:
                raise Fitq2FormatError(
                    f"fitq_manifest.json.sha256 mismatch: sidecar={sidecar_hex!r} actual={actual_manifest_sha}"
                )

        # 3. Forbidden & required meta fields (FORMAT.md §1.2)
        for fk in FITQ2_FORBIDDEN_META_KEYS:
            if fk in meta:
                raise Fitq2FormatError(f"Forbidden meta key {fk!r} present in Container v2 manifest")

        snapshot = meta.get("snapshot")
        if snapshot not in FITQ2_VALID_SNAPSHOTS:
            raise Fitq2FormatError(f"Invalid meta.snapshot={snapshot!r}; expected one of {sorted(FITQ2_VALID_SNAPSHOTS)}")

        names = meta.get("names")
        if not isinstance(names, dict) or set(names.keys()) != FITQ2_REQUIRED_META_NAMES:
            raise Fitq2FormatError(
                f"meta.names must have exact keys {sorted(FITQ2_REQUIRED_META_NAMES)}, got {names!r}"
            )
        for nk, nv in names.items():
            if not isinstance(nv, str) or not nv:
                raise Fitq2FormatError(f"meta.names[{nk!r}] must be a non-empty string, got {nv!r}")

        if "partial" not in meta:
            raise Fitq2FormatError("meta.partial key is REQUIRED in FITQ 2.0 manifests")
        partial_val = meta["partial"]
        if partial_val is not None:
            self._validate_partial_marker(partial_val)
            if not allow_partial:
                raise Fitq2FormatError(
                    f"Refusing non-complete checkpoint with meta.partial={partial_val!r} (FORMAT.md §1.2)"
                )

        trim_val = meta.get("trim")
        if trim_val is not None:
            if not isinstance(trim_val, dict):
                raise Fitq2FormatError(f"Malformed meta.trim={trim_val!r} (expected null or object)")
            if not (allow_trim or allow_partial):
                raise Fitq2FormatError(
                    f"Refusing trimmed/non-complete checkpoint with meta.trim={trim_val!r} (FORMAT.md §1.2)"
                )

        if "a8_block_size" in meta:
            a8b = meta["a8_block_size"]
            if a8b is not None and (not _is_power_of_two(a8b) or a8b < 16):
                raise Fitq2FormatError(
                    f"Invalid meta.a8_block_size={a8b!r} (must be null or power-of-2 integer >= 16)"
                )

        if "required_features" in meta:
            rf = meta["required_features"]
            if (
                not isinstance(rf, list)
                or not all(isinstance(x, str) and len(x) > 0 for x in rf)
                or len(set(rf)) != len(rf)
                or rf != sorted(rf)
            ):
                raise Fitq2FormatError(f"Malformed meta.required_features={rf!r} (must be sorted distinct strings)")
            unknown = [f for f in rf if f not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                raise Fitq2FormatError(
                    f"Checkpoint requires unsupported feature(s): {unknown} (FORMAT.md §1.2 hard-fail)"
                )

        if "optional_extensions" in meta and meta["optional_extensions"] is not None:
            if not isinstance(meta["optional_extensions"], dict):
                raise Fitq2FormatError("meta.optional_extensions must be a JSON object if present")

        # 4. Verify meta.source_files byte-exact
        source_files = meta.get("source_files")
        if source_files is not None:
            if not isinstance(source_files, dict):
                raise Fitq2FormatError("meta.source_files must be a JSON object")
            root_res = self.root.resolve()
            for fname, fdesc in source_files.items():
                if (
                    not isinstance(fname, str)
                    or not _SOURCE_FILE_RE.fullmatch(fname)
                    or fname in (".", "..", "fitq_manifest.json")
                    or fname.endswith((".safetensors", ".safetensors.index.json", ".fitq", ".fitq.shard"))
                ):
                    raise Fitq2FormatError(f"Illegal filename in meta.source_files: {fname!r}")
                if not isinstance(fdesc, dict) or set(fdesc.keys()) != {"bytes", "sha256"}:
                    raise Fitq2FormatError(f"Invalid meta.source_files[{fname!r}] descriptor: {fdesc!r}")
                exp_b, exp_sha = fdesc["bytes"], fdesc["sha256"]
                if not _is_strict_int(exp_b) or exp_b < 0 or not isinstance(exp_sha, str) or not _HEX64_RE.fullmatch(exp_sha):
                    raise Fitq2FormatError(f"Invalid bytes/sha256 in meta.source_files[{fname!r}]")
                sf_path = (self.root / fname).resolve()
                if sf_path.parent != root_res or not sf_path.is_file():
                    raise Fitq2FormatError(f"Missing source_file listed in manifest: {fname!r}")
                if sf_path.stat().st_size != exp_b:
                    raise Fitq2FormatError(
                        f"source_file {fname!r} byte size mismatch: {sf_path.stat().st_size} != {exp_b}"
                    )
                got_sha = _sha256_file(sf_path)
                if got_sha != exp_sha:
                    raise Fitq2FormatError(f"source_file {fname!r} sha256 mismatch: {got_sha} != {exp_sha}")

        # 5. Verify optional config.json quantization_config pointer
        cfg_path = self.root / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise Fitq2FormatError(f"Malformed config.json: {exc}") from None
            qcfg = cfg.get("quantization_config") if isinstance(cfg, dict) else None
            if qcfg is not None:
                if not isinstance(qcfg, dict):
                    raise Fitq2FormatError("config.json quantization_config must be a JSON object")
                if (
                    qcfg.get("quant_method") != "fitq"
                    or qcfg.get("version") != snapshot
                    or qcfg.get("tile_order") != FITQ2_TILE_ORDER
                    or qcfg.get("manifest") != "fitq_manifest.json"
                ):
                    raise Fitq2FormatError(f"config.json quantization_config mismatch: {qcfg!r}")

        # 6. Verify shards list, alignment, SHA-256, and optional model.safetensors.index.json
        shards_meta = meta.get("shards")
        if not isinstance(shards_meta, list) or len(shards_meta) == 0:
            raise Fitq2FormatError("meta.shards must be a non-empty list")

        shard_objs: List[PureSafetensorsShard] = []
        seen_shard_files: set[str] = set()
        total_shard_bytes = 0
        root_res = self.root.resolve()
        for idx, sm in enumerate(shards_meta):
            if not isinstance(sm, dict):
                raise Fitq2FormatError(f"meta.shards[{idx}] must be an object")
            sfile = sm.get("file")
            sbytes = sm.get("bytes")
            sdoff = sm.get("data_offset")
            ssha = sm.get("sha256")
            if (
                not isinstance(sfile, str)
                or not _SOURCE_FILE_RE.fullmatch(sfile)
                or not sfile.endswith(".safetensors")
                or sfile in seen_shard_files
            ):
                raise Fitq2FormatError(f"Invalid or duplicate shard filename in meta.shards[{idx}]: {sfile!r}")
            seen_shard_files.add(sfile)
            if not _is_strict_int(sbytes) or not _is_strict_int(sdoff) or not isinstance(ssha, str) or not _HEX64_RE.fullmatch(ssha):
                raise Fitq2FormatError(f"Invalid bytes/data_offset/sha256 in meta.shards[{idx}]")
            sp = (self.root / sfile).resolve()
            if sp.parent != root_res or not sp.is_file():
                raise Fitq2FormatError(f"Missing shard file {sfile!r} in {self.root}")
            st_shard = PureSafetensorsShard(sp)
            if st_shard.file_size != sbytes:
                raise Fitq2FormatError(f"Shard {sfile!r} size {st_shard.file_size} != manifest {sbytes}")
            if st_shard.data_offset != sdoff:
                raise Fitq2FormatError(f"Shard {sfile!r} data_offset {st_shard.data_offset} != manifest {sdoff}")
            st_shard.validate_fitq2_alignment(expected_snapshot=snapshot, check_pad_zeros=verify_pad_zeros)
            if verify_shard_sha256:
                got_ssha = _sha256_file(sp)
                if got_ssha != ssha:
                    raise Fitq2FormatError(f"Shard {sfile!r} SHA-256 mismatch: {got_ssha} != {ssha}")
            shard_objs.append(st_shard)
            total_shard_bytes += sbytes
        self.shards = shard_objs

        # 7. Verify tensor_sha256 & layout-invariant weights_sha256
        tensor_sha256 = meta.get("tensor_sha256")
        weights_sha256 = meta.get("weights_sha256")
        if not isinstance(tensor_sha256, dict):
            raise Fitq2FormatError("meta.tensor_sha256 must be a JSON object")
        if not isinstance(weights_sha256, str) or not _HEX64_RE.fullmatch(weights_sha256):
            raise Fitq2FormatError(f"Invalid meta.weights_sha256: {weights_sha256!r}")
        if set(tensor_sha256.keys()) != set(tensors.keys()):
            missing = sorted(set(tensors.keys()) - set(tensor_sha256.keys()))
            extra = sorted(set(tensor_sha256.keys()) - set(tensors.keys()))
            raise Fitq2FormatError(
                f"meta.tensor_sha256 key mismatch with tensors (missing={missing[:5]}, extra={extra[:5]})"
            )
        for tn, th in tensor_sha256.items():
            if not isinstance(th, str) or not _HEX64_RE.fullmatch(th):
                raise Fitq2FormatError(f"Invalid meta.tensor_sha256[{tn!r}]={th!r}")

        # 8. Validate every tensor record schema & optional full part SHA-256 / value checks
        code_hist: Dict[str, int] = {}
        kind_hist: Dict[str, int] = {}
        expected_weight_map: Dict[str, str] = {}
        signs_registry: Dict[str, Tuple[int, int]] = {}  # key -> (n, block)

        # First pass: validate structure and collect all sign vectors
        for tname, rec in tensors.items():
            if not isinstance(rec, dict):
                raise Fitq2FormatError(f"Tensor record {tname!r} must be a JSON object")
            bad_v1_keys = FITQ2_FORBIDDEN_V2_RECORD_KEYS & set(rec.keys())
            if bad_v1_keys:
                raise Fitq2FormatError(
                    f"Tensor {tname!r} contains forbidden v1 redundant key(s) {sorted(bad_v1_keys)} (FORMAT.md §1.2)"
                )
            kind = rec.get("kind")
            if kind in FITQ2_RETIRED_KINDS:
                raise Fitq2FormatError(f"Tensor {tname!r} uses retired storage kind {kind!r} (FORMAT.md §1.3)")
            if kind not in FITQ2_VALID_KINDS:
                raise Fitq2FormatError(f"Tensor {tname!r} uses unknown storage kind {kind!r}")
            req_keys = FITQ2_REQUIRED_COMMON_KEYS | KIND_EXTRA_KEYS[kind]
            allowed_keys = FITQ2_COMMON_RECORD_KEYS | KIND_EXTRA_KEYS[kind]
            rec_keys = set(rec.keys())
            if not (req_keys <= rec_keys <= allowed_keys):
                raise Fitq2FormatError(
                    f"Tensor {tname!r} (kind={kind}) keys {sorted(rec_keys)} != exact v2 schema "
                    f"(required={sorted(req_keys)}, optional={sorted(FITQ2_OPTIONAL_COMMON_KEYS)})"
                )
            if not _is_strict_int(rec["layer"]):
                raise Fitq2FormatError(f"Tensor {tname!r} has non-int layer={rec['layer']!r}")
            if not isinstance(rec["role"], str) or not rec["role"]:
                raise Fitq2FormatError(f"Tensor {tname!r} has invalid role={rec['role']!r}")
            if "shard" in rec:
                sh_idx = rec["shard"]
            elif len(shard_objs) == 1:
                sh_idx = 0
            else:
                raise Fitq2FormatError(
                    f"Tensor {tname!r} omits optional 'shard' key in a multi-shard ({len(shard_objs)}) checkpoint"
                )
            if not _is_strict_int(sh_idx) or not (0 <= sh_idx < len(shard_objs)):
                raise Fitq2FormatError(f"Tensor {tname!r} has out-of-range shard={sh_idx!r}")
            shape = rec["shape"]
            if not isinstance(shape, list) or len(shape) == 0 or not all(_is_strict_int(d) and d >= 1 for d in shape):
                raise Fitq2FormatError(f"Tensor {tname!r} has invalid shape={shape!r}")
            parts = rec["parts"]
            if not isinstance(parts, dict) or not parts:
                raise Fitq2FormatError(f"Tensor {tname!r} has invalid parts={parts!r}")
            for pn, stn in parts.items():
                if not isinstance(pn, str) or not isinstance(stn, str) or not stn:
                    raise Fitq2FormatError(f"Tensor {tname!r} has invalid part mapping {pn!r} -> {stn!r}")
                if stn in expected_weight_map:
                    raise Fitq2FormatError(f"Duplicate safetensors part name {stn!r} across manifest records")
                expected_weight_map[stn] = shards_meta[sh_idx]["file"]

            kind_hist[kind] = kind_hist.get(kind, 0) + 1
            if kind == "signs":
                n_val, blk = rec["n"], rec["block"]
                if shape != [n_val] or not _is_power_of_two(blk) or (n_val % blk) != 0:
                    raise Fitq2FormatError(f"Invalid signs tensor {tname!r}: shape={shape} n={n_val} block={blk}")
                signs_registry[tname] = (n_val, blk)

        # Verify weights_sha256 BEFORE or alongside per-tensor checks (catches logical tampering fast)
        computed_weights_sha = logical_weights_sha256(tensor_sha256, tensors)
        if computed_weights_sha != weights_sha256:
            raise Fitq2FormatError(
                f"meta.weights_sha256 mismatch: computed={computed_weights_sha} stored={weights_sha256}"
            )

        # Second pass: per-kind part dtype/shape checks + full SHA-256 & value validation
        for tname, rec in tensors.items():
            kind = rec["kind"]
            shard = shard_objs[rec.get("shard", 0)]
            parts = rec["parts"]
            shape = rec["shape"]

            if kind == "packed":
                spec = get_fq2_code(rec["code"])
                code_hist[spec.name] = code_hist.get(spec.name, 0) + 1
                if rec["tile_order"] != FITQ2_TILE_ORDER:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} tile_order={rec['tile_order']!r} != input_major")
                if not isinstance(rec["effort"], str) or not rec["effort"]:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} invalid effort={rec['effort']!r}")
                _ = unit_f32_hex_be(rec["unit"])
                if len(shape) != 2 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} shape={shape} must be [N, K] multiples of 16")
                n_out, k_in = shape[0], shape[1]
                rot_in, rot_out = rec["rot_in"], rec["rot_out"]
                if not _is_power_of_two(rot_in) or (k_in % rot_in) != 0:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} invalid rot_in={rot_in} for K={k_in}")
                if not _is_power_of_two(rot_out) or (n_out % rot_out) != 0:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} invalid rot_out={rot_out} for N={n_out}")
                sign_in = rec["sign_in"]
                if rot_in > 1:
                    if not isinstance(sign_in, str) or sign_in not in signs_registry:
                        raise Fitq2FormatError(f"Packed tensor {tname!r} rot_in={rot_in} missing valid sign_in={sign_in!r}")
                    sn, sblk = signs_registry[sign_in]
                    if sn != k_in or sblk != rot_in:
                        raise Fitq2FormatError(
                            f"Packed tensor {tname!r} sign_in {sign_in!r} has (n={sn}, block={sblk}) != ({k_in}, {rot_in})"
                        )
                elif sign_in is not None:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} has rot_in=1 but sign_in={sign_in!r}")

                exp_parts = {"streams", "s_row"} | ({"out_signs"} if rot_out > 1 else set())
                if set(parts.keys()) != exp_parts:
                    raise Fitq2FormatError(f"Packed tensor {tname!r} parts {sorted(parts.keys())} != {sorted(exp_parts)}")
                self._check_part_entry(shard, parts["streams"], "U32", (k_in // 16, n_out // 16, spec.W), tname)
                self._check_part_entry(shard, parts["s_row"], "F32", (n_out,), tname)
                if rot_out > 1:
                    self._check_part_entry(shard, parts["out_signs"], "U32", ((n_out + 31) // 32,), tname)

            elif kind == "plain8":
                if len(shape) != 2 or (shape[0] % 16) != 0 or (shape[1] % 16) != 0:
                    raise Fitq2FormatError(f"plain8 tensor {tname!r} shape={shape} must be [N, K] multiples of 16")
                n_out, k_in = shape[0], shape[1]
                rot_in, rot_out = rec["rot_in"], rec["rot_out"]
                if not _is_power_of_two(rot_in) or (k_in % rot_in) != 0:
                    raise Fitq2FormatError(f"plain8 tensor {tname!r} invalid rot_in={rot_in} for K={k_in}")
                if not _is_power_of_two(rot_out) or (n_out % rot_out) != 0:
                    raise Fitq2FormatError(f"plain8 tensor {tname!r} invalid rot_out={rot_out} for N={n_out}")
                sign_in = rec["sign_in"]
                if rot_in > 1:
                    if not isinstance(sign_in, str) or sign_in not in signs_registry:
                        raise Fitq2FormatError(f"plain8 tensor {tname!r} missing valid sign_in={sign_in!r}")
                    sn, sblk = signs_registry[sign_in]
                    if sn != k_in or sblk != rot_in:
                        raise Fitq2FormatError(
                            f"plain8 tensor {tname!r} sign_in {sign_in!r} has (n={sn}, block={sblk}) != ({k_in}, {rot_in})"
                        )
                elif sign_in is not None:
                    raise Fitq2FormatError(f"plain8 tensor {tname!r} has rot_in=1 but sign_in={sign_in!r}")
                exp_parts = {"u8", "s_row"} | ({"out_signs"} if rot_out > 1 else set())
                if set(parts.keys()) != exp_parts:
                    raise Fitq2FormatError(f"plain8 tensor {tname!r} parts {sorted(parts.keys())} != {sorted(exp_parts)}")
                self._check_part_entry(shard, parts["u8"], "U8", (n_out, k_in), tname)
                self._check_part_entry(shard, parts["s_row"], "F32", (n_out,), tname)
                if rot_out > 1:
                    self._check_part_entry(shard, parts["out_signs"], "U32", ((n_out + 31) // 32,), tname)

            elif kind == "int8row":
                if len(shape) != 2:
                    raise Fitq2FormatError(f"int8row tensor {tname!r} shape={shape} must be 2D [R, d]")
                if set(parts.keys()) != {"scale", "u8"}:
                    raise Fitq2FormatError(f"int8row tensor {tname!r} parts {sorted(parts.keys())} != ['scale', 'u8']")
                self._check_part_entry(shard, parts["scale"], "F16", (shape[0],), tname)
                self._check_part_entry(shard, parts["u8"], "U8", (shape[0], shape[1]), tname)

            elif kind == "packedrow":
                spec = get_fq2_code(rec["code"])
                code_hist[spec.name] = code_hist.get(spec.name, 0) + 1
                _ = unit_f32_hex_be(rec["unit"])
                if len(shape) != 2:
                    raise Fitq2FormatError(f"packedrow tensor {tname!r} shape={shape} must be 2D [R, d]")
                rw = packedrow_words(spec, shape[1])
                if set(parts.keys()) != {"scale", "streams"}:
                    raise Fitq2FormatError(f"packedrow tensor {tname!r} parts {sorted(parts.keys())} != ['scale', 'streams']")
                self._check_part_entry(shard, parts["scale"], "F16", (shape[0],), tname)
                self._check_part_entry(shard, parts["streams"], "U32", (shape[0], rw), tname)

            elif kind == "exact":
                dt = rec["dtype"]
                if dt not in EXACT_DTYPES:
                    raise Fitq2FormatError(f"exact tensor {tname!r} unsupported dtype={dt!r}")
                if set(parts.keys()) != {"data"}:
                    raise Fitq2FormatError(f"exact tensor {tname!r} parts {sorted(parts.keys())} != ['data']")
                self._check_part_entry(shard, parts["data"], dt, tuple(shape), tname)

            elif kind == "signs":
                if set(parts.keys()) != {"bits"}:
                    raise Fitq2FormatError(f"signs tensor {tname!r} parts {sorted(parts.keys())} != ['bits']")
                self._check_part_entry(shard, parts["bits"], "U32", ((rec["n"] + 31) // 32,), tname)

            if verify_all_tensors:
                self._verify_tensor_payload(tname, rec, shard, tensor_sha256[tname])

        # 9. Verify model.safetensors.index.json if present (required when len(shards) > 1)
        idx_path = self.root / "model.safetensors.index.json"
        if len(shard_objs) > 1 and not idx_path.is_file():
            raise Fitq2FormatError("Multi-shard FITQ 2.0 checkpoint missing model.safetensors.index.json")
        if idx_path.is_file():
            try:
                idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise Fitq2FormatError(f"Malformed model.safetensors.index.json: {exc}") from None
            wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if not isinstance(wmap, dict):
                raise Fitq2FormatError("model.safetensors.index.json missing weight_map object")
            if wmap != expected_weight_map:
                raise Fitq2FormatError(
                    f"model.safetensors.index.json weight_map mismatch "
                    f"(index={len(wmap)} entries, manifest={len(expected_weight_map)} entries)"
                )

        self.summary = {
            "passed": True,
            "checkpoint_dir": str(self.root),
            "version": m["version"],
            "snapshot": snapshot,
            "tile_order": m["tile_order"],
            "a8_block_size": self.a8_block_size,
            "shards": len(shard_objs),
            "total_shard_bytes": total_shard_bytes,
            "tensor_count": len(tensors),
            "kind_hist": dict(sorted(kind_hist.items())),
            "code_hist": dict(sorted(code_hist.items())),
            "signature": sig,
            "weights_sha256": weights_sha256,
        }

    @staticmethod
    def _validate_partial_marker(val: Any) -> None:
        if not isinstance(val, dict):
            raise Fitq2FormatError(f"Malformed meta.partial={val!r} (expected null or object)")
        layers = val.get("layers")
        if (
            not isinstance(layers, list)
            or not all(_is_strict_int(x) and x >= 0 for x in layers)
            or len(set(layers)) != len(layers)
            or layers != sorted(layers)
        ):
            raise Fitq2FormatError(f"Malformed meta.partial.layers={layers!r}")
        if "ends" in val and not isinstance(val["ends"], bool):
            raise Fitq2FormatError(f"Malformed meta.partial.ends={val['ends']!r}")
        extra = set(val.keys()) - {"layers", "ends"}
        if extra:
            raise Fitq2FormatError(f"Unexpected keys in meta.partial: {sorted(extra)}")

    @staticmethod
    def _check_part_entry(
        shard: PureSafetensorsShard,
        st_name: str,
        exp_dtype: str,
        exp_shape: Tuple[int, ...],
        tensor_name: str,
    ) -> SafetensorEntry:
        ent = shard.entries.get(st_name)
        if ent is None:
            raise Fitq2FormatError(f"Tensor {tensor_name!r} part {st_name!r} missing in shard {shard.path.name}")
        if ent.dtype != exp_dtype or ent.shape != exp_shape:
            raise Fitq2FormatError(
                f"Tensor {tensor_name!r} part {st_name!r} mismatch: "
                f"got ({ent.dtype}, {ent.shape}) != expected ({exp_dtype}, {exp_shape})"
            )
        return ent

    @staticmethod
    def _check_sign_unused_bits(raw_u32_bytes: bytes, n_bits: int, label: str) -> None:
        rem = n_bits & 31
        if rem != 0:
            arr = np.frombuffer(raw_u32_bytes, dtype="<u4")
            hi_mask = np.uint32((~((1 << rem) - 1)) & 0xFFFFFFFF)
            if (arr[-1] & hi_mask) != 0:
                raise Fitq2FormatError(f"Unused high bits non-zero in sign vector {label!r} (n={n_bits})")

    def _verify_tensor_payload(
        self,
        tname: str,
        rec: Mapping[str, Any],
        shard: PureSafetensorsShard,
        expected_sha256: str,
    ) -> None:
        parts = rec["parts"]
        h = hashlib.sha256()
        part_bytes: Dict[str, bytes] = {}
        for pname in sorted(parts.keys()):
            raw = shard.read_bytes(parts[pname])
            part_bytes[pname] = raw
            h.update(raw)
        got_sha = h.hexdigest()
        if got_sha != expected_sha256:
            raise Fitq2FormatError(
                f"Tensor {tname!r} SHA-256 mismatch: computed={got_sha} expected={expected_sha256}"
            )

        kind = rec["kind"]
        if kind in ("packed", "plain8"):
            s_row = np.frombuffer(part_bytes["s_row"], dtype="<f4")
            if not np.all(np.isfinite(s_row)) or np.any(np.abs(s_row) < FP32_MIN_NORMAL):
                raise Fitq2FormatError(
                    f"Tensor {tname!r} FP32 s_row contains NaN, Inf, zero, or subnormal (< 2^-126)"
                )
            if "out_signs" in part_bytes:
                self._check_sign_unused_bits(part_bytes["out_signs"], int(rec["shape"][0]), f"{tname}.out_signs")
        elif kind == "int8row":
            sc = np.frombuffer(part_bytes["scale"], dtype="<f2")
            if not np.all(np.isfinite(sc)) or np.any(sc == 0):
                raise Fitq2FormatError(f"int8row tensor {tname!r} FP16 scale contains NaN, Inf, or zero")
        elif kind == "packedrow":
            sc = np.frombuffer(part_bytes["scale"], dtype="<f2")
            if not np.all(np.isfinite(sc)) or np.any(sc == 0):
                raise Fitq2FormatError(f"packedrow tensor {tname!r} FP16 scale contains NaN, Inf, or zero")
            spec = get_fq2_code(rec["code"])
            d_w = int(rec["shape"][1])
            rem = d_w % 256
            if rem > 0:
                rw = packedrow_words(spec, d_w)
                st_arr = np.frombuffer(part_bytes["streams"], dtype="<u4").reshape(int(rec["shape"][0]), rw)
                tail_start = (d_w // 256) * spec.W
                validate_ring_pad_bits(spec, st_arr[:, tail_start:], rem)
        elif kind == "signs":
            self._check_sign_unused_bits(part_bytes["bits"], int(rec["n"]), tname)
        elif kind == "exact" and rec["dtype"] == "BOOL":
            b_arr = np.frombuffer(part_bytes["data"], dtype=np.uint8)
            if np.any(b_arr > 1):
                raise Fitq2FormatError(f"exact BOOL tensor {tname!r} contains byte outside {{0, 1}}")

    # -------------------------------------------------------------------------
    # Tensor Data Accessors
    # -------------------------------------------------------------------------

    def read_part_bytes(self, tensor_name: str, part_name: str) -> bytes:
        rec = self.tensors[tensor_name]
        shard = self.shards[rec.get("shard", 0)]
        return shard.read_bytes(rec["parts"][part_name])

    def read_part_numpy(self, tensor_name: str, part_name: str) -> np.ndarray:
        rec = self.tensors[tensor_name]
        shard = self.shards[rec.get("shard", 0)]
        return shard.read_numpy(rec["parts"][part_name])

    def read_packed_parts(
        self, tensor_name: str
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any]]:
        """Read a `packed` tensor's `(streams_kmajor[K/16,N/16,W] u32, s_row[N] f32, in_signs_u32|None, out_signs_u32|None, rec)`."""
        rec = self.tensors[tensor_name]
        if rec["kind"] != "packed":
            raise Fitq2FormatError(f"Tensor {tensor_name!r} is kind={rec['kind']!r}, expected 'packed'")
        streams = self.read_part_numpy(tensor_name, "streams")
        s_row = self.read_part_numpy(tensor_name, "s_row")
        in_signs = self.read_part_numpy(rec["sign_in"], "bits") if rec["sign_in"] is not None else None
        out_signs = self.read_part_numpy(tensor_name, "out_signs") if "out_signs" in rec["parts"] else None
        return streams, s_row, in_signs, out_signs, rec


# =============================================================================
# 6. Pure-Python + NumPy FITQ 2.0 Container v2 Writer (Single & Multi-Shard)
# =============================================================================

def _align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _write_safetensors_shard_v2(
    path: Path,
    tensors_in: Sequence[Tuple[str, str, Tuple[int, ...], bytes]],
    *,
    snapshot: str = "2.0",
) -> Tuple[int, int, str]:
    """Write one FORMAT.md §1.1 & §7 compliant `.safetensors` shard.

    Enforces:
      - `(8 + header_len) % 256 == 0`
      - 256-byte alignment for every quantized tensor (`streams`, `q`, `s_row`, `scales`) and every tensor >= 256 B
      - Exact `16 KiB` (`16,384`-byte) total file size via zero-filled `__fitq_shard_pad` `U8` tensor if needed.

    Returns `(file_bytes, data_offset, sha256_hex)`.
    """
    quant_suffixes = (".streams", ".q", ".s_row", ".scales")
    aligned_mult256: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    aligned_other: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    tiny_tail: List[Tuple[str, str, Tuple[int, ...], bytes]] = []

    for item in tensors_in:
        tname, _dt, _sh, raw = item
        needs_256 = len(raw) >= FITQ2_ALIGN_TENSOR or tname.endswith(quant_suffixes)
        if needs_256 and (len(raw) % FITQ2_ALIGN_TENSOR) == 0:
            aligned_mult256.append(item)
        elif needs_256:
            aligned_other.append(item)
        else:
            tiny_tail.append(item)

    ordered: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
    cur = 0
    pad_idx = 0
    for item in aligned_mult256 + aligned_other:
        tname, dt, sh, raw = item
        rem = cur % FITQ2_ALIGN_TENSOR
        if rem != 0:
            pad_len = FITQ2_ALIGN_TENSOR - rem
            ordered.append((f"__fitq_pad_{pad_idx}", "U8", (pad_len,), b"\x00" * pad_len))
            pad_idx += 1
            cur += pad_len
        ordered.append(item)
        cur += len(raw)
    for item in tiny_tail:
        ordered.append(item)
        cur += len(item[3])

    meta_dict = {
        "format": "fitq",
        "version": snapshot,
        "tile_order": FITQ2_TILE_ORDER,
        "manifest": "fitq_manifest.json",
    }

    def _build_header(items: Sequence[Tuple[str, str, Tuple[int, ...], bytes]]) -> Tuple[bytes, int]:
        hdr: Dict[str, Any] = {"__metadata__": meta_dict}
        pos = 0
        for tn, dt, sh, rb in items:
            hdr[tn] = {"dtype": dt, "shape": list(sh), "data_offsets": [pos, pos + len(rb)]}
            pos += len(rb)
        raw_h = json.dumps(hdr, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
        # Space-pad header so (8 + len(hdr_padded)) % 256 == 0
        rem_h = (8 + len(raw_h)) % FITQ2_ALIGN_TENSOR
        if rem_h != 0:
            raw_h += b" " * (FITQ2_ALIGN_TENSOR - rem_h)
        return raw_h, pos

    # Iteratively compute `__fitq_shard_pad` length so total file size is exact 16 KiB multiple
    hdr_bytes, payload_len = _build_header(ordered)
    total_no_pad = 8 + len(hdr_bytes) + payload_len
    if (total_no_pad % FITQ2_ALIGN_SHARD) != 0:
        # Account for header growth when adding `__fitq_shard_pad`
        pad_guess = FITQ2_ALIGN_SHARD - (total_no_pad % FITQ2_ALIGN_SHARD)
        for _ in range(4):
            cand = ordered + [("__fitq_shard_pad", "U8", (pad_guess,), b"\x00" * pad_guess)]
            hdr_c, pay_c = _build_header(cand)
            tot_c = 8 + len(hdr_c) + pay_c
            rem_s = tot_c % FITQ2_ALIGN_SHARD
            if rem_s == 0:
                ordered = cand
                hdr_bytes = hdr_c
                payload_len = pay_c
                break
            pad_guess = (pad_guess + FITQ2_ALIGN_SHARD - rem_s) % FITQ2_ALIGN_SHARD
            if pad_guess == 0:
                pad_guess = FITQ2_ALIGN_SHARD
        else:
            raise Fitq2FormatError("Failed to converge 16 KiB shard padding")

    data_offset = 8 + len(hdr_bytes)
    total_size = data_offset + payload_len
    assert (data_offset % FITQ2_ALIGN_TENSOR) == 0
    assert (total_size % FITQ2_ALIGN_SHARD) == 0

    h = hashlib.sha256()
    len_prefix = struct.pack("<Q", len(hdr_bytes))
    with path.open("wb") as f:
        f.write(len_prefix); h.update(len_prefix)
        f.write(hdr_bytes); h.update(hdr_bytes)
        for _tn, _dt, _sh, rb in ordered:
            f.write(rb); h.update(rb)

    return total_size, data_offset, h.hexdigest()


def write_fitq2_checkpoint(
    out_dir: Path | str,
    records: Sequence[Dict[str, Any]],
    *,
    names: Optional[Mapping[str, str]] = None,
    snapshot: str = "2.0",
    a8_block_size: Optional[int] = 128,
    max_shard_bytes: int = 0,
    extra_config: Optional[Mapping[str, Any]] = None,
    source_files: Optional[Mapping[str, bytes]] = None,
) -> Dict[str, Any]:
    """Write a complete, spec-compliant FITQ 2.0 Container v2 checkpoint (pure Python + NumPy).

    Each item in `records` is a dict with:
      - `"name"`: logical tensor name
      - `"record"`: v2 manifest record dict (WITHOUT `"shard"` or `"parts"`; auto-populated)
      - `"part_blobs"`: dict mapping logical `part_name -> (safetensors_name, dtype, shape, raw_bytes)`
    """
    out = Path(out_dir)
    if (out / "fitq_manifest.json").exists():
        raise Fitq2FormatError(f"Refusing to overwrite existing FITQ 2.0 checkpoint in place: {out}")
    out.mkdir(parents=True, exist_ok=True)

    meta_names = dict(names or {
        "embedding": "model.language_model.embed_tokens.weight",
        "experts": "model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}.weight",
        "head": "lm_head.weight",
        "layers": "model.language_model.layers",
    })

    # Partition logical records across 1 or more shards (each tensor's parts stay on one shard)
    shard_buckets: List[List[Dict[str, Any]]] = [[]]
    cur_bucket_bytes = 0
    for item in records:
        rec_bytes = sum(len(pb[3]) for pb in item["part_blobs"].values())
        if max_shard_bytes > 0 and shard_buckets[-1] and (cur_bucket_bytes + rec_bytes > max_shard_bytes):
            shard_buckets.append([])
            cur_bucket_bytes = 0
        shard_buckets[-1].append(item)
        cur_bucket_bytes += rec_bytes

    n_shards = len(shard_buckets)
    shards_meta: List[Dict[str, Any]] = []
    manifest_tensors: Dict[str, Dict[str, Any]] = {}
    tensor_sha256: Dict[str, str] = {}
    weight_map: Dict[str, str] = {}

    for si, bucket in enumerate(shard_buckets):
        shard_file = "model.safetensors" if n_shards == 1 else f"model-{si + 1:05d}-of-{n_shards:05d}.safetensors"
        st_items: List[Tuple[str, str, Tuple[int, ...], bytes]] = []
        for item in bucket:
            tname = item["name"]
            rec_copy = dict(item["record"])
            part_blobs: Dict[str, Tuple[str, str, Tuple[int, ...], bytes]] = item["part_blobs"]
            parts_map: Dict[str, str] = {}
            h = hashlib.sha256()
            for pname in sorted(part_blobs.keys()):
                stn, dt, sh, raw = part_blobs[pname]
                parts_map[pname] = stn
                weight_map[stn] = shard_file
                st_items.append((stn, dt, tuple(sh), raw))
                h.update(raw)
            rec_copy["parts"] = parts_map
            rec_copy["shard"] = si
            manifest_tensors[tname] = rec_copy
            tensor_sha256[tname] = h.hexdigest()

        s_bytes, s_doff, s_sha = _write_safetensors_shard_v2(
            out / shard_file, st_items, snapshot=snapshot
        )
        shards_meta.append({
            "bytes": s_bytes,
            "data_offset": s_doff,
            "file": shard_file,
            "sha256": s_sha,
        })

    # Write model.safetensors.index.json
    index_obj = {
        "metadata": {"total_size": sum(s["bytes"] for s in shards_meta)},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # Write optional source_files & config.json
    sf_meta: Dict[str, Dict[str, Any]] = {}
    cfg_obj = dict(extra_config or {"model_type": "qwen4_moe"})
    cfg_obj["quantization_config"] = {
        "quant_method": "fitq",
        "version": snapshot,
        "tile_order": FITQ2_TILE_ORDER,
        "manifest": "fitq_manifest.json",
    }
    cfg_bytes = (json.dumps(cfg_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out / "config.json").write_bytes(cfg_bytes)
    sf_meta["config.json"] = {"bytes": len(cfg_bytes), "sha256": hashlib.sha256(cfg_bytes).hexdigest()}

    for sf_name, sf_bytes in (source_files or {}).items():
        (out / sf_name).write_bytes(sf_bytes)
        sf_meta[sf_name] = {"bytes": len(sf_bytes), "sha256": hashlib.sha256(sf_bytes).hexdigest()}

    w_sha = logical_weights_sha256(tensor_sha256, manifest_tensors)
    meta_obj: Dict[str, Any] = {
        "a8_block_size": a8_block_size,
        "names": meta_names,
        "partial": None,
        "shards": shards_meta,
        "signature": "0" * 64,
        "snapshot": snapshot,
        "source_files": sf_meta,
        "tensor_sha256": tensor_sha256,
        "weights_sha256": w_sha,
    }
    manifest_obj = {
        "format": FITQ2_FORMAT_TAG,
        "meta": meta_obj,
        "tensors": manifest_tensors,
        "tile_order": FITQ2_TILE_ORDER,
        "version": FITQ2_VERSION,
    }
    signed_bytes = serialize_signed_manifest(manifest_obj)
    (out / "fitq_manifest.json").write_bytes(signed_bytes)
    m_sha = hashlib.sha256(signed_bytes).hexdigest()
    (out / "fitq_manifest.json.sha256").write_text(f"{m_sha}  fitq_manifest.json\n", encoding="utf-8", newline="\n")

    return {
        "out_dir": str(out),
        "shards": len(shards_meta),
        "weights_sha256": w_sha,
        "manifest_sha256": m_sha,
    }


# =============================================================================
# 7. CLI Entrypoint (`--verify`, `--self-test`)
# =============================================================================

def run_self_test() -> Dict[str, Any]:
    """Run normative FORMAT.md §1.2 weights_sha256 vector & synthetic single/multi-shard self-test."""
    vec_res = verify_normative_weights_sha256_vector()
    rng = np.random.default_rng(20261225)
    with tempfile.TemporaryDirectory(prefix="fitq2_reader_st_") as td:
        tdp = Path(td)
        spec = FQ2_CODES["fq1p5"]
        n_out, k_in = 32, 16
        streams = rng.integers(0, 1 << 32, size=(k_in // 16, n_out // 16, spec.W), dtype=np.uint64).astype("<u4")
        s_row = np.linspace(0.05, 0.25, n_out, dtype="<f4")
        sig_bits = np.array([0x0000A55A], dtype="<u4")  # 16 valid bits, upper 16 bits zero!
        recs = [
            {
                "name": "L0.in.k",
                "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [k_in], "block": 16, "n": k_in},
                "part_blobs": {"bits": ("L0.in.k.signs", "U32", (1,), sig_bits.tobytes())},
            },
            {
                "name": "model.language_model.layers.0.self_attn.k_proj.weight",
                "record": {
                    "kind": "packed",
                    "layer": 0,
                    "role": "attn",
                    "shape": [n_out, k_in],
                    "code": "fq1p5",
                    "effort": "1x",
                    "rot_in": 16,
                    "rot_out": 1,
                    "sign_in": "L0.in.k",
                    "tile_order": "input_major",
                    "unit": spec.default_unit_f32,
                },
                "part_blobs": {
                    "streams": ("model.language_model.layers.0.self_attn.k_proj.weight.streams", "U32", streams.shape, streams.tobytes()),
                    "s_row": ("model.language_model.layers.0.self_attn.k_proj.weight.s_row", "F32", s_row.shape, s_row.tobytes()),
                },
            },
        ]
        d1, d2 = tdp / "single", tdp / "multi"
        w1 = write_fitq2_checkpoint(d1, recs, max_shard_bytes=0)
        w2 = write_fitq2_checkpoint(d2, recs, max_shard_bytes=32)
        if w1["weights_sha256"] != w2["weights_sha256"]:
            raise Fitq2FormatError("weights_sha256 diverged between single and multi-shard checkpoints")
        r1 = Fitq2CheckpointReader(d1)
        r2 = Fitq2CheckpointReader(d2)
        assert r1.summary["shards"] == 1 and r2.summary["shards"] == 2
        assert r1.summary["weights_sha256"] == r2.summary["weights_sha256"]
    return {
        "passed": True,
        "normative_vector": vec_res,
        "single_shard_weights_sha256": w1["weights_sha256"],
        "multi_shard_count": r2.summary["shards"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Independent zero-PyTorch FITQ 2.0 Container v2 reader & cryptographic verifier (FORMAT.md §1-§4)."
    )
    ap.add_argument("checkpoint", nargs="?", type=Path, default=None, help="Path to FITQ 2.0 checkpoint directory or fitq_manifest.json")
    ap.add_argument("--self-test", action="store_true", help="Run normative FORMAT.md §1.2 weights_sha256 & container self-test")
    ap.add_argument("--allow-partial", action="store_true", help="Allow non-null meta.partial checkpoints")
    ap.add_argument("--allow-trim", action="store_true", help="Allow non-null meta.trim checkpoints")
    ap.add_argument("--skip-shard-sha256", action="store_true", help="Skip whole-shard SHA-256 (still checks per-tensor SHA-256)")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON summary")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if args.checkpoint is None:
        build_parser().print_help()
        return 2
    reader = Fitq2CheckpointReader(
        args.checkpoint,
        allow_partial=args.allow_partial,
        allow_trim=args.allow_trim,
        verify_all_tensors=True,
        verify_shard_sha256=not args.skip_shard_sha256,
    )
    print(json.dumps(reader.summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
