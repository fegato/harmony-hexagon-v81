#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""pack_v7_fitq2_q4rm.py — Harmony V7 FITQ 2.0 Sharded `safetensors` -> `.q4rm` Packer & Verifier.

Zero-PyTorch-required (pure Python + NumPy) importer that verifies a FITQ 2.0 Container v2
sharded `safetensors` checkpoint (`fitq2_manifest_reader.py`), transposes `input_major`
`[K/16, N/16, W]` streams into Harmony HVX-lockstep `TILE32` (`Q4_LAYOUT_HVX_FITQ2_32 = 10`)
self-contained 128B `"FTQ2"` matrix blobs with unconditional FP32 `s_row` and block-128 `A8`
metadata, enforces up to `--max-expert-codes 3` per MoE layer, and enforces Harmony's hard
`<= 12,168,454,144 B` (100%-RAM on 16 GB phones) `.q4rm` container ceiling.

Binary ABI matches `include/q4_format.h` & `hw_quant/v4/fitq2_ref.h` 1:1:
  - `q4_qtype_t`: `Q4_QT_HVX_FITQ2_FQ0P5 = 80` .. `FQ6 = 94`, `PLAIN8 = 95` (`code_id = qt - 80`)
  - `q4_layout_mode_t`: `Q4_LAYOUT_HVX_FITQ2_32 = 10` (leaves FITQ 1.0 `FTQ1` / layout `7` untouched)
  - 128-byte `q4_fitq2_mat_hdr_t` (`"FTQ2"`, `<IHHHHHHIIffIIIIII72s`):
      @0  u32 magic = 0x32515446 ("FTQ2" LE)
      @4  u16 version = 2
      @6  u16 code_id (0..14 = fq0p5..fq6, 15 = plain8)
      @8  u16 flags (bit0=IN_SIGNS, bit1=OUT_SIGNS, bit2=SROW_FP32, bit3=TILE_INMAJOR, bit4=SIGNED_I8)
      @10 u16 a8_block_size (128 default; 0 = whole-token/A16; or power-of-2 >= 16)
      @12 u16 rot_in, @14 u16 rot_out
      @16 u32 n_rows, @20 u32 n_cols
      @24 f32 unit_f32, @28 f32 centre_f32
      @32 u32 tile_words (W: 4..48; 64 for plain8)
      @36 u32 tiles_off, @40 u32 srow_off, @44 u32 insign_off, @48 u32 outsign_off
      @52 u32 total_bytes, @56..127 u8 reserved[72]

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from fitq2_manifest_reader import (  # noqa: E402
    ALL_15_FQ2_CODES,
    FP32_MIN_NORMAL,
    FQ2_CODES,
    FQ2_CODE_BY_ID,
    Fitq2CheckpointReader,
    Fitq2FormatError,
    NORMATIVE_WEIGHTS_SHA256_V2,
    decode_ring_u8,
    get_fq2_code,
    verify_normative_weights_sha256_vector,
    write_fitq2_checkpoint,
)

# =============================================================================
# 1. Canonical Harmony `.q4rm` & FITQ 2.0 (`FTQ2`) Binary ABI Constants
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096

# Hard 16 GB phone 100%-RAM container ceiling (must NEVER be exceeded!)
V7_MAX_Q4RM_BYTES = 12_168_454_144

Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6
Q4_EFLAG_FWHT_GATE_UP = 1 << 4
Q4_EFLAG_FWHT_DOWN = 1 << 5
Q4_EFLAG_FWHT_SIGNS = 1 << 6
Q4_EFLAG_IS_MTP_EXPERT = 1 << 7
Q4_EFLAG_PIN_HINT = 1 << 8

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42
Q4_QT_HVX_P12_BF16 = 64

# Frozen additive FITQ 2.0 qtype IDs (80..95; contiguous code_id = qt - 80)
Q4_QT_HVX_FITQ2_BASE = 80
Q4_QT_HVX_FITQ2_FQ0P5 = 80
Q4_QT_HVX_FITQ2_FQ0P75 = 81
Q4_QT_HVX_FITQ2_FQ1 = 82
Q4_QT_HVX_FITQ2_FQ1P25 = 83
Q4_QT_HVX_FITQ2_FQ1P5 = 84
Q4_QT_HVX_FITQ2_FQ1P75 = 85
Q4_QT_HVX_FITQ2_FQ2 = 86
Q4_QT_HVX_FITQ2_FQ2P5 = 87
Q4_QT_HVX_FITQ2_FQ3 = 88
Q4_QT_HVX_FITQ2_FQ3P5 = 89
Q4_QT_HVX_FITQ2_FQ4 = 90
Q4_QT_HVX_FITQ2_FQ4P5 = 91
Q4_QT_HVX_FITQ2_FQ5 = 92
Q4_QT_HVX_FITQ2_FQ5P5 = 93
Q4_QT_HVX_FITQ2_FQ6 = 94
Q4_QT_HVX_FITQ2_PLAIN8 = 95

Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_LAYOUT_HVX_P12 = 8
Q4_LAYOUT_HVX_FITQ2_32 = 10  # Distinct fail-closed FITQ 2.0 layout mode

Q4_TID_FFN_GATE_INP = 70

# 128-byte self-contained FTQ2 header
Q4_FITQ2_MAT_MAGIC = 0x32515446  # "FTQ2" little-endian
Q4_FITQ2_MAT_VERSION = 2
Q4_FITQ2_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ2_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ2_FLAG_SROW_FP32 = 1 << 2
Q4_FITQ2_FLAG_TILE_INMAJOR = 1 << 3
Q4_FITQ2_FLAG_SIGNED_I8 = 1 << 4
Q4_FITQ2_PLAIN8_CODE_ID = 15
Q4_FITQ2_PLAIN8_TILE_WORDS = 64

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_AUDIT_FMT = "<6Iff"
_FTQ2_HDR_FMT = "<IHHHHHHIIffIIIIII72s"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_AUDIT_FMT) == 32
assert struct.calcsize(_FTQ2_HDR_FMT) == 128

FITQ2_CODE_TO_QT: Dict[str, int] = {name: Q4_QT_HVX_FITQ2_BASE + FQ2_CODES[name].code_id for name in ALL_15_FQ2_CODES}
FITQ2_CODE_TO_QT["plain8"] = Q4_QT_HVX_FITQ2_PLAIN8
FITQ2_QT_TO_NAME: Dict[int, str] = {v: k for k, v in FITQ2_CODE_TO_QT.items()}

IMMUTABLE_DIRS = (
    (HW_QUANT_DIR / "out").resolve(),
    (HW_QUANT_DIR / "out_v2").resolve(),
    (HW_QUANT_DIR / "out_v3").resolve(),
    (HW_QUANT_DIR / "v3").resolve(),
)

# Regexes matching Qwen4 / standard HF MoE routed expert tensor names
_EXPERT_SEP_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)(?:\.weight)?$"
)
_EXPERT_FUSED_GU_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_up_proj(?:\.weight)?$"
)
_ROUTER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate\.weight$")


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def _check_not_immutable(out_path: Path) -> None:
    res = out_path.resolve()
    for prot in IMMUTABLE_DIRS:
        if res.parent == prot or prot in res.parents:
            raise RuntimeError(f"Refusing to write inside immutable directory {prot}: {res}")


def recompute_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    crc = zlib.crc32(hdr[:Q4_HEADER_BYTES]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 24, crc)
    return crc


def copy_range(src, dst, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> None:
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        buf = src.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF copying {nbytes} B from offset {offset} ({rem} B left)")
        dst.write(buf)
        rem -= len(buf)


def crc32_file(path: Path, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> int:
    crc = 0
    with path.open("rb") as f:
        f.seek(offset)
        rem = nbytes
        while rem > 0:
            buf = f.read(min(chunk, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF computing CRC32 of {path}")
            crc = zlib.crc32(buf, crc)
            rem -= len(buf)
    return crc & 0xFFFFFFFF


# =============================================================================
# 2. FTQ2 Layout, `input_major` -> HVX `TILE32` Transpose & FP32 Scale Audit
# =============================================================================

def ftq2_matrix_layout(
    n_rows: int,
    n_cols: int,
    code_name: str,
    has_in: bool,
    has_out: bool,
) -> Tuple[int, int, int, int, int]:
    """Return exact 128B-aligned `(tiles_off, srow_off, insign_off, outsign_off, total_bytes)`."""
    if n_rows <= 0 or (n_rows % 16) != 0:
        raise Fitq2FormatError(f"FTQ2 n_rows={n_rows} must be a positive multiple of 16")
    if n_cols <= 0 or (n_cols % 16) != 0:
        raise Fitq2FormatError(f"FTQ2 n_cols={n_cols} must be a positive multiple of 16")

    tiles_off = 128
    if code_name == "plain8":
        tiles_bytes = n_rows * n_cols
    else:
        spec = get_fq2_code(code_name)
        r_bands = (n_rows + 511) // 512
        kt = n_cols // 16
        tiles_bytes = r_bands * kt * spec.W * 32 * 4

    srow_off = align_up(tiles_off + tiles_bytes, Q4_ALIGN_VEC)
    cur = srow_off + n_rows * 4  # unconditional FP32 s_row

    if has_in:
        insign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = insign_off + 4 * ((n_cols + 31) // 32)
    else:
        insign_off = 0

    if has_out:
        outsign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = outsign_off + 4 * ((n_rows + 31) // 32)
    else:
        outsign_off = 0

    return tiles_off, srow_off, insign_off, outsign_off, align_up(cur, Q4_ALIGN_VEC)


def transpose_input_major_to_fitq2_tile32(
    streams_kmajor: np.ndarray,
    *,
    tile_inmajor: bool = False,
) -> np.ndarray:
    """Transpose FITQ 2.0 `input_major` `[K/16, N/16, W]` u32 into Harmony HVX-lockstep `TILE32`.

    - Default (`tile_inmajor=False`, matching FTQ1): `[r_bands, K/16, W, 32]` `<u4`
    - Optional (`tile_inmajor=True`): `[K/16, r_bands, W, 32]` `<u4`
    where `r_bands = ceil((N/16) / 32) = (N + 511) // 512`, zero-padding trailing lanes if `(N/16) % 32 != 0`.
    """
    arr = np.asarray(streams_kmajor, dtype=np.uint32)
    if arr.ndim != 3:
        raise Fitq2FormatError(f"Expected 3D input_major [K/16, N/16, W], got {arr.shape}")
    kt, nt_r, w_c = arr.shape
    r_bands = (nt_r + 31) // 32
    padded_nt_r = r_bands * 32
    if padded_nt_r != nt_r:
        padded = np.zeros((kt, padded_nt_r, w_c), dtype=np.uint32)
        padded[:, :nt_r, :] = arr
    else:
        padded = arr
    shaped = padded.reshape(kt, r_bands, 32, w_c)
    if tile_inmajor:
        t32 = shaped.transpose(0, 1, 3, 2)  # [kt, r_bands, W, 32]
    else:
        t32 = shaped.transpose(1, 0, 3, 2)  # [r_bands, kt, W, 32]
    return np.ascontiguousarray(t32, dtype="<u4")


def untranspose_fitq2_tile32_to_input_major(
    tile32_u32: np.ndarray,
    n_rows: int,
    n_cols: int,
    tile_words: int,
    *,
    tile_inmajor: bool = False,
) -> np.ndarray:
    """Inverse of `transpose_input_major_to_fitq2_tile32`: recover exact `[K/16, N/16, W]` `<u4`."""
    r_bands = (n_rows + 511) // 512
    kt = n_cols // 16
    nt_r = n_rows // 16
    raw = np.asarray(tile32_u32, dtype="<u4")
    if tile_inmajor:
        shaped = raw.reshape(kt, r_bands, tile_words, 32).transpose(0, 1, 3, 2)
    else:
        shaped = raw.reshape(r_bands, kt, tile_words, 32).transpose(1, 0, 3, 2)
    return np.ascontiguousarray(shaped.reshape(kt, r_bands * 32, tile_words)[:, :nt_r, :], dtype="<u4")


def audit_srow_f32(s_row_f32: np.ndarray) -> Tuple[int, int, int, int, int, float, float]:
    """Validate unconditional FP32 normal finite `s_row` (`|s| >= 2^-126`) and return audit tuple."""
    s = np.asarray(s_row_f32, dtype="<f4").ravel()
    nan_c = int(np.sum(np.isnan(s)))
    inf_c = int(np.sum(np.isinf(s)))
    zero_c = int(np.sum(s == 0.0))
    abs_s = np.abs(s)
    sub_c = int(np.sum((abs_s > 0.0) & (abs_s < FP32_MIN_NORMAL)))
    if nan_c or inf_c or zero_c or sub_c:
        raise Fitq2FormatError(
            f"FITQ 2.0 FP32 s_row failed normal-finite check: nan={nan_c}, inf={inf_c}, zero={zero_c}, subnormal={sub_c}"
        )
    mn = float(abs_s.min()) if abs_s.size > 0 else float("inf")
    mx = float(abs_s.max()) if abs_s.size > 0 else 0.0
    return nan_c, inf_c, 0, sub_c, zero_c, mn, mx


def pack_sign_words_u32(arr: np.ndarray, expected_len: int) -> bytes:
    """Normalize FITQ 2.0 `U32[ceil(n/32)]` (or `uint8[n/8]` or `±1[n]`) -> LE `<u4` bytes with zero high pad bits."""
    n_words = (expected_len + 31) // 32
    a = np.asarray(arr)
    if a.dtype == np.uint32 and a.size == n_words:
        words = np.ascontiguousarray(a.ravel(), dtype="<u4")
    elif a.dtype == np.uint8 and a.size == expected_len // 8 and (expected_len % 32) == 0:
        words = np.ascontiguousarray(np.frombuffer(a.ravel().tobytes(), dtype="<u4"), dtype="<u4")
    elif a.size == expected_len:
        bits = (a.ravel().astype(np.float32) < 0.0).astype(np.uint8)
        pad_bits = n_words * 32 - expected_len
        if pad_bits > 0:
            bits = np.concatenate([bits, np.zeros(pad_bits, dtype=np.uint8)])
        packed_u8 = np.packbits(bits, bitorder="little")
        words = np.ascontiguousarray(np.frombuffer(packed_u8.tobytes(), dtype="<u4"), dtype="<u4")
    else:
        raise Fitq2FormatError(f"Unsupported sign array shape={a.shape} dtype={a.dtype} for len={expected_len}")

    rem = expected_len & 31
    if rem != 0:
        hi_mask = np.uint32((~((1 << rem) - 1)) & 0xFFFFFFFF)
        if (words[-1] & hi_mask) != 0:
            raise Fitq2FormatError(f"Non-zero unused high bits in sign vector (len={expected_len})")
    return words.tobytes()


def build_ftq2_blob(
    *,
    code_name: str,
    streams_or_u8: np.ndarray,
    s_row_f32: np.ndarray,
    n_rows: int,
    n_cols: int,
    unit_f32: float,
    rot_in: int,
    rot_out: int,
    a8_block_size: Optional[int] = 128,
    in_signs: Optional[np.ndarray] = None,
    out_signs: Optional[np.ndarray] = None,
    tile_inmajor: bool = False,
) -> Tuple[bytes, int, Tuple[int, int, int, int, int, float, float]]:
    """Build a self-contained 128B-aligned `"FTQ2"` matrix blob matching `q4_fitq2_mat_hdr_t`.

    Returns `(blob_bytes, qtype_id, s_row_audit_tuple)`.
    """
    sr = np.ascontiguousarray(np.asarray(s_row_f32, dtype="<f4").ravel())
    if sr.size != n_rows:
        raise Fitq2FormatError(f"FTQ2 s_row len={sr.size} != n_rows={n_rows}")
    aud = audit_srow_f32(sr)

    in_b = pack_sign_words_u32(in_signs, n_cols) if in_signs is not None else None
    out_b = pack_sign_words_u32(out_signs, n_rows) if out_signs is not None else None
    if rot_in > 1 and in_b is None:
        raise Fitq2FormatError(f"FTQ2 rot_in={rot_in} > 1 requires in_signs")
    if rot_out > 1 and out_b is None:
        raise Fitq2FormatError(f"FTQ2 rot_out={rot_out} > 1 requires out_signs")

    flags = Q4_FITQ2_FLAG_SROW_FP32
    if in_b is not None:
        flags |= Q4_FITQ2_FLAG_IN_SIGNS
    if out_b is not None:
        flags |= Q4_FITQ2_FLAG_OUT_SIGNS
    if tile_inmajor:
        flags |= Q4_FITQ2_FLAG_TILE_INMAJOR

    if code_name == "plain8":
        code_id = Q4_FITQ2_PLAIN8_CODE_ID
        qtype = Q4_QT_HVX_FITQ2_PLAIN8
        tile_words = Q4_FITQ2_PLAIN8_TILE_WORDS
        centre_f32 = 128.0
        unit_val = 1.0
        flags |= Q4_FITQ2_FLAG_SIGNED_I8
        u8 = np.ascontiguousarray(np.asarray(streams_or_u8, dtype=np.uint8))
        if u8.shape != (n_rows, n_cols):
            raise Fitq2FormatError(f"plain8 shape {u8.shape} != ({n_rows}, {n_cols})")
        payload_bytes = u8.tobytes()
    else:
        spec = get_fq2_code(code_name)
        code_id = spec.code_id
        qtype = Q4_QT_HVX_FITQ2_BASE + code_id
        tile_words = spec.W
        centre_f32 = float(spec.centre)
        unit_val = float(np.float32(unit_f32))
        if spec.needs_s8_xor:
            flags |= Q4_FITQ2_FLAG_SIGNED_I8
        exp_st_shape = (n_cols // 16, n_rows // 16, spec.W)
        st = np.asarray(streams_or_u8, dtype=np.uint32)
        if st.shape != exp_st_shape:
            raise Fitq2FormatError(f"FITQ 2.0 {spec.name} streams shape {st.shape} != input_major {exp_st_shape}")
        payload_bytes = transpose_input_major_to_fitq2_tile32(st, tile_inmajor=tile_inmajor).tobytes()

    a8_hdr = 0 if (a8_block_size is None or rot_in <= 1) else int(a8_block_size)
    tiles_off, srow_off, insign_off, outsign_off, total_b = ftq2_matrix_layout(
        n_rows, n_cols, code_name, in_b is not None, out_b is not None
    )

    buf = bytearray(total_b)
    struct.pack_into(
        _FTQ2_HDR_FMT,
        buf,
        0,
        Q4_FITQ2_MAT_MAGIC,
        Q4_FITQ2_MAT_VERSION,
        code_id,
        flags,
        a8_hdr,
        int(rot_in),
        int(rot_out),
        int(n_rows),
        int(n_cols),
        float(unit_val),
        float(centre_f32),
        int(tile_words),
        int(tiles_off),
        int(srow_off),
        int(insign_off),
        int(outsign_off),
        int(total_b),
        b"\x00" * 72,
    )
    buf[tiles_off : tiles_off + len(payload_bytes)] = payload_bytes
    sr_bytes = sr.tobytes()
    buf[srow_off : srow_off + len(sr_bytes)] = sr_bytes
    if in_b is not None:
        buf[insign_off : insign_off + len(in_b)] = in_b
    if out_b is not None:
        buf[outsign_off : outsign_off + len(out_b)] = out_b
    return bytes(buf), qtype, aud


# =============================================================================
# 3. FITQ 2.0 MoE Expert Inventory, Mixed-Code Cap & Packing Helpers
# =============================================================================

def _parse_code_csv(raw: Optional[str]) -> Tuple[str, ...]:
    if not raw:
        return ()
    out: List[str] = []
    for tok in str(raw).split(","):
        c = tok.strip()
        if not c:
            continue
        if c != "plain8":
            get_fq2_code(c)
        if c not in out:
            out.append(c)
    return tuple(out)


def discover_fitq2_experts(
    reader: Fitq2CheckpointReader,
    *,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
) -> Dict[str, Any]:
    """Discover all routed MoE experts in a verified FITQ 2.0 manifest and enforce `--max-expert-codes` / `--ban-codes`."""
    banned = set(ban_codes)
    for bc in banned:
        if bc != "plain8":
            get_fq2_code(bc)
    # layers[L][e] -> {"gate": name, "up": name, "down": name} OR {"gate_up": name, "down": name}
    layers: Dict[int, Dict[int, Dict[str, str]]] = {}
    layer_codes: Dict[int, set[str]] = {}
    code_hist: Dict[str, int] = {}
    proj_code_hist: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}

    for tname, rec in reader.tensors.items():
        if rec["kind"] not in ("packed", "plain8"):
            continue
        m_sep = _EXPERT_SEP_RE.search(tname)
        m_gu = _EXPERT_FUSED_GU_RE.search(tname) if m_sep is None else None
        if m_sep is None and m_gu is None:
            continue
        code_str = rec["code"] if rec["kind"] == "packed" else "plain8"
        if code_str != "plain8":
            get_fq2_code(code_str)
        if code_str in banned:
            raise Fitq2FormatError(
                f"Tensor {tname!r} uses banned FITQ 2.0 code {code_str!r} (banned={sorted(banned)})"
            )

        if m_sep is not None:
            lid, eid, raw_proj = int(m_sep.group(1)), int(m_sep.group(2)), m_sep.group(3)
            proj_map = {"gate_proj": "gate", "w1": "gate", "up_proj": "up", "w3": "up", "down_proj": "down", "w2": "down"}
            pkey = proj_map[raw_proj]
            layers.setdefault(lid, {}).setdefault(eid, {})[pkey] = tname
            layer_codes.setdefault(lid, set()).add(code_str)
            code_hist[code_str] = code_hist.get(code_str, 0) + 1
            proj_code_hist[pkey][code_str] = proj_code_hist[pkey].get(code_str, 0) + 1
        else:
            assert m_gu is not None
            lid, eid = int(m_gu.group(1)), int(m_gu.group(2))
            layers.setdefault(lid, {}).setdefault(eid, {})["gate_up"] = tname
            layer_codes.setdefault(lid, set()).add(code_str)
            code_hist[code_str] = code_hist.get(code_str, 0) + 2
            proj_code_hist["gate"][code_str] = proj_code_hist["gate"].get(code_str, 0) + 1
            proj_code_hist["up"][code_str] = proj_code_hist["up"].get(code_str, 0) + 1

    if not layers:
        raise Fitq2FormatError("No routed MoE expert tensors discovered in FITQ 2.0 manifest")

    sorted_layers = sorted(layers.keys())
    n_experts_set = {len(layers[l]) for l in sorted_layers}
    if len(n_experts_set) != 1:
        raise Fitq2FormatError(f"Inconsistent expert counts across layers: {sorted(n_experts_set)}")
    n_experts = next(iter(n_experts_set))

    # Validate completeness & enforce `--max-expert-codes`
    per_layer_codes_sorted: Dict[str, List[str]] = {}
    for lid in sorted_layers:
        codes_l = sorted(layer_codes.get(lid, set()))
        per_layer_codes_sorted[str(lid)] = codes_l
        if max_expert_codes > 0 and len(codes_l) > max_expert_codes:
            raise Fitq2FormatError(
                f"Layer {lid} uses {len(codes_l)} distinct routed-expert codes {codes_l}, "
                f"exceeding --max-expert-codes {max_expert_codes}"
            )
        for eid in range(n_experts):
            ed = layers[lid].get(eid)
            if ed is None:
                raise Fitq2FormatError(f"Missing expert {eid} in layer {lid}")
            has_sep = ("gate" in ed and "up" in ed and "down" in ed)
            has_fused = ("gate_up" in ed and "down" in ed)
            if not (has_sep or has_fused):
                raise Fitq2FormatError(f"Incomplete expert L{lid}.E{eid}: found projections {sorted(ed.keys())}")

    return {
        "layers": layers,
        "layer_ids": sorted_layers,
        "n_layers": len(sorted_layers),
        "n_experts": n_experts,
        "per_layer_codes": per_layer_codes_sorted,
        "max_codes_observed_in_any_layer": max(len(v) for v in per_layer_codes_sorted.values()),
        "code_hist": dict(sorted(code_hist.items())),
        "proj_code_hist": {k: dict(sorted(v.items())) for k, v in proj_code_hist.items()},
    }


def _pack_one_matrix_from_reader(
    reader: Fitq2CheckpointReader,
    tensor_name: str,
    *,
    slice_half: Optional[int] = None,
    tile_inmajor: bool = False,
) -> Tuple[bytes, int, int, Tuple[int, int, int, int, int, float, float], Dict[str, Any]]:
    """Read one `packed` or `plain8` matrix (optionally half-splitting fused `gate_up_proj`) -> FTQ2 blob."""
    rec = reader.tensors[tensor_name]
    kind = rec["kind"]
    n_out, k_in = int(rec["shape"][0]), int(rec["shape"][1])
    rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
    in_signs = reader.read_part_numpy(rec["sign_in"], "bits") if rec["sign_in"] is not None else None
    out_signs = reader.read_part_numpy(tensor_name, "out_signs") if "out_signs" in rec["parts"] else None
    s_row = reader.read_part_numpy(tensor_name, "s_row")

    if kind == "packed":
        code_name = rec["code"]
        unit_val = float(rec["unit"])
        data = reader.read_part_numpy(tensor_name, "streams")  # [K/16, N/16, W]
    elif kind == "plain8":
        code_name = "plain8"
        unit_val = 1.0
        data = reader.read_part_numpy(tensor_name, "u8")  # [N, K]
    else:
        raise Fitq2FormatError(f"Unsupported expert matrix kind={kind!r} for {tensor_name!r}")

    if slice_half is not None:
        if (n_out % 32) != 0:
            raise Fitq2FormatError(f"Fused gate_up_proj {tensor_name!r} N={n_out} must be divisible by 32")
        half = n_out // 2
        if rot_out > 1 and (half % rot_out != 0 or half % 32 != 0):
            raise Fitq2FormatError(
                f"Fused gate_up_proj {tensor_name!r} half={half} incompatible with rot_out={rot_out}"
            )
        lo = 0 if slice_half == 0 else half
        hi = half if slice_half == 0 else n_out
        if kind == "packed":
            data = data[:, lo // 16 : hi // 16, :]
        else:
            data = data[lo:hi, :]
        s_row = s_row[lo:hi]
        if out_signs is not None:
            out_signs = out_signs[lo // 32 : hi // 32]
        n_out = half

    blob, qt, aud = build_ftq2_blob(
        code_name=code_name,
        streams_or_u8=data,
        s_row_f32=s_row,
        n_rows=n_out,
        n_cols=k_in,
        unit_f32=unit_val,
        rot_in=rot_in,
        rot_out=rot_out,
        a8_block_size=reader.a8_block_size,
        in_signs=in_signs,
        out_signs=out_signs,
        tile_inmajor=tile_inmajor,
    )
    meta_used = {
        "tensor_name": tensor_name,
        "code": code_name,
        "n_rows": n_out,
        "n_cols": k_in,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "has_in_signs": in_signs is not None,
        "has_out_signs": out_signs is not None,
        "slice_half": slice_half,
    }
    return blob, qt, rot_in, aud, meta_used


def project_expert_bytes(reader: Fitq2CheckpointReader, exp_inv: Mapping[str, Any]) -> Dict[str, Any]:
    """Compute exact 4 KiB-aligned routed expert bytes & slab histogram without reading tile payloads."""
    layers = exp_inv["layers"]
    slab_hist_kib: Dict[int, int] = {}
    total_exp_bytes = 0
    total_pay_bytes = 0
    max_exp_b = 0
    total_params = 0

    for lid in exp_inv["layer_ids"]:
        for eid in range(exp_inv["n_experts"]):
            ed = layers[lid][eid]
            if "gate_up" in ed:
                r_gu = reader.tensors[ed["gate_up"]]
                n_half, k_gu = int(r_gu["shape"][0]) // 2, int(r_gu["shape"][1])
                c_gu = r_gu["code"] if r_gu["kind"] == "packed" else "plain8"
                has_in_gu = r_gu["sign_in"] is not None
                has_out_gu = "out_signs" in r_gu["parts"]
                gb = ftq2_matrix_layout(n_half, k_gu, c_gu, has_in_gu, has_out_gu)[4]
                ub = gb
                total_params += 2 * n_half * k_gu
            else:
                r_g = reader.tensors[ed["gate"]]
                r_u = reader.tensors[ed["up"]]
                gb = ftq2_matrix_layout(
                    int(r_g["shape"][0]), int(r_g["shape"][1]),
                    r_g["code"] if r_g["kind"] == "packed" else "plain8",
                    r_g["sign_in"] is not None, "out_signs" in r_g["parts"],
                )[4]
                ub = ftq2_matrix_layout(
                    int(r_u["shape"][0]), int(r_u["shape"][1]),
                    r_u["code"] if r_u["kind"] == "packed" else "plain8",
                    r_u["sign_in"] is not None, "out_signs" in r_u["parts"],
                )[4]
                total_params += int(r_g["shape"][0]) * int(r_g["shape"][1])
                total_params += int(r_u["shape"][0]) * int(r_u["shape"][1])

            r_d = reader.tensors[ed["down"]]
            db = ftq2_matrix_layout(
                int(r_d["shape"][0]), int(r_d["shape"][1]),
                r_d["code"] if r_d["kind"] == "packed" else "plain8",
                r_d["sign_in"] is not None, "out_signs" in r_d["parts"],
            )[4]
            total_params += int(r_d["shape"][0]) * int(r_d["shape"][1])

            pay = gb + ub + db
            tot = align_up(pay, Q4_ALIGN_PAGE)
            total_exp_bytes += tot
            total_pay_bytes += pay
            max_exp_b = max(max_exp_b, tot)
            slab_hist_kib[tot // 1024] = slab_hist_kib.get(tot // 1024, 0) + 1

    avg_bpw = (total_exp_bytes * 8.0) / max(1, total_params)
    return {
        "total_expert_bytes": total_exp_bytes,
        "total_expert_payload_bytes": total_pay_bytes,
        "max_expert_bytes": max_exp_b,
        "max_expert_kib": max_exp_b // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "slab_hist_kib": {str(k): v for k, v in sorted(slab_hist_kib.items())},
        "total_expert_params": total_params,
    }


# =============================================================================
# 4. Pack FITQ 2.0 -> `.q4rm` (Base-Splice & Standalone Modes + Hard Cap)
# =============================================================================

def pack_fitq2_to_q4rm(
    fitq2_dir: Path,
    out_q4rm: Optional[Path],
    *,
    base_q4rm: Optional[Path] = None,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    profile_label: str = "Q4-RM11-FITQ2-V7",
    pin_budget_gib: float = 8.0,
    compute_crc: bool = True,
    tile_inmajor: bool = False,
    dry_run: bool = False,
    verify_bitexact: bool = False,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Verify FITQ 2.0 checkpoint and pack into a Harmony `.q4rm` container (or dry-run plan)."""
    t0 = time.time()
    reader = Fitq2CheckpointReader(fitq2_dir, allow_partial=allow_partial, verify_all_tensors=True)
    exp_inv = discover_fitq2_experts(reader, max_expert_codes=max_expert_codes, ban_codes=ban_codes)
    proj = project_expert_bytes(reader, exp_inv)

    if base_q4rm is not None:
        return _pack_with_base(
            reader=reader,
            exp_inv=exp_inv,
            proj=proj,
            base_q4rm=base_q4rm,
            out_q4rm=out_q4rm,
            max_expert_codes=max_expert_codes,
            max_q4rm_bytes=max_q4rm_bytes,
            profile_label=profile_label,
            pin_budget_gib=pin_budget_gib,
            compute_crc=compute_crc,
            tile_inmajor=tile_inmajor,
            dry_run=dry_run,
            verify_bitexact=verify_bitexact,
            t0=t0,
        )
    return _pack_standalone(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        profile_label=profile_label,
        compute_crc=compute_crc,
        tile_inmajor=tile_inmajor,
        dry_run=dry_run,
        verify_bitexact=verify_bitexact,
        t0=t0,
    )


def _pack_with_base(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    base_q4rm: Path,
    out_q4rm: Optional[Path],
    max_expert_codes: int,
    max_q4rm_bytes: int,
    profile_label: str,
    pin_budget_gib: float,
    compute_crc: bool,
    tile_inmajor: bool,
    dry_run: bool,
    verify_bitexact: bool,
    t0: float,
) -> Dict[str, Any]:
    with base_q4rm.open("rb") as fb:
        hdr = bytearray(fb.read(Q4_HEADER_BYTES))
        magic, ver, hbytes, mflags, _old_tot, _, _ = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise Fitq2FormatError(f"Invalid base .q4rm header: {base_q4rm}")
        n_layers, n_mtp, _hid, _voc, n_experts, _top_k = struct.unpack_from("<6I", hdr, 32)
        if n_layers != exp_inv["n_layers"] or n_experts != exp_inv["n_experts"]:
            raise Fitq2FormatError(
                f"Base .q4rm geometry (L={n_layers}, E={n_experts}) != FITQ 2.0 checkpoint "
                f"(L={exp_inv['n_layers']}, E={exp_inv['n_experts']})"
            )
        segs = list(struct.unpack_from("<16Q", hdr, 192))
        (
            tdir_off, tcnt, edir_off, ecnt, old_meta_off, old_meta_b,
            d_off, d_b, lm_off, lm_b, e_off, e_b, old_exp_off, _old_exp_b,
            old_mtp_off, old_mtp_b,
        ) = segs
        new_exp_off = old_exp_off
        est_meta_b = 8192
        projected_total = align_up(new_exp_off + proj["total_expert_bytes"] + old_mtp_b + est_meta_b, Q4_ALIGN_PAGE)
        cap_ok = projected_total <= max_q4rm_bytes

        if dry_run:
            rep = {
                "mode": "dry_run_base_splice",
                "passed": cap_ok,
                "fitq2_summary": reader.summary,
                "n_layers": n_layers,
                "n_experts": n_experts,
                "max_expert_codes_cap": max_expert_codes,
                "max_codes_observed_in_any_layer": exp_inv["max_codes_observed_in_any_layer"],
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "proj_code_hist": exp_inv["proj_code_hist"],
                "projected_expert_bytes": proj["total_expert_bytes"],
                "projected_q4rm_bytes": projected_total,
                "max_q4rm_bytes_cap": max_q4rm_bytes,
                "within_cap": cap_ok,
                "headroom_bytes": max_q4rm_bytes - projected_total,
                "slab_hist_kib": proj["slab_hist_kib"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            }
            if not cap_ok:
                raise Fitq2FormatError(
                    f"Projected V7 .q4rm ({projected_total:,} B) exceeds hard cap ({max_q4rm_bytes:,} B)!"
                )
            return rep

        if out_q4rm is None:
            raise ValueError("--out is required unless --dry-run is set")
        _check_not_immutable(out_q4rm)

        fb.seek(tdir_off)
        new_traw = bytearray(fb.read(tcnt * 128))
        fb.seek(edir_off)
        new_eraw = bytearray(fb.read(ecnt * 128))
        old_aud = list(struct.unpack_from(_AUDIT_FMT, hdr, 880))
        old_meta = {}
        if old_meta_b > 0:
            fb.seek(old_meta_off)
            try:
                old_meta = json.loads(fb.read(old_meta_b).decode("utf-8"))
            except Exception:
                old_meta = {}

        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_q4rm.with_suffix(".q4rm.tmp")
        nan_c = inf_c = ovf_c = sub_c = zero_c = 0
        min_nz = float(old_aud[6]) if old_aud[6] > 0 else float("inf")
        max_sc = float(old_aud[7])
        max_exp_b = 0
        new_exp_bytes = 0
        exp_sizes: List[int] = [0] * (n_layers * n_experts)
        zeros5 = (0, 0, 0, 0, 0)

        with tmp_out.open("wb") as fo:
            copy_range(fb, fo, 0, new_exp_off)
            assert fo.tell() == new_exp_off

            for li, lid in enumerate(exp_inv["layer_ids"]):
                for eid in range(n_experts):
                    ed = exp_inv["layers"][lid][eid]
                    if "gate_up" in ed:
                        bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                            reader, ed["gate_up"], slice_half=0, tile_inmajor=tile_inmajor
                        )
                        bu, uq, _ri_u, au, _mu = _pack_one_matrix_from_reader(
                            reader, ed["gate_up"], slice_half=1, tile_inmajor=tile_inmajor
                        )
                    else:
                        bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                            reader, ed["gate"], tile_inmajor=tile_inmajor
                        )
                        bu, uq, _ri_u, au, _mu = _pack_one_matrix_from_reader(
                            reader, ed["up"], tile_inmajor=tile_inmajor
                        )
                    bd, dq, _ri_d, ad, md = _pack_one_matrix_from_reader(
                        reader, ed["down"], tile_inmajor=tile_inmajor
                    )
                    gb, ub, db = len(bg), len(bu), len(bd)
                    pay = gb + ub + db
                    tot = align_up(pay, Q4_ALIGN_PAGE)
                    rec_bytes = bg + bu + bd + (b"\x00" * (tot - pay))
                    cur_off = fo.tell()
                    fo.write(rec_bytes)
                    ecrc = (zlib.crc32(rec_bytes) & 0xFFFFFFFF) if compute_crc else 0

                    idx = li * n_experts + eid
                    old_et = struct.unpack_from(_EDESC_FMT, new_eraw, idx * 128)
                    frank, fprob = old_et[30], old_et[33]
                    eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                    if mg["has_in_signs"] or md["has_in_signs"] or md["has_out_signs"]:
                        eflags |= Q4_EFLAG_FWHT_SIGNS
                    struct.pack_into(
                        _EDESC_FMT,
                        new_eraw,
                        idx * 128,
                        cur_off, tot, pay,
                        0, gb, gb, ub, gb + ub, db,
                        *zeros5, *zeros5, *zeros5,
                        gq, uq, dq, ri_g, Q4_LAYOUT_HVX_FITQ2_32, 0,
                        frank, eflags, 0, fprob, ecrc,
                    )
                    new_exp_bytes += tot
                    exp_sizes[idx] = tot
                    max_exp_b = max(max_exp_b, tot)
                    nan_c += ag[0] + au[0] + ad[0]
                    inf_c += ag[1] + au[1] + ad[1]
                    ovf_c += ag[2] + au[2] + ad[2]
                    sub_c += ag[3] + au[3] + ad[3]
                    zero_c += ag[4] + au[4] + ad[4]
                    min_nz = min(min_nz, ag[5], au[5], ad[5])
                    max_sc = max(max_sc, ag[6], au[6], ad[6])

            # Preserve hot pin hints up to pin_budget_gib
            order = sorted(
                range(n_layers * n_experts),
                key=lambda i: -struct.unpack_from("<f", new_eraw, i * 128 + 120)[0],
            )
            pin_acc = 0
            pin_lim = int(pin_budget_gib * (1024 ** 3))
            pinned = 0
            for idx in order:
                if pin_acc + exp_sizes[idx] <= pin_lim:
                    fl = struct.unpack_from("<I", new_eraw, idx * 128 + 112)[0] | Q4_EFLAG_PIN_HINT
                    struct.pack_into("<I", new_eraw, idx * 128 + 112, fl)
                    pin_acc += exp_sizes[idx]
                    pinned += 1

            # Copy & shift optional blk.40 MTP region
            new_mtp_off = align_up(fo.tell(), Q4_ALIGN_PAGE) if old_mtp_b > 0 else 0
            new_mtp_b = old_mtp_b
            if old_mtp_b > 0:
                if new_mtp_off > fo.tell():
                    fo.write(b"\x00" * (new_mtp_off - fo.tell()))
                delta_mtp = new_mtp_off - old_mtp_off
                for i in range(tcnt):
                    t_fo = struct.unpack_from("<Q", new_traw, i * 128)[0]
                    if t_fo >= old_mtp_off:
                        struct.pack_into("<Q", new_traw, i * 128, t_fo + delta_mtp)
                copy_range(fb, fo, old_mtp_off, old_mtp_b)
                for i in range(n_layers * n_experts, ecnt):
                    e_fo, e_tot = struct.unpack_from("<QI", new_eraw, i * 128)
                    struct.pack_into("<Q", new_eraw, i * 128, e_fo + delta_mtp)
                    max_exp_b = max(max_exp_b, e_tot)

            old_meta.update({
                "harmony_version": "v7.0",
                "codec": "fitq_2.0",
                "layout": "HVX_FITQ2_32",
                "base_q4rm": base_q4rm.name,
                "fitq2_snapshot": reader.summary["snapshot"],
                "fitq2_a8_block_size": reader.a8_block_size,
                "fitq2_weights_sha256": reader.summary["weights_sha256"],
                "fitq2_signature": reader.summary["signature"],
                "max_expert_codes_cap": max_expert_codes,
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "proj_code_hist": exp_inv["proj_code_hist"],
                "slab_hist_kib": proj["slab_hist_kib"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            })
            meta_bytes = json.dumps(old_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
            new_meta_off = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_meta_off > fo.tell():
                fo.write(b"\x00" * (new_meta_off - fo.tell()))
            fo.write(meta_bytes)
            new_total = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_total > fo.tell():
                fo.write(b"\x00" * (new_total - fo.tell()))

            if new_total > max_q4rm_bytes:
                fo.close()
                tmp_out.unlink(missing_ok=True)
                raise Fitq2FormatError(
                    f"Packed V7 .q4rm ({new_total:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
                )

            struct.pack_into("<I", hdr, 12, mflags | (Q4_MODEL_FLAG_HAS_CRC32 if compute_crc else 0))
            struct.pack_into("<Q", hdr, 16, new_total)
            struct.pack_into("<I", hdr, 140, max_exp_b)
            struct.pack_into("<f", hdr, 172, float(proj["avg_expert_bpw"]))
            segs[4], segs[5] = new_meta_off, len(meta_bytes)
            segs[12], segs[13] = new_exp_off, new_exp_bytes
            segs[14], segs[15] = new_mtp_off, new_mtp_b
            struct.pack_into("<16Q", hdr, 192, *segs)
            qp_b = profile_label.encode("utf-8")[:63]
            hdr[784 : 784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
            struct.pack_into(
                _AUDIT_FMT,
                hdr,
                880,
                nan_c, inf_c, ovf_c, sub_c, zero_c,
                3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
                0.0 if not math.isfinite(min_nz) else float(min_nz),
                float(max_sc),
            )
            recompute_header_crc32(hdr)
            fo.seek(0); fo.write(hdr)
            fo.seek(tdir_off); fo.write(new_traw)
            fo.seek(edir_off); fo.write(new_eraw)

        os.replace(tmp_out, out_q4rm)

    return _finalize_pack_report(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        verify_bitexact=verify_bitexact,
        tile_inmajor=tile_inmajor,
        t0=t0,
        mode="base_splice",
    )


def _pack_standalone(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    out_q4rm: Optional[Path],
    max_expert_codes: int,
    max_q4rm_bytes: int,
    profile_label: str,
    compute_crc: bool,
    tile_inmajor: bool,
    dry_run: bool,
    verify_bitexact: bool,
    t0: float,
) -> Dict[str, Any]:
    """Pack a standalone `.q4rm` directly from a FITQ 2.0 checkpoint (no external base `.q4rm` needed)."""
    n_layers = exp_inv["n_layers"]
    n_experts = exp_inv["n_experts"]
    ecnt = n_layers * n_experts

    # Collect optional exact router weights (tid=70) so cluster_v7_experts.py works seamlessly
    router_names: List[Tuple[int, str]] = []
    for tname, rec in sorted(reader.tensors.items()):
        m_r = _ROUTER_RE.search(tname)
        if m_r is not None and rec["kind"] == "exact":
            router_names.append((int(m_r.group(1)), tname))
    router_names.sort(key=lambda x: x[0])
    tcnt = len(router_names)

    tdir_off = Q4_HEADER_BYTES
    edir_off = align_up(tdir_off + max(1, tcnt) * 128, Q4_ALIGN_PAGE)
    dense_off = align_up(edir_off + ecnt * 128, Q4_ALIGN_PAGE)

    dense_blobs: List[Tuple[int, str, bytes, int, int, int]] = []  # (lid, name, raw, n_rows, k_cols, qtype)
    cur_d = dense_off
    dense_offs: List[int] = []
    for lid, rname in router_names:
        rec = reader.tensors[rname]
        raw = reader.read_part_bytes(rname, "data")
        dt = rec["dtype"]
        qt = {"F32": Q4_QT_F32, "F16": Q4_QT_F16, "BF16": Q4_QT_BF16}.get(dt, Q4_QT_BF16)
        n_r = int(rec["shape"][0])
        k_c = int(rec["shape"][1]) if len(rec["shape"]) > 1 else 1
        cur_d = align_up(cur_d, Q4_ALIGN_VEC)
        dense_offs.append(cur_d)
        dense_blobs.append((lid, rname, raw, n_r, k_c, qt))
        cur_d += len(raw)
    dense_b = align_up(cur_d - dense_off, Q4_ALIGN_PAGE) if dense_blobs else 0
    exp_off = align_up(dense_off + dense_b, Q4_ALIGN_PAGE)
    est_total = align_up(exp_off + proj["total_expert_bytes"] + 8192, Q4_ALIGN_PAGE)
    cap_ok = est_total <= max_q4rm_bytes

    if dry_run:
        rep = {
            "mode": "dry_run_standalone",
            "passed": cap_ok,
            "fitq2_summary": reader.summary,
            "n_layers": n_layers,
            "n_experts": n_experts,
            "routers_found": len(dense_blobs),
            "max_expert_codes_cap": max_expert_codes,
            "max_codes_observed_in_any_layer": exp_inv["max_codes_observed_in_any_layer"],
            "per_layer_codes": exp_inv["per_layer_codes"],
            "code_hist": exp_inv["code_hist"],
            "proj_code_hist": exp_inv["proj_code_hist"],
            "projected_expert_bytes": proj["total_expert_bytes"],
            "projected_q4rm_bytes": est_total,
            "max_q4rm_bytes_cap": max_q4rm_bytes,
            "within_cap": cap_ok,
            "headroom_bytes": max_q4rm_bytes - est_total,
            "slab_hist_kib": proj["slab_hist_kib"],
            "avg_expert_bpw": proj["avg_expert_bpw"],
        }
        if not cap_ok:
            raise Fitq2FormatError(f"Projected .q4rm ({est_total:,} B) exceeds hard cap ({max_q4rm_bytes:,} B)!")
        return rep

    if out_q4rm is None:
        raise ValueError("--out is required unless --dry-run is set")
    _check_not_immutable(out_q4rm)

    # Infer hidden_size / expert_inter_size from first expert
    e0 = exp_inv["layers"][exp_inv["layer_ids"][0]][0]
    r_d0 = reader.tensors[e0["down"]]
    hidden_size, inter_size = int(r_d0["shape"][0]), int(r_d0["shape"][1])

    out_q4rm.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_q4rm.with_suffix(".q4rm.tmp")
    traw = bytearray(tcnt * 128)
    eraw = bytearray(ecnt * 128)
    nan_c = inf_c = ovf_c = sub_c = zero_c = 0
    min_nz, max_sc = float("inf"), 0.0
    max_exp_b = 0
    new_exp_bytes = 0
    zeros5 = (0, 0, 0, 0, 0)

    with tmp_out.open("wb") as fo:
        fo.write(b"\x00" * exp_off)
        for i, ((lid, _rname, raw, n_r, k_c, qt), d_fo) in enumerate(zip(dense_blobs, dense_offs)):
            fo.seek(d_fo)
            fo.write(raw)
            rcrc = (zlib.crc32(raw) & 0xFFFFFFFF) if compute_crc else 0
            struct.pack_into(
                _TDESC_FMT,
                traw,
                i * 128,
                d_fo, len(raw),
                k_c, n_r, 0, 0,
                0, 0, 0, 0, 0, 0,
                len(raw), 0, 0, 0, 0, 0,
                0, 0, rcrc, 0,
                Q4_TID_FFN_GATE_INP, lid, qt, 0,
                Q4_LAYOUT_ROW_MAJOR, 2, 1, 0,
                1, 0, *([0] * 15),
            )

        fo.seek(exp_off)
        for li, lid in enumerate(exp_inv["layer_ids"]):
            for eid in range(n_experts):
                ed = exp_inv["layers"][lid][eid]
                if "gate_up" in ed:
                    bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                        reader, ed["gate_up"], slice_half=0, tile_inmajor=tile_inmajor
                    )
                    bu, uq, _ri_u, au, _mu = _pack_one_matrix_from_reader(
                        reader, ed["gate_up"], slice_half=1, tile_inmajor=tile_inmajor
                    )
                else:
                    bg, gq, ri_g, ag, mg = _pack_one_matrix_from_reader(
                        reader, ed["gate"], tile_inmajor=tile_inmajor
                    )
                    bu, uq, _ri_u, au, _mu = _pack_one_matrix_from_reader(
                        reader, ed["up"], tile_inmajor=tile_inmajor
                    )
                bd, dq, _ri_d, ad, md = _pack_one_matrix_from_reader(
                    reader, ed["down"], tile_inmajor=tile_inmajor
                )
                gb, ub, db = len(bg), len(bu), len(bd)
                pay = gb + ub + db
                tot = align_up(pay, Q4_ALIGN_PAGE)
                rec_bytes = bg + bu + bd + (b"\x00" * (tot - pay))
                cur_off = fo.tell()
                fo.write(rec_bytes)
                ecrc = (zlib.crc32(rec_bytes) & 0xFFFFFFFF) if compute_crc else 0

                idx = li * n_experts + eid
                eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                if mg["has_in_signs"] or md["has_in_signs"] or md["has_out_signs"]:
                    eflags |= Q4_EFLAG_FWHT_SIGNS
                struct.pack_into(
                    _EDESC_FMT,
                    eraw,
                    idx * 128,
                    cur_off, tot, pay,
                    0, gb, gb, ub, gb + ub, db,
                    *zeros5, *zeros5, *zeros5,
                    gq, uq, dq, ri_g, Q4_LAYOUT_HVX_FITQ2_32, 0,
                    eid, eflags, 0, float(1.0 / max(1, n_experts)), ecrc,
                )
                new_exp_bytes += tot
                max_exp_b = max(max_exp_b, tot)
                nan_c += ag[0] + au[0] + ad[0]
                inf_c += ag[1] + au[1] + ad[1]
                ovf_c += ag[2] + au[2] + ad[2]
                sub_c += ag[3] + au[3] + ad[3]
                zero_c += ag[4] + au[4] + ad[4]
                min_nz = min(min_nz, ag[5], au[5], ad[5])
                max_sc = max(max_sc, ag[6], au[6], ad[6])

        meta_obj = {
            "harmony_version": "v7.0",
            "codec": "fitq_2.0",
            "layout": "HVX_FITQ2_32",
            "standalone": True,
            "fitq2_snapshot": reader.summary["snapshot"],
            "fitq2_a8_block_size": reader.a8_block_size,
            "fitq2_weights_sha256": reader.summary["weights_sha256"],
            "fitq2_signature": reader.summary["signature"],
            "max_expert_codes_cap": max_expert_codes,
            "per_layer_codes": exp_inv["per_layer_codes"],
            "code_hist": exp_inv["code_hist"],
            "proj_code_hist": exp_inv["proj_code_hist"],
            "slab_hist_kib": proj["slab_hist_kib"],
            "avg_expert_bpw": proj["avg_expert_bpw"],
        }
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        meta_off = align_up(fo.tell(), Q4_ALIGN_PAGE)
        if meta_off > fo.tell():
            fo.write(b"\x00" * (meta_off - fo.tell()))
        fo.write(meta_bytes)
        new_total = align_up(fo.tell(), Q4_ALIGN_PAGE)
        if new_total > fo.tell():
            fo.write(b"\x00" * (new_total - fo.tell()))

        if new_total > max_q4rm_bytes:
            fo.close()
            tmp_out.unlink(missing_ok=True)
            raise Fitq2FormatError(
                f"Packed V7 .q4rm ({new_total:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
            )

        hdr = bytearray(Q4_HEADER_BYTES)
        mflags = Q4_MODEL_FLAG_HAS_CRC32 if compute_crc else 0
        struct.pack_into("<4IQII", hdr, 0, Q4_MAGIC_RM, Q4_FORMAT_VERSION, Q4_HEADER_BYTES, mflags, new_total, 0, Q4_LAYOUT_HVX_FITQ2_32)
        struct.pack_into("<8I", hdr, 32, n_layers, 0, hidden_size, 248320, n_experts, min(8, n_experts), inter_size, inter_size)
        struct.pack_into("<I", hdr, 140, max_exp_b)
        struct.pack_into("<f", hdr, 172, float(proj["avg_expert_bpw"]))
        struct.pack_into(
            "<16Q",
            hdr,
            192,
            tdir_off, tcnt, edir_off, ecnt, meta_off, len(meta_bytes),
            dense_off if dense_b > 0 else 0, dense_b,
            0, 0, 0, 0,
            exp_off, new_exp_bytes, 0, 0,
        )
        mn_b = b"Qwen4-35B-A3B-FITQ2"
        hdr[656 : 656 + len(mn_b)] = mn_b
        qp_b = profile_label.encode("utf-8")[:63]
        hdr[784 : 784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
        hdr[848 : 880] = bytes.fromhex(reader.summary["weights_sha256"])
        struct.pack_into(
            _AUDIT_FMT,
            hdr,
            880,
            nan_c, inf_c, ovf_c, sub_c, zero_c,
            3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
            0.0 if not math.isfinite(min_nz) else float(min_nz),
            float(max_sc),
        )
        recompute_header_crc32(hdr)
        fo.seek(0); fo.write(hdr)
        if tcnt > 0:
            fo.seek(tdir_off); fo.write(traw)
        fo.seek(edir_off); fo.write(eraw)

    os.replace(tmp_out, out_q4rm)
    return _finalize_pack_report(
        reader=reader,
        exp_inv=exp_inv,
        proj=proj,
        out_q4rm=out_q4rm,
        max_expert_codes=max_expert_codes,
        max_q4rm_bytes=max_q4rm_bytes,
        verify_bitexact=verify_bitexact,
        tile_inmajor=tile_inmajor,
        t0=t0,
        mode="standalone",
    )


def _finalize_pack_report(
    *,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    proj: Mapping[str, Any],
    out_q4rm: Path,
    max_expert_codes: int,
    max_q4rm_bytes: int,
    verify_bitexact: bool,
    tile_inmajor: bool,
    t0: float,
    mode: str,
) -> Dict[str, Any]:
    h = hashlib.sha256()
    with out_q4rm.open("rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    hx = h.hexdigest()
    (out_q4rm.parent / f"{out_q4rm.name}.sha256").write_text(
        f"{hx}  {out_q4rm.name}\n", encoding="utf-8", newline="\n"
    )
    vr = verify_fitq2_q4rm(
        out_q4rm,
        max_q4rm_bytes=max_q4rm_bytes,
        max_expert_codes=max_expert_codes,
        sample_crc=True,
    )
    if not vr["passed"]:
        raise Fitq2FormatError(f"Post-pack verification failed: {vr['issues']}")

    bitexact_checked = 0
    if verify_bitexact:
        bitexact_checked = verify_q4rm_bitexact_vs_fitq2(
            out_q4rm, reader, exp_inv, tile_inmajor=tile_inmajor
        )

    fsz = out_q4rm.stat().st_size
    return {
        "mode": mode,
        "passed": True,
        "out_q4rm": str(out_q4rm),
        "bytes": fsz,
        "max_q4rm_bytes_cap": max_q4rm_bytes,
        "within_cap": fsz <= max_q4rm_bytes,
        "headroom_bytes": max_q4rm_bytes - fsz,
        "sha256": hx,
        "fitq2_weights_sha256": reader.summary["weights_sha256"],
        "n_layers": exp_inv["n_layers"],
        "n_experts": exp_inv["n_experts"],
        "max_expert_codes_cap": max_expert_codes,
        "per_layer_codes": exp_inv["per_layer_codes"],
        "code_hist": exp_inv["code_hist"],
        "proj_code_hist": exp_inv["proj_code_hist"],
        "slab_hist_kib": proj["slab_hist_kib"],
        "avg_expert_bpw": proj["avg_expert_bpw"],
        "bitexact_matrices_checked": bitexact_checked,
        "verify": vr,
        "elapsed_sec": round(time.time() - t0, 3),
    }


# =============================================================================
# 5. Streaming `.q4rm` FITQ 2.0 Structural & 0-ULP Bit-Exact Verifier
# =============================================================================

def verify_fitq2_q4rm(
    q4rm_path: Path,
    *,
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    max_expert_codes: int = 3,
    ban_codes: Sequence[str] = (),
    sample_crc: bool = True,
    crc_stride: int = 1,
) -> Dict[str, Any]:
    """Stream-verify a packed Harmony V7 FITQ 2.0 `.q4rm` container."""
    banned = set(ban_codes)
    for bc in banned:
        if bc != "plain8":
            get_fq2_code(bc)
    issues: List[str] = []
    fsz = q4rm_path.stat().st_size
    if fsz > max_q4rm_bytes:
        issues.append(f"Container size {fsz} B exceeds hard cap {max_q4rm_bytes} B")

    with q4rm_path.open("rb") as f:
        hdr = bytearray(f.read(Q4_HEADER_BYTES))
        if len(hdr) != Q4_HEADER_BYTES:
            return {"passed": False, "issues": ["File < 4096 B"]}
        magic, ver, hbytes, mflags, tot_b, hdr_crc, _ = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            issues.append(f"Bad header magic/ver/bytes: {magic:#x}/{ver:#x}/{hbytes}")
        if tot_b != fsz:
            issues.append(f"total_file_bytes={tot_b} != stat={fsz}")
        chk = bytearray(hdr)
        struct.pack_into("<I", chk, 24, 0)
        if (zlib.crc32(chk) & 0xFFFFFFFF) != hdr_crc:
            issues.append("Header CRC32 mismatch")

        n_layers, n_mtp, _hid, _voc, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
        max_exp_hdr = struct.unpack_from("<I", hdr, 140)[0]
        avg_bpw = struct.unpack_from("<f", hdr, 172)[0]
        segs = struct.unpack_from("<16Q", hdr, 192)
        (
            tdir_off, tcnt, edir_off, ecnt, meta_off, meta_b,
            d_off, d_b, lm_off, lm_b, e_off, e_b, exp_off, exp_b, mtp_off, mtp_b,
        ) = segs

        for name, off, sz in (
            ("dense", d_off, d_b), ("lm_head", lm_off, lm_b), ("embd", e_off, e_b),
            ("exp", exp_off, exp_b), ("mtp", mtp_off, mtp_b),
        ):
            if sz > 0:
                if off % Q4_ALIGN_PAGE != 0:
                    issues.append(f"segment {name} off={off} not 4 KiB aligned")
                if off + sz > fsz:
                    issues.append(f"segment {name} overflows file ({off + sz} > {fsz})")

        if sample_crc and (mflags & Q4_MODEL_FLAG_HAS_CRC32) == 0:
            issues.append("Q4RM missing Q4_MODEL_FLAG_HAS_CRC32 flag")

        f.seek(edir_off)
        eraw = f.read(ecnt * 128)
        qtype_hist: Dict[str, int] = {}
        layer_codes: Dict[int, set[str]] = {}
        max_seen = 0
        ftq2_checked = 0
        stride = max(1, int(crc_stride))

        for i in range(ecnt):
            et = struct.unpack_from(_EDESC_FMT, eraw, i * 128)
            fo, tot, pay, go, gb, uo, ub, do, db = et[0:9]
            gq, uq, dq, _fwht_bs, lmode, _ebias, _frank, _eflags, _fseed, _fprob, ecrc = et[24:35]
            if fo % Q4_ALIGN_PAGE != 0 or tot % Q4_ALIGN_PAGE != 0:
                issues.append(f"expert {i} unaligned fo={fo} tot={tot}")
            if go != 0 or uo != gb or do != gb + ub or pay != gb + ub + db or pay > tot:
                issues.append(f"expert {i} invalid sub-matrix offsets/sizes")
            if fo + tot > fsz:
                issues.append(f"expert {i} overflows file")
            max_seen = max(max_seen, tot)

            is_trunk = i < n_layers * n_experts
            if is_trunk:
                lid = i // n_experts
                if lmode != Q4_LAYOUT_HVX_FITQ2_32:
                    issues.append(f"trunk expert {i} layout_mode={lmode} != Q4_LAYOUT_HVX_FITQ2_32 ({Q4_LAYOUT_HVX_FITQ2_32})")
                for m_off, m_b, m_q in ((go, gb, gq), (uo, ub, uq), (do, db, dq)):
                    cname = FITQ2_QT_TO_NAME.get(m_q)
                    if cname is None:
                        issues.append(f"expert {i} invalid FITQ2 qtype={m_q}")
                        continue
                    if cname in banned:
                        issues.append(f"expert {i} uses banned FITQ2 code {cname!r} (banned={sorted(banned)})")
                    qtype_hist[cname] = qtype_hist.get(cname, 0) + 1
                    layer_codes.setdefault(lid, set()).add(cname)

                    f.seek(fo + m_off)
                    mh = struct.unpack(_FTQ2_HDR_FMT, f.read(128))
                    if mh[0] != Q4_FITQ2_MAT_MAGIC or mh[1] != Q4_FITQ2_MAT_VERSION:
                        issues.append(f"expert {i} bad FTQ2 magic/ver: {mh[0]:#x}/{mh[1]}")
                        continue
                    cid, flg, a8b, ri, ro, nr, nc, unit_f, centre_f, tw, toff, soff, ioff, ooff, tb, res = mh[2:]
                    if Q4_QT_HVX_FITQ2_BASE + cid != m_q:
                        issues.append(f"expert {i} FTQ2 code_id={cid} != qtype={m_q}")
                    if (flg & Q4_FITQ2_FLAG_SROW_FP32) == 0:
                        issues.append(f"expert {i} FTQ2 missing mandatory SROW_FP32 flag")
                    if a8b != 0 and (a8b < 16 or (a8b & (a8b - 1)) != 0):
                        issues.append(f"expert {i} FTQ2 invalid a8_block_size={a8b}")
                    if any(res):
                        issues.append(f"expert {i} FTQ2 reserved bytes non-zero")
                    exp_lay = ftq2_matrix_layout(nr, nc, cname, bool(flg & Q4_FITQ2_FLAG_IN_SIGNS), bool(flg & Q4_FITQ2_FLAG_OUT_SIGNS))
                    if (toff, soff, ioff, ooff, tb) != exp_lay or tb != m_b:
                        issues.append(f"expert {i} FTQ2 layout {(toff, soff, ioff, ooff, tb)} != {exp_lay} (m_b={m_b})")
                    f.seek(fo + m_off + soff)
                    sr = np.frombuffer(f.read(nr * 4), dtype="<f4")
                    if not np.all(np.isfinite(sr)) or np.any(np.abs(sr) < FP32_MIN_NORMAL):
                        issues.append(f"expert {i} FTQ2 FP32 s_row has invalid/subnormal value")
                    if cname != "plain8":
                        spec = FQ2_CODE_BY_ID[cid]
                        if tw != spec.W or abs(centre_f - spec.centre) > 0.0:
                            issues.append(f"expert {i} FTQ2 tile_words/centre mismatch")
                    ftq2_checked += 1

            if sample_crc and (i % stride == 0 or i == ecnt - 1):
                if ecrc == 0:
                    issues.append(f"expert {i} missing CRC32")
                elif fo + tot <= fsz:
                    f.seek(fo)
                    if (zlib.crc32(f.read(tot)) & 0xFFFFFFFF) != ecrc:
                        issues.append(f"expert {i} CRC32 mismatch")

        for lid, cset in sorted(layer_codes.items()):
            if max_expert_codes > 0 and len(cset) > max_expert_codes:
                issues.append(
                    f"layer {lid} has {len(cset)} distinct expert codes {sorted(cset)} > cap {max_expert_codes}"
                )

        if max_seen != max_exp_hdr:
            issues.append(f"max_expert_bytes hdr={max_exp_hdr} != actual={max_seen}")
        if meta_b > 0:
            f.seek(meta_off)
            json.loads(f.read(meta_b).decode("utf-8"))
        aud = struct.unpack_from(_AUDIT_FMT, hdr, 880)
        if aud[0] != 0 or aud[1] != 0:
            issues.append(f"global scale audit nan={aud[0]} inf={aud[1]}")

    return {
        "passed": len(issues) == 0,
        "bytes": fsz,
        "max_q4rm_bytes_cap": max_q4rm_bytes,
        "within_cap": fsz <= max_q4rm_bytes,
        "n_layers": n_layers,
        "n_mtp": n_mtp,
        "n_experts": n_experts,
        "max_expert_kib": max_seen // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "ftq2_headers_checked": ftq2_checked,
        "qtype_hist": dict(sorted(qtype_hist.items())),
        "per_layer_codes": {str(k): sorted(v) for k, v in sorted(layer_codes.items())},
        "issues": issues,
    }


def verify_q4rm_bitexact_vs_fitq2(
    q4rm_path: Path,
    reader: Fitq2CheckpointReader,
    exp_inv: Mapping[str, Any],
    *,
    tile_inmajor: bool = False,
) -> int:
    """Verify 0-ULP bit-exact `TILE32` round-trip & decoded `q` parity against source FITQ 2.0 shards."""
    checked = 0
    with q4rm_path.open("rb") as f:
        hdr = f.read(Q4_HEADER_BYTES)
        n_layers, _, _, _, n_experts, _ = struct.unpack_from("<6I", hdr, 32)
        segs = struct.unpack_from("<16Q", hdr, 192)
        f.seek(segs[2])
        eraw = f.read(n_layers * n_experts * 128)

        for li, lid in enumerate(exp_inv["layer_ids"]):
            for eid in range(n_experts):
                ed = exp_inv["layers"][lid][eid]
                et = struct.unpack_from(_EDESC_FMT, eraw, (li * n_experts + eid) * 128)
                fo = et[0]
                sub_specs = (
                    (et[3], ed["gate_up"], 0) if "gate_up" in ed else (et[3], ed["gate"], None),
                    (et[5], ed["gate_up"], 1) if "gate_up" in ed else (et[5], ed["up"], None),
                    (et[7], ed["down"], None),
                )
                for m_off, tname, half in sub_specs:
                    f.seek(fo + m_off)
                    mh = struct.unpack(_FTQ2_HDR_FMT, f.read(128))
                    cid, flg, _a8b, _ri, _ro, nr, nc, unit_f, _cf, tw, toff, soff, ioff, ooff, _tb, _res = mh[2:]
                    rec = reader.tensors[tname]
                    kind = rec["kind"]
                    src_sr = reader.read_part_numpy(tname, "s_row")
                    if half is not None:
                        h_rows = src_sr.shape[0] // 2
                        src_sr = src_sr[:h_rows] if half == 0 else src_sr[h_rows:]

                    if kind == "packed":
                        src_st = reader.read_part_numpy(tname, "streams")
                        if half is not None:
                            h_tiles = src_st.shape[1] // 2
                            src_st = src_st[:, :h_tiles, :] if half == 0 else src_st[:, h_tiles:, :]
                        r_bands = (nr + 511) // 512
                        kt = nc // 16
                        f.seek(fo + m_off + toff)
                        t32_raw = np.frombuffer(f.read(r_bands * kt * tw * 32 * 4), dtype="<u4")
                        recov = untranspose_fitq2_tile32_to_input_major(
                            t32_raw, nr, nc, tw, tile_inmajor=bool(flg & Q4_FITQ2_FLAG_TILE_INMAJOR)
                        )
                        if not np.array_equal(recov, src_st):
                            raise Fitq2FormatError(f"Bit-exact TILE32 mismatch on {tname} (half={half})")
                        # Spot-decode tile (0, 0) via 0-ULP FITQ 2.0 decoder to confirm decoded weight parity
                        cname = FQ2_CODE_BY_ID[cid].name
                        q_src = decode_ring_u8(cname, src_st[0, 0], 256)
                        q_rec = decode_ring_u8(cname, recov[0, 0], 256)
                        if not np.array_equal(q_src, q_rec):
                            raise Fitq2FormatError(f"Decoded q mismatch on {tname}")
                        if struct.pack("<f", unit_f) != struct.pack("<f", float(rec["unit"])):
                            raise Fitq2FormatError(f"unit_f32 bit mismatch on {tname}")
                    elif kind == "plain8":
                        if cid != Q4_FITQ2_PLAIN8_CODE_ID or tw != Q4_FITQ2_PLAIN8_TILE_WORDS:
                            raise Fitq2FormatError(
                                f"plain8 FTQ2 header cid/tw mismatch on {tname}: cid={cid} tw={tw}"
                            )
                        src_u8 = reader.read_part_numpy(tname, "u8")
                        if half is not None:
                            h_rows = src_u8.shape[0] // 2
                            src_u8 = src_u8[:h_rows, :] if half == 0 else src_u8[h_rows:, :]
                        f.seek(fo + m_off + toff)
                        got_u8 = np.frombuffer(f.read(nr * nc), dtype=np.uint8).reshape(nr, nc)
                        if not np.array_equal(got_u8, src_u8):
                            raise Fitq2FormatError(f"Bit-exact plain8 u8 mismatch on {tname} (half={half})")
                        if struct.pack("<f", unit_f) != struct.pack("<f", 1.0):
                            raise Fitq2FormatError(f"plain8 unit_f32 bit mismatch on {tname}: {unit_f!r}")
                    else:
                        raise Fitq2FormatError(f"Unsupported matrix kind={kind!r} in bit-exact check for {tname!r}")

                    # Verify FP32 s_row bit-for-bit for both packed and plain8
                    f.seek(fo + m_off + soff)
                    got_sr = np.frombuffer(f.read(nr * 4), dtype="<f4")
                    if not np.array_equal(got_sr.view("<u4"), src_sr.astype("<f4").view("<u4")):
                        raise Fitq2FormatError(f"FP32 s_row bit mismatch on {tname}")

                    # Verify in_signs bit-for-bit against source signs shard
                    if rec["sign_in"] is not None:
                        if (flg & Q4_FITQ2_FLAG_IN_SIGNS) == 0 or ioff < 128:
                            raise Fitq2FormatError(f"Missing IN_SIGNS flag/offset on {tname}: flg={flg:#x} ioff={ioff}")
                        src_in = reader.read_part_numpy(rec["sign_in"], "bits").astype("<u4", copy=False)
                        n_in_w = (nc + 31) // 32
                        f.seek(fo + m_off + ioff)
                        got_in = np.frombuffer(f.read(n_in_w * 4), dtype="<u4")
                        if not np.array_equal(got_in, src_in):
                            raise Fitq2FormatError(f"Bit-exact in_signs mismatch on {tname} (half={half})")
                    elif (flg & Q4_FITQ2_FLAG_IN_SIGNS) != 0 or ioff != 0:
                        raise Fitq2FormatError(f"Unexpected IN_SIGNS on {tname}: flg={flg:#x} ioff={ioff}")

                    # Verify out_signs bit-for-bit against source out_signs shard
                    if "out_signs" in rec["parts"]:
                        if (flg & Q4_FITQ2_FLAG_OUT_SIGNS) == 0 or ooff < 128:
                            raise Fitq2FormatError(f"Missing OUT_SIGNS flag/offset on {tname}: flg={flg:#x} ooff={ooff}")
                        src_out = reader.read_part_numpy(tname, "out_signs").astype("<u4", copy=False)
                        if half is not None:
                            h_w = (nr) // 32
                            src_out = src_out[:h_w] if half == 0 else src_out[h_w : 2 * h_w]
                        n_out_w = (nr + 31) // 32
                        f.seek(fo + m_off + ooff)
                        got_out = np.frombuffer(f.read(n_out_w * 4), dtype="<u4")
                        if not np.array_equal(got_out, src_out):
                            raise Fitq2FormatError(f"Bit-exact out_signs mismatch on {tname} (half={half})")
                    elif (flg & Q4_FITQ2_FLAG_OUT_SIGNS) != 0 or ooff != 0:
                        raise Fitq2FormatError(f"Unexpected OUT_SIGNS on {tname}: flg={flg:#x} ooff={ooff}")

                    checked += 1
    return checked


CORE_PACK_REQUIRED_ROLES: Tuple[Tuple[str, str], ...] = (
    ("trunk_q4rm", "llm_trunk"),
    ("engram_q4e2", "engram_table"),
    ("vision_q4v", "vision_vit"),
    ("ocr_q4ocr", "arabic_ocr"),
    ("drafter_q4d", "speculative_drafter"),
    ("tokenizer_q4t", "tokenizer"),
)


def _sha256_file_stream(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def emit_v7_core_pack_manifest(
    out_path: Optional[Path],
    *,
    trunk_q4rm: Optional[Path] = None,
    engram_q4e2: Optional[Path] = None,
    vision_q4v: Optional[Path] = None,
    ocr_q4ocr: Optional[Path] = None,
    drafter_q4d: Optional[Path] = None,
    tokenizer_q4t: Optional[Path] = None,
    vocab_q4vp: Optional[Path] = None,
    expert_perm_q4ep: Optional[Path] = None,
    hf_repo: str = "MidhatN/Qwen4-35B-A3B-HexagonV81",
    hf_revision: str = "main",
    remote_prefix: str = "v7",
    version: str = "v7.0-fitq2",
    fitq2_weights_sha256: Optional[str] = None,
    max_q4rm_bytes: int = V7_MAX_Q4RM_BYTES,
    strict: bool = False,
) -> Dict[str, Any]:
    """Emit `harmony_v7_core_pack.json` for Harmony Android's 1-click Core AI pack downloader.

    Hashes real artifact files on disk (zero fabricated hashes/sizes), enforces the hard
    `<= 12,168,454,144 B` `.q4rm` trunk cap, and records all 6 mandatory Core AI roles
    (LLM trunk, Engram `.q4e2`, Vision `.q4v`, Arabic OCR `.q4ocr`, DFlash2 `.q4d`, tokenizer `.q4t`)
    plus optional V7 sidecars (`.q4vp`, `.q4ep`).
    """
    specs: List[Tuple[str, str, bool, Optional[Path]]] = [
        ("trunk_q4rm", "llm_trunk", True, trunk_q4rm),
        ("engram_q4e2", "engram_table", True, engram_q4e2),
        ("vision_q4v", "vision_vit", True, vision_q4v),
        ("ocr_q4ocr", "arabic_ocr", True, ocr_q4ocr),
        ("drafter_q4d", "speculative_drafter", True, drafter_q4d),
        ("tokenizer_q4t", "tokenizer", True, tokenizer_q4t),
        ("vocab_perm_q4vp", "frspec_vocab", False, vocab_q4vp),
        ("expert_perm_q4ep", "expert_perm", False, expert_perm_q4ep),
    ]

    artifacts: List[Dict[str, Any]] = []
    missing_required: List[str] = []
    total_bytes = 0
    prefix_clean = remote_prefix.strip("/")

    for aid, role, required, path in specs:
        if path is None or not path.is_file():
            if required:
                missing_required.append(role)
            continue
        fbytes = path.stat().st_size
        if role == "llm_trunk" and fbytes > max_q4rm_bytes:
            raise Fitq2FormatError(
                f"Core pack trunk .q4rm ({fbytes:,} B) exceeds hard 16 GB RAM cap ({max_q4rm_bytes:,} B)!"
            )
        fsha = _sha256_file_stream(path)
        rel_remote = f"{prefix_clean}/{path.name}" if prefix_clean else path.name
        artifacts.append({
            "id": aid,
            "role": role,
            "required": required,
            "filename": path.name,
            "bytes": fbytes,
            "sha256": fsha,
            "relative_path": rel_remote,
        })
        total_bytes += fbytes

    if strict and missing_required:
        raise Fitq2FormatError(
            f"Strict core pack manifest emission failed; missing required Core AI role(s): {missing_required}"
        )

    manifest: Dict[str, Any] = {
        "schema": "harmony_core_pack_manifest_v1",
        "pack_id": "core_ai_v7",
        "pack_tier": "mandatory_core",
        "display_name": "Core AI (Harmony V7)",
        "version": version,
        "fitq_version": "2.0.0",
        "hf_repo": hf_repo,
        "hf_revision": hf_revision,
        "max_trunk_q4rm_bytes": max_q4rm_bytes,
        "total_bytes": total_bytes,
        "fitq2_weights_sha256": fitq2_weights_sha256,
        "artifacts": artifacts,
        "missing_required_roles": missing_required,
        "ready_for_1click_download": len(missing_required) == 0,
    }

    if out_path is not None:
        _check_not_immutable(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, out_path)
    return manifest


# =============================================================================
# 6. Built-In Self-Test & CLI
# =============================================================================

def run_self_test() -> Dict[str, Any]:
    """Run normative FORMAT.md §1.2 vector + synthetic multi-shard 3-code FITQ 2.0 -> `.q4rm` round-trip."""
    vec_res = verify_normative_weights_sha256_vector()
    rng = np.random.default_rng(20261225)
    with tempfile.TemporaryDirectory(prefix="fitq2_pack_st_") as td:
        tdp = Path(td)
        ckpt_dir = tdp / "fitq2_ckpt"
        out_q4rm = tdp / "v7_fitq2_test.q4rm"
        n_experts = 4
        hidden, inter = 64, 32
        codes_cycle = ("fq1p5", "fq2", "fq3", "fq1p5")  # exactly 3 distinct codes in layer 0

        recs: List[Dict[str, Any]] = []
        sig_in_gu = rng.integers(0, 1 << 32, size=(hidden // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": "L0.in.mlp",
            "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [hidden], "block": 32, "n": hidden},
            "part_blobs": {"bits": ("L0.in.mlp.signs", "U32", sig_in_gu.shape, sig_in_gu.tobytes())},
        })
        router_w = rng.standard_normal((n_experts, hidden)).astype(np.float32)
        recs.append({
            "name": "model.language_model.layers.0.mlp.gate.weight",
            "record": {"kind": "exact", "layer": 0, "role": "router", "shape": [n_experts, hidden], "dtype": "F32"},
            "part_blobs": {"data": ("model.language_model.layers.0.mlp.gate.weight", "F32", router_w.shape, router_w.tobytes())},
        })

        for e in range(n_experts):
            cname = codes_cycle[e]
            spec = FQ2_CODES[cname]
            sig_dn = rng.integers(0, 1 << 32, size=(inter // 32,), dtype=np.uint64).astype("<u4")
            recs.append({
                "name": f"L0.in.e{e}.dn",
                "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [inter], "block": 32, "n": inter},
                "part_blobs": {"bits": (f"L0.in.e{e}.dn.signs", "U32", sig_dn.shape, sig_dn.tobytes())},
            })
            for proj, n_r, k_c, sin_k, r_in, r_out in (
                ("gate_proj", inter, hidden, "L0.in.mlp", 32, 1),
                ("up_proj", inter, hidden, "L0.in.mlp", 32, 1),
                ("down_proj", hidden, inter, f"L0.in.e{e}.dn", 32, 32),
            ):
                tname = f"model.language_model.layers.0.mlp.experts.{e}.{proj}.weight"
                st = rng.integers(0, 1 << 32, size=(k_c // 16, n_r // 16, spec.W), dtype=np.uint64).astype("<u4")
                sr = np.linspace(0.02, 0.12, n_r, dtype="<f4")
                pblobs = {
                    "streams": (f"{tname}.streams", "U32", st.shape, st.tobytes()),
                    "s_row": (f"{tname}.s_row", "F32", sr.shape, sr.tobytes()),
                }
                if r_out > 1:
                    osig = rng.integers(0, 1 << 32, size=(n_r // 32,), dtype=np.uint64).astype("<u4")
                    pblobs["out_signs"] = (f"{tname}.out_signs", "U32", osig.shape, osig.tobytes())
                recs.append({
                    "name": tname,
                    "record": {
                        "kind": "packed",
                        "layer": 0,
                        "role": "experts",
                        "shape": [n_r, k_c],
                        "code": cname,
                        "effort": "1x",
                        "rot_in": r_in,
                        "rot_out": r_out,
                        "sign_in": sin_k,
                        "tile_order": "input_major",
                        "unit": spec.default_unit_f32,
                    },
                    "part_blobs": pblobs,
                })

        write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=2048)
        dry_rep = pack_fitq2_to_q4rm(ckpt_dir, None, max_expert_codes=3, dry_run=True)
        pack_rep = pack_fitq2_to_q4rm(ckpt_dir, out_q4rm, max_expert_codes=3, verify_bitexact=True)
        assert dry_rep["passed"] and pack_rep["passed"]
        assert pack_rep["bitexact_matrices_checked"] == n_experts * 3

    return {
        "passed": True,
        "normative_weights_sha256": vec_res["weights_sha256"],
        "expected_normative_weights_sha256": NORMATIVE_WEIGHTS_SHA256_V2,
        "bitexact_matrices_checked": pack_rep["bitexact_matrices_checked"],
        "code_hist": pack_rep["code_hist"],
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 FITQ 2.0 sharded safetensors -> .q4rm packer & verifier (zero PyTorch)."
    )
    ap.add_argument("--fitq2-dir", type=Path, default=None, help="Input FITQ 2.0 sharded safetensors checkpoint directory")
    ap.add_argument("--base", type=Path, default=None, help="Optional base .q4rm to splice trunk experts into (omit for standalone mode)")
    ap.add_argument("--out", type=Path, default=None, help="Output V7 .q4rm file path")
    ap.add_argument("--verify-only", type=Path, default=None, help="Verify a FITQ 2.0 checkpoint dir OR packed V7 .q4rm file and exit")
    ap.add_argument("--dry-run", action="store_true", help="Verify FITQ 2.0 checkpoint and project exact .q4rm size without writing")
    ap.add_argument("--verify-bitexact", action="store_true", help="Verify 0-ULP TILE32 round-trip & decoded weights after packing")
    ap.add_argument("--max-expert-codes", type=int, default=3, help="Max distinct routed-expert codes per MoE layer (default 3; 0=unlimited)")
    ap.add_argument("--ban-codes", type=str, default="", help="Comma-separated FITQ 2.0 codes to reject fail-closed (e.g. fq2p5)")
    ap.add_argument("--max-q4rm-bytes", type=int, default=V7_MAX_Q4RM_BYTES, help=f"Hard .q4rm byte ceiling (default {V7_MAX_Q4RM_BYTES})")
    ap.add_argument("--profile-label", type=str, default="Q4-RM11-FITQ2-V7", help="Quant profile string in .q4rm header")
    ap.add_argument("--pin-budget-gib", type=float, default=8.0, help="Hot expert pin hint budget in GiB (base-splice mode)")
    ap.add_argument("--tile-inmajor", action="store_true", help="Store TILE32 as [kt][r_bands][W][32] instead of default [r_bands][kt][W][32]")
    ap.add_argument("--no-crc", action="store_true", help="Skip per-expert CRC32 computation")
    ap.add_argument("--allow-partial", action="store_true", help="Allow partial FITQ 2.0 checkpoints (default: refuse)")
    ap.add_argument("--self-test", action="store_true", help="Run normative weights_sha256 vector & synthetic multi-shard pack self-test")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--emit-core-pack-manifest", type=Path, default=None, help="Emit harmony_v7_core_pack.json for Harmony Android 1-click Core AI pack")
    ap.add_argument("--trunk-q4rm", type=Path, default=None, help="Core pack trunk .q4rm path (defaults to --out when packing)")
    ap.add_argument("--engram-q4e2", type=Path, default=None, help="Core pack Engram .q4e2 path")
    ap.add_argument("--vision-q4v", type=Path, default=None, help="Core pack Vision ViT .q4v path")
    ap.add_argument("--ocr-q4ocr", type=Path, default=None, help="Core pack Arabic OCR .q4ocr path")
    ap.add_argument("--drafter-q4d", type=Path, default=None, help="Core pack DFlash2 drafter .q4d path")
    ap.add_argument("--tokenizer-q4t", type=Path, default=None, help="Core pack tokenizer .q4t path")
    ap.add_argument("--vocab-q4vp", type=Path, default=None, help="Optional FR-Spec 64K vocab .q4vp path")
    ap.add_argument("--expert-perm-q4ep", type=Path, default=None, help="Optional PMI expert perm .q4ep path")
    ap.add_argument("--hf-repo", type=str, default="MidhatN/Qwen4-35B-A3B-HexagonV81", help="Target Hugging Face repo for core pack manifest")
    ap.add_argument("--hf-revision", type=str, default="main", help="Target Hugging Face revision for core pack manifest")
    ap.add_argument("--strict-core-pack", action="store_true", help="Fail closed if any of the 6 mandatory Core AI roles is missing")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.emit_core_pack_manifest is not None and args.fitq2_dir is None:
        m = emit_v7_core_pack_manifest(
            args.emit_core_pack_manifest,
            trunk_q4rm=args.trunk_q4rm or args.out,
            engram_q4e2=args.engram_q4e2,
            vision_q4v=args.vision_q4v,
            ocr_q4ocr=args.ocr_q4ocr,
            drafter_q4d=args.drafter_q4d,
            tokenizer_q4t=args.tokenizer_q4t,
            vocab_q4vp=args.vocab_q4vp,
            expert_perm_q4ep=args.expert_perm_q4ep,
            hf_repo=args.hf_repo,
            hf_revision=args.hf_revision,
            max_q4rm_bytes=args.max_q4rm_bytes,
            strict=args.strict_core_pack,
        )
        print(json.dumps(m, indent=2, sort_keys=True))
        return 0 if (m["ready_for_1click_download"] or not args.strict_core_pack) else 1

    banned_codes = _parse_code_csv(args.ban_codes)
    if args.verify_only is not None:
        vp = args.verify_only
        if vp.is_dir() or vp.name == "fitq_manifest.json":
            reader = Fitq2CheckpointReader(vp, allow_partial=args.allow_partial, verify_all_tensors=True)
            exp_inv = discover_fitq2_experts(
                reader, max_expert_codes=args.max_expert_codes, ban_codes=banned_codes
            )
            proj = project_expert_bytes(reader, exp_inv)
            res = {
                "target": "fitq2_checkpoint",
                "passed": True,
                "summary": reader.summary,
                "max_expert_codes_cap": args.max_expert_codes,
                "ban_codes": list(banned_codes),
                "per_layer_codes": exp_inv["per_layer_codes"],
                "code_hist": exp_inv["code_hist"],
                "projected_expert_bytes": proj["total_expert_bytes"],
                "avg_expert_bpw": proj["avg_expert_bpw"],
            }
        else:
            res = verify_fitq2_q4rm(
                vp,
                max_q4rm_bytes=args.max_q4rm_bytes,
                max_expert_codes=args.max_expert_codes,
                ban_codes=banned_codes,
                sample_crc=not args.no_crc,
            )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("passed", False) else 1

    if args.fitq2_dir is None:
        build_parser().print_help()
        return 2

    res = pack_fitq2_to_q4rm(
        args.fitq2_dir,
        args.out,
        base_q4rm=args.base,
        max_expert_codes=args.max_expert_codes,
        ban_codes=banned_codes,
        max_q4rm_bytes=args.max_q4rm_bytes,
        profile_label=args.profile_label,
        pin_budget_gib=args.pin_budget_gib,
        compute_crc=not args.no_crc,
        tile_inmajor=args.tile_inmajor,
        dry_run=args.dry_run,
        verify_bitexact=args.verify_bitexact,
        allow_partial=args.allow_partial,
    )
    if args.emit_core_pack_manifest is not None and not args.dry_run:
        res["core_pack_manifest"] = emit_v7_core_pack_manifest(
            args.emit_core_pack_manifest,
            trunk_q4rm=args.trunk_q4rm or args.out,
            engram_q4e2=args.engram_q4e2,
            vision_q4v=args.vision_q4v,
            ocr_q4ocr=args.ocr_q4ocr,
            drafter_q4d=args.drafter_q4d,
            tokenizer_q4t=args.tokenizer_q4t,
            vocab_q4vp=args.vocab_q4vp,
            expert_perm_q4ep=args.expert_perm_q4ep,
            hf_repo=args.hf_repo,
            hf_revision=args.hf_revision,
            fitq2_weights_sha256=res.get("fitq2_weights_sha256"),
            max_q4rm_bytes=args.max_q4rm_bytes,
            strict=args.strict_core_pack,
        )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report_json.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, args.report_json)
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0 if res.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
