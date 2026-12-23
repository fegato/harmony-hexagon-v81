#!/usr/bin/env python3
# Copyright (c) 2026 Harmony Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline lossless HVX_P12_BF16 repacker for Harmony .q4rm containers.

Implements docs/specs/WAVE6_P12_AND_LOOPED_SPEC.md §1:
  - Reads an existing Q4RM container (V3/V4, with or without MTP / token_embd).
  - Applies the strict 6-gate qualification filter to RAM-resident dense/MTP BF16
    2D matrices (never packs token_embd O_DIRECT, lm_head, or outlier-heavy tensors).
  - Encodes qualifying matrices to exact Q4_QT_HVX_P12_BF16 (64) /
    Q4_LAYOUT_HVX_P12 (8) blobs with:
      * 128 B "P12B" header (q4_p12_mat_hdr_t)
      * Pre-replicated 256 B vlut32 tables (lut_hi_v128 + lut_lo_v128) at plane_off[5]
      * sm[N, K] with mandatory Q4_P12_FLAG_ZERO_SM_ON_15 (sm == 0x00 on code == 15)
      * ex[N, K/2] in default Q4_P12_FLAG_EX_SPLIT256 layout (zero HVX/NEON permutes)
      * CSR escapes (rowptr[N+1], ecol[nnz], ev[nnz] IEEE-754 F32)
      * Mandatory >= 128 B zeroed guard tail on every P12B blob & dense/MTP slab
  - Copies lm_head, token_embd, routed experts, and non-qualifying tensors verbatim,
    preserving 4 KiB O_DIRECT alignment and updating all offsets & IEEE CRC32s.
  - Supports --verify / --verify-bitexact (0-ULP BF16 reconstruction check with
    -0.0 -> +0.0 canonicalization) and --selftest (unit + vlut32 + container tests).

Zero heavy dependencies: Python stdlib + NumPy only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Q4RM / HVX_P12_BF16 ABI Constants (include/q4_format.h + Wave-6 Spec)
# ---------------------------------------------------------------------------

Q4_MAGIC_RM = 0x4D523451  # "Q4RM"
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096

Q4_QT_BF16 = 2
Q4_QT_HVX_P12_BF16 = 64

Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_P12 = 8

Q4_MHINT_DENSE = 0
Q4_MHINT_LM_HEAD = 1
Q4_MHINT_EMBD_ODIRECT = 2
Q4_MHINT_MTP_DENSE = 3

Q4_TID_TOKEN_EMBD = 1

Q4_P12_MAT_MAGIC = 0x42323150  # "P12B"
Q4_P12_VERSION = 1
Q4_P12_FLAG_ZERO_SM_ON_15 = 1 << 0
Q4_P12_FLAG_GUARD_TAIL_128B = 1 << 1
Q4_P12_FLAG_EX_SPLIT256 = 1 << 2
Q4_P12_FLAG_HAS_CRC32 = 1 << 3

# Exact C11 struct layouts (128 B each)
_P12_HDR_FMT = "<IHH10I16B16B16B32B"
assert struct.calcsize(_P12_HDR_FMT) == 128

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
assert struct.calcsize(_TDESC_FMT) == 128

_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
assert struct.calcsize(_EDESC_FMT) == 128

# Header field byte offsets inside q4_rm_header_t (4,096 B)
_HDR_OFF_TOTAL_BYTES = 16
_HDR_OFF_CRC32 = 24
_HDR_OFF_SEGMENTS = 192  # 16 x uint64_t (128 B)

_STREAM_CHUNK = 16 * 1024 * 1024


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def crc32_u32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def recompute_rm_header_crc32(hdr: bytearray) -> int:
    assert len(hdr) == Q4_HEADER_BYTES
    struct.pack_into("<I", hdr, _HDR_OFF_CRC32, 0)
    c = crc32_u32(hdr)
    struct.pack_into("<I", hdr, _HDR_OFF_CRC32, c)
    return c


def build_vlut32_table(lut_16: np.ndarray) -> np.ndarray:
    """Build 128-byte pre-replicated table for Hexagon V6_vlutvvb(..., Rt=0).

    Per WAVE6_P12_AND_LOOPED_SPEC.md §1.2:
      lut_v128[j] = lut_16[(j >> 1) & 15] for j in [0..127]
      -> [t0, t0, t1, t1, ..., t15, t15] x 4.
    """
    assert lut_16.shape == (16,) and lut_16.dtype == np.uint8
    idx = (np.arange(128, dtype=np.uint32) >> 1) & 15
    return np.ascontiguousarray(lut_16[idx], dtype=np.uint8)


def simulate_hvx_vlut32(codes_128: np.ndarray, lut_v128: np.ndarray) -> np.ndarray:
    """Exact Hexagon v81 V6_vlutvvb(Vu.b, Vv.b, Rt=0) software simulation.

    Each even lane j reads bank 0 at 2*code, odd lane j reads bank 1 at 2*code + 1
    (within the 32-byte replicated tile).
    """
    assert codes_128.shape[-1] == 128 and lut_v128.shape == (128,)
    c = (codes_128.astype(np.uint32) & 0x0F)
    bank = (np.arange(128, dtype=np.uint32) & 1)
    idx = (c << 1) | bank
    return lut_v128[idx]


# ---------------------------------------------------------------------------
# Core HVX_P12_BF16 Matrix Encoder & Bit-Exact Decoder
# ---------------------------------------------------------------------------

def encode_p12_bf16(
    bf16_u16: np.ndarray,
    *,
    split256: bool = True,
) -> Tuple[bytes, Dict[str, Any]]:
    """Encode a 2D finite BF16 uint16 matrix [n_rows, k_cols] into a P12B blob.

    Guarantees:
      - Canonicalizes -0.0 (0x8000) -> +0.0 (0x0000)
      - Rejects NaN / +-Inf fail-closed
      - Selects top-15 non-zero exponents (1..254) into exp_lut[0..14], exp_lut[15] = 0
      - Enforces sm == 0x00 whenever code == 15 (Q4_P12_FLAG_ZERO_SM_ON_15)
      - Exact zeros (+0.0 / canonicalized -0.0) map to code=15, sm=0x00 with 0 CSR escapes
      - Nonzero escapes (including nonzero BF16 subnormals exp==0, mant!=0) map to
        code=15, sm=0x00 plus exact CSR (rowptr, ecol, ev=F32(u16<<16))
      - Appends mandatory +128 B zeroed guard tail (Q4_P12_FLAG_GUARD_TAIL_128B)
    """
    if bf16_u16.ndim != 2 or bf16_u16.dtype != np.uint16:
        raise ValueError(f"Expected 2D uint16 BF16 array, got shape={bf16_u16.shape} dtype={bf16_u16.dtype}")

    n_rows, k_cols = int(bf16_u16.shape[0]), int(bf16_u16.shape[1])
    if split256:
        if k_cols == 0 or (k_cols % 256) != 0:
            raise ValueError(f"EX_SPLIT256 requires k_cols % 256 == 0, got k_cols={k_cols}")
    else:
        if k_cols == 0 or (k_cols % 128) != 0:
            raise ValueError(f"P12 requires k_cols % 128 == 0, got k_cols={k_cols}")

    u = np.ascontiguousarray(bf16_u16, dtype=np.uint16).copy()

    # Fail-closed check for NaN / +-Inf (exponent == 0xFF)
    exp_raw = (u >> 7) & 0xFF
    if np.any(exp_raw == 0xFF):
        bad_n = int(np.count_nonzero(exp_raw == 0xFF))
        raise ValueError(f"Non-finite BF16 values detected ({bad_n} NaN/Inf elements)")

    # Canonicalize -0.0 (0x8000) -> +0.0 (0x0000)
    neg_zero_count = int(np.count_nonzero(u == 0x8000))
    if neg_zero_count:
        u[u == 0x8000] = 0x0000

    # Histogram of non-zero normal exponents (exp in 1..254); exp==0 excluded from exp_lut[0..14]
    exp_u8 = ((u >> 7) & 0xFF).astype(np.uint8)
    nonzero_mask = (u & 0x7FFF) != 0
    hist = np.bincount(exp_u8[nonzero_mask], minlength=256)
    hist[0] = 0    # subnormals stay in CSR escape list; exp_lut[15] == 0 reserved for escape/zero
    hist[255] = 0  # non-finite already rejected

    # Select top-15 non-zero exponents (deterministic tie-break: descending count, ascending exponent)
    cand_exps = np.arange(1, 255, dtype=np.int32)
    cand_cnts = hist[1:255]
    present = cand_cnts > 0
    cand_exps = cand_exps[present]
    cand_cnts = cand_cnts[present]
    order = np.lexsort((cand_exps, -cand_cnts))
    top_exps = cand_exps[order[:15]]

    exp_lut = np.zeros(16, dtype=np.uint8)
    exp_lut[:len(top_exps)] = top_exps.astype(np.uint8)
    exp_lut[15] = 0

    lut_hi_16 = (exp_lut >> 1).astype(np.uint8)
    lut_lo_16 = ((exp_lut & 1) << 7).astype(np.uint8)
    assert exp_lut[15] == 0 and lut_hi_16[15] == 0 and lut_lo_16[15] == 0

    # Pre-replicated 256 B vlut32 tables
    lut_hi_v128 = build_vlut32_table(lut_hi_16)
    lut_lo_v128 = build_vlut32_table(lut_lo_16)

    # Map exponent -> 4-bit code in [0..15] (code 15 for zeros and escapes)
    exp_to_code = np.full(256, 15, dtype=np.uint8)
    for c_idx in range(len(top_exps)):
        exp_to_code[int(exp_lut[c_idx])] = c_idx
    codes = exp_to_code[exp_u8]
    # Exact zeros always take code 15 (already true since exp_to_code[0] == 15)

    # Build sm[n_rows, k_cols]: ((b >> 8) & 0x80) | (b & 0x7F) on code < 15, strictly 0x00 on code == 15
    sm = (((u >> 8) & 0x80) | (u & 0x7F)).astype(np.uint8)
    esc_or_zero = (codes == 15)
    sm[esc_or_zero] = 0x00

    # CSR escapes: strictly nonzero elements with code == 15 (sorted ascending by col within each row)
    esc_mask = esc_or_zero & nonzero_mask
    esc_rows, esc_cols = np.nonzero(esc_mask)
    nnz_esc = int(esc_rows.size)
    row_counts = np.bincount(esc_rows, minlength=n_rows).astype(np.uint32)
    rowptr = np.zeros(n_rows + 1, dtype=np.uint32)
    np.cumsum(row_counts, out=rowptr[1:])
    assert int(rowptr[n_rows]) == nnz_esc
    ecol = np.ascontiguousarray(esc_cols, dtype=np.uint32)
    ev_u32 = u[esc_rows, esc_cols].astype(np.uint32) << 16
    ev = np.ascontiguousarray(ev_u32.view(np.float32), dtype=np.float32)

    # Pack ex[n_rows, k_cols // 2]
    if split256:
        # Per 256-elem block b: byte j in [0..127] holds code[256*b+j] (lo4) | code[256*b+128+j] (hi4)
        c3 = codes.reshape(n_rows, k_cols // 256, 2, 128)
        ex = (c3[:, :, 0, :] | (c3[:, :, 1, :] << 4)).reshape(n_rows, k_cols // 2).astype(np.uint8)
    else:
        # Legacy even/odd interleaved: (code[2i+1] << 4) | code[2i]
        c2 = codes.reshape(n_rows, k_cols // 2, 2)
        ex = (c2[:, :, 0] | (c2[:, :, 1] << 4)).astype(np.uint8)
    ex = np.ascontiguousarray(ex, dtype=np.uint8)

    # Assemble 128B-aligned planes
    vlut_bytes = lut_hi_v128.tobytes() + lut_lo_v128.tobytes()
    assert len(vlut_bytes) == 256

    sm_raw = np.ascontiguousarray(sm, dtype=np.uint8).tobytes()
    ex_raw = ex.tobytes()
    rowptr_raw = rowptr.tobytes()
    ecol_raw = ecol.tobytes()
    ev_raw = ev.tobytes()

    vlut_off = 128
    sm_off = 384  # 128 + 256
    ex_off = align_up(sm_off + len(sm_raw), Q4_ALIGN_HVX)
    rowptr_off = align_up(ex_off + len(ex_raw), Q4_ALIGN_HVX)
    ecol_off = align_up(rowptr_off + len(rowptr_raw), Q4_ALIGN_HVX)
    ev_off = align_up(ecol_off + len(ecol_raw), Q4_ALIGN_HVX)
    guard_off = align_up(ev_off + len(ev_raw), Q4_ALIGN_HVX)
    total_bytes = guard_off + Q4_ALIGN_HVX  # Mandatory >= 128 B zeroed guard tail

    # Build payload [128 .. total_bytes)
    payload = bytearray(total_bytes - 128)

    def _put(abs_off: int, raw: bytes) -> None:
        if raw:
            rel = abs_off - 128
            payload[rel:rel + len(raw)] = raw

    _put(vlut_off, vlut_bytes)
    _put(sm_off, sm_raw)
    _put(ex_off, ex_raw)
    _put(rowptr_off, rowptr_raw)
    _put(ecol_off, ecol_raw)
    _put(ev_off, ev_raw)
    # Guard tail [guard_off - 128 .. total_bytes - 128) is already zeroed!

    crc_payload = crc32_u32(payload)
    flags = (
        Q4_P12_FLAG_ZERO_SM_ON_15
        | Q4_P12_FLAG_GUARD_TAIL_128B
        | (Q4_P12_FLAG_EX_SPLIT256 if split256 else 0)
        | Q4_P12_FLAG_HAS_CRC32
    )

    hdr_bytes = struct.pack(
        _P12_HDR_FMT,
        Q4_P12_MAT_MAGIC,
        Q4_P12_VERSION,
        flags,
        n_rows,
        k_cols,
        nnz_esc,
        sm_off,
        ex_off,
        rowptr_off,
        ecol_off,
        ev_off,
        total_bytes,
        crc_payload,
        *exp_lut.tolist(),
        *lut_hi_16.tolist(),
        *lut_lo_16.tolist(),
        *([0] * 32),
    )
    assert len(hdr_bytes) == 128
    blob = hdr_bytes + bytes(payload)
    assert len(blob) == total_bytes

    info = {
        "n_rows": n_rows,
        "k_cols": k_cols,
        "nnz_esc": nnz_esc,
        "escape_rate": nnz_esc / float(n_rows * k_cols),
        "neg_zero_canon": neg_zero_count,
        "flags": flags,
        "plane_off": [sm_off, ex_off, rowptr_off, ecol_off, ev_off, vlut_off],
        "plane_size": [len(sm_raw), len(ex_raw), len(rowptr_raw), len(ecol_raw), len(ev_raw), 256],
        "total_bytes": total_bytes,
        "raw_bf16_bytes": n_rows * k_cols * 2,
        "size_ratio": total_bytes / float(n_rows * k_cols * 2),
        "crc32_payload": crc_payload,
        "exp_lut": exp_lut.tolist(),
    }
    return blob, info


def decode_p12_bf16(
    blob: bytes | memoryview,
    *,
    use_vlut32_sim: bool = True,
    require_crc32: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode and validate a P12B blob back to exact BF16 uint16[n_rows, k_cols].

    Validates all header invariants, CRC32, ZERO_SM_ON_15, vlut32 replication,
    CSR monotonicity/bounds, and +128 B zeroed guard tail.
    """
    mv = memoryview(blob)
    if len(mv) < 384 + 128:
        raise ValueError(f"P12B blob too small: {len(mv)} B")

    unpacked = struct.unpack_from(_P12_HDR_FMT, mv, 0)
    (
        magic, version, flags,
        n_rows, k_cols, nnz_esc,
        sm_off, ex_off, rowptr_off, ecol_off, ev_off,
        total_bytes, crc_payload,
    ) = unpacked[:13]
    exp_lut = np.array(unpacked[13:29], dtype=np.uint8)
    lut_hi_16 = np.array(unpacked[29:45], dtype=np.uint8)
    lut_lo_16 = np.array(unpacked[45:61], dtype=np.uint8)
    reserved = unpacked[61:93]

    if magic != Q4_P12_MAT_MAGIC:
        raise ValueError(f"Bad P12B magic: 0x{magic:08x}")
    if version != Q4_P12_VERSION:
        raise ValueError(f"Unsupported P12B version: {version}")
    if total_bytes != len(mv):
        raise ValueError(f"P12B total_bytes mismatch: hdr={total_bytes} vs len={len(mv)}")
    if not (flags & Q4_P12_FLAG_ZERO_SM_ON_15):
        raise ValueError("Missing mandatory Q4_P12_FLAG_ZERO_SM_ON_15")
    if not (flags & Q4_P12_FLAG_GUARD_TAIL_128B):
        raise ValueError("Missing mandatory Q4_P12_FLAG_GUARD_TAIL_128B")
    if exp_lut[15] != 0 or lut_hi_16[15] != 0 or lut_lo_16[15] != 0:
        raise ValueError("exp_lut[15]/lut_hi_16[15]/lut_lo_16[15] must be 0x00")
    if any(b != 0 for b in reserved):
        raise ValueError("Non-zero bytes in P12B header reserved[32]")
    for off_name, off_val in [("sm", sm_off), ("ex", ex_off), ("rowptr", rowptr_off), ("ecol", ecol_off), ("ev", ev_off)]:
        if (off_val % Q4_ALIGN_HVX) != 0:
            raise ValueError(f"{off_name}_off={off_val} not 128B-aligned")
    if sm_off != 384:
        raise ValueError(f"Expected sm_off=384, got {sm_off}")

    if require_crc32 and not (flags & Q4_P12_FLAG_HAS_CRC32):
        raise ValueError("Missing mandatory Q4_P12_FLAG_HAS_CRC32")
    if flags & Q4_P12_FLAG_HAS_CRC32:
        got_crc = crc32_u32(mv[128:total_bytes])
        if got_crc != crc_payload:
            raise ValueError(f"P12B crc32_payload mismatch: got=0x{got_crc:08x} want=0x{crc_payload:08x}")

    # Verify +128 B zeroed guard tail past final plane (ev)
    ev_end = ev_off + nnz_esc * 4
    if total_bytes - ev_end < Q4_ALIGN_HVX:
        raise ValueError(f"P12B guard tail < 128 B: total={total_bytes}, ev_end={ev_end}")
    if any(b != 0 for b in mv[total_bytes - Q4_ALIGN_HVX:total_bytes]):
        raise ValueError("P12B final 128 B guard tail is not zeroed")

    # Verify pre-replicated vlut32 tables
    lut_hi_v128 = np.frombuffer(mv[128:256], dtype=np.uint8)
    lut_lo_v128 = np.frombuffer(mv[256:384], dtype=np.uint8)
    if not np.array_equal(lut_hi_v128, build_vlut32_table(lut_hi_16)):
        raise ValueError("lut_hi_v128 mismatch vs lut_hi_16")
    if not np.array_equal(lut_lo_v128, build_vlut32_table(lut_lo_16)):
        raise ValueError("lut_lo_v128 mismatch vs lut_lo_16")

    sm = np.frombuffer(mv[sm_off:sm_off + n_rows * k_cols], dtype=np.uint8).reshape(n_rows, k_cols)
    ex = np.frombuffer(mv[ex_off:ex_off + n_rows * (k_cols // 2)], dtype=np.uint8).reshape(n_rows, k_cols // 2)
    rowptr = np.frombuffer(mv[rowptr_off:rowptr_off + (n_rows + 1) * 4], dtype=np.uint32)
    ecol = np.frombuffer(mv[ecol_off:ecol_off + nnz_esc * 4], dtype=np.uint32)
    ev = np.frombuffer(mv[ev_off:ev_off + nnz_esc * 4], dtype=np.float32)

    if int(rowptr[0]) != 0 or int(rowptr[n_rows]) != nnz_esc:
        raise ValueError(f"Invalid CSR rowptr endpoints: [0]={rowptr[0]}, [N]={rowptr[n_rows]}, nnz={nnz_esc}")
    if np.any(rowptr[1:] < rowptr[:-1]):
        raise ValueError("Non-monotonic CSR rowptr")
    if nnz_esc and int(np.max(ecol)) >= k_cols:
        raise ValueError(f"CSR ecol out of bounds: max={np.max(ecol)} >= k_cols={k_cols}")

    split256 = bool(flags & Q4_P12_FLAG_EX_SPLIT256)
    if split256:
        nb = k_cols // 256
        ex_b = ex.reshape(n_rows, nb, 128)
        lo_c = (ex_b & 0x0F).astype(np.uint8)
        hi_c = ((ex_b >> 4) & 0x0F).astype(np.uint8)
        codes = np.empty((n_rows, nb, 2, 128), dtype=np.uint8)
        codes[:, :, 0, :] = lo_c
        codes[:, :, 1, :] = hi_c
        codes = codes.reshape(n_rows, k_cols)
    else:
        codes = np.empty((n_rows, k_cols), dtype=np.uint8)
        codes[:, 0::2] = ex & 0x0F
        codes[:, 1::2] = (ex >> 4) & 0x0F

    # Enforce ZERO_SM_ON_15 invariant
    if np.any(sm[codes == 15] != 0):
        raise ValueError("ZERO_SM_ON_15 violation: non-zero sm byte on code==15 lane")

    if use_vlut32_sim:
        c128 = codes.reshape(-1, 128)
        hi_lut = simulate_hvx_vlut32(c128, lut_hi_v128).reshape(n_rows, k_cols)
        lo_lut = simulate_hvx_vlut32(c128, lut_lo_v128).reshape(n_rows, k_cols)
    else:
        hi_lut = lut_hi_16[codes]
        lo_lut = lut_lo_16[codes]

    hi_b = ((sm & 0x80) | hi_lut).astype(np.uint16)
    lo_b = ((sm & 0x7F) | lo_lut).astype(np.uint16)
    out_u16 = (hi_b << 8) | lo_b

    # Apply CSR escapes (ev is exact BF16 << 16 in FP32)
    if nnz_esc:
        ev_u32 = ev.view(np.uint32)
        if np.any((ev_u32 & 0xFFFF) != 0):
            raise ValueError("CSR ev float32 has non-zero low 16 bits (not exact BF16)")
        ev_bf16 = (ev_u32 >> 16).astype(np.uint16)
        row_lens = np.diff(rowptr)
        rows_idx = np.repeat(np.arange(n_rows, dtype=np.uint32), row_lens)
        # Verify strictly ascending ecol per row
        for r in np.nonzero(row_lens > 1)[0]:
            s0, s1 = int(rowptr[r]), int(rowptr[r + 1])
            if np.any(ecol[s0 + 1:s1] <= ecol[s0:s1 - 1]):
                raise ValueError(f"CSR ecol not strictly ascending in row {r}")
        if np.any(out_u16[rows_idx, ecol] != 0):
            raise ValueError("CSR escape overlaps non-zero dense lane")
        out_u16[rows_idx, ecol] = ev_bf16

    meta = {
        "n_rows": n_rows,
        "k_cols": k_cols,
        "nnz_esc": nnz_esc,
        "flags": flags,
        "total_bytes": total_bytes,
    }
    return out_u16, meta


def p12_dot_ref_f32(blob: bytes | memoryview, x_f32: np.ndarray) -> np.ndarray:
    """Reference FP32 GEMV matching arm23b q4_p12_dot_ref_f32 (dense + CSR epilogue)."""
    u16, _ = decode_p12_bf16(blob, use_vlut32_sim=True)
    w_f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return (w_f32 @ x_f32.astype(np.float32)).astype(np.float32)


# ---------------------------------------------------------------------------
# Full .q4rm Streaming Repacker
# ---------------------------------------------------------------------------

def _stream_copy(src_f, dst_f, src_off: int, nbytes: int) -> None:
    src_f.seek(src_off)
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF copying {nbytes} B from offset {src_off}")
        dst_f.write(chunk)
        rem -= len(chunk)


def _pad_to_guard_page(dst_f, min_guard_bytes: int = Q4_ALIGN_HVX) -> int:
    """Pad dst_f with zeros to next 4 KiB boundary, guaranteeing >= min_guard_bytes zero slack."""
    pos = dst_f.tell()
    target = align_up(pos + min_guard_bytes, Q4_ALIGN_PAGE)
    pad = target - pos
    if pad > 0:
        dst_f.write(b"\x00" * pad)
    return target


def repack_q4rm_p12(
    in_path: Path,
    out_path: Path,
    *,
    min_bytes: int = 65536,
    max_esc_rate: float = 0.01,
    max_size_ratio: float = 0.85,
    allow_k128: bool = False,
    verify_bitexact: bool = False,
    report_json: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    in_size = in_path.stat().st_size

    with in_path.open("rb") as fin:
        hdr = bytearray(fin.read(Q4_HEADER_BYTES))
        if len(hdr) != Q4_HEADER_BYTES:
            raise ValueError(f"Short Q4RM header: {len(hdr)} B")
        magic, version, hdr_bytes, hdr_flags, old_total, old_crc, def_layout = struct.unpack_from("<IIIIQII", hdr, 0)
        if magic != Q4_MAGIC_RM or version != Q4_FORMAT_VERSION or hdr_bytes != Q4_HEADER_BYTES:
            raise ValueError(f"Invalid Q4RM header: magic=0x{magic:08x} ver=0x{version:08x} hb={hdr_bytes}")
        if old_total != in_size:
            raise ValueError(f"Q4RM size mismatch: hdr={old_total} vs file={in_size}")

        # Verify input header CRC32 if populated
        if old_crc != 0:
            chk = bytearray(hdr)
            struct.pack_into("<I", chk, _HDR_OFF_CRC32, 0)
            if crc32_u32(chk) != old_crc:
                raise ValueError("Input Q4RM header CRC32 mismatch")

        (
            tdir_off, t_cnt, edir_off, e_cnt,
            meta_off, meta_len,
            dense_off, dense_len,
            lm_off, lm_len,
            embd_off, embd_len,
            exp_off, exp_len,
            mtp_off, mtp_len,
        ) = struct.unpack_from("<16Q", hdr, _HDR_OFF_SEGMENTS)

        fin.seek(tdir_off)
        old_traw = fin.read(t_cnt * 128)
        if len(old_traw) != t_cnt * 128:
            raise ValueError("Truncated tensor_dir")

        old_eraw = b""
        if e_cnt > 0:
            fin.seek(edir_off)
            old_eraw = fin.read(e_cnt * 128)
            if len(old_eraw) != e_cnt * 128:
                raise ValueError("Truncated expert_dir")

        meta_raw = b""
        if meta_off > 0 and meta_len > 0:
            fin.seek(meta_off)
            meta_raw = fin.read(meta_len)

        # Parse all tensor descriptors
        tdescs: List[List[Any]] = [
            list(struct.unpack_from(_TDESC_FMT, old_traw, i * 128))
            for i in range(t_cnt)
        ]
        edescs: List[List[Any]] = [
            list(struct.unpack_from(_EDESC_FMT, old_eraw, i * 128))
            for i in range(e_cnt)
        ]

        # Classify tensor descriptors by region_hint
        dense_idx = [i for i, td in enumerate(tdescs) if td[21] == Q4_MHINT_DENSE]
        lm_idx = [i for i, td in enumerate(tdescs) if td[21] == Q4_MHINT_LM_HEAD]
        embd_idx = [i for i, td in enumerate(tdescs) if td[21] == Q4_MHINT_EMBD_ODIRECT]
        mtp_dense_idx = [i for i, td in enumerate(tdescs) if td[21] == Q4_MHINT_MTP_DENSE]
        other_idx = [i for i, td in enumerate(tdescs) if td[21] not in (0, 1, 2, 3)]
        if other_idx:
            raise ValueError(f"Unsupported region_hint values in Q4RM: {sorted({tdescs[i][21] for i in other_idx})}")

        # Partition experts into trunk experts vs MTP experts using original segment bounds
        trunk_e_idx: List[int] = []
        mtp_e_idx: List[int] = []
        for ei, ed in enumerate(edescs):
            efo = ed[0]
            if mtp_len > 0 and efo >= mtp_off and efo < mtp_off + mtp_len:
                mtp_e_idx.append(ei)
            else:
                trunk_e_idx.append(ei)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        new_tdir_off = Q4_HEADER_BYTES
        new_edir_off = align_up(new_tdir_off + t_cnt * 128, Q4_ALIGN_PAGE)
        new_dense_off = align_up(new_edir_off + e_cnt * 128, Q4_ALIGN_PAGE)

        packed_records: List[Dict[str, Any]] = []
        skipped_bf16: List[Dict[str, Any]] = []
        total_bf16_raw = 0
        total_p12_bytes = 0
        verified_count = 0

        def _emit_tensor_group(indices: List[int], fout) -> None:
            nonlocal total_bf16_raw, total_p12_bytes, verified_count
            # Keep original file_offset order
            for i in sorted(indices, key=lambda idx: tdescs[idx][0]):
                td = tdescs[i]
                fo, bs = td[0], td[1]
                k_cols, n_rows = td[2], td[3]
                t_flags = td[18]
                hint, tid, lid, qt, fwht_bs = td[21], td[22], td[23], td[24], td[25]
                layout, n_dims = td[26], td[27]

                # Align output position
                align_req = Q4_ALIGN_PAGE if (t_flags & (1 << 4)) else Q4_ALIGN_HVX
                cur = fout.tell()
                aligned = align_up(cur, align_req)
                if aligned > cur:
                    fout.write(b"\x00" * (aligned - cur))
                new_fo = fout.tell()

                # Evaluate 6-gate qualification filter
                skip_reason: Optional[str] = None
                if qt != Q4_QT_BF16 or layout != Q4_LAYOUT_ROW_MAJOR or n_dims != 2:
                    skip_reason = "not_2d_rowmajor_bf16"
                elif hint not in (Q4_MHINT_DENSE, Q4_MHINT_MTP_DENSE) or tid == Q4_TID_TOKEN_EMBD:
                    skip_reason = "disallowed_region_or_embd"
                else:
                    raw_logical = n_rows * k_cols * 2
                    if raw_logical < min_bytes:
                        skip_reason = f"below_min_bytes({raw_logical}<{min_bytes})"
                    elif (k_cols % 256) != 0 and not (allow_k128 and (k_cols % 128) == 0):
                        skip_reason = f"k_not_aligned({k_cols})"

                if skip_reason is None:
                    fin.seek(fo)
                    raw_bytes = fin.read(n_rows * k_cols * 2)
                    bf16_u16 = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(n_rows, k_cols)
                    use_split256 = (k_cols % 256) == 0
                    try:
                        blob, info = encode_p12_bf16(bf16_u16, split256=use_split256)
                    except ValueError as exc:
                        skip_reason = f"encode_rejected({exc})"
                        blob = b""
                        info = {}

                    if skip_reason is None:
                        if info["escape_rate"] > max_esc_rate:
                            skip_reason = f"esc_rate({info['escape_rate']:.5f}>{max_esc_rate})"
                        elif info["size_ratio"] > max_size_ratio:
                            skip_reason = f"size_ratio({info['size_ratio']:.4f}>{max_size_ratio})"

                    if skip_reason is None:
                        if verify_bitexact:
                            dec_u16, _ = decode_p12_bf16(blob, use_vlut32_sim=True)
                            expected_u16 = bf16_u16.copy()
                            expected_u16[expected_u16 == 0x8000] = 0x0000
                            mism = int(np.count_nonzero(dec_u16 != expected_u16))
                            if mism != 0:
                                raise RuntimeError(
                                    f"BIT-EXACT VERIFY FAILED on tid={tid} layer={lid}: {mism} mismatches!"
                                )
                            verified_count += 1

                        fout.write(blob)
                        # Update q4_tensor_desc_t in place
                        td[0] = new_fo
                        td[1] = len(blob)
                        td[6:12] = info["plane_off"]
                        td[12:18] = info["plane_size"]
                        td[19] = 0  # fwht_seed
                        td[20] = crc32_u32(blob)
                        td[24] = Q4_QT_HVX_P12_BF16
                        td[25] = 0  # fwht_block_size
                        td[26] = Q4_LAYOUT_HVX_P12
                        td[28] = 6  # n_planes
                        td[29] = 0  # scale_dtype
                        td[30] = 256 if use_split256 else 128  # group_size
                        td[31] = 0  # scale_exp_bias
                        td[32] = 0  # swizzle_id

                        total_bf16_raw += bs
                        total_p12_bytes += len(blob)
                        packed_records.append({
                            "index": i,
                            "layer_id": lid,
                            "tensor_id": tid,
                            "region_hint": hint,
                            "shape": [n_rows, k_cols],
                            "raw_bytes": bs,
                            "p12_bytes": len(blob),
                            "saved_bytes": bs - len(blob),
                            "escape_rate": round(info["escape_rate"], 6),
                            "nnz_esc": info["nnz_esc"],
                            "split256": use_split256,
                            "neg_zero_canon": info["neg_zero_canon"],
                        })
                        continue
                    else:
                        skipped_bf16.append({
                            "index": i,
                            "layer_id": lid,
                            "tensor_id": tid,
                            "region_hint": hint,
                            "shape": [n_rows, k_cols],
                            "raw_bytes": bs,
                            "reason": skip_reason,
                        })
                elif qt == Q4_QT_BF16:
                    skipped_bf16.append({
                        "index": i,
                        "layer_id": lid,
                        "tensor_id": tid,
                        "region_hint": hint,
                        "shape": [n_rows, k_cols],
                        "raw_bytes": bs,
                        "reason": skip_reason,
                    })

                # Verbatim copy
                _stream_copy(fin, fout, fo, bs)
                td[0] = new_fo

        with out_path.open("wb") as fout:
            # Reserve header + tensor_dir + expert_dir up to new_dense_off
            fout.write(b"\x00" * new_dense_off)

            # 1. Dense trunk segment (with mandatory >=128 B zeroed guard slack padded to 4 KiB)
            _emit_tensor_group(dense_idx, fout)
            dense_end = _pad_to_guard_page(fout, Q4_ALIGN_HVX)
            new_dense_len = dense_end - new_dense_off

            # 2. LM head segment (verbatim, 4 KiB aligned)
            new_lm_off = fout.tell()
            new_lm_len = lm_len
            if lm_len > 0:
                _stream_copy(fin, fout, lm_off, lm_len)
                lm_delta = new_lm_off - lm_off
                for i in lm_idx:
                    tdescs[i][0] += lm_delta
                    if tdescs[i][24] == Q4_QT_BF16:
                        skipped_bf16.append({
                            "index": i,
                            "layer_id": tdescs[i][23],
                            "tensor_id": tdescs[i][22],
                            "region_hint": tdescs[i][21],
                            "shape": [tdescs[i][3], tdescs[i][2]],
                            "raw_bytes": tdescs[i][1],
                            "reason": "disallowed_region_or_embd(lm_head)",
                        })
                lm_end = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if lm_end > fout.tell():
                    fout.write(b"\x00" * (lm_end - fout.tell()))
                new_lm_len = lm_end - new_lm_off
            else:
                new_lm_off = 0

            # 3. Token embedding segment (verbatim O_DIRECT 4 KiB aligned, NEVER P12-packed)
            new_embd_off = fout.tell()
            new_embd_len = embd_len
            if embd_len > 0:
                _stream_copy(fin, fout, embd_off, embd_len)
                embd_delta = new_embd_off - embd_off
                for i in embd_idx:
                    tdescs[i][0] += embd_delta
                    if tdescs[i][24] == Q4_QT_BF16:
                        skipped_bf16.append({
                            "index": i,
                            "layer_id": tdescs[i][23],
                            "tensor_id": tdescs[i][22],
                            "region_hint": tdescs[i][21],
                            "shape": [tdescs[i][3], tdescs[i][2]],
                            "raw_bytes": tdescs[i][1],
                            "reason": "disallowed_region_or_embd(token_embd_odirect)",
                        })
                embd_end = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if embd_end > fout.tell():
                    fout.write(b"\x00" * (embd_end - fout.tell()))
                new_embd_len = embd_end - new_embd_off
            else:
                new_embd_off = 0

            # 4. Trunk routed experts (verbatim 4 KiB aligned)
            new_exp_off = fout.tell()
            new_exp_len = exp_len
            if exp_len > 0:
                _stream_copy(fin, fout, exp_off, exp_len)
                exp_delta = new_exp_off - exp_off
                for ei in trunk_e_idx:
                    edescs[ei][0] += exp_delta
                exp_end = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if exp_end > fout.tell():
                    fout.write(b"\x00" * (exp_end - fout.tell()))
                new_exp_len = exp_end - new_exp_off
            else:
                new_exp_off = 0

            # 5. Optional blk.40 MTP region (MTP dense tensors + guard slack + MTP routed experts)
            new_mtp_off = 0
            new_mtp_len = 0
            if mtp_len > 0 or mtp_dense_idx or mtp_e_idx:
                new_mtp_off = fout.tell()
                _emit_tensor_group(mtp_dense_idx, fout)
                mtp_exp_start = _pad_to_guard_page(fout, Q4_ALIGN_HVX)
                if mtp_e_idx:
                    old_mtp_exp_min = min(edescs[ei][0] for ei in mtp_e_idx)
                    old_mtp_exp_end = max(edescs[ei][0] + edescs[ei][1] for ei in mtp_e_idx)
                    _stream_copy(fin, fout, old_mtp_exp_min, old_mtp_exp_end - old_mtp_exp_min)
                    mtp_exp_delta = mtp_exp_start - old_mtp_exp_min
                    for ei in mtp_e_idx:
                        edescs[ei][0] += mtp_exp_delta
                    mtp_end = align_up(fout.tell(), Q4_ALIGN_PAGE)
                    if mtp_end > fout.tell():
                        fout.write(b"\x00" * (mtp_end - fout.tell()))
                else:
                    mtp_end = mtp_exp_start
                new_mtp_len = mtp_end - new_mtp_off

            # 6. Meta JSON (preserve original + record p12_repack summary if JSON object)
            new_meta_off = 0
            new_meta_len = 0
            if meta_raw:
                try:
                    mobj = json.loads(meta_raw.decode("utf-8"))
                    if isinstance(mobj, dict):
                        mobj["p12_repack"] = {
                            "version": Q4_P12_VERSION,
                            "packed_tensors": len(packed_records),
                            "raw_bf16_bytes": total_bf16_raw,
                            "p12_bytes": total_p12_bytes,
                            "saved_bytes": total_bf16_raw - total_p12_bytes,
                        }
                        out_meta = json.dumps(mobj, separators=(",", ":")).encode("utf-8")
                    else:
                        out_meta = meta_raw
                except Exception:
                    out_meta = meta_raw
                new_meta_off = align_up(fout.tell(), Q4_ALIGN_PAGE)
                if new_meta_off > fout.tell():
                    fout.write(b"\x00" * (new_meta_off - fout.tell()))
                fout.write(out_meta)
                new_meta_len = len(out_meta)

            total_file_bytes = align_up(fout.tell(), Q4_ALIGN_PAGE)
            if total_file_bytes > fout.tell():
                fout.write(b"\x00" * (total_file_bytes - fout.tell()))

            # Write updated tensor_dir & expert_dir
            fout.seek(new_tdir_off)
            for td in tdescs:
                fout.write(struct.pack(_TDESC_FMT, *td))
            if edescs:
                fout.seek(new_edir_off)
                for ed in edescs:
                    fout.write(struct.pack(_EDESC_FMT, *ed))

            # Patch header total_file_bytes, segment table, and header_crc32
            struct.pack_into("<Q", hdr, _HDR_OFF_TOTAL_BYTES, total_file_bytes)
            struct.pack_into(
                "<16Q",
                hdr,
                _HDR_OFF_SEGMENTS,
                new_tdir_off, t_cnt,
                new_edir_off, e_cnt,
                new_meta_off, new_meta_len,
                new_dense_off, new_dense_len,
                new_lm_off, new_lm_len,
                new_embd_off, new_embd_len,
                new_exp_off, new_exp_len,
                new_mtp_off, new_mtp_len,
            )
            new_hcrc = recompute_rm_header_crc32(hdr)
            fout.seek(0)
            fout.write(hdr)

    elapsed = round(time.time() - t0, 2)
    report = {
        "in_path": str(in_path),
        "out_path": str(out_path),
        "in_bytes": in_size,
        "out_bytes": total_file_bytes,
        "net_saved_bytes": in_size - total_file_bytes,
        "dense_old_bytes": dense_len,
        "dense_new_bytes": new_dense_len,
        "dense_saved_bytes": dense_len - new_dense_len,
        "packed_count": len(packed_records),
        "skipped_bf16_count": len(skipped_bf16),
        "raw_bf16_packed_bytes": total_bf16_raw,
        "p12_packed_bytes": total_p12_bytes,
        "p12_saved_bytes": total_bf16_raw - total_p12_bytes,
        "verified_bitexact_count": verified_count,
        "header_crc32": f"0x{new_hcrc:08x}",
        "elapsed_sec": elapsed,
        "packed_tensors": packed_records,
        "skipped_bf16": skipped_bf16,
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[P12] Repacked {in_path.name} -> {out_path.name} in {elapsed}s: "
        f"packed={len(packed_records)} BF16 mats ({total_bf16_raw / 1048576:.2f} -> {total_p12_bytes / 1048576:.2f} MiB, "
        f"saved={(total_bf16_raw - total_p12_bytes) / 1048576:.2f} MiB), "
        f"skipped_bf16={len(skipped_bf16)}, verify_bitexact={verified_count}/{len(packed_records)} (0-ULP)"
    )
    return report


# ---------------------------------------------------------------------------
# Built-In Comprehensive Self-Test (--selftest)
# ---------------------------------------------------------------------------

def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    rb = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rb) >> 16).astype(np.uint16)


def _make_synthetic_q4rm(path: Path) -> Tuple[Path, Dict[str, np.ndarray]]:
    """Build a minimal valid Q4RM container covering all 6 qualification gates + verbatim segments."""
    rng = np.random.default_rng(20261213)
    tensors_spec: List[Tuple[int, int, int, int, int, int, int, bytes]] = []
    ground_truth: Dict[str, np.ndarray] = {}

    # 1. Qualifying dense BF16 [256, 256] (128 KiB, normal N(0,0.03) + explicit zeros & -0.0 & subnormals)
    w_ok = _f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(256, 256)).astype(np.float32))
    w_ok[0, 0] = 0x0000  # +0.0
    w_ok[0, 1] = 0x8000  # -0.0 (must normalize to +0.0)
    w_ok[1, 5] = 0x0001  # smallest positive BF16 subnormal (escape!)
    w_ok[1, 9] = 0x807F  # largest negative BF16 subnormal (escape!)
    w_ok[2, 17] = 0x4580  # large outlier exponent (escape!)
    ground_truth["dense_ok"] = w_ok.copy()
    tensors_spec.append((Q4_MHINT_DENSE, 12, 0, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 256, w_ok.tobytes()))

    # 2. Non-qualifying dense BF16: < 64 KiB ([64, 256] = 32 KiB) -> Gate 3 skip
    w_small = _f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(64, 256)).astype(np.float32))
    tensors_spec.append((Q4_MHINT_DENSE, 29, 0, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 64, w_small.tobytes()))

    # 3. Non-qualifying dense BF16: K % 256 != 0 ([256, 128] = 64 KiB) -> Gate 4 skip
    w_k128 = _f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(256, 128)).astype(np.float32))
    tensors_spec.append((Q4_MHINT_DENSE, 16, 0, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 128, 256, w_k128.tobytes()))

    # 4. Non-qualifying dense BF16: > 1% escape rate (20 equal-weight exponents, 25% escape) -> Gate 5 skip
    exps_20 = rng.integers(100, 120, size=(256, 256), dtype=np.uint16)
    mants = rng.integers(0, 128, size=(256, 256), dtype=np.uint16)
    signs = rng.integers(0, 2, size=(256, 256), dtype=np.uint16)
    w_high_esc = (signs << 15) | (exps_20 << 7) | mants
    tensors_spec.append((Q4_MHINT_DENSE, 30, 0, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 256, w_high_esc.tobytes()))

    # 5. Non-BF16 dense tensor (F32 norm [256]) -> Gate 1 skip
    w_norm = rng.normal(1.0, 0.05, size=(256,)).astype(np.float32)
    tensors_spec.append((Q4_MHINT_DENSE, 10, 0, 0, Q4_LAYOUT_ROW_MAJOR, 256, 1, w_norm.tobytes()))

    # 6. LM head BF16 ([256, 256]) -> Gate 2 skip (Q4_MHINT_LM_HEAD verbatim)
    w_lm = _f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32))
    ground_truth["lm_head"] = w_lm.copy()
    tensors_spec.append((Q4_MHINT_LM_HEAD, 2, 0xFFFF, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 256, w_lm.tobytes()))

    # 7. token_embd BF16 ([256, 256]) -> Gate 2 skip (Q4_MHINT_EMBD_ODIRECT verbatim!)
    w_embd = _f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(256, 256)).astype(np.float32))
    ground_truth["token_embd"] = w_embd.copy()
    tensors_spec.append((Q4_MHINT_EMBD_ODIRECT, Q4_TID_TOKEN_EMBD, 0xFFFF, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 256, w_embd.tobytes()))

    # 8. Qualifying MTP dense BF16 ([256, 256]) -> MUST pack!
    w_mtp = _f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(256, 256)).astype(np.float32))
    ground_truth["mtp_ok"] = w_mtp.copy()
    tensors_spec.append((Q4_MHINT_MTP_DENSE, 82, 40, Q4_QT_BF16, Q4_LAYOUT_ROW_MAJOR, 256, 256, w_mtp.tobytes()))

    t_cnt = len(tensors_spec)
    e_cnt = 4  # 3 trunk experts spanning all 4 FITQ codes {t2=60, t2p5=61, t3=62, t4=63} + 1 MTP expert
    tdir_off = Q4_HEADER_BYTES
    edir_off = align_up(tdir_off + t_cnt * 128, Q4_ALIGN_PAGE)
    dense_off = align_up(edir_off + e_cnt * 128, Q4_ALIGN_PAGE)

    tdescs = []
    edescs = []
    with path.open("wb") as f:
        f.write(b"\x00" * dense_off)

        def write_t(spec):
            hint, tid, lid, qt, lay, k_cols, n_rows, raw = spec
            nd = 1 if n_rows == 1 else 2
            al = Q4_ALIGN_PAGE if hint in (Q4_MHINT_LM_HEAD, Q4_MHINT_EMBD_ODIRECT) else Q4_ALIGN_HVX
            cur = f.tell()
            pos = align_up(cur, al)
            if pos > cur:
                f.write(b"\x00" * (pos - cur))
            f.write(raw)
            pad_end = align_up(len(raw), al)
            if pad_end > len(raw):
                f.write(b"\x00" * (pad_end - len(raw)))
            tflags = (1 << 4) if al == Q4_ALIGN_PAGE else 0
            td = [
                pos, pad_end,
                k_cols, n_rows if nd == 2 else 1, 1, 1,
                0, 0, 0, 0, 0, 0,
                len(raw), 0, 0, 0, 0, 0,
                tflags, 0, crc32_u32(raw), hint,
                tid, lid, qt, 0,
                lay, nd, 1, 0,
                1, 0, 0,
                *([0] * 14),
            ]
            tdescs.append(td)

        for sp in tensors_spec:
            if sp[0] == Q4_MHINT_DENSE:
                write_t(sp)
        dense_end = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (dense_end - f.tell()))
        dense_len = dense_end - dense_off

        lm_off = f.tell()
        for sp in tensors_spec:
            if sp[0] == Q4_MHINT_LM_HEAD:
                write_t(sp)
        lm_end = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (lm_end - f.tell()))
        lm_len = lm_end - lm_off

        embd_off = f.tell()
        for sp in tensors_spec:
            if sp[0] == Q4_MHINT_EMBD_ODIRECT:
                write_t(sp)
        embd_end = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (embd_end - f.tell()))
        embd_len = embd_end - embd_off

        # 3 trunk experts spanning all 4 FITQ codes {t2=60, t2p5=61, t3=62, t4=63} (4096 B each)
        exp_off = f.tell()
        trunk_exp_specs = [
            (0xA5, 60, 60, 60),  # t2 / t2 / t2
            (0xB6, 61, 62, 63),  # t2p5 / t3 / t4 (mixed 4-code)
            (0xC7, 63, 61, 62),  # t4 / t2p5 / t3 (mixed 4-code)
        ]
        for byte_v, gq, uq, dq in trunk_exp_specs:
            eo = f.tell()
            eblob = bytes([byte_v] * 4096)
            f.write(eblob)
            edescs.append([eo, 4096, 4096, 0, 1024, 1024, 1024, 2048, 2048,
                           *([0] * 15), gq, uq, dq, 512, 7, 0, 0, 0, 0, 0.5, crc32_u32(eblob)])
        exp_len = len(trunk_exp_specs) * 4096

        # MTP dense + 1 MTP expert (4096 B, mixed t2p5/t3/t4)
        mtp_off = f.tell()
        for sp in tensors_spec:
            if sp[0] == Q4_MHINT_MTP_DENSE:
                write_t(sp)
        mtp_exp_off = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (mtp_exp_off - f.tell()))
        exp_blob1 = bytes([0x5A] * 4096)
        f.write(exp_blob1)
        mtp_end = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (mtp_end - f.tell()))
        mtp_len = mtp_end - mtp_off
        edescs.append([mtp_exp_off, 4096, 4096, 0, 1024, 1024, 1024, 2048, 2048,
                       *([0] * 15), 61, 62, 63, 512, 7, 0, 0, 0, 0, 0.5, crc32_u32(exp_blob1)])

        meta_off = f.tell()
        meta_raw = b'{"model":"selftest-q4rm"}'
        f.write(meta_raw)
        tot = align_up(f.tell(), Q4_ALIGN_PAGE)
        f.write(b"\x00" * (tot - f.tell()))

        f.seek(tdir_off)
        for td in tdescs:
            f.write(struct.pack(_TDESC_FMT, *td))
        f.seek(edir_off)
        for ed in edescs:
            f.write(struct.pack(_EDESC_FMT, *ed))

        hdr = bytearray(Q4_HEADER_BYTES)
        struct.pack_into("<IIIIQII", hdr, 0, Q4_MAGIC_RM, Q4_FORMAT_VERSION, Q4_HEADER_BYTES, 0, tot, 0, 7)
        struct.pack_into(
            "<16Q", hdr, _HDR_OFF_SEGMENTS,
            tdir_off, t_cnt, edir_off, e_cnt,
            meta_off, len(meta_raw),
            dense_off, dense_len, lm_off, lm_len, embd_off, embd_len,
            exp_off, exp_len, mtp_off, mtp_len,
        )
        recompute_rm_header_crc32(hdr)
        f.seek(0)
        f.write(hdr)

    return path, ground_truth


def run_selftest() -> int:
    print("[SELFTEST] Running pack_p12_q4rm.py verification suite...")
    rng = np.random.default_rng(42)

    # 1. Exact BF16 bit-level round-trip on random + zeros + -0.0 + subnormals + bimodal exponents
    w = _f32_to_bf16_u16(rng.normal(0.0, 0.04, size=(256, 512)).astype(np.float32))
    # Inject bimodal spike (2% of second mode inside top-15 + 0.2% extreme outlier escapes)
    w[10:15, :50] = 0x3F80  # 1.0 (exp 127)
    w[20:25, :50] = 0x4300  # 128.0 (exp 134, bimodal)
    w[0, :64] = 0x0000      # exact +0.0
    w[1, :64] = 0x8000      # exact -0.0 -> must normalize to +0.0 with 0 CSR escapes!
    w[2, :16] = np.arange(0x0001, 0x0011, dtype=np.uint16)  # positive BF16 subnormals
    w[3, :16] = np.arange(0x8001, 0x8011, dtype=np.uint16)  # negative BF16 subnormals
    w[4, 0] = 0x7F7F        # max finite BF16
    w[4, 1] = 0xFF7F        # min finite BF16

    blob, info = encode_p12_bf16(w, split256=True)
    dec_u16, _ = decode_p12_bf16(blob, use_vlut32_sim=True)
    expected = w.copy()
    expected[expected == 0x8000] = 0x0000
    assert np.array_equal(dec_u16, expected), "EX_SPLIT256 0-ULP mismatch!"
    assert info["neg_zero_canon"] >= 64
    assert info["size_ratio"] < 0.80, f"Expected <0.80x size ratio, got {info['size_ratio']}"

    # Verify FP32 dot product matches BF16 reference at 0-ULP
    x = rng.normal(0.0, 1.0, size=(512,)).astype(np.float32)
    y_p12 = p12_dot_ref_f32(blob, x)
    y_ref = ((expected.astype(np.uint32) << 16).view(np.float32) @ x).astype(np.float32)
    assert np.array_equal(y_p12.view(np.uint32), y_ref.view(np.uint32)), "GEMV dot product not 0-ULP exact!"
    print(f"  [PASS] 1. EX_SPLIT256 random+zeros+-0.0+subnormals+bimodal: 0-ULP, ratio={info['size_ratio']:.4f}, esc={info['escape_rate']*100:.3f}%")

    # 2. All-zero matrix (nnz_esc == 0, still >=128 B zero guard tail)
    w_zero = np.full((128, 256), 0x8000, dtype=np.uint16)  # all -0.0
    blob_z, info_z = encode_p12_bf16(w_zero, split256=True)
    dec_z, _ = decode_p12_bf16(blob_z, use_vlut32_sim=True)
    assert info_z["nnz_esc"] == 0 and np.all(dec_z == 0)
    print("  [PASS] 2. All -0.0 matrix -> canonical +0.0 with nnz_esc=0")

    # 3. Legacy interleaved EX_SPLIT256=0 mode on K=128
    w_128 = _f32_to_bf16_u16(rng.normal(0.0, 0.03, size=(64, 128)).astype(np.float32))
    blob_128, info_128 = encode_p12_bf16(w_128, split256=False)
    dec_128, _ = decode_p12_bf16(blob_128, use_vlut32_sim=True)
    exp_128 = w_128.copy()
    exp_128[exp_128 == 0x8000] = 0x0000
    assert np.array_equal(dec_128, exp_128)
    assert (info_128["flags"] & Q4_P12_FLAG_EX_SPLIT256) == 0
    print("  [PASS] 3. Interleaved EX_SPLIT256=0 (K=128) round-trip 0-ULP")

    # 4. Fail-closed negative checks: K%256!=0 under SPLIT256, NaN/Inf rejection
    try:
        encode_p12_bf16(w_128, split256=True)
        raise AssertionError("Should have rejected K=128 under EX_SPLIT256")
    except ValueError:
        pass
    w_nan = w_128.copy()
    w_nan[0, 0] = 0x7FC0  # BF16 qNaN
    try:
        encode_p12_bf16(w_nan, split256=False)
        raise AssertionError("Should have rejected NaN BF16")
    except ValueError:
        pass
    print("  [PASS] 4. Fail-closed negative tests (K%256!=0 & NaN rejected)")

    # 5. End-to-end synthetic .q4rm repack covering all 6 gates, verbatim segments, guard tails & CRC32
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        in_rm, gt = _make_synthetic_q4rm(td / "in.q4rm")
        out_rm = td / "out_p12.q4rm"
        rep_p = td / "report.json"
        rep = repack_q4rm_p12(in_rm, out_rm, verify_bitexact=True, report_json=rep_p)
        assert rep["packed_count"] == 2, f"Expected 2 packed mats (dense_ok + mtp_ok), got {rep['packed_count']}"
        assert rep["verified_bitexact_count"] == 2
        assert rep["skipped_bf16_count"] == 5, f"Expected 5 skipped BF16 (small, k128, high_esc, lm, embd), got {rep['skipped_bf16_count']}"
        reasons = [x["reason"] for x in rep["skipped_bf16"]]
        assert any("below_min_bytes" in r for r in reasons), reasons
        assert any("k_not_aligned" in r for r in reasons), reasons
        assert any("esc_rate" in r for r in reasons), reasons
        assert sum("disallowed_region_or_embd" in r for r in reasons) == 2, reasons

        # Validate output container binary invariants
        with out_rm.open("rb") as f:
            hdr = bytearray(f.read(Q4_HEADER_BYTES))
            _, _, _, _, tot, hcrc, _ = struct.unpack_from("<IIIIQII", hdr, 0)
            assert tot == out_rm.stat().st_size and (tot % Q4_ALIGN_PAGE) == 0
            chk = bytearray(hdr)
            struct.pack_into("<I", chk, _HDR_OFF_CRC32, 0)
            assert crc32_u32(chk) == hcrc
            seg = struct.unpack_from("<16Q", hdr, _HDR_OFF_SEGMENTS)
            tdir_off, t_cnt, edir_off, e_cnt = seg[0], seg[1], seg[2], seg[3]
            dense_off, dense_len, lm_off, lm_len, embd_off, embd_len, exp_off, exp_len, mtp_off, mtp_len = seg[6:16]
            for off_v in (tdir_off, edir_off, dense_off, lm_off, embd_off, exp_off, mtp_off):
                assert (off_v % Q4_ALIGN_PAGE) == 0
            # Verify dense slab has >=128 B zeroed guard tail
            f.seek(dense_off + dense_len - Q4_ALIGN_HVX)
            assert f.read(Q4_ALIGN_HVX) == b"\x00" * Q4_ALIGN_HVX

            # Verify token_embd & lm_head & experts copied bit-for-bit verbatim
            f.seek(tdir_off)
            traw = f.read(t_cnt * 128)
            for i in range(t_cnt):
                t = struct.unpack_from(_TDESC_FMT, traw, i * 128)
                if t[22] == Q4_TID_TOKEN_EMBD:
                    assert t[24] == Q4_QT_BF16 and (t[0] % Q4_ALIGN_PAGE) == 0
                    f.seek(t[0])
                    assert f.read(gt["token_embd"].nbytes) == gt["token_embd"].tobytes()
                elif t[24] == Q4_QT_HVX_P12_BF16:
                    assert t[26] == Q4_LAYOUT_HVX_P12 and t[28] == 6
                    f.seek(t[0])
                    b = f.read(t[1])
                    assert crc32_u32(b) == t[20]
                    dec, _ = decode_p12_bf16(b, use_vlut32_sim=True)
                    key = "dense_ok" if t[21] == Q4_MHINT_DENSE else "mtp_ok"
                    ref = gt[key].copy()
                    ref[ref == 0x8000] = 0x0000
                    assert np.array_equal(dec, ref)

            f.seek(edir_off)
            eraw = f.read(e_cnt * 128)
            exp_checks = [
                (0, 0xA5, (60, 60, 60)),
                (1, 0xB6, (61, 62, 63)),
                (2, 0xC7, (63, 61, 62)),
                (3, 0x5A, (61, 62, 63)),
            ]
            for eidx, byte_v, exp_qts in exp_checks:
                ed = struct.unpack_from(_EDESC_FMT, eraw, eidx * 128)
                assert (ed[0] % Q4_ALIGN_PAGE) == 0, f"expert {eidx} unaligned"
                assert (ed[24], ed[25], ed[26]) == exp_qts, f"expert {eidx} FITQ qtypes mutated: {ed[24:27]} != {exp_qts}"
                assert ed[28] == 7, f"expert {eidx} layout_mode mutated: {ed[28]} != 7"
                f.seek(ed[0])
                assert f.read(4096) == bytes([byte_v] * 4096), f"expert {eidx} payload mutated"

    print("  [PASS] 5. Full synthetic Q4RM round-trip (6 gates, guard tails, CRC32, verbatim 4-code FITQ {60..63} experts/embd)")

    # 6. Explicit Gate 6 (<= 0.85x size ratio) rejection test
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        in_rm, _ = _make_synthetic_q4rm(td / "in6.q4rm")
        rep6 = repack_q4rm_p12(in_rm, td / "out6.q4rm", max_size_ratio=0.70, verify_bitexact=True)
        assert rep6["packed_count"] == 0, f"Gate 6 failed to reject ratio > 0.70: {rep6['packed_count']}"
        assert sum("size_ratio" in x["reason"] for x in rep6["skipped_bf16"]) == 2
    print("  [PASS] 6. Gate 6 size-ratio floor rejection verified")

    print("[SELFTEST] ALL pack_p12_q4rm.py CHECKS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Lossless HVX_P12_BF16 repacker for Harmony .q4rm containers")
    ap.add_argument("--in", dest="in_path", type=Path, help="Input .q4rm path")
    ap.add_argument("--out", dest="out_path", type=Path, help="Output .q4rm path")
    ap.add_argument("--min-bytes", type=int, default=65536, help="Min raw BF16 bytes (default 65536)")
    ap.add_argument("--max-esc-rate", type=float, default=0.01, help="Max escape rate (default 0.01)")
    ap.add_argument("--max-size-ratio", type=float, default=0.85, help="Max p12/raw ratio (default 0.85)")
    ap.add_argument("--allow-k128", action="store_true", help="Allow K%%128==0 with EX_SPLIT256=0")
    ap.add_argument("--verify", "--verify-bitexact", dest="verify", action="store_true",
                    help="Re-decode every packed tensor and assert 0-ULP exact BF16 match")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON stats report output")
    ap.add_argument("--selftest", action="store_true", help="Run built-in unit & container self-test")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if not args.in_path or not args.out_path:
        ap.error("--in and --out are required unless --selftest is specified")
    repack_q4rm_p12(
        args.in_path,
        args.out_path,
        min_bytes=args.min_bytes,
        max_esc_rate=args.max_esc_rate,
        max_size_ratio=args.max_size_ratio,
        allow_k128=args.allow_k128,
        verify_bitexact=args.verify,
        report_json=args.report_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
