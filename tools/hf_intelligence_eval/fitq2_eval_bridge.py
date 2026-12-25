#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
fitq2_eval_bridge.py — Zero-PyTorch Python/NumPy bridge to the compiled C11
FITQ 2.0 decoder (`libq4_dequant.so` built from `q4_dequant_bridge.c`) plus an
independent FITQ 2.0 Container v2 sharded `safetensors` + `fitq_manifest.json`
reader and integrity verifier.

Includes or derived from FITQ 2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0 (FORMAT.md sections 1-4).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_LIB_PATH = Path(__file__).resolve().parent / "libq4_dequant.so"

FITQ2_ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
LEGACY_FITQ10_CODES: frozenset[str] = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})
VALID_V2_KINDS: frozenset[str] = frozenset({"packed", "plain8", "int8row", "packedrow", "exact", "signs"})
KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()
REQUIRED_META_NAMES_KEYS: frozenset[str] = frozenset({"embedding", "experts", "head", "layers"})
REQUIRED_MANIFEST_TOP_KEYS: frozenset[str] = frozenset({"format", "meta", "tensors", "tile_order", "version"})
FORBIDDEN_META_KEYS: frozenset[str] = frozenset({"sizes", "stats"})
SOURCE_FILENAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

FITQ2_LAYOUT_INPUT_MAJOR = 0
FITQ2_LAYOUT_TILE32 = 1

Q4_FITQ2_MAT_MAGIC = 0x32515446  # "FTQ2"
Q4_FITQ2_MAT_VERSION = 2
Q4_LAYOUT_HVX_FITQ2_32 = 10
Q4_FITQ2_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ2_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ2_FLAG_SROW_FP32 = 1 << 2
Q4_FITQ2_FLAG_TILE_INMAJOR = 1 << 3
Q4_FITQ2_FLAG_SIGNED_I8 = 1 << 4
FTQ2_MAT_HDR_FMT = "<IHHHHHHIIffIIIIII72s"
assert struct.calcsize(FTQ2_MAT_HDR_FMT) == 128

_SAFETENSORS_DTYPES: dict[str, tuple[np.dtype, int]] = {
    "BOOL": (np.dtype("bool"), 1),
    "U8": (np.dtype("<u1"), 1),
    "I8": (np.dtype("<i1"), 1),
    "U16": (np.dtype("<u2"), 2),
    "I16": (np.dtype("<i2"), 2),
    "U32": (np.dtype("<u4"), 4),
    "I32": (np.dtype("<i4"), 4),
    "U64": (np.dtype("<u8"), 8),
    "I64": (np.dtype("<i8"), 8),
    "F16": (np.dtype("<f2"), 2),
    "F32": (np.dtype("<f4"), 4),
    "F64": (np.dtype("<f8"), 8),
}


class FITQ2FormatError(ValueError):
    """Raised when a FITQ 2.0 manifest, shard, or tensor violates FORMAT.md."""


def _is_pow2_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0 and (val & (val - 1)) == 0


def canonical_json_bytes(obj: Any) -> bytes:
    """Canonical ASCII JSON per FITQ 2.0 FORMAT.md section 1.1/1.2."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def compute_logical_weights_sha256(
    tensor_sha256: dict[str, str],
    tensors: dict[str, dict[str, Any]],
) -> str:
    """Normative float-free FITQ 2.0 weights_sha256 (FORMAT.md section 1.2 rule 11)."""
    logical_tensors: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        clean = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        if "unit" in clean and isinstance(clean["unit"], (int, float)) and not isinstance(clean["unit"], bool):
            clean["unit"] = struct.pack(">f", float(clean["unit"])).hex()
        logical_tensors[name] = clean
    payload = {
        "tensor_sha256": tensor_sha256,
        "tensors": logical_tensors,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_manifest_signature(raw_manifest_bytes: bytes, manifest: dict[str, Any]) -> None:
    """Verify meta.signature over canonical fitq_manifest.json with signature zeroed."""
    meta = manifest.get("meta")
    if not isinstance(meta, dict):
        raise FITQ2FormatError("manifest.meta must be an object")
    sig = meta.get("signature")
    if not isinstance(sig, str) or len(sig) != 64 or not all(c in "0123456789abcdef" for c in sig):
        raise FITQ2FormatError("manifest.meta.signature must be a 64-char lowercase hex SHA-256")
    # Zero the 64 hex characters of meta.signature in the stored canonical manifest bytes
    needle = f'"signature":"{sig}"'.encode("ascii")
    if raw_manifest_bytes.count(needle) != 1:
        raise FITQ2FormatError("meta.signature token not uniquely located in canonical manifest bytes")
    zeroed = raw_manifest_bytes.replace(needle, f'"signature":"{"0" * 64}"'.encode("ascii"), 1)
    got = hashlib.sha256(zeroed).hexdigest()
    if got != sig:
        raise FITQ2FormatError(f"manifest meta.signature mismatch: got {got}, expected {sig}")


def parse_safetensors_header(path: Path) -> tuple[int, dict[str, Any], int]:
    """Pure-Python safetensors header parser returning (data_offset, header_dict, file_size)."""
    fsize = path.stat().st_size
    if fsize < 8:
        raise FITQ2FormatError(f"safetensors file too small: {path} ({fsize} bytes)")
    with path.open("rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        if hdr_len == 0 or 8 + hdr_len > fsize:
            raise FITQ2FormatError(f"invalid safetensors header length {hdr_len} in {path}")
        hdr_bytes = fh.read(hdr_len)
    try:
        header = json.loads(hdr_bytes.decode("utf-8"))
    except Exception as exc:
        raise FITQ2FormatError(f"malformed safetensors header JSON in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise FITQ2FormatError(f"safetensors header must be a JSON object in {path}")
    return 8 + int(hdr_len), header, fsize


def read_safetensors_raw_bytes(path: Path, data_offset: int, entry: dict[str, Any]) -> bytes:
    """Read raw little-endian bytes for a tensor entry from a safetensors shard."""
    offsets = entry.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise FITQ2FormatError(f"invalid data_offsets in {path}: {offsets!r}")
    start, end = int(offsets[0]), int(offsets[1])
    if start < 0 or end < start:
        raise FITQ2FormatError(f"negative/inverted data_offsets [{start}, {end}] in {path}")
    with path.open("rb") as fh:
        fh.seek(data_offset + start)
        raw = fh.read(end - start)
    if len(raw) != (end - start):
        raise FITQ2FormatError(f"truncated tensor read in {path}: got {len(raw)}, expected {end - start}")
    return raw


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


class FITQ2Bridge:
    """Exact ctypes wrapper for FITQ 2.0 C11 functions in `libq4_dequant.so`."""

    def __init__(self, lib_path: str | Path | None = None):
        resolved = Path(lib_path or os.environ.get("HARMONY_DEQUANT_LIB", str(DEFAULT_LIB_PATH)))
        if not resolved.is_file():
            raise FileNotFoundError(f"Compiled C11 bridge library not found: {resolved}")
        lib = ctypes.CDLL(str(resolved))
        self._bind(lib)
        self.lib_path = resolved
        self._lib = lib

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        lib.q4_bridge_fitq2_code_id_by_name.argtypes = [ctypes.c_char_p]
        lib.q4_bridge_fitq2_code_id_by_name.restype = ctypes.c_int

        lib.q4_bridge_fitq2_code_info.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_fitq2_code_info.restype = ctypes.c_int

        lib.q4_bridge_fitq2_ring_words.argtypes = [ctypes.c_int, ctypes.c_uint32]
        lib.q4_bridge_fitq2_ring_words.restype = ctypes.c_uint32

        lib.q4_bridge_fitq2_check_pad_bits.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.q4_bridge_fitq2_check_pad_bits.restype = ctypes.c_int

        lib.q4_bridge_fitq2_decode_ring.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8),
        ]
        lib.q4_bridge_fitq2_decode_ring.restype = ctypes.c_int

        lib.q4_bridge_fitq2_decode_tile32_lane.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8),
        ]
        lib.q4_bridge_fitq2_decode_tile32_lane.restype = ctypes.c_int

        lib.q4_bridge_fitq2_dequant_packed.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_fitq2_dequant_packed.restype = ctypes.c_int

        lib.q4_bridge_fitq2_dequant_packedrow.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_fitq2_dequant_packedrow.restype = ctypes.c_int

        lib.q4_bridge_fitq2_dequant_plain8.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_fitq2_dequant_plain8.restype = ctypes.c_int

        lib.q4_bridge_fitq2_quantize_a8.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.q4_bridge_fitq2_quantize_a8.restype = ctypes.c_int

        lib.q4_bridge_fitq2_dot_row_factored_f32.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_fitq2_dot_row_factored_f32.restype = ctypes.c_int

        lib.q4_bridge_dequant_matrix_bounded.argtypes = [
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_int8,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_dequant_matrix_bounded.restype = ctypes.c_int

    def code_id(self, name: str) -> int:
        cid = int(self._lib.q4_bridge_fitq2_code_id_by_name(name.encode("ascii")))
        if cid < 0:
            raise ValueError(f"Unsupported or legacy FITQ code name: {name!r}")
        return cid

    def code_info(self, code: str | int) -> dict[str, Any]:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        v = ctypes.c_uint32()
        l_bits = ctypes.c_uint32()
        ksc = ctypes.c_uint32()
        fb = ctypes.c_uint32()
        w = ctypes.c_uint32()
        centre = ctypes.c_float()
        unit = ctypes.c_float()
        rc = self._lib.q4_bridge_fitq2_code_info(
            cid,
            ctypes.byref(v),
            ctypes.byref(l_bits),
            ctypes.byref(ksc),
            ctypes.byref(fb),
            ctypes.byref(w),
            ctypes.byref(centre),
            ctypes.byref(unit),
        )
        if rc != 0:
            raise ValueError(f"Invalid FITQ 2.0 code_id={cid} (rc={rc})")
        return {
            "code_id": cid,
            "V": int(v.value),
            "L": int(l_bits.value),
            "kS_c": int(ksc.value),
            "f_bits": int(fb.value),
            "W": int(w.value),
            "centre": float(centre.value),
            "default_unit": float(unit.value),
        }

    def check_pad_bits(self, code: str | int, words: np.ndarray, ring_vals: int = 256) -> int:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        w = np.ascontiguousarray(words, dtype=np.uint32)
        return int(
            self._lib.q4_bridge_fitq2_check_pad_bits(
                cid,
                w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                int(ring_vals),
            )
        )

    def decode_ring(
        self,
        code: str | int,
        words: np.ndarray,
        ring_vals: int = 256,
        *,
        return_s8: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        w = np.ascontiguousarray(words, dtype=np.uint32)
        q = np.empty(int(ring_vals), dtype=np.uint8)
        s8 = np.empty(int(ring_vals), dtype=np.int8) if return_s8 else None
        rc = self._lib.q4_bridge_fitq2_decode_ring(
            cid,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            int(ring_vals),
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if s8 is not None else None,
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_decode_ring failed (rc={rc}) for code={code!r}, ring_vals={ring_vals}")
        return (q, s8) if return_s8 else q

    def dequant_packed(
        self,
        code: str | int,
        streams: np.ndarray,
        s_row: np.ndarray,
        unit: float,
        n_rows: int,
        n_cols: int,
        *,
        tile_layout: int = FITQ2_LAYOUT_INPUT_MAJOR,
        rot_in: int = 1,
        rot_out: int = 1,
        in_signs: np.ndarray | None = None,
        out_signs: np.ndarray | None = None,
    ) -> np.ndarray:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        st = np.ascontiguousarray(streams, dtype=np.uint32)
        sr = np.ascontiguousarray(s_row, dtype=np.float32)
        if sr.shape != (n_rows,):
            raise ValueError(f"s_row shape {sr.shape} != ({n_rows},)")
        in_s = np.ascontiguousarray(in_signs, dtype=np.uint32) if in_signs is not None else None
        out_s = np.ascontiguousarray(out_signs, dtype=np.uint32) if out_signs is not None else None
        out = np.empty((n_rows, n_cols), dtype=np.float32)
        rc = self._lib.q4_bridge_fitq2_dequant_packed(
            cid,
            int(tile_layout),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_size_t(st.size),
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(np.float32(unit))),
            int(n_rows),
            int(n_cols),
            int(rot_in),
            int(rot_out),
            in_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if in_s is not None else None,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if out_s is not None else None,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_dequant_packed failed (rc={rc})")
        return out

    def dequant_packedrow(
        self,
        code: str | int,
        streams: np.ndarray,
        scales_f16: np.ndarray,
        unit: float,
        n_rows: int,
        row_dim: int,
    ) -> np.ndarray:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        st = np.ascontiguousarray(streams, dtype=np.uint32)
        sc = np.ascontiguousarray(scales_f16, dtype=np.float16).view(np.uint16)
        if sc.shape != (n_rows,):
            raise ValueError(f"scales_f16 shape {sc.shape} != ({n_rows},)")
        out = np.empty((n_rows, row_dim), dtype=np.float32)
        rc = self._lib.q4_bridge_fitq2_dequant_packedrow(
            cid,
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.c_size_t(st.size),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_float(float(np.float32(unit))),
            int(n_rows),
            int(row_dim),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_dequant_packedrow failed (rc={rc})")
        return out

    def dequant_plain8(
        self,
        u8_data: np.ndarray,
        s_row: np.ndarray,
        n_rows: int,
        n_cols: int,
        *,
        rot_in: int = 1,
        rot_out: int = 1,
        in_signs: np.ndarray | None = None,
        out_signs: np.ndarray | None = None,
    ) -> np.ndarray:
        u8 = np.ascontiguousarray(u8_data, dtype=np.uint8)
        sr = np.ascontiguousarray(s_row, dtype=np.float32)
        in_s = np.ascontiguousarray(in_signs, dtype=np.uint32) if in_signs is not None else None
        out_s = np.ascontiguousarray(out_signs, dtype=np.uint32) if out_signs is not None else None
        out = np.empty((n_rows, n_cols), dtype=np.float32)
        rc = self._lib.q4_bridge_fitq2_dequant_plain8(
            u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(u8.size),
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(n_rows),
            int(n_cols),
            int(rot_in),
            int(rot_out),
            in_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if in_s is not None else None,
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if out_s is not None else None,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_dequant_plain8 failed (rc={rc})")
        return out

    def quantize_a8(
        self,
        x: np.ndarray,
        *,
        a8_block_size: int | None = 128,
        return_sum_a: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        orig_1d = x_arr.ndim == 1
        if orig_1d:
            x2 = x_arr.reshape(1, -1)
        elif x_arr.ndim == 2:
            x2 = x_arr
        else:
            raise ValueError(f"quantize_a8 expects 1D or 2D array, got shape {x_arr.shape}")
        n_rows, n_cols = int(x2.shape[0]), int(x2.shape[1])
        blk_arg = 0 if a8_block_size is None else int(a8_block_size)
        if blk_arg == 0:
            b_a8 = n_cols
        else:
            if not _is_pow2_int(blk_arg) or blk_arg < 16:
                raise ValueError(f"Invalid a8_block_size={a8_block_size!r}")
            max_pow2 = n_cols & (-n_cols)
            b_a8 = min(blk_arg, max_pow2)
        n_blocks = n_cols // b_a8

        a_out = np.empty((n_rows, n_cols), dtype=np.int8)
        scales_out = np.empty((n_rows, n_blocks), dtype=np.float32)
        sum_a = np.empty((n_rows, n_blocks), dtype=np.int32) if return_sum_a else None
        rc = self._lib.q4_bridge_fitq2_quantize_a8(
            x2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_rows,
            n_cols,
            blk_arg,
            a_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            scales_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sum_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if sum_a is not None else None,
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_quantize_a8 failed (rc={rc})")
        if orig_1d:
            a_out = a_out[0]
            scales_out = scales_out[0]
            if sum_a is not None:
                sum_a = sum_a[0]
        if return_sum_a:
            return a_out, scales_out, sum_a  # type: ignore[return-value]
        return a_out, scales_out

    def dot_row_factored(
        self,
        code: str | int,
        q_u8: np.ndarray,
        a_s8: np.ndarray,
        a_scales: np.ndarray,
        unit: float,
        s_row: float,
        b_a8: int = 128,
        a_sums: np.ndarray | None = None,
    ) -> tuple[float, float]:
        cid = self.code_id(code) if isinstance(code, str) else int(code)
        q = np.ascontiguousarray(q_u8, dtype=np.uint8).reshape(-1)
        a = np.ascontiguousarray(a_s8, dtype=np.int8).reshape(-1)
        sc = np.ascontiguousarray(a_scales, dtype=np.float32).reshape(-1)
        sa = np.ascontiguousarray(a_sums, dtype=np.int32).reshape(-1) if a_sums is not None else None
        y_u = ctypes.c_float()
        y_s = ctypes.c_float()
        rc = self._lib.q4_bridge_fitq2_dot_row_factored_f32(
            cid,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sa.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if sa is not None else None,
            int(q.size),
            int(b_a8),
            ctypes.c_float(float(np.float32(unit))),
            ctypes.c_float(float(np.float32(s_row))),
            ctypes.byref(y_u),
            ctypes.byref(y_s),
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_fitq2_dot_row_factored_f32 failed (rc={rc})")
        return float(y_u.value), float(y_s.value)

    def dequant_ftq_blob_bounded(
        self,
        blob: bytes | bytearray | np.ndarray,
        n_rows: int,
        n_cols: int,
        *,
        qtype: int = 80,
        layout_mode: int = Q4_LAYOUT_HVX_FITQ2_32,
    ) -> np.ndarray:
        raw = np.frombuffer(blob, dtype=np.uint8) if isinstance(blob, (bytes, bytearray)) else np.ascontiguousarray(blob, dtype=np.uint8)
        out = np.empty((n_rows, n_cols), dtype=np.float32)
        rc = self._lib.q4_bridge_dequant_matrix_bounded(
            int(qtype),
            int(layout_mode),
            0,
            0,
            ctypes.c_void_p(int(raw.ctypes.data)),
            ctypes.c_size_t(int(raw.size)),
            None,
            int(n_rows),
            int(n_cols),
            0,
            0,
            0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise ValueError(f"q4_bridge_dequant_matrix_bounded failed (rc={rc})")
        return out


class FITQ2SafetensorsReader:
    """Verified FITQ 2.0 Container v2 sharded safetensors reader backed by `FITQ2Bridge`."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        *,
        bridge: FITQ2Bridge | None = None,
        lib_path: str | Path | None = None,
        allow_partial: bool = False,
        allow_trim: bool = False,
        verify_all_tensors: bool = False,
    ):
        self.ckpt_dir = Path(ckpt_dir)
        self.bridge = bridge if bridge is not None else FITQ2Bridge(lib_path=lib_path)

        manifest_path = self.ckpt_dir / "fitq_manifest.json"
        if not manifest_path.is_file():
            raise FITQ2FormatError(f"Missing fitq_manifest.json in {self.ckpt_dir}")
        raw_bytes = manifest_path.read_bytes()
        try:
            manifest = json.loads(raw_bytes.decode("ascii"))
        except Exception as exc:
            raise FITQ2FormatError(f"fitq_manifest.json is not valid ASCII JSON: {exc}") from exc
        if not isinstance(manifest, dict):
            raise FITQ2FormatError("fitq_manifest.json top-level must be an object")
        if set(manifest.keys()) != REQUIRED_MANIFEST_TOP_KEYS:
            raise FITQ2FormatError(
                f"fitq_manifest.json top-level keys mismatch: {sorted(manifest.keys())}"
            )
        if manifest["format"] != "FITQ" or manifest["version"] != 2 or manifest["tile_order"] != "input_major":
            raise FITQ2FormatError(
                f"Unsupported FITQ manifest header: format={manifest['format']!r}, "
                f"version={manifest['version']!r}, tile_order={manifest['tile_order']!r}"
            )

        meta = manifest["meta"]
        tensors = manifest["tensors"]
        if not isinstance(meta, dict) or not isinstance(tensors, dict):
            raise FITQ2FormatError("manifest meta and tensors must be JSON objects")

        for forbidden in FORBIDDEN_META_KEYS:
            if forbidden in meta:
                raise FITQ2FormatError(f"Forbidden key meta.{forbidden} present in fitq_manifest.json")

        req_feats = meta.get("required_features", [])
        if req_feats is not None:
            if not isinstance(req_feats, list):
                raise FITQ2FormatError("meta.required_features must be a list of strings")
            unknown_feats = [f for f in req_feats if f not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown_feats:
                raise FITQ2FormatError(f"Unsupported meta.required_features: {unknown_feats}")

        names = meta.get("names")
        if not isinstance(names, dict) or set(names.keys()) != REQUIRED_META_NAMES_KEYS:
            raise FITQ2FormatError("meta.names must contain exact keys {'embedding','experts','head','layers'}")
        for k, v in names.items():
            if not isinstance(v, str) or not v:
                raise FITQ2FormatError(f"meta.names.{k} must be a non-empty string")

        if "partial" not in meta:
            raise FITQ2FormatError("meta.partial is required in FITQ 2.0 manifests")
        if meta["partial"] is not None and not allow_partial:
            raise FITQ2FormatError(f"Refusing partial FITQ 2.0 checkpoint: meta.partial={meta['partial']!r}")
        if meta.get("trim") is not None and not allow_trim:
            raise FITQ2FormatError(f"Refusing trimmed FITQ 2.0 checkpoint: meta.trim={meta['trim']!r}")

        if "a8_block_size" in meta:
            a8_bs = meta["a8_block_size"]
            if a8_bs is not None and (not _is_pow2_int(a8_bs) or a8_bs < 16):
                raise FITQ2FormatError(f"Malformed meta.a8_block_size={a8_bs!r}")
            self.a8_block_size: int | None = a8_bs
        else:
            self.a8_block_size = 128

        verify_manifest_signature(raw_bytes, manifest)

        tensor_sha = meta.get("tensor_sha256")
        weights_sha = meta.get("weights_sha256")
        if not isinstance(tensor_sha, dict) or not isinstance(weights_sha, str):
            raise FITQ2FormatError("meta.tensor_sha256 and meta.weights_sha256 are required")
        calc_weights_sha = compute_logical_weights_sha256(tensor_sha, tensors)
        if calc_weights_sha != weights_sha:
            raise FITQ2FormatError(
                f"meta.weights_sha256 mismatch: computed {calc_weights_sha}, manifest {weights_sha}"
            )

        # Validate source_files if present
        source_files = meta.get("source_files") or {}
        if not isinstance(source_files, dict):
            raise FITQ2FormatError("meta.source_files must be an object")
        for sf_name, sf_rec in source_files.items():
            if (
                not isinstance(sf_name, str)
                or sf_name in (".", "..", "fitq_manifest.json", "model.safetensors.index.json")
                or sf_name.endswith((".safetensors", ".safetensors.index.json", ".fitq", ".fitq.shard"))
                or not SOURCE_FILENAME_RE.match(sf_name)
            ):
                raise FITQ2FormatError(f"Illegal meta.source_files entry name: {sf_name!r}")
            sf_path = self.ckpt_dir / sf_name
            if not sf_path.is_file():
                raise FITQ2FormatError(f"Missing source file declared in manifest: {sf_name}")
            sf_data = sf_path.read_bytes()
            if len(sf_data) != int(sf_rec["bytes"]) or hashlib.sha256(sf_data).hexdigest() != sf_rec["sha256"]:
                raise FITQ2FormatError(f"Integrity failure on meta.source_files[{sf_name!r}]")

        # Validate shards & safetensors headers (256B data_offset, 16KiB shard size)
        shards = meta.get("shards")
        if not isinstance(shards, list) or not shards:
            raise FITQ2FormatError("meta.shards must be a non-empty list")
        self._shards: list[dict[str, Any]] = []
        for idx, sm in enumerate(shards):
            fname = sm.get("file")
            if not isinstance(fname, str) or not fname.endswith(".safetensors"):
                raise FITQ2FormatError(f"Invalid shard filename at index {idx}: {fname!r}")
            spath = self.ckpt_dir / fname
            if not spath.is_file():
                raise FITQ2FormatError(f"Missing shard file: {spath}")
            data_off, st_hdr, fsize = parse_safetensors_header(spath)
            if (data_off % 256) != 0:
                raise FITQ2FormatError(f"Shard {fname} data_offset={data_off} is not 256-byte aligned")
            if (fsize % 16384) != 0:
                raise FITQ2FormatError(f"Shard {fname} size={fsize} is not a 16 KiB multiple")
            if "bytes" in sm and int(sm["bytes"]) != fsize:
                raise FITQ2FormatError(f"Shard {fname} size {fsize} != manifest {sm['bytes']}")
            if "data_offset" in sm and int(sm["data_offset"]) != data_off:
                raise FITQ2FormatError(f"Shard {fname} data_offset {data_off} != manifest {sm['data_offset']}")
            self._shards.append({
                "path": spath,
                "data_offset": data_off,
                "header": st_hdr,
                "bytes": fsize,
            })

        # Validate every tensor record strictly (reject legacy FITQ 1.0 codes unconditionally!)
        for tname, trec in tensors.items():
            kind = trec.get("kind")
            if kind not in VALID_V2_KINDS:
                raise FITQ2FormatError(f"Unsupported storage kind {kind!r} for tensor {tname!r}")
            if kind in ("packed", "packedrow"):
                code = trec.get("code")
                if code in LEGACY_FITQ10_CODES:
                    raise FITQ2FormatError(
                        f"Legacy FITQ 1.0 code {code!r} is illegal in FITQ 2.0 container (tensor {tname!r})"
                    )
                if code not in FITQ2_ALL_15_CODES:
                    raise FITQ2FormatError(f"Unknown FITQ 2.0 code {code!r} for tensor {tname!r}")
                for forbidden_k in ("L", "kS", "V", "centre", "s_row_dtype"):
                    if forbidden_k in trec:
                        raise FITQ2FormatError(
                            f"Compact v2 tensor record {tname!r} must omit {forbidden_k!r}"
                        )

        self.manifest = manifest
        self.meta = meta
        self.tensors = tensors
        self.weights_sha256 = weights_sha
        self._verified_tensors: set[str] = set()

        if verify_all_tensors:
            for tname in sorted(self.tensors.keys()):
                self._load_and_verify_parts(tname)

    def _load_and_verify_parts(self, name: str) -> dict[str, tuple[dict[str, Any], bytes]]:
        trec = self.tensors[name]
        shard = self._shards[int(trec["shard"])]
        parts_map: dict[str, str] = trec["parts"]
        out: dict[str, tuple[dict[str, Any], bytes]] = {}
        hasher = hashlib.sha256()
        for part_key in sorted(parts_map.keys()):
            st_name = parts_map[part_key]
            if st_name not in shard["header"]:
                raise FITQ2FormatError(f"Tensor part {st_name!r} missing from shard {shard['path'].name}")
            entry = shard["header"][st_name]
            raw = read_safetensors_raw_bytes(shard["path"], shard["data_offset"], entry)
            hasher.update(raw)
            out[part_key] = (entry, raw)
        want_sha = self.meta["tensor_sha256"].get(name)
        got_sha = hasher.hexdigest()
        if want_sha != got_sha:
            raise FITQ2FormatError(f"tensor_sha256 mismatch for {name!r}: got {got_sha}, expected {want_sha}")
        self._verified_tensors.add(name)
        return out

    def load_signs(self, sign_name: str) -> np.ndarray:
        trec = self.tensors[sign_name]
        if trec["kind"] != "signs":
            raise FITQ2FormatError(f"Expected signs tensor for {sign_name!r}, got {trec['kind']!r}")
        parts = self._load_and_verify_parts(sign_name)
        _, raw = parts["bits"]
        arr = np.frombuffer(raw, dtype="<u4").copy()
        n = int(trec["n"])
        rem = n & 31
        if rem != 0 and arr.size > 0:
            high_mask = (~((1 << rem) - 1)) & 0xFFFFFFFF
            if int(arr[-1]) & high_mask:
                raise FITQ2FormatError(f"Unused high sign bits non-zero in {sign_name!r}")
        return arr

    def dequant_tensor(self, name: str) -> np.ndarray:
        if name not in self.tensors:
            raise KeyError(f"Tensor not found in fitq_manifest.json: {name!r}")
        trec = self.tensors[name]
        kind = trec["kind"]
        parts = self._load_and_verify_parts(name)

        if kind == "packed":
            n_rows, n_cols = int(trec["shape"][0]), int(trec["shape"][1])
            streams = np.frombuffer(parts["streams"][1], dtype="<u4")
            s_row = np.frombuffer(parts["s_row"][1], dtype="<f4")
            rot_in = int(trec.get("rot_in", 1))
            rot_out = int(trec.get("rot_out", 1))
            sign_in_name = trec.get("sign_in")
            in_signs = self.load_signs(sign_in_name) if sign_in_name else None
            out_signs = (
                np.frombuffer(parts["out_signs"][1], dtype="<u4")
                if "out_signs" in parts
                else None
            )
            return self.bridge.dequant_packed(
                trec["code"],
                streams,
                s_row,
                float(trec["unit"]),
                n_rows,
                n_cols,
                tile_layout=FITQ2_LAYOUT_INPUT_MAJOR,
                rot_in=rot_in,
                rot_out=rot_out,
                in_signs=in_signs,
                out_signs=out_signs,
            )

        if kind == "plain8":
            n_rows, n_cols = int(trec["shape"][0]), int(trec["shape"][1])
            u8 = np.frombuffer(parts["u8"][1], dtype=np.uint8)
            s_row = np.frombuffer(parts["s_row"][1], dtype="<f4")
            rot_in = int(trec.get("rot_in", 1))
            rot_out = int(trec.get("rot_out", 1))
            sign_in_name = trec.get("sign_in")
            in_signs = self.load_signs(sign_in_name) if sign_in_name else None
            out_signs = (
                np.frombuffer(parts["out_signs"][1], dtype="<u4")
                if "out_signs" in parts
                else None
            )
            return self.bridge.dequant_plain8(
                u8,
                s_row,
                n_rows,
                n_cols,
                rot_in=rot_in,
                rot_out=rot_out,
                in_signs=in_signs,
                out_signs=out_signs,
            )

        if kind == "packedrow":
            n_rows, row_dim = int(trec["shape"][0]), int(trec["shape"][1])
            streams = np.frombuffer(parts["streams"][1], dtype="<u4")
            scales = np.frombuffer(parts["scale"][1], dtype="<f2")
            return self.bridge.dequant_packedrow(
                trec["code"],
                streams,
                scales,
                float(trec["unit"]),
                n_rows,
                row_dim,
            )

        if kind == "int8row":
            n_rows, row_dim = int(trec["shape"][0]), int(trec["shape"][1])
            scales = np.frombuffer(parts["scale"][1], dtype="<f2").astype(np.float32)
            u8 = np.frombuffer(parts["u8"][1], dtype=np.uint8).reshape(n_rows, row_dim)
            return scales[:, None] * (u8.astype(np.int32) - 128).astype(np.float32)

        if kind == "exact":
            dtype_str = trec["dtype"]
            shape = tuple(int(x) for x in trec["shape"])
            raw = parts["data"][1]
            if dtype_str == "BF16":
                return _bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(shape).copy()
            if dtype_str in _SAFETENSORS_DTYPES:
                np_dt, _ = _SAFETENSORS_DTYPES[dtype_str]
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()
                if dtype_str == "BOOL":
                    raw_u8 = np.frombuffer(raw, dtype=np.uint8)
                    if np.any(raw_u8 > 1):
                        raise FITQ2FormatError(f"Non-boolean byte in exact BOOL tensor {name!r}")
                return arr
            raise FITQ2FormatError(f"Unsupported exact dtype {dtype_str!r} for {name!r}")

        if kind == "signs":
            return self.load_signs(name)

        raise FITQ2FormatError(f"Unhandled tensor kind {kind!r} for {name!r}")
