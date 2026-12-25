#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared fast GGUF v3 reader and ctypes wrapper for tools/libggml_ref.dll."""
from __future__ import annotations

import ctypes
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np

GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
    0:  ("F32",     1,   4),
    1:  ("F16",     1,   2),
    2:  ("Q4_0",    32,  18),
    3:  ("Q4_1",    32,  20),
    6:  ("Q5_0",    32,  22),
    7:  ("Q5_1",    32,  24),
    8:  ("Q8_0",    32,  34),
    9:  ("Q8_1",    32,  36),
    10: ("Q2_K",    256, 84),
    11: ("Q3_K",    256, 110),
    12: ("Q4_K",    256, 144),
    13: ("Q5_K",    256, 176),
    14: ("Q6_K",    256, 210),
    15: ("Q8_K",    256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS",  256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S",   256, 50),
    20: ("IQ4_NL",  32,  18),
    21: ("IQ3_S",   256, 110),
    22: ("IQ2_S",   256, 82),
    23: ("IQ4_XS",  256, 136),
    29: ("IQ1_M",   256, 56),
    30: ("BF16",    1,   2),
}

_KV_SCALAR = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dims: Tuple[int, ...]
    qtype: int
    rel_offset: int
    abs_offset: int
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_TYPE_INFO[self.qtype][0]

    @property
    def n_rows(self) -> int:
        r = 1
        for d in self.dims[1:]:
            r *= d
        return r


def _read_str(f: BinaryIO) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_kv_val(f: BinaryIO, vt: int, load_large_arrays: bool) -> Any:
    if vt in _KV_SCALAR:
        fmt, sz = _KV_SCALAR[vt]
        return struct.unpack(fmt, f.read(sz))[0]
    if vt == 8:
        return _read_str(f)
    if vt == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if not load_large_arrays and cnt > 256:
            if et in _KV_SCALAR:
                f.seek(cnt * _KV_SCALAR[et][1], 1)
            else:
                for _ in range(cnt):
                    _read_kv_val(f, et, False)
            return None
        if et in _KV_SCALAR:
            fmt, sz = _KV_SCALAR[et]
            raw = f.read(cnt * sz)
            return list(struct.unpack(f"<{cnt}{fmt[1]}", raw))
        return [_read_kv_val(f, et, load_large_arrays) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF KV type {vt}")


def tensor_nbytes(dims: Tuple[int, ...], qtype: int) -> int:
    _, bs, ts = GGML_TYPE_INFO[qtype]
    ne0 = dims[0]
    if ne0 % bs != 0:
        raise ValueError(f"ne0={ne0} not divisible by block_size={bs} for qtype={qtype}")
    nrows = 1
    for d in dims[1:]:
        nrows *= d
    return (ne0 // bs) * ts * nrows


class GGUFReader:
    def __init__(self, path: str | Path, load_large_arrays: bool = False):
        self.path = Path(path)
        self.file_size = self.path.stat().st_size
        self.kv: Dict[str, Any] = {}
        self.tensors: Dict[str, TensorEntry] = {}
        self.tensor_list: List[TensorEntry] = []
        self.alignment = 32
        self._fp: Optional[BinaryIO] = None
        self._parse_header(load_large_arrays)

    def _parse_header(self, load_large_arrays: bool) -> None:
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{self.path}: invalid magic {magic!r}")
            self.version, self.n_tensors, self.n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(self.n_kv):
                key = _read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                want = load_large_arrays or not key.startswith(
                    ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")
                )
                val = _read_kv_val(f, vt, want)
                if val is not None:
                    self.kv[key] = val
            self.alignment = int(self.kv.get("general.alignment", 32))
            raw_tensors = []
            for _ in range(self.n_tensors):
                name = _read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = tuple(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                qt, rel_off = struct.unpack("<IQ", f.read(12))
                raw_tensors.append((name, dims, qt, rel_off))
            pos = f.tell()
            self.header_end = pos
            self.data_start = ((pos + self.alignment - 1) // self.alignment) * self.alignment
            for name, dims, qt, rel_off in raw_tensors:
                nb = tensor_nbytes(dims, qt)
                entry = TensorEntry(name, dims, qt, rel_off, self.data_start + rel_off, nb)
                self.tensors[name] = entry
                self.tensor_list.append(entry)

    def open(self) -> BinaryIO:
        if self._fp is None:
            self._fp = open(self.path, "rb")
        return self._fp

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFReader":
        self.open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def read_raw(self, name: str, byte_offset: int = 0, nbytes: Optional[int] = None) -> np.ndarray:
        t = self.tensors[name]
        sz = t.nbytes - byte_offset if nbytes is None else nbytes
        if byte_offset < 0 or sz < 0 or byte_offset + sz > t.nbytes:
            raise ValueError(f"Out-of-bounds read on {name}: off={byte_offset} sz={sz} total={t.nbytes}")
        fp = self.open()
        fp.seek(t.abs_offset + byte_offset)
        buf = np.empty(sz, dtype=np.uint8)
        got = fp.readinto(buf)
        if got != sz:
            raise EOFError(f"Short read on {name}: got {got} expected {sz}")
        return buf

    def read_expert_raw(self, name: str, expert_id: int) -> np.ndarray:
        t = self.tensors[name]
        assert len(t.dims) == 3, f"{name} is not 3D expert tensor: {t.dims}"
        exp_bytes = t.nbytes // t.dims[2]
        return self.read_raw(name, expert_id * exp_bytes, exp_bytes)


class GgmlRefLib:
    def __init__(self, dll_path: Optional[str | Path] = None):
        if dll_path is None:
            ext = ".dll" if os.name == "nt" else ".so"
            dll_path = Path(__file__).resolve().parent / f"libggml_ref{ext}"
        self.lib = ctypes.CDLL(str(dll_path))
        self.lib.ggml_ref_block_size.argtypes = [ctypes.c_int]
        self.lib.ggml_ref_type_size.argtypes = [ctypes.c_int]
        self.lib.ggml_ref_row_bytes.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_ref_row_bytes.restype = ctypes.c_size_t
        self.lib.ggml_ref_dequant_rows.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64
        ]
        self.lib.ggml_ref_matmul_f32.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int
        ]
        self.lib.ggml_ref_quantize_f32.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int
        ]
        self.lib.ggml_ref_quantize_bf16.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int
        ]

    def row_bytes(self, qtype: int, ne0: int) -> int:
        return int(self.lib.ggml_ref_row_bytes(qtype, ne0))

    def dequant_rows(self, qtype: int, raw: np.ndarray, ne0: int, n_rows: int) -> np.ndarray:
        raw_c = np.ascontiguousarray(raw, dtype=np.uint8)
        out = np.empty((n_rows, ne0), dtype=np.float32)
        rc = self.lib.ggml_ref_dequant_rows(qtype, raw_c.ctypes.data, out.ctypes.data, ne0, n_rows)
        if rc != 0:
            raise RuntimeError(f"ggml_ref_dequant_rows failed: qtype={qtype} ne0={ne0} n_rows={n_rows} rc={rc}")
        return out

    def matmul_f32(
        self, qtype: int, w_raw: np.ndarray, x: np.ndarray, n_out: int, k_in: int,
        n_threads: int = 12, use_fp64: bool = False
    ) -> np.ndarray:
        x_2d = np.ascontiguousarray(x.reshape(-1, k_in), dtype=np.float32)
        w_c = np.ascontiguousarray(w_raw, dtype=np.uint8)
        m = x_2d.shape[0]
        y = np.empty((m, n_out), dtype=np.float32)
        rc = self.lib.ggml_ref_matmul_f32(
            qtype, w_c.ctypes.data, x_2d.ctypes.data, y.ctypes.data,
            m, n_out, k_in, n_threads, 1 if use_fp64 else 0
        )
        if rc != 0:
            raise RuntimeError(f"ggml_ref_matmul_f32 failed: qtype={qtype} M={m} N={n_out} K={k_in} rc={rc}")
        return y if x.ndim == 2 else y.reshape(n_out)

    def quantize_bf16(self, dst_qtype: int, src_u16: np.ndarray, ne0: int, n_rows: int, n_threads: int = 12) -> np.ndarray:
        s = np.ascontiguousarray(src_u16, dtype=np.uint16)
        rb = self.row_bytes(dst_qtype, ne0)
        out = np.empty(n_rows * rb, dtype=np.uint8)
        rc = self.lib.ggml_ref_quantize_bf16(dst_qtype, s.ctypes.data, out.ctypes.data, ne0, n_rows, n_threads)
        if rc != 0:
            raise RuntimeError(f"ggml_ref_quantize_bf16 failed: dst_qtype={dst_qtype} rc={rc}")
        return out

    def quantize_f32(self, dst_qtype: int, src_f32: np.ndarray, ne0: int, n_rows: int, n_threads: int = 12) -> np.ndarray:
        s = np.ascontiguousarray(src_f32, dtype=np.float32)
        rb = self.row_bytes(dst_qtype, ne0)
        out = np.empty(n_rows * rb, dtype=np.uint8)
        rc = self.lib.ggml_ref_quantize_f32(dst_qtype, s.ctypes.data, out.ctypes.data, ne0, n_rows, n_threads)
        if rc != 0:
            raise RuntimeError(f"ggml_ref_quantize_f32 failed: dst_qtype={dst_qtype} rc={rc}")
        return out
