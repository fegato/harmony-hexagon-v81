#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""avx512_vnni_pack.py — ctypes Wrapper & Bit-Exact NumPy Fallback for libv6b_avx512_pack.so.

Accelerates Harmony V6-B Stage-3 CPU quantization & packing hotspots across all 96
Intel Xeon Gold 6252 AVX-512 VNNI threads (`ws2`), with automatic seamless fallback
to bit-exact NumPy whenever the shared library is not built on the current host.
"""

from __future__ import annotations

import ctypes
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_C_SRC = THIS_DIR / "avx512_vnni_pack.c"
DEFAULT_SO_PATH = THIS_DIR / "libv6b_avx512_pack.so"

V6B_FEAT_AVX512F = 1 << 0
V6B_FEAT_AVX512BW = 1 << 1
V6B_FEAT_AVX512VNNI = 1 << 2
V6B_FEAT_OPENMP = 1 << 3

_CACHED_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False


def build_shared_lib(
    *,
    c_src: Path = DEFAULT_C_SRC,
    out_so: Path = DEFAULT_SO_PATH,
    enable_avx512: bool = True,
    compiler: str | None = None,
) -> Path:
    """Compile `avx512_vnni_pack.c` into `libv6b_avx512_pack.so` with gcc/clang (zero pip deps)."""
    cc = compiler or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise FileNotFoundError("Neither gcc nor clang found on PATH")
    cmd = [cc, "-O3", "-fopenmp", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror"]
    if enable_avx512:
        cmd.extend(["-march=native", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"])
    cmd.extend([str(c_src), "-o", str(out_so), "-lm"])
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile {c_src}: {res.stderr or res.stdout}")
    return out_so


def _bind_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.v6b_abi_features.argtypes = []
    lib.v6b_abi_features.restype = ctypes.c_uint32

    lib.v6b_fwht64_f32_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.v6b_fwht64_f32_omp.restype = ctypes.c_int

    lib.v6b_dequant_q8_g64_tile32_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.v6b_dequant_q8_g64_tile32_omp.restype = ctypes.c_int

    lib.v6b_quant_pack_w4_g64_tile32_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.v6b_quant_pack_w4_g64_tile32_omp.restype = ctypes.c_int

    lib.v6b_quant_pack_q8_g64_tile32_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.v6b_quant_pack_q8_g64_tile32_omp.restype = ctypes.c_int

    lib.v6b_dot_u8_i8_vnni_omp.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.v6b_dot_u8_i8_vnni_omp.restype = ctypes.c_int
    return lib


def load_lib(so_path: Path | None = None) -> ctypes.CDLL | None:
    """Load `libv6b_avx512_pack.so` if present on host, else return None for NumPy fallback."""
    global _CACHED_LIB, _TRIED_LOAD
    if so_path is not None:
        return _bind_lib(so_path) if so_path.is_file() else None
    if _TRIED_LOAD:
        return _CACHED_LIB
    _TRIED_LOAD = True
    env_p = os.environ.get("V6B_AVX512_LIB")
    cand = Path(env_p) if env_p else DEFAULT_SO_PATH
    if cand.is_file():
        try:
            _CACHED_LIB = _bind_lib(cand)
        except OSError:
            _CACHED_LIB = None
    return _CACHED_LIB


def abi_features(lib: ctypes.CDLL | None = None) -> dict[str, bool]:
    l = lib or load_lib()
    mask = int(l.v6b_abi_features()) if l is not None else 0
    return {
        "native_loaded": l is not None,
        "avx512f": bool(mask & V6B_FEAT_AVX512F),
        "avx512bw": bool(mask & V6B_FEAT_AVX512BW),
        "avx512vnni": bool(mask & V6B_FEAT_AVX512VNNI),
        "openmp": bool(mask & V6B_FEAT_OPENMP),
    }


def _fwht64_np(x: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    if signs is not None:
        out *= signs.astype(np.float32)[None, :]
    n_rows, k_cols = out.shape
    v = out.reshape(n_rows, k_cols // 64, 64)
    step = 1
    while step < 64:
        v2 = v.reshape(n_rows, k_cols // 64, 64 // (2 * step), 2, step)
        a = v2[:, :, :, 0, :].copy()
        b = v2[:, :, :, 1, :].copy()
        v2[:, :, :, 0, :] = a + b
        v2[:, :, :, 1, :] = a - b
        step <<= 1
    v *= np.float32(0.125)
    return out


def fwht64_f32(
    x: np.ndarray,
    signs: np.ndarray | None = None,
    *,
    lib: ctypes.CDLL | None = None,
) -> np.ndarray:
    """Normalized FWHT-64 over axis -1 (uses OpenMP AVX-512 C lib when available, else NumPy)."""
    if x.ndim != 2 or (x.shape[1] % 64) != 0:
        raise ValueError(f"fwht64_f32 requires 2D [N, K] with K%64==0, got {x.shape}")
    l = lib if lib is not None else load_lib()
    if l is None:
        return _fwht64_np(x, signs)
    out = np.ascontiguousarray(x, dtype=np.float32).copy()
    s_ptr = ctypes.c_void_p(0)
    s_arr = None
    if signs is not None:
        s_arr = np.ascontiguousarray(signs, dtype=np.int8)
        s_ptr = ctypes.c_void_p(s_arr.ctypes.data)
    rc = l.v6b_fwht64_f32_omp(ctypes.c_void_p(out.ctypes.data), out.shape[0], out.shape[1], s_ptr)
    if rc != 0:
        raise RuntimeError(f"v6b_fwht64_f32_omp failed with rc={rc}")
    return out


def quant_pack_w4_g64_tile32(
    w_f32: np.ndarray,
    *,
    exp_bias: int = 7,
    lib: ctypes.CDLL | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Quantize float32[N, K] -> bit-exact W4_G64 TILE32 via AVX-512 OpenMP (or NumPy fallback)."""
    n_rows, k_cols = w_f32.shape
    if (n_rows % 32) != 0 or (k_cols % 256) != 0:
        raise ValueError(f"W4_G64 TILE32 requires N%32==0 and K%256==0, got {w_f32.shape}")
    l = lib if lib is not None else load_lib()
    if l is None:
        import repack_v5a_to_v6e as r6
        return r6.quantize_w4_g64_tile32(w_f32, exp_bias=exp_bias, device="cpu")

    arr = np.ascontiguousarray(w_f32, dtype=np.float32)
    out = np.empty((n_rows // 32) * 17 * k_cols, dtype=np.uint8)
    metrics = np.zeros(4, dtype=np.float64)
    rc = l.v6b_quant_pack_w4_g64_tile32_omp(
        ctypes.c_void_p(arr.ctypes.data),
        ctypes.c_void_p(out.ctypes.data),
        n_rows,
        k_cols,
        int(exp_bias),
        ctypes.c_void_p(metrics.ctypes.data),
    )
    if rc != 0:
        raise RuntimeError(f"v6b_quant_pack_w4_g64_tile32_omp failed with rc={rc}")
    w_norm2, dq_norm2, dot, diff2 = (float(metrics[i]) for i in range(4))
    cos = dot / max(math.sqrt(w_norm2 * dq_norm2), 1e-30)
    snr_db = 10.0 * math.log10(max(w_norm2, 1e-30) / max(diff2, 1e-30))

    import repack_v5a_to_v6e as r6
    nt = n_rows // 32
    sc_u16 = np.ascontiguousarray(out.reshape(nt, 17 * k_cols)[:, 16 * k_cols :]).view("<u2").reshape(n_rows, k_cols // 64)
    audit = r6.audit_fp16_scales(sc_u16)
    return out.tobytes(), {
        "cos": cos,
        "snr_db": snr_db,
        "scale_audit": audit,
        "exp_bias": int(exp_bias),
        "backend": "avx512_omp",
    }


def dot_u8_i8_vnni(
    a_u8: np.ndarray,
    b_i8: np.ndarray,
    *,
    lib: ctypes.CDLL | None = None,
) -> np.ndarray:
    """Compute exact int32 matmul a_u8[M, K] @ b_i8[N, K]^T via AVX-512 VNNI (or NumPy fallback)."""
    a = np.ascontiguousarray(a_u8, dtype=np.uint8)
    b = np.ascontiguousarray(b_i8, dtype=np.int8)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Shape mismatch: a={a.shape}, b={b.shape}")
    l = lib if lib is not None else load_lib()
    if l is None:
        return (a.astype(np.int32) @ b.astype(np.int32).T).astype(np.int32)
    out = np.empty((a.shape[0], b.shape[0]), dtype=np.int32)
    rc = l.v6b_dot_u8_i8_vnni_omp(
        ctypes.c_void_p(a.ctypes.data),
        ctypes.c_void_p(b.ctypes.data),
        ctypes.c_void_p(out.ctypes.data),
        a.shape[0],
        b.shape[0],
        a.shape[1],
    )
    if rc != 0:
        raise RuntimeError(f"v6b_dot_u8_i8_vnni_omp failed with rc={rc}")
    return out


def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Build or inspect Harmony V6-B AVX-512 VNNI Stage-3 pack library.")
    ap.add_argument("--build", action="store_true", help="Compile libv6b_avx512_pack.so on current host")
    ap.add_argument("--no-avx512", action="store_true", help="Build portable OpenMP-only fallback without AVX-512 flags")
    ap.add_argument("--out", type=Path, default=DEFAULT_SO_PATH, help="Output .so path")
    args = ap.parse_args()
    if args.build:
        so = build_shared_lib(out_so=args.out, enable_avx512=(not args.no_avx512))
        print(json.dumps({"built": str(so), "features": abi_features(load_lib(so))}, indent=2))
        return 0
    print(json.dumps({"so_exists": args.out.is_file(), "features": abi_features(load_lib(args.out))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
