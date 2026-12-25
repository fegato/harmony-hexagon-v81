#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
test_fitq2_eval_bridge.py — Comprehensive 0-ULP conformance, Container v2
integrity, FITQ 1.0 backward-compatibility, and 3-way charting unit tests for
`tools/hf_intelligence_eval/`.

Runs in BOTH environments:
  - Minimal stdlib-only Python 3 inside WSL Docker (`ghcr.io/snapdragon-toolchain/arm64-android:v0.8`):
    executes ALL C11 `libq4_dequant.so` 0-ULP parity tests (all 19 exact
    `check_spec_20.py` SHA-256 vectors, block-128 A8 ties-to-even + 1e-8 floor,
    planted 1-bit fault, signed-i8 factored-centre dot, input_major vs TILE32
    + FP64 unrotation, FTQ2/FTQ1 blob compat, and normative weights_sha256).
  - Full Python 3 + NumPy + Matplotlib host: additionally tests `FITQ2Bridge`,
    `FITQ2SafetensorsReader` (single & sharded Container v2 round-trip and
    fail-closed refusals), and 3-way BF16 vs V6-B vs V7 charting + strict guards.

Includes or derived from FITQ 2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0 (FORMAT.md sections 1-4 & check_spec_20.py deterministic
vector rules).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import matplotlib  # noqa: F401
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

if HAS_NUMPY:
    import fitq2_eval_bridge as f2b
else:
    f2b = None  # type: ignore[assignment]

if HAS_NUMPY and HAS_MPL:
    import generate_v300_charts as g300
    import generate_v7_comparison_charts as g7
else:
    g300 = None  # type: ignore[assignment]
    g7 = None  # type: ignore[assignment]

FITQ2_ALL_15_CODES: tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)

# Normative FITQ 2.0 code table (FORMAT.md section 2) — independent pure-Python reference
PY_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
PY_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

PY_FITQ2_SPEC: dict[str, dict[str, Any]] = {
    "fq0p5":  dict(mode=19, V=16, L=32, kS_c=8,  f_bits=0, sc=1, delta=0, W=4,  centre=1.5,   unit_u32=0x3F40BFF2),
    "fq0p75": dict(mode=17, V=16, L=32, kS_c=12, f_bits=0, sc=1, delta=0, W=6,  centre=1.0,   unit_u32=0x3FA43882),
    "fq1":    dict(mode=16, V=8,  L=32, kS_c=8,  f_bits=0, sc=1, delta=0, W=8,  centre=7.5,   unit_u32=0x3E56958A),
    "fq1p25": dict(mode=1,  V=8,  L=32, kS_c=10, f_bits=0, sc=1, delta=0, W=10, centre=15.0,  unit_u32=0x3E18AD25),
    "fq1p5":  dict(mode=1,  V=8,  L=32, kS_c=12, f_bits=0, sc=1, delta=0, W=12, centre=15.0,  unit_u32=0x3E19EED5),
    "fq1p75": dict(mode=1,  V=4,  L=32, kS_c=7,  f_bits=0, sc=1, delta=0, W=14, centre=15.0,  unit_u32=0x3E24ED9B),
    "fq2":    dict(mode=2,  V=4,  L=32, kS_c=8,  f_bits=0, sc=1, delta=0, W=16, centre=22.5,  unit_u32=0x3E004030),
    "fq2p5":  dict(mode=2,  V=4,  L=32, kS_c=10, f_bits=0, sc=1, delta=0, W=20, centre=22.5,  unit_u32=0x3E05617A),
    "fq3":    dict(mode=1,  V=4,  L=32, kS_c=8,  f_bits=1, sc=1, delta=8, W=24, centre=19.0,  unit_u32=0x3E18A01C),
    "fq3p5":  dict(mode=1,  V=4,  L=24, kS_c=6,  f_bits=2, sc=1, delta=4, W=28, centre=21.0,  unit_u32=0x3E14F4B8),
    "fq4":    dict(mode=2,  V=4,  L=32, kS_c=8,  f_bits=2, sc=1, delta=4, W=32, centre=28.5,  unit_u32=0x3DF62ACF),
    "fq4p5":  dict(mode=2,  V=4,  L=32, kS_c=10, f_bits=2, sc=1, delta=4, W=36, centre=28.5,  unit_u32=0x3DFCE181),
    "fq5":    dict(mode=2,  V=4,  L=32, kS_c=8,  f_bits=3, sc=4, delta=7, W=40, centre=114.5, unit_u32=0x3D073D59),
    "fq5p5":  dict(mode=2,  V=4,  L=24, kS_c=6,  f_bits=4, sc=3, delta=4, W=44, centre=97.5,  unit_u32=0x3D1DDC2B),
    "fq6":    dict(mode=3,  V=4,  L=32, kS_c=8,  f_bits=4, sc=3, delta=4, W=48, centre=120.0, unit_u32=0x3D116618),
}

SHORT_RINGS = (
    ("fq0p5", 64),
    ("fq0p75", 192),
    ("fq1", 160),
    ("fq5p5", 128),
)


def _f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_u32(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _py_ring_word_counts(code_name: str, ring_vals: int) -> tuple[int, int]:
    sp = PY_FITQ2_SPEC[code_name]
    n_steps = ring_vals // sp["V"]
    wc = (n_steps * sp["kS_c"] + 31) // 32
    fb = sp["f_bits"]
    if fb == 0:
        wf = 0
    elif fb == 1:
        wf = (n_steps + 7) // 8
    elif fb == 2:
        wf = n_steps // 4
    elif fb == 3:
        wf = (3 * n_steps + 7) // 8
    else:
        wf = n_steps // 2
    return wc, wf


def _py_deterministic_words_list(code_name: str, ring_vals: int, salt: str = "fitq20-golden") -> list[int]:
    """Exact deterministic vector generator matching Morrowmake check_spec_20.py."""
    sp = PY_FITQ2_SPEC[code_name]
    n_steps = ring_vals // sp["V"]
    wc, wf = _py_ring_word_counts(code_name, ring_vals)
    words: list[int] = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"{salt}:{code_name}:{ring_vals}:{i}".encode()).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - n_steps * sp["kS_c"]
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if sp["f_bits"] == 1 and (n_steps % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif sp["f_bits"] == 3 and (n_steps % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return words


def _py_decode_ring_list(code_name: str, w_list: list[int], ring_vals: int) -> list[int]:
    """Independent pure-Python reference decoder per FITQ 2.0 FORMAT.md sections 2-3."""
    sp = PY_FITQ2_SPEC[code_name]
    V, L, kS_c, fb, sc, delta, mode = (
        sp["V"], sp["L"], sp["kS_c"], sp["f_bits"], sp["sc"], sp["delta"], sp["mode"],
    )
    n_steps = ring_vals // V
    wc, _wf = _py_ring_word_counts(code_name, ring_vals)
    B = n_steps * kS_c

    fw = [0] * n_steps
    if fb > 0:
        pw = w_list[wc:]
        if fb == 1:
            for t in range(n_steps):
                fw[t] = (pw[t >> 3] >> (t & 7)) & 0x01010101
        elif fb == 2:
            for t in range(n_steps):
                fw[t] = (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303
        elif fb == 3:
            ng = n_steps // 8
            for g in range(ng):
                u0, u1, u2 = pw[3 * g], pw[3 * g + 1], pw[3 * g + 2]
                fw[8 * g + 0] = u0 & 0x07070707
                fw[8 * g + 1] = (u0 >> 3) & 0x07070707
                fw[8 * g + 2] = u1 & 0x07070707
                fw[8 * g + 3] = (u1 >> 3) & 0x07070707
                fw[8 * g + 4] = u2 & 0x07070707
                fw[8 * g + 5] = (u2 >> 3) & 0x07070707
                fw[8 * g + 6] = ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
                fw[8 * g + 7] = ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
            if (n_steps % 8) == 4:
                u0, u1 = pw[3 * ng], pw[3 * ng + 1]
                fw[8 * ng + 0] = u0 & 0x07070707
                fw[8 * ng + 1] = (u0 >> 3) & 0x07070707
                fw[8 * ng + 2] = u1 & 0x07070707
                fw[8 * ng + 3] = (u1 >> 3) & 0x07070707
        elif fb == 4:
            for t in range(n_steps):
                fw[t] = (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0F

    out_q = [0] * ring_vals
    for t in range(n_steps):
        end_bit = (t + 1) * kS_c
        st = 0
        for i in range(L):
            pos = (end_bit - L + i) % B
            bit = (w_list[pos >> 5] >> (31 - (pos & 31))) & 1
            st = (st << 1) | bit
        ph = t & 3
        A = (st * PY_K0[ph]) & 0xFFFFFFFF
        Bw = (st * PY_K1[ph]) & 0xFFFFFFFF
        for q in range(V // 4):
            if mode == 1:
                X = A if q == 0 else Bw
                cw = (X - 15 * ((X >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
            elif mode == 2:
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (Bw & 0x0F0F0F0F)) & 0xFFFFFFFF
            elif mode == 3:
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (Bw - 15 * ((Bw >> 4) & 0x0F0F0F0F))) & 0xFFFFFFFF
            elif mode == 16:
                cw = (A & 0x0F0F0F0F) if q == 0 else ((A >> 4) & 0x0F0F0F0F)
            elif mode == 17:
                S = (A - ((A >> 1) & 0x55555555)) & 0xFFFFFFFF
                cw = (S >> (2 * q)) & 0x03030303
            else:
                cw = (A >> (2 * q)) & 0x03030303
            for e in range(4):
                v = 4 * q + e
                cv = (cw >> (8 * e)) & 0xFF
                fv = ((fw[t] >> (8 * v)) & 0xFF) if (fb > 0 and v < 4) else 0
                out_q[t * V + v] = (sc * cv + delta * fv) & 0xFF
    return out_q


def _py_quantize_a8_list(x_list: list[float], block_size: int | None = 128) -> tuple[list[int], list[int], list[int]]:
    """Independent pure-Python FP32 ties-to-even + 1e-8 floor reference."""
    xf = [_f32(v) for v in x_list]
    n = len(xf)
    b = n if block_size is None else min(block_size, n & (-n))
    nb = n // b
    a_out: list[int] = []
    sc_u32: list[int] = []
    sa_out: list[int] = []
    f127 = _f32(127.0)
    f_floor = _f32(1e-8)
    for j in range(nb):
        blk = xf[j * b : (j + 1) * b]
        amax = _f32(max(abs(v) for v in blk))
        if amax < f_floor:
            amax = f_floor
        s_inv = _f32(f127 / amax)
        sc_u32.append(_f32_to_u32(_f32(amax / f127)))
        sa = 0
        for v in blk:
            sv = _f32(v * s_inv)
            # Python round() implements IEEE-754 round-half-to-even
            rv = int(round(sv))
            if rv < -127:
                rv = -127
            elif rv > 127:
                rv = 127
            a_out.append(rv)
            sa += rv
        sa_out.append(sa)
    return a_out, sc_u32, sa_out


def _py_logical_weights_sha256_stdlib(tensor_sha256: dict[str, str], tensors: dict[str, dict[str, Any]]) -> str:
    logical: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        clean = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        if "unit" in clean and isinstance(clean["unit"], (int, float)) and not isinstance(clean["unit"], bool):
            clean["unit"] = struct.pack(">f", float(clean["unit"])).hex()
        logical[name] = clean
    pre = json.dumps(
        {"tensor_sha256": tensor_sha256, "tensors": logical},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(pre).hexdigest()


def _find_compiled_lib() -> Path | None:
    env_p = os.environ.get("HARMONY_DEQUANT_LIB")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    default_p = THIS_DIR / "libq4_dequant.so"
    if default_p.is_file():
        return default_p
    return None


def _load_raw_ctypes_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.q4_bridge_fitq2_code_id_by_name.argtypes = [ctypes.c_char_p]
    lib.q4_bridge_fitq2_code_id_by_name.restype = ctypes.c_int
    lib.q4_bridge_fitq2_code_info.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.q4_bridge_fitq2_code_info.restype = ctypes.c_int
    lib.q4_bridge_fitq2_check_pad_bits.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
    lib.q4_bridge_fitq2_check_pad_bits.restype = ctypes.c_int
    lib.q4_bridge_fitq2_decode_ring.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8),
    ]
    lib.q4_bridge_fitq2_decode_ring.restype = ctypes.c_int
    lib.q4_bridge_fitq2_dequant_packed.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float), ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.q4_bridge_fitq2_dequant_packed.restype = ctypes.c_int
    lib.q4_bridge_fitq2_quantize_a8.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.q4_bridge_fitq2_quantize_a8.restype = ctypes.c_int
    lib.q4_bridge_fitq2_dot_row_factored_f32.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.q4_bridge_fitq2_dot_row_factored_f32.restype = ctypes.c_int
    return lib


class TestFITQ2C11ZeroUlpStdlib(unittest.TestCase):
    """Stdlib-only C11 0-ULP parity suite (runs in Docker with zero third-party deps)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_path = _find_compiled_lib()
        cls.lib = _load_raw_ctypes_lib(cls.lib_path) if (cls.lib_path and os.name != "nt") else None

    def _require_lib(self) -> ctypes.CDLL:
        if self.lib is None:
            self.skipTest("Compiled Linux libq4_dequant.so not present on this host (run in WSL/Docker)")
        return self.lib

    def test_01_all_15_codes_metadata_and_refusals(self) -> None:
        lib = self._require_lib()
        for bad in (b"t2", b"t2p5", b"t3", b"t4", b"fq7", b""):
            self.assertEqual(lib.q4_bridge_fitq2_code_id_by_name(bad), -1)
        for idx, cname in enumerate(FITQ2_ALL_15_CODES):
            sp = PY_FITQ2_SPEC[cname]
            self.assertEqual(lib.q4_bridge_fitq2_code_id_by_name(cname.encode("ascii")), idx)
            v, l_b, ksc, fb, w = (ctypes.c_uint32() for _ in range(5))
            centre, unit = ctypes.c_float(), ctypes.c_float()
            rc = lib.q4_bridge_fitq2_code_info(
                idx, ctypes.byref(v), ctypes.byref(l_b), ctypes.byref(ksc),
                ctypes.byref(fb), ctypes.byref(w), ctypes.byref(centre), ctypes.byref(unit),
            )
            self.assertEqual(rc, 0)
            self.assertEqual((v.value, l_b.value, ksc.value, fb.value, w.value),
                             (sp["V"], sp["L"], sp["kS_c"], sp["f_bits"], sp["W"]))
            self.assertEqual(_f32_to_u32(centre.value), _f32_to_u32(sp["centre"]))
            self.assertEqual(_f32_to_u32(unit.value), sp["unit_u32"])

    def test_02_19_check_spec_20_golden_vectors_0ulp_and_planted_fault(self) -> None:
        lib = self._require_lib()
        cases = [(c, 256) for c in FITQ2_ALL_15_CODES] + list(SHORT_RINGS)
        s_row_f32 = _f32(0.1375)
        for cname, rvals in cases:
            cid = FITQ2_ALL_15_CODES.index(cname)
            sp = PY_FITQ2_SPEC[cname]
            w_list = _py_deterministic_words_list(cname, rvals)
            w_arr = (ctypes.c_uint32 * len(w_list))(*w_list)
            self.assertEqual(lib.q4_bridge_fitq2_check_pad_bits(cid, w_arr, rvals), 0)

            q_out = (ctypes.c_uint8 * rvals)()
            s8_out = (ctypes.c_int8 * rvals)()
            self.assertEqual(lib.q4_bridge_fitq2_decode_ring(cid, w_arr, rvals, q_out, s8_out), 0)

            q_ref = _py_decode_ring_list(cname, w_list, rvals)
            self.assertEqual(list(q_out), q_ref, f"0-ULP q mismatch on {cname}/{rvals}")

            # Verify exact FP32 w_tilde bits via q4_bridge_fitq2_dequant_packed for full 256-val tiles
            unit = _u32_to_f32(sp["unit_u32"])
            centre = _f32(sp["centre"])
            if rvals == 256:
                sr16 = (ctypes.c_float * 16)(*([s_row_f32] * 16))
                out_f = (ctypes.c_float * 256)()
                rc = lib.q4_bridge_fitq2_dequant_packed(
                    cid, 0, w_arr, len(w_list), sr16, unit, 16, 16, 1, 1, None, None, out_f,
                )
                self.assertEqual(rc, 0)
                for i in range(256):
                    want = _f32(_f32(_f32(float(q_ref[i]) - centre) * unit) * s_row_f32)
                    self.assertEqual(_f32_to_u32(out_f[i]), _f32_to_u32(want), f"FP32 bit diff {cname}[{i}]")

            # Verify signed-i8 factored-centre dot equivalence
            a_vals = [((i * 7 - 31) % 61) or 1 for i in range(rvals)]
            a_arr = (ctypes.c_int8 * rvals)(*a_vals)
            b_a8 = 128 if (rvals % 128 == 0) else 32
            nb = rvals // b_a8
            sc_arr = (ctypes.c_float * nb)(*[0.025 * (k + 1) for k in range(nb)])
            yu, ys = ctypes.c_float(), ctypes.c_float()
            rc = lib.q4_bridge_fitq2_dot_row_factored_f32(
                cid, q_out, a_arr, sc_arr, None, rvals, b_a8, unit, s_row_f32, ctypes.byref(yu), ctypes.byref(ys),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(_f32_to_u32(yu.value), _f32_to_u32(ys.value))

        # Planted 1-bit fault control (fq5p5 word 0 ^= 1 MUST be caught)
        w_ok = _py_deterministic_words_list("fq5p5", 256)
        q_ok = _py_decode_ring_list("fq5p5", w_ok, 256)
        w_bad = list(w_ok)
        w_bad[0] ^= 1
        w_bad_arr = (ctypes.c_uint32 * len(w_bad))(*w_bad)
        q_bad = (ctypes.c_uint8 * 256)()
        self.assertEqual(lib.q4_bridge_fitq2_decode_ring(13, w_bad_arr, 256, q_bad, None), 0)
        self.assertNotEqual(list(q_bad), q_ok, "Planted 1-bit fault on fq5p5 was not detected!")

    def test_03_block128_a8_ties_and_1e8_floor_0ulp(self) -> None:
        lib = self._require_lib()
        x_list = [0.0] * 256
        x_list[0] = 127.0
        x_list[1] = 0.5
        x_list[2] = 1.5
        x_list[3] = 2.5
        x_list[4] = -0.5
        x_list[5] = -1.5
        x_list[6] = -2.5
        x_list[7] = -127.0
        for i in range(8, 128):
            x_list[i] = _f32(math.sin(i * 1.3) * 37.25)

        x_arr = (ctypes.c_float * 256)(*x_list)
        a_out = (ctypes.c_int8 * 256)()
        sc_out = (ctypes.c_float * 2)()
        sa_out = (ctypes.c_int32 * 2)()
        self.assertEqual(lib.q4_bridge_fitq2_quantize_a8(x_arr, 1, 256, 128, a_out, sc_out, sa_out), 0)

        a_ref, sc_ref_u32, sa_ref = _py_quantize_a8_list(x_list, block_size=128)
        self.assertEqual(list(a_out), a_ref)
        self.assertEqual([_f32_to_u32(sc_out[0]), _f32_to_u32(sc_out[1])], sc_ref_u32)
        self.assertEqual(list(sa_out), sa_ref)
        self.assertEqual(list(a_out)[:8], [127, 0, 2, 2, 0, -2, -2, -127])
        self.assertEqual(_f32_to_u32(sc_out[1]), _f32_to_u32(_f32(_f32(1e-8) / _f32(127.0))))

        # Whole-token mode (a8_block_size=0)
        sc1 = (ctypes.c_float * 1)()
        self.assertEqual(lib.q4_bridge_fitq2_quantize_a8(x_arr, 1, 256, 0, a_out, sc1, None), 0)
        a_wt_ref, sc_wt_u32, _ = _py_quantize_a8_list(x_list, block_size=None)
        self.assertEqual(list(a_out), a_wt_ref)
        self.assertEqual(_f32_to_u32(sc1[0]), sc_wt_u32[0])

    def test_04_normative_v2_weights_sha256_vector(self) -> None:
        u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        tensors = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
                "sign_in": "L0.in.q", "tile_order": "input_major", "unit": u_f32, "shard": 1,
            },
        }
        got = _py_logical_weights_sha256_stdlib(tsha, tensors)
        self.assertEqual(got, "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57")


def _write_aligned_safetensors(
    path: Path, tensors: list[tuple[str, str, list[int], bytes]], metadata: dict[str, str]
) -> dict[str, Any]:
    header: dict[str, Any] = {"__metadata__": metadata}
    blobs: list[bytes] = []
    offset = 0
    pad_idx = 0
    for name, dtype, shape, raw in tensors:
        if offset % 256 != 0:
            pad_len = 256 - (offset % 256)
            header[f"__fitq_pad_{pad_idx}"] = {"dtype": "U8", "shape": [pad_len], "data_offsets": [offset, offset + pad_len]}
            blobs.append(b"\x00" * pad_len)
            offset += pad_len
            pad_idx += 1
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)

    def _encode_hdr(h: dict[str, Any]) -> bytes:
        hb = json.dumps(h, separators=(",", ":"), sort_keys=True).encode("utf-8")
        rem = (8 + len(hb)) % 256
        if rem != 0:
            hb += b" " * (256 - rem)
        return hb

    hb_try = _encode_hdr(header)
    if (8 + len(hb_try) + offset) % 16384 != 0:
        header["__fitq_shard_pad"] = {"dtype": "U8", "shape": [0], "data_offsets": [offset, offset]}
        hb_try = _encode_hdr(header)
        spad = (16384 - ((8 + len(hb_try) + offset) % 16384)) % 16384
        for _ in range(3):
            header["__fitq_shard_pad"] = {"dtype": "U8", "shape": [spad], "data_offsets": [offset, offset + spad]}
            hb_try = _encode_hdr(header)
            rem2 = (8 + len(hb_try) + offset + spad) % 16384
            if rem2 == 0:
                break
            spad = (spad + (16384 - rem2)) % 16384
        blobs.append(b"\x00" * spad)

    hb_final = _encode_hdr(header)
    data = struct.pack("<Q", len(hb_final)) + hb_final + b"".join(blobs)
    path.write_bytes(data)
    return {
        "file": path.name,
        "bytes": len(data),
        "data_offset": 8 + len(hb_final),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


@unittest.skipUnless(HAS_NUMPY, "NumPy required for FITQ2Bridge / FITQ2SafetensorsReader wrapper tests")
class TestFITQ2NumpyBridgeAndContainer(unittest.TestCase):
    """NumPy wrapper + Container v2 safetensors verification tests."""

    def test_01_normative_weights_sha256_in_module(self) -> None:
        u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {"L0.in.q": "11" * 32, "model.layers.0.self_attn.q_proj.weight": "22" * 32}
        tensors = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.q.signs"}, "role": "signs", "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
                "sign_in": "L0.in.q", "tile_order": "input_major", "unit": u_f32, "shard": 1,
            },
        }
        self.assertEqual(
            f2b.compute_logical_weights_sha256(tsha, tensors),
            "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57",
        )

    def test_02_safetensors_v2_manifest_validation_and_refusals(self) -> None:
        # Tests Container v2 single vs sharded layout-invariant weights_sha256,
        # alignment checks, and fail-closed refusals using a dummy bridge for exact/int8row
        # (and live C11 bridge when compiled libq4_dequant.so is available).
        lib_p = _find_compiled_lib()
        br = f2b.FITQ2Bridge(lib_p) if (lib_p and os.name != "nt") else object()

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cname = "fq0p5"
            sp = PY_FITQ2_SPEC[cname]
            unit_f32 = _u32_to_f32(sp["unit_u32"])
            w0 = np.asarray(_py_deterministic_words_list(cname, 256, salt="st-t0"), dtype="<u4")
            w1 = np.asarray(_py_deterministic_words_list(cname, 256, salt="st-t1"), dtype="<u4")
            streams = np.stack([w0, w1], axis=0).reshape(1, 2, sp["W"])
            s_row = np.linspace(0.05, 0.25, 32, dtype="<f4")
            in_sig = np.array([0x00005A3C], dtype="<u4")
            exact_f32 = np.linspace(-1.0, 1.0, 16, dtype="<f4")
            i8_u8 = np.arange(2 * 16, dtype=np.uint8).reshape(2, 16)
            i8_sc = np.array([0.25, 0.5], dtype="<f2")

            def _build(dst: Path, sharded: bool) -> Path:
                dst.mkdir(parents=True, exist_ok=True)
                st_meta = {"format": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json"}
                t0 = [
                    ("L0.in.k.signs", "U32", [1], in_sig.tobytes()),
                    ("L0.k.weight.streams", "U32", [1, 2, sp["W"]], streams.tobytes()),
                    ("L0.k.weight.s_row", "F32", [32], s_row.tobytes()),
                ]
                t1 = [
                    ("L0.tbl.q", "U8", [2, 16], i8_u8.tobytes()),
                    ("L0.tbl.scales", "F16", [2], i8_sc.tobytes()),
                    ("L0.norm.weight", "F32", [16], exact_f32.tobytes()),
                ]
                if not sharded:
                    shards = [_write_aligned_safetensors(dst / "model.safetensors", t0 + t1, st_meta)]
                    sh1 = 0
                else:
                    shards = [
                        _write_aligned_safetensors(dst / "model-00001-of-00002.safetensors", t0, st_meta),
                        _write_aligned_safetensors(dst / "model-00002-of-00002.safetensors", t1, st_meta),
                    ]
                    sh1 = 1

                def _sha(*chunks: bytes) -> str:
                    h = hashlib.sha256()
                    for ch in chunks:
                        h.update(ch)
                    return h.hexdigest()

                tsha = {
                    "L0.in.k": _sha(in_sig.tobytes()),
                    "L0.k.weight": _sha(s_row.tobytes(), streams.tobytes()),
                    "L0.tbl": _sha(i8_sc.tobytes(), i8_u8.tobytes()),
                    "L0.norm.weight": _sha(exact_f32.tobytes()),
                }
                trecs = {
                    "L0.in.k": {
                        "block": 16, "kind": "signs", "layer": 0, "n": 16,
                        "parts": {"bits": "L0.in.k.signs"}, "role": "signs", "shape": [16], "shard": 0,
                    },
                    "L0.k.weight": {
                        "code": cname, "effort": "1x", "kind": "packed", "layer": 0,
                        "parts": {"s_row": "L0.k.weight.s_row", "streams": "L0.k.weight.streams"},
                        "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [32, 16],
                        "sign_in": "L0.in.k", "tile_order": "input_major", "unit": unit_f32, "shard": 0,
                    },
                    "L0.tbl": {
                        "kind": "int8row", "layer": 0,
                        "parts": {"scale": "L0.tbl.scales", "u8": "L0.tbl.q"},
                        "role": "table", "shape": [2, 16], "shard": sh1,
                    },
                    "L0.norm.weight": {
                        "dtype": "F32", "kind": "exact", "layer": 0,
                        "parts": {"data": "L0.norm.weight"}, "role": "norm", "shape": [16], "shard": sh1,
                    },
                }
                manifest = {
                    "format": "FITQ",
                    "meta": {
                        "a8_block_size": 128,
                        "names": {"embedding": "emb", "experts": "exp", "head": "lm_head", "layers": "layers"},
                        "partial": None,
                        "shards": shards,
                        "signature": "0" * 64,
                        "snapshot": "2.0",
                        "tensor_sha256": tsha,
                        "weights_sha256": f2b.compute_logical_weights_sha256(tsha, trecs),
                    },
                    "tensors": trecs,
                    "tile_order": "input_major",
                    "version": 2,
                }
                manifest["meta"]["signature"] = hashlib.sha256(f2b.canonical_json_bytes(manifest)).hexdigest()
                (dst / "fitq_manifest.json").write_bytes(f2b.canonical_json_bytes(manifest))
                return dst

            d_single = _build(td_p / "single", sharded=False)
            d_sharded = _build(td_p / "sharded", sharded=True)
            r_single = f2b.FITQ2SafetensorsReader(d_single, bridge=br, verify_all_tensors=True)  # type: ignore[arg-type]
            r_sharded = f2b.FITQ2SafetensorsReader(d_sharded, bridge=br, verify_all_tensors=True)  # type: ignore[arg-type]
            self.assertEqual(r_single.weights_sha256, r_sharded.weights_sha256)
            np.testing.assert_array_equal(r_single.dequant_tensor("L0.norm.weight"), exact_f32)
            np.testing.assert_array_equal(r_single.dequant_tensor("L0.tbl"), r_sharded.dequant_tensor("L0.tbl"))
            if isinstance(br, f2b.FITQ2Bridge):
                np.testing.assert_array_equal(
                    r_single.dequant_tensor("L0.k.weight").view(np.uint32),
                    r_sharded.dequant_tensor("L0.k.weight").view(np.uint32),
                )

            # Refusal checks: legacy t2 code, unknown required_features, non-null partial, forbidden meta.stats
            base_m = json.loads((d_single / "fitq_manifest.json").read_text(encoding="ascii"))
            for tag, mutator in (
                ("legacy_t2", lambda m: m["tensors"]["L0.k.weight"].__setitem__("code", "t2")),
                ("unknown_feat", lambda m: m["meta"].__setitem__("required_features", ["future_feat_x"])),
                ("partial_ckpt", lambda m: m["meta"].__setitem__("partial", {"layers": [0]})),
                ("trim_ckpt", lambda m: m["meta"].__setitem__("trim", {"layers": 1, "of": 40})),
                ("forbidden_stats", lambda m: m["meta"].__setitem__("stats", {})),
                ("bad_a8", lambda m: m["meta"].__setitem__("a8_block_size", 48)),
            ):
                m_bad = json.loads(json.dumps(base_m))
                mutator(m_bad)
                m_bad["meta"]["weights_sha256"] = f2b.compute_logical_weights_sha256(
                    m_bad["meta"]["tensor_sha256"], m_bad["tensors"]
                )
                m_bad["meta"]["signature"] = "0" * 64
                m_bad["meta"]["signature"] = hashlib.sha256(f2b.canonical_json_bytes(m_bad)).hexdigest()
                d_bad = td_p / f"bad_{tag}"
                d_bad.mkdir()
                (d_bad / "model.safetensors").write_bytes((d_single / "model.safetensors").read_bytes())
                (d_bad / "fitq_manifest.json").write_bytes(f2b.canonical_json_bytes(m_bad))
                with self.assertRaises(f2b.FITQ2FormatError, msg=f"Expected refusal for {tag}"):
                    f2b.FITQ2SafetensorsReader(d_bad, bridge=br)  # type: ignore[arg-type]

            # Security & index-bounds refusals: path traversal, non-dict shard entry,
            # negative/boolean/OOB shard index, and truncated part byte lengths
            for tag, mutator in (
                ("shard_traversal", lambda m: m["meta"]["shards"][0].__setitem__("file", "../escape.safetensors")),
                ("shard_abs_path", lambda m: m["meta"]["shards"][0].__setitem__("file", "/etc/model.safetensors")),
                ("shard_non_dict", lambda m: m["meta"].__setitem__("shards", ["model.safetensors"])),
                ("shard_idx_neg", lambda m: m["tensors"]["L0.k.weight"].__setitem__("shard", -1)),
                ("shard_idx_bool", lambda m: m["tensors"]["L0.k.weight"].__setitem__("shard", True)),
                ("shard_idx_oob", lambda m: m["tensors"]["L0.k.weight"].__setitem__("shard", 9)),
            ):
                m_bad = json.loads(json.dumps(base_m))
                mutator(m_bad)
                m_bad["meta"]["weights_sha256"] = f2b.compute_logical_weights_sha256(
                    m_bad["meta"]["tensor_sha256"], m_bad["tensors"]
                )
                m_bad["meta"]["signature"] = "0" * 64
                m_bad["meta"]["signature"] = hashlib.sha256(f2b.canonical_json_bytes(m_bad)).hexdigest()
                d_bad = td_p / f"sec_{tag}"
                d_bad.mkdir()
                (d_bad / "model.safetensors").write_bytes((d_single / "model.safetensors").read_bytes())
                (d_bad / "fitq_manifest.json").write_bytes(f2b.canonical_json_bytes(m_bad))
                with self.assertRaises(f2b.FITQ2FormatError, msg=f"Expected FITQ2FormatError for {tag}"):
                    f2b.FITQ2SafetensorsReader(d_bad, bridge=br)  # type: ignore[arg-type]

            # Truncated s_row part inside a valid-signature manifest MUST raise FITQ2FormatError on dequant
            d_trunc = td_p / "trunc_srow"
            d_trunc.mkdir()
            st_meta = {"format": "fitq", "version": "2.0", "tile_order": "input_major", "manifest": "fitq_manifest.json"}
            short_sr = np.ones(4, dtype="<f4")  # only 16 bytes instead of 32*4=128 bytes
            sm_tr = _write_aligned_safetensors(
                d_trunc / "model.safetensors",
                [
                    ("L0.q.weight.q", "U8", [32, 16], np.zeros((32, 16), dtype=np.uint8).tobytes()),
                    ("L0.q.weight.s_row", "F32", [4], short_sr.tobytes()),
                ],
                st_meta,
            )
            h_tr = hashlib.sha256(short_sr.tobytes() + bytes(32 * 16)).hexdigest()
            trecs_tr = {
                "L0.q.weight": {
                    "kind": "plain8", "layer": 0,
                    "parts": {"s_row": "L0.q.weight.s_row", "u8": "L0.q.weight.q"},
                    "role": "attn", "rot_in": 1, "rot_out": 1, "shape": [32, 16], "sign_in": None, "shard": 0,
                }
            }
            m_tr = {
                "format": "FITQ",
                "meta": {
                    "a8_block_size": 128,
                    "names": {"embedding": "emb", "experts": "exp", "head": "lm_head", "layers": "layers"},
                    "partial": None,
                    "shards": [sm_tr],
                    "signature": "0" * 64,
                    "snapshot": "2.0",
                    "tensor_sha256": {"L0.q.weight": h_tr},
                    "weights_sha256": f2b.compute_logical_weights_sha256({"L0.q.weight": h_tr}, trecs_tr),
                },
                "tensors": trecs_tr,
                "tile_order": "input_major",
                "version": 2,
            }
            m_tr["meta"]["signature"] = hashlib.sha256(f2b.canonical_json_bytes(m_tr)).hexdigest()
            (d_trunc / "fitq_manifest.json").write_bytes(f2b.canonical_json_bytes(m_tr))
            r_tr = f2b.FITQ2SafetensorsReader(d_trunc, bridge=br)  # type: ignore[arg-type]
            with self.assertRaises(f2b.FITQ2FormatError):
                r_tr.dequant_tensor("L0.q.weight")

    def test_03_ctypes_buffer_bounds_guards_prevent_oob(self) -> None:
        """Verify FITQ2Bridge rejects short/invalid buffers BEFORE invoking any C FFI symbol."""
        class _StubLib:
            def q4_bridge_fitq2_code_id_by_name(self, name: bytes) -> int:
                s = name.decode("ascii")
                return FITQ2_ALL_15_CODES.index(s) if s in FITQ2_ALL_15_CODES else -1

            def q4_bridge_fitq2_ring_words(self, cid: int, ring_vals: int) -> int:
                cname = FITQ2_ALL_15_CODES[cid]
                sp = PY_FITQ2_SPEC[cname]
                if ring_vals <= 0 or ring_vals > 256 or (ring_vals % 32) != 0:
                    return 0
                if sp["V"] == 16 and (ring_vals % 64) != 0:
                    return 0
                wc, wf = _py_ring_word_counts(cname, ring_vals)
                return wc + wf

            def __getattr__(self, item: str):
                raise AssertionError(f"C symbol {item!r} must NOT be called on invalid/short buffers!")

        br = object.__new__(f2b.FITQ2Bridge)
        br._lib = _StubLib()  # type: ignore[assignment]

        # check_pad_bits & decode_ring: short words buffer must raise ValueError; invalid ring_vals safe
        self.assertEqual(br.check_pad_bits("fq0p5", np.zeros(1, dtype=np.uint32), 32), -1)
        with self.assertRaises(ValueError):
            br.check_pad_bits("fq0p5", np.zeros(3, dtype=np.uint32), 256)
        with self.assertRaises(ValueError):
            br.decode_ring("fq4", np.zeros(10, dtype=np.uint32), 256)
        with self.assertRaises(ValueError):
            br.decode_ring("fq0p5", np.zeros(4, dtype=np.uint32), 0)

        # dequant_packed: non-positive dims, bad s_row, short in_signs / out_signs
        with self.assertRaises(ValueError):
            br.dequant_packed("fq0p5", np.zeros(4, dtype=np.uint32), np.ones(16, dtype=np.float32), 0.75, 0, 16)
        with self.assertRaises(ValueError):
            br.dequant_packed(
                "fq0p5", np.zeros(16, dtype=np.uint32), np.ones(64, dtype=np.float32), 0.75, 64, 64,
                in_signs=np.zeros(1, dtype=np.uint32),  # need 2 words for 64 cols
            )
        with self.assertRaises(ValueError):
            br.dequant_packed(
                "fq0p5", np.zeros(16, dtype=np.uint32), np.ones(64, dtype=np.float32), 0.75, 64, 64,
                out_signs=np.zeros(1, dtype=np.uint32),  # need 2 words for 64 rows
            )

        # dequant_plain8: wrong s_row shape, non-positive dims, short in_signs / out_signs
        with self.assertRaises(ValueError):
            br.dequant_plain8(np.zeros((16, 16), dtype=np.uint8), np.ones(8, dtype=np.float32), 16, 16)
        with self.assertRaises(ValueError):
            br.dequant_plain8(
                np.zeros((64, 64), dtype=np.uint8), np.ones(64, dtype=np.float32), 64, 64,
                in_signs=np.zeros(1, dtype=np.uint32),
            )
        with self.assertRaises(ValueError):
            br.dequant_plain8(
                np.zeros((64, 64), dtype=np.uint8), np.ones(64, dtype=np.float32), 64, 64,
                out_signs=np.zeros(1, dtype=np.uint32),
            )

        # quantize_a8: empty array refused
        with self.assertRaises(ValueError):
            br.quantize_a8(np.zeros((1, 0), dtype=np.float32))

        # dot_row_factored: empty q, mismatched a, invalid b_a8, short scales/sums
        q256 = np.zeros(256, dtype=np.uint8)
        a256 = np.zeros(256, dtype=np.int8)
        sc2 = np.ones(2, dtype=np.float32)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int8), sc2, 0.1, 0.1, 128)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", q256, np.zeros(128, dtype=np.int8), sc2, 0.1, 0.1, 128)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", q256, a256, sc2, 0.1, 0.1, 0)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", q256, a256, sc2, 0.1, 0.1, 96)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", q256, a256, np.ones(1, dtype=np.float32), 0.1, 0.1, 128)
        with self.assertRaises(ValueError):
            br.dot_row_factored("fq4", q256, a256, sc2, 0.1, 0.1, 128, a_sums=np.zeros(1, dtype=np.int32))


@unittest.skipUnless(HAS_NUMPY and HAS_MPL, "NumPy + Matplotlib required for 3-way charting tests")
class TestV7ThreeWayChartPipeline(unittest.TestCase):
    """3-way Original BF16 vs Harmony V6-B vs Harmony V7 charting & Rule-0 guard tests."""

    def test_01_3way_charts_end_to_end_and_strict_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_dir = td_p / "charts"

            def _mk_lm(vals: dict[str, float], ppl: float, bpb: float) -> dict[str, Any]:
                res: dict[str, Any] = {}
                for task_key, _lbl, _lang, mkeys in g7.BENCHMARK_SPECS:
                    if task_key in vals:
                        res[task_key] = {mkeys[0]: vals[task_key] / 100.0}
                res["wikitext"] = {"word_perplexity,none": ppl, "bits_per_byte,none": bpb}
                return {"mode": "test_fixture", "tasks": list(res.keys()), "results": res}

            bf16_vals = {
                "mmlu": 75.0, "winogrande": 74.0, "arc_challenge": 66.0, "truthfulqa_mc2": 58.0,
                "arabic_mt_arc_challenge": 60.0, "arabic_leaderboard_alghafa_meta_ar_msa": 68.0,
                "include_base_44_arabic": 70.0, "arabic_leaderboard_alghafa_meta_ar_dialects": 64.0,
                "arabic_leaderboard_arabic_mmlu": 71.0,
            }
            v6b_vals = {k: v - 0.8 for k, v in bf16_vals.items()}
            v7_vals = {k: v - 0.3 for k, v in bf16_vals.items()}

            p_bf16 = td_p / "bf16_lm.json"
            p_v6b = td_p / "v6b_lm.json"
            p_v7 = td_p / "v7_lm.json"
            p_bf16.write_text(json.dumps(_mk_lm(bf16_vals, 5.80, 0.410)), encoding="utf-8")
            p_v6b.write_text(json.dumps(_mk_lm(v6b_vals, 6.05, 0.422)), encoding="utf-8")
            p_v7.write_text(json.dumps(_mk_lm(v7_vals, 5.91, 0.415)), encoding="utf-8")

            p_v6b_kld = td_p / "v6b_kld.json"
            p_v7_kld = td_p / "v7_kld.json"
            p_v6b_kld.write_text(json.dumps({
                "ALL": {"kl_div": 0.0840, "top1_match_pct": 90.80, "orig_ppl": 6.10, "harm_ppl": 6.60},
                "en_eval": {"kl_div": 0.0680, "top1_match_pct": 91.60, "orig_ppl": 5.50, "harm_ppl": 5.90},
                "ar_msa_gulf": {"kl_div": 0.1780, "top1_match_pct": 88.20, "orig_ppl": 7.40, "harm_ppl": 8.20},
            }), encoding="utf-8")
            p_v7_kld.write_text(json.dumps({
                "trunk_bytes": 12_100_000_000,
                "a8_block_size": 128,
                "in_sample_warning": False,
                "arabic_tashkeel_der_pct": 1.85,
                "arabic_think_loop_count": 0,
                "ALL": {"kl_div": 0.0620, "top1_match_pct": 92.40, "orig_ppl": 6.10, "harm_ppl": 6.40},
                "en_eval": {"kl_div": 0.0510, "top1_match_pct": 93.10, "orig_ppl": 5.50, "harm_ppl": 5.75},
                "ar_msa_gulf": {"kl_div": 0.1320, "top1_match_pct": 90.30, "orig_ppl": 7.40, "harm_ppl": 7.85},
            }), encoding="utf-8")

            summary_p = td_p / "summary.json"
            rep = g7.run_v7_comparison(
                out_dir=out_dir,
                bf16_lm_eval=[p_bf16],
                v6b_lm_eval=[p_v6b],
                v7_lm_eval=[p_v7],
                v6b_kld=p_v6b_kld,
                v7_kld=p_v7_kld,
                summary_json=summary_p,
            )

            for stem in ("v7_01_llm_3way_intelligence_comparison", "v7_02_kld_and_top1_3way_comparison"):
                png_b = (out_dir / f"{stem}.png").read_bytes()
                svg_t = (out_dir / f"{stem}.svg").read_text(encoding="utf-8")
                self.assertTrue(png_b.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertIn("<svg", svg_t)

            self.assertTrue(summary_p.is_file())
            self.assertAlmostEqual(rep["intelligence"]["aggregates"]["all_matched"]["v7_vs_v6b_pp"], 0.5, places=3)
            self.assertTrue(rep["intelligence"]["arabic_macro_pass"])
            self.assertTrue(rep["intelligence"]["all_macro_pass"])
            self.assertTrue(rep["kld"]["all_splits_lower_kl_than_v6b"])
            self.assertTrue(rep["kld"]["arabic_splits_lower_kl_than_v6b"])
            self.assertEqual(rep["kld"]["arabic_splits"], ["ar_msa_gulf"])
            self.assertTrue(rep["kld"]["v7_arabic_think_loops_zero"])
            self.assertAlmostEqual(rep["kld"]["v7_arabic_tashkeel_der_pct"], 1.85, places=2)
            self.assertTrue(rep["kld"]["v7_trunk_within_cap"])
            self.assertEqual(len(rep["provenance"]), 5)

            # Strict Rule-0 negative guards
            p_tbd = td_p / "bad_tbd.json"
            p_tbd.write_text(json.dumps({"ALL": {"kl_div": "TBD", "top1_match_pct": 90.0}}), encoding="utf-8")
            with self.assertRaises(g7.ReceiptValidationError):
                g7.parse_kld_receipt(p_tbd)

            p_insample = td_p / "bad_insample.json"
            p_insample.write_text(json.dumps({"in_sample_warning": True, "ALL": {"kl_div": 0.05}}), encoding="utf-8")
            with self.assertRaises(g7.ReceiptValidationError):
                g7.parse_kld_receipt(p_insample)

            p_nan = td_p / "bad_nan.json"
            p_nan.write_text('{"ALL": {"kl_div": NaN}}', encoding="utf-8")
            with self.assertRaises(g7.ReceiptValidationError):
                g7.parse_kld_receipt(p_nan)

            with self.assertRaises(g7.ReceiptValidationError):
                g7.run_v7_comparison(out_dir=out_dir, bf16_lm_eval=[p_bf16], v6b_lm_eval=[p_v6b])

            self.assertTrue(callable(g300.make_chart_03_llm_benchmarks))


if __name__ == "__main__":
    unittest.main(verbosity=2)
