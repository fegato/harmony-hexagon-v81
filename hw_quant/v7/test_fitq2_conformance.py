#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/test_fitq2_conformance.py
=====================================

Clean-room 0-ULP conformance suite for Harmony V7 x FITQ 2.0.0:
  - hw_quant/v4/fitq2_ref.h
  - include/q4_format.h (additive Q4_QT_HVX_FITQ2_* & Q4_LAYOUT_HVX_FITQ2_32)
  - dsp/q4_dequant_ref.c (host reference FTQ2 dequantizer)

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
Apache-2.0 / CC-BY-4.0 (FITQ 2.0.0 FORMAT.md & check_spec_20.py).

Pure Python standard library (zero numpy/torch dependency) + C11 compiler verification:
  1. Independent pure-Python FITQ 2.0 reference decoder across all 15 unified trellis
     codes (fq0p5..fq6), planar fine unpacking (f_bits 0..4), short packedrow rings,
     and pinned 0-ULP SHA-256 parity with Morrowmake/fitq@v2.0.0 check_spec_20.py
     across all 19 deterministic golden vectors (15 full tiles + 4 short rings).
  2. All-zero invariant, pad-bit & V=16 width refusals, unknown & legacy FITQ 1.0
     (t2..t6) refusals, signed-i8 factored-centre dot equivalence (+ dropped-centre
     RED control), normative block-128 dynamic A8 ties-to-even + 1e-8 zero floor,
     and Harmony HVX-lockstep TILE32 round-trip parity across fq1p5..fq6 (and all 15).
  3. Normative float-free weights_sha256 test vector from FORMAT.md §1.2:
     a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57.
  4. Compiles & runs hw_quant/v7/test_fitq2_conformance.c (-std=c11 -O2 -Wall -Wextra
     -Werror), both standalone and linked with dsp/q4_dequant_ref.c + dsp/q4_iq_tables.c,
     plus planted 1-bit fault RED control (--plant-fault MUST fail loudly!).

Usage:
  python3 -B -m unittest hw_quant/v7/test_fitq2_conformance.py
  python3 -B hw_quant/v7/test_fitq2_conformance.py
  python3 -B hw_quant/v7/test_fitq2_conformance.py --plant-fault
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
FITQ2_HDR = REPO_ROOT / "hw_quant" / "v4" / "fitq2_ref.h"
C11_TEST_SRC = REPO_ROOT / "hw_quant" / "v7" / "test_fitq2_conformance.c"

# Frozen FITQ 2.0 hash multipliers (FORMAT.md §2)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

# Unified 15-code FITQ 2.0 ladder:
# (name, code_id, mode_id, V, L, kS_c, f_bits, sc, delta, W, q_max, centre, unit_u32)
CODES_15: Tuple[Tuple[str, int, int, int, int, int, int, int, int, int, int, float, int], ...] = (
    ("fq0p5",   0, 19, 16, 32,  8, 0, 1, 0,  4,   3,   1.5, 0x3F40BFF2),
    ("fq0p75",  1, 17, 16, 32, 12, 0, 1, 0,  6,   2,   1.0, 0x3FA43882),
    ("fq1",     2, 16,  8, 32,  8, 0, 1, 0,  8,  15,   7.5, 0x3E56958A),
    ("fq1p25",  3,  1,  8, 32, 10, 0, 1, 0, 10,  30,  15.0, 0x3E18AD25),
    ("fq1p5",   4,  1,  8, 32, 12, 0, 1, 0, 12,  30,  15.0, 0x3E19EED5),
    ("fq1p75",  5,  1,  4, 32,  7, 0, 1, 0, 14,  30,  15.0, 0x3E24ED9B),
    ("fq2",     6,  2,  4, 32,  8, 0, 1, 0, 16,  45,  22.5, 0x3E004030),
    ("fq2p5",   7,  2,  4, 32, 10, 0, 1, 0, 20,  45,  22.5, 0x3E05617A),
    ("fq3",     8,  1,  4, 32,  8, 1, 1, 8, 24,  38,  19.0, 0x3E18A01C),
    ("fq3p5",   9,  1,  4, 24,  6, 2, 1, 4, 28,  42,  21.0, 0x3E14F4B8),
    ("fq4",    10,  2,  4, 32,  8, 2, 1, 4, 32,  57,  28.5, 0x3DF62ACF),
    ("fq4p5",  11,  2,  4, 32, 10, 2, 1, 4, 36,  57,  28.5, 0x3DFCE181),
    ("fq5",    12,  2,  4, 32,  8, 3, 4, 7, 40, 229, 114.5, 0x3D073D59),
    ("fq5p5",  13,  2,  4, 24,  6, 4, 3, 4, 44, 195,  97.5, 0x3D1DDC2B),
    ("fq6",    14,  3,  4, 32,  8, 4, 3, 4, 48, 240, 120.0, 0x3D116618),
)
CODE_BY_NAME = {row[0]: row for row in CODES_15}

# Pinned 0-ULP SHA-256 digests from Morrowmake/fitq@v2.0.0 check_spec_20.py
GOLDEN_VECTORS: Tuple[Tuple[str, int, str, str], ...] = (
    ("fq0p5",  256, "3429ee2871be9cf87cdd1c86f3bf12aa5a5a8933e323b4ea5754c44c044dfb92",
                    "db92132b017a229577b1e86c84df546eb00bdfa33c28afc78595553c8c6776a9"),
    ("fq0p75", 256, "d97f0acf9dcd636e22eb5553d94a9aa2ce1f0b2023a17e0346d8e122a236d624",
                    "3742292957419f19d8c1ae6e2e85f55d576effa08b92049db6a93f4dad9714f2"),
    ("fq1",    256, "f58d5cefb38d2e882c843b8f4ea21bcc358c6765b84bca8da6fae498e023360d",
                    "cafe50c694ed70a8848967f88886984f409fe7706777c40549810313afa695cf"),
    ("fq1p25", 256, "e9d1f5d10a68711ce0cb6c231580ef56aed203aea301e244e657fc2ed954f23f",
                    "bf0f9d2fbd02d2b68c835840e3fa89920ee21cc88967ad95d679e6971c7113d0"),
    ("fq1p5",  256, "ac68a90634368983c8dd08d9459e71377a12a6ee95f1bb81f3addd0a9108731b",
                    "a9456a42e072707f9b44d0b0da685593781ebaced0c9962da779d0a5437b6fe0"),
    ("fq1p75", 256, "0c83bae2730eed22f59ef54458fbdeb629446e25dd3ac84178da4b7712319ed8",
                    "f31df6f827422d9e9b9085458d760f702ed85c3afbd1d19f6e7a5345dd3ee942"),
    ("fq2",    256, "7049d735be08f3ce2208a3d3211076409f632a75b0a5a1c4f35c6db107648483",
                    "fa844e8900a9e4ab643fd2846923ae66c083c53a67eb9b810a73bf65f868e101"),
    ("fq2p5",  256, "d2317eb2897cf5b9af89a75592897b45fdb4dd0eeff9dec43d2f528ad1418c75",
                    "3c99eac242710b15eb70c1b53816e3458feb483ab1687b8b67654de29e9037a0"),
    ("fq3",    256, "0058c66473e856b9d54c8195dc0c931c81fb22f7cfaf1d38761be0f9563d1f4c",
                    "bfdd43dd445201fdc056ebebb2de3590f55fda81b882e9f4dbc6613c02f66653"),
    ("fq3p5",  256, "798bdbc502329de4ac41e9bacbeffd9691695d90c3565417fa54915e96e81f2e",
                    "55845df8613888b0b435763cea232e78c16a1d47d7c2ba0af2ab310999326bb1"),
    ("fq4",    256, "cba908ecff26861cc2b2bdedc98641d49cd94ed4879a0f7d15ae75f2b3d2a719",
                    "ea2c76224546de5b09e9579ce3c7f94f2f04ff542be4bee9a2c6930cd58b614d"),
    ("fq4p5",  256, "74adc82d45f07c60c9f1e33ac646e7d6e338b65bce0f21c4077f7a27842804e7",
                    "9a393ddc4079338fddcb0f92315c09ba3c6c562fc237f9e19140a1d87254caaa"),
    ("fq5",    256, "0ba037af22e7e1025fd4af23c4683e46b8f0ed85ed41b0f8660612ff1e731531",
                    "159d5734e96efa6e9e92d3a58b27653237d4a9fd012d05501cedaf12fc7b1ac7"),
    ("fq5p5",  256, "892e16325c5761d9eb48133cd98d20a2f93f232084a06d7a9d749004bcd7b5b9",
                    "43e36da55f217e9122c2eaa5d749fc68f4a165cf1ff64acc033e8efbcac44389"),
    ("fq6",    256, "380201c357e5f8a0742edc7ec8ba8c4578319f4aaeea068b0f0fdaf5901e57b2",
                    "cec9ca152fcd8fcb7ba9c4471348e09f6c4cb616f94a66edb7f412990d02a232"),
    ("fq0p5",   64, "6f6e39c58139fb66d2374fb37f4b732f423dbe9e19f4aeb404494c4409065ff9",
                    "2a351ce1686c53b1c2698698ee49ff9fca8fe96c96bcc1720a3bf27393da3984"),
    ("fq0p75", 192, "44c68b1d8cd41f1409eec85ea46790b77e29981dd08e1b97cc035f883e8da16c",
                    "c881691608d590bab71c8fab20ea6b8f41bfec33f443d4a56ea1ec347815a157"),
    ("fq1",    160, "2fb0bd800db4ff216d639ca9058fae43e4e0f7e21d44414fb47e3c29cbdae29c",
                    "19e224ff303f92c959100f836107a535619be387c0e2b3febeee62bca559dddb"),
    ("fq5p5",  128, "f367341652c530b82572198630069d21bce4b85b72ecce73c287349c3d2fc0fa",
                    "a7219cb21457c301dc7454b0b02c746dd4d0b7c27324967a1cd25a9381eb35bf"),
)

GOLDEN_A8_SHA256 = "960d07e7d9fd5b8eb5143b2dfc6fec6607c00c68bd3a5463123d8d2d3753b1c4"
GOLDEN_A8_S0_U32 = 0x3F800000
GOLDEN_A8_S1_U32 = 0x2EAD26C5
NORMATIVE_WEIGHTS_SHA256 = "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"


def _f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def ring_word_counts(code_name: str, n_steps: int) -> Tuple[int, int]:
    _, _, _, _, _, kS_c, f_bits, *_ = CODE_BY_NAME[code_name]
    wc = (n_steps * kS_c + 31) // 32
    if f_bits == 0:
        wf = 0
    elif f_bits == 1:
        wf = (n_steps + 7) // 8
    elif f_bits == 2:
        wf = n_steps // 4
    elif f_bits == 3:
        wf = (3 * n_steps + 7) // 8
    else:
        wf = n_steps // 2
    return wc, wf


def deterministic_words(code_name: str, ring_vals: int) -> List[int]:
    _, _, _, V, _, kS_c, f_bits, *_ = CODE_BY_NAME[code_name]
    n_steps = ring_vals // V
    wc, wf = ring_word_counts(code_name, n_steps)
    words: List[int] = []
    for i in range(wc + wf):
        h = hashlib.sha256(f"fitq20-golden:{code_name}:{ring_vals}:{i}".encode("ascii")).digest()
        words.append(int.from_bytes(h[:4], "little"))
    cpad = 32 * wc - n_steps * kS_c
    if cpad > 0:
        words[wc - 1] &= (~((1 << cpad) - 1)) & 0xFFFFFFFF
    if f_bits == 1 and (n_steps % 8) == 4:
        words[wc + wf - 1] &= 0x0F0F0F0F
    elif f_bits == 3 and (n_steps % 8) == 4:
        words[wc + wf - 2] &= 0x3F3F3F3F
        words[wc + wf - 1] &= 0x3F3F3F3F
    return words


def check_pad_bits_py(code_name: str, words: List[int], ring_vals: int) -> int:
    if code_name not in CODE_BY_NAME:
        return -4
    _, _, _, V, L, kS_c, f_bits, *_ = CODE_BY_NAME[code_name]
    if ring_vals <= 0 or ring_vals > 256 or (ring_vals % 32) != 0:
        return -1
    if V == 16 and (ring_vals % 64) != 0:
        return -1
    n_steps = ring_vals // V
    if (n_steps % 4) != 0 or n_steps * kS_c < L:
        return -1
    wc, wf = ring_word_counts(code_name, n_steps)
    cpad = 32 * wc - n_steps * kS_c
    if cpad > 0 and (words[wc - 1] & ((1 << cpad) - 1)) != 0:
        return -2
    if f_bits == 1 and (n_steps % 8) == 4 and (words[wc + wf - 1] & 0xF0F0F0F0) != 0:
        return -3
    if f_bits == 3 and (n_steps % 8) == 4 and ((words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0C0C0) != 0:
        return -3
    return 0


def decode_ring_py(code_name: str, words: List[int], ring_vals: int) -> List[int]:
    err = check_pad_bits_py(code_name, words, ring_vals)
    if err != 0:
        raise ValueError(f"pad/width check failed for {code_name}/{ring_vals}: err={err}")
    _, _, mode_id, V, L, kS_c, f_bits, sc, delta, *_ = CODE_BY_NAME[code_name]
    n_steps = ring_vals // V
    wc, wf = ring_word_counts(code_name, n_steps)
    B = n_steps * kS_c

    fw = [0] * n_steps
    if f_bits > 0:
        pw = words[wc : wc + wf]
        if f_bits == 1:
            ng, rem = divmod(n_steps, 8)
            for g in range(ng):
                u = pw[g]
                for s in range(8):
                    fw[8 * g + s] = (u >> s) & 0x01010101
            if rem == 4:
                u = pw[ng]
                for s in range(4):
                    fw[8 * ng + s] = (u >> s) & 0x01010101
        elif f_bits == 2:
            for g in range(n_steps // 4):
                u = pw[g]
                for s in range(4):
                    fw[4 * g + s] = (u >> (2 * s)) & 0x03030303
        elif f_bits == 3:
            ng, rem = divmod(n_steps, 8)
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
            if rem == 4:
                u0, u1 = pw[3 * ng], pw[3 * ng + 1]
                fw[8 * ng + 0] = u0 & 0x07070707
                fw[8 * ng + 1] = (u0 >> 3) & 0x07070707
                fw[8 * ng + 2] = u1 & 0x07070707
                fw[8 * ng + 3] = (u1 >> 3) & 0x07070707
        elif f_bits == 4:
            for g in range(n_steps // 2):
                u = pw[g]
                fw[2 * g + 0] = u & 0x0F0F0F0F
                fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0F

    out_q = [0] * ring_vals
    nq = V // 4
    for t in range(n_steps):
        end_bit = (t + 1) * kS_c
        st = 0
        for i in range(L):
            pos = (end_bit - L + i) % B
            bit = (words[pos >> 5] >> (31 - (pos & 31))) & 1
            st = ((st << 1) | bit) & 0xFFFFFFFF
        ph = t & 3
        A = (st * K0[ph]) & 0xFFFFFFFF
        Bw = (st * K1[ph]) & 0xFFFFFFFF
        for q_idx in range(nq):
            if mode_id == 1:
                X = A if q_idx == 0 else Bw
                cw = (X - 15 * ((X >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
            elif mode_id == 2:
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (Bw & 0x0F0F0F0F)) & 0xFFFFFFFF
            elif mode_id == 3:
                cw = ((A - 15 * ((A >> 4) & 0x0F0F0F0F)) + (Bw - 15 * ((Bw >> 4) & 0x0F0F0F0F))) & 0xFFFFFFFF
            elif mode_id == 16:
                cw = (A & 0x0F0F0F0F) if q_idx == 0 else ((A >> 4) & 0x0F0F0F0F)
            elif mode_id == 17:
                S = (A - ((A >> 1) & 0x55555555)) & 0xFFFFFFFF
                cw = (S >> (2 * q_idx)) & 0x03030303
            elif mode_id == 19:
                cw = (A >> (2 * q_idx)) & 0x03030303
            else:
                raise ValueError(f"unknown mode_id={mode_id}")
            for e in range(4):
                v = 4 * q_idx + e
                cv = (cw >> (8 * e)) & 0xFF
                fv = ((fw[t] >> (8 * v)) & 0xFF) if (f_bits > 0 and v < 4) else 0
                out_q[t * V + v] = (sc * cv + delta * fv) & 0xFF
    return out_q


def quantize_a8_block128_py(x_f32: List[float]) -> Tuple[List[int], List[int]]:
    assert len(x_f32) % 128 == 0
    a_out: List[int] = []
    s_u32: List[int] = []
    floor_f32 = _f32(1e-8)
    f127 = _f32(127.0)
    for b0 in range(0, len(x_f32), 128):
        blk = [_f32(v) for v in x_f32[b0 : b0 + 128]]
        amax = max(max(abs(v) for v in blk), floor_f32)
        s_inv = _f32(f127 / amax)
        scale = _f32(amax / f127)
        s_u32.append(_f32_to_u32(scale))
        for v in blk:
            r = round(_f32(v * s_inv))  # Python round() is IEEE-754 ties-to-even!
            r = max(-127, min(127, int(r)))
            a_out.append(r)
    return a_out, s_u32


def logical_weights_sha256_v2(tensor_sha256: Dict[str, str], tensors: Dict[str, dict]) -> str:
    """Normative float-free FITQ 2.0 weights_sha256 algorithm (FORMAT.md §1.2)."""
    logical_tensors: Dict[str, dict] = {}
    for name, rec in tensors.items():
        clean = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        if "unit" in clean and isinstance(clean["unit"], (int, float)):
            clean["unit"] = struct.pack(">f", float(clean["unit"])).hex()
        logical_tensors[name] = clean
    payload = {"tensor_sha256": tensor_sha256, "tensors": logical_tensors}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _find_c11_compiler() -> Optional[str]:
    for cand in (os.environ.get("CC"), "clang", "cc", "gcc"):
        if cand:
            found = shutil.which(cand)
            if found:
                return found
    return None


class TestFitq2Conformance(unittest.TestCase):
    def test_01_header_attribution_and_spdx(self) -> None:
        txt = FITQ2_HDR.read_text(encoding="utf-8")
        self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:256])
        self.assertIn("Morrowmake", txt)
        self.assertIn("https://github.com/Morrowmake/fitq", txt)
        self.assertIn("CC-BY-4.0", txt)
        self.assertNotIn("\r\n", txt)

    def test_02_python_19_golden_vectors_0ulp_and_signed_i8(self) -> None:
        sr = _f32(0.1375)
        for cname, rvals, want_q_sha, want_w_sha in GOLDEN_VECTORS:
            words = deterministic_words(cname, rvals)
            self.assertEqual(check_pad_bits_py(cname, words, rvals), 0, f"{cname}/{rvals} pad")
            q = decode_ring_py(cname, words, rvals)
            self.assertEqual(len(q), rvals)
            q_sha = hashlib.sha256(bytes(q)).hexdigest()
            self.assertEqual(q_sha, want_q_sha, f"{cname}/{rvals} q_sha256 mismatch")

            _, _, _, _, _, _, _, _, _, _, q_max, centre, unit_u32 = CODE_BY_NAME[cname]
            u = _u32_to_f32(unit_u32)
            w_bytes = bytearray()
            for qv in q:
                self.assertLessEqual(qv, q_max)
                wf = _f32(_f32(_f32(float(qv) - centre) * u) * sr)
                w_bytes.extend(struct.pack("<f", wf))
            w_sha = hashlib.sha256(bytes(w_bytes)).hexdigest()
            self.assertEqual(w_sha, want_w_sha, f"{cname}/{rvals} w_sha256 0-ULP mismatch")

            # Signed-i8 factored-centre dot equivalence
            needs_xor = centre >= 64.0
            dot_u = 0
            dot_s = 0
            sum_a = 0
            for i, qv in enumerate(q):
                av = ((i * 7 - 31) % 61)
                if av >= 31:
                    av -= 61
                if av == 0:
                    av = 1
                sum_a += av
                dot_u += qv * av
                qs = ((qv ^ 0x80) - 256 if (qv ^ 0x80) >= 128 else (qv ^ 0x80)) if needs_xor else qv
                dot_s += qs * av
            exact_u = float(dot_u) - centre * float(sum_a)
            exact_s = float(dot_s) - (centre - (128.0 if needs_xor else 0.0)) * float(sum_a)
            self.assertAlmostEqual(exact_u, exact_s, delta=1e-9, msg=f"{cname} signed-i8 dot")

    def test_03_all_zero_pad_refusals_and_legacy_rejection(self) -> None:
        for row in CODES_15:
            cname, _, _, _, _, _, _, _, _, W, *_ = row
            q = decode_ring_py(cname, [0] * W, 256)
            self.assertEqual(q, [0] * 256, f"{cname} all-zero invariant")

        for legacy in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6", "fq7", ""):
            self.assertEqual(check_pad_bits_py(legacy, [0] * 16, 256), -4)

        self.assertEqual(check_pad_bits_py("fq0p5", [0] * 4, 32), -1)
        self.assertEqual(check_pad_bits_py("fq0p5", [0] * 4, 96), -1)
        self.assertEqual(check_pad_bits_py("fq5", [0] * 24, 112), -1)
        b8 = [0] * 8
        b8[7] = 1
        self.assertEqual(check_pad_bits_py("fq2p5", b8, 96), -2)
        b6 = [0] * 6
        b6[5] = 1
        self.assertEqual(check_pad_bits_py("fq1p75", b6, 96), -2)

    def test_04_block128_a8_ties_and_zero_floor(self) -> None:
        x_a8 = [0.0] * 256
        x_a8[0], x_a8[1], x_a8[2], x_a8[3] = 127.0, 0.5, 1.5, 2.5
        x_a8[4], x_a8[5], x_a8[6], x_a8[7] = -0.5, -1.5, -2.5, -127.0
        for i in range(8, 128):
            x_a8[i] = _f32(math.sin(i * 1.3) * 37.25)
        a_out, s_u32 = quantize_a8_block128_py(x_a8)
        self.assertEqual(a_out[:8], [127, 0, 2, 2, 0, -2, -2, -127])
        a_bytes = bytes(v & 0xFF for v in a_out)
        self.assertEqual(hashlib.sha256(a_bytes).hexdigest(), GOLDEN_A8_SHA256)
        self.assertEqual(s_u32, [GOLDEN_A8_S0_U32, GOLDEN_A8_S1_U32])

    def test_05_normative_float_free_weights_sha256_vector(self) -> None:
        u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
        tsha = {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        }
        tens_single = {
            "L0.in.q": {
                "block": 16, "kind": "signs", "layer": 0, "n": 16,
                "parts": {"bits": "L0.in.q.signs"}, "role": "signs",
                "shape": [16], "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5", "effort": "1x", "kind": "packed", "layer": 0,
                "parts": {
                    "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                    "streams": "model.layers.0.self_attn.q_proj.weight.streams",
                },
                "role": "attn", "rot_in": 16, "rot_out": 1, "shape": [16, 16],
                "sign_in": "L0.in.q", "tile_order": "input_major",
                "unit": u_f32, "shard": 0,
            },
        }
        tens_sharded = json.loads(json.dumps(tens_single))
        tens_sharded["model.layers.0.self_attn.q_proj.weight"]["shard"] = 1
        d1 = logical_weights_sha256_v2(tsha, tens_single)
        d2 = logical_weights_sha256_v2(tsha, tens_sharded)
        self.assertEqual(d1, NORMATIVE_WEIGHTS_SHA256)
        self.assertEqual(d2, NORMATIVE_WEIGHTS_SHA256)

    def test_06_c11_conformance_binary_and_plant_fault_red(self) -> None:
        cc = _find_c11_compiler()
        if cc is None:
            self.skipTest("No C11 compiler (clang/cc/gcc) found on PATH")
        with tempfile.TemporaryDirectory() as td:
            exe_std = Path(td) / ("test_fitq2_std.exe" if os.name == "nt" else "test_fitq2_std")
            exe_dq = Path(td) / ("test_fitq2_dq.exe" if os.name == "nt" else "test_fitq2_dq")
            # 1. Standalone C11 header conformance (-std=c11 -O2 -Wall -Wextra -Werror)
            cmd_std = [
                cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{REPO_ROOT / 'include'}",
                f"-I{REPO_ROOT / 'hw_quant' / 'v4'}",
                str(C11_TEST_SRC), "-lm", "-o", str(exe_std),
            ]
            c_res = subprocess.run(cmd_std, capture_output=True, text=True)
            self.assertEqual(c_res.returncode, 0, f"C11 standalone compile failed:\n{c_res.stderr}")

            r_ok = subprocess.run([str(exe_std)], capture_output=True, text=True)
            self.assertEqual(r_ok.returncode, 0, f"C11 standalone failed:\n{r_ok.stdout}\n{r_ok.stderr}")
            self.assertIn("0 failed", r_ok.stdout)

            # 2. Planted 1-bit fault RED control MUST fail loudly!
            r_red = subprocess.run([str(exe_std), "--plant-fault"], capture_output=True, text=True)
            self.assertNotEqual(r_red.returncode, 0, "Planted 1-bit fault MUST fail loudly!")
            self.assertIn("MISMATCH fq5p5/256", r_red.stderr)

            # 3. Linked with dsp/q4_dequant_ref.c + dsp/q4_iq_tables.c (full FTQ2 host-ref parity)
            cmd_dq = [
                cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function",
                "-DQ4_TEST_LINK_DEQUANT_REF",
                f"-I{REPO_ROOT / 'include'}",
                f"-I{REPO_ROOT / 'dsp'}",
                f"-I{REPO_ROOT / 'hw_quant' / 'v4'}",
                str(C11_TEST_SRC),
                str(REPO_ROOT / "dsp" / "q4_dequant_ref.c"),
                str(REPO_ROOT / "dsp" / "q4_iq_tables.c"),
                "-lm", "-o", str(exe_dq),
            ]
            c_dq = subprocess.run(cmd_dq, capture_output=True, text=True)
            self.assertEqual(c_dq.returncode, 0, f"C11 linked dequant_ref compile failed:\n{c_dq.stderr}")

            r_dq = subprocess.run([str(exe_dq)], capture_output=True, text=True)
            self.assertEqual(r_dq.returncode, 0, f"C11 linked dequant_ref failed:\n{r_dq.stdout}\n{r_dq.stderr}")
            self.assertIn("0 failed", r_dq.stdout)


def _run_plant_fault_cli() -> int:
    # Flip 1 bit in fq5p5 word 0 and assert Python verifier catches it loudly (exits 1)
    cname, rvals, want_q_sha, _ = GOLDEN_VECTORS[13]
    words = deterministic_words(cname, rvals)
    words[0] ^= 1
    q = decode_ring_py(cname, words, rvals)
    got_sha = hashlib.sha256(bytes(q)).hexdigest()
    if got_sha != want_q_sha:
        print(f"FITQ 2.0 PLANTED-FAULT DETECTED (expected RED): {cname}/{rvals} got={got_sha} want={want_q_sha}",
              file=sys.stderr)
        return 1
    print("ERROR: planted fault was NOT detected!", file=sys.stderr)
    return 0


if __name__ == "__main__":
    if "--plant-fault" in sys.argv:
        sys.exit(_run_plant_fault_cli())
    unittest.main()
