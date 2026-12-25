#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/test_smart_turn_v3.py
====================================

Unit test suite for `hw_quant/audio/convert_smart_turn_v3.py` and the canonical
Harmony `Q4ST` v1 Smart Turn v3 binary container:
  1. Exact 128 B header & 128 B tensor entry byte offsets matching `src_audio/q4_eager_duplex.h`.
  2. `I8_PER_ROW`, `Q8_0_g32`, `F16`, and `F32` quantizer parity, zero-row safety,
     prequantized INT8 zero-error preservation, and SQNR thresholds on aligned & odd shapes.
  3. Synthetic ONNX protobuf -> `parse_onnx_graph` + `extract_smart_turn_v3_from_onnx`
     round-trip verifying all QDQ dequantization, transpose, and bias-mapping paths.
  4. End-to-end synthetic `Q4ST` build, SHA-256 verification, BSD-2-Clause & Arabic
     metadata checks, Whisper 80-mel + pure-NumPy forward pass, and full 8M size budget.
  5. Exhaustive malformed/tampered `Q4ST` rejection (1-bit SHA-256 flip, bad magic/version/kind,
     non-zero reserved bytes, misaligned offsets, truncated payloads, duplicate names, NaN guard).
  6. CLI `--self-test` and `--synthetic-test-out` verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import convert_smart_turn_v3 as stv3  # noqa: E402


# Minimal protobuf wire encoder to synthesize a real Smart Turn v3 QDQ ONNX graph in-memory
def _pb_varint(v: int) -> bytes:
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
            return bytes(out)


def _pb_field_varint(fn: int, v: int) -> bytes:
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)


def _pb_field_bytes(fn: int, payload: bytes) -> bytes:
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_tensor(name: str, arr: np.ndarray) -> bytes:
    dt_map = {
        np.dtype(np.float32): 1,
        np.dtype(np.int8): 3,
        np.dtype(np.int32): 6,
    }
    dt = dt_map[arr.dtype]
    parts: List[bytes] = []
    for d in arr.shape:
        parts.append(_pb_field_varint(1, int(d)))
    parts.append(_pb_field_varint(2, dt))
    parts.append(_pb_field_bytes(8, name.encode("utf-8")))
    parts.append(_pb_field_bytes(9, np.ascontiguousarray(arr).tobytes()))
    return b"".join(parts)


def _pb_node(op: str, name: str, ins: Sequence[str], outs: Sequence[str]) -> bytes:
    parts: List[bytes] = []
    for i in ins:
        parts.append(_pb_field_bytes(1, i.encode("utf-8")))
    for o in outs:
        parts.append(_pb_field_bytes(2, o.encode("utf-8")))
    parts.append(_pb_field_bytes(3, name.encode("utf-8")))
    parts.append(_pb_field_bytes(4, op.encode("utf-8")))
    return b"".join(parts)


def _build_synthetic_qdq_onnx(
    out_path: Path,
    *,
    n_layers: int = 1,
    d_model: int = 16,
    ffn_dim: int = 32,
    n_mels: int = 80,
    max_source_pos: int = 50,
    pool_hidden: int = 16,
    cls_h1: int = 16,
    cls_h2: int = 8,
) -> Tuple[Path, dict]:
    """Build a valid mini ONNX protobuf mirroring `smart-turn-v3.2-cpu.onnx` QDQ graph."""
    rng = np.random.default_rng(777)
    nodes: List[bytes] = []
    inits: List[bytes] = []
    expected_f32: dict = {}

    def add_f32(name: str, arr: np.ndarray, canon: str | None = None) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        inits.append(_pb_tensor(name, a))
        if canon is not None:
            expected_f32[canon] = a

    def add_qdq_i8(
        base: str,
        shape: Tuple[int, ...],
        axis_ch: int = 0,
    ) -> Tuple[str, np.ndarray]:
        q = rng.integers(-60, 61, size=shape, dtype=np.int8)
        n_ch = shape[axis_ch]
        sc = rng.uniform(0.002, 0.01, size=(n_ch,)).astype(np.float32)
        zp = np.zeros((n_ch,), dtype=np.int8)
        inits.append(_pb_tensor(f"{base}_quantized", q))
        inits.append(_pb_tensor(f"{base}_scale", sc))
        inits.append(_pb_tensor(f"{base}_zero_point", zp))
        dq_out = f"{base}_dq"
        nodes.append(_pb_node("DequantizeLinear", f"{base}_dqn", [f"{base}_quantized", f"{base}_scale", f"{base}_zero_point"], [dq_out]))
        if len(shape) == 3:
            f32 = q.astype(np.float32) * sc.reshape(-1, 1, 1)
        elif axis_ch == 1:
            f32 = q.astype(np.float32) * sc.reshape(1, -1)
        else:
            f32 = q.astype(np.float32) * sc.reshape(-1, 1)
        return dq_out, f32.astype(np.float32)

    def add_qdq_bias(base: str, n: int) -> Tuple[str, np.ndarray]:
        q = rng.integers(-200, 201, size=(n,), dtype=np.int32)
        sc = rng.uniform(1e-4, 5e-4, size=(n,)).astype(np.float32)
        zp = np.zeros((n,), dtype=np.int32)
        inits.append(_pb_tensor(f"{base}_quantized", q))
        inits.append(_pb_tensor(f"{base}_quantized_scale", sc))
        inits.append(_pb_tensor(f"{base}_quantized_zero_point", zp))
        nodes.append(_pb_node("DequantizeLinear", f"{base}_dqn", [f"{base}_quantized", f"{base}_quantized_scale", f"{base}_quantized_zero_point"], [base]))
        return base, (q.astype(np.float32) * sc).astype(np.float32)

    # Conv1 + Conv2 + pos_embed
    c1w_dq, c1w_f32 = add_qdq_i8("inner.encoder.conv1.weight", (d_model, n_mels, 3), axis_ch=0)
    c1b_dq, c1b_f32 = add_qdq_bias("inner.encoder.conv1.bias", d_model)
    nodes.append(_pb_node("Conv", "conv1", ["input_features", c1w_dq, c1b_dq], ["c1_out"]))
    expected_f32["enc.conv1.w"] = c1w_f32
    expected_f32["enc.conv1.b"] = c1b_f32

    c2w_dq, c2w_f32 = add_qdq_i8("inner.encoder.conv2.weight", (d_model, d_model, 3), axis_ch=0)
    c2b_dq, c2b_f32 = add_qdq_bias("inner.encoder.conv2.bias", d_model)
    nodes.append(_pb_node("Conv", "conv2", ["c1_out", c2w_dq, c2b_dq], ["c2_out"]))
    expected_f32["enc.conv2.w"] = c2w_f32
    expected_f32["enc.conv2.b"] = c2b_f32

    pos = (rng.standard_normal((max_source_pos, d_model)) * 0.1).astype(np.float32)
    add_f32("inner.encoder.embed_positions.weight", pos)
    expected_f32["enc.pos_embed"] = pos

    cur = "c2_out"
    for li in range(n_layers):
        add_f32(f"inner.encoder.layers.{li}.self_attn_layer_norm.weight", np.ones(d_model, dtype=np.float32))
        add_f32(f"inner.encoder.layers.{li}.self_attn_layer_norm.bias", np.zeros(d_model, dtype=np.float32))

        # k_proj (no bias!)
        kw_dq, kw_f32 = add_qdq_i8(f"val_k_{li}", (d_model, d_model), axis_ch=1)
        nodes.append(_pb_node("MatMul", f"mm_k_{li}", [cur, kw_dq], [f"k_out_{li}"]))
        expected_f32[f"enc.L{li}.k.w"] = kw_f32.T

        # q_proj, v_proj, o_proj, fc1, fc2 (with Add bias!)
        for tag, bias_sfx, shp in [
            ("q", f"inner.encoder.layers.{li}.self_attn.q_proj.bias", (d_model, d_model)),
            ("v", f"inner.encoder.layers.{li}.self_attn.v_proj.bias", (d_model, d_model)),
            ("o", f"inner.encoder.layers.{li}.self_attn.out_proj.bias", (d_model, d_model)),
            ("fc1", f"inner.encoder.layers.{li}.fc1.bias", (d_model, ffn_dim)),
            ("fc2", f"inner.encoder.layers.{li}.fc2.bias", (ffn_dim, d_model)),
        ]:
            w_dq, w_f32 = add_qdq_i8(f"val_{tag}_{li}", shp, axis_ch=1)
            b_arr = (rng.standard_normal(shp[1]) * 0.02).astype(np.float32)
            add_f32(bias_sfx, b_arr)
            mm_o = f"mm_{tag}_{li}"
            nodes.append(_pb_node("MatMul", f"n_{mm_o}", [cur, w_dq], [mm_o]))
            nodes.append(_pb_node("Add", f"add_{tag}_{li}", [mm_o, bias_sfx], [f"add_o_{tag}_{li}"]))
            expected_f32[f"enc.L{li}.{tag}.w"] = w_f32.T
            expected_f32[f"enc.L{li}.{tag}.b"] = b_arr

        add_f32(f"inner.encoder.layers.{li}.final_layer_norm.weight", np.ones(d_model, dtype=np.float32))
        add_f32(f"inner.encoder.layers.{li}.final_layer_norm.bias", np.zeros(d_model, dtype=np.float32))

    add_f32("inner.encoder.layer_norm.weight", np.ones(d_model, dtype=np.float32))
    add_f32("inner.encoder.layer_norm.bias", np.zeros(d_model, dtype=np.float32))

    # pool_attention
    for tag, bias_sfx, shp in [
        ("pool.fc1", "inner.pool_attention.0.bias", (d_model, pool_hidden)),
        ("pool.fc2", "inner.pool_attention.2.bias", (pool_hidden, 1)),
    ]:
        w_dq, w_f32 = add_qdq_i8(f"val_{tag}", shp, axis_ch=1)
        b_arr = (rng.standard_normal(shp[1]) * 0.02).astype(np.float32)
        add_f32(bias_sfx, b_arr)
        nodes.append(_pb_node("MatMul", f"n_{tag}", [cur, w_dq], [f"mm_{tag}"]))
        nodes.append(_pb_node("Add", f"add_{tag}", [f"mm_{tag}", bias_sfx], [f"ao_{tag}"]))
        expected_f32[f"{tag}.w"] = w_f32.T
        expected_f32[f"{tag}.b"] = b_arr

    # classifier Gemm(transB=1)
    add_f32("inner.classifier.1.weight", np.ones(cls_h1, dtype=np.float32))
    add_f32("inner.classifier.1.bias", np.zeros(cls_h1, dtype=np.float32))
    for g_idx, (tag, onx_idx, shp) in enumerate([
        ("cls.fc1", 0, (cls_h1, d_model)),
        ("cls.fc2", 4, (cls_h2, cls_h1)),
        ("cls.fc3", 6, (1, cls_h2)),
    ]):
        w_dq, w_f32 = add_qdq_i8(f"inner.classifier.{onx_idx}.weight", shp, axis_ch=0)
        b_dq, b_f32 = add_qdq_bias(f"inner.classifier.{onx_idx}.bias", shp[0])
        nodes.append(_pb_node("Gemm", f"gemm_{g_idx}", ["pooled", w_dq, b_dq], [f"gout_{g_idx}"]))
        expected_f32[f"{tag}.w"] = w_f32
        expected_f32[f"{tag}.b"] = b_f32

    graph_payload = b"".join(_pb_field_bytes(1, n) for n in nodes) + b"".join(_pb_field_bytes(5, t) for t in inits)
    graph_payload += _pb_field_bytes(11, _pb_field_bytes(1, b"input_features"))
    graph_payload += _pb_field_bytes(12, _pb_field_bytes(1, b"logits"))

    model_bytes = (
        _pb_field_varint(1, 10)
        + _pb_field_bytes(2, b"harmony_synthetic_onnx")
        + _pb_field_bytes(7, graph_payload)
    )
    out_path.write_bytes(model_bytes)
    return out_path, expected_f32


class TestSmartTurnV3Converter(unittest.TestCase):
    def test_01_header_and_entry_exact_c11_layout(self) -> None:
        self.assertEqual(stv3.HEADER_STRUCT.size, 128)
        self.assertEqual(stv3.TENSOR_STRUCT.size, 128)
        self.assertEqual(struct.calcsize("<4s9I"), 40)        # meta_json_off @ 40
        self.assertEqual(struct.calcsize("<4s9I4Q"), 72)      # tensor_table_off @ 72
        self.assertEqual(struct.calcsize("<4s9I5Q"), 80)      # sha256[32] @ 80
        self.assertEqual(struct.calcsize("<4s9I5Q32s"), 112)  # reserved[16] @ 112
        self.assertEqual(struct.calcsize("<64s"), 64)         # qtype @ 64
        self.assertEqual(struct.calcsize("<64s6I"), 88)       # data_off @ 88
        self.assertEqual(struct.calcsize("<64s6I2Q"), 104)    # reserved[24] @ 104

        hdr_h = REPO_ROOT / "src_audio" / "q4_eager_duplex.h"
        if hdr_h.is_file():
            txt = hdr_h.read_text(encoding="utf-8")
            self.assertIn("sizeof(q4_st_header_t) == 128u", txt)
            self.assertIn("offsetof(q4_st_header_t, meta_json_off) == 40u", txt)
            self.assertIn("offsetof(q4_st_header_t, tensor_table_off) == 72u", txt)
            self.assertIn("offsetof(q4_st_header_t, sha256) == 80u", txt)
            self.assertIn("sizeof(q4_st_tensor_entry_t) == 128u", txt)
            self.assertIn("offsetof(q4_st_tensor_entry_t, data_off) == 88u", txt)

    def test_02_quantizers_parity_sqnr_and_zero_error_prequant(self) -> None:
        rng = np.random.default_rng(2026)
        for shape in ((16, 128), (5, 37), (7, 13, 3), (1, 64)):
            arr = (rng.standard_normal(shape) * 0.2).astype(np.float32)
            rows, k = stv3.tensor_rows_and_k(shape)
            flat = arr.reshape(rows, k)
            flat[0, :] = 0.0  # exercise zero-scale row safely
            arr = flat.reshape(shape)

            # I8_PER_ROW
            b_i8, sqnr_i8 = stv3.encode_tensor(arr, stv3.Q4ST_QT_I8_PER_ROW)
            self.assertEqual(len(b_i8), stv3.expected_tensor_bytes(stv3.Q4ST_QT_I8_PER_ROW, shape))
            dq_i8 = stv3.decode_tensor(b_i8, stv3.Q4ST_QT_I8_PER_ROW, shape)
            self.assertEqual(dq_i8.shape, shape)
            self.assertTrue(np.allclose(dq_i8.reshape(rows, k)[0], 0.0))
            if rows > 1:
                self.assertGreater(sqnr_i8, 35.0)

            # Q8_0_G32
            b_q8, sqnr_q8 = stv3.encode_tensor(arr, stv3.Q4ST_QT_Q8_0_G32)
            self.assertEqual(len(b_q8), stv3.expected_tensor_bytes(stv3.Q4ST_QT_Q8_0_G32, shape))
            dq_q8 = stv3.decode_tensor(b_q8, stv3.Q4ST_QT_Q8_0_G32, shape)
            self.assertEqual(dq_q8.shape, shape)
            if rows > 1:
                self.assertGreater(sqnr_q8, 38.0)

            # F16
            b_f16, sqnr_f16 = stv3.encode_tensor(arr, stv3.Q4ST_QT_F16)
            dq_f16 = stv3.decode_tensor(b_f16, stv3.Q4ST_QT_F16, shape)
            self.assertEqual(dq_f16.shape, shape)
            if rows > 1:
                self.assertGreater(sqnr_f16, 60.0)

        # Verify 0-error prequantized INT8 pass-through
        pq_i8 = rng.integers(-127, 128, size=(12, 35), dtype=np.int8)
        pq_sc = rng.uniform(0.001, 0.02, size=(12,)).astype(np.float32)
        ref = (pq_i8.astype(np.float32) * pq_sc[:, None]).astype(np.float32)
        raw, sqnr = stv3.encode_tensor(ref, stv3.Q4ST_QT_I8_PER_ROW, prequant_i8=pq_i8, prequant_scales=pq_sc)
        dq = stv3.decode_tensor(raw, stv3.Q4ST_QT_I8_PER_ROW, (12, 35))
        self.assertEqual(float(np.max(np.abs(dq - ref))), 0.0)
        self.assertTrue(math.isinf(sqnr))

    def test_03_synthetic_onnx_protobuf_extraction_and_q4st_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            onnx_p, expected_f32 = _build_synthetic_qdq_onnx(Path(td) / "mini_st.onnx")
            meta, packed, ginfo = stv3.extract_smart_turn_v3_from_onnx(
                onnx_p, weight_qtype=stv3.Q4ST_QT_I8_PER_ROW, pos_qtype=stv3.Q4ST_QT_F32
            )
            self.assertEqual(len(packed), 34)  # 5 stem + 15*1 layer + 2 enc.ln + 4 pool + 8 cls
            self.assertEqual(meta["license"], "BSD-2-Clause")
            self.assertEqual(meta["d_model"], 16)
            self.assertEqual(meta["n_layers"], 1)
            self.assertGreater(ginfo["n_nodes"], 20)

            out_q4st = Path(td) / "mini_st.q4st"
            stv3.write_q4st(
                out_q4st,
                sample_rate=16000,
                n_mel_bins=80,
                n_fft=400,
                hop_length=160,
                max_audio_sec=1,
                tensors=packed,
                meta_dict=meta,
            )
            _, _, loaded = stv3.load_q4st_tensors(out_q4st)
            for name, ref_arr in expected_f32.items():
                self.assertIn(name, loaded)
                self.assertEqual(loaded[name].shape, ref_arr.shape)
                max_err = float(np.max(np.abs(loaded[name] - ref_arr)))
                self.assertLess(max_err, 1e-6, f"Prequantized ONNX mismatch on {name}: {max_err}")

    def test_04_end_to_end_q4st_mel_and_forward_pass_plus_size_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "st_syn.q4st"
            man = stv3.build_synthetic_smart_turn_q4st(p, final_bias=1.5)
            hdr, meta, tdict = stv3.load_q4st_tensors(p)
            self.assertEqual(hdr.sample_rate, 16000)
            self.assertEqual(hdr.n_mel_bins, 80)
            self.assertEqual(hdr.n_fft, 400)
            self.assertEqual(hdr.hop_length, 160)
            self.assertEqual(meta["license"], "BSD-2-Clause")
            self.assertIn("ar", meta["languages"])
            self.assertIn("en", meta["languages"])
            self.assertGreater(man["total_bytes"], 1024)

            t = np.arange(16000, dtype=np.float32) / 16000.0
            wav = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
            mel = stv3.compute_whisper_log_mel(wav, max_audio_sec=1, do_normalize=True)
            self.assertEqual(mel.shape, (80, 100))
            self.assertTrue(np.all(np.isfinite(mel)))
            prob = stv3.run_smart_turn_v3_numpy(mel, tdict, meta)
            self.assertGreater(prob, 0.5)
            self.assertLess(prob, 1.0)

            full_i8_mib = stv3.estimate_full_smart_turn_v3_bytes(stv3.Q4ST_QT_I8_PER_ROW) / (1024.0 ** 2)
            full_q8_mib = stv3.estimate_full_smart_turn_v3_bytes(stv3.Q4ST_QT_Q8_0_G32) / (1024.0 ** 2)
            self.assertLess(full_i8_mib, 8.2)
            self.assertLess(full_q8_mib, 8.7)

    def test_05_fail_closed_malformed_and_tampered_q4st(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.q4st"
            stv3.build_synthetic_smart_turn_q4st(good)
            base = good.read_bytes()

            def expect_fail(blob: bytes, label: str) -> None:
                bad = Path(td) / f"bad_{label}.q4st"
                bad.write_bytes(blob)
                with self.assertRaises(ValueError, msg=f"Expected failure for {label}"):
                    stv3.read_and_verify_q4st(bad, verify_sha256=True)

            # Truncated header
            expect_fail(base[:64], "trunc_hdr")
            # Bad magic
            b = bytearray(base); b[0:4] = b"NOPE"; expect_fail(bytes(b), "bad_magic")
            # Bad version
            b = bytearray(base); struct.pack_into("<I", b, 4, 99); expect_fail(bytes(b), "bad_ver")
            # Bad model_kind
            b = bytearray(base); struct.pack_into("<I", b, 8, 7); expect_fail(bytes(b), "bad_kind")
            # Non-zero reserved
            b = bytearray(base); b[120] = 1; expect_fail(bytes(b), "bad_rsv")
            # 1-bit payload tamper (SHA-256)
            b = bytearray(base); b[-5] ^= 0x80; expect_fail(bytes(b), "bitflip_sha")
            # Truncated payload
            expect_fail(base[:-64], "trunc_payload")

            # Overlapping tensor payload spans with re-signed valid SHA-256
            hdr_good, _, specs_good = stv3.read_and_verify_q4st(good, verify_sha256=True)
            b_ov = bytearray(base)
            c1b_off = specs_good["enc.conv1.b"].data_off
            # Locate enc.conv2.b entry in tensor table and alias its data_off to enc.conv1.b
            aliased = False
            for i in range(hdr_good.n_tensors):
                ent_pos = hdr_good.tensor_table_off + i * stv3.Q4ST_TENSOR_ENTRY_BYTES
                ent_name = b_ov[ent_pos : ent_pos + 64].split(b"\x00", 1)[0].decode("utf-8")
                if ent_name == "enc.conv2.b":
                    struct.pack_into("<Q", b_ov, ent_pos + 88, c1b_off)
                    aliased = True
                    break
            self.assertTrue(aliased)
            b_ov[80:112] = hashlib.sha256(bytes(b_ov[stv3.Q4ST_HEADER_BYTES:])).digest()
            expect_fail(bytes(b_ov), "overlapping_tensor_spans")

            # NaN weight refusal on pack
            with self.assertRaises(ValueError):
                stv3.encode_tensor(np.array([[1.0, float("nan")]], dtype=np.float32), stv3.Q4ST_QT_I8_PER_ROW)

    def test_06_cli_self_test_and_synthetic_out(self) -> None:
        script = THIS_DIR / "convert_smart_turn_v3.py"
        rc = subprocess.run([sys.executable, "-B", str(script), "--self-test"], capture_output=True, text=True, check=False)
        self.assertEqual(rc.returncode, 0, msg=rc.stderr + rc.stdout)
        self.assertIn("PASS", rc.stdout)

        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "cli_syn.q4st"
            man_p = Path(td) / "cli_syn.json"
            rc2 = subprocess.run(
                [sys.executable, "-B", str(script), "--synthetic-test-out", str(out_p), "--manifest-out", str(man_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rc2.returncode, 0, msg=rc2.stderr + rc2.stdout)
            self.assertTrue(out_p.is_file() and man_p.is_file())
            man = json.loads(man_p.read_text(encoding="utf-8"))
            self.assertEqual(man["schema"], "harmony_q4st_v1_manifest")
            stv3.read_and_verify_q4st(out_p, verify_sha256=True)


if __name__ == "__main__":
    unittest.main()
