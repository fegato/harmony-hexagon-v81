#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_pack_v7_fitq2.py — Unit tests for FITQ 2.0 Container v2 reader, `.q4rm` packer & master script."""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import cluster_v7_experts as cl7  # noqa: E402
import fitq2_manifest_reader as f2r  # noqa: E402
import pack_v7_fitq2_q4rm as p2q  # noqa: E402


def _make_synthetic_fitq2_moe_records(
    *,
    n_layers: int = 1,
    n_experts: int = 4,
    hidden: int = 64,
    inter: int = 32,
    codes_per_expert: List[str] | None = None,
    fused_gate_up: bool = False,
    seed: int = 20261225,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    codes = codes_per_expert or ["fq1p5", "fq2", "fq3", "fq1p5"]
    assert len(codes) == n_experts
    recs: List[Dict[str, Any]] = []

    for lid in range(n_layers):
        sig_in_gu = rng.integers(0, 1 << 32, size=(hidden // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": f"L{lid}.in.mlp",
            "record": {"kind": "signs", "layer": lid, "role": "signs", "shape": [hidden], "block": 32, "n": hidden},
            "part_blobs": {"bits": (f"L{lid}.in.mlp.signs", "U32", sig_in_gu.shape, sig_in_gu.tobytes())},
        })
        router_w = rng.standard_normal((n_experts, hidden)).astype("<f4")
        recs.append({
            "name": f"model.language_model.layers.{lid}.mlp.gate.weight",
            "record": {
                "kind": "exact",
                "layer": lid,
                "role": "router",
                "shape": [n_experts, hidden],
                "dtype": "F32",
            },
            "part_blobs": {
                "data": (
                    f"model.language_model.layers.{lid}.mlp.gate.weight",
                    "F32",
                    router_w.shape,
                    router_w.tobytes(),
                )
            },
        })

        for e in range(n_experts):
            cname = codes[e]
            is_plain8 = (cname == "plain8")
            spec = None if is_plain8 else f2r.FQ2_CODES[cname]
            sig_dn = rng.integers(0, 1 << 32, size=(inter // 32,), dtype=np.uint64).astype("<u4")
            recs.append({
                "name": f"L{lid}.in.e{e}.dn",
                "record": {"kind": "signs", "layer": lid, "role": "signs", "shape": [inter], "block": 32, "n": inter},
                "part_blobs": {"bits": (f"L{lid}.in.e{e}.dn.signs", "U32", sig_dn.shape, sig_dn.tobytes())},
            })
            if fused_gate_up:
                gu_name = f"model.language_model.layers.{lid}.mlp.experts.{e}.gate_up_proj.weight"
                sr_gu = np.linspace(0.02, 0.15, 2 * inter, dtype="<f4")
                if is_plain8:
                    u8_gu = rng.integers(0, 256, size=(2 * inter, hidden), dtype=np.uint8)
                    recs.append({
                        "name": gu_name,
                        "record": {
                            "kind": "plain8",
                            "layer": lid,
                            "role": "experts",
                            "shape": [2 * inter, hidden],
                            "rot_in": 32,
                            "rot_out": 1,
                            "sign_in": f"L{lid}.in.mlp",
                        },
                        "part_blobs": {
                            "u8": (f"{gu_name}.u8", "U8", u8_gu.shape, u8_gu.tobytes()),
                            "s_row": (f"{gu_name}.s_row", "F32", sr_gu.shape, sr_gu.tobytes()),
                        },
                    })
                else:
                    assert spec is not None
                    st_gu = rng.integers(
                        0, 1 << 32, size=(hidden // 16, (2 * inter) // 16, spec.W), dtype=np.uint64
                    ).astype("<u4")
                    recs.append({
                        "name": gu_name,
                        "record": {
                            "kind": "packed",
                            "layer": lid,
                            "role": "experts",
                            "shape": [2 * inter, hidden],
                            "code": cname,
                            "effort": "1x",
                            "rot_in": 32,
                            "rot_out": 1,
                            "sign_in": f"L{lid}.in.mlp",
                            "tile_order": "input_major",
                            "unit": spec.default_unit_f32,
                        },
                        "part_blobs": {
                            "streams": (f"{gu_name}.streams", "U32", st_gu.shape, st_gu.tobytes()),
                            "s_row": (f"{gu_name}.s_row", "F32", sr_gu.shape, sr_gu.tobytes()),
                        },
                    })
                proj_list = (("down_proj", hidden, inter, f"L{lid}.in.e{e}.dn", 32, 32),)
            else:
                proj_list = (
                    ("gate_proj", inter, hidden, f"L{lid}.in.mlp", 32, 1),
                    ("up_proj", inter, hidden, f"L{lid}.in.mlp", 32, 1),
                    ("down_proj", hidden, inter, f"L{lid}.in.e{e}.dn", 32, 32),
                )
            for proj, n_r, k_c, sin_k, r_in, r_out in proj_list:
                tname = f"model.language_model.layers.{lid}.mlp.experts.{e}.{proj}.weight"
                sr = np.linspace(0.02, 0.15, n_r, dtype="<f4")
                if is_plain8:
                    u8_m = rng.integers(0, 256, size=(n_r, k_c), dtype=np.uint8)
                    pblobs = {
                        "u8": (f"{tname}.u8", "U8", u8_m.shape, u8_m.tobytes()),
                        "s_row": (f"{tname}.s_row", "F32", sr.shape, sr.tobytes()),
                    }
                    if r_out > 1:
                        osig = rng.integers(0, 1 << 32, size=(n_r // 32,), dtype=np.uint64).astype("<u4")
                        pblobs["out_signs"] = (f"{tname}.out_signs", "U32", osig.shape, osig.tobytes())
                    recs.append({
                        "name": tname,
                        "record": {
                            "kind": "plain8",
                            "layer": lid,
                            "role": "experts",
                            "shape": [n_r, k_c],
                            "rot_in": r_in,
                            "rot_out": r_out,
                            "sign_in": sin_k,
                        },
                        "part_blobs": pblobs,
                    })
                else:
                    assert spec is not None
                    st = rng.integers(0, 1 << 32, size=(k_c // 16, n_r // 16, spec.W), dtype=np.uint64).astype("<u4")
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
                            "layer": lid,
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
    return recs


class TestFitq2ManifestReaderAndPacker(unittest.TestCase):
    def test_01_normative_weights_sha256_vector_and_float_free_hex(self) -> None:
        vec = f2r.verify_normative_weights_sha256_vector()
        self.assertTrue(vec["passed"])
        self.assertEqual(vec["unit_hex_be"], "3f40bff2")
        self.assertEqual(
            vec["weights_sha256"],
            "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57",
        )
        # Re-check every code's canonical default_unit big-endian hex matches little-endian u32
        for cname in f2r.ALL_15_FQ2_CODES:
            sp = f2r.FQ2_CODES[cname]
            self.assertEqual(f2r.unit_f32_hex_be(sp.default_unit_f32), f"{sp.default_unit_u32:08x}")

    def test_02_single_and_multi_shard_roundtrip_all_6_kinds_and_alignment(self) -> None:
        rng = np.random.default_rng(12345)
        sp_p = f2r.FQ2_CODES["fq1p5"]
        sp_pr = f2r.FQ2_CODES["fq0p5"]

        st_packed = rng.integers(0, 1 << 32, size=(1, 2, sp_p.W), dtype=np.uint64).astype("<u4")  # K=16, N=32
        sr_packed = np.linspace(0.05, 0.25, 32, dtype="<f4")
        sig_in = np.array([0x0000A55A], dtype="<u4")  # 16 valid bits, upper 16 bits strictly 0
        p8_u8 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        p8_sr = np.linspace(0.01, 0.08, 32, dtype="<f4")
        i8_u8 = rng.integers(0, 256, size=(8, 64), dtype=np.uint8)
        i8_sc = np.linspace(0.05, 0.15, 8, dtype="<f2")
        # packedrow with width d=320 (1 full 256-val piece + 64-val tail ring for fq0p5 V=16)
        pr_rw = f2r.packedrow_words(sp_pr, 320)
        pr_st = rng.integers(0, 1 << 32, size=(4, pr_rw), dtype=np.uint64).astype("<u4")
        pr_sc = np.linspace(0.04, 0.12, 4, dtype="<f2")
        ex_bf16 = np.full((32,), 0x3F80, dtype="<u2")
        ex_bool = np.array([0, 1, 1, 0], dtype=np.uint8)

        recs = [
            {
                "name": "L0.in.k",
                "record": {"kind": "signs", "layer": 0, "role": "signs", "shape": [16], "block": 16, "n": 16},
                "part_blobs": {"bits": ("L0.in.k.signs", "U32", (1,), sig_in.tobytes())},
            },
            {
                "name": "model.language_model.layers.0.self_attn.k_proj.weight",
                "record": {
                    "kind": "packed", "layer": 0, "role": "attn", "shape": [32, 16],
                    "code": "fq1p5", "effort": "1x", "rot_in": 16, "rot_out": 1,
                    "sign_in": "L0.in.k", "tile_order": "input_major", "unit": sp_p.default_unit_f32,
                },
                "part_blobs": {
                    "streams": ("model.language_model.layers.0.self_attn.k_proj.weight.streams", "U32", st_packed.shape, st_packed.tobytes()),
                    "s_row": ("model.language_model.layers.0.self_attn.k_proj.weight.s_row", "F32", sr_packed.shape, sr_packed.tobytes()),
                },
            },
            {
                "name": "model.language_model.layers.0.self_attn.q_proj.weight",
                "record": {
                    "kind": "plain8", "layer": 0, "role": "attn", "shape": [32, 32],
                    "rot_in": 1, "rot_out": 1, "sign_in": None,
                },
                "part_blobs": {
                    "u8": ("model.language_model.layers.0.self_attn.q_proj.weight.q", "U8", p8_u8.shape, p8_u8.tobytes()),
                    "s_row": ("model.language_model.layers.0.self_attn.q_proj.weight.s_row", "F32", p8_sr.shape, p8_sr.tobytes()),
                },
            },
            {
                "name": "model.language_model.embed_tokens.weight",
                "record": {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [8, 64]},
                "part_blobs": {
                    "scale": ("model.language_model.embed_tokens.weight.scales", "F16", i8_sc.shape, i8_sc.tobytes()),
                    "u8": ("model.language_model.embed_tokens.weight.q", "U8", i8_u8.shape, i8_u8.tobytes()),
                },
            },
            {
                "name": "model.language_model.layers.1.ple.shard_0.weight",
                "record": {
                    "kind": "packedrow", "layer": 1, "role": "table", "shape": [4, 320],
                    "code": "fq0p5", "effort": "1x", "unit": sp_pr.default_unit_f32,
                },
                "part_blobs": {
                    "scale": ("model.language_model.layers.1.ple.shard_0.weight.scales", "F16", pr_sc.shape, pr_sc.tobytes()),
                    "streams": ("model.language_model.layers.1.ple.shard_0.weight.streams", "U32", pr_st.shape, pr_st.tobytes()),
                },
            },
            {
                "name": "model.language_model.layers.0.input_layernorm.weight",
                "record": {"kind": "exact", "layer": 0, "role": "norms", "shape": [32], "dtype": "BF16"},
                "part_blobs": {"data": ("model.language_model.layers.0.input_layernorm.weight", "BF16", (32,), ex_bf16.tobytes())},
            },
            {
                "name": "model.language_model.layers.0.flag_mask",
                "record": {"kind": "exact", "layer": 0, "role": "exact_misc", "shape": [4], "dtype": "BOOL"},
                "part_blobs": {"data": ("model.language_model.layers.0.flag_mask", "BOOL", (4,), ex_bool.tobytes())},
            },
        ]

        with tempfile.TemporaryDirectory(prefix="fitq2_roundtrip_") as td:
            d_single, d_multi = Path(td) / "single", Path(td) / "multi"
            w1 = f2r.write_fitq2_checkpoint(d_single, recs, max_shard_bytes=0, source_files={"fitq_stats.json": b'{"ok":true}\n'})
            w2 = f2r.write_fitq2_checkpoint(d_multi, recs, max_shard_bytes=512, source_files={"fitq_stats.json": b'{"ok":true}\n'})

            self.assertEqual(w1["shards"], 1)
            self.assertGreater(w2["shards"], 1)
            self.assertEqual(w1["weights_sha256"], w2["weights_sha256"])

            r1 = f2r.Fitq2CheckpointReader(d_single)
            r2 = f2r.Fitq2CheckpointReader(d_multi)
            self.assertTrue(r1.summary["passed"] and r2.summary["passed"])
            self.assertEqual(r1.summary["weights_sha256"], r2.summary["weights_sha256"])
            for sh in r1.shards + r2.shards:
                self.assertEqual(sh.data_offset % 256, 0)
                self.assertEqual(sh.file_size % 16384, 0)

            got_st, got_sr, got_sig, _, _ = r2.read_packed_parts("model.language_model.layers.0.self_attn.k_proj.weight")
            np.testing.assert_array_equal(got_st, st_packed)
            np.testing.assert_array_equal(got_sr, sr_packed)
            np.testing.assert_array_equal(got_sig, sig_in)

            # Verify stock safetensors.safe_open compatibility if installed
            try:
                from safetensors import safe_open  # noqa: WPS433

                with safe_open(str(d_single / "model.safetensors"), framework="numpy") as sf:
                    arr = sf.get_tensor("model.language_model.layers.0.self_attn.k_proj.weight.streams")
                    self.assertEqual(tuple(arr.shape), (1, 2, sp_p.W))
                    np.testing.assert_array_equal(arr, st_packed)
            except ImportError:
                pass

            # Crash-safe overwrite guard MUST refuse overwriting existing checkpoint dir
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.write_fitq2_checkpoint(d_single, recs)

    def test_03_fail_closed_corruption_legacy_codes_and_v2_invariants(self) -> None:
        # 1. Legacy FITQ 1.0 codes unconditionally rejected
        for legacy in ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"):
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.get_fq2_code(legacy)

        with tempfile.TemporaryDirectory(prefix="fitq2_faults_") as td:
            base_dir = Path(td) / "clean"
            recs = _make_synthetic_fitq2_moe_records(n_layers=1, n_experts=2, codes_per_expert=["fq1p5", "fq2"])
            f2r.write_fitq2_checkpoint(base_dir, recs, max_shard_bytes=0)

            def _clone_and_mutate_manifest(name: str, mutator) -> Path:
                dst = Path(td) / name
                shutil.copytree(base_dir, dst)
                m = json.loads((dst / "fitq_manifest.json").read_text(encoding="ascii"))
                mutator(m, dst)
                signed = f2r.serialize_signed_manifest(m)
                (dst / "fitq_manifest.json").write_bytes(signed)
                # Remove .sha256 sidecar so reader tests the mutated manifest itself
                (dst / "fitq_manifest.json.sha256").unlink(missing_ok=True)
                return dst

            # 2. Corrupted tensor byte (even skipping shard sha256, tensor_sha256 catches it!)
            d_corrupt = Path(td) / "corrupt_tensor"
            shutil.copytree(base_dir, d_corrupt)
            sh_p = d_corrupt / "model.safetensors"
            sh_raw = bytearray(sh_p.read_bytes())
            # Flip 1 bit inside binary data region
            sh_obj = f2r.PureSafetensorsShard(sh_p)
            first_ent = next(e for k, e in sh_obj.entries.items() if k.endswith(".streams"))
            sh_raw[sh_obj.data_offset + first_ent.start] ^= 0x01
            sh_p.write_bytes(bytes(sh_raw))
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(d_corrupt, verify_shard_sha256=False)

            # 3. Corrupted signature
            d_badsig = Path(td) / "bad_sig"
            shutil.copytree(base_dir, d_badsig)
            m_txt = (d_badsig / "fitq_manifest.json").read_text(encoding="ascii")
            m_obj = json.loads(m_txt)
            orig_sig = m_obj["meta"]["signature"]
            bad_sig = ("f" if orig_sig[0] != "f" else "a") + orig_sig[1:]
            (d_badsig / "fitq_manifest.json").write_text(m_txt.replace(orig_sig, bad_sig, 1), encoding="ascii")
            (d_badsig / "fitq_manifest.json.sha256").unlink(missing_ok=True)
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(d_badsig)

            # 4. Legacy t2 code planted inside v2 manifest (even with freshly re-signed manifest & weights_sha256!)
            def _plant_t2(m: dict, _dst: Path) -> None:
                for rec in m["tensors"].values():
                    if rec["kind"] == "packed":
                        rec["code"] = "t2"
                        break
                m["meta"]["weights_sha256"] = f2r.logical_weights_sha256(m["meta"]["tensor_sha256"], m["tensors"])
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(_clone_and_mutate_manifest("legacy_t2", _plant_t2))

            # 5. Non-null meta.partial refused by default, allowed with allow_partial=True
            def _set_partial(m: dict, _dst: Path) -> None:
                m["meta"]["partial"] = {"layers": [0]}
            d_part = _clone_and_mutate_manifest("partial_ckpt", _set_partial)
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(d_part)
            self.assertTrue(f2r.Fitq2CheckpointReader(d_part, allow_partial=True).summary["passed"])

            # 6. Non-null meta.trim refused by default, allowed with allow_trim=True
            def _set_trim(m: dict, _dst: Path) -> None:
                m["meta"]["trim"] = {"layers": 1, "of": 40}
            d_trim = _clone_and_mutate_manifest("trim_ckpt", _set_trim)
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(d_trim)
            self.assertTrue(f2r.Fitq2CheckpointReader(d_trim, allow_trim=True).summary["passed"])

            # 7. Unknown meta.required_features hard-fails
            def _set_req_feat(m: dict, _dst: Path) -> None:
                m["meta"]["required_features"] = ["unknown_future_codec_v3"]
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(_clone_and_mutate_manifest("req_feat", _set_req_feat))

            # 8. Forbidden meta.sizes & forbidden v1 record key `L` rejected
            def _set_forbidden_meta(m: dict, _dst: Path) -> None:
                m["meta"]["sizes"] = {"total": 123}
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(_clone_and_mutate_manifest("forbid_meta", _set_forbidden_meta))

            def _set_v1_key(m: dict, _dst: Path) -> None:
                for rec in m["tensors"].values():
                    if rec["kind"] == "packed":
                        rec["L"] = 32
                        break
                m["meta"]["weights_sha256"] = f2r.logical_weights_sha256(m["meta"]["tensor_sha256"], m["tensors"])
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(_clone_and_mutate_manifest("forbid_L", _set_v1_key))

    def test_04_all_15_codes_tile32_transpose_bitexact_signed_i8_and_a8_ties(self) -> None:
        rng = np.random.default_rng(777)
        a_s8 = np.array([((i * 7 - 31) % 61) or 1 for i in range(256)], dtype=np.int8)
        sum_a = int(a_s8.astype(np.int64).sum())

        for cname in f2r.ALL_15_FQ2_CODES:
            sp = f2r.FQ2_CODES[cname]
            # 1. All-zero invariant
            z_q = f2r.decode_ring_u8(cname, np.zeros(sp.W, dtype=np.uint32), 256)
            self.assertTrue(np.all(z_q == 0), f"{cname}: all-zero tile did not decode to 0")

            # 2. TILE32 transpose bit-exactness for BOTH N=512 (exact band) and N=48 (padded tail lanes)
            for n_rows, n_cols in ((512, 32), (48, 32)):
                st_in = rng.integers(0, 1 << 32, size=(n_cols // 16, n_rows // 16, sp.W), dtype=np.uint64).astype("<u4")
                for tile_inmajor in (False, True):
                    t32 = p2q.transpose_input_major_to_fitq2_tile32(st_in, tile_inmajor=tile_inmajor)
                    recov = p2q.untranspose_fitq2_tile32_to_input_major(
                        t32, n_rows, n_cols, sp.W, tile_inmajor=tile_inmajor
                    )
                    np.testing.assert_array_equal(recov, st_in)
                    # Check decoded weights on tile (0, 0) and last tile are bit-exact
                    q0_a = f2r.decode_ring_u8(cname, st_in[0, 0], 256)
                    q0_b = f2r.decode_ring_u8(cname, recov[0, 0], 256)
                    np.testing.assert_array_equal(q0_a, q0_b)
                    self.assertLessEqual(int(q0_a.max()), sp.q_max)

            # 3. Signed-i8 factored-centre dot equivalence (FORMAT.md §2.2)
            tile_w = rng.integers(0, 1 << 32, size=(sp.W,), dtype=np.uint64).astype(np.uint32)
            q_u8 = f2r.decode_ring_u8(cname, tile_w, 256)
            dot_u = int(np.dot(q_u8.astype(np.int64), a_s8.astype(np.int64)))
            if sp.needs_s8_xor:
                q_s8 = (q_u8 ^ np.uint8(0x80)).view(np.int8)
                centre_s = sp.centre - 128.0
            else:
                self.assertLessEqual(int(q_u8.max()), 127)
                q_s8 = q_u8.astype(np.int8)
                centre_s = sp.centre
            dot_s = int(np.dot(q_s8.astype(np.int64), a_s8.astype(np.int64)))
            self.assertAlmostEqual(dot_u - sp.centre * sum_a, dot_s - centre_s * sum_a, places=9)

        # 4. Normative block-128 A8 ties-to-even + 1e-8 zero floor
        x = np.zeros(256, dtype=np.float32)
        x[0:8] = [127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0]
        a_i8, sc = f2r.quantize_a8_block128(x, block_size=128)
        self.assertEqual(a_i8[:8].tolist(), [127, 0, 2, 2, 0, -2, -2, -127])
        self.assertTrue(np.all(a_i8[128:] == 0))
        self.assertEqual(
            struct.pack("<f", float(sc[1])),
            struct.pack("<f", float(np.float32(1e-8) / np.float32(127.0))),
        )

    def test_05_pack_3codes_fused_gate_up_cluster_cap_and_4code_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fitq2_pack_") as td:
            tdp = Path(td)
            # A) Expert-only checkpoint MUST fail closed by default (P0-2), and pack cleanly with allow_experts_only=True
            ckpt_fused = tdp / "ckpt_fused"
            recs_f = _make_synthetic_fitq2_moe_records(
                n_layers=1, n_experts=4, hidden=64, inter=32,
                codes_per_expert=["fq1p5", "fq2", "fq3", "fq1p5"],
                fused_gate_up=True,
            )
            f2r.write_fitq2_checkpoint(ckpt_fused, recs_f, max_shard_bytes=1024)
            out_q4rm = tdp / "v7_fused.q4rm"
            with self.assertRaises(f2r.Fitq2FormatError, msg="P0-2: expert-only checkpoint must fail closed by default!"):
                p2q.pack_fitq2_to_q4rm(ckpt_fused, out_q4rm, max_expert_codes=3)
            self.assertFalse(out_q4rm.exists())

            rep = p2q.pack_fitq2_to_q4rm(
                ckpt_fused, out_q4rm, max_expert_codes=3, verify_bitexact=True, allow_experts_only=True
            )
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["bitexact_matrices_checked"], 12)
            self.assertEqual(rep["per_layer_codes"]["0"], ["fq1p5", "fq2", "fq3"])
            self.assertLessEqual(rep["bytes"], p2q.V7_MAX_Q4RM_BYTES)

            # Verify cluster_v7_experts.py repacks our FITQ 2.0 `.q4rm` with 0-ULP router/expert parity!
            clustered_q4rm = tdp / "v7_fused_clustered.q4rm"
            perm = np.array([[2, 0, 3, 1]], dtype=np.uint32)
            cl_rep = cl7.repack_q4rm_clustered_experts(
                out_q4rm, clustered_q4rm, perm, layer_align_bytes=4096, verify=True
            )
            self.assertTrue(cl_rep["verify"]["verified"])
            vr_cl = p2q.verify_fitq2_q4rm(clustered_q4rm, max_expert_codes=3)
            self.assertTrue(vr_cl["passed"], vr_cl["issues"])

            # B) Hard cap enforcement (must refuse when cap < file size)
            with self.assertRaises(f2r.Fitq2FormatError):
                p2q.pack_fitq2_to_q4rm(
                    ckpt_fused, tdp / "overcap.q4rm", max_q4rm_bytes=4096, allow_experts_only=True
                )
            self.assertFalse((tdp / "overcap.q4rm").exists())

            # C) Reject 4 distinct expert codes in one layer under --max-expert-codes 3
            ckpt_4c = tdp / "ckpt_4codes"
            recs_4 = _make_synthetic_fitq2_moe_records(
                n_layers=1, n_experts=4, hidden=64, inter=32,
                codes_per_expert=["fq1p5", "fq2", "fq3", "fq4"],
            )
            f2r.write_fitq2_checkpoint(ckpt_4c, recs_4, max_shard_bytes=0)
            with self.assertRaises(f2r.Fitq2FormatError):
                p2q.pack_fitq2_to_q4rm(ckpt_4c, None, max_expert_codes=3, dry_run=True, allow_experts_only=True)
            # Succeeds when --max-expert-codes 0 (unconstrained)
            rep_unlim = p2q.pack_fitq2_to_q4rm(ckpt_4c, None, max_expert_codes=0, dry_run=True, allow_experts_only=True)
            self.assertTrue(rep_unlim["passed"])

            # D) Base-splice mode: splice new FITQ 2.0 experts into matching base, refuse mismatched Agent-Venus / healed!
            ckpt_new = tdp / "ckpt_new"
            recs_n = _make_synthetic_fitq2_moe_records(
                n_layers=1, n_experts=4, hidden=64, inter=32,
                codes_per_expert=["fq2", "fq2p5", "fq4", "fq2"],
                seed=99999,
            )
            f2r.write_fitq2_checkpoint(ckpt_new, recs_n, max_shard_bytes=1024)
            with self.assertRaises(f2r.Fitq2FormatError, msg="P0-2: Agent-Venus splice onto Qwen4 base must fail closed!"):
                p2q.pack_fitq2_to_q4rm(
                    ckpt_new, tdp / "bad_venus_splice.q4rm", base_q4rm=out_q4rm,
                    parent_model="inclusionAI/Agent-Venus-35BA3B",
                )
            spliced_q4rm = tdp / "v7_spliced.q4rm"
            rep_sp = p2q.pack_fitq2_to_q4rm(
                ckpt_new, spliced_q4rm, base_q4rm=out_q4rm, max_expert_codes=3, verify_bitexact=True
            )
            self.assertEqual(rep_sp["mode"], "base_splice")
            self.assertTrue(rep_sp["passed"])
            self.assertEqual(rep_sp["per_layer_codes"]["0"], ["fq2", "fq2p5", "fq4"])

            # Refusal on `fitq heal`-marked checkpoint spliced onto stale base
            ckpt_healed = tdp / "ckpt_healed"
            f2r.write_fitq2_checkpoint(
                ckpt_healed, recs_n, max_shard_bytes=0, source_files={"heal_report.json": b'{"healed":true}\n'}
            )
            with self.assertRaises(f2r.Fitq2FormatError, msg="P0-2: healed checkpoint base splice must fail closed!"):
                p2q.pack_fitq2_to_q4rm(ckpt_healed, tdp / "bad_heal_splice.q4rm", base_q4rm=out_q4rm)

            # E) Hexagon v81 Barbell banned-code enforcement (`--ban-codes fq2p5` rejects HARD NO-GO fq2p5!)
            with self.assertRaises(f2r.Fitq2FormatError):
                p2q.pack_fitq2_to_q4rm(
                    ckpt_new, None, max_expert_codes=3, ban_codes=("fq2p5",), dry_run=True, allow_experts_only=True
                )
            vr_ban_fail = p2q.verify_fitq2_q4rm(spliced_q4rm, max_expert_codes=3, ban_codes=("fq2p5",))
            self.assertFalse(vr_ban_fail["passed"])
            self.assertTrue(any("banned FITQ2 code 'fq2p5'" in iss for iss in vr_ban_fail["issues"]))
            vr_ban_ok = p2q.verify_fitq2_q4rm(out_q4rm, max_expert_codes=3, ban_codes=("fq2p5",))
            self.assertTrue(vr_ban_ok["passed"], vr_ban_ok["issues"])

            # F) Bit-exact verifier MUST check `plain8` u8 payload AND `in_signs`/`out_signs` bytes!
            ckpt_p8 = tdp / "ckpt_plain8"
            recs_p8 = _make_synthetic_fitq2_moe_records(
                n_layers=1, n_experts=2, hidden=64, inter=32,
                codes_per_expert=["plain8", "fq3"],
                fused_gate_up=True,
                seed=777,
            )
            f2r.write_fitq2_checkpoint(ckpt_p8, recs_p8, max_shard_bytes=0)
            q4_p8 = tdp / "v7_plain8.q4rm"
            rep_p8 = p2q.pack_fitq2_to_q4rm(
                ckpt_p8, q4_p8, max_expert_codes=3, verify_bitexact=True, allow_experts_only=True
            )
            self.assertTrue(rep_p8["passed"])
            self.assertEqual(rep_p8["bitexact_matrices_checked"], 6)
            reader_p8 = f2r.Fitq2CheckpointReader(ckpt_p8, verify_all_tensors=True)
            inv_p8 = p2q.discover_fitq2_experts(reader_p8, max_expert_codes=3)

            # Locate expert 0 (plain8) down_proj offsets inside q4_p8 and verify 1-bit tamper fails closed
            raw_q4 = bytearray(q4_p8.read_bytes())
            segs = struct.unpack_from("<16Q", raw_q4, 192)
            et0 = struct.unpack_from(p2q._EDESC_FMT, raw_q4, segs[2])
            fo0, do0 = et0[0], et0[7]
            mh0 = struct.unpack_from(p2q._FTQ2_HDR_FMT, raw_q4, fo0 + do0)
            toff0, _soff0, ioff0, ooff0 = mh0[12], mh0[13], mh0[14], mh0[15]
            self.assertEqual(toff0, 128)
            self.assertGreaterEqual(ioff0, 128)
            self.assertGreaterEqual(ooff0, 128)

            for label, byte_pos in (
                ("plain8_u8", fo0 + do0 + toff0),
                ("in_signs", fo0 + do0 + ioff0),
                ("out_signs", fo0 + do0 + ooff0),
            ):
                bad_buf = bytearray(raw_q4)
                bad_buf[byte_pos] ^= 0x01
                bad_p = tdp / f"tamper_{label}.q4rm"
                bad_p.write_bytes(bytes(bad_buf))
                with self.assertRaises(f2r.Fitq2FormatError, msg=f"Tampered {label} must fail bit-exact check"):
                    p2q.verify_q4rm_bitexact_vs_fitq2(bad_p, reader_p8, inv_p8)

    def test_06_cli_and_run_v7_fitq2_master_sh_syntax_and_dry_run(self) -> None:
        # 1. CLI self-tests & verify-only
        r_rd = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "fitq2_manifest_reader.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_rd.returncode, 0, r_rd.stderr)
        self.assertEqual(
            json.loads(r_rd.stdout)["normative_vector"]["weights_sha256"],
            f2r.NORMATIVE_WEIGHTS_SHA256_V2,
        )

        r_pk = subprocess.run(
            [sys.executable, "-B", str(THIS_DIR / "pack_v7_fitq2_q4rm.py"), "--self-test"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_pk.returncode, 0, r_pk.stderr)
        self.assertTrue(json.loads(r_pk.stdout)["passed"])

        # 2. run_v7_fitq2_master.sh content, bash -n, --dry-run, --base-model Agent-Venus
        sh_path = THIS_DIR / "run_v7_fitq2_master.sh"
        self.assertTrue(sh_path.is_file())
        txt = sh_path.read_text(encoding="utf-8")
        for needle in (
            "v2.0.0",
            "fitq probe",
            "fitq plan",
            "--drafter",
            "--vision",
            "--table",
            "fitq convert",
            "--seq-len",
            "--no-coverage-pad",
            "--low-disk-noresume",
            "--max-expert-codes",
            "--heal",
            "fitq verify",
            "--suite",
            "--dump-flips",
            "train_codistill_v5.py",
            "pack_dflash2_v5_gsq.py",
            "pack_v7_fitq2_q4rm.py",
            "--require-complete-trunk",
            "cluster_v7_experts.py",
            "build_stratified_frspec_vocab.py",
            "eval_v7_agentic_gate.py",
            "--check-arabic-script-leakage",
            "MBZUAI/ArabicMMLU",
            "asas-ai/AraTrust",
            "lsadouk1111/ArabFuncBench",
            "Arabic-gsm8k",
            "GDRIVE_CKPT_DIR",
            "harmony_v7_core_pack.json",
            "12168454144",
            "Agent-Venus-35BA3B",
            "8,829",
        ):
            self.assertIn(needle, txt, f"run_v7_fitq2_master.sh missing {needle!r}")

        if os.name == "nt":
            wsl = shutil.which("wsl")
            self.assertIsNotNone(wsl, "WSL bash required on Windows for bash -n verification")
            assert wsl is not None
            resolved = str(sh_path.resolve())
            bash_path = f"/mnt/{resolved[0].lower()}{resolved[2:].replace(chr(92), '/')}"
            prefix = [wsl, "bash"]
        else:
            bash_path = str(sh_path)
            prefix = ["bash"]

        res_n = subprocess.run(prefix + ["-n", bash_path], capture_output=True, text=True, timeout=30)
        self.assertEqual(res_n.returncode, 0, f"bash -n failed: {res_n.stderr}")

        res_dry = subprocess.run(prefix + [bash_path, "--dry-run"], capture_output=True, text=True, timeout=30)
        self.assertEqual(res_dry.returncode, 0, f"--dry-run failed: {res_dry.stderr}")
        self.assertIn("Harmony V7 FITQ 2.0.0 Pipeline Done (DRY_RUN=1)", res_dry.stdout)
        self.assertIn("--drafter omit", res_dry.stdout)
        self.assertIn("--size 12.0G", res_dry.stdout)
        self.assertIn("--role-widths core=fq4,fq5,fq6,8,experts=fq1p5,fq3", res_dry.stdout)
        self.assertIn("--ban-codes fq2p5", res_dry.stdout)
        self.assertIn("--seq-len 4096", res_dry.stdout)
        self.assertIn("--no-coverage-pad", res_dry.stdout)
        self.assertIn("--low-disk-noresume", res_dry.stdout)
        self.assertIn("--single-node", res_dry.stdout)
        self.assertIn("--activation a16", res_dry.stdout)
        self.assertIn("--scale-mult 3 --pack-mode single-doc", res_dry.stdout)
        self.assertNotIn("--personalize", res_dry.stdout)
        self.assertIn("train_codistill_v5.py", res_dry.stdout)
        self.assertIn("--v7-bilingual", res_dry.stdout)
        self.assertIn("best_wise_ft_hf", res_dry.stdout)
        self.assertNotIn("best_hf", res_dry.stdout)
        self.assertIn("--static-size 60000", res_dry.stdout)
        self.assertIn("frspec_vocab_perm_65536.q4vp", res_dry.stdout)
        self.assertNotIn("--m-static", res_dry.stdout)
        self.assertNotIn("--out-q4vp", res_dry.stdout)

        res_oall = subprocess.run(
            prefix + [bash_path, "--only", "4", "--run-oall-v2", "--dry-run"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res_oall.returncode, 0, f"Stage 4 OALL v2 dry-run failed: {res_oall.stderr}")
        self.assertIn("eval_qwen4_lm_eval.py", res_oall.stdout)
        self.assertIn("--mode harmony", res_oall.stdout)
        self.assertIn("--q4rm", res_oall.stdout)
        self.assertNotIn("--model hf", res_oall.stdout)

        res_venus = subprocess.run(
            prefix + [bash_path, "--base-model", "inclusionAI/Agent-Venus-35BA3B", "--only", "0", "--dry-run"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res_venus.returncode, 0, f"Agent-Venus dry-run failed: {res_venus.stderr}")
        self.assertIn("agent_venus_gate=1", res_venus.stdout)

        res_biling = subprocess.run(
            prefix + [
                bash_path,
                "--bilingual-calib", "/tmp/bilingual_ar_en.jsonl.gz",
                "--arabic-eval", "/tmp/arabic_heldout.jsonl.gz",
                "--domain-weights", "bilingual=0.8,cua_ar=0.2",
                "--only", "1",
                "--dry-run",
            ],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res_biling.returncode, 0, f"Bilingual dry-run failed: {res_biling.stderr}")
        self.assertIn("bilingual=/tmp/bilingual_ar_en.jsonl.gz", res_biling.stdout)
        self.assertIn("--domain-weights bilingual=0.8,cua_ar=0.2", res_biling.stdout)
        self.assertIn("--suite arabic_heldout=/tmp/arabic_heldout.jsonl.gz", res_biling.stdout)

        res_auto = subprocess.run(
            prefix + [
                bash_path,
                "--primary-model", "inclusionAI/Agent-Venus-35BA3B",
                "--fallback-model", "Qwen/Qwen4-35B-A3B",
                "--auto-select-parent",
                "--only", "0",
                "--dry-run",
            ],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(res_auto.returncode, 0, f"Auto-select-parent dry-run failed: {res_auto.stderr}")
        self.assertIn("auto_select_parent=1", res_auto.stdout)
        self.assertIn("Parent Shootout", res_auto.stdout)

        # Verify zero unquoted bash-to-Python interpolation inside inline `python -c` blocks
        # and verify Stage 0 auto-select fallback resets PROFILE_LABEL & IS_AGENT_VENUS cleanly
        # while quoting shell metacharacters (`$(...)`) safely without command execution!
        self.assertNotIn("snapshot_download('${", txt)
        self.assertNotIn("Path('${", txt)
        with tempfile.TemporaryDirectory(prefix="fitq2_shootout_") as td:
            tdp = Path(td)
            p_dir = tdp / "primary"
            f_dir = tdp / "fallback"
            p_dir.mkdir()
            f_dir.mkdir()
            cfg = {
                "model_type": "qwen4_moe",
                "text_config": {
                    "num_hidden_layers": 40,
                    "num_experts": 256,
                    "hidden_size": 2048,
                    "vocab_size": 248320,
                },
            }
            (p_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (f_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            sentinel = tdp / "INJECTED_MARKER"
            out_json = tdp / "shootout.json"
            out_env = tdp / "selected_parent.env"

            def _to_bash_path(p: Path) -> str:
                if os.name == "nt":
                    rs = str(p.resolve())
                    return f"/mnt/{rs[0].lower()}{rs[2:].replace(chr(92), '/')}"
                return str(p.resolve())

            # Extract the exact Stage 0 Parent Shootout python snippet & run it with an adversarial
            # `$(touch ...)` fallback model string to prove shlex.quote prevents injection and resets
            # PROFILE_LABEL/IS_AGENT_VENUS on fallback!
            py_start = txt.index("import json, pathlib, shlex, sys")
            py_end = txt.index("\n' \"${PRIMARY_MODEL}\"", py_start)
            py_snippet = txt[py_start:py_end]
            evil_fallback = f"Qwen/Qwen4-35B-A3B-$(touch {_to_bash_path(sentinel)})"
            r_sh = subprocess.run(
                [
                    sys.executable, "-B", "-c", py_snippet,
                    "inclusionAI/Agent-Venus-35BA3B",
                    evil_fallback,
                    str(p_dir),
                    str(f_dir),
                    "low",
                    "",
                    "1.0",
                    "3.0",
                    str(out_json),
                    str(out_env),
                    "",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_sh.returncode, 0, r_sh.stderr)
            rep_so = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertFalse(rep_so["primary_passed"])
            self.assertFalse(rep_so["is_agent_venus"])
            self.assertEqual(rep_so["selected_profile_label"], "Q4-RM11-FITQ2-V7")

            # Source selected_parent.env in real bash -> sentinel MUST NOT be created and vars MUST match!
            src_cmd = (
                f"IS_AGENT_VENUS=1; PROFILE_LABEL=Q4-RM11-FITQ2-V7-VENUS; "
                f"source {_to_bash_path(out_env)}; "
                "printf '%s|%s|%s\\n' \"$IS_AGENT_VENUS\" \"$PROFILE_LABEL\" \"$BASE_MODEL\""
            )
            exec_prefix = [prefix[0], "-e", "bash"] if os.name == "nt" else prefix
            r_src = subprocess.run(exec_prefix + ["-c", src_cmd], capture_output=True, text=True, timeout=30)
            self.assertEqual(r_src.returncode, 0, r_src.stderr)
            self.assertFalse(sentinel.exists(), "Shell injection occurred while sourcing selected_parent.env!")
            self.assertEqual(r_src.stdout.strip(), f"0|Q4-RM11-FITQ2-V7|{evil_fallback}")

    def test_07_harmony_v7_core_pack_manifest_emitter_and_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fitq2_corepack_") as td:
            tdp = Path(td)
            trunk = tdp / "Qwen4-35B-A3B-Harmony-V7-FITQ2_pmi.q4rm"
            engram = tdp / "qwen4_engram_q4lloyd.q4e2"
            vision = tdp / "qwen4_vision_vit.q4v"
            ocr = tdp / "waraqa_turath_h96_q8.q4ocr"
            ocr_comp = tdp / "waraqa_turath_h96_q8.q4ocr.json"
            drafter = tdp / "dflash2_harmony_v7.q4d"
            tok = tdp / "qwen4_bpe.q4t"
            lm_ov = tdp / "lm_head_2bit_fwht128_v7.q4sc"
            reflex = tdp / "qwen35_0.8b_reflex_v1.q4rf"
            q4vp = tdp / "v7_frspec_vocab_64k.q4vp"
            q4ep = tdp / "v7_fitq2_expert_perm.q4ep"
            for idx, p in enumerate((trunk, engram, vision, ocr, drafter, tok, lm_ov, reflex, q4vp, q4ep)):
                p.write_bytes(bytes([idx + 1]) * (4096 + idx * 128))
            ocr_comp.write_text('{"charset":"ar_en_v1"}\n', encoding="utf-8")

            out_json = tdp / "harmony_v7_core_pack.json"
            m = p2q.emit_v7_core_pack_manifest(
                out_json,
                trunk_q4rm=trunk,
                engram_q4e2=engram,
                vision_q4v=vision,
                ocr_q4ocr=ocr,
                drafter_q4d=drafter,
                tokenizer_q4t=tok,
                lm_head_overlay_q4sc=lm_ov,
                reflex_q4rf=reflex,
                vocab_q4vp=q4vp,
                expert_perm_q4ep=q4ep,
                fitq2_weights_sha256=f2r.NORMATIVE_WEIGHTS_SHA256_V2,
                strict=True,
            )
            self.assertEqual(m["schema"], "harmony_core_pack_manifest_v1")
            self.assertEqual(m["pack_id"], "core_ai_v7")
            self.assertEqual(m["pack_tier"], "mandatory_core")
            self.assertTrue(m["ready_for_1click_download"])
            self.assertEqual(m["missing_required_roles"], [])
            self.assertEqual(len(m["artifacts"]), 10)
            # P0-6: flat repo root relative_path == filename (0 404s!) + companion_* + non-null strings
            for art in m["artifacts"]:
                self.assertEqual(art["relative_path"], art["filename"])
                self.assertIsInstance(art["companion_filename"], str)
                self.assertIsInstance(art["companion_sha256"], str)
                self.assertIsInstance(art["companion_size_bytes"], int)
                self.assertTrue(art["description"])
            ocr_art = next(a for a in m["artifacts"] if a["role"] == "arabic_ocr")
            self.assertEqual(ocr_art["companion_filename"], ocr_comp.name)
            self.assertEqual(ocr_art["companion_size_bytes"], ocr_comp.stat().st_size)
            self.assertEqual(len(ocr_art["companion_sha256"]), 64)
            self.assertEqual(
                m["total_bytes"],
                sum(a["bytes"] + a["companion_size_bytes"] for a in m["artifacts"]),
            )
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8")), m)

            # P0-6: omitted fitq2_weights_sha256 MUST serialize as "" (NEVER JSON null!)
            m_partial = p2q.emit_v7_core_pack_manifest(None, trunk_q4rm=trunk, strict=False)
            self.assertFalse(m_partial["ready_for_1click_download"])
            self.assertEqual(m_partial["fitq2_weights_sha256"], "")
            self.assertEqual(len(m_partial["missing_required_roles"]), 7)
            self.assertIn("lm_head_overlay", m_partial["missing_required_roles"])
            self.assertIn("reflex", m_partial["missing_required_roles"])
            with self.assertRaises(f2r.Fitq2FormatError):
                p2q.emit_v7_core_pack_manifest(None, trunk_q4rm=trunk, strict=True)

            # Trunk exceeding hard cap fails closed
            with self.assertRaises(f2r.Fitq2FormatError):
                p2q.emit_v7_core_pack_manifest(None, trunk_q4rm=trunk, max_q4rm_bytes=1024)

            # CLI standalone emission smoke test (all 8 mandatory roles -> strict pass)
            cli_out = tdp / "cli_core_pack.json"
            r_cli = subprocess.run(
                [
                    sys.executable, "-B", str(THIS_DIR / "pack_v7_fitq2_q4rm.py"),
                    "--emit-core-pack-manifest", str(cli_out),
                    "--trunk-q4rm", str(trunk),
                    "--engram-q4e2", str(engram),
                    "--vision-q4v", str(vision),
                    "--ocr-q4ocr", str(ocr),
                    "--drafter-q4d", str(drafter),
                    "--tokenizer-q4t", str(tok),
                    "--lm-head-overlay-q4sc", str(lm_ov),
                    "--reflex-q4rf", str(reflex),
                    "--strict-core-pack",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
            cli_m = json.loads(cli_out.read_text(encoding="utf-8"))
            self.assertTrue(cli_m["ready_for_1click_download"])
            self.assertEqual(cli_m["fitq2_weights_sha256"], "")

    def test_08_p0_canonical_qwen4_exp_full_trunk_and_optional_shard(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fitq2_full_trunk_") as td:
            tdp = Path(td)
            ckpt_dir = tdp / "qwen4_exp_full"
            out_q4rm = tdp / "qwen4_exp_full.q4rm"
            recs = p2q._build_synthetic_full_trunk_qwen4_exp_records(
                n_layers=2, n_experts=4, hidden=64, inter=32, vocab=128,
                codes_cycle=("fq1p5", "fq3", "fq4", "fq1p5"),
                canonical_qwen4_exp_names=True,
            )
            # Also plant a `mtp.layers.0.mlp.experts.0.down` tensor to verify MTP never overwrites trunk L0!
            spec3 = f2r.FQ2_CODES["fq3"]
            rng = np.random.default_rng(42)
            st_m = rng.integers(0, 1 << 32, size=(2, 4, spec3.W), dtype=np.uint64).astype("<u4")
            sr_m = np.linspace(0.03, 0.09, 64, dtype="<f4")
            recs.append({
                "name": "mtp.layers.0.mlp.experts.0.down",
                "record": {
                    "kind": "packed", "layer": 40, "role": "mtp_experts", "shape": [64, 32],
                    "code": "fq3", "effort": "1x", "rot_in": 1, "rot_out": 1,
                    "sign_in": None, "tile_order": "input_major", "unit": spec3.default_unit_f32,
                },
                "part_blobs": {
                    "streams": ("mtp.layers.0.mlp.experts.0.down.streams", "U32", st_m.shape, st_m.tobytes()),
                    "s_row": ("mtp.layers.0.mlp.experts.0.down.s_row", "F32", sr_m.shape, sr_m.tobytes()),
                },
            })
            f2r.write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=4096)

            # P0-1 + P0-2: Pack complete standalone trunk WITHOUT allow_experts_only and verify bit-exact!
            rep = p2q.pack_fitq2_to_q4rm(
                ckpt_dir, out_q4rm, max_expert_codes=3, ban_codes=("fq2p5",), verify_bitexact=True
            )
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["complete_trunk"])
            self.assertGreater(rep["dense_tensors_packed"], 40)
            self.assertTrue(rep["has_lm_head"] and rep["has_embed_tokens"])
            self.assertGreater(rep["bitexact_matrices_checked"], 40)

            vr = p2q.verify_fitq2_q4rm(out_q4rm, require_complete_trunk=True, ban_codes=("fq2p5",))
            self.assertTrue(vr["passed"], vr["issues"])
            self.assertGreater(vr["dense_bytes"], 0)
            self.assertGreater(vr["lm_head_bytes"], 0)
            self.assertGreater(vr["embd_bytes"], 0)
            self.assertGreater(vr["dense_ftq2_headers_checked"], 10)

            # Inspect header flags (GDN_PAIR_GROUPED, SSM_A_NEGATED, HAS_TOKEN_EMBD, SPLIT_*) & norm transforms
            with out_q4rm.open("rb") as f:
                hdr = f.read(p2q.Q4_HEADER_BYTES)
                mflags = struct.unpack_from("<I", hdr, 12)[0]
                for fl in (
                    p2q.Q4_MODEL_FLAG_GDN_PAIR_GROUPED,
                    p2q.Q4_MODEL_FLAG_HAS_TOKEN_EMBD,
                    p2q.Q4_MODEL_FLAG_SSM_A_NEGATED,
                    p2q.Q4_MODEL_FLAG_HAS_SPLIT_HC,
                    p2q.Q4_MODEL_FLAG_HAS_SPLIT_QKVZ,
                    p2q.Q4_MODEL_FLAG_HAS_SPLIT_BA,
                ):
                    self.assertNotEqual(mflags & fl, 0, f"Missing expected header flag {fl:#x}")
                segs = struct.unpack_from("<16Q", hdr, 192)
                f.seek(segs[0])
                traw = f.read(segs[1] * 128)
                tmap = {}
                for i in range(segs[1]):
                    td = struct.unpack_from(p2q._TDESC_FMT, traw, i * 128)
                    tmap[(td[23], td[22])] = td
                # Verify Gemma norm folded (+1.0 -> all 1.0), direct ssm_norm stayed 1.0 (NOT 2.0!), ssm_a < 0!
                td_hc_n = tmap[(0, p2q.Q4_TID_HC_ATTN_NORM)]
                self.assertEqual(td_hc_n[18], p2q.Q4_TFLAG_PROMOTED_F32)
                self.assertEqual(td_hc_n[19], 0)
                self.assertEqual(td_hc_n[25], 0)
                f.seek(td_hc_n[0])
                np.testing.assert_allclose(np.frombuffer(f.read(td_hc_n[1]), dtype="<f4"), 1.0)
                td_ssm_n = tmap[(0, p2q.Q4_TID_SSM_NORM)]
                self.assertEqual(td_ssm_n[18], p2q.Q4_TFLAG_PROMOTED_F32)
                self.assertEqual(td_ssm_n[19], 0)
                self.assertEqual(td_ssm_n[25], 0)
                f.seek(td_ssm_n[0])
                np.testing.assert_allclose(np.frombuffer(f.read(td_ssm_n[1]), dtype="<f4"), 1.0)
                td_ssm_a = tmap[(0, p2q.Q4_TID_SSM_A)]
                f.seek(td_ssm_a[0])
                self.assertTrue(np.all(np.frombuffer(f.read(td_ssm_a[1]), dtype="<f4") < 0.0))

                # Exact q4_tensor_desc_t ABI field layout assertions (flags @18, fwht_seed @19, fwht_block_size @25)!
                td_shexp_g = tmap[(0, p2q.Q4_TID_FFN_GATE_SHEXP)]
                self.assertEqual(td_shexp_g[18], 0, "rot_in=32 must NOT leak into td.flags (Q4_TFLAG_ODIRECT_STREAM)!")
                self.assertEqual(td_shexp_g[19], 0)
                self.assertEqual(td_shexp_g[25], 32)

                td_qkv = tmap[(0, p2q.Q4_TID_GDN_QKV)]
                self.assertEqual(td_qkv[18], 0, "rot_in=1 must NOT leak into td.flags (Q4_QMODE_TWOS_COMP)!")
                self.assertEqual(td_qkv[19], 0)
                self.assertEqual(td_qkv[25], 0)

                td_lm = tmap[(p2q.Q4_LAYER_GLOBAL, p2q.Q4_TID_OUTPUT_LM_HEAD)]
                self.assertEqual(td_lm[18], p2q.Q4_TFLAG_PAGE_ALIGNED)
                self.assertEqual(td_lm[19], 0)
                self.assertEqual(td_lm[25], 0)

                td_emb = tmap[(p2q.Q4_LAYER_GLOBAL, p2q.Q4_TID_TOKEN_EMBD)]
                self.assertEqual(td_emb[18], p2q.Q4_TFLAG_PAGE_ALIGNED | p2q.Q4_TFLAG_ODIRECT_STREAM)
                self.assertEqual(td_emb[19], 0)
                self.assertEqual(td_emb[25], 0)

            # Verify _SourceSafetensorsLookup.peek_meta reads header metadata without payload I/O
            src_dir = tdp / "src_bf16"
            src_dir.mkdir()
            dt_payload = np.ones(16, dtype="<f4").tobytes()
            sf_hdr = json.dumps({
                "model.language_model.layers.0.linear_attn.dt_bias": {
                    "dtype": "F32", "shape": [16], "data_offsets": [0, len(dt_payload)]
                }
            }).encode("utf-8")
            (src_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(sf_hdr)) + sf_hdr + dt_payload)
            slook = p2q._SourceSafetensorsLookup(src_dir)
            self.assertEqual(slook.peek_meta("model.language_model.layers.0.linear_attn.dt_bias"), ("F32", (16,)))

            # P2-1: Optional "shard" key allowed on single-shard checkpoint, rejected on multi-shard!
            d_single = tdp / "single_opt_shard"
            f2r.write_fitq2_checkpoint(d_single, recs[:4], max_shard_bytes=0)
            m_obj = json.loads((d_single / "fitq_manifest.json").read_text(encoding="ascii"))
            for rec in m_obj["tensors"].values():
                rec.pop("shard", None)
            (d_single / "fitq_manifest.json").write_bytes(f2r.serialize_signed_manifest(m_obj))
            (d_single / "fitq_manifest.json.sha256").unlink(missing_ok=True)
            r_opt = f2r.Fitq2CheckpointReader(d_single, verify_all_tensors=True)
            self.assertTrue(r_opt.summary["passed"])

            d_multi_bad = tdp / "multi_missing_shard"
            shutil.copytree(ckpt_dir, d_multi_bad)
            mm = json.loads((d_multi_bad / "fitq_manifest.json").read_text(encoding="ascii"))
            first_k = next(iter(mm["tensors"]))
            mm["tensors"][first_k].pop("shard", None)
            (d_multi_bad / "fitq_manifest.json").write_bytes(f2r.serialize_signed_manifest(mm))
            (d_multi_bad / "fitq_manifest.json.sha256").unlink(missing_ok=True)
            with self.assertRaises(f2r.Fitq2FormatError):
                f2r.Fitq2CheckpointReader(d_multi_bad)

    def test_10_fitq53_up_rot_out_and_eflags_guards(self) -> None:
        """Morrowmake/fitq#53 regression: `.up` rot_out/out_signs + Q4_EFLAG_FWHT_SIGNS + fail-closed mismatch."""
        rng = np.random.default_rng(2026053)
        sp = f2r.FQ2_CODES["fq3"]

        def _mk_packed(name: str, lid: int, n_r: int, k_c: int, r_in: int, r_out: int, sin_k: str | None):
            st = rng.integers(0, 1 << 32, size=(k_c // 16, n_r // 16, sp.W), dtype=np.uint64).astype("<u4")
            sr = np.linspace(0.02, 0.12, n_r, dtype="<f4")
            pb = {
                "streams": (f"{name}.streams", "U32", st.shape, st.tobytes()),
                "s_row": (f"{name}.s_row", "F32", sr.shape, sr.tobytes()),
            }
            if r_out > 1:
                osig = rng.integers(0, 1 << 32, size=(n_r // 32,), dtype=np.uint64).astype("<u4")
                pb["out_signs"] = (f"{name}.out_signs", "U32", osig.shape, osig.tobytes())
            return {
                "name": name,
                "record": {
                    "kind": "packed", "layer": lid, "role": "experts", "shape": [n_r, k_c],
                    "code": "fq3", "effort": "1x", "rot_in": r_in, "rot_out": r_out,
                    "sign_in": sin_k, "tile_order": "input_major", "unit": sp.default_unit_f32,
                },
                "part_blobs": pb,
            }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # 1. Fused gate_up (I=64, 2*I=128) with rot_out=64 + out_signs AND down with NO signs:
            #    verifies out_signs splits bit-exact across gate/up halves AND Q4_EFLAG_FWHT_SIGNS is set!
            ckpt_fused = tdp / "ckpt_fused_ro64"
            out_fused = tdp / "fused_ro64.q4rm"
            recs_fused = [
                _mk_packed("model.language_model.layers.0.mlp.experts.0.gate_up_proj.weight", 0, 128, 64, 1, 64, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.down_proj.weight", 0, 64, 64, 1, 1, None),
            ]
            f2r.write_fitq2_checkpoint(ckpt_fused, recs_fused, max_shard_bytes=0)
            rep_f = p2q.pack_fitq2_to_q4rm(
                ckpt_fused, out_fused, allow_experts_only=True, verify_bitexact=True
            )
            self.assertTrue(rep_f["passed"])
            with out_fused.open("rb") as f:
                hdr = f.read(p2q.Q4_HEADER_BYTES)
                edir_off = struct.unpack_from("<16Q", hdr, 192)[2]
                f.seek(edir_off)
                et = struct.unpack_from(p2q._EDESC_FMT, f.read(128), 0)
                eflags = et[31]
                self.assertNotEqual(eflags & p2q.Q4_EFLAG_FWHT_SIGNS, 0)

            # 2. Separate gate/up with rot_out=32 + out_signs and down without any signs:
            #    previously dropped Q4_EFLAG_FWHT_SIGNS because mg['has_out_signs']/mu were unchecked!
            ckpt_sep = tdp / "ckpt_sep_ro32"
            out_sep = tdp / "sep_ro32.q4rm"
            recs_sep = [
                _mk_packed("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", 0, 64, 64, 1, 32, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.up_proj.weight", 0, 64, 64, 1, 32, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.down_proj.weight", 0, 64, 64, 1, 1, None),
            ]
            f2r.write_fitq2_checkpoint(ckpt_sep, recs_sep, max_shard_bytes=0)
            rep_s = p2q.pack_fitq2_to_q4rm(
                ckpt_sep, out_sep, allow_experts_only=True, verify_bitexact=True
            )
            self.assertTrue(rep_s["passed"])
            with out_sep.open("rb") as f:
                hdr = f.read(p2q.Q4_HEADER_BYTES)
                edir_off = struct.unpack_from("<16Q", hdr, 192)[2]
                f.seek(edir_off)
                et = struct.unpack_from(p2q._EDESC_FMT, f.read(128), 0)
                self.assertNotEqual(et[31] & p2q.Q4_EFLAG_FWHT_SIGNS, 0)

            # 3. Planted fitq#53 fault: separate gate (rot_out=32) vs up (rot_out=64) -> MUST fail closed!
            ckpt_mism = tdp / "ckpt_fitq53_mismatch"
            recs_mism = [
                _mk_packed("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", 0, 64, 64, 1, 32, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.up_proj.weight", 0, 64, 64, 1, 64, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.down_proj.weight", 0, 64, 64, 1, 1, None),
            ]
            f2r.write_fitq2_checkpoint(ckpt_mism, recs_mism, max_shard_bytes=0)
            with self.assertRaisesRegex(f2r.Fitq2FormatError, "fitq#53"):
                p2q.pack_fitq2_to_q4rm(ckpt_mism, tdp / "mism.q4rm", allow_experts_only=True)

            # 4. Planted fitq#53 fault: fused gate_up (I=32, 2*I=64) with rot_out=64 -> half N/2=32 not divisible!
            ckpt_badhalf = tdp / "ckpt_fitq53_badhalf"
            recs_badhalf = [
                _mk_packed("model.language_model.layers.0.mlp.experts.0.gate_up_proj.weight", 0, 64, 64, 1, 64, None),
                _mk_packed("model.language_model.layers.0.mlp.experts.0.down_proj.weight", 0, 64, 32, 1, 1, None),
            ]
            f2r.write_fitq2_checkpoint(ckpt_badhalf, recs_badhalf, max_shard_bytes=0)
            with self.assertRaisesRegex(f2r.Fitq2FormatError, "incompatible with rot_out=64"):
                p2q.pack_fitq2_to_q4rm(ckpt_badhalf, tdp / "badhalf.q4rm", allow_experts_only=True)


if __name__ == "__main__":
    unittest.main()
