#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_fitq2_e2e_parity.py — End-to-end bit-exact parity proof for Harmony V7 FTQ2:

  pack_v7_fitq2_q4rm.py  ->  Real V7 `.q4rm`  ->  Python fitq2_manifest_reader.py ref
                                              ->  C11 Host (`q4_dequant_ref.c` + `libq4_host_ref.a`)
                                              ->  Live Hexagon Simulator (`hexagon-sim --mv81` / `--mv79`)

Exercises real Qwen4 MoE geometry (`hidden=2048, inter=512`, mixed `fq1p5` + `fq3` + `fq4`
routed experts in Layer 0 + `fq4`/`fq3`/`plain8` shared expert + dense `fq4` blk128, `fq4`
whole-token, `fq5` w/ rot_in+rot_out+signs, `fq6` non-512 `n_rows=256`, `plain8` w/ rot_in+signs),
proving `rel <= 1e-5` and `cos >= 0.999999` across ALL three runtimes!
"""
from __future__ import annotations

import argparse
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import fitq2_manifest_reader as f2r  # noqa: E402
import pack_v7_fitq2_q4rm as p2q  # noqa: E402

FQE2_FIXTURE_MAGIC = 0x32455146  # "FQE2"


def _fwht_blocks_f64(x: np.ndarray, blk: int) -> np.ndarray:
    """Exact orthonormal Sylvester FWHT along last axis in blocks of `blk`."""
    if blk <= 1:
        return x.copy()
    orig_shape = x.shape
    a = x.reshape(-1, x.shape[-1] // blk, blk).astype(np.float64, copy=True)
    h = 1
    while h < blk:
        a = a.reshape(-1, blk // (2 * h), 2, h)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, x.shape[-1] // blk, blk)
        h <<= 1
    a *= 1.0 / math.sqrt(float(blk))
    return a.reshape(orig_shape)


def _apply_signs_u32_f64(x: np.ndarray, sign_words: Optional[np.ndarray]) -> np.ndarray:
    if sign_words is None:
        return x
    n = x.shape[-1]
    u8 = np.frombuffer(np.ascontiguousarray(sign_words, dtype="<u4").tobytes(), dtype=np.uint8)
    bits = np.unpackbits(u8, bitorder="little")[:n]
    mult = np.where(bits != 0, -1.0, 1.0).astype(np.float64)
    return x * mult


def _round_nearest_even_clamp_i8(v: np.ndarray) -> np.ndarray:
    c = np.clip(v.astype(np.float32), np.float32(-127.0), np.float32(127.0))
    r = np.rint(c)
    return np.clip(r, -127.0, 127.0).astype(np.int8)


def _quantize_a8_blocks_f32(x_f32: np.ndarray, b_a8: int) -> Tuple[np.ndarray, np.ndarray]:
    """Normative FITQ 2.0.0 block-b_a8 dynamic A8 quantization (ties-to-even + 1e-8f floor)."""
    m, k = x_f32.shape
    assert (k % b_a8) == 0
    nb = k // b_a8
    xb = x_f32.reshape(m, nb, b_a8).astype(np.float32)
    amax = np.max(np.abs(xb), axis=-1)
    amax = np.maximum(amax, np.float32(1e-8))
    s_inv = np.float32(127.0) / amax
    scales = amax / np.float32(127.0)
    q = _round_nearest_even_clamp_i8(xb * s_inv[:, :, None])
    return q.reshape(m, k), scales.astype(np.float32)


def _dequant_fitq2_matrix_f32(
    *,
    code_name: str,
    streams_or_u8: np.ndarray,
    s_row_f32: np.ndarray,
    n_rows: int,
    n_cols: int,
    unit_f32: float,
) -> np.ndarray:
    """Exact dequantized rotated weight matrix W_rot[n_rows, n_cols] matching fitq2_manifest_reader.py."""
    sr = np.asarray(s_row_f32, dtype=np.float32).reshape(n_rows, 1)
    if code_name == "plain8":
        q = np.asarray(streams_or_u8, dtype=np.uint8).astype(np.float32)
        return ((q - np.float32(128.0)) * np.float32(unit_f32)) * sr
    spec = f2r.FQ2_CODES[code_name]
    kt = n_cols // 16
    nt_r = n_rows // 16
    st = np.asarray(streams_or_u8, dtype="<u4")
    q_tiles = f2r.decode_ring_u8(code_name, st, 256).reshape(kt, nt_r, 16, 16)
    q_mat = np.transpose(q_tiles, (1, 2, 0, 3)).reshape(n_rows, n_cols)
    w = ((q_mat.astype(np.float32) - np.float32(spec.centre)) * np.float32(unit_f32)) * sr
    return w


def _fitq2_linear_ref_f32(
    *,
    x_f32: np.ndarray,
    w_rot_f32: np.ndarray,
    rot_in: int,
    rot_out: int,
    in_signs: Optional[np.ndarray],
    out_signs: Optional[np.ndarray],
    a8_block_size: int,
) -> np.ndarray:
    """Exact Python FITQ 2.0.0 linear forward (rot_in + in_signs + normative A8 + matmul + rot_out + out_signs)."""
    m, k = x_f32.shape
    xr = x_f32.astype(np.float64)
    if in_signs is not None:
        xr = _apply_signs_u32_f64(xr, in_signs)
    if rot_in > 1:
        xr = _fwht_blocks_f64(xr, rot_in)
    xr_f32 = xr.astype(np.float32)

    if a8_block_size == 0 or rot_in <= 1:
        b_a8 = k
    else:
        lpow2 = k & (-k)
        b_a8 = min(a8_block_size, lpow2)
    q_a8, sc_a8 = _quantize_a8_blocks_f32(xr_f32, b_a8)
    nb = k // b_a8
    x_deq = (q_a8.reshape(m, nb, b_a8).astype(np.float64) * sc_a8[:, :, None].astype(np.float64)).reshape(m, k)
    y = x_deq @ w_rot_f32.astype(np.float64).T
    if rot_out > 1:
        y = _fwht_blocks_f64(y, rot_out)
    if out_signs is not None:
        y = _apply_signs_u32_f64(y, out_signs)
    return y.astype(np.float32)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_mini_v7_q4rm_and_fixture(
    work_dir: Path,
    *,
    seed: int = 20261225,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Build a realistic dim=2048, inter=512 mini-V7 FTQ2 `.q4rm` + exact Python ground-truth fixture."""
    rng = np.random.default_rng(seed)
    hidden = 2048
    inter = 512
    n_experts = 4
    vocab = 128
    batch_k = 8

    recs: List[Dict[str, Any]] = []
    # Keep track of decoded matrices and metadata for exact Python reference evaluation
    dense_meta: Dict[int, Dict[str, Any]] = {}
    exp_meta: List[Dict[str, Any]] = []

    def add_exact(name: str, layer: int, role: str, arr: np.ndarray, dt: str = "F32") -> None:
        if dt == "BF16":
            raw = p2q._f32_to_bf16_u16(arr.astype(np.float32)).tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        else:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        recs.append({
            "name": name,
            "record": {"kind": "exact", "layer": layer, "role": role, "shape": list(arr.shape), "dtype": dt},
            "part_blobs": {"data": (name, dt, tuple(arr.shape), raw)},
        })

    def add_signs(name: str, layer: int, n_elems: int, block_sz: int = 512) -> np.ndarray:
        words = rng.integers(0, 1 << 32, size=(n_elems // 32,), dtype=np.uint64).astype("<u4")
        recs.append({
            "name": name,
            "record": {"kind": "signs", "layer": layer, "role": "signs", "shape": [n_elems], "block": block_sz, "n": n_elems},
            "part_blobs": {"bits": (f"{name}.signs", "U32", words.shape, words.tobytes())},
        })
        return words

    def add_ftq2(
        name: str,
        layer: int,
        role: str,
        n_r: int,
        k_c: int,
        cname: str,
        sin_key: Optional[str],
        sin_words: Optional[np.ndarray],
        r_in: int,
        r_out: int,
        tid_track: Optional[int] = None,
    ) -> Dict[str, Any]:
        sr = (0.015 + 0.04 * rng.random(n_r)).astype("<f4")
        osig = None
        if r_out > 1:
            osig = rng.integers(0, 1 << 32, size=(n_r // 32,), dtype=np.uint64).astype("<u4")
        if cname == "plain8":
            u8 = rng.integers(0, 256, size=(n_r, k_c), dtype=np.uint8)
            pblobs: Dict[str, Tuple[str, str, Tuple[int, ...], bytes]] = {
                "u8": (f"{name}.u8", "U8", u8.shape, u8.tobytes()),
                "s_row": (f"{name}.s_row", "F32", sr.shape, sr.tobytes()),
            }
            if osig is not None:
                pblobs["out_signs"] = (f"{name}.out_signs", "U32", osig.shape, osig.tobytes())
            recs.append({
                "name": name,
                "record": {
                    "kind": "plain8", "layer": layer, "role": role, "shape": [n_r, k_c],
                    "rot_in": r_in, "rot_out": r_out, "sign_in": sin_key,
                },
                "part_blobs": pblobs,
            })
            unit_v = 1.0
            raw_w = u8
        else:
            spec = f2r.FQ2_CODES[cname]
            st = rng.integers(0, 1 << 32, size=(k_c // 16, n_r // 16, spec.W), dtype=np.uint64).astype("<u4")
            n_steps = 256 // spec.V
            wc, wf = f2r.ring_word_counts(spec, n_steps)
            cpad = 32 * wc - n_steps * spec.kS_c
            if cpad > 0:
                st[..., wc - 1] &= np.uint32(~((1 << cpad) - 1) & 0xFFFFFFFF)
            if spec.f_bits == 1 and (n_steps % 8) == 4:
                st[..., wc + wf - 1] &= np.uint32(0x0F0F0F0F)
            elif spec.f_bits == 3 and (n_steps % 8) == 4:
                st[..., wc + wf - 2] &= np.uint32(0x3F3F3F3F)
                st[..., wc + wf - 1] &= np.uint32(0x3F3F3F3F)
            pblobs = {
                "streams": (f"{name}.streams", "U32", st.shape, st.tobytes()),
                "s_row": (f"{name}.s_row", "F32", sr.shape, sr.tobytes()),
            }
            if osig is not None:
                pblobs["out_signs"] = (f"{name}.out_signs", "U32", osig.shape, osig.tobytes())
            recs.append({
                "name": name,
                "record": {
                    "kind": "packed", "layer": layer, "role": role, "shape": [n_r, k_c],
                    "code": cname, "effort": "1x", "rot_in": r_in, "rot_out": r_out,
                    "sign_in": sin_key, "tile_order": "input_major", "unit": spec.default_unit_f32,
                },
                "part_blobs": pblobs,
            })
            unit_v = spec.default_unit_f32
            raw_w = st

        w_rot = None
        if tid_track is not None or role == "experts":
            w_rot = _dequant_fitq2_matrix_f32(
                code_name=cname, streams_or_u8=raw_w, s_row_f32=sr,
                n_rows=n_r, n_cols=k_c, unit_f32=unit_v,
            )
        info = {
            "code": cname,
            "n_rows": n_r,
            "n_cols": k_c,
            "rot_in": r_in,
            "rot_out": r_out,
            "in_signs": sin_words,
            "out_signs": osig,
            "a8_block_size": 0 if r_in <= 1 else 128,
            "w_rot": w_rot,
        }
        if tid_track is not None:
            dense_meta[tid_track] = info
        return info

    # Minimal global tensors so pack_fitq2_to_q4rm packs a complete standalone .q4rm
    emb_u8 = rng.integers(0, 256, size=(vocab, hidden), dtype=np.uint8)
    emb_sc = np.linspace(0.03, 0.11, vocab, dtype="<f2")
    recs.append({
        "name": "model.language_model.embed_tokens.weight",
        "record": {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [vocab, hidden]},
        "part_blobs": {
            "u8": ("model.language_model.embed_tokens.weight.q", "U8", emb_u8.shape, emb_u8.tobytes()),
            "scale": ("model.language_model.embed_tokens.weight.scales", "F16", emb_sc.shape, emb_sc.tobytes()),
        },
    })
    add_ftq2("lm_head.weight", -1, "lm_head", vocab, hidden, "fq4", None, None, 1, 1)
    add_exact("model.language_model.hyper_connection_mixer.hc_norm.weight", -1, "norms", np.zeros((hidden,), dtype=np.float32))
    add_ftq2("model.language_model.hyper_connection_mixer.input_mix_weight_down", -1, "core", 16, hidden, "fq4", None, None, 1, 1)
    add_ftq2("model.language_model.hyper_connection_mixer.input_mix_weight_up", -1, "core", 16, 16, "fq4", None, None, 1, 1)

    # Layer 0 shared signs
    sig_mlp = add_signs("L0.in.mlp", 0, hidden, block_sz=512)
    sig_512 = add_signs("L0.in.512", 0, inter, block_sz=512)

    # Layer 0 HC tensors (exercising fq6 non-512 n_rows=256 AND plain8 non-512 n_rows=256!)
    add_exact("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", 0, "norms", np.zeros((hidden,), dtype=np.float32))
    add_ftq2("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
             0, "core", 256, hidden, "fq6", "L0.in.mlp", sig_mlp, 512, 1, tid_track=p2q.Q4_TID_HC_ATTN_DOWN)
    add_exact("model.language_model.layers.0.attn_hyper_connection.block_inject_weight",
              0, "core", rng.standard_normal((4, hidden)).astype(np.float32) * 0.1, dt="BF16")
    add_ftq2("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
             0, "core", 32, 16, "fq4", None, None, 1, 1)

    add_exact("model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", 0, "norms", np.zeros((hidden,), dtype=np.float32))
    add_ftq2("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down",
             0, "core", 256, hidden, "plain8", "L0.in.mlp", sig_mlp, 512, 1, tid_track=p2q.Q4_TID_HC_FFN_DOWN)
    add_exact("model.language_model.layers.0.mlp_hyper_connection.block_inject_weight",
              0, "core", rng.standard_normal((4, hidden)).astype(np.float32) * 0.1, dt="BF16")
    add_ftq2("model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up",
             0, "core", 32, 16, "fq4", None, None, 1, 1)

    # Layer 0 GDN dense projections:
    #   GDN_QKV  = fq4 [512, 2048], rot_in=512 + in_signs -> block-128 A8 + HVX blk128 + uDMA!
    #   GDN_GATE = fq4 [512, 2048], rot_in=1 -> whole-token A8 (k=1..8) + uDMA!
    #   SSM_OUT  = fq5 [512, 512],  rot_in=512 + in_signs + rot_out=128 + out_signs -> fq5 + rot_out!
    add_ftq2("model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
             0, "core", 512, hidden, "fq4", "L0.in.mlp", sig_mlp, 512, 1, tid_track=p2q.Q4_TID_GDN_QKV)
    add_ftq2("model.language_model.layers.0.linear_attn.in_proj_z.weight",
             0, "core", 512, hidden, "fq4", None, None, 1, 1, tid_track=p2q.Q4_TID_GDN_GATE)
    add_exact("model.language_model.layers.0.linear_attn.in_proj_b.weight",
              0, "core", rng.standard_normal((16, hidden)).astype(np.float32) * 0.1, dt="BF16")
    add_exact("model.language_model.layers.0.linear_attn.in_proj_a.weight",
              0, "core", rng.standard_normal((16, hidden)).astype(np.float32) * 0.1, dt="BF16")
    add_exact("model.language_model.layers.0.linear_attn.A_log", 0, "norms", np.full((16,), -1.5, dtype=np.float32))
    add_exact("model.language_model.layers.0.linear_attn.dt_bias", 0, "norms", np.full((16,), 0.25, dtype=np.float32))
    add_exact("model.language_model.layers.0.linear_attn.conv1d.weight", 0, "norms", rng.standard_normal((64, 1, 4)).astype(np.float32) * 0.1)
    add_exact("model.language_model.layers.0.linear_attn.norm.weight", 0, "norms", np.ones((16,), dtype=np.float32))
    add_ftq2("model.language_model.layers.0.linear_attn.out_proj.weight",
             0, "core", 512, inter, "fq5", "L0.in.512", sig_512, 512, 128, tid_track=p2q.Q4_TID_SSM_OUT)

    # Layer 0 Router + Shared Expert (mixed fq4 + fq3 gate/up + plain8 down!)
    router_w = (rng.standard_normal((n_experts, hidden)) * 0.05).astype("<f4")
    sh_gate_w = (rng.standard_normal((1, hidden)) * 0.05).astype("<f4")
    add_exact("model.language_model.layers.0.mlp.gate.weight", 0, "router", router_w, dt="F32")
    add_exact("model.language_model.layers.0.mlp.shared_expert_gate.weight", 0, "router", sh_gate_w, dt="F32")
    sh_g = add_ftq2("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
                    0, "core", inter, hidden, "fq4", "L0.in.mlp", sig_mlp, 512, 1, tid_track=p2q.Q4_TID_FFN_GATE_SHEXP)
    sh_u = add_ftq2("model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
                    0, "core", inter, hidden, "fq3", "L0.in.mlp", sig_mlp, 512, 1, tid_track=p2q.Q4_TID_FFN_UP_SHEXP)
    sh_d = add_ftq2("model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
                    0, "core", hidden, inter, "plain8", "L0.in.512", sig_512, 512, 128, tid_track=p2q.Q4_TID_FFN_DOWN_SHEXP)

    # Layer 0 Mixed-Code Routed Experts (fq1p5, fq3, fq4, fq1p5) with real 2048x512 geometry!
    expert_codes = ("fq1p5", "fq3", "fq4", "fq1p5")
    for e, cname in enumerate(expert_codes):
        sig_dn = add_signs(f"L0.in.e{e}.dn", 0, inter)
        eg = add_ftq2(f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight",
                      0, "experts", inter, hidden, cname, "L0.in.mlp", sig_mlp, 512, 1)
        eu = add_ftq2(f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight",
                      0, "experts", inter, hidden, cname, "L0.in.mlp", sig_mlp, 512, 1)
        ed = add_ftq2(f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight",
                      0, "experts", hidden, inter, cname, f"L0.in.e{e}.dn", sig_dn, 512, 128)
        exp_meta.append({"code": cname, "gate": eg, "up": eu, "down": ed})

    ckpt_dir = work_dir / "v7_fitq2_e2e_ckpt"
    out_q4rm = work_dir / "v7_fitq2_e2e.q4rm"
    out_fix = work_dir / "v7_fitq2_e2e_fixture.bin"

    f2r.write_fitq2_checkpoint(ckpt_dir, recs, max_shard_bytes=32 * 1024 * 1024)
    pack_rep = p2q.pack_fitq2_to_q4rm(
        ckpt_dir, out_q4rm, max_expert_codes=3, ban_codes=("fq2p5",), verify_bitexact=True
    )
    if not pack_rep.get("passed"):
        raise RuntimeError(f"pack_fitq2_to_q4rm failed: {pack_rep}")

    # Build deterministic inputs & exact Python ground truth
    dq_cases = [
        (0, p2q.Q4_TID_GDN_QKV, 0, 17, dense_meta[p2q.Q4_TID_GDN_QKV]["w_rot"][17]),
        (0, p2q.Q4_TID_SSM_OUT, 0, 503, dense_meta[p2q.Q4_TID_SSM_OUT]["w_rot"][503]),
        (0, p2q.Q4_TID_HC_ATTN_DOWN, 0, 211, dense_meta[p2q.Q4_TID_HC_ATTN_DOWN]["w_rot"][211]),
        (0, p2q.Q4_TID_HC_FFN_DOWN, 0, 129, dense_meta[p2q.Q4_TID_HC_FFN_DOWN]["w_rot"][129]),
        (1, 0, 0, 33, exp_meta[0]["gate"]["w_rot"][33]),     # fq1p5 expert gate
        (1, 1, 1, 257, exp_meta[1]["up"]["w_rot"][257]),     # fq3 expert up
        (1, 2, 2, 1537, exp_meta[2]["down"]["w_rot"][1537]), # fq4 expert down
    ]

    dense_tids = [
        p2q.Q4_TID_GDN_QKV,       # fq4 [512, 2048] blk128 + rot_in=512 + signs
        p2q.Q4_TID_GDN_GATE,      # fq4 [512, 2048] whole-token (a8=0, rot_in=1)
        p2q.Q4_TID_SSM_OUT,       # fq5 [512, 512]  blk128 + rot_in=512 + rot_out=128 + signs
        p2q.Q4_TID_HC_ATTN_DOWN,  # fq6 [256, 2048] non-512 n_rows + blk128 + rot_in=128 + signs
        p2q.Q4_TID_HC_FFN_DOWN,   # plain8 [256, 2048] non-512 n_rows + blk128 + rot_in=512 + signs
        p2q.Q4_TID_FFN_GATE_SHEXP,
        p2q.Q4_TID_FFN_UP_SHEXP,
        p2q.Q4_TID_FFN_DOWN_SHEXP,
    ]
    dense_payloads: List[Tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for tid in dense_tids:
        m = dense_meta[tid]
        x_d = (rng.standard_normal((batch_k, m["n_cols"])) * 0.4).astype("<f4")
        y_d = _fitq2_linear_ref_f32(
            x_f32=x_d, w_rot_f32=m["w_rot"], rot_in=m["rot_in"], rot_out=m["rot_out"],
            in_signs=m["in_signs"], out_signs=m["out_signs"], a8_block_size=m["a8_block_size"],
        )
        dense_payloads.append((tid, m["n_rows"], m["n_cols"], x_d, y_d))

    # MoE Layer 0 reference (top_k = 4 == n_experts, softmax normalized, + gated shared expert)
    x_moe = (rng.standard_normal((batch_k, hidden)) * 0.35).astype("<f4")
    r_logits = x_moe.astype(np.float64) @ router_w.astype(np.float64).T
    r_logits -= np.max(r_logits, axis=-1, keepdims=True)
    r_probs = np.exp(r_logits)
    r_probs /= np.sum(r_probs, axis=-1, keepdims=True)

    y_routed = np.zeros((batch_k, hidden), dtype=np.float64)
    for e in range(n_experts):
        em = exp_meta[e]
        eg_y = _fitq2_linear_ref_f32(
            x_f32=x_moe, w_rot_f32=em["gate"]["w_rot"], rot_in=em["gate"]["rot_in"],
            rot_out=em["gate"]["rot_out"], in_signs=em["gate"]["in_signs"],
            out_signs=em["gate"]["out_signs"], a8_block_size=em["gate"]["a8_block_size"],
        )
        eu_y = _fitq2_linear_ref_f32(
            x_f32=x_moe, w_rot_f32=em["up"]["w_rot"], rot_in=em["up"]["rot_in"],
            rot_out=em["up"]["rot_out"], in_signs=em["up"]["in_signs"],
            out_signs=em["up"]["out_signs"], a8_block_size=em["up"]["a8_block_size"],
        )
        sw = (_silu_f64(eg_y.astype(np.float64)) * eu_y.astype(np.float64)).astype(np.float32)
        ed_y = _fitq2_linear_ref_f32(
            x_f32=sw, w_rot_f32=em["down"]["w_rot"], rot_in=em["down"]["rot_in"],
            rot_out=em["down"]["rot_out"], in_signs=em["down"]["in_signs"],
            out_signs=em["down"]["out_signs"], a8_block_size=em["down"]["a8_block_size"],
        )
        y_routed += r_probs[:, e:e + 1] * ed_y.astype(np.float64)

    sg_y = _fitq2_linear_ref_f32(
        x_f32=x_moe, w_rot_f32=sh_g["w_rot"], rot_in=sh_g["rot_in"], rot_out=sh_g["rot_out"],
        in_signs=sh_g["in_signs"], out_signs=sh_g["out_signs"], a8_block_size=sh_g["a8_block_size"],
    )
    su_y = _fitq2_linear_ref_f32(
        x_f32=x_moe, w_rot_f32=sh_u["w_rot"], rot_in=sh_u["rot_in"], rot_out=sh_u["rot_out"],
        in_signs=sh_u["in_signs"], out_signs=sh_u["out_signs"], a8_block_size=sh_u["a8_block_size"],
    )
    sh_sw = (_silu_f64(sg_y.astype(np.float64)) * su_y.astype(np.float64)).astype(np.float32)
    sd_y = _fitq2_linear_ref_f32(
        x_f32=sh_sw, w_rot_f32=sh_d["w_rot"], rot_in=sh_d["rot_in"], rot_out=sh_d["rot_out"],
        in_signs=sh_d["in_signs"], out_signs=sh_d["out_signs"], a8_block_size=sh_d["a8_block_size"],
    )
    sh_gate = _sigmoid_f64(x_moe.astype(np.float64) @ sh_gate_w.astype(np.float64).T)
    y_shared = (sh_gate * sd_y.astype(np.float64)).astype("<f4")

    with out_fix.open("wb") as f:
        f.write(struct.pack(
            "<8I",
            FQE2_FIXTURE_MAGIC, batch_k, len(dq_cases), len(dense_payloads),
            batch_k, hidden, 0, 0,
        ))
        for is_exp, ident, sub_idx, row_idx, row_vals in dq_cases:
            rv = np.ascontiguousarray(row_vals, dtype="<f4")
            f.write(struct.pack("<5I", is_exp, ident, sub_idx, row_idx, rv.size))
            f.write(rv.tobytes())
        for tid, nr, kc, x_d, y_d in dense_payloads:
            f.write(struct.pack("<4I", tid, nr, kc, batch_k))
            f.write(np.ascontiguousarray(x_d, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(y_d, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(x_moe, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(y_routed.astype("<f4")).tobytes())
        f.write(np.ascontiguousarray(y_shared, dtype="<f4").tobytes())

    return out_q4rm, out_fix, pack_rep


def main() -> int:
    ap = argparse.ArgumentParser(description="Harmony V7 FTQ2 Python -> .q4rm -> Host C11 -> hexagon-sim E2E parity proof")
    ap.add_argument("--host-bin", type=str, default=None, help="Compiled host-ref test_fitq2_e2e_sim binary")
    ap.add_argument("--sim-bin", type=str, default=None, help="Path to hexagon-sim binary")
    ap.add_argument("--sim-elf", type=str, default=None, help="Compiled Hexagon ELF test_fitq2_e2e_sim_*.elf")
    ap.add_argument("--sim-mflag", type=str, default="--mv81", help="Hexagon simulator arch flag (--mv81/--mv79/--mv85)")
    ap.add_argument("--write-dir", type=str, default=None, help="Optional persistent output directory for generated .q4rm + fixture")
    args = ap.parse_args()

    def _run_in(tdp: Path) -> int:
        q4rm_path, fix_path, rep = build_mini_v7_q4rm_and_fixture(tdp)
        print(
            f"[pack] PASS: {q4rm_path.name} ({q4rm_path.stat().st_size:,} B), "
            f"bitexact={rep['bitexact_matrices_checked']}, codes={rep['code_hist']}"
        )

        if args.host_bin:
            print(f"[host-ref] Running {args.host_bin} ...")
            cp = subprocess.run([args.host_bin, str(q4rm_path), str(fix_path)], check=False)
            if cp.returncode != 0:
                print(f"[host-ref] FAIL rc={cp.returncode}", file=sys.stderr)
                return cp.returncode

        if args.sim_bin and args.sim_elf:
            print(f"[hexagon-sim {args.sim_mflag}] Running {args.sim_elf} ...")
            cp = subprocess.run(
                [args.sim_bin, args.sim_mflag, args.sim_elf, "--", str(q4rm_path), str(fix_path)],
                check=False,
            )
            if cp.returncode != 0:
                print(f"[hexagon-sim {args.sim_mflag}] FAIL rc={cp.returncode}", file=sys.stderr)
                return cp.returncode
        return 0

    if args.write_dir:
        out_dir = Path(args.write_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        rc = _run_in(out_dir)
        if rc != 0:
            return rc
    else:
        with tempfile.TemporaryDirectory(prefix="harmony_fitq2_e2e_") as td:
            rc = _run_in(Path(td))
            if rc != 0:
                return rc

    print("[E2E] ALL REQUESTED FITQ2 END-TO-END PARITY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
