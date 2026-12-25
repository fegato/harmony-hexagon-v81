#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
q4rm_q4e2_adapter.py — Exact bit-true adapter loading shipped Harmony
`Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm` + `engram_page4k_q4.q4e2` via
compiled host C11 `libq4_dequant.so` (`dsp/q4_dequant_ref.c` +
`hw_quant/v4/fitq_ref.h` + `hw_quant/engram/engram_page4k_ref.h`).
"""
from __future__ import annotations

import ctypes
import mmap
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_LIB_PATH = Path(__file__).resolve().parent / "libq4_dequant.so"

# Exact struct formats matching include/q4_format.h (128B each)
TENSOR_DESC_FMT = "<2Q4I6I6I4I4H4BIbB14s"
assert struct.calcsize(TENSOR_DESC_FMT) == 128

EXPERT_DESC_FMT = "<Q8I5I5I5I4HBbH2IfI"
assert struct.calcsize(EXPERT_DESC_FMT) == 128

Q4_QMODE_MASK = 0x0F
Q4_TFLAG_FWHT_SIGNS = 1 << 7
Q4_TFLAG_FWHT_RUDIN_SHAPIRO = 1 << 10
Q4_EFLAG_FWHT_GATE_UP = 1 << 4
Q4_EFLAG_FWHT_DOWN = 1 << 5
Q4_EFLAG_FWHT_SIGNS = 1 << 6
Q4_EFLAG_FWHT_RUDIN_SHAPIRO = 1 << 9

Q4_MODEL_FLAG_NORM_PLUS_ONE = 1 << 3
Q4_MODEL_FLAG_SSM_A_NEGATED = 1 << 4


class BridgeExpertSpec(ctypes.Structure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("gate_off", ctypes.c_uint32),
        ("up_off", ctypes.c_uint32),
        ("down_off", ctypes.c_uint32),
        ("gate_plane_off", ctypes.c_uint32 * 5),
        ("up_plane_off", ctypes.c_uint32 * 5),
        ("down_plane_off", ctypes.c_uint32 * 5),
        ("flags", ctypes.c_uint32),
        ("fwht_seed", ctypes.c_uint32),
        ("gate_qtype", ctypes.c_uint16),
        ("up_qtype", ctypes.c_uint16),
        ("down_qtype", ctypes.c_uint16),
        ("fwht_block_size", ctypes.c_uint16),
        ("layout_mode", ctypes.c_uint8),
        ("scale_exp_bias", ctypes.c_int8),
        ("_pad", ctypes.c_uint8 * 2),
    ]


_LIB = None


def _get_lib(lib_path: str | Path | None = None):
    global _LIB
    if _LIB is None:
        resolved = Path(lib_path or os.environ.get("HARMONY_DEQUANT_LIB", str(DEFAULT_LIB_PATH)))
        lib = ctypes.CDLL(str(resolved))
        lib.q4_bridge_dequant_matrix.argtypes = [
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_int8,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_dequant_matrix.restype = ctypes.c_int

        if hasattr(lib, "q4_bridge_dequant_matrix_bounded"):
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

        lib.q4_bridge_dequant_layer_experts.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(BridgeExpertSpec),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_dequant_layer_experts.restype = ctypes.c_int

        lib.q4_bridge_validate_q4e2_hdr.argtypes = [ctypes.c_void_p]
        lib.q4_bridge_validate_q4e2_hdr.restype = ctypes.c_int

        lib.q4_bridge_dequant_q4e2_rows.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_bridge_dequant_q4e2_rows.restype = ctypes.c_int

        # Optional FITQ 2.0 C11 exports (backward-compatible if older .so is loaded)
        if hasattr(lib, "q4_bridge_fitq2_code_id_by_name"):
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
        _LIB = lib
    return _LIB


class Q4RMReader:
    """Memory-mapped exact reader & C11 dequantizer for Harmony `.q4rm` files."""

    def __init__(self, path: str | Path, lib_path: str | Path | None = None):
        self.path = Path(path)
        self._lib = _get_lib(lib_path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, self._size, prot=mmap.PROT_READ)
        self._arr = np.frombuffer(self._mm, dtype=np.uint8)
        self._base_ptr = int(self._arr.ctypes.data)

        hdr = self._mm[:4096]
        magic, _ver, _hbytes, flags, _tot_b, _hcrc, _def_lm = struct.unpack_from("<4IQII", hdr, 0)
        assert magic == 0x4D523451, f"Bad Q4RM magic {hex(magic)}"
        self.flags = flags
        self.norm_plus_one = bool(flags & Q4_MODEL_FLAG_NORM_PLUS_ONE)
        self.ssm_a_negated = bool(flags & Q4_MODEL_FLAG_SSM_A_NEGATED)

        self.n_layers, self.n_mtp_layers, self.hidden_size, self.vocab_size, self.n_experts = struct.unpack_from(
            "<5I", hdr, 32
        )
        t_off, t_cnt, e_off, e_cnt = struct.unpack_from("<4Q", hdr, 192)
        self.tensors: dict[tuple[int, int], dict[str, Any]] = {}
        for i in range(t_cnt):
            rec = struct.unpack_from(TENSOR_DESC_FMT, self._mm, t_off + i * 128)
            foff, bsz = rec[0], rec[1]
            dims = rec[2:6]
            plane_off = rec[6:12]
            tflags, fseed, _tcrc, _rhint = rec[18:22]
            tid, lid, qt, fwht = rec[22:26]
            lm, nd, _npl, _sdtype = rec[26:30]
            _grp, seb, _swz = rec[30:33]
            self.tensors[(lid, tid)] = {
                "file_offset": foff,
                "byte_size": bsz,
                "dims": dims,
                "plane_off": plane_off,
                "flags": tflags,
                "fwht_seed": fseed,
                "tid": tid,
                "lid": lid,
                "qtype": qt,
                "fwht_block_size": fwht,
                "layout_mode": lm,
                "n_dims": nd,
                "scale_exp_bias": seb,
            }

        self.experts: list[dict[str, Any]] = []
        for i in range(e_cnt):
            rec = struct.unpack_from(EXPERT_DESC_FMT, self._mm, e_off + i * 128)
            self.experts.append({
                "file_offset": rec[0],
                "total_bytes": rec[1],
                "payload_bytes": rec[2],
                "gate_off": rec[3],
                "gate_bytes": rec[4],
                "up_off": rec[5],
                "up_bytes": rec[6],
                "down_off": rec[7],
                "down_bytes": rec[8],
                "gate_plane_off": rec[9:14],
                "up_plane_off": rec[14:19],
                "down_plane_off": rec[19:24],
                "gate_qtype": rec[24],
                "up_qtype": rec[25],
                "down_qtype": rec[26],
                "fwht_block_size": rec[27],
                "layout_mode": rec[28],
                "scale_exp_bias": rec[29],
                "freq_rank": rec[30],
                "flags": rec[31],
                "fwht_seed": rec[32],
            })

    def dequant_tensor(self, lid: int, tid: int) -> np.ndarray:
        t = self.tensors[(lid, tid)]
        dims = t["dims"]
        n_cols = int(dims[0])
        n_rows = int(dims[1]) if dims[1] > 0 else 1
        out = np.empty((n_rows, n_cols), dtype=np.float32)
        poff_arr = (ctypes.c_uint32 * 6)(*t["plane_off"])
        sign_mode = 0
        if t["flags"] & Q4_TFLAG_FWHT_RUDIN_SHAPIRO:
            sign_mode = 2
        elif t["flags"] & Q4_TFLAG_FWHT_SIGNS:
            sign_mode = 1
        foff = int(t["file_offset"])
        bsz = int(t["byte_size"])
        if foff < 0 or bsz <= 0 or foff + bsz > self._size:
            raise RuntimeError(
                f"Tensor bounds out of file range for lid={lid} tid={tid}: off={foff} size={bsz} file={self._size}"
            )
        if hasattr(self._lib, "q4_bridge_dequant_matrix_bounded"):
            rc = self._lib.q4_bridge_dequant_matrix_bounded(
                t["qtype"],
                t["layout_mode"],
                t["flags"] & Q4_QMODE_MASK,
                t["scale_exp_bias"],
                ctypes.c_void_p(self._base_ptr + foff),
                ctypes.c_size_t(bsz),
                poff_arr,
                n_rows,
                n_cols,
                t["fwht_block_size"],
                sign_mode,
                t["fwht_seed"],
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        else:
            rc = self._lib.q4_bridge_dequant_matrix(
                t["qtype"],
                t["layout_mode"],
                t["flags"] & Q4_QMODE_MASK,
                t["scale_exp_bias"],
                ctypes.c_void_p(self._base_ptr + foff),
                poff_arr,
                n_rows,
                n_cols,
                t["fwht_block_size"],
                sign_mode,
                t["fwht_seed"],
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        if rc != 0:
            raise RuntimeError(f"dequant_tensor failed rc={rc} for lid={lid} tid={tid}")
        return out[0] if dims[1] == 0 else out

    def dequant_layer_experts(self, layer_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (gate_up_proj [256, 1024, 2048] fp32, down_proj [256, 2048, 512] fp32)."""
        n_exp = self.n_experts
        gate_up = np.empty((n_exp, 1024, 2048), dtype=np.float32)
        down = np.empty((n_exp, 2048, 512), dtype=np.float32)
        base_idx = layer_idx * n_exp
        specs = (BridgeExpertSpec * n_exp)()
        for e in range(n_exp):
            ed = self.experts[base_idx + e]
            sp = specs[e]
            sp.file_offset = ed["file_offset"]
            sp.gate_off = ed["gate_off"]
            sp.up_off = ed["up_off"]
            sp.down_off = ed["down_off"]
            for k in range(5):
                sp.gate_plane_off[k] = ed["gate_plane_off"][k]
                sp.up_plane_off[k] = ed["up_plane_off"][k]
                sp.down_plane_off[k] = ed["down_plane_off"][k]
            sp.flags = ed["flags"]
            sp.fwht_seed = ed["fwht_seed"]
            sp.gate_qtype = ed["gate_qtype"]
            sp.up_qtype = ed["up_qtype"]
            sp.down_qtype = ed["down_qtype"]
            sp.fwht_block_size = ed["fwht_block_size"]
            sp.layout_mode = ed["layout_mode"]
            sp.scale_exp_bias = ed["scale_exp_bias"]

        rc = self._lib.q4_bridge_dequant_layer_experts(
            ctypes.c_void_p(self._base_ptr),
            specs,
            n_exp,
            2048,
            512,
            gate_up.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            down.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"dequant_layer_experts failed rc={rc} L{layer_idx}")
        return gate_up, down

    def close(self):
        self._arr = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


class Q4E2EngramReader:
    """Exact C11 4 KiB super-page reader for shipped `engram_page4k_q4.q4e2`."""

    def __init__(self, path: str | Path, lib_path: str | Path | None = None):
        self.path = Path(path)
        self._lib = _get_lib(lib_path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        self._hdr_bytes = os.pread(self._fd, 4096, 0)
        self._hdr_buf = ctypes.create_string_buffer(self._hdr_bytes, 4096)
        rc = self._lib.q4_bridge_validate_q4e2_hdr(self._hdr_buf)
        if rc != 0:
            raise RuntimeError(f"Q4E2 header validation failed rc={rc}")
        self.magic, self.version, _, self.flags, _, _, self.qtype = struct.unpack_from("<4IQII", self._hdr_bytes, 0)
        self.data_offset, self.payload_bytes, self.n_rows_active, self.n_rows_padded = struct.unpack_from(
            "<4Q", self._hdr_bytes, 32
        )
        self.row_dim, self.row_bytes, self.rows_per_page = struct.unpack_from("<3I", self._hdr_bytes, 64)

    def fetch_rows(self, row_ids: np.ndarray) -> torch.Tensor:
        ids_u64 = np.ascontiguousarray(row_ids, dtype=np.uint64)
        n = int(ids_u64.size)
        if n == 0:
            return torch.empty((0, self.row_dim), dtype=torch.float32)
        out = np.empty((n, self.row_dim), dtype=np.float32)
        rc = self._lib.q4_bridge_dequant_q4e2_rows(
            self._fd,
            self._hdr_buf,
            ids_u64.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"Q4E2 batch dequant failed rc={rc}")
        return torch.from_numpy(out)

    def close(self):
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1


_GLOBAL_MAP = {
    "model.language_model.embed_tokens.weight": (1, None),
    "lm_head.weight": (2, None),
    "model.language_model.hyper_connection_mixer.hc_norm.weight": (3, "norm_sub1"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": (4, None),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": (5, None),
}


def _untile_vhead_rows(arr: np.ndarray, head_dim: int) -> np.ndarray:
    tail = arr.shape[1:]
    return np.ascontiguousarray(
        arr.reshape((2, 16, head_dim) + tail).transpose((1, 0, 2) + tuple(range(3, 3 + len(tail)))).reshape(arr.shape)
    )


def _untile_vhead_cols(arr: np.ndarray, head_dim: int) -> np.ndarray:
    m = arr.shape[0]
    return np.ascontiguousarray(arr.reshape(m, 2, 16, head_dim).transpose(0, 2, 1, 3).reshape(m, 32 * head_dim))


_LAYER_MAP = {
    "attn_hyper_connection.hc_norm.weight": (10, "norm_sub1"),
    "attn_hyper_connection.input_mix_weight_down.weight": (16, None),
    "attn_hyper_connection.input_mix_weight_up.weight": (12, None),
    "attn_hyper_connection.block_inject_weight.weight": (17, None),
    "mlp_hyper_connection.hc_norm.weight": (13, "norm_sub1"),
    "mlp_hyper_connection.input_mix_weight_down.weight": (18, None),
    "mlp_hyper_connection.input_mix_weight_up.weight": (15, None),
    "mlp_hyper_connection.block_inject_weight.weight": (19, None),
    "linear_attn.in_proj_qkv.weight": (27, "gdn_qkv"),
    "linear_attn.in_proj_z.weight": (28, "gdn_z"),
    "linear_attn.in_proj_b.weight": (29, "gdn_ba"),
    "linear_attn.in_proj_a.weight": (30, "gdn_ba"),
    "linear_attn.A_log": (23, "ssm_a_inv"),
    "linear_attn.dt_bias": (24, "gdn_vec32"),
    "linear_attn.conv1d.weight": (21, "gdn_conv1d"),
    "linear_attn.norm.weight": (25, None),
    "linear_attn.out_proj.weight": (26, "gdn_out"),
    "self_attn.q_proj.weight": (40, None),
    "self_attn.k_proj.weight": (41, None),
    "self_attn.v_proj.weight": (42, None),
    "self_attn.q_norm.weight": (43, "norm_sub1"),
    "self_attn.k_norm.weight": (44, "norm_sub1"),
    "self_attn.o_proj.weight": (45, None),
    "self_attn.indexer.index_qk_proj.weight": (46, "idx_qk"),
    "self_attn.indexer.q_layernorm.weight": (48, "norm_sub1"),
    "self_attn.indexer.k_layernorm.weight": (49, "norm_sub1"),
    "ple.key_proj.weight": (60, None),
    "ple.value_proj.weight": (61, None),
    "ple.norm_key.weight": (62, "norm_sub1"),
    "ple.norm_query.weight": (63, "norm_sub1"),
    "ple.conv1d.weight": (64, "conv1d"),
    "ple.norm_conv.weight": (65, "norm_sub1"),
    "mlp.gate.weight": (70, None),
    "mlp.shared_expert_gate.weight": (71, "unsq0"),
    "mlp.shared_expert.gate_proj.weight": (72, None),
    "mlp.shared_expert.up_proj.weight": (73, None),
    "mlp.shared_expert.down_proj.weight": (74, None),
    "mlp.experts.gate_up_proj": (-1, "exp_gu"),
    "mlp.experts.down_proj": (-1, "exp_dn"),
}


class Q4RMCheckpoint:
    """Drop-in replacement for `fitq.convert.ckpt.Checkpoint` backed by exact `.q4rm` weights."""

    def __init__(self, base_ck, q4rm: Q4RMReader):
        self._base = base_ck
        self._q4rm = q4rm
        self.path = base_ck.path
        self.map = base_ck.map
        self._exp_cache_layer = -1
        self._exp_cache_gu: np.ndarray | None = None
        self._exp_cache_dn: np.ndarray | None = None

    def has(self, name: str) -> bool:
        return self._base.has(name)

    def names(self, prefix: str = "") -> list[str]:
        return self._base.names(prefix)

    def shape(self, name: str):
        return self._base.shape(name)

    def dtype(self, name: str):
        return self._base.dtype(name)

    def memmap(self, name: str):
        return self._base.memmap(name)

    def blockfp(self, name: str):
        return None

    def __getattr__(self, attr: str):
        return getattr(self._base, attr)

    def _apply_xform(self, lid: int, tid: int, xform: str | None) -> torch.Tensor:
        if xform == "exp_gu":
            if self._exp_cache_layer != lid:
                self._exp_cache_gu, self._exp_cache_dn = self._q4rm.dequant_layer_experts(lid)
                self._exp_cache_layer = lid
            return torch.from_numpy(self._exp_cache_gu)
        if xform == "exp_dn":
            if self._exp_cache_layer != lid:
                self._exp_cache_gu, self._exp_cache_dn = self._q4rm.dequant_layer_experts(lid)
                self._exp_cache_layer = lid
            arr = self._exp_cache_dn
            self._exp_cache_layer = -1
            self._exp_cache_gu = None
            self._exp_cache_dn = None
            return torch.from_numpy(arr)
        if xform == "idx_qk":
            q = self._q4rm.dequant_tensor(lid, 46)
            k = self._q4rm.dequant_tensor(lid, 47)
            return torch.from_numpy(np.concatenate([q, k], axis=0))

        arr = self._q4rm.dequant_tensor(lid, tid)
        gdn_tiled = (self._q4rm.flags & 1) == 0
        if xform == "norm_sub1":
            if not self._q4rm.norm_plus_one:
                arr = arr - np.float32(1.0)
        elif xform == "conv1d":
            arr = arr[:, None, :]
        elif xform == "gdn_conv1d":
            arr = arr[:, None, :]
            if gdn_tiled:
                arr = arr.copy()
                arr[4096:] = _untile_vhead_rows(arr[4096:], 128)
        elif xform == "gdn_qkv":
            if gdn_tiled:
                arr = arr.copy()
                arr[4096:] = _untile_vhead_rows(arr[4096:], 128)
        elif xform == "gdn_z":
            if gdn_tiled:
                arr = _untile_vhead_rows(arr, 128)
        elif xform == "gdn_ba":
            if gdn_tiled:
                arr = _untile_vhead_rows(arr, 1)
        elif xform == "gdn_vec32":
            if gdn_tiled:
                arr = _untile_vhead_rows(arr, 1)
        elif xform == "gdn_out":
            if gdn_tiled:
                arr = _untile_vhead_cols(arr, 128)
        elif xform == "ssm_a_inv":
            if self._q4rm.ssm_a_negated:
                arr = np.log(np.clip(-arr.astype(np.float64), 1e-30, None)).astype(np.float32)
            if gdn_tiled:
                arr = _untile_vhead_rows(arr, 1)
        elif xform == "unsq0":
            arr = arr[None, :]
        return torch.from_numpy(arr)

    def get(self, name: str) -> torch.Tensor:
        if name in _GLOBAL_MAP:
            tid, xform = _GLOBAL_MAP[name]
            return self._apply_xform(0xFFFF, tid, xform)
        pfx = "model.language_model.layers."
        if name.startswith(pfx):
            rest = name[len(pfx) :]
            lid_s, sub = rest.split(".", 1)
            lid = int(lid_s)
            if sub in _LAYER_MAP:
                tid, xform = _LAYER_MAP[sub]
                return self._apply_xform(lid, tid, xform)
        return self._base.get(name)


def patch_arch_engram_q4e2(arch, q4e2: Q4E2EngramReader):
    """Monkeypatch Layer-1 NGram._fetch_tensor on Qwen4ExpArch to decode exact shipped `.q4e2` rows."""
    ng = arch.ngram(1)
    ng._fetch_tensor = q4e2.fetch_rows
    ng.clear_cache()
    return ng
