#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""merge_v4_fitq_q4rm.py — Streaming Harmony Quant v4 (FITQ 1.0 FTQ1 / FITQ32) `.q4rm` Splicer.

Reuses a verified v2 `.q4rm` prefix (default `hw_quant/out_v2/qwen4_rm11_A_iq_v2.q4rm`, or
`qwen4_rm11_W4_max_v2.q4rm` for the HQ 10G pack):
  - Resident dense weights (`W6_G64` / `HC=8b` / BF16 routers / `kv_v_center`)
  - `output.weight` (`tid=2`, optionally replaced via `--lm-head-sidecar <file.q4sc>` + `.json`
    while preserving sibling `W1_SIGN` shortlist `tid=6` & `rnorm` `tid=7` descriptors verbatim!)
  - Exact BF16 `O_DIRECT` `token_embd.weight` (`tid=1`, shifted cleanly to 4 KiB page boundary)
  - Optional `blk.40` MTP region (copied & shifted from base, or spliced via `--mtp-fitq`)

Splices 40 per-layer FITQ 1.0 files (`layer_00.pt .. layer_39.pt`, or `.npz` fallback) into
self-contained 128B-header `"FTQ1"` blobs transposed to `Q4_LAYOUT_HVX_FITQ32 = 7`:
  - Canonical input tiles: `[n_rows/16, n_cols/16, W_c]` `uint32` (or `int32` bit-view), where
    `W_c` in `{16: t2 (qt=60), 20: t2p5 (qt=61), 24: t3 (qt=62), 32: t4 (qt=63)}`.
  - Transposed super-tile stream (`r_bands = n_rows // 512`, `kt = n_cols // 16`):
      `arr.reshape(r_bands, 32, kt, W_c).transpose(0, 2, 3, 1)` contiguous little-endian `<u4`.
  - Section layout inside each matrix blob (all offsets relative to FTQ1 header, 128B-aligned):
      `tiles_off = 128`, `srow_off`, `insign_off` (0 if absent), `outsign_off` (0 if absent).
  - Expert record layout (each matrix 128B-aligned; whole record 4 KiB page-aligned):
      `t2` expert (`gate 263,552 + up 263,552 + down 266,752 = 793,856 B`) -> `776 KiB` exact!
      `t4-down` expert (`1,056,000 B`)                                    -> `1,032 KiB` exact!

Expected `layer_LL.pt` / `.npz` schema (flexible alias keys supported):
  - `gate`          : `[256, 32, 128, W_c]` u32/i32 (aliases: `gate_words`, `gate_t2`, `w_gate`)
  - `up`            : `[256, 32, 128, W_c]` u32/i32 (aliases: `up_words`, `up_t2`, `w_up`)
  - `dn_t2`         : `[256, 128, 32, W_c]` u32/i32 (aliases: `down_t2`, `dn`, `down`, `dn_words`)
  - `dn_t4_indices` : optional `[k]` int expert indices promoted to `t4` (alias: `t4_indices`)
  - `dn_t4_words`   : optional `[k, 128, 32, 32]` u32/i32 `t4` down tiles (alias: `t4_words`)
  - `s_row_gate`    : `[256, 512]` float16 (aliases: `srow_gate`, `s_gate`)
  - `s_row_up`      : `[256, 512]` float16 (aliases: `srow_up`, `s_up`)
  - `s_row_dn`      : `[256, 2048]` float16 (aliases: `s_row_down`, `srow_dn`, `s_dn`)
  - `in_signs_gu`   : `[256]` (shared/layer) or `[256, 256]` u8 bitmask (or ±1 vec `[2048]`)
  - `in_signs_dn`   : `[256, 64]` u8 bitmask (or ±1 `[256, 512]`)
  - `out_signs_dn`  : `[256, 256]` u8 bitmask (or ±1 `[256, 2048]`; per-expert per FITQ Issue #1!)
  - `out_signs_gu`  : optional `[256, 64]` u8 (or separate `out_signs_gate` / `out_signs_up`)
  - Optional metadata scalars: `rot_in` (512), `rot_in_gu`, `rot_in_dn`, `rot_out` (128),
    `rot_out_gu` (1), `rot_out_dn` (128), `unit_t2` (0.018788149), `unit_t2p5` (0.020539),
    `unit_t3` (0.020900), `unit_t4` (0.12019884), `post_sv` (True).

NOTE: `include/q4_format.h:245-260` lists fields totaling 44 B + `reserved[80]` = 124 B before
its 128 B `_Static_assert`. This script writes the exact fields at byte offsets `0..43` padded
with 84 zero bytes (`<I4H2Ifi4I84s` = 128 B exact, matching `tiles_off = 128`).

Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 / CC-BY-4.0.
Never modifies `hw_quant/out/`, `hw_quant/out_v2/`, `hw_quant/out_v3/`, or `hw_quant/v3/`.

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
REPO_ROOT = HW_QUANT_DIR.parent

DEFAULT_BASE_Q4RM = HW_QUANT_DIR / "out_v2" / "qwen4_rm11_A_iq_v2.q4rm"
DEFAULT_V4_DIR = THIS_DIR / "out_ram95g"
DEFAULT_OUT_Q4RM = HW_QUANT_DIR / "out_v4" / "qwen4_rm11_V4_fitq_ram95g.q4rm"

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096

Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6
Q4_EFLAG_FWHT_GATE_UP = 1 << 4
Q4_EFLAG_FWHT_DOWN = 1 << 5
Q4_EFLAG_FWHT_SIGNS = 1 << 6
Q4_EFLAG_IS_MTP_EXPERT = 1 << 7
Q4_EFLAG_PIN_HINT = 1 << 8

Q4_QT_HVX_FITQ_T2 = 60
Q4_QT_HVX_FITQ_T2P5 = 61
Q4_QT_HVX_FITQ_T3 = 62
Q4_QT_HVX_FITQ_T4 = 63
Q4_QT_HVX_P12_BF16 = 64
Q4_LAYOUT_HVX_FITQ32 = 7
Q4_LAYOUT_HVX_P12 = 8
Q4_P12_MAT_MAGIC = 0x42323150  # "P12B" little-endian

Q4_FITQ_MAT_MAGIC = 0x31515446  # "FTQ1" little-endian
Q4_FITQ_FLAG_IN_SIGNS = 1 << 0
Q4_FITQ_FLAG_OUT_SIGNS = 1 << 1
Q4_FITQ_FLAG_POST_SV = 1 << 2

# Exact C11 packed formats matching include/q4_format.h (128 B each; audit = 32 B)
_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_AUDIT_FMT = "<6Iff"
_FTQ1_HDR_FMT = "<I4H2Ifi4I84s"  # offsets 0..43 exact match to q4_fitq_mat_hdr_t + 84 zero bytes = 128 B
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_AUDIT_FMT) == 32
assert struct.calcsize(_FTQ1_HDR_FMT) == 128

# Map tile word count W_c -> (code_id, qtype, c256, default_unit_f32, name)
# Bit-exact IEEE-754 parity with hw_quant/v4/fitq_ref.h & Morrowmake/fitq v1.0.4 (5c79229ec6):
#   t2=0x3C99E99B, t2p5=0x3CA84241, t3=0x3CAB35F1, t4=0x3DF62ACF
WC_TO_SPEC: Dict[int, Tuple[int, int, int, float, str]] = {
    16: (0, Q4_QT_HVX_FITQ_T2,   32347, 0.018788149145457823, "t2"),
    20: (1, Q4_QT_HVX_FITQ_T2P5, 32347, 0.020539404824376106, "t2p5"),
    24: (2, Q4_QT_HVX_FITQ_T3,   32347, 0.020899744704365730, "t3"),
    32: (3, Q4_QT_HVX_FITQ_T4,    7296, 0.120198838412761690, "t4"),
}
CODE_TO_WC = {0: 16, 1: 20, 2: 24, 3: 32}
NAME_TO_WC = {"t2": 16, "t2p5": 20, "t3": 24, "t4": 32}

Q4_QT_BF16 = 2
Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42
Q4_LAYOUT_ROW_MAJOR = 3
Q4_TID_PLE_KEY = 60
Q4_TID_PLE_VALUE = 61

V4_QT_NAMES = {
    50: "FNT4_512", 51: "FNT5_512", 52: "FNT6_512", 53: "FNT7_512", 54: "FNT8_512",
    55: "HVX_FNTI8_4_512", 56: "HVX_FNTI8_5_512", 57: "HVX_FNTI8_6_512",
    58: "HVX_FNTI8_7_512", 59: "HVX_FNTI8_8_512",
    60: "HVX_FITQ_T2", 61: "HVX_FITQ_T2P5", 62: "HVX_FITQ_T3", 63: "HVX_FITQ_T4",
}

IMMUTABLE_DIRS = (
    (HW_QUANT_DIR / "out").resolve(),
    (HW_QUANT_DIR / "out_v2").resolve(),
    (HW_QUANT_DIR / "out_v3").resolve(),
    (HW_QUANT_DIR / "v3").resolve(),
)


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def recompute_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    crc = zlib.crc32(hdr[:4096]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 24, crc)
    return crc


def copy_range(src, dst, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> None:
    src.seek(offset)
    rem = nbytes
    while rem > 0:
        buf = src.read(min(chunk, rem))
        if not buf:
            raise EOFError(f"Unexpected EOF copying {nbytes} B from offset {offset} ({rem} B left)")
        dst.write(buf)
        rem -= len(buf)


def crc32_file(path: Path, offset: int, nbytes: int, chunk: int = 16 * 1024 * 1024) -> int:
    crc = 0
    with open(path, "rb") as f:
        f.seek(offset)
        rem = nbytes
        while rem > 0:
            buf = f.read(min(chunk, rem))
            if not buf:
                raise EOFError(f"Unexpected EOF computing CRC32 of {path}")
            crc = zlib.crc32(buf, crc)
            rem -= len(buf)
    return crc & 0xFFFFFFFF


# =============================================================================
# 1. FTQ1 Header + FITQ_TILE32 Transpose & FP16 Scale Audit
# =============================================================================

def ftq1_matrix_layout(n_rows: int, n_cols: int, w_c: int, has_in: bool, has_out: bool) -> Tuple[int, int, int, int, int]:
    """Return exact 128B-aligned (tiles_off, srow_off, insign_off, outsign_off, total_bytes)."""
    assert n_rows > 0 and n_rows % 512 == 0, f"n_rows={n_rows} must be a multiple of 512"
    assert n_cols > 0 and n_cols % 16 == 0, f"n_cols={n_cols} must be a multiple of 16"
    assert w_c in WC_TO_SPEC, f"Unsupported FITQ tile word count W_c={w_c}"
    tiles_off = 128
    tiles_bytes = (n_rows // 16) * (n_cols // 16) * w_c * 4
    srow_off = align_up(tiles_off + tiles_bytes, Q4_ALIGN_VEC)
    cur = srow_off + n_rows * 2
    if has_in:
        insign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = insign_off + (n_cols // 8)
    else:
        insign_off = 0
    if has_out:
        outsign_off = align_up(cur, Q4_ALIGN_VEC)
        cur = outsign_off + (n_rows // 8)
    else:
        outsign_off = 0
    return tiles_off, srow_off, insign_off, outsign_off, align_up(cur, Q4_ALIGN_VEC)


def transpose_to_fitq32(tiles_u32: np.ndarray) -> np.ndarray:
    """Transpose canonical [n_rows/16, n_cols/16, W_c] u32 -> [r_bands, kt, W_c, 32] LE <u4."""
    assert tiles_u32.ndim == 3, f"Expected 3D [nt_r, nt_c, W_c], got {tiles_u32.shape}"
    nt_r, kt, w_c = tiles_u32.shape
    assert nt_r % 32 == 0, f"nt_r={nt_r} must be a multiple of 32 (n_rows multiple of 512)"
    r_bands = nt_r // 32
    arr = tiles_u32.view(np.uint32) if tiles_u32.dtype == np.int32 else np.asarray(tiles_u32, dtype=np.uint32)
    t32 = arr.reshape(r_bands, 32, kt, w_c).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(t32, dtype="<u4")


def audit_srow_f16(srow_u16: np.ndarray) -> Tuple[int, int, int, int, int, float, float]:
    """Return (nan, inf, ovf, sub, zero, min_abs_nz, max_abs) for raw IEEE-754 float16 uint16."""
    u = np.asarray(srow_u16, dtype=np.uint16).ravel()
    exp = (u >> np.uint16(10)) & np.uint16(0x1F)
    frac = u & np.uint16(0x3FF)
    nan_c = int(np.sum((exp == 31) & (frac != 0)))
    inf_c = int(np.sum((exp == 31) & (frac == 0)))
    ovf_c = int(np.sum((u & np.uint16(0x7FFF)) == 0x7BFF))
    sub_c = int(np.sum((exp == 0) & (frac != 0)))
    zero_c = int(np.sum((exp == 0) & (frac == 0)))
    if nan_c or inf_c:
        raise ValueError(f"FITQ s_row_f16 contains invalid values: nan={nan_c}, inf={inf_c}!")
    vals = np.abs(u.view(np.float16).astype(np.float32))
    nz = vals[vals > 0.0]
    mn = float(nz.min()) if nz.size > 0 else float("inf")
    mx = float(vals.max()) if vals.size > 0 else 0.0
    return nan_c, inf_c, ovf_c, sub_c, zero_c, mn, mx


def pack_sign_bits(arr: np.ndarray, expected_len: int) -> bytes:
    """Normalize packed uint8 bitmask [expected_len/8] or ±1 vector [expected_len] -> bytes."""
    a = np.asarray(arr)
    n_bytes = expected_len // 8
    if a.dtype == np.uint8 and a.size == n_bytes:
        return np.ascontiguousarray(a.ravel(), dtype=np.uint8).tobytes()
    if a.size == expected_len:
        bits = (a.ravel().astype(np.float32) < 0.0).astype(np.uint8)
        return np.packbits(bits, bitorder="little").tobytes()
    raise ValueError(f"Bad sign array shape={a.shape} dtype={a.dtype} for expected_len={expected_len}")


def build_ftq1_blob(
    tiles_u32: np.ndarray,
    s_row_f16: np.ndarray,
    *,
    in_signs: Optional[np.ndarray],
    out_signs: Optional[np.ndarray],
    rot_in: int,
    rot_out: int,
    unit_override: Optional[float] = None,
    post_sv: bool = True,
) -> Tuple[bytes, int, Tuple[int, int, int, int, int, float, float]]:
    """Build a self-contained 128B-aligned FTQ1 matrix blob. Returns (blob, qtype, audit)."""
    nt_r, kt, w_c = tiles_u32.shape
    n_rows, n_cols = nt_r * 16, kt * 16
    code_id, qtype, c256, def_unit, _ = WC_TO_SPEC[w_c]
    unit_f32 = float(def_unit if unit_override is None else unit_override)

    sr = np.asarray(s_row_f16)
    if sr.dtype in (np.uint16, np.int16):
        sr_u16 = np.ascontiguousarray(sr.ravel().view(np.uint16), dtype="<u2")
    else:
        sr_f = np.ascontiguousarray(sr.ravel().astype(np.float16))
        sr_u16 = sr_f.view(np.uint16).astype("<u2", copy=False)
    assert sr_u16.size == n_rows, f"s_row len={sr_u16.size} != n_rows={n_rows}"
    aud = audit_srow_f16(sr_u16)

    in_b = pack_sign_bits(in_signs, n_cols) if in_signs is not None else None
    out_b = pack_sign_bits(out_signs, n_rows) if out_signs is not None else None
    flags = 0
    if in_b is not None:
        flags |= Q4_FITQ_FLAG_IN_SIGNS
    if out_b is not None:
        flags |= Q4_FITQ_FLAG_OUT_SIGNS
    if post_sv:
        flags |= Q4_FITQ_FLAG_POST_SV

    tiles_off, srow_off, insign_off, outsign_off, total_b = ftq1_matrix_layout(
        n_rows, n_cols, w_c, in_b is not None, out_b is not None,
    )
    t32_bytes = transpose_to_fitq32(tiles_u32).tobytes()
    buf = bytearray(total_b)
    struct.pack_into(
        _FTQ1_HDR_FMT, buf, 0,
        Q4_FITQ_MAT_MAGIC, code_id, flags, int(rot_in), int(rot_out),
        n_rows, n_cols, unit_f32, c256,
        tiles_off, srow_off, insign_off, outsign_off,
        b"\x00" * 84,
    )
    buf[tiles_off:tiles_off + len(t32_bytes)] = t32_bytes
    sr_bytes = sr_u16.tobytes()
    buf[srow_off:srow_off + len(sr_bytes)] = sr_bytes
    if in_b is not None:
        buf[insign_off:insign_off + len(in_b)] = in_b
    if out_b is not None:
        buf[outsign_off:outsign_off + len(out_b)] = out_b
    return bytes(buf), qtype, aud


# =============================================================================
# 2. Flexible `layer_LL.pt` / `.npz` Loader (CPU-only safe, no GPU required)
# =============================================================================

def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):
        t = x.detach().cpu().contiguous()
        # Handle torch.uint32 cleanly across PyTorch builds where .numpy() may reject uint32
        if str(t.dtype) == "torch.uint32":
            import torch  # noqa: WPS433
            return t.view(torch.int32).numpy().view(np.uint32)
        if str(t.dtype) == "torch.bfloat16":
            return t.float().numpy()
        return t.numpy()
    return np.asarray(x)


def _pick(d: Dict[str, Any], names: Sequence[str], required: bool = True, default: Any = None) -> Any:
    for k in names:
        if k in d and d[k] is not None:
            v = d[k]
            if isinstance(v, np.ndarray) and v.ndim == 0 and v.dtype == object and v.item() is None:
                continue
            return v
    if required:
        raise KeyError(f"Missing required key (tried {list(names)}); present keys={sorted(d.keys())}")
    return default


def _scalar(d: Dict[str, Any], names: Sequence[str], default: Any) -> Any:
    v = _pick(d, names, required=False, default=None)
    if v is None:
        return default
    if hasattr(v, "item"):
        return v.item()
    return v


def find_layer_path(v4_dir: Path, layer_id: int) -> Path:
    cands = [
        v4_dir / f"layer_{layer_id:02d}.pt",
        v4_dir / f"layer_{layer_id:02d}.npz",
        v4_dir / f"layer_{layer_id}.pt",
        v4_dir / f"layer_{layer_id}.npz",
    ]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Missing FITQ layer {layer_id} in {v4_dir} (tried {[c.name for c in cands]})")


def load_layer_dict(path: Path) -> Dict[str, Any]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    import torch  # noqa: WPS433
    obj = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise TypeError(f"{path}: expected dict, got {type(obj).__name__}")
    return obj


def _collect_proj_overrides(
    raw: Dict[str, Any],
    proj_prefixes: Sequence[str],
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Collect sparse per-expert code overrides (t2p5/t3/t4) for gate, up, or down."""
    w_map: Dict[int, np.ndarray] = {}
    s_map: Dict[int, np.ndarray] = {}
    # 1. Explicit per-expert list/dict containers (v2 schema: e.g. gate_by_code / dn_by_code)
    for pref in proj_prefixes:
        by_code = raw.get(f"{pref}_by_code")
        if isinstance(by_code, dict):
            for _, item in by_code.items():
                if not isinstance(item, dict):
                    continue
                idxs = _to_np(item["indices"]).ravel().tolist()
                ws = _to_np(item["words"])
                ss = _to_np(item["scales"]) if item.get("scales") is not None else None
                for j, ei in enumerate(idxs):
                    w_map[int(ei)] = ws[j]
                    if ss is not None:
                        s_map[int(ei)] = ss[j]
    # 2. Flat sparse keys (v1 & v2 .npz/.pt friendly): e.g. dn_t4_indices / gate_t4_words / up_t3_indices
    for cname in ("t2p5", "t3", "t4"):
        idx_keys = [f"{p}_{cname}_indices" for p in proj_prefixes]
        w_keys = [f"{p}_{cname}_words" for p in proj_prefixes] + [f"{p}_{cname}" for p in proj_prefixes]
        s_keys = [f"{p}_{cname}_scales" for p in proj_prefixes]
        if proj_prefixes[0] == "dn" and cname == "t4":
            idx_keys.append("t4_indices")
            w_keys.append("t4_words")
            s_keys.append("t4_scales")
        idx_v = _pick(raw, idx_keys, required=False)
        w_v = _pick(raw, w_keys, required=False)
        s_v = _pick(raw, s_keys, required=False)
        if idx_v is not None and w_v is not None:
            idxs = _to_np(idx_v).ravel().tolist()
            ws = _to_np(w_v)
            ss = _to_np(s_v) if s_v is not None else None
            assert len(idxs) == ws.shape[0], f"{proj_prefixes[0]}_{cname}: len(indices)={len(idxs)} != words[0]={ws.shape[0]}"
            if ss is not None:
                assert len(idxs) == ss.shape[0], f"{proj_prefixes[0]}_{cname}: len(indices)={len(idxs)} != scales[0]={ss.shape[0]}"
            for j, ei in enumerate(idxs):
                w_map[int(ei)] = ws[j]
                if ss is not None:
                    s_map[int(ei)] = ss[j]
    return w_map, s_map


def _get_expert_mat(base_obj: Any, ov_map: Dict[int, np.ndarray], e: int) -> np.ndarray:
    if e in ov_map:
        return ov_map[e]
    if isinstance(base_obj, (list, tuple)):
        return _to_np(base_obj[e])
    return base_obj[e]


def iter_packed_experts(path: Path) -> Tuple[List[Tuple[bytes, int, int, int, int, int, int, int, int, Tuple[int, ...]]], dict]:
    """Load one layer file (256 experts) with independent per-expert gate/up/down code_id support."""
    raw = load_layer_dict(path)
    gate_raw = _pick(raw, ("gate_experts", "gate", "gate_words", "gate_t2", "w_gate", "gate_proj"))
    up_raw = _pick(raw, ("up_experts", "up", "up_words", "up_t2", "w_up", "up_proj"))
    dn_raw = _pick(raw, ("dn_experts", "down_experts", "dn_t2", "dn_t2_words", "down_t2", "dn", "down", "dn_words", "down_words", "down_proj"))
    gate = gate_raw if isinstance(gate_raw, (list, tuple)) else _to_np(gate_raw)
    up = up_raw if isinstance(up_raw, (list, tuple)) else _to_np(up_raw)
    dn_base = dn_raw if isinstance(dn_raw, (list, tuple)) else _to_np(dn_raw)
    sr_g = _to_np(_pick(raw, ("s_row_gate", "gate_scales", "srow_gate", "s_gate")))
    sr_u = _to_np(_pick(raw, ("s_row_up", "up_scales", "srow_up", "s_up")))
    sr_d = _to_np(_pick(raw, ("s_row_dn", "dn_t2_scales", "dn_scales", "s_row_down", "srow_dn", "s_dn")))
    in_gu = _pick(raw, ("in_signs_gu", "insigns_gu"), required=False)
    in_dn = _pick(raw, ("in_signs_dn", "in_signs_down", "insigns_dn"), required=False)
    out_dn = _pick(raw, ("out_signs_dn", "out_signs_down", "outsigns_dn"), required=False)
    out_gu = _pick(raw, ("out_signs_gu", "outsigns_gu"), required=False)
    out_g = _pick(raw, ("out_signs_gate",), required=False)
    out_u = _pick(raw, ("out_signs_up",), required=False)

    in_gu_np = _to_np(in_gu) if in_gu is not None else None
    in_dn_np = _to_np(in_dn) if in_dn is not None else None
    out_dn_np = _to_np(out_dn) if out_dn is not None else None
    out_g_np = _to_np(out_g if out_g is not None else out_gu) if (out_g is not None or out_gu is not None) else None
    out_u_np = _to_np(out_u if out_u is not None else out_gu) if (out_u is not None or out_gu is not None) else None

    g_ov_w, g_ov_s = _collect_proj_overrides(raw, ("gate", "g"))
    u_ov_w, u_ov_s = _collect_proj_overrides(raw, ("up", "u"))
    d_ov_w, d_ov_s = _collect_proj_overrides(raw, ("dn", "down"))

    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}
    def _meta_scalar(keys, default):
        v = _scalar(raw, keys, None)
        if v is None and meta:
            v = _scalar(meta, keys, None)
        return default if v is None else v

    n_exp = len(gate)
    assert n_exp == 256 and len(up) == 256 and len(dn_base) == 256, f"{path}: expected 256 experts"
    rot_in_def = int(_meta_scalar(("rot_in",), 512))
    rot_out_def = int(_meta_scalar(("rot_out",), 128))
    rot_in_gu = int(_meta_scalar(("rot_in_gu",), rot_in_def))
    rot_in_dn = int(_meta_scalar(("rot_in_dn",), rot_in_def))
    rot_out_gu = int(_meta_scalar(("rot_out_gu",), 128 if out_g_np is not None else 1))
    rot_out_dn = int(_meta_scalar(("rot_out_dn",), rot_out_def if out_dn_np is not None else 1))
    post_sv = bool(_meta_scalar(("post_sv", "has_post_ldlq_sv"), True))
    unit_map = {
        16: _meta_scalar(("unit_t2",), None),
        20: _meta_scalar(("unit_t2p5",), None),
        24: _meta_scalar(("unit_t3",), None),
        32: _meta_scalar(("unit_t4",), None),
    }

    in_gu_shared = in_gu_np is not None and in_gu_np.ndim == 1
    out_list = []
    proj_code_counts: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}
    t4_dn_cnt = 0
    t4_tot_cnt = 0
    for e in range(n_exp):
        gw = _get_expert_mat(gate, g_ov_w, e)
        uw = _get_expert_mat(up, u_ov_w, e)
        dw = _get_expert_mat(dn_base, d_ov_w, e)
        for pname, mat in (("gate", gw), ("up", uw), ("down", dw)):
            cname = WC_TO_SPEC[int(mat.shape[2])][4]
            proj_code_counts[pname][cname] = proj_code_counts[pname].get(cname, 0) + 1
            if cname == "t4":
                t4_tot_cnt += 1
                if pname == "down":
                    t4_dn_cnt += 1
        sg_in = in_gu_np if in_gu_shared else (in_gu_np[e] if in_gu_np is not None else None)
        sg_og = out_g_np[e] if (out_g_np is not None and out_g_np.ndim == 2) else out_g_np
        sg_ou = out_u_np[e] if (out_u_np is not None and out_u_np.ndim == 2) else out_u_np
        sd_in = in_dn_np[e] if in_dn_np is not None else None
        sd_out = out_dn_np[e] if out_dn_np is not None else None

        sg_row = g_ov_s[e] if e in g_ov_s else sr_g[e]
        su_row = u_ov_s[e] if e in u_ov_s else sr_u[e]
        sd_row = d_ov_s[e] if e in d_ov_s else sr_d[e]

        bg, gq, ag = build_ftq1_blob(gw, sg_row, in_signs=sg_in, out_signs=sg_og,
                                     rot_in=rot_in_gu, rot_out=rot_out_gu,
                                     unit_override=unit_map.get(int(gw.shape[2])), post_sv=post_sv)
        bu, uq, au = build_ftq1_blob(uw, su_row, in_signs=sg_in, out_signs=sg_ou,
                                     rot_in=rot_in_gu, rot_out=rot_out_gu,
                                     unit_override=unit_map.get(int(uw.shape[2])), post_sv=post_sv)
        bd, dq, ad = build_ftq1_blob(dw, sd_row, in_signs=sd_in, out_signs=sd_out,
                                     rot_in=rot_in_dn, rot_out=rot_out_dn,
                                     unit_override=unit_map.get(int(dw.shape[2])), post_sv=post_sv)
        gb, ub, db = len(bg), len(bu), len(bd)
        assert gb % 128 == 0 and ub % 128 == 0 and db % 128 == 0
        pay = gb + ub + db
        tot = align_up(pay, Q4_ALIGN_PAGE)
        rec = bg + bu + bd + (b"\x00" * (tot - pay))
        aud = (
            ag[0] + au[0] + ad[0],
            ag[1] + au[1] + ad[1],
            ag[2] + au[2] + ad[2],
            ag[3] + au[3] + ad[3],
            ag[4] + au[4] + ad[4],
            min(ag[5], au[5], ad[5]),
            max(ag[6], au[6], ad[6]),
        )
        out_list.append((rec, pay, gb, ub, db, gq, uq, dq, rot_in_gu, aud))
    meta_out = {
        "n_t4": t4_dn_cnt, "n_t4_total_mats": t4_tot_cnt,
        "proj_code_counts": proj_code_counts,
        "rot_in_gu": rot_in_gu, "rot_in_dn": rot_in_dn,
        "rot_out_gu": rot_out_gu, "rot_out_dn": rot_out_dn, "post_sv": post_sv,
        "has_in_gu": in_gu_np is not None, "has_in_dn": in_dn_np is not None,
        "has_out_dn": out_dn_np is not None, "has_out_gu": out_g_np is not None,
    }
    return out_list, meta_out


# =============================================================================
# 3. Sidecar `lm_head` Loader (`.q4sc` + sibling `.q4sc.json`)
# =============================================================================

def load_sidecar_entries(q4sc_path: Path) -> List[dict]:
    """Load one or more tensor entries from a `.q4sc` + sibling `.q4sc.json` sidecar."""
    jp = Path(str(q4sc_path) + ".json")
    if not jp.exists():
        raise FileNotFoundError(f"Missing sibling sidecar metadata JSON: {jp}")
    entries = json.loads(jp.read_text(encoding="utf-8"))
    if isinstance(entries, dict):
        entries = [entries]
    actual_sz = q4sc_path.stat().st_size
    out: List[dict] = []
    for raw_e in entries:
        info = dict(raw_e)
        off = int(info.get("offset", 0))
        nb = int(info["nbytes"])
        assert off >= 0 and off + nb <= actual_sz, f"Sidecar range [{off}, {off+nb}) exceeds {actual_sz}"
        sa = info.get("scale_audit", {})
        assert int(sa.get("nan", 0)) == 0 and int(sa.get("inf", 0)) == 0, f"Sidecar scale_audit has NaN/Inf: {sa}"
        info["path"] = q4sc_path
        out.append(info)
    return out


def load_lm_head_sidecar(q4sc_path: Path, *, allow_w4_lm_head: bool = False) -> dict:
    entries = load_sidecar_entries(q4sc_path)
    cand = [e for e in entries if int(e.get("tid", -1)) == 2]
    assert len(cand) == 1, f"Expected 1 tid=2 lm_head entry in {q4sc_path}.json, got {len(cand)}"
    info = cand[0]
    if int(info["fmt_id"]) == Q4_QT_HVX_W4_G64 and not allow_w4_lm_head:
        raise ValueError(
            "Refusing W4_G64 (fmt_id=42) lm_head sidecar per NG-QUANT-03! "
            "Use W6_G64 (fmt_id=41, ~388 MiB) or Q8_G64 (fmt_id=40), or pass --allow-w4-lm-head explicitly."
        )
    return info


def load_dense_sidecars(
    sidecar_paths: Sequence[Path],
    *,
    ple_bf16_sidecar: Optional[Path] = None,
) -> Dict[Tuple[int, int], dict]:
    """Load dense tensor replacement sidecars keyed by (tid, layer_id).
    Supports BF16 ple_proj (tid=60,61 layer=1), BF16/Q8 HC (tid=11..19), or any dense tensor."""
    merged: Dict[Tuple[int, int], dict] = {}
    all_paths = list(sidecar_paths)
    if ple_bf16_sidecar is not None:
        all_paths.append(ple_bf16_sidecar)
    for sp in all_paths:
        for e in load_sidecar_entries(sp):
            tid = int(e["tid"])
            lid = int(e.get("layer", 65535))
            if tid in (1, 2, 6, 7):
                continue
            if sp == ple_bf16_sidecar:
                assert tid in (Q4_TID_PLE_KEY, Q4_TID_PLE_VALUE) and lid == 1, (
                    f"--ple-proj-bf16 expects tid in (60,61) layer=1, got tid={tid} layer={lid}"
                )
                assert int(e["fmt_id"]) == Q4_QT_BF16, (
                    f"--ple-proj-bf16 expects Q4_QT_BF16 (fmt_id=2), got fmt_id={e['fmt_id']}"
                )
            merged[(tid, lid)] = e
    return merged


# =============================================================================
# 4. Streaming `.q4rm` Splicer + Structural / FTQ1 Verifier
# =============================================================================

def _check_not_immutable(out_path: Path) -> None:
    res = out_path.resolve()
    for prot in IMMUTABLE_DIRS:
        if res.parent == prot or prot in res.parents:
            raise RuntimeError(f"Refusing to write inside immutable directory {prot}: {res}")


def stream_verify_v4_q4rm(q4rm_path: Path, *, sample_crc: bool = True, crc_stride: int = 1) -> dict:
    """Stream-verify a merged v4 FITQ `.q4rm` (header CRC, segments, alignment, FTQ1 headers, s_row, CRC32)."""
    issues: List[str] = []
    fsz = q4rm_path.stat().st_size
    with open(q4rm_path, "rb") as f:
        hdr = bytearray(f.read(4096))
        if len(hdr) != 4096:
            return {"passed": False, "issues": ["File < 4096 B"]}
        magic, ver, hbytes, mflags, tot_b, hdr_crc, _ = struct.unpack_from("<4IQII", hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != 4096:
            issues.append(f"Bad header magic/ver/bytes: {magic:#x}/{ver:#x}/{hbytes}")
        if tot_b != fsz:
            issues.append(f"total_file_bytes={tot_b} != stat={fsz}")
        chk = bytearray(hdr)
        struct.pack_into("<I", chk, 24, 0)
        if (zlib.crc32(chk) & 0xFFFFFFFF) != hdr_crc:
            issues.append("Header CRC32 mismatch")
        n_layers, n_mtp = struct.unpack_from("<II", hdr, 32)
        max_exp_hdr = struct.unpack_from("<I", hdr, 140)[0]
        avg_bpw = struct.unpack_from("<f", hdr, 172)[0]
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt, edir_off, ecnt, meta_off, meta_b, d_off, d_b, lm_off, lm_b, e_off, e_b, exp_off, exp_b, mtp_off, mtp_b = segs

        for name, off, sz in (("dense", d_off, d_b), ("lm_head", lm_off, lm_b), ("embd", e_off, e_b),
                              ("exp", exp_off, exp_b), ("mtp", mtp_off, mtp_b)):
            if sz > 0:
                if off % 4096 != 0:
                    issues.append(f"segment {name} off={off} not 4 KiB aligned")
                if off + sz > fsz:
                    issues.append(f"segment {name} overflows file ({off+sz} > {fsz})")

        # Verify tensor directory bounds, swizzle_id hygiene, P12B guard tails, dense FTQ1 headers, & tid=2/6/7 in lm_head segment
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)
        lm_tids = {}
        p12_checked = 0
        fitq_dense_checked = 0
        for i in range(tcnt):
            td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
            fo, bs = td[0], td[1]
            d0, d1 = td[2], td[3]
            tid, lid, qt, fwht, lmode, ndims = td[22], td[23], td[24], td[25], td[26], td[27]
            swz = td[32]
            if bs > 0 and fo + bs > fsz:
                issues.append(f"tensor {i} (tid={tid}) overflows file")
            if bs > 0 and fo % 128 != 0:
                issues.append(f"tensor {i} (tid={tid}) not 128B aligned: {fo}")
            if lmode == Q4_LAYOUT_ROW_MAJOR and swz != 0:
                issues.append(f"tensor {i} (tid={tid}, L={lid}) ROW_MAJOR has stale swizzle_id={swz}")
            if lmode == Q4_LAYOUT_HVX_FITQ32 or (Q4_QT_HVX_FITQ_T2 <= qt <= Q4_QT_HVX_FITQ_T4):
                if lmode != Q4_LAYOUT_HVX_FITQ32 or not (Q4_QT_HVX_FITQ_T2 <= qt <= Q4_QT_HVX_FITQ_T4) or ndims != 2 or swz != 0 or bs < 128:
                    issues.append(f"tensor {i} (tid={tid}, L={lid}) invalid FITQ32 dense desc qt={qt} lmode={lmode} nd={ndims} swz={swz} bs={bs}")
                else:
                    f.seek(fo)
                    mh = struct.unpack(_FTQ1_HDR_FMT, f.read(128))
                    if mh[0] != Q4_FITQ_MAT_MAGIC:
                        issues.append(f"tensor {i} (tid={tid}, L={lid}) bad dense FTQ1 magic {mh[0]:#x}")
                    else:
                        cid, flg, ri, ro, nr, nc, unit, c256, toff, soff, ioff, ooff, res = mh[1:]
                        wc = CODE_TO_WC.get(cid, 0)
                        if 60 + cid != qt or nr != d1 or nc != d0 or toff != 128 or wc == 0:
                            issues.append(f"tensor {i} (tid={tid}, L={lid}) dense FTQ1 mismatch cid={cid} qt={qt} shape=({nr},{nc}) dims=({d1},{d0})")
                        else:
                            exp_lay = ftq1_matrix_layout(nr, nc, wc, bool(flg & 1), bool(flg & 2))
                            if (toff, soff, ioff, ooff, bs) != exp_lay:
                                issues.append(f"tensor {i} (tid={tid}, L={lid}) dense FTQ1 layout {(toff,soff,ioff,ooff,bs)} != {exp_lay}")
                            exp_c256, exp_unit = WC_TO_SPEC[wc][2], WC_TO_SPEC[wc][3]
                            if c256 != exp_c256 or struct.pack("<f", unit) != struct.pack("<f", exp_unit):
                                issues.append(f"tensor {i} (tid={tid}, L={lid}) dense FTQ1 c256/unit mismatch")
                            f.seek(fo + soff)
                            sr_u16 = np.frombuffer(f.read(nr * 2), dtype="<u2")
                            if np.any(((sr_u16 >> 10) & 0x1F) == 31):
                                issues.append(f"tensor {i} (tid={tid}, L={lid}) dense FTQ1 s_row has NaN/Inf")
                            fitq_dense_checked += 1
            if qt == Q4_QT_HVX_P12_BF16:
                if lmode != Q4_LAYOUT_HVX_P12 or swz != 0 or bs < 512:
                    issues.append(f"tensor {i} (tid={tid}, L={lid}) invalid P12 desc lmode={lmode} swz={swz} bs={bs}")
                else:
                    f.seek(fo)
                    p12_m, p12_v, p12_fl = struct.unpack("<IHH", f.read(8))
                    f.seek(fo + 40)
                    p12_tot = struct.unpack("<I", f.read(4))[0]
                    f.seek(fo + bs - 128)
                    tail128 = f.read(128)
                    if p12_m != Q4_P12_MAT_MAGIC or p12_v != 1 or p12_tot != bs or any(tail128):
                        issues.append(f"tensor {i} (tid={tid}, L={lid}) invalid P12B header/guard tail")
                    else:
                        p12_checked += 1
            if lm_b > 0 and lm_off <= fo < lm_off + lm_b:
                lm_tids[tid] = (fo, bs, qt, fwht, lmode)

        f.seek(edir_off)
        eraw = f.read(ecnt * 128)
        qtype_hist: Dict[int, int] = {}
        proj_qtype_hist: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}
        size_hist_kib: Dict[int, int] = {}
        pad_waste_bytes = 0
        payload_bytes_tot = 0
        if sample_crc and (mflags & Q4_MODEL_FLAG_HAS_CRC32) == 0:
            issues.append("Q4RM missing mandatory Q4_MODEL_FLAG_HAS_CRC32 flag")
        if crc_stride < 1:
            crc_stride = 1
        max_seen = 0
        ftq_checked = 0
        for i in range(ecnt):
            et = struct.unpack_from(_EDESC_FMT, eraw, i * 128)
            fo, tot, pay, go, gb, uo, ub, do, db = et[0:9]
            gq, uq, dq, fwht_bs, lmode, ebias, frank, eflags, fseed, fprob, ecrc = et[24:35]
            if fo % 4096 != 0 or tot % 4096 != 0:
                issues.append(f"expert {i} unaligned fo={fo} tot={tot}")
            if go != 0 or go % 128 or uo != gb or uo % 128 or do != gb + ub or do % 128 or pay != gb + ub + db or pay > tot:
                issues.append(f"expert {i} bad sub-matrix offsets/alignment")
            if fo + tot > fsz:
                issues.append(f"expert {i} overflows file")
            max_seen = max(max_seen, tot)
            if i < n_layers * 256:
                size_hist_kib[tot // 1024] = size_hist_kib.get(tot // 1024, 0) + 1
                pad_waste_bytes += (tot - pay)
                payload_bytes_tot += pay
                for pname, pq in (("gate", gq), ("up", uq), ("down", dq)):
                    qn = V4_QT_NAMES.get(pq, str(pq))
                    proj_qtype_hist[pname][qn] = proj_qtype_hist[pname].get(qn, 0) + 1
            for q in (gq, uq, dq):
                qtype_hist[q] = qtype_hist.get(q, 0) + 1
            is_mixed = (gq != Q4_QT_HVX_FITQ_T2 or uq != Q4_QT_HVX_FITQ_T2 or dq != Q4_QT_HVX_FITQ_T2)
            if lmode == Q4_LAYOUT_HVX_FITQ32 and (i % 64 == 0 or is_mixed or i == n_layers * 256 - 1):
                for m_off, m_b, m_q, exp_r, exp_c in ((go, gb, gq, 512, 2048), (uo, ub, uq, 512, 2048), (do, db, dq, 2048, 512)):
                    f.seek(fo + m_off)
                    mh = struct.unpack(_FTQ1_HDR_FMT, f.read(128))
                    if mh[0] != Q4_FITQ_MAT_MAGIC:
                        issues.append(f"expert {i} bad FTQ1 magic {mh[0]:#x}")
                        continue
                    cid, flg, ri, ro, nr, nc, unit, c256, toff, soff, ioff, ooff, res = mh[1:]
                    wc = CODE_TO_WC.get(cid, 0)
                    if wc not in WC_TO_SPEC:
                        issues.append(f"expert {i} unknown FTQ1 code_id={cid}")
                        continue
                    if 60 + cid != m_q or nr != exp_r or nc != exp_c or toff != 128:
                        issues.append(f"expert {i} FTQ1 mismatch cid={cid} qt={m_q} shape=({nr},{nc}) toff={toff}")
                    exp_lay = ftq1_matrix_layout(nr, nc, wc, bool(flg & 1), bool(flg & 2))
                    if (toff, soff, ioff, ooff, m_b) != exp_lay:
                        issues.append(f"expert {i} FTQ1 offsets {(toff,soff,ioff,ooff,m_b)} != {exp_lay}")
                    exp_c256, exp_unit = WC_TO_SPEC[wc][2], WC_TO_SPEC[wc][3]
                    if c256 != exp_c256:
                        issues.append(f"expert {i} FTQ1 c256={c256} != {exp_c256}")
                    if struct.pack("<f", unit) != struct.pack("<f", exp_unit):
                        issues.append(f"expert {i} FTQ1 unit={unit:.9f} != canonical {exp_unit:.9f}")
                    f.seek(fo + m_off + soff)
                    sr_u16 = np.frombuffer(f.read(nr * 2), dtype="<u2")
                    exp_f = (sr_u16 >> 10) & 0x1F
                    if np.any(exp_f == 31):
                        issues.append(f"expert {i} FTQ1 s_row has NaN/Inf")
                    ftq_checked += 1
            if sample_crc and (i % crc_stride == 0 or i == ecnt - 1):
                if ecrc == 0:
                    issues.append(f"expert {i} missing mandatory CRC32 (ecrc=0)")
                elif fo + tot <= fsz:
                    f.seek(fo)
                    if (zlib.crc32(f.read(tot)) & 0xFFFFFFFF) != ecrc:
                        issues.append(f"expert {i} CRC32 mismatch")
        if max_seen != max_exp_hdr:
            issues.append(f"max_expert_bytes hdr={max_exp_hdr} != actual={max_seen}")
        if meta_b > 0:
            f.seek(meta_off)
            json.loads(f.read(meta_b).decode("utf-8"))
        aud = struct.unpack_from(_AUDIT_FMT, hdr, 880)
        if aud[0] != 0 or aud[1] != 0:
            issues.append(f"global scale audit nan={aud[0]} inf={aud[1]}")

    return {
        "passed": len(issues) == 0,
        "bytes": fsz,
        "n_layers": n_layers,
        "n_mtp": n_mtp,
        "max_expert_kib": max_seen // 1024,
        "avg_expert_bpw": round(avg_bpw, 4),
        "ftq1_headers_checked": ftq_checked,
        "fitq_dense_tensors_verified": fitq_dense_checked,
        "p12_tensors_verified": p12_checked,
        "lm_head_tids": {str(k): v for k, v in sorted(lm_tids.items())},
        "size_hist_kib": {str(k): v for k, v in sorted(size_hist_kib.items())},
        "page_pad_waste_bytes": pad_waste_bytes,
        "page_pad_waste_pct": round(100.0 * pad_waste_bytes / max(payload_bytes_tot + pad_waste_bytes, 1), 4),
        "proj_qtype_hist": proj_qtype_hist,
        "qtype_hist": {V4_QT_NAMES.get(k, str(k)): v for k, v in sorted(qtype_hist.items())},
        "arm18_hvx_native_only": not any(k in qtype_hist for k in (Q4_QT_HVX_FITQ_T2P5, Q4_QT_HVX_FITQ_T3)),
        "arm24a_hvx_native_4code": all(
            k in (Q4_QT_HVX_FITQ_T2, Q4_QT_HVX_FITQ_T2P5, Q4_QT_HVX_FITQ_T3, Q4_QT_HVX_FITQ_T4)
            for k in qtype_hist if k >= Q4_QT_HVX_FITQ_T2
        ),
        "issues": issues,
    }


def _apply_sidecar_to_tdesc(td: list, new_fo: int, sc: dict, compute_crc: bool) -> None:
    nb = int(sc["nbytes"])
    td[0] = new_fo
    td[1] = nb
    for p in range(6):
        td[6 + p] = 0
        td[12 + p] = 0
    td[12] = nb  # plane_size[0]
    td[18] = int(sc.get("flags", td[18]))
    _fwht_seed = int(sc.get("fwht_seed", 0))
    if (td[18] & (1 << 7)) and _fwht_seed == 0:
        # Q4_TFLAG_FWHT_SIGNS with missing fwht_seed would silently skip Rademacher sign flips in DSP!
        _fwht_seed = 0x5134524D  # Q4_FWHT_SEED_CANONICAL ("Q4RM")
    td[19] = _fwht_seed
    td[20] = crc32_file(sc["path"], int(sc.get("offset", 0)), nb) if compute_crc else 0
    fid = int(sc["fmt_id"])
    is_plain_float = fid in (0, 1, 2)  # F32, F16, BF16
    is_fitq = Q4_QT_HVX_FITQ_T2 <= fid <= Q4_QT_HVX_FITQ_T4
    is_self_hdr = is_fitq or (fid == Q4_QT_HVX_P12_BF16)
    td[24] = fid
    fwht_val = sc.get("fwht", sc.get("fwht_block"))
    td[25] = int(fwht_val) if fwht_val is not None else (0 if (is_plain_float or is_self_hdr) else td[25])
    lmode_val = sc.get("layout_mode")
    if lmode_val is not None:
        td[26] = int(lmode_val)
    elif is_plain_float:
        td[26] = Q4_LAYOUT_ROW_MAJOR
    elif is_fitq:
        td[26] = Q4_LAYOUT_HVX_FITQ32
    td[28] = int(sc.get("n_planes", 1))
    td[29] = int(sc.get("scale_dtype", 0))
    gs_val = sc.get("group_size")
    td[30] = int(gs_val) if gs_val is not None else (1 if (is_plain_float or is_self_hdr) else td[30])
    eb_val = sc.get("scale_exp_bias")
    td[31] = int(eb_val) if eb_val is not None else (0 if (is_plain_float or is_self_hdr) else td[31])
    swz_val = sc.get("swizzle_id")
    td[32] = int(swz_val) if swz_val is not None else (0 if (is_plain_float or is_self_hdr) else (5 if td[26] == 5 else td[32]))


def merge_v4(
    base_q4rm: Path,
    v4_dir: Path,
    out_q4rm: Path,
    *,
    lm_head_sidecar: Optional[Path] = None,
    ple_bf16_sidecar: Optional[Path] = None,
    dense_sidecars: Sequence[Path] = (),
    allow_w4_lm_head: bool = False,
    mtp_fitq: Optional[Path] = None,
    profile_label: str = "Q4-RM11-FITQ-V4-v104",
    compute_crc: bool = True,
    pin_budget_gib: float = 8.0,
    dry_run: bool = False,
    dry_run_t4_count: int = 1024,
) -> dict:
    if not dry_run:
        _check_not_immutable(out_q4rm)
    sc = load_lm_head_sidecar(lm_head_sidecar, allow_w4_lm_head=allow_w4_lm_head) if lm_head_sidecar is not None else None
    dense_ov = load_dense_sidecars(dense_sidecars, ple_bf16_sidecar=ple_bf16_sidecar)

    with open(base_q4rm, "rb") as fb:
        hdr = bytearray(fb.read(4096))
        magic, ver, hbytes, mflags, old_tot, _, _ = struct.unpack_from("<4IQII", hdr, 0)
        assert magic == Q4_MAGIC_RM and ver == Q4_FORMAT_VERSION and hbytes == 4096
        n_layers, n_mtp = struct.unpack_from("<II", hdr, 32)
        segs = list(struct.unpack_from("<16Q", hdr, 192))
        (tdir_off, tcnt, edir_off, ecnt, old_meta_off, old_meta_b,
         d_off, old_d_b, old_lm_off, old_lm_b, old_e_off, old_e_b, old_exp_off, old_exp_b,
         old_mtp_off, old_mtp_b) = segs
        assert old_exp_off % 4096 == 0 and d_off < old_lm_off < old_exp_off

        fb.seek(tdir_off)
        old_traw = bytearray(fb.read(tcnt * 128))
        fb.seek(edir_off)
        old_eraw = bytearray(fb.read(ecnt * 128))

        # Plan dense segment rebuild if any dense sidecars (e.g. BF16 ple_proj, BF16 HC) are requested
        dense_plan: List[Tuple[int, int, int, Optional[dict]]] = []  # (td_idx, old_fo, new_fo, sc_or_None)
        matched_dense: set = set()
        if dense_ov:
            dense_items = []
            for i in range(tcnt):
                fo_i, bs_i = struct.unpack_from("<QQ", old_traw, i * 128)
                tid_i, lid_i = struct.unpack_from("<HH", old_traw, i * 128 + 96)
                if bs_i > 0 and d_off <= fo_i < d_off + old_d_b:
                    dense_items.append((fo_i, i, bs_i, tid_i, lid_i))
            dense_items.sort(key=lambda x: x[0])
            cur_d = d_off
            for fo_i, i, bs_i, tid_i, lid_i in dense_items:
                ov = dense_ov.get((tid_i, lid_i))
                if ov is not None:
                    matched_dense.add((tid_i, lid_i))
                ov_page = ov is not None and bool(int(ov.get("flags", 0)) & (1 << 4))
                align_req = Q4_ALIGN_PAGE if (ov_page or (fo_i % Q4_ALIGN_PAGE == 0 and ov is None and bs_i >= 4096)) else Q4_ALIGN_VEC
                cur_d = align_up(cur_d, align_req)
                new_bs = int(ov["nbytes"]) if ov is not None else bs_i
                dense_plan.append((i, fo_i, cur_d, ov))
                cur_d += new_bs
            missing_ov = sorted(set(dense_ov.keys()) - matched_dense)
            assert not missing_ov, f"Dense sidecar (tid, layer) not found in base dense segment: {missing_ov}"
            new_d_b = align_up(cur_d - d_off, Q4_ALIGN_PAGE)
        else:
            new_d_b = old_d_b

        new_lm_off = align_up(d_off + new_d_b, Q4_ALIGN_PAGE)
        delta_lm_base = new_lm_off - old_lm_off

        # Locate tid=2 output.weight if lm_head sidecar splice requested
        lm_td_idx = -1
        old_lm_w_off = old_lm_w_b = old_lm_tail_off = old_lm_tail_b = 0
        if sc is not None:
            for i in range(tcnt):
                tid, lid = struct.unpack_from("<HH", old_traw, i * 128 + 96)
                if tid == 2 and lid == 65535:
                    lm_td_idx = i
                    old_lm_w_off, old_lm_w_b = struct.unpack_from("<QQ", old_traw, i * 128)
                    break
            assert lm_td_idx >= 0 and old_lm_w_off == old_lm_off, f"Base tid=2 must start at lm_off={old_lm_off}"
            sib_offs = []
            for i in range(tcnt):
                fo, bs = struct.unpack_from("<QQ", old_traw, i * 128)
                if i != lm_td_idx and bs > 0 and old_lm_off <= fo < old_lm_off + old_lm_b:
                    sib_offs.append(fo)
            old_lm_tail_off = min(sib_offs) if sib_offs else (old_lm_off + old_lm_b)
            old_lm_tail_b = (old_lm_off + old_lm_b) - old_lm_tail_off
            new_lm_w_b = int(sc["nbytes"])
            new_lm_tail_off = align_up(new_lm_off + new_lm_w_b, Q4_ALIGN_PAGE)
            new_lm_b = align_up((new_lm_tail_off - new_lm_off) + old_lm_tail_b, Q4_ALIGN_PAGE)
            delta_mid = new_lm_tail_off - old_lm_tail_off
        else:
            new_lm_w_b = 0
            new_lm_tail_off = 0
            new_lm_b = old_lm_b
            delta_mid = delta_lm_base

        new_e_off = align_up(new_lm_off + new_lm_b, Q4_ALIGN_PAGE) if old_e_b > 0 else 0
        delta_emb = (new_e_off - old_e_off) if old_e_b > 0 else 0
        new_exp_off = align_up((new_e_off + old_e_b) if old_e_b > 0 else (new_lm_off + new_lm_b), Q4_ALIGN_PAGE)

        # Exact per-expert slab sizes across independent gate/up/down combinations
        gb_t2 = ftq1_matrix_layout(512, 2048, 16, True, False)[4]
        gb_t4 = ftq1_matrix_layout(512, 2048, 32, True, False)[4]
        db_t2 = ftq1_matrix_layout(2048, 512, 16, True, True)[4]
        db_t4 = ftq1_matrix_layout(2048, 512, 32, True, True)[4]
        exp_0t4_b = align_up(2 * gb_t2 + db_t2, Q4_ALIGN_PAGE)  # 776 KiB (t2/t2/t2)
        exp_1t4_b = align_up(2 * gb_t2 + db_t4, Q4_ALIGN_PAGE)  # 1,032 KiB (1x t4)
        exp_2t4_b = align_up(gb_t4 + gb_t2 + db_t4, Q4_ALIGN_PAGE)  # 1,288 KiB (2x t4)
        exp_3t4_b = align_up(2 * gb_t4 + db_t4, Q4_ALIGN_PAGE)  # 1,544 KiB (3x t4)

        have_layers = v4_dir.exists() and all(
            any((v4_dir / pat).exists() for pat in (f"layer_{l:02d}.pt", f"layer_{l:02d}.npz", f"layer_{l}.pt", f"layer_{l}.npz"))
            for l in range(n_layers)
        )
        if dry_run and not have_layers:
            n_tot_exp = n_layers * 256
            nt4_mats = min(max(0, int(dry_run_t4_count)), n_tot_exp * 3)
            proj_exp_b = n_tot_exp * exp_0t4_b + nt4_mats * (256 * 1024)
            proj_mtp_b = old_mtp_b if mtp_fitq is None else align_up(256 * exp_0t4_b + 60 * 1024 * 1024, Q4_ALIGN_PAGE)
            proj_file_b = align_up(new_exp_off + proj_exp_b + proj_mtp_b + 4096, Q4_ALIGN_PAGE)
            wt_dma_b = new_d_b + new_lm_b + proj_exp_b
            gdn_s_b = 30 * 32 * 128 * 128 * 4  # FP32 GDN recurrent state (60.0 MiB)
            kv_4k_b = 4096 * (10560 + 5440)    # k8v4 G=64 @ 4K ctx (62.5 MiB)
            scratch_b = 149 * 1024 * 1024
            lm_no_sl_b = (int(sc["nbytes"]) if sc is not None else new_lm_b)
            sl_b = new_lm_b - lm_no_sl_b
            plan = {
                "mode": "projected_dry_run (layer files not yet present)",
                "base_q4rm": base_q4rm.name,
                "lm_head_sidecar": sc["path"].name if sc else None,
                "dense_sidecars_matched": [f"tid={t}:L{l}" for (t, l) in sorted(matched_dense)],
                "expert_record_slabs_kib": {
                    "t2_t2_t2": exp_0t4_b // 1024,
                    "1x_t4": exp_1t4_b // 1024,
                    "2x_t4": exp_2t4_b // 1024,
                    "3x_t4": exp_3t4_b // 1024,
                },
                "projected_t4_matrices": nt4_mats,
                "segments_mib": {
                    "dense": round(new_d_b / 1048576, 2),
                    "dense_delta_vs_base": round((new_d_b - old_d_b) / 1048576, 2),
                    "lm_head_weights": round(lm_no_sl_b / 1048576, 2),
                    "lm_head_shortlist_rnorm": round(sl_b / 1048576, 2),
                    "embed_bf16_ufs_0ram": round(old_e_b / 1048576, 2),
                    "routed_experts_fitq32": round(proj_exp_b / 1048576, 2),
                    "mtp_blk40_optional": round(proj_mtp_b / 1048576, 2),
                },
                "avg_expert_bpw_padded": round((proj_exp_b * 8.0) / (n_tot_exp * 3 * 2048 * 512), 4),
                "total_q4rm_bytes": proj_file_b,
                "total_q4rm_gb": round(proj_file_b / 1e9, 3),
                "total_q4rm_gib": round(proj_file_b / (1024 ** 3), 3),
                "dma_buf_ram_table_gib": {
                    "weights_dense_plus_lm_plus_sl_plus_exp": round(wt_dma_b / (1024 ** 3), 3),
                    "weights_without_shortlist": round((wt_dma_b - sl_b) / (1024 ** 3), 3),
                    "runtime_gdn_fp32_60m_kv4k_62m_scratch_149m": round((gdn_s_b + kv_4k_b + scratch_b) / (1024 ** 3), 3),
                    "total_dma_buf_with_4k_kv": round((wt_dma_b + gdn_s_b + kv_4k_b + scratch_b) / (1024 ** 3), 3),
                    "total_dma_buf_no_shortlist_4k_kv": round((wt_dma_b - sl_b + gdn_s_b + kv_4k_b + scratch_b) / (1024 ** 3), 3),
                    "headroom_vs_11_0_gib_memavail": round(11.0 - (wt_dma_b + gdn_s_b + kv_4k_b + scratch_b) / (1024 ** 3), 3),
                },
            }
            print("=== V4 FITQ Projected Byte & dma_buf Table ===")
            print(json.dumps(plan, indent=2))
            return plan

        layer_paths = [find_layer_path(v4_dir, l) for l in range(n_layers)]
        if dry_run:
            plan = {
                "mode": "dry_run (layers present)",
                "base_q4rm": base_q4rm.name,
                "n_layers": n_layers,
                "lm_head_sidecar": sc["path"].name if sc else None,
                "dense_sidecars_matched": [f"tid={t}:L{l}" for (t, l) in sorted(matched_dense)],
                "dense_mib": round(new_d_b / 1048576, 2),
                "lm_head_mib": round(new_lm_b / 1048576, 2),
                "embed_mib": round(old_e_b / 1048576, 2),
                "new_exp_off": new_exp_off,
                "mtp_source": str(mtp_fitq) if mtp_fitq else ("base_shifted" if old_mtp_b > 0 else "none"),
            }
            print(json.dumps(plan, indent=2))
            return plan

        t0 = time.time()
        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_q4rm.with_suffix(".q4rm.tmp")
        new_traw = bytearray(old_traw)
        new_eraw = bytearray(old_eraw)

        # Update dense descriptors if dense sidecars rebuilt dense segment
        for td_idx, old_fo_d, new_fo_d, ov in dense_plan:
            td = list(struct.unpack_from(_TDESC_FMT, new_traw, td_idx * 128))
            if ov is not None:
                _apply_sidecar_to_tdesc(td, new_fo_d, ov, compute_crc)
            else:
                td[0] = new_fo_d
            struct.pack_into(_TDESC_FMT, new_traw, td_idx * 128, *td)

        # Update lm_head tid=2 + shift sibling lm_head & embed tensor descriptors
        if sc is not None:
            td2 = list(struct.unpack_from(_TDESC_FMT, new_traw, lm_td_idx * 128))
            _apply_sidecar_to_tdesc(td2, new_lm_off, sc, compute_crc)
            struct.pack_into(_TDESC_FMT, new_traw, lm_td_idx * 128, *td2)
        if sc is not None or delta_lm_base != 0 or delta_emb != 0:
            for i in range(tcnt):
                if i == lm_td_idx:
                    continue
                fo_i, bs_i = struct.unpack_from("<QQ", new_traw, i * 128)
                if bs_i == 0:
                    continue
                if sc is not None and old_lm_tail_off <= fo_i < old_lm_off + old_lm_b:
                    struct.pack_into("<Q", new_traw, i * 128, fo_i + delta_mid)
                elif sc is None and old_lm_off <= fo_i < old_lm_off + old_lm_b:
                    struct.pack_into("<Q", new_traw, i * 128, fo_i + delta_lm_base)
                elif old_e_b > 0 and old_e_off <= fo_i < old_e_off + old_e_b:
                    struct.pack_into("<Q", new_traw, i * 128, fo_i + delta_emb)

        old_aud = list(struct.unpack_from(_AUDIT_FMT, hdr, 880))
        nan_c = inf_c = ovf_c = sub_c = zero_c = 0
        min_nz = float(old_aud[6]) if old_aud[6] > 0 else float("inf")
        max_sc = float(old_aud[7])
        for sc_a in ([sc] if sc is not None else []) + [ov for (_, _, _, ov) in dense_plan if ov is not None]:
            if "scale_audit" in sc_a:
                sa = sc_a["scale_audit"]
                ovf_c += int(sa.get("overflow", 0))
                sub_c += int(sa.get("subnormal", 0))
                zero_c += int(sa.get("zero", 0))
                nz_min_v = sa.get("true_nz_min") or sa.get("min_nz")
                nz_max_v = sa.get("true_nz_max") or sa.get("max_abs")
                if nz_min_v:
                    min_nz = min(min_nz, float(nz_min_v))
                if nz_max_v:
                    max_sc = max(max_sc, float(nz_max_v))

        new_exp_bytes = 0
        new_exp_pay_bytes = 0
        max_exp_b = 0
        total_t4_dn = 0
        total_t4_mats = 0
        slab_hist_kib: Dict[int, int] = {}
        proj_totals: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}
        layer_meta0: dict = {}
        exp_sizes: List[int] = [0] * (n_layers * 256)

        with open(tmp_out, "wb") as fo:
            if not dense_ov and sc is None:
                copy_range(fb, fo, 0, old_exp_off)
            else:
                if not dense_ov:
                    copy_range(fb, fo, 0, old_lm_off)
                else:
                    copy_range(fb, fo, 0, d_off)
                    for td_idx, old_fo_d, new_fo_d, ov in dense_plan:
                        if new_fo_d > fo.tell():
                            fo.write(b"\x00" * (new_fo_d - fo.tell()))
                        if ov is not None:
                            with open(ov["path"], "rb") as fs:
                                copy_range(fs, fo, int(ov.get("offset", 0)), int(ov["nbytes"]))
                        else:
                            bs_orig = struct.unpack_from("<Q", old_traw, td_idx * 128 + 8)[0]
                            copy_range(fb, fo, old_fo_d, bs_orig)
                    if new_lm_off > fo.tell():
                        fo.write(b"\x00" * (new_lm_off - fo.tell()))
                assert fo.tell() == new_lm_off
                if sc is None:
                    copy_range(fb, fo, old_lm_off, old_lm_b)
                else:
                    with open(sc["path"], "rb") as fs:
                        copy_range(fs, fo, int(sc.get("offset", 0)), new_lm_w_b)
                    if new_lm_tail_off > fo.tell():
                        fo.write(b"\x00" * (new_lm_tail_off - fo.tell()))
                    if old_lm_tail_b > 0:
                        copy_range(fb, fo, old_lm_tail_off, old_lm_tail_b)
                if old_e_b > 0:
                    if new_e_off > fo.tell():
                        fo.write(b"\x00" * (new_e_off - fo.tell()))
                    copy_range(fb, fo, old_e_off, old_e_b)
                if new_exp_off > fo.tell():
                    fo.write(b"\x00" * (new_exp_off - fo.tell()))
            assert fo.tell() == new_exp_off

            zeros5 = (0, 0, 0, 0, 0)
            for l in range(n_layers):
                packed, lm_info = iter_packed_experts(layer_paths[l])
                if l == 0:
                    layer_meta0 = lm_info
                total_t4_dn += lm_info["n_t4"]
                total_t4_mats += lm_info["n_t4_total_mats"]
                for pname, cdict in lm_info["proj_code_counts"].items():
                    for cname, cnt in cdict.items():
                        proj_totals[pname][cname] = proj_totals[pname].get(cname, 0) + cnt
                for e, (rec, pay, gb, ub, db, gq, uq, dq, fwht_hdr, aud) in enumerate(packed):
                    idx = l * 256 + e
                    tot = len(rec)
                    cur_off = fo.tell()
                    fo.write(rec)
                    ecrc = (zlib.crc32(rec) & 0xFFFFFFFF) if compute_crc else 0
                    old_et = struct.unpack_from(_EDESC_FMT, old_eraw, idx * 128)
                    frank, fprob = old_et[30], old_et[33]
                    eflags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN
                    if lm_info["has_in_gu"] or lm_info["has_in_dn"] or lm_info["has_out_dn"]:
                        eflags |= Q4_EFLAG_FWHT_SIGNS
                    struct.pack_into(
                        _EDESC_FMT, new_eraw, idx * 128,
                        cur_off, tot, pay,
                        0, gb, gb, ub, gb + ub, db,
                        *zeros5, *zeros5, *zeros5,
                        gq, uq, dq, fwht_hdr, Q4_LAYOUT_HVX_FITQ32, 0,
                        frank, eflags, 0, fprob, ecrc,
                    )
                    new_exp_bytes += tot
                    new_exp_pay_bytes += pay
                    exp_sizes[idx] = tot
                    slab_hist_kib[tot // 1024] = slab_hist_kib.get(tot // 1024, 0) + 1
                    max_exp_b = max(max_exp_b, tot)
                    nan_c += aud[0]; inf_c += aud[1]; ovf_c += aud[2]; sub_c += aud[3]; zero_c += aud[4]
                    min_nz = min(min_nz, aud[5]); max_sc = max(max_sc, aud[6])

            # Assign hot pin hints up to pin_budget_gib using preserved base freq_prob
            order = sorted(range(n_layers * 256), key=lambda i: -struct.unpack_from("<f", new_eraw, i * 128 + 120)[0])
            pin_acc = 0
            pin_lim = int(pin_budget_gib * (1024 ** 3))
            pinned = 0
            for idx in order:
                if pin_acc + exp_sizes[idx] <= pin_lim:
                    fl = struct.unpack_from("<I", new_eraw, idx * 128 + 112)[0] | Q4_EFLAG_PIN_HINT
                    struct.pack_into("<I", new_eraw, idx * 128 + 112, fl)
                    pin_acc += exp_sizes[idx]
                    pinned += 1

            # Handle optional blk.40 MTP region (base copy-shift, or replace MTP experts w/ --mtp-fitq)
            new_mtp_off = align_up(fo.tell(), Q4_ALIGN_PAGE) if old_mtp_b > 0 else 0
            new_mtp_b = old_mtp_b
            if old_mtp_b > 0:
                if new_mtp_off > fo.tell():
                    fo.write(b"\x00" * (new_mtp_off - fo.tell()))
                delta_mtp = new_mtp_off - old_mtp_off
                for i in range(tcnt):
                    t_fo = struct.unpack_from("<Q", new_traw, i * 128)[0]
                    if t_fo >= old_mtp_off:
                        struct.pack_into("<Q", new_traw, i * 128, t_fo + delta_mtp)
                if mtp_fitq is not None and ecnt == (n_layers + 1) * 256:
                    first_mtp_exp = min(struct.unpack_from("<Q", old_eraw, i * 128)[0] for i in range(n_layers * 256, ecnt))
                    mtp_dense_b = first_mtp_exp - old_mtp_off
                    copy_range(fb, fo, old_mtp_off, mtp_dense_b)
                    m_packed, m_info = iter_packed_experts(mtp_fitq)
                    for e, (rec, pay, gb, ub, db, gq, uq, dq, fwht_hdr, aud) in enumerate(m_packed):
                        idx = n_layers * 256 + e
                        cur_off = fo.tell()
                        fo.write(rec)
                        ecrc = (zlib.crc32(rec) & 0xFFFFFFFF) if compute_crc else 0
                        old_et = struct.unpack_from(_EDESC_FMT, old_eraw, idx * 128)
                        eflags = Q4_EFLAG_IS_MTP_EXPERT | Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS
                        struct.pack_into(
                            _EDESC_FMT, new_eraw, idx * 128,
                            cur_off, len(rec), pay, 0, gb, gb, ub, gb + ub, db,
                            *zeros5, *zeros5, *zeros5,
                            gq, uq, dq, fwht_hdr, Q4_LAYOUT_HVX_FITQ32, 0,
                            old_et[30], eflags, 0, old_et[33], ecrc,
                        )
                        max_exp_b = max(max_exp_b, len(rec))
                        nan_c += aud[0]; inf_c += aud[1]; ovf_c += aud[2]; sub_c += aud[3]; zero_c += aud[4]
                    new_mtp_b = align_up(fo.tell() - new_mtp_off, Q4_ALIGN_PAGE)
                else:
                    copy_range(fb, fo, old_mtp_off, old_mtp_b)
                    for i in range(n_layers * 256, ecnt):
                        e_fo, e_tot = struct.unpack_from("<QI", new_eraw, i * 128)
                        struct.pack_into("<Q", new_eraw, i * 128, e_fo + delta_mtp)
                        max_exp_b = max(max_exp_b, e_tot)

            avg_bpw = (new_exp_bytes * 8.0) / (n_layers * 256 * 3 * 2048 * 512)
            old_meta = {}
            if old_meta_b > 0:
                fb.seek(old_meta_off)
                try:
                    old_meta = json.loads(fb.read(old_meta_b).decode("utf-8"))
                except Exception:
                    old_meta = {}
            old_meta.update({
                "harmony_version": "v4.1",
                "codec": "fitq_1.0",
                "layout": "HVX_FITQ32",
                "base_q4rm": base_q4rm.name,
                "lm_head_sidecar": sc["path"].name if sc else None,
                "dense_sidecars": [f"tid={t}:L{l}" for (t, l) in sorted(matched_dense)],
                "mtp_fitq": mtp_fitq.name if mtp_fitq else None,
                "v4_t4_down_experts": total_t4_dn,
                "v4_t4_total_mats": total_t4_mats,
                "v4_proj_code_counts": proj_totals,
                "v4_slab_hist_kib": {str(k): v for k, v in sorted(slab_hist_kib.items())},
                "v4_avg_expert_bpw": round(avg_bpw, 4),
                "v4_max_expert_kib": max_exp_b // 1024,
                "v4_layer0_meta": layer_meta0,
            })
            meta_bytes = json.dumps(old_meta, separators=(",", ":")).encode("utf-8")
            new_meta_off = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_meta_off > fo.tell():
                fo.write(b"\x00" * (new_meta_off - fo.tell()))
            fo.write(meta_bytes)
            new_total = align_up(fo.tell(), Q4_ALIGN_PAGE)
            if new_total > fo.tell():
                fo.write(b"\x00" * (new_total - fo.tell()))

            struct.pack_into("<I", hdr, 12, mflags | (Q4_MODEL_FLAG_HAS_CRC32 if compute_crc else 0))
            struct.pack_into("<Q", hdr, 16, new_total)
            struct.pack_into("<I", hdr, 140, max_exp_b)
            struct.pack_into("<f", hdr, 172, float(avg_bpw))
            segs[4], segs[5] = new_meta_off, len(meta_bytes)
            segs[7] = new_d_b
            segs[8], segs[9] = new_lm_off, new_lm_b
            segs[10] = new_e_off
            segs[12], segs[13] = new_exp_off, new_exp_bytes
            segs[14], segs[15] = new_mtp_off, new_mtp_b
            struct.pack_into("<16Q", hdr, 192, *segs)
            qp_b = profile_label.encode("utf-8")[:63]
            hdr[784:784 + 64] = qp_b + b"\x00" * (64 - len(qp_b))
            struct.pack_into(
                _AUDIT_FMT, hdr, 880,
                nan_c, inf_c, ovf_c, sub_c, zero_c,
                3 if (nan_c == 0 and inf_c == 0 and sub_c == 0) else 1,
                0.0 if not math.isfinite(min_nz) else float(min_nz), float(max_sc),
            )
            recompute_header_crc32(hdr)
            fo.seek(0); fo.write(hdr)
            fo.seek(tdir_off); fo.write(new_traw)
            fo.seek(edir_off); fo.write(new_eraw)

        os.replace(tmp_out, out_q4rm)

    h = hashlib.sha256()
    with open(out_q4rm, "rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    hx = h.hexdigest()
    (out_q4rm.parent / f"{out_q4rm.name}.sha256").write_text(f"{hx}  {out_q4rm.name}\n", encoding="utf-8")
    dt = time.time() - t0
    wt_dma_b = new_d_b + new_lm_b + new_exp_bytes
    rt_4k_b = (30 * 32 * 128 * 128 * 4) + (4096 * (10560 + 5440)) + (149 * 1024 * 1024)
    res = {
        "out_q4rm": str(out_q4rm), "bytes": new_total, "gb": round(new_total / 1e9, 3),
        "gib": round(new_total / (1024 ** 3), 3), "avg_expert_bpw": round(avg_bpw, 4),
        "max_expert_kib": max_exp_b // 1024, "t4_down_experts": total_t4_dn,
        "t4_total_mats": total_t4_mats, "proj_code_counts": proj_totals,
        "slab_hist_kib": {str(k): v for k, v in sorted(slab_hist_kib.items())},
        "page_pad_waste_bytes": new_exp_bytes - new_exp_pay_bytes,
        "segments_mib": {
            "dense": round(new_d_b / 1048576, 2),
            "lm_head_total": round(new_lm_b / 1048576, 2),
            "embed_ufs": round(old_e_b / 1048576, 2),
            "routed_fitq32": round(new_exp_bytes / 1048576, 2),
            "mtp": round(new_mtp_b / 1048576, 2),
        },
        "projected_dma_buf_4k_gib": round((wt_dma_b + rt_4k_b) / (1024 ** 3), 3),
        "pinned_experts": pinned, "sha256": hx, "elapsed_sec": round(dt, 2),
    }
    print(f"[MERGED] {out_q4rm.name}: {new_total:,} B ({res['gb']:.3f} GB / {res['gib']:.3f} GiB) | "
          f"avg={avg_bpw:.4f} bpw max_exp={max_exp_b//1024} KiB t4_mats={total_t4_mats} "
          f"slabs={res['slab_hist_kib']} dma4k={res['projected_dma_buf_4k_gib']:.3f} GiB "
          f"pinned={pinned} sha={hx[:16]}... in {dt:.2f}s")
    return res


# =============================================================================
# 5. Self-Test: Synthetic 1-Layer Mini `.q4rm` (t2 + t4 + lm_head sidecar)
#    + Bit-Exact `fitq_decode_tile32_lane()` Check vs `hw_quant/v4/fitq_ref.h`
# =============================================================================

_C_VERIFY = r"""
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "fitq_ref.h"

int main(int argc, char **argv) {
    if (argc != 5) return 2;
    const char *t32_path = argv[1];
    const char *ref_path = argv[2];
    int code_id = atoi(argv[3]);
    int n_groups = atoi(argv[4]);
    uint32_t nw = fitq_tile_words(code_id);
    size_t w_cnt = (size_t)n_groups * 32u * nw;
    size_t u_cnt = (size_t)n_groups * 32u * 256u;
    uint32_t *t32 = (uint32_t *)malloc(w_cnt * sizeof(uint32_t));
    uint8_t *ref = (uint8_t *)malloc(u_cnt);
    if (!t32 || !ref) return 3;
    FILE *ft = fopen(t32_path, "rb");
    FILE *fr = fopen(ref_path, "rb");
    if (!ft || !fr) return 4;
    if (fread(t32, sizeof(uint32_t), w_cnt, ft) != w_cnt) return 5;
    if (fread(ref, 1, u_cnt, fr) != u_cnt) return 6;
    fclose(ft); fclose(fr);
    int max_abs = 0;
    uint8_t u8[256];
    int8_t s8[256];
    for (int g = 0; g < n_groups; ++g) {
        const uint32_t *grp = t32 + (size_t)g * 32u * nw;
        for (uint32_t lane = 0; lane < 32u; ++lane) {
            if (fitq_decode_tile32_lane(grp, lane, code_id, u8, s8) != 0) return 7;
            const uint8_t *exp = ref + ((size_t)g * 32u + lane) * 256u;
            for (int j = 0; j < 256; ++j) {
                int d = (int)u8[j] - (int)exp[j];
                if (d < 0) d = -d;
                if (d > max_abs) max_abs = d;
            }
        }
    }
    free(t32); free(ref);
    printf("max_abs=%d\n", max_abs);
    return max_abs == 0 ? 0 : 1;
}
"""


def _to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _compile_and_run_c_check(td: Path, t32_p: Path, ref_p: Path, code_id: int, n_groups: int) -> Tuple[str, int]:
    c_p = td / "verify_fitq32.c"
    if not c_p.exists():
        c_p.write_text(_C_VERIFY, encoding="utf-8")
    if os.name == "nt" and shutil.which("wsl"):
        exe_wsl = _to_wsl_path(td / "verify_fitq32_wsl")
        cmd_b = ["wsl", "gcc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror",
                 f"-I{_to_wsl_path(THIS_DIR)}", _to_wsl_path(c_p), "-o", exe_wsl]
        if subprocess.run(cmd_b, capture_output=True, text=True).returncode == 0:
            rr = subprocess.run(["wsl", exe_wsl, _to_wsl_path(t32_p), _to_wsl_path(ref_p), str(code_id), str(n_groups)],
                                check=True, capture_output=True, text=True)
            return "wsl-gcc", int(rr.stdout.strip().split("=")[1])
    gcc = next((c for c in (os.environ.get("CC"), shutil.which("gcc"), shutil.which("clang")) if c and os.path.exists(c)), None)
    if not gcc:
        raise RuntimeError("Neither wsl gcc nor local gcc found")
    exe_p = td / ("verify_fitq32.exe" if os.name == "nt" else "verify_fitq32")
    if not exe_p.exists():
        subprocess.run([gcc, "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", f"-I{THIS_DIR}", str(c_p), "-o", str(exe_p)], check=True)
    rr = subprocess.run([str(exe_p), str(t32_p), str(ref_p), str(code_id), str(n_groups)], check=True, capture_output=True, text=True)
    return "local-gcc", int(rr.stdout.strip().split("=")[1])


def run_selftest() -> int:
    sys.path.insert(0, str(THIS_DIR))
    import fitq_syav_codecs as fq  # noqa: E402

    print("=== merge_v4_fitq_q4rm.py synthetic 1-layer mixed-code v1.0.4 self-test ===")
    # 0. Verify exact 0-ULP IEEE-754 parity of WC_TO_SPEC units vs fitq_ref.h / Morrowmake/fitq v1.0.4
    exp_unit_hex = {16: 0x3C99E99B, 20: 0x3CA84241, 24: 0x3CAB35F1, 32: 0x3DF62ACF}
    for wc, hex_ref in exp_unit_hex.items():
        got_hex = struct.unpack("<I", struct.pack("<f", WC_TO_SPEC[wc][3]))[0]
        assert got_hex == hex_ref, f"WC_TO_SPEC[{wc}] unit hex 0x{got_hex:08X} != 0x{hex_ref:08X}"
    print("  [PASS] WC_TO_SPEC IEEE-754 bit parity (t2/t2p5/t3/t4): 0 ULP diff vs fitq_ref.h")

    rng = np.random.default_rng(20261213)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_s:
        td = Path(td_s)
        base_p, v4_d, out_p = td / "base.q4rm", td / "v4_layers", td / "out_v4.q4rm"
        sc_lm_p, sc_ple_p = td / "lm_w6.q4sc", td / "ple_bf16.q4sc"
        v4_d.mkdir()

        # Synthetic base 1-layer + 1-MTP mini .q4rm w/ dense (hc + ssm_out + ple_key + ple_value),
        # lm_head(tid=2) + shortlist(6) + rnorm(7), embd(1), exp, mtp
        tdir_off, tcnt = 4096, 9  # dense_hc(0), ssm_out(1), ple_key(2), ple_val(3), tid=2(4), tid=6(5), tid=7(6), tid=1(7), mtp(8)
        edir_off, ecnt = 8192, 512
        dense_off = 8192 + ecnt * 128
        # Dense layout: hc(1024B) + ssm_out(1024B) + ple_key(1024B) + ple_val(1024B) -> 4096B page
        dense_b = 4096
        lm_off, old_lm_w_b, sl_b, rn_b = dense_off + dense_b, 8192, 4096, 4096
        lm_b = old_lm_w_b + sl_b + rn_b
        emb_off, emb_b = lm_off + lm_b, 4096
        exp_off, old_exp_b = emb_off + emb_b, 256 * 4096
        mtp_off, mtp_b = exp_off + old_exp_b, 4096 + 256 * 4096
        meta_b = b'{"base":"mini"}'
        meta_off = mtp_off + mtp_b
        tot_b = align_up(meta_off + len(meta_b), 4096)

        hdr = bytearray(4096)
        struct.pack_into("<4IQII", hdr, 0, Q4_MAGIC_RM, Q4_FORMAT_VERSION, 4096, Q4_MODEL_FLAG_HAS_CRC32, tot_b, 0, 0)
        struct.pack_into("<II", hdr, 32, 1, 1)
        struct.pack_into("<I", hdr, 140, 4096)
        struct.pack_into("<16Q", hdr, 192, tdir_off, tcnt, edir_off, ecnt, meta_off, len(meta_b),
                         dense_off, dense_b, lm_off, lm_b, emb_off, emb_b, exp_off, old_exp_b, mtp_off, mtp_b)
        recompute_header_crc32(hdr)

        traw = bytearray(tcnt * 128)
        t_rows = [
            (0, dense_off, 1024, 10, 0, 41, 64, 5, 0, 0, 1),
            (1, dense_off + 1024, 1024, 26, 0, 40, 64, 5, 4096, 512, 2),  # ssm_out [512, 4096] -> upgraded to dense FTQ1-t4!
            (2, dense_off + 2048, 1024, Q4_TID_PLE_KEY, 1, 41, 64, 5, 0, 0, 1),
            (3, dense_off + 3072, 1024, Q4_TID_PLE_VALUE, 1, 41, 64, 5, 0, 0, 1),
            (4, lm_off, old_lm_w_b, 2, 65535, 40, 64, 5, 0, 0, 1),
            (5, lm_off + old_lm_w_b, sl_b, 6, 65535, 49, 64, 3, 0, 0, 1),
            (6, lm_off + old_lm_w_b + sl_b, rn_b, 7, 65535, 1, 0, 3, 0, 0, 1),
            (7, emb_off, emb_b, 1, 65535, 2, 0, 3, 0, 0, 1),
            (8, mtp_off, 4096, 80, 40, 40, 64, 5, 0, 0, 1),
        ]
        for idx, fo, bs, tid, lid, qt, fw, lm, d0, d1, nd in t_rows:
            struct.pack_into("<QQ", traw, idx * 128, fo, bs)
            struct.pack_into("<II", traw, idx * 128 + 16, d0, d1)
            struct.pack_into("<Q", traw, idx * 128 + 56, bs)
            struct.pack_into("<4HBB", traw, idx * 128 + 96, tid, lid, qt, fw, lm, nd)
            # Pre-populate swizzle_id=5 on TILE32 base tensors to verify sidecar BF16/FTQ1 upgrade clears swz -> 0!
            struct.pack_into("<B", traw, idx * 128 + 113, 5 if lm == 5 else 0)
        eraw = bytearray(ecnt * 128)
        for i in range(ecnt):
            fo = (exp_off + i * 4096) if i < 256 else (mtp_off + 4096 + (i - 256) * 4096)
            struct.pack_into(_EDESC_FMT, eraw, i * 128, fo, 4096, 4096, 0, 1024, 1024, 1024, 2048, 2048,
                             *([0] * 15), 42, 42, 42, 64, 5, 7, i % 256, 0, 0, float(256 - (i % 256)) / 32896.0, 0)
        with open(base_p, "wb") as f:
            f.write(b"\x00" * tot_b)
            f.seek(0); f.write(hdr)
            f.seek(tdir_off); f.write(traw)
            f.seek(edir_off); f.write(eraw)
            f.seek(dense_off); f.write(b"HCD0" + b"\x0A" * 1020)
            f.seek(lm_off + old_lm_w_b); f.write(b"SHRT" + b"\x11" * (sl_b - 4))
            f.seek(lm_off + old_lm_w_b + sl_b); f.write(b"RNRM" + b"\x22" * (rn_b - 4))
            f.seek(emb_off); f.write(b"EMBD" + b"\x33" * (emb_b - 4))
            f.seek(mtp_off); f.write(b"MTP!" + b"\x44" * 4092)
            f.seek(meta_off); f.write(meta_b)

        # Synthetic W6_G64 lm_head sidecar (fmt_id=41, 4 KiB) + BF16 ple_proj sidecar (grows dense 4 KiB -> 8 KiB!)
        sc_lm_p.write_bytes(b"LMW6" + b"\x55" * 4092)
        Path(str(sc_lm_p) + ".json").write_text(json.dumps([{
            "tid": 2, "layer": 65535, "fmt_id": Q4_QT_HVX_W6_G64, "layout_mode": 5, "scale_exp_bias": 7,
            "fwht": 64, "fwht_seed": 0, "flags": 16, "offset": 0, "nbytes": 4096,
            "scale_audit": {"nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0,
                            "true_nz_min": 0.00073, "true_nz_max": 0.0102},
        }]), encoding="utf-8")
        sc_ple_p.write_bytes(b"PLEK" + b"\x66" * 3068 + b"PLEV" + b"\x77" * 2044)
        Path(str(sc_ple_p) + ".json").write_text(json.dumps([
            {"tid": Q4_TID_PLE_KEY, "layer": 1, "fmt_id": Q4_QT_BF16, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
             "offset": 0, "nbytes": 3072},
            {"tid": Q4_TID_PLE_VALUE, "layer": 1, "fmt_id": Q4_QT_BF16, "layout_mode": Q4_LAYOUT_ROW_MAJOR,
             "offset": 3072, "nbytes": 2048},
        ]), encoding="utf-8")

        # Synthetic layer_00.npz exercising independent per-expert gate/up/down code_ids across ALL 4 FITQ codes!
        #   e=0:  t2 / t2 / t2   -> 776 KiB
        #   e=7:  t4 / t2 / t2   -> 1032 KiB (gate-only t4!)
        #   e=11: t2 / t4 / t4   -> 1288 KiB (up + down t4!)
        #   e=17: t4 / t4 / t4   -> 1544 KiB (all 3 t4!)
        #   e=23: t2p5 / t3 / t4 -> 1224 KiB (mixed t2p5/t3/t4!)
        gate = np.zeros((256, 32, 128, 16), dtype=np.uint32)
        up = np.zeros((256, 32, 128, 16), dtype=np.uint32)
        dn_t2 = np.zeros((256, 128, 32, 16), dtype=np.uint32)
        gate[0] = rng.integers(0, 1 << 32, size=(32, 128, 16), dtype=np.uint64).astype(np.uint32)
        up[0] = rng.integers(0, 1 << 32, size=(32, 128, 16), dtype=np.uint64).astype(np.uint32)
        dn_t2[0] = rng.integers(0, 1 << 32, size=(128, 32, 16), dtype=np.uint64).astype(np.uint32)
        gate_t4 = rng.integers(0, 1 << 32, size=(2, 32, 128, 32), dtype=np.uint64).astype(np.uint32)   # e=7, 17
        up_t4 = rng.integers(0, 1 << 32, size=(2, 32, 128, 32), dtype=np.uint64).astype(np.uint32)     # e=11, 17
        dn_t4 = rng.integers(0, 1 << 32, size=(3, 128, 32, 32), dtype=np.uint64).astype(np.uint32)     # e=11, 17, 23
        gate_t2p5 = rng.integers(0, 1 << 32, size=(1, 32, 128, 20), dtype=np.uint64).astype(np.uint32) # e=23
        up_t3 = rng.integers(0, 1 << 32, size=(1, 32, 128, 24), dtype=np.uint64).astype(np.uint32)     # e=23
        sr_g = np.full((256, 512), 0.02, dtype=np.float16)
        sr_u = np.full((256, 512), 0.02, dtype=np.float16)
        sr_d = np.full((256, 2048), 0.015, dtype=np.float16)
        in_gu = rng.integers(0, 256, size=(256,), dtype=np.uint8)
        in_dn = rng.integers(0, 256, size=(256, 64), dtype=np.uint8)
        out_dn = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
        np.savez(
            v4_d / "layer_00.npz",
            gate=gate, up=up, dn_t2=dn_t2,
            gate_t4_indices=np.array([7, 17], dtype=np.int32), gate_t4_words=gate_t4,
            up_t4_indices=np.array([11, 17], dtype=np.int32), up_t4_words=up_t4,
            dn_t4_indices=np.array([11, 17, 23], dtype=np.int32), dn_t4_words=dn_t4,
            gate_t2p5_indices=np.array([23], dtype=np.int32), gate_t2p5_words=gate_t2p5,
            up_t3_indices=np.array([23], dtype=np.int32), up_t3_words=up_t3,
            s_row_gate=sr_g, s_row_up=sr_u, s_row_dn=sr_d,
            in_signs_gu=in_gu, in_signs_dn=in_dn, out_signs_dn=out_dn,
            rot_in=512, rot_out=128, post_sv=True,
        )

        # Synthetic Wave-12 native FITQ-t4 dense sidecar [512, 4096] (512 B in_signs > 256 B!)
        sc_ftq_p = td / "dense_ftq1_t4.q4sc"
        ftq_dense_tiles = rng.integers(0, 1 << 32, size=(32, 256, 32), dtype=np.uint64).astype(np.uint32)
        ftq_dense_sr = np.full((512,), 0.025, dtype=np.float16)
        ftq_dense_in = rng.integers(0, 256, size=(512,), dtype=np.uint8)
        ftq_dense_out = rng.integers(0, 256, size=(64,), dtype=np.uint8)
        ftq_dense_blob, ftq_dense_qt, _ = build_ftq1_blob(
            ftq_dense_tiles, ftq_dense_sr,
            in_signs=ftq_dense_in, out_signs=ftq_dense_out,
            rot_in=512, rot_out=128, post_sv=True,
        )
        assert ftq_dense_qt == Q4_QT_HVX_FITQ_T4 and len(ftq_dense_blob) % 128 == 0
        sc_ftq_p.write_bytes(ftq_dense_blob)
        Path(str(sc_ftq_p) + ".json").write_text(json.dumps([{
            "tid": 26, "layer": 0, "fmt_id": Q4_QT_HVX_FITQ_T4,
            "layout_mode": Q4_LAYOUT_HVX_FITQ32, "swizzle_id": 0,
            "fwht": 0, "fwht_seed": 0, "group_size": 1, "scale_exp_bias": 0,
            "flags": 0, "offset": 0, "nbytes": len(ftq_dense_blob),
            "scale_audit": {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0},
        }]), encoding="utf-8")

        merge_v4(base_p, v4_d, out_p, lm_head_sidecar=sc_lm_p, ple_bf16_sidecar=sc_ple_p,
                 dense_sidecars=[sc_ftq_p], compute_crc=True)
        vr = stream_verify_v4_q4rm(out_p, sample_crc=True)
        assert vr["passed"], f"Verification failed: {vr['issues']}"
        assert vr["fitq_dense_tensors_verified"] == 1, f"Expected 1 verified dense FTQ1 tensor, got {vr['fitq_dense_tensors_verified']}"
        assert vr["size_hist_kib"] == {"776": 252, "1032": 1, "1224": 1, "1288": 1, "1544": 1}, (
            f"Unexpected mixed expert slabs: {vr['size_hist_kib']}"
        )

        # Verify shifted dense + FTQ1 dense (swz=0!) + BF16 ple_key/ple_val (swz=0!) + W6_G64 lm_head (swz=5!) + shortlist + rnorm + embed + MTP verbatim
        with open(out_p, "rb") as f:
            hdr_o = f.read(4096)
            segs_o = struct.unpack_from("<16Q", hdr_o, 192)
            assert segs_o[7] == align_up(1024 + len(ftq_dense_blob) + 3072 + 2048, 4096), (
                f"Unexpected dense_b={segs_o[7]} after FTQ1+BF16 PLE growth"
            )
            f.seek(segs_o[0]); tr_o = f.read(tcnt * 128)
            for idx, magic_b, exp_qt, exp_swz in (
                (0, b"HCD0", 41, 5), (1, b"FTQ1", Q4_QT_HVX_FITQ_T4, 0),
                (2, b"PLEK", Q4_QT_BF16, 0), (3, b"PLEV", Q4_QT_BF16, 0),
                (4, b"LMW6", Q4_QT_HVX_W6_G64, 5), (5, b"SHRT", 49, 0),
                (6, b"RNRM", 1, 0), (7, b"EMBD", 2, 0), (8, b"MTP!", 40, 5),
            ):
                fo_t, _ = struct.unpack_from("<QQ", tr_o, idx * 128)
                qt_t = struct.unpack_from("<H", tr_o, idx * 128 + 100)[0]
                swz_t = struct.unpack_from("<B", tr_o, idx * 128 + 113)[0]
                f.seek(fo_t); got = f.read(4)
                assert got == magic_b and qt_t == exp_qt and swz_t == exp_swz, (
                    f"idx={idx}: got {got!r} qt={qt_t} swz={swz_t} (exp {magic_b!r}/{exp_qt}/{exp_swz})"
                )
            # Bit-exact C11 fitq_decode_tile32_lane() across ALL 4 FITQ codecs (t2, t2p5, t3, t4) & mixed experts!
            f.seek(segs_o[2]); er_o = f.read(ecnt * 128)
            for ei, sub_idx, canon, cname, cid in (
                (0, 0, gate[0], "t2", 0),
                (0, 2, dn_t2[0], "t2", 0),
                (7, 0, gate_t4[0], "t4", 3),
                (17, 1, up_t4[1], "t4", 3),
                (17, 2, dn_t4[1], "t4", 3),
                (23, 0, gate_t2p5[0], "t2p5", 1),
                (23, 1, up_t3[0], "t3", 2),
                (23, 2, dn_t4[2], "t4", 3),
            ):
                et = struct.unpack_from(_EDESC_FMT, er_o, ei * 128)
                mo = (et[3], et[5], et[7])[sub_idx]
                f.seek(et[0] + mo)
                mh = struct.unpack(_FTQ1_HDR_FMT, f.read(128))
                assert mh[0] == Q4_FITQ_MAT_MAGIC and mh[1] == cid and mh[9] == 128
                nt_r, kt, wc = canon.shape
                n_grp = (nt_r // 32) * kt
                t32_raw = f.read(n_grp * 32 * wc * 4)
                canon_ord = canon.reshape(nt_r // 32, 32, kt, wc).transpose(0, 2, 1, 3).reshape(n_grp * 32, wc)
                ref_u8 = fq.decode_tiles_u8(canon_ord, cname)
                t32_p, ref_p = td / f"e{ei}_{sub_idx}.t32", td / f"e{ei}_{sub_idx}.ref"
                t32_p.write_bytes(t32_raw)
                ref_p.write_bytes(np.ascontiguousarray(ref_u8, dtype=np.uint8).tobytes())
                cc_tag, max_abs = _compile_and_run_c_check(td, t32_p, ref_p, cid, n_grp)
                assert max_abs == 0, f"e={ei} sub={sub_idx} max_abs={max_abs}"
                print(f"  [PASS] e={ei:2d} sub={sub_idx} ({cname:4s}, {n_grp*32:4d} tiles) fitq_decode_tile32_lane [{cc_tag}]: max_abs=0")
        print(f"  [PASS] mixed slabs={vr['size_hist_kib']} KiB, proj_qtypes={vr['proj_qtype_hist']}, "
              f"FTQ1_checked={vr['ftq1_headers_checked']}, BF16 PLE + W6_G64 lm_head + MTP verbatim OK!")
    print("[PASS] merge_v4_fitq_q4rm.py SELFTEST PASS!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Harmony Quant v4 FITQ 1.0 FTQ1/FITQ32 streaming .q4rm splicer")
    ap.add_argument("--base", "--base-q4rm", dest="base", default=str(DEFAULT_BASE_Q4RM))
    ap.add_argument("--v4-dir", default=str(DEFAULT_V4_DIR))
    ap.add_argument("--out", "--out-q4rm", dest="out", default=str(DEFAULT_OUT_Q4RM))
    ap.add_argument("--lm-head-sidecar", default=None, help="Optional .q4sc replacing tid=2 output.weight (W6_G64/Q8_G64)")
    ap.add_argument("--allow-w4-lm-head", action="store_true", help="Override NG-QUANT-03 guard to allow W4_G64 lm_head")
    ap.add_argument("--ple-proj-bf16", default=None, help="Optional BF16 .q4sc replacing blk.1 ple_key(60)+ple_value(61)")
    ap.add_argument("--dense-sidecar", action="append", default=[], help="Optional extra dense replacement .q4sc (repeatable)")
    ap.add_argument("--mtp-fitq", default=None, help="Optional layer_40_mtp.pt/.npz for blk.40 MTP experts")
    ap.add_argument("--profile-label", default="Q4-RM11-FITQ-V4-v104")
    ap.add_argument("--pin-budget-gib", type=float, default=8.0)
    ap.add_argument("--no-crc", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-t4-count", type=int, default=1024)
    ap.add_argument("--verify", action="store_true", default=True)
    ap.add_argument("--verify-only", default=None, metavar="FILE.q4rm",
                    help="Run stream_verify_v4_q4rm on an existing .q4rm (incl. post-P12 / dense FTQ1) and exit")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if args.verify_only:
        vr = stream_verify_v4_q4rm(Path(args.verify_only), sample_crc=True)
        print(f"[VERIFY] {json.dumps(vr, indent=2)}")
        return 0 if vr["passed"] else 1
    out_p = Path(args.out)
    merge_v4(
        Path(args.base), Path(args.v4_dir), out_p,
        lm_head_sidecar=Path(args.lm_head_sidecar) if args.lm_head_sidecar else None,
        ple_bf16_sidecar=Path(args.ple_proj_bf16) if args.ple_proj_bf16 else None,
        dense_sidecars=[Path(p) for p in args.dense_sidecar],
        allow_w4_lm_head=args.allow_w4_lm_head,
        mtp_fitq=Path(args.mtp_fitq) if args.mtp_fitq else None,
        profile_label=args.profile_label,
        compute_crc=not args.no_crc,
        pin_budget_gib=args.pin_budget_gib,
        dry_run=args.dry_run,
        dry_run_t4_count=args.dry_run_t4_count,
    )
    if not args.dry_run and args.verify:
        vr = stream_verify_v4_q4rm(out_p, sample_crc=True)
        print(f"[VERIFY] {json.dumps(vr, indent=2)}")
        return 0 if vr["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
