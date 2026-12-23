#!/usr/bin/env python3
"""
pack_vision.py - Clean-room Qwen4-35B-A3B (`qwen4_moe_vision`) vision packer,
HTTP Range streamer, container verifier, and real-weights FP32 golden generator.

SPDX-License-Identifier: Apache-2.0

Strictly conforms to `include/q4_vision.h` ("Q4V1" v1.0, 4096B header + 64B
tensor directory sorted by canonical `q4_vis_tensor_slot` 0..332) and
`docs/QWEN4_VISION_SPEC.md`.

Examples:
  # Stream ONLY ~851.8 MiB of model.visual.* tensors via HTTP Range & pack FP16 + Q8_0:
  python tools/pack_vision.py --from-hf Qwen/Qwen4-35B-A3B \\
      --save-raw-st models/vision_src/qwen4_visual_bf16.safetensors \\
      --out models/qwen4_vision_fp16.q4v --out-q8 models/qwen4_vision_q8.q4v \\
      --golden-dir models --verify

  # Fast offline repack from cached safetensors:
  python tools/pack_vision.py --src models/vision_src/qwen4_visual_bf16.safetensors \\
      --out models/qwen4_vision_fp16.q4v --out-q8 models/qwen4_vision_q8.q4v \\
      --golden-dir models --verify

  # Standalone container verification:
  python tools/pack_vision.py --verify-only models/qwen4_vision_fp16.q4v
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import struct
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Canonical constants mirroring include/q4_vision.h (v1.0)                    #
# --------------------------------------------------------------------------- #

Q4_VIS_MAGIC = 0x31563451        # "Q4V1"
Q4_VIS_EMB_MAGIC = 0x45563451    # "Q4VE"
Q4_VIS_VERSION = (1 << 16) | 0   # 0x00010000
Q4_VIS_HEADER_BYTES = 4096
Q4_VIS_DATA_ALIGN = 4096
Q4_VIS_TENSOR_ALIGN_DEF = 128
Q4_VIS_LAYER_GLOBAL = 0xFFFF

Q4_VIS_DEPTH = 27
Q4_VIS_HIDDEN_SIZE = 1152
Q4_VIS_NUM_HEADS = 16
Q4_VIS_HEAD_DIM = 72
Q4_VIS_INTERMEDIATE_SIZE = 4304
Q4_VIS_IN_CHANNELS = 3
Q4_VIS_PATCH_SIZE = 16
Q4_VIS_TEMPORAL_PATCH_SIZE = 2
Q4_VIS_SPATIAL_MERGE_SIZE = 2
Q4_VIS_POS_GRID_SIZE = 48
Q4_VIS_NUM_POS_EMBED = 2304
Q4_VIS_MERGER_IN_SIZE = 4608
Q4_VIS_MERGER_HIDDEN_SIZE = 4608
Q4_VIS_OUT_HIDDEN_SIZE = 2048
Q4_VIS_NUM_TENSORS = 333
Q4_VIS_TOTAL_PARAMS = 446571248
Q4_VIS_RAW_BF16_BYTES = 893142496

Q4_VIS_Q8_0_BLOCK_ELEMS = 32
Q4_VIS_Q8_0_BLOCK_BYTES = 34
Q4_VIS_Q8_ROW_ALIGN = 16

Q4_VARCH_QWEN4_MOE_VISION = 1
Q4_VNORM_LAYERNORM = 1
Q4_VACT_GELU_TANH = 1

Q4_VFLAG_HAS_HEADER_CRC32 = 1 << 0
Q4_VFLAG_HAS_DIR_CRC32 = 1 << 1
Q4_VFLAG_HAS_DATA_CRC32 = 1 << 2
Q4_VFLAG_HAS_TENSOR_CRC32 = 1 << 3
Q4_VFLAG_MERGER_PRE_NORM = 1 << 4
Q4_VFLAG_QKV_CONTIGUOUS = 1 << 5
Q4_VFLAG_POS_ALIGN_CORNERS = 1 << 6
Q4_VFLAG_STILL_PRE_SUMMED = 1 << 7
Q4_VFLAG_SOURCE_SHA256 = 1 << 8

Q4_VTFLAG_HAS_CRC32 = 1 << 0
Q4_VTFLAG_TRANSPOSED_KN = 1 << 1
Q4_VTFLAG_TEMPORAL_SUMMED = 1 << 2
Q4_VTFLAG_Q8_TAIL_ZPAD = 1 << 3

Q4_VDT_F32 = 0
Q4_VDT_F16 = 1
Q4_VDT_BF16 = 2
Q4_VDT_Q8_0 = 3
Q4_VDT_Q8_ROW = 4

DTYPE_FROM_NAME = {
    "f32": Q4_VDT_F32,
    "fp32": Q4_VDT_F32,
    "f16": Q4_VDT_F16,
    "fp16": Q4_VDT_F16,
    "bf16": Q4_VDT_BF16,
    "q8_0": Q4_VDT_Q8_0,
    "q8": Q4_VDT_Q8_0,
    "q8_row": Q4_VDT_Q8_ROW,
}
DTYPE_NAMES = {0: "F32", 1: "F16", 2: "BF16", 3: "Q8_0", 4: "Q8_ROW"}

# Tensor IDs (exact match to q4_vis_tid_t)
FRONT_TIDS = {
    "model.visual.patch_embed.proj.weight": (1, [1152, 3, 2, 16, 16]),
    "model.visual.patch_embed.proj.bias": (2, [1152]),
    "model.visual.pos_embed.weight": (3, [2304, 1152]),
}
BLOCK_SUFFIX_TIDS = {
    "norm1.weight": (10, [1152]),
    "norm1.bias": (11, [1152]),
    "attn.qkv.weight": (12, [3456, 1152]),
    "attn.qkv.bias": (13, [3456]),
    "attn.proj.weight": (14, [1152, 1152]),
    "attn.proj.bias": (15, [1152]),
    "norm2.weight": (16, [1152]),
    "norm2.bias": (17, [1152]),
    "mlp.linear_fc1.weight": (18, [4304, 1152]),
    "mlp.linear_fc1.bias": (19, [4304]),
    "mlp.linear_fc2.weight": (20, [1152, 4304]),
    "mlp.linear_fc2.bias": (21, [1152]),
}
MERGER_TIDS = {
    "model.visual.merger.norm.weight": (30, [1152]),
    "model.visual.merger.norm.bias": (31, [1152]),
    "model.visual.merger.linear_fc1.weight": (32, [4608, 4608]),
    "model.visual.merger.linear_fc1.bias": (33, [4608]),
    "model.visual.merger.linear_fc2.weight": (34, [2048, 4608]),
    "model.visual.merger.linear_fc2.bias": (35, [2048]),
}
QUANT_2D_TIDS = {12, 14, 18, 20, 32, 34}  # 27*4 + 2 = 110 2D linear weight matrices

HDR_FMT = "<8I5Q20I8f14If3I64s32s3744s"
DESC_FMT = "<HHBBH5II3Q2I"
EMB_FMT = "<14IQ"
assert struct.calcsize(HDR_FMT) == 4096
assert struct.calcsize(DESC_FMT) == 64
assert struct.calcsize(EMB_FMT) == 64

BLK_RE = re.compile(r"^model\.visual\.blocks\.(\d+)\.(.+)$")


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def crc32_ieee(data: bytes | memoryview, init: int = 0) -> int:
    return zlib.crc32(data, init) & 0xFFFFFFFF


def tensor_slot(tid: int, layer_id: int) -> int:
    if 1 <= tid <= 3:
        assert layer_id == Q4_VIS_LAYER_GLOBAL
        return tid - 1
    if 10 <= tid <= 21:
        assert 0 <= layer_id < Q4_VIS_DEPTH
        return 3 + layer_id * 12 + (tid - 10)
    if 30 <= tid <= 35:
        assert layer_id == Q4_VIS_LAYER_GLOBAL
        return 3 + Q4_VIS_DEPTH * 12 + (tid - 30)
    raise ValueError(f"Invalid (tid={tid}, layer_id={layer_id})")


def map_hf_name(name: str) -> Tuple[int, int, List[int]]:
    if name in FRONT_TIDS:
        tid, exp_shape = FRONT_TIDS[name]
        return tid, Q4_VIS_LAYER_GLOBAL, exp_shape
    if name in MERGER_TIDS:
        tid, exp_shape = MERGER_TIDS[name]
        return tid, Q4_VIS_LAYER_GLOBAL, exp_shape
    m = BLK_RE.match(name)
    if m:
        lid = int(m.group(1))
        suf = m.group(2)
        if 0 <= lid < Q4_VIS_DEPTH and suf in BLOCK_SUFFIX_TIDS:
            tid, exp_shape = BLOCK_SUFFIX_TIDS[suf]
            return tid, lid, exp_shape
    raise ValueError(f"Unrecognized visual tensor name: {name}")


def row_bytes_for(dtype: int, row_elems: int) -> int:
    if dtype == Q4_VDT_F32:
        return row_elems * 4
    if dtype in (Q4_VDT_F16, Q4_VDT_BF16):
        return row_elems * 2
    if dtype == Q4_VDT_Q8_0:
        nblk = (row_elems + Q4_VIS_Q8_0_BLOCK_ELEMS - 1) // Q4_VIS_Q8_0_BLOCK_ELEMS
        return nblk * Q4_VIS_Q8_0_BLOCK_BYTES
    if dtype == Q4_VDT_Q8_ROW:
        return align_up(4 + row_elems, Q4_VIS_Q8_ROW_ALIGN)
    raise ValueError(f"Unsupported dtype {dtype}")


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> bfloat16 bytes (preserving NaNs as quiet 0x7FC0)."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    b16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    b16 = np.where(is_nan, np.uint16(0x7FC0), b16).astype("<u2")
    return b16.tobytes()


def encode_q8_0(w_2d: np.ndarray) -> Tuple[bytes, int, bool]:
    """Encode float32 [N, K] into Q4_VDT_Q8_0 (34 B/block: fp16 d + int8 qs[32])."""
    n_rows, k = w_2d.shape
    tail_pad = (k % 32) != 0
    k_pad = align_up(k, 32)
    if tail_pad:
        wp = np.zeros((n_rows, k_pad), dtype=np.float32)
        wp[:, :k] = w_2d
    else:
        wp = np.ascontiguousarray(w_2d, dtype=np.float32)
    nblk = k_pad // 32
    blks = wp.reshape(n_rows, nblk, 32)
    amax = np.max(np.abs(blks), axis=2)
    # Clamp block scale to IEEE FP16 max normal (65504.0) so d_f16 never overflows to +Inf
    d_clamped = np.minimum(amax / np.float32(127.0), np.float32(65504.0))
    d_f16 = d_clamped.astype("<f2")
    d_f32 = d_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0.0, np.float32(1.0) / np.where(d_f32 > 0.0, d_f32, np.float32(1.0)), np.float32(0.0))
    qs = np.clip(np.rint(blks * inv_d[:, :, None]), -127.0, 127.0).astype(np.int8)
    if tail_pad:
        rem = k % 32
        qs[:, nblk - 1, rem:] = 0
    out = np.empty((n_rows, nblk, 34), dtype=np.uint8)
    out[:, :, :2] = d_f16.view(np.uint8).reshape(n_rows, nblk, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes(), nblk * 34, tail_pad


def decode_q8_0(raw: bytes, n_rows: int, k: int) -> np.ndarray:
    nblk = (k + 31) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nblk, 34)
    d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nblk, 1).astype(np.float32)
    qs = arr[:, :, 2:].view(np.int8).astype(np.float32)
    return (d * qs).reshape(n_rows, nblk * 32)[:, :k]


def encode_q8_row(w_2d: np.ndarray) -> Tuple[bytes, int, bool]:
    """Encode float32 [N, K] into Q4_VDT_Q8_ROW (f32 d + int8 qs[K], 16B stride)."""
    n_rows, k = w_2d.shape
    stride = align_up(4 + k, Q4_VIS_Q8_ROW_ALIGN)
    amax = np.max(np.abs(w_2d), axis=1)
    d_f32 = (amax / 127.0).astype("<f4")
    inv_d = np.where(d_f32 > 0.0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.rint(w_2d * inv_d[:, None]), -127.0, 127.0).astype(np.int8)
    out = np.zeros((n_rows, stride), dtype=np.uint8)
    out[:, :4] = d_f32.view(np.uint8).reshape(n_rows, 4)
    out[:, 4 : 4 + k] = qs.view(np.uint8)
    return out.tobytes(), stride, (stride != 4 + k)


def decode_q8_row(raw: bytes, n_rows: int, k: int) -> np.ndarray:
    stride = align_up(4 + k, Q4_VIS_Q8_ROW_ALIGN)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, stride)
    d = np.ascontiguousarray(arr[:, :4]).view("<f4").reshape(n_rows, 1)
    qs = arr[:, 4 : 4 + k].view(np.int8).astype(np.float32)
    return d * qs


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


# --------------------------------------------------------------------------- #
# Coalesced HTTP Range Safetensors Downloader (~851.8 MiB vs ~16 GB shards!)  #
# --------------------------------------------------------------------------- #


def _http_get(url: str, start: Optional[int] = None, end_incl: Optional[int] = None,
              hf_token: Optional[str] = None, retries: int = 5) -> bytes:
    headers = {"User-Agent": "harmony-pack-vision/1.0"}
    if start is not None and end_incl is not None:
        headers["Range"] = f"bytes={start}-{end_incl}"
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if start is not None and end_incl is not None:
                want = end_incl - start + 1
                if len(data) != want:
                    raise IOError(f"Short range read: got {len(data)}, expected {want}")
            return data
        except Exception:
            if att + 1 == retries:
                raise
            time.sleep(1.5 * (att + 1))
    raise RuntimeError("unreachable")


def stream_visual_from_hf(repo: str, rev: str, out_st: Path,
                          workers: int = 6, hf_token: Optional[str] = None) -> bytes:
    """Download ONLY model.visual.* tensors via HTTP Range into a single safetensors file."""
    base = f"https://huggingface.co/{repo}/resolve/{rev}"
    idx_raw = _http_get(f"{base}/model.safetensors.index.json", hf_token=hf_token)
    idx_sha = hashlib.sha256(idx_raw).digest()
    idx = json.loads(idx_raw.decode("utf-8"))
    vis_map = {k: v for k, v in idx["weight_map"].items() if k.startswith("model.visual.")}
    if len(vis_map) != Q4_VIS_NUM_TENSORS:
        raise ValueError(f"Expected {Q4_VIS_NUM_TENSORS} visual tensors, found {len(vis_map)}")

    by_shard: Dict[str, List[str]] = {}
    for k, sh in sorted(vis_map.items()):
        by_shard.setdefault(sh, []).append(k)

    all_tensors = []
    all_ranges = []
    total_bytes = 0
    for sh, names in sorted(by_shard.items()):
        url = f"{base}/{sh}"
        hlen = struct.unpack("<Q", _http_get(url, 0, 7, hf_token=hf_token))[0]
        hdr = json.loads(_http_get(url, 8, 8 + hlen - 1, hf_token=hf_token).decode("utf-8"))
        dbase = 8 + hlen
        items = []
        for n in names:
            info = hdr[n]
            s0, s1 = info["data_offsets"]
            nb = s1 - s0
            total_bytes += nb
            rec = {
                "name": n, "shard": sh, "dtype": info["dtype"], "shape": info["shape"],
                "abs_start": dbase + s0, "abs_end": dbase + s1, "nbytes": nb,
            }
            items.append(rec)
            all_tensors.append(rec)
        items.sort(key=lambda x: x["abs_start"])
        for rec in items:
            if (
                all_ranges
                and all_ranges[-1]["shard"] == sh
                and rec["abs_start"] - all_ranges[-1]["end"] <= (256 << 10)
                and (rec["abs_end"] - all_ranges[-1]["start"]) <= (32 << 20)
            ):
                all_ranges[-1]["end"] = rec["abs_end"]
                all_ranges[-1]["items"].append(rec)
            else:
                all_ranges.append({
                    "shard": sh, "url": url,
                    "start": rec["abs_start"], "end": rec["abs_end"], "items": [rec],
                })

    wire_bytes = sum(r["end"] - r["start"] for r in all_ranges)
    print(f"[hf] {repo}@{rev}: {len(all_tensors)} visual tensors, "
          f"{total_bytes/1048576:.2f} MiB payload in {len(all_ranges)} Range GETs "
          f"({wire_bytes/1048576:.2f} MiB wire)", flush=True)

    sorted_t = sorted(all_tensors, key=lambda x: x["name"])
    st_hdr: Dict[str, object] = {
        "__metadata__": {"source": repo, "revision": rev, "subset": "model.visual"}
    }
    off = 0
    out_off: Dict[str, int] = {}
    for rec in sorted_t:
        st_hdr[rec["name"]] = {
            "dtype": rec["dtype"], "shape": rec["shape"], "data_offsets": [off, off + rec["nbytes"]]
        }
        out_off[rec["name"]] = off
        off += rec["nbytes"]
    hdr_b = json.dumps(st_hdr, separators=(",", ":")).encode("utf-8")
    hdr_b += b" " * ((-len(hdr_b)) & 7)
    dstart = 8 + len(hdr_b)

    out_st.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_st.with_suffix(".safetensors.tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_b)))
        f.write(hdr_b)
        f.truncate(dstart + total_bytes)

    fd = os.open(str(tmp), os.O_RDWR | getattr(os, "O_BINARY", 0))
    wlock = threading.Lock()
    done = 0
    t0 = time.monotonic()

    def _fetch(rng: dict) -> int:
        buf = _http_get(rng["url"], rng["start"], rng["end"] - 1, hf_token=hf_token)
        bs = rng["start"]
        wb = 0
        for rec in rng["items"]:
            sl = memoryview(buf)[rec["abs_start"] - bs : rec["abs_end"] - bs]
            with wlock:
                os.lseek(fd, dstart + out_off[rec["name"]], os.SEEK_SET)
                os.write(fd, sl)
            wb += len(sl)
        return wb

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(_fetch, r) for r in all_ranges]
            for i, fu in enumerate(concurrent.futures.as_completed(futs), 1):
                done += fu.result()
                if i % 8 == 0 or i == len(all_ranges):
                    dt = max(time.monotonic() - t0, 1e-6)
                    print(f"  [{i}/{len(all_ranges)}] {done/1048576:.1f}/{total_bytes/1048576:.1f} MiB "
                          f"({done/(1048576*dt):.1f} MB/s)", flush=True)
    finally:
        os.close(fd)
    if done != total_bytes:
        raise IOError(f"Short download: {done} != {total_bytes}")
    os.replace(tmp, out_st)
    return idx_sha


# --------------------------------------------------------------------------- #
# Safetensors Reader & Q4V1 Packer / Verifier                                 #
# --------------------------------------------------------------------------- #


class SafetensorsReader:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = path.open("rb")
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        self.header: Dict[str, dict] = json.loads(self._fp.read(hlen).decode("utf-8"))
        self.data_base = 8 + hlen

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "SafetensorsReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def names(self) -> List[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def read_raw(self, name: str) -> Tuple[str, List[int], bytes]:
        info = self.header[name]
        s0, s1 = info["data_offsets"]
        self._fp.seek(self.data_base + s0)
        raw = self._fp.read(s1 - s0)
        if len(raw) != s1 - s0:
            raise IOError(f"Short read for {name}")
        return info["dtype"], list(info["shape"]), raw

    def read_f32(self, name: str) -> np.ndarray:
        dt, shape, raw = self.read_raw(name)
        if dt == "BF16":
            return bf16_bytes_to_f32(raw, tuple(shape))
        if dt == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape))
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").copy().reshape(tuple(shape))
        raise ValueError(f"Unsupported safetensors dtype {dt} for {name}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pack_q4v(
    src_st: Path,
    out_path: Path,
    weight_dtype: int,
    norm_dtype: int,
    tensor_align: int = Q4_VIS_TENSOR_ALIGN_DEF,
    still_sum: bool = False,
    source_sha256: Optional[bytes] = None,
    model_name: str = "Qwen/Qwen4-35B-A3B",
) -> dict:
    assert tensor_align >= 64 and (tensor_align & (tensor_align - 1)) == 0
    t0 = time.monotonic()

    if source_sha256 is None:
        source_sha256 = bytes.fromhex(sha256_file(src_st))

    with SafetensorsReader(src_st) as rd:
        vis_names = [n for n in rd.names() if n.startswith("model.visual.")]
        if len(vis_names) != Q4_VIS_NUM_TENSORS:
            raise ValueError(f"Expected {Q4_VIS_NUM_TENSORS} tensors, got {len(vis_names)}")

        # Map & order strictly by canonical slot 0..332
        slot_entries: List[Optional[Tuple[str, int, int, List[int]]]] = [None] * Q4_VIS_NUM_TENSORS
        for n in vis_names:
            tid, lid, exp_shape = map_hf_name(n)
            sl = tensor_slot(tid, lid)
            if slot_entries[sl] is not None:
                raise ValueError(f"Duplicate slot {sl} for {n}")
            slot_entries[sl] = (n, tid, lid, exp_shape)

        tensor_dir_off = Q4_VIS_HEADER_BYTES
        tensor_dir_bytes = Q4_VIS_NUM_TENSORS * 64
        data_off = align_up(tensor_dir_off + tensor_dir_bytes, Q4_VIS_DATA_ALIGN)
        assert data_off == 28672

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".q4v.tmp")

        descs = bytearray()
        audit = {
            "nan": 0, "inf": 0, "f16_overflow": 0, "f16_subnorm": 0,
            "max_abs": 0.0, "max_abs_tensor": "",
            "min_cos": 1.0, "min_cos_tensor": "",
            "dtype_counts": {},
            "total_params": 0,
            "q8_tail_zpad_tensors": 0,
        }
        data_crc = 0

        with tmp_path.open("wb") as wf:
            wf.write(b"\x00" * data_off)
            cur_off = data_off

            for sl in range(Q4_VIS_NUM_TENSORS):
                ent = slot_entries[sl]
                assert ent is not None
                name, tid, lid, exp_shape = ent
                src_dt, shape, raw_bf16 = rd.read_raw(name)
                if shape != exp_shape:
                    raise ValueError(f"Shape mismatch for {name}: got {shape}, expected {exp_shape}")
                if src_dt == "BF16":
                    f32 = bf16_bytes_to_f32(raw_bf16, tuple(shape))
                else:
                    f32 = rd.read_f32(name)

                # Strict finiteness audit
                n_nan = int(np.isnan(f32).sum())
                n_inf = int(np.isinf(f32).sum())
                audit["nan"] += n_nan
                audit["inf"] += n_inf
                if n_nan or n_inf:
                    raise ValueError(f"Non-finite values in {name}: nan={n_nan} inf={n_inf}")

                tflags = Q4_VTFLAG_HAS_CRC32
                if tid == 1 and still_sum:
                    # Sum temporal taps t=0 + t=1 -> [1152, 3, 1, 16, 16]
                    f32 = (f32[:, :, 0:1, :, :] + f32[:, :, 1:2, :, :]).astype(np.float32)
                    shape = [1152, 3, 1, 16, 16]
                    tflags |= Q4_VTFLAG_TEMPORAL_SUMMED

                a = np.abs(f32)
                mx = float(a.max())
                if mx > audit["max_abs"]:
                    audit["max_abs"] = mx
                    audit["max_abs_tensor"] = name

                ndims = len(shape)
                n_elems = int(math.prod(shape))
                audit["total_params"] += n_elems

                # Choose destination dtype per QWEN4_VISION_SPEC.md §3.1
                if ndims == 1:
                    dst_dt = norm_dtype
                elif tid in (1, 3):  # patch_embed.proj.weight, pos_embed.weight
                    dst_dt = Q4_VDT_BF16 if weight_dtype == Q4_VDT_BF16 else (
                        Q4_VDT_F32 if weight_dtype == Q4_VDT_F32 else Q4_VDT_F16
                    )
                elif tid in QUANT_2D_TIDS:
                    dst_dt = weight_dtype
                else:
                    dst_dt = weight_dtype

                row_elems = shape[0] if ndims == 1 else (n_elems // shape[0])

                if dst_dt == Q4_VDT_F32:
                    payload = np.ascontiguousarray(f32, dtype="<f4").tobytes()
                    rstride = row_elems * 4
                    cos = 1.0
                elif dst_dt == Q4_VDT_BF16:
                    if src_dt == "BF16" and not (tid == 1 and still_sum):
                        payload = raw_bf16
                    else:
                        payload = f32_to_bf16_bytes(f32)
                    rstride = row_elems * 2
                    cos = 1.0
                elif dst_dt == Q4_VDT_F16:
                    ovf = int((a > 65504.0).sum())
                    if ovf:
                        audit["f16_overflow"] += ovf
                        raise ValueError(f"FP16 overflow in {name}: count={ovf} max={mx}")
                    audit["f16_subnorm"] += int(((a > 0.0) & (a < 6.103515625e-5)).sum())
                    f16 = np.ascontiguousarray(f32, dtype="<f2")
                    payload = f16.tobytes()
                    rstride = row_elems * 2
                    cos = cosine_sim(f32, f16.astype(np.float32))
                elif dst_dt == Q4_VDT_Q8_0:
                    w2 = f32.reshape(shape[0], row_elems)
                    payload, rstride, zpad = encode_q8_0(w2)
                    if zpad:
                        tflags |= Q4_VTFLAG_Q8_TAIL_ZPAD
                        audit["q8_tail_zpad_tensors"] += 1
                    deq = decode_q8_0(payload, shape[0], row_elems)
                    cos = cosine_sim(w2, deq)
                elif dst_dt == Q4_VDT_Q8_ROW:
                    w2 = f32.reshape(shape[0], row_elems)
                    payload, rstride, zpad = encode_q8_row(w2)
                    if zpad:
                        tflags |= Q4_VTFLAG_Q8_TAIL_ZPAD
                        audit["q8_tail_zpad_tensors"] += 1
                    deq = decode_q8_row(payload, shape[0], row_elems)
                    cos = cosine_sim(w2, deq)
                else:
                    raise ValueError(f"Unsupported dst_dt {dst_dt}")

                assert rstride == row_bytes_for(dst_dt, row_elems)
                exp_bytes = rstride if ndims == 1 else (shape[0] * rstride)
                assert len(payload) == exp_bytes, f"{name}: {len(payload)} != {exp_bytes}"

                if cos < audit["min_cos"]:
                    audit["min_cos"] = cos
                    audit["min_cos_tensor"] = name
                dt_name = DTYPE_NAMES[dst_dt]
                audit["dtype_counts"][dt_name] = audit["dtype_counts"].get(dt_name, 0) + 1

                # Align payload offset
                aligned_off = align_up(cur_off, tensor_align)
                if aligned_off > cur_off:
                    pad_b = b"\x00" * (aligned_off - cur_off)
                    wf.write(pad_b)
                    data_crc = crc32_ieee(pad_b, data_crc)
                    cur_off = aligned_off

                t_crc = crc32_ieee(payload)
                wf.write(payload)
                data_crc = crc32_ieee(payload, data_crc)
                t_off = cur_off
                cur_off += len(payload)

                dims5 = shape + [0] * (5 - ndims)
                descs += struct.pack(
                    DESC_FMT,
                    tid, lid, dst_dt, ndims, tflags,
                    dims5[0], dims5[1], dims5[2], dims5[3], dims5[4],
                    t_crc, t_off, len(payload), n_elems, rstride, 0,
                )

            # Pad file tail to 4096 B for clean O_DIRECT / page mapping
            file_bytes = align_up(cur_off, Q4_VIS_DATA_ALIGN)
            if file_bytes > cur_off:
                tpad = b"\x00" * (file_bytes - cur_off)
                wf.write(tpad)
                data_crc = crc32_ieee(tpad, data_crc)

            assert len(descs) == tensor_dir_bytes
            dir_crc = crc32_ieee(descs)

            hflags = (
                Q4_VFLAG_HAS_HEADER_CRC32
                | Q4_VFLAG_HAS_DIR_CRC32
                | Q4_VFLAG_HAS_DATA_CRC32
                | Q4_VFLAG_HAS_TENSOR_CRC32
                | Q4_VFLAG_MERGER_PRE_NORM
                | Q4_VFLAG_QKV_CONTIGUOUS
                | Q4_VFLAG_POS_ALIGN_CORNERS
                | Q4_VFLAG_SOURCE_SHA256
            )
            if still_sum:
                hflags |= Q4_VFLAG_STILL_PRE_SUMMED

            mname_b = model_name.encode("ascii")[:63]
            mname_b = mname_b + b"\x00" * (64 - len(mname_b))

            def _build_hdr(hcrc: int) -> bytes:
                return struct.pack(
                    HDR_FMT,
                    # 8I @0..31
                    Q4_VIS_MAGIC, Q4_VIS_VERSION, Q4_VIS_HEADER_BYTES, hflags,
                    weight_dtype, norm_dtype, tensor_align, Q4_VARCH_QWEN4_MOE_VISION,
                    # 5Q @32..71
                    Q4_VIS_NUM_TENSORS, tensor_dir_off, tensor_dir_bytes, data_off, file_bytes,
                    # 20I @72..151
                    hcrc, dir_crc, data_crc,
                    Q4_VIS_DEPTH, Q4_VIS_HIDDEN_SIZE, Q4_VIS_NUM_HEADS, Q4_VIS_HEAD_DIM,
                    Q4_VIS_INTERMEDIATE_SIZE, Q4_VIS_IN_CHANNELS, Q4_VIS_PATCH_SIZE,
                    Q4_VIS_TEMPORAL_PATCH_SIZE, Q4_VIS_SPATIAL_MERGE_SIZE,
                    Q4_VIS_NUM_POS_EMBED, Q4_VIS_POS_GRID_SIZE,
                    Q4_VIS_MERGER_IN_SIZE, Q4_VIS_MERGER_HIDDEN_SIZE, Q4_VIS_OUT_HIDDEN_SIZE,
                    Q4_VNORM_LAYERNORM, Q4_VACT_GELU_TANH, 0,
                    # 8f @152..183
                    1.0e-6, 10000.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
                    # 14I @184..239
                    65536, 16777216, 4096, 25165824,
                    248053, 248054, 248056, 248057,
                    11, 11, 10, 1, 64, 256,
                    # 1f @240..243
                    10000000.0,
                    # 3I @244..255
                    248056, Q4_VIS_Q8_0_BLOCK_ELEMS, 0,
                    # 64s 32s 3744s
                    mname_b, source_sha256, b"\x00" * 3744,
                )

            hdr0 = _build_hdr(0)
            hcrc = crc32_ieee(hdr0)
            hdr = _build_hdr(hcrc)

            wf.seek(0)
            wf.write(hdr)
            wf.seek(tensor_dir_off)
            wf.write(descs)

    os.replace(tmp_path, out_path)
    fsha = sha256_file(out_path)
    dt_s = time.monotonic() - t0
    info = {
        "path": str(out_path),
        "file_bytes": file_bytes,
        "mib": round(file_bytes / 1048576.0, 2),
        "weight_dtype": DTYPE_NAMES[weight_dtype],
        "norm_dtype": DTYPE_NAMES[norm_dtype],
        "header_crc32": f"0x{hcrc:08x}",
        "dir_crc32": f"0x{dir_crc:08x}",
        "data_crc32": f"0x{data_crc:08x}",
        "sha256": fsha,
        "elapsed_s": round(dt_s, 2),
        "audit": audit,
    }
    print(
        f"[pack] {out_path.name}: {file_bytes:,} B ({file_bytes/1048576:.2f} MiB) "
        f"wt={DTYPE_NAMES[weight_dtype]} norm={DTYPE_NAMES[norm_dtype]} "
        f"hdr_crc=0x{hcrc:08x} dir_crc=0x{dir_crc:08x} data_crc=0x{data_crc:08x} "
        f"min_cos={audit['min_cos']:.6f} ({audit['min_cos_tensor']}) "
        f"zpad={audit['q8_tail_zpad_tensors']} sha256={fsha[:16]}... ({dt_s:.2f}s)",
        flush=True,
    )
    return info


class Q4VReader:
    """Minimal reader/verifier for Q4V1 containers."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fp = path.open("rb")
        self.hdr_raw = self._fp.read(4096)
        if len(self.hdr_raw) != 4096:
            raise ValueError("Truncated Q4V1 header")
        fields = struct.unpack(HDR_FMT, self.hdr_raw)
        (
            self.magic, self.version, self.header_bytes, self.flags,
            self.default_dtype, self.norm_dtype, self.tensor_align, self.arch_id,
            self.tensor_count, self.tensor_dir_off, self.tensor_dir_bytes,
            self.data_off, self.file_bytes,
            self.header_crc32, self.dir_crc32, self.data_crc32,
            self.depth, self.hidden_size, self.num_heads, self.head_dim,
            self.intermediate_size, self.in_channels, self.patch_size,
            self.temporal_patch_size, self.spatial_merge_size,
            self.num_pos_embed, self.pos_grid_size,
            self.merger_in_size, self.merger_hidden_size, self.out_hidden_size,
            self.norm_kind, self.act_kind, self.deepstack_count,
        ) = fields[:33]
        self.norm_eps = fields[33]
        self.rope_theta = fields[34]
        self.reserved = fields[-1]

        self._fp.seek(self.tensor_dir_off)
        self.dir_raw = self._fp.read(self.tensor_dir_bytes)
        self.descs: List[dict] = []
        for i in range(self.tensor_count):
            d = struct.unpack_from(DESC_FMT, self.dir_raw, i * 64)
            ndims = d[3]
            self.descs.append({
                "slot": i, "tid": d[0], "layer_id": d[1], "dtype": d[2],
                "ndims": ndims, "flags": d[4], "dims": list(d[5 : 5 + ndims]),
                "dims_raw": list(d[5:10]), "crc32": d[10],
                "file_offset": d[11], "byte_size": d[12], "n_elems": d[13],
                "row_stride_bytes": d[14], "reserved": d[15],
            })

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "Q4VReader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def verify(self, *, require_crc32: bool = True) -> dict:
        actual_sz = self.path.stat().st_size
        assert self.magic == Q4_VIS_MAGIC, f"Bad magic 0x{self.magic:08x}"
        assert self.version == Q4_VIS_VERSION, f"Bad version 0x{self.version:08x}"
        assert self.header_bytes == 4096
        assert self.file_bytes == actual_sz, f"Size mismatch {self.file_bytes} != {actual_sz}"
        assert self.tensor_count == Q4_VIS_NUM_TENSORS
        assert self.tensor_dir_off == 4096
        assert self.tensor_dir_bytes == Q4_VIS_NUM_TENSORS * 64
        assert self.data_off % Q4_VIS_DATA_ALIGN == 0
        assert self.reserved == b"\x00" * 3744, "Non-zero reserved header bytes"

        if require_crc32:
            if not (self.flags & Q4_VFLAG_HAS_HEADER_CRC32):
                raise ValueError("Q4V1 missing mandatory Q4_VFLAG_HAS_HEADER_CRC32 flag")
            if not (self.flags & Q4_VFLAG_HAS_DIR_CRC32):
                raise ValueError("Q4V1 missing mandatory Q4_VFLAG_HAS_DIR_CRC32 flag")
            if not (self.flags & Q4_VFLAG_HAS_DATA_CRC32):
                raise ValueError("Q4V1 missing mandatory Q4_VFLAG_HAS_DATA_CRC32 flag")

        hdr_crc_ok = False
        if self.flags & Q4_VFLAG_HAS_HEADER_CRC32:
            h_zero = bytearray(self.hdr_raw)
            h_zero[72:76] = b"\x00\x00\x00\x00"
            got_hcrc = crc32_ieee(h_zero)
            assert got_hcrc == self.header_crc32, f"header_crc32 0x{got_hcrc:08x} != 0x{self.header_crc32:08x}"
            hdr_crc_ok = True

        dir_crc_ok = False
        if self.flags & Q4_VFLAG_HAS_DIR_CRC32:
            got_dcrc = crc32_ieee(self.dir_raw)
            assert got_dcrc == self.dir_crc32, f"dir_crc32 0x{got_dcrc:08x} != 0x{self.dir_crc32:08x}"
            dir_crc_ok = True

        prev_end = self.data_off
        tensor_crcs_checked = 0
        for i, d in enumerate(self.descs):
            assert tensor_slot(d["tid"], d["layer_id"]) == i, f"Bad slot order at {i}"
            assert d["reserved"] == 0
            assert all(x == 0 for x in d["dims_raw"][d["ndims"] :])
            assert d["file_offset"] % self.tensor_align == 0
            assert d["file_offset"] >= prev_end, f"Overlap at slot {i}"
            assert d["file_offset"] + d["byte_size"] <= self.file_bytes
            assert d["n_elems"] == math.prod(d["dims"])
            row_elems = d["dims"][0] if d["ndims"] == 1 else (d["n_elems"] // d["dims"][0])
            assert d["row_stride_bytes"] == row_bytes_for(d["dtype"], row_elems)
            self._fp.seek(d["file_offset"])
            raw = self._fp.read(d["byte_size"])
            if require_crc32 and not (d["flags"] & Q4_VTFLAG_HAS_CRC32):
                raise ValueError(f"Q4V1 slot {i} missing mandatory Q4_VTFLAG_HAS_CRC32 flag")
            if d["flags"] & Q4_VTFLAG_HAS_CRC32:
                got_tc = crc32_ieee(raw)
                assert got_tc == d["crc32"], f"slot {i} crc32 mismatch"
                tensor_crcs_checked += 1
            # Verify zeroed tail padding lanes for Q8_0 K % 32 != 0 (e.g. K=4304)
            if d["dtype"] == Q4_VDT_Q8_0 and (row_elems % 32) != 0:
                assert d["flags"] & Q4_VTFLAG_Q8_TAIL_ZPAD
                nblk = (row_elems + 31) // 32
                rem = row_elems % 32
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(d["dims"][0], nblk, 34)
                assert int(arr[:, nblk - 1, 2 + rem :].max()) == 0, f"slot {i} non-zero Q8_0 tail!"
            prev_end = d["file_offset"] + d["byte_size"]

        data_crc_ok = False
        if self.flags & Q4_VFLAG_HAS_DATA_CRC32:
            self._fp.seek(self.data_off)
            dc = 0
            rem_b = self.file_bytes - self.data_off
            while rem_b > 0:
                blk = self._fp.read(min(rem_b, 4 << 20))
                if not blk:
                    raise IOError("Unexpected EOF during data_crc32")
                dc = crc32_ieee(blk, dc)
                rem_b -= len(blk)
            assert dc == self.data_crc32, f"data_crc32 0x{dc:08x} != 0x{self.data_crc32:08x}"
            data_crc_ok = True

        return {
            "tensor_crcs_checked": tensor_crcs_checked,
            "tensor_count": self.tensor_count,
            "header_crc32_ok": hdr_crc_ok,
            "dir_crc32_ok": dir_crc_ok,
            "data_crc32_ok": data_crc_ok,
        }

    def load_f32(self, tid: int, layer_id: int = Q4_VIS_LAYER_GLOBAL) -> np.ndarray:
        sl = tensor_slot(tid, layer_id)
        d = self.descs[sl]
        self._fp.seek(d["file_offset"])
        raw = self._fp.read(d["byte_size"])
        shape = tuple(d["dims"])
        dt = d["dtype"]
        if dt == Q4_VDT_F32:
            return np.frombuffer(raw, dtype="<f4").copy().reshape(shape)
        if dt == Q4_VDT_F16:
            return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
        if dt == Q4_VDT_BF16:
            return bf16_bytes_to_f32(raw, shape)
        if dt == Q4_VDT_Q8_0:
            row_elems = d["n_elems"] // shape[0]
            return decode_q8_0(raw, shape[0], row_elems).reshape(shape)
        if dt == Q4_VDT_Q8_ROW:
            row_elems = d["n_elems"] // shape[0]
            return decode_q8_row(raw, shape[0], row_elems).reshape(shape)
        raise ValueError(f"Unsupported dtype {dt}")


# --------------------------------------------------------------------------- #
# Exact FP32 `qwen4_moe_vision` Forward Reference (QWEN4_VISION_SPEC.md §4)   #
# --------------------------------------------------------------------------- #


def make_test_image(w: int, h: int) -> np.ndarray:
    """Deterministic geometric RGB uint8 [H, W, 3] per QWEN4_VISION_SPEC.md §8."""
    xs = np.arange(w, dtype=np.int32)[None, :]
    ys = np.arange(h, dtype=np.int32)[:, None]
    r = ((xs * 255) // max(1, w - 1)).astype(np.uint8)
    g = ((ys * 255) // max(1, h - 1)).astype(np.uint8)
    r = np.broadcast_to(r, (h, w))
    g = np.broadcast_to(g, (h, w))
    b = ((xs ^ ys) & 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1).copy()


def layer_norm_f64(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xd = x.astype(np.float64)
    mu = xd.mean(axis=-1, keepdims=True)
    var = ((xd - mu) ** 2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    return ((xd - mu) * inv * w.astype(np.float64) + b.astype(np.float64)).astype(np.float32)


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    k = math.sqrt(2.0 / math.pi)
    xf = x.astype(np.float32)
    return (0.5 * xf * (1.0 + np.tanh(k * xf * (1.0 + 0.044715 * xf * xf)))).astype(np.float32)


def gelu_erf(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    xf = x.astype(np.float64)
    return (0.5 * xf * (1.0 + erf(xf / math.sqrt(2.0)))).astype(np.float32)


def run_vit_forward(rgb_u8: np.ndarray, loader, merger_act: str = "tanh",
                    capture_inter: bool = False) -> Tuple[np.ndarray, dict]:
    """Exact still-image Qwen4 ViT forward pass (QWEN4_VISION_SPEC.md §4)."""
    h_px, w_px, ch = rgb_u8.shape
    assert ch == 3 and h_px % 32 == 0 and w_px % 32 == 0
    P, D, H, HD = 16, 1152, 16, 72
    ph, pw = h_px // P, w_px // P
    ny, nx = ph // 2, pw // 2
    n_tok = ph * pw
    m_tok = ny * nx

    # Normalize RGB uint8 -> CHW float32 in [-1, 1]
    chw = ((rgb_u8.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1).copy()

    # Step 1: 2x2 spatial-merge token order (0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1))
    t_idx = np.arange(n_tok, dtype=np.int32)
    b_idx = t_idx >> 2
    r_idx = t_idx & 3
    ty = ((b_idx // nx) << 1) | (r_idx >> 1)
    tx = ((b_idx % nx) << 1) | (r_idx & 1)

    # Step 2: Patch embedding (still image duplicates frame -> sum temporal taps 0 + 1)
    w_patch = loader(1, Q4_VIS_LAYER_GLOBAL)
    b_patch = loader(2, Q4_VIS_LAYER_GLOBAL)
    if w_patch.shape[2] == 2:
        w_still = (w_patch[:, :, 0, :, :] + w_patch[:, :, 1, :, :]).reshape(D, 3 * P * P)
    else:
        w_still = w_patch.reshape(D, 3 * P * P)

    patches = np.empty((n_tok, 3 * P * P), dtype=np.float32)
    for t in range(n_tok):
        py, px = int(ty[t]) * P, int(tx[t]) * P
        patches[t] = chw[:, py : py + P, px : px + P].reshape(-1)
    x = patches @ w_still.T + b_patch[None, :]
    inter: dict = {}
    if capture_inter:
        inter["pixels_chw"] = chw
        inter["patch_embed_out"] = x.copy()

    # Step 3: 48x48 bilinear positional embedding (align_corners = true)
    pos_tbl = loader(3, Q4_VIS_LAYER_GLOBAL).reshape(48, 48, D)
    sfx = (pw - 1.0) / 47.0 if pw > 1 else pw / 48.0
    sfy = (ph - 1.0) / 47.0 if ph > 1 else ph / 48.0
    fy = ty.astype(np.float64) / sfy
    fx = tx.astype(np.float64) / sfx
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, 47)
    x0 = np.clip(np.floor(fx).astype(np.int32), 0, 47)
    y1 = np.clip(y0 + 1, 0, 47)
    x1 = np.clip(x0 + 1, 0, 47)
    dy = np.clip(fy - y0, 0.0, 1.0).astype(np.float32)[:, None]
    dx = np.clip(fx - x0, 0.0, 1.0).astype(np.float32)[:, None]
    pos_add = (
        pos_tbl[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + pos_tbl[y0, x1] * dx * (1.0 - dy)
        + pos_tbl[y1, x0] * (1.0 - dx) * dy
        + pos_tbl[y1, x1] * dx * dy
    )
    x = (x + pos_add).astype(np.float32)
    if capture_inter:
        inter["pos_embed_interp"] = pos_add.copy()
        inter["pos_added_out"] = x.copy()

    # Step 4: 2D ViT RoPE (NeoX split-half, half=36, quarter=18, theta=10000)
    half, quarter = HD // 2, HD // 4
    inv_freq = np.power(10000.0, -2.0 * np.arange(quarter, dtype=np.float64) / float(half))
    ang_y = ty.astype(np.float64)[:, None] * inv_freq[None, :]
    ang_x = tx.astype(np.float64)[:, None] * inv_freq[None, :]
    ang = np.concatenate([ang_y, ang_x], axis=-1)  # [N, 36]
    rcos = np.cos(ang).astype(np.float32)[:, None, :]  # [N, 1, 36]
    rsin = np.sin(ang).astype(np.float32)[:, None, :]

    scale = np.float32(1.0 / math.sqrt(float(HD)))

    # Step 5: 27 Global Bidirectional Transformer Blocks
    for lid in range(Q4_VIS_DEPTH):
        ln1_w = loader(10, lid)
        ln1_b = loader(11, lid)
        qkv_w = loader(12, lid)
        qkv_b = loader(13, lid)
        o_w = loader(14, lid)
        o_b = loader(15, lid)
        ln2_w = loader(16, lid)
        ln2_b = loader(17, lid)
        fc1_w = loader(18, lid)
        fc1_b = loader(19, lid)
        fc2_w = loader(20, lid)
        fc2_b = loader(21, lid)

        h1 = layer_norm_f64(x, ln1_w, ln1_b, 1e-6)
        qkv = h1 @ qkv_w.T + qkv_b[None, :]
        q = qkv[:, 0:D].reshape(n_tok, H, HD).copy()
        k = qkv[:, D : 2 * D].reshape(n_tok, H, HD).copy()
        v = qkv[:, 2 * D : 3 * D].reshape(n_tok, H, HD)

        # Apply NeoX RoPE to Q and K
        q0, q1 = q[:, :, :half].copy(), q[:, :, half:].copy()
        q[:, :, :half] = q0 * rcos - q1 * rsin
        q[:, :, half:] = q0 * rsin + q1 * rcos
        k0, k1 = k[:, :, :half].copy(), k[:, :, half:].copy()
        k[:, :, :half] = k0 * rcos - k1 * rsin
        k[:, :, half:] = k0 * rsin + k1 * rcos

        # [H, N, HD]
        qh = q.transpose(1, 0, 2)
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        sc = np.matmul(qh, kh.transpose(0, 2, 1)) * scale
        sc -= sc.max(axis=-1, keepdims=True)
        ex = np.exp(sc)
        attn = ex / ex.sum(axis=-1, keepdims=True)
        ctx = np.matmul(attn, vh).transpose(1, 0, 2).reshape(n_tok, D)

        x = x + (ctx @ o_w.T + o_b[None, :])
        h2 = layer_norm_f64(x, ln2_w, ln2_b, 1e-6)
        u = gelu_tanh(h2 @ fc1_w.T + fc1_b[None, :])
        x = x + (u @ fc2_w.T + fc2_b[None, :])

        if capture_inter and lid in (0, 26):
            inter[f"blk{lid}_out"] = x.copy()

    # Step 6: PRE-MERGE LayerNorm [1152] -> reshape [M, 4608] -> MLP -> [M, 2048]
    mn_w = loader(30, Q4_VIS_LAYER_GLOBAL)
    mn_b = loader(31, Q4_VIS_LAYER_GLOBAL)
    m1_w = loader(32, Q4_VIS_LAYER_GLOBAL)
    m1_b = loader(33, Q4_VIS_LAYER_GLOBAL)
    m2_w = loader(34, Q4_VIS_LAYER_GLOBAL)
    m2_b = loader(35, Q4_VIS_LAYER_GLOBAL)

    h_post = layer_norm_f64(x, mn_w, mn_b, 1e-6)
    if capture_inter:
        inter["merger_norm_out"] = h_post.copy()
    h_merged = h_post.reshape(m_tok, 4 * D)
    m1_pre = h_merged @ m1_w.T + m1_b[None, :]
    if merger_act == "erf":
        m1 = gelu_erf(m1_pre)
    else:
        m1 = gelu_tanh(m1_pre)
    out = (m1 @ m2_w.T + m2_b[None, :]).astype(np.float32)
    if capture_inter:
        inter["merger_fc1_pre"] = m1_pre.copy()
    return out, inter


def write_q4ve(path: Path, emb_f32: np.ndarray, grid_y: int, grid_x: int,
               src_w: int, src_h: int) -> str:
    arr = np.ascontiguousarray(emb_f32, dtype="<f4")
    m_tok, out_dim = arr.shape
    assert m_tok == grid_y * grid_x and out_dim == Q4_VIS_OUT_HIDDEN_SIZE
    payload = arr.tobytes()
    dcrc = crc32_ieee(payload)
    hdr = struct.pack(
        EMB_FMT,
        Q4_VIS_EMB_MAGIC, Q4_VIS_VERSION, Q4_VDT_F32, m_tok,
        1, grid_y, grid_x, out_dim,
        src_w, src_h, src_w, src_h,
        dcrc, 0, len(payload),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + payload)
    return sha256_file(path)


def generate_goldens(src_st: Path, golden_dir: Path,
                     q4v_fp16: Optional[Path] = None,
                     q4v_q8: Optional[Path] = None) -> dict:
    t0 = time.monotonic()
    slot_to_name: Dict[Tuple[int, int], str] = {}
    for n, (tid, _) in FRONT_TIDS.items():
        slot_to_name[(tid, Q4_VIS_LAYER_GLOBAL)] = n
    for n, (tid, _) in MERGER_TIDS.items():
        slot_to_name[(tid, Q4_VIS_LAYER_GLOBAL)] = n
    for lid in range(Q4_VIS_DEPTH):
        for suf, (tid, _) in BLOCK_SUFFIX_TIDS.items():
            slot_to_name[(tid, lid)] = f"model.visual.blocks.{lid}.{suf}"

    rgb_sq = make_test_image(224, 224)
    rgb_rect = make_test_image(384, 256)

    with SafetensorsReader(src_st) as srd:
        def st_load(tid: int, lid: int) -> np.ndarray:
            return srd.read_f32(slot_to_name[(tid, lid)])

        emb_ref, inter = run_vit_forward(rgb_sq, st_load, merger_act="tanh", capture_inter=True)
        # Check exact erf vs gelu_pytorch_tanh on merger linear_fc1
        m2_w = st_load(34, Q4_VIS_LAYER_GLOBAL)
        m2_b = st_load(35, Q4_VIS_LAYER_GLOBAL)
        emb_erf = (gelu_erf(inter["merger_fc1_pre"]) @ m2_w.T + m2_b[None, :]).astype(np.float32)
        cos_tanh_erf = cosine_sim(emb_ref, emb_erf)
        max_tanh_erf = float(np.max(np.abs(emb_ref - emb_erf)))
        print(f"[golden] 224x224 -> {emb_ref.shape} range=[{emb_ref.min():.4f}, {emb_ref.max():.4f}] "
              f"norm={np.linalg.norm(emb_ref):.4f} "
              f"(merger tanh vs erf: cos={cos_tanh_erf:.8f}, max_diff={max_tanh_erf:.3e})",
              flush=True)

        # Non-square 384x256 (nx=12, ny=8, M=96) to catch X/Y swap bugs!
        emb_rect, _ = run_vit_forward(rgb_rect, st_load, merger_act="tanh", capture_inter=False)
        print(f"[golden] 384x256 -> {emb_rect.shape} range=[{emb_rect.min():.4f}, {emb_rect.max():.4f}] "
              f"norm={np.linalg.norm(emb_rect):.4f}", flush=True)

    assert np.isfinite(emb_ref).all() and np.isfinite(emb_rect).all()

    metrics: dict = {
        "sq_shape": list(emb_ref.shape),
        "sq_min": float(emb_ref.min()),
        "sq_max": float(emb_ref.max()),
        "sq_l2": float(np.linalg.norm(emb_ref)),
        "merger_tanh_vs_erf_cos": cos_tanh_erf,
        "merger_tanh_vs_erf_max_abs": max_tanh_erf,
        "rect_shape": list(emb_rect.shape),
        "rect_l2": float(np.linalg.norm(emb_rect)),
    }
    npz_data: dict = {
        "rgb_u8": rgb_sq,
        "pixels_chw": inter["pixels_chw"],
        "patch_embed_out": inter["patch_embed_out"],
        "pos_embed_interp": inter["pos_embed_interp"],
        "blk0_out": inter["blk0_out"],
        "blk26_out": inter["blk26_out"],
        "merger_norm_out": inter["merger_norm_out"],
        "vis_emb_bf16_ref": emb_ref,
        "vis_emb_bf16_merger_erf": emb_erf,
        "rect_rgb_u8": rgb_rect,
        "rect_vis_emb_bf16_ref": emb_rect,
        # Sample M-RoPE 3D positions for: [<|vision_start|>, 49 x <|image_pad|>, <|vision_end|>, text]
        "mrope_sq_pos3d": np.array(
            [[0, 0, 0]]
            + [[1, 1 + (j // 7), 1 + (j % 7)] for j in range(49)]
            + [[8, 8, 8], [9, 9, 9]],
            dtype=np.int32,
        ),
        "mrope_sq_delta": np.array([-42], dtype=np.int32),
        "mrope_rect_delta": np.array([-84], dtype=np.int32),
    }

    for tag, qpath, min_flat_cos, min_tok_cos in [
        ("fp16", q4v_fp16, 0.9999, 0.9995),
        ("q8_0", q4v_q8, 0.9990, 0.9980),
    ]:
        if qpath is None or not qpath.is_file():
            continue
        with Q4VReader(qpath) as qr:
            emb_q, _ = run_vit_forward(rgb_sq, qr.load_f32, merger_act="tanh", capture_inter=False)
        flat_c = cosine_sim(emb_ref, emb_q)
        tok_cs = [cosine_sim(emb_ref[i], emb_q[i]) for i in range(emb_ref.shape[0])]
        min_tc = min(tok_cs)
        mad = float(np.max(np.abs(emb_ref - emb_q)))
        mean_ad = float(np.mean(np.abs(emb_ref - emb_q)))
        print(f"[parity] {qpath.name} vs BF16-FP32 oracle: flat_cos={flat_c:.7f} "
              f"min_tok_cos={min_tc:.7f} max_abs={mad:.4e} mean_abs={mean_ad:.4e}", flush=True)
        assert flat_c >= min_flat_cos, f"{tag} flat_cos {flat_c} < {min_flat_cos}"
        assert min_tc >= min_tok_cos, f"{tag} min_tok_cos {min_tc} < {min_tok_cos}"
        metrics[f"{tag}_flat_cos"] = flat_c
        metrics[f"{tag}_min_tok_cos"] = min_tc
        metrics[f"{tag}_max_abs"] = mad
        metrics[f"{tag}_mean_abs"] = mean_ad
        npz_data[f"vis_emb_{tag}_q4v"] = emb_q

    golden_dir.mkdir(parents=True, exist_ok=True)
    p_npz = golden_dir / "golden_vis_test.npz"
    p_f32 = golden_dir / "golden_vis_test.f32"
    p_rgb = golden_dir / "golden_vis_test_rgb.u8"
    p_q4ve = golden_dir / "golden_vis_test.q4ve"
    p_rect_q4ve = golden_dir / "golden_vis_rect_384x256.q4ve"

    np.savez_compressed(p_npz, **npz_data)
    p_f32.write_bytes(np.ascontiguousarray(emb_ref, dtype="<f4").tobytes())
    p_rgb.write_bytes(np.ascontiguousarray(rgb_sq, dtype=np.uint8).tobytes())
    sha_q4ve = write_q4ve(p_q4ve, emb_ref, 7, 7, 224, 224)
    sha_rect = write_q4ve(p_rect_q4ve, emb_rect, 8, 12, 384, 256)

    metrics["files"] = {
        p_npz.name: {"bytes": p_npz.stat().st_size, "sha256": sha256_file(p_npz)},
        p_f32.name: {"bytes": p_f32.stat().st_size, "sha256": sha256_file(p_f32)},
        p_rgb.name: {"bytes": p_rgb.stat().st_size, "sha256": sha256_file(p_rgb)},
        p_q4ve.name: {"bytes": p_q4ve.stat().st_size, "sha256": sha_q4ve},
        p_rect_q4ve.name: {"bytes": p_rect_q4ve.stat().st_size, "sha256": sha_rect},
    }
    metrics["elapsed_s"] = round(time.monotonic() - t0, 2)
    print(f"[golden] Saved 5 fixtures in {golden_dir} ({metrics['elapsed_s']}s)", flush=True)
    return metrics


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pack & verify Qwen4-35B-A3B .q4v (Q4V1) vision tower.")
    ap.add_argument("--from-hf", default="", help="HF repo ID to stream via HTTP Range (e.g. Qwen/Qwen4-35B-A3B).")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--save-raw-st", default="", help="Path to write streamed BF16 safetensors cache.")
    ap.add_argument("--src", default="", help="Local BF16 safetensors containing all 333 model.visual.* tensors.")
    ap.add_argument("--out", default="", help="Output primary .q4v path (default dtype controlled by --dtype).")
    ap.add_argument("--dtype", default="f16", choices=sorted(DTYPE_FROM_NAME.keys()))
    ap.add_argument("--q8", action="store_true", help="Shorthand for --dtype q8_0 when using --out.")
    ap.add_argument("--out-q8", default="", help="Optional second output path packed as Q8_0.")
    ap.add_argument("--out-q8-row", default="", help="Optional output path packed as Q8_ROW.")
    ap.add_argument("--norm-dtype", default="f32", choices=("f32", "f16", "bf16"))
    ap.add_argument("--align", type=int, default=Q4_VIS_TENSOR_ALIGN_DEF)
    ap.add_argument("--still-sum", action="store_true", help="Pre-sum Conv3D temporal taps t=0+t=1.")
    ap.add_argument("--verify", action="store_true", help="Run full CRC32 + alignment + tail-zero check after packing.")
    ap.add_argument("--verify-only", default="", help="Verify an existing .q4v file and exit.")
    ap.add_argument("--golden-dir", default="", help="Emit 224x224 & 384x256 real-weights FP32 goldens here.")
    ap.add_argument("--summary-json", default="", help="Optional path to save machine-readable report JSON.")
    args = ap.parse_args(argv)

    if args.verify_only:
        p = Path(args.verify_only)
        with Q4VReader(p) as qr:
            vres = qr.verify(require_crc32=True)
        print(
            f"[PASS] verified {p} ({p.stat().st_size:,} B, "
            f"{vres['tensor_crcs_checked']}/{vres['tensor_count']} CRCs, "
            f"hdr={vres['header_crc32_ok']} dir={vres['dir_crc32_ok']} data={vres['data_crc32_ok']})"
        )
        return 0

    src_sha: Optional[bytes] = None
    if args.src:
        src_st = Path(args.src)
        if not src_st.is_file():
            print(f"[err] --src not found: {src_st}", file=sys.stderr)
            return 2
    elif args.from_hf:
        if not args.save_raw_st:
            print("[err] --save-raw-st required with --from-hf", file=sys.stderr)
            return 2
        src_st = Path(args.save_raw_st)
        tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        src_sha = stream_visual_from_hf(args.from_hf, args.rev, src_st, args.workers, tok)
    else:
        ap.print_help()
        return 2

    norm_dt = DTYPE_FROM_NAME[args.norm_dtype]
    report: dict = {"src_safetensors": str(src_st), "packs": []}
    fp16_path: Optional[Path] = None
    q8_path: Optional[Path] = None

    if args.out:
        wdt = Q4_VDT_Q8_0 if args.q8 else DTYPE_FROM_NAME[args.dtype]
        op = Path(args.out)
        info = pack_q4v(src_st, op, wdt, norm_dt, args.align, args.still_sum, src_sha)
        if args.verify:
            with Q4VReader(op) as qr:
                qr.verify()
            print(f"[verify] PASS {op.name} (333/333 CRCs, hdr/dir/data CRC32 OK)", flush=True)
        report["packs"].append(info)
        if wdt == Q4_VDT_F16:
            fp16_path = op
        elif wdt == Q4_VDT_Q8_0:
            q8_path = op

    if args.out_q8:
        op8 = Path(args.out_q8)
        info8 = pack_q4v(src_st, op8, Q4_VDT_Q8_0, norm_dt, args.align, args.still_sum, src_sha)
        if args.verify:
            with Q4VReader(op8) as qr:
                qr.verify()
            print(f"[verify] PASS {op8.name} (333/333 CRCs, Q8_0 K=4304 tail zeros OK)", flush=True)
        report["packs"].append(info8)
        q8_path = op8

    if args.out_q8_row:
        opr = Path(args.out_q8_row)
        infor = pack_q4v(src_st, opr, Q4_VDT_Q8_ROW, norm_dt, args.align, args.still_sum, src_sha)
        if args.verify:
            with Q4VReader(opr) as qr:
                qr.verify()
            print(f"[verify] PASS {opr.name} (333/333 CRCs, Q8_ROW OK)", flush=True)
        report["packs"].append(infor)

    if args.golden_dir:
        report["golden"] = generate_goldens(src_st, Path(args.golden_dir), fp16_path, q8_path)

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[json] wrote {sp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
