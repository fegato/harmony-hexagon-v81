#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v7/calibrate_ace_gsp.py
================================

Offline 20 KiB Global Significance Prior (GSP) Calibrator & `Q4AC` v1 Binary
Emitter/Verifier for Harmony V7 8 GB Cold-Miss-Only `ACE` (`arXiv:2609.05228`)
+ Watch-Your-Norms Eq. 4 `token_alpha` (`arXiv:2612.13386`, matching
`dsp/moe_fused.c:3854-3982` 1:1).

Binary Format (`Q4AC` v1 — exact 1:1 ABI parity with `include/q4_8gb_ace_skip.h`):
  - Header:  256 bytes (`Q4AC` magic `0x43413451`, version `0x00010000`,
             flags, `n_layers=40`, `n_experts=256`, FP16/UQ16 encoding,
             `protected_top_r >= 4`, `max_skips_per_layer <= 4`, IEEE 802.3
             `header_crc32` & `payload_crc32`, global calibrated guardrails,
             and `layer_thresh[40]` FP32 calibrated thresholds).
  - Payload: 20,480 bytes (`40 * 256 * 2 B` = exact `20 KiB` FP16/UQ16 GSP table).
  - Total:   20,736 bytes (`20.25 KiB`, 128-byte HVX aligned).

Pure Python 3 standard library (`struct`, `zlib`, `math`, `json`) with optional
lazy `numpy` support when loading `.npz` routing/norm trace archives.

Rule-0 / Rule-1 / Rule-2 Discipline:
  - Real-data mode (`--trace-json` / `--trace-npz` + optional `--gsp-norms-json`)
    computes GSP from actual calibration routing/output-norm or weight spectral
    norm traces and calibrates per-layer thresholds under strict Arabic-entropy
    and Eq. 4 kept-mass guardrails.
  - Synthetic unit mode (`--mode synthetic_unit`) uses Zipf-Mandelbrot traces
    strictly for deterministic unit testing and UFS byte-saving verification
    (explicitly tagged synthetic — never a substitute for real checkpoint eval).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# 1. Normative Q4AC v1 Binary Constants (1:1 with include/q4_8gb_ace_skip.h)
# =============================================================================

Q4_MAGIC_ACE = 0x43413451          # "Q4AC" little-endian
Q4_ACE_VERSION_V1 = 0x00010000     # v1.0
Q4_ACE_HEADER_BYTES = 256
Q4_ACE_NUM_LAYERS = 40
Q4_ACE_NUM_EXPERTS = 256
Q4_ACE_GSP_ENTRIES = Q4_ACE_NUM_LAYERS * Q4_ACE_NUM_EXPERTS  # 10,240
Q4_ACE_GSP_PAYLOAD_BYTES = Q4_ACE_GSP_ENTRIES * 2            # 20,480 B (20 KiB)
Q4_ACE_FILE_BYTES = Q4_ACE_HEADER_BYTES + Q4_ACE_GSP_PAYLOAD_BYTES  # 20,736 B

Q4_ACE_FLAG_HAS_CRC32 = 1 << 0
Q4_ACE_FLAG_HAS_LAYER_THRESH = 1 << 1
Q4_ACE_FLAG_GSP_FP16 = 1 << 2
Q4_ACE_FLAG_GSP_UQ16 = 1 << 3
Q4_ACE_KNOWN_FLAGS = (
    Q4_ACE_FLAG_HAS_CRC32
    | Q4_ACE_FLAG_HAS_LAYER_THRESH
    | Q4_ACE_FLAG_GSP_FP16
    | Q4_ACE_FLAG_GSP_UQ16
)

Q4_ACE_ENC_FP16 = 1
Q4_ACE_ENC_UQ16 = 2

Q4_ACE_PROTECTED_TOP_R = 4
Q4_ACE_DEFAULT_MAX_SKIPS = 3
Q4_ACE_MAX_ALLOWED_SKIPS = 4
Q4_ACE_EQ4_DENOM_FLOOR = 1.0e-8
Q4_ACE_DEFAULT_COLD_EXPERT_BYTES = 592 * 1024  # V7 fq1p5 cold tail (592 KiB)

Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS = 1.98
Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS = 1.88
Q4_ACE_DEFAULT_TOP4_MASS_MIN = 0.65
Q4_ACE_DEFAULT_MIN_KEPT_MASS = 0.85
Q4_ACE_DEFAULT_TARGET_COLD_SKIP = 0.35
Q4_ACE_DEFAULT_ARABIC_MIN_ALPHA = 0.94

# Header struct layout (256 B exact):
#   0..23:  <4I3H2B   (magic, version, hdr_bytes, flags, n_layers, n_experts, enc, prot_r, max_skips)
#  24..35:  <3I       (header_crc32, payload_crc32, payload_bytes)
#  36..59:  <6f       (default_thresh, ent_guard, min_kept_mass, target_skip, q16_scale, top4_min)
#  60..95:  <9I       (reserved0[9])
#  96..255: <40f      (layer_thresh[40])
_HDR_FMT = "<4I3H2B3I6f9I40f"
assert struct.calcsize(_HDR_FMT) == Q4_ACE_HEADER_BYTES


# =============================================================================
# 2. IEEE 802.3 CRC32 & FP16/UQ16 Helpers (Bit-Exact Parity with C11)
# =============================================================================

def crc32_ieee(data: bytes) -> int:
    """Standard IEEE 802.3 CRC32 matching q4_ace_crc32_ieee() byte-for-byte."""
    return zlib.crc32(data) & 0xFFFFFFFF


def header_crc32(hdr_bytes: bytes) -> int:
    """Compute header CRC32 with bytes [24..27] zeroed."""
    if len(hdr_bytes) != Q4_ACE_HEADER_BYTES:
        raise ValueError(f"header length must be {Q4_ACE_HEADER_BYTES}, got {len(hdr_bytes)}")
    zeroed = hdr_bytes[:24] + b"\x00\x00\x00\x00" + hdr_bytes[28:]
    return crc32_ieee(zeroed)


def f32_to_fp16_u16(val: float) -> int:
    """Encode non-negative finite float into IEEE-754 binary16 uint16."""
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"GSP value must be finite and >= 0.0, got {val!r}")
    if val > 65504.0:
        val = 65504.0
    raw_bytes = struct.pack("<e", float(val))
    raw_u16 = struct.unpack("<H", raw_bytes)[0]
    if (raw_u16 & 0x8000) != 0 or (raw_u16 & 0x7C00) == 0x7C00:
        raise ValueError(f"Encoded FP16 value invalid (0x{raw_u16:04x}) for {val!r}")
    return raw_u16


def fp16_u16_to_f32(raw_u16: int) -> float:
    """Decode IEEE-754 binary16 uint16 to Python float."""
    return float(struct.unpack("<e", struct.pack("<H", raw_u16 & 0xFFFF))[0])


def fp16_u16_is_valid_nonneg_finite(raw_u16: int) -> bool:
    """Reject negative values, -0.0, +/-Inf, and NaN."""
    if (raw_u16 & 0x8000) != 0:
        return False
    if (raw_u16 & 0x7C00) == 0x7C00:
        return False
    return True


# =============================================================================
# 3. Q4AC v1 Binary Container Dataclass, Writer & Fail-Closed Verifier
# =============================================================================

@dataclass
class Q4ACTable:
    """In-memory representation of a 20 KiB Q4AC v1 GSP + threshold table."""

    gsp: List[List[float]]                     # [40][256] positive finite floats
    layer_thresh: List[float]                  # [40] calibrated per-layer thresholds
    default_score_thresh: float = 0.065
    entropy_guard_thresh: float = Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS
    min_kept_mass_ratio: float = Q4_ACE_DEFAULT_MIN_KEPT_MASS
    target_cold_skip_frac: float = Q4_ACE_DEFAULT_TARGET_COLD_SKIP
    top4_mass_guard_min: float = Q4_ACE_DEFAULT_TOP4_MASS_MIN
    protected_top_r: int = Q4_ACE_PROTECTED_TOP_R
    max_skips_per_layer: int = Q4_ACE_DEFAULT_MAX_SKIPS
    gsp_encoding: int = Q4_ACE_ENC_FP16
    gsp_q16_scale: float = 1.0
    has_layer_thresh: bool = True


def encode_q4ac_bytes(table: Q4ACTable) -> bytes:
    """Serialize a Q4ACTable to the exact 20,736-byte Q4AC v1 binary blob."""
    if len(table.gsp) != Q4_ACE_NUM_LAYERS:
        raise ValueError(f"gsp must have {Q4_ACE_NUM_LAYERS} layers, got {len(table.gsp)}")
    if len(table.layer_thresh) != Q4_ACE_NUM_LAYERS:
        raise ValueError(
            f"layer_thresh must have {Q4_ACE_NUM_LAYERS} entries, got {len(table.layer_thresh)}"
        )
    if not (Q4_ACE_PROTECTED_TOP_R <= table.protected_top_r <= 8):
        raise ValueError(f"protected_top_r must be in [4, 8], got {table.protected_top_r}")
    if not (0 <= table.max_skips_per_layer <= Q4_ACE_MAX_ALLOWED_SKIPS):
        raise ValueError(f"max_skips_per_layer must be in [0, 4], got {table.max_skips_per_layer}")
    if not (math.isfinite(table.default_score_thresh) and table.default_score_thresh >= 0.0):
        raise ValueError("default_score_thresh must be finite and >= 0")
    if not (math.isfinite(table.entropy_guard_thresh) and table.entropy_guard_thresh > 0.0):
        raise ValueError("entropy_guard_thresh must be finite and > 0")
    if not (math.isfinite(table.min_kept_mass_ratio) and 0.5 <= table.min_kept_mass_ratio <= 1.0):
        raise ValueError("min_kept_mass_ratio must be in [0.5, 1.0]")
    if not (math.isfinite(table.target_cold_skip_frac) and 0.0 <= table.target_cold_skip_frac <= 0.5):
        raise ValueError("target_cold_skip_frac must be in [0.0, 0.5]")
    if not (math.isfinite(table.top4_mass_guard_min) and 0.0 <= table.top4_mass_guard_min <= 1.0):
        raise ValueError("top4_mass_guard_min must be in [0.0, 1.0]")

    for l_idx, row in enumerate(table.gsp):
        if len(row) != Q4_ACE_NUM_EXPERTS:
            raise ValueError(f"gsp[{l_idx}] must have {Q4_ACE_NUM_EXPERTS} experts, got {len(row)}")
    for l_idx, th in enumerate(table.layer_thresh):
        if not math.isfinite(th) or th < 0.0:
            raise ValueError(f"layer_thresh[{l_idx}] must be finite and >= 0, got {th!r}")

    flags = Q4_ACE_FLAG_HAS_CRC32
    if table.has_layer_thresh:
        flags |= Q4_ACE_FLAG_HAS_LAYER_THRESH

    q16_scale = float(table.gsp_q16_scale)
    raw_u16_list: List[int] = []
    if table.gsp_encoding == Q4_ACE_ENC_FP16:
        flags |= Q4_ACE_FLAG_GSP_FP16
        q16_scale = 1.0
        for row in table.gsp:
            for v in row:
                raw_u16_list.append(f32_to_fp16_u16(float(v)))
    elif table.gsp_encoding == Q4_ACE_ENC_UQ16:
        flags |= Q4_ACE_FLAG_GSP_UQ16
        if not math.isfinite(q16_scale) or q16_scale <= 0.0:
            max_v = max((max(row) for row in table.gsp), default=1.0)
            q16_scale = max(float(max_v), 1.0)
        for row in table.gsp:
            for v in row:
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"GSP value must be finite and >= 0, got {fv!r}")
                q = int(round(min(fv / q16_scale, 1.0) * 65535.0))
                raw_u16_list.append(max(0, min(65535, q)))
    else:
        raise ValueError(f"Unsupported gsp_encoding={table.gsp_encoding}")

    payload = struct.pack(f"<{Q4_ACE_GSP_ENTRIES}H", *raw_u16_list)
    assert len(payload) == Q4_ACE_GSP_PAYLOAD_BYTES
    p_crc = crc32_ieee(payload)

    hdr_no_crc = struct.pack(
        _HDR_FMT,
        Q4_MAGIC_ACE,
        Q4_ACE_VERSION_V1,
        Q4_ACE_HEADER_BYTES,
        flags,
        Q4_ACE_NUM_LAYERS,
        Q4_ACE_NUM_EXPERTS,
        table.gsp_encoding,
        table.protected_top_r,
        table.max_skips_per_layer,
        0,  # header_crc32 placeholder
        p_crc,
        Q4_ACE_GSP_PAYLOAD_BYTES,
        float(table.default_score_thresh),
        float(table.entropy_guard_thresh),
        float(table.min_kept_mass_ratio),
        float(table.target_cold_skip_frac),
        q16_scale,
        float(table.top4_mass_guard_min),
        0, 0, 0, 0, 0, 0, 0, 0, 0,  # reserved0[9]
        *[float(x) for x in table.layer_thresh],
    )
    h_crc = header_crc32(hdr_no_crc)
    hdr = hdr_no_crc[:24] + struct.pack("<I", h_crc) + hdr_no_crc[28:]
    blob = hdr + payload
    assert len(blob) == Q4_ACE_FILE_BYTES
    return blob


def decode_and_verify_q4ac_bytes(blob: bytes) -> Q4ACTable:
    """Fail-closed Q4AC v1 parser matching q4_ace_ctx_load_buf() exactly."""
    if len(blob) != Q4_ACE_FILE_BYTES:
        raise ValueError(f"Invalid Q4AC size: expected {Q4_ACE_FILE_BYTES} B, got {len(blob)} B")

    hdr = blob[:Q4_ACE_HEADER_BYTES]
    payload = blob[Q4_ACE_HEADER_BYTES:]
    fields = struct.unpack(_HDR_FMT, hdr)

    (
        magic,
        version,
        hdr_bytes,
        flags,
        n_layers,
        n_experts,
        gsp_enc,
        prot_r,
        max_skips,
        hdr_crc,
        pay_crc,
        pay_bytes,
        def_thresh,
        ent_guard,
        min_kept_mass,
        target_skip,
        q16_scale,
        top4_min,
    ) = fields[:18]
    reserved0 = fields[18:27]
    layer_thresh = list(fields[27:67])

    if magic != Q4_MAGIC_ACE:
        raise ValueError(f"Bad Q4AC magic: 0x{magic:08x}")
    if version != Q4_ACE_VERSION_V1:
        raise ValueError(f"Unsupported Q4AC version: 0x{version:08x}")
    if hdr_bytes != Q4_ACE_HEADER_BYTES:
        raise ValueError(f"Bad header_bytes: {hdr_bytes}")
    if (flags & ~Q4_ACE_KNOWN_FLAGS) != 0:
        raise ValueError(f"Unknown Q4AC flags: 0x{flags:08x}")
    if (flags & Q4_ACE_FLAG_HAS_CRC32) == 0:
        raise ValueError("Missing mandatory Q4_ACE_FLAG_HAS_CRC32")
    if n_layers != Q4_ACE_NUM_LAYERS or n_experts != Q4_ACE_NUM_EXPERTS:
        raise ValueError(f"Bad Q4AC shape: {n_layers}x{n_experts} (expected 40x256)")
    if pay_bytes != Q4_ACE_GSP_PAYLOAD_BYTES:
        raise ValueError(f"Bad payload_bytes: {pay_bytes}")

    if gsp_enc == Q4_ACE_ENC_FP16:
        if (flags & Q4_ACE_FLAG_GSP_FP16) == 0 or (flags & Q4_ACE_FLAG_GSP_UQ16) != 0:
            raise ValueError("Inconsistent FP16 encoding flags")
    elif gsp_enc == Q4_ACE_ENC_UQ16:
        if (flags & Q4_ACE_FLAG_GSP_UQ16) == 0 or (flags & Q4_ACE_FLAG_GSP_FP16) != 0:
            raise ValueError("Inconsistent UQ16 encoding flags")
    else:
        raise ValueError(f"Unsupported gsp_encoding: {gsp_enc}")

    if not (Q4_ACE_PROTECTED_TOP_R <= prot_r <= 8):
        raise ValueError(f"protected_top_r out of range [4,8]: {prot_r}")
    if max_skips > Q4_ACE_MAX_ALLOWED_SKIPS:
        raise ValueError(f"max_skips_per_layer out of range [0,4]: {max_skips}")

    if header_crc32(hdr) != hdr_crc:
        raise ValueError("Q4AC header CRC32 mismatch")
    if crc32_ieee(payload) != pay_crc:
        raise ValueError("Q4AC payload CRC32 mismatch")

    if not (math.isfinite(def_thresh) and def_thresh >= 0.0):
        raise ValueError(f"Invalid default_score_thresh: {def_thresh!r}")
    if not (math.isfinite(ent_guard) and ent_guard > 0.0):
        raise ValueError(f"Invalid entropy_guard_thresh: {ent_guard!r}")
    if not (math.isfinite(min_kept_mass) and 0.5 <= min_kept_mass <= 1.0):
        raise ValueError(f"Invalid min_kept_mass_ratio: {min_kept_mass!r}")
    if not (math.isfinite(target_skip) and 0.0 <= target_skip <= 0.5):
        raise ValueError(f"Invalid target_cold_skip_frac: {target_skip!r}")
    if not (math.isfinite(q16_scale) and q16_scale > 0.0):
        raise ValueError(f"Invalid gsp_q16_scale: {q16_scale!r}")
    if not (math.isfinite(top4_min) and 0.0 <= top4_min <= 1.0):
        raise ValueError(f"Invalid top4_mass_guard_min: {top4_min!r}")
    if any(r != 0 for r in reserved0):
        raise ValueError("Non-zero reserved0 field in Q4AC header")
    for l_idx, th in enumerate(layer_thresh):
        if not math.isfinite(th) or th < 0.0:
            raise ValueError(f"Invalid layer_thresh[{l_idx}]: {th!r}")

    raw_vals = struct.unpack(f"<{Q4_ACE_GSP_ENTRIES}H", payload)
    gsp: List[List[float]] = []
    for l_idx in range(Q4_ACE_NUM_LAYERS):
        row: List[float] = []
        base = l_idx * Q4_ACE_NUM_EXPERTS
        for e_idx in range(Q4_ACE_NUM_EXPERTS):
            raw = raw_vals[base + e_idx]
            if gsp_enc == Q4_ACE_ENC_FP16:
                if not fp16_u16_is_valid_nonneg_finite(raw):
                    raise ValueError(
                        f"Invalid FP16 GSP entry at ({l_idx},{e_idx}): 0x{raw:04x}"
                    )
                row.append(fp16_u16_to_f32(raw))
            else:
                row.append((raw / 65535.0) * q16_scale)
        gsp.append(row)

    return Q4ACTable(
        gsp=gsp,
        layer_thresh=layer_thresh,
        default_score_thresh=def_thresh,
        entropy_guard_thresh=ent_guard,
        min_kept_mass_ratio=min_kept_mass,
        target_cold_skip_frac=target_skip,
        top4_mass_guard_min=top4_min,
        protected_top_r=prot_r,
        max_skips_per_layer=max_skips,
        gsp_encoding=gsp_enc,
        gsp_q16_scale=q16_scale,
        has_layer_thresh=bool(flags & Q4_ACE_FLAG_HAS_LAYER_THRESH),
    )


def write_q4ac(path: Path, table: Q4ACTable) -> bytes:
    """Write and round-trip verify a Q4AC v1 file on disk."""
    blob = encode_q4ac_bytes(table)
    decode_and_verify_q4ac_bytes(blob)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return blob


def read_and_verify_q4ac(path: Path) -> Q4ACTable:
    """Read and fail-closed verify a Q4AC v1 file from disk."""
    return decode_and_verify_q4ac_bytes(path.read_bytes())


# =============================================================================
# 4. Exact Python Reference of Cold-Miss-Only ACE + Eq. 4 token_alpha
# =============================================================================

@dataclass
class TraceEvent:
    """One token-layer routing observation from real or synthetic calibration traces."""

    layer_id: int
    expert_ids: Tuple[int, ...]         # length top_k (typically 8)
    router_probs: Tuple[float, ...]     # length top_k
    is_cached: Tuple[bool, ...]         # length top_k
    expert_bytes: Optional[Tuple[int, ...]] = None
    expert_out_norms: Optional[Tuple[float, ...]] = None
    is_arabic: bool = False


@dataclass
class SimulationSummary:
    total_evals: int = 0
    ram_hits: int = 0
    ram_hits_skipped: int = 0           # MUST ALWAYS BE 0
    top4_skipped: int = 0               # MUST ALWAYS BE 0
    cold_kept: int = 0
    cold_skipped: int = 0
    ufs_bytes_saved: int = 0
    total_cold_bytes_seen: int = 0
    entropy_guard_overrides: int = 0
    arabic_evals: int = 0
    arabic_overrides: int = 0
    arabic_cold_total: int = 0
    arabic_cold_skipped: int = 0
    sum_k_eff: float = 0.0
    sum_token_alpha: float = 0.0
    min_token_alpha: float = 1.0
    sum_arabic_alpha: float = 0.0
    per_layer_cold_total: List[int] = field(default_factory=lambda: [0] * Q4_ACE_NUM_LAYERS)
    per_layer_cold_skipped: List[int] = field(default_factory=lambda: [0] * Q4_ACE_NUM_LAYERS)

    @property
    def cold_skip_fraction(self) -> float:
        denom = self.cold_kept + self.cold_skipped
        return (self.cold_skipped / denom) if denom > 0 else 0.0

    @property
    def ufs_bytes_saved_fraction(self) -> float:
        return (
            (self.ufs_bytes_saved / self.total_cold_bytes_seen)
            if self.total_cold_bytes_seen > 0
            else 0.0
        )

    @property
    def mean_k_eff(self) -> float:
        return (self.sum_k_eff / self.total_evals) if self.total_evals > 0 else 0.0

    @property
    def mean_token_alpha(self) -> float:
        return (self.sum_token_alpha / self.total_evals) if self.total_evals > 0 else 1.0

    @property
    def arabic_mean_token_alpha(self) -> float:
        return (self.sum_arabic_alpha / self.arabic_evals) if self.arabic_evals > 0 else 1.0


def evaluate_event_ace_py(
    event: TraceEvent,
    gsp_layer: Sequence[float],
    thresh: float,
    entropy_guard_thresh: float = Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS,
    entropy_tighten_nats: float = Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS,
    top4_mass_guard_min: float = Q4_ACE_DEFAULT_TOP4_MASS_MIN,
    min_kept_mass_ratio: float = Q4_ACE_DEFAULT_MIN_KEPT_MASS,
    protected_top_r: int = Q4_ACE_PROTECTED_TOP_R,
    max_skips_per_layer: int = Q4_ACE_DEFAULT_MAX_SKIPS,
    arabic_hard_disable: bool = True,
    arabic_entropy_scale: float = 0.90,
    default_cold_bytes: int = Q4_ACE_DEFAULT_COLD_EXPERT_BYTES,
) -> Tuple[int, float, int, bool, int]:
    """
    Exact Python mirror of q4_ace_select_cold_misses() in src/q4_8gb_ace_skip.c.

    Returns:
      (keep_mask, token_alpha, ufs_bytes_saved, guard_overridden, n_skipped)
    """
    top_k = len(event.expert_ids)
    full_mask = (1 << top_k) - 1
    probs = event.router_probs
    sum_all = sum(probs)
    if sum_all <= 1.0e-30:
        return full_mask, 1.0, 0, False, 0

    # Descending probability rank order with lowest expert_id tie-break
    order = sorted(range(top_k), key=lambda idx: (-probs[idx], event.expert_ids[idx]))
    q_norm = [p / sum_all for p in probs]

    entropy_nats = 0.0
    top4_mass = 0.0
    for r, idx in enumerate(order):
        qr = q_norm[idx]
        if qr > 0.0:
            entropy_nats -= qr * math.log(qr)
        if r < protected_top_r:
            top4_mass += qr
    entropy_nats = max(0.0, entropy_nats)

    n_cold_total = sum(1 for c in event.is_cached if not c)
    if n_cold_total == 0:
        return full_mask, 1.0, 0, False, 0

    if event.is_arabic and arabic_hard_disable:
        return full_mask, 1.0, 0, True, 0

    eff_thresh = thresh
    max_skips_eff = max_skips_per_layer
    ent_guard = entropy_guard_thresh
    ent_tight = entropy_tighten_nats
    guard_overridden = False

    if event.is_arabic and not arabic_hard_disable:
        ent_guard *= arabic_entropy_scale
        ent_tight *= arabic_entropy_scale
        eff_thresh *= 0.5
        max_skips_eff = min(max_skips_eff, 1)
        guard_overridden = True

    if entropy_nats > ent_guard or top4_mass < top4_mass_guard_min:
        return full_mask, 1.0, 0, True, 0

    if 0.0 < ent_tight < ent_guard and entropy_nats > ent_tight:
        frac = max(0.0, min(1.0, (ent_guard - entropy_nats) / (ent_guard - ent_tight)))
        eff_thresh *= frac
        max_skips_eff = min(max_skips_eff, 1)
        guard_overridden = True

    # Collect ONLY uncached rank >= protected_top_r candidates
    cands: List[Tuple[float, int, int, int, float, int]] = []
    for r in range(protected_top_r, top_k):
        idx = order[r]
        if event.is_cached[idx]:
            continue
        eid = event.expert_ids[idx]
        score = q_norm[idx] * gsp_layer[eid]
        ebytes = event.expert_bytes[idx] if event.expert_bytes is not None else default_cold_bytes
        cands.append((score, -r, -eid, idx, q_norm[idx], ebytes))

    # Ascending score, tie-break higher rank (smaller -r), higher expert_id (smaller -eid)
    cands.sort(key=lambda t: (t[0], t[1], t[2]))

    keep_mask = full_mask
    kept_mass = 1.0
    n_skipped = 0
    bytes_saved = 0
    for score, _nr, _neid, idx, qr, ebytes in cands:
        if n_skipped >= max_skips_eff:
            break
        if score >= eff_thresh:
            break
        next_mass = kept_mass - qr
        if next_mass + 1.0e-6 < min_kept_mass_ratio:
            continue
        keep_mask &= ~(1 << idx)
        kept_mass = next_mass
        n_skipped += 1
        bytes_saved += ebytes

    if n_skipped == 0:
        return full_mask, 1.0, 0, guard_overridden, 0

    denom = max(sum_all, Q4_ACE_EQ4_DENOM_FLOOR)
    sum_kept = sum(probs[i] for i in range(top_k) if (keep_mask & (1 << i)) != 0)
    token_alpha = max(0.0, min(1.0, sum_kept / denom))
    return keep_mask, token_alpha, bytes_saved, guard_overridden, n_skipped


# =============================================================================
# 5. GSP Estimator & Per-Layer Threshold Calibrator with Arabic Guardrails
# =============================================================================

def normalize_gsp_table(raw_gsp: Sequence[Sequence[float]], eps: float = 1.0e-4) -> List[List[float]]:
    """
    Normalize each layer's 256 GSP scores by the layer median so median == 1.0
    and all entries fit cleanly in positive finite FP16 [eps, 65504.0].
    """
    if len(raw_gsp) != Q4_ACE_NUM_LAYERS:
        raise ValueError(f"Expected {Q4_ACE_NUM_LAYERS} layers, got {len(raw_gsp)}")
    out: List[List[float]] = []
    for l_idx, row in enumerate(raw_gsp):
        if len(row) != Q4_ACE_NUM_EXPERTS:
            raise ValueError(f"Layer {l_idx}: expected {Q4_ACE_NUM_EXPERTS} experts, got {len(row)}")
        cleaned = []
        for v in row:
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"Non-finite or negative raw GSP at ({l_idx}): {fv!r}")
            cleaned.append(max(fv, eps))
        pos = sorted(cleaned)
        median = 0.5 * (pos[127] + pos[128])
        scale = median if median > eps else 1.0
        norm_row = [max(eps, min(65504.0, v / scale)) for v in cleaned]
        # Quantize through FP16 so offline calibration matches runtime FP16 table 1:1
        out.append([fp16_u16_to_f32(f32_to_fp16_u16(v)) for v in norm_row])
    return out


def compute_gsp_from_traces(
    events: Sequence[TraceEvent],
    weight_norms: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """
    Compute 40x256 Global Significance Prior (GSP):
      - If real per-expert weight spectral norms `weight_norms[40][256]` are
        provided (ACE Eq. 3 coupled gate/up/down spectral norm), use them
        directly and optionally blend with observed activation output norms.
      - Otherwise, estimate empirical per-expert contribution significance from
        routing probability & observed `expert_out_norms` traces with shrinkage
        toward the layer prior for unseen cold tail experts.
    """
    if weight_norms is not None:
        return normalize_gsp_table(weight_norms)

    norm_sum = [[0.0] * Q4_ACE_NUM_EXPERTS for _ in range(Q4_ACE_NUM_LAYERS)]
    norm_cnt = [[0] * Q4_ACE_NUM_EXPERTS for _ in range(Q4_ACE_NUM_LAYERS)]
    prob_sum = [[0.0] * Q4_ACE_NUM_EXPERTS for _ in range(Q4_ACE_NUM_LAYERS)]

    for ev in events:
        l_idx = ev.layer_id
        s_p = sum(ev.router_probs)
        if s_p <= 1.0e-30:
            continue
        for k_i, eid in enumerate(ev.expert_ids):
            q = ev.router_probs[k_i] / s_p
            prob_sum[l_idx][eid] += q
            norm_cnt[l_idx][eid] += 1
            if ev.expert_out_norms is not None:
                norm_sum[l_idx][eid] += max(0.0, float(ev.expert_out_norms[k_i]))

    raw: List[List[float]] = []
    for l_idx in range(Q4_ACE_NUM_LAYERS):
        has_out_norms = any(norm_sum[l_idx][e] > 0.0 for e in range(Q4_ACE_NUM_EXPERTS))
        if has_out_norms:
            observed = [
                norm_sum[l_idx][e] / norm_cnt[l_idx][e]
                for e in range(Q4_ACE_NUM_EXPERTS)
                if norm_cnt[l_idx][e] > 0 and norm_sum[l_idx][e] > 0.0
            ]
            layer_prior = (sum(observed) / len(observed)) if observed else 1.0
            row = [
                (
                    (norm_sum[l_idx][e] + 2.0 * layer_prior) / (norm_cnt[l_idx][e] + 2.0)
                    if norm_cnt[l_idx][e] > 0
                    else layer_prior
                )
                for e in range(Q4_ACE_NUM_EXPERTS)
            ]
        else:
            # Routing-weight-only fallback: sqrt(mean router weight) shrinkage prior
            observed_p = [
                prob_sum[l_idx][e] / norm_cnt[l_idx][e]
                for e in range(Q4_ACE_NUM_EXPERTS)
                if norm_cnt[l_idx][e] > 0
            ]
            prior_p = (sum(observed_p) / len(observed_p)) if observed_p else 0.125
            row = [
                math.sqrt(
                    max(
                        1.0e-4,
                        (prob_sum[l_idx][e] + 4.0 * prior_p) / (norm_cnt[l_idx][e] + 4.0),
                    )
                )
                for e in range(Q4_ACE_NUM_EXPERTS)
            ]
        raw.append(row)
    return normalize_gsp_table(raw)


def simulate_trace(
    events: Sequence[TraceEvent],
    table: Q4ACTable,
    arabic_hard_disable: bool = True,
    entropy_tighten_nats: Optional[float] = None,
) -> SimulationSummary:
    """Replay events through the exact C11-matching Cold-Miss-Only ACE simulator."""
    sim = SimulationSummary()
    tight = (
        entropy_tighten_nats
        if entropy_tighten_nats is not None
        else min(Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS, table.entropy_guard_thresh * 0.95)
    )

    for ev in events:
        l_idx = ev.layer_id
        top_k = len(ev.expert_ids)
        th = table.layer_thresh[l_idx] if table.has_layer_thresh else table.default_score_thresh
        keep_mask, alpha, saved_b, overridden, n_skip = evaluate_event_ace_py(
            ev,
            table.gsp[l_idx],
            thresh=th,
            entropy_guard_thresh=table.entropy_guard_thresh,
            entropy_tighten_nats=tight,
            top4_mass_guard_min=table.top4_mass_guard_min,
            min_kept_mass_ratio=table.min_kept_mass_ratio,
            protected_top_r=table.protected_top_r,
            max_skips_per_layer=table.max_skips_per_layer,
            arabic_hard_disable=arabic_hard_disable,
        )

        # Verify strict invariants on every single evaluation
        order = sorted(range(top_k), key=lambda idx: (-ev.router_probs[idx], ev.expert_ids[idx]))
        top4_slots = set(order[: table.protected_top_r])
        n_ram = 0
        n_cold = 0
        cold_b_total = 0
        for i in range(top_k):
            kept = (keep_mask & (1 << i)) != 0
            if ev.is_cached[i]:
                n_ram += 1
                if not kept:
                    sim.ram_hits_skipped += 1
            else:
                n_cold += 1
                eb = ev.expert_bytes[i] if ev.expert_bytes is not None else Q4_ACE_DEFAULT_COLD_EXPERT_BYTES
                cold_b_total += eb
            if i in top4_slots and not kept:
                sim.top4_skipped += 1

        sim.total_evals += 1
        sim.ram_hits += n_ram
        sim.cold_skipped += n_skip
        sim.cold_kept += n_cold - n_skip
        sim.ufs_bytes_saved += saved_b
        sim.total_cold_bytes_seen += cold_b_total
        if overridden:
            sim.entropy_guard_overrides += 1
        sim.sum_k_eff += float(top_k - n_skip)
        sim.sum_token_alpha += alpha
        if alpha < sim.min_token_alpha:
            sim.min_token_alpha = alpha
        sim.per_layer_cold_total[l_idx] += n_cold
        sim.per_layer_cold_skipped[l_idx] += n_skip

        if ev.is_arabic:
            sim.arabic_evals += 1
            if overridden:
                sim.arabic_overrides += 1
            sim.arabic_cold_total += n_cold
            sim.arabic_cold_skipped += n_skip
            sim.sum_arabic_alpha += alpha

    return sim


def calibrate_layer_thresholds(
    events: Sequence[TraceEvent],
    gsp: List[List[float]],
    target_cold_skip_frac: float = Q4_ACE_DEFAULT_TARGET_COLD_SKIP,
    entropy_guard_thresh: float = Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS,
    top4_mass_guard_min: float = Q4_ACE_DEFAULT_TOP4_MASS_MIN,
    min_kept_mass_ratio: float = Q4_ACE_DEFAULT_MIN_KEPT_MASS,
    protected_top_r: int = Q4_ACE_PROTECTED_TOP_R,
    max_skips_per_layer: int = Q4_ACE_DEFAULT_MAX_SKIPS,
    arabic_hard_disable: bool = True,
    arabic_min_alpha: float = Q4_ACE_DEFAULT_ARABIC_MIN_ALPHA,
    gsp_encoding: int = Q4_ACE_ENC_FP16,
) -> Tuple[Q4ACTable, SimulationSummary]:
    """
    Calibrate per-layer ACE score thresholds via monotone binary search on each
    layer's real cold-miss simulation to meet `target_cold_skip_frac` without
    violating RAM-hit invariance, top-4 protection, kept-mass floor, or Arabic
    entropy guardrails.
    """
    by_layer: List[List[TraceEvent]] = [[] for _ in range(Q4_ACE_NUM_LAYERS)]
    for ev in events:
        if 0 <= ev.layer_id < Q4_ACE_NUM_LAYERS:
            by_layer[ev.layer_id].append(ev)

    # Arabic entropy guardrail auto-calibration: if soft-mode Arabic events exist,
    # tighten entropy_guard_thresh if needed to preserve Arabic mean token_alpha.
    eff_ent_guard = float(entropy_guard_thresh)
    if not arabic_hard_disable:
        arabic_entropies: List[float] = []
        for ev in events:
            if not ev.is_arabic:
                continue
            s_p = sum(ev.router_probs)
            if s_p <= 1.0e-30:
                continue
            ent = -sum((p / s_p) * math.log(p / s_p) for p in ev.router_probs if p > 0.0)
            arabic_entropies.append(ent)
        if arabic_entropies:
            arabic_entropies.sort()
            # Protect upper half of Arabic entropy distribution under soft mode
            p50 = arabic_entropies[len(arabic_entropies) // 2]
            eff_ent_guard = min(eff_ent_guard, max(1.40, p50))

    tight = min(Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS, eff_ent_guard * 0.95)
    layer_thresholds: List[float] = []

    for l_idx in range(Q4_ACE_NUM_LAYERS):
        l_events = by_layer[l_idx]
        if not l_events:
            layer_thresholds.append(0.065)
            continue

        # Collect upper bound from observed cold-miss scores on this layer
        max_score = 0.0
        for ev in l_events:
            s_p = sum(ev.router_probs)
            if s_p <= 1.0e-30:
                continue
            for idx, eid in enumerate(ev.expert_ids):
                if not ev.is_cached[idx]:
                    sc = (ev.router_probs[idx] / s_p) * gsp[l_idx][eid]
                    if sc > max_score:
                        max_score = sc
        hi = max(max_score * 1.05, 0.25)
        lo = 0.0

        def _layer_skip_frac(cand_th: float) -> Tuple[float, float]:
            cold_tot = 0
            cold_sk = 0
            ar_cnt = 0
            ar_alpha_sum = 0.0
            for ev in l_events:
                _km, alpha, _sb, _ov, n_sk = evaluate_event_ace_py(
                    ev,
                    gsp[l_idx],
                    thresh=cand_th,
                    entropy_guard_thresh=eff_ent_guard,
                    entropy_tighten_nats=tight,
                    top4_mass_guard_min=top4_mass_guard_min,
                    min_kept_mass_ratio=min_kept_mass_ratio,
                    protected_top_r=protected_top_r,
                    max_skips_per_layer=max_skips_per_layer,
                    arabic_hard_disable=arabic_hard_disable,
                )
                cold_tot += sum(1 for c in ev.is_cached if not c)
                cold_sk += n_sk
                if ev.is_arabic:
                    ar_cnt += 1
                    ar_alpha_sum += alpha
            frac = (cold_sk / cold_tot) if cold_tot > 0 else 0.0
            ar_mean = (ar_alpha_sum / ar_cnt) if ar_cnt > 0 else 1.0
            return frac, ar_mean

        # Monotone binary search (28 steps -> < 1e-8 threshold precision)
        best_th = 0.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            frac, ar_mean = _layer_skip_frac(mid)
            if frac <= target_cold_skip_frac and ar_mean >= arabic_min_alpha:
                best_th = mid
                lo = mid
            else:
                hi = mid
        # Check if hi hits slightly closer without exceeding Arabic floor
        frac_hi, ar_hi = _layer_skip_frac(hi)
        frac_lo, _ = _layer_skip_frac(best_th)
        if ar_hi >= arabic_min_alpha and abs(frac_hi - target_cold_skip_frac) < abs(
            frac_lo - target_cold_skip_frac
        ):
            best_th = hi
        layer_thresholds.append(float(best_th))

    sorted_th = sorted(layer_thresholds)
    default_th = 0.5 * (sorted_th[19] + sorted_th[20])
    q16_scale = max((max(row) for row in gsp), default=1.0)

    table = Q4ACTable(
        gsp=gsp,
        layer_thresh=layer_thresholds,
        default_score_thresh=float(default_th),
        entropy_guard_thresh=eff_ent_guard,
        min_kept_mass_ratio=min_kept_mass_ratio,
        target_cold_skip_frac=target_cold_skip_frac,
        top4_mass_guard_min=top4_mass_guard_min,
        protected_top_r=protected_top_r,
        max_skips_per_layer=max_skips_per_layer,
        gsp_encoding=gsp_encoding,
        gsp_q16_scale=float(q16_scale) if gsp_encoding == Q4_ACE_ENC_UQ16 else 1.0,
        has_layer_thresh=True,
    )
    sim = simulate_trace(events, table, arabic_hard_disable=arabic_hard_disable, entropy_tighten_nats=tight)
    return table, sim


# =============================================================================
# 6. Trace Loaders (JSON / Optional NPZ) & Deterministic Synthetic Zipf Trace
# =============================================================================

def _validate_trace_event(ev: TraceEvent) -> TraceEvent:
    """Fail-closed validation of a single calibration routing event."""
    if not (0 <= ev.layer_id < Q4_ACE_NUM_LAYERS):
        raise ValueError(f"layer_id out of range [0, {Q4_ACE_NUM_LAYERS - 1}]: {ev.layer_id}")
    top_k = len(ev.expert_ids)
    if top_k == 0 or top_k > 16:
        raise ValueError(f"top_k out of range [1, 16]: {top_k}")
    if len(ev.router_probs) != top_k or len(ev.is_cached) != top_k:
        raise ValueError("expert_ids, router_probs, and is_cached must have identical length")
    if ev.expert_bytes is not None and len(ev.expert_bytes) != top_k:
        raise ValueError("expert_bytes length must match expert_ids length")
    if ev.expert_out_norms is not None and len(ev.expert_out_norms) != top_k:
        raise ValueError("expert_out_norms length must match expert_ids length")
    for eid in ev.expert_ids:
        if not (0 <= eid < Q4_ACE_NUM_EXPERTS):
            raise ValueError(f"expert_id out of range [0, {Q4_ACE_NUM_EXPERTS - 1}]: {eid}")
    for p in ev.router_probs:
        if not math.isfinite(p) or p < 0.0:
            raise ValueError(f"router_probs must be finite and >= 0, got {p!r}")
    return ev


def load_events_from_json(path: Path) -> Tuple[List[TraceEvent], Optional[List[List[float]]]]:
    """
    Load real calibration traces from JSON:
      {
        "weight_norms": [[...256...], ...40...],   // optional
        "events": [
          {
            "layer_id": 0,
            "expert_ids": [e0..e7],
            "router_probs": [p0..p7],
            "is_cached": [b0..b7],
            "expert_bytes": [sz0..sz7],            // optional
            "expert_out_norms": [n0..n7],          // optional
            "is_arabic": false                     // optional
          }, ...
        ]
      }
    """
    obj = json.loads(path.read_text(encoding="utf-8"))
    weight_norms = obj.get("weight_norms")
    events: List[TraceEvent] = []
    for item in obj.get("events", []):
        events.append(
            _validate_trace_event(
                TraceEvent(
                    layer_id=int(item["layer_id"]),
                    expert_ids=tuple(int(x) for x in item["expert_ids"]),
                    router_probs=tuple(float(x) for x in item["router_probs"]),
                    is_cached=tuple(bool(x) for x in item["is_cached"]),
                    expert_bytes=(
                        tuple(int(x) for x in item["expert_bytes"])
                        if item.get("expert_bytes") is not None
                        else None
                    ),
                    expert_out_norms=(
                        tuple(float(x) for x in item["expert_out_norms"])
                        if item.get("expert_out_norms") is not None
                        else None
                    ),
                    is_arabic=bool(item.get("is_arabic", False)),
                )
            )
        )
    return events, weight_norms


def load_events_from_npz(path: Path) -> Tuple[List[TraceEvent], Optional[List[List[float]]]]:
    """Optional lazy-NumPy loader for `.npz` calibration traces."""
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Loading --trace-npz requires numpy; use --trace-json for pure-stdlib calibration."
        ) from exc

    data = np.load(path)
    router_ids = data["router_ids"]      # [N, 40, K]
    router_probs = data["router_probs"]  # [N, 40, K]
    is_cached = data["is_cached"]        # [N, 40, K]
    is_arabic = data["is_arabic"] if "is_arabic" in data else None
    out_norms = data["expert_out_norms"] if "expert_out_norms" in data else None
    w_norms = data["weight_norms"].tolist() if "weight_norms" in data else None

    n_toks, n_layers, _top_k = router_ids.shape
    if n_layers != Q4_ACE_NUM_LAYERS:
        raise ValueError(f"Expected {Q4_ACE_NUM_LAYERS} layers in npz, got {n_layers}")
    events: List[TraceEvent] = []
    for t in range(n_toks):
        ar_flag = bool(is_arabic[t]) if is_arabic is not None else False
        for l_idx in range(n_layers):
            events.append(
                _validate_trace_event(
                    TraceEvent(
                        layer_id=l_idx,
                        expert_ids=tuple(int(x) for x in router_ids[t, l_idx]),
                        router_probs=tuple(float(x) for x in router_probs[t, l_idx]),
                        is_cached=tuple(bool(x) for x in is_cached[t, l_idx]),
                        expert_out_norms=(
                            tuple(float(x) for x in out_norms[t, l_idx])
                            if out_norms is not None
                            else None
                        ),
                        is_arabic=ar_flag,
                    )
                )
            )
    return events, w_norms


def generate_synthetic_zipf_trace(
    n_tokens: int = 128,
    hot_experts_per_layer: int = 44,
    arabic_fraction: float = 0.15,
    seed: int = 20261225,
) -> Tuple[List[TraceEvent], List[List[float]]]:
    """
    Deterministic Zipf-Mandelbrot routing trace strictly for unit testing &
    UFS byte-saving simulation (Rule-1 note: synthetic only, NOT real accuracy!).

    Models a 1,024 MiB 8 GB hot ring (~1,771 fq1p5 experts across 40 layers ≈
    44 hot experts/layer, ~40% cache hit rate) with realistic Zipf routing and
    higher-entropy Arabic tokens.
    """
    rng = random.Random(seed)

    # Zipf-Mandelbrot weights over 256 experts per layer
    zipf_w = [1.0 / ((r + 2.7) ** 1.08) for r in range(Q4_ACE_NUM_EXPERTS)]
    cdf: List[float] = []
    acc = 0.0
    for w in zipf_w:
        acc += w
        cdf.append(acc)
    cdf = [c / acc for c in cdf]

    # Per-layer random expert permutation + synthetic spectral norms
    layer_perm: List[List[int]] = []
    hot_sets: List[set[int]] = []
    weight_norms: List[List[float]] = []
    for l_idx in range(Q4_ACE_NUM_LAYERS):
        perm = list(range(Q4_ACE_NUM_EXPERTS))
        rng.shuffle(perm)
        layer_perm.append(perm)
        hot_sets.append(set(perm[:hot_experts_per_layer]))
        # Spectral norms modestly higher for frequent/core experts, varied in tail
        row = [0.0] * Q4_ACE_NUM_EXPERTS
        for rank, eid in enumerate(perm):
            base = 1.15 if rank < hot_experts_per_layer else 0.85
            jitter = rng.uniform(0.65, 1.35)
            row[eid] = base * jitter * (1.0 + 0.005 * (l_idx % 8))
        weight_norms.append(row)

    def _sample_rank() -> int:
        u = rng.random()
        lo, hi = 0, Q4_ACE_NUM_EXPERTS - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    events: List[TraceEvent] = []
    for t in range(n_tokens):
        is_ar = rng.random() < arabic_fraction
        for l_idx in range(Q4_ACE_NUM_LAYERS):
            perm = layer_perm[l_idx]
            hset = hot_sets[l_idx]
            picked: List[int] = []
            seen: set[int] = set()
            while len(picked) < 8:
                eid = perm[_sample_rank()]
                if eid not in seen:
                    seen.add(eid)
                    picked.append(eid)

            if is_ar:
                # Higher-entropy / flatter Arabic routing distribution
                raw_p = sorted((rng.uniform(0.08, 0.22) for _ in range(8)), reverse=True)
            else:
                # Typical sharp-to-moderate top-8 routing decay
                base_decay = [0.34, 0.22, 0.14, 0.10, 0.068, 0.052, 0.044, 0.036]
                raw_p = sorted(
                    (b * rng.uniform(0.75, 1.30) for b in base_decay),
                    reverse=True,
                )
            ps = sum(raw_p)
            probs = tuple(p / ps for p in raw_p)
            cached = tuple(eid in hset for eid in picked)
            events.append(
                TraceEvent(
                    layer_id=l_idx,
                    expert_ids=tuple(picked),
                    router_probs=probs,
                    is_cached=cached,
                    is_arabic=is_ar,
                )
            )
    return events, weight_norms


# =============================================================================
# 7. CLI Entrypoint & Receipt Emitter
# =============================================================================

def build_receipt(
    mode: str,
    table: Q4ACTable,
    sim: SimulationSummary,
    blob: bytes,
    out_q4ac: Optional[Path],
) -> Dict[str, Any]:
    """Produce a Rule-0/Rule-2 transparent calibration & verification receipt."""
    return {
        "schema": "harmony_v7_ace_gsp_receipt_v1",
        "mode": mode,
        "data_provenance": (
            "synthetic_zipf_unit_test_only"
            if mode == "synthetic_unit"
            else "real_calibration_trace"
        ),
        "container": {
            "magic": "Q4AC",
            "version": f"0x{Q4_ACE_VERSION_V1:08x}",
            "header_bytes": Q4_ACE_HEADER_BYTES,
            "gsp_payload_bytes": Q4_ACE_GSP_PAYLOAD_BYTES,
            "total_file_bytes": len(blob),
            "gsp_shape": [Q4_ACE_NUM_LAYERS, Q4_ACE_NUM_EXPERTS],
            "gsp_encoding": "FP16" if table.gsp_encoding == Q4_ACE_ENC_FP16 else "UQ16",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "output_path": str(out_q4ac) if out_q4ac is not None else None,
        },
        "guardrails": {
            "protected_top_r": table.protected_top_r,
            "max_skips_per_layer": table.max_skips_per_layer,
            "entropy_guard_thresh_nats": round(table.entropy_guard_thresh, 6),
            "top4_mass_guard_min": round(table.top4_mass_guard_min, 6),
            "min_kept_mass_ratio": round(table.min_kept_mass_ratio, 6),
            "default_score_thresh": round(table.default_score_thresh, 6),
            "target_cold_skip_frac": round(table.target_cold_skip_frac, 6),
        },
        "invariants": {
            "ram_hits_skipped": sim.ram_hits_skipped,
            "top4_skipped": sim.top4_skipped,
            "ram_hit_invariance_ok": sim.ram_hits_skipped == 0,
            "top4_protection_ok": sim.top4_skipped == 0,
        },
        "telemetry": {
            "total_evals": sim.total_evals,
            "ram_hits": sim.ram_hits,
            "cold_kept": sim.cold_kept,
            "cold_skipped": sim.cold_skipped,
            "achieved_cold_skip_frac": round(sim.cold_skip_fraction, 6),
            "ufs_bytes_saved": sim.ufs_bytes_saved,
            "total_cold_bytes_seen": sim.total_cold_bytes_seen,
            "achieved_ufs_bytes_saved_frac": round(sim.ufs_bytes_saved_fraction, 6),
            "entropy_guard_overrides": sim.entropy_guard_overrides,
            "mean_k_eff": round(sim.mean_k_eff, 6),
            "mean_token_alpha": round(sim.mean_token_alpha, 6),
            "min_token_alpha": round(sim.min_token_alpha, 6),
            "arabic_evals": sim.arabic_evals,
            "arabic_overrides": sim.arabic_overrides,
            "arabic_mean_token_alpha": round(sim.arabic_mean_token_alpha, 6),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harmony V7 8 GB Cold-Miss-Only ACE 20 KiB GSP Calibrator & Q4AC Emitter"
    )
    parser.add_argument(
        "--mode",
        choices=("trace_json", "trace_npz", "synthetic_unit", "verify"),
        default="synthetic_unit",
        help="Calibration or verification mode",
    )
    parser.add_argument("--trace-json", type=Path, default=None, help="Input calibration trace JSON")
    parser.add_argument("--trace-npz", type=Path, default=None, help="Input calibration trace NPZ")
    parser.add_argument("--gsp-norms-json", type=Path, default=None, help="Optional 40x256 weight norms JSON")
    parser.add_argument("--out-q4ac", type=Path, default=None, help="Output .q4ac binary path")
    parser.add_argument("--verify-q4ac", type=Path, default=None, help="Existing .q4ac binary to verify")
    parser.add_argument("--out-receipt", type=Path, default=None, help="Optional JSON receipt output path")
    parser.add_argument("--target-cold-skip", type=float, default=Q4_ACE_DEFAULT_TARGET_COLD_SKIP)
    parser.add_argument("--entropy-guard-nats", type=float, default=Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS)
    parser.add_argument("--top4-mass-min", type=float, default=Q4_ACE_DEFAULT_TOP4_MASS_MIN)
    parser.add_argument("--min-kept-mass", type=float, default=Q4_ACE_DEFAULT_MIN_KEPT_MASS)
    parser.add_argument("--max-skips", type=int, default=Q4_ACE_DEFAULT_MAX_SKIPS)
    parser.add_argument("--encoding", choices=("fp16", "uq16"), default="fp16")
    parser.add_argument("--arabic-soft-mode", action="store_true", help="Tighten instead of hard-disable Arabic tokens")
    parser.add_argument("--synthetic-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)

    if args.mode == "verify":
        if args.verify_q4ac is None:
            parser.error("--verify-q4ac is required in --mode verify")
        tbl = read_and_verify_q4ac(args.verify_q4ac)
        print(
            json.dumps(
                {
                    "status": "OK",
                    "file": str(args.verify_q4ac),
                    "file_bytes": args.verify_q4ac.stat().st_size,
                    "gsp_payload_bytes": Q4_ACE_GSP_PAYLOAD_BYTES,
                    "encoding": "FP16" if tbl.gsp_encoding == Q4_ACE_ENC_FP16 else "UQ16",
                    "default_score_thresh": tbl.default_score_thresh,
                    "entropy_guard_thresh": tbl.entropy_guard_thresh,
                    "min_kept_mass_ratio": tbl.min_kept_mass_ratio,
                },
                indent=2,
            )
        )
        return 0

    weight_norms: Optional[List[List[float]]] = None
    if args.gsp_norms_json is not None:
        weight_norms = json.loads(args.gsp_norms_json.read_text(encoding="utf-8"))

    if args.mode == "trace_json":
        if args.trace_json is None:
            parser.error("--trace-json is required in --mode trace_json")
        events, file_wn = load_events_from_json(args.trace_json)
        if weight_norms is None:
            weight_norms = file_wn
    elif args.mode == "trace_npz":
        if args.trace_npz is None:
            parser.error("--trace-npz is required in --mode trace_npz")
        events, file_wn = load_events_from_npz(args.trace_npz)
        if weight_norms is None:
            weight_norms = file_wn
    else:
        events, file_wn = generate_synthetic_zipf_trace(
            n_tokens=args.synthetic_tokens,
            seed=args.seed,
        )
        if weight_norms is None:
            weight_norms = file_wn

    gsp = compute_gsp_from_traces(events, weight_norms=weight_norms)
    enc = Q4_ACE_ENC_FP16 if args.encoding == "fp16" else Q4_ACE_ENC_UQ16
    table, sim = calibrate_layer_thresholds(
        events,
        gsp,
        target_cold_skip_frac=args.target_cold_skip,
        entropy_guard_thresh=args.entropy_guard_nats,
        top4_mass_guard_min=args.top4_mass_min,
        min_kept_mass_ratio=args.min_kept_mass,
        max_skips_per_layer=args.max_skips,
        arabic_hard_disable=not args.arabic_soft_mode,
        gsp_encoding=enc,
    )

    if args.out_q4ac is not None:
        blob = write_q4ac(args.out_q4ac, table)
    else:
        blob = encode_q4ac_bytes(table)
        decode_and_verify_q4ac_bytes(blob)

    receipt = build_receipt(args.mode, table, sim, blob, args.out_q4ac)
    if args.out_receipt is not None:
        args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.out_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
