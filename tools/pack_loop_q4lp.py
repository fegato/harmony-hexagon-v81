#!/usr/bin/env python3
# Copyright (c) 2026 Harmony Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline zero-LoRA recurrent-depth sidecar packer (safetensors -> .q4lp).

Implements docs/specs/WAVE6_P12_AND_LOOPED_SPEC.md §2:
  - Pure Python stdlib + NumPy only (parses .safetensors directly via struct/json).
  - Supports:
      * rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B-4bit-MLX (Apache-2.0, 36 tensors,
        pre-folded *_tanh gates, commit_p1, L27 HC syndrome thresholds)
      * sliderforthewin/Looped-Qwen4-35B-A3B (MIT, mlx_serve_looped_qwen4_exp_v1
        mlx/default_t3 [54 tensors], loop/ [36 raw tensors], or raw ckpt_best
        [looped-qwen4-exp-v1, 46 F32 tensors])
  - Emits exact 256 B "Q4LP" v1 header (q4_loop_header_t), pre-folded FP32
    norms (1.0 + norm.weight) and single-tanh FP32 gates (never double-tanh),
    10 row-major BF16 projection matrices (ws_a/ws_b + 4x mix_a/mix_b), IEEE
    CRC32 over header & payload, and mandatory +128 B zeroed guard tail.
  - Enforces fail-closed zero-LoRA guard (lora_b_param_count == 0, no LoRA
    tensors, zero_base_weight_drift == True).
  - Includes --verify and --selftest (including negative LoRA rejection tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Q4LP v1 ABI Constants (docs/specs/WAVE6_P12_AND_LOOPED_SPEC.md §2.1)
# ---------------------------------------------------------------------------

Q4_MAGIC_LOOP = 0x504C3451  # "Q4LP" little-endian
Q4_LOOP_VERSION = 1
Q4_LOOP_HDR_BYTES = 256
Q4_LOOP_MAX_PASSES = 4
Q4_LOOP_MAX_MIXERS = 8
Q4_LOOP_MAX_RANK = 256
Q4_ALIGN_HVX = 128

Q4_QT_BF16 = 2
Q4_QT_HVX_P12_BF16 = 64

Q4_LPFLAG_DELTA_RMS_MATCH = 1 << 0
Q4_LPFLAG_S_HAT_MUL_REF = 1 << 1
Q4_LPFLAG_COMMIT_P1 = 1 << 2
Q4_LPFLAG_SYNDROME_AUTO = 1 << 3
Q4_LPFLAG_HARMONY_META = 1 << 4
Q4_LPFLAG_HAS_CRC32 = 1 << 5

DEFAULT_TAU_P1 = 2.536153
DEFAULT_TAU_P2 = 2.607781

# Exact 256 B q4_loop_header_t layout:
# 10*u32 (40 B) + 8*i32 (32 B) + 3*f32 (12 B) + 4*u32 (16 B) + 39*u32 (156 B) = 256 B
_Q4LP_HDR_FMT = "<10I8i3f4I39I"
assert struct.calcsize(_Q4LP_HDR_FMT) == Q4_LOOP_HDR_BYTES

_HDR_OFF_HEADER_CRC32 = 96


def crc32_u32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# Zero-Dependency Safetensors Reader / Writer (stdlib + NumPy only)
# ---------------------------------------------------------------------------

def load_safetensors_raw(path: Path) -> Tuple[Dict[str, Tuple[str, List[int], bytes]], Dict[str, Any]]:
    """Read a .safetensors file directly using struct + json (no external deps)."""
    with path.open("rb") as f:
        len_raw = f.read(8)
        if len(len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hdr_len = struct.unpack("<Q", len_raw)[0]
        if hdr_len == 0 or hdr_len > 64 * 1024 * 1024:
            raise ValueError(f"Unreasonable safetensors header length: {hdr_len}")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError("Truncated safetensors JSON header")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        data_off = 8 + hdr_len
        file_size = path.stat().st_size
        metadata = hdr.get("__metadata__", {}) or {}
        tensors: Dict[str, Tuple[str, List[int], bytes]] = {}
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if s < 0 or e < s or data_off + e > file_size:
                raise ValueError(f"Out-of-bounds safetensors slice for {k}: [{s}, {e})")
            f.seek(data_off + s)
            tensors[k] = (str(meta["dtype"]), [int(x) for x in meta["shape"]], f.read(e - s))
        return tensors, metadata


def write_safetensors_raw(path: Path, tensors: Dict[str, Tuple[str, np.ndarray]], metadata: Optional[Dict[str, str]] = None) -> None:
    """Minimal pure-Python safetensors writer (used by --selftest)."""
    hdr: Dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = metadata
    chunks: List[bytes] = []
    cur = 0
    for k in sorted(tensors.keys()):
        dtype_str, arr = tensors[k]
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[k] = {"dtype": dtype_str, "shape": list(arr.shape), "data_offsets": [cur, cur + len(raw)]}
        chunks.append(raw)
        cur += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for ch in chunks:
            f.write(ch)


def entry_to_f32(entry: Tuple[str, List[int], bytes]) -> np.ndarray:
    dtype, shape, raw = entry
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape).copy()
    raise ValueError(f"Unsupported tensor dtype: {dtype}")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    # IEEE round-to-nearest-even (preserving NaN if present)
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def entry_to_bf16_u16(entry: Tuple[str, List[int], bytes]) -> np.ndarray:
    dtype, shape, raw = entry
    if dtype == "BF16":
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    return f32_to_bf16_u16(entry_to_f32(entry)).reshape(shape)


def _assert_finite_f32(arr: np.ndarray, label: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values detected in FP32 tensor {label}")


def _assert_finite_bf16(u16: np.ndarray, label: str) -> None:
    if np.any(((u16 >> 7) & 0xFF) == 0xFF):
        raise ValueError(f"Non-finite BF16 values detected in matrix {label}")


# ---------------------------------------------------------------------------
# Fail-Closed Zero-LoRA Validation & Single-Tanh Gate Folding
# ---------------------------------------------------------------------------

def normalize_rmsnorm_scale(raw_weight: np.ndarray, label: str) -> Tuple[np.ndarray, str]:
    """Auto-detect ONE-centered (mean > 0.5, e.g. rapid-mlx / alesha_v3) vs
    ZERO-centered (mean <= 0.5, e.g. sliderforthewin ckpt_best/loop/mlx) RMSNorm weights
    so ONE-centered norms are NEVER silently double-shifted to ~2.0x (#636/#638)."""
    w = np.ascontiguousarray(raw_weight, dtype=np.float32).reshape(-1)
    _assert_finite_f32(w, label)
    mean_val = float(np.mean(w)) if w.size else 0.0
    if mean_val > 0.5:
        return w, "one-centered"
    return np.ascontiguousarray(1.0 + w, dtype=np.float32), "zero-centered"


def compute_g_state_gate_audit(ws_gs: List[np.ndarray]) -> Dict[str, float]:
    """Compute real-weight gate openness telemetry across all extra-pass g_state gates."""
    all_abs = np.concatenate([np.abs(g).reshape(-1) for g in ws_gs])
    mean_abs = float(np.mean(all_abs)) if all_abs.size else 0.0
    max_abs = float(np.max(all_abs)) if all_abs.size else 0.0
    pct_gt_005 = float(np.mean(all_abs > 0.05) * 100.0) if all_abs.size else 0.0
    eff_id_pct = (1.0 - mean_abs) * 100.0
    return {
        "mean_abs_tanh_g_state": mean_abs,
        "max_abs_tanh_g_state": max_abs,
        "pct_gt_005": pct_gt_005,
        "effective_identity_pct": eff_id_pct,
    }


def enforce_zero_lora_fail_closed(meta: Dict[str, Any], tensors: Dict[str, Tuple[str, List[int], bytes]]) -> None:
    """Reject any sidecar containing LoRA parameters or base-weight drift."""
    # 1. Inspect metadata fields (both rapid-mlx top-level & sliderforthewin loop_config)
    cfg = meta.get("loop_config", {}) if isinstance(meta.get("loop_config"), dict) else {}
    for src_name, d in [("json", meta), ("loop_config", cfg)]:
        for key in (
            "lora_b_param_count",
            "lora_rank",
            "coda_lora_rank",
            "coda_lora_layers",
            "gate_lora_rank",
            "coda_gate_lora_rank",
        ):
            if key in d and int(d[key]) != 0:
                raise ValueError(
                    f"FAIL-CLOSED ZERO-LORA VIOLATION: {src_name}.{key}={d[key]} (must be 0)"
                )
        if "zero_base_weight_drift" in d and not bool(d["zero_base_weight_drift"]):
            raise ValueError("FAIL-CLOSED ZERO-LORA VIOLATION: zero_base_weight_drift is False")

    # 2. Inspect every tensor key in safetensors
    for k, entry in tensors.items():
        kl = k.lower()
        if "lora_" in kl or kl.endswith((".lora_a", ".lora_b", ".a_t", ".b_eff_t")):
            arr = entry_to_f32(entry)
            max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
            raise ValueError(
                f"FAIL-CLOSED ZERO-LORA VIOLATION: forbidden LoRA tensor {k!r} "
                f"(shape={entry[1]}, max_abs={max_abs:.6g}); Q4LP requires pure zero-LoRA recurrence"
            )


def pick_single_tanh_gate(
    tensors: Dict[str, Tuple[str, List[int], bytes]],
    tanh_key: str,
    raw_key: str,
    *,
    apply_tanh: bool,
    one_plus: bool,
) -> np.ndarray:
    """Return pre-folded FP32 gate vector with strictly single-tanh semantics (never double-tanh)."""
    if apply_tanh and tanh_key in tensors:
        v = entry_to_f32(tensors[tanh_key]).reshape(-1)
        if raw_key in tensors:
            raw = entry_to_f32(tensors[raw_key]).reshape(-1)
            expected = (1.0 + np.tanh(raw - 1.0)) if one_plus else np.tanh(raw)
            diff = float(np.max(np.abs(v - expected)))
            if diff > 1e-4:
                raise ValueError(f"Gate mismatch between {tanh_key} and folded {raw_key}: max_diff={diff:.6g}")
        return np.ascontiguousarray(v, dtype=np.float32)

    if raw_key in tensors:
        raw = entry_to_f32(tensors[raw_key]).reshape(-1)
        if apply_tanh:
            out = (1.0 + np.tanh(raw - 1.0)) if one_plus else np.tanh(raw)
            return np.ascontiguousarray(out, dtype=np.float32)
        return np.ascontiguousarray(raw, dtype=np.float32)

    if tanh_key in tensors:
        return np.ascontiguousarray(entry_to_f32(tensors[tanh_key]).reshape(-1), dtype=np.float32)

    raise KeyError(f"Neither {tanh_key!r} nor {raw_key!r} found in sidecar tensors")


def _resolve_input_pair(src: Path, meta_json: Optional[Path]) -> Tuple[Path, Path]:
    if src.is_dir():
        for st_name, js_name in [
            ("loop_adapter_mlx.safetensors", "loop_adapter_mlx.json"),
            ("ckpt_best.safetensors", "ckpt_best.json"),
        ]:
            stp = src / st_name
            jsp = meta_json if meta_json is not None else (src / js_name)
            if stp.is_file() and jsp.is_file():
                return stp, jsp
        raise FileNotFoundError(f"Could not find sidecar (.safetensors + .json) in {src}")
    st_path = src
    js_path = meta_json if meta_json is not None else src.with_suffix(".json")
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing safetensors file: {st_path}")
    if not js_path.is_file():
        raise FileNotFoundError(f"Missing sidecar JSON metadata: {js_path}")
    return st_path, js_path


# ---------------------------------------------------------------------------
# Core Q4LP v1 Packer & Verifier
# ---------------------------------------------------------------------------

def pack_loop_q4lp(
    src: Path,
    out_path: Path,
    *,
    meta_json: Optional[Path] = None,
    tau_p1_override: Optional[float] = None,
    tau_p2_override: Optional[float] = None,
    allow_collapsed_gates: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    st_path, js_path = _resolve_input_pair(src, meta_json)

    meta = json.loads(js_path.read_text(encoding="utf-8"))
    tensors, st_meta = load_safetensors_raw(st_path)

    # Mandatory fail-closed zero-LoRA check BEFORE touching output
    enforce_zero_lora_fail_closed(meta, tensors)

    cfg = meta.get("loop_config", {}) if isinstance(meta.get("loop_config"), dict) else {}

    def _cfg(key: str, default: Any) -> Any:
        if key in meta:
            return meta[key]
        if key in cfg:
            return cfg[key]
        return default

    core_start = int(_cfg("core_start", 12))
    core_end = int(_cfg("core_end", 28))
    hc_count = int(_cfg("hc_count", 4))
    hidden_size = int(_cfg("hidden_size", 2048))
    num_passes = int(_cfg("num_passes", 3))
    mixer_layers = [int(x) for x in _cfg("mixer_layers", [15, 19, 23, 27])]
    delta_rms_match = bool(_cfg("delta_rms_match", True))
    s_hat_mode = str(_cfg("s_hat_mode", "rms_match"))
    cache_policy = str(_cfg("cache_policy", "commit_p1"))
    loop_cd_omega = float(_cfg("loop_cd_omega", 0.0))

    syn = meta.get("syndrome_early_exit", {}) if isinstance(meta.get("syndrome_early_exit"), dict) else {}
    syn_enabled = bool(syn.get("enabled", True))
    tau_p1 = float(tau_p1_override if tau_p1_override is not None else syn.get("tau_p1", DEFAULT_TAU_P1))
    tau_p2 = float(tau_p2_override if tau_p2_override is not None else syn.get("tau_p2", DEFAULT_TAU_P2))

    # Structural bounds matching WAVE6_P12_AND_LOOPED_SPEC.md §2.1 fail-closed loader
    if hc_count != 4 or hidden_size != 2048:
        raise ValueError(f"Unsupported geometry hc_count={hc_count}, hidden_size={hidden_size} (expected 4, 2048)")
    if core_start != 12 or core_end != 28:
        raise ValueError(f"Unsupported core range [{core_start}, {core_end}) (expected [12, 28))")
    if num_passes < 2 or num_passes > Q4_LOOP_MAX_PASSES:
        raise ValueError(f"num_passes={num_passes} out of range [2..{Q4_LOOP_MAX_PASSES}]")
    if len(mixer_layers) == 0 or len(mixer_layers) > Q4_LOOP_MAX_MIXERS:
        raise ValueError(f"n_mixers={len(mixer_layers)} out of range [1..{Q4_LOOP_MAX_MIXERS}]")
    if cache_policy != "commit_p1":
        raise ValueError(f"Unsupported cache_policy={cache_policy!r} (Q4LP v1 requires 'commit_p1')")

    cd = hc_count * hidden_size  # 8,192
    n_extra = num_passes - 1     # P = 2 for T=3
    n_mixers = len(mixer_layers)

    ws_gs: List[np.ndarray] = []
    ws_gm: List[np.ndarray] = []
    mix_scales: List[np.ndarray] = []
    mix_dk: List[List[np.ndarray]] = [[np.empty(0, dtype=np.float32)] * n_mixers for _ in range(n_extra)]
    mix_ga: List[List[np.ndarray]] = [[np.empty(0, dtype=np.float32)] * n_mixers for _ in range(n_extra)]
    mix_a_rm: List[np.ndarray] = []
    mix_b_rm: List[np.ndarray] = []
    norm_modes: List[str] = []

    if "workspace_entry.entry_a_t" in tensors:
        # Schema A: mlx_serve_looped_qwen4_exp_v1 (rapid-mlx / sliderforthewin mlx/ or loop/)
        schema_used = "mlx_serve_looped_qwen4_exp_v1"
        ws_a_t = entry_to_bf16_u16(tensors["workspace_entry.entry_a_t"])  # [2*CD, rank]
        ws_b_t = entry_to_bf16_u16(tensors["workspace_entry.entry_b_t"])  # [rank, CD]
        if ws_a_t.ndim != 2 or ws_a_t.shape[0] != 2 * cd:
            raise ValueError(f"Unexpected entry_a_t shape: {ws_a_t.shape}")
        rank = int(ws_a_t.shape[1])
        if rank == 0 or rank > Q4_LOOP_MAX_RANK:
            raise ValueError(f"rank={rank} out of range [1..{Q4_LOOP_MAX_RANK}]")
        if ws_b_t.shape != (rank, cd):
            raise ValueError(f"Unexpected entry_b_t shape: {ws_b_t.shape} vs ({rank}, {cd})")
        ws_a_rm = np.ascontiguousarray(ws_a_t.T, dtype=np.uint16)  # [rank, 2*CD]
        ws_b_rm = np.ascontiguousarray(ws_b_t.T, dtype=np.uint16)  # [CD, rank]

        # Auto-detect ONE-centered (mean > 0.5) vs ZERO-centered (mean <= 0.5) RMSNorm weights (#636)
        ws_scale_s, nm_s = normalize_rmsnorm_scale(
            entry_to_f32(tensors["workspace_entry.norm_s.weight"]).reshape(cd),
            "workspace_entry.norm_s.weight",
        )
        ws_scale_a, nm_a = normalize_rmsnorm_scale(
            entry_to_f32(tensors["workspace_entry.norm_a.weight"]).reshape(cd),
            "workspace_entry.norm_a.weight",
        )
        norm_modes.extend([nm_s, nm_a])

        for p in range(1, num_passes):
            gs = pick_single_tanh_gate(
                tensors,
                f"pass.{p}.workspace_entry.gs_tanh",
                f"pass.{p}.workspace_entry.gs",
                apply_tanh=True,
                one_plus=False,
            )
            gm = pick_single_tanh_gate(
                tensors,
                f"pass.{p}.workspace_entry.gm_tanh",
                f"pass.{p}.workspace_entry.gm",
                apply_tanh=delta_rms_match,
                one_plus=False,
            )
            if gs.size != cd or gm.size != cd:
                raise ValueError(f"Unexpected workspace gate size at pass {p}: gs={gs.size}, gm={gm.size}")
            ws_gs.append(gs)
            ws_gm.append(gm)

        for mi, lid in enumerate(mixer_layers):
            ms, nm_m = normalize_rmsnorm_scale(
                entry_to_f32(tensors[f"mixer.{lid}.norm.weight"]).reshape(cd),
                f"mixer.{lid}.norm.weight",
            )
            norm_modes.append(nm_m)
            mix_scales.append(ms)
            ma_t = entry_to_bf16_u16(tensors[f"mixer.{lid}.mix_a_t"])
            mb_t = entry_to_bf16_u16(tensors[f"mixer.{lid}.mix_b_t"])
            if ma_t.shape != (cd, rank) or mb_t.shape != (rank, cd):
                raise ValueError(f"Unexpected mixer.{lid} mat shapes: a_t={ma_t.shape}, b_t={mb_t.shape}")
            mix_a_rm.append(np.ascontiguousarray(ma_t.T, dtype=np.uint16))  # [rank, CD]
            mix_b_rm.append(np.ascontiguousarray(mb_t.T, dtype=np.uint16))  # [CD, rank]
            for p in range(1, num_passes):
                dk = pick_single_tanh_gate(
                    tensors,
                    f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh",
                    f"pass.{p}.mixer.{lid}.one_plus_dkappa",
                    apply_tanh=delta_rms_match,
                    one_plus=True,
                )
                ga = pick_single_tanh_gate(
                    tensors,
                    f"pass.{p}.mixer.{lid}.gamma_tanh",
                    f"pass.{p}.mixer.{lid}.gamma",
                    apply_tanh=delta_rms_match,
                    one_plus=False,
                )
                if dk.size != cd or ga.size != cd:
                    raise ValueError(f"Unexpected mixer.{lid} gate size at pass {p}")
                mix_dk[p - 1][mi] = dk
                mix_ga[p - 1][mi] = ga

    elif "workspace_entry.entry_a" in tensors:
        # Schema B: raw PyTorch looped-qwen4-exp-v1 (sliderforthewin/ckpt_best.safetensors)
        schema_used = "looped-qwen4-exp-v1"
        ws_a_rm = np.ascontiguousarray(entry_to_bf16_u16(tensors["workspace_entry.entry_a"]), dtype=np.uint16)
        ws_b_rm = np.ascontiguousarray(entry_to_bf16_u16(tensors["workspace_entry.entry_b"]), dtype=np.uint16)
        if ws_a_rm.ndim != 2 or ws_a_rm.shape[1] != 2 * cd:
            raise ValueError(f"Unexpected entry_a shape: {ws_a_rm.shape}")
        rank = int(ws_a_rm.shape[0])
        if rank == 0 or rank > Q4_LOOP_MAX_RANK:
            raise ValueError(f"rank={rank} out of range [1..{Q4_LOOP_MAX_RANK}]")
        if ws_b_rm.shape != (cd, rank):
            raise ValueError(f"Unexpected entry_b shape: {ws_b_rm.shape}")

        ws_scale_s, nm_s = normalize_rmsnorm_scale(
            entry_to_f32(tensors["workspace_entry.norm_s.weight"]).reshape(cd),
            "workspace_entry.norm_s.weight",
        )
        ws_scale_a, nm_a = normalize_rmsnorm_scale(
            entry_to_f32(tensors["workspace_entry.norm_a.weight"]).reshape(cd),
            "workspace_entry.norm_a.weight",
        )
        norm_modes.extend([nm_s, nm_a])

        gs_base = entry_to_f32(tensors["workspace_entry.g_state_base"]).reshape(cd)
        gs_pass = entry_to_f32(tensors["workspace_entry.g_state_pass"]).reshape(-1, cd)
        gs_rem = entry_to_f32(tensors["workspace_entry.g_state_rem"]).reshape(-1, cd)
        gm_base = entry_to_f32(tensors["workspace_entry.g_mix_base"]).reshape(cd)
        gm_pass = entry_to_f32(tensors["workspace_entry.g_mix_pass"]).reshape(-1, cd)
        gm_rem = entry_to_f32(tensors["workspace_entry.g_mix_rem"]).reshape(-1, cd)

        for p in range(1, num_passes):
            pi = min(p - 1, gs_pass.shape[0] - 1)
            ri = min(num_passes - 1 - p, gs_rem.shape[0] - 1)
            gs_raw = gs_base + gs_pass[pi] + gs_rem[ri]
            gm_raw = gm_base + gm_pass[pi] + gm_rem[ri]
            ws_gs.append(np.ascontiguousarray(np.tanh(gs_raw), dtype=np.float32))
            ws_gm.append(np.ascontiguousarray(np.tanh(gm_raw) if delta_rms_match else gm_raw, dtype=np.float32))

        for mi, lid in enumerate(mixer_layers):
            pfx = f"cross_pass_mixers.{lid}"
            ms, nm_m = normalize_rmsnorm_scale(
                entry_to_f32(tensors[f"{pfx}.norm.weight"]).reshape(cd),
                f"{pfx}.norm.weight",
            )
            norm_modes.append(nm_m)
            mix_scales.append(ms)
            ma = np.ascontiguousarray(entry_to_bf16_u16(tensors[f"{pfx}.mix_a"]), dtype=np.uint16)
            mb = np.ascontiguousarray(entry_to_bf16_u16(tensors[f"{pfx}.mix_b"]), dtype=np.uint16)
            if ma.shape != (rank, cd) or mb.shape != (cd, rank):
                raise ValueError(f"Unexpected {pfx} mat shapes: a={ma.shape}, b={mb.shape}")
            mix_a_rm.append(ma)
            mix_b_rm.append(mb)

            dk_base = entry_to_f32(tensors[f"{pfx}.delta_kappa"]).reshape(cd)
            dk_pass = entry_to_f32(tensors[f"{pfx}.dkappa_pass"]).reshape(-1, cd)
            dk_rem = entry_to_f32(tensors[f"{pfx}.dkappa_rem"]).reshape(-1, cd)
            ga_base = entry_to_f32(tensors[f"{pfx}.gamma"]).reshape(cd)
            ga_pass = entry_to_f32(tensors[f"{pfx}.gamma_pass"]).reshape(-1, cd)
            ga_rem = entry_to_f32(tensors[f"{pfx}.gamma_rem"]).reshape(-1, cd)

            for p in range(1, num_passes):
                pi = min(p - 1, dk_pass.shape[0] - 1)
                ri = min(num_passes - 1 - p, dk_rem.shape[0] - 1)
                dk_raw = dk_base + dk_pass[pi] + dk_rem[ri]
                ga_raw = ga_base + ga_pass[pi] + ga_rem[ri]
                dk_out = (1.0 + np.tanh(dk_raw)) if delta_rms_match else (1.0 + dk_raw)
                ga_out = np.tanh(ga_raw) if delta_rms_match else ga_raw
                mix_dk[p - 1][mi] = np.ascontiguousarray(dk_out, dtype=np.float32)
                mix_ga[p - 1][mi] = np.ascontiguousarray(ga_out, dtype=np.float32)
    else:
        raise ValueError("Unrecognized loop sidecar schema (missing workspace_entry.entry_a[_t])")

    # Finite checks across all 26 FP32 vectors & 10 BF16 matrices
    _assert_finite_f32(ws_scale_s, "ws_scale_s")
    _assert_finite_f32(ws_scale_a, "ws_scale_a")
    for pi in range(n_extra):
        _assert_finite_f32(ws_gs[pi], f"ws_gs[{pi}]")
        _assert_finite_f32(ws_gm[pi], f"ws_gm[{pi}]")
    for mi in range(n_mixers):
        _assert_finite_f32(mix_scales[mi], f"mix_scale[{mi}]")
        for pi in range(n_extra):
            _assert_finite_f32(mix_dk[pi][mi], f"mix_one_plus_dk[{pi}][{mi}]")
            _assert_finite_f32(mix_ga[pi][mi], f"mix_gamma[{pi}][{mi}]")
    _assert_finite_bf16(ws_a_rm, "ws_a")
    _assert_finite_bf16(ws_b_rm, "ws_b")
    for mi in range(n_mixers):
        _assert_finite_bf16(mix_a_rm[mi], f"mix_a[{mi}]")
        _assert_finite_bf16(mix_b_rm[mi], f"mix_b[{mi}]")

    # Rule #1 real-weight gate openness audit & fail-closed identity-collapse guard (#636/#638)
    uniq_nm = sorted(set(norm_modes))
    norm_centering = uniq_nm[0] if len(uniq_nm) == 1 else "mixed"
    gate_audit = compute_g_state_gate_audit(ws_gs)
    print(
        f"[Q4LP] Gate audit ({schema_used}): norm={norm_centering} "
        f"mean|tanh(g_state)|={gate_audit['mean_abs_tanh_g_state'] * 100.0:.2f}% "
        f"max={gate_audit['max_abs_tanh_g_state'] * 100.0:.2f}% "
        f"(>0.05: {gate_audit['pct_gt_005']:.2f}%) "
        f"effective_identity_pct={gate_audit['effective_identity_pct']:.2f}%"
    )
    if gate_audit["effective_identity_pct"] > 97.0 and not allow_collapsed_gates:
        raise ValueError(
            f"FAIL-CLOSED COLLAPSED-GATE VIOLATION: effective_identity_pct="
            f"{gate_audit['effective_identity_pct']:.2f}% > 97.0% "
            f"(mean|tanh(g_state)|={gate_audit['mean_abs_tanh_g_state'] * 100.0:.2f}% < 3.0% open-gate bar); "
            f"pass --allow-collapsed-gates to override explicitly"
        )

    # Assemble exact contiguous payload + 128 B zeroed guard tail
    payload_parts: List[bytes] = [
        ws_scale_s.tobytes(),
        ws_scale_a.tobytes(),
    ]
    for pi in range(n_extra):
        payload_parts.append(ws_gs[pi].tobytes())
        payload_parts.append(ws_gm[pi].tobytes())
    for mi in range(n_mixers):
        payload_parts.append(mix_scales[mi].tobytes())
        for pi in range(n_extra):
            payload_parts.append(mix_dk[pi][mi].tobytes())
            payload_parts.append(mix_ga[pi][mi].tobytes())

    vec_bytes = sum(len(x) for x in payload_parts)
    mat_parts: List[bytes] = [
        ws_a_rm.tobytes(),
        ws_b_rm.tobytes(),
    ]
    for mi in range(n_mixers):
        mat_parts.append(mix_a_rm[mi].tobytes())
        mat_parts.append(mix_b_rm[mi].tobytes())
    mat_bytes = sum(len(x) for x in mat_parts)

    # Mandatory +128 B zeroed guard tail (HexPiston SM8850 SMMU TLB invariant)
    guard_tail = b"\x00" * Q4_ALIGN_HVX
    payload_bytes = b"".join(payload_parts) + b"".join(mat_parts) + guard_tail
    assert (len(payload_bytes) % Q4_ALIGN_HVX) == 0

    payload_crc = crc32_u32(payload_bytes)

    flags = Q4_LPFLAG_HARMONY_META | Q4_LPFLAG_HAS_CRC32
    if delta_rms_match:
        flags |= Q4_LPFLAG_DELTA_RMS_MATCH
    if s_hat_mode in ("mul_ref", "mul_ref_rms"):
        flags |= Q4_LPFLAG_S_HAT_MUL_REF
    if cache_policy == "commit_p1":
        flags |= Q4_LPFLAG_COMMIT_P1
    if syn_enabled:
        flags |= Q4_LPFLAG_SYNDROME_AUTO

    ml_padded = mixer_layers + [-1] * (Q4_LOOP_MAX_MIXERS - n_mixers)

    def _build_hdr(hcrc: int) -> bytes:
        return struct.pack(
            _Q4LP_HDR_FMT,
            Q4_MAGIC_LOOP,
            Q4_LOOP_VERSION,
            core_start,
            core_end,
            hc_count,
            hidden_size,
            rank,
            num_passes,
            n_mixers,
            flags,
            *ml_padded,
            tau_p1,
            tau_p2,
            loop_cd_omega,
            0,             # lora_b_param_count == 0 (fail-closed)
            payload_crc,   # payload_crc32
            Q4_QT_BF16,    # mat_qtype
            hcrc,          # header_crc32
            *([0] * 39),   # reserved[39]
        )

    hdr_bytes = _build_hdr(crc32_u32(_build_hdr(0)))
    assert len(hdr_bytes) == Q4_LOOP_HDR_BYTES

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr_bytes)
        f.write(payload_bytes)

    total_bytes = out_path.stat().st_size
    out_sha = hashlib.sha256(hdr_bytes + payload_bytes).hexdigest()

    if verify:
        validate_q4lp(out_path)

    report = {
        "schema": schema_used,
        "src_safetensors": str(st_path),
        "out_path": str(out_path),
        "total_bytes": total_bytes,
        "header_bytes": Q4_LOOP_HDR_BYTES,
        "vec_bytes": vec_bytes,
        "mat_bytes": mat_bytes,
        "guard_tail_bytes": Q4_ALIGN_HVX,
        "core_range": [core_start, core_end],
        "num_passes": num_passes,
        "n_mixers": n_mixers,
        "mixer_layers": mixer_layers,
        "rank": rank,
        "flags": flags,
        "tau_p1": tau_p1,
        "tau_p2": tau_p2,
        "lora_b_param_count": 0,
        "mat_qtype": Q4_QT_BF16,
        "payload_crc32": f"0x{payload_crc:08x}",
        "sha256": out_sha,
        "norm_centering": norm_centering,
        "mean_abs_tanh_g_state": gate_audit["mean_abs_tanh_g_state"],
        "max_abs_tanh_g_state": gate_audit["max_abs_tanh_g_state"],
        "effective_identity_pct": gate_audit["effective_identity_pct"],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    print(
        f"[Q4LP] Packed ({schema_used}) -> {out_path.name} "
        f"({total_bytes:,} B = {total_bytes / 1048576:.2f} MiB incl. +128B guard tail) | "
        f"L{core_start}..{core_end - 1} T={num_passes} R={rank} mixers={mixer_layers} "
        f"tau={tau_p1:.6f}/{tau_p2:.6f} lora_b=0 crc32=0x{payload_crc:08x} sha256={out_sha[:16]}..."
    )
    return report


def validate_q4lp(path: Path, *, require_crc32: bool = True) -> Dict[str, Any]:
    """Fail-closed binary validator for .q4lp containers."""
    raw = path.read_bytes()
    if len(raw) < Q4_LOOP_HDR_BYTES + Q4_ALIGN_HVX:
        raise ValueError(f"Q4LP file too small: {len(raw)} B")

    u = struct.unpack_from(_Q4LP_HDR_FMT, raw, 0)
    (
        magic, version, core_start, core_end,
        hc_count, hidden_size, rank, num_passes, n_mixers, flags,
    ) = u[:10]
    mixer_layers = list(u[10:18])
    tau_p1, tau_p2, loop_cd_omega = u[18:21]
    lora_b_cnt, payload_crc, mat_qtype, header_crc = u[21:25]
    reserved = u[25:64]

    if magic != Q4_MAGIC_LOOP:
        raise ValueError(f"Bad Q4LP magic: 0x{magic:08x}")
    if version != Q4_LOOP_VERSION:
        raise ValueError(f"Bad Q4LP version: {version}")
    if hc_count != 4 or hidden_size != 2048:
        raise ValueError(f"Unsupported hc_count/hidden_size: {hc_count}/{hidden_size}")
    if core_start != 12 or core_end != 28:
        raise ValueError(f"Unsupported core range: [{core_start}, {core_end})")
    if num_passes < 2 or num_passes > Q4_LOOP_MAX_PASSES:
        raise ValueError(f"Invalid num_passes: {num_passes}")
    if n_mixers == 0 or n_mixers > Q4_LOOP_MAX_MIXERS:
        raise ValueError(f"Invalid n_mixers: {n_mixers}")
    if rank == 0 or rank > Q4_LOOP_MAX_RANK:
        raise ValueError(f"Invalid rank: {rank}")
    if lora_b_cnt != 0:
        raise ValueError(f"FAIL-CLOSED: lora_b_param_count={lora_b_cnt} != 0")
    if any(x != 0 for x in reserved):
        raise ValueError("Non-zero reserved words in Q4LP header")

    if require_crc32 and not (flags & Q4_LPFLAG_HAS_CRC32):
        raise ValueError("Q4LP missing mandatory Q4_LPFLAG_HAS_CRC32 flag")
    if flags & Q4_LPFLAG_HAS_CRC32:
        hdr_chk = bytearray(raw[:Q4_LOOP_HDR_BYTES])
        struct.pack_into("<I", hdr_chk, _HDR_OFF_HEADER_CRC32, 0)
        got_hcrc = crc32_u32(hdr_chk)
        if got_hcrc != header_crc:
            raise ValueError(f"Q4LP header_crc32 mismatch: got=0x{got_hcrc:08x} want=0x{header_crc:08x}")
        got_pcrc = crc32_u32(memoryview(raw)[Q4_LOOP_HDR_BYTES:])
        if got_pcrc != payload_crc:
            raise ValueError(f"Q4LP payload_crc32 mismatch: got=0x{got_pcrc:08x} want=0x{payload_crc:08x}")

    # Verify exact byte offsets & +128 B zeroed guard tail for BF16 payload
    cd = hc_count * hidden_size
    n_extra = num_passes - 1
    vec_count = 2 + 2 * n_extra + n_mixers * (1 + 2 * n_extra)
    vec_bytes = vec_count * cd * 4
    if mat_qtype in (0, Q4_QT_BF16):
        mat_bytes = (rank * (2 * cd) + cd * rank + n_mixers * (rank * cd + cd * rank)) * 2
        expected_min = Q4_LOOP_HDR_BYTES + vec_bytes + mat_bytes
        if len(raw) != expected_min + Q4_ALIGN_HVX:
            raise ValueError(
                f"Q4LP size mismatch: got={len(raw)} expected={expected_min + Q4_ALIGN_HVX} (incl. +128B guard tail)"
            )
        if raw[-Q4_ALIGN_HVX:] != b"\x00" * Q4_ALIGN_HVX:
            raise ValueError("Q4LP trailing +128 B guard tail is not zeroed")
        assert (Q4_LOOP_HDR_BYTES + vec_bytes) % Q4_ALIGN_HVX == 0

    return {
        "magic": f"0x{magic:08x}",
        "version": version,
        "core_start": core_start,
        "core_end": core_end,
        "rank": rank,
        "num_passes": num_passes,
        "n_mixers": n_mixers,
        "mixer_layers": mixer_layers[:n_mixers],
        "flags": flags,
        "tau_p1": tau_p1,
        "tau_p2": tau_p2,
        "lora_b_param_count": lora_b_cnt,
        "mat_qtype": mat_qtype,
        "vec_offset": Q4_LOOP_HDR_BYTES,
        "mat_offset": Q4_LOOP_HDR_BYTES + vec_bytes,
        "total_bytes": len(raw),
    }


# ---------------------------------------------------------------------------
# Built-In Comprehensive Self-Test (--selftest)
# ---------------------------------------------------------------------------

def _make_synth_mlx_sidecar(
    out_dir: Path,
    *,
    num_passes: int = 3,
    include_raw: bool = False,
    include_tanh: bool = True,
    inject_lora_tensor: bool = False,
    lora_b_count_json: int = 0,
    zero_drift_json: bool = True,
    one_centered_norms: bool = False,
    g_state_scale: float = 0.4,
) -> Tuple[Path, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(12345)
    cd = 4 * 2048
    rank = 128
    mixers = [15, 19, 23, 27]
    tensors: Dict[str, Tuple[str, np.ndarray]] = {}
    refs: Dict[str, np.ndarray] = {}

    norm_s_delta = rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32)
    norm_a_delta = rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32)
    eff_norm_s = (1.0 + norm_s_delta).astype(np.float32)
    eff_norm_a = (1.0 + norm_a_delta).astype(np.float32)
    tensors["workspace_entry.norm_s.weight"] = ("F32", eff_norm_s if one_centered_norms else norm_s_delta)
    tensors["workspace_entry.norm_a.weight"] = ("F32", eff_norm_a if one_centered_norms else norm_a_delta)
    refs["ws_scale_s"] = eff_norm_s.reshape(-1)
    refs["ws_scale_a"] = eff_norm_a.reshape(-1)

    ea_t = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(2 * cd, rank)).astype(np.float32))
    eb_t = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(rank, cd)).astype(np.float32))
    tensors["workspace_entry.entry_a_t"] = ("BF16", ea_t)
    tensors["workspace_entry.entry_b_t"] = ("BF16", eb_t)
    refs["ws_a"] = np.ascontiguousarray(ea_t.T)
    refs["ws_b"] = np.ascontiguousarray(eb_t.T)

    for p in range(1, num_passes):
        gs_raw = rng.normal(0.0, g_state_scale, size=(4, 2048)).astype(np.float32)
        gm_raw = rng.normal(0.0, 0.4, size=(4, 2048)).astype(np.float32)
        tensors[f"pass.{p}.workspace_entry.gs_tanh"] = ("F32", np.tanh(gs_raw).astype(np.float32))
        refs[f"ws_gs_{p}"] = np.tanh(gs_raw).reshape(-1).astype(np.float32)
        if include_tanh:
            tensors[f"pass.{p}.workspace_entry.gm_tanh"] = ("F32", np.tanh(gm_raw).astype(np.float32))
        if include_raw:
            tensors[f"pass.{p}.workspace_entry.gm"] = ("F32", gm_raw)
        refs[f"ws_gm_{p}"] = np.tanh(gm_raw).reshape(-1).astype(np.float32)

    for lid in mixers:
        mn_delta = rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32)
        eff_mn = (1.0 + mn_delta).astype(np.float32)
        tensors[f"mixer.{lid}.norm.weight"] = ("F32", eff_mn if one_centered_norms else mn_delta)
        refs[f"mix_scale_{lid}"] = eff_mn.reshape(-1)
        ma_t = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(cd, rank)).astype(np.float32))
        mb_t = f32_to_bf16_u16(rng.normal(0.0, 0.02, size=(rank, cd)).astype(np.float32))
        tensors[f"mixer.{lid}.mix_a_t"] = ("BF16", ma_t)
        tensors[f"mixer.{lid}.mix_b_t"] = ("BF16", mb_t)
        refs[f"mix_a_{lid}"] = np.ascontiguousarray(ma_t.T)
        refs[f"mix_b_{lid}"] = np.ascontiguousarray(mb_t.T)
        for p in range(1, num_passes):
            dk_raw = rng.normal(0.0, 0.3, size=(4, 2048)).astype(np.float32)
            ga_raw = rng.normal(0.0, 0.3, size=(4, 2048)).astype(np.float32)
            if include_tanh:
                tensors[f"pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"] = ("F32", (1.0 + np.tanh(dk_raw)).astype(np.float32))
                tensors[f"pass.{p}.mixer.{lid}.gamma_tanh"] = ("F32", np.tanh(ga_raw).astype(np.float32))
            if include_raw:
                tensors[f"pass.{p}.mixer.{lid}.one_plus_dkappa"] = ("F32", (1.0 + dk_raw).astype(np.float32))
                tensors[f"pass.{p}.mixer.{lid}.gamma"] = ("F32", ga_raw)
            refs[f"mix_dk_{p}_{lid}"] = (1.0 + np.tanh(dk_raw)).reshape(-1).astype(np.float32)
            refs[f"mix_ga_{p}_{lid}"] = np.tanh(ga_raw).reshape(-1).astype(np.float32)

    if inject_lora_tensor:
        tensors["core_steps.0.layer.mlp.gate.lora_b"] = ("F32", np.ones((256, 16), dtype=np.float32) * 0.01)

    st_path = out_dir / "loop_adapter_mlx.safetensors"
    js_path = out_dir / "loop_adapter_mlx.json"
    write_safetensors_raw(st_path, tensors)
    meta = {
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": num_passes,
        "core_start": 12,
        "core_end": 28,
        "hc_count": 4,
        "hidden_size": 2048,
        "mixer_layers": mixers,
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": True,
        "loop_cd_omega": 0.0,
        "cache_policy": "commit_p1",
        "syndrome_early_exit": {"enabled": True, "tau_p1": DEFAULT_TAU_P1, "tau_p2": DEFAULT_TAU_P2},
        "lora_b_param_count": lora_b_count_json,
        "zero_base_weight_drift": zero_drift_json,
    }
    js_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir, refs


def run_selftest() -> int:
    print("[SELFTEST] Running pack_loop_q4lp.py verification suite...")
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)

        # 1. Rapid-MLX schema (36 tensors, pre-folded *_tanh) -> exact 23,921,024 B + CRC32 + byte offsets
        d_rapid, refs = _make_synth_mlx_sidecar(td / "rapid", include_raw=False, include_tanh=True)
        out_rapid = td / "rapid.q4lp"
        rep1 = pack_loop_q4lp(d_rapid, out_rapid, verify=True)
        assert rep1["total_bytes"] == 256 + 851968 + 23068672 + 128 == 23921024
        v1 = validate_q4lp(out_rapid)
        assert v1["vec_offset"] == 256 and v1["mat_offset"] == 256 + 851968 == 852224

        # Verify exact folded FP32 values (no double-tanh!) and exact transposed BF16 matrices
        blob = out_rapid.read_bytes()
        got_ws_s = np.frombuffer(blob, dtype=np.float32, count=8192, offset=256)
        got_ws_a_v = np.frombuffer(blob, dtype=np.float32, count=8192, offset=256 + 32768)
        got_ws_gs1 = np.frombuffer(blob, dtype=np.float32, count=8192, offset=256 + 2 * 32768)
        got_ws_gm1 = np.frombuffer(blob, dtype=np.float32, count=8192, offset=256 + 3 * 32768)
        assert np.allclose(got_ws_s, refs["ws_scale_s"], atol=0.0)
        assert np.allclose(got_ws_a_v, refs["ws_scale_a"], atol=0.0)
        assert np.allclose(got_ws_gs1, refs["ws_gs_1"], atol=0.0)
        assert np.allclose(got_ws_gm1, refs["ws_gm_1"], atol=0.0)
        got_ws_a_mat = np.frombuffer(blob, dtype=np.uint16, count=128 * 16384, offset=852224).reshape(128, 16384)
        assert np.array_equal(got_ws_a_mat, refs["ws_a"])
        print("  [PASS] 1. rapid-mlx 36-tensor schema -> 23,921,024 B, exact offsets, single-tanh & transpose")

        # 2. sliderforthewin dual (raw + *_tanh, 54 tensors) and raw-only (loop/) -> identical single-tanh output
        d_dual, _ = _make_synth_mlx_sidecar(td / "dual", include_raw=True, include_tanh=True)
        d_raw, _ = _make_synth_mlx_sidecar(td / "raw_only", include_raw=True, include_tanh=False)
        out_dual = td / "dual.q4lp"
        out_raw = td / "raw.q4lp"
        pack_loop_q4lp(d_dual, out_dual, verify=True)
        pack_loop_q4lp(d_raw, out_raw, verify=True)
        assert out_dual.read_bytes() == out_rapid.read_bytes(), "dual schema bytes diverged from rapid-mlx!"
        # raw_only computes tanh(raw) in fp32 (exact match to rapid-mlx within 1e-6)
        b_raw = out_raw.read_bytes()
        gm1_raw = np.frombuffer(b_raw, dtype=np.float32, count=8192, offset=256 + 3 * 32768)
        assert float(np.max(np.abs(gm1_raw - refs["ws_gm_1"]))) < 1e-6
        print("  [PASS] 2. sliderforthewin dual (54T) & raw-only schemas match single-tanh folding")

        # 3. Raw PyTorch schema (looped-qwen4-exp-v1, 46 F32 tensors)
        d_ckpt = td / "ckpt_raw"
        rng = np.random.default_rng(77)
        cd, rank = 8192, 128
        raw_t: Dict[str, Tuple[str, np.ndarray]] = {
            "workspace_entry.entry_a": ("F32", rng.normal(0.0, 0.02, size=(rank, 2 * cd)).astype(np.float32)),
            "workspace_entry.entry_b": ("F32", rng.normal(0.0, 0.02, size=(cd, rank)).astype(np.float32)),
            "workspace_entry.norm_s.weight": ("F32", rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32)),
            "workspace_entry.norm_a.weight": ("F32", rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32)),
            "workspace_entry.g_state_base": ("F32", rng.normal(0.0, 0.1, size=(4, 2048)).astype(np.float32)),
            "workspace_entry.g_state_pass": ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32)),
            "workspace_entry.g_state_rem": ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32)),
            "workspace_entry.g_mix_base": ("F32", rng.normal(0.0, 0.1, size=(4, 2048)).astype(np.float32)),
            "workspace_entry.g_mix_pass": ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32)),
            "workspace_entry.g_mix_rem": ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32)),
        }
        for lid in (15, 19, 23, 27):
            p = f"cross_pass_mixers.{lid}"
            raw_t[f"{p}.mix_a"] = ("F32", rng.normal(0.0, 0.02, size=(rank, cd)).astype(np.float32))
            raw_t[f"{p}.mix_b"] = ("F32", rng.normal(0.0, 0.02, size=(cd, rank)).astype(np.float32))
            raw_t[f"{p}.norm.weight"] = ("F32", rng.normal(0.0, 0.05, size=(4, 2048)).astype(np.float32))
            raw_t[f"{p}.delta_kappa"] = ("F32", rng.normal(0.0, 0.1, size=(4, 2048)).astype(np.float32))
            raw_t[f"{p}.dkappa_pass"] = ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32))
            raw_t[f"{p}.dkappa_rem"] = ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32))
            raw_t[f"{p}.gamma"] = ("F32", rng.normal(0.0, 0.1, size=(4, 2048)).astype(np.float32))
            raw_t[f"{p}.gamma_pass"] = ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32))
            raw_t[f"{p}.gamma_rem"] = ("F32", rng.normal(0.0, 0.1, size=(7, 4, 2048)).astype(np.float32))
        write_safetensors_raw(d_ckpt / "ckpt_best.safetensors", raw_t)
        (d_ckpt / "ckpt_best.json").write_text(json.dumps({
            "format": "looped-qwen4-exp-v1",
            "loop_config": {
                "core_start": 12, "core_end": 28, "num_passes": 3, "hc_count": 4, "hidden_size": 2048,
                "mixer_layers": [15, 19, 23, 27], "lora_rank": 0, "coda_lora_rank": 0,
                "coda_lora_layers": 0, "gate_lora_rank": 0, "coda_gate_lora_rank": 0,
                "delta_rms_match": True, "s_hat_mode": "rms_match", "loop_cd_omega": 0.0,
            },
        }), encoding="utf-8")
        out_ckpt = td / "ckpt.q4lp"
        rep3 = pack_loop_q4lp(d_ckpt, out_ckpt, verify=True)
        assert rep3["total_bytes"] == 23921024
        print("  [PASS] 3. sliderforthewin raw ckpt_best (46 F32 tensors) -> 23,921,024 B Q4LP v1")

        # 4. Negative fail-closed LoRA & corruption tests
        d_lora_t, _ = _make_synth_mlx_sidecar(td / "neg_lora_t", inject_lora_tensor=True)
        for label, src_case in [
            ("non-zero LoRA tensor", d_lora_t),
            ("lora_b_param_count!=0 in JSON", _make_synth_mlx_sidecar(td / "neg_lora_j", lora_b_count_json=16)[0]),
            ("zero_base_weight_drift=False", _make_synth_mlx_sidecar(td / "neg_drift", zero_drift_json=False)[0]),
        ]:
            try:
                pack_loop_q4lp(src_case, td / "should_not_exist.q4lp")
                raise AssertionError(f"Fail-closed gate FAILED to reject: {label}")
            except ValueError as exc:
                assert "ZERO-LORA" in str(exc), f"Unexpected error text: {exc}"

        # Corrupt 1 payload byte -> validate_q4lp MUST catch payload_crc32 failure
        corrupt = bytearray(out_rapid.read_bytes())
        corrupt[512] ^= 0x01
        bad_p = td / "corrupt.q4lp"
        bad_p.write_bytes(bytes(corrupt))
        try:
            validate_q4lp(bad_p)
            raise AssertionError("validate_q4lp failed to catch corrupted payload CRC32!")
        except ValueError as exc:
            assert "payload_crc32" in str(exc)

        # Corrupt guard tail byte -> validate_q4lp MUST catch non-zero guard tail (after fixing CRC)
        bad_tail = bytearray(out_rapid.read_bytes())
        bad_tail[-1] = 0xFF
        new_pcrc = crc32_u32(memoryview(bad_tail)[Q4_LOOP_HDR_BYTES:])
        struct.pack_into("<I", bad_tail, 88, new_pcrc)
        struct.pack_into("<I", bad_tail, 96, 0)
        struct.pack_into("<I", bad_tail, 96, crc32_u32(memoryview(bad_tail)[:Q4_LOOP_HDR_BYTES]))
        bad_tp = td / "bad_tail.q4lp"
        bad_tp.write_bytes(bytes(bad_tail))
        try:
            validate_q4lp(bad_tp)
            raise AssertionError("validate_q4lp failed to catch non-zero guard tail!")
        except ValueError as exc:
            assert "guard tail" in str(exc)

        print("  [PASS] 4. Fail-closed negative tests (LoRA tensor, lora_b!=0, drift=False, CRC32 & guard-tail corruption)")

        # 5. #636/#638 ONE-centered (mean~1.0) vs ZERO-centered (mean~0.0) RMSNorm auto-detection -> 0-byte-diff parity!
        d_one, refs_one = _make_synth_mlx_sidecar(td / "one_centered", one_centered_norms=True)
        out_one = td / "one.q4lp"
        rep5 = pack_loop_q4lp(d_one, out_one, verify=True)
        assert rep1["norm_centering"] == "zero-centered"
        assert rep5["norm_centering"] == "one-centered"
        assert out_one.read_bytes() == out_rapid.read_bytes(), "ONE-centered norms must match ZERO-centered byte-for-byte!"
        got_one_s = np.frombuffer(out_one.read_bytes(), dtype=np.float32, count=8192, offset=256)
        assert 0.8 < float(np.mean(got_one_s)) < 1.2, f"ONE-centered norm was double-shifted: mean={np.mean(got_one_s)}"
        assert np.allclose(got_one_s, refs_one["ws_scale_s"], atol=0.0)
        print("  [PASS] 5. ONE-centered vs ZERO-centered RMSNorm auto-centering (exact 0-byte-diff, zero ~2.0x bug)")

        # 6. #636/#638 Collapsed-gate fail-closed guard (effective_identity_pct > 97.0%) + explicit override
        d_col, _ = _make_synth_mlx_sidecar(td / "collapsed", one_centered_norms=True, g_state_scale=0.018)
        out_col = td / "collapsed.q4lp"
        try:
            pack_loop_q4lp(d_col, out_col, verify=True)
            raise AssertionError("Collapsed-gate guard FAILED to reject effective_identity_pct > 97%!")
        except ValueError as exc:
            assert "COLLAPSED-GATE" in str(exc), f"Unexpected collapsed-gate error: {exc}"
        assert not out_col.exists(), "Failed pack must not leave partial .q4lp file behind"
        rep6 = pack_loop_q4lp(d_col, out_col, allow_collapsed_gates=True, verify=True)
        assert rep6["effective_identity_pct"] > 97.0
        assert rep6["mean_abs_tanh_g_state"] < 0.03
        print("  [PASS] 6. Collapsed-gate fail-closed guard (>97% identity rejected, --allow-collapsed-gates override verified)")

    print("[SELFTEST] ALL pack_loop_q4lp.py CHECKS PASSED!")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-LoRA Q4LP v1 recurrent-depth sidecar packer")
    ap.add_argument("--src", type=Path, help="Sidecar directory or .safetensors path")
    ap.add_argument("--json", dest="meta_json", type=Path, default=None, help="Optional explicit sidecar .json path")
    ap.add_argument("--out", type=Path, help="Output .q4lp path")
    ap.add_argument("--tau-p1", type=float, default=None, help="Optional Pass 0->1 syndrome threshold override")
    ap.add_argument("--tau-p2", type=float, default=None, help="Optional Pass 1->2 syndrome threshold override")
    ap.add_argument("--allow-collapsed-gates", action="store_true",
                    help="Explicitly override fail-closed effective_identity_pct > 97.0% collapsed-gate guard")
    ap.add_argument("--verify", action="store_true", help="Validate an existing --src .q4lp file (or verify after pack)")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true",
                    help="Run built-in positive + fail-closed negative self-test")
    args = ap.parse_args()

    if args.selftest:
        return run_selftest()
    if args.verify and args.src and not args.out:
        res = validate_q4lp(args.src)
        print(f"[PASS] Q4LP valid: {json.dumps(res)}")
        return 0
    if not args.src or not args.out:
        ap.error("--src and --out are required unless --selftest or (--verify --src <file.q4lp>) is specified")
    pack_loop_q4lp(
        args.src,
        args.out,
        meta_json=args.meta_json,
        tau_p1_override=args.tau_p1,
        tau_p2_override=args.tau_p2,
        allow_collapsed_gates=args.allow_collapsed_gates,
        verify=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
