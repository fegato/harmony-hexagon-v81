#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
colab_v4_v104_driver.py — Resumable Morrowmake/fitq v1.0.4 Quantization Driver
for Harmony V4 (`Qwen4-35B-A3B` on Redmagic 11 Pro SM8850 Hexagon v81).

Clean-room Apache-2.0 orchestration driver with Morrowmake/fitq v1.0.4
(commit `5c79229ec6`, Apache-2.0 / CC-BY-4.0) attribution.

Capabilities:
  1. `--mode gate` (~30 min on Colab A100/H100, Rule #1 real-data ceiling gates
     on layers L00, L15, L24, L36 with single shared `--record-to`/`--round-from`
     activation capture):
       - Gate A: Stock `Morrowmake/fitq v1.0.4` (`5c79229ec6`) vs `PR #21`
         (`ea8a7046812a9e2c980f48a5f3cd68f8b8f1e998`, coupled Schur/fine-CD refit +
         hybrid dyadic MoE H_out + MSE int8 clip) + `PR #26`
         (`fa366f532f8893de03c998ccf912744766584820`, `--moe-router-power 2`).
         Promotes ONLY if real-data error gain >= 5.0% at <= 1.15x wall time.
       - Gate B: `HC = Q8_G64` (~353 MiB) + extra `t4` experts vs `HC = BF16`
         (~654 MiB, `--role-code mixer=exact`) at matched 10.0 GiB RAM budget.
       - Gate C: `{t2, t4}` (`arm18` immediate) vs `{t2, t2p5, t3, t4}` (`arm19`)
         at matched ~9.95 GiB budget.
  2. `--mode full` (Resumable 40L + optional blk.40 MTP v1.0.4 pipeline targeting
     9.94–10.19 GiB `dma_buf` on 16 GB RM11 Pro):
       - Pinned `Morrowmake/fitq v1.0.4` (`5c79229ec6`) with `2pt-fp32`
         floor-cancelling sensitivity, built-in `20.0x` nonzero-median per-expert
         routed-energy winsorization, `--pack-mode single-doc`, `kl_mask.pt`,
         `conv1d` seam masking, `--allow-lowbit`, `--allow-split-groups`,
         `--role-widths experts=t2,t4` (1,024–2,048 promoted `t4` mats, or
         explicit `--width-map`), AND hard-enforced `--rot-in-max 512 --rot-out-max 128`
         matching Hexagon v81 `arm17`/`arm18_fitq_v81.so`!
       - Extracts per-layer `layer_LL.pt` (v2 mixed-code schema supporting
         independent per-expert gate/up/down `code_id` + strictly per-expert
         `out_signs_dn` and optional per-expert `out_signs_gate`/`out_signs_up`),
         verifying every layer via compiled C11 `fitq_ref.h` (`max_abs == 0`) and
         writing atomic `.pt` + SHA-256 `.pt.ok` checkpoints for crash-free resume.
       - Builds exact Harmony sidecars:
           * `lm_head_w6_g64.q4sc` + `.q4sc.json` (`Q4_TID_OUTPUT_LM_HEAD=2`,
             `Q4_QT_HVX_W6_G64=41`, `TILE32`, `FWHT-64`, `scale_exp_bias=7`,
             388.4 MiB; honors NG-QUANT-03, never emits W4_G64 lm_head).
           * `ple_proj_bf16.q4sc` + `.q4sc.json` (`Q4_TID_PLE_KEY=60` +
             `Q4_TID_PLE_VALUE=61` at layer 1, `Q4_QT_BF16=2`, 40.0 MiB).
       - Runs automatic 4,096-token BF16 KLD evaluation (`fitq eval --activation a8
         --dtype bf16 --kl-mask auto`) and prints the exact one-liner
         `merge_v4_fitq_q4rm.py` splice command.
  3. `--selftest` (Zero GPU / zero network local verification):
       - Validates all v1.0.4 Gate A/B/C & Full CLI builders, C11 `fitq_ref.h`
         wire check across `t2`/`t2p5`/`t3`/`t4`, C11 `W6_G64` `TILE32` round-trip
         (`max_abs == 0`), atomic `.pt` + SHA-256 `.ok` resume/tamper checks,
         and full end-to-end splice + verification through `merge_v4_fitq_q4rm.py`!

Colab Quick Launch (<30s setup):
  python colab_v4_v104_driver.py --mode gate --model Qwen/Qwen4-35B-A3B --out-dir /content/v4_v104
  python colab_v4_v104_driver.py --mode full --model Qwen/Qwen4-35B-A3B --out-dir /content/v4_v104 \\
      --t4-budget-mats 1536 --base-q4rm /content/qwen4_rm11_A_iq_v2.q4rm

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# 0. Pinned Upstream References & Exact Harmony ABI Constants
# =============================================================================
FITQ_REPO_URL = "https://github.com/Morrowmake/fitq.git"
FITQ_V104_SHA = "5c79229ec6"
PR21_NUMBER = 21
PR21_HEAD_SHA = "ea8a7046812a9e2c980f48a5f3cd68f8b8f1e998"
PR26_NUMBER = 26
PR26_HEAD_SHA = "fa366f532f8893de03c998ccf912744766584820"

GATE_LAYERS_DEFAULT = (0, 15, 24, 36)
GATE_A_MIN_GAIN_PCT = 5.0
GATE_A_MAX_TIME_RATIO = 1.15
V104_WINSOR_MULT_EXPECTED = 20.0

# Exact Harmony Hexagon v81 rotation bounds (arm17 / arm18_fitq_v81.so)
HARMONY_ROT_IN_MAX = 512
HARMONY_ROT_OUT_MAX = 128
HARMONY_ALLOWED_ROT_IN = (128, 512)
HARMONY_ALLOWED_ROT_OUT = (1, 128)

# Exact IEEE-754 float32 unit bit parity vs hw_quant/v4/fitq_ref.h
CODE_META: Dict[str, Dict[str, Any]] = {
    "t2":   {"code_id": 0, "w_c": 16, "c256": 32347, "unit_u32": 0x3C99E99B, "unit_f32": 0.018788149580359460, "bits": 2.0},
    "t2p5": {"code_id": 1, "w_c": 20, "c256": 32402, "unit_u32": 0x3CA84241, "unit_f32": 0.020539404824376106, "bits": 2.5},
    "t3":   {"code_id": 2, "w_c": 24, "c256": 32440, "unit_u32": 0x3CAB35F1, "unit_f32": 0.020899744704365730, "bits": 3.0},
    "t4":   {"code_id": 3, "w_c": 32, "c256": 7296,  "unit_u32": 0x3DF62ACF, "unit_f32": 0.120198838412761690, "bits": 4.0},
}
WC_TO_CODE = {v["w_c"]: k for k, v in CODE_META.items()}

# Harmony sidecar ABI constants (include/q4_format.h v1.0)
Q4_ALIGN_VEC = 128
Q4_LAYER_GLOBAL = 0xFFFF
Q4_QT_BF16 = 2
Q4_QT_HVX_W6_G64 = 41
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_TILE32 = 5
Q4_SWZ_NONE = 0
Q4_SWZ_HVX_TILE32 = 5
Q4_TFLAG_FWHT_SIGNS = 1 << 7
Q4_MHINT_DENSE = 0
Q4_MHINT_LM_HEAD = 1
Q4_TID_OUTPUT_LM_HEAD = 2
Q4_TID_PLE_KEY = 60
Q4_TID_PLE_VALUE = 61
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534
Q4_W6_EXP_BIAS = 7
Q4_W6_SHIFT = 128.0  # 2^7
FP16_MIN_NORMAL = 6.103515625e-5  # 2^-14
FP16_MAX_NORMAL = 65504.0

# Harmony Qwen4-35B-A3B v4 RAM accounting constants (16 GB RM11 Pro, ~11.0 GiB MemAvail)
BASE_DENSE_MIB = 1588.90
BASE_PLE_DELTA_MIB = 12.00     # BF16 ple_proj (40 MiB) vs Q8/W4 base (~28 MiB)
W6_LM_HEAD_MIB = 388.40        # [248320, 2048] W6_G64 TILE32 (25 * K * (N/32))
RUNTIME_FIXED_MIB = 271.00     # 60M GDN FP32 + 62M KV@4K + 149M scratch
T2_ALL_EXPERTS_MIB = 40 * 256 * 776 / 1024.0  # 7,760.0 MiB (10,240 * 776 KiB)
EXTRA_MIB_PER_T4_MAT = 0.25    # +256 KiB per promoted t4 matrix (512x2048 or 2048x512)
TARGET_DMA_BUF_LO_GIB = 9.94
TARGET_DMA_BUF_HI_GIB = 10.19


# =============================================================================
# 1. Generic Utilities: Hashing, Atomic IO, Subprocess Runner, C11 Compiler
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    """Write bytes atomically via sibling .tmp + os.replace and return SHA-256 hex."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return atomic_write_bytes(path, raw)


def write_ok_sidecar(target: Path, digest: Optional[str] = None) -> Path:
    sha = digest or sha256_file(target)
    ok_path = Path(str(target) + ".ok")
    atomic_write_bytes(ok_path, f"{sha}  {target.name}\n".encode("utf-8"))
    return ok_path


def verify_ok_sidecar(target: Path, min_bytes: int = 1) -> Tuple[bool, str]:
    """Return (valid, sha256) iff target + target.ok exist and SHA-256 matches."""
    ok_path = Path(str(target) + ".ok")
    if not target.is_file() or not ok_path.is_file():
        return False, ""
    if target.stat().st_size < min_bytes:
        return False, ""
    try:
        toks = ok_path.read_text(encoding="utf-8").strip().split()
        expected = toks[0].lower() if toks else ""
    except OSError:
        return False, ""
    if len(expected) != 64 or not re.fullmatch(r"[0-9a-f]{64}", expected):
        return False, ""
    actual = sha256_file(target)
    return (actual == expected), actual


def float32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def _win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}" + s[2:].replace("\\", "/")
    return s.replace("\\", "/")


def run_cmd(
    argv: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    env_extra: Optional[Dict[str, str]] = None,
    dry_run: bool = False,
    log_tag: str = "cmd",
) -> Tuple[int, float]:
    """Run a subprocess streaming stdout/stderr, returning (returncode, wall_sec)."""
    cmd_str = " ".join(str(x) for x in argv)
    print(f"[{log_tag}] $ {cmd_str}", flush=True)
    if dry_run:
        return 0, 0.0
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    proc = subprocess.run([str(x) for x in argv], cwd=str(cwd) if cwd else None, env=env)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"[{log_tag}] failed (exit={proc.returncode}, {dt:.1f}s): {cmd_str}")
    return proc.returncode, dt


def project_harmony_dma_buf_gib(
    t4_mats: int,
    *,
    hc_bf16: bool = False,
    lm_head_w6: bool = True,
    ple_bf16: bool = True,
    hc_delta_mib: float = 301.0,
) -> Dict[str, float]:
    """Compute exact Harmony 16 GB RM11 Pro dma_buf projection (GiB)."""
    dense_mib = BASE_DENSE_MIB + (BASE_PLE_DELTA_MIB if ple_bf16 else 0.0) + (hc_delta_mib if hc_bf16 else 0.0)
    lm_mib = W6_LM_HEAD_MIB if lm_head_w6 else 440.01
    exp_mib = T2_ALL_EXPERTS_MIB + float(t4_mats) * EXTRA_MIB_PER_T4_MAT
    weights_mib = dense_mib + lm_mib + exp_mib
    total_mib = weights_mib + RUNTIME_FIXED_MIB
    return {
        "dense_mib": round(dense_mib, 2),
        "lm_head_mib": round(lm_mib, 2),
        "experts_mib": round(exp_mib, 2),
        "runtime_mib": round(RUNTIME_FIXED_MIB, 2),
        "weights_gib": round(weights_mib / 1024.0, 4),
        "total_dma_buf_gib": round(total_mib / 1024.0, 4),
        "headroom_vs_11_0_gib": round(11.0 - total_mib / 1024.0, 4),
    }


def t4_mats_to_fitq_target_gb(
    t4_mats: int,
    *,
    hc_bf16: bool = False,
    mtp_keep: bool = True,
    vision_omit: bool = True,
) -> float:
    """Translate desired Harmony promoted t4 matrix count (1024..2048) to fitq automap --target-gb.

    In `fitq.budget.automap`, `--target-gb` sizes the full `model.fitq` file including
    40.96 GB BF16 host PLE table (`--table exact`), `embed_tokens` (`int8row`, ~0.51 GB),
    `lm_head` (`plain8`, ~0.51 GB), optional `mtp` (`packed4`, ~0.46 GB), dense trunk
    (~1.60 GB; +0.31 GB if HC exact), and routed experts (base t2 = 8.05 GB + 0.2684 MB/t4 mat).
    """
    # Empirically calibrated against live Morrowmake/fitq v1.0.4 `fitq.plan` on Qwen4-35B-A3B:
    # 51.56 GB = 0 t4 mats (2-bit experts + dense), 52.00 GB = 1,568 t4 mats (9.88 GiB text VRAM).
    base_gb = 51.56 - (0.462 if not mtp_keep else 0.0) + (0.45 if not vision_omit else 0.0) + (0.315 if hc_bf16 else 0.0)
    return round(base_gb + float(max(0, t4_mats)) * (286_000.0 / 1e9), 3)


# =============================================================================
# 2. Upstream Morrowmake/fitq v1.0.4 Bootstrap & PR #21 / PR #26 Worktree
# =============================================================================

def ensure_fitq_repo(
    fitq_dir: Path,
    *,
    commit: str = FITQ_V104_SHA,
    apply_pr21_pr26: bool = False,
    dry_run: bool = False,
) -> Path:
    """Clone or verify pinned `Morrowmake/fitq` at `5c79229ec6` (+ optional isolated PR #21/#26)."""
    if dry_run:
        return fitq_dir
    if not (fitq_dir / ".git").exists():
        fitq_dir.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--filter=blob:none", FITQ_REPO_URL, str(fitq_dir)], log_tag="git")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(fitq_dir), text=True).strip()
    if not head.startswith(commit):
        run_cmd(["git", "fetch", "--all", "--tags"], cwd=fitq_dir, log_tag="git")
        run_cmd(["git", "checkout", "--detach", commit], cwd=fitq_dir, log_tag="git")
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(fitq_dir), text=True).strip()
    if not head.startswith(commit):
        raise RuntimeError(f"Expected fitq commit {commit}, got {head}")
    if apply_pr21_pr26:
        run_cmd(
            ["git", "fetch", "origin", f"pull/{PR21_NUMBER}/head:pr21", f"pull/{PR26_NUMBER}/head:pr26"],
            cwd=fitq_dir, log_tag="git-pr",
        )
        for pr_num, pr_sha, ref in (
            (PR21_NUMBER, PR21_HEAD_SHA, "pr21"),
            (PR26_NUMBER, PR26_HEAD_SHA, "pr26"),
        ):
            got = subprocess.check_output(["git", "rev-parse", ref], cwd=str(fitq_dir), text=True).strip()
            if not got.startswith(pr_sha[:10]):
                raise RuntimeError(f"PR #{pr_num} head moved: expected {pr_sha}, got {got}")
            run_cmd(
                ["git", "-c", "user.name=HarmonyGate", "-c", "user.email=gate@harmony.local",
                 "merge", "--no-edit", "--no-ff", ref],
                cwd=fitq_dir, log_tag=f"git-merge-pr{pr_num}",
            )
    return fitq_dir


def verify_fitq_v104_winsorization(fitq_dir: Path) -> float:
    """Verify upstream v1.0.4 automap enforces 20.0x median routed-energy winsorization."""
    am_py = fitq_dir / "fitq" / "budget" / "automap.py"
    if not am_py.is_file():
        raise FileNotFoundError(f"Missing {am_py}")
    txt = am_py.read_text(encoding="utf-8")
    m = re.search(r"_ROUTED_ENERGY_MAX_MEDIAN_MULT(?:\s*:\s*[^=]+)?\s*=\s*([0-9.]+)", txt)
    if not m:
        raise RuntimeError(f"{am_py}: _ROUTED_ENERGY_MAX_MEDIAN_MULT not found (not v1.0.4?)")
    val = float(m.group(1))
    if abs(val - V104_WINSOR_MULT_EXPECTED) > 1e-6:
        raise RuntimeError(f"Expected winsor mult {V104_WINSOR_MULT_EXPECTED}, got {val}")
    return val


def fitq_env(fitq_dir: Path, deterministic: bool = False) -> Dict[str, str]:
    env = {
        "PYTHONPATH": str(fitq_dir) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "0"),
    }
    if deterministic:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return env


# =============================================================================
# 3. Exact Morrowmake/fitq v1.0.4 Stage Command Builders
# =============================================================================

def build_ingest_cmd(
    py_exe: str,
    model_ref: str,
    calib_out: Path,
    *,
    rows: int = 128,
    extra_coverage_rows: int = 1024,
    seq_len: int = 2048,
    pack_mode: str = "single-doc",
    text_specs: Optional[List[str]] = None,
) -> List[str]:
    cfg: Dict[str, Any] = {
        "model": str(model_ref),
        "out": str(calib_out),
        "rows": int(rows),
        "extra_coverage_rows": int(extra_coverage_rows),
        "seq_len": int(seq_len),
        "pack_mode": str(pack_mode),
        "no_stitch": True,
        "pad_coverage_from_default": True,
        "trust_remote_code": False,
    }
    cfg["specs"] = list(text_specs) if text_specs else ["default"]
    return [py_exe, "-m", "fitq.text.ingest", "--json-config", json.dumps(cfg, sort_keys=True)]


def build_sensitivity_cmd(
    py_exe: str,
    model_ref: str,
    calib_dir: Path,
    sens_out: Path,
    *,
    device: str = "cuda",
    sensitivity_mode: str = "2pt-fp32",
    probe_pair: str = "t2,t4",
    max_tokens: int = 1024,
    expert_source: str = "mmap",
) -> List[str]:
    argv = [
        py_exe, "-m", "fitq.budget.auto_sensitivity",
        "--model", str(model_ref),
        "--text", str(calib_dir),
        "--out", str(sens_out),
        "--device", str(device),
        "--sensitivity-mode", str(sensitivity_mode),
        "--probe-pair", str(probe_pair),
        "--max-tokens", str(int(max_tokens)),
        "--route-rows", "auto",
        "--expert-source", str(expert_source),
    ]
    return argv


def build_plan_map_cmd(
    py_exe: str,
    model_ref: str,
    sens_dir: Path,
    out_map: Path,
    out_result: Path,
    *,
    target_gb: float,
    expert_widths: str = "t2,t4",
    mtp_mode: str = "keep",
    vision_mode: str = "omit",
    table_mode: str = "exact",
    embedding_mode: str = "int8row",
) -> List[str]:
    norm_widths = ",".join(w.lstrip("t") if w in ("t2", "t2p5", "t3", "t3p5", "t4") else w for w in expert_widths.split(","))
    norm_widths = norm_widths.replace("2p5", "2.5").replace("3p5", "3.5")
    _ = out_result  # fitq.plan emits JSON summary to stdout and writes map via --write-map
    return [
        py_exe, "-m", "fitq.plan",
        "--model", str(model_ref),
        "--sensitivity", str(sens_dir),
        "--target-gb", f"{float(target_gb):.3f}",
        "--quality", "max",
        "--allow-lowbit",
        "--role-widths", f"experts={norm_widths}",
        "--vision", str(vision_mode),
        "--mtp", str(mtp_mode),
        "--table", str(table_mode),
        "--embedding", str(embedding_mode),
        "--write-map", str(out_map),
        "--json",
    ]


def build_hout_cmd(
    py_exe: str,
    model_ref: str,
    calib_dir: Path,
    hout_out: Path,
    *,
    width_map: Optional[Path] = None,
    device: str = "cuda",
    threads: int = 8,
    rows: int = 128,
    expert_source: str = "mmap",
) -> List[str]:
    argv = [
        py_exe, "-m", "fitq.convert.hout",
        "--model", str(model_ref),
        "--text", str(calib_dir),
        "--out", str(hout_out),
        "--device", str(device),
        "--threads", str(int(threads)),
        "--experts", "off",
        "--sums", "split",
        "--row-chunk", "auto",
        "--segment", "auto",
        "--max-minutes", "0",
        "--rows", str(int(rows)),
        "--expert-source", str(expert_source),
    ]
    if width_map is not None:
        argv += ["--width-map", str(width_map)]
    return argv


def build_convert_cmd(
    py_exe: str,
    model_ref: str,
    calib_dir: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    width_map: Optional[Path] = None,
    hout_dir: Optional[Path] = None,
    layers: Optional[str] = None,
    with_ends: bool = False,
    record_to: Optional[Path] = None,
    round_from: Optional[Path] = None,
    hc_bf16: bool = False,
    ple_bf16: bool = True,
    lookatmyquant_dense_pins: bool = False,
    mtp_mode: str = "packed4",
    effort: str = "2x",
    device: str = "cuda",
    threads: int = 8,
    calib_bs: int = 8,
    calib_n: Optional[int] = None,
    moe_router_power: Optional[float] = None,
    budget_min: Optional[float] = None,
    low_disk: bool = False,
    expert_source: str = "mmap",
) -> List[str]:
    """Build exact `fitq.convert.driver` v1.0.4 argv with Hexagon v81 rotation lock."""
    argv = [
        py_exe, "-m", "fitq.convert.driver",
        "--model", str(model_ref),
        "--text", str(calib_dir),
        "--bits", "2",
        "--format", "1.0",
        "--out", str(out_dir),
        "--work", str(work_dir),
        "--device", str(device),
        "--threads", str(int(threads)),
        "--calib-bs", str(int(calib_bs)),
        *(["--calib-n", str(int(calib_n))] if calib_n is not None else []),
        "--rot-in-max", str(HARMONY_ROT_IN_MAX),
        "--rot-out-max", str(HARMONY_ROT_OUT_MAX),
        "--allow-lowbit",
        "--effort", str(effort),
        "--rounding", "twosided" if hout_dir is not None else "onesided",
        "--moe-dense", "twosided" if hout_dir is not None else "onesided",
        "--moe-experts", "onesided",
        "--protect", "auto",
        "--head", "plain8",
        "--vision", "omit",
        "--table", "exact",
        "--embedding", "int8row",
        "--mtp", str(mtp_mode),
        "--coverage", "auto",
        "--expert-source", str(expert_source),
        "--capture-spill",
        "--quality-rows", "0",
        "--low-disk" if low_disk else "--keep-work",
    ]
    if width_map is not None:
        argv += ["--width-map", str(width_map), "--allow-split-groups"]
    if hout_dir is not None:
        argv += ["--hout", str(hout_dir), "--hout-sums", "split"]
    if layers is not None:
        argv += ["--layers", str(layers)]
    if with_ends:
        argv.append("--with-ends")
    if record_to is not None:
        argv += ["--record-to", str(record_to)]
    if round_from is not None:
        argv += ["--round-from", str(round_from)]
    if hc_bf16:
        argv += ["--role-code", "mixer=exact"]
    if ple_bf16:
        argv += ["--role-code", "ple_proj=exact"]
    if lookatmyquant_dense_pins:
        # LookAtMyQuant v4 dense pinning (#346): BF16 indexer + ple_proj, Q8 mixer & shared_expert
        argv += ["--role-code", "indexer=exact"]
        if not hc_bf16:
            argv += ["--role-code", "mixer=plain8"]
        argv += ["--role-code", "shared=plain8"]
    if moe_router_power is not None:
        argv += ["--moe-router-power", f"{float(moe_router_power):g}"]
    if budget_min is not None:
        argv += ["--budget-min", f"{float(budget_min):g}"]
    return argv


def build_eval_cmd(
    py_exe: str,
    orig_model: str,
    quant_dir: Path,
    report_out: Path,
    *,
    rows: int = 2,
    seq_len: int = 2048,
    kl_mask: str = "auto",
    activation: str = "a8",
    dtype: str = "bf16",
    device: str = "cuda",
    no_long: bool = True,
    trust_remote_code: bool = True,
    no_teacher_noise: bool = True,
) -> List[str]:
    argv = [
        py_exe, "-m", "fitq.eval",
        "--orig", str(orig_model),
        "--quant", str(quant_dir),
        "--rows", str(int(rows)),
        "--seq-len", str(int(seq_len)),
        "--kl-mask", str(kl_mask),
        "--activation", str(activation),
        "--dtype", str(dtype),
        "--device", str(device),
        "--out", str(report_out),
    ]
    if trust_remote_code:
        argv.append("--trust-remote-code")
    if no_teacher_noise:
        argv.append("--no-teacher-noise")
    if no_long:
        argv.append("--no-long")
    return argv


# =============================================================================
# 4. C11 `fitq_ref.h` Wire Gate + Exact Reference Decoder (Cross-Platform)
# =============================================================================

def py_decode_fitq_tiles_u8(words_u32: np.ndarray, code_id: int) -> np.ndarray:
    """Exact bit-for-bit Python mirror of `fitq_decode_tile_16x16` in `fitq_ref.h`.

    words_u32: [..., W_c] uint32 -> uint8 [..., 256] (row-major 16x16).
    """
    arr = np.asarray(words_u32, dtype=np.uint32)
    orig_prefix = arr.shape[:-1]
    w_c = arr.shape[-1]
    flat = arr.reshape(-1, w_c)
    nt = flat.shape[0]
    if code_id in (0, 1, 2):
        ks = {0: 8, 1: 10, 2: 12}[code_id]
        # Reconstruct 64-step tail-biting bitring per tile
        n_bits = 64 * ks
        n_u32 = n_bits // 32
        assert w_c == n_u32
        k_const = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=np.uint64)
        # Extract bits MSB-first per uint32 word into bit array [nt, n_bits]
        shifts = np.arange(31, -1, -1, dtype=np.uint32)
        bits = ((flat[:, :, None] >> shifts[None, None, :]) & np.uint32(1)).reshape(nt, n_bits)
        # Circular 32-bit state window ending at (p+1)*ks mod n_bits
        # step p reads 32 bits starting at ((p + 1) * ks - 32) mod n_bits
        pos = np.arange(64, dtype=np.int64)[:, None] * ks + ks - 32 + np.arange(32, dtype=np.int64)[None, :]
        pos = pos % n_bits  # [64, 32]
        w_bits = bits[:, pos]  # [nt, 64, 32]
        w_sh = np.arange(31, -1, -1, dtype=np.uint64)
        state = np.sum(w_bits.astype(np.uint64) << w_sh[None, None, :], axis=-1)  # [nt, 64]
        k_vec = k_const[np.arange(64) & 3]  # [64]
        r1 = (state * k_vec[None, :]) & np.uint64(0xFFFFFFFF)
        # All SyAv codes (t2/t2p5/t3) share identical 3-op SyAv step (fitq_ref.h:97-108)!
        y = r1 & np.uint64(0x87878787)
        r = (r1 + y + (y << np.uint64(4))) & np.uint64(0xFFFFFFFF)
        out = np.empty((nt, 64, 4), dtype=np.uint8)
        for v in range(4):
            out[:, :, v] = ((r >> np.uint64(8 * v)) & np.uint64(0xFF)).astype(np.uint8)
        return out.reshape(*orig_prefix, 256)
    if code_id == 3:
        assert w_c == 32
        k0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint64)[np.arange(64) & 3]
        k1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint64)[np.arange(64) & 3]
        # Coarse ring = first 16 words (512 bits, kS=8)
        coarse_w = flat[:, :16]
        shifts = np.arange(31, -1, -1, dtype=np.uint32)
        bits = ((coarse_w[:, :, None] >> shifts[None, None, :]) & np.uint32(1)).reshape(nt, 512)
        pos = (np.arange(64, dtype=np.int64)[:, None] * 8 + 8 - 32 + np.arange(32, dtype=np.int64)[None, :]) % 512
        w_sh = np.arange(31, -1, -1, dtype=np.uint64)
        state = np.sum(bits[:, pos].astype(np.uint64) << w_sh[None, None, :], axis=-1)
        a = (state * k0[None, :]) & np.uint64(0xFFFFFFFF)
        b = (state * k1[None, :]) & np.uint64(0xFFFFFFFF)
        c = (a & np.uint64(0x0F0F0F0F)) + ((a >> np.uint64(4)) & np.uint64(0x0F0F0F0F)) + (b & np.uint64(0x0F0F0F0F))
        # Fine words = flat[:, 16:32], 4-lane planar (fitq_ref.h:113-119):
        # f_word = (fine_words[t >> 2] >> (2 * (t & 3))) & 0x03030303u
        fine_w = flat[:, 16:32].astype(np.uint64)
        p_idx = np.arange(64, dtype=np.int64)
        f_word = (fine_w[:, p_idx >> 2] >> np.uint64(2 * (p_idx & 3))[None, :]) & np.uint64(0x03030303)
        packed = (c + (f_word << np.uint64(2))) & np.uint64(0xFFFFFFFF)
        out = np.empty((nt, 64, 4), dtype=np.uint8)
        for v in range(4):
            out[:, :, v] = ((packed >> np.uint64(8 * v)) & np.uint64(0xFF)).astype(np.uint8)
        return out.reshape(*orig_prefix, 256)
    raise ValueError(f"Unsupported code_id={code_id}")


class C11FitqWireVerifier:
    """Compiles `fitq_ref.h` once via native gcc or wsl gcc and runs 0-mismatch wire checks."""

    def __init__(self, fitq_ref_dir: Path):
        self.fitq_ref_dir = fitq_ref_dir.resolve()
        if not (self.fitq_ref_dir / "fitq_ref.h").is_file():
            raise FileNotFoundError(f"Missing fitq_ref.h in {self.fitq_ref_dir}")
        self._tmpdir = Path(tempfile.mkdtemp(prefix="fitq_v104_c11_"))
        self._mode: str = "none"
        self._lib: Optional[ctypes.CDLL] = None
        self._bin_path: Optional[Path] = None
        self._compile()

    def _compile(self) -> None:
        c_src = (
            '#include <stdint.h>\n'
            '#include <stdio.h>\n'
            '#include <stdlib.h>\n'
            '#include <string.h>\n'
            '#include "fitq_ref.h"\n'
            'static inline float f16_bits_to_f32(uint16_t h) {\n'
            '    uint32_t s = (uint32_t)(h & 0x8000u) << 16;\n'
            '    uint32_t e = (h >> 10) & 0x1Fu;\n'
            '    uint32_t m = h & 0x3FFu;\n'
            '    uint32_t u;\n'
            '    if (e == 31u) { u = s | 0x7F800000u | (m << 13); }\n'
            '    else if (e == 0u) {\n'
            '        if (m == 0u) { u = s; }\n'
            '        else { uint32_t su = 0x33800000u; float sf; memcpy(&sf, &su, 4); float v = (float)m * sf; return s ? -v : v; }\n'
            '    } else { u = s | ((e + 112u) << 23) | (m << 13); }\n'
            '    float f; memcpy(&f, &u, 4); return f;\n'
            '}\n'
            'void decode_tiles_batch(const uint32_t *w, int n_tiles, int cid, uint8_t *out_u8) {\n'
            '    uint32_t nw = fitq_tile_words(cid);\n'
            '    for (int i = 0; i < n_tiles; ++i) {\n'
            '        fitq_decode_tile_16x16(w + (size_t)i * nw, cid, out_u8 + (size_t)i * 256u, NULL);\n'
            '    }\n'
            '}\n'
            'void dequant_w6_tile32_row(const uint8_t *tile, uint32_t r, uint32_t K, int exp_bias, float *out) {\n'
            '    const uint32_t ng = K >> 6;\n'
            '    float inv_sh = 1.0f;\n'
            '    if (exp_bias != 0) {\n'
            '        uint32_t eu = (uint32_t)(127 - exp_bias) << 23;\n'
            '        memcpy(&inv_sh, &eu, 4);\n'
            '    }\n'
            '    const uint8_t *l4 = tile + (size_t)r * (K >> 1);\n'
            '    const uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);\n'
            '    const uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;\n'
            '    for (uint32_t c = 0u; c < K; c += 512u) {\n'
            '        const uint8_t *bh = h2 + (c >> 2);\n'
            '        for (uint32_t seg = 0u; seg < 4u; ++seg) {\n'
            '            const uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);\n'
            '            uint32_t nsh = (seg & 1u) * 4u, hsh = seg * 2u;\n'
            '            uint32_t g0 = (c >> 6) + seg * 2u;\n'
            '            uint16_t ha = (uint16_t)sr[2u * g0] | ((uint16_t)sr[2u * g0 + 1u] << 8);\n'
            '            uint16_t hb = (uint16_t)sr[2u * (g0 + 1u)] | ((uint16_t)sr[2u * (g0 + 1u) + 1u] << 8);\n'
            '            float sa = f16_bits_to_f32(ha) * inv_sh;\n'
            '            float sb = f16_bits_to_f32(hb) * inv_sh;\n'
            '            for (uint32_t i = 0u; i < 64u; ++i) {\n'
            '                int qa = ((bl[i] >> nsh) & 0x0F) | (((bh[i] >> hsh) & 3) << 4);\n'
            '                int qb = ((bl[i + 64u] >> nsh) & 0x0F) | (((bh[i + 64u] >> hsh) & 3) << 4);\n'
            '                out[c + seg * 128u + i] = sa * (float)(2 * qa - 63);\n'
            '                out[c + seg * 128u + 64u + i] = sb * (float)(2 * qb - 63);\n'
            '            }\n'
            '        }\n'
            '    }\n'
            '}\n'
        )
        c_cli = c_src + (
            'int main(int argc, char **argv) {\n'
            '    if (argc < 4) return 2;\n'
            '    if (argv[1][0] == \'f\') {\n'
            '        int cid = atoi(argv[2]), nt = atoi(argv[3]);\n'
            '        uint32_t nw = fitq_tile_words(cid);\n'
            '        uint32_t *w = (uint32_t *)malloc((size_t)nt * nw * 4u);\n'
            '        uint8_t *o = (uint8_t *)malloc((size_t)nt * 256u);\n'
            '        FILE *fi = fopen(argv[4], "rb");\n'
            '        if (!fi || fread(w, 4u, (size_t)nt * nw, fi) != (size_t)nt * nw) return 3;\n'
            '        fclose(fi);\n'
            '        decode_tiles_batch(w, nt, cid, o);\n'
            '        FILE *fo = fopen(argv[5], "wb");\n'
            '        if (!fo || fwrite(o, 1u, (size_t)nt * 256u, fo) != (size_t)nt * 256u) return 4;\n'
            '        fclose(fo); free(w); free(o); return 0;\n'
            '    }\n'
            '    if (argv[1][0] == \'w\') {\n'
            '        uint32_t N = (uint32_t)atoi(argv[2]), K = (uint32_t)atoi(argv[3]);\n'
            '        int bias = atoi(argv[4]);\n'
            '        size_t nb = (size_t)(N / 32u) * 25u * K;\n'
            '        uint8_t *buf = (uint8_t *)malloc(nb);\n'
            '        float *out = (float *)malloc((size_t)N * K * 4u);\n'
            '        FILE *fi = fopen(argv[5], "rb");\n'
            '        if (!fi || fread(buf, 1u, nb, fi) != nb) return 5;\n'
            '        fclose(fi);\n'
            '        for (uint32_t r = 0u; r < N; ++r) {\n'
            '            dequant_w6_tile32_row(buf + (size_t)(r >> 5) * 25u * K, r & 31u, K, bias, out + (size_t)r * K);\n'
            '        }\n'
            '        FILE *fo = fopen(argv[6], "wb");\n'
            '        if (!fo || fwrite(out, 4u, (size_t)N * K, fo) != (size_t)N * K) return 6;\n'
            '        fclose(fo); free(buf); free(out); return 0;\n'
            '    }\n'
            '    return 1;\n'
            '}\n'
        )
        # Prefer native shared library on Linux/Colab (zero subprocess overhead per layer)
        if os.name != "nt" and shutil.which("gcc"):
            c_path = self._tmpdir / "fitq_gate.c"
            so_path = self._tmpdir / "libfitq_gate.so"
            c_path.write_text(c_src, encoding="utf-8")
            subprocess.check_call([
                "gcc", "-std=c11", "-O2", "-shared", "-fPIC",
                f"-I{self.fitq_ref_dir}", str(c_path), "-o", str(so_path),
            ])
            lib = ctypes.CDLL(str(so_path))
            lib.decode_tiles_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            lib.dequant_w6_tile32_row.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
            ]
            self._lib = lib
            self._mode = "native-so"
            return

        # Windows / fallback: compile tiny CLI via WSL gcc (or native gcc if present)
        c_path = self._tmpdir / "fitq_gate_cli.c"
        c_path.write_text(c_cli, encoding="utf-8")
        if shutil.which("wsl"):
            bin_path = self._tmpdir / "fitq_gate_cli"
            r = subprocess.run(
                ["wsl", "gcc", "-std=c11", "-O2", "-Wall", "-Wextra",
                 f"-I{_win_to_wsl_path(self.fitq_ref_dir)}",
                 _win_to_wsl_path(c_path), "-o", _win_to_wsl_path(bin_path)],
                capture_output=True, text=True,
            )
            if r.returncode == 0:
                self._bin_path = bin_path
                self._mode = "wsl-gcc"
                return
        if shutil.which("gcc"):
            bin_path = self._tmpdir / ("fitq_gate_cli.exe" if os.name == "nt" else "fitq_gate_cli")
            subprocess.check_call([
                "gcc", "-std=c11", "-O2", f"-I{self.fitq_ref_dir}", str(c_path), "-o", str(bin_path),
            ])
            self._bin_path = bin_path
            self._mode = "native-cli"
            return
        raise RuntimeError("No C11 compiler (gcc or wsl gcc) available for mandatory fitq_ref.h wire gate!")

    @property
    def mode(self) -> str:
        return self._mode

    def decode_tiles(self, words_u32: np.ndarray, code_id: int) -> np.ndarray:
        w = np.ascontiguousarray(words_u32, dtype="<u4")
        nw = CODE_META[WC_TO_CODE[w.shape[-1]]]["w_c"]
        flat = w.reshape(-1, nw)
        nt = flat.shape[0]
        if self._mode == "native-so":
            assert self._lib is not None
            out = np.empty((nt, 256), dtype=np.uint8)
            self._lib.decode_tiles_batch(flat.ctypes.data, int(nt), int(code_id), out.ctypes.data)
            return out.reshape(*w.shape[:-1], 256)
        assert self._bin_path is not None
        in_p = self._tmpdir / "in_tiles.bin"
        out_p = self._tmpdir / "out_tiles.bin"
        in_p.write_bytes(flat.tobytes())
        if self._mode == "wsl-gcc":
            subprocess.check_call([
                "wsl", _win_to_wsl_path(self._bin_path), "f", str(code_id), str(nt),
                _win_to_wsl_path(in_p), _win_to_wsl_path(out_p),
            ])
        else:
            subprocess.check_call([str(self._bin_path), "f", str(code_id), str(nt), str(in_p), str(out_p)])
        return np.frombuffer(out_p.read_bytes(), dtype=np.uint8).copy().reshape(*w.shape[:-1], 256)

    def dequant_w6_tile32(self, blob: bytes, n_rows: int, n_cols: int, exp_bias: int = Q4_W6_EXP_BIAS) -> np.ndarray:
        if self._mode == "native-so":
            assert self._lib is not None
            raw = np.frombuffer(blob, dtype=np.uint8)
            out = np.empty((n_rows, n_cols), dtype=np.float32)
            tbytes = 25 * n_cols
            for r in range(n_rows):
                tptr = raw.ctypes.data + (r >> 5) * tbytes
                optr = out.ctypes.data + r * n_cols * 4
                self._lib.dequant_w6_tile32_row(tptr, int(r & 31), int(n_cols), int(exp_bias), optr)
            return out
        assert self._bin_path is not None
        in_p = self._tmpdir / "in_w6.bin"
        out_p = self._tmpdir / "out_w6.bin"
        in_p.write_bytes(blob)
        if self._mode == "wsl-gcc":
            subprocess.check_call([
                "wsl", _win_to_wsl_path(self._bin_path), "w", str(n_rows), str(n_cols), str(exp_bias),
                _win_to_wsl_path(in_p), _win_to_wsl_path(out_p),
            ])
        else:
            subprocess.check_call([
                str(self._bin_path), "w", str(n_rows), str(n_cols), str(exp_bias), str(in_p), str(out_p),
            ])
        return np.frombuffer(out_p.read_bytes(), dtype="<f4").copy().reshape(n_rows, n_cols)

    def verify_tiles_zero_mismatch(self, words_u32: np.ndarray, code_id: int, label: str = "") -> int:
        c_u8 = self.decode_tiles(words_u32, code_id)
        py_u8 = py_decode_fitq_tiles_u8(words_u32, code_id)
        diff = int(np.max(np.abs(c_u8.astype(np.int32) - py_u8.astype(np.int32))))
        if diff != 0:
            raise AssertionError(f"C11 fitq_ref.h wire mismatch ({label}, code_id={code_id}): max_abs={diff}")
        return diff

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)


# =============================================================================
# 5. Per-Layer `model.fitq` -> `layer_LL.pt` Extractor (v2 Mixed-Code + C11 Gate)
# =============================================================================

def audit_fp16_scales_strict(s_f16: np.ndarray, label: str) -> Dict[str, Any]:
    u = np.asarray(s_f16).view(np.uint16).ravel()
    exp = (u >> np.uint16(10)) & np.uint16(0x1F)
    frac = u & np.uint16(0x3FF)
    nan_c = int(np.sum((exp == 31) & (frac != 0)))
    inf_c = int(np.sum((exp == 31) & (frac == 0)))
    sub_c = int(np.sum((exp == 0) & (frac != 0)))
    zero_c = int(np.sum((exp == 0) & (frac == 0)))
    if nan_c or inf_c:
        raise ValueError(f"{label}: invalid FP16 scales (nan={nan_c}, inf={inf_c})")
    vals = np.abs(u.view(np.float16).astype(np.float32))
    nz = vals[vals > 0.0]
    return {
        "n": int(u.size),
        "nan": nan_c,
        "inf": inf_c,
        "subnormal": sub_c,
        "zero": zero_c,
        "min_nz": float(nz.min()) if nz.size else 0.0,
        "max_abs": float(vals.max()) if vals.size else 0.0,
    }


def extract_layer_records_to_pt(
    layer_id: int,
    expert_records: Dict[int, Dict[str, Dict[str, Any]]],
    out_pt: Path,
    *,
    c11_verifier: Optional[C11FitqWireVerifier] = None,
    c11_sample_experts: int = 8,
    source_meta: Optional[Dict[str, Any]] = None,
    is_mtp: bool = False,
) -> Dict[str, Any]:
    """Convert one layer's 256 FITQ expert records into Harmony v2 `layer_LL.pt` + `.ok`.

    Each `expert_records[e]` contains `"gate_up"` and `"down"` dicts with keys:
      - `code`: `"t2" | "t2p5" | "t3" | "t4"` (or separate `"gate"` + `"up"` records!)
      - `streams`: `uint32[N//16, K//16, W_c]`
      - `s_row`: `float16[N]`
      - `rot_in`: int (`128` or `512`)
      - `rot_out`: int (`1` or `128`)
      - `in_signs`: `uint8[K//8]` (or None if rot_in==1)
      - `out_signs`: `uint8[N//8]` (or None if rot_out==1)
      - `unit`: optional float32 (verified 0-ULP against `fitq_ref.h`)
    """
    import torch  # noqa: WPS433

    n_exp = 256
    if len(expert_records) != n_exp:
        raise ValueError(f"L{layer_id:02d}: expected {n_exp} experts, got {len(expert_records)}")

    gate_list: List[np.ndarray] = []
    up_list: List[np.ndarray] = []
    dn_list: List[np.ndarray] = []
    s_gate = np.empty((n_exp, 512), dtype=np.float16)
    s_up = np.empty((n_exp, 512), dtype=np.float16)
    s_dn = np.empty((n_exp, 2048), dtype=np.float16)

    in_gu_shared: Optional[np.ndarray] = None
    in_gu_per_exp = np.empty((n_exp, 256), dtype=np.uint8)
    in_gu_all_same = True
    in_dn_all = np.empty((n_exp, 64), dtype=np.uint8)
    out_dn_all = np.empty((n_exp, 256), dtype=np.uint8)
    has_out_gu = False
    out_g_all = np.zeros((n_exp, 64), dtype=np.uint8)
    out_u_all = np.zeros((n_exp, 64), dtype=np.uint8)

    rot_in_gu: Optional[int] = None
    rot_in_dn: Optional[int] = None
    rot_out_gu: Optional[int] = None
    rot_out_dn: Optional[int] = None

    proj_counts: Dict[str, Dict[str, int]] = {"gate": {}, "up": {}, "down": {}}
    non_t2_experts: set[int] = set()

    for e in range(n_exp):
        rec_e = expert_records[e]
        dn = rec_e["down"]
        if "gate_up" in rec_e:
            gu = rec_e["gate_up"]
            gu_code = str(gu["code"])
            if gu_code not in CODE_META:
                raise ValueError(f"L{layer_id:02d} e={e} gate_up: unsupported code {gu_code!r}")
            w_c = CODE_META[gu_code]["w_c"]
            st = np.asarray(gu["streams"], dtype="<u4").reshape(64, 128, w_c)
            sr = np.asarray(gu["s_row"], dtype="<f2").reshape(1024)
            g_code = u_code = gu_code
            g_st, u_st = np.ascontiguousarray(st[:32]), np.ascontiguousarray(st[32:])
            g_sr, u_sr = sr[:512], sr[512:]
            r_in_g = int(gu["rot_in"])
            r_out_g = int(gu["rot_out"])
            in_g = gu.get("in_signs")
            out_gu = gu.get("out_signs")
            out_g = out_gu[:64] if out_gu is not None else None
            out_u = out_gu[64:128] if out_gu is not None else None
            if gu.get("unit") is not None:
                got_u32 = float32_bits(float(gu["unit"]))
                exp_u32 = CODE_META[gu_code]["unit_u32"]
                if got_u32 != exp_u32:
                    raise ValueError(f"L{layer_id:02d} e={e} gate_up unit 0x{got_u32:08X} != 0x{exp_u32:08X}")
        else:
            g_rec, u_rec = rec_e["gate"], rec_e["up"]
            g_code, u_code = str(g_rec["code"]), str(u_rec["code"])
            g_st = np.asarray(g_rec["streams"], dtype="<u4").reshape(32, 128, CODE_META[g_code]["w_c"])
            u_st = np.asarray(u_rec["streams"], dtype="<u4").reshape(32, 128, CODE_META[u_code]["w_c"])
            g_sr = np.asarray(g_rec["s_row"], dtype="<f2").reshape(512)
            u_sr = np.asarray(u_rec["s_row"], dtype="<f2").reshape(512)
            r_in_g = int(g_rec["rot_in"])
            r_out_g = int(g_rec["rot_out"])
            in_g = g_rec.get("in_signs")
            out_g = g_rec.get("out_signs")
            out_u = u_rec.get("out_signs")

        d_code = str(dn["code"])
        if d_code not in CODE_META:
            raise ValueError(f"L{layer_id:02d} e={e} down: unsupported code {d_code!r}")
        d_st = np.asarray(dn["streams"], dtype="<u4").reshape(128, 32, CODE_META[d_code]["w_c"])
        d_sr = np.asarray(dn["s_row"], dtype="<f2").reshape(2048)
        r_in_d = int(dn["rot_in"])
        r_out_d = int(dn["rot_out"])
        if dn.get("unit") is not None:
            got_u32 = float32_bits(float(dn["unit"]))
            exp_u32 = CODE_META[d_code]["unit_u32"]
            if got_u32 != exp_u32:
                raise ValueError(f"L{layer_id:02d} e={e} down unit 0x{got_u32:08X} != 0x{exp_u32:08X}")

        # Enforce Hexagon v81 arm17/arm18 rotation ABI!
        if r_in_g not in HARMONY_ALLOWED_ROT_IN or r_in_d not in HARMONY_ALLOWED_ROT_IN:
            raise ValueError(
                f"L{layer_id:02d} e={e}: rot_in=({r_in_g},{r_in_d}) incompatible with Harmony Hexagon v81 "
                f"(allowed {HARMONY_ALLOWED_ROT_IN}; pass --rot-in-max 512!)"
            )
        if r_out_g not in HARMONY_ALLOWED_ROT_OUT or r_out_d not in HARMONY_ALLOWED_ROT_OUT:
            raise ValueError(
                f"L{layer_id:02d} e={e}: rot_out=({r_out_g},{r_out_d}) incompatible with Harmony Hexagon v81 "
                f"(allowed {HARMONY_ALLOWED_ROT_OUT}; pass --rot-out-max 128!)"
            )

        if rot_in_gu is None:
            rot_in_gu, rot_in_dn, rot_out_gu, rot_out_dn = r_in_g, r_in_d, r_out_g, r_out_d
        elif (r_in_g, r_in_d, r_out_g, r_out_d) != (rot_in_gu, rot_in_dn, rot_out_gu, rot_out_dn):
            raise ValueError(f"L{layer_id:02d} e={e}: inconsistent layer rotations")

        in_g_u8 = np.asarray(in_g, dtype=np.uint8).reshape(256)
        in_gu_per_exp[e] = in_g_u8
        if in_gu_shared is None:
            in_gu_shared = in_g_u8.copy()
        elif not np.array_equal(in_gu_shared, in_g_u8):
            in_gu_all_same = False

        in_dn_all[e] = np.asarray(dn["in_signs"], dtype=np.uint8).reshape(64)
        if r_out_d > 1:
            out_dn_all[e] = np.asarray(dn["out_signs"], dtype=np.uint8).reshape(256)
        if r_out_g > 1:
            has_out_gu = True
            out_g_all[e] = np.asarray(out_g, dtype=np.uint8).reshape(64)
            out_u_all[e] = np.asarray(out_u, dtype=np.uint8).reshape(64)

        gate_list.append(g_st)
        up_list.append(u_st)
        dn_list.append(d_st)
        s_gate[e] = g_sr
        s_up[e] = u_sr
        s_dn[e] = d_sr

        for pname, cname in (("gate", g_code), ("up", u_code), ("down", d_code)):
            proj_counts[pname][cname] = proj_counts[pname].get(cname, 0) + 1
            if cname != "t2":
                non_t2_experts.add(e)

    # Verify strictly per-expert out_signs_dn when rot_out_dn > 1 (never broadcast bug!)
    if rot_out_dn and rot_out_dn > 1:
        uniq_out_dn = len({out_dn_all[e].tobytes() for e in range(n_exp)})
        if uniq_out_dn < min(16, n_exp):
            raise ValueError(
                f"L{layer_id:02d}: out_signs_dn has only {uniq_out_dn} unique vectors across 256 experts "
                "(suspected accidental layer-wide broadcast!)"
            )

    # Audit FP16 scales
    aud_g = audit_fp16_scales_strict(s_gate, f"L{layer_id:02d}.gate")
    aud_u = audit_fp16_scales_strict(s_up, f"L{layer_id:02d}.up")
    aud_d = audit_fp16_scales_strict(s_dn, f"L{layer_id:02d}.down")

    # Mandatory C11 fitq_ref.h 0-mismatch wire gate on promoted + sampled experts
    c11_checked_tiles = 0
    if c11_verifier is not None:
        check_set = sorted(non_t2_experts | set(range(min(c11_sample_experts, n_exp))))
        for e in check_set:
            for pname, st_arr in (("gate", gate_list[e]), ("up", up_list[e]), ("down", dn_list[e])):
                cid = CODE_META[WC_TO_CODE[int(st_arr.shape[2])]]["code_id"]
                sample_t = st_arr.reshape(-1, st_arr.shape[2])[:64]
                c11_verifier.verify_tiles_zero_mismatch(sample_t, cid, label=f"L{layer_id:02d}.e{e}.{pname}")
                c11_checked_tiles += int(sample_t.shape[0])

    # Pack into compact v2 schema (base t2 dense arrays + sparse overrides per code for t2p5/t3/t4)
    def _pack_proj(
        mats: List[np.ndarray],
        scales: np.ndarray,
        prefix: str,
        shape_base: Tuple[int, int],
    ) -> Dict[str, Any]:
        base = np.zeros((n_exp, shape_base[0], shape_base[1], 16), dtype=np.uint32)
        by_code: Dict[str, Tuple[List[int], List[np.ndarray], List[np.ndarray]]] = {}
        for e, m in enumerate(mats):
            cname = WC_TO_CODE[int(m.shape[2])]
            if cname == "t2":
                base[e] = m
            else:
                idxs, ws, ss = by_code.setdefault(cname, ([], [], []))
                idxs.append(e)
                ws.append(m)
                ss.append(scales[e])
        out: Dict[str, Any] = {
            f"{prefix}_t2": torch.from_numpy(base.view(np.int32)),
        }
        for cname, (idxs, ws, ss) in by_code.items():
            w_cat = np.ascontiguousarray(np.stack(ws, axis=0), dtype="<u4")
            s_cat = np.ascontiguousarray(np.stack(ss, axis=0), dtype="<f2")
            out[f"{prefix}_{cname}_indices"] = torch.tensor(idxs, dtype=torch.int32)
            out[f"{prefix}_{cname}_words"] = torch.from_numpy(w_cat.view(np.int32))
            out[f"{prefix}_{cname}_scales"] = torch.from_numpy(s_cat)
        return out

    payload: Dict[str, Any] = {}
    payload.update(_pack_proj(gate_list, s_gate, "gate", (32, 128)))
    payload.update(_pack_proj(up_list, s_up, "up", (32, 128)))
    payload.update(_pack_proj(dn_list, s_dn, "dn", (128, 32)))
    payload["s_row_gate"] = torch.from_numpy(np.ascontiguousarray(s_gate))
    payload["s_row_up"] = torch.from_numpy(np.ascontiguousarray(s_up))
    payload["s_row_dn"] = torch.from_numpy(np.ascontiguousarray(s_dn))
    payload["in_signs_gu"] = torch.from_numpy(
        np.ascontiguousarray(in_gu_shared if in_gu_all_same else in_gu_per_exp)
    )
    payload["in_signs_dn"] = torch.from_numpy(np.ascontiguousarray(in_dn_all))
    if rot_out_dn and rot_out_dn > 1:
        payload["out_signs_dn"] = torch.from_numpy(np.ascontiguousarray(out_dn_all))
    if has_out_gu:
        payload["out_signs_gate"] = torch.from_numpy(np.ascontiguousarray(out_g_all))
        payload["out_signs_up"] = torch.from_numpy(np.ascontiguousarray(out_u_all))

    meta_info = {
        "schema": "harmony_v4_fitq_v2",
        "fitq_commit": FITQ_V104_SHA,
        "layer": int(layer_id),
        "is_mtp": bool(is_mtp),
        "rot_in_gu": int(rot_in_gu or 512),
        "rot_in_dn": int(rot_in_dn or 512),
        "rot_out_gu": int(rot_out_gu or 1),
        "rot_out_dn": int(rot_out_dn or 1),
        "post_sv": True,
        "proj_code_counts": proj_counts,
        "c11_checked_tiles": c11_checked_tiles,
        "c11_mode": c11_verifier.mode if c11_verifier else "skipped",
        "scale_audit": {"gate": aud_g, "up": aud_u, "down": aud_d},
    }
    if source_meta:
        meta_info["source"] = source_meta
    payload["meta"] = meta_info

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_pt))
    os.replace(tmp_pt, out_pt)
    sha = sha256_file(out_pt)
    write_ok_sidecar(out_pt, sha)
    meta_info["sha256"] = sha
    meta_info["bytes"] = out_pt.stat().st_size
    return meta_info


def extract_all_layers_from_fitq(
    fitq_model_dir: Path,
    out_layers_dir: Path,
    *,
    fitq_repo_dir: Path,
    fitq_ref_dir: Path,
    layers: Optional[Sequence[int]] = None,
    include_mtp: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Read `model.fitq` via upstream `HxFile` and emit verified atomic `layer_LL.pt` + `.ok`."""
    if str(fitq_repo_dir) not in sys.path:
        sys.path.insert(0, str(fitq_repo_dir))
    from fitq.format.reader import HxFile  # type: ignore[import-not-found]

    out_layers_dir.mkdir(parents=True, exist_ok=True)
    verifier = C11FitqWireVerifier(fitq_ref_dir)
    summary: Dict[str, Any] = {
        "fitq_source": str(fitq_model_dir),
        "c11_mode": verifier.mode,
        "layers": {},
        "total_t4_mats": 0,
        "proj_totals": {"gate": {}, "up": {}, "down": {}},
    }
    try:
        with HxFile(str(fitq_model_dir)) as hx:
            target_layers = list(range(40)) if layers is None else [int(x) for x in layers]
            pfx = "model.language_model.layers"

            def _read_rec(tname: str) -> Dict[str, Any]:
                e = hx.entry(tname)
                if e["kind"] != "packed":
                    raise ValueError(f"{tname}: expected kind='packed', got {e['kind']!r}")
                N, K = int(e["shape"][0]), int(e["shape"][1])
                code = str(e["code"])
                w_c = CODE_META[code]["w_c"]
                streams = hx._raw(tname, "streams").view("<u4").reshape(N // 16, K // 16, w_c)
                s_row = hx._raw(tname, "s_row").view("<f2").reshape(N)
                in_signs = hx._raw(e["sign_in"], "bits") if e.get("sign_in") is not None else None
                out_signs = hx._raw(tname, "out_signs") if int(e["rot_out"]) > 1 else None
                return {
                    "code": code,
                    "streams": streams,
                    "s_row": s_row,
                    "rot_in": int(e["rot_in"]),
                    "rot_out": int(e["rot_out"]),
                    "in_signs": in_signs,
                    "out_signs": out_signs,
                    "unit": float(e["unit"]),
                }

            for l in target_layers:
                out_pt = out_layers_dir / f"layer_{l:02d}.pt"
                if not force:
                    ok, sha = verify_ok_sidecar(out_pt, min_bytes=64 * 1024 * 1024)
                    if ok:
                        print(f"[extract] L{l:02d} verified cached ({sha[:12]}...) — skipping", flush=True)
                        summary["layers"][f"L{l:02d}"] = {"cached": True, "sha256": sha}
                        continue
                recs: Dict[int, Dict[str, Dict[str, Any]]] = {}
                for e_idx in range(256):
                    gu_name = f"{pfx}.{l}.mlp.experts.{e_idx}.gate_up"
                    dn_name = f"{pfx}.{l}.mlp.experts.{e_idx}.down"
                    recs[e_idx] = {"gate_up": _read_rec(gu_name), "down": _read_rec(dn_name)}
                linfo = extract_layer_records_to_pt(
                    l, recs, out_pt, c11_verifier=verifier,
                    source_meta={"model_fitq": str(fitq_model_dir)},
                )
                summary["layers"][f"L{l:02d}"] = linfo
                for pname, cdict in linfo["proj_code_counts"].items():
                    for cname, cnt in cdict.items():
                        summary["proj_totals"][pname][cname] = summary["proj_totals"][pname].get(cname, 0) + cnt
                        if cname == "t4":
                            summary["total_t4_mats"] += cnt
                print(
                    f"[extract] L{l:02d} OK: codes={linfo['proj_code_counts']} "
                    f"c11_tiles={linfo['c11_checked_tiles']} ({verifier.mode}) sha={linfo['sha256'][:12]}...",
                    flush=True,
                )

            # Optional blk.40 MTP experts (mtp.layers.0.mlp.experts.{e}.{gate_up,down})
            if include_mtp and "mtp.layers.0.mlp.experts.0.gate_up" in hx.tensors:
                mtp_pt = out_layers_dir / "layer_40_mtp.pt"
                ok, sha = (False, "") if force else verify_ok_sidecar(mtp_pt, min_bytes=64 * 1024 * 1024)
                if ok:
                    summary["mtp"] = {"cached": True, "sha256": sha}
                else:
                    mrecs: Dict[int, Dict[str, Dict[str, Any]]] = {}
                    for e_idx in range(256):
                        mrecs[e_idx] = {
                            "gate_up": _read_rec(f"mtp.layers.0.mlp.experts.{e_idx}.gate_up"),
                            "down": _read_rec(f"mtp.layers.0.mlp.experts.{e_idx}.down"),
                        }
                    summary["mtp"] = extract_layer_records_to_pt(
                        40, mrecs, mtp_pt, c11_verifier=verifier, is_mtp=True,
                        source_meta={"model_fitq": str(fitq_model_dir)},
                    )
    finally:
        verifier.close()
    return summary


# =============================================================================
# 6. Harmony Sidecar Builders: `W6_G64` `lm_head` + `BF16` `ple_proj`
# =============================================================================

def _hadamard64_np() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(0.125)


def _fwht64_signs_np() -> np.ndarray:
    return np.array(
        [-1.0 if ((Q4_FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
        dtype=np.float32,
    )


def apply_fwht64_signed_np(w_f32: np.ndarray) -> np.ndarray:
    """Apply canonical Harmony FWHT-64 with Q4_FWHT_SIGN_LO along last dim (K % 64 == 0)."""
    orig = w_f32.shape
    k = orig[-1]
    assert k % 64 == 0
    x = w_f32.reshape(-1, k // 64, 64) * _fwht64_signs_np()
    return (x @ _hadamard64_np()).reshape(orig)


def pack_matrix_w6_g64_tile32(q_u8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Bit-exact `Q4_QT_HVX_W6_G64` `Q4_LAYOUT_HVX_TILE32` packer (matches `dsp/q4_dequant_ref.c:345-366`)."""
    n_rows, n_cols = q_u8.shape
    assert n_rows % 32 == 0 and n_cols % 512 == 0, f"W6_G64 TILE32 requires N%32==0, K%512==0 (got {n_rows}x{n_cols})"
    nt = n_rows // 32
    qc4 = (q_u8 & np.uint8(0x0F)).reshape(nt, 32, n_cols // 256, 2, 128)
    lo4 = (qc4[..., 0, :] | (qc4[..., 1, :] << np.uint8(4))).astype(np.uint8).reshape(nt, 16 * n_cols)
    qc2 = ((q_u8 >> np.uint8(4)) & np.uint8(0x03)).reshape(nt, 32, n_cols // 512, 4, 128)
    hi2 = (
        qc2[..., 0, :]
        | (qc2[..., 1, :] << np.uint8(2))
        | (qc2[..., 2, :] << np.uint8(4))
        | (qc2[..., 3, :] << np.uint8(6))
    ).astype(np.uint8).reshape(nt, 8 * n_cols)
    sp = np.ascontiguousarray(scales_u16.reshape(nt, 32, n_cols // 64), dtype="<u2").view(np.uint8).reshape(nt, n_cols)
    return np.concatenate([lo4, hi2, sp], axis=1).tobytes()


def quantize_w6_g64_tile32_np(w_f32: np.ndarray, *, row_chunk: int = 4096) -> Tuple[bytes, Dict[str, Any], np.ndarray]:
    """Quantize [N, K] float32 -> FWHT-64 signed W6_G64 TILE32 bytes + scale audit + dequant reference."""
    n_rows, n_cols = w_f32.shape
    assert n_rows % 32 == 0 and n_cols % 512 == 0
    ng = n_cols // 64
    shift = np.float32(Q4_W6_SHIFT)
    inv_sh = np.float32(1.0 / Q4_W6_SHIFT)
    bias = np.float32(63.0)
    alphas = (1.00, 0.97, 0.94)

    out_chunks: List[bytes] = []
    all_s_u16 = np.empty((n_rows, ng), dtype=np.uint16)
    dq_sample: Optional[np.ndarray] = None

    for r0 in range(0, n_rows, row_chunk):
        r1 = min(r0 + row_chunk, n_rows)
        w_rot = apply_fwht64_signed_np(np.asarray(w_f32[r0:r1], dtype=np.float32))
        w3 = w_rot.reshape(r1 - r0, ng, 64)
        amax = np.max(np.abs(w3), axis=2)  # [nr, ng]
        best_e: Optional[np.ndarray] = None
        best_sh: Optional[np.ndarray] = None
        best_q: Optional[np.ndarray] = None
        best_dq: Optional[np.ndarray] = None
        for a in alphas:
            s_raw = (np.float32(a) * amax / bias) * shift
            if float(np.max(s_raw)) >= FP16_MAX_NORMAL:
                raise OverflowError(f"W6_G64 stored FP16 scale overflow ({float(np.max(s_raw)):.1f} >= 65504)")
            sh = s_raw.astype(np.float16)
            # Zero-subnormal guard: bump tiny nonzero scales below 2^-14 up to min normal
            sh_f = sh.astype(np.float32)
            tiny_nz = (amax > 0.0) & (sh_f < FP16_MIN_NORMAL)
            if np.any(tiny_nz):
                sh = np.where(tiny_nz, np.float16(FP16_MIN_NORMAL), sh)
            s = sh.astype(np.float32) * inv_sh
            nz = s > 0.0
            s_safe = np.where(nz, s, np.float32(1.0))[:, :, None]
            q = np.where(
                nz[:, :, None],
                np.clip(np.rint((w3 / s_safe + bias) * np.float32(0.5)), 0.0, 63.0),
                0.0,
            ).astype(np.uint8)
            dq = np.where(nz[:, :, None], (np.float32(2.0) * q.astype(np.float32) - bias) * s[:, :, None], np.float32(0.0))
            err = np.sum((w3 - dq) ** 2, axis=2)
            if best_e is None:
                best_e, best_sh, best_q, best_dq = err, sh, q, dq
            else:
                m = err < best_e
                best_e = np.where(m, err, best_e)
                best_sh = np.where(m, sh, best_sh)
                best_q = np.where(m[:, :, None], q, best_q)
                best_dq = np.where(m[:, :, None], dq, best_dq)
        assert best_sh is not None and best_q is not None and best_dq is not None
        sh_u16 = best_sh.view(np.uint16)
        all_s_u16[r0:r1] = sh_u16
        out_chunks.append(pack_matrix_w6_g64_tile32(best_q.reshape(r1 - r0, n_cols), sh_u16))
        if r0 == 0:
            dq_sample = best_dq[:32].reshape(32, n_cols).copy()

    blob = b"".join(out_chunks)
    aud = audit_fp16_scales_strict(all_s_u16.view(np.float16), "lm_head.W6_G64")
    if aud["subnormal"] != 0:
        raise ValueError(f"lm_head W6_G64 produced {aud['subnormal']} subnormal scales!")
    assert dq_sample is not None
    return blob, aud, dq_sample


def build_lm_head_w6_sidecar(
    lm_weight_f32: np.ndarray,
    out_q4sc: Path,
    *,
    c11_verifier: Optional[C11FitqWireVerifier] = None,
) -> Dict[str, Any]:
    """Emit `lm_head_w6_g64.q4sc` + `.q4sc.json` (NG-QUANT-03 safe, verified via C11)."""
    n_rows, n_cols = lm_weight_f32.shape
    blob, aud, dq_first32 = quantize_w6_g64_tile32_np(lm_weight_f32)
    if c11_verifier is not None:
        c_first32 = c11_verifier.dequant_w6_tile32(blob[:25 * n_cols], 32, n_cols, Q4_W6_EXP_BIAS)
        max_abs = float(np.max(np.abs(c_first32 - dq_first32)))
        if max_abs != 0.0:
            raise AssertionError(f"W6_G64 TILE32 C11 parity failed: max_abs={max_abs}")
    sha = atomic_write_bytes(out_q4sc, blob)
    meta = {
        "name": "lm_head.weight",
        "tid": Q4_TID_OUTPUT_LM_HEAD,
        "layer": Q4_LAYER_GLOBAL,
        "fmt": "W6_G64",
        "fmt_id": Q4_QT_HVX_W6_G64,
        "layout_mode": Q4_LAYOUT_HVX_TILE32,
        "swizzle_id": Q4_SWZ_HVX_TILE32,
        "fwht_block": 64,
        "fwht_seed": 0x5134524D,  # Q4_FWHT_SEED_CANONICAL ("Q4RM") — MUST match apply_fwht64_signed_np!
        "scale_exp_bias": Q4_W6_EXP_BIAS,
        "flags": Q4_TFLAG_FWHT_SIGNS,
        "mem_hint": Q4_MHINT_LM_HEAD,
        "shape": [int(n_rows), int(n_cols)],
        "offset": 0,
        "nbytes": len(blob),
        "sha256": sha,
        "scale_audit": aud,
    }
    atomic_write_json(Path(str(out_q4sc) + ".json"), meta)
    write_ok_sidecar(out_q4sc, sha)
    return meta


def build_ple_proj_bf16_sidecar(
    ple_key_bf16_u16: np.ndarray,
    ple_val_bf16_u16: np.ndarray,
    out_q4sc: Path,
    *,
    layer_id: int = 1,
) -> List[Dict[str, Any]]:
    """Emit `ple_proj_bf16.q4sc` + `.q4sc.json` (`tid=60` key_proj + `tid=61` value_proj, BF16)."""
    k_u16 = np.ascontiguousarray(ple_key_bf16_u16, dtype="<u2")
    v_u16 = np.ascontiguousarray(ple_val_bf16_u16, dtype="<u2")
    k_bytes = k_u16.tobytes()
    v_bytes = v_u16.tobytes()
    off_k = 0
    off_v = align_up(len(k_bytes), Q4_ALIGN_VEC)
    blob = bytearray(align_up(off_v + len(v_bytes), Q4_ALIGN_VEC))
    blob[off_k:off_k + len(k_bytes)] = k_bytes
    blob[off_v:off_v + len(v_bytes)] = v_bytes
    sha = atomic_write_bytes(out_q4sc, bytes(blob))
    entries = [
        {
            "name": f"model.language_model.layers.{layer_id}.ple.key_proj.weight",
            "tid": Q4_TID_PLE_KEY,
            "layer": int(layer_id),
            "fmt": "BF16",
            "fmt_id": Q4_QT_BF16,
            "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "swizzle_id": Q4_SWZ_NONE,
            "fwht_block": 0,
            "scale_exp_bias": 0,
            "flags": 0,
            "mem_hint": Q4_MHINT_DENSE,
            "shape": [int(k_u16.shape[0]), int(k_u16.shape[1])],
            "offset": off_k,
            "nbytes": len(k_bytes),
            "sha256": hashlib.sha256(k_bytes).hexdigest(),
            "scale_audit": {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0},
        },
        {
            "name": f"model.language_model.layers.{layer_id}.ple.value_proj.weight",
            "tid": Q4_TID_PLE_VALUE,
            "layer": int(layer_id),
            "fmt": "BF16",
            "fmt_id": Q4_QT_BF16,
            "layout_mode": Q4_LAYOUT_ROW_MAJOR,
            "swizzle_id": Q4_SWZ_NONE,
            "fwht_block": 0,
            "scale_exp_bias": 0,
            "flags": 0,
            "mem_hint": Q4_MHINT_DENSE,
            "shape": [int(v_u16.shape[0]), int(v_u16.shape[1])],
            "offset": off_v,
            "nbytes": len(v_bytes),
            "sha256": hashlib.sha256(v_bytes).hexdigest(),
            "scale_audit": {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0},
        },
    ]
    atomic_write_json(Path(str(out_q4sc) + ".json"), entries)
    write_ok_sidecar(out_q4sc, sha)
    return entries


def _load_hf_tensor_bf16_u16(model_ref: str, tensor_name: str, cache_dir: Optional[Path] = None) -> np.ndarray:
    """Stream a single tensor from a local HF dir or Hub repo without loading the whole model."""
    import torch  # noqa: WPS433
    from safetensors import safe_open  # type: ignore[import-not-found]

    p = Path(model_ref)
    if p.is_dir():
        idx_p = p / "model.safetensors.index.json"
        if idx_p.is_file():
            shard_name = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"][tensor_name]
            sf_path = p / shard_name
        else:
            sf_path = p / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        idx_p = Path(hf_hub_download(model_ref, "model.safetensors.index.json", cache_dir=str(cache_dir) if cache_dir else None))
        shard_name = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"][tensor_name]
        sf_path = Path(hf_hub_download(model_ref, shard_name, cache_dir=str(cache_dir) if cache_dir else None))
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        t = f.get_tensor(tensor_name).to(torch.bfloat16).contiguous()
        return t.view(torch.uint16).numpy().copy()


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def export_harmony_sidecars_from_hf(
    model_ref: str,
    sidecar_dir: Path,
    *,
    fitq_ref_dir: Path,
    cache_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build `lm_head_w6_g64.q4sc` + `ple_proj_bf16.q4sc` directly from BF16 HF checkpoint."""
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    lm_path = sidecar_dir / "lm_head_w6_g64.q4sc"
    ple_path = sidecar_dir / "ple_proj_bf16.q4sc"
    out: Dict[str, Any] = {}
    verifier = C11FitqWireVerifier(fitq_ref_dir)
    try:
        ok_lm, _ = (False, "") if force else verify_ok_sidecar(lm_path, min_bytes=300 * 1024 * 1024)
        if ok_lm:
            out["lm_head"] = json.loads(Path(str(lm_path) + ".json").read_text(encoding="utf-8"))
            print(f"[sidecars] lm_head_w6_g64.q4sc cached & verified — skipping", flush=True)
        else:
            print("[sidecars] Quantizing lm_head.weight -> W6_G64 TILE32 (FWHT-64, bias=+7)...", flush=True)
            lm_u16 = _load_hf_tensor_bf16_u16(model_ref, "lm_head.weight", cache_dir=cache_dir)
            out["lm_head"] = build_lm_head_w6_sidecar(_bf16_u16_to_f32(lm_u16), lm_path, c11_verifier=verifier)
            print(f"[sidecars] lm_head_w6_g64.q4sc OK ({out['lm_head']['nbytes'] / 1048576:.2f} MiB)", flush=True)

        ok_ple, _ = (False, "") if force else verify_ok_sidecar(ple_path, min_bytes=32 * 1024 * 1024)
        if ok_ple:
            out["ple_proj"] = json.loads(Path(str(ple_path) + ".json").read_text(encoding="utf-8"))
            print(f"[sidecars] ple_proj_bf16.q4sc cached & verified — skipping", flush=True)
        else:
            print("[sidecars] Exporting layer-1 ple.{key,value}_proj.weight -> BF16...", flush=True)
            k_u16 = _load_hf_tensor_bf16_u16(model_ref, "model.language_model.layers.1.ple.key_proj.weight", cache_dir=cache_dir)
            v_u16 = _load_hf_tensor_bf16_u16(model_ref, "model.language_model.layers.1.ple.value_proj.weight", cache_dir=cache_dir)
            out["ple_proj"] = build_ple_proj_bf16_sidecar(k_u16, v_u16, ple_path, layer_id=1)
            print(f"[sidecars] ple_proj_bf16.q4sc OK (40.00 MiB)", flush=True)
    finally:
        verifier.close()
    return out


# =============================================================================
# 7. Mode `--gate`: 4-Layer Rule #1 Real-Data Gates (A / B / C)
# =============================================================================

def _summarize_fitq_stats(fitq_out_dir: Path) -> Dict[str, Any]:
    sp = fitq_out_dir / "fitq_stats.json"
    if not sp.is_file():
        return {"present": False}
    doc = json.loads(sp.read_text(encoding="utf-8"))
    exp_proxies: List[float] = []
    exp_errs: List[float] = []
    dense_proxies: List[float] = []
    for k, v in (doc.items() if isinstance(doc, dict) else ()):
        if not isinstance(v, dict):
            continue
        p = v.get("proxy")
        if isinstance(p, (int, float)) and math.isfinite(p):
            if v.get("role") == "experts":
                exp_proxies.append(float(p))
            else:
                dense_proxies.append(float(p))
        e = v.get("err")
        if isinstance(e, (int, float)) and math.isfinite(e) and v.get("role") == "experts":
            exp_errs.append(float(e))
    return {
        "present": True,
        "n_expert_mats": len(exp_proxies),
        "mean_expert_proxy": float(np.mean(exp_proxies)) if exp_proxies else None,
        "sum_expert_err": float(np.sum(exp_errs)) if exp_errs else None,
        "mean_dense_proxy": float(np.mean(dense_proxies)) if dense_proxies else None,
    }


def run_gate_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """Run the 30-min 4-layer Rule #1 ceiling gates (A: PR21+26, B: HC, C: t2/t4 vs t2p5/t3)."""
    out_root = Path(args.out_dir).resolve()
    gate_dir = out_root / "gate"
    gate_dir.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable
    layers_str = ",".join(str(x) for x in GATE_LAYERS_DEFAULT)

    fitq_stock = Path(args.fitq_dir).resolve()
    fitq_pr = Path(str(fitq_stock) + "_pr21_26")
    ensure_fitq_repo(fitq_stock, commit=FITQ_V104_SHA, apply_pr21_pr26=False, dry_run=args.dry_run)
    if not args.dry_run:
        verify_fitq_v104_winsorization(fitq_stock)

    # Shared calibration ingest + 2pt-fp32 sensitivity + 4-layer recording capture (run ONCE!)
    calib_dir = out_root / "calib"
    sens_dir = out_root / "sensitivity"
    rec_dir = gate_dir / "capture_4l"
    env_stock = fitq_env(fitq_stock)

    if args.dry_run or not (calib_dir / "manifest.json").is_file():
        run_cmd(
            build_ingest_cmd(py_exe, args.model, calib_dir, rows=args.calib_rows, extra_coverage_rows=args.coverage_rows),
            env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-ingest",
        )
    if args.dry_run or not (sens_dir / "sensitivity.json").is_file():
        run_cmd(
            build_sensitivity_cmd(py_exe, args.model, calib_dir, sens_dir, device=args.device),
            env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-sens",
        )
    if args.dry_run or not (rec_dir / "recording.json").is_file():
        run_cmd(
            build_convert_cmd(
                py_exe, args.model, calib_dir, gate_dir / "rec_dummy_out", gate_dir / "rec_work",
                layers=layers_str, record_to=rec_dir, effort="1x", device=args.device, threads=args.threads,
            ),
            env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-record4l",
        )

    # Build width maps for Gates B & C via automap
    wm_arm18 = gate_dir / "wm_arm18_t2_t4.json"
    wm_arm19 = gate_dir / "wm_arm19_t2_t2p5_t3_t4.json"
    wm_hc_bf16 = gate_dir / "wm_hc_bf16_t2_t4.json"
    tgb_18 = t4_mats_to_fitq_target_gb(args.t4_budget_mats, hc_bf16=False)
    tgb_hc = t4_mats_to_fitq_target_gb(max(0, args.t4_budget_mats - 1204), hc_bf16=True)

    for wm_path, res_path, tgb, ewidths, tag in (
        (wm_arm18, gate_dir / "plan_arm18.json", tgb_18, "t2,t4", "gate-map-arm18"),
        (wm_arm19, gate_dir / "plan_arm19.json", tgb_18, "t2,t2p5,t3,t4", "gate-map-arm19"),
        (wm_hc_bf16, gate_dir / "plan_hc_bf16.json", tgb_hc, "t2,t4", "gate-map-hc-bf16"),
    ):
        if args.dry_run or not wm_path.is_file():
            run_cmd(
                build_plan_map_cmd(py_exe, args.model, sens_dir, wm_path, res_path, target_gb=tgb, expert_widths=ewidths),
                env_extra=env_stock, dry_run=args.dry_run, log_tag=tag,
            )

    # Gate A: Stock v1.0.4 vs v1.0.4 + PR #21 + PR #26 (--moe-router-power 2)
    out_a_stock = gate_dir / "gate_a_stock"
    out_a_pr = gate_dir / "gate_a_pr21_26"
    _, t_a_stock = run_cmd(
        build_convert_cmd(
            py_exe, args.model, calib_dir, out_a_stock, gate_dir / "work_a_stock",
            width_map=wm_arm18, layers=layers_str, round_from=rec_dir,
            effort=args.effort, device=args.device, threads=args.threads,
        ),
        env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-A-stock",
    )
    ensure_fitq_repo(fitq_pr, commit=FITQ_V104_SHA, apply_pr21_pr26=True, dry_run=args.dry_run)
    _, t_a_pr = run_cmd(
        build_convert_cmd(
            py_exe, args.model, calib_dir, out_a_pr, gate_dir / "work_a_pr21_26",
            width_map=wm_arm18, layers=layers_str, round_from=rec_dir,
            effort=args.effort, device=args.device, threads=args.threads, moe_router_power=2.0,
        ),
        env_extra=fitq_env(fitq_pr), dry_run=args.dry_run, log_tag="gate-A-pr21-26",
    )

    # Gate B: HC=Q8 (out_a_stock) vs HC=BF16 (--role-code mixer=exact, -1204 t4 mats)
    out_b_hc = gate_dir / "gate_b_hc_bf16"
    _, t_b_hc = run_cmd(
        build_convert_cmd(
            py_exe, args.model, calib_dir, out_b_hc, gate_dir / "work_b_hc_bf16",
            width_map=wm_hc_bf16, layers=layers_str, round_from=rec_dir,
            hc_bf16=True, effort=args.effort, device=args.device, threads=args.threads,
        ),
        env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-B-hc-bf16",
    )

    # Gate C: {t2,t4} (out_a_stock) vs {t2,t2p5,t3,t4} (arm19) at fixed budget
    out_c_arm19 = gate_dir / "gate_c_arm19"
    _, t_c_arm19 = run_cmd(
        build_convert_cmd(
            py_exe, args.model, calib_dir, out_c_arm19, gate_dir / "work_c_arm19",
            width_map=wm_arm19, layers=layers_str, round_from=rec_dir,
            effort=args.effort, device=args.device, threads=args.threads,
        ),
        env_extra=env_stock, dry_run=args.dry_run, log_tag="gate-C-arm19",
    )

    st_stock = _summarize_fitq_stats(out_a_stock)
    st_pr = _summarize_fitq_stats(out_a_pr)
    st_hc = _summarize_fitq_stats(out_b_hc)
    st_19 = _summarize_fitq_stats(out_c_arm19)

    def _pct_gain(base_v: Optional[float], cand_v: Optional[float]) -> Optional[float]:
        if base_v is None or cand_v is None or base_v <= 0:
            return None
        return round(100.0 * (base_v - cand_v) / base_v, 3)

    gain_a = _pct_gain(st_stock.get("mean_expert_proxy"), st_pr.get("mean_expert_proxy"))
    time_ratio_a = round(t_a_pr / max(t_a_stock, 1e-6), 3) if not args.dry_run else None
    promote_a = bool(
        gain_a is not None and time_ratio_a is not None
        and gain_a >= GATE_A_MIN_GAIN_PCT and time_ratio_a <= GATE_A_MAX_TIME_RATIO
    )
    gain_c = _pct_gain(st_stock.get("mean_expert_proxy"), st_19.get("mean_expert_proxy"))

    report = {
        "mode": "gate",
        "dry_run": bool(args.dry_run),
        "fitq_commit": FITQ_V104_SHA,
        "layers": list(GATE_LAYERS_DEFAULT),
        "gate_a_pr21_pr26": {
            "stock_stats": st_stock,
            "pr21_26_stats": st_pr,
            "stock_sec": round(t_a_stock, 2),
            "pr21_26_sec": round(t_a_pr, 2),
            "time_ratio": time_ratio_a,
            "proxy_gain_pct": gain_a,
            "verdict": "PROMOTE_PR21_26" if promote_a else "KEEP_STOCK_V104",
        },
        "gate_b_hc_budget": {
            "hc_q8_plus_t4_stats": st_stock,
            "hc_bf16_stats": st_hc,
            "hc_bf16_sec": round(t_b_hc, 2),
            "dma_buf_hc_q8": project_harmony_dma_buf_gib(args.t4_budget_mats, hc_bf16=False),
            "dma_buf_hc_bf16": project_harmony_dma_buf_gib(max(0, args.t4_budget_mats - 1204), hc_bf16=True),
        },
        "gate_c_arm18_vs_arm19": {
            "arm18_t2_t4_stats": st_stock,
            "arm19_t2_t2p5_t3_t4_stats": st_19,
            "arm19_sec": round(t_c_arm19, 2),
            "arm19_proxy_gain_pct": gain_c,
            "verdict": "BUILD_ARM19_T2P5_T3" if (gain_c is not None and gain_c >= 5.0) else "ARM18_T2_T4_RECOMMENDED",
        },
    }
    rep_path = gate_dir / "gate_report.json"
    if not args.dry_run:
        atomic_write_json(rep_path, report)
    print(json.dumps(report, indent=2), flush=True)
    return report


# =============================================================================
# 8. Mode `--full`: Resumable 40L (+ blk.40 MTP) + Sidecars + 4K BF16 KLD Eval
# =============================================================================

def build_harmony_merge_command(
    *,
    base_q4rm: Path,
    layers_dir: Path,
    out_q4rm: Path,
    lm_head_q4sc: Path,
    ple_proj_q4sc: Path,
    mtp_pt: Optional[Path] = None,
) -> List[str]:
    argv = [
        "python", "hw_quant/v4/merge_v4_fitq_q4rm.py",
        "--base", str(base_q4rm),
        "--v4-dir", str(layers_dir),
        "--out", str(out_q4rm),
        "--lm-head-sidecar", str(lm_head_q4sc),
        "--ple-proj-bf16", str(ple_proj_q4sc),
        "--profile-label", "V4_fitq_v104_arm18",
    ]
    if mtp_pt is not None:
        argv += ["--mtp-fitq", str(mtp_pt)]
    return argv


def run_full_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """Run resumable 40L (+ optional blk.40 MTP) v1.0.4 quantization + sidecars + KLD eval."""
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable

    proj = project_harmony_dma_buf_gib(args.t4_budget_mats, hc_bf16=args.hc_bf16, lm_head_w6=True, ple_bf16=True)
    if not args.allow_over_budget and proj["total_dma_buf_gib"] > TARGET_DMA_BUF_HI_GIB:
        raise ValueError(
            f"--t4-budget-mats {args.t4_budget_mats} projects dma_buf={proj['total_dma_buf_gib']:.3f} GiB "
            f"> ceiling {TARGET_DMA_BUF_HI_GIB:.2f} GiB (reduce --t4-budget-mats or pass --allow-over-budget)"
        )

    fitq_dir = Path(args.fitq_dir).resolve()
    ensure_fitq_repo(fitq_dir, commit=FITQ_V104_SHA, apply_pr21_pr26=args.use_pr21_26, dry_run=args.dry_run)
    if not args.dry_run:
        winsor_mult = verify_fitq_v104_winsorization(fitq_dir)
        print(f"[full] Verified Morrowmake/fitq v1.0.4 ({FITQ_V104_SHA}), winsor_mult={winsor_mult}x", flush=True)
    env_fitq = fitq_env(fitq_dir)

    calib_dir = out_root / "calib"
    sens_dir = out_root / "sensitivity"
    hout_dir = out_root / "hout"
    fitq_out = out_root / "fitq_model"
    fitq_work = out_root / "fitq_work"
    layers_dir = out_root / "layers_pt"
    sidecar_dir = out_root / "sidecars"
    eval_dir = out_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Single-doc calibration ingest
    if args.dry_run or not (calib_dir / "manifest.json").is_file():
        run_cmd(
            build_ingest_cmd(
                py_exe, args.model, calib_dir,
                rows=args.calib_rows, extra_coverage_rows=args.coverage_rows,
                text_specs=args.text,
            ),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-1-ingest",
        )

    # Stage 2 & 3: 2pt-fp32 sensitivity + automap (or explicit --width-map override)
    if args.width_map:
        wm_path = Path(args.width_map).resolve()
        if not args.dry_run and not wm_path.is_file():
            raise FileNotFoundError(f"--width-map not found: {wm_path}")
    else:
        if args.dry_run or not (sens_dir / "sensitivity.json").is_file():
            run_cmd(
                build_sensitivity_cmd(py_exe, args.model, calib_dir, sens_dir, device=args.device),
                env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-2-sens",
            )
        wm_path = out_root / "auto_width_map.json"
        plan_res = out_root / "plan_map_result.json"
        tgb = t4_mats_to_fitq_target_gb(args.t4_budget_mats, hc_bf16=args.hc_bf16, mtp_keep=(not args.no_mtp))
        if args.dry_run or not wm_path.is_file():
            run_cmd(
                build_plan_map_cmd(
                    py_exe, args.model, sens_dir, wm_path, plan_res,
                    target_gb=tgb, expert_widths=args.expert_widths,
                    mtp_mode="omit" if args.no_mtp else "keep",
                ),
                env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-3-planmap",
            )

    # Stage 4: Two-sided dense H_out (deterministic cuBLAS)
    if args.dry_run or not (hout_dir / "manifest.json").is_file():
        run_cmd(
            build_hout_cmd(
                py_exe, args.model, calib_dir, hout_dir,
                width_map=wm_path, device=args.device, threads=args.threads, rows=args.calib_rows,
            ),
            env_extra=fitq_env(fitq_dir, deterministic=True), dry_run=args.dry_run, log_tag="full-4-hout",
        )

    # Stage 5: Convert with hard-locked --rot-in-max 512 --rot-out-max 128
    model_fitq_file = fitq_out / "model.fitq"
    if args.dry_run or not model_fitq_file.is_file():
        run_cmd(
            build_convert_cmd(
                py_exe, args.model, calib_dir, fitq_out, fitq_work,
                width_map=wm_path, hout_dir=hout_dir,
                hc_bf16=args.hc_bf16, ple_bf16=True,
                lookatmyquant_dense_pins=args.lookatmyquant_dense_pins,
                mtp_mode="omit" if args.no_mtp else "packed4",
                effort=args.effort, device=args.device, threads=args.threads,
                calib_n=args.calib_rows,
                moe_router_power=2.0 if args.use_pr21_26 else None,
                budget_min=args.budget_min,
                low_disk=args.low_disk,
            ),
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-5-convert",
        )
        run_cmd(
            [py_exe, "-m", "fitq.verify", str(fitq_out), "--write-sha256"],
            env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-5b-verify",
        )

    # Stage 6: Extract per-layer atomic `layer_LL.pt` + C11 `fitq_ref.h` 0-mismatch gate
    fitq_ref_dir = Path(args.fitq_ref_dir).resolve()
    extract_info: Dict[str, Any] = {"dry_run": True}
    if not args.dry_run:
        extract_info = extract_all_layers_from_fitq(
            fitq_out, layers_dir, fitq_repo_dir=fitq_dir, fitq_ref_dir=fitq_ref_dir,
            include_mtp=(not args.no_mtp), force=args.force_extract,
        )

    # Stage 7: Export `W6_G64` `lm_head` + `BF16` `ple_proj` sidecars
    sidecars_info: Dict[str, Any] = {"dry_run": True}
    if not args.dry_run:
        sidecars_info = export_harmony_sidecars_from_hf(
            args.model, sidecar_dir, fitq_ref_dir=fitq_ref_dir,
            cache_dir=out_root / "hf_cache", force=args.force_sidecars,
        )

    # Stage 8: Automatic 4,096-tok BF16 KLD eval (`fitq eval`)
    eval_masked_json = eval_dir / "eval_kld_4k_masked.json"
    eval_all_json = eval_dir / "eval_kld_4k_all.json"
    if not args.skip_eval:
        if args.dry_run or not eval_masked_json.is_file():
            run_cmd(
                build_eval_cmd(
                    py_exe, args.model, fitq_out, eval_masked_json,
                    rows=args.eval_rows, seq_len=args.eval_seq_len, kl_mask="auto",
                    activation="a8", dtype="bf16", device=args.device,
                ),
                env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-8-eval-masked",
            )
        if args.eval_also_unmasked and (args.dry_run or not eval_all_json.is_file()):
            run_cmd(
                build_eval_cmd(
                    py_exe, args.model, fitq_out, eval_all_json,
                    rows=args.eval_rows, seq_len=args.eval_seq_len, kl_mask="off",
                    activation="a8", dtype="bf16", device=args.device,
                ),
                env_extra=env_fitq, dry_run=args.dry_run, log_tag="full-8b-eval-all",
            )

    base_q4rm = Path(args.base_q4rm) if args.base_q4rm else Path("hw_quant/out_v2/qwen4_rm11_A_iq_v2.q4rm")
    out_q4rm = out_root / "qwen4_rm11_v4_fitq_v104.q4rm"
    mtp_pt = (layers_dir / "layer_40_mtp.pt") if (not args.no_mtp) else None
    merge_cmd = build_harmony_merge_command(
        base_q4rm=base_q4rm, layers_dir=layers_dir, out_q4rm=out_q4rm,
        lm_head_q4sc=sidecar_dir / "lm_head_w6_g64.q4sc",
        ple_proj_q4sc=sidecar_dir / "ple_proj_bf16.q4sc",
        mtp_pt=mtp_pt,
    )

    summary = {
        "mode": "full",
        "dry_run": bool(args.dry_run),
        "fitq_commit": FITQ_V104_SHA,
        "use_pr21_26": bool(args.use_pr21_26),
        "expert_widths": args.expert_widths,
        "t4_budget_mats": int(args.t4_budget_mats),
        "hc_bf16": bool(args.hc_bf16),
        "harmony_dma_buf_projection": proj,
        "extract": extract_info,
        "sidecars": sidecars_info,
        "eval_masked_json": str(eval_masked_json),
        "merge_command": " ".join(merge_cmd),
    }
    if not args.dry_run:
        atomic_write_json(out_root / "v4_v104_summary.json", summary)
    print("\n=== Ready-to-run Harmony V4 .q4rm Merge Command ===")
    print("  " + " ".join(merge_cmd), flush=True)
    return summary


# =============================================================================
# 9. Zero-GPU / Zero-Network Local Self-Test (End-to-End w/ C11 & Merge)
# =============================================================================

def run_selftest() -> None:
    print("=== colab_v4_v104_driver.py end-to-end local self-test ===")
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import merge_v4_fitq_q4rm as mv4  # noqa: WPS433

    # 1. Verify CLI command builders enforce all critical v1.0.4 + Hexagon v81 invariants
    td = Path(tempfile.mkdtemp(prefix="v4_v104_driver_st_"))
    try:
        ing = build_ingest_cmd("python", "Qwen/Qwen4-35B-A3B", td / "calib")
        assert "--json-config" in ing and '"pack_mode": "single-doc"' in ing[-1] and '"no_stitch": true' in ing[-1]

        sens = build_sensitivity_cmd("python", "Qwen/Qwen4-35B-A3B", td / "calib", td / "sens")
        assert "--sensitivity-mode" in sens and "2pt-fp32" in sens and "--route-rows" in sens

        pm = build_plan_map_cmd("python", "Qwen/Qwen4-35B-A3B", td / "sens", td / "wm.json", td / "res.json", target_gb=52.0)
        assert "fitq.plan" in pm and "experts=2,4" in pm and "--allow-lowbit" in pm and "--write-map" in pm

        conv = build_convert_cmd(
            "python", "Qwen/Qwen4-35B-A3B", td / "calib", td / "out", td / "work",
            width_map=td / "wm.json", hout_dir=td / "hout",
            hc_bf16=True, moe_router_power=2.0,
        )
        assert conv[conv.index("--rot-in-max") + 1] == "512"
        assert conv[conv.index("--rot-out-max") + 1] == "128"
        assert "--allow-lowbit" in conv and "--allow-split-groups" in conv
        assert "--format" in conv and conv[conv.index("--format") + 1] == "1.0"
        assert "mixer=exact" in conv and "ple_proj=exact" in conv
        assert conv[conv.index("--moe-router-power") + 1] == "2"

        ev = build_eval_cmd("python", "Qwen/Qwen4-35B-A3B", td / "out", td / "eval.json")
        assert ev[ev.index("--activation") + 1] == "a8" and ev[ev.index("--kl-mask") + 1] == "auto"

        p1536 = project_harmony_dma_buf_gib(1536, hc_bf16=False, lm_head_w6=True, ple_bf16=True)
        assert TARGET_DMA_BUF_LO_GIB <= p1536["total_dma_buf_gib"] <= TARGET_DMA_BUF_HI_GIB, p1536
        print(f"  [PASS] v1.0.4 CLI builders & dma_buf table OK (1536 t4 mats -> {p1536['total_dma_buf_gib']:.3f} GiB)")

        # 2. C11 fitq_ref.h wire check across all 4 FITQ codes (t2/t2p5/t3/t4) + W6_G64 TILE32
        rng = np.random.default_rng(20261213)
        verifier = C11FitqWireVerifier(here)
        try:
            for cname, meta in CODE_META.items():
                w_rand = rng.integers(0, 1 << 32, size=(16, meta["w_c"]), dtype=np.uint32)
                diff = verifier.verify_tiles_zero_mismatch(w_rand, meta["code_id"], label=f"st_{cname}")
                assert diff == 0
            print(f"  [PASS] C11 fitq_ref.h 0-mismatch wire check across t2/t2p5/t3/t4 ({verifier.mode})")

            # 3. Synthetic W6_G64 lm_head + BF16 ple_proj sidecars (C11 dequant parity == 0.0!)
            lm_w = rng.normal(0.0, 0.04, size=(256, 2048)).astype(np.float32)
            lm_q4sc = td / "lm_head_w6_g64.q4sc"
            lm_meta = build_lm_head_w6_sidecar(lm_w, lm_q4sc, c11_verifier=verifier)
            assert lm_meta["fmt_id"] == Q4_QT_HVX_W6_G64 and lm_meta["nbytes"] == (256 // 32) * 25 * 2048

            ple_k = rng.integers(0x3C00, 0x3F80, size=(64, 512), dtype=np.uint16)
            ple_v = rng.integers(0x3C00, 0x3F80, size=(32, 512), dtype=np.uint16)
            ple_q4sc = td / "ple_proj_bf16.q4sc"
            ple_entries = build_ple_proj_bf16_sidecar(ple_k, ple_v, ple_q4sc, layer_id=1)
            assert len(ple_entries) == 2 and ple_entries[0]["tid"] == Q4_TID_PLE_KEY and ple_entries[1]["tid"] == Q4_TID_PLE_VALUE
            print("  [PASS] W6_G64 TILE32 lm_head (C11 max_abs=0.0) + BF16 ple_proj sidecars OK")

            # 4. Synthetic 256-expert mixed layer (t2/t4 arm18, rot_in=512, rot_out_gu=128, rot_out_dn=128)
            shared_in_gu = rng.integers(0, 256, size=(256,), dtype=np.uint8)
            t2_gu_base = rng.integers(0, 1 << 32, size=(64, 128, 16), dtype=np.uint32)
            t2_dn_base = rng.integers(0, 1 << 32, size=(128, 32, 16), dtype=np.uint32)
            t4_gu_promo = rng.integers(0, 1 << 32, size=(64, 128, 32), dtype=np.uint32)
            t4_dn_promo = rng.integers(0, 1 << 32, size=(128, 32, 32), dtype=np.uint32)
            recs: Dict[int, Dict[str, Dict[str, Any]]] = {}
            for e in range(256):
                gu_is_t4 = e in (5, 19)
                dn_is_t4 = e in (19, 42, 99)
                recs[e] = {
                    "gate_up": {
                        "code": "t4" if gu_is_t4 else "t2",
                        "streams": t4_gu_promo if gu_is_t4 else t2_gu_base,
                        "s_row": rng.uniform(0.01, 0.08, size=(1024,)).astype(np.float16),
                        "rot_in": 512,
                        "rot_out": 128,
                        "in_signs": shared_in_gu,
                        "out_signs": rng.integers(0, 256, size=(128,), dtype=np.uint8),
                        "unit": CODE_META["t4" if gu_is_t4 else "t2"]["unit_f32"],
                    },
                    "down": {
                        "code": "t4" if dn_is_t4 else "t2",
                        "streams": t4_dn_promo if dn_is_t4 else t2_dn_base,
                        "s_row": rng.uniform(0.01, 0.08, size=(2048,)).astype(np.float16),
                        "rot_in": 512,
                        "rot_out": 128,
                        "in_signs": rng.integers(0, 256, size=(64,), dtype=np.uint8),
                        "out_signs": rng.integers(0, 256, size=(256,), dtype=np.uint8),
                        "unit": CODE_META["t4" if dn_is_t4 else "t2"]["unit_f32"],
                    },
                }
            layers_dir = td / "layers_pt"
            l0_pt = layers_dir / "layer_00.pt"
            l0_info = extract_layer_records_to_pt(0, recs, l0_pt, c11_verifier=verifier, c11_sample_experts=4)
            assert l0_info["proj_code_counts"]["gate"] == {"t2": 254, "t4": 2}
            assert l0_info["proj_code_counts"]["up"] == {"t2": 254, "t4": 2}
            assert l0_info["proj_code_counts"]["down"] == {"t2": 253, "t4": 3}

            # Verify atomic .ok resume check & tamper detection
            ok_valid, sha0 = verify_ok_sidecar(l0_pt)
            assert ok_valid and sha0 == l0_info["sha256"]
            ok_path = Path(str(l0_pt) + ".ok")
            orig_ok = ok_path.read_text(encoding="utf-8")
            ok_path.write_text("0" * 64 + "  layer_00.pt\n", encoding="utf-8")
            assert not verify_ok_sidecar(l0_pt)[0]
            ok_path.write_text(orig_ok, encoding="utf-8")
            print(f"  [PASS] layer_00.pt v2 extraction + C11 gate ({l0_info['c11_checked_tiles']} tiles) + .ok tamper check OK")

            # 5. End-to-end splice into synthetic base .q4rm via merge_v4_fitq_q4rm.py!
            base_q4rm = td / "base.q4rm"
            out_q4rm = td / "out_v4.q4rm"
            tdir_off = 4096
            dense_off = 8192
            t_dense = bytearray(128 * 3)
            # tid=2 lm_head, tid=60 ple_key (L1), tid=61 ple_value (L1)
            for idx, (tid, lyr, fo, nb, d0, d1) in enumerate((
                (Q4_TID_OUTPUT_LM_HEAD, Q4_LAYER_GLOBAL, 12288, 65536, 256, 2048),
                (Q4_TID_PLE_KEY, 1, dense_off, 4096, 64, 512),
                (Q4_TID_PLE_VALUE, 1, dense_off + 4096, 2048, 32, 512),
            )):
                struct.pack_into(
                    mv4._TDESC_FMT, t_dense, idx * 128,
                    fo, nb, d0, d1, 1, 1,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0,
                    tid, lyr, 42, 64, 5, 5, 1 if tid == 2 else 0, 0, 0, 7, *([0] * 15),
                )
            lm_off = 12288
            emb_off = 12288 + 65536
            exp_off = emb_off + 4096
            edir_off = 4096 + 4096
            # Re-lay compact valid synthetic base .q4rm
            tdir_off = 4096
            edir_off = 8192
            dense_off = 8192 + 256 * 128  # 40960
            lm_off = dense_off + 8192     # 49152
            emb_off = lm_off + 65536      # 114688
            exp_off = emb_off + 4096      # 118784
            # Update offsets in t_dense
            struct.pack_into("<Q", t_dense, 0 * 128, lm_off)
            struct.pack_into("<Q", t_dense, 1 * 128, dense_off)
            struct.pack_into("<Q", t_dense, 2 * 128, dense_off + 4096)
            eraw = bytearray(256 * 128)
            for e in range(256):
                struct.pack_into("<f", eraw, e * 128 + 120, float(256 - e) / 33000.0)
            hdr = bytearray(4096)
            struct.pack_into("<IIIIQII", hdr, 0, mv4.Q4_MAGIC_RM, 0x00010000, 4096, 0, exp_off + 4096, 1, 0)
            struct.pack_into("<II", hdr, 32, 1, 0)  # n_layers=1, n_mtp=0
            struct.pack_into("<I", hdr, 76, 256)
            struct.pack_into("<I", hdr, 148, 3)
            struct.pack_into("<I", hdr, 152, 256)
            segs = [tdir_off, 3, edir_off, 256, 0, 0, dense_off, 8192, lm_off, 65536, emb_off, 4096, exp_off, 4096, 0, 0]
            struct.pack_into("<16Q", hdr, 192, *segs)
            mv4.recompute_header_crc32(hdr)
            with open(base_q4rm, "wb") as fb:
                fb.write(hdr)
                fb.write(t_dense + b"\x00" * (4096 - len(t_dense)))
                fb.write(eraw)
                fb.write(b"\x11" * 8192)
                fb.write(b"\x22" * 65536)
                fb.write(b"\x33" * 4096)
                fb.write(b"\x44" * 4096)

            rep = mv4.merge_v4(
                base_q4rm, layers_dir, out_q4rm,
                lm_head_sidecar=lm_q4sc, ple_bf16_sidecar=ple_q4sc,
                profile_label="V4_v104_selftest", compute_crc=True,
            )
            ver = mv4.stream_verify_v4_q4rm(out_q4rm, sample_crc=True)
            assert ver["passed"] and ver["arm18_hvx_native_only"], ver
            assert ver["size_hist_kib"] == {"776": 252, "1032": 2, "1288": 1, "1544": 1}, ver["size_hist_kib"]
            assert rep["t4_total_mats"] == 7, rep
            print(
                f"  [PASS] End-to-end merge_v4 + stream_verify PASS! "
                f"slabs={ver['size_hist_kib']} KiB, arm18_native={ver['arm18_hvx_native_only']}, "
                f"FTQ1_checked={ver['ftq1_headers_checked']}"
            )
        finally:
            verifier.close()
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("[PASS] colab_v4_v104_driver.py SELFTEST PASS!")


# =============================================================================
# 10. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resumable Morrowmake/fitq v1.0.4 quantization driver for Harmony V4 (Qwen4-35B-A3B SM8850)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run zero-GPU / zero-network end-to-end local self-test")
    p.add_argument("--mode", choices=("gate", "gate-d", "full"), default="gate",
                   help="Execution mode: gate (Gates A/B/C), gate-d (Gate D 8-octile RCO vs 2pt-fp32), or full (40L)")
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="HF repo ID or local BF16 checkpoint directory")
    p.add_argument("--out-dir", default="/content/v4_v104", help="Persistent output / checkpoint directory")
    p.add_argument("--fitq-dir", default="/tmp/fitq_v104", help="Directory for pinned Morrowmake/fitq v1.0.4 checkout")
    p.add_argument("--fitq-ref-dir", default=str(Path(__file__).resolve().parent), help="Directory containing fitq_ref.h")
    p.add_argument("--base-q4rm", default=None, help="Base Harmony .q4rm path for final merge command hint")
    p.add_argument("--text", action="append", default=None, help="Optional custom calibration text spec (repeatable; default bundled 7-domain)")
    p.add_argument("--calib-rows", type=int, default=128, help="Base single-doc calibration rows (default: 128)")
    p.add_argument("--coverage-rows", type=int, default=1024, help="Extra MoE coverage rows (default: 1024)")
    p.add_argument("--expert-widths", default="t2,t4", help="Allowed expert widths for automap (default: t2,t4 for arm18)")
    p.add_argument("--t4-budget-mats", type=int, default=1536, help="Target promoted t4 expert matrices (1024..2048 -> 9.94..10.19 GiB dma_buf)")
    p.add_argument("--width-map", default=None, help="Optional explicit qf-widthmap/1 JSON override (e.g., 8-octile RCO width map)")
    p.add_argument("--hc-bf16", action="store_true", help="Pin Hyper-Connections mixer to exact BF16 (only if Gate B recommends)")
    p.add_argument("--lookatmyquant-dense-pins", action="store_true",
                   help="Apply LookAtMyQuant v4 dense pins (BF16 indexer/ple_proj, Q8 mixer & shared_expert)")
    p.add_argument("--rco-steps", type=int, default=240, help="Gate D RCO optimization steps (default: 240)")
    p.add_argument("--rco-full-40l", action="store_true", help="Gate D: run full 40L RCO instead of 4-layer ceiling gate")
    p.add_argument("--use-pr21-26", action="store_true", help="Use isolated PR #21 + PR #26 (--moe-router-power 2) tree (only if Gate A passes)")
    p.add_argument("--no-mtp", action="store_true", help="Omit blk.40 MTP from fitq conversion and extraction")
    p.add_argument("--effort", default="2x", help="FITQ search effort (default: 2x)")
    p.add_argument("--device", default="cuda", help="PyTorch execution device (default: cuda)")
    p.add_argument("--threads", type=int, default=8, help="CPU worker threads (default: 8)")
    p.add_argument("--budget-min", type=float, default=None, help="Optional fitq.convert.driver resumable wall-time budget (minutes)")
    p.add_argument("--low-disk", action="store_true", help="Pass --low-disk to fitq.convert.driver (spill streams in /dev/shm)")
    p.add_argument("--eval-rows", type=int, default=2, help="fitq eval rows (default: 2 x 2048 = 4,096 tok)")
    p.add_argument("--eval-seq-len", type=int, default=2048, help="fitq eval sequence length (default: 2048)")
    p.add_argument("--eval-also-unmasked", action="store_true", help="Also run unmasked (--kl-mask off) 4K KLD eval")
    p.add_argument("--skip-eval", action="store_true", help="Skip automatic fitq eval stage")
    p.add_argument("--force-extract", action="store_true", help="Re-extract layer_LL.pt even if .ok checksum matches")
    p.add_argument("--force-sidecars", action="store_true", help="Rebuild W6_G64 lm_head & BF16 ple_proj sidecars")
    p.add_argument("--allow-over-budget", action="store_true", help="Allow projected dma_buf > 10.19 GiB")
    p.add_argument("--dry-run", action="store_true", help="Print exact stage plan & commands without running")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return
    if args.mode == "gate":
        run_gate_mode(args)
    elif args.mode == "gate-d":
        here = Path(__file__).resolve().parent
        if str(here) not in sys.path:
            sys.path.insert(0, str(here))
        import rco_fitq_gate  # noqa: WPS433
        rco_argv = [
            "--model", str(args.model),
            "--out-dir", str(Path(args.out_dir) / "gate_d"),
            "--fitq-dir", str(args.fitq_dir),
            "--t4-budget-mats", str(args.t4_budget_mats),
            "--rco-steps", str(args.rco_steps),
            "--device", str(args.device),
            "--threads", str(args.threads),
        ]
        if args.rco_full_40l:
            rco_argv.append("--full-40l")
        if args.lookatmyquant_dense_pins:
            rco_argv.append("--lookatmyquant-dense-pins")
        if args.dry_run:
            rco_argv.append("--dry-run")
        rco_fitq_gate.main(rco_argv)
    else:
        run_full_mode(args)


if __name__ == "__main__":
    main()
