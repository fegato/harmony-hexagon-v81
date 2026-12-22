#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/soup_dflash2_checkpoints.py
===============================================

Standalone 2-Arm (or N-Arm) Checkpoint Model Souping CLI for `Harmony V6-B` `DFlash2`
Draft Checkpoints (`best_wise_ft_hf/` arms -> souped HF safetensors + `.q4d` `W4Q8` export).

Example:
  python3 hw_quant/dflash2_v5/soup_dflash2_checkpoints.py \\
      --arms /content/v6b/arm_seed1/best_wise_ft_hf /content/v6b/arm_seed2/best_wise_ft_hf \\
      --weights 0.5,0.5 \\
      --out-dir /content/v6b/dflash2_soup_hf \\
      --export-q4d /content/v6b/dflash2_harmony_v6b_ac_swift_w4q8.q4d
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import dflash2_v6b_align as v6a  # noqa: E402


def _parse_weights(spec: Optional[str]) -> Optional[List[float]]:
    if not spec:
        return None
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Empty weights list: {spec!r}")
    return vals


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="2-Arm / N-Arm Checkpoint Model Souping & W4Q8 .q4d Export Utility for Harmony V6-B DFlash2."
    )
    ap.add_argument("--arms", nargs="+", type=Path, default=None, help="2+ DFlash2 checkpoint dirs or model.safetensors paths")
    ap.add_argument("--weights", type=str, default=None, help="Comma-separated global soup weights (default: uniform 1/N)")
    ap.add_argument("--weights-bb", type=str, default=None, help="Optional attn/MLP backbone group soup weights")
    ap.add_argument("--weights-fc", type=str, default=None, help="Optional fc/hidden_norm group soup weights")
    ap.add_argument("--weights-sel", type=str, default=None, help="Optional CandidateSelector group soup weights")
    ap.add_argument("--out-dir", type=Path, default=Path("dflash2_soup_out"), help="Output directory for souped HF checkpoint")
    ap.add_argument("--out-dtype", choices=("bf16", "fp32", "fp16"), default="bf16", help="Saved safetensors dtype")
    ap.add_argument("--export-q4d", type=Path, default=None, help="Optional W4Q8 .q4d output path")
    ap.add_argument("--fwht-signs", dest="fwht_signs", action="store_true", default=True)
    ap.add_argument("--no-fwht-signs", dest="fwht_signs", action="store_false")
    ap.add_argument("--no-verify-readback", dest="verify_readback", action="store_false", default=True)
    ap.add_argument("--device", type=str, default="cpu", help="Device for optional .q4d quantization (cpu/cuda)")
    ap.add_argument("--dry-run", action="store_true", help="Print soup configuration plan without loading checkpoints")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "arms": [str(p) for p in (args.arms or [])],
            "weights": _parse_weights(args.weights),
            "out_dir": str(args.out_dir),
            "out_dtype": args.out_dtype,
            "export_q4d": str(args.export_q4d) if args.export_q4d else None,
            "fwht_signs": bool(args.fwht_signs),
            "verify_readback": bool(args.verify_readback),
        }
        print(json.dumps(plan, indent=2))
        return 0

    if not args.arms or len(args.arms) < 2:
        ap.error("--arms requires at least 2 checkpoint paths (unless --dry-run is passed)")

    dt_map = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}
    grp_w: Dict[str, List[float]] = {}
    for gname, raw in (("attn_mlp", args.weights_bb), ("fc", args.weights_fc), ("selector", args.weights_sel)):
        pw = _parse_weights(raw)
        if pw is not None:
            grp_w[gname] = pw

    rep = v6a.soup_dflash2_checkpoints(
        args.arms,
        args.out_dir,
        weights=_parse_weights(args.weights),
        group_weights=grp_w if grp_w else None,
        out_dtype=dt_map[args.out_dtype],
        export_q4d_path=args.export_q4d,
        use_fwht_signs=args.fwht_signs,
        verify_readback=args.verify_readback,
        device=torch.device(args.device),
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
