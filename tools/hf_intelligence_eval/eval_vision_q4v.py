#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_vision_q4v.py — Side-by-side 27L Vision ViT fidelity benchmark comparing
upstream `Qwen/Qwen4-35B-A3B` (`model.visual.*` BF16->FP32) against shipped
`qwen4_vision_q8.q4v` (`Q8_0`) across real RGB images.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pack_vision as pv  # noqa: E402


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - approx.astype(np.float64)) ** 2))
    if err <= 0.0:
        return 120.0
    return 10.0 * math.log10(sig / err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, help="Local directory of upstream Qwen/Qwen4-35B-A3B")
    ap.add_argument("--q4v", required=True, help="Path to shipped qwen4_vision_q8.q4v")
    ap.add_argument("--image-dir", required=True, help="Directory of test PNG/JPG images")
    ap.add_argument("--fitq-repo", default=None, help="Optional path to pinned fitq checkout")
    ap.add_argument(
        "--merger-act",
        choices=["erf", "tanh"],
        default="erf",
        help="Merger GELU activation (default: erf, matching C11 dsp/vision_vit.c default)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.fitq_repo:
        sys.path.insert(0, args.fitq_repo)
    from fitq.convert.ckpt import Checkpoint

    t0 = time.time()
    ck = Checkpoint(args.hf_dir)
    slot_to_name = {}
    for n, (tid, _) in pv.FRONT_TIDS.items():
        slot_to_name[(tid, pv.Q4_VIS_LAYER_GLOBAL)] = n
    for n, (tid, _) in pv.MERGER_TIDS.items():
        slot_to_name[(tid, pv.Q4_VIS_LAYER_GLOBAL)] = n
    for lid in range(pv.Q4_VIS_DEPTH):
        for suf, (tid, _) in pv.BLOCK_SUFFIX_TIDS.items():
            slot_to_name[(tid, lid)] = f"model.visual.blocks.{lid}.{suf}"

    ref_tensors = {slot: ck.get(name).float().numpy() for slot, name in slot_to_name.items()}
    img_dir = Path(args.image_dir)
    paths = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))
    images = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        images.append((f"{p.name}_224x224", np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.uint8)))
    for p in paths[:2]:
        im = Image.open(p).convert("RGB")
        images.append((f"{p.name}_384x256", np.asarray(im.resize((384, 256), Image.Resampling.BICUBIC), dtype=np.uint8)))

    per_img = []
    q4v_p = Path(args.q4v)
    with pv.Q4VReader(q4v_p) as qr:
        q_cache = {}

        def q_load(tid: int, lid: int) -> np.ndarray:
            k = (tid, lid)
            if k not in q_cache:
                q_cache[k] = qr.load_f32(tid, lid)
            return q_cache[k]

        for name, rgb in images:
            emb_ref, _ = pv.run_vit_forward(rgb, lambda t, l: ref_tensors[(t, l)], merger_act=args.merger_act, capture_inter=False)
            emb_q8, _ = pv.run_vit_forward(rgb, q_load, merger_act=args.merger_act, capture_inter=False)
            flat_cos = float(pv.cosine_sim(emb_ref, emb_q8))
            min_tok_cos = min(float(pv.cosine_sim(emb_ref[i], emb_q8[i])) for i in range(emb_ref.shape[0]))
            per_img.append({
                "image": name,
                "shape_hw": [int(rgb.shape[0]), int(rgb.shape[1])],
                "n_vis_tokens": int(emb_ref.shape[0]),
                "flat_cosine": round(flat_cos, 7),
                "min_token_cosine": round(min_tok_cos, 7),
                "sqnr_db": round(sqnr_db(emb_ref, emb_q8), 3),
                "mean_abs_err": round(float(np.mean(np.abs(emb_ref - emb_q8))), 6),
                "max_abs_err": round(float(np.max(np.abs(emb_ref - emb_q8))), 5),
            })

    summary = {
        "n_images": len(per_img),
        "mean_flat_cosine": round(float(np.mean([r["flat_cosine"] for r in per_img])), 7),
        "min_flat_cosine": round(float(np.min([r["flat_cosine"] for r in per_img])), 7),
        "min_token_cosine": round(float(np.min([r["min_token_cosine"] for r in per_img])), 7),
        "mean_sqnr_db": round(float(np.mean([r["sqnr_db"] for r in per_img])), 3),
        "mean_abs_err": round(float(np.mean([r["mean_abs_err"] for r in per_img])), 6),
        "max_abs_err": round(float(np.max([r["max_abs_err"] for r in per_img])), 5),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report = {
        "track": "E2_vision_vit_27L",
        "eval_backend": "python_numpy_dequantized_q4v",
        "merger_act": args.merger_act,
        "upstream_model": "Qwen/Qwen4-35B-A3B model.visual.* (27L ViT, BF16->FP32)",
        "harmony_pack": q4v_p.name,
        "harmony_pack_bytes": q4v_p.stat().st_size,
        "summary": summary,
        "per_image": per_img,
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
