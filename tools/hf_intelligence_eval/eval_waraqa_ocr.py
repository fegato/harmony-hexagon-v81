#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_waraqa_ocr.py — Apples-to-apples Arabic OCR benchmark comparing upstream
`Manny8777/waraqa-turath-h96` (`waraqa-turath-h96-fp32.onnx`) against shipped
`waraqa_turath_h96_q8.q4ocr` via bare-metal C11 `q4-ocr-cpu` on real multi-line
Arabic pages from `ahmedheakl/arocrbench_arabicocr`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import jiwer
import numpy as np
import onnxruntime as ort
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "hw_quant" / "ocr"))

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def norm_ar_base(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").strip()
    s = AR_DIACRITICS.sub("", s)
    s = re.sub(r"[إأآا]", "ا", s)
    s = s.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", s).strip()


def norm_strict(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "").strip())


def load_q4ocr_alphabet(pack_path: str) -> list[str]:
    import pack_waraqa_q4ocr as pw

    data = Path(pack_path).read_bytes()
    hdr = struct.unpack_from(pw.HEADER_FMT, data, 0)
    alpha_off, alpha_bytes, alpha_cnt = int(hdr[28]), int(hdr[29]), int(hdr[30])
    blob = data[alpha_off : alpha_off + alpha_bytes]
    offs = struct.unpack_from(f"<{alpha_cnt + 1}I", blob, 0)
    str_base = (alpha_cnt + 1) * 4
    return [blob[str_base + offs[i] : str_base + offs[i + 1]].decode("utf-8") for i in range(alpha_cnt)]


def preprocess_line_waraqa_h96(img: Image.Image, line_height: int = 96, max_width: int = 3072, pad_right: int = 16):
    gray = img.convert("L")
    w0, h0 = gray.size
    if h0 <= 0 or w0 <= 0:
        return None
    scaled_w = max(8, min(max_width - pad_right, int(round(w0 * (line_height / float(h0))))))
    arr = np.asarray(gray.resize((scaled_w, line_height), Image.Resampling.BILINEAR), dtype=np.float32)
    p1, p99 = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    if p99 - p1 > 10.0:
        arr = np.clip((arr - p1) * (255.0 / (p99 - p1)), 0.0, 255.0)
    ink = 1.0 - (arr / 255.0)
    w_pad = min(max_width, max(16, ((scaled_w + pad_right + 3) // 4) * 4))
    buf = np.zeros((1, 1, line_height, w_pad), dtype=np.float32)
    buf[0, 0, :, : min(scaled_w, w_pad)] = ink[:, : min(scaled_w, w_pad)]
    return buf, scaled_w, max(1, (scaled_w + 3) // 4)


def ctc_greedy_visual_to_logical(logits: np.ndarray, alphabet: list[str]) -> str:
    ids = np.argmax(logits, axis=-1).tolist()
    chars, prev = [], 0
    for k in ids:
        if k != 0 and k != prev and (k - 1) < len(alphabet):
            chars.append(alphabet[k - 1])
        prev = k
    vis = "".join(chars).strip()
    try:
        from bidi.algorithm import get_display

        return get_display(vis).strip()
    except Exception:
        tokens = re.findall(r"[0-9A-Za-z.,:/+-]+|.", vis)
        return "".join(reversed(tokens)).strip()


def score_pairs(ref_list, hyp_list):
    ps = [(norm_strict(a), norm_strict(b)) for a, b in zip(ref_list, hyp_list) if norm_strict(a)]
    pb = [(norm_ar_base(a), norm_ar_base(b)) for a, b in zip(ref_list, hyp_list) if norm_ar_base(a)]
    return {
        "n": len(ps),
        "strict_cer_pct": round(jiwer.cer([x[0] for x in ps], [x[1] for x in ps]) * 100.0, 3),
        "strict_wer_pct": round(jiwer.wer([x[0] for x in ps], [x[1] for x in ps]) * 100.0, 3),
        "base_cer_pct": round(jiwer.cer([x[0] for x in pb], [x[1] for x in pb]) * 100.0, 3),
        "base_wer_pct": round(jiwer.wer([x[0] for x in pb], [x[1] for x in pb]) * 100.0, 3),
        "exact_base_pct": round(100.0 * sum(1 for a, b in pb if a == b) / max(1, len(pb)), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr-bin", required=True, help="Path to built src_ocr/build/q4-ocr-cpu")
    ap.add_argument("--q4ocr", required=True, help="Path to shipped waraqa_turath_h96_q8.q4ocr")
    ap.add_argument("--n-pages", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    onnx_p = hf_hub_download("Manny8777/waraqa-turath-h96", "waraqa-turath-h96-fp32.onnx")
    alphabet = load_q4ocr_alphabet(args.q4ocr)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(onnx_p, sess_options=so, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    ds = load_dataset("ahmedheakl/arocrbench_arabicocr", split="train", streaming=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ocr_lines_"))
    page_refs, page_c11_full, page_onnx_joined, page_c11_lines_joined = [], [], [], []
    all_line_onnx, all_line_c11 = [], []
    t0, n_pages = time.time(), 0

    try:
        for row in ds:
            txt = (row.get("text") or "").strip()
            img = row.get("image")
            if img is None or len(txt) < 5:
                continue
            rgb = img.convert("RGB")
            W, H = rgb.size
            page_p = tmp_dir / f"page_{n_pages:03d}.png"
            rgb.save(page_p)

            p = subprocess.run(
                [args.ocr_bin, "--model", args.q4ocr, "--image", str(page_p), "--no-dsp", "--no-orient", "--threads", "4", "--json"],
                capture_output=True, text=True, timeout=60,
            )
            pg = json.loads(p.stdout) if p.returncode == 0 else {"text": "", "lines": []}
            lines = pg.get("lines") or [{"box": [0, 0, W, H], "text": pg.get("text", "")}]

            onnx_page_lines, c11_page_lines = [], []
            for li, lrec in enumerate(lines):
                x0, y0, x1, y1 = [int(v) for v in (lrec.get("box") or [0, 0, W, H])]
                pad_x, pad_y = max(4, int((y1 - y0) * 0.15)), max(3, int((y1 - y0) * 0.12))
                cx0, cy0, cx1, cy1 = max(0, x0 - pad_x), max(0, y0 - pad_y), min(W, x1 + pad_x), min(H, y1 + pad_y)
                if cx1 <= cx0 + 4 or cy1 <= cy0 + 4:
                    continue
                crop = rgb.crop((cx0, cy0, cx1, cy1))
                crop_p = tmp_dir / f"p{n_pages:03d}_l{li:02d}.png"
                crop.save(crop_p)
                prep = preprocess_line_waraqa_h96(crop)
                if prep is None:
                    continue
                buf, scaled_w, valid_t = prep
                feed = {inp_name: buf}
                for inp in sess.get_inputs():
                    if inp.name == "widths":
                        feed["widths"] = np.array([scaled_w], dtype=np.int64)
                out = sess.run(None, feed)[0]
                logits = out[0] if (out.ndim == 3 and out.shape[0] == 1) else out.reshape(-1, out.shape[-1])
                onnx_txt = ctc_greedy_visual_to_logical(logits[: min(valid_t, logits.shape[0])], alphabet)
                p2 = subprocess.run(
                    [args.ocr_bin, "--model", args.q4ocr, "--image", str(crop_p), "--line", "--no-dsp", "--threads", "2", "--json"],
                    capture_output=True, text=True, timeout=60,
                )
                c11_txt = str(json.loads(p2.stdout).get("text", "")).strip() if p2.returncode == 0 else ""
                onnx_page_lines.append(onnx_txt)
                c11_page_lines.append(c11_txt)
                all_line_onnx.append(onnx_txt)
                all_line_c11.append(c11_txt)
                os.remove(crop_p)

            os.remove(page_p)
            page_refs.append(txt)
            page_c11_full.append(str(pg.get("text", "")).replace("\n", " ").strip())
            page_onnx_joined.append(" ".join(onnx_page_lines).strip())
            page_c11_lines_joined.append(" ".join(c11_page_lines).strip())
            n_pages += 1
            if n_pages >= args.n_pages:
                break
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    report = {
        "track": "D_arabic_ocr",
        "dataset": f"ahmedheakl/arocrbench_arabicocr ({n_pages} real pages)",
        "n_pages": n_pages,
        "n_cropped_lines": len(all_line_onnx),
        "elapsed_s": round(time.time() - t0, 1),
        "page_metrics_vs_gt": {
            "original_fp32_onnx_cropped_lines": score_pairs(page_refs, page_onnx_joined),
            "harmony_q8_c11_cropped_lines": score_pairs(page_refs, page_c11_lines_joined),
            "harmony_q8_c11_full_page_e2e": score_pairs(page_refs, page_c11_full),
        },
        "direct_line_parity_q8_vs_fp32": score_pairs(all_line_onnx, all_line_c11),
    }
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
