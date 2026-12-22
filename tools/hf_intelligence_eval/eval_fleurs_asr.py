#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_fleurs_asr.py — Official `google/fleurs` (`ar_eg` + `en_us` full test splits)
ASR benchmark driver for shipped Harmony `.q4aud` packs via bare-metal C11
`src_audio/build/q4-audio-host`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import time
import unicodedata
from pathlib import Path

import jiwer

AR_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def norm_text(s: str, lang: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").strip()
    if lang == "ar":
        s = AR_DIACRITICS.sub("", s)
        s = re.sub(r"[إأآا]", "ا", s)
        s = s.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
        s = PUNCT_RE.sub(" ", s)
    else:
        s = s.lower()
        s = PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_fleurs_split(fleurs_root: Path, lang_dir: str) -> list[dict[str, str]]:
    tsv = fleurs_root / lang_dir / "test.tsv"
    aud_dir = fleurs_root / lang_dir / "audio" / "test"
    rows = []
    with tsv.open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and (aud_dir / parts[1]).is_file():
                rows.append({"id": parts[0], "file": parts[1], "wav": str(aud_dir / parts[1]), "raw_ref": parts[2]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-bin", required=True, help="Path to built src_audio/build/q4-audio-host")
    ap.add_argument("--q4aud", required=True, help="Path to shipped Cohere .q4aud pack")
    ap.add_argument("--fleurs-root", required=True, help="Path to extracted google/fleurs/data directory")
    ap.add_argument("--lang-dir", choices=["ar_eg", "en_us"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lang_code = "ar" if args.lang_dir.startswith("ar") else "en"
    rows = load_fleurs_split(Path(args.fleurs_root), args.lang_dir)
    t0 = time.time()

    def _run_one(row):
        p = subprocess.run(
            [args.audio_bin, "--asr", args.q4aud, "--wav", row["wav"], "--lang", lang_code, "--threads", str(args.threads)],
            capture_output=True, text=True, timeout=180,
        )
        lines = [l.strip() for l in p.stdout.splitlines() if l.strip() and not l.strip().startswith("language=")]
        return " ".join(lines).strip(), p.returncode

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        outs = list(ex.map(_run_one, rows))
    hyps = [h for h, _ in outs]
    errs = sum(1 for _, rc in outs if rc != 0)
    refs_norm = [norm_text(r["raw_ref"], lang_code) for r in rows]
    hyps_norm = [norm_text(h, lang_code) for h in hyps]
    pairs = [(r, h) for r, h in zip(refs_norm, hyps_norm) if r]
    summary = {
        "pack": Path(args.q4aud).name,
        "dataset": f"google/fleurs:{args.lang_dir}:test",
        "n_utterances": len(rows),
        "errors": errs,
        "elapsed_s": round(time.time() - t0, 2),
        "wer_norm_pct": round(jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]) * 100.0, 3),
        "cer_norm_pct": round(jiwer.cer([p[0] for p in pairs], [p[1] for p in pairs]) * 100.0, 3),
        "wer_raw_pct": round(jiwer.wer([r["raw_ref"].strip() for r in rows], hyps) * 100.0, 3),
        "cer_raw_pct": round(jiwer.cer([r["raw_ref"].strip() for r in rows], hyps) * 100.0, 3),
    }
    Path(args.out).write_text(json.dumps({"summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
