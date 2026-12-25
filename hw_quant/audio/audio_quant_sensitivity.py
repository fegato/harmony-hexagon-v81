#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/audio_quant_sensitivity.py
=========================================

Offline hardware-specific audio quantization sensitivity analyzer, mixed-precision
roofline planner, and normalized Arabic+English WER/CER quality harness for:
  1. `CohereLabs/cohere-transcribe-2.0[-nano]` (`model_kind = 3`, FastConformer ASR)
  2. `Audar-TTS-V1-Flash` + `NeuCodec` (`model_kind = 4`, Qwen2 + RoFormer TTS)

Supports group-32 symmetric quantization ceiling comparisons across shipping
`Q4AU` v1 formats (`Q4_0_g32`, `Q8_0_g32`) and future ARM64 `SDOT` repacked
formats (`Q5_0_g32` = `22 B/32 elems`, `Q6_0_g32` = `26 B/32 elems` per
`llama.cpp#34405` roofline analysis), plus pure-stdlib Arabic+English WER/CER
scoring (handling Arabic Tashkeel, Tatweel, Alef/Ya/Ta-Marbuta normalization,
and punctuation stripping cleanly for FLEURS `ar_eg`, Gulf/MSA, and EN eval).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import convert_audar_tts_q4aud as audar_conv  # noqa: E402
import convert_cohere_asr2_q4aud as cohere_conv  # noqa: E402
import q4aud_io as qio  # noqa: E402

# Group-32 block byte sizes (matching Q4AU v1 & future repacked SDOT ceilings)
GROUP32_BLOCK_BYTES: Dict[int, int] = {
    4: qio.Q4_BLOCK_BYTES,  # 18 B = 2 B fp16 scale + 16 B nibbles
    5: 22,                  # 22 B = 2 B fp16 scale + 4 B high-bits + 16 B nibbles
    6: 26,                  # 26 B = 2 B fp16 scale + 8 B high-2-bits + 16 B nibbles
    8: qio.Q8_BLOCK_BYTES,  # 34 B = 2 B fp16 scale + 32 B int8
}

# Arabic diacritics (Tashkeel U+064B..U+065F, superscript Alef U+0670) & Tatweel (U+0640)
_AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u0640\u064B-\u065F\u0670\u06D6-\u06ED]")
_WHITESPACE_RE = re.compile(r"\s+")

_AR_NORM_TABLE = str.maketrans({
    "\u0622": "\u0627",  # Alef Madda -> Alef
    "\u0623": "\u0627",  # Alef Hamza Above -> Alef
    "\u0625": "\u0627",  # Alef Hamza Below -> Alef
    "\u0671": "\u0627",  # Alef Wasla -> Alef
    "\u0649": "\u064A",  # Alef Maqsura -> Ya
    "\u0629": "\u0647",  # Ta Marbuta -> Ha (standard FLEURS/ASR eval normalization)
})


# =============================================================================
# 1. Group-32 Bit-Width Ceiling & Per-Tensor Sensitivity Metrics
# =============================================================================

def simulate_sym_g32_sqnr(arr: np.ndarray, bits: int) -> Tuple[float, int]:
    """Simulate exact row-wise group-32 symmetric quantization at `bits` in {4, 5, 6, 8}.

    Returns `(sqnr_db, byte_size)`. Uses exact `q4aud_io` encoders for 4-bit and 8-bit,
    and exact FP16-scale group-32 symmetric quantization for 5-bit (`Q5_0`) and 6-bit (`Q6_0`).
    """
    if bits not in GROUP32_BLOCK_BYTES:
        raise ValueError(f"Unsupported bits={bits}; expected one of {tuple(GROUP32_BLOCK_BYTES.keys())}")
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite tensor values rejected in sensitivity simulation")
    if bits == 4:
        raw, sqnr = qio.encode_tensor(a, qio.QT_Q4_0_G32)
        return float(sqnr), len(raw)
    if bits == 5:
        raw, sqnr = qio.encode_tensor(a, qio.QT_Q5_0_G32)
        return float(sqnr), len(raw)
    if bits == 8:
        raw, sqnr = qio.encode_tensor(a, qio.QT_Q8_0_G32)
        return float(sqnr), len(raw)

    k = int(a.shape[-1])
    rows = a.reshape(-1, k)
    n_rows = int(rows.shape[0])
    nb = (k + 31) // 32
    k_pad = nb * 32
    if k_pad != k:
        padded = np.zeros((n_rows, k_pad), dtype=np.float32)
        padded[:, :k] = rows
    else:
        padded = rows
    blk = padded.reshape(n_rows * nb, 32)
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    idx_max = np.argmax(np.abs(blk), axis=1)
    vmax = blk[np.arange(n_rows * nb), idx_max]
    d_clamped = np.clip(vmax / np.float32(qmin), np.float32(-65504.0), np.float32(65504.0))
    d_f16 = np.ascontiguousarray(d_clamped.astype("<f2"))
    d_eff = d_f16.astype(np.float32)
    nz = np.abs(d_eff) > np.float32(0.0)
    inv_d = np.where(nz, np.float32(1.0) / np.where(nz, d_eff, np.float32(1.0)), np.float32(0.0))[:, None]
    q = np.clip(np.rint(blk * inv_d), float(qmin), float(qmax)).astype(np.float32)
    dq = (q * d_eff[:, None]).reshape(n_rows, k_pad)[:, :k].reshape(a.shape)

    sig = float(np.sum(a.astype(np.float64) ** 2))
    nse = float(np.sum((a.astype(np.float64) - dq.astype(np.float64)) ** 2))
    sqnr = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30)) if nse > 0.0 else float("inf")
    byte_size = n_rows * nb * GROUP32_BLOCK_BYTES[bits]
    return float(sqnr), int(byte_size)


def audit_tensor_bitwidth_ladder(name: str, arr: np.ndarray) -> Dict[str, Any]:
    """Compute full 4/5/6/8-bit SQNR, byte sizes, outlier ratio, and excess kurtosis for a 2D tensor."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    sens = cohere_conv.compute_cohere_q4_sensitivity(a)
    ladder: Dict[str, Dict[str, Any]] = {}
    for bits in (4, 5, 6, 8):
        sq, nbytes = simulate_sym_g32_sqnr(a, bits)
        ladder[f"q{bits}_0_g32"] = {
            "sqnr_db": round(sq, 3) if math.isfinite(sq) else None,
            "byte_size": int(nbytes),
        }
    return {
        "name": name,
        "shape": [int(x) for x in a.shape],
        "outlier_ratio": round(sens["outlier_ratio"], 2),
        "excess_kurtosis": round(sens["excess_kurtosis"], 2),
        "ladder": ladder,
    }


def compare_cohere_profiles(variant: str = "nano") -> Dict[str, Any]:
    """Compare all Cohere 2.0 mixed-precision profiles side-by-side with exact byte deltas."""
    profiles: Dict[str, Any] = {}
    for prof in ("uniform", "arabic_compact", "arabic_sensitive"):
        profiles[prof] = cohere_conv.estimate_cohere_asr2_bytes(
            variant,
            enc_qtype=qio.QT_Q4_0_G32,
            dec_qtype=qio.QT_Q8_0_G32,
            enc_profile=prof,
        )
    profiles["all_q8_ceiling"] = cohere_conv.estimate_cohere_asr2_bytes(
        variant,
        enc_qtype=qio.QT_Q8_0_G32,
        dec_qtype=qio.QT_Q8_0_G32,
        enc_profile="uniform",
    )
    return {
        "schema": "harmony_cohere_mixed_precision_comparison_v1",
        "variant": variant,
        "profiles": profiles,
    }


def compare_audar_profiles(*, prune_text_vocab: bool = False) -> Dict[str, Any]:
    """Compare all Audar-TTS + NeuCodec mixed-precision profiles with M=1 BW & roofline projections."""
    profiles: Dict[str, Any] = {}
    for prof in audar_conv.AUDAR_QUANT_PROFILES:
        profiles[prof] = audar_conv.estimate_audar_tts_neucodec_bytes(
            prune_text_vocab=prune_text_vocab,
            quant_profile=prof,
        )
    return {
        "schema": "harmony_audar_mixed_precision_comparison_v1",
        "prune_text_vocab": bool(prune_text_vocab),
        "sqnr_gate_db": audar_conv.AUDAR_DEFAULT_MIN_MEAN_SQNR_DB,
        "profiles": profiles,
    }


# =============================================================================
# 2. Pure-Stdlib Bilingual Arabic + English WER / CER Evaluation Harness
# =============================================================================

def normalize_transcript(
    text: str,
    *,
    lang: str = "auto",
    strip_arabic_diacritics: bool = True,
    normalize_arabic_orthography: bool = True,
) -> str:
    """Normalize Arabic & English ASR/TTS transcripts for reproducible WER/CER scoring."""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.lower()
    is_ar = lang.startswith("ar") or (lang == "auto" and any("\u0600" <= ch <= "\u06FF" for ch in s))
    if is_ar:
        if strip_arabic_diacritics:
            s = _AR_DIACRITICS_RE.sub("", s)
        if normalize_arabic_orthography:
            s = s.translate(_AR_NORM_TABLE)
    # Strip all Unicode punctuation & symbol code points (incl. Arabic ، ؛ ؟ and ASCII punctuation)
    s = "".join(" " if unicodedata.category(ch)[0] in ("P", "S") else ch for ch in s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _edit_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> Tuple[int, int, int, int]:
    """Exact Wagner-Fischer Levenshtein edit distance returning `(dist, subs, dels, ins)`."""
    n = len(ref_seq)
    m = len(hyp_seq)
    # Track (cost, subs, dels, ins) deterministically
    dp: List[List[Tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        ri = ref_seq[i - 1]
        for j in range(1, m + 1):
            if ri == hyp_seq[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                c_sub = dp[i - 1][j - 1]
                c_del = dp[i - 1][j]
                c_ins = dp[i][j - 1]
                cand_sub = (c_sub[0] + 1, c_sub[1] + 1, c_sub[2], c_sub[3])
                cand_del = (c_del[0] + 1, c_del[1], c_del[2] + 1, c_del[3])
                cand_ins = (c_ins[0] + 1, c_ins[1], c_ins[2], c_ins[3] + 1)
                dp[i][j] = min(cand_sub, cand_del, cand_ins, key=lambda x: x[0])
    return dp[n][m]


def compute_wer_cer(
    references: Sequence[str],
    hypotheses: Sequence[str],
    *,
    lang: str = "auto",
    strip_arabic_diacritics: bool = True,
    normalize_arabic_orthography: bool = True,
) -> Dict[str, Any]:
    """Compute corpus-level WER (%) and CER (%) with exact substitution/deletion/insertion counts."""
    if len(references) != len(hypotheses):
        raise ValueError(f"Mismatched utterance counts: {len(references)} vs {len(hypotheses)}")
    tot_w_err = tot_w_sub = tot_w_del = tot_w_ins = tot_w_ref = 0
    tot_c_err = tot_c_ref = 0
    for ref_raw, hyp_raw in zip(references, hypotheses):
        rn = normalize_transcript(
            ref_raw,
            lang=lang,
            strip_arabic_diacritics=strip_arabic_diacritics,
            normalize_arabic_orthography=normalize_arabic_orthography,
        )
        hn = normalize_transcript(
            hyp_raw,
            lang=lang,
            strip_arabic_diacritics=strip_arabic_diacritics,
            normalize_arabic_orthography=normalize_arabic_orthography,
        )
        rw = rn.split() if rn else []
        hw = hn.split() if hn else []
        wd, ws, wdel, wins = _edit_distance(rw, hw)
        tot_w_err += wd
        tot_w_sub += ws
        tot_w_del += wdel
        tot_w_ins += wins
        tot_w_ref += len(rw)

        rc = list(rn.replace(" ", ""))
        hc = list(hn.replace(" ", ""))
        cd, _, _, _ = _edit_distance(rc, hc)
        tot_c_err += cd
        tot_c_ref += len(rc)

    wer_pct = (100.0 * tot_w_err / tot_w_ref) if tot_w_ref > 0 else (0.0 if tot_w_err == 0 else 100.0)
    cer_pct = (100.0 * tot_c_err / tot_c_ref) if tot_c_ref > 0 else (0.0 if tot_c_err == 0 else 100.0)
    return {
        "n_utterances": len(references),
        "lang": lang,
        "wer_pct": round(wer_pct, 3),
        "cer_pct": round(cer_pct, 3),
        "word_errors": int(tot_w_err),
        "word_substitutions": int(tot_w_sub),
        "word_deletions": int(tot_w_del),
        "word_insertions": int(tot_w_ins),
        "ref_words": int(tot_w_ref),
        "char_errors": int(tot_c_err),
        "ref_chars": int(tot_c_ref),
    }


def evaluate_wer_ab_json(
    pairs: Sequence[Mapping[str, str]],
    *,
    lang: str = "auto",
) -> Dict[str, Any]:
    """Compare baseline vs candidate ASR/TTS transcripts across utterance records `{ref, baseline, candidate}`."""
    refs = [str(p["ref"]) for p in pairs]
    bases = [str(p["baseline"]) for p in pairs]
    cands = [str(p["candidate"]) for p in pairs]
    r_base = compute_wer_cer(refs, bases, lang=lang)
    r_cand = compute_wer_cer(refs, cands, lang=lang)
    return {
        "schema": "harmony_audio_wer_ab_v1",
        "lang": lang,
        "baseline": r_base,
        "candidate": r_cand,
        "delta_wer_pp": round(r_cand["wer_pct"] - r_base["wer_pct"], 3),
        "delta_cer_pp": round(r_cand["cer_pct"] - r_base["cer_pct"], 3),
    }


# =============================================================================
# 3. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony bare-metal audio mixed-precision sensitivity analyzer & WER/CER harness."
    )
    ap.add_argument(
        "--compare-cohere",
        choices=("nano", "2b"),
        default=None,
        help="Print exact byte-budget comparison across Cohere 2.0 mixed-precision profiles.",
    )
    ap.add_argument(
        "--compare-audar",
        action="store_true",
        help="Print exact byte-budget & M=1 decode roofline comparison across Audar-TTS profiles.",
    )
    ap.add_argument(
        "--wer-ab-json",
        type=Path,
        default=None,
        help="Evaluate a JSON list of {ref, baseline, candidate} utterance records.",
    )
    ap.add_argument("--lang", type=str, default="auto", help="Language hint for WER normalization (ar, en, auto).")
    ap.add_argument("--out", type=Path, default=None, help="Optional LF-only JSON output path.")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_obj: Dict[str, Any] = {}
    if args.compare_cohere is not None:
        out_obj["cohere"] = compare_cohere_profiles(args.compare_cohere)
    if args.compare_audar:
        out_obj["audar"] = compare_audar_profiles()
    if args.wer_ab_json is not None:
        pairs = json.loads(args.wer_ab_json.read_text(encoding="utf-8"))
        out_obj["wer_ab"] = evaluate_wer_ab_json(pairs, lang=args.lang)
    if not out_obj:
        out_obj = {
            "cohere_nano": compare_cohere_profiles("nano"),
            "cohere_2b": compare_cohere_profiles("2b"),
            "audar": compare_audar_profiles(),
        }
    rendered = json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
