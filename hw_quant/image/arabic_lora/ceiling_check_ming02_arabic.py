#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""ceiling_check_ming02_arabic.py — Real-Data Tokenizer Ceiling Check for Ming-Image-0.2-Design Arabic LoRA.

Rule #1 Pre-Implementation Gate:
  Measures exact Arabic tokenization fertility, native Arabic vocabulary coverage,
  UTF-8 byte-fallback rate, `<unk>` count, and lossless round-trip fidelity on the
  real `inclusionAI/Ming-Image-0.2-Design` `BailingMoeV2` tokenizer (`mllm/tokenizer.json`)
  before investing GPU hours in Arabic typography LoRA training.

Usage:
  # Live check against Hugging Face `inclusionAI/Ming-Image-0.2-Design`:
  python3 hw_quant/image/arabic_lora/ceiling_check_ming02_arabic.py

  # Local tokenizer directory/file check:
  python3 hw_quant/image/arabic_lora/ceiling_check_ming02_arabic.py \
      --tokenizer-json /path/to/mllm/tokenizer.json --out-json ceiling_report.json

  # Offline dry-run (prints canonical probe suite & config without network I/O):
  python3 hw_quant/image/arabic_lora/ceiling_check_ming02_arabic.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_HF_REPO = "inclusionAI/Ming-Image-0.2-Design"
DEFAULT_TOKENIZER_REL = "mllm/tokenizer.json"
DEFAULT_TOK_CFG_REL = "mllm/tokenizer_config.json"

# Canonical Arabic signage, brand, numeral, and bilingual probes
CANONICAL_ARABIC_PROBES: Tuple[Tuple[str, str], ...] = (
    ("riyadh_sign", "طريق الملك فهد"),
    ("saudi_coffee", "قهوة عربية"),
    ("riyadh_2026_ar", "الرياض ٢٠٢٦"),
    ("harmony_ar", "هارموني"),
    ("eastern_digits", "٠١٢٣٤٥٦٧٨٩"),
    ("western_digits", "0123456789"),
    ("mixed_en_ar", 'Highway blue sign reading "طريق الملك فهد" and "King Fahd Rd"'),
    ("cafe_ar_prompt", 'لوحة مقهى خشبية مكتوب عليها "قهوة عربية" في الرياض ٢٠٢٦'),
)

EASTERN_ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
WESTERN_DIGITS = "0123456789"


def has_arabic_char(text: str) -> bool:
    """Return True if `text` contains any Arabic block or presentation-form codepoint."""
    for ch in text:
        cp = ord(ch)
        if (
            0x0600 <= cp <= 0x06FF
            or 0x0750 <= cp <= 0x077F
            or 0x08A0 <= cp <= 0x08FF
            or 0xFB50 <= cp <= 0xFDFF
            or 0xFE70 <= cp <= 0xFEFF
        ):
            return True
    return False


def _fetch_hf_text(repo_id: str, rel_path: str, timeout_s: float = 30.0) -> str:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{rel_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "harmony-arabic-ceiling/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8")


def audit_tokenizer_arabic_ceiling(
    tokenizer_json_str: str,
    *,
    unk_token: Optional[str] = None,
    probes: Sequence[Tuple[str, str]] = CANONICAL_ARABIC_PROBES,
) -> Dict[str, Any]:
    """Audit a Hugging Face `tokenizers` JSON payload for Arabic coverage & fertility."""
    from tokenizers import Tokenizer  # lazy import so --dry-run works without tokenizers

    tok_obj = json.loads(tokenizer_json_str)
    tok = Tokenizer.from_str(tokenizer_json_str)
    vocab_size = int(tok.get_vocab_size())
    model_type = str(tok_obj.get("model", {}).get("type", "unknown"))
    unk_id = tok.token_to_id(unk_token) if isinstance(unk_token, str) else None

    arabic_vocab_tokens = 0
    for tid in range(vocab_size):
        piece = tok.decode([tid], skip_special_tokens=False)
        if has_arabic_char(piece):
            arabic_vocab_tokens += 1

    probe_results: List[Dict[str, Any]] = []
    total_unk = 0
    all_exact_rt = True

    for name, text in probes:
        enc = tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        dec = tok.decode(ids, skip_special_tokens=False)
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids]
        unk_count = sum(1 for tid in ids if unk_id is not None and tid == unk_id)
        byte_fb_count = sum(1 for p in pieces if "\ufffd" in p)
        words = max(len(text.split()), 1)
        non_space_chars = max(len(text.replace(" ", "")), 1)
        exact_rt = dec == text
        total_unk += unk_count
        all_exact_rt = all_exact_rt and exact_rt
        probe_results.append({
            "name": name,
            "text": text,
            "n_tokens": len(ids),
            "tok_per_word": round(len(ids) / words, 3),
            "tok_per_char": round(len(ids) / non_space_chars, 3),
            "byte_fallback_tokens": byte_fb_count,
            "unk_count": unk_count,
            "exact_roundtrip": exact_rt,
            "pieces": pieces,
        })

    # Per-digit audit for Eastern Arabic-Indic digits (٠..٩) vs Western digits (0..9)
    eastern_digit_audit: Dict[str, Dict[str, Any]] = {}
    byte_fallback_eastern_digits: List[str] = []
    for d in EASTERN_ARABIC_DIGITS:
        enc_d = tok.encode(d, add_special_tokens=False)
        pieces_d = [tok.decode([tid], skip_special_tokens=False) for tid in enc_d.ids]
        is_bf = len(enc_d.ids) > 1 or any("\ufffd" in p for p in pieces_d)
        if is_bf:
            byte_fallback_eastern_digits.append(d)
        eastern_digit_audit[d] = {
            "n_tokens": len(enc_d.ids),
            "byte_fallback": is_bf,
            "exact_roundtrip": tok.decode(enc_d.ids, skip_special_tokens=False) == d,
        }

    feasible = (total_unk == 0) and all_exact_rt and (arabic_vocab_tokens > 0)
    verdict = "PASS_FEASIBLE" if feasible else "BLOCKED_TOKENIZER_LOSS"
    notes: List[str] = []
    if feasible:
        notes.append(
            f"Tokenizer preserves 100% of Arabic text with 0 <unk> drops and {arabic_vocab_tokens} native Arabic tokens."
        )
    if byte_fallback_eastern_digits:
        notes.append(
            f"Eastern digits {''.join(byte_fallback_eastern_digits)} split into multi-byte UTF-8 fallback tokens; "
            f"dataset generator must oversample these digits so DiT learns their glyph mappings cleanly."
        )

    return {
        "schema": "harmony_ming02_arabic_ceiling_v1",
        "model_type": model_type,
        "vocab_size": vocab_size,
        "arabic_vocab_tokens": arabic_vocab_tokens,
        "arabic_vocab_pct": round(100.0 * arabic_vocab_tokens / max(vocab_size, 1), 3),
        "total_unk": total_unk,
        "all_exact_roundtrip": all_exact_rt,
        "verdict": verdict,
        "byte_fallback_eastern_digits": byte_fallback_eastern_digits,
        "eastern_digit_audit": eastern_digit_audit,
        "probes": probe_results,
        "notes": notes,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Real-data Arabic tokenizer ceiling check for Ming-Image-0.2-Design (BailingMoeV2)."
    )
    ap.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face model repo id (default: {DEFAULT_HF_REPO})",
    )
    ap.add_argument(
        "--tokenizer-json",
        type=Path,
        default=None,
        help="Optional local path to mllm/tokenizer.json (skips HF network fetch)",
    )
    ap.add_argument(
        "--tokenizer-config-json",
        type=Path,
        default=None,
        help="Optional local path to mllm/tokenizer_config.json",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path to save structured JSON ceiling report",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print canonical probe list and target repo without network or tokenizer loading",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "hf_repo": args.hf_repo,
            "tokenizer_rel": DEFAULT_TOKENIZER_REL,
            "local_tokenizer_json": str(args.tokenizer_json) if args.tokenizer_json else None,
            "probe_count": len(CANONICAL_ARABIC_PROBES),
            "probes": [{"name": n, "text": t} for n, t in CANONICAL_ARABIC_PROBES],
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    unk_token: Optional[str] = None
    if args.tokenizer_json is not None:
        tok_str = args.tokenizer_json.read_text(encoding="utf-8")
        cfg_path = args.tokenizer_config_json or (args.tokenizer_json.parent / "tokenizer_config.json")
        if cfg_path.is_file():
            tok_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            unk_val = tok_cfg.get("unk_token")
            unk_token = unk_val if isinstance(unk_val, str) else None
    else:
        tok_str = _fetch_hf_text(args.hf_repo, DEFAULT_TOKENIZER_REL)
        try:
            tok_cfg = json.loads(_fetch_hf_text(args.hf_repo, DEFAULT_TOK_CFG_REL))
            unk_val = tok_cfg.get("unk_token")
            unk_token = unk_val if isinstance(unk_val, str) else None
        except Exception:
            unk_token = None

    report = audit_tokenizer_arabic_ceiling(tok_str, unk_token=unk_token)
    report["hf_repo"] = args.hf_repo if args.tokenizer_json is None else str(args.tokenizer_json)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "PASS_FEASIBLE" else 2


if __name__ == "__main__":
    sys.exit(main())
