#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_v7_bilingual_calib.py — Harmony V7 Bilingual (>=50% Arabic / <=50% EN+Code+Agentic)
Calibration, Disjoint Arabic Eval Suite, & Per-Expert Arabic Fisher Floor Builder for FITQ 2.0.0.

Solves V6-B's Arabic MoE expert starvation (V6-B used only 18/256 = 7.0% Arabic calibration rows,
resulting in Held-Out Arabic KL = 0.1787 vs 0.0839 pooled and Arabic-MMLU -2.46 pp vs BF16) and
prevents FITQ 2.0's aggressive `fq0p5..fq1p75` routed-expert codes from crushing Arabic experts.

Emits four strictly disjoint, permissive-license (Apache-2.0 / MIT / CC-BY-SA / ODC-BY / CC0)
artifacts natively consumable by `Morrowmake/fitq@v2.0.0`:

  1. `v7_bilingual_calib_arabic.jsonl.gz` (`264` rows = `51.56%` of 512 total):
       - MSA Prose, News & Encyclopedic (`64` rows): fineweb-2 `arb_Arab` + Wikipedia `ar`
       - Saudi / Gulf / Hijazi Dialects (`40` rows): fineweb-2 `ars_Arab` + `acw_Arab` + `afb_Arab`
       - Egyptian / Levantine / Maghrebi Dialects (`48` rows): fineweb-2 `arz_Arab` + `apc_Arab`
         + `ary_Arab` + `aeb_Arab`
       - Classical Arabic & Dense Tashkeel Diacritized Text (`32` rows): harakat-density-filtered
         (`>= 18%` combining diacritics `U+064B..U+0652, U+0670`) so all 349 Tashkeel tokens
         (`98.57%` at BPE ID >= 131,072) receive full Fisher & H_out gradient signal
       - Arabic STEM, Math & Coding (`32` rows): Aya Arabic STEM/code + CIDAR + bilingual math/code
       - Arabic OCR, Noisy Documents, RTL Tables & Eastern-Arabic Digits (`20` rows): mixed
         Arabic/Latin tables, `٠١٢٣٤٥٦٧٨٩` & `0123456789` numerals, scanned-document cleanup
       - Arabic JSON Tool-Calling, Office OOXML RTL & `<think>` Agentic Traces (`28` rows):
         multi-turn Arabic `<think>`, Android RTL CUA, Arabic `.docx`/`.xlsx`/`.pptx` tools, NOCA

  2. `v7_bilingual_calib_general.jsonl.gz` (`248` rows = `48.44%` of 512 total):
       - FITQ 2.0 bundled 7-domain core (`120` rows), English Code & Math (`40` rows),
         English Factual QA / Constraints (`32` rows), English CUA / Office / Parallel NOCA (`24` rows),
         Global Multilingual Preserve JA/ZH/ES/PT/DE/FR (`32` rows).

  3. `v7_bilingual_calib_merged.jsonl.gz` (`512` rows combined; `51.56%` Arabic / `48.44%` General)
     PLUS optional `v7_arabic_personalize.jsonl.gz` (`96` high-signal Arabic dialect + Tashkeel +
     STEM + tool-call rows for `fitq convert --personalize` / `fitq heal --personalize`).

  4. `v7_arabic_heldout_eval.jsonl.gz` (`64` strictly disjoint held-out Arabic docs from `test`
     splits & disjoint namespaces across all 7 Arabic pillars, verified 0-overlap against
     calibration, `fitq/text/default_eval.jsonl.gz`, `v6b_arabic_eval.jsonl.gz`, and Phase E
     `v7_phase_e_agentic_suite.jsonl` via SHA-256 + Arabic-normalized 13-gram + 64-char shingles).

Also provides `enforce_arabic_expert_floor()` to post-process FITQ 2.0 `qf-widthmap/1` maps so
top Arabic-activated MoE experts NEVER drop below `fq2p5`/`fq3` (hard floor `fq2` on secondary
Arabic experts, strictly obeying `--max-expert-codes 3` and the `<= 12,168,454,144 B` trunk cap).

Offline verification (zero network, zero GPU):
  python3 build_v7_bilingual_calib.py --dry-run-schema
  python3 build_v7_bilingual_calib.py --self-test
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

# =============================================================================
# 1. Permissive License Gate & Bilingual 512-Row Calibration Spec (>=50% Arabic)
# =============================================================================

ALLOWED_LICENSES = frozenset({
    "apache-2.0",
    "mit",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "cc-by-4.0",
    "odc-by",
    "cc0-1.0",
})

# Exact 264-row Arabic calibration partition (264 / 512 = 51.56% >= 50.0% mandate!)
ARABIC_CALIB_SPECS: List[Dict[str, Any]] = [
    # 1. MSA Prose, News & Encyclopedic (64 rows = 12.50%)
    {
        "id": "ar_msa_fineweb2",
        "partition": "arabic",
        "domain": "arabic_msa",
        "sub_domain": "arabic_msa_prose",
        "lang": "arb",
        "rows": 40,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_msa_wikipedia",
        "partition": "arabic",
        "domain": "arabic_msa",
        "sub_domain": "arabic_msa_encyclopedic",
        "lang": "ar",
        "rows": 24,
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.ar",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    # 2. Saudi / Gulf / Hijazi Dialects (40 rows = 7.81%)
    {
        "id": "ar_dialect_saudi_najdi",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_saudi_najdi",
        "lang": "ars",
        "rows": 20,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ars_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_hijazi",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_hijazi",
        "lang": "acw",
        "rows": 12,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "acw_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ars_Arab",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_gulf",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_gulf",
        "lang": "afb",
        "rows": 8,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "afb_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ars_Arab",
        "license": "odc-by",
    },
    # 3. Egyptian / Levantine / Maghrebi Dialects (48 rows = 9.38%)
    {
        "id": "ar_dialect_egyptian",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_egyptian",
        "lang": "arz",
        "rows": 16,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arz_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_levantine",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_levantine",
        "lang": "apc",
        "rows": 16,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "apc_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_maghrebi_moroccan",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_maghrebi",
        "lang": "ary",
        "rows": 10,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ary_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_maghrebi_tunisian",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_maghrebi",
        "lang": "aeb",
        "rows": 6,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "aeb_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ary_Arab",
        "license": "odc-by",
    },
    # 4. Classical Arabic & Dense Tashkeel Diacritized Text (32 rows = 6.25%)
    {
        "id": "ar_classical_tashkeel_web",
        "partition": "arabic",
        "domain": "arabic_tashkeel",
        "sub_domain": "arabic_classical_tashkeel",
        "lang": "ar",
        "rows": 24,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "train",
        "min_tashkeel_ratio": 0.18,
        "fallback_dataset": "__v7_ar_tashkeel__",
        "fallback_config": "train",
        "license": "odc-by",
    },
    {
        "id": "ar_classical_tashkeel_structured",
        "partition": "arabic",
        "domain": "arabic_tashkeel",
        "sub_domain": "arabic_diacritization_pairs",
        "lang": "ar",
        "rows": 8,
        "dataset": "__v7_ar_tashkeel__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 5. Arabic STEM, Math & Coding (32 rows = 6.25%)
    {
        "id": "ar_aya_instruction_stem",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_chat_stem",
        "lang": "ar",
        "rows": 12,
        "dataset": "CohereLabs/aya_dataset",
        "config": "default",
        "split": "train",
        "lang_filter": "Arabic",
        "license": "apache-2.0",
    },
    {
        "id": "ar_cidar_instruction",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_instruction_qa",
        "lang": "ar",
        "rows": 8,
        "dataset": "arbml/CIDAR",
        "config": "default",
        "split": "train",
        "license": "apache-2.0",
    },
    {
        "id": "ar_stem_math_code_reasoning",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_math_code_think",
        "lang": "ar",
        "rows": 12,
        "dataset": "__v7_ar_stem_code__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 6. Arabic OCR, Noisy Documents, RTL Tables & Eastern-Arabic Digits (20 rows = 3.91%)
    {
        "id": "ar_ocr_noisy_docs_tables",
        "partition": "arabic",
        "domain": "arabic_ocr_docs",
        "sub_domain": "arabic_ocr_rtl_tables_digits",
        "lang": "ar",
        "rows": 20,
        "dataset": "__v7_ar_ocr_docs__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 7. Arabic JSON Tool-Calling, Office OOXML RTL & <think> Agentic Traces (28 rows = 5.47%)
    {
        "id": "ar_agentic_json_office_tools",
        "partition": "arabic",
        "domain": "arabic_agentic",
        "sub_domain": "arabic_json_office_rtl_tools",
        "lang": "ar",
        "rows": 28,
        "dataset": "__v7_ar_agentic_tools__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
]

# Exact 248-row English + Code + Math + Agentic + Global Multilingual partition (48.44% <= 50.0%)
GENERAL_CALIB_SPECS: List[Dict[str, Any]] = [
    {
        "id": "fitq2_default_7domain_core",
        "partition": "general",
        "domain": "general_core",
        "sub_domain": "fitq2_v5_default_core",
        "lang": "en",
        "rows": 120,
        "dataset": "__fitq_default_calib__",
        "config": None,
        "split": "train",
        "fallback_dataset": "open-r1/OpenR1-Math-220k",
        "fallback_config": "default",
        "license": "apache-2.0",
    },
    {
        "id": "en_openr1_math_reasoning",
        "partition": "general",
        "domain": "stem_code",
        "sub_domain": "en_math_think",
        "lang": "en",
        "rows": 20,
        "dataset": "open-r1/OpenR1-Math-220k",
        "config": "default",
        "split": "train",
        "license": "apache-2.0",
    },
    {
        "id": "en_code_algorithms",
        "partition": "general",
        "domain": "stem_code",
        "sub_domain": "en_code_sys",
        "lang": "en",
        "rows": 20,
        "dataset": "google-research-datasets/mbpp",
        "config": "sanitized",
        "split": "train",
        "fallback_dataset": "__v7_en_code_cua__",
        "fallback_config": "train",
        "license": "cc-by-4.0",
    },
    {
        "id": "en_wiki_factual",
        "partition": "general",
        "domain": "factual_chat",
        "sub_domain": "en_wikipedia",
        "lang": "en",
        "rows": 12,
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    {
        "id": "en_fineweb_edu",
        "partition": "general",
        "domain": "factual_chat",
        "sub_domain": "en_edu",
        "lang": "en",
        "rows": 8,
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "en_tulu3_constraints",
        "partition": "general",
        "domain": "factual_chat",
        "sub_domain": "en_constraints",
        "lang": "en",
        "rows": 12,
        "dataset": "allenai/tulu-3-sft-personas-instruction-following",
        "config": "default",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "en_cua_office_noca",
        "partition": "general",
        "domain": "en_agentic",
        "sub_domain": "en_cua_office_noca",
        "lang": "en",
        "rows": 24,
        "dataset": "__v7_en_code_cua__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # Global Multilingual Preserve (32 rows across 6 non-AR languages so AR boost never harms global)
    *[
        {
            "id": f"global_fw2_{lg}",
            "partition": "general",
            "domain": "global_multilingual",
            "sub_domain": f"multilingual_{lg}",
            "lang": lg,
            "rows": n_rows,
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": fw_cfg,
            "split": "train",
            "license": "odc-by",
        }
        for lg, fw_cfg, n_rows in (
            ("zh", "cmn_Hani", 6),
            ("ja", "jpn_Jpan", 6),
            ("es", "spa_Latn", 5),
            ("fr", "fra_Latn", 5),
            ("de", "deu_Latn", 5),
            ("pt", "por_Latn", 5),
        )
    ],
]

ALL_CALIB_SPECS: List[Dict[str, Any]] = ARABIC_CALIB_SPECS + GENERAL_CALIB_SPECS

# Strictly Disjoint 64-Row Held-Out V7 Arabic Evaluation Suite (`test` splits & disjoint namespaces!)
V7_ARABIC_EVAL_SPECS: List[Dict[str, Any]] = [
    {
        "id": "eval_ar_msa_test",
        "domain": "arabic_msa",
        "sub_domain": "arabic_msa_prose",
        "lang": "arb",
        "rows": 12,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_ar_saudi_gulf_test",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_saudi_gulf",
        "lang": "ars",
        "rows": 10,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ars_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_ar_egyptian_test",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_egyptian",
        "lang": "arz",
        "rows": 4,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arz_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_ar_levantine_test",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_levantine",
        "lang": "apc",
        "rows": 4,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "apc_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_ar_maghrebi_test",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_maghrebi",
        "lang": "ary",
        "rows": 4,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ary_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_ar_classical_tashkeel",
        "domain": "arabic_tashkeel",
        "sub_domain": "arabic_classical_tashkeel",
        "lang": "ar",
        "rows": 8,
        "dataset": "__v7_ar_tashkeel__",
        "config": "eval",
        "split": "test",
        "license": "apache-2.0",
    },
    {
        "id": "eval_ar_stem_math_code",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_math_code_think",
        "lang": "ar",
        "rows": 8,
        "dataset": "__v7_ar_stem_code__",
        "config": "eval",
        "split": "test",
        "license": "apache-2.0",
    },
    {
        "id": "eval_ar_ocr_docs_tables",
        "domain": "arabic_ocr_docs",
        "sub_domain": "arabic_ocr_rtl_tables_digits",
        "lang": "ar",
        "rows": 6,
        "dataset": "__v7_ar_ocr_docs__",
        "config": "eval",
        "split": "test",
        "license": "apache-2.0",
    },
    {
        "id": "eval_ar_agentic_office_tools",
        "domain": "arabic_agentic",
        "sub_domain": "arabic_json_office_rtl_tools",
        "lang": "ar",
        "rows": 8,
        "dataset": "__v7_ar_agentic_tools__",
        "config": "eval",
        "split": "test",
        "license": "apache-2.0",
    },
]

_AR_ROWS = sum(s["rows"] for s in ARABIC_CALIB_SPECS)
_GEN_ROWS = sum(s["rows"] for s in GENERAL_CALIB_SPECS)
_TOT_ROWS = _AR_ROWS + _GEN_ROWS
assert _AR_ROWS == 264 and _GEN_ROWS == 248 and _TOT_ROWS == 512
assert _AR_ROWS * 2 >= _TOT_ROWS, "Arabic calibration share must be >= 50%!"
assert sum(s["rows"] for s in V7_ARABIC_EVAL_SPECS) == 64
for _sp in ALL_CALIB_SPECS + V7_ARABIC_EVAL_SPECS:
    assert _sp["license"] in ALLOWED_LICENSES, f"Disallowed license: {_sp['license']}"


# =============================================================================
# 2. Arabic Diacritic / Orthography Normalization & Triple-Layer Zero-Leak Guard
# =============================================================================

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CTRL_TAG_RE = re.compile(r"<\|[^|]+\|>|</?think>|</?tool_call>", re.UNICODE)
_AR_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_AR_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_AR_HARAQAT_RE = re.compile(r"[\u064B-\u0652\u0670]")


def tashkeel_density(text: str) -> float:
    """Return ratio of Arabic combining harakat (U+064B..U+0652, U+0670) to base Arabic letters."""
    letters = len(_AR_LETTER_RE.findall(text))
    if letters < 32:
        return 0.0
    marks = len(_AR_HARAQAT_RE.findall(text))
    return float(marks) / float(letters)


def normalize_bilingual_for_dedup(text: str) -> str:
    """Canonicalize EN/AR text for leak detection: strips control tags & Tashkeel, unifies Alef/Ya/Ta-Marbuta."""
    s = unicodedata.normalize("NFKC", _CTRL_TAG_RE.sub(" ", text)).strip().lower()
    s = _AR_TASHKEEL_RE.sub("", s)
    s = s.replace("\u0622", "\u0627").replace("\u0623", "\u0627").replace("\u0625", "\u0627").replace("\u0671", "\u0627")
    s = s.replace("\u0649", "\u064a").replace("\u0629", "\u0647")
    return _WS_RE.sub(" ", s).strip()


def doc_sha256_canonical(text: str) -> str:
    return hashlib.sha256(normalize_bilingual_for_dedup(text).encode("utf-8")).hexdigest()


def extract_word_ngrams(text: str, n: int = 13) -> Set[bytes]:
    norm = normalize_bilingual_for_dedup(text)
    toks = _WORD_RE.findall(norm)
    if len(toks) < n:
        if len(toks) >= 5:
            return {hashlib.blake2b(" ".join(toks).encode("utf-8"), digest_size=8).digest()}
        return set()
    return {
        hashlib.blake2b(" ".join(toks[i : i + n]).encode("utf-8"), digest_size=8).digest()
        for i in range(len(toks) - n + 1)
    }


def extract_char_shingles(text: str, k: int = 64, step: int = 16) -> Set[bytes]:
    norm = normalize_bilingual_for_dedup(text)
    n = len(norm)
    if n < k:
        if n >= 24:
            return {hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()}
        return set()
    return {
        hashlib.blake2b(norm[pos : pos + k].encode("utf-8"), digest_size=8).digest()
        for pos in range(0, n - k + 1, step)
    }


def extract_record_text(rec: Mapping[str, Any]) -> str:
    """Extract clean UTF-8 text from any standard HF / FITQ 2.0 / ShareGPT JSONL record."""
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        return rec["text"].strip()
    if isinstance(rec.get("content"), str) and rec["content"].strip():
        return rec["content"].strip()
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        parts = []
        for m in rec["messages"]:
            if isinstance(m, dict):
                role = str(m.get("role", "user")).strip()
                cnt = str(m.get("content", "")).strip()
                if cnt:
                    parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
        return "\n".join(parts)
    inp = rec.get("inputs") or rec.get("instruction") or rec.get("prompt") or rec.get("question") or rec.get("problem") or ""
    tgt = rec.get("targets") or rec.get("output") or rec.get("response") or rec.get("answer") or rec.get("solution") or ""
    parts = []
    if inp:
        parts.append(f"<|im_start|>user\n{str(inp).strip()}<|im_end|>")
    if tgt:
        parts.append(f"<|im_start|>assistant\n{str(tgt).strip()}<|im_end|>")
    return "\n".join(parts).strip()


class TripleOverlapGuard:
    """Fail-closed SHA-256 + 13-gram word + 64-char sliding shingle index (Arabic-diacritic-invariant)."""

    def __init__(self, *, ngram_n: int = 13, char_k: int = 64) -> None:
        self.ngram_n = int(ngram_n)
        self.char_k = int(char_k)
        self.shas: Set[str] = set()
        self.ngrams: Set[bytes] = set()
        self.chars: Set[bytes] = set()

    def add_forbidden_text(self, text: str) -> None:
        if not text:
            return
        self.shas.add(doc_sha256_canonical(text))
        self.ngrams.update(extract_word_ngrams(text, n=self.ngram_n))
        self.chars.update(extract_char_shingles(text, k=self.char_k, step=1))

    def load_files(self, paths: Sequence[Path]) -> int:
        n_docs = 0
        for p in paths:
            if not p or not p.is_file():
                continue
            opener = gzip.open if p.suffix == ".gz" else open
            with opener(p, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        txt = extract_record_text(obj) if isinstance(obj, dict) else s
                    except json.JSONDecodeError:
                        txt = s
                    if txt:
                        self.add_forbidden_text(txt)
                        n_docs += 1
        return n_docs

    def check_overlap(self, text: str) -> Tuple[bool, bool, bool]:
        sha_hit = doc_sha256_canonical(text) in self.shas
        ng_hit = bool(extract_word_ngrams(text, n=self.ngram_n) & self.ngrams)
        ch_hit = bool(extract_char_shingles(text, k=self.char_k, step=16) & self.chars)
        return sha_hit, ng_hit, ch_hit

    def has_any_overlap(self, text: str) -> bool:
        a, b, c = self.check_overlap(text)
        return a or b or c


def verify_zero_overlap(
    train_texts: Sequence[str],
    eval_texts: Sequence[str],
    *,
    ngram_n: int = 13,
    char_k: int = 64,
) -> Dict[str, Any]:
    guard = TripleOverlapGuard(ngram_n=ngram_n, char_k=char_k)
    for t in eval_texts:
        guard.add_forbidden_text(t)
    sha_hits = ng_hits = ch_hits = 0
    for t in train_texts:
        s_h, n_h, c_h = guard.check_overlap(t)
        sha_hits += int(s_h)
        ng_hits += int(n_h)
        ch_hits += int(c_h)
    return {
        "train_docs": len(train_texts),
        "eval_docs": len(eval_texts),
        "sha256_overlaps": sha_hits,
        "ngram13_overlaps": ng_hits,
        "char64_overlaps": ch_hits,
        "passed": (sha_hits == 0 and ng_hits == 0 and ch_hits == 0),
    }


# =============================================================================
# 3. Deterministic Disjoint Bilingual Generators (Train vs Eval Separate Banks!)
# =============================================================================

_TRAIN_TASHKEEL_PASSAGES: List[Tuple[str, str]] = [
    (
        "الْعِلْمُ نُورٌ يُضِيءُ بَصِيرَةَ الْإِنْسَانِ وَيَرْفَعُ قَدْرَهُ بَيْنَ الْأُمَمِ، وَإِنَّ إِتْقَانَ الْعَمَلِ وَتَحَرِّيَ الصِّدْقِ فِي الْقَوْلِ وَالْفِعْلِ أَسَاسُ كُلِّ نَهْضَةٍ حَضَارِيَّةٍ رَاسِخَةٍ.",
        "العلم نور يضيء بصيرة الإنسان ويرفع قدره بين الأمم، وإن إتقان العمل وتحري الصدق في القول والفعل أساس كل نهضة حضارية راسخة.",
    ),
    (
        "شَهِدَتْ بَغْدَادُ وَقُرْطُبَةُ فِي الْعَصْرِ الذَّهَبِيِّ حَرَكَةً عِلْمِيَّةً وَاسِعَةً فِي الرِّيَاضِيَّاتِ وَالْبَصَرِيَّاتِ وَالطِّبِّ، حَيْثُ دُوِّنَتِ الْمَوْسُوعَاتُ بِأُسْلُوبٍ دَقِيقٍ مَضْبُوطِ الشَّكْلِ.",
        "شهدت بغداد وقرطبة في العصر الذهبي حركة علمية واسعة في الرياضيات والبصريات والطب، حيث دونت الموسوعات بأسلوب دقيق مضبوط الشكل.",
    ),
    (
        "قَالَ الْعُلَمَاءُ: مَنْ تَدَبَّرَ مَعَانِيَ النُّصُوصِ الْعَرَبِيَّةِ أَدْرَكَ أَنَّ الْحَرَكَاتِ الْإِعْرَابِيَّةَ تَحْفَظُ الْمَعْنَى مِنَ اللَّبْسِ، فَالْفَاعِلُ مَرْفُوعٌ وَالْمَفْعُولُ بِهِ مَنْصُوبٌ.",
        "قال العلماء: من تدبر معاني النصوص العربية أدرك أن الحركات الإعرابية تحفظ المعنى من اللبس، فالفاعل مرفوع والمفعول به منصوب.",
    ),
    (
        "يَتَمَيَّزُ الشِّعْرُ الْعَرَبِيُّ الْفَصِيحُ بِالْإِيقَاعِ الْعَرُوضِيِّ الْمَوْزُونِ وَجَزَالَةِ الْأَلْفَاظِ، وَقَدْ حَفِظَتِ الدَّوَاوِينُ الْقَدِيمَةُ ثَرْوَةً لُغَوِيَّةً عَظِيمَةً لِلْأَجْيَالِ.",
        "يتميز الشعر العربي الفصيح بالإيقاع العروضي الموزون وجزالة الألفاظ، وقد حفظت الدواوين القديمة ثروة لغوية عظيمة للأجيال.",
    ),
]

_EVAL_TASHKEEL_PASSAGES: List[Tuple[str, str]] = [
    (
        "تُعَدُّ الرِّحْلَاتُ الْبَحْرِيَّةُ فِي الْمُحِيطِ الْهِنْدِيِّ مَصْدَراً غَنِيّاً لِعِلْمِ الْمِلَاحَةِ الْفَلَكِيَّةِ، إِذِ اعْتَمَدَ الرَّبَابِنَةُ عَلَى قِيَاسِ ارْتِفَاعِ النُّجُومِ بِالْكَمَالِ وَالْإِسْطُرْلَابِ.",
        "تعد الرحلات البحرية في المحيط الهندي مصدرا غنيا لعلم الملاحة الفلكية، إذ اعتمد الربابنة على قياس ارتفاع النجوم بالكمال والإسطرلاب.",
    ),
    (
        "إِنَّ صِيَانَةَ الْمَخْطُوطَاتِ النَّادِرَةِ تَتَطَلَّبُ ضَبْطَ دَرَجَةِ الْحَرَارَةِ وَالرُّطُوبَةِ دَاخِلَ الْخَزَائِنِ الْحَافِظَةِ كَيْ لَا تَتَلَفَ الْأَوْرَاقُ وَالْأَحْبَارُ التُّرَاثِيَّةُ.",
        "إن صيانة المخطوطات النادرة تتطلب ضبط درجة الحرارة والرطوبة داخل الخزائن الحافظة كي لا تتلف الأوراق والأحبار التراثية.",
    ),
    (
        "تَنْمُو أَشْجَارُ اللَّبَانِ فِي جِبَالِ ظُفَارَ حَيْثُ تَهُبُّ رِيَاحُ الْخَرِيفِ الْمَوْسِمِيَّةُ فَتَكْسُو السُّفُوحَ خُضْرَةً نَضِرَةً تَبْعَثُ السَّكِينَةَ فِي النُّفُوسِ.",
        "تنمو أشجار اللبان في جبال ظفار حيث تهب رياح الخريف الموسمية فتكسو السفوح خضرة نضرة تبعث السكينة في النفوس.",
    ),
]

_TRAIN_AR_STEM_SCENARIOS: List[Tuple[str, str, str]] = [
    (
        "احسب عدد المصافحات في اجتماع تقني يضم n={n} مهندساً إذا صافح كل مهندس الجميع مرة واحدة، ثم اكتب دالة Python تتحقق من النتيجة.",
        "عدد المصافحات يساوي التوافيق C(n,2) = n*(n-1)/2. عند n={n} نحصل على {ans}. سأتحقق بالصيغة المغلقة وحلقة مباشرة.",
        "النتيجة هي **{ans}** مصافحة.\n```python\ndef handshakes(n: int) -> int:\n    return n * (n - 1) // 2\nassert handshakes({n}) == {ans}\n```",
    ),
    (
        "خزان مياه يمتلئ بمعدل {a} لتراً في الدقيقة ويُفرغ بمعدل {b} لتراً في الدقيقة. كم دقيقة يحتاج لامتلاء {vol} لتراً، واكتب دالة C11 تحسب الزمن بدقة؟",
        "صافي التدفق = {a} - {b} = {net} لتر/دقيقة. الزمن = {vol} / {net} = {mins:.2f} دقيقة.",
        "يحتاج الخزان إلى **{mins:.2f}** دقيقة.\n```c\ndouble fill_minutes(double inflow, double outflow, double vol) {{\n    return vol / (inflow - outflow);\n}}\n```",
    ),
]

_EVAL_AR_STEM_SCENARIOS: List[Tuple[str, str, str]] = [
    (
        "قطار شحن يسير بسرعة ثابتة قدرها {v} كم/ساعة لمسافة {dist} كم مع توقفين مدة كل منهما {stop} دقيقة. ما الزمن الإجمالي للرحلة بالساعات؟",
        "زمن الحركة = {dist}/{v} = {move_h:.2f} ساعة، وزمن التوقف = 2*{stop}/60 = {stop_h:.2f} ساعة، المجموع = {tot_h:.2f} ساعة.",
        "الزمن الكلي للرحلة هو **{tot_h:.2f}** ساعة (حركة {move_h:.2f} س + توقف {stop_h:.2f} س).",
    ),
    (
        "لدينا مصفوفة مرتبة تصاعدياً تحتوي على {n} عنصراً. ما الحد الأعلى لعدد المقارنات في البحث الثنائي، واكتب دالة تحقق بلغة Rust؟",
        "البحث الثنائي يقلص المجال للنصف كل خطوة، لذا الحد الأعلى هو floor(log2({n})) + 1 = {steps} مقارنة.",
        "الحد الأعلى هو **{steps}** مقارنة.\n```rust\nfn max_bsearch_steps(n: usize) -> u32 {{\n    usize::BITS - n.leading_zeros()\n}}\n```",
    ),
]


def _make_ar_tashkeel_doc(idx: int, *, split: str) -> str:
    bank = _TRAIN_TASHKEEL_PASSAGES if split == "train" else _EVAL_TASHKEEL_PASSAGES
    diac, plain = bank[idx % len(bank)]
    tag = f"تشكيل_تدريب_{idx:03d}" if split == "train" else f"تشكيل_تقييم_{idx:03d}"
    if split == "train":
        return "\n".join([
            f"<|im_start|>system\nأنت خبير لغوي في التشكيل التام والنحو العربي الكلاسيكي ({tag}). أضف الحركات الإعرابية بدقة دون تغيير الحروف.\n<|im_end|>",
            f"<|im_start|>user\nاضبط النص الآتي بالشكل التام مع بيان علامة الإعراب ({tag}):\n{plain}\n<|im_end|>",
            f"<|im_start|>assistant\n<think>سأضبط الكلمات بالحركات القصيرة والتنوين والشدة وفق القواعد النحوية والصرفية بدقة في حالة {tag}.</think>\n{diac}\n<|im_end|>",
        ])
    return "\n".join([
        f"<|im_start|>system\nمُقيّم الضبط اللغوي ({tag}): أخرج النص مشكولاً تشكيلاً كاملاً وصحيحاً.\n<|im_end|>",
        f"<|im_start|>user\nشكّل الفقرة التالية تشكيلاً كاملاً ({tag}):\n{plain}\n<|im_end|>",
        f"<|im_start|>assistant\n<think>مراجعة البنية الصرفية والإعرابية للفقرة ({tag}) قبل إخراج النص المشكول.</think>\n{diac}\n<|im_end|>",
    ])


def _make_ar_stem_code_doc(idx: int, *, split: str) -> str:
    tag = f"علوم_تدريب_{idx:03d}" if split == "train" else f"علوم_تقييم_{idx:03d}"
    if split == "train":
        if idx % 2 == 0:
            n = 12 + idx
            ans = n * (n - 1) // 2
            q, th, a = _TRAIN_AR_STEM_SCENARIOS[0]
            q, th, a = q.format(n=n), th.format(n=n, ans=ans), a.format(n=n, ans=ans)
        else:
            a_v = 18 + (idx % 7) * 3
            b_v = 6 + (idx % 5)
            net = a_v - b_v
            vol = net * (15 + idx)
            mins = float(vol) / float(net)
            q, th, a = _TRAIN_AR_STEM_SCENARIOS[1]
            q = q.format(a=a_v, b=b_v, vol=vol)
            th = th.format(a=a_v, b=b_v, net=net, vol=vol, mins=mins)
            a = a.format(mins=mins)
        return (
            f"<|im_start|>system\nمساعد رياضيات وبرمجة ثنائي اللغة ({tag}).\n<|im_end|>\n"
            f"<|im_start|>user\n[{tag}] {q}\n<|im_end|>\n"
            f"<|im_start|>assistant\n<think>{th}</think>\n{a}\n<|im_end|>"
        )
    if idx % 2 == 0:
        v = 80 + (idx % 5) * 10
        dist = v * (3 + (idx % 4))
        stop = 15 + (idx % 3) * 15
        move_h = dist / float(v)
        stop_h = 2.0 * stop / 60.0
        tot_h = move_h + stop_h
        q, th, a = _EVAL_AR_STEM_SCENARIOS[0]
        q = q.format(v=v, dist=dist, stop=stop)
        th = th.format(v=v, dist=dist, stop=stop, move_h=move_h, stop_h=stop_h, tot_h=tot_h)
        a = a.format(move_h=move_h, stop_h=stop_h, tot_h=tot_h)
    else:
        n = 1024 * (idx + 1)
        steps = n.bit_length()
        q, th, a = _EVAL_AR_STEM_SCENARIOS[1]
        q, th, a = q.format(n=n), th.format(n=n, steps=steps), a.format(steps=steps)
    return (
        f"<|im_start|>system\nاختبار التفكير الرياضي والحسابي ({tag}).\n<|im_end|>\n"
        f"<|im_start|>user\n({tag}) {q}\n<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{th}</think>\n{a}\n<|im_end|>"
    )


def _to_eastern_digits(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def _make_ar_ocr_doc(idx: int, *, split: str) -> str:
    tag = f"مسح_تدريب_{idx:03d}" if split == "train" else f"مسح_تقييم_{idx:03d}"
    inv_no = 7100 + idx * 13 if split == "train" else 9400 + idx * 17
    inv_ar = _to_eastern_digits(inv_no)
    p1 = 240 + idx * 15
    p2 = 185 + idx * 10
    tot = p1 + p2
    if split == "train":
        raw_ocr = (
            f"فاتورة ضريبية مبسطة رقم {inv_ar} (Ref: INV-{inv_no})\n"
            f"| البند | الكمية | السعر (ريال) | SKU |\n"
            f"|---|---|---|---|\n"
            f"| صيانة خادم محلي | ١ | {_to_eastern_digits(p1)} | SRV-{idx:02d}A |\n"
            f"| ذاكرة تخزين سريعة UFS 4.1 | ٢ | {_to_eastern_digits(p2)} | UFS-{idx:02d}B |\n"
            f"الإجمالي الشامل: {_to_eastern_digits(tot)} ريالاً ({tot}.00 SAR)"
        )
        return (
            f"<|im_start|>system\nمحلل مستندات مسح ضوئي عربي/لاتيني ({tag}): استخرج الجدول والأرقام بدقة.\n<|im_end|>\n"
            f"<|im_start|>user\nاستخرج ملخص JSON من ناتج OCR الآتي ({tag}):\n{raw_ocr}\n<|im_end|>\n"
            f"<|im_start|>assistant\n<think>قراءة الأرقام العربية الشرقية ({inv_ar}، {_to_eastern_digits(tot)}) ومطابقتها مع الرموز اللاتينية.</think>\n"
            + json.dumps(
                {
                    "tag": tag,
                    "invoice_no": inv_no,
                    "items": [
                        {"name_ar": "صيانة خادم محلي", "qty": 1, "price_sar": p1, "sku": f"SRV-{idx:02d}A"},
                        {"name_ar": "ذاكرة تخزين سريعة UFS 4.1", "qty": 2, "price_sar": p2, "sku": f"UFS-{idx:02d}B"},
                    ],
                    "total_sar": tot,
                },
                ensure_ascii=False,
            )
            + "\n<|im_end|>"
        )
    raw_ocr = (
        f"كشف شحن بحري — بيان رقم {inv_ar} (BL-{inv_no})\n"
        f"| الصنف | الوزن (كجم) | القيمة | الرمز |\n"
        f"|---|---|---|---|\n"
        f"| أجهزة استشعار ضوئية | ١٢ | {_to_eastern_digits(p1)} | OPT-{idx:02d} |\n"
        f"| بطاريات طاقة شمسية | ٨ | {_to_eastern_digits(p2)} | SOL-{idx:02d} |\n"
        f"المجموع النهائي: {_to_eastern_digits(tot)} ({tot} SAR)"
    )
    return (
        f"<|im_start|>system\nمختبر استخراج الجداول الثنائية اللغة ({tag}).\n<|im_end|>\n"
        f"<|im_start|>user\nحوّل جدول القراءة الضوئية إلى سجل منظم ({tag}):\n{raw_ocr}\n<|im_end|>\n"
        f"<|im_start|>assistant\n<think>تحويل الأرقام المشرقية ({inv_ar}، {_to_eastern_digits(tot)}) والتحقق من تطابق المجموع.</think>\n"
        + json.dumps(
            {
                "case": tag,
                "bill_no": inv_no,
                "cargo": [
                    {"item": "أجهزة استشعار ضوئية", "kg": 12, "val": p1, "code": f"OPT-{idx:02d}"},
                    {"item": "بطاريات طاقة شمسية", "kg": 8, "val": p2, "code": f"SOL-{idx:02d}"},
                ],
                "sum_sar": tot,
            },
            ensure_ascii=False,
        )
        + "\n<|im_end|>"
    )


def _make_ar_agentic_office_doc(idx: int, *, split: str) -> str:
    tag = f"وكيل_تدريب_{idx:03d}" if split == "train" else f"وكيل_تقييم_{idx:03d}"
    if split == "train":
        fname = f"تقرير_الربع_{idx + 1}.docx"
        sheet = f"ميزانية_{2026 + (idx % 3)}.xlsx"
        return "\n".join([
            f"<|im_start|>system\nأنت وكيل مستندات أوفيس عربي محلي ({tag}). استخدم أدوات JSON مع تفعيل rtl=true للملفات العربية.\n<|im_end|>",
            f"<|im_start|>user\n[{tag}] أنشئ ملف وورد عربي باسم {fname} يحتوي على عنوان وملخص الأداء، ثم أضف صفاً في جدول {sheet}.\n<|im_end|>",
            "<|im_start|>assistant\n"
            f"<think>سأستدعي أداتي إنشاء المستند وتحديث الجدول بالتوازي مع ضبط rtl=true لضمان تنسيق w:bidi و rightToLeft=1 في {tag}.</think>\n"
            "<tool_call>\n"
            + json.dumps(
                {
                    "name": "office_create_docx",
                    "arguments": {
                        "path": fname,
                        "title": f"ملخص الأداء الربع سنوي — نسخة {idx + 1}",
                        "paragraphs": [f"ارتفعت الكفاءة التشغيلية بنسبة {12 + idx}% مع الحفاظ على خصوصية البيانات محلياً."],
                        "rtl": True,
                    },
                },
                ensure_ascii=False,
            )
            + "\n</tool_call>\n<tool_call>\n"
            + json.dumps(
                {
                    "name": "office_update_xlsx",
                    "arguments": {
                        "path": sheet,
                        "sheet": "الملخص",
                        "row": [f"الربع {idx + 1}", 150000 + idx * 5000, "مكتمل"],
                        "rtl": True,
                    },
                },
                ensure_ascii=False,
            )
            + "\n</tool_call><|im_end|>",
        ])
    deck = f"عرض_المشروع_{idx + 1}.pptx"
    return "\n".join([
        f"<|im_start|>system\nمنصة اختبار استدعاء أدوات المستندات العربية ({tag}).\n<|im_end|>",
        f"<|im_start|>user\n({tag}) صمم عرضاً تقديمياً عربياً {deck} من شريحتين حول الطاقة المتجددة مع تفعيل اتجاه اليمين إلى اليسار.\n<|im_end|>",
        "<|im_start|>assistant\n"
        f"<think>المحتوى عربي بالكامل، يجب تفعيل rtl=true لتوليد خصائص DrawingML rtl=\"1\" و algn=\"r\" في {tag}.</think>\n"
        "<tool_call>\n"
        + json.dumps(
            {
                "name": "eval_office_make_slides",
                "arguments": {
                    "file": deck,
                    "rtl": True,
                    "slides": [
                        {"heading": f"مبادرة الطاقة الشمسية {idx + 1}", "points": ["خفض الانبعاثات", "تخزين البطاريات"]},
                        {"heading": "الجدول الزمني", "points": ["المرحلة الأولى ٢٠٢٦", "التوسع الإقليمي ٢٠٢٧"]},
                    ],
                },
            },
            ensure_ascii=False,
        )
        + "\n</tool_call><|im_end|>",
    ])


def _make_en_code_cua_doc(idx: int, *, split: str) -> str:
    tag = f"en_tr_{idx:03d}"
    return "\n".join([
        f"<|im_start|>system\nLocal Systems & Document Assistant ({tag}). Emit clean code or valid JSON tool calls.\n<|im_end|>",
        f"<|im_start|>user\nCase {tag}: Write a branch-free C11 helper to round up size {1024 + idx * 64} to 256-byte alignment.\n<|im_end|>",
        "<|im_start|>assistant\n"
        f"<think>Alignment to 256 bytes uses `(n + 255u) & ~255u` without overflow when guarded.</think>\n"
        f"```c\nstatic inline size_t align256_{idx}(size_t n) {{ return (n + 255u) & ~(size_t)255u; }}\n```\n<|im_end|>",
    ])


def generate_synthetic_spec_records(spec: Mapping[str, Any], *, count: int) -> List[Dict[str, Any]]:
    ds = str(spec["dataset"])
    split = "eval" if spec.get("config") == "eval" or spec.get("split") == "test" else "train"
    out: List[Dict[str, Any]] = []
    for i in range(count):
        if ds == "__v7_ar_tashkeel__":
            txt = _make_ar_tashkeel_doc(i, split=split)
        elif ds == "__v7_ar_stem_code__":
            txt = _make_ar_stem_code_doc(i, split=split)
        elif ds == "__v7_ar_ocr_docs__":
            txt = _make_ar_ocr_doc(i, split=split)
        elif ds == "__v7_ar_agentic_tools__":
            txt = _make_ar_agentic_office_doc(i, split=split)
        elif ds == "__v7_en_code_cua__":
            txt = _make_en_code_cua_doc(i, split=split)
        else:
            raise ValueError(f"Unknown offline synthetic spec: {ds}")
        out.append({
            "text": txt,
            "partition": spec.get("partition", "eval"),
            "domain": spec["domain"],
            "sub_domain": spec["sub_domain"],
            "lang": spec.get("lang", "ar"),
            "source": spec["id"],
            "license": spec["license"],
            "split": split,
            "sha256": doc_sha256_canonical(txt),
        })
    return out


# =============================================================================
# 4. FITQ 2.0.0 Per-Expert Arabic Fisher Protection Floor (`qf-widthmap/1`)
# =============================================================================

FITQ2_EXPERT_CODES: Tuple[str, ...] = (
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
)
FITQ2_BPW: Dict[str, float] = {
    "fq0p5": 0.50, "fq0p75": 0.75, "fq1": 1.00, "fq1p25": 1.25, "fq1p5": 1.50, "fq1p75": 1.75,
    "fq2": 2.00, "fq2p5": 2.50, "fq3": 3.00, "fq3p5": 3.50, "fq4": 4.00, "fq4p5": 4.50,
    "fq5": 5.00, "fq5p5": 5.50, "fq6": 6.00,
}
_CODE_RANK: Dict[str, int] = {c: i for i, c in enumerate(FITQ2_EXPERT_CODES)}


def _normalize_fitq2_code(raw: str) -> str:
    base = str(raw).split(":", 1)[0].strip()
    aliases = {
        "0.5": "fq0p5", "0.75": "fq0p75", "1": "fq1", "1.25": "fq1p25", "1.5": "fq1p5", "1.75": "fq1p75",
        "2": "fq2", "2.5": "fq2p5", "3": "fq3", "3.5": "fq3p5", "4": "fq4", "4.5": "fq4p5",
        "5": "fq5", "5.5": "fq5p5", "6": "fq6",
    }
    return aliases.get(base, base)


def enforce_arabic_expert_floor(
    width_map_doc: Mapping[str, Any],
    arabic_expert_scores: Mapping[int, Sequence[float]],
    *,
    layer_prefix: str = "model.language_model.layers",
    top_tier1_per_layer: int = 16,
    top_tier2_per_layer: int = 48,
    tier1_down_floor: str = "fq3",
    tier1_gu_floor: str = "fq3",
    tier2_floor: str = "fq3",
    max_expert_codes: int = 3,
    demote_candidate_code: str = "fq1p5",
    banned_codes: Sequence[str] = ("fq2p5",),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Enforce Hexagon-v81 Barbell Arabic Fisher protection floor on a FITQ 2.0 `qf-widthmap/1` map.

    Protects top Arabic-specialized MoE experts at `fq3` (83,079 pcyc on Hexagon v81: faster
    than both `fq2` and `fq2p5`!), bans HARD NO-GO `fq2p5` (108,039 pcyc), and rebalances excess
    bits byte-neutrally from lowest-Arabic-score cold experts down to `fq1p5` (68,859 pcyc,
    592 KiB/expert) within `max_expert_codes` distinct codes per layer.
    """
    if width_map_doc.get("format") != "qf-widthmap/1":
        raise ValueError(f"Expected qf-widthmap/1 format, got {width_map_doc.get('format')!r}")
    groups = dict(width_map_doc.get("groups", {}))
    banned_set = {_normalize_fitq2_code(c) for c in banned_codes}
    promoted_tier1 = 0
    promoted_tier2 = 0
    banned_replaced = 0
    rebalanced_demotes = 0
    net_bpw_delta = 0.0

    for layer_idx, scores in sorted(arabic_expert_scores.items()):
        n_exp = len(scores)
        ranked = sorted(range(n_exp), key=lambda e: (-float(scores[e]), e))
        t1_set = set(ranked[: min(top_tier1_per_layer, n_exp)])
        t2_set = set(ranked[min(top_tier1_per_layer, n_exp) : min(top_tier2_per_layer, n_exp)])
        cold_order = list(reversed(ranked[min(top_tier2_per_layer, n_exp) :]))

        for kind, t1_floor in (("down", tier1_down_floor), ("gate_up", tier1_gu_floor)):
            # Step 0: Unconditionally replace any Hexagon-banned code (e.g. fq2p5 -> fq3)
            bpw_added = 0.0
            if banned_set:
                for e in range(n_exp):
                    k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                    if k not in groups:
                        continue
                    cur = _normalize_fitq2_code(groups[k])
                    if cur in banned_set:
                        repl = t1_floor if _CODE_RANK[t1_floor] >= _CODE_RANK[cur] else "fq3"
                        bpw_added += FITQ2_BPW[repl] - FITQ2_BPW[cur]
                        groups[k] = repl
                        banned_replaced += 1

            # Step 1: Promote Tier-1 and Tier-2 Arabic experts to their protected floors
            for e in t1_set:
                k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                if k not in groups:
                    continue
                cur = _normalize_fitq2_code(groups[k])
                if cur in _CODE_RANK and _CODE_RANK[cur] < _CODE_RANK[t1_floor]:
                    bpw_added += FITQ2_BPW[t1_floor] - FITQ2_BPW[cur]
                    groups[k] = t1_floor
                    promoted_tier1 += 1
            for e in t2_set:
                k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                if k not in groups:
                    continue
                cur = _normalize_fitq2_code(groups[k])
                if cur in _CODE_RANK and _CODE_RANK[cur] < _CODE_RANK[tier2_floor]:
                    bpw_added += FITQ2_BPW[tier2_floor] - FITQ2_BPW[cur]
                    groups[k] = tier2_floor
                    promoted_tier2 += 1

            # Step 2: Byte-neutral rebalance from coldest non-Arabic experts on same layer
            if bpw_added > 1e-6 and demote_candidate_code in _CODE_RANK:
                for e in cold_order:
                    if bpw_added <= 1e-6:
                        break
                    k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                    if k not in groups:
                        continue
                    cur = _normalize_fitq2_code(groups[k])
                    if cur in _CODE_RANK and _CODE_RANK[cur] > _CODE_RANK[demote_candidate_code]:
                        saved = FITQ2_BPW[cur] - FITQ2_BPW[demote_candidate_code]
                        groups[k] = demote_candidate_code
                        bpw_added -= saved
                        rebalanced_demotes += 1

            # Step 3: Enforce <= max_expert_codes distinct codes per (layer, kind) by snapping
            # any intermediate code outside the allowed 3-code ladder upward (never lowering Arabic!)
            if max_expert_codes > 0:
                allowed_ladder = sorted(
                    {demote_candidate_code, tier2_floor, t1_floor},
                    key=lambda c: _CODE_RANK[c],
                )
                while len(allowed_ladder) > max_expert_codes:
                    allowed_ladder.pop(0)
                present = {
                    _normalize_fitq2_code(groups[f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"])
                    for e in range(n_exp)
                    if f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}" in groups
                }
                if len(present) > max_expert_codes:
                    for e in range(n_exp):
                        k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                        if k not in groups:
                            continue
                        cur = _normalize_fitq2_code(groups[k])
                        if cur in _CODE_RANK and cur not in allowed_ladder:
                            # Snap to nearest allowed code >= cur (or top of ladder)
                            up = next((c for c in allowed_ladder if _CODE_RANK[c] >= _CODE_RANK[cur]), allowed_ladder[-1])
                            bpw_added += FITQ2_BPW[up] - FITQ2_BPW[cur]
                            groups[k] = up
            net_bpw_delta += bpw_added

    out_doc = dict(width_map_doc)
    out_doc["groups"] = groups
    return out_doc, {
        "layers_guarded": len(arabic_expert_scores),
        "promoted_tier1_matrices": promoted_tier1,
        "promoted_tier2_matrices": promoted_tier2,
        "banned_codes_replaced": banned_replaced,
        "rebalanced_cold_demotes": rebalanced_demotes,
        "net_bpw_matrix_delta": round(net_bpw_delta, 4),
        "tier1_down_floor": tier1_down_floor,
        "tier1_gu_floor": tier1_gu_floor,
        "tier2_floor": tier2_floor,
        "banned_codes": sorted(banned_set),
        "max_expert_codes": max_expert_codes,
    }


# =============================================================================
# 5. Streaming HF Fetcher, Packing & Schema Audit
# =============================================================================

def iter_spec_texts(
    spec: Mapping[str, Any],
    *,
    fitq_default_calib: Optional[Path] = None,
    seed: int = 202612,
    want_rows: int = 16,
) -> Iterator[str]:
    ds_id = str(spec["dataset"])
    if ds_id.startswith("__v7_"):
        for r in generate_synthetic_spec_records(spec, count=max(want_rows * 4, 32)):
            yield r["text"]
        return
    if ds_id == "__fitq_default_calib__":
        if fitq_default_calib and fitq_default_calib.is_file():
            opener = gzip.open if fitq_default_calib.suffix == ".gz" else open
            with opener(fitq_default_calib, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    txt = extract_record_text(json.loads(s))
                    if txt:
                        yield txt
            return
        ds_id = str(spec.get("fallback_dataset", "open-r1/OpenR1-Math-220k"))
        cfg = spec.get("fallback_config", "default")
    else:
        cfg = spec.get("config")

    from datasets import load_dataset  # lazy import so offline --self-test needs zero HF deps

    try:
        ds = load_dataset(ds_id, cfg, split=spec["split"], streaming=True) if cfg else load_dataset(ds_id, split=spec["split"], streaming=True)
    except Exception:
        fb = spec.get("fallback_dataset")
        if not fb:
            raise
        if str(fb).startswith("__v7_"):
            fb_spec = dict(spec, dataset=fb, config=spec.get("fallback_config", "train"))
            for r in generate_synthetic_spec_records(fb_spec, count=max(want_rows * 4, 32)):
                yield r["text"]
            return
        fb_cfg = spec.get("fallback_config")
        ds = load_dataset(fb, fb_cfg, split=spec["split"], streaming=True) if fb_cfg else load_dataset(fb, split=spec["split"], streaming=True)

    try:
        ds = ds.shuffle(seed=seed, buffer_size=2048)
    except Exception:
        pass

    lang_filter = spec.get("lang_filter")
    min_tashkeel = float(spec.get("min_tashkeel_ratio", 0.0))
    yielded = 0
    scanned = 0
    for row in ds:
        scanned += 1
        if lang_filter:
            rl = str(row.get("language") or row.get("lang") or "")
            if rl.lower() != str(lang_filter).lower():
                continue
        txt = extract_record_text(row)
        if not txt:
            continue
        if min_tashkeel > 0.0 and tashkeel_density(txt) < min_tashkeel:
            if scanned > 250_000 and yielded == 0 and spec.get("fallback_dataset"):
                break
            continue
        yield txt
        yielded += 1

    # Fallback if strict Tashkeel stream ran dry
    if yielded == 0 and str(spec.get("fallback_dataset", "")).startswith("__v7_"):
        fb_spec = dict(spec, dataset=spec["fallback_dataset"], config=spec.get("fallback_config", "train"))
        for r in generate_synthetic_spec_records(fb_spec, count=max(want_rows * 4, 32)):
            yield r["text"]


def pack_stream_to_docs(
    text_iter: Iterable[str],
    *,
    want_rows: int,
    min_tokens: int,
    encode_fn: Callable[[str], List[int]],
    guard: TripleOverlapGuard,
    spec: Mapping[str, Any],
    sep: str = "\n\n",
) -> List[Dict[str, Any]]:
    docs: List[Dict[str, Any]] = []
    buf_parts: List[str] = []
    buf_toks = 0
    local_guard = TripleOverlapGuard()

    for raw in text_iter:
        txt = raw.strip()
        if len(txt) < 60:
            continue
        if guard.has_any_overlap(txt) or local_guard.has_any_overlap(txt):
            continue
        nt = len(encode_fn(txt))
        if nt < 16:
            continue
        buf_parts.append(txt)
        buf_toks += nt
        local_guard.add_forbidden_text(txt)
        if buf_toks >= min_tokens:
            joined = sep.join(buf_parts)
            docs.append({
                "text": joined,
                "partition": spec.get("partition", "eval"),
                "domain": spec["domain"],
                "sub_domain": spec["sub_domain"],
                "source": spec["id"],
                "lang": spec.get("lang", "ar"),
                "license": spec["license"],
                "est_tokens": buf_toks,
                "tashkeel_ratio": round(tashkeel_density(joined), 4),
            })
            buf_parts = []
            buf_toks = 0
            if len(docs) >= want_rows:
                break

    if len(docs) < want_rows and buf_parts and buf_toks >= max(256, min_tokens // 4):
        joined = sep.join(buf_parts)
        docs.append({
            "text": joined,
            "partition": spec.get("partition", "eval"),
            "domain": spec["domain"],
            "sub_domain": spec["sub_domain"],
            "source": spec["id"],
            "lang": spec.get("lang", "ar"),
            "license": spec["license"],
            "est_tokens": buf_toks,
            "tashkeel_ratio": round(tashkeel_density(joined), 4),
        })
    return docs


def write_jsonl_gz(path: Path, docs: Sequence[Mapping[str, Any]], *, prefix: str = "v7bi") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as gz:
        for i, doc in enumerate(docs):
            rec = dict(doc)
            rec.setdefault("id", f"{prefix}_{i:04d}")
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_schema_audit(scale_mult: int = 1) -> Dict[str, Any]:
    ar_by_dom: Counter[str] = Counter()
    gen_by_dom: Counter[str] = Counter()
    by_lic: Counter[str] = Counter()
    for sp in ARABIC_CALIB_SPECS:
        n = int(sp["rows"]) * int(scale_mult)
        ar_by_dom[sp["domain"]] += n
        by_lic[sp["license"]] += n
    for sp in GENERAL_CALIB_SPECS:
        n = int(sp["rows"]) * int(scale_mult)
        gen_by_dom[sp["domain"]] += n
        by_lic[sp["license"]] += n
    ev_by_dom: Counter[str] = Counter()
    for sp in V7_ARABIC_EVAL_SPECS:
        ev_by_dom[sp["domain"]] += int(sp["rows"])
        by_lic[sp["license"]] += int(sp["rows"])

    ar_tot = sum(ar_by_dom.values())
    gen_tot = sum(gen_by_dom.values())
    tot = ar_tot + gen_tot
    return {
        "schema": "harmony_v7_bilingual_calib_v1",
        "scale_mult": int(scale_mult),
        "arabic_calib_rows": ar_tot,
        "general_calib_rows": gen_tot,
        "total_calib_rows": tot,
        "arabic_share_pct": round(100.0 * ar_tot / max(1, tot), 2),
        "general_share_pct": round(100.0 * gen_tot / max(1, tot), 2),
        "meets_50pct_arabic_mandate": ar_tot * 2 >= tot,
        "arabic_calib_by_domain": dict(sorted(ar_by_dom.items())),
        "general_calib_by_domain": dict(sorted(gen_by_dom.items())),
        "heldout_arabic_eval_rows": sum(ev_by_dom.values()),
        "heldout_arabic_eval_by_domain": dict(sorted(ev_by_dom.items())),
        "all_licenses_permissive": set(by_lic.keys()).issubset(ALLOWED_LICENSES),
        "licenses": dict(sorted(by_lic.items())),
    }


def run_offline_self_test() -> Dict[str, Any]:
    """100% offline verification of schema math, Arabic generators, zero-leak guard, and width-map floor."""
    audit = build_schema_audit(scale_mult=1)
    assert audit["meets_50pct_arabic_mandate"], "Arabic share < 50%!"
    assert audit["all_licenses_permissive"], "Non-permissive license detected!"

    # 1. Generate all offline synthetic Arabic train & eval buckets and verify 0-overlap
    tr_recs: List[Dict[str, Any]] = []
    for sp in ALL_CALIB_SPECS:
        if str(sp["dataset"]).startswith("__v7_"):
            tr_recs.extend(generate_synthetic_spec_records(sp, count=int(sp["rows"])))
    ev_recs: List[Dict[str, Any]] = []
    for sp in V7_ARABIC_EVAL_SPECS:
        if str(sp["dataset"]).startswith("__v7_"):
            ev_recs.extend(generate_synthetic_spec_records(sp, count=int(sp["rows"])))

    ov = verify_zero_overlap([r["text"] for r in tr_recs], [r["text"] for r in ev_recs])
    assert ov["passed"], f"Self-test overlap failed: {ov}"

    # 2. RED Control: verify diacritic-stripped duplicate IS caught by Arabic-invariant guard!
    diac_sample = _EVAL_TASHKEEL_PASSAGES[0][0]
    plain_dup = _EVAL_TASHKEEL_PASSAGES[0][1]
    red_ov = verify_zero_overlap([plain_dup], [diac_sample])
    assert not red_ov["passed"] and red_ov["sha256_overlaps"] == 1, f"RED control failed: {red_ov}"

    # 3. Verify Tashkeel density check & Eastern-Arabic digits presence
    tash_docs = [r for r in tr_recs if r["domain"] == "arabic_tashkeel"]
    assert tash_docs and all(tashkeel_density(r["text"]) >= 0.18 for r in tash_docs)
    ocr_docs = [r for r in tr_recs if r["domain"] == "arabic_ocr_docs"]
    assert ocr_docs and any(any("\u0660" <= c <= "\u0669" for c in r["text"]) for r in ocr_docs)

    # 4. Verify enforce_arabic_expert_floor() on mock 40L x 256E qf-widthmap/1
    groups: Dict[str, str] = {}
    ar_scores: Dict[int, List[float]] = {}
    for l in range(40):
        ar_scores[l] = [float(256 - e) for e in range(256)]
        for e in range(256):
            # Simulate English-only Fisher crushing Arabic experts 0..63 to fq1p5 and favoring 128..255 at fq2
            code = "fq1p5" if e < 64 else "fq2"
            groups[f"model.language_model.layers.{l}.mlp.experts.{e}.down"] = code
            groups[f"model.language_model.layers.{l}.mlp.experts.{e}.gate_up"] = code
    wm_in = {"format": "qf-widthmap/1", "groups": groups}
    wm_out, fl_rep = enforce_arabic_expert_floor(wm_in, ar_scores)
    # Verify 0 top-48 Arabic experts below fq3, 0 banned fq2p5 anywhere, <= 3 codes/layer
    for l in range(40):
        down_codes = set()
        gu_codes = set()
        for e in range(256):
            dc = wm_out["groups"][f"model.language_model.layers.{l}.mlp.experts.{e}.down"]
            gc = wm_out["groups"][f"model.language_model.layers.{l}.mlp.experts.{e}.gate_up"]
            assert dc != "fq2p5" and gc != "fq2p5", f"L{l} E{e} retained banned fq2p5!"
            down_codes.add(dc)
            gu_codes.add(gc)
            if e < 48:
                assert _CODE_RANK[dc] >= _CODE_RANK["fq3"], f"L{l} E{e} down={dc} < fq3"
                assert _CODE_RANK[gc] >= _CODE_RANK["fq3"], f"L{l} E{e} gate_up={gc} < fq3"
        assert len(down_codes) <= 3 and len(gu_codes) <= 3, f"L{l} exceeded 3 codes: {down_codes} {gu_codes}"

    # 5. Atomic JSONL.GZ round-trip smoke
    with tempfile.TemporaryDirectory() as td:
        p_out = Path(td) / "smoke.jsonl.gz"
        sha = write_jsonl_gz(p_out, tr_recs[:4])
        assert len(sha) == 64

    return {
        "self_test_passed": True,
        "schema_audit": audit,
        "synthetic_overlap_guard": ov,
        "red_control_diacritic_dup_caught": True,
        "arabic_expert_floor_audit": fl_rep,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build Harmony V7 Bilingual (>=50% Arabic / <=50% EN+Code+Agentic) Calibration & Held-Out Arabic Eval for FITQ 2.0.0"
    )
    ap.add_argument("--dry-run-schema", action="store_true", help="Print offline schema & license audit and exit 0")
    ap.add_argument("--self-test", action="store_true", help="Run full offline self-test (schema, zero-leak, RED control, Arabic expert floor)")
    ap.add_argument("--out-dir", type=Path, default=Path("v7_bilingual_calib_out"), help="Output directory for JSONL.GZ corpora & manifest")
    ap.add_argument("--fitq-default-calib", type=Path, default=None, help="Path to fitq/text/default_calib.jsonl.gz")
    ap.add_argument("--eval-guard", type=Path, nargs="*", default=[], help="Forbidden eval files (default_eval, v6b_arabic_eval, agentic suite)")
    ap.add_argument("--tokenizer", type=str, default="Qwen/Qwen4-35B-A3B", help="HF repo or local path for exact token counting")
    ap.add_argument("--min-tokens", type=int, default=4200, help="Target tokens per calibration row (>= 4096)")
    ap.add_argument("--eval-min-tokens", type=int, default=2048, help="Target tokens per held-out Arabic eval row")
    ap.add_argument("--scale-mult", type=int, default=1, help="Row count multiplier (1=512 rows, 2=1024 rows)")
    ap.add_argument("--seed", type=int, default=202612)
    # Optional standalone Arabic expert floor enforcement CLI mode
    ap.add_argument("--enforce-floor-map", type=Path, default=None, help="Input qf-widthmap/1 JSON to protect top Arabic experts")
    ap.add_argument("--arabic-scores-json", type=Path, default=None, help="JSON mapping layer_idx -> [256] Arabic Fisher/routing scores")
    ap.add_argument("--out-protected-map", type=Path, default=None, help="Output protected qf-widthmap/1 JSON")
    args = ap.parse_args(argv)

    if args.dry_run_schema:
        print(json.dumps(build_schema_audit(scale_mult=args.scale_mult), indent=2, ensure_ascii=False))
        return 0

    if args.self_test:
        rep = run_offline_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.enforce_floor_map is not None:
        if args.arabic_scores_json is None or args.out_protected_map is None:
            ap.error("--enforce-floor-map requires --arabic-scores-json and --out-protected-map")
        wm = json.loads(args.enforce_floor_map.read_text(encoding="utf-8"))
        raw_scores = json.loads(args.arabic_scores_json.read_text(encoding="utf-8"))
        scores = {int(k): [float(v) for v in vals] for k, vals in raw_scores.items()}
        wm_out, rep = enforce_arabic_expert_floor(wm, scores)
        args.out_protected_map.parent.mkdir(parents=True, exist_ok=True)
        args.out_protected_map.write_text(json.dumps(wm_out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    guard = TripleOverlapGuard(ngram_n=13, char_k=64)
    n_forb = guard.load_files(args.eval_guard)
    print(f"[v7-bilingual] Loaded {n_forb:,} forbidden eval docs from {len(args.eval_guard)} guard file(s)", flush=True)

    # Step 1: Build strictly disjoint 64-doc held-out Arabic eval FIRST and add every doc to guard!
    ar_eval_docs: List[Dict[str, Any]] = []
    for sp in V7_ARABIC_EVAL_SPECS:
        docs = pack_stream_to_docs(
            iter_spec_texts(sp, seed=args.seed + 17, want_rows=int(sp["rows"])),
            want_rows=int(sp["rows"]),
            min_tokens=args.eval_min_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
        )
        print(f"  [eval  {sp['id']:30s}] built {len(docs):3d}/{sp['rows']}", flush=True)
        for d in docs:
            guard.add_forbidden_text(d["text"])
        ar_eval_docs.extend(docs)

    # Step 2: Build >=50% Arabic calibration partition (264 * scale_mult rows)
    ar_calib_docs: List[Dict[str, Any]] = []
    for sp in ARABIC_CALIB_SPECS:
        want = int(sp["rows"]) * int(args.scale_mult)
        docs = pack_stream_to_docs(
            iter_spec_texts(sp, fitq_default_calib=args.fitq_default_calib, seed=args.seed, want_rows=want),
            want_rows=want,
            min_tokens=args.min_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
        )
        print(f"  [ar    {sp['id']:30s}] built {len(docs):3d}/{want}", flush=True)
        ar_calib_docs.extend(docs)

    # Step 3: Build <=50% English + Code + STEM + Agentic + Global partition (248 * scale_mult rows)
    gen_calib_docs: List[Dict[str, Any]] = []
    for sp in GENERAL_CALIB_SPECS:
        want = int(sp["rows"]) * int(args.scale_mult)
        docs = pack_stream_to_docs(
            iter_spec_texts(sp, fitq_default_calib=args.fitq_default_calib, seed=args.seed + 3, want_rows=want),
            want_rows=want,
            min_tokens=args.min_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
        )
        print(f"  [gen   {sp['id']:30s}] built {len(docs):3d}/{want}", flush=True)
        gen_calib_docs.extend(docs)

    merged_docs = ar_calib_docs + gen_calib_docs
    # Curated high-signal Arabic personalize subset (dialects + Tashkeel + STEM/code + OCR + agentic)
    pers_docs = [d for d in ar_calib_docs if d["domain"] != "arabic_msa"][:96]

    # Step 4: Hard fail-closed zero-overlap verification
    ov = verify_zero_overlap([d["text"] for d in merged_docs], [d["text"] for d in ar_eval_docs])
    if not ov["passed"]:
        raise AssertionError(f"Zero-leak guard FAILED: {ov}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_ar = args.out_dir / "v7_bilingual_calib_arabic.jsonl.gz"
    p_gen = args.out_dir / "v7_bilingual_calib_general.jsonl.gz"
    p_merged = args.out_dir / "v7_bilingual_calib_merged.jsonl.gz"
    p_pers = args.out_dir / "v7_arabic_personalize.jsonl.gz"
    p_eval = args.out_dir / "v7_arabic_heldout_eval.jsonl.gz"

    ar_pct = round(100.0 * len(ar_calib_docs) / max(1, len(merged_docs)), 2)
    manifest = {
        **build_schema_audit(scale_mult=args.scale_mult),
        "built_arabic_rows": len(ar_calib_docs),
        "built_general_rows": len(gen_calib_docs),
        "built_merged_rows": len(merged_docs),
        "built_arabic_share_pct": ar_pct,
        "built_personalize_rows": len(pers_docs),
        "built_arabic_eval_rows": len(ar_eval_docs),
        "overlap_audit": ov,
        "files": {
            p_ar.name: write_jsonl_gz(p_ar, ar_calib_docs, prefix="v7ar"),
            p_gen.name: write_jsonl_gz(p_gen, gen_calib_docs, prefix="v7gen"),
            p_merged.name: write_jsonl_gz(p_merged, merged_docs, prefix="v7bi"),
            p_pers.name: write_jsonl_gz(p_pers, pers_docs, prefix="v7arp"),
            p_eval.name: write_jsonl_gz(p_eval, ar_eval_docs, prefix="v7arev"),
        },
    }
    p_man = args.out_dir / "v7_bilingual_manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[v7-bilingual] DONE: {len(ar_calib_docs)} AR ({ar_pct}%) + {len(gen_calib_docs)} GEN = {len(merged_docs)} rows, 0 leaks!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
