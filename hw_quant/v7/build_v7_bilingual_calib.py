#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_v7_bilingual_calib.py — Harmony V7 Bilingual (>=50% Arabic / <=50% EN+Code+Agentic)
Calibration, Disjoint Arabic Eval Suite, & Per-Expert Arabic Fisher Floor Builder for FITQ 2.0.0.

Solves V6-B's Arabic MoE expert starvation (V6-B used only 18/256 = 7.0% Arabic calibration rows,
resulting in Held-Out Arabic KL = 0.1787 vs 0.0839 pooled and Arabic-MMLU -2.46 pp vs BF16) and
prevents FITQ 2.0's aggressive `fq0p5..fq1p75` routed-expert codes from crushing Arabic experts.

Emits strictly disjoint, permissive-license (Apache-2.0 / MIT / CC-BY-SA / ODC-BY / CC0)
artifacts natively consumable by `Morrowmake/fitq@v2.0.0` in **unpacked `single-doc` mode**
(default `scale_mult=3` -> **`1,536` rows**: `792` Arabic `51.56%` + `744` General `48.44%`):

  - **Zero GDN Seam Pollution (`--pack-mode single-doc`):** Emits one coherent document per JSONL
    row (never stitching unrelated documents with `\\n\\n`), and emits structured `"messages"` JSONL
    for chat / STEM / OCR / Arabic tool-calling rows so FITQ 2.0 applies exact assistant-only
    `kl_mask` and preserves 30/40 Gated DeltaNet recurrent states.
  - **Zero MoE `coverage_rows` English Backfill (`>= 1,536` rows):** Supplies `>= 1,536` custom
    bilingual rows (`scale_mult=3` default) so FITQ 2.0's MoE routed-expert `H_in` coverage pool
    never falls back to English-heavy `default_calib.jsonl.gz`.
  - **No Duplicate Arabic `--personalize` Pass by Default:** Balances Arabic and General cleanly
    via `--calib` + `--domain-weights` without triple-counting Arabic (`--emit-legacy-personalize`
    opt-in only).
  - **U-Shaped Hexagon-Barbell `enforce_arabic_expert_floor()`:** Protects early (`L0..L7`) and
    late (`L32..L39`) language-specific Arabic experts + middle (`L8..L31`) cross-lingual shared
    experts inside `{fq1p5, fq3, fq4}` (banning HARD NO-GO `fq2p5`), NEVER demoting `fq4` experts
    or hot English/Code experts, rebalancing ONLY from globally coldest `(max(norm_ar, norm_gen))`
    experts while honoring configurable 8 GB `max_fq3_share` (`~12.5%..25%`).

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
# 1. Permissive License Gate & Bilingual 512-Base (1,536 @ 3x) Calibration Spec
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

# Exact 264-base-row Arabic calibration partition (264/512 = 51.56% >= 50.0%; 792 rows at 3x!)
ARABIC_CALIB_SPECS: List[Dict[str, Any]] = [
    # 1. MSA Prose, News & Encyclopedic (64 base rows = 12.50%)
    {
        "id": "ar_msa_fineweb2",
        "partition": "arabic",
        "domain": "arabic_msa",
        "sub_domain": "arabic_msa_prose",
        "lang": "arb",
        "rows": 40,
        "min_doc_tokens": 192,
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
        "min_doc_tokens": 192,
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.ar",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    # 2. Saudi / Gulf / Hijazi / Iraqi Dialects (40 base rows = 7.81%)
    {
        "id": "ar_dialect_saudi_najdi",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_saudi_najdi",
        "lang": "ars",
        "rows": 16,
        "min_doc_tokens": 128,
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
        "rows": 8,
        "min_doc_tokens": 128,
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
        "min_doc_tokens": 128,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "afb_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ars_Arab",
        "license": "odc-by",
    },
    {
        "id": "ar_dialect_iraqi",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_iraqi",
        "lang": "acm",
        "rows": 8,
        "min_doc_tokens": 128,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "acm_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ars_Arab",
        "license": "odc-by",
    },
    # 3. Egyptian / Levantine / Maghrebi Dialects (48 base rows = 9.38%)
    {
        "id": "ar_dialect_egyptian",
        "partition": "arabic",
        "domain": "arabic_dialect",
        "sub_domain": "arabic_egyptian",
        "lang": "arz",
        "rows": 16,
        "min_doc_tokens": 128,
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
        "min_doc_tokens": 128,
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
        "min_doc_tokens": 128,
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
        "min_doc_tokens": 128,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "aeb_Arab",
        "split": "train",
        "fallback_dataset": "HuggingFaceFW/fineweb-2",
        "fallback_config": "ary_Arab",
        "license": "odc-by",
    },
    # 4. Classical Arabic & Dense Tashkeel Diacritized Text (32 base rows = 6.25%)
    {
        "id": "ar_classical_tashkeel_web",
        "partition": "arabic",
        "domain": "arabic_tashkeel",
        "sub_domain": "arabic_classical_tashkeel",
        "lang": "ar",
        "rows": 24,
        "min_doc_tokens": 128,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "train",
        "min_tashkeel_ratio": 0.12,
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
        "min_doc_tokens": 48,
        "dataset": "__v7_ar_tashkeel__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 5. Arabic STEM, Math & Coding (32 base rows = 6.25%, real permissive HF + unique synth)
    {
        "id": "ar_aya_instruction_stem",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_chat_stem",
        "lang": "ar",
        "rows": 8,
        "min_doc_tokens": 48,
        "dataset": "CohereLabs/aya_dataset",
        "config": "default",
        "split": "train",
        "lang_codes": ["arb", "arz", "ary"],
        "lang_names": ["Standard Arabic", "Egyptian Arabic", "Moroccan Arabic", "Arabic"],
        "fallback_dataset": "__v7_ar_stem_code__",
        "fallback_config": "train",
        "license": "apache-2.0",
    },
    {
        "id": "ar_cidar_instruction",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_instruction_qa",
        "lang": "ar",
        "rows": 6,
        "min_doc_tokens": 48,
        "dataset": "arbml/CIDAR",
        "config": "default",
        "split": "train",
        "fallback_dataset": "__v7_ar_stem_code__",
        "fallback_config": "train",
        "license": "apache-2.0",
    },
    {
        "id": "ar_math_reasoning_synth",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_math_cot_synth",
        "lang": "ar",
        "rows": 8,
        "min_doc_tokens": 64,
        "dataset": "oddadmix/arabic-math-reasoning-synth",
        "config": None,
        "split": "train",
        "fallback_dataset": "__v7_ar_stem_code__",
        "fallback_config": "train",
        "license": "apache-2.0",
    },
    {
        "id": "ar_gsm8k_train",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_gsm8k_train",
        "lang": "ar",
        "rows": 6,
        "min_doc_tokens": 48,
        "dataset": "Omartificial-Intelligence-Space/Arabic-gsm8k",
        "config": None,
        "split": "train",
        "fallback_dataset": "__v7_ar_stem_code__",
        "fallback_config": "train",
        "license": "mit",
    },
    {
        "id": "ar_stem_math_code_reasoning",
        "partition": "arabic",
        "domain": "arabic_stem_code",
        "sub_domain": "arabic_math_code_think",
        "lang": "ar",
        "rows": 4,
        "min_doc_tokens": 48,
        "dataset": "__v7_ar_stem_code__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 6. Arabic OCR, Noisy Documents, RTL Tables & Eastern-Arabic Digits (20 base rows = 3.91%)
    {
        "id": "ar_ocr_noisy_docs_tables",
        "partition": "arabic",
        "domain": "arabic_ocr_docs",
        "sub_domain": "arabic_ocr_rtl_tables_digits",
        "lang": "ar",
        "rows": 20,
        "min_doc_tokens": 48,
        "dataset": "__v7_ar_ocr_docs__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # 7. Arabic JSON Tool-Calling, Office OOXML RTL & <think> Agentic Traces (28 base rows = 5.47%)
    {
        "id": "ar_agentic_json_office_tools",
        "partition": "arabic",
        "domain": "arabic_agentic",
        "sub_domain": "arabic_json_office_rtl_tools",
        "lang": "ar",
        "rows": 28,
        "min_doc_tokens": 48,
        "dataset": "__v7_ar_agentic_tools__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
]

# Exact 248-base-row English + Code + Math + Agentic + Global Multilingual partition (48.44% <= 50.0%; 744 rows at 3x!)
GENERAL_CALIB_SPECS: List[Dict[str, Any]] = [
    {
        "id": "fitq2_default_7domain_core",
        "partition": "general",
        "domain": "general_core",
        "sub_domain": "fitq2_v5_default_core",
        "lang": "en",
        "rows": 120,
        "min_doc_tokens": 64,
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
        "min_doc_tokens": 96,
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
        "min_doc_tokens": 48,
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
        "min_doc_tokens": 192,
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
        "min_doc_tokens": 192,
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
        "min_doc_tokens": 48,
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
        "min_doc_tokens": 48,
        "dataset": "__v7_en_code_cua__",
        "config": "train",
        "split": "train",
        "license": "apache-2.0",
    },
    # Global Multilingual Preserve (32 base rows across 6 non-AR languages so AR boost never harms global)
    *[
        {
            "id": f"global_fw2_{lg}",
            "partition": "general",
            "domain": "global_multilingual",
            "sub_domain": f"multilingual_{lg}",
            "lang": lg,
            "rows": n_rows,
            "min_doc_tokens": 128,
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
        "min_doc_tokens": 128,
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
        "min_doc_tokens": 96,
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
        "min_doc_tokens": 96,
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
        "min_doc_tokens": 96,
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
        "min_doc_tokens": 96,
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
        "min_doc_tokens": 48,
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
        "min_doc_tokens": 48,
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
        "min_doc_tokens": 48,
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
        "min_doc_tokens": 48,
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


def strip_tashkeel(text: str) -> str:
    """Remove Arabic harakat/tashkeel marks cleanly while preserving letters and punctuation."""
    return _AR_TASHKEEL_RE.sub("", text)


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


def messages_to_chatml(messages: Sequence[Mapping[str, Any]]) -> str:
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role", "user")).strip()
        cnt = str(m.get("content", "")).strip()
        if cnt:
            parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
    return "\n".join(parts)


def extract_record_messages_or_text(rec: Mapping[str, Any]) -> Tuple[Optional[List[Dict[str, str]]], str]:
    """Extract structured `messages` (preferred by FITQ 2.0) and rendered UTF-8 text from any HF/JSONL row."""
    if isinstance(rec.get("messages"), list) and rec["messages"]:
        msgs = [
            {"role": str(m.get("role", "user")).strip(), "content": str(m.get("content", "")).strip()}
            for m in rec["messages"]
            if isinstance(m, Mapping) and str(m.get("content", "")).strip()
        ]
        if msgs:
            return msgs, messages_to_chatml(msgs)
    if isinstance(rec.get("conversations"), list) and rec["conversations"]:
        role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}
        msgs = []
        for c in rec["conversations"]:
            if isinstance(c, Mapping):
                cnt = str(c.get("value") or c.get("content") or "").strip()
                if cnt:
                    rl = role_map.get(str(c.get("from") or c.get("role") or "user").lower(), "user")
                    msgs.append({"role": rl, "content": cnt})
        if msgs:
            return msgs, messages_to_chatml(msgs)
    inp = (
        rec.get("inputs")
        or rec.get("instruction")
        or rec.get("prompt")
        or rec.get("question")
        or rec.get("problem")
        or ""
    )
    tgt = (
        rec.get("targets")
        or rec.get("output")
        or rec.get("response")
        or rec.get("answer")
        or rec.get("solution")
        or rec.get("code")
        or ""
    )
    reasoning = rec.get("reasoning") or rec.get("thinking") or rec.get("thought") or ""
    if inp and tgt:
        asst = f"<think>{str(reasoning).strip()}</think>\n{str(tgt).strip()}" if str(reasoning).strip() else str(tgt).strip()
        msgs = [
            {"role": "user", "content": str(inp).strip()},
            {"role": "assistant", "content": asst},
        ]
        return msgs, messages_to_chatml(msgs)
    if isinstance(rec.get("text"), str) and rec["text"].strip():
        return None, rec["text"].strip()
    if isinstance(rec.get("content"), str) and rec["content"].strip():
        return None, rec["content"].strip()
    if inp:
        return None, str(inp).strip()
    return None, ""


def extract_record_text(rec: Mapping[str, Any]) -> str:
    """Extract clean UTF-8 text from any standard HF / FITQ 2.0 / ShareGPT JSONL record."""
    _msgs, txt = extract_record_messages_or_text(rec)
    return txt


def record_matches_lang_filter(row: Mapping[str, Any], spec: Mapping[str, Any]) -> bool:
    """Match HF language metadata cleanly (fixing `CohereLabs/aya_dataset` `arb`/`arz`/`ary` & full names)."""
    lang_codes = spec.get("lang_codes")
    lang_names = spec.get("lang_names")
    lang_filter = spec.get("lang_filter")
    if not lang_codes and not lang_names and not lang_filter:
        return True

    row_code = str(row.get("language_code") or row.get("lang_code") or row.get("iso_code") or "").strip().lower()
    row_lang = str(row.get("language") or row.get("lang") or "").strip().lower()

    if lang_codes:
        allowed_c = {str(c).strip().lower() for c in lang_codes}
        if row_code and row_code in allowed_c:
            return True
        if row_lang and row_lang in allowed_c:
            return True
    if lang_names:
        allowed_n = {str(n).strip().lower() for n in lang_names}
        if row_lang and (row_lang in allowed_n or any(n in row_lang for n in allowed_n)):
            return True
    if lang_filter:
        lf = str(lang_filter).strip().lower()
        if row_lang == lf or (lf == "arabic" and ("arabic" in row_lang or row_code in {"ar", "arb", "arz", "ary", "ars", "apc", "acm", "aeb"})):
            return True
    return False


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
# 3. Combinatorially Unique Disjoint Generators (Zero >=64-Char Boilerplate!)
# =============================================================================

# Completely disjoint Train vs Eval lexical banks (coprime lengths -> >50,000 unique docs)
_TR_TASH_VERBS = (
    "دَوَّنَ", "شَيَّدَ", "حَقَّقَ", "أَنْشَأَ", "رَتَّبَ", "حَلَّلَ", "وَثَّقَ", "نَظَّمَ", "أَثْبَتَ", "لَخَّصَ", "دَرَسَ", "قَيَّدَ", "شَرَحَ",
)
_TR_TASH_ACTORS = (
    "الْبَاحِثُ الْمُتَمَكِّنُ", "الْمُهَنْدِسُ الْفَطِنُ", "الْمُؤَرِّخُ الثَّبْتُ", "الطَّبِيبُ الْحَاذِقُ",
    "الْفَلَكِيُّ النَّابِهُ", "اللُّغَوِيُّ الْمُدَقِّقُ", "الْمُعَلِّمُ الْقَدِيرُ", "الْمِعْمَارِيُّ الْبَارِعُ",
    "الْكِيمِيَائِيُّ الدَّقِيقُ", "الْجُغْرَافِيُّ الرَّحَّالَةُ", "الْقَاضِي الْعَادِلُ", "النَّاسِخُ الْمُجِيدُ",
    "الْمُصَنِّفُ النَّاقِدُ", "الْفَقِيهُ الْوَرِعُ", "الشَّاعِرُ الْمُفْلِقُ", "الرِّيَاضِيُّ الْمُبْدِعُ", "الْأَدِيبُ اللَّبِيبُ",
)
_TR_TASH_OBJECTS = (
    "مَوْسُوعَةَ الْبَصَرِيَّاتِ", "مُخَطَّطَ الْقَنَوَاتِ", "دِيوَانَ الْحِكْمَةِ", "جَدَاوِلَ الْأَزْيَاجِ",
    "مُعْجَمَ الْمُصْطَلَحَاتِ", "تَقْرِيرَ التَّجَارِبِ", "مِنْهَاجَ الصَّيْدَلَةِ", "قَوَاعِدَ الصَّرْفِ",
    "أُصُولَ الْهَنْدَسَةِ", "مَسَالِكَ الْأَقَالِيمِ", "شَوَاهِدَ النَّحْوِ", "مَصَادِرَ الْمِيَاهِ",
    "رَسَائِلَ الْبَلَاغَةِ", "مَبَادِئَ الْجَبْرِ", "وَقَائِعَ السِّيَرِ", "تَصْنِيفَ النَّبَاتَاتِ",
    "حِسَابَ الْمُثَلَّثَاتِ", "فِهْرِسَ الْخِزَانَةِ", "مَثَلَاتِ الْعَرُوضِ",
)
_TR_TASH_CITIES = (
    "بَغْدَادَ", "قُرْطُبَةَ", "دِمَشْقَ", "الْقَيْرَوَانَ", "فَاسَ", "الْإِسْكَنْدَرِيَّةَ",
    "صَنْعَاءَ", "الْمَدِينَةَ", "حَلَبَ", "الْبَصْرَةَ", "الْكُوفَةَ", "الْمَوْصِلَ",
    "مَكَّةَ", "الْقُدْسَ", "تِلِمْسَانَ", "غَرْنَاطَةَ", "إِشْبِيلِيَةَ", "طُلَيْطِلَةَ",
    "سَمَرْقَنْدَ", "بُخَارَى", "نَيْسَابُورَ", "شِيرَازَ", "الْفُسْطَاطَ",
)
_TR_TASH_ENDINGS = (
    "بِإِتْقَانٍ ظَاهِرٍ وَأَمَانَةٍ عِلْمِيَّةٍ.", "عَلَى أَسَاسِ الْبُرْهَانِ وَالْقِيَاسِ.",
    "حِفْظاً لِلْمَعْنَى مِنْ كُلِّ تَصْحِيفٍ.", "لِتَيْسِيرِ التَّعْلِيمِ لِطَلَبَةِ الْعِلْمِ.",
    "بِضَبْطٍ مُحْكَمٍ لِأَوَاخِرِ الْكَلِمَاتِ.", "مُوَثَّقاً بِالشَّوَاهِدِ الْمُعْتَمَدَةِ.",
    "قَبْلَ إِيدَاعِهِ فِي دَارِ الْحِكْمَةِ.", "بِأُسْلُوبٍ بَلِيغٍ وَعِبَارَةٍ جَزْلَةٍ.",
    "لِيَبْقَى مَرْجِعاً لِلْأَجْيَالِ الْقَادِمَةِ.", "بَعْدَ مُرَاجَعَةٍ دَقِيقَةٍ لِلْأُصُولِ.",
    "وَفْقَ أَعْلَى مَعَايِيرِ التَّحْقِيقِ.",
)

_EV_TASH_VERBS = (
    "أَبْحَرَ", "رَصَدَ", "صَانَ", "جَمَعَ", "عَايَنَ", "قَاسَ", "أَحْصَى", "سَجَّلَ", "تَتَبَّعَ", "وَصَفَ", "خَطَّطَ",
)
_EV_TASH_ACTORS = (
    "الرُّبَّانُ الْعُمَانِيُّ", "أَمِينُ الْأَرْشِيفِ", "خَبِيرُ الزِّرَاعَةِ", "رَاصِدُ الْأَنْوَاءِ",
    "نَاقِشُ الْفُسَيْفِسَاءِ", "صَانِعُ الْإِسْطُرْلَابِ", "مُحَقِّقُ الرُّقُوقِ", "مُشْرِفُ الْمَرْصَدِ",
    "عَالِمُ الْبِحَارِ", "حَارِسُ الْوَاحَةِ", "مُعَالجُ الْأَحْبَارِ", "مُرَمِّمُ الْقِبَابِ", "مُدَرِّسُ الْخَطِّ",
)
_EV_TASH_OBJECTS = (
    "ارْتِفَاعَ السُّهَيْلِ", "مَوَاسِمَ اللُّبَانِ", "رُطُوبَةَ الرُّقُوقِ", "تَيَّارَاتِ الْخَلِيجِ",
    "حَرَكَةَ الْمَدِّ", "أَصْنَافَ النَّخِيلِ", "زَخَارِفَ الْأَقْوَاسِ", "دِقَّةَ الْبُوصَلَةِ",
    "خَرَائِطَ الشُّعَابِ", "ظِلَالَ الْمِزْوَلَةِ", "أَلْوَانَ الصِّبَاغِ", "طَبَقَاتِ الصُّخُورِ",
    "مَطَالِعَ النُّجُومِ", "أَفْلَاجَ الرَّيِّ", "شِرَاعَ السَّفِينَةِ",
)
_EV_TASH_PLACES = (
    "ظُفَارَ", "صُحَارَ", "جُدَّةَ", "عَدَنَ", "زَنْجِبَارَ", "سُقُطْرَى", "طَنْجَةَ",
    "الْأَحْسَاءَ", "تَبُوكَ", "الْعُلَا", "نَجْرَانَ", "الْجُبَيْلَ", "قَلْهَاتَ", "أَسْوَانَ", "صُورَ", "جَرَشَ", "مَسْقَطَ",
)
_EV_TASH_ENDINGS = (
    "خِلَالَ رِحْلَةِ الْخَرِيفِ الْمَوْسِمِيَّةِ.", "تَحْتَ سَمَاءٍ صَافِيَةِ الْأُفُقِ.",
    "لِحِمَايَةِ التُّرَاثِ مِنَ التَّلَفِ.", "بِاسْتِخْدَامِ أَدَوَاتٍ نُحَاسِيَّةٍ دَقِيقَةٍ.",
    "قُرْبَ السَّاحِلِ الْجَنُوبِيِّ الدَّافِئِ.", "عِنْدَ بُزُوغِ الْفَجْرِ الْبَاكِرِ.",
    "بِرُؤْيَةٍ ثَاقِبَةٍ وَصَبْرٍ جَمِيلٍ.",
)

_EVAL_TASHKEEL_PASSAGES: List[Tuple[str, str]] = [
    (
        "تُعَدُّ الرِّحْلَاتُ الْبَحْرِيَّةُ فِي الْمُحِيطِ الْهِنْدِيِّ مَصْدَراً غَنِيّاً لِعِلْمِ الْمِلَاحَةِ الْفَلَكِيَّةِ، إِذِ اعْتَمَدَ الرَّبَابِنَةُ عَلَى قِيَاسِ ارْتِفَاعِ النُّجُومِ بِالْكَمَالِ وَالْإِسْطُرْلَابِ.",
        "تعد الرحلات البحرية في المحيط الهندي مصدرا غنيا لعلم الملاحة الفلكية، إذ اعتمد الربابنة على قياس ارتفاع النجوم بالكمال والإسطرلاب.",
    ),
]


def _to_eastern_digits(n: int) -> str:
    return str(n).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def _make_ar_tashkeel_messages(idx: int, *, split: str) -> List[Dict[str, str]]:
    if split == "train":
        v1 = _TR_TASH_VERBS[idx % len(_TR_TASH_VERBS)]
        v2 = _TR_TASH_VERBS[(idx * 5 + 3) % len(_TR_TASH_VERBS)]
        a1 = _TR_TASH_ACTORS[idx % len(_TR_TASH_ACTORS)]
        a2 = _TR_TASH_ACTORS[(idx * 3 + 7) % len(_TR_TASH_ACTORS)]
        o1 = _TR_TASH_OBJECTS[idx % len(_TR_TASH_OBJECTS)]
        o2 = _TR_TASH_OBJECTS[(idx * 7 + 2) % len(_TR_TASH_OBJECTS)]
        c1 = _TR_TASH_CITIES[idx % len(_TR_TASH_CITIES)]
        c2 = _TR_TASH_CITIES[(idx * 4 + 5) % len(_TR_TASH_CITIES)]
        e1 = _TR_TASH_ENDINGS[idx % len(_TR_TASH_ENDINGS)]
        e2 = _TR_TASH_ENDINGS[(idx * 2 + 1) % len(_TR_TASH_ENDINGS)]
        yr = 210 + (idx * 7) % 690
        yr_ar = _to_eastern_digits(yr)
        diac = (
            f"فِي عَامِ {yr_ar} لِلْهِجْرَةِ، {v1} {a1} {o1} فِي {c1} {e1} "
            f"ثُمَّ {v2} {a2} {o2} فِي {c2} {e2} "
            f"وَقَدْ بَلَغَ عَدَدُ فُصُولِ الْمَجْمُوعَةِ {_to_eastern_digits(12 + idx % 85)} فَصْلاً مَضْبُوطاً."
        )
        plain = strip_tashkeel(diac)
        tag = f"ضبط-{idx:04d}-{yr}"
        return [
            {"role": "system", "content": f"مُشكِّل نصوص عربية فصيحة ({tag})."},
            {"role": "user", "content": f"[{tag}] أَعِدْ كِتَابَةَ الْجُمْلَةِ الآتِيَةِ بِالشَّكْلِ التَّامِّ:\n{plain}"},
            {"role": "assistant", "content": f"<think>تطبيق حركات الإعراب والصرف على سجل {tag} لعام {yr_ar} ({c1}، {c2}).</think>\n{diac}"},
        ]
    v1 = _EV_TASH_VERBS[idx % len(_EV_TASH_VERBS)]
    v2 = _EV_TASH_VERBS[(idx * 3 + 2) % len(_EV_TASH_VERBS)]
    a1 = _EV_TASH_ACTORS[idx % len(_EV_TASH_ACTORS)]
    a2 = _EV_TASH_ACTORS[(idx * 5 + 1) % len(_EV_TASH_ACTORS)]
    o1 = _EV_TASH_OBJECTS[idx % len(_EV_TASH_OBJECTS)]
    o2 = _EV_TASH_OBJECTS[(idx * 4 + 3) % len(_EV_TASH_OBJECTS)]
    p1 = _EV_TASH_PLACES[idx % len(_EV_TASH_PLACES)]
    p2 = _EV_TASH_PLACES[(idx * 6 + 2) % len(_EV_TASH_PLACES)]
    e1 = _EV_TASH_ENDINGS[idx % len(_EV_TASH_ENDINGS)]
    e2 = _EV_TASH_ENDINGS[(idx * 3 + 4) % len(_EV_TASH_ENDINGS)]
    num = 41 + idx * 11
    diac = (
        f"رَقْمُ الْمَلَفِّ {_to_eastern_digits(num)}: {v1} {a1} {o1} نَحْوَ {p1} {e1} "
        f"كَمَا {v2} {a2} {o2} قُرْبَ {p2} {e2} "
        f"بِإِجْمَالِيِّ {_to_eastern_digits(19 + idx * 3)} مَلْحُوظَةً مَيْدَانِيَّةً مَشْكُولَةً."
    )
    plain = strip_tashkeel(diac)
    tag = f"تقييم-شكل-{idx:04d}-{num}"
    return [
        {"role": "system", "content": f"مُقيّم تشكيل كلاسيكي ({tag})."},
        {"role": "user", "content": f"({tag}) شكّل النص الميداني الآتي كاملاً:\n{plain}"},
        {"role": "assistant", "content": f"<think>ضبط حركات الميدان في {p1} و{p2} للحالة {tag}.</think>\n{diac}"},
    ]


_TR_STEM_DOMAINS = (
    "شبكة حوسبة", "محطة تحلية", "معمل طاقة", "مركز لوجستي", "مزرعة خوادم",
    "منظومة استشعار", "خط إنتاج", "مختبر بطاريات", "محول كهربائي", "مخزن سحابي", "مسار ألياف",
)
_TR_STEM_UNITS = ("ميجاواط", "لتر", "كيلوبايت", "عقدة", "حزمة", "دورة", "مليمتر", "وحدة", "نبضة", "قناة", "كتلة", "عينة", "قطاع")
_EV_STEM_DOMAINS = (
    "قافلة قطارات", "مرصد جوي", "مضخة ري", "سفينة حاويات", "مصفوفة ألواح",
    "توربين رياح", "نفق تبريد", "قمر اصطناعي", "محطة رصد", "مختبر بصريات", "مرفأ شحن",
)
_EV_STEM_LANGS = ("Rust", "Go", "C++20", "Zig", "TypeScript", "Julia", "Kotlin")


def _make_ar_stem_code_messages(idx: int, *, split: str) -> List[Dict[str, str]]:
    if split == "train":
        dom = _TR_STEM_DOMAINS[idx % len(_TR_STEM_DOMAINS)]
        unit = _TR_STEM_UNITS[idx % len(_TR_STEM_UNITS)]
        tag = f"حساب-{idx:04d}"
        kind = idx % 4
        if kind == 0:
            n = 11 + idx * 2
            ans = n * (n - 1) // 2
            u = f"[{tag}] في {dom} بها {n} {unit} متصلة ثنائياً، احسب عدد الروابط الممكنة واكتب دالة Python باسم links_{idx}."
            th = f"الروابط في {dom} لعدد {n} = {n}*({n}-1)/2 = {ans}."
            a = f"العدد هو **{ans}** رابطاً.\n```python\ndef links_{idx}(n: int) -> int:\n    return n * (n - 1) // 2\nassert links_{idx}({n}) == {ans}\n```"
        elif kind == 1:
            inflow = 19 + (idx % 13) * 3
            outflow = 5 + (idx % 7) * 2
            net = inflow - outflow
            mins = 9 + (idx % 29)
            vol = net * mins
            u = f"[{tag}] يضخ {dom} {inflow} {unit}/د ويصرف {outflow} {unit}/د. كم دقيقة لبلوغ {vol} {unit} مع دالة C11 `dur_{idx}`؟"
            th = f"صافي {dom}: {inflow}-{outflow}={net} {unit}/د؛ الزمن={vol}/{net}={mins} د."
            a = f"يلزم **{mins}** دقيقة.\n```c\nint dur_{idx}(int a, int b, int v) {{ return v / (a - b); }}\n```"
        elif kind == 2:
            base_v = 17 + (idx % 19)
            ratio = 2 + (idx % 4)
            terms = 4 + (idx % 5)
            tot = base_v * (ratio ** terms - 1) // (ratio - 1)
            u = f"[{tag}] يتضاعف حمل {dom} بنسبة {ratio} بدءاً من {base_v} {unit} عبر {terms} مراحل. ما المجموع مع دالة `geom_{idx}`؟"
            th = f"متتالية هندسية لـ {dom}: {base_v}*({ratio}^{terms}-1)/({ratio}-1) = {tot}."
            a = f"المجموع الكلي **{tot}** {unit}.\n```python\ndef geom_{idx}(a: int, r: int, k: int) -> int:\n    return a * (r**k - 1) // (r - 1)\nassert geom_{idx}({base_v}, {ratio}, {terms}) == {tot}\n```"
        else:
            sz = 256 * (3 + (idx % 31))
            blk = 64 if (idx % 2 == 0) else 128
            aligned = ((sz + blk - 1) // blk) * blk
            u = f"[{tag}] محاذاة مخزن {dom} سعته {sz} {unit} إلى مضاعف {blk}؛ احسب القيمة واكتب دالة `pad_{idx}`."
            th = f"المحاذاة لمضاعف {blk} على {sz} تعطي {aligned}."
            a = f"الحجم المحاذى هو **{aligned}**.\n```c\nunsigned pad_{idx}(unsigned n) {{ return (n + {blk - 1}u) & ~{blk - 1}u; }}\n```"
        return [
            {"role": "system", "content": f"مساعد رياضيات وبرمجة ({tag} - {dom})."},
            {"role": "user", "content": u},
            {"role": "assistant", "content": f"<think>{th}</think>\n{a}"},
        ]

    dom = _EV_STEM_DOMAINS[idx % len(_EV_STEM_DOMAINS)]
    lang = _EV_STEM_LANGS[idx % len(_EV_STEM_LANGS)]
    tag = f"اختبار-رياضي-{idx:04d}"
    if idx % 2 == 0:
        spd = 65 + (idx % 9) * 10
        hrs = 2 + (idx % 6)
        dist = spd * hrs
        pause_m = 12 + (idx % 4) * 6
        tot_h = hrs + (2.0 * pause_m) / 60.0
        u = f"({tag}) تعمل {dom} بسرعة {spd} لمسافة {dist} مع وقفتين مدة كل منهما {pause_m} د. احسب الزمن الكلي بالساعات مع مثال {lang}."
        th = f"زمن الحركة={dist}/{spd}={hrs} س + وقفتان={2 * pause_m} د => {tot_h:.2f} س."
        a = f"الإجمالي **{tot_h:.2f}** ساعة ({dom} / {lang})."
    else:
        n = 512 * (idx + 3)
        steps = n.bit_length()
        u = f"({tag}) سجل مرتب في {dom} يضم {n} بنداً. ما أقصى مقارنات بحث ثنائي مع مقتطف {lang}؟"
        th = f"في {dom}: floor(log2({n}))+1 = {steps} خطوة."
        a = f"الحد الأعلى **{steps}** مقارنة لعدد {n} في {lang}."
    return [
        {"role": "system", "content": f"مُقيّم مسائل علمية ({tag})."},
        {"role": "user", "content": u},
        {"role": "assistant", "content": f"<think>{th}</think>\n{a}"},
    ]


_TR_OCR_TYPES = ("إيصال صيانة", "فاتورة توريد", "سند استلام", "بيان مختبر", "تذكرة فحص", "بطاقة جرد", "كشف اشتراك")
_TR_OCR_ITEMS = (
    "حساس حرارة رقمي", "وحدة تغذية احتياطية", "ذاكرة تخزين سريعة", "كابل ألياف ضوئية",
    "محول شبكة محلي", "بطارية ليثيوم مدمجة", "مروحة تبريد صامتة", "شاشة عرض صناعية",
    "قارئ رموز ضوئي", "معالج إشارة مدمج", "وحدة قياس تيار", "مكثف حماية جهد", "قرص أرشفة صلب",
)
_TR_OCR_CITIES = ("الرياض", "جدة", "الدمام", "عمّان", "القاهرة", "الرباط", "الكويت", "المنامة", "الدوحة", "أبها", "الخبر")
_TR_OCR_COLS = (
    ("البند", "العدد", "السعر", "المرجع"),
    ("الصنف", "الكمية", "القيمة", "الرمز"),
    ("الوصف", "الوحدات", "التكلفة", "المعرّف"),
    ("المادة", "المقدار", "الإفرادي", "الشفرة"),
    ("القطعة", "الدفعة", "الثمن", "البطاقة"),
)
_TR_OCR_PROMPTS = (
    "استخرج JSON منظماً من قراءة المستند:",
    "حوّل بيانات السجل الضوئي إلى JSON:",
    "حلّل الجدول الممسوح ضوئياً بصيغة JSON:",
    "أنتج ملخص JSON دقيقاً للأرقام والبنود:",
    "نظّم سطور الفحص الضوئي في كائن JSON:",
)
_EV_OCR_TYPES = ("بوليصة شحن بحري", "شهادة منشأ جمركية", "تقرير معايرة ضوئية", "مذكرة تسليم مخزنية", "إشعار تحويل مصرفي")
_EV_OCR_CARGO = (
    "ألواح طاقة نظيفة", "عدسات رصد دقيقة", "مولدات هجينة", "مستشعرات رطوبة",
    "مضخات مياه جوفية", "صمامات ضغط عالٍ", "مرشحات هواء نقية", "كواشف طيف ليزرية", "بطاريات تخزين شبكية",
)


def _make_ar_ocr_messages(idx: int, *, split: str) -> List[Dict[str, str]]:
    if split == "train":
        doc_t = _TR_OCR_TYPES[idx % len(_TR_OCR_TYPES)]
        it1 = _TR_OCR_ITEMS[idx % len(_TR_OCR_ITEMS)]
        it2 = _TR_OCR_ITEMS[(idx * 5 + 3) % len(_TR_OCR_ITEMS)]
        city = _TR_OCR_CITIES[idx % len(_TR_OCR_CITIES)]
        c1, c2, c3, c4 = _TR_OCR_COLS[idx % len(_TR_OCR_COLS)]
        pr = _TR_OCR_PROMPTS[(idx * 3) % len(_TR_OCR_PROMPTS)]
        ref_no = 10400 + idx * 37
        q1, q2 = 1 + (idx % 5), 2 + ((idx * 3) % 7)
        p1, p2 = 135 + idx * 19, 95 + idx * 13
        tot = q1 * p1 + q2 * p2
        sku1, sku2 = f"H{idx:03d}A-{ref_no % 97:02d}", f"K{idx:03d}B-{(ref_no + 11) % 89:02d}"
        tag = f"مسح-{idx:04d}-{ref_no}"
        raw_ocr = (
            f"{doc_t} {city} #{_to_eastern_digits(ref_no)} ({sku1})\n"
            f"| {c1}#{idx} | {c2} | {c3} | {c4} |\n|---|---|---|---|\n"
            f"| {it1} | {_to_eastern_digits(q1)} | {_to_eastern_digits(p1)} | {sku1} |\n"
            f"| {it2} | {_to_eastern_digits(q2)} | {_to_eastern_digits(p2)} | {sku2} |\n"
            f"الإجمالي {ref_no}: {_to_eastern_digits(tot)} ريال ({tot} SAR)"
        )
        out_json = json.dumps(
            {
                "id": tag, "city": city, "ref": ref_no,
                "lines": [
                    {"item": it1, "qty": q1, "unit": p1, "code": sku1},
                    {"item": it2, "qty": q2, "unit": p2, "code": sku2},
                ],
                "total": tot,
            },
            ensure_ascii=False,
        )
        return [
            {"role": "system", "content": f"محول OCR {city} ({tag})."},
            {"role": "user", "content": f"[{tag}] {pr}\n{raw_ocr}"},
            {"role": "assistant", "content": f"<think>{doc_t} {city} #{ref_no}: {q1}*{p1}+{q2}*{p2}={tot}.</think>\n{out_json}"},
        ]

    doc_t = _EV_OCR_TYPES[idx % len(_EV_OCR_TYPES)]
    c1 = _EV_OCR_CARGO[idx % len(_EV_OCR_CARGO)]
    c2 = _EV_OCR_CARGO[(idx * 4 + 2) % len(_EV_OCR_CARGO)]
    bl_no = 88200 + idx * 41
    w1, w2 = 14 + idx * 3, 9 + idx * 2
    v1, v2 = 420 + idx * 29, 310 + idx * 17
    tot = v1 + v2
    tag = f"فحص-جداول-{idx:04d}-{bl_no}"
    raw_ocr = (
        f"{doc_t} #{_to_eastern_digits(bl_no)} (EV-{bl_no})\n"
        f"| شحنة-{bl_no} | وزن | قيمة | كود |\n|---|---|---|---|\n"
        f"| {c1} | {_to_eastern_digits(w1)} كجم | {_to_eastern_digits(v1)} | M{idx:02d}X |\n"
        f"| {c2} | {_to_eastern_digits(w2)} كجم | {_to_eastern_digits(v2)} | N{idx:02d}Y |\n"
        f"صافي {bl_no}: {_to_eastern_digits(tot)} ({tot} USD)"
    )
    out_json = json.dumps(
        {
            "case": tag, "bl": bl_no,
            "cargo": [{"name": c1, "kg": w1, "val": v1}, {"name": c2, "kg": w2, "val": v2}],
            "sum": tot,
        },
        ensure_ascii=False,
    )
    return [
        {"role": "system", "content": f"مختبر RTL #{bl_no} ({tag})."},
        {"role": "user", "content": f"({tag}) استخلص JSON للجدول #{bl_no}:\n{raw_ocr}"},
        {"role": "assistant", "content": f"<think>{doc_t} #{bl_no}: {v1}+{v2}={tot}.</think>\n{out_json}"},
    ]


_TR_OFF_TOPICS = (
    "خطة الصيانة", "تقرير الجودة", "موازنة التشغيل", "محضر المراجعة", "دليل الإعداد",
    "ملخص المبيعات", "جدول التدريب", "سياسة الأرشفة", "دراسة الأداء", "خطة الإطلاق", "تقييم الموردين",
)
_TR_OFF_DEPTS = ("الهندسة", "العمليات", "المالية", "التطوير", "الدعم", "المشتريات", "الجودة", "التخطيط", "الأبحاث", "المخازن", "الشبكات", "الأمن", "الموارد")
_TR_OFF_VERBS = ("صمّم", "جهّز", "أعدّ", "أنشئ", "حرّر", "نسّق", "كوّن")
_EV_OFF_TOPICS = ("مبادرة الهيدروجين", "مشروع التحلية", "برنامج المنح", "استراتيجية الموانئ", "تحديث المختبرات", "خارطة الألياف", "منصة التعليم")
_EV_OFF_REGIONS = ("الشرقية", "الغربية", "الوسطى", "الجنوبية", "الشمالية", "الساحل", "الواحة", "الخليج", "الهضبة")


def _make_ar_agentic_office_messages(idx: int, *, split: str) -> List[Dict[str, str]]:
    if split == "train":
        topic = _TR_OFF_TOPICS[idx % len(_TR_OFF_TOPICS)]
        dept = _TR_OFF_DEPTS[(idx * 3 + 1) % len(_TR_OFF_DEPTS)]
        verb = _TR_OFF_VERBS[(idx * 2) % len(_TR_OFF_VERBS)]
        yr = 2026 + (idx % 7)
        qtr = 1 + (idx % 4)
        code = 3000 + idx * 29
        tag = f"وكيل-{idx:04d}-{code}"
        mode = idx % 4
        if mode == 0:
            doc_f = f"{dept}_{code}_{idx + 1}.docx"
            xls_f = f"جدول_{code}_{dept}_Q{qtr}.xlsx"
            c1 = json.dumps({
                "name": "office_create_docx",
                "arguments": {
                    "path": doc_f,
                    "rtl": True,
                    "title": f"{topic} #{code} — {dept} ({yr})",
                    "paragraphs": [f"ارتفع مؤشر {dept} #{code} بنسبة {9 + idx % 41}% في الربع {qtr}."],
                },
            }, ensure_ascii=False)
            c2 = json.dumps({
                "name": "office_update_xlsx",
                "arguments": {
                    "sheet": f"ورقة_{code}_{dept}",
                    "path": xls_f,
                    "rtl": True,
                    "row": [f"بند-{code}", 120000 + idx * 3500, f"معتمد-{yr}"],
                },
            }, ensure_ascii=False)
            u = f"[{tag}] {verb} {doc_f} لموضوع {topic} ({dept}) ثم حدّث {xls_f} بضبط RTL."
            a = f"<think>ملف {doc_f} وجدول {xls_f} مع rtl=true ({tag}).</think>\n<tool_call>\n{c1}\n</tool_call>\n<tool_call>\n{c2}\n</tool_call>"
        elif mode == 1:
            slide_f = f"عرض_{code}_{dept}.pptx"
            c1 = json.dumps({
                "name": "office_edit",
                "arguments": {
                    "path": slide_f,
                    "rtl": True,
                    "operation": f"slide_{code}_q{qtr}",
                    "content": f"{topic} ({dept} #{code} - {yr})",
                },
            }, ensure_ascii=False)
            u = f"[{tag}] {verb} العرض {slide_f} بإضافة {topic} لقسم {dept} (RTL)."
            a = f"<think>تعديل {slide_f} عبر office_edit مع rtl=true ({tag}).</think>\n<tool_call>\n{c1}\n</tool_call>"
        elif mode == 2:
            x_c, y_c = 180 + (idx * 23) % 700, 240 + (idx * 31) % 900
            c1 = json.dumps({
                "name": "android_tap_node",
                "arguments": {"node_id": f"btn_{code}_{dept}", "x": x_c, "y": y_c, "rtl_mirror": True},
            }, ensure_ascii=False)
            u = f"[{tag}] اضغط زر {topic} لقسم {dept} عند ({x_c}, {y_c}) في واجهة RTL."
            a = f"<think>نقر العقدة btn_{code}_{dept} عند ({x_c},{y_c}) ({tag}).</think>\n<tool_call>\n{c1}\n</tool_call>"
        else:
            note_f = f"مذكرة_{code}_{dept}.docx"
            c1 = json.dumps({
                "name": "office_inspect",
                "arguments": {"path": note_f, "page": 1 + (idx % 12), "check_bidi": True},
            }, ensure_ascii=False)
            u = f"[{tag}] افحص اتجاه النص العربي داخل {note_f} لموضوع {topic} ({dept})."
            a = f"<think>فحص خصائص bidi في {note_f} عبر office_inspect ({tag}).</think>\n<tool_call>\n{c1}\n</tool_call>"
        return [
            {"role": "system", "content": f"وكيل {dept} #{code} ({tag})."},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]

    topic = _EV_OFF_TOPICS[idx % len(_EV_OFF_TOPICS)]
    reg = _EV_OFF_REGIONS[idx % len(_EV_OFF_REGIONS)]
    code = 9000 + idx * 31
    deck = f"ملف_{code}_{reg}.pptx"
    tag = f"تقييم-أداة-{idx:04d}-{code}"
    c1 = json.dumps({
        "name": "eval_office_make_slides",
        "arguments": {
            "file": deck,
            "rtl": True,
            "slides": [
                {"heading": f"{topic} #{code} — {reg}", "points": [f"هدف {2027 + idx % 5}", f"نسبة {55 + idx * 3}%"]},
            ],
        },
    }, ensure_ascii=False)
    return [
        {"role": "system", "content": f"اختبار أدوات {reg} #{code} ({tag})."},
        {"role": "user", "content": f"({tag}) أنشئ {deck} حول {topic} لمنطقة {reg} مع RTL."},
        {"role": "assistant", "content": f"<think>توليد {deck} بخصائص rtl=true لـ {topic} ({tag}).</think>\n<tool_call>\n{c1}\n</tool_call>"},
    ]


_EN_MODS = ("ringbuf", "slab_alloc", "lru_idx", "kv_page", "dma_queue", "crc_chunk", "utf8_scan", "json_tok", "bpe_trie", "page_map", "hash_slot")
_EN_OPS = ("align", "clamp", "pack", "hash", "stride", "slice", "offset", "mask", "bounds", "merge", "split", "verify", "trim")
_EN_TOOLS = ("read_file", "search_code", "office_inspect", "android_tap", "list_dir", "grep_logs", "stat_inode")


def _make_en_code_cua_messages(idx: int, *, split: str) -> List[Dict[str, str]]:
    mod = _EN_MODS[idx % len(_EN_MODS)]
    op = _EN_OPS[(idx * 3 + 2) % len(_EN_OPS)]
    code_id = 4100 + idx * 43
    tag = f"en_{split}_{idx:04d}_{code_id}_{mod}"
    if idx % 2 == 0:
        al = 1 << (6 + (idx % 5))  # 64..1024
        val = 500 + idx * 73
        res = ((val + al - 1) // al) * al
        fn = f"{mod}_{op}_{code_id}"
        return [
            {"role": "system", "content": f"C11 helper #{code_id} ({tag})."},
            {"role": "user", "content": f"[{tag}] Write C11 `{fn}` rounding {val} to {al}B in {mod}."},
            {"role": "assistant", "content": f"<think>Bitmask {al - 1} rounds {val} to {res} ({fn}).</think>\n```c\nstatic inline size_t {fn}(size_t x) {{ return (x + {al - 1}u) & ~(size_t){al - 1}u; }}\n```"},
        ]
    tool = _EN_TOOLS[idx % len(_EN_TOOLS)]
    fpath = f"/work/{mod}/{op}_{code_id}.log"
    call = json.dumps({"name": tool, "arguments": {"path": fpath, "req": code_id, "limit": 64 + (idx % 8) * 32}})
    return [
        {"role": "system", "content": f"Tool agent #{code_id} ({tag})."},
        {"role": "user", "content": f"[{tag}] Run `{tool}` on `{fpath}` for `{mod}` (#{code_id})."},
        {"role": "assistant", "content": f"<think>Call {tool} for {fpath} ({tag}).</think>\n<tool_call>\n{call}\n</tool_call>"},
    ]


def generate_synthetic_spec_records(spec: Mapping[str, Any], *, count: int) -> List[Dict[str, Any]]:
    ds = str(spec["dataset"])
    split = "eval" if spec.get("config") == "eval" or spec.get("split") == "test" else "train"
    out: List[Dict[str, Any]] = []
    for i in range(count):
        if ds == "__v7_ar_tashkeel__":
            msgs = _make_ar_tashkeel_messages(i, split=split)
        elif ds == "__v7_ar_stem_code__":
            msgs = _make_ar_stem_code_messages(i, split=split)
        elif ds == "__v7_ar_ocr_docs__":
            msgs = _make_ar_ocr_messages(i, split=split)
        elif ds == "__v7_ar_agentic_tools__":
            msgs = _make_ar_agentic_office_messages(i, split=split)
        elif ds == "__v7_en_code_cua__":
            msgs = _make_en_code_cua_messages(i, split=split)
        else:
            raise ValueError(f"Unknown offline synthetic spec: {ds}")
        txt = messages_to_chatml(msgs)
        out.append({
            "messages": msgs,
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
# 4. FITQ 2.0.0 U-Shaped Barbell Arabic Expert Floor (`qf-widthmap/1`)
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


def _normalize_scores_unit(vals: Sequence[float]) -> List[float]:
    arr = [float(v) for v in vals]
    if not arr:
        return []
    lo, hi = min(arr), max(arr)
    if hi <= lo:
        return [0.0 for _ in arr]
    span = hi - lo
    return [(v - lo) / span for v in arr]


def enforce_arabic_expert_floor(
    width_map_doc: Mapping[str, Any],
    arabic_expert_scores: Mapping[int, Sequence[float]],
    *,
    general_expert_scores: Optional[Mapping[int, Sequence[float]]] = None,
    layer_prefix: str = "model.language_model.layers",
    n_layers_total: int = 40,
    early_layers: int = 8,
    late_layers: int = 8,
    top_tier1_per_layer: int = 16,
    top_tier2_per_layer: int = 32,
    mid_layer_arabic_top: int = 16,
    mid_layer_shared_top: int = 16,
    protect_hot_general_top: int = 32,
    tier1_down_floor: str = "fq3",
    tier1_gu_floor: str = "fq3",
    tier2_floor: str = "fq3",
    max_expert_codes: int = 3,
    demote_candidate_code: str = "fq1p5",
    allowed_barbell_codes: Sequence[str] = ("fq1p5", "fq3", "fq4"),
    banned_codes: Sequence[str] = ("fq2p5",),
    max_fq3_share: Optional[float] = 0.25,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Enforce U-shaped Hexagon-v81 Barbell Arabic protection on a FITQ 2.0 `qf-widthmap/1` map.

    Fixes ALL P0-3 (`#1916`) & P1-4 (`#1922`) defects:
      1. Locks the Hexagon v81 Barbell `{fq1p5, fq3, fq4}` (unconditionally banning `fq2p5` and
         avoiding slow `fq2`), running snapping BEFORE byte-neutral demotion so Step 3 never
         introduces uncompensated byte overshoot.
      2. **NEVER demotes any `fq4` (or higher) expert** (neither Arabic nor English/Code!).
      3. Rebalances bits ONLY from **globally coldest** `(max(norm_ar, norm_gen))` non-`fq4`
         experts — NEVER crushing hot English/Code experts!
      4. Applies **U-shaped multilingual routing (`arXiv:2510.04694`)**: full language-specific
         Arabic priority on early (`L0..L7`) & late (`L32..L39`) layers, plus cross-lingual shared
         expert protection (`min(norm_ar, norm_gen)`) on middle layers (`L8..L31`).
      5. Honors configurable 8 GB `max_fq3_share` (`~12.5%..25%`, preventing `+69%` UFS spill tax).
    """
    if width_map_doc.get("format") != "qf-widthmap/1":
        raise ValueError(f"Expected qf-widthmap/1 format, got {width_map_doc.get('format')!r}")

    groups = dict(width_map_doc.get("groups", {}))
    banned_set = {_normalize_fitq2_code(c) for c in banned_codes}
    demote_code = _normalize_fitq2_code(demote_candidate_code)
    t1_down = _normalize_fitq2_code(tier1_down_floor)
    t1_gu = _normalize_fitq2_code(tier1_gu_floor)
    t2_fl = _normalize_fitq2_code(tier2_floor)

    base_ladder = sorted(
        {
            _normalize_fitq2_code(c)
            for c in (*allowed_barbell_codes, demote_code, t2_fl, t1_down, t1_gu)
            if _normalize_fitq2_code(c) not in banned_set
        },
        key=lambda c: _CODE_RANK[c],
    )
    if max_expert_codes > 0 and len(base_ladder) > max_expert_codes:
        # Keep demote floor, primary Arabic floor, and highest code (fq4)
        pinned = []
        for c in (demote_code, t1_down, base_ladder[-1]):
            if c not in pinned and c not in banned_set:
                pinned.append(c)
        base_ladder = sorted(pinned[:max_expert_codes], key=lambda c: _CODE_RANK[c])
    allowed_set = set(base_ladder)
    fq4_rank = _CODE_RANK["fq4"]

    promoted_tier1 = 0
    promoted_tier2 = 0
    promoted_shared_mid = 0
    banned_replaced = 0
    snapped_barbell = 0
    rebalanced_cold_demotes = 0
    fq4_demotions = 0
    net_bpw_delta = 0.0
    max_observed_fq3_share = 0.0
    layer_regimes: Dict[str, str] = {}

    for layer_idx, raw_ar_scores in sorted(arabic_expert_scores.items()):
        n_exp = len(raw_ar_scores)
        norm_ar = _normalize_scores_unit(raw_ar_scores)
        has_gen = general_expert_scores is not None and layer_idx in general_expert_scores
        if has_gen:
            assert general_expert_scores is not None
            raw_gen_scores = general_expert_scores[layer_idx]
            if len(raw_gen_scores) != n_exp:
                raise ValueError(f"Layer {layer_idx} general_expert_scores len {len(raw_gen_scores)} != {n_exp}")
            norm_gen = _normalize_scores_unit(raw_gen_scores)
        else:
            norm_gen = [0.0] * n_exp

        # U-shaped multilingual routing regime: early [0..early_layers) + late [L-late_layers..L)
        is_edge = (layer_idx < early_layers) or (layer_idx >= max(early_layers, n_layers_total - late_layers))
        layer_regimes[str(layer_idx)] = "edge_lang_specific" if is_edge else "middle_cross_lingual"

        ranked_ar = sorted(range(n_exp), key=lambda e: (-norm_ar[e], e))
        if is_edge:
            t1_n = min(top_tier1_per_layer, n_exp)
            t2_n = min(max(t1_n, top_tier2_per_layer), n_exp)
            t1_set = set(ranked_ar[:t1_n])
            t2_set = set(ranked_ar[t1_n:t2_n])
            shared_set: Set[int] = set()
        else:
            t1_n = min(mid_layer_arabic_top, n_exp)
            t1_set = set(ranked_ar[:t1_n])
            t2_set = set()
            if has_gen and mid_layer_shared_top > 0:
                ranked_shared = sorted(
                    range(n_exp),
                    key=lambda e: (-min(norm_ar[e], norm_gen[e]), -(norm_ar[e] + norm_gen[e]), e),
                )
                shared_set = set(ranked_shared[: min(mid_layer_shared_top, n_exp)]) - t1_set
            else:
                shared_set = set()

        protected_gen_set: Set[int] = set()
        if has_gen and protect_hot_general_top > 0:
            ranked_gen = sorted(range(n_exp), key=lambda e: (-norm_gen[e], e))
            protected_gen_set = set(ranked_gen[: min(protect_hot_general_top, n_exp)])

        protected_all = t1_set | t2_set | shared_set | protected_gen_set
        joint_imp = [max(norm_ar[e], norm_gen[e]) if has_gen else norm_ar[e] for e in range(n_exp)]

        # Optional 8 GB fq3 budget ceiling per (layer, kind)
        max_fq3_count = (
            max(1, int(round(float(max_fq3_share) * n_exp))) if max_fq3_share is not None else n_exp
        )

        for kind, t1_floor in (("down", t1_down), ("gate_up", t1_gu)):
            bpw_added = 0.0

            # Step 1 (Snap & Ban FIRST — eliminates P1-4 post-demotion byte overshoot!):
            # Replace banned codes (fq2p5) & non-barbell intermediate codes (e.g. fq2) cleanly,
            # NEVER demoting any >= fq4 expert!
            for e in range(n_exp):
                k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                if k not in groups:
                    continue
                cur = _normalize_fitq2_code(groups[k])
                if cur not in _CODE_RANK:
                    continue
                if cur in banned_set:
                    up = next((c for c in base_ladder if _CODE_RANK[c] >= _CODE_RANK[cur]), base_ladder[-1])
                    bpw_added += FITQ2_BPW[up] - FITQ2_BPW[cur]
                    groups[k] = up
                    banned_replaced += 1
                elif cur not in allowed_set:
                    if _CODE_RANK[cur] >= fq4_rank:
                        # Never demote fq4+ experts; keep highest allowed >= fq4 if present, else keep cur
                        if "fq4" in allowed_set and cur == "fq4":
                            groups[k] = "fq4"
                    elif e in protected_all:
                        up = next((c for c in base_ladder if _CODE_RANK[c] >= _CODE_RANK[cur]), base_ladder[-1])
                        bpw_added += FITQ2_BPW[up] - FITQ2_BPW[cur]
                        groups[k] = up
                        snapped_barbell += 1
                    else:
                        # Cold non-barbell intermediate (e.g. fq2): snap down to demote_code (fq1p5)
                        # if below fq3, otherwise snap up to fq3
                        target = demote_code if _CODE_RANK[cur] < _CODE_RANK["fq3"] else "fq3"
                        if target not in allowed_set:
                            target = base_ladder[0]
                        bpw_added += FITQ2_BPW[target] - FITQ2_BPW[cur]
                        groups[k] = target
                        snapped_barbell += 1

            # Step 2: Promote Tier-1 Arabic, Tier-2 Arabic (edge), & Shared Cross-Lingual (mid) experts
            # strictly respecting max_fq3_count budget and NEVER lowering any >= floor (e.g. fq4) expert!
            def _count_fq3() -> int:
                return sum(
                    1 for e_i in range(n_exp)
                    if f"{layer_prefix}.{layer_idx}.mlp.experts.{e_i}.{kind}" in groups
                    and _normalize_fitq2_code(groups[f"{layer_prefix}.{layer_idx}.mlp.experts.{e_i}.{kind}"]) == "fq3"
                )

            # Promote in strict priority order: Tier-1 Arabic -> Shared mid -> Tier-2 Arabic
            promo_queue: List[Tuple[int, str, str]] = []
            for e in ranked_ar:
                if e in t1_set:
                    promo_queue.append((e, t1_floor, "t1"))
            for e in sorted(shared_set, key=lambda x: (-min(norm_ar[x], norm_gen[x]), x)):
                promo_queue.append((e, t2_fl, "shared"))
            for e in ranked_ar:
                if e in t2_set:
                    promo_queue.append((e, t2_fl, "t2"))

            # Count cold demotable fq3 slack so promotions can swap 1:1 within max_fq3_count
            cold_order = sorted(
                [
                    e for e in range(n_exp)
                    if e not in protected_all
                    and f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}" in groups
                ],
                key=lambda e: (joint_imp[e], norm_ar[e], e),
            )
            cold_fq3_slack = sum(
                1 for e in cold_order
                if _normalize_fitq2_code(groups[f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"]) == "fq3"
            )
            cur_fq3 = _count_fq3()
            max_promotable_fq3 = max(0, max_fq3_count - (cur_fq3 - cold_fq3_slack))
            used_new_fq3 = 0

            for e, fl, bucket in promo_queue:
                k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                if k not in groups:
                    continue
                cur = _normalize_fitq2_code(groups[k])
                if cur in _CODE_RANK and _CODE_RANK[cur] < _CODE_RANK[fl]:
                    if fl == "fq3" and max_fq3_share is not None and used_new_fq3 >= max_promotable_fq3:
                        continue
                    bpw_added += FITQ2_BPW[fl] - FITQ2_BPW[cur]
                    groups[k] = fl
                    if fl == "fq3":
                        used_new_fq3 += 1
                    if bucket == "t1":
                        promoted_tier1 += 1
                    elif bucket == "t2":
                        promoted_tier2 += 1
                    else:
                        promoted_shared_mid += 1

            # Step 3: Byte-neutral AND max_fq3_share rebalance ONLY from globally coldest non-fq4 experts!
            cur_fq3 = _count_fq3()
            if (bpw_added > 1e-6 or (max_fq3_share is not None and cur_fq3 > max_fq3_count)) and demote_code in _CODE_RANK:
                for e in cold_order:
                    need_bytes = bpw_added > 1e-6
                    need_fq3_trim = (max_fq3_share is not None and cur_fq3 > max_fq3_count)
                    if not need_bytes and not need_fq3_trim:
                        break
                    k = f"{layer_prefix}.{layer_idx}.mlp.experts.{e}.{kind}"
                    cur = _normalize_fitq2_code(groups[k])
                    if cur not in _CODE_RANK:
                        continue
                    # HARD GUARD: NEVER demote any fq4 (or higher) expert!
                    if _CODE_RANK[cur] >= fq4_rank:
                        continue
                    if _CODE_RANK[cur] > _CODE_RANK[demote_code]:
                        saved = FITQ2_BPW[cur] - FITQ2_BPW[demote_code]
                        groups[k] = demote_code
                        bpw_added -= saved
                        if cur == "fq3":
                            cur_fq3 -= 1
                        rebalanced_cold_demotes += 1

            # Record final fq3 share for 8 GB UFS spill telemetry
            if n_exp > 0:
                max_observed_fq3_share = max(max_observed_fq3_share, float(_count_fq3()) / float(n_exp))
            net_bpw_delta += bpw_added

    out_doc = dict(width_map_doc)
    out_doc["groups"] = groups
    return out_doc, {
        "layers_guarded": len(arabic_expert_scores),
        "layer_regimes": layer_regimes,
        "promoted_tier1_matrices": promoted_tier1,
        "promoted_tier2_matrices": promoted_tier2,
        "promoted_shared_mid_matrices": promoted_shared_mid,
        "banned_codes_replaced": banned_replaced,
        "snapped_barbell_matrices": snapped_barbell,
        "rebalanced_cold_demotes": rebalanced_cold_demotes,
        "fq4_demotions": fq4_demotions,
        "net_bpw_matrix_delta": round(net_bpw_delta, 4),
        "max_observed_fq3_share": round(max_observed_fq3_share, 4),
        "max_fq3_share_cap": max_fq3_share,
        "allowed_barbell_codes": base_ladder,
        "banned_codes": sorted(banned_set),
        "max_expert_codes": max_expert_codes,
    }


# =============================================================================
# 5. Streaming HF Fetcher, Single-Doc Packing & Schema Audit
# =============================================================================

def iter_spec_items(
    spec: Mapping[str, Any],
    *,
    fitq_default_calib: Optional[Path] = None,
    seed: int = 202612,
    want_rows: int = 16,
    fallback_stats: Optional[Dict[str, int]] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield structured records (`{'messages': ..., 'text': ...}` or `{'text': ...}`) for one spec."""
    ds_id = str(spec["dataset"])
    spec_id = str(spec["id"])
    if ds_id.startswith("__v7_"):
        for r in generate_synthetic_spec_records(spec, count=max(want_rows * 2, 32)):
            yield {"messages": r["messages"], "text": r["text"]}
        return
    if ds_id == "__fitq_default_calib__":
        if fitq_default_calib and fitq_default_calib.is_file():
            opener = gzip.open if fitq_default_calib.suffix == ".gz" else open
            with opener(fitq_default_calib, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    msgs, txt = extract_record_messages_or_text(obj) if isinstance(obj, dict) else (None, s)
                    if txt:
                        item: Dict[str, Any] = {"text": txt}
                        if msgs:
                            item["messages"] = msgs
                        yield item
            return
        ds_id = str(spec.get("fallback_dataset", "open-r1/OpenR1-Math-220k"))
        cfg = spec.get("fallback_config", "default")
        if fallback_stats is not None:
            fallback_stats[spec_id] = fallback_stats.get(spec_id, 0) + 1
    else:
        cfg = spec.get("config")

    from datasets import load_dataset  # lazy import so offline --self-test needs zero HF deps

    try:
        ds = load_dataset(ds_id, cfg, split=spec["split"], streaming=True) if cfg else load_dataset(ds_id, split=spec["split"], streaming=True)
    except Exception:
        fb = spec.get("fallback_dataset")
        if not fb:
            raise
        if fallback_stats is not None:
            fallback_stats[spec_id] = fallback_stats.get(spec_id, 0) + 1
        if str(fb).startswith("__v7_"):
            fb_spec = dict(spec, dataset=fb, config=spec.get("fallback_config", "train"))
            for r in generate_synthetic_spec_records(fb_spec, count=max(want_rows * 2, 32)):
                yield {"messages": r["messages"], "text": r["text"]}
            return
        fb_cfg = spec.get("fallback_config")
        ds = load_dataset(fb, fb_cfg, split=spec["split"], streaming=True) if fb_cfg else load_dataset(fb, split=spec["split"], streaming=True)

    try:
        ds = ds.shuffle(seed=seed, buffer_size=2048)
    except Exception:
        pass

    min_tashkeel = float(spec.get("min_tashkeel_ratio", 0.0))
    yielded = 0
    scanned = 0
    for row in ds:
        scanned += 1
        if not record_matches_lang_filter(row, spec):
            continue
        msgs, txt = extract_record_messages_or_text(row)
        if not txt:
            continue
        if min_tashkeel > 0.0 and tashkeel_density(txt) < min_tashkeel:
            if scanned > 250_000 and yielded < want_rows and spec.get("fallback_dataset"):
                break
            continue
        item = {"text": txt}
        if msgs:
            item["messages"] = msgs
        yield item
        yielded += 1

    # Fallback top-up if strict web Tashkeel or sparse dialect stream ran dry before want_rows
    if yielded < want_rows and str(spec.get("fallback_dataset", "")).startswith("__v7_"):
        if fallback_stats is not None:
            fallback_stats[spec_id] = fallback_stats.get(spec_id, 0) + (want_rows - yielded)
        fb_spec = dict(spec, dataset=spec["fallback_dataset"], config=spec.get("fallback_config", "train"))
        for r in generate_synthetic_spec_records(fb_spec, count=max((want_rows - yielded) * 2, 32)):
            yield {"messages": r["messages"], "text": r["text"]}


def iter_spec_texts(
    spec: Mapping[str, Any],
    *,
    fitq_default_calib: Optional[Path] = None,
    seed: int = 202612,
    want_rows: int = 16,
) -> Iterator[str]:
    """Legacy text-only iterator wrapper over `iter_spec_items()`."""
    for item in iter_spec_items(spec, fitq_default_calib=fitq_default_calib, seed=seed, want_rows=want_rows):
        yield str(item["text"])


def pack_stream_to_docs(
    item_iter: Iterable[Any],
    *,
    want_rows: int,
    min_tokens: int,
    encode_fn: Callable[[str], List[int]],
    guard: TripleOverlapGuard,
    spec: Mapping[str, Any],
    sep: str = "\n\n",
    pack_mode: str = "single-doc",
    max_tokens: int = 4096,
) -> List[Dict[str, Any]]:
    """Build deduplicated calibration/eval JSONL records in FITQ 2.0 `single-doc` (default) or legacy `concat` mode."""
    docs: List[Dict[str, Any]] = []
    local_guard = TripleOverlapGuard()

    if pack_mode == "single-doc":
        min_doc_toks = int(spec.get("min_doc_tokens", min(min_tokens, 64)))
        for raw_item in item_iter:
            if isinstance(raw_item, Mapping):
                msgs = raw_item.get("messages")
                txt = str(raw_item.get("text", "")).strip()
            else:
                msgs = None
                txt = str(raw_item).strip()
            if len(txt) < 40:
                continue
            if guard.has_any_overlap(txt) or local_guard.has_any_overlap(txt):
                continue
            nt = len(encode_fn(txt))
            if nt < min_doc_toks:
                continue
            local_guard.add_forbidden_text(txt)
            rec: Dict[str, Any] = {
                "partition": spec.get("partition", "eval"),
                "domain": spec["domain"],
                "sub_domain": spec["sub_domain"],
                "source": spec["id"],
                "lang": spec.get("lang", "ar"),
                "license": spec["license"],
                "pack_mode": "single-doc",
                "est_tokens": min(nt, int(max_tokens)),
                "tashkeel_ratio": round(tashkeel_density(txt), 4),
            }
            if msgs:
                # FITQ 2.0 prioritizes `messages` for native chat_template + assistant-only kl_mask!
                rec["messages"] = msgs
                rec["text"] = txt
            else:
                rec["text"] = txt
            docs.append(rec)
            if len(docs) >= want_rows:
                break
        return docs

    if pack_mode != "concat":
        raise ValueError(f"Unsupported pack_mode={pack_mode!r} (expected 'single-doc' or 'concat')")

    # Legacy multi-doc concatenation mode (kept strictly opt-in for backwards compatibility)
    buf_parts: List[str] = []
    buf_toks = 0
    for raw_item in item_iter:
        txt = str(raw_item.get("text", "") if isinstance(raw_item, Mapping) else raw_item).strip()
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
                "pack_mode": "concat",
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
            "pack_mode": "concat",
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


def build_schema_audit(scale_mult: int = 3, pack_mode: str = "single-doc") -> Dict[str, Any]:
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
        "schema": "harmony_v7_bilingual_calib_v2",
        "pack_mode": pack_mode,
        "scale_mult": int(scale_mult),
        "arabic_calib_rows": ar_tot,
        "general_calib_rows": gen_tot,
        "total_calib_rows": tot,
        "meets_moe_coverage_1536": tot >= 1536,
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


def _offline_proxy_encode(text: str) -> List[int]:
    """Deterministic lightweight token-count proxy (approx 1 token per 2.5 chars) for offline `--self-test`."""
    n = max(1, len(text) // 2)
    return list(range(n))


def run_offline_self_test() -> Dict[str, Any]:
    """100% offline verification of schema math, `pack_stream_to_docs()` yield at 3x, Aya filter, zero-leak, & U-shaped floor."""
    audit = build_schema_audit(scale_mult=3, pack_mode="single-doc")
    assert audit["meets_50pct_arabic_mandate"], "Arabic share < 50%!"
    assert audit["meets_moe_coverage_1536"], f"Expected >= 1536 rows at 3x, got {audit['total_calib_rows']}"
    assert audit["all_licenses_permissive"], "Non-permissive license detected!"

    # 1. P0-1 regression: run REAL pack_stream_to_docs() (with local TripleOverlapGuard!) on ALL synthetic
    #    eval specs AND ALL synthetic train specs at scale_mult=3 -> MUST yield 100% of requested rows!
    guard = TripleOverlapGuard(ngram_n=13, char_k=64)
    ev_built: List[Dict[str, Any]] = []
    ev_counts: Dict[str, str] = {}
    for sp in V7_ARABIC_EVAL_SPECS:
        if str(sp["dataset"]).startswith("__v7_"):
            want = int(sp["rows"])
            docs = pack_stream_to_docs(
                iter_spec_items(sp, want_rows=want),
                want_rows=want,
                min_tokens=2048,
                encode_fn=_offline_proxy_encode,
                guard=guard,
                spec=sp,
                pack_mode="single-doc",
            )
            assert len(docs) == want, f"P0-1 FAIL: eval {sp['id']} built {len(docs)}/{want}!"
            assert all("messages" in d and "\n\n" not in d["text"] for d in docs)
            for d in docs:
                guard.add_forbidden_text(d["text"])
            ev_built.extend(docs)
            ev_counts[sp["id"]] = f"{len(docs)}/{want}"

    tr_built: List[Dict[str, Any]] = []
    tr_counts: Dict[str, str] = {}
    for sp in ALL_CALIB_SPECS:
        if str(sp["dataset"]).startswith("__v7_"):
            want = int(sp["rows"]) * 3
            docs = pack_stream_to_docs(
                iter_spec_items(sp, want_rows=want),
                want_rows=want,
                min_tokens=4096,
                encode_fn=_offline_proxy_encode,
                guard=guard,
                spec=sp,
                pack_mode="single-doc",
            )
            assert len(docs) == want, f"P0-1 FAIL: train {sp['id']} built {len(docs)}/{want}!"
            assert all("messages" in d for d in docs)
            tr_built.extend(docs)
            tr_counts[sp["id"]] = f"{len(docs)}/{want}"

    ov = verify_zero_overlap([r["text"] for r in tr_built], [r["text"] for r in ev_built])
    assert ov["passed"], f"Self-test overlap failed: {ov}"

    # 2. P0-2 regression: CohereLabs/aya_dataset filter MUST match arb/arz/ary & Standard/Egyptian/Moroccan Arabic
    aya_spec = next(s for s in ARABIC_CALIB_SPECS if s["id"] == "ar_aya_instruction_stem")
    for ok_row in (
        {"language_code": "arb", "language": "Standard Arabic"},
        {"language_code": "arz", "language": "Egyptian Arabic"},
        {"language_code": "ary", "language": "Moroccan Arabic"},
    ):
        assert record_matches_lang_filter(ok_row, aya_spec), f"Aya filter rejected valid Arabic row: {ok_row}"
    for bad_row in (
        {"language_code": "eng", "language": "English"},
        {"language_code": "fra", "language": "French"},
    ):
        assert not record_matches_lang_filter(bad_row, aya_spec), f"Aya filter accepted non-Arabic row: {bad_row}"

    # 3. RED Control: diacritic-stripped duplicate IS caught by Arabic-invariant guard!
    diac_sample = _EVAL_TASHKEEL_PASSAGES[0][0]
    plain_dup = _EVAL_TASHKEEL_PASSAGES[0][1]
    red_ov = verify_zero_overlap([plain_dup], [diac_sample])
    assert not red_ov["passed"] and red_ov["sha256_overlaps"] == 1, f"RED control failed: {red_ov}"

    # 4. Verify Tashkeel density check & Eastern-Arabic digits presence
    tash_docs = [r for r in tr_built if r["domain"] == "arabic_tashkeel"]
    assert tash_docs and all(tashkeel_density(r["text"]) >= 0.18 for r in tash_docs)
    ocr_docs = [r for r in tr_built if r["domain"] == "arabic_ocr_docs"]
    assert ocr_docs and any(any("\u0660" <= c <= "\u0669" for c in r["text"]) for r in ocr_docs)

    # 5. P0-3 regression: U-shaped Barbell floor protects Arabic, NEVER crushes hot English/Code fq4,
    #    NEVER demotes Arabic fq4, bans fq2p5, respects max_fq3_share=0.25!
    groups: Dict[str, str] = {}
    ar_scores: Dict[int, List[float]] = {}
    gen_scores: Dict[int, List[float]] = {}
    for l in range(40):
        ar_scores[l] = [float(256 - e) for e in range(256)]
        gen_scores[l] = [float(e + 1) for e in range(256)]
        for e in range(256):
            if e == 0 or e >= 240:
                code = "fq4"       # Top-1 Arabic E0 AND Hot English/Code E240..255 at fq4!
            elif e < 48:
                code = "fq1p5"     # Arabic experts starved to fq1p5
            elif e < 140:
                code = "fq3"       # Cold middle experts sitting at fq3 (rebalance slack)
            elif e == 150:
                code = "fq2p5"     # Planted banned fq2p5!
            else:
                code = "fq1p5"
            groups[f"model.language_model.layers.{l}.mlp.experts.{e}.down"] = code
            groups[f"model.language_model.layers.{l}.mlp.experts.{e}.gate_up"] = code
    wm_in = {"format": "qf-widthmap/1", "groups": groups}
    wm_out, fl_rep = enforce_arabic_expert_floor(
        wm_in, ar_scores, general_expert_scores=gen_scores, max_fq3_share=0.25
    )
    assert fl_rep["fq4_demotions"] == 0
    assert fl_rep["banned_codes_replaced"] == 40 * 2
    assert fl_rep["max_observed_fq3_share"] <= 0.25
    for l in range(40):
        is_edge = (l < 8) or (l >= 32)
        for kind in ("down", "gate_up"):
            seen_codes: Set[str] = set()
            for e in range(256):
                c = wm_out["groups"][f"model.language_model.layers.{l}.mlp.experts.{e}.{kind}"]
                assert c != "fq2p5" and c != "fq2", f"L{l} E{e} {kind}={c} violated Barbell!"
                seen_codes.add(c)
                if e == 0 or e >= 240:
                    assert c == "fq4", f"P0-3 FAIL: L{l} E{e} {kind} was fq4, demoted to {c}!"
                if is_edge and e < 32:
                    assert _CODE_RANK[c] >= _CODE_RANK["fq3"], f"L{l} E{e} {kind}={c} < fq3 on edge layer!"
                elif (not is_edge) and e < 16:
                    assert _CODE_RANK[c] >= _CODE_RANK["fq3"], f"L{l} E{e} {kind}={c} < fq3 on mid layer!"
            assert len(seen_codes) <= 3, f"L{l} {kind} exceeded 3 codes: {seen_codes}"

    # 6. Atomic JSONL.GZ round-trip smoke
    with tempfile.TemporaryDirectory() as td:
        p_out = Path(td) / "smoke.jsonl.gz"
        sha = write_jsonl_gz(p_out, tr_built[:4])
        assert len(sha) == 64

    return {
        "self_test_passed": True,
        "schema_audit": audit,
        "synthetic_pack_eval_counts": ev_counts,
        "synthetic_pack_train_3x_counts": tr_counts,
        "synthetic_overlap_guard": ov,
        "aya_arabic_filter_verified": True,
        "red_control_diacritic_dup_caught": True,
        "arabic_expert_floor_audit": fl_rep,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build Harmony V7 Bilingual (>=50% Arabic / <=50% EN+Code+Agentic) Single-Doc Calibration & Held-Out Arabic Eval for FITQ 2.0.0"
    )
    ap.add_argument("--dry-run-schema", action="store_true", help="Print offline schema & license audit and exit 0")
    ap.add_argument("--self-test", action="store_true", help="Run full offline self-test (schema, 3x pack_stream_to_docs, Aya filter, zero-leak, RED control, U-shaped floor)")
    ap.add_argument("--out-dir", type=Path, default=Path("v7_bilingual_calib_out"), help="Output directory for JSONL.GZ corpora & manifest")
    ap.add_argument("--fitq-default-calib", type=Path, default=None, help="Path to fitq/text/default_calib.jsonl.gz")
    ap.add_argument("--eval-guard", type=Path, nargs="*", default=[], help="Forbidden eval files (default_eval, v6b_arabic_eval, agentic suite)")
    ap.add_argument("--tokenizer", type=str, default="Qwen/Qwen4-35B-A3B", help="HF repo or local path for exact token counting")
    ap.add_argument("--pack-mode", choices=("single-doc", "concat"), default="single-doc", help="Row packing mode (default single-doc: 0 GDN seam bleed & native messages kl_mask)")
    ap.add_argument("--min-tokens", type=int, default=4096, help="Target tokens per row in concat mode (or upper reference in single-doc mode)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max token metadata cap per single-doc row")
    ap.add_argument("--eval-min-tokens", type=int, default=2048, help="Target tokens per held-out Arabic eval row in concat mode")
    ap.add_argument("--scale-mult", type=int, default=3, help="Row count multiplier (default 3 -> 1,536 rows: 792 AR + 744 GEN, preventing MoE coverage_rows EN backfill)")
    ap.add_argument("--emit-legacy-personalize", action="store_true", help="Opt-in only: also emit legacy v7_arabic_personalize.jsonl.gz (off by default to avoid double-weighting Arabic)")
    ap.add_argument("--seed", type=int, default=202612)
    # Optional standalone U-shaped Arabic expert floor enforcement CLI mode
    ap.add_argument("--enforce-floor-map", type=Path, default=None, help="Input qf-widthmap/1 JSON to protect top Arabic experts")
    ap.add_argument("--arabic-scores-json", type=Path, default=None, help="JSON mapping layer_idx -> [256] Arabic Fisher/routing scores")
    ap.add_argument("--general-scores-json", type=Path, default=None, help="Optional JSON mapping layer_idx -> [256] General/EN/Code Fisher scores (protects hot EN/Code experts)")
    ap.add_argument("--max-fq3-share", type=float, default=0.25, help="Max fraction of experts per (layer,kind) at fq3 for 8 GB UFS spill control (default 0.25; <=0 disables)")
    ap.add_argument("--out-protected-map", type=Path, default=None, help="Output protected qf-widthmap/1 JSON")
    args = ap.parse_args(argv)

    if args.dry_run_schema:
        print(json.dumps(build_schema_audit(scale_mult=args.scale_mult, pack_mode=args.pack_mode), indent=2, ensure_ascii=False))
        return 0

    if args.self_test:
        rep = run_offline_self_test()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.enforce_floor_map is not None:
        if args.arabic_scores_json is None or args.out_protected_map is None:
            ap.error("--enforce-floor-map requires --arabic-scores-json and --out-protected-map")
        wm = json.loads(args.enforce_floor_map.read_text(encoding="utf-8"))
        raw_ar = json.loads(args.arabic_scores_json.read_text(encoding="utf-8"))
        ar_scores = {int(k): [float(v) for v in vals] for k, vals in raw_ar.items()}
        gen_scores = None
        if args.general_scores_json is not None:
            raw_gen = json.loads(args.general_scores_json.read_text(encoding="utf-8"))
            gen_scores = {int(k): [float(v) for v in vals] for k, vals in raw_gen.items()}
        fq3_cap = args.max_fq3_share if args.max_fq3_share > 0 else None
        wm_out, rep = enforce_arabic_expert_floor(
            wm, ar_scores, general_expert_scores=gen_scores, max_fq3_share=fq3_cap
        )
        args.out_protected_map.parent.mkdir(parents=True, exist_ok=True)
        args.out_protected_map.write_text(json.dumps(wm_out, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(rep, indent=2))
        return 0

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    guard = TripleOverlapGuard(ngram_n=13, char_k=64)
    n_forb = guard.load_files(args.eval_guard)
    print(f"[v7-bilingual] Loaded {n_forb:,} forbidden eval docs from {len(args.eval_guard)} guard file(s)", flush=True)
    fallback_stats: Dict[str, int] = {}

    # Step 1: Build strictly disjoint 64-doc held-out Arabic eval FIRST and add every doc to guard!
    ar_eval_docs: List[Dict[str, Any]] = []
    for sp in V7_ARABIC_EVAL_SPECS:
        want = int(sp["rows"])
        docs = pack_stream_to_docs(
            iter_spec_items(sp, seed=args.seed + 17, want_rows=want, fallback_stats=fallback_stats),
            want_rows=want,
            min_tokens=args.eval_min_tokens,
            max_tokens=args.max_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
            pack_mode=args.pack_mode,
        )
        print(f"  [eval  {sp['id']:30s}] built {len(docs):4d}/{want}", flush=True)
        if len(docs) != want:
            raise RuntimeError(f"Eval spec {sp['id']!r} built {len(docs)}/{want} rows (fail-closed P0-1 guard)!")
        for d in docs:
            guard.add_forbidden_text(d["text"])
        ar_eval_docs.extend(docs)

    # Step 2: Build >=50% Arabic calibration partition (264 * scale_mult rows)
    ar_calib_docs: List[Dict[str, Any]] = []
    for sp in ARABIC_CALIB_SPECS:
        want = int(sp["rows"]) * int(args.scale_mult)
        docs = pack_stream_to_docs(
            iter_spec_items(
                sp, fitq_default_calib=args.fitq_default_calib, seed=args.seed, want_rows=want, fallback_stats=fallback_stats
            ),
            want_rows=want,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
            pack_mode=args.pack_mode,
        )
        print(f"  [ar    {sp['id']:30s}] built {len(docs):4d}/{want}", flush=True)
        if len(docs) != want:
            raise RuntimeError(f"Arabic calib spec {sp['id']!r} built {len(docs)}/{want} rows (fail-closed P0-1 guard)!")
        ar_calib_docs.extend(docs)

    # Step 3: Build <=50% English + Code + STEM + Agentic + Global partition (248 * scale_mult rows)
    gen_calib_docs: List[Dict[str, Any]] = []
    for sp in GENERAL_CALIB_SPECS:
        want = int(sp["rows"]) * int(args.scale_mult)
        docs = pack_stream_to_docs(
            iter_spec_items(
                sp, fitq_default_calib=args.fitq_default_calib, seed=args.seed + 3, want_rows=want, fallback_stats=fallback_stats
            ),
            want_rows=want,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            encode_fn=encode_fn,
            guard=guard,
            spec=sp,
            pack_mode=args.pack_mode,
        )
        print(f"  [gen   {sp['id']:30s}] built {len(docs):4d}/{want}", flush=True)
        if len(docs) != want:
            raise RuntimeError(f"General calib spec {sp['id']!r} built {len(docs)}/{want} rows (fail-closed P0-1 guard)!")
        gen_calib_docs.extend(docs)

    merged_docs = ar_calib_docs + gen_calib_docs
    ar_pct = round(100.0 * len(ar_calib_docs) / max(1, len(merged_docs)), 2)
    if ar_pct < 50.0:
        raise RuntimeError(f"Built Arabic calibration share {ar_pct}% < 50.0% mandate!")

    # Step 4: Hard fail-closed zero-overlap verification
    ov = verify_zero_overlap([d["text"] for d in merged_docs], [d["text"] for d in ar_eval_docs])
    if not ov["passed"]:
        raise AssertionError(f"Zero-leak guard FAILED: {ov}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    p_ar = args.out_dir / "v7_bilingual_calib_arabic.jsonl.gz"
    p_gen = args.out_dir / "v7_bilingual_calib_general.jsonl.gz"
    p_merged = args.out_dir / "v7_bilingual_calib_merged.jsonl.gz"
    p_eval = args.out_dir / "v7_arabic_heldout_eval.jsonl.gz"

    files_out = {
        p_ar.name: write_jsonl_gz(p_ar, ar_calib_docs, prefix="v7ar"),
        p_gen.name: write_jsonl_gz(p_gen, gen_calib_docs, prefix="v7gen"),
        p_merged.name: write_jsonl_gz(p_merged, merged_docs, prefix="v7bi"),
        p_eval.name: write_jsonl_gz(p_eval, ar_eval_docs, prefix="v7arev"),
    }
    pers_rows = 0
    if args.emit_legacy_personalize:
        pers_docs = [d for d in ar_calib_docs if d["domain"] != "arabic_msa"][:96]
        p_pers = args.out_dir / "v7_arabic_personalize.jsonl.gz"
        files_out[p_pers.name] = write_jsonl_gz(p_pers, pers_docs, prefix="v7arp")
        pers_rows = len(pers_docs)

    manifest = {
        **build_schema_audit(scale_mult=args.scale_mult, pack_mode=args.pack_mode),
        "built_arabic_rows": len(ar_calib_docs),
        "built_general_rows": len(gen_calib_docs),
        "built_merged_rows": len(merged_docs),
        "built_arabic_share_pct": ar_pct,
        "built_personalize_rows": pers_rows,
        "built_arabic_eval_rows": len(ar_eval_docs),
        "fallback_events": fallback_stats,
        "overlap_audit": ov,
        "files": files_out,
    }
    p_man = args.out_dir / "v7_bilingual_manifest.json"
    p_man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[v7-bilingual] DONE ({args.pack_mode}): {len(ar_calib_docs)} AR ({ar_pct}%) + "
        f"{len(gen_calib_docs)} GEN = {len(merged_docs)} rows, 0 leaks!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
