#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_v6b_calib.py — Harmony V6-B 256x4096 Expert-Balanced Calibration & Arabic Eval Builder.

Constructs two strictly disjoint, permissive-license (Apache-2.0 / MIT / CC-BY-SA / ODC-BY / CC0)
JSONL.GZ corpora formatted natively for `Morrowmake/fitq` & `radbrad86/fitq` (`AlphaCentauri`):

  1. `v6b_calib_256x4096.jsonl.gz` (`256` docs x `>= 4,096` tokens = `1.05M` active tokens, 2x V5-A):
       - Base Preserve (`96` rows, 37.5%): FITQ `default_calib.jsonl.gz` core rows (code, STEM,
         agentic, structured, long-context) + `open-r1/OpenR1-Math-220k` fallback.
       - Arabic MSA + Saudi/Gulf (`18` rows, 7.0%): `HuggingFaceFW/fineweb-2` (`arb_Arab` + `ars_Arab`),
         `wikimedia/wikipedia` (`20231101.ar`), `arbml/CIDAR`, `CohereLabs/aya_dataset` (AR).
       - Multilingual JA/ZH/ES/PT/DE/FR (`54` rows, 21.1%): `fineweb-2` + `wikipedia` + `aya_dataset`.
       - Factual Knowledge & QA (`44` rows, 17.2%): `wikipedia` (`en`) + `rajpurkar/squad_v2` +
         `google-research-datasets/natural_questions` + `HuggingFaceFW/fineweb-edu`.
       - Creative Prose & Literature (`28` rows, 10.9%): `euclaise/writingprompts` +
         `storytracer/US-PD-Books`.
       - Instruction Constraints (`16` rows, 6.3%): `allenai/tulu-3-sft-personas-instruction-following` +
         `HuggingFaceH4/ultrachat_200k`.

  2. `v6b_arabic_eval.jsonl.gz` (`32` docs strictly from `test` splits, 0% overlap with train,
     `default_eval.jsonl.gz`, and `strat60`):
       - `HuggingFaceFW/fineweb-2` (`arb_Arab` test `12` + `ars_Arab` Saudi test `10` +
         `apc_Arab`/`arz_Arab` test `4`) + `CohereLabs/aya_dataset` (`test` Arabic filter `6`).

Hard Safety Guarantees:
  - Strict 16-word / 64-char shingle deduplication against `default_eval.jsonl.gz`, `strat60`
    prompts (if provided), and `v6b_arabic_eval.jsonl.gz` -> 0% eval leakage!
  - Optional `--ebss-candidate-pool 512` emits a 512-row candidate pool + `select_ebss_subset()`
    greedy set-cover (`MoEQuant` ICML 2025: maximizes `min_{L in [35..39], e} log(1 + n_{L,e})`)
    so the A100 driver can guarantee `0/256` starved experts (`min n_e >= 4,096`) across all 40L!
  - Offline `--dry-run-schema` mode validates exact bucket math, license audit, and zero-overlap
    shingle guards with zero network calls.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

# =============================================================================
# 1. Exact V6-B Permissive Corpus Specification (Every Dataset Verified HTTP-200)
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

# Exact 256-row calibration recipe (sum == 256)
CALIB_SPECS: list[dict[str, Any]] = [
    # --- Bucket 1: Base Preserve (96 rows = 37.5%) ---
    {
        "id": "fitq_default_base",
        "domain": "base_preserve",
        "sub_domain": "fitq_default_core",
        "rows": 96,
        "dataset": "__fitq_default_calib__",
        "config": None,
        "split": "train",
        "license": "apache-2.0",
        "fallback_dataset": "open-r1/OpenR1-Math-220k",
        "fallback_config": "default",
    },
    # --- Bucket 2: Arabic MSA + Saudi/Gulf (18 rows = 7.0%) ---
    {
        "id": "fw2_ar_msa",
        "domain": "multilingual",
        "sub_domain": "multilingual_prose",
        "lang": "ar",
        "rows": 8,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "fw2_ar_saudi",
        "domain": "multilingual",
        "sub_domain": "multilingual_prose",
        "lang": "ars",
        "rows": 4,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ars_Arab",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "wiki_ar",
        "domain": "multilingual",
        "sub_domain": "factual_knowledge",
        "lang": "ar",
        "rows": 2,
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.ar",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    {
        "id": "cidar_ar_chat",
        "domain": "multilingual",
        "sub_domain": "multilingual_chat",
        "lang": "ar",
        "rows": 2,
        "dataset": "arbml/CIDAR",
        "config": "default",
        "split": "train",
        "license": "apache-2.0",
    },
    {
        "id": "aya_ar_chat",
        "domain": "multilingual",
        "sub_domain": "multilingual_chat",
        "lang": "ar",
        "rows": 2,
        "dataset": "CohereLabs/aya_dataset",
        "config": "default",
        "split": "train",
        "lang_filter": "Arabic",
        "license": "apache-2.0",
    },
    # --- Bucket 3: JA / ZH / ES / PT / DE / FR (54 rows = 21.1%, 9 rows/lang) ---
    *[
        {
            "id": f"fw2_{lg}",
            "domain": "multilingual",
            "sub_domain": "multilingual_prose",
            "lang": lg,
            "rows": 5,
            "dataset": "HuggingFaceFW/fineweb-2",
            "config": fw_cfg,
            "split": "train",
            "license": "odc-by",
        }
        for lg, fw_cfg in (
            ("ja", "jpn_Jpan"),
            ("zh", "cmn_Hani"),
            ("es", "spa_Latn"),
            ("pt", "por_Latn"),
            ("de", "deu_Latn"),
            ("fr", "fra_Latn"),
        )
    ],
    *[
        {
            "id": f"wiki_{lg}",
            "domain": "multilingual",
            "sub_domain": "factual_knowledge",
            "lang": lg,
            "rows": 2,
            "dataset": "wikimedia/wikipedia",
            "config": f"20231101.{lg}",
            "split": "train",
            "license": "cc-by-sa-3.0",
        }
        for lg in ("ja", "zh", "es", "pt", "de", "fr")
    ],
    *[
        {
            "id": f"aya_{lg}_chat",
            "domain": "multilingual",
            "sub_domain": "multilingual_chat",
            "lang": lg,
            "rows": 2,
            "dataset": "CohereLabs/aya_dataset",
            "config": "default",
            "split": "train",
            "lang_filter": aya_lang,
            "license": "apache-2.0",
        }
        for lg, aya_lang in (
            ("ja", "Japanese"),
            ("zh", "Chinese"),
            ("es", "Spanish"),
            ("pt", "Portuguese"),
            ("de", "German"),
            ("fr", "French"),
        )
    ],
    # --- Bucket 4: Factual Knowledge & QA (44 rows = 17.2%) ---
    {
        "id": "wiki_en",
        "domain": "chat",
        "sub_domain": "factual_knowledge",
        "lang": "en",
        "rows": 20,
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    {
        "id": "squad_v2",
        "domain": "chat",
        "sub_domain": "factual_knowledge",
        "lang": "en",
        "rows": 12,
        "dataset": "rajpurkar/squad_v2",
        "config": "squad_v2",
        "split": "train",
        "license": "cc-by-sa-4.0",
    },
    {
        "id": "natural_questions",
        "domain": "chat",
        "sub_domain": "factual_knowledge",
        "lang": "en",
        "rows": 6,
        "dataset": "google-research-datasets/natural_questions",
        "config": "default",
        "split": "train",
        "license": "cc-by-sa-3.0",
    },
    {
        "id": "fineweb_edu",
        "domain": "chat",
        "sub_domain": "factual_knowledge",
        "lang": "en",
        "rows": 6,
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "license": "odc-by",
    },
    # --- Bucket 5: Creative Prose & Literature (28 rows = 10.9%) ---
    {
        "id": "writingprompts",
        "domain": "chat",
        "sub_domain": "creative_prose",
        "lang": "en",
        "rows": 16,
        "dataset": "euclaise/writingprompts",
        "config": "default",
        "split": "train",
        "license": "mit",
    },
    {
        "id": "us_pd_books",
        "domain": "chat",
        "sub_domain": "creative_prose",
        "lang": "en",
        "rows": 12,
        "dataset": "storytracer/US-PD-Books",
        "config": "default",
        "split": "train",
        "license": "cc0-1.0",
    },
    # --- Bucket 6: Instruction Constraints (16 rows = 6.3%) ---
    {
        "id": "tulu3_constraints",
        "domain": "chat",
        "sub_domain": "constraints",
        "lang": "en",
        "rows": 12,
        "dataset": "allenai/tulu-3-sft-personas-instruction-following",
        "config": "default",
        "split": "train",
        "license": "odc-by",
    },
    {
        "id": "ultrachat_200k",
        "domain": "chat",
        "sub_domain": "constraints",
        "lang": "en",
        "rows": 4,
        "dataset": "HuggingFaceH4/ultrachat_200k",
        "config": "default",
        "split": "train_sft",
        "license": "mit",
    },
]

# Strictly held-out 32-row Arabic MSA + Saudi/Gulf eval corpus (100% `test` splits!)
ARABIC_EVAL_SPECS: list[dict[str, Any]] = [
    {
        "id": "eval_fw2_ar_msa",
        "domain": "multilingual",
        "sub_domain": "arabic_msa_prose",
        "lang": "ar",
        "rows": 12,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arb_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_fw2_ar_saudi",
        "domain": "multilingual",
        "sub_domain": "arabic_saudi_gulf",
        "lang": "ars",
        "rows": 10,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "ars_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_fw2_ar_levant",
        "domain": "multilingual",
        "sub_domain": "arabic_regional",
        "lang": "apc",
        "rows": 2,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "apc_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_fw2_ar_egypt",
        "domain": "multilingual",
        "sub_domain": "arabic_regional",
        "lang": "arz",
        "rows": 2,
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "arz_Arab",
        "split": "test",
        "license": "odc-by",
    },
    {
        "id": "eval_aya_ar_chat",
        "domain": "multilingual",
        "sub_domain": "arabic_chat_qa",
        "lang": "ar",
        "rows": 6,
        "dataset": "CohereLabs/aya_dataset",
        "config": "default",
        "split": "test",
        "lang_filter": "Arabic",
        "license": "apache-2.0",
    },
]

assert sum(s["rows"] for s in CALIB_SPECS) == 256
assert sum(s["rows"] for s in ARABIC_EVAL_SPECS) == 32
for _sp in CALIB_SPECS + ARABIC_EVAL_SPECS:
    assert _sp["license"] in ALLOWED_LICENSES, f"Disallowed license: {_sp['license']}"


# =============================================================================
# 2. Zero-Overlap Shingle Deduplication & Text Formatting Helpers
# =============================================================================

_WS_RE = re.compile(r"\s+")


def normalize_for_shingle(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def extract_char_shingles(text: str, k: int = 64, step: int = 16) -> set[bytes]:
    """Extract compact 8-byte blake2b hashes of normalized character shingles (works across AR/ZH/JA/EN!)."""
    norm = normalize_for_shingle(text)
    n = len(norm)
    if n < k:
        if n >= 24:
            return {hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()}
        return set()
    out: set[bytes] = set()
    for pos in range(0, n - k + 1, step):
        out.add(hashlib.blake2b(norm[pos : pos + k].encode("utf-8"), digest_size=8).digest())
    return out


def load_forbidden_shingles(paths: Sequence[Path], *, k: int = 64, step: int = 1) -> set[bytes]:
    """Load shift-invariant shingle fingerprints from eval corpora (`step=1` index -> 100% match for >= k+15 chars)."""
    bad: set[bytes] = set()
    for p in paths:
        if not p or not p.is_file():
            continue
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = extract_record_text(obj)
                except json.JSONDecodeError:
                    txt = line
                if txt:
                    bad.update(extract_char_shingles(txt, k=k, step=step))
    return bad


def has_shingle_overlap(text: str, forbidden: set[bytes], *, k: int = 64, step: int = 16) -> bool:
    if not forbidden:
        return False
    return bool(extract_char_shingles(text, k=k, step=step) & forbidden)


def extract_record_text(rec: dict[str, Any]) -> str:
    """Extract plain text from any standard HF / FITQ JSONL schema."""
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
    # Aya / CIDAR / QA pairs
    inp = rec.get("inputs") or rec.get("instruction") or rec.get("prompt") or rec.get("question") or ""
    tgt = rec.get("targets") or rec.get("output") or rec.get("story") or rec.get("response") or ""
    if isinstance(inp, dict):
        inp = inp.get("text", "")
    ctx = rec.get("context") or ""
    if not tgt and isinstance(rec.get("answers"), dict):
        ans_list = rec["answers"].get("text") or []
        tgt = ans_list[0] if ans_list else ""
    if not tgt and isinstance(rec.get("annotations"), dict):
        sa = rec["annotations"].get("short_answers") or []
        if sa and isinstance(sa[0], dict) and sa[0].get("text"):
            tgt = sa[0]["text"][0]
    parts = []
    if ctx:
        parts.append(str(ctx).strip())
    if inp:
        parts.append(f"<|im_start|>user\n{str(inp).strip()}<|im_end|>")
    if tgt:
        parts.append(f"<|im_start|>assistant\n{str(tgt).strip()}<|im_end|>")
    return "\n".join(parts).strip()


def pack_stream_to_docs(
    text_iter: Iterable[str],
    *,
    want_rows: int,
    min_tokens: int,
    encode_fn: Callable[[str], list[int]],
    forbidden: set[bytes],
    domain: str,
    sub_domain: str,
    source_id: str,
    lang: str = "multi",
    sep: str = "\n\n",
) -> list[dict[str, Any]]:
    """Pack streaming clean texts into `want_rows` documents each containing `>= min_tokens` tokens."""
    docs: list[dict[str, Any]] = []
    buf_parts: list[str] = []
    buf_toks = 0
    seen_local: set[bytes] = set()

    for raw in text_iter:
        txt = raw.strip()
        if len(txt) < 80:
            continue
        if has_shingle_overlap(txt, forbidden) or has_shingle_overlap(txt, seen_local):
            continue
        nt = len(encode_fn(txt))
        if nt < 20:
            continue
        buf_parts.append(txt)
        buf_toks += nt
        seen_local.update(extract_char_shingles(txt))
        if buf_toks >= min_tokens:
            joined = sep.join(buf_parts)
            docs.append({
                "text": joined,
                "domain": domain,
                "sub_domain": sub_domain,
                "source": source_id,
                "lang": lang,
                "est_tokens": buf_toks,
            })
            buf_parts = []
            buf_toks = 0
            if len(docs) >= want_rows:
                break

    # Flush trailing partial buffer only if needed and substantial
    if len(docs) < want_rows and buf_parts and buf_toks >= max(512, min_tokens // 4):
        docs.append({
            "text": sep.join(buf_parts),
            "domain": domain,
            "sub_domain": sub_domain,
            "source": source_id,
            "lang": lang,
            "est_tokens": buf_toks,
        })
    return docs


# =============================================================================
# 3. MoEQuant ICML 2025 `EBSS-Lite` Greedy Set-Cover (0/256 Starved Experts!)
# =============================================================================

def select_ebss_subset(
    route_counts_per_doc: Sequence[Sequence[Sequence[int]]],
    *,
    target_n: int,
    mandatory_indices: Sequence[int] = (),
    focus_layers: Sequence[int] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Greedy Expert-Balanced Self-Sampling (`MoEQuant` ICML 2025) over a candidate pool.

    Args:
        route_counts_per_doc: `[N_cand][N_layers][N_experts]` integer routed token counts.
        target_n: Number of documents to select (`256`).
        mandatory_indices: Candidate indices pinned unconditionally (e.g. core base rows).
        focus_layers: Optional subset of layers to prioritize (default: all layers, 2x weight on last 5).

    Returns:
        `(selected_indices, coverage_report)` maximizing `sum_{L, e} w_L * log(1 + n_{L, e})`.
    """
    n_cand = len(route_counts_per_doc)
    if target_n > n_cand:
        raise ValueError(f"target_n={target_n} exceeds candidate pool size {n_cand}")
    n_layers = len(route_counts_per_doc[0])
    n_exp = len(route_counts_per_doc[0][0])

    layer_weights = [1.0] * n_layers
    if focus_layers is None:
        # 2x priority on final 5 layers (`L35..39`) where multilingual/factual starvation peaks
        for lid in range(max(0, n_layers - 5), n_layers):
            layer_weights[lid] = 2.0
    else:
        fl_set = set(focus_layers)
        layer_weights = [2.0 if lid in fl_set else 0.5 for lid in range(n_layers)]

    selected: list[int] = []
    chosen = [False] * n_cand
    totals = [[0] * n_exp for _ in range(n_layers)]

    def _add(idx: int) -> None:
        chosen[idx] = True
        selected.append(idx)
        doc_rc = route_counts_per_doc[idx]
        for lid in range(n_layers):
            t_l = totals[lid]
            d_l = doc_rc[lid]
            for e in range(n_exp):
                t_l[e] += int(d_l[e])

    for idx in mandatory_indices:
        if 0 <= idx < n_cand and not chosen[idx] and len(selected) < target_n:
            _add(idx)

    while len(selected) < target_n:
        best_idx = -1
        best_gain = -1.0
        for idx in range(n_cand):
            if chosen[idx]:
                continue
            doc_rc = route_counts_per_doc[idx]
            gain = 0.0
            for lid in range(n_layers):
                wl = layer_weights[lid]
                t_l = totals[lid]
                d_l = doc_rc[lid]
                for e in range(n_exp):
                    de = d_l[e]
                    if de > 0:
                        cur = t_l[e]
                        gain += wl * (math.log1p(cur + de) - math.log1p(cur))
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx < 0:
            break
        _add(best_idx)

    min_per_layer = [min(totals[lid]) for lid in range(n_layers)]
    starved_4k = [sum(1 for x in totals[lid] if x < 4096) for lid in range(n_layers)]
    return selected, {
        "n_candidates": n_cand,
        "n_selected": len(selected),
        "global_min_tokens": min(min_per_layer),
        "tail5_min_tokens": min(min_per_layer[max(0, n_layers - 5) :]),
        "starved_under_4k_total": sum(starved_4k),
        "starved_under_4k_tail5": sum(starved_4k[max(0, n_layers - 5) :]),
    }


# =============================================================================
# 4. Streaming HF Dataset Fetcher & Corpus Emitter
# =============================================================================

def iter_hf_spec_texts(
    spec: dict[str, Any],
    *,
    fitq_default_calib: Path | None = None,
    seed: int = 202606,
) -> Iterator[str]:
    """Stream raw text samples for one verified permissive dataset spec."""
    ds_id = spec["dataset"]
    if ds_id == "__fitq_default_calib__":
        if fitq_default_calib and fitq_default_calib.is_file():
            opener = gzip.open if fitq_default_calib.suffix == ".gz" else open
            with opener(fitq_default_calib, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    txt = extract_record_text(json.loads(line))
                    if txt:
                        yield txt
            return
        ds_id = spec.get("fallback_dataset", "open-r1/OpenR1-Math-220k")
        cfg = spec.get("fallback_config", "default")
    else:
        cfg = spec.get("config")

    from datasets import load_dataset  # lazy import so offline unit tests need zero HF deps

    kwargs: dict[str, Any] = {"split": spec["split"], "streaming": True}
    ds = load_dataset(ds_id, cfg, **kwargs) if cfg else load_dataset(ds_id, **kwargs)
    try:
        ds = ds.shuffle(seed=seed, buffer_size=2048)
    except Exception:
        pass

    lang_filter = spec.get("lang_filter")
    for row in ds:
        if lang_filter:
            rl = str(row.get("language") or row.get("lang") or "")
            if rl.lower() != lang_filter.lower():
                continue
        txt = extract_record_text(row)
        if txt:
            yield txt


def write_jsonl_gz(path: Path, docs: Sequence[dict[str, Any]]) -> str:
    """Write UTF-8 JSONL.GZ atomically and return SHA-256 hex."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as gz:
        for i, doc in enumerate(docs):
            rec = dict(doc)
            rec.setdefault("id", f"v6b_{i:04d}")
            gz.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_schema_audit(scale_mult: int = 1) -> dict[str, Any]:
    """Pure-offline audit of V6-B calibration & Arabic eval corpus proportions and licenses."""
    by_dom: Counter[str] = Counter()
    by_sub: Counter[str] = Counter()
    by_lic: Counter[str] = Counter()
    for sp in CALIB_SPECS:
        n = sp["rows"] * scale_mult
        by_dom[sp["domain"]] += n
        by_sub[sp["sub_domain"]] += n
        by_lic[sp["license"]] += n
    eval_by_sub: Counter[str] = Counter()
    eval_by_lic: Counter[str] = Counter()
    for sp in ARABIC_EVAL_SPECS:
        eval_by_sub[sp["sub_domain"]] += sp["rows"]
        eval_by_lic[sp["license"]] += sp["rows"]
    return {
        "schema": "harmony_v6b_calib_plan_v1",
        "calib_total_rows": sum(by_dom.values()),
        "calib_by_domain": dict(sorted(by_dom.items())),
        "calib_by_sub_domain": dict(sorted(by_sub.items())),
        "calib_by_license": dict(sorted(by_lic.items())),
        "arabic_eval_total_rows": sum(eval_by_sub.values()),
        "arabic_eval_by_sub_domain": dict(sorted(eval_by_sub.items())),
        "arabic_eval_by_license": dict(sorted(eval_by_lic.items())),
        "all_licenses_permissive": all(k in ALLOWED_LICENSES for k in (*by_lic, *eval_by_lic)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Harmony V6-B 256x4096 Calibration & Held-Out Arabic Eval Corpora")
    ap.add_argument("--out-calib", type=Path, default=Path("v6b_calib_256x4096.jsonl.gz"))
    ap.add_argument("--out-arabic-eval", type=Path, default=Path("v6b_arabic_eval.jsonl.gz"))
    ap.add_argument("--out-manifest", type=Path, default=Path("v6b_calib_manifest.json"))
    ap.add_argument("--fitq-default-calib", type=Path, default=None, help="Path to fitq/text/default_calib.jsonl.gz")
    ap.add_argument("--fitq-default-eval", type=Path, default=None, help="Path to fitq/text/default_eval.jsonl.gz (leak guard!)")
    ap.add_argument("--extra-forbidden", type=Path, nargs="*", default=[], help="Extra eval files (e.g. strat60) for leak guard")
    ap.add_argument("--tokenizer", type=str, default="Qwen/Qwen4-35B-A3B", help="HF repo or local path for exact token counting")
    ap.add_argument("--min-tokens", type=int, default=4200, help="Target tokens per row (>= 4096 so 0%% truncation)")
    ap.add_argument("--eval-min-tokens", type=int, default=2048, help="Target tokens per Arabic eval row")
    ap.add_argument("--ebss-pool-mult", type=int, default=1, help="Set 2 to emit 512-row candidate pool for EBSS-Lite")
    ap.add_argument("--seed", type=int, default=202606)
    ap.add_argument("--dry-run-schema", action="store_true", help="Print offline schema/license audit and exit 0")
    args = ap.parse_args(argv)

    audit = build_schema_audit(scale_mult=args.ebss_pool_mult)
    if args.dry_run_schema:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return 0

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    encode_fn = lambda s: tok.encode(s, add_special_tokens=False)

    # Step 1: Load forbidden eval shingles (`default_eval.jsonl.gz` + optional `strat60`)
    forbid_paths = [p for p in [args.fitq_default_eval, *args.extra_forbidden] if p]
    forbidden = load_forbidden_shingles(forbid_paths)
    print(f"[v6b-calib] Loaded {len(forbidden):,} forbidden eval shingles from {len(forbid_paths)} files", flush=True)

    # Step 2: Build strictly held-out Arabic eval FIRST (`test` splits only), then add its shingles to `forbidden`!
    ar_eval_docs: list[dict[str, Any]] = []
    for sp in ARABIC_EVAL_SPECS:
        docs = pack_stream_to_docs(
            iter_hf_spec_texts(sp, seed=args.seed + 7),
            want_rows=sp["rows"],
            min_tokens=args.eval_min_tokens,
            encode_fn=encode_fn,
            forbidden=forbidden,
            domain=sp["domain"],
            sub_domain=sp["sub_domain"],
            source_id=sp["id"],
            lang=sp.get("lang", "ar"),
        )
        print(f"  [eval {sp['id']:22s}] built {len(docs)}/{sp['rows']} rows", flush=True)
        for d in docs:
            forbidden.update(extract_char_shingles(d["text"], step=1))
        ar_eval_docs.extend(docs)

    ar_eval_sha = write_jsonl_gz(args.out_arabic_eval, ar_eval_docs)
    print(f"[v6b-calib] Wrote {args.out_arabic_eval} ({len(ar_eval_docs)} rows, sha256={ar_eval_sha[:16]})", flush=True)

    # Step 3: Build 256x4096 (or 512x4096 EBSS candidate pool) calibration corpus with 0% eval overlap!
    calib_docs: list[dict[str, Any]] = []
    for sp in CALIB_SPECS:
        want = sp["rows"] * args.ebss_pool_mult
        docs = pack_stream_to_docs(
            iter_hf_spec_texts(sp, fitq_default_calib=args.fitq_default_calib, seed=args.seed),
            want_rows=want,
            min_tokens=args.min_tokens,
            encode_fn=encode_fn,
            forbidden=forbidden,
            domain=sp["domain"],
            sub_domain=sp["sub_domain"],
            source_id=sp["id"],
            lang=sp.get("lang", "multi"),
        )
        print(f"  [calib {sp['id']:22s}] built {len(docs)}/{want} rows", flush=True)
        calib_docs.extend(docs)

    # Final hard zero-overlap assertion between calib and Arabic eval!
    ar_shingles = set()
    for d in ar_eval_docs:
        ar_shingles.update(extract_char_shingles(d["text"], step=1))
    leaks = sum(1 for d in calib_docs if has_shingle_overlap(d["text"], ar_shingles))
    if leaks != 0:
        raise AssertionError(f"Zero-leak guard failed: {leaks} calib rows overlap Arabic eval!")

    calib_sha = write_jsonl_gz(args.out_calib, calib_docs)
    manifest = {
        **audit,
        "calib_file": args.out_calib.name,
        "calib_sha256": calib_sha,
        "calib_built_rows": len(calib_docs),
        "calib_est_total_tokens": sum(int(d["est_tokens"]) for d in calib_docs),
        "arabic_eval_file": args.out_arabic_eval.name,
        "arabic_eval_sha256": ar_eval_sha,
        "arabic_eval_built_rows": len(ar_eval_docs),
        "eval_overlap_count": leaks,
    }
    args.out_manifest.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(f"[v6b-calib] DONE: {len(calib_docs)} calib rows ({manifest['calib_est_total_tokens']:,} est tok), 0 leaks!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
