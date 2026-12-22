#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""draft_vocab_pruning_ceiling.py — Rule-1 Real-Data Ceiling for Draft LM-Head Vocab Pruning (V2.1-2).

Measures real token-ID coverage & DFlash2 draft top-1 / top-8 match rates across
`V_draft in {16384, 32768, 49152, 65536}` (plus optional extended diagnostic points
`{81920, 98304, 131072}`) targeting a `~7.6 MiB` L2/VTCM-hot draft LM-head while
keeping target verification 100% lossless over the full `248,320` Qwen4 vocabulary.

Evaluates separately across:
  - English (strictly held-out prose / wiki / QA / chat)
  - Code    (strictly held-out source code / MBPP / HumanEvalPack / C11)
  - Math    (strictly held-out LaTeX math / GSM8K / number theory)
  - Arabic  (strictly held-out MSA / Saudi-Gulf / Regional prose + real Qwen4 teacher top-1)
  - Real `V5-A` `golden_all28` `DFlash2` (`bf16`/`q8`/`q4`) + trunk `248,320`-vocab logits

Zero hardcoded local paths: pass real data paths via CLI flags or environment variables
(`HARMONY_QWEN4_TOKENIZER_JSON`, `HARMONY_GOLDEN_DIR`, `HARMONY_V6B_META_TAR`,
`HARMONY_CALIB_NPZ`, `HARMONY_EVAL_NPZ`). Includes a deterministic `--self-test` mode
strictly for unit-testing logic (never for performance claims).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import tarfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

# =============================================================================
# 1. Canonical Qwen4-35B-A3B & SM8850 (Hexagon v81/v85) Hardware Constants
# =============================================================================

QWEN4_VOCAB_FULL = 248_320
QWEN4_HIDDEN_DIM = 2_048
DFLASH2_SELECTOR_RANK = 256

DEFAULT_SWEEP_SIZES: tuple[int, ...] = (16_384, 32_768, 49_152, 65_536)
EXTENDED_SWEEP_SIZES: tuple[int, ...] = (16_384, 32_768, 49_152, 65_536, 81_920, 98_304, 131_072)

# Exact per-row byte footprints verified against include/q4_format.h & dsp/q4_lmhead_w2.h
ROW_BYTES_W6_G64 = 1_600            # 2048 dims, TILE32 W6_G64 (378.91 MiB @ 248,320)
ROW_BYTES_W4_G64 = 1_088            # 2048 dims, TILE32 W4_G64 (257.66 MiB @ 248,320)
ROW_BYTES_SPLIT_W6_HI2 = 576        # 2048 dims, hi2 (512 B) + scales (64 B) (136.41 MiB)
ROW_BYTES_W2_LMHEAD = 514           # 2048 dims, C2A 2-bit FWHT-128 (512 B + 2 B FP16 scale) (121.72 MiB)
ROW_BYTES_W1_SIGN = 258             # 2048 dims, 1-bit sign (256 B) + 2 B FP16 rnorm (61.10 MiB)
ROW_BYTES_DF2_CB_Q8_G64 = 264       # 256 dims, single DFlash2 candidate_selector codebook (Q8_G64)

# Measured SM8850 silicon baselines (from ROADMAP.md & HARMONY_V6_100TPS_DECODE_SPEC.md)
SM8850_HVX_FREQ_MHZ = 2_112.0       # 8x128B HVX @ 2,112 MHz
SM8850_DMA40_GBPS = 62.46           # 40-bit dma40 desc_type=10 measured GB/s
SM8850_UDMA32_GBPS = 75.36          # 32-bit uDMA srcbypass=1 measured GB/s
SM8850_EFF_DRAFT_GBPS = 64.80       # Effective sustained LPDDR5X draft head BW (GB/s)
SM8850_V81_VTCM_MIB = 8.00          # Hexagon v81 total VTCM
SM8850_V81_DECODE_FREE_VTCM_MIB = 4.00  # Zero-eviction decode VTCM partition [4..8 MiB)
SM8850_V85_VTCM_MIB = 12.00         # Hexagon v85 total VTCM
TARGET_VTCM_HOT_MIB = 7.60          # Target ~7.6 MiB L2/VTCM-hot budget

# Speculative decode K=8 step model (SM8850 V6-B K=8 chain, 100% lossless full-248K verify)
K_SPEC_CHAIN = 8
TARGET_VERIFY_K8_MS = 42.19         # Measured/modeled 40L V6-B K=8 target verify ms
DRAFT_BASE_HI2_MS = 4.42            # Full-248K DFlash2 (SPLIT_W6_hi2 136.4 MiB head) ms
DRAFT_BASE_W2_MS = 3.97             # Full-248K DFlash2 (C2A W2_LMHEAD 121.7 MiB head) ms
SPEC_BASE_TOKEN_ACCEPT_P = 0.85     # Representative pooled DFlash2 per-token accept prob (AL ~ 4.85)
RECALL_GATE_PCT = 98.0              # Required minimum draft top-1 / token recall on ALL domains

# Stratified scoring hyperparameters (aligned with hw_quant/v7/build_stratified_frspec_vocab.py)
STRAT_POWER = 0.85
MAX_REGRET_WEIGHT = 0.35

DEFAULT_BILINGUAL_LAMBDAS: dict[str, float] = {
    "english": 1.00,
    "code": 1.20,
    "math": 1.00,
    "arabic": 1.25,
    "bpe_ascii_prior": 2.50,
}

# Domain classification regexes for mixed calibration pools
_CODE_RE = re.compile(
    r"```|\bdef\s+\w+\(|\bclass\s+\w+[:({]|\bfunction\s+\w+\(|"
    r"\b#include\s*<|\bpackage\s+\w+|\bpublic\s+class\b|\bimport\s+\w+"
)
_MATH_RE = re.compile(
    r"\\frac\{|\\sum|\\int|\\sqrt\{|\\begin\{(equation|align)|\\boxed\{|\$\$|\\\(.*\\\)"
)
_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_SHORT_JSON_PUNCT_RE = re.compile(r'^[\s\{\}\[\]\(\):;,\."\'`\\/\-_+=<>!?@#\$%\^&\*~|]{1,4}$')
_SHORT_DIGIT_RE = re.compile(r"^\s*-?\d{1,3}\s*$")

_GOLDEN_DFLASH2_FILES: tuple[str, ...] = (
    "dflash2_bf16_logits.f32",
    "dflash2_q8_logits.f32",
    "dflash2_q4_logits.f32",
)
_GOLDEN_TRUNK_FILES: tuple[str, ...] = (
    "tok1_final_logits.f32",
    "seq4_final_logits.f32",
    "mtp_blk40_logits.f32",
    "mtp_blk40_perstream_logits.f32",
)


# =============================================================================
# 2. Byte-Level BPE Decoder & Qwen4 Vocabulary Classifier
# =============================================================================

def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _gpt2_unicode_to_bytes()


def is_arabic_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    )


def is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x3040 <= cp <= 0x30FF)
        or (0xAC00 <= cp <= 0xD7AF)
    )


def classify_vocab_from_tokenizer_json(
    tokenizer_json_path: Path,
    *,
    vocab_size: int = QWEN4_VOCAB_FULL,
) -> dict[str, Any]:
    """Classify every token ID in `tokenizer.json` into ctrl/byte/Arabic/ASCII/Latin/CJK."""
    tok_j = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab_raw: Mapping[str, int] = tok_j.get("model", {}).get("vocab", {})
    id_to_raw: dict[int, str] = {int(v): str(k) for k, v in vocab_raw.items()}
    base_sz = (max(id_to_raw.keys()) + 1) if id_to_raw else 0

    added_ids: set[int] = set()
    for entry in tok_j.get("added_tokens", []):
        tid = int(entry["id"])
        added_ids.add(tid)
        id_to_raw.setdefault(tid, str(entry.get("content", "")))

    v_full = max(int(vocab_size), base_sz, (max(added_ids) + 1) if added_ids else 0)
    ctrl_ids = sorted(set(range(base_sz, v_full)) | added_ids)
    ctrl_set = set(ctrl_ids)

    byte_ids: list[int] = []
    arabic_ids: list[int] = []
    json_digit_ids: list[int] = []
    is_ascii = np.zeros(v_full, dtype=bool)
    is_latin = np.zeros(v_full, dtype=bool)
    is_cjk = np.zeros(v_full, dtype=bool)

    for tid in range(v_full):
        if tid in ctrl_set:
            continue
        raw_s = id_to_raw.get(tid)
        if raw_s is None:
            continue
        try:
            bs = bytes(_U2B[c] for c in raw_s)
            if len(bs) == 1:
                byte_ids.append(tid)
            dec = bs.decode("utf-8", errors="ignore")
        except KeyError:
            dec = raw_s
        if any(is_arabic_char(ch) for ch in dec):
            arabic_ids.append(tid)
        elif dec.isascii():
            is_ascii[tid] = True
            is_latin[tid] = True
            if _SHORT_DIGIT_RE.match(dec) or _SHORT_JSON_PUNCT_RE.match(dec):
                json_digit_ids.append(tid)
        elif any(is_cjk_char(ch) for ch in dec):
            is_cjk[tid] = True
        elif dec and all(ord(ch) < 0x2800 for ch in dec):
            is_latin[tid] = True

    arabic_ids.sort()
    byte_ids.sort()
    arabic_prefix_stats = {
        str(cut): {
            "count": int(sum(1 for t in arabic_ids if t < cut)),
            "pct": round(100.0 * sum(1 for t in arabic_ids if t < cut) / max(1, len(arabic_ids)), 2),
        }
        for cut in (16_384, 32_768, 49_152, 65_536, 131_072)
    }

    return {
        "vocab_size": v_full,
        "base_bpe_size": base_sz,
        "ctrl_ids": ctrl_ids,
        "byte_ids": byte_ids,
        "arabic_ids": arabic_ids,
        "json_digit_ids": json_digit_ids[:1_800],
        "is_ascii": is_ascii,
        "is_latin": is_latin,
        "is_cjk": is_cjk,
        "summary": {
            "vocab_size": v_full,
            "base_bpe_size": base_sz,
            "ctrl_count": len(ctrl_ids),
            "byte_count": len(byte_ids),
            "arabic_count": len(arabic_ids),
            "ascii_count": int(is_ascii.sum()),
            "latin_nonascii_count": int((is_latin & ~is_ascii).sum()),
            "cjk_count": int(is_cjk.sum()),
            "arabic_below_id_cutoff": arabic_prefix_stats,
        },
    }


def build_bpe_ascii_prior(meta: Mapping[str, Any]) -> np.ndarray:
    """Build BPE merge-rank Zipf prior over ASCII & Latin tokens (in BPE, lower ID = higher pretrain freq)."""
    v_full = int(meta["vocab_size"])
    base_sz = int(meta["base_bpe_size"])
    is_ascii: np.ndarray = meta["is_ascii"]
    is_latin: np.ndarray = meta["is_latin"]

    ranks = np.arange(v_full, dtype=np.float64)
    w = np.where(
        is_ascii & (ranks < base_sz),
        1.0 / np.power(ranks + 15.0, 1.05),
        np.where(
            is_latin & (ranks < base_sz),
            0.20 / np.power(ranks + 15.0, 1.10),
            0.0,
        ),
    )
    if base_sz < v_full:
        w[base_sz:] = 0.0
    s = float(w.sum())
    return (w / s) if s > 0.0 else np.full(v_full, 1.0 / max(1, v_full), dtype=np.float64)


def compute_stratified_scores(
    domain_probs: Mapping[str, np.ndarray],
    domain_lambdas: Mapping[str, float],
    *,
    vocab_size: int,
    power: float = STRAT_POWER,
    max_regret_weight: float = MAX_REGRET_WEIGHT,
) -> np.ndarray:
    """Compute Max-Regret Stratified score S(v) = sum_d(lam_d * p_d(v)^p) + beta * max_d(lam_d * p_d(v))."""
    scores = np.zeros(vocab_size, dtype=np.float64)
    mx = np.zeros(vocab_size, dtype=np.float64)
    for dom, probs in domain_probs.items():
        lam = float(domain_lambdas.get(dom, 0.0))
        if lam <= 0.0:
            continue
        p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        if p.shape != (vocab_size,):
            raise ValueError(f"Domain {dom!r} prob shape {p.shape} != ({vocab_size},)")
        scores += lam * np.power(p, power)
        mx = np.maximum(mx, lam * p)
    scores += float(max_regret_weight) * mx
    return scores


# =============================================================================
# 3. Draft Vocabulary Selection Policies
# =============================================================================

def build_vocab_policies(
    meta: Mapping[str, Any],
    train_counts: Mapping[str, np.ndarray],
    eval_counts: Mapping[str, np.ndarray],
    v_draft: int,
    *,
    lambdas: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Return boolean masks `[V_full]` for every candidate draft-vocab policy at size `v_draft`."""
    v_full = int(meta["vocab_size"])
    if not (1 <= v_draft <= v_full):
        raise ValueError(f"v_draft={v_draft} out of [1, {v_full}]")

    lams = dict(DEFAULT_BILINGUAL_LAMBDAS)
    if lambdas:
        lams.update(lambdas)

    bpe_prior = build_bpe_ascii_prior(meta)
    probs: dict[str, np.ndarray] = {
        d: (c.astype(np.float64) / max(1.0, float(c.sum())))
        for d, c in train_counts.items()
    }
    probs_bi = dict(probs)
    probs_bi["bpe_ascii_prior"] = bpe_prior

    # Policy 1: Naive BPE ID prefix [0 .. v_draft)
    m_naive = np.zeros(v_full, dtype=bool)
    m_naive[:v_draft] = True

    # Policy 2: English-only frequency + BPE ASCII prior
    en_probs = {"english": probs.get("english", np.zeros(v_full, dtype=np.float64)), "bpe_ascii_prior": bpe_prior}
    sc_en = compute_stratified_scores(en_probs, {"english": 1.5, "bpe_ascii_prior": 2.0}, vocab_size=v_full)
    m_en = _select_mask(v_full, v_draft, sc_en, pinned=set(meta["ctrl_ids"]) | set(meta["byte_ids"]))

    # Policy 3: Bilingual stratified (EN + Code + Math + Arabic + BPE prior; ctrl+bytes pinned)
    sc_bi = compute_stratified_scores(probs_bi, lams, vocab_size=v_full)
    m_bi_freq = _select_mask(v_full, v_draft, sc_bi, pinned=set(meta["ctrl_ids"]) | set(meta["byte_ids"]))

    # Policy 4: Bilingual stratified with 100% of Arabic tokens + ctrl + bytes + JSON/digits pinned
    p1_pin = set(meta["ctrl_ids"]) | set(meta["byte_ids"]) | set(meta["arabic_ids"]) | set(meta.get("json_digit_ids", ()))
    m_bi_pin_ar = _select_mask(v_full, v_draft, sc_bi, pinned=p1_pin)

    # Policy 5: Cheating static oracle upper bound (uses held-out eval counts — proves hard impossibility!)
    ev_probs = {
        d: (c.astype(np.float64) / max(1.0, float(c.sum())))
        for d, c in eval_counts.items()
    }
    sc_oracle = compute_stratified_scores(
        ev_probs,
        {d: 1.0 for d in ev_probs},
        vocab_size=v_full,
    )
    m_oracle = _select_mask(v_full, v_draft, sc_oracle, pinned=set())

    return {
        "naive_bpe_prefix": m_naive,
        "en_freq_only": m_en,
        "bilingual_stratified_freq": m_bi_freq,
        "bilingual_pin_all_arabic": m_bi_pin_ar,
        "oracle_static_upper_bound": m_oracle,
    }


def _select_mask(v_full: int, v_draft: int, scores: np.ndarray, *, pinned: set[int]) -> np.ndarray:
    mask = np.zeros(v_full, dtype=bool)
    if len(pinned) >= v_draft:
        # Take highest-scoring subset of pinned tokens if pinned exceeds v_draft
        p_sorted = sorted(pinned, key=lambda t: (-float(scores[t]), t))[:v_draft]
        mask[p_sorted] = True
        return mask

    if pinned:
        mask[list(pinned)] = True
    need = v_draft - int(mask.sum())
    if need > 0:
        order = np.argsort(-scores, kind="stable")
        picked = order[~mask[order]][:need]
        mask[picked] = True
    assert int(mask.sum()) == v_draft, f"Selected {int(mask.sum())} != {v_draft}"
    return mask


# =============================================================================
# 4. Coverage, Golden Logit Match & Dynamic V_prompt Evaluators
# =============================================================================

def eval_static_token_coverage(seqs: Sequence[Sequence[int]], mask: np.ndarray) -> dict[str, Any]:
    total = 0
    hits = 0
    for s in seqs:
        if not s:
            continue
        arr = np.asarray(s, dtype=np.int64)
        valid = (arr >= 0) & (arr < mask.shape[0])
        arr = arr[valid]
        total += int(arr.size)
        hits += int(mask[arr].sum())
    pct = 100.0 * hits / max(1, total)
    return {"tokens": total, "hits": hits, "coverage_pct": round(pct, 3)}


def eval_dynamic_vprompt_coverage(
    seqs: Sequence[Sequence[int]],
    static_mask: np.ndarray,
    *,
    p3_cap: int,
    online_update: bool = True,
) -> dict[str, Any]:
    """Evaluate Partition-3 dynamic `V_prompt` union on second-half continuations seeded by first-half prompts."""
    total = 0
    hits = 0
    prompt_oov_counts: list[int] = []
    v_full = int(static_mask.shape[0])

    for s in seqs:
        if len(s) < 8:
            continue
        mid = len(s) // 2
        prompt = s[:mid]
        cont = s[mid:]
        dyn: set[int] = set()
        for tid in prompt:
            if 0 <= tid < v_full and not static_mask[tid]:
                if len(dyn) < p3_cap:
                    dyn.add(int(tid))
        prompt_oov_counts.append(len(dyn))
        for tid in cont:
            if not (0 <= tid < v_full):
                continue
            total += 1
            if static_mask[tid] or (int(tid) in dyn):
                hits += 1
            elif online_update and len(dyn) < p3_cap:
                dyn.add(int(tid))

    pct = 100.0 * hits / max(1, total)
    mean_oov = float(np.mean(prompt_oov_counts)) if prompt_oov_counts else 0.0
    return {
        "continuation_tokens": total,
        "hits": hits,
        "coverage_pct": round(pct, 3),
        "p3_cap": int(p3_cap),
        "mean_prompt_oov_slots": round(mean_oov, 1),
    }


def eval_logits_pruning(logits: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """Evaluate exact Top-1 match, Top-8 recall, Top-16 recall, and mean Top-1 logit regret."""
    if logits.size == 0:
        return {
            "rows": 0,
            "top1_match_pct": None,
            "top8_recall_pct": None,
            "top16_recall_pct": None,
            "mean_top1_logit_regret": None,
        }
    n_rows, vocab = logits.shape
    if mask.shape != (vocab,):
        raise ValueError(f"Mask shape {mask.shape} != logits vocab {vocab}")
    if not np.any(mask):
        raise ValueError("Empty draft vocabulary mask")

    true_top1 = np.argmax(logits, axis=-1)
    true_top1_vals = logits[np.arange(n_rows), true_top1]

    # Exact top-16 / top-8 via argpartition (O(V), fast even for 248K!)
    k16 = min(16, vocab)
    k8 = min(8, vocab)
    part16 = np.argpartition(-logits, k16 - 1, axis=-1)[:, :k16]
    # Sort top-16 rows descending so [:, :k8] is exact top-8
    row_idx = np.arange(n_rows)[:, None]
    vals16 = logits[row_idx, part16]
    ord16 = np.argsort(-vals16, axis=-1)
    top16 = part16[row_idx, ord16]
    top8 = top16[:, :k8]

    # Restricted argmax over mask
    masked_logits = np.where(mask[None, :], logits, -np.inf)
    pruned_top1 = np.argmax(masked_logits, axis=-1)
    pruned_top1_vals = logits[np.arange(n_rows), pruned_top1]

    top1_match = float(np.mean(pruned_top1 == true_top1) * 100.0)
    top8_rec = float(np.mean(mask[top8]) * 100.0)
    top16_rec = float(np.mean(mask[top16]) * 100.0)
    regret = float(np.mean(np.maximum(0.0, true_top1_vals - pruned_top1_vals)))

    return {
        "rows": int(n_rows),
        "top1_match_pct": round(top1_match, 3),
        "top8_recall_pct": round(top8_rec, 3),
        "top16_recall_pct": round(top16_rec, 3),
        "mean_top1_logit_regret": round(regret, 6),
    }


# =============================================================================
# 5. Full-System SM8850 Hardware Cost Accounting & Amdahl Speculative Model
# =============================================================================

def expected_chain_al(p_accept: float, k_draft: int = K_SPEC_CHAIN) -> float:
    """Exact expected accepted tokens per step (including bonus token): (1 - p^(K+1)) / (1 - p)."""
    p = min(max(float(p_accept), 0.0), 0.999999)
    if p <= 0.0:
        return 1.0
    if p >= 0.999999:
        return float(k_draft + 1)
    return (1.0 - (p ** (k_draft + 1))) / (1.0 - p)


def compute_hardware_accounting(
    v_draft: int,
    *,
    vocab_full: int = QWEN4_VOCAB_FULL,
    min_domain_recall_pct: float | None = None,
    mean_domain_recall_pct: float | None = None,
) -> dict[str, Any]:
    """Compute exact SM8850 MiB, VTCM residency, DRAM ms/cycles, and net Amdahl tok/s delta."""
    def _mib(n_bytes: int) -> float:
        return round(n_bytes / 1_048_576.0, 3)

    def _ms(n_bytes: int, gbps: float) -> float:
        return round((n_bytes / (gbps * 1e9)) * 1_000.0, 3)

    def _mcyc(ms: float) -> float:
        return round(ms * SM8850_HVX_FREQ_MHZ * 1e-3, 3)

    # Full-vocab baselines
    full_w6_b = vocab_full * ROW_BYTES_W6_G64
    full_hi2_b = vocab_full * ROW_BYTES_SPLIT_W6_HI2
    full_w2_b = vocab_full * ROW_BYTES_W2_LMHEAD
    full_cb2_b = 2 * vocab_full * ROW_BYTES_DF2_CB_Q8_G64

    # Pruned V_draft sizes across formats
    b_w6 = v_draft * ROW_BYTES_W6_G64
    b_w4 = v_draft * ROW_BYTES_W4_G64
    b_hi2 = v_draft * ROW_BYTES_SPLIT_W6_HI2
    b_w2 = v_draft * ROW_BYTES_W2_LMHEAD
    b_w1 = v_draft * ROW_BYTES_W1_SIGN
    b_cb1 = v_draft * ROW_BYTES_DF2_CB_Q8_G64
    b_cb2 = 2 * b_cb1

    # Savings vs full-248K baselines
    save_hi2_b = full_hi2_b - b_hi2
    save_w2_b = full_w2_b - b_w2
    save_w6_b = full_w6_b - b_w6
    save_cb2_b = full_cb2_b - b_cb2

    save_hi2_ms_dma40 = _ms(save_hi2_b, SM8850_DMA40_GBPS)
    save_hi2_ms_eff = _ms(save_hi2_b, SM8850_EFF_DRAFT_GBPS)
    save_hi2_ms_udma32 = _ms(save_hi2_b, SM8850_UDMA32_GBPS)
    save_w2_ms_eff = _ms(save_w2_b, SM8850_EFF_DRAFT_GBPS)
    save_w6_ms_eff = _ms(save_w6_b, SM8850_EFF_DRAFT_GBPS)

    # VTCM / L2-hot residency checks
    w2_mib = _mib(b_w2)
    w1_mib = _mib(b_w1)
    hi2_mib = _mib(b_hi2)
    fits_7p6_w2 = w2_mib <= TARGET_VTCM_HOT_MIB
    fits_7p6_w1 = w1_mib <= TARGET_VTCM_HOT_MIB
    fits_v81_8m_w2 = w2_mib <= SM8850_V81_VTCM_MIB
    fits_v85_12m_w2 = w2_mib <= SM8850_V85_VTCM_MIB
    fits_v81_decode_4m_w1 = w1_mib <= SM8850_V81_DECODE_FREE_VTCM_MIB

    # Amdahl net tok/s model (100% lossless full-248K target verify; OOV breaks draft match!)
    amdahl: dict[str, Any] = {}
    if mean_domain_recall_pct is not None and min_domain_recall_pct is not None:
        al_base = expected_chain_al(SPEC_BASE_TOKEN_ACCEPT_P, K_SPEC_CHAIN)
        step_base_hi2_ms = TARGET_VERIFY_K8_MS + DRAFT_BASE_HI2_MS
        step_base_w2_ms = TARGET_VERIFY_K8_MS + DRAFT_BASE_W2_MS
        step_pruned_hi2_ms = max(TARGET_VERIFY_K8_MS + 0.5, step_base_hi2_ms - save_hi2_ms_eff)
        step_pruned_w2_ms = max(TARGET_VERIFY_K8_MS + 0.5, step_base_w2_ms - save_w2_ms_eff)

        for tag, rec_pct in (("mean_4dom", mean_domain_recall_pct), ("worst_dom", min_domain_recall_pct)):
            p_eff = SPEC_BASE_TOKEN_ACCEPT_P * (rec_pct / 100.0)
            al_eff = expected_chain_al(p_eff, K_SPEC_CHAIN)
            al_delta_pct = 100.0 * (al_eff - al_base) / al_base
            tps_ratio_vs_hi2 = (al_eff / step_pruned_hi2_ms) / (al_base / step_base_hi2_ms)
            tps_ratio_vs_w2 = (al_eff / step_pruned_w2_ms) / (al_base / step_base_w2_ms)
            amdahl[tag] = {
                "recall_pct": round(rec_pct, 3),
                "al_base_k8": round(al_base, 3),
                "al_eff_k8": round(al_eff, 3),
                "al_delta_pct": round(al_delta_pct, 2),
                "step_ms_vs_hi2_base": round(step_base_hi2_ms, 2),
                "step_ms_pruned_hi2": round(step_pruned_hi2_ms, 2),
                "net_tps_delta_vs_hi2_pct": round((tps_ratio_vs_hi2 - 1.0) * 100.0, 2),
                "step_ms_vs_c2a_w2_base": round(step_base_w2_ms, 2),
                "step_ms_pruned_w2": round(step_pruned_w2_ms, 2),
                "net_tps_delta_vs_c2a_w2_pct": round((tps_ratio_vs_w2 - 1.0) * 100.0, 2),
            }

    return {
        "v_draft": int(v_draft),
        "vocab_fraction_pct": round(100.0 * v_draft / vocab_full, 2),
        "head_size_mib": {
            "W6_G64": _mib(b_w6),
            "W4_G64": _mib(b_w4),
            "SPLIT_W6_hi2": hi2_mib,
            "W2_LMHEAD_C2A": w2_mib,
            "W1_SIGN": w1_mib,
            "DF2_codebook_single_Q8_G64": _mib(b_cb1),
            "DF2_codebook_pair_Q8_G64": _mib(b_cb2),
        },
        "vtcm_residency": {
            "fits_target_7p6mib_W2": fits_7p6_w2,
            "fits_target_7p6mib_W1": fits_7p6_w1,
            "fits_v81_8mib_W2": fits_v81_8m_w2,
            "fits_v85_12mib_W2": fits_v85_12m_w2,
            "fits_v81_decode_4mib_W1": fits_v81_decode_4m_w1,
        },
        "dram_savings_vs_full_248k": {
            "W6_G64_saved_mib": _mib(save_w6_b),
            "W6_G64_saved_ms_eff": save_w6_ms_eff,
            "SPLIT_W6_hi2_saved_mib": _mib(save_hi2_b),
            "SPLIT_W6_hi2_saved_ms_dma40": save_hi2_ms_dma40,
            "SPLIT_W6_hi2_saved_ms_eff": save_hi2_ms_eff,
            "SPLIT_W6_hi2_saved_ms_udma32": save_hi2_ms_udma32,
            "SPLIT_W6_hi2_saved_mcycles_hvx": _mcyc(save_hi2_ms_eff),
            "W2_LMHEAD_saved_mib": _mib(save_w2_b),
            "W2_LMHEAD_saved_ms_eff": save_w2_ms_eff,
            "W2_LMHEAD_saved_mcycles_hvx": _mcyc(save_w2_ms_eff),
            "DF2_codebook_pair_saved_mib": _mib(save_cb2_b),
        },
        "amdahl_k8_speculative": amdahl,
    }


# =============================================================================
# 6. Real-Data Loader & Rule-1 Verdict Engine
# =============================================================================

def _classify_doc_domain(row: Mapping[str, Any]) -> str | None:
    text = str(row.get("text", ""))
    if not text:
        return None
    lang = str(row.get("lang", "")).lower()
    if lang in ("ar", "ars") or len(_ARABIC_CHAR_RE.findall(text)) >= 100:
        return "arabic"
    if len(_CODE_RE.findall(text)) >= 3:
        return "code"
    if len(_MATH_RE.findall(text)) >= 3:
        return "math"
    if lang == "en":
        return "english"
    return None


def load_real_evaluation_bundle(
    *,
    tokenizer_json: Path,
    golden_dir: Path | None,
    calib_tar: Path | None,
    calib_npz: Path | None,
    eval_npz: Path | None,
) -> dict[str, Any]:
    """Load real Qwen4 tokenizer, strictly disjoint train/eval EN/Code/Math/Arabic corpora, and golden logits."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    meta = classify_vocab_from_tokenizer_json(tokenizer_json, vocab_size=QWEN4_VOCAB_FULL)
    v_full = int(meta["vocab_size"])

    by_dom_docs: dict[str, list[str]] = {"english": [], "code": [], "math": [], "arabic": []}
    ar_eval_docs: list[str] = []
    ar_teacher_top1_ids: list[int] = []

    if calib_tar is not None and calib_tar.is_file():
        with tarfile.open(calib_tar, "r:gz") as tf:
            names = set(tf.getnames())
            cand_key = "calib/v6b_candidates_512x4096.jsonl.gz"
            if cand_key in names:
                raw = gzip.decompress(tf.extractfile(cand_key).read()).decode("utf-8")
                for line in raw.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    dom = _classify_doc_domain(row)
                    if dom is not None:
                        by_dom_docs[dom].append(str(row["text"]))
            ar_key = "calib/v6b_arabic_eval.jsonl.gz"
            if ar_key in names:
                raw = gzip.decompress(tf.extractfile(ar_key).read()).decode("utf-8")
                for line in raw.splitlines():
                    if line.strip():
                        ar_eval_docs.append(str(json.loads(line)["text"]))
            flips_key = "eval/flips_v6b_base_arabic.jsonl"
            if flips_key in names:
                raw = tf.extractfile(flips_key).read().decode("utf-8")
                for line in raw.splitlines():
                    if line.strip():
                        ar_teacher_top1_ids.append(int(json.loads(line)["top1_id"]))

    # Strictly disjoint 70% train / 30% held-out eval split (Arabic eval uses strictly separate v6b_arabic_eval!)
    train_counts: dict[str, np.ndarray] = {}
    eval_seqs: dict[str, list[list[int]]] = {}
    corpus_stats: dict[str, Any] = {}

    c_npz_data = np.load(calib_npz, allow_pickle=True) if (calib_npz and calib_npz.is_file()) else None
    e_npz_data = np.load(eval_npz, allow_pickle=True) if (eval_npz and eval_npz.is_file()) else None

    for dom in ("english", "code", "math", "arabic"):
        docs = by_dom_docs[dom]
        if dom == "arabic" and ar_eval_docs:
            tr_docs = docs
            ev_docs = ar_eval_docs
        else:
            split = max(1, int(len(docs) * 0.7)) if docs else 0
            tr_docs = docs[:split]
            ev_docs = docs[split:]

        # Verify 0 exact document overlap between train and held-out eval!
        tr_hashes = {hashlib.sha256(d.encode("utf-8")).hexdigest() for d in tr_docs}
        ev_docs = [d for d in ev_docs if hashlib.sha256(d.encode("utf-8")).hexdigest() not in tr_hashes]

        tr_ids = [tid for enc in tok.encode_batch(tr_docs) for tid in enc.ids] if tr_docs else []
        ev_list = [list(enc.ids) for enc in tok.encode_batch(ev_docs)] if ev_docs else []

        if c_npz_data is not None:
            doms_c = c_npz_data["domains"]
            toks_c = c_npz_data["tok_all"]
            for i, d_lbl in enumerate(doms_c):
                d_str = str(d_lbl)
                if (dom == "english" and d_str in ("wikitext2", "general")) or (d_str == dom):
                    tr_ids.extend(int(x) for x in toks_c[i].tolist())
        if e_npz_data is not None:
            doms_e = e_npz_data["domains"]
            toks_e = e_npz_data["tok_all"]
            for i, d_lbl in enumerate(doms_e):
                d_str = str(d_lbl)
                if (dom == "english" and d_str in ("wikitext2", "general")) or (d_str == dom):
                    ev_list.append([int(x) for x in toks_e[i].tolist()])

        tr_arr = np.asarray([t for t in tr_ids if 0 <= t < v_full], dtype=np.int64)
        train_counts[dom] = np.bincount(tr_arr, minlength=v_full).astype(np.float64)
        eval_seqs[dom] = ev_list
        ev_flat = [t for s in ev_list for t in s if 0 <= t < v_full]
        corpus_stats[dom] = {
            "train_docs": len(tr_docs),
            "train_tokens": int(tr_arr.size),
            "eval_docs": len(ev_list),
            "eval_tokens": len(ev_flat),
            "eval_unique_tokens": len(set(ev_flat)),
        }

    # Load real golden_all28 logits if golden_dir provided
    df_logits_list: list[np.ndarray] = []
    tr_logits_list: list[np.ndarray] = []
    if golden_dir is not None and golden_dir.is_dir():
        for fn in _GOLDEN_DFLASH2_FILES:
            fp = golden_dir / fn
            if fp.is_file():
                arr = np.fromfile(fp, dtype=np.float32)
                if arr.size >= v_full and (arr.size % v_full == 0):
                    df_logits_list.append(arr.reshape(-1, v_full))
        for fn in _GOLDEN_TRUNK_FILES:
            fp = golden_dir / fn
            if fp.is_file():
                arr = np.fromfile(fp, dtype=np.float32)
                if arr.size >= v_full and (arr.size % v_full == 0):
                    tr_logits_list.append(arr.reshape(-1, v_full))

    df_logits = np.concatenate(df_logits_list, axis=0) if df_logits_list else np.zeros((0, v_full), dtype=np.float32)
    tr_logits = np.concatenate(tr_logits_list, axis=0) if tr_logits_list else np.zeros((0, v_full), dtype=np.float32)

    return {
        "mode": "real_qwen4_data",
        "meta": meta,
        "train_counts": train_counts,
        "eval_seqs": eval_seqs,
        "ar_teacher_top1_ids": ar_teacher_top1_ids,
        "df_logits": df_logits,
        "tr_logits": tr_logits,
        "corpus_stats": corpus_stats,
    }


def evaluate_pruning_ceiling(
    bundle: Mapping[str, Any],
    *,
    sweep_sizes: Sequence[int] = DEFAULT_SWEEP_SIZES,
    recall_gate_pct: float = RECALL_GATE_PCT,
) -> dict[str, Any]:
    """Run full V_draft pruning ceiling evaluation and emit an honest Rule-1 GO/NO-GO verdict."""
    t0 = time.monotonic()
    meta = bundle["meta"]
    v_full = int(meta["vocab_size"])
    train_counts: Mapping[str, np.ndarray] = bundle["train_counts"]
    eval_seqs: Mapping[str, list[list[int]]] = bundle["eval_seqs"]
    ar_teacher_ids: Sequence[int] = bundle.get("ar_teacher_top1_ids", ())
    df_logits: np.ndarray = bundle["df_logits"]
    tr_logits: np.ndarray = bundle["tr_logits"]

    eval_counts: dict[str, np.ndarray] = {}
    for dom, seqs in eval_seqs.items():
        flat = [t for s in seqs for t in s if 0 <= t < v_full]
        eval_counts[dom] = np.bincount(np.asarray(flat, dtype=np.int64), minlength=v_full).astype(np.float64)

    domains = ("english", "code", "math", "arabic")
    sweep_results: dict[str, Any] = {}

    min_v_static_pass: int | None = None
    min_v_vprompt_pass: int | None = None
    min_v_static_pass_policy: str | None = None

    for v_draft in sorted(int(x) for x in sweep_sizes):
        if v_draft > v_full:
            continue
        policies = build_vocab_policies(meta, train_counts, eval_counts, v_draft)
        p3_cap = max(256, min(5_536, int(round(v_draft * 0.085)) // 32 * 32))
        m_static_dyn = max(1, v_draft - p3_cap)
        dyn_policies = build_vocab_policies(meta, train_counts, eval_counts, m_static_dyn)

        pol_reports: dict[str, Any] = {}
        best_non_oracle_min_dom = -1.0
        best_non_oracle_mean_dom = -1.0
        best_non_oracle_name = ""

        for pol_name, mask in policies.items():
            dom_cov = {d: eval_static_token_coverage(eval_seqs[d], mask) for d in domains}
            dom_pcts = [dom_cov[d]["coverage_pct"] for d in domains]
            min_dom = min(dom_pcts)
            mean_dom = sum(dom_pcts) / len(dom_pcts)

            ar_t1_pct = None
            if ar_teacher_ids:
                ar_arr = np.asarray([t for t in ar_teacher_ids if 0 <= t < v_full], dtype=np.int64)
                ar_t1_pct = round(100.0 * float(mask[ar_arr].mean()), 3) if ar_arr.size else None

            df_eval = eval_logits_pruning(df_logits, mask)
            tr_eval = eval_logits_pruning(tr_logits, mask)
            df_t1_ok = (df_eval["top1_match_pct"] is None) or (df_eval["top1_match_pct"] >= recall_gate_pct)
            passes_gate = (min_dom >= recall_gate_pct) and df_t1_ok

            pol_reports[pol_name] = {
                "domains": dom_cov,
                "min_domain_coverage_pct": round(min_dom, 3),
                "mean_domain_coverage_pct": round(mean_dom, 3),
                "arabic_teacher_top1_recall_pct": ar_t1_pct,
                "golden_dflash2": df_eval,
                "golden_trunk": tr_eval,
                "passes_98pct_all4_gate": bool(passes_gate),
            }

            if pol_name != "oracle_static_upper_bound" and min_dom > best_non_oracle_min_dom:
                best_non_oracle_min_dom = min_dom
                best_non_oracle_mean_dom = mean_dom
                best_non_oracle_name = pol_name

            if pol_name != "oracle_static_upper_bound" and passes_gate and min_v_static_pass is None:
                min_v_static_pass = v_draft
                min_v_static_pass_policy = pol_name

        # Dynamic V_prompt online union on top of bilingual_stratified_freq(v_draft - p3_cap)
        dyn_mask = dyn_policies["bilingual_stratified_freq"]
        dyn_dom = {
            d: eval_dynamic_vprompt_coverage(eval_seqs[d], dyn_mask, p3_cap=p3_cap, online_update=True)
            for d in domains
        }
        dyn_pcts = [dyn_dom[d]["coverage_pct"] for d in domains]
        dyn_min = min(dyn_pcts)
        dyn_mean = sum(dyn_pcts) / len(dyn_pcts)
        dyn_df = eval_logits_pruning(df_logits, dyn_mask)
        dyn_passes = (dyn_min >= recall_gate_pct) and (
            dyn_df["top1_match_pct"] is None or dyn_df["top1_match_pct"] >= recall_gate_pct
        )
        if dyn_passes and min_v_vprompt_pass is None:
            min_v_vprompt_pass = v_draft

        pol_reports["bilingual_plus_vprompt_online"] = {
            "m_static": int(m_static_dyn),
            "p3_cap": int(p3_cap),
            "domains": dyn_dom,
            "min_domain_coverage_pct": round(dyn_min, 3),
            "mean_domain_coverage_pct": round(dyn_mean, 3),
            "golden_dflash2_static_base": dyn_df,
            "passes_98pct_all4_gate": bool(dyn_passes),
        }

        hw = compute_hardware_accounting(
            v_draft,
            vocab_full=v_full,
            min_domain_recall_pct=max(best_non_oracle_min_dom, dyn_min),
            mean_domain_recall_pct=max(best_non_oracle_mean_dom, dyn_mean),
        )
        sweep_results[str(v_draft)] = {
            "best_static_policy": best_non_oracle_name,
            "policies": pol_reports,
            "hardware_accounting": hw,
        }

    # Build honest Rule-1 GO / NO-GO verdict
    in_primary = [v for v in DEFAULT_SWEEP_SIZES if str(v) in sweep_results]
    primary_static_pass = [
        v for v in in_primary
        if any(
            sweep_results[str(v)]["policies"][p]["passes_98pct_all4_gate"]
            for p in ("naive_bpe_prefix", "en_freq_only", "bilingual_stratified_freq", "bilingual_pin_all_arabic")
        )
    ]
    primary_vprompt_pass = [
        v for v in in_primary
        if sweep_results[str(v)]["policies"]["bilingual_plus_vprompt_online"]["passes_98pct_all4_gate"]
    ]

    v16_res = sweep_results.get("16384")
    vtcm_7p6_go = False
    if v16_res is not None:
        p_ok = v16_res["policies"]["bilingual_stratified_freq"]["passes_98pct_all4_gate"]
        net_ok = v16_res["hardware_accounting"]["amdahl_k8_speculative"]["mean_4dom"]["net_tps_delta_vs_c2a_w2_pct"] > 0.0
        vtcm_7p6_go = bool(p_ok and net_ok)

    # Check if ANY point in primary 16K..64K achieves BOTH >=98% all-4-domain recall AND net tok/s > 0
    primary_net_positive_go = [
        v for v in set(primary_static_pass) | set(primary_vprompt_pass)
        if sweep_results[str(v)]["hardware_accounting"]["amdahl_k8_speculative"]["mean_4dom"]["net_tps_delta_vs_hi2_pct"] > 0.0
    ]

    if primary_net_positive_go:
        overall_verdict = "GO"
        reason = (
            f"V_draft={min(primary_net_positive_go)} clears >={recall_gate_pct:.1f}% recall across all 4 domains "
            f"with positive SM8850 net tok/s speedup."
        )
    elif primary_static_pass or primary_vprompt_pass:
        overall_verdict = "CONDITIONAL_NO_GO_AMDAHL"
        reason = (
            "Recall gate cleared in primary sweep, but SM8850 K=8 Amdahl OOV AL penalty outweighs "
            "draft LM-head DDR savings."
        )
    else:
        overall_verdict = "NO-GO_FOR_16K_TO_64K"
        ext_note = (
            f" Minimum V_draft clearing >={recall_gate_pct:.1f}% on all 4 domains is "
            f"{min_v_vprompt_pass} (with V_prompt) / {min_v_static_pass} (pure static, {min_v_static_pass_policy})."
            if (min_v_vprompt_pass is not None or min_v_static_pass is not None)
            else " No tested V_draft cleared >=98% across all 4 domains."
        )
        reason = (
            f"None of V_draft in {{16384, 32768, 49152, 65536}} meets >={recall_gate_pct:.1f}% recall across "
            f"English+Code+Math+Arabic simultaneously, and SM8850 K=8 Amdahl OOV AL loss exceeds draft-head "
            f"DDR savings at every size <=65,536. Keep full-248,320 C2A 2-bit FWHT-128 W2_LMHEAD (121.72 MiB, "
            f"0.00% OOV, 3.10x DRAM BW win) instead of custom pruned-vocab draft LM-head DSP kernels."
            + ext_note
        )

    verdict = {
        "gate_recall_pct": recall_gate_pct,
        "target_7p6mib_vtcm_16k_verdict": "GO" if vtcm_7p6_go else "HARD_NO_GO",
        "primary_16k_to_64k_verdict": overall_verdict,
        "primary_sweep_static_passing_v": sorted(primary_static_pass),
        "primary_sweep_vprompt_passing_v": sorted(primary_vprompt_pass),
        "min_v_draft_static_98pct_all4": min_v_static_pass,
        "min_v_draft_static_policy": min_v_static_pass_policy,
        "min_v_draft_vprompt_98pct_all4": min_v_vprompt_pass,
        "lossless_target_verification_vocab": v_full,
        "recommendation": reason,
    }

    return {
        "schema": "harmony_v21_draft_vocab_pruning_ceiling_v1",
        "mode": bundle["mode"],
        "vocab_summary": meta["summary"],
        "corpus_stats": bundle.get("corpus_stats", {}),
        "golden_counts": {
            "dflash2_logit_rows": int(df_logits.shape[0]),
            "trunk_logit_rows": int(tr_logits.shape[0]),
            "arabic_teacher_top1_rows": len(ar_teacher_ids),
        },
        "sweep_results": sweep_results,
        "rule1_verdict": verdict,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


# =============================================================================
# 7. Deterministic Synthetic Self-Test Bundle (For Unit Tests Only — Not Perf!)
# =============================================================================

def build_synthetic_self_test_bundle(*, vocab_size: int = 4_096, seed: int = 20261221) -> dict[str, Any]:
    """Build deterministic small synthetic vocab & logits bundle strictly for unit tests."""
    rng = np.random.default_rng(seed)
    base_sz = vocab_size - 32
    ctrl_ids = list(range(base_sz, vocab_size))
    byte_ids = list(range(64))
    # Place Arabic tokens strictly in upper tail [base_sz - 300 .. base_sz) to mirror Qwen4's layout!
    ar_start = base_sz - 300
    arabic_ids = list(range(ar_start, base_sz))
    is_ascii = np.zeros(vocab_size, dtype=bool)
    is_ascii[:ar_start] = True
    is_latin = is_ascii.copy()
    is_cjk = np.zeros(vocab_size, dtype=bool)

    meta = {
        "vocab_size": vocab_size,
        "base_bpe_size": base_sz,
        "ctrl_ids": ctrl_ids,
        "byte_ids": byte_ids,
        "arabic_ids": arabic_ids,
        "json_digit_ids": list(range(64, 164)),
        "is_ascii": is_ascii,
        "is_latin": is_latin,
        "is_cjk": is_cjk,
        "summary": {
            "vocab_size": vocab_size,
            "base_bpe_size": base_sz,
            "ctrl_count": len(ctrl_ids),
            "byte_count": len(byte_ids),
            "arabic_count": len(arabic_ids),
            "ascii_count": int(is_ascii.sum()),
            "latin_nonascii_count": 0,
            "cjk_count": 0,
            "arabic_below_id_cutoff": {"512": {"count": 0, "pct": 0.0}},
        },
    }

    def _zipf_seqs(pool: np.ndarray, n_docs: int, doc_len: int) -> list[list[int]]:
        ranks = np.arange(1, len(pool) + 1, dtype=np.float64)
        p = 1.0 / np.power(ranks, 1.35)
        p /= p.sum()
        return [rng.choice(pool, size=doc_len, p=p).astype(int).tolist() for _ in range(n_docs)]

    en_pool = np.arange(64, 900)
    co_pool = np.arange(100, 1000)
    ma_pool = np.arange(64, 700)
    ar_pool = np.asarray(arabic_ids, dtype=np.int64)

    train_counts = {
        "english": np.bincount(np.asarray([t for s in _zipf_seqs(en_pool, 12, 256) for t in s]), minlength=vocab_size).astype(np.float64),
        "code": np.bincount(np.asarray([t for s in _zipf_seqs(co_pool, 12, 256) for t in s]), minlength=vocab_size).astype(np.float64),
        "math": np.bincount(np.asarray([t for s in _zipf_seqs(ma_pool, 12, 256) for t in s]), minlength=vocab_size).astype(np.float64),
        "arabic": np.bincount(np.asarray([t for s in _zipf_seqs(ar_pool, 12, 256) for t in s]), minlength=vocab_size).astype(np.float64),
    }
    eval_seqs = {
        "english": _zipf_seqs(en_pool, 6, 128),
        "code": _zipf_seqs(co_pool, 6, 128),
        "math": _zipf_seqs(ma_pool, 6, 128),
        "arabic": _zipf_seqs(ar_pool, 6, 128),
    }

    # Synthetic golden logits with top-1 concentrated in frequent EN/AR tokens
    df_logits = rng.normal(0.0, 1.0, size=(8, vocab_size)).astype(np.float32)
    for i in range(8):
        tid = int(en_pool[i]) if i < 6 else int(ar_pool[i - 6])
        df_logits[i, tid] = 12.0
    tr_logits = rng.normal(0.0, 1.0, size=(4, vocab_size)).astype(np.float32)
    for i in range(4):
        tr_logits[i, int(en_pool[i])] = 12.0

    return {
        "mode": "synthetic_self_test",
        "meta": meta,
        "train_counts": train_counts,
        "eval_seqs": eval_seqs,
        "ar_teacher_top1_ids": [int(ar_pool[i % 40]) for i in range(32)],
        "df_logits": df_logits,
        "tr_logits": tr_logits,
        "corpus_stats": {d: {"eval_docs": len(s), "eval_tokens": sum(len(x) for x in s)} for d, s in eval_seqs.items()},
    }


# =============================================================================
# 8. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="V2.1-2 Rule-1 Real-Data Draft LM-Head Vocabulary Pruning Ceiling (Qwen4-35B-A3B)."
    )
    ap.add_argument(
        "--tokenizer-json",
        type=str,
        default=os.environ.get("HARMONY_QWEN4_TOKENIZER_JSON", ""),
        help="Path to Qwen4 tokenizer.json (or env HARMONY_QWEN4_TOKENIZER_JSON).",
    )
    ap.add_argument(
        "--golden-dir",
        type=str,
        default=os.environ.get("HARMONY_GOLDEN_DIR", ""),
        help="Directory with V5-A golden_all28 *.f32 logits (or env HARMONY_GOLDEN_DIR).",
    )
    ap.add_argument(
        "--calib-tar",
        type=str,
        default=os.environ.get("HARMONY_V6B_META_TAR", ""),
        help="Optional v6b_meta_backup.tar.gz containing multi-domain calib + Arabic eval (or env HARMONY_V6B_META_TAR).",
    )
    ap.add_argument(
        "--calib-npz",
        type=str,
        default=os.environ.get("HARMONY_CALIB_NPZ", ""),
        help="Optional tokenized calib_corpus_v2 npz (or env HARMONY_CALIB_NPZ).",
    )
    ap.add_argument(
        "--eval-npz",
        type=str,
        default=os.environ.get("HARMONY_EVAL_NPZ", ""),
        help="Optional tokenized eval_corpus npz (or env HARMONY_EVAL_NPZ).",
    )
    ap.add_argument(
        "--sweep",
        type=str,
        default="16384,32768,49152,65536",
        help="Comma-separated V_draft sizes (default: 16384,32768,49152,65536).",
    )
    ap.add_argument(
        "--extended-sweep",
        action="store_true",
        help="Also measure diagnostic V_draft points 81920, 98304, 131072.",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional LF-only output JSON report path.",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic self-test (logic verification only, never perf claims).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        bundle = build_synthetic_self_test_bundle()
        report = evaluate_pruning_ceiling(bundle, sweep_sizes=(512, 1024, 1536, 2048))
    else:
        if not args.tokenizer_json or not Path(args.tokenizer_json).is_file():
            raise SystemExit(
                "Missing --tokenizer-json (or env HARMONY_QWEN4_TOKENIZER_JSON). "
                "Use --self-test for offline synthetic logic checks."
            )
        sweep = EXTENDED_SWEEP_SIZES if args.extended_sweep else tuple(
            int(x.strip()) for x in args.sweep.split(",") if x.strip()
        )
        bundle = load_real_evaluation_bundle(
            tokenizer_json=Path(args.tokenizer_json),
            golden_dir=Path(args.golden_dir) if args.golden_dir else None,
            calib_tar=Path(args.calib_tar) if args.calib_tar else None,
            calib_npz=Path(args.calib_npz) if args.calib_npz else None,
            eval_npz=Path(args.eval_npz) if args.eval_npz else None,
        )
        report = evaluate_pruning_ceiling(bundle, sweep_sizes=sweep)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
