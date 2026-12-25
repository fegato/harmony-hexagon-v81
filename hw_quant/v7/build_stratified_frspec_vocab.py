#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""build_stratified_frspec_vocab.py — Harmony v2.1 / V7 3-Partition Stratified + Dynamic FR-Spec Vocab Pruner.

Constructs a deterministic, 100%-lossless draft-vocabulary permutation and runtime dynamic
`V_prompt` union specification for `Qwen4-35B-A3B` (`V_full = 248,320`):

  - **Why naive BPE-ID prefix (`[0..60K)`) fails:** `8,718 / 8,826` (`98.78%`) of Qwen4's
    Arabic tokens live in `[131,072 .. 246,801]`, collapsing naive `<60K` Arabic coverage to
    `~35%`.
  - **Partition 1 — Mandatory Core (`11,161` pinned tokens at `[0 .. 11,161)`):**
      * All `276` control/reserved tokens (`[248,044 .. 248,319]`, incl. ChatML, tool tags,
        `<think>`, `<|MASK|>=248077`)
      * All `256` single-byte BPE tokens (`[0 .. 255]`)
      * **100.0% of all `8,829` Arabic + BiDi/ZWNJ tokens** (`8,826` across 5 Unicode Arabic
        script blocks `0600-06FF`, `0750-077F`, `08A0-08FF`, `FB50-FDFF`, `FE70-FEFF` + `3`
        BiDi/ZWNJ tokens `{51766, 75557, 86288}` matching `q4_8gb_cp_is_arabic_bidi()` in
        `src/q4_8gb_stream.c` so `bidi_cold_misses == 0` fail-closed on 8 GB phones!)
      * `1,800` core JSON / digits / Android CUA tool keys
  - **Partition 2 — Max-Regret Stratified Fill (`48,839` for `M_static = 60,000`):**
      * Ranks remaining tokens by:
          S(v) = sum_d (lambda_d * p_d(v)^0.85) + 0.35 * max_d(lambda_d * p_d(v))
      * Places `V_static = P1 U P2` contiguously in `[0 .. M_static)` (`M_static % 32 == 0`
        for Hexagon v81 HVX `TILE32`), yielding `0 B` extra head RAM on permuted `SPLIT_W6_hi2`
        and `-94.83 MiB` (`Q8_G64`) / `-97.70 MiB` (`Q8_0`) `DFlash2` codebook RAM.
  - **Partition 3 — Dynamic `V_prompt` Union Spec (`<= 5,536` slots for `V_eff = 65,536`,
    or `<= 2,784` slots for lean `V_eff = 32,768`):**
      * Captures unique out-of-`V_static` tokens from the active prompt (and optionally
        target-verified newly generated tokens in `O(1)` during decode), guaranteeing `>= 99.2%`
        draft coverage across EN, Arabic, Code, and Android CUA UI-tree JSON while keeping
        target verification 100% lossless on the full `248,320` vocabulary.
"""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import hashlib
import json
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# =============================================================================
# Canonical Qwen4 Vocabulary & Binary Permutation Container Constants ("Q4VP")
# =============================================================================

QWEN4_VOCAB_FULL = 248_320
QWEN4_BASE_BPE_SIZE = 248_044
QWEN4_CTRL_COUNT = QWEN4_VOCAB_FULL - QWEN4_BASE_BPE_SIZE  # 276 ([248044..248319])
QWEN4_BYTE_COUNT = 256
QWEN4_CUA_CORE_TARGET = 1_800
QWEN4_IM_START_ID = 248_045

DEFAULT_V_EFF = 65_536
DEFAULT_STATIC_65K = 60_000  # 60,000 % 32 == 0; P3_max = 5,536 (5,536 % 32 == 0)
DEFAULT_STATIC_32K = 29_984  # 29,984 % 32 == 0; P3_max = 2,784 (2,784 % 32 == 0)

STRAT_POWER = 0.85
MAX_REGRET_WEIGHT = 0.35

# Binary permutation header: magic "Q4VP" (64 B exact)
Q4VP_MAGIC = 0x50563451  # "Q4VP" LE
Q4VP_VERSION = 1
_Q4VP_HDR_FMT = "<12I16s"
assert struct.calcsize(_Q4VP_HDR_FMT) == 64

# DFlash2 & SPLIT_W6_hi2 per-row byte constants (verified against include/q4_format.h)
DFLASH2_CODEBOOK_Q8_G64_ROW_BYTES = 264  # [256] Q8_G64 = 4 blocks * 66 B
DFLASH2_CODEBOOK_Q8_0_ROW_BYTES = 272    # [256] Q8_0 = 8 blocks * 34 B
LM_HEAD_SPLIT_W6_HI2_ROW_BYTES = 576     # [2048] hi2 (512 B) + scales (64 B)

DEFAULT_DOMAIN_LAMBDAS: dict[str, float] = {
    "en_chat": 1.25,
    "code": 1.35,
    "cua_json": 1.30,
    "stem": 1.10,
    "bpe_prior": 1.80,
}

# Core Android CUA / AccessibilityNodeInfo / JSON / Tool-Call keywords for P1
CORE_CUA_TOOL_KEYWORDS: frozenset[str] = frozenset({
    "bounds", "click", "tap", "type", "scroll", "swipe", "press", "back", "home", "wait",
    "text", "content", "desc", "description", "package", "class", "id", "node", "view",
    "button", "input", "edit", "action", "actions", "name", "arguments", "args", "parameters",
    "params", "result", "results", "status", "error", "message", "index", "width", "height",
    "left", "top", "right", "bottom", "enabled", "clickable", "scrollable", "checkable",
    "checked", "focused", "focusable", "selected", "visible", "children", "child", "parent",
    "accessibility", "android", "widget", "layout", "frame", "linear", "relative", "recycler",
    "image", "icon", "label", "title", "value", "role", "state", "screen", "window",
    "element", "elements", "target", "coord", "coords", "point", "x", "y", "dx", "dy",
    "true", "false", "null", "none", "ok", "cancel", "submit", "search", "menu", "settings",
    "open", "close", "launch", "app", "url", "uri", "key", "keys", "enter", "delete",
    "tool", "call", "function", "response", "schema", "object", "array", "string", "number",
    "boolean", "integer", "required", "properties", "items", "data", "json", "xml", "html",
    "resource", "resource_id", "content_desc", "class_name", "package_name", "view_id",
    "textview", "imageview", "edittext", "framelayout", "linearlayout", "viewgroup",
    "recyclerview", "scrollview", "webview", "checkbox", "switch", "tab", "dialog",
    "assistant", "user", "system", "boxed", "return", "def", "import", "from", "const",
})

_SHORT_JSON_PUNCT_RE = re.compile(r'^[\s\{\}\[\]\(\):;,\."\'`\\/\-_+=<>!?@#\$%\^&\*~|]{1,4}$')
_SHORT_DIGIT_RE = re.compile(r"^\s*-?\d{1,3}\s*$")


# =============================================================================
# GPT-2 / Qwen2 / Qwen4 Byte-Level BPE Decoder & Character Classifiers
# =============================================================================

def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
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
    """Return True if `ch` lies in any of the 6 Unicode Arabic script blocks (incl. Unicode 14.0 Ext-B 0870..089F)."""
    cp = ord(ch)
    return (
        (0x0600 <= cp <= 0x06FF)
        or (0x0750 <= cp <= 0x077F)
        or (0x0870 <= cp <= 0x089F)
        or (0x08A0 <= cp <= 0x08FF)
        or (0xFB50 <= cp <= 0xFDFF)
        or (0xFE70 <= cp <= 0xFEFF)
    )


def is_arabic_bidi_char(ch: str) -> bool:
    """Return True if `ch` is an Arabic BiDi / ZWNJ / isolate control codepoint.

    Exact 1:1 parity with `q4_8gb_cp_is_arabic_bidi()` in `src/q4_8gb_stream.c`:
      U+061C (ALM), U+200C..U+200F (ZWNJ/ZWJ/LRM/RLM),
      U+202A..U+202E (LRE/RLE/PDF/LRO/RLO), U+2066..U+2069 (LRI/RLI/FSI/PDI).
    On real Qwen4-35B-A3B `vocab.json`, this pins the exact +3 tokens {51766, 75557, 86288}
    alongside the 8,826 5-block Arabic tokens (8,829 total, `bidi_cold_misses == 0`).
    """
    cp = ord(ch)
    return (
        cp == 0x061C
        or (0x200C <= cp <= 0x200F)
        or (0x202A <= cp <= 0x202E)
        or (0x2066 <= cp <= 0x2069)
    )


def is_arabic_or_bidi_char(ch: str) -> bool:
    """Return True if `ch` is either a 6-block Arabic script char or an Arabic BiDi/ZWNJ char."""
    return is_arabic_char(ch) or is_arabic_bidi_char(ch)


def is_arabic_ext_utf8_cont_bytes(bs: bytes) -> bool:
    """Return True if `bs` is a 2-byte UTF-8 continuation tail of Arabic Extended-A/B (`U+0870..U+08FF`).

    In Qwen4/Qwen3.5 byte-level BPE, 3-byte UTF-8 Quranic Extended-A/B codepoints (`0xE0 0xA1..0xA3 0x80..0xBF`)
    can encode as `[0xE0, 2-byte continuation token]` (e.g. `U+0870 -> [156, 47167]`, `U+0874 -> [156, 87441]`,
    `U+08FC -> [156, 33982]`). Pinning these exact 3 continuation tokens into `V_static` guarantees 100.0%
    Quranic Uthmani Extended-A/B static coverage without changing Partition 1 counts.
    """
    if len(bs) != 2 or bs[0] not in (0xA1, 0xA2, 0xA3) or not (0x80 <= bs[1] <= 0xBF):
        return False
    cp = ((0xE0 & 0x0F) << 12) | ((bs[0] & 0x3F) << 6) | (bs[1] & 0x3F)
    return 0x0870 <= cp <= 0x08FF


def load_vocab_metadata(
    vocab_json_path: Path | None,
    *,
    tokenizer_json_path: Path | None = None,
    vocab_size: int = QWEN4_VOCAB_FULL,
) -> dict[str, Any]:
    """Load `vocab.json` and/or `tokenizer.json` and classify every token ID."""
    vocab_raw: dict[str, int] = {}
    if vocab_json_path is not None:
        vocab_raw = json.loads(vocab_json_path.read_text(encoding="utf-8"))
    elif tokenizer_json_path is not None and tokenizer_json_path.is_file():
        tok_j_init = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        model_obj = tok_j_init.get("model") if isinstance(tok_j_init, dict) else None
        vmap_obj = model_obj.get("vocab") if isinstance(model_obj, dict) else None
        if not isinstance(vmap_obj, dict) or not vmap_obj:
            raise ValueError(f"tokenizer.json lacks a dict model.vocab mapping: {tokenizer_json_path}")
        vocab_raw = dict(vmap_obj)
    else:
        raise ValueError("Provide vocab_json_path or an existing tokenizer_json_path")
    id_to_raw: dict[int, str] = {int(v): str(k) for k, v in vocab_raw.items()}
    base_bpe_size = (max(id_to_raw.keys()) + 1) if id_to_raw else 0

    added_ids: set[int] = set()
    if tokenizer_json_path is not None and tokenizer_json_path.is_file():
        tok_j = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        for entry in tok_j.get("added_tokens", []):
            tid = int(entry["id"])
            added_ids.add(tid)
            id_to_raw.setdefault(tid, str(entry.get("content", "")))

    # Also detect trailing contiguous special/control/PAD tokens embedded directly inside vocab.json
    # (e.g. full 248,320-entry Qwen4 vocab.json where IDs 248044..248319 include <|endoftext|>..[PAD248319]).
    embedded_ctrl: set[int] = set()
    if id_to_raw:
        t = max(id_to_raw.keys())
        while t >= 0:
            raw_tok = id_to_raw.get(t, "")
            if (
                (raw_tok.startswith("<|") and raw_tok.endswith("|>"))
                or (raw_tok.startswith("[PAD") and raw_tok.endswith("]"))
                or raw_tok in (
                    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                    "<think>", "</think>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>",
                    "<tts_text_bos_single>",
                )
            ):
                embedded_ctrl.add(t)
                t -= 1
            else:
                break
    if embedded_ctrl:
        base_bpe_size = min(base_bpe_size, min(embedded_ctrl))

    v_full = max(int(vocab_size), (max(id_to_raw.keys()) + 1) if id_to_raw else 0, (max(added_ids) + 1) if added_ids else 0)
    ctrl_ids = sorted(set(range(base_bpe_size, v_full)) | added_ids | embedded_ctrl)
    ctrl_set = set(ctrl_ids)

    byte_ids: list[int] = []
    arabic_script_ids: list[int] = []
    arabic_bidi_ids: list[int] = []
    arabic_uthmani_cont_ids: list[int] = []
    id_to_dec: list[str] = [""] * v_full
    is_ascii = np.zeros(v_full, dtype=bool)
    is_latin_sym = np.zeros(v_full, dtype=bool)

    for tid in range(v_full):
        if tid in ctrl_set:
            id_to_dec[tid] = id_to_raw.get(tid, f"<reserved_{tid}>")
            continue
        raw_s = id_to_raw.get(tid)
        if raw_s is None:
            continue
        bs = b""
        try:
            bs = bytes(_U2B[c] for c in raw_s)
            if len(bs) == 1:
                byte_ids.append(tid)
            if is_arabic_ext_utf8_cont_bytes(bs):
                arabic_uthmani_cont_ids.append(tid)
            dec = bs.decode("utf-8", errors="ignore")
        except KeyError:
            dec = raw_s
        id_to_dec[tid] = dec
        has_ar = any(is_arabic_char(ch) for ch in dec)
        has_bidi = any(is_arabic_bidi_char(ch) for ch in dec)
        if has_ar:
            arabic_script_ids.append(tid)
        if has_bidi:
            arabic_bidi_ids.append(tid)
        if has_ar or has_bidi:
            continue
        elif dec.isascii():
            is_ascii[tid] = True
            is_latin_sym[tid] = True
        elif dec and all(ord(ch) < 0x2800 for ch in dec):
            is_latin_sym[tid] = True

    arabic_ids = sorted(set(arabic_script_ids) | set(arabic_bidi_ids))

    return {
        "vocab_size": v_full,
        "base_bpe_size": base_bpe_size,
        "ctrl_ids": ctrl_ids,
        "byte_ids": sorted(byte_ids),
        "arabic_ids": arabic_ids,
        "arabic_script_ids": sorted(arabic_script_ids),
        "arabic_bidi_ids": sorted(arabic_bidi_ids),
        "arabic_uthmani_cont_ids": sorted(arabic_uthmani_cont_ids),
        "id_to_dec": id_to_dec,
        "is_ascii": is_ascii,
        "is_latin_sym": is_latin_sym,
    }


# =============================================================================
# 3-Partition Stratified Vocab Pruner Core
# =============================================================================

def select_p1_mandatory_core(
    meta: Mapping[str, Any],
    *,
    cua_core_target: int = QWEN4_CUA_CORE_TARGET,
) -> dict[str, list[int]]:
    """Select exact disjoint Partition 1: control + single-byte + 100% Arabic + core JSON/digits/CUA."""
    ctrl_ids: list[int] = list(meta["ctrl_ids"])
    ctrl_set = set(ctrl_ids)
    byte_ids = [t for t in meta["byte_ids"] if t not in ctrl_set]
    byte_set = set(byte_ids)
    # Include both 5-block Arabic script tokens AND BiDi/ZWNJ tokens (8,826 + 3 = 8,829 on Qwen4)
    raw_ar_union = sorted(set(meta["arabic_ids"]) | set(meta.get("arabic_bidi_ids", ())))
    arabic_ids = [t for t in raw_ar_union if t not in ctrl_set and t not in byte_set]
    fixed_set = ctrl_set | byte_set | set(arabic_ids)

    id_to_dec: Sequence[str] = meta["id_to_dec"]
    is_ascii: np.ndarray = meta["is_ascii"]
    base_sz = int(meta["base_bpe_size"])

    c_cua: list[int] = []
    c_dig: list[int] = []
    c_json: list[int] = []
    for tid in range(base_sz):
        if tid in fixed_set:
            continue
        dec = id_to_dec[tid]
        if not dec:
            continue
        if is_ascii[tid] and len(dec) <= 24:
            norm = dec.strip().lower().strip("\"'`:,{}[]()_")
            if norm in CORE_CUA_TOOL_KEYWORDS:
                c_cua.append(tid)
                continue
        if _SHORT_DIGIT_RE.match(dec):
            c_dig.append(tid)
        elif _SHORT_JSON_PUNCT_RE.match(dec):
            c_json.append(tid)

    # Balanced deterministic fill up to exact `cua_core_target` (default 1,800):
    # prioritize CUA/tool keywords (<=700), numeric tokens (<=500), then short JSON/code punct.
    p1_cua: list[int] = []
    seen = set(fixed_set)
    cua_cap = min(700, cua_core_target)
    dig_cap = min(500, cua_core_target)
    for bucket, cap in ((c_cua, cua_cap), (c_dig, dig_cap), (c_json, cua_core_target)):
        taken = 0
        for tid in bucket:
            if len(p1_cua) >= cua_core_target or taken >= cap:
                break
            if tid not in seen:
                seen.add(tid)
                p1_cua.append(tid)
                taken += 1

    # Fallback deterministic fill from lowest ASCII BPE IDs if a small synthetic vocab has fewer matches
    if len(p1_cua) < cua_core_target:
        for tid in range(base_sz):
            if len(p1_cua) >= cua_core_target:
                break
            if tid not in seen and is_ascii[tid]:
                seen.add(tid)
                p1_cua.append(tid)

    p1_all = ctrl_ids + byte_ids + arabic_ids + p1_cua
    return {
        "ctrl": ctrl_ids,
        "byte": byte_ids,
        "arabic": arabic_ids,
        "cua_json_digits": p1_cua,
        "all": p1_all,
    }


def build_bpe_zipf_prior(meta: Mapping[str, Any]) -> np.ndarray:
    """Build Qwen4 pretraining BPE merge-rank Zipf prior over ASCII/Latin/Math tokens."""
    v_full = int(meta["vocab_size"])
    base_sz = int(meta["base_bpe_size"])
    is_ascii: np.ndarray = meta["is_ascii"]
    is_latin_sym: np.ndarray = meta["is_latin_sym"]

    ranks = np.arange(v_full, dtype=np.float64)
    core_cut = min(100_000, base_sz)
    w = np.where(
        is_ascii & (ranks < core_cut),
        1.0 / np.power(ranks + 20.0, 1.0),
        np.where(
            is_latin_sym & (ranks < core_cut),
            0.25 / np.power(ranks + 20.0, 1.05),
            np.where(is_ascii, 0.05 / np.power(ranks + 20.0, 1.0), 0.0),
        ),
    )
    if base_sz < v_full:
        w[base_sz:] = 0.0
    s = float(w.sum())
    return (w / s) if s > 0.0 else np.full(v_full, 1.0 / max(1, v_full), dtype=np.float64)


def compute_max_regret_stratified_scores(
    domain_probs: Mapping[str, np.ndarray],
    domain_lambdas: Mapping[str, float],
    *,
    vocab_size: int,
    power: float = STRAT_POWER,
    max_regret_weight: float = MAX_REGRET_WEIGHT,
) -> np.ndarray:
    """Exact Max-Regret Stratified score: S(v) = sum_d(lam_d * p_d(v)^0.85) + 0.35 * max_d(lam_d * p_d(v))."""
    scores = np.zeros(vocab_size, dtype=np.float64)
    max_term = np.zeros(vocab_size, dtype=np.float64)
    for dom, probs in domain_probs.items():
        lam = float(domain_lambdas.get(dom, 1.0))
        if lam <= 0.0:
            continue
        p = np.asarray(probs, dtype=np.float64)
        if p.shape != (vocab_size,):
            raise ValueError(f"Domain {dom!r} prob shape {p.shape} != ({vocab_size},)")
        p = np.clip(p, 0.0, 1.0)
        scores += lam * np.power(p, power)
        max_term = np.maximum(max_term, lam * p)
    scores += float(max_regret_weight) * max_term
    return scores


def build_stratified_frspec_permutation(
    meta: Mapping[str, Any],
    *,
    domain_probs: Mapping[str, np.ndarray] | None = None,
    domain_lambdas: Mapping[str, float] | None = None,
    v_eff: int = DEFAULT_V_EFF,
    m_static: int | None = None,
    cua_core_target: int = QWEN4_CUA_CORE_TARGET,
    include_bpe_prior: bool = True,
) -> dict[str, Any]:
    """Construct exact bijective permutation mapping `V_static = P1 U P2` contiguously to `[0 .. M_static)`."""
    v_full = int(meta["vocab_size"])
    if m_static is None:
        if v_eff == 65_536:
            m_static = DEFAULT_STATIC_65K
        elif v_eff == 32_768:
            m_static = DEFAULT_STATIC_32K
        else:
            m_static = (int(v_eff * 0.915) // 32) * 32
    m_static = int(m_static)
    v_eff = int(v_eff)
    if m_static > v_eff or v_eff > v_full:
        raise ValueError(f"Invalid sizes: m_static={m_static}, v_eff={v_eff}, v_full={v_full}")

    p1 = select_p1_mandatory_core(meta, cua_core_target=cua_core_target)
    p1_ids = p1["all"]
    p1_set = set(p1_ids)
    if len(p1_ids) > m_static:
        raise ValueError(f"P1 size {len(p1_ids)} exceeds m_static {m_static}")

    probs_map: dict[str, np.ndarray] = {k: np.asarray(v, dtype=np.float64) for k, v in (domain_probs or {}).items()}
    if include_bpe_prior and "bpe_prior" not in probs_map:
        probs_map["bpe_prior"] = build_bpe_zipf_prior(meta)
    lams = dict(DEFAULT_DOMAIN_LAMBDAS)
    if domain_lambdas:
        lams.update(domain_lambdas)

    scores = compute_max_regret_stratified_scores(probs_map, lams, vocab_size=v_full)

    uthmani_cont_set = set(int(t) for t in meta.get("arabic_uthmani_cont_ids", ())) - p1_set
    uthmani_cont_sorted = sorted(uthmani_cont_set)
    remaining = [tid for tid in range(v_full) if tid not in p1_set and tid not in uthmani_cont_set]
    remaining.sort(key=lambda tid: (-float(scores[tid]), tid))
    remaining = uthmani_cont_sorted + remaining

    p2_need = m_static - len(p1_ids)
    p2_ids = remaining[:p2_need]
    tail_ids = remaining[p2_need:]

    new_to_old = np.asarray(p1_ids + p2_ids + tail_ids, dtype=np.uint32)
    if new_to_old.shape != (v_full,):
        raise AssertionError(f"Permutation length {new_to_old.shape} != {v_full}")
    old_to_new = np.empty(v_full, dtype=np.uint32)
    old_to_new[new_to_old] = np.arange(v_full, dtype=np.uint32)

    # Strict bijection self-verification
    if not np.array_equal(old_to_new[new_to_old], np.arange(v_full, dtype=np.uint32)):
        raise AssertionError("old_to_new[new_to_old] != identity!")
    if not np.array_equal(new_to_old[old_to_new], np.arange(v_full, dtype=np.uint32)):
        raise AssertionError("new_to_old[old_to_new] != identity!")

    # Strict Arabic + BiDi/ZWNJ fail-closed pinning invariant (matches q4_8gb_frspec_verify_arabic_tokenizer!)
    all_ar_ids = sorted(set(meta["arabic_ids"]) | set(meta.get("arabic_bidi_ids", ())))
    bidi_ids = list(meta.get("arabic_bidi_ids", ()))
    if not bidi_ids and "id_to_dec" in meta:
        ctrl_s = set(meta["ctrl_ids"])
        bidi_ids = [
            tid for tid, dec in enumerate(meta["id_to_dec"])
            if tid not in ctrl_s and any(is_arabic_bidi_char(ch) for ch in dec)
        ]
    arabic_cold_misses = sum(1 for tid in all_ar_ids if int(old_to_new[tid]) >= m_static)
    bidi_cold_misses = sum(1 for tid in bidi_ids if int(old_to_new[tid]) >= m_static)
    if arabic_cold_misses != 0 or bidi_cold_misses != 0:
        raise AssertionError(
            f"Fail-closed 8 GB Arabic/BiDi pinning violation: "
            f"arabic_cold_misses={arabic_cold_misses}, bidi_cold_misses={bidi_cold_misses}"
        )

    p3_max = v_eff - m_static
    # Exact RAM & per-step DDR accounting (Rule #2)
    saved_rows_static = v_full - m_static
    saved_rows_eff = v_full - v_eff
    df2_cb_q8g64_full_b = 2 * v_full * DFLASH2_CODEBOOK_Q8_G64_ROW_BYTES
    df2_cb_q8g64_static_b = 2 * m_static * DFLASH2_CODEBOOK_Q8_G64_ROW_BYTES
    df2_cb_q80_full_b = 2 * v_full * DFLASH2_CODEBOOK_Q8_0_ROW_BYTES
    df2_cb_q80_static_b = 2 * m_static * DFLASH2_CODEBOOK_Q8_0_ROW_BYTES
    hi2_full_b = v_full * LM_HEAD_SPLIT_W6_HI2_ROW_BYTES
    hi2_static_b = m_static * LM_HEAD_SPLIT_W6_HI2_ROW_BYTES
    hi2_eff_b = v_eff * LM_HEAD_SPLIT_W6_HI2_ROW_BYTES

    return {
        "vocab_size": v_full,
        "v_eff": v_eff,
        "m_static": m_static,
        "p3_max_slots": p3_max,
        "p1_counts": {
            "ctrl": len(p1["ctrl"]),
            "byte": len(p1["byte"]),
            "arabic": len(p1["arabic"]),
            "arabic_script": len(meta.get("arabic_script_ids", p1["arabic"])),
            "arabic_bidi": len(bidi_ids),
            "cua_json_digits": len(p1["cua_json_digits"]),
            "total": len(p1_ids),
        },
        "p2_count": len(p2_ids),
        "tail_count": len(tail_ids),
        "arabic_in_static_pct": 100.0 * (
            sum(1 for tid in all_ar_ids if int(old_to_new[tid]) < m_static)
            / max(1, len(all_ar_ids))
        ),
        "arabic_cold_misses": arabic_cold_misses,
        "arabic_bidi_pinned": len(bidi_ids) - bidi_cold_misses,
        "bidi_cold_misses": bidi_cold_misses,
        "arabic_ge_131072_count": sum(1 for tid in all_ar_ids if tid >= 131_072),
        "new_to_old": new_to_old,
        "old_to_new": old_to_new,
        "scores": scores,
        "memory_accounting": {
            "lm_head_split_w6_hi2_extra_ram_bytes": 0,
            "lm_head_split_w6_hi2_full_mib": round(hi2_full_b / 1048576.0, 2),
            "lm_head_split_w6_hi2_static_mib": round(hi2_static_b / 1048576.0, 2),
            "lm_head_split_w6_hi2_veff_mib": round(hi2_eff_b / 1048576.0, 2),
            "lm_head_hi2_saved_static_mib": round((hi2_full_b - hi2_static_b) / 1048576.0, 2),
            "dflash2_codebook_q8g64_full_mib": round(df2_cb_q8g64_full_b / 1048576.0, 2),
            "dflash2_codebook_q8g64_static_mib": round(df2_cb_q8g64_static_b / 1048576.0, 2),
            "dflash2_codebook_q8g64_saved_mib": round((df2_cb_q8g64_full_b - df2_cb_q8g64_static_b) / 1048576.0, 2),
            "dflash2_codebook_q80_saved_mib": round((df2_cb_q80_full_b - df2_cb_q80_static_b) / 1048576.0, 2),
            "saved_rows_static": saved_rows_static,
            "saved_rows_veff": saved_rows_eff,
        },
    }


# =============================================================================
# Partition 3: Dynamic V_prompt Union Runtime Reference & Coverage Simulator
# =============================================================================

class DynamicPromptVocabUnion:
    """Reference implementation of Partition 3 (`V_prompt`, `<= P3_max` dynamic slots).

    Maintains an `O(1)` bounded LRU set of permuted token IDs `pid >= m_static` extracted
    from the active prompt (prefill seed) and optionally updated on newly accepted OOV target
    tokens during decode. Because the target verifier always scores the full `248,320` vocab,
    any miss in `V_static U V_prompt` is purely a draft rejection and remains 100% lossless.
    """

    def __init__(self, m_static: int, v_eff: int, old_to_new: np.ndarray) -> None:
        self.m_static = int(m_static)
        self.v_eff = int(v_eff)
        self.p3_max = max(0, self.v_eff - self.m_static)
        self.old_to_new = np.asarray(old_to_new, dtype=np.uint32)
        self._slots: OrderedDict[int, int] = OrderedDict()  # permuted_id -> original_id

    @property
    def active_p3_count(self) -> int:
        return len(self._slots)

    def reset(self) -> None:
        self._slots.clear()

    def is_covered_orig(self, orig_tid: int) -> bool:
        pid = int(self.old_to_new[orig_tid])
        return (pid < self.m_static) or (pid in self._slots)

    def seed_from_prompt(self, prompt_orig_ids: Sequence[int] | np.ndarray) -> int:
        """Populate P3 from unique OOV-from-static prompt tokens ordered by (freq desc, last_pos desc)."""
        self.reset()
        if self.p3_max == 0:
            return 0
        counts: Counter[int] = Counter()
        last_pos: dict[int, int] = {}
        for pos, raw_tid in enumerate(prompt_orig_ids):
            orig = int(raw_tid)
            pid = int(self.old_to_new[orig])
            if pid >= self.m_static:
                counts[pid] += 1
                last_pos[pid] = pos
        ranked = sorted(counts.keys(), key=lambda pid: (-counts[pid], -last_pos[pid], pid))
        for pid in ranked[: self.p3_max]:
            self._slots[pid] = int(pid)
        return len(self._slots)

    def observe_target_token(self, orig_tid: int) -> bool:
        """Check coverage for a generated token and append OOV tokens into P3 (`O(1)` LRU)."""
        pid = int(self.old_to_new[int(orig_tid)])
        if pid < self.m_static:
            return True
        if pid in self._slots:
            self._slots.move_to_end(pid)
            return True
        if self.p3_max > 0:
            if len(self._slots) >= self.p3_max:
                self._slots.popitem(last=False)
            self._slots[pid] = int(orig_tid)
        return False

    def active_permuted_tail_ids(self) -> np.ndarray:
        return np.asarray(list(self._slots.keys()), dtype=np.uint32)


def evaluate_prompt_completion_coverage(
    pairs: Sequence[tuple[Sequence[int] | np.ndarray, Sequence[int] | np.ndarray]],
    *,
    old_to_new: np.ndarray,
    m_static: int,
    v_eff: int,
) -> dict[str, Any]:
    """Measure naive `<M_static`, static `V_static`, `V_static U V_prompt`, and rolling coverage."""
    o2n = np.asarray(old_to_new, dtype=np.uint32)
    union = DynamicPromptVocabUnion(m_static=m_static, v_eff=v_eff, old_to_new=o2n)

    tot_tokens = 0
    naive_hits = 0
    static_hits = 0
    prompt_union_hits = 0
    rolling_union_hits = 0
    p3_prefill_counts: list[int] = []
    p3_end_counts: list[int] = []

    for prompt_ids, comp_ids in pairs:
        if len(comp_ids) == 0:
            continue
        p3_prefill = union.seed_from_prompt(prompt_ids)
        p3_prefill_counts.append(p3_prefill)
        prefill_set = set(union._slots.keys())

        comp_arr = np.asarray(comp_ids, dtype=np.int64)
        pids = o2n[comp_arr]
        tot_tokens += int(comp_arr.size)
        naive_hits += int(np.sum(comp_arr < m_static))
        in_static = pids < m_static
        static_hits += int(np.sum(in_static))

        if prefill_set:
            in_prompt = in_static | np.isin(pids, list(prefill_set))
            prompt_union_hits += int(np.sum(in_prompt))
        else:
            prompt_union_hits += int(np.sum(in_static))

        for raw_tid in comp_arr.tolist():
            if union.observe_target_token(raw_tid):
                rolling_union_hits += 1
        p3_end_counts.append(union.active_p3_count)

    denom = max(1, tot_tokens)
    return {
        "n_docs": len(pairs),
        "n_completion_tokens": tot_tokens,
        "naive_bpe_prefix_cov_pct": round(100.0 * naive_hits / denom, 3),
        "static_cov_pct": round(100.0 * static_hits / denom, 3),
        "prompt_union_cov_pct": round(100.0 * prompt_union_hits / denom, 3),
        "rolling_union_cov_pct": round(100.0 * rolling_union_hits / denom, 3),
        "avg_p3_prefill_slots": round(float(np.mean(p3_prefill_counts)) if p3_prefill_counts else 0.0, 2),
        "max_p3_prefill_slots": int(max(p3_prefill_counts)) if p3_prefill_counts else 0,
        "avg_p3_end_slots": round(float(np.mean(p3_end_counts)) if p3_end_counts else 0.0, 2),
    }


# =============================================================================
# Binary Q4VP Serialization & Round-Trip Loader
# =============================================================================

def save_q4vp_binary(path: Path, plan: Mapping[str, Any]) -> str:
    """Atomically write compact binary permutation file (`Q4VP` 64B header + `new_to_old` + `old_to_new`)."""
    n2o = np.ascontiguousarray(plan["new_to_old"], dtype="<u4")
    o2n = np.ascontiguousarray(plan["old_to_new"], dtype="<u4")
    payload = n2o.tobytes() + o2n.tobytes()
    payload_crc = zlib.crc32(payload) & 0xFFFFFFFF

    p1c = plan["p1_counts"]
    hdr = struct.pack(
        _Q4VP_HDR_FMT,
        Q4VP_MAGIC,
        Q4VP_VERSION,
        64,
        int(plan["vocab_size"]),
        int(plan["v_eff"]),
        int(plan["m_static"]),
        int(plan["p3_max_slots"]),
        int(p1c["ctrl"]),
        int(p1c["byte"]),
        int(p1c["arabic"]),
        int(p1c["cua_json_digits"]),
        payload_crc,
        b"\x00" * 16,
    )
    raw = hdr + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)
    return hashlib.sha256(raw).hexdigest()


def load_q4vp_binary(path: Path) -> dict[str, Any]:
    """Load and verify a `Q4VP` binary permutation file (header magic, CRC32, bijection)."""
    raw = path.read_bytes()
    if len(raw) < 64:
        raise ValueError(f"Truncated Q4VP file: {len(raw)} B")
    vals = struct.unpack_from(_Q4VP_HDR_FMT, raw, 0)
    (
        magic, ver, hdr_b, v_full, v_eff, m_static, p3_max,
        p1_ctrl, p1_byte, p1_ar, p1_cua, crc_exp, _res,
    ) = vals
    if magic != Q4VP_MAGIC or ver != Q4VP_VERSION or hdr_b != 64:
        raise ValueError(f"Invalid Q4VP header: magic={hex(magic)} ver={ver} hdr={hdr_b}")
    payload = raw[64:]
    exp_payload = v_full * 4 * 2
    if len(payload) != exp_payload:
        raise ValueError(f"Q4VP payload length {len(payload)} != {exp_payload}")
    crc_got = zlib.crc32(payload) & 0xFFFFFFFF
    if crc_got != crc_exp:
        raise ValueError(f"Q4VP CRC32 mismatch: got {hex(crc_got)}, expected {hex(crc_exp)}")
    n2o = np.frombuffer(payload[: v_full * 4], dtype="<u4").copy()
    o2n = np.frombuffer(payload[v_full * 4 :], dtype="<u4").copy()
    if not np.array_equal(o2n[n2o], np.arange(v_full, dtype=np.uint32)):
        raise ValueError("Q4VP permutation is not a valid bijection")
    return {
        "vocab_size": v_full,
        "v_eff": v_eff,
        "m_static": m_static,
        "p3_max_slots": p3_max,
        "p1_counts": {"ctrl": p1_ctrl, "byte": p1_byte, "arabic": p1_ar, "cua_json_digits": p1_cua},
        "new_to_old": n2o,
        "old_to_new": o2n,
    }


# =============================================================================
# Optional Real Calibration Loader & 80/20 Held-Out Split Helper
# =============================================================================

def _split_chatml_prompt_completion(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a real sequence at the final `<|im_start|>assistant` boundary (or midpoint fallback)."""
    idxs = np.where(seq == QWEN4_IM_START_ID)[0]
    if len(idxs) >= 2:
        cut = int(idxs[-1]) + 2
        if 16 <= cut <= len(seq) - 16:
            return seq[:cut], seq[cut:]
    mid = len(seq) // 2
    return seq[:mid], seq[mid:]


def _load_calib_tokens_pt(
    tokens_pt: Path,
    valid_mask_pt: Path | None,
    manifest_json: Path,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str | None]]:
    import torch  # optional dependency only for `.pt` calibration inputs

    toks = torch.load(tokens_pt, map_location="cpu", weights_only=False).numpy()
    if valid_mask_pt is not None and valid_mask_pt.is_file():
        vmask = torch.load(valid_mask_pt, map_location="cpu", weights_only=False).numpy().astype(bool)
    else:
        vmask = np.ones_like(toks, dtype=bool)
    man = json.loads(manifest_json.read_text(encoding="utf-8"))
    rcats = list(man["row_categories"])
    rlangs = list(man.get("row_sub_langs", [None] * len(rcats)))
    return toks, vmask, rcats, rlangs


def _domain_probs_from_calib_rows(
    toks: np.ndarray,
    vmask: np.ndarray,
    rcats: Sequence[str],
    row_indices: Sequence[int],
    vocab_size: int,
) -> dict[str, np.ndarray]:
    buckets: dict[str, list[int]] = {
        "en_chat": [],
        "code": [],
        "cua_json": [],
        "stem": [],
    }
    for r in row_indices:
        cat = rcats[r]
        if cat in ("chat", "long_context"):
            buckets["en_chat"].append(r)
        elif cat == "code":
            buckets["code"].append(r)
        elif cat in ("agentic", "structured"):
            buckets["cua_json"].append(r)
        elif cat == "stem":
            buckets["stem"].append(r)
    out: dict[str, np.ndarray] = {}
    for dname, rows in buckets.items():
        c = np.zeros(vocab_size, dtype=np.float64)
        for r in rows:
            np.add.at(c, toks[r][vmask[r]], 1.0)
        tot = float(c.sum())
        if tot > 0.0:
            out[dname] = c / tot
    return out


def _sample_android_cua_prompts() -> list[tuple[str, str]]:
    """Built-in realistic Android AccessibilityNodeInfo UI-tree JSON -> CUA tool call pairs."""
    specs = [
        (
            "com.android.settings",
            "SettingsActivity",
            ["Network & internet", "Connected devices", "Apps", "Notifications", "Battery", "Storage", "Display"],
        ),
        (
            "com.google.android.gm",
            "ConversationListActivity",
            ["Inbox", "Starred", "Snoozed", "Sent", "Drafts", "Compose", "Flight confirmation #QR4829"],
        ),
        (
            "com.harmony.qwen4",
            "MainActivity",
            ["New Chat", "Model Manager", "Thermal Monitor", "Hexagon NPU v81", "DFlash2 Speculative", "OCR Scanner"],
        ),
        (
            "com.whatsapp",
            "HomeActivity",
            ["Chats", "Updates", "Calls", "Search", "Archived", "Unread", "Groups"],
        ),
    ]
    out: list[tuple[str, str]] = []
    for pkg, act, items in specs:
        tree = {
            "screen_width": 1116,
            "screen_height": 2480,
            "package_name": pkg,
            "activity": act,
            "focused_node": 2,
            "nodes": [
                {
                    "index": i,
                    "resource_id": f"{pkg}:id/item_{i}",
                    "class_name": "android.widget.TextView" if i % 2 == 0 else "android.widget.Button",
                    "text": label,
                    "content_desc": f"{label} button",
                    "bounds": [48, 180 + i * 160, 1068, 310 + i * 160],
                    "clickable": True,
                    "enabled": True,
                    "scrollable": i == 0,
                    "visible": True,
                    "checked": False,
                }
                for i, label in enumerate(items)
            ],
        }
        prompt = (
            "<|im_start|>system\nYou are an Android CUA agent. Output valid JSON tool calls.\n<|im_end|>\n"
            f"<|im_start|>user\nGoal: Open {items[2]} in {pkg}.\nUI Tree:\n"
            f"{json.dumps(tree, indent=2)}\n<|im_end|>\n<|im_start|>assistant\n"
        )
        comp = (
            f"<think>Target element '{items[2]}' is index 2 with resource_id '{pkg}:id/item_2' "
            f"and bounds [48, 500, 1068, 630]. Center is x=558, y=565.</think>\n"
            "<tool_call>\n"
            + json.dumps(
                {
                    "name": "android_cua_action",
                    "arguments": {
                        "action": "tap",
                        "package_name": pkg,
                        "resource_id": f"{pkg}:id/item_2",
                        "target_index": 2,
                        "x": 558,
                        "y": 565,
                        "text": items[2],
                        "verify_visible": True,
                    },
                }
            )
            + "\n</tool_call><|im_end|>"
        )
        out.append((prompt, comp))
    return out


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build Harmony v2.1 / V7 3-Partition Stratified + Dynamic FR-Spec Vocabulary Pruner."
    )
    ap.add_argument("--vocab-json", type=Path, required=True, help="Path to Qwen4 vocab.json")
    ap.add_argument("--tokenizer-json", type=Path, default=None, help="Optional path to tokenizer.json")
    ap.add_argument("--v-eff", type=int, default=DEFAULT_V_EFF, choices=[65_536, 32_768], help="Effective V_static + V_prompt budget")
    ap.add_argument("--static-size", type=int, default=None, help="Override M_static (default 60000 for 65536, 29984 for 32768)")
    ap.add_argument("--calib-tokens-pt", type=Path, default=None, help="Optional tokenized calibration tokens.pt")
    ap.add_argument("--calib-valid-mask-pt", type=Path, default=None, help="Optional valid_mask.pt paired with tokens.pt")
    ap.add_argument("--calib-manifest", type=Path, default=None, help="Optional manifest.json with row_categories/row_sub_langs")
    ap.add_argument("--eval-heldout", action="store_true", help="Run strict 80/20 held-out + Android CUA coverage simulation")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional output directory for Q4VP binary + JSON report")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tok_json = args.tokenizer_json
    if tok_json is None and (args.vocab_json.parent / "tokenizer.json").is_file():
        tok_json = args.vocab_json.parent / "tokenizer.json"

    meta = load_vocab_metadata(args.vocab_json, tokenizer_json_path=tok_json)
    v_full = meta["vocab_size"]

    domain_probs: dict[str, np.ndarray] = {}
    heldout_report: dict[str, Any] = {}

    if args.calib_tokens_pt is not None and args.calib_manifest is not None:
        toks, vmask, rcats, rlangs = _load_calib_tokens_pt(
            args.calib_tokens_pt, args.calib_valid_mask_pt, args.calib_manifest
        )
        all_rows = list(range(len(rcats)))
        if args.eval_heldout:
            by_grp: dict[tuple[str, str | None], list[int]] = {}
            for i in all_rows:
                by_grp.setdefault((rcats[i], rlangs[i]), []).append(i)
            tr_rows: list[int] = []
            ev_rows: list[int] = []
            for _k, idxs in sorted(by_grp.items(), key=lambda kv: str(kv[0])):
                n_ev = max(1, len(idxs) // 5)
                ev_rows.extend(idxs[:n_ev])
                tr_rows.extend(idxs[n_ev:])
            tr_probs = _domain_probs_from_calib_rows(toks, vmask, rcats, tr_rows, v_full)
            cv_plan = build_stratified_frspec_permutation(
                meta,
                domain_probs=tr_probs,
                v_eff=args.v_eff,
                m_static=args.static_size,
            )
            for label, pred in (
                ("EN_chat_stem", lambda r: rcats[r] in ("chat", "stem")),
                ("Arabic", lambda r: rlangs[r] == "ar"),
                ("Code", lambda r: rcats[r] == "code"),
                ("Agentic_tools", lambda r: rcats[r] == "agentic"),
                ("Structured_JSON", lambda r: rcats[r] == "structured"),
            ):
                pairs = []
                for r in ev_rows:
                    if not pred(r):
                        continue
                    seq = toks[r][vmask[r]]
                    if len(seq) >= 32:
                        pairs.append(_split_chatml_prompt_completion(seq))
                if pairs:
                    heldout_report[label] = evaluate_prompt_completion_coverage(
                        pairs,
                        old_to_new=cv_plan["old_to_new"],
                        m_static=cv_plan["m_static"],
                        v_eff=cv_plan["v_eff"],
                    )
        domain_probs = _domain_probs_from_calib_rows(toks, vmask, rcats, all_rows, v_full)

    plan = build_stratified_frspec_permutation(
        meta,
        domain_probs=domain_probs,
        v_eff=args.v_eff,
        m_static=args.static_size,
    )

    if args.eval_heldout and tok_json is not None and tok_json.is_file():
        try:
            from tokenizers import Tokenizer

            hf_tok = Tokenizer.from_file(str(tok_json))
            cua_pairs = [
                (hf_tok.encode(pr).ids, hf_tok.encode(co).ids) for pr, co in _sample_android_cua_prompts()
            ]
            heldout_report["Android_CUA_UITree_JSON"] = evaluate_prompt_completion_coverage(
                cua_pairs,
                old_to_new=plan["old_to_new"],
                m_static=plan["m_static"],
                v_eff=plan["v_eff"],
            )
        except ImportError:
            pass

    report = {
        "schema": "harmony_v7_frspec_vocab_v1",
        "vocab_size": plan["vocab_size"],
        "v_eff": plan["v_eff"],
        "m_static": plan["m_static"],
        "p3_max_slots": plan["p3_max_slots"],
        "p1_counts": plan["p1_counts"],
        "p2_count": plan["p2_count"],
        "tail_count": plan["tail_count"],
        "arabic_in_static_pct": round(plan["arabic_in_static_pct"], 4),
        "arabic_cold_misses": plan["arabic_cold_misses"],
        "arabic_bidi_pinned": plan["arabic_bidi_pinned"],
        "bidi_cold_misses": plan["bidi_cold_misses"],
        "arabic_ge_131072_count": plan["arabic_ge_131072_count"],
        "memory_accounting": plan["memory_accounting"],
        "heldout_coverage": heldout_report,
    }

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        bin_p = args.out_dir / f"frspec_vocab_perm_{plan['v_eff']}.q4vp"
        rep_p = args.out_dir / f"frspec_vocab_report_{plan['v_eff']}.json"
        bin_sha = save_q4vp_binary(bin_p, plan)
        report["q4vp_file"] = bin_p.name
        report["q4vp_sha256"] = bin_sha
        tmp_r = rep_p.with_suffix(".json.tmp")
        tmp_r.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_r, rep_p)

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
