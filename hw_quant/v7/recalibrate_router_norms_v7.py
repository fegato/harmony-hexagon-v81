#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""recalibrate_router_norms_v7.py — Harmony V7 +0 B Post-Heal Router + HyperConnection + 1D-Norm + FITQ 2.0 `s_row` Recalibrator (V2).

Freezes 100% of quantized MoE + attention + FFN trellis/weight streams (`+0 B` runtime RAM,
`+0` extra tensors, `+0` runtime cycles, bit-identical SHA-256 verification on every frozen
weight/trellis stream!) and optimizes ONLY existing full-precision parameters already stored
in FITQ 2.0 sharded `safetensors` and `.q4rm` (`FTQ2`) containers:

  1. **MoE Routers & Shared-Expert Gates (`router`):**
       - `mlp.gate.weight` (`tid=70`, BF16/F32/F16 or lossless `P12B`!)
       - `mlp.shared_expert_gate.weight` (`tid=71`, F32/BF16)
  2. **Qwen4 4-Stream Hyper-Connections (`hyper_connection`):**
       - `attn_hyper_connection.hc_norm.weight` (`tid=10`), `mlp_hyper_connection.hc_norm.weight` (`tid=13`),
         `hyper_connection_mixer.hc_norm.weight` (`tid=3`)
       - `attn_hyper_connection.block_inject_weight` (`tid=17`), `mlp_hyper_connection.block_inject_weight` (`tid=19`)
  3. **All 1D RMSNorm / LayerNorm Weights (`norms`):**
       - `input_layernorm`, `post_attention_layernorm`, `self_attn.{q_norm,k_norm}`,
         `self_attn.indexer.{q_layernorm,k_layernorm,q_norm,k_norm}`, `linear_attn.norm`,
         `ple.{norm_key,norm_query,norm_conv}`, `model.norm`
  4. **FITQ 2.0 Unconditional FP32 Per-Row Scales (`s_row`):**
       - `*.s_row` inside FITQ 2.0 `safetensors` shards AND embedded `FTQ2` FP32 `s_row` inside
         mixed-code (`fq1p5`/`fq3`/`fq4`/`plain8`) `.q4rm` experts & dense matrices (`|s| >= 2^-126`).

Bilingual Non-Regression Guarantee (`--max-flip-regress 0` default):
  - Evaluates separate **Arabic (`arabic`)**, **English (`english`)**, and **Code (`code`)**
    held-out validation splits for BOTH KL divergence and Top-1 argmax flip counts vs BF16.
  - Rejects ANY update that increases Top-1 flips beyond `--max-flip-regress` (`0` default)
    or regresses KL beyond `--max-domain-kl-regress` (`0.0` default) on ANY domain, rolling
    back **bit-for-bit** to the last verified guard-passing checkpoint (or exact step-0 state!).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, BinaryIO, Mapping, Sequence

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(THIS_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# =============================================================================
# 1. Trainable +0 B Parameter Whitelist, Domain Classifier & Focal Weighting
# =============================================================================

DEFAULT_FOCAL_WEIGHT = 2.5
DEFAULT_PARAM_GROUPS: tuple[str, ...] = ("router", "norms", "hyper_connection", "s_row")
FP32_MIN_NORMAL = float(np.ldexp(1.0, -126))

# Canonical `.q4rm` & `FTQ2` constants for direct +0 B container patching
Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096
PAGE_2M = 2 * 1024 * 1024
V7_MAX_Q4RM_BYTES = 12_168_454_144
_STREAM_CHUNK = 8 * 1024 * 1024

Q4_MODEL_FLAG_NORM_PLUS_ONE = 1 << 3
Q4_MODEL_FLAG_HAS_CRC32 = 1 << 6
Q4_TFLAG_PAGE_ALIGNED = 1 << 4
Q4_TFLAG_NORM_PLUS_ONE = 1 << 9

Q4_QT_F32 = 0
Q4_QT_F16 = 1
Q4_QT_BF16 = 2
Q4_QT_HVX_P12_BF16 = 64
Q4_QT_HVX_FITQ2_BASE = 80
Q4_QT_HVX_FITQ2_PLAIN8 = 95
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_P12 = 8
Q4_LAYOUT_HVX_FITQ2_32 = 10
Q4_FITQ2_MAT_MAGIC = 0x32515446
Q4_FITQ2_FLAG_SROW_FP32 = 1 << 2
Q4_P12_FLAG_EX_SPLIT256 = 1 << 2
Q4_LAYER_GLOBAL = 0xFFFF

Q4_TID_OUTPUT_LM_HEAD = 2
Q4_TID_OUTPUT_HC_NORM = 3
Q4_TID_OUTPUT_HC_DOWN = 4
Q4_TID_OUTPUT_HC_UP = 5
Q4_TID_HC_ATTN_NORM = 10
Q4_TID_HC_ATTN_UP = 12
Q4_TID_HC_FFN_NORM = 13
Q4_TID_HC_FFN_UP = 15
Q4_TID_HC_ATTN_DOWN = 16
Q4_TID_HC_ATTN_INJECT = 17
Q4_TID_HC_FFN_DOWN = 18
Q4_TID_HC_FFN_INJECT = 19
Q4_TID_SSM_NORM = 25
Q4_TID_SSM_OUT = 26
Q4_TID_GDN_QKV = 27
Q4_TID_GDN_GATE = 28
Q4_TID_ATTN_Q = 40
Q4_TID_ATTN_K = 41
Q4_TID_ATTN_V = 42
Q4_TID_ATTN_Q_NORM = 43
Q4_TID_ATTN_K_NORM = 44
Q4_TID_ATTN_OUTPUT = 45
Q4_TID_INDEXER_Q_PROJ = 46
Q4_TID_INDEXER_K_PROJ = 47
Q4_TID_INDEXER_Q_NORM = 48
Q4_TID_INDEXER_K_NORM = 49
Q4_TID_PLE_KEY = 60
Q4_TID_PLE_VALUE = 61
Q4_TID_PLE_NORM_KEY = 62
Q4_TID_PLE_NORM_QUERY = 63
Q4_TID_PLE_NORM_CONV = 65
Q4_TID_FFN_GATE_INP = 70
Q4_TID_FFN_GATE_INP_SHEXP = 71
Q4_TID_FFN_GATE_SHEXP = 72
Q4_TID_FFN_UP_SHEXP = 73
Q4_TID_FFN_DOWN_SHEXP = 74

# All 10 Gemma RMSNorm TIDs pre-folded with `(1 + w)` by `pack_v7_fitq2_q4rm.py`
# when `Q4_MODEL_FLAG_NORM_PLUS_ONE == 0` and `Q4_TFLAG_NORM_PLUS_ONE == 0`.
# (`Q4_TID_SSM_NORM = 25` is direct and MUST NOT add +1.0!)
GEMMA_NORM_TIDS: frozenset[int] = frozenset({
    Q4_TID_OUTPUT_HC_NORM,
    Q4_TID_HC_ATTN_NORM,
    Q4_TID_HC_FFN_NORM,
    Q4_TID_ATTN_Q_NORM,
    Q4_TID_ATTN_K_NORM,
    Q4_TID_INDEXER_Q_NORM,
    Q4_TID_INDEXER_K_NORM,
    Q4_TID_PLE_NORM_KEY,
    Q4_TID_PLE_NORM_QUERY,
    Q4_TID_PLE_NORM_CONV,
})

_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
_FTQ2_HDR_FMT = "<IHHHHHHIIffIIIIII72s"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_FTQ2_HDR_FMT) == 128

PARAM_GROUP_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "router": (
        re.compile(r"(^|\.)mlp\.gate\.weight$"),
        re.compile(r"(^|\.)mlp\.shared_expert_gate\.weight$"),
    ),
    "norms": (
        re.compile(r"(^|\.)input_layernorm\.weight$"),
        re.compile(r"(^|\.)post_attention_layernorm\.weight$"),
        re.compile(r"(^|\.)self_attn\.(q_norm|k_norm)\.weight$"),
        re.compile(r"(^|\.)self_attn\.indexer\.(q|k)_(layer)?norm\.weight$"),
        re.compile(r"(^|\.)linear_attn\.norm\.weight$"),
        re.compile(r"(^|\.)ple\.norm_(key|query|conv)\.weight$"),
        re.compile(r"(^|\.)model(\.language_model)?\.norm\.weight$"),
        re.compile(r"^norm\.weight$"),
    ),
    "hyper_connection": (
        re.compile(r"(^|\.)(attn|mlp)_hyper_connection\.hc_norm\.weight$"),
        re.compile(r"(^|\.)(attn|mlp)_hyper_connection\.block_inject_weight(\.weight)?$"),
        re.compile(r"(^|\.)hyper_connection_mixer\.hc_norm\.weight$"),
        re.compile(r"(^|\.)hc_(attn|ffn)_norm\.weight$"),
        re.compile(r"(^|\.)output_hc_norm\.weight$"),
        re.compile(r"(^|\.)hc_(attn|ffn)_inject(\.weight)?$"),
        re.compile(r"(^|\.)(attn|mlp)_hyper_connection\.[A-Za-z0-9_]*scale(\.weight)?$"),
    ),
    "s_row": (
        re.compile(r"\.s_row$"),
    ),
}

# Flat tuple preserved for V1 callers
TRAINABLE_PARAM_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    pat for grp in DEFAULT_PARAM_GROUPS for pat in PARAM_GROUP_PATTERNS[grp]
)

# Arabic Unicode ranges + CUA / tool-call / JSON / Code token detectors
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_CUA_TOOL_RE = re.compile(
    r"(<tool_call>|</tool_call>|<tool_response>|</tool_response>|"
    r'"(bounds|clickable|node|node_id|action|arguments|resource_id|content_desc|package|class|tap|click|type|scroll)"|'
    r"\bnode_\d+\b|[\{\}\[\]:,])",
    re.IGNORECASE,
)
_CODE_TOKEN_RE = re.compile(
    r"(\b(def|class|return|import|const|let|var|struct|uint32_t|int32_t|fn|pub|impl|async|await|nullptr)\b|"
    r"==|!=|<=|>=|->|::|\(\)|[\{\}\[\];]|<tool_call>|</tool_call>)",
)


def parse_param_groups(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return DEFAULT_PARAM_GROUPS
    if isinstance(raw, str):
        items = [x.strip().lower() for x in raw.split(",") if x.strip()]
    else:
        items = [str(x).strip().lower() for x in raw if str(x).strip()]
    if not items:
        raise ValueError("param_groups must not be empty")
    valid = set(PARAM_GROUP_PATTERNS.keys())
    unknown = [x for x in items if x not in valid]
    if unknown:
        raise ValueError(f"Unknown param groups {unknown}; valid={sorted(valid)}")
    return tuple(dict.fromkeys(items))


# Non-trunk parameter prefixes (MTP heads, vision towers, multimodal projectors)
# that MUST NEVER be recalibrated or mapped onto LLM trunk layer indices in `.q4rm`.
_NON_TRUNK_PREFIXES: tuple[str, ...] = (
    "mtp.",
    "model.mtp.",
    "language_model.mtp.",
    "model.language_model.mtp.",
    "visual.",
    "model.visual.",
    "vision_tower.",
    "model.vision_tower.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)


def _strip_model_prefix(name: str) -> str:
    tail = name
    for pfx in ("model.language_model.", "language_model.", "model."):
        if tail.startswith(pfx):
            return tail[len(pfx):]
    return tail


def _is_non_trunk_param(name: str) -> bool:
    """Return True if `name` belongs to a non-trunk module (MTP, vision tower, multimodal projector)."""
    if name.startswith(_NON_TRUNK_PREFIXES):
        return True
    tail = _strip_model_prefix(name)
    return tail.startswith(("mtp.", "visual.", "vision_tower.", "multi_modal_projector."))


def classify_recalibratable_param(name: str) -> str | None:
    """Classify `name` into its `+0 B` trainable group (`router|norms|hyper_connection|s_row`) or None."""
    if _is_non_trunk_param(name):
        return None
    for grp, pats in PARAM_GROUP_PATTERNS.items():
        if any(p.search(name) is not None for p in pats):
            return grp
    return None


def is_recalibratable_param_name(
    name: str,
    *,
    param_groups: Sequence[str] | None = None,
) -> bool:
    """Return True iff `name` is an eligible +0 B router, norm, hyper_connection, or FITQ 2.0 `s_row`."""
    grp = classify_recalibratable_param(name)
    if grp is None:
        return False
    allowed = set(DEFAULT_PARAM_GROUPS if param_groups is None else parse_param_groups(param_groups))
    return grp in allowed


def is_focal_cua_or_arabic_text(token_text: str) -> bool:
    """Return True iff `token_text` belongs to Arabic RTL or CUA/JSON/<tool_call> focal class."""
    if not token_text:
        return False
    return (_ARABIC_RE.search(token_text) is not None) or (_CUA_TOOL_RE.search(token_text) is not None)


def classify_token_domain(token_text: str) -> str:
    """Classify a token/span into `arabic`, `code`, or `english` for bilingual KL/flip guarding."""
    if not token_text:
        return "english"
    if _ARABIC_RE.search(token_text) is not None:
        return "arabic"
    if (_CUA_TOOL_RE.search(token_text) is not None) or (_CODE_TOKEN_RE.search(token_text) is not None):
        return "code"
    return "english"


def build_focal_token_weights(
    token_texts: Sequence[str],
    *,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
) -> np.ndarray:
    """Assign `focal_weight` (default 2.5x) to Arabic/CUA/tool/JSON tokens and 1.0x to others."""
    return np.asarray(
        [focal_weight if is_focal_cua_or_arabic_text(t) else 1.0 for t in token_texts],
        dtype=np.float32,
    )


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float = 0.0) -> float:
    if total_steps <= 1:
        return lr_max
    frac = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))


def _crc32_u32(data: bytes | memoryview) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _recompute_rm_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    c = _crc32_u32(hdr[:Q4_HEADER_BYTES])
    struct.pack_into("<I", hdr, 24, c)
    return c


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_safetensors_f32(path: Path, tensors: Mapping[str, np.ndarray], metadata: Mapping[str, str]) -> str:
    header: dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    chunks: list[bytes] = []
    cur = 0
    for k in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[k], dtype=np.float32)
        raw = arr.astype("<f4", copy=False).tobytes()
        header[k] = {"dtype": "F32", "shape": [int(d) for d in arr.shape], "data_offsets": [cur, cur + len(raw)]}
        chunks.append(raw)
        cur += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - (len(hb) % 8)) % 8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    h = hashlib.sha256()
    with tmp.open("wb") as f:
        lb = struct.pack("<Q", len(hb))
        f.write(lb)
        h.update(lb)
        f.write(hb)
        h.update(hb)
        for c in chunks:
            f.write(c)
            h.update(c)
    os.replace(tmp, path)
    return h.hexdigest()


def _read_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
    """Pure-Python reader for F32/BF16/F16 safetensors delta files."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {path}")
    hlen = struct.unpack_from("<Q", raw, 0)[0]
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: dict[str, np.ndarray] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        dt = meta["dtype"]
        shape = tuple(int(d) for d in meta["shape"])
        s, e = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        blob = raw[base + s : base + e]
        if dt == "F32":
            arr = np.frombuffer(blob, dtype="<f4").reshape(shape).copy()
        elif dt == "F16":
            arr = np.frombuffer(blob, dtype="<f2").reshape(shape).astype(np.float32)
        elif dt == "BF16":
            u16 = np.frombuffer(blob, dtype="<u2").reshape(shape)
            arr = (u16.astype(np.uint32) << np.uint32(16)).view("<f4").copy()
        else:
            raise ValueError(f"Unsupported delta dtype {dt!r} for {k!r}")
        out[k] = arr
    return out


def validate_srow_f32_normal(arr: np.ndarray, *, label: str = "s_row") -> np.ndarray:
    """Validate unconditional FP32 normal finite `s_row` (`|s| >= 2^-126`, 0 NaN/Inf/zero/subnormal)."""
    sr = np.ascontiguousarray(np.asarray(arr, dtype="<f4").ravel())
    abs_s = np.abs(sr)
    if (
        np.any(np.isnan(sr))
        or np.any(np.isinf(sr))
        or np.any(sr == 0.0)
        or np.any((abs_s > 0.0) & (abs_s < FP32_MIN_NORMAL))
    ):
        raise ValueError(f"Invalid FP32 {label}: contains NaN, Inf, zero, or subnormal (< 2^-126)")
    return sr


# =============================================================================
# 2. Bilingual AR / EN / Code KL & Top-1 Flip Guard + Bit-Exact Rollback
# =============================================================================

def evaluate_bilingual_kl_and_flips(
    p_teacher: np.ndarray,
    p_student: np.ndarray,
    domain_labels: Sequence[str],
    token_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute pooled & per-domain (AR/EN/Code) KL divergence and exact Top-1 argmax flip counts."""
    pt = np.asarray(p_teacher, dtype=np.float64)
    ps = np.asarray(p_student, dtype=np.float64)
    t_len = int(pt.shape[0])
    if len(domain_labels) != t_len:
        raise ValueError(f"domain_labels len {len(domain_labels)} != T={t_len}")
    wt = np.ones(t_len, dtype=np.float64) if token_weights is None else np.asarray(token_weights, dtype=np.float64)

    log_pt = np.log(np.clip(pt, 1e-12, 1.0))
    log_ps = np.log(np.clip(ps, 1e-12, 1.0))
    kl_tok = np.maximum(np.sum(pt * (log_pt - log_ps), axis=-1), 0.0)
    flips_tok = (np.argmax(ps, axis=-1) != np.argmax(pt, axis=-1))

    per_domain: dict[str, dict[str, Any]] = {}
    dom_arr = np.asarray(list(domain_labels))
    for dom in sorted(set(domain_labels)):
        mask = (dom_arr == dom)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        d_kl = kl_tok[mask]
        d_w = wt[mask]
        d_flips = int(np.sum(flips_tok[mask]))
        per_domain[dom] = {
            "token_count": cnt,
            "mean_kl": float(np.mean(d_kl)),
            "weighted_kl": float(np.sum(d_kl * d_w) / max(float(np.sum(d_w)), 1e-12)),
            "top1_flips": d_flips,
            "top1_agree_pct": round(100.0 * (cnt - d_flips) / float(cnt), 4),
        }

    tot_flips = int(np.sum(flips_tok))
    return {
        "token_count": t_len,
        "pooled_weighted_kl": float(np.sum(kl_tok * wt) / max(float(np.sum(wt)), 1e-12)),
        "pooled_uniform_kl": float(np.mean(kl_tok)),
        "total_flips": tot_flips,
        "top1_agree_pct": round(100.0 * (t_len - tot_flips) / max(1, t_len), 4),
        "per_domain": per_domain,
    }


class BilingualKLFlipGuard:
    """Fail-closed bilingual (AR/EN/Code) KL & Top-1 flip non-regression guard with bit-exact rollback."""

    def __init__(
        self,
        baseline_metrics: Mapping[str, Any],
        *,
        max_flip_regress: int = 0,
        max_domain_kl_regress: float = 0.0,
    ) -> None:
        if max_flip_regress < 0:
            raise ValueError(f"max_flip_regress must be >= 0, got {max_flip_regress}")
        if not math.isfinite(max_domain_kl_regress) or max_domain_kl_regress < 0.0:
            raise ValueError(
                f"max_domain_kl_regress must be finite and >= 0.0, got {max_domain_kl_regress}"
            )
        base_pooled = float(baseline_metrics["pooled_weighted_kl"])
        if not math.isfinite(base_pooled):
            raise ValueError(f"Baseline pooled_weighted_kl must be finite, got {base_pooled}")
        for dom, b_rec in sorted(baseline_metrics.get("per_domain", {}).items()):
            b_kl = float(b_rec["mean_kl"])
            if not math.isfinite(b_kl):
                raise ValueError(f"Baseline domain={dom} mean_kl must be finite, got {b_kl}")
        self.baseline = baseline_metrics
        self.max_flip_regress = int(max_flip_regress)
        self.max_domain_kl_regress = float(max_domain_kl_regress)
        self.best_pooled_kl = base_pooled
        self.accepted_updates = 0
        self.rejected_updates = 0
        self.last_violations: list[str] = []

    def check_candidate(self, cand_metrics: Mapping[str, Any]) -> tuple[bool, list[str]]:
        """Return `(accepted, violations)` checking EVERY domain's KL and Top-1 flip count."""
        violations: list[str] = []
        base_doms = self.baseline.get("per_domain", {})
        cand_doms = cand_metrics.get("per_domain", {})
        for dom, b_rec in sorted(base_doms.items()):
            c_rec = cand_doms.get(dom)
            if c_rec is None:
                violations.append(f"missing_domain:{dom}")
                continue
            flip_delta = int(c_rec["top1_flips"]) - int(b_rec["top1_flips"])
            if flip_delta > self.max_flip_regress:
                violations.append(
                    f"domain={dom}:flip_regress=+{flip_delta}>{self.max_flip_regress}"
                )
            c_kl = float(c_rec["mean_kl"])
            kl_lim = float(b_rec["mean_kl"]) * (1.0 + self.max_domain_kl_regress) + 1e-12
            if not math.isfinite(c_kl):
                violations.append(f"domain={dom}:non_finite_kl={c_kl}")
            elif c_kl > kl_lim:
                violations.append(
                    f"domain={dom}:kl_regress={c_kl:.8f}>{kl_lim:.8f}"
                )
            if "weighted_kl" in c_rec and not math.isfinite(float(c_rec["weighted_kl"])):
                violations.append(f"domain={dom}:non_finite_weighted_kl={c_rec['weighted_kl']}")
        cand_pooled = float(cand_metrics["pooled_weighted_kl"])
        if not math.isfinite(cand_pooled):
            violations.append(f"non_finite_pooled_kl:{cand_pooled}")
        elif cand_pooled >= self.best_pooled_kl - 1e-12:
            violations.append(
                f"pooled_kl_not_improved:{cand_pooled:.8f}>={self.best_pooled_kl:.8f}"
            )
        if "pooled_uniform_kl" in cand_metrics and not math.isfinite(float(cand_metrics["pooled_uniform_kl"])):
            violations.append(f"non_finite_pooled_uniform_kl:{cand_metrics['pooled_uniform_kl']}")
        if violations:
            self.rejected_updates += 1
            self.last_violations = list(violations)
            return False, violations
        self.best_pooled_kl = cand_pooled
        self.accepted_updates += 1
        self.last_violations = []
        return True, []


# =============================================================================
# 3. Direct +0 B Streaming Patchers for `.q4rm` (`FTQ2`) and FITQ 2.0 `safetensors`
# =============================================================================

def _align_up(x: int, a: int) -> int:
    return ((int(x) + int(a) - 1) // int(a)) * int(a)


def _stream_copy_range(fi: BinaryIO, fo: BinaryIO, src_off: int, nbytes: int) -> int:
    """Stream-copy `[src_off, src_off + nbytes)` from `fi` to `fo` in 8 MiB chunks; return CRC32."""
    fi.seek(int(src_off))
    rem = int(nbytes)
    crc = 0
    while rem > 0:
        chunk = fi.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF reading offset {src_off}, remaining {rem}")
        fo.write(chunk)
        crc = zlib.crc32(chunk, crc)
        rem -= len(chunk)
    return crc & 0xFFFFFFFF


def _stream_crc32_range(f: BinaryIO, off: int, nbytes: int) -> int:
    """Compute CRC32 over `[off, off + nbytes)` streaming in 8 MiB chunks."""
    f.seek(int(off))
    rem = int(nbytes)
    crc = 0
    while rem > 0:
        chunk = f.read(min(_STREAM_CHUNK, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF hashing CRC32 at offset {off}, remaining {rem}")
        crc = zlib.crc32(chunk, crc)
        rem -= len(chunk)
    return crc & 0xFFFFFFFF


def _stream_sha256_spans(f: BinaryIO, spans: Sequence[tuple[int, int]]) -> str:
    """Compute SHA-256 over an ordered sequence of `(file_offset, byte_len)` spans in 8 MiB chunks."""
    h = hashlib.sha256()
    for off, nbytes in spans:
        rem = int(nbytes)
        if rem <= 0:
            continue
        f.seek(int(off))
        while rem > 0:
            chunk = f.read(min(_STREAM_CHUNK, rem))
            if not chunk:
                raise EOFError(f"Unexpected EOF hashing SHA-256 at offset {off}, remaining {rem}")
            h.update(chunk)
            rem -= len(chunk)
    return h.hexdigest()


def _stream_copy_file_with_sha256(src: Path, dst: Path) -> tuple[int, str]:
    """Stream-copy a whole file in 8 MiB chunks, returning `(total_bytes, sha256_hex)`."""
    h = hashlib.sha256()
    tot = 0
    with src.open("rb") as fi, dst.open("wb") as fo:
        while True:
            chunk = fi.read(_STREAM_CHUNK)
            if not chunk:
                break
            fo.write(chunk)
            h.update(chunk)
            tot += len(chunk)
    return tot, h.hexdigest()


def _f32_to_bf16_u16_checked(a32: np.ndarray, *, label: str) -> np.ndarray:
    """Convert finite FP32 array to canonical BF16 uint16 (RNE, -0 -> +0) rejecting NaN/Inf overflow."""
    if not np.all(np.isfinite(a32)):
        raise ValueError(f"Non-finite value (NaN/Inf) in {label!r}")
    u32 = np.ascontiguousarray(a32, dtype="<f4").view("<u4")
    u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError(f"BF16 overflow (Inf/NaN) encoding {label!r}")
    return np.where(u16 == np.uint16(0x8000), np.uint16(0), u16)


def _validate_dense_fp_shape(arr: np.ndarray, td: Sequence[Any], *, label: str) -> np.ndarray:
    """Validate exact rank, shape (catching transposes & >2D), and finiteness against `.q4rm` descriptor."""
    a = np.asarray(arr)
    tid = int(td[22])
    n_dims = int(td[27])
    d0, d1, d2, d3 = int(td[2]), int(td[3]), int(td[4]), int(td[5])
    if a.ndim == 0:
        raise ValueError(f"Scalar array rejected for {label!r} (tid={tid}, dims=({d0},{d1}))")

    if n_dims == 1 or (n_dims == 2 and d1 == 0):
        # 1D tensors store `dims=(N, 0, 0, 0)`. HF `shared_expert_gate.weight` (`tid=71`) is `[1, hidden]`
        # flattened to `[hidden]` by `pack_v7_fitq2_q4rm.py`.
        if a.shape == (d0,):
            a_checked = a
        elif tid == Q4_TID_FFN_GATE_INP_SHEXP and a.shape == (1, d0):
            a_checked = a.reshape(d0)
        else:
            raise ValueError(
                f"Shape mismatch patching 1D {label!r} (tid={tid}): got {a.shape}, expected ({d0},)"
            )
    elif n_dims == 2:
        # 2D row-major `.q4rm` tensors store `dims=(k_cols, n_rows, 0, 0)` for logical shape `(n_rows, k_cols)`.
        if a.ndim == 2 and a.shape == (d1, d0):
            a_checked = a
        elif tid == Q4_TID_FFN_GATE_INP_SHEXP and d1 == 1 and a.shape == (d0,):
            a_checked = a.reshape(1, d0)
        else:
            raise ValueError(
                f"Shape mismatch patching 2D {label!r} (tid={tid}): got {a.shape}, expected ({d1}, {d0})"
            )
    else:
        exp_shape = tuple(reversed([d for d in (d0, d1, d2, d3)[:n_dims]]))
        if tuple(a.shape) != exp_shape:
            raise ValueError(
                f"Shape mismatch patching {n_dims}D {label!r} (tid={tid}): got {a.shape}, expected {exp_shape}"
            )
        a_checked = a

    a32 = np.ascontiguousarray(a_checked, dtype="<f4")
    if not np.all(np.isfinite(a32)):
        raise ValueError(f"Non-finite value (NaN/Inf) in dense tensor {label!r}")
    return a32


def _encode_fp_blob(
    arr_f32: np.ndarray,
    qtype: int,
    layout_mode: int,
    orig_blob: bytes,
    *,
    label: str = "dense_fp",
) -> tuple[bytes, dict[str, Any]]:
    """Re-encode an updated unquantized FP tensor matching its exact `.q4rm` `qtype` & `layout_mode`."""
    a32 = np.ascontiguousarray(arr_f32, dtype="<f4")
    if not np.all(np.isfinite(a32)):
        raise ValueError(f"Non-finite value (NaN/Inf) encoding {label!r}")
    if qtype == Q4_QT_F32 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        raw = a32.tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(raw)] + [0] * 5}
    if qtype == Q4_QT_F16 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        if a32.size > 0 and float(np.max(np.abs(a32))) > 65504.0:
            raise ValueError(f"FP16 overflow (|x| > 65504) encoding {label!r}")
        a16 = a32.astype("<f2")
        if not np.all(np.isfinite(a16)):
            raise ValueError(f"FP16 overflow (Inf/NaN) encoding {label!r}")
        raw = a16.tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(raw)] + [0] * 5}
    if qtype == Q4_QT_BF16 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        u16 = _f32_to_bf16_u16_checked(a32, label=label)
        raw = u16.tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(raw)] + [0] * 5}
    if qtype == Q4_QT_HVX_P12_BF16 and layout_mode == Q4_LAYOUT_HVX_P12:
        import pack_p12_q4rm as p12

        _orig_u16, dec_info = p12.decode_p12_bf16(orig_blob, use_vlut32_sim=False)
        u16 = _f32_to_bf16_u16_checked(a32, label=label)
        split256 = bool(int(dec_info["flags"]) & Q4_P12_FLAG_EX_SPLIT256)
        nb, enc_info = p12.encode_p12_bf16(u16, split256=split256)
        return nb, {"plane_off": enc_info["plane_off"], "plane_size": enc_info["plane_size"]}
    raise ValueError(f"Unsupported unquantized tensor format for {label!r}: qtype={qtype}, layout_mode={layout_mode}")


_Q4RM_EXPERT_SROW_RE = re.compile(
    r"^layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_up_proj|gate_up|w13|gate_proj|up_proj|down_proj|gate|up|down|w1|w2|w3)(?:\.weight)?\.s_row$"
)
_Q4RM_LAYER_DENSE_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

_DENSE_SUFFIX_TO_TID: dict[str, int] = {
    "mlp.gate.weight": Q4_TID_FFN_GATE_INP,
    "mlp.shared_expert_gate.weight": Q4_TID_FFN_GATE_INP_SHEXP,
    "attn_hyper_connection.hc_norm.weight": Q4_TID_HC_ATTN_NORM,
    "attn_hyper_connection.block_inject_weight": Q4_TID_HC_ATTN_INJECT,
    "attn_hyper_connection.block_inject_weight.weight": Q4_TID_HC_ATTN_INJECT,
    "hc_attn_norm.weight": Q4_TID_HC_ATTN_NORM,
    "hc_attn_inject.weight": Q4_TID_HC_ATTN_INJECT,
    "mlp_hyper_connection.hc_norm.weight": Q4_TID_HC_FFN_NORM,
    "mlp_hyper_connection.block_inject_weight": Q4_TID_HC_FFN_INJECT,
    "mlp_hyper_connection.block_inject_weight.weight": Q4_TID_HC_FFN_INJECT,
    "hc_ffn_norm.weight": Q4_TID_HC_FFN_NORM,
    "hc_ffn_inject.weight": Q4_TID_HC_FFN_INJECT,
    "post_attention_layernorm.weight": Q4_TID_HC_FFN_NORM,
    "input_layernorm.weight": Q4_TID_HC_ATTN_NORM,
    "linear_attn.norm.weight": Q4_TID_SSM_NORM,
    "self_attn.q_norm.weight": Q4_TID_ATTN_Q_NORM,
    "self_attn.k_norm.weight": Q4_TID_ATTN_K_NORM,
    "self_attn.indexer.q_layernorm.weight": Q4_TID_INDEXER_Q_NORM,
    "self_attn.indexer.k_layernorm.weight": Q4_TID_INDEXER_K_NORM,
    "self_attn.indexer.q_norm.weight": Q4_TID_INDEXER_Q_NORM,
    "self_attn.indexer.k_norm.weight": Q4_TID_INDEXER_K_NORM,
    "ple.norm_key.weight": Q4_TID_PLE_NORM_KEY,
    "ple.norm_query.weight": Q4_TID_PLE_NORM_QUERY,
    "ple.norm_conv.weight": Q4_TID_PLE_NORM_CONV,
}

# Canonical FITQ 2.0 dense matrix suffix (after stripping optional `.weight` + `.s_row`) -> `.q4rm` TID
_DENSE_FTQ2_SROW_SUFFIX_TO_TID: dict[str, int] = {
    "attn_hyper_connection.input_mix_weight_down": Q4_TID_HC_ATTN_DOWN,
    "attn_hyper_connection.input_mix_weight_up": Q4_TID_HC_ATTN_UP,
    "mlp_hyper_connection.input_mix_weight_down": Q4_TID_HC_FFN_DOWN,
    "mlp_hyper_connection.input_mix_weight_up": Q4_TID_HC_FFN_UP,
    "linear_attn.in_proj_qkv": Q4_TID_GDN_QKV,
    "linear_attn.in_proj_z": Q4_TID_GDN_GATE,
    "linear_attn.out_proj": Q4_TID_SSM_OUT,
    "self_attn.q_proj": Q4_TID_ATTN_Q,
    "self_attn.k_proj": Q4_TID_ATTN_K,
    "self_attn.v_proj": Q4_TID_ATTN_V,
    "self_attn.o_proj": Q4_TID_ATTN_OUTPUT,
    "self_attn.indexer.q_proj": Q4_TID_INDEXER_Q_PROJ,
    "self_attn.indexer.k_proj": Q4_TID_INDEXER_K_PROJ,
    "ple.key_proj": Q4_TID_PLE_KEY,
    "ple.value_proj": Q4_TID_PLE_VALUE,
    "mlp.shared_expert.gate_proj": Q4_TID_FFN_GATE_SHEXP,
    "mlp.shared_expert.up_proj": Q4_TID_FFN_UP_SHEXP,
    "mlp.shared_expert.down_proj": Q4_TID_FFN_DOWN_SHEXP,
}

_GLOBAL_DENSE_FTQ2_SROW_TO_TID: dict[str, int] = {
    "lm_head": Q4_TID_OUTPUT_LM_HEAD,
    "hyper_connection_mixer.input_mix_weight_down": Q4_TID_OUTPUT_HC_DOWN,
    "hyper_connection_mixer.input_mix_weight_up": Q4_TID_OUTPUT_HC_UP,
}

_PROJ_ALIAS_MAP: dict[str, str] = {
    "gate_proj": "gate",
    "gate": "gate",
    "w1": "gate",
    "up_proj": "up",
    "up": "up",
    "w3": "up",
    "down_proj": "down",
    "down": "down",
    "w2": "down",
    "gate_up_proj": "gate_up",
    "gate_up": "gate_up",
    "w13": "gate_up",
}


def _resolve_q4rm_delta_key(name: str) -> tuple[str, Any] | None:
    """Map a calibrated trunk parameter key to its exact `.q4rm` target.

    Returns one of:
      - `("expert_ftq2_srow", (lid, eid, "gate"|"up"|"down"))`
      - `("expert_ftq2_gate_up_srow", (lid, eid))` (canonical FITQ 2.0 fused `gate_up` split into `[0:N/2]`/`[N/2:N]`)
      - `("dense_ftq2_srow", (lid, tid))`
      - `("dense_ftq2_index_qk_srow", lid)` (fused `self_attn.indexer.index_qk_proj` split Q/K)
      - `("dense_fp", (lid, tid))`
      - `None` if unrecognized or non-trunk (`mtp.*`, `model.visual.*`, etc.)
    """
    if _is_non_trunk_param(name):
        return None

    tail = _strip_model_prefix(name)
    m_es = _Q4RM_EXPERT_SROW_RE.match(tail)
    if m_es is not None:
        lid, eid, raw_proj = int(m_es.group(1)), int(m_es.group(2)), m_es.group(3)
        proj = _PROJ_ALIAS_MAP[raw_proj]
        if proj == "gate_up":
            return ("expert_ftq2_gate_up_srow", (lid, eid))
        return ("expert_ftq2_srow", (lid, eid, proj))

    if name.endswith(".s_row"):
        base = name[:-6]
        if base.endswith(".weight"):
            base = base[:-7]
        tail_b = _strip_model_prefix(base)
        if tail_b in _GLOBAL_DENSE_FTQ2_SROW_TO_TID:
            return ("dense_ftq2_srow", (Q4_LAYER_GLOBAL, _GLOBAL_DENSE_FTQ2_SROW_TO_TID[tail_b]))
        m_ld_s = _Q4RM_LAYER_DENSE_RE.match(tail_b)
        if m_ld_s is not None:
            lid = int(m_ld_s.group(1))
            sub = m_ld_s.group(2)
            if sub == "self_attn.indexer.index_qk_proj":
                return ("dense_ftq2_index_qk_srow", lid)
            if sub in _DENSE_FTQ2_SROW_SUFFIX_TO_TID:
                return ("dense_ftq2_srow", (lid, _DENSE_FTQ2_SROW_SUFFIX_TO_TID[sub]))
        return None

    if tail in ("hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", "norm.weight"):
        return ("dense_fp", (Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_HC_NORM))

    m_ld = _Q4RM_LAYER_DENSE_RE.match(tail)
    if m_ld is not None:
        lid = int(m_ld.group(1))
        sub = m_ld.group(2)
        if sub in _DENSE_SUFFIX_TO_TID:
            return ("dense_fp", (lid, _DENSE_SUFFIX_TO_TID[sub]))
    return None


def _read_ftq2_srow_meta(f: BinaryIO, blob_off: int, blob_len: int, tag: str) -> tuple[int, int]:
    """Read & validate 128B FTQ2 sub-header at `blob_off`, returning `(n_rows, srow_off)`."""
    f.seek(int(blob_off))
    hb = f.read(128)
    if len(hb) != 128:
        raise ValueError(f"{tag}: truncated FTQ2 header at offset {blob_off}")
    mh = struct.unpack(_FTQ2_HDR_FMT, hb)
    if mh[0] != Q4_FITQ2_MAT_MAGIC or (mh[3] & Q4_FITQ2_FLAG_SROW_FP32) == 0:
        raise ValueError(f"{tag}: missing valid FTQ2 FP32 s_row header (magic=0x{mh[0]:08x}, flags=0x{mh[3]:x})")
    n_rows, srow_off = int(mh[7]), int(mh[13])
    if srow_off < 128 or srow_off + n_rows * 4 > int(blob_len):
        raise ValueError(f"{tag}: FTQ2 s_row range [{srow_off}, {srow_off + n_rows * 4}) outside blob ({blob_len} B)")
    return n_rows, srow_off


def _ftq2_frozen_spans(blob_off: int, blob_len: int, n_rows: int, srow_off: int) -> list[tuple[int, int]]:
    """Return file-offset byte spans covering 100% of an FTQ2 matrix OUTSIDE `[srow_off, srow_off + 4*n_rows)`."""
    spans: list[tuple[int, int]] = [(int(blob_off), int(srow_off))]
    after_sr = int(srow_off) + int(n_rows) * 4
    if after_sr < int(blob_len):
        spans.append((int(blob_off) + after_sr, int(blob_len) - after_sr))
    return spans


def apply_recalib_deltas_to_q4rm_0b(
    in_q4rm: Path,
    out_q4rm: Path,
    deltas: Mapping[str, np.ndarray],
    *,
    param_groups: Sequence[str] | None = None,
    verify_bitexact: bool = True,
    allow_unmatched: bool = False,
    max_q4rm_bytes: int = 0,
) -> dict[str, Any]:
    """Stream-patch recalibrated router / HC / 1D-norm / `FTQ2` FP32 `s_row` into `.q4rm` (`< 64 MB` RAM!).

    Features & Guarantees:
      - **Constant bounded RAM (`< 64 MB` even on `12.17 GB` V7 `.q4rm`):** stream-copies & stream-verifies
        in 8 MiB chunks; NEVER buffers the whole `.q4rm` file in RAM!
      - **Gemma `(1+w)` parity with `pack_v7_fitq2_q4rm.py`:** automatically folds `+1.0` into all 10
        Gemma norm TIDs (`{3, 10, 13, 43, 44, 48, 49, 62, 63, 65}`) when `Q4_MODEL_FLAG_NORM_PLUS_ONE == 0`
        and `Q4_TFLAG_NORM_PLUS_ONE == 0`, while keeping `Q4_TID_SSM_NORM` (`25`, `linear_attn.norm`) direct!
      - **Full FITQ 2.0 `s_row` coverage:** patches routed expert `s_row` (separate `gate`/`up`/`down` AND
        canonical fused `gate_up` / `gate_up_proj` split `[0:N/2]`/`[N/2:N]`) AND dense trunk / `lm_head`
        `FTQ2` `.s_row` (incl. fused `index_qk_proj`).
      - **Variable-length `P12B` router support:** if a recalibrated `P12B` router changes byte length
        (due to `nnz_esc` delta), repacks the dense segment in-place when it fits within existing `dense_bytes`
        (`+0 B` container delta!) or cleanly stream-repacks subsequent segments (preserving `2 MiB` expert
        alignment and enforcing `max_q4rm_bytes`).
      - **Fail-closed validation:** rejects non-whitelisted keys, duplicate target collisions, unmatched keys
        (unless `allow_unmatched=True`), NaN/Inf/F16-overflow/BF16-overflow, subnormal/zero `s_row`, and
        rank/shape mismatches (including transposed matrices).
      - **100% Frozen Bit-Identity:** verifies streaming SHA-256 of EVERY frozen `FTQ2` trellis `tiles` stream,
        `in_signs`, `out_signs`, `lm_head`, `embd`, and untouched dense tensor!
    """
    in_q4rm = Path(in_q4rm)
    out_q4rm = Path(out_q4rm)
    if in_q4rm.resolve() == out_q4rm.resolve():
        raise ValueError("out_q4rm must differ from in_q4rm")

    for k in deltas:
        if not is_recalibratable_param_name(k, param_groups=param_groups):
            raise ValueError(f"Refusing to patch non-whitelisted / quantized parameter: {k!r}")

    dense_fp_targets: dict[tuple[int, int], tuple[str, np.ndarray]] = {}
    dense_srow_targets: dict[tuple[int, int], tuple[str, np.ndarray]] = {}
    dense_idx_qk_targets: dict[int, tuple[str, np.ndarray]] = {}
    exp_srow_targets: dict[tuple[int, int, str], tuple[str, np.ndarray]] = {}
    exp_gate_up_targets: dict[tuple[int, int], tuple[str, np.ndarray]] = {}
    unmatched_keys: list[str] = []

    def _put_unique(d: dict[Any, Any], key_t: Any, val: Any, kind_lbl: str) -> None:
        if key_t in d:
            prev_name = d[key_t][0]
            raise ValueError(
                f"Duplicate .q4rm {kind_lbl} target collision on {key_t}: {prev_name!r} vs {val[0]!r}"
            )
        d[key_t] = val

    for k, v in deltas.items():
        res = _resolve_q4rm_delta_key(k)
        if res is None:
            if not allow_unmatched:
                raise ValueError(f"Delta key {k!r} cannot be mapped to any .q4rm target (pass allow_unmatched=True to skip)")
            unmatched_keys.append(k)
            continue
        kind, key_t = res
        if kind == "dense_fp":
            _put_unique(dense_fp_targets, key_t, (k, np.asarray(v)), "dense_fp")
        elif kind == "dense_ftq2_srow":
            _put_unique(dense_srow_targets, key_t, (k, validate_srow_f32_normal(v, label=k)), "dense_ftq2_srow")
        elif kind == "dense_ftq2_index_qk_srow":
            _put_unique(dense_idx_qk_targets, key_t, (k, validate_srow_f32_normal(v, label=k)), "dense_ftq2_index_qk_srow")
        elif kind == "expert_ftq2_srow":
            _put_unique(exp_srow_targets, key_t, (k, validate_srow_f32_normal(v, label=k)), "expert_ftq2_srow")
        elif kind == "expert_ftq2_gate_up_srow":
            _put_unique(exp_gate_up_targets, key_t, (k, validate_srow_f32_normal(v, label=k)), "expert_ftq2_gate_up_srow")

    in_size = in_q4rm.stat().st_size
    with in_q4rm.open("rb") as fi:
        in_hdr = bytearray(fi.read(Q4_HEADER_BYTES))
        if len(in_hdr) != Q4_HEADER_BYTES:
            raise ValueError(f"Truncated Q4RM header ({len(in_hdr)} B < {Q4_HEADER_BYTES} B)")
        magic, ver, hbytes, mflags, tot_b, _crc, _def_lm = struct.unpack_from("<4IQII", in_hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise ValueError(f"Invalid Q4RM header: magic={hex(magic)} ver={hex(ver)}")
        if tot_b != in_size:
            raise ValueError(f"Q4RM header total_file_bytes={tot_b} != stat={in_size}")
        n_layers, _n_mtp, _hid, _voc, n_experts, _ = struct.unpack_from("<6I", in_hdr, 32)
        segs = list(struct.unpack_from("<16Q", in_hdr, 192))
        (
            it_off, it_cnt, ie_off, ie_cnt, imj_off, imj_b,
            id_off, id_b, ilm_off, ilm_b, iem_off, iem_b,
            iex_off, iex_b, imt_off, imt_b,
        ) = segs

        fi.seek(it_off)
        old_traw = fi.read(it_cnt * 128)
        fi.seek(ie_off)
        old_eraw = fi.read(ie_cnt * 128)

        old_tds: list[list[Any]] = [list(struct.unpack_from(_TDESC_FMT, old_traw, i * 128)) for i in range(it_cnt)]
        old_eds: list[list[Any]] = [list(struct.unpack_from(_EDESC_FMT, old_eraw, i * 128)) for i in range(ie_cnt)]

        # Index tensor descriptors by `(layer_id, tid)` and check uniqueness
        td_by_key: dict[tuple[int, int], int] = {}
        for i, td in enumerate(old_tds):
            kt = (int(td[23]), int(td[22]))
            td_by_key[kt] = i

        # Expand fused `index_qk_proj.s_row` into `(lid, Q4_TID_INDEXER_Q_PROJ)` + `(lid, Q4_TID_INDEXER_K_PROJ)`
        for lid, (pname, sr_all) in sorted(dense_idx_qk_targets.items()):
            n_out = int(sr_all.size)
            q_rows = 512 if n_out == 640 else (n_out * 4) // 5
            if q_rows <= 0 or q_rows >= n_out:
                raise ValueError(f"Cannot split fused index_qk_proj s_row {pname!r} of length {n_out}")
            _put_unique(dense_srow_targets, (lid, Q4_TID_INDEXER_Q_PROJ), (f"{pname}[idx_q]", sr_all[:q_rows]), "dense_ftq2_srow")
            _put_unique(dense_srow_targets, (lid, Q4_TID_INDEXER_K_PROJ), (f"{pname}[idx_k]", sr_all[q_rows:]), "dense_ftq2_srow")

        # Expand canonical FITQ 2.0 fused `gate_up.s_row` into `(lid, eid, "gate")` + `(lid, eid, "up")`
        for (lid, eid), (pname, sr_gu) in sorted(exp_gate_up_targets.items()):
            if (sr_gu.size % 2) != 0:
                raise ValueError(f"Fused gate_up s_row {pname!r} length {sr_gu.size} must be even")
            half = sr_gu.size // 2
            _put_unique(exp_srow_targets, (lid, eid, "gate"), (f"{pname}[gate]", sr_gu[:half]), "expert_ftq2_srow")
            _put_unique(exp_srow_targets, (lid, eid, "up"), (f"{pname}[up]", sr_gu[half:]), "expert_ftq2_srow")

        # Fail closed on colliding dense_fp vs dense_ftq2_srow targeting same descriptor
        overlap_dense = set(dense_fp_targets.keys()) & set(dense_srow_targets.keys())
        if overlap_dense:
            raise ValueError(f"Conflicting dense_fp & dense_ftq2_srow targets on {sorted(overlap_dense)}")

        # Validate every target exists in the `.q4rm` container (fail-closed unless allow_unmatched=True)
        resolved_dense_fp: dict[int, tuple[str, bytes, dict[str, Any], bool]] = {}
        gemma_norms_folded: list[str] = []
        any_dense_size_changed = False

        for key_t, (pname, raw_arr) in sorted(dense_fp_targets.items()):
            if key_t not in td_by_key:
                if not allow_unmatched:
                    raise ValueError(f"Target dense tensor {pname!r} (lid={key_t[0]}, tid={key_t[1]}) not found in {in_q4rm.name}")
                unmatched_keys.append(pname)
                continue
            ti = td_by_key[key_t]
            td = old_tds[ti]
            fo_t, bs_t, tflags, tid, qt, lm = int(td[0]), int(td[1]), int(td[18]), int(td[22]), int(td[24]), int(td[26])
            arr_f32 = _validate_dense_fp_shape(raw_arr, td, label=pname)

            # Gemma (1+w) pre-folding parity with `pack_v7_fitq2_q4rm.py`!
            folded = (
                tid in GEMMA_NORM_TIDS
                and (mflags & Q4_MODEL_FLAG_NORM_PLUS_ONE) == 0
                and (tflags & Q4_TFLAG_NORM_PLUS_ONE) == 0
            )
            if folded:
                arr_enc = arr_f32 + np.float32(1.0)
                if not np.all(np.isfinite(arr_enc)):
                    raise ValueError(f"Non-finite value after Gemma (1+w) fold for {pname!r}")
                gemma_norms_folded.append(pname)
            else:
                arr_enc = arr_f32

            fi.seek(fo_t)
            orig_blob = fi.read(bs_t)
            new_blob, info = _encode_fp_blob(arr_enc, qt, lm, orig_blob, label=pname)
            if len(new_blob) != bs_t:
                if not (qt == Q4_QT_HVX_P12_BF16 and lm == Q4_LAYOUT_HVX_P12):
                    raise ValueError(
                        f"Unexpected encoded byte size delta for fixed-width tensor {pname!r}: {len(new_blob)} != {bs_t}"
                    )
                any_dense_size_changed = True
            resolved_dense_fp[ti] = (pname, new_blob, info, folded)

        resolved_dense_srow: dict[int, tuple[str, np.ndarray, int, int]] = {}
        for key_t, (pname, sr_f32) in sorted(dense_srow_targets.items()):
            if key_t not in td_by_key:
                if not allow_unmatched:
                    raise ValueError(f"Target dense FTQ2 tensor {pname!r} (lid={key_t[0]}, tid={key_t[1]}) not found in {in_q4rm.name}")
                unmatched_keys.append(pname)
                continue
            ti = td_by_key[key_t]
            td = old_tds[ti]
            if int(td[26]) != Q4_LAYOUT_HVX_FITQ2_32:
                raise ValueError(f"Dense tensor {pname!r} (lid={key_t[0]}, tid={key_t[1]}) is not FITQ 2.0 (layout_mode={td[26]})")
            n_rows, srow_off = _read_ftq2_srow_meta(fi, int(td[0]), int(td[1]), pname)
            if sr_f32.size != n_rows:
                raise ValueError(f"Dense FTQ2 s_row len {sr_f32.size} != n_rows {n_rows} for {pname!r}")
            resolved_dense_srow[ti] = (pname, sr_f32, n_rows, srow_off)

        resolved_exp_srow: list[tuple[int, str, str, np.ndarray, int, int, int]] = []
        for (lid, eid, proj), (pname, sr_f32) in sorted(exp_srow_targets.items()):
            if lid < 0 or lid >= n_layers or eid < 0 or eid >= n_experts:
                raise ValueError(f"Expert target L{lid}.E{eid} ({pname!r}) out of range ({n_layers}x{n_experts})")
            slot = lid * n_experts + eid
            if slot >= ie_cnt:
                raise ValueError(f"Expert slot L{lid}.E{eid} out of range (e_cnt={ie_cnt})")
            ed = old_eds[slot]
            if int(ed[28]) != Q4_LAYOUT_HVX_FITQ2_32:
                raise ValueError(f"Expert L{lid}.E{eid} is not FITQ 2.0 (layout_mode={ed[28]})")
            sub_off, sub_len = (
                (int(ed[3]), int(ed[4])) if proj == "gate" else
                (int(ed[5]), int(ed[6])) if proj == "up" else
                (int(ed[7]), int(ed[8]))
            )
            n_rows, srow_off = _read_ftq2_srow_meta(fi, int(ed[0]) + sub_off, sub_len, f"L{lid}.E{eid}.{proj}")
            if sr_f32.size != n_rows:
                raise ValueError(f"Expert FTQ2 s_row len {sr_f32.size} != n_rows {n_rows} for {pname!r}")
            resolved_exp_srow.append((slot, proj, pname, sr_f32, sub_off, n_rows, srow_off))

        # Pre-hash ALL frozen spans streaming in 8 MiB chunks (< 16 MB RAM!) BEFORE patching!
        frozen_before: dict[str, str] = {}
        exp_ftq2_meta: dict[tuple[int, str], tuple[int, int]] = {}
        if verify_bitexact:
            for ei in range(min(n_layers * n_experts, ie_cnt)):
                ed = old_eds[ei]
                fo_e = int(ed[0])
                if int(ed[28]) == Q4_LAYOUT_HVX_FITQ2_32:
                    for sub_name, soff, sbytes in (("gate", int(ed[3]), int(ed[4])), ("up", int(ed[5]), int(ed[6])), ("down", int(ed[7]), int(ed[8]))):
                        nr_e, sr_o = _read_ftq2_srow_meta(fi, fo_e + soff, sbytes, f"E{ei}.{sub_name}")
                        exp_ftq2_meta[(ei, sub_name)] = (nr_e, sr_o)
                        spans = _ftq2_frozen_spans(fo_e + soff, sbytes, nr_e, sr_o)
                        frozen_before[f"E{ei}.{sub_name}"] = _stream_sha256_spans(fi, spans)
                else:
                    frozen_before[f"E{ei}.full"] = _stream_sha256_spans(fi, [(fo_e, int(ed[1]))])

            for i, td in enumerate(old_tds):
                if i in resolved_dense_fp:
                    continue
                if i in resolved_dense_srow:
                    _pn, _sr, nr_d, sr_od = resolved_dense_srow[i]
                    spans = _ftq2_frozen_spans(int(td[0]), int(td[1]), nr_d, sr_od)
                    frozen_before[f"T{i}.srow_frozen"] = _stream_sha256_spans(fi, spans)
                else:
                    frozen_before[f"T{i}.tid{td[22]}.L{td[23]}"] = _stream_sha256_spans(fi, [(int(td[0]), int(td[1]))])

        # Partition descriptors by segment in case variable-length P12B requires dense/full stream-repack
        dense_idxs: list[int] = []
        lm_idxs: list[int] = []
        emb_idxs: list[int] = []
        mtp_idxs: list[int] = []
        for i, td in enumerate(old_tds):
            fo_i = int(td[0])
            if id_b > 0 and id_off <= fo_i < id_off + id_b:
                dense_idxs.append(i)
            elif ilm_b > 0 and ilm_off <= fo_i < ilm_off + ilm_b:
                lm_idxs.append(i)
            elif iem_b > 0 and iem_off <= fo_i < iem_off + iem_b:
                emb_idxs.append(i)
            elif imt_b > 0 and imt_off <= fo_i < imt_off + imt_b:
                mtp_idxs.append(i)

        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_q4rm.with_suffix(out_q4rm.suffix + ".tmp")
        new_tds = [list(td) for td in old_tds]
        new_eds = [list(ed) for ed in old_eds]
        new_segs = list(segs)
        out_size = in_size
        repack_mode = "in_place_stream"

        try:
            if not any_dense_size_changed:
                # FAST PATH: stream-copy whole file in 8 MiB chunks, then seek-patch fixed-size dense_fp blobs!
                _stream_copy_file_with_sha256(in_q4rm, tmp)
                with tmp.open("r+b") as fo:
                    for ti, (pname, new_blob, info, _folded) in sorted(resolved_dense_fp.items()):
                        td = new_tds[ti]
                        fo.seek(int(td[0]))
                        fo.write(new_blob)
                        for pk in range(6):
                            td[6 + pk] = int(info["plane_off"][pk])
                            td[12 + pk] = int(info["plane_size"][pk])
                        td[20] = _crc32_u32(new_blob)
                        fo.seek(it_off + ti * 128)
                        fo.write(struct.pack(_TDESC_FMT, *td))
            else:
                # VARIABLE-LENGTH P12B PATH: compute new dense layout!
                for ti in resolved_dense_fp:
                    if ti not in dense_idxs:
                        raise ValueError(
                            f"Variable-length P12B tensor idx={ti} ({resolved_dense_fp[ti][0]!r}) outside dense segment"
                        )
                cur_d = id_off
                dense_plan_offs: dict[int, int] = {}
                for i in dense_idxs:
                    td = old_tds[i]
                    align_req = Q4_ALIGN_PAGE if (int(td[18]) & Q4_TFLAG_PAGE_ALIGNED) else Q4_ALIGN_HVX
                    cur_d = _align_up(cur_d, align_req)
                    dense_plan_offs[i] = cur_d
                    if i in resolved_dense_fp:
                        cur_d += len(resolved_dense_fp[i][1])
                    else:
                        cur_d += int(td[1])
                dense_fits_in_place = (cur_d <= id_off + id_b) and all(
                    (int(old_tds[j][0]) < id_off or int(old_tds[j][0]) >= id_off + id_b)
                    for j in range(it_cnt)
                    if j not in dense_idxs
                )

                if dense_fits_in_place:
                    # Sub-case 2a: P12B shrank or fit inside existing dense_bytes -> +0 B total container delta!
                    repack_mode = "dense_in_place_repack"
                    _stream_copy_file_with_sha256(in_q4rm, tmp)
                    with tmp.open("r+b") as fo:
                        fo.seek(id_off)
                        cur_pos = id_off
                        for i in dense_idxs:
                            tgt_off = dense_plan_offs[i]
                            if tgt_off > cur_pos:
                                fo.write(b"\x00" * (tgt_off - cur_pos))
                                cur_pos = tgt_off
                            td = new_tds[i]
                            old_fo = int(old_tds[i][0])
                            td[0] = cur_pos
                            if i in resolved_dense_fp:
                                _pn, nb, info, _fl = resolved_dense_fp[i]
                                fo.write(nb)
                                td[1] = len(nb)
                                for pk in range(6):
                                    td[6 + pk] = int(info["plane_off"][pk])
                                    td[12 + pk] = int(info["plane_size"][pk])
                                td[20] = _crc32_u32(nb)
                                cur_pos += len(nb)
                            else:
                                _stream_copy_range(fi, fo, old_fo, int(td[1]))
                                cur_pos += int(td[1])
                        if cur_pos < id_off + id_b:
                            rem_z = (id_off + id_b) - cur_pos
                            while rem_z > 0:
                                nz = min(rem_z, _STREAM_CHUNK)
                                fo.write(b"\x00" * nz)
                                rem_z -= nz
                        for i in dense_idxs:
                            fo.seek(it_off + i * 128)
                            fo.write(struct.pack(_TDESC_FMT, *new_tds[i]))
                else:
                    # Sub-case 2b: P12B grew past existing dense_bytes -> full streaming repack (< 64 MB RAM)!
                    if len(dense_idxs) + len(lm_idxs) + len(emb_idxs) + len(mtp_idxs) != it_cnt:
                        raise ValueError("Cannot full-stream repack .q4rm: tensor descriptor outside known segments")
                    repack_mode = "full_stream_repack"
                    fi.seek(imj_off)
                    meta_bytes = fi.read(imj_b) if imj_b > 0 else b""

                    ot_off = _align_up(Q4_HEADER_BYTES, Q4_ALIGN_PAGE)
                    oe_off = _align_up(ot_off + it_cnt * 128, Q4_ALIGN_PAGE)
                    omj_off = _align_up(oe_off + ie_cnt * 128, Q4_ALIGN_PAGE)
                    od_off = _align_up(omj_off + len(meta_bytes), Q4_ALIGN_PAGE)

                    cur = od_off
                    for i in dense_idxs:
                        td = new_tds[i]
                        align_req = Q4_ALIGN_PAGE if (int(td[18]) & Q4_TFLAG_PAGE_ALIGNED) else Q4_ALIGN_HVX
                        cur = _align_up(cur, align_req)
                        td[0] = cur
                        if i in resolved_dense_fp:
                            _pn, nb, info, _fl = resolved_dense_fp[i]
                            td[1] = len(nb)
                            for pk in range(6):
                                td[6 + pk] = int(info["plane_off"][pk])
                                td[12 + pk] = int(info["plane_size"][pk])
                            td[20] = _crc32_u32(nb)
                            cur += len(nb)
                        else:
                            cur += int(td[1])
                    od_b = _align_up(cur - od_off, Q4_ALIGN_PAGE) if dense_idxs else 0

                    cur_seg = _align_up(od_off + od_b, Q4_ALIGN_PAGE)
                    olm_off = cur_seg if ilm_b > 0 else 0
                    olm_b = ilm_b
                    if ilm_b > 0:
                        delta_lm = olm_off - ilm_off
                        for i in lm_idxs:
                            new_tds[i][0] += delta_lm
                        cur_seg = _align_up(olm_off + olm_b, Q4_ALIGN_PAGE)

                    oem_off = cur_seg if iem_b > 0 else 0
                    oem_b = iem_b
                    if iem_b > 0:
                        delta_em = oem_off - iem_off
                        for i in emb_idxs:
                            new_tds[i][0] += delta_em
                        cur_seg = _align_up(oem_off + oem_b, Q4_ALIGN_PAGE)

                    # Preserve 2 MiB expert alignment if input was 2 MiB-aligned!
                    exp_align = PAGE_2M if (iex_b > 0 and (iex_off % PAGE_2M) == 0) else Q4_ALIGN_PAGE
                    oex_off = _align_up(cur_seg, exp_align) if iex_b > 0 else 0
                    oex_b = iex_b
                    if iex_b > 0:
                        delta_ex = oex_off - iex_off
                        for ei in range(min(n_layers * n_experts, ie_cnt)):
                            new_eds[ei][0] += delta_ex
                        cur_seg = _align_up(oex_off + oex_b, Q4_ALIGN_PAGE)

                    omt_off = cur_seg if imt_b > 0 else 0
                    omt_b = imt_b
                    if imt_b > 0:
                        delta_mt = omt_off - imt_off
                        for i in mtp_idxs:
                            new_tds[i][0] += delta_mt
                        for ei in range(n_layers * n_experts, ie_cnt):
                            new_eds[ei][0] += delta_mt
                        cur_seg = _align_up(omt_off + omt_b, Q4_ALIGN_PAGE)

                    out_size = cur_seg
                    if max_q4rm_bytes > 0 and out_size > max_q4rm_bytes:
                        raise ValueError(
                            f"Repacked .q4rm ({out_size:,} B) exceeds max_q4rm_bytes ({max_q4rm_bytes:,} B)"
                        )
                    new_segs = [
                        ot_off, it_cnt, oe_off, ie_cnt, omj_off, len(meta_bytes),
                        od_off, od_b, olm_off, olm_b, oem_off, oem_b,
                        oex_off, oex_b, omt_off, omt_b,
                    ]
                    out_hdr = bytearray(in_hdr)
                    struct.pack_into("<Q", out_hdr, 16, out_size)
                    struct.pack_into("<16Q", out_hdr, 192, *new_segs)
                    _recompute_rm_header_crc32(out_hdr)

                    with tmp.open("wb") as fo:
                        fo.write(out_hdr)

                        def _pad_to(tgt: int) -> None:
                            here = fo.tell()
                            if tgt < here:
                                raise AssertionError(f"Output cursor {here} passed target {tgt}")
                            rem = tgt - here
                            while rem > 0:
                                nz = min(rem, _STREAM_CHUNK)
                                fo.write(b"\x00" * nz)
                                rem -= nz

                        _pad_to(ot_off)
                        for td in new_tds:
                            fo.write(struct.pack(_TDESC_FMT, *td))
                        _pad_to(oe_off)
                        for ed in new_eds:
                            fo.write(struct.pack(_EDESC_FMT, *ed))
                        _pad_to(omj_off)
                        if meta_bytes:
                            fo.write(meta_bytes)
                        _pad_to(od_off)
                        for i in dense_idxs:
                            _pad_to(int(new_tds[i][0]))
                            if i in resolved_dense_fp:
                                fo.write(resolved_dense_fp[i][1])
                            else:
                                _stream_copy_range(fi, fo, int(old_tds[i][0]), int(old_tds[i][1]))
                        if olm_b > 0:
                            _pad_to(olm_off)
                            _stream_copy_range(fi, fo, ilm_off, ilm_b)
                        if oem_b > 0:
                            _pad_to(oem_off)
                            _stream_copy_range(fi, fo, iem_off, iem_b)
                        if oex_b > 0:
                            _pad_to(oex_off)
                            _stream_copy_range(fi, fo, iex_off, iex_b)
                        if omt_b > 0:
                            _pad_to(omt_off)
                            _stream_copy_range(fi, fo, imt_off, imt_b)
                        _pad_to(out_size)

            # Uniform Phase B: seek-patch dense FTQ2 s_row + expert FTQ2 s_row + streaming CRC32s + header CRC32!
            ot_off_cur, oe_off_cur = int(new_segs[0]), int(new_segs[2])
            dense_srow_patched: list[str] = []
            exp_srow_patched: list[str] = []
            touched_experts: set[int] = set()

            with tmp.open("r+b") as fo:
                for ti, (pname, sr_f32, _nr, srow_off) in sorted(resolved_dense_srow.items()):
                    td = new_tds[ti]
                    abs_sr = int(td[0]) + srow_off
                    fo.seek(abs_sr)
                    fo.write(sr_f32.astype("<f4", copy=False).tobytes())
                    td[20] = _stream_crc32_range(fo, int(td[0]), int(td[1]))
                    fo.seek(ot_off_cur + ti * 128)
                    fo.write(struct.pack(_TDESC_FMT, *td))
                    dense_srow_patched.append(pname)

                for slot, _proj, pname, sr_f32, sub_off, _nr, srow_off in resolved_exp_srow:
                    ed = new_eds[slot]
                    abs_sr = int(ed[0]) + sub_off + srow_off
                    fo.seek(abs_sr)
                    fo.write(sr_f32.astype("<f4", copy=False).tobytes())
                    touched_experts.add(slot)
                    exp_srow_patched.append(pname)

                for slot in sorted(touched_experts):
                    ed = new_eds[slot]
                    ed[34] = _stream_crc32_range(fo, int(ed[0]), int(ed[1]))
                    fo.seek(oe_off_cur + slot * 128)
                    fo.write(struct.pack(_EDESC_FMT, *ed))

                fo.seek(0)
                hdr_buf = bytearray(fo.read(Q4_HEADER_BYTES))
                hdr_crc = _recompute_rm_header_crc32(hdr_buf)
                fo.seek(0)
                fo.write(hdr_buf)

            # Mandatory streaming bit-exact frozen verification!
            if verify_bitexact:
                with tmp.open("rb") as fv:
                    for ei in range(min(n_layers * n_experts, ie_cnt)):
                        ed = new_eds[ei]
                        fo_e = int(ed[0])
                        if int(ed[28]) == Q4_LAYOUT_HVX_FITQ2_32:
                            for sub_name, soff, sbytes in (("gate", int(ed[3]), int(ed[4])), ("up", int(ed[5]), int(ed[6])), ("down", int(ed[7]), int(ed[8]))):
                                nr_e, sr_o = exp_ftq2_meta[(ei, sub_name)]
                                got = _stream_sha256_spans(fv, _ftq2_frozen_spans(fo_e + soff, sbytes, nr_e, sr_o))
                                if got != frozen_before[f"E{ei}.{sub_name}"]:
                                    raise AssertionError(f"Frozen FTQ2 trellis/signs mutated in E{ei}.{sub_name}!")
                        else:
                            got = _stream_sha256_spans(fv, [(fo_e, int(ed[1]))])
                            if got != frozen_before[f"E{ei}.full"]:
                                raise AssertionError(f"Untouched expert {ei} mutated during +0 B patch!")
                    for i, td in enumerate(new_tds):
                        if i in resolved_dense_fp:
                            continue
                        if i in resolved_dense_srow:
                            _pn, _sr, nr_d, sr_od = resolved_dense_srow[i]
                            got = _stream_sha256_spans(fv, _ftq2_frozen_spans(int(td[0]), int(td[1]), nr_d, sr_od))
                            if got != frozen_before[f"T{i}.srow_frozen"]:
                                raise AssertionError(f"Frozen FTQ2 tiles/signs mutated in dense tensor {i}!")
                        else:
                            got = _stream_sha256_spans(fv, [(int(td[0]), int(td[1]))])
                            if got != frozen_before[f"T{i}.tid{td[22]}.L{td[23]}"]:
                                raise AssertionError(f"Untouched dense tensor {i} mutated during +0 B patch!")

            os.replace(tmp, out_q4rm)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    dense_patched = sorted(v[0] for v in resolved_dense_fp.values())
    all_srow_patched = sorted(exp_srow_patched + dense_srow_patched)
    return {
        "schema": "harmony_v7_q4rm_0b_patch_v2",
        "in_q4rm": str(in_q4rm.name),
        "out_q4rm": str(out_q4rm.name),
        "repack_mode": repack_mode,
        "in_bytes": in_size,
        "out_bytes": out_size,
        "extra_runtime_bytes": out_size - in_size,
        "dense_fp_patched": dense_patched,
        "gemma_norms_folded": sorted(gemma_norms_folded),
        "dense_ftq2_srow_patched": sorted(dense_srow_patched),
        "ftq2_srow_patched": all_srow_patched,
        "unmatched_keys": sorted(unmatched_keys),
        "frozen_tiles_bit_identical": True,
        "frozen_entries_checked": len(frozen_before),
        "header_crc32": f"0x{hdr_crc:08x}",
    }


def apply_recalib_deltas_to_fitq2_safetensors(
    in_dir: Path,
    out_dir: Path,
    deltas: Mapping[str, np.ndarray],
    *,
    param_groups: Sequence[str] | None = None,
    verify: bool = True,
    allow_unmatched: bool = False,
) -> dict[str, Any]:
    """Shard-by-shard `+0 B` patcher for FITQ 2.0 Container v2 sharded `safetensors` checkpoints.

    Preserves:
      - Exact multi-shard partitioning (untouched shards are stream-copied verbatim in 8 MiB chunks;
        modified shards are rewritten ONE shard at a time so peak RAM is bounded to 1 shard, not 12 GB!).
      - Full `config.json`, ALL `meta.source_files` (e.g. `tokenizer.json`, `heal_report.json`),
        `meta.names`, `meta.snapshot`, `meta.a8_block_size`, `meta.partial`, and optional metadata keys.
      - Exact `fitq_manifest.json` signature, `fitq_manifest.json.sha256`, and `model.safetensors.index.json`.
    """
    import fitq2_manifest_reader as f2r

    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    if in_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from in_dir")
    if (out_dir / "fitq_manifest.json").exists():
        raise ValueError(f"Refusing to overwrite existing FITQ 2.0 checkpoint in place: {out_dir}")

    for k in deltas:
        if not is_recalibratable_param_name(k, param_groups=param_groups):
            raise ValueError(f"Refusing to patch non-whitelisted FITQ 2.0 tensor: {k!r}")

    reader = f2r.Fitq2CheckpointReader(in_dir, verify_all_tensors=True, verify_shard_sha256=True)

    # Pre-validate & bind EVERY delta key to its exact `(tname, part_name)` BEFORE touching disk!
    exact_patches: dict[str, tuple[str, bytes]] = {}
    srow_patches: dict[str, tuple[str, bytes]] = {}
    unmatched_keys: list[str] = []

    for k, v in deltas.items():
        if k in reader.tensors and reader.tensors[k]["kind"] == "exact":
            rec = reader.tensors[k]
            shard = reader.shards[rec.get("shard", 0)]
            ent = shard.entries[rec["parts"]["data"]]
            arr = np.asarray(v)
            if tuple(arr.shape) != tuple(ent.shape):
                raise ValueError(f"Shape mismatch patching {k!r}: {arr.shape} != {ent.shape}")
            a32 = np.ascontiguousarray(arr, dtype="<f4")
            if not np.all(np.isfinite(a32)):
                raise ValueError(f"Non-finite value (NaN/Inf) patching exact tensor {k!r}")
            if ent.dtype == "F32":
                nb = a32.tobytes()
            elif ent.dtype == "F16":
                if a32.size > 0 and float(np.max(np.abs(a32))) > 65504.0:
                    raise ValueError(f"FP16 overflow (|x| > 65504) patching exact tensor {k!r}")
                a16 = a32.astype("<f2")
                if not np.all(np.isfinite(a16)):
                    raise ValueError(f"FP16 overflow (Inf/NaN) patching exact tensor {k!r}")
                nb = a16.tobytes()
            elif ent.dtype == "BF16":
                nb = _f32_to_bf16_u16_checked(a32, label=k).tobytes()
            else:
                raise ValueError(f"Unsupported exact dtype {ent.dtype!r} for {k!r}")
            exact_patches[k] = (k, nb)
        elif k.endswith(".s_row") and k[:-6] in reader.tensors and reader.tensors[k[:-6]]["kind"] in ("packed", "plain8"):
            tname = k[:-6]
            rec = reader.tensors[tname]
            shard = reader.shards[rec.get("shard", 0)]
            ent = shard.entries[rec["parts"]["s_row"]]
            sr_f32 = validate_srow_f32_normal(v, label=k)
            if tuple(sr_f32.shape) != tuple(ent.shape):
                raise ValueError(f"s_row shape mismatch for {k!r}: {sr_f32.shape} != {ent.shape}")
            srow_patches[tname] = (k, sr_f32.astype("<f4", copy=False).tobytes())
        else:
            if not allow_unmatched:
                raise ValueError(
                    f"Delta key {k!r} did not match any exact tensor or packed/plain8 s_row in {in_dir} "
                    f"(pass allow_unmatched=True to skip)"
                )
            unmatched_keys.append(k)

    # Group tensors by original shard index (preserving exact shard assignment & shard filenames!)
    n_shards = len(reader.shards)
    tensors_by_shard: list[list[str]] = [[] for _ in range(n_shards)]
    for tname in sorted(reader.tensors.keys()):
        si = int(reader.tensors[tname].get("shard", 0))
        tensors_by_shard[si].append(tname)

    modified_shards: set[int] = set()
    for tname in set(exact_patches.keys()) | set(srow_patches.keys()):
        modified_shards.add(int(reader.tensors[tname].get("shard", 0)))

    snapshot = str(reader.meta["snapshot"])
    old_shards_meta = reader.meta["shards"]
    old_tensor_sha256 = reader.meta["tensor_sha256"]

    out_dir.mkdir(parents=True, exist_ok=True)
    new_shards_meta: list[dict[str, Any]] = []
    new_manifest_tensors: dict[str, dict[str, Any]] = {}
    new_tensor_sha256: dict[str, str] = {}
    new_weight_map: dict[str, str] = {}
    frozen_before: dict[str, str] = {}
    untouched_shard_shas: dict[str, str] = {}

    for si in range(n_shards):
        old_sm = old_shards_meta[si]
        shard_file = str(old_sm["file"])
        shard_tnames = tensors_by_shard[si]

        if si not in modified_shards:
            # UNTOUCHED SHARD: stream-copy verbatim in 8 MiB chunks (zero tensor buffering!)
            copied_b, copied_sha = _stream_copy_file_with_sha256(in_dir / shard_file, out_dir / shard_file)
            if copied_b != int(old_sm["bytes"]) or copied_sha != str(old_sm["sha256"]):
                raise AssertionError(f"Untouched shard {shard_file!r} copy integrity mismatch!")
            new_shards_meta.append({
                "bytes": copied_b,
                "data_offset": int(old_sm["data_offset"]),
                "file": shard_file,
                "sha256": copied_sha,
            })
            untouched_shard_shas[shard_file] = copied_sha
            for tname in shard_tnames:
                rec_copy = dict(reader.tensors[tname])
                rec_copy["parts"] = dict(rec_copy["parts"])
                new_manifest_tensors[tname] = rec_copy
                new_tensor_sha256[tname] = str(old_tensor_sha256[tname])
                for st_key in rec_copy["parts"].values():
                    new_weight_map[st_key] = shard_file
        else:
            # MODIFIED SHARD: load & rewrite ONLY shard `si` (peak RAM = 1 shard!)
            shard_obj = reader.shards[si]
            st_items: list[tuple[str, str, tuple[int, ...], bytes]] = []
            for tname in shard_tnames:
                rec_copy = dict(reader.tensors[tname])
                rec_copy["parts"] = dict(rec_copy["parts"])
                h_t = hashlib.sha256()
                for part_name in sorted(rec_copy["parts"].keys()):
                    st_key = rec_copy["parts"][part_name]
                    ent = shard_obj.entries[st_key]
                    if part_name == "data" and tname in exact_patches:
                        blob = exact_patches[tname][1]
                    elif part_name == "s_row" and tname in srow_patches:
                        blob = srow_patches[tname][1]
                    else:
                        blob = shard_obj.read_bytes(st_key)
                        frozen_before[f"{tname}:{part_name}"] = hashlib.sha256(blob).hexdigest()
                    h_t.update(blob)
                    st_items.append((st_key, ent.dtype, tuple(ent.shape), blob))
                    new_weight_map[st_key] = shard_file
                new_manifest_tensors[tname] = rec_copy
                new_tensor_sha256[tname] = h_t.hexdigest()

            s_bytes, s_doff, s_sha = f2r._write_safetensors_shard_v2(
                out_dir / shard_file, st_items, snapshot=snapshot
            )
            del st_items
            new_shards_meta.append({
                "bytes": s_bytes,
                "data_offset": s_doff,
                "file": shard_file,
                "sha256": s_sha,
            })

    # Write model.safetensors.index.json when multi-shard or originally present
    if n_shards > 1 or (in_dir / "model.safetensors.index.json").is_file():
        index_obj = {
            "metadata": {"total_size": sum(int(s["bytes"]) for s in new_shards_meta)},
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(index_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )

    # Preserve ALL meta.source_files (including full config.json, tokenizer.json, heal_report.json, etc.) verbatim!
    old_sf = reader.meta.get("source_files")
    new_sf_meta: dict[str, dict[str, Any]] | None = {} if old_sf is not None else None
    copied_aux: set[str] = set()
    if isinstance(old_sf, dict):
        for fname, fdesc in sorted(old_sf.items()):
            cb, csha = _stream_copy_file_with_sha256(in_dir / fname, out_dir / fname)
            if cb != int(fdesc["bytes"]) or csha != str(fdesc["sha256"]):
                raise AssertionError(f"source_file {fname!r} copy integrity mismatch!")
            assert new_sf_meta is not None
            new_sf_meta[fname] = {"bytes": cb, "sha256": csha}
            copied_aux.add(fname)

    # Copy config.json and any extra auxiliary non-shard, non-manifest files (e.g. tokenizer_config.json) verbatim
    skip_exact = {"fitq_manifest.json", "fitq_manifest.json.sha256", "model.safetensors.index.json"}
    for item in sorted(in_dir.iterdir(), key=lambda p: p.name):
        if not item.is_file():
            continue
        nm = item.name
        if nm in copied_aux or nm in skip_exact or nm.endswith((".safetensors", ".safetensors.index.json", ".fitq", ".fitq.shard")):
            continue
        _stream_copy_file_with_sha256(item, out_dir / nm)
        copied_aux.add(nm)

    # Rebuild manifest preserving EVERY meta field (`names`, `snapshot`, `a8_block_size`, `partial`, etc.)!
    w_sha = f2r.logical_weights_sha256(new_tensor_sha256, new_manifest_tensors)
    new_meta: dict[str, Any] = dict(reader.meta)
    new_meta["names"] = dict(reader.meta["names"])
    new_meta["shards"] = new_shards_meta
    new_meta["tensor_sha256"] = new_tensor_sha256
    new_meta["weights_sha256"] = w_sha
    new_meta["signature"] = "0" * 64
    if new_sf_meta is not None:
        new_meta["source_files"] = new_sf_meta

    manifest_obj = {
        "format": reader.manifest["format"],
        "meta": new_meta,
        "tensors": new_manifest_tensors,
        "tile_order": reader.manifest["tile_order"],
        "version": reader.manifest["version"],
    }
    signed_bytes = f2r.serialize_signed_manifest(manifest_obj)
    (out_dir / "fitq_manifest.json").write_bytes(signed_bytes)
    m_sha = hashlib.sha256(signed_bytes).hexdigest()
    (out_dir / "fitq_manifest.json.sha256").write_text(
        f"{m_sha}  fitq_manifest.json\n", encoding="utf-8", newline="\n"
    )

    if verify:
        r_after = f2r.Fitq2CheckpointReader(out_dir, verify_all_tensors=True, verify_shard_sha256=True)
        for fk, exp_sha in frozen_before.items():
            tn, pn = fk.rsplit(":", 1)
            got_sha = hashlib.sha256(r_after.read_part_bytes(tn, pn)).hexdigest()
            if got_sha != exp_sha:
                raise AssertionError(f"Frozen FITQ 2.0 part {fk!r} mutated during +0 B recalibration!")
        for sm in r_after.meta["shards"]:
            sf = str(sm["file"])
            if sf in untouched_shard_shas and str(sm["sha256"]) != untouched_shard_shas[sf]:
                raise AssertionError(f"Untouched shard {sf!r} SHA-256 diverged after copy!")

    return {
        "schema": "harmony_v7_fitq2_safetensors_0b_patch_v2",
        "extra_runtime_bytes": 0,
        "shards_total": n_shards,
        "shards_modified": len(modified_shards),
        "shards_copied_verbatim": n_shards - len(modified_shards),
        "source_files_preserved": sorted(new_sf_meta.keys()) if new_sf_meta is not None else [],
        "patched_exact": sorted(v[0] for v in exact_patches.values()),
        "patched_srow": sorted(v[0] for v in srow_patches.values()),
        "unmatched_keys": sorted(unmatched_keys),
        "frozen_parts_verified": len(frozen_before),
        "frozen_weights_bit_identical": True,
        "weights_sha256": w_sha,
        "manifest_sha256": m_sha,
    }


# =============================================================================
# 4. Pure-NumPy Analytical-Gradient Recalibrators (V1 + V2 FITQ 2.0 Bilingual)
# =============================================================================

def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _moe_backprop_dh_n(
    d_out: np.ndarray,
    r_probs: np.ndarray,
    w_exp: np.ndarray,
) -> np.ndarray:
    """Exact MoE expert projection backprop for `exp_outs = einsum('td,eod->teo', h_n, w_exp)`."""
    return np.einsum("to,te,eod->td", d_out, r_probs, w_exp)


def _quant_dequant_w3(w: np.ndarray) -> np.ndarray:
    """Coarse symmetric 3-bit quantization to inject realistic MoE quantization noise."""
    amax = np.max(np.abs(w), axis=-1, keepdims=True)
    safe = np.where(amax > 1e-12, amax, 1.0)
    sc = np.where(amax > 1e-12, safe / 3.0, 0.0)
    inv = np.where(sc > 0.0, 1.0 / np.where(sc > 0.0, sc, 1.0), 0.0)
    return (np.clip(np.rint(w * inv), -3.0, 3.0) * sc).astype(np.float64)


def recalibrate_synthetic_moe_numpy(
    *,
    num_tokens: int = 64,
    hidden_dim: int = 32,
    num_experts: int = 8,
    vocab_size: int = 48,
    steps: int = 80,
    lr_max: float = 0.08,
    lr_min: float = 0.005,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
    l2_reg: float = 1e-4,
    out_deltas_path: Path | None = None,
    out_report_path: Path | None = None,
    seed: int = 20260417,
) -> dict[str, Any]:
    """V1-compatible deterministic pure-NumPy MoE router + shared-gate + 1D-norm KL recalibration."""
    rng = np.random.default_rng(seed)
    D, E, V, T = hidden_dim, num_experts, vocab_size, num_tokens

    x_in = rng.normal(0.0, 1.0, size=(T, D)).astype(np.float64)
    w_norm_t = rng.uniform(0.85, 1.15, size=(D,)).astype(np.float64)
    w_router_t = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float64)
    w_sgate_t = rng.normal(0.0, 0.30, size=(1, D)).astype(np.float64)
    w_experts_t = rng.normal(0.0, 0.28, size=(E, D, D)).astype(np.float64)
    w_shared_t = rng.normal(0.0, 0.25, size=(D, D)).astype(np.float64)
    w_lm_t = rng.normal(0.0, 0.35, size=(V, D)).astype(np.float64)

    tok_labels = [
        "<tool_call>" if (i % 6 == 0) else
        '"bounds"' if (i % 6 == 1) else
        "بسم" if (i % 6 == 2) else
        "plain_en"
        for i in range(T)
    ]
    w_tok = build_focal_token_weights(tok_labels, focal_weight=focal_weight).astype(np.float64)
    focal_mask = w_tok > 1.0

    def _forward(
        x: np.ndarray,
        w_norm: np.ndarray,
        w_router: np.ndarray,
        w_sgate: np.ndarray,
        w_exp: np.ndarray,
        w_sh: np.ndarray,
        w_lm: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        inv_rms = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        x_hat = x * inv_rms
        h_n = x_hat * w_norm[None, :]
        r_logits = h_n @ w_router.T
        r_probs = _softmax(r_logits)
        exp_outs = np.einsum("td,eod->teo", h_n, w_exp)
        moe_out = np.einsum("te,ted->td", r_probs, exp_outs)
        sg_raw = h_n @ w_sgate.T
        sg = _sigmoid(sg_raw)
        sh_out = h_n @ w_sh.T
        y = x + moe_out + sg * sh_out
        logits = y @ w_lm.T
        probs = _softmax(logits)
        return probs, {
            "x_hat": x_hat,
            "h_n": h_n,
            "r_probs": r_probs,
            "exp_outs": exp_outs,
            "sg": sg,
            "sh_out": sh_out,
            "probs": probs,
        }

    p_teacher, _ = _forward(x_in, w_norm_t, w_router_t, w_sgate_t, w_experts_t, w_shared_t, w_lm_t)
    log_p_teacher = np.log(np.clip(p_teacher, 1e-12, 1.0))

    w_experts_q = _quant_dequant_w3(w_experts_t)
    w_shared_q = _quant_dequant_w3(w_shared_t)
    w_lm_q = _quant_dequant_w3(w_lm_t)

    frozen_hashes_before = {
        "layers.0.mlp.experts.quant": hashlib.sha256(w_experts_q.tobytes()).hexdigest(),
        "layers.0.mlp.shared_expert.quant": hashlib.sha256(w_shared_q.tobytes()).hexdigest(),
        "lm_head.quant": hashlib.sha256(w_lm_q.tobytes()).hexdigest(),
    }

    w_norm_0, w_router_0, w_sgate_0 = w_norm_t.copy(), w_router_t.copy(), w_sgate_t.copy()
    w_norm, w_router, w_sgate = w_norm_0.copy(), w_router_0.copy(), w_sgate_0.copy()

    def _eval_kl(p_stu: np.ndarray) -> tuple[float, float, float]:
        log_p_s = np.log(np.clip(p_stu, 1e-12, 1.0))
        kl_tok = np.maximum(np.sum(p_teacher * (log_p_teacher - log_p_s), axis=-1), 0.0)
        w_kl = float(np.sum(kl_tok * w_tok) / np.sum(w_tok))
        unif_kl = float(np.mean(kl_tok))
        foc_kl = float(np.mean(kl_tok[focal_mask])) if np.any(focal_mask) else unif_kl
        return w_kl, unif_kl, foc_kl

    p0, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    kl_before_w, kl_before_unif, kl_before_focal = _eval_kl(p0)

    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    m_n, v_n = np.zeros_like(w_norm), np.zeros_like(w_norm)
    m_r, v_r = np.zeros_like(w_router), np.zeros_like(w_router)
    m_s, v_s = np.zeros_like(w_sgate), np.zeros_like(w_sgate)

    best_kl = kl_before_w
    best_params = (w_norm.copy(), w_router.copy(), w_sgate.copy())
    w_tok_norm = w_tok / np.sum(w_tok)

    for step in range(steps):
        p_stu, cache = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
        cur_kl, _, _ = _eval_kl(p_stu)
        if math.isfinite(cur_kl) and cur_kl < best_kl:
            best_kl = cur_kl
            best_params = (w_norm.copy(), w_router.copy(), w_sgate.copy())

        dlogits = w_tok_norm[:, None] * (p_stu - p_teacher)
        dy = dlogits @ w_lm_q

        sg = cache["sg"]
        sh_out = cache["sh_out"]
        dsg = np.sum(dy * sh_out, axis=-1, keepdims=True)
        dsg_raw = dsg * sg * (1.0 - sg)
        g_sgate = dsg_raw.T @ cache["h_n"] + 2.0 * l2_reg * (w_sgate - w_sgate_0)

        exp_outs = cache["exp_outs"]
        r_probs = cache["r_probs"]
        dr_probs = np.einsum("td,ted->te", dy, exp_outs)
        dot_rp = np.sum(dr_probs * r_probs, axis=-1, keepdims=True)
        dr_logits = r_probs * (dr_probs - dot_rp)
        g_router = dr_logits.T @ cache["h_n"] + 2.0 * l2_reg * (w_router - w_router_0)

        dh_n = (
            _moe_backprop_dh_n(dy, r_probs, w_experts_q)
            + dr_logits @ w_router
            + (dy * sg) @ w_shared_q
            + dsg_raw @ w_sgate
        )
        g_norm = np.sum(dh_n * cache["x_hat"], axis=0) + 2.0 * l2_reg * (w_norm - w_norm_0)

        lr = cosine_lr(step, steps, lr_max, lr_min)
        t_idx = step + 1
        for param, grad, m_buf, v_buf in (
            (w_norm, g_norm, m_n, v_n),
            (w_router, g_router, m_r, v_r),
            (w_sgate, g_sgate, m_s, v_s),
        ):
            m_buf[:] = beta1 * m_buf + (1.0 - beta1) * grad
            v_buf[:] = beta2 * v_buf + (1.0 - beta2) * (grad * grad)
            m_hat = m_buf / (1.0 - beta1 ** t_idx)
            v_hat = v_buf / (1.0 - beta2 ** t_idx)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps_a)

    p_fin, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    fin_kl, _, _ = _eval_kl(p_fin)
    if math.isfinite(fin_kl) and fin_kl < best_kl:
        best_params = (w_norm.copy(), w_router.copy(), w_sgate.copy())

    w_norm, w_router, w_sgate = best_params
    p_after, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    kl_after_w, kl_after_unif, kl_after_focal = _eval_kl(p_after)

    frozen_hashes_after = {
        "layers.0.mlp.experts.quant": hashlib.sha256(w_experts_q.tobytes()).hexdigest(),
        "layers.0.mlp.shared_expert.quant": hashlib.sha256(w_shared_q.tobytes()).hexdigest(),
        "lm_head.quant": hashlib.sha256(w_lm_q.tobytes()).hexdigest(),
    }
    if frozen_hashes_after != frozen_hashes_before:
        raise AssertionError("Frozen quantized weight mutated during +0 B recalibration!")

    deltas = {
        "model.language_model.layers.0.post_attention_layernorm.weight": w_norm.astype(np.float32),
        "model.language_model.layers.0.mlp.gate.weight": w_router.astype(np.float32),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": w_sgate.astype(np.float32),
    }
    for k in deltas:
        if not is_recalibratable_param_name(k):
            raise AssertionError(f"Delta key failed trainable whitelist: {k}")

    deltas_sha256 = None
    if out_deltas_path is not None:
        deltas_sha256 = _write_safetensors_f32(
            out_deltas_path,
            deltas,
            metadata={"schema": "harmony_v7_router_norm_deltas_v2", "extra_runtime_bytes": "0"},
        )

    report = {
        "schema": "harmony_v7_router_norm_recalib_v1",
        "mode": "synthetic_numpy_self_test",
        "extra_runtime_bytes": 0,
        "extra_tensor_count": 0,
        "frozen_weights_bit_identical": True,
        "focal_weight": focal_weight,
        "steps": steps,
        "trainable_param_keys": sorted(deltas.keys()),
        "trainable_param_count": int(sum(a.size for a in deltas.values())),
        "kl_before_weighted": round(kl_before_w, 8),
        "kl_after_weighted": round(kl_after_w, 8),
        "kl_before_uniform": round(kl_before_unif, 8),
        "kl_after_uniform": round(kl_after_unif, 8),
        "kl_before_focal_cua_ar": round(kl_before_focal, 8),
        "kl_after_focal_cua_ar": round(kl_after_focal, 8),
        "kl_delta_pct": round(100.0 * (kl_after_w - kl_before_w) / max(kl_before_w, 1e-12), 3),
        "focal_kl_delta_pct": round(100.0 * (kl_after_focal - kl_before_focal) / max(kl_before_focal, 1e-12), 3),
        "deltas_sha256": deltas_sha256,
        "frozen_hashes_before": frozen_hashes_before,
        "frozen_hashes_after": frozen_hashes_after,
    }
    if out_report_path is not None:
        _atomic_write_json(out_report_path, report)
    return report


def recalibrate_fitq2_bilingual_numpy(
    *,
    num_tokens_per_domain: int = 32,
    hidden_dim: int = 32,
    expert_codes: Sequence[str] = ("fq1p5", "fq3", "fq4", "fq1p5", "fq3", "fq4"),
    vocab_size: int = 48,
    steps: int = 90,
    lr_max: float = 0.06,
    lr_min: float = 0.004,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
    l2_reg: float = 2e-4,
    max_flip_regress: int = 0,
    max_domain_kl_regress: float = 0.0,
    train_domain_only: str | None = None,
    out_deltas_path: Path | None = None,
    out_report_path: Path | None = None,
    seed: int = 20261225,
) -> dict[str, Any]:
    """V2 FITQ 2.0 Mixed-Code + HyperConnection + Bilingual AR/EN/Code Guarded Recalibrator (pure NumPy).

    Jointly optimizes ONLY `+0 B` parameters:
      - `mlp.gate.weight` (router)
      - `mlp.shared_expert_gate.weight` (shared gate)
      - `mlp_hyper_connection.hc_norm.weight` (1D HC RMSNorm)
      - `mlp_hyper_connection.block_inject_weight` (unquantized HC inject scale)
      - `post_attention_layernorm.weight` (1D norm)
      - Real FITQ 2.0 (`fq1p5`/`fq3`/`fq4`) FP32 `s_row` vectors on strictly FROZEN trellis streams!

    Enforces `BilingualKLFlipGuard` (`--max-flip-regress 0` default across `arabic`, `english`, `code`)
    with bit-exact rollback whenever any domain regresses!
    """
    import fitq2_manifest_reader as f2r

    rng = np.random.default_rng(seed)
    D = int(hidden_dim)
    if (D % 16) != 0:
        raise ValueError(f"hidden_dim={D} must be a multiple of 16 for FITQ 2.0 tiles")
    E = len(expert_codes)
    V = int(vocab_size)
    domains = ("arabic", "english", "code")
    T_dom = int(num_tokens_per_domain)
    T = T_dom * len(domains)

    # Create domain-structured hidden activations so Arabic, English, and Code route to distinct experts
    dom_means = {
        "arabic": rng.normal(0.0, 0.7, size=(D,)),
        "english": rng.normal(0.0, 0.7, size=(D,)),
        "code": rng.normal(0.0, 0.7, size=(D,)),
    }
    x_chunks: list[np.ndarray] = []
    domain_labels: list[str] = []
    tok_texts: list[str] = []
    for d_name in domains:
        x_d = rng.normal(0.0, 0.85, size=(T_dom, D)) + dom_means[d_name][None, :]
        x_chunks.append(x_d)
        domain_labels.extend([d_name] * T_dom)
        sample_tok = "العربية" if d_name == "arabic" else ("<tool_call>" if d_name == "code" else "english")
        tok_texts.extend([sample_tok] * T_dom)
    x_in = np.concatenate(x_chunks, axis=0).astype(np.float64)
    w_tok = build_focal_token_weights(tok_texts, focal_weight=focal_weight).astype(np.float64)
    if train_domain_only is not None:
        train_w = np.where(np.asarray(domain_labels) == train_domain_only, w_tok, 0.0)
        if float(np.sum(train_w)) <= 0.0:
            raise ValueError(f"Unknown train_domain_only={train_domain_only!r}")
    else:
        train_w = w_tok.copy()
    train_w_norm = train_w / float(np.sum(train_w))

    # Build real frozen FITQ 2.0 trellis `streams` [E, D/16, D/16, W] decoded into exact centred-unit bases B_e!
    # Student expert matrix W_e = diag(s_row_e) @ B_e (where B_e = (q_e - centre_e) * unit_e is 100% FROZEN!)
    frozen_streams: dict[str, np.ndarray] = {}
    frozen_hashes_before: dict[str, str] = {}
    exp_bases = np.zeros((E, D, D), dtype=np.float64)
    s_row_0 = np.zeros((E, D), dtype=np.float64)

    for e, cname in enumerate(expert_codes):
        sp = f2r.get_fq2_code(cname)
        st = rng.integers(0, 1 << 32, size=(D // 16, D // 16, sp.W), dtype=np.uint64).astype("<u4")
        frozen_streams[f"layers.0.mlp.experts.{e}.down.streams"] = st
        frozen_hashes_before[f"layers.0.mlp.experts.{e}.down.streams"] = hashlib.sha256(st.tobytes()).hexdigest()
        q_tiles = f2r.decode_ring_u8(cname, st, 256, check_pad=False).reshape(D // 16, D // 16, 16, 16)
        q_mat = q_tiles.transpose(1, 2, 0, 3).reshape(D, D).astype(np.float64)
        exp_bases[e] = (q_mat - float(sp.centre)) * float(sp.default_unit_f32)
        s_row_0[e] = rng.uniform(0.08, 0.16, size=(D,)).astype(np.float64)

    # Full-precision teacher with slightly shifted true scales, router, HC, and norm (simulating post-quant drift)
    w_hc_norm_0 = rng.uniform(0.90, 1.10, size=(D,)).astype(np.float64)
    w_hc_inject_0 = rng.uniform(0.85, 1.15, size=(D,)).astype(np.float64)
    w_norm_0 = rng.uniform(0.90, 1.10, size=(D,)).astype(np.float64)
    w_router_0 = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float64)
    w_sgate_0 = rng.normal(0.0, 0.28, size=(1, D)).astype(np.float64)
    w_shared_q = _quant_dequant_w3(rng.normal(0.0, 0.22, size=(D, D)))
    w_lm_q = _quant_dequant_w3(rng.normal(0.0, 0.35, size=(V, D)))
    frozen_hashes_before["layers.0.mlp.shared_expert.quant"] = hashlib.sha256(w_shared_q.tobytes()).hexdigest()
    frozen_hashes_before["lm_head.quant"] = hashlib.sha256(w_lm_q.tobytes()).hexdigest()

    # Teacher target parameters (perturbed relative to quantized student initial state)
    w_hc_norm_t = w_hc_norm_0 * rng.uniform(0.92, 1.08, size=(D,))
    w_hc_inject_t = w_hc_inject_0 * rng.uniform(0.90, 1.10, size=(D,))
    w_norm_t = w_norm_0 * rng.uniform(0.92, 1.08, size=(D,))
    w_router_t = w_router_0 + rng.normal(0.0, 0.10, size=(E, D))
    w_sgate_t = w_sgate_0 + rng.normal(0.0, 0.08, size=(1, D))
    s_row_t = s_row_0 * rng.uniform(0.82, 1.18, size=(E, D))
    w_exp_teacher = s_row_t[:, :, None] * exp_bases + rng.normal(0.0, 0.015, size=(E, D, D))

    def _forward(
        x: np.ndarray,
        hc_norm: np.ndarray,
        hc_inject: np.ndarray,
        w_norm: np.ndarray,
        w_router: np.ndarray,
        w_sgate: np.ndarray,
        w_exp: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # HyperConnection input norm & residual mixing
        inv_rms_hc = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        x_hc_hat = x * inv_rms_hc
        h_hc = x_hc_hat * hc_norm[None, :]

        # Post-attention 1D RMSNorm
        inv_rms_n = 1.0 / np.sqrt(np.mean(h_hc * h_hc, axis=-1, keepdims=True) + 1e-6)
        h_n_hat = h_hc * inv_rms_n
        h_n = h_n_hat * w_norm[None, :]

        # MoE router + mixed-code experts + shared expert
        r_probs = _softmax(h_n @ w_router.T)
        exp_outs = np.einsum("td,eod->teo", h_n, w_exp)
        moe_out = np.einsum("te,ted->td", r_probs, exp_outs)
        sg = _sigmoid(h_n @ w_sgate.T)
        sh_out = h_n @ w_shared_q.T
        block_out = moe_out + sg * sh_out

        # HC inject scale into residual stream
        y = x + block_out * hc_inject[None, :]
        probs = _softmax(y @ w_lm_q.T)
        return probs, {
            "x_hc_hat": x_hc_hat,
            "h_hc": h_hc,
            "inv_rms_n": inv_rms_n,
            "h_n_hat": h_n_hat,
            "h_n": h_n,
            "r_probs": r_probs,
            "exp_outs": exp_outs,
            "sg": sg,
            "sh_out": sh_out,
            "block_out": block_out,
        }

    p_teacher, _ = _forward(x_in, w_hc_norm_t, w_hc_inject_t, w_norm_t, w_router_t, w_sgate_t, w_exp_teacher)

    # Trainable student parameters (strictly initialized to step-0)
    hc_norm = w_hc_norm_0.copy()
    hc_inject = w_hc_inject_0.copy()
    w_norm = w_norm_0.copy()
    w_router = w_router_0.copy()
    w_sgate = w_sgate_0.copy()
    s_row = s_row_0.copy()

    def _snapshot() -> tuple[np.ndarray, ...]:
        return (
            hc_norm.copy(),
            hc_inject.copy(),
            w_norm.copy(),
            w_router.copy(),
            w_sgate.copy(),
            s_row.copy(),
        )

    p0, _ = _forward(x_in, hc_norm, hc_inject, w_norm, w_router, w_sgate, s_row[:, :, None] * exp_bases)
    base_metrics = evaluate_bilingual_kl_and_flips(p_teacher, p0, domain_labels, w_tok)
    guard = BilingualKLFlipGuard(
        base_metrics,
        max_flip_regress=max_flip_regress,
        max_domain_kl_regress=max_domain_kl_regress,
    )
    init_snapshot = _snapshot()
    best_snapshot = init_snapshot
    best_metrics = base_metrics

    # Adam buffers
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    params_list = [hc_norm, hc_inject, w_norm, w_router, w_sgate, s_row]
    init_list = [w_hc_norm_0, w_hc_inject_0, w_norm_0, w_router_0, w_sgate_0, s_row_0]
    m_bufs = [np.zeros_like(p) for p in params_list]
    v_bufs = [np.zeros_like(p) for p in params_list]

    for step in range(steps):
        w_exp_cur = s_row[:, :, None] * exp_bases
        p_stu, cache = _forward(x_in, hc_norm, hc_inject, w_norm, w_router, w_sgate, w_exp_cur)

        # Evaluate bilingual KL + flip guard every step (or final step)
        if step > 0:
            cand_m = evaluate_bilingual_kl_and_flips(p_teacher, p_stu, domain_labels, w_tok)
            ok, _viols = guard.check_candidate(cand_m)
            if ok:
                best_snapshot = _snapshot()
                best_metrics = cand_m

        # Exact analytical backprop through HC inject, MoE + FITQ2 s_row, router, 1D norm, HC norm
        dlogits = train_w_norm[:, None] * (p_stu - p_teacher)
        dy = dlogits @ w_lm_q
        g_hc_inject = np.sum(dy * cache["block_out"], axis=0) + 2.0 * l2_reg * (hc_inject - w_hc_inject_0)
        dblock = dy * hc_inject[None, :]

        sg = cache["sg"]
        dsg_raw = np.sum(dblock * cache["sh_out"], axis=-1, keepdims=True) * sg * (1.0 - sg)
        g_sgate = dsg_raw.T @ cache["h_n"] + 2.0 * l2_reg * (w_sgate - w_sgate_0)

        r_probs = cache["r_probs"]
        dr_probs = np.einsum("td,ted->te", dblock, cache["exp_outs"])
        dr_logits = r_probs * (dr_probs - np.sum(dr_probs * r_probs, axis=-1, keepdims=True))
        g_router = dr_logits.T @ cache["h_n"] + 2.0 * l2_reg * (w_router - w_router_0)

        # Gradient wrt FITQ 2.0 FP32 `s_row[e, o]` keeping trellis base `exp_bases[e, o, d]` 100% FROZEN!
        base_proj = np.einsum("td,eod->teo", cache["h_n"], exp_bases)
        g_srow = np.einsum("to,te,teo->eo", dblock, r_probs, base_proj) + 2.0 * l2_reg * (s_row - s_row_0)

        dh_n = (
            _moe_backprop_dh_n(dblock, r_probs, w_exp_cur)
            + dr_logits @ w_router
            + (dblock * sg) @ w_shared_q
            + dsg_raw @ w_sgate
        )
        g_norm = np.sum(dh_n * cache["h_n_hat"], axis=0) + 2.0 * l2_reg * (w_norm - w_norm_0)

        # Backprop through RMSNorm to `h_hc` -> `hc_norm`
        dh_n_hat = dh_n * w_norm[None, :]
        h_hc = cache["h_hc"]
        inv_r = cache["inv_rms_n"]
        dh_hc = inv_r * (dh_n_hat - (np.mean(dh_n_hat * cache["h_n_hat"], axis=-1, keepdims=True) * cache["h_n_hat"]))
        g_hc_norm = np.sum(dh_hc * cache["x_hc_hat"], axis=0) + 2.0 * l2_reg * (hc_norm - w_hc_norm_0)

        grads = [g_hc_norm, g_hc_inject, g_norm, g_router, g_sgate, g_srow]
        lr = cosine_lr(step, steps, lr_max, lr_min)
        t_idx = step + 1
        for param, grad, m_b, v_b in zip(params_list, grads, m_bufs, v_bufs):
            m_b[:] = beta1 * m_b + (1.0 - beta1) * grad
            v_b[:] = beta2 * v_b + (1.0 - beta2) * (grad * grad)
            m_hat = m_b / (1.0 - beta1 ** t_idx)
            v_hat = v_b / (1.0 - beta2 ** t_idx)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps_a)
        # Keep FITQ 2.0 FP32 s_row strictly positive normal finite (`>= 1e-4 >> 2^-126`)!
        s_row[:] = np.maximum(s_row, 1e-4)

    # Final candidate check
    p_fin, _ = _forward(x_in, hc_norm, hc_inject, w_norm, w_router, w_sgate, s_row[:, :, None] * exp_bases)
    fin_m = evaluate_bilingual_kl_and_flips(p_teacher, p_fin, domain_labels, w_tok)
    ok_fin, _ = guard.check_candidate(fin_m)
    if ok_fin:
        best_snapshot = _snapshot()
        best_metrics = fin_m

    rolled_back_to_init = (guard.accepted_updates == 0)
    hc_norm_b, hc_inject_b, w_norm_b, w_router_b, w_sgate_b, s_row_b = best_snapshot
    if rolled_back_to_init:
        # Prove exact bit-for-bit equality to step-0 initial parameters!
        for arr_b, arr_0 in zip(best_snapshot, init_snapshot):
            if not np.array_equal(arr_b, arr_0):
                raise AssertionError("Bit-exact rollback invariant violated!")

    # Verify 100% of frozen FITQ 2.0 trellis streams & shared/lm_head weights are bit-identical!
    frozen_hashes_after = {
        k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in frozen_streams.items()
    }
    frozen_hashes_after["layers.0.mlp.shared_expert.quant"] = hashlib.sha256(w_shared_q.tobytes()).hexdigest()
    frozen_hashes_after["lm_head.quant"] = hashlib.sha256(w_lm_q.tobytes()).hexdigest()
    if frozen_hashes_after != frozen_hashes_before:
        raise AssertionError("Frozen FITQ 2.0 trellis stream mutated during +0 B recalibration!")

    deltas: dict[str, np.ndarray] = {
        "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight": hc_norm_b.astype(np.float32),
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight": hc_inject_b.astype(np.float32),
        "model.language_model.layers.0.linear_attn.norm.weight": w_norm_b.astype(np.float32),
        "model.language_model.layers.0.mlp.gate.weight": w_router_b.astype(np.float32),
        "model.language_model.layers.0.mlp.shared_expert_gate.weight": w_sgate_b.astype(np.float32),
    }
    for e in range(E):
        deltas[f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight.s_row"] = validate_srow_f32_normal(
            s_row_b[e].astype(np.float32)
        )
    for k in deltas:
        if not is_recalibratable_param_name(k):
            raise AssertionError(f"Delta key failed V2 whitelist: {k!r}")

    deltas_sha256 = None
    if out_deltas_path is not None:
        deltas_sha256 = _write_safetensors_f32(
            out_deltas_path,
            deltas,
            metadata={"schema": "harmony_v7_router_norm_deltas_v2", "extra_runtime_bytes": "0"},
        )

    report = {
        "schema": "harmony_v7_router_norm_recalib_v2",
        "mode": "synthetic_fitq2_bilingual_numpy",
        "extra_runtime_bytes": 0,
        "extra_tensor_count": 0,
        "extra_runtime_cycles": 0,
        "expert_codes": list(expert_codes),
        "frozen_weights_bit_identical": True,
        "max_flip_regress": max_flip_regress,
        "max_domain_kl_regress": max_domain_kl_regress,
        "train_domain_only": train_domain_only,
        "guard_accepted_updates": guard.accepted_updates,
        "guard_rejected_updates": guard.rejected_updates,
        "rolled_back_to_init": rolled_back_to_init,
        "last_guard_violations": guard.last_violations,
        "before": base_metrics,
        "after": best_metrics,
        "kl_before_weighted": round(base_metrics["pooled_weighted_kl"], 8),
        "kl_after_weighted": round(best_metrics["pooled_weighted_kl"], 8),
        "kl_delta_pct": round(
            100.0 * (best_metrics["pooled_weighted_kl"] - base_metrics["pooled_weighted_kl"])
            / max(base_metrics["pooled_weighted_kl"], 1e-12),
            3,
        ),
        "trainable_param_keys": sorted(deltas.keys()),
        "trainable_param_count": int(sum(a.size for a in deltas.values())),
        "deltas_sha256": deltas_sha256,
        "deltas_arrays": {k: v.shape for k, v in deltas.items()},
    }
    if out_report_path is not None:
        _atomic_write_json(out_report_path, report)
    return report


# =============================================================================
# 5. Live PyTorch GPU +0 B Recalibration with Bilingual KL/Flip Rollback Guard
# =============================================================================

def run_live_torch_recalibration(
    *,
    orig_dir: Path,
    quant_in_dir: Path,
    quant_out_dir: Path,
    calib_path: Path,
    out_deltas_path: Path,
    out_report_path: Path,
    fitq_repo: Path | None = None,
    param_groups: Sequence[str] = DEFAULT_PARAM_GROUPS,
    steps: int = 120,
    lr_max: float = 3e-4,
    lr_min: float = 1e-5,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
    max_flip_regress: int = 0,
    max_domain_kl_regress: float = 0.0,
    seq_len: int = 1024,
    max_docs: int = 64,
    grad_accum: int = 4,
    patch_q4rm_in: Path | None = None,
    patch_q4rm_out: Path | None = None,
) -> dict[str, Any]:
    """Run live GPU +0 B router + HC + 1D-norm + FITQ 2.0 `s_row` KL recalibration with bilingual rollback guard."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if fitq_repo is not None and str(fitq_repo) not in sys.path:
        sys.path.insert(0, str(fitq_repo))

    allowed_groups = parse_param_groups(param_groups)
    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(orig_dir), trust_remote_code=True)

    seqs: list[tuple[list[int], np.ndarray, list[str]]] = []
    opener = gzip.open if str(calib_path).endswith(".gz") else open
    with opener(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            if len(seqs) >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = str(obj.get("text") or "")
            if not text and isinstance(obj.get("messages"), list):
                text = "\n".join(str(m.get("content") or "") for m in obj["messages"])
            if not text:
                continue
            ids = tok.encode(text, add_special_tokens=False)[:seq_len]
            if len(ids) < 32:
                continue
            pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids[:-1]]
            w_tok = build_focal_token_weights(pieces, focal_weight=focal_weight)
            doms = [classify_token_domain(pc) for pc in pieces]
            seqs.append((ids, w_tok, doms))
    if not seqs:
        raise ValueError(f"No calibration sequences loaded from {calib_path}")

    teacher = AutoModelForCausalLM.from_pretrained(
        str(orig_dir), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(
        str(quant_in_dir), torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )

    trainable_params: list[tuple[str, torch.nn.Parameter]] = []
    frozen_sample_hashes_before: dict[str, str] = {}
    for name, param in student.named_parameters():
        if is_recalibratable_param_name(name, param_groups=allowed_groups):
            param.requires_grad_(True)
            trainable_params.append((name, param))
        else:
            param.requires_grad_(False)
            if len(frozen_sample_hashes_before) < 32:
                frozen_sample_hashes_before[name] = hashlib.sha256(
                    param.detach().cpu().view(torch.uint8).numpy().tobytes()
                ).hexdigest()

    if not trainable_params:
        raise RuntimeError(f"No eligible +0 B parameters found for groups={allowed_groups}!")

    teacher_logps: list[torch.Tensor] = []
    teacher_argmax: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, _w, _d in seqs:
            inp = torch.tensor([ids], dtype=torch.long, device=teacher.device)
            logits = teacher(input_ids=inp).logits[0, :-1].float()
            lp = F.log_softmax(logits, dim=-1).to(torch.float16).cpu()
            teacher_logps.append(lp)
            teacher_argmax.append(torch.argmax(logits, dim=-1).cpu())
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_count = max(1, min(12, len(seqs) // 5))
    val_slice = list(range(len(seqs) - val_count, len(seqs)))
    train_slice = list(range(0, len(seqs) - val_count)) or [0]

    def _eval_split(indices: Sequence[int]) -> dict[str, Any]:
        student.eval()
        dom_kl_sum: dict[str, float] = {}
        dom_wkl_sum: dict[str, float] = {}
        dom_w_sum: dict[str, float] = {}
        dom_flips: dict[str, int] = {}
        dom_cnt: dict[str, int] = {}
        tot_wkl, tot_w, tot_kl, tot_n, tot_flips = 0.0, 0.0, 0.0, 0, 0

        with torch.no_grad():
            for idx in indices:
                ids, w_np, d_list = seqs[idx]
                inp = torch.tensor([ids], dtype=torch.long, device=student.device)
                s_logits = student(input_ids=inp).logits[0, :-1].float()
                s_lp = F.log_softmax(s_logits, dim=-1)
                t_lp = teacher_logps[idx].to(device=s_lp.device, dtype=torch.float32)
                tok_kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).clamp_min(0.0).cpu().numpy()
                s_arg = torch.argmax(s_logits, dim=-1).cpu().numpy()
                t_arg = teacher_argmax[idx].numpy()
                flips = (s_arg != t_arg)

                tot_kl += float(np.sum(tok_kl))
                tot_wkl += float(np.sum(tok_kl * w_np))
                tot_w += float(np.sum(w_np))
                tot_n += len(tok_kl)
                tot_flips += int(np.sum(flips))

                d_arr = np.asarray(d_list)
                for dom in set(d_list):
                    m = (d_arr == dom)
                    dom_kl_sum[dom] = dom_kl_sum.get(dom, 0.0) + float(np.sum(tok_kl[m]))
                    dom_wkl_sum[dom] = dom_wkl_sum.get(dom, 0.0) + float(np.sum(tok_kl[m] * w_np[m]))
                    dom_w_sum[dom] = dom_w_sum.get(dom, 0.0) + float(np.sum(w_np[m]))
                    dom_flips[dom] = dom_flips.get(dom, 0) + int(np.sum(flips[m]))
                    dom_cnt[dom] = dom_cnt.get(dom, 0) + int(np.sum(m))

        per_dom = {
            d: {
                "token_count": dom_cnt[d],
                "mean_kl": dom_kl_sum[d] / max(1, dom_cnt[d]),
                "weighted_kl": dom_wkl_sum[d] / max(dom_w_sum[d], 1e-12),
                "top1_flips": dom_flips[d],
                "top1_agree_pct": round(100.0 * (dom_cnt[d] - dom_flips[d]) / max(1, dom_cnt[d]), 4),
            }
            for d in sorted(dom_cnt.keys())
        }
        return {
            "token_count": tot_n,
            "pooled_weighted_kl": tot_wkl / max(tot_w, 1e-12),
            "pooled_uniform_kl": tot_kl / max(1, tot_n),
            "total_flips": tot_flips,
            "top1_agree_pct": round(100.0 * (tot_n - tot_flips) / max(1, tot_n), 4),
            "per_domain": per_dom,
        }

    base_metrics = _eval_split(val_slice)
    guard = BilingualKLFlipGuard(
        base_metrics,
        max_flip_regress=max_flip_regress,
        max_domain_kl_regress=max_domain_kl_regress,
    )
    best_metrics = base_metrics
    best_state = {n: p.detach().cpu().clone() for n, p in trainable_params}

    opt = torch.optim.AdamW([p for _, p in trainable_params], lr=lr_max, weight_decay=1e-4)
    student.train()
    opt.zero_grad(set_to_none=True)
    for step in range(steps):
        lr = cosine_lr(step, steps, lr_max, lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = train_slice[step % len(train_slice)]
        ids, w_np, _d = seqs[idx]
        inp = torch.tensor([ids], dtype=torch.long, device=student.device)
        s_lp = F.log_softmax(student(input_ids=inp).logits[0, :-1].float(), dim=-1)
        t_lp = teacher_logps[idx].to(device=s_lp.device, dtype=torch.float32)
        w_t = torch.from_numpy(w_np).to(device=s_lp.device, dtype=torch.float32)
        tok_kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1)
        loss = (tok_kl * w_t).sum() / w_t.sum().clamp_min(1e-8)
        (loss / float(grad_accum)).backward()

        if ((step + 1) % grad_accum == 0) or (step + 1 == steps):
            torch.nn.utils.clip_grad_norm_([p for _, p in trainable_params], 1.0)
            opt.step()
            # Keep any FITQ 2.0 s_row strictly normal finite positive!
            with torch.no_grad():
                for n, p in trainable_params:
                    if n.endswith(".s_row"):
                        p.clamp_(min=1e-5)
            opt.zero_grad(set_to_none=True)

        if ((step + 1) % max(1, steps // 4) == 0) or (step + 1 == steps):
            val_m = _eval_split(val_slice)
            ok, _viols = guard.check_candidate(val_m)
            if ok:
                best_metrics = val_m
                best_state = {n: p.detach().cpu().clone() for n, p in trainable_params}
            student.train()

    # Restore strictly best guard-passing checkpoint (or bit-exact step-0 rollback!) & audit frozen bit-identity
    with torch.no_grad():
        for name, param in trainable_params:
            param.copy_(best_state[name].to(device=param.device, dtype=param.dtype))
        for name, param in student.named_parameters():
            if name in frozen_sample_hashes_before:
                got = hashlib.sha256(param.detach().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
                if got != frozen_sample_hashes_before[name]:
                    raise AssertionError(f"Frozen weight {name} mutated during recalibration!")

    deltas_np = {n: best_state[n].float().numpy() for n, _ in trainable_params}
    deltas_sha = _write_safetensors_f32(
        out_deltas_path,
        deltas_np,
        metadata={"schema": "harmony_v7_router_norm_deltas_v2", "extra_runtime_bytes": "0"},
    )

    fitq2_patch_report = None
    is_fitq2_in = (quant_in_dir / "fitq_manifest.json").is_file()
    if is_fitq2_in:
        # Free resident student & optimizer BEFORE shard-by-shard FITQ 2.0 patching so we never OOM!
        del student, opt, teacher_logps, teacher_argmax, trainable_params, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fitq2_patch_report = apply_recalib_deltas_to_fitq2_safetensors(
            quant_in_dir,
            quant_out_dir,
            deltas_np,
            param_groups=allowed_groups,
            verify=True,
        )
    else:
        quant_out_dir.mkdir(parents=True, exist_ok=True)
        if quant_in_dir.resolve() != quant_out_dir.resolve():
            for item in quant_in_dir.iterdir():
                dst = quant_out_dir / item.name
                if item.is_file() and not dst.exists():
                    shutil.copy2(item, dst)
        student.save_pretrained(str(quant_out_dir))
        del student, opt, teacher_logps, teacher_argmax, trainable_params, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    q4rm_patch_report = None
    if patch_q4rm_in is not None and patch_q4rm_out is not None:
        q4rm_patch_report = apply_recalib_deltas_to_q4rm_0b(
            patch_q4rm_in,
            patch_q4rm_out,
            deltas_np,
            param_groups=allowed_groups,
            verify_bitexact=True,
            max_q4rm_bytes=V7_MAX_Q4RM_BYTES,
        )

    report = {
        "schema": "harmony_v7_router_norm_recalib_v2",
        "mode": "live_torch_gpu",
        "extra_runtime_bytes": 0,
        "extra_tensor_count": 0,
        "extra_runtime_cycles": 0,
        "param_groups": list(allowed_groups),
        "frozen_weights_bit_identical": True,
        "focal_weight": focal_weight,
        "steps": steps,
        "max_flip_regress": max_flip_regress,
        "max_domain_kl_regress": max_domain_kl_regress,
        "guard_accepted_updates": guard.accepted_updates,
        "guard_rejected_updates": guard.rejected_updates,
        "rolled_back_to_init": (guard.accepted_updates == 0),
        "last_guard_violations": guard.last_violations,
        "trainable_tensor_count": len(deltas_np),
        "trainable_param_count": int(sum(a.size for a in deltas_np.values())),
        "before": base_metrics,
        "after": best_metrics,
        "kl_before_weighted": round(base_metrics["pooled_weighted_kl"], 8),
        "kl_after_weighted": round(best_metrics["pooled_weighted_kl"], 8),
        "kl_delta_pct": round(
            100.0 * (best_metrics["pooled_weighted_kl"] - base_metrics["pooled_weighted_kl"])
            / max(base_metrics["pooled_weighted_kl"], 1e-12),
            3,
        ),
        "deltas_path": str(out_deltas_path),
        "deltas_sha256": deltas_sha,
        "fitq2_patch": fitq2_patch_report,
        "q4rm_patch": q4rm_patch_report,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(out_report_path, report)
    return report


# =============================================================================
# 6. CLI Entry Point
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harmony V7 +0 B Post-Heal Router + HyperConnection + 1D-Norm + FITQ 2.0 s_row Recalibrator (V2)."
    )
    parser.add_argument("--orig", type=Path, default=None, help="BF16 teacher model directory")
    parser.add_argument("--quant-in", type=Path, default=None, help="Input quantized FITQ model directory")
    parser.add_argument("--quant-out", type=Path, default=None, help="Output recalibrated model directory")
    parser.add_argument("--calib", type=Path, default=None, help="Calibration JSONL/JSONL.GZ corpus")
    parser.add_argument("--fitq-repo", type=Path, default=None, help="Optional FITQ repository path")
    parser.add_argument("--out-deltas", type=Path, default=None, help="Output safetensors path for calibrated deltas")
    parser.add_argument("--out-report", type=Path, default=None, help="Output before/after bilingual KL/flip report JSON")
    parser.add_argument(
        "--param-groups",
        type=str,
        default=",".join(DEFAULT_PARAM_GROUPS),
        help="Comma-separated +0 B parameter groups (router,norms,hyper_connection,s_row)",
    )
    parser.add_argument("--steps", type=int, default=120, help="Cosine-annealed distillation steps (default: 120)")
    parser.add_argument("--lr-max", type=float, default=3e-4, help="Peak learning rate (default: 3e-4)")
    parser.add_argument("--lr-min", type=float, default=1e-5, help="Final cosine LR (default: 1e-5)")
    parser.add_argument("--focal-weight", type=float, default=DEFAULT_FOCAL_WEIGHT, help="CUA/Arabic focal weight (default: 2.5)")
    parser.add_argument(
        "--max-flip-regress",
        type=int,
        default=0,
        help="Max allowed Top-1 argmax flip increase in ANY domain (AR/EN/Code) before bit-exact rollback (default: 0)",
    )
    parser.add_argument(
        "--max-domain-kl-regress",
        type=float,
        default=0.0,
        help="Max allowed relative KL increase in ANY domain before bit-exact rollback (default: 0.0)",
    )
    parser.add_argument("--seq-len", type=int, default=1024, help="Calibration sequence length (default: 1024)")
    parser.add_argument("--max-docs", type=int, default=64, help="Max calibration docs (default: 64)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--apply-deltas", type=Path, default=None, help="Apply existing safetensors deltas to .q4rm or FITQ2 dir")
    parser.add_argument("--patch-q4rm-in", type=Path, default=None, help="Input FITQ 2.0 .q4rm to patch at +0 B")
    parser.add_argument("--patch-q4rm-out", type=Path, default=None, help="Output patched .q4rm path")
    parser.add_argument("--patch-fitq2-in", type=Path, default=None, help="Input FITQ 2.0 safetensors dir to patch at +0 B")
    parser.add_argument("--patch-fitq2-out", type=Path, default=None, help="Output patched FITQ 2.0 safetensors dir")
    parser.add_argument(
        "--max-q4rm-bytes",
        type=int,
        default=V7_MAX_Q4RM_BYTES,
        help=f"Hard .q4rm byte cap when variable-length P12B repacks (default: {V7_MAX_Q4RM_BYTES}; 0=unlimited)",
    )
    parser.add_argument(
        "--allow-unmatched",
        action="store_true",
        help="Skip delta keys that do not match a target in .q4rm/FITQ2 instead of failing closed",
    )
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU synthetic MoE recalibration self-test")
    parser.add_argument(
        "--self-test-fitq2",
        action="store_true",
        help="Run V2 FITQ 2.0 mixed-code (fq1p5/fq3/fq4) + HyperConnection + bilingual rollback guard self-test",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    allowed_groups = parse_param_groups(args.param_groups)

    if args.self_test:
        rep = recalibrate_synthetic_moe_numpy(
            focal_weight=args.focal_weight,
            out_deltas_path=args.out_deltas,
            out_report_path=args.out_report,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["kl_after_weighted"] < rep["kl_before_weighted"] else 1

    if args.self_test_fitq2:
        rep_ok = recalibrate_fitq2_bilingual_numpy(
            focal_weight=args.focal_weight,
            max_flip_regress=args.max_flip_regress,
            max_domain_kl_regress=args.max_domain_kl_regress,
            out_deltas_path=args.out_deltas,
            out_report_path=args.out_report,
        )
        rep_rb = recalibrate_fitq2_bilingual_numpy(
            focal_weight=args.focal_weight,
            max_flip_regress=0,
            max_domain_kl_regress=0.0,
            train_domain_only="english",
            steps=40,
            lr_max=0.15,
        )
        summary = {
            "schema": "harmony_v7_recalib_v2_selftest",
            "bilingual_pass": bool(
                rep_ok["kl_after_weighted"] < rep_ok["kl_before_weighted"]
                and rep_ok["guard_accepted_updates"] > 0
                and rep_ok["frozen_weights_bit_identical"]
            ),
            "rollback_guard_tested": bool(rep_rb["guard_rejected_updates"] > 0),
            "bilingual_report": rep_ok,
            "adversarial_rollback_report": rep_rb,
        }
        print(json.dumps(summary, indent=2))
        return 0 if (summary["bilingual_pass"] and summary["rollback_guard_tested"]) else 1

    if args.apply_deltas is not None:
        deltas = _read_safetensors_f32(args.apply_deltas)
        if args.patch_q4rm_in is not None and args.patch_q4rm_out is not None:
            rep = apply_recalib_deltas_to_q4rm_0b(
                args.patch_q4rm_in,
                args.patch_q4rm_out,
                deltas,
                param_groups=allowed_groups,
                verify_bitexact=True,
                allow_unmatched=args.allow_unmatched,
                max_q4rm_bytes=args.max_q4rm_bytes,
            )
        elif args.patch_fitq2_in is not None and args.patch_fitq2_out is not None:
            rep = apply_recalib_deltas_to_fitq2_safetensors(
                args.patch_fitq2_in,
                args.patch_fitq2_out,
                deltas,
                param_groups=allowed_groups,
                verify=True,
                allow_unmatched=args.allow_unmatched,
            )
        else:
            parser.error("--apply-deltas requires (--patch-q4rm-in & --patch-q4rm-out) or (--patch-fitq2-in & --patch-fitq2-out)")
        if args.out_report is not None:
            _atomic_write_json(args.out_report, rep)
        print(json.dumps(rep, indent=2))
        return 0

    if args.orig is None or args.quant_in is None or args.quant_out is None or args.calib is None:
        parser.error("Provide --orig, --quant-in, --quant-out, and --calib (or --self-test / --self-test-fitq2 / --apply-deltas)")

    out_deltas = args.out_deltas or (args.quant_out / "router_norm_deltas_v7.safetensors")
    out_report = args.out_report or (args.quant_out / "router_norm_recalib_report_v7.json")
    rep = run_live_torch_recalibration(
        orig_dir=args.orig,
        quant_in_dir=args.quant_in,
        quant_out_dir=args.quant_out,
        calib_path=args.calib,
        out_deltas_path=out_deltas,
        out_report_path=out_report,
        fitq_repo=args.fitq_repo,
        param_groups=allowed_groups,
        steps=args.steps,
        lr_max=args.lr_max,
        lr_min=args.lr_min,
        focal_weight=args.focal_weight,
        max_flip_regress=args.max_flip_regress,
        max_domain_kl_regress=args.max_domain_kl_regress,
        seq_len=args.seq_len,
        max_docs=args.max_docs,
        grad_accum=args.grad_accum,
        patch_q4rm_in=args.patch_q4rm_in,
        patch_q4rm_out=args.patch_q4rm_out,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
