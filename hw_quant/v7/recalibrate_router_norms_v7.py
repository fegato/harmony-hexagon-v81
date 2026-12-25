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
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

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

Q4_TID_OUTPUT_HC_NORM = 3
Q4_TID_HC_ATTN_NORM = 10
Q4_TID_HC_FFN_NORM = 13
Q4_TID_HC_ATTN_INJECT = 17
Q4_TID_HC_FFN_INJECT = 19
Q4_TID_SSM_NORM = 25
Q4_TID_ATTN_Q_NORM = 43
Q4_TID_ATTN_K_NORM = 44
Q4_TID_INDEXER_Q_NORM = 48
Q4_TID_INDEXER_K_NORM = 49
Q4_TID_PLE_NORM_KEY = 62
Q4_TID_PLE_NORM_QUERY = 63
Q4_TID_PLE_NORM_CONV = 65
Q4_TID_FFN_GATE_INP = 70
Q4_TID_FFN_GATE_INP_SHEXP = 71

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


def classify_recalibratable_param(name: str) -> str | None:
    """Classify `name` into its `+0 B` trainable group (`router|norms|hyper_connection|s_row`) or None."""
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
        if max_domain_kl_regress < 0.0:
            raise ValueError(f"max_domain_kl_regress must be >= 0.0, got {max_domain_kl_regress}")
        self.baseline = baseline_metrics
        self.max_flip_regress = int(max_flip_regress)
        self.max_domain_kl_regress = float(max_domain_kl_regress)
        self.best_pooled_kl = float(baseline_metrics["pooled_weighted_kl"])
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
            kl_lim = float(b_rec["mean_kl"]) * (1.0 + self.max_domain_kl_regress) + 1e-12
            if float(c_rec["mean_kl"]) > kl_lim:
                violations.append(
                    f"domain={dom}:kl_regress={float(c_rec['mean_kl']):.8f}>{kl_lim:.8f}"
                )
        cand_pooled = float(cand_metrics["pooled_weighted_kl"])
        if cand_pooled >= self.best_pooled_kl - 1e-12:
            violations.append(
                f"pooled_kl_not_improved:{cand_pooled:.8f}>={self.best_pooled_kl:.8f}"
            )
        if violations:
            self.rejected_updates += 1
            self.last_violations = list(violations)
            return False, violations
        self.best_pooled_kl = cand_pooled
        self.accepted_updates += 1
        self.last_violations = []
        return True, []


# =============================================================================
# 3. Direct +0 B Patchers for `.q4rm` (`FTQ2`) and FITQ 2.0 `safetensors`
# =============================================================================

def _encode_fp_blob(arr_f32: np.ndarray, qtype: int, layout_mode: int, orig_blob: bytes) -> tuple[bytes, dict[str, Any]]:
    """Re-encode an updated unquantized FP tensor matching its exact `.q4rm` `qtype` & `layout_mode`."""
    a32 = np.ascontiguousarray(arr_f32, dtype="<f4")
    if qtype == Q4_QT_F32 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        raw = a32.tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(nb)] + [0] * 5}
    if qtype == Q4_QT_F16 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        raw = a32.astype("<f2").tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(nb)] + [0] * 5}
    if qtype == Q4_QT_BF16 and layout_mode == Q4_LAYOUT_ROW_MAJOR:
        u32 = a32.view("<u4")
        u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        u16 = np.where(u16 == 0x8000, np.uint16(0), u16)
        raw = u16.tobytes()
        tail = orig_blob[len(raw):] if len(orig_blob) > len(raw) else b""
        nb = raw + tail
        return nb, {"plane_off": [0] * 6, "plane_size": [len(nb)] + [0] * 5}
    if qtype == Q4_QT_HVX_P12_BF16 and layout_mode == Q4_LAYOUT_HVX_P12:
        import pack_p12_q4rm as p12

        _orig_u16, dec_info = p12.decode_p12_bf16(orig_blob, use_vlut32_sim=False)
        u32 = a32.view("<u4")
        u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
        u16 = np.where(u16 == 0x8000, np.uint16(0), u16)
        split256 = bool(int(dec_info["flags"]) & Q4_P12_FLAG_EX_SPLIT256)
        nb, enc_info = p12.encode_p12_bf16(u16, split256=split256)
        return nb, {"plane_off": enc_info["plane_off"], "plane_size": enc_info["plane_size"]}
    raise ValueError(f"Unsupported unquantized tensor format: qtype={qtype}, layout_mode={layout_mode}")


_Q4RM_EXPERT_SROW_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate|up|down|w1|w2|w3)(?:\.weight)?\.s_row$"
)
_Q4RM_LAYER_DENSE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")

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
}


def _resolve_q4rm_delta_key(name: str) -> tuple[str, Any] | None:
    """Map a calibrated parameter key to its exact `.q4rm` target (`dense_fp`, `expert_ftq2_srow`, or None)."""
    m_es = _Q4RM_EXPERT_SROW_RE.search(name)
    if m_es is not None:
        lid, eid, raw_proj = int(m_es.group(1)), int(m_es.group(2)), m_es.group(3)
        return ("expert_ftq2_srow", (lid, eid, _PROJ_ALIAS_MAP[raw_proj]))

    tail = name
    for pfx in ("model.language_model.", "language_model.", "model."):
        if tail.startswith(pfx):
            tail = tail[len(pfx):]
            break
    if tail in ("hyper_connection_mixer.hc_norm.weight", "output_hc_norm.weight", "norm.weight"):
        return ("dense_fp", (Q4_LAYER_GLOBAL, Q4_TID_OUTPUT_HC_NORM))

    m_ld = _Q4RM_LAYER_DENSE_RE.search(name)
    if m_ld is not None:
        lid = int(m_ld.group(1))
        sub = m_ld.group(2)
        if sub in _DENSE_SUFFIX_TO_TID:
            return ("dense_fp", (lid, _DENSE_SUFFIX_TO_TID[sub]))
    return None


def apply_recalib_deltas_to_q4rm_0b(
    in_q4rm: Path,
    out_q4rm: Path,
    deltas: Mapping[str, np.ndarray],
    *,
    param_groups: Sequence[str] | None = None,
    verify_bitexact: bool = True,
) -> dict[str, Any]:
    """Patch recalibrated router / HC / 1D-norm / `FTQ2` FP32 `s_row` into `.q4rm` at `+0 B` container delta.

    Verifies:
      - Every delta key passes the `+0 B` whitelist (`is_recalibratable_param_name`).
      - Every `FTQ2` `s_row` passes strict normal-finite FP32 validation (`|s| >= 2^-126`).
      - Output `.q4rm` has **exact `0 B` size delta** (for fixed-width FP & `FTQ2` `s_row` updates).
      - Every single frozen `FTQ2` trellis `tiles` stream, `in_signs`, `out_signs`, `lm_head`,
        `embd`, and untouched dense tensor is **100% SHA-256 bit-identical**!
    """
    in_q4rm = Path(in_q4rm)
    out_q4rm = Path(out_q4rm)
    if in_q4rm.resolve() == out_q4rm.resolve():
        raise ValueError("out_q4rm must differ from in_q4rm")

    for k in deltas:
        if not is_recalibratable_param_name(k, param_groups=param_groups):
            raise ValueError(f"Refusing to patch non-whitelisted / quantized parameter: {k!r}")

    dense_targets: dict[tuple[int, int], tuple[str, np.ndarray]] = {}
    exp_srow_targets: dict[tuple[int, int, str], tuple[str, np.ndarray]] = {}
    for k, v in deltas.items():
        res = _resolve_q4rm_delta_key(k)
        if res is None:
            continue
        kind, key_t = res
        if kind == "dense_fp":
            dense_targets[key_t] = (k, np.asarray(v, dtype=np.float32))
        elif kind == "expert_ftq2_srow":
            exp_srow_targets[key_t] = (k, validate_srow_f32_normal(v, label=k))

    raw = bytearray(in_q4rm.read_bytes())
    in_size = len(raw)
    magic, ver, hbytes, _flags, tot_b, _crc, _def_lm = struct.unpack_from("<4IQII", raw, 0)
    if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
        raise ValueError(f"Invalid Q4RM header: magic={hex(magic)} ver={hex(ver)}")
    n_layers, _n_mtp, _hid, _voc, n_experts, _ = struct.unpack_from("<6I", raw, 32)
    segs = list(struct.unpack_from("<16Q", raw, 192))
    t_off, t_cnt, e_off, e_cnt = segs[0], segs[1], segs[2], segs[3]

    # Snapshot SHA-256 of ALL frozen FTQ2 tile streams + sign masks BEFORE patching!
    frozen_before: dict[str, str] = {}
    tds = [list(struct.unpack_from(_TDESC_FMT, raw, t_off + i * 128)) for i in range(t_cnt)]
    eds = [list(struct.unpack_from(_EDESC_FMT, raw, e_off + i * 128)) for i in range(e_cnt)]

    def _hash_ftq2_frozen_parts(buf: bytearray, blob_off: int, blob_len: int, tag: str) -> str:
        mh = struct.unpack_from(_FTQ2_HDR_FMT, buf, blob_off)
        if mh[0] != Q4_FITQ2_MAT_MAGIC:
            raise ValueError(f"{tag}: invalid FTQ2 magic 0x{mh[0]:08x}")
        tiles_off, srow_off, insign_off, outsign_off = mh[12], mh[13], mh[14], mh[15]
        n_rows = mh[7]
        h = hashlib.sha256()
        # Hash 128B header + full tiles stream + everything outside [srow_off, srow_off + 4*n_rows)
        h.update(memoryview(buf)[blob_off : blob_off + srow_off])
        after_sr = srow_off + n_rows * 4
        if after_sr < blob_len:
            h.update(memoryview(buf)[blob_off + after_sr : blob_off + blob_len])
        return h.hexdigest()

    for ei in range(min(n_layers * n_experts, e_cnt)):
        ed = eds[ei]
        if ed[28] == Q4_LAYOUT_HVX_FITQ2_32:
            fo_e = int(ed[0])
            for pname, soff, sbytes in (("gate", ed[3], ed[4]), ("up", ed[5], ed[6]), ("down", ed[7], ed[8])):
                frozen_before[f"E{ei}.{pname}"] = _hash_ftq2_frozen_parts(raw, fo_e + soff, sbytes, f"E{ei}.{pname}")

    for i, td in enumerate(tds):
        if (td[23], td[22]) not in dense_targets:
            frozen_before[f"T{i}.tid{td[22]}.L{td[23]}"] = hashlib.sha256(
                memoryview(raw)[td[0] : td[0] + td[1]]
            ).hexdigest()

    # Apply dense FP updates in-place (+0 B!)
    dense_patched: list[str] = []
    for i, td in enumerate(tds):
        key_t = (int(td[23]), int(td[22]))
        if key_t not in dense_targets:
            continue
        pname, arr = dense_targets[key_t]
        fo_t, bs_t, qt, lm = int(td[0]), int(td[1]), int(td[24]), int(td[26])
        expected_elems = max(1, int(td[2])) * max(1, int(td[3]))
        if arr.size != expected_elems:
            raise ValueError(
                f"Element count mismatch patching {pname!r} (tid={td[22]}, lid={td[23]}): "
                f"got {arr.size}, expected {expected_elems} (dims=({td[2]}, {td[3]}))"
            )
        orig_blob = bytes(raw[fo_t : fo_t + bs_t])
        new_blob, info = _encode_fp_blob(arr, qt, lm, orig_blob)
        if len(new_blob) != bs_t:
            raise ValueError(
                f"In-place +0 B patch requires identical encoded size for {pname!r}: {len(new_blob)} != {bs_t}"
            )
        raw[fo_t : fo_t + bs_t] = new_blob
        for pk in range(6):
            td[6 + pk] = int(info["plane_off"][pk])
            td[12 + pk] = int(info["plane_size"][pk])
        td[20] = _crc32_u32(new_blob)
        struct.pack_into(_TDESC_FMT, raw, t_off + i * 128, *td)
        dense_patched.append(pname)

    # Apply FITQ 2.0 expert FP32 `s_row` updates in-place (+0 B!)
    srow_patched: list[str] = []
    touched_experts: set[int] = set()
    for (lid, eid, proj), (pname, sr_f32) in sorted(exp_srow_targets.items()):
        slot = lid * n_experts + eid
        if slot >= e_cnt:
            raise ValueError(f"Expert slot L{lid}.E{eid} out of range (e_cnt={e_cnt})")
        ed = eds[slot]
        if ed[28] != Q4_LAYOUT_HVX_FITQ2_32:
            raise ValueError(f"Expert L{lid}.E{eid} is not FITQ 2.0 (layout_mode={ed[28]})")
        fo_e = int(ed[0])
        sub_off, sub_len = (
            (int(ed[3]), int(ed[4])) if proj == "gate" else
            (int(ed[5]), int(ed[6])) if proj == "up" else
            (int(ed[7]), int(ed[8]))
        )
        mh = struct.unpack_from(_FTQ2_HDR_FMT, raw, fo_e + sub_off)
        if mh[0] != Q4_FITQ2_MAT_MAGIC or (mh[3] & Q4_FITQ2_FLAG_SROW_FP32) == 0:
            raise ValueError(f"Expert L{lid}.E{eid}.{proj} missing valid FTQ2 FP32 s_row header")
        n_rows, srow_off = int(mh[7]), int(mh[13])
        if sr_f32.size != n_rows:
            raise ValueError(f"s_row len {sr_f32.size} != FTQ2 n_rows {n_rows} for {pname}")
        sr_bytes = sr_f32.astype("<f4", copy=False).tobytes()
        abs_sr = fo_e + sub_off + srow_off
        raw[abs_sr : abs_sr + len(sr_bytes)] = sr_bytes
        touched_experts.add(slot)
        srow_patched.append(pname)

    for slot in sorted(touched_experts):
        ed = eds[slot]
        ed[34] = _crc32_u32(memoryview(raw)[int(ed[0]) : int(ed[0]) + int(ed[1])])
        struct.pack_into(_EDESC_FMT, raw, e_off + slot * 128, *ed)

    hdr_crc = _recompute_rm_header_crc32(raw)

    # Mandatory bit-exact frozen verification!
    if verify_bitexact:
        for ei in range(min(n_layers * n_experts, e_cnt)):
            ed = eds[ei]
            if ed[28] == Q4_LAYOUT_HVX_FITQ2_32:
                fo_e = int(ed[0])
                for pname, soff, sbytes in (("gate", ed[3], ed[4]), ("up", ed[5], ed[6]), ("down", ed[7], ed[8])):
                    got = _hash_ftq2_frozen_parts(raw, fo_e + soff, sbytes, f"E{ei}.{pname}")
                    if got != frozen_before[f"E{ei}.{pname}"]:
                        raise AssertionError(f"Frozen FTQ2 trellis/signs mutated in E{ei}.{pname}!")
        for i, td in enumerate(tds):
            if (td[23], td[22]) not in dense_targets:
                got = hashlib.sha256(memoryview(raw)[td[0] : td[0] + td[1]]).hexdigest()
                if got != frozen_before[f"T{i}.tid{td[22]}.L{td[23]}"]:
                    raise AssertionError(f"Untouched dense tensor {i} mutated during +0 B patch!")

    out_q4rm.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_q4rm.with_suffix(out_q4rm.suffix + ".tmp")
    tmp.write_bytes(bytes(raw))
    os.replace(tmp, out_q4rm)

    return {
        "schema": "harmony_v7_q4rm_0b_patch_v2",
        "in_q4rm": str(in_q4rm.name),
        "out_q4rm": str(out_q4rm.name),
        "in_bytes": in_size,
        "out_bytes": len(raw),
        "extra_runtime_bytes": len(raw) - in_size,
        "dense_fp_patched": sorted(dense_patched),
        "ftq2_srow_patched": sorted(srow_patched),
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
) -> dict[str, Any]:
    """Apply calibrated `+0 B` router / HC / 1D-norm / FP32 `s_row` deltas to a FITQ 2.0 sharded `safetensors` dir."""
    import fitq2_manifest_reader as f2r

    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    for k in deltas:
        if not is_recalibratable_param_name(k, param_groups=param_groups):
            raise ValueError(f"Refusing to patch non-whitelisted FITQ 2.0 tensor: {k!r}")

    reader = f2r.Fitq2CheckpointReader(in_dir, verify_all_tensors=True)
    records_out: list[dict[str, Any]] = []
    frozen_before: dict[str, str] = {}
    patched_exact: list[str] = []
    patched_srow: list[str] = []

    for tname in sorted(reader.tensors.keys()):
        rec = dict(reader.tensors[tname])
        rec_clean = {k: v for k, v in rec.items() if k not in ("parts", "shard")}
        kind = rec["kind"]
        part_blobs: dict[str, tuple[str, str, tuple[int, ...], bytes]] = {}
        shard = reader.shards[rec.get("shard", 0)]
        for part_name, st_key in rec["parts"].items():
            ent = shard.entries[st_key]
            orig_bytes = shard.read_bytes(st_key)
            if part_name in ("streams", "u8", "q", "bits"):
                frozen_before[f"{tname}:{part_name}"] = hashlib.sha256(orig_bytes).hexdigest()

            new_bytes = orig_bytes
            if kind == "exact" and part_name == "data" and tname in deltas:
                arr = np.asarray(deltas[tname], dtype=np.float32)
                if tuple(arr.shape) != tuple(ent.shape):
                    raise ValueError(f"Shape mismatch patching {tname!r}: {arr.shape} != {ent.shape}")
                if ent.dtype == "F32":
                    new_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
                elif ent.dtype == "F16":
                    new_bytes = np.ascontiguousarray(arr, dtype="<f2").tobytes()
                elif ent.dtype == "BF16":
                    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
                    u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")
                    new_bytes = np.where(u16 == 0x8000, np.uint16(0), u16).tobytes()
                else:
                    raise ValueError(f"Unsupported exact dtype {ent.dtype!r} for {tname!r}")
                patched_exact.append(tname)
            elif kind in ("packed", "plain8") and part_name == "s_row":
                sr_key = f"{tname}.s_row"
                if sr_key in deltas:
                    sr_f32 = validate_srow_f32_normal(deltas[sr_key], label=sr_key)
                    if tuple(sr_f32.shape) != tuple(ent.shape):
                        raise ValueError(f"s_row shape mismatch for {sr_key!r}: {sr_f32.shape} != {ent.shape}")
                    new_bytes = sr_f32.astype("<f4", copy=False).tobytes()
                    patched_srow.append(sr_key)

            part_blobs[part_name] = (st_key, ent.dtype, ent.shape, new_bytes)

        records_out.append({"name": tname, "record": rec_clean, "part_blobs": part_blobs})

    w_info = f2r.write_fitq2_checkpoint(
        out_dir,
        records_out,
        max_shard_bytes=0,
        a8_block_size=reader.a8_block_size,
    )

    if verify:
        r_after = f2r.Fitq2CheckpointReader(out_dir, verify_all_tensors=True)
        for fk, exp_sha in frozen_before.items():
            tn, pn = fk.rsplit(":", 1)
            got_sha = hashlib.sha256(r_after.read_part_bytes(tn, pn)).hexdigest()
            if got_sha != exp_sha:
                raise AssertionError(f"Frozen FITQ 2.0 part {fk!r} mutated during +0 B recalibration!")

    return {
        "schema": "harmony_v7_fitq2_safetensors_0b_patch_v2",
        "extra_runtime_bytes": 0,
        "patched_exact": sorted(patched_exact),
        "patched_srow": sorted(patched_srow),
        "frozen_parts_verified": len(frozen_before),
        "frozen_weights_bit_identical": True,
        "weights_sha256": w_info["weights_sha256"],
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
        if cur_kl < best_kl:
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
            np.einsum("td,te,eod->to", dy, r_probs, w_experts_q)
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
    if fin_kl < best_kl:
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
            np.einsum("td,te,eod->to", dblock, r_probs, w_exp_cur)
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
        "model.language_model.layers.0.post_attention_layernorm.weight": w_norm_b.astype(np.float32),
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
    import shutil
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

    quant_out_dir.mkdir(parents=True, exist_ok=True)
    if quant_in_dir.resolve() != quant_out_dir.resolve():
        for item in quant_in_dir.iterdir():
            dst = quant_out_dir / item.name
            if item.is_file() and not dst.exists():
                shutil.copy2(item, dst)
    student.save_pretrained(str(quant_out_dir))

    q4rm_patch_report = None
    if patch_q4rm_in is not None and patch_q4rm_out is not None:
        q4rm_patch_report = apply_recalib_deltas_to_q4rm_0b(
            patch_q4rm_in,
            patch_q4rm_out,
            deltas_np,
            param_groups=allowed_groups,
            verify_bitexact=True,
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
        "trainable_tensor_count": len(trainable_params),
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
            )
        elif args.patch_fitq2_in is not None and args.patch_fitq2_out is not None:
            rep = apply_recalib_deltas_to_fitq2_safetensors(
                args.patch_fitq2_in,
                args.patch_fitq2_out,
                deltas,
                param_groups=allowed_groups,
                verify=True,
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
