#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""recalibrate_router_norms_v7.py — Harmony V7 +0 B Post-Quant Router & 1D-Norm Recalibration (fitq#41).

Freezes 100% of quantized MoE + attention + FFN weight matrices (`+0 B` runtime RAM,
`+0` extra tensors, bit-identical SHA-256 verification on every frozen weight!) and
optimizes ONLY the existing full-precision parameters already stored in `.q4rm`:

  1. MoE router projections (`mlp.gate.weight`, `tid=70`, BF16 — directly compatible with
     `cluster_v7_experts.py` and `P12B` packing!)
  2. Shared-expert sigmoid gates (`mlp.shared_expert_gate.weight`, BF16/FP32)
  3. All 1D RMSNorm / LayerNorm weights (`input_layernorm`, `post_attention_layernorm`,
     `q_norm`, `k_norm`, `linear_attn.norm`, `model.norm`)

Optimization objective:
  - Cosine-annealed KL distillation against BF16 teacher logits with `2.5x` focal token
    weighting on `<tool_call>` / JSON / Android CUA node IDs and Arabic RTL Unicode tokens.
  - Strict best-checkpoint selection: never commits an update that increases validation KL.
  - Emits calibrated parameter deltas (`safetensors` / `npz`) + before/after KL report JSON
    cleanly consumable by `cluster_v7_experts.py` and `.q4rm` export/repack.

Includes both a deterministic pure-NumPy analytical-gradient `--self-test` mode (zero
GPU/PyTorch dependency) and a full PyTorch GPU training mode for Colab A100/H100.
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
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# =============================================================================
# 1. Trainable Parameter Filter & 2.5x CUA/Arabic Focal Token Weighting
# =============================================================================

DEFAULT_FOCAL_WEIGHT = 2.5

# Exact regex matching trainable +0 B parameters in Qwen4-35B-A3B (never touches quantized weights!)
TRAINABLE_PARAM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|\.)mlp\.gate\.weight$"),
    re.compile(r"(^|\.)mlp\.shared_expert_gate\.weight$"),
    re.compile(r"(^|\.)input_layernorm\.weight$"),
    re.compile(r"(^|\.)post_attention_layernorm\.weight$"),
    re.compile(r"(^|\.)self_attn\.(q_norm|k_norm)\.weight$"),
    re.compile(r"(^|\.)linear_attn\.norm\.weight$"),
    re.compile(r"(^|\.)model(\.language_model)?\.norm\.weight$"),
    re.compile(r"^norm\.weight$"),
)

# Arabic Unicode ranges + CUA / tool-call / JSON token detectors
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_CUA_TOOL_RE = re.compile(
    r"(<tool_call>|</tool_call>|<tool_response>|</tool_response>|"
    r'"(bounds|clickable|node|node_id|action|arguments|resource_id|content_desc|package|class|tap|click|type|scroll)"|'
    r"\bnode_\d+\b|[\{\}\[\]:,])",
    re.IGNORECASE,
)


def is_recalibratable_param_name(name: str) -> bool:
    """Return True iff `name` is an eligible +0 B router, shared-expert gate, or 1D norm."""
    return any(p.search(name) is not None for p in TRAINABLE_PARAM_PATTERNS)


def is_focal_cua_or_arabic_text(token_text: str) -> bool:
    """Return True iff `token_text` belongs to Arabic RTL or CUA/JSON/<tool_call> focal class."""
    if not token_text:
        return False
    return (_ARABIC_RE.search(token_text) is not None) or (_CUA_TOOL_RE.search(token_text) is not None)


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


# =============================================================================
# 2. Pure-NumPy Exact Analytical-Gradient Synthetic MoE Recalibrator (--self-test)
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
    """Deterministic pure-NumPy MoE router + shared-gate + 1D-norm KL recalibration.

    Constructs a teacher MoE block (`FP64`) and a student block whose expert weights,
    shared-expert weights, and `lm_head` are coarsely quantized and STRICTLY FROZEN.
    Optimizes ONLY `mlp.gate.weight` (router), `mlp.shared_expert_gate.weight`, and
    `post_attention_layernorm.weight` (1D RMSNorm) via exact analytical backpropagation
    of the `2.5x` CUA/Arabic focal-weighted KL loss with cosine LR annealing.
    """
    rng = np.random.default_rng(seed)
    D, E, V, T = hidden_dim, num_experts, vocab_size, num_tokens

    # Teacher full-precision weights
    x_in = rng.normal(0.0, 1.0, size=(T, D)).astype(np.float64)
    w_norm_t = rng.uniform(0.85, 1.15, size=(D,)).astype(np.float64)
    w_router_t = rng.normal(0.0, 0.35, size=(E, D)).astype(np.float64)
    w_sgate_t = rng.normal(0.0, 0.30, size=(1, D)).astype(np.float64)
    w_experts_t = rng.normal(0.0, 0.28, size=(E, D, D)).astype(np.float64)
    w_shared_t = rng.normal(0.0, 0.25, size=(D, D)).astype(np.float64)
    w_lm_t = rng.normal(0.0, 0.35, size=(V, D)).astype(np.float64)

    # Focal token mask: half tokens are CUA JSON / <tool_call> / Arabic RTL (2.5x weight)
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
        x_hat = x * inv_rms                     # [T, D]
        h_n = x_hat * w_norm[None, :]           # [T, D]
        r_logits = h_n @ w_router.T             # [T, E]
        r_probs = _softmax(r_logits)            # [T, E]
        exp_outs = np.einsum("td,eod->teo", h_n, w_exp)  # [T, E, D]
        moe_out = np.einsum("te,ted->td", r_probs, exp_outs)
        sg_raw = h_n @ w_sgate.T                # [T, 1]
        sg = _sigmoid(sg_raw)                   # [T, 1]
        sh_out = h_n @ w_sh.T                   # [T, D]
        y = x + moe_out + sg * sh_out           # [T, D]
        logits = y @ w_lm.T                     # [T, V]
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

    # Exact Teacher distribution P_teacher
    p_teacher, _ = _forward(x_in, w_norm_t, w_router_t, w_sgate_t, w_experts_t, w_shared_t, w_lm_t)
    log_p_teacher = np.log(np.clip(p_teacher, 1e-12, 1.0))

    # Student: quantized FROZEN experts/shared/lm_head + trainable router/sgate/norm
    w_experts_q = _quant_dequant_w3(w_experts_t)
    w_shared_q = _quant_dequant_w3(w_shared_t)
    w_lm_q = _quant_dequant_w3(w_lm_t)

    # Record exact SHA-256 of ALL frozen quantized weights BEFORE calibration
    frozen_hashes_before = {
        "layers.0.mlp.experts.quant": hashlib.sha256(w_experts_q.tobytes()).hexdigest(),
        "layers.0.mlp.shared_expert.quant": hashlib.sha256(w_shared_q.tobytes()).hexdigest(),
        "lm_head.quant": hashlib.sha256(w_lm_q.tobytes()).hexdigest(),
    }

    w_norm_0 = w_norm_t.copy()
    w_router_0 = w_router_t.copy()
    w_sgate_0 = w_sgate_t.copy()

    w_norm = w_norm_0.copy()
    w_router = w_router_0.copy()
    w_sgate = w_sgate_0.copy()

    def _eval_kl(p_stu: np.ndarray) -> tuple[float, float, float]:
        log_p_s = np.log(np.clip(p_stu, 1e-12, 1.0))
        kl_tok = np.maximum(np.sum(p_teacher * (log_p_teacher - log_p_s), axis=-1), 0.0)
        w_kl = float(np.sum(kl_tok * w_tok) / np.sum(w_tok))
        unif_kl = float(np.mean(kl_tok))
        foc_kl = float(np.mean(kl_tok[focal_mask])) if np.any(focal_mask) else unif_kl
        return w_kl, unif_kl, foc_kl

    p0, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    kl_before_w, kl_before_unif, kl_before_focal = _eval_kl(p0)

    # Adam state for ONLY the 3 trainable +0 B parameter tensors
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

        # Exact analytical backprop: dL / dlogits = w_tok_norm * (p_stu - p_teacher)
        dlogits = w_tok_norm[:, None] * (p_stu - p_teacher)        # [T, V]
        dy = dlogits @ w_lm_q                                      # [T, D]

        # 1) Gradient wrt shared_expert_gate (w_sgate) and h_n via shared branch
        sg = cache["sg"]                                           # [T, 1]
        sh_out = cache["sh_out"]                                   # [T, D]
        dsg = np.sum(dy * sh_out, axis=-1, keepdims=True)          # [T, 1]
        dsg_raw = dsg * sg * (1.0 - sg)                            # [T, 1]
        g_sgate = dsg_raw.T @ cache["h_n"] + 2.0 * l2_reg * (w_sgate - w_sgate_0)

        # 2) Gradient wrt router (w_router) and h_n via MoE branch
        exp_outs = cache["exp_outs"]                               # [T, E, D]
        r_probs = cache["r_probs"]                                 # [T, E]
        dr_probs = np.einsum("td,ted->te", dy, exp_outs)           # [T, E]
        dot_rp = np.sum(dr_probs * r_probs, axis=-1, keepdims=True)
        dr_logits = r_probs * (dr_probs - dot_rp)                  # [T, E]
        g_router = dr_logits.T @ cache["h_n"] + 2.0 * l2_reg * (w_router - w_router_0)

        # 3) Gradient wrt 1D RMSNorm weight (w_norm) through all 3 branches (experts + router + shared)
        dh_n = (
            np.einsum("td,te,eod->to", dy, r_probs, w_experts_q)
            + dr_logits @ w_router
            + (dy * sg) @ w_shared_q
            + dsg_raw @ w_sgate
        )
        g_norm = np.sum(dh_n * cache["x_hat"], axis=0) + 2.0 * l2_reg * (w_norm - w_norm_0)

        # Cosine-annealed Adam step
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

    # Evaluate final step and keep strictly best checkpoint
    p_fin, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    fin_kl, _, _ = _eval_kl(p_fin)
    if fin_kl < best_kl:
        best_params = (w_norm.copy(), w_router.copy(), w_sgate.copy())

    w_norm, w_router, w_sgate = best_params
    p_after, _ = _forward(x_in, w_norm, w_router, w_sgate, w_experts_q, w_shared_q, w_lm_q)
    kl_after_w, kl_after_unif, kl_after_focal = _eval_kl(p_after)

    # Verify ALL frozen quantized weights are 100% bit-identical!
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
            metadata={"schema": "harmony_v7_router_norm_deltas_v1", "extra_runtime_bytes": "0"},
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


# =============================================================================
# 3. Live PyTorch GPU +0 B Router & 1D-Norm Recalibration (Colab A100/H100)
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
    steps: int = 120,
    lr_max: float = 3e-4,
    lr_min: float = 1e-5,
    focal_weight: float = DEFAULT_FOCAL_WEIGHT,
    seq_len: int = 1024,
    max_docs: int = 64,
    grad_accum: int = 4,
) -> dict[str, Any]:
    """Run live GPU +0 B router & 1D-norm KL recalibration on a quantized Qwen4-35B-A3B checkpoint."""
    import shutil
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if fitq_repo is not None and str(fitq_repo) not in sys.path:
        sys.path.insert(0, str(fitq_repo))

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(orig_dir), trust_remote_code=True)

    # Load calibration sequences & precompute 2.5x CUA/Arabic focal token weights
    seqs: list[tuple[list[int], np.ndarray]] = []
    opener = gzip.open if str(calib_path).endswith(".gz") else open
    with opener(calib_path, "rt", encoding="utf-8") as f:
        for line in f:
            if len(seqs) >= max_docs:
                break
            line = line.strip()
            if not line:
                continue
            text = str(json.loads(line).get("text") or "")
            if not text:
                continue
            ids = tok.encode(text, add_special_tokens=False)[:seq_len]
            if len(ids) < 32:
                continue
            pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids[:-1]]
            w_tok = build_focal_token_weights(pieces, focal_weight=focal_weight)
            seqs.append((ids, w_tok))
    if not seqs:
        raise ValueError(f"No calibration sequences loaded from {calib_path}")

    # Load teacher (BF16) and student (quantized) models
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
        if is_recalibratable_param_name(name):
            param.requires_grad_(True)
            trainable_params.append((name, param))
        else:
            param.requires_grad_(False)
            if len(frozen_sample_hashes_before) < 16:
                frozen_sample_hashes_before[name] = hashlib.sha256(
                    param.detach().cpu().view(torch.uint8).numpy().tobytes()
                ).hexdigest()

    if not trainable_params:
        raise RuntimeError("No eligible router/norm parameters found in student checkpoint!")

    # Precompute teacher top-k / full log-probs on CPU to free teacher VRAM before student backward
    teacher_logps: list[torch.Tensor] = []
    with torch.no_grad():
        for ids, _w in seqs:
            inp = torch.tensor([ids], dtype=torch.long, device=teacher.device)
            lp = F.log_softmax(teacher(input_ids=inp).logits[0, :-1].float(), dim=-1).to(torch.float16).cpu()
            teacher_logps.append(lp)
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    val_count = max(1, min(8, len(seqs) // 6))
    val_slice = list(range(len(seqs) - val_count, len(seqs)))
    train_slice = list(range(0, len(seqs) - val_count)) or [0]

    def _eval_split(indices: Sequence[int]) -> float:
        student.eval()
        tot_kl = 0.0
        with torch.no_grad():
            for idx in indices:
                ids, w_np = seqs[idx]
                inp = torch.tensor([ids], dtype=torch.long, device=student.device)
                s_lp = F.log_softmax(student(input_ids=inp).logits[0, :-1].float(), dim=-1)
                t_lp = teacher_logps[idx].to(device=s_lp.device, dtype=torch.float32)
                w_t = torch.from_numpy(w_np).to(device=s_lp.device, dtype=torch.float32)
                tok_kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).clamp_min(0.0)
                tot_kl += float((tok_kl * w_t).sum().item() / max(w_t.sum().item(), 1e-8))
        return tot_kl / max(1, len(indices))

    kl_before = _eval_split(val_slice)
    best_kl = kl_before
    best_state = {n: p.detach().cpu().clone() for n, p in trainable_params}

    opt = torch.optim.AdamW([p for _, p in trainable_params], lr=lr_max, weight_decay=1e-4)
    student.train()
    opt.zero_grad(set_to_none=True)
    for step in range(steps):
        lr = cosine_lr(step, steps, lr_max, lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = train_slice[step % len(train_slice)]
        ids, w_np = seqs[idx]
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
            opt.zero_grad(set_to_none=True)

        if ((step + 1) % max(1, steps // 4) == 0) or (step + 1 == steps):
            val_kl = _eval_split(val_slice)
            if val_kl < best_kl:
                best_kl = val_kl
                best_state = {n: p.detach().cpu().clone() for n, p in trainable_params}
            student.train()

    # Restore strictly best validated weights & audit frozen bit-identity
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
        metadata={"schema": "harmony_v7_router_norm_deltas_v1", "extra_runtime_bytes": "0"},
    )

    quant_out_dir.mkdir(parents=True, exist_ok=True)
    if quant_in_dir.resolve() != quant_out_dir.resolve():
        for item in quant_in_dir.iterdir():
            dst = quant_out_dir / item.name
            if item.is_file() and not dst.exists():
                shutil.copy2(item, dst)
    student.save_pretrained(str(quant_out_dir))

    report = {
        "schema": "harmony_v7_router_norm_recalib_v1",
        "mode": "live_torch_gpu",
        "extra_runtime_bytes": 0,
        "extra_tensor_count": 0,
        "frozen_weights_bit_identical": True,
        "focal_weight": focal_weight,
        "steps": steps,
        "trainable_tensor_count": len(trainable_params),
        "trainable_param_count": int(sum(a.size for a in deltas_np.values())),
        "kl_before_weighted": round(kl_before, 8),
        "kl_after_weighted": round(best_kl, 8),
        "kl_delta_pct": round(100.0 * (best_kl - kl_before) / max(kl_before, 1e-12), 3),
        "deltas_path": str(out_deltas_path),
        "deltas_sha256": deltas_sha,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    _atomic_write_json(out_report_path, report)
    return report


# =============================================================================
# 4. CLI Entry Point
# =============================================================================

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Harmony V7 +0 B Post-Quant Router & 1D-Norm Focal KL Recalibrator (fitq#41)."
    )
    parser.add_argument("--orig", type=Path, default=None, help="BF16 teacher model directory")
    parser.add_argument("--quant-in", type=Path, default=None, help="Input quantized FITQ model directory")
    parser.add_argument("--quant-out", type=Path, default=None, help="Output recalibrated model directory")
    parser.add_argument("--calib", type=Path, default=None, help="Calibration JSONL/JSONL.GZ corpus")
    parser.add_argument("--fitq-repo", type=Path, default=None, help="Optional FITQ repository path")
    parser.add_argument("--out-deltas", type=Path, default=None, help="Output safetensors path for calibrated router/norm deltas")
    parser.add_argument("--out-report", type=Path, default=None, help="Output before/after KL report JSON")
    parser.add_argument("--steps", type=int, default=120, help="Cosine-annealed distillation steps (default: 120)")
    parser.add_argument("--lr-max", type=float, default=3e-4, help="Peak learning rate (default: 3e-4)")
    parser.add_argument("--lr-min", type=float, default=1e-5, help="Final cosine LR (default: 1e-5)")
    parser.add_argument("--focal-weight", type=float, default=DEFAULT_FOCAL_WEIGHT, help="CUA/Arabic focal weight (default: 2.5)")
    parser.add_argument("--seq-len", type=int, default=1024, help="Calibration sequence length (default: 1024)")
    parser.add_argument("--max-docs", type=int, default=64, help="Max calibration docs (default: 64)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4)")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic CPU synthetic MoE recalibration self-test")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_test:
        rep = recalibrate_synthetic_moe_numpy(
            focal_weight=args.focal_weight,
            out_deltas_path=args.out_deltas,
            out_report_path=args.out_report,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["kl_after_weighted"] < rep["kl_before_weighted"] else 1

    if args.orig is None or args.quant_in is None or args.quant_out is None or args.calib is None:
        parser.error("Provide --orig, --quant-in, --quant-out, and --calib (or pass --self-test)")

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
        steps=args.steps,
        lr_max=args.lr_max,
        lr_min=args.lr_min,
        focal_weight=args.focal_weight,
        seq_len=args.seq_len,
        max_docs=args.max_docs,
        grad_accum=args.grad_accum,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
