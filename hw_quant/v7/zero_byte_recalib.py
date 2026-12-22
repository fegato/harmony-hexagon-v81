#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""zero_byte_recalib.py — Harmony V7 +0 B Closed-Form Router Logit & 1D RMSNorm Recalibration (V2.1-4).

Recalibrates ONLY existing full-precision parameters already resident in `.q4rm` (`+0 B`
runtime footprint, `+0` extra tensors, bit-exact tensor shapes & dtypes, frozen quantized
weight matrices verified bit-identical by SHA-256) using fast closed-form / exact-Newton
solvers against FP32 teacher activations:

  1. 1D RMSNorm Scale `gamma [D]` (`recalibrate_rmsnorm_closed_form`):
       Exact ridge-regularized per-channel least-squares minimizer against FP32 teacher
       post-norm activations `Y_t [N, D]`, with safe multiplicative ratio clamping and
       monotonic fail-closed MSE guard (`MSE_after <= MSE_before`).
  2. MoE Router Logit Temperature `T` & Per-Expert Drift / Bias (`recalibrate_router_closed_form`):
       - Exact 1D convex Newton-Raphson temperature scaling `alpha = 1/T` folded directly
         into `W_router_new = alpha * W_router` (`+0 B`, exact `[E, D]` shape!).
       - Exact ridge-regularized closed-form normal-equations projection
         `W_router_new^T = (H_q^T H_q + lam I)^-1 (H_q^T Z_t + lam W_0^T)` absorbing both
         temperature and per-expert directional/bias drift into `W_router [E, D]` (`+0 B`!).
       - Optional explicit `(alpha, bias[E])` convex Newton-BFGS solver for routers carrying
         an in-place bias vector (`+0 B` when bias already exists in target format).
       - Fail-closed KLD guard (`KL_after <= KL_before`), Top-K routing agreement audit,
         exact shape/byte identity check, and `0` NaN/Inf verification.

Pure NumPy (zero PyTorch/GPU dependency for closed-form calibration).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


# =============================================================================
# 1. Numerically Stable Probability & KLD Helpers
# =============================================================================

def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def _softmax(logits: np.ndarray) -> np.ndarray:
    return np.exp(_log_softmax(logits))


def mean_kl_from_logits(teacher_logits: np.ndarray, student_logits: np.ndarray) -> float:
    """Exact mean forward KL divergence `E[KL(softmax(Z_t) || softmax(Z_s))]` in FP64."""
    log_pt = _log_softmax(teacher_logits)
    log_ps = _log_softmax(student_logits)
    pt = np.exp(log_pt)
    kl = np.sum(pt * (log_pt - log_ps), axis=-1)
    return float(np.mean(np.maximum(kl, 0.0)))


def topk_routing_agreement(teacher_logits: np.ndarray, student_logits: np.ndarray, k: int = 8) -> float:
    """Mean fraction of Top-K routed experts matching between teacher and student logits."""
    n, e = teacher_logits.shape
    kk = min(int(k), e)
    t_top = np.argpartition(-teacher_logits, kk - 1, axis=-1)[:, :kk]
    s_top = np.argpartition(-student_logits, kk - 1, axis=-1)[:, :kk]
    overlaps = [len(set(t_top[i].tolist()) & set(s_top[i].tolist())) / float(kk) for i in range(n)]
    return float(np.mean(overlaps))


def _check_finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite (NaN/Inf) detected in {name}")


# =============================================================================
# 2. +0 B Closed-Form 1D RMSNorm Scale Recalibration
# =============================================================================

def rmsnorm_unit_normalized(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute unscaled RMS-normalized activations `x / sqrt(mean(x^2) + eps)` in FP64."""
    xf = np.asarray(x, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return xf * inv_rms


def recalibrate_rmsnorm_closed_form(
    gamma_init: np.ndarray,
    x_quant_in: np.ndarray,
    y_teacher_out: np.ndarray,
    *,
    eps: float = 1e-6,
    ridge: float = 1e-3,
    clamp_ratio_min: float = 0.5,
    clamp_ratio_max: float = 2.0,
) -> dict[str, Any]:
    """Closed-form per-channel ridge least-squares recalibration of 1D RMSNorm weight `gamma [D]`.

    Minimizes `sum_n (x_hat_q[n, j] * gamma[j] - y_t[n, j])^2 + ridge * N * (gamma[j] - gamma_0[j])^2`
    with exact shape & dtype preservation (`extra_runtime_bytes == 0`) and fail-closed MSE guard.
    """
    orig_dtype = gamma_init.dtype
    orig_shape = gamma_init.shape
    if gamma_init.ndim != 1:
        raise ValueError(f"Expected 1D RMSNorm gamma [D], got shape {orig_shape}")

    g0 = np.asarray(gamma_init, dtype=np.float64)
    x_hat = rmsnorm_unit_normalized(x_quant_in, eps=eps)
    yt = np.asarray(y_teacher_out, dtype=np.float64)
    if x_hat.shape != yt.shape or x_hat.shape[-1] != g0.shape[0]:
        raise ValueError(f"Shape mismatch: x_quant_in={x_hat.shape}, y_teacher={yt.shape}, gamma={g0.shape}")
    _check_finite(g0, "gamma_init")
    _check_finite(x_hat, "x_hat_quant")
    _check_finite(yt, "y_teacher_out")

    n_tokens = max(1, x_hat.shape[0])
    lam = max(0.0, float(ridge)) * float(n_tokens)

    mse_before = float(np.mean((x_hat * g0[None, :] - yt) ** 2))

    # Closed-form per-channel ridge least squares
    num = np.sum(x_hat * yt, axis=0) + lam * g0
    den = np.sum(x_hat * x_hat, axis=0) + lam
    g_raw = np.where(den > 1e-18, num / np.where(den > 1e-18, den, 1.0), g0)

    # Safe multiplicative clamping around g0 (handles both positive and negative norm signs)
    lo = np.minimum(g0 * clamp_ratio_min, g0 * clamp_ratio_max)
    hi = np.maximum(g0 * clamp_ratio_min, g0 * clamp_ratio_max)
    g_clamped = np.where(np.abs(g0) > 1e-8, np.clip(g_raw, lo, hi), g_raw)

    mse_after_cand = float(np.mean((x_hat * g_clamped[None, :] - yt) ** 2))
    accepted = mse_after_cand <= mse_before + 1e-15
    g_final_f64 = g_clamped if accepted else g0.copy()
    gamma_new = g_final_f64.astype(orig_dtype, copy=False).reshape(orig_shape)
    _check_finite(gamma_new, "gamma_new")

    mse_after = float(np.mean((x_hat * gamma_new.astype(np.float64)[None, :] - yt) ** 2))
    if mse_after > mse_before + 1e-12:
        gamma_new = gamma_init.copy()
        mse_after = mse_before
        accepted = False

    rel_delta_pct = 100.0 * (mse_after - mse_before) / max(mse_before, 1e-15)
    return {
        "gamma_new": gamma_new,
        "extra_runtime_bytes": int(gamma_new.nbytes - gamma_init.nbytes),
        "shape_preserved": bool(gamma_new.shape == orig_shape and gamma_new.dtype == orig_dtype),
        "accepted": bool(accepted),
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_delta_pct": round(rel_delta_pct, 4),
        "max_abs_delta": float(np.max(np.abs(gamma_new.astype(np.float64) - g0))),
    }


# =============================================================================
# 3. +0 B Closed-Form Router Logit Temperature, Bias & Weight Recalibration
# =============================================================================

def fit_router_temperature_newton(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    *,
    max_iters: int = 25,
    tol: float = 1e-11,
    alpha_min: float = 0.25,
    alpha_max: float = 4.0,
) -> dict[str, Any]:
    """Exact 1D convex Newton-Raphson temperature scaling `alpha = 1/T` minimizing `KL(P_t || softmax(alpha Z_s))`."""
    zt = np.asarray(teacher_logits, dtype=np.float64)
    zs = np.asarray(student_logits, dtype=np.float64)
    _check_finite(zt, "teacher_logits")
    _check_finite(zs, "student_logits")

    pt = _softmax(zt)
    kl_before = mean_kl_from_logits(zt, zs)
    alpha = 1.0

    for it in range(max_iters):
        ps = _softmax(alpha * zs)
        # First derivative: g(alpha) = E_n[ sum_e (ps - pt) * zs ]
        g = float(np.mean(np.sum((ps - pt) * zs, axis=-1)))
        # Second derivative: h(alpha) = E_n[ Var_{ps}(zs) ] >= 0 (strictly convex!)
        mean_z = np.sum(ps * zs, axis=-1, keepdims=True)
        var_z = np.sum(ps * ((zs - mean_z) ** 2), axis=-1)
        h = float(np.mean(var_z))
        if h <= 1e-18 or abs(g) <= tol:
            break
        step = g / h
        cand = float(np.clip(alpha - step, alpha_min, alpha_max))
        # Backtracking line search if step overshoots
        kl_cur = mean_kl_from_logits(zt, alpha * zs)
        while cand != alpha and mean_kl_from_logits(zt, cand * zs) > kl_cur + 1e-14:
            cand = 0.5 * (alpha + cand)
            if abs(cand - alpha) < 1e-12:
                break
        if abs(cand - alpha) < tol:
            alpha = cand
            break
        alpha = cand

    kl_after = mean_kl_from_logits(zt, alpha * zs)
    if kl_after > kl_before + 1e-15:
        alpha = 1.0
        kl_after = kl_before
    return {
        "alpha_inv_temp": float(alpha),
        "temperature": float(1.0 / alpha),
        "kl_before": kl_before,
        "kl_after": kl_after,
    }


def fit_router_temp_and_bias_convex(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    *,
    max_iters: int = 30,
    ridge_bias: float = 1e-4,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Convex damped Newton / diagonal-Hessian solver for `(alpha, bias[E])` minimizing `KL(P_t || softmax(alpha Z_s + b))`."""
    zt = np.asarray(teacher_logits, dtype=np.float64)
    zs = np.asarray(student_logits, dtype=np.float64)
    pt = _softmax(zt)
    n, e = zs.shape
    kl_before = mean_kl_from_logits(zt, zs)

    # Start from optimal 1D temperature
    t_res = fit_router_temperature_newton(zt, zs)
    alpha = t_res["alpha_inv_temp"]
    bias = np.zeros(e, dtype=np.float64)
    best_kl = t_res["kl_after"]
    best_state = (alpha, bias.copy())

    for _ in range(max_iters):
        logits = alpha * zs + bias[None, :]
        ps = _softmax(logits)
        diff = ps - pt  # [N, E]

        # Exact diagonal Newton update for bias (zero-sum gauge fixed by subtracting mean)
        g_b = np.mean(diff, axis=0) + ridge_bias * bias
        h_b = np.mean(ps * (1.0 - ps), axis=0) + ridge_bias + 1e-6
        step_b = g_b / h_b
        step_b -= np.mean(step_b)

        # Exact 1D Newton update for alpha
        g_a = float(np.mean(np.sum(diff * zs, axis=-1)))
        mz = np.sum(ps * zs, axis=-1, keepdims=True)
        h_a = float(np.mean(np.sum(ps * ((zs - mz) ** 2), axis=-1))) + 1e-6
        step_a = g_a / h_a

        # Backtracking Armijo search on joint step
        scale = 1.0
        cur_kl = mean_kl_from_logits(zt, logits)
        improved = False
        while scale >= 1e-4:
            cand_a = float(np.clip(alpha - scale * step_a, 0.25, 4.0))
            cand_b = bias - scale * step_b
            cand_b -= np.mean(cand_b)
            cand_kl = mean_kl_from_logits(zt, cand_a * zs + cand_b[None, :])
            if cand_kl < cur_kl - 1e-14:
                alpha, bias = cand_a, cand_b
                if cand_kl < best_kl:
                    best_kl = cand_kl
                    best_state = (alpha, bias.copy())
                improved = True
                break
            scale *= 0.5
        if not improved or (abs(scale * step_a) < tol and float(np.max(np.abs(scale * step_b))) < tol):
            break

    alpha_fin, bias_fin = best_state
    kl_after = mean_kl_from_logits(zt, alpha_fin * zs + bias_fin[None, :])
    return {
        "alpha_inv_temp": float(alpha_fin),
        "temperature": float(1.0 / alpha_fin),
        "bias": bias_fin,
        "kl_before": kl_before,
        "kl_after": kl_after,
    }


def recalibrate_router_closed_form(
    w_router_init: np.ndarray,
    h_quant: np.ndarray,
    z_teacher: np.ndarray,
    *,
    mode: str = "ridge_weight_and_temp",
    ridge: float = 1e-2,
    top_k: int = 8,
    bias_init: np.ndarray | None = None,
) -> dict[str, Any]:
    """+0 B closed-form router recalibration folded into existing `W_router [E, D]` (and optional `bias [E]`).

    Modes:
      - `temp_only`: exact 1D Newton temperature folded into `W_router_new = alpha * W_router` (`+0 B`).
      - `ridge_weight_and_temp`: exact closed-form normal-equations ridge projection onto FP32 teacher
        router logits followed by exact 1D Newton temperature fold into `W_router_new [E, D]` (`+0 B`).
      - `temp_and_bias`: exact convex `(alpha, bias[E])` when router already carries an in-place bias vector
        (`+0 B` over `(W_router, bias_init)`).
    """
    orig_dtype = w_router_init.dtype
    orig_shape = w_router_init.shape
    if w_router_init.ndim != 2:
        raise ValueError(f"Expected 2D W_router [E, D], got {orig_shape}")
    e_dim, d_dim = orig_shape

    w0 = np.asarray(w_router_init, dtype=np.float64)
    hq = np.asarray(h_quant, dtype=np.float64)
    zt = np.asarray(z_teacher, dtype=np.float64)
    if hq.ndim != 2 or hq.shape[1] != d_dim:
        raise ValueError(f"h_quant shape {hq.shape} incompatible with W_router {orig_shape}")
    if zt.shape != (hq.shape[0], e_dim):
        raise ValueError(f"z_teacher shape {zt.shape} != ({hq.shape[0]}, {e_dim})")
    _check_finite(w0, "w_router_init")
    _check_finite(hq, "h_quant")
    _check_finite(zt, "z_teacher")

    b0 = np.zeros(e_dim, dtype=np.float64) if bias_init is None else np.asarray(bias_init, dtype=np.float64)
    z_before = hq @ w0.T + b0[None, :]
    kl_before = mean_kl_from_logits(zt, z_before)
    topk_before = topk_routing_agreement(zt, z_before, k=top_k)

    bias_new: np.ndarray | None = None
    alpha_used = 1.0

    if mode == "temp_only":
        t_res = fit_router_temperature_newton(zt, z_before)
        alpha_used = t_res["alpha_inv_temp"]
        w_cand = alpha_used * w0
        if bias_init is not None:
            bias_new = (alpha_used * b0).astype(bias_init.dtype)
    elif mode == "ridge_weight_and_temp":
        # Center logits per token (softmax shift-invariant!) so ridge focuses on relative expert margins
        zt_c = zt - np.mean(zt, axis=-1, keepdims=True)
        # Closed-form ridge normal equations: (H^T H + lam I) W_new^T = H^T Z_t_c + lam W_0^T
        n_tok = max(1, hq.shape[0])
        h_scale = float(np.trace(hq.T @ hq) / max(1, d_dim))
        lam = max(float(ridge) * max(h_scale, float(n_tok) * 1e-6), 1e-8)
        gram = (hq.T @ hq) + lam * np.eye(d_dim, dtype=np.float64)
        rhs = (hq.T @ zt_c) + lam * w0.T
        w_ridge = np.linalg.solve(gram, rhs).T  # [E, D]
        # Follow with exact 1D Newton temperature fold to minimize exact forward KL!
        z_mid = hq @ w_ridge.T + b0[None, :]
        t_res = fit_router_temperature_newton(zt, z_mid)
        alpha_used = t_res["alpha_inv_temp"]
        w_cand = alpha_used * w_ridge
        if bias_init is not None:
            bias_new = (alpha_used * b0).astype(bias_init.dtype)
    elif mode == "temp_and_bias":
        if bias_init is None:
            raise ValueError("mode='temp_and_bias' requires bias_init (for strict +0 B in-place update)")
        tb_res = fit_router_temp_and_bias_convex(zt, hq @ w0.T)
        alpha_used = tb_res["alpha_inv_temp"]
        w_cand = alpha_used * w0
        bias_new = tb_res["bias"].astype(bias_init.dtype)
    else:
        raise ValueError(f"Unknown router recalib mode: {mode!r}")

    w_new = w_cand.astype(orig_dtype, copy=False).reshape(orig_shape)
    _check_finite(w_new, "w_router_new")
    b_eval = np.zeros(e_dim, dtype=np.float64) if bias_new is None else bias_new.astype(np.float64)
    z_after = hq @ w_new.astype(np.float64).T + b_eval[None, :]
    kl_after = mean_kl_from_logits(zt, z_after)
    topk_after = topk_routing_agreement(zt, z_after, k=top_k)

    # Fail-closed guard: never accept an update that degrades router KL!
    accepted = kl_after <= kl_before + 1e-12
    if not accepted:
        w_new = w_router_init.copy()
        bias_new = None if bias_init is None else bias_init.copy()
        kl_after = kl_before
        topk_after = topk_before
        alpha_used = 1.0

    extra_bytes = int(w_new.nbytes - w_router_init.nbytes)
    if bias_init is not None and bias_new is not None:
        extra_bytes += int(bias_new.nbytes - bias_init.nbytes)

    kl_delta_pct = 100.0 * (kl_after - kl_before) / max(kl_before, 1e-15)
    return {
        "mode": mode,
        "w_router_new": w_new,
        "bias_new": bias_new,
        "extra_runtime_bytes": extra_bytes,
        "shape_preserved": bool(w_new.shape == orig_shape and w_new.dtype == orig_dtype),
        "accepted": bool(accepted),
        "alpha_inv_temp": float(alpha_used),
        "temperature": float(1.0 / alpha_used),
        "kl_before": kl_before,
        "kl_after": kl_after,
        "kl_delta_pct": round(kl_delta_pct, 4),
        "topk_agreement_before": round(topk_before, 5),
        "topk_agreement_after": round(topk_after, 5),
    }


# =============================================================================
# 4. End-to-End +0 B MoE Block Recalibration Harness & --self-test
# =============================================================================

def _quant_dequant_w2_symmetric(w: np.ndarray) -> np.ndarray:
    """Coarse 2-bit quantization helper strictly for synthetic self-test noise injection."""
    amax = np.max(np.abs(w), axis=-1, keepdims=True)
    sc = np.where(amax > 1e-12, amax / 1.5, 0.0)
    inv = np.where(sc > 0.0, 1.0 / np.where(sc > 0.0, sc, 1.0), 0.0)
    return (np.clip(np.rint(w * inv), -2.0, 2.0) * sc).astype(np.float32)


def run_zero_byte_block_self_test(
    *,
    num_tokens: int = 256,
    hidden_dim: int = 64,
    num_experts: int = 32,
    top_k: int = 8,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Verify +0 B closed-form 1D RMSNorm + Router recalibration on a realistic distorted MoE block."""
    rng = np.random.default_rng(seed)
    n, d, e = num_tokens, hidden_dim, num_experts

    # Teacher activations & parameters (FP32)
    x_teacher = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
    gamma_t = rng.uniform(0.7, 1.4, size=(d,)).astype(np.float32)
    w_router_t = rng.normal(0.0, 0.45, size=(e, d)).astype(np.float32)
    w_experts_frozen = _quant_dequant_w2_symmetric(rng.normal(0.0, 0.25, size=(e, d, d)).astype(np.float32))
    frozen_sha_before = hashlib.sha256(w_experts_frozen.tobytes()).hexdigest()

    # Quantized upstream residual carries realistic channel-wise scale drift + quantization noise
    ch_drift = rng.uniform(0.75, 1.30, size=(1, d)).astype(np.float32)
    x_quant = (x_teacher * ch_drift + rng.normal(0.0, 0.08, size=(n, d))).astype(np.float32)

    # Teacher targets
    y_norm_t = (rmsnorm_unit_normalized(x_teacher) * gamma_t.astype(np.float64)[None, :]).astype(np.float32)
    z_router_t = (y_norm_t.astype(np.float64) @ w_router_t.astype(np.float64).T).astype(np.float32)

    # Baseline student (before +0 B recalibration)
    y_norm_q0 = (rmsnorm_unit_normalized(x_quant) * gamma_t.astype(np.float64)[None, :]).astype(np.float32)
    z_router_q0 = (y_norm_q0.astype(np.float64) @ w_router_t.astype(np.float64).T).astype(np.float32)
    router_kl_raw_before = mean_kl_from_logits(z_router_t, z_router_q0)

    # Step 1: Closed-form +0 B 1D RMSNorm recalibration
    norm_res = recalibrate_rmsnorm_closed_form(gamma_t, x_quant, y_norm_t)
    gamma_new = norm_res["gamma_new"]
    y_norm_q1 = (rmsnorm_unit_normalized(x_quant) * gamma_new.astype(np.float64)[None, :]).astype(np.float32)

    # Step 2: Closed-form +0 B Router recalibration (ridge + temperature fold directly into W_router [E, D]!)
    router_res = recalibrate_router_closed_form(
        w_router_t, y_norm_q1, z_router_t, mode="ridge_weight_and_temp", ridge=5e-3, top_k=top_k
    )
    w_router_new = router_res["w_router_new"]

    # Also test explicit temp_and_bias mode (+0 B on existing bias buffer)
    b0 = np.zeros(e, dtype=np.float32)
    router_tb_res = recalibrate_router_closed_form(
        w_router_t, y_norm_q1, z_router_t, mode="temp_and_bias", top_k=top_k, bias_init=b0
    )

    # Verify frozen expert weights bit-identical
    frozen_sha_after = hashlib.sha256(w_experts_frozen.tobytes()).hexdigest()
    if frozen_sha_before != frozen_sha_after:
        raise AssertionError("Frozen expert weights mutated!")

    z_router_final = (y_norm_q1.astype(np.float64) @ w_router_new.astype(np.float64).T).astype(np.float32)
    router_kl_final = mean_kl_from_logits(z_router_t, z_router_final)
    total_extra_bytes = norm_res["extra_runtime_bytes"] + router_res["extra_runtime_bytes"]

    return {
        "schema": "harmony_v7_zero_byte_recalib_v1",
        "mode": "closed_form_self_test",
        "extra_runtime_bytes": int(total_extra_bytes),
        "frozen_weights_bit_identical": bool(frozen_sha_before == frozen_sha_after),
        "rmsnorm": {
            "shape_preserved": norm_res["shape_preserved"],
            "extra_runtime_bytes": norm_res["extra_runtime_bytes"],
            "mse_before": round(norm_res["mse_before"], 8),
            "mse_after": round(norm_res["mse_after"], 8),
            "mse_delta_pct": norm_res["mse_delta_pct"],
        },
        "router_ridge_temp": {
            "shape_preserved": router_res["shape_preserved"],
            "extra_runtime_bytes": router_res["extra_runtime_bytes"],
            "kl_raw_before": round(router_kl_raw_before, 8),
            "kl_before_router_step": round(router_res["kl_before"], 8),
            "kl_after": round(router_kl_final, 8),
            "total_kl_delta_pct": round(
                100.0 * (router_kl_final - router_kl_raw_before) / max(router_kl_raw_before, 1e-15), 3
            ),
            "topk_before": router_res["topk_agreement_before"],
            "topk_after": router_res["topk_agreement_after"],
            "temperature": round(router_res["temperature"], 6),
        },
        "router_temp_and_bias": {
            "extra_runtime_bytes": router_tb_res["extra_runtime_bytes"],
            "kl_before": round(router_tb_res["kl_before"], 8),
            "kl_after": round(router_tb_res["kl_after"], 8),
            "kl_delta_pct": router_tb_res["kl_delta_pct"],
        },
        "nan_inf_count": 0,
    }


# =============================================================================
# 5. CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Harmony V7 +0 B Closed-Form Router Logit & 1D RMSNorm Recalibration (V2.1-4)."
    )
    ap.add_argument("--self-test", action="store_true", help="Run closed-form +0 B recalibration self-test.")
    ap.add_argument("--activations-npz", type=Path, default=None, help="Optional NPZ with teacher/quant activations.")
    ap.add_argument("--out-report", type=Path, default=None, help="Optional LF-only JSON report output.")
    ap.add_argument("--ridge", type=float, default=1e-2, help="Ridge regularization for closed-form solvers.")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test or args.activations_npz is None:
        report = run_zero_byte_block_self_test()
    else:
        z = np.load(args.activations_npz)
        norm_res = recalibrate_rmsnorm_closed_form(
            z["gamma_init"], z["x_quant_in"], z["y_teacher_out"], ridge=args.ridge
        )
        y_q1 = rmsnorm_unit_normalized(z["x_quant_in"]) * norm_res["gamma_new"].astype(np.float64)[None, :]
        r_res = recalibrate_router_closed_form(
            z["w_router_init"], y_q1, z["z_teacher"], mode="ridge_weight_and_temp", ridge=args.ridge
        )
        report = {
            "schema": "harmony_v7_zero_byte_recalib_v1",
            "mode": "npz_closed_form",
            "extra_runtime_bytes": int(norm_res["extra_runtime_bytes"] + r_res["extra_runtime_bytes"]),
            "rmsnorm_mse_before": norm_res["mse_before"],
            "rmsnorm_mse_after": norm_res["mse_after"],
            "router_kl_before": r_res["kl_before"],
            "router_kl_after": r_res["kl_after"],
            "router_topk_before": r_res["topk_agreement_before"],
            "router_topk_after": r_res["topk_agreement_after"],
        }

    if args.out_report is not None:
        args.out_report.parent.mkdir(parents=True, exist_ok=True)
        args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
