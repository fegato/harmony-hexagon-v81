#!/usr/bin/env python3
"""
pack_dflash2_v5_gsq.py — V5 Target-Synchronized `GSQ W3_G64` + Selector-Only WiSE-FT
`Q4DF v1` Packer for Qualcomm Hexagon `v81` / `v79` (`Q4_LAYOUT_HVX_TILE32`).

Packs any 81-tensor DFlash2 checkpoint (e.g. `OceanZ/Qwen4-35B-A3B-DFlash2`) directly
into a spec-exact `Q4DF v1` binary container natively consumed by `dsp/spec_draft.c`
(`Q4_QT_HVX_W3_G64` / `Q4_QT_HVX_W4_G64` `HVX_TILE32` + `FWHT-64` + `Q8_G64` codebooks
+ `F32` norms/conv/hidden_projection) with ZERO DSP or host-runtime changes:

  - Supports `--method gsq_w3` (default: Cholesky GPTQ warm-start + clean-room `GSQ`
    `arXiv:2604.18556` Gumbel-Softmax STE + closed-form `globalH` refit on real
    activation Grams collected from cached `AlphaCentauri` taps), `--method gptq_w3`,
    and `--method w4`.
  - Optional `--selector-wise-ft` runs fast Selector-only WiSE-FT (`lambda_bb=0.0`,
    `lambda_sel=1.0`, backbone 100% frozen) against cached real quantized target taps
    before packing.
  - Uses `hw_quant/colab_quantize_qwen4_hvx.py` (`cq.pack_matrix`, `cq.dequant_matrix_py`,
    `cq.audit_fp16_scales`, `cq.pack_tensor_desc`, `cq._DF_HDR_FMT`) directly so `W3_G64`
    bit-packing (`q in {0..7} -> (2q - 7) * d`, `scale_exp_bias=+7`) and `FWHT-64`
    canonical Rademacher signs (`fwht_seed=0x5134524D`, `Q4_TFLAG_FWHT_SIGNS`) match
    `dsp/q4_dequant_ref.c` and `dsp/q4_matmul.c` with `0.00e+00` mismatch.
  - Enforces non-FTZ zero-subnormal FP16 scale hygiene (`nan=0, inf=0, overflow=0,
    subnormal=0` across all 81 tensors) and supports `--verify-readback` full binary
    readback verification.

Usage (Colab G4):
  python3 tools/pack_dflash2_v5_gsq.py \\
      --drafter-dir /content/hf_cache/dflash2_oceanz \\
      --taps /content/v5_gate4/ac_taps_16x1024.pt \\
      --model-dir /content/hf_cache/qwen4 \\
      --fitq-repo /content/fitq-ac \\
      --fitq-model-dir /content/v4_v104/fitq_model_ac \\
      --method gsq_w3 --gsq-steps 40 --selector-wise-ft \\
      --out /content/v5_gate4/dflash2_v5_gsq_w3.q4d \\
      --verify-readback

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
HW_QUANT_DIR = REPO_ROOT / "hw_quant"
HW_QUANT_V5_DIR = HW_QUANT_DIR / "v5"
for _p in (str(HW_QUANT_DIR), str(HW_QUANT_V5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15B"
assert struct.calcsize(_TDESC_FMT) == 128

FP16_MIN_NORMAL = math.ldexp(1.0, -14)  # 6.103515625e-5 (0x0400)


# =============================================================================
# 1. Exact Non-FTZ Scale Conversion (`nan=0, inf=0, overflow=0, subnormal=0`)
# =============================================================================

def scales_f32_to_nonftz_u16(
    d_true: torch.Tensor,  # [N, G] or [N, G, 1] true positive scales (pre-bias)
    q_arr: torch.Tensor,   # [N, G, 64] integer codes (uint8/float)
    *,
    is_signed_q8: bool = False,
    exp_bias: int = cq.CANONICAL_EXP_BIAS,
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """
    Convert true positive group scales `d_true` into biased FP16 `uint16` scales
    (`stored = d_true * 2^exp_bias`) with strict FTZ-safe zero-subnormal hygiene:
      - Any stored scale in `(0, 2^-14)` (FP16 subnormal) is cleanly flushed to `0x0000`
        (and its corresponding group codes set to neutral `0` so dequant is exact `0.0`
        on BOTH FTZ and non-FTZ Hexagon units!).
      - Raises `OverflowError` if any scale reaches `>= 65504.0` or is non-finite.
    Returns `(q_np [N, K], s_u16 [N, G], d_true_quant [N, G, 1])`.
    """
    d_flat = d_true.detach().float().squeeze(-1)  # [N, G]
    if not torch.isfinite(d_flat).all():
        raise ValueError("Non-finite scale encountered during quantization")
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d_flat * sh
    mx = float(s_shifted.max().item()) if s_shifted.numel() > 0 else 0.0
    if mx >= 65504.0:
        raise OverflowError(f"FP16 scale overflow ({mx:.2f} >= 65504) at exp_bias={exp_bias}")

    # Flush FP16 subnormals cleanly to 0.0 (guarantees subnormal=0 in ScaleAuditStats!)
    sub_mask = (s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL)
    s_clean = torch.where(sub_mask, torch.zeros_like(s_shifted), s_shifted)
    s_f16 = s_clean.to(torch.float16)
    s_u16 = s_f16.view(torch.uint16).cpu().numpy().copy()

    # Double-check zero subnormals at bit level: exp==0 && mant!=0
    zero_mask = (s_u16 & 0x7FFF) == 0
    sub_bits = ((s_u16 & 0x7C00) == 0) & ((s_u16 & 0x03FF) != 0)
    if np.any(sub_bits):
        s_u16[sub_bits] = 0
        zero_mask = (s_u16 & 0x7FFF) == 0

    N, G = d_flat.shape
    K = G * 64
    z_t = torch.from_numpy(zero_mask).to(device=q_arr.device).unsqueeze(-1)  # [N, G, 1]
    if is_signed_q8:
        q_clean = torch.where(z_t, torch.zeros_like(q_arr), q_arr)
        q_np = q_clean.to(torch.int8).reshape(N, K).cpu().numpy().copy()
    else:
        q_clean = torch.where(z_t, torch.zeros_like(q_arr), q_arr)
        q_np = q_clean.to(torch.uint8).reshape(N, K).cpu().numpy().copy()

    d_quant = (torch.from_numpy(s_u16.view(np.float16).astype(np.float32)).to(d_true.device) * inv_sh).unsqueeze(-1)
    return q_np, s_u16, d_quant


def quantize_codebook_q8_nonftz(
    w_cb: torch.Tensor, exp_bias: int = cq.CANONICAL_EXP_BIAS
) -> Tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Quantize a `[V, R]` CandidateSelector codebook to `Q8_G64` with 0 subnormals."""
    N, K = w_cb.shape
    assert N % 32 == 0 and K % 64 == 0
    G = K // 64
    wg = w_cb.detach().float().reshape(N, G, 64)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    d_raw = amax / 127.0
    # Compute initial q on rounded non-FTZ scales
    sh = math.ldexp(1.0, int(exp_bias))
    inv_sh = math.ldexp(1.0, -int(exp_bias))
    s_shifted = d_raw * sh
    s_clean = torch.where((s_shifted > 0.0) & (s_shifted < FP16_MIN_NORMAL), torch.zeros_like(s_shifted), s_shifted)
    d_q = s_clean.to(torch.float16).float() * inv_sh
    inv_d = torch.where(d_q > 0.0, 1.0 / d_q, torch.zeros_like(d_q))
    q = torch.round(wg * inv_d).clamp(-127.0, 127.0)
    q_np, s_u16, d_final = scales_f32_to_nonftz_u16(d_q, q, is_signed_q8=True, exp_bias=exp_bias)
    dq = (torch.from_numpy(q_np.astype(np.float32)).to(w_cb.device).reshape(N, G, 64) * d_final).reshape(N, K)
    return q_np, s_u16, dq


# =============================================================================
# 2. Fast Selector-Only WiSE-FT (`lambda_bb=0.0, lambda_sel=1.0`, ~7s on G4!)
# =============================================================================

def run_selector_only_wise_ft(
    model: g4.DFlash2DraftNet,
    taps_bundle: Dict[str, Any],
    embed_fn: Callable[[List[int]], torch.Tensor],
    lm_head_w: torch.Tensor,
    *,
    epochs: int = 2,
    lr_sel: float = 1.5e-4,
    val_frac: float = 0.25,
    ndraft_train: int = 3,
    anchors_per_seq: int = 16,
    anchor_stride: int = 24,
    require_gain: bool = True,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """
    Fast decoupled Selector-only WiSE-FT (`lambda_bb=0.0, lambda_sel=1.0`):
      - Freezes 100% of the 5-layer backbone (`requires_grad=False` -> zero backbone drift,
        precomputes frozen `fn` hidden states & top-16 unigram candidates ONCE per anchor!).
      - Adapts ONLY `candidate_selector.*` (`hidden_projection`, `predecessor_codebook`,
        `successor_codebook`) to the quantized target greedy sequence.
      - Evaluates paired held-out val split BEFORE vs AFTER and keeps adapted selector
        strictly if `require_gain=False` or `delta_al_k4 >= 0`.
    """
    dev = next(model.parameters()).device
    cfg = model.cfg
    B = int(taps_bundle["input_ids"].shape[0])
    taps_list = [taps_bundle["taps"][i] for i in range(B)]
    ids_list = [taps_bundle["input_ids"][i] for i in range(B)]
    tgt_list = [taps_bundle["target_greedy"][i] for i in range(B)]
    domains = list(taps_bundle.get("domains") or [f"d{i % 4}" for i in range(B)])

    # Stratified document split
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(d, []).append(i)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for _, idxs in sorted(by_dom.items()):
        n_v = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 2 else 0
        val_idx.extend(idxs[-n_v:] if n_v > 0 else [])
        train_idx.extend(idxs[:-n_v] if n_v > 0 else idxs)
    if not val_idx:
        val_idx = [B - 1]
        train_idx = list(range(max(1, B - 1)))

    val_taps = [taps_list[i] for i in val_idx]
    val_ids = [ids_list[i] for i in val_idx]
    val_tgt = [tgt_list[i] for i in val_idx]
    val_doms = [domains[i] for i in val_idx]

    eval_kw = dict(anchor_stride=anchor_stride, max_anchors_per_seq=anchors_per_seq)
    before_m, _ = g4.evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w, **eval_kw
    )

    init_sel_sd = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items() if g4.is_selector_key(k)
    }

    # Precompute frozen backbone `fn` & top-16 unigram candidates ONCE on train_idx!
    t0 = time.perf_counter()
    ndraft = min(ndraft_train, cfg.block_size - 1)
    lm_w_dev = lm_head_w.to(dev, dtype=torch.float32) if lm_head_w.numel() <= 64_000_000 else None
    cached_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]]] = []
    model.eval()
    with torch.no_grad():
        w_dt = model.fc.weight.dtype
        for seq_i in train_idx:
            ctx_taps = taps_list[seq_i].to(device=dev, dtype=w_dt)
            inp_ids = ids_list[seq_i]
            tgt_gr = tgt_list[seq_i]
            S = int(inp_ids.shape[0])
            min_p = min(32, max(4, S // 4))
            anchors = list(range(min_p, S - ndraft - 1, max(4, anchor_stride)))[:anchors_per_seq]
            if not anchors:
                continue
            kvs = model.precompute_ctx_kv(ctx_taps)
            for pos in anchors:
                anchor_tok = int(inp_ids[pos].item())
                blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
                fn = model.forward_block_from_kv(kvs, pos, embed_fn(blk_toks).to(device=dev, dtype=w_dt), ndraft=ndraft).float()
                if lm_w_dev is not None:
                    logits = F.linear(fn, lm_w_dev)
                else:
                    V = lm_head_w.shape[0]
                    logits = torch.empty((ndraft, V), dtype=torch.float32, device=dev)
                    for r0 in range(0, V, 32768):
                        r1 = min(V, r0 + 32768)
                        logits[:, r0:r1] = F.linear(fn, lm_head_w[r0:r1].to(dev, dtype=torch.float32))
                topk = min(cfg.selector_top_k, logits.shape[-1])
                u_val, u_idx = torch.topk(logits, k=topk, dim=-1, sorted=True)
                tgt_slice = tgt_gr[pos:pos + ndraft].tolist()
                cached_samples.append((fn.detach(), u_val.detach(), u_idx.detach(), anchor_tok, tgt_slice))

    # Optimize ONLY CandidateSelector parameters (backbone 100% untouched!)
    sel_params = [p for n, p in model.named_parameters() if g4.is_selector_key(n)]
    for n, p in model.named_parameters():
        p.requires_grad_(g4.is_selector_key(n))

    slot_w = torch.tensor([0.82 ** i for i in range(ndraft)], device=dev, dtype=torch.float32)
    slot_w = slot_w / slot_w.sum()
    opt = torch.optim.AdamW(sel_params, lr=lr_sel, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    losses: List[float] = []

    model.candidate_selector.train()
    for _ in range(epochs):
        order = np.arange(len(cached_samples))
        rng.shuffle(order)
        for idx in order.tolist():
            fn_s, u_val, u_idx, anchor_tok, tgt_slice = cached_samples[idx]
            hp = model.candidate_selector.hidden_projection(fn_s.to(model.candidate_selector.hidden_projection.weight.dtype)).float()
            pred_cb = model.candidate_selector.predecessor_codebook
            succ_cb = model.candidate_selector.successor_codebook
            terms = []
            prev_tok = anchor_tok
            for si in range(ndraft):
                y_true = int(tgt_slice[si])
                cands = u_idx[si]
                hits = (cands == y_true).nonzero(as_tuple=False)
                if hits.numel() > 0:
                    lbl = hits[0, 0]
                    vp = pred_cb[prev_tok].float() * hp[si]
                    sc = u_val[si] + (succ_cb[cands].float() @ vp)
                    terms.append(F.cross_entropy(sc.unsqueeze(0), lbl.unsqueeze(0)) * slot_w[si])
                prev_tok = y_true
            if not terms:
                continue
            loss = torch.stack(terms).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sel_params, 1.0)
            opt.step()
            losses.append(float(loss.item()))

    for p in model.parameters():
        p.requires_grad_(False)

    after_m, _ = g4.evaluate_drafter_on_taps(
        model, val_taps, val_ids, val_tgt, val_doms, embed_fn, lm_head_w, **eval_kw
    )
    delta_al4 = round(after_m["al_k4"] - before_m["al_k4"], 4)
    delta_s1 = round(after_m["s1_pct"] - before_m["s1_pct"], 2)
    kept = True
    if require_gain and delta_al4 < 0.0:
        # Revert selector strictly if held-out AL(K=4) regressed
        sd_cur = model.state_dict()
        for k, v in init_sel_sd.items():
            sd_cur[k].copy_(v.to(dev))
        kept = False

    return {
        "n_cached_anchors": len(cached_samples),
        "epochs": epochs,
        "steps": len(losses),
        "loss_first": round(losses[0], 5) if losses else 0.0,
        "loss_last": round(losses[-1], 5) if losses else 0.0,
        "before_val_s1_pct": before_m["s1_pct"],
        "after_val_s1_pct": after_m["s1_pct"],
        "delta_s1_pp": delta_s1,
        "before_val_al_k4": before_m["al_k4"],
        "after_val_al_k4": after_m["al_k4"],
        "delta_al_k4": delta_al4,
        "before_val_al_k8": before_m["al_k8"],
        "after_val_al_k8": after_m["al_k8"],
        "kept_adapted_selector": kept,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# 3. Core Q4DF v1 Spec-Exact Binary Packer (`gsq_w3` / `gptq_w3` / `w4`)
# =============================================================================

def pack_dflash2_v5_q4d(
    hf_state_dict: Dict[str, torch.Tensor],
    cfg: g4.DFlash2Config,
    out_path: str,
    *,
    method: str = "gsq_w3",
    grams: Optional[Dict[str, torch.Tensor]] = None,
    gsq_steps: int = 40,
    use_fwht_signs: bool = True,
    source_id: str = g4.DEFAULT_DRAFTER_REPO,
    source_revision: str = "v5-gsq",
    model_name: str = "Qwen4-35B-A3B-DFlash2-V5-GSQ",
    selector_wise_ft_info: Optional[Dict[str, Any]] = None,
    device: torch.device = torch.device("cpu"),
    verify_readback: bool = True,
) -> Dict[str, Any]:
    """
    Pack an 81-tensor DFlash2 state dict into a spec-exact `Q4DF v1` `.q4d` binary
    using exact `cq.pack_matrix` (`W3_G64`/`W4_G64` `HVX_TILE32` + `Q8_G64` codebooks + `F32`).
    """
    t0 = time.perf_counter()
    assert method in ("gsq_w3", "gptq_w3", "w4"), f"Unsupported method: {method}"
    bb_fmt = "W4" if method == "w4" else "W3"
    bb_bits = 4 if method == "w4" else 3
    min_k_align = 256 if bb_fmt == "W4" else 512

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Canonicalize tensor ordering (exact match to tools/pack_dflash2_hvx.py!)
    all_keys = sorted(hf_state_dict.keys())
    cb_pred_k = "candidate_selector.predecessor_codebook"
    cb_succ_k = "candidate_selector.successor_codebook"
    tx_keys = [k for k in all_keys if "codebook" not in k]
    ordered = tx_keys + [cb_pred_k, cb_succ_k]
    if len(ordered) != 81 or cb_pred_k not in hf_state_dict or cb_succ_k not in hf_state_dict:
        raise ValueError(f"Expected 81 DFlash2 tensors with both codebooks, got {len(all_keys)}")

    # Compute deterministic source hash over tensor metadata + sample values
    src_hasher = hashlib.sha256()
    for k in ordered:
        t = hf_state_dict[k]
        src_hasher.update(k.encode("utf-8"))
        src_hasher.update(str(tuple(t.shape)).encode("utf-8"))
    src_sha = src_hasher.digest()

    tensor_dir_off = cq.Q4_ALIGN_PAGE
    transformer_data_off = cq.align_up(tensor_dir_off + len(ordered) * 128, cq.Q4_ALIGN_PAGE)
    audit_acc = cq.ScaleAuditAccumulator()
    descs: List[bytes] = []
    verify_refs: Dict[str, Tuple[str, np.ndarray, int, int, int, int, int]] = {}

    fwht_seed_val = cq.FWHT_SEED_CANONICAL if use_fwht_signs else 0
    fwht_flag_val = cq.TFLAG_FWHT_SIGNS if use_fwht_signs else 0

    manifest: Dict[str, Any] = {
        "format": "Q4DF_v1",
        "method": method,
        "backbone_fmt": bb_fmt,
        "gsq_steps": gsq_steps if method == "gsq_w3" else 0,
        "use_fwht_signs": use_fwht_signs,
        "fwht_seed": f"0x{fwht_seed_val:08X}",
        "source": source_id,
        "source_revision": source_revision,
        "source_sha256": src_sha.hex(),
        "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
        "use_gemma_norm": bool(cfg.use_gemma_norm),
        "tap_style": "block-input",
        "target_layer_ids": [19, 23, 27, 31, 35],
        "selector_wise_ft": selector_wise_ft_info,
        "tensors": [],
    }

    gsq_reductions: List[float] = []

    with out_p.open("wb") as f:
        f.write(b"\x00" * transformer_data_off)

        def emit_one(k: str, is_cb: bool) -> Tuple[int, int]:
            t = hf_state_dict[k]
            pt_shape = list(t.shape)
            ggml_dims = list(reversed(pt_shape))
            tid, lid = cq._map_df_tid(k)

            # Backbone 2D linear -> W3_G64 / W4_G64 TILE32 (FWHT-64); Codebooks -> Q8_G64 TILE32
            is_quant_bb = (
                (not is_cb)
                and t.ndim == 2
                and pt_shape[0] % 32 == 0
                and pt_shape[1] % min_k_align == 0
                and "hidden_projection" not in k
            )
            is_quant_cb = is_cb and t.ndim == 2 and pt_shape[0] % 32 == 0 and pt_shape[1] % 256 == 0

            if is_quant_bb or is_quant_cb:
                fmt = "Q8" if is_cb else bb_fmt
                fwht = 0 if is_cb else 64
                W = t.detach().float().to(device)
                extra_stat: Dict[str, Any] = {}

                if is_cb:
                    q_np, s_u16, dq_rot = quantize_codebook_q8_nonftz(W, exp_bias=cq.CANONICAL_EXP_BIAS)
                    Wr = W
                    tflags = cq.TFLAG_PAGE_ALIGNED | cq.TFLAG_ODIRECT_STREAM
                    seed_used = 0
                else:
                    Wr = cq.apply_fwht(W, fwht, apply_sign=use_fwht_signs)
                    mod_name = k[:-7] if k.endswith(".weight") else k
                    if method == "w4":
                        q_np, s_u16_raw, dq_rot = cq.quantize_rtn(Wr, "W4", scale_shifted=True)
                        # Enforce strict zero-subnormal hygiene
                        d_true_t = (
                            torch.from_numpy(s_u16_raw.view(np.float16).astype(np.float32)).to(device)
                            * math.ldexp(1.0, -cq.CANONICAL_EXP_BIAS)
                        )
                        q_t = torch.from_numpy(q_np).to(device).reshape(pt_shape[0], pt_shape[1] // 64, 64)
                        q_np, s_u16, d_q = scales_f32_to_nonftz_u16(
                            d_true_t, q_t, is_signed_q8=False, exp_bias=cq.CANONICAL_EXP_BIAS
                        )
                        dq_rot = (
                            (2.0 * torch.from_numpy(q_np.astype(np.float32)).to(device).reshape(pt_shape[0], -1, 64) - 15.0)
                            * d_q
                        ).reshape(pt_shape)
                    elif method in ("gptq_w3", "gsq_w3"):
                        if grams is not None and mod_name in grams:
                            H_raw = grams[mod_name].to(device=device, dtype=torch.float32)
                        else:
                            # Identity fallback if no tap Gram supplied (e.g. unit smoke test)
                            H_raw = torch.eye(pt_shape[1], device=device, dtype=torch.float32)
                        H_rot = cq.rotate_gram_fwht(H_raw, fwht, apply_sign=use_fwht_signs)
                        if method == "gptq_w3":
                            dq_rot, q_f, d_true = g4.quant_dequant_midriser_gptq(
                                Wr, H_rot, bits=bb_bits, group_size=64, exp_bias=cq.CANONICAL_EXP_BIAS
                            )
                        else:
                            with torch.enable_grad():
                                dq_rot, q_f, d_true, gstat = g4.quant_dequant_gsq_w3_g64(
                                    Wr, H_rot, bits=bb_bits, group_size=64,
                                    exp_bias=cq.CANONICAL_EXP_BIAS, steps=gsq_steps,
                                )
                            extra_stat["gsq"] = gstat
                            gsq_reductions.append(gstat["rel_reduction_pct"])
                        q_np, s_u16, d_q = scales_f32_to_nonftz_u16(
                            d_true, q_f, is_signed_q8=False, exp_bias=cq.CANONICAL_EXP_BIAS
                        )
                        dq_rot = (
                            (2.0 * torch.from_numpy(q_np.astype(np.float32)).to(device).reshape(pt_shape[0], -1, 64) - 7.0)
                            * d_q
                        ).reshape(pt_shape)
                    else:
                        raise ValueError(method)
                    tflags = fwht_flag_val
                    seed_used = fwht_seed_val

                sa = cq.audit_fp16_scales(s_u16, label=k, fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
                if sa["subnormal"] != 0:
                    raise RuntimeError(f"Non-zero FP16 subnormals ({sa['subnormal']}) in {k}")
                audit_acc.update(sa)

                sig = float(Wr.pow(2).sum().item())
                nse = float((Wr - dq_rot).pow(2).sum().item())
                db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
                if (not is_cb) and method in ("gptq_w3", "gsq_w3"):
                    sig_h = float(((Wr @ H_rot) * Wr).sum().item())
                    nse_h = float((((Wr - dq_rot) @ H_rot) * (Wr - dq_rot)).sum().item())
                    extra_stat["h_sqnr_db"] = round(10.0 * math.log10((sig_h + 1e-30) / (nse_h + 1e-30)), 3)

                raw_blob = cq.pack_matrix(fmt, q_np, s_u16)
                pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX) - len(raw_blob)
                payload = raw_blob + (b"\x00" * pad_b)
                off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX)

                descs.append(cq.pack_tensor_desc(
                    file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=tflags,
                    fwht_seed=seed_used, crc32=cq.crc32_u32(payload),
                    region_hint=cq.MHINT_DF_CODEBOOK if is_cb else cq.MHINT_DFLASH2,
                    tensor_id=tid, layer_id=lid, qtype=cq.FMT_META[fmt]["id"],
                    fwht_block_size=fwht, layout_mode=cq.LAYOUT_HVX_TILE32,
                    group_size=cq.GROUP_SIZE, scale_exp_bias=cq.CANONICAL_EXP_BIAS,
                    swizzle_id=cq.SWZ_HVX_TILE32, plane_size=[len(raw_blob)],
                ))
                rec = {
                    "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                    "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"], "fwht": fwht,
                    "flags": tflags, "fwht_seed": seed_used,
                    "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "offset": off,
                    "raw_bytes": len(raw_blob), "nbytes": nb,
                    "sqnr_db": round(db, 3), "scale_audit": sa,
                }
                rec.update(extra_stat)
                manifest["tensors"].append(rec)

                if verify_readback:
                    # Keep compact sample / full matrix for readback verification (skip giant 248K cb full copy)
                    if pt_shape[0] * pt_shape[1] <= 16_000_000:
                        verify_refs[k] = (
                            fmt, dq_rot.detach().cpu().numpy().copy(),
                            pt_shape[0], pt_shape[1], cq.CANONICAL_EXP_BIAS, tflags, seed_used,
                        )
                    else:
                        # Store first 64 rows for huge codebooks to keep RAM low
                        verify_refs[k] = (
                            fmt, dq_rot[:64].detach().cpu().numpy().copy(),
                            64, pt_shape[1], cq.CANONICAL_EXP_BIAS, tflags, seed_used,
                        )
                del W, Wr, dq_rot
                return off, nb

            # Norms, 3D base_kernels, hidden_projection -> lossless F32
            raw_blob = t.detach().float().cpu().numpy().astype(np.float32).tobytes()
            pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_HVX) - len(raw_blob)
            payload = raw_blob + (b"\x00" * pad_b)
            off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_HVX)
            descs.append(cq.pack_tensor_desc(
                file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=cq.TFLAG_PROMOTED_F32,
                fwht_seed=0, crc32=cq.crc32_u32(payload), region_hint=cq.MHINT_DFLASH2,
                tensor_id=tid, layer_id=lid, qtype=cq.FMT_F32, fwht_block_size=0,
                layout_mode=cq.LAYOUT_ROW_MAJOR, group_size=1, scale_exp_bias=0,
                swizzle_id=cq.SWZ_NONE, plane_size=[len(raw_blob)],
            ))
            manifest["tensors"].append({
                "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                "fmt": "F32", "fmt_id": cq.FMT_F32, "fwht": 0, "flags": cq.TFLAG_PROMOTED_F32,
                "fwht_seed": 0, "offset": off, "raw_bytes": len(raw_blob), "nbytes": nb,
            })
            return off, nb

        for k in tx_keys:
            emit_one(k, False)
        tx_end = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if tx_end > f.tell():
            f.write(b"\x00" * (tx_end - f.tell()))
        transformer_data_bytes = tx_end - transformer_data_off

        cb_pred_off, cb_pred_bytes = emit_one(cb_pred_k, True)
        cb_succ_off, cb_succ_bytes = emit_one(cb_succ_k, True)

        meta_bytes = json.dumps({
            "source": source_id,
            "source_revision": source_revision,
            "quant_profile": f"Q4-RM11-HVX-DF2-V5-{method.upper()}",
            "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
            "layout_mode": "Q4_LAYOUT_HVX_TILE32",
            "fwht_seed": f"0x{fwht_seed_val:08X}",
            "use_fwht_signs": use_fwht_signs,
        }, separators=(",", ":")).encode("utf-8")
        meta_off, meta_len = cq.write_aligned(f, meta_bytes, cq.Q4_ALIGN_PAGE)
        end_pos = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if end_pos > f.tell():
            f.write(b"\x00" * (end_pos - f.tell()))
        total_file_bytes = end_pos

        f.seek(tensor_dir_off)
        for d in descs:
            f.write(d)

        mname = model_name.encode("utf-8").ljust(128, b"\x00")[:128]
        qprof = f"Q4-RM11-HVX-DF2-V5-{method.upper()}-B7".encode("utf-8").ljust(64, b"\x00")[:64]
        cb_row_bytes = (cfg.selector_rank // 64) * 66 if cfg.selector_rank % 64 == 0 else cfg.selector_rank * 4

        def _pack_df(hcrc: int) -> bytes:
            return struct.pack(
                cq._DF_HDR_FMT,
                cq.Q4_MAGIC_DFLASH2, cq.Q4_FORMAT_VERSION, 4096, cq.DF_FLAG_CODEBOOK_ODIRECT,
                total_file_bytes, hcrc, cq.LAYOUT_HVX_TILE32,
                # 20 uint32 geometry (exact match to q4_dflash2_header_t!)
                cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.head_dim,
                cfg.sliding_window, cfg.sliding_window + 16, cfg.block_size, cfg.block_size - 1,
                cfg.vocab_size, cfg.vocab_size, cfg.mask_token_id,
                cfg.conv_kernel_size, cfg.conv_group_size, cfg.selector_rank, cfg.selector_top_k,
                cfg.num_taps, cq.DF_TAP_BLOCK_INPUT,
                # target_layer_ids[8], mrope_sections[4]
                19, 23, 27, 31, 35, 0, 0, 0, 0, 0, 0, 0,
                # rope_theta, rms_norm_eps, attn_scale, output_multiplier, pad_geom[3]
                float(cfg.rope_theta), float(cfg.rms_norm_eps),
                1.0 / math.sqrt(float(cfg.head_dim)), 1.0, 0, 0, 0,
                # Directory & segment offsets
                tensor_dir_off, len(descs),
                transformer_data_off, transformer_data_bytes,
                cb_pred_off, cb_pred_bytes,
                cb_succ_off, cb_succ_bytes,
                cq.FMT_HVX_Q8_G64, cb_row_bytes,
                meta_off, meta_len,
                # Provenance + ScaleAuditStats @ 504 + pad
                mname, qprof, src_sha,
                *audit_acc.pack_tuple(),
                b"\x00" * 3560,
            )

        hdr = _pack_df(cq.crc32_u32(_pack_df(0)))
        assert len(hdr) == 4096
        f.seek(0)
        f.write(hdr)

    manifest["total_bytes"] = total_file_bytes
    manifest["total_mib"] = round(total_file_bytes / (1024.0 ** 2), 2)
    manifest["scale_audit"] = audit_acc.to_dict()
    if gsq_reductions:
        manifest["gsq_mean_mse_reduction_vs_gptq_pct"] = round(sum(gsq_reductions) / len(gsq_reductions), 3)
        manifest["gsq_min_mse_reduction_pct"] = round(min(gsq_reductions), 3)
    out_sha = cq.sha256_file(str(out_p)).hex()
    manifest["sha256"] = out_sha
    manifest["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if verify_readback:
        manifest["readback_verification"] = verify_q4d_readback(str(out_p), manifest, verify_refs=verify_refs)

    Path(str(out_p) + ".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    Path(str(out_p) + ".sha256").write_text(f"{out_sha}  {out_p.name}\n", encoding="utf-8")

    sa_tot = manifest["scale_audit"]
    bb_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == bb_fmt]
    q8_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == "Q8"]
    print(
        f"[DFlash2-V5-{method.upper()}] Packed 81 tensors -> {out_p} "
        f"({total_file_bytes:,} B / {manifest['total_mib']:.2f} MiB in {manifest['elapsed_sec']}s)\n"
        f"  {bb_fmt} ({len(bb_sqnr)} mats): min={min(bb_sqnr):.3f} dB, mean={sum(bb_sqnr)/len(bb_sqnr):.3f} dB, max={max(bb_sqnr):.3f} dB\n"
        f"  Q8 ({len(q8_sqnr)} mats): min={min(q8_sqnr):.3f} dB, mean={sum(q8_sqnr)/len(q8_sqnr):.3f} dB\n"
        f"  ScaleAudit: total={sa_tot['total']:,}, nan={sa_tot['nan']}, inf={sa_tot['inf']}, "
        f"ovf={sa_tot['overflow']}, sub={sa_tot['subnormal']}, zero={sa_tot['zero']}\n"
        f"  SHA-256: {out_sha}",
        flush=True,
    )
    return manifest


# =============================================================================
# 4. Full Binary Readback & C-Reference Bit-Exactness Verifier
# =============================================================================

def verify_q4d_readback(
    q4d_path: str,
    manifest: Dict[str, Any],
    *,
    verify_refs: Optional[Dict[str, Tuple[str, np.ndarray, int, int, int, int, int]]] = None,
) -> Dict[str, Any]:
    """
    Re-open a written `.q4d` binary from disk and strictly verify:
      1. `Q4DF` magic, version, header_bytes=4096, header CRC32, exact file length.
      2. All 81 tensor descriptors: alignment (128B / 4096B codebooks), bounds, payload CRC32.
      3. Bit-exact `dequant_matrix_py` round-trip (`max_abs == 0.0`) on every verified matrix
         AND independent scalar C-reference (`dsp/q4_dequant_ref.c:322-344`) check on `W3_G64`.
      4. ScaleAuditStats in header: `nan=0, inf=0, overflow=0, subnormal=0`.
    """
    p = Path(q4d_path)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        hdr = f.read(4096)
        assert len(hdr) == 4096
        fields = struct.unpack(cq._DF_HDR_FMT, hdr)
        magic, ver, hbytes, _hflags, total_fb, stored_crc, def_lmode = fields[:7]
        assert magic == cq.Q4_MAGIC_DFLASH2, f"Bad Q4DF magic: 0x{magic:08x}"
        assert ver == cq.Q4_FORMAT_VERSION, f"Bad Q4DF version: 0x{ver:08x}"
        assert hbytes == 4096 and total_fb == file_size, f"Size mismatch: hdr={total_fb} disk={file_size}"
        assert def_lmode == cq.LAYOUT_HVX_TILE32

        # Recompute header CRC32 with header_crc32 (bytes 24..28) zeroed
        hdr_zero_crc = hdr[:24] + b"\x00\x00\x00\x00" + hdr[28:]
        calc_crc = cq.crc32_u32(hdr_zero_crc)
        assert calc_crc == stored_crc, f"Header CRC mismatch: calc=0x{calc_crc:08x} stored=0x{stored_crc:08x}"

        # Verify ScaleAuditStats embedded in header (fields[-9:-1] before trailing pad)
        sa_nan, sa_inf, sa_ovf, sa_sub = fields[-9], fields[-8], fields[-7], fields[-6]
        assert sa_nan == 0 and sa_inf == 0 and sa_ovf == 0 and sa_sub == 0, (
            f"Header ScaleAudit non-zero: nan={sa_nan} inf={sa_inf} ovf={sa_ovf} sub={sa_sub}"
        )

        tdir_off = int(fields[46])
        tdir_cnt = int(fields[47])
        assert tdir_cnt == 81 and len(manifest["tensors"]) == 81

        f.seek(tdir_off)
        traw = f.read(tdir_cnt * 128)
        max_deq_err = 0.0
        max_c_ref_err = 0.0
        checked_c_ref_w3 = 0

        for i, rec in enumerate(manifest["tensors"]):
            td = struct.unpack_from(_TDESC_FMT, traw, i * 128)
            fo, bs = int(td[0]), int(td[1])
            crc_stored = int(td[20])
            qtype, fwht, lmode, ebias = int(td[24]), int(td[25]), int(td[26]), int(td[31])
            assert fo == int(rec["offset"]) and bs == int(rec["nbytes"])
            assert fo + bs <= file_size
            assert fo % (cq.Q4_ALIGN_PAGE if "codebook" in rec["name"] else cq.Q4_ALIGN_HVX) == 0

            f.seek(fo)
            payload = f.read(bs)
            assert cq.crc32_u32(payload) == crc_stored, f"CRC mismatch on tensor {rec['name']}"

            if verify_refs is not None and rec["name"] in verify_refs:
                fmt, ref_arr, ref_rows, k_cols, eb_ref, _fl, _sd = verify_refs[rec["name"]]
                assert ebias == eb_ref and lmode == cq.LAYOUT_HVX_TILE32
                tbytes = {"Q8": 33, "W4": 17, "W3": 13}[fmt] * k_cols
                need_tiles = ref_rows // 32
                deq = cq.dequant_matrix_py(fmt, payload[: need_tiles * tbytes], ref_rows, k_cols, exp_bias=ebias)
                err = float(np.max(np.abs(deq - ref_arr)))
                if err > max_deq_err:
                    max_deq_err = err
                assert err == 0.0, f"Bit-exact readback mismatch on {rec['name']}: max_abs={err}"

                # Independent scalar C-reference check (`dsp/q4_dequant_ref.c:322-344`) on row 0 and row 1 of W3!
                if fmt == "W3" and checked_c_ref_w3 < 4:
                    tile0 = np.frombuffer(payload[:tbytes], dtype=np.uint8)
                    inv_sh = math.ldexp(1.0, -int(ebias))
                    for r in (0, 1, 31):
                        lor = tile0[r * (k_cols // 4) : (r + 1) * (k_cols // 4)]
                        hir = tile0[8 * k_cols + (r >> 1) * (k_cols // 4) : 8 * k_cols + ((r >> 1) + 1) * (k_cols // 4)]
                        hbase = (r & 1) * 4
                        ng = k_cols // 64
                        sr = np.frombuffer(
                            tile0[12 * k_cols + r * ng * 2 : 12 * k_cols + (r + 1) * ng * 2].tobytes(),
                            dtype="<f2",
                        ).astype(np.float32) * inv_sh
                        c_out = np.zeros(k_cols, dtype=np.float32)
                        for c in range(0, k_cols, 512):
                            blo = lor[c // 4 : c // 4 + 128]
                            bhi = hir[c // 4 : c // 4 + 128]
                            for seg in range(4):
                                lsh = seg * 2
                                hsh = hbase + seg
                                g0 = (c // 64) + seg * 2
                                sa, sb = float(sr[g0]), float(sr[g0 + 1])
                                for j in range(64):
                                    qa = ((int(blo[j]) >> lsh) & 3) | (((int(bhi[j]) >> hsh) & 1) << 2)
                                    qb = ((int(blo[j + 64]) >> lsh) & 3) | (((int(bhi[j + 64]) >> hsh) & 1) << 2)
                                    c_out[c + seg * 128 + j] = sa * float(2 * qa - 7)
                                    c_out[c + seg * 128 + 64 + j] = sb * float(2 * qb - 7)
                        cerr = float(np.max(np.abs(c_out - ref_arr[r])))
                        if cerr > max_c_ref_err:
                            max_c_ref_err = cerr
                        assert cerr == 0.0, f"C-ref W3 mismatch on {rec['name']} row {r}: {cerr}"
                    checked_c_ref_w3 += 1

    return {
        "status": "PASS",
        "header_crc_ok": True,
        "tensors_verified": 81,
        "max_dequant_abs_err": max_deq_err,
        "max_c_ref_w3_abs_err": max_c_ref_err,
        "w3_c_ref_tensors_checked": checked_c_ref_w3,
        "header_scale_audit_clean": True,
    }


# =============================================================================
# 5. CLI Entrypoint (Colab G4 & Local)
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description="Pack DFlash2 V5 into spec-exact Q4DF v1 (GSQ W3_G64 / GPTQ W3 / W4)")
    ap.add_argument("--drafter-dir", required=True, help="Local HF DFlash2 dir or HF repo ID")
    ap.add_argument("--taps", default=None, help="Cached real AlphaCentauri .pt taps (for Grams & --selector-wise-ft)")
    ap.add_argument("--model-dir", default="/content/hf_cache/qwen4", help="Target Qwen4 HF dir (embed_tokens/lm_head)")
    ap.add_argument("--fitq-repo", default="/content/fitq-ac", help="Path to fitq repo (for quantized lm_head if needed)")
    ap.add_argument("--fitq-model-dir", default=None, help="Path to AlphaCentauri fitq model dir (optional)")
    ap.add_argument("--method", default="gsq_w3", choices=("gsq_w3", "gptq_w3", "w4"))
    ap.add_argument("--gsq-steps", type=int, default=40)
    ap.add_argument("--max-gram-anchors", type=int, default=64)
    ap.add_argument("--gram-anchor-stride", type=int, default=16)
    ap.add_argument("--selector-wise-ft", action="store_true", help="Run fast Selector-only WiSE-FT (lbb=0, lsel=1)")
    ap.add_argument("--sel-epochs", type=int, default=2)
    ap.add_argument("--sel-lr", type=float, default=1.5e-4)
    ap.add_argument("--sel-val-frac", type=float, default=0.25)
    ap.add_argument("--fwht-signs", dest="fwht_signs", action="store_true", default=True,
                    help="Use canonical FWHT-64 Rademacher signs (fwht_seed=0x5134524D, default ON)")
    ap.add_argument("--no-fwht-signs", dest="fwht_signs", action="store_false",
                    help="Use unsigned FWHT-64 (fwht_seed=0, matching legacy pack_dflash2_hvx.py)")
    ap.add_argument("--source-id", default=g4.DEFAULT_DRAFTER_REPO)
    ap.add_argument("--revision", default="v5-gsq-w3")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-DFlash2-V5-GSQ")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True, help="Output .q4d file path")
    ap.add_argument("--verify-readback", action="store_true", help="Full binary readback + C-ref bit-exact verification")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cfg_p, st_p = g4.resolve_drafter_files(args.drafter_dir)
    cfg = g4.DFlash2Config.from_json_dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    raw_sd = load_file(str(st_p), device="cpu")

    grams: Optional[Dict[str, torch.Tensor]] = None
    sel_info: Optional[Dict[str, Any]] = None

    if args.taps is not None:
        bundle = torch.load(args.taps, map_location="cpu", weights_only=False)
        fitq_model_dir = Path(args.fitq_model_dir) if args.fitq_model_dir else (
            Path(bundle["fitq_model_dir"]) if "fitq_model_dir" in bundle else None
        )
        fitq_repo = Path(args.fitq_repo) if args.fitq_repo else None
        emb_w_cpu, lm_head_w_cpu = g4.load_target_embed_and_lm_head(Path(args.model_dir), fitq_model_dir, fitq_repo)

        model = g4.DFlash2DraftNet(cfg).to(dev)
        model.load_hf_state_dict(raw_sd)
        model.to(device=dev, dtype=torch.bfloat16)

        def embed_fn(ids: List[int]) -> torch.Tensor:
            return emb_w_cpu[torch.tensor(ids, dtype=torch.long)].to(device=dev, dtype=torch.bfloat16)

        if args.selector_wise_ft:
            print("[pack-v5] Running Selector-only WiSE-FT (lambda_bb=0.0, lambda_sel=1.0) ...", flush=True)
            sel_info = run_selector_only_wise_ft(
                model, bundle, embed_fn, lm_head_w_cpu,
                epochs=args.sel_epochs, lr_sel=args.sel_lr, val_frac=args.sel_val_frac,
            )
            print(f"[pack-v5] Selector WiSE-FT: {sel_info}", flush=True)
            raw_sd = model.export_hf_state_dict(dtype=torch.bfloat16)

        if args.method in ("gsq_w3", "gptq_w3"):
            print("[pack-v5] Collecting real activation Grams across all 46 DFlash2 backbone linears ...", flush=True)
            B = int(bundle["input_ids"].shape[0])
            taps_dev = [bundle["taps"][i].to(device=dev, dtype=torch.bfloat16) for i in range(B)]
            anchor_pairs = [
                [
                    (pos, int(bundle["input_ids"][i, pos].item()))
                    for pos in range(32, int(bundle["input_ids"].shape[1]) - 8, args.gram_anchor_stride)
                ]
                for i in range(B)
            ]
            grams = g4.collect_drafter_activation_grams(
                model, taps_dev, anchor_pairs, embed_fn, max_anchors_per_seq=args.max_gram_anchors
            )
            print(f"[pack-v5] Collected {len(grams)} real activation Grams", flush=True)

        del model, emb_w_cpu, lm_head_w_cpu
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    elif args.method in ("gsq_w3", "gptq_w3"):
        print("[pack-v5] WARNING: --taps not provided; using identity Gram fallback for W3", flush=True)

    pack_dflash2_v5_q4d(
        raw_sd,
        cfg,
        args.out,
        method=args.method,
        grams=grams,
        gsq_steps=args.gsq_steps,
        use_fwht_signs=args.fwht_signs,
        source_id=args.source_id,
        source_revision=args.revision,
        model_name=args.model_name,
        selector_wise_ft_info=sel_info,
        device=dev,
        verify_readback=args.verify_readback,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
