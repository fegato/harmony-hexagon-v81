# SPDX-License-Identifier: Apache-2.0
"""Quick check: DFlash2 successor_codebook zero-group guard + exact Pareto knapsack
using real Unsloth imatrix (121.9M expert activations, 40x256 experts)."""
import json, math, os
import numpy as np
import torch
from safetensors.torch import load_file
import sys
sys.path.insert(0, r"hw_quant\scripts")
import phase1_ceiling as p1

DEVICE = p1.DEVICE

# 1. DFlash2 successor_codebook check with safe FP16 scale clamp (>= 1e-6 or 0)
sd = load_file(p1.DFLASH2_PATH, device="cpu")
S = sd["candidate_selector.successor_codebook"].float().to(DEVICE)
P = sd["candidate_selector.predecessor_codebook"].float().to(DEVICE)
zero_rows_S = int((S.abs().amax(dim=1) == 0).sum().item())
tiny_rows_S = int((S.abs().amax(dim=1) < 1e-5).sum().item())
print(f"successor_codebook: shape={list(S.shape)} min={S.min():.4g} max={S.max():.4g} rms={S.pow(2).mean().sqrt():.4g} nan={torch.isnan(S).sum().item()} zero_rows={zero_rows_S} tiny_rows={tiny_rows_S}")
zero_rows_P = int((P.abs().amax(dim=1) == 0).sum().item())
print(f"predecessor_codebook: shape={list(P.shape)} min={P.min():.4g} max={P.max():.4g} rms={P.pow(2).mean().sqrt():.4g} zero_rows={zero_rows_P}")

def safe_qdq_midriser(W, gs, bits, opt_clip=True):
    orig = W.shape
    G = W.reshape(-1, gs)
    amax = G.abs().amax(dim=1, keepdim=True)
    if bits == 8:
        s = (amax / 127.0).half().float()
        nz = s > 0
        q = torch.where(nz, torch.clamp(torch.round(G / torch.where(nz, s, torch.ones_like(s))), -127, 127), torch.zeros_like(G))
        return (q * s).reshape(orig)
    nlev = 1 << bits
    bias = nlev - 1
    alphas = {4:[1.0,0.94,0.88,0.82], 3:[1.0,0.90,0.82,0.74,0.68], 2:[0.82,0.72,0.62,0.54]}[bits] if opt_clip else [1.0]
    best_e, best_dq = None, None
    for a in alphas:
        s = ((a * amax) / bias).half().float()
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        q = torch.clamp(torch.round((G / s_safe + bias) * 0.5), 0, nlev - 1)
        dq = torch.where(nz, (2.0 * q - bias) * s, torch.zeros_like(G))
        e = (G - dq).pow(2).sum(dim=1)
        if best_e is None:
            best_e, best_dq = e, dq
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_dq = torch.where(m.unsqueeze(1), dq, best_dq)
    return best_dq.reshape(orig)

Q_real = P[100:228]  # 128 real token predecessor vectors
logits_ref = Q_real @ S.T
top16_ref = torch.topk(logits_ref, 16, dim=-1).indices
top1_ref = top16_ref[:, 0]
for label, bits, use_h in [("Q8_G64", 8, False), ("W4_G64_raw", 4, False), ("W4_G64_H64", 4, True), ("W3_G64_H64", 3, True)]:
    St = p1.apply_fwht(S, 64) if use_h else S
    Qt = p1.apply_fwht(Q_real, 64) if use_h else Q_real
    Sq = safe_qdq_midriser(St, 64, bits)
    s_db = p1.sqnr_db(St, Sq)
    lq = Qt @ Sq.T
    top16_q = torch.topk(lq, 16, dim=-1).indices
    t1 = (top16_q[:, 0] == top1_ref).float().mean().item()
    rec = sum(len(set(top16_ref[i].tolist()) & set(top16_q[i].tolist())) for i in range(128)) / (128 * 16)
    top1_in_16 = sum(1 for i in range(128) if int(top1_ref[i]) in set(top16_q[i].tolist())) / 128
    print(f"  Selector {label:12s} SQNR={s_db:5.2f}dB | top1={t1*100:5.1f}% | top1_in_top16={top1_in_16*100:5.1f}% | recall@16={rec*100:5.2f}% | size={S.numel()*(bits+0.25)/8/1e6:5.1f}MB")

# 2. Top-20 outlier experts by in_sum2_down (total weighted energy = count * tr(H_down)) AND by per-token tr(H_down)
st = np.load(r"hw_quant\calib\expert_stats_40x256.npz")
counts = st["counts"]       # [40, 256]
probs = st["probs"]         # [40, 256]
s2_dn = st["in_sum2_down"]  # [40, 256] sum over tokens and 512 channels
s2_gt = st["in_sum2_gate"]  # [40, 256] sum over tokens and 2048 channels
tr_dn = s2_dn / np.maximum(counts, 1.0)
print("\n=== TOP 15 OUTLIER EXPERTS BY PER-TOKEN tr(H_down) ===")
ord_tr = np.argsort(-tr_dn.reshape(-1))[:15]
for idx in ord_tr:
    li, ei = divmod(int(idx), 256)
    print(f"  L{li:02d}.e{ei:<3d}: count={counts[li,ei]:7.0f} ({probs[li,ei]*100:4.2f}%)  tr(H_dn)={tr_dn[li,ei]:9.1f}  total_sum2_dn={s2_dn[li,ei]:.3e}")

print("\n=== TOP 15 MOST IMPORTANT EXPERTS BY TOTAL sum(x^2) = count * tr(H_down) ===")
ord_tot = np.argsort(-s2_dn.reshape(-1))[:15]
for idx in ord_tot:
    li, ei = divmod(int(idx), 256)
    print(f"  L{li:02d}.e{ei:<3d}: count={counts[li,ei]:7.0f} ({probs[li,ei]*100:4.2f}%)  tr(H_dn)={tr_dn[li,ei]:9.1f}  total_sum2_dn={s2_dn[li,ei]:.3e}")

# Share of total down Hessian energy in top X% of experts!
s2_sorted = np.sort(s2_dn.reshape(-1))[::-1]
s2_cum = np.cumsum(s2_sorted) / s2_sorted.sum()
print("\n=== CONCENTRATION OF TOTAL ffn_down HESSIAN ENERGY (sum x^2) ACROSS 10,240 EXPERTS ===")
for k in [32, 128, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]:
    print(f"  Top {k:5d} ({k/102.4:4.1f}%) experts hold {s2_cum[k-1]*100:5.2f}% of ALL ffn_down Hessian energy!")
