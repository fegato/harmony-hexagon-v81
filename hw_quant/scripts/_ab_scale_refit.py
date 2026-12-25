# SPDX-License-Identifier: Apache-2.0
"""3-second real-data A/B test of #61 fraQtl post-GPTQ closed-form Hessian scale refit
s* = (w^T H_g q) / (q^T H_g q) on real Qwen4-35B-A3B BF16 weights + real gostar77 2.44M-tok Grams!
Tests exact full quadratic H-SQNR = 10*log10(tr(W H W^T) / tr((W-Wq) H (W-Wq)^T))!"""
import math, sys, time
import numpy as np
import torch
from safetensors.torch import safe_open

sys.path.insert(0, "<WORKSTATION_HOME>/q4_harmony_quant")
import colab_quantize_qwen4_hvx as cq

dev = torch.device("cuda:1")

def h_sqnr(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> float:
    E = W - Wq
    sig = float(((W @ H) * W).sum().item())
    nse = float(((E @ H) * E).sum().item())
    return 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))

def run_global_h_refit(W_orig: torch.Tensor, q_np: np.ndarray, H_rot: torch.Tensor, fmt: str):
    """Exact global simultaneous closed-form scale solve under FULL correlated Hessian H_rot!
    For each row n, solves ng x ng positive-definite system (U_n^T H U_n) s_n = U_n^T H w_n."""
    N, K = W_orig.shape
    ng = K // 64
    bits = cq.FMT_META[fmt]["bits"]
    bias = (1 << bits) - 1
    shift = cq.CANONICAL_SHIFT
    qt = torch.from_numpy(q_np).to(dev, dtype=torch.float32)
    u = qt if fmt == "Q8" else (2.0 * qt - bias)  # [N, K]
    # Compute in chunks of 256 rows: [nr, ng, 64]
    s_out = torch.empty((N, ng), dtype=torch.float16, device=dev)
    dq = torch.empty((N, K), dtype=torch.float32, device=dev)
    H4 = H_rot.reshape(ng, 64, ng, 64)
    WH = (W_orig @ H_rot).reshape(N, ng, 64)
    for r0 in range(0, N, 128):
        r1 = min(r0 + 128, N)
        ug = u[r0:r1].reshape(r1 - r0, ng, 64)
        rhs = (ug * WH[r0:r1]).sum(dim=-1)  # [nr, ng]
        # Gram G[n, a, b] = sum_{i,j} u[n,a,i] H[a,i,b,j] u[n,b,j]
        uH = torch.einsum("nai,aibj->nabj", ug, H4)
        G = torch.einsum("nabj,nbj->nab", uH, ug)
        diag_g = torch.diagonal(G, dim1=1, dim2=2)
        eps = diag_g.mean(dim=1, keepdim=True).clamp(min=1e-12) * 1e-5
        G = G + torch.diag_embed(eps.expand_as(diag_g))
        s_star = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1).clamp(min=0.0)
        sh = (s_star * shift).clamp(max=65500.0).to(torch.float16)
        s_out[r0:r1] = sh
        dq[r0:r1] = (ug * (sh.float().unsqueeze(-1) / shift)).reshape(r1 - r0, K)
    return s_out.view(torch.uint16).cpu().numpy(), dq

def run_refit(W_orig: torch.Tensor, q_np: np.ndarray, s_u16: np.ndarray,
              H_rot: torch.Tensor, fmt: str, use_full_block: bool = True):
    N, K = W_orig.shape
    ng = K // 64
    bits = cq.FMT_META[fmt]["bits"]
    bias = (1 << bits) - 1
    shift = cq.CANONICAL_SHIFT
    qt = torch.from_numpy(q_np).to(dev, dtype=torch.float32)
    u = qt if fmt == "Q8" else (2.0 * qt - bias)  # unscaled integer grid [N, K]
    s_new = torch.empty((N, ng), dtype=torch.float16, device=dev)
    dq = torch.empty((N, K), dtype=torch.float32, device=dev)
    hdiag = torch.diag(H_rot).clamp(min=1e-12)
    for g in range(ng):
        i1, i2 = g * 64, (g + 1) * 64
        wg = W_orig[:, i1:i2]
        ug = u[:, i1:i2]
        if use_full_block:
            Hg = H_rot[i1:i2, i1:i2]
            uH = ug @ Hg
            num = (uH * wg).sum(dim=1)
            den = (uH * ug).sum(dim=1)
        else:
            hg = hdiag[i1:i2].unsqueeze(0)
            num = (wg * ug * hg).sum(dim=1)
            den = (ug * ug * hg).sum(dim=1)
        s_star = torch.where(den > 1e-24, (num / den.clamp(min=1e-24)).clamp(min=0.0), torch.zeros_like(num))
        sh = (s_star * shift).clamp(max=65500.0).to(torch.float16)
        s_new[:, g] = sh
        dq[:, i1:i2] = ug * (sh.float().unsqueeze(1) / shift)
    return s_new.view(torch.uint16).cpu().numpy(), dq

cases = [
    ("blk.0.ssm_inz (in_proj_qkv)", "/tmp/q4_harmony/cache/model-00032-of-00033.safetensors",
     "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
     "/tmp/q4_harmony/cache/grams/blk.0.ssm_inz.input.safetensors", 1024, False),
    ("blk.0.ssm_out (out_proj)", "/tmp/q4_harmony/cache/model-00033-of-00033.safetensors",
     "model.language_model.layers.0.linear_attn.out_proj.weight",
     "/tmp/q4_harmony/cache/grams/blk.0.ssm_out.input.safetensors", 1024, True),
    ("lm_head.weight", "/tmp/q4_harmony/cache/model-00032-of-00033.safetensors",
     "lm_head.weight",
     "/tmp/q4_harmony/cache/grams/output.input.safetensors", 2048, False),
]

for label, sp, key, gp, nrows, tile_gdn in cases:
    with safe_open(sp, framework="pt", device="cpu") as sf:
        W = sf.get_tensor(key)[:nrows].float()
    if tile_gdn:
        W = cq.gdn_vhead_grouped_to_tiled_cols(W, 128)
    W = W.to(dev)
    H = cq.load_gram_safetensors(gp, dev)
    if tile_gdn:
        H = cq.gdn_vhead_grouped_to_tiled_gram(H, 128)
    Wr = cq.apply_fwht(W, 64, False)
    Hr = cq.rotate_gram_fwht(H, 64, False)
    Hinv, hdiag, dead = cq.prepare_hinv(Hr)
    print(f"\n=== {label} {tuple(W.shape)} ===")
    for fmt in ("W2", "W3", "W4", "W6"):
        q, s, _, _ = cq.quantize_gptq(Wr, Hinv, hdiag, dead, fmt, scale_shifted=True)
        dq0 = torch.from_numpy(cq.dequant_matrix_py(fmt, cq.pack_matrix(fmt, q, s), W.shape[0], W.shape[1], exp_bias=7)).to(dev)
        db0 = h_sqnr(Wr, dq0, Hr)
        sd, dqd = run_refit(Wr, q, s, Hr, fmt, use_full_block=False)
        sf_u, dqf = run_refit(Wr, q, s, Hr, fmt, use_full_block=True)
        sg_u, dqg = run_global_h_refit(Wr, q, Hr, fmt)
        dbd = h_sqnr(Wr, dqd, Hr)
        dbf = h_sqnr(Wr, dqf, Hr)
        dbg = h_sqnr(Wr, dqg, Hr)
        sv = s.view(np.float16).astype(np.float32)
        ratios = sv.max(axis=1) / np.maximum(sv.min(axis=1), 1e-12)
        print(f"  {fmt}: base={db0:6.2f} dB | diag={dbd:6.2f} ({dbd-db0:+.2f}) | blk64={dbf:6.2f} ({dbf-db0:+.2f}) | globalH={dbg:6.2f} ({dbg-db0:+.2f}) | s_ratio med={np.median(ratios):.2f} p95={np.percentile(ratios,95):.2f}")
