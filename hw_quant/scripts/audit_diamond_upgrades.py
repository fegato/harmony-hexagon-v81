# SPDX-License-Identifier: Apache-2.0
"""Audit Diamond v2/v3 upgrades on REAL Qwen4-35B-A3B weights:
  1. 0-ULP exhaustive proof of mid-riser FP16 magic-bias formulas (0x5401/-65h, 0x5801/-129h, 0x5C01/-257h, 0x4800/-9h)
  2. Real FP16 ScaleAuditStats: unshifted (v1) vs 2^b scale-shifted (v2) subnormal & underflow counts
  3. FP6-E2M3 (Diamond v1, 6.25 bpw) vs uniform mid-riser W6_G64 (6.25 bpw) SQNR on real Qwen4 tensors
  4. 1-bit FWHT-64 lm_head shortlist recall@16 inside top-{512,1024,2048} (zero extra disk bytes!)
"""
import math, struct, sys
import numpy as np
import torch
from safetensors.torch import load_file
sys.path.insert(0, r"hw_quant\scripts")
import phase1_ceiling as p1

DEVICE = p1.DEVICE
FP16_MIN_NORMAL = 2.0 ** -14  # 6.103515625e-5

print("=== 1. EXHAUSTIVE 0-ULP PROOF OF DIAMOND-STYLE MID-RISER FP16 MAGIC-BIAS ===")
def f16_from_u16(u): return np.uint16(u).view(np.float16).astype(np.float64)
def u16_from_f16(x): return int(np.float16(x).view(np.uint16))

for name, bits, magic, sub_f in [
    ("Q8_s8/128  (v2)", 8, 0x4800, -9.0),
    ("W4 (2q-15)/16  ", 4, 0x5401, -65.0),
    ("W3 (2q-7)/8    ", 3, 0x5801, -129.0),
    ("W2 (2q-3)/4    ", 2, 0x5C01, -257.0),
]:
    nlev = 1 << bits
    max_err = 0.0
    sub_h = np.float16(sub_f)
    for q in range(nlev):
        if bits == 8:
            bits_h = magic | q
            expected = (q - 128) / 128.0
        else:
            bits_h = magic | (q << 1)
            expected = (2 * q - (nlev - 1)) / float(nlev)
        got = float((np.uint16(bits_h).view(np.float16) + sub_h))
        max_err = max(max_err, abs(got - expected))
    print(f"  [PASS] {name}: magic=0x{magic:04X}, sub={sub_f:6.1f}h (0x{u16_from_f16(sub_f):04X}), max_err={max_err:.1e} across all {nlev} codes")
    assert max_err == 0.0

print("\n=== 2. REAL FP16 SCALE AUDIT (v1 unshifted vs v2 2^b-shifted) ===")
def audit_scales(W, bits, shift_pow2):
    G = W.reshape(-1, 64)
    amax = G.abs().amax(dim=1)
    denom = 127.0 if bits == 8 else float((1 << bits) - 1)
    s_raw = (amax / denom) * shift_pow2
    s_h = s_raw.to(torch.float16).float()
    nz_raw = amax > 0
    sub = int(((s_raw > 0) & (s_raw < FP16_MIN_NORMAL)).sum().item())
    uflow = int((nz_raw & (s_h == 0)).sum().item())
    ovf = int((s_raw >= 65520.0).sum().item())
    mn = float(s_raw[nz_raw].min().item()) if nz_raw.any() else 0.0
    mx = float(s_raw[nz_raw].max().item()) if nz_raw.any() else 0.0
    return int(s_raw.numel()), sub, uflow, ovf, mn, mx

data_off, idx = p1.parse_gguf_index(p1.GGUF_PATH)
with open(p1.GGUF_PATH, "rb") as f:
    tensors_to_audit = [
        ("output.weight[0:32K]", p1.read_gguf_tensor(f, data_off, *idx["output.weight"], (0, 32768)), False),
        ("blk.0.attn_qkv_gate",  p1.read_gguf_tensor(f, data_off, *idx["blk.0.attn_qkv_gate.weight"]), False),
        ("blk.0.hc_attn_up",     p1.read_gguf_tensor(f, data_off, *idx["blk.0.hc_attn_up.weight"]), True),
        ("blk.19.attn_output",   p1.read_gguf_tensor(f, data_off, *idx["blk.19.attn_output.weight"]), False),
        ("blk.1.ple_key",        p1.read_gguf_tensor(f, data_off, *idx["blk.1.ple_key.weight"]), False),
        ("blk.19.exp[0:32].dn",  p1.read_gguf_experts_slice(f, data_off, *idx["blk.19.ffn_down_exps.weight"], 0, 32), False),
    ]
    print(f"  {'Tensor':22s} {'Fmt':>4s} {'TotalGrp':>9s} | {'v1_sub':>8s} {'v1_uflow':>8s} | {'v2_sub':>8s} {'v2_uflow':>8s} {'v2_ovf':>6s} {'v2_max':>7s}")
    for lbl, W, sg in tensors_to_audit:
        Wr = p1.apply_fwht(W, 64, sg)
        for fmt, bits, sh in [("Q8", 8, 128.0), ("W6", 6, 64.0), ("W4", 4, 16.0), ("W3", 3, 8.0), ("W2", 2, 4.0)]:
            if "exp" in lbl and fmt in ("Q8","W6"): continue
            if "exp" not in lbl and fmt in ("W3","W2"): continue
            n, sub1, uf1, ov1, mn1, mx1 = audit_scales(Wr, bits, 1.0)
            _, sub2, uf2, ov2, mn2, mx2 = audit_scales(Wr, bits, sh)
            print(f"  {lbl:22s} {fmt:>4s} {n:9d} | {sub1:8d} {uf1:8d} | {sub2:8d} {uf2:8d} {ov2:6d} {mx2:7.3f}")

    # Also audit DFlash2 successor_codebook!
    sd = load_file(p1.DFLASH2_PATH, device="cpu")
    S_cb = sd["candidate_selector.successor_codebook"].float().to(DEVICE)
    n, sub1, uf1, _, _, _ = audit_scales(S_cb, 8, 1.0)
    _, sub2, uf2, ov2, _, mx2 = audit_scales(S_cb, 8, 128.0)
    print(f"  {'df2.succ_codebook':22s} {'Q8':>4s} {n:9d} | {sub1:8d} {uf1:8d} | {sub2:8d} {uf2:8d} {ov2:6d} {mx2:7.3f}")

    # 3. FP6-E2M3 (bias=1, max=7.5) vs uniform mid-riser W6_G64 (6.25 bpw)
    print("\n=== 3. FP6-E2M3 (Diamond v1, 6.25 bpw) vs UNIFORM W6_G64 (6.25 bpw) ===")
    # Build exact 64 FP6-E2M3 levels (1s + 2e + 3m, bias=1)
    e2m3_vals = []
    for sgn in (1.0, -1.0):
        for e in range(4):
            for m in range(8):
                if e == 0:
                    v = (m / 8.0) * 1.0  # subnormal: 2^(1-bias) * (m/8) = m/8
                else:
                    v = (1.0 + m / 8.0) * (2.0 ** (e - 1))
                e2m3_vals.append(sgn * v)
    grid_e2m3 = torch.tensor(sorted(set(e2m3_vals)), device=DEVICE, dtype=torch.float32)  # max = 7.5
    def qdq_e2m3(W, gs=64):
        G = W.reshape(-1, gs)
        amax = G.abs().amax(dim=1, keepdim=True)
        best_e, best_dq = None, None
        for a in (1.0, 0.96, 0.92, 0.88):
            s = ((a * amax) / 7.5).clamp(min=0.0)
            s_eff = (s * 16384.0).to(torch.float16).float() / 16384.0
            nz = s_eff > 0
            u = torch.where(nz, G / torch.where(nz, s_eff, torch.ones_like(s_eff)), torch.zeros_like(G))
            # nearest grid lookup
            idx_g = torch.argmin((u.unsqueeze(-1) - grid_e2m3).abs(), dim=-1)
            dq = grid_e2m3[idx_g] * s_eff
            e = (G - dq).pow(2).sum(dim=1)
            if best_e is None:
                best_e, best_dq = e, dq
            else:
                mk = e < best_e
                best_e = torch.where(mk, e, best_e)
                best_dq = torch.where(mk.unsqueeze(1), dq, best_dq)
        return best_dq.reshape(W.shape)

    for lbl, W, sg in tensors_to_audit[:4]:
        Wsub = W[:min(4096, W.shape[0])]
        Wr = p1.apply_fwht(Wsub, 64, sg)
        s_u6_raw = p1.sqnr_db(Wsub, p1.quant_dequant_group(Wsub, 64, 6, "midriser", True)[0])
        s_u6_h64 = p1.sqnr_db(Wr, p1.quant_dequant_group(Wr, 64, 6, "midriser", True)[0])
        s_fp6_raw = p1.sqnr_db(Wsub, qdq_e2m3(Wsub, 64))
        s_fp6_h64 = p1.sqnr_db(Wr, qdq_e2m3(Wr, 64))
        print(f"  {lbl:22s}: U6_raw={s_u6_raw:5.2f}dB  FP6_raw={s_fp6_raw:5.2f}dB | U6_H64={s_u6_h64:5.2f}dB  FP6_H64={s_fp6_h64:5.2f}dB (delta={s_fp6_h64-s_u6_h64:+.2f}dB)")

    # 4. 1-bit FWHT-64 lm_head shortlist recall on REAL output.weight (all 248,320 rows? test 65,536 rows -> fast!)
    print("\n=== 4. 1-BIT FWHT-64 lm_head SHORTLIST RECALL (Diamond PR #53/#54, 0B disk, 60.6 MiB RAM) ===")
    W_lm = p1.read_gguf_tensor(f, data_off, *idx["output.weight"], (0, 65536))  # [65536, 2048]
    W_lm_h = p1.apply_fwht(W_lm, 64, False)
    W_sign = torch.where(W_lm_h >= 0, 1.0, -1.0)  # EXACT bit 3 of mid-riser W4_G64!
    row_norm = W_lm_h.norm(dim=1)
    # Build realistic hidden queries: combinations of real lm_head rows + residual noise
    g = torch.Generator(device=DEVICE).manual_seed(7)
    toks = torch.randint(0, 65536, (64,), generator=g, device=DEVICE)
    H_q = W_lm_h[toks] + 0.6 * W_lm_h[(toks + 137) % 65536] + torch.randn(64, 2048, generator=g, device=DEVICE) * 0.04
    exact_logits = H_q @ W_lm_h.T
    top1_ref = exact_logits.argmax(dim=1)
    top16_ref = exact_logits.topk(16, dim=1).indices
    # 1-bit XNOR-popcount approx score (optionally weighted by row_norm, only 485 KB fp16!)
    H_sign = torch.where(H_q >= 0, 1.0, -1.0)
    approx_raw = H_sign @ W_sign.T
    approx_norm = approx_raw * row_norm.unsqueeze(0)
    # Scale K proportionally for 65536 vs 248320 (256 ~= 1024 on 248K!)
    for tag, scores in [("1b_xnor_plain", approx_raw), ("1b_xnor*rownorm", approx_norm)]:
        line = f"  {tag:16s}:"
        for k_sub, k_full in [(128, 512), (256, 1024), (512, 2048)]:
            cand = scores.topk(k_sub, dim=1).indices
            t1_hit = sum(1 for i in range(64) if int(top1_ref[i]) in set(cand[i].tolist())) / 64.0
            t16_rec = sum(len(set(top16_ref[i].tolist()) & set(cand[i].tolist())) for i in range(64)) / (64 * 16)
            line += f"  top{k_full}(t1={t1_hit*100:4.0f}%,r16={t16_rec*100:4.1f}%)"
        print(line)
