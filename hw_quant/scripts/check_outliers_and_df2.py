# SPDX-License-Identifier: Apache-2.0
"""Check DFlash2 candidate_selector codebooks (exact SQNR + top-16 recall!)
AND verify FWHT-64 vs D+FWHT-64 on the extreme outlier routed experts (L39.e64, L35.e80, L07.e116).
"""
import math, torch
from safetensors.torch import load_file
import sys
sys.path.insert(0, r"hw_quant\scripts")
import phase1_ceiling as p1

DEVICE = p1.DEVICE

# 1. DFlash2 candidate_selector
sd = load_file(p1.DFLASH2_PATH, device="cpu")
print("=== DFLASH2 candidate_selector keys ===")
for k in sorted(sd.keys()):
    if "selector" in k or "conv" in k:
        if "layers.0." in k or "selector" in k:
            print(f"  {k}: {list(sd[k].shape)} {sd[k].dtype}")

for k in sorted(sd.keys()):
    if "codebook" in k:
        W = sd[k][:32768].float().to(DEVICE)
        st = p1.dist_stats(W)
        Wh = p1.apply_fwht(W, 64, False)
        s_q8 = p1.sqnr_db(W, p1.quant_dequant_group(W, 64, 8, "sym_signed", False)[0])
        s_w4 = p1.sqnr_db(W, p1.quant_dequant_group(W, 64, 4, "midriser", True)[0])
        s_w4h = p1.sqnr_db(Wh, p1.quant_dequant_group(Wh, 64, 4, "midriser", True)[0])
        s_w3h = p1.sqnr_db(Wh, p1.quant_dequant_group(Wh, 64, 3, "midriser", True)[0])
        print(f"  {k}: shape={list(sd[k].shape)} kurt={st['excess_kurt']:.2f} | Q8={s_q8:.2f}dB | W4_raw={s_w4:.2f}dB | W4_H64={s_w4h:.2f}dB | W3_H64={s_w3h:.2f}dB")

# Measure real top-16 recall of successor_codebook @ h using real hidden_projection rows as queries
succ_k = [k for k in sd.keys() if "successor_codebook" in k][0]
pred_k = [k for k in sd.keys() if "predecessor_codebook" in k][0]
S = sd[succ_k].float().to(DEVICE)  # [248320, 256]
P = sd[pred_k].float().to(DEVICE)  # [248320, 256]
# Query with real predecessor rows (first 256 frequent tokens: 100..355)
Q_real = P[100:228]  # [128, 256]
logits_ref = Q_real @ S.T
top16_ref = torch.topk(logits_ref, 16, dim=-1).indices
top1_ref = top16_ref[:, 0]
for label, bits, mode, use_h in [
    ("Q8_G64_raw", 8, "sym_signed", False),
    ("W4_G64_raw", 4, "midriser", False),
    ("W4_G64_H64", 4, "midriser", True),
    ("W3_G64_H64", 3, "midriser", True),
]:
    if use_h:
        St = p1.apply_fwht(S, 64, False)
        Qt = p1.apply_fwht(Q_real, 64, False)
    else:
        St, Qt = S, Q_real
    Sq, _ = p1.quant_dequant_group(St, 64, bits, mode, bits < 8)
    lq = Qt @ Sq.T
    top16_q = torch.topk(lq, 16, dim=-1).indices
    top1_acc = (top16_q[:, 0] == top1_ref).float().mean().item()
    # overlap recall@16
    rec = 0.0
    for i in range(top16_ref.shape[0]):
        a = set(top16_ref[i].tolist())
        b = set(top16_q[i].tolist())
        rec += len(a & b) / 16.0
    rec /= top16_ref.shape[0]
    print(f"  Selector {label:12s} (size={S.numel()*(bits+16/64)/8/1e6:5.1f} MB x2): top1={top1_acc*100:5.1f}%  recall@16={rec*100:5.2f}%")

# 2. Extreme outlier experts: raw vs FWHT-64 vs D+FWHT-64
print("\n=== EXTREME OUTLIER EXPERTS: RAW vs FWHT-64 vs D+FWHT-64 ===")
data_off, idx = p1.parse_gguf_index(p1.GGUF_PATH)
with open(p1.GGUF_PATH, "rb") as f:
    for tname, eid in [
        ("blk.39.ffn_gate_exps.weight", 64),
        ("blk.39.ffn_gate_exps.weight", 48),
        ("blk.39.ffn_down_exps.weight", 79),
        ("blk.35.ffn_gate_exps.weight", 80),
        ("blk.7.ffn_down_exps.weight", 116),
        ("blk.0.ffn_gate_exps.weight", 228),
    ]:
        dims, gt, off = idx[tname]
        W = p1.read_gguf_experts_slice(f, data_off, dims, gt, off, eid, eid+1)[0]
        Wh = p1.apply_fwht(W, 64, False)
        Wdh = p1.apply_fwht(W, 64, True, seed=1337)
        s0 = p1.dist_stats(W)
        sh = p1.dist_stats(Wh)
        sdh = p1.dist_stats(Wdh)
        w4_0 = p1.sqnr_db(W, p1.quant_dequant_group(W, 64, 4, "midriser", True)[0])
        w4_h = p1.sqnr_db(Wh, p1.quant_dequant_group(Wh, 64, 4, "midriser", True)[0])
        w4_dh = p1.sqnr_db(Wdh, p1.quant_dequant_group(Wdh, 64, 4, "midriser", True)[0])
        w2_0 = p1.sqnr_db(W, p1.quant_dequant_group(W, 64, 2, "midriser", True)[0])
        w2_h = p1.sqnr_db(Wh, p1.quant_dequant_group(Wh, 64, 2, "midriser", True)[0])
        w2_dh = p1.sqnr_db(Wdh, p1.quant_dequant_group(Wdh, 64, 2, "midriser", True)[0])
        print(f"  {tname:29s} e{eid:<3d} kurt:{s0['excess_kurt']:6.1f}->{sh['excess_kurt']:5.1f}(DH:{sdh['excess_kurt']:5.1f}) | W4:{w4_0:5.2f}->{w4_h:5.2f}(DH:{w4_dh:5.2f}) | W2:{w2_0:4.2f}->{w2_h:4.2f}(DH:{w2_dh:4.2f})")
