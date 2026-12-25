# SPDX-License-Identifier: Apache-2.0
"""Pin exact SM8850 Redmagic 11 Pro 3-tier dual-ceiling decode tok/s projections
using hw-gate (#25) REAL MEASURED silicon numbers:
  - uDMA srcbypass=1 DDR->VTCM: 75.36 GB/s (0% HVX cycles)
  - HVX vgather.w LUT in-BW:    22.7 GB/s (IQ* -> i8) | vgather.h+vmpy.hf: 16.6 GB/s (IQ* -> FP16)
  - HVX planar W4_G64->i8:      320.0 GB/s in | W4_G64->FP16: 75.4 GB/s in | W3_G64->i8: 163.1 GB/s in
  - Oryon CPU memcpy (Tier2->1): 54.9 GB/s (4T fixed 2P+2p; 58.5 GB/s 6T free-run)
  - UFS 4.1 O_DIRECT QD8 (1.18M): 3,551.4 MB/s (3.5514 GB/s)
  - Engram 16x4KB QD16:         0.12 ms/tok (528.9 MB/s, 0 MB RAM)
  - Simultaneous 32-bit DSP VA: 3.50 GiB (3,584 MiB) -> Tier 1 pinned!
  - Total safe rpcmem_alloc2:   8.00 GiB prod (9.50 GiB measured max, 0 lmkd kills)
"""
import json, numpy as np, sys
sys.path.insert(0, r"hw_quant\scripts")
import solve_pareto as sp

UDMA_GBS   = 75.36
VGATHER_I8 = 22.70
PLANAR_W4  = 320.0
PLANAR_W3  = 163.1
CPU_CPY_GBS = 54.91
UFS_GBS    = 3.5514
ENGRAM_MS  = 0.12
TIER1_BYTES = int(3.50 * 1024**3)
TOTAL_BYTES = int(8.50 * 1024**3)  # safe prod (1.0 GiB below 9.50 GiB measured max)
STAGING_BYTES = 96 * 1048576       # 96 MiB Tier-1 ping-pong staging ring
KV_STATE_BYTES = 260 * 1048576     # K8V4 32K ctx (~200 MiB) + 30 DeltaNet states (~31 MiB) + scratch
SHORTLIST_BYTES = int(64.1e6)      # 63.57 MB 1-bit lm_head + 0.49 MB rnorm

def fmt_b(n, f):
    if f == "F32": return n * 4
    if f in ("FP16", "BF16"): return n * 2
    return (n // 64) * sp.FMT[f]["bytes_per_g64"]

def dense_bytes_profile(lm_fmt, hc_fmt, ao_fmt, qkv_fmt="W4", ple_fmt="Q8", hi_layers=2, router_fmt="BF16"):
    # Exact parameter counts matching audit_bytes.py
    b = 0
    b += fmt_b(508559360, lm_fmt)
    n_gdn_hi = min(hi_layers, 2)
    n_qsa_hi = 1 if hi_layers >= 2 else 0
    b += fmt_b((30 - n_gdn_hi) * 2048 * 12288, qkv_fmt) + fmt_b(n_gdn_hi * 2048 * 12288, "Q8")
    b += fmt_b((30 - n_gdn_hi) * 4096 * 2048, "W4") + fmt_b(n_gdn_hi * 4096 * 2048, "Q8")
    b += fmt_b(3932160, "FP16")  # beta/alpha
    b += fmt_b((10 - n_qsa_hi) * 2048 * 8192, "W4") + fmt_b(n_qsa_hi * 2048 * 8192, "Q8")
    b += fmt_b((10 - n_qsa_hi) * 4096 * 2048, ao_fmt) + fmt_b(n_qsa_hi * 4096 * 2048, "Q8")
    b += fmt_b(20971520, "Q8")   # k/v
    b += fmt_b(125829120, "W4")  # shared experts
    b += fmt_b(335544320, hc_fmt)
    b += fmt_b(2621440, "FP16")  # hc_inject
    b += fmt_b(20971520, router_fmt) + 81920 * 4
    b += fmt_b(20971520, ple_fmt) + 32768 * 2
    b += fmt_b(13107200, "Q8")   # indexer
    b += fmt_b(4194304, "FP16") + 8192 * 4  # output_hc
    b += 6713344  # norms_small F32
    return b

st = np.load(r"hw_quant\calib\expert_stats_40x256.npz")
probs, s2_dn, s2_gt = st["probs"], st["in_sum2_down"], st["in_sum2_gate"]
gu_prior, dn_prior, rco = sp.load_rco_layer_prior()

ggml_ts = {"IQ1_M":56, "IQ2_XXS":66, "IQ2_XS":74, "IQ2_S":82, "IQ3_XXS":98, "IQ3_S":110}
iq3_exp_b = np.zeros((40, 256), dtype=np.int64)
for l in range(40):
    gb = (1048576 // 256) * ggml_ts[rco[f"blk.{l}.ffn_gate_exps.weight"]]
    db = (1048576 // 256) * ggml_ts[rco[f"blk.{l}.ffn_down_exps.weight"]]
    iq3_exp_b[l, :] = 2 * gb + db

ladder = ["W2", "W3", "W4", "Q8"]

def sim_3tier(name, dense_b, exp_b_mat, is_iq_exp, is_iq_dense, drafter_mb=144.0, has_1bit=True, lru_miss_cut=0.5):
    """Exact 3-tier memory + dual-ceiling time model (K=1 decode, ms/tok).
    Tier 1: pinned in 3.50 GiB DSP VA (dense + drafter + KV + staging + hottest experts)
    Tier 2: warm host rpcmem (remaining up to 8.50 GiB total) -> CPU memcpy into Tier-1 ring (overlapped!)
    Tier 3: UFS 4.1 O_DIRECT QD8 @ 3.5514 GB/s (overlapped behind hit-first experts!)
    lru_miss_cut: realistic single-topic SLRU locality halves static cold-miss rate (0.5x); also report raw static (1.0x)!
    """
    fixed_t1 = dense_b + int(drafter_mb * 1e6) + KV_STATE_BYTES + STAGING_BYTES + (SHORTLIST_BYTES if has_1bit else 0)
    t1_exp_cap = max(0, TIER1_BYTES - fixed_t1)
    t2_exp_cap = max(0, TOTAL_BYTES - TIER1_BYTES)

    fp = probs.reshape(-1)
    fb = exp_b_mat.reshape(-1)
    order = np.argsort(-(fp / fb))
    u1, u2 = 0, 0
    n1, n2 = 0, 0
    h1, h2 = 0.0, 0.0
    b_t1_tok, b_t2_tok, b_t3_tok = 0.0, 0.0, 0.0
    for i in order:
        if u1 + fb[i] <= t1_exp_cap:
            u1 += fb[i]; n1 += 1; h1 += fp[i]; b_t1_tok += 8.0 * fp[i] * fb[i]
        elif u2 + fb[i] <= t2_exp_cap:
            u2 += fb[i]; n2 += 1; h2 += fp[i]; b_t2_tok += 8.0 * fp[i] * fb[i]
        else:
            b_t3_tok += 8.0 * fp[i] * fb[i]
    h1 /= 40.0; h2 /= 40.0; h3 = 1.0 - h1 - h2
    act_exp_b = b_t1_tok + b_t2_tok + b_t3_tok
    tot_act_b = dense_b + act_exp_b

    # Dual-ceiling compute/DMA time (zero-miss, ms/tok):
    # Dense read time via uDMA 75.36 GB/s (note: IQ3_XXS has ~150 MB IQ4_XS dense -> vgather minor; mainly K-quants)
    t_dense_dma = (dense_b / 1e9) / UDMA_GBS * 1000.0
    # Expert read time vs unpack time:
    t_exp_dma = (act_exp_b / 1e9) / UDMA_GBS * 1000.0
    if is_iq_exp:
        # REAL SILICON #25: vgather.w saturates at 22.7 GB/s in (i8) / 16.6 GB/s in (FP16)!
        t_exp_unpack = (act_exp_b / 1e9) / VGATHER_I8 * 1000.0
    else:
        # REAL SILICON #25: planar W4->i8 = 320 GB/s in, W3->i8 = 163.1 GB/s in -> completely hidden behind uDMA!
        t_exp_unpack = (act_exp_b / 1e9) / PLANAR_W3 * 1000.0
    t_exp_exec = max(t_exp_dma, t_exp_unpack)
    t_zm = t_dense_dma + t_exp_exec + ENGRAM_MS

    # Tier-2 CPU memcpy shares LPDDR5X bus (concurrent cap ~64 GB/s per #25, so add marginal contention ~0.5x copy time)
    t_t2_extra = 0.5 * ((b_t2_tok / 1e9) / CPU_CPY_GBS * 1000.0)
    # Tier-3 UFS O_DIRECT QD8 (overlaps with Tier-1+2 expert compute within each layer; residual exposed when UFS > hit compute)
    t_ufs_static = (b_t3_tok / 1e9) / UFS_GBS * 1000.0
    t_ufs_lru = t_ufs_static * lru_miss_cut
    # Per-layer overlap: hit experts execute while UFS streams misses -> max(t_exp_exec, t_ufs)
    t_real_static = t_dense_dma + max(t_exp_exec, t_ufs_static) + t_t2_extra + ENGRAM_MS
    t_real_lru    = t_dense_dma + max(t_exp_exec, t_ufs_lru)    + t_t2_extra + ENGRAM_MS

    print(f"{name:32s} | trk={((dense_b+fb.sum())/1e9):5.2f}G | dns={dense_b/1e6:6.0f}M act={tot_act_b/1e6:6.0f}M | T1={n1:4d}({h1*100:4.1f}%) T2={n2:4d}({h2*100:4.1f}%) T3={h3*100:4.1f}%({b_t3_tok/1e6:4.1f}M) | zm={1000/t_zm:4.1f}  lru={1000/t_real_lru:4.1f}  cold={1000/t_real_static:4.1f} t/s  (exp:{t_exp_dma:.1f}ms dma / {t_exp_unpack:.1f}ms unpk, ufs:{t_ufs_static:.1f}ms)")
    return {"name": name, "trunk_gb": round((dense_b+int(fb.sum()))/1e9, 3), "dense_mb": round(dense_b/1e6, 1),
            "act_mb": round(tot_act_b/1e6, 1), "t1_exp": n1, "t1_hit_pct": round(h1*100, 1),
            "t2_exp": n2, "t2_hit_pct": round(h2*100, 1), "t3_miss_pct": round(h3*100, 1),
            "ufs_static_mb": round(b_t3_tok/1e6, 1), "zm_tps": round(1000/t_zm, 1),
            "lru_tps": round(1000/t_real_lru, 1), "cold_tps": round(1000/t_real_static, 1),
            "exp_dma_ms": round(t_exp_dma, 2), "exp_unpack_ms": round(t_exp_unpack, 2), "ufs_static_ms": round(t_ufs_static, 2)}

def make_exp_mat(target_gb, q8_cap):
    gu, dn, _, _, _ = sp.solve_expert_knapsack(probs, s2_dn, s2_gt, gu_prior, dn_prior, target_gb*1e9, q8_cap)
    m = np.zeros((40, 256), dtype=np.int64)
    for l in range(40):
        for e in range(256):
            m[l, e] = 2 * sp.FMT[ladder[gu[l,e]]]["exp_mat_bytes"] + sp.FMT[ladder[dn[l,e]]]["exp_mat_bytes"]
    return m

e_300 = make_exp_mat(12.08, 64)
e_260 = make_exp_mat(10.47, 48)
e_225 = make_exp_mat(9.06, 0)

print("=== REAL SM8850 SILICON PROJECTIONS (uDMA=75.36 GB/s, vgather=22.7 GB/s, UFS QD8=3.55 GB/s, T1=3.5G VA, Total=8.5G RAM) ===")
print("Columns: K=1 plain decode tok/s (NO speculative decoding yet! MTP-1/DFlash2 adds 1.4x-2.5x on top!)\n")
rows = [
    sim_3tier("IQ3_XXS baseline (vgather i8)", 1914042368, iq3_exp_b, True, True, drafter_mb=144.0, has_1bit=False),
    sim_3tier("Hybrid (B_safe dns + IQ3 exp)", dense_bytes_profile("W6","Q8","W6"), iq3_exp_b, True, False),
    sim_3tier("A_cons (lm=Q8, hc=Q8, 3.00b)",  dense_bytes_profile("Q8","Q8","Q8", hi_layers=3), e_300, False, False),
    sim_3tier("A_fast (lm=W6, hc=W4, 3.00b)",  dense_bytes_profile("W6","W4","W6"), e_300, False, False),
    sim_3tier("B_safe (lm=W6, hc=Q8, 2.60b)",  dense_bytes_profile("W6","Q8","W6"), e_260, False, False),
    sim_3tier("B_turbo (lm=W6, hc=W4, 2.60b)", dense_bytes_profile("W6","W4","W4", ple_fmt="W4"), e_260, False, False),
    sim_3tier("B_turbo_lm4 (lm=W4,hc=W4,2.6b)",dense_bytes_profile("W4","W4","W4", ple_fmt="W4"), e_260, False, False),
    sim_3tier("C_floor (all W2, lm=W4) [GATE]",dense_bytes_profile("W4","W4","W4", qkv_fmt="W3", ple_fmt="W4", hi_layers=0, router_fmt="Q8"), e_225, False, False),
]

with open(r"hw_quant\survey\sm8850_silicon_projections.json", "w") as f:
    json.dump(rows, f, indent=2)
