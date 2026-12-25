# SPDX-License-Identifier: Apache-2.0
"""Local verification of intelligence-first profiles (W4_max, A_iq, A_cons, B_safe, B_turbo),
exact SM8850 3-tier silicon projections (#25), and spec-exact v1 dflash2_hvx_w4q8.q4d export."""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, r"hw_quant")
import colab_quantize_qwen4_hvx as cq

# 1. Exact profile allocation & pinned SM8850 (#25) 3-tier projections on REAL Unsloth 121.9M acts
im = cq.parse_gguf_imatrix(r"hw_quant\calib\imatrix_unsloth.gguf_file")
rco = open(r"hw_quant\survey\gsq_iq3_xxs.rco.txt").read()

# Dense param counts matching exact Qwen4-35B-A3B geometry
def calc_dense_bytes(pc: dict) -> tuple:
    b_per_w = {"W2": 2.25/8, "W3": 3.25/8, "W4": 4.25/8, "W6": 6.25/8, "Q8": 8.25/8, "BF16": 2.0, "FP16": 2.0, "F32": 4.0}
    hi_set = set(pc["hi_layers_q8"])
    dense_b = 0
    for l in range(40):
        hi = l in hi_set
        is_qsa = (l % 4 == 3)
        # HC: attn + ffn (down [256,8192], up [8192,256], inject [4,8192] FP16, norm [8192] F32)
        dense_b += 2 * (2 * 256 * 8192 * b_per_w[pc["hc_fmt"]] + 4 * 8192 * 2 + 8192 * 4)
        if is_qsa:
            dense_b += 8192 * 2048 * b_per_w["Q8" if hi else pc["attn_q_fmt"]]
            dense_b += 2 * 512 * 2048 * b_per_w["Q8"]
            dense_b += 2048 * 4096 * b_per_w["Q8" if hi else pc["ao_fmt"]]
            dense_b += (512 + 128) * 2048 * b_per_w["Q8"]  # indexer q/k
            dense_b += (256 + 256 + 128 + 128) * 4
        else:
            dense_b += (8192 + 4096) * 2048 * b_per_w["Q8" if hi else pc["dn_qkv_fmt"]]
            dense_b += 2048 * 4096 * b_per_w["Q8" if hi else pc["ssm_out_fmt"]]
            dense_b += 64 * 2048 * 2  # beta/alpha FP16
            dense_b += (8192 * 4 + 32 + 32 + 128) * 4
        if l == 1:
            dense_b += (8192 + 2048) * 2048 * b_per_w[pc["ple_fmt"]]
            dense_b += (3 * 8192 + 8192 * 4) * 4
        # MoE dense: router + shared_expert (3 x 512 x 2048) + shared_gate
        dense_b += 256 * 2048 * b_per_w[pc["router_fmt"]]
        dense_b += 3 * 512 * 2048 * b_per_w[pc["shexp_fmt"]]
        dense_b += 2048 * 4
    # output_hc
    dense_b += 2 * 256 * 8192 * b_per_w[pc["hc_fmt"]] + 8192 * 4
    # K8V4 kv_v_center (20 KiB)
    dense_b += 10 * 512 * 4
    lm_b = int(248320 * 2048 * b_per_w[pc["lm_fmt"]])
    short_b = 248320 * 256 + 248320 * 2  # 63.57 MB + 485 KiB
    return int(dense_b), lm_b, short_b

# Real SM8850 silicon constants from hw-gate #25
RAM_TOTAL = 8.50 * (1024 ** 3)  # T1=3.50 GiB DSP VA + T2=5.00 GiB warm host RAM
KV_STATE_OVERHEAD = 0.45 * (1024 ** 3)  # GDN 60M + KV/indexer + runtime
UDMA_BWS = 75.36e9    # srcbypass=1 GB/s
T2_MEMCPY_BWS = 55.0e9
UFS_QD8_BWS = 3.5514e9
ENGRAM_S = 0.00012
UNPACK_GBS = {"W2": 190.0e9, "W3": 163.1e9, "W4": 320.0e9, "W6": 210.0e9, "Q8": 450.0e9}

summary = {}
print(f"{'Profile':8s} {'Dense+LM':>9s} {'Experts':>8s} {'Trunk GB':>9s} {'AvgBPW':>7s} {'MaxExpK':>8s} {'Cached':>7s} {'Hit%':>6s} {'Unpk ms':>8s} {'ZM t/s':>7s} {'SLRU':>7s} {'Cold':>7s}")
print("-" * 108)
for pn in ("W4_max", "A_iq", "A_cons", "B_safe", "B_turbo"):
    pc = cq.PROFILES[pn]
    gi, di, probs, counts = cq.solve_expert_allocation(
        im, rco, pc["exp_target_gb"], pc["q8_outliers"],
        min_exp_fmt=pc["min_exp_fmt"], w6_outliers=pc["w6_outliers"],
    )
    dense_b, lm_b, short_b = calc_dense_bytes(pc)
    exp_sz = np.zeros((40, 256), dtype=np.int64)
    exp_unpk = np.zeros((40, 256), dtype=np.float64)
    for l in range(40):
        for e in range(256):
            fg, fd = cq.LADDER[int(gi[l, e])], cq.LADDER[int(di[l, e])]
            bg, bd = cq.FMT_META[fg]["exp_b"], cq.FMT_META[fd]["exp_b"]
            exp_sz[l, e] = 2 * bg + bd
            exp_unpk[l, e] = (2 * bg) / UNPACK_GBS[fg] + bd / UNPACK_GBS[fd]
    tot_exp_b = int(exp_sz.sum())
    max_exp_b = int(exp_sz.max())
    assert max_exp_b <= cq.VTCM_MAX_EXPERT_BYTES, f"{pn} max_exp {max_exp_b} > VTCM!"
    trunk_b = dense_b + lm_b + short_b + tot_exp_b
    avg_bpw = tot_exp_b * 8.0 / (40 * 256 * 3 * 512 * 2048)

    # Expected active routed expert bytes/tok (top-8 weighted by real routing prob)
    act_exp_b = float((8.0 * probs * exp_sz).sum())
    act_unpk_s = float((8.0 * probs * exp_unpk).sum())
    # With 1-bit shortlist top-1024 exact rerank on lm_head: 64.1 MB + (1024/248320)*lm_b
    lm_eff_b = short_b + (1024.0 / 248320.0) * lm_b
    act_dense_b = dense_b + lm_eff_b
    dense_unpk_s = act_dense_b / 280.0e9

    # Cache hit rate inside remaining RAM after resident dense + lm_head + shortlist + KV/state
    cache_budget = max(0.0, RAM_TOTAL - (dense_b + lm_b + short_b) - KV_STATE_OVERHEAD)
    t1_budget = max(0.0, 3.50 * (1024 ** 3) - (dense_b + lm_b + short_b) - 0.15 * (1024 ** 3))
    flat_p = probs.reshape(-1)
    flat_sz = exp_sz.reshape(-1)
    order = np.argsort(-flat_p)
    used = 0
    cached = 0
    hit_mass = 0.0
    t1_mass = 0.0
    miss_bytes_tok = 0.0
    t2_bytes_tok = 0.0
    for idx in order:
        sz = int(flat_sz[idx])
        p = float(flat_p[idx])
        if used + sz <= cache_budget:
            if used + sz <= t1_budget:
                t1_mass += p
            else:
                t2_bytes_tok += 8.0 * p * sz
            used += sz
            cached += 1
            hit_mass += p
        else:
            miss_bytes_tok += 8.0 * p * sz
    hit_pct = 100.0 * hit_mass / 40.0
    # Zero-miss (all active experts in T1), realistic SLRU (empirical +5% temporal locality uplift capped at 99%), cold static miss
    t_dma_core = (act_dense_b + act_exp_b) / UDMA_BWS
    t_unpk = dense_unpk_s + act_unpk_s
    t_core = max(t_dma_core, t_unpk) + 0.0020 + ENGRAM_S  # +2.0 ms attention/GDN/HC/sync overhead
    t_t2 = t2_bytes_tok / T2_MEMCPY_BWS * 0.35  # overlapped async T2->T1 staging
    t_ufs_cold = miss_bytes_tok / UFS_QD8_BWS
    # Overlapped layer pipelining: hide up to 65% of UFS under compute+DMA
    t_cold = max(t_core + t_t2, t_ufs_cold * 0.90 + 0.003)
    # SLRU dynamic hit rate lift (~30% miss reduction via within-prompt expert locality)
    t_ufs_slru = (miss_bytes_tok * 0.65) / UFS_QD8_BWS
    t_slru = max(t_core + t_t2, t_ufs_slru * 0.90 + 0.003)

    gu_h = {cq.LADDER[i]: int((gi == i).sum()) for i in range(len(cq.LADDER)) if (gi == i).any()}
    dn_h = {cq.LADDER[i]: int((di == i).sum()) for i in range(len(cq.LADDER)) if (di == i).any()}
    summary[pn] = {
        "dense_plus_lm_gb": round((dense_b + lm_b + short_b) / 1e9, 3),
        "experts_gb": round(tot_exp_b / 1e9, 3),
        "trunk_gb": round(trunk_b / 1e9, 3),
        "trunk_gib": round(trunk_b / (1024 ** 3), 3),
        "avg_exp_bpw": round(avg_bpw, 3),
        "max_exp_kib": max_exp_b // 1024,
        "cached_experts": cached,
        "static_hit_pct": round(hit_pct, 1),
        "unpack_ms": round(t_unpk * 1e3, 2),
        "zm_tps": round(1.0 / t_core, 1),
        "slru_tps": round(1.0 / t_slru, 1),
        "cold_tps": round(1.0 / t_cold, 1),
        "gu_hist": gu_h, "dn_hist": dn_h,
    }
    print(f"{pn:8s} {(dense_b+lm_b+short_b)/1e9:8.3f}G {tot_exp_b/1e9:7.3f}G {trunk_b/1e9:8.3f}G {avg_bpw:7.3f} {max_exp_b//1024:7d}K {cached:7d} {hit_pct:5.1f}% {t_unpk*1e3:7.2f}ms {1/t_core:7.1f} {1/t_slru:7.1f} {1/t_cold:7.1f}")

with open(r"hw_quant\survey\intelligence_first_profiles.json", "w") as f:
    json.dump(summary, f, indent=2)

# 2. Export spec-exact v1 dflash2_hvx_w4q8.q4d (keeping legacy .q4d.bin untouched for hw-gate #43)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
man = cq.pack_dflash2(
    r"hw_quant\out", dev,
    local_safetensors=r"models\dflash2\model.safetensors",
)
min_w4 = min(t["sqnr_db"] for t in man["tensors"] if t.get("fmt") == "W4")
min_q8 = min(t["sqnr_db"] for t in man["tensors"] if t.get("fmt") == "Q8")
print(f"[DFlash2 Q4DF v1] min W4 SQNR={min_w4:.2f} dB, min Q8 SQNR={min_q8:.2f} dB, sha256={man['sha256'][:16]}...")
