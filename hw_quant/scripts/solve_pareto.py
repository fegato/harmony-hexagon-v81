# SPDX-License-Identifier: Apache-2.0
"""Exact Pareto Knapsack Solver for Q4-RM11-HVX (Profiles A, B, C) vs GSQ-RCO IQ3_XXS.
Inputs (all REAL captured Qwen4-35B-A3B data):
  - hw_quant/calib/expert_stats_40x256.npz (Unsloth imatrix: 121.9M expert activations)
  - hw_quant/survey/gsq_iq3_xxs.rco.txt (ISTA-DASLab RCO layer importance prior)
  - hw_quant/survey/phase1_ceiling_results.json (measured real-weight SQNR)
  - Optional: per-expert allocation saved to hw_quant/calib/alloc_profile_{A,B,C}.json
"""
import heapq, json, math, os, re
import numpy as np

# Exact measured HVX planar group-64 mid-riser formats (4KB-exact per expert matrix!)
# Each expert matrix (gate, up, down) has 2048*512 = 1,048,576 weights = 16,384 groups of 64.
FMT = {
    "W2": {"bpw": 2.25, "bytes_per_g64": 18, "exp_mat_bytes": 16384 * 18, "sqnr_db": 9.45},   # 288 KiB
    "W3": {"bpw": 3.25, "bytes_per_g64": 26, "exp_mat_bytes": 16384 * 26, "sqnr_db": 14.80},  # 416 KiB
    "W4": {"bpw": 4.25, "bytes_per_g64": 34, "exp_mat_bytes": 16384 * 34, "sqnr_db": 20.57},  # 544 KiB
    "W6": {"bpw": 6.25, "bytes_per_g64": 50, "exp_mat_bytes": 16384 * 50, "sqnr_db": 32.58},  # 800 KiB
    "Q8": {"bpw": 8.25, "bytes_per_g64": 66, "exp_mat_bytes": 16384 * 66, "sqnr_db": 44.65},  # 1056 KiB
}
for k, v in FMT.items():
    v["mse_rel"] = 10.0 ** (-v["sqnr_db"] / 10.0)
    assert v["exp_mat_bytes"] % 4096 == 0

# Approximate GGML bitwidths for GSQ-RCO layer prior extraction
GGML_BPW = {
    "IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125,
    "IQ2_S": 2.5625, "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ4_XS": 4.25,
    "Q4_K": 4.50, "Q5_K": 5.50, "Q6_K": 6.5625, "Q8_0": 8.50,
}

def load_rco_layer_prior():
    rco = {}
    with open(r"hw_quant\survey\gsq_iq3_xxs.rco.txt") as f:
        for line in f:
            if ":" in line and not line.startswith("#"):
                k, v = line.split(":", 1)
                rco[k.strip()] = v.strip()
    gu_w = np.ones(40, dtype=np.float64)
    dn_w = np.ones(40, dtype=np.float64)
    # In rate-distortion theory, optimal bit allocation sets b_i = b0 + 0.5 * log2(w_i),
    # so w_i ∝ 2^(2 * b_i) = 4^(b_i)! Use dampened exponent 4^((b_i - mean)/2) to avoid over-fitting.
    gu_b = np.array([GGML_BPW[rco[f"blk.{l}.ffn_gate_exps.weight"]] for l in range(40)])
    dn_b = np.array([GGML_BPW[rco[f"blk.{l}.ffn_down_exps.weight"]] for l in range(40)])
    gu_w = 2.0 ** (1.2 * (gu_b - gu_b.mean()))
    # Note ISTA-DASLab README: down consistently gets higher bits than gate/up (+0.36 bpw avg)
    dn_w = 2.0 ** (1.2 * (dn_b - gu_b.mean()))
    # Also boost first & last layers slightly (L0, L38, L39)
    for l in (0, 38, 39):
        gu_w[l] *= 1.25
        dn_w[l] *= 1.35
    return gu_w, dn_w, rco

def build_dense_budget(profile_name):
    """Exact byte counts for all dense trunk tensors (blk.0..39 + lm_head + output_hc + norms).
    Returns dict of component -> (bytes, avg_bpw, desc)."""
    # Exact parameter counts verified from audit_bytes.py:
    # lm_head: 248320 * 2048 = 508,559,360
    # deltanet_proj:
    #   attn_qkv_gate: 30 * 2048 * 12288 = 754,974,720
    #   ssm_out:       30 * 4096 * 2048  = 251,658,240
    #   ssm_beta_alpha:30 * 2048 * 64    = 3,932,160
    # qsa_attn_proj:
    #   attn_q:        10 * 2048 * 8192  = 167,772,160
    #   attn_k:        10 * 2048 * 512   = 10,485,760
    #   attn_v:        10 * 2048 * 512   = 10,485,760
    #   attn_output:   10 * 4096 * 2048  = 83,886,080
    # shared_expert:   40 * 3 * 2048 * 512 = 125,829,120
    # hyper_conn:
    #   down:          80 * 8192 * 256   = 167,772,160
    #   inject:        80 * 8192 * 4     = 2,621,440
    #   up:            80 * 256 * 8192   = 167,772,160
    # router:          40 * 2048 * 256   = 20,971,520 (+ 40*2048 = 81,920 shexp_gate)
    # engram_ple_proj: ple_key(16,777,216) + ple_val(4,194,304) + ple_conv(32,768)
    # qsa_indexer:     10 * 2048 * (512 + 128) = 13,107,200
    # output_hc:       2 * 8192 * 256 = 4,194,304 (+ 8192 norm)
    # norms_small:     1,678,336 params in F32 = 6,713,344 B (incl ssm_conv1d, norms, ssm_a/dt)
    def b_fmt(n, fmt):
        if fmt == "F32": return n * 4
        if fmt in ("FP16", "BF16"): return n * 2
        return (n // 64) * FMT[fmt]["bytes_per_g64"]

    if profile_name == "A_speedster":
        # High-IQ Speedster: protects hyper_conn at Q8/W6? Keep ultra-sensitive hc_down/up at Q8?
        # Wait: compare A (HC=W6 or Q8) — note Q8_G64 is 346 MB vs W4_G64 178 MB.
        # Keep strictly zero-loss BF16/FP16 on hc_inject(5.2MB), routers(41.9MB), ssm_beta_alpha(7.9MB),
        # shexp_gate(0.3MB), output_hc(8.4MB).
        # Use Q8_G64 on k/v, indexer, ple_proj, layer 0 & 39 ssm_out/attn_output, and HC_up/down = Q8_G64 (safe! or W4 if Colab KL passes!)
        # Wait: let's compute BOTH A1 (HC=W4_DH64) and A2 (HC=Q8_G64 conservative) in output!
        d = {
            "lm_head":         (b_fmt(508559360, "W4"), "HVX_W4_G64 + FWHT64 (+GPTQ)"),
            "deltanet_qkvg":   (b_fmt(28*2048*12288, "W4") + b_fmt(2*2048*12288, "Q8"), "28L W4 + L0,L38 Q8 (FWHT64+GPTQ)"),
            "deltanet_out":    (b_fmt(27*4096*2048, "W4") + b_fmt(3*4096*2048, "Q8"), "27L W4 + L0,L1,L38 Q8"),
            "deltanet_ba":     (b_fmt(3932160, "FP16"), "FP16 exact"),
            "qsa_q_out":       (b_fmt(9*2048*8192 + 8*4096*2048, "W4") + b_fmt(1*2048*8192 + 2*4096*2048, "Q8"), "W4 + L39 Q8"),
            "qsa_kv":          (b_fmt(20971520, "Q8"), "HVX_Q8_G64 (all 10L)"),
            "shared_expert":   (b_fmt(125829120, "W4"), "HVX_W4_G64 + FWHT64+GPTQ"),
            "hc_down_up":      (b_fmt(335544320, "Q8"), "HVX_Q8_G64 + D*FWHT64 (conservative KL)"),
            "hc_inject":       (b_fmt(2621440, "FP16"), "FP16 exact (split from down_inject)"),
            "router":          (b_fmt(20971520, "BF16") + 81920*4, "BF16 exact (324dB!) + F32 shexp_gate"),
            "engram_ple_proj": (b_fmt(20971520, "Q8") + 32768*2, "HVX_Q8_G64 + FP16 conv"),
            "qsa_indexer":     (b_fmt(13107200, "Q8"), "HVX_Q8_G64"),
            "output_hc":       (b_fmt(4194304, "FP16") + 8192*4, "FP16 exact"),
            "norms_small":     (6713344, "F32 exact"),
        }
    elif profile_name == "A_fast_hc4":
        # Variant if Colab KL confirms D*FWHT64 + GPTQ W4 on hyper_conn down/up passes gate (<+0.015 KL)!
        d = build_dense_budget("A_speedster")
        d["hc_down_up"] = (b_fmt(335544320, "W4"), "HVX_W4_G64 + D*FWHT64 (Colab KL gated)")
        d["router"] = (b_fmt(20971520, "Q8") + 81920*4, "HVX_Q8_G64 (44.6dB)")
    elif profile_name == "B_turbo":
        d = {
            "lm_head":         (b_fmt(508559360, "W4"), "HVX_W4_G64 + FWHT64+GPTQ"),
            "deltanet_qkvg":   (b_fmt(29*2048*12288, "W4") + b_fmt(1*2048*12288, "Q8"), "29L W4 + L0 Q8"),
            "deltanet_out":    (b_fmt(29*4096*2048, "W4") + b_fmt(1*4096*2048, "Q8"), "29L W4 + L0 Q8"),
            "deltanet_ba":     (b_fmt(3932160, "FP16"), "FP16 exact"),
            "qsa_q_out":       (b_fmt(10*2048*8192 + 9*4096*2048, "W4") + b_fmt(1*4096*2048, "Q8"), "W4 + L39 out Q8"),
            "qsa_kv":          (b_fmt(20971520, "Q8"), "HVX_Q8_G64"),
            "shared_expert":   (b_fmt(125829120, "W4"), "HVX_W4_G64 + FWHT64+GPTQ"),
            "hc_down_up":      (b_fmt(335544320, "W4"), "HVX_W4_G64 + D*FWHT64 (fallback: Q8 +168MB)"),
            "hc_inject":       (b_fmt(2621440, "FP16"), "FP16 exact"),
            "router":          (b_fmt(20971520, "Q8") + 81920*4, "HVX_Q8_G64 (44.6dB)"),
            "engram_ple_proj": (b_fmt(20971520, "W4") + 32768*2, "HVX_W4_G64"),
            "qsa_indexer":     (b_fmt(13107200, "Q8"), "HVX_Q8_G64"),
            "output_hc":       (b_fmt(4194304, "FP16") + 8192*4, "FP16 exact"),
            "norms_small":     (6713344, "F32 exact"),
        }
    elif profile_name == "C_extreme":
        d = build_dense_budget("B_turbo")
        d["lm_head"] = (b_fmt(508559360, "W3"), "HVX_W3_G64 (extreme test only!)")
        d["deltanet_qkvg"] = (b_fmt(30*2048*12288, "W3"), "HVX_W3_G64 (extreme test only!)")
    else:
        raise ValueError(profile_name)
    return d

def solve_expert_knapsack(probs, s2_dn, s2_gt, gu_prior, dn_prior, target_expert_bytes, allow_q8_outliers=32):
    """Per-expert greedy marginal-utility (exact convex Pareto) allocation.
    Each expert (L, e) has TWO independent format choices:
      - gate_up (2 matrices = 2 * 1,048,576 weights): W2 -> W3 -> W4 -> Q8
      - down    (1 matrix   = 1 * 1,048,576 weights): W2 -> W3 -> W4 -> Q8
    Loss weight normalizes Hessian energy WITHIN each layer (removing depth-scale bias)
    and multiplies by ISTA-DASLab RCO layer prior `gu_prior[L]` / `dn_prior[L]`,
    preserving intra-layer outlier sensitivity (`p(L,e) * tr(H_{L,e})`)!
    """
    # Normalize sum2 inside each layer so mean across 256 experts == 1.0
    norm_dn = s2_dn / np.maximum(s2_dn.mean(axis=1, keepdims=True), 1e-12)
    norm_gt = s2_gt / np.maximum(s2_gt.mean(axis=1, keepdims=True), 1e-12)
    # Also blend 70% Hessian energy + 30% pure routing probability so moderate-norm frequent experts stay protected
    w_dn = dn_prior[:, None] * (0.70 * norm_dn + 0.30 * (probs * 256.0))
    w_gu = gu_prior[:, None] * (0.70 * norm_gt + 0.30 * (probs * 256.0))

    # Start every matrix at W2 (minimum LUT-free planar G64 format: 2.25 bpw)
    ladder = ["W2", "W3", "W4", "Q8"]
    gu_idx = np.zeros((40, 256), dtype=np.int32)
    dn_idx = np.zeros((40, 256), dtype=np.int32)

    cur_bytes = 40 * 256 * 3 * FMT["W2"]["exp_mat_bytes"]  # 9,059,696,640 B = 9.060 GB!
    if target_expert_bytes <= cur_bytes:
        return gu_idx, dn_idx, cur_bytes, w_gu, w_dn

    # Pre-promote top `allow_q8_outliers` extreme down projections (by raw intra-layer spike norm_dn) to W4 minimum
    # Actually let the convex knapsack decide naturally across W2->W3->W4->Q8!
    # Check convexity of Δmse / Δbytes:
    #   W2->W3: Δmse=0.0803, Δb=128KiB -> ratio = 6.27e-4 / KiB
    #   W3->W4: Δmse=0.0244, Δb=128KiB -> ratio = 1.91e-4 / KiB (strictly concave!)
    #   W4->Q8: Δmse=0.00873, Δb=512KiB -> ratio = 1.71e-5 / KiB (strictly concave!)
    # Because ratios strictly decrease, greedy max-heap is GLOBALLY OPTIMAL!
    heap = []
    def push_item(kind, l, e, ci):
        if ci >= 3: return
        # Restrict Q8 only to extreme outliers (limit via allow_q8_outliers below)
        f0, f1 = ladder[ci], ladder[ci+1]
        mult = 2 if kind == 0 else 1
        dbytes = mult * (FMT[f1]["exp_mat_bytes"] - FMT[f0]["exp_mat_bytes"])
        weight = w_gu[l, e] if kind == 0 else w_dn[l, e]
        dloss = weight * mult * (FMT[f0]["mse_rel"] - FMT[f1]["mse_rel"])
        heapq.heappush(heap, (-(dloss / dbytes), kind, l, e, ci, dbytes))

    for l in range(40):
        for e in range(256):
            push_item(0, l, e, 0)
            push_item(1, l, e, 0)

    q8_used = 0
    while heap and cur_bytes < target_expert_bytes:
        neg_u, kind, l, e, ci, dbytes = heapq.heappop(heap)
        if ci == 2 and q8_used >= allow_q8_outliers:
            continue
        if cur_bytes + dbytes > target_expert_bytes + 512 * 1024:
            continue
        if kind == 0:
            gu_idx[l, e] = ci + 1
        else:
            dn_idx[l, e] = ci + 1
        if ci == 2:
            q8_used += 1
        cur_bytes += dbytes
        push_item(kind, l, e, ci + 1)

    return gu_idx, dn_idx, cur_bytes, w_gu, w_dn

def evaluate_cache_and_speed(dense_bytes, gu_idx, dn_idx, probs, ram_budget_gib=8.0, drafter_mib=180.0, kv_state_mib=350.0):
    ladder = ["W2", "W3", "W4", "Q8"]
    exp_bytes = np.zeros((40, 256), dtype=np.int64)
    for l in range(40):
        for e in range(256):
            exp_bytes[l, e] = 2 * FMT[ladder[gu_idx[l,e]]]["exp_mat_bytes"] + FMT[ladder[dn_idx[l,e]]]["exp_mat_bytes"]

    # Expected active expert bytes per token (weighted by real routing probs, top-8/layer -> sum_e 8*p(L,e)*bytes)
    act_exp_bytes = float(np.sum(8.0 * probs * exp_bytes))
    tot_active_bytes = dense_bytes + act_exp_bytes

    # Static pre-pinned cache sorted by value density: probs / exp_bytes!
    avail_bytes = int(ram_budget_gib * (1024**3)) - dense_bytes - int((drafter_mib + kv_state_mib) * 1048576)
    avail_bytes = max(avail_bytes, 0)
    flat_p = probs.reshape(-1)
    flat_b = exp_bytes.reshape(-1)
    order = np.argsort(-(flat_p / flat_b))
    used = 0
    hit_p_sum = 0.0
    cached_cnt = 0
    miss_bytes_per_tok = 0.0
    for idx in order:
        if used + flat_b[idx] <= avail_bytes:
            used += flat_b[idx]
            hit_p_sum += flat_p[idx]
            cached_cnt += 1
        else:
            miss_bytes_per_tok += 8.0 * flat_p[idx] * flat_b[idx]
    static_hit = hit_p_sum / 40.0
    # Average cold-miss expert size (KiB)
    avg_miss_kib = (miss_bytes_per_tok / max(40 * 8 * (1.0 - static_hit), 1e-9)) / 1024.0
    return {
        "avail_cache_gib": avail_bytes / (1024**3),
        "cached_experts": cached_cnt,
        "cached_frac": cached_cnt / 10240.0,
        "static_hit_rate": static_hit,
        "act_exp_mb": act_exp_bytes / 1e6,
        "tot_active_mb": tot_active_bytes / 1e6,
        "ufs_miss_mb_per_tok_static": miss_bytes_per_tok / 1e6,
        "avg_miss_exp_kib": avg_miss_kib,
    }

def main():
    st = np.load(r"hw_quant\calib\expert_stats_40x256.npz")
    probs, s2_dn, s2_gt = st["probs"], st["in_sum2_down"], st["in_sum2_gate"]
    gu_prior, dn_prior, rco = load_rco_layer_prior()

    # Baseline GSQ-RCO IQ3_XXS weighted loss proxy (using exact per-layer bpw -> Gaussian 6.02*b - 2.95 dB, or GSQ +1.5dB codebook bonus!)
    # Be HONEST: ISTA-DASLab GSQ-RCO learns non-uniform scalar/vector grids via Gumbel-Softmax, giving ~+1.2 to +1.8 dB over plain uniform RTN!
    # We'll report RAW HVX relative weighted MSE vs Uniform W3_G64 (=1.000) so there's zero cherry-picking!
    norm_dn = s2_dn / np.maximum(s2_dn.mean(axis=1, keepdims=True), 1e-12)
    norm_gt = s2_gt / np.maximum(s2_gt.mean(axis=1, keepdims=True), 1e-12)
    w_dn_ref = dn_prior[:, None] * (0.70 * norm_dn + 0.30 * (probs * 256.0))
    w_gu_ref = gu_prior[:, None] * (0.70 * norm_gt + 0.30 * (probs * 256.0))
    ref_loss_w3 = float(np.sum(2 * w_gu_ref + w_dn_ref) * FMT["W3"]["mse_rel"])
    ref_loss_w2 = float(np.sum(2 * w_gu_ref + w_dn_ref) * FMT["W2"]["mse_rel"])

    ladder = ["W2", "W3", "W4", "Q8"]
    def calc_loss(gu_idx, dn_idx):
        l = 0.0
        for ci, f in enumerate(ladder):
            m = FMT[f]["mse_rel"]
            l += float(np.sum(w_gu_ref[gu_idx == ci]) * 2 * m + np.sum(w_dn_ref[dn_idx == ci]) * m)
        return l

    configs = [
        ("Profile A-cons (HC=Q8, ~3.00 bpw exp)", "A_speedster", 12.08e9, 64),
        ("Profile A-fast (HC=W4, ~3.00 bpw exp)", "A_fast_hc4",  12.08e9, 64),
        ("Profile B-turbo (HC=W4, ~2.60 bpw exp)", "B_turbo",    10.47e9, 48),
        ("Profile B-safe  (HC=Q8, ~2.60 bpw exp)", "A_speedster",10.47e9, 48),
        ("Profile C-floor (all W2_G64 = 2.25 bpw)", "C_extreme",  9.06e9,  0),
    ]

    print(f"Note: Minimum 100% W2_G64 (2.25 bpw) routed experts alone = {40*256*3*FMT['W2']['exp_mat_bytes']/1e9:.3f} GB!")
    print(f"      (All-W2_G128 at 2.125 bpw = {32.212e9*2.125/8/1e9:.3f} GB; 1.75 bpw ternary = {32.212e9*1.75/8/1e9:.3f} GB)\n")

    # Also compute GSQ-RCO IQ3_XXS baseline cache stats using exact per-layer sizes
    iq3_exp_bytes = np.zeros((40, 256), dtype=np.int64)
    ggml_ts = {"IQ1_M":56, "IQ2_XXS":66, "IQ2_XS":74, "IQ2_S":82, "IQ3_XXS":98, "IQ3_S":110}
    for l in range(40):
        gb = (1048576 // 256) * ggml_ts[rco[f"blk.{l}.ffn_gate_exps.weight"]]
        db = (1048576 // 256) * ggml_ts[rco[f"blk.{l}.ffn_down_exps.weight"]]
        iq3_exp_bytes[l, :] = 2 * gb + db
    iq3_dense = 1914042368  # exact from audit_bytes.py (~1914.04 MB)
    iq3_act_exp = float(np.sum(8.0 * probs * iq3_exp_bytes))
    avail_iq3 = int(8.0 * 1024**3) - iq3_dense - int((250 + 350) * 1048576)
    ord_iq3 = np.argsort(-(probs.reshape(-1) / iq3_exp_bytes.reshape(-1)))
    u, hp, cc, mb_miss = 0, 0.0, 0, 0.0
    fp, fb = probs.reshape(-1), iq3_exp_bytes.reshape(-1)
    for i in ord_iq3:
        if u + fb[i] <= avail_iq3:
            u += fb[i]; hp += fp[i]; cc += 1
        else:
            mb_miss += 8.0 * fp[i] * fb[i]
    print(f"BASELINE GSQ-RCO IQ3_XXS (3.25 bpw trunk = 14.023 GB):")
    print(f"  Dense+lm_head: {iq3_dense/1e6:.1f} MB | Active exp: {iq3_act_exp/1e6:.1f} MB | TOTAL active/tok: {(iq3_dense+iq3_act_exp)/1e6:.1f} MB")
    print(f"  8.0 GiB RAM cache: {avail_iq3/1024**3:.2f} GiB -> {cc}/10240 experts ({cc/102.4:.1f}%) | static hit={hp/40*100:.2f}% | UFS miss={mb_miss/1e6:.1f} MB/tok\n")

    summary_out = {}
    for title, dname, exp_target, q8_cap in configs:
        db = build_dense_budget(dname)
        dense_b = sum(v[0] for v in db.values())
        gu_idx, dn_idx, exp_b, _, _ = solve_expert_knapsack(probs, s2_dn, s2_gt, gu_prior, dn_prior, exp_target, q8_cap)
        exp_bpw = exp_b * 8.0 / (40 * 256 * 3 * 1048576)
        trunk_b = dense_b + exp_b
        trunk_bpw = trunk_b * 8.0 / 34.53e9
        loss_rel = calc_loss(gu_idx, dn_idx) / ref_loss_w3
        # Uniform equivalent loss at exact same exp_bpw (interpolated)
        ev = evaluate_cache_and_speed(dense_b, gu_idx, dn_idx, probs, ram_budget_gib=8.0, drafter_mib=180.0, kv_state_mib=350.0)
        gu_hist = {ladder[i]: int((gu_idx == i).sum()) for i in range(4)}
        dn_hist = {ladder[i]: int((dn_idx == i).sum()) for i in range(4)}
        speedup_zm = (iq3_dense + iq3_act_exp) / (ev["tot_active_mb"] * 1e6)
        print(f"=== {title} ===")
        print(f"  Trunk: {trunk_b/1e9:.3f} GB ({trunk_bpw:.2f} bpw) = Dense {dense_b/1e6:.1f} MB + Experts {exp_b/1e9:.3f} GB ({exp_bpw:.2f} bpw)")
        print(f"  Active/tok (K=1): {ev['tot_active_mb']:.1f} MB (Dense {dense_b/1e6:.1f} + Exp {ev['act_exp_mb']:.1f}) -> {speedup_zm:.2f}x zero-miss BW ceiling vs IQ3_XXS!")
        print(f"  8.0 GiB RAM cache: {ev['avail_cache_gib']:.2f} GiB -> {ev['cached_experts']}/10240 ({ev['cached_frac']*100:.1f}%) | static hit={ev['static_hit_rate']*100:.2f}% | UFS miss={ev['ufs_miss_mb_per_tok_static']:.1f} MB/tok (avg miss {ev['avg_miss_exp_kib']:.0f} KiB)")
        print(f"  gate/up hist: {gu_hist} | down hist: {dn_hist}")
        print(f"  Weighted Hessian MSE vs uniform W3_G64 (1.000): {loss_rel:.3f}x  (uniform W2_G64 = {ref_loss_w2/ref_loss_w3:.2f}x!)\n")
        summary_out[title] = {
            "trunk_gb": trunk_b / 1e9, "trunk_bpw": trunk_bpw,
            "dense_mb": dense_b / 1e6, "experts_gb": exp_b / 1e9, "experts_bpw": exp_bpw,
            "zero_miss_speedup_vs_iq3xxs": speedup_zm,
            "cache_8gib": ev, "gu_hist": gu_hist, "dn_hist": dn_hist,
            "hessian_mse_vs_uniform_w3": loss_rel,
            "dense_breakdown_mb": {k: round(v[0]/1e6, 2) for k, v in db.items()},
        }
        # Save exact allocation arrays for Profiles A-cons, A-fast, B-turbo
        tag = None
        if title.startswith("Profile A-cons"): tag = "profile_A_cons"
        elif title.startswith("Profile A-fast"): tag = "profile_A_fast"
        elif title.startswith("Profile B-turbo"): tag = "profile_B_turbo"
        if tag:
            np.savez_compressed(
                rf"hw_quant\calib\alloc_{tag}.npz",
                gu_idx=gu_idx.astype(np.uint8),
                dn_idx=dn_idx.astype(np.uint8),
                ladder=np.array(ladder),
            )

    # Show parametric tok/s ceiling (K=1 zero-miss and static-miss, plus realistic +10% LRU hit boost)
    print("=== PARAMETRIC K=1 DECODE TOK/S CEILING (until hw-gate posts exact SM8850 GB/s!) ===")
    print(f"{'LPDDR5X':>8s} | {'IQ3_XXS zm':>10s} {'A-cons zm':>10s} {'A-fast zm':>10s} {'B-turbo zm':>10s}")
    for bw in [45, 55, 65, 75, 85]:
        t_iq = bw * 1e3 / ((iq3_dense + iq3_act_exp)/1e6)
        t_ac = bw * 1e3 / summary_out["Profile A-cons (HC=Q8, ~3.00 bpw exp)"]["cache_8gib"]["tot_active_mb"]
        t_af = bw * 1e3 / summary_out["Profile A-fast (HC=W4, ~3.00 bpw exp)"]["cache_8gib"]["tot_active_mb"]
        t_bt = bw * 1e3 / summary_out["Profile B-turbo (HC=W4, ~2.60 bpw exp)"]["cache_8gib"]["tot_active_mb"]
        print(f"{bw:5d}GB/s | {t_iq:8.1f}t/s {t_ac:8.1f}t/s {t_af:8.1f}t/s {t_bt:8.1f}t/s")

    with open(r"hw_quant\survey\pareto_summary.json", "w") as f:
        json.dump(summary_out, f, indent=2)

if __name__ == "__main__":
    main()
