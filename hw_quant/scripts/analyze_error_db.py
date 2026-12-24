# SPDX-License-Identifier: Apache-2.0
"""Analyze hermitdave BF16 group-64 error_db.json and oq_imatrix_report.json
plus compare ISTA-DASLab GSQ-RCO allocations across IQ2_S / Q2_K_XL / IQ3_XXS."""
import json, re
from collections import defaultdict

with open(r"hw_quant\survey\hermitdave_error_db.json", "r", encoding="utf-8") as f:
    edb = json.load(f)

layers = edb["layers"]
pcounts = edb["param_counts"]

def cat_hf(name):
    if "lm_head" in name: return "lm_head"
    if "embed_tokens" in name: return "embed_tokens"
    if "hyper_connection_mixer" in name: return "output_hc"
    if "hyper_connection" in name: return "hyper_conn"
    if "linear_attn.in_proj" in name or "linear_attn.out_proj" in name: return "deltanet_proj"
    if "linear_attn" in name: return "deltanet_small"
    if "self_attn.q_proj" in name or "self_attn.k_proj" in name or "self_attn.v_proj" in name or "self_attn.o_proj" in name:
        return "qsa_attn_proj"
    if "indexer" in name: return "qsa_indexer"
    if "shared_expert_gate" in name: return "shexp_gate"
    if "shared_expert" in name: return "shared_expert"
    if "mlp.gate.weight" in name: return "router"
    if "gate_up_proj" in name: return "routed_gate_up"
    if "down_proj" in name and "experts" in name: return "routed_down"
    if "ple" in name: return "ple_proj"
    return "other:" + name.split(".")[-2]

print(f"Total entries in hermitdave error_db: {len(layers)}")
agg = defaultdict(lambda: {b: 0.0 for b in ("2","3","4","6","8")})
pc_agg = defaultdict(int)
cnt_agg = defaultdict(int)
for name, d in layers.items():
    c = cat_hf(name)
    pc_agg[c] += pcounts.get(name, 0)
    cnt_agg[c] += 1
    for b in ("2","3","4","6","8"):
        if b in d:
            agg[c][b] += d[b]["error"]

print("\n=== SUMMED WEIGHTED QUANT LOSS BY CATEGORY (BF16, G64 affine, 524K real tokens) ===")
print(f"{'Category':22s} {'N':>4s} {'Params(M)':>9s} {'err@2b':>11s} {'err@3b':>11s} {'err@4b':>11s} {'err@6b':>11s} {'err@8b':>11s}")
for c in sorted(agg.keys(), key=lambda k: -agg[k]["4"]):
    e = agg[c]
    print(f"{c:22s} {cnt_agg[c]:4d} {pc_agg[c]/1e6:9.2f} {e['2']:11.4e} {e['3']:11.4e} {e['4']:11.4e} {e['6']:11.4e} {e['8']:11.4e}")

print("\n=== MARGINAL LOSS SAVED PER EXTRA BYTE (Δerr / ΔMB) for dense upgrades ===")
print(f"{'Category':22s} {'ΔMB(4->6)':>9s} {'Δerr/MB(4->6)':>14s} {'Δerr/MB(6->8)':>14s} {'Δerr/MB(3->4)':>14s} {'Δerr/MB(2->3)':>14s}")
for c in sorted(agg.keys(), key=lambda k: -(agg[k]["4"]-agg[k]["6"])/max(pc_agg[k],1)):
    pc = pc_agg[c]
    if pc == 0 or c == "embed_tokens": continue
    e = agg[c]
    dmb2 = pc * 2 / 8 / 1e6
    dmb1 = pc * 1 / 8 / 1e6
    print(f"{c:22s} {dmb2:9.2f} {(e['4']-e['6'])/dmb2:14.4e} {(e['6']-e['8'])/dmb2:14.4e} {(e['3']-e['4'])/dmb1:14.4e} {(e['2']-e['3'])/dmb1:14.4e}")

print("\n=== TOP 15 MOST SENSITIVE INDIVIDUAL DENSE LAYERS AT 4-BIT (by error/MB) ===")
rows = []
for name, d in layers.items():
    c = cat_hf(name)
    if c in ("routed_gate_up","routed_down","embed_tokens"): continue
    pc = pcounts.get(name, 1)
    mb = pc * 2 / 8 / 1e6
    rows.append(((d["4"]["error"] - d["6"]["error"]) / mb, d["4"]["error"], pc/1e6, name))
rows.sort(reverse=True)
for r in rows[:20]:
    print(f"  derr/dMB={r[0]:.3e}  err@4b={r[1]:.3e}  params={r[2]:6.2f}M  {r[3]}")

print("\n=== ROUTED EXPERTS LOSS PER LAYER (gate_up vs down @ 2b and 3b) ===")
gu_err, dn_err = {}, {}
for name, d in layers.items():
    m = re.search(r"layers\.(\d+)\.", name)
    if not m: continue
    li = int(m.group(1))
    if "gate_up_proj" in name: gu_err[li] = (d["2"]["error"], d["3"]["error"], d["4"]["error"])
    if "down_proj" in name and "experts" in name: dn_err[li] = (d["2"]["error"], d["3"]["error"], d["4"]["error"])
for li in sorted(set(gu_err) | set(dn_err)):
    g = gu_err.get(li, (0,0,0))
    dn = dn_err.get(li, (0,0,0))
    if li in (0,1,2,3,4,7,11,15,19,23,27,31,35,38,39):
        print(f"  L{li:02d}: gate_up 2b={g[0]:.2e} 3b={g[1]:.2e} 4b={g[2]:.2e} | down 2b={dn[0]:.2e} 3b={dn[1]:.2e} 4b={dn[2]:.2e}")

with open(r"hw_quant\survey\oq_imatrix_report.json", "r", encoding="utf-8") as f:
    oq = json.load(f)
print("\n=== oq_imatrix_report expert_coverage & zero_count_experts ===")
print("expert_coverage:", json.dumps(oq.get("expert_coverage"), indent=2)[:800])
zce = oq.get("zero_count_experts")
print("zero_count_experts type/len:", type(zce).__name__, len(zce) if hasattr(zce,"__len__") else zce)
if isinstance(zce, dict):
    print("  sample:", list(zce.items())[:10])
elif isinstance(zce, list):
    print("  sample:", zce[:10])
