# SPDX-License-Identifier: Apache-2.0
"""Exact dense + active-per-token byte audit for Qwen4-35B-A3B:
GSQ-RCO IQ3_XXS vs Q4-RM11-HVX candidate formats.
Reads exact tensor shapes from local UD-Q6_K_XL GGUF (read-only) and
allocation types from downloaded GSQ-RCO .rco-allocation.txt files.
"""
import struct, re, os

GGUF_TYPES = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
GGML_BLOCK_INFO = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q8_0": (32, 34), "Q8_1": (32, 36),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144),
    "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98),
    "IQ1_S": (256, 50), "IQ4_NL": (32, 18), "IQ3_S": (256, 110),
    "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56),
}

def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")

def skip_val(f, t):
    if t == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_TYPES:
            f.seek(struct.calcsize("<" + GGUF_TYPES[et]) * cnt, 1)
        else:
            for _ in range(cnt):
                skip_val(f, et)
    else:
        f.seek(struct.calcsize("<" + GGUF_TYPES[t]), 1)

def load_gguf_shapes(path):
    shapes = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            skip_val(f, t)
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            shapes[name] = dims
    return shapes

def load_rco(path):
    alloc = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, v = line.split(":", 1)
            alloc[k.strip()] = v.strip()
    return alloc

def nbytes_ggml(dims, tname):
    ne = 1
    for d in dims:
        ne *= d
    bs, ts = GGML_BLOCK_INFO[tname]
    assert ne % bs == 0, (dims, tname)
    return (ne // bs) * ts

def classify_tensor(name):
    if name == "token_embd.weight":
        return "token_embd"
    if name == "output.weight":
        return "lm_head"
    if name.startswith("output_hc_"):
        return "output_hc"
    if name.startswith("blk.40."):
        return "mtp_blk40"
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    if not m:
        return "other"
    sub = m.group(2)
    if sub in ("ffn_gate_exps.weight", "ffn_up_exps.weight"):
        return "routed_gate_up"
    if sub == "ffn_down_exps.weight":
        return "routed_down"
    if "shexp" in sub and sub.endswith(".weight") and "inp" not in sub:
        return "shared_expert"
    if sub in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"):
        return "router"
    if sub.startswith("hc_") and ("down_inject" in sub or "up" in sub):
        return "hyper_conn"
    if sub.startswith("ple_") and sub in ("ple_key.weight", "ple_value.weight", "ple_conv1d.weight"):
        return "engram_ple_proj"
    if sub in ("attn_qkv_gate.weight", "ssm_out.weight", "ssm_beta_alpha.weight"):
        return "deltanet_proj"
    if sub in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"):
        return "qsa_attn_proj"
    if sub.startswith("indexer.") and sub.endswith("_proj.weight"):
        return "qsa_indexer_proj"
    return "norms_small"

shapes = load_gguf_shapes(r"<STRATA_ROOT>/models\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf")
rco = load_rco(r"hw_quant\survey\gsq_iq3_xxs.rco.txt")

cats_params = {}
cats_bytes = {}
cats_types = {}
for name, dims in shapes.items():
    tname = rco[name]
    ne = 1
    for d in dims:
        ne *= d
    nb = nbytes_ggml(dims, tname)
    c = classify_tensor(name)
    cats_params[c] = cats_params.get(c, 0) + ne
    cats_bytes[c] = cats_bytes.get(c, 0) + nb
    cats_types.setdefault(c, set()).add(tname)

print("=== GSQ-RCO IQ3_XXS EXACT BREAKDOWN BY COMPONENT ===")
print(f"{'Category':20s} {'Params(M)':>10s} {'Total(MB)':>10s} {'Total(MiB)':>10s} {'AvgBpw':>7s} {'Active/tok(MB)':>14s}  Types")
tot_trunk_b = 0
tot_active_b = 0
for c in ["lm_head","deltanet_proj","qsa_attn_proj","shared_expert","hyper_conn","router","engram_ple_proj","qsa_indexer_proj","output_hc","norms_small","routed_gate_up","routed_down","token_embd","mtp_blk40"]:
    p = cats_params.get(c, 0)
    b = cats_bytes.get(c, 0)
    bpw = (b * 8.0 / p) if p else 0
    if c in ("routed_gate_up", "routed_down"):
        act = b * (8.0 / 256.0)
    elif c in ("token_embd", "mtp_blk40"):
        act = 0.0
    else:
        act = b
    if c not in ("token_embd", "mtp_blk40"):
        tot_trunk_b += b
        tot_active_b += act
    print(f"{c:20s} {p/1e6:10.2f} {b/1e6:10.2f} {b/1048576:10.2f} {bpw:7.2f} {act/1e6:14.2f}  {sorted(cats_types.get(c,set()))}")

dense_b = tot_trunk_b - cats_bytes["routed_gate_up"] - cats_bytes["routed_down"]
act_exp_b = (cats_bytes["routed_gate_up"] + cats_bytes["routed_down"]) * (8.0 / 256.0)
print(f"\nTrunk total (excl token_embd & mtp): {tot_trunk_b/1e9:.3f} GB ({tot_trunk_b/1073741824:.3f} GiB)")
print(f"  Dense + lm_head (resident RAM)   : {dense_b/1e6:.2f} MB ({dense_b/1048576:.2f} MiB) = {100*dense_b/tot_active_b:.1f}% of single-tok active bytes!")
print(f"  Routed active (8/256 experts)    : {act_exp_b/1e6:.2f} MB ({act_exp_b/1048576:.2f} MiB) = {100*act_exp_b/tot_active_b:.1f}% of single-tok active bytes!")
print(f"  TOTAL active bytes/token (K=1)   : {tot_active_b/1e6:.2f} MB ({tot_active_b/1048576:.2f} MiB)")
print(f"  (Plus ~4 KB token_embd row + ~4 KB x 16 Engram rows = 68 KB/tok via UFS O_DIRECT)")

# Print per-layer inner dimensions summary for HVX alignment check
print("\n=== UNIQUE 2D/3D PROJECTION SHAPES (K=dims[0], N=dims[1]) ===")
uniq = {}
for name, dims in shapes.items():
    if len(dims) >= 2 and not name.startswith("blk.40."):
        c = classify_tensor(name)
        key = (c, dims[0], dims[1], dims[2] if len(dims) > 2 else 1)
        uniq[key] = uniq.get(key, 0) + 1
for (c, k, n, e), cnt in sorted(uniq.items()):
    print(f"  {c:18s} K={k:6d} (mod128={k%128:3d}, mod64={k%64:2d})  N={n:6d} (mod32={n%32:2d}, mod128={n%128:3d})  E={e:3d}  count={cnt}")
