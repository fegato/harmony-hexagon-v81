# SPDX-License-Identifier: Apache-2.0
"""Parse llama.cpp GGUF imatrix (imatrix_unsloth.gguf_file) to extract:
  - Per-expert real routing call counts across all 40 x 256 = 10,240 experts
  - Routing skew / Lorenz curve / RAM expert-cache hit-rate ceiling vs cache size!
  - Per-expert diagonal Hessian trace tr(H) = sum(x^2) / ncall
  - Compare dead/cold/hot experts across layers
  - Save calibrated expert_freq_40x256.json and .bin
"""
import json, os, re, struct, sys
import numpy as np

GGUF_TYPES = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


def parse_gguf_imatrix(path):
    def read_str(f):
        return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
    def read_val(f, t):
        if t == 8: return read_str(f)
        if t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if cnt > 32:
                sz = struct.calcsize("<" + GGUF_TYPES[et])
                f.seek(sz * cnt, 1)
                return f"<arr[{cnt}]>"
            return [read_val(f, et) for _ in range(cnt)]
        fmt = "<" + GGUF_TYPES[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    tensors = {}
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            print(f"Not GGUF magic: {magic!r} — trying legacy imatrix format")
            return None, None
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        kv = {}
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            kv[k] = read_val(f, t)
        print(f"GGUF imatrix v{ver}: n_tensors={nt}, n_kv={nkv}")
        for k, v in kv.items():
            print(f"  KV {k} = {v}")
        meta = []
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            meta.append((name, dims, gt, off))
        align = kv.get("general.alignment", 32)
        pos = f.tell()
        data_off = ((pos + align - 1) // align) * align
        for name, dims, gt, off in meta:
            ne = 1
            for d in dims: ne *= d
            if gt == 0:
                dt = np.float32
            elif gt == 1:
                dt = np.float16
            elif gt == 28:
                dt = np.float64
            elif gt == 26:
                dt = np.int32
            else:
                dt = np.uint8
            f.seek(data_off + off)
            arr = np.frombuffer(f.read(ne * np.dtype(dt).itemsize), dtype=dt).copy()
            if len(dims) == 2:
                arr = arr.reshape(dims[1], dims[0])
            tensors[name] = arr
    return kv, tensors


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else r"hw_quant\calib\imatrix_unsloth.gguf_file"
    if not os.path.exists(path):
        print("File not found:", path)
        sys.exit(1)
    kv, tensors = parse_gguf_imatrix(path)
    if tensors is None:
        sys.exit(2)
    sample_keys = sorted(tensors.keys())[:20]
    print("Sample keys:")
    for k in sample_keys:
        print(f"  {k}: shape={tensors[k].shape} dtype={tensors[k].dtype} min={tensors[k].min():.3g} max={tensors[k].max():.3g}")

    # Extract 40 x 256 expert counts and sum2 from ffn_down_exps (and gate_exps)
    counts = np.zeros((40, 256), dtype=np.float64)
    in_sum2_down = np.zeros((40, 256), dtype=np.float64)
    in_sum2_gate = np.zeros((40, 256), dtype=np.float64)
    found_layers = 0
    for li in range(40):
        ck_candidates = [
            f"blk.{li}.ffn_down_exps.weight.counts",
            f"blk.{li}.ffn_down_exps.weight.ncall",
            f"blk.{li}.ffn_gate_exps.weight.counts",
        ]
        sk_down = f"blk.{li}.ffn_down_exps.weight.in_sum2"
        sk_gate = f"blk.{li}.ffn_gate_exps.weight.in_sum2"
        for ck in ck_candidates:
            if ck in tensors and tensors[ck].size == 256:
                counts[li] = tensors[ck].reshape(256)
                found_layers += 1
                break
        if sk_down in tensors:
            a = tensors[sk_down]
            if a.ndim == 2 and a.shape[0] == 256:
                in_sum2_down[li] = a.sum(axis=1)
        if sk_gate in tensors:
            a = tensors[sk_gate]
            if a.ndim == 2 and a.shape[0] == 256:
                in_sum2_gate[li] = a.sum(axis=1)

    if found_layers == 0:
        print("Could not match standard count key names; printing blk.0 keys:")
        for k in sorted(tensors.keys()):
            if k.startswith("blk.0."):
                print(f"  {k}: {tensors[k].shape} {tensors[k].dtype}")
        return

    print(f"\n=== REAL PER-EXPERT ROUTING DISTRIBUTION ({found_layers} layers x 256 = {found_layers*256} experts) ===")
    flat = counts.reshape(-1)
    tot = flat.sum()
    nz = np.count_nonzero(flat)
    print(f"  Total expert activations: {tot:,.0f} (avg {tot/(40*256):,.1f}/expert, active={nz}/10240, zero={10240-nz})")
    for p in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:
        print(f"  p{p:03d}: {np.percentile(flat, p):10.1f}")
    print(f"  max / median = {flat.max()/max(np.median(flat),1):.2f}x | p95 / p05 = {np.percentile(flat,95)/max(np.percentile(flat,5),1):.2f}x")

    # Static pre-pinned expert cache hit-rate curve (if hottest X% of experts pinned in RAM)
    # Using normalized per-layer probability p(L, e) = count(L, e) / sum_e count(L, e)
    probs = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    sorted_p = np.sort(probs.reshape(-1))[::-1]
    cum_p = np.cumsum(sorted_p) / 40.0
    print("\n=== STATIC GLOBAL PRE-PINNED CACHE HIT RATE (no LRU locality boost!) ===")
    for frac in [0.10, 0.20, 0.30, 0.40, 0.48, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]:
        k = int(round(frac * 10240))
        print(f"  Top {frac*100:4.1f}% ({k:5d}/10240 experts) -> {cum_p[k-1]*100:5.2f}% of all tokens routed")

    # Gini coefficient per layer
    ginis = []
    for li in range(40):
        x = np.sort(probs[li])
        n = len(x)
        g = (2.0 * np.sum(np.arange(1, n+1) * x) / (n * np.sum(x))) - (n + 1) / n
        ginis.append(g)
    print(f"\nPer-layer Gini coeff: min={min(ginis):.3f} (L{int(np.argmin(ginis))}), med={np.median(ginis):.3f}, max={max(ginis):.3f} (L{int(np.argmax(ginis))})")

    # Activation-weighted Hessian trace (rms^2 = in_sum2 / count) outlier experts
    rms2_down = in_sum2_down / np.maximum(counts, 1.0)
    print(f"Per-expert down tr(H) median={np.median(rms2_down):.4g}, p99={np.percentile(rms2_down,99):.4g}, max={rms2_down.max():.4g}")
    out_summary = {
        "source": os.path.basename(path),
        "total_activations": float(tot),
        "zero_count_experts": int(10240 - nz),
        "percentiles": {str(p): float(np.percentile(flat, p)) for p in [0,1,5,10,25,50,75,90,95,99,100]},
        "static_hit_curve": {f"{int(round(fr*100))}": float(cum_p[int(round(fr*10240))-1]) for fr in [0.2,0.3,0.4,0.48,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.9]},
        "gini_per_layer": [float(g) for g in ginis],
    }
    out_dir = r"hw_quant\calib"
    with open(os.path.join(out_dir, "imatrix_routing_summary.json"), "w") as f:
        json.dump(out_summary, f, indent=2)
    np.savez_compressed(
        os.path.join(out_dir, "expert_stats_40x256.npz"),
        counts=counts,
        probs=probs,
        in_sum2_down=in_sum2_down,
        in_sum2_gate=in_sum2_gate,
    )
    # Also export a clean binary ranking table sorted hottest-first: (layer u16, expert u16, prob f32)
    order = np.argsort(-probs.reshape(-1))
    with open(os.path.join(out_dir, "expert_freq_40x256.bin"), "wb") as f:
        f.write(struct.pack("<4sIIII", b"Q4EF", 1, 40, 256, 10240))
        for idx in order:
            li, ei = divmod(int(idx), 256)
            f.write(struct.pack("<HHf", li, ei, float(probs[li, ei])))
    print("Saved expert_stats_40x256.npz and expert_freq_40x256.bin")


if __name__ == "__main__":
    main()
