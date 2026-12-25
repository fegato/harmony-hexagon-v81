#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact byte-level size audit for all 4 ISTA-DASLab Qwen4-35B-A3B GSQ-RCO GGUF builds."""
import json
import os
import re
from collections import Counter, defaultdict

# (block_size, type_size_bytes) per GGML quantization spec
GGML_TYPES = {
    "F32":     (1, 4),
    "F16":     (1, 2),
    "BF16":    (1, 2),
    "Q4_0":    (32, 18),
    "Q4_1":    (32, 20),
    "Q5_0":    (32, 22),
    "Q5_1":    (32, 24),
    "Q8_0":    (32, 34),
    "Q8_1":    (32, 36),
    "Q2_K":    (256, 84),
    "Q3_K":    (256, 110),
    "Q4_K":    (256, 144),
    "Q5_K":    (256, 176),
    "Q6_K":    (256, 210),
    "Q8_K":    (256, 292),
    "IQ2_XXS": (256, 66),
    "IQ2_XS":  (256, 74),
    "IQ3_XXS": (256, 98),
    "IQ1_S":   (256, 50),
    "IQ4_NL":  (32, 18),
    "IQ3_S":   (256, 110),
    "IQ2_S":   (256, 82),
    "IQ4_XS":  (256, 136),
    "IQ1_M":   (256, 56),
    "Q1_0":    (128, 18),
}

HF_SIZES = {
    "IQ2_S":   (13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11"),
    "Q2_K_XL": (14462927136, "a8b4b6a39d44fb17547b1fecf2882d59cd9b49de3c2c67ac666c2cbccfc28de8"),
    "IQ3_XXS": (15537914144, "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
    "IQ3_S":   (16613949728, "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6"),
}

META_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "meta")
SHAPES_PATH = os.path.join(META_DIR, "qwen4_shapes.json")


def tensor_nbytes(dims, qtype):
    bs, ts = GGML_TYPES[qtype]
    ne0 = dims[0]
    assert ne0 % bs == 0, f"ne0={ne0} not divisible by bs={bs} for {qtype}"
    nrows = 1
    for d in dims[1:]:
        nrows *= d
    return (ne0 // bs) * ts * nrows


def parse_alloc(path):
    alloc = {}
    target_bpw = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("# Target bpw"):
                target_bpw = line.split(":", 1)[1].strip()
            elif not line or line.startswith("#"):
                continue
            else:
                name, qt = [x.strip() for x in line.split(":", 1)]
                alloc[name] = qt
    return alloc, target_bpw


def main():
    shapes = json.load(open(SHAPES_PATH, "r", encoding="utf-8"))
    lines = []
    lines.append("# Qwen4-35B-A3B GSQ-RCO Exact Byte-Level Allocation Table\n")
    lines.append("All 4 builds include the Dec 7, 2026 MTP block (`blk.40`, 30 tensors, `486,792,192` bytes, Q4_K + BF16 indexer) and BF16 `token_embd.weight` (`1,017,118,720` bytes).\n")
    lines.append("## Summary Across All 4 Builds\n")
    lines.append("| Build | Target bpw | HF GGUF Size (B) | GGUF Header+Pad (B) | `token_embd` (MiB) | `output.weight` (MiB, type) | Dense Trunk 0..39 excl. embd/out (MiB) | Total Dense+Out (MiB) | Routed Experts 0..39 (GiB / B) | Avg Expert 0..39 (KiB) | Min/Max Expert (KiB) | MTP `blk.40` (MiB) | Unique Quants |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    iq3xxs_layers = []

    for build in ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"]:
        path = os.path.join(META_DIR, f"Qwen4-35B-A3B-GSQ-RCO-{build}.rco-allocation.txt")
        alloc, target_bpw = parse_alloc(path)
        assert len(alloc) == len(shapes) == 911, f"{build}: {len(alloc)} vs {len(shapes)}"

        tok_emb_b = 0
        out_b = 0
        out_qt = ""
        dense_trunk_b = 0
        dense_attn_b = 0
        dense_shexp_b = 0
        dense_hc_b = 0
        dense_ple_b = 0
        dense_router_norm_b = 0
        routed_b = 0
        mtp_b = 0
        mtp_routed_b = 0
        mtp_dense_b = 0
        total_tensor_b = 0
        q_counts = Counter()
        q_bytes = defaultdict(int)
        layer_exp = defaultdict(dict)

        for name, qt in alloc.items():
            dims = shapes[name]
            nb = tensor_nbytes(dims, qt)
            total_tensor_b += nb
            q_counts[qt] += 1
            q_bytes[qt] += nb
            if name == "token_embd.weight":
                tok_emb_b += nb
            elif name == "output.weight":
                out_b += nb
                out_qt = qt
            elif name.startswith("blk.40."):
                mtp_b += nb
                if "_exps." in name:
                    mtp_routed_b += nb
                else:
                    mtp_dense_b += nb
            elif "_exps." in name:
                routed_b += nb
                m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
                li, kind = int(m.group(1)), m.group(2)
                layer_exp[li][kind] = (qt, nb // 256)
            else:
                dense_trunk_b += nb
                if "shexp" in name:
                    dense_shexp_b += nb
                elif "hc_" in name or name.startswith("output_hc_"):
                    dense_hc_b += nb
                elif ".ple_" in name:
                    dense_ple_b += nb
                elif any(s in name for s in ("attn_", "ssm_", "indexer.")):
                    dense_attn_b += nb
                else:
                    dense_router_norm_b += nb

        per_exp_sizes = [
            layer_exp[li]["gate"][1] + layer_exp[li]["up"][1] + layer_exp[li]["down"][1]
            for li in range(40)
        ]
        # 4KB aligned per-expert size (each expert = gate+up+down packed contiguously, padded to 4096)
        per_exp_4k = [((s + 4095) // 4096) * 4096 for s in per_exp_sizes]
        hf_sz, hf_sha = HF_SIZES[build]
        hdr_pad = hf_sz - total_tensor_b
        avg_exp_kib = (routed_b / (40 * 256)) / 1024.0
        min_exp_kib = min(per_exp_sizes) / 1024.0
        max_exp_kib = max(per_exp_sizes) / 1024.0

        lines.append(
            f"| **{build}** | {target_bpw} | {hf_sz:,} | {hdr_pad:,} | "
            f"{tok_emb_b/1048576:.2f} | {out_b/1048576:.2f} ({out_qt}) | "
            f"{dense_trunk_b/1048576:.2f} | {(dense_trunk_b+out_b)/1048576:.2f} | "
            f"{routed_b/(1024**3):.3f} ({routed_b:,}) | {avg_exp_kib:.2f} | "
            f"{min_exp_kib:.1f} / {max_exp_kib:.1f} | {mtp_b/1048576:.2f} | {len(q_counts)} |"
        )

        print(f"=== {build} (SHA256: {hf_sha}) ===")
        print(f"  HF file size        : {hf_sz:,} B ({hf_sz/1e9:.3f} GB, {hf_sz/1024**3:.3f} GiB)")
        print(f"  Sum of 911 tensors  : {total_tensor_b:,} B (header+align diff = {hdr_pad:,} B)")
        print(f"  token_embd (BF16)   : {tok_emb_b:,} B ({tok_emb_b/1048576:.2f} MiB)")
        print(f"  output.weight ({out_qt:4s}): {out_b:,} B ({out_b/1048576:.2f} MiB)")
        print(f"  Dense trunk (0..39) : {dense_trunk_b:,} B ({dense_trunk_b/1048576:.2f} MiB)")
        print(f"    attn/ssm/indexer  : {dense_attn_b/1048576:.2f} MiB")
        print(f"    shared experts    : {dense_shexp_b/1048576:.2f} MiB")
        print(f"    hyper-connections : {dense_hc_b/1048576:.2f} MiB")
        print(f"    PLE (layer 1)     : {dense_ple_b/1048576:.2f} MiB")
        print(f"    routers/norms     : {dense_router_norm_b/1048576:.2f} MiB")
        print(f"  Dense + output      : {dense_trunk_b+out_b:,} B ({(dense_trunk_b+out_b)/1048576:.2f} MiB, {(dense_trunk_b+out_b)/1024**3:.3f} GiB)")
        print(f"  Routed exps (0..39) : {routed_b:,} B ({routed_b/1024**3:.3f} GiB, {routed_b/1e9:.3f} GB)")
        print(f"    per-expert raw    : avg {avg_exp_kib:.2f} KiB, min {min_exp_kib:.1f} KiB, max {max_exp_kib:.1f} KiB")
        print(f"    per-expert 4KB pad: total {sum(per_exp_4k)*256:,} B (pad overhead {(sum(per_exp_4k)*256 - routed_b)/1048576:.2f} MiB)")
        print(f"  MTP blk.40          : {mtp_b:,} B ({mtp_b/1048576:.2f} MiB; dense={mtp_dense_b/1048576:.2f} MiB, routed={mtp_routed_b/1048576:.2f} MiB, per-exp={mtp_routed_b/256/1024:.1f} KiB)")
        print(f"  Quant breakdown     : " + ", ".join(f"{k}={q_counts[k]}({q_bytes[k]/1048576:.1f}MiB)" for k in sorted(q_counts)))

        if build == "IQ3_XXS":
            for li in range(40):
                gq, gb = layer_exp[li]["gate"]
                uq, ub = layer_exp[li]["up"]
                dq, db = layer_exp[li]["down"]
                tot = gb + ub + db
                tot4k = ((tot + 4095) // 4096) * 4096
                iq3xxs_layers.append((li, gq, gb, uq, ub, dq, db, tot, tot4k))

    lines.append("\n## Target Build (`IQ3_XXS`) Per-Layer Routed Expert Sizes\n")
    lines.append("SHA-256: `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` (includes Dec 7, 2026 `blk.40` MTP patch).\n")
    lines.append("| Layer | Type | `gate` type (B) | `up` type (B) | `down` type (B) | Per-Expert Raw (B / KiB) | 4KB-Aligned (B / KiB) | Layer 256 Exps (MiB) |")
    lines.append("|---:|---|---|---|---|---:|---:|---:|")
    for li, gq, gb, uq, ub, dq, db, tot, tot4k in iq3xxs_layers:
        ltype = "QSA" if (li % 4 == 3) else ("DeltaNet+PLE" if li == 1 else "DeltaNet")
        lines.append(
            f"| {li} | {ltype} | {gq} ({gb:,}) | {uq} ({ub:,}) | {dq} ({db:,}) | "
            f"{tot:,} ({tot/1024:.1f}) | {tot4k:,} ({tot4k/1024:.0f}) | {tot*256/1048576:.2f} |"
        )

    out_md = os.path.join(META_DIR, "rco_size_table.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {out_md}")


if __name__ == "__main__":
    main()
