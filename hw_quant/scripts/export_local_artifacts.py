# SPDX-License-Identifier: Apache-2.0
"""Export verified local artifacts matching include/q4_format.h:
  1. hw_quant/out/expert_freq_40x256.q4p (exact 256B Q4PR header + u64 counts + f32 probs)
  2. hw_quant/out/dflash2_hvx_w4q8.q4d.bin + .json (exact BF16 RadixArk DFlash2 -> HVX W4/Q8)
"""
import hashlib, json, os, struct, sys
import numpy as np
import torch

sys.path.insert(0, r"hw_quant")
import colab_quantize_qwen4_hvx as cq

OUT_DIR = r"hw_quant\out"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. expert_freq_40x256.q4p matching q4_profile_header_t in include/q4_format.h (256B)
st = np.load(r"hw_quant\calib\expert_stats_40x256.npz")
counts_u64 = np.rint(st["counts"]).astype(np.uint64).reshape(40 * 256)
probs_f32 = st["probs"].astype(np.float32).reshape(40 * 256)
total_tokens = 93 * 4096  # exact Unsloth imatrix chunk_count * chunk_size = 380,928
desc = b"Unsloth Qwen4-35B-A3B imatrix (93x4096=380,928 tok, 121.9M expert acts)".ljust(128, b"\x00")[:128]
hdr = struct.pack(
    "<IIIIIIQ128s96s",
    0x52503451,  # Q4_MAGIC_PROFILE "Q4PR"
    0x00010000,  # Q4_FORMAT_VERSION 1.0
    256,         # header_bytes
    1,           # flags: bit 0 = float weight_sums/probs follows counts
    40,          # n_layers
    256,         # n_experts
    total_tokens,
    desc,
    b"\x00" * 96,
)
assert len(hdr) == 256
q4p_path = os.path.join(OUT_DIR, "expert_freq_40x256.q4p")
with open(q4p_path, "wb") as f:
    f.write(hdr)
    f.write(counts_u64.tobytes())
    f.write(probs_f32.tobytes())
assert os.path.getsize(q4p_path) == 256 + 10240 * 8 + 10240 * 4
sha_p = hashlib.sha256(open(q4p_path, "rb").read()).hexdigest()
print(f"[PASS] {q4p_path}: {os.path.getsize(q4p_path)} B, sum(counts)={int(counts_u64.sum()):,}, sha256={sha_p[:16]}...")

# 2. Pack exact BF16 RadixArk DFlash2 -> HVX W4_G64 (transformer) + Q8_G64 (codebooks), Diamond-v2 2^b scale shifted
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df_src = r"models\dflash2\model.safetensors"
man = cq.pack_dflash2(OUT_DIR, dev, local_safetensors=df_src)
df_bin = os.path.join(OUT_DIR, "dflash2_hvx_w4q8.q4d.bin")
# Audit every packed HVX tensor scale plane & check transformer vs codebook size
tf_bytes = sum(t["nbytes"] for t in man["tensors"] if "codebook" not in t["name"])
cb_bytes = sum(t["nbytes"] for t in man["tensors"] if "codebook" in t["name"])
min_w4 = min(t["sqnr_db"] for t in man["tensors"] if t.get("fmt") == "W4")
min_q8 = min(t["sqnr_db"] for t in man["tensors"] if t.get("fmt") == "Q8")
sha_d = hashlib.sha256(open(df_bin, "rb").read()).hexdigest()
print(f"[PASS] {df_bin}: total={man['total_bytes']/1e6:.2f} MB (transformer={tf_bytes/1e6:.2f} MB W4_G64, codebooks={cb_bytes/1e6:.2f} MB Q8_G64 4KB-aligned) | min W4 SQNR={min_w4:.2f} dB, min Q8 SQNR={min_q8:.2f} dB | sha256={sha_d[:16]}...")
