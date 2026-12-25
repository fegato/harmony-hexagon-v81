# SPDX-License-Identifier: Apache-2.0
"""Verify real full-Gram GPTQ + FWHT-64 gain vs RTN on REAL Qwen4-35B-A3B tensors
using precomputed 2.44M-token BF16 Gram matrices (gostar77/qwen4-35b-a3b-hessians).
Downloads only ~19 MB total:
  - grams/gram.r0.blk.19.ffn_down_exps.bin (1.05 MB, K=512 pooled)
  - grams/output.input.safetensors (8.39 MB, K=2048 packed upper tri)
  - grams/blk.0.ssm_inz.input.safetensors (8.39 MB, K=2048 packed upper tri)
"""
import math, os, struct, time
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import sys
sys.path.insert(0, r"hw_quant\scripts")
import phase1_ceiling as p1

DEVICE = p1.DEVICE
CALIB_DIR = r"hw_quant\calib\grams_sample"
os.makedirs(CALIB_DIR, exist_ok=True)


def load_radgram2(path):
    with open(path, "rb") as f:
        hdr = f.read(32)
        magic, K, rank, nrows, domain, pad = struct.unpack("<8sIIQII", hdr)
        assert magic == b"RADGRAM2", f"Bad magic {magic!r}"
        H = np.frombuffer(f.read(K * K * 4), dtype=np.float32).reshape(K, K).copy()
    return torch.from_numpy(H).to(DEVICE), nrows


def load_gram_st(path):
    sd = load_file(path, device="cpu")
    print(f"  safetensors {os.path.basename(path)} keys:", {k: (list(v.shape), str(v.dtype)) for k, v in sd.items()})
    k = [x for x in sd.keys() if sd[x].ndim >= 1 and sd[x].numel() > 1024][0]
    arr = sd[k].float()
    if arr.ndim == 2:
        return arr.to(DEVICE)
    # Packed upper triangle: n*(n+1)/2 == len
    m = arr.numel()
    K = int(round((-1 + math.sqrt(1 + 8 * m)) / 2))
    assert K * (K + 1) // 2 == m, (m, K)
    H = torch.zeros((K, K), dtype=torch.float32)
    iu = torch.triu_indices(K, K)
    H[iu[0], iu[1]] = arr
    H[iu[1], iu[0]] = arr
    return H.to(DEVICE)


def rotate_gram_fwht(H, bs=64):
    # H_rot = R^T H R where R = block_diag(H_bs, ...), H_bs symmetric orthogonal
    return p1.apply_fwht(p1.apply_fwht(H, bs).T.contiguous(), bs).T.contiguous()


def gptq_midriser_group(W, H, bits=4, gs=64, blocksize=64, damp_frac=0.01, opt_clip=True):
    """Exact Cholesky-based GPTQ with group-64 mid-riser symmetric grid (2*q - (2^b-1)) * s_fp16."""
    N, K = W.shape
    Wf = W.clone().float()
    Hf = H.clone().float()
    dead = torch.diag(Hf) == 0
    Hf[dead, dead] = 1.0
    Wf[:, dead] = 0.0
    damp = damp_frac * torch.mean(torch.diag(Hf))
    idx = torch.arange(K, device=W.device)
    Hf[idx, idx] += damp
    # Cholesky inverse (exact GPTQ Hinv = cholesky(inv(cholesky(H))))
    for scale_d in (1.0, 5.0, 20.0):
        try:
            L = torch.linalg.cholesky(Hf)
            Hinv = torch.cholesky_inverse(L)
            Hinv = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            Hf[idx, idx] += damp * scale_d
    nlev = 1 << bits
    bias = nlev - 1
    alphas = {4:[1.0,0.94,0.88,0.82], 3:[1.0,0.92,0.84,0.76,0.70], 2:[0.86,0.76,0.66,0.58,0.50]}[bits] if opt_clip else [1.0]

    Q_out = torch.zeros_like(Wf)
    for i1 in range(0, K, blocksize):
        i2 = min(i1 + blocksize, K)
        W1 = Wf[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        # Fit optimal per-row scale on current group (weighted by diag(H) or MSE!)
        amax = W1.abs().amax(dim=1, keepdim=True)
        h_diag_g = torch.diag(H)[i1:i2].clamp(min=1e-12).unsqueeze(0)
        best_e, best_s = None, None
        for a in alphas:
            s = ((a * amax) / bias).half().float()
            nz = s > 0
            s_safe = torch.where(nz, s, torch.ones_like(s))
            q = torch.clamp(torch.round((W1 / s_safe + bias) * 0.5), 0, nlev - 1)
            dq = torch.where(nz, (2.0 * q - bias) * s, torch.zeros_like(W1))
            e = ((W1 - dq).pow(2) * h_diag_g).sum(dim=1)
            if best_e is None:
                best_e, best_s = e, s
            else:
                m = e < best_e
                best_e = torch.where(m, e, best_e)
                best_s = torch.where(m.unsqueeze(1), s, best_s)
        s = best_s.squeeze(1)
        nz = s > 0
        s_safe = torch.where(nz, s, torch.ones_like(s))
        for j in range(i2 - i1):
            w = W1[:, j]
            d = Hinv1[j, j]
            qj = torch.clamp(torch.round((w / s_safe + bias) * 0.5), 0, nlev - 1)
            dqj = torch.where(nz, (2.0 * qj - bias) * s, torch.zeros_like(w))
            Q1[:, j] = dqj
            err = (w - dqj) / d
            Err1[:, j] = err
            if j + 1 < i2 - i1:
                W1[:, j+1:] -= err.unsqueeze(1) * Hinv1[j, j+1:].unsqueeze(0)
        Q_out[:, i1:i2] = Q1
        if i2 < K:
            Wf[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q_out


def h_sqnr_db(W, Wq, H):
    # Signal = tr(W H W^T), Noise = tr((W-Wq) H (W-Wq)^T)
    D = W - Wq
    sig = torch.sum((W @ H) * W).item()
    nse = torch.sum((D @ H) * D).item()
    return 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))


def main():
    files = [
        "grams/gram.r0.blk.19.ffn_down_exps.bin",
        "grams/output.input.safetensors",
        "grams/blk.0.ssm_inz.input.safetensors",
    ]
    paths = {}
    for fn in files:
        p = hf_hub_download(repo_id="gostar77/qwen4-35b-a3b-hessians", repo_type="dataset", filename=fn, local_dir=CALIB_DIR)
        paths[fn] = p

    H_dn, nrows_dn = load_radgram2(paths["grams/gram.r0.blk.19.ffn_down_exps.bin"])
    print(f"Loaded blk.19.ffn_down_exps Gram: {list(H_dn.shape)}, nrows={nrows_dn:,}")
    H_lm = load_gram_st(paths["grams/output.input.safetensors"])
    H_s0 = load_gram_st(paths["grams/blk.0.ssm_inz.input.safetensors"])

    data_off, idx = p1.parse_gguf_index(p1.GGUF_PATH)
    with open(p1.GGUF_PATH, "rb") as f:
        W_dn = p1.read_gguf_experts_slice(f, data_off, *idx["blk.19.ffn_down_exps.weight"], 0, 1)[0]
        W_lm = p1.read_gguf_tensor(f, data_off, *idx["output.weight"], row_slice=(0, 8192))
        W_s0 = p1.read_gguf_tensor(f, data_off, *idx["blk.0.attn_qkv_gate.weight"])

    print("\n=== REAL 2.44M-TOKEN FULL-GRAM ACTIVATION-WEIGHTED H-SQNR (dB): tr(WHW^T) / tr(dW H dW^T) ===")
    print(f"{'Tensor':24s} {'Bits':>4s} | {'RTN_raw':>8s} {'RTN_H64':>8s} {'GPTQ_raw':>8s} {'GPTQ_H64':>8s} | {'Gain_tot':>8s}")
    for name, W, H, bit_list in [
        ("blk.0.attn_qkv_gate", W_s0, H_s0, [4, 3]),
        ("output.weight[0:8K]", W_lm, H_lm, [4, 3]),
        ("blk.19.exp0.down",    W_dn, H_dn, [4, 3, 2]),
    ]:
        H64 = rotate_gram_fwht(H, 64)
        W64 = p1.apply_fwht(W, 64, False)
        for b in bit_list:
            q_rtn0 = p1.quant_dequant_group(W, 64, b, "midriser", True)[0]
            q_rtnh = p1.quant_dequant_group(W64, 64, b, "midriser", True)[0]
            q_gptq0 = gptq_midriser_group(W, H, bits=b, gs=64)
            q_gptqh = gptq_midriser_group(W64, H64, bits=b, gs=64)
            s0 = h_sqnr_db(W, q_rtn0, H)
            sh = h_sqnr_db(W64, q_rtnh, H64)
            g0 = h_sqnr_db(W, q_gptq0, H)
            gh = h_sqnr_db(W64, q_gptqh, H64)
            print(f"{name:24s} W{b:<3d} | {s0:7.2f}dB {sh:7.2f}dB {g0:7.2f}dB {gh:7.2f}dB | {gh-s0:+7.2f}dB")

if __name__ == "__main__":
    main()
