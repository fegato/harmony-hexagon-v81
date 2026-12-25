# SPDX-License-Identifier: Apache-2.0
"""Phase 1 Real-Data Quantization Ceiling Check for Q4-RM11-HVX.
Uses REAL Qwen4-35B-A3B weights from local read-only:
  - <STRATA_ROOT>/models\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
    (Q8_0 dense ~near-lossless, Q6_K routed experts ~6.56 bpw)
  - models\dflash2\model.safetensors (exact BF16)
Measures kurtosis, max/rms, Shannon entropy, and SQNR (dB) across:
  - Rotations: None, FWHT-64, FWHT-128, D+FWHT-64, D+FWHT-128
  - Grids: W4/W3/W2 signed, mid-riser symmetric (2q-(2^b-1)), affine, ternary
  - Group sizes: G32, G64, G128
  - Scales: absmax vs MSE-optimal clipped scale
  - Outlier scan across sampled routed experts (all 256 experts/layer)
  - DFlash2 BF16 tensors + candidate_selector codebooks
"""
import json
import math
import os
import struct
import time
import numpy as np
import torch

GGUF_PATH = r"<STRATA_ROOT>/models\Qwen4-35B-A3B\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
DFLASH2_PATH = r"models\dflash2\model.safetensors"
OUT_JSON = r"hw_quant\survey\phase1_ceiling_results.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GGUF_TYPES = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}


def parse_gguf_index(path):
    def read_str(f):
        return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
    def skip_val(f, t):
        if t == 8:
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in GGUF_TYPES:
                f.seek(struct.calcsize("<" + GGUF_TYPES[et]) * cnt, 1)
            else:
                for _ in range(cnt): skip_val(f, et)
        else:
            f.seek(struct.calcsize("<" + GGUF_TYPES[t]), 1)
    idx = {}
    align = 32
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<" + GGUF_TYPES[t], f.read(struct.calcsize("<" + GGUF_TYPES[t])))[0]
            else:
                skip_val(f, t)
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            idx[name] = (dims, gt, off)
        pos = f.tell()
        data_off = ((pos + align - 1) // align) * align
    return data_off, idx


def dequant_q8_0(raw_bytes, ne, device=DEVICE):
    nb = ne // 32
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 34)
    scales = np.frombuffer(np.ascontiguousarray(arr[:, :2]), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8)
    s_t = torch.from_numpy(scales).to(device).unsqueeze(1)
    q_t = torch.from_numpy(np.ascontiguousarray(qs)).to(device).float()
    return (s_t * q_t).reshape(-1)


def dequant_q6_k(raw_bytes, ne, device=DEVICE):
    # GGML Q6_K block: 256 vals = 210 bytes: ql[128], qh[64], scales[16] (int8), d (fp16)
    nb = ne // 256
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 210)
    ql = torch.from_numpy(np.ascontiguousarray(arr[:, 0:128])).to(device, dtype=torch.int16)
    qh = torch.from_numpy(np.ascontiguousarray(arr[:, 128:192])).to(device, dtype=torch.int16)
    sc = torch.from_numpy(np.ascontiguousarray(arr[:, 192:208].view(np.int8))).to(device, dtype=torch.float32)
    d = torch.from_numpy(np.frombuffer(np.ascontiguousarray(arr[:, 208:210]), dtype=np.float16).astype(np.float32)).to(device)
    # Match llama.cpp dequantize_row_q6_K: two halves of 128 weights
    ql = ql.view(nb, 2, 64)
    qh = qh.view(nb, 2, 32)
    sc = sc.view(nb, 2, 8)
    out = torch.empty((nb, 2, 4, 32), device=device, dtype=torch.float32)
    q1 = ((ql[:, :, 0:32] & 0x0F) | (((qh[:, :, :] >> 0) & 3) << 4)) - 32
    q2 = ((ql[:, :, 32:64] & 0x0F) | (((qh[:, :, :] >> 2) & 3) << 4)) - 32
    q3 = ((ql[:, :, 0:32] >> 4) | (((qh[:, :, :] >> 4) & 3) << 4)) - 32
    q4 = ((ql[:, :, 32:64] >> 4) | (((qh[:, :, :] >> 6) & 3) << 4)) - 32
    # Each 32-slice splits into two 16-weight sub-blocks using scales[0,1], [2,3], [4,5], [6,7]
    for j, qj in enumerate((q1, q2, q3, q4)):
        s_lo = sc[:, :, 2*j].unsqueeze(2)
        s_hi = sc[:, :, 2*j + 1].unsqueeze(2)
        out[:, :, j, 0:16] = qj[:, :, 0:16].float() * s_lo
        out[:, :, j, 16:32] = qj[:, :, 16:32].float() * s_hi
    out *= d.view(nb, 1, 1, 1)
    return out.reshape(-1)


def read_gguf_tensor(f, data_off, dims, gt, off, row_slice=None):
    # GGUF dims[0] = K (innermost), dims[1] = N (rows), dims[2] = E (optional)
    K = dims[0]
    if len(dims) == 1:
        ne = K
        shape = (K,)
    elif len(dims) == 2:
        N = dims[1]
        if row_slice is not None:
            r0, r1 = row_slice
            N_read = r1 - r0
            bs, ts = {0:(1,4), 1:(1,2), 8:(32,34), 14:(256,210), 30:(1,2)}[gt]
            row_bytes = (K // bs) * ts
            f.seek(data_off + off + r0 * row_bytes)
            raw = f.read(N_read * row_bytes)
            ne = N_read * K
            shape = (N_read, K)
        else:
            bs, ts = {0:(1,4), 1:(1,2), 8:(32,34), 14:(256,210), 30:(1,2)}[gt]
            ne = N * K
            f.seek(data_off + off)
            raw = f.read((ne // bs) * ts)
            shape = (N, K)
    else:
        raise ValueError("Use read_gguf_expert for 3D tensors")
    if row_slice is None and len(dims) == 1:
        bs, ts = {0:(1,4), 1:(1,2), 8:(32,34), 14:(256,210), 30:(1,2)}[gt]
        f.seek(data_off + off)
        raw = f.read((ne // bs) * ts)
    if gt == 0:
        t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy()).to(DEVICE)
    elif gt == 1:
        t = torch.from_numpy(np.frombuffer(raw, dtype=np.float16).astype(np.float32)).to(DEVICE)
    elif gt == 30:
        u16 = torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy()).to(DEVICE)
        t = u16.view(torch.bfloat16).float()
    elif gt == 8:
        t = dequant_q8_0(raw, ne)
    elif gt == 14:
        t = dequant_q6_k(raw, ne)
    else:
        raise ValueError(f"Unsupported gt={gt}")
    return t.view(shape)


def read_gguf_experts_slice(f, data_off, dims, gt, off, e0, e1):
    K, N, E = dims
    bs, ts = {8:(32,34), 14:(256,210)}[gt]
    exp_bytes = ((K * N) // bs) * ts
    f.seek(data_off + off + e0 * exp_bytes)
    raw = f.read((e1 - e0) * exp_bytes)
    ne = (e1 - e0) * N * K
    t = dequant_q6_k(raw, ne) if gt == 14 else dequant_q8_0(raw, ne)
    return t.view(e1 - e0, N, K)


_H_CACHE = {}
def hadamard_matrix(n, device=DEVICE):
    key = (n, device)
    if key in _H_CACHE:
        return _H_CACHE[key]
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(n)
    _H_CACHE[key] = H
    return H


def rademacher_signs(n, seed=42, device=DEVICE):
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)
    return s


def apply_fwht(W, block_size, use_signs=False, seed=42):
    if block_size == 0:
        return W
    orig_shape = W.shape
    K = orig_shape[-1]
    assert K % block_size == 0
    X = W.reshape(-1, K // block_size, block_size)
    if use_signs:
        s = rademacher_signs(block_size, seed=seed, device=W.device)
        X = X * s
    H = hadamard_matrix(block_size, device=W.device)
    Y = torch.matmul(X, H)
    return Y.reshape(orig_shape)


def dist_stats(W):
    x = W.reshape(-1)
    rms = torch.sqrt(torch.mean(x * x)).item()
    mx = torch.max(torch.abs(x)).item()
    mean = torch.mean(x)
    c = x - mean
    v = torch.mean(c * c)
    kurt = (torch.mean(c ** 4) / (v * v + 1e-30) - 3.0).item()
    return {"rms": rms, "max": mx, "max_over_rms": mx / (rms + 1e-30), "excess_kurt": kurt}


def quant_dequant_group(W, group_size, bits, mode="midriser", opt_clip=True, fp16_scale=True):
    """
    modes:
      - 'midriser': odd symmetric levels q in [0..2^b-1] -> (2*q - (2^b-1)) * s
                    b=2: {-3,-1,+1,+3}; b=3: {-7,-5,-3,-1,+1,+3,+5,+7}; b=4: {-15,-13,...,+15}
      - 'sym_signed': signed symmetric q in [-(2^(b-1)-1) .. +(2^(b-1)-1)] (0 included, 1 unused code)
      - 'twos_comp': q in [-2^(b-1) .. 2^(b-1)-1]
      - 'ternary': b=2 only, q in {-1, 0, +1}
      - 'affine': q in [0..2^b-1], dequant = q*s + z (extra fp16 zero-point per group)
    """
    orig_shape = W.shape
    G = W.reshape(-1, group_size)
    if mode == "affine":
        qmax = (1 << bits) - 1
        mn = G.min(dim=1, keepdim=True).values
        mx = G.max(dim=1, keepdim=True).values
        best_err = None
        best_q = None
        best_s = None
        best_z = None
        alphas = [1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.75, 0.70] if opt_clip else [1.0]
        if bits == 2 and opt_clip:
            alphas = [1.0, 0.92, 0.84, 0.76, 0.68, 0.60, 0.52]
        mid = 0.5 * (mn + mx)
        half = 0.5 * (mx - mn)
        for a in alphas:
            lo = mid - a * half
            hi = mid + a * half
            s = (hi - lo) / qmax
            s = torch.clamp(s, min=1e-12)
            if fp16_scale:
                s = s.half().float()
                lo_c = lo.half().float()
            else:
                lo_c = lo
            q = torch.clamp(torch.round((G - lo_c) / s), 0, qmax)
            dq = q * s + lo_c
            err = torch.sum((G - dq) ** 2, dim=1)
            if best_err is None:
                best_err, best_q, best_s, best_z = err, q, s, lo_c
            else:
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                m2 = m.unsqueeze(1)
                best_q = torch.where(m2, q, best_q)
                best_s = torch.where(m2, s, best_s)
                best_z = torch.where(m2, lo_c, best_z)
        dq = (best_q * best_s + best_z).reshape(orig_shape)
        return dq, best_q.to(torch.int16)

    amax = G.abs().max(dim=1, keepdim=True).values
    if mode == "midriser":
        nlev = 1 << bits
        bias = nlev - 1  # 3, 7, 15, 63
        alphas = {
            2: [1.0, 0.90, 0.82, 0.74, 0.67, 0.60, 0.54, 0.48],
            3: [1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64],
            4: [1.0, 0.96, 0.92, 0.88, 0.84, 0.80],
            6: [1.0, 0.98, 0.95],
            8: [1.0],
        }[bits] if opt_clip else [1.0]
        def step(a):
            s = torch.clamp((a * amax) / bias, min=1e-12)
            if fp16_scale: s = s.half().float()
            # (2q - bias)*s ~= G => q = round((G/s + bias)/2)
            q = torch.clamp(torch.round((G / s + bias) * 0.5), 0, nlev - 1)
            dq = (2.0 * q - bias) * s
            return q, dq
    elif mode == "sym_signed":
        qmax = (1 << (bits - 1)) - 1
        alphas = {
            2: [1.0, 0.85, 0.70, 0.58, 0.48],
            3: [1.0, 0.94, 0.88, 0.82, 0.75, 0.68],
            4: [1.0, 0.96, 0.92, 0.88, 0.84, 0.80],
            6: [1.0, 0.98, 0.95],
            8: [1.0],
        }[bits] if opt_clip else [1.0]
        def step(a):
            s = torch.clamp((a * amax) / qmax, min=1e-12)
            if fp16_scale: s = s.half().float()
            q = torch.clamp(torch.round(G / s), -qmax, qmax)
            return q + qmax, q * s
    elif mode == "twos_comp":
        qmin = -(1 << (bits - 1))
        qmax = (1 << (bits - 1)) - 1
        alphas = {
            2: [1.0, 0.88, 0.76, 0.66, 0.56, 0.48],
            3: [1.0, 0.94, 0.88, 0.82, 0.75, 0.68],
            4: [1.0, 0.96, 0.92, 0.88, 0.84, 0.80],
            6: [1.0, 0.98, 0.95],
            8: [1.0],
        }[bits] if opt_clip else [1.0]
        def step(a):
            s = torch.clamp((a * amax) / max(abs(qmin), qmax), min=1e-12)
            if fp16_scale: s = s.half().float()
            q = torch.clamp(torch.round(G / s), qmin, qmax)
            return q - qmin, q * s
    elif mode == "ternary":
        alphas = [1.0, 0.85, 0.72, 0.60, 0.50, 0.42, 0.35] if opt_clip else [1.0]
        def step(a):
            s = torch.clamp(a * amax, min=1e-12)
            if fp16_scale: s = s.half().float()
            q = torch.clamp(torch.round(G / s), -1, 1)
            return q + 1, q * s
    else:
        raise ValueError(mode)

    best_err = None
    best_dq = None
    best_q = None
    for a in alphas:
        q, dq = step(a)
        err = torch.sum((G - dq) ** 2, dim=1)
        if best_err is None:
            best_err, best_dq, best_q = err, dq, q
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err)
            m2 = m.unsqueeze(1)
            best_dq = torch.where(m2, dq, best_dq)
            best_q = torch.where(m2, q, best_q)
    return best_dq.reshape(orig_shape), best_q.to(torch.int16)


def sqnr_db(W, Wq):
    sig = torch.sum(W * W).item()
    nse = torch.sum((W - Wq) ** 2).item()
    return 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))


def sym_entropy(q, nlev):
    cnt = torch.bincount(q.reshape(-1).long(), minlength=nlev).float()
    p = cnt / cnt.sum()
    p = p[p > 0]
    return float(-(p * torch.log2(p)).sum().item())


def main():
    t0 = time.time()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE=='cuda' else 'CPU'})")
    data_off, idx = parse_gguf_index(GGUF_PATH)
    results = {"dense": {}, "grid_compare": {}, "group_compare": {}, "expert_outliers": {}, "dflash2": {}}

    with open(GGUF_PATH, "rb") as f:
        # 1. Rotation & Kurtosis check on representative REAL dense tensors
        sample_dense = [
            ("output.weight[0:8192]", "output.weight", (0, 8192)),
            ("blk.0.attn_qkv_gate", "blk.0.attn_qkv_gate.weight", None),
            ("blk.0.ssm_out", "blk.0.ssm_out.weight", None),
            ("blk.0.hc_attn_down", "blk.0.hc_attn_down_inject.weight", (0, 256)),
            ("blk.0.hc_attn_inject", "blk.0.hc_attn_down_inject.weight", (256, 260)),
            ("blk.0.hc_attn_up", "blk.0.hc_attn_up.weight", None),
            ("blk.0.ffn_gate_shexp", "blk.0.ffn_gate_shexp.weight", None),
            ("blk.0.ffn_down_shexp", "blk.0.ffn_down_shexp.weight", None),
            ("blk.0.router", "blk.0.ffn_gate_inp.weight", None),
            ("blk.1.ple_key", "blk.1.ple_key.weight", None),
            ("blk.1.ple_value", "blk.1.ple_value.weight", None),
            ("blk.3.attn_q", "blk.3.attn_q.weight", None),
            ("blk.3.attn_k", "blk.3.attn_k.weight", None),
            ("blk.3.attn_output", "blk.3.attn_output.weight", None),
            ("blk.3.indexer.q_proj", "blk.3.indexer.q_proj.weight", None),
            ("blk.19.attn_q", "blk.19.attn_q.weight", None),
            ("blk.19.attn_output", "blk.19.attn_output.weight", None),
            ("blk.19.hc_ffn_down", "blk.19.hc_ffn_down_inject.weight", (0, 256)),
            ("blk.19.hc_ffn_up", "blk.19.hc_ffn_up.weight", None),
            ("blk.39.attn_output", "blk.39.attn_output.weight", None),
            ("blk.39.hc_ffn_up", "blk.39.hc_ffn_up.weight", None),
            ("blk.39.ffn_down_shexp", "blk.39.ffn_down_shexp.weight", None),
        ]

        print("\n=== 1. REAL DENSE TENSORS: RAW vs FWHT-64 vs FWHT-128 (W4_G64 midriser opt-clip) ===")
        print(f"{'Tensor':24s} {'kurtRaw':>8s} {'kurtH64':>8s} {'kurtH128':>8s} | {'W4_raw':>7s} {'W4_H64':>7s} {'W4_H128':>7s} {'W4_DH64':>7s} | {'W6_H64':>7s} {'Q8_H64':>7s}")
        for label, tname, rsl in sample_dense:
            dims, gt, off = idx[tname]
            W = read_gguf_tensor(f, data_off, dims, gt, off, row_slice=rsl)
            st0 = dist_stats(W)
            W64 = apply_fwht(W, 64, False)
            W128 = apply_fwht(W, 128, False)
            WD64 = apply_fwht(W, 64, True, seed=1337)
            st64 = dist_stats(W64)
            st128 = dist_stats(W128)
            s_raw = sqnr_db(W, quant_dequant_group(W, 64, 4, "midriser", True)[0])
            s_h64 = sqnr_db(W64, quant_dequant_group(W64, 64, 4, "midriser", True)[0])
            s_h128 = sqnr_db(W128, quant_dequant_group(W128, 64, 4, "midriser", True)[0])
            s_dh64 = sqnr_db(WD64, quant_dequant_group(WD64, 64, 4, "midriser", True)[0])
            s_w6 = sqnr_db(W64, quant_dequant_group(W64, 64, 6, "sym_signed", True)[0])
            s_q8 = sqnr_db(W64, quant_dequant_group(W64, 64, 8, "sym_signed", False)[0])
            print(f"{label:24s} {st0['excess_kurt']:8.2f} {st64['excess_kurt']:8.2f} {st128['excess_kurt']:8.2f} | {s_raw:6.2f}dB {s_h64:6.2f}dB {s_h128:6.2f}dB {s_dh64:6.2f}dB | {s_w6:6.2f}dB {s_q8:6.2f}dB")
            results["dense"][label] = {
                "shape": list(W.shape), "kurt_raw": st0["excess_kurt"], "max_rms_raw": st0["max_over_rms"],
                "kurt_h64": st64["excess_kurt"], "kurt_h128": st128["excess_kurt"],
                "w4_raw_db": s_raw, "w4_h64_db": s_h64, "w4_h128_db": s_h128, "w4_dh64_db": s_dh64,
                "w6_h64_db": s_w6, "q8_h64_db": s_q8,
            }

        # Router FP16 vs Q8_G64 check
        dims, gt, off = idx["blk.19.ffn_gate_inp.weight"]
        Wr = read_gguf_tensor(f, data_off, dims, gt, off)
        print(f"\nRouter blk.19 F32->FP16 SQNR: {sqnr_db(Wr, Wr.half().float()):.2f} dB | BF16: {sqnr_db(Wr, Wr.bfloat16().float()):.2f} dB | Q8_G64(raw): {sqnr_db(Wr, quant_dequant_group(Wr,64,8,'sym_signed',False)[0]):.2f} dB | Q8_G64(H64): {sqnr_db(apply_fwht(Wr,64), quant_dequant_group(apply_fwht(Wr,64),64,8,'sym_signed',False)[0]):.2f} dB")

        # 2. Grid & Mode comparison on REAL routed experts + lm_head + ssm_out (FWHT-64 vs raw vs FWHT-128)
        print("\n=== 2. GRID & CLIPPING COMPARISON (Group-64, Real Tensors) ===")
        dims_g, gt_g, off_g = idx["blk.19.ffn_gate_exps.weight"]
        W_eg = read_gguf_experts_slice(f, data_off, dims_g, gt_g, off_g, 0, 16)
        dims_d, gt_d, off_d = idx["blk.19.ffn_down_exps.weight"]
        W_ed = read_gguf_experts_slice(f, data_off, dims_d, gt_d, off_d, 0, 16)
        dims_l, gt_l, off_l = idx["output.weight"]
        W_lm = read_gguf_tensor(f, data_off, dims_l, gt_l, off_l, (0, 8192))

        for name, W in [("L19_exp_gate[0:16]", W_eg), ("L19_exp_down[0:16]", W_ed), ("lm_head[0:8192]", W_lm)]:
            print(f"\n--- {name} shape={list(W.shape)} kurt_raw={dist_stats(W)['excess_kurt']:.2f} kurt_H64={dist_stats(apply_fwht(W,64))['excess_kurt']:.2f} kurt_H128={dist_stats(apply_fwht(W,128))['excess_kurt']:.2f} ---")
            print(f"  {'Bits/Mode/Clip':26s} {'bpw':>5s} {'raw_dB':>7s} {'H64_dB':>7s} {'H128_dB':>7s} {'DH64_dB':>7s} {'H(sym)':>7s}")
            W_h64 = apply_fwht(W, 64, False)
            W_h128 = apply_fwht(W, 128, False)
            W_dh64 = apply_fwht(W, 64, True, seed=1337)
            for bits, mode, clip, bpw in [
                (4, "sym_signed", False, 4.25),
                (4, "sym_signed", True,  4.25),
                (4, "twos_comp",  True,  4.25),
                (4, "midriser",   False, 4.25),
                (4, "midriser",   True,  4.25),
                (4, "affine",     True,  4.50),
                (3, "sym_signed", True,  3.25),
                (3, "twos_comp",  True,  3.25),
                (3, "midriser",   False, 3.25),
                (3, "midriser",   True,  3.25),
                (3, "affine",     True,  3.50),
                (2, "ternary",    True,  2.25),
                (2, "twos_comp",  True,  2.25),
                (2, "midriser",   False, 2.25),
                (2, "midriser",   True,  2.25),
                (2, "affine",     True,  2.50),
            ]:
                tag = f"W{bits}_{mode}_{'opt' if clip else 'max'}"
                r_raw = sqnr_db(W, quant_dequant_group(W, 64, bits, mode, clip)[0])
                dq64, q64 = quant_dequant_group(W_h64, 64, bits, mode, clip)
                r_64 = sqnr_db(W_h64, dq64)
                r_128 = sqnr_db(W_h128, quant_dequant_group(W_h128, 64, bits, mode, clip)[0])
                r_d64 = sqnr_db(W_dh64, quant_dequant_group(W_dh64, 64, bits, mode, clip)[0])
                ent = sym_entropy(q64, 1 << bits)
                print(f"  {tag:26s} {bpw:5.2f} {r_raw:7.2f} {r_64:7.2f} {r_128:7.2f} {r_d64:7.2f} {ent:6.3f}b")
                results["grid_compare"][f"{name}:{tag}"] = {
                    "bpw": bpw, "raw": r_raw, "h64": r_64, "h128": r_128, "dh64": r_d64, "entropy_bits": ent
                }

        # 3. Group size G32 vs G64 vs G128 (midriser opt-clip, FWHT-128)
        print("\n=== 3. GROUP SIZE COMPARISON (midriser opt-clip, FWHT-128 on L19_exp_down[0:16]) ===")
        W_h128 = apply_fwht(W_ed, 128, False)
        for bits in (4, 3, 2):
            for gs in (32, 64, 128):
                bpw = bits + 16.0 / gs
                s = sqnr_db(W_h128, quant_dequant_group(W_h128, gs, bits, "midriser", True)[0])
                print(f"  W{bits}_G{gs:<3d}  bpw={bpw:5.3f}  SQNR={s:6.2f} dB")
                results["group_compare"][f"W{bits}_G{gs}"] = {"bpw": bpw, "sqnr_db": s}

        # 4. Outlier scan across ALL 256 experts in 8 sampled layers (2,048 experts x down/gate)
        print("\n=== 4. ROUTED EXPERT OUTLIER SCAN (256 experts/layer, Q6_K source) ===")
        for li in [0, 1, 3, 7, 15, 19, 27, 35, 39]:
            for proj in ["down", "gate"]:
                tname = f"blk.{li}.ffn_{proj}_exps.weight"
                dims, gt, off = idx[tname]
                # Read in 2 chunks of 128 to keep VRAM low
                norms, kurts, ratios = [], [], []
                w2_sqnr = []
                for c0 in (0, 128):
                    We = read_gguf_experts_slice(f, data_off, dims, gt, off, c0, c0+128)
                    rms = torch.sqrt(torch.mean(We * We, dim=(1,2)))
                    mx = We.abs().amax(dim=(1,2))
                    mean = We.mean(dim=(1,2), keepdim=True)
                    xc = We - mean
                    v = (xc * xc).mean(dim=(1,2))
                    k = (xc ** 4).mean(dim=(1,2)) / (v * v + 1e-30) - 3.0
                    norms.append(rms.cpu().numpy())
                    kurts.append(k.cpu().numpy())
                    ratios.append((mx / (rms + 1e-30)).cpu().numpy())
                norms = np.concatenate(norms)
                kurts = np.concatenate(kurts)
                ratios = np.concatenate(ratios)
                top3 = np.argsort(-kurts)[:3]
                top3_str = ", ".join(f"e{e}(k={kurts[e]:.1f},m/r={ratios[e]:.1f})" for e in top3)
                print(f"  L{li:02d}.{proj:4s}: rms med={np.median(norms):.4f} max={norms.max():.4f} | kurt med={np.median(kurts):5.2f} p95={np.percentile(kurts,95):6.2f} max={kurts.max():7.1f} | top: {top3_str}")
                results["expert_outliers"][f"L{li}_{proj}"] = {
                    "rms_med": float(np.median(norms)), "rms_max": float(norms.max()),
                    "kurt_med": float(np.median(kurts)), "kurt_p95": float(np.percentile(kurts,95)),
                    "kurt_max": float(kurts.max()), "top_kurt_experts": [int(x) for x in top3],
                }

    # 5. DFlash2 exact BF16 real-weight quantization check
    if os.path.exists(DFLASH2_PATH):
        from safetensors.torch import load_file
        print("\n=== 5. DFLASH2 (RadixArk 395M BF16) QUANTIZATION CEILING ===")
        sd = load_file(DFLASH2_PATH, device="cpu")
        tot_p = sum(v.numel() for v in sd.values())
        print(f"Loaded {len(sd)} tensors, {tot_p/1e6:.2f}M params")
        print(f"  {'Tensor':46s} {'Shape':16s} {'ParamsM':>7s} {'kurtRaw':>7s} {'W4_raw':>7s} {'W4_H64':>7s} {'Q8_G64':>7s}")
        check_keys = [
            "fc.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.gate_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "layers.4.mlp.down_proj.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook.weight",
            "candidate_selector.successor_codebook.weight",
        ]
        # Resolve actual key names
        all_keys = list(sd.keys())
        for ck in check_keys:
            matches = [k for k in all_keys if k.endswith(ck)]
            if not matches:
                continue
            k = matches[0]
            W = sd[k].float()
            if W.shape[0] > 16384:
                W_sub = W[:16384].to(DEVICE)
            else:
                W_sub = W.to(DEVICE)
            K = W_sub.shape[-1]
            st = dist_stats(W_sub)
            s_raw = sqnr_db(W_sub, quant_dequant_group(W_sub, 64, 4, "midriser", True)[0])
            W_h = apply_fwht(W_sub, 64, False)
            s_h64 = sqnr_db(W_h, quant_dequant_group(W_h, 64, 4, "midriser", True)[0])
            s_q8 = sqnr_db(W_sub, quant_dequant_group(W_sub, 64, 8, "sym_signed", False)[0])
            print(f"  {k:46s} {str(list(W.shape)):16s} {W.numel()/1e6:7.2f} {st['excess_kurt']:7.2f} {s_raw:6.2f}dB {s_h64:6.2f}dB {s_q8:6.2f}dB")
            results["dflash2"][k] = {"shape": list(W.shape), "kurt": st["excess_kurt"], "w4_raw": s_raw, "w4_h64": s_h64, "q8": s_q8}

        # List DFlash2 parameter categories
        cat_p = {}
        for k, v in sd.items():
            if "candidate_selector" in k: c = "candidate_selector"
            elif k.endswith("fc.weight"): c = "fc_proj"
            elif "conv" in k: c = "conv"
            elif "norm" in k: c = "norm"
            elif "mlp" in k: c = "mlp"
            elif "self_attn" in k: c = "self_attn"
            else: c = "other"
            cat_p[c] = cat_p.get(c, 0) + v.numel()
        print("  DFlash2 param breakdown:", {k: f"{v/1e6:.2f}M" for k, v in sorted(cat_p.items(), key=lambda x: -x[1])})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
