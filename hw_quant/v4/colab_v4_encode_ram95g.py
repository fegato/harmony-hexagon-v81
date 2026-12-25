#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""encode_v4_fitq_ram95g.py — Canonical Apache-2.0 40L (+ blk.40 MTP) + lm_head
V4_fitq_ram95g encoder using upstream Morrowmake/fitq (hx_pmfast32 + hx_pmsplit).

Only writes under /content/v4/out_ram95g/ and downloads scratch shards/grams into
/tmp/harmony_v4_pilot/ (immediately removing each file once no pending layer needs it).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gc
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

sys.path.insert(0, "/tmp/fitq_upstream")
sys.path.insert(0, "/content/v4")
sys.path.insert(0, "/content/v3")

from fitq.format import codes as fcodes, header as fhdr
import fitq.convert.rounding as fround
import reader2.fitq_codec as r2c
import fitq_syav_codecs as fq
from colab_v3_pilot import load_radgram2_bytes

FP16_MIN_NORMAL = 6.103515625e-5  # 2^-14: zero subnormals, zero underflow
FP16_MAX_NORMAL = 65504.0
SYA_K_LIST = [0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED]
Q3_K0_LIST = [0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423]
Q3_K1_LIST = [0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37]
CENTRE_SYAV = 32347.0 / 256.0
CENTRE_T4 = 7296.0 / 256.0
MANDATORY_T4 = {11: [154], 24: [247], 36: [17]}
FWHT_SIGN_LO = 0x9D36C6A3596AC534

OUT_DIR = Path("/content/v4/out_ram95g")
CACHE_DIR = Path("/tmp/harmony_v4_pilot")
MODEL_REPO = "Qwen/Qwen4-35B-A3B"
GRAM_REPO = "gostar77/qwen4-35b-a3b-hessians"


def compile_ref_so() -> ctypes.CDLL:
    td = tempfile.mkdtemp(prefix="fitq_v4_ref_")
    c_path = os.path.join(td, "ref.c")
    so_path = os.path.join(td, "libref.so")
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(
            '#include <stdint.h>\n'
            '#include "fitq_ref.h"\n'
            'float get_unit_t2(void) { return FITQ_UNIT_T2_F32; }\n'
            'void decode_batch(const uint32_t *w, int T, int cid, uint8_t *out_u8) {\n'
            '    uint32_t nw = fitq_tile_words(cid);\n'
            '    for (int i = 0; i < T; ++i) {\n'
            '        fitq_decode_tile_16x16(w + (size_t)i * nw, cid, out_u8 + (size_t)i * 256, NULL);\n'
            '    }\n'
            '}\n'
        )
    subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", f"-I{OUT_DIR}", c_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.get_unit_t2.restype = ctypes.c_float
    lib.decode_batch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    return lib


def pack_sign_bits(signs: np.ndarray) -> np.ndarray:
    """Pack ±1 float array [..., D] (D%8==0) -> uint8 [..., D//8]; bit (i&7) of byte (i>>3) = 1 iff -1.0f."""
    orig = signs.shape
    D = orig[-1]
    assert D % 8 == 0
    neg = (signs < 0).astype(np.uint8).reshape(-1, D // 8, 8)
    shifts = np.arange(8, dtype=np.uint8)
    packed = np.bitwise_or.reduce(neg << shifts, axis=-1)
    return np.ascontiguousarray(packed.reshape(*orig[:-1], D // 8), dtype=np.uint8)


def unpack_sign_bits(packed: np.ndarray) -> np.ndarray:
    orig = packed.shape
    B = orig[-1]
    shifts = np.arange(8, dtype=np.uint8)
    bits = (packed.reshape(-1, B, 1) >> shifts) & np.uint8(1)
    return np.where(bits == 1, -1.0, 1.0).astype(np.float32).reshape(*orig[:-1], B * 8)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def layer_done(l: int) -> bool:
    pt = OUT_DIR / f"layer_{l:02d}.pt"
    ok = OUT_DIR / f"layer_{l:02d}.pt.ok"
    return pt.exists() and ok.exists() and pt.stat().st_size > 180 * 1024 * 1024 and len(ok.read_text().strip()) >= 64


def precompute_ldlq_safe(H: torch.Tensor, damp: float, what: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0, 1000.0):
        try:
            dead, U, Ubinv = fround.precompute_ldlq(H.double(), damp * mult, 16, what)
            return dead, U, Ubinv, damp * mult
        except fround.HessianError:
            continue
    raise fround.HessianError(f"{what}: failed Cholesky even at damp={damp*1000.0}")


@torch.no_grad()
def syav_decode_states_gpu(st: torch.Tensor, sya_k_row: torch.Tensor) -> torch.Tensor:
    """st: [T, 64] int64 states -> float32 [T, 64, 4] decoded uint8 values in [0..255]."""
    x = st & 0xFFFFFFFF
    r1 = (x * sya_k_row) & 0xFFFFFFFF
    y = r1 & 0x87878787
    r = (r1 + y + (y << 4)) & 0xFFFFFFFF
    return torch.stack([((r >> (8 * v)) & 0xFF).float() for v in range(4)], dim=-1)


@torch.no_grad()
def pack_t2_states_gpu(st: torch.Tensor) -> torch.Tensor:
    """st: [T, 64] int64 states (kS=8) -> uint32 [T, 16] MSB-first circular words."""
    b = (st & 0xFF).view(-1, 16, 4)
    w = (b[..., 0] << 24) | (b[..., 1] << 16) | (b[..., 2] << 8) | b[..., 3]
    return w.to(torch.uint32)


@torch.no_grad()
def t4_decode_states_gpu(st: torch.Tensor, k0_row: torch.Tensor, k1_row: torch.Tensor) -> torch.Tensor:
    """st: [T, 64] int64 split states -> float32 [T, 64, 4] decoded uint8 values in [0..57]."""
    x = st & 0xFFFFFFFF
    fp = (st >> 32) & 0xFFFF
    A = (x * k0_row) & 0xFFFFFFFF
    B = (x * k1_row) & 0xFFFFFFFF
    c = (A & 0x0F0F0F0F) + ((A >> 4) & 0x0F0F0F0F) + (B & 0x0F0F0F0F)
    return torch.stack([(((c >> (8 * v)) & 0xFF) + (((fp >> (4 * v)) & 0x3) << 2)).float() for v in range(4)], dim=-1)


def pack_t4_states_cpu(st_cpu: torch.Tensor, name: str) -> np.ndarray:
    """st_cpu: [T, 64] int64 split states -> np.uint32 [T, 32] (16 coarse MSB + 16 fine 4-lane planar)."""
    wc = fhdr.check_and_pack_rings(name, st_cpu & 0xFFFFFFFF, 32, 8, name)
    fp = ((st_cpu >> 32) & 0xFFFF).numpy().astype(np.uint32)
    wf = fhdr.pack_fine_words(fp, 2, name)
    return np.ascontiguousarray(np.concatenate([wc, wf], axis=1), dtype=np.uint32)


def assert_scales_clean(s_f16: torch.Tensor, label: str) -> None:
    sf = s_f16.float()
    assert s_f16.dtype == torch.float16, f"{label}: expected float16"
    assert bool(torch.isfinite(sf).all()), f"{label}: NaN/Inf detected!"
    assert bool((sf >= FP16_MIN_NORMAL).all()), f"{label}: subnormal/zero/neg detected! min={sf.min().item()}"
    assert bool((sf <= FP16_MAX_NORMAL).all()), f"{label}: overflow detected! max={sf.max().item()}"


@torch.no_grad()
def post_ldlq_sv_row(Wr: torch.Tensor, Q_rot: torch.Tensor, s_cur: torch.Tensor, Hr: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form H_in-optimal FP16 row scale refit (unit_f32 stays fixed).
    Wr, Q_rot: [B, N, K] float32; s_cur: [B, N] float32; Hr: [K, K] or [B, K, K] or None (identity)."""
    U = Q_rot / s_cur.unsqueeze(-1).clamp(min=FP16_MIN_NORMAL)
    if Hr is None:
        UH = U
    elif Hr.ndim == 2:
        UH = torch.matmul(U, Hr)
    else:
        UH = torch.bmm(U, Hr)
    num = (Wr * UH).sum(dim=-1)
    den = (U * UH).sum(dim=-1)
    valid = torch.isfinite(num) & torch.isfinite(den) & (den > 1e-20) & (num > 0)
    ratio = torch.where(valid, num / den.clamp(min=1e-20), s_cur)
    s_opt_f16 = ratio.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16)
    s_cur_f16 = s_cur.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16)
    s_opt = s_opt_f16.float()
    Q_try = U * s_opt.unsqueeze(-1)
    if Hr is None:
        e_old = (Wr - Q_rot).pow(2).sum(dim=-1)
        e_new = (Wr - Q_try).pow(2).sum(dim=-1)
    elif Hr.ndim == 2:
        Eo = Wr - Q_rot
        En = Wr - Q_try
        e_old = (Eo * torch.matmul(Eo, Hr)).sum(dim=-1)
        e_new = (En * torch.matmul(En, Hr)).sum(dim=-1)
    else:
        Eo = Wr - Q_rot
        En = Wr - Q_try
        e_old = (Eo * torch.bmm(Eo, Hr)).sum(dim=-1)
        e_new = (En * torch.bmm(En, Hr)).sum(dim=-1)
    keep = valid & (e_new < e_old)
    s_out_f16 = torch.where(keep, s_opt_f16, s_cur_f16)
    Q_out = torch.where(keep.unsqueeze(-1), Q_try, Q_rot)
    return Q_out, s_out_f16


@torch.no_grad()
def encode_gu_lockstep(
    W_all_cpu: torch.Tensor,  # [E, 1024, 2048] (or [E, 2048, 1024]) bf16 on CPU
    H_gu: Optional[torch.Tensor],
    in_signs_gu: torch.Tensor,
    ho_gu_all: Optional[torch.Tensor],  # [E, 1024] float32 or None
    cc_gu,
    sya_k_row: torch.Tensor,
    batch_e: int = 256,
    damp: float = 0.01,
    layer_tag: str = "L00",
    tile_bs: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, float]:
    """Returns words_cpu [E, 64, 128, 16] uint32, scales_cpu [E, 1024] float16, hin_db [E], s2_db [E], damp_used."""
    dev = in_signs_gu.device
    E = W_all_cpu.shape[0]
    unit = float(cc_gu.unit)
    centre = float(cc_gu.centre)

    if H_gu is not None:
        Hr = fq.rotate_gram_cols(H_gu, 512, in_signs_gu)
        dead, U, Ubinv, damp_used = precompute_ldlq_safe(Hr, damp, f"{layer_tag}:gu")
    else:
        Hr = None
        dead = U = Ubinv = None
        damp_used = 0.0

    words_cpu = torch.empty((E, 64, 128, 16), dtype=torch.uint32)
    scales_cpu = torch.empty((E, 1024), dtype=torch.float16)
    hin_arr = np.empty(E, dtype=np.float64)
    s2_arr = np.empty(E, dtype=np.float64)

    for e0 in range(0, E, batch_e):
        e1 = min(E, e0 + batch_e)
        B = e1 - e0
        W_b = W_all_cpu[e0:e1].float().to(dev, non_blocking=True)
        if W_b.shape[1:] == (2048, 1024):
            W_b = W_b.transpose(1, 2).contiguous()
        Wr = fq.apply_fwht_cols(W_b, 512, in_signs_gu)
        del W_b
        W_work = Wr.clone()
        if dead is not None and bool(dead.any()):
            W_work[:, :, dead] = 0.0
        rms = W_work.pow(2).mean(dim=2, keepdim=True).sqrt()
        s_raw = rms.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16).float()
        Q_rot = torch.empty_like(Wr)
        w_gpu = torch.empty((B, 64, 128, 16), dtype=torch.uint32, device=dev)

        for b in range(128):
            c0 = b * 16
            c1 = c0 + 16
            Wb = W_work[:, :, c0:c1]
            X = (Wb / s_raw).reshape(B, 64, 16, 16).reshape(B * 64, 64, 4).contiguous()
            n_t = X.shape[0]
            if n_t <= tile_bs:
                st = cc_gu.pm.encode(X, True)
            else:
                st = torch.empty((n_t, 64), dtype=torch.int64, device=dev)
                for ti in range(0, n_t, tile_bs):
                    st[ti:ti + tile_bs] = cc_gu.pm.encode(X[ti:ti + tile_bs], True)
            w_gpu[:, :, b, :] = pack_t2_states_gpu(st).view(B, 64, 16)
            q_f = syav_decode_states_gpu(st, sya_k_row)
            Q_b = ((q_f - centre) * unit).view(B, 1024, 16) * s_raw
            Q_rot[:, :, c0:c1] = Q_b
            if U is not None and b + 1 < 128:
                E_blk = torch.matmul(Wb - Q_b, Ubinv[b])
                W_work[:, :, c1:].view(-1, 2048 - c1).addmm_(E_blk.view(-1, 16), U[c0:c1, c1:], alpha=-1.0)
        del W_work

        # post_ldlq_sv refit + exact orthogonal-invariant metrics in chunks of 64 experts
        s_f16_all = torch.empty((B, 1024), dtype=torch.float16, device=dev)
        s_cur = s_raw.squeeze(2)
        for s0 in range(0, B, 64):
            s1 = min(B, s0 + 64)
            Qr_s, sf_s = post_ldlq_sv_row(Wr[s0:s1], Q_rot[s0:s1], s_cur[s0:s1], Hr)
            Q_rot[s0:s1] = Qr_s
            s_f16_all[s0:s1] = sf_s
            Ef = Wr[s0:s1] - Qr_s
            if Hr is not None:
                sig_r = (Wr[s0:s1] * torch.matmul(Wr[s0:s1], Hr)).sum(dim=2).clamp(min=0.0)
                err_r = (Ef * torch.matmul(Ef, Hr)).sum(dim=2).clamp(min=0.0)
            else:
                sig_r = Wr[s0:s1].pow(2).sum(dim=2)
                err_r = Ef.pow(2).sum(dim=2)
            for j in range(s1 - s0):
                ge = e0 + s0 + j
                sr_j, er_j = sig_r[j], err_r[j]
                hin_arr[ge] = 10.0 * math.log10(max(sr_j.sum().item(), 1e-30) / max(er_j.sum().item(), 1e-30))
                if ho_gu_all is not None:
                    ho = ho_gu_all[ge]
                    s2_arr[ge] = 10.0 * math.log10(max((sr_j * ho).sum().item(), 1e-30) / max((er_j * ho).sum().item(), 1e-30))
                else:
                    s2_arr[ge] = hin_arr[ge]

        assert_scales_clean(s_f16_all, f"{layer_tag}:gu[{e0}:{e1}]")
        words_cpu[e0:e1].copy_(w_gpu)
        scales_cpu[e0:e1].copy_(s_f16_all)
        del Wr, Q_rot, w_gpu, s_f16_all, s_raw
    return words_cpu, scales_cpu, hin_arr, s2_arr, damp_used


@torch.no_grad()
def encode_dn_t2_lockstep(
    W_all_cpu: torch.Tensor,     # [E, 2048, 512] bf16 on CPU
    H_list: Optional[List[torch.Tensor]],  # list of E [512, 512] float32 on GPU, or None
    H_pool: Optional[torch.Tensor],
    in_signs_dn: torch.Tensor,   # [E, 512] float32 on GPU
    out_signs_dn: torch.Tensor,  # [E, 2048] float32 on GPU
    cc_dn,
    sya_k_row: torch.Tensor,
    batch_e: int = 128,
    damp: float = 0.01,
    layer_tag: str = "L00",
    tile_bs: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, int]:
    """Returns words_cpu [E, 128, 32, 16] uint32, scales_cpu [E, 2048] float16, hin_db [E], s2_db [E], n_damp_bumps."""
    dev = in_signs_dn.device
    E = W_all_cpu.shape[0]
    unit = float(cc_dn.unit)
    centre = float(cc_dn.centre)
    words_cpu = torch.empty((E, 128, 32, 16), dtype=torch.uint32)
    scales_cpu = torch.empty((E, 2048), dtype=torch.float16)
    hin_arr = np.empty(E, dtype=np.float64)
    s2_arr = np.empty(E, dtype=np.float64)
    n_bumps = 0

    for e0 in range(0, E, batch_e):
        e1 = min(E, e0 + batch_e)
        B = e1 - e0
        W_orig = W_all_cpu[e0:e1].float().to(dev, non_blocking=True)
        if W_orig.shape[1:] == (512, 2048):
            W_orig = W_orig.transpose(1, 2).contiguous()
        sg_in = in_signs_dn[e0:e1]    # [B, 512]
        sg_out = out_signs_dn[e0:e1]  # [B, 2048]
        H_512 = fq.hadamard_matrix(512, dev)
        H_128 = fq.hadamard_matrix(128, dev)

        # Rotate cols by diag(sg_in) @ H_512, then rows by diag(sg_out) @ H_128 (left-multiply H_128^T @ diag(sg_out))
        Wr = torch.matmul(W_orig * sg_in.unsqueeze(1), H_512)
        Wr = torch.matmul(Wr.transpose(1, 2) * sg_out.unsqueeze(1).reshape(B, 2048),
                          torch.eye(1, device=dev)[:0]) if False else Wr
        Wr_t = (Wr * sg_out.unsqueeze(2)).view(B, 16, 128, 512)
        Wr = torch.matmul(H_128.unsqueeze(0).unsqueeze(0), Wr_t).view(B, 2048, 512).contiguous()
        del Wr_t

        if H_list is not None:
            Hr_b = torch.empty((B, 512, 512), dtype=torch.float32, device=dev)
            U_b = torch.empty((B, 512, 512), dtype=torch.float32, device=dev)
            Ubinv_b = torch.empty((B, 32, 16, 16), dtype=torch.float32, device=dev)
            dead_b = torch.zeros((B, 512), dtype=torch.bool, device=dev)
            for j in range(B):
                ge = e0 + j
                Hr_j = fq.rotate_gram_cols(H_list[ge], 512, sg_in[j])
                try:
                    dj, Uj, Uij, du = precompute_ldlq_safe(Hr_j, damp, f"{layer_tag}:dn:e{ge}")
                    if du > damp * 1.01:
                        n_bumps += 1
                except fround.HessianError:
                    n_bumps += 1
                    Hr_j = fq.rotate_gram_cols(H_pool, 512, sg_in[j])
                    dj, Uj, Uij, _ = precompute_ldlq_safe(Hr_j, damp, f"{layer_tag}:dn:e{ge}:pool")
                Hr_b[j] = Hr_j
                dead_b[j] = dj
                U_b[j] = Uj
                Ubinv_b[j] = Uij
        else:
            Hr_b = U_b = Ubinv_b = dead_b = None

        W_work = Wr.clone()
        if dead_b is not None and bool(dead_b.any()):
            W_work.masked_fill_(dead_b.unsqueeze(1), 0.0)
        rms = W_work.pow(2).mean(dim=2, keepdim=True).sqrt()
        s_raw = rms.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16).float()
        Q_rot = torch.empty_like(Wr)
        w_gpu = torch.empty((B, 128, 32, 16), dtype=torch.uint32, device=dev)

        for b in range(32):
            c0 = b * 16
            c1 = c0 + 16
            Wb = W_work[:, :, c0:c1]
            X = (Wb / s_raw).reshape(B, 128, 16, 16).reshape(B * 128, 64, 4).contiguous()
            n_t = X.shape[0]
            if n_t <= tile_bs:
                st = cc_dn.pm.encode(X, True)
            else:
                st = torch.empty((n_t, 64), dtype=torch.int64, device=dev)
                for ti in range(0, n_t, tile_bs):
                    st[ti:ti + tile_bs] = cc_dn.pm.encode(X[ti:ti + tile_bs], True)
            w_gpu[:, :, b, :] = pack_t2_states_gpu(st).view(B, 128, 16)
            q_f = syav_decode_states_gpu(st, sya_k_row)
            Q_b = ((q_f - centre) * unit).view(B, 2048, 16) * s_raw
            Q_rot[:, :, c0:c1] = Q_b
            if U_b is not None and b + 1 < 32:
                E_blk = torch.bmm(Wb - Q_b, Ubinv_b[:, b])
                W_work[:, :, c1:].baddbmm_(E_blk, U_b[:, c0:c1, c1:], alpha=-1.0)
        del W_work

        Q_rot, s_f16_all = post_ldlq_sv_row(Wr, Q_rot, s_raw.squeeze(2), Hr_b)
        assert_scales_clean(s_f16_all, f"{layer_tag}:dn[{e0}:{e1}]")

        # Invert two-sided FWHT to measure exact unrotated H_in & 2S dB (row leverage ho_dn)
        Q_dq = torch.matmul(H_128.unsqueeze(0).unsqueeze(0), Q_rot.view(B, 16, 128, 512)).view(B, 2048, 512)
        Q_dq = Q_dq * sg_out.unsqueeze(2)
        Q_dq = torch.matmul(Q_dq, H_512) * sg_in.unsqueeze(1)
        for j in range(B):
            ge = e0 + j
            wj = W_orig[j]
            qj = Q_dq[j]
            Hj = H_list[ge] if H_list is not None else None
            ho = wj.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
            hin_arr[ge] = fq.h_sqnr_db(wj, qj, Hj)
            s2_arr[ge] = fq.h_sqnr_db(wj, qj, Hj, ho)

        words_cpu[e0:e1].copy_(w_gpu)
        scales_cpu[e0:e1].copy_(s_f16_all)
        del W_orig, Wr, Q_rot, Q_dq, w_gpu, s_f16_all, s_raw, Hr_b, U_b, Ubinv_b, dead_b
    return words_cpu, scales_cpu, hin_arr, s2_arr, n_bumps


@torch.no_grad()
def encode_dn_t4_selected(
    W_all_cpu: torch.Tensor,
    sel_ids: List[int],
    H_list: Optional[List[torch.Tensor]],
    H_pool: Optional[torch.Tensor],
    in_signs_dn: torch.Tensor,
    out_signs_dn: torch.Tensor,
    cc_t4,
    k0_row: torch.Tensor,
    k1_row: torch.Tensor,
    damp: float = 0.01,
    layer_tag: str = "L00",
) -> Tuple[torch.Tensor, torch.Tensor, List[float], List[float], List[float]]:
    """Encode selected outlier down_proj experts to canonical FITQ t4 (4-lane planar fine words)."""
    dev = in_signs_dn.device
    K_sel = len(sel_ids)
    unit = float(cc_t4.unit)
    centre = float(cc_t4.centre)
    words_np = np.empty((K_sel, 128, 32, 32), dtype=np.uint32)
    scales_cpu = torch.empty((K_sel, 2048), dtype=torch.float16)
    hin_list, s2_list, norm_list = [], [], []

    for idx, e in enumerate(sel_ids):
        w = W_all_cpu[e].float().to(dev)
        if w.shape == (512, 2048):
            w = w.T.contiguous()
        norm_list.append(float(w.norm().item()))
        sg_in = in_signs_dn[e]
        sg_out = out_signs_dn[e]
        Wr = fq.apply_fwht_cols(w, 512, sg_in)
        Wr = fq.apply_fwht_cols(Wr.T.contiguous(), 128, sg_out).T.contiguous()
        He = H_list[e] if H_list is not None else None
        if He is not None:
            Hr = fq.rotate_gram_cols(He, 512, sg_in)
            try:
                dead, U, Ubinv, _ = precompute_ldlq_safe(Hr, damp, f"{layer_tag}:dn_t4:e{e}")
            except fround.HessianError:
                Hr = fq.rotate_gram_cols(H_pool, 512, sg_in)
                dead, U, Ubinv, _ = precompute_ldlq_safe(Hr, damp, f"{layer_tag}:dn_t4:e{e}:pool")
        else:
            Hr = dead = U = Ubinv = None

        W_work = Wr.clone()
        if dead is not None and bool(dead.any()):
            W_work[:, dead] = 0.0
        rms = W_work.pow(2).mean(dim=1, keepdim=True).sqrt()
        s_raw = rms.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16).float()
        Q_rot = torch.empty_like(Wr)
        st_all = torch.empty((128, 32, 64), dtype=torch.int64)
        for b in range(32):
            c0 = b * 16
            c1 = c0 + 16
            Wb = W_work[:, c0:c1]
            X = (Wb / s_raw).reshape(128, 16, 16).reshape(128, 64, 4).contiguous()
            st = cc_t4.pm.encode(X, True)
            st_all[:, b, :].copy_(st)
            q_f = t4_decode_states_gpu(st, k0_row, k1_row)
            Q_b = ((q_f - centre) * unit).view(2048, 16) * s_raw
            Q_rot[:, c0:c1] = Q_b
            if U is not None and b + 1 < 32:
                E_blk = torch.matmul(Wb - Q_b, Ubinv[b])
                W_work[:, c1:].addmm_(E_blk, U[c0:c1, c1:], alpha=-1.0)
        Q_rot_b, sf_b = post_ldlq_sv_row(Wr.unsqueeze(0), Q_rot.unsqueeze(0), s_raw.squeeze(1).unsqueeze(0), Hr)
        Q_rot = Q_rot_b[0]
        sf = sf_b[0]
        assert_scales_clean(sf, f"{layer_tag}:dn_t4:e{e}")
        words_np[idx] = pack_t4_states_cpu(st_all.reshape(128 * 32, 64), f"{layer_tag}.e{e}.dn_t4").reshape(128, 32, 32)
        scales_cpu[idx].copy_(sf)

        dq = fq.inv_fwht_cols(Q_rot.T.contiguous(), 128, sg_out).T.contiguous()
        dq = fq.inv_fwht_cols(dq, 512, sg_in)
        ho = w.pow(2).mean(dim=1).sqrt().clamp(min=1e-6)
        hin_list.append(fq.h_sqnr_db(w, dq, He))
        s2_list.append(fq.h_sqnr_db(w, dq, He, ho))
    return torch.from_numpy(words_np), scales_cpu, hin_list, s2_list, norm_list


def ref_decode_matrix_c(lib: ctypes.CDLL, words_u32: np.ndarray, scales_f16: np.ndarray, cid: int, unit: float, centre: float) -> np.ndarray:
    nt_r, nt_c, nw = words_u32.shape
    T = nt_r * nt_c
    w_c = np.ascontiguousarray(words_u32.reshape(T, nw), dtype=np.uint32)
    q_c = np.empty((T, 256), dtype=np.uint8)
    lib.decode_batch(w_c.ctypes.data, T, cid, q_c.ctypes.data)
    q_mat = q_c.reshape(nt_r, nt_c, 16, 16).transpose(0, 2, 1, 3).reshape(nt_r * 16, nt_c * 16)
    return (q_mat.astype(np.float32) - np.float32(centre)) * np.float32(unit) * scales_f16.astype(np.float32)[:, None]


def quantize_lm_head_w4_g64(wmap: Dict[str, str], dev: torch.device) -> dict:
    out_pt = OUT_DIR / "lm_head_q4_g64.pt"
    out_ok = OUT_DIR / "lm_head_q4_g64.pt.ok"
    if out_pt.exists() and out_ok.exists() and out_pt.stat().st_size > 200 * 1024 * 1024:
        print("[LM_HEAD] Already complete and verified, skipping.", flush=True)
        return {"skipped": True, "size_mb": round(out_pt.stat().st_size / (1024**2), 2)}
    sh = wmap["lm_head.weight"]
    t0 = time.time()
    print(f"[LM_HEAD] Downloading {sh}...", flush=True)
    sh_p = Path(hf_hub_download(MODEL_REPO, sh, local_dir=str(CACHE_DIR)))
    with safe_open(str(sh_p), framework="pt", device="cpu") as sf:
        W = sf.get_tensor("lm_head.weight")  # [248320, 2048] bf16
    N, K = W.shape
    assert N % 32 == 0 and K % 256 == 0, f"Unexpected lm_head shape {(N, K)}"
    H64 = fq.hadamard_matrix(64, dev)
    s64 = torch.tensor([-1.0 if ((FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)], dtype=torch.float32, device=dev)
    q_all = np.empty((N, K), dtype=np.uint8)
    sc_all = np.empty((N, K // 64), dtype=np.float16)
    sig_tot = 0.0
    err_tot = 0.0
    chunk = 8192  # divisible by 32
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        wb = W[r0:r1].float().to(dev)
        xr = torch.matmul(wb.view(-1, K // 64, 64) * s64, H64)  # [r, K//64, 64]
        amax = xr.abs().amax(dim=-1, keepdim=True)
        sc = (amax / 15.0).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16)
        scf = sc.float()
        # Symmetric mid-riser 4-bit: deq = (2*q - 15) * sc, q in {0..15}
        q = torch.round((xr / scf + 15.0) * 0.5).clamp_(0.0, 15.0).to(torch.uint8)
        dq = (2.0 * q.float() - 15.0) * scf
        sig_tot += float(xr.pow(2).sum().item())
        err_tot += float((xr - dq).pow(2).sum().item())
        q_all[r0:r1] = q.view(r1 - r0, K).cpu().numpy()
        sc_all[r0:r1] = sc.squeeze(-1).cpu().numpy()
    del W
    sqnr = 10.0 * math.log10(max(sig_tot, 1e-30) / max(err_tot, 1e-30))
    # Pack bit-exact Harmony Q4_LAYOUT_HVX_TILE32 W4_G64 (matches hvx_quant_ref.h / colab_quantize_qwen4_hvx.py)
    nt, nc = N // 32, K // 256
    qc = q_all.reshape(nt, 32, nc, 2, 128)
    packed = ((qc[..., 0, :] & 0x0F) | ((qc[..., 1, :] & 0x0F) << 4)).astype(np.uint8).reshape(nt, 16 * K)
    sp = np.ascontiguousarray(sc_all.reshape(nt, 32, K // 64)).view(np.uint8).reshape(nt, K)
    blob = np.ascontiguousarray(np.concatenate([packed, sp], axis=1)).reshape(-1)
    assert np.isfinite(sc_all.astype(np.float32)).all() and (sc_all.astype(np.float32) >= FP16_MIN_NORMAL).all()
    # Spot-check unpack on first 32 rows
    t0_raw = blob[:17 * K].reshape(1, 17 * K)
    qp0 = t0_raw[:, :16 * K].reshape(1, 32, nc, 128)
    qu0 = np.stack([qp0 & 0x0F, qp0 >> 4], axis=3).reshape(32, K)
    assert np.array_equal(qu0, q_all[:32]), "lm_head W4_G64 pack round-trip mismatch!"
    payload = {
        "format": "Q4_QT_HVX_W4_G64_TILE32",
        "tensor_name": "lm_head.weight",
        "shape": (int(N), int(K)),
        "group_size": 64,
        "mid_riser": True,
        "formula": "(2.0 * q - 15.0) * s",
        "exp_bias": 0,
        "fwht_size": 64,
        "fwht_sign_lo": int(FWHT_SIGN_LO),
        "sqnr_db": round(sqnr, 3),
        "tile32_blob": torch.from_numpy(blob),
    }
    tmp = OUT_DIR / "lm_head_q4_g64.pt.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_pt)
    digest = sha256_file(out_pt)
    out_ok.write_text(f"{digest}  {out_pt.name}\n", encoding="utf-8")
    # Clean raw model-00032 shard immediately
    if sh_p.exists():
        sh_p.unlink()
    info = {
        "shape": [int(N), int(K)],
        "sqnr_db": round(sqnr, 3),
        "size_mb": round(out_pt.stat().st_size / (1024**2), 2),
        "sha256": digest,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[LM_HEAD] Saved {out_pt.name} ({info['size_mb']} MiB, SQNR={sqnr:.3f} dB, {info['elapsed_s']}s, sha256[:12]={digest[:12]})", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gu-keep", type=int, default=512)
    ap.add_argument("--dn-keep", type=int, default=512)
    ap.add_argument("--gu-batch", type=int, default=256)
    ap.add_argument("--dn-batch", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--blend-alpha", type=float, default=0.85)
    ap.add_argument("--t4-min-k", type=int, default=4)
    ap.add_argument("--t4-max-k", type=int, default=6)
    ap.add_argument("--t4-thresh-2s", type=float, default=9.2)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--end-layer", type=int, default=40)
    ap.add_argument("--skip-lm-head", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    sya_k_row = torch.tensor([SYA_K_LIST[t & 3] for t in range(64)], dtype=torch.int64, device=dev).unsqueeze(0)
    k0_row = torch.tensor([Q3_K0_LIST[t & 3] for t in range(64)], dtype=torch.int64, device=dev).unsqueeze(0)
    k1_row = torch.tensor([Q3_K1_LIST[t & 3] for t in range(64)], dtype=torch.int64, device=dev).unsqueeze(0)

    cc_gu = fcodes.CodeChoice("t2", f"keep{args.gu_keep}")
    cc_dn = fcodes.CodeChoice("t2", f"keep{args.dn_keep}")
    cc_t4 = fcodes.CodeChoice("t4", "1x")
    lib_ref = compile_ref_so()
    c_unit_t2 = float(lib_ref.get_unit_t2())
    assert abs(c_unit_t2 - float(cc_gu.unit)) < 1e-7, f"unit_t2 mismatch: C={c_unit_t2} vs up={cc_gu.unit}"
    assert cc_gu.pm.kernel_plan() == {"pass1": "pmfast32", "pass2": "pmfast32"}
    assert cc_t4.pm.kernel_plan() == {"pass1": "pmsplit", "pass2": "pmsplit"}

    # Startup parity self-checks (t2, t4, sign bitmask packing)
    torch.manual_seed(123)
    Xt = torch.randn(16, 64, 4, device=dev)
    st2 = cc_gu.pm.encode(Xt, True)
    w2 = pack_t2_states_gpu(st2).cpu().numpy()
    q2_gpu = syav_decode_states_gpu(st2, sya_k_row).cpu().numpy().astype(np.uint8).reshape(16, 256)
    q2_c = np.empty((16, 256), dtype=np.uint8)
    lib_ref.decode_batch(np.ascontiguousarray(w2).ctypes.data, 16, 0, q2_c.ctypes.data)
    q2_r2 = r2c.decode_rings(w2, 256, r2c.CODE_TYPES["t2"])
    assert np.array_equal(q2_gpu, q2_c) and np.array_equal(q2_c, q2_r2), "Startup t2 parity FAILED!"

    st4 = cc_t4.pm.encode(Xt, True)
    w4 = pack_t4_states_cpu(st4.cpu(), "selftest_t4")
    q4_gpu = t4_decode_states_gpu(st4, k0_row, k1_row).cpu().numpy().astype(np.uint8).reshape(16, 256)
    q4_c = np.empty((16, 256), dtype=np.uint8)
    lib_ref.decode_batch(np.ascontiguousarray(w4).ctypes.data, 16, 3, q4_c.ctypes.data)
    q4_r2 = r2c.decode_rings(w4, 256, r2c.CODE_TYPES["t4"])
    assert np.array_equal(q4_gpu, q4_c) and np.array_equal(q4_c, q4_r2), "Startup t4 parity FAILED!"

    sg_test = np.where(np.random.default_rng(0).integers(0, 2, size=(4, 512)) == 0, 1.0, -1.0).astype(np.float32)
    pk_test = pack_sign_bits(sg_test)
    assert np.array_equal(unpack_sign_bits(pk_test), sg_test), "Sign bitmask round-trip FAILED!"
    print(f"[STARTUP PASS] t2/t4 C11+reader2+GPU parity=0 mism | unit_t2={cc_gu.unit:.12f} (C={c_unit_t2:.9f}) | unit_t4={cc_t4.unit:.12f}", flush=True)

    idx_p = hf_hub_download(MODEL_REPO, "model.safetensors.index.json", local_dir=str(CACHE_DIR))
    wmap: Dict[str, str] = json.load(open(idx_p))["weight_map"]
    has_mtp = "mtp.layers.0.mlp.experts.gate_up_proj" in wmap and "mtp.layers.0.mlp.experts.down_proj" in wmap
    max_l = min(args.end_layer, 40 if has_mtp else 39)
    all_layers = list(range(args.start_layer, max_l + 1))

    def layer_keys(l: int) -> Tuple[str, str]:
        if l == 40:
            return "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"
        return (
            f"model.language_model.layers.{l}.mlp.experts.gate_up_proj",
            f"model.language_model.layers.{l}.mlp.experts.down_proj",
        )

    pending_layers = [l for l in all_layers if not layer_done(l)]
    shard_last_layer: Dict[str, int] = {}
    for l in range(0, 41 if has_mtp else 40):
        if layer_done(l):
            continue
        kg, kd = layer_keys(l)
        for sh in (wmap[kg], wmap[kd]):
            shard_last_layer[sh] = max(shard_last_layer.get(sh, -1), l)

    commit = subprocess.run(["git", "-C", "/tmp/fitq_upstream", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {
        "recipe": "V4_fitq_ram95g",
        "upstream_repo": "https://github.com/Morrowmake/fitq",
        "upstream_commit": commit,
        "upstream_license_code": "Apache-2.0",
        "upstream_license_spec": "CC-BY-4.0",
        "gpu": torch.cuda.get_device_name(0),
        "model_repo": MODEL_REPO,
        "gram_repo": GRAM_REPO,
        "layers_planned": all_layers,
        "has_mtp_blk40": has_mtp,
        "mtp_hessian_mode": "identity_no_mtp_gram",
        "gu_code": "t2",
        "gu_keep": args.gu_keep,
        "gu_rot_in": 512,
        "gu_rot_out": 1,
        "gu_in_signs_shared": True,
        "gu_batch": args.gu_batch,
        "gate_up_layout": "chunk2_gate_first",
        "dn_t2_code": "t2",
        "dn_keep": args.dn_keep,
        "dn_t4_code": "t4",
        "dn_t4_keep": int(cc_t4.keep),
        "dn_t4_fine_packing": "canonical_4lane_planar_fitq10",
        "dn_rot_in": 512,
        "dn_rot_out": 128,
        "dn_signs_per_expert": True,
        "dn_batch": args.dn_batch,
        "dn_t4_policy": {"min_k": args.t4_min_k, "max_k": args.t4_max_k, "thresh_2s_db": args.t4_thresh_2s, "mandatory": MANDATORY_T4},
        "damp": args.damp,
        "damp_form": "mean",
        "blend_alpha": args.blend_alpha,
        "post_ldlq_sv": True,
        "unit_t2_f32": float(cc_gu.unit),
        "unit_t4_f32": float(cc_t4.unit),
        "c256_t2": 32347,
        "c256_t4": 7296,
        "centre_t2": CENTRE_SYAV,
        "centre_t4": CENTRE_T4,
        "scale_dtype": "float16",
        "scale_min_normal": FP16_MIN_NORMAL,
        "recon_formula": "(q_u8.float() - centre) * unit_f32 * s_row.float()[:, None]",
        "sign_bitmask_spec": "uint8 packed little-endian: bit (i & 7) of byte (i >> 3) == 1 means -1.0f",
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Background prefetch queue (keeps next 2 pending layers fetched concurrently!)
    def fetch_layer(l: int) -> dict:
        kg, kd = layer_keys(l)
        sh_names = sorted({wmap[kg], wmap[kd]})
        gram_rels = [] if l == 40 else [
            f"grams/gram.r0.blk.{l}.ffn_gate_up_exps.bin",
            f"grams/gram.r0.blk.{l}.ffn_down_exps.bin",
            f"grams/experts/blk.{l}.ffn_down_exps.tar",
        ]
        t_f = time.time()
        paths = {}
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = {}
            for sh in sh_names:
                futs[("sh", sh)] = ex.submit(hf_hub_download, MODEL_REPO, sh, local_dir=str(CACHE_DIR))
            for gr in gram_rels:
                futs[("gr", gr)] = ex.submit(hf_hub_download, GRAM_REPO, gr, repo_type="dataset", local_dir=str(CACHE_DIR))
            for k, fut in futs.items():
                paths[k] = Path(fut.result())
        return {"layer": l, "sh_gu": paths[("sh", wmap[kg])], "sh_dn": paths[("sh", wmap[kd])],
                "gram_paths": [paths[("gr", gr)] for gr in gram_rels], "fetch_s": round(time.time() - t_f, 1)}

    q_pref: "queue.Queue[Optional[Tuple[int, object]]]" = queue.Queue(maxsize=2)
    stop_ev = threading.Event()

    def prefetch_worker():
        for l in pending_layers:
            if stop_ev.is_set():
                break
            try:
                q_pref.put((l, fetch_layer(l)))
            except BaseException as exc:
                q_pref.put((l, exc))
                return
        q_pref.put(None)

    pf_thread = threading.Thread(target=prefetch_worker, daemon=True)
    pf_thread.start()

    print(f"=== V4_fitq_ram95g ENCODE START | pending={len(pending_layers)}/{len(all_layers)} | "
          f"gu=t2:k{args.gu_keep}(B={args.gu_batch},r512x1) dn=t2:k{args.dn_keep}(B={args.dn_batch},r512x128)+t4(k={cc_t4.keep}) | "
          f"free={shutil.disk_usage(OUT_DIR).free/(1024**3):.1f} GiB ===", flush=True)

    done_times: List[float] = []
    prog_path = OUT_DIR / "progress.jsonl"
    checked_ldlq_match = False

    try:
        for idx_p_i in range(len(pending_layers)):
            item = q_pref.get()
            assert item is not None
            l, res = item
            if isinstance(res, BaseException):
                raise RuntimeError(f"Prefetch failed on L{l:02d}: {res}") from res
            t_l = time.time()
            torch.cuda.reset_peak_memory_stats()
            kg, kd = layer_keys(l)
            with safe_open(str(res["sh_gu"]), framework="pt", device="cpu") as sf:
                W_gu_all = sf.get_tensor(kg)
            with safe_open(str(res["sh_dn"]), framework="pt", device="cpu") as sf:
                W_dn_all = sf.get_tensor(kd)
            E = int(W_gu_all.shape[0])
            assert E == 256, f"L{l:02d}: expected 256 experts, got {E}"

            if l < 40:
                g_gu_p, g_dn_p, g_tar_p = res["gram_paths"]
                H_gu, _ = load_radgram2_bytes(g_gu_p.read_bytes(), dev)
                H_dn_pool, _ = load_radgram2_bytes(g_dn_p.read_bytes(), dev)
                pe_raw: Dict[int, bytes] = {}
                with tarfile.open(str(g_tar_p), "r") as tf:
                    for mem in tf.getmembers():
                        m = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                        if m:
                            f_obj = tf.extractfile(mem)
                            if f_obj is not None:
                                pe_raw[int(m.group(1))] = f_obj.read()
                H_dn_list: Optional[List[torch.Tensor]] = []
                ho_gu_all: Optional[torch.Tensor] = torch.empty((E, 1024), dtype=torch.float32, device=dev)
                n_blended = 0
                for e in range(E):
                    if e in pe_raw:
                        Ht, nr = load_radgram2_bytes(pe_raw[e], dev)
                        if nr >= 64:
                            alpha = args.blend_alpha * min(1.0, nr / 4096.0)
                            fq.blend_expert_hessian_inplace(Ht, H_dn_pool, alpha=alpha)
                            He = Ht
                            n_blended += 1
                        else:
                            He = H_dn_pool.clone()
                    else:
                        He = H_dn_pool.clone()
                    H_dn_list.append(He)
                    hd = torch.diagonal(He).float().clamp(min=1e-6)
                    ho_gu_all[e, :512] = hd
                    ho_gu_all[e, 512:] = hd
                del pe_raw
            else:
                H_gu = H_dn_pool = H_dn_list = ho_gu_all = None
                n_blended = 0

            # Deterministic Rademacher signs (shared gu in_signs, strictly per-expert dn in & out signs!)
            in_sg_gu_t = fq.deterministic_rademacher(2048, f"L{l}:gu:in", dev)
            in_sg_dn_np = np.stack([fq.deterministic_rademacher(512, f"L{l}:e{e}:dn:in:512", torch.device("cpu")).numpy() for e in range(E)])
            out_sg_dn_np = np.stack([fq.deterministic_rademacher(2048, f"L{l}:e{e}:dn:out:2048", torch.device("cpu")).numpy() for e in range(E)])
            in_sg_dn_t = torch.from_numpy(in_sg_dn_np).to(dev)
            out_sg_dn_t = torch.from_numpy(out_sg_dn_np).to(dev)

            gu_w, gu_s, gu_hin, gu_2s, gu_damp = encode_gu_lockstep(
                W_gu_all, H_gu, in_sg_gu_t, ho_gu_all, cc_gu, sya_k_row,
                batch_e=args.gu_batch, damp=args.damp, layer_tag=f"L{l:02d}",
            )
            dn_w, dn_s, dn_hin, dn_2s, dn_bumps = encode_dn_t2_lockstep(
                W_dn_all, H_dn_list, H_dn_pool, in_sg_dn_t, out_sg_dn_t, cc_dn, sya_k_row,
                batch_e=args.dn_batch, damp=args.damp, layer_tag=f"L{l:02d}",
            )

            # One-time cross-check of vectorized lockstep LDLQ vs upstream fround.ldlq() on first layer e=0!
            if not checked_ldlq_match and H_gu is not None:
                w0g = W_gu_all[0].float().to(dev)
                if w0g.shape == (2048, 1024): w0g = w0g.T.contiguous()
                Hr0 = fq.rotate_gram_cols(H_gu, 512, in_sg_gu_t)
                q_ref = cc_gu.quantizer("chk_g")
                Q_ref = fround.ldlq(fq.apply_fwht_cols(w0g, 512, in_sg_gu_t), Hr0, q_ref, damp=args.damp, lazy=128)
                sq_ref_g = fq.h_sqnr_db(w0g, fq.inv_fwht_cols(Q_ref, 512, in_sg_gu_t), H_gu)
                w0d = W_dn_all[0].float().to(dev)
                if w0d.shape == (512, 2048): w0d = w0d.T.contiguous()
                Hrd = fq.rotate_gram_cols(H_dn_list[0], 512, in_sg_dn_t[0])
                Wrd = fq.apply_fwht_cols(w0d, 512, in_sg_dn_t[0])
                Wrd = fq.apply_fwht_cols(Wrd.T.contiguous(), 128, out_sg_dn_t[0]).T.contiguous()
                qd_ref = cc_dn.quantizer("chk_d")
                Qd_ref = fround.ldlq(Wrd, Hrd, qd_ref, damp=args.damp, lazy=128)
                dqd_ref = fq.inv_fwht_cols(fq.inv_fwht_cols(Qd_ref.T.contiguous(), 128, out_sg_dn_t[0]).T.contiguous(), 512, in_sg_dn_t[0])
                sq_ref_d = fq.h_sqnr_db(w0d, dqd_ref, H_dn_list[0])
                # Note gu_hin/dn_hin include post_ldlq_sv (~+0.008 to +0.025 dB >= sq_ref)
                print(f"[LDLQ_XCHK L{l:02d}.e0] gu_vec+sv={gu_hin[0]:.3f} vs up_ref={sq_ref_g:.3f} (diff={gu_hin[0]-sq_ref_g:+.3f} dB) | "
                      f"dn_vec+sv={dn_hin[0]:.3f} vs up_ref={sq_ref_d:.3f} (diff={dn_hin[0]-sq_ref_d:+.3f} dB)", flush=True)
                assert gu_hin[0] >= sq_ref_g - 0.03 and dn_hin[0] >= sq_ref_d - 0.03, "Vectorized LDLQ diverged below upstream fround.ldlq!"
                checked_ldlq_match = True

            # Select 4..6 outlier down_proj experts for t4 promotion (preserving mandatory pins first)
            order = np.argsort(dn_2s).tolist()
            sel: List[int] = list(MANDATORY_T4.get(l, []))
            for e in order:
                if len(sel) >= args.t4_max_k:
                    break
                if e in sel:
                    continue
                if len(sel) < args.t4_min_k or dn_2s[e] < args.t4_thresh_2s:
                    sel.append(int(e))
            sel = sorted(sel)
            t4_w, t4_s, t4_hin, t4_2s, t4_norms = encode_dn_t4_selected(
                W_dn_all, sel, H_dn_list, H_dn_pool, in_sg_dn_t, out_sg_dn_t, cc_t4, k0_row, k1_row,
                damp=args.damp, layer_tag=f"L{l:02d}",
            )
            for j, e in enumerate(sel):
                gain = t4_2s[j] - float(dn_2s[e])
                if t4_norms[j] > 1e-6:
                    assert gain > 5.0, f"L{l:02d}.e{e}: t4 gain only {gain:.2f} dB (t2={dn_2s[e]:.2f}, t4={t4_2s[j]:.2f})"

            # Slice gate [256, 32, 128, 16] and up [256, 32, 128, 16]
            gate_w = gu_w[:, :32, :, :].contiguous()
            up_w = gu_w[:, 32:, :, :].contiguous()
            gate_s = gu_s[:, :512].contiguous()
            up_s = gu_s[:, 512:].contiguous()
            assert gate_w.shape == (256, 32, 128, 16) and up_w.shape == (256, 32, 128, 16)
            assert dn_w.shape == (256, 128, 32, 16) and t4_w.shape == (len(sel), 128, 32, 32)

            in_sg_gu_bits = pack_sign_bits(in_sg_gu_t.cpu().numpy())
            in_sg_dn_bits = pack_sign_bits(in_sg_dn_np)
            out_sg_dn_bits = pack_sign_bits(out_sg_dn_np)
            assert in_sg_gu_bits.shape == (256,) and in_sg_dn_bits.shape == (256, 64) and out_sg_dn_bits.shape == (256, 256)

            # Per-layer C11 fitq_ref.h + reader2 decode spot-check (gate, up, dn_t2 on e=0, dn_t4 on sel[0])
            sg_g_chk = torch.from_numpy(unpack_sign_bits(in_sg_gu_bits)).to(dev)
            w_g_ref = ref_decode_matrix_c(lib_ref, gate_w[0].numpy(), gate_s[0].numpy(), 0, float(cc_gu.unit), CENTRE_SYAV)
            w_u_ref = ref_decode_matrix_c(lib_ref, up_w[0].numpy(), up_s[0].numpy(), 0, float(cc_gu.unit), CENTRE_SYAV)
            # reader2 cross-check on tile 0 of gate, up, dn_t2, dn_t4
            q_r2_g = r2c.decode_rings(gate_w[0, 0, :4].numpy(), 256, r2c.CODE_TYPES["t2"])
            q_c_g = np.empty((4, 256), dtype=np.uint8)
            lib_ref.decode_batch(np.ascontiguousarray(gate_w[0, 0, :4].numpy()).ctypes.data, 4, 0, q_c_g.ctypes.data)
            assert np.array_equal(q_r2_g, q_c_g)
            q_r2_t4 = r2c.decode_rings(t4_w[0, 0, :4].numpy(), 256, r2c.CODE_TYPES["t4"])
            q_c_t4 = np.empty((4, 256), dtype=np.uint8)
            lib_ref.decode_batch(np.ascontiguousarray(t4_w[0, 0, :4].numpy()).ctypes.data, 4, 3, q_c_t4.ctypes.data)
            assert np.array_equal(q_r2_t4, q_c_t4)

            dq_gu_c = fq.inv_fwht_cols(torch.from_numpy(np.concatenate([w_g_ref, w_u_ref], axis=0)).to(dev), 512, sg_g_chk)
            w0g_orig = W_gu_all[0].float().to(dev)
            if w0g_orig.shape == (2048, 1024): w0g_orig = w0g_orig.T.contiguous()
            sq_gu_c = fq.h_sqnr_db(w0g_orig, dq_gu_c, H_gu)
            assert abs(sq_gu_c - float(gu_hin[0])) < 0.005, f"L{l:02d} gu C11 SQNR mismatch: {sq_gu_c} vs {gu_hin[0]}"

            sg_di = torch.from_numpy(unpack_sign_bits(in_sg_dn_bits[0])).to(dev)
            sg_do = torch.from_numpy(unpack_sign_bits(out_sg_dn_bits[0])).to(dev)
            w_d_ref = torch.from_numpy(ref_decode_matrix_c(lib_ref, dn_w[0].numpy(), dn_s[0].numpy(), 0, float(cc_dn.unit), CENTRE_SYAV)).to(dev)
            dq_dn_c = fq.inv_fwht_cols(fq.inv_fwht_cols(w_d_ref.T.contiguous(), 128, sg_do).T.contiguous(), 512, sg_di)
            w0d_orig = W_dn_all[0].float().to(dev)
            if w0d_orig.shape == (512, 2048): w0d_orig = w0d_orig.T.contiguous()
            sq_dn_c = fq.h_sqnr_db(w0d_orig, dq_dn_c, H_dn_list[0] if H_dn_list is not None else None)
            assert abs(sq_dn_c - float(dn_hin[0])) < 0.005, f"L{l:02d} dn_t2 C11 SQNR mismatch: {sq_dn_c} vs {dn_hin[0]}"

            es0 = sel[0]
            sg_ti = torch.from_numpy(unpack_sign_bits(in_sg_dn_bits[es0])).to(dev)
            sg_to = torch.from_numpy(unpack_sign_bits(out_sg_dn_bits[es0])).to(dev)
            w_t4_ref = torch.from_numpy(ref_decode_matrix_c(lib_ref, t4_w[0].numpy(), t4_s[0].numpy(), 3, float(cc_t4.unit), CENTRE_T4)).to(dev)
            dq_t4_c = fq.inv_fwht_cols(fq.inv_fwht_cols(w_t4_ref.T.contiguous(), 128, sg_to).T.contiguous(), 512, sg_ti)
            wt_orig = W_dn_all[es0].float().to(dev)
            if wt_orig.shape == (512, 2048): wt_orig = wt_orig.T.contiguous()
            sq_t4_c = fq.h_sqnr_db(wt_orig, dq_t4_c, H_dn_list[es0] if H_dn_list is not None else None)
            assert abs(sq_t4_c - float(t4_hin[0])) < 0.005, f"L{l:02d} dn_t4 C11 SQNR mismatch: {sq_t4_c} vs {t4_hin[0]}"

            # Atomic write layer_LL.pt + SHA-256 .ok sidecar
            pt_path = OUT_DIR / f"layer_{l:02d}.pt"
            tmp_path = OUT_DIR / f"layer_{l:02d}.pt.tmp"
            payload = {
                "meta": {
                    "recipe": "V4_fitq_ram95g",
                    "layer": int(l),
                    "is_mtp": bool(l == 40),
                    "hessian_mode": "identity_no_mtp_gram" if l == 40 else "blended_radgram2",
                    "n_experts_blended": int(n_blended),
                    "gu_code": "t2", "gu_keep": int(args.gu_keep), "gu_rot_in": 512, "gu_rot_out": 1,
                    "gate_up_layout": "chunk2_gate_first",
                    "dn_t2_code": "t2", "dn_keep": int(args.dn_keep), "dn_rot_in": 512, "dn_rot_out": 128,
                    "dn_t4_code": "t4", "dn_t4_keep": int(cc_t4.keep), "dn_t4_fine_packing": "canonical_4lane_planar_fitq10",
                    "unit_t2_f32": float(cc_gu.unit), "unit_t4_f32": float(cc_t4.unit),
                    "c256_t2": 32347, "c256_t4": 7296,
                    "centre_t2": CENTRE_SYAV, "centre_t4": CENTRE_T4,
                    "damp": float(args.damp), "gu_damp_used": float(gu_damp), "dn_damp_bumps": int(dn_bumps),
                    "blend_alpha": float(args.blend_alpha), "post_ldlq_sv": True,
                    "upstream_commit": commit,
                    "sign_bitmask_spec": "bit (i&7) of byte (i>>3) == 1 iff -1.0f",
                    "recon_formula": "(q_u8.float() - centre) * unit_f32 * s_row.float()[:, None]",
                },
                "gate_words": gate_w,                                        # uint32 [256, 32, 128, 16]
                "up_words": up_w,                                            # uint32 [256, 32, 128, 16]
                "gate_scales": gate_s,                                       # float16 [256, 512]
                "up_scales": up_s,                                           # float16 [256, 512]
                "in_signs_gu": torch.from_numpy(in_sg_gu_bits),              # uint8 [256]
                "dn_t2_words": dn_w,                                         # uint32 [256, 128, 32, 16]
                "dn_t2_scales": dn_s,                                        # float16 [256, 2048]
                "dn_t4_indices": torch.tensor(sel, dtype=torch.int16),       # int16 [k]
                "dn_t4_words": t4_w,                                         # uint32 [k, 128, 32, 32]
                "dn_t4_scales": t4_s,                                        # float16 [k, 2048]
                "in_signs_dn": torch.from_numpy(in_sg_dn_bits),              # uint8 [256, 64]
                "out_signs_dn": torch.from_numpy(out_sg_dn_bits),            # uint8 [256, 256]
                "metrics": {
                    "gu_hin_db": gu_hin.astype(np.float32),
                    "gu_2s_db": gu_2s.astype(np.float32),
                    "dn_t2_hin_db": dn_hin.astype(np.float32),
                    "dn_t2_2s_db": dn_2s.astype(np.float32),
                    "dn_t4_hin_db": np.array(t4_hin, dtype=np.float32),
                    "dn_t4_2s_db": np.array(t4_2s, dtype=np.float32),
                },
            }
            torch.save(payload, tmp_path)
            with open(tmp_path, "rb") as f_sync:
                os.fsync(f_sync.fileno())
            os.replace(tmp_path, pt_path)
            digest = sha256_file(pt_path)
            (OUT_DIR / f"layer_{l:02d}.pt.ok").write_text(f"{digest}  {pt_path.name}\n", encoding="utf-8")

            # Immediately drop completed gram files and any raw shard with no remaining pending layer
            for gp in res["gram_paths"]:
                if gp.exists():
                    gp.unlink()
            for sh_p in {res["sh_gu"], res["sh_dn"]}:
                if shard_last_layer.get(sh_p.name, -1) <= l and sh_p.exists():
                    sh_p.unlink()

            dt = time.time() - t_l
            done_times.append(dt)
            rem = len(pending_layers) - (idx_p_i + 1)
            eta_min = (float(np.mean(done_times[-6:])) * rem) / 60.0
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
            free_gb = shutil.disk_usage(OUT_DIR).free / (1024**3)
            rec = {
                "layer": int(l),
                "is_mtp": bool(l == 40),
                "elapsed_s": round(dt, 1),
                "fetch_s": res["fetch_s"],
                "eta_min": round(eta_min, 1),
                "size_mb": round(pt_path.stat().st_size / (1024**2), 2),
                "gu_hin_db": round(float(gu_hin.mean()), 3),
                "gu_2s_db": round(float(gu_2s.mean()), 3),
                "dn_t2_hin_db": round(float(dn_hin.mean()), 3),
                "dn_t2_2s_db": round(float(dn_2s.mean()), 3),
                "dn_t2_min_2s_db": round(float(dn_2s.min()), 3),
                "dn_t4_ids": sel,
                "dn_t4_t2_2s_db": [round(float(dn_2s[e]), 3) for e in sel],
                "dn_t4_2s_db": [round(float(v), 3) for v in t4_2s],
                "dn_damp_bumps": int(dn_bumps),
                "c11_mism": 0,
                "sha256": digest,
                "disk_free_gb": round(free_gb, 1),
                "peak_vram_mb": round(peak_mb, 1),
                "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            with open(prog_path, "a", encoding="utf-8") as pf:
                pf.write(json.dumps(rec) + "\n")
                pf.flush()
            print(f"[L{l:02d}] {dt:5.1f}s (eta {eta_min:4.1f}m) | gu={rec['gu_hin_db']:.3f}/{rec['gu_2s_db']:.3f} | "
                  f"dn_t2={rec['dn_t2_hin_db']:.3f}/{rec['dn_t2_2s_db']:.3f} (min={rec['dn_t2_min_2s_db']:.2f}) | "
                  f"t4={sel} -> {rec['dn_t4_2s_db']} | {rec['size_mb']:.1f}MiB | free={free_gb:.1f}GiB | peak={peak_mb:.0f}MB | sha={digest[:10]}", flush=True)

            del W_gu_all, W_dn_all, H_gu, H_dn_pool, H_dn_list, ho_gu_all
            del gu_w, gu_s, gate_w, up_w, gate_s, up_s, dn_w, dn_s, t4_w, t4_s, payload
            gc.collect()
            torch.cuda.empty_cache()

        lm_info = None
        if not args.skip_lm_head:
            lm_info = quantize_lm_head_w4_g64(wmap, dev)
        summary = {"status": "COMPLETE", "layers_encoded_this_run": len(done_times),
                   "total_min_this_run": round(sum(done_times) / 60.0, 2),
                   "lm_head": lm_info, "disk_free_gb": round(shutil.disk_usage(OUT_DIR).free / (1024**3), 1),
                   "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        (OUT_DIR / "DONE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"=== ALL DONE! {json.dumps(summary)} ===", flush=True)
        return 0
    finally:
        stop_ev.set()


if __name__ == "__main__":
    raise SystemExit(main())
