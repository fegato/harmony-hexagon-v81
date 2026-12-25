#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
audit_vision_q4v_ceiling.py — Rule-1 real-data quantization, activation dynamic-range,
and Hexagon v81 Mode D HMX (W8A16 vs W8A8 64x64 vs FP16-HMX FlashAttention/patch_embed)
fidelity ceiling audit for Qwen4-35B-A3B 27-layer Vision ViT (.q4v).

Evaluates exact SQNR (dB), flat cosine, min per-token cosine, and max abs diff against
the upstream BF16->FP32 oracle across real golden, non-square, and high-density Arabic
document/table images.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional for numpy-only CI runners
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import pack_vision as pv  # noqa: E402


def sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    r = ref.astype(np.float64)
    a = approx.astype(np.float64)
    sig = float(np.sum(r * r))
    err = float(np.sum((r - a) ** 2))
    if err <= 0.0:
        return 120.0
    if sig <= 0.0:
        return 0.0
    return 10.0 * math.log10(sig / err)


def eval_metrics(ref: np.ndarray, approx: np.ndarray) -> dict:
    flat_cos = pv.cosine_sim(ref, approx)
    tok_cos = [pv.cosine_sim(ref[i], approx[i]) for i in range(ref.shape[0])]
    diff = np.abs(ref.astype(np.float64) - approx.astype(np.float64))
    return {
        "flat_cos": round(float(flat_cos), 7),
        "min_tok_cos": round(float(min(tok_cos)), 7),
        "mean_tok_cos": round(float(np.mean(tok_cos)), 7),
        "sqnr_db": round(sqnr_db(ref, approx), 3),
        "mean_abs_err": round(float(np.mean(diff)), 6),
        "max_abs_err": round(float(np.max(diff)), 5),
    }


def make_chunk_plan(k_full: int, mode: str) -> List[Tuple[int, int, int]]:
    """Return list of (k0, k_valid, k_chunk) matching Hexagon v81 HMX chunkers."""
    if mode == "cur_576_512":
        base = 576 if k_full == 1152 else 512
        out = []
        k0 = 0
        while k0 < k_full:
            kv = min(base, k_full - k0)
            kc = (kv + 63) & ~63
            out.append((k0, kv, kc))
            k0 += base
        return out
    if mode == "w8a8_512_640":
        if k_full == 1152:
            return [(0, 512, 512), (512, 640, 640)]
        base = 512
        out = []
        k0 = 0
        while k0 < k_full:
            kv = min(base, k_full - k0)
            kc = (kv + 127) & ~127
            out.append((k0, kv, kc))
            k0 += base
        return out
    if mode == "w8a8_1024":
        if k_full == 1152:
            return [(0, 1024, 1024), (1024, 128, 128)]
        base = 1024
        out = []
        k0 = 0
        while k0 < k_full:
            kv = min(base, k_full - k0)
            kc = (kv + 127) & ~127
            out.append((k0, kv, kc))
            k0 += base
        return out
    if mode == "w8a8_256":
        base = 256
        out = []
        k0 = 0
        while k0 < k_full:
            kv = min(base, k_full - k0)
            kc = (kv + 127) & ~127
            out.append((k0, kv, kc))
            k0 += base
        return out
    raise ValueError(f"Unknown chunk plan mode: {mode}")


def q8_0_raw_to_blocks(raw: bytes, n_rows: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack Q4_VDT_Q8_0 bytes into (d_f32 [N, nb], qs_s8 [N, nb, 32])."""
    nb = (k + 31) // 32
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb, 34)
    d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(n_rows, nb).astype(np.float32)
    qs = arr[:, :, 2:].view(np.int8).copy()
    if (k % 32) != 0:
        qs[:, nb - 1, k % 32 :] = 0
    return d, qs


def rescale_q8_0_chunk_np(d_blk: np.ndarray, qs_blk: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """NumPy-only bit-exact equivalent of dsp/asm/hmx_gemm_v81.S q4_hvx_q8_0_prep_rowpair_v81."""
    d_f = d_blk.astype(np.float32)
    d_max = np.max(np.abs(d_f), axis=1)
    safe = np.where(d_max > 0.0, d_max, 1.0).astype(np.float32)
    rq = np.clip(np.rint(d_f * (32767.0 / safe[:, None])), -32767.0, 32767.0)
    rq = np.where(d_max[:, None] > 0.0, rq, 0.0).astype(np.float32)
    prod = qs_blk.astype(np.float32) * rq[:, :, None]
    w_s8 = np.clip(np.rint(prod / 32768.0), -128.0, 127.0).astype(np.float32)
    return w_s8.reshape(d_blk.shape[0], -1), d_max.astype(np.float32)


def sim_hmx_linear_np(
    x: np.ndarray,
    d_all: np.ndarray,
    qs_all: np.ndarray,
    bias: np.ndarray,
    k_full: int,
    chunk_mode: str,
    act_bits: int,
) -> np.ndarray:
    """NumPy-only exact simulation of Hexagon v81 Mode D HMX Q8_0 linear (W8A16 or W8A8)."""
    plan = make_chunk_plan(k_full, chunk_mode)
    y = np.broadcast_to(bias.astype(np.float32)[None, :], (x.shape[0], bias.shape[0])).copy()
    qmax_a = 32767.0 if act_bits == 16 else 127.0
    for k0, kv, _kc in plan:
        b0 = k0 // 32
        nb = (kv + 31) // 32
        w_s8, d_wmax = rescale_q8_0_chunk_np(d_all[:, b0 : b0 + nb], qs_all[:, b0 : b0 + nb, :])
        w_s8 = w_s8[:, :kv]
        l1_w = np.sum(np.abs(w_s8), axis=1).astype(np.int64)
        mag = np.maximum(l1_w << 7, 1)
        bitlen = np.floor(np.log2(mag.astype(np.float64))).astype(np.int64) + 1
        p_shift = np.clip(bitlen - 15, 0, 15)
        shift_scale = np.power(2.0, p_shift.astype(np.float64))
        xc = x[:, k0 : k0 + kv].astype(np.float32)
        amax_x = np.max(np.abs(xc), axis=1)
        safe_x = np.where(amax_x > 0.0, amax_x, 1.0)
        xq = np.clip(np.rint(xc * (qmax_a / safe_x[:, None])), -qmax_a, qmax_a)
        xq = np.where(amax_x[:, None] > 0.0, xq, 0.0)
        if act_bits == 8:
            sx = amax_x / 127.0
            div = shift_scale
        else:
            sx = amax_x * (256.0 / 32767.0)
            div = 256.0 * shift_scale
        acc_int = xq.astype(np.float64) @ w_s8.astype(np.float64).T
        acc_q = np.clip(np.floor((acc_int + 0.5 * div[None, :]) / div[None, :]), -32768.0, 32767.0)
        y = y + (acc_q * (sx.astype(np.float64)[:, None] * (d_wmax.astype(np.float64) * shift_scale)[None, :])).astype(np.float32)
    return y


def rescale_q8_0_chunk_exact(d_blk: "torch.Tensor", qs_blk: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Exact bit-faithful simulation of dsp/asm/hmx_gemm_v81.S q4_hvx_q8_0_prep_rowpair_v81:
      - d_max[r] = max_{b} |d_blk[r, b]|
      - rq[r, b] = clamp(round(32767 * d_blk[r, b] / d_max[r]), -32767, 32767)
      - w_s8[r, b, j] = clamp(round(qs_blk[r, b, j] * rq[r, b] / 32768.0), -128, 127)
        (matches HVX vmpy(s16, s16):<<1:rnd:sat >> 16, i.e., round-to-nearest / 32768)
    Returns (w_s8_f32 [N, nb*32], d_max [N]).
    """
    d_max = d_blk.abs().amax(dim=1)  # [N]
    safe = torch.where(d_max > 0.0, d_max, torch.ones_like(d_max))
    rq = torch.clamp(torch.round(d_blk * (32767.0 / safe[:, None])), -32767.0, 32767.0)
    rq = torch.where(d_max[:, None] > 0.0, rq, torch.zeros_like(rq))
    # HVX vmpy(qs, rq):<<1:rnd:sat high-half -> (qs * rq + 16384) >> 15, then shift by 0 (already /32768)
    prod = qs_blk.to(torch.float32) * rq[:, :, None]
    w_s8 = torch.clamp(torch.round(prod / 32768.0), -128.0, 127.0)
    return w_s8.reshape(d_blk.shape[0], -1), d_max


def sim_hmx_linear_torch(
    x: "torch.Tensor",
    d_all: "torch.Tensor",
    qs_all: "torch.Tensor",
    bias: "torch.Tensor",
    k_full: int,
    chunk_mode: str,
    act_bits: int,
) -> "torch.Tensor":
    """
    Exact simulation of Hexagon v81 Mode D HMX Q8_0 linear:
      - act_bits == 16: W8A16 (q4_hmx_quant_act_i8_chunk_v81: symmetric [-32767..32767] per K-chunk)
      - act_bits == 8:  W8A8  (q4_hmx_quant_act_u8_nosum_v81: symmetric [-127..127] per K-chunk)
    Includes exact Q15 Q8_0 chunk weight rescaling AND HMX U16/U8 HI+LO accumulator shift truncation!
    """
    plan = make_chunk_plan(k_full, chunk_mode)
    y = bias[None, :].expand(x.shape[0], -1).clone()
    qmax_a = 32767.0 if act_bits == 16 else 127.0

    for k0, kv, _kc in plan:
        b0 = k0 // 32
        nb = (kv + 31) // 32
        d_sub = d_all[:, b0 : b0 + nb]
        qs_sub = qs_all[:, b0 : b0 + nb, :]
        w_s8, d_wmax = rescale_q8_0_chunk_exact(d_sub, qs_sub)
        w_s8 = w_s8[:, :kv]

        # HMX L1-safe power-of-2 shift p[c]: acc fits in 16-bit signed [-32768..32767] after >> p[c]
        # For W8A16: mag = (l1_w << 7) in 24-bit? Actually W8A16 shifts >> (8 + p) where 2^p keeps
        # |sum(a16 * w8)| / 2^(8+p) <= 32767; for W8A8: mag = l1_w << 7, p = max(0, 17 - clz(mag))
        l1_w = w_s8.abs().sum(dim=1)  # [N]
        if act_bits == 8:
            # Matches q4_hmx_fill_i8_bias_hilo_f32sc_v81:
            # max_acc = 127 * l1_w <= l1_w << 7; choose smallest p >= 0 s.t. (l1_w << 7) < (32768 << p)
            # p = max(0, ceil(log2((l1_w << 7) / 32768))) = max(0, 17 - clz(l1_w << 7))
            mag = (l1_w.to(torch.int64) << 7).clamp(min=1)
            bitlen = torch.floor(torch.log2(mag.to(torch.float64))).to(torch.int64) + 1
            p_shift = torch.clamp(bitlen - 15, min=0, max=15)
            shift_scale = torch.pow(2.0, p_shift.to(torch.float32))  # 2^p
            # Quantize activations to [-127..127]
            xc = x[:, k0 : k0 + kv]
            amax_x = xc.abs().amax(dim=1)  # [M]
            safe_x = torch.where(amax_x > 0.0, amax_x, torch.ones_like(amax_x))
            xq = torch.clamp(torch.round(xc * (127.0 / safe_x[:, None])), -127.0, 127.0)
            xq = torch.where(amax_x[:, None] > 0.0, xq, torch.zeros_like(xq))
            sx = amax_x / 127.0
            # Exact integer dot product
            acc_int = torch.matmul(xq, w_s8.T)  # exact int values in float32 (<= 1024*127*128 = 16.6M < 2^24!)
            # HMX cvt.ub HI+LO rounds (acc_int + half_r) >> p_shift into 16-bit signed!
            acc_q = torch.floor((acc_int + 0.5 * shift_scale[None, :]) / shift_scale[None, :])
            acc_q = torch.clamp(acc_q, -32768.0, 32767.0)
            y = y + acc_q * (sx[:, None] * (d_wmax * shift_scale)[None, :])
        else:
            # W8A16: q4_hmx_quant_act_i8_chunk_v81 + q4_hmx_fill_i8_bias_f32sc_v81
            # sx = amax * (256 / 32767), acc_hi_lo preserves top 16 bits after >> (8 + p)
            mag = (l1_w.to(torch.int64) << 7).clamp(min=1)
            bitlen = torch.floor(torch.log2(mag.to(torch.float64))).to(torch.int64) + 1
            p_shift = torch.clamp(bitlen - 15, min=0, max=15)
            shift_scale = torch.pow(2.0, p_shift.to(torch.float32))
            xc = x[:, k0 : k0 + kv]
            amax_x = xc.abs().amax(dim=1)
            safe_x = torch.where(amax_x > 0.0, amax_x, torch.ones_like(amax_x))
            xq = torch.clamp(torch.round(xc * (qmax_a / safe_x[:, None])), -qmax_a, qmax_a)
            xq = torch.where(amax_x[:, None] > 0.0, xq, torch.zeros_like(xq))
            sx = amax_x * (256.0 / 32767.0)
            # Compute dot in float64 to avoid >2^24 rounding on 16b*8b sum
            acc_int = torch.matmul(xq.to(torch.float64), w_s8.to(torch.float64).T)
            div = (256.0 * shift_scale).to(torch.float64)
            acc_q = torch.floor((acc_int + 0.5 * div[None, :]) / div[None, :]).to(torch.float32)
            acc_q = torch.clamp(acc_q, -32768.0, 32767.0)
            y = y + acc_q * (sx[:, None] * (d_wmax * shift_scale)[None, :])
    return y


def make_synthetic_arabic_document(w: int, h: int, dense: bool = True) -> np.ndarray:
    """Render a realistic diacritized Arabic document + table page using system fonts (or crisp fallback)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        # Pure-NumPy high-contrast synthetic document fallback (for minimal CI environments)
        arr = np.full((h, w, 3), 248, dtype=np.uint8)
        arr[8 : h - 8 : 20, 16 : w - 16, :] = 22
        arr[h // 2 : h - 16, 20 : w - 20 : max(32, w // 6), :] = 50
        return arr

    img = Image.new("RGB", (w, h), (250, 249, 245))
    draw = ImageDraw.Draw(img)

    font_paths: List[Path] = []
    windir = os.environ.get("WINDIR")
    if windir:
        fdir = Path(windir) / "Fonts"
        font_paths.extend([fdir / "trado.ttf", fdir / "tahoma.ttf", fdir / "arial.ttf"])
    font_paths.extend([
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ])
    font_file = next((str(p) for p in font_paths if p.is_file()), None)

    def get_font(sz: int):
        if font_file:
            try:
                return ImageFont.truetype(font_file, sz)
            except Exception:
                pass
        return ImageFont.load_default()

    if not dense:
        # Match 640x220 2-line arabic_page.png style
        f_title = get_font(38)
        f_body = get_font(34)
        draw.text((120, 42), "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ", fill=(18, 18, 22), font=f_title)
        draw.text((140, 120), "اللغة العربية لغة جميلة وغنية.", fill=(24, 24, 28), font=f_body)
        return np.asarray(img, dtype=np.uint8)

    # Dense document: border, header, small diacritized Arabic lines, table with numbers & mixed script
    draw.rectangle([16, 16, w - 17, h - 17], outline=(40, 45, 60), width=2)
    draw.rectangle([24, 24, w - 25, 76], fill=(232, 236, 244), outline=(80, 90, 110), width=1)
    f_hdr = get_font(26)
    f_sm = get_font(15)
    f_xs = get_font(12)
    draw.text((48, 36), "تقرير الأداء الهندسي — بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ (2026)", fill=(15, 25, 45), font=f_hdr)

    lines = [
        "١. اللغة العربية لغةٌ جميلةٌ وغنيةٌ بالتشكيلِ والدقةِ النحويةِ والإملائيةِ في الوثائقِ المصوّرة.",
        "٢. اختبارُ قراءةِ النصوصِ الصغيرةِ: ب ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ه و ي.",
        "٣. الجداولُ الماليةُ والهندسيةُ تتطلبُ دقةً عاليةً في التمييزِ بين النقاطِ والحركاتِ والأرقامِ ٠١٢٣٤٥٦٧٨٩.",
        "4. Mixed EN/AR technical spec: Qwen4-35B-A3B ViT D=1152, H=16, HD=72, MLP=4304, SQNR >= 34.8 dB.",
    ]
    y = 92
    while y < int(h * 0.52):
        for ln in lines:
            if y >= int(h * 0.52):
                break
            draw.text((34, y), ln, fill=(20, 20, 24), font=f_sm)
            y += 22

    # Multi-column table in lower half
    ty0 = int(h * 0.55)
    ty1 = h - 32
    tx0, tx1 = 30, w - 30
    ncols = 5
    nrows = max(6, (ty1 - ty0) // 26)
    col_w = (tx1 - tx0) // ncols
    row_h = (ty1 - ty0) // nrows
    for r in range(nrows + 1):
        ry = ty0 + r * row_h
        draw.line([(tx0, ry), (tx1, ry)], fill=(60, 65, 75), width=1)
    for c in range(ncols + 1):
        cx = tx0 + c * col_w
        draw.line([(cx, ty0), (cx, ty0 + nrows * row_h)], fill=(60, 65, 75), width=1)
    headers = ["البند / Item", "الدقة SQNR", "الزمن ms", "التباين Cos", "الحالة Status"]
    for c, hd in enumerate(headers):
        draw.rectangle([tx0 + c * col_w + 1, ty0 + 1, tx0 + (c + 1) * col_w - 1, ty0 + row_h - 1], fill=(220, 226, 238))
        draw.text((tx0 + c * col_w + 6, ty0 + 4), hd, fill=(10, 15, 30), font=f_xs)
    for r in range(1, nrows):
        vals = [f"طبقة L{r:02d} — اختبار", f"{35.0 + 0.17 * r:.2f} dB", f"{12.4 + 1.3 * r:.1f}", f"0.999{80 + (r % 19):02d}", "PASS ناجح"]
        for c, val in enumerate(vals):
            draw.text((tx0 + c * col_w + 6, ty0 + r * row_h + 5), val, fill=(25, 25, 30), font=f_xs)
    return np.asarray(img, dtype=np.uint8)


def load_real_weights(bf16_st: Path, q4v_path: Path, device: "torch.device"):
    """Load BF16 reference tensors and Q4V1 raw Q8_0 blocks + dequantized tensors."""
    slot_to_name: Dict[Tuple[int, int], str] = {}
    for n, (tid, _) in pv.FRONT_TIDS.items():
        slot_to_name[(tid, pv.Q4_VIS_LAYER_GLOBAL)] = n
    for n, (tid, _) in pv.MERGER_TIDS.items():
        slot_to_name[(tid, pv.Q4_VIS_LAYER_GLOBAL)] = n
    for lid in range(pv.Q4_VIS_DEPTH):
        for suf, (tid, _) in pv.BLOCK_SUFFIX_TIDS.items():
            slot_to_name[(tid, lid)] = f"model.visual.blocks.{lid}.{suf}"

    bf16_w: Dict[Tuple[int, int], "torch.Tensor"] = {}
    with pv.SafetensorsReader(bf16_st) as srd:
        for slot, name in slot_to_name.items():
            bf16_w[slot] = torch.from_numpy(srd.read_f32(name)).to(device)

    q4v_deq: Dict[Tuple[int, int], "torch.Tensor"] = {}
    q4v_q8: Dict[Tuple[int, int], Tuple["torch.Tensor", "torch.Tensor"]] = {}
    with pv.Q4VReader(q4v_path) as qr:
        for d in qr.descs:
            slot = (d["tid"], d["layer_id"])
            arr_f32 = qr.load_f32(d["tid"], d["layer_id"])
            q4v_deq[slot] = torch.from_numpy(arr_f32).to(device)
            if d["dtype"] == pv.Q4_VDT_Q8_0:
                qr._fp.seek(d["file_offset"])
                raw = qr._fp.read(d["byte_size"])
                row_elems = d["n_elems"] // d["dims"][0]
                d_np, qs_np = q8_0_raw_to_blocks(raw, d["dims"][0], row_elems)
                q4v_q8[slot] = (
                    torch.from_numpy(d_np).to(device),
                    torch.from_numpy(qs_np).to(device),
                )
    return bf16_w, q4v_deq, q4v_q8


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn


@_no_grad
def audit_static_q8_rescaling(bf16_w, q4v_deq, q4v_q8) -> dict:
    """Measure exact per-tensor SQNR of Q8_0 vs BF16 AND after DSP Q15 chunk rescaling."""
    groups = {
        "patch_embed_f16": [(1, pv.Q4_VIS_LAYER_GLOBAL)],
        "pos_embed_f16": [(3, pv.Q4_VIS_LAYER_GLOBAL)],
        "blk_qkv": [(12, l) for l in range(27)],
        "blk_proj": [(14, l) for l in range(27)],
        "blk_fc1": [(18, l) for l in range(27)],
        "blk_fc2": [(20, l) for l in range(27)],
        "merger_fc1": [(32, pv.Q4_VIS_LAYER_GLOBAL)],
        "merger_fc2": [(34, pv.Q4_VIS_LAYER_GLOBAL)],
    }
    res = {}
    for gname, slots in groups.items():
        sq_base = []
        sq_576_512 = []
        sq_512_640 = []
        sq_1024 = []
        sq_256 = []
        sq_q8row = []
        scale_ratios_512 = []
        scale_ratios_1024 = []
        for slot in slots:
            w_ref = bf16_w[slot]
            w_q = q4v_deq[slot]
            sq_base.append(sqnr_db(w_ref.cpu().numpy(), w_q.cpu().numpy()))
            if slot in q4v_q8:
                d_all, qs_all = q4v_q8[slot]
                k_full = w_ref.shape[1]
                # Measure Q8_ROW ceiling
                rmax = w_ref.abs().amax(dim=1, keepdim=True).clamp(min=1e-30)
                w_row = torch.clamp(torch.round(w_ref * (127.0 / rmax)), -127.0, 127.0) * (rmax / 127.0)
                sq_q8row.append(sqnr_db(w_ref.cpu().numpy(), w_row.cpu().numpy()))
                for plan_name, dest in [
                    ("cur_576_512", sq_576_512),
                    ("w8a8_512_640", sq_512_640),
                    ("w8a8_1024", sq_1024),
                    ("w8a8_256", sq_256),
                ]:
                    w_rec = torch.empty_like(w_ref)
                    for k0, kv, _ in make_chunk_plan(k_full, plan_name):
                        b0 = k0 // 32
                        nb = (kv + 31) // 32
                        d_sub = d_all[:, b0 : b0 + nb]
                        ws8, dmax = rescale_q8_0_chunk_exact(d_sub, qs_all[:, b0 : b0 + nb, :])
                        w_rec[:, k0 : k0 + kv] = ws8[:, :kv] * dmax[:, None]
                        if plan_name == "w8a8_512_640":
                            med = torch.median(d_sub, dim=1).values.clamp(min=1e-12)
                            scale_ratios_512.append(float((dmax / med).mean().item()))
                        elif plan_name == "w8a8_1024":
                            med = torch.median(d_sub, dim=1).values.clamp(min=1e-12)
                            scale_ratios_1024.append(float((dmax / med).mean().item()))
                    dest.append(sqnr_db(w_ref.cpu().numpy(), w_rec.cpu().numpy()))
        entry = {
            "count": len(slots),
            "q4v_base_sqnr_db": round(float(np.mean(sq_base)), 3),
            "q4v_min_sqnr_db": round(float(np.min(sq_base)), 3),
        }
        if sq_576_512:
            entry["dsp_rescale_cur_576_512_sqnr_db"] = round(float(np.mean(sq_576_512)), 3)
            entry["dsp_rescale_512_640_sqnr_db"] = round(float(np.mean(sq_512_640)), 3)
            entry["dsp_rescale_1024_sqnr_db"] = round(float(np.mean(sq_1024)), 3)
            entry["dsp_rescale_256_sqnr_db"] = round(float(np.mean(sq_256)), 3)
            entry["q8_row_sqnr_db"] = round(float(np.mean(sq_q8row)), 3)
            entry["mean_dmax_over_dmed_512"] = round(float(np.mean(scale_ratios_512)), 3)
            entry["mean_dmax_over_dmed_1024"] = round(float(np.mean(scale_ratios_1024)), 3)
        res[gname] = entry
    return res


@_no_grad
def run_vit_mode_torch(
    rgb_u8: np.ndarray,
    weights_deq: Dict[Tuple[int, int], "torch.Tensor"],
    weights_q8: Optional[Dict[Tuple[int, int], Tuple["torch.Tensor", "torch.Tensor"]]],
    device: "torch.device",
    *,
    mode: str = "fp32",
    merger_act: str = "erf",
    fp16_patch: bool = False,
    fp16_attn: bool = False,
    ln_f32: bool = False,
    collect_stats: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    modes:
      - 'fp32'                : exact FP32 matmul using weights_deq
      - 'w8a16_cur'           : DSP W8A16 (cur_576_512)
      - 'w8a8_512_640'        : DSP W8A8 64x64 (512/640) everywhere
      - 'w8a8_1024'           : DSP W8A8 64x64 (1024) everywhere
      - 'w8a8_256'            : DSP W8A8 64x64 (256) everywhere
      - 'hybrid_m_w8a16'      : W8A8 (512/640) on 27 blks, W8A16 on merger
      - 'hybrid_fc2m_w8a16'   : W8A8 (512/640) on qkv/proj/fc1, W8A16 on fc2+merger
      - 'hybrid_w8a8_m_fc2'   : W8A8 (1024) on qkv/proj/fc1, W8A16 (512) on fc2+merger
    """
    h_px, w_px, _ = rgb_u8.shape
    P, D, H, HD = 16, 1152, 16, 72
    ph, pw = h_px // P, w_px // P
    ny, nx = ph // 2, pw // 2
    n_tok = ph * pw
    m_tok = ny * nx

    chw = ((rgb_u8.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1).copy()
    t_idx = np.arange(n_tok, dtype=np.int32)
    b_idx = t_idx >> 2
    r_idx = t_idx & 3
    ty = ((b_idx // nx) << 1) | (r_idx >> 1)
    tx = ((b_idx % nx) << 1) | (r_idx & 1)

    patches_np = np.empty((n_tok, 3 * P * P), dtype=np.float32)
    for t in range(n_tok):
        py, px = int(ty[t]) * P, int(tx[t]) * P
        patches_np[t] = chw[:, py : py + P, px : px + P].reshape(-1)
    patches = torch.from_numpy(patches_np).to(device)

    w_patch = weights_deq[(1, pv.Q4_VIS_LAYER_GLOBAL)]
    b_patch = weights_deq[(2, pv.Q4_VIS_LAYER_GLOBAL)]
    w_still = (w_patch[:, :, 0, :, :] + w_patch[:, :, 1, :, :]).reshape(D, 3 * P * P)
    if fp16_patch:
        x = torch.matmul(patches.to(torch.float16).to(torch.float32), w_still.to(torch.float16).to(torch.float32).T) + b_patch[None, :]
    else:
        x = torch.matmul(patches, w_still.T) + b_patch[None, :]

    # Bilinear pos_embed
    pos_tbl = weights_deq[(3, pv.Q4_VIS_LAYER_GLOBAL)].reshape(48, 48, D)
    sfx = (pw - 1.0) / 47.0 if pw > 1 else pw / 48.0
    sfy = (ph - 1.0) / 47.0 if ph > 1 else ph / 48.0
    fy = torch.from_numpy(ty.astype(np.float64) / sfy)
    fx = torch.from_numpy(tx.astype(np.float64) / sfx)
    y0 = torch.clamp(torch.floor(fy).to(torch.long), 0, 47).to(device)
    x0 = torch.clamp(torch.floor(fx).to(torch.long), 0, 47).to(device)
    y1 = torch.clamp(y0 + 1, 0, 47)
    x1 = torch.clamp(x0 + 1, 0, 47)
    dy = torch.clamp(fy - torch.floor(fy), 0.0, 1.0).to(torch.float32).to(device)[:, None]
    dx = torch.clamp(fx - torch.floor(fx), 0.0, 1.0).to(torch.float32).to(device)[:, None]
    x = x + (
        pos_tbl[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + pos_tbl[y0, x1] * dx * (1.0 - dy)
        + pos_tbl[y1, x0] * (1.0 - dx) * dy
        + pos_tbl[y1, x1] * dx * dy
    )

    # 2D ViT RoPE
    half, quarter = HD // 2, HD // 4
    inv_freq = np.power(10000.0, -2.0 * np.arange(quarter, dtype=np.float64) / float(half))
    ang = np.concatenate([ty.astype(np.float64)[:, None] * inv_freq[None, :],
                          tx.astype(np.float64)[:, None] * inv_freq[None, :]], axis=-1)
    rcos = torch.from_numpy(np.cos(ang).astype(np.float32)).to(device)[:, None, :]
    rsin = torch.from_numpy(np.sin(ang).astype(np.float32)).to(device)[:, None, :]
    scale = 1.0 / math.sqrt(float(HD))

    stats: Dict[str, List[float]] = {
        "qkv_crest": [], "proj_crest": [], "fc1_crest": [], "fc2_crest": [],
        "m1_crest": [], "m2_crest": [], "q_max": [], "k_max": [], "v_max": [], "sc_max": [],
    }

    def do_ln(inp: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if ln_f32:
            mu = inp.mean(dim=-1, keepdim=True)
            var = ((inp - mu) ** 2).mean(dim=-1, keepdim=True)
            return (inp - mu) * torch.rsqrt(var + 1e-6) * w + b
        xd = inp.to(torch.float64)
        mu = xd.mean(dim=-1, keepdim=True)
        var = ((xd - mu) ** 2).mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(var + 1e-6)
        return ((xd - mu) * inv * w.to(torch.float64) + b.to(torch.float64)).to(torch.float32)

    def do_lin(inp: torch.Tensor, tid: int, lid: int, kind: str) -> torch.Tensor:
        w_deq = weights_deq[(tid, lid)]
        b = weights_deq[(tid + 1, lid)]
        if collect_stats:
            rms = float(torch.sqrt((inp * inp).mean()).item()) + 1e-12
            mx = float(inp.abs().max().item())
            stats[f"{kind}_crest"].append(mx / rms)
        if mode == "fp32" or weights_q8 is None or (tid, lid) not in weights_q8:
            return torch.matmul(inp, w_deq.T) + b[None, :]
        d_all, qs_all = weights_q8[(tid, lid)]
        k_full = w_deq.shape[1]
        if mode == "w8a16_cur":
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "cur_576_512", 16)
        if mode == "w8a8_512_640":
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_512_640", 8)
        if mode == "w8a8_1024":
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_1024", 8)
        if mode == "w8a8_256":
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_256", 8)
        if mode == "hybrid_m_w8a16":
            if kind in ("m1", "m2"):
                return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "cur_576_512", 16)
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_512_640", 8)
        if mode == "hybrid_fc2m_w8a16":
            if kind in ("fc2", "m1", "m2"):
                return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "cur_576_512", 16)
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_512_640", 8)
        if mode == "hybrid_w8a8_m_fc2":
            if kind in ("fc2", "m1", "m2"):
                return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "cur_576_512", 16)
            return sim_hmx_linear_torch(inp, d_all, qs_all, b, k_full, "w8a8_1024", 8)
        raise ValueError(mode)

    for lid in range(pv.Q4_VIS_DEPTH):
        h1 = do_ln(x, weights_deq[(10, lid)], weights_deq[(11, lid)])
        qkv = do_lin(h1, 12, lid, "qkv")
        q = qkv[:, 0:D].reshape(n_tok, H, HD).clone()
        k = qkv[:, D : 2 * D].reshape(n_tok, H, HD).clone()
        v = qkv[:, 2 * D : 3 * D].reshape(n_tok, H, HD)

        q0, q1 = q[:, :, :half].clone(), q[:, :, half:].clone()
        q[:, :, :half] = q0 * rcos - q1 * rsin
        q[:, :, half:] = q0 * rsin + q1 * rcos
        k0, k1 = k[:, :, :half].clone(), k[:, :, half:].clone()
        k[:, :, :half] = k0 * rcos - k1 * rsin
        k[:, :, half:] = k0 * rsin + k1 * rcos

        qh = q.permute(1, 0, 2)  # [H, N, HD]
        kh = k.permute(1, 0, 2)
        vh = v.permute(1, 0, 2)
        if collect_stats:
            stats["q_max"].append(float(qh.abs().max().item()))
            stats["k_max"].append(float(kh.abs().max().item()))
            stats["v_max"].append(float(vh.abs().max().item()))

        if fp16_attn:
            # Simulate Hexagon v81 FP16 Deep-HMX FlashAttention:
            #   - Per-head maxabs scaling for Q, K, V into safe FP16 (prevents overflow/subnormal!)
            #   - Q @ K^T in FP16 HMX -> FP16 output (with fused scale!) -> FP32 online softmax
            #   - P in FP16 [0..1] @ V_scaled in FP16 HMX -> FP16 tile -> FP32 online O accumulation!
            q_sc = (qh.abs().amax(dim=(1, 2), keepdim=True) / 32.0).clamp(min=1e-6)
            k_sc = (kh.abs().amax(dim=(1, 2), keepdim=True) / 32.0).clamp(min=1e-6)
            v_sc = (vh.abs().amax(dim=(1, 2), keepdim=True) / 32.0).clamp(min=1e-6)
            q_h = (qh / q_sc).to(torch.float16).to(torch.float32)
            k_h = (kh / k_sc).to(torch.float16).to(torch.float32)
            v_h = (vh / v_sc).to(torch.float16).to(torch.float32)
            # HMX cvt.hf rounds score tile to FP16
            sc_h = (torch.matmul(q_h, k_h.transpose(1, 2)) * (scale * q_sc * k_sc)).to(torch.float16).to(torch.float32)
            sc_h = sc_h - sc_h.amax(dim=-1, keepdim=True)
            ex = torch.exp(sc_h)
            attn = ex / ex.sum(dim=-1, keepdim=True)
            # P cast to FP16, PV tile rounded to FP16, accumulated in FP32
            ctx = (torch.matmul(attn.to(torch.float16).to(torch.float32), v_h).to(torch.float16).to(torch.float32) * v_sc)
            ctx = ctx.permute(1, 0, 2).reshape(n_tok, D)
        else:
            sc = torch.matmul(qh, kh.transpose(1, 2)) * scale
            if collect_stats:
                stats["sc_max"].append(float(sc.abs().max().item()))
            sc = sc - sc.amax(dim=-1, keepdim=True)
            ex = torch.exp(sc)
            attn = ex / ex.sum(dim=-1, keepdim=True)
            ctx = torch.matmul(attn, vh).permute(1, 0, 2).reshape(n_tok, D)

        x = x + do_lin(ctx, 14, lid, "proj")
        h2 = do_ln(x, weights_deq[(16, lid)], weights_deq[(17, lid)])
        u = F.gelu(do_lin(h2, 18, lid, "fc1"), approximate="tanh")
        x = x + do_lin(u, 20, lid, "fc2")

    h_post = do_ln(x, weights_deq[(30, pv.Q4_VIS_LAYER_GLOBAL)], weights_deq[(31, pv.Q4_VIS_LAYER_GLOBAL)])
    h_merged = h_post.reshape(m_tok, 4 * D)
    m1_pre = do_lin(h_merged, 32, pv.Q4_VIS_LAYER_GLOBAL, "m1")
    m1 = F.gelu(m1_pre, approximate="tanh" if merger_act == "tanh" else "none")
    out = do_lin(m1, 34, pv.Q4_VIS_LAYER_GLOBAL, "m2")

    summary_stats = {}
    if collect_stats:
        for k, vals in stats.items():
            if vals:
                summary_stats[k] = {"mean": round(float(np.mean(vals)), 3), "max": round(float(np.max(vals)), 3)}
    return out.cpu().numpy(), summary_stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Rule-1 real-data Qwen4 27L ViT quantization & HMX precision audit.")
    ap.add_argument("--bf16-st", required=True, help="Path to qwen4_visual_bf16.safetensors")
    ap.add_argument("--q4v", required=True, help="Path to qwen4_vision_q8.q4v")
    ap.add_argument("--golden-rgb", default="", help="Optional path to golden_vis_test_rgb.u8 (224x224)")
    ap.add_argument("--out-json", default="", help="Optional output JSON report path")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[audit] device={device}", flush=True)

    bf16_w, q4v_deq, q4v_q8 = load_real_weights(Path(args.bf16_st), Path(args.q4v), device)
    print(f"[audit] loaded {len(bf16_w)} BF16 tensors and {len(q4v_q8)} Q8_0 matrices ({time.monotonic()-t0:.1f}s)", flush=True)

    static_audit = audit_static_q8_rescaling(bf16_w, q4v_deq, q4v_q8)
    print("\n=== 1. STATIC PER-GROUP WEIGHT SQNR (BF16 vs Q8_0 vs DSP Q15 Chunk Rescale) ===", flush=True)
    for k, v in static_audit.items():
        print(f"  {k:16s}: {v}", flush=True)

    images: List[Tuple[str, np.ndarray]] = []
    if args.golden_rgb and Path(args.golden_rgb).is_file():
        g = np.frombuffer(Path(args.golden_rgb).read_bytes(), dtype=np.uint8).reshape(224, 224, 3).copy()
        images.append(("golden_224x224", g))
    else:
        images.append(("golden_224x224", pv.make_test_image(224, 224)))
    images.append(("rect_384x256", pv.make_test_image(384, 256)))
    images.append(("arabic_2line_640x224", make_synthetic_arabic_document(640, 224, dense=False)))
    images.append(("arabic_dense_doc_512x768", make_synthetic_arabic_document(512, 768, dense=True)))
    images.append(("arabic_table_768x448", make_synthetic_arabic_document(768, 448, dense=True)))

    configs = [
        ("q8_0_fp32_deq",            dict(mode="fp32",              fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_w8a16_cur",            dict(mode="w8a16_cur",         fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_w8a16_fp16_attn_pat",  dict(mode="w8a16_cur",         fp16_patch=True,  fp16_attn=True,  ln_f32=False)),
        ("dsp_w8a8_512_640",         dict(mode="w8a8_512_640",      fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_w8a8_1024",            dict(mode="w8a8_1024",         fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_w8a8_256",             dict(mode="w8a8_256",          fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_hybrid_m_w8a16",       dict(mode="hybrid_m_w8a16",    fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_hybrid_fc2m_w8a16",    dict(mode="hybrid_fc2m_w8a16", fp16_patch=False, fp16_attn=False, ln_f32=False)),
        ("dsp_w8a8_512_fp16_ap",     dict(mode="w8a8_512_640",      fp16_patch=True,  fp16_attn=True,  ln_f32=False)),
        ("dsp_hybrid_fc2m_fp16_ap",  dict(mode="hybrid_fc2m_w8a16", fp16_patch=True,  fp16_attn=True,  ln_f32=False)),
        ("cpu_q8_ln_f32",            dict(mode="fp32",              fp16_patch=False, fp16_attn=False, ln_f32=True)),
    ]

    per_image = {}
    for iname, rgb in images:
        t1 = time.monotonic()
        ref_emb, act_stats = run_vit_mode_torch(rgb, bf16_w, None, device, mode="fp32", collect_stats=True)
        print(f"\n=== IMAGE {iname} ({rgb.shape[1]}x{rgb.shape[0]}, N={(rgb.shape[0]//16)*(rgb.shape[1]//16)}, M={(rgb.shape[0]//32)*(rgb.shape[1]//32)}) ===", flush=True)
        print(f"  act_stats: {act_stats}", flush=True)
        img_res = {"shape_hw": [int(rgb.shape[0]), int(rgb.shape[1])], "act_stats": act_stats, "modes": {}}
        for cname, kw in configs:
            emb, _ = run_vit_mode_torch(rgb, q4v_deq, q4v_q8, device, **kw)
            m = eval_metrics(ref_emb, emb)
            img_res["modes"][cname] = m
            print(f"  {cname:26s}: cos={m['flat_cos']:.7f} min_tok={m['min_tok_cos']:.7f} "
                  f"sqnr={m['sqnr_db']:6.3f} dB max_err={m['max_abs_err']:.5f}", flush=True)
        per_image[iname] = img_res
        print(f"  ({time.monotonic()-t1:.1f}s)", flush=True)

    report = {
        "static_weight_audit": static_audit,
        "per_image": per_image,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[audit] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
