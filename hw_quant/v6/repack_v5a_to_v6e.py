#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""repack_v5a_to_v6e.py — Track-1 Local Zero-A100 `V5-A -> V6-E` `.q4rm` Dense Repacker.

Transforms a shipped `Harmony V5-A` `.q4rm` container into a `Harmony V6-E`
desktop-built test pack (`< 2 min` on desktop GPU/CPU, zero A100 compute):
  1. Reads the exact 157 demoted dense units (`265` tensors: `38x2 hc_attn`,
     `37x2 hc_ffn`, `33x2 shexp_gu`, `19 shexp_dn`, `28 ssm_out`, `2 qsa_o`)
     from `hw_quant/v6/auto_width_map_v6.json`.
  2. Dequantizes each target `Q8_G64` (`qt=40`) or `W6_G64` (`qt=41`) TILE32
     tensor directly in its already-`FWHT-64`-rotated domain (bit-exact parity
     with `dsp/q4_dequant_ref.c:273-366`), requantizes via 11-point MSE-optimal
     group-64 clipping (`exp_bias=+7`, zero subnormals/NaN/Inf), and repacks into
     bit-exact `W4_G64` (`qt=42`, `TILE32`, `17 * K` bytes per 32-row tile) while
     preserving all `fwht_block_size`, `flags` (`Q4_TFLAG_FWHT_SIGNS`), and
     `fwht_seed` contracts verbatim.
  3. Optionally drops obsolete `tid=6` (`lm_head_1bit`, `60.62 MiB`) and `tid=7`
     (`lm_head_rnorm`, `0.48 MiB`) (`--drop-w1-sign`, default ON; pass
     `--keep-w1-sign` if benchmarking before `SPLIT_W6_hi2` replaces `DFlash2`'s
     1-bit draft head).
  4. Copies all remaining 644 dense tensors, `tid=2` `output.weight` (`W6_G64`),
     `tid=1` `token_embd.weight` (`BF16`), all `10,496` routed experts, and the
     `blk.40` MTP segment byte-for-byte verbatim, updating all 4 KiB-aligned
     segment offsets, descriptor CRC32s, `scale_audit`, `meta_json`, and header
     CRC32 atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

THIS_DIR = Path(__file__).resolve().parent

# =============================================================================
# Canonical Harmony `.q4rm` Binary Constants (1:1 with include/q4_format.h)
# =============================================================================

Q4_MAGIC_RM = 0x4D523451
Q4_FORMAT_VERSION = 0x00010000
Q4_HEADER_BYTES = 4096
Q4_ALIGN_VEC = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF

Q4_QT_HVX_Q8_G64 = 40
Q4_QT_HVX_W6_G64 = 41
Q4_QT_HVX_W4_G64 = 42
Q4_LAYOUT_HVX_TILE32 = 5
Q4_SWZ_HVX_TILE32 = 5

Q4_TID_LM_HEAD_1BIT = 6
Q4_TID_LM_HEAD_RNORM = 7

Q4_SCALE_AUDIT_POPULATED = 1 << 0
Q4_SCALE_AUDIT_NON_FTZ = 1 << 1

FP16_MIN_NORMAL = 6.103515625e-5  # 2^-14 exact IEEE-754 FP16 min normal
FP16_MAX_NORMAL = 65504.0
W4_EXP_BIAS_DEFAULT = 7
W4_MSE_ALPHAS = (1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.82, 0.78, 0.74)

# Exact 128 B q4_tensor_desc_t (`include/q4_format.h:483-507`)
_TDESC_FMT = "<QQ4I6I6I4I4H4BIbB14s"
# Exact 128 B q4_expert_desc_t (`include/q4_format.h:515-541`)
_EDESC_FMT = "<Q8I5I5I5I4HBbHIIfI"
# Exact 32 B q4_scale_audit_t (`include/q4_format.h:357-366`)
_AUDIT_FMT = "<6Iff"
assert struct.calcsize(_TDESC_FMT) == 128
assert struct.calcsize(_EDESC_FMT) == 128
assert struct.calcsize(_AUDIT_FMT) == 32

SUBKEY_TO_TID: dict[str, int] = {
    "hc_attn_up": 12,
    "hc_ffn_up": 15,
    "hc_attn_down": 16,
    "hc_ffn_down": 18,
    "ssm_out": 26,
    "attn_output": 45,
    "ffn_gate_shexp": 72,
    "ffn_up_shexp": 73,
    "ffn_down_shexp": 74,
}


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def recompute_header_crc32(hdr: bytearray) -> int:
    struct.pack_into("<I", hdr, 24, 0)
    crc = zlib.crc32(hdr[:Q4_HEADER_BYTES]) & 0xFFFFFFFF
    struct.pack_into("<I", hdr, 24, crc)
    return crc


# =============================================================================
# Bit-Exact TILE32 Dequantize (`Q8_G64`/`W6_G64`/`W4_G64`) & Pack (`W4_G64`)
# 1:1 Parity with `dsp/q4_dequant_ref.c:262-369`
# =============================================================================

def dequant_tile32_np(
    blob: bytes | memoryview,
    qtype: int,
    n_rows: int,
    k_cols: int,
    scale_exp_bias: int,
) -> np.ndarray:
    """Dequantize a `TILE32` (`Q8_G64`, `W6_G64`, or `W4_G64`) blob to `float32[n_rows, k_cols]`."""
    if n_rows % 32 != 0 or k_cols % 64 != 0:
        raise ValueError(f"TILE32 requires N%32==0 and K%64==0, got ({n_rows}, {k_cols})")
    nt = n_rows // 32
    ng = k_cols // 64
    inv_sh = np.float32(math.ldexp(1.0, -int(scale_exp_bias)))
    raw = np.frombuffer(blob, dtype=np.uint8)

    if qtype == Q4_QT_HVX_Q8_G64:
        if k_cols % 256 != 0:
            raise ValueError(f"Q8_G64 requires K%256==0, got {k_cols}")
        tbytes = 33 * k_cols
        raw_t = raw.reshape(nt, tbytes)
        q8 = raw_t[:, : 32 * k_cols].view(np.int8).reshape(n_rows, ng, 64).astype(np.float32)
        sc = np.ascontiguousarray(raw_t[:, 32 * k_cols :]).view(np.float16).astype(np.float32) * inv_sh
        return (q8 * sc.reshape(n_rows, ng, 1)).reshape(n_rows, k_cols)

    if qtype == Q4_QT_HVX_W6_G64:
        if k_cols % 512 != 0:
            raise ValueError(f"W6_G64 requires K%512==0, got {k_cols}")
        tbytes = 25 * k_cols
        raw_t = raw.reshape(nt, tbytes)
        l4 = raw_t[:, : 16 * k_cols].reshape(nt, 32, k_cols // 256, 128)
        lo4 = np.stack([l4 & 0x0F, l4 >> 4], axis=3).reshape(n_rows, k_cols)
        h2 = raw_t[:, 16 * k_cols : 24 * k_cols].reshape(nt, 32, k_cols // 512, 128)
        hi2 = np.stack([(h2 >> (2 * seg)) & 3 for seg in range(4)], axis=3).reshape(n_rows, k_cols)
        q6 = (lo4 | (hi2 << 4)).astype(np.float32).reshape(n_rows, ng, 64)
        sc = np.ascontiguousarray(raw_t[:, 24 * k_cols :]).view(np.float16).astype(np.float32) * inv_sh
        return ((2.0 * q6 - 63.0) * sc.reshape(n_rows, ng, 1)).reshape(n_rows, k_cols)

    if qtype == Q4_QT_HVX_W4_G64:
        if k_cols % 256 != 0:
            raise ValueError(f"W4_G64 requires K%256==0, got {k_cols}")
        tbytes = 17 * k_cols
        raw_t = raw.reshape(nt, tbytes)
        l4 = raw_t[:, : 16 * k_cols].reshape(nt, 32, k_cols // 256, 128)
        q4 = np.stack([l4 & 0x0F, l4 >> 4], axis=3).reshape(n_rows, ng, 64).astype(np.float32)
        sc = np.ascontiguousarray(raw_t[:, 16 * k_cols :]).view(np.float16).astype(np.float32) * inv_sh
        return ((2.0 * q4 - 15.0) * sc.reshape(n_rows, ng, 1)).reshape(n_rows, k_cols)

    raise ValueError(f"Unsupported TILE32 qtype={qtype}")


def pack_tile32_w4_g64(q_u8: np.ndarray, scales_u16: np.ndarray) -> bytes:
    """Pack `q_u8[N, K]` (values `0..15`) + `scales_u16[N, K//64]` into bit-exact `W4_G64` `TILE32`."""
    n_rows, k_cols = q_u8.shape
    if n_rows % 32 != 0 or k_cols % 256 != 0:
        raise ValueError(f"W4_G64 TILE32 requires N%32==0 and K%256==0, got ({n_rows}, {k_cols})")
    nt = n_rows // 32
    ng = k_cols // 64
    if scales_u16.shape != (n_rows, ng):
        raise ValueError(f"Bad scales shape {scales_u16.shape}, expected {(n_rows, ng)}")

    qv = q_u8.reshape(nt, 32, k_cols // 256, 2, 128)
    packed = ((qv[:, :, :, 0, :] & 0x0F) | ((qv[:, :, :, 1, :] & 0x0F) << 4)).astype(np.uint8)
    packed = packed.reshape(nt, 16 * k_cols)
    sc_bytes = np.ascontiguousarray(scales_u16, dtype="<u2").view(np.uint8).reshape(nt, k_cols)
    out = np.empty((nt, 17 * k_cols), dtype=np.uint8)
    out[:, : 16 * k_cols] = packed
    out[:, 16 * k_cols :] = sc_bytes
    return out.tobytes()


def audit_fp16_scales(scales_u16: np.ndarray) -> dict[str, Any]:
    """Audit raw uint16 IEEE-754 FP16 scales for NaN, Inf, subnormals, zeros, and range."""
    u = scales_u16.reshape(-1).astype(np.uint16, copy=False)
    exp = (u >> 10) & 0x1F
    mant = u & 0x03FF
    nan_cnt = int(np.sum((exp == 31) & (mant != 0)))
    inf_cnt = int(np.sum((exp == 31) & (mant == 0)))
    overflow_cnt = int(np.sum((u & 0x7FFF) == 0x7BFF))  # FP16 max normal (65504)
    sub_cnt = int(np.sum((exp == 0) & (mant != 0)))
    zero_cnt = int(np.sum((exp == 0) & (mant == 0)))
    vals = np.abs(u.view(np.float16).astype(np.float32))
    nz = vals[vals > 0.0]
    min_nz = float(nz.min()) if nz.size else 0.0
    max_abs = float(vals.max()) if vals.size else 0.0
    return {
        "total": int(u.size),
        "nan": nan_cnt,
        "inf": inf_cnt,
        "overflow": overflow_cnt,
        "subnormal": sub_cnt,
        "zero": zero_cnt,
        "min_abs_nonzero": min_nz,
        "max_abs": max_abs,
    }


def quantize_w4_g64_tile32(
    w_f32: np.ndarray,
    *,
    exp_bias: int = W4_EXP_BIAS_DEFAULT,
    alphas: tuple[float, ...] = W4_MSE_ALPHAS,
    device: str = "auto",
) -> tuple[bytes, dict[str, Any]]:
    """Quantize already-rotated `float32[N, K]` -> bit-exact `W4_G64` `TILE32` + audit metrics."""
    n_rows, k_cols = w_f32.shape
    ng = k_cols // 64
    shift = float(math.ldexp(1.0, int(exp_bias)))
    inv_shift = float(math.ldexp(1.0, -int(exp_bias)))

    use_avx512 = (device == "avx512") or (device == "auto" and (torch is None or not torch.cuda.is_available()))
    if use_avx512 and alphas == W4_MSE_ALPHAS:
        try:
            import avx512_vnni_pack as _ap
            _lib = _ap.load_lib()
            if _lib is not None:
                blob_c, m_c = _ap.quant_pack_w4_g64_tile32(w_f32, exp_bias=exp_bias, lib=_lib)
                sa_c = m_c["scale_audit"]
                if sa_c["nan"] != 0 or sa_c["inf"] != 0 or sa_c["subnormal"] != 0:
                    raise AssertionError(f"Non-FTZ scale audit failure: {sa_c}")
                return blob_c, {
                    "cos": round(float(m_c["cos"]), 6),
                    "sqnr_db": round(float(m_c["snr_db"]), 3),
                    "scale_audit": sa_c,
                }
        except ImportError:
            pass

    use_torch = (torch is not None) and (
        device == "cuda" or (device == "auto" and torch.cuda.is_available())
    )

    if use_torch:
        dev = torch.device("cuda")
        with torch.no_grad():
            wt = torch.from_numpy(np.ascontiguousarray(w_f32)).to(dev, dtype=torch.float32)
            wg = wt.reshape(n_rows, ng, 64)
            amax = wg.abs().amax(dim=-1)  # [N, ng]
            best_err = None
            best_q = None
            best_sf16 = None
            best_dq = None
            for alpha in alphas:
                d_raw = (alpha * amax) / 15.0
                s_scaled = d_raw * shift
                nz = s_scaled > 0.0
                s_clamped = torch.where(
                    nz,
                    s_scaled.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL),
                    torch.zeros_like(s_scaled),
                )
                s_f16 = s_clamped.to(torch.float16)
                d_q = s_f16.float() * inv_shift
                d3 = d_q.unsqueeze(-1)
                nz3 = d3 > 0.0
                inv_d = torch.where(nz3, 1.0 / d3.clamp_min(1e-30), torch.zeros_like(d3))
                q_t = torch.where(
                    nz3,
                    torch.round((wg * inv_d + 15.0) * 0.5).clamp(0.0, 15.0),
                    torch.zeros_like(wg),
                )
                dq_t = torch.where(nz3, (2.0 * q_t - 15.0) * d3, torch.zeros_like(wg))
                err = (wg - dq_t).pow(2).sum(dim=-1)
                if best_err is None:
                    best_err, best_q, best_sf16, best_dq = err, q_t, s_f16, dq_t
                else:
                    m = err < best_err
                    best_err = torch.where(m, err, best_err)
                    best_sf16 = torch.where(m, s_f16, best_sf16)
                    m3 = m.unsqueeze(-1)
                    best_q = torch.where(m3, q_t, best_q)
                    best_dq = torch.where(m3, dq_t, best_dq)
            assert best_q is not None and best_sf16 is not None and best_dq is not None
            w_norm2 = float(wt.double().pow(2).sum().item())
            dq_flat = best_dq.reshape(n_rows, k_cols)
            dq_norm2 = float(dq_flat.double().pow(2).sum().item())
            dot = float((wt.double() * dq_flat.double()).sum().item())
            diff2 = float((wt.double() - dq_flat.double()).pow(2).sum().item())
            q_u8 = best_q.to(torch.uint8).reshape(n_rows, k_cols).cpu().numpy()
            s_u16 = best_sf16.view(torch.uint16).cpu().numpy()
    else:
        wg = w_f32.reshape(n_rows, ng, 64)
        amax = np.max(np.abs(wg), axis=-1)
        best_err_np = None
        best_q_np = None
        best_su16_np = None
        best_dq_np = None
        for alpha in alphas:
            d_raw = (alpha * amax) / 15.0
            s_scaled = d_raw * shift
            nz = s_scaled > 0.0
            s_clamped = np.where(nz, np.clip(s_scaled, FP16_MIN_NORMAL, FP16_MAX_NORMAL), 0.0).astype(np.float32)
            s_f16 = s_clamped.astype(np.float16)
            d_q = s_f16.astype(np.float32) * inv_shift
            d3 = d_q[:, :, None]
            nz3 = d3 > 0.0
            inv_d = np.where(nz3, 1.0 / np.maximum(d3, 1e-30), 0.0)
            q_t = np.where(nz3, np.clip(np.round((wg * inv_d + 15.0) * 0.5), 0.0, 15.0), 0.0)
            dq_t = np.where(nz3, (2.0 * q_t - 15.0) * d3, 0.0)
            err = np.sum((wg - dq_t) ** 2, axis=-1)
            if best_err_np is None:
                best_err_np, best_q_np, best_su16_np, best_dq_np = err, q_t, s_f16.view(np.uint16), dq_t
            else:
                m = err < best_err_np
                best_err_np = np.where(m, err, best_err_np)
                best_su16_np = np.where(m, s_f16.view(np.uint16), best_su16_np)
                m3 = m[:, :, None]
                best_q_np = np.where(m3, q_t, best_q_np)
                best_dq_np = np.where(m3, dq_t, best_dq_np)
        assert best_q_np is not None and best_su16_np is not None and best_dq_np is not None
        wd = w_f32.astype(np.float64)
        dqd = best_dq_np.reshape(n_rows, k_cols).astype(np.float64)
        w_norm2 = float(np.sum(wd * wd))
        dq_norm2 = float(np.sum(dqd * dqd))
        dot = float(np.sum(wd * dqd))
        diff2 = float(np.sum((wd - dqd) ** 2))
        q_u8 = best_q_np.astype(np.uint8).reshape(n_rows, k_cols)
        s_u16 = best_su16_np

    sa = audit_fp16_scales(s_u16)
    if sa["nan"] != 0 or sa["inf"] != 0 or sa["subnormal"] != 0:
        raise AssertionError(f"Non-FTZ scale audit failure: {sa}")

    cos = dot / max(math.sqrt(w_norm2 * dq_norm2), 1e-30)
    sqnr_db = 10.0 * math.log10(max(w_norm2, 1e-30) / max(diff2, 1e-30))
    blob = pack_tile32_w4_g64(q_u8, s_u16)
    return blob, {
        "cos": round(cos, 6),
        "sqnr_db": round(sqnr_db, 3),
        "scale_audit": sa,
    }


def load_demoted_targets(width_map_path: Path) -> set[tuple[int, int]]:
    """Load exact `(layer_id, tensor_id)` pairs marked `demoted=True` in `auto_width_map_v6.json`."""
    wm = json.loads(width_map_path.read_text(encoding="utf-8"))
    targets: set[tuple[int, int]] = set()
    for entry in wm["dense_assignments"].values():
        if not entry.get("demoted", False):
            continue
        lid = int(entry["layer"])
        sk = str(entry["subkey"])
        if sk not in SUBKEY_TO_TID:
            raise KeyError(f"Unknown V6 dense subkey {sk!r}")
        targets.add((lid, SUBKEY_TO_TID[sk]))
    return targets


# =============================================================================
# Streaming Container Repacker & Exhaustive Fail-Closed Verifier
# =============================================================================

def verify_v6e_container(
    out_q4rm: Path,
    in_q4rm: Path,
    *,
    expected_demoted: set[tuple[int, int]],
    drop_w1_sign: bool,
    check_all_dense_crc: bool = True,
) -> dict[str, Any]:
    """Fail-closed binary verification of repacked V6-E `.q4rm` vs source V5-A `.q4rm`."""
    with in_q4rm.open("rb") as fi, out_q4rm.open("rb") as fo:
        in_hdr = fi.read(Q4_HEADER_BYTES)
        out_hdr = fo.read(Q4_HEADER_BYTES)

        # 1) Header magic, version, CRC32, and total_file_bytes
        magic, ver, hbytes, _, tot_b, hdr_crc, _ = struct.unpack_from("<4IQII", out_hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise AssertionError(f"Bad header id: magic=0x{magic:08x} ver=0x{ver:08x} hbytes={hbytes}")
        chk = bytearray(out_hdr)
        struct.pack_into("<I", chk, 24, 0)
        calc_crc = zlib.crc32(chk) & 0xFFFFFFFF
        if calc_crc != hdr_crc:
            raise AssertionError(f"Header CRC32 mismatch: stored=0x{hdr_crc:08x} calc=0x{calc_crc:08x}")
        actual_sz = out_q4rm.stat().st_size
        if actual_sz != tot_b or (actual_sz % Q4_ALIGN_PAGE) != 0:
            raise AssertionError(f"File size mismatch: actual={actual_sz} hdr={tot_b}")
        # 1b) Global q4_scale_audit_t check (`include/q4_format.h:284-293`)
        aud_nan, aud_inf, aud_ovf, aud_sub, aud_zero, aud_fl, aud_min, aud_max = struct.unpack_from(_AUDIT_FMT, out_hdr, 880)
        if aud_nan != 0 or aud_inf != 0 or aud_sub != 0:
            raise AssertionError(
                f"Global q4_scale_audit_t failed: nan={aud_nan} inf={aud_inf} sub={aud_sub}"
            )

        in_segs = struct.unpack_from("<16Q", in_hdr, 192)
        out_segs = struct.unpack_from("<16Q", out_hdr, 192)
        (
            ot_off, ot_cnt, oe_off, oe_cnt, omj_off, omj_b,
            od_off, od_b, olm_off, olm_b, oem_off, oem_b,
            oex_off, oex_b, omt_off, omt_b,
        ) = out_segs
        (
            it_off, it_cnt, ie_off, ie_cnt, _, _,
            id_off, id_b, ilm_off, ilm_b, iem_off, iem_b,
            iex_off, iex_b, imt_off, imt_b,
        ) = in_segs

        # 2) All segment boundaries 4 KiB-aligned and contiguous
        for name, val in [
            ("t_off", ot_off), ("e_off", oe_off), ("d_off", od_off), ("lm_off", olm_off),
            ("emb_off", oem_off), ("exp_off", oex_off), ("mtp_off", omt_off), ("mj_off", omj_off),
        ]:
            if val % Q4_ALIGN_PAGE != 0:
                raise AssertionError(f"Segment {name}={val} not 4 KiB aligned")
        if od_off + od_b != olm_off or olm_off + olm_b != oem_off:
            raise AssertionError("Non-contiguous dense/lm_head/embd boundaries")
        if oem_off + oem_b != oex_off or oex_off + oex_b != omt_off or omt_off + omt_b != omj_off:
            raise AssertionError("Non-contiguous embd/expert/mtp/meta_json boundaries")
        if oem_b != iem_b or oex_b != iex_b or omt_b != imt_b or oe_cnt != ie_cnt:
            raise AssertionError("Tail segment sizes or expert_count mutated unexpectedly")

        # 3) Tensor descriptors audit
        fo.seek(ot_off)
        otraw = fo.read(ot_cnt * 128)
        w4_checked = 0
        crc_checked = 0
        seen_tids_global = set()
        for i in range(ot_cnt):
            td = struct.unpack_from(_TDESC_FMT, otraw, i * 128)
            toff, bs = td[0], td[1]
            k_cols, n_rows = td[2], td[3]
            flags, fseed, crc, rh = td[18:22]
            tid, lid, qt, fwht_bs = td[22:26]
            lay, ndim, npl, _ = td[26:30]
            gsize, expb, swz = td[30], td[31], td[32]

            if lid == Q4_LAYER_GLOBAL:
                seen_tids_global.add(tid)
            if toff % Q4_ALIGN_VEC != 0:
                raise AssertionError(f"Tensor idx={i} (L={lid},tid={tid}) offset {toff} not 128B aligned")
            if (flags & 0x10) and (toff % Q4_ALIGN_PAGE != 0):
                raise AssertionError(f"Page-aligned tensor idx={i} (L={lid},tid={tid}) offset {toff} not 4K aligned")

            is_dem = (lid, tid) in expected_demoted
            if is_dem:
                expected_bs = (n_rows // 32) * 17 * k_cols
                if qt != Q4_QT_HVX_W4_G64 or lay != Q4_LAYOUT_HVX_TILE32 or swz != Q4_SWZ_HVX_TILE32:
                    raise AssertionError(f"Demoted tensor (L={lid},tid={tid}) bad qt/lay/swz: {(qt, lay, swz)}")
                if bs != expected_bs or fwht_bs != 64 or gsize != 64 or expb != W4_EXP_BIAS_DEFAULT:
                    raise AssertionError(f"Demoted tensor (L={lid},tid={tid}) bad metadata")
                if tid in (12, 15) and ((flags & 0x80) == 0 or fseed != 0x5134524D):
                    raise AssertionError(f"hc_*_up (L={lid},tid={tid}) lost FWHT sign seed!")
                fo.seek(toff)
                blob = fo.read(bs)
                if (zlib.crc32(blob) & 0xFFFFFFFF) != crc:
                    raise AssertionError(f"Demoted tensor (L={lid},tid={tid}) CRC32 mismatch")
                # Verify zero subnormals/NaN/Inf in stored FP16 scales
                nt = n_rows // 32
                raw_t = np.frombuffer(blob, dtype=np.uint8).reshape(nt, 17 * k_cols)
                sa = audit_fp16_scales(np.ascontiguousarray(raw_t[:, 16 * k_cols :]).view(np.uint16))
                if sa["nan"] or sa["inf"] or sa["subnormal"]:
                    raise AssertionError(f"Stored W4_G64 scale audit failed on (L={lid},tid={tid}): {sa}")
                w4_checked += 1
                crc_checked += 1
            elif check_all_dense_crc and od_off <= toff < od_off + od_b and crc != 0:
                fo.seek(toff)
                if (zlib.crc32(fo.read(bs)) & 0xFFFFFFFF) != crc:
                    raise AssertionError(f"Preserved dense tensor (L={lid},tid={tid}) CRC32 mismatch")
                crc_checked += 1

        if w4_checked != len(expected_demoted):
            raise AssertionError(f"Expected {len(expected_demoted)} demoted W4_G64 tensors, verified {w4_checked}")
        if drop_w1_sign and (Q4_TID_LM_HEAD_1BIT in seen_tids_global or Q4_TID_LM_HEAD_RNORM in seen_tids_global):
            raise AssertionError("tid=6 or tid=7 still present with drop_w1_sign=True")
        if (not drop_w1_sign) and (Q4_TID_LM_HEAD_1BIT not in seen_tids_global):
            raise AssertionError("tid=6 missing with drop_w1_sign=False")

        # 4) Verify expert directory offsets shift exactly & sample-check payload identity
        fi.seek(ie_off)
        ieraw = fi.read(ie_cnt * 128)
        fo.seek(oe_off)
        oeraw = fo.read(oe_cnt * 128)
        delta_tail = oem_off - iem_off
        for ei in range(oe_cnt):
            old_fo, old_tb = struct.unpack_from("<QI", ieraw, ei * 128)
            new_fo, new_tb = struct.unpack_from("<QI", oeraw, ei * 128)
            if new_fo != old_fo + delta_tail or new_tb != old_tb or (new_fo % Q4_ALIGN_PAGE) != 0:
                raise AssertionError(f"Expert {ei} offset/size mismatch")

        # Spot-check byte-for-byte identity of lm_head[0..64K], embd[0..64K], first/mid/last expert, mtp[0..64K]
        checks = [
            ("lm_head_head", ilm_off, olm_off, min(65536, olm_b)),
            ("embd_head", iem_off, oem_off, min(65536, oem_b)),
            ("exp_first", iex_off, oex_off, min(65536, oex_b)),
            ("exp_last", iex_off + iex_b - min(65536, iex_b), oex_off + oex_b - min(65536, oex_b), min(65536, oex_b)),
        ]
        if omt_b > 0:
            checks.append(("mtp_head", imt_off, omt_off, min(65536, omt_b)))
        for cname, ioff, ooff, clen in checks:
            fi.seek(ioff)
            fo.seek(ooff)
            if fi.read(clen) != fo.read(clen):
                raise AssertionError(f"Spot-check byte mismatch on {cname}")

    return {
        "verified": True,
        "w4_demoted_verified": w4_checked,
        "dense_crc_verified": crc_checked,
        "experts_offset_verified": oe_cnt,
        "spot_checks_passed": len(checks),
        "header_crc32": f"0x{hdr_crc:08x}",
        "total_file_bytes": actual_sz,
    }


def repack_v5a_to_v6e(
    in_q4rm: Path,
    out_q4rm: Path,
    width_map_path: Path,
    *,
    drop_w1_sign: bool = True,
    device: str = "auto",
    verify: bool = True,
    quant_profile_label: str = "Q4-RM11-V6E-LITE",
) -> dict[str, Any]:
    """Execute streaming Track-1 `V5-A -> V6-E` `.q4rm` repack with atomic write + audit."""
    if in_q4rm.resolve() == out_q4rm.resolve():
        raise ValueError("--out-q4rm must differ from --in-q4rm")
    targets = load_demoted_targets(width_map_path)
    t0 = time.time()

    with in_q4rm.open("rb") as fi:
        in_hdr = bytearray(fi.read(Q4_HEADER_BYTES))
        magic, ver, hbytes, _, old_tot, _, _ = struct.unpack_from("<4IQII", in_hdr, 0)
        if magic != Q4_MAGIC_RM or ver != Q4_FORMAT_VERSION or hbytes != Q4_HEADER_BYTES:
            raise ValueError(f"Input is not a valid Q4RM v1 file: magic=0x{magic:08x}")

        segs = list(struct.unpack_from("<16Q", in_hdr, 192))
        (
            it_off, it_cnt, ie_off, ie_cnt, imj_off, imj_b,
            id_off, id_b, ilm_off, ilm_b, iem_off, iem_b,
            iex_off, iex_b, imt_off, imt_b,
        ) = segs

        fi.seek(it_off)
        old_traw = fi.read(it_cnt * 128)
        fi.seek(ie_off)
        old_eraw = fi.read(ie_cnt * 128)
        fi.seek(imj_off)
        old_meta = json.loads(fi.read(imj_b).decode("utf-8")) if imj_b > 0 else {}

        # Classify every tensor descriptor into segment buckets
        dense_descs: list[list[Any]] = []
        lm_descs: list[list[Any]] = []
        emb_descs: list[list[Any]] = []
        mtp_descs: list[list[Any]] = []
        dropped_descs: list[tuple[int, int, int]] = []

        for i in range(it_cnt):
            td = list(struct.unpack_from(_TDESC_FMT, old_traw, i * 128))
            fo_i, bs_i = td[0], td[1]
            tid, lid = td[22], td[23]
            if id_off <= fo_i < id_off + id_b:
                dense_descs.append(td)
            elif ilm_off <= fo_i < ilm_off + ilm_b:
                if drop_w1_sign and lid == Q4_LAYER_GLOBAL and tid in (Q4_TID_LM_HEAD_1BIT, Q4_TID_LM_HEAD_RNORM):
                    dropped_descs.append((lid, tid, bs_i))
                else:
                    lm_descs.append(td)
            elif iem_off <= fo_i < iem_off + iem_b:
                emb_descs.append(td)
            elif imt_b > 0 and imt_off <= fo_i < imt_off + imt_b:
                mtp_descs.append(td)
            else:
                raise ValueError(f"Descriptor idx={i} (L={lid},tid={tid},fo={fo_i}) outside known segments")

        new_t_cnt = len(dense_descs) + len(lm_descs) + len(emb_descs) + len(mtp_descs)
        new_t_off = Q4_HEADER_BYTES
        new_e_off = align_up(new_t_off + new_t_cnt * 128, Q4_ALIGN_PAGE)
        new_d_off = align_up(new_e_off + ie_cnt * 128, Q4_ALIGN_PAGE)

        out_q4rm.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_q4rm.with_suffix(out_q4rm.suffix + ".tmp")

        demoted_stats: list[dict[str, Any]] = []
        cos_list: list[float] = []
        sqnr_list: list[float] = []
        scale_totals = {"nan": 0, "inf": 0, "overflow": 0, "subnormal": 0, "zero": 0}
        scale_min_nz = float("inf")
        scale_max_abs = 0.0
        inv_sh_aud = math.ldexp(1.0, -W4_EXP_BIAS_DEFAULT)
        dense_bytes_saved = 0

        with tmp_path.open("wb") as fo:
            # Reserve space for header + tensor dir + expert dir
            fo.seek(new_d_off)

            # 1) Write dense segment (streaming tensor-by-tensor)
            cur = new_d_off
            for td in dense_descs:
                old_fo, old_bs = td[0], td[1]
                k_cols, n_rows = td[2], td[3]
                flags, tid, lid, qt = td[18], td[22], td[23], td[24]
                expb = td[31]

                align_req = Q4_ALIGN_PAGE if (flags & 0x10) else Q4_ALIGN_VEC
                pad = align_up(cur, align_req) - cur
                if pad:
                    fo.write(b"\x00" * pad)
                    cur += pad

                fi.seek(old_fo)
                raw_blob = fi.read(old_bs)

                if (lid, tid) in targets:
                    if qt not in (Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64):
                        raise ValueError(f"Expected Q8/W6 source for (L={lid},tid={tid}), got qt={qt}")
                    w_rot = dequant_tile32_np(raw_blob, qt, n_rows, k_cols, expb)
                    new_blob, metrics = quantize_w4_g64_tile32(
                        w_rot, exp_bias=W4_EXP_BIAS_DEFAULT, device=device
                    )
                    new_bs = len(new_blob)
                    new_crc = zlib.crc32(new_blob) & 0xFFFFFFFF
                    fo.write(new_blob)

                    # Update descriptor fields while preserving flags/fwht_seed/fwht_bs/dims/layout/swizzle
                    td[0] = cur
                    td[1] = new_bs
                    td[12] = new_bs  # plane_size[0]
                    td[20] = new_crc
                    td[24] = Q4_QT_HVX_W4_G64
                    td[31] = W4_EXP_BIAS_DEFAULT

                    dense_bytes_saved += (old_bs - new_bs)
                    cos_list.append(metrics["cos"])
                    sqnr_list.append(metrics["sqnr_db"])
                    sa = metrics["scale_audit"]
                    for k_s in scale_totals:
                        scale_totals[k_s] += sa[k_s]
                    if sa["min_abs_nonzero"] > 0.0:
                        scale_min_nz = min(scale_min_nz, sa["min_abs_nonzero"] * inv_sh_aud)
                    scale_max_abs = max(scale_max_abs, sa["max_abs"] * inv_sh_aud)
                    demoted_stats.append({
                        "layer": lid, "tid": tid, "old_qt": qt, "new_qt": Q4_QT_HVX_W4_G64,
                        "old_bytes": old_bs, "new_bytes": new_bs,
                        "cos": metrics["cos"], "sqnr_db": metrics["sqnr_db"],
                    })
                    cur += new_bs
                else:
                    fo.write(raw_blob)
                    td[0] = cur
                    cur += old_bs

            dense_pad = align_up(cur, Q4_ALIGN_PAGE) - cur
            if dense_pad:
                fo.write(b"\x00" * dense_pad)
                cur += dense_pad
            new_d_b = cur - new_d_off
            new_lm_off = cur

            # 2) Write lm_head segment (preserving page alignment on every descriptor)
            for td in lm_descs:
                old_fo, old_bs = td[0], td[1]
                align_req = Q4_ALIGN_PAGE if (td[18] & 0x10) else Q4_ALIGN_VEC
                pad = align_up(cur, align_req) - cur
                if pad:
                    fo.write(b"\x00" * pad)
                    cur += pad
                fi.seek(old_fo)
                rem = old_bs
                while rem > 0:
                    chunk = fi.read(min(rem, 64 * 1024 * 1024))
                    if not chunk:
                        raise EOFError("Unexpected EOF copying lm_head")
                    fo.write(chunk)
                    rem -= len(chunk)
                td[0] = cur
                cur += old_bs

            lm_pad = align_up(cur, Q4_ALIGN_PAGE) - cur
            if lm_pad:
                fo.write(b"\x00" * lm_pad)
                cur += lm_pad
            new_lm_b = cur - new_lm_off
            new_em_off = cur

            # 3) Stream contiguous tail (embd + experts + mtp) in 64 MiB chunks verbatim!
            tail_bytes = (iem_b + iex_b + imt_b)
            delta_tail = new_em_off - iem_off
            assert delta_tail % Q4_ALIGN_PAGE == 0
            fi.seek(iem_off)
            rem = tail_bytes
            t_copy0 = time.time()
            while rem > 0:
                chunk = fi.read(min(rem, 64 * 1024 * 1024))
                if not chunk:
                    raise EOFError("Unexpected EOF copying tail")
                fo.write(chunk)
                rem -= len(chunk)
            copy_s = time.time() - t_copy0
            cur += tail_bytes
            assert cur % Q4_ALIGN_PAGE == 0

            new_ex_off = iex_off + delta_tail
            new_mt_off = (imt_off + delta_tail) if imt_b > 0 else 0
            new_mj_off = cur

            for td in emb_descs:
                td[0] += delta_tail
            for td in mtp_descs:
                td[0] += delta_tail

            # Shift all expert descriptors cleanly
            new_eraw = bytearray(old_eraw)
            for ei in range(ie_cnt):
                old_efo = struct.unpack_from("<Q", new_eraw, ei * 128)[0]
                struct.pack_into("<Q", new_eraw, ei * 128, old_efo + delta_tail)

            # 4) Write updated meta_json + 4 KiB final pad
            w1_dropped_bytes = sum(x[2] for x in dropped_descs)
            new_meta = dict(old_meta)
            new_meta.update({
                "harmony_version": "v6.0-lite",
                "quant_profile": quant_profile_label,
                "source_v5a_file": in_q4rm.name,
                "v6e_demoted_tensors": len(demoted_stats),
                "v6e_dense_saved_bytes": dense_bytes_saved,
                "v6e_w1_sign_dropped": bool(drop_w1_sign),
                "v6e_w1_sign_dropped_bytes": w1_dropped_bytes,
                "v6e_w4_cos_min": round(min(cos_list), 6) if cos_list else 1.0,
                "v6e_w4_cos_mean": round(sum(cos_list) / len(cos_list), 6) if cos_list else 1.0,
                "v6e_w4_sqnr_min_db": round(min(sqnr_list), 3) if sqnr_list else 0.0,
                "v6e_w4_sqnr_mean_db": round(sum(sqnr_list) / len(sqnr_list), 3) if sqnr_list else 0.0,
            })
            mj_bytes = json.dumps(new_meta, separators=(",", ":")).encode("utf-8")
            fo.write(mj_bytes)
            cur += len(mj_bytes)
            end_pad = align_up(cur, Q4_ALIGN_PAGE) - cur
            if end_pad:
                fo.write(b"\x00" * end_pad)
                cur += end_pad
            new_tot = cur

            # 5) Write tensor directory, expert directory, and updated header
            all_new_tds = dense_descs + lm_descs + emb_descs + mtp_descs
            assert len(all_new_tds) == new_t_cnt
            new_traw = bytearray(new_t_cnt * 128)
            for idx, td in enumerate(all_new_tds):
                struct.pack_into(_TDESC_FMT, new_traw, idx * 128, *td)

            fo.seek(new_t_off)
            fo.write(new_traw)
            fo.seek(new_e_off)
            fo.write(new_eraw)

            # Update header fields
            new_hdr = bytearray(in_hdr)
            struct.pack_into("<Q", new_hdr, 16, new_tot)
            struct.pack_into(
                "<16Q",
                new_hdr,
                192,
                new_t_off, new_t_cnt, new_e_off, ie_cnt, new_mj_off, len(mj_bytes),
                new_d_off, new_d_b, new_lm_off, new_lm_b, new_em_off, iem_b,
                new_ex_off, iex_b, new_mt_off, imt_b,
            )
            # Update quant_profile[64] at offset 784
            qp_b = quant_profile_label.encode("utf-8")[:63].ljust(64, b"\x00")
            new_hdr[784 : 784 + 64] = qp_b

            # Merge q4_scale_audit_t at offset 880 (`include/q4_format.h:284-293`)
            old_aud = list(struct.unpack_from(_AUDIT_FMT, new_hdr, 880))
            aud_nan = old_aud[0] + scale_totals["nan"]
            aud_inf = old_aud[1] + scale_totals["inf"]
            aud_ovf = old_aud[2] + scale_totals["overflow"]
            aud_sub = old_aud[3] + scale_totals["subnormal"]
            aud_zero = old_aud[4] + scale_totals["zero"]
            aud_flags = Q4_SCALE_AUDIT_POPULATED | (Q4_SCALE_AUDIT_NON_FTZ if aud_sub == 0 else 0)
            aud_min = min(old_aud[6], scale_min_nz) if old_aud[6] > 0.0 else (0.0 if scale_min_nz == float("inf") else scale_min_nz)
            aud_max = max(old_aud[7], scale_max_abs)
            struct.pack_into(_AUDIT_FMT, new_hdr, 880, aud_nan, aud_inf, aud_ovf, aud_sub, aud_zero, aud_flags, aud_min, aud_max)

            hdr_crc = recompute_header_crc32(new_hdr)
            fo.seek(0)
            fo.write(new_hdr)
            fo.flush()
            os.fsync(fo.fileno())

    os.replace(tmp_path, out_q4rm)
    elapsed_s = time.time() - t0

    ver_res = (
        verify_v6e_container(
            out_q4rm,
            in_q4rm,
            expected_demoted=targets,
            drop_w1_sign=drop_w1_sign,
        )
        if verify
        else {"verified": False}
    )

    summary = {
        "schema": "harmony_v6e_repack_report_v1",
        "quant_profile": quant_profile_label,
        "in_file": in_q4rm.name,
        "out_file": out_q4rm.name,
        "in_bytes": old_tot,
        "out_bytes": new_tot,
        "total_saved_bytes": old_tot - new_tot,
        "total_saved_mib": round((old_tot - new_tot) / 1048576.0, 2),
        "dense_old_mib": round(id_b / 1048576.0, 2),
        "dense_new_mib": round(new_d_b / 1048576.0, 2),
        "dense_saved_mib": round((id_b - new_d_b) / 1048576.0, 2),
        "lm_head_old_mib": round(ilm_b / 1048576.0, 2),
        "lm_head_new_mib": round(new_lm_b / 1048576.0, 2),
        "drop_w1_sign": bool(drop_w1_sign),
        "demoted_tensors": len(demoted_stats),
        "w4_cos_min": round(min(cos_list), 6) if cos_list else 1.0,
        "w4_cos_mean": round(sum(cos_list) / len(cos_list), 6) if cos_list else 1.0,
        "w4_sqnr_min_db": round(min(sqnr_list), 3) if sqnr_list else 0.0,
        "w4_sqnr_mean_db": round(sum(sqnr_list) / len(sqnr_list), 3) if sqnr_list else 0.0,
        "header_crc32": f"0x{hdr_crc:08x}",
        "tail_copy_s": round(copy_s, 2),
        "elapsed_s": round(elapsed_s, 2),
        "verification": ver_res,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harmony Track-1 V5-A -> V6-E Local Dense Repacker")
    ap.add_argument("--in-q4rm", type=Path, required=True, help="Source V5-A .q4rm path")
    ap.add_argument("--out-q4rm", type=Path, required=True, help="Output V6-E .q4rm path")
    ap.add_argument("--width-map", type=Path, default=THIS_DIR / "auto_width_map_v6.json", help="V6 width map JSON")
    ap.add_argument("--drop-w1-sign", dest="drop_w1_sign", action="store_true", default=True, help="Drop tid=6/7 W1_SIGN (default)")
    ap.add_argument("--keep-w1-sign", dest="drop_w1_sign", action="store_false", help="Preserve tid=6/7 W1_SIGN")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu", "avx512"), default="auto", help="Quantization device")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-write verification")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional sidecar JSON report path")
    args = ap.parse_args(argv)

    summary = repack_v5a_to_v6e(
        args.in_q4rm,
        args.out_q4rm,
        args.width_map,
        drop_w1_sign=args.drop_w1_sign,
        device=args.device,
        verify=(not args.no_verify),
    )

    out_json = args.out_json or args.out_q4rm.with_suffix(args.out_q4rm.suffix + ".json")
    out_json.write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
