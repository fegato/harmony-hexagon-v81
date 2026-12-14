#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# Upstream attributions:
#   - Swift-Qwen4-35B-A3B (`ukisai/Swift-Qwen4-35B-A3B`, Apache-2.0)
#   - FITQ v1.0.4 (`Morrowmake/fitq` & `radbrad86/fitq`, Apache-2.0 / CC-BY-4.0)
#   - Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`, Apache-2.0)
"""
hw_quant/v5/build_swift_v5a_overlay.py
======================================

Exact Trunk-Parity `Swift-Qwen4-35B-A3B` Dense Attention Overlay Builder &
Fail-Closed `q4_dense_overlay_apply_slabs` Verifier for **Harmony V5-A**.

Why this exists (Audit Finding for V5-A `stock_rot512_locked`):
  - A Harmony V5-A trunk (`Qwen4-35B-A3B-Harmony-V5A_fitq_10g_ac.q4rm`) mixes
    THREE dense formats across its 130 attention matrices:
      * 75x `HVX_FITQ_T4` (`fmt_id=63`, `layout_mode=7`, raw `"FTQ1"` blobs):
        `30x in_proj_qkv`, `30x in_proj_z`, `10x self_attn.q_proj`, and
        `5x self_attn.o_proj` (`L3, L27, L31, L35, L39`).
      * 11x `W6_G64` (`fmt_id=41`, `TILE32`, `6,553,600 B`):
        `linear_attn.out_proj` on `V2_SSM_OUT_W6_LAYERS`.
      * 44x `Q8_G64` (`fmt_id=40`, `TILE32`):
        `10x k_proj`, `10x v_proj`, `5x` protected `o_proj` (`L7,L11,L15,L19,L23`),
        and `19x` remaining `linear_attn.out_proj`.
  - On-device runtime `q4_dense_overlay_apply_slabs` (`src/fastrpc_bridge.c`)
    overlays in-place at `+0 B` RAM and enforces strict fail-closed exact parity
    (`td->qtype == e->fmt_id && td->byte_size == e->nbytes`, plus layout/swizzle/
    FWHT/flags/FTQ1/SHA-256 checks).
  - This tool inspects the actual built `--target-q4rm` tensor directory and
    encodes every single one of the 130 Swift attention matrices (from HF
    safetensors, multi-shard GGUF, OR a native Swift `.fitq`/`.npz` archive) to
    match its exact target trunk slot (`HVX_FITQ_T4` via native `fitq-ac` CUDA
    `pmsplit` kernel in ~20s on A100, `W6_G64`, `Q8_G64`, or `BF16`), runs the
    Rule #1 diff + GDN V-head orientation audit, and runs a complete fail-closed
    `q4_dense_overlay_apply_slabs` verification pass guaranteeing `vrc = 0`!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
REPO_ROOT = HW_QUANT_DIR.parent
TOOLS_DIR = REPO_ROOT / "tools"
V4_DIR = HW_QUANT_DIR / "v4"
for _p in (str(TOOLS_DIR), str(V4_DIR), str(HW_QUANT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pack_swift_attn_overlay as swift_io  # noqa: E402

# Exact bitmask from src/fastrpc_bridge.c:2190-2192
Q4_QMODE_MASK = 0x3F
Q4_TFLAG_TRANSPOSED_KN = 1 << 8
Q4_TFLAG_NORM_PLUS_ONE = 1 << 9
Q4_TFLAG_FWHT_RUDIN_SHAPIRO = 1 << 10
OVERLAY_FLAGS_MMASK = (
    Q4_QMODE_MASK
    | swift_io.Q4_TFLAG_FWHT_SIGNS
    | Q4_TFLAG_TRANSPOSED_KN
    | Q4_TFLAG_NORM_PLUS_ONE
    | Q4_TFLAG_FWHT_RUDIN_SHAPIRO
)
Q4_FWHT_SEED_CANONICAL = 0x5134524D  # "Q4RM"
Q4_LAYOUT_ROW_MAJOR_C = 3            # include/q4_format.h Q4_LAYOUT_ROW_MAJOR = 3
FP16_MIN_NORMAL = 6.103515625e-5
FP16_MAX_NORMAL = 65504.0


# =============================================================================
# 1. Target `.q4rm` Slot Inspector (Exact Descriptor + FTQ1 Header Spec)
# =============================================================================

def read_target_q4rm_attn_specs(q4rm_path: Path) -> Tuple[swift_io.HarmonyQ4RMReader, Dict[Tuple[int, int], Dict[str, Any]]]:
    """Read full tensor descriptors (+ FTQ1 rotation/sign flags for qt=63 slots) from `--target-q4rm`."""
    reader = swift_io.HarmonyQ4RMReader(q4rm_path)
    specs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    with open(q4rm_path, "rb") as f:
        hdr = f.read(4096)
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt = int(segs[0]), int(segs[1])
        dense_lo, dense_hi = int(segs[6]), int(segs[6]) + int(segs[7])
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)
        for i in range(tcnt):
            td = struct.unpack_from(swift_io._TDESC_FMT, traw, i * 128)
            fo, bs = int(td[0]), int(td[1])
            ne0, ne1 = int(td[2]), int(td[3])
            flags = int(td[18])
            fwht_seed = int(td[19])
            tid, lid = int(td[22]), int(td[23])
            qt, fwht, lmode, ndims = int(td[24]), int(td[25]), int(td[26]), int(td[27])
            n_planes, s_dtype = int(td[28]), int(td[29])
            gsize, ebias, swz = int(td[30]), int(td[31]), int(td[32])
            if tid not in swift_io.ATTN_TID_TO_TAG:
                continue
            rec: Dict[str, Any] = {
                "fo": fo,
                "bs": bs,
                "in_dense_seg": bool(bs > 0 and dense_lo <= fo and fo + bs <= dense_hi),
                "shape": (ne1, ne0) if ndims == 2 else (ne0,),
                "ndims": ndims,
                "qt": qt,
                "fwht": fwht,
                "fwht_seed": fwht_seed,
                "lmode": lmode,
                "swz": swz,
                "gsize": gsize,
                "ebias": ebias,
                "s_dtype": s_dtype,
                "n_planes": n_planes,
                "flags": flags,
            }
            if qt == swift_io.Q4_QT_HVX_FITQ_T4 and bs >= 128:
                f.seek(fo)
                mh = struct.unpack(swift_io._FTQ1_HDR_FMT, f.read(128))
                if mh[0] != swift_io.Q4_FITQ_MAT_MAGIC:
                    raise ValueError(f"Target trunk (tid={tid}, L={lid}) has bad FTQ1 magic {mh[0]:#x}")
                rec["ftq1"] = {
                    "code_id": int(mh[1]),
                    "flags": int(mh[2]),
                    "rot_in": int(mh[3]),
                    "rot_out": int(mh[4]),
                    "n_rows": int(mh[5]),
                    "n_cols": int(mh[6]),
                    "unit_f32": float(mh[7]),
                    "c256": int(mh[8]),
                    "has_in_signs": bool(int(mh[2]) & swift_io.Q4_FITQ_FLAG_IN_SIGNS),
                    "has_out_signs": bool(int(mh[2]) & swift_io.Q4_FITQ_FLAG_OUT_SIGNS),
                    "post_sv": bool(int(mh[2]) & swift_io.Q4_FITQ_FLAG_POST_SV),
                }
            specs[(tid, lid)] = rec
    return reader, specs


# =============================================================================
# 2. Fast Native `FITQ-t4` Encoder (fitq-ac CUDA `pmsplit` + Fallback)
# =============================================================================

class FitqT4MatrixEncoder:
    """Encodes `[N, K]` Harmony-tiled FP32 matrices directly into exact `FTQ1` (`t4`) blobs.

    - Primary fast path: `fitq-ac` CUDA `pmsplit` (`CodeChoice('t4', '1x')`, ~20s for 75 mats on A100!).
    - Clean fallback: pure-PyTorch `fitq_syav_codecs.fitq_quantize_matrix_ldlq` (for CPU/offline tests).
    """

    def __init__(self, *, fitq_repo: Optional[Path] = None, device: str = "auto") -> None:
        import torch  # noqa: WPS433

        self._torch = torch
        if device == "auto":
            self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.dev = torch.device(device)
        self.backend = "py_fallback"
        self._cc_t4 = None
        self._fhdr = None
        self._k0_row = None
        self._k1_row = None

        if fitq_repo is not None:
            rs = str(fitq_repo.resolve())
            if rs not in sys.path:
                sys.path.insert(0, rs)
        if self.dev.type == "cuda":
            try:
                from fitq.format import codes as fcodes, header as fhdr  # type: ignore[import-not-found]
                cc = fcodes.CodeChoice("t4", "1x")
                self._cc_t4 = cc
                self._fhdr = fhdr
                self._k0_row = torch.tensor(
                    [swift_io._FITQ_Q3_K0[t & 3] for t in range(64)], dtype=torch.int64, device=self.dev
                ).unsqueeze(0)
                self._k1_row = torch.tensor(
                    [swift_io._FITQ_Q3_K1[t & 3] for t in range(64)], dtype=torch.int64, device=self.dev
                ).unsqueeze(0)
                self.backend = "fitq_cuda_pmsplit"
                self._startup_parity_check()
            except Exception as exc:
                print(
                    f"[swift-v5a] fitq CUDA pmsplit unavailable ({exc}); using fitq_syav_codecs fallback",
                    flush=True,
                )

    def _startup_parity_check(self) -> None:
        torch = self._torch
        assert self._cc_t4 is not None and self._fhdr is not None
        g = torch.Generator(device=self.dev).manual_seed(20261214)
        xt = torch.randn((32, 64, 4), generator=g, device=self.dev, dtype=torch.float32)
        st = self._cc_t4.pm.encode(xt, True)
        st_cpu = st.cpu()
        wc = self._fhdr.check_and_pack_rings("startup_t4", st_cpu & 0xFFFFFFFF, 32, 8, "startup_t4")
        fp = ((st_cpu >> 32) & 0xFFFF).numpy().astype(np.uint32)
        wf = self._fhdr.pack_fine_words(fp, 2, "startup_t4")
        words = np.ascontiguousarray(np.concatenate([wc, wf], axis=1), dtype=np.uint32).reshape(32, 1, 32)
        sr = np.full((512,), 0.02, dtype=np.float16)
        blob, _ = swift_io.build_dense_ftq1_t4_blob(
            words, sr, in_signs_u8=None, out_signs_u8=None, rot_in=1, rot_out=1,
            unit_f32=float(self._cc_t4.unit), post_sv=True, label="startup_t4",
        )
        w_dec = swift_io.decode_ftq1_blob_f32_np(blob)
        q_gpu = self._t4_decode_states_gpu(st).cpu().numpy().reshape(32, 16, 16).reshape(512, 16)
        w_gpu = (q_gpu - float(self._cc_t4.centre)) * float(self._cc_t4.unit) * sr.astype(np.float32)[:, None]
        max_d = float(np.max(np.abs(w_dec - w_gpu)))
        if max_d > 1e-5:
            raise RuntimeError(f"fitq CUDA pmsplit startup parity failed: max_abs={max_d}")

    def _t4_decode_states_gpu(self, st: Any) -> Any:
        torch = self._torch
        x = st & 0xFFFFFFFF
        fp = (st >> 32) & 0xFFFF
        a = (x * self._k0_row) & 0xFFFFFFFF
        b = (x * self._k1_row) & 0xFFFFFFFF
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)
        return torch.stack(
            [(((c >> (8 * v)) & 0xFF) + (((fp >> (4 * v)) & 0x3) << 2)).float() for v in range(4)],
            dim=-1,
        )

    def encode_ftq1_t4_blob(
        self,
        w_tiled_f32: np.ndarray,
        *,
        rot_in: int = 512,
        rot_out: int = 128,
        has_in_signs: bool = True,
        has_out_signs: bool = True,
        label: str = "FTQ1_T4",
        tile_bs: int = 16384,
    ) -> Tuple[bytes, Dict[str, Any], float]:
        """Quantize Harmony-tiled FP32 `[N, K]` -> exact `FTQ1-t4` blob + scale audit + SQNR (dB)."""
        import fitq_syav_codecs as fq  # noqa: WPS433

        torch = self._torch
        n_rows, n_cols = int(w_tiled_f32.shape[0]), int(w_tiled_f32.shape[1])
        nt_r, nt_c = n_rows // 16, n_cols // 16

        with torch.no_grad():
            wt = torch.from_numpy(np.ascontiguousarray(w_tiled_f32, dtype=np.float32)).to(self.dev)
            sg_in = fq.deterministic_rademacher(n_cols, f"swift_v5a:{label}:in:{n_cols}", self.dev) if has_in_signs else None
            sg_out = (
                fq.deterministic_rademacher(n_rows, f"swift_v5a:{label}:out:{n_rows}", self.dev)
                if (has_out_signs and rot_out > 1) else None
            )

            if self.backend == "fitq_cuda_pmsplit":
                assert self._cc_t4 is not None and self._fhdr is not None
                unit = float(self._cc_t4.unit)
                centre = float(self._cc_t4.centre)
                wr = fq.apply_fwht_cols(wt, rot_in, sg_in) if rot_in > 1 else (wt * sg_in[None, :] if sg_in is not None else wt)
                if rot_out > 1:
                    wr = fq.apply_fwht_cols(wr.T.contiguous(), rot_out, sg_out).T.contiguous()
                elif sg_out is not None:
                    wr = wr * sg_out[:, None]
                rms = wr.pow(2).mean(dim=1, keepdim=True).sqrt()
                s_raw = rms.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL).to(torch.float16).float()
                x_all = (wr / s_raw).reshape(nt_r, 16, nt_c, 16).permute(0, 2, 1, 3).reshape(nt_r * nt_c, 64, 4).contiguous()
                n_t = int(x_all.shape[0])
                st_cpu = torch.empty((n_t, 64), dtype=torch.int64, device="cpu")
                q_rot = torch.empty((nt_r * nt_c, 16, 16), dtype=torch.float32, device=self.dev)
                for t0 in range(0, n_t, tile_bs):
                    t1 = min(n_t, t0 + tile_bs)
                    st_b = self._cc_t4.pm.encode(x_all[t0:t1], True)
                    st_cpu[t0:t1].copy_(st_b)
                    qf = self._t4_decode_states_gpu(st_b)
                    q_rot[t0:t1] = ((qf - centre) * unit).reshape(t1 - t0, 16, 16)
                u_rot = q_rot.reshape(nt_r, nt_c, 16, 16).permute(0, 2, 1, 3).reshape(n_rows, n_cols)
                # Closed-form post-LDLQ optimal FP16 row scale refit (exact match to fitq v1.0.4!)
                num = (wr * u_rot).sum(dim=1)
                den = (u_rot * u_rot).sum(dim=1)
                s_cur_f16 = s_raw.squeeze(1).to(torch.float16)
                valid = torch.isfinite(num) & torch.isfinite(den) & (den > 1e-20) & (num > 0.0)
                s_opt_f16 = torch.where(valid, num / den.clamp(min=1e-20), s_cur_f16.float()).clamp(
                    min=FP16_MIN_NORMAL, max=FP16_MAX_NORMAL
                ).to(torch.float16)
                e_old = (wr - u_rot * s_cur_f16.float()[:, None]).pow(2).sum(dim=1)
                e_new = (wr - u_rot * s_opt_f16.float()[:, None]).pow(2).sum(dim=1)
                sr_f16_t = torch.where(valid & (e_new < e_old), s_opt_f16, s_cur_f16)
                err_tot = float((wr - u_rot * sr_f16_t.float()[:, None]).pow(2).sum().item())
                sig_tot = float(wr.pow(2).sum().item())
                sqnr_db = 10.0 * math.log10(max(sig_tot, 1e-30) / max(err_tot, 1e-30))
                wc = self._fhdr.check_and_pack_rings(label, st_cpu & 0xFFFFFFFF, 32, 8, label)
                fp = ((st_cpu >> 32) & 0xFFFF).numpy().astype(np.uint32)
                wf = self._fhdr.pack_fine_words(fp, 2, label)
                words_u32 = np.ascontiguousarray(
                    np.concatenate([wc, wf], axis=1), dtype=np.uint32
                ).reshape(nt_r, nt_c, swift_io.FITQ_T4_WC)
                sr_f16_np = sr_f16_t.cpu().numpy().astype("<f2")
                unit_out = unit
            else:
                res = fq.fitq_quantize_matrix_ldlq(
                    wt, None, "t4",
                    rot_in=rot_in, rot_out=rot_out,
                    in_signs=sg_in, out_signs=sg_out,
                    beam=8, warm_steps=8, post_ldlq_sv=True,
                    seed_tag=f"swift_v5a:{label}", tile_chunk=256,
                )
                words_u32 = np.asarray(res["tile_words"], dtype="<u4").reshape(nt_r, nt_c, swift_io.FITQ_T4_WC)
                # fitq_syav_codecs folds `unit` into `s_row_f16`, whereas FTQ1 multiplies `unit_f32 * s_row`!
                sr_f16_np = np.asarray(res["s_row_f16"], dtype=np.float32) / np.float32(swift_io.FITQ_T4_UNIT_F32)
                sr_f16_np = np.clip(sr_f16_np, FP16_MIN_NORMAL, FP16_MAX_NORMAL).astype("<f2")
                err_tot = float((wt - res["W_dq"]).pow(2).sum().item())
                sig_tot = float(wt.pow(2).sum().item())
                sqnr_db = 10.0 * math.log10(max(sig_tot, 1e-30) / max(err_tot, 1e-30))
                unit_out = swift_io.FITQ_T4_UNIT_F32

            in_u8 = swift_io.pack_fitq_sign_bits(sg_in.cpu().numpy(), n_cols) if sg_in is not None else None
            out_u8 = swift_io.pack_fitq_sign_bits(sg_out.cpu().numpy(), n_rows) if sg_out is not None else None

        blob, aud = swift_io.build_dense_ftq1_t4_blob(
            words_u32, sr_f16_np,
            in_signs_u8=in_u8, out_signs_u8=out_u8,
            rot_in=rot_in, rot_out=rot_out,
            unit_f32=unit_out, post_sv=True, label=label,
        )
        return blob, aud, round(sqnr_db, 3)


# =============================================================================
# 3. Fail-Closed `q4_dense_overlay_apply_slabs` C-Contract Verifier
# =============================================================================

def verify_overlay_against_q4rm(q4sc_path: Path, q4rm_path: Path) -> Dict[str, Any]:
    """Mirror EVERY fail-closed check in `src/fastrpc_bridge.c:2195-2381` (`vrc = -10..-32`).

    Raises `RuntimeError` with the exact C error code (`vrc`) on ANY contract violation!
    """
    q4sc_path = Path(q4sc_path).resolve()
    json_path = Path(str(q4sc_path) + ".json")
    if not json_path.is_file():
        raise RuntimeError(f"vrc=-2: missing sidecar manifest {json_path}")
    if not q4sc_path.is_file() or q4sc_path.stat().st_size <= 0:
        raise RuntimeError(f"vrc=-5: missing or empty sidecar {q4sc_path}")
    fsize = q4sc_path.stat().st_size
    entries = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) == 0:
        raise RuntimeError(f"vrc=-4: invalid/empty JSON manifest {json_path}")

    _, td_map = read_target_q4rm_attn_specs(q4rm_path)
    seen: set[Tuple[int, int]] = set()
    by_fmt: Dict[str, int] = {}
    ftq1_verified = 0
    total_bytes = 0

    with open(q4sc_path, "rb") as f:
        for idx, e in enumerate(entries):
            for req in ("tid", "layer", "fmt_id", "offset", "nbytes"):
                if req not in e:
                    raise RuntimeError(f"vrc=-10: entry[{idx}] missing required field {req!r}")
            tid, lid = int(e["tid"]), int(e["layer"])
            fid, off, nb = int(e["fmt_id"]), int(e["offset"]), int(e["nbytes"])
            if tid in (1, 2, 6, 7):
                raise RuntimeError(f"vrc=-12: forbidden non-dense tid={tid}")
            if off < 0 or nb <= 0 or off > fsize or nb > fsize - off:
                raise RuntimeError(f"vrc=-13: entry[{idx}] range [{off}, {off + nb}) > {fsize}")
            sa = e.get("scale_audit")
            if isinstance(sa, dict) and (int(sa.get("nan", 0)) != 0 or int(sa.get("inf", 0)) != 0):
                raise RuntimeError(f"vrc=-14: entry[{idx}] scale_audit has NaN/Inf: {sa}")
            if (tid, lid) in seen:
                raise RuntimeError(f"vrc=-15: duplicate (tid={tid}, layer={lid})")
            seen.add((tid, lid))

            td = td_map.get((tid, lid))
            if td is None or not td["in_dense_seg"]:
                raise RuntimeError(f"vrc=-16: (tid={tid}, layer={lid}) not found in target .q4rm dense segment")
            if td["qt"] != fid or td["bs"] != nb:
                raise RuntimeError(
                    f"vrc=-17: trunk/overlay mismatch on (tid={tid}, L={lid}): "
                    f"trunk(qt={td['qt']}, bs={td['bs']}) != overlay(fmt_id={fid}, nbytes={nb})"
                )
            if "shape" in e and tuple(int(x) for x in e["shape"]) != tuple(td["shape"]):
                raise RuntimeError(f"vrc=-18: shape mismatch on (tid={tid}, L={lid}): {e['shape']} != {td['shape']}")
            if "layout_mode" in e and int(e["layout_mode"]) != td["lmode"]:
                raise RuntimeError(f"vrc=-19: layout_mode mismatch on (tid={tid}, L={lid})")
            if "swizzle_id" in e and int(e["swizzle_id"]) != td["swz"]:
                raise RuntimeError(f"vrc=-20: swizzle_id mismatch on (tid={tid}, L={lid})")
            fw_key = "fwht_block" if "fwht_block" in e else ("fwht" if "fwht" in e else None)
            if fw_key is not None and int(e[fw_key]) != td["fwht"]:
                raise RuntimeError(f"vrc=-21: fwht mismatch on (tid={tid}, L={lid})")
            if "group_size" in e and int(e["group_size"]) != td["gsize"]:
                raise RuntimeError(f"vrc=-22: group_size mismatch on (tid={tid}, L={lid})")
            if "scale_exp_bias" in e and int(e["scale_exp_bias"]) != td["ebias"]:
                raise RuntimeError(f"vrc=-23: scale_exp_bias mismatch on (tid={tid}, L={lid})")
            if "scale_dtype" in e and int(e["scale_dtype"]) != td["s_dtype"]:
                raise RuntimeError(f"vrc=-24: scale_dtype mismatch on (tid={tid}, L={lid})")
            if "n_planes" in e and int(e["n_planes"]) != td["n_planes"]:
                raise RuntimeError(f"vrc=-25: n_planes mismatch on (tid={tid}, L={lid})")
            if "flags" in e and ((int(e["flags"]) & OVERLAY_FLAGS_MMASK) != (td["flags"] & OVERLAY_FLAGS_MMASK)):
                raise RuntimeError(f"vrc=-26: flags mismatch on (tid={tid}, L={lid})")
            if "fwht_seed" in e:
                eseed = int(e["fwht_seed"])
                if (td["flags"] & swift_io.Q4_TFLAG_FWHT_SIGNS) and eseed == 0:
                    eseed = Q4_FWHT_SEED_CANONICAL
                if eseed != td["fwht_seed"]:
                    raise RuntimeError(f"vrc=-27: fwht_seed mismatch on (tid={tid}, L={lid})")

            f.seek(off)
            blob = f.read(nb)
            if len(blob) != nb:
                raise RuntimeError(f"vrc=-29: short read on (tid={tid}, L={lid})")
            if "sha256" in e and swift_io.sha256_bytes(blob).lower() != str(e["sha256"]).lower():
                raise RuntimeError(f"vrc=-30: sha256 mismatch on (tid={tid}, L={lid})")

            if td["lmode"] == swift_io.Q4_LAYOUT_HVX_FITQ32 or (
                swift_io.Q4_QT_HVX_FITQ_T2 <= fid <= swift_io.Q4_QT_HVX_FITQ_T4
            ):
                if td["lmode"] != swift_io.Q4_LAYOUT_HVX_FITQ32 or td["ndims"] != 2 or (td["fo"] & 127) != 0:
                    raise RuntimeError(f"vrc=-31: invalid FITQ32 descriptor on (tid={tid}, L={lid})")
                mh = struct.unpack_from(swift_io._FTQ1_HDR_FMT, blob, 0)
                magic, cid, flg, ri, ro, nr, nc, unit_f, c256, toff, soff, ioff, ooff, _ = mh
                if magic != swift_io.Q4_FITQ_MAT_MAGIC or 60 + cid != fid or (nr, nc) != td["shape"] or toff != 128:
                    raise RuntimeError(f"vrc=-31: FTQ1 header mismatch on (tid={tid}, L={lid})")
                exp_lay = swift_io.ftq1_dense_layout(
                    nr, nc, swift_io.FITQ_T4_WC,
                    bool(flg & swift_io.Q4_FITQ_FLAG_IN_SIGNS),
                    bool(flg & swift_io.Q4_FITQ_FLAG_OUT_SIGNS),
                )
                if (toff, soff, ioff, ooff, nb) != exp_lay or c256 != swift_io.FITQ_T4_C256:
                    raise RuntimeError(f"vrc=-31: FTQ1 layout/c256 mismatch on (tid={tid}, L={lid})")
                sr_u16 = np.frombuffer(blob, dtype="<u2", count=nr, offset=soff)
                if np.any(((sr_u16 >> 10) & 0x1F) == 31):
                    raise RuntimeError(f"vrc=-32: FTQ1 s_row_f16 has NaN/Inf on (tid={tid}, L={lid})")
                ftq1_verified += 1

            fn = str(e.get("fmt", f"qt_{fid}"))
            by_fmt[fn] = by_fmt.get(fn, 0) + 1
            total_bytes += nb

    return {
        "vrc": 0,
        "status": "PASS",
        "tensors_verified": len(entries),
        "ftq1_verified": ftq1_verified,
        "by_fmt": by_fmt,
        "total_streamed_mib": round(total_bytes / 1048576.0, 3),
    }


# =============================================================================
# 4. Main Builder: Exact Trunk-Matched V5-A Swift Overlay `.q4sc`
# =============================================================================

def _encode_bf16_np(arr_f32: np.ndarray) -> Tuple[bytes, Dict[str, Any]]:
    a = np.ascontiguousarray(arr_f32, dtype="<f4")
    u32 = a.view("<u4")
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    u16 = ((u32 + rb) >> np.uint32(16)).astype("<u2")
    return u16.tobytes(), {"nan": 0, "inf": 0, "subnormal": 0, "zero": int(np.sum((u16 & 0x7FFF) == 0))}


def build_swift_v5a_overlay(
    *,
    swift_inputs: Sequence[Path],
    target_q4rm: Path,
    out_q4sc: Path,
    fitq_repo: Optional[Path] = None,
    vhead_order: str = "auto",
    layers: Optional[Sequence[int]] = None,
    device: str = "auto",
    min_cos: float = 0.50,
    diff_threshold_pct: float = 1.0,
    allow_low_cos: bool = False,
    diff_report_path: Optional[Path] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Build a 130-tensor `Swift-Qwen4` `.q4sc` overlay matching EVERY slot of `--target-q4rm`."""
    t0 = time.monotonic()
    target_q4rm = Path(target_q4rm).resolve()
    out_q4sc = Path(out_q4sc).resolve()

    q4rm_reader, td_specs = read_target_q4rm_attn_specs(target_q4rm)
    src = swift_io.AttentionWeightSource(swift_inputs, vhead_order=vhead_order, fitq_repo=fitq_repo)
    layer_list = list(layers) if layers is not None else list(range(swift_io.NUM_TRUNK_LAYERS))
    plan = swift_io.iter_attention_plan(layer_list)

    need_t4_encode = any(
        td_specs.get((tid, lid), {}).get("qt") == swift_io.Q4_QT_HVX_FITQ_T4
        for lid, tid, _, _, _ in plan
    ) and src.kind != "fitq"
    t4_enc = FitqT4MatrixEncoder(fitq_repo=fitq_repo, device=device) if need_t4_encode else None
    torch_dev = (
        ("cuda:0" if (device == "cuda" or (device == "auto" and t4_enc is not None and t4_enc.dev.type == "cuda")) else None)
    )

    if not quiet:
        qt_hist: Dict[int, int] = {}
        for lid, tid, _, _, _ in plan:
            qt_v = td_specs[(tid, lid)]["qt"]
            qt_hist[qt_v] = qt_hist.get(qt_v, 0) + 1
        print(
            f"[swift-v5a] source={src.kind} (vhead={src.src_vhead_order}) | target={target_q4rm.name} | "
            f"plan={len(plan)} mats qt_hist={qt_hist} | t4_backend={t4_enc.backend if t4_enc else 'native_copy'}",
            flush=True,
        )

    entries: List[Dict[str, Any]] = []
    diff_rows: List[Dict[str, Any]] = []
    sqnr_by_fmt: Dict[str, List[float]] = {}
    scale_audit_totals = {"nan": 0, "inf": 0, "subnormal": 0, "zero": 0}
    out_q4sc.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_q4sc.with_suffix(out_q4sc.suffix + ".tmp")
    hasher = hashlib.sha256()
    cursor = 0

    try:
        with open(tmp_p, "wb") as f_out:
            last_layer = -1
            for idx, (lid, tid, tag, hf_subkey, exp_shape) in enumerate(plan):
                if lid != last_layer:
                    src.clear_cache()
                    last_layer = lid
                if (tid, lid) not in td_specs:
                    raise KeyError(f"Target trunk {target_q4rm.name} missing attention slot (tid={tid}, L={lid})")
                td = td_specs[(tid, lid)]
                if tuple(td["shape"]) != exp_shape:
                    raise ValueError(f"Trunk shape mismatch on (tid={tid}, L={lid}): {td['shape']} != {exp_shape}")

                qt = td["qt"]
                apply_sign = bool(td["flags"] & swift_io.Q4_TFLAG_FWHT_SIGNS)
                logical_name = f"model.language_model.layers.{lid}.{hf_subkey}"
                sqnr_db: Optional[float] = None
                fmt_name: str
                fitq_meta: Optional[Dict[str, Any]] = None

                if qt == swift_io.Q4_QT_HVX_FITQ_T4:
                    fmt_name = "HVX_FITQ_T4"
                    ftq_hdr = td["ftq1"]
                    native_res = src.read_native_fitq_t4_blob(lid, tid, exp_shape, hf_subkey) if src.kind == "fitq" else None
                    if native_res is not None and len(native_res[0]) == td["bs"]:
                        blob, aud, fitq_meta = native_res
                        w_cmp = swift_io.decode_ftq1_blob_f32_np(blob)
                    else:
                        if t4_enc is None:
                            t4_enc = FitqT4MatrixEncoder(fitq_repo=fitq_repo, device=device)
                        w_tiled = src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
                        blob, aud, sqnr_db = t4_enc.encode_ftq1_t4_blob(
                            w_tiled,
                            rot_in=ftq_hdr["rot_in"],
                            rot_out=ftq_hdr["rot_out"],
                            has_in_signs=ftq_hdr["has_in_signs"],
                            has_out_signs=ftq_hdr["has_out_signs"],
                            label=f"L{lid:02d}.{tag}",
                        )
                        fitq_meta = {
                            "code": "t4", "code_id": swift_io.FITQ_T4_CODE_ID,
                            "rot_in": ftq_hdr["rot_in"], "rot_out": ftq_hdr["rot_out"],
                            "has_in_signs": ftq_hdr["has_in_signs"], "has_out_signs": ftq_hdr["has_out_signs"],
                            "encoder": t4_enc.backend,
                        }
                        w_cmp = swift_io.decode_ftq1_blob_f32_np(blob)
                elif qt == swift_io.Q4_QT_HVX_W6_G64:
                    fmt_name = "W6_G64"
                    w_tiled = src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
                    blob, aud, sqnr_db = swift_io.quantize_w6_g64_tile32(
                        w_tiled, apply_sign=apply_sign, label=f"L{lid:02d}.{tag}", torch_device=torch_dev
                    )
                    w_cmp = w_tiled
                elif qt == swift_io.Q4_QT_HVX_Q8_G64:
                    fmt_name = "Q8_G64"
                    w_tiled = src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
                    blob, aud, sqnr_db = swift_io.quantize_q8_g64_tile32(
                        w_tiled, apply_sign=apply_sign, label=f"L{lid:02d}.{tag}", torch_device=torch_dev
                    )
                    w_cmp = w_tiled
                elif qt == swift_io.Q4_QT_BF16:
                    fmt_name = "BF16"
                    w_tiled = src.read_harmony_attention_f32(lid, tid, exp_shape, hf_subkey)
                    blob, aud = _encode_bf16_np(w_tiled)
                    w_cmp = w_tiled
                else:
                    raise ValueError(f"Unsupported trunk qtype={qt} on attention slot (tid={tid}, L={lid})")

                if len(blob) != td["bs"]:
                    raise RuntimeError(
                        f"Exact byte_size mismatch on (tid={tid}, L={lid}) {fmt_name}: "
                        f"packed={len(blob)} != trunk={td['bs']}"
                    )

                # Rule #1 diff audit & fail-closed GDN V-head orientation guard vs target trunk!
                w_base = q4rm_reader.read_unrotated_f32(tid, lid)
                drec = swift_io.compute_diff_metrics(
                    tid, lid, w_cmp, w_base,
                    min_cos=min_cos,
                    diff_threshold_pct=diff_threshold_pct,
                    allow_low_cos=allow_low_cos,
                )
                drec["fmt"] = fmt_name
                diff_rows.append(drec)

                if sqnr_db is not None:
                    sqnr_by_fmt.setdefault(fmt_name, []).append(sqnr_db)
                for k_sa in ("nan", "inf", "subnormal", "zero"):
                    scale_audit_totals[k_sa] += int(aud[k_sa])

                aligned_off = swift_io.align_up(cursor, swift_io.Q4_ALIGN_VEC)
                if aligned_off > cursor:
                    pad = b"\x00" * (aligned_off - cursor)
                    f_out.write(pad)
                    hasher.update(pad)
                    cursor = aligned_off
                f_out.write(blob)
                hasher.update(blob)

                rec: Dict[str, Any] = {
                    "name": logical_name,
                    "source_kind": f"swift_v5a_overlay:{src.kind}",
                    "tid": int(tid),
                    "layer": int(lid),
                    "fmt": fmt_name,
                    "fmt_id": int(qt),
                    "layout_mode": int(td["lmode"]),
                    "swizzle_id": int(td["swz"]),
                    "fwht": int(td["fwht"]),
                    "fwht_block": int(td["fwht"]),
                    "fwht_seed": int(td["fwht_seed"]),
                    "group_size": int(td["gsize"]),
                    "scale_exp_bias": int(td["ebias"]),
                    "scale_dtype": int(td["s_dtype"]),
                    "n_planes": int(td["n_planes"]),
                    "flags": int(td["flags"]),
                    "mem_hint": int(swift_io.Q4_MHINT_DENSE),
                    "shape": [int(exp_shape[0]), int(exp_shape[1])],
                    "offset": int(cursor),
                    "nbytes": int(len(blob)),
                    "sha256": swift_io.sha256_bytes(blob),
                    "scale_audit": aud,
                }
                if fitq_meta is not None:
                    rec["fitq_meta"] = fitq_meta
                entries.append(rec)
                cursor += len(blob)

                if not quiet and ((idx + 1) % 26 == 0 or idx + 1 == len(plan)):
                    dt = time.monotonic() - t0
                    print(f"  [{idx + 1:3d}/{len(plan)}] L{lid:02d} {tag:11s} {fmt_name:11s} cos={drec['cos']:.5f} ({dt:.1f}s)", flush=True)

            end_off = swift_io.align_up(cursor, swift_io.Q4_ALIGN_VEC)
            if end_off > cursor:
                pad = b"\x00" * (end_off - cursor)
                f_out.write(pad)
                hasher.update(pad)
                cursor = end_off

        os.replace(tmp_p, out_q4sc)
        q4sc_sha = hasher.hexdigest()
        swift_io.atomic_write_json(Path(str(out_q4sc) + ".json"), entries)
        swift_io.write_ok_sidecar(out_q4sc, q4sc_sha)
        (out_q4sc.parent / f"{out_q4sc.name}.sha256").write_text(
            f"{q4sc_sha}  {out_q4sc.name}\n", encoding="utf-8"
        )
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
        src.close()

    # Mandatory fail-closed C-contract verification pass against target_q4rm!
    c_verify = verify_overlay_against_q4rm(out_q4sc, target_q4rm)

    cos_vals = [r["cos"] for r in diff_rows]
    rel_vals = [r["rel_l2_pct"] for r in diff_rows]
    diff_summary = {
        "n_compared": len(diff_rows),
        "n_modified": sum(1 for r in diff_rows if r["modified"]),
        "min_cos": round(min(cos_vals), 6),
        "mean_cos": round(sum(cos_vals) / len(cos_vals), 6),
        "mean_rel_l2_pct": round(sum(rel_vals) / len(rel_vals), 4),
        "max_rel_l2_pct": round(max(rel_vals), 4),
        "tensors": diff_rows,
    }
    if diff_report_path is not None:
        swift_io.atomic_write_json(Path(diff_report_path).resolve(), diff_summary)

    sqnr_summary = {
        fmt: {"count": len(vs), "min_db": round(min(vs), 3), "mean_db": round(sum(vs) / len(vs), 3)}
        for fmt, vs in sqnr_by_fmt.items()
    }
    return {
        "out_q4sc": out_q4sc.name,
        "out_bytes": int(cursor),
        "out_mib": round(cursor / 1048576.0, 3),
        "out_sha256": q4sc_sha,
        "n_tensors": len(entries),
        "scale_audit_totals": scale_audit_totals,
        "sqnr_db": sqnr_summary,
        "c_overlay_verify": c_verify,
        "diff_audit": {k: v for k, v in diff_summary.items() if k != "tensors"},
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


# =============================================================================
# 5. Offline Self-Test (Full V5-A Mixed FTQ1-t4 + W6_G64 + Q8_G64 Parity!)
# =============================================================================

def run_selftest() -> None:
    print("=== hw_quant/v5/build_swift_v5a_overlay.py SELFTEST ===")
    rng = np.random.default_rng(20261214)
    td = Path(tempfile.mkdtemp(prefix="swift_v5a_selftest_"))
    try:
        # Build a synthetic V5-A .q4rm trunk covering L0 (GDN: qkv=FTQ1, z=FTQ1, out=Q8),
        # L2 (GDN in V2_SSM_OUT_W6_LAYERS: qkv=FTQ1, z=FTQ1, out=W6!), and L3 (QSA: q/o=FTQ1, k/v=Q8) -> 10 mats!
        test_layers = [0, 2, 3]
        plan = swift_io.iter_attention_plan(test_layers)
        trunk_p = td / "mini_v5a.q4rm"
        swift_npz_p = td / "swift_mini_t4.npz"

        tdir_off = 4096
        tcnt = len(plan)
        dense_off = swift_io.align_up(tdir_off + tcnt * 128, 4096)
        dense_buf = bytearray()
        tdescs = bytearray(tcnt * 128)
        swift_npz: Dict[str, Any] = {}

        for i, (lid, tid, tag, sub, sh) in enumerate(plan):
            nr, nc = sh
            k_full = f"model.language_model.layers.{lid}.{sub}"
            is_ftq = tid in (swift_io.Q4_TID_GDN_QKV, swift_io.Q4_TID_GDN_GATE, swift_io.Q4_TID_ATTN_Q, swift_io.Q4_TID_ATTN_OUTPUT)
            is_w6 = (tid == swift_io.Q4_TID_SSM_OUT and lid in swift_io.V2_SSM_OUT_W6_LAYERS)

            if is_ftq:
                tiles_b = rng.integers(0, 1 << 32, size=(nr // 16, nc // 16, 32), dtype=np.uint64).astype(np.uint32)
                sr_b = rng.uniform(0.015, 0.035, size=(nr,)).astype(np.float16)
                in_b = rng.integers(0, 256, size=(nc // 8,), dtype=np.uint8)
                out_b = rng.integers(0, 256, size=(nr // 8,), dtype=np.uint8)
                # Build trunk blob in Harmony tiled order
                perm_b = swift_io.permute_fitq_dense_gdn_vhead(
                    tid, tiles_b, sr_b, in_b, out_b, rot_in=512, rot_out=128, src_vhead_order="grouped"
                )
                assert perm_b is not None
                blob_b, _ = swift_io.build_dense_ftq1_t4_blob(
                    perm_b[0], perm_b[1], in_signs_u8=perm_b[2], out_signs_u8=perm_b[3], rot_in=512, rot_out=128
                )
                qt, fwht, lmode, swz, gsize, ebias = (
                    swift_io.Q4_QT_HVX_FITQ_T4, 0, swift_io.Q4_LAYOUT_HVX_FITQ32, 0, 1, 0
                )
                # Swift input: slightly perturbed s_row (+2% scale delta -> cos ~ 0.9999!) in HF grouped order!
                swift_npz[f"{k_full}__streams"] = tiles_b
                swift_npz[f"{k_full}__s_row"] = (sr_b.astype(np.float32) * rng.uniform(0.97, 1.03, size=(nr,))).astype(np.float16)
                swift_npz[f"{k_full}__in_signs"] = in_b
                swift_npz[f"{k_full}__out_signs"] = out_b
                swift_npz[f"{k_full}__rot_in"] = np.int32(512)
                swift_npz[f"{k_full}__rot_out"] = np.int32(128)
            else:
                w_hf = (rng.standard_normal(sh) * 0.02).astype(np.float32)
                w_tiled = swift_io.normalize_gdn_vhead_to_harmony_tiled(tid, w_hf, "grouped")
                if is_w6:
                    blob_b, _, _ = swift_io.quantize_w6_g64_tile32(w_tiled, apply_sign=False)
                    qt = swift_io.Q4_QT_HVX_W6_G64
                else:
                    blob_b, _, _ = swift_io.quantize_q8_g64_tile32(w_tiled, apply_sign=False)
                    qt = swift_io.Q4_QT_HVX_Q8_G64
                fwht, lmode, swz, gsize, ebias = (
                    64, swift_io.Q4_LAYOUT_HVX_TILE32, swift_io.Q4_SWZ_HVX_TILE32, 64, swift_io.Q4_TILE32_EXP_BIAS
                )
                swift_npz[k_full] = (w_hf + rng.standard_normal(sh).astype(np.float32) * 0.0005).astype(np.float32)

            rel = swift_io.align_up(len(dense_buf), 128)
            if rel > len(dense_buf):
                dense_buf += b"\x00" * (rel - len(dense_buf))
            fo_t = dense_off + rel
            dense_buf += blob_b
            struct.pack_into(
                swift_io._TDESC_FMT, tdescs, i * 128,
                fo_t, len(blob_b), nc, nr, 1, 1,
                0, 0, 0, 0, 0, 0,
                len(blob_b), 0, 0, 0, 0, 0,
                0, 0, 0, 0,
                tid, lid, qt, fwht, lmode, 2, 1, 0, gsize, ebias, swz, b"\x00" * 14,
            )

        dense_b = swift_io.align_up(len(dense_buf), 4096)
        dense_buf += b"\x00" * (dense_b - len(dense_buf))
        tot_b = dense_off + dense_b
        hdr = bytearray(4096)
        struct.pack_into("<III", hdr, 0, swift_io.Q4_MAGIC_RM, swift_io.Q4_FORMAT_VERSION, 4096)
        struct.pack_into("<16Q", hdr, 192, tdir_off, tcnt, 0, 0, 0, 0, dense_off, dense_b, 0, 0, 0, 0, 0, 0, 0, 0)
        with open(trunk_p, "wb") as f:
            f.write(hdr)
            f.seek(tdir_off)
            f.write(tdescs)
            f.seek(dense_off)
            f.write(dense_buf)
        np.savez(swift_npz_p, **swift_npz)

        out_sc = td / "swift_v5a_test.q4sc"
        rep = build_swift_v5a_overlay(
            swift_inputs=[swift_npz_p],
            target_q4rm=trunk_p,
            out_q4sc=out_sc,
            vhead_order="grouped",
            layers=test_layers,
            diff_report_path=td / "diff.json",
            quiet=True,
        )
        assert rep["c_overlay_verify"]["vrc"] == 0
        assert rep["c_overlay_verify"]["tensors_verified"] == 10
        assert rep["c_overlay_verify"]["ftq1_verified"] == 6
        assert rep["c_overlay_verify"]["by_fmt"] == {"HVX_FITQ_T4": 6, "W6_G64": 1, "Q8_G64": 3}, (
            f"Unexpected mixed V5-A overlay formats: {rep['c_overlay_verify']['by_fmt']}"
        )
        assert rep["diff_audit"]["min_cos"] > 0.99
        print(
            f"  [PASS] 1. Mixed V5-A overlay (6 FTQ1-t4 + 1 W6_G64 L2.out_proj + 3 Q8_G64): "
            f"vrc=0, min_cos={rep['diff_audit']['min_cos']:.6f}"
        )

        # Negative test: corrupt L2.out_proj fmt_id W6_G64(41) -> Q8_G64(40) MUST fail closed with vrc=-17!
        jp = Path(str(out_sc) + ".json")
        ents = json.loads(jp.read_text(encoding="utf-8"))
        for e in ents:
            if e["layer"] == 2 and e["tid"] == swift_io.Q4_TID_SSM_OUT:
                e["fmt_id"] = swift_io.Q4_QT_HVX_Q8_G64
        jp.write_text(json.dumps(ents), encoding="utf-8")
        try:
            verify_overlay_against_q4rm(out_sc, trunk_p)
            raise AssertionError("Expected vrc=-17 on W6->Q8 mismatch!")
        except RuntimeError as exc:
            assert "vrc=-17" in str(exc), f"Expected vrc=-17, got: {exc}"
        print("  [PASS] 2. Fail-closed vrc=-17 guard catches W6_G64 vs Q8_G64 trunk mismatch!")

        # 3. Live FitqT4MatrixEncoder end-to-end encode -> decode_ftq1_blob_f32_np parity check!
        w_small = (rng.standard_normal((512, 512)) * 0.025).astype(np.float32)
        enc_t4 = FitqT4MatrixEncoder(device="auto")
        blob_s, aud_s, sqnr_s = enc_t4.encode_ftq1_t4_blob(
            w_small, rot_in=512, rot_out=128, has_in_signs=True, has_out_signs=True, label="selftest_512"
        )
        w_rec = swift_io.decode_ftq1_blob_f32_np(blob_s)
        cos_rec = swift_io._cosine_f64(w_rec, w_small)
        rel_rec = float(np.linalg.norm((w_rec - w_small).astype(np.float64)) / np.linalg.norm(w_small.astype(np.float64)))
        assert aud_s["nan"] == 0 and aud_s["inf"] == 0 and aud_s["subnormal"] == 0
        assert cos_rec > 0.99 and rel_rec < 0.12, f"Live FTQ1-t4 encode/decode parity failed: cos={cos_rec}, rel={rel_rec}"
        print(
            f"  [PASS] 3. Live FitqT4MatrixEncoder ({enc_t4.backend}, 512x512) -> decode_ftq1_blob_f32_np: "
            f"cos={cos_rec:.6f}, sqnr={sqnr_s:.2f} dB, ScaleAudit clean!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)

    print("[PASS] hw_quant/v5/build_swift_v5a_overlay.py SELFTEST PASS!")


# =============================================================================
# 6. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build & fail-closed verify Harmony V5-A Swift attention overlay (.q4sc) matching exact trunk slots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--selftest", action="store_true", help="Run offline mixed FTQ1-t4/W6/Q8 parity & fail-closed self-test")
    p.add_argument("--verify-only", nargs=2, metavar=("OVERLAY.q4sc", "TARGET.q4rm"), default=None,
                   help="Run fail-closed q4_dense_overlay_apply_slabs contract check on an existing .q4sc vs .q4rm")
    p.add_argument("--input", nargs="+", default=None, metavar="PATH",
                   help="Swift-Qwen4 source: HF safetensors dir, multi-shard GGUF, or native FITQ (.fitq/.npz)")
    p.add_argument("--target-q4rm", default=None, metavar="V5A.q4rm",
                   help="Built Harmony V5-A .q4rm trunk whose 130 attention slots will be matched 1:1")
    p.add_argument("--out", default=None, metavar="OVERLAY.q4sc", help="Output .q4sc path")
    p.add_argument("--fitq-repo", default=None, metavar="DIR", help="Path to fitq-ac checkout (enables fast CUDA pmsplit t4)")
    p.add_argument("--vhead-order", choices=("auto", "tiled", "grouped"), default="auto")
    p.add_argument("--layers", default=None, help="Optional layer subset (e.g. '0,2,3'); default all 0-39 (130 mats)")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--min-cos", type=float, default=0.50)
    p.add_argument("--diff-threshold-pct", type=float, default=1.0)
    p.add_argument("--allow-low-cos", action="store_true")
    p.add_argument("--diff-report", default=None, metavar="REPORT.json")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        run_selftest()
        return 0
    if args.verify_only:
        res = verify_overlay_against_q4rm(Path(args.verify_only[0]), Path(args.verify_only[1]))
        print(json.dumps(res, indent=2))
        return 0
    if not args.input or not args.target_q4rm or not args.out:
        raise SystemExit("--input, --target-q4rm, and --out are required (or pass --selftest / --verify-only)")
    layers = swift_io.parse_layer_spec(args.layers)
    res = build_swift_v5a_overlay(
        swift_inputs=[Path(p) for p in args.input],
        target_q4rm=Path(args.target_q4rm),
        out_q4sc=Path(args.out),
        fitq_repo=Path(args.fitq_repo) if args.fitq_repo else None,
        vhead_order=args.vhead_order,
        layers=layers,
        device=args.device,
        min_cos=args.min_cos,
        diff_threshold_pct=args.diff_threshold_pct,
        allow_low_cos=args.allow_low_cos,
        diff_report_path=Path(args.diff_report) if args.diff_report else None,
        quiet=args.quiet,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
