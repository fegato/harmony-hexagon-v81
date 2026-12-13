#!/usr/bin/env python3
"""Pack any DFlash2-architecture BF16 safetensors (81 tensors, Qwen4-35B-A3B)
into spec-exact Q4DF v1 HVX TILE32 W4_G64 (FWHT-64) + Q8_G64 (codebooks) format
matching hw_quant/out/dflash2_hvx_w4q8.q4d bit-format-identically.

Imports quantization, FWHT, TILE32 packing, and fail-closed scale audit primitives
directly from hw_quant/colab_quantize_qwen4_hvx.py (zero math divergence).
SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "hw_quant"))
import colab_quantize_qwen4_hvx as cq  # noqa: E402


def pack_dflash2_hvx(
    src_safetensors: str,
    out_path: str,
    source_id: str,
    source_revision: str,
    model_name: str,
    device: torch.device,
) -> dict:
    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)

    src_sha = cq.sha256_file(src_safetensors)
    sd = load_file(src_safetensors, device="cpu")
    all_keys = sorted(sd.keys())
    tx_keys = [k for k in all_keys if "codebook" not in k]
    cb_pred_k = "candidate_selector.predecessor_codebook"
    cb_succ_k = "candidate_selector.successor_codebook"
    ordered = tx_keys + [cb_pred_k, cb_succ_k]
    assert len(ordered) == len(all_keys) == 81, f"Expected 81 DFlash2 keys, got {len(all_keys)}"

    tensor_dir_off = cq.Q4_ALIGN_PAGE
    transformer_data_off = cq.align_up(tensor_dir_off + len(ordered) * 128, cq.Q4_ALIGN_PAGE)
    audit_acc = cq.ScaleAuditAccumulator()
    descs: List[bytes] = []
    manifest = {
        "format": "Q4DF_v1",
        "source": source_id,
        "source_revision": source_revision,
        "source_sha256": src_sha.hex(),
        "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
        "use_gemma_norm": False,
        "tap_style": "block-input",
        "target_layer_ids": [19, 23, 27, 31, 35],
        "tensors": [],
    }

    with open(out_path, "wb") as f:
        f.write(b"\x00" * transformer_data_off)

        def emit_one(k: str, is_cb: bool) -> Tuple[int, int]:
            t = sd[k]
            pt_shape = list(t.shape)
            ggml_dims = list(reversed(pt_shape))
            tid, lid = cq._map_df_tid(k)
            if t.ndim == 2 and pt_shape[0] % 32 == 0 and pt_shape[1] % 256 == 0 and "hidden_projection" not in k:
                fmt = "Q8" if is_cb else "W4"
                fwht = 0 if is_cb else 64
                W = t.float().to(device)
                Wr = cq.apply_fwht(W, fwht, False)
                q_np, s_u16, dq = cq.quantize_rtn(Wr, fmt, scale_shifted=True)
                sa = cq.audit_fp16_scales(s_u16, label=k, fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
                audit_acc.update(sa)
                sig = float(Wr.pow(2).sum().item())
                nse = float((Wr - dq).pow(2).sum().item())
                db = 10.0 * math.log10((sig + 1e-30) / (nse + 1e-30))
                raw_blob = cq.pack_matrix(fmt, q_np, s_u16)
                pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX) - len(raw_blob)
                payload = raw_blob + (b"\x00" * pad_b)
                off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_PAGE if is_cb else cq.Q4_ALIGN_HVX)
                tflags = (cq.TFLAG_PAGE_ALIGNED | cq.TFLAG_ODIRECT_STREAM) if is_cb else 0
                descs.append(cq.pack_tensor_desc(
                    file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=tflags,
                    fwht_seed=0, crc32=cq.crc32_u32(payload),
                    region_hint=cq.MHINT_DF_CODEBOOK if is_cb else cq.MHINT_DFLASH2,
                    tensor_id=tid, layer_id=lid, qtype=cq.FMT_META[fmt]["id"],
                    fwht_block_size=fwht, layout_mode=cq.LAYOUT_HVX_TILE32,
                    group_size=cq.GROUP_SIZE, scale_exp_bias=cq.CANONICAL_EXP_BIAS,
                    swizzle_id=cq.SWZ_HVX_TILE32, plane_size=[len(raw_blob)],
                ))
                manifest["tensors"].append({
                    "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                    "fmt": fmt, "fmt_id": cq.FMT_META[fmt]["id"], "fwht": fwht,
                    "scale_exp_bias": cq.CANONICAL_EXP_BIAS, "offset": off, "nbytes": nb,
                    "sqnr_db": round(db, 3), "scale_audit": sa,
                })
                del W, Wr, dq
                return off, nb

            # Norms, 3D base_kernels, hidden_projection -> lossless F32 (use_gemma_norm=false)
            raw_blob = t.float().numpy().astype(np.float32).tobytes()
            pad_b = cq.align_up(len(raw_blob), cq.Q4_ALIGN_HVX) - len(raw_blob)
            payload = raw_blob + (b"\x00" * pad_b)
            off, nb = cq.write_aligned(f, payload, cq.Q4_ALIGN_HVX)
            descs.append(cq.pack_tensor_desc(
                file_offset=off, byte_size=nb, ggml_dims=ggml_dims, flags=cq.TFLAG_PROMOTED_F32,
                fwht_seed=0, crc32=cq.crc32_u32(payload), region_hint=cq.MHINT_DFLASH2,
                tensor_id=tid, layer_id=lid, qtype=cq.FMT_F32, fwht_block_size=0,
                layout_mode=cq.LAYOUT_ROW_MAJOR, group_size=1, scale_exp_bias=0,
                swizzle_id=cq.SWZ_NONE, plane_size=[len(raw_blob)],
            ))
            manifest["tensors"].append({
                "name": k, "tid": tid, "layer": lid, "shape": pt_shape, "ggml_dims": ggml_dims,
                "fmt": "F32", "fmt_id": cq.FMT_F32, "fwht": 0, "offset": off, "nbytes": nb,
            })
            return off, nb

        for k in tx_keys:
            emit_one(k, False)
        tx_end = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if tx_end > f.tell():
            f.write(b"\x00" * (tx_end - f.tell()))
        transformer_data_bytes = tx_end - transformer_data_off

        cb_pred_off, cb_pred_bytes = emit_one(cb_pred_k, True)
        cb_succ_off, cb_succ_bytes = emit_one(cb_succ_k, True)

        meta_bytes = json.dumps({
            "source": source_id,
            "source_revision": source_revision,
            "quant_profile": "Q4-RM11-HVX-DF2-W4Q8",
            "scale_exp_bias": cq.CANONICAL_EXP_BIAS,
            "layout_mode": "Q4_LAYOUT_HVX_TILE32",
        }, separators=(",", ":")).encode("utf-8")
        meta_off, meta_len = cq.write_aligned(f, meta_bytes, cq.Q4_ALIGN_PAGE)
        end_pos = cq.align_up(f.tell(), cq.Q4_ALIGN_PAGE)
        if end_pos > f.tell():
            f.write(b"\x00" * (end_pos - f.tell()))
        total_file_bytes = end_pos

        f.seek(tensor_dir_off)
        for d in descs:
            f.write(d)

        mname = model_name.encode("utf-8").ljust(128, b"\x00")[:128]
        qprof = b"Q4-RM11-HVX-DF2-W4Q8-B7".ljust(64, b"\x00")[:64]

        def _pack_df(hcrc: int) -> bytes:
            return struct.pack(
                cq._DF_HDR_FMT,
                cq.Q4_MAGIC_DFLASH2, cq.Q4_FORMAT_VERSION, 4096, cq.DF_FLAG_CODEBOOK_ODIRECT,
                total_file_bytes, hcrc, cq.LAYOUT_HVX_TILE32,
                # 20 uint32 geometry
                5, 2048, 6144, 16, 2, 128, 128, 2048, 2064, 8, 7,
                248320, 248320, 248077, 2, 16, 256, 16, 5, cq.DF_TAP_BLOCK_INPUT,
                # target_layer_ids[8], mrope_sections[4]
                19, 23, 27, 31, 35, 0, 0, 0, 0, 0, 0, 0,
                # rope_theta, rms_norm_eps, attn_scale, output_multiplier, pad_geom[3]
                10000000.0, 1e-6, 1.0 / math.sqrt(128.0), 1.0, 0, 0, 0,
                # Directory & segment offsets
                tensor_dir_off, len(descs),
                transformer_data_off, transformer_data_bytes,
                cb_pred_off, cb_pred_bytes,
                cb_succ_off, cb_succ_bytes,
                cq.FMT_HVX_Q8_G64, 264,
                meta_off, meta_len,
                # Provenance + ScaleAuditStats @ 504 + pad
                mname, qprof, src_sha,
                *audit_acc.pack_tuple(),
                b"\x00" * 3560,
            )

        hdr = _pack_df(cq.crc32_u32(_pack_df(0)))
        assert len(hdr) == 4096
        f.seek(0)
        f.write(hdr)

    manifest["total_bytes"] = total_file_bytes
    manifest["scale_audit"] = audit_acc.to_dict()
    out_sha = cq.sha256_file(out_path).hex()
    manifest["sha256"] = out_sha
    manifest["elapsed_sec"] = round(time.time() - t0, 2)

    with open(out_path + ".json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    with open(out_path + ".sha256", "w", encoding="utf-8") as sf:
        sf.write(f"{out_sha}  {os.path.basename(out_path)}\n")

    sa_tot = manifest["scale_audit"]
    w4_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == "W4"]
    q8_sqnr = [t["sqnr_db"] for t in manifest["tensors"] if t.get("fmt") == "Q8"]
    print(
        f"[DFlash2-HVX] Packed 81 tensors -> {out_path} "
        f"({total_file_bytes:,} B / {total_file_bytes/1e6:.2f} MB in {manifest['elapsed_sec']}s)\n"
        f"  W4 ({len(w4_sqnr)} mats): min={min(w4_sqnr):.3f} dB, mean={sum(w4_sqnr)/len(w4_sqnr):.3f} dB, max={max(w4_sqnr):.3f} dB\n"
        f"  Q8 ({len(q8_sqnr)} mats): min={min(q8_sqnr):.3f} dB, mean={sum(q8_sqnr)/len(q8_sqnr):.3f} dB, max={max(q8_sqnr):.3f} dB\n"
        f"  ScaleAudit: total={sa_tot['total']:,}, nan={sa_tot['nan']}, inf={sa_tot['inf']}, "
        f"ovf={sa_tot['overflow']}, sub={sa_tot['subnormal']}, zero={sa_tot['zero']}\n"
        f"  SHA-256: {out_sha}"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack DFlash2 BF16 safetensors into Q4DF v1 HVX TILE32 W4+Q8 container")
    ap.add_argument("--src", required=True, help="Path to model.safetensors")
    ap.add_argument("--out", required=True, help="Output .q4d file path")
    ap.add_argument("--source-id", default="OceanZ/Qwen4-35B-A3B-DFlash2")
    ap.add_argument("--revision", default="bea668255ea067f610a8a9325f9b6b2b7e9e2f24")
    ap.add_argument("--model-name", default="Qwen4-35B-A3B-DFlash2-OceanZ")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    pack_dflash2_hvx(args.src, args.out, args.source_id, args.revision, args.model_name, torch.device(args.device))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
