#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline packer for RadixArk/Qwen4-35B-A3B-Dflash2 -> dflash2_q8.q4d / dflash2_q4.q4d.

Strictly conforms to include/q4_format.h v1.0 (q4_dflash2_header_t 4,096 B + q4_tensor_desc_t 128 B):
  - Segment 1 (transformer_data_off, 4KB align): fc, hidden_norm, norm, 5 layers (75 tensors),
    and candidate_selector.hidden_projection.
    * 1D norms & 3D dynamic conv base_kernels [2,2,2048] stored as F32 (Q4_LAYOUT_ROW_MAJOR).
    * 2D GEMM weights quantized to Q8_0 (Q4_QT_Q8_0=11) or Q4_0 (Q4_QT_Q4_0=10) in lossless
      128B-aligned SoA Q4_LAYOUT_HVX_PLANAR (Plane 0: fp16 d[nb], Plane 1: qs[nb*qsz])!
  - Segment 2 (codebook_pred_off, 4KB align): candidate_selector.predecessor_codebook [256, 248320]
    in row-contiguous Q4_LAYOUT_GGML_RAW for fast single-row RAM or O_DIRECT lookup!
  - Segment 3 (codebook_succ_off, 4KB align): candidate_selector.successor_codebook   [256, 248320]
    in row-contiguous Q4_LAYOUT_GGML_RAW (Q4_DF_FLAG_CODEBOOK_ODIRECT set).
  - Tensor dims stored in GGML order (dims[0] = innermost K, dims[1] = rows N).
  - Populates IEEE CRC32 for header and every tensor descriptor, plus built-in SoA round-trip &
    SQNR / cosine verification against source BF16 safetensors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_util import GgmlRefLib

Q4_MAGIC_DFLASH2 = 0x46443451   # "Q4DF"
Q4_FORMAT_VERSION = 0x00010000  # 1.0
Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF

# q4_qtype_t values from include/q4_format.h
Q4_QT_F32 = 0
Q4_QT_BF16 = 2
Q4_QT_Q4_0 = 10
Q4_QT_Q8_0 = 11
Q4_QT_IQ4_NL = 27

# q4_layout_mode_t
Q4_LAYOUT_GGML_RAW = 0
Q4_LAYOUT_HVX_PLANAR = 1
Q4_LAYOUT_ROW_MAJOR = 3

# q4_mem_hint_t
Q4_MHINT_DFLASH2 = 4
Q4_MHINT_DF_CODEBOOK = 5

# Flags
Q4_TFLAG_PAGE_ALIGNED = 1 << 4
Q4_TFLAG_ODIRECT_STREAM = 1 << 5
Q4_TFLAG_PROMOTED_F32 = 1 << 6
Q4_DF_FLAG_CODEBOOK_ODIRECT = 1 << 1
Q4_DF_TAP_BLOCK_INPUT = 1

# Exact struct layouts from include/q4_format.h
_DF_HDR_FMT = "<IIIIQII" + "20I8I4Idfff3I" + "QQQQQQQQIIQQ" + "128s64s32s"
assert struct.calcsize(_DF_HDR_FMT) == 504, struct.calcsize(_DF_HDR_FMT)

_TDESC_FMT = "<QQ4I6I6I4I4H4BIb15s"
assert struct.calcsize(_TDESC_FMT) == 128, struct.calcsize(_TDESC_FMT)

QUANT_MAP = {
    "f32":    (Q4_QT_F32,    0,  1,  4),
    "bf16":   (Q4_QT_BF16,   30, 1,  2),
    "q4_0":   (Q4_QT_Q4_0,   2,  32, 18),
    "q8_0":   (Q4_QT_Q8_0,   8,  32, 34),
    "iq4_nl": (Q4_QT_IQ4_NL, 20, 32, 18),
}

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = _REPO_ROOT / "models" / "dflash2"
DEFAULT_OUT_DIR = _REPO_ROOT / "models" / "packed"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def map_df_tensor_id(name: str) -> Tuple[int, int]:
    """Return (q4_tensor_id_t, layer_id) matching include/q4_format.h."""
    static_map = {
        "fc.weight": 100,
        "hidden_norm.weight": 101,
        "norm.weight": 102,
        "candidate_selector.hidden_projection.weight": 118,
        "candidate_selector.predecessor_codebook": 119,
        "candidate_selector.successor_codebook": 120,
    }
    if name in static_map:
        return static_map[name], Q4_LAYER_GLOBAL
    m = re.match(r"^layers\.(\d+)\.(.+)$", name)
    if not m:
        raise ValueError(f"Unrecognized DFlash2 tensor name: {name}")
    lid = int(m.group(1))
    suf = m.group(2)
    layer_map = {
        "input_layernorm.weight": 103,
        "post_attention_layernorm.weight": 104,
        "self_attn.q_proj.weight": 105,
        "self_attn.k_proj.weight": 106,
        "self_attn.v_proj.weight": 107,
        "self_attn.o_proj.weight": 108,
        "self_attn.q_norm.weight": 109,
        "self_attn.k_norm.weight": 110,
        "mlp.gate_proj.weight": 111,
        "mlp.up_proj.weight": 112,
        "mlp.down_proj.weight": 113,
        "attention_conv.base_kernel": 114,
        "attention_conv.kernel_projection.weight": 115,
        "mlp_conv.base_kernel": 116,
        "mlp_conv.kernel_projection.weight": 117,
    }
    if suf not in layer_map:
        raise ValueError(f"Unrecognized DFlash2 layer tensor suffix: {suf}")
    return layer_map[suf], lid


def aos_to_soa_q32(q_raw: np.ndarray, qsz: int) -> Tuple[bytes, List[int], List[int]]:
    """Convert contiguous AoS [nb, 2 + qsz] (Q8_0/Q4_0/IQ4_NL) to 128B-aligned SoA (d, qs)."""
    bs = 2 + qsz
    nb = len(q_raw) // bs
    blk = q_raw.reshape(nb, bs)
    p0 = np.ascontiguousarray(blk[:, :2]).tobytes()
    p1 = np.ascontiguousarray(blk[:, 2:]).tobytes()
    off0 = 0
    off1 = align_up(len(p0), Q4_ALIGN_HVX)
    pad0 = off1 - len(p0)
    payload = p0 + (b"\x00" * pad0) + p1
    end = align_up(len(payload), Q4_ALIGN_HVX)
    if end > len(payload):
        payload += b"\x00" * (end - len(payload))
    return payload, [off0, off1], [len(p0), len(p1)]


def soa_to_aos_q32(payload: bytes, plane_off: List[int], plane_size: List[int], qsz: int) -> np.ndarray:
    nb = plane_size[0] // 2
    d = np.frombuffer(payload, dtype=np.uint8, count=plane_size[0], offset=plane_off[0]).reshape(nb, 2)
    q = np.frombuffer(payload, dtype=np.uint8, count=plane_size[1], offset=plane_off[1]).reshape(nb, qsz)
    out = np.empty((nb, 2 + qsz), dtype=np.uint8)
    out[:, :2] = d
    out[:, 2:] = q
    return out.reshape(-1)


def sha256_file(path: Path) -> bytes:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.digest()


def pack_dflash2(
    model_dir: Path,
    out_path: Path,
    quant: str,
    codebook_quant: str,
    threads: int,
    layout: str = "planar",
) -> Dict[str, object]:
    t0 = time.time()
    st_path = model_dir / "model.safetensors"
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dc = cfg["dflash_config"]
    src_sha = sha256_file(st_path)

    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr_json = json.loads(f.read(hlen).decode("utf-8"))
        hdr_json.pop("__metadata__", None)
        st_data_start = 8 + hlen

    ref = GgmlRefLib()
    q4_proj, ggml_proj, gsz_proj, bb_proj = QUANT_MAP[quant]
    q4_cb, ggml_cb, gsz_cb, bb_cb = QUANT_MAP[codebook_quant]

    all_names = sorted(hdr_json.keys())
    tx_names = [n for n in all_names if "codebook" not in n]
    cb_pred_name = "candidate_selector.predecessor_codebook"
    cb_succ_name = "candidate_selector.successor_codebook"
    ordered_names = tx_names + [cb_pred_name, cb_succ_name]
    assert len(ordered_names) == len(all_names) == 81

    tensor_dir_off = Q4_ALIGN_PAGE
    transformer_data_off = align_up(tensor_dir_off + len(ordered_names) * 128, Q4_ALIGN_PAGE)
    use_planar = (layout == "planar")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    descs: List[bytes] = []
    min_cos_proj = 1.0
    min_cos_cb = 1.0
    worst_name = ""

    with open(st_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write(b"\x00" * transformer_data_off)
        cur = transformer_data_off

        def pad_to(align: int) -> None:
            nonlocal cur
            tgt = align_up(cur, align)
            if tgt > cur:
                fout.write(b"\x00" * (tgt - cur))
                cur = tgt

        def emit_tensor(name: str, is_cb: bool) -> Tuple[int, int]:
            nonlocal cur, min_cos_proj, min_cos_cb, worst_name
            info = hdr_json[name]
            assert info["dtype"] == "BF16"
            pt_shape = list(info["shape"])
            # GGML order reverses PyTorch [N, K] -> [K, N] (and [2, 2, 2048] -> [2048, 2, 2])
            ggml_dims = list(reversed(pt_shape))
            dims4 = (ggml_dims + [0, 0, 0, 0])[:4]
            s, e = info["data_offsets"]
            fin.seek(st_data_start + s)
            raw_bf16 = np.frombuffer(fin.read(e - s), dtype=np.uint16).copy()

            tid, lid = map_df_tensor_id(name)
            tflags = 0
            plane_off = [0] * 6
            plane_size = [0] * 6

            if len(pt_shape) != 2:
                # 1D norms & 3D base_kernels -> exact lossless F32
                dst_q4 = Q4_QT_F32
                lmode = Q4_LAYOUT_ROW_MAJOR
                gsz = 1
                f32 = (raw_bf16.astype(np.uint32) << 16).view(np.float32)
                raw_bytes = f32.tobytes()
                pad_b = align_up(len(raw_bytes), Q4_ALIGN_HVX) - len(raw_bytes)
                payload = raw_bytes + b"\x00" * pad_b
                n_planes = 1
                plane_size[0] = len(raw_bytes)
                tflags |= Q4_TFLAG_PROMOTED_F32
            else:
                n_rows, ne0 = pt_shape[0], pt_shape[1]
                if is_cb:
                    dst_q4, dst_ggml, gsz, bb = q4_cb, ggml_cb, gsz_cb, bb_cb
                else:
                    dst_q4, dst_ggml, gsz, bb = q4_proj, ggml_proj, gsz_proj, bb_proj

                if dst_q4 == Q4_QT_BF16:
                    lmode = Q4_LAYOUT_ROW_MAJOR
                    raw_bytes = raw_bf16.tobytes()
                    payload = raw_bytes + b"\x00" * (align_up(len(raw_bytes), Q4_ALIGN_HVX) - len(raw_bytes))
                    n_planes = 1
                    plane_size[0] = len(raw_bytes)
                elif dst_q4 == Q4_QT_F32:
                    lmode = Q4_LAYOUT_ROW_MAJOR
                    raw_bytes = (raw_bf16.astype(np.uint32) << 16).view(np.float32).tobytes()
                    payload = raw_bytes + b"\x00" * (align_up(len(raw_bytes), Q4_ALIGN_HVX) - len(raw_bytes))
                    n_planes = 1
                    plane_size[0] = len(raw_bytes)
                    tflags |= Q4_TFLAG_PROMOTED_F32
                else:
                    q_arr = ref.quantize_bf16(dst_ggml, raw_bf16, ne0, n_rows, n_threads=threads)
                    if (not is_cb) and use_planar:
                        lmode = Q4_LAYOUT_HVX_PLANAR
                        qsz = bb - 2
                        payload, po, ps = aos_to_soa_q32(q_arr, qsz)
                        n_planes = 2
                        plane_off[0], plane_off[1] = po[0], po[1]
                        plane_size[0], plane_size[1] = ps[0], ps[1]
                        # Bit-exact SoA -> AoS round-trip check!
                        re_aos = soa_to_aos_q32(payload, po, ps, qsz)
                        assert np.array_equal(re_aos, q_arr), f"SoA round-trip failed on {name}"
                    else:
                        # Codebooks stay row-contiguous GGML_RAW for single-page O_DIRECT/RAM row gather
                        lmode = Q4_LAYOUT_GGML_RAW
                        raw_bytes = q_arr.tobytes()
                        align_t = Q4_ALIGN_PAGE if is_cb else Q4_ALIGN_HVX
                        payload = raw_bytes + b"\x00" * (align_up(len(raw_bytes), align_t) - len(raw_bytes))
                        n_planes = 1
                        plane_size[0] = len(raw_bytes)

                    # Verify SQNR vs source BF16 on sample rows
                    sr = min(n_rows, 512)
                    ref_f32 = (raw_bf16[: sr * ne0].astype(np.uint32) << 16).view(np.float32)
                    rb = ref.row_bytes(dst_ggml, ne0)
                    deq_f32 = ref.dequant_rows(dst_ggml, q_arr[: sr * rb], ne0, sr).ravel()
                    assert np.all(np.isfinite(deq_f32)), f"Non-finite in {name}"
                    cos = float(np.dot(ref_f32, deq_f32) / (np.linalg.norm(ref_f32) * np.linalg.norm(deq_f32) + 1e-30))
                    if is_cb:
                        min_cos_cb = min(min_cos_cb, cos)
                    elif cos < min_cos_proj:
                        min_cos_proj = cos
                        worst_name = name

            if is_cb:
                pad_to(Q4_ALIGN_PAGE)
                tflags |= Q4_TFLAG_PAGE_ALIGNED | Q4_TFLAG_ODIRECT_STREAM
                rhint = Q4_MHINT_DF_CODEBOOK
            else:
                pad_to(Q4_ALIGN_HVX)
                rhint = Q4_MHINT_DFLASH2

            foff = cur
            fout.write(payload)
            cur += len(payload)
            crc = zlib.crc32(payload) & 0xFFFFFFFF

            desc = struct.pack(
                _TDESC_FMT,
                foff,
                len(payload),
                dims4[0], dims4[1], dims4[2], dims4[3],
                *plane_off,
                *plane_size,
                tflags,
                0,          # fwht_seed
                crc,
                rhint,
                tid,
                lid,
                dst_q4,
                0,          # fwht_block_size
                lmode,
                len(pt_shape),
                n_planes,
                0,          # scale_dtype = Q4_SCALE_FP16
                gsz,
                0,          # scale_exp_bias
                b"\x00" * 15,
            )
            descs.append(desc)
            return foff, len(payload)

        for name in tx_names:
            emit_tensor(name, False)
        pad_to(Q4_ALIGN_PAGE)
        transformer_data_bytes = cur - transformer_data_off

        cb_pred_off, cb_pred_bytes = emit_tensor(cb_pred_name, True)
        pad_to(Q4_ALIGN_PAGE)
        cb_succ_off, cb_succ_bytes = emit_tensor(cb_succ_name, True)
        pad_to(Q4_ALIGN_PAGE)
        total_file_bytes = cur

        tids = list(dc["target_layer_ids"])
        tids8 = (tids + [0] * 8)[:8]
        cb_row_bytes = ref.row_bytes(ggml_cb, int(dc["selector_rank"]))
        qprof = f"DFlash2-{quant.upper()}-cb{codebook_quant.upper()}-{layout}"

        hdr_prefix = struct.pack(
            _DF_HDR_FMT,
            Q4_MAGIC_DFLASH2,
            Q4_FORMAT_VERSION,
            Q4_ALIGN_PAGE,
            Q4_DF_FLAG_CODEBOOK_ODIRECT,
            total_file_bytes,
            0,  # header_crc32 placeholder
            Q4_LAYOUT_HVX_PLANAR if use_planar else Q4_LAYOUT_GGML_RAW,
            int(cfg["num_hidden_layers"]),
            int(cfg["hidden_size"]),
            int(cfg["intermediate_size"]),
            int(cfg["num_attention_heads"]),
            int(cfg["num_key_value_heads"]),
            int(cfg["head_dim"]),
            int(cfg["head_dim"]),  # rotary_dim (partial_rotary_factor=1.0)
            int(cfg["sliding_window"]),
            int(cfg["sliding_window"]) + 16,  # ring_capacity = 2064
            int(cfg["block_size"]),
            int(cfg["block_size"]) - 1,
            int(cfg["vocab_size"]),
            int(cfg.get("draft_vocab_size", cfg["vocab_size"])),
            int(dc["mask_token_id"]),
            int(dc["conv_kernel_size"]),
            int(dc["conv_group_size"]),
            int(dc["selector_rank"]),
            int(dc["selector_top_k"]),
            len(tids),
            Q4_DF_TAP_BLOCK_INPUT,
            *tids8,
            0, 0, 0, 0,  # mrope_sections
            float(cfg["rope_theta"]),
            float(cfg["rms_norm_eps"]),
            1.0 / math.sqrt(float(cfg["head_dim"])),
            float(dc.get("output_multiplier", 1.0)),
            0, 0, 0,     # pad_geom
            tensor_dir_off,
            len(descs),
            transformer_data_off,
            transformer_data_bytes,
            cb_pred_off,
            cb_pred_bytes,
            cb_succ_off,
            cb_succ_bytes,
            q4_cb,
            cb_row_bytes,
            0, 0,        # meta_json
            b"Qwen4-35B-A3B-Dflash2",
            qprof.encode("utf-8"),
            src_sha,
        )
        hdr_page = bytearray(hdr_prefix + b"\x00" * (Q4_ALIGN_PAGE - len(hdr_prefix)))
        hcrc = zlib.crc32(hdr_page) & 0xFFFFFFFF
        struct.pack_into("<I", hdr_page, 24, hcrc)

        fout.seek(0)
        fout.write(hdr_page)
        fout.seek(tensor_dir_off)
        for d in descs:
            fout.write(d)

    out_sha = sha256_file(out_path).hex()
    dt = time.time() - t0
    print(
        f"Packed {out_path.name} (q4_format.h v1.0, {layout}): {total_file_bytes:,} B ({total_file_bytes/1048576:.2f} MiB) | "
        f"tx={transformer_data_bytes/1048576:.2f} MiB cb=2x{cb_pred_bytes/1048576:.2f} MiB | "
        f"proj={quant} (min_cos={min_cos_proj:.6f} on {worst_name}) cb={codebook_quant} (min_cos={min_cos_cb:.6f}) | "
        f"crc=0x{hcrc:08x} | {dt:.2f}s | sha256={out_sha}"
    )
    return {"path": str(out_path), "bytes": total_file_bytes, "sha256": out_sha, "header_crc32": hcrc}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quant", choices=["q8_0", "q4_0", "iq4_nl", "bf16", "both"], default="both")
    ap.add_argument("--codebook-quant", choices=["same", "q8_0", "q4_0", "iq4_nl", "bf16"], default="same")
    ap.add_argument("--layout", choices=["planar", "raw"], default="planar")
    ap.add_argument("--threads", type=int, default=14)
    args = ap.parse_args()

    if args.quant == "both":
        cb8 = "q8_0" if args.codebook_quant == "same" else args.codebook_quant
        cb4 = "q4_0" if args.codebook_quant == "same" else args.codebook_quant
        pack_dflash2(args.model_dir, DEFAULT_OUT_DIR / "dflash2_q8.q4d", "q8_0", cb8, args.threads, args.layout)
        pack_dflash2(args.model_dir, DEFAULT_OUT_DIR / "dflash2_q4.q4d", "q4_0", cb4, args.threads, args.layout)
    else:
        cb = args.quant if args.codebook_quant == "same" else args.codebook_quant
        out = args.out or (DEFAULT_OUT_DIR / f"dflash2_{args.quant}.q4d")
        pack_dflash2(args.model_dir, out, args.quant, cb, args.threads, args.layout)


if __name__ == "__main__":
    main()
