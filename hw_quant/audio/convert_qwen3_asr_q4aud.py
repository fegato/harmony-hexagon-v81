#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/audio/convert_qwen3_asr_q4aud.py
=========================================

Offline Apache-2.0 converter packing `Qwen/Qwen3-ASR-0.6B` (18L AuT Conv2D +
Transformer Audio Encoder + 28L Qwen3-0.6B GQA/RoPE/SwiGLU Decoder) into the
canonical Harmony `Q4AU` v1 binary container (`.q4aud`, `model_kind = 1`) matching
`src_audio/q4_audio_format.h` and `src_audio/q4_asr_qwen3.c` byte-for-byte.

Supports:
  - Converting a real local HuggingFace `Qwen/Qwen3-ASR-0.6B` directory
    (`config.json`, `model.safetensors` or sharded `*.safetensors`, `tokenizer.json` / `vocab.json`).
  - Quantization profiles:
      * `q4_0` (default, ~390-440 MB): `Q4_0_g32` on 2D encoder/decoder linears & tied embeddings,
        `F32` on 1D norms/biases and 4D Conv2D stems.
      * `q4_q8` (~470 MB): `Q4_0_g32` on decoder linears, `Q8_0_g32` on encoder linears & embeddings.
      * `q8_0` (~760 MB): `Q8_0_g32` on all 2D linears & embeddings, `F32` on norms/biases/convs.
      * `f16` / `f32`: unquantized reference packs.
  - `--synthetic-mini`: generates a tiny valid `Q4AU` v1 ASR pack for fast unit/CI verification.
  - `--dry-run`: prints exact planned tensor mapping & projected `.q4aud` byte footprint without weights.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import q4aud_io as qio  # noqa: E402

DEFAULT_ASR_META: Dict[str, Any] = {
    "model_id": "Qwen/Qwen3-ASR-0.6B",
    "license": "Apache-2.0",
    "sample_rate": 16000,
    "n_mel_bins": 128,
    "n_fft": 400,
    "hop_length": 160,
    "enc_layers": 18,
    "enc_d_model": 896,
    "enc_heads": 14,
    "enc_ffn": 3584,
    "enc_downsample_hidden": 480,
    "dec_layers": 28,
    "dec_hidden": 1024,
    "dec_inter": 3072,
    "dec_heads": 16,
    "dec_kv_heads": 8,
    "dec_head_dim": 128,
    "vocab_size": 151936,
    "rope_theta": 1000000.0,
    "rms_eps": 1e-6,
    "bos_id": 151644,
    "eos_id": 151645,
    "max_new_tokens": 256,
    "tie_word_embeddings": True,
}

_ENC_LAYER_RE = re.compile(r"^(?:thinker\.)?audio_tower\.layers\.(\d+)\.(.+)$")
_DEC_LAYER_RE = re.compile(r"^(?:thinker\.)?model\.layers\.(\d+)\.(.+)$")


def map_hf_qwen3_asr_name(hf_name: str) -> Optional[str]:
    """
    Map HuggingFace `Qwen/Qwen3-ASR-0.6B` tensor names to exact canonical `Q4AU` v1 names
    expected by `src_audio/q4_asr_qwen3.c` (all <= 63 UTF-8 bytes).
    """
    s = hf_name
    if s.startswith("thinker."):
        s_short = s[len("thinker.") :]
    else:
        s_short = s

    # Already canonical
    if s.startswith(("enc.", "dec.")):
        return s

    # Audio tower stem & post-projector
    direct_enc = {
        "audio_tower.conv2d1.weight": "enc.conv0.weight",
        "audio_tower.conv2d1.bias": "enc.conv0.bias",
        "audio_tower.conv2d2.weight": "enc.conv1.weight",
        "audio_tower.conv2d2.bias": "enc.conv1.bias",
        "audio_tower.conv2d3.weight": "enc.conv2.weight",
        "audio_tower.conv2d3.bias": "enc.conv2.bias",
        "audio_tower.conv_out.weight": "enc.conv_out.weight",
        "audio_tower.conv_out.bias": "enc.conv_out.bias",
        "audio_tower.ln_post.weight": "enc.ln_post.weight",
        "audio_tower.ln_post.bias": "enc.ln_post.bias",
        "audio_tower.proj1.weight": "enc.proj1.weight",
        "audio_tower.proj1.bias": "enc.proj1.bias",
        "audio_tower.proj2.weight": "enc.proj2.weight",
        "audio_tower.proj2.bias": "enc.proj2.bias",
    }
    if s_short in direct_enc:
        return direct_enc[s_short]

    m_enc = _ENC_LAYER_RE.match(hf_name)
    if m_enc:
        li, rest = m_enc.group(1), m_enc.group(2)
        enc_sub = {
            "self_attn_layer_norm.weight": "ln1.weight",
            "self_attn_layer_norm.bias": "ln1.bias",
            "self_attn.q_proj.weight": "q_proj.weight",
            "self_attn.q_proj.bias": "q_proj.bias",
            "self_attn.k_proj.weight": "k_proj.weight",
            "self_attn.k_proj.bias": "k_proj.bias",
            "self_attn.v_proj.weight": "v_proj.weight",
            "self_attn.v_proj.bias": "v_proj.bias",
            "self_attn.out_proj.weight": "o_proj.weight",
            "self_attn.out_proj.bias": "o_proj.bias",
            "final_layer_norm.weight": "ln2.weight",
            "final_layer_norm.bias": "ln2.bias",
            "fc1.weight": "fc1.weight",
            "fc1.bias": "fc1.bias",
            "fc2.weight": "fc2.weight",
            "fc2.bias": "fc2.bias",
        }
        if rest in enc_sub:
            return f"enc.layers.{li}.{enc_sub[rest]}"

    # Qwen3-0.6B decoder embeddings / head / norm
    direct_dec = {
        "model.embed_tokens.weight": "dec.embed_tokens.weight",
        "lm_head.weight": "dec.lm_head.weight",
        "model.norm.weight": "dec.norm.weight",
    }
    if s_short in direct_dec:
        return direct_dec[s_short]

    m_dec = _DEC_LAYER_RE.match(hf_name)
    if m_dec:
        li, rest = m_dec.group(1), m_dec.group(2)
        dec_sub = {
            "input_layernorm.weight": "input_norm.weight",
            "post_attention_layernorm.weight": "post_norm.weight",
            "self_attn.q_proj.weight": "q_proj.weight",
            "self_attn.k_proj.weight": "k_proj.weight",
            "self_attn.v_proj.weight": "v_proj.weight",
            "self_attn.o_proj.weight": "o_proj.weight",
            "self_attn.q_norm.weight": "q_norm.weight",
            "self_attn.k_norm.weight": "k_norm.weight",
            "mlp.gate_proj.weight": "gate_proj.weight",
            "mlp.up_proj.weight": "up_proj.weight",
            "mlp.down_proj.weight": "down_proj.weight",
        }
        if rest in dec_sub:
            return f"dec.layers.{li}.{dec_sub[rest]}"

    return None


def select_asr_qtype(canon_name: str, shape: Sequence[int], profile: str) -> int:
    """Choose canonical `Q4AU` qtype per tensor matching precision/size budget."""
    # 1D norms/biases & small 4D Conv2D kernels stay lossless F32
    if len(shape) != 2 or canon_name.endswith(".bias") or "norm" in canon_name:
        return qio.QT_F32
    if profile == "f32":
        return qio.QT_F32
    if profile == "f16":
        return qio.QT_F16
    if profile == "q8_0":
        return qio.QT_Q8_0_G32
    if profile == "q4_q8":
        if canon_name.startswith("enc.") or canon_name in ("dec.embed_tokens.weight", "dec.lm_head.weight"):
            return qio.QT_Q8_0_G32
        return qio.QT_Q4_0_G32
    if profile == "q4_0":
        # Keep tiny projector weights Q8_0 for acoustic-to-LLM fidelity; 2D backbone & tied embed Q4_0 (~395 MB)
        if canon_name in ("enc.proj1.weight", "enc.proj2.weight"):
            return qio.QT_Q8_0_G32
        return qio.QT_Q4_0_G32
    raise ValueError(f"Unsupported ASR quant profile: {profile!r}")


def parse_hf_asr_config(model_dir: Path) -> Dict[str, Any]:
    cfg_path = model_dir / "config.json"
    meta = dict(DEFAULT_ASR_META)
    if not cfg_path.is_file():
        return meta
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = raw.get("thinker_config", raw)
    ac = tc.get("audio_config", {})
    xc = tc.get("text_config", {})
    meta.update({
        "n_mel_bins": int(ac.get("num_mel_bins", meta["n_mel_bins"])),
        "enc_layers": int(ac.get("encoder_layers", ac.get("num_hidden_layers", meta["enc_layers"]))),
        "enc_d_model": int(ac.get("d_model", meta["enc_d_model"])),
        "enc_heads": int(ac.get("encoder_attention_heads", meta["enc_heads"])),
        "enc_ffn": int(ac.get("encoder_ffn_dim", meta["enc_ffn"])),
        "enc_downsample_hidden": int(ac.get("downsample_hidden_size", meta["enc_downsample_hidden"])),
        "dec_layers": int(xc.get("num_hidden_layers", meta["dec_layers"])),
        "dec_hidden": int(xc.get("hidden_size", meta["dec_hidden"])),
        "dec_inter": int(xc.get("intermediate_size", meta["dec_inter"])),
        "dec_heads": int(xc.get("num_attention_heads", meta["dec_heads"])),
        "dec_kv_heads": int(xc.get("num_key_value_heads", meta["dec_kv_heads"])),
        "dec_head_dim": int(xc.get("head_dim", meta["dec_head_dim"])),
        "vocab_size": int(xc.get("vocab_size", meta["vocab_size"])),
        "rope_theta": float(xc.get("rope_theta", meta["rope_theta"])),
        "rms_eps": float(xc.get("rms_norm_eps", meta["rms_eps"])),
        "tie_word_embeddings": bool(xc.get("tie_word_embeddings", True)),
    })
    return meta


def extract_hf_asr_vocab_bytes(model_dir: Path, vocab_size: int) -> bytes:
    """Extract ordered UTF-8 JSON array `["tok0", "tok1", ...]` for `asr_vocab_load`."""
    tok_json = model_dir / "tokenizer.json"
    vocab_json = model_dir / "vocab.json"
    id_to_piece: Dict[int, str] = {}

    if tok_json.is_file():
        obj = json.loads(tok_json.read_text(encoding="utf-8"))
        vmap = obj.get("model", {}).get("vocab", {})
        for tok, idx in vmap.items():
            id_to_piece[int(idx)] = str(tok)
        for added in obj.get("added_tokens", []):
            if "id" in added and "content" in added:
                id_to_piece[int(added["id"])] = str(added["content"])
    elif vocab_json.is_file():
        vmap = json.loads(vocab_json.read_text(encoding="utf-8"))
        for tok, idx in vmap.items():
            id_to_piece[int(idx)] = str(tok)

    if not id_to_piece:
        return b""
    n_tot = max(int(vocab_size), max(id_to_piece.keys()) + 1)
    arr = [id_to_piece.get(i, "") for i in range(n_tot)]
    return json.dumps(arr, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _load_hf_state_dict(model_dir: Path) -> Dict[str, np.ndarray]:
    from safetensors import safe_open  # noqa: WPS433

    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    out: Dict[str, np.ndarray] = {}
    for st_p in st_files:
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k).float().numpy()
    return out


def convert_qwen3_asr_state_dict(
    state_dict: Mapping[str, np.ndarray],
    out_path: Path,
    *,
    meta: Mapping[str, Any],
    vocab_bytes: bytes = b"",
    profile: str = "q4_0",
    omit_tied_lm_head: bool = True,
) -> Dict[str, Any]:
    """Pack a Qwen3-ASR state dict (HF or canonical names) into `Q4AU` v1 `.q4aud`."""
    mapped: Dict[str, np.ndarray] = {}
    skipped: List[str] = []
    for k, arr in state_dict.items():
        ck = map_hf_qwen3_asr_name(k)
        if ck is None:
            skipped.append(k)
            continue
        mapped[ck] = np.ascontiguousarray(arr, dtype=np.float32)

    # Deduplicate tied lm_head if identical to embed_tokens (q4_asr_qwen3.c falls back to dec.embed_tokens.weight!)
    tied_deduped = False
    if (
        omit_tied_lm_head
        and bool(meta.get("tie_word_embeddings", True))
        and "dec.embed_tokens.weight" in mapped
        and "dec.lm_head.weight" in mapped
    ):
        if mapped["dec.embed_tokens.weight"].shape == mapped["dec.lm_head.weight"].shape:
            if float(np.max(np.abs(mapped["dec.embed_tokens.weight"] - mapped["dec.lm_head.weight"]))) < 1e-6:
                del mapped["dec.lm_head.weight"]
                tied_deduped = True

    tensors: List[Tuple[str, np.ndarray, int]] = []
    for ck in sorted(mapped.keys()):
        arr = mapped[ck]
        qt = select_asr_qtype(ck, arr.shape, profile)
        tensors.append((ck, arr, qt))

    meta_out = dict(meta)
    meta_out["quant_profile"] = profile
    meta_out["tied_lm_head_deduped"] = tied_deduped

    rep = qio.write_q4aud(
        out_path,
        model_kind=qio.MODEL_KIND_QWEN3_ASR_06B,
        sample_rate=int(meta_out.get("sample_rate", 16000)),
        n_mel_bins=int(meta_out.get("n_mel_bins", 128)),
        n_fft=int(meta_out.get("n_fft", 400)),
        hop_length=int(meta_out.get("hop_length", 160)),
        tensors=tensors,
        meta_dict=meta_out,
        vocab_bytes=vocab_bytes,
        flags=qio.FLAG_HAS_SHA256 | qio.FLAG_COMMERCIAL_OK | qio.FLAG_BILINGUAL_AR_EN,
    )
    rep["skipped_hf_keys"] = skipped
    rep["tied_lm_head_deduped"] = tied_deduped
    return rep


def build_synthetic_mini_qwen3_asr(seed: int = 2026) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], bytes]:
    """Create a tiny valid Qwen3-ASR-0.6B-compatible model (1L enc + 1L dec) for unit tests."""
    rng = np.random.default_rng(seed)
    c_conv = 16
    d_enc = 32
    ffn_enc = 64
    d_dec = 32
    inter_dec = 64
    n_mel = 16
    vocab_pieces = ["<pad>", "<bos>", "<eos>", "hello", " world", " مرحبا", " بالعالم", " test"]
    v_sz = len(vocab_pieces)

    def _w(shape: Tuple[int, ...], scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    sd: Dict[str, np.ndarray] = {
        "thinker.audio_tower.conv2d1.weight": _w((c_conv, 1, 3, 3)),
        "thinker.audio_tower.conv2d1.bias": np.zeros((c_conv,), dtype=np.float32),
        "thinker.audio_tower.conv2d2.weight": _w((c_conv, c_conv, 3, 3)),
        "thinker.audio_tower.conv2d2.bias": np.zeros((c_conv,), dtype=np.float32),
        "thinker.audio_tower.conv2d3.weight": _w((c_conv, c_conv, 3, 3)),
        "thinker.audio_tower.conv2d3.bias": np.zeros((c_conv,), dtype=np.float32),
        "thinker.audio_tower.conv_out.weight": _w((d_enc, c_conv * (n_mel // 8))),
        "thinker.audio_tower.layers.0.self_attn_layer_norm.weight": np.ones((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.self_attn_layer_norm.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.self_attn.q_proj.weight": _w((d_enc, d_enc)),
        "thinker.audio_tower.layers.0.self_attn.q_proj.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.self_attn.k_proj.weight": _w((d_enc, d_enc)),
        "thinker.audio_tower.layers.0.self_attn.k_proj.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.self_attn.v_proj.weight": _w((d_enc, d_enc)),
        "thinker.audio_tower.layers.0.self_attn.v_proj.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.self_attn.out_proj.weight": _w((d_enc, d_enc)),
        "thinker.audio_tower.layers.0.self_attn.out_proj.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.final_layer_norm.weight": np.ones((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.final_layer_norm.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.fc1.weight": _w((ffn_enc, d_enc)),
        "thinker.audio_tower.layers.0.fc1.bias": np.zeros((ffn_enc,), dtype=np.float32),
        "thinker.audio_tower.layers.0.fc2.weight": _w((d_enc, ffn_enc)),
        "thinker.audio_tower.layers.0.fc2.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.ln_post.weight": np.ones((d_enc,), dtype=np.float32),
        "thinker.audio_tower.ln_post.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.proj1.weight": _w((d_enc, d_enc)),
        "thinker.audio_tower.proj1.bias": np.zeros((d_enc,), dtype=np.float32),
        "thinker.audio_tower.proj2.weight": _w((d_dec, d_enc)),
        "thinker.audio_tower.proj2.bias": np.zeros((d_dec,), dtype=np.float32),
        "thinker.model.embed_tokens.weight": _w((v_sz, d_dec)),
        "thinker.model.norm.weight": np.ones((d_dec,), dtype=np.float32),
        "thinker.model.layers.0.input_layernorm.weight": np.ones((d_dec,), dtype=np.float32),
        "thinker.model.layers.0.post_attention_layernorm.weight": np.ones((d_dec,), dtype=np.float32),
        "thinker.model.layers.0.self_attn.q_proj.weight": _w((d_dec, d_dec)),
        "thinker.model.layers.0.self_attn.k_proj.weight": _w((d_dec // 2, d_dec)),
        "thinker.model.layers.0.self_attn.v_proj.weight": _w((d_dec // 2, d_dec)),
        "thinker.model.layers.0.self_attn.o_proj.weight": _w((d_dec, d_dec)),
        "thinker.model.layers.0.self_attn.q_norm.weight": np.ones((8,), dtype=np.float32),
        "thinker.model.layers.0.self_attn.k_norm.weight": np.ones((8,), dtype=np.float32),
        "thinker.model.layers.0.mlp.gate_proj.weight": _w((inter_dec, d_dec)),
        "thinker.model.layers.0.mlp.up_proj.weight": _w((inter_dec, d_dec)),
        "thinker.model.layers.0.mlp.down_proj.weight": _w((d_dec, inter_dec)),
    }
    sd["thinker.lm_head.weight"] = sd["thinker.model.embed_tokens.weight"].copy()

    meta = {
        **DEFAULT_ASR_META,
        "n_mel_bins": n_mel,
        "enc_layers": 1,
        "enc_d_model": d_enc,
        "enc_heads": 4,
        "enc_ffn": ffn_enc,
        "enc_downsample_hidden": c_conv,
        "dec_layers": 1,
        "dec_hidden": d_dec,
        "dec_inter": inter_dec,
        "dec_heads": 4,
        "dec_kv_heads": 2,
        "dec_head_dim": 8,
        "vocab_size": v_sz,
        "bos_id": 1,
        "eos_id": 2,
        "max_new_tokens": 16,
    }
    vocab_b = json.dumps(vocab_pieces, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sd, meta, vocab_b


def estimate_full_qwen3_asr_bytes(profile: str = "q4_0") -> Dict[str, Any]:
    """Compute exact projected byte size of full Qwen/Qwen3-ASR-0.6B (`611` tied tensors)."""
    shapes: List[Tuple[str, Tuple[int, ...]]] = [
        ("enc.conv0.weight", (480, 1, 3, 3)), ("enc.conv0.bias", (480,)),
        ("enc.conv1.weight", (480, 480, 3, 3)), ("enc.conv1.bias", (480,)),
        ("enc.conv2.weight", (480, 480, 3, 3)), ("enc.conv2.bias", (480,)),
        ("enc.conv_out.weight", (896, 7680)),
        ("enc.ln_post.weight", (896,)), ("enc.ln_post.bias", (896,)),
        ("enc.proj1.weight", (896, 896)), ("enc.proj1.bias", (896,)),
        ("enc.proj2.weight", (1024, 896)), ("enc.proj2.bias", (1024,)),
        ("dec.embed_tokens.weight", (151936, 1024)),
        ("dec.norm.weight", (1024,)),
    ]
    for l in range(18):
        shapes.extend([
            (f"enc.layers.{l}.ln1.weight", (896,)), (f"enc.layers.{l}.ln1.bias", (896,)),
            (f"enc.layers.{l}.q_proj.weight", (896, 896)), (f"enc.layers.{l}.q_proj.bias", (896,)),
            (f"enc.layers.{l}.k_proj.weight", (896, 896)), (f"enc.layers.{l}.k_proj.bias", (896,)),
            (f"enc.layers.{l}.v_proj.weight", (896, 896)), (f"enc.layers.{l}.v_proj.bias", (896,)),
            (f"enc.layers.{l}.o_proj.weight", (896, 896)), (f"enc.layers.{l}.o_proj.bias", (896,)),
            (f"enc.layers.{l}.ln2.weight", (896,)), (f"enc.layers.{l}.ln2.bias", (896,)),
            (f"enc.layers.{l}.fc1.weight", (3584, 896)), (f"enc.layers.{l}.fc1.bias", (3584,)),
            (f"enc.layers.{l}.fc2.weight", (896, 3584)), (f"enc.layers.{l}.fc2.bias", (896,)),
        ])
    for l in range(28):
        shapes.extend([
            (f"dec.layers.{l}.input_norm.weight", (1024,)),
            (f"dec.layers.{l}.post_norm.weight", (1024,)),
            (f"dec.layers.{l}.q_proj.weight", (2048, 1024)),
            (f"dec.layers.{l}.k_proj.weight", (1024, 1024)),
            (f"dec.layers.{l}.v_proj.weight", (1024, 1024)),
            (f"dec.layers.{l}.o_proj.weight", (1024, 2048)),
            (f"dec.layers.{l}.q_norm.weight", (128,)),
            (f"dec.layers.{l}.k_norm.weight", (128,)),
            (f"dec.layers.{l}.gate_proj.weight", (3072, 1024)),
            (f"dec.layers.{l}.up_proj.weight", (3072, 1024)),
            (f"dec.layers.{l}.down_proj.weight", (1024, 3072)),
        ])
    tot_b = 128 + len(shapes) * 128
    for nm, sh in shapes:
        qt = select_asr_qtype(nm, sh, profile)
        tot_b += qio.align_up(qio.expected_tensor_bytes(qt, sh), 64)
    return {
        "profile": profile,
        "n_tensors_tied": len(shapes),
        "projected_bytes": tot_b,
        "projected_mib": round(tot_b / (1024.0 ** 2), 2),
        "projected_mb_decimal": round(tot_b / 1e6, 2),
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Convert Qwen/Qwen3-ASR-0.6B (Apache-2.0) to canonical Harmony Q4AU v1 (.q4aud)."
    )
    ap.add_argument("--model-dir", type=Path, default=None, help="Local HF Qwen/Qwen3-ASR-0.6B directory")
    ap.add_argument("--out", type=Path, default=Path("qwen3_asr_06b_q4_0.q4aud"), help="Output .q4aud path")
    ap.add_argument("--profile", choices=("q4_0", "q4_q8", "q8_0", "f16", "f32"), default="q4_0")
    ap.add_argument("--keep-tied-lm-head", action="store_true", help="Do not deduplicate tied dec.lm_head.weight")
    ap.add_argument("--synthetic-mini", action="store_true", help="Pack a synthetic mini ASR .q4aud for CI/unit tests")
    ap.add_argument("--dry-run", action="store_true", help="Print projected full Qwen3-ASR-0.6B .q4aud byte budget and exit")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.dry_run:
        plan = {
            "mode": "dry_run",
            "model_kind": qio.MODEL_KIND_QWEN3_ASR_06B,
            "defaults": DEFAULT_ASR_META,
            "projected_sizes": {p: estimate_full_qwen3_asr_bytes(p) for p in ("q4_0", "q4_q8", "q8_0")},
        }
        print(json.dumps(plan, indent=2))
        return 0

    if args.synthetic_mini:
        sd, meta, vocab_b = build_synthetic_mini_qwen3_asr()
    else:
        if args.model_dir is None:
            ap.error("--model-dir is required unless --synthetic-mini or --dry-run is specified")
        meta = parse_hf_asr_config(args.model_dir)
        vocab_b = extract_hf_asr_vocab_bytes(args.model_dir, int(meta["vocab_size"]))
        sd = _load_hf_state_dict(args.model_dir)

    rep = convert_qwen3_asr_state_dict(
        sd,
        args.out,
        meta=meta,
        vocab_bytes=vocab_b,
        profile=args.profile,
        omit_tied_lm_head=not args.keep_tied_lm_head,
    )
    rep_path = Path(str(args.out) + ".json")
    rep_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "tensors"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
