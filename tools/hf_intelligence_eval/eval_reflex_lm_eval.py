#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_reflex_lm_eval.py — Official EleutherAI lm-evaluation-harness side-by-side
benchmark comparing upstream `Qwen/Qwen3.5-0.8B` (FP32) against exact shipped
Harmony `qwen35_0.8b_reflex_v1.q4rf` (W4/Q8 + 65,536 Arabic-pinned vocab).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import lm_eval
import numpy as np
import torch
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "hw_quant" / "reflex"))
import pack_qwen35_q4rf as qrf  # noqa: E402

TASKS_FULL = [
    "arc_challenge",
    "include_base_44_arabic",
    "arabic_mt_arc_challenge",
    "arabic_leaderboard_alghafa_meta_ar_msa",
    "arabic_leaderboard_alghafa_meta_ar_dialects",
]
TASKS_LARGE = ["mmlu", "arabic_leaderboard_arabic_mmlu"]


def load_q4rf_parsed(path: Path):
    raw = path.read_bytes()
    vals = struct.unpack_from(qrf.HEADER_PREFIX_FMT, raw, 0)
    (
        magic, _ver, _hb, flags, num_layers, hidden_size, intermediate_size, vocab_size, pruned_vocab_size,
        _max_ctx, _gq, _gkv, _ghd, _rrd, _rth, _eps, _gk, _gv, _gkd, _gvd, _gck, full_attn_interval,
        gqa_layer_mask, _bos, _eos, pad_id, _res_tok, tensor_count, _res_cnt, tensor_table_off,
        vocab_map_off, _data_off, _tot, _sha, arch_name, _lic, quant_profile,
    ) = vals
    assert magic == qrf.Q4_RF_MAGIC
    hdr = {
        "flags": flags,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "pruned_vocab_size": pruned_vocab_size,
        "gqa_layer_mask": gqa_layer_mask,
        "full_attn_interval": full_attn_interval,
        "pad_id": pad_id,
        "arch_name": arch_name.split(b"\x00", 1)[0].decode("utf-8", "replace"),
        "quant_profile": quant_profile.split(b"\x00", 1)[0].decode("utf-8", "replace"),
    }
    vmap = (
        np.frombuffer(raw, dtype="<u4", count=pruned_vocab_size, offset=vocab_map_off).copy()
        if (flags & qrf.Q4_RF_FLAG_PRUNED_VOCAB_MAP)
        else None
    )
    tensors = {}
    for i in range(tensor_count):
        off = tensor_table_off + i * qrf.TENSOR_DESC_BYTES
        role_id, layer_id, qtype, _tf, rows, cols, file_off, byte_size, _tcrc = struct.unpack_from(qrf.TENSOR_DESC_FMT, raw, off)[:9]
        tensors[(role_id, layer_id)] = (qtype, qrf.dequantize_q4rf_tensor(qtype, memoryview(raw)[file_off : file_off + byte_size], rows, cols))
    return hdr, vmap, tensors


def apply_q4rf_weights_to_hf(model, hdr, vmap, tensors, device: str):
    sd = model.state_dict()
    pfx = next(c for c in ("model.language_model.", "model.", "") if f"{c}embed_tokens.weight" in sd)
    rmsnorm_plus_one = bool(hdr["flags"] & qrf.Q4_RF_FLAG_RMSNORM_PLUS_ONE)
    tied = bool(hdr["flags"] & qrf.Q4_RF_FLAG_TIED_EMBED)
    vocab_size, H = hdr["vocab_size"], hdr["hidden_size"]

    def set_param(key: str, np_arr: np.ndarray):
        sd[key].copy_(torch.from_numpy(np_arr).to(dtype=sd[key].dtype))

    _, emb_q = tensors[(qrf.Q4_RF_ROLE_TOKEN_EMBD, -1)]
    if vmap is not None:
        hits = np.where(vmap == hdr["pad_id"])[0]
        oov_idx = int(hits[0]) if len(hits) else 0
        full_emb = np.broadcast_to(emb_q[oov_idx : oov_idx + 1], (vocab_size, H)).copy()
        full_emb[vmap] = emb_q
    else:
        full_emb = emb_q
    set_param(f"{pfx}embed_tokens.weight", full_emb)
    out_norm_v = tensors[(qrf.Q4_RF_ROLE_OUTPUT_NORM, -1)][1].reshape(-1)
    set_param(f"{pfx}norm.weight", out_norm_v if rmsnorm_plus_one else (out_norm_v - 1.0))

    lm_key = "lm_head.weight" if "lm_head.weight" in sd else f"{pfx}lm_head.weight"
    if lm_key in sd:
        head_q = emb_q if tied else tensors[(qrf.Q4_RF_ROLE_LM_HEAD, -1)][1]
        if vmap is not None:
            full_head = np.zeros((vocab_size, H), dtype=np.float32)
            full_head[vmap] = head_q
        else:
            full_head = head_q
        set_param(lm_key, full_head)

    for l in range(hdr["num_layers"]):
        lp = f"{pfx}layers.{l}."
        is_gqa = qrf.layer_is_gqa(l, hdr["gqa_layer_mask"], hdr["full_attn_interval"])

        def _n(role):
            v = tensors[(role, l)][1].reshape(-1)
            return v if rmsnorm_plus_one else (v - 1.0)

        set_param(f"{lp}input_layernorm.weight", _n(qrf.Q4_RF_ROLE_ATTN_NORM))
        set_param(f"{lp}post_attention_layernorm.weight", _n(qrf.Q4_RF_ROLE_FFN_NORM))
        set_param(f"{lp}mlp.gate_proj.weight", tensors[(qrf.Q4_RF_ROLE_FFN_GATE, l)][1])
        set_param(f"{lp}mlp.up_proj.weight", tensors[(qrf.Q4_RF_ROLE_FFN_UP, l)][1])
        set_param(f"{lp}mlp.down_proj.weight", tensors[(qrf.Q4_RF_ROLE_FFN_DOWN, l)][1])
        if not is_gqa:
            gp = f"{lp}linear_attn."
            set_param(f"{gp}in_proj_qkv.weight", tensors[(qrf.Q4_RF_ROLE_GDN_QKV, l)][1])
            set_param(f"{gp}in_proj_z.weight", tensors[(qrf.Q4_RF_ROLE_GDN_GATE, l)][1])
            set_param(f"{gp}in_proj_b.weight", tensors[(qrf.Q4_RF_ROLE_GDN_BETA, l)][1])
            set_param(f"{gp}in_proj_a.weight", tensors[(qrf.Q4_RF_ROLE_GDN_ALPHA, l)][1])
            cw = tensors[(qrf.Q4_RF_ROLE_GDN_CONV1D, l)][1]
            set_param(f"{gp}conv1d.weight", cw[:, None, :] if sd[f"{gp}conv1d.weight"].ndim == 3 else cw)
            ssm_a = tensors[(qrf.Q4_RF_ROLE_GDN_SSM_A, l)][1].reshape(-1).astype(np.float64)
            set_param(f"{gp}A_log", np.log(np.clip(-ssm_a, 1e-30, None)).astype(np.float32))
            set_param(f"{gp}dt_bias", tensors[(qrf.Q4_RF_ROLE_GDN_DT_BIAS, l)][1].reshape(-1))
            set_param(f"{gp}norm.weight", tensors[(qrf.Q4_RF_ROLE_GDN_NORM, l)][1].reshape(-1))
            set_param(f"{gp}out_proj.weight", tensors[(qrf.Q4_RF_ROLE_GDN_OUT, l)][1])
        else:
            ap = f"{lp}self_attn."
            set_param(f"{ap}q_proj.weight", tensors[(qrf.Q4_RF_ROLE_GQA_Q, l)][1])
            set_param(f"{ap}k_proj.weight", tensors[(qrf.Q4_RF_ROLE_GQA_K, l)][1])
            set_param(f"{ap}v_proj.weight", tensors[(qrf.Q4_RF_ROLE_GQA_V, l)][1])
            set_param(f"{ap}o_proj.weight", tensors[(qrf.Q4_RF_ROLE_GQA_O, l)][1])
            if (qrf.Q4_RF_ROLE_GQA_Q_NORM, l) in tensors:
                set_param(f"{ap}q_norm.weight", _n(qrf.Q4_RF_ROLE_GQA_Q_NORM))
                set_param(f"{ap}k_norm.weight", _n(qrf.Q4_RF_ROLE_GQA_K_NORM))

    if vmap is None:
        return None
    in_v = torch.zeros(vocab_size, dtype=torch.bool)
    in_v[torch.from_numpy(vmap.astype(np.int64))] = True
    oov = (~in_v).to(device)
    lm_mod = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()
    return lm_mod.register_forward_hook(lambda _m, _i, out: out.masked_fill(oov, -1e9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--q4rf", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.repo_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.repo_id, torch_dtype=torch.float32, trust_remote_code=True).to(args.device).eval()

    def _run():
        lm = HFLM(pretrained=model, tokenizer=tok, batch_size=2, device=args.device, max_length=1024)
        m = {t: {k: round(float(v), 6) for k, v in vals.items() if isinstance(v, (int, float))} for t, vals in lm_eval.simple_evaluate(model=lm, tasks=TASKS_FULL, num_fewshot=0, batch_size=2, log_samples=False)["results"].items()}
        m.update({t: {k: round(float(v), 6) for k, v in vals.items() if isinstance(v, (int, float))} for t, vals in lm_eval.simple_evaluate(model=lm, tasks=TASKS_LARGE, num_fewshot=0, batch_size=2, limit=25, log_samples=False)["results"].items()})
        return m

    t0 = time.time()
    orig_m = _run()
    hdr, vmap, tensors = load_q4rf_parsed(Path(args.q4rf))
    hook = apply_q4rf_weights_to_hf(model, hdr, vmap, tensors, args.device)
    q4rf_m = _run()
    if hook:
        hook.remove()
    Path(args.out).write_text(
        json.dumps(
            {
                "eval_backend": "pytorch_fp32_dequantized_q4rf",
                "elapsed_s": round(time.time() - t0, 1),
                "original": orig_m,
                "harmony_q4rf": q4rf_m,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
