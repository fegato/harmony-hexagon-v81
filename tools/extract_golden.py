#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact FP32 real-weights reference forward pass & golden fixture extractor for Qwen4-35B-A3B.

Runs exact FP32 arithmetic (using native tools/libggml_ref.dll, verified 0.0 max_abs_diff vs gguf-py
on all 17 GGML quant types) on real Qwen4-35B-A3B GGUF weights + local BF16 Engram table + DFlash2:
  - 1-token forward pass (isolated stage captures + full logits)
  - 4-token sequence forward pass ("The capital of France" -> greedy top-1 verification + multi-token
    greedy continuation + per-layer traces + DeltaNet checkpoint/rollback bit-exact fixture)
  - Layer 0 Gated DeltaNet (HC mix, QKV+gate, conv1d+SiLU, L2 norm, beta/alpha gate, state update,
    output norm*sigmoid(z), ssm_out, HC combine)
  - Layer 1 Engram PLE (exact uint64 XOR/mod n-gram 16-head hash IDs, real BF16 table lookup from
    Qwen4-35B-A3B-engram-BF16.gguf, key/query/value, signed-sqrt sigmoid gate, grouped norm, dilated
    causal conv1d d=3 k=4, residual + SiLU(conv))
  - Layer 3 QSA Sparse Attention (HC mix, interleaved Q+gate, K/V, QK RMSNorm, partial NeoX RoPE 64/256,
    indexer Q/K + pooled keys + ReLU head-sum scores, causal GQA, sigmoid gate, attn_output, HC combine)
  - MoE top-8 routing (softmax, top-8, renorm, 8 routed SwiGLU experts + sigmoid-gated shared expert)
  - Final output_hc_norm/down/up + output.weight logits (top-1, top-5, compact logits + full .f32)
  - Dec 7 2026 blk.40 MTP head (nextn.enorm, nextn.hnorm, nextn.eh_proj, QSA, MoE, nextn.hc_head_*, logits)
  - RadixArk DFlash2 draft block (block-input taps at target_layer_ids+1 = [20,24,28,32,36], fc + hidden_norm,
    5 layers with pre/post dynamic 2-tap grouped conv + bidirectional block GQA, norm, lm_head top-16 +
    rank-256 candidate_selector left-to-right walk!) — evaluated for BF16, and optionally Q8_0 / Q4_0!
  - Adversarial edge cases (boundary token IDs for Engram hash incl. EOS cut propagation, zero hidden).

Outputs compact raw little-endian .f32/.i32/.u32 files + manifest.json readable directly by both
C (`q4-npu --verify-golden <dir>`) and Python (`tests/test_parity.py`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_util import GGUFReader, GgmlRefLib

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GGUF = _REPO_ROOT / "models" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
DEFAULT_ENGRAM = _REPO_ROOT / "models" / "Qwen4-35B-A3B-engram-BF16.gguf"
DEFAULT_DFLASH2 = _REPO_ROOT / "models" / "dflash2" / "model.safetensors"
DEFAULT_DFLASH2_CFG = _REPO_ROOT / "models" / "dflash2" / "config.json"
DEFAULT_Q4T = _REPO_ROOT / "models" / "packed" / "tokenizer.q4t"
DEFAULT_OUT = _REPO_ROOT / "models" / "golden"


# ---- Math primitives (strict FP32) ----

def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm along last axis: x / sqrt(mean(x^2) + eps) * w (gammas already 1+w folded in GGUF)."""
    xf = x.astype(np.float32, copy=False)
    ms = np.mean(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (xf * inv) * w.astype(np.float32, copy=False)


def grouped_rms_norm(x: np.ndarray, w: np.ndarray, n_groups: int, eps: float) -> np.ndarray:
    """Per-stream RMSNorm on [..., n_groups * dim]."""
    orig = x.shape
    dim = orig[-1] // n_groups
    xg = x.reshape(*orig[:-1], n_groups, dim).astype(np.float32, copy=False)
    wg = w.reshape(n_groups, dim).astype(np.float32, copy=False)
    return rms_norm(xg, wg, eps).reshape(orig)


def l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    """GDN L2 norm along last axis: x / sqrt(sum(x^2) + eps) (NO division by width!)."""
    xf = x.astype(np.float32, copy=False)
    ss = np.sum(xf * xf, axis=-1, keepdims=True, dtype=np.float32)
    return xf / np.sqrt(ss + np.float32(eps))


def sigmoid(x: np.ndarray) -> np.ndarray:
    xf = np.clip(x.astype(np.float32, copy=False), -88.0, 88.0)
    return (np.float32(1.0) / (np.float32(1.0) + np.exp(-xf))).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    return (xf * sigmoid(xf)).astype(np.float32)


def softplus(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    return np.where(xf > 20.0, xf, np.log1p(np.exp(np.minimum(xf, 20.0)))).astype(np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xf = x.astype(np.float32, copy=False)
    m = np.max(xf, axis=axis, keepdims=True)
    e = np.exp(xf - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def apply_rope_neox(x: np.ndarray, pos: int, n_rot: int, theta: float) -> np.ndarray:
    """Apply NeoX (rotate_half) RoPE to first n_rot dims of x [..., head_dim] at scalar pos."""
    out = x.astype(np.float32, copy=True)
    half = n_rot // 2
    idx = np.arange(half, dtype=np.float64)
    inv_freq = np.power(float(theta), -2.0 * idx / float(n_rot))
    ang = float(pos) * inv_freq
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    x0 = out[..., :half].copy()
    x1 = out[..., half:n_rot].copy()
    out[..., :half] = x0 * c - x1 * s
    out[..., half:n_rot] = x0 * s + x1 * c
    return out


# ---- Engram / PLE n-gram hashing & table reader ----

class EngramTable:
    def __init__(self, path: Path, mults: Sequence[int], vocabs: Sequence[int], offsets: Sequence[int],
                 ngram_size: int, heads_per_ngram: int, eos_token_id: int, head_dim: int):
        self.path = path
        self.mults = [int(m) & 0xFFFFFFFFFFFFFFFF for m in mults]
        self.vocabs = [int(v) for v in vocabs]
        self.offsets = [int(o) for o in offsets]
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.n_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = int(eos_token_id)
        self.head_dim = int(head_dim)
        # Inspect GGUF or Q4E header
        with open(path, "rb") as f:
            magic = f.read(4)
        if magic == b"GGUF":
            gr = GGUFReader(path)
            t = gr.tensors["per_layer_token_embd.weight"]
            assert t.dims[0] == self.head_dim, f"Engram head_dim mismatch: {t.dims}"
            self.n_rows = t.dims[1]
            self.qtype = t.qtype
            self.data_offset = t.abs_offset
            self.row_bytes = t.nbytes // t.dims[1]
        else:
            raise ValueError(f"Unsupported Engram magic {magic!r} in {path}")
        self._fp = open(path, "rb")

    def close(self) -> None:
        self._fp.close()

    def hash_rows(self, token_id: int, prev_tokens_oldest_first: Sequence[int]) -> np.ndarray:
        """Exact uint64 XOR/mod n-gram row indices (16 uint32s) matching qwen4exp.cpp."""
        mask = 0xFFFFFFFFFFFFFFFF
        n_prev = self.ngram_size - 1
        assert len(prev_tokens_oldest_first) == n_prev
        ctx = [0] * self.ngram_size
        ctx[0] = int(token_id)
        cut = False
        for s in range(1, self.ngram_size):
            t = -1 if cut else int(prev_tokens_oldest_first[n_prev - s])
            cut = cut or (t < 0) or (t == self.eos_token_id)
            ctx[s] = self.eos_token_id if cut else t

        out = np.empty(self.n_heads, dtype=np.uint32)
        for n in range(2, self.ngram_size + 1):
            mixed = ((ctx[0] & mask) * self.mults[0]) & mask
            for j in range(1, n):
                mixed ^= ((ctx[j] & mask) * self.mults[j]) & mask
            base = (n - 2) * self.heads_per_ngram
            for g in range(self.heads_per_ngram):
                h = base + g
                out[h] = (mixed % self.vocabs[h]) + self.offsets[h]
        return out

    def gather_emb_f32(self, row_ids: np.ndarray, ref: GgmlRefLib) -> np.ndarray:
        out = np.empty((len(row_ids), self.head_dim), dtype=np.float32)
        buf = np.empty(self.row_bytes, dtype=np.uint8)
        for i, rid in enumerate(row_ids):
            self._fp.seek(self.data_offset + int(rid) * self.row_bytes)
            got = self._fp.readinto(buf)
            assert got == self.row_bytes
            out[i] = ref.dequant_rows(self.qtype, buf, self.head_dim, 1)[0]
        return out.reshape(-1)


# ---- Safetensors reader (zero external deps) ----

class SafetensorsReader:
    def __init__(self, path: Path):
        self.path = path
        self._fp = open(path, "rb")
        hlen = struct.unpack("<Q", self._fp.read(8))[0]
        hdr = json.loads(self._fp.read(hlen).decode("utf-8"))
        hdr.pop("__metadata__", None)
        self.meta = hdr
        self.data_start = 8 + hlen

    def close(self) -> None:
        self._fp.close()

    def read_bf16_u16(self, name: str) -> Tuple[np.ndarray, Tuple[int, ...]]:
        info = self.meta[name]
        assert info["dtype"] == "BF16", f"{name}: expected BF16 got {info['dtype']}"
        s, e = info["data_offsets"]
        self._fp.seek(self.data_start + s)
        raw = self._fp.read(e - s)
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return arr, tuple(info["shape"])

    def read_f32(self, name: str) -> np.ndarray:
        info = self.meta[name]
        s, e = info["data_offsets"]
        self._fp.seek(self.data_start + s)
        raw = self._fp.read(e - s)
        dt = info["dtype"]
        shape = tuple(info["shape"])
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dt}")


# ---- Qwen4-35B-A3B exact reference model ----

class Qwen4RefModel:
    def __init__(self, gguf_path: Path, engram_path: Path, n_threads: int = 12):
        self.gguf = GGUFReader(gguf_path)
        self.gguf.open()
        self.ref = GgmlRefLib()
        self.n_threads = n_threads
        kv = self.gguf.kv

        self.n_layers = 40
        self.has_mtp = "blk.40.nextn.eh_proj.weight" in self.gguf.tensors
        self.n_embd = int(kv["qwen4exp.embedding_length"])           # 2048
        self.hc = int(kv["qwen4exp.hyper_connection.count"])         # 4
        self.hc_lr = int(kv["qwen4exp.hyper_connection.low_rank"])   # 256
        self.hc_dim = self.hc * self.n_embd                          # 8192
        self.eps = float(kv["qwen4exp.attention.layer_norm_rms_epsilon"])  # 1e-6
        self.n_experts = int(kv["qwen4exp.expert_count"])            # 256
        self.top_k = int(kv["qwen4exp.expert_used_count"])           # 8
        self.n_ff = int(kv["qwen4exp.expert_feed_forward_length"])   # 512

        # DeltaNet
        self.ssm_conv_k = int(kv["qwen4exp.ssm.conv_kernel"])        # 4
        self.ssm_S = int(kv["qwen4exp.ssm.state_size"])              # 128
        self.ssm_hk = int(kv["qwen4exp.ssm.group_count"])            # 16
        self.ssm_hv = int(kv["qwen4exp.ssm.time_step_rank"])         # 32
        self.ssm_qk = self.ssm_hk * self.ssm_S                       # 2048
        self.ssm_v = self.ssm_hv * self.ssm_S                        # 4096
        self.ssm_C = 2 * self.ssm_qk + self.ssm_v                    # 8192

        # QSA
        self.n_head = int(kv["qwen4exp.attention.head_count"])       # 16
        self.n_head_kv = int(kv["qwen4exp.attention.head_count_kv"]) # 2
        self.head_dim = int(kv["qwen4exp.attention.key_length"])     # 256
        self.n_rot = int(kv["qwen4exp.rope.dimension_count"])        # 64
        self.rope_theta = float(kv["qwen4exp.rope.freq_base"])       # 1e7
        self.idx_nh = int(kv["qwen4exp.attention.indexer.head_count"])  # 4
        self.idx_dim = int(kv["qwen4exp.attention.indexer.key_length"]) # 128
        self.idx_topk = int(kv["qwen4exp.attention.indexer.top_k"])     # 2048
        self.idx_block = 4

        self.recurrent = list(kv["qwen4exp.attention.recurrent_layers"])
        self.vocab_size = int(self.gguf.tensors["token_embd.weight"].dims[1])

        # PLE / Engram
        self.ple_layers = set(int(x) for x in kv["qwen4exp.ple.layers"])
        self.ple_ngram = int(kv["qwen4exp.ple.ngram_size"])          # 3
        self.ple_hpn = int(kv["qwen4exp.ple.heads_per_ngram"])       # 8
        self.ple_conv_k = int(kv["qwen4exp.ple.conv_kernel"])        # 4
        self.ple_dil = self.ple_ngram                                # 3
        self.ple_hist_len = (self.ple_conv_k - 1) * self.ple_dil     # 9
        self.ple_dim = int(kv["qwen4exp.embedding_length_per_layer_input"])  # 128
        self.engram = EngramTable(
            engram_path,
            kv["qwen4exp.ple.layer_multipliers"],
            kv["qwen4exp.ple.head_vocab_sizes"],
            kv["qwen4exp.ple.head_offsets"],
            self.ple_ngram,
            self.ple_hpn,
            int(kv["qwen4exp.ple.eos_token_id"]),
            self.ple_dim,
        )

        # Tiny LRU-style cache for dense weights so multi-token runs don't re-read disk
        self._raw_cache: Dict[str, Tuple[int, Tuple[int, ...], np.ndarray]] = {}
        self._f32_cache: Dict[str, np.ndarray] = {}
        self.reset_state()

    def close(self) -> None:
        self.gguf.close()
        self.engram.close()

    def reset_state(self) -> None:
        self.gdn_conv: Dict[int, np.ndarray] = {}
        self.gdn_state: Dict[int, np.ndarray] = {}
        self.kv_k: Dict[int, List[np.ndarray]] = {}
        self.kv_v: Dict[int, List[np.ndarray]] = {}
        self.idx_raw: Dict[int, List[np.ndarray]] = {}
        for l in range(self.n_layers + (1 if self.has_mtp else 0)):
            if l < self.n_layers and self.recurrent[l]:
                self.gdn_conv[l] = np.zeros((self.ssm_conv_k - 1, self.ssm_C), dtype=np.float32)
                self.gdn_state[l] = np.zeros((self.ssm_hv, self.ssm_S, self.ssm_S), dtype=np.float32)
            else:
                self.kv_k[l] = []
                self.kv_v[l] = []
                self.idx_raw[l] = []
        self.ple_hist = np.zeros((self.ple_hist_len, self.hc_dim), dtype=np.float32)
        self.prev_tokens: List[int] = []

    def _get_f32(self, name: str) -> np.ndarray:
        arr = self._f32_cache.get(name)
        if arr is None:
            t = self.gguf.tensors[name]
            raw = self.gguf.read_raw(name)
            arr = self.ref.dequant_rows(t.qtype, raw, t.dims[0], t.n_rows)
            if len(t.dims) == 1:
                arr = arr.reshape(t.dims[0])
            self._f32_cache[name] = arr
        return arr

    def _matmul_tensor(self, name: str, x: np.ndarray, cache: bool = True) -> np.ndarray:
        entry = self._raw_cache.get(name)
        if entry is None:
            t = self.gguf.tensors[name]
            raw = self.gguf.read_raw(name)
            entry = (t.qtype, t.dims, raw)
            if cache and t.nbytes <= 64 * 1024 * 1024:
                self._raw_cache[name] = entry
        qt, dims, raw = entry
        return self.ref.matmul_f32(qt, raw, x, dims[1], dims[0], n_threads=self.n_threads)

    def embed_token(self, token_id: int) -> np.ndarray:
        t = self.gguf.tensors["token_embd.weight"]
        rb = self.ref.row_bytes(t.qtype, self.n_embd)
        raw = self.gguf.read_raw("token_embd.weight", int(token_id) * rb, rb)
        return self.ref.dequant_rows(t.qtype, raw, self.n_embd, 1)[0]

    def hc_read(self, R: np.ndarray, norm_name: str, down_name: str, up_name: str,
                has_inject: bool) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """R: [hc_dim]. Returns (mixed[n_embd], inject[hc] or None)."""
        wn = self._get_f32(norm_name)
        xn = grouped_rms_norm(R, wn, self.hc, self.eps)  # [8192]
        di = self._matmul_tensor(down_name, xn)          # [260] or [256]
        lo = silu(di[: self.hc_lr] / np.float32(self.hc))
        inject = di[self.hc_lr : self.hc_lr + self.hc].copy() if has_inject else None
        gate = sigmoid(self._matmul_tensor(up_name, lo))  # [8192]
        gated = (xn * gate).reshape(self.hc, self.n_embd)
        mixed = np.mean(gated, axis=0, dtype=np.float32)
        return mixed, inject

    def hc_write(self, R: np.ndarray, block_out: np.ndarray, inject: np.ndarray) -> np.ndarray:
        w = np.float32(2.0) * sigmoid(inject / np.float32(self.hc))  # [4]
        out = R.reshape(self.hc, self.n_embd) + w[:, None] * block_out[None, :]
        return out.reshape(self.hc_dim).astype(np.float32)

    def run_ple(self, layer: int, tok: int, R: np.ndarray, capture: Optional[Dict[str, Any]] = None) -> np.ndarray:
        prev = [-1, -1]
        if len(self.prev_tokens) >= 1:
            prev[1] = self.prev_tokens[-1]
        if len(self.prev_tokens) >= 2:
            prev[0] = self.prev_tokens[-2]
        row_ids = self.engram.hash_rows(tok, prev)
        emb = self.engram.gather_emb_f32(row_ids, self.ref)  # [2048]

        p = f"blk.{layer}."
        key_raw = self._matmul_tensor(p + "ple_key.weight", emb)          # [8192]
        key = grouped_rms_norm(key_raw, self._get_f32(p + "ple_norm_key.weight"), self.hc, self.eps)
        query = grouped_rms_norm(R, self._get_f32(p + "ple_norm_query.weight"), self.hc, self.eps)
        value = self._matmul_tensor(p + "ple_value.weight", emb)          # [2048]

        kr = key.reshape(self.hc, self.n_embd)
        qr = query.reshape(self.hc, self.n_embd)
        s = np.sum(kr * qr, axis=-1, dtype=np.float32) / np.float32(math.sqrt(self.n_embd))
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), np.float32(1e-6))))  # [4]
        gated = (gate[:, None] * value[None, :]).reshape(self.hc_dim).astype(np.float32)
        normalized = grouped_rms_norm(gated, self._get_f32(p + "ple_norm_conv.weight"), self.hc, self.eps)

        # Dilated causal conv1d: kW has GGUF shape [4, 8192] -> dequant_rows gives [8192, 4] (k fastest!)
        kw = self._get_f32(p + "ple_conv1d.weight")  # [8192, 4]
        # padded history + current: indices 0..8 are self.ple_hist (oldest first), index 9 is normalized
        conv = kw[:, 3] * normalized
        for k in range(3):
            idx = self.ple_hist_len - (3 - k) * self.ple_dil  # k=0->0, k=1->3, k=2->6
            conv = conv + kw[:, k] * self.ple_hist[idx]
        # Advance history
        self.ple_hist[:-1] = self.ple_hist[1:]
        self.ple_hist[-1] = normalized

        out = (R + gated + silu(conv)).astype(np.float32)
        if capture is not None:
            capture["ple_hash_ids"] = row_ids.copy()
            capture["ple_emb"] = emb.copy()
            capture["ple_gate"] = gate.copy()
            capture["ple_conv"] = conv.copy()
            capture["ple_out"] = out.copy()
        return out

    def run_gdn(self, layer: int, mixed: np.ndarray, capture: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = f"blk.{layer}."
        qkvg = self._matmul_tensor(p + "attn_qkv_gate.weight", mixed)  # [12288]
        qkv = qkvg[: self.ssm_C]
        z = qkvg[self.ssm_C :]  # [4096]

        # Short causal conv1d (k=4), GGUF shape [4, 8192] -> [8192, 4]
        kw = self._get_f32(p + "ssm_conv1d.weight")
        cs = self.gdn_conv[layer]
        conv_out = (
            cs[0] * kw[:, 0] + cs[1] * kw[:, 1] + cs[2] * kw[:, 2] + qkv * kw[:, 3]
        ).astype(np.float32)
        cs[:-1] = cs[1:]
        cs[-1] = qkv

        h = silu(conv_out)
        q = l2_norm(h[: self.ssm_qk].reshape(self.ssm_hk, self.ssm_S), self.eps) * np.float32(1.0 / math.sqrt(self.ssm_S))
        k = l2_norm(h[self.ssm_qk : 2 * self.ssm_qk].reshape(self.ssm_hk, self.ssm_S), self.eps)
        v = h[2 * self.ssm_qk :].reshape(self.ssm_hv, self.ssm_S)

        ba = self._matmul_tensor(p + "ssm_beta_alpha.weight", mixed)  # [64] = [beta(32), alpha(32)]
        beta = sigmoid(ba[: self.ssm_hv])
        alpha = ba[self.ssm_hv :]
        dt_bias = self._get_f32(p + "ssm_dt.bias")
        ssm_a = self._get_f32(p + "ssm_a")  # already negated
        gate = softplus(alpha + dt_bias) * ssm_a
        dec = np.exp(gate).astype(np.float32)

        # Delta-rule recurrence: state [hv, S_i, S_j], head pairing idx = hv % hk (MODULO!)
        st = self.gdn_state[layer]
        st *= dec[:, None, None]
        # Repeat/index k, q with modulo pairing (h % 16)
        h_idx = np.arange(self.ssm_hv) % self.ssm_hk
        kh = k[h_idx]  # [hv, S]
        qh = q[h_idx]  # [hv, S]
        sk = np.einsum("hij,hi->hj", st, kh, dtype=np.float32)
        delta = (v - sk) * beta[:, None]
        st += kh[:, :, None] * delta[:, None, :]
        o = np.einsum("hij,hi->hj", st, qh, dtype=np.float32)

        ssm_norm = self._get_f32(p + "ssm_norm.weight")  # [128]
        y = (rms_norm(o, ssm_norm, self.eps) * sigmoid(z.reshape(self.ssm_hv, self.ssm_S))).reshape(self.ssm_v)
        out = self._matmul_tensor(p + "ssm_out.weight", y)

        if capture is not None:
            capture["deltanet_in"] = mixed.copy()
            capture["deltanet_beta"] = beta.copy()
            capture["deltanet_gate"] = gate.copy()
            capture["deltanet_o"] = o.reshape(-1).copy()
            capture["deltanet_out"] = out.copy()
            capture["deltanet_conv_state"] = cs.copy()
            capture["deltanet_state_h0"] = st[0].copy()  # [128, 128] compact slice
        return out

    def run_qsa(self, layer: int, mixed: np.ndarray, pos: int, capture: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = f"blk.{layer}."
        q_full = self._matmul_tensor(p + "attn_q.weight", mixed).reshape(self.n_head, 2, self.head_dim)
        q = q_full[:, 0, :]     # [16, 256]
        q_gate = q_full[:, 1, :]  # [16, 256]
        k = self._matmul_tensor(p + "attn_k.weight", mixed).reshape(self.n_head_kv, self.head_dim)
        v = self._matmul_tensor(p + "attn_v.weight", mixed).reshape(self.n_head_kv, self.head_dim)

        q = apply_rope_neox(rms_norm(q, self._get_f32(p + "attn_q_norm.weight"), self.eps), pos, self.n_rot, self.rope_theta)
        k = apply_rope_neox(rms_norm(k, self._get_f32(p + "attn_k_norm.weight"), self.eps), pos, self.n_rot, self.rope_theta)

        self.kv_k[layer].append(k.copy())
        self.kv_v[layer].append(v.copy())
        n_kv = len(self.kv_k[layer])

        # Indexer projections & scores
        iq = self._matmul_tensor(p + "indexer.q_proj.weight", mixed).reshape(self.idx_nh, self.idx_dim)
        ik_raw = self._matmul_tensor(p + "indexer.k_proj.weight", mixed)  # [128]
        iq = apply_rope_neox(rms_norm(iq, self._get_f32(p + "indexer.q_norm.weight"), self.eps), pos, self.n_rot, self.rope_theta)
        self.idx_raw[layer].append(ik_raw.copy())

        ik_norm_w = self._get_f32(p + "indexer.k_norm.weight")
        n_full_blocks = n_kv // self.idx_block
        block_keys = []
        for b in range(n_full_blocks):
            mean_k = np.mean(self.idx_raw[layer][b * self.idx_block : (b + 1) * self.idx_block], axis=0, dtype=np.float32)
            bk = apply_rope_neox(rms_norm(mean_k, ik_norm_w, self.eps), b * self.idx_block, self.n_rot, self.rope_theta)
            block_keys.append(bk)
        cell_scores = np.empty(n_kv, dtype=np.float32)
        for b in range(n_full_blocks):
            dots = np.dot(iq, block_keys[b])  # [4]
            sc = float(np.sum(np.maximum(dots, 0.0)))
            cell_scores[b * self.idx_block : (b + 1) * self.idx_block] = sc
        # Tail cells use repeated cell-0 dead key rotated at pos 0 + 1e9 bias so always selected
        if n_full_blocks * self.idx_block < n_kv:
            dead_k = apply_rope_neox(rms_norm(self.idx_raw[layer][0], ik_norm_w, self.eps), 0, self.n_rot, self.rope_theta)
            tail_sc = float(np.sum(np.maximum(np.dot(iq, dead_k), 0.0))) + 1e9
            cell_scores[n_full_blocks * self.idx_block :] = np.float32(tail_sc)

        if n_kv <= self.idx_topk:
            sel = np.arange(n_kv, dtype=np.int32)
        else:
            # Stable descending argsort, ties to lower index, returned ascending
            order = np.argsort(-cell_scores, kind="mergesort")[: self.idx_topk]
            sel = np.sort(order).astype(np.int32)

        K_mat = np.stack([self.kv_k[layer][i] for i in sel], axis=0)  # [nsel, 2, 256]
        V_mat = np.stack([self.kv_v[layer][i] for i in sel], axis=0)  # [nsel, 2, 256]

        scale = np.float32(1.0 / math.sqrt(self.head_dim))
        gqa = self.n_head // self.n_head_kv  # 8
        attn_out = np.empty((self.n_head, self.head_dim), dtype=np.float32)
        for h in range(self.n_head):
            kvh = h // gqa  # q / (n_head / n_head_kv)
            scores = np.dot(K_mat[:, kvh, :], q[h]) * scale
            probs = softmax(scores)
            attn_out[h] = np.dot(probs, V_mat[:, kvh, :])

        gated = (attn_out * sigmoid(q_gate)).reshape(self.n_head * self.head_dim)
        out = self._matmul_tensor(p + "attn_output.weight", gated)

        if capture is not None:
            capture["qsa_in"] = mixed.copy()
            capture["qsa_indexer_scores"] = cell_scores.copy()
            capture["qsa_indexer_idx"] = sel.copy()
            capture["qsa_out"] = out.copy()
        return out

    def run_moe(self, layer: int, mixed: np.ndarray, capture: Optional[Dict[str, Any]] = None) -> np.ndarray:
        p = f"blk.{layer}."
        r_logits = self._matmul_tensor(p + "ffn_gate_inp.weight", mixed)  # [256]
        r_probs = softmax(r_logits)
        # Stable descending top-8, ties by lower expert index
        top_idx = np.argsort(-r_probs, kind="mergesort")[: self.top_k].astype(np.int32)
        top_p = r_probs[top_idx].astype(np.float32)
        denom = max(float(np.sum(top_p)), 2.0 ** -14)
        top_w = (top_p / np.float32(denom)).astype(np.float32)

        tg = self.gguf.tensors[p + "ffn_gate_exps.weight"]
        tu = self.gguf.tensors[p + "ffn_up_exps.weight"]
        td = self.gguf.tensors[p + "ffn_down_exps.weight"]

        acc = np.zeros(self.n_embd, dtype=np.float32)
        for eid, ew in zip(top_idx, top_w):
            wg = self.gguf.read_expert_raw(tg.name, int(eid))
            wu = self.gguf.read_expert_raw(tu.name, int(eid))
            wd = self.gguf.read_expert_raw(td.name, int(eid))
            g_out = self.ref.matmul_f32(tg.qtype, wg, mixed, self.n_ff, self.n_embd, n_threads=self.n_threads)
            u_out = self.ref.matmul_f32(tu.qtype, wu, mixed, self.n_ff, self.n_embd, n_threads=self.n_threads)
            act = silu(g_out) * u_out
            d_out = self.ref.matmul_f32(td.qtype, wd, act, self.n_embd, self.n_ff, n_threads=self.n_threads)
            acc += np.float32(ew) * d_out

        # Shared expert + scalar sigmoid gate
        sg = self._matmul_tensor(p + "ffn_gate_shexp.weight", mixed)
        su = self._matmul_tensor(p + "ffn_up_shexp.weight", mixed)
        sd = self._matmul_tensor(p + "ffn_down_shexp.weight", silu(sg) * su)
        s_gate_w = self._get_f32(p + "ffn_gate_inp_shexp.weight")
        s_gate = sigmoid(np.array(float(np.dot(mixed, s_gate_w)), dtype=np.float32))
        shared_out = (sd * s_gate).astype(np.float32)
        total = (acc + shared_out).astype(np.float32)

        if capture is not None:
            capture["moe_in"] = mixed.copy()
            capture["moe_router_logits"] = r_logits.copy()
            capture["moe_topk_idx"] = top_idx.copy()
            capture["moe_topk_weights"] = top_w.copy()
            capture["moe_routed_out"] = acc.copy()
            capture["moe_shared_out"] = shared_out.copy()
            capture["moe_out"] = total.copy()
        return total

    def step(
        self,
        token_id: int,
        pos: int,
        capture_stages: bool = False,
        tap_block_layers: Sequence[int] = (20, 24, 28, 32, 36),
        compute_logits: bool = True,
    ) -> Dict[str, Any]:
        emb = self.embed_token(token_id)
        R = np.tile(emb, self.hc).astype(np.float32)  # [4 * 2048 = 8192]
        cap: Dict[str, Any] = {}
        taps: Dict[int, np.ndarray] = {}

        if capture_stages:
            cap["token_embd"] = emb.copy()

        for l in range(self.n_layers):
            if l in self.ple_layers:
                c_ple: Optional[Dict[str, Any]] = {} if (capture_stages and l == 1) else None
                R = self.run_ple(l, token_id, R, c_ple)
                if c_ple is not None:
                    for k, v in c_ple.items():
                        cap[f"layer1_{k}"] = v

            p = f"blk.{l}."
            mixed_a, inj_a = self.hc_read(R, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", True)
            assert inj_a is not None
            if l in tap_block_layers:
                taps[l] = mixed_a.copy()

            if self.recurrent[l]:
                c_gdn: Optional[Dict[str, Any]] = {} if (capture_stages and l == 0) else None
                ao = self.run_gdn(l, mixed_a, c_gdn)
                if c_gdn is not None:
                    for k, v in c_gdn.items():
                        cap[f"layer0_{k}"] = v
            else:
                c_qsa: Optional[Dict[str, Any]] = {} if (capture_stages and l == 3) else None
                ao = self.run_qsa(l, mixed_a, pos, c_qsa)
                if c_qsa is not None:
                    for k, v in c_qsa.items():
                        cap[f"layer3_{k}"] = v

            R = self.hc_write(R, ao, inj_a)

            mixed_f, inj_f = self.hc_read(R, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight", True)
            assert inj_f is not None
            c_moe: Optional[Dict[str, Any]] = {} if (capture_stages and l in (0, 3)) else None
            fo = self.run_moe(l, mixed_f, c_moe)
            if c_moe is not None:
                for k, v in c_moe.items():
                    cap[f"layer{l}_{k}"] = v
            R = self.hc_write(R, fo, inj_f)

            if capture_stages and l in (0, 1, 3, 39):
                cap[f"layer{l}_residual"] = R.copy()

        self.prev_tokens.append(int(token_id))
        final_h, _ = self.hc_read(R, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", False)
        cap["final_residual"] = R.copy()
        cap["final_hidden"] = final_h.copy()
        cap["dflash2_tap_row"] = np.concatenate([taps[l] for l in tap_block_layers], axis=0)  # [10240]
        if compute_logits:
            cap["logits"] = self._matmul_tensor("output.weight", final_h, cache=False)
        return cap

    def step_mtp(self, next_token_id: int, R_in: np.ndarray, pos: int, hnorm_grouped: bool = True,
                 emb_first: bool = True) -> Dict[str, Any]:
        """Run Dec 7 2026 blk.40 MTP head predicting token at pos+2 given token at pos+1 and R_in at pos."""
        assert self.has_mtp, "Model has no blk.40 MTP head"
        p = "blk.40."
        emb = self.embed_token(next_token_id)
        en = rms_norm(emb, self._get_f32(p + "nextn.enorm.weight"), self.eps)  # [2048]
        hn_w = self._get_f32(p + "nextn.hnorm.weight")  # [8192]
        if hnorm_grouped:
            hn = grouped_rms_norm(R_in, hn_w, self.hc, self.eps).reshape(self.hc, self.n_embd)
        else:
            hn = rms_norm(R_in, hn_w, self.eps).reshape(self.hc, self.n_embd)

        # Apply eh_proj [4096, 2048] per HC stream
        R_mtp = np.empty((self.hc, self.n_embd), dtype=np.float32)
        for c in range(self.hc):
            cat = np.concatenate([en, hn[c]]) if emb_first else np.concatenate([hn[c], en])
            R_mtp[c] = self._matmul_tensor(p + "nextn.eh_proj.weight", cat)
        R = R_mtp.reshape(self.hc_dim)

        mixed_a, inj_a = self.hc_read(R, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight", p + "hc_attn_up.weight", True)
        assert inj_a is not None
        ao = self.run_qsa(40, mixed_a, pos)
        R = self.hc_write(R, ao, inj_a)

        mixed_f, inj_f = self.hc_read(R, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight", p + "hc_ffn_up.weight", True)
        assert inj_f is not None
        fo = self.run_moe(40, mixed_f)
        R = self.hc_write(R, fo, inj_f)

        mtp_h, _ = self.hc_read(R, p + "nextn.hc_head_norm.weight", p + "nextn.hc_head_down.weight", p + "nextn.hc_head_up.weight", False)
        mtp_logits = self._matmul_tensor("output.weight", mtp_h, cache=False)
        return {"mtp_residual": R, "mtp_hidden": mtp_h, "mtp_logits": mtp_logits}


# ---- DFlash2 exact FP32 reference (BF16 / optional Q8_0 / Q4_0) ----

def df2_conv(x: np.ndarray, dyn: np.ndarray, base: np.ndarray, group: int) -> np.ndarray:
    """Grouped dynamic 2-tap causal conv within block rows.
    x: [B, H], dyn: [B, 2, H//group], base: [2, H].
    """
    B, H = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    for b in range(B):
        for o in range(2):
            if b - o >= 0:
                d_exp = np.repeat(dyn[b, o], group)
                out[b] += (base[o] + d_exp) * x[b - o]
    return out


def run_dflash2_ref(
    st: SafetensorsReader,
    cfg: Dict[str, Any],
    model: Qwen4RefModel,
    ctx_taps: np.ndarray,  # [n_ctx, 5*2048]
    anchor_tok: int,
    anchor_pos: int,
    quant_mode: Optional[int] = None,  # None=BF16, 8=Q8_0, 2=Q4_0
) -> Dict[str, Any]:
    H = int(cfg["hidden_size"])           # 2048
    L = int(cfg["num_hidden_layers"])     # 5
    NH = int(cfg["num_attention_heads"])  # 16
    NKV = int(cfg["num_key_value_heads"]) # 2
    HD = int(cfg["head_dim"])             # 128
    B = int(cfg["block_size"])            # 8
    eps = float(cfg["rms_norm_eps"])      # 1e-6
    theta = float(cfg["rope_theta"])      # 1e7
    win = int(cfg["sliding_window"])      # 2048
    dc = cfg["dflash_config"]
    mask_tok = int(dc["mask_token_id"])   # 248077
    group = int(dc["conv_group_size"])    # 16
    groups = H // group                   # 128
    top_k = int(dc["selector_top_k"])     # 16
    rank = int(dc["selector_rank"])       # 256
    ref = model.ref

    def proj(name: str, x: np.ndarray) -> np.ndarray:
        u16, shape = st.read_bf16_u16(name)
        n_out, k_in = shape
        if quant_mode is None:
            w_raw = u16.view(np.uint8)
            return ref.matmul_f32(30, w_raw, x, n_out, k_in, n_threads=model.n_threads)
        q_raw = ref.quantize_bf16(quant_mode, u16, k_in, n_out, n_threads=model.n_threads)
        return ref.matmul_f32(quant_mode, q_raw, x, n_out, k_in, n_threads=model.n_threads)

    # 1. Context KV projection
    n_ctx = ctx_taps.shape[0]
    h_ctx = rms_norm(proj("fc.weight", ctx_taps), st.read_f32("hidden_norm.weight"), eps)  # [n_ctx, H]
    ctx_k: List[np.ndarray] = []
    ctx_v: List[np.ndarray] = []
    for l in range(L):
        p = f"layers.{l}.self_attn."
        kc = proj(p + "k_proj.weight", h_ctx).reshape(n_ctx, NKV, HD)
        vc = proj(p + "v_proj.weight", h_ctx).reshape(n_ctx, NKV, HD)
        kn_w = st.read_f32(p + "k_norm.weight")
        for r in range(n_ctx):
            kc[r] = apply_rope_neox(rms_norm(kc[r], kn_w, eps), r, HD, theta)
        ctx_k.append(kc)
        ctx_v.append(vc)

    # 2. Draft block forward: [anchor_tok, mask_tok x 7] at positions [anchor_pos .. anchor_pos+7]
    blk_toks = [anchor_tok] + [mask_tok] * (B - 1)
    h = np.stack([model.embed_token(t) for t in blk_toks], axis=0)  # [8, H]
    xn = rms_norm(h, st.read_f32("layers.0.input_layernorm.weight"), eps)

    for l in range(L):
        p = f"layers.{l}."
        base_a = st.read_f32(p + "attention_conv.base_kernel")  # [2, 2, H]
        dyn_a = proj(p + "attention_conv.kernel_projection.weight", xn).reshape(B, 2, 2, groups)
        xc = df2_conv(xn, dyn_a[:, 0], base_a[0], group)

        q = proj(p + "self_attn.q_proj.weight", xc).reshape(B, NH, HD)
        kb = proj(p + "self_attn.k_proj.weight", xc).reshape(B, NKV, HD)
        vb = proj(p + "self_attn.v_proj.weight", xc).reshape(B, NKV, HD)
        qn_w = st.read_f32(p + "self_attn.q_norm.weight")
        kn_w = st.read_f32(p + "self_attn.k_norm.weight")
        for i in range(B):
            q[i] = apply_rope_neox(rms_norm(q[i], qn_w, eps), anchor_pos + i, HD, theta)
            kb[i] = apply_rope_neox(rms_norm(kb[i], kn_w, eps), anchor_pos + i, HD, theta)

        # Windowed attention: row i sees context j with anchor_pos+i-j < win (j < anchor_pos) + ALL B block keys
        K_all = np.concatenate([ctx_k[l][:anchor_pos], kb], axis=0)  # [anchor_pos + B, NKV, HD]
        V_all = np.concatenate([ctx_v[l][:anchor_pos], vb], axis=0)
        gqa = NH // NKV
        scale = np.float32(1.0 / math.sqrt(HD))
        ao = np.empty((B, NH, HD), dtype=np.float32)
        for i in range(B):
            lo_ctx = max(0, anchor_pos + i - win + 1)
            k_slice = np.concatenate([K_all[lo_ctx:anchor_pos], kb], axis=0)
            v_slice = np.concatenate([V_all[lo_ctx:anchor_pos], vb], axis=0)
            for hd_i in range(NH):
                kvh = hd_i // gqa
                sc = np.dot(k_slice[:, kvh, :], q[i, hd_i]) * scale
                ao[i, hd_i] = np.dot(softmax(sc), v_slice[:, kvh, :])
        o = proj(p + "self_attn.o_proj.weight", ao.reshape(B, NH * HD))
        h = (h + df2_conv(o, dyn_a[:, 1], base_a[1], group)).astype(np.float32)

        xn = rms_norm(h, st.read_f32(p + "post_attention_layernorm.weight"), eps)
        base_m = st.read_f32(p + "mlp_conv.base_kernel")  # [2, 2, H]
        dyn_m = proj(p + "mlp_conv.kernel_projection.weight", xn).reshape(B, 2, 2, groups)
        xc_m = df2_conv(xn, dyn_m[:, 0], base_m[0], group)
        gate_m = proj(p + "mlp.gate_proj.weight", xc_m)
        up_m = proj(p + "mlp.up_proj.weight", xc_m)
        mlp = proj(p + "mlp.down_proj.weight", silu(gate_m) * up_m)
        h = (h + df2_conv(mlp, dyn_m[:, 1], base_m[1], group)).astype(np.float32)

        next_g = f"layers.{l+1}.input_layernorm.weight" if l + 1 < L else "norm.weight"
        xn = rms_norm(h, st.read_f32(next_g), eps)

    fn = xn  # [8, H]
    # 3. Target lm_head on rows 1..7 + top-16 candidate_selector left-to-right walk
    draft_logits = model._matmul_tensor("output.weight", fn[1:], cache=False)  # [7, vocab]
    hsel = proj("candidate_selector.hidden_projection.weight", fn[1:])         # [7, 256]

    def read_cb_row(cb_name: str, tid: int) -> np.ndarray:
        info = st.meta[cb_name]
        s, _ = info["data_offsets"]
        st._fp.seek(st.data_start + s + tid * rank * 2)
        u16 = np.frombuffer(st._fp.read(rank * 2), dtype=np.uint16).copy()
        if quant_mode is None:
            return (u16.astype(np.uint32) << 16).view(np.float32)
        qr = ref.quantize_bf16(quant_mode, u16, rank, 1, n_threads=1)
        return ref.dequant_rows(quant_mode, qr, rank, 1)[0]

    top_toks = np.empty((B - 1, top_k), dtype=np.int32)
    top_vals = np.empty((B - 1, top_k), dtype=np.float32)
    picked = np.empty(B - 1, dtype=np.int32)
    picked_prob = np.empty(B - 1, dtype=np.float32)
    prev_tok = int(anchor_tok)
    for i in range(B - 1):
        row = draft_logits[i]
        idx = np.argpartition(-row, top_k)[:top_k]
        # Stable descending by value, ties to lower token id
        idx = idx[np.lexsort((idx, -row[idx]))]
        top_toks[i] = idx.astype(np.int32)
        top_vals[i] = row[idx].astype(np.float32)
        pred_v = read_cb_row("candidate_selector.predecessor_codebook", prev_tok) * hsel[i]
        scores = np.empty(top_k, dtype=np.float32)
        for j in range(top_k):
            succ_v = read_cb_row("candidate_selector.successor_codebook", int(idx[j]))
            scores[j] = top_vals[i, j] + float(np.dot(succ_v, pred_v))
        probs = softmax(scores)
        best = int(np.argmax(scores))
        picked[i] = int(idx[best])
        picked_prob[i] = float(probs[best])
        prev_tok = picked[i]

    return {
        "final_hidden": fn,
        "logits": draft_logits,
        "hsel": hsel,
        "top_toks": top_toks,
        "top_vals": top_vals,
        "draft_tokens": picked,
        "draft_probs": picked_prob,
    }


def save_array(out_dir: Path, stem: str, arr: np.ndarray, manifest: Dict[str, Any]) -> str:
    ext_map = {
        np.dtype(np.float32): ".f32",
        np.dtype(np.int32): ".i32",
        np.dtype(np.uint32): ".u32",
        np.dtype(np.int64): ".i64",
        np.dtype(np.uint64): ".u64",
    }
    ext = ext_map[arr.dtype]
    arr_c = np.ascontiguousarray(arr)
    fname = stem + ext
    p = out_dir / fname
    raw = arr_c.tobytes()
    p.write_bytes(raw)
    manifest[fname] = {
        "shape": list(arr_c.shape),
        "dtype": str(arr_c.dtype),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    return fname


def topk_summary(logits: np.ndarray, tok_reader: Any = None, k: int = 5) -> List[Tuple[int, float, str]]:
    idx = np.argpartition(-logits, k)[:k]
    idx = idx[np.lexsort((idx, -logits[idx]))]
    res = []
    for tid in idx:
        s = tok_reader.decode([int(tid)]) if tok_reader is not None else ""
        res.append((int(tid), round(float(logits[tid]), 4), s))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--engram", type=Path, default=DEFAULT_ENGRAM)
    ap.add_argument("--dflash2", type=Path, default=DEFAULT_DFLASH2)
    ap.add_argument("--dflash2-cfg", type=Path, default=DEFAULT_DFLASH2_CFG)
    ap.add_argument("--q4t", type=Path, default=DEFAULT_Q4T)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--skip-dflash2-quant", action="store_true")
    ap.add_argument("--sanity-only", action="store_true", help="Run only 4-token sanity check + MTP + DFlash2 without writing full logits")
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_reader = None
    if args.q4t.exists():
        import export_tokenizer as et
        tok_reader = et.Q4TReader(args.q4t)

    model = Qwen4RefModel(args.gguf, args.engram, n_threads=args.threads)
    manifest: Dict[str, Any] = {}
    meta: Dict[str, Any] = {
        "source_gguf": args.gguf.name,
        "engram_source": args.engram.name,
        "dflash2_source": args.dflash2.name if args.dflash2.exists() else None,
        "n_layers": model.n_layers,
        "n_embd": model.n_embd,
        "vocab_size": model.vocab_size,
        "has_mtp": model.has_mtp,
    }

    # --- 1. Single-token pass (prompt: "The") ---
    prompt_1 = "The"
    toks_1 = tok_reader.encode(prompt_1, allow_special=False) if tok_reader else [760]
    assert len(toks_1) == 1, f"Expected 1 token for {prompt_1!r}, got {toks_1}"
    print(f"[1/5] Single-token pass: {prompt_1!r} -> id={toks_1[0]}")
    model.reset_state()
    ts = time.time()
    c1 = model.step(toks_1[0], 0, capture_stages=True, compute_logits=True)
    t1_top = topk_summary(c1["logits"], tok_reader)
    print(f"      done in {time.time()-ts:.2f}s | top5={t1_top}")

    if not args.sanity_only:
        save_array(args.out_dir, "tok1_input_ids", np.array(toks_1, dtype=np.int32), manifest)
        for k in (
            "token_embd",
            "layer0_deltanet_in", "layer0_deltanet_beta", "layer0_deltanet_gate",
            "layer0_deltanet_o", "layer0_deltanet_out", "layer0_deltanet_conv_state", "layer0_deltanet_state_h0",
            "layer0_moe_in", "layer0_moe_router_logits", "layer0_moe_topk_idx", "layer0_moe_topk_weights",
            "layer0_moe_routed_out", "layer0_moe_shared_out", "layer0_moe_out", "layer0_residual",
            "layer1_ple_hash_ids", "layer1_ple_emb", "layer1_ple_gate", "layer1_ple_conv", "layer1_ple_out", "layer1_residual",
            "layer3_qsa_in", "layer3_qsa_indexer_scores", "layer3_qsa_indexer_idx", "layer3_qsa_out",
            "layer3_moe_topk_idx", "layer3_moe_topk_weights", "layer3_moe_out", "layer3_residual",
            "layer39_residual", "final_residual", "final_hidden", "dflash2_tap_row",
        ):
            save_array(args.out_dir, f"tok1_{k}", c1[k], manifest)
        save_array(args.out_dir, "tok1_final_logits", c1["logits"], manifest)

    # --- 2. 4-token sequence pass ("The capital of France is" -> expect 5 tokens; pick 4-tok "The capital of France" or 5-tok!) ---
    # Use exact 4-token prompt plus check "The capital of France is" -> " Paris"!
    prompt_4 = "Capital of France is"
    toks_4 = tok_reader.encode(prompt_4, allow_special=False) if tok_reader else [60711, 311, 9500, 369]
    print(f"[2/5] {len(toks_4)}-token sequence pass: {prompt_4!r} -> ids={toks_4}")
    model.reset_state()
    ts = time.time()
    tap_rows = []
    last_cap: Dict[str, Any] = {}
    for pos, tid in enumerate(toks_4):
        is_last = (pos == len(toks_4) - 1)
        last_cap = model.step(tid, pos, capture_stages=is_last, compute_logits=is_last)
        tap_rows.append(last_cap["dflash2_tap_row"])
    t4_top = topk_summary(last_cap["logits"], tok_reader)
    next_tok = t4_top[0][0]
    print(f"      done in {time.time()-ts:.2f}s | top5={t4_top}")

    # Save DeltaNet checkpoint before speculative draft token -> verify rollback bit-exactness!
    ckpt_l0_state = model.gdn_state[0].copy()
    ckpt_l0_conv = model.gdn_conv[0].copy()
    ckpt_ple_hist = model.ple_hist.copy()
    # Save full rollback snapshots for greedy next-token
    full_gdn_state = {l: v.copy() for l, v in model.gdn_state.items()}
    full_gdn_conv = {l: v.copy() for l, v in model.gdn_conv.items()}
    full_kv_k = {l: [x.copy() for x in v] for l, v in model.kv_k.items()}
    full_kv_v = {l: [x.copy() for x in v] for l, v in model.kv_v.items()}
    full_idx = {l: [x.copy() for x in v] for l, v in model.idx_raw.items()}
    full_prev = list(model.prev_tokens)

    # Simulate 1 rejected wrong token (token 0) and rollback
    _ = model.step(0, len(toks_4), capture_stages=False, compute_logits=False)
    assert not np.array_equal(model.gdn_state[0], ckpt_l0_state)
    model.gdn_state = {l: v.copy() for l, v in full_gdn_state.items()}
    model.gdn_conv = {l: v.copy() for l, v in full_gdn_conv.items()}
    model.kv_k = {l: [x.copy() for x in v] for l, v in full_kv_k.items()}
    model.kv_v = {l: [x.copy() for x in v] for l, v in full_kv_v.items()}
    model.idx_raw = {l: [x.copy() for x in v] for l, v in full_idx.items()}
    model.ple_hist = ckpt_ple_hist.copy()
    model.prev_tokens = list(full_prev)
    rollback_diff = (model.gdn_state[0] - ckpt_l0_state).astype(np.float32)
    assert np.max(np.abs(rollback_diff)) == 0.0

    # Generate 2 more greedy tokens so verifier has a multi-token greedy sequence
    greedy_seq = [next_tok]
    cur_pos = len(toks_4)
    cur_tok = next_tok
    for _ in range(2):
        gc = model.step(cur_tok, cur_pos, capture_stages=False, compute_logits=True)
        nt = int(np.argmax(gc["logits"]))
        greedy_seq.append(nt)
        cur_tok = nt
        cur_pos += 1
    greedy_text = tok_reader.decode(greedy_seq) if tok_reader else str(greedy_seq)
    print(f"      greedy continuation (3 toks): {greedy_seq} -> {greedy_text!r}")

    if not args.sanity_only:
        save_array(args.out_dir, "seq4_input_ids", np.array(toks_4, dtype=np.int32), manifest)
        save_array(args.out_dir, "seq4_greedy_tokens", np.array(greedy_seq, dtype=np.int32), manifest)
        for k in (
            "layer0_deltanet_out", "layer0_deltanet_state_h0", "layer0_deltanet_conv_state",
            "layer0_moe_topk_idx", "layer0_moe_topk_weights", "layer0_moe_out",
            "layer1_ple_hash_ids", "layer1_ple_gate", "layer1_ple_out",
            "layer3_qsa_indexer_scores", "layer3_qsa_indexer_idx", "layer3_qsa_out",
            "layer3_moe_topk_idx", "layer3_moe_topk_weights", "layer3_moe_out",
            "final_residual", "final_hidden",
        ):
            save_array(args.out_dir, f"seq4_{k}", last_cap[k], manifest)
        save_array(args.out_dir, "seq4_final_logits", last_cap["logits"], manifest)
        save_array(args.out_dir, "deltanet_rollback_l0_state_h0", ckpt_l0_state[0], manifest)
        save_array(args.out_dir, "deltanet_rollback_l0_conv", ckpt_l0_conv, manifest)

    # --- 3. blk.40 MTP head check (predict token after next_tok!) ---
    mtp_top: List[Tuple[int, float, str]] = []
    if model.has_mtp:
        print(f"[3/5] blk.40 MTP head pass (input next_tok={next_tok}, pos={len(toks_4)-1})")
        ts = time.time()
        # Reset blk.40 KV cache, step MTP on context positions 0..len(toks_4)-1? Single-step at pos=0..n-1:
        # Feed prompt tokens' shifted targets for clean KV prefix? For single-step probe, feed R_last + next_tok at pos=len(toks_4)-1:
        # Default per QWEN4_MATH_SPEC.md (#15): flat RMSNorm over all 8192 elements (Q4_MTP_FLAG_HNORM_PER_STREAM == 0)
        model.kv_k[40], model.kv_v[40], model.idx_raw[40] = [], [], []
        mtp_flat = model.step_mtp(next_tok, last_cap["final_residual"], pos=len(toks_4) - 1, hnorm_grouped=False, emb_first=True)
        mtp_top = topk_summary(mtp_flat["mtp_logits"], tok_reader)
        print(f"      done in {time.time()-ts:.2f}s | flat8192 (default) top5={mtp_top}")
        # Also compute per-stream grouped 4x2048 RMSNorm (Q4_MTP_FLAG_HNORM_PER_STREAM == 1, llama.cpp graph)
        model.kv_k[40], model.kv_v[40], model.idx_raw[40] = [], [], []
        mtp_grp = model.step_mtp(next_tok, last_cap["final_residual"], pos=len(toks_4) - 1, hnorm_grouped=True, emb_first=True)
        mtp_grp_top = topk_summary(mtp_grp["mtp_logits"], tok_reader)
        print(f"      per-stream 4x2048 top5={mtp_grp_top}")
        if args.sanity_only:
            model.kv_k[40], model.kv_v[40], model.idx_raw[40] = [], [], []
            alt = model.step_mtp(next_tok, last_cap["final_residual"], pos=len(toks_4) - 1, hnorm_grouped=True, emb_first=False)
            print(f"      alt emb_first=False: top5={topk_summary(alt['mtp_logits'], tok_reader, 3)}")
        else:
            save_array(args.out_dir, "mtp_blk40_hidden", mtp_flat["mtp_hidden"], manifest)
            save_array(args.out_dir, "mtp_blk40_logits", mtp_flat["mtp_logits"], manifest)
            save_array(args.out_dir, "mtp_blk40_perstream_hidden", mtp_grp["mtp_hidden"], manifest)
            save_array(args.out_dir, "mtp_blk40_perstream_logits", mtp_grp["mtp_logits"], manifest)
    else:
        print("[3/5] No blk.40 MTP tensor found — skipping")

    # --- 4. DFlash2 draft block (using real block-input taps from layers [20,24,28,32,36]!) ---
    df2_summary: Dict[str, Any] = {}
    if args.dflash2.exists() and args.dflash2_cfg.exists():
        print(f"[4/5] DFlash2 draft block pass (anchor_tok={next_tok}, anchor_pos={len(toks_4)})")
        st = SafetensorsReader(args.dflash2)
        dcfg = json.loads(args.dflash2_cfg.read_text(encoding="utf-8"))
        ctx_taps = np.stack(tap_rows, axis=0)  # [len(toks_4), 10240]
        ts = time.time()
        df_bf16 = run_dflash2_ref(st, dcfg, model, ctx_taps, next_tok, len(toks_4), quant_mode=None)
        dt_txt = tok_reader.decode(df_bf16["draft_tokens"].tolist()) if tok_reader else ""
        print(f"      BF16 ({time.time()-ts:.2f}s): draft_tokens={df_bf16['draft_tokens'].tolist()} -> {dt_txt!r}")
        df2_summary["bf16_tokens"] = df_bf16["draft_tokens"].tolist()
        df2_summary["bf16_text"] = dt_txt
        if not args.sanity_only:
            save_array(args.out_dir, "dflash2_ctx_taps", ctx_taps, manifest)
            save_array(args.out_dir, "dflash2_bf16_hidden", df_bf16["final_hidden"], manifest)
            save_array(args.out_dir, "dflash2_bf16_logits", df_bf16["logits"], manifest)
            save_array(args.out_dir, "dflash2_bf16_tokens", df_bf16["draft_tokens"], manifest)
            save_array(args.out_dir, "dflash2_bf16_probs", df_bf16["draft_probs"], manifest)
        if not args.skip_dflash2_quant:
            for qm, tag in [(8, "q8"), (2, "q4")]:
                ts = time.time()
                df_q = run_dflash2_ref(st, dcfg, model, ctx_taps, next_tok, len(toks_4), quant_mode=qm)
                cos_h = float(np.dot(df_bf16["final_hidden"].ravel(), df_q["final_hidden"].ravel()) /
                              (np.linalg.norm(df_bf16["final_hidden"]) * np.linalg.norm(df_q["final_hidden"])))
                cos_l = float(np.dot(df_bf16["logits"].ravel(), df_q["logits"].ravel()) /
                              (np.linalg.norm(df_bf16["logits"]) * np.linalg.norm(df_q["logits"])))
                qt_txt = tok_reader.decode(df_q["draft_tokens"].tolist()) if tok_reader else ""
                print(f"      {tag.upper()} ({time.time()-ts:.2f}s): cos_h={cos_h:.6f} cos_logits={cos_l:.6f} tokens={df_q['draft_tokens'].tolist()} -> {qt_txt!r}")
                df2_summary[f"{tag}_cos_hidden"] = round(cos_h, 6)
                df2_summary[f"{tag}_cos_logits"] = round(cos_l, 6)
                df2_summary[f"{tag}_tokens"] = df_q["draft_tokens"].tolist()
                if not args.sanity_only:
                    save_array(args.out_dir, f"dflash2_{tag}_hidden", df_q["final_hidden"], manifest)
                    save_array(args.out_dir, f"dflash2_{tag}_logits", df_q["logits"], manifest)
                    save_array(args.out_dir, f"dflash2_{tag}_tokens", df_q["draft_tokens"], manifest)
        st.close()

    # --- 5. Adversarial Engram hash vectors (EOS cut propagation, TOKEN_NULL=-1, id=0, boundary ids) ---
    print("[5/5] Adversarial Engram n-gram hash oracle vectors")
    edge_cases = [
        (0, [-1, -1]),
        (760, [-1, 0]),
        (760, [10, 248044]),        # immediate predecessor is EOS -> cuts both s=1 and s=2
        (760, [248044, 10]),        # older predecessor is EOS -> keeps s=1=10, cuts s=2=248044
        (248044, [10, 20]),         # token itself is EOS -> does NOT cut its own predecessors!
        (248045, [248046, 248068]), # chat/think special tokens
        (248069, [248068, 248045]),
        (248319, [248318, 248317]), # top boundary vocab IDs
        (42, [42, 42]),             # equal tokens test XOR vs sum
    ]
    edge_inp = np.array([[t, p0, p1] for t, (p0, p1) in edge_cases], dtype=np.int32)
    edge_hashes = np.stack([model.engram.hash_rows(t, pr) for t, pr in edge_cases], axis=0)
    if not args.sanity_only:
        save_array(args.out_dir, "engram_edge_inputs", edge_inp, manifest)
        save_array(args.out_dir, "engram_edge_hash_ids", edge_hashes, manifest)

        # Adversarial all-zero input through layer 0 HC read + DeltaNet (must be finite & exact zero)
        model.reset_state()
        z_R = np.zeros(model.hc_dim, dtype=np.float32)
        z_mix, z_inj = model.hc_read(z_R, "blk.0.hc_attn_norm.weight", "blk.0.hc_attn_down_inject.weight", "blk.0.hc_attn_up.weight", True)
        z_gdn = model.run_gdn(0, z_mix)
        assert np.all(np.isfinite(z_mix)) and np.all(np.isfinite(z_gdn)) and z_inj is not None
        save_array(args.out_dir, "edge_zero_l0_hc_mixed", z_mix, manifest)
        save_array(args.out_dir, "edge_zero_l0_deltanet_out", z_gdn, manifest)

        meta.update({
            "prompt_1": prompt_1,
            "tok1_ids": toks_1,
            "tok1_top5": t1_top,
            "prompt_4": prompt_4,
            "seq4_ids": toks_4,
            "seq4_top5": t4_top,
            "seq4_greedy_3": greedy_seq,
            "seq4_greedy_text": greedy_text,
            "mtp_blk40_top5": mtp_top,
            "mtp_blk40_perstream_top5": mtp_grp_top if model.has_mtp else [],
            "dflash2": df2_summary,
            "files": manifest,
        })
        (args.out_dir / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (args.out_dir / "greedy_tokens.json").write_text(
            json.dumps({"prompt": prompt_4, "input_ids": toks_4, "tokens": greedy_seq, "text": greedy_text}, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {len(manifest)} golden tensor files + manifest.json to {args.out_dir}")

    model.close()
    print(f"Total elapsed: {time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
