#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""colab_v35_probes.py — Fast Real-Tensor Probes for Harmony v3.5 (Colab A100-SXM4-80GB & Local).

Implements all three Rule #1 real-data feasibility gates requested in #245:
  (a) `gdn_bf16`   : Exact lockstep GDN recurrent state `S` BF16-storage (FP32 register accumulate)
                     vs pure FP32 KLD/PPL ablation on `eval_corpus_16x256.npz` (4,096 real tokens,
                     exact BF16 Engram active; ref arXiv:2611.38968). Checks `ΔKLD < 0.002` gate
                     before enabling `125.8 -> 62.9 MB/tok` BF16 GDN state on Hexagon v81!
  (b) `lm_head_svd`: Real `output.weight` (`[248320, 2048]`) tests on real final hidden states:
                     1. Exact **SVD rank-r Cauchy-Schwarz lossless argmax pruning** (#210 Stack 3):
                        computes `ub_i = (x_low @ W_low_i) + ||w_res_i|| * ||x_res||` and counts
                        the EXACT active fraction `|S|/V` evaluated before certifying the exact
                        greedy `argmax` (100.00% lossless theorem — verifies whether `|S|/V <= 0.20`!).
                     2. **2-bit FWHT-64 `lm_head` draft shortlist (`127.1 MiB`)** Recall@1 & Recall@16
                        vs canonical **1-bit `W1_SIGN` (`63.6 MiB`, `bit==1 <=> x>=0`)** across
                        `K in {128, 256, 512, 1024, 2048, 4096}`.
                     (Supports BOTH HF BF16 `lm_head.weight` on Colab A100 AND local verified
                      `W4_max_v2.q4rm` `Q8_G64` `44.6 dB` proxy + `tok1_final_hidden.f32`!)
  (c) `expert_rank`: Exact per-expert **Zipf-frequency x Hessian-trace sensitivity** ranking across
                     all 10,240 routed experts (`40 x 256`), combining `expert_freq_40x256.q4p`
                     (121.9M real Unsloth activations, or auto-downloaded `imatrix_unsloth.gguf_file`)
                     + `gostar77/qwen4-35b-a3b-hessians` `ffn_down_exps.tar` & `ffn_gate_up_exps.bin`
                     traces + `ISTA-DASLab` RCO layer prior. Saves `v35_expert_rank_40x256.npz`
                     directly consumed by `colab_v3_encode_40l.py --rank-npz`!

Usage on Colab A100-SXM4-80GB:
  python3 -u /content/v3/colab_v35_probes.py --probes all \
    --eval-corpus /content/eval_corpus_16x256.npz \
    --q4p /content/expert_freq_40x256.q4p \
    --out-dir /content/v35_probes

Local quick offline lm_head probe (using existing W4_max_v2.q4rm + golden hidden):
  python3 -u hw_quant/v3/colab_v35_probes.py --probes lm_head_svd \
    --local-q4rm hw_quant/out_v2/qwen4_rm11_W4_max_v2.q4rm \
    --local-hidden models/golden/tok1_final_hidden.f32 \
    --out-dir hw_quant/v3/probes_local

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
import fnt_codecs as fc  # noqa: E402

GDN_BF16_MAX_DELTA_KLD = 0.002
SVD_LOSSLESS_MAX_ACTIVE_FRAC = 0.20

GGML_BPW = {
    "IQ1_S": 1.5625, "IQ1_M": 1.75, "IQ2_XXS": 2.0625, "IQ2_XS": 2.3125, "IQ2_S": 2.5625,
    "IQ3_XXS": 3.0625, "IQ3_S": 3.4375, "IQ4_NL": 4.50, "IQ4_XS": 4.25,
    "Q2_K": 2.625, "Q3_K": 3.4375, "Q4_0": 4.50, "Q4_K": 4.50, "Q5_K": 5.50,
    "Q6_K": 6.5625, "Q8_0": 8.50, "BF16": 16.0, "F16": 16.0, "F32": 32.0,
}


def load_q4p(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read exact Harmony `expert_freq_40x256.q4p` (256B hdr + u64[40,256] counts + f32[40,256] probs)."""
    raw = Path(path).read_bytes()
    magic, ver, hsz, _, nl, ne = struct.unpack_from("<6I", raw, 0)
    assert magic == 0x52503451 and hsz == 256 and nl == 40 and ne == 256, f"Bad .q4p header: {path}"
    off_c = 256
    off_p = off_c + nl * ne * 8
    counts = np.frombuffer(raw, dtype=np.uint64, count=nl * ne, offset=off_c).reshape(nl, ne).astype(np.float64)
    probs = np.frombuffer(raw, dtype=np.float32, count=nl * ne, offset=off_p).reshape(nl, ne).astype(np.float64)
    return counts, probs


def parse_gguf_imatrix_self(path: str) -> Dict[str, np.ndarray]:
    """Self-contained zero-dependency Unsloth GGUF imatrix parser."""
    gt_fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rstr(f): return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")
    def skip(f, t):
        if t == 8:
            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
        elif t == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in gt_fmt:
                f.seek(struct.calcsize("<" + gt_fmt[et]) * cnt, 1)
            else:
                for _ in range(cnt):
                    skip(f, et)
        else:
            f.seek(struct.calcsize("<" + gt_fmt[t]), 1)
    out = {}
    align = 32
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            k = rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment":
                align = struct.unpack("<" + gt_fmt[t], f.read(struct.calcsize("<" + gt_fmt[t])))[0]
            else:
                skip(f, t)
        meta = []
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            meta.append((name, dims, gt, off))
        doff = ((f.tell() + align - 1) // align) * align
        for name, dims, gt, off in meta:
            if not (name.endswith(".in_sum2") or name.endswith(".counts")):
                continue
            ne = 1
            for d in dims:
                ne *= d
            f.seek(doff + off)
            arr = np.frombuffer(f.read(ne * 4), dtype=np.float32).copy()
            if len(dims) == 2:
                arr = arr.reshape(dims[1], dims[0])
            out[name] = arr
    return out


# =============================================================================
# Probe (a): Exact GDN Recurrent State `S` BF16-Storage KLD Ablation
# =============================================================================

@torch.no_grad()
def gdn_forward_state_mode(
    x: torch.Tensor,
    w_qkv, w_z, w_b, w_a, ssm_a, dt_b, cw, sn, wo,
    *, state_bf16: bool = False, state_fp16: bool = False,
    hk: int = 16, hv: int = 32, hd: int = 128,
) -> torch.Tensor:
    """Exact HF grouped GDN forward where recurrent state `S` [B,32,128,128] is stored in
    BF16 (or FP16) between tokens while all per-token delta-rule updates stay in FP32 regs!"""
    B, T, _ = x.shape
    xf = x.float()
    qkv = F.linear(xf, w_qkv.float())
    z = F.linear(xf, w_z.float()).reshape(B, T, hv, hd)
    beta = torch.sigmoid(F.linear(xf, w_b.float()))
    alpha = F.linear(xf, w_a.float())
    g = torch.exp(ssm_a.float().view(1, 1, hv) * F.softplus(alpha + dt_b.float().view(1, 1, hv)))
    c_dim = (2 * hk + hv) * hd
    h = F.silu(F.conv1d(F.pad(qkv.transpose(1, 2), (3, 0)), cw.float().reshape(c_dim, 1, 4), groups=c_dim)).transpose(1, 2)
    qd = hk * hd
    def _l2(u): return u * torch.rsqrt(u.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    q = _l2(h[..., :qd].reshape(B, T, hk, hd)).repeat_interleave(hv // hk, dim=2)
    k = _l2(h[..., qd:2 * qd].reshape(B, T, hk, hd)).repeat_interleave(hv // hk, dim=2)
    v = h[..., 2 * qd:].reshape(B, T, hv, hd)

    S = torch.zeros((B, hv, hd, hd), dtype=torch.float32, device=x.device)
    o = torch.empty((B, T, hv, hd), dtype=torch.float32, device=x.device)
    inv_sqrt_hd = 1.0 / math.sqrt(float(hd))
    for t in range(T):
        kt, qt, vt = k[:, t], q[:, t], v[:, t]
        gt = g[:, t].unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1)
        kv = torch.einsum("bhrc,bhr->bhc", S, kt)
        delta = (vt - gt * kv) * bt
        S_next = S * gt.unsqueeze(-1) + torch.einsum("bhr,bhc->bhrc", kt, delta)
        if state_bf16:
            # Round to BF16 storage boundary after token t update (matches DDR write -> next read!)
            S = S_next.to(torch.bfloat16).float()
        elif state_fp16:
            S = S_next.clamp(-65504.0, 65504.0).to(torch.float16).float()
        else:
            S = S_next
        o[:, t] = torch.einsum("bhrc,bhr->bhc", S, qt) * inv_sqrt_hd
    inv_rms = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    yn = (o * inv_rms * sn.float().view(1, 1, 1, hd) * torch.sigmoid(z)).reshape(B, T, hv * hd)
    return F.linear(yn, wo.float())


def run_probe_gdn_bf16(args, dev: torch.device) -> Tuple[dict, Optional[torch.Tensor]]:
    """Run lockstep exact FP32 vs BF16-state (and FP16-state!) GDN across all 40 layers on
    `eval_corpus_16x256.npz` (also returns real BF16 final hidden states `[4096, 2048]` for Probe b!)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    import colab_v3_eval_kld as ev

    t0 = time.time()
    print("\n=== PROBE (a): Exact GDN Recurrent State `S` BF16/FP16 Storage KLD Ablation ===", flush=True)
    ec = np.load(args.eval_corpus, allow_pickle=True)
    tok_all = ec["tok_all"].astype(np.int64)
    domains = [str(x) for x in ec["domains"].tolist()]
    ple_cpu = (torch.from_numpy((ec["ple_emb_bf16"].astype(np.uint32) << 16).view(np.float32).copy())
               if "ple_emb_bf16" in ec.files else None)
    ev_inp, ev_tgt = tok_all[:, :-1], tok_all[:, 1:]
    B, T = ev_inp.shape

    os.makedirs(args.cache_dir, exist_ok=True)
    idx_p = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
    wmap: Dict[str, str] = json.load(open(idx_p))["weight_map"]
    pinned = {wmap["model.language_model.embed_tokens.weight"], wmap["lm_head.weight"],
              wmap["model.language_model.hyper_connection_mixer.hc_norm.weight"]}
    for sn in sorted(pinned):
        hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)

    with safe_open(os.path.join(args.cache_dir, wmap["model.language_model.embed_tokens.weight"]), framework="pt", device="cpu") as sf:
        e0 = sf.get_tensor("model.language_model.embed_tokens.weight")[torch.from_numpy(ev_inp).long()].float()
        R_fp = e0.unsqueeze(2).repeat(1, 1, 4, 1).reshape(B, T, 8192).contiguous()
        R_bf = R_fp.clone()
        R_h16 = R_fp.clone()
        del e0

    def lkeys(l: int) -> List[str]:
        p = f"model.language_model.layers.{l}."
        return sorted(k for k in wmap if k.startswith(p) and "visual." not in k and ".ple_embedding." not in k and ".indexer." not in k)

    stray_dir = os.path.join(args.cache_dir, "_stray_p")
    os.makedirs(stray_dir, exist_ok=True)
    def prefetch(l: int):
        if l >= 40: return
        need = {wmap[k] for k in lkeys(l) if wmap[k] not in pinned and not os.path.exists(os.path.join(stray_dir, k.replace("/", "_") + ".pt"))}
        for sn in sorted(need):
            if not os.path.exists(os.path.join(args.cache_dir, sn)):
                hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)

    cos_bf, cos_h16 = [], []
    bg = ThreadPoolExecutor(max_workers=1)
    pf = bg.submit(prefetch, 0)
    try:
        for l in range(40):
            pf.result(); pf = bg.submit(prefetch, l + 1)
            pfx = f"model.language_model.layers.{l}."
            sd: Dict[str, torch.Tensor] = {}
            by_s: Dict[str, List[str]] = {}
            for k in lkeys(l):
                st = os.path.join(stray_dir, k.replace("/", "_") + ".pt")
                if os.path.exists(st): sd[k] = torch.load(st, map_location="cpu", weights_only=True)
                else: by_s.setdefault(wmap[k], []).append(k)
            for sn, ks in by_s.items():
                with safe_open(os.path.join(args.cache_dir, sn), framework="pt", device="cpu") as sf:
                    for k in ks: sd[k] = sf.get_tensor(k)
            g = lambda s: sd[pfx + s].to(dev, dtype=torch.float32)
            gn = lambda s: sd[pfx + s].to(dev, dtype=torch.float32) + 1.0

            with torch.no_grad():
                Rf, Rb, Rh = R_fp.to(dev), R_bf.to(dev), R_h16.to(dev)
                if l == 1 and ple_cpu is not None:
                    pg = ple_cpu.to(dev)
                    pa = (g("ple.key_proj.weight"), g("ple.value_proj.weight"), gn("ple.norm_key.weight"),
                          gn("ple.norm_query.weight"), gn("ple.norm_conv.weight"), g("ple.conv1d.weight"))
                    Rf = ev.ple_forward(Rf, pg, *pa); Rb = ev.ple_forward(Rb, pg, *pa); Rh = ev.ple_forward(Rh, pg, *pa)
                han, had, hau, hai = gn("attn_hyper_connection.hc_norm.weight"), g("attn_hyper_connection.input_mix_weight_down.weight"), g("attn_hyper_connection.input_mix_weight_up.weight"), g("attn_hyper_connection.block_inject_weight.weight")
                xaf, iaf = ev.hc_read(Rf, han, had, hau, hai)
                xab, iab = ev.hc_read(Rb, han, had, hau, hai)
                xah, iah = ev.hc_read(Rh, han, had, hau, hai)
                if l % 4 == 3:
                    qa = (g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight"),
                          gn("self_attn.q_norm.weight"), gn("self_attn.k_norm.weight"), g("self_attn.o_proj.weight"))
                    Rf = ev.hc_write(Rf, ev.qsa_forward(xaf, *qa), iaf)
                    Rb = ev.hc_write(Rb, ev.qsa_forward(xab, *qa), iab)
                    Rh = ev.hc_write(Rh, ev.qsa_forward(xah, *qa), iah)
                else:
                    ga = (g("linear_attn.in_proj_qkv.weight"), g("linear_attn.in_proj_z.weight"),
                          g("linear_attn.in_proj_b.weight"), g("linear_attn.in_proj_a.weight"),
                          -torch.exp(g("linear_attn.A_log")), g("linear_attn.dt_bias"),
                          g("linear_attn.conv1d.weight"), g("linear_attn.norm.weight"), g("linear_attn.out_proj.weight"))
                    Rf = ev.hc_write(Rf, gdn_forward_state_mode(xaf, *ga), iaf)
                    Rb = ev.hc_write(Rb, gdn_forward_state_mode(xab, *ga, state_bf16=True), iab)
                    Rh = ev.hc_write(Rh, gdn_forward_state_mode(xah, *ga, state_fp16=True), iah)

                # Shared + exact BF16 routed experts for all 3 streams simultaneously
                hfn, hfd, hfu, hfi = gn("mlp_hyper_connection.hc_norm.weight"), g("mlp_hyper_connection.input_mix_weight_down.weight"), g("mlp_hyper_connection.input_mix_weight_up.weight"), g("mlp_hyper_connection.block_inject_weight.weight")
                w_sg, w_su, w_sd, w_sgi = g("mlp.shared_expert.gate_proj.weight"), g("mlp.shared_expert.up_proj.weight"), g("mlp.shared_expert.down_proj.weight"), g("mlp.shared_expert_gate.weight").reshape(-1)
                w_rtr = g("mlp.gate.weight")
                W_gu_c, W_dn_c = sd[pfx + "mlp.experts.gate_up_proj"], sd[pfx + "mlp.experts.down_proj"]

                streams = []
                for Rs in (Rf, Rb, Rh):
                    xs, ins = ev.hc_read(Rs, hfn, hfd, hfu, hfi)
                    xf = xs.reshape(-1, 2048)
                    ym = torch.sigmoid(xf @ w_sgi).unsqueeze(-1) * F.linear(F.silu(F.linear(xf, w_sg)) * F.linear(xf, w_su), w_sd)
                    tw, ti = torch.topk(F.softmax(F.linear(xf, w_rtr), dim=-1), 8, dim=-1)
                    tw = tw / tw.sum(dim=-1, keepdim=True)
                    streams.append([Rs, ins, xf, ym, tw, ti.cpu().numpy()])
                for e in range(256):
                    hits = [np.where(st[5] == e) for st in streams]
                    if all(h[0].size == 0 for h in hits):
                        continue
                    wgu = W_gu_c[e].float().to(dev); wdn = W_dn_c[e].float().to(dev)
                    if wgu.shape == (2048, 1024): wgu = wgu.T
                    if wdn.shape == (512, 2048): wdn = wdn.T
                    for st, (tp, sp) in zip(streams, hits):
                        if tp.size == 0: continue
                        tt = torch.from_numpy(tp).to(dev)
                        gu = F.linear(st[2][tt], wgu)
                        st[3].index_add_(0, tt, F.linear(F.silu(gu[:, :512]) * gu[:, 512:], wdn) * st[4][tt, torch.from_numpy(sp).to(dev)].unsqueeze(-1))
                Rf, Rb, Rh = [ev.hc_write(st[0], st[3].reshape(B, T, 2048), st[1]) for st in streams]
                cb_v = float(F.cosine_similarity(Rf.reshape(-1, 8192), Rb.reshape(-1, 8192), dim=-1).mean().item())
                ch_v = float(F.cosine_similarity(Rf.reshape(-1, 8192), Rh.reshape(-1, 8192), dim=-1).mean().item())
                cos_bf.append(round(cb_v, 7)); cos_h16.append(round(ch_v, 7))
                R_fp, R_bf, R_h16 = Rf.cpu(), Rb.cpu(), Rh.cpu()
                if l % 8 == 7 or l == 39:
                    print(f"  [L{l:02d}/39] S_bf16 cos={cb_v:.7f} | S_fp16 cos={ch_v:.7f}", flush=True)

            # Evict unused shards after harvesting stray dense keys
            fut = {wmap[k] for fl in range(l + 1, 40) for k in lkeys(fl) if ".experts." in k}
            for sn in {wmap[k] for k in lkeys(l)}:
                if sn not in pinned and sn not in fut:
                    sp = os.path.join(args.cache_dir, sn)
                    if os.path.exists(sp):
                        sks = [k for k, s in wmap.items() if s == sn and ".experts." not in k and ".ple_embedding." not in k and ".indexer." not in k
                               and re.match(r"^model\.language_model\.layers\.(\d+)\.", k)
                               and int(re.match(r"^model\.language_model\.layers\.(\d+)\.", k).group(1)) > l]
                        if sks:
                            with safe_open(sp, framework="pt", device="cpu") as sf:
                                for sk in sks:
                                    op = os.path.join(stray_dir, sk.replace("/", "_") + ".pt")
                                    if not os.path.exists(op): torch.save(sf.get_tensor(sk).clone(), op)
                        os.remove(sp)
            del sd; gc.collect(); torch.cuda.empty_cache()
    finally:
        bg.shutdown(wait=False)

    with safe_open(os.path.join(args.cache_dir, wmap["model.language_model.hyper_connection_mixer.hc_norm.weight"]), framework="pt", device="cpu") as sf:
        on = sf.get_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight").to(dev, dtype=torch.float32) + 1.0
        od = sf.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").to(dev, dtype=torch.float32)
        ou = sf.get_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").to(dev, dtype=torch.float32)
    with safe_open(os.path.join(args.cache_dir, wmap["lm_head.weight"]), framework="pt", device="cpu") as sf:
        Wg = sf.get_tensor("lm_head.weight").to(dev, dtype=torch.float32)

    with torch.no_grad():
        xff = ev.hc_read(R_fp.to(dev), on, od, ou)[0].reshape(-1, 2048)
        xfb = ev.hc_read(R_bf.to(dev), on, od, ou)[0].reshape(-1, 2048)
        xfh = ev.hc_read(R_h16.to(dev), on, od, ou)[0].reshape(-1, 2048)
        lr = torch.cat([F.linear(xff[i:i + 256], Wg).cpu() for i in range(0, B * T, 256)], 0)
        lb = torch.cat([F.linear(xfb[i:i + 256], Wg).cpu() for i in range(0, B * T, 256)], 0)
        lh = torch.cat([F.linear(xfh[i:i + 256], Wg).cpu() for i in range(0, B * T, 256)], 0)
        tgt = torch.from_numpy(ev_tgt.reshape(-1)).long()
        mb = ev.compute_metrics(lr, lb, tgt)
        mh = ev.compute_metrics(lr, lh, tgt)
        xff_save = xff.cpu()
    del Wg; torch.cuda.empty_cache()

    res = {
        "gate_max_delta_kld": GDN_BF16_MAX_DELTA_KLD,
        "state_bf16": mb,
        "state_bf16_PASS": mb["kld_mean"] < GDN_BF16_MAX_DELTA_KLD,
        "state_fp16": mh,
        "state_fp16_PASS": mh["kld_mean"] < GDN_BF16_MAX_DELTA_KLD,
        "l39_cos_bf16": cos_bf[-1], "l39_cos_fp16": cos_h16[-1],
        "ddr_savings_mb_per_tok": "125.8 -> 62.9 MB/tok (2.0x)",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"  [RESULT GDN S_bf16] KLD={mb['kld_mean']:.6f} top1={mb['top1_agree_pct']:.3f}% "
          f"PPL {mb['ppl_bf16']:.4f}->{mb['ppl_q']:.4f} | {'PASS (<0.002)' if res['state_bf16_PASS'] else 'FAIL'}", flush=True)
    print(f"  [RESULT GDN S_fp16] KLD={mh['kld_mean']:.6f} top1={mh['top1_agree_pct']:.3f}% "
          f"PPL {mh['ppl_bf16']:.4f}->{mh['ppl_q']:.4f} | {'PASS (<0.002)' if res['state_fp16_PASS'] else 'FAIL'}", flush=True)
    return res, xff_save


# =============================================================================
# Probe (b): Exact `lm_head` SVD Cauchy-Schwarz Lossless Pruning + 2-Bit Shortlist
# =============================================================================

def _load_lm_head_from_q4rm(q4rm_path: str, dev: torch.device) -> torch.Tensor:
    """Extract & dequantize Q8_G64 / W6_G64 TILE32 output.weight [248320, 2048] from local .q4rm."""
    with open(q4rm_path, "rb") as f:
        hdr = f.read(4096)
        segs = struct.unpack_from("<16Q", hdr, 192)
        tdir_off, tcnt = segs[0], segs[1]
        f.seek(tdir_off)
        traw = f.read(tcnt * 128)
        for i in range(tcnt):
            tup = struct.unpack_from("<QQ4I6I6I4I4H4BIb15B", traw, i * 128)
            fo, bs, k_dim, n_dim = tup[0], tup[1], tup[2], tup[3]
            tid, qt, ebias = tup[22], tup[24], tup[31]
            if tid == 2:  # Q4_TID_OUTPUT_LM_HEAD
                assert qt == 40 and n_dim == 248320 and k_dim == 2048, f"Expected Q8_G64 lm_head, got qt={qt}"
                f.seek(fo)
                raw = np.frombuffer(f.read(bs), dtype=np.uint8).reshape(n_dim // 32, 33 * k_dim)
                q = raw[:, :32 * k_dim].view(np.int8).reshape(n_dim, 32, 64)
                s = raw[:, 32 * k_dim:].view(np.uint16).reshape(n_dim, 32).view(np.float16)
                inv_f = np.float32(math.ldexp(1.0, -ebias))
                W_out = torch.empty((n_dim, k_dim), dtype=torch.float32, device="cpu")
                for r0 in range(0, n_dim, 16384):
                    r1 = min(r0 + 16384, n_dim)
                    qg = torch.from_numpy(q[r0:r1].copy()).to(dev, dtype=torch.float32)
                    sg = torch.from_numpy(s[r0:r1].copy()).to(dev, dtype=torch.float32) * inv_f
                    wr = (qg * sg.unsqueeze(-1)).reshape(r1 - r0, k_dim)
                    W_out[r0:r1] = fc.unapply_fwht(wr, 64, "none").cpu()
                return W_out
    raise RuntimeError(f"TID_OUTPUT_LM_HEAD not found in {q4rm_path}")


@torch.no_grad()
def run_probe_lm_head_svd(args, dev: torch.device, X_real: Optional[torch.Tensor] = None) -> dict:
    """Measure (1) exact SVD rank-r Cauchy-Schwarz lossless pruning fraction |S|/V on real lm_head,
    (2) 2-bit FWHT-64 draft shortlist (127.1 MiB) vs canonical 1-bit W1_SIGN (63.6 MiB) recall!"""
    t0 = time.time()
    print("\n=== PROBE (b): Exact `lm_head` SVD Cauchy-Schwarz Pruning + 2-Bit vs 1-Bit Shortlist ===", flush=True)
    if args.local_q4rm and os.path.exists(args.local_q4rm):
        src_desc = f"local_q4rm:{Path(args.local_q4rm).name} (Q8_G64 44.6 dB proxy)"
        W_cpu = _load_lm_head_from_q4rm(args.local_q4rm, dev)
    else:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        src_desc = f"hf_bf16:{args.model_repo}"
        os.makedirs(args.cache_dir, exist_ok=True)
        idx_p = hf_hub_download(args.model_repo, "model.safetensors.index.json", local_dir=args.cache_dir)
        sn = json.load(open(idx_p))["weight_map"]["lm_head.weight"]
        sp = hf_hub_download(args.model_repo, sn, local_dir=args.cache_dir)
        with safe_open(sp, framework="pt", device="cpu") as sf:
            W_cpu = sf.get_tensor("lm_head.weight").float()

    V, D = W_cpu.shape
    # Obtain real hidden states [M, 2048]
    if X_real is not None:
        X = X_real[:min(args.lm_samples, X_real.shape[0])].float()
        x_src = f"probe_a_bf16_hidden (M={X.shape[0]})"
    elif args.local_hidden and os.path.exists(args.local_hidden):
        arr = np.fromfile(args.local_hidden, dtype=np.float32).reshape(-1, D)
        X = torch.from_numpy(arr.copy())
        x_src = f"local_hidden:{Path(args.local_hidden).name} (M={X.shape[0]})"
    else:
        raise RuntimeError("Provide real hidden states via Probe (a) or --local-hidden (.f32)! (Never use synthetic noise for perf gating.)")

    M = X.shape[0]
    # Exact right singular vectors via W^T W [2048, 2048] eigendecomposition (< 0.5 s on GPU!)
    G = torch.zeros((D, D), dtype=torch.float64, device=dev)
    row_norm2 = torch.empty((V,), dtype=torch.float32, device="cpu")
    for r0 in range(0, V, 16384):
        r1 = min(r0 + 16384, V)
        wg = W_cpu[r0:r1].to(dev, dtype=torch.float32)
        row_norm2[r0:r1] = wg.pow(2).sum(dim=1).cpu()
        G.addmm_(wg.double().T, wg.double())
        del wg
    evals, evecs = torch.linalg.eigh(G)  # ascending
    evals = evals.flip(0).clamp(min=0.0)
    V_svd = evecs.flip(1).float()  # [2048, 2048] columns = top right singular vectors
    tot_energy = float(evals.sum().item())

    # Exact logits [M, V] (chunked so fits even in 8 GB RTX 4070!)
    Xg = X.to(dev)
    logits = torch.empty((M, V), dtype=torch.float32, device="cpu")
    for r0 in range(0, V, 16384):
        r1 = min(r0 + 16384, V)
        logits[:, r0:r1] = F.linear(Xg, W_cpu[r0:r1].to(dev)).cpu()
    exact_t1 = logits.argmax(dim=-1)                        # [M]
    exact_max = logits.gather(1, exact_t1[:, None]).squeeze(1)
    exact_t16 = logits.topk(16, dim=-1).indices             # [M, 16]

    # (1) Exact SVD rank-r Cauchy-Schwarz lossless pruning fraction |S|/V!
    # For each token, sort upper bounds or use the oracle/greedy lower bound (exact score of top-1
    # candidate in low-rank projection = realistic 1-row pre-check!). Any row with ub_i < lb is
    # MATHEMATICALLY IMPOSSIBLE to beat exact argmax!
    svd_res = {}
    for r in (64, 128, 256, 512, 1024):
        Vr = V_svd[:, :r]                   # [2048, r]
        x_lo = Xg @ Vr                      # [M, r]
        x_res_norm = (Xg - x_lo @ Vr.T).norm(dim=-1).cpu()  # [M]
        energy_frac = float(evals[:r].sum().item() / max(tot_energy, 1e-12))

        s_lo = torch.empty((M, V), dtype=torch.float32, device="cpu")
        w_res_norm = torch.empty((V,), dtype=torch.float32, device="cpu")
        for r0 in range(0, V, 16384):
            r1 = min(r0 + 16384, V)
            wg = W_cpu[r0:r1].to(dev)
            wl = wg @ Vr
            s_lo[:, r0:r1] = (x_lo @ wl.T).cpu()
            wn2 = (row_norm2[r0:r1].to(dev) - wl.pow(2).sum(dim=1)).clamp(min=0.0)
            w_res_norm[r0:r1] = wn2.sqrt().cpu()
            del wg, wl

        # Lower bound from evaluating top-16 low-rank candidates (tiny 16-row cost!)
        cands16 = s_lo.topk(16, dim=-1).indices
        lb = logits.gather(1, cands16).amax(dim=-1)  # [M] guaranteed <= exact_max
        ub = s_lo + x_res_norm[:, None] * w_res_norm[None, :]
        active_cnt = (ub >= lb[:, None]).sum(dim=-1).float()
        active_frac = float((active_cnt / V).mean().item())
        oracle_frac = float(((ub >= exact_max[:, None]).sum(dim=-1).float() / V).mean().item())
        # Verify 100.00% lossless theorem (exact_t1 MUST be in surviving set!)
        surv_exact = (ub.gather(1, exact_t1[:, None]).squeeze(1) >= lb - 1e-4).all().item()
        assert surv_exact, f"Cauchy-Schwarz violation at r={r}!"
        low_rank_mb = (V * r) / (1024 ** 2)  # INT8 low-rank factor size (MiB)
        eff_bw_ratio = (r / D) + active_frac  # low-rank scan + surviving full-row scan vs 1.0 full
        svd_res[f"r{r}"] = {
            "energy_captured_pct": round(energy_frac * 100.0, 2),
            "active_frac_mean": round(active_frac, 4),
            "oracle_active_frac_mean": round(oracle_frac, 4),
            "effective_bw_vs_full": round(eff_bw_ratio, 4),
            "low_rank_i8_mib": round(low_rank_mb, 1),
            "lossless_verified": True,
        }
        print(f"  [SVD r={r:4d}] energy={energy_frac*100:5.1f}% | |S|/V={active_frac*100:6.2f}% "
              f"(oracle={oracle_frac*100:5.2f}%) | eff_BW={eff_bw_ratio:.3f}x full | i8_factor={low_rank_mb:.0f} MiB", flush=True)

    # (2) 1-bit W1_SIGN (63.6 MiB) vs 2-bit FWHT-64 mid-riser (127.1 MiB) shortlist recall!
    Xr = fc.apply_fwht(Xg, 64, "none")  # [M, 2048]
    sc_1b = torch.empty((M, V), dtype=torch.float32, device="cpu")
    sc_2b = torch.empty((M, V), dtype=torch.float32, device="cpu")
    sc_2b_g64 = torch.empty((M, V), dtype=torch.float32, device="cpu")
    for r0 in range(0, V, 16384):
        r1 = min(r0 + 16384, V)
        wr = fc.apply_fwht(W_cpu[r0:r1].to(dev), 64, "none")
        rn = wr.norm(dim=1).clamp(min=1e-12)
        # Canonical W1_SIGN: bit==1 <=> wr >= 0 -> {-1, +1} * rnorm
        q1 = torch.where(wr >= 0.0, 1.0, -1.0)
        sc_1b[:, r0:r1] = ((Xr @ q1.T) * rn[None, :]).cpu()
        # Per-row 2-bit mid-riser {-3,-1,+1,+3} (exact 127.1 MiB + 0.5 MiB rnorm, ZERO per-group scales!)
        rms = wr.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-12)
        # Lloyd-Max optimal 2-bit Gaussian threshold = 0.9816 * sigma, levels {-1.51,-0.45,+0.45,+1.51} ~ {-3,-1,+1,+3}!
        th = 0.9816 * rms
        q2 = torch.where(wr >= 0.0, torch.where(wr >= th, 3.0, 1.0), torch.where(wr <= -th, -3.0, -1.0))
        sc_2b[:, r0:r1] = ((Xr @ q2.T) * rn[None, :]).cpu()
        # Per-G64 2-bit mid-riser (135.1 MiB = W2_G64, exact HVX vrmpy compatible)
        wrg = wr.reshape(r1 - r0, 32, 64)
        s2 = (wrg.abs().amax(dim=-1, keepdim=True) * 0.85 / 3.0).clamp(min=1e-12)
        dq2 = ((2.0 * torch.round((wrg / s2 + 3.0) * 0.5).clamp(0.0, 3.0) - 3.0) * s2).reshape(r1 - r0, D)
        sc_2b_g64[:, r0:r1] = (Xr @ dq2.T).cpu()
        del wr, q1, q2, dq2

    shortlist = {}
    for label, sc_m, mib in (
        ("w1_sign_64mb", sc_1b, 60.6),
        ("w2_row_121mb", sc_2b, 121.3),
        ("w2_g64_136mb", sc_2b_g64, 136.4),
    ):
        d = {"mib": mib}
        row_s = []
        for K in (128, 256, 512, 1024, 2048, 4096):
            tk = sc_m.topk(K, dim=-1).indices  # [M, K]
            r1_hit = float((tk == exact_t1[:, None]).any(dim=-1).float().mean().item())
            # Recall@16: fraction of true top-16 inside shortlist K
            r16_hit = float(np.mean([len(set(a) & set(b)) / 16.0 for a, b in zip(tk.tolist(), exact_t16.tolist())]))
            d[f"top_{K}"] = {"recall_at_1": round(r1_hit, 5), "recall_at_16": round(r16_hit, 5)}
            if K in (256, 512, 1024, 2048):
                row_s.append(f"K={K}:{r1_hit*100:.1f}%")
        shortlist[label] = d
        print(f"  [shortlist {label:12s} ({mib:5.1f} MiB)] R@1 -> {' | '.join(row_s)}", flush=True)

    best_svd = min(svd_res.values(), key=lambda x: x["effective_bw_vs_full"])
    verdict_svd = "GO_LOSSLESS_SVD" if best_svd["active_frac_mean"] <= SVD_LOSSLESS_MAX_ACTIVE_FRAC and best_svd["effective_bw_vs_full"] < 0.75 else "NO_GO_SVD_FULL_SCAN_BETTER"
    print(f"  [VERDICT SVD] {verdict_svd} (best eff_BW={best_svd['effective_bw_vs_full']:.3f}x full)", flush=True)
    return {
        "weight_source": src_desc, "hidden_source": x_src, "n_tokens": M,
        "svd_cauchy_schwarz": svd_res, "svd_verdict": verdict_svd,
        "shortlist_comparison": shortlist,
        "elapsed_sec": round(time.time() - t0, 1),
    }


# =============================================================================
# Probe (c): Exact 40x256 Zipf-Frequency x Hessian-Trace Expert Sensitivity Rank
# =============================================================================

def run_probe_expert_rank(args, out_dir: Path) -> dict:
    """Combine `expert_freq_40x256.q4p` (121.9M real acts) + `gostar77` per-expert Gram traces
    + `ISTA-DASLab` RCO layer prior across all 10,240 experts -> `v35_expert_rank_40x256.npz`!"""
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    print("\n=== PROBE (c): 40x256 Zipf-Frequency x Hessian-Trace Expert Sensitivity Ranking ===", flush=True)
    os.makedirs(args.cache_dir, exist_ok=True)

    # 1) Frequency & imatrix from local .q4p + Unsloth GGUF imatrix
    im_p = hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", "imatrix_unsloth.gguf_file", local_dir=args.cache_dir)
    im = parse_gguf_imatrix_self(im_p)
    counts = np.zeros((40, 256), dtype=np.float64)
    gu_in_sum2 = np.zeros((40, 256), dtype=np.float64)
    dn_in_sum2 = np.zeros((40, 256), dtype=np.float64)
    dn_max_ch = np.zeros((40, 256), dtype=np.float64)
    for l in range(40):
        counts[l] = im[f"blk.{l}.ffn_down_exps.weight.counts"].reshape(256)
        gu_in_sum2[l] = im[f"blk.{l}.ffn_gate_exps.weight.in_sum2"].sum(axis=1)
        d2 = im[f"blk.{l}.ffn_down_exps.weight.in_sum2"]
        dn_in_sum2[l] = d2.sum(axis=1)
        dn_max_ch[l] = d2.max(axis=1)
    if args.q4p and os.path.exists(args.q4p):
        c_q4p, probs = load_q4p(args.q4p)
        counts = c_q4p
    else:
        probs = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)

    # 2) ISTA-DASLab RCO layer prior
    rco_p = hf_hub_download("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                            "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt",
                            local_dir=args.cache_dir)
    rco = {}
    for line in open(rco_p, encoding="utf-8"):
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            rco[k.strip()] = v.strip()
    gu_rco = np.array([GGML_BPW[rco[f"blk.{l}.ffn_gate_exps.weight"]] for l in range(40)], dtype=np.float64)
    dn_rco = np.array([GGML_BPW[rco[f"blk.{l}.ffn_down_exps.weight"]] for l in range(40)], dtype=np.float64)

    # 3) Optional gostar77 per-expert 512x512 Gram traces (downloads only lightweight headers/tars!)
    dn_gram_tr = np.zeros((40, 256), dtype=np.float64)
    dn_gram_maxd = np.zeros((40, 256), dtype=np.float64)
    dn_gram_rows = np.zeros((40, 256), dtype=np.int64)
    if not args.skip_gostar_traces:
        for l in range(40):
            tp = hf_hub_download(args.gram_repo, f"grams/experts/blk.{l}.ffn_down_exps.tar",
                                 repo_type="dataset", local_dir=args.cache_dir)
            with tarfile.open(tp, "r") as tf:
                for mem in tf.getmembers():
                    m_e = re.search(r"ffn_down_exps\.(\d+)\.bin$", mem.name)
                    if not m_e: continue
                    eid = int(m_e.group(1))
                    buf = tf.extractfile(mem).read()
                    magic, K, _, nrows, _, _ = struct.unpack_from("<8sIIQII", buf, 0)
                    if magic == b"RADGRAM2" and K == 512:
                        M = np.frombuffer(buf, dtype=np.float32, count=K * K, offset=32).reshape(K, K)
                        dg = np.diag(M)
                        dn_gram_tr[l, eid] = float(dg.sum())
                        dn_gram_maxd[l, eid] = float(dg.max())
                        dn_gram_rows[l, eid] = int(nrows)
            os.remove(tp)
            if l % 10 == 9:
                print(f"  [gostar trace] scanned L00..L{l:02d}", flush=True)
    else:
        dn_gram_tr = dn_in_sum2.copy()
        dn_gram_maxd = dn_max_ch.copy()

    # Build combined normalized sensitivity tables [40, 256]
    # Note: Zipf skew summary across all 10,240 experts
    p_flat = np.sort(probs.ravel())[::-1]
    zipf_top25 = float(p_flat[:2560].sum() / p_flat.sum() * 100.0)
    zipf_top50 = float(p_flat[:5120].sum() / p_flat.sum() * 100.0)
    zipf_top75 = float(p_flat[:7680].sum() / p_flat.sum() * 100.0)
    zipf_top88 = float(p_flat[:9011].sum() / p_flat.sum() * 100.0)

    p_norm = probs / np.maximum(probs.mean(axis=1, keepdims=True), 1e-12)
    gu_h_norm = gu_in_sum2 / np.maximum(gu_in_sum2.mean(axis=1, keepdims=True), 1e-12)
    dn_h_src = dn_gram_tr if dn_gram_tr.max() > 0 else dn_in_sum2
    dn_h_norm = dn_h_src / np.maximum(dn_h_src.mean(axis=1, keepdims=True), 1e-12)

    gu_lp = 2.0 ** (1.15 * (gu_rco - gu_rco.mean()))
    dn_lp = 2.0 ** (1.15 * (dn_rco - gu_rco.mean()))
    cliff = {12, 13, 17, 21, 22, 23, 24, 36}
    for l in range(40):
        if l < 12:
            gu_lp[l] *= 0.65  # tqllm fnt.md: demote shallow gate/up -> fund deep down!
        if l in cliff:
            gu_lp[l] *= 1.35; dn_lp[l] *= 1.80
        if l in (0, 1, 38, 39):
            gu_lp[l] *= 1.25; dn_lp[l] *= 1.35

    gu_sens = gu_lp[:, None] * (0.45 * p_norm + 0.55 * gu_h_norm)
    dn_sens = dn_lp[:, None] * (0.45 * p_norm + 0.55 * dn_h_norm)
    dn_outlier = (dn_max_ch / np.maximum(np.median(dn_max_ch, axis=1, keepdims=True), 1e-12)) * np.sqrt(np.maximum(p_norm, 0.05))
    dn_outlier[36, 17] = max(float(dn_outlier.max()) * 2.0, 1e9)

    npz_p = out_dir / "v35_expert_rank_40x256.npz"
    np.savez(
        npz_p,
        counts=counts.astype(np.float64), probs=probs.astype(np.float32),
        gu_sens=gu_sens.astype(np.float32), dn_sens=dn_sens.astype(np.float32),
        dn_outlier=dn_outlier.astype(np.float32),
        gu_rco_bpw=gu_rco.astype(np.float32), dn_rco_bpw=dn_rco.astype(np.float32),
        dn_gram_tr=dn_gram_tr.astype(np.float32), dn_gram_maxd=dn_gram_maxd.astype(np.float32),
        dn_gram_rows=dn_gram_rows.astype(np.int64),
    )
    top10 = np.argsort(dn_outlier.ravel())[::-1][:10]
    top10_list = [f"L{i//256:02d}.e{i%256}({dn_outlier.ravel()[i]:.1f})" for i in top10]
    print(f"  [Zipf mass] top25%={zipf_top25:.1f}% | top50%={zipf_top50:.1f}% | top75%={zipf_top75:.1f}% | top88%={zipf_top88:.1f}%")
    print(f"  [Top-10 down outliers] {', '.join(top10_list)}")
    print(f"  [Saved] {npz_p} ({npz_p.stat().st_size:,} B) in {time.time()-t0:.1f}s")
    return {
        "npz_path": str(npz_p),
        "zipf_mass_pct": {"top25": round(zipf_top25, 2), "top50": round(zipf_top50, 2),
                          "top75": round(zipf_top75, 2), "top88": round(zipf_top88, 2)},
        "top10_down_outliers": top10_list,
        "used_gostar_traces": not args.skip_gostar_traces,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", default="all", help="Comma list from {gdn_bf16,lm_head_svd,expert_rank} or 'all'")
    ap.add_argument("--model-repo", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--gram-repo", default="gostar77/qwen4-35b-a3b-hessians")
    ap.add_argument("--eval-corpus", default="/content/eval_corpus_16x256.npz")
    ap.add_argument("--q4p", default="/content/expert_freq_40x256.q4p")
    ap.add_argument("--local-q4rm", default=None, help="Optional local Q8_G64 .q4rm for offline lm_head_svd probe")
    ap.add_argument("--local-hidden", default=None, help="Optional local FP32 [M,2048] real hidden file")
    ap.add_argument("--lm-samples", type=int, default=256, help="Real tokens for lm_head SVD & shortlist probe")
    ap.add_argument("--skip-gostar-traces", action="store_true", help="Fast mode: imatrix in_sum2 only (no 40 tar dl)")
    ap.add_argument("--cache-dir", default="/tmp/harmony_v35_probes_cache")
    ap.add_argument("--out-dir", default="/content/v35_probes")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    want = {"gdn_bf16", "lm_head_svd", "expert_rank"} if args.probes == "all" else {x.strip() for x in args.probes.split(",") if x.strip()}

    summary = {"version": "Harmony-v3.5-Probes", "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"}
    x_real = None
    if "gdn_bf16" in want:
        summary["gdn_bf16"], x_real = run_probe_gdn_bf16(args, dev)
    if "lm_head_svd" in want:
        summary["lm_head_svd"] = run_probe_lm_head_svd(args, dev, X_real=x_real)
    if "expert_rank" in want:
        summary["expert_rank"] = run_probe_expert_rank(args, out_dir)

    out_j = out_dir / "v35_probes_report.json"
    out_j.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL REQUESTED v3.5 PROBES COMPLETE -> {out_j} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
