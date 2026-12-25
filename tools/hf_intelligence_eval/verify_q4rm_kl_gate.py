#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
verify_q4rm_kl_gate.py — Exact Bilingual (EN + Arabic MSA/Gulf) KL Divergence,
Top-1 Argmax Agreement, and Perplexity Gate comparing untouched upstream
`Qwen/Qwen4-35B-A3B` against exact shipped Harmony `.q4rm` + `.q4e2` weights
decoded bit-exact through `libq4_dequant.so`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from transformers import AutoTokenizer  # noqa: E402
from q4rm_q4e2_adapter import (  # noqa: E402
    Q4E2EngramReader,
    Q4RMCheckpoint,
    Q4RMReader,
    patch_arch_engram_q4e2,
)

DEFAULT_PROMPTS = [
    ("en_eval", "Explain why hardware-specific trellis quantization preserves model intelligence better than uniform rounding on mobile NPU accelerators."),
    ("en_eval", "Write a clean C11 function that computes a 64-point Fast Walsh-Hadamard Transform in place with zero heap allocation."),
    ("en_eval", "In quantum mechanics, the uncertainty principle places a fundamental limit on the precision with which certain pairs of physical properties can be known simultaneously."),
    ("en_eval", "Summarize the key differences between linear recurrent gated delta networks and full softmax self-attention across long 128K contexts."),
    ("en_eval", "A lock-free single-producer single-consumer ring buffer uses acquire-release atomic memory ordering to avoid data races without kernel mutexes."),
    ("en_eval", "Describe how mixed-precision sparse mixture-of-experts routing balances memory bandwidth limits and accuracy on 16 GB smartphones."),
    ("en_eval", "Given an array of integers sorted in ascending order, prove that binary search locates any target index or confirms absence in O(log n) comparisons."),
    ("en_eval", "Compare direct DMA transfers into tightly coupled SRAM against L2-cached loads when streaming multi-gigabyte neural network weights."),
    ("ar_msa", "تعد مدينة الرياض عاصمة المملكة العربية السعودية ومركزاً رئيسياً للابتكار والتقنية والاقتصاد في المنطقة، وتشهد تطوراً متسارعاً في مجالات الذكاء الاصطناعي."),
    ("ar_msa", "اشرح باختصار مبدأ عمل الشبكات العصبية المختلطة الخبراء وكيف تساعد في تشغيل نماذج لغوية ضخمة بكفاءة عالية على الهواتف الذكية دون الحاجة للاتصال بالإنترنت."),
    ("ar_gulf", "هلا والله، وش أخبارك اليوم؟ نبي نتأكد إن الذكاء الاصطناعي شغال على الجوال بسرعة ممتازة وبخصوصية كاملة بدون إنترنت وبالعربي الصحيح."),
    ("ar_gulf", "الجو اليوم في الرياض مرة حلو بالليل، وش رايك نكتب خطة واضحة لاختبار جودة النماذج الصوتية والنصية قبل ما نطلق النسخة الجديدة؟"),
]


def run_forward_40l(arch, ids_cpu: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        x = arch.embed(ids_cpu).to(dtype=torch.float16).cpu()
        with arch.ple_cache(range(arch.n_layers), ids_cpu):
            for l in range(arch.n_layers):
                layer = arch.build_layer(l)
                y = arch.run_layer(layer, l, x.to(arch.dev, dtype=torch.float16), ids=ids_cpu)
                x = y.cpu()
                del layer, y
                gc.collect()
                torch.cuda.empty_cache()
        hf = arch.final(x.to(arch.dev, dtype=torch.float16))
        head = arch.head_weight().to(arch.dev, dtype=torch.float16)
        logits = arch.logits(hf, head).float().cpu()
        del hf, head
        torch.cuda.empty_cache()
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--q4rm", required=True)
    ap.add_argument("--q4e2", required=True)
    ap.add_argument("--lib-path", default=None)
    ap.add_argument("--fitq-repo", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.fitq_repo:
        sys.path.insert(0, args.fitq_repo)
    from fitq.convert.families.qwen4x import Qwen4ExpArch

    tok = AutoTokenizer.from_pretrained(args.hf_dir, trust_remote_code=True)
    eos = int(tok.eos_token_id or 248044)
    seqs = [tok.encode(txt, add_special_tokens=False)[:128] for _, txt in DEFAULT_PROMPTS]
    max_len = max(len(s) for s in seqs)
    ids_np = np.full((len(seqs), max_len), eos, dtype=np.int64)
    lens = []
    for i, s in enumerate(seqs):
        ids_np[i, : len(s)] = s
        lens.append(len(s))
    ids_cpu = torch.from_numpy(ids_np)

    t0 = time.time()
    arch_orig = Qwen4ExpArch(args.hf_dir, device=args.device, dtype=torch.float16)
    arch_orig.configure_expert_offload("never")
    lg_orig = run_forward_40l(arch_orig, ids_cpu)
    del arch_orig
    gc.collect()
    torch.cuda.empty_cache()

    arch_harm = Qwen4ExpArch(args.hf_dir, device=args.device, dtype=torch.float16)
    q4rm = Q4RMReader(args.q4rm, lib_path=args.lib_path)
    q4e2 = Q4E2EngramReader(args.q4e2, lib_path=args.lib_path)
    arch_harm.ck = Q4RMCheckpoint(arch_harm.ck, q4rm)
    arch_harm._load_ends()
    patch_arch_engram_q4e2(arch_harm, q4e2)
    arch_harm.configure_expert_offload("never")
    lg_harm = run_forward_40l(arch_harm, ids_cpu)
    q4rm.close()
    q4e2.close()

    def _stats(indices):
        kls, t1s, nll_o, nll_h = [], [], [], []
        for idx in indices:
            L = lens[idx] - 1
            if L <= 0:
                continue
            lo = lg_orig[idx, :L]
            lh = lg_harm[idx, :L]
            tgt = ids_cpu[idx, 1 : L + 1]
            po = torch.log_softmax(lo, dim=-1)
            ph = torch.log_softmax(lh, dim=-1)
            kl = (po.exp() * (po - ph)).sum(dim=-1)
            kls.append(kl.numpy())
            t1s.append((lo.argmax(dim=-1) == lh.argmax(dim=-1)).float().numpy())
            nll_o.append((-po.gather(-1, tgt[:, None]).squeeze(-1)).numpy())
            nll_h.append((-ph.gather(-1, tgt[:, None]).squeeze(-1)).numpy())
        kl_m = float(np.concatenate(kls).mean())
        t1_m = float(np.concatenate(t1s).mean()) * 100.0
        po_m = math.exp(float(np.concatenate(nll_o).mean()))
        ph_m = math.exp(float(np.concatenate(nll_h).mean()))
        return {
            "n_seqs": len(indices),
            "kl_div": round(kl_m, 6),
            "top1_match_pct": round(t1_m, 2),
            "orig_ppl": round(po_m, 4),
            "harm_ppl": round(ph_m, 4),
            "delta_ppl": round(ph_m - po_m, 4),
        }

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_prompts": len(DEFAULT_PROMPTS),
        "ALL": _stats(list(range(len(DEFAULT_PROMPTS)))),
        "en_eval": _stats([i for i, (g, _) in enumerate(DEFAULT_PROMPTS) if g == "en_eval"]),
        "ar_msa_gulf": _stats([i for i, (g, _) in enumerate(DEFAULT_PROMPTS) if g.startswith("ar")]),
        "ar_msa": _stats([i for i, (g, _) in enumerate(DEFAULT_PROMPTS) if g == "ar_msa"]),
        "ar_gulf": _stats([i for i, (g, _) in enumerate(DEFAULT_PROMPTS) if g == "ar_gulf"]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
