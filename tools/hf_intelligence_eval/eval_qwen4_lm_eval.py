#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
eval_qwen4_lm_eval.py — Official EleutherAI lm-evaluation-harness (lm_eval)
side-by-side Core LLM intelligence benchmark comparing untouched upstream
`Qwen/Qwen4-35B-A3B` against exact shipped Harmony `V6-B` (`.q4rm` + `.q4e2`)
decoded bit-exact through `libq4_dequant.so`.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import lm_eval  # noqa: E402
from lm_eval.api.instance import Instance  # noqa: E402
from lm_eval.api.model import LM  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from q4rm_q4e2_adapter import (  # noqa: E402
    Q4E2EngramReader,
    Q4RMCheckpoint,
    Q4RMReader,
    patch_arch_engram_q4e2,
)


class HarmonyQwen4StreamingLM(LM):
    """Exact 40-layer streaming lm-evaluation-harness LM adapter for Qwen4-35B-A3B."""

    def __init__(
        self,
        *,
        mode: str,
        hf_dir: str,
        q4rm_path: str | None = None,
        q4e2_path: str | None = None,
        lib_path: str | None = None,
        device: str = "cuda:0",
        max_length: int = 2048,
        max_sweep_tokens: int = 1_500_000,
        micro_batch_tokens: int = 16384,
        max_micro_batch_rows: int = 128,
    ):
        super().__init__()
        from fitq.convert.families.qwen4x import Qwen4ExpArch

        self.mode = mode
        self.device_str = device
        self._max_length = max_length
        self.max_sweep_tokens = max_sweep_tokens
        self.micro_batch_tokens = micro_batch_tokens
        self.max_micro_batch_rows = max_micro_batch_rows

        self.tokenizer = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
        self.eos_id = int(self.tokenizer.eos_token_id or 248044)

        self.arch = Qwen4ExpArch(hf_dir, device=device, dtype=torch.float16)
        self.q4rm = None
        self.q4e2 = None
        if mode == "harmony":
            if not q4rm_path or not q4e2_path:
                raise ValueError("--q4rm and --q4e2 are required for --mode harmony")
            self.q4rm = Q4RMReader(q4rm_path, lib_path=lib_path)
            self.q4e2 = Q4E2EngramReader(q4e2_path, lib_path=lib_path)
            self.arch.ck = Q4RMCheckpoint(self.arch.ck, self.q4rm)
            self.arch._load_ends()
            patch_arch_engram_q4e2(self.arch, self.q4e2)
        elif mode != "original":
            raise ValueError(f"Unknown mode: {mode}")

        self.arch.configure_expert_offload("never")
        self._head_cpu = self.arch.head_weight().to(dtype=torch.float16).cpu()

    @property
    def eot_token_id(self) -> int:
        return self.eos_id

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return 16

    @property
    def device(self):
        return torch.device(self.device_str)

    def tok_encode(self, string: str, add_special_tokens: bool = False) -> list[int]:
        return self.tokenizer.encode(string, add_special_tokens=add_special_tokens)

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]
        whole_enc = self.tok_encode(context + continuation, add_special_tokens=False)
        context_enc = self.tok_encode(context, add_special_tokens=False)
        return context_enc, whole_enc[len(context_enc) :]

    def _bucket_len(self, length: int) -> int:
        for b in (16, 24, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512, 768, 1024, 1536, 2048):
            if length <= b:
                return b
        return self._max_length

    def _score_jobs_fused(self, jobs: list[dict[str, Any]]) -> dict[int, tuple[float, bool]]:
        buckets: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for jb in jobs:
            buckets[self._bucket_len(len(jb["inp"]))].append(jb)

        sweeps: list[list[tuple[int, list[dict[str, Any]]]]] = []
        cur_sweep: list[tuple[int, list[dict[str, Any]]]] = []
        cur_toks = 0
        for b in sorted(buckets.keys()):
            blist = buckets[b]
            idx = 0
            while idx < len(blist):
                room = max(1, (self.max_sweep_tokens - cur_toks) // b)
                take = blist[idx : idx + room]
                cur_sweep.append((b, take))
                cur_toks += len(take) * b
                idx += len(take)
                if cur_toks >= self.max_sweep_tokens:
                    sweeps.append(cur_sweep)
                    cur_sweep = []
                    cur_toks = 0
        if cur_sweep:
            sweeps.append(cur_sweep)

        results: dict[int, tuple[float, bool]] = {}
        for sw_i, sweep in enumerate(sweeps):
            t_sw = time.time()
            sw_ids: list[torch.Tensor] = []
            sw_hs: list[torch.Tensor] = []
            sw_jobs: list[list[dict[str, Any]]] = []

            for b, blist in sweep:
                arr = np.full((len(blist), b), self.eos_id, dtype=np.int64)
                for r, jb in enumerate(blist):
                    seq = jb["inp"]
                    arr[r, : len(seq)] = seq
                sw_ids.append(torch.from_numpy(arr))
                sw_jobs.append(blist)

            with torch.no_grad():
                for t_ids in sw_ids:
                    n_rows, b = t_ids.shape
                    mb = max(1, self.micro_batch_tokens // b)
                    chunks = [
                        self.arch.embed(t_ids[i : i + mb]).to(dtype=torch.float16).cpu()
                        for i in range(0, n_rows, mb)
                    ]
                    sw_hs.append(torch.cat(chunks, dim=0))

                with self.arch.ple_cache(range(self.arch.n_layers), *sw_ids):
                    for l in range(self.arch.n_layers):
                        layer = self.arch.build_layer(l)
                        for bi in range(len(sw_ids)):
                            t_ids = sw_ids[bi]
                            hs_b = sw_hs[bi]
                            n_rows, b = t_ids.shape
                            mb = min(self.max_micro_batch_rows, max(1, self.micro_batch_tokens // b))
                            out_chunks = []
                            for i in range(0, n_rows, mb):
                                x_mb = hs_b[i : i + mb].to(self.arch.dev, dtype=torch.float16)
                                y_mb = self.arch.run_layer(layer, l, x_mb, ids=t_ids[i : i + mb])
                                out_chunks.append(y_mb.cpu())
                            sw_hs[bi] = torch.cat(out_chunks, dim=0)
                        del layer
                        gc.collect()
                        torch.cuda.empty_cache()

                head_gpu = self._head_cpu.to(self.arch.dev, dtype=torch.float16)
                for bi in range(len(sw_ids)):
                    hs_b = sw_hs[bi]
                    blist = sw_jobs[bi]
                    gather_rows = []
                    gather_pos = []
                    job_slices = []
                    cursor = 0
                    for r, jb in enumerate(blist):
                        if jb["kind"] == "single_tok_group":
                            gather_rows.append(r)
                            gather_pos.append(len(jb["inp"]) - 1)
                            job_slices.append((cursor, cursor + 1, jb))
                            cursor += 1
                        else:
                            sp = jb["start_pos"]
                            clen = len(jb["cont_ids"])
                            for p in range(sp, sp + clen):
                                gather_rows.append(r)
                                gather_pos.append(p)
                            job_slices.append((cursor, cursor + clen, jb))
                            cursor += clen

                    if cursor == 0:
                        continue
                    h_sel = hs_b[torch.tensor(gather_rows, dtype=torch.long), torch.tensor(gather_pos, dtype=torch.long)]
                    pos_to_queries: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
                    req_acc: dict[int, list[Any]] = {}
                    for s0, _s1, jb in job_slices:
                        if jb["kind"] == "single_tok_group":
                            for req_idx, tok_id in jb["choices"]:
                                req_acc[req_idx] = [0.0, True]
                                pos_to_queries[s0].append((req_idx, tok_id))
                        else:
                            req_idx = jb["req_idx"]
                            req_acc[req_idx] = [0.0, True]
                            for k, tok_id in enumerate(jb["cont_ids"]):
                                pos_to_queries[s0 + k].append((req_idx, tok_id))

                    for c0 in range(0, cursor, 128):
                        c1 = min(cursor, c0 + 128)
                        hc = h_sel[c0:c1].to(self.arch.dev, dtype=torch.float16).unsqueeze(1)
                        hf = self.arch.final(hc).squeeze(1)
                        lg = self.arch.logits(hf, head_gpu).float()
                        lse_np = torch.logsumexp(lg, dim=-1).cpu().numpy()
                        top1 = lg.argmax(dim=-1).cpu().numpy()
                        q_rows, q_toks, q_meta = [], [], []
                        for p_abs in range(c0, c1):
                            for req_idx, tok_id in pos_to_queries[p_abs]:
                                q_rows.append(p_abs - c0)
                                q_toks.append(tok_id)
                                q_meta.append((req_idx, p_abs - c0, tok_id))
                        if q_rows:
                            vals = lg[
                                torch.tensor(q_rows, device=self.arch.dev, dtype=torch.long),
                                torch.tensor(q_toks, device=self.arch.dev, dtype=torch.long),
                            ].cpu().numpy()
                            for val, (req_idx, lr_i, tok_id) in zip(vals, q_meta):
                                req_acc[req_idx][0] += float(val) - float(lse_np[lr_i])
                                if int(top1[lr_i]) != int(tok_id):
                                    req_acc[req_idx][1] = False
                    for req_idx, (slp, ig) in req_acc.items():
                        results[req_idx] = (float(slp), bool(ig))

                del head_gpu
                sw_hs.clear()
                gc.collect()
                torch.cuda.empty_cache()

            print(f"[{self.mode}] Sweep {sw_i+1}/{len(sweeps)} DONE in {time.time()-t_sw:.1f}s", flush=True)
        return results

    def loglikelihood(self, requests: list[Instance], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        single_groups: dict[tuple[int, ...], list[tuple[int, int]]] = collections.defaultdict(list)
        multi_jobs: list[dict[str, Any]] = []
        edge_results: dict[int, tuple[float, bool]] = {}

        for req_idx, req in enumerate(requests):
            ctx_str, cont_str = req.args
            if ctx_str == "":
                ctx_enc = [self.eos_id]
                cont_enc = self.tok_encode(cont_str, add_special_tokens=False)
            else:
                ctx_enc, cont_enc = self._encode_pair(ctx_str, cont_str)
            if not cont_enc:
                edge_results[req_idx] = (0.0, True)
                continue
            if len(cont_enc) == 1:
                inp = ctx_enc[-self._max_length :] if len(ctx_enc) > self._max_length else (ctx_enc or [self.eos_id])
                single_groups[tuple(inp)].append((req_idx, int(cont_enc[0])))
            else:
                full = (ctx_enc + cont_enc)[-(self._max_length + 1) :]
                inp = full[:-1]
                start_pos = len(inp) - len(cont_enc)
                if start_pos < 0:
                    cont_enc = cont_enc[-len(inp) :]
                    start_pos = 0
                multi_jobs.append({
                    "kind": "multi_tok",
                    "inp": inp,
                    "start_pos": start_pos,
                    "cont_ids": [int(t) for t in cont_enc],
                    "req_idx": req_idx,
                })

        jobs = [{"kind": "single_tok_group", "inp": list(k), "choices": v} for k, v in single_groups.items()]
        jobs.extend(multi_jobs)
        scored = self._score_jobs_fused(jobs)
        scored.update(edge_results)
        return [scored[i] for i in range(len(requests))]

    def loglikelihood_rolling(self, requests: list[Instance], disable_tqdm: bool = False) -> list[float]:
        win_len = 1024
        jobs = []
        req_to_subjobs: dict[int, list[int]] = collections.defaultdict(list)
        sub_id = 0
        for req_idx, req in enumerate(requests):
            (text,) = req.args
            toks = self.tok_encode(text, add_special_tokens=False)
            if not toks:
                req_to_subjobs[req_idx] = []
                continue
            seq = [self.eos_id] + toks
            for start in range(0, len(seq) - 1, win_len):
                chunk = seq[start : min(len(seq), start + win_len + 1)]
                jobs.append({
                    "kind": "multi_tok",
                    "inp": chunk[:-1],
                    "start_pos": 0,
                    "cont_ids": [int(t) for t in chunk[1:]],
                    "req_idx": sub_id,
                })
                req_to_subjobs[req_idx].append(sub_id)
                sub_id += 1
        scored = self._score_jobs_fused(jobs) if jobs else {}
        return [float(sum(scored[sid][0] for sid in req_to_subjobs[i])) for i in range(len(requests))]

    def generate_until(self, requests: list[Instance], disable_tqdm: bool = False) -> list[str]:
        raise NotImplementedError("Use loglikelihood / loglikelihood_rolling tasks")

    def close(self):
        if self.q4rm is not None:
            self.q4rm.close()
        if self.q4e2 is not None:
            self.q4e2.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["original", "harmony"], required=True)
    ap.add_argument("--hf-dir", required=True, help="Local directory of upstream Qwen/Qwen4-35B-A3B")
    ap.add_argument("--q4rm", default=None, help="Path to shipped .q4rm pack (--mode harmony)")
    ap.add_argument("--q4e2", default=None, help="Path to shipped .q4e2 Engram pack (--mode harmony)")
    ap.add_argument("--lib-path", default=None, help="Path to compiled libq4_dequant.so")
    ap.add_argument("--fitq-repo", default=None, help="Optional path to pinned fitq checkout")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sweep-tokens", type=int, default=1_500_000)
    args = ap.parse_args()

    if args.fitq_repo:
        sys.path.insert(0, args.fitq_repo)

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lm = HarmonyQwen4StreamingLM(
        mode=args.mode,
        hf_dir=args.hf_dir,
        q4rm_path=args.q4rm,
        q4e2_path=args.q4e2,
        lib_path=args.lib_path,
        device=args.device,
        max_sweep_tokens=args.max_sweep_tokens,
    )
    t0 = time.time()
    try:
        res = lm_eval.simple_evaluate(
            model=lm,
            tasks=task_list,
            num_fewshot=args.num_fewshot,
            limit=args.limit,
            log_samples=False,
        )
    finally:
        lm.close()

    clean = {
        task: {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in vals.items() if isinstance(v, (int, float))}
        for task, vals in res["results"].items()
    }
    payload = {
        "mode": args.mode,
        "tasks": task_list,
        "num_fewshot": args.num_fewshot,
        "limit": args.limit,
        "elapsed_s": round(time.time() - t0, 1),
        "results": clean,
        "groups": res.get("groups", {}),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
