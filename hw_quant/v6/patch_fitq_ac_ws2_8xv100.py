#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
#
# Upstream attribution:
#   - Surgical 8x Tesla V100-SXM2-16GB (`sm_70`, 128 GiB HBM2, 1.0 PFLOPS FP16 TC)
#     multi-GPU & Volta AMP patcher for `radbrad86/fitq` (`fitq/distill.py`,
#     commit `c913cf2`, Apache-2.0), extending `hw_quant/v5/patch_fitq_ac_v100.py`.
"""patch_fitq_ac_ws2_8xv100.py — Full 8x V100-SXM2-16GB Zero-Offload Patcher for fitq/distill.py.

Extends `hw_quant/v5/patch_fitq_ac_v100.py` to saturate ALL 8x Tesla V100-SXM2-16GB
GPUs (`128 GiB` VRAM, NVLink pairs `0<->1`, `2<->3`, `4<->5`, `6<->7`) with ZERO CPU
layer offload while keeping `--cpu-layer-offload` 100% intact as a single-GPU fallback:

  1. Native Volta FP16 Tensor Cores (`--amp-dtype {auto, bf16, fp16}` + `_V100GradScaleGuard`):
       - `auto` resolves to `torch.float16` on `sm_<80` (Volta `sm_70`: 1.0 PFLOPS FP16 TC)
         and `torch.bfloat16` on `sm_>=80`, with mixed FP32 (`s_row`) + FP16 (`exact`)
         multi-device unscaling and automatic NaN/Inf step-skip + scale backoff.
  2. Zero-Offload 8-GPU Pipeline Layer Placement (`--multi-gpu-layers 0,1,2,3,4,5,6,7`):
       - Assigns contiguous layer blocks preserving NV6 300 GB/s pairs (`5` layers/V100
         on Qwen4-40L: `L0..4->cuda:0`, `L5..9->cuda:1`, ..., `L35..39->cuda:7`,
         `~6.4 GiB/GPU` -> `~9.6 GiB` FREE per V100, ZERO PCIe CPU layer offload!).
       - Creates 1 lightweight `arch` handle per GPU so RoPE/PLE/masks stay local,
         places `quant_head` + `arch.norm` + `P_final` on `gpu_devs[-1]` (`cuda:7`),
         routes cross-GPU activations with exact differentiable `x = x.to(ldev)` inside
         `checkpoint(..., use_reentrant=False)`, and keeps `exact_anchors` on `p.device`.
  3. 8-GPU Data-Parallel `extract_teacher_bundle` (`--teacher-gpus`, defaults to `--multi-gpu-layers`):
       - Reads each BF16 layer ONCE from NVMe (`raw = arch.read_layer(l)`), builds it on
         all 8 GPUs concurrently (`ThreadPoolExecutor`), runs 8 disjoint row shards in
         parallel in native FP16 Tensor Cores (`~4.5 GiB/GPU` peak!), and runs the final
         248K-vocab `lm_head` Top-K log-prob extraction 8-way parallel (`~3-4 min` vs `27 min`).
  4. Durable NVMe Checkpoint Save & Resume (`--save-every 8`, `--resume`, `--resume-ckpt`):
       - Atomically persists live params, multi-device optimizer state, `best_snap`,
         `ema_snap`, `top_k_snaps`, `grad_guard`, and exact `(ep_i, row_cursor, step, micro)`
         every `--save-every` steps and on every `*BEST*` checkpoint.

Usage:
  python3 hw_quant/v6/patch_fitq_ac_ws2_8xv100.py --target /path/to/fitq-ac/fitq/distill.py --check
  python3 hw_quant/v6/patch_fitq_ac_ws2_8xv100.py --target /path/to/fitq-ac/fitq/distill.py --apply
  python3 hw_quant/v6/patch_fitq_ac_ws2_8xv100.py --target /path/to/fitq-ac/fitq/distill.py --revert
"""

from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PATCH_MARKER_BEGIN = "# >>> HARMONY_WS2_8XV100_PATCH_V1 >>>"
PATCH_MARKER_END = "# <<< HARMONY_WS2_8XV100_PATCH_V1 <<<"
BACKUP_SUFFIX = ".ws2_8xv100_orig.bak"


# =============================================================================
# 1. Injected Helpers for `fitq/distill.py` (`radbrad86/fitq@c913cf2`)
# =============================================================================

_HELPER_BLOCK = f"""{PATCH_MARKER_BEGIN}
# 8x Tesla V100-SXM2-16GB (sm_70) FP16 Tensor Core AMP, multi-GPU pipeline placement,
# 8-GPU data-parallel teacher extraction, durable checkpoint save/resume, and CPU-offload fallback.
from concurrent.futures import ThreadPoolExecutor as _Ws2ThreadPoolExecutor


def _resolve_distill_amp_dtype(amp_spec: str, dev: torch.device) -> tuple[torch.dtype, str]:
    spec = str(amp_spec or "auto").strip().lower()
    if spec not in ("auto", "bf16", "fp16"):
        raise ValueError(f"Unsupported --amp-dtype {{amp_spec!r}}; expected 'auto', 'bf16', or 'fp16'")
    if spec == "bf16":
        return torch.bfloat16, "bf16"
    if spec == "fp16":
        return torch.float16, "fp16"
    if dev.type == "cuda":
        major, minor = torch.cuda.get_device_capability(dev)
        if major < 8:
            print(
                f"[fitq distill] Volta/V100 auto-AMP: {{dev}} is sm_{{major}}{{minor}} (< sm_80) -> using torch.float16 Tensor Cores",
                flush=True,
            )
            return torch.float16, "fp16"
    return torch.bfloat16, "bf16"


def _parse_gpu_id_list(spec: str | None) -> list[torch.device]:
    if not spec or not str(spec).strip():
        return []
    devs: list[torch.device] = []
    seen: set[int] = set()
    for part in str(spec).split(","):
        p = part.strip()
        if not p:
            continue
        if p.startswith("cuda:"):
            idx = int(p.split(":", 1)[1])
        else:
            idx = int(p)
        if idx not in seen:
            seen.add(idx)
            devs.append(torch.device(f"cuda:{{idx}}"))
    return devs


def _plan_multi_gpu_layers(
    spec: str | None,
    n_layers: int,
    fallback_dev: torch.device,
) -> tuple[list[torch.device], list[torch.device]]:
    \"\"\"Return `(gpu_devs, layer_devs[0..n_layers-1])` keeping contiguous blocks on NVLink pairs.\"\"\"
    devs = _parse_gpu_id_list(spec)
    if not devs:
        return [fallback_dev], [fallback_dev] * int(n_layers)
    n_g = len(devs)
    layer_devs: list[torch.device] = []
    for l in range(int(n_layers)):
        g_idx = min(n_g - 1, (l * n_g) // max(1, int(n_layers)))
        layer_devs.append(devs[g_idx])
    return devs, layer_devs


def _ws2_total_vram_gib(devs: list[torch.device], *, peak: bool = False) -> tuple[float, float]:
    \"\"\"Return `(max_per_gpu_gib, sum_all_gpus_gib)` across CUDA devices in `devs`.\"\"\"
    cuda_devs = [d for d in devs if d.type == "cuda"]
    if not cuda_devs:
        return 0.0, 0.0
    fn = torch.cuda.max_memory_allocated if peak else torch.cuda.memory_allocated
    vals = [float(fn(d)) / (1024.0 ** 3) for d in cuda_devs]
    return max(vals), sum(vals)


def _ws2_empty_caches(devs: list[torch.device]) -> None:
    seen: set[int] = set()
    for d in devs:
        if d.type == "cuda":
            idx = int(d.index or 0)
            if idx not in seen:
                seen.add(idx)
                with torch.cuda.device(d):
                    torch.cuda.empty_cache()


def _offload_layer_frozen_to_cpu(
    layer: nn.Module,
    *,
    min_elems: int = 65536,
    pin_memory: bool = False,
) -> dict[str, int]:
    \"\"\"Move frozen (`requires_grad=False`) layer weights/buffers to CPU RAM while keeping trainable params on GPU.\"\"\"
    entries: list[tuple[str, nn.Module, str, Any]] = []
    offloaded_bytes = 0
    seen_ids: set[int] = set()

    def _to_cpu(t: torch.Tensor) -> torch.Tensor:
        c = t.detach().to(device="cpu", non_blocking=False)
        if pin_memory and torch.cuda.is_available():
            try:
                c = c.pin_memory()
            except RuntimeError:
                pass
        return c

    for submod in layer.modules():
        for k, p in list(submod._parameters.items()):
            if p is None or p.requires_grad or p.numel() < min_elems or p.device.type == "cpu":
                continue
            cpu_p = nn.Parameter(_to_cpu(p.data), requires_grad=False)
            submod._parameters[k] = cpu_p
            entries.append(("param", submod, k, cpu_p))
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                offloaded_bytes += cpu_p.numel() * cpu_p.element_size()

        for k, buf in list(submod._buffers.items()):
            if buf is None or buf.requires_grad or buf.numel() < min_elems or buf.device.type == "cpu":
                continue
            cpu_b = _to_cpu(buf)
            submod._buffers[k] = cpu_b
            entries.append(("buffer", submod, k, cpu_b))
            if id(buf) not in seen_ids:
                seen_ids.add(id(buf))
                offloaded_bytes += cpu_b.numel() * cpu_b.element_size()

        for k, val in list(submod.__dict__.items()):
            if k.startswith(("_parameters", "_buffers", "_modules", "_distill_", "_v100_")):
                continue
            if not isinstance(val, torch.Tensor) or isinstance(val, nn.Parameter):
                continue
            if val.requires_grad or val.numel() < min_elems or val.device.type == "cpu":
                continue
            cpu_a = _to_cpu(val)
            setattr(submod, k, cpu_a)
            entries.append(("attr", submod, k, cpu_a))
            if id(val) not in seen_ids:
                seen_ids.add(id(val))
                offloaded_bytes += cpu_a.numel() * cpu_a.element_size()

    layer._v100_offload_entries = entries
    return {{"n_tensors": len(entries), "offloaded_bytes": offloaded_bytes}}


@contextlib.contextmanager
def _with_layer_on_device(layer: nn.Module, dev: torch.device, *, enabled: bool = True):
    \"\"\"Temporarily bind fresh GPU copies of frozen CPU-offloaded tensors for one layer forward/recompute.\"\"\"
    entries = getattr(layer, "_v100_offload_entries", None) if enabled else None
    if not entries or dev.type == "cpu":
        yield
        return

    non_block = dev.type == "cuda"
    try:
        for kind, submod, k, cpu_obj in entries:
            if kind == "param":
                submod._parameters[k] = nn.Parameter(cpu_obj.data.to(dev, non_blocking=non_block), requires_grad=False)
            elif kind == "buffer":
                submod._buffers[k] = cpu_obj.to(dev, non_blocking=non_block)
            else:
                setattr(submod, k, cpu_obj.to(dev, non_blocking=non_block))
        yield
    finally:
        for kind, submod, k, cpu_obj in entries:
            if kind == "param":
                submod._parameters[k] = cpu_obj
            elif kind == "buffer":
                submod._buffers[k] = cpu_obj
            else:
                setattr(submod, k, cpu_obj)


class _V100GradScaleGuard:
    \"\"\"Mixed FP32/FP16 & multi-device-safe loss scaler and finite-gradient guard.\"\"\"

    def __init__(self, init_scale: float = 1.0, *, max_scale: float = 65536.0, growth_interval: int = 16) -> None:
        self.scale = max(1.0, float(init_scale))
        self.target_scale = self.scale
        self.max_scale = max(self.scale, float(max_scale))
        self.growth_interval = max(1, int(growth_interval))
        self.clean_steps = 0
        self.skipped_steps = 0

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self.scale if self.scale != 1.0 else loss

    def unscale_and_check_finite(self, params: list[nn.Parameter]) -> bool:
        inv = 1.0 / self.scale
        all_finite = True
        with torch.no_grad():
            for p in params:
                g = p.grad
                if g is None:
                    continue
                if self.scale != 1.0:
                    gf = g.float() * inv
                    if not bool(torch.isfinite(gf).all().item()):
                        all_finite = False
                        break
                    g.copy_(gf.to(dtype=g.dtype))
                else:
                    if not bool(torch.isfinite(g).all().item()):
                        all_finite = False
                        break
        if not all_finite:
            self.skipped_steps += 1
            self.clean_steps = 0
            if self.scale > 1.0:
                self.scale = max(1.0, self.scale * 0.5)
            return False
        self.clean_steps += 1
        if self.target_scale > 1.0 and self.scale < self.target_scale and self.clean_steps >= self.growth_interval:
            self.scale = min(self.target_scale, self.scale * 2.0)
            self.clean_steps = 0
        return True


def _ws2_clip_grad_norm_multidev(params: list[nn.Parameter], max_norm: float) -> float:
    \"\"\"Exact global L2 gradient clipping across parameters residing on multiple CUDA devices.\"\"\"
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return 0.0
    total_sq = 0.0
    for g in grads:
        total_sq += float(g.detach().float().pow(2).sum().item())
    total_norm = total_sq ** 0.5
    if total_norm > max_norm and total_norm > 0.0:
        coef = float(max_norm) / (total_norm + 1e-6)
        with torch.no_grad():
            for g in grads:
                g.mul_(coef)
    return total_norm


def _ws2_move_optimizer_state_to_params(optimizer: torch.optim.Optimizer) -> None:
    \"\"\"Ensure restored AdamW state tensors live on each parameter's assigned GPU device.\"\"\"
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p)
            if not isinstance(st, dict):
                continue
            for k, v in list(st.items()):
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device=p.device)


def _ws2_save_resume_ckpt(ckpt_path: Path, payload: dict[str, Any]) -> None:
    \"\"\"Atomically write a durable AlphaCentauri resume checkpoint to NVMe.\"\"\"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(ckpt_path)


def _ws2_extract_teacher_bundle_multigpu(
    bf16_dir: str | Path,
    dataset_path: Path,
    out_cache: Path,
    *,
    t_devs: list[torch.device],
    amp_dtype: str = "auto",
    topk: int = 128,
    milestones: str | tuple[int, ...] = "auto",
    jl_dim: int = 256,
    batch_size_4k: int = 4,
    logit_chunk: int = 512,
    capture_router_logits: bool = False,
    router_layers: str = "auto",
    router_topk: int = 32,
) -> Path:
    \"\"\"Layer-by-layer N-GPU data-parallel teacher extraction (1 NVMe read/layer, N-way parallel forward+lm_head).\"\"\"
    from fitq.convert.arch import load_arch
    from fitq.convert.runner import ple_ctx

    t0 = time.time()
    n_g = len(t_devs)
    dt, amp_tag = _resolve_distill_amp_dtype(amp_dtype, t_devs[0])
    ds = torch.load(dataset_path, weights_only=True)

    groups = [
        (
            "4k",
            torch.cat([ds["train_4k_ids"], ds["val_4k_ids"]], dim=0),
            torch.cat([ds["train_4k_mask"], ds["val_4k_mask"]], dim=0),
            int(ds["train_4k_ids"].shape[0]),
            batch_size_4k,
        ),
    ]
    if ds["train_long_ids"].shape[0] + ds["val_long_ids"].shape[0] > 0:
        groups.append(
            (
                "long",
                torch.cat([ds["train_long_ids"], ds["val_long_ids"]], dim=0),
                torch.cat([ds["train_long_mask"], ds["val_long_mask"]], dim=0),
                int(ds["train_long_ids"].shape[0]),
                1,
            )
        )

    archs_t = [load_arch(str(bf16_dir), d, dtype=dt) for d in t_devs]
    arch0 = archs_t[0]
    n_layers = int(arch0.n_layers)
    ms_tuple = _resolve_milestones(milestones, n_layers) if isinstance(milestones, str) else tuple(milestones)
    rtr_tag = f" + router-top{{router_topk}}({{router_layers}})" if capture_router_logits else ""
    print(
        f"[fitq distill] Step 1 (8x-V100 {{n_g}}-GPU data-parallel, amp={{amp_tag}}): Extracting Top-{{topk}} + "
        f"JL-{{jl_dim}}@{{ms_tuple}}{{rtr_tag}} teacher ({{n_layers}} layers)...",
        flush=True,
    )

    h_groups: dict[str, torch.Tensor] = {{}}
    jl_sketches: dict[str, dict[int, torch.Tensor]] = {{}}
    router_refs: dict[str, dict[int, dict[str, torch.Tensor]]] = {{}}
    captured_router_layers: list[int] = []
    rtr_spec = str(router_layers or "auto").strip().lower()
    rtr_explicit = (
        {{int(x) for x in rtr_spec.split(",") if x.strip()}}
        if rtr_spec not in ("", "auto", "all", "none", "off")
        else set()
    )
    rtr_stride = max(1, n_layers // 8)
    moe_seen = 0

    with torch.no_grad():
        for gname, ids_g, _m_g, _ntr, bs in groups:
            chunks = [arch0.embed(ids_g[i : i + bs]).cpu() for i in range(0, ids_g.shape[0], bs)]
            h_groups[gname] = torch.cat(chunks, dim=0)
            jl_sketches[gname] = {{}}
            router_refs[gname] = {{}}
            del chunks

        hc_width = int(h_groups["4k"].shape[-1])
        jl_mats_per_dev = [
            {{m: make_jl_matrix(hc_width, jl_dim, 9000 + m, d) for m in ms_tuple}}
            for d in t_devs
        ]
        all_ids_flat = [ids_g for _, ids_g, _, _, _ in groups]

        # Prefetch next layer raw CPU tensors in background while all N GPUs compute current layer!
        read_exec = _Ws2ThreadPoolExecutor(max_workers=1)
        gpu_exec = _Ws2ThreadPoolExecutor(max_workers=n_g)
        try:
            fut_raw = read_exec.submit(arch0.read_layer, 0, getattr(arch0, "read_pool", None))
            for l in range(n_layers):
                raw_l = fut_raw.result()
                if l + 1 < n_layers:
                    fut_raw = read_exec.submit(arch0.read_layer, l + 1, getattr(arch0, "read_pool", None))

                with contextlib.ExitStack() as ple_stack:
                    for ag in archs_t:
                        ple_stack.enter_context(ple_ctx(ag, [l], *all_ids_flat))

                    # Build layer l concurrently on all N GPUs from single CPU raw_l dict
                    def _build_on_gpu(gi: int) -> nn.Module:
                        if t_devs[gi].type == "cuda":
                            torch.cuda.set_device(t_devs[gi])
                        return archs_t[gi].build_layer(l, raw_l)

                    layer_replicas = list(gpu_exec.map(_build_on_gpu, range(n_g)))
                    del raw_l

                    rmod_0 = discover_layer_router(arch0, layer_replicas[0]) if capture_router_logits else None
                    want_rtr_l = False
                    if rmod_0 is not None and rtr_spec not in ("none", "off"):
                        if rtr_spec == "all":
                            want_rtr_l = True
                        elif rtr_spec in ("", "auto"):
                            want_rtr_l = (moe_seen % rtr_stride == 0)
                        else:
                            want_rtr_l = (l in rtr_explicit)
                        moe_seen += 1
                    if want_rtr_l:
                        captured_router_layers.append(l)

                    for gname, ids_g, _m_g, _ntr, bs in groups:
                        hg = h_groups[gname]
                        N_g, S_g = ids_g.shape
                        out_l = torch.empty_like(hg)
                        sk_l = torch.empty((N_g, S_g, jl_dim), dtype=torch.float16) if l in ms_tuple else None
                        rtr_slots: list[torch.Tensor | None] = [None] * N_g

                        def _run_shard(gi: int) -> None:
                            r0 = (N_g * gi) // n_g
                            r1 = (N_g * (gi + 1)) // n_g
                            if r0 >= r1:
                                return
                            dg = t_devs[gi]
                            if dg.type == "cuda":
                                torch.cuda.set_device(dg)
                            ag = archs_t[gi]
                            lg = layer_replicas[gi]
                            P_m = jl_mats_per_dev[gi].get(l)
                            rmod_g = discover_layer_router(ag, lg) if want_rtr_l else None
                            for i in range(r0, r1, bs):
                                j = min(r1, i + bs)
                                if want_rtr_l and rmod_g is not None:
                                    cap_b: list[torch.Tensor] = []
                                    h_r = rmod_g.register_forward_hook(
                                        lambda _m, _inp, out, _c=cap_b: _c.append(extract_router_logits(out))  # type: ignore[arg-type]
                                    )
                                    try:
                                        yb = ag.run_layer(lg, l, hg[i:j].to(dg), ids=ids_g[i:j])
                                    finally:
                                        h_r.remove()
                                    cap_valid = [t for t in cap_b if isinstance(t, torch.Tensor)]
                                    if cap_valid and int(cap_valid[-1].shape[0]) == (j - i) * S_g:
                                        rl_b = cap_valid[-1].reshape(j - i, S_g, -1).cpu()
                                        for k_off in range(j - i):
                                            rtr_slots[i + k_off] = rl_b[k_off : k_off + 1]
                                else:
                                    yb = ag.run_layer(lg, l, hg[i:j].to(dg), ids=ids_g[i:j])
                                out_l[i:j].copy_(yb.cpu())
                                if sk_l is not None and P_m is not None:
                                    sk_l[i:j].copy_((yb.float() @ P_m).to(torch.float16).cpu())

                        list(gpu_exec.map(_run_shard, range(n_g)))
                        h_groups[gname] = out_l
                        if sk_l is not None:
                            jl_sketches[gname][l] = sk_l
                        if want_rtr_l:
                            valid_rtr = [t for t in rtr_slots if t is not None]
                            if valid_rtr:
                                router_refs[gname][l] = pack_teacher_router_ref(
                                    torch.cat(valid_rtr, dim=0), router_topk=router_topk
                                )
                        del out_l, rtr_slots

                    del layer_replicas
                    _ws2_empty_caches(t_devs)
                if (l + 1) % 10 == 0 or l == n_layers - 1:
                    print(f"  [teacher {{n_g}}-GPU] layer {{l + 1}}/{{n_layers}} ({{(time.time() - t0) / 60:.2f}}m)", flush=True)

            # Final lm_head Top-K log-prob extraction: N-GPU data-parallel across rows!
            head_w_cpu = arch0.head_weight().to(device="cpu", dtype=torch.float32)
            vocab_size = int(head_w_cpu.shape[0])
            head_ws = [head_w_cpu.to(d) for d in t_devs]
            del head_w_cpu
            tok_counts = torch.zeros(vocab_size, dtype=torch.int64)
            bundle: dict[str, Any] = {{
                "milestones": list(ms_tuple),
                "jl_dim": jl_dim,
                "hc_width": hc_width,
                "topk": topk,
                "groups": {{}},
            }}
            if capture_router_logits:
                bundle["router_layers"] = sorted(captured_router_layers)
                bundle["router_topk"] = int(router_topk)

            for gname, ids_g, mask_g, n_tr, _bs in groups:
                N_g, S_g = ids_g.shape
                pred_len = S_g - 1
                top_ids = torch.empty((N_g, pred_len, topk), dtype=torch.int32)
                top_lps = torch.empty((N_g, pred_len, topk), dtype=torch.float16)
                tail_mass = torch.empty((N_g, pred_len), dtype=torch.float16)
                hf_sample = arch0.final(h_groups[gname][0:1].to(t_devs[0]))
                final_D = int(hf_sample.shape[-1])
                del hf_sample
                P_finals = [make_jl_matrix(final_D, jl_dim, 9999, d) for d in t_devs]
                final_sk = torch.empty((N_g, pred_len, jl_dim), dtype=torch.float16)

                def _head_shard(gi: int) -> None:
                    r0 = (N_g * gi) // n_g
                    r1 = (N_g * (gi + 1)) // n_g
                    if r0 >= r1:
                        return
                    dg = t_devs[gi]
                    if dg.type == "cuda":
                        torch.cuda.set_device(dg)
                    ag = archs_t[gi]
                    hw = head_ws[gi]
                    Pf = P_finals[gi]
                    for r in range(r0, r1):
                        hf = ag.final(h_groups[gname][r : r + 1].to(dg))[:, :pred_len, :].squeeze(0).float()
                        final_sk[r].copy_((hf @ Pf).to(torch.float16).cpu())
                        for c0 in range(0, pred_len, logit_chunk):
                            c1 = min(pred_len, c0 + logit_chunk)
                            logits = F.linear(hf[c0:c1], hw)
                            lps = F.log_softmax(logits, dim=-1)
                            vals, idx = torch.topk(lps, k=min(topk, vocab_size), dim=-1)
                            p_sum = vals.exp().sum(dim=-1).clamp(max=1.0 - 1e-7)
                            top_ids[r, c0:c1].copy_(idx.to(torch.int32).cpu())
                            top_lps[r, c0:c1].copy_(vals.to(torch.float16).cpu())
                            tail_mass[r, c0:c1].copy_((1.0 - p_sum).to(torch.float16).cpu())

                list(gpu_exec.map(_head_shard, range(n_g)))
                for r in range(n_tr):
                    tgt = ids_g[r, 1:]
                    tok_counts.scatter_add_(0, tgt, torch.ones_like(tgt, dtype=torch.int64))
                    t1 = top_ids[r, :, 0].long()
                    tok_counts.scatter_add_(0, t1, torch.ones_like(t1, dtype=torch.int64))

                bundle["final_D"] = final_D
                g_dict: dict[str, Any] = {{
                    "ids": ids_g,
                    "kl_mask": mask_g[:, 1:].contiguous(),
                    "n_train": n_tr,
                    "top_ids": top_ids,
                    "top_lps": top_lps,
                    "tail_mass": tail_mass,
                    "jl_sketches": jl_sketches[gname],
                    "final_sketch": final_sk,
                }}
                if capture_router_logits:
                    g_dict["router_refs"] = router_refs[gname]
                bundle["groups"][gname] = g_dict
                del h_groups[gname]
            bundle["tok_counts"] = tok_counts
            del head_ws, archs_t, jl_mats_per_dev
        finally:
            read_exec.shutdown(wait=True)
            gpu_exec.shutdown(wait=True)

    gc.collect()
    _ws2_empty_caches(t_devs)
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_c = out_cache.with_suffix(out_cache.suffix + ".tmp")
    torch.save(bundle, tmp_c)
    tmp_c.replace(out_cache)
    print(f"[fitq distill] Step 1 DONE in {{(time.time() - t0) / 60:.2f}}m -> {{out_cache}} ({{out_cache.stat().st_size / 1e9:.2f}} GB)", flush=True)
    return out_cache
{PATCH_MARKER_END}
"""


# =============================================================================
# 2. Exact Surgical Hunks for `fitq/distill.py` (`radbrad86/fitq@c913cf2`)
# =============================================================================

HUNK_SPECS: Tuple[Tuple[str, str, str], ...] = (
    (
        "inject_ws2_helpers",
        "from torch.utils.checkpoint import checkpoint\n",
        "from torch.utils.checkpoint import checkpoint\n\n" + _HELPER_BLOCK,
    ),
    (
        "extract_teacher_bundle_sig",
        "    device: str = \"cuda:0\",\n    capture_router_logits: bool = False,\n    router_layers: str = \"auto\",\n    router_topk: int = 32,\n) -> Path:",
        "    device: str = \"cuda:0\",\n    capture_router_logits: bool = False,\n    router_layers: str = \"auto\",\n    router_topk: int = 32,\n    amp_dtype: str = \"auto\",\n    teacher_gpus: str | None = None,\n) -> Path:",
    ),
    (
        "extract_teacher_bundle_multigpu_dispatch",
        "    t0 = time.time()\n    dev = torch.device(device)\n    dt = torch.bfloat16\n    ds = torch.load(dataset_path, weights_only=True)",
        "    t_devs = _parse_gpu_id_list(teacher_gpus)\n"
        "    if len(t_devs) >= 2:\n"
        "        return _ws2_extract_teacher_bundle_multigpu(\n"
        "            bf16_dir,\n"
        "            dataset_path,\n"
        "            out_cache,\n"
        "            t_devs=t_devs,\n"
        "            amp_dtype=amp_dtype,\n"
        "            topk=topk,\n"
        "            milestones=milestones,\n"
        "            jl_dim=jl_dim,\n"
        "            batch_size_4k=batch_size_4k,\n"
        "            logit_chunk=logit_chunk,\n"
        "            capture_router_logits=capture_router_logits,\n"
        "            router_layers=router_layers,\n"
        "            router_topk=router_topk,\n"
        "        )\n"
        "    t0 = time.time()\n"
        "    dev = t_devs[0] if t_devs else torch.device(device)\n"
        "    dt, _amp_tag = _resolve_distill_amp_dtype(amp_dtype, dev)\n"
        "    ds = torch.load(dataset_path, weights_only=True)",
    ),
    (
        "extract_teacher_bundle_empty_cache",
        "                        del out_l, rtr_chunks\n                    del layer\n                if (l + 1) % 10 == 0 or l == n_layers - 1:",
        "                        del out_l, rtr_chunks\n                    del layer\n                    if dev.type == \"cuda\":\n                        torch.cuda.empty_cache()\n                if (l + 1) % 10 == 0 or l == n_layers - 1:",
    ),
    (
        "run_distill_extract_call",
        "    extract_teacher_bundle(\n        args.orig,\n        dataset_path,\n        teacher_cache,\n        topk=args.topk,\n        milestones=args.milestones,\n        jl_dim=args.jl_dim,\n        batch_size_4k=4,\n        device=args.device,\n        capture_router_logits=want_router_reg,\n        router_layers=router_layers_spec,\n        router_topk=router_topk,\n    )",
        "    amp_dtype_arg = str(getattr(args, \"amp_dtype\", \"auto\"))\n"
        "    multi_gpu_spec = getattr(args, \"multi_gpu_layers\", None)\n"
        "    teacher_gpus_spec = getattr(args, \"teacher_gpus\", None) or multi_gpu_spec\n"
        "    cpu_layer_offload = bool(getattr(args, \"cpu_layer_offload\", False)) and (not bool(multi_gpu_spec))\n"
        "    pin_offload = bool(getattr(args, \"pin_offload\", False))\n"
        "    t_bs_4k = int(getattr(args, \"teacher_batch_size\", 0) or (2 if cpu_layer_offload else 4))\n"
        "    extract_teacher_bundle(\n"
        "        args.orig,\n"
        "        dataset_path,\n"
        "        teacher_cache,\n"
        "        topk=args.topk,\n"
        "        milestones=args.milestones,\n"
        "        jl_dim=args.jl_dim,\n"
        "        batch_size_4k=t_bs_4k,\n"
        "        device=args.device,\n"
        "        capture_router_logits=want_router_reg,\n"
        "        router_layers=router_layers_spec,\n"
        "        router_topk=router_topk,\n"
        "        amp_dtype=amp_dtype_arg,\n"
        "        teacher_gpus=teacher_gpus_spec,\n"
        "    )",
    ),
    (
        "run_distill_step2_multigpu_setup",
        "    dt = torch.bfloat16\n"
        "    print(f\"[fitq distill] Step 2: Loading FITQ model from {src_dir} onto {dev}...\", flush=True)\n"
        "    t_load = time.time()\n"
        "    arch = load_arch(args.orig, dev, dtype=dt)\n"
        "    n_layers = int(arch.n_layers)\n"
        "    final_idx = n_layers - 1\n"
        "    hx = HxFile(str(resolve_weights_path(src_dir)), device=dev)\n"
        "    lin_names = hx.linear_names()",
        "    _init_devs = _parse_gpu_id_list(multi_gpu_spec)\n"
        "    if _init_devs:\n"
        "        dev = _init_devs[0]\n"
        "    dt, amp_dtype_resolved = _resolve_distill_amp_dtype(amp_dtype_arg, dev)\n"
        "    req_grad_scale = float(getattr(args, \"grad_scale\", 0.0))\n"
        "    init_grad_scale = req_grad_scale if req_grad_scale > 0.0 else (1024.0 if dt == torch.float16 else 1.0)\n"
        "    grad_guard = _V100GradScaleGuard(init_scale=init_grad_scale)\n"
        "    t_load = time.time()\n"
        "    arch = load_arch(args.orig, dev, dtype=dt)\n"
        "    n_layers = int(arch.n_layers)\n"
        "    final_idx = n_layers - 1\n"
        "    gpu_devs, layer_devs = _plan_multi_gpu_layers(multi_gpu_spec, n_layers, dev)\n"
        "    is_multi_gpu = len(gpu_devs) > 1\n"
        "    head_dev = gpu_devs[-1]\n"
        "    archs_by_dev: dict[torch.device, Any] = {dev: arch}\n"
        "    for _gd in gpu_devs:\n"
        "        if _gd not in archs_by_dev:\n"
        "            archs_by_dev[_gd] = load_arch(args.orig, _gd, dtype=dt)\n"
        "    arch_head = archs_by_dev[head_dev]\n"
        "    w_path_str = str(resolve_weights_path(src_dir))\n"
        "    hx = HxFile(w_path_str, device=dev)\n"
        "    hx_by_dev: dict[torch.device, Any] = {dev: hx}\n"
        "    for _gd in gpu_devs:\n"
        "        if _gd not in hx_by_dev:\n"
        "            hx_by_dev[_gd] = HxFile(w_path_str, device=_gd)\n"
        "    hx_head = hx_by_dev[head_dev]\n"
        "    lin_names = hx.linear_names()\n"
        "    print(\n"
        "        f\"[fitq distill] Step 2: Loading FITQ model from {src_dir} onto {[str(d) for d in gpu_devs]} \"\n"
        "        f\"(amp_dtype={amp_dtype_resolved}, multi_gpu={is_multi_gpu}, cpu_layer_offload={cpu_layer_offload}, \"\n"
        "        f\"grad_scale={grad_guard.scale:g})...\",\n"
        "        flush=True,\n"
        "    )",
    ),
    (
        "run_distill_head_on_head_dev",
        "    head_u = _input_rht(hx, head_tname, dev) if head_tname is not None else None\n"
        "    if head_tname is not None:\n"
        "        quant_head_t = (_weight_in_rotated(hx, head_tname) if head_u is not None else hx.weight(head_tname)).to(\n"
        "            device=dev, dtype=dt\n"
        "        )\n"
        "    else:\n"
        "        quant_head_t = arch.head_weight().to(device=dev, dtype=dt)",
        "    head_u = _input_rht(hx_head, head_tname, head_dev) if head_tname is not None else None\n"
        "    if head_tname is not None:\n"
        "        quant_head_t = (_weight_in_rotated(hx_head, head_tname) if head_u is not None else hx_head.weight(head_tname)).to(\n"
        "            device=head_dev, dtype=dt\n"
        "        )\n"
        "    else:\n"
        "        quant_head_t = arch_head.head_weight().to(device=head_dev, dtype=dt)",
    ),
    (
        "run_distill_head_srow_on_head_dev",
        "    if args.train_head_srow and head_tname is not None and head_kind in (\"packed\", \"plain8\"):\n"
        "        head_s_orig = hx._fp16(head_tname, \"s_row\").to(dev)\n"
        "        head_alpha = nn.Parameter(torch.ones(head_s_orig.shape, device=dev, dtype=torch.float32))\n"
        "        head_mask_cpu, head_gs_cpu = compute_head_freq_scales(\n"
        "            tok_counts,\n"
        "            head_min_count=args.head_min_count,\n"
        "            head_soft_min_count=head_soft_min_count,\n"
        "            freq_damp=head_freq_damp,\n"
        "        )\n"
        "        head_mask = head_mask_cpu.to(dev)\n"
        "        head_grad_scale = head_gs_cpu.to(dev) if head_gs_cpu is not None else None",
        "    if args.train_head_srow and head_tname is not None and head_kind in (\"packed\", \"plain8\"):\n"
        "        head_s_orig = hx_head._fp16(head_tname, \"s_row\").to(head_dev)\n"
        "        head_alpha = nn.Parameter(torch.ones(head_s_orig.shape, device=head_dev, dtype=torch.float32))\n"
        "        head_mask_cpu, head_gs_cpu = compute_head_freq_scales(\n"
        "            tok_counts,\n"
        "            head_min_count=args.head_min_count,\n"
        "            head_soft_min_count=head_soft_min_count,\n"
        "            freq_damp=head_freq_damp,\n"
        "        )\n"
        "        head_mask = head_mask_cpu.to(head_dev)\n"
        "        head_grad_scale = head_gs_cpu.to(head_dev) if head_gs_cpu is not None else None",
    ),
    (
        "run_distill_final_norm_on_head_dev",
        "    if hasattr(arch, \"norm\") and isinstance(arch.norm, nn.Module):\n"
        "        for p in arch.norm.parameters():\n"
        "            p.requires_grad_(False)\n"
        "        norm_params = dict(arch.norm.named_parameters())\n"
        "        for tname, e in hx.tensors.items():\n"
        "            if e[\"kind\"] != \"exact\" or \".layers.\" in tname or \".visual.\" in tname or \"mtp\" in tname:\n"
        "                continue\n"
        "            matched_k = next((nk for nk in norm_params if tname.endswith(\".\" + nk) or tname == nk), None)\n"
        "            if matched_k is not None:\n"
        "                p = norm_params[matched_k]\n"
        "                if list(p.shape) == list(e[\"shape\"]):\n"
        "                    p.data.copy_(hx.exact_tensor(tname).to(device=dev, dtype=p.dtype))",
        "    if hasattr(arch_head, \"norm\") and isinstance(arch_head.norm, nn.Module):\n"
        "        for p in arch_head.norm.parameters():\n"
        "            p.requires_grad_(False)\n"
        "        norm_params = dict(arch_head.norm.named_parameters())\n"
        "        for tname, e in hx_head.tensors.items():\n"
        "            if e[\"kind\"] != \"exact\" or \".layers.\" in tname or \".visual.\" in tname or \"mtp\" in tname:\n"
        "                continue\n"
        "            matched_k = next((nk for nk in norm_params if tname.endswith(\".\" + nk) or tname == nk), None)\n"
        "            if matched_k is not None:\n"
        "                p = norm_params[matched_k]\n"
        "                if list(p.shape) == list(e[\"shape\"]):\n"
        "                    p.data.copy_(hx_head.exact_tensor(tname).to(device=head_dev, dtype=p.dtype))",
    ),
    (
        "run_distill_layer_build_per_dev",
        "    for l in range(n_layers):\n"
        "        layer = arch.build_layer(l)\n"
        "        _apply_hx_layer(arch, layer, l, hx, lin_names, activation=\"a8\")",
        "    for l in range(n_layers):\n"
        "        ldev = layer_devs[l]\n"
        "        arch_l = archs_by_dev[ldev]\n"
        "        hx_l = hx_by_dev[ldev]\n"
        "        layer = arch_l.build_layer(l)\n"
        "        _apply_hx_layer(arch_l, layer, l, hx_l, lin_names, activation=\"a8\")",
    ),
    (
        "run_distill_dense_srow_per_dev",
        "            u_in = _input_rht(hx, tname, dev)\n"
        "            if u_in is None:\n"
        "                continue\n"
        "\n"
        "            rot_out = int(ent.get(\"rot_out\", 1))\n"
        "            n_out = int(ent[\"shape\"][0])\n"
        "            s_orig = hx._fp16(tname, \"s_row\").to(dev)\n"
        "            if rot_out > 1:\n"
        "                neg = unpack_signs(hx._raw(tname, \"out_signs\"), n_out, tname)\n"
        "                out_signs = (1.0 - 2.0 * neg.to(torch.float32)).to(dev)\n"
        "            else:\n"
        "                out_signs = None\n"
        "\n"
        "            alpha = nn.Parameter(torch.ones(n_out, device=dev, dtype=torch.float32))\n"
        "            param_groups_map[\"s_row_dense\"].append(alpha)\n"
        "            srow_tracked[tname] = (alpha, s_orig.cpu(), 0.85, 1.15, None, None)\n"
        "\n"
        "            if (\n"
        "                args.train_plain8\n"
        "                and ent[\"kind\"] == \"plain8\"\n"
        "                and match_plain8_role_filter(tname, plain8_role_filter, role=ent.get(\"role\"))\n"
        "            ):\n"
        "                u8_raw = hx.u8(tname).to(dev)\n"
        "                q_orig_int = (u8_raw.to(torch.int16) - 128).to(torch.float32)\n"
        "                q_cont = nn.Parameter(q_orig_int.clone())\n"
        "                mod.weight.data = torch.empty(0, device=dev, dtype=dt)",
        "            u_in = _input_rht(hx_l, tname, ldev)\n"
        "            if u_in is None:\n"
        "                continue\n"
        "\n"
        "            rot_out = int(ent.get(\"rot_out\", 1))\n"
        "            n_out = int(ent[\"shape\"][0])\n"
        "            s_orig = hx_l._fp16(tname, \"s_row\").to(ldev)\n"
        "            if rot_out > 1:\n"
        "                neg = unpack_signs(hx_l._raw(tname, \"out_signs\"), n_out, tname)\n"
        "                out_signs = (1.0 - 2.0 * neg.to(torch.float32)).to(ldev)\n"
        "            else:\n"
        "                out_signs = None\n"
        "\n"
        "            alpha = nn.Parameter(torch.ones(n_out, device=ldev, dtype=torch.float32))\n"
        "            param_groups_map[\"s_row_dense\"].append(alpha)\n"
        "            srow_tracked[tname] = (alpha, s_orig.cpu(), 0.85, 1.15, None, None)\n"
        "\n"
        "            if (\n"
        "                args.train_plain8\n"
        "                and ent[\"kind\"] == \"plain8\"\n"
        "                and match_plain8_role_filter(tname, plain8_role_filter, role=ent.get(\"role\"))\n"
        "            ):\n"
        "                u8_raw = hx_l.u8(tname).to(ldev)\n"
        "                q_orig_int = (u8_raw.to(torch.int16) - 128).to(torch.float32)\n"
        "                q_cont = nn.Parameter(q_orig_int.clone())\n"
        "                mod.weight.data = torch.empty(0, device=ldev, dtype=dt)",
    ),
    (
        "run_distill_expert_srow_per_dev",
        "            s_gu = torch.stack([hx._fp16(ex_map[e][\"gate_up\"], \"s_row\") for e in range(E)], dim=0).to(dev)\n"
        "            s_dn = torch.stack([hx._fp16(ex_map[e][\"down\"], \"s_row\") for e in range(E)], dim=0).to(dev)\n"
        "            if rot_gu > 1:\n"
        "                sg_gu = torch.stack(\n"
        "                    [\n"
        "                        1.0 - 2.0 * unpack_signs(hx._raw(ex_map[e][\"gate_up\"], \"out_signs\"), n_gu, ex_map[e][\"gate_up\"]).float()\n"
        "                        for e in range(E)\n"
        "                    ],\n"
        "                    dim=0,\n"
        "                ).to(device=dev, dtype=torch.int8)\n"
        "            else:\n"
        "                sg_gu = None\n"
        "            if rot_dn > 1:\n"
        "                sg_dn = torch.stack(\n"
        "                    [\n"
        "                        1.0 - 2.0 * unpack_signs(hx._raw(ex_map[e][\"down\"], \"out_signs\"), n_dn, ex_map[e][\"down\"]).float()\n"
        "                        for e in range(E)\n"
        "                    ],\n"
        "                    dim=0,\n"
        "                ).to(device=dev, dtype=torch.int8)\n"
        "            else:\n"
        "                sg_dn = None\n"
        "\n"
        "            alpha_gu = nn.Parameter(torch.ones((E, n_gu), device=dev, dtype=torch.float32))\n"
        "            alpha_dn = nn.Parameter(torch.ones((E, n_dn), device=dev, dtype=torch.float32))\n"
        "            param_groups_map[\"s_row_experts\"].extend([alpha_gu, alpha_dn])\n"
        "\n"
        "            u_cache: dict[tuple[str, int], Any] = {}\n"
        "\n"
        "            def _get_u(tname_):\n"
        "                ent_ = hx.entry(tname_)\n"
        "                ri = int(ent_.get(\"rot_in\", 1))\n"
        "                if ri <= 1:\n"
        "                    return None\n"
        "                k_ = (str(ent_[\"sign_in\"]), ri)\n"
        "                if k_ not in u_cache:\n"
        "                    u_cache[k_] = _input_rht(hx, tname_, dev)\n"
        "                return u_cache[k_]",
        "            s_gu = torch.stack([hx_l._fp16(ex_map[e][\"gate_up\"], \"s_row\") for e in range(E)], dim=0).to(ldev)\n"
        "            s_dn = torch.stack([hx_l._fp16(ex_map[e][\"down\"], \"s_row\") for e in range(E)], dim=0).to(ldev)\n"
        "            if rot_gu > 1:\n"
        "                sg_gu = torch.stack(\n"
        "                    [\n"
        "                        1.0 - 2.0 * unpack_signs(hx_l._raw(ex_map[e][\"gate_up\"], \"out_signs\"), n_gu, ex_map[e][\"gate_up\"]).float()\n"
        "                        for e in range(E)\n"
        "                    ],\n"
        "                    dim=0,\n"
        "                ).to(device=ldev, dtype=torch.int8)\n"
        "            else:\n"
        "                sg_gu = None\n"
        "            if rot_dn > 1:\n"
        "                sg_dn = torch.stack(\n"
        "                    [\n"
        "                        1.0 - 2.0 * unpack_signs(hx_l._raw(ex_map[e][\"down\"], \"out_signs\"), n_dn, ex_map[e][\"down\"]).float()\n"
        "                        for e in range(E)\n"
        "                    ],\n"
        "                    dim=0,\n"
        "                ).to(device=ldev, dtype=torch.int8)\n"
        "            else:\n"
        "                sg_dn = None\n"
        "\n"
        "            alpha_gu = nn.Parameter(torch.ones((E, n_gu), device=ldev, dtype=torch.float32))\n"
        "            alpha_dn = nn.Parameter(torch.ones((E, n_dn), device=ldev, dtype=torch.float32))\n"
        "            param_groups_map[\"s_row_experts\"].extend([alpha_gu, alpha_dn])\n"
        "\n"
        "            u_cache: dict[tuple[str, int], Any] = {}\n"
        "\n"
        "            def _get_u(tname_):\n"
        "                ent_ = hx_l.entry(tname_)\n"
        "                ri = int(ent_.get(\"rot_in\", 1))\n"
        "                if ri <= 1:\n"
        "                    return None\n"
        "                k_ = (str(ent_[\"sign_in\"]), ri)\n"
        "                if k_ not in u_cache:\n"
        "                    u_cache[k_] = _input_rht(hx_l, tname_, ldev)\n"
        "                return u_cache[k_]",
    ),
    (
        "run_distill_exact_and_layer_finish",
        "                if list(p.shape) == list(e[\"shape\"]):\n"
        "                    p.data.copy_(hx.exact_tensor(tname).to(device=dev, dtype=p.dtype))\n"
        "                    p.requires_grad_(True)\n"
        "                    param_groups_map[grp].append(p)\n"
        "                    exact_tracked[tname] = (p, p.detach().float().cpu().clone(), lam)\n"
        "\n"
        "        if want_router_reg and l in router_layers_td:\n"
        "            rmod_l = discover_layer_router(arch, layer)\n"
        "            if rmod_l is not None:\n"
        "                router_modules[l] = rmod_l\n"
        "                router_top_ks[l] = discover_router_top_k(arch, rmod_l)\n"
        "\n"
        "        layers.append(layer)\n"
        "        if (l + 1) % 10 == 0 or l == n_layers - 1:\n"
        "            used_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == \"cuda\" else 0.0\n"
        "            print(f\"  [load] {l + 1}/{n_layers} layers | VRAM={used_gb:.1f} GiB ({time.time() - t_load:.1f}s)\", flush=True)\n"
        "\n"
        "    hx.close()\n"
        "    gc.collect()\n"
        "    if dev.type == \"cuda\":\n"
        "        torch.cuda.empty_cache()",
        "                if list(p.shape) == list(e[\"shape\"]):\n"
        "                    p.data.copy_(hx_l.exact_tensor(tname).to(device=ldev, dtype=p.dtype))\n"
        "                    p.requires_grad_(True)\n"
        "                    param_groups_map[grp].append(p)\n"
        "                    exact_tracked[tname] = (p, p.detach().float().cpu().clone(), lam)\n"
        "\n"
        "        if want_router_reg and l in router_layers_td:\n"
        "            rmod_l = discover_layer_router(arch_l, layer)\n"
        "            if rmod_l is not None:\n"
        "                router_modules[l] = rmod_l\n"
        "                router_top_ks[l] = discover_router_top_k(arch_l, rmod_l)\n"
        "\n"
        "        if cpu_layer_offload:\n"
        "            _offload_layer_frozen_to_cpu(layer, pin_memory=pin_offload)\n"
        "            if ldev.type == \"cuda\":\n"
        "                torch.cuda.empty_cache()\n"
        "        layers.append(layer)\n"
        "        if (l + 1) % 10 == 0 or l == n_layers - 1:\n"
        "            max_gb, tot_gb = _ws2_total_vram_gib(gpu_devs, peak=False)\n"
        "            print(f\"  [load] {l + 1}/{n_layers} layers | max_VRAM={max_gb:.1f} GiB total={tot_gb:.1f} GiB ({time.time() - t_load:.1f}s)\", flush=True)\n"
        "\n"
        "    for _hxi in hx_by_dev.values():\n"
        "        _hxi.close()\n"
        "    hx_by_dev.clear()\n"
        "    gc.collect()\n"
        "    _ws2_empty_caches(gpu_devs)",
    ),
    (
        "run_distill_jl_and_pfinal_per_dev",
        "    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), weight_decay=0.0)\n"
        "    jl_mats = {m: make_jl_matrix(hc_width, jl_dim, 9000 + m, dev) for m in milestones}\n"
        "    P_final = make_jl_matrix(final_D, jl_dim, 9999, dev)",
        "    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.95), weight_decay=0.0)\n"
        "    jl_mats = {m: make_jl_matrix(hc_width, jl_dim, 9000 + m, layer_devs[m]) for m in milestones}\n"
        "    P_final = make_jl_matrix(final_D, jl_dim, 9999, head_dev)",
    ),
    (
        "forward_row_multigpu_pipeline",
        "        hid_loss = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "        router_loss = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "        rtr_refs_g = gd.get(\"router_refs\") if (want_router_reg and router_modules) else None\n"
        "        n_rtr_active = 0\n"
        "        rel_mses: dict[int, float] = {}\n"
        "        n_ms = len(milestones) + 1\n"
        "\n"
        "        m_row = gd[\"kl_mask\"][row_i].to(dev)\n"
        "        rtr_mask_row: torch.Tensor | None = None\n"
        "        if rtr_refs_g is not None:\n"
        "            rtr_mask_row = torch.zeros((int(id_row.shape[1]),), device=dev, dtype=torch.bool)\n"
        "            m_len = min(int(m_row.shape[0]), int(rtr_mask_row.shape[0]))\n"
        "            rtr_mask_row[:m_len] = m_row[:m_len]\n"
        "\n"
        "        for l_idx, layer in enumerate(layers):\n"
        "            rmod_l = router_modules.get(l_idx) if (rtr_refs_g is not None and l_idx in rtr_refs_g) else None\n"
        "            if rmod_l is not None and rtr_refs_g is not None:\n"
        "                t_ref_row = {k: v[row_i] for k, v in rtr_refs_g[l_idx].items()}\n"
        "                rtr_k_l = router_top_ks.get(l_idx, 2)\n"
        "                n_rtr_active += 1\n"
        "                if use_ckpt:\n"
        "                    def _fn_rtr(\n"
        "                        h_in,\n"
        "                        _l=l_idx,\n"
        "                        _layer=layer,\n"
        "                        _ids=id_row,\n"
        "                        _rmod=rmod_l,\n"
        "                        _tref=t_ref_row,\n"
        "                        _rmask=rtr_mask_row,\n"
        "                        _rk=rtr_k_l,\n"
        "                    ):\n"
        "                        cap: list[torch.Tensor] = []\n"
        "                        h_hook = _rmod.register_forward_hook(\n"
        "                            lambda _m, _inp, out, _c=cap: _c.append(extract_router_logits(out))  # type: ignore[arg-type]\n"
        "                        )\n"
        "                        try:\n"
        "                            y_out = arch.run_layer(_layer, _l, h_in, ids=_ids)\n"
        "                        finally:\n"
        "                            h_hook.remove()\n"
        "                        cap_v = [t for t in cap if isinstance(t, torch.Tensor)]\n"
        "                        if cap_v and int(cap_v[-1].shape[0]) == int(_tref[\"lps\"].shape[0]):\n"
        "                            rl_l = router_logit_kl_loss(\n"
        "                                cap_v[-1],\n"
        "                                _tref,\n"
        "                                mask=_rmask,\n"
        "                                kl_weight=router_kl_weight,\n"
        "                                router_margin_weight=router_margin_weight,\n"
        "                                router_top_k=_rk,\n"
        "                            )\n"
        "                        else:\n"
        "                            rl_l = y_out.sum() * 0.0\n"
        "                        return y_out, rl_l\n"
        "\n"
        "                    x, rl_l = checkpoint(_fn_rtr, x, use_reentrant=False)\n"
        "                    router_loss = router_loss + rl_l\n"
        "                else:\n"
        "                    cap_ng: list[torch.Tensor] = []\n"
        "                    h_hook = rmod_l.register_forward_hook(\n"
        "                        lambda _m, _inp, out, _c=cap_ng: _c.append(extract_router_logits(out))  # type: ignore[arg-type]\n"
        "                    )\n"
        "                    try:\n"
        "                        x = arch.run_layer(layer, l_idx, x, ids=id_row)\n"
        "                    finally:\n"
        "                        h_hook.remove()\n"
        "                    cap_v = [t for t in cap_ng if isinstance(t, torch.Tensor)]\n"
        "                    if cap_v and int(cap_v[-1].shape[0]) == int(t_ref_row[\"lps\"].shape[0]):\n"
        "                        router_loss = router_loss + router_logit_kl_loss(\n"
        "                            cap_v[-1],\n"
        "                            t_ref_row,\n"
        "                            mask=rtr_mask_row,\n"
        "                            kl_weight=router_kl_weight,\n"
        "                            router_margin_weight=router_margin_weight,\n"
        "                            router_top_k=rtr_k_l,\n"
        "                        )\n"
        "            elif use_ckpt:\n"
        "                def _fn(h_in, _l=l_idx, _layer=layer, _ids=id_row):\n"
        "                    return arch.run_layer(_layer, _l, h_in, ids=_ids)\n"
        "\n"
        "                x = checkpoint(_fn, x, use_reentrant=False)\n"
        "            else:\n"
        "                x = arch.run_layer(layer, l_idx, x, ids=id_row)\n"
        "\n"
        "            if l_idx in jl_mats:\n"
        "                t_sk = gd[\"jl_sketches\"][l_idx][row_i].to(dev, dtype=torch.float32)\n"
        "                s_sk = x.squeeze(0).float() @ jl_mats[l_idx]\n"
        "                mse_m = (s_sk - t_sk).pow(2).mean() / (t_sk.pow(2).mean() + 1e-4)\n"
        "                rel_mses[l_idx] = float(mse_m.detach().item())\n"
        "                if hid_weight > 0.0:\n"
        "                    hid_loss = hid_loss + mse_m / n_ms\n"
        "\n"
        "        hf = arch.final(x)[:, :-1, :].squeeze(0)\n"
        "        t_fsk = gd[\"final_sketch\"][row_i].to(dev, dtype=torch.float32)\n"
        "        s_fsk = hf.float() @ P_final\n"
        "        mse_f = (s_fsk - t_fsk).pow(2).mean() / (t_fsk.pow(2).mean() + 1e-4)\n"
        "        rel_mses[final_idx] = float(mse_f.detach().item())\n"
        "        if hid_weight > 0.0:\n"
        "            hid_loss = hid_loss + mse_f / n_ms\n"
        "\n"
        "        active_pos = torch.nonzero(m_row, as_tuple=False).squeeze(-1)\n"
        "        if active_pos.numel() == 0:\n"
        "            z = hf.sum() * 0.0\n"
        "            return z, 0.0, 0.0, 1.0, rel_mses, {\"kl_tokens\": np.empty((0,), dtype=np.float32), \"hc_flips\": 0, \"hc_total\": 0}\n"
        "\n"
        "        hf_act = hf.index_select(0, active_pos)\n"
        "        ti_act = gd[\"top_ids\"][row_i].to(dev, dtype=torch.long).index_select(0, active_pos)\n"
        "        tl_act = gd[\"top_lps\"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)\n"
        "        tt_act = gd[\"tail_mass\"][row_i].to(dev, dtype=torch.float32).index_select(0, active_pos)\n"
        "\n"
        "        total_act = int(active_pos.numel())\n"
        "        chunk = 256\n"
        "        loss_kl = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "        loss_margin_sum = torch.zeros((), device=dev, dtype=torch.float32)",
        "        hid_loss = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "        router_loss = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "        rtr_refs_g = gd.get(\"router_refs\") if (want_router_reg and router_modules) else None\n"
        "        n_rtr_active = 0\n"
        "        rel_mses: dict[int, float] = {}\n"
        "        n_ms = len(milestones) + 1\n"
        "\n"
        "        m_row = gd[\"kl_mask\"][row_i].to(head_dev)\n"
        "        rtr_mask_cpu: torch.Tensor | None = None\n"
        "        rtr_mask_by_dev: dict[torch.device, torch.Tensor] = {}\n"
        "        if rtr_refs_g is not None:\n"
        "            rtr_mask_cpu = torch.zeros((int(id_row.shape[1]),), dtype=torch.bool)\n"
        "            m_cpu = gd[\"kl_mask\"][row_i]\n"
        "            m_len = min(int(m_cpu.shape[0]), int(rtr_mask_cpu.shape[0]))\n"
        "            rtr_mask_cpu[:m_len] = m_cpu[:m_len]\n"
        "\n"
        "        for l_idx, layer in enumerate(layers):\n"
        "            ldev = layer_devs[l_idx]\n"
        "            arch_l = archs_by_dev[ldev]\n"
        "            if x.device != ldev:\n"
        "                x = x.to(ldev)\n"
        "            rmod_l = router_modules.get(l_idx) if (rtr_refs_g is not None and l_idx in rtr_refs_g) else None\n"
        "            if rmod_l is not None and rtr_refs_g is not None:\n"
        "                t_ref_row = {k: v[row_i] for k, v in rtr_refs_g[l_idx].items()}\n"
        "                rtr_k_l = router_top_ks.get(l_idx, 2)\n"
        "                if ldev not in rtr_mask_by_dev and rtr_mask_cpu is not None:\n"
        "                    rtr_mask_by_dev[ldev] = rtr_mask_cpu.to(ldev)\n"
        "                rtr_mask_l = rtr_mask_by_dev.get(ldev)\n"
        "                n_rtr_active += 1\n"
        "                if use_ckpt:\n"
        "                    def _fn_rtr(\n"
        "                        h_in,\n"
        "                        _l=l_idx,\n"
        "                        _layer=layer,\n"
        "                        _arch=arch_l,\n"
        "                        _ldev=ldev,\n"
        "                        _ids=id_row,\n"
        "                        _rmod=rmod_l,\n"
        "                        _tref=t_ref_row,\n"
        "                        _rmask=rtr_mask_l,\n"
        "                        _rk=rtr_k_l,\n"
        "                    ):\n"
        "                        cap: list[torch.Tensor] = []\n"
        "                        h_hook = _rmod.register_forward_hook(\n"
        "                            lambda _m, _inp, out, _c=cap: _c.append(extract_router_logits(out))  # type: ignore[arg-type]\n"
        "                        )\n"
        "                        try:\n"
        "                            with _with_layer_on_device(_layer, _ldev, enabled=cpu_layer_offload):\n"
        "                                y_out = _arch.run_layer(_layer, _l, h_in, ids=_ids)\n"
        "                        finally:\n"
        "                            h_hook.remove()\n"
        "                        cap_v = [t for t in cap if isinstance(t, torch.Tensor)]\n"
        "                        if cap_v and int(cap_v[-1].shape[0]) == int(_tref[\"lps\"].shape[0]):\n"
        "                            rl_l = router_logit_kl_loss(\n"
        "                                cap_v[-1],\n"
        "                                _tref,\n"
        "                                mask=_rmask,\n"
        "                                kl_weight=router_kl_weight,\n"
        "                                router_margin_weight=router_margin_weight,\n"
        "                                router_top_k=_rk,\n"
        "                            )\n"
        "                        else:\n"
        "                            rl_l = y_out.sum() * 0.0\n"
        "                        return y_out, rl_l\n"
        "\n"
        "                    x, rl_l = checkpoint(_fn_rtr, x, use_reentrant=False)\n"
        "                    router_loss = router_loss + rl_l.to(head_dev)\n"
        "                else:\n"
        "                    cap_ng: list[torch.Tensor] = []\n"
        "                    h_hook = rmod_l.register_forward_hook(\n"
        "                        lambda _m, _inp, out, _c=cap_ng: _c.append(extract_router_logits(out))  # type: ignore[arg-type]\n"
        "                    )\n"
        "                    try:\n"
        "                        with _with_layer_on_device(layer, ldev, enabled=cpu_layer_offload):\n"
        "                            x = arch_l.run_layer(layer, l_idx, x, ids=id_row)\n"
        "                    finally:\n"
        "                        h_hook.remove()\n"
        "                    cap_v = [t for t in cap_ng if isinstance(t, torch.Tensor)]\n"
        "                    if cap_v and int(cap_v[-1].shape[0]) == int(t_ref_row[\"lps\"].shape[0]):\n"
        "                        rl_ng = router_logit_kl_loss(\n"
        "                            cap_v[-1],\n"
        "                            t_ref_row,\n"
        "                            mask=rtr_mask_l,\n"
        "                            kl_weight=router_kl_weight,\n"
        "                            router_margin_weight=router_margin_weight,\n"
        "                            router_top_k=rtr_k_l,\n"
        "                        )\n"
        "                        router_loss = router_loss + rl_ng.to(head_dev)\n"
        "            elif use_ckpt:\n"
        "                def _fn(h_in, _l=l_idx, _layer=layer, _arch=arch_l, _ldev=ldev, _ids=id_row):\n"
        "                    with _with_layer_on_device(_layer, _ldev, enabled=cpu_layer_offload):\n"
        "                        return _arch.run_layer(_layer, _l, h_in, ids=_ids)\n"
        "\n"
        "                x = checkpoint(_fn, x, use_reentrant=False)\n"
        "            else:\n"
        "                with _with_layer_on_device(layer, ldev, enabled=cpu_layer_offload):\n"
        "                    x = arch_l.run_layer(layer, l_idx, x, ids=id_row)\n"
        "\n"
        "            if l_idx in jl_mats:\n"
        "                t_sk = gd[\"jl_sketches\"][l_idx][row_i].to(ldev, dtype=torch.float32)\n"
        "                s_sk = x.squeeze(0).float() @ jl_mats[l_idx]\n"
        "                mse_m = (s_sk - t_sk).pow(2).mean() / (t_sk.pow(2).mean() + 1e-4)\n"
        "                rel_mses[l_idx] = float(mse_m.detach().item())\n"
        "                if hid_weight > 0.0:\n"
        "                    hid_loss = hid_loss + (mse_m / n_ms).to(head_dev)\n"
        "\n"
        "        if x.device != head_dev:\n"
        "            x = x.to(head_dev)\n"
        "        hf = arch_head.final(x)[:, :-1, :].squeeze(0)\n"
        "        t_fsk = gd[\"final_sketch\"][row_i].to(head_dev, dtype=torch.float32)\n"
        "        s_fsk = hf.float() @ P_final\n"
        "        mse_f = (s_fsk - t_fsk).pow(2).mean() / (t_fsk.pow(2).mean() + 1e-4)\n"
        "        rel_mses[final_idx] = float(mse_f.detach().item())\n"
        "        if hid_weight > 0.0:\n"
        "            hid_loss = hid_loss + mse_f / n_ms\n"
        "\n"
        "        active_pos = torch.nonzero(m_row, as_tuple=False).squeeze(-1)\n"
        "        if active_pos.numel() == 0:\n"
        "            z = hf.sum() * 0.0\n"
        "            return z, 0.0, 0.0, 1.0, rel_mses, {\"kl_tokens\": np.empty((0,), dtype=np.float32), \"hc_flips\": 0, \"hc_total\": 0}\n"
        "\n"
        "        hf_act = hf.index_select(0, active_pos)\n"
        "        ti_act = gd[\"top_ids\"][row_i].to(head_dev, dtype=torch.long).index_select(0, active_pos)\n"
        "        tl_act = gd[\"top_lps\"][row_i].to(head_dev, dtype=torch.float32).index_select(0, active_pos)\n"
        "        tt_act = gd[\"tail_mass\"][row_i].to(head_dev, dtype=torch.float32).index_select(0, active_pos)\n"
        "\n"
        "        total_act = int(active_pos.numel())\n"
        "        chunk = 256\n"
        "        loss_kl = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "        loss_margin_sum = torch.zeros((), device=head_dev, dtype=torch.float32)",
    ),
    (
        "forward_row_focal_head_dev",
        "        loss_kl_wsum = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "        loss_kl_wtot = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "\n"
        "        if use_ckpt and not collect_val_stats:\n"
        "            # Checkpoint each 256-token lm_head + KL + margin chunk so PyTorch frees\n"
        "            # [chunk, vocab] fp32 logits immediately instead of holding all 16-32 chunks\n"
        "            # (~24 GiB on 8K rows with 248K vocab) simultaneously until backward().\n"
        "            head_r_arg = head_r if head_r is not None else torch.empty((0,), device=dev, dtype=torch.float32)",
        "        loss_kl_wsum = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "        loss_kl_wtot = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "\n"
        "        if use_ckpt and not collect_val_stats:\n"
        "            # Checkpoint each 256-token lm_head + KL + margin chunk so PyTorch frees\n"
        "            # [chunk, vocab] fp32 logits immediately instead of holding all 16-32 chunks\n"
        "            # (~24 GiB on 8K rows with 248K vocab) simultaneously until backward().\n"
        "            head_r_arg = head_r if head_r is not None else torch.empty((0,), device=head_dev, dtype=torch.float32)",
    ),
    (
        "exact_anchors_and_ple_ctx_multigpu",
        "    exact_anchors = [(p, orig.to(dev), lam) for p, orig, lam in exact_tracked.values()]\n"
        "    all_ids_flat = [gd[\"ids\"] for gd in groups_td.values()]",
        "    exact_anchors = [(p, orig.to(p.device), lam) for p, orig, lam in exact_tracked.values()]\n"
        "    all_ids_flat = [gd[\"ids\"] for gd in groups_td.values()]",
    ),
    (
        "enter_multigpu_ple_ctx",
        "    with autograd_patches(), ple_ctx(arch, list(range(n_layers)), *all_ids_flat):",
        "    @contextlib.contextmanager\n"
        "    def _multi_ple_ctx():\n"
        "        with contextlib.ExitStack() as _st:\n"
        "            for _gd in gpu_devs:\n"
        "                _l_owned = [i for i in range(n_layers) if layer_devs[i] == _gd]\n"
        "                if _l_owned:\n"
        "                    _st.enter_context(ple_ctx(archs_by_dev[_gd], _l_owned, *all_ids_flat))\n"
        "            yield\n"
        "\n"
        "    with autograd_patches(), _multi_ple_ctx():",
    ),
    (
        "train_loop_resume_and_grad_guard",
        "        peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024**3)) if dev.type == \"cuda\" else 0.0\n"
        "        print(\n"
        "            f\"  [step   0/{total_updates}] BASELINE val_fwd={v0['kl_fwd']:.6f} val_rev={v0['kl_rev']:.6f} \"\n"
        "            f\"top1={v0['top1'] * 100:.2f}% | {_fmt_val_tail(v0)} | {ms_str} | peak_vram={peak_gb:.1f} GiB\",\n"
        "            flush=True,\n"
        "        )\n"
        "\n"
        "        step = 0\n"
        "        micro = 0\n"
        "        no_improve_evals = 0\n"
        "        tr_fwd_acc = 0.0\n"
        "        tr_rev_acc = 0.0\n"
        "        optimizer.zero_grad(set_to_none=True)\n"
        "        rng = np.random.default_rng(42)\n"
        "\n"
        "        for ep_i in range(args.epochs):\n"
        "            if train_row_scores is not None:\n"
        "                ep_items, _ = build_curriculum_schedule(\n"
        "                    train_items,\n"
        "                    train_row_scores,\n"
        "                    hard_top_frac=hard_top_frac,\n"
        "                    hard_oversample=hard_oversample,\n"
        "                    seed=42 + ep_i,\n"
        "                )\n"
        "            else:\n"
        "                order = rng.permutation(len(train_items)).tolist()\n"
        "                ep_items = [train_items[idx_item] for idx_item in order]\n"
        "\n"
        "            for gname, row_i in ep_items:\n"
        "                if gname == \"long\" and dev.type == \"cuda\":\n"
        "                    torch.cuda.empty_cache()\n"
        "                t_row = time.time()\n"
        "                prog = min(1.0, step / max(1, total_updates))\n"
        "                hid_w = args.hid_start * (1.0 - prog) + args.hid_end * prog\n"
        "\n"
        "                loss_row, lf, lr_, _t1, _mses, _xst = forward_row(gname, row_i, use_ckpt=True, hid_weight=hid_w)\n"
        "\n"
        "                reg = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "                if exact_anchors:\n"
        "                    r_ex = torch.zeros((), device=dev, dtype=torch.float32)\n"
        "                    for p, orig_p, lam in exact_anchors:\n"
        "                        diff = p.float() - orig_p\n"
        "                        r_ex = r_ex + lam * (diff.pow(2).sum() / (orig_p.pow(2).sum() + 1e-6))\n"
        "                    reg = reg + r_ex / len(exact_anchors)\n"
        "\n"
        "                total_loss = (loss_row + args.anchor_scale * reg) / args.grad_accum\n"
        "                total_loss.backward()\n"
        "                tr_fwd_acc += lf\n"
        "                tr_rev_acc += lr_\n"
        "                micro += 1\n"
        "\n"
        "                if micro % args.grad_accum == 0:\n"
        "                    step += 1\n"
        "                    warmup = max(2, total_updates // 10)\n"
        "                    if step <= warmup:\n"
        "                        lr_mult = step / warmup\n"
        "                    else:\n"
        "                        p_cos = (step - warmup) / max(1, total_updates - warmup)\n"
        "                        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p_cos)))\n"
        "                    for pg in optimizer.param_groups:\n"
        "                        pg[\"lr\"] = pg[\"base_lr\"] * lr_mult\n"
        "\n"
        "                    active_srow_masks = capture_active_srow_masks(optimizer) if args.srow_reg > 0.0 else {}\n"
        "                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)\n"
        "                    optimizer.step()\n"
        "                    if args.srow_reg > 0.0:\n"
        "                        apply_active_srow_proximal_decay(\n"
        "                            optimizer,\n"
        "                            active_srow_masks,\n"
        "                            srow_reg=args.srow_reg,\n"
        "                            anchor_scale=args.anchor_scale,\n"
        "                        )\n"
        "                    optimizer.zero_grad(set_to_none=True)\n"
        "                    if dev.type == \"cuda\":\n"
        "                        torch.cuda.empty_cache()",
        "        peak_max_gb, peak_tot_gb = _ws2_total_vram_gib(gpu_devs, peak=True)\n"
        "        print(\n"
        "            f\"  [step   0/{total_updates}] BASELINE val_fwd={v0['kl_fwd']:.6f} val_rev={v0['kl_rev']:.6f} \"\n"
        "            f\"top1={v0['top1'] * 100:.2f}% | {_fmt_val_tail(v0)} | {ms_str} | \"\n"
        "            f\"peak_vram={peak_max_gb:.1f} GiB/gpu ({peak_tot_gb:.1f} GiB tot)\",\n"
        "            flush=True,\n"
        "        )\n"
        "\n"
        "        step = 0\n"
        "        micro = 0\n"
        "        no_improve_evals = 0\n"
        "        tr_fwd_acc = 0.0\n"
        "        tr_rev_acc = 0.0\n"
        "        resume_ep = 0\n"
        "        resume_row_cursor = 0\n"
        "        save_every = max(0, int(getattr(args, \"save_every\", 0)))\n"
        "        want_resume = bool(getattr(args, \"resume\", False))\n"
        "        ckpt_path_arg = getattr(args, \"resume_ckpt\", None)\n"
        "        resume_ckpt_path = Path(ckpt_path_arg) if ckpt_path_arg else (dst_dir / \"_distill_resume_ckpt.pt\")\n"
        "        if want_resume and resume_ckpt_path.is_file():\n"
        "            ck = torch.load(resume_ckpt_path, map_location=\"cpu\", weights_only=False)\n"
        "            load_snapshot(ck[\"live_snap\"])\n"
        "            optimizer.load_state_dict(ck[\"optimizer_state\"])\n"
        "            _ws2_move_optimizer_state_to_params(optimizer)\n"
        "            step = int(ck[\"step\"])\n"
        "            micro = int(ck[\"micro\"])\n"
        "            resume_ep = int(ck[\"ep_i\"])\n"
        "            resume_row_cursor = int(ck[\"row_cursor\"])\n"
        "            no_improve_evals = int(ck[\"no_improve_evals\"])\n"
        "            best_improved_any = bool(ck[\"best_improved_any\"])\n"
        "            best_metrics = dict(ck[\"best_metrics\"])\n"
        "            best_snap = ck[\"best_snap\"]\n"
        "            ema_snap = ck[\"ema_snap\"]\n"
        "            best_ema_metrics = ck.get(\"best_ema_metrics\")\n"
        "            best_ema_snap = ck.get(\"best_ema_snap\")\n"
        "            top_k_snaps = ck.get(\"top_k_snaps\", [])\n"
        "            grad_guard.scale = float(ck.get(\"grad_scale\", grad_guard.scale))\n"
        "            grad_guard.skipped_steps = int(ck.get(\"grad_skipped\", 0))\n"
        "            print(\n"
        "                f\"[fitq distill] RESUMED from {resume_ckpt_path}: step={step}/{total_updates} \"\n"
        "                f\"(ep={resume_ep}, row={resume_row_cursor}, best_val_fwd={best_metrics['kl_fwd']:.6f})\",\n"
        "                flush=True,\n"
        "            )\n"
        "        optimizer.zero_grad(set_to_none=True)\n"
        "        rng = np.random.default_rng(42)\n"
        "\n"
        "        for ep_i in range(args.epochs):\n"
        "            if train_row_scores is not None:\n"
        "                ep_items, _ = build_curriculum_schedule(\n"
        "                    train_items,\n"
        "                    train_row_scores,\n"
        "                    hard_top_frac=hard_top_frac,\n"
        "                    hard_oversample=hard_oversample,\n"
        "                    seed=42 + ep_i,\n"
        "                )\n"
        "            else:\n"
        "                order = rng.permutation(len(train_items)).tolist()\n"
        "                ep_items = [train_items[idx_item] for idx_item in order]\n"
        "            if ep_i < resume_ep:\n"
        "                continue\n"
        "\n"
        "            for row_cursor, (gname, row_i) in enumerate(ep_items):\n"
        "                if ep_i == resume_ep and row_cursor < resume_row_cursor:\n"
        "                    continue\n"
        "                if gname == \"long\":\n"
        "                    _ws2_empty_caches(gpu_devs)\n"
        "                t_row = time.time()\n"
        "                prog = min(1.0, step / max(1, total_updates))\n"
        "                hid_w = args.hid_start * (1.0 - prog) + args.hid_end * prog\n"
        "\n"
        "                loss_row, lf, lr_, _t1, _mses, _xst = forward_row(gname, row_i, use_ckpt=True, hid_weight=hid_w)\n"
        "\n"
        "                reg = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "                if exact_anchors:\n"
        "                    r_ex = torch.zeros((), device=head_dev, dtype=torch.float32)\n"
        "                    for p, orig_p, lam in exact_anchors:\n"
        "                        diff = p.float() - orig_p\n"
        "                        r_ex = r_ex + (lam * (diff.pow(2).sum() / (orig_p.pow(2).sum() + 1e-6))).to(head_dev)\n"
        "                    reg = reg + r_ex / len(exact_anchors)\n"
        "\n"
        "                total_loss = (loss_row + args.anchor_scale * reg) / args.grad_accum\n"
        "                grad_guard.scale_loss(total_loss).backward()\n"
        "                tr_fwd_acc += lf\n"
        "                tr_rev_acc += lr_\n"
        "                micro += 1\n"
        "\n"
        "                if micro % args.grad_accum == 0:\n"
        "                    step += 1\n"
        "                    warmup = max(2, total_updates // 10)\n"
        "                    if step <= warmup:\n"
        "                        lr_mult = step / warmup\n"
        "                    else:\n"
        "                        p_cos = (step - warmup) / max(1, total_updates - warmup)\n"
        "                        lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p_cos)))\n"
        "                    for pg in optimizer.param_groups:\n"
        "                        pg[\"lr\"] = pg[\"base_lr\"] * lr_mult\n"
        "\n"
        "                    if grad_guard.unscale_and_check_finite(all_params):\n"
        "                        active_srow_masks = capture_active_srow_masks(optimizer) if args.srow_reg > 0.0 else {}\n"
        "                        _ws2_clip_grad_norm_multidev(all_params, 1.0)\n"
        "                        optimizer.step()\n"
        "                        if args.srow_reg > 0.0:\n"
        "                            apply_active_srow_proximal_decay(\n"
        "                                optimizer,\n"
        "                                active_srow_masks,\n"
        "                                srow_reg=args.srow_reg,\n"
        "                                anchor_scale=args.anchor_scale,\n"
        "                            )\n"
        "                    else:\n"
        "                        print(\n"
        "                            f\"  [ws2-v100-amp] step {step}: non-finite gradient detected; skipped optimizer.step() \"\n"
        "                            f\"(new grad_scale={grad_guard.scale:g}, total_skipped={grad_guard.skipped_steps})\",\n"
        "                            flush=True,\n"
        "                        )\n"
        "                    optimizer.zero_grad(set_to_none=True)\n"
        "                    _ws2_empty_caches(gpu_devs)",
    ),
    (
        "train_loop_periodic_save",
        "                    else:\n"
        "                        print(\n"
        "                            f\"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} tr_fwd={avg_f:.5f} \"\n"
        "                            f\"tr_rev={avg_r:.5f} ({time.time() - t_row:.1f}s/row)\",\n"
        "                            flush=True,\n"
        "                        )",
        "                    else:\n"
        "                        print(\n"
        "                            f\"  [step {step:3d}/{total_updates}] mult={lr_mult:.2f} tr_fwd={avg_f:.5f} \"\n"
        "                            f\"tr_rev={avg_r:.5f} ({time.time() - t_row:.1f}s/row)\",\n"
        "                            flush=True,\n"
        "                        )\n"
        "                    if save_every > 0 and (step % save_every == 0 or step == total_updates):\n"
        "                        _ws2_save_resume_ckpt(\n"
        "                            resume_ckpt_path,\n"
        "                            {\n"
        "                                \"step\": step,\n"
        "                                \"micro\": micro,\n"
        "                                \"ep_i\": ep_i,\n"
        "                                \"row_cursor\": row_cursor + 1,\n"
        "                                \"no_improve_evals\": no_improve_evals,\n"
        "                                \"best_improved_any\": best_improved_any,\n"
        "                                \"best_metrics\": best_metrics,\n"
        "                                \"best_snap\": best_snap,\n"
        "                                \"ema_snap\": ema_snap,\n"
        "                                \"best_ema_metrics\": best_ema_metrics,\n"
        "                                \"best_ema_snap\": best_ema_snap,\n"
        "                                \"top_k_snaps\": top_k_snaps,\n"
        "                                \"live_snap\": snapshot_params(),\n"
        "                                \"optimizer_state\": optimizer.state_dict(),\n"
        "                                \"grad_scale\": grad_guard.scale,\n"
        "                                \"grad_skipped\": grad_guard.skipped_steps,\n"
        "                            },\n"
        "                        )\n"
        "                        print(f\"  [ckpt] saved resume checkpoint at step {step} -> {resume_ckpt_path}\", flush=True)",
    ),
    (
        "cleanup_multigpu_archs",
        "    del layers, arch, optimizer, exact_anchors, quant_head, best_snap, ema_snap, winner_snap, top_k_snaps, best_ema_snap, final_candidates\n"
        "    gc.collect()\n"
        "    if dev.type == \"cuda\":\n"
        "        torch.cuda.empty_cache()",
        "    del layers, arch, arch_head, archs_by_dev, optimizer, exact_anchors, quant_head, best_snap, ema_snap, winner_snap, top_k_snaps, best_ema_snap, final_candidates\n"
        "    gc.collect()\n"
        "    _ws2_empty_caches(gpu_devs)",
    ),
    (
        "summary_ws2_meta",
        "    summary: dict[str, Any] = {\n        \"recipe\": str(getattr(args, \"recipe\", \"default\")),",
        "    summary: dict[str, Any] = {\n"
        "        \"recipe\": str(getattr(args, \"recipe\", \"default\")),\n"
        "        \"amp_dtype\": amp_dtype_resolved,\n"
        "        \"multi_gpu_layers\": [str(d) for d in gpu_devs],\n"
        "        \"cpu_layer_offload\": bool(cpu_layer_offload),\n"
        "        \"grad_scale_final\": float(grad_guard.scale),\n"
        "        \"grad_scale_skipped_steps\": int(grad_guard.skipped_steps),",
    ),
    (
        "cli_add_ws2_flags",
        "    ap.add_argument(\"--device\", default=\"cuda:0\", help=\"Execution device (default: cuda:0)\")",
        "    ap.add_argument(\"--device\", default=\"cuda:0\", help=\"Execution device (default: cuda:0)\")\n"
        "    ap.add_argument(\n"
        "        \"--amp-dtype\",\n"
        "        choices=[\"auto\", \"bf16\", \"fp16\"],\n"
        "        default=\"auto\",\n"
        "        help=\"Compute dtype: auto (fp16 on sm_<80 V100, bf16 on sm_>=80), bf16, or fp16 (default: auto)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--multi-gpu-layers\",\n"
        "        default=None,\n"
        "        metavar=\"GPUS\",\n"
        "        help=\"Comma-separated CUDA device IDs to shard layers across with zero CPU offload (e.g. 0,1,2,3,4,5,6,7)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--teacher-gpus\",\n"
        "        default=None,\n"
        "        metavar=\"GPUS\",\n"
        "        help=\"Comma-separated CUDA device IDs for N-GPU data-parallel teacher extraction (default: --multi-gpu-layers)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--cpu-layer-offload\",\n"
        "        action=argparse.BooleanOptionalAction,\n"
        "        default=False,\n"
        "        help=\"Single-GPU fallback: stream frozen layer weights from host RAM (ignored when --multi-gpu-layers is set)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--pin-offload\",\n"
        "        action=argparse.BooleanOptionalAction,\n"
        "        default=False,\n"
        "        help=\"Pin CPU-offloaded frozen layer tensors in host RAM (default: False)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--teacher-batch-size\",\n"
        "        type=int,\n"
        "        default=0,\n"
        "        help=\"Optional override for Step-1 teacher extraction 4K batch size (default: 4, or 2 w/ --cpu-layer-offload)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--grad-scale\",\n"
        "        type=float,\n"
        "        default=0.0,\n"
        "        help=\"Static/backoff loss scale before backward (0.0 = auto: 1024.0 on fp16, 1.0 on bf16)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--save-every\",\n"
        "        type=int,\n"
        "        default=0,\n"
        "        help=\"Save durable NVMe resume checkpoint every N optimizer steps (0 = disabled; ws2 default: 8)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--resume\",\n"
        "        action=argparse.BooleanOptionalAction,\n"
        "        default=False,\n"
        "        help=\"Resume training from --resume-ckpt (or <quant-out>/_distill_resume_ckpt.pt) if present\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--resume-ckpt\",\n"
        "        default=None,\n"
        "        metavar=\"PATH\",\n"
        "        help=\"Optional explicit path for periodic save/resume checkpoint (.pt)\",\n"
        "    )",
    ),
)


# =============================================================================
# 3. Patch Engine (`--check`, `--apply`, `--revert`)
# =============================================================================

def backup_path_for(target: Path) -> Path:
    return Path(str(target) + BACKUP_SUFFIX)


def check_patch_state(target: Path) -> Dict[str, object]:
    """Inspect whether `target` is UNPATCHED (cleanly patchable), PATCHED, or DRIFTED."""
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")
    raw_bytes = target.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    has_marker = (PATCH_MARKER_BEGIN in raw) and (PATCH_MARKER_END in raw)
    if has_marker:
        missing_after = [name for name, _old, new in HUNK_SPECS if new not in raw]
        state = "PATCHED" if not missing_after else "PARTIAL_OR_DRIFTED"
        return {
            "state": state,
            "target": str(target),
            "sha256": file_sha,
            "backup_exists": backup_path_for(target).is_file(),
            "missing_patched_hunks": missing_after,
            "n_hunks": len(HUNK_SPECS),
        }

    missing_anchors: List[str] = []
    ambiguous_anchors: List[str] = []
    for name, old, _new in HUNK_SPECS:
        cnt = raw.count(old)
        if cnt == 0:
            missing_anchors.append(name)
        elif cnt > 1:
            ambiguous_anchors.append(f"{name}(count={cnt})")
    state = "UNPATCHED" if (not missing_anchors and not ambiguous_anchors) else "DRIFTED"
    return {
        "state": state,
        "target": str(target),
        "sha256": file_sha,
        "backup_exists": backup_path_for(target).is_file(),
        "missing_anchors": missing_anchors,
        "ambiguous_anchors": ambiguous_anchors,
        "n_hunks": len(HUNK_SPECS),
    }


def apply_patch(target: Path, *, verify_compile: bool = True) -> Dict[str, object]:
    """Idempotently apply the 8x-V100 patch to `fitq/distill.py` with backup + py_compile gate."""
    info = check_patch_state(target)
    if info["state"] == "PATCHED":
        return {"action": "ALREADY_PATCHED", **info}
    if info["state"] != "UNPATCHED":
        raise RuntimeError(f"Refusing to patch {target}: state={info['state']} details={info}")

    orig_bytes = target.read_bytes()
    newline_crlf = b"\r\n" in orig_bytes
    text = orig_bytes.decode("utf-8").replace("\r\n", "\n")

    patched = text
    for name, old, new in HUNK_SPECS:
        cnt = patched.count(old)
        if cnt != 1:
            raise RuntimeError(f"Hunk {name!r} expected 1 match, found {cnt}")
        patched = patched.replace(old, new, 1)

    bak = backup_path_for(target)
    if not bak.exists():
        bak.write_bytes(orig_bytes)

    out_text = patched.replace("\n", "\r\n") if newline_crlf else patched
    tmp = Path(str(target) + ".ws2_8xv100.tmp")
    tmp.write_bytes(out_text.encode("utf-8"))
    if verify_compile:
        py_compile.compile(str(tmp), doraise=True)
    tmp.replace(target)

    post = check_patch_state(target)
    if post["state"] != "PATCHED":
        raise RuntimeError(f"Post-apply verification failed: {post}")
    return {
        "action": "APPLIED",
        "orig_sha256": hashlib.sha256(orig_bytes).hexdigest(),
        "patched_sha256": post["sha256"],
        "backup_path": str(bak.name),
        "n_hunks_applied": len(HUNK_SPECS),
        "state": post["state"],
    }


def revert_patch(target: Path) -> Dict[str, object]:
    """Revert `target` byte-exact from its `.ws2_8xv100_orig.bak` backup (or reverse hunks)."""
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")
    bak = backup_path_for(target)
    if bak.is_file():
        orig_bytes = bak.read_bytes()
        tmp = Path(str(target) + ".ws2_8xv100.rev.tmp")
        tmp.write_bytes(orig_bytes)
        tmp.replace(target)
        bak.unlink()
        post = check_patch_state(target)
        return {
            "action": "REVERTED_FROM_BACKUP",
            "restored_sha256": hashlib.sha256(orig_bytes).hexdigest(),
            "state": post["state"],
        }

    info = check_patch_state(target)
    if info["state"] == "UNPATCHED":
        return {"action": "ALREADY_UNPATCHED", **info}
    if info["state"] != "PATCHED":
        raise RuntimeError(f"Cannot revert {target}: no backup and state={info['state']}")

    raw_bytes = target.read_bytes()
    newline_crlf = b"\r\n" in raw_bytes
    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    reverted = text
    for name, old, new in reversed(HUNK_SPECS):
        cnt = reverted.count(new)
        if cnt != 1:
            raise RuntimeError(f"Reverse hunk {name!r} expected 1 match, found {cnt}")
        reverted = reverted.replace(new, old, 1)
    out_text = reverted.replace("\n", "\r\n") if newline_crlf else reverted
    out_bytes = out_text.encode("utf-8")
    target.write_bytes(out_bytes)
    post = check_patch_state(target)
    return {
        "action": "REVERTED_BY_HUNKS",
        "restored_sha256": hashlib.sha256(out_bytes).hexdigest(),
        "state": post["state"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Surgical 8x Tesla V100-SXM2-16GB patcher for radbrad86/fitq fitq/distill.py",
    )
    p.add_argument("--target", required=True, help="Path to fitq-ac/fitq/distill.py")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--check", action="store_true", help="Check whether target is UNPATCHED / PATCHED / DRIFTED")
    grp.add_argument("--apply", action="store_true", help="Apply 8x-V100 FP16 + multi-GPU + checkpoint patch")
    grp.add_argument("--revert", action="store_true", help="Revert target byte-exact to original")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    target = Path(args.target).resolve()
    if args.check:
        res = check_patch_state(target)
        print(json.dumps(res, indent=2))
        return 0 if res["state"] in ("UNPATCHED", "PATCHED") else 1
    if args.apply:
        res = apply_patch(target)
        print(json.dumps(res, indent=2))
        return 0
    if args.revert:
        res = revert_patch(target)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
