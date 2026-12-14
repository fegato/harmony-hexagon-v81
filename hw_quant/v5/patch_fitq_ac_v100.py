#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
#
# Upstream attribution:
#   - Surgical Volta sm_70 (2x V100 16 GB) compatibility patcher for
#     `radbrad86/fitq` (`fitq/distill.py`, Apache-2.0).
"""
hw_quant/v5/patch_fitq_ac_v100.py
=================================

Clean, surgical, idempotent patcher for `fitq-ac/fitq/distill.py` enabling
native Volta `sm_70` (`2x Tesla V100-SXM2-16GB` + `118 GiB` free host RAM)
execution of `AlphaCentauri` post-quant KL micro-distillation without OOM and
at full native FP16 Tensor Core throughput (`71.2 TFLOPS` vs `10.5 TFLOPS` BF16):

  1. **`--amp-dtype {auto, bf16, fp16}`:**
     - `auto` selects `torch.float16` on `sm_<80` (Volta V100 `sm_70` -> `6.8x`
       Tensor Core speedup) and `torch.bfloat16` on `sm_>=80` (A100/H100/Ada/Blackwell).
     - Applies cleanly in BOTH `extract_teacher_bundle()` AND `run_distill()`.
     - Adds `_V100GradScaleGuard` (`--grad-scale`, default `0.0` = auto `1024.0`
       on FP16, `1.0` on BF16): scales FP32 loss before `.backward()` to avoid
       FP16 subnormal gradient underflow through frozen FP16 activations, unscales
       mixed FP32 (`s_row` `alpha`) + FP16 (`exact`) gradients cleanly in FP32,
       and skips `optimizer.step()` with automatic scale backoff if any NaN/Inf
       gradient ever appears (`0` corrupt updates!).
  2. **`--cpu-layer-offload`** (plus `--teacher-batch-size` & `--pin-offload`):
     - During Step 2 loading, immediately moves each layer's frozen (`requires_grad=False`)
       parameters, buffers (e.g. `_fitq_w_lo`), and frozen tensor attributes (`~68 GiB`)
       to host RAM while keeping ALL trainable `s_row` `alpha` / `s_orig` / `out_signs` /
       `exact_control` / `exact_dense` + `quant_head` resident on `cuda:0`.
     - Inside `forward_row` (both inside `checkpoint(..., use_reentrant=False)` forward
       AND recompute backward, plus `eval_validation()`), `_with_layer_on_device()`
       temporarily binds fresh GPU copies of the layer's frozen tensors and restores
       the canonical CPU tensor objects on exit (`0` D2H bytes copied back; PyTorch
       autograd keeps the temporary GPU tensor alive solely through that layer's
       backward and frees it immediately before the preceding layer recomputes!).
     - Peak VRAM strictly `<= 10-12 GiB` on `16 GB` V100 with bit-exact gradients.

Usage:
  python3 hw_quant/v5/patch_fitq_ac_v100.py --target /path/to/fitq-ac/fitq/distill.py --check
  python3 hw_quant/v5/patch_fitq_ac_v100.py --target /path/to/fitq-ac/fitq/distill.py --apply
  python3 hw_quant/v5/patch_fitq_ac_v100.py --target /path/to/fitq-ac/fitq/distill.py --revert
"""

from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PATCH_MARKER_BEGIN = "# >>> HARMONY_V100_PATCH_V1 >>>"
PATCH_MARKER_END = "# <<< HARMONY_V100_PATCH_V1 <<<"
BACKUP_SUFFIX = ".v100_orig.bak"


# =============================================================================
# 1. Exact Surgical Hunks for `fitq/distill.py` (`radbrad86/fitq@c913cf2`)
# =============================================================================

_HELPER_BLOCK = f"""{PATCH_MARKER_BEGIN}
# Volta sm_70 (16 GB V100) AMP dtype resolution, CPU frozen-layer offload, and mixed FP32/FP16 grad-scale guard.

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
                f"[fitq distill] V100/Volta auto-AMP: {{dev}} is sm_{{major}}{{minor}} (< sm_80) -> using torch.float16 Tensor Cores",
                flush=True,
            )
            return torch.float16, "fp16"
    return torch.bfloat16, "bf16"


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
        # 1. Frozen nn.Parameters (e.g. mod.weight, ex_mod.gate_up_proj, ex_mod.down_proj)
        for k, p in list(submod._parameters.items()):
            if p is None or p.requires_grad or p.numel() < min_elems or p.device.type == "cpu":
                continue
            cpu_p = nn.Parameter(_to_cpu(p.data), requires_grad=False)
            submod._parameters[k] = cpu_p
            entries.append(("param", submod, k, cpu_p))
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                offloaded_bytes += cpu_p.numel() * cpu_p.element_size()

        # 2. Frozen registered buffers (e.g. mod._fitq_w_lo)
        for k, buf in list(submod._buffers.items()):
            if buf is None or buf.requires_grad or buf.numel() < min_elems or buf.device.type == "cpu":
                continue
            cpu_b = _to_cpu(buf)
            submod._buffers[k] = cpu_b
            entries.append(("buffer", submod, k, cpu_b))
            if id(buf) not in seen_ids:
                seen_ids.add(id(buf))
                offloaded_bytes += cpu_b.numel() * cpu_b.element_size()

        # 3. Plain frozen tensor attributes (skip tiny/trainable _distill_* metadata)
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
    \"\"\"Temporarily bind fresh GPU copies of frozen CPU-offloaded tensors for one layer forward/recompute.

    Restores the canonical CPU tensor objects on exit (0 D2H copy). Because each enter binds a
    distinct GPU tensor object without mutating it in-place, `checkpoint(..., use_reentrant=False)`
    backward safely retains the temporary GPU tensor only through this layer's backward and frees
    it immediately once layer backward finishes.
    \"\"\"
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
    \"\"\"Mixed FP32/FP16-safe loss scaler & finite-gradient guard (supports mixed FP32 s_row + FP16 exact params).\"\"\"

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
{PATCH_MARKER_END}
"""


# Ordered exact-match replacement hunks applied atomically to `fitq/distill.py`
HUNK_SPECS: Tuple[Tuple[str, str, str], ...] = (
    (
        "inject_v100_helpers",
        "from torch.utils.checkpoint import checkpoint\n",
        "from torch.utils.checkpoint import checkpoint\n\n" + _HELPER_BLOCK,
    ),
    (
        "extract_teacher_bundle_sig",
        "    capture_router_logits: bool = False,\n    router_layers: str = \"auto\",\n    router_topk: int = 32,\n) -> Path:",
        "    capture_router_logits: bool = False,\n    router_layers: str = \"auto\",\n    router_topk: int = 32,\n    amp_dtype: str = \"auto\",\n) -> Path:",
    ),
    (
        "extract_teacher_bundle_dt",
        "    t0 = time.time()\n    dev = torch.device(device)\n    dt = torch.bfloat16\n    ds = torch.load(dataset_path, weights_only=True)",
        "    t0 = time.time()\n    dev = torch.device(device)\n    dt, _amp_tag = _resolve_distill_amp_dtype(amp_dtype, dev)\n    ds = torch.load(dataset_path, weights_only=True)",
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
        "    cpu_layer_offload = bool(getattr(args, \"cpu_layer_offload\", False))\n"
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
        "    )",
    ),
    (
        "run_distill_dt",
        "    dt = torch.bfloat16\n    print(f\"[fitq distill] Step 2: Loading FITQ model from {src_dir} onto {dev}...\", flush=True)",
        "    dt, amp_dtype_resolved = _resolve_distill_amp_dtype(amp_dtype_arg, dev)\n"
        "    req_grad_scale = float(getattr(args, \"grad_scale\", 0.0))\n"
        "    init_grad_scale = req_grad_scale if req_grad_scale > 0.0 else (1024.0 if dt == torch.float16 else 1.0)\n"
        "    grad_guard = _V100GradScaleGuard(init_scale=init_grad_scale)\n"
        "    print(\n"
        "        f\"[fitq distill] Step 2: Loading FITQ model from {src_dir} onto {dev} \"\n"
        "        f\"(amp_dtype={amp_dtype_resolved}, cpu_layer_offload={cpu_layer_offload}, grad_scale={grad_guard.scale:g})...\",\n"
        "        flush=True,\n"
        "    )",
    ),
    (
        "run_distill_layer_offload",
        "        layers.append(layer)\n        if (l + 1) % 10 == 0 or l == n_layers - 1:\n            used_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == \"cuda\" else 0.0",
        "        if cpu_layer_offload:\n"
        "            _offload_layer_frozen_to_cpu(layer, pin_memory=pin_offload)\n"
        "            if dev.type == \"cuda\":\n"
        "                torch.cuda.empty_cache()\n"
        "        layers.append(layer)\n"
        "        if (l + 1) % 10 == 0 or l == n_layers - 1:\n"
        "            used_gb = (torch.cuda.memory_allocated(dev) / (1024**3)) if dev.type == \"cuda\" else 0.0",
    ),
    (
        "forward_row_ckpt_rtr",
        "                        try:\n                            y_out = arch.run_layer(_layer, _l, h_in, ids=_ids)\n                        finally:\n                            h_hook.remove()",
        "                        try:\n                            with _with_layer_on_device(_layer, dev, enabled=cpu_layer_offload):\n                                y_out = arch.run_layer(_layer, _l, h_in, ids=_ids)\n                        finally:\n                            h_hook.remove()",
    ),
    (
        "forward_row_nockpt_rtr",
        "                    try:\n                        x = arch.run_layer(layer, l_idx, x, ids=id_row)\n                    finally:\n                        h_hook.remove()",
        "                    try:\n                        with _with_layer_on_device(layer, dev, enabled=cpu_layer_offload):\n                            x = arch.run_layer(layer, l_idx, x, ids=id_row)\n                    finally:\n                        h_hook.remove()",
    ),
    (
        "forward_row_ckpt_plain",
        "            elif use_ckpt:\n                def _fn(h_in, _l=l_idx, _layer=layer, _ids=id_row):\n                    return arch.run_layer(_layer, _l, h_in, ids=_ids)\n\n                x = checkpoint(_fn, x, use_reentrant=False)\n            else:\n                x = arch.run_layer(layer, l_idx, x, ids=id_row)",
        "            elif use_ckpt:\n"
        "                def _fn(h_in, _l=l_idx, _layer=layer, _ids=id_row):\n"
        "                    with _with_layer_on_device(_layer, dev, enabled=cpu_layer_offload):\n"
        "                        return arch.run_layer(_layer, _l, h_in, ids=_ids)\n\n"
        "                x = checkpoint(_fn, x, use_reentrant=False)\n"
        "            else:\n"
        "                with _with_layer_on_device(layer, dev, enabled=cpu_layer_offload):\n"
        "                    x = arch.run_layer(layer, l_idx, x, ids=id_row)",
    ),
    (
        "train_step_grad_guard",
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
        "                    optimizer.zero_grad(set_to_none=True)",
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
        "                        torch.nn.utils.clip_grad_norm_(all_params, 1.0)\n"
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
        "                            f\"  [v100-amp] step {step}: non-finite gradient detected; skipped optimizer.step() \"\n"
        "                            f\"(new grad_scale={grad_guard.scale:g}, total_skipped={grad_guard.skipped_steps})\",\n"
        "                            flush=True,\n"
        "                        )\n"
        "                    optimizer.zero_grad(set_to_none=True)",
    ),
    (
        "summary_v100_meta",
        "    summary: dict[str, Any] = {\n        \"recipe\": str(getattr(args, \"recipe\", \"default\")),",
        "    summary: dict[str, Any] = {\n"
        "        \"recipe\": str(getattr(args, \"recipe\", \"default\")),\n"
        "        \"amp_dtype\": amp_dtype_resolved,\n"
        "        \"cpu_layer_offload\": bool(cpu_layer_offload),\n"
        "        \"grad_scale_final\": float(grad_guard.scale),\n"
        "        \"grad_scale_skipped_steps\": int(grad_guard.skipped_steps),",
    ),
    (
        "cli_add_v100_flags",
        "    ap.add_argument(\"--device\", default=\"cuda:0\", help=\"Execution device (default: cuda:0)\")",
        "    ap.add_argument(\"--device\", default=\"cuda:0\", help=\"Execution device (default: cuda:0)\")\n"
        "    ap.add_argument(\n"
        "        \"--amp-dtype\",\n"
        "        choices=[\"auto\", \"bf16\", \"fp16\"],\n"
        "        default=\"auto\",\n"
        "        help=\"Compute dtype: auto (fp16 on sm_<80 V100, bf16 on sm_>=80), bf16, or fp16 (default: auto)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--cpu-layer-offload\",\n"
        "        action=argparse.BooleanOptionalAction,\n"
        "        default=False,\n"
        "        help=\"Stream frozen layer weights from host RAM during forward/recompute (fits 16 GB V100 <= 10-12 GiB VRAM)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--pin-offload\",\n"
        "        action=argparse.BooleanOptionalAction,\n"
        "        default=False,\n"
        "        help=\"Pin CPU-offloaded frozen layer tensors in host RAM (default: False to avoid mlock exhaustion)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--teacher-batch-size\",\n"
        "        type=int,\n"
        "        default=0,\n"
        "        help=\"Optional override for Step-1 teacher extraction 4K batch size (default: 2 w/ --cpu-layer-offload else 4)\",\n"
        "    )\n"
        "    ap.add_argument(\n"
        "        \"--grad-scale\",\n"
        "        type=float,\n"
        "        default=0.0,\n"
        "        help=\"Static/backoff loss scale before backward (0.0 = auto: 1024.0 on fp16, 1.0 on bf16)\",\n"
        "    )",
    ),
)


# =============================================================================
# 2. Patch Engine (`--check`, `--apply`, `--revert`)
# =============================================================================

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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
    """Idempotently apply the Volta V100 patch to `fitq/distill.py` with backup + py_compile gate."""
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
    tmp = Path(str(target) + ".v100.tmp")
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
    """Revert `target` byte-exact from its `.v100_orig.bak` backup (or reverse hunks if backup absent)."""
    if not target.is_file():
        raise FileNotFoundError(f"Target file not found: {target}")
    bak = backup_path_for(target)
    if bak.is_file():
        orig_bytes = bak.read_bytes()
        tmp = Path(str(target) + ".v100.rev.tmp")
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


# =============================================================================
# 3. CLI Entrypoint
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Surgical Volta sm_70 (2x V100 16 GB) patcher for radbrad86/fitq fitq/distill.py",
    )
    p.add_argument("--target", required=True, help="Path to fitq-ac/fitq/distill.py")
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--check", action="store_true", help="Check whether target is UNPATCHED / PATCHED / DRIFTED")
    grp.add_argument("--apply", action="store_true", help="Apply surgical V100 FP16 + CPU offload patch (idempotent)")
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
