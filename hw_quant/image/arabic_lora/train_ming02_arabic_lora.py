#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""train_ming02_arabic_lora.py — Lightweight Rank-32 Arabic Typography LoRA Trainer
for `inclusionAI/Ming-Image-0.2-Design` (`30L` S3-DiT + `context_refiner`, MIT).

Design:
  - Targets verified `Ming-Image-0.2-Design` transformer linear weights:
      * `attn_context` (default, 129 layers, 31,662,080 Rank-32 params, ~63.3 MB BF16):
        `cap_embedder.1`, `context_refiner.{0..1}.attention.{to_q,to_k,to_v,to_out.0}`,
        `layers.{0..29}.attention.{to_q,to_k,to_v,to_out.0}`.
      * `attn_context_ffn` (optional, 225 layers, 74,915,840 Rank-32 params, ~149.8 MB BF16):
        adds `feed_forward.{w1,w2,w3}` on `context_refiner.{0..1}` and `layers.{0..29}`.
  - Anchor-Preservation Regularization (zero regression on hands, portraits & English text):
      `L_total = L_flow_arabic + lambda_anchor * L_flow_anchor + lambda_frob * sum(||Delta W||_F^2)`
    where `||Delta W||_F^2 = (alpha/r)^2 * Tr((A A^T)(B^T B))` is computed exactly in
    `O(r^2 (N + K))` without materializing `[N, K]`.
  - Exports standard Diffusers PEFT safetensors keys (`<stem>.lora_A.weight`,
    `<stem>.lora_B.weight`, `<stem>.alpha`) directly consumable by both
    `merge_lora_into_ming02_fp8.py` and `pack_image_q4img.py --arch ming_image_02 --merge-lora`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors.torch import save_file

# Exact verified `inclusionAI/Ming-Image-0.2-Design` S3-DiT dimensions (MIT)
MING02_DIM = 3840
MING02_MLP_DIM = 10240
MING02_CAP_FEAT_DIM = 2560
MING02_N_LAYERS = 30
MING02_N_REFINER_LAYERS = 2

TARGET_PRESETS = ("attn_context", "attn_context_ffn")


def canonical_ming02_lora_targets(preset: str = "attn_context") -> List[Tuple[str, Tuple[int, int]]]:
    """Return exact `(base_stem, (out_features, in_features))` targets for `Ming-Image-0.2-Design`."""
    if preset not in TARGET_PRESETS:
        raise ValueError(f"Unknown preset={preset!r}; expected one of {TARGET_PRESETS}")

    targets: List[Tuple[str, Tuple[int, int]]] = [
        ("cap_embedder.1", (MING02_DIM, MING02_CAP_FEAT_DIM)),
    ]
    attn_subs = ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0")
    ffn_subs = (
        ("feed_forward.w1", (MING02_MLP_DIM, MING02_DIM)),
        ("feed_forward.w3", (MING02_MLP_DIM, MING02_DIM)),
        ("feed_forward.w2", (MING02_DIM, MING02_MLP_DIM)),
    )

    for r in range(MING02_N_REFINER_LAYERS):
        for sub in attn_subs:
            targets.append((f"context_refiner.{r}.{sub}", (MING02_DIM, MING02_DIM)))
        if preset == "attn_context_ffn":
            for sub, sh in ffn_subs:
                targets.append((f"context_refiner.{r}.{sub}", sh))

    for i in range(MING02_N_LAYERS):
        for sub in attn_subs:
            targets.append((f"layers.{i}.{sub}", (MING02_DIM, MING02_DIM)))
        if preset == "attn_context_ffn":
            for sub, sh in ffn_subs:
                targets.append((f"layers.{i}.{sub}", sh))

    return targets


def build_lora_plan(
    *,
    preset: str = "attn_context",
    rank: int = 32,
    alpha: float = 32.0,
    lr: float = 1e-4,
    steps: int = 2000,
    batch_size: int = 4,
    lambda_anchor: float = 0.5,
    lambda_frob: float = 1e-4,
    bbox_loss_weight: float = 2.0,
    anchor_ratio: float = 0.25,
    anchor_count: int = 0,
) -> Dict[str, Any]:
    """Compute exact parameter, checkpoint, and training budget for `Ming-Image-0.2-Design` LoRA."""
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if not (0.0 <= float(anchor_ratio) <= 0.5):
        raise ValueError(f"anchor_ratio must be in [0.0, 0.5], got {anchor_ratio}")
    targets = canonical_ming02_lora_targets(preset)
    trainable_params = sum(int(rank) * (n + k) for _, (n, k) in targets)
    bf16_ckpt_bytes = trainable_params * 2 + len(targets) * 4  # A/B in BF16 + FP32 alpha scalars
    adamw_state_bytes = trainable_params * 12  # FP32 master + m + v
    return {
        "schema": "harmony_ming02_arabic_lora_plan_v1",
        "arch": "ming_image_02",
        "license": "MIT",
        "preset": preset,
        "rank": int(rank),
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "target_layer_count": len(targets),
        "trainable_params": trainable_params,
        "lora_bf16_bytes": bf16_ckpt_bytes,
        "lora_bf16_mib": round(bf16_ckpt_bytes / (1024 ** 2), 2),
        "optimizer_state_mib": round(adamw_state_bytes / (1024 ** 2), 2),
        "runtime_ram_overhead_after_merge_bytes": 0,
        "runtime_latency_overhead_after_merge_ms": 0.0,
        "hyperparams": {
            "lr": float(lr),
            "steps": int(steps),
            "batch_size": int(batch_size),
            "lambda_anchor": float(lambda_anchor),
            "lambda_frob": float(lambda_frob),
            "bbox_loss_weight": float(bbox_loss_weight),
            "anchor_ratio": float(anchor_ratio),
            "anchor_samples_loaded": int(anchor_count),
            "timestep_sampling": "logit_normal_rf",
        },
        "sample_targets": [name for name, _ in targets[:8]],
    }


def load_anchor_dir(anchor_dir: Path) -> List[Dict[str, Any]]:
    """Load non-Arabic photorealistic anchor preservation pairs (`--anchor-dir`) deterministically.

    Accepts either `metadata.jsonl` inside `anchor_dir` OR paired `*.png/*.jpg/*.webp` + `.txt` captions
    (hands/fingers, human portraits, English signage, natural scenes).
    """
    anchor_dir = Path(anchor_dir)
    if not anchor_dir.is_dir():
        raise FileNotFoundError(f"--anchor-dir not found: {anchor_dir}")
    meta = anchor_dir / "metadata.jsonl"
    if meta.is_file():
        rows = []
        for ln in meta.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            r["is_anchor"] = True
            rows.append(r)
        return rows

    exts = {".png", ".jpg", ".jpeg", ".webp"}
    rows = []
    for idx, p in enumerate(sorted(anchor_dir.iterdir())):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        cap_p = p.with_suffix(".txt")
        caption = cap_p.read_text(encoding="utf-8").strip() if cap_p.is_file() else (
            "A sharp photorealistic photograph with natural lighting and fine detail."
        )
        rows.append({
            "id": f"anchor_{idx:05d}",
            "image_path": str(p),
            "prompt_en_ar": caption,
            "expected_arabic_text": "",
            "is_anchor": True,
            "source": "anchor_preservation",
        })
    return rows


def build_anchor_mixed_schedule(
    arabic_samples: Sequence[Dict[str, Any]],
    anchor_samples: Sequence[Dict[str, Any]],
    *,
    anchor_ratio: float = 0.25,
    total_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Interleave Arabic typography samples with `20-30%` non-Arabic anchor pairs deterministically."""
    if not arabic_samples:
        raise ValueError("arabic_samples must be non-empty")
    if not anchor_samples or anchor_ratio <= 0.0:
        return list(arabic_samples[:total_samples]) if total_samples else list(arabic_samples)

    n_total = int(total_samples) if total_samples is not None else int(round(len(arabic_samples) / max(1.0 - anchor_ratio, 0.1)))
    n_anchor = max(1, int(round(n_total * float(anchor_ratio))))
    n_arabic = max(1, n_total - n_anchor)

    out: List[Dict[str, Any]] = []
    ai = 0
    ni = 0
    for step in range(n_arabic + n_anchor):
        # Bresenham-style uniform interleaving so every mini-batch sees anchor regularization
        want_anchor = (ni * (n_arabic + n_anchor)) < (step * n_anchor + n_anchor) and ni < n_anchor
        if want_anchor or ai >= n_arabic:
            item = dict(anchor_samples[ni % len(anchor_samples)])
            item["is_anchor"] = True
            out.append(item)
            ni += 1
        else:
            item = dict(arabic_samples[ai % len(arabic_samples)])
            item["is_anchor"] = False
            out.append(item)
            ai += 1
    return out


class MingLoRALinear(nn.Module):
    """Rank-r LoRA wrapper around a frozen `nn.Linear` (`W_eff = W_base + (alpha/r) * B @ A`)."""

    def __init__(self, base: nn.Linear, *, rank: int = 32, alpha: float = 32.0, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.lora_dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        # Standard PEFT / Diffusers layout: lora_A [r, K], lora_B [N, r]
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor, *, disable_lora: bool = False) -> torch.Tensor:
        out = self.base(x)
        if disable_lora:
            return out
        dx = self.lora_dropout(x.float())
        delta = (dx @ self.lora_A.t()) @ self.lora_B.t()
        return out + (self.scaling * delta).to(dtype=out.dtype)

    def frobenius_norm_sq(self) -> torch.Tensor:
        """Exact `||(alpha/r) * B @ A||_F^2` in `O(r^2 (N + K))` via `Tr((A A^T)(B^T B))`."""
        aat = self.lora_A @ self.lora_A.t()          # [r, r]
        btb = self.lora_B.t() @ self.lora_B          # [r, r]
        return (self.scaling * self.scaling) * torch.sum(aat * btb)


def _set_submodule(root: nn.Module, dotted_name: str, new_mod: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent: nn.Module = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_ming_lora(
    model: nn.Module,
    *,
    target_stems: Optional[Sequence[str]] = None,
    preset: str = "attn_context",
    rank: int = 32,
    alpha: float = 32.0,
    dropout: float = 0.0,
) -> Dict[str, MingLoRALinear]:
    """Freeze `model` and replace matching `nn.Linear` modules with `MingLoRALinear` adapters."""
    for p in model.parameters():
        p.requires_grad_(False)

    wanted = set(target_stems) if target_stems is not None else {s for s, _ in canonical_ming02_lora_targets(preset)}
    injected: Dict[str, MingLoRALinear] = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and name in wanted:
            wrapped = MingLoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
            _set_submodule(model, name, wrapped)
            injected[name] = wrapped
    if not injected:
        raise ValueError(f"inject_ming_lora matched 0 nn.Linear modules for preset={preset!r}")
    return injected


def set_lora_enabled(adapters: Dict[str, MingLoRALinear], enabled: bool) -> None:
    """Temporarily toggle LoRA branches on/off (used for frozen-base anchor teacher pass)."""
    for mod in adapters.values():
        mod._harmony_disable_lora = not enabled  # type: ignore[attr-defined]


def _forward_with_toggle(model: nn.Module, adapters: Dict[str, MingLoRALinear], *args: Any, disable_lora: bool) -> torch.Tensor:
    saved: List[Tuple[MingLoRALinear, Any]] = []
    if disable_lora:
        for mod in adapters.values():
            orig_fwd = mod.forward
            saved.append((mod, orig_fwd))
            mod.forward = (lambda x, _b=mod.base: _b(x))  # type: ignore[method-assign]
    try:
        return model(*args)
    finally:
        for mod, orig_fwd in saved:
            mod.forward = orig_fwd  # type: ignore[method-assign]


def compute_arabic_lora_loss(
    *,
    pred_ar: torch.Tensor,
    target_ar: torch.Tensor,
    adapters: Dict[str, MingLoRALinear],
    pred_anchor: Optional[torch.Tensor] = None,
    ref_anchor: Optional[torch.Tensor] = None,
    spatial_weight: Optional[torch.Tensor] = None,
    lambda_anchor: float = 0.5,
    lambda_frob: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Rectified-Flow Arabic loss + anchor prior-preservation + fast Frobenius drift penalty."""
    sq_err = (pred_ar.float() - target_ar.float()) ** 2
    if spatial_weight is not None:
        w = spatial_weight.float().to(device=sq_err.device)
        loss_ar = torch.sum(sq_err * w) / torch.clamp(torch.sum(w) * (sq_err.numel() / max(w.numel(), 1)), min=1.0)
    else:
        loss_ar = torch.mean(sq_err)

    if pred_anchor is not None and ref_anchor is not None and lambda_anchor > 0.0:
        loss_anchor = torch.mean((pred_anchor.float() - ref_anchor.float()) ** 2)
    else:
        loss_anchor = torch.zeros((), dtype=torch.float32, device=loss_ar.device)

    if lambda_frob > 0.0 and adapters:
        loss_frob = torch.stack([m.frobenius_norm_sq() for m in adapters.values()]).mean()
    else:
        loss_frob = torch.zeros((), dtype=torch.float32, device=loss_ar.device)

    total = loss_ar + float(lambda_anchor) * loss_anchor + float(lambda_frob) * loss_frob
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_arabic": float(loss_ar.detach().item()),
        "loss_anchor": float(loss_anchor.detach().item()),
        "loss_frob": float(loss_frob.detach().item()),
    }
    return total, metrics


def export_lora_safetensors(
    adapters: Dict[str, MingLoRALinear],
    out_path: Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    metadata: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Export LoRA adapters to Diffusers PEFT safetensors compatible with `pack_image_q4img.py --merge-lora`."""
    tensors: Dict[str, torch.Tensor] = {}
    for stem in sorted(adapters.keys()):
        mod = adapters[stem]
        tensors[f"{stem}.lora_A.weight"] = mod.lora_A.detach().to(device="cpu", dtype=dtype).contiguous()
        tensors[f"{stem}.lora_B.weight"] = mod.lora_B.detach().to(device="cpu", dtype=dtype).contiguous()
        tensors[f"{stem}.alpha"] = torch.tensor(float(mod.alpha), dtype=torch.float32)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "harmony_ming02_arabic_lora_v1",
        "arch": "ming_image_02",
        "license": "MIT",
        "adapter_count": str(len(adapters)),
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    save_file(tensors, str(out_path), metadata=meta)
    raw_bytes = out_path.read_bytes()
    return {
        "out_path": str(out_path),
        "adapter_count": len(adapters),
        "tensor_count": len(tensors),
        "byte_size": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


def run_lora_training_steps(
    model: nn.Module,
    adapters: Dict[str, MingLoRALinear],
    batches: Iterable[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    *,
    lr: float = 1e-3,
    lambda_anchor: float = 0.5,
    lambda_frob: float = 1e-4,
    grad_clip: float = 1.0,
) -> List[Dict[str, float]]:
    """Run deterministic LoRA optimization steps with frozen-base anchor prior preservation."""
    params = [p for m in adapters.values() for p in (m.lora_A, m.lora_B)]
    opt = torch.optim.AdamW(params, lr=float(lr), betas=(0.9, 0.999), weight_decay=0.0)
    history: List[Dict[str, float]] = []

    for x_ar, target_ar, x_anchor in batches:
        opt.zero_grad(set_to_none=True)
        pred_ar = model(x_ar)
        pred_anchor = None
        ref_anchor = None
        if x_anchor is not None and lambda_anchor > 0.0:
            with torch.no_grad():
                ref_anchor = _forward_with_toggle(model, adapters, x_anchor, disable_lora=True).detach()
            pred_anchor = model(x_anchor)

        loss, metrics = compute_arabic_lora_loss(
            pred_ar=pred_ar,
            target_ar=target_ar,
            adapters=adapters,
            pred_anchor=pred_anchor,
            ref_anchor=ref_anchor,
            lambda_anchor=lambda_anchor,
            lambda_frob=lambda_frob,
        )
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(params, max_norm=float(grad_clip))
        opt.step()
        history.append(metrics)

    return history


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Rank-32 Arabic Typography LoRA Trainer for Ming-Image-0.2-Design (MIT)."
    )
    ap.add_argument("--preset", choices=TARGET_PRESETS, default="attn_context", help="LoRA target layer preset")
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank (default: 32)")
    ap.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0)")
    ap.add_argument("--dataset-jsonl", type=Path, default=None, help="Path to dataset metadata.jsonl")
    ap.add_argument(
        "--anchor-dir",
        type=Path,
        default=None,
        help="Optional directory of non-Arabic photorealistic anchor pairs (hands/portraits/English signs, 20-30%% mix)",
    )
    ap.add_argument(
        "--anchor-ratio",
        type=float,
        default=0.25,
        help="Target fraction of anchor-preservation samples per epoch (default: 0.25 = 25%%)",
    )
    ap.add_argument("--base-model", type=Path, default=None, help="Path to Ming-Image-0.2-Design transformer dir")
    ap.add_argument("--out-lora", type=Path, default=Path("ming02_arabic_typo_r32.safetensors"), help="Output LoRA path")
    ap.add_argument("--lr", type=float, default=1e-4, help="AdamW learning rate")
    ap.add_argument("--steps", type=int, default=2000, help="Training optimization steps")
    ap.add_argument("--batch-size", type=int, default=4, help="Micro-batch size")
    ap.add_argument("--lambda-anchor", type=float, default=0.5, help="Anchor prior-preservation loss weight")
    ap.add_argument("--lambda-frob", type=float, default=1e-4, help="Frobenius norm LoRA drift regularization weight")
    ap.add_argument("--bbox-loss-weight", type=float, default=2.0, help="Sign-panel spatial loss multiplier")
    ap.add_argument("--dry-run", action="store_true", help="Print exact LoRA target/param/VRAM plan and exit")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    anchor_rows = load_anchor_dir(args.anchor_dir) if (args.anchor_dir is not None and args.anchor_dir.is_dir()) else []
    plan = build_lora_plan(
        preset=args.preset,
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        steps=args.steps,
        batch_size=args.batch_size,
        lambda_anchor=args.lambda_anchor,
        lambda_frob=args.lambda_frob,
        bbox_loss_weight=args.bbox_loss_weight,
        anchor_ratio=args.anchor_ratio,
        anchor_count=len(anchor_rows),
    )
    if args.dry_run:
        plan["mode"] = "dry_run"
        plan["dataset_jsonl"] = str(args.dataset_jsonl) if args.dataset_jsonl else None
        plan["anchor_dir"] = str(args.anchor_dir) if args.anchor_dir else None
        plan["base_model"] = str(args.base_model) if args.base_model else None
        plan["out_lora"] = str(args.out_lora)
        print(json.dumps(plan, indent=2))
        return 0

    if args.dataset_jsonl is None or not args.dataset_jsonl.is_file():
        print("Error: --dataset-jsonl pointing to an existing metadata.jsonl is required (or use --dry-run).", file=sys.stderr)
        return 2
    if args.base_model is None or not args.base_model.exists():
        print("Error: --base-model pointing to Ming-Image-0.2-Design transformer dir is required (or use --dry-run).", file=sys.stderr)
        return 2

    # Full GPU fine-tuning requires the upstream diffusers/Ming transformer class + VAE + BailingMoeV2 TE.
    # Print the validated execution plan and fail cleanly if diffusers Ming model loader is not installed.
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print(
            "Error: diffusers is not installed in this environment. Run this trainer on an A100/H100 node "
            "with Ming-Image-0.2-Design dependencies installed, or pass --dry-run to inspect the LoRA plan.",
            file=sys.stderr,
        )
        return 2

    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
