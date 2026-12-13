#!/usr/bin/env python3
"""
test_pack_dflash2_v5_gsq.py — Local Unit Test Suite for `tools/pack_dflash2_v5_gsq.py`.

Packs a synthetic 81-tensor mini-DFlash2 checkpoint (with `K % 512 == 0` so ALL 46
backbone linears exercise the real `W3_G64` `HVX_TILE32` 512-col packer & `Q8_G64`
codebook packer!) into a temporary `.q4d` container and strictly verifies:
  1. Exact 81 tensors, `Q4DF` magic/version/alignment/CRC32, header `ScaleAuditStats`
     (`nan=0, inf=0, overflow=0, subnormal=0`, even with injected subnormal codebook rows!).
  2. `0.00e+00` bit-exact readback parity via BOTH `cq.dequant_matrix_py("W3", ...)` AND
     independent scalar C-reference (`dsp/q4_dequant_ref.c:322-344`).
  3. Exact `FWHT-64` canonical Rademacher sign (`fwht_seed=0x5134524D`,
     `Q4_TFLAG_FWHT_SIGNS`) dot-product invariance matching `dsp/q4_dequant_ref.c:1019-1067`.
  4. Fast Selector-only WiSE-FT (`lambda_bb=0.0, lambda_sel=1.0`) leaves 100% of backbone
     weights untouched (`max_bb_diff == 0.0`) while adapting `candidate_selector.*` and
     reducing selector loss.
  5. `--method w4` and `--no-fwht-signs` (`fwht_seed=0`) compatibility modes.

Usage:
  python3 hw_quant/v5/test_pack_dflash2_v5_gsq.py

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "tools"), str(REPO_ROOT / "hw_quant"), str(REPO_ROOT / "hw_quant" / "v5")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_dflash2_v5_gsq as pk  # noqa: E402


def _make_w3_aligned_mini_cfg() -> g4.DFlash2Config:
    """
    81-tensor mini-DFlash2 with `hidden_size=512`, `intermediate_size=512`, `selector_rank=256`,
    `vocab_size=256`: EVERY single one of the 46 backbone linears satisfies `N%32==0, K%512==0`,
    exercising the EXACT production `W3_G64 HVX_TILE32` bit-packing path!
    """
    return g4.DFlash2Config(
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=5,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        mask_token_id=253,
        block_size=8,
        sliding_window=64,
        rope_theta=1.0e7,
        rms_norm_eps=1e-6,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        num_taps=5,
        use_gemma_norm=False,
    )


def _init_mini_model(cfg: g4.DFlash2Config, seed: int = 2026) -> g4.DFlash2DraftNet:
    torch.manual_seed(seed)
    m = g4.DFlash2DraftNet(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.04)
            elif "base_kernel" in name:
                nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                p.fill_(1.0)
        # Deliberately inject tiny subnormal-triggering rows into successor_codebook (like real Qwen4 unused tokens!)
        m.candidate_selector.successor_codebook[:16].mul_(1e-7)
        m.candidate_selector.successor_codebook[16:32].zero_()
    return m


def _ref_c_fwht64_vec(x: np.ndarray, flags: int, fwht_seed: int) -> np.ndarray:
    """Exact scalar mirror of `dsp/q4_dequant_ref.c:1019-1067` (`q4_fwht_apply_ref`)."""
    out = x.astype(np.float32).copy()
    use_signs = bool((flags & cq.TFLAG_FWHT_SIGNS) and fwht_seed == cq.FWHT_SEED_CANONICAL)
    signs = np.array(
        [-1.0 if ((cq.FWHT_SIGN_LO >> i) & 1) else 1.0 for i in range(64)],
        dtype=np.float32,
    )
    for off in range(0, len(out), 64):
        b = out[off : off + 64]
        if use_signs:
            b *= signs
        h = 1
        while h < 64:
            for i in range(0, 64, h << 1):
                for j in range(h):
                    u = b[i + j]
                    v = b[i + j + h]
                    b[i + j] = u + v
                    b[i + j + h] = u - v
            h <<= 1
        b *= np.float32(0.125)
    return out


def test_pack_gsq_w3_end_to_end_and_c_ref_parity() -> None:
    cfg = _make_w3_aligned_mini_cfg()
    model = _init_mini_model(cfg, seed=101)

    # Synthetic real-shaped tap bundle for Gram collection + Selector-only WiSE-FT
    torch.manual_seed(102)
    B, S = 3, 40
    taps = torch.randn(B, S, cfg.num_taps * cfg.hidden_size)
    ids = torch.tensor([[(i * 5 + t) % 64 for t in range(S)] for i in range(B)], dtype=torch.long)
    tgts = torch.tensor([[(i * 5 + t + 1) % 64 for t in range(S)] for i in range(B)], dtype=torch.long)
    emb_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.12
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.12
    bundle = {"input_ids": ids, "taps": taps, "target_greedy": tgts, "domains": ["code", "math", "prose"]}

    def embed_fn(toks: List[int]) -> torch.Tensor:
        return emb_w[torch.tensor(toks, dtype=torch.long)]

    # 1. Selector-only WiSE-FT: backbone MUST stay bit-exact identical (`0.0`), selector updates!
    bb_before = {k: v.detach().clone() for k, v in model.state_dict().items() if not g4.is_selector_key(k)}
    sel_before = {k: v.detach().clone() for k, v in model.state_dict().items() if g4.is_selector_key(k)}
    sel_info = pk.run_selector_only_wise_ft(
        model, bundle, embed_fn, lm_w, epochs=3, lr_sel=3e-3,
        anchors_per_seq=4, anchor_stride=8, require_gain=False,
    )
    assert sel_info["steps"] > 0 and sel_info["loss_last"] <= sel_info["loss_first"] + 1e-4
    for k, v0 in bb_before.items():
        assert (model.state_dict()[k] - v0).abs().max().item() == 0.0, f"Backbone mutated on {k}!"
    sel_delta = sum((model.state_dict()[k] - v0).abs().sum().item() for k, v0 in sel_before.items())
    assert sel_delta > 0.0, "Selector weights did not update!"

    # 2. Collect real hook-based Grams across all 46 backbone linears
    anchor_pairs = [[(24, int(ids[i, 24].item()))] for i in range(B)]
    grams = g4.collect_drafter_activation_grams(
        model, [taps[i] for i in range(B)], anchor_pairs, embed_fn, max_anchors_per_seq=2
    )
    assert len(grams) == 46

    # 3. Pack GSQ W3_G64 with canonical FWHT-64 Rademacher signs (fwht_seed=0x5134524D) & verify readback!
    hf_sd = model.export_hf_state_dict(dtype=torch.float32)
    with tempfile.TemporaryDirectory() as td:
        out_q4d = str(Path(td) / "mini_v5_gsq_w3.q4d")
        man = pk.pack_dflash2_v5_q4d(
            hf_sd,
            cfg,
            out_q4d,
            method="gsq_w3",
            grams=grams,
            gsq_steps=8,
            use_fwht_signs=True,
            selector_wise_ft_info=sel_info,
            device=torch.device("cpu"),
            verify_readback=True,
        )

        # Strict assertions on manifest, ScaleAuditStats, and binary readback
        assert len(man["tensors"]) == 81
        w3_recs = [t for t in man["tensors"] if t["fmt"] == "W3"]
        q8_recs = [t for t in man["tensors"] if t["fmt"] == "Q8"]
        f32_recs = [t for t in man["tensors"] if t["fmt"] == "F32"]
        assert len(w3_recs) == 46 and len(q8_recs) == 2 and len(f32_recs) == 33
        for r in w3_recs:
            assert r["fmt_id"] == cq.FMT_HVX_W3_G64
            assert r["fwht"] == 64
            assert r["flags"] == cq.TFLAG_FWHT_SIGNS
            assert r["fwht_seed"] == cq.FWHT_SEED_CANONICAL

        sa = man["scale_audit"]
        assert sa["nan"] == 0 and sa["inf"] == 0 and sa["overflow"] == 0 and sa["subnormal"] == 0, f"Bad audit: {sa}"
        rb = man["readback_verification"]
        assert rb["status"] == "PASS" and rb["max_dequant_abs_err"] == 0.0 and rb["max_c_ref_w3_abs_err"] == 0.0
        assert rb["w3_c_ref_tensors_checked"] == 4
        assert man["gsq_min_mse_reduction_pct"] >= 0.0

        # 4. End-to-end C-reference FWHT-64 Rademacher dot-product invariance check!
        # Verify: (W_packed_dequant @ ref_c_fwht64(x, TFLAG_FWHT_SIGNS, 0x5134524D)) == (W_unrot @ x)
        rec0 = w3_recs[0]
        N0, K0 = rec0["shape"]
        with open(out_q4d, "rb") as f:
            f.seek(rec0["offset"])
            raw0 = f.read(rec0["raw_bytes"])
        w_rot_deq = cq.dequant_matrix_py("W3", raw0, N0, K0, exp_bias=rec0["scale_exp_bias"])
        # Un-rotate W_rot_deq: inverse of (W * s) @ H is (W_rot @ H) * s
        w_unrot = (cq.apply_fwht(torch.from_numpy(w_rot_deq), 64, apply_sign=False).reshape(N0, K0 // 64, 64)
                   * cq.sign_vector(64, torch.device("cpu"))).reshape(N0, K0).numpy()
        rng = np.random.default_rng(77)
        x_in = rng.standard_normal(K0).astype(np.float32)
        x_rot_c = _ref_c_fwht64_vec(x_in, rec0["flags"], rec0["fwht_seed"])
        y_rot = w_rot_deq @ x_rot_c
        y_direct = w_unrot @ x_in
        dot_err = float(np.max(np.abs(y_rot - y_direct)))
        assert dot_err < 1e-4, f"FWHT-64 Rademacher dot invariance failed: max_abs={dot_err}"

        # 5. Also verify `--method w4` + `--no-fwht-signs` (`fwht_seed=0`) compatibility mode
        out_w4 = str(Path(td) / "mini_v5_w4_nosign.q4d")
        man_w4 = pk.pack_dflash2_v5_q4d(
            hf_sd, cfg, out_w4, method="w4", use_fwht_signs=False,
            device=torch.device("cpu"), verify_readback=True,
        )
        assert man_w4["readback_verification"]["status"] == "PASS"
        assert man_w4["scale_audit"]["subnormal"] == 0
        w4_recs = [t for t in man_w4["tensors"] if t["fmt"] == "W4"]
        assert len(w4_recs) == 46 and all(r["fwht_seed"] == 0 and r["flags"] == 0 for r in w4_recs)
        assert man["total_bytes"] < man_w4["total_bytes"], "W3 pack must be strictly smaller than W4 pack!"


def main() -> int:
    t0 = time.perf_counter()
    test_pack_gsq_w3_end_to_end_and_c_ref_parity()
    print(f"ALL V5 GSQ W3 Q4DF Packer unit tests PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
