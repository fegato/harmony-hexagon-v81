#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/test_v6b_dflash2_align.py
=============================================

Comprehensive synthetic-tensor unit test suite for the clean-room `Harmony V6-B`
`DFlash2` Draft Aligner (`dflash2_v6b_align.py`, `train_codistill_v5.py`, and
`soup_dflash2_checkpoints.py`):

  1. D-PACE monotonic weighting, skewed-reverse KL (finite at extreme 1e-12 tails),
     differentiable EAL surrogate, and Top-1 vs hardest-negative pairwise margin loss
     (exact math + verified loss reduction on toy gradient steps).
  2. L2-SP anchoring to base draft weights + ModelEMA shadow updates and zero-leak
     `swap_into()` context restore.
  3. Exact Harmony `W4Q8` per-group STE QAT bit-exact (`0.00e+00`) parity against
     live `tools/pack_dflash2_v5_gsq.py --method w4` (including non-FTZ subnormal
     scale flush), finite STE gradients for weights + `Q8` activations, untouched
     81-key `state_dict()`, and clean `.disable()` restore.
  4. On-policy quantized verifier greedy rollouts across all 5 V6-B domains
     (`code`, `math`, `json`, `arabic`, `general`), verifying 100% greedy match AND
     100.000% bit-exact equivalence between pure 1-token and speculative-verified
     rollouts on a strictly causal mock verifier.
  5. 2-arm checkpoint model souping (uniform + 3-group decoupled weights, error
     guardrails, finite 81-tensor safetensors output, CLI `--help`/`--dry-run`, and
     live `.q4d` `W4Q8` export with `verify_readback=True`).
  6. End-to-end `run_codistill_training` with ALL V6-B upgrades active (`on_policy`,
     `cache_teacher_ram`, `on_policy_cache_pt`, `W4Q8` STE QAT, `skewed` RKL, `EAL`,
     `margin`, `L2-SP`, `EMA`, `save_every=1`), Arm-2 resume + rollout-cache reuse,
     2-arm souping, and `.q4d` `W4Q8` readback verification.
  7. CLI argument parser validation for all V6-B flags and `--v6b-align` preset.

NOTE: Synthetic tensors are used strictly for ABI, math, gradient, and quantization
parity verification — never as real-model acceptance-length claims.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
for _p in (str(THIS_DIR), str(REPO_ROOT / "hw_quant"), str(REPO_ROOT / "hw_quant" / "v5"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_quantize_qwen4_hvx as cq  # noqa: E402
import dflash2_v6b_align as v6a  # noqa: E402
import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_dflash2_v5_gsq as p_gsq  # noqa: E402
import soup_dflash2_checkpoints as soup_cli  # noqa: E402
import train_codistill_v5 as tc  # noqa: E402


def _make_tile32_dflash2_cfg() -> g4.DFlash2Config:
    """Valid Hexagon TILE32 alignment dims (N%32==0, K%512==0, selector_rank%256==0) for live `.q4d` export."""
    return g4.DFlash2Config(
        hidden_size=512,
        intermediate_size=512,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=512,
        sliding_window=64,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_gemma_norm=True,
        mask_token_id=511,
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        num_taps=5,
    )


def _make_tiny_dflash2_cfg(vocab: int = 128, d: int = 64) -> g4.DFlash2Config:
    return g4.DFlash2Config(
        hidden_size=d,
        intermediate_size=d * 2,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=vocab,
        sliding_window=32,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        use_gemma_norm=True,
        mask_token_id=vocab - 1,
        block_size=8,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=8,
    )


class _CausalQuantizedMockLayer(nn.Module):
    """Strictly causal layer with prefix dependence so off-by-1 rollout bugs fail loudly."""

    def __init__(self, d: int, is_qsa: bool) -> None:
        super().__init__()
        self.is_qsa = is_qsa
        if is_qsa:
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
        else:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(d, d, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(d, d, bias=False)
            self.linear_attn.out_proj = nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strict causal prefix running mean: token t depends on tokens 0..t ONLY!
        B, S, D = x.shape
        denom = torch.arange(1, S + 1, device=x.device, dtype=x.dtype).view(1, S, 1)
        ctx = torch.cumsum(x, dim=1) / denom
        if self.is_qsa:
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(ctx)
            v = self.self_attn.v_proj(ctx)
            out = self.self_attn.o_proj(torch.tanh(0.25 * (q + k)) * v)
        else:
            qkv = self.linear_attn.in_proj_qkv(ctx)
            z = torch.sigmoid(self.linear_attn.in_proj_z(x))
            out = self.linear_attn.out_proj(qkv * z)
        h = x + 0.25 * out
        return h + 0.15 * self.mlp(h)


class _CausalMockTeacherNet(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 64, n_layers: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_CausalQuantizedMockLayer(d, is_qsa=(i % 4 == 3)) for i in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.embed.weight.mul_(0.25)
            self.lm_head.weight.mul_(0.25)

    def run_with_taps(self, ids: torch.Tensor, tap_store: Dict[int, List[torch.Tensor]]) -> torch.Tensor:
        h = self.embed(ids)
        for lid, layer in enumerate(self.layers):
            if lid in tap_store:
                tap_store[lid].append(h.detach())
            h = layer(h)
        return h


def _build_mock_swift_bank(net: _CausalMockTeacherNet, seed: int = 99) -> tc.SwiftOverlayBank:
    g = torch.Generator().manual_seed(seed)
    weights: Dict[Tuple[int, str, str], torch.Tensor] = {}
    for lid, layer in enumerate(net.layers):
        if layer.is_qsa:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                w = getattr(layer.self_attn, attr).weight.detach().cpu()
                weights[(lid, "self_attn", attr)] = (w + torch.randn(w.shape, generator=g) * 0.1).float().contiguous()
        else:
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                w = getattr(layer.linear_attn, attr).weight.detach().cpu()
                weights[(lid, "linear_attn", attr)] = (w + torch.randn(w.shape, generator=g) * 0.1).float().contiguous()
    return tc.SwiftOverlayBank(weights, source_desc="mock-causal-swift", activation="a8")


class TestHarmonyV6BDFlash2Align(unittest.TestCase):
    def test_01_dpace_skewed_rkl_eal_and_margin_losses(self) -> None:
        # 1. D-PACE strict monotonicity and exact decay ratio
        w = tc.compute_dpace_weights(4, gamma=2.5)
        self.assertAlmostEqual(float(w.sum().item()), 1.0, places=6)
        for i in range(3):
            self.assertGreater(float(w[i].item()), float(w[i + 1].item()))
            self.assertAlmostEqual(float((w[i + 1] / w[i]).item()), math.exp(-1.0 / 2.5), places=6)

        # 2. Skewed-reverse KL: zero at exact match, non-negative, finite grads at extreme 1e-12 tail!
        torch.manual_seed(7)
        t_lgs = torch.linspace(12.0, -30.0, 16).unsqueeze(0).repeat(4, 1)  # p_T down to < 1e-12!
        log_p_t = F.log_softmax(t_lgs, dim=-1)
        kl_zero = v6a.compute_skewed_reverse_kl_slot(log_p_t, log_p_t, skew_alpha=0.10, temp=1.0)
        self.assertLess(float(kl_zero.abs().max().item()), 1e-6)

        z_s = torch.randn(4, 128, requires_grad=True)
        t_ids = torch.stack([torch.randperm(128)[:16] for _ in range(4)], dim=0)
        tgt_gr = t_ids[:, 0].clone()
        loss_comp, m_comp = tc.compute_adaflash_hybrid_loss(
            z_s, tgt_gr, t_ids, t_lgs, w,
            ce_weight=0.35, kl_weight=0.65, rkl_weight=0.25,
            rkl_mode="skewed", skew_alpha=0.10,
            eal_weight=0.15, eal_temp=1.0,
            margin_weight=0.10, margin_delta=1.0,
        )
        self.assertTrue(bool(torch.isfinite(loss_comp).item()))
        self.assertGreaterEqual(m_comp["loss_rkl"], 0.0)
        self.assertGreater(m_comp["loss_eal"], 0.0)
        self.assertGreater(m_comp["loss_margin"], 0.0)
        loss_comp.backward()
        self.assertIsNotNone(z_s.grad)
        self.assertTrue(bool(torch.isfinite(z_s.grad).all().item()))
        self.assertGreater(float(z_s.grad.abs().max().item()), 0.0)

        # 3. Exact EAL surrogate closed-form check + verified decrease on toy gradient step
        torch.manual_seed(11)
        z_eal = nn.Parameter(torch.randn(3, 64))
        y_eal = torch.tensor([5, 17, 42], dtype=torch.long)
        l_eal_0, eal_tok_0 = v6a.compute_eal_surrogate_loss(z_eal, y_eal, eal_temp=1.0)
        probs = F.softmax(z_eal.detach().float(), dim=-1)
        p0, p1, p2 = float(probs[0, 5]), float(probs[1, 17]), float(probs[2, 42])
        expected_eal = p0 + p0 * p1 + p0 * p1 * p2
        self.assertAlmostEqual(eal_tok_0, expected_eal, places=5)
        self.assertAlmostEqual(float(l_eal_0.item()), 1.0 - expected_eal / 3.0, places=5)

        opt_e = torch.optim.SGD([z_eal], lr=2.0)
        for _ in range(5):
            opt_e.zero_grad()
            l_cur, _ = v6a.compute_eal_surrogate_loss(z_eal, y_eal, eal_temp=1.0)
            l_cur.backward()
            opt_e.step()
        l_eal_1, eal_tok_1 = v6a.compute_eal_surrogate_loss(z_eal, y_eal, eal_temp=1.0)
        self.assertLess(float(l_eal_1.item()), float(l_eal_0.item()))
        self.assertGreater(eal_tok_1, eal_tok_0)

        # 4. Top-1 vs hardest-negative margin loss decreases & expands gap on toy gradient step
        torch.manual_seed(13)
        z_mgn = nn.Parameter(torch.randn(3, 64))
        w3 = tc.compute_dpace_weights(3, gamma=2.5)
        l_mgn_0, gap_0 = v6a.compute_top1_margin_loss(z_mgn, y_eal, w3, margin_delta=1.5)
        opt_m = torch.optim.SGD([z_mgn], lr=0.5)
        for _ in range(10):
            opt_m.zero_grad()
            lm, _ = v6a.compute_top1_margin_loss(z_mgn, y_eal, w3, margin_delta=1.5)
            lm.backward()
            opt_m.step()
        l_mgn_1, gap_1 = v6a.compute_top1_margin_loss(z_mgn, y_eal, w3, margin_delta=1.5)
        self.assertLess(float(l_mgn_1.item()), float(l_mgn_0.item()))
        self.assertGreater(gap_1, gap_0)

    def test_02_l2sp_anchoring_and_model_ema(self) -> None:
        torch.manual_seed(21)
        lin = nn.Linear(64, 64, bias=False)
        init_sd = {k: v.detach().cpu().clone() for k, v in lin.state_dict().items()}

        # L2-SP is exact 0 at init
        p0 = v6a.compute_l2sp_penalty(lin, init_sd, l2sp_weight=1e-2)
        self.assertAlmostEqual(float(p0.item()), 0.0, places=8)

        # Perturb weights -> L2-SP > 0 and pulls back toward init_sd
        with torch.no_grad():
            lin.weight.add_(0.5)
        dist_before = float((lin.weight.detach() - init_sd["weight"]).pow(2).mean().item())
        p1 = v6a.compute_l2sp_penalty(lin, init_sd, l2sp_weight=1.0)
        self.assertAlmostEqual(float(p1.item()), 0.5 * dist_before, places=6)
        p1.backward()
        with torch.no_grad():
            lin.weight.sub_(lin.weight.grad, alpha=100.0)
        dist_after = float((lin.weight.detach() - init_sd["weight"]).pow(2).mean().item())
        self.assertLess(dist_after, dist_before)

        # ModelEMA exact update math + zero-leak swap_into restore (normal & exception)
        ema = v6a.ModelEMA(lin, decay=0.95, store_on_cpu=True)
        w_start = lin.weight.detach().clone()
        with torch.no_grad():
            lin.weight.add_(1.0)
        w_live = lin.weight.detach().clone()
        d_eff = ema.update(lin)
        expected_ema = d_eff * w_start + (1.0 - d_eff) * w_live
        self.assertLess(float((ema.shadow["weight"] - expected_ema).abs().max().item()), 1e-6)

        with ema.swap_into(lin):
            self.assertLess(float((lin.weight.detach() - expected_ema).abs().max().item()), 1e-6)
        self.assertEqual(float((lin.weight.detach() - w_live).abs().max().item()), 0.0)

        with self.assertRaises(RuntimeError):
            with ema.swap_into(lin):
                raise RuntimeError("forced exit")
        self.assertEqual(float((lin.weight.detach() - w_live).abs().max().item()), 0.0)

    def test_03_w4q8_ste_qat_exact_q4d_parity(self) -> None:
        torch.manual_seed(31)
        # 1. Bit-exact 0.00e+00 parity vs live tools/pack_dflash2_v5_gsq.py --method w4!
        w = torch.randn(32, 128, dtype=torch.float32) * 0.08
        # Deliberately inject ultra-tiny row that triggers FP16 subnormal flushing (< 2^-14 at exp_bias=+7)
        w[3, :64] = 1e-8
        w[7, 64:] = 0.0

        w_rot = cq.apply_fwht(w, 64, apply_sign=True)
        dq_qat, q_qat, s_u16_qat = v6a.quantize_dequant_w4_g64_exact_no_grad(w_rot)

        # Reference path mirrored verbatim from live `tools/pack_dflash2_v5_gsq.py:739-752`
        q_np_raw, s_u16_raw, _ = cq.quantize_rtn(w_rot, "W4", scale_shifted=True)
        d_true_t = (
            torch.from_numpy(s_u16_raw.view(np.float16).astype(np.float32))
            * math.ldexp(1.0, -cq.CANONICAL_EXP_BIAS)
        )
        q_t = torch.from_numpy(q_np_raw).reshape(32, 128 // 64, 64)
        q_ref_clean, s_u16_ref, d_q_ref = p_gsq.scales_f32_to_nonftz_u16(
            d_true_t, q_t, is_signed_q8=False, exp_bias=cq.CANONICAL_EXP_BIAS
        )
        dq_ref = (
            (2.0 * torch.from_numpy(q_ref_clean.astype(np.float32)).reshape(32, -1, 64) - 15.0)
            * d_q_ref
        ).reshape(32, 128).numpy()

        sa_raw = cq.audit_fp16_scales(s_u16_raw, label="raw", fail_closed=False, exp_bias=cq.CANONICAL_EXP_BIAS)
        sa_ref = cq.audit_fp16_scales(s_u16_ref, label="ref", fail_closed=True, exp_bias=cq.CANONICAL_EXP_BIAS)
        self.assertGreater(sa_raw["subnormal"], 0, "Test row must exercise non-FTZ subnormal flushing")
        self.assertEqual(sa_ref["subnormal"], 0)
        self.assertEqual(float(np.abs(dq_qat.cpu().numpy() - dq_ref).max()), 0.0)
        self.assertTrue(np.array_equal(s_u16_qat.cpu().numpy(), s_u16_ref))
        self.assertTrue(np.array_equal(q_qat.cpu().numpy().reshape(32, 128), q_ref_clean.reshape(32, 128)))

        # 2. Verify QAT STE gradients on weights + Q8 activations + Q8_G64 codebook STE
        w_p = nn.Parameter(w.clone())
        x_p = torch.randn(4, 128, requires_grad=True)
        x_rot_q8 = v6a.qat_a8_per_token_ste(cq.apply_fwht(x_p, 64, apply_sign=True))
        w_rot_w4 = v6a.qat_w4_g64_fwht_ste(w_p, use_fwht_signs=True)
        y = F.linear(x_rot_q8, w_rot_w4)
        y.pow(2).mean().backward()
        self.assertIsNotNone(w_p.grad)
        self.assertIsNotNone(x_p.grad)
        self.assertTrue(bool(torch.isfinite(w_p.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(x_p.grad).all().item()))
        self.assertGreater(float(w_p.grad.abs().max().item()), 0.0)
        self.assertGreater(float(x_p.grad.abs().max().item()), 0.0)

        cb_p = nn.Parameter(torch.randn(16, 64) * 0.05)
        cb_q = v6a.qat_q8_g64_ste(cb_p)
        cb_q.pow(2).sum().backward()
        self.assertIsNotNone(cb_p.grad)
        self.assertTrue(bool(torch.isfinite(cb_p.grad).all().item()))

        # 3. W4Q8QATSession non-invasive patching on full 5-layer TILE32 DFlash2DraftNet (exact 46 W4 linears!)
        d_cfg = _make_tile32_dflash2_cfg()
        drafter = g4.DFlash2DraftNet(d_cfg)
        keys_before = sorted(drafter.state_dict().keys())
        taps = torch.randn(12, 5 * 512)
        blk_embs = torch.randn(8, 512)
        with torch.no_grad():
            out_fp32_before = drafter.forward_block_from_kv(drafter.precompute_ctx_kv(taps), 10, blk_embs, ndraft=3)

        qat = v6a.W4Q8QATSession(drafter, use_fwht_signs=True, quantize_activations=True)
        patched = qat.enable()
        self.assertEqual(len(patched), 46)
        self.assertEqual(sorted(drafter.state_dict().keys()), keys_before)
        self.assertEqual(len(drafter.export_hf_state_dict()), 81)

        kvs_q = drafter.precompute_ctx_kv(taps)
        out_qat = tc.forward_block_from_kv_train(drafter, kvs_q, 10, blk_embs, ndraft=3)
        self.assertGreater(float((out_qat.detach() - out_fp32_before).abs().max().item()), 1e-5)
        out_qat.pow(2).mean().backward()
        bb_grads = [p.grad for n, p in drafter.named_parameters() if n.endswith("self_attn.q_proj.weight")]
        self.assertEqual(len(bb_grads), 5)
        for g_t in bb_grads:
            self.assertIsNotNone(g_t)
            self.assertTrue(bool(torch.isfinite(g_t).all().item()))
            self.assertGreater(float(g_t.abs().max().item()), 0.0)

        qat.disable()
        with torch.no_grad():
            out_fp32_after = drafter.forward_block_from_kv(drafter.precompute_ctx_kv(taps), 10, blk_embs, ndraft=3)
        self.assertEqual(float((out_fp32_after - out_fp32_before).abs().max().item()), 0.0)

    def test_04_onpolicy_verifier_greedy_rollouts_5domains(self) -> None:
        # Verify 5-domain V6-B bucketing including Arabic & JSON
        self.assertEqual(v6a.classify_domain_v6b("arabic_saudi_msa", 0), "arabic")
        self.assertEqual(v6a.classify_domain_v6b("العربية", 1), "arabic")
        self.assertEqual(v6a.classify_domain_v6b("json_schema_tool_call", 2), "json")
        self.assertEqual(v6a.classify_domain_v6b("python_swe_bench", 3), "code")
        self.assertEqual(v6a.classify_domain_v6b("gsm8k_algebra", 4), "math")
        self.assertEqual(v6a.classify_domain_v6b("general_instruct", 5), "general")

        torch.manual_seed(41)
        vocab, d = 128, 64
        net = _CausalMockTeacherNet(vocab=vocab, d=d, n_layers=8)
        swift_bank = _build_mock_swift_bank(net, seed=42)
        teacher = tc.ModuleOnlineCoResidentTeacher(
            net,
            embed_weight=net.embed.weight,
            lm_head_weight=net.lm_head.weight,
            layers_attr=list(net.layers),
            forward_fn=net.run_with_taps,
            swift_bank=swift_bank,
            tap_layers=(2, 3, 4, 5, 6),
            hidden_dim=d,
            device=torch.device("cpu"),
        )

        # Count verifier sweeps to prove speculative verification reduces sweeps while staying 100% bit-exact!
        orig_gen = teacher.generate_batch
        sweep_counter = {"n": 0}

        def _counting_gen(*args, **kwargs):
            sweep_counter["n"] += 1
            return orig_gen(*args, **kwargs)

        teacher.generate_batch = _counting_gen  # type: ignore[method-assign]

        prompt_ids = torch.randint(0, vocab - 1, (5, 10), dtype=torch.long)
        domains = ["code", "math", "json", "arabic", "general"]
        modes = ["base", "swift", "base", "swift", "base"]

        # 1. Pure 1-token autoregressive greedy rollout
        sweep_counter["n"] = 0
        b_auto = v6a.generate_onpolicy_greedy_rollouts(
            teacher, prompt_ids, domains, modes, gen_tokens=6, top_k=16, micro_bs=2,
        )
        sweeps_auto = sweep_counter["n"]
        self.assertEqual(sweeps_auto, 7)  # 6 gen passes + 1 final pass
        self.assertEqual(tuple(b_auto.input_ids.shape), (5, 16))
        self.assertEqual(tuple(b_auto.taps.shape), (5, 16, 5 * d))
        self.assertEqual(tuple(b_auto.target_top_ids.shape), (5, 16, 16))

        # Every generated token at index t >= 10 must equal verifier greedy prediction from index t - 1!
        for t in range(10, 16):
            self.assertTrue(
                torch.equal(b_auto.input_ids[:, t], b_auto.target_greedy[:, t - 1]),
                f"On-policy mismatch at generated position {t}",
            )

        # 2. Speculative-verified rollout with oracle-like proposer (must be 100.000% BIT-EXACT & fewer sweeps!)
        def _oracle_propose(cur_ids: torch.Tensor, _taps: torch.Tensor, k_prop: int) -> torch.Tensor:
            l_cur = int(cur_ids.shape[1])
            return b_auto.input_ids[:, l_cur : l_cur + k_prop].clone()

        sweep_counter["n"] = 0
        b_spec_oracle = v6a.generate_onpolicy_greedy_rollouts(
            teacher, prompt_ids, domains, modes, gen_tokens=6, top_k=16, micro_bs=2,
            spec_propose_fn=_oracle_propose, spec_k=3,
        )
        sweeps_oracle = sweep_counter["n"]
        self.assertLess(sweeps_oracle, sweeps_auto)
        self.assertTrue(torch.equal(b_spec_oracle.input_ids, b_auto.input_ids))
        self.assertTrue(torch.equal(b_spec_oracle.target_greedy, b_auto.target_greedy))
        self.assertLess(float((b_spec_oracle.taps.float() - b_auto.taps.float()).abs().max().item()), 1e-6)

        # 3. Speculative-verified rollout with live DFlash2 drafter proposer (even if low match rate -> STILL 100% BIT-EXACT!)
        drafter = g4.DFlash2DraftNet(_make_tiny_dflash2_cfg(vocab=vocab, d=d))
        prop_fn = v6a.build_drafter_spec_propose_fn(
            drafter,
            lambda toks: teacher.embed_tokens(toks, torch.device("cpu"), torch.float32),
            teacher.lm_head_weight(torch.device("cpu"), torch.float32),
        )
        b_spec_draft = v6a.generate_onpolicy_greedy_rollouts(
            teacher, prompt_ids, domains, modes, gen_tokens=6, top_k=16, micro_bs=2,
            spec_propose_fn=prop_fn, spec_k=3,
        )
        self.assertTrue(torch.equal(b_spec_draft.input_ids, b_auto.input_ids))
        self.assertTrue(torch.equal(b_spec_draft.target_greedy, b_auto.target_greedy))

    def test_05_two_arm_checkpoint_souping_and_q4d_export(self) -> None:
        torch.manual_seed(51)
        tmp = Path(tempfile.mkdtemp(prefix="v6b_soup_test_"))
        try:
            d_cfg = _make_tile32_dflash2_cfg()
            m1 = g4.DFlash2DraftNet(d_cfg)
            m2 = g4.DFlash2DraftNet(d_cfg)
            with torch.no_grad():
                for p1 in m1.parameters():
                    if p1.ndim >= 2:
                        p1.normal_(0.0, 0.03)
                    else:
                        p1.fill_(1.0)
                for p1, p2 in zip(m1.parameters(), m2.parameters()):
                    p2.copy_(p1 + 0.02)

            arm1_dir = tmp / "arm1"
            arm2_dir = tmp / "arm2"
            tc.save_hf_drafter_checkpoint(m1, arm1_dir, dtype=torch.float32)
            tc.save_hf_drafter_checkpoint(m2, arm2_dir, dtype=torch.float32)

            # 1. Uniform 0.5 / 0.5 soup + live W4Q8 .q4d export with readback verification!
            out_uni = tmp / "soup_uniform"
            q4d_path = tmp / "dflash2_v6b_soup_w4q8.q4d"
            rep = v6a.soup_dflash2_checkpoints(
                [arm1_dir, arm2_dir],
                out_uni,
                weights=[0.5, 0.5],
                out_dtype=torch.float32,
                export_q4d_path=q4d_path,
                use_fwht_signs=True,
                verify_readback=True,
                device=torch.device("cpu"),
            )
            self.assertEqual(rep["tensor_count"], 81)
            self.assertTrue(rep["all_finite"])
            self.assertTrue(q4d_path.is_file())
            rb = rep["q4d_export"]["readback"]
            self.assertEqual(rb["status"], "PASS")
            self.assertEqual(rb["tensors_verified"], 81)
            self.assertEqual(rb["max_dequant_abs_err"], 0.0)
            self.assertTrue(rb["header_scale_audit_clean"])

            from safetensors.torch import load_file  # noqa: WPS433
            sd_uni = load_file(str(out_uni / "model.safetensors"), device="cpu")
            sd1 = load_file(str(arm1_dir / "model.safetensors"), device="cpu")
            sd2 = load_file(str(arm2_dir / "model.safetensors"), device="cpu")
            for k in sd1:
                expected = 0.5 * sd1[k].float() + 0.5 * sd2[k].float()
                self.assertLess(float((sd_uni[k].float() - expected).abs().max().item()), 1e-6)

            # 2. 3-group decoupled soup weights (`attn_mlp`, `fc`, `selector`)
            sd_grp, rep_grp = v6a.soup_dflash2_state_dicts(
                [sd1, sd2],
                weights=[0.5, 0.5],
                group_weights={"attn_mlp": [0.75, 0.25], "fc": [0.25, 0.75], "selector": [0.0, 1.0]},
                out_dtype=torch.float32,
            )
            self.assertEqual(rep_grp["tensor_count"], 81)
            fc_k = "fc.weight"
            exp_fc = 0.25 * sd1[fc_k].float() + 0.75 * sd2[fc_k].float()
            self.assertLess(float((sd_grp[fc_k] - exp_fc).abs().max().item()), 1e-6)

            # 3. Error guards: non-finite & shape mismatch cleanly rejected
            bad_sd = dict(sd2)
            bad_sd[fc_k] = sd2[fc_k].clone()
            bad_sd[fc_k][0, 0] = float("nan")
            with self.assertRaises(ValueError):
                v6a.soup_dflash2_state_dicts([sd1, bad_sd])

            bad_shape = dict(sd2)
            bad_shape[fc_k] = torch.zeros((4, 4))
            with self.assertRaises(ValueError):
                v6a.soup_dflash2_state_dicts([sd1, bad_shape])

            # 4. Standalone CLI `--help` and `--dry-run`
            r_help = subprocess.run(
                [sys.executable, str(THIS_DIR / "soup_dflash2_checkpoints.py"), "--help"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_help.returncode, 0, r_help.stderr)
            self.assertEqual(soup_cli.main(["--dry-run", "--arms", str(arm1_dir), str(arm2_dir)]), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_06_end_to_end_v6b_align_training_resume_and_cache(self) -> None:
        torch.manual_seed(61)
        tmp = Path(tempfile.mkdtemp(prefix="v6b_e2e_test_"))
        try:
            vocab, d = 128, 64
            net = _CausalMockTeacherNet(vocab=vocab, d=d, n_layers=8)
            swift_bank = _build_mock_swift_bank(net, seed=62)

            def _make_teacher() -> tc.ModuleOnlineCoResidentTeacher:
                return tc.ModuleOnlineCoResidentTeacher(
                    net,
                    embed_weight=net.embed.weight,
                    lm_head_weight=net.lm_head.weight,
                    layers_attr=list(net.layers),
                    forward_fn=net.run_with_taps,
                    swift_bank=swift_bank,
                    tap_layers=(2, 3, 4, 5, 6),
                    hidden_dim=d,
                    device=torch.device("cpu"),
                )

            d_cfg = _make_tiny_dflash2_cfg(vocab=vocab, d=d)
            base_drafter = g4.DFlash2DraftNet(d_cfg)
            anchor_sd = {k: v.detach().cpu().clone() for k, v in base_drafter.state_dict().items()}

            train_ids = torch.randint(0, vocab - 1, (5, 20), dtype=torch.long)
            val_ids = torch.randint(0, vocab - 1, (2, 20), dtype=torch.long)
            tr_doms = ["code", "math", "json", "arabic", "general"]
            va_doms = ["code", "arabic"]
            rollout_cache = tmp / "onpolicy_rollouts.pt"

            # Arm 1: ALL V6-B clean-room alignment features enabled!
            tcfg1 = tc.CodistillConfig(
                steps=2,
                grad_accum=2,
                seqs_per_sweep=4,
                swift_ratio=0.50,
                seq_len=20,
                teacher_micro_bs=2,
                teacher_top_k=16,
                ndraft_train=3,
                anchors_per_seq=3,
                anchor_stride=4,
                val_anchors_per_seq=3,
                val_anchor_stride=4,
                amp_dtype="fp32",
                bf16=False,
                grad_checkpoint=True,
                eval_every=1,
                save_every=1,
                seed=1001,
                wise_alpha_bb=(0.0, 1.0),
                wise_alpha_fc=(0.0, 1.0),
                wise_alpha_sel=(1.0,),
                cache_teacher_ram=True,
                rkl_mode="skewed",
                skew_alpha=0.10,
                eal_weight=0.15,
                eal_temp=1.0,
                margin_weight=0.10,
                margin_delta=1.0,
                l2sp_weight=1e-3,
                ema_decay=0.99,
                w4q8_qat=True,
                qat_act_q8=True,
                qat_fwht_signs=True,
                on_policy_rollout=True,
                on_policy_gen_tokens=4,
                on_policy_cache_pt=str(rollout_cache),
            )
            arm1_out = tmp / "arm1_run"
            sum1, _, _, _ = tc.run_codistill_training(
                model=base_drafter,
                teacher=_make_teacher(),
                train_ids=train_ids,
                train_domains=tr_doms,
                val_ids=val_ids,
                val_domains=va_doms,
                tcfg=tcfg1,
                out_dir=arm1_out,
                anchor_state_cpu=anchor_sd,
                quiet=True,
            )
            self.assertEqual(sum1["w4q8_qat_patched_modules"], len(g4.backbone_linear_module_names(base_drafter)))
            self.assertEqual(sum1["ema_updates"], 2)
            self.assertTrue(sum1["on_policy_rollout"])
            self.assertTrue(rollout_cache.is_file())
            self.assertTrue((arm1_out / "ckpt_step_0001" / "model.safetensors").is_file())
            self.assertTrue((arm1_out / "best_wise_ft_hf" / "model.safetensors").is_file())
            for rec in sum1["train_history"]:
                for k in ("loss", "loss_ce", "loss_fkl", "loss_rkl", "loss_eal", "loss_margin", "loss_l2sp"):
                    self.assertTrue(math.isfinite(float(rec[k])), f"Non-finite {k}: {rec}")
                self.assertGreater(float(rec["loss_eal"]), 0.0)
                self.assertGreater(float(rec["loss_margin"]), 0.0)
                self.assertGreater(float(rec["ema_decay_eff"]), 0.0)

            # Arm 2: Resume from Arm 1 step-1 checkpoint + reuse cached on-policy rollout trajectories!
            from safetensors.torch import load_file  # noqa: WPS433
            arm2_drafter = g4.DFlash2DraftNet(d_cfg)
            arm2_drafter.load_hf_state_dict(load_file(str(arm1_out / "ckpt_step_0001" / "model.safetensors"), device="cpu"))
            tcfg2 = tc.CodistillConfig(**{**tcfg1.__dict__, "seed": 2002, "lr_bb": 2.0e-5, "save_every": 0})
            arm2_out = tmp / "arm2_run"
            sum2, _, _, _ = tc.run_codistill_training(
                model=arm2_drafter,
                teacher=_make_teacher(),
                train_ids=train_ids,
                train_domains=tr_doms,
                val_ids=val_ids,
                val_domains=va_doms,
                tcfg=tcfg2,
                out_dir=arm2_out,
                anchor_state_cpu=anchor_sd,
                quiet=True,
            )
            self.assertEqual(sum2["ema_updates"], 2)
            self.assertTrue((arm2_out / "best_wise_ft_hf" / "model.safetensors").is_file())

            # Soup Arm 1 + Arm 2 checkpoints (preserving exact 81 tensors & finite weights)
            soup_rep = v6a.soup_dflash2_checkpoints(
                [arm1_out / "best_wise_ft_hf", arm2_out / "best_wise_ft_hf"],
                tmp / "souped_hf",
                weights=[0.5, 0.5],
                device=torch.device("cpu"),
            )
            self.assertEqual(soup_rep["tensor_count"], 81)
            self.assertTrue(soup_rep["all_finite"])
            self.assertTrue((tmp / "souped_hf" / "model.safetensors").is_file())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_07_cli_flags_and_v6b_preset_parsing(self) -> None:
        parser = tc.build_parser()
        args = parser.parse_args([
            "--v6b-align",
            "--rkl-mode", "skewed",
            "--skew-alpha", "0.12",
            "--eal-weight", "0.20",
            "--eal-temp", "0.9",
            "--margin-weight", "0.15",
            "--margin-delta", "1.2",
            "--l2sp-weight", "0.002",
            "--ema-decay", "0.992",
            "--w4q8-qat",
            "--on-policy-rollout",
            "--on-policy-gen-tokens", "24",
            "--on-policy-cache-pt", "rollouts.pt",
            "--domain-scheme", "v6b",
            "--compile",
            "--resume-from", "ckpt_step_0100",
            "--cache-teacher-ram",
        ])
        self.assertTrue(args.v6b_align)
        self.assertEqual(args.rkl_mode, "skewed")
        self.assertAlmostEqual(args.skew_alpha, 0.12)
        self.assertAlmostEqual(args.eal_weight, 0.20)
        self.assertAlmostEqual(args.margin_weight, 0.15)
        self.assertAlmostEqual(args.l2sp_weight, 0.002)
        self.assertAlmostEqual(args.ema_decay, 0.992)
        self.assertTrue(args.w4q8_qat)
        self.assertTrue(args.on_policy_rollout)
        self.assertEqual(args.on_policy_gen_tokens, 24)
        self.assertEqual(args.domain_scheme, "v6b")
        self.assertTrue(args.use_compile)
        self.assertEqual(args.resume_from, "ckpt_step_0100")

        r_help = subprocess.run(
            [sys.executable, str(THIS_DIR / "train_codistill_v5.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stderr)
        self.assertIn("--v6b-align", r_help.stdout)
        self.assertIn("--w4q8-qat", r_help.stdout)
        self.assertIn("--on-policy-rollout", r_help.stdout)

    def test_08_cuda_bf16_w4q8_qat_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")
        dev = torch.device("cuda:0")
        amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.manual_seed(81)

        # 1. Exact CPU vs CUDA bit-exact parity of W4_G64 non-FTZ quant/dequant (exercises int16 bitmask on CUDA!)
        w_cpu = torch.randn(32, 128, dtype=torch.float32) * 0.08
        w_cpu[3, :64] = 1e-8
        w_rot_cpu = cq.apply_fwht(w_cpu, 64, apply_sign=True)
        dq_c, q_c, s_c = v6a.quantize_dequant_w4_g64_exact_no_grad(w_rot_cpu)
        dq_g, q_g, s_g = v6a.quantize_dequant_w4_g64_exact_no_grad(w_rot_cpu.to(dev))
        self.assertLess(float((dq_c - dq_g.cpu()).abs().max().item()), 1e-7)
        self.assertTrue(torch.equal(s_c, s_g.cpu()))
        self.assertTrue(torch.equal(q_c, q_g.cpu()))

        # 2. Full 5-layer TILE32 DFlash2DraftNet BF16 autocast + W4Q8 STE QAT + gradient checkpointing on CUDA!
        cfg = _make_tile32_dflash2_cfg()
        m = g4.DFlash2DraftNet(cfg).to(device=dev, dtype=amp_dt)
        with v6a.W4Q8QATSession(m, use_fwht_signs=True, quantize_activations=True) as qat:
            self.assertEqual(len(qat.patched_modules), 46)
            taps = torch.randn(16, 5 * 512, device=dev, dtype=amp_dt)
            embs = torch.randn(8, 512, device=dev, dtype=amp_dt)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dt, enabled=True):
                kvs = m.precompute_ctx_kv(taps)
                out = tc.forward_block_from_kv_train(m, kvs, 12, embs, ndraft=3, grad_checkpoint=True)
            loss = out.float().pow(2).mean()
            self.assertTrue(bool(torch.isfinite(loss).item()))
            loss.backward()
            q_grads = [p.grad for n, p in m.named_parameters() if n.endswith("self_attn.q_proj.weight")]
            self.assertEqual(len(q_grads), 5)
            for g_t in q_grads:
                self.assertIsNotNone(g_t)
                self.assertTrue(bool(torch.isfinite(g_t).all().item()))
                self.assertGreater(float(g_t.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
