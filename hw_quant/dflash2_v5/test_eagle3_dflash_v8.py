#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/test_eagle3_dflash_v8.py
============================================

Comprehensive offline CPU unit test suite for Harmony V8
`EAGLE-3 x DFlash2` 5-Tap `{2, 11, 20, 29, 37}` `B=16` Wide / Cascaded `K=8+8`
Bilingual Co-Distillation + `DSpark` Confidence Head + `W4Q8` STE-QAT +
`--revive-dead-codebooks` + `.q4d` v8 Manifest Export.

NOTE (Rule 0 / Rule 1): Synthetic tensors verify exact tensor geometry,
gradient flow, W4Q8 STE-QAT bit-exactness, codebook revival hygiene, and
`.q4d` v8 container/manifest round-trip integrity — never real-model AL claims.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
for _p in (str(THIS_DIR), str(REPO_ROOT / "hw_quant"), str(REPO_ROOT / "hw_quant" / "v5"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eagle3_dflash_v8 as e3v8  # noqa: E402
import train_codistill_v5 as tc  # noqa: E402


def _make_mini_cfg(*, block_size: int = 16) -> e3v8.Eagle3DFlashV8Config:
    return e3v8.Eagle3DFlashV8Config(
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        mask_token_id=255,
        block_size=block_size,
        cascade_stage1_draft=7,
        cascade_stage2_draft=8,
        sliding_window=64,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        conf_head_hidden=64,
    )


def _init_realistic_mini_net(cfg: e3v8.Eagle3DFlashV8Config, seed: int = 20261225) -> e3v8.Eagle3DFlashV8Net:
    torch.manual_seed(seed)
    net = e3v8.Eagle3DFlashV8Net(cfg)
    with torch.no_grad():
        net.candidate_selector.predecessor_codebook.normal_(0.0, 0.04)
        net.candidate_selector.successor_codebook.normal_(0.0, 0.04)
    return net


class TestEagle3DFlashV8(unittest.TestCase):
    """Unit tests for V8 EAGLE-3 x DFlash2 5-Tap B=16 drafter and .q4d v8 export."""

    def test_01_config_taps_and_validation(self) -> None:
        cfg = e3v8.Eagle3DFlashV8Config()
        self.assertEqual(cfg.target_layer_ids, (2, 11, 20, 29, 37))
        self.assertEqual(cfg.num_taps, 5)
        self.assertEqual(cfg.block_size, 16)
        self.assertEqual(cfg.n_draft_tokens, 15)
        self.assertEqual(cfg.cascade_stage1_draft + cfg.cascade_stage2_draft, 15)

        with self.assertRaises(ValueError):
            e3v8.Eagle3DFlashV8Config(target_layer_ids=(2, 11, 20, 29))  # wrong tap count
        with self.assertRaises(ValueError):
            e3v8.Eagle3DFlashV8Config(target_layer_ids=(2, 20, 11, 29, 37))  # unsorted
        with self.assertRaises(ValueError):
            e3v8.Eagle3DFlashV8Config(block_size=1)

    def test_02_five_tap_fusion_shape_parity_scale_invariance_and_grads(self) -> None:
        cfg = _make_mini_cfg()
        torch.manual_seed(7)
        fusion = e3v8.Eagle3FiveTapFusion(cfg)

        # Simulate realistic norm mismatch between shallow (L2) and deep (L37) taps
        taps_5d = torch.randn(12, 5, cfg.hidden_size)
        taps_5d[:, 0, :] *= 0.05   # early L2 small magnitude
        taps_5d[:, 4, :] *= 25.0   # deep L37 large magnitude
        taps_flat = taps_5d.reshape(12, 5 * cfg.hidden_size)

        h1, w1 = fusion(taps_5d)
        h2, w2 = fusion(taps_flat)
        self.assertEqual(tuple(h1.shape), (12, cfg.hidden_size))
        self.assertEqual(tuple(w1.shape), (12, 5))
        self.assertTrue(torch.allclose(h1, h2, atol=1e-6))
        self.assertTrue(torch.allclose(w1, w2, atol=1e-6))
        # Neutral init => tap gates start at exactly 1.0
        self.assertTrue(torch.allclose(w1, torch.ones_like(w1), atol=1e-6))
        # Output RMS should stay well-conditioned near 1.0 despite 500x tap scale spread
        out_rms = float(h1.pow(2).mean(dim=-1).sqrt().mean().item())
        self.assertGreater(out_rms, 0.5)
        self.assertLess(out_rms, 1.5)

        # Verify full gradient flow into all 5 fusion parameters
        loss = h1.pow(2).mean() + 0.1 * (w1 - 0.8).pow(2).mean()
        loss.backward()
        for nm, p in fusion.named_parameters():
            self.assertIsNotNone(p.grad, f"Missing gradient on fusion.{nm}")
            self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad on fusion.{nm}")
            self.assertGreater(float(p.grad.abs().sum().item()), 0.0, f"Zero grad on fusion.{nm}")

    def test_03_wide_b16_and_cascaded_k8_plus_8_forward_and_grads(self) -> None:
        cfg = _make_mini_cfg(block_size=16)
        net = _init_realistic_mini_net(cfg, seed=101)
        ctx_taps = torch.randn(24, 5, cfg.hidden_size)
        blk_embs = torch.randn(16, cfg.hidden_size)

        # Mode A: Wide B=16 forward -> exact [15, D] + [15] confidence probs
        kvs, tap_w = net.precompute_ctx_kv(ctx_taps)
        self.assertEqual(len(kvs), cfg.num_hidden_layers)
        self.assertEqual(tuple(tap_w.shape), (24, 5))
        fn_w, cl_w, cp_w = net.forward_wide_b16(kvs, 20, blk_embs)
        self.assertEqual(tuple(fn_w.shape), (15, cfg.hidden_size))
        self.assertEqual(tuple(cl_w.shape), (15,))
        self.assertTrue(bool(((cp_w > 0.0) & (cp_w < 1.0)).all().item()))

        # Mode B1: Cascaded K=8+8 gated OFF when Stage-1 confidence is low
        with torch.no_grad():
            net.conf_head.cal_bias.fill_(-4.0)  # sigmoid(~-4) << tau_hi=0.85
        kvs_c, _ = net.precompute_ctx_kv(ctx_taps)
        s1_embs = blk_embs[:8]
        s2_masks = blk_embs[8:16]
        out_low = net.forward_cascaded_k8_plus_8(kvs_c, 20, s1_embs, s2_masks, force_stage2=False)
        self.assertFalse(out_low.stage2_triggered)
        self.assertIsNone(out_low.fn_stage2)
        self.assertEqual(tuple(out_low.fn_all.shape), (7, cfg.hidden_size))
        self.assertLessEqual(out_low.recommended_k, 8)

        # Mode B2: Cascaded K=8+8 gated ON when Stage-1 confidence is high -> exact 15 drafts (K=16!)
        with torch.no_grad():
            net.conf_head.cal_bias.fill_(4.0)  # sigmoid(~+4) ~= 0.982 -> prod(7) ~= 0.88 > 0.85
        kvs_hi, _ = net.precompute_ctx_kv(ctx_taps)
        out_hi = net.forward_cascaded_k8_plus_8(kvs_hi, 20, s1_embs, s2_masks, force_stage2=False)
        self.assertTrue(out_hi.stage2_triggered)
        self.assertIsNotNone(out_hi.fn_stage2)
        self.assertEqual(tuple(out_hi.fn_stage1.shape), (7, cfg.hidden_size))
        self.assertEqual(tuple(out_hi.fn_stage2.shape), (8, cfg.hidden_size))
        self.assertEqual(tuple(out_hi.fn_all.shape), (15, cfg.hidden_size))
        self.assertEqual(tuple(out_hi.conf_probs.shape), (15,))
        self.assertEqual(out_hi.recommended_k, 16)

        # End-to-end backward pass through BOTH stages + 5-tap fusion + DSpark confidence head
        loss = out_hi.fn_all.pow(2).mean() + out_hi.conf_logits.pow(2).mean()
        loss.backward()
        self.assertGreater(float(net.fusion.fc.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(net.fusion.gate_proj.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(net.conf_head.proj_in.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(net.layers[0].self_attn.q_proj.weight.grad.abs().sum().item()), 0.0)

        # CandidateSelector Markov walk over 15 draft positions
        lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.05
        logits = F.linear(out_hi.fn_all.detach(), lm_w)
        draft_ids = net.select_draft_tokens(out_hi.fn_all.detach(), logits, anchor_tok=42)
        self.assertEqual(len(draft_ids), 15)
        self.assertTrue(all(0 <= tid < cfg.vocab_size for tid in draft_ids))

        # Causal non-leakage check (S=40, anchor_pos=20): perturbing ONLY strictly future
        # ctx_taps[20:, :, :] must produce 0.000000e+00 change in Wide, Stage-1, AND Stage-2!
        with torch.no_grad():
            ctx_a = torch.randn(40, 5, cfg.hidden_size)
            ctx_b = ctx_a.clone()
            ctx_b[20:] += 10.0 * torch.randn_like(ctx_b[20:])
            kvs_a, _ = net.precompute_ctx_kv(ctx_a)
            kvs_b, _ = net.precompute_ctx_kv(ctx_b)
            fn_wa, _, _ = net.forward_wide_b16(kvs_a, 20, blk_embs)
            fn_wb, _, _ = net.forward_wide_b16(kvs_b, 20, blk_embs)
            out_ca = net.forward_cascaded_k8_plus_8(kvs_a, 20, s1_embs, s2_masks, force_stage2=True)
            out_cb = net.forward_cascaded_k8_plus_8(kvs_b, 20, s1_embs, s2_masks, force_stage2=True)
            self.assertEqual(float((fn_wa - fn_wb).abs().max().item()), 0.0)
            self.assertEqual(float((out_ca.fn_stage1 - out_cb.fn_stage1).abs().max().item()), 0.0)
            self.assertIsNotNone(out_ca.fn_stage2)
            self.assertIsNotNone(out_cb.fn_stage2)
            self.assertEqual(float((out_ca.fn_stage2 - out_cb.fn_stage2).abs().max().item()), 0.0)

    def test_04_bilingual_eal_wtv_dspark_loss_and_convergence(self) -> None:
        cfg = _make_mini_cfg(block_size=16)
        net = _init_realistic_mini_net(cfg, seed=202)
        torch.manual_seed(203)
        lm_head_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.08
        ctx_taps = torch.randn(20, 5, cfg.hidden_size)
        blk_embs = torch.randn(16, cfg.hidden_size)
        target_toks = torch.randint(0, cfg.vocab_size, (15,))
        target_top_ids = torch.stack(
            [torch.cat([target_toks[i : i + 1], torch.randint(0, cfg.vocab_size, (7,))]) for i in range(15)],
            dim=0,
        )
        target_top_logits = torch.tensor([[6.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0, -0.5]] * 15, dtype=torch.float32)

        # Arabic span scaling vs English span scaling (exact 1.5x ratio)
        kvs, _ = net.precompute_ctx_kv(ctx_taps)
        fn, cl, _ = net.forward_wide_b16(kvs, 16, blk_embs)
        logits = F.linear(fn, lm_head_w)
        loss_en, st_en = e3v8.compute_v8_bilingual_loss(
            logits, cl, target_toks, target_top_ids, target_top_logits, is_arabic=False, arabic_weight=1.5
        )
        loss_ar, st_ar = e3v8.compute_v8_bilingual_loss(
            logits, cl, target_toks, target_top_ids, target_top_logits, is_arabic=True, arabic_weight=1.5
        )
        self.assertAlmostEqual(st_ar["total"] / st_en["total"], 1.5, places=4)

        # Verify AdamW optimization monotonically improves EAL, WTV, and total loss
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        initial_total = st_ar["total"]
        initial_eal = st_ar["eal"]
        initial_wtv = st_ar["wtv"]
        last_stats = st_ar
        for _step in range(18):
            opt.zero_grad(set_to_none=True)
            kvs_s, _ = net.precompute_ctx_kv(ctx_taps)
            fn_s, cl_s, _ = net.forward_wide_b16(kvs_s, 16, blk_embs)
            logits_s = F.linear(fn_s, lm_head_w)
            loss_s, last_stats = e3v8.compute_v8_bilingual_loss(
                logits_s, cl_s, target_toks, target_top_ids, target_top_logits, is_arabic=True
            )
            loss_s.backward()
            opt.step()

        self.assertLess(last_stats["total"], initial_total * 0.55)
        self.assertLess(last_stats["eal"], initial_eal)
        self.assertLess(last_stats["wtv"], initial_wtv)
        self.assertGreater(last_stats["eal_tokens"], st_ar["eal_tokens"])

    def test_05_dspark_bigmomo_dynamic_ragged_k_scheduling(self) -> None:
        # 16 GB RAM-resident high-confidence Code/JSON/Arabic span -> hits K=16 HMX cliff!
        high_conf = [0.985] * 15
        res_16gb = e3v8.schedule_dspark_bigmomo_k(
            high_conf, min_k=1, max_k=16, tau_lo=0.45, tau_hi=0.85, ram_hit_rate=1.0, enable_cascade=True
        )
        self.assertEqual(res_16gb["chosen_k"], 16)
        self.assertTrue(res_16gb["hmx_cliff_hit"])
        self.assertTrue(res_16gb["stage2_enabled"])

        # Medium-confidence span -> dynamic ragged K in (2..8), does not waste Stage-2
        mid_conf = [0.92, 0.88, 0.84, 0.72, 0.50, 0.35, 0.30] + [0.25] * 8
        res_mid = e3v8.schedule_dspark_bigmomo_k(
            mid_conf, min_k=1, max_k=16, tau_lo=0.45, tau_hi=0.85, ram_hit_rate=1.0, enable_cascade=True
        )
        self.assertGreaterEqual(res_mid["chosen_k"], 3)
        self.assertLessEqual(res_mid["chosen_k"], 8)
        self.assertFalse(res_mid["stage2_enabled"])

        # 8 GB UFS cold-miss spike (ram_hit_rate=0.25, slow UFS 3.1 1.8 GB/s) -> BigMoMo prunes K!
        mod_conf = [0.85] * 15
        res_16gb_mod = e3v8.schedule_dspark_bigmomo_k(
            mod_conf, min_k=1, max_k=16, tau_lo=0.40, tau_hi=0.30, ram_hit_rate=1.0, ufs_bw_gbps=3.551
        )
        res_8gb_spike = e3v8.schedule_dspark_bigmomo_k(
            mod_conf, min_k=1, max_k=16, tau_lo=0.40, tau_hi=0.30, ram_hit_rate=0.25, ufs_bw_gbps=1.80
        )
        self.assertLess(res_8gb_spike["chosen_k"], res_16gb_mod["chosen_k"])

        # Fail-closed Stage-2 gate when min_k > 8: must honor gate (K<=8, stage2=False) & est_tok_per_s > 0
        res_gated_mink = e3v8.schedule_dspark_bigmomo_k(
            [0.5] * 15, min_k=10, max_k=16, tau_lo=0.45, tau_hi=0.85, ram_hit_rate=1.0, enable_cascade=True
        )
        self.assertEqual(res_gated_mink["chosen_k"], 8)
        self.assertFalse(res_gated_mink["stage2_enabled"])
        self.assertGreater(res_gated_mink["est_tok_per_s"], 0.0)

        res_nocasc_mink = e3v8.schedule_dspark_bigmomo_k(
            high_conf, min_k=10, max_k=16, tau_lo=0.45, tau_hi=0.85, ram_hit_rate=1.0, enable_cascade=False
        )
        self.assertEqual(res_nocasc_mink["chosen_k"], 8)
        self.assertFalse(res_nocasc_mink["stage2_enabled"])
        self.assertGreater(res_nocasc_mink["est_tok_per_s"], 0.0)

        # Short conf_probs list with min_k > len(conf_probs)+1 must clamp safely (no IndexError)
        res_short = e3v8.schedule_dspark_bigmomo_k([0.9, 0.9, 0.9], min_k=10, max_k=16)
        self.assertEqual(res_short["chosen_k"], 4)
        self.assertGreater(res_short["est_tok_per_s"], 0.0)

    def test_06_w4q8_ste_qat_and_dead_codebook_revival(self) -> None:
        cfg = _make_mini_cfg(block_size=16)
        net = _init_realistic_mini_net(cfg, seed=303)
        keys_before = sorted(net.state_dict().keys())

        # Inject dead zero-scale & subnormal Arabic rows [0..23] in successor_codebook;
        # keep healthy English/Code rows [24..255] strictly untouched!
        with torch.no_grad():
            net.candidate_selector.successor_codebook[:16].zero_()
            net.candidate_selector.successor_codebook[16:24].fill_(1e-9)  # FP16 subnormal dead!
            healthy_ref = net.candidate_selector.successor_codebook[24:].clone()

        embed_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.05
        rev = e3v8.revive_v8_dead_codebooks(
            net, embed_weight=embed_w, arabic_token_ids=list(range(24)), init_mode="embed_pca", seed=304
        )
        self.assertEqual(rev["init_mode_used"], "embed_pca")
        self.assertEqual(rev["codebooks"]["successor_codebook"]["before"]["dead_rows_any"], 24)
        self.assertEqual(rev["codebooks"]["successor_codebook"]["after"]["dead_groups"], 0)
        # 0.0 mutation on healthy English/Code rows!
        max_healthy_diff = float((net.candidate_selector.successor_codebook[24:] - healthy_ref).abs().max().item())
        self.assertEqual(max_healthy_diff, 0.0)

        # W4Q8 STE-QAT patches fusion.fc, fusion.gate_proj + all backbone linears & flows exact grads
        ctx_taps = torch.randn(20, 5, cfg.hidden_size)
        blk_embs = torch.randn(16, cfg.hidden_size)
        with e3v8.V8W4Q8QATSession(net, use_fwht_signs=True, quantize_activations=True) as qat:
            self.assertIn("fusion.fc", qat.patched_modules)
            self.assertIn("fusion.gate_proj", qat.patched_modules)
            self.assertGreaterEqual(len(qat.patched_modules), 16)
            self.assertEqual(sorted(net.state_dict().keys()), keys_before)

            kvs, _ = net.precompute_ctx_kv(ctx_taps)
            fn, cl, _ = net.forward_wide_b16(kvs, 16, blk_embs)
            loss = fn.pow(2).mean() + cl.pow(2).mean()
            loss.backward()

            for mod_name in ("fusion.fc", "fusion.gate_proj", "layers.0.self_attn.q_proj", "layers.0.mlp.down_proj"):
                p = dict(net.named_parameters())[f"{mod_name}.weight"]
                self.assertIsNotNone(p.grad, f"Missing STE grad on {mod_name}")
                self.assertTrue(bool(torch.isfinite(p.grad).all().item()))
                self.assertGreater(float(p.grad.abs().sum().item()), 0.0)

        self.assertEqual(len(qat.patched_modules), 0)

    def test_07_q4d_v8_export_readback_and_fail_closed_tamper(self) -> None:
        cfg = _make_mini_cfg(block_size=16)
        net = _init_realistic_mini_net(cfg, seed=404)
        rev = e3v8.revive_v8_dead_codebooks(net, init_mode="isotropic", seed=405)

        td = Path(tempfile.mkdtemp(prefix="test_eagle3_v8_q4d_"))
        try:
            for cb_qt in ("q8_g64", "w4_g64"):
                q4d_p = td / f"eagle3_v8_{cb_qt}.q4d"
                man = e3v8.export_q4d_v8_bundle(
                    net, q4d_p, codebook_qtype=cb_qt, revive_report=rev, verify_readback=True
                )
                self.assertEqual(man["schema"], e3v8.V8_Q4D_MANIFEST_SCHEMA)
                self.assertEqual(man["q4d_v8_abi_revision"], 8)
                self.assertEqual(man["tap_layers_0based"], [2, 11, 20, 29, 37])
                self.assertEqual(man["block_size"], 16)
                self.assertEqual(man["n_draft_tokens"], 15)
                self.assertEqual(man["readback_verification"]["status"], "PASS")
                self.assertEqual(man["readback_verification"]["tap_layers_verified"], [2, 11, 20, 29, 37])
                sa = man["quantization"]["scale_audit"]
                self.assertEqual((sa["nan"], sa["inf"], sa["overflow"], sa["subnormal"]), (0, 0, 0, 0))
                # Verify 100% unique (tensor_id, layer_id) pairs across all exported tensors (0 TID collisions!)
                tid_lid_pairs = [(t["tensor_id"], t["layer_id"]) for t in man["tensors"]]
                self.assertEqual(len(tid_lid_pairs), len(set(tid_lid_pairs)))
                by_name = {t["name"]: t for t in man["tensors"]}
                self.assertEqual(by_name["candidate_selector.predecessor_codebook"]["tensor_id"], 119)
                self.assertEqual(by_name["candidate_selector.successor_codebook"]["tensor_id"], 120)
                self.assertEqual(by_name["layers.0.mlp_conv.base_kernel"]["tensor_id"], 116)
                self.assertEqual(by_name["layers.0.mlp_conv.kernel_projection.weight"]["tensor_id"], 117)
                self.assertEqual(by_name["mode_embed"]["tensor_id"], e3v8.Q4_TID_DF_V8_MODE_EMBD)
                self.assertEqual(by_name["mode_embed"]["tensor_id"], 132)
                self.assertEqual(by_name["mode_embed"]["shape"], [3, cfg.hidden_size])
                self.assertEqual(man["mfd_tree"]["num_modes"], 3)
                self.assertEqual(man["mfd_tree"]["branch_depth"], 5)
                self.assertEqual(man["mfd_tree"]["mode_embed_tid"], 132)

                # Ensure w4_g64 codebook pack is strictly smaller than q8_g64
                if cb_qt == "w4_g64":
                    self.assertLess(
                        (td / "eagle3_v8_w4_g64.q4d").stat().st_size,
                        (td / "eagle3_v8_q8_g64.q4d").stat().st_size,
                    )

            # Fail-closed tamper check: flipping 1 payload byte must fail verification
            q4d_t = td / "eagle3_v8_q8_g64.q4d"
            man_t = Path(str(q4d_t) + ".v8_manifest.json")
            raw = bytearray(q4d_t.read_bytes())
            raw[-64] ^= 0xFF
            q4d_t.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                e3v8.verify_q4d_v8_bundle(q4d_t, man_t)
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_08_mfd_3mode_1x3x5_tree_isolation_wta_loss_and_specialization(self) -> None:
        # 1. Verify full-scale default mode_embed size is exact 12 KiB in FP16 ([3, 2048])
        full_cfg = e3v8.Eagle3DFlashV8Config()
        self.assertEqual(full_cfg.mfd_num_modes, 3)
        self.assertEqual(full_cfg.mfd_branch_depth, 5)
        self.assertEqual(full_cfg.mfd_num_modes * full_cfg.hidden_size * 2, 12288)
        self.assertEqual(e3v8.Q4_TID_DF_V8_MODE_EMBD, 132)

        cfg = _make_mini_cfg(block_size=16)
        net = _init_realistic_mini_net(cfg, seed=505)
        self.assertEqual(tuple(net.mode_embed.shape), (3, cfg.hidden_size))

        # 2. Verify 1+3x5=16 tree layout & branch-isolated attention mask structure
        layout = e3v8.build_mfd_tree_layout(3, 5)
        self.assertEqual(layout["block_size"], 16)
        self.assertEqual(layout["parent"], [-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14])
        self.assertEqual(layout["depth_offsets"], [0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5])
        mask = e3v8.build_mfd_branch_isolated_attn_mask(ctx_len=12, n_modes=3, branch_depth=5)
        self.assertEqual(tuple(mask.shape), (1, 1, 16, 28))
        # Anchor attends to ctx + self only (no draft slots!)
        self.assertTrue(bool(mask[0, 0, 0, :13].all().item()))
        self.assertFalse(bool(mask[0, 0, 0, 13:].any().item()))
        # Branch 0 (slots 1..5) never attends to Branch 1 (6..10) or Branch 2 (11..15)
        self.assertFalse(bool(mask[0, 0, 1:6, 12 + 6 : 12 + 16].any().item()))
        self.assertFalse(bool(mask[0, 0, 6:11, 12 + 1 : 12 + 6].any().item()))
        self.assertFalse(bool(mask[0, 0, 6:11, 12 + 11 : 12 + 16].any().item()))
        self.assertFalse(bool(mask[0, 0, 11:16, 12 + 1 : 12 + 11].any().item()))

        # 3. Strict 0.000000e+00 cross-branch & future-KV non-leakage across all layers!
        torch.manual_seed(506)
        ctx_taps = torch.randn(40, 5, cfg.hidden_size)
        anchor_emb = torch.randn(cfg.hidden_size)
        mask_embs = torch.randn(3, 5, cfg.hidden_size)

        with torch.no_grad():
            kvs_base, _ = net.precompute_ctx_kv(ctx_taps)
            out_base = net.forward_mfd_tree_b16(kvs_base, 20, anchor_emb, mask_embs)
            self.assertEqual(tuple(out_base.fn_branches.shape), (3, 5, cfg.hidden_size))
            self.assertEqual(tuple(out_base.conf_probs.shape), (3, 5))

            # (a) Perturbing strictly future target context ctx_taps[20:] -> 0.000000e+00 diff!
            ctx_fut = ctx_taps.clone()
            ctx_fut[20:] += 100.0 * torch.randn_like(ctx_fut[20:])
            kvs_fut, _ = net.precompute_ctx_kv(ctx_fut)
            out_fut = net.forward_mfd_tree_b16(kvs_fut, 20, anchor_emb, mask_embs)
            self.assertEqual(float((out_base.fn_branches - out_fut.fn_branches).abs().max().item()), 0.0)

            # (b) Perturbing EVERY sibling branch m' -> 0.000000e+00 diff on all m != m'!
            for pert_m in range(3):
                m_pert = mask_embs.clone()
                m_pert[pert_m] += 50.0 * torch.randn_like(m_pert[pert_m])
                out_p = net.forward_mfd_tree_b16(kvs_base, 20, anchor_emb, m_pert)
                for chk_m in range(3):
                    diff = float((out_base.fn_branches[chk_m] - out_p.fn_branches[chk_m]).abs().max().item())
                    if chk_m == pert_m:
                        self.assertGreater(diff, 0.0)
                    else:
                        self.assertEqual(diff, 0.0, f"Cross-branch leak from mode {pert_m} -> {chk_m}")

            # (c) Boundary anchor_pos=0 (empty past context) & anchor_pos > S (short ctx_kvs)
            out_pos0 = net.forward_mfd_tree_b16(kvs_base, 0, anchor_emb, mask_embs)
            self.assertEqual(tuple(out_pos0.fn_branches.shape), (3, 5, cfg.hidden_size))
            self.assertTrue(bool(torch.isfinite(out_pos0.fn_branches).all().item()))
            out_short = net.forward_mfd_tree_b16(kvs_base, 50, anchor_emb, mask_embs)
            self.assertEqual(tuple(out_short.fn_branches.shape), (3, 5, cfg.hidden_size))
            self.assertTrue(bool(torch.isfinite(out_short.fn_branches).all().item()))

        # 4. Winner-Takes-All Mixture-Tree EAL+WTV loss convergence & gradient flow into mode_embed
        lm_head_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.08
        target_toks = torch.randint(0, cfg.vocab_size, (5,))
        target_top_ids = torch.stack(
            [torch.cat([target_toks[i : i + 1], torch.randint(0, cfg.vocab_size, (7,))]) for i in range(5)],
            dim=0,
        )
        target_top_logits = torch.tensor([[6.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.0, -0.5]] * 5, dtype=torch.float32)

        kvs_0, _ = net.precompute_ctx_kv(ctx_taps[:20])
        m_out0 = net.forward_mfd_tree_b16(kvs_0, 16, anchor_emb, mask_embs[0, 0])
        logits0 = F.linear(m_out0.fn_branches, lm_head_w)
        loss_en, st_en = e3v8.compute_v8_mfd_mixture_tree_loss(
            logits0, m_out0.conf_logits, target_toks, target_top_ids, target_top_logits,
            is_arabic=False, arabic_weight=1.5,
        )
        loss_ar, st_ar = e3v8.compute_v8_mfd_mixture_tree_loss(
            logits0, m_out0.conf_logits, target_toks, target_top_ids, target_top_logits,
            is_arabic=True, arabic_weight=1.5,
        )
        self.assertAlmostEqual(st_ar["total"] / st_en["total"], 1.5, places=4)
        self.assertAlmostEqual(sum(st_ar["responsibilities"]), 1.0, places=3)
        self.assertIn(st_ar["winner_mode"], (0, 1, 2))

        opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
        init_total = st_ar["total"]
        init_best_eal = st_ar["best_mode_eal"]
        last_st = st_ar
        for _step in range(16):
            opt.zero_grad(set_to_none=True)
            kvs_s, _ = net.precompute_ctx_kv(ctx_taps[:20])
            mo_s = net.forward_mfd_tree_b16(kvs_s, 16, anchor_emb, mask_embs[0, 0])
            lg_s = F.linear(mo_s.fn_branches, lm_head_w)
            ls, last_st = e3v8.compute_v8_mfd_mixture_tree_loss(
                lg_s, mo_s.conf_logits, target_toks, target_top_ids, target_top_logits,
                is_arabic=True,
            )
            ls.backward()
            self.assertIsNotNone(net.mode_embed.grad)
            self.assertTrue(bool(torch.isfinite(net.mode_embed.grad).all().item()))
            self.assertGreater(float(net.mode_embed.grad.abs().sum().item()), 0.0)
            opt.step()

        self.assertLess(last_st["total"], init_total * 0.60)
        self.assertGreater(last_st["best_mode_eal"], init_best_eal)

    def test_09_cli_selftest_and_train_codistill_v5_unbroken(self) -> None:
        self.assertEqual(e3v8.main(["--self-test"]), 0)
        # Verify train_codistill_v5 existing CLI / Config stays 100% untouched
        c5 = tc.CodistillConfig()
        self.assertEqual(tc.TAP_LAYERS_0BASED, (20, 24, 28, 32, 36))
        self.assertEqual(c5.steps, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
