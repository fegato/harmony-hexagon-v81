#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""Unit tests for hw_quant/dflash2_v5/astra_1cut_ceiling_gate.py (EG-B3 Rule-1 Ceiling Gate)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import astra_1cut_ceiling_gate as ag  # noqa: E402


class TestAstra1CutCeilingGate(unittest.TestCase):
    def test_01_ancestor_closed_invariant_strict_checks(self) -> None:
        """Verify Ancestor-Closed Subtree Invariant accepts valid subtrees and rejects all violations."""
        cand_ids = np.arange(1, 1 + 7 * 16, dtype=np.int64).reshape(7, 16)
        raw = np.tile(np.linspace(1.5, -2.5, 16, dtype=np.float32), (7, 1))
        cand_lp = raw - np.log(np.sum(np.exp(raw), axis=-1, keepdims=True))
        nodes = ag.build_astra_tree(0, cand_ids, cand_lp, budget_k=12)
        self.assertEqual(len(nodes), 12)

        ok_full, _ = ag.verify_ancestor_closed_invariant(nodes, list(range(12)), max_surv=12)
        self.assertTrue(ok_full)

        # Missing root 0 MUST fail
        ok_no_root, msg = ag.verify_ancestor_closed_invariant(nodes, [1, 2, 3])
        self.assertFalse(ok_no_root)
        self.assertIn("root", msg)

        # Orphan node (depth >= 2 without its parent) MUST fail
        deep_node = next((nd for nd in nodes if nd.depth >= 2), None)
        self.assertIsNotNone(deep_node)
        assert deep_node is not None
        ok_orphan, msg2 = ag.verify_ancestor_closed_invariant(nodes, [0, deep_node.node_id])
        self.assertFalse(ok_orphan)
        self.assertIn("parent", msg2)

        # Duplicate IDs & budget overflow MUST fail
        self.assertFalse(ag.verify_ancestor_closed_invariant(nodes, [0, 0])[0])
        self.assertFalse(ag.verify_ancestor_closed_invariant(nodes, [0, 1, 2], max_surv=2)[0])

        # Random edge scores -> prune_tree_ancestor_closed MUST satisfy invariant for every K_surv
        rng = np.random.default_rng(123)
        scores = {nd.node_id: float(rng.uniform(0.05, 0.99)) for nd in nodes if nd.node_id > 0}
        for ks in (1, 2, 4, 5, 6, 8, 12):
            surv = ag.prune_tree_ancestor_closed(nodes, scores, ks)
            self.assertEqual(len(surv), ks)
            ok_s, msg_s = ag.verify_ancestor_closed_invariant(nodes, surv, max_surv=ks)
            self.assertTrue(ok_s, msg_s)

    def test_02_lossless_zero_tv_greedy_tree_and_markov_transitions(self) -> None:
        """Verify 0-TV lossless greedy matching, Markov transition branching, and pruned <= unpruned."""
        cand_ids = np.array([[10, 20, 30, 40]] * 7, dtype=np.int64)
        cand_lp = np.log(np.array([[0.45, 0.40, 0.10, 0.05]] * 7, dtype=np.float32))
        # Predecessor-conditioned Markov transition prefers token 20 when parent rank is 1
        trans_lp = np.broadcast_to(cand_lp[:, None, :], (7, 4, 4)).copy()
        trans_lp[1:, 1, :] = np.log(np.array([0.05, 0.80, 0.10, 0.05], dtype=np.float32))

        chain = ag.build_greedy_chain(99, cand_ids, cand_lp, budget_k=8, trans_log_probs=trans_lp)
        tree12 = ag.build_astra_tree(99, cand_ids, cand_lp, budget_k=12, trans_log_probs=trans_lp, max_branch=4)
        # True greedy sequence follows the rank-1 fork [20, 20, 20, ...]
        target_seq = [20, 20, 20, 20, 20, 20, 20]
        al_ch, _ = ag.verify_tree_greedy_lossless(chain, target_seq)
        al_t12, acc_t12 = ag.verify_tree_greedy_lossless(tree12, target_seq)
        self.assertEqual(al_ch, 1)  # Chain guessed 10 at depth 1 -> only bonus token
        self.assertGreaterEqual(al_t12, 4)  # Tree forked on 20 and followed Markov 20->20!

        # Pruning with high score on true path keeps exact same AL; pruning with inverted scores drops AL safely
        good_scores = {nd.node_id: (0.99 if nd.node_id in acc_t12 else 0.05) for nd in tree12 if nd.node_id > 0}
        surv_good = ag.prune_tree_ancestor_closed(tree12, good_scores, k_surv=5)
        al_good, acc_good = ag.verify_tree_greedy_lossless(tree12, target_seq, active_ids=surv_good)
        self.assertEqual(al_good, min(al_t12, 5))
        self.assertTrue(set(acc_good).issubset(set(acc_t12)))

        bad_scores = {nd.node_id: (0.01 if nd.node_id in acc_t12 else 0.99) for nd in tree12 if nd.node_id > 0}
        surv_bad = ag.prune_tree_ancestor_closed(tree12, bad_scores, k_surv=5)
        al_bad, acc_bad = ag.verify_tree_greedy_lossless(tree12, target_seq, active_ids=surv_bad)
        self.assertLessEqual(al_bad, al_t12)
        self.assertTrue(set(acc_bad).issubset(set(acc_t12)))

    def test_03_full_qwen4_vtcm_probe_q8_g64_budget_and_non_ftz(self) -> None:
        """Exact [256, 2048] W_cut1 Q8_G64 footprint must fit <= 0.53 MiB VTCM with high SQNR and zero FTZ."""
        rng = np.random.default_rng(77)
        w = rng.normal(0.0, 0.05, size=(256, 2048)).astype(np.float32)
        # Inject an ultra-tiny nonzero group to verify non-FTZ FP16 normal floor (NG-QUANT-02)
        w[0, :64] = np.float32(1e-6)
        w_deq, q_i8, sc_f16 = ag.quantize_q8_g64(w, group_size=64)

        self.assertEqual(q_i8.nbytes, 524_288)  # exact 0.5000 MiB
        self.assertEqual(sc_f16.nbytes, 16_384)  # 256 * 32 * 2 B
        total_vtcm = q_i8.nbytes + sc_f16.nbytes + 12
        self.assertEqual(total_vtcm, 540_684)
        self.assertLessEqual(total_vtcm, ag.VTCM_PROBE_MAX_BYTES)
        # Non-FTZ check: tiny group scale stays >= FP16 min normal (2^-14)
        self.assertGreaterEqual(float(sc_f16[0, 0]), 2.0 ** -14)
        sig = float(np.mean(w[1:].astype(np.float64) ** 2))
        err = float(np.mean((w[1:].astype(np.float64) - w_deq[1:].astype(np.float64)) ** 2))
        sqnr_db = 10.0 * np.log10(sig / err)
        self.assertGreater(sqnr_db, 40.0)

    def test_04_synthetic_go_regime_and_probe_beats_draft_only(self) -> None:
        """High-SNR synthetic traces pass Gate A (K=12 >= +15%) and Gate B (L16 < 4%, L20 < 2.5%) deterministically."""
        bundle = ag.make_synthetic_astra_trace_bundle(
            n_anchors=120,
            hidden_dim=256,
            selector_rank=64,
            signal_strength_by_layer={12: 0.45, 16: 0.90, 20: 0.96},
            chain_top1_acc=0.50,
            tree_fork_bonus=0.35,
            seed=2026,
        )
        r1 = ag.evaluate_astra_1cut_traces(bundle, primary_k_surv=5)
        r2 = ag.evaluate_astra_1cut_traces(bundle, primary_k_surv=5)
        self.assertEqual(r1["receipt_sha256"], r2["receipt_sha256"])
        self.assertTrue(r1["ancestor_closed_invariant_checks"]["all_passed"])
        self.assertTrue(r1["vtcm_budget_audit"]["all_probes_fit_vtcm"])
        self.assertTrue(r1["part_a_astra_tree"]["gate_a_k12_pass"])
        self.assertGreaterEqual(r1["part_a_astra_tree"]["lift_k12_pct"], 15.0)
        self.assertTrue(r1["part_b_1cut_probes"]["gate_b_l16_pass"])
        self.assertTrue(r1["part_b_1cut_probes"]["gate_b_l20_pass"])

        # Probe MUST strictly outperform blind draft-only pruning on held-out val
        l20_p5 = r1["part_b_1cut_probes"]["seams"]["L20"]["pareto_k12"]["12_to_5"]
        self.assertLess(l20_p5["fp_loss_q8_pct"], l20_p5["fp_loss_draft_only_pct"])
        self.assertGreater(r1["part_b_1cut_probes"]["seams"]["L20"]["val_edge_auroc_q8"], 0.85)
        self.assertIn("GO_K12_1CUT_", r1["gate_summary"]["verdict"])

    def test_05_synthetic_nogo_and_k8_only_fallback(self) -> None:
        """Pure-noise probes + saturated chain MUST trigger NO_GO; medium forks + zero probe signal -> K8_ONLY."""
        bundle_nogo = ag.make_synthetic_astra_trace_bundle(
            n_anchors=80,
            hidden_dim=128,
            selector_rank=64,
            signal_strength_by_layer={12: 0.0, 16: 0.0, 20: 0.0},
            chain_top1_acc=0.96,
            tree_fork_bonus=0.01,
            seed=99,
        )
        rn = ag.evaluate_astra_1cut_traces(bundle_nogo, primary_k_surv=5)
        self.assertEqual(rn["gate_summary"]["verdict"], "NO_GO")
        self.assertFalse(rn["part_a_astra_tree"]["gate_a_pass"])

        # K=8 lift >= +5% but zero cut-seam signal -> L16/L20 fail -> GO_K8_ASTRA_TREE_ONLY
        bundle_k8 = ag.make_synthetic_astra_trace_bundle(
            n_anchors=100,
            hidden_dim=128,
            selector_rank=64,
            signal_strength_by_layer={12: 0.0, 16: 0.0, 20: 0.0},
            chain_top1_acc=0.45,
            tree_fork_bonus=0.40,
            seed=101,
        )
        rk8 = ag.evaluate_astra_1cut_traces(bundle_k8, primary_k_surv=5)
        self.assertTrue(rk8["part_a_astra_tree"]["gate_a_k8_pass"])
        self.assertFalse(rk8["part_b_1cut_probes"]["gate_b_pass"])
        self.assertEqual(rk8["gate_summary"]["verdict"], "GO_K8_ASTRA_TREE_ONLY")

    def test_06_sm8850_rule2_cost_model_and_cli_roundtrip(self) -> None:
        """Verify SM8850 Rule-2 MoE savings match spec §2.3 ordering and CLI round-trip works end-to-end."""
        s_k12 = ag.model_sm8850_step_ms(12, use_astra_tree=True, rho=0.45)
        s_l16 = ag.model_sm8850_step_ms(12, cut_layer=16, k_surv=5, use_astra_tree=True, rho=0.45)
        s_l20 = ag.model_sm8850_step_ms(12, cut_layer=20, k_surv=5, use_astra_tree=True, rho=0.45)
        # Spec §2.3: L16 saves ~404.5 MiB MoE on Code (rho=0.45), strictly more than L20 (~337.1 MiB)
        saved_l16 = s_k12["moe_mib"] - s_l16["moe_mib"]
        saved_l20 = s_k12["moe_mib"] - s_l20["moe_mib"]
        self.assertGreater(saved_l16, 380.0)
        self.assertGreater(saved_l16, saved_l20)
        self.assertLess(s_l16["total_step_ms"], s_k12["total_step_ms"] - 7.0)

        # CLI --self-test and --mode evaluate-traces roundtrip with .pt file
        script_path = SCRIPT_DIR / "astra_1cut_ceiling_gate.py"
        cp_st = subprocess.run(
            [sys.executable, str(script_path), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cp_st.returncode, 0, cp_st.stderr)
        self.assertIn("[self-test PASS]", cp_st.stdout)

        with tempfile.TemporaryDirectory(prefix="eg_b3_test_") as td:
            tr_p = Path(td) / "traces.pt"
            out_p = Path(td) / "receipt.json"
            bundle = ag.make_synthetic_astra_trace_bundle(n_anchors=60, hidden_dim=128, selector_rank=64, seed=55)
            torch.save(bundle, str(tr_p))
            cp_ev = subprocess.run(
                [sys.executable, str(script_path), "--mode", "evaluate-traces", "--traces", str(tr_p), "--out", str(out_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cp_ev.returncode, 0, cp_ev.stderr)
            self.assertTrue(out_p.is_file())
            raw_bytes = out_p.read_bytes()
            self.assertNotIn(b"\r\n", raw_bytes)  # strict LF endings
            rec = json.loads(raw_bytes.decode("utf-8"))
            self.assertEqual(rec["schema_version"], "harmony.eg_b3.astra_1cut_receipt.v1")
            self.assertEqual(len(rec["receipt_sha256"]), 64)

    def test_07_real_dflash2_draftnet_api_contract(self) -> None:
        """Directly exercise `gate4_dflash2_v5_ceiling.DFlash2DraftNet` API used in capture_v6b_astra_traces."""
        import gate4_dflash2_v5_ceiling as g4

        tiny_cfg = g4.DFlash2Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=64,
            mask_token_id=63,
            block_size=8,
            sliding_window=32,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=16,
            num_taps=5,
        )
        net = g4.DFlash2DraftNet(tiny_cfg).eval()
        with torch.no_grad():
            seq_taps = torch.randn(20, tiny_cfg.num_taps * tiny_cfg.hidden_size)
            ctx_kvs = net.precompute_ctx_kv(seq_taps)
            blk_emb = torch.randn(ag.DFLASH2_SLOTS + 1, tiny_cfg.hidden_size)
            draft_h = net.forward_block_from_kv(
                ctx_kvs, anchor_pos=10, blk_embs=blk_emb, ndraft=ag.DFLASH2_SLOTS
            )
            self.assertEqual(tuple(draft_h.shape), (ag.DFLASH2_SLOTS, tiny_cfg.hidden_size))
            hp = net.candidate_selector.hidden_projection(draft_h)
            self.assertEqual(tuple(hp.shape), (ag.DFLASH2_SLOTS, tiny_cfg.selector_rank))


if __name__ == "__main__":
    unittest.main()
