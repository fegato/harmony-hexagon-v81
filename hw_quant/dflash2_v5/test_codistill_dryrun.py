#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Project Contributors
"""
hw_quant/dflash2_v5/test_codistill_dryrun.py
============================================

Fast CPU end-to-end dry-run verification suite for Track-2 Online Unified
`Base + Swift` `DFlash2` Co-Distillation (`train_codistill_v5.py`).

Validates BEFORE burning A100 80 GB minutes:
  1. `dpace` exponential position decay (`gamma = 2.5`) & `AdaFlash` clipped
     reverse-KL + forward-KL hybrid loss (finite gradients even at `p_T = 1e-12`).
  2. `SwiftOverlayBank` GDN V-head `tiled <-> grouped` exact round-trip parity
     and zero-leak in-place swap/restore across GDN + QSA + custom quantized
     submodules (`fitq` `HxLinear`-like).
  3. Gradient checkpointing forward & backward bit-exact parity (`use_reentrant=False`).
  4. `Draft-OPD` online error-position oversampling & bounded in-RAM replay ring.
  5. Full 2-step online `Base + Swift` (`60%/40%`) co-distillation dry run across
     all 5 domains (`code`, `math`, `reasoning`, `chat`, `agentic`), periodic dual
     exact `AL(K=4)` & `AL(K=8)` eval, full 25-point 2D Decoupled `WiSE-FT` sweep
     (`alpha_bb x alpha_fc`), Pareto winner selection, and 81-tensor HF checkpoint
     save/reload parity (`0.0` drift).
  6. Live `.q4d` export hook verification (`W4Q8` + `W3_G64 GPTQ` comparison gate)
     via `tools/pack_dflash2_v5_gsq.py` with `verify_readback=True` (`0.00e+00`
     dequant & C-ref error, `ScaleAudit nan=0, inf=0, ovf=0, sub=0`).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
for _p in (str(THIS_DIR), str(REPO_ROOT / "hw_quant" / "v5"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gate4_dflash2_v5_ceiling as g4  # noqa: E402
import pack_swift_attn_overlay as swift_io  # noqa: E402
import train_codistill_v5 as tc  # noqa: E402


# =============================================================================
# Tiny Mock Hybrid GDN + QSA Teacher (Exercises In-Place Attention Swap!)
# =============================================================================

class _MockQuantizedLinear(nn.Module):
    """Simulates a `fitq` `HxLinear` module that has NO plain writable `.weight` parameter."""

    def __init__(self, in_f: int, out_f: int) -> None:
        super().__init__()
        self.register_buffer("_packed_w", torch.randn(out_f, in_f) * (1.0 / math.sqrt(in_f)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._packed_w)


class _MockGDNBlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkv = _MockQuantizedLinear(d, d)
        self.in_proj_z = _MockQuantizedLinear(d, d)
        self.out_proj = _MockQuantizedLinear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.in_proj_qkv(x)
        z = torch.sigmoid(self.in_proj_z(x))
        return self.out_proj(qkv * z)


class _MockQSABlock(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = _MockQuantizedLinear(d, d)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = _MockQuantizedLinear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # Lightweight causal mixing surrogate for fast CPU dry run
        mix = torch.tanh((q + k) * 0.25) * v
        return self.o_proj(mix)


class _MockHybridLayer(nn.Module):
    def __init__(self, d: int, is_qsa: bool) -> None:
        super().__init__()
        self.is_qsa = is_qsa
        if is_qsa:
            self.self_attn = _MockQSABlock(d)
        else:
            self.linear_attn = _MockGDNBlock(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.self_attn(x) if self.is_qsa else self.linear_attn(x)
        h = x + 0.25 * attn_out
        return h + 0.15 * self.mlp(h)


class _MockHybridTeacherNet(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_MockHybridLayer(d, is_qsa=(i % 4 == 3)) for i in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.embed.weight.mul_(0.2)
            self.lm_head.weight.mul_(0.2)

    def run_with_taps(self, ids: torch.Tensor, tap_store: Dict[int, List[torch.Tensor]]) -> torch.Tensor:
        h = self.embed(ids)
        for lid, layer in enumerate(self.layers):
            if lid in tap_store:
                tap_store[lid].append(h.detach())
            h = layer(h)
        return h


def _build_mock_swift_bank(teacher_net: _MockHybridTeacherNet, seed: int = 77) -> tc.SwiftOverlayBank:
    g = torch.Generator().manual_seed(seed)
    weights: Dict[Tuple[int, str, str], torch.Tensor] = {}
    for lid, layer in enumerate(teacher_net.layers):
        if layer.is_qsa:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(layer.self_attn, attr)
                base_w = mod._packed_w if hasattr(mod, "_packed_w") else mod.weight
                delta = torch.randn(base_w.shape, generator=g) * 0.12
                weights[(lid, "self_attn", attr)] = (base_w.detach().cpu() + delta).float().contiguous()
        else:
            for attr in ("in_proj_qkv", "in_proj_z", "out_proj"):
                mod = getattr(layer.linear_attn, attr)
                base_w = mod._packed_w
                delta = torch.randn(base_w.shape, generator=g) * 0.12
                weights[(lid, "linear_attn", attr)] = (base_w.detach().cpu() + delta).float().contiguous()
    return tc.SwiftOverlayBank(weights, source_desc="mock-swift-hybrid", activation="a8")


# =============================================================================
# 6 Unit & End-to-End Dry-Run Verification Tests
# =============================================================================

def test_1_dpace_and_adaflash() -> None:
    w = tc.compute_dpace_weights(3, gamma=2.5)
    assert abs(float(w.sum().item()) - 1.0) < 1e-6
    assert abs(float((w[1] / w[0]).item()) - math.exp(-1.0 / 2.5)) < 1e-6
    assert w[0] > w[1] > w[2] > 0.0

    # Extreme tail teacher logits (p_T down to 1e-12) must produce finite clipped RKL + finite grads!
    torch.manual_seed(101)
    z_s = torch.randn(3, 128, requires_grad=True)
    t_ids = torch.stack([torch.randperm(128)[:16] for _ in range(3)], dim=0)
    t_lgs = torch.linspace(12.0, -25.0, 16).unsqueeze(0).repeat(3, 1)  # extreme tail!
    tgt_gr = t_ids[:, 0].clone()

    loss, m = tc.compute_adaflash_hybrid_loss(
        z_s, tgt_gr, t_ids, t_lgs, w,
        ce_weight=0.35, kl_weight=0.65, rkl_weight=0.25, rkl_clip=5.0, ada_conf_gate=True,
    )
    assert torch.isfinite(loss), f"Non-finite AdaFlash loss: {loss}"
    loss.backward()
    assert z_s.grad is not None and torch.isfinite(z_s.grad).all()
    assert float(z_s.grad.abs().max().item()) > 0.0
    print(
        f"  [PASS] Test 1: dpace(gamma=2.5)={w.tolist()} & AdaFlash hybrid loss "
        f"(ce={m['loss_ce']:.3f}, fkl={m['loss_fkl']:.3f}, rkl={m['loss_rkl']:.3f}, grad finite)"
    )


def test_2_swift_vhead_and_inplace_swap() -> None:
    rng = np.random.default_rng(2026)
    # Exact tiled <-> grouped GDN V-head round-trip on real Qwen4 GDN dimensions
    for tid, shape in (
        (swift_io.Q4_TID_GDN_QKV, (8192, 64)),
        (swift_io.Q4_TID_GDN_GATE, (4096, 64)),
        (swift_io.Q4_TID_SSM_OUT, (64, 4096)),
    ):
        w_hf = rng.standard_normal(shape).astype(np.float32)
        w_tiled = swift_io.normalize_gdn_vhead_to_harmony_tiled(tid, w_hf, "grouped")
        w_back = tc.harmony_tiled_to_hf_grouped_gdn(tid, w_tiled)
        assert np.array_equal(w_hf, w_back), f"GDN V-head round-trip failed for tid={tid}"

    # Zero-leak in-place swap & restore on mock hybrid GDN + QSA teacher (incl. _MockQuantizedLinear!)
    torch.manual_seed(202)
    net = _MockHybridTeacherNet(vocab=128, d=32, n_layers=8)
    swift_bank = _build_mock_swift_bank(net)
    x_ids = torch.randint(0, 128, (2, 12))
    taps_b1 = {2: []}
    out_base_before = net.run_with_taps(x_ids, taps_b1)
    orig_mod_ref = net.layers[0].linear_attn.in_proj_qkv

    with swift_bank.swap_model_context(net.layers, device=torch.device("cpu"), dtype=torch.float32) as n_sw:
        assert n_sw == swift_bank.num_matrices == (6 * 3 + 2 * 4)
        out_swift = net.run_with_taps(x_ids, {2: []})
        diff_sw = float((out_swift - out_base_before).abs().max().item())
        assert diff_sw > 1e-3, f"Swift swap had no effect (diff={diff_sw})"

    # Exact module identity + bit-exact Base restoration after exiting context
    assert net.layers[0].linear_attn.in_proj_qkv is orig_mod_ref
    out_base_after = net.run_with_taps(x_ids, {2: []})
    restore_err = float((out_base_after - out_base_before).abs().max().item())
    assert restore_err == 0.0, f"Base teacher leaked after Swift restore: err={restore_err}"
    print(f"  [PASS] Test 2: GDN V-head tiled<->grouped 0-diff + in-place Swift swap ({n_sw} mats, restore_err=0.0)")


def test_3_grad_checkpoint_parity() -> None:
    torch.manual_seed(303)
    dcfg = g4.DFlash2Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=256, mask_token_id=255, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=32, selector_top_k=16, num_taps=5,
    )
    m1 = g4.DFlash2DraftNet(dcfg)
    m2 = g4.DFlash2DraftNet(dcfg)
    m2.load_state_dict(m1.state_dict())

    ctx_taps = torch.randn(24, 5 * 64)
    blk_embs = torch.randn(8, 64)

    # Exact forward parity vs gate4_dflash2_v5_ceiling.DFlash2DraftNet.forward_block_from_kv
    with torch.no_grad():
        ref_fn = m1.forward_block_from_kv(m1.precompute_ctx_kv(ctx_taps), 16, blk_embs, ndraft=3)
        tst_fn = tc.forward_block_from_kv_train(m1, m1.precompute_ctx_kv(ctx_taps), 16, blk_embs, ndraft=3, grad_checkpoint=False)
        fwd_err = float((ref_fn - tst_fn).abs().max().item())
        assert fwd_err < 1e-6, f"Forward drift: {fwd_err}"

    # Exact backward gradient parity: grad_checkpoint=True vs False
    m1.train()
    m2.train()
    fn1 = tc.forward_block_from_kv_train(m1, m1.precompute_ctx_kv(ctx_taps), 16, blk_embs, ndraft=3, grad_checkpoint=False)
    fn2 = tc.forward_block_from_kv_train(m2, m2.precompute_ctx_kv(ctx_taps), 16, blk_embs, ndraft=3, grad_checkpoint=True)
    assert float((fn1 - fn2).abs().max().item()) < 1e-6
    fn1.pow(2).mean().backward()
    fn2.pow(2).mean().backward()
    max_gdiff = 0.0
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n}"
            max_gdiff = max(max_gdiff, float((p1.grad - p2.grad).abs().max().item()))
    assert max_gdiff < 1e-5, f"Grad checkpoint mismatch: {max_gdiff}"
    print(f"  [PASS] Test 3: Gradient checkpoint parity OK (fwd_err={fwd_err:.2e}, max_grad_diff={max_gdiff:.2e})")


def test_4_draft_opd_replay() -> None:
    buf = tc.DraftOPDReplayBuffer(max_cap=6)
    for i in range(10):
        mode = "swift" if i % 2 == 0 else "base"
        buf.add(tc.HardAnchorReplayItem(
            mode=mode, domain="code",
            ctx_taps_win=torch.zeros(8, 32), local_anchor_pos=8, anchor_tok=i,
            target_greedy=torch.zeros(3, dtype=torch.long),
            target_top_ids=torch.zeros(3, 8, dtype=torch.int32),
            target_top_logits=torch.zeros(3, 8, dtype=torch.float16),
            disagreement_score=float(1 + (i % 4)),
        ))
    assert len(buf) == 6, f"Buffer exceeded cap: {len(buf)}"
    samp = buf.sample(4, np.random.default_rng(123), swift_ratio=0.50)
    assert len(samp) == 4
    modes_seen = {s.mode for s in samp}
    assert modes_seen == {"base", "swift"}, f"Expected balanced replay modes, got {modes_seen}"
    print(f"  [PASS] Test 4: Draft-OPD bounded in-RAM replay ring OK (cap=6, sampled balanced {modes_seen})")


def test_5_end_to_end_codistill_and_wise_ft() -> None:
    torch.manual_seed(505)
    vocab, d = 256, 64
    tap_layers = (2, 3, 4, 5, 6)
    teacher_net = _MockHybridTeacherNet(vocab=vocab, d=d, n_layers=8)
    swift_bank = _build_mock_swift_bank(teacher_net, seed=99)
    teacher = tc.ModuleOnlineCoResidentTeacher(
        teacher_net,
        embed_weight=teacher_net.embed.weight,
        lm_head_weight=teacher_net.lm_head.weight,
        layers_attr=teacher_net.layers,
        forward_fn=teacher_net.run_with_taps,
        swift_bank=swift_bank,
        tap_layers=tap_layers,
        hidden_dim=d,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    dcfg = g4.DFlash2Config(
        hidden_size=d, intermediate_size=128, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=vocab, mask_token_id=vocab - 1, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=32, selector_top_k=16, num_taps=5,
    )
    drafter = g4.DFlash2DraftNet(dcfg)

    # 10 train + 5 val sequences covering ALL 5 canonical domains (code/math/reasoning/chat/agentic)
    seq_len = 48
    train_ids = torch.randint(0, vocab - 1, (10, seq_len))
    train_doms = list(tc.DOMAINS_5) * 2
    val_ids = torch.randint(0, vocab - 1, (5, seq_len))
    val_doms = list(tc.DOMAINS_5)

    tcfg = tc.CodistillConfig(
        steps=2,
        grad_accum=4,
        seqs_per_sweep=8,
        swift_ratio=0.40,
        seq_len=seq_len,
        teacher_micro_bs=4,
        teacher_top_k=16,
        ndraft_train=3,
        anchors_per_seq=4,
        anchor_stride=8,
        val_anchors_per_seq=4,
        val_anchor_stride=8,
        lr_bb=5e-4,
        lr_fc=1e-3,
        lr_sel=1e-3,
        warmup_steps=1,
        dpace_gamma=2.5,
        rkl_weight=0.25,
        rkl_clip=5.0,
        opd_error_frac=0.70,
        opd_replay_cap=16,
        opd_replay_per_step=2,
        opd_ctx_window=24,
        bf16=False,
        grad_checkpoint=True,
        eval_every=1,
        save_every=1,
        seed=505,
        wise_alpha_bb=(0.0, 0.25, 0.5, 0.75, 1.0),
        wise_alpha_fc=(0.0, 0.25, 0.5, 0.75, 1.0),
        wise_alpha_sel=(1.0,),
    )

    td = Path(tempfile.mkdtemp(prefix="codistill_dryrun_"))
    try:
        summary, val_b, val_s, _ = tc.run_codistill_training(
            model=drafter,
            teacher=teacher,
            train_ids=train_ids,
            train_domains=train_doms,
            val_ids=val_ids,
            val_domains=val_doms,
            tcfg=tcfg,
            out_dir=td,
            quiet=True,
        )
        assert len(summary["train_history"]) == 2
        assert len(summary["val_history"]) == 2
        # Verify both Base & Swift batches ran cleanly across the 2 steps
        tot_b = sum(r["n_base"] for r in summary["train_history"])
        tot_s = sum(r["n_swift"] for r in summary["train_history"])
        assert tot_b > 0 and tot_s > 0, f"Expected both Base & Swift batches, got {tot_b}B/{tot_s}S"
        assert summary["train_history"][-1]["opd_replay_len"] > 0

        # Verify all 5 domains present in dual held-out eval
        for mode_k in ("base", "swift"):
            doms_eval = set(summary["eval_before"][mode_k]["per_domain"].keys())
            assert doms_eval == set(tc.DOMAINS_5), f"Missing domains in {mode_k}: {doms_eval}"

        # Verify full 25-point 2D Decoupled WiSE-FT sweep & Pareto frontier
        wf = summary["wise_ft_sweep"]
        assert wf["n_grid_points"] == 25, f"Expected 25 WiSE-FT grid points, got {wf['n_grid_points']}"
        assert wf["n_pareto_points"] >= 1
        assert wf["winner"] in wf["pareto_frontier"]

        # Verify 81-tensor HF checkpoint save & bit-exact reload
        from safetensors.torch import load_file
        win_st = Path(summary["winner_hf_dir"]) / "model.safetensors"
        assert win_st.is_file() and (Path(summary["winner_hf_dir"]) / "config.json").is_file()
        assert (td / "codistill_report.json").is_file()
        loaded_sd = load_file(str(win_st), device="cpu")
        assert len(loaded_sd) == 81, f"Expected 81 saved tensors, got {len(loaded_sd)}"
        m_reload = g4.DFlash2DraftNet(dcfg)
        m_reload.load_hf_state_dict(loaded_sd)
        # BF16 save tolerance
        max_rt = max(
            float((p1.to(torch.bfloat16).float() - p2.float()).abs().max().item())
            for p1, p2 in zip(drafter.state_dict().values(), m_reload.state_dict().values())
        )
        assert max_rt == 0.0, f"Checkpoint reload BF16 drift: {max_rt}"
        assert val_b.taps.shape[0] == 5 and val_s.taps.shape[0] == 5
        print(
            f"  [PASS] Test 5: 2-step online co-distill ({tot_b}B/{tot_s}S, 5 domains) + "
            f"25-pt WiSE-FT sweep (winner a_bb={wf['winner']['alpha_bb']} a_fc={wf['winner']['alpha_fc']}, "
            f"min_AL={wf['winner']['min_al_k4']:.4f}) + 81-tensor save/reload OK!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_6_q4d_export_hook_w4q8_and_w3() -> None:
    """Verify live `.q4d` export hook (W4Q8 + W3_G64 GPTQ) produces spec-exact Q4DF v1 w/ 0.00e+00 readback!"""
    torch.manual_seed(606)
    # Valid Hexagon TILE32 alignment dims (N%32==0, K%512==0, selector_rank%256==0)
    dcfg = g4.DFlash2Config(
        hidden_size=512, intermediate_size=512, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        vocab_size=512, mask_token_id=511, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=256, selector_top_k=16, num_taps=5,
    )
    model = g4.DFlash2DraftNet(dcfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(0.0, 0.03)
            else:
                p.fill_(1.0)

    td = Path(tempfile.mkdtemp(prefix="codistill_q4d_export_"))
    try:
        out_w4 = td / "dflash2_harmony_v5_ac_swift_w4q8.q4d"
        out_w3 = td / "dflash2_harmony_v5_ac_swift_w3_gptq.q4d"
        rep = tc.export_codistilled_q4d(
            model,
            out_w4q8_path=out_w4,
            out_w3_gate_path=out_w3,
            w3_method="gptq_w3",
            use_fwht_signs=True,
            device=torch.device("cpu"),
            verify_readback=True,
        )
        assert out_w4.is_file() and out_w3.is_file()
        assert rep["w4q8"]["readback"]["status"] == "PASS"
        assert rep["w4q8"]["readback"]["tensors_verified"] == 81
        assert rep["w4q8"]["readback"]["max_dequant_abs_err"] == 0.0
        assert rep["w4q8"]["readback"]["header_scale_audit_clean"] is True
        assert rep["w3_gate"]["readback"]["status"] == "PASS"
        assert rep["w3_gate"]["readback"]["tensors_verified"] == 81
        assert rep["w3_gate"]["readback"]["max_dequant_abs_err"] == 0.0
        assert rep["w3_gate"]["readback"]["max_c_ref_w3_abs_err"] == 0.0
        assert rep["w3_gate"]["bytes"] < rep["w4q8"]["bytes"]
        print(
            f"  [PASS] Test 6: Q4D export hook verified: W4Q8={rep['w4q8']['mib']:.2f} MiB "
            f"& W3_GPTQ={rep['w3_gate']['mib']:.2f} MiB (81/81 tensors, 0.00e+00 readback & C-ref, ScaleAudit clean)"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_7_chunked_lm_backward_parity() -> None:
    """Verify `chunked_lm_loss_backward` (multi-chunk `lm_chunk_tokens=6`) matches unchunked grads to < 1e-5."""
    torch.manual_seed(707)
    dcfg = g4.DFlash2Config(
        hidden_size=64, intermediate_size=128, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=256, mask_token_id=255, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=32, selector_top_k=16, num_taps=5,
    )
    m_ref = g4.DFlash2DraftNet(dcfg)
    m_chk = g4.DFlash2DraftNet(dcfg)
    m_chk.load_state_dict(m_ref.state_dict())

    ctx_taps = torch.randn(32, 5 * 64)
    lm_w = torch.randn(256, 64) * 0.05
    emb_w = torch.randn(256, 64) * 0.05
    anchors = [8, 12, 16, 20, 24]
    anc_toks = [11, 22, 33, 44, 55]
    ndraft = 3
    tgt_gr = torch.randint(0, 250, (len(anchors), ndraft))
    tgt_ids = torch.randint(0, 250, (len(anchors), ndraft, 16))
    tgt_ids[:, :, 0] = tgt_gr
    tgt_lgs = torch.linspace(4.0, -4.0, 16).view(1, 1, 16).repeat(len(anchors), ndraft, 1)
    slot_w = tc.compute_dpace_weights(ndraft, gamma=2.5)
    tcfg = tc.CodistillConfig(ndraft_train=ndraft, lm_chunk_tokens=6, grad_checkpoint=False, amp_dtype="fp32", bf16=False)

    # 1. Reference unchunked backward
    m_ref.train()
    kvs_r = m_ref.precompute_ctx_kv(ctx_taps)
    loss_r = torch.zeros(())
    for i, (pos, atok) in enumerate(zip(anchors, anc_toks)):
        blk = emb_w[torch.tensor([atok] + [255] * 7)]
        fn = tc.forward_block_from_kv_train(m_ref, kvs_r, pos, blk, ndraft=ndraft, grad_checkpoint=False)
        lgs = F.linear(fn, lm_w)
        lm, _ = tc.compute_adaflash_hybrid_loss(
            lgs, tgt_gr[i], tgt_ids[i], tgt_lgs[i], slot_w,
            ce_weight=tcfg.ce_weight, kl_weight=tcfg.kl_weight,
            rkl_weight=tcfg.rkl_weight, rkl_clip=tcfg.rkl_clip,
            kl_temp=tcfg.kl_temp, ada_conf_gate=tcfg.ada_conf_gate,
        )
        ls = tc.compute_selector_bigram_loss(m_ref, fn, lgs, atok, tgt_gr[i], slot_w)
        loss_r = loss_r + (lm + tcfg.sel_weight * ls) / float(len(anchors) * 2)
    loss_r.backward()

    # 2. Chunked backward (`lm_chunk_tokens=6` -> 2 anchors/chunk -> 3 chunks!)
    m_chk.train()
    kvs_c = m_chk.precompute_ctx_kv(ctx_taps)
    fns = []
    for pos, atok in zip(anchors, anc_toks):
        blk = emb_w[torch.tensor([atok] + [255] * 7)]
        fns.append(tc.forward_block_from_kv_train(m_chk, kvs_c, pos, blk, ndraft=ndraft, grad_checkpoint=False))
    all_fn = torch.stack(fns, dim=0)
    scaler_off = torch.amp.GradScaler("cuda", enabled=False)
    loss_c_val, _ = tc.chunked_lm_loss_backward(
        m_chk, all_fn, anc_toks, tgt_gr, tgt_ids, tgt_lgs, lm_w, slot_w, tcfg, scaler_off, 2.0
    )
    assert abs(loss_c_val / 2.0 - float(loss_r.item())) < 1e-5
    max_gdiff = 0.0
    for (n, p1), (_, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        if p1.grad is not None or p2.grad is not None:
            assert p1.grad is not None and p2.grad is not None, f"Missing grad on {n}"
            max_gdiff = max(max_gdiff, float((p1.grad - p2.grad).abs().max().item()))
    assert max_gdiff < 1e-5, f"Chunked lm_head backward drift: {max_gdiff}"
    print(f"  [PASS] Test 7: Chunked lm_head backward (lm_chunk_tokens=6, 3 chunks) exact grad parity: max_grad_diff={max_gdiff:.2e}")


def test_8_dual_v100_fp16_gradscaler_and_split_devices() -> None:
    """Verify V100 sm_70 bf16->fp16 fallback, <=14 GiB 16GB budget, GradScaler, and split teacher/drafter routing."""
    # 1. Compute-capability auto-fallback & CLI parser checks
    dt_v100, nm_v100, sc_v100 = tc.resolve_amp_dtype("bf16", torch.device("cuda:0"), capability_override=(7, 0), quiet=True)
    assert dt_v100 == torch.float16 and nm_v100 == "fp16" and sc_v100 is True
    dt_a100, nm_a100, sc_a100 = tc.resolve_amp_dtype("bf16", torch.device("cuda:0"), capability_override=(8, 0), quiet=True)
    assert dt_a100 == torch.bfloat16 and nm_a100 == "bf16" and sc_a100 is False
    dt_fp16, nm_fp16, sc_fp16 = tc.resolve_amp_dtype("fp16", torch.device("cuda:0"), capability_override=(8, 9), quiet=True)
    assert dt_fp16 == torch.float16 and nm_fp16 == "fp16" and sc_fp16 is True
    dt_fp32, nm_fp32, sc_fp32 = tc.resolve_amp_dtype("fp32", torch.device("cuda:0"), capability_override=(7, 0), quiet=True)
    assert dt_fp32 == torch.float32 and nm_fp32 == "fp32" and sc_fp32 is False

    # 2. Split device resolution & CLI flag parsing
    td_def, dd_def = tc.resolve_teacher_drafter_devices(cuda_available=True)
    assert str(td_def) == "cuda:0" and str(dd_def) == "cuda:0"
    td_2g, dd_2g = tc.resolve_teacher_drafter_devices(teacher_device="cuda:0", drafter_device="cuda:1", cuda_available=True)
    assert str(td_2g) == "cuda:0" and str(dd_2g) == "cuda:1"

    parsed = tc.build_parser().parse_args([
        "--fitq-repo", "/tmp/fitq", "--model-dir", "/tmp/m", "--fitq-model-dir", "/tmp/fm",
        "--swift-source", "/tmp/sw", "--out-dir", "/tmp/out",
        "--amp-dtype", "fp16", "--teacher-device", "cuda:0", "--drafter-device", "cuda:1",
        "--lm-chunk-tokens", "256",
    ])
    assert parsed.amp_dtype == "fp16" and parsed.teacher_device == "cuda:0" and parsed.drafter_device == "cuda:1"
    assert parsed.lm_chunk_tokens == 256

    # 3. Verify strict <= 14.0 GiB per-GPU accounting for Dual-V100 16 GB!
    v_v100_cpu_hx = tc.estimate_a100_vram_gib(
        teacher_backend="fitq", split_2gpu=True, amp_dtype="fp16", lm_chunk_tokens=256, hx_on_cpu=True
    )
    v_v100_gpu_hx = tc.estimate_a100_vram_gib(
        teacher_backend="fitq", split_2gpu=True, amp_dtype="fp16", lm_chunk_tokens=256, hx_on_cpu=False
    )
    assert v_v100_cpu_hx["fits_v100_16gb"] and v_v100_cpu_hx["teacher_gpu_vram_gib_est"] <= 14.0 and v_v100_cpu_hx["drafter_gpu_vram_gib_est"] <= 14.0
    assert v_v100_gpu_hx["fits_v100_16gb"] and v_v100_gpu_hx["teacher_gpu_vram_gib_est"] <= 14.0 and v_v100_gpu_hx["drafter_gpu_vram_gib_est"] <= 14.0

    # 4. Live split-device FP16 + GradScaler end-to-end training test!
    #    Places frozen teacher on CPU (or cuda:0 if >=2 GPUs) and trainable drafter on cuda:0 (or cuda:1)!
    has_cuda = torch.cuda.is_available()
    t_dev = torch.device("cuda:0") if (has_cuda and torch.cuda.device_count() >= 2) else torch.device("cpu")
    d_dev = torch.device("cuda:1") if (has_cuda and torch.cuda.device_count() >= 2) else (torch.device("cuda:0") if has_cuda else torch.device("cpu"))
    t_dtype = torch.float16 if t_dev.type == "cuda" else torch.float32

    torch.manual_seed(808)
    vocab, d = 256, 64
    tap_layers = (2, 3, 4, 5, 6)
    teacher_net = _MockHybridTeacherNet(vocab=vocab, d=d, n_layers=8)
    swift_bank = _build_mock_swift_bank(teacher_net, seed=108)
    teacher = tc.ModuleOnlineCoResidentTeacher(
        teacher_net,
        embed_weight=teacher_net.embed.weight,
        lm_head_weight=teacher_net.lm_head.weight,
        layers_attr=teacher_net.layers,
        forward_fn=teacher_net.run_with_taps,
        swift_bank=swift_bank,
        tap_layers=tap_layers,
        hidden_dim=d,
        device=t_dev,
        dtype=t_dtype,
    )
    dcfg = g4.DFlash2Config(
        hidden_size=d, intermediate_size=128, num_hidden_layers=5,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        vocab_size=vocab, mask_token_id=vocab - 1, block_size=8, sliding_window=64,
        conv_group_size=16, selector_rank=32, selector_top_k=16, num_taps=5,
    )
    # Deliberately test FP32 master weights on drafter_device under --amp-dtype fp16!
    drafter = g4.DFlash2DraftNet(dcfg).to(device=d_dev, dtype=torch.float32)

    seq_len = 48
    train_ids = torch.randint(0, vocab - 1, (8, seq_len))
    train_doms = list(tc.DOMAINS_5) + ["code", "math", "chat"]
    val_ids = torch.randint(0, vocab - 1, (5, seq_len))
    val_doms = list(tc.DOMAINS_5)

    tcfg = tc.CodistillConfig(
        steps=2,
        grad_accum=4,
        seqs_per_sweep=8,
        swift_ratio=0.40,
        seq_len=seq_len,
        teacher_micro_bs=4,
        teacher_top_k=16,
        ndraft_train=3,
        anchors_per_seq=4,
        anchor_stride=8,
        val_anchors_per_seq=4,
        val_anchor_stride=8,
        lr_bb=3e-4,
        lr_fc=5e-4,
        lr_sel=5e-4,
        warmup_steps=1,
        dpace_gamma=2.5,
        rkl_weight=0.25,
        rkl_clip=5.0,
        opd_error_frac=0.70,
        opd_replay_cap=16,
        opd_replay_per_step=2,
        opd_ctx_window=24,
        amp_dtype="fp16",
        bf16=False,
        lm_chunk_tokens=6,
        grad_checkpoint=True,
        eval_every=2,
        save_every=0,
        seed=808,
        wise_alpha_bb=(0.0, 0.5, 1.0),
        wise_alpha_fc=(0.0, 1.0),
        wise_alpha_sel=(1.0,),
    )

    td = Path(tempfile.mkdtemp(prefix="codistill_v100_fp16_"))
    try:
        summary, _, _, _ = tc.run_codistill_training(
            model=drafter,
            teacher=teacher,
            train_ids=train_ids,
            train_domains=train_doms,
            val_ids=val_ids,
            val_domains=val_doms,
            tcfg=tcfg,
            out_dir=td,
            quiet=True,
        )
        assert summary["resolved_amp_dtype"] == "fp16"
        assert summary["grad_scaler_enabled"] is (d_dev.type == "cuda")
        assert summary["teacher_device"] == str(t_dev) and summary["drafter_device"] == str(d_dev)
        if has_cuda:
            assert str(t_dev) != str(d_dev), "Expected distinct teacher_device and drafter_device"
        assert all(math.isfinite(r["loss"]) for r in summary["train_history"])
        # Confirm teacher params never moved off t_dev and drafter stayed FP32 master on d_dev
        assert next(teacher_net.parameters()).device == t_dev
        assert next(drafter.parameters()).device == d_dev and next(drafter.parameters()).dtype == torch.float32
        print(
            f"  [PASS] Test 8: Dual-V100 FP16 + GradScaler ({summary['grad_scaler_enabled']}) + "
            f"split devices (teacher={t_dev} -> drafter={d_dev}) + V100-16GB VRAM gate "
            f"(T={v_v100_cpu_hx['teacher_gpu_vram_gib_est']}/{v_v100_gpu_hx['teacher_gpu_vram_gib_est']} GiB, "
            f"D={v_v100_cpu_hx['drafter_gpu_vram_gib_est']} GiB <= 14.0 GiB) OK!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)
        if has_cuda:
            torch.cuda.empty_cache()


def test_9_swift_ftq1_q4sc_and_fitq_expert_source_copy() -> None:
    """Verify SwiftOverlayBank decodes Wave-12 FTQ1-t4 .q4sc (fmt_id=63) AND FitqOnlineCoResidentTeacher forces expert_source='copy'."""
    rng = np.random.default_rng(909)
    td = Path(tempfile.mkdtemp(prefix="codistill_ftq1_q4sc_"))
    try:
        # 1. Build a mixed .q4sc covering layer 0 (GDN: qkv=FTQ1-t4, z=FTQ1-t4, out=W6_G64) & layer 3 (QSA: q/o=FTQ1-t4, k/v=Q8_G64)
        q4sc_p = td / "swift_v5a_mixed.q4sc"
        entries = []
        ref_hf: Dict[Tuple[int, str, str], np.ndarray] = {}
        cursor = 0
        with open(q4sc_p, "wb") as f:
            for lid, specs in ((0, tc.GDN_PYTORCH_ATTRS), (3, tc.QSA_PYTORCH_ATTRS)):
                for tid, p_attr, c_attr, shape in specs:
                    nr, nc = shape
                    if tid in (swift_io.Q4_TID_GDN_QKV, swift_io.Q4_TID_GDN_GATE, swift_io.Q4_TID_ATTN_Q, swift_io.Q4_TID_ATTN_OUTPUT):
                        tiles = rng.integers(0, 1 << 32, size=(nr // 16, nc // 16, 32), dtype=np.uint64).astype(np.uint32)
                        s_row = rng.uniform(0.01, 0.04, size=(nr,)).astype(np.float16)
                        in_s = rng.integers(0, 256, size=(nc // 8,), dtype=np.uint8)
                        out_s = rng.integers(0, 256, size=(nr // 8,), dtype=np.uint8)
                        blob, aud = swift_io.build_dense_ftq1_t4_blob(
                            tiles, s_row, in_signs_u8=in_s, out_signs_u8=out_s, rot_in=512, rot_out=128,
                        )
                        w_tiled_ref = swift_io.decode_ftq1_blob_f32_np(blob)
                        fmt_id, lmode, swz, fwht, gs, eb = (
                            swift_io.Q4_QT_HVX_FITQ_T4, swift_io.Q4_LAYOUT_HVX_FITQ32, 0, 0, 1, 0
                        )
                    elif tid == swift_io.Q4_TID_SSM_OUT:
                        w_tiled_ref = (rng.standard_normal(shape) * 0.02).astype(np.float32)
                        blob, aud, _ = swift_io.quantize_w6_g64_tile32(w_tiled_ref, apply_sign=False)
                        w_tiled_ref = swift_io.invert_fwht64_np(
                            swift_io.dequant_matrix_w6_g64_tile32(blob, nr, nc, exp_bias=swift_io.Q4_TILE32_EXP_BIAS),
                            apply_sign=False,
                        )
                        fmt_id, lmode, swz, fwht, gs, eb = (
                            swift_io.Q4_QT_HVX_W6_G64, swift_io.Q4_LAYOUT_HVX_TILE32, 5, 64, 64, swift_io.Q4_TILE32_EXP_BIAS
                        )
                    else:
                        w_tiled_ref = (rng.standard_normal(shape) * 0.02).astype(np.float32)
                        blob, aud, _ = swift_io.quantize_q8_g64_tile32(w_tiled_ref, apply_sign=False)
                        w_tiled_ref = swift_io.invert_fwht64_np(
                            swift_io.dequant_matrix_q8_g64_tile32(blob, nr, nc, exp_bias=swift_io.Q4_TILE32_EXP_BIAS),
                            apply_sign=False,
                        )
                        fmt_id, lmode, swz, fwht, gs, eb = (
                            swift_io.Q4_QT_HVX_Q8_G64, swift_io.Q4_LAYOUT_HVX_TILE32, 5, 64, 64, swift_io.Q4_TILE32_EXP_BIAS
                        )
                    aligned = swift_io.align_up(cursor, 128)
                    if aligned > cursor:
                        f.write(b"\x00" * (aligned - cursor))
                        cursor = aligned
                    f.write(blob)
                    entries.append({
                        "tid": tid, "layer": lid, "fmt_id": fmt_id, "layout_mode": lmode, "swizzle_id": swz,
                        "fwht": fwht, "group_size": gs, "scale_exp_bias": eb, "flags": 0,
                        "shape": [nr, nc], "offset": cursor, "nbytes": len(blob), "scale_audit": aud,
                    })
                    cursor += len(blob)
                    ref_hf[(lid, p_attr, c_attr)] = tc.harmony_tiled_to_hf_grouped_gdn(tid, w_tiled_ref)
        Path(str(q4sc_p) + ".json").write_text(json.dumps(entries), encoding="utf-8")

        bank = tc.SwiftOverlayBank.from_source([q4sc_p], store_dtype=torch.float32, layers=[0, 3])
        assert bank.num_matrices == 7, f"Expected 7 loaded Swift matrices, got {bank.num_matrices}"
        max_err = 0.0
        for key, exp_w in ref_hf.items():
            got_w = bank.weights_by_key[key].numpy()
            max_err = max(max_err, float(np.max(np.abs(got_w - exp_w))))
        assert max_err < 1e-5, f"SwiftOverlayBank FTQ1/W6/Q8 .q4sc decode mismatch: {max_err}"

        # 2. Verify FitqOnlineCoResidentTeacher sets arch.expert_source = "copy" (prevents PROT_READ mmap SIGSEGV!)
        import types
        fake_fitq = types.ModuleType("fitq")
        fake_conv = types.ModuleType("fitq.convert")
        fake_arch_mod = types.ModuleType("fitq.convert.arch")
        fake_eval_mod = types.ModuleType("fitq.eval")
        fake_fmt = types.ModuleType("fitq.format")
        fake_rdr = types.ModuleType("fitq.format.reader")

        class _MockArch:
            def __init__(self) -> None:
                self.expert_source = "mmap"  # intentionally starts as unsafe PROT_READ mmap!
                self.n_layers = 1
                self.W = 16
            def run_layer(self, layer, l_idx, x_in, id_in):
                return x_in

        created_archs: List[_MockArch] = []
        def _mock_load_arch(model_dir, device=None, dtype=None):
            a = _MockArch()
            created_archs.append(a)
            return a

        class _MockHx:
            def __init__(self, path, device="cpu") -> None:
                self.device = device
            def linear_names(self):
                return {}
            def close(self):
                pass

        fake_arch_mod.load_arch = _mock_load_arch  # type: ignore[attr-defined]
        fake_eval_mod._apply_hx_layer = lambda *a, **k: None  # type: ignore[attr-defined]
        fake_rdr.HxFile = _MockHx  # type: ignore[attr-defined]

        saved_mods = {
            k: sys.modules.get(k)
            for k in ("fitq", "fitq.convert", "fitq.convert.arch", "fitq.eval", "fitq.format", "fitq.format.reader")
        }
        orig_load_emb = g4.load_target_embed_and_lm_head
        try:
            sys.modules["fitq"] = fake_fitq
            sys.modules["fitq.convert"] = fake_conv
            sys.modules["fitq.convert.arch"] = fake_arch_mod
            sys.modules["fitq.eval"] = fake_eval_mod
            sys.modules["fitq.format"] = fake_fmt
            sys.modules["fitq.format.reader"] = fake_rdr
            g4.load_target_embed_and_lm_head = lambda *_a, **_k: (torch.zeros(16, 16), torch.zeros(16, 16))

            t_obj = tc.FitqOnlineCoResidentTeacher(
                fitq_repo_dir=td,
                model_dir=td,
                fitq_model_dir=td,
                swift_bank=None,
                device=torch.device("cpu"),
                dtype=torch.float32,
                hx_device=torch.device("cpu"),
                hidden_dim=16,
            )
            try:
                assert len(created_archs) == 1
                assert t_obj.arch.expert_source == "copy", (
                    f"Expected arch.expert_source='copy', got {t_obj.arch.expert_source!r}"
                )
                assert t_obj.hx.device == "cpu"
            finally:
                t_obj.close()
        finally:
            g4.load_target_embed_and_lm_head = orig_load_emb
            for k, old_v in saved_mods.items():
                if old_v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old_v

        print(
            f"  [PASS] Test 9: SwiftOverlayBank mixed FTQ1-t4/W6/Q8 .q4sc decode (7 mats, max_err={max_err:.2e}) "
            f"+ FitqOnlineCoResidentTeacher arch.expert_source='copy' guard OK!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def test_10_ram_cache_1sweep_a8_memo_and_hidden_dump() -> None:
    """Verify #994: per-layer clear_a8_memo + LayerPrefetcher + ple_ctx + 1-sweep --cache-teacher-ram + --dump-final-hidden."""
    import contextlib
    import types

    td = Path(tempfile.mkdtemp(prefix="codistill_t10_"))
    try:
        # 1. Verify FitqOnlineCoResidentTeacher uses clear_a8_memo, LayerPrefetcher, ple_ctx, release_trunk_weights & dump_final_hidden
        events: Dict[str, int] = {"clear_a8": 0, "prefetch0": 0, "builds": 0, "pf_close": 0, "ple_enter": 0, "hx_close": 0}

        fake_fitq = types.ModuleType("fitq")
        fake_conv = types.ModuleType("fitq.convert")
        fake_a8 = types.ModuleType("fitq.convert.a8")
        fake_runner = types.ModuleType("fitq.convert.runner")
        fake_arch_mod = types.ModuleType("fitq.convert.arch")
        fake_eval_mod = types.ModuleType("fitq.eval")
        fake_fmt = types.ModuleType("fitq.format")
        fake_rdr = types.ModuleType("fitq.format.reader")

        def _mock_clear_a8() -> None:
            events["clear_a8"] += 1

        class _MockPrefetcher:
            def __init__(self, arch, read_threads=4, thread_prefix=""):
                self.arch = arch
            def prefetch(self, l_idx: int) -> None:
                if l_idx == 0:
                    events["prefetch0"] += 1
            def build(self, l_idx: int, nxt=None):
                events["builds"] += 1
                return self.arch.build_layer(l_idx, raw=None)
            def close(self) -> None:
                events["pf_close"] += 1

        @contextlib.contextmanager
        def _mock_ple_ctx(_arch, _layers, *_ids):
            events["ple_enter"] += 1
            yield

        class _MockLayer(nn.Module):
            def __init__(self, d: int) -> None:
                super().__init__()
                self.linear_attn = _MockGDNBlock(d)
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 0.1 * self.linear_attn(x)

        class _MockFitqArch:
            def __init__(self) -> None:
                self.expert_source = "copy"
                self.n_layers = 4
                self.W = 16
            def embed(self, ids: torch.Tensor) -> torch.Tensor:
                return torch.randn(ids.shape[0], ids.shape[1], 16)
            def read_layer(self, l_idx: int):
                return None
            def build_layer(self, l_idx: int, raw=None):
                return _MockLayer(16)
            def run_layer(self, layer: nn.Module, l_idx: int, x_in: torch.Tensor, id_in: torch.Tensor) -> torch.Tensor:
                return layer(x_in)
            def final(self, h: torch.Tensor) -> torch.Tensor:
                return h

        class _MockHx2:
            def __init__(self, path, device="cpu") -> None:
                self.device = device
            def linear_names(self):
                return {}
            def close(self) -> None:
                events["hx_close"] += 1

        fake_a8.clear_a8_memo = _mock_clear_a8  # type: ignore[attr-defined]
        fake_runner.LayerPrefetcher = _MockPrefetcher  # type: ignore[attr-defined]
        fake_runner.ple_ctx = _mock_ple_ctx  # type: ignore[attr-defined]
        fake_runner.free_cuda_mem = lambda *_a, **_k: None  # type: ignore[attr-defined]
        fake_arch_mod.load_arch = lambda *_a, **_k: _MockFitqArch()  # type: ignore[attr-defined]
        fake_eval_mod._apply_hx_layer = lambda *_a, **_k: None  # type: ignore[attr-defined]
        fake_rdr.HxFile = _MockHx2  # type: ignore[attr-defined]

        mod_keys = (
            "fitq", "fitq.convert", "fitq.convert.a8", "fitq.convert.runner",
            "fitq.convert.arch", "fitq.eval", "fitq.format", "fitq.format.reader",
        )
        saved_mods = {k: sys.modules.get(k) for k in mod_keys}
        orig_load_emb = g4.load_target_embed_and_lm_head
        try:
            sys.modules["fitq"] = fake_fitq
            sys.modules["fitq.convert"] = fake_conv
            sys.modules["fitq.convert.a8"] = fake_a8
            sys.modules["fitq.convert.runner"] = fake_runner
            sys.modules["fitq.convert.arch"] = fake_arch_mod
            sys.modules["fitq.eval"] = fake_eval_mod
            sys.modules["fitq.format"] = fake_fmt
            sys.modules["fitq.format.reader"] = fake_rdr
            g4.load_target_embed_and_lm_head = lambda *_a, **_k: (torch.randn(64, 16), torch.randn(64, 16))

            t_fitq = tc.FitqOnlineCoResidentTeacher(
                fitq_repo_dir=td, model_dir=td, fitq_model_dir=td,
                swift_bank=None, device=torch.device("cpu"), dtype=torch.float32,
                hx_device=torch.device("cpu"), tap_layers=(1, 2), hidden_dim=16,
            )
            dump_fitq_pt = td / "fitq_base_hidden.pt"
            batch_f = t_fitq.generate_batch(
                torch.randint(0, 60, (4, 8)), ["code"] * 4, ["base"] * 4,
                top_k=8, micro_bs=2, dump_final_hidden=dump_fitq_pt, dump_final_hidden_count=12,
            )
            assert batch_f.taps.shape == (4, 8, 32)
            assert events["prefetch0"] == 1 and events["builds"] == 4 and events["pf_close"] == 1
            assert events["ple_enter"] == 4 and events["clear_a8"] >= 8
            d_obj = torch.load(str(dump_fitq_pt), map_location="cpu", weights_only=False)
            assert d_obj["source"] == "v5a_base_final" and tuple(d_obj["hidden"].shape) == (12, 16)
            assert d_obj["hidden"].dtype == torch.float32 and torch.isfinite(d_obj["hidden"]).all()
            t_fitq.release_trunk_weights()
            assert events["hx_close"] == 1 and t_fitq.hx is None and t_fitq.arch is None
            # embed_tokens & lm_head_weight MUST remain usable after release_trunk_weights!
            assert tuple(t_fitq.embed_tokens([1, 2], torch.device("cpu"), torch.float32).shape) == (2, 16)
            assert tuple(t_fitq.lm_head_weight(torch.device("cpu"), torch.float32).shape) == (64, 16)
            t_fitq.close()
        finally:
            g4.load_target_embed_and_lm_head = orig_load_emb
            for k, old_v in saved_mods.items():
                if old_v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old_v

        # 2. End-to-end --cache-teacher-ram (EXACTLY 1 sweep!) + --dump-final-hidden + 2D WiSE-FT + Q4D export
        torch.manual_seed(1010)
        # Valid Hexagon TILE32 alignment dims (N%32==0, K%512==0, selector_rank%256==0)
        d_cfg = g4.DFlash2Config(
            hidden_size=512, intermediate_size=512, num_hidden_layers=5,
            num_attention_heads=4, num_key_value_heads=2, head_dim=128,
            vocab_size=512, mask_token_id=511, block_size=8, sliding_window=64,
            conv_group_size=16, selector_rank=256, selector_top_k=16, num_taps=5,
        )
        drafter = g4.DFlash2DraftNet(d_cfg)
        with torch.no_grad():
            for p in drafter.parameters():
                if p.ndim >= 2:
                    p.normal_(0.0, 0.03)
                else:
                    p.fill_(1.0)
        t_net = _MockHybridTeacherNet(vocab=512, d=512, n_layers=8)
        s_bank = _build_mock_swift_bank(t_net)

        class _CountingTeacher(tc.ModuleOnlineCoResidentTeacher):
            def __init__(self, *a, **k) -> None:
                super().__init__(*a, **k)
                self.gen_calls = 0
                self.release_calls = 0
            def generate_batch(self, *a, **k) -> tc.OnlineTeacherBatch:
                self.gen_calls += 1
                return super().generate_batch(*a, **k)
            def release_trunk_weights(self) -> None:
                self.release_calls += 1

        c_teacher = _CountingTeacher(
            t_net,
            embed_weight=t_net.embed.weight.detach(),
            lm_head_weight=t_net.lm_head.weight.detach(),
            layers_attr=t_net.layers,
            forward_fn=t_net.run_with_taps,
            swift_bank=s_bank,
            tap_layers=(1, 2, 3, 4, 5),
            hidden_dim=512,
            device=torch.device("cpu"),
        )
        dump_pt = td / "v5a_base_final_hidden.pt"
        tr_ids = torch.randint(0, 500, (6, 20), dtype=torch.long)
        va_ids = torch.randint(0, 500, (4, 20), dtype=torch.long)
        tcfg = tc.CodistillConfig(
            steps=2, grad_accum=2, seqs_per_sweep=4, swift_ratio=0.5,
            seq_len=20, teacher_micro_bs=4, teacher_top_k=16, ndraft_train=3,
            anchors_per_seq=2, anchor_stride=4, val_anchors_per_seq=2, val_anchor_stride=6,
            opd_replay_per_step=1, opd_replay_cap=8, amp_dtype="fp32", bf16=False,
            eval_every=2, save_every=0,
            wise_alpha_bb=(0.0, 1.0), wise_alpha_fc=(0.0, 1.0), wise_alpha_sel=(1.0,),
            cache_teacher_ram=True, dump_final_hidden=str(dump_pt), dump_final_hidden_count=32,
        )
        summary, val_b, val_s, _ = tc.run_codistill_training(
            model=drafter, teacher=c_teacher,
            train_ids=tr_ids, train_domains=["code", "math", "reasoning", "chat", "agentic", "code"],
            val_ids=va_ids, val_domains=["code", "math", "chat", "agentic"],
            tcfg=tcfg, out_dir=td / "out", quiet=True,
        )
        assert c_teacher.gen_calls == 1, f"Expected EXACTLY 1 teacher sweep in --cache-teacher-ram, got {c_teacher.gen_calls}"
        assert c_teacher.release_calls == 1, f"Expected release_trunk_weights() called once, got {c_teacher.release_calls}"
        assert len(summary["train_history"]) == 2
        h_obj = torch.load(str(dump_pt), map_location="cpu", weights_only=False)
        assert h_obj["source"] == "v5a_base_final" and tuple(h_obj["hidden"].shape) == (32, 512)
        assert h_obj["hidden"].dtype == torch.float32 and torch.isfinite(h_obj["hidden"]).all()

        q4d_out = td / "ram_cache_w4q8.q4d"
        exp = tc.export_codistilled_q4d(
            drafter, out_w4q8_path=q4d_out, out_w3_gate_path=None,
            val_base=val_b, val_swift=val_s,
            embed_fn=lambda toks: c_teacher.embed_tokens(toks, torch.device("cpu"), torch.float32),
            lm_head_w=c_teacher.lm_head_weight(torch.device("cpu"), torch.float32),
            device=torch.device("cpu"), verify_readback=True,
        )
        assert q4d_out.is_file() and exp["w4q8"]["readback"]["status"] == "PASS"
        assert exp["w4q8"]["readback"]["tensors_verified"] == 81
        print(
            f"  [PASS] Test 10: #994 Fitq clear_a8_memo ({events['clear_a8']}x) + LayerPrefetcher + ple_ctx "
            f"+ 1-sweep --cache-teacher-ram (gen_calls=1, release=1) + --dump-final-hidden (32x512 FP32) + Q4D export OK!"
        )
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    t0 = time.perf_counter()
    print("[DRY-RUN] Running hw_quant/dflash2_v5/test_codistill_dryrun.py (10 suites) ...", flush=True)
    test_1_dpace_and_adaflash()
    test_2_swift_vhead_and_inplace_swap()
    test_3_grad_checkpoint_parity()
    test_4_draft_opd_replay()
    test_5_end_to_end_codistill_and_wise_ft()
    test_6_q4d_export_hook_w4q8_and_w3()
    test_7_chunked_lm_backward_parity()
    test_8_dual_v100_fp16_gradscaler_and_split_devices()
    test_9_swift_ftq1_q4sc_and_fitq_expert_source_copy()
    test_10_ram_cache_1sweep_a8_memo_and_hidden_dump()
    print(f"[PASS] ALL 10 DRY-RUN SUITES PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
