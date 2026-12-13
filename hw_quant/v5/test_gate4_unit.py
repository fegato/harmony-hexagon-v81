#!/usr/bin/env python3
"""
test_gate4_unit.py — Fast Local CPU Unit Test Suite for `gate4_dflash2_v5_ceiling.py`.

Verifies (zero network, zero GPU required, < 5s on CPU):
  1. 5-layer mini-DFlash2 81-tensor HF export/reload parity, KV-cached forward, &
     hook-based `block_input` tap extraction across `[20, 24, 28, 32, 36]`.
  2. Top-K trimmed draft vocab lossless bidirectional remapping (`32K -> 248K` and
     mini `128 -> 512`), special/byte coverage, & exact acceptance retention.
  3. Exact Harmony `FWHT-64` + `W4_G64` / `W3_G64` RTN & Cholesky GPTQ + clean-room
     `GSQ` (`arXiv:2604.18556`) Gumbel-Softmax coordinate refinement monotonicity
     (`loss_after <= loss_before`) and discrete `q in {0..7}` integrity.
  4. Full 5-layer drafter quantization sweep (`w4_g64_rtn`, `w3_g64_rtn`,
     `w3_g64_gptq`, `w3_g64_gsq`) with real activation Grams collected by hooks.
  5. Exact decoupled `OceanZ` WiSE-FT (`lambda_bb=0.74`, `lambda_sel=1.0`) blend math
     & end-to-end `train_wise_ft_on_taps` loss decrease + acceptance gain.
  6. Exact V5-Gate-4 packed MiB size accounting (`W4` vs `W3` vs `32K` trimmed vocab).

Usage:
  python3 hw_quant/v5/test_gate4_unit.py
  pytest hw_quant/v5/test_gate4_unit.py -v

SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import gate4_dflash2_v5_ceiling as g4  # noqa: E402


def _make_mini_cfg() -> g4.DFlash2Config:
    """Compact 5-layer DFlash2 config with exact `64`-aligned dims for FWHT-64 & G=64 tests."""
    return g4.DFlash2Config(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=5,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=512,
        mask_token_id=509,
        block_size=8,
        sliding_window=64,
        rope_theta=1.0e7,
        rms_norm_eps=1e-6,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=64,
        selector_top_k=16,
        num_taps=5,
        use_gemma_norm=False,
    )


def _init_mini_model(cfg: g4.DFlash2Config, seed: int = 1234) -> g4.DFlash2DraftNet:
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
    return m


class _MockLinearAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(d, d * 2, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.in_proj_qkv(hidden_states)[..., : hidden_states.shape[-1]]


class _MockQwen4GDNLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear_attn = _MockLinearAttn(d)

    def forward(self, x_hc_4stream: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Simulate HC read reducing 4 streams -> block_input [B, S, d]
        block_in = x_hc_4stream.reshape(x_hc_4stream.shape[0], x_hc_4stream.shape[1], 4, -1).mean(dim=2)
        y = self.linear_attn(block_in)
        return y, block_in


def test_mini_dflash2_81_tensor_naming_and_forward() -> None:
    cfg = _make_mini_cfg()
    model = _init_mini_model(cfg, seed=101)

    # 1. Exact 81-tensor HF safetensors export + reload round-trip
    hf_sd = model.export_hf_state_dict(dtype=torch.float32)
    assert len(hf_sd) == 81, f"Expected 81 canonical DFlash2 tensors, got {len(hf_sd)}"
    assert "fc.weight" in hf_sd and "hidden_norm.weight" in hf_sd and "norm.weight" in hf_sd
    assert "candidate_selector.predecessor_codebook" in hf_sd
    assert "candidate_selector.successor_codebook" in hf_sd

    model2 = g4.DFlash2DraftNet(cfg)
    model2.load_hf_state_dict(hf_sd)
    for k in model.state_dict():
        err = (model.state_dict()[k] - model2.state_dict()[k]).abs().max().item()
        assert err == 0.0, f"Reload mismatch on {k}: {err}"

    # 2. Exact 46 backbone quantizable linear modules (fc + 5 layers x 9 linears)
    lin_names = g4.backbone_linear_module_names(model)
    assert len(lin_names) == 46, f"Expected 46 quantizable backbone linears, got {len(lin_names)}"

    # 3. Precomputed KV forward matches fresh single-anchor pass & produces valid draft tokens
    torch.manual_seed(202)
    S = 40
    taps = torch.randn(S, cfg.num_taps * cfg.hidden_size)
    emb_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1
    pos = 24
    anchor_tok = 42
    blk_toks = [anchor_tok] + [cfg.mask_token_id] * (cfg.block_size - 1)
    blk_embs = emb_w[torch.tensor(blk_toks)]

    kvs_full = model.precompute_ctx_kv(taps)
    fn_cached = model.forward_block_from_kv(kvs_full, pos, blk_embs, ndraft=7)

    kvs_prefix = model.precompute_ctx_kv(taps[:pos])
    fn_fresh = model.forward_block_from_kv(kvs_prefix, pos, blk_embs, ndraft=7)
    assert (fn_cached - fn_fresh).abs().max().item() < 1e-5
    assert fn_cached.shape == (7, cfg.hidden_size) and torch.isfinite(fn_cached).all()

    logits = fn_cached @ lm_w.T
    drafts = model.select_draft_tokens(fn_cached, logits, anchor_tok)
    assert len(drafts) == 7 and all(0 <= t < cfg.vocab_size for t in drafts)

    # 4. Hook-based block_input tap extraction across 5 mock layers [20, 24, 28, 32, 36]
    d = 128
    x4 = torch.randn(2, 16, 4 * d)
    for lid in g4.TAP_LAYERS_0BASED:
        layer = _MockQwen4GDNLayer(d)
        captured: List[torch.Tensor] = []
        h = g4.attach_block_input_tap_hook(layer, captured, store_dtype=torch.float32, hidden_dim=d)
        try:
            _, expected_blk_in = layer(x4)
        finally:
            h.remove()
        assert len(captured) == 1
        assert torch.allclose(captured[0], expected_blk_in, atol=1e-6), f"Hook mismatch on L{lid}"


def test_trimmed_vocab_lossless_remapping_and_eval() -> None:
    # 1. Production-scale 32,768 -> 248,320 lossless bijection & special-token preservation
    t2f_prod, f2t_prod = g4.build_trimmed_vocab_ids(
        g4.DFLASH2_FULL_VOCAB,
        g4.DFLASH2_TRIM_VOCAB,
        must_include_ids=[g4.DFLASH2_MASK_TOKEN_ID, 248044, 248045],
    )
    assert t2f_prod.shape == (g4.DFLASH2_TRIM_VOCAB,)
    assert f2t_prod.shape == (g4.DFLASH2_FULL_VOCAB,)
    assert int(torch.unique(t2f_prod).numel()) == g4.DFLASH2_TRIM_VOCAB
    # Round-trip bijection on every retained entry
    assert torch.equal(f2t_prod[t2f_prod], torch.arange(g4.DFLASH2_TRIM_VOCAB, dtype=torch.long))
    # Byte/ASCII [0..255] + special tokens guaranteed present
    assert (f2t_prod[:256] >= 0).all()
    for sp in (g4.DFLASH2_MASK_TOKEN_ID, 248044, 248045):
        assert int(f2t_prod[sp].item()) >= 0
        assert int(t2f_prod[f2t_prod[sp]].item()) == sp

    # 2. Calibration-frequency ranking + exact lossless draft match when targets live in trimmed set
    cfg = _make_mini_cfg()
    model = _init_mini_model(cfg, seed=303)
    counts = np.zeros(cfg.vocab_size, dtype=np.int64)
    # Put high calibration counts on [260..323] so trimmed 128 includes [0..255]? No, 128 < 256 so test 300!
    counts[300:340] = 1000
    t2f, f2t = g4.build_trimmed_vocab_ids(cfg.vocab_size, 300, calib_token_counts=counts, must_include_ids=[509])
    assert t2f.shape == (300,)
    assert (f2t[300:340] >= 0).all() and int(f2t[509].item()) >= 0

    # Construct lm_head where top tokens are strictly inside t2f -> 248K and 32K drafts MUST be bit-identical!
    torch.manual_seed(404)
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.01
    # Boost rows inside t2f so top-16 candidates are 100% inside trimmed set
    lm_w[t2f[:32]] *= 15.0
    emb_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1
    taps = torch.randn(48, cfg.num_taps * cfg.hidden_size)
    inp_ids = torch.randint(0, 256, (48,), dtype=torch.long)
    # Measure drafts under full vocab vs trimmed vocab
    kvs = model.precompute_ctx_kv(taps)
    fn = model.forward_block_from_kv(kvs, 32, emb_w[torch.tensor([int(inp_ids[32])] + [cfg.mask_token_id] * 7)], ndraft=7)
    full_logits = fn @ lm_w.T
    trim_logits = fn @ lm_w[t2f].T
    dr_full = model.select_draft_tokens(fn, full_logits, int(inp_ids[32]), trim_to_full=None)
    dr_trim = model.select_draft_tokens(fn, trim_logits, int(inp_ids[32]), trim_to_full=t2f)
    assert dr_full == dr_trim, f"Trimmed vocab diverged on in-vocab targets: {dr_full} vs {dr_trim}"


def test_fwht64_w4_w3_rtn_gptq_and_gsq_monotonicity() -> None:
    torch.manual_seed(505)
    M, K = 128, 256
    W = torch.randn(M, K) * 0.08
    # Correlated realistic activation Gram H = X^T X with skewed channel spectrum
    ch_s = torch.exp(torch.linspace(-1.5, 1.5, K))
    X = torch.randn(512, K) * ch_s.unsqueeze(0)
    H = (X.T @ X) / 512.0

    # 1. FWHT-64 exact orthogonality & Gram rotation invariance
    W_rot = g4.apply_fwht_cols(W, 64)
    W_back = g4.apply_fwht_cols(W_rot, 64)
    assert (W - W_back).abs().max().item() < 1e-5
    H_rot = g4.rotate_gram_fwht(H, 64)
    mse_orig = g4.gram_weighted_mse(W, W * 0.9, H)
    mse_rot = g4.gram_weighted_mse(W_rot, W_rot * 0.9, H_rot)
    assert abs(mse_orig - mse_rot) / max(mse_orig, 1e-12) < 1e-4

    # 2. W4 RTN vs W3 RTN vs W3 GPTQ vs W3 GSQ
    w4_hat, q4, d4 = g4.quant_dequant_midriser_rtn(W_rot, bits=4)
    w3_rtn, q3_r, d3_r = g4.quant_dequant_midriser_rtn(W_rot, bits=3)
    w3_gptq, q3_g, d3_g = g4.quant_dequant_midriser_gptq(W_rot, H_rot, bits=3)
    w3_gsq, q3_s, d3_s, gstat = g4.quant_dequant_gsq_w3_g64(W_rot, H_rot, bits=3, steps=45, row_chunk=64)

    for t in (w4_hat, w3_rtn, w3_gptq, w3_gsq, d4, d3_r, d3_g, d3_s):
        assert torch.isfinite(t).all()

    # Exact discrete code validity q in {0..7}
    assert ((q3_s >= 0.0) & (q3_s <= 7.0) & (q3_s == torch.round(q3_s))).all()

    loss_w4 = g4.gram_weighted_mse(W_rot, w4_hat, H_rot)
    loss_w3_rtn = g4.gram_weighted_mse(W_rot, w3_rtn, H_rot)
    loss_w3_gptq = g4.gram_weighted_mse(W_rot, w3_gptq, H_rot)
    loss_w3_gsq = g4.gram_weighted_mse(W_rot, w3_gsq, H_rot)

    assert loss_w4 < loss_w3_rtn, f"Expected W4 < W3 RTN: {loss_w4} vs {loss_w3_rtn}"
    assert loss_w3_gptq < loss_w3_rtn, f"Expected W3 GPTQ < W3 RTN: {loss_w3_gptq} vs {loss_w3_rtn}"
    assert loss_w3_gsq <= loss_w3_gptq + 1e-12, f"GSQ violated monotonicity: {loss_w3_gsq} > {loss_w3_gptq}"
    assert gstat["loss_after_gsq"] <= gstat["loss_before_gptq"] + 1e-12
    assert gstat["rel_reduction_pct"] >= 0.0


def test_quantize_drafter_clone_all_4_methods() -> None:
    cfg = _make_mini_cfg()
    model = _init_mini_model(cfg, seed=606)
    torch.manual_seed(607)
    emb_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.1
    taps = [torch.randn(48, cfg.num_taps * cfg.hidden_size) for _ in range(2)]
    ids = [torch.randint(0, 256, (48,), dtype=torch.long) for _ in range(2)]
    tgts = [torch.randint(0, 256, (48,), dtype=torch.long) for _ in range(2)]
    anchors = [[(24, int(ids[i][24].item())), (32, int(ids[i][32].item()))] for i in range(2)]

    def embed_fn(toks: List[int]) -> torch.Tensor:
        return emb_w[torch.tensor(toks, dtype=torch.long)]

    grams = g4.collect_drafter_activation_grams(model, taps, anchors, embed_fn, max_anchors_per_seq=4)
    assert len(grams) == 46, f"Expected 46 Grams, got {len(grams)}"

    sqnrs = {}
    for method in ("w4_g64_rtn", "w3_g64_rtn", "w3_g64_gptq", "w3_g64_gsq"):
        qmod, qinfo = g4.quantize_drafter_clone(model, method, grams=grams, gsq_steps=16)
        assert qinfo["n_linear_quantized"] == 46
        sqnrs[method] = qinfo["sqnr_mean_db"]
        ev, _ = g4.evaluate_drafter_on_taps(
            qmod, taps, ids, tgts, ["code", "math"], embed_fn, lm_w, anchor_stride=8, anchor_min_pos=16
        )
        assert ev["n_blocks"] > 0 and 1.0 <= ev["al_k4"] <= 4.0 and 1.0 <= ev["al_k8"] <= 8.0
        if method == "w3_g64_gsq":
            assert qinfo["gsq_min_mse_reduction_pct"] >= 0.0
    assert sqnrs["w4_g64_rtn"] > sqnrs["w3_g64_rtn"]


def test_decoupled_wise_ft_blend_and_training() -> None:
    cfg = _make_mini_cfg()
    model = _init_mini_model(cfg, seed=707)
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Perturb every parameter deterministically to verify exact decoupled WiSE-FT blend math
    ft_sd = {k: v.detach().clone() + 0.25 for k, v in init_sd.items()}
    blended = g4.apply_decoupled_wise_ft(init_sd, ft_sd, lambda_bb=0.74, lambda_sel=1.0)
    for k, w_b in blended.items():
        if g4.is_selector_key(k):
            expected = ft_sd[k]
        else:
            expected = 0.26 * init_sd[k] + 0.74 * ft_sd[k]
        err = (w_b - expected).abs().max().item()
        assert err < 1e-6, f"WiSE-FT blend mismatch on {k}: err={err}"

    # End-to-end mini WiSE-FT training on synthetic learnable quantized taps -> loss drops & AL rises!
    torch.manual_seed(708)
    emb_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.15
    lm_w = torch.randn(cfg.vocab_size, cfg.hidden_size) * 0.15
    taps = [torch.randn(40, cfg.num_taps * cfg.hidden_size) for _ in range(3)]
    # Deterministic repeating token targets so 5L drafter + selector can clearly learn them
    ids = [torch.tensor([(i * 7 + t) % 32 for t in range(40)], dtype=torch.long) for i in range(3)]
    tgts = [torch.tensor([(i * 7 + t + 1) % 32 for t in range(40)], dtype=torch.long) for i in range(3)]
    top_ids = []
    top_lgs = []
    for i in range(3):
        ti = torch.arange(16, dtype=torch.int32).view(1, 16).repeat(40, 1)
        ti[:, 0] = tgts[i].to(torch.int32)
        tl = torch.zeros((40, 16), dtype=torch.float16)
        tl[:, 0] = 6.0
        top_ids.append(ti)
        top_lgs.append(tl)

    def embed_fn(toks: List[int]) -> torch.Tensor:
        return emb_w[torch.tensor(toks, dtype=torch.long)]

    m_before, _ = g4.evaluate_drafter_on_taps(
        model, taps, ids, tgts, ["code", "math", "prose"], embed_fn, lm_w,
        anchor_stride=8, anchor_min_pos=16, max_anchors_per_seq=4,
    )
    t_stats = g4.train_wise_ft_on_taps(
        model, [0, 1, 2], taps, ids, tgts, top_ids, top_lgs, embed_fn, lm_w,
        epochs=4, lr_bb=1e-3, lr_sel=5e-3, ndraft_train=3, anchors_per_seq=4, anchor_stride=8,
    )
    assert t_stats["steps"] == 12
    assert t_stats["loss_last"] < t_stats["loss_first"], (
        f"WiSE-FT training did not reduce loss: {t_stats['loss_first']} -> {t_stats['loss_last']}"
    )

    ft_trained_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    blended_sd = g4.apply_decoupled_wise_ft(init_sd, ft_trained_sd, lambda_bb=0.74, lambda_sel=1.0)
    model.load_state_dict(blended_sd, strict=True)
    m_after, _ = g4.evaluate_drafter_on_taps(
        model, taps, ids, tgts, ["code", "math", "prose"], embed_fn, lm_w,
        anchor_stride=8, anchor_min_pos=16, max_anchors_per_seq=4,
    )
    assert m_after["al_k4"] >= m_before["al_k4"], (
        f"WiSE-FT blended AL(K=4) regressed on learnable task: {m_before['al_k4']} -> {m_after['al_k4']}"
    )


def test_packed_size_accounting_v5_gate4() -> None:
    cfg = g4.DFlash2Config()  # real Qwen4-35B-A3B DFlash2 geometry
    s_w4_248 = g4.estimate_packed_q4d_mib(cfg, backbone_bits=4, draft_vocab_size=248320, include_draft_lm_head_w4=False)
    s_w4_32 = g4.estimate_packed_q4d_mib(cfg, backbone_bits=4, draft_vocab_size=32768, include_draft_lm_head_w4=True)
    s_w3_32 = g4.estimate_packed_q4d_mib(cfg, backbone_bits=3, draft_vocab_size=32768, include_draft_lm_head_w4=True)

    # Full 248K W4+Q8 Q4DF matches live ~262 MiB (~275 MB)
    assert 255.0 <= s_w4_248["q4d_without_lm_head_mib"] <= 270.0
    # V5 W4 + 32K trimmed vocab + 32K W4 draft lm_head fits cleanly under 212 MiB Gate-4 bar!
    assert s_w4_32["total_v5_resident_mib"] <= g4.GATE4_MAX_FILE_MIB
    # GSQ W3 + 32K trimmed vocab saves >30 MiB on backbone (~156 MiB total)
    assert s_w3_32["total_v5_resident_mib"] < s_w4_32["total_v5_resident_mib"] - 30.0
    assert s_w4_32["backbone_mib"] / s_w3_32["backbone_mib"] > 1.30


def main() -> int:
    tests = [
        test_mini_dflash2_81_tensor_naming_and_forward,
        test_trimmed_vocab_lossless_remapping_and_eval,
        test_fwht64_w4_w3_rtn_gptq_and_gsq_monotonicity,
        test_quantize_drafter_clone_all_4_methods,
        test_decoupled_wise_ft_blend_and_training,
        test_packed_size_accounting_v5_gate4,
    ]
    t0 = time.perf_counter()
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"  [PASS] {fn.__name__} ({time.perf_counter() - ts:.2f}s)")
    print(f"ALL {len(tests)}/{len(tests)} V5-Gate-4 unit tests PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
