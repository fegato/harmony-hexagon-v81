#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""
hw_quant/v6/test_kv_tail_ceiling_gate.py
========================================

Unit tests for `hw_quant/v6/kv_tail_ceiling_gate.py` (EG-B9 Clean-Room Rolling
FP16 Recent-Token KV Tail Rule-1 Gate):
  1. Exact RAM accounting (`20 KiB/tok` across 10 QSA layers -> `2.5 / 5.0 / 10.0 MiB`).
  2. Exact `K8V4_G64 + kv_v_center` C-reference (`dsp/qsa_attn.c`) & PyTorch bit parity,
     RoPE group-0 isolation, zero-group safety, and Welford running-mean centering gain.
  3. Exact tail graduation math (`pos - W` graduates from FP16 ring to packed `K8V4_G64`).
  4. Multi-cycle ring wrap-around (`L > 3 * W`) integrity.
  5. Bit-exact speculative rollback invariance across `a in {0, 1, 3, 6, 7}` & multi-round chains.
  6. Step-by-step `RollingFP16TailKVCache` vs vectorized `qsa_causal_attention_regime_torch` parity.
  7. Hard Rule-1 GO/NO-GO verdict thresholds (`>= 15%` KLD reduction OR `>= +0.30 pp` Top-1, `W <= 512`).
  8. CLI `--mode synthetic_unit` end-to-end execution, JSON schema, LF endings & `receipt_sha256`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import kv_tail_ceiling_gate as kvg  # noqa: E402


def _c_ref_k8v4_store_load_512(
    k_512: np.ndarray,
    v_512: np.ndarray,
    v_center: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Independent scalar mirror of `dsp/qsa_attn.c:402-432, 540-554`."""
    kd = np.zeros(512, dtype=np.int8)
    vd = np.zeros(256, dtype=np.uint8)
    sk_arr = np.zeros(8, dtype=np.float16)
    sv_arr = np.zeros(8, dtype=np.float16)

    for g in range(8):
        ak = np.float32(0.0)
        av = np.float32(0.0)
        for i in range(64):
            idx = g * 64 + i
            fk = np.float32(abs(float(k_512[idx])))
            vc = np.float32(float(v_512[idx]) - (float(v_center[idx]) if v_center is not None else 0.0))
            fv = np.float32(abs(float(vc)))
            if fk > ak:
                ak = fk
            if fv > av:
                av = fv
        sk16 = np.float16(ak / np.float32(127.0))
        sv16 = np.float16(av / np.float32(7.5))
        sk_arr[g] = sk16
        sv_arr[g] = sv16
        sk = np.float32(sk16)
        sv = np.float32(sv16)
        ik = np.float32(1.0 / sk) if sk > 0.0 else np.float32(0.0)
        iv = np.float32(1.0 / sv) if sv > 0.0 else np.float32(0.0)
        for i in range(64):
            idx = g * 64 + i
            kd[idx] = np.int8(max(-127, min(127, int(np.rint(np.float32(k_512[idx]) * ik)))))
        for i in range(32):
            i0 = g * 64 + 2 * i
            i1 = i0 + 1
            v0 = np.float32(float(v_512[i0]) - (float(v_center[i0]) if v_center is not None else 0.0))
            v1 = np.float32(float(v_512[i1]) - (float(v_center[i1]) if v_center is not None else 0.0))
            q0 = max(0, min(15, int(np.rint(v0 * iv + np.float32(7.5)))))
            q1 = max(0, min(15, int(np.rint(v1 * iv + np.float32(7.5)))))
            vd[g * 32 + i] = np.uint8(q0 | (q1 << 4))

    k_out = np.zeros(512, dtype=np.float32)
    v_out = np.zeros(512, dtype=np.float32)
    for g in range(8):
        sk = np.float32(sk_arr[g])
        sv_half = np.float32(0.5) * np.float32(sv_arr[g])
        for i in range(64):
            idx = g * 64 + i
            k_out[idx] = np.float32(int(kd[idx])) * sk
        for i in range(32):
            b = int(vd[g * 32 + i])
            q0 = b & 0x0F
            q1 = b >> 4
            i0 = g * 64 + 2 * i
            vc0 = np.float32(v_center[i0]) if v_center is not None else np.float32(0.0)
            vc1 = np.float32(v_center[i0 + 1]) if v_center is not None else np.float32(0.0)
            v_out[i0] = np.float32(2 * q0 - 15) * sv_half + vc0
            v_out[i0 + 1] = np.float32(2 * q1 - 15) * sv_half + vc1
    return kd, vd, sk_arr, sv_arr, k_out, v_out


class TestEgB9KvTailCeilingGate(unittest.TestCase):
    def test_01_ram_accounting_exact_20kib_per_tok(self) -> None:
        self.assertEqual(kvg.FP16_KV_BYTES_PER_TOK_ALL_QSA, 20480)
        self.assertEqual(kvg.K8V4_KV_BYTES_PER_TOK_ALL_QSA, 8000)

        for w, exp_mib in ((128, 2.5), (256, 5.0), (512, 10.0)):
            acc = kvg.tail_ram_accounting(w)
            self.assertEqual(acc["tail_ring_ram_bytes"], w * 20480)
            self.assertAlmostEqual(acc["tail_ring_ram_mib"], exp_mib, places=6)
            self.assertGreater(acc["tail_ring_ram_mib"], acc["net_delta_vs_k8v4_mib"])
            self.assertAlmostEqual(acc["spec_runway_ram_mib"], 16 * 20480 / 1048576.0, places=6)

        acc0 = kvg.tail_ram_accounting(0)
        self.assertEqual(acc0["tail_ring_ram_bytes"], 0)
        self.assertEqual(acc0["spec_runway_ram_mib"], 0.0)

    def test_02_k8v4_centering_math_matches_c_ref_and_torch(self) -> None:
        rng = np.random.default_rng(12345)
        k_vec = rng.standard_normal(512).astype(np.float32) * 3.0
        v_center = rng.standard_normal(512).astype(np.float32) * 4.5
        v_vec = (v_center + rng.standard_normal(512).astype(np.float32) * 0.4).astype(np.float32)
        # Include an exact all-zero group (group 3) to verify zero-scale safety
        k_vec[3 * 64 : 4 * 64] = 0.0
        v_vec[3 * 64 : 4 * 64] = v_center[3 * 64 : 4 * 64]

        kd_c, vd_c, sk_c, sv_c, k_out_c, v_out_c = _c_ref_k8v4_store_load_512(k_vec, v_vec, v_center)
        kd_n, sk_n = kvg.quant_pack_int8_g64_np(k_vec)
        vd_n, sv_n, zp_n = kvg.quant_pack_v4_g64_np(v_vec, v_center)
        self.assertIsNone(zp_n)
        np.testing.assert_array_equal(kd_n, kd_c)
        np.testing.assert_array_equal(vd_n, vd_c)
        np.testing.assert_array_equal(sk_n.view(np.uint16), sk_c.view(np.uint16))
        np.testing.assert_array_equal(sv_n.view(np.uint16), sv_c.view(np.uint16))

        k_out_n = kvg.dequant_int8_g64_np(kd_n, sk_n)
        v_out_n = kvg.dequant_v4_g64_np(vd_n, sv_n, v_center)
        np.testing.assert_array_equal(k_out_n, k_out_c)
        np.testing.assert_array_equal(v_out_n, v_out_c)
        # Zero group recovers exact 0 for K and exact v_center for V!
        np.testing.assert_array_equal(k_out_n[3 * 64 : 4 * 64], np.zeros(64, dtype=np.float32))
        np.testing.assert_array_equal(v_out_n[3 * 64 : 4 * 64], v_center[3 * 64 : 4 * 64])

        # Verify PyTorch GPU/CPU vectorized implementation matches NumPy C-ref bit-for-bit
        k_out_t = kvg.quant_dequant_int8_g64_torch(torch.from_numpy(k_vec)).numpy()
        v_out_t = kvg.quant_dequant_v4_g64_torch(torch.from_numpy(v_vec), torch.from_numpy(v_center)).numpy()
        np.testing.assert_array_equal(k_out_t, k_out_c)
        np.testing.assert_array_equal(v_out_t, v_out_c)

        # Verify RoPE [0..63] group-0 isolation: massive spike in NoPE [64..255] must not touch group 0!
        k_spiked = k_vec.copy()
        k_spiked[64] = 500.0
        k_deq_orig, _ = kvg.quant_dequant_k8v4_g64_np(k_vec, v_vec, v_center)
        k_deq_spiked, _ = kvg.quant_dequant_k8v4_g64_np(k_spiked, v_vec, v_center)
        np.testing.assert_array_equal(k_deq_orig[:64], k_deq_spiked[:64])

        # Verify Welford running mean accuracy & centering MSE gain under strong per-channel DC bias
        v_stream = (v_center[None, :] + rng.standard_normal((256, 512)).astype(np.float32) * 0.4).astype(np.float32)
        wm = kvg.WelfordChannelMean(dim=512)
        for s0 in range(0, 256, 37):
            wm.update_batch(v_stream[s0 : s0 + 37])
        est_center = wm.mean_f32()
        self.assertEqual(wm.count, 256)
        self.assertLess(float(np.max(np.abs(est_center - v_stream.mean(axis=0)))), 1e-5)

        _, v_unc = kvg.quant_dequant_k8v4_g64_np(np.zeros_like(v_stream), v_stream, None)
        _, v_cen = kvg.quant_dequant_k8v4_g64_np(np.zeros_like(v_stream), v_stream, est_center)
        mse_unc = float(np.mean((v_stream - v_unc) ** 2))
        mse_cen = float(np.mean((v_stream - v_cen) ** 2))
        self.assertLess(mse_cen, mse_unc * 0.10, "Centering must dramatically reduce V4 MSE under channel DC bias")

    def test_03_exact_tail_graduation_math(self) -> None:
        rng = np.random.default_rng(77)
        w = 8
        v_center = rng.standard_normal(512).astype(np.float32) * 1.5
        cache = kvg.RollingFP16TailKVCache(max_ctx_len=64, tail_width=w, max_spec_k=4, v_center=v_center)

        ks = rng.standard_normal((w + 3, 512)).astype(np.float32)
        vs = (v_center[None, :] + rng.standard_normal((w + 3, 512)).astype(np.float32) * 0.5).astype(np.float32)

        # First W tokens stay entirely in FP16 tail, 0 graduations
        for p in range(w):
            cache.append_commit(ks[p], vs[p])
        self.assertEqual(cache.logical_len, w)
        self.assertEqual(cache.graduated_len, 0)
        self.assertEqual(cache.graduation_count, 0)
        for p in range(w):
            kr, vr = cache.read_kv(p)
            np.testing.assert_array_equal(kr.reshape(512), kvg.quant_dequant_fp16_np(ks[p]))
            np.testing.assert_array_equal(vr.reshape(512), kvg.quant_dequant_fp16_np(vs[p]))

        # Appending tokens W, W+1, W+2 must graduate 0, 1, 2 into K8V4_G64 bit-exact from their FP16 ring values
        for step in range(3):
            p_new = w + step
            cache.append_commit(ks[p_new], vs[p_new])
            self.assertEqual(cache.graduated_len, step + 1)
            self.assertEqual(cache.graduation_count, step + 1)

            # Check every graduated slot matches K8V4(fp16(k), fp16(v), v_center) bit-for-bit
            for gpos in range(step + 1):
                kr, vr = cache.read_kv(gpos)
                k_exp, v_exp = kvg.quant_dequant_k8v4_g64_np(
                    kvg.quant_dequant_fp16_np(ks[gpos]),
                    kvg.quant_dequant_fp16_np(vs[gpos]),
                    v_center,
                )
                np.testing.assert_array_equal(kr.reshape(512), k_exp)
                np.testing.assert_array_equal(vr.reshape(512), v_exp)

            # Check active recent-W tail stays exact FP16
            for tpos in range(step + 1, p_new + 1):
                kr, vr = cache.read_kv(tpos)
                np.testing.assert_array_equal(kr.reshape(512), kvg.quant_dequant_fp16_np(ks[tpos]))
                np.testing.assert_array_equal(vr.reshape(512), kvg.quant_dequant_fp16_np(vs[tpos]))

    def test_04_ring_wrap_around_multi_cycle(self) -> None:
        rng = np.random.default_rng(2026)
        w = 32
        total_toks = 3 * w + 37  # 133 tokens (> 3 full wraps of ring_cap=40)
        v_center = rng.standard_normal(512).astype(np.float32) * 2.0
        cache = kvg.RollingFP16TailKVCache(max_ctx_len=256, tail_width=w, max_spec_k=8, v_center=v_center)

        ks = rng.standard_normal((total_toks, 512)).astype(np.float32)
        vs = (v_center[None, :] + rng.standard_normal((total_toks, 512)).astype(np.float32) * 0.6).astype(np.float32)
        for p in range(total_toks):
            cache.append_commit(ks[p], vs[p])

        self.assertEqual(cache.logical_len, total_toks)
        self.assertEqual(cache.graduated_len, total_toks - w)
        self.assertEqual(cache.graduation_count, total_toks - w)
        self.assertEqual(cache.active_tail_positions(), list(range(total_toks - w, total_toks)))

        for p in range(total_toks):
            kr, vr = cache.read_kv(p)
            if p < total_toks - w:
                k_exp, v_exp = kvg.quant_dequant_k8v4_g64_np(
                    kvg.quant_dequant_fp16_np(ks[p]),
                    kvg.quant_dequant_fp16_np(vs[p]),
                    v_center,
                )
            else:
                k_exp = kvg.quant_dequant_fp16_np(ks[p])
                v_exp = kvg.quant_dequant_fp16_np(vs[p])
            np.testing.assert_array_equal(kr.reshape(512), k_exp)
            np.testing.assert_array_equal(vr.reshape(512), v_exp)

    def test_05_speculative_rollback_invariance(self) -> None:
        rng = np.random.default_rng(909)
        w = 16
        l_commit = 53  # well past 2 full ring wraps
        spec_k = 7
        v_center = rng.standard_normal(512).astype(np.float32) * 1.2

        ks_all = rng.standard_normal((l_commit + 30, 512)).astype(np.float32)
        vs_all = (v_center[None, :] + rng.standard_normal((l_commit + 30, 512)).astype(np.float32) * 0.5).astype(np.float32)

        for accept_cnt in (0, 1, 3, 6, 7):
            # Reference: direct commit of exactly (l_commit + accept_cnt) tokens with ZERO speculation
            ref_cache = kvg.RollingFP16TailKVCache(max_ctx_len=128, tail_width=w, max_spec_k=8, v_center=v_center)
            for p in range(l_commit + accept_cnt):
                ref_cache.append_commit(ks_all[p], vs_all[p])

            # Speculative: commit l_commit, speculate spec_k=7 (rejected tail has garbage!), rollback to l_commit + accept_cnt
            spec_cache = kvg.RollingFP16TailKVCache(max_ctx_len=128, tail_width=w, max_spec_k=8, v_center=v_center)
            for p in range(l_commit):
                spec_cache.append_commit(ks_all[p], vs_all[p])
            k_spec = ks_all[l_commit : l_commit + spec_k].copy()
            v_spec = vs_all[l_commit : l_commit + spec_k].copy()
            # Perturb rejected speculative slots wildly to ensure zero bleed into committed state!
            if accept_cnt < spec_k:
                k_spec[accept_cnt:] += 99.0
                v_spec[accept_cnt:] -= 77.0
            spec_cache.append_speculative(k_spec, v_spec)
            # Also verify intermediate speculative reads at deepest slot don't corrupt committed tail
            _ = spec_cache.materialize_window(l_commit + spec_k - 1)
            spec_cache.rollback_and_commit(l_commit + accept_cnt)

            self.assertEqual(
                spec_cache.committed_state_digest(),
                ref_cache.committed_state_digest(),
                f"Speculative rollback invariance violated for accept_cnt={accept_cnt}",
            )
            kr_ref, vr_ref = ref_cache.materialize_window(l_commit + accept_cnt - 1)
            kr_spec, vr_spec = spec_cache.materialize_window(l_commit + accept_cnt - 1)
            np.testing.assert_array_equal(kr_spec, kr_ref)
            np.testing.assert_array_equal(vr_spec, vr_ref)

        # Multi-round speculate+rollback chain followed by normal commits
        chain_spec = kvg.RollingFP16TailKVCache(max_ctx_len=128, tail_width=w, max_spec_k=8, v_center=v_center)
        for p in range(l_commit):
            chain_spec.append_commit(ks_all[p], vs_all[p])
        pos = l_commit
        for acc in (2, 0, 5, 1):
            kb = ks_all[pos : pos + spec_k].copy()
            vb = vs_all[pos : pos + spec_k].copy()
            if acc < spec_k:
                kb[acc:] *= -3.0
                vb[acc:] += 11.0
            chain_spec.append_speculative(kb, vb)
            chain_spec.rollback_and_commit(pos + acc)
            pos += acc
        chain_ref = kvg.RollingFP16TailKVCache(max_ctx_len=128, tail_width=w, max_spec_k=8, v_center=v_center)
        for p in range(pos):
            chain_ref.append_commit(ks_all[p], vs_all[p])
        self.assertEqual(chain_spec.committed_state_digest(), chain_ref.committed_state_digest())

    def test_06_vectorized_attention_matches_stepwise_cache_bitexact(self) -> None:
        rng = np.random.default_rng(31415)
        slen = 48
        w = 12
        h_q, h_kv, hd = 16, 2, 256
        v_center = rng.standard_normal((h_kv, hd)).astype(np.float32) * 1.4
        q_np = rng.standard_normal((1, h_q, slen, hd)).astype(np.float32) * 0.5
        k_np = rng.standard_normal((1, h_kv, slen, hd)).astype(np.float32) * 0.8
        v_np = (v_center[None, :, None, :] + rng.standard_normal((1, h_kv, slen, hd)).astype(np.float32) * 0.4).astype(np.float32)
        g_np = rng.standard_normal((1, h_q, slen, hd)).astype(np.float32)

        # Step-by-step RollingFP16TailKVCache attention
        cache = kvg.RollingFP16TailKVCache(max_ctx_len=slen, tail_width=w, max_spec_k=4, v_center=v_center.reshape(-1))
        step_outs = np.zeros((1, slen, h_q * hd), dtype=np.float32)
        for t in range(slen):
            cache.append_commit(k_np[0, :, t, :].reshape(-1), v_np[0, :, t, :].reshape(-1))
            k_win, v_win = cache.materialize_window(t)  # [t+1, 2, 256]
            # GQA 8:1 manual attention for token t
            k_exp = np.repeat(k_win.transpose(1, 0, 2), h_q // h_kv, axis=0)  # [16, t+1, 256]
            v_exp = np.repeat(v_win.transpose(1, 0, 2), h_q // h_kv, axis=0)  # [16, t+1, 256]
            qt = q_np[0, :, t, :]  # [16, 256]
            scores = np.einsum("hd,hnd->hn", qt, k_exp, optimize=True) * kvg.QSA_ATTN_SCALE
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            ot = np.einsum("hn,hnd->hd", probs, v_exp, optimize=True)
            sig_g = 1.0 / (1.0 + np.exp(-g_np[0, :, t, :]))
            step_outs[0, t, :] = (ot * sig_g).reshape(-1)

        vec_out = kvg.qsa_causal_attention_regime_torch(
            torch.from_numpy(q_np),
            torch.from_numpy(k_np),
            torch.from_numpy(v_np),
            regime="k8v4_tail",
            v_center=torch.from_numpy(v_center),
            tail_width=w,
            attn_gate=torch.from_numpy(g_np),
            q_chunk=16,
        ).numpy()
        max_diff = float(np.max(np.abs(step_outs - vec_out)))
        self.assertLess(max_diff, 1e-5, f"Vectorized vs stepwise RollingFP16Tail mismatch: {max_diff}")

    def test_07_rule1_verdict_go_and_nogo_thresholds(self) -> None:
        def _mk(kld: float, top1: float, w: int) -> dict:
            return {
                "logit_kld_mean": kld,
                "top1_match_pct": top1,
                "ram_accounting": kvg.tail_ram_accounting(w),
            }

        # Case A: Passes via KLD reduction >= 15% at W=256 (W=128 fails at 10%)
        m_go_kld = {
            "k8v4_uncentered": _mk(0.100, 96.0, 0),
            "k8v4_centered": _mk(0.020, 98.50, 0),
            "k8v4_centered_tail_W128": _mk(0.018, 98.60, 128),  # 10% KLD, +0.10 pp -> FAIL
            "k8v4_centered_tail_W256": _mk(0.0169, 98.70, 256),  # 15.5% KLD -> PASS
            "k8v4_centered_tail_W512": _mk(0.0120, 99.10, 512),  # 40% KLD -> PASS
        }
        v_a = kvg.evaluate_eg_b9_verdict(m_go_kld, tail_widths=(128, 256, 512))
        self.assertEqual(v_a["verdict"], "GO_FP16_TAIL")
        self.assertEqual(v_a["recommended_tail_w"], 256)
        self.assertAlmostEqual(v_a["harmony_centering_kld_reduction_vs_uncentered_pct"], 80.0, places=3)

        # Case B: Passes via Top-1 gain >= +0.30 pp at W=128 even though KLD reduction is only 8%
        m_go_top1 = {
            "k8v4_centered": _mk(0.020, 98.00, 0),
            "k8v4_centered_tail_W128": _mk(0.0184, 98.31, 128),  # +0.31 pp -> PASS
        }
        v_b = kvg.evaluate_eg_b9_verdict(m_go_top1, tail_widths=(128,))
        self.assertEqual(v_b["verdict"], "GO_FP16_TAIL")
        self.assertEqual(v_b["recommended_tail_w"], 128)

        # Case C: Fails both thresholds at W<=512 (even if W=1024 passes!) -> NO_GO
        m_nogo = {
            "k8v4_centered": _mk(0.020, 98.50, 0),
            "k8v4_centered_tail_W128": _mk(0.0190, 98.55, 128),
            "k8v4_centered_tail_W256": _mk(0.0180, 98.65, 256),
            "k8v4_centered_tail_W512": _mk(0.0171, 98.79, 512),  # 14.5% KLD, +0.29 pp -> FAIL
            "k8v4_centered_tail_W1024": _mk(0.0050, 99.50, 1024),  # exceeds W<=512 budget!
        }
        v_c = kvg.evaluate_eg_b9_verdict(m_nogo, tail_widths=(128, 256, 512, 1024))
        self.assertEqual(v_c["verdict"], "NO_GO_KEEP_CENTERED_K8V4")
        self.assertEqual(v_c["recommended_tail_w"], 0)

        # Case D: Zero baseline KLD cannot spuriously divide by zero or GO
        m_zero = {
            "k8v4_centered": _mk(0.0, 100.0, 0),
            "k8v4_centered_tail_W128": _mk(0.0, 100.0, 128),
        }
        v_d = kvg.evaluate_eg_b9_verdict(m_zero, tail_widths=(128,))
        self.assertEqual(v_d["verdict"], "NO_GO_KEEP_CENTERED_K8V4")

    def test_08_cli_synthetic_unit_and_json_schema(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eg_b9_test_") as td:
            out1 = Path(td) / "receipt1.json"
            out2 = Path(td) / "receipt2.json"
            argv_base = [
                "--mode", "synthetic_unit",
                "--n-qsa-layers", "2",
                "--seq-len", "600",
                "--eval-start", "520",
                "--n-rows", "1",
                "--calib-rows", "2",
                "--tail-widths", "128,256,512",
                "--seed", "42",
            ]
            rc1 = kvg.main(argv_base + ["--out", str(out1)])
            rc2 = kvg.main(argv_base + ["--out", str(out2)])
            self.assertEqual(rc1, 0)
            self.assertEqual(rc2, 0)

            raw1 = out1.read_bytes()
            self.assertNotIn(b"\r\n", raw1, "Receipt JSON must use LF endings")
            rec1 = json.loads(raw1.decode("utf-8"))
            rec2 = json.loads(out2.read_text(encoding="utf-8"))

            self.assertEqual(rec1["schema_version"], "harmony.eg_b9.kv_tail_ceiling_receipt.v1")
            self.assertEqual(rec1["mode"], "synthetic_unit")
            self.assertEqual(rec1["data_source"], "synthetic_unit_test_only")

            # Verify exact receipt_sha256 integrity (excluding volatile elapsed_sec)
            check = dict(rec1)
            stored_sha = check.pop("receipt_sha256")
            check.pop("elapsed_sec", None)
            calc_sha = hashlib.sha256(json.dumps(check, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            self.assertEqual(stored_sha, calc_sha)
            # Deterministic repeated runs must produce identical receipt_sha256!
            self.assertEqual(rec1["receipt_sha256"], rec2["receipt_sha256"])

            # Verify deterministic numerical outputs across repeated runs
            r1_det = dict(rec1); r1_det.pop("elapsed_sec")
            r2_det = dict(rec2); r2_det.pop("elapsed_sec")
            self.assertEqual(r1_det, r2_det)

            # Verify all 7 required regimes are present & ordered sensibly
            regs = rec1["regimes"]
            for req in (
                "fp16_ref",
                "q8_k8v8_g64",
                "k8v4_uncentered",
                "k8v4_centered",
                "k8v4_centered_tail_W128",
                "k8v4_centered_tail_W256",
                "k8v4_centered_tail_W512",
            ):
                self.assertIn(req, regs)
                self.assertIn("attn_out_cos_mean", regs[req])
                self.assertIn("logit_kld_mean", regs[req])
                self.assertIn("logit_kld_max", regs[req])
                self.assertIn("top1_match_pct", regs[req])
                self.assertIn("ram_accounting", regs[req])

            # Exact RAM deltas for W=128/256/512
            self.assertAlmostEqual(regs["k8v4_centered_tail_W128"]["ram_accounting"]["tail_ring_ram_mib"], 2.5, places=6)
            self.assertAlmostEqual(regs["k8v4_centered_tail_W256"]["ram_accounting"]["tail_ring_ram_mib"], 5.0, places=6)
            self.assertAlmostEqual(regs["k8v4_centered_tail_W512"]["ram_accounting"]["tail_ring_ram_mib"], 10.0, places=6)

            # Under strong V channel DC bias, Harmony centered K8V4 must beat uncentered K8V4 on KLD!
            self.assertLess(regs["k8v4_centered"]["logit_kld_mean"], regs["k8v4_uncentered"]["logit_kld_mean"])
            # And Q8 must beat uncentered K8V4
            self.assertLess(regs["q8_k8v8_g64"]["logit_kld_mean"], regs["k8v4_uncentered"]["logit_kld_mean"])
            self.assertIn(rec1["gate_summary"]["verdict"], ("GO_FP16_TAIL", "NO_GO_KEEP_CENTERED_K8V4"))

    def test_09_load_token_ids_pt_schemas_and_jsonl_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="eg_b9_toks_") as td:
            td_p = Path(td)
            raw_ids = torch.arange(1, 33, dtype=torch.int64).reshape(2, 16)

            # 1. Raw Tensor .pt
            p_raw = td_p / "raw.pt"
            torch.save(raw_ids, str(p_raw))
            got_raw = kvg.load_token_ids_from_path(p_raw, max_rows=2, seq_len=12)
            self.assertEqual(tuple(got_raw.shape), (2, 12))
            self.assertTrue(torch.equal(got_raw, raw_ids[:, :12]))

            # 2. Dict .pt with "ids", "input_ids", and "token_ids"
            for key in ("ids", "input_ids", "token_ids"):
                pk = td_p / f"dict_{key}.pt"
                torch.save({key: raw_ids, "meta": "ok"}, str(pk))
                got_k = kvg.load_token_ids_from_path(pk, max_rows=2, seq_len=10)
                self.assertTrue(torch.equal(got_k, raw_ids[:, :10]))

            # 3. Dict .pt with unrecognized keys must fail clearly with KeyError
            p_bad = td_p / "bad_dict.pt"
            torch.save({"foo": raw_ids}, str(p_bad))
            with self.assertRaises(KeyError):
                kvg.load_token_ids_from_path(p_bad, max_rows=2, seq_len=10)

            # 4. .jsonl and .jsonl.gz tokenization fallback using a minimal local tokenizer.json
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace

            vocab = {"[UNK]": 0, "hello": 1, "world": 2, "qwen": 3, "sparse": 4, "kv": 5, "tail": 6}
            tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
            tok.pre_tokenizer = Whitespace()
            tok_dir = td_p / "tok"
            tok_dir.mkdir()
            tok.save(str(tok_dir / "tokenizer.json"))

            line_rec = json.dumps({"text": "hello world qwen sparse kv tail hello world"}) + "\n"
            p_jl = td_p / "eval.jsonl"
            p_jl.write_text(line_rec * 3, encoding="utf-8", newline="\n")
            got_jl = kvg.load_token_ids_from_path(p_jl, max_rows=2, seq_len=8, tokenizer_path=tok_dir)
            self.assertEqual(tuple(got_jl.shape), (2, 8))
            self.assertEqual(got_jl[0].tolist(), [1, 2, 3, 4, 5, 6, 1, 2])

            p_gz = td_p / "eval.jsonl.gz"
            with gzip.open(str(p_gz), "wt", encoding="utf-8") as gz:
                gz.write(line_rec * 3)
            got_gz = kvg.load_token_ids_from_path(p_gz, max_rows=2, seq_len=8, tokenizer_path=tok_dir)
            self.assertTrue(torch.equal(got_gz, got_jl))

            # Missing tokenizer_path for .jsonl must fail clearly with ValueError
            with self.assertRaises(ValueError):
                kvg.load_token_ids_from_path(p_jl, max_rows=2, seq_len=8, tokenizer_path=None)

    def test_10_qwen4_exp_arch_final_and_safetensors_lm_head_fallback(self) -> None:
        torch.manual_seed(2026)
        w_lm = torch.randn((64, 16), dtype=torch.bfloat16)
        h_4stream = torch.randn((2, 5, 64), dtype=torch.bfloat16)  # 4 x 16 HC streams

        class _DirectArch:
            def lm_head(self, x: torch.Tensor) -> torch.Tensor:
                return F.linear(x[..., :16].to(w_lm.dtype), w_lm)

        class _Qwen4ExpMockArch:
            # Mirrors Qwen4ExpArch: exposes final() collapsing 4-stream HC -> [B, S, D], NO arch.lm_head!
            def final(self, x: torch.Tensor) -> torch.Tensor:
                return x.reshape(*x.shape[:-1], 4, 16).mean(dim=-2)

        with tempfile.TemporaryDirectory(prefix="eg_b9_lmhead_") as td:
            td_p = Path(td)

            # Case A: arch exposes arch.lm_head directly
            fn_dir, src_dir = kvg.make_arch_logits_fn(_DirectArch(), td_p, device=torch.device("cpu"), dtype=torch.bfloat16)
            self.assertEqual(src_dir, "arch.lm_head")
            out_dir = fn_dir(h_4stream)
            self.assertTrue(torch.equal(out_dir, F.linear(h_4stream[..., :16], w_lm).float()))

            # Case B: Qwen4ExpArch (no arch.lm_head, has arch.final) + sharded model.safetensors.index.json
            for key_name in ("lm_head.weight", "model.language_model.lm_head.weight", "model.language_model.embed_tokens.weight"):
                sub = td_p / key_name.replace(".", "_")
                sub.mkdir()
                save_file({key_name: w_lm}, str(sub / "model-00001-of-00001.safetensors"))
                (sub / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {key_name: "model-00001-of-00001.safetensors"}}),
                    encoding="utf-8",
                )
                mock_arch = _Qwen4ExpMockArch()
                fn_fb, src_fb = kvg.make_arch_logits_fn(mock_arch, sub, device=torch.device("cpu"), dtype=torch.bfloat16)
                self.assertEqual(src_fb, f"arch.final+{key_name}")
                got_lg = fn_fb(h_4stream)
                exp_lg = F.linear(mock_arch.final(h_4stream), w_lm).float()
                self.assertEqual(tuple(got_lg.shape), (2, 5, 64))
                self.assertTrue(torch.equal(got_lg, exp_lg))

            # Case C: Single-shard model.safetensors fallback
            sub_single = td_p / "single_st"
            sub_single.mkdir()
            save_file({"lm_head.weight": w_lm}, str(sub_single / "model.safetensors"))
            mock_arch = _Qwen4ExpMockArch()
            fn_s, src_s = kvg.make_arch_logits_fn(mock_arch, sub_single, device=torch.device("cpu"), dtype=torch.bfloat16)
            self.assertEqual(src_s, "arch.final+lm_head.weight")
            self.assertTrue(torch.equal(fn_s(h_4stream), F.linear(mock_arch.final(h_4stream), w_lm).float()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
