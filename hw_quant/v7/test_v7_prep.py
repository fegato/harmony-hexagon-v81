#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_v7_prep.py — Offline Unit, Bijection, 0-ULP Equivalence & Hygiene Gate for Harmony v2.1 / V7 Prep.

Verifies all `hw_quant/v7/` deliverables:
  1. `build_stratified_frspec_vocab.py`: `100.0%` Arabic coverage, exact 3-partition counts
     (`11,158` P1 = `276` ctrl + `256` byte + `8,826` Arabic + `1,800` JSON/digits/CUA),
     exact Max-Regret Stratified score formula, bijection/invertibility across full vocab,
     `Q4VP` binary CRC32 round-trip, `DynamicPromptVocabUnion` LRU/cap semantics, and both
     `65,536` (`60K + 5,536`) and lean `32,768` (`29,984 + 2,784`) budgets.
  2. `cluster_v7_experts.py`: Window-8 PPMI matrix invariants, frequency-tiered Fiedler
     spectral seriation + `2 MiB` page-co-residency strict page-touch reduction (`B=4, 8`),
     `Q4EP` binary round-trip, exact `0-ULP` bit-identical Router + Top-K SwiGLU MoE
     equivalence under permutation (both raw `BF16` and `P12B` packed routers!), and full
     end-to-end `.q4rm` container repack + `2 MiB` alignment + MTP preservation.
  3. Strict repo hygiene across all files in `hw_quant/v7/` (`SPDX`, `CRLF=0`, `0` leaks,
     `py_compile`, `--help` exit 0).
"""

from __future__ import annotations

import json
import math
import os
import py_compile
import re
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
HW_QUANT_DIR = THIS_DIR.parent
V5_DIR = HW_QUANT_DIR / "v5"
V6_DIR = HW_QUANT_DIR / "v6"
REPO_ROOT = HW_QUANT_DIR.parent
TOOLS_DIR = REPO_ROOT / "tools"
for _d in (str(THIS_DIR), str(V6_DIR), str(V5_DIR), str(TOOLS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import build_stratified_frspec_vocab as frv  # noqa: E402
import build_v7_calib as b7  # noqa: E402
import cluster_v7_experts as cve  # noqa: E402
import pack_p12_q4rm as p12  # noqa: E402
import plan_v7_width_map as p7  # noqa: E402
import probe_degrade_one_kl as pdk  # noqa: E402
import recalibrate_router_norms_v7 as rrn  # noqa: E402
import shutil  # noqa: E402
import test_v6_plan as tv6  # noqa: E402


def _make_synthetic_vocab_meta(v_full: int = 2048, n_ctrl: int = 20, n_arabic: int = 120) -> dict[str, Any]:
    """Build a self-contained synthetic vocab metadata dict with ctrl, bytes, high-ID Arabic + 3 Bidi/ZWNJ, and CUA/JSON."""
    base_sz = v_full - n_ctrl
    ctrl_ids = list(range(base_sz, v_full))
    byte_ids = list(range(256))
    # Place 95% of Arabic tokens + 3 Bidi/ZWNJ tokens in the upper tail (mirroring Qwen4's [131K..247K] layout!)
    ar_start = base_sz - n_arabic - 10
    arabic_script_ids = list(range(ar_start, ar_start + n_arabic))
    bidi_start = ar_start - 3
    arabic_bidi_ids = [bidi_start, bidi_start + 1, bidi_start + 2]
    arabic_ids = sorted(set(arabic_script_ids) | set(arabic_bidi_ids))

    id_to_dec = [""] * v_full
    is_ascii = np.zeros(v_full, dtype=bool)
    is_latin_sym = np.zeros(v_full, dtype=bool)

    for b in range(256):
        ch = chr(b) if 32 <= b < 127 else ""
        id_to_dec[b] = ch
        if ch:
            is_ascii[b] = True
            is_latin_sym[b] = True

    cua_list = sorted(frv.CORE_CUA_TOOL_KEYWORDS)
    bidi_chars = (" \u200e", "\u200e", "\u200c")
    for tid in range(256, base_sz):
        if ar_start <= tid < ar_start + n_arabic:
            id_to_dec[tid] = "\u0627\u0644" + chr(0x0628 + ((tid - ar_start) % 24))
        elif bidi_start <= tid < bidi_start + 3:
            id_to_dec[tid] = bidi_chars[tid - bidi_start]
        elif tid - 256 < len(cua_list):
            id_to_dec[tid] = cua_list[tid - 256]
            is_ascii[tid] = True
            is_latin_sym[tid] = True
        elif tid - 256 < len(cua_list) + 60:
            id_to_dec[tid] = str((tid - 256 - len(cua_list)) % 99)
            is_ascii[tid] = True
            is_latin_sym[tid] = True
        elif tid - 256 < len(cua_list) + 120:
            id_to_dec[tid] = ["{", "}", "[", "]", '":', '",', "->", "=="][tid % 8]
            is_ascii[tid] = True
            is_latin_sym[tid] = True
        else:
            id_to_dec[tid] = f"tok_{tid}"
            is_ascii[tid] = True
            is_latin_sym[tid] = True
    for tid in ctrl_ids:
        id_to_dec[tid] = f"<ctrl_{tid}>"

    return {
        "vocab_size": v_full,
        "base_bpe_size": base_sz,
        "ctrl_ids": ctrl_ids,
        "byte_ids": byte_ids,
        "arabic_script_ids": arabic_script_ids,
        "arabic_bidi_ids": arabic_bidi_ids,
        "arabic_ids": arabic_ids,
        "id_to_dec": id_to_dec,
        "is_ascii": is_ascii,
        "is_latin_sym": is_latin_sym,
    }


def _build_mini_q4rm_with_bf16_and_p12_routers(
    path: Path,
    *,
    n_layers: int = 2,
    n_experts: int = 32,
    hidden: int = 256,
    with_mtp: bool = True,
) -> dict[str, Any]:
    """Create a valid mini `.q4rm` container with Layer 0 raw BF16 router & Layer 1 P12B router + experts + MTP."""
    rng = np.random.default_rng(1382)
    n_mtp = 1 if with_mtp else 0
    total_exp = (n_layers + n_mtp) * n_experts

    # Build two router weight matrices [n_experts, hidden] in finite BF16 uint16 (distinct rows!)
    routers_u16: list[np.ndarray] = []
    router_blobs: list[tuple[int, int, bytes, list[int], list[int]]] = []
    for lid in range(n_layers):
        wf32 = (rng.standard_normal((n_experts, hidden)).astype(np.float32) * 0.25)
        u16 = (wf32.view(np.uint32) >> 16).astype(np.uint16)
        # Canonicalize -0.0 -> +0.0 so P12B round-trip is exact
        u16 = np.where(u16 == 0x8000, np.uint16(0), u16)
        routers_u16.append(u16)
        if lid == 0:
            blob = np.ascontiguousarray(u16, dtype="<u2").tobytes()
            router_blobs.append(
                (cve.Q4_QT_BF16, cve.Q4_LAYOUT_ROW_MAJOR, blob, [0, 0, 0, 0, 0, 0], [len(blob), 0, 0, 0, 0, 0])
            )
        else:
            blob, pinfo = p12.encode_p12_bf16(u16, split256=True)
            router_blobs.append(
                (cve.Q4_QT_HVX_P12_BF16, cve.Q4_LAYOUT_HVX_P12, blob, pinfo["plane_off"], pinfo["plane_size"])
            )

    # Extra dense tensor (e.g. norm weight), lm_head, embd, and optional MTP dense tensor
    dense_other_blob = rng.integers(0, 255, size=512, dtype=np.uint8).tobytes()
    lm_head_blob = rng.integers(0, 255, size=8192, dtype=np.uint8).tobytes()
    embd_blob = rng.integers(0, 255, size=8192, dtype=np.uint8).tobytes()
    mtp_dense_blob = rng.integers(0, 255, size=4096, dtype=np.uint8).tobytes()

    # Build distinct expert payloads (varying 4KB-aligned sizes: 4 KiB / 8 KiB / 12 KiB)
    exp_blobs: list[bytes] = []
    for ei in range(total_exp):
        sz = 4096 * (1 + (ei % 3))
        b = bytearray(rng.integers(1, 254, size=sz, dtype=np.uint8).tobytes())
        # Stamp unique (layer, expert) signature at bytes [0..8)
        struct.pack_into("<II", b, 0, ei // n_experts, ei % n_experts)
        exp_blobs.append(bytes(b))

    meta_bytes = (json.dumps({"test_container": "mini_v7"}) + "\n").encode("utf-8")

    # Tensor directory: n_layers routers + 1 other dense + 1 lm_head + 1 embd + (1 mtp dense if with_mtp)
    t_cnt = n_layers + 3 + n_mtp
    t_off = cve.align_up(cve.Q4_HEADER_BYTES, cve.Q4_ALIGN_PAGE)
    e_off = cve.align_up(t_off + t_cnt * 128, cve.Q4_ALIGN_PAGE)
    mj_off = cve.align_up(e_off + total_exp * 128, cve.Q4_ALIGN_PAGE)
    d_off = cve.align_up(mj_off + len(meta_bytes), cve.Q4_ALIGN_PAGE)

    tds: list[list[Any]] = []
    cur = d_off

    def _make_td(
        fo: int, bs: int, d0: int, d1: int, poff: list[int], psize: list[int],
        crc: int, hint: int, tid: int, lid: int, qt: int, lm: int,
    ) -> list[Any]:
        return [
            fo, bs, d0, d1, 0, 0,
            poff[0], poff[1], poff[2], poff[3], poff[4], poff[5],
            psize[0], psize[1], psize[2], psize[3], psize[4], psize[5],
            0, 0, crc, hint, tid, lid, qt, 0, lm, 2, 1, 0, 1, 0, 0, b"\x00" * 14,
        ]

    dense_writes: list[tuple[int, bytes]] = []
    for lid in range(n_layers):
        qt, lm, blob, poff, psize = router_blobs[lid]
        cur = cve.align_up(cur, cve.Q4_ALIGN_HVX)
        tds.append(_make_td(cur, len(blob), hidden, n_experts, poff, psize, cve.crc32_u32(blob), 0, cve.Q4_TID_FFN_GATE_INP, lid, qt, lm))
        dense_writes.append((cur, blob))
        cur += len(blob)

    cur = cve.align_up(cur, cve.Q4_ALIGN_HVX)
    tds.append(_make_td(cur, len(dense_other_blob), 128, 1, [0]*6, [len(dense_other_blob)] + [0]*5, cve.crc32_u32(dense_other_blob), 0, 10, 0, cve.Q4_QT_F32, cve.Q4_LAYOUT_ROW_MAJOR))
    dense_writes.append((cur, dense_other_blob))
    cur += len(dense_other_blob)
    d_b = cve.align_up(cur + cve.Q4_ALIGN_HVX, cve.Q4_ALIGN_PAGE) - d_off

    lm_off = d_off + d_b
    lm_b = len(lm_head_blob)
    tds.append(_make_td(lm_off, lm_b, hidden, 16, [0]*6, [lm_b] + [0]*5, cve.crc32_u32(lm_head_blob), 1, 2, 0xFFFF, cve.Q4_QT_BF16, cve.Q4_LAYOUT_ROW_MAJOR))

    em_off = cve.align_up(lm_off + lm_b, cve.Q4_ALIGN_PAGE)
    em_b = len(embd_blob)
    tds.append(_make_td(em_off, em_b, hidden, 16, [0]*6, [em_b] + [0]*5, cve.crc32_u32(embd_blob), 2, 1, 0xFFFF, cve.Q4_QT_BF16, cve.Q4_LAYOUT_ROW_MAJOR))

    ex_off = cve.align_up(em_off + em_b, cve.Q4_ALIGN_PAGE)
    cur_e = ex_off
    eds: list[list[Any]] = []
    for ei in range(n_layers * n_experts):
        sz = len(exp_blobs[ei])
        eds.append([
            cur_e, sz, sz, 0, sz // 2, sz // 2, sz // 4, (3 * sz) // 4, sz // 4,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            60, 60, 60, 0, 7, 0, ei % n_experts, 0, 0, 0.01, cve.crc32_u32(exp_blobs[ei]),
        ])
        cur_e += sz
    ex_b = cve.align_up(cur_e, cve.Q4_ALIGN_PAGE) - ex_off

    mtp_off = ex_off + ex_b if with_mtp else 0
    mtp_writes: list[tuple[int, bytes]] = []
    if with_mtp:
        cur_m = mtp_off
        tds.append(_make_td(cur_m, len(mtp_dense_blob), hidden, 8, [0]*6, [len(mtp_dense_blob)] + [0]*5, cve.crc32_u32(mtp_dense_blob), 3, 10, 40, cve.Q4_QT_BF16, cve.Q4_LAYOUT_ROW_MAJOR))
        mtp_writes.append((cur_m, mtp_dense_blob))
        cur_m = cve.align_up(cur_m + len(mtp_dense_blob), cve.Q4_ALIGN_PAGE)
        for ei in range(n_layers * n_experts, total_exp):
            sz = len(exp_blobs[ei])
            eds.append([
                cur_m, sz, sz, 0, sz // 2, sz // 2, sz // 4, (3 * sz) // 4, sz // 4,
                0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                60, 60, 60, 0, 7, 0, ei % n_experts, 0, 0, 0.01, cve.crc32_u32(exp_blobs[ei]),
            ])
            mtp_writes.append((cur_m, exp_blobs[ei]))
            cur_m += sz
        mtp_b = cve.align_up(cur_m, cve.Q4_ALIGN_PAGE) - mtp_off
        tot_b = mtp_off + mtp_b
    else:
        mtp_b = 0
        tot_b = ex_off + ex_b

    hdr = bytearray(cve.Q4_HEADER_BYTES)
    struct.pack_into("<4IQII", hdr, 0, cve.Q4_MAGIC_RM, cve.Q4_FORMAT_VERSION, cve.Q4_HEADER_BYTES, 0, tot_b, 0, 5)
    struct.pack_into("<6I", hdr, 32, n_layers, n_mtp, hidden, 248320, n_experts, 8)
    struct.pack_into(
        "<16Q", hdr, 192,
        t_off, t_cnt, e_off, total_exp, mj_off, len(meta_bytes),
        d_off, d_b, lm_off, lm_b, em_off, em_b, ex_off, ex_b, mtp_off, mtp_b,
    )
    cve.recompute_rm_header_crc32(hdr)

    with path.open("wb") as f:
        f.write(hdr)

        def _seek_pad(off: int) -> None:
            here = f.tell()
            if off > here:
                f.write(b"\x00" * (off - here))

        _seek_pad(t_off)
        for td in tds:
            f.write(struct.pack(cve._TDESC_FMT, *td))
        _seek_pad(e_off)
        for ed in eds:
            f.write(struct.pack(cve._EDESC_FMT, *ed))
        _seek_pad(mj_off)
        f.write(meta_bytes)
        for off, b in dense_writes:
            _seek_pad(off)
            f.write(b)
        _seek_pad(lm_off)
        f.write(lm_head_blob)
        _seek_pad(em_off)
        f.write(embd_blob)
        for ei in range(n_layers * n_experts):
            _seek_pad(eds[ei][0])
            f.write(exp_blobs[ei])
        for off, b in mtp_writes:
            _seek_pad(off)
            f.write(b)
        _seek_pad(tot_b)

    return {
        "routers_u16": routers_u16,
        "exp_blobs": exp_blobs,
        "lm_head_blob": lm_head_blob,
        "embd_blob": embd_blob,
        "mtp_dense_blob": mtp_dense_blob,
    }


class TestStratifiedFrSpecVocab(unittest.TestCase):
    def test_max_regret_formula_exact_match_scalar(self) -> None:
        v = 16
        rng = np.random.default_rng(7)
        p1 = rng.random(v)
        p1 /= p1.sum()
        p2 = rng.random(v)
        p2 /= p2.sum()
        lams = {"a": 1.35, "b": 0.90}
        vec = frv.compute_max_regret_stratified_scores({"a": p1, "b": p2}, lams, vocab_size=v)
        for i in range(v):
            expected = (
                1.35 * (p1[i] ** 0.85)
                + 0.90 * (p2[i] ** 0.85)
                + 0.35 * max(1.35 * p1[i], 0.90 * p2[i])
            )
            self.assertAlmostEqual(float(vec[i]), expected, places=12)

    def test_synthetic_3partition_bijection_100pct_arabic_and_q4vp_roundtrip(self) -> None:
        meta = _make_synthetic_vocab_meta(v_full=2048, n_ctrl=20, n_arabic=120)
        rng = np.random.default_rng(1382)
        p_code = rng.random(2048)
        p_code /= p_code.sum()
        p_en = rng.random(2048)
        p_en /= p_en.sum()

        plan = frv.build_stratified_frspec_permutation(
            meta,
            domain_probs={"code": p_code, "en_chat": p_en},
            v_eff=1024,
            m_static=896,
            cua_core_target=180,
        )
        # 100.0% Arabic + Bidi/ZWNJ pinned in P1 & inside [0..m_static) (P0-5!)
        self.assertEqual(plan["arabic_in_static_pct"], 100.0)
        self.assertEqual(plan["arabic_cold_misses"], 0)
        self.assertEqual(plan["bidi_cold_misses"], 0)
        self.assertEqual(plan["p1_counts"]["ctrl"], 20)
        self.assertEqual(plan["p1_counts"]["byte"], 256)
        self.assertEqual(plan["p1_counts"]["arabic"], 123)
        self.assertEqual(plan["p1_counts"]["arabic_script"], 120)
        self.assertEqual(plan["p1_counts"]["arabic_bidi"], 3)
        self.assertEqual(plan["p1_counts"]["cua_json_digits"], 180)
        self.assertEqual(plan["p1_counts"]["total"], 20 + 256 + 123 + 180)
        self.assertEqual(plan["p2_count"], 896 - plan["p1_counts"]["total"])
        self.assertEqual(plan["p3_max_slots"], 1024 - 896)

        # Verify exact bijection and invertibility
        n2o = plan["new_to_old"]
        o2n = plan["old_to_new"]
        self.assertEqual(len(set(n2o.tolist())), 2048)
        self.assertTrue(np.array_equal(o2n[n2o], np.arange(2048, dtype=np.uint32)))
        self.assertTrue(np.array_equal(n2o[o2n], np.arange(2048, dtype=np.uint32)))
        for ar_tid in meta["arabic_ids"]:
            self.assertLess(int(o2n[ar_tid]), 896)
        for bidi_tid in meta["arabic_bidi_ids"]:
            self.assertLess(int(o2n[bidi_tid]), 896)

        # Q4VP binary round-trip + CRC32 fail-closed check
        with tempfile.TemporaryDirectory() as td:
            q4vp_p = Path(td) / "perm.q4vp"
            sha = frv.save_q4vp_binary(q4vp_p, plan)
            self.assertEqual(len(sha), 64)
            loaded = frv.load_q4vp_binary(q4vp_p)
            self.assertTrue(np.array_equal(loaded["new_to_old"], n2o))
            self.assertTrue(np.array_equal(loaded["old_to_new"], o2n))
            self.assertEqual(loaded["m_static"], 896)

            # Corrupt 1 byte -> must fail CRC32 closed!
            corrupted = bytearray(q4vp_p.read_bytes())
            corrupted[-1] ^= 0xFF
            q4vp_p.write_bytes(bytes(corrupted))
            with self.assertRaises(ValueError):
                frv.load_q4vp_binary(q4vp_p)

    def test_dynamic_v_prompt_union_cap_and_lru(self) -> None:
        meta = _make_synthetic_vocab_meta(v_full=1024, n_ctrl=16, n_arabic=64)
        plan = frv.build_stratified_frspec_permutation(
            meta, v_eff=644, m_static=640, cua_core_target=100
        )
        # P3_max == 4 exact!
        self.assertEqual(plan["p3_max_slots"], 4)
        union = frv.DynamicPromptVocabUnion(640, 644, plan["old_to_new"])
        tail_orig = [int(plan["new_to_old"][640 + i]) for i in range(10)]

        # Seed with 6 OOV prompt tokens where tail_orig[0..3] have higher frequency
        prompt = [tail_orig[0]] * 5 + [tail_orig[1]] * 4 + [tail_orig[2]] * 3 + [tail_orig[3]] * 2 + [tail_orig[4], tail_orig[5]]
        added = union.seed_from_prompt(prompt)
        self.assertEqual(added, 4)
        for t in tail_orig[:4]:
            self.assertTrue(union.is_covered_orig(t))
        self.assertFalse(union.is_covered_orig(tail_orig[4]))

        # Online observe tail_orig[6] -> returns False (first miss), evicts LRU, then returns True on repeat!
        self.assertFalse(union.observe_target_token(tail_orig[6]))
        self.assertEqual(union.active_p3_count, 4)
        self.assertTrue(union.observe_target_token(tail_orig[6]))

    def test_real_qwen4_vocab_if_env_provided(self) -> None:
        env_v = os.environ.get("QWEN4_VOCAB_JSON")
        if not env_v or not Path(env_v).is_file():
            self.skipTest("Set QWEN4_VOCAB_JSON to run real 248K vocab.json assertions")
        vpath = Path(env_v)
        tpath = vpath.parent / "tokenizer.json"
        meta = frv.load_vocab_metadata(vpath, tokenizer_json_path=tpath if tpath.is_file() else None)
        self.assertEqual(meta["vocab_size"], 248_320)
        self.assertEqual(len(meta["ctrl_ids"]), 276)
        self.assertEqual(len(meta["byte_ids"]), 256)
        self.assertEqual(len(meta["arabic_script_ids"]), 8_826)
        self.assertEqual(len(meta["arabic_bidi_ids"]), 3)
        self.assertEqual(set(meta["arabic_bidi_ids"]), {51766, 75557, 86288})
        self.assertEqual(len(meta["arabic_ids"]), 8_829)

        for v_eff, exp_static in ((65_536, 60_000), (32_768, 29_984)):
            plan = frv.build_stratified_frspec_permutation(meta, v_eff=v_eff)
            self.assertEqual(plan["m_static"], exp_static)
            self.assertEqual(plan["m_static"] % 32, 0)
            self.assertEqual(plan["p1_counts"]["total"], 11_161)
            self.assertEqual(plan["arabic_in_static_pct"], 100.0)
            self.assertEqual(plan["arabic_cold_misses"], 0)
            self.assertEqual(plan["bidi_cold_misses"], 0)
            for b_tid in (51766, 75557, 86288):
                self.assertLess(int(plan["old_to_new"][b_tid]), exp_static)
            self.assertEqual(plan["memory_accounting"]["lm_head_split_w6_hi2_extra_ram_bytes"], 0)


class TestClusterV7Experts(unittest.TestCase):
    def test_window8_ppmi_properties_and_doc_boundary_isolation(self) -> None:
        # Two disjoint documents: doc 0 activates {0,1,2,3}, doc 1 activates {4,5,6,7}
        doc0 = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (12, 1))
        doc1 = np.tile(np.array([[4, 5, 6, 7]], dtype=np.int32), (12, 1))
        aff, ppmi, c_i, c_ij = cve.compute_window_pmi_affinity([doc0, doc1], win_size=8, n_experts=16)
        self.assertTrue(np.allclose(ppmi, ppmi.T))
        self.assertTrue(np.all(ppmi >= 0.0))
        self.assertTrue(np.all(np.diag(ppmi) == 0.0))
        self.assertTrue(np.all(np.diag(aff) == 0.0))
        # Because doc boundaries are never crossed, cross-doc co-occurrence c_ij[0, 4] MUST be 0!
        self.assertEqual(float(c_ij[0, 4]), 0.0)
        self.assertGreater(float(c_ij[0, 1]), 0.0)
        self.assertGreater(float(ppmi[0, 1]), float(ppmi[0, 4]))

    def test_tiered_fiedler_reduces_2m_page_touches_and_q4ep_roundtrip(self) -> None:
        # Construct structured co-activation traces across 256 experts (32 disjoint 8-expert topic clusters,
        # scattered across non-adjacent IDs modulo 32 so identity order touches ~8x more 2 MiB pages!)
        rng = np.random.default_rng(1382)
        n_experts = 256
        sizes = np.full(n_experts, 860_160, dtype=np.int64)  # real FITQ ~840 KiB expert size
        # Zipf cluster weights so hot clusters dominate
        cluster_probs = 1.0 / np.power(np.arange(1, 33, dtype=np.float64), 1.35)
        cluster_probs /= cluster_probs.sum()

        def _gen_trace(n_tok: int, seed: int) -> np.ndarray:
            r = np.random.default_rng(seed)
            out = np.zeros((n_tok, 8), dtype=np.int32)
            t = 0
            while t < n_tok:
                cid = int(r.choice(32, p=cluster_probs))
                # Scattered expert IDs for cluster `cid`: cid, cid+32, cid+64, ..., cid+224
                members = [cid + 32 * k for k in range(8)]
                run = min(n_tok - t, int(r.integers(4, 12)))
                for _ in range(run):
                    out[t] = members
                    t += 1
            return out

        tr = _gen_trace(512, seed=101)
        ev = _gen_trace(512, seed=202)
        aff, _ppmi, c_i, _ = cve.compute_window_pmi_affinity(tr, win_size=8, n_experts=n_experts)
        n2o, o2n = cve.cluster_layer_experts(aff, c_i, sizes)
        self.assertTrue(np.array_equal(o2n[n2o], np.arange(n_experts, dtype=np.uint32)))

        base = cve.evaluate_2m_page_touches(ev, sizes, np.arange(n_experts, dtype=np.uint32))
        cl = cve.evaluate_2m_page_touches(ev, sizes, n2o)
        # Clustering MUST slash 2 MiB page touches dramatically on both B=4 and B=8!
        self.assertLess(cl["B4_mean_pages"], base["B4_mean_pages"] * 0.70)
        self.assertLess(cl["B8_mean_pages"], base["B8_mean_pages"] * 0.70)

        # Q4EP binary save/load round-trip
        perm_2d = np.stack([n2o, np.roll(n2o, 7)], axis=0)
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "perm.q4ep"
            sha = cve.save_q4ep_binary(ep, perm_2d)
            self.assertEqual(len(sha), 64)
            got_n2o, got_o2n = cve.load_q4ep_binary(ep)
            self.assertTrue(np.array_equal(got_n2o, perm_2d))
            for l in range(2):
                self.assertTrue(np.array_equal(got_o2n[l, got_n2o[l]], np.arange(n_experts, dtype=np.uint32)))

    def test_0ulp_router_moe_equivalence_bf16_and_p12b(self) -> None:
        rng = np.random.default_rng(2026)
        n_exp, hidden, inter = 32, 256, 32
        w_f32 = rng.standard_normal((n_exp, hidden)).astype(np.float32) * 0.3
        w_u16 = (w_f32.view(np.uint32) >> 16).astype(np.uint16)
        w_u16 = np.where(w_u16 == 0x8000, np.uint16(0), w_u16)

        eg = rng.standard_normal((n_exp, inter, hidden)).astype(np.float32) * 0.1
        eu = rng.standard_normal((n_exp, inter, hidden)).astype(np.float32) * 0.1
        ed = rng.standard_normal((n_exp, hidden, inter)).astype(np.float32) * 0.1
        x = rng.standard_normal((6, hidden)).astype(np.float32)
        n2o = rng.permutation(n_exp).astype(np.uint32)

        # 1) Direct mathematical 0-ULP Router + SwiGLU MoE equivalence
        eq = cve.verify_router_moe_0ulp_equivalence(w_u16, eg, eu, ed, n2o, x, top_k=8)
        self.assertTrue(eq["bit_exact_0ulp"], f"Expected 0-ULP bit-exactness, got {eq}")
        self.assertEqual(eq["max_abs_diff"], 0.0)

        # 2) P12B packed router round-trip permutation -> exact 0-ULP bit identity!
        p12_blob, _ = p12.encode_p12_bf16(w_u16, split256=True)
        perm_p12_blob, rinfo = cve.permute_router_blob_0ulp(
            p12_blob,
            qtype=cve.Q4_QT_HVX_P12_BF16,
            layout_mode=cve.Q4_LAYOUT_HVX_P12,
            n_rows=n_exp,
            k_cols=hidden,
            new_to_old=n2o,
        )
        self.assertEqual(rinfo["kind"], "p12_bf16")
        self.assertEqual(len(perm_p12_blob), len(p12_blob))
        dec_perm, _ = p12.decode_p12_bf16(perm_p12_blob, use_vlut32_sim=True)
        self.assertTrue(np.array_equal(dec_perm, w_u16[n2o]))

    def test_end_to_end_q4rm_repack_bf16_p12_2m_align_and_mtp(self) -> None:
        rng = np.random.default_rng(99)
        n_layers, n_experts, hidden = 2, 32, 256
        n2o_2d = np.stack([rng.permutation(n_experts), rng.permutation(n_experts)], axis=0).astype(np.uint32)

        with tempfile.TemporaryDirectory() as td:
            in_p = Path(td) / "in_mini.q4rm"
            out_p = Path(td) / "out_clustered.q4rm"
            truth = _build_mini_q4rm_with_bf16_and_p12_routers(
                in_p, n_layers=n_layers, n_experts=n_experts, hidden=hidden, with_mtp=True
            )

            rep = cve.repack_q4rm_clustered_experts(
                in_p, out_p, n2o_2d, layer_align_bytes=cve.PAGE_2M, verify=True
            )
            self.assertTrue(rep["expert_data_2m_aligned"])
            self.assertEqual(rep["expert_data_off"] % cve.PAGE_2M, 0)
            self.assertEqual(rep["routers_permuted_0ulp"], 2)
            self.assertTrue(rep["verify"]["verified"])
            self.assertEqual(rep["verify"]["routers_verified_0ulp"], 2)

            # Inspect output .q4rm directly to confirm per-layer 2 MiB alignment, router decoding, & expert payload identity
            with out_p.open("rb") as fo:
                hdr = fo.read(cve.Q4_HEADER_BYTES)
                segs = struct.unpack_from("<16Q", hdr, 192)
                t_off, t_cnt, e_off, e_cnt = segs[0], segs[1], segs[2], segs[3]
                fo.seek(e_off)
                eraw = fo.read(e_cnt * 128)
                for lid in range(n_layers):
                    first_ed = struct.unpack_from(cve._EDESC_FMT, eraw, (lid * n_experts) * 128)
                    self.assertEqual(first_ed[0] % cve.PAGE_2M, 0, f"Layer {lid} expert slab not 2 MiB aligned!")
                    for new_j in range(n_experts):
                        ed = struct.unpack_from(cve._EDESC_FMT, eraw, (lid * n_experts + new_j) * 128)
                        fo.seek(ed[0])
                        got_blob = fo.read(ed[1])
                        old_e = int(n2o_2d[lid, new_j])
                        self.assertEqual(got_blob, truth["exp_blobs"][lid * n_experts + old_e])

                # Confirm blk.40 MTP experts preserved verbatim
                for m_e in range(n_experts):
                    ed = struct.unpack_from(cve._EDESC_FMT, eraw, (n_layers * n_experts + m_e) * 128)
                    fo.seek(ed[0])
                    self.assertEqual(fo.read(ed[1]), truth["exp_blobs"][n_layers * n_experts + m_e])

                # Confirm decoded routers in output .q4rm produce 0-ULP exact MoE output!
                fo.seek(t_off)
                traw = fo.read(t_cnt * 128)
                for i in range(t_cnt):
                    td_u = struct.unpack_from(cve._TDESC_FMT, traw, i * 128)
                    if td_u[22] == cve.Q4_TID_FFN_GATE_INP and td_u[23] < n_layers:
                        lid = td_u[23]
                        fo.seek(td_u[0])
                        rblob = fo.read(td_u[1])
                        if td_u[24] == cve.Q4_QT_BF16:
                            dec_u16 = np.frombuffer(rblob, dtype="<u2").reshape(n_experts, hidden)
                        else:
                            dec_u16, _ = p12.decode_p12_bf16(rblob, use_vlut32_sim=True)
                        self.assertTrue(np.array_equal(dec_u16, truth["routers_u16"][lid][n2o_2d[lid]]))


class TestBuildV7Calib(unittest.TestCase):
    def test_v7_schema_counts_and_permissive_licenses(self) -> None:
        a1 = b7.build_v7_schema_audit(scale_mult=1)
        a2 = b7.build_v7_schema_audit(scale_mult=2)
        self.assertEqual(a1["v6b_base_rows"], 256)
        self.assertEqual(a1["v7_extension_rows"], 64)
        self.assertEqual(a1["calib_total_rows"], 320)
        self.assertEqual(a2["calib_total_rows"], 640)
        self.assertEqual(a1["eval_total_rows"], 40)
        self.assertTrue(a1["all_licenses_permissive"])
        self.assertTrue(a2["all_licenses_permissive"])
        self.assertEqual(a1["calib_by_sub_domain"]["android_ui_tree_json"], 24)
        self.assertEqual(a1["calib_by_sub_domain"]["arabic_rtl_cua_ocr"], 16)
        self.assertEqual(a1["calib_by_sub_domain"]["parallel_tool_noca_refusal"], 16)
        self.assertEqual(a1["calib_by_sub_domain"]["visual_grounding_bbox"], 8)

    def test_v7_offline_self_test_zero_overlap_and_diversity(self) -> None:
        st = b7.run_offline_self_test()
        self.assertTrue(st["self_test_passed"])
        self.assertEqual(st["v7_extra_train_rows"], 64)
        self.assertEqual(st["v7_eval_rows"], 40)
        ov = st["overlap_audit"]
        self.assertTrue(ov["passed"])
        self.assertEqual(ov["sha256_overlaps"], 0)
        self.assertEqual(ov["ngram13_overlaps"], 0)
        self.assertEqual(ov["char64_overlaps"], 0)
        for m_k, m_v in st["markers"].items():
            self.assertTrue(m_v, f"Missing marker: {m_k}")

        # Negative test: injecting a 13-gram copy MUST trip verify_zero_overlap!
        shared = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen"
        bad = b7.verify_zero_overlap([f"prefix {shared} suffix"], [f"other {shared} tail"])
        self.assertFalse(bad["passed"])
        self.assertGreater(bad["ngram13_overlaps"], 0)
        self.assertGreater(bad["char64_overlaps"], 0)

    def test_v7_calib_dry_run_self_test_and_write_cli(self) -> None:
        r_dry = subprocess.run([sys.executable, str(THIS_DIR / "build_v7_calib.py"), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(r_dry.returncode, 0, r_dry.stderr)
        d_obj = json.loads(r_dry.stdout)
        self.assertEqual(d_obj["schema_1x"]["calib_total_rows"], 320)
        self.assertEqual(d_obj["schema_pool"]["calib_total_rows"], 640)

        r_st = subprocess.run([sys.executable, str(THIS_DIR / "build_v7_calib.py"), "--self-test"], capture_output=True, text=True)
        self.assertEqual(r_st.returncode, 0, r_st.stderr)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            out_ex = td_p / "v7_extra.jsonl.gz"
            out_ev = td_p / "v7_eval.jsonl.gz"
            out_m = td_p / "manifest.json"
            rc = b7.main([
                "--ebss-pool-mult", "2",
                "--out-v7-extra", str(out_ex),
                "--out-eval", str(out_ev),
                "--out-manifest", str(out_m),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_ex.is_file() and out_ev.is_file() and out_m.is_file())
            man = json.loads(out_m.read_text(encoding="utf-8"))
            self.assertTrue(man["overlap_audit"]["passed"])
            self.assertEqual(man["overlap_audit"]["train_docs"], 128)
            self.assertEqual(man["overlap_audit"]["eval_docs"], 40)


class TestPlanV7WidthMap(unittest.TestCase):
    @staticmethod
    def _make_v7_8dom_sens() -> tuple[dict[str, Any], list[tuple[int, int]]]:
        sens = tv6._make_synthetic_sens()
        domains = ["multilingual", "cua", "chat", "agentic", "code", "stem", "structured", "long_context"]
        sens["domains"] = domains
        base_rc = next(iter(sens["route_counts"].values()))
        sens["route_counts"] = {d: {lid: list(c) for lid, c in base_rc.items()} for d in domains}
        sens["domain_units"] = {}
        for di, dom in enumerate(domains):
            mul = 2.0 if dom == "multilingual" else (1.7 if dom == "cua" else (1.4 if dom == "chat" else 1.0 + 0.05 * di))
            sens["domain_units"][dom] = {k: {bk: float(bv) * mul for bk, bv in v.items()} for k, v in sens["units"].items()}
        # Inject L36-39 high-share (>= 3%) down_proj spikes on cua & multilingual
        re_map: dict[str, dict[str, dict[str, list[float]]]] = {
            "gate_up": {d: {} for d in domains},
            "down": {d: {} for d in domains},
        }
        spiked: list[tuple[int, int]] = []
        for lid in range(40):
            for d in domains:
                re_map["gate_up"][d][str(lid)] = [1.0] * 256
                re_map["down"][d][str(lid)] = [1.0] * 256
            if lid >= 36:
                re_map["down"]["cua"][str(lid)][17] = 14.0
                re_map["down"]["multilingual"][str(lid)][33] = 14.0
                spiked.extend([(lid, 17), (lid, 33)])
        sens["routed_energy"] = re_map
        return sens, spiked

    def test_v7_two_stage_pins_cap_zero_q1_and_fail_closed_auditor(self) -> None:
        sens, spiked = self._make_v7_8dom_sens()
        wm, rm, rep = p7.plan_v7_width_map(sens, floor_width_map_path=None, drop_w1_sign=True)

        self.assertEqual(wm["format"], "qf-widthmap/1")
        self.assertEqual(len(wm["groups"]), 20_902)
        self.assertLessEqual(rep["projected_v7_q4rm_bytes"], p7.V7_DEFAULT_MAX_Q4RM_BYTES)
        self.assertTrue(rep["pin_audit"]["all_pins_passed"])
        self.assertEqual(rep["pin_audit"]["q1_0_count"], 0)
        self.assertEqual(rep["hard_protection_pins"]["gdn_recurrent_state_S"], "FP32")
        self.assertEqual(rep["hard_protection_pins"]["lm_head_tid2"], "W6_G64")
        self.assertEqual(rep["t5_protected_dense_count"], 11)
        self.assertGreater(len(rep["stage1_degrade_one_top15"]), 10)

        # Verify hard pins directly on output groups
        for lid in (0, 1):
            self.assertEqual(wm["groups"][f"model.language_model.layers.{lid}.linear_attn.out_proj"], "t5")
        for lid in (11, 15, 19):
            self.assertEqual(wm["groups"][f"model.language_model.layers.{lid}.self_attn.o_proj"], "t6")
        for lid, e in spiked:
            tok = wm["groups"][f"model.language_model.layers.{lid}.mlp.experts.{e}.down"]
            self.assertGreaterEqual(p7.CODE_RANK[tok], p7.CODE_RANK["2.5"])

        # Negative fail-closed tests on audit_v7_protection_pins:
        bad_q1 = {"groups": dict(wm["groups"])}
        bad_q1["groups"]["model.language_model.layers.0.mlp.experts.0.down"] = "1"
        with self.assertRaises(AssertionError):
            p7.audit_v7_protection_pins(bad_q1, rm, projected_q4rm_bytes=rep["projected_v7_q4rm_bytes"], max_q4rm_bytes=p7.V7_DEFAULT_MAX_Q4RM_BYTES)

        bad_l0 = {"groups": dict(wm["groups"])}
        bad_l0["groups"]["model.language_model.layers.0.linear_attn.out_proj"] = "4"
        with self.assertRaises(AssertionError):
            p7.audit_v7_protection_pins(bad_l0, rm, projected_q4rm_bytes=rep["projected_v7_q4rm_bytes"], max_q4rm_bytes=p7.V7_DEFAULT_MAX_Q4RM_BYTES)

        with self.assertRaises(AssertionError):
            p7.audit_v7_protection_pins(wm, rm, projected_q4rm_bytes=p7.V7_DEFAULT_MAX_Q4RM_BYTES + 4096, max_q4rm_bytes=p7.V7_DEFAULT_MAX_Q4RM_BYTES)

    def test_v7_monotonic_zero_downgrade_floor_and_cli_roundtrip(self) -> None:
        v5a_wm = V5_DIR / "auto_width_map_v5a.json"
        self.assertTrue(v5a_wm.is_file())
        sens, _ = self._make_v7_8dom_sens()
        wm, _rm, rep = p7.plan_v7_width_map(sens, floor_width_map_path=v5a_wm, v5a_width_map_path=v5a_wm)
        self.assertEqual(rep["floor_mode"], "monotonic_zero_downgrade")
        self.assertEqual(rep["monotonic_downgrades_vs_floor"], 0)
        self.assertGreater(rep["promoted_over_floor_count"], 0)
        self.assertLessEqual(rep["projected_v7_q4rm_bytes"], p7.V7_DEFAULT_MAX_Q4RM_BYTES)
        for dom, pct in rep["per_domain_expert_kl_delta_pct"].items():
            self.assertLess(pct, 0.0, f"Domain {dom} regressed vs floor: {pct:+.2f}%")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sens_p = td_p / "sens.json"
            sens_p.write_text(json.dumps(sens), encoding="utf-8")
            out_wm = td_p / "v7_wm.json"
            out_rm = td_p / "v7_rm.json"
            out_rep = td_p / "v7_rep.json"
            rc = p7.main([
                "--sensitivity", str(sens_p),
                "--floor-width-map", str(v5a_wm),
                "--out-fitq-map", str(out_wm),
                "--out-repack-map", str(out_rm),
                "--out-report", str(out_rep),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_wm.is_file() and out_rm.is_file() and out_rep.is_file())
            self.assertEqual(len(json.loads(out_wm.read_text(encoding="utf-8"))["groups"]), 20_902)


class TestProbeDegradeOneKL(unittest.TestCase):
    def test_sensitive_layer_detection_resume_and_plan_v7_handoff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v7_probe_") as td:
            tdp = Path(td)
            ckpt = tdp / "probe_ckpt.json"

            # 1) Full deterministic synthetic probe: injected sensitive layers (1, 3) MUST dominate Delta-KL
            res = pdk.run_synthetic_degrade_one_probe(
                num_layers=8,
                hidden_dim=64,
                vocab_size=128,
                tokens_per_domain=16,
                sensitive_layers=(1, 3),
                sensitive_gain=4.5,
                checkpoint_path=ckpt,
                resume=False,
                save_every=4,
                seed=20260417,
            )
            self.assertEqual(res["total_units"], 16)
            self.assertEqual(res["domains"], list(pdk.V7_PROBE_DOMAINS))
            ur = res["unit_results"]

            sens_dkls = [ur["L1.ssm_out"]["weighted_dkl"], ur["L3.qsa_o"]["weighted_dkl"]]
            non_sens_attn = [
                ur[f"L{l}.qsa_o" if (l % 4 == 3) else f"L{l}.ssm_out"]["weighted_dkl"]
                for l in range(8)
                if l not in (1, 3)
            ]
            self.assertGreater(
                min(sens_dkls),
                max(non_sens_attn) * 2.0,
                f"Sensitive layers {sens_dkls} did not strongly exceed non-sensitive {non_sens_attn}",
            )
            for rec in ur.values():
                for dom in pdk.V7_PROBE_DOMAINS:
                    self.assertGreaterEqual(rec["per_domain"][dom]["fwd_kl"], 0.0)
                    self.assertGreaterEqual(rec["per_domain"][dom]["rev_kl"], 0.0)

            # 2) Strict --resume checkpoint test: keep 6 completed units, resume remaining 10
            partial_ckpt = tdp / "partial_ckpt.json"
            first6 = dict(list(ur.items())[:6])
            partial_ckpt.write_text(
                json.dumps({"schema": "harmony_v7_degrade_one_ckpt_v1", "unit_results": first6}),
                encoding="utf-8",
            )
            res_resumed = pdk.run_synthetic_degrade_one_probe(
                num_layers=8,
                hidden_dim=64,
                vocab_size=128,
                tokens_per_domain=16,
                sensitive_layers=(1, 3),
                sensitive_gain=4.5,
                checkpoint_path=partial_ckpt,
                resume=True,
                save_every=4,
                seed=20260417,
            )
            self.assertEqual(res_resumed["resumed_units"], 6)
            self.assertEqual(res_resumed["newly_probed_units"], 10)
            self.assertEqual(res_resumed["unit_results"], res["unit_results"])

            # 3) Clean handoff into plan_v7_width_map.py via merge_degrade_one_into_sensitivity!
            base_sens, _ = TestPlanV7WidthMap._make_v7_8dom_sens()
            # Boost L5.ssm_out strongly in probe report and confirm plan_v7 picks it for t5 protection
            boosted = json.loads(json.dumps(res))
            boosted["unit_results"]["L5.ssm_out"]["weighted_dkl"] = 5.0
            for dom in pdk.V7_PROBE_DOMAINS:
                boosted["unit_results"]["L5.ssm_out"]["per_domain"][dom]["fwd_kl"] = 5.0
            merged_sens = pdk.merge_degrade_one_into_sensitivity(base_sens, boosted)
            wm, _rm, rep = p7.plan_v7_width_map(merged_sens, floor_width_map_path=None, drop_w1_sign=True)
            self.assertEqual(len(wm["groups"]), 20_902)
            self.assertTrue(rep["pin_audit"]["all_pins_passed"])
            self.assertEqual(rep["pin_audit"]["q1_0_count"], 0)
            self.assertLessEqual(rep["projected_v7_q4rm_bytes"], p7.V7_DEFAULT_MAX_Q4RM_BYTES)
            self.assertEqual(
                wm["groups"]["model.language_model.layers.5.linear_attn.out_proj"],
                "t5",
                "High Degrade-One Delta-KL unit L5.ssm_out must be promoted to t5 by plan_v7_width_map",
            )

            # 4) CLI --dry-run check
            r_cli = subprocess.run(
                [sys.executable, str(THIS_DIR / "probe_degrade_one_kl.py"), "--dry-run", "--out", str(tdp / "cli.json")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
            self.assertEqual(json.loads(r_cli.stdout)["schema"], "harmony_v7_degrade_one_kl_v1")


class TestRecalibrateRouterNormsV7(unittest.TestCase):
    def test_zero_byte_focal_kl_reduction_and_frozen_bit_identity(self) -> None:
        # 1) Whitelist must accept ONLY routers, shared-expert gates, and 1D norms (+0 B!)
        for ok_name in (
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.12.mlp.shared_expert_gate.weight",
            "model.language_model.layers.3.input_layernorm.weight",
            "model.language_model.layers.3.post_attention_layernorm.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.language_model.layers.3.self_attn.k_norm.weight",
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.language_model.norm.weight",
        ):
            self.assertTrue(rrn.is_recalibratable_param_name(ok_name), f"Rejected valid param: {ok_name}")
        for bad_name in (
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.embed_tokens.weight",
            "lm_head.weight",
        ):
            self.assertFalse(rrn.is_recalibratable_param_name(bad_name), f"Accepted frozen param: {bad_name}")

        # 2) Focal 2.5x weighting on Arabic RTL and CUA/JSON/<tool_call> tokens
        wt = rrn.build_focal_token_weights(["<tool_call>", '"bounds"', "بسم", "hello", "node_7"])
        np.testing.assert_allclose(wt, [2.5, 2.5, 2.5, 1.0, 2.5], atol=1e-6)

        # 3) Synthetic MoE recalibration strictly lowers KL while leaving frozen weights bit-identical (+0 B)
        with tempfile.TemporaryDirectory(prefix="v7_recal_") as td:
            tdp = Path(td)
            out_d = tdp / "router_norm_deltas_v7.safetensors"
            out_r = tdp / "recalib_report_v7.json"
            rep = rrn.recalibrate_synthetic_moe_numpy(
                steps=80,
                focal_weight=2.5,
                out_deltas_path=out_d,
                out_report_path=out_r,
                seed=20260417,
            )
            self.assertEqual(rep["extra_runtime_bytes"], 0)
            self.assertEqual(rep["extra_tensor_count"], 0)
            self.assertTrue(rep["frozen_weights_bit_identical"])
            self.assertEqual(rep["frozen_hashes_before"], rep["frozen_hashes_after"])
            self.assertLess(
                rep["kl_after_weighted"],
                rep["kl_before_weighted"] * 0.85,
                f"Expected >= 15% weighted KL reduction, got {rep}",
            )
            self.assertLess(rep["kl_after_focal_cua_ar"], rep["kl_before_focal_cua_ar"])
            self.assertTrue(out_d.is_file() and out_r.is_file())
            self.assertIsNotNone(rep["deltas_sha256"])

            # CLI --self-test check
            r_cli = subprocess.run(
                [sys.executable, str(THIS_DIR / "recalibrate_router_norms_v7.py"), "--self-test"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_cli.returncode, 0, r_cli.stderr)
            c_rep = json.loads(r_cli.stdout)
            self.assertLess(c_rep["kl_after_weighted"], c_rep["kl_before_weighted"])


class TestRunV7A100MasterSh(unittest.TestCase):
    def test_bash_syntax_and_dry_run(self) -> None:
        sh_path = THIS_DIR / "run_v7_a100_master.sh"
        self.assertTrue(sh_path.is_file())
        txt = sh_path.read_text(encoding="utf-8")
        # Confirm every required V7 stage & operational lesson is wired
        for needle in (
            "build_v7_calib.py",
            "probe_degrade_one_kl.py",
            "--save-every",
            "--resume",
            "plan_v7_width_map.py",
            "fitq.convert",
            "fitq.verify",
            "recalibrate_router_norms_v7.py",
            "fitq.distill",
            "cluster_v7_experts.py",
            "build_stratified_frspec_vocab.py",
            "ninja",
            "/dev/shm",
            'rm -rf "${HOUT_DIR}"',
        ):
            self.assertIn(needle, txt, f"run_v7_a100_master.sh missing required stage/guard: {needle}")

        if os.name == "nt":
            wsl = shutil.which("wsl")
            self.assertIsNotNone(wsl, "WSL bash required on Windows for bash -n verification")
            assert wsl is not None
            resolved = str(sh_path.resolve())
            wsl_path = f"/mnt/{resolved[0].lower()}{resolved[2:].replace(chr(92), '/')}"
            bash_n = subprocess.run([wsl, "bash", "-n", wsl_path], capture_output=True, text=True, timeout=30)
            self.assertEqual(bash_n.returncode, 0, f"bash -n failed: {bash_n.stderr}")
            dry = subprocess.run([wsl, "bash", wsl_path, "--dry-run"], capture_output=True, text=True, timeout=30)
            self.assertEqual(dry.returncode, 0, f"run_v7_a100_master.sh --dry-run failed: {dry.stderr}")
            self.assertIn("Harmony V7 Pipeline Done (DRY_RUN=1)", dry.stdout)
        else:
            bash_n = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, timeout=30)
            self.assertEqual(bash_n.returncode, 0, f"bash -n failed: {bash_n.stderr}")
            dry = subprocess.run(["bash", str(sh_path), "--dry-run"], capture_output=True, text=True, timeout=30)
            self.assertEqual(dry.returncode, 0, f"run_v7_a100_master.sh --dry-run failed: {dry.stderr}")
            self.assertIn("Harmony V7 Pipeline Done (DRY_RUN=1)", dry.stdout)


class TestV7DirectoryHygiene(unittest.TestCase):
    def test_spdx_crlf_hygiene_compile_and_cli_help(self) -> None:
        p_u = "C:" + "\\\\" + "Users"
        p_d = "D:" + "\\\\" + "AI"
        p_q = "D:" + "\\\\" + "Qwen4"
        leak_re = re.compile(rf"{p_u}|{p_d}|{p_q}|192\.168\.|10\.\d+\.\d+\.\d+")

        py_scripts = []
        for p in sorted(THIS_DIR.glob("*")):
            if not p.is_file():
                continue
            self.assertNotIn(p.suffix, (".so", ".bak", ".tmp"), f"Stray temp file in v7/: {p.name}")
            b = p.read_bytes()
            self.assertEqual(b.count(b"\r\n"), 0, f"CRLF found in {p.name}")
            txt = b.decode("utf-8", errors="replace")
            self.assertEqual(leak_re.findall(txt), [], f"Hygiene leak in {p.name}")
            if p.suffix in (".py", ".sh", ".md", ".c"):
                self.assertIn("SPDX-License-Identifier: Apache-2.0", txt[:400], f"Missing SPDX in {p.name}")
            if p.suffix == ".py":
                py_compile.compile(str(p), doraise=True)
                if not p.name.startswith("test_"):
                    py_scripts.append(p)

        for sp in py_scripts:
            r = subprocess.run([sys.executable, str(sp), "--help"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{sp.name} --help failed: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
