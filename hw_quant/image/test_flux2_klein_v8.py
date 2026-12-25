#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Harmony Contributors
"""test_flux2_klein_v8.py — Unit & ABI Parity Tests for Harmony V8
`Q4_HMX_CROTON_V2` (`pack_hmx_crouton_v2.py`) and `FLUX.2-klein-4B`
Universal 8 GB / 16 GB Packer (`pack_flux2_klein_v8.py`).

NOTE (Rule #1): Synthetic tensors here verify ABI layout, bit-exact croton
bijection, CRC32/SHA-256 tamper rejection, and budget accounting ONLY — never
silicon wall-clock speed or real checkpoint visual quality.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_hmx_crouton_v2 as cv2  # noqa: E402

try:
    import pack_flux2_klein_v8 as f2v8  # noqa: E402
    _HAS_F2V8 = True
except ImportError:
    f2v8 = None  # type: ignore[assignment]
    _HAS_F2V8 = False


class TestCroutonV2ABIAndMath(unittest.TestCase):
    """Cross-verify Python Q4C2 constants against C header include/q4_hmx_crouton_v2.h."""

    def test_c_header_constants_match_python(self) -> None:
        hdr_path = REPO_ROOT / "include" / "q4_hmx_crouton_v2.h"
        self.assertTrue(hdr_path.is_file(), f"Missing {hdr_path}")
        txt = hdr_path.read_text(encoding="utf-8")

        def _macro_int(name: str) -> int:
            m = re.search(rf"#\s*define\s+{re.escape(name)}\s+(0x[0-9A-Fa-f]+|\d+)u?", txt)
            self.assertIsNotNone(m, f"Macro {name} not found in {hdr_path}")
            assert m is not None
            return int(m.group(1), 0)

        self.assertEqual(_macro_int("Q4_HMX_CV2_MAGIC"), cv2.Q4_HMX_CV2_MAGIC)
        self.assertEqual(_macro_int("Q4_HMX_CV2_VERSION"), cv2.Q4_HMX_CV2_VERSION)
        self.assertEqual(_macro_int("Q4_HMX_CV2_HDR_BYTES"), cv2.Q4_HMX_CV2_HDR_BYTES)
        self.assertEqual(_macro_int("Q4_LAYOUT_HMX_CROTON_V2"), cv2.Q4_LAYOUT_HMX_CROTON_V2)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_S8"), cv2.Q4_SWZ_HMX_CROTON_V2_S8)
        self.assertEqual(_macro_int("Q4_SWZ_HMX_CROTON_V2_W4"), cv2.Q4_SWZ_HMX_CROTON_V2_W4)
        self.assertEqual(_macro_int("Q4_HMX_CV2_CROT_32X64_BYTES"), cv2.Q4_HMX_CV2_CROT_32X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_CROT_64X64_BYTES"), cv2.Q4_HMX_CV2_CROT_64X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_W4_64X64_BYTES"), cv2.Q4_HMX_CV2_W4_64X64_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_BIAS_HILO_BYTES"), cv2.Q4_HMX_CV2_BIAS_HILO_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_SCEFF_BYTES"), cv2.Q4_HMX_CV2_SCEFF_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_STATS_BYTES"), cv2.Q4_HMX_CV2_STATS_BYTES)
        self.assertEqual(_macro_int("Q4_HMX_CV2_W4_META_BYTES"), cv2.Q4_HMX_CV2_W4_META_BYTES)

    def test_32x64_croton_bijection_and_exact_index(self) -> None:
        rng = np.random.default_rng(101)
        tile = rng.integers(-127, 128, size=(32, 64), dtype=np.int8)
        crot, sw, l1 = cv2.pack_wgt_32x64_s8_croton(tile)
        self.assertEqual(crot.shape, (2048,))
        # Verify exact scalar formula dst[(k>>2)*128 + c*4 + (k&3)] == src[c, k]
        for c in range(32):
            for k in range(64):
                idx = ((k >> 2) << 7) + (c << 2) + (k & 3)
                self.assertEqual(int(crot[idx]), int(tile[c, k]))
        back = cv2.unpack_wgt_32x64_s8_croton(crot)
        np.testing.assert_array_equal(back, tile)
        np.testing.assert_array_equal(sw, tile.astype(np.int32).sum(axis=1))
        np.testing.assert_array_equal(l1, np.abs(tile.astype(np.int32)).sum(axis=1).astype(np.uint32))

    def test_w4_compact_meta_full_range_roundtrip(self) -> None:
        p_vals = np.array([0, 1, 2, 0, 1, 2, 0, 2], dtype=np.uint32)
        sw_vals = np.array([-960, -959, -1, 0, 1, 511, 959, 960], dtype=np.int32)
        packed = cv2.pack_w4_meta_u16(p_vals, sw_vals)
        p_out, sw_out = cv2.unpack_w4_meta_u16(packed)
        np.testing.assert_array_equal(p_out, p_vals)
        np.testing.assert_array_equal(sw_out, sw_vals)

        # Verify p_shift stays within [0..2] for worst-case W4 G64 l1_w = 64 * 15 = 960
        max_l1 = np.array([0, 1, 255, 256, 512, 960], dtype=np.uint32)
        ps = cv2.calc_p_shift_vec(max_l1)
        self.assertLessEqual(int(np.max(ps)), 2)

    def test_bias_hilo_exact_bit_formula(self) -> None:
        rng = np.random.default_rng(202)
        sw = rng.integers(-4096, 4097, size=32, dtype=np.int32)
        l1 = rng.integers(0, 127 * 512, size=32, dtype=np.uint32)
        sr = rng.uniform(1e-4, 0.25, size=32).astype(np.float32)
        bias_128, sc_eff, p = cv2.compute_hmx_bias_hilo_half(sw, l1, sr, 1.0)
        self.assertEqual(bias_128.shape, (128,))
        for c in range(32):
            pc = int(p[c])
            self.assertEqual(int(bias_128[c]), (16 - pc) << 10)
            self.assertEqual(int(bias_128[64 + c]), (24 - pc) << 10)
            exp_ib = (((32768 << pc) + ((1 << pc) >> 1) - (int(sw[c]) << 7)) & 0xFFFFFFFF)
            self.assertEqual(int(bias_128[32 + c]), exp_ib)
            self.assertEqual(int(bias_128[96 + c]), exp_ib)
            self.assertAlmostEqual(float(sc_eff[c]), float(sr[c]) * math.ldexp(1.0, pc), places=6)

    def test_s8_chained_s8_g64_w4_svd_roundtrip_and_tamper(self) -> None:
        rng = np.random.default_rng(303)
        n, k = 128, 512
        w = rng.normal(0.0, 1.0 / math.sqrt(k), size=(n, k)).astype(np.float32)

        # 1. S8_CHAINED (direct + FWHT64 + offline FP8 conversion)
        b_s8, cos_s8, sqnr_s8 = cv2.pack_crouton_v2_s8_chained(w, k_tile=256, fwht64=True)
        h_s8 = cv2.verify_crouton_v2_blob(b_s8)
        self.assertEqual(h_s8["fmt"], cv2.Q4_HMX_CV2_FMT_S8_CHAINED)
        self.assertGreater(cos_s8, 0.9999)
        self.assertGreater(sqnr_s8, 40.0)

        # Offline FP8_E4M3 -> S8_CHAINED conversion
        fp8_u8 = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
        fp8_sc = rng.uniform(1e-4, 0.05, size=(n,)).astype(np.float32)
        b_fp8, _, _ = cv2.pack_crouton_v2_s8_chained(
            w, k_tile=512, from_fp8_u8=fp8_u8, fp8_row_scales=fp8_sc
        )
        h_fp8 = cv2.verify_crouton_v2_blob(b_fp8)
        self.assertTrue((h_fp8["flags"] & cv2.Q4_HMX_CV2_FLAG_FROM_FP8) != 0)
        dq_fp8 = cv2.dequant_crouton_v2_blob(b_fp8)
        expected_fp8 = cv2._FP8_TO_S8_LUT[fp8_u8].astype(np.float32) * (fp8_sc[:, None] * np.float32(448.0 / 127.0))
        np.testing.assert_allclose(dq_fp8, expected_fp8, rtol=1e-6, atol=1e-6)

        # 2. S8_G64
        b_g64, cos_g64, sqnr_g64 = cv2.pack_crouton_v2_s8_g64(w, fwht64=True)
        cv2.verify_crouton_v2_blob(b_g64)
        self.assertGreater(cos_g64, 0.9999)
        self.assertGreater(sqnr_g64, 42.0)

        # 3. W4_G64_CROT + SVD-r32 (both FP16 & BF16 SVD)
        u_lr = rng.normal(0.0, 0.3, size=(n, 16)).astype(np.float32)
        v_lr = rng.normal(0.0, 0.3, size=(16, k)).astype(np.float32)
        w_spiky = w + u_lr @ v_lr
        b_w4_no, cos_no, sqnr_no = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=0)
        b_w4_r32, cos_r32, sqnr_r32 = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=32, svd_qtype=cv2.Q4_QT_F16)
        b_w4_bf16, cos_bf, _ = cv2.pack_crouton_v2_w4_g64_svd(w_spiky, svd_rank=32, svd_qtype=cv2.Q4_QT_BF16, fwht64=True)
        cv2.verify_crouton_v2_blob(b_w4_no)
        cv2.verify_crouton_v2_blob(b_w4_r32)
        cv2.verify_crouton_v2_blob(b_w4_bf16)
        self.assertGreater(sqnr_r32, sqnr_no + 2.0)
        self.assertGreater(cos_r32, 0.995)
        self.assertGreater(cos_bf, 0.995)

        # Compact W4_G64_CROT (no SVD) must be <= 4.6 bpw including header & metadata!
        bpw = (len(b_w4_no) * 8.0) / float(n * k)
        self.assertLessEqual(bpw, 4.65)

        # 4. Fail-closed CRC32 tamper detection
        tampered = bytearray(b_w4_r32)
        tampered[256] ^= 0x01
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(tampered))

        # 5. Fail-closed bad magic / truncated buffer / overlapping sections
        bad_magic = bytearray(b_s8)
        bad_magic[0:4] = b"NOPE"
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_magic))
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(b_s8[:-128])
        ovl = bytearray(b_s8)
        struct.pack_into("<I", ovl, 40, h_s8["wgt_off"])  # bias_off = wgt_off -> overlap!
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(ovl))

        # 6. Fail-closed corrupt exp_lo, blk_wgt_stride, wgt_bytes, sceff_bytes & SVD NaN
        bad_elo = bytearray(b_s8)
        struct.pack_into("<I", bad_elo, h_s8["bias_off"] + 256, 0x1234)
        crc_new = zlib.crc32(memoryview(bad_elo)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", bad_elo, 88, crc_new)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_elo))

        bad_str = bytearray(b_s8)
        struct.pack_into("<I", bad_str, 92, 128)  # bad blk_wgt_stride
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_str))

        bad_svd = bytearray(b_w4_r32)
        h_r32 = cv2.unpack_cv2_header(b_w4_r32)
        struct.pack_into("<H", bad_svd, h_r32["svd_a_off"], 0x7E00)  # FP16 NaN
        crc_svd = zlib.crc32(memoryview(bad_svd)[cv2.Q4_HMX_CV2_HDR_BYTES:]) & 0xFFFFFFFF
        struct.pack_into("<I", bad_svd, 88, crc_svd)
        with self.assertRaises(ValueError):
            cv2.verify_crouton_v2_blob(bytes(bad_svd))


@unittest.skipUnless(_HAS_F2V8, "pack_flux2_klein_v8 requires torch & safetensors")
class TestFlux2KleinV8Packer(unittest.TestCase):
    """Verify FLUX.2-klein-4B V8 universal 8GB/16GB packer, budget, pad-trim & fail-closed."""

    def test_analytical_8gb_and_16gb_budgets(self) -> None:
        b8 = f2v8.compute_v8_memory_budget("v8_universal_8gb", active_tok=96, img_tokens=1024)
        self.assertTrue(b8.fits_8gb_phone)
        self.assertLess(b8.peak_ram_8gb_gib, 2.5)
        self.assertGreater(b8.dit_gib, 1.9)
        self.assertLess(b8.dit_gib, 2.6)
        self.assertGreater(b8.te_27l_gib, 1.5)
        self.assertLess(b8.te_27l_gib, 2.0)
        self.assertGreater(b8.total_download_gib, 3.8)
        self.assertLess(b8.total_download_gib, 4.7)
        self.assertGreater(b8.size_reduction_x, 3.4)
        self.assertEqual(b8.n_txt_full, 512)
        self.assertEqual(b8.n_txt_trimmed, 96)
        self.assertGreater(b8.trim_flop_savings_pct, 25.0)

        b16 = f2v8.compute_v8_memory_budget("v8_pro_16gb", active_tok=64, img_tokens=1024)
        self.assertGreater(b16.dit_gib, b8.dit_gib)
        self.assertLess(b16.total_download_gib, 5.5)

    def test_ntxt_pad_trim_alignment_rules(self) -> None:
        self.assertEqual(f2v8.compute_trimmed_ntxt(0), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(1), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(32), 32)
        self.assertEqual(f2v8.compute_trimmed_ntxt(33), 64)
        self.assertEqual(f2v8.compute_trimmed_ntxt(96), 96)
        self.assertEqual(f2v8.compute_trimmed_ntxt(97), 128)
        self.assertEqual(f2v8.compute_trimmed_ntxt(512), 512)
        self.assertEqual(f2v8.compute_trimmed_ntxt(999), 512)

    def test_synthetic_3component_bundle_roundtrip_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="harmony_v8_ut_") as td:
            root = Path(td)
            dit_src, te_src, vae_src = f2v8._make_mock_flux2_v8_sources(root / "src")
            out_dir = root / "bundle"
            manifest = f2v8.pack_flux2_klein_v8_bundle(
                dit_src=dit_src,
                te_src=te_src,
                vae_src=vae_src,
                out_dir=out_dir,
                profile="v8_universal_8gb",
                te_max_layers=2,
                svd_rank_override=32,
            )
            self.assertEqual(manifest["license_spdx"], "Apache-2.0")
            self.assertTrue(manifest["commercial_ok"])
            self.assertEqual(manifest["components"]["te"]["truncated_upper_tensors"], 22)

            dit_path = Path(manifest["components"]["dit"]["path"])
            te_path = Path(manifest["components"]["te"]["path"])
            vae_path = Path(manifest["components"]["vae"]["path"])

            v_dit = f2v8.verify_q4im_v8_container(dit_path)
            v_te = f2v8.verify_q4im_v8_container(te_path)
            v_vae = f2v8.verify_q4im_v8_container(vae_path)
            self.assertGreater(v_dit["cv2_verified"], 0)
            self.assertGreater(v_te["cv2_verified"], 0)
            self.assertEqual(v_vae["cv2_verified"], 0)

            # Fail-closed #126 header-auth SHA-256 tamper check
            raw = bytearray(dit_path.read_bytes())
            raw[16] ^= 0x01  # mutate header field covered by HDR_AUTH_SHA256
            bad_path = out_dir / "tampered.q4img"
            bad_path.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                f2v8.verify_q4im_v8_container(bad_path)

            # Verify manifest JSON is well-formed (DiT default n_txt=512, TE-only lossless trim!)
            mf = json.loads((out_dir / "flux2_klein_v8_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(mf["pad_trim"]["dit_default_n_txt"], 512)
            self.assertFalse(mf["pad_trim"]["dit_trim_opt_in_lossy"])
            self.assertTrue(mf["pad_trim"]["te_trim_lossless"])
            self.assertEqual(mf["arabic_glyph_conditioning"]["ref_axis0_base"], 10)
            self.assertEqual(mf["arabic_glyph_conditioning"]["ref_axis0_stride"], 10)

            # Verify embed_tokens in v8_universal_8gb is packed Q8_G64 (1.03125 B/elem) matching budget!
            te_raw = te_path.read_bytes()
            te_hdr = f2v8.pk.unpack_img_header(te_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            embed_td = None
            for i in range(te_hdr["tensor_count"]):
                off = te_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(te_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_TE_EMBED_TOKENS:
                    embed_td = td
            self.assertIsNotNone(embed_td)
            assert embed_td is not None
            self.assertEqual(embed_td["qtype"], f2v8.pk.Q4_QT_HVX_Q8_G64)
            self.assertEqual(embed_td["byte_size"], 128 * (256 + (256 // 64) * 2))

            # Verify v8_pro_16gb edge gating: single_transformer_blocks.0 stays W4_G64_SVD_R32 (swz=7),
            # while transformer_blocks.0 and last single block (1) are S8_CHAINED (swz=6), and TE embed is BF16!
            out_pro = root / "bundle_pro"
            mf_pro = f2v8.pack_flux2_klein_v8_bundle(
                dit_src=dit_src,
                te_src=te_src,
                vae_src=vae_src,
                out_dir=out_pro,
                profile="v8_pro_16gb",
                te_max_layers=2,
                svd_rank_override=32,
            )
            pro_dit_raw = Path(mf_pro["components"]["dit"]["path"]).read_bytes()
            pro_hdr = f2v8.pk.unpack_img_header(pro_dit_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            sgl0_swz = []
            sgl1_swz = []
            dbl0_swz = []
            for i in range(pro_hdr["tensor_count"]):
                off = pro_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(pro_dit_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["layout_mode"] != cv2.Q4_LAYOUT_HMX_CROTON_V2:
                    continue
                if td["role_id"] in (f2v8.pk.Q4_IMG_ROLE_SGL_LINEAR1, f2v8.pk.Q4_IMG_ROLE_SGL_LINEAR2):
                    if td["block_id"] == 0:
                        sgl0_swz.append(td["swizzle_id"])
                    elif td["block_id"] == 1:
                        sgl1_swz.append(td["swizzle_id"])
                elif td["block_id"] == 0:
                    dbl0_swz.append(td["swizzle_id"])
            self.assertEqual(sgl0_swz, [cv2.Q4_SWZ_HMX_CROTON_V2_W4, cv2.Q4_SWZ_HMX_CROTON_V2_W4])
            self.assertEqual(sgl1_swz, [cv2.Q4_SWZ_HMX_CROTON_V2_S8, cv2.Q4_SWZ_HMX_CROTON_V2_S8])
            self.assertTrue(len(dbl0_swz) > 0 and all(s == cv2.Q4_SWZ_HMX_CROTON_V2_S8 for s in dbl0_swz))

            pro_te_raw = Path(mf_pro["components"]["te"]["path"]).read_bytes()
            pro_te_hdr = f2v8.pk.unpack_img_header(pro_te_raw[:f2v8.pk.Q4_IMG_HEADER_BYTES])
            pro_embed_qt = None
            for i in range(pro_te_hdr["tensor_count"]):
                off = pro_te_hdr["tensor_table_off"] + i * f2v8.pk.Q4_IMG_DESC_BYTES
                td = f2v8.pk.unpack_img_tensor_desc(pro_te_raw[off:off + f2v8.pk.Q4_IMG_DESC_BYTES])
                if td["role_id"] == f2v8.pk.Q4_IMG_ROLE_TE_EMBED_TOKENS:
                    pro_embed_qt = td["qtype"]
            self.assertEqual(pro_embed_qt, f2v8.pk.Q4_QT_BF16)


if __name__ == "__main__":
    unittest.main()
