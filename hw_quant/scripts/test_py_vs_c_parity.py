# SPDX-License-Identifier: Apache-2.0
"""Cross-language bit-exact parity test: Python `colab_quantize_qwen4_hvx.py` packers
vs C11 `hw_quant/hvx_quant_ref.h` dequantizers (compiled via gcc -std=c11 -O3)."""
import ctypes, os, subprocess, sys
import numpy as np
import torch

sys.path.insert(0, r"hw_quant")
import colab_quantize_qwen4_hvx as cq

WRAP_C = r"hw_quant\out\_parity_wrap.c"
WRAP_DLL = r"hw_quant\out\_parity_wrap.dll"

with open(WRAP_C, "w") as f:
    f.write(r'''
#include "../hvx_quant_ref.h"
__declspec(dllexport) void dec_tile(uint32_t fmt, const uint8_t *tile, uint32_t K, int shifted, float *out) {
    switch (fmt) {
        case Q4_QT_HVX_Q8_G64: q4_dequant_tile_q8_g64(tile, K, shifted, out); break;
        case Q4_QT_HVX_W6_G64: q4_dequant_tile_w6_g64(tile, K, shifted, out); break;
        case Q4_QT_HVX_W4_G64: q4_dequant_tile_w4_g64(tile, K, shifted, out); break;
        case Q4_QT_HVX_W3_G64: q4_dequant_tile_w3_g64(tile, K, shifted, out); break;
        case Q4_QT_HVX_W2_G64: q4_dequant_tile_w2_g64(tile, K, shifted, out); break;
    }
}
__declspec(dllexport) void fwht_ref(float *vec, uint32_t K, uint32_t B, int sign) {
    q4_fwht_f32_inplace(vec, K, B, sign);
}
''')

subprocess.check_call(["gcc", "-std=c11", "-O3", "-shared", "-Wall", "-Wextra", "-Werror", WRAP_C, "-o", WRAP_DLL, "-lm"])
lib = ctypes.CDLL(WRAP_DLL)
lib.dec_tile.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
lib.fwht_ref.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]

rng = np.random.default_rng(42)
N, K = 64, 1024
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
W = torch.from_numpy(rng.standard_normal((N, K)).astype(np.float32) * 0.05).to(dev)
W[0, :] = 0.0
W[33, 256:320] = 0.0

for shifted in (False, True):
  for fmt in ("Q8", "W6", "W4", "W3", "W2"):
    fid = cq.FMT_META[fmt]["id"]
    q, s, dq = cq.quantize_rtn(W, fmt, scale_shifted=shifted)
    sa = cq.audit_fp16_scales(s, fmt, True)
    blob = cq.pack_matrix(fmt, q, s)
    tb = len(blob) // (N // 32)
    c_out = np.empty((N, K), dtype=np.float32)
    buf = np.frombuffer(blob, dtype=np.uint8)
    for t in range(N // 32):
        lib.dec_tile(fid, buf[t * tb:].ctypes.data, K, int(shifted), c_out[t * 32:].ctypes.data)
    py_out = cq.dequant_matrix_py(fmt, blob, N, K, scale_shifted=shifted)
    max_diff_c_py = float(np.max(np.abs(c_out - py_out)))
    max_diff_c_dq = float(np.max(np.abs(c_out - dq.cpu().numpy())))
    u32_diff = int(np.sum(c_out.view(np.uint32) != py_out.view(np.uint32)))
    assert max_diff_c_py == 0.0 and max_diff_c_dq == 0.0 and u32_diff == 0, (fmt, shifted, max_diff_c_py, u32_diff)
    print(f"[PASS] Py->C11 {fmt:2s} (id={fid}, sh={int(shifted)}): max_abs_diff=0.0, u32_diff=0, sub={sa['subnormal']}")

# Also verify PyTorch apply_fwht matches C11 q4_fwht_f32_inplace (with & without sign!)
for B in (64, 128):
    for sg in (0, 1):
        v = rng.standard_normal(K).astype(np.float32)
        vc = v.copy()
        lib.fwht_ref(vc.ctypes.data, K, B, sg)
        vp = cq.apply_fwht(torch.from_numpy(v).to(dev), B, bool(sg)).cpu().numpy()
        err = float(np.max(np.abs(vc - vp)))
        assert err < 2e-6, (B, sg, err)
        print(f"[PASS] Py<->C11 FWHT-{B} sign={sg}: max_abs_err={err:.2e}")

os.remove(WRAP_C)
try:
    os.remove(WRAP_DLL)
except OSError:
    pass
print("ALL CROSS-LANGUAGE BIT-EXACT PARITY CHECKS PASSED!")
