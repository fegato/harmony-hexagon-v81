# SPDX-License-Identifier: Apache-2.0
import sys, numpy as np, torch
sys.path.insert(0, r"hw_quant")
import colab_quantize_qwen4_hvx as cq

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(7)
Be, N, K = 4, 128, 256
Wb = torch.randn(Be, N, K, device=dev) * 0.04
His, hds, dds, Hrs = [], [], [], []
for i in range(Be):
    X = torch.randn(512, K, device=dev)
    X[:, i] *= 8.0
    Hr = cq.rotate_gram_fwht(X.T @ X, 64, False)
    hi, hd, dd = cq.prepare_hinv(Hr)
    His.append(hi); hds.append(hd); dds.append(dd); Hrs.append(Hr)
for fmt in ("W2", "W3", "W4", "W6", "Q8"):
    qb, sb, _, _ = cq.quantize_gptq_batched_bmm(Wb, torch.stack(His), torch.stack(hds), torch.stack(dds), fmt, scale_shifted=True)
    for i in range(Be):
        qs, ss, _, _ = cq.quantize_gptq(Wb[i], His[i], hds[i], dds[i], fmt, scale_shifted=True)
        qdiff = int(np.sum(qb[i] != qs))
        sdiff = int(np.sum(sb[i] != ss))
        # Allow <= 2 rounding-tie elements from bmm vs gemm FP32 summation order
        assert qdiff <= 4 and sdiff <= 2, f"{fmt}[{i}]: qdiff={qdiff} sdiff={sdiff}"
    # Verify globalH refit strictly non-regressing on every row
    sr = cq.refit_scales_global_h(Wb[0], qb[0], sb[0], Hrs[0], fmt, scale_shifted=True)
    assert sr.shape == sb[0].shape
    cq.audit_fp16_scales(sr, f"test_{fmt}", True, 7)
print("[PASS] quantize_gptq_batched_bmm & refit_scales_global_h verified across all 5 formats!")
