<!-- SPDX-License-Identifier: Apache-2.0 -->
# Hugging Face Release Assembly & Upload Runbook

Operator guide for staging, verifying, and publishing **`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81`**, serving both **`Harmony: Offline Private AI`** ([`https://github.com/midhatn/harmony-android`](https://github.com/midhatn/harmony-android)) and the pure bare-metal engine ([`https://github.com/midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81)).

> **`v3.0.0` Note:** The live `v3.0.0` Hugging Face Hub distributes all 5 engine pillars (`V6-B AC` trunk + `C2A W2` LM-head + `V6-B` `DFlash2` QAT + `DFly2` `Shisuiki v2` + `Q4`/`I8` Engram + Vision + `Waraqa` OCR + `Qwen3.5-0.8B` Reflex + `Cohere`/`Audar` Voice + `Ming-Image-0.2` Image packs) under explicit per-artifact licenses (`Apache-2.0`, `MIT`, and `AudarAI Open License v1.0` in `AUDARAI_OPEN_LICENSE_1_0.txt`). Use `python3 -B tests/verify_cross_repo_truth.py --live` (or `--local`) to audit all 4 repos end-to-end before publishing. `tools/build_hf_release_bundle.py` remains available for standalone V4/LLM-only staging and offline schema `--selftest`.

---

## 1. Prerequisites (`v3.0.0` Full 5-Pillar Hub or Standalone LLM Bundle)

- Python 3.10+ (stdlib only — zero third-party packages required to verify or assemble the bundle).
- Finalized `v3.0.0` release binaries on local storage (see [`REPRODUCE.md`](../../REPRODUCE.md) for all `hw_quant/` packers):
  - Primary `v3.0.0` trunk: `Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm` (`12,168,450,048 B`, Apache-2.0) + `lm_head_2bit_fwht128_v6b.q4sc` (`127,636,480 B`)
  - Binary tokenizer: `tokenizer.q4t` (`5,807,872 B`)
  - Default `10.57 GB` compact Q4 Engram super-page table: `engram_page4k_q4.q4e2` (`Q4_LLOYD = 71`)
  - Recommended speculative drafters: `dflash2_harmony_v6b_ac_swift_w4q8.q4d` + `dfly2_shisuiki_v2_hc3_w4.q4d`
  - Vision, OCR, Reflex, Voice & Image packs (`qwen4_vision_q8.q4v`, `waraqa_turath_h96_q8.q4ocr`, `qwen35_0.8b_reflex_v1.q4rf`, `cohere_transcribe_2_{nano,2b}_q4q8.q4aud`, `audar_tts_v1_flash_neucodec_q8.q4aud`, `ming_image_02_*.q4img`)
  - Optional `21.14 GB` Max-Fidelity INT8 Engram super-page table: `engram_page4k_i8.q4e2`
  - Required legal files: `LICENSE` (Apache-2.0), `AUDARAI_OPEN_LICENSE_1_0.txt` (AudarAI Open v1.0), and canonical root `NOTICE`.

### Optional `bench_rm11_stock.json` Format

```json
{
  "decode_zero_miss_tps": "24.0 tok/s (MTP) / 29.6 read",
  "decode_engram_tps": "23.5 tok/s (Q4E2 907K LRU)",
  "prefill_pp512_tps": "66.0 tok/s (OceanZ DFlash2)",
  "vision_latency_ms": "78 ms (224x224) / 142 ms (384x384)",
  "dma_buf_gib": "10.12 GiB",
  "dma_buf_engram_gib": "10.12 GiB"
}
```

---

## 2. Step 1 — Run Offline Self-Test (Kotlin Parity + Hygiene Gate)

```bash
python tools/build_hf_release_bundle.py --selftest
```

Expected output:
- `[PASS] Kotlin ModelCatalog.kt 1:1 field, role & Q4/I8 resolveOnboardingBundle parity OK: keys=['description', 'filename', 'id', 'mirrors', 'name', 'recommended', 'required', 'role', 'sha256', 'size_bytes']`
- `[PASS] Staged bundle verified: 6 binaries (...), 13 recipe files, README.md YAML + 3-repo links + Q4/I8 Engram + mirrors OK, hygiene=0 leaks`
- `[PASS] tools/build_hf_release_bundle.py SELFTEST PASS!`

---

## 3. Step 2 — Assemble Upload-Ready Staging Directory

Use `--symlink` (or default hardlinks on the same volume) to stage 43+ GB of release binaries with zero extra disk duplication while computing exact streaming O(1)-RAM SHA-256 digests:

```bash
python tools/build_hf_release_bundle.py \
  --trunk ./artifacts/V4_fitq_10g_base.q4rm \
  --tokenizer ./artifacts/tokenizer.q4t \
  --engram-q4 ./artifacts/engram_page4k_q4.q4e2 \
  --dflash2 ./artifacts/dflash2_oceanz_hvx_w4q8.q4d \
  --vision ./artifacts/qwen4_vision_q8.q4v \
  --engram-i8 ./artifacts/engram_page4k_i8.q4e2 \
  --eval-json ./artifacts/eval_kld.json \
  --bench-json ./artifacts/bench_rm11_stock.json \
  --release-tag v4.2-arm24a \
  --out-dir ./hf_release_stage \
  --symlink
```

> **Optional Mirrors:** Pass repeatable `--mirror <filename>=<https_url>` flags for official GitHub release mirrors (strictly validated against `ModelCatalog.kt`'s `ALLOWED_HTTPS_PREFIXES`).
> **Tip:** Pass `--trust-sha256-sidecar` if you already generated verified `<filename>.sha256` sidecars alongside multi-gigabyte binaries to skip redundant re-hashing.

### Expected Staging Layout (`./hf_release_stage/`)

```text
hf_release_stage/
├── README.md                        # HF model card (YAML + 3-pillar links + KLD/RM11 tables + quickstart)
├── LICENSE                          # Official Apache License 2.0
├── NOTICE                           # Full third-party provenance & upstream attributions
├── manifest.json                    # Exact APK ModelCatalog.kt schema (+ mirrors[]) + SHA-256 + byte sizes
├── SHA256SUMS.txt                   # Standard sha256sum -c manifest mirror
├── V4_fitq_10g_base.q4rm            # Primary 100%-RAM Hexagon NPU V4 trunk
├── tokenizer.q4t                    # 248,320-token binary BPE + chat/tool templates
├── engram_page4k_q4.q4e2            # Default 10.57 GB 4 KiB O_DIRECT Q4 Lloyd Engram (62 rows/4K)
├── dflash2_oceanz_hvx_w4q8.q4d      # OceanZ 5L DFlash2 speculative drafter
├── qwen4_vision_q8.q4v              # 27L Q8_0 ViT Vision & Video encoder
├── engram_page4k_i8.q4e2            # Optional 21.14 GB Max-Fidelity INT8 Engram (31 rows/4K)
└── recipe/
    ├── REPRODUCE.md                 # End-to-end pinned reproduction guide
    ├── colab_v4_v104_driver.py      # Morrowmake/fitq v1.0.4 (5c79229ec6) driver
    ├── merge_v4_fitq_q4rm.py        # FTQ1/FITQ32 streaming .q4rm splicer + verifier
    ├── fitq_ref.h                   # C11 zero-LUT FITQ reference decoder
    ├── export_ac_dense_sidecars.py  # All-900 AlphaCentauri distilled dense/control/lm_head exporter
    ├── eval_engram_q4_ceiling.py    # Rule #1 real-data Q4 vs I8 vs BF16 Engram ceiling evaluator
    ├── pack_p12_q4rm.py             # Lossless HVX_P12_BF16 (LLM-Fold12) repacker
    ├── pack_engram_page4k_q4.py     # GPU-accelerated/streaming 10.57 GB Q4E2 Q4_LLOYD packer
    ├── rco_fitq_gate.py             # Gate D 8-octile RCO sensitivity gate
    ├── engram_page4k_ref.h          # C11 Q4E2 4 KiB super-page reference decoder
    ├── pack_engram_page4k_i8.py     # Streaming O(1)-RAM 21.14 GB Q4E2 INT8 Engram converter
    ├── eval_kld.json                # Held-out BF16 KLD evaluation report
    └── bench_rm11_stock.json        # Live Redmagic 11 Pro stock-clock benchmark report
```

---

## 4. Step 3 — Pre-Upload Offline Verification

```bash
python tools/build_hf_release_bundle.py \
  --verify-only ./hf_release_stage \
  --check-sha256
```

---

## 5. Step 4 — Publish to Hugging Face (Human Operator Only)

Once `--verify-only --check-sha256` prints `"passed": true` and `"hygiene_hits": 0`:

```bash
hf auth login
hf upload-large-folder MidhatN/Qwen4-35B-A3B-HexagonV81 ./hf_release_stage --repo-type model
```

Verify live Android APK discovery:

```bash
curl -fsSL https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json | head -n 45
python3 -B tests/verify_cross_repo_truth.py --live
```
