<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Hugging Face Weights Hub (`MidhatN/Qwen4-35B-A3B-HexagonV81`)

> **Canonical Live Model Card & Artifacts:**
> The authoritative **`v3.0.0`** model card, `manifest.json`, `SHA256SUMS`, `eval_results/v300_bench_summary.json`, `recipe/REPRODUCE.md`, and all verified binary weight packs live directly on Hugging Face:
>
> **`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81`**

This directory (`docs/hf_release/`) intentionally does **not** mirror a stale copy of the Hugging Face model card. Keeping a single live model card on Hugging Face eliminates version drift and broken relative links across releases.

## Related Documentation in This Repository

| Document | Purpose |
| :--- | :--- |
| [`README.md`](../../README.md) | 4-Repo Harmony `v3.0.0` ecosystem overview, live `SM8850` benchmarks, build & CLI quickstart |
| [`REPRODUCE.md`](../../REPRODUCE.md) | End-to-end external build, formal verification, model packing, and on-device reproduction handbook |
| [`docs/HUGGINGFACE_POLICY.md`](../HUGGINGFACE_POLICY.md) | Hugging Face publication gates, provenance, and multi-license rules |
| [`docs/hf_release/MANIFEST_SCHEMA.md`](MANIFEST_SCHEMA.md) | Exact `manifest.json` JSON schema consumed by `harmony-android` (`ModelCatalog.kt`) |
| [`docs/hf_release/RELEASE_RUNBOOK.md`](RELEASE_RUNBOOK.md) | Operator staging & verification runbook |
| [`NOTICE`](../../NOTICE) | Canonical 4-repo third-party attribution & license notice (`Apache-2.0` / `MIT` / `AudarAI Open License v1.0`) |
| [`LICENSE`](../../LICENSE) | Verbatim Apache License 2.0 |
| [`LICENSES/AUDARAI_OPEN_LICENSE_1_0.txt`](../../LICENSES/AUDARAI_OPEN_LICENSE_1_0.txt) | Verbatim AudarAI Open License v1.0 (governing the optional `Audar-TTS-V1-Flash` voice pack) |

## Cross-Repo Verification

Verify live GitHub + Hugging Face + Android `ModelCatalog.kt` parity (`manifest.json`, `SHA256SUMS`, `ENGINE_VERSION.json`, licenses, and local links) with zero hardcoded local paths:

```bash
python3 -B tests/verify_cross_repo_truth.py --live
```
