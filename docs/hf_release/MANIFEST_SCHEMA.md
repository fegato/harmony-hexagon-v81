<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Hugging Face `manifest.json` Schema (v1 / `v3.0.0`)

Canonical specification for [`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json`](https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/manifest.json), consumed by **`Harmony: Offline Private AI`** (`com.harmony.qwen4` — [`https://github.com/midhatn/harmony-android`](https://github.com/midhatn/harmony-android)) in `ModelCatalog.kt` and cross-checked by [`tests/verify_cross_repo_truth.py`](../../tests/verify_cross_repo_truth.py) (plus legacy V4 bundle helper [`tools/build_hf_release_bundle.py`](../../tools/build_hf_release_bundle.py)).

---

## 1. Security & HTTPS URL Allowlist Invariants

`ModelCatalog.kt` enforces strict single-source pinning — **zero arbitrary third-party download URLs are permitted**:

1. **Repository Constant:** `HF_REPO_ID = "MidhatN/Qwen4-35B-A3B-HexagonV81"`
2. **Base URL Constant:** `HF_BASE_URL = "https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/"`
3. **Manifest URL Constant:** `MANIFEST_URL = "${HF_BASE_URL}manifest.json"`
4. **4-Repo Ecosystem URLs:**
   - Engine: `GITHUB_REPO_URL = "https://github.com/midhatn/harmony-hexagon-v81"`
   - Android App: `ANDROID_REPO_URL = "https://github.com/midhatn/harmony-android"`
   - Weights Hub: `https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81`
   - PC/Mac Companion: `https://github.com/midhatn/harmony_mcp`
5. **URL Allowlist (`ALLOWED_HTTPS_PREFIXES` / `isAllowedDownloadUrl`):** Primary download URLs and every entry in `mirrors[]` MUST start with `https://` and one of:
   - `https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/`
   - `https://github.com/midhatn/harmony-hexagon-v81/releases/download/`
   - `https://github.com/midhatn/harmony-android/releases/download/`
   and contain none of `".."`, `"://"`, or a leading `"/"` in the relative suffix.
6. **Filename Sanitization (`sanitizeFilename`):** Every `filename` MUST be a flat top-level filename matching `^[A-Za-z0-9._-]+$` so `sanitizeFilename(filename) == filename`.
7. **F2FS Auto-Discovery (`ModelRepository.listLocalFiles`):** Every artifact extension MUST match its declared `role` so local files inside `context.noBackupFilesDir/models/` are automatically recognized after download or SAF import.

---

## 2. Root Object Schema

| Field | Type | Required by APK | Description |
| :--- | :--- | :---: | :--- |
| `files` | `Array<Artifact>` | **Yes** | Primary artifact list parsed by `ModelCatalog.parseManifestJson()` (`artifacts` accepted only as legacy fallback). |
| `schema_version` | `integer` | No (metadata) | Always `1`. Safely ignored by Kotlin `opt*`. |
| `repo_id` | `string` | No (metadata) | `"MidhatN/Qwen4-35B-A3B-HexagonV81"`. |
| `base_url` | `string` | No (metadata) | `"https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/"`. |
| `engine_repo_url` | `string` | No (metadata) | `"https://github.com/midhatn/harmony-hexagon-v81"`. |
| `android_repo_url` | `string` | No (metadata) | `"https://github.com/midhatn/harmony-android"`. |
| `base_model` | `string` | No (metadata) | `"Qwen/Qwen4-35B-A3B"`. |
| `release_tag` | `string` | No (metadata) | Release identifier (e.g., `"v3.0.0"`). |
| `generated_utc` | `string` | No (metadata) | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`). |
| `license` | `string` | No (metadata) | Primary repo license (`"apache-2.0"`; per-entry `license` records `"apache-2.0"`, `"mit"`, or `"audarai-open-1.0"`). |

---

## 3. Per-Artifact Entry Schema (1:1 Kotlin Parity)

Every object inside `files[]` is parsed field-for-field by `ModelCatalog.parseManifestJson()`:

| JSON Key | Kotlin Property (`ModelArtifact`) | JSON Type | Constraints |
| :--- | :--- | :--- | :--- |
| `id` | `id: String` | `string` | Stable ID (`"trunk_v4_fitq_10g"`, `"tokenizer"`, `"engram_q4"`, `"dflash2_drafter"`, `"vision_27l"`, `"engram_q4e2"`). |
| `name` | `name: String` | `string` | Human-readable display title shown in the Android **Models** tab. |
| `filename` | `filename: String` | `string` | Flat top-level HF filename (`^[A-Za-z0-9._-]+$`); primary URL is `${HF_BASE_URL}${filename}`. |
| `role` | `role: ModelRole` | `string` | Must match `ModelRole.wire`: `"trunk"`, `"engram"`, `"vision"`, `"dflash2"`, `"tokenizer"`, `"profile"`, `"other"`. |
| `size_bytes` | `sizeBytes: Long` | `integer` | Exact byte size on disk (`>= 1`); drives UIDT (`>= 1 GiB`) scheduling & F2FS free-space preflight. |
| `sha256` | `sha256: String` | `string` | Exact 64-character lowercase hex SHA-256 digest verified post-download by `ResumableHttpDownloader.computeSha256()`. |
| `description` | `description: String` | `string` | Concise 1-line description shown below the artifact title. |
| `required` | `required: Boolean` | `boolean` | `true` for primary `"trunk"` and `"tokenizer"`; `false` for selectable Engram tiers (`engram_q4` / `engram_q4e2`) and optional companions (`1:1` with `ModelCatalog.kt`). |
| `recommended` | `recommended: Boolean` | `boolean` | `true` for `"trunk"`, `"tokenizer"`, `"engram_q4"` (`10.57 GB` Compact Default), `"dflash2"`, `"vision"` (`~21 GB` total default download); `false` for optional `21.14 GB` INT8 Max-Intelligence Engram. |
| `companion_filename` | `companionFilename: String?` | `string` | Optional sidecar metadata filename (e.g. `.q4sc.json`). |
| `companion_size_bytes` | `companionSizeBytes: Long` | `integer` | Optional sidecar byte size. |
| `companion_sha256` | `companionSha256: String` | `string` | Optional sidecar SHA-256 hex digest. |
| `mirrors` | `mirrors: List<String>` | `Array<string>` | Optional list of allowlisted HTTPS fallback mirror URLs (e.g., official GitHub release assets verifying the exact same `sha256`); empty `[]` when HF-only. |
| `min_ram_mib` | *(metadata)* | `integer` | Optional recommended device RAM/headroom hint in MiB. |
| `format` | *(metadata)* | `string` | Optional wire format tag (`"Q4RM_FITQ_V6B"`, `"Q4E2_PAGE4K_Q4_LLOYD"`, `"Q4E2_PAGE4K_I8"`, `"Q4DF_HVX_W4Q8"`, `"Q4DY_DFLY2"`, `"Q4SC_W2_FWHT128"`, `"Q4IMG"`, `"Q4OCR"`, `"Q4RF"`, `"Q4AUD"`). |
| `license` | *(metadata)* | `string` | Per-artifact SPDX / upstream license (`"apache-2.0"`, `"mit"`, or `"audarai-open-1.0"`). |

---

## 4. `ModelRole` Wire Strings & Required Extensions (`v3.0.0` 5-Pillar Catalog)

| `role` (`ModelRole.wire`) | Allowed Extensions | Canonical `v3.0.0` HF Filename | Default Tier |
| :--- | :--- | :--- | :--- |
| `trunk` | `.q4rm` | `Qwen4-35B-A3B-Harmony-V6B_fitq_10g_ac.q4rm` | **Required** + Recommended |
| `tokenizer` | `.q4t` | `tokenizer.q4t` | **Required** + Recommended |
| `engram` (Default Q4) | `.q4e2` | `engram_page4k_q4.q4e2` (`10.57 GB`) | Recommended Default (`required: false, recommended: true`, `EngramChoice.Q4_FAST`) |
| `dflash2` | `.q4d` | `dflash2_harmony_v6b_ac_swift_w4q8.q4d` / `dfly2_shisuiki_v2_hc3_w4.q4d` | Optional + Recommended |
| `sidecar` / `other` | `.q4sc` | `lm_head_2bit_fwht128_v6b.q4sc` | Recommended `C2A W2` LM-Head |
| `vision` | `.q4v` | `qwen4_vision_q8.q4v` | Optional + Recommended |
| `engram` (Max INT8) | `.q4e2`, `.q4e` | `engram_page4k_i8.q4e2` (`21.14 GB`) | Optional Max Intelligence (`required: false, recommended: false`, `EngramChoice.I8_MAX`) |
| `ocr` / `reflex` / `audio` / `image` | `.q4ocr`, `.q4rf`, `.q4aud`, `.q4img` | `waraqa_turath_h96_q8.q4ocr`, `qwen35_0.8b_reflex_v1.q4rf`, `cohere_transcribe_2_nano_q4q8.q4aud`, `audar_tts_v1_flash_neucodec_q8.q4aud`, `ming_image_02_*` | 5-Pillar Day-1 / Pro Packs (see live HF `manifest.json`) |
| `profile` | `.q4p` | `expert_profile_40x256.q4p` | Optional |

> **Android Onboarding Resolution (`ModelCatalog.resolveOnboardingBundle`):**
> `EngramChoice.Q4_FAST` selects the `engram` entry whose filename contains `"q4"` and not `"i8"` (`engram_page4k_q4.q4e2`), cutting total 1-tap phone download to **`~21 GB`**; `EngramChoice.I8_MAX` selects `"i8"` (`engram_page4k_i8.q4e2`).

---

## 5. Canonical Example Payload

```json
{
  "schema_version": 1,
  "repo_id": "MidhatN/Qwen4-35B-A3B-HexagonV81",
  "base_url": "https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81/resolve/main/",
  "engine_repo_url": "https://github.com/midhatn/harmony-hexagon-v81",
  "android_repo_url": "https://github.com/midhatn/harmony-android",
  "base_model": "Qwen/Qwen4-35B-A3B",
  "release_tag": "v4.2-arm24a",
  "generated_utc": "2026-12-13T00:00:00Z",
  "license": "apache-2.0",
  "files": [
    {
      "id": "trunk_v4_fitq_10g",
      "name": "Qwen4-35B-A3B V4 FitQ 10G (Recommended)",
      "filename": "V4_fitq_10g_base.q4rm",
      "role": "trunk",
      "size_bytes": 10899000000,
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "description": "100%-RAM Hexagon NPU FitQ v1.0.4 + AlphaCentauri trunk (~10.15 GiB) for 16 GB Snapdragon flagships.",
      "required": true,
      "recommended": true,
      "mirrors": [],
      "min_ram_mib": 11000,
      "format": "Q4RM_FITQ_V4",
      "license": "apache-2.0"
    },
    {
      "id": "engram_q4",
      "name": "Engram Q4 Lloyd-4 — Compact / Fast Download (10.57 GB • Default)",
      "filename": "engram_page4k_q4.q4e2",
      "role": "engram",
      "size_bytes": 10570530816,
      "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
      "description": "Compact 0-RAM UFS 4.1 O_DIRECT Engram (~21 GB bundle): 95.5% Top-1, 0.015 Macro KL, 1.87x denser 906K-row RAM cache.",
      "required": false,
      "recommended": true,
      "mirrors": [],
      "min_ram_mib": 64,
      "format": "Q4E2_PAGE4K_Q4_LLOYD",
      "license": "apache-2.0"
    }
  ]
}
```

> **Automated Verification:**
> - Run `python3 -B tests/verify_cross_repo_truth.py --live` to verify live Hugging Face `manifest.json` + `SHA256SUMS` + Android `ModelCatalog.kt` pin parity across all 4 repos.
> - Run `python3 -B tools/build_hf_release_bundle.py --selftest` to validate the standalone bundle serializer & Kotlin `parseManifestJson()` schema parity.
