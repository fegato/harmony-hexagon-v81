# SPDX-License-Identifier: Apache-2.0
import json, os, urllib.request

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "q4-rm11-hw-quant/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8", errors="replace")

datasets = [
    "gostar77/qwen4-35b-a3b-hessians",
    "ttindall/qwen4-35b-a3b-kld-study",
    "hermitdave/Qwen4-35B-A3B-imatrix",
    "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF-public-metrics",
]
for ds in datasets:
    print(f"=== DATASET: {ds} ===")
    try:
        info = json.loads(fetch(f"https://huggingface.co/api/datasets/{ds}?blobs=true"))
        sibs = info.get("siblings", [])
        tot = sum(s.get("size", 0) or 0 for s in sibs)
        print(f"  files={len(sibs)} total={tot/1e9:.3f} GB")
        for s in sibs[:30]:
            sz = s.get("size", 0) or 0
            print(f"    {s['rfilename']} ({sz/1e6:.2f} MB)" if sz > 1e5 else f"    {s['rfilename']} ({sz} B)")
        if len(sibs) > 30:
            print(f"    ... ({len(sibs)-30} more)")
    except Exception as e:
        print(f"  ERR: {e}")

models = [
    "turboderp/Qwen4-35B-A3B-exl3",
    "strata-engine/Qwen4-35B-A3B-Strata",
    "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "ggml-org/Qwen4-35B-A3B-GGUF",
    "bartowski/Qwen4-35B-A3B-GGUF",
]
for repo in models:
    print(f"\n=== MODEL: {repo} ===")
    try:
        info = json.loads(fetch(f"https://huggingface.co/api/models/{repo}?blobs=true"))
        sibs = info.get("siblings", [])
        print(f"  files={len(sibs)}")
        for s in sibs[:20]:
            sz = s.get("size", 0) or 0
            print(f"    {s['rfilename']} ({sz/1e6:.2f} MB)" if sz > 1e5 else f"    {s['rfilename']} ({sz} B)")
        if len(sibs) > 20:
            print(f"    ... ({len(sibs)-20} more)")
    except Exception as e:
        print(f"  ERR: {e}")

out = r"hw_quant\survey"
for name, url in [
    ("hessians_readme.md", "https://huggingface.co/datasets/gostar77/qwen4-35b-a3b-hessians/raw/main/README.md"),
    ("kld_study_readme.md", "https://huggingface.co/datasets/ttindall/qwen4-35b-a3b-kld-study/raw/main/README.md"),
    ("hermitdave_imatrix_readme.md", "https://huggingface.co/datasets/hermitdave/Qwen4-35B-A3B-imatrix/raw/main/README.md"),
    ("exl3_readme.md", "https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/raw/main/README.md"),
    ("dflash2_readme.md", "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/README.md"),
    ("nvfp4_readme.md", "https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/raw/main/README.md"),
]:
    try:
        txt = fetch(url)
        with open(os.path.join(out, name), "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"  SAVED {name}: {len(txt)} chars")
    except Exception as e:
        print(f"  MISS {name}: {e}")
