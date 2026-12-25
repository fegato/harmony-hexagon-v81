# SPDX-License-Identifier: Apache-2.0
import json
import os
import urllib.request

OUT_DIR = r"hw_quant\survey"
os.makedirs(OUT_DIR, exist_ok=True)


def fetch(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "q4-rm11-hw-quant/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def save(name: str, text: str) -> None:
    p = os.path.join(OUT_DIR, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


print("=== HF MODELS: Qwen4-35B-A3B (top 50 by downloads) ===")
models = json.loads(
    fetch("https://huggingface.co/api/models?search=Qwen4-35B-A3B&sort=downloads&direction=-1&limit=50")
)
for m in models:
    mid = m.get("id", "")
    dl = m.get("downloads", 0)
    lk = m.get("likes", 0)
    print(f"  {mid:62s} dl={dl:7d} likes={lk:4d}")
save("hf_models_search.json", json.dumps(models, indent=2))

print("\n=== HF MODELS: Qwen4-35B-A3B (top 30 by likes) ===")
models_lk = json.loads(
    fetch("https://huggingface.co/api/models?search=Qwen4-35B-A3B&sort=likes&direction=-1&limit=30")
)
seen = {m.get("id") for m in models}
for m in models_lk:
    mid = m.get("id", "")
    if mid not in seen:
        print(f"  [NEW] {mid:56s} dl={m.get('downloads',0):7d} likes={m.get('likes',0):4d}")

print("\n=== HF DATASETS: Qwen4 ===")
for q in ["Qwen4-35B-A3B", "Qwen4 imatrix", "Qwen4 hessian"]:
    try:
        ds = json.loads(fetch(f"https://huggingface.co/api/datasets?search={urllib.request.quote(q)}&limit=15"))
        print(f"  Query '{q}': {len(ds)} results")
        for d in ds:
            print(f"    {d.get('id')} dl={d.get('downloads',0)} likes={d.get('likes',0)}")
    except Exception as e:
        print(f"  Query '{q}' err: {e}")

repos = [
    "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    "Qwen/Qwen4-35B-A3B",
    "Qwen/Qwen4-35B-A3B-FP8",
    "RadixArk/Qwen4-35B-A3B-Dflash2",
    "RadixArk/Qwen4-35B-A3B-NVFP4",
    "unsloth/Qwen4-35B-A3B-GGUF",
]
for repo in repos:
    print(f"\n=== REPO: {repo} ===")
    try:
        info = json.loads(fetch(f"https://huggingface.co/api/models/{repo}?blobs=true"))
        sibs = info.get("siblings", [])
        total_sz = sum(s.get("size", 0) or 0 for s in sibs)
        print(f"  files={len(sibs)} total={total_sz/1e9:.2f} GB")
        for s in sibs:
            fn = s["rfilename"]
            sz = s.get("size", 0) or 0
            if len(sibs) <= 45 or any(k in fn.lower() for k in ["imatrix", "rco", "alloc", "iq3", "iq2", "q2_", "config", "index", "readme", "mtp", "hessian", "profile"]):
                if sz >= 1e7:
                    print(f"    {fn} ({sz/1e9:.3f} GB)")
                else:
                    print(f"    {fn} ({sz} B)")
    except Exception as e:
        print(f"  ERR: {e}")

urls = {
    "qwen4_config.json": "https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json",
    "qwen4_fp8_config.json": "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/raw/main/config.json",
    "dflash2_config.json": "https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/raw/main/config.json",
    "gsq_rco_readme.md": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/raw/main/README.md",
    "gsq_iq3_xxs.rco.txt": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/raw/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt",
    "gsq_iq2_s.rco.txt": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/raw/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ2_S.rco-allocation.txt",
    "gsq_q2_k_xl.rco.txt": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/raw/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.rco-allocation.txt",
}
print("\n=== DOWNLOADING METADATA ===")
for fname, u in urls.items():
    try:
        txt = fetch(u)
        save(fname, txt)
        print(f"  OK {fname}: {len(txt)} chars")
    except Exception as e:
        print(f"  FAIL {fname}: {e}")
