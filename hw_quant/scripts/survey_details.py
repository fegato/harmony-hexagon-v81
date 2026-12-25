# SPDX-License-Identifier: Apache-2.0
import json, os, urllib.request

OUT = r"hw_quant\survey"

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "q4-rm11-hw-quant/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read().decode("utf-8", errors="replace")

for name, url in [
    ("strata_readme.md", "https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/raw/main/README.md"),
    ("oq_imatrix_report.json", "https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/raw/main/oq_imatrix_report.json"),
    ("hermitdave_error_db.json", "https://huggingface.co/datasets/hermitdave/Qwen4-35B-A3B-imatrix/raw/main/error_db.json"),
    ("radiance_iq5r_readme.md", "https://huggingface.co/gostar77/qwen4-35b-a3b-iq5r-df2-radiance/raw/main/README.md"),
]:
    try:
        txt = fetch(url)
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"OK {name}: {len(txt)} chars")
    except Exception as e:
        print(f"MISS {name}: {e}")

# Summarize gostar77/qwen4-35b-a3b-hessians file categories
info = json.loads(fetch("https://huggingface.co/api/datasets/gostar77/qwen4-35b-a3b-hessians?blobs=true"))
sibs = info.get("siblings", [])
cats = {}
for s in sibs:
    fn = s["rfilename"]
    sz = s.get("size", 0) or 0
    if fn.startswith("grams/experts/"):
        k = "experts_tar"
    elif fn.endswith(".safetensors"):
        k = "trunk_safetensors"
    elif fn.endswith(".bin"):
        parts = fn.split(".")
        k = "bin_" + parts[-2] if len(parts) >= 2 else "bin_other"
    else:
        k = "other"
    c, b = cats.get(k, (0, 0))
    cats[k] = (c + 1, b + sz)
print("\n=== gostar77/qwen4-35b-a3b-hessians breakdown ===")
for k, (c, b) in sorted(cats.items()):
    print(f"  {k:28s}: {c:4d} files, {b/1e9:7.3f} GB")

# Print sample blk.0 and blk.3 and output files
print("\nSample blk.0 / blk.3 / output files:")
for s in sibs:
    fn = s["rfilename"]
    if any(p in fn for p in ["blk.0.", "blk.3.", "output.", "hc_", "ple_"]):
        print(f"  {fn} ({(s.get('size',0) or 0)/1e6:.2f} MB)")
