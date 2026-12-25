# SPDX-License-Identifier: Apache-2.0
"""Pre-build real held-out multi-domain eval corpus + exact BF16 PLE/Engram embeddings
locally from models\\packed\\engram_bf16.q4e (saves 40.96 GB HF download on workstation!)."""
import json, os, struct, sys, time
import numpy as np

sys.path.insert(0, r"hw_quant")
import colab_eval_qwen4_hvx as ce

OUT_NPZ = r"hw_quant\calib\eval_corpus_16x256.npz"
Q4E_PATH = r"models\packed\engram_bf16.q4e"
SEQ_LEN = 256
N_SEQS = 16  # 4,096 real held-out token predictions across WikiText-2, code, math, multilingual, general

t0 = time.time()
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
tok_path = hf_hub_download("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json")
tk = Tokenizer.from_file(tok_path)
tok_src = "Qwen/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"
# Sanity check against #36 golden tokens: "The"->[760], "Capital of France is"->[61445,314,9338,369]
assert tk.encode("The", add_special_tokens=False).ids == [760], tk.encode("The", add_special_tokens=False).ids
assert tk.encode("Capital of France is", add_special_tokens=False).ids == [61445, 314, 9338, 369]
def encode_raw(text: str):
    return tk.encode(text, add_special_tokens=False).ids

seqs, domains = [], []
try:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    wt_p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    tbl = pq.read_table(wt_p)
    wt_text = "\n".join(s for s in tbl["text"].to_pylist() if s and len(s.strip()) > 40)
    wt_ids = encode_raw(wt_text)
    for s in range(0, len(wt_ids) - SEQ_LEN - 1, SEQ_LEN * 2):
        if len(seqs) >= 8: break
        seqs.append(wt_ids[s:s + SEQ_LEN + 1]); domains.append("wikitext2")
except Exception as e:
    print(f"  [info] parquet wikitext2 fallback ({e}); trying datasets...")
    try:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_text = "\n".join(x["text"] for x in ds if len(x["text"].strip()) > 40)
        wt_ids = encode_raw(wt_text)
        for s in range(0, len(wt_ids) - SEQ_LEN - 1, SEQ_LEN * 2):
            if len(seqs) >= 8: break
            seqs.append(wt_ids[s:s + SEQ_LEN + 1]); domains.append("wikitext2")
    except Exception as e2:
        print(f"  [info] wikitext2 unavailable ({e2})")

dom_order = ["code", "math", "multilingual", "general"]
pool = []
for d in dom_order:
    ids = encode_raw("\n\n".join(ce.BUILTIN_DOMAINS[d]))
    while len(ids) < SEQ_LEN + 1:
        ids = ids + [248044] + ids
    pool.append((d, ids))
cursor = [0] * len(pool)
pi = 0
while len(seqs) < N_SEQS:
    d, ids = pool[pi % len(pool)]
    c = cursor[pi % len(pool)]
    if c + SEQ_LEN + 1 > len(ids): c = 0
    seqs.append(ids[c:c + SEQ_LEN + 1]); domains.append(d)
    cursor[pi % len(pool)] = c + SEQ_LEN // 2
    pi += 1
tok_all = np.array(seqs[:N_SEQS], dtype=np.int64)
inp_ids = tok_all[:, :-1]  # [16, 256]
print(f"Tokenized {inp_ids.shape} via {tok_src} in {time.time()-t0:.1f}s | domains={ {d: domains.count(d) for d in sorted(set(domains))} }")

t1 = time.time()
rids = ce.compute_ple_row_ids(inp_ids)  # [16, 256, 16] uint32
uniq, inv = np.unique(rids.reshape(-1), return_inverse=True)
emb_uniq = np.empty((len(uniq), 128), dtype=np.uint16)
with open(Q4E_PATH, "rb") as f:
    hdr = f.read(4096)
    magic, ver = struct.unpack_from("<II", hdr, 0)
    assert magic == 0x4E453451 and ver == 0x00010000
    data_off = struct.unpack_from("<Q", hdr, 32)[0]
    for i, rid in enumerate(uniq):
        f.seek(data_off + int(rid) * 256)
        emb_uniq[i] = np.frombuffer(f.read(256), dtype=np.uint16)

ple_bf16 = emb_uniq[inv].reshape(N_SEQS, SEQ_LEN, 16 * 128).copy()  # [16, 256, 2048] uint16 = 16.78 MB!
np.savez(OUT_NPZ, tok_all=tok_all.astype(np.int64), domains=np.array(domains), ple_emb_bf16=ple_bf16)
print(f"[PASS] Saved {OUT_NPZ}: {os.path.getsize(OUT_NPZ)/1e6:.2f} MB ({len(uniq):,} unique BF16 Engram rows in {time.time()-t1:.2f}s)")
