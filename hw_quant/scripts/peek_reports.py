# SPDX-License-Identifier: Apache-2.0
import json

with open(r"hw_quant\survey\hermitdave_error_db.json", "r", encoding="utf-8") as f:
    edb = json.load(f)
print("=== hermitdave error_db.json top keys ===")
if isinstance(edb, dict):
    print(list(edb.keys())[:20])
    for k in list(edb.keys())[:5]:
        v = edb[k]
        print(f"  {k}: type={type(v).__name__}", str(v)[:200])
elif isinstance(edb, list):
    print(f"list len={len(edb)}, sample={str(edb[0])[:300]}")

with open(r"hw_quant\survey\oq_imatrix_report.json", "r", encoding="utf-8") as f:
    oq = json.load(f)
print("\n=== oq_imatrix_report.json top keys ===")
if isinstance(oq, dict):
    print(list(oq.keys())[:20])
    for k in list(oq.keys())[:5]:
        v = oq[k]
        print(f"  {k}: type={type(v).__name__}", str(v)[:220])
