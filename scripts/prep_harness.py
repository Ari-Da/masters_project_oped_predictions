"""Write harness inputs for the pilot op-eds: one op_Txx.json per op-ed + ops.json (token -> id, date).
  python prep_harness.py <base>
"""
import glob
import json
import os
import sys

base = sys.argv[1]
pilot, out = f"{base}/recon/pilot", f"{base}/harness/pilot"
os.makedirs(out, exist_ok=True)
usable = {json.loads(line)["article_id"]: json.loads(line) for line in open(f"{base}/usable_v1.jsonl")}
ops, k = {}, 0
for fin in sorted(glob.glob(f"{pilot}/extract_in_*.json")):
    keys = json.load(open(fin.replace("extract_in_", "keys_")))
    for rec in json.load(open(fin)):
        k += 1
        tok = f"T{k:02d}"
        aid = keys[rec["key"]]
        ops[tok] = {"article_id": aid, "published": usable[aid]["published_at"][:10]}
        json.dump({"token": tok, "outlet": rec["outlet"], "title": rec["title"], "published": ops[tok]["published"],
                   "paragraphs": rec["paragraphs"]}, open(f"{out}/op_{tok}.json", "w"), ensure_ascii=False, indent=1)
json.dump(ops, open(f"{out}/ops.json", "w"), indent=1)
print(len(ops), "op-eds ->", out)
