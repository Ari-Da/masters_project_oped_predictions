"""Bigger first-stage lists for the test sentences: keyword top-K + (untrained) embedder top-K, fused, kept to K.
Prints the ceiling (citation recall: is a right event anywhere in the list) at 100 / 200 / K, and writes
<out_dir>/cands.jsonl in the format cite_rerank.py reads, so the trained reranker can re-sort the bigger list.

    python cite_pool.py [K=300] [out_dir=cite_pool300] [cands=cite_baseline/cands.jsonl]

The sentences, dates and right events come from the existing test cands.jsonl (same 798 citations).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import torch

import citesearch as cs
import qencoder as qe

K = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = sys.argv[2] if len(sys.argv) > 2 else f"cite_pool{K}"
CANDS = sys.argv[3] if len(sys.argv) > 3 else "cite_baseline/cands.jsonl"
os.makedirs(OUT, exist_ok=True)
C = [json.loads(line) for line in open(CANDS)]
t0 = time.time()

KWF = f"{OUT}/kw.jsonl"
if os.path.exists(KWF):
    kw = [json.loads(line)["keyword"] for line in open(KWF)]
    print(f"keyword top {K}: reusing {KWF}", flush=True)
else:
    print(f"keyword top {K} for {len(C)} sentences ...", flush=True)
    kw = []
    with ThreadPoolExecutor(8) as pool:
        for n, k in enumerate(pool.map(lambda c: cs.bm25_top(c["sentence"], date.fromisoformat(c["published"]), K), C), 1):
            kw.append(k)
            if n % 100 == 0:
                print(f"  keyword {n}/{len(C)} {time.time() - t0:.0f}s", flush=True)
    with open(KWF, "w") as fh:
        for c, k in zip(C, kw):
            fh.write(json.dumps({"token": c["token"], "ref": c["ref"], "keyword": k}) + "\n")

print(f"embedder top {K} (GPU) ...", flush=True)
m = qe.load()
emb = {}
by_op = {}
for i, c in enumerate(C):
    by_op.setdefault(c["published"], []).append(i)
with torch.no_grad():                                     # inference only: no activations kept
    for pub, idx in by_op.items():
        for a in range(0, len(idx), 16):
            part = idx[a:a + 16]
            for i, lst in zip(part, qe.top(qe.encode(m, [C[i]["sentence"] for i in part]), date.fromisoformat(pub), K)):
                emb[i] = lst

rows = []
with open(f"{OUT}/cands.jsonl", "w") as fh:
    for i, c in enumerate(C):
        fused = cs.rrf(kw[i], emb[i], k=K)
        fh.write(json.dumps({**{x: c[x] for x in ("token", "ref", "published", "sentence", "events", "has_name")},
                             "fused": fused}, ensure_ascii=False) + "\n")
        rows.append(cs.ranks(fused, c["events"])["first"])
print(f"\nCEILING (share of {len(C)} sentences with a right event anywhere in the combined list)")
for k in sorted({100, 200, K}):
    print(f"  top {k:>4}: {sum(f is not None and f <= k for f in rows) / len(rows):.1%}")
print(f"wrote {OUT}/cands.jsonl · {time.time() - t0:.0f}s", flush=True)
