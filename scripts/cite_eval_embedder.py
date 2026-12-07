"""Test-set first stage with a trained sentence-side embedder: its top 100 per citation sentence, fused with the
cached keyword top 100 (cite_kwcache.py), scored like cite_baseline. Writes <out_dir>/cands.jsonl in the format
cite_rerank.py reads, so a reranker can re-sort these lists next ("both trained").

    python cite_eval_embedder.py <ADAPTER_DIR|none> <out_dir> [cands=cite_baseline/cands.jsonl] [kw=cite_baseline/kw.jsonl]

ADAPTER_DIR none = the untrained query side through the same GPU path (must match cite_baseline's embedder row).
"""
import json
import os
import sys
import time
from datetime import date

import citesearch as cs
import qencoder as qe

ADAPTER = None if sys.argv[1] == "none" else sys.argv[1]
OUT = sys.argv[2]
CANDS = sys.argv[3] if len(sys.argv) > 3 else "cite_baseline/cands.jsonl"
KW = sys.argv[4] if len(sys.argv) > 4 else "cite_baseline/kw.jsonl"
os.makedirs(OUT, exist_ok=True)

C = [json.loads(line) for line in open(CANDS)]
kw = {(r["token"], r["ref"]): r["keyword"] for r in map(json.loads, open(KW))}
m = qe.load(ADAPTER)
t0, rows = time.time(), []
by_op = {}
for c in C:
    by_op.setdefault((c["token"], c["published"]), []).append(c)
with open(f"{OUT}/cands.jsonl", "w") as fh:
    for (_, pub), cs_ in by_op.items():
        lists = qe.top(qe.encode(m, [c["sentence"] for c in cs_]), date.fromisoformat(pub))
        for c, emb in zip(cs_, lists):
            k = kw[(c["token"], c["ref"])]
            fused = cs.rrf(k, emb)
            fh.write(json.dumps({**{x: c[x] for x in ("token", "ref", "published", "sentence", "events", "has_name")},
                                 "embedder": emb, "fused": fused}, ensure_ascii=False) + "\n")
            rows.append({"has_name": c["has_name"], "n_events": len(c["events"]),
                         "ranks": {"keyword": cs.ranks(k, c["events"]), "embedder": cs.ranks(emb, c["events"]),
                                   "fused": cs.ranks(fused, c["events"])}})
label = "trained" if ADAPTER else "untrained (GPU path)"
print(f"\nCITATION RECALL, sentence embedder {label}")
cs.table(rows, ["keyword", "embedder", "fused"], "All")
cs.table([r for r in rows if r["has_name"]], ["keyword", "embedder", "fused"], "Sentence names a person, place or organisation")
cs.table([r for r in rows if not r["has_name"]], ["keyword", "embedder", "fused"], "Sentence names nothing")
mrr = {mth: sum(1 / r["ranks"][mth]["first"] for r in rows if r["ranks"][mth]["first"]) / len(rows) for mth in ("keyword", "embedder", "fused")}
print("MRR", {k: round(v, 3) for k, v in mrr.items()})
print(f"wrote {OUT}/cands.jsonl · {time.time() - t0:.0f}s")
