"""Sentence-level, part 2 baseline: re-sort each citation sentence's top-100 candidates (keyword + embedder,
fused) with Qwen3-Reranker-0.6B, off the shelf (no training). Read-only on the index; writes under <out_dir>/.

    DEVICE=cuda python cite_rerank.py [key=harness/test/gold_merged.jsonl] [out_dir=cite_baseline] [ADAPTER_DIR]
    (ADAPTER_DIR = <run>/adapter from cite_train_reranker.py; results go to rerank_<run>.jsonl)

Step 1 builds <out_dir>/cands.jsonl (per citation: sentence, its events, fused top-100) unless it exists, so
later trained rerankers re-sort exactly the same lists. Step 2 scores every (sentence, candidate) pair:
P("yes") that the event is the one the sentence refers to. Document = up to 6 headlines (to the op-ed date)
+ the event summary, as in rerank.py. Prints citation recall for fused vs reranked.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import citesearch as cs
import igdata
import reranker as rr

KEY = sys.argv[1] if len(sys.argv) > 1 else "harness/test/gold_merged.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cite_baseline"
ADAPTER = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
CANDS = f"{OUT}/cands.jsonl"

# Step 1: candidates
if not os.path.exists(CANDS):
    pool, t0, n_c = ThreadPoolExecutor(6), time.time(), 0
    key = [json.loads(line) for line in open(KEY)]
    with open(CANDS + ".part", "w") as fh:
        for n, g in enumerate(key, 1):
            own = igdata.oped_event(g["article_id"])
            end = date.fromisoformat(g["published"][:10])
            cits = [c for c in g["citations"] if set(c["events"]) - {own} and c.get("sentence")]
            if not cits:
                continue
            vec = cs.vec_top_many([c["sentence"] for c in cits], end)
            kws = list(pool.map(lambda c: cs.bm25_top(c["sentence"], end), cits))
            for c, v, kw in zip(cits, vec, kws):
                fh.write(json.dumps({"token": g["token"], "ref": c["ref"], "published": g["published"][:10],
                                     "sentence": c["sentence"], "events": sorted(set(c["events"]) - {own}),
                                     "has_name": cs.has_name(c["sentence"]), "fused": cs.rrf(kw, v)},
                                    ensure_ascii=False) + "\n")
                n_c += 1
            print(f"candidates {n}/{len(key)} op-eds, {n_c} citations, {time.time() - t0:.0f}s", flush=True)
    os.rename(CANDS + ".part", CANDS)
C = [json.loads(line) for line in open(CANDS)]

# Step 2: rerank (reranker.py holds the prompt, document and score shared with training)
model = rr.load(ADAPTER)
name = "reranker (trained)" if ADAPTER else "reranker (off-shelf)"
rows, t0 = [], time.time()
for n, c in enumerate(C, 1):
    s = rr.score(model, c["sentence"], [rr.doc_text(e, c["published"]) for e in c["fused"]])
    order = [e for _, e in sorted(zip(s, c["fused"]), key=lambda x: -x[0])]
    rows.append({**{k: c[k] for k in ("token", "ref", "sentence", "has_name")}, "n_events": len(c["events"]),
                 "reranked": order, "ranks": {"fused": cs.ranks(c["fused"], c["events"]), name: cs.ranks(order, c["events"])}})
    if n % 50 == 0:
        print(f"reranked {n}/{len(C)} citations, {time.time() - t0:.0f}s", flush=True)

tag = os.path.basename(os.path.dirname(ADAPTER.rstrip("/"))) if ADAPTER else "offshelf"
with open(f"{OUT}/rerank_{tag}.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print("\nCITATION RECALL (a citation is found when any of its events is in the top k)")
cs.table(rows, ["fused", name], "All")
cs.table([r for r in rows if r["has_name"]], ["fused", name], "Sentence names a person, place or organisation")
cs.table([r for r in rows if not r["has_name"]], ["fused", name], "Sentence names nothing")
print(f"\nwrote {OUT}/rerank_{tag}.jsonl · {time.time() - t0:.0f}s")
