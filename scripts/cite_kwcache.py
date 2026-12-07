"""Cache the keyword (BM25) top-100 of every test citation sentence, so later first stages (e.g. the trained
embedder) can be fused with keyword without re-running the slow searches. CPU only; read-only on the index.

    python cite_kwcache.py [cands=cite_baseline/cands.jsonl] [out=cite_baseline/kw.jsonl]

Uses the citations (and their order) of cands.jsonl; one line per citation: token, ref, keyword list.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import citesearch as cs

CANDS = sys.argv[1] if len(sys.argv) > 1 else "cite_baseline/cands.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cite_baseline/kw.jsonl"
C = [json.loads(line) for line in open(CANDS)]
t0 = time.time()
with ThreadPoolExecutor(8) as pool, open(OUT, "w") as fh:
    for n, (c, kw) in enumerate(zip(C, pool.map(lambda c: cs.bm25_top(c["sentence"], date.fromisoformat(c["published"])), C)), 1):
        fh.write(json.dumps({"token": c["token"], "ref": c["ref"], "keyword": kw}) + "\n")
        if n % 100 == 0:
            print(f"{n}/{len(C)} {time.time() - t0:.0f}s", flush=True)
print(f"wrote {OUT} · {time.time() - t0:.0f}s", flush=True)
