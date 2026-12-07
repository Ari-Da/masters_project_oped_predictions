"""Stage 1 of the evaluation: rank candidate events for every test op-ed with each untrained method,
and SAVE the rankings, so any answer key can be scored later without re-running (score_rankings.py).
    WINDOW=30 python rank_baselines.py <gold.jsonl> <out_rankings.json> [top=200]

Methods: keyword (BM25 over titles + summaries) and the event embedder (Qwen3-Embedding-0.6B, the model
that built the event vectors) with several query texts. Candidates = events that began within WINDOW days
up to the op-ed's publish date (nothing published later is ever seen). Only the op-ed list is taken from
the gold file; the gold events themselves are never read here.
"""
import json
import os
import sqlite3
import sys
import time
from datetime import date, timedelta

import numpy as np

import igdata
from perspectives.common.embedding import Embedder

gold_path, out_path = sys.argv[1:3]
TOP = int(sys.argv[3]) if len(sys.argv) > 3 else 200
WINDOW = int(os.environ.get("WINDOW", 30))
CLUSTER = "Instruct: Cluster news headlines about the same real-world event\n"
RETRIEVE = "Instruct: Given an opinion writer's claim, retrieve news events that support or motivate it\nQuery: "
I, R = igdata.IDX, f"{igdata.ROOT}/research"

usable = {}
for f in ("usable_v1.jsonl", "usable_v3.jsonl"):
    with open(f"{R}/{f}") as fh:
        usable.update({r["article_id"]: r for r in map(json.loads, fh)})
V = np.load(f"{I}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{I}/vec_ids.npy")
vday = np.load(f"{I}/vec_days.npy")
emb = Embedder(igdata.EMBED_MODEL, device=os.environ.get("DEVICE", "cpu"))
lite = sqlite3.connect(f"file:{I}/events_fts.sqlite?mode=ro", uri=True)
ops = [json.loads(line) for line in open(gold_path)]
body = igdata.bodies(g["article_id"] for g in ops)


def vec_top(q, prompt, end, k):
    qv = emb.encode(q, prompt=prompt).astype(np.float32)
    lo = int(np.searchsorted(vday, np.datetime64(end - timedelta(days=WINDOW))))
    hi = int(np.searchsorted(vday, np.datetime64(end), side="right"))
    best_s, best_i = np.empty(0, np.float32), np.empty(0, np.int64)
    for a in range(lo, hi, 200_000):                       # chunked: never a 6 GB float32 copy
        b = min(a + 200_000, hi)
        s = np.asarray(V[a:b], dtype=np.float32) @ qv
        kk = min(k, len(s))
        top = np.argpartition(-s, kk - 1)[:kk]
        best_s, best_i = np.concatenate([best_s, s[top]]), np.concatenate([best_i, top + a])
    order = np.argsort(-best_s)[:k]
    return [str(vid[i]) for i in best_i[order]]


def bm25_top(q, end, k):
    terms = [t for t in "".join(c if c.isalnum() else " " for c in q).split() if len(t) > 2][:30]
    if not terms:
        return []
    rows = lite.execute("SELECT event_id, bm25(docs) FROM docs WHERE docs MATCH ? AND day >= ? AND day <= ? "
                        "ORDER BY bm25(docs) LIMIT 5000",
                        [" OR ".join('"' + t + '"' for t in terms),
                         (end - timedelta(days=WINDOW)).isoformat(), end.isoformat()]).fetchall()
    best = {}
    for e, r in rows:
        best.setdefault(e, r)
    return sorted(best, key=best.get)[:k]


def opening(u):
    return " ".join(body.get(u["article_id"], "").split()[:300])


SYSTEMS = {
    "keyword (thesis)": lambda u, end: bm25_top(u["description"], end, TOP),
    "keyword (title + thesis)": lambda u, end: bm25_top(u["title"] + " " + u["description"], end, TOP),
    "embedder, cluster prompt (thesis)": lambda u, end: vec_top(u["description"], CLUSTER, end, TOP),
    "embedder, retrieval prompt (thesis)": lambda u, end: vec_top(u["description"], RETRIEVE, end, TOP),
    "embedder, retrieval prompt (title + thesis)":
        lambda u, end: vec_top(u["title"] + ". " + u["description"], RETRIEVE, end, TOP),
    "embedder, retrieval prompt (opening 300 words)": lambda u, end: vec_top(opening(u), RETRIEVE, end, TOP),
}
out = {"window_days": WINDOW, "top": TOP, "systems": list(SYSTEMS), "rankings": {}}
t0 = time.time()
for n, g in enumerate(ops, 1):
    u = usable[g["article_id"]]
    end = date.fromisoformat(g["published"])
    out["rankings"][g["token"]] = {name: fn(u, end) for name, fn in SYSTEMS.items()}
    if n % 10 == 0:
        print(f"{n}/{len(ops)} op-eds, {time.time() - t0:.0f}s", flush=True)
json.dump(out, open(out_path, "w"))
print(f"done: {len(ops)} op-eds x {len(SYSTEMS)} methods, window {WINDOW}d -> {out_path}", flush=True)
