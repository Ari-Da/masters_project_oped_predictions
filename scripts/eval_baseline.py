"""Baseline retrieval: given only an op-ed's thesis (or title, or its opening), how many of its gold events
does off-the-shelf search put in the top k? No training. Read-only. Run on the server as perspectives:
  python eval_baseline.py <idx_dir> <usable_v3.jsonl> <gold.jsonl> [<gold.jsonl> ...] > out.txt

Candidate pool: events that began within the 365 days up to the op-ed's publish date (as the harness saw).
Vector pool = events with >= 2 articles (the index); gold singletons are out of reach and reported.
Gold events holding the op-ed's own article are left out (their centroid contains the answer).
"""
import collections
import json
import sqlite3
import sys
from datetime import date, timedelta

import numpy as np
import igdata
from perspectives.common.embedding import Embedder

idx, usable_path = sys.argv[1:3]
gold_paths = sys.argv[3:]
KS = (10, 20, 50, 100)
import os
WINDOW = int(os.environ.get("WINDOW", 365))          # days back from publication
ONLY = os.environ.get("ONLY", "")                     # run only systems whose name contains this
CLUSTER = "Instruct: Cluster news headlines about the same real-world event\n"
RETRIEVE = "Instruct: Given an opinion writer's claim, retrieve news events that support or motivate it\nQuery: "

usable = {}
for p in usable_path.split(","):                    # later files win
    usable.update({json.loads(line)["article_id"]: json.loads(line) for line in open(p)})
V = np.load(f"{idx}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{idx}/vec_ids.npy")
vday = np.load(f"{idx}/vec_days.npy")
in_vec = set(vid.tolist())
emb = Embedder(igdata.EMBED_MODEL, device="cpu")
lite = sqlite3.connect(f"file:{idx}/events_fts.sqlite?mode=ro", uri=True)


def vec_top(q, prompt, end, k):
    qv = emb.encode(q, prompt=prompt).astype(np.float32)
    lo = int(np.searchsorted(vday, np.datetime64(end - timedelta(days=WINDOW))))
    hi = int(np.searchsorted(vday, np.datetime64(end), side="right"))
    s = np.asarray(V[lo:hi], dtype=np.float32) @ qv
    top = np.argpartition(-s, k)[:k]
    return [str(vid[lo + i]) for i in top[np.argsort(-s[top])]]


def bm25_top(q, end, k):
    terms = [t for t in "".join(c if c.isalnum() else " " for c in q).split() if len(t) > 2][:30]
    match = " OR ".join('"' + t + '"' for t in terms)
    rows = lite.execute("SELECT event_id, bm25(docs) FROM docs WHERE docs MATCH ? AND day >= ? AND day <= ? "
                        "ORDER BY bm25(docs) LIMIT 3000",
                        [match, (end - timedelta(days=WINDOW)).isoformat(), end.isoformat()]).fetchall()
    best = {}
    for e, r in rows:
        best.setdefault(e, r)
    return sorted(best, key=best.get)[:k]


ops = []
for gp in gold_paths:
    for line in open(gp):
        g = json.loads(line)
        gold = {e for c in g["citations"] for e in c["events"]} - {igdata.oped_event(g["article_id"])}
        if gold:
            ops.append((g, gold))
body = igdata.bodies(g["article_id"] for g, _ in ops)

systems = {
    "keyword (thesis)": lambda u, end: bm25_top(u["description"], end, max(KS)),
    "embedder, cluster prompt (thesis)": lambda u, end: vec_top(u["description"], CLUSTER, end, max(KS)),
    "embedder, retrieval prompt (thesis)": lambda u, end: vec_top(u["description"], RETRIEVE, end, max(KS)),
    "embedder, retrieval prompt (title)": lambda u, end: vec_top(u["title"], RETRIEVE, end, max(KS)),
    "embedder, retrieval prompt (thesis + title)":
        lambda u, end: vec_top(u["title"] + ". " + u["description"], RETRIEVE, end, max(KS)),
    "embedder, retrieval prompt (opening 300 words)":
        lambda u, end: vec_top(" ".join(body.get(u["article_id"], "").split()[:300]), RETRIEVE, end, max(KS)),
}
systems = {k: v for k, v in systems.items() if ONLY in k}
rec = collections.defaultdict(lambda: collections.defaultdict(list))
reach = []
for g, gold in ops:
    u = usable[g["article_id"]]
    end = date.fromisoformat(g["published"])
    reach.append(len(gold & in_vec) / len(gold))
    for name, fn in systems.items():
        got = fn(u, end)
        for k in KS:
            rec[name][k].append(len(gold & set(got[:k])) / len(gold))
    print(f"{g['token']} gold {len(gold)} | {u['description'][:90]}", file=sys.stderr, flush=True)

print(f"op-eds {len(ops)}, gold events {sum(len(g) for _, g in ops)}; "
      f"share of gold inside the vector index (>=2 articles): {np.mean(reach):.0%}")
print("mean recall of gold events in top k (per op-ed, then averaged)")
print("system | " + " | ".join(f"@{k}" for k in KS))
for name in systems:
    print(name + " | " + " | ".join(f"{np.mean(rec[name][k]):.0%}" for k in KS))
