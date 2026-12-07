"""Shared pieces for the sentence-level experiments: first-stage search (keyword, embedder, fused) for ONE
citation sentence, the candidate window rule, and the citation-recall table. Read-only on the index.

Window: events that began within WINDOW (365) days up to the op-ed's publish date, the rule the labelling
agent searched under. Keyword = BM25 over titles + summaries, common words dropped. Embedder =
Qwen3-Embedding-0.6B (built the event vectors), one pass over the window per op-ed for all its sentences.
"""
import os
import re
import sqlite3
import threading
from datetime import timedelta

import numpy as np

import igdata

WINDOW, TOP, KS = 365, 100, (1, 5, 10, 20, 50, 100)
PROMPT = "Instruct: Given a sentence from an opinion piece, retrieve the news event it refers to\nQuery: "
I = igdata.IDX
V = np.load(f"{I}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{I}/vec_ids.npy")
vday = np.load(f"{I}/vec_days.npy")
_tl = threading.local()
_emb = None


def embedder():
    global _emb
    if _emb is None:
        from perspectives.common.embedding import Embedder
        _emb = Embedder(igdata.EMBED_MODEL, device=os.environ.get("DEVICE", "cpu"))
    return _emb


def lite():                                              # one read-only connection per thread
    if not hasattr(_tl, "c"):
        _tl.c = sqlite3.connect(f"file:{I}/events_fts.sqlite?mode=ro", uri=True)
    return _tl.c


def vec_top_many(qs, end, k=TOP):
    """Top-k event ids for each query; one pass over the window's vectors for all of them."""
    Q = np.asarray([embedder().encode(q, prompt=PROMPT) for q in qs], dtype=np.float32)
    lo = int(np.searchsorted(vday, np.datetime64(end - timedelta(days=WINDOW))))
    hi = int(np.searchsorted(vday, np.datetime64(end), side="right"))
    best_s = np.empty((len(qs), 0), np.float32)
    best_i = np.empty((len(qs), 0), np.int64)
    for a in range(lo, hi, 200_000):
        b = min(a + 200_000, hi)
        S = np.asarray(V[a:b], dtype=np.float32) @ Q.T                                 # (chunk, n)
        kk = min(k, b - a)
        top = np.argpartition(-S, kk - 1, axis=0)[:kk].T                               # (n, kk)
        best_s = np.concatenate([best_s, np.take_along_axis(S.T, top, 1)], 1)
        best_i = np.concatenate([best_i, top + a], 1)
    order = np.argsort(-best_s, 1)[:, :k]
    return [[str(vid[i]) for i in best_i[j, order[j]]] for j in range(len(qs))]


STOP = set("the and that with from this have has had was were are for not but they their them its his her she him "
           "you your our who what when where which will would could should been being into over than then there "
           "these those about after before also just more most such some very only other while because said says"
           .split())


def bm25_top(q, end, k=TOP):
    terms = [t for t in "".join(c if c.isalnum() else " " for c in q).split()
             if len(t) > 2 and t.lower() not in STOP][:30]
    if not terms:
        return []
    rows = lite().execute("SELECT event_id, bm25(docs) FROM docs WHERE docs MATCH ? AND day >= ? AND day <= ? "
                          "ORDER BY bm25(docs) LIMIT 5000",
                          [" OR ".join('"' + t + '"' for t in terms),
                           (end - timedelta(days=WINDOW)).isoformat(), end.isoformat()]).fetchall()
    best = {}
    for e, r in rows:
        best.setdefault(e, r)
    return sorted(best, key=best.get)[:k]


def rrf(*lists, k=TOP, c=60):
    s = {}
    for lst in lists:
        for r, e in enumerate(lst):
            s[e] = s.get(e, 0) + 1 / (c + r + 1)
    return sorted(s, key=s.get, reverse=True)[:k]


WORD = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
NOT_NAMES = set("ai ceo gdp tv ok i covid monday tuesday wednesday thursday friday saturday sunday january february "
                "march april may june july august september october november december".split())
STARTERS = set("the a an in on at but and or so yet this that these those it its he she they we you i "
               "as if when while after before since last next one two many some most all no not there "
               "what why how who for from with by to of our their his her my your".split())


def has_name(sentence):
    """Crude: does the sentence name a person, place or organisation?"""
    for w in WORD.findall(sentence):
        if w[0].isupper() and w.lower().strip("'’") not in NOT_NAMES and w.lower() not in STARTERS:
            return True
    return False


def ranks(lst, ev):
    pos = [lst.index(e) + 1 for e in ev if e in lst]
    return {"first": min(pos) if pos else None, "all": sorted(pos)}


def table(rows, methods, label):
    print(f"\n{label}: {len(rows)} citations")
    print(f"{'method':22} " + " ".join(f"@{k:<5}" for k in KS) + "   event recall @10 / @100")
    for m in methods:
        cr = [np.mean([r["ranks"][m]["first"] is not None and r["ranks"][m]["first"] <= k for r in rows]) for k in KS]
        er = [np.mean([sum(p <= k for p in r["ranks"][m]["all"]) / r["n_events"] for r in rows]) for k in (10, 100)]
        print(f"{m:22} " + " ".join(f"{x:5.0%} " for x in cr) + f"   {er[0]:.0%} / {er[1]:.0%}")
