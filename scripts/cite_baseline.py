"""Sentence-level baseline: search the archive with ONE citation sentence and check whether that citation's
events come back. Untrained methods only. Read-only on everything; writes only under research/cite_baseline/.

    DEVICE=cuda python cite_baseline.py [key=harness/test/gold_merged.jsonl] [out_dir=cite_baseline]

Per citation (the op-ed's own event removed): query = the citation's sentence. Candidates = events that
began within WINDOW (365) days up to the op-ed's publish date, the same rule the labelling agent searched under.
Methods: keyword (BM25 over titles + summaries), embedder (Qwen3-Embedding-0.6B, the model that built the
event vectors), and the two fused (reciprocal-rank fusion). A citation counts as FOUND at k when ANY of its
events is in the top k (citation recall); event recall is reported alongside.
Prints a table and writes per-citation ranks to <out_dir>/ranks.jsonl.
"""
import json
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np

import igdata
from perspectives.common.embedding import Embedder

KEY = sys.argv[1] if len(sys.argv) > 1 else "harness/test/gold_merged.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cite_baseline"
WINDOW, TOP, KS = 365, 100, (1, 5, 10, 20, 50, 100)
PROMPT = "Instruct: Given a sentence from an opinion piece, retrieve the news event it refers to\nQuery: "
os.makedirs(OUT, exist_ok=True)

I = igdata.IDX
V = np.load(f"{I}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{I}/vec_ids.npy")
vday = np.load(f"{I}/vec_days.npy")
_tl = threading.local()


def lite():                                              # one read-only connection per thread
    if not hasattr(_tl, "c"):
        _tl.c = sqlite3.connect(f"file:{I}/events_fts.sqlite?mode=ro", uri=True)
    return _tl.c


emb = Embedder(igdata.EMBED_MODEL, device=os.environ.get("DEVICE", "cpu"))


def vec_top_many(qs, end, k):
    """Top-k event ids for each query, one pass over the window's vectors for all of an op-ed's queries."""
    Q = np.asarray([emb.encode(q, prompt=PROMPT) for q in qs], dtype=np.float32)      # (n, 1024)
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
    return [[str(vid[i]) for i in best_i[j, order[j]]] for j in range(len(qs))]     # row j's ids, row j's order


STOP = set("the and that with from this have has had was were are for not but they their them its his her she him "
           "you your our who what when where which will would could should been being into over than then there "
           "these those about after before also just more most such some very only other while because said says"
           .split())


def bm25_top(q, end, k):
    """rank_baselines.bm25_top, minus common words: a sentence's 'the/and/that' OR-match millions of titles
    and made each search take 15-20 s; dropping them barely moves the top results (checked on X001)."""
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
    """Crude: does the sentence name a person, place or organisation? A capitalised word (or an acronym such
    as NATO), not counting common words like 'AI', months, or an ordinary word that starts a sentence."""
    for w in WORD.findall(sentence):
        if not w[0].isupper() or w.lower().strip("'’") in NOT_NAMES:
            continue
        if w.lower() in STARTERS:                    # 'The', 'It' after a full stop are not names
            continue
        return True
    return False


POOL = ThreadPoolExecutor(6)
rows, t0 = [], time.time()
key = [json.loads(line) for line in open(KEY)]
for n, g in enumerate(key, 1):
    own = igdata.oped_event(g["article_id"])
    end = date.fromisoformat(g["published"][:10])
    cits = [c for c in g["citations"] if set(c["events"]) - {own} and c.get("sentence")]
    if not cits:
        continue
    vec = vec_top_many([c["sentence"] for c in cits], end, TOP)
    kws = list(POOL.map(lambda c: bm25_top(c["sentence"], end, TOP), cits))
    for c, v, kw in zip(cits, vec, kws):
        ev = set(c["events"]) - {own}
        res = {"token": g["token"], "ref": c["ref"], "sentence": c["sentence"], "n_events": len(ev),
               "has_name": has_name(c["sentence"]), "ranks": {}}
        for m, lst in (("keyword", kw), ("embedder", v), ("fused", rrf(kw, v))):
            pos = [lst.index(e) + 1 for e in ev if e in lst]
            res["ranks"][m] = {"first": min(pos) if pos else None, "all": sorted(pos)}
        rows.append(res)
    print(f"{n}/{len(key)} op-eds, {len(rows)} citations, {time.time() - t0:.0f}s", flush=True)

with open(f"{OUT}/ranks.jsonl", "w") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def table(sub, label):
    print(f"\n{label}: {len(sub)} citations")
    print(f"{'method':10} " + " ".join(f"@{k:<5}" for k in KS) + "   event recall @10 / @100")
    for m in ("keyword", "embedder", "fused"):
        cr = [np.mean([r["ranks"][m]["first"] is not None and r["ranks"][m]["first"] <= k for r in sub]) for k in KS]
        er = [np.mean([sum(p <= k for p in r["ranks"][m]["all"]) / r["n_events"] for r in sub]) for k in (10, 100)]
        print(f"{m:10} " + " ".join(f"{x:5.0%} " for x in cr) + f"   {er[0]:.0%} / {er[1]:.0%}")


print("\nCITATION RECALL (a citation is found when any of its events is in the top k)")
table(rows, "All")
table([r for r in rows if r["has_name"]], "Sentence names a person, place or organisation")
table([r for r in rows if not r["has_name"]], "Sentence names nothing")
print(f"\nwrote {OUT}/ranks.jsonl · {time.time() - t0:.0f}s")
