"""How much does fusion lose on events that have no stored vector? Read-only on the index; writes only under
cite_baseline/.

    DEVICE=cuda python cite_fusion_check.py [cut=0.88]

The vector index holds only events with >= 2 articles (build_index.py), so a 1-article event can reach the
fused list only through keyword search, where RRF gives it at most 1/61. Example: X001 DR6, keyword #1,
fused #22. This script
  1. recomputes the embedder top 100 per sentence and checks plain RRF reproduces the stored fused list,
  2. counts how many key events / sentences have no vector,
  3. scores keyword, embedder, fused (RRF) and fused_va ("vector-aware": an event with no vector counts its
     keyword term twice, as if the embedder had ranked it the same), strict and lenient,
  4. writes cite_baseline/cands_va.jsonl (cands.jsonl with fused = the vector-aware list) for reranking.
Lenient = key event OR cosine >= cut to one; it cannot see near-duplicates that lack a vector.
"""
import json
import sys
from collections import defaultdict
from datetime import date

import numpy as np

import citesearch as cs

CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.88
pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}
C = [json.loads(line) for line in open("cite_baseline/cands.jsonl")]
KW = {(k["token"], k["ref"]): k["keyword"] for k in map(json.loads, open("cite_baseline/kw.jsonl"))}


def rrf_va(kw, vec, k=cs.TOP, c=60):
    s = {}
    for lst in (kw, vec):
        for r, e in enumerate(lst):
            s[e] = s.get(e, 0) + 1 / (c + r + 1)
    for r, e in enumerate(kw):
        if e not in pos_of:                       # no vector: it could never be in the embedder list
            s[e] += 1 / (c + r + 1)
    return sorted(s, key=s.get, reverse=True)[:k]


by_op = defaultdict(list)
for c in C:
    by_op[c["token"]].append(c)
L = {m: {} for m in ("keyword", "embedder", "fused", "fused_va")}
same = 0
for n, (t, cs_) in enumerate(by_op.items(), 1):
    vecs = cs.vec_top_many([c["sentence"] for c in cs_], date.fromisoformat(cs_[0]["published"]))
    for c, v in zip(cs_, vecs):
        key, kw = (c["token"], c["ref"]), KW[(c["token"], c["ref"])]
        L["keyword"][key], L["embedder"][key] = kw, v
        L["fused"][key], L["fused_va"][key] = cs.rrf(kw, v), rrf_va(kw, v)
        same += L["fused"][key] == c["fused"]
    if n % 20 == 0:
        print(f"{n}/{len(by_op)} op-eds", flush=True)
print(f"plain RRF reproduces the stored fused list for {same}/{len(C)} sentences")

ev_all = [e for c in C for e in c["events"]]
novec = [e for e in ev_all if e not in pos_of]
sent_none = sum(all(e not in pos_of for e in c["events"]) for c in C)
print(f"key events with no vector: {len(novec)}/{len(ev_all)} ({len(novec) / len(ev_all):.0%}); "
      f"sentences where NO key event has a vector: {sent_none}/{len(C)} ({sent_none / len(C):.0%})")
for m in ("keyword", "fused", "fused_va"):
    share = np.mean([np.mean([e not in pos_of for e in L[m][k][:10]]) for k in L[m]])
    print(f"  share of {m} top 10 with no vector: {share:.0%}")

_near = {}


def near(c):
    key = (c["token"], c["ref"])
    if key not in _near:
        ev, ok = c["events"], set(c["events"])
        kv = [pos_of[e] for e in ev if e in pos_of]
        cand = [e for e in set().union(*(L[m][key] for m in L)) if e in pos_of and e not in ok]
        if kv and cand:
            S = cs.V[[pos_of[e] for e in cand]].astype(np.float32) @ cs.V[kv].astype(np.float32).T
            ok |= {e for e, s in zip(cand, S.max(1)) if s >= CUT}
        _near[key] = ok
    return _near[key]


def score(m, mode, rows):
    f = []
    for c in rows:
        ok = set(c["events"]) if mode == "strict" else near(c)
        f.append(next((i for i, e in enumerate(L[m][(c["token"], c["ref"])], 1) if e in ok), None))
    a = np.array([x or 10**9 for x in f])
    return [np.mean(a <= k) for k in (1, 10, 100)] + [np.mean([1 / x if x else 0 for x in f])]


for label, rows in (("all sentences", C), ("sentences with a vectorless key event",
                                          [c for c in C if any(e not in pos_of for e in c["events"])])):
    print(f"\n{label}: {len(rows)}")
    print(f"{'method':<10}{'mode':>9}{'@1':>7}{'@10':>7}{'@100':>7}{'MRR':>8}")
    for m in L:
        for mode in ("strict", "lenient"):
            s = score(m, mode, rows)
            print(f"{m:<10}{mode:>9}" + "".join(f"{v:7.1%}" for v in s[:3]) + f"{s[3]:8.3f}")

with open("cite_baseline/cands_va.jsonl", "w") as fh:
    for c in C:
        fh.write(json.dumps(dict(c, fused=L["fused_va"][(c["token"], c["ref"])]), ensure_ascii=False) + "\n")
print("\nwrote cite_baseline/cands_va.jsonl")
