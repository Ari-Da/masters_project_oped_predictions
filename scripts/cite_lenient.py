"""Strict vs lenient scoring of the test rankings. Lenient also counts a candidate as right when its stored vector
is very close (cosine >= 0.88) to a key event: the near-duplicate rule. A hand check of 20 such cases (the
trained reranker's wrong #1s) found 19 the same happening, 1 unsure, 0 different.

    python cite_lenient.py [cut=0.88]

Scores every ranking file it finds for the same 798 test sentences: fused list (cite_baseline/cands.jsonl) and
each cite_baseline/rerank_*.jsonl. Prints @1/@5/@10/@20/@100 and MRR, strict and lenient.
"""
import glob
import json
import sys

import numpy as np

import citesearch as cs

CUT = float(sys.argv[1]) if len(sys.argv) > 1 else 0.88
pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}
C = {(c["token"], c["ref"]): c for c in map(json.loads, open("cite_baseline/cands.jsonl"))}
lists = {"fused": {k: c["fused"] for k, c in C.items()}}
for f in sorted(glob.glob("cite_baseline/rerank_*.jsonl")):
    lists[f.split("rerank_")[1][:-6]] = {(r["token"], r["ref"]): r["reranked"] for r in map(json.loads, open(f))}

_near = {}


def near(key):
    """Ids in the sentence's list that are a key event or within CUT of one."""
    if key not in _near:
        c, ev = C[key], C[key]["events"]
        allc = set().union(*(L[key] for L in lists.values() if key in L))
        kv = [pos_of[e] for e in ev if e in pos_of]
        ok = set(ev)
        cand = [e for e in allc if e in pos_of and e not in ok]
        if kv and cand:
            S = cs.V[[pos_of[e] for e in cand]].astype(np.float32) @ cs.V[kv].astype(np.float32).T
            ok |= {e for e, s in zip(cand, S.max(1)) if s >= CUT}
        _near[key] = ok
    return _near[key]


def score(firsts):
    f = np.array([x if x else 10**9 for x in firsts])
    return [np.mean(f <= k) for k in (1, 5, 10, 20, 100)] + [np.mean([1 / x if x else 0 for x in firsts])]


DUMP = {}
print(f"{len(C)} test sentences; lenient = key event OR cosine >= {CUT} to one\n")
print(f"{'method':<14}{'':>9}{'@1':>7}{'@5':>7}{'@10':>7}{'@20':>7}{'@100':>7}{'MRR':>8}")
for name, L in lists.items():
    for mode in ("strict", "lenient"):
        firsts = []
        for key, lst in L.items():
            ok = set(C[key]["events"]) if mode == "strict" else near(key)
            firsts.append(next((i for i, e in enumerate(lst, 1) if e in ok), None))
        DUMP[f"{name}|{mode}"] = {f"{k[0]}|{k[1]}": f for k, f in zip(L, firsts)}
        s = score(firsts)
        print(f"{name:<14}{mode:>9}" + "".join(f"{v:7.1%}" for v in s[:5]) + f"{s[5]:8.3f}")
json.dump(DUMP, open("cite_baseline/firsts.json", "w"))
print("wrote cite_baseline/firsts.json (rank of the first right event, per method, mode and sentence)")
