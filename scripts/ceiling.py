"""Candidate-pool ceiling: what share of an op-ed's gold events appear ANYWHERE in the top k of a set of
methods (their union). A reranker re-sorting that pool can never score higher than this.
    python ceiling.py <gold.jsonl> <rankings.json>[,<more rankings.json>] [k,k,...]
Prints, per window and for all windows merged: the best single method's recall@k and the union of all
methods at k. Averaged per op-ed; the op-ed's own event is removed from its gold (as in score_rankings).
"""
import json
import sys

import numpy as np

import igdata

gold_path, rank_arg = sys.argv[1:3]
KS = [int(k) for k in (sys.argv[3] if len(sys.argv) > 3 else "100,200,500").split(",")]

gold = {}
for g in map(json.loads, open(gold_path)):
    ev = {e for c in g["citations"] for e in c["events"]} - {igdata.oped_event(g["article_id"])}
    if ev:
        gold[g["token"]] = ev

runs = []
for f in rank_arg.split(","):
    d = json.load(open(f))
    runs.append((f"{d['window_days']}d", d["top"], d["rankings"]))


def recall(pool_fn, k):
    vals = [len(gold[t] & pool_fn(t, k)) / len(gold[t]) for t in gold]
    return float(np.mean(vals))


def report(label, sel):
    depth = min(top for _, top, _ in sel)
    ks = [k for k in KS if k <= depth]
    methods = sorted({m for _, _, r in sel for by in r.values() for m in by})
    print(f"\n=== {label}: {len(gold)} op-eds (ranked to depth {depth})")
    print(f"{'':44}" + "".join(f"{'@' + str(k):>8}" for k in ks))
    for m in methods:
        row = []
        for k in ks:
            row.append(recall(lambda t, k, m=m: {e for _, _, r in sel for e in r.get(t, {}).get(m, [])[:k]}, k))
        print(f"{m[:44]:44}" + "".join(f"{v:>8.0%}" for v in row))
    union = [recall(lambda t, k: {e for _, _, r in sel for by in [r.get(t, {})] for m in by for e in by[m][:k]}, k) for k in ks]
    print(f"{'UNION of all methods (the ceiling)':44}" + "".join(f"{v:>8.0%}" for v in union))


for lbl, top, r in runs:
    report(lbl, [(lbl, top, r)])
if len(runs) > 1:
    report(" + ".join(l for l, _, _ in runs), runs)
