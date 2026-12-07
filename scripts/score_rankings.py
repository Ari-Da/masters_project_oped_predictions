"""Stage 2 of the evaluation: score saved rankings against one or more answer keys. Seconds to run.
    python score_rankings.py <rankings.json>[,<more rankings.json>] <gold.jsonl>[=label] [<gold.jsonl>=label ...]

Recall@k = share of an op-ed's gold events in the method's top k, averaged over op-eds (each op-ed counts
equally). The op-ed's own event is removed from its gold (finding the op-ed itself is not finding a source).
95% intervals: bootstrap over op-eds (2,000 resamples, seed 0).
"""
import json
import sys

import numpy as np

import igdata

KS = (10, 20, 50, 100, 200)
rank_files = sys.argv[1].split(",")
golds = [(a.split("=", 1) + [a])[:2] for a in sys.argv[2:]]

R = {}
meta = []
for f in rank_files:
    d = json.load(open(f))
    meta.append(f"{d['window_days']}d window")
    for tok, by_sys in d["rankings"].items():
        for name, ranked in by_sys.items():
            R.setdefault(name, {})[tok] = ranked
rng = np.random.default_rng(0)

for gpath, label in golds:
    gold = {}
    for g in map(json.loads, open(gpath)):
        ev = {e for c in g["citations"] for e in c["events"]} - {igdata.oped_event(g["article_id"])}
        if ev:
            gold[g["token"]] = ev
    print(f"\n=== {label}: {len(gold)} op-eds, {sum(map(len, gold.values()))} gold events ({', '.join(sorted(set(meta)))})")
    print(f"{'method':52} " + " ".join(f"{'@' + str(k):>6}" for k in KS) + "   @100 95% interval")
    for name, by_tok in R.items():
        toks = [t for t in gold if t in by_tok]
        m = np.array([[len(gold[t] & set(by_tok[t][:k])) / len(gold[t]) for k in KS] for t in toks])
        boot = [m[rng.integers(0, len(m), len(m)), 3].mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{name[:52]:52} " + " ".join(f"{v:>6.0%}" for v in m.mean(0)) + f"   {lo:.0%}–{hi:.0%}")
