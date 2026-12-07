"""Paired bootstrap over the test set: is the trained reranker's gain over untrained search real or luck?
Resamples OP-EDS (not sentences: sentences of one op-ed are not independent), 10,000 times, seed 2026, and
reports a 95% interval for each method's score and for the paired difference.

    python cite_bootstrap.py          (reads cite_baseline/firsts.json from cite_lenient.py)
"""
import json

import numpy as np

F = json.load(open("cite_baseline/firsts.json"))
B, rng = 10000, np.random.default_rng(2026)
keys = sorted(next(iter(F.values())))
ops = sorted({k.split("|")[0] for k in keys})
idx = {o: [i for i, k in enumerate(keys) if k.split("|")[0] == o] for o in ops}


def per_sentence(name, mode, metric):
    f = [F[f"{name}|{mode}"][k] for k in keys]
    if metric == "MRR":
        return np.array([1 / x if x else 0.0 for x in f])
    k = int(metric[1:])
    return np.array([1.0 if x and x <= k else 0.0 for x in f])


draws = [np.concatenate([idx[o] for o in rng.choice(ops, len(ops))]) for _ in range(B)]


def ci(v):
    bs = np.array([v[d].mean() for d in draws])
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), np.mean(bs <= 0)


print(f"{len(keys)} sentences from {len(ops)} op-eds, {B} op-ed resamples\n")
for mode in ("strict", "lenient"):
    print(f"== {mode}")
    for metric in ("@1", "@10", "MRR"):
        line = []
        for name in ("fused", "offshelf", "rr_f25", "rr_f50", "rr_full"):
            m, lo, hi, _ = ci(per_sentence(name, mode, metric))
            line.append(f"{name} {m:.3f} [{lo:.3f}-{hi:.3f}]")
        print(f"  {metric:<4} " + " | ".join(line))
        for a, b in (("rr_full", "fused"), ("rr_full", "offshelf"), ("rr_full", "rr_f25")):
            d = per_sentence(a, mode, metric) - per_sentence(b, mode, metric)
            m, lo, hi, p = ci(d)
            print(f"       {a} - {b}: {m:+.3f} [{lo:+.3f} to {hi:+.3f}]  share of resamples <= 0: {p:.4f}")
