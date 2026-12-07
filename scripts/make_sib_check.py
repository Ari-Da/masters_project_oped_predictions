"""Human check of the 'near-duplicate' finding: test sentences where the trained reranker's #1 is NOT a labelled
event, but its stored vector is very close (cosine >= 0.88) to one that is. Is it the same happening reported
twice (a split event), or a different one?

    python make_sib_check.py [rerank=cite_baseline/rerank_rr_full.jsonl] [out=sib_pairs.json] [n=20] [seed=2026]

Per case: the op-ed paragraph + sentence; the labelled event closest to the #1 ("A"); the #1 itself ("B");
both with headlines to the op-ed date + summary. A and B are shown in random order so the reviewer does not
know which one the model picked.
"""
import json
import random
import sys

import numpy as np

import citesearch as cs
import igdata

RR = sys.argv[1] if len(sys.argv) > 1 else "cite_baseline/rerank_rr_full.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "sib_pairs.json"
N = int(sys.argv[3]) if len(sys.argv) > 3 else 20
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 2026)
CUT = 0.88
R = igdata.ROOT + "/research"

pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}
cand = {(c["token"], c["ref"]): c for c in map(json.loads, open("cite_baseline/cands.jsonl"))}
ops = json.load(open("harness/test/ops.json"))
gold = {g["token"]: {c["ref"]: c for c in g["citations"]} for g in map(json.loads, open("harness/test/gold_merged.jsonl"))}
usable = {}
for f in ("usable_v1.jsonl", "usable_v3.jsonl"):
    usable.update({u["article_id"]: u for u in map(json.loads, open(f"{R}/{f}"))})

pool = []
for r in map(json.loads, open(RR)):
    c = cand[(r["token"], r["ref"])]
    top = r["reranked"][0]
    if top in c["events"] or top not in pos_of:
        continue
    lab = [e for e in c["events"] if e in pos_of]
    if not lab:
        continue
    sims = cs.V[[pos_of[e] for e in lab]].astype(np.float32) @ cs.V[pos_of[top]].astype(np.float32)
    j = int(np.argmax(sims))
    if sims[j] >= CUT:
        pool.append((r, c, lab[j], float(sims[j])))
print(f"{len(pool)} wrong #1s with cosine >= {CUT} to a labelled event")
pick = rng.sample(pool, min(N, len(pool)))


def heads(e, end, n=8):
    out, seen = [], set()
    for day, dom, title in igdata.articles(e, end, 60):
        if title not in seen:
            seen.add(title)
            out.append([day, dom, title])
        if len(out) == n:
            break
    return out


def ev(e, pub):
    m = igdata.event(e) or (None, 0, None)
    return {"id": e, "began": m[0], "articles": m[1], "summary": igdata.summary(e), "headlines": heads(e, pub)}


rows = []
for r, c, right, sim in pick:
    t, pub = r["token"], c["published"]
    op = json.load(open(f"harness/test/op_{t}.json"))
    g = gold[t][r["ref"]]
    aid = ops[t]["article_id"]
    u = usable.get(aid, {})
    a, b = ev(right, pub), ev(r["reranked"][0], pub)
    flip = rng.random() < 0.5
    rows.append({"id": f"{t}_{r['ref']}", "token": t, "ref": r["ref"], "article_id": aid,
                 "oped": {"title": op["title"], "outlet": op["outlet"], "published": pub, "url": u.get("url"),
                          "para": g.get("para"), "paragraph": op["paragraphs"].get(g.get("para"), ""),
                          "sentence": c["sentence"]},
                 "left": b if flip else a, "right": a if flip else b,
                 "truth": {"labelled": right, "model_top": r["reranked"][0], "cosine": round(sim, 3),
                           "n_labelled": len(c["events"])}})
json.dump({"seed": 2026, "cut": CUT, "n_pool": len(pool), "pairs": rows}, open(OUT, "w"), ensure_ascii=False)
print(f"{len(rows)} cases -> {OUT}")
