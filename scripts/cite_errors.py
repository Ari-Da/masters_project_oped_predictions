"""Error analysis of a reranker run on the test sentences: why is the #1 wrong?

    python cite_errors.py [rerank=cite_baseline/rerank_rr_full.jsonl] [out=cite_errors]

Every wrong #1 gets exactly one type, checked in this order:
  near_dup     the #1's stored vector is very close (cosine >= 0.88) to a key event: likely the same
               happening filed twice (being checked by hand on 20 cases)
  not_in_list  no key event is anywhere in the candidate list, so no reranker could get it
  ranked_2_5   a key event is in the list at #2-#5
  ranked_6_100 a key event is in the list, but lower
For not_in_list it also records why the list may have missed it (no stored vector, older than 30 days, sentence
names nothing), and for wrong-but-in-list cases how the #1 relates to the key event (same topic by vector
0.70-0.88 vs unrelated; days apart). Writes <out>/errors.jsonl and <out>/summary.json, prints a table and
3 examples per type.
"""
import json
import os
import random
import sys
from collections import Counter
from datetime import date

import numpy as np

import citesearch as cs
import igdata

RR = sys.argv[1] if len(sys.argv) > 1 else "cite_baseline/rerank_rr_full.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "cite_errors"
os.makedirs(OUT, exist_ok=True)
NEAR, TOPIC = 0.88, 0.70

pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}
cand = {(c["token"], c["ref"]): c for c in map(json.loads, open("cite_baseline/cands.jsonl"))}
R = [json.loads(line) for line in open(RR)]
meta = igdata.events({e for r in R for e in cand[(r["token"], r["ref"])]["events"] + r["reranked"][:1]})
day = lambda e: date.fromisoformat(meta[e][0]) if e in meta and meta[e][0] else None


def cos(a, b):
    if a not in pos_of or b not in pos_of:
        return None
    return float(cs.V[pos_of[a]].astype(np.float32) @ cs.V[pos_of[b]].astype(np.float32))


rows = []
for r in R:
    c = cand[(r["token"], r["ref"])]
    ev, top, pub = c["events"], r["reranked"][0], date.fromisoformat(c["published"])
    first = cs.ranks(r["reranked"], ev)["first"]
    sims = [s for s in (cos(top, e) for e in ev) if s is not None]
    best = max(sims) if sims else None
    row = {"token": r["token"], "ref": r["ref"], "sentence": c["sentence"], "has_name": c["has_name"],
           "first": first, "top": top, "top_sim": best, "events": ev}
    if first == 1:
        row["type"] = "correct"
    elif best is not None and best >= NEAR:
        row["type"] = "near_dup"
    elif first is None:
        row["type"] = "not_in_list"
        ages = [(pub - day(e)).days for e in ev if day(e)]
        row["why"] = {"no_vector": all(e not in pos_of for e in ev),
                      "older_30d": bool(ages) and min(ages) > 30,
                      "names_nothing": not c["has_name"]}
        row["age_days"] = min(ages) if ages else None
    else:
        row["type"] = "ranked_2_5" if first <= 5 else "ranked_6_100"
    if row["type"] in ("ranked_2_5", "ranked_6_100"):
        row["top_relation"] = "no_vector" if best is None else "same_topic" if best >= TOPIC else "unrelated"
        gaps = [abs((day(top) - day(e)).days) for e in ev if day(top) and day(e)]
        row["days_apart"] = min(gaps) if gaps else None
    rows.append(row)

with open(f"{OUT}/errors.jsonl", "w") as fh:
    for row in rows:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

n = len(rows)
T = Counter(r["type"] for r in rows)
print(f"{RR}: {n} test sentences\n")
for t in ("correct", "near_dup", "not_in_list", "ranked_2_5", "ranked_6_100"):
    print(f"  {t:<13} {T[t]:>4}  {T[t] / n:6.1%}")
nl = [r for r in rows if r["type"] == "not_in_list"]
W = Counter(k for r in nl for k, v in r["why"].items() if v)
print(f"\nnot_in_list ({len(nl)}): " + ", ".join(f"{k} {v}" for k, v in W.items())
      + f", none of these {sum(not any(r['why'].values()) for r in nl)}")
print(f"  median age of the newest key event: {np.median([r['age_days'] for r in nl if r['age_days'] is not None]):.0f} days")
il = [r for r in rows if r["type"] in ("ranked_2_5", "ranked_6_100")]
Rl = Counter(r["top_relation"] for r in il)
print(f"in list, wrong #1 ({len(il)}): " + ", ".join(f"{k} {v}" for k, v in Rl.items())
      + f"; median days between #1 and key event {np.median([r['days_apart'] for r in il if r['days_apart'] is not None]):.0f}")
by_name = {h: Counter(r["type"] for r in rows if r["has_name"] == h) for h in (True, False)}
for h, c in by_name.items():
    tot = sum(c.values())
    print(f"  sentence {'names something' if h else 'names nothing'} ({tot}): "
          + ", ".join(f"{t} {c[t] / tot:.0%}" for t in ("correct", "near_dup", "not_in_list", "ranked_2_5", "ranked_6_100")))
json.dump({"n": n, "types": T, "not_in_list_why": W, "in_list_top_relation": Rl,
           "by_has_name": {str(h): c for h, c in by_name.items()}}, open(f"{OUT}/summary.json", "w"), indent=1)

rng = random.Random(2026)
for t in ("near_dup", "not_in_list", "ranked_2_5", "ranked_6_100"):
    print(f"\n--- {t}")
    for r in rng.sample([x for x in rows if x["type"] == t], 3):
        pub = cand[(r["token"], r["ref"])]["published"]
        print(f"  [{r['token']} {r['ref']}] {r['sentence'][:160]}")
        print(f"     key: {(igdata.titles(r['events'][0], pub, 1) or ['?'])[0][:110]}")
        print(f"     #1 : {(igdata.titles(r['top'], pub, 1) or ['?'])[0][:110]}  (sim {r['top_sim'] if r['top_sim'] is None else round(r['top_sim'], 2)}, first right at {r['first']})")
