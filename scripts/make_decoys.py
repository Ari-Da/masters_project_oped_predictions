"""Decoy pairs for testing a judge model: the right answer should be DROP.
    python make_decoys.py <pairs.json> <gold.jsonl> <ids_file> <out_pairs.json> [seed=7]
For each pair id in ids_file, keep its op-ed sentence and swap in an event the SAME op-ed cites for a
DIFFERENT reference: same topic and writer, different happening. A judge that keeps everything fails these.
Caveat: event formation can split one happening into two events, so a few decoys may truly be the same
happening; any decoy a judge keeps gets read by eye before it counts against the judge.
"""
import json
import random
import sys

import igdata

pairs_path, gold_path, ids_path, out_path = sys.argv[1:5]
rng = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 7)
P = {p["id"]: p for p in json.load(open(pairs_path))["pairs"]}
gold = {g["token"]: g for g in map(json.loads, open(gold_path))}

out = []
for pid in open(ids_path).read().split():
    p = P[pid]
    g = gold.get(p["token"])
    if not g:
        continue
    own = igdata.oped_event(g["article_id"])
    this_ref = {e for c in g["citations"] if c["ref"] == p["ref"] for e in c["events"]} | {p["event_id"], own}
    pool = sorted({e for c in g["citations"] if c["ref"] != p["ref"] for e in c["events"]} - this_ref)
    if not pool:
        continue
    e = rng.choice(pool)
    pub = p["oped"]["published"]
    heads, seen = [], set()
    for day, dom, t in igdata.articles(e, pub, 60):
        if t not in seen:
            seen.add(t)
            heads.append([day, dom, t])
        if len(heads) == 12:
            break
    ev = igdata.event(e)
    out.append({"id": f"{pid}__decoy_{e}", "token": p["token"], "ref": p["ref"], "event_id": e,
                "article_id": p["article_id"], "oped": p["oped"],
                "event": {"began": ev[0], "articles": ev[1], "summary": igdata.summary(e), "headlines": heads},
                "models": {"group": "decoy"}})
json.dump({"pairs": out}, open(out_path, "w"))
print(f"{len(out)} decoys -> {out_path}")
