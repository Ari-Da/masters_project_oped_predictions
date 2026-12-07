"""Blind human check of the Kimi agent pilot: a random sample of events Kimi matched that Sonnet never did.
    python make_kimi_check.py <sonnet_harness_dir> <kimi_out_dir> <TOKENS> <out.json> [n=30] [seed=2026]
Same pair format as build_review_set.py (op-ed paragraph + sentence; event headlines + summary to the op-ed
date), so the review page can show it. 'models' holds what the reviewer sees only after deciding.
"""
import json
import random
import sys

import igdata

sdir, kdir, toks, out_path = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 30
rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 2026)
R = igdata.ROOT + "/research"
usable = {}
for f in ("usable_v1.jsonl", "usable_v3.jsonl"):
    usable.update({u["article_id"]: u for u in map(json.loads, open(f"{R}/{f}"))})
ops = json.load(open(f"{sdir}/ops.json"))
gold = {g["token"]: {e for c in g["citations"] for e in c["events"]} for g in map(json.loads, open(f"{sdir}/gold.jsonl"))}
ok = lambda r: r["status"] == "found" and r.get("confidence") in ("exact", "probable")

cands, ctx = [], {}
for t in toks:
    S, K = json.load(open(f"{sdir}/out_{t}.json")), json.load(open(f"{kdir}/out_{t}.json"))
    se = {e for r in S["references"] if ok(r) for e in r["events"]} | gold.get(t, set())
    for r in K["references"]:
        if ok(r):
            for e in r["events"]:
                if e not in se:
                    cands.append((t, r, e))
    ctx[t] = S
pick = rng.sample(cands, min(N, len(cands)))
rng.shuffle(pick)


def heads(e, end, n=12):
    out, seen = [], set()
    for day, dom, title in igdata.articles(e, end, 60):
        if title not in seen:
            seen.add(title)
            out.append([day, dom, title])
        if len(out) == n:
            break
    return out


rows = []
for t, r, e in pick:
    op = json.load(open(f"{sdir}/op_{t}.json"))
    aid, pub = ops[t]["article_id"], ops[t]["published"]
    u = usable.get(aid, {})
    ev = igdata.event(e)
    s_same = [{"event": se_, "headline": (igdata.titles(se_, pub, 1) or [""])[0]}
              for sr in ctx[t]["references"] if ok(sr) and sr["para"] == r["para"] for se_ in sr["events"]]
    rows.append({
        "id": f"{t}_{r['id']}_{e}", "token": t, "ref": r["id"], "event_id": e, "article_id": aid,
        "oped": {"title": op["title"], "outlet": op["outlet"], "published": pub, "url": u.get("url"),
                 "thesis": u.get("description"), "para": r["para"],
                 "paragraph": op["paragraphs"].get(r["para"], ""), "sentence": r["sentence"]},
        "event": {"began": ev[0], "articles": ev[1], "summary": igdata.summary(e), "headlines": heads(e, pub)},
        "models": {"group": "kimi_extra", "kimi_confidence": r["confidence"], "kimi_description": r["description"],
                   "kimi_events_for_ref": len(r["events"]), "sonnet_same_paragraph": s_same},
        "queue": True})
json.dump({"seed": 2026, "n_candidates": len(cands), "pairs": rows}, open(out_path, "w"), ensure_ascii=False)
print(f"{len(rows)} of {len(cands)} Kimi-only matches -> {out_path}")
