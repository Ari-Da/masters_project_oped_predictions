"""Build the blind human-review set for the test answer key: every verifier-flagged pair (agent said
exact/probable, verifier said no/unsure) plus a seeded random sample of agreed pairs (verifier yes),
shuffled together so the reviewer cannot tell which group a pair came from.
    python build_review_set.py <harness/test> <out.json> [n_agreed=50] [seed=2026]
Each pair carries the op-ed paragraph around the sentence, the event's headlines and summary (as of
the op-ed date), and the hidden model verdicts. Decisions come back as overrides.jsonl lines.
"""
import glob
import json
import os
import random
import sys

import igdata

hdir, out_path = sys.argv[1], sys.argv[2]
N_AGREED = int(sys.argv[3]) if len(sys.argv) > 3 else 50
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 2026
usable = {}
for f in ("usable_v1.jsonl", "usable_v3.jsonl"):
    with open(f"{igdata.ROOT}/research/{f}") as fh:
        usable.update({r["article_id"]: r for r in map(json.loads, fh)})
ops = json.load(open(f"{hdir}/ops.json"))

flagged, agreed = [], []
for f in sorted(glob.glob(f"{hdir}/out_*.json")):
    tok = os.path.basename(f)[4:-5]
    ver = {(v["ref"], v["event"]): v for v in json.load(open(f"{hdir}/verify_{tok}.json"))}
    for r in json.load(open(f))["references"]:
        if r["status"] != "found" or r.get("confidence") not in ("exact", "probable"):
            continue
        for e in r["events"]:
            v = ver.get((r["id"], e))
            if not v:
                continue
            item = (tok, r, e, v)
            (agreed if v["verdict"] == "yes" else flagged).append(item)

sample = random.Random(SEED).sample(agreed, N_AGREED)
pairs = [(x, "flagged") for x in flagged] + [(x, "agreed") for x in sample]
random.Random(SEED + 1).shuffle(pairs)

rows = []
for (tok, r, e, v), group in pairs:
    aid, pub = ops[tok]["article_id"], ops[tok]["published"]
    op = json.load(open(f"{hdir}/op_{tok}.json"))
    u = usable.get(aid, {})
    ev = igdata.event(e) or (None, None, None)
    heads, seen = [], set()
    for day, dom, t in igdata.articles(e, pub, 60):
        if t not in seen:
            seen.add(t)
            heads.append([day, dom, t])
        if len(heads) == 12:
            break
    rows.append({
        "id": f"{tok}_{r['id']}_{e}", "token": tok, "ref": r["id"], "event_id": e, "article_id": aid,
        "oped": {"title": op["title"], "outlet": op["outlet"], "published": pub, "url": u.get("url"),
                 "thesis": u.get("description"), "para": r.get("para"),
                 "paragraph": op["paragraphs"].get(r.get("para"), ""), "sentence": r["sentence"]},
        "event": {"began": ev[0], "articles": ev[1], "summary": igdata.summary(e), "headlines": heads},
        "models": {"group": group, "agent_confidence": r["confidence"], "agent_description": r["description"],
                   "verifier": v["verdict"], "verifier_reason": v.get("reason")},
    })
json.dump({"seed": SEED, "n_flagged": len(flagged), "n_agreed_total": len(agreed), "n_agreed_sample": N_AGREED,
           "pairs": rows}, open(out_path, "w"), ensure_ascii=False)
print(f"{len(flagged)} flagged + {N_AGREED} of {len(agreed)} agreed = {len(rows)} pairs -> {out_path}")
