"""Assemble gold records from extract + judge + verify + meta, and print pilot/full-run stats.

  python assemble_gold.py <base> <mode>        mode = pilot | full
Gold citation = judge matched it AND the verifier said yes. Writes <base>/gold_<mode>.jsonl.
"""
import collections
import glob
import json
import sys

base, mode = sys.argv[1], sys.argv[2]
d = f"{base}/recon/{mode}"
usable = {json.loads(line)["article_id"]: json.loads(line) for line in open(f"{base}/usable_v1.jsonl")}
split = json.load(open(f"{base}/split_v1.json"))["split"]

S = collections.Counter()
route = collections.Counter()
disagree, gold_rows, uncovered_examples = [], [], []
for fj in sorted(glob.glob(f"{d}/judge_out_*.json")):
    n = fj[-8:-5]
    try:
        jo = {o["key"]: o for o in json.load(open(fj))}
        ex = {o["key"]: o for o in json.load(open(f"{d}/extract_out_{n}.json"))}
        ji = {o["key"]: o for o in json.load(open(f"{d}/judge_in_{n}.json"))}
        meta = json.load(open(f"{d}/meta_{n}.json"))
        ver = json.load(open(f"{d}/verify_out_{n}.json"))
    except FileNotFoundError as e:
        print("skip batch", n, e.filename)
        continue
    for key, o in jo.items():
        if key not in meta:
            S["bad_key"] += 1
            continue
        aid, m = meta[key]["article_id"], meta[key]["candidates"]
        u = usable[aid]
        events = {e["id"]: e for e in ex[key]["events"]}
        v = {(x["event"], x["c"]): x for x in ver.get(key, [])}
        S["op_eds"] += 1
        cites = {}
        for e in o.get("events", []):
            S[f"event_{e.get('status')}"] += 1
            if e.get("status") == "not_covered" and len(uncovered_examples) < 40:
                uncovered_examples.append((u["title"][:50], events.get(e["id"], {}).get("phrase", "?")))
            for c in e.get("match", []):
                if c not in m:
                    S["invented_label"] += 1
                    continue
                S["pairs_proposed"] += 1
                verdict = v.get((e["id"], c), {}).get("verdict", "missing")
                S[f"verdict_{verdict}"] += 1
                if verdict != "yes":
                    disagree.append((u["title"][:45], events[e["id"]]["phrase"][:60],
                                     next(x["title"] for x in ji[key]["candidates"] if x["c"] == c)[:60], verdict))
                    continue
                rec = cites.setdefault(m[c]["story_id"], {"story_id": m[c]["story_id"], "events": [], "sentences": [],
                                                          **{k: m[c][k] for k in ("route_a", "route_b", "a_best_sim", "a_chunk_hits", "b_sim")}})
                rec["events"].append(e["id"])
                rec["sentences"].append(events[e["id"]]["sentence"])
        for x in o.get("extra", []):
            c = x.get("c")
            if c in m and v.get(("EXTRA", c), {}).get("verdict") == "yes":
                S["extra_gold"] += 1
                rec = cites.setdefault(m[c]["story_id"], {"story_id": m[c]["story_id"], "events": [], "sentences": [],
                                                          **{k: m[c][k] for k in ("route_a", "route_b", "a_best_sim", "a_chunk_hits", "b_sim")}})
                rec["events"].append("EXTRA")
                rec["sentences"].append(x.get("sentence", ""))
        for c in cites.values():
            route["both" if c["route_a"] and c["route_b"] else "A only" if c["route_a"] else "B only"] += 1
        peg = m.get(o.get("peg") or "", {}).get("story_id")
        S["with_gold"] += bool(cites)
        S["peg_found"] += peg is not None
        S["anchor_in_gold"] += u["anchor_story_id"] in cites
        S["peg_is_anchor"] += peg == u["anchor_story_id"]
        gold_rows.append({"article_id": aid, "split": split[aid], "outlet": u["outlet"], "title": u["title"],
                          "published_at": u["published_at"], "thesis": u["description"], "url": u["url"],
                          "peg_story_id": peg, "formation_anchor_story_id": u["anchor_story_id"],
                          "citations": list(cites.values()),
                          "not_covered_events": [events[e["id"]]["phrase"] for e in o.get("events", [])
                                                 if e.get("status") == "not_covered" and e["id"] in events],
                          "n_historical_events": sum(1 for e in events.values() if e.get("historical"))})

with open(f"{base}/gold_{mode}.jsonl", "w") as f:
    for r in gold_rows:
        f.write(json.dumps(r) + "\n")
n = max(S["op_eds"], 1)
cit = [len(r["citations"]) for r in gold_rows]
print(f"op-eds {S['op_eds']}  with >=1 gold citation {S['with_gold']}  gold citations {sum(cit)} "
      f"(median per op-ed {sorted(cit)[len(cit) // 2] if cit else 0}, max {max(cit) if cit else 0})")
print(f"events: matched {S['event_matched']}  not_covered {S['event_not_covered']}  historical {S['event_historical']}")
print(f"pairs proposed {S['pairs_proposed']}: verifier yes {S['verdict_yes']} no {S['verdict_no']} "
      f"unsure {S['verdict_unsure']} missing {S['verdict_missing']} error {S['verdict_error']}  | extras kept {S['extra_gold']}")
print(f"gold citations by route: {dict(route)}")
print(f"peg found {S['peg_found']}/{n}  peg == formation anchor {S['peg_is_anchor']}/{n}  "
      f"anchor in gold {S['anchor_in_gold']}/{n}  invented labels {S['invented_label']}  bad keys {S['bad_key']}")
print("\n-- verifier rejected (sample) --")
for t in disagree[:15]:
    print("  ", " | ".join(t))
print("\n-- not covered events (sample) --")
for t in uncovered_examples[:20]:
    print("  ", " | ".join(t))
