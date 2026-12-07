"""Harness stats + gold assembly. Read-only DB. Run on the server:
  python harness_stats.py <harness_dir> <ops.json> <calls.jsonl> [overrides.jsonl]

A match = a found reference with confidence exact|probable, and one of its events. Borderline material
(not_found, unsure) never becomes gold. The verifier is advisory: it sorts matches into
  agreed      verifier said yes            -> gold unless a human override drops it
  for review  verifier said no/unsure/...  -> NOT gold unless a human override keeps it
overrides.jsonl rows: {"token", "ref", "event", "decision": "keep" | "drop", "note"}.
A reference read from page boilerplate (related-article headlines, captions; see textprep.py) is not the
author's citation and is skipped. Each gold event carries contains_oped: the op-ed's own article sits
in that event, so evaluation must mask it out of the event's text and embedding.
Writes <harness_dir>/gold.jsonl and <harness_dir>/review.txt (the hand-check list).
"""
import collections
import glob
import json
import os
import sys

import igdata
from textprep import is_boilerplate

hdir, ops_path, calls_path = sys.argv[1:4]
ov_path = sys.argv[4] if len(sys.argv) > 4 else f"{hdir}/overrides.jsonl"
ops = json.load(open(ops_path))
calls = [json.loads(line) for line in open(calls_path)] if os.path.exists(calls_path) else []
overrides = {(o["token"], o["ref"], o["event"]): o["decision"]
             for o in (json.loads(line) for line in open(ov_path) if line.strip())} if os.path.exists(ov_path) else {}
first_by = {}                                      # (op, event) -> endpoint that first surfaced it
for c in sorted(calls, key=lambda c: c["t"]):
    if c["endpoint"] in ("/kw", "/vec"):
        for e in c["returned"]:
            first_by.setdefault((c["op"], e), c["endpoint"][1:])
per_op_calls = collections.Counter(c["op"] for c in calls)
# an event id must have come back from this op-ed's own tool calls (search or open): blocks invented ids
from_tools = {(c["op"], c.get("event")) for c in calls if c["endpoint"] == "/open"} | \
    {(c["op"], e) for c in calls if c["endpoint"] in ("/kw", "/vec") for e in c["returned"]}
models = {}
for mf in glob.glob(f"{hdir}/models.json"):
    models = json.load(open(mf))


def headline(eid, end):
    r = igdata.event(eid)
    return f"{r[0]} ({r[1]} art.) {(igdata.titles(eid, end, 1) or [None])[0]}" if r else eid


S, conf, verd, route, evid, tier = (collections.Counter() for _ in range(6))
gold_rows, gold_events, review = [], [], []
for f in sorted(glob.glob(f"{hdir}/out_*.json")):
    tok = os.path.basename(f)[4:-5]
    out = json.load(open(f))
    vpath = f"{hdir}/verify_{tok}.json"
    ver = {(v["ref"], v["event"]): v for v in json.load(open(vpath))} if os.path.exists(vpath) else {}
    S["op_eds"] += 1
    op_path = f"{hdir}/op_{tok}.json"
    paras = json.load(open(op_path))["paragraphs"] if os.path.exists(op_path) else {}
    own_event = igdata.oped_event(ops[tok]["article_id"])
    cites = []
    for r in out["references"]:
        if is_boilerplate(paras.get(r.get("para"), "x.")):
            S["refs_from_boilerplate_skipped"] += 1
            continue
        S[f"ref_{r['status']}"] += 1
        if r["status"] != "found":
            continue
        conf[r.get("confidence")] += 1
        if r.get("confidence") not in ("exact", "probable"):
            continue
        kept = []
        for e in r.get("events", []):
            if calls and (tok, e) not in from_tools:
                S["events_not_from_tools_dropped"] += 1
                continue
            v = ver.get((r["id"], e), {"verdict": "missing", "reason": ""})
            verd[v["verdict"]] += 1
            o = overrides.get((tok, r["id"], e))
            if v["verdict"] == "yes":
                keep = o != "drop"
                tier["agreed_dropped_by_human" if o == "drop" else "agreed"] += 1
            else:
                keep = o == "keep"
                tier[{"keep": "review_kept_by_human", "drop": "review_dropped_by_human"}.get(o, "review_pending")] += 1
                if o is None:
                    review.append((tok, r, e, v))
            if keep:
                kept.append(e)
                route[first_by.get((tok, e), "opened directly")] += 1
        if kept:
            S["refs_gold"] += 1
            cites.append({"ref": r["id"], "para": r["para"], "sentence": r["sentence"],
                          "description": r["description"], "confidence": r["confidence"], "events": kept,
                          "contains_oped": [e for e in kept if e == own_event]})
            gold_events += kept
            S["gold_events_containing_the_oped"] += sum(e == own_event for e in kept)
    S["op_eds_with_gold"] += bool(cites)
    gold_rows.append({"token": tok, "article_id": ops[tok]["article_id"], "published": ops[tok]["published"],
                      "peg": out.get("peg"), "citations": cites, "tool_calls": per_op_calls[tok],
                      "model": models.get(tok, "sonnet")})

_ev, _enr = igdata.events(gold_events), igdata.enriched(gold_events)
meta = {e: (e, bool(m[2]), e in _enr, m[1]) for e, m in _ev.items()}
for e in set(gold_events):
    _, in_story, enriched, n = meta.get(e, (e, False, False, 0))
    evid["summary" if enriched else "titles_only"] += 1
    evid["in_a_story"] += in_story
    evid["singleton"] += n == 1
with open(f"{hdir}/gold.jsonl", "w") as fh:
    for r in gold_rows:
        fh.write(json.dumps(r) + "\n")
with open(f"{hdir}/review.txt", "w") as fh:
    fh.write("Hand-check list: matches the verifier did not agree with. To decide one, add a line to overrides.jsonl:\n"
             '  {"token": "...", "ref": "...", "event": "...", "decision": "keep" | "drop", "note": "..."}\n')
    for tok, r, e, v in review:
        fh.write(f"\n{tok} {r['id']} {e} | agent: {r['confidence']} | verifier: {v['verdict']}: {v['reason']}\n"
                 f"  OP-ED: {r['sentence']}\n  EVENT: {headline(e, ops[tok]['published'])}\n")

recent = S["ref_found"] + S["ref_not_found"]
print(f"op-eds {S['op_eds']}  with >=1 gold reference {S['op_eds_with_gold']}")
print(f"references: found {S['ref_found']}  not_found {S['ref_not_found']}  historical {S['ref_historical']}"
      f"  -> found share of recent {S['ref_found'] / max(recent, 1):.0%}  | gold references {S['refs_gold']}")
print(f"confidence: {dict(conf)}   event ids no tool returned (dropped): {S['events_not_from_tools_dropped']}")
print(f"verifier on exact/probable pairs: {dict(verd)}")
print(f"tiers: {dict(tier)}   (review list: {len(review)} pairs -> {hdir}/review.txt)")
print(f"gold distinct events {len(set(gold_events))}: {dict(evid)}")
print(f"first surfaced by: {dict(route)}")
cc = sorted(per_op_calls.values())
print(f"tool calls per op-ed: median {cc[len(cc) // 2] if cc else 0}, max {max(cc) if cc else 0}, total {sum(cc)}")
print(f"gold references per op-ed: {sorted(len(r['citations']) for r in gold_rows)}")
print(f"references skipped as page boilerplate: {S['refs_from_boilerplate_skipped']}   "
      f"gold events that contain the op-ed itself (mask at eval): {S['gold_events_containing_the_oped']}")
