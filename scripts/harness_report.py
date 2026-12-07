"""Per-op-ed table + examples for the harness test. Read-only DB. Run on the server:
  python harness_report.py <harness_dir> <ops.json> <usable_v1.jsonl>
"""
import glob
import json
import os
import random
import sys

import psycopg

from perspectives.common.config import load_config_from_env

hdir, ops_path, usable_path = sys.argv[1:4]
ops = json.load(open(ops_path))
usable = {json.loads(line)["article_id"]: json.loads(line) for line in open(usable_path)}
db = psycopg.connect(load_config_from_env().database.url)


def headline(eid):
    r = db.execute("SELECT e.seed_time::date, e.article_count, (SELECT title FROM articles a WHERE a.event_id = e.id "
                   "ORDER BY a.published_at LIMIT 1) FROM events e WHERE e.id = %s", [eid]).fetchone()
    return f"{r[0]} ({r[1]} art.) {r[2]}" if r else eid


rows, gold_ex, rej_ex, miss_ex = [], [], [], []
for f in sorted(glob.glob(f"{hdir}/out_T*.json")):
    tok = os.path.basename(f)[4:-5]
    out = json.load(open(f))
    ver = {(v["ref"], v["event"]): v for v in json.load(open(f"{hdir}/verify_{tok}.json"))}
    u = usable[ops[tok]["article_id"]]
    refs = out["references"]
    st = {s: sum(r["status"] == s for r in refs) for s in ("found", "not_found", "historical")}
    gold = [r for r in refs if any(ver.get((r["id"], e), {}).get("verdict") == "yes" for e in r.get("events", []))]
    rows.append((tok, u["outlet"], u["word_count"], len(refs), st["historical"], st["found"], st["not_found"], len(gold),
                 sum(len(r["events"]) for r in gold), u["title"]))
    for r in gold:
        gold_ex.append((u["title"], r))
    for (ref, e), v in ver.items():
        if v["verdict"] != "yes":
            r = next(x for x in refs if x["id"] == ref)
            rej_ex.append((u["title"], r, e, v))
    for r in refs:
        if r["status"] == "not_found":
            miss_ex.append((u["title"], r))

print("tok | outlet | words | refs | historical | found | not_found | gold refs | gold events | title")
for r in rows:
    print(" | ".join(str(x) for x in r[:9]) + " | " + r[9][:55])
w = sorted(r[2] for r in rows)
print(f"\nwords: min {w[0]} median {w[len(w) // 2]} max {w[-1]}")
random.seed(4)
print("\n=== GOLD examples (sentence -> matched event headline) ===")
for title, r in random.sample(gold_ex, 10):
    print(f"\n[{title[:50]}] {r['confidence']}\n  OP-ED: {r['sentence']}\n  EVENT: {headline(r['events'][0])}"
          + (f"  (+{len(r['events']) - 1} more events)" if len(r["events"]) > 1 else ""))
print("\n=== VERIFIER REJECTED (all) ===")
for title, r, e, v in rej_ex:
    print(f"\n[{title[:50]}] {v['verdict']}: {v['reason']}\n  OP-ED: {r['sentence'][:160]}\n  EVENT: {headline(e)}")
print("\n=== NOT FOUND (all) ===")
for title, r in miss_ex:
    print(f"  [{title[:40]}] {r['description']}")
