"""Pilot: harness recent references vs Sonnet recount list, side by side.
Run from output/research/insight_gap:  python3 scripts/compare_pilot.py [TOK ...]
"""
import collections
import glob
import json
import sys

keys = json.load(open("recount/keys.json"))
lists = {}
for f in glob.glob("recount/out_*.json"):
    for k, v in json.load(open(f)).items():
        lists[keys[k]] = v
ops = json.load(open("harness/pilot/ops.json"))
usable = {json.loads(line)["article_id"]: json.loads(line) for line in open("usable_v2.jsonl")}
v3 = {json.loads(line)["article_id"] for line in open("usable_v3.jsonl")}
v1 = {json.loads(line)["article_id"]: json.loads(line) for line in open("usable_v1.jsonl")}
recent = {json.loads(line)["article_id"]: json.loads(line) for line in open("recent_full.jsonl")}

print("tok | words | hist | found | not_found | harness recent | sonnet | in v3 | title")
for tok, o in sorted(ops.items()):
    a = o["article_id"]
    refs = json.load(open(f"harness/pilot/out_{tok}.json"))["references"]
    st = collections.Counter(r["status"] for r in refs)
    s = len(lists[a]) if a in lists else f"-(gemma {recent.get(a, {}).get('recent_news')})"
    print(f"{tok} | {v1[a]['word_count']} | {st['historical']} | {st['found']} | {st['not_found']} | "
          f"{st['found'] + st['not_found']} | {s} | {a in v3} | {v1[a]['title'][:50]}")

for tok in sys.argv[1:]:
    a = ops[tok]["article_id"]
    refs = json.load(open(f"harness/pilot/out_{tok}.json"))["references"]
    print(f"\n===== {tok} {v1[a]['title'][:70]}\n-- harness (recent):")
    for r in refs:
        if r["status"] != "historical":
            print(f"  [{r['status']}] {r['description']}")
    print("-- sonnet recount:")
    for x in lists.get(a, []):
        print(f"  {x}")
