"""Merge the Sonnet recount into the density cut (>= 3 recent news events).
Op-eds gemma listed >= 3 examples for are kept on that; the recounted ones use Sonnet's count.
Run from output/research/insight_gap:  python3 scripts/merge_recount.py
"""
import collections
import glob
import json

MIN = 3
keys = json.load(open("recount/keys.json"))
counts, missing = {}, []
for f in sorted(glob.glob("recount/out_*.json")):
    for k, lst in json.load(open(f)).items():
        if k in keys:
            counts[keys[k]] = len(lst)
missing = [k for k, a in keys.items() if a not in counts]
print(f"recounted {len(counts)} / {len(keys)}; missing keys: {missing[:20]}")

# pilot check: harness recent refs (found + not_found) vs recount
ops = json.load(open("harness/pilot/ops.json"))
print("\npilot tok | harness recent | sonnet count | agree on >=3")
agree = n = 0
for tok, o in sorted(ops.items()):
    out = json.load(open(f"harness/pilot/out_{tok}.json"))
    h = sum(r["status"] in ("found", "not_found") for r in out["references"])
    s = counts.get(o["article_id"])
    if s is None:
        continue
    n += 1
    agree += (h >= MIN) == (s >= MIN)
    print(f"{tok} | {h} | {s} | {'yes' if (h >= MIN) == (s >= MIN) else 'NO'}")
print(f"agreement {agree}/{n}")

usable = [json.loads(line) for line in open("usable_v2.jsonl")]
kept = []
for u in usable:
    c = counts.get(u["article_id"])
    u["recent_count"] = c if c is not None else len(u["recent_examples"])
    u["recent_count_source"] = "sonnet" if c is not None else "gemma"
    if u["recent_count"] >= MIN:
        kept.append(u)
with open("usable_v3.jsonl", "w") as f:
    for u in kept:
        f.write(json.dumps(u) + "\n")
recounted = [u for u in usable if u["article_id"] in counts and len(u["recent_examples"]) < MIN]
print(f"\nrecounted (gemma < {MIN}): {len(recounted)}, now >= {MIN}: "
      f"{sum(counts[u['article_id']] >= MIN for u in recounted)}")
print("sonnet count distribution on those:",
      sorted(collections.Counter(min(counts[u['article_id']], 10) for u in recounted).items()))
test = {a for a, s in json.load(open("split_v1.json"))["split"].items() if s == "test"}
print(f"kept {len(kept)} / {len(usable)}: train {sum(u['article_id'] not in test for u in kept)}, "
      f"test {sum(u['article_id'] in test for u in kept)}")
