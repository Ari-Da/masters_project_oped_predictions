"""Batch op-eds for a Sonnet recount of recent news events. Local keys C001.. (never raw ids to the model).
Run from output/research/insight_gap:  python3 scripts/prep_recount.py
"""
import json
import os
import re

usable = [json.loads(line) for line in open("usable_v2.jsonl")]
bodies = {}
for line in open("bodies_v1.jsonl"):
    r = json.loads(line)
    bodies[r["article_id"]] = r["body"]
pilot = {line.strip() for line in open("harness/pilot/pilot_ids.txt") if line.strip()}
pick = [u for u in usable if len(u["recent_examples"]) < 3 or u["article_id"] in pilot]
by_id = {u["article_id"]: u for u in pick}
MD = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
N = 19
os.makedirs("recount", exist_ok=True)
keys = {f"C{i + 1:03d}": u["article_id"] for i, u in enumerate(pick)}
items = list(keys.items())
for b in range(N):
    with open(f"recount/batch_{b + 1:02d}.md", "w") as f:
        for k, aid in items[b::N]:
            u = by_id[aid]
            f.write(f"\n\n===== {k} | PUBLISHED {u['published_at'][:10]} | {u['title']}\n\n"
                    f"{MD.sub(lambda m: m.group(1), bodies[aid])}\n")
json.dump(keys, open("recount/keys.json", "w"), indent=0)
print(len(pick), "op-eds,", sum(u["article_id"] in pilot for u in pick), "pilot,", N, "batches")
