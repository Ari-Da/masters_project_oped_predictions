"""Write harness inputs for a random sample of TRAIN op-eds from usable_v3 (pilot excluded).
Link text is kept (the pilot's splitter dropped it with the URL). Tokens R001.. per run.
Run from output/research/insight_gap:  python3 scripts/prep_run.py <run_name> <n> [seed]
Writes harness/<run>/op_<tok>.json, harness/<run>/ops.json, harness/ops_all.json (pilot + every run).
"""
import glob
import json
import os
import random
import re
import sys

from textprep import is_boilerplate

run, n = sys.argv[1], int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
SPLIT = sys.argv[4] if len(sys.argv) > 4 else "train"
PREFIX = sys.argv[5] if len(sys.argv) > 5 else "R"
out = f"harness/{run}"
os.makedirs(out, exist_ok=True)
split = json.load(open("split_v1.json"))["split"]
pilot = {line.strip() for line in open("harness/pilot/pilot_ids.txt") if line.strip()}
taken = set(pilot)
for f in glob.glob("harness/*/ops.json"):
    taken |= {o["article_id"] for o in json.load(open(f)).values()}
pool = [json.loads(line) for line in open("usable_v3.jsonl")]
pool = sorted((u for u in pool if split[u["article_id"]] == SPLIT and u["article_id"] not in taken),
              key=lambda u: u["article_id"])
chosen = random.Random(seed).sample(pool, n)
bodies = {}
for line in open("bodies_v1.jsonl"):
    r = json.loads(line)
    bodies[r["article_id"]] = r["body"]

LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)")   # images dropped, link text kept
URL = re.compile(r"https?://\S+")


def paragraphs(body):
    lines = [URL.sub("", LINK.sub(lambda m: m.group(1) or "", ln)).strip() for ln in body.split("\n")]
    return [ln for ln in lines if len(ln.split()) >= 8 and not is_boilerplate(ln)]


ops = {}
for i, u in enumerate(chosen, 1):
    tok = f"{PREFIX}{i:03d}"
    ops[tok] = {"article_id": u["article_id"], "published": u["published_at"][:10]}
    json.dump({"token": tok, "outlet": u["outlet"], "title": u["title"], "published": ops[tok]["published"],
               "paragraphs": {f"P{j}": p for j, p in enumerate(paragraphs(bodies[u["article_id"]]), 1)}},
              open(f"{out}/op_{tok}.json", "w"), ensure_ascii=False, indent=1)
json.dump(ops, open(f"{out}/ops.json", "w"), indent=1)
allops = {}
for f in sorted(glob.glob("harness/*/ops.json")):
    allops.update(json.load(open(f)))
json.dump(allops, open("harness/ops_all.json", "w"), indent=1)
print(len(ops), "op-eds ->", out, "| ops_all", len(allops), "| pool left", len(pool) - n)
