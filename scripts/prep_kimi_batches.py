"""Rebuild split_v1.json and write harness inputs for the Kimi labelling run over the training op-eds.
Run on the server from ~/insight_gap/research:   python3 scripts/prep_kimi_batches.py [seed=2026]

split_v1.json: op-eds published on/after 2026-09-10T17:54:20Z are test (README "Test cutoff"); 780 / 235.
Pool: train op-eds with no harness output yet (the 47 labelled ones are excluded), minus op-eds the tail
check (research/tail_check/report.json) says carry a roundup or related-news tail after the piece.
Order: one seeded shuffle; tokens K001, K002, ... in that order, so batch b is K(50b-49)..K(50b).
Writes harness/kimi/op_K###.json + ops.json + order.txt, and adds the K tokens to harness/ops_all.json.
"""
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, "scripts")
from textprep import is_boilerplate  # noqa: E402

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
CUT = "2026-09-10T17:54:20"
LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")


def paragraphs(body):                                   # identical to prep_run.paragraphs
    lines = [URL.sub("", LINK.sub(lambda m: m.group(1) or "", ln)).strip() for ln in body.split("\n")]
    return [ln for ln in lines if len(ln.split()) >= 8 and not is_boilerplate(ln)]


U = [json.loads(line) for line in open("usable_v3.jsonl")]
split = {u["article_id"]: ("test" if u["published_at"][:19] >= CUT else "train") for u in U}
json.dump({"cutoff": CUT + "Z", "split": split}, open("split_v1.json", "w"), indent=0)

labelled = set()
for f in glob.glob("harness/*/ops.json"):
    d = os.path.dirname(f)
    for tok, o in json.load(open(f)).items():
        if os.path.exists(f"{d}/out_{tok}.json"):
            labelled.add(o["article_id"])
tails = {r["article_id"] for r in json.load(open("tail_check/report.json"))
         if r["kimi_kind"] in ("roundup", "related") and r["kimi_cut"]}
pool = sorted((u for u in U if split[u["article_id"]] == "train" and u["article_id"] not in labelled
               and u["article_id"] not in tails), key=lambda u: u["article_id"])
random.Random(SEED).shuffle(pool)

bodies = {}
for line in open("bodies_v1.jsonl"):
    r = json.loads(line)
    bodies[r["article_id"]] = r["body"]
out = "harness/kimi"
os.makedirs(out, exist_ok=True)
ops = {}
for k, u in enumerate(pool, 1):
    tok = f"K{k:03d}"
    ops[tok] = {"article_id": u["article_id"], "published": u["published_at"][:10]}
    json.dump({"token": tok, "outlet": u["outlet"], "title": u["title"], "published": ops[tok]["published"],
               "paragraphs": {f"P{j}": p for j, p in enumerate(paragraphs(bodies[u["article_id"]]), 1)}},
              open(f"{out}/op_{tok}.json", "w"), ensure_ascii=False, indent=1)
json.dump(ops, open(f"{out}/ops.json", "w"), indent=1)
open(f"{out}/order.txt", "w").write("\n".join(ops) + "\n")
allops = json.load(open("harness/ops_all.json"))
allops.update(ops)
json.dump(allops, open("harness/ops_all.json", "w"), indent=1)
print(f"split: {sum(v == 'train' for v in split.values())} train / {sum(v == 'test' for v in split.values())} test; "
      f"labelled train excluded {len(labelled & {a for a, v in split.items() if v == 'train'})}; "
      f"tail-flagged excluded {len(tails & {a for a, v in split.items() if v == 'train'} - labelled)}; pool {len(pool)} -> {out}")
