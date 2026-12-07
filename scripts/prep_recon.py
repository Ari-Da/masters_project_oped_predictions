"""Step 1 + pilot prep: fix the test cutoff, pick pilot op-eds from train, and write
paragraph-numbered extraction inputs (local keys O1..On per batch so agents never copy ids).

  python prep_recon.py <base> pilot    -> 20 train op-eds, 4 batches of 5
  python prep_recon.py <base> full     -> every usable op-ed (pilot included), batches of 8
"""
import json
import os
import random
import re
import sys

base, mode = sys.argv[1], sys.argv[2]
TEST_N = 300

_MD_IMG = re.compile(r"!?\[[^\]]*\]\([^)]*\)")
_URL = re.compile(r"https?://\S+")


def paragraphs(body: str) -> list[str]:
    lines = [_URL.sub("", _MD_IMG.sub("", ln)).strip() for ln in body.split("\n")]
    return [ln for ln in lines if len(ln.split()) >= 8]


usable = [json.loads(line) for line in open(f"{base}/usable_v1.jsonl")]
usable = [u for u in usable if "/letters" not in u["url"]]                 # the one letters page
bodies = {}
for line in open(f"{base}/bodies_v1.jsonl"):
    r = json.loads(line)
    bodies[r["article_id"]] = r["body"]

usable.sort(key=lambda u: u["published_at"])
cut = usable[-TEST_N]["published_at"]
split = {u["article_id"]: ("test" if u["published_at"] >= cut else "train") for u in usable}
with open(f"{base}/split_v1.json", "w") as f:
    json.dump({"test_cutoff_published_at": cut, "n_train": sum(v == "train" for v in split.values()),
               "n_test": sum(v == "test" for v in split.values()), "split": split}, f)
print("cutoff", cut, "train", sum(v == "train" for v in split.values()),
      "test", sum(v == "test" for v in split.values()))

outdir = f"{base}/recon/{mode}"
os.makedirs(outdir, exist_ok=True)
if mode == "pilot":
    train = [u for u in usable if split[u["article_id"]] == "train"]
    random.seed(11)
    chosen, size = random.sample(train, 20), 5
else:
    # everything, pilot op-eds included: the extraction prompt changed after the pilot, so the
    # pilot's outputs are not comparable and are re-derived with the frozen settings
    chosen, size = usable, 8

for b in range(0, len(chosen), size):
    n = b // size + 1
    keys, recs = {}, []
    for i, u in enumerate(chosen[b:b + size], 1):
        k = f"O{i}"
        keys[k] = u["article_id"]
        ps = paragraphs(bodies[u["article_id"]])
        recs.append({"key": k, "outlet": u["outlet"], "title": u["title"], "published": u["published_at"][:10],
                     "paragraphs": {f"P{j}": p for j, p in enumerate(ps, 1)}})
    json.dump(keys, open(f"{outdir}/keys_{n:03d}.json", "w"))
    with open(f"{outdir}/extract_in_{n:03d}.json", "w") as f:
        json.dump(recs, f, ensure_ascii=False, indent=1)
print(mode, len(chosen), "op-eds in", (len(chosen) + size - 1) // size, "batches ->", outdir)
