"""Training data for the sentence-level models (embedder query side + reranker). Read-only on labels, traces
and the index; writes only <out_dir>/train.jsonl (resumable: op-eds already written are skipped).

    DEVICE=cuda python cite_traindata.py [out_dir=cite_train] [val_share=0.1] [seed=2026]

Labels: the 327 training op-eds' agent outputs (Kimi 30, GLM 48, DeepSeek 202 + DeepSeek relabel of the 47
earlier ones). One row per reference with status 'found', confidence exact/probable, and at least one event
left after removing the op-ed's own event. 'unsure' matches are dropped.

Per row:
  positives   the labelled events (the op-ed's own event removed)
  candidates  the SAME first stage as the test set (citesearch: keyword + embedder fused, top 100, 365-day
              window up to the op-ed date), each with its rank, whether it is a positive, its highest cosine
              to any positive (sib_sim: lets training drop near-copies of a source rather than call them
              wrong; threshold chosen later), and whether the agent opened it and did not record it
  agent_rejected  events the agent opened (open_event) in this op-ed and recorded nowhere, assigned to the
              row whose sentence is closest to the event (cosine, frozen embedder); they are added to
              candidates if the first stage missed them (rank None)
  split       'train' or 'val': val_share of op-eds, chosen by a seeded shuffle, for stopping/tuning only
"""
import glob
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np

import citesearch as cs
import igdata

OUT = sys.argv[1] if len(sys.argv) > 1 else "cite_train"
VAL = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 2026
DIRS = ["kimi_agent/train", "glm_agent/train", "deepseek_agent/train", "deepseek_agent/relabel_train"]
os.makedirs(OUT, exist_ok=True)
PATH = f"{OUT}/train.jsonl"

ops = json.load(open("harness/ops_all.json"))
labels = {}                                              # token -> (dir, out json)
for d in DIRS:
    for f in glob.glob(f"{d}/out_*.json"):
        r = json.load(open(f))
        labels[r["token"]] = (d, r)
toks = sorted(labels)
order = toks[:]
random.Random(SEED).shuffle(order)
val = set(order[:round(len(order) * VAL)])
done = {json.loads(line)["token"] for line in open(PATH)} if os.path.exists(PATH) else set()
print(f"{len(toks)} op-eds ({len(val)} val), {len(done)} already written", flush=True)

pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}


def vec(e):
    i = pos_of.get(e)
    return None if i is None else np.asarray(cs.V[i], dtype=np.float32)


pool, t0, n_rows = ThreadPoolExecutor(6), time.time(), 0
with open(PATH, "a") as fh:
    for n, tok in enumerate(toks, 1):
        if tok in done:
            continue
        d, out = labels[tok]
        own = igdata.oped_event(ops[tok]["article_id"])
        end = date.fromisoformat(ops[tok]["published"][:10])
        refs = [x for x in out["references"] if x["status"] == "found" and x.get("confidence") in ("exact", "probable")
                and set(x.get("events") or []) - {own} and x.get("sentence")]
        if not refs:
            continue
        sents = [x["sentence"] for x in refs]
        fused = [cs.rrf(kw, v) for kw, v in zip(pool.map(lambda s: cs.bm25_top(s, end), sents),
                                                 cs.vec_top_many(sents, end))]
        # agent's opened-but-unrecorded events, each assigned to the closest sentence
        recorded = {e for x in out["references"] for e in (x.get("events") or [])}
        tr = f"{d}/trace_{tok}.jsonl"
        opened = [r.get("event") for r in map(json.loads, open(tr)) if r["tool"] == "open"] if os.path.exists(tr) else []
        rejected = sorted({e for e in opened if e and e not in recorded and e != own})
        Q = np.asarray([cs.embedder().encode(s, prompt=cs.PROMPT) for s in sents], dtype=np.float32)
        assign = {i: [] for i in range(len(refs))}
        for e in rejected:
            v = vec(e)
            if v is not None:
                assign[int(np.argmax(Q @ v))].append(e)
        for i, x in enumerate(refs):
            P = sorted(set(x["events"]) - {own})
            PV = [v for v in map(vec, P) if v is not None]
            cand = list(fused[i]) + [e for e in assign[i] if e not in fused[i]]
            rows = []
            for e in cand:
                v = vec(e)
                sib = round(float(max(v @ p for p in PV)), 3) if (v is not None and PV and e not in P) else None
                rows.append({"id": e, "rank": fused[i].index(e) + 1 if e in fused[i] else None, "pos": e in P,
                             "sib_sim": sib, "agent_rejected": e in assign[i]})
            fh.write(json.dumps({"token": tok, "ref": x["id"], "published": ops[tok]["published"][:10],
                                 "split": "val" if tok in val else "train", "labeller": out.get("model", d),
                                 "confidence": x["confidence"], "sentence": x["sentence"],
                                 "description": x.get("description"), "positives": P,
                                 "candidates": rows}, ensure_ascii=False) + "\n")
            n_rows += 1
        fh.flush()
        print(f"{n}/{len(toks)} op-eds, {n_rows} rows this run, {time.time() - t0:.0f}s", flush=True)

R = [json.loads(line) for line in open(PATH)]
found = [any(c["pos"] and c["rank"] for c in r["candidates"]) for r in R]
sib = [c["sib_sim"] for r in R for c in r["candidates"] if c["sib_sim"] is not None]
print(f"\nrows {len(R)} (train {sum(r['split'] == 'train' for r in R)}, val {sum(r['split'] == 'val' for r in R)}); "
      f"a positive in the top 100 for {np.mean(found):.0%}; agent-rejected negatives "
      f"{sum(c['agent_rejected'] for r in R for c in r['candidates'])}")
print("sib_sim of negatives, percentiles 50/90/99:", np.percentile(sib, [50, 90, 99]).round(3).tolist())
print(f"wrote {PATH} · {time.time() - t0:.0f}s")
