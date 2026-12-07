"""Fine-tune Qwen3-Reranker-0.6B (LoRA) on the sentence-level training data (cite_train/train.jsonl).

    python cite_train_reranker.py <out_dir> [frac=1.0] [epochs=2] [sib=0.90] [seed=2026]

Each step shows the model one training sentence with 1 labelled event and 7 wrong ones and asks it to put the
labelled one first (softmax cross-entropy over the 8 yes-minus-no logits). Wrong ones: up to 5 hard (first-
stage rank <= 30, or opened and rejected by the agent) + the rest from the sentence's other candidates.
TRAIN_FILE (env) overrides the data file, e.g. for a smoke test on a partial copy.
A candidate whose cosine to a labelled event is >= sib is a likely sibling (same happening, another event)
and is never used as wrong. frac < 1 trains on that share of the training op-eds (learning curve).
Validation (split 'val', never trained on) re-sorts each sentence's first-stage top 100 before training and
after each epoch: citation recall@1/@10 and MRR. The best epoch's adapter is kept in <out_dir>/adapter.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

import reranker as rr

OUT = sys.argv[1]
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
SIB = float(sys.argv[4]) if len(sys.argv) > 4 else 0.90
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 2026
GROUP, HARD, ACCUM, LR = 8, 5, 4, 1e-4
os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)
torch.manual_seed(SEED)

R = [json.loads(line) for line in open(os.environ.get("TRAIN_FILE", "cite_train/train.jsonl"))]
train_ops = sorted({r["token"] for r in R if r["split"] == "train"})
keep = set(random.Random(SEED).sample(train_ops, round(len(train_ops) * FRAC)))
TR = [r for r in R if r["split"] == "train" and r["token"] in keep]
VA = [r for r in R if r["split"] == "val"]


def negatives(r):
    ok = [c for c in r["candidates"] if not c["pos"] and (c["sib_sim"] is None or c["sib_sim"] < SIB)]
    hard = [c["id"] for c in ok if (c["rank"] and c["rank"] <= 30) or c["agent_rejected"]]
    rest = [c["id"] for c in ok if c["id"] not in hard]
    pick = rng.sample(hard, min(HARD, len(hard)))
    return pick + rng.sample(rest, min(GROUP - 1 - len(pick), len(rest)))


@torch.no_grad()
def evaluate(model, label):
    model.eval()
    firsts, t0 = [], time.time()
    for r in VA:
        cand = [c["id"] for c in sorted((c for c in r["candidates"] if c["rank"]), key=lambda c: c["rank"])]
        s = rr.score(model, r["sentence"], [rr.doc_text(e, r["published"]) for e in cand])
        order = [e for _, e in sorted(zip(s, cand), key=lambda x: -x[0])]
        pos = [order.index(e) + 1 for e in r["positives"] if e in order]
        firsts.append(min(pos) if pos else None)
    m = {"label": label, "n": len(firsts),
         "r@1": np.mean([f is not None and f <= 1 for f in firsts]),
         "r@10": np.mean([f is not None and f <= 10 for f in firsts]),
         "r@100": np.mean([f is not None for f in firsts]),
         "mrr": np.mean([1 / f if f else 0 for f in firsts]), "secs": round(time.time() - t0)}
    print(f"VAL {label}: " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()),
          flush=True)
    with open(f"{OUT}/log.jsonl", "a") as fh:
        fh.write(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in m.items()}) + "\n")
    model.train()
    return m["mrr"]


model = rr.load(dtype=torch.float32)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
print(f"train: {len(TR)} sentences from {len(keep)} op-eds (frac {FRAC}); val: {len(VA)} sentences; "
      f"epochs {EPOCHS}, sibling cut {SIB}", flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps = EPOCHS * len(TR) // ACCUM
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, steps * 0.05)) * max(0.0, 1 - s / steps))
best = evaluate(model, "before training")
step, t0 = 0, time.time()
for ep in range(1, EPOCHS + 1):
    rng.shuffle(TR)
    losses = []
    for i, r in enumerate(TR, 1):
        neg = negatives(r)
        if not neg:
            continue
        pos = rng.choice(r["positives"])
        docs = [rr.doc_text(e, r["published"]) for e in [pos] + neg]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = rr.logits(model, r["sentence"], docs)
        loss = torch.nn.functional.cross_entropy(z[None], torch.zeros(1, dtype=torch.long, device="cuda")) / ACCUM
        loss.backward()
        losses.append(loss.item() * ACCUM)
        if i % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(); step += 1
        if i % 200 == 0:
            print(f"epoch {ep} {i}/{len(TR)} loss {np.mean(losses[-200:]):.3f} {time.time() - t0:.0f}s", flush=True)
    mrr = evaluate(model, f"after epoch {ep}")
    if mrr > best:
        best = mrr
        model.save_pretrained(f"{OUT}/adapter")
        print(f"saved adapter (val MRR {mrr:.3f})", flush=True)
print(f"done · best val MRR {best:.3f} · {time.time() - t0:.0f}s", flush=True)
