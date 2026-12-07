"""Fine-tune the SENTENCE side of Qwen3-Embedding-0.6B (LoRA) so a citation sentence lands next to its event's
STORED vector. Events are never re-encoded: their vectors (idx/vec_matrix.npy) are the fixed targets.

    python cite_train_embedder.py <out_dir> [frac=1.0] [epochs=3] [sib=0.88] [seed=2026]

Batch of 16 training sentences. For each: 1 labelled event (one that has a stored vector), up to 7 hard wrong
ones (first-stage rank <= 30 or agent-rejected first, then other candidates; cosine to a labelled event >= sib
is a likely sibling and never used as wrong), plus every other sentence's labelled event in the batch (unless
it is also labelled for this sentence). Loss: softmax cross-entropy over those cosines / 0.05.
Validation (split 'val', never trained on): search the whole 365-day window with each val sentence, before
training and after each epoch: citation recall@1/@10/@100 and MRR. Best epoch kept in <out_dir>/adapter.
"""
import json
import os
import random
import sys
import time
from datetime import date

import numpy as np
import torch
from peft import LoraConfig

import citesearch as cs
import qencoder as qe

OUT = sys.argv[1]
FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SIB = float(sys.argv[4]) if len(sys.argv) > 4 else 0.88
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 2026
BATCH, NEG, HARD = 16, 7, 5
LR, TAU = float(os.environ.get("LR", 1e-4)), float(os.environ.get("TAU", 0.05))   # env overrides, for a small sweep
os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)
torch.manual_seed(SEED)

pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}
R = [json.loads(line) for line in open(os.environ.get("TRAIN_FILE", "cite_train/train.jsonl"))]
train_ops = sorted({r["token"] for r in R if r["split"] == "train"})
keep = set(random.Random(SEED).sample(train_ops, round(len(train_ops) * FRAC)))
TR = [r for r in R if r["split"] == "train" and r["token"] in keep and any(e in pos_of for e in r["positives"])]
VA = [r for r in R if r["split"] == "val"]


def negatives(r):
    ok = [c for c in r["candidates"] if not c["pos"] and c["id"] in pos_of
          and (c["sib_sim"] is None or c["sib_sim"] < SIB)]
    hard = [c["id"] for c in ok if (c["rank"] and c["rank"] <= 30) or c["agent_rejected"]]
    rest = [c["id"] for c in ok if c["id"] not in hard]
    pick = rng.sample(hard, min(HARD, len(hard)))
    return pick + rng.sample(rest, min(NEG - len(pick), len(rest)))


def evaluate(m, label):
    m.eval()
    firsts, t0 = [], time.time()
    by_op = {}
    for r in VA:
        by_op.setdefault((r["token"], r["published"]), []).append(r)
    with torch.no_grad():
        for (_, pub), rows in by_op.items():
            lists = qe.top(qe.encode(m, [r["sentence"] for r in rows]), date.fromisoformat(pub))
            for r, lst in zip(rows, lists):
                firsts.append(cs.ranks(lst, r["positives"])["first"])
    res = {"label": label, "n": len(firsts), "r@1": float(np.mean([f is not None and f <= 1 for f in firsts])),
           "r@10": float(np.mean([f is not None and f <= 10 for f in firsts])),
           "r@100": float(np.mean([f is not None for f in firsts])),
           "mrr": float(np.mean([1 / f if f else 0 for f in firsts])), "secs": round(time.time() - t0)}
    print("VAL " + " ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()), flush=True)
    with open(f"{OUT}/log.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")
    m.train()
    return res["mrr"]


m = qe.load(train=True, lora=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="FEATURE_EXTRACTION",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
m[0].model.print_trainable_parameters()
print(f"lr {LR} tau {TAU}; train: {len(TR)} sentences from {len(keep)} op-eds (frac {FRAC}); val: {len(VA)}; epochs {EPOCHS}; "
      f"sibling cut {SIB}", flush=True)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
steps = EPOCHS * ((len(TR) + BATCH - 1) // BATCH)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / max(1, steps * 0.05)) * max(0.0, 1 - s / steps))
VG = qe.archive()
best = evaluate(m, "before training")
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    rng.shuffle(TR)
    losses = []
    for a in range(0, len(TR), BATCH):
        rows = TR[a:a + BATCH]
        P = [rng.choice([e for e in r["positives"] if e in pos_of]) for r in rows]
        N = [negatives(r) for r in rows]
        q = qe.encode(m, [r["sentence"] for r in rows])                                   # (b, 1024)
        cols = P + [e for ns in N for e in ns]                                           # in-batch + hard
        T = VG[torch.tensor([pos_of[e] for e in cols], device="cuda")].float()           # fixed targets
        S = q @ T.T / TAU                                                                # (b, len(cols))
        mask = torch.zeros_like(S, dtype=torch.bool)
        for i, r in enumerate(rows):                    # a column that is ALSO labelled for row i is not wrong
            for j, e in enumerate(cols):
                if j != i and e in r["positives"]:
                    mask[i, j] = True
        loss = torch.nn.functional.cross_entropy(S.masked_fill(mask, -1e4), torch.arange(len(rows), device="cuda"))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        losses.append(loss.item())
        if len(losses) == 1 and ep == 1:
            print(f"first step ok, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    print(f"epoch {ep} loss {np.mean(losses):.3f} {time.time() - t0:.0f}s", flush=True)
    mrr = evaluate(m, f"after epoch {ep}")
    if mrr > best:
        best = mrr
        m[0].model.save_pretrained(f"{OUT}/adapter")
        print(f"saved adapter (val MRR {mrr:.3f})", flush=True)
print(f"done · best val MRR {best:.3f} · {time.time() - t0:.0f}s", flush=True)
