"""Quick proof of concept: train a linear adapter on the QUERY side only (thesis + title embedding),
event centroids stay fixed, then compare recall on the test op-eds before (identity) and after.
Recipe fixed in advance (no tuning on test). Read-only DB. Run on the server as perspectives:
  python adapter_poc.py <idx> <usable a,b> <train gold,...> <train calls,...> <test gold> [window_days=30]
"""
import json
import sys
from datetime import date, timedelta

import numpy as np
import torch

import igdata
from perspectives.common.embedding import Embedder

idx, usable_paths, train_gold, train_calls, test_gold = sys.argv[1:6]
WINDOW = int(sys.argv[6]) if len(sys.argv) > 6 else 30
KS = (10, 20, 50, 100)
RETRIEVE = "Instruct: Given an opinion writer's claim, retrieve news events that support or motivate it\nQuery: "
STEPS, LR, TAU, L2, N_RANDOM = 300, 1e-3, 0.05, 1.0, 2000
torch.manual_seed(0)
rng = np.random.default_rng(0)

usable = {}
for p in usable_paths.split(","):
    usable.update({json.loads(line)["article_id"]: json.loads(line) for line in open(p)})
V = np.load(f"{idx}/vec_matrix.npy", mmap_mode="r")
vid = np.load(f"{idx}/vec_ids.npy")
vday = np.load(f"{idx}/vec_days.npy")
row = {e: i for i, e in enumerate(vid.tolist())}


def load(paths):
    out = []
    for p in paths.split(","):
        for line in open(p):
            g = json.loads(line)
            gold = {e for c in g["citations"] for e in c["events"]} - {igdata.oped_event(g["article_id"])}
            gold = {e for e in gold if e in row}
            u = usable.get(g["article_id"])
            if gold and u:
                out.append({"tok": g["token"], "end": date.fromisoformat(g["published"]),
                            "q": u["title"] + ". " + u["description"], "gold": gold})
    return out


train, test = load(train_gold), load(test_gold)
seen = {}
for p in train_calls.split(","):
    for line in open(p):
        c = json.loads(line)
        if c["endpoint"] in ("/kw", "/vec"):
            seen.setdefault(c["op"], set()).update(c["returned"])
emb = Embedder(igdata.EMBED_MODEL, device="cpu")
for s in (train, test):
    Q = emb.encode([o["q"] for o in s], prompt=RETRIEVE)
    for o, q in zip(s, Q):
        o["qv"] = q.astype(np.float32)


def window(end):
    lo = int(np.searchsorted(vday, np.datetime64(end - timedelta(days=WINDOW))))
    hi = int(np.searchsorted(vday, np.datetime64(end), side="right"))
    return lo, hi


# training candidates per op-ed: its gold (positives), what its agent saw but did not cite (hard negatives),
# plus random events from its window
batches = []
for o in train:
    lo, hi = window(o["end"])
    pos = [row[e] for e in o["gold"]]
    hard = [row[e] for e in seen.get(o["tok"], set()) - o["gold"] if e in row]
    rand = list(rng.integers(lo, hi, size=min(N_RANDOM, hi - lo)))
    cand = pos + [i for i in hard + rand if i not in set(pos)]
    batches.append((torch.tensor(o["qv"]), torch.tensor(np.asarray(V[sorted(cand)], dtype=np.float32)),
                    torch.tensor([i in set(pos) for i in sorted(cand)])))
print(f"train op-eds {len(train)}, positives {sum(len(o['gold']) for o in train)}, "
      f"hard negatives {sum(int((~m).sum()) for _, _, m in batches) - len(train) * N_RANDOM} (approx)")

def fit(bs, l2):
    A = torch.zeros(1024, 1024, requires_grad=True)
    opt = torch.optim.Adam([A], lr=LR)
    for step in range(STEPS):
        opt.zero_grad()
        loss = 0.0
        for q, C, m in bs:
            z = torch.nn.functional.normalize(q + A @ q, dim=0)
            s = C @ z / TAU
            loss = loss - (torch.logsumexp(s[m], 0) - torch.logsumexp(s, 0))
        loss = loss / len(bs) + l2 * (A ** 2).sum()
        loss.backward()
        opt.step()
    print(f"  l2 {l2}: final loss {loss.item():.3f}", flush=True)
    return (torch.eye(1024) + A.detach()).numpy()


def recall(s, W=None):
    r = {k: [] for k in KS}
    for o in s:
        lo, hi = window(o["end"])
        q = W @ o["qv"] if W is not None else o["qv"]
        q = q / np.linalg.norm(q)
        sc = np.asarray(V[lo:hi], dtype=np.float32) @ q
        top = np.argpartition(-sc, max(KS))[:max(KS)]
        order = [str(vid[lo + i]) for i in top[np.argsort(-sc[top])]]
        for k in KS:
            r[k].append(len(o["gold"] & set(order[:k])) / len(o["gold"]))
    return {k: np.mean(v) for k, v in r.items()}


# choose the regularisation on a held-out quarter of TRAIN (never on test), then refit on all of train
val_idx = set(range(0, len(train), 4))
fit_b = [b for i, b in enumerate(batches) if i not in val_idx]
val_s = [o for i, o in enumerate(train) if i in val_idx]
base_val = recall(val_s)[50]
scores = {}
for l2 in (1.0, 0.1, 0.01, 0.001, 0.0):
    scores[l2] = recall(val_s, fit(fit_b, l2))[50]
    print(f"    validation @50: off-the-shelf {base_val:.0%}  adapter {scores[l2]:.0%}", flush=True)
best = max(scores, key=scores.get)
print(f"chosen l2 = {best}")
W = fit(batches, best)

print(f"\nwindow {WINDOW} days; query = title + thesis; recall of gold events in top k, averaged per op-ed")
print("set | model | " + " | ".join(f"@{k}" for k in KS))
for name, s in (("train", train), ("TEST", test)):
    for label, w in (("before (off-the-shelf)", None), ("after (adapter)", W)):
        r = recall(s, w)
        print(f"{name} ({len(s)}) | {label} | " + " | ".join(f"{r[k]:.0%}" for k in KS))
