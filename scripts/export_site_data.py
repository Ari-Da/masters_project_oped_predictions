"""Export everything the presentation web page (deliverable/site/) shows into one JSON file. Read-only.

    cd ~/insight_gap/research && DEVICE=cuda ~/insight_gap/.venv/bin/python <this> <out.json>

Sources (all already on disk; nothing is re-scored except the embedder's own top-100, which was never saved):
  cite_baseline/cands.jsonl          798 test sentences, their key events, fused top 100
  cite_baseline/kw.jsonl             keyword top 100 per sentence
  cite_baseline/rerank_rr_full.jsonl trained reranker order;  rerank_offshelf.jsonl  untrained order
  cite_errors/errors.jsonl           error type of the trained model's #1
  harness/test/gold_merged.jsonl     the answer key (agent description, paragraph, confidence)
  harness/test/op_*.json             test op-ed texts;  corpus_v1.jsonl  outlet / author / url
  deepseek_agent/train/{trace,out}_K197.*  the featured agent run;  cite_train/train.jsonl  the K197 R5 quiz
The embedder lists are recomputed with citesearch.vec_top_many and checked: rrf(keyword, embedder) must equal the
saved fused list, or the export stops.
"""
import json
import sys
from collections import defaultdict
from datetime import date

import numpy as np

sys.path.insert(0, "scripts")
import citesearch as cs  # noqa: E402
import igdata  # noqa: E402

OUT = sys.argv[1]
CUT = 0.88
L = lambda f: [json.loads(x) for x in open(f)]  # noqa: E731
key_of = lambda r: (r["token"], r["ref"])  # noqa: E731

C = L("cite_baseline/cands.jsonl")
KW = {key_of(r): r["keyword"] for r in L("cite_baseline/kw.jsonl")}
TR = {key_of(r): r["reranked"] for r in L("cite_baseline/rerank_rr_full.jsonl")}
OFF = {key_of(r): r["reranked"] for r in L("cite_baseline/rerank_offshelf.jsonl")}
ERR = {key_of(r): r for r in L("cite_errors/errors.jsonl")}
GOLD = {g["token"]: g for g in L("harness/test/gold_merged.jsonl")}
CORPUS = {r["article_id"]: r for r in L("corpus_v1.jsonl")}
CORPUS_BY_TITLE = {r["title"]: r for r in CORPUS.values()}

# ---- embedder top 100, recomputed per op-ed (same date window as the saved run) ----
VEC = {}
by_tok = defaultdict(list)
for c in C:
    by_tok[c["token"]].append(c)
for n, (tok, cs_) in enumerate(by_tok.items(), 1):
    end = date.fromisoformat(cs_[0]["published"])
    for c, v in zip(cs_, cs.vec_top_many([c["sentence"] for c in cs_], end)):
        VEC[key_of(c)] = v
    if n % 20 == 0:
        print(f"embedder {n}/{len(by_tok)} op-eds", flush=True)
bad = [k for k in VEC if cs.rrf(KW[k], VEC[k]) != next(c["fused"] for c in by_tok[k[0]] if c["ref"] == k[1])]
assert not bad, f"embedder lists do not reproduce the saved fused lists for {len(bad)} sentences, e.g. {bad[:3]}"
print("embedder lists reproduce all fused lists", flush=True)

# ---- near-duplicates (cite_lenient.py's rule, over every list shown) ----
pos_of = {e: i for i, e in enumerate(cs.vid.tolist())}


def near(c):
    k, ev = key_of(c), c["events"]
    allc = set(c["fused"]) | set(KW[k]) | set(VEC[k]) | set(TR[k]) | set(OFF[k])
    kv = [pos_of[e] for e in ev if e in pos_of]
    cand = [e for e in allc if e in pos_of and e not in ev]
    ok = set()
    if kv and cand:
        S = cs.V[[pos_of[e] for e in cand]].astype(np.float32) @ cs.V[kv].astype(np.float32).T
        ok = {e for e, s in zip(cand, S.max(1)) if s >= CUT}
    return ok


def first(lst, ok):
    return next((i for i, e in enumerate(lst, 1) if e in ok), None)


test, need, need_full = [], set(), set()
agg = defaultdict(list)
for c in C:
    k = key_of(c)
    nr = near(c)
    ok_s, ok_l = set(c["events"]), set(c["events"]) | nr
    lists = {"keyword": KW[k], "embedder": VEC[k], "fused": c["fused"], "offshelf": OFF[k], "trained": TR[k]}
    firsts = {m: {"strict": first(l, ok_s), "lenient": first(l, ok_l)} for m, l in lists.items()}
    for m, f in firsts.items():
        for mode, v in f.items():
            agg[f"{m}|{mode}"].append(v)
    g = next(x for x in GOLD[c["token"]]["citations"] if x["ref"] == c["ref"])
    top = {m: l[:10] for m, l in lists.items() if m != "offshelf"}
    test.append({"k": f"{c['token']}|{c['ref']}", "tok": c["token"], "ref": c["ref"], "sentence": c["sentence"],
                 "para": g.get("para"), "desc": g.get("description"), "conf": g.get("confidence"),
                 "published": c["published"], "has_name": c["has_name"], "key": c["events"],
                 "near": sorted(nr & set().union(*map(set, top.values()))), "top": top, "first": firsts,
                 "key_pos": {e: [lists["fused"].index(e) + 1 if e in lists["fused"] else None,
                                 lists["trained"].index(e) + 1 if e in lists["trained"] else None] for e in c["events"]},
                 "type": ERR[k]["type"]})
    need |= set().union(*map(set, top.values())) | set(nr)
    need_full |= set(c["events"])


def pct(v, k):
    return round(100 * float(np.mean([x is not None and x <= k for x in v])), 1)


AGG = {name: {"at1": pct(v, 1), "at10": pct(v, 10), "at100": pct(v, 100),
              "mrr": round(float(np.mean([1 / x if x else 0 for x in v])), 3)} for name, v in agg.items()}
for m in ("keyword", "embedder", "fused", "offshelf", "trained"):
    print(f"{m:10s} lenient {AGG[m + '|lenient']}  strict {AGG[m + '|strict']}")
types = defaultdict(int)
for t in test:
    types[t["type"]] += 1

# ---- test op-eds: text + citation line ----
opeds = {}
for tok in by_tok:
    op = json.load(open(f"harness/test/op_{tok}.json"))
    meta = CORPUS.get(GOLD[tok]["article_id"], {})
    opeds[tok] = {"title": op["title"], "outlet": op["outlet"], "published": op["published"][:10],
                  "author": meta.get("author"), "url": meta.get("url"), "paras": op["paragraphs"]}

# ---- featured agent run: K197 ----
FT = "K197"
op = json.load(open(f"harness/kimi/op_{FT}.json"))
meta = CORPUS_BY_TITLE.get(op["title"], {})
out = json.load(open(f"deepseek_agent/train/out_{FT}.json"))
trace = L(f"deepseek_agent/train/trace_{FT}.jsonl")
rounds, prev = [], None
for i, r in enumerate(trace):
    if prev is None or r["t"] - prev > 1.5:
        rounds.append({"t": round(r["t"] - trace[0]["t"], 1), "calls": []})
    prev = r["t"]
    ret = r["returned"]
    call = {"i": i + 1, "tool": r["tool"], "days": r.get("days")}
    if r["tool"] == "open":
        call["event"] = r["event"]
        need_full.add(r["event"])
    else:
        call["q"] = r["q"]
        call["returned"] = ret
        need |= set(ret)
    rounds[-1]["calls"].append(call)
recorded = {e for ref in out["references"] for e in ref.get("events", [])}
opens = [(i, c["event"]) for i, c in enumerate(trace) if c["tool"] == "open"]
# the harness sent the answer back once ("[K197] SENT BACK: N ..." in the run log); the N opens that follow it are
# the last N opens of the trace
import re  # noqa: E402
n_back = int(re.search(rf"\[{FT}\] SENT BACK: (\d+)", open("deepseek_agent/run.log").read()).group(1))
forced = [e for _, e in opens[-n_back:]]
need_full |= recorded
featured = {"token": FT, "title": op["title"], "outlet": op["outlet"], "published": op["published"][:10],
            "author": meta.get("author"), "url": meta.get("url"), "paras": op["paragraphs"], "peg": out.get("peg"),
            "model": "DeepSeek V4.1 Flash", "usage": out.get("usage"), "refs": out["references"], "rounds": rounds,
            "sent_back": forced}
print(f"featured: {len(rounds)} rounds, {len(trace)} calls, sent back {len(forced)}: {forced}")

# ---- the K197 R5 training quiz (slide 8) and its full candidate pool ----
q = next(r for r in L("cite_train/train.jsonl") if r["token"] == FT and r["ref"] == "R5")
quiz = {"sentence": q["sentence"], "desc": q["description"], "positives": q["positives"],
        "pool": [{k: c[k] for k in ("id", "rank", "pos", "sib_sim", "agent_rejected")} for c in q["candidates"] if c["rank"]],
        "shown": {"right": "ev_92674f2c2191",
                  "look": ["ev_b88103894468", "ev_ab552366996e", "ev_89f7c3b8df2a", "ev_d621e9295f47", "ev_9cb8b11ea0db"],
                  "other": ["ev_fa7059c80715", "ev_8f535e3a41af"], "dup": "ev_df77e394f52f"}}
need |= {c["id"] for c in quiz["pool"]}

# ---- events: headlines (1 for list entries, up to 6 + summary for key / opened events) ----
info = igdata.events(list(need | need_full))
ev = {}
for e in need | need_full:
    full = e in need_full
    arts = igdata.articles(e, "2026-12-31", 6 if full else 1)
    seed, n_art, _ = info.get(e, (None, None, None))
    ev[e] = {"d": seed, "n": n_art, "h": [[a[0], a[1], a[2]] for a in arts]}
    if full:
        ev[e]["s"] = igdata.summary(e)
print(f"{len(ev)} events ({len(need_full)} with summaries)")

json.dump({"generated": date.today().isoformat(), "agg": AGG, "types": types, "test": test, "opeds": opeds,
           "featured": featured, "quiz": quiz, "ev": ev}, open(OUT, "w"), ensure_ascii=False, separators=(",", ":"))
print("wrote", OUT)
