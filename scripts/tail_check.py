"""Side study: does a stored op-ed body carry text after the writer's piece ends (a roundup, newsletter
block, related links, bio)? READ-ONLY on the corpus: it never edits bodies, usable_*, gold or op_*.json.
Everything it writes goes under research/tail_check/.

    python tail_check.py sim    [out_dir]                 # similarity curve + suggested cut, all op-eds
    python tail_check.py kimi   [out_dir] [part] [parts]  # Kimi names the last paragraph (resumable)
    python tail_check.py report [out_dir]                 # combine both, list agreements and disagreements

Paragraphs are split exactly as prep_run.paragraphs() split the harness op-eds, so P-numbers match the gold.
Similarity cut: the first paragraph of the longest run AT THE END where every paragraph sits well below the
op-ed's own level (75th-percentile similarity to title + thesis, minus MARGIN; not the median, which a
long tail drags down). Low paragraphs earlier on (an intro, a
digression) are never a tail, because the piece returns to its topic after them.
"""
import asyncio
import json
import os
import re
import sys
import time

ROOT = os.path.expanduser("~/insight_gap/research")
mode = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/tail_check"
os.makedirs(OUT, exist_ok=True)
MARGIN, GAP = 0.20, 0.20
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from textprep import is_boilerplate  # noqa: E402

LINK = re.compile(r"!\[[^\]]*\]\([^)]*\)|\[([^\]]*)\]\([^)]*\)")
URL = re.compile(r"https?://\S+")


def paragraphs(body):                                   # identical to prep_run.paragraphs
    lines = [URL.sub("", LINK.sub(lambda m: m.group(1) or "", ln)).strip() for ln in body.split("\n")]
    return [ln for ln in lines if len(ln.split()) >= 8 and not is_boilerplate(ln)]


def corpus():
    usable = [json.loads(line) for line in open(f"{ROOT}/usable_v3.jsonl")]
    want = {u["article_id"] for u in usable}
    bodies = {}
    for line in open(f"{ROOT}/bodies_v1.jsonl"):
        r = json.loads(line)
        if r["article_id"] in want:
            bodies[r["article_id"]] = r["body"]
    return [(u, paragraphs(bodies[u["article_id"]])) for u in usable if u["article_id"] in bodies]


def sim_cut(s):
    """1-based index of the first tail paragraph, or None."""
    import numpy as np
    n = len(s)
    if n < 4:
        return None
    level = float(np.percentile(s, 75, method="lower"))
    low = level - MARGIN
    t = n
    while t > 0 and s[t - 1] < low:
        t -= 1
    if t == n or t == 0:
        return None
    before = s[max(0, t - 5):t]
    if np.mean(before) - np.mean(s[t:]) < GAP:
        return None
    return t + 1


if mode == "sim":
    import numpy as np
    from sentence_transformers import SentenceTransformer
    import torch
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cuda" if torch.cuda.is_available() else "cpu")
    rows = corpus()
    with open(f"{OUT}/sim.jsonl", "w") as fh:
        for k, (u, ps) in enumerate(rows, 1):
            if not ps:
                continue
            q = m.encode([u["title"] + ". " + (u.get("description") or "")], normalize_embeddings=True)
            P = m.encode(ps, normalize_embeddings=True, batch_size=32)
            s = [round(float(x), 3) for x in (P @ q[0])]
            fh.write(json.dumps({"article_id": u["article_id"], "outlet": u["outlet"], "n": len(ps), "sims": s,
                                 "cut": sim_cut(s)}) + "\n")
            if k % 100 == 0:
                print(f"{k}/{len(rows)}", flush=True)
    print("done sim", flush=True)

elif mode == "kimi":
    from typing import Literal
    from pydantic import BaseModel, Field
    from pydantic_ai import Agent, PromptedOutput
    from perspectives.common.agent_model import build_model
    from perspectives.common.config import AgentModelConfig, ProviderConfig
    part, parts = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    MODEL = "kimi-k3.1-pro"

    class End(BaseModel):
        last_paragraph: int = Field(description="number of the last paragraph that belongs to this op-ed")
        tail_kind: Literal["none", "roundup", "newsletter", "related", "bio", "other"]
        reason: str = Field(description="one short sentence")

    agent = Agent(build_model(AgentModelConfig(provider="ollama", ollama=ProviderConfig(model=MODEL, max_tokens=4096))),
                  output_type=PromptedOutput(End), retries=2, instructions=(
        "You get an opinion piece as numbered paragraphs, extracted automatically from a web page. Sometimes the "
        "extraction kept text after the piece ends: other short items or a roundup, a newsletter block, related "
        "links or headlines, an author bio, a sign-up prompt. Name the number of the LAST paragraph that belongs "
        "to the opinion piece itself. If the piece runs to the final paragraph, answer the final number and "
        "tail_kind 'none'. An opening or a digression that is off-topic but part of the writer's argument is "
        "part of the piece."))
    out = f"{OUT}/kimi_{part}.jsonl"
    done = {json.loads(line)["article_id"] for line in open(out)} if os.path.exists(out) else set()
    only = os.environ.get("ONLY")
    rows = [r for k, r in enumerate(corpus()) if (k % parts == part or only) and r[0]["article_id"] not in done and r[1]
            and (not only or r[0]["article_id"] == only)]
    print(f"{MODEL} part {part}/{parts}: {len(rows)} to do ({len(done)} done)", flush=True)

    async def main():
        t0 = time.time()
        with open(out, "a") as fh:
            for k, (u, ps) in enumerate(rows, 1):
                prompt = (f"TITLE: {u['title']}\nOUTLET: {u['outlet']}\nTHESIS: {u.get('description') or ''}\n\n"
                          + "\n\n".join(f"[{j}] {p[:700]}" for j, p in enumerate(ps, 1)))
                row = {"article_id": u["article_id"], "n": len(ps)}
                for attempt in range(3):
                    try:
                        v = (await agent.run(prompt)).output
                        row.update(last=v.last_paragraph, kind=v.tail_kind, reason=v.reason)
                        break
                    except Exception as ex:
                        print(f"  retry {attempt + 1} {u['article_id']}: {str(ex)[:150]}", flush=True)
                        await asyncio.sleep(15 * (attempt + 1))
                else:
                    row.update(last=None, kind="error", reason="")
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if k % 25 == 0:
                    print(f"  {k}/{len(rows)}, {time.time() - t0:.0f}s", flush=True)
        print("done kimi", flush=True)
    asyncio.run(main())

elif mode == "recut":                                    # re-apply sim_cut to saved scores, no re-embedding
    rows = [json.loads(line) for line in open(f"{OUT}/sim.jsonl")]
    with open(f"{OUT}/sim.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(dict(r, cut=sim_cut(r["sims"]))) + "\n")
    print("recut", sum(1 for r in rows if sim_cut(r["sims"])), "flagged")

elif mode == "report":
    import collections
    import glob
    S = {r["article_id"]: r for r in map(json.loads, open(f"{OUT}/sim.jsonl"))}
    K = {}
    for f in glob.glob(f"{OUT}/kimi_*.jsonl"):
        K.update({r["article_id"]: r for r in map(json.loads, open(f))})
    out, c = [], collections.Counter()
    for aid, s in S.items():
        k = K.get(aid)
        if not k or k.get("last") is None:
            c["kimi missing"] += 1
            continue
        n = s["n"]
        k_cut = k["last"] + 1 if k["last"] < n else None      # first tail paragraph, or None
        s_cut = s["cut"]
        if k_cut is None and s_cut is None:
            v = "clean (both)"
        elif k_cut and s_cut and abs(k_cut - s_cut) <= 1:
            v = "tail (both agree)"
        else:
            v = "disagree"
        c[v] += 1
        out.append({"article_id": aid, "outlet": s["outlet"], "n": n, "sim_cut": s_cut, "kimi_cut": k_cut,
                    "kimi_kind": k["kind"], "kimi_reason": k["reason"], "verdict": v})
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1)
    print(dict(c))
    agreed = [r for r in out if r["verdict"] == "tail (both agree)"]
    print("tail kinds (agreed):", collections.Counter(r["kimi_kind"] for r in agreed))
    print("outlets (agreed):", collections.Counter(r["outlet"] for r in agreed).most_common(10))
