"""Harness step 2: gemma verifies every exact/probable (sentence, event) pair. Read-only DB.
Run on the server as the perspectives user:
  python verify_events.py <harness_dir> <ops.json> [model] [concurrency]
Reads out_<tok>.json, writes verify_<tok>.json (skips op-eds already verified).
Advisory only: verdicts sort matches into agreed / for-review; they never delete a match.
"""
import asyncio
import glob
import json
import os
import sys
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, PromptedOutput

from perspectives.common.agent_model import build_model
import igdata
from perspectives.common.config import AgentModelConfig, ProviderConfig

hdir, ops_path = sys.argv[1:3]
MODEL = sys.argv[3] if len(sys.argv) > 3 else "gemma4:31b-cloud"
CONC = min(int(sys.argv[4]) if len(sys.argv) > 4 else 2, 2)   # the Ollama key is shared with production: <= 2 at once
ops = json.load(open(ops_path))


class Verdict(BaseModel):
    pair: str = Field(description="the pair id exactly as given, e.g. X3")
    verdict: Literal["yes", "no", "unsure"]
    reason: str = Field(description="one short sentence")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


INSTRUCTIONS = (
    "You check links between an opinion piece and news events. For each pair you get: a sentence from the "
    "op-ed, a short description of the happening it refers to, and one news event (its headlines, and a "
    "summary when there is one). Answer 'yes' if the event reports that happening — the same happening, not "
    "just the same topic, actor or dispute. The event does not need to contain the op-ed's quote, figure or "
    "every detail: coverage of the same happening from another angle, or reaction pieces about it, still "
    "count. Answer 'no' if it reports a different happening (an earlier round, a different vote or lawsuit, "
    "a forecast or analysis instead of the thing itself, a related but separate development). Answer "
    "'unsure' only if the headlines are too thin to tell. Return one verdict per pair, using the pair ids "
    "exactly as given.")
agent = Agent(build_model(AgentModelConfig(provider="ollama", ollama=ProviderConfig(model=MODEL, max_tokens=8192))),
              output_type=PromptedOutput(Verdicts), instructions=INSTRUCTIONS, retries=2)


def event_text(eid: str, end: str) -> str:
    s = igdata.summary(eid)
    return "HEADLINES: " + " || ".join(igdata.titles(eid, end, 12)) + (f"\nSUMMARY: {s}" if s else "")


async def verify(sem, tok, out):
    pairs = []
    for r in out["references"]:
        if r.get("status") == "found" and r.get("confidence") in ("exact", "probable"):
            for e in r.get("events", []):
                pairs.append({"pair": f"X{len(pairs) + 1}", "ref": r["id"], "event": e,
                              "sentence": r["sentence"], "description": r["description"],
                              "text": event_text(e, ops[tok]["published"])})
    if not pairs:
        return []
    prompt = "\n\n".join(f"[{p['pair']}]\nSENTENCE: {p['sentence']}\nHAPPENING: {p['description']}\nEVENT: {p['text']}"
                         for p in pairs)
    async with sem:
        for attempt in range(3):
            try:
                got = {v.pair: v for v in (await agent.run(prompt)).output.verdicts}
                return [{"ref": p["ref"], "event": p["event"],
                         "verdict": got[p["pair"]].verdict if p["pair"] in got else "missing",
                         "reason": got[p["pair"]].reason if p["pair"] in got else ""} for p in pairs]
            except Exception as e:
                print(f"  retry {attempt + 1} {tok}: {str(e)[:150]}", flush=True)
                await asyncio.sleep(10 * (attempt + 1))
    return [{"ref": p["ref"], "event": p["event"], "verdict": "error", "reason": ""} for p in pairs]


async def main():
    sem = asyncio.Semaphore(CONC)
    todo = []
    for f in sorted(glob.glob(f"{hdir}/out_*.json")):
        tok = os.path.basename(f)[4:-5]
        if not os.path.exists(f"{hdir}/verify_{tok}.json"):
            todo.append((tok, json.load(open(f))))
    res = await asyncio.gather(*(verify(sem, t, o) for t, o in todo))
    for (tok, _), r in zip(todo, res):
        json.dump(r, open(f"{hdir}/verify_{tok}.json", "w"), indent=1)
    tally = {}
    for r in res:
        for v in r:
            tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
    print("verified", len(todo), "op-eds:", tally, flush=True)


asyncio.run(main())
