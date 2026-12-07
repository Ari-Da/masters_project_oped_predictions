"""Step 5: independent verification of the judge's (sentence, story) pairs by a non-GLM model.
Research scratch, no DB. Run on the server as the perspectives user (needs OLLAMA_API_KEY):

  python verify_pairs.py <recon_dir> [model] [concurrency]

For each op-ed with a judge_out: every matched (event, candidate) pair and every extra is put to
the verifier in ONE call per op-ed. Writes verify_out_NNN.json. Low concurrency on purpose: the
Ollama account is shared with prod (RUNBOOK: real ceiling ~10 concurrent).
"""
import asyncio
import glob
import json
import sys
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, PromptedOutput

from perspectives.common.agent_model import build_model
from perspectives.common.config import AgentModelConfig, ProviderConfig

recon = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gemma4:31b-cloud"
CONC = int(sys.argv[3]) if len(sys.argv) > 3 else 3


class Verdict(BaseModel):
    pair: str = Field(description="the pair id exactly as given, e.g. X3")
    verdict: Literal["yes", "no", "unsure"]
    reason: str = Field(description="one short sentence")


class Verdicts(BaseModel):
    verdicts: list[Verdict]


INSTRUCTIONS = (
    "You check links between an opinion piece and news stories. For each pair you get: a sentence from "
    "the op-ed, a short description of the event that sentence refers to, and one news story (title + "
    "summary). Answer 'yes' only if the story reports that specific event — the same happening, not just "
    "the same topic, actor or dispute. Answer 'no' if it reports a different event (an earlier round, a "
    "different vote or strike, a related but separate development). Answer 'unsure' only if the summary "
    "is too thin to tell. Return one verdict per pair, using the pair ids exactly as given.")

agent = Agent(build_model(AgentModelConfig(provider="ollama",
                                           ollama=ProviderConfig(model=MODEL, max_tokens=8192))),
              # gemma is weak at tool calls (docs/model_selection.md), so ask for JSON in plain text
              output_type=PromptedOutput(Verdicts), instructions=INSTRUCTIONS, retries=2)


def pairs_for(ji: dict, jo: dict) -> list[dict]:
    cands = {c["c"]: c for c in ji["candidates"]}
    events = {e["id"]: e for e in ji["events"]}
    out = []
    for e in jo.get("events", []):
        if e.get("status") != "matched":
            continue
        for c in e.get("match", []):
            if c in cands and e["id"] in events:
                ev = events[e["id"]]
                out.append({"event": e["id"], "c": c, "sentence": ev["sentence"], "phrase": ev["phrase"]})
    for x in jo.get("extra", []):
        if x.get("c") in cands:
            out.append({"event": "EXTRA", "c": x["c"], "sentence": x.get("sentence", ""), "phrase": "(as the sentence describes)"})
    for k, p in enumerate(out, 1):
        p["pair"] = f"X{k}"
        p["story"] = f"{cands[p['c']]['title']} ({cands[p['c']]['date']}): {cands[p['c']]['summary']}"
    return out


async def verify(sem, title, pairs):
    if not pairs:
        return []
    prompt = f"Op-ed: {title}\n\n" + "\n\n".join(
        f"[{p['pair']}]\nSENTENCE: {p['sentence']}\nEVENT: {p['phrase']}\nSTORY: {p['story']}" for p in pairs)
    async with sem:
        for attempt in range(3):
            try:
                res = await agent.run(prompt)
                got = {v.pair: v for v in res.output.verdicts}
                return [{**{k: p[k] for k in ("pair", "event", "c")},
                         "verdict": got[p["pair"]].verdict if p["pair"] in got else "missing",
                         "reason": got[p["pair"]].reason if p["pair"] in got else ""} for p in pairs]
            except Exception as e:  # transient provider errors: back off and retry
                cause = e.__cause__ or e.__context__
                print(f"  retry {attempt + 1} ({title[:40]}): {str(e)[:120]} | cause: {str(cause)[:300]}", flush=True)
                await asyncio.sleep(10 * (attempt + 1))
    return [{**{k: p[k] for k in ("pair", "event", "c")}, "verdict": "error", "reason": ""} for p in pairs]


async def main():
    sem = asyncio.Semaphore(CONC)
    for fo in sorted(glob.glob(f"{recon}/judge_out_*.json")):
        n = fo[-8:-5]
        vo = f"{recon}/verify_out_{n}.json"
        if glob.glob(vo):
            continue
        ji = {j["key"]: j for j in json.load(open(f"{recon}/judge_in_{n}.json"))}
        jo = json.load(open(fo))
        keys = [o["key"] for o in jo if o["key"] in ji]
        results = await asyncio.gather(*(verify(sem, ji[k]["title"], pairs_for(ji[k], o))
                                         for k, o in zip(keys, [o for o in jo if o["key"] in ji])))
        json.dump(dict(zip(keys, results)), open(vo, "w"), indent=1)
        tally = {}
        for r in results:
            for v in r:
                tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
        print(f"batch {n}: {tally}", flush=True)


asyncio.run(main())
