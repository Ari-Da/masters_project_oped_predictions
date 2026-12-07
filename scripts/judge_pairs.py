"""Third judge for the test review pairs: a different model reads each pair the way a human reviewer does.
    python judge_pairs.py <pairs.json> <model> <out.jsonl> [ids_file]
pairs.json is the review page's data (op-ed title, thesis, the whole paragraph and the cited sentence; the
event's headlines and summary). The model sees exactly that, under the review page's own "How to judge"
rule, and never the September models' verdicts (blind, like the human reviewer). One pair per request.
Appends one line per pair to out.jsonl and skips pairs already there, so it can be re-run to resume.
ids_file (optional): one pair id per line; only those pairs are judged.
Concurrency 1 per process: the Ollama key is shared with production, run at most two processes at once.
"""
import asyncio
import json
import os
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, PromptedOutput

from perspectives.common.agent_model import build_model
from perspectives.common.config import AgentModelConfig, ProviderConfig

pairs_path, MODEL, out_path = sys.argv[1:4]
only = set(open(sys.argv[4]).read().split()) if len(sys.argv) > 4 else None


class Verdict(BaseModel):
    decision: Literal["keep", "drop", "unsure"]
    reason: str = Field(description="one or two short sentences")


RULE = (
    "You check whether a news event is the one an opinion writer refers to in a sentence of their op-ed.\n"
    "Keep: the event reports the same real-world happening the sentence refers to, even if its headlines miss "
    "a detail the op-ed adds (a quote, a figure).\n"
    "Drop: a different happening, a different person, or only the same broad topic.\n"
    "Unsure: you still cannot tell after reading the paragraph.\n"
    "Judge only from what is given. Answer with one decision and a short reason.")
agent = Agent(build_model(AgentModelConfig(provider="ollama", ollama=ProviderConfig(model=MODEL, max_tokens=8192))),
              output_type=PromptedOutput(Verdict), instructions=RULE, retries=2)


def prompt(p):
    o, e = p["oped"], p["event"]
    heads = "\n".join(f"- {d} · {src} · {t}" for d, src, t in e.get("headlines", []))
    return (f"OP-ED: {o['title']} ({o['outlet']}, {o['published']})\n"
            f"THESIS: {o['thesis']}\n"
            f"PARAGRAPH: {o['paragraph']}\n"
            f"CITED SENTENCE: {o['sentence']}\n\n"
            f"NEWS EVENT (began {e['began']}, {e['articles']} articles)\nHEADLINES:\n{heads}\n"
            + (f"SUMMARY: {e['summary']}\n" if e.get("summary") else "SUMMARY: (none)\n")
            + "\nIs this news event the happening the cited sentence refers to? keep, drop or unsure.")


async def main():
    P = json.load(open(pairs_path))["pairs"]
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["id"] for line in open(out_path) if line.strip()}
    todo = [p for p in P if p["id"] not in done and (only is None or p["id"] in only)]
    print(f"{MODEL}: {len(todo)} pairs to judge ({len(done)} already done)", flush=True)
    t0 = time.time()
    with open(out_path, "a") as fh:
        for n, p in enumerate(todo, 1):
            row = {"id": p["id"], "model": MODEL}
            for attempt in range(3):
                try:
                    v = (await agent.run(prompt(p))).output
                    row.update(decision=v.decision, reason=v.reason)
                    break
                except Exception as ex:
                    print(f"  retry {attempt + 1} {p['id']}: {str(ex)[:150]}", flush=True)
                    await asyncio.sleep(10 * (attempt + 1))
            else:
                row.update(decision="error", reason="")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if n % 10 == 0:
                print(f"  {n}/{len(todo)}, {time.time() - t0:.0f}s", flush=True)
    print(f"done -> {out_path}", flush=True)


asyncio.run(main())
